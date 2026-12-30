"""CPU check of the Qwen3.8-27B 5.5 bpw pack against the BF16 reference.

Rebuilds dequantised weights from the BF16 source and the stored tile format maps.
Two teacher-forced sequences are run through both models, one layer at a time:
  1. the prompt plus the BF16 greedy continuation -> greedy agreement and KL;
  2. the start of a WikiText file -> perplexity.
Linear projections are batched over tokens; the recurrent and attention state updates
are the same as in reference.py. CPU only.

The packed model matches the BF16 free-running greedy output up to and including the
first position where its teacher-forced argmax differs, because both inputs are
identical until that position.

usage: python models/qwen38/eval_packed_cpu.py --out out/qwen38/eval_packed_cpu.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_qwen38 import bfp_qdq, is_proj, quant_tiles, untile  # noqa: E402
from reference import PREFIX, Qwen38Ref, l2norm, rms_norm, rms_norm_gated, rotate_half  # noqa: E402

BF16_CONTINUATION = " Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal"


def weights(ref, i, packed):
    w = ref.W.layer(i, torch.bfloat16)
    if packed is None:
        return w
    with safe_open(os.path.join(packed, f"layer{i}.fmt.safetensors"), "pt") as h:
        fm = {k: h.get_tensor(k) for k in h.keys()}
    for name, t in list(w.items()):
        key = name + ".fmt"
        if key in fm and is_proj(name, t):
            _, q8, q4, _ = quant_tiles(t)
            q = torch.where((fm[key] == 0)[:, None, None], q8, q4)
            w[name] = untile(q, *t.shape).to(torch.bfloat16)
    return w


def seq_layer(ref, x, i, w):
    """Whole-sequence equivalent of repeated Qwen38Ref.layer_step from a fresh state."""
    T = x.shape[0]

    def lin(a, name):
        return a @ w[name].float().T

    def delta(h):
        qkv = lin(h, "linear_attn.in_proj_qkv.weight")
        z = lin(h, "linear_attn.in_proj_z.weight").view(T, ref.nv, ref.dv)
        b = lin(h, "linear_attn.in_proj_b.weight")
        a = lin(h, "linear_attn.in_proj_a.weight")
        cw = w["linear_attn.conv1d.weight"].float().reshape(-1, ref.kernel)
        pad = F.pad(qkv.T[None], (ref.kernel - 1, 0))
        conv = F.silu(F.conv1d(pad, cw[:, None, :], groups=cw.shape[0])[0].T)
        kd, vd = ref.nk * ref.dk, ref.nv * ref.dv
        q = conv[:, :kd].reshape(T, ref.nk, ref.dk)
        k = conv[:, kd:2 * kd].reshape(T, ref.nk, ref.dk)
        v = conv[:, 2 * kd:2 * kd + vd].reshape(T, ref.nv, ref.dv)
        rep = ref.nv // ref.nk
        q = l2norm(q.repeat_interleave(rep, 1)) * ref.dk ** -0.5
        k = l2norm(k.repeat_interleave(rep, 1))
        beta = torch.sigmoid(b)
        g = -w["linear_attn.A_log"].float().exp() * F.softplus(a + w["linear_attn.dt_bias"].float())
        decay = g.exp()
        S = torch.zeros(ref.nv, ref.dk, ref.dv)
        os_ = []
        for t in range(T):
            S = S * decay[t][:, None, None]
            kv = (S * k[t][:, :, None]).sum(-2)
            d = (v[t] - kv) * beta[t][:, None]
            S = S + k[t][:, :, None] * d[:, None, :]
            os_.append((S * q[t][:, :, None]).sum(-2))
        o = rms_norm_gated(torch.stack(os_), w["linear_attn.norm.weight"], z, ref.eps)
        return lin(o.reshape(T, -1), "linear_attn.out_proj.weight")

    def attn(h):
        qg = lin(h, "self_attn.q_proj.weight").view(T, ref.nh, 2 * ref.hd)
        q, gate = qg[..., :ref.hd], qg[..., ref.hd:]
        k = lin(h, "self_attn.k_proj.weight").view(T, ref.nkv, ref.hd)
        v = lin(h, "self_attn.v_proj.weight").view(T, ref.nkv, ref.hd)
        q = rms_norm(q, w["self_attn.q_norm.weight"], ref.eps)
        k = rms_norm(k, w["self_attn.k_norm.weight"], ref.eps)
        f = torch.arange(T, dtype=torch.float32)[:, None] * ref.inv_freq[None, :]
        emb = torch.cat((f, f), -1)
        cos, sin = emb.cos()[:, None, :], emb.sin()[:, None, :]
        r = ref.rot

        def rope(u):
            return torch.cat([u[..., :r] * cos + rotate_half(u[..., :r]) * sin, u[..., r:]], -1)

        q, k = rope(q), rope(k)
        grp = ref.nh // ref.nkv
        k = k.repeat_interleave(grp, 1).transpose(0, 1)
        v = v.repeat_interleave(grp, 1).transpose(0, 1)
        s = (q.transpose(0, 1) @ k.transpose(1, 2)) * ref.hd ** -0.5
        mask = torch.ones(T, T, dtype=torch.bool).triu(1)
        p = torch.softmax(s.masked_fill(mask, float("-inf")), -1)
        o = (p @ v).transpose(0, 1) * torch.sigmoid(gate)
        return lin(o.reshape(T, -1), "self_attn.o_proj.weight")

    h = rms_norm(x, w["input_layernorm.weight"], ref.eps)
    h = delta(h) if ref.layer_types[i] == "linear_attention" else attn(h)
    x = x + h
    h = rms_norm(x, w["post_attention_layernorm.weight"], ref.eps)
    m = F.silu(lin(h, "mlp.gate_proj.weight")) * lin(h, "mlp.up_proj.weight")
    return x + lin(m, "mlp.down_proj.weight")


def embed(ref, ids, packed):
    e = ref.embed_rows(ids)
    if packed is not None:
        e = bfp_qdq(e.reshape(-1, 16), 7).reshape(e.shape)
    return e


@torch.no_grad()
def run(ref, seqs, packed=None, check=False):
    xs = [embed(ref, s, packed) for s in seqs]
    for i in range(ref.n_layers):
        w = weights(ref, i, packed)
        for j in range(len(xs)):
            y = seq_layer(ref, xs[j], i, w)
            if check and i == 0 and j == 0:
                st = ref.new_state()
                slow = torch.stack([ref.layer_step(xs[j][t], i, w, st[i], t) for t in range(4)])
                # first layer input is identical; compare the first 4 causal positions
                err = ((slow - y[:4]).abs().max() / slow.abs().max()).item()
                print("batched vs reference layer 0 rel", err, flush=True)
                assert err < 1e-5, err
            xs[j] = y
        del w
        if i % 16 == 15:
            gc.collect()
            print("layer", i, "packed" if packed else "bf16", flush=True)
    norm = ref.W.get(PREFIX + "norm.weight")
    hs = [rms_norm(x, norm, ref.eps) for x in xs]
    n = sum(h.shape[0] for h in hs)
    H = torch.cat(hs)
    logits = torch.empty(n, ref.c["vocab_size"])
    head = ref.W.get("lm_head.weight", torch.bfloat16)
    for r0 in range(0, head.shape[0], 4096):
        blk = head[r0:r0 + 4096].float()
        if packed is not None:
            blk = bfp_qdq(blk.reshape(-1, 16), 7).reshape(blk.shape)
        logits[:, r0:r0 + blk.shape[0]] = H @ blk.T
    del head
    return list(logits.split([h.shape[0] for h in hs]))


def metrics(a, b):
    p, q = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    kl = (p.exp() * (p - q)).sum(-1)
    return dict(top1_agree=int((a.argmax(-1) == b.argmax(-1)).sum()), positions=a.shape[0],
                kl_mean=kl.mean().item(), kl_max=kl.max().item(),
                max_abs_logit_diff=(a - b).abs().max().item())


def ppl(l, ids):
    target = torch.tensor(ids[1:])
    nll = F.cross_entropy(l[:-1], target)
    return math.exp(nll.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="weights/qwen38_27b_src")
    ap.add_argument("--packed", default="weights/qwen38_27b_55bpw")
    ap.add_argument("--prompt", default="The capital of France is Paris. The capital of Germany is")
    ap.add_argument("--wiki", default="data/wiki_test.txt")
    ap.add_argument("--wiki-tokens", type=int, default=128)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.src)
    prompt = tok(a.prompt)["input_ids"]
    cont = tok(BF16_CONTINUATION, add_special_tokens=False)["input_ids"]
    greedy = prompt + cont[:-1]
    wiki = tok(open(a.wiki).read())["input_ids"][:a.wiki_tokens]
    ref = Qwen38Ref(a.src)
    t0 = time.time()
    b = run(ref, [greedy, wiki], check=True)
    t1 = time.time()
    gc.collect()
    p = run(ref, [greedy, wiki], packed=a.packed)
    t2 = time.time()
    gc.collect()
    s0 = len(prompt) - 1
    gb = b[0][s0:].argmax(-1).tolist()
    gp = p[0][s0:].argmax(-1).tolist()
    assert gb == cont, (gb, cont, "reconstructed BF16 continuation does not match greedy output")
    prefix = 0
    diverge = None
    for x, y in zip(gb, gp):
        if x != y:
            break
        prefix += 1
    if prefix < len(gb):
        diverge = gp[prefix]
    packed_prefix = gp[:prefix] + ([diverge] if diverge is not None else [])
    res = dict(
        prompt=a.prompt,
        bf16_text=tok.decode(gb), packed_greedy_prefix_text=tok.decode(packed_prefix),
        packed_teacher_forced_text=tok.decode(gp),
        bf16_tokens=gb, packed_teacher_forced_tokens=gp,
        greedy_common_prefix=prefix, generated=len(gb),
        greedy_sequence=metrics(b[0][s0:], p[0][s0:]),
        wiki_file=a.wiki, wiki_tokens=len(wiki),
        wiki_ppl_bf16=ppl(b[1], wiki), wiki_ppl_packed=ppl(p[1], wiki),
        wiki=metrics(b[1], p[1]),
        bf16_is="original BF16 weights computed in float32",
        t_bf16_s=round(t1 - t0, 1), t_packed_s=round(t2 - t1, 1),
        peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )
    res["wiki_ppl_change_pct"] = 100 * (res["wiki_ppl_packed"] / res["wiki_ppl_bf16"] - 1)
    print(json.dumps(res, indent=1), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        torch.save(dict(prompt=prompt, greedy=greedy, wiki=wiki,
                        bf16_greedy_argmax=gb), os.path.splitext(a.out)[0] + "_tokens.pt")


if __name__ == "__main__":
    main()
