"""Per-op timing breakdown, 40-token greedy match, and error attribution for Qwen3.8 Card 0."""
from __future__ import annotations

import gc
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "probes"))

import ttnn  # noqa: E402
import eval_packed_cpu as E  # noqa: E402
from decode_qwen38_card import PROMPT, Qwen38CardDecoder, check_thermal, rel  # noqa: E402
from eval_card_layout_cpu import weights as card_weights  # noqa: E402
from reference import PREFIX, rms_norm  # noqa: E402


def cosine(a, b):
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    return float(F.cosine_similarity(a[None], b[None]).item())


def kl_div(ref_l, test_l):
    p = F.softmax(ref_l.float(), dim=-1)
    log_p = F.log_softmax(ref_l.float(), dim=-1)
    log_q = F.log_softmax(test_l.float(), dim=-1)
    return (p * (log_p - log_q)).sum(-1)


def main():
    torch.set_num_threads(2)
    src_dir = os.path.join(ROOT, "weights/qwen38_27b_src")
    packed_dir = os.path.join(ROOT, "weights/qwen38_27b_55bpw_card")
    prev = json.load(open(os.path.join(ROOT, "out/qwen38/decode_card_full.json")))
    traced_ids = prev["traced_ids"]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(src_dir)
    prompt_ids = tok(PROMPT)["input_ids"]
    seq = prompt_ids + traced_ids[:-1]  # teacher-force to predict all 40 traced_ids
    s0 = len(prompt_ids) - 1

    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=128 << 20)
    try:
        D = Qwen38CardDecoder(dev, src_dir, packed_dir, n_layers=64, max_len=256,
                              load_head=True, use_trace=True)

        # 1. Per-op breakdown on 1 token at pos=16 (averaged over 4 tokens)
        D.reset()
        for t in prompt_ids:
            D.step(t, want_logits=False, use_trace=True)
        ttnn.synchronize_device(dev)

        timings = {k: 0.0 for k in (
            "rmsnorm", "delta_projs", "delta_conv", "delta_recur",
            "attn_projs", "attn_kv_q", "mlp", "lm_head", "argmax"
        )}

        def timed(name, fn):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            fn()
            ttnn.synchronize_device(dev)
            timings[name] += (time.perf_counter() - t0) * 1e3

        n_prof = 4
        for p_i in range(n_prof):
            D._load_vec(D.emb_vec(traced_ids[p_i]), D.pos)
            h0, h1 = D.fh
            for li in range(64):
                if li == 0:
                    timed("rmsnorm", lambda: D.fn(h0, D.g_in[0]))
                else:
                    timed("rmsnorm", lambda li=li: D.fn(h1, D.g_in[li], D.fd, h0))
                if D.ref.layer_types[li] == "linear_attention":
                    d_li = D.d_map[li]
                    timed("delta_projs", lambda li=li: (D.f_qkv(D.st[(li, "qkv")], 0, D.qkv_l1),
                                                        D.f_z(D.st[(li, "z")], 0, D.z_root)))
                    timed("delta_conv", lambda d_li=d_li: ttnn.generic_op(
                        [D.qkv_l1, D.conv_w_dram, D.conv_h_dram, D.conv_scr, D.conv_root], D.conv_progs[d_li]))
                    timed("delta_recur", lambda d_li=d_li: ttnn.generic_op(
                        [D.S_dram, D.ab_dram, D.dparam_dram, D.g_qkv.a, D.conv_root,
                         D.z_root, D.o_root, D.S_l1, D.ab_l1, D.misc_l1], D.delta_progs[d_li]))
                    timed("delta_projs", lambda li=li: D.f_out(D.st[(li, "out")], 0, D.o_root, D.fd))
                else:
                    a_li = D.a_map[li]
                    timed("attn_projs", lambda li=li: (D.f_q(D.st[(li, "q")], 0, D.qg_root),
                                                       D.f_kv(D.st[(li, "k")], 0, D.k_root),
                                                       D.f_kv(D.st[(li, "v")], 0, D.v_root)))
                    timed("attn_kv_q", lambda a_li=a_li: (
                        ttnn.generic_op([D.kv_dram, D.cs_dram, D.qkn_dram, D.k_root, D.v_root,
                                         D.pos_root, D.kv_scr], D.akv_progs[a_li]),
                        ttnn.generic_op([D.kv_dram, D.cs_dram, D.qkn_dram, D.qg_root, D.o_root,
                                         D.pos_root, D.q_scr], D.aq_progs[a_li])))
                    timed("attn_projs", lambda li=li: D.f_out(D.st[(li, "o")], 0, D.o_root, D.fd))
                timed("rmsnorm", lambda li=li: D.fn(h0, D.g_post[li], D.fd, h1))
                timed("mlp", lambda li=li: (
                    D.f_gu(D.st[(li, "gate")], 0, D.gate_b),
                    D.f_gu(D.st[(li, "up")], 0, D.up_b),
                    ttnn.mul(D.gate_b, D.up_b, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], output_tensor=D.act_b),
                    D.f_down(D.st[(li, "down")], 0, D.act_b, D.fd),
                ))
            timed("rmsnorm", lambda: D.fn(h1, D.g_f, D.fd, h0))
            timed("lm_head", lambda: [f(D.head_stacks[ch], 0, D.logits_t) for ch, f in enumerate(D.f_head)])
            timed("argmax", lambda: D.d_argmax(D.logits_t))
            D.pos += 1
        breakdown_ms = {k: round(v / n_prof, 2) for k, v in timings.items()}
        breakdown_ms["sum_ms"] = round(sum(breakdown_ms.values()), 2)
        print("BREAKDOWN_MS:", json.dumps(breakdown_ms), flush=True)

        # 2. Capture Card 0 hidden states & logits on seq (prompt + 39 gen tokens)
        D.reset()
        card_hidden = []
        card_logits = []
        for t in seq:
            lg = D.step(t, want_logits=True, use_trace=True)
            card_logits.append(lg)
            # After full(), h0 = h1 + fd (computed inside fn(h1, g_f, fd, h0))
            card_hidden.append(ttnn.to_torch(D.fh[0]).float().reshape(-1)[: D.H].clone())
        card_hidden = torch.stack(card_hidden)
        card_logits = torch.stack(card_logits)

        # 3. Capture per-layer hidden states on layers 0..7 for the last prompt token
        D.reset()
        card_l = {}
        for pos, tok_id in enumerate(prompt_ids):
            D._load_vec(D.emb_vec(tok_id), pos)
            for li in range(8):
                D.layer(li)
                if pos == len(prompt_ids) - 1:
                    ttnn.synchronize_device(dev)
                    card_l[li] = D.read_hidden().clone()
            D.pos += 1

        emb_seq = torch.stack([D.emb_vec(t).float() for t in seq])
        ref = D.ref
    finally:
        ttnn.close_mesh_device(dev)

    # 4. Run batched CPU reference on the exact same card-layout weights
    print("running CPU card-layout reference on", len(seq), "tokens...", flush=True)
    x = emb_seq.clone()
    ref_l = {}
    for i in range(64):
        w = card_weights(ref, i, packed_dir)
        x = E.seq_layer(ref, x, i, w)
        if i < 8:
            ref_l[i] = x[s0].clone()
        del w
        if i % 16 == 15:
            gc.collect()
            print("ref layer", i, flush=True)
    ref_hidden = x
    norm = ref.W.get(PREFIX + "norm.weight")
    hn = rms_norm(ref_hidden, norm, ref.eps)
    from eval_card_layout_cpu import HeadRows
    hr = HeadRows(os.path.join(packed_dir, "lm_head.safetensors"),
                  tuple(ref.W.get("lm_head.weight", torch.bfloat16).shape))
    ref_logits = torch.empty(len(seq), hr.N)
    for r0 in range(0, hr.N, 4096):
        blk = torch.from_numpy(hr.rows(np.arange(r0, min(hr.N, r0 + 4096))))
        ref_logits[:, r0:r0 + blk.shape[0]] = hn @ blk.T

    # Compare!
    pred_card = card_logits[s0:].argmax(-1).tolist()
    pred_ref = ref_logits[s0:].argmax(-1).tolist()
    match_prefix = 0
    for a_, b_ in zip(pred_card, pred_ref):
        if a_ != b_:
            break
        match_prefix += 1
    agree_all = sum(int(a_ == b_) for a_, b_ in zip(pred_card, pred_ref))

    h_rels = [rel(card_hidden[t].numpy(), ref_hidden[t].numpy()) for t in range(s0, len(seq))]
    h_cos = [cosine(card_hidden[t], ref_hidden[t]) for t in range(s0, len(seq))]
    l_rels = [rel(card_logits[t].numpy(), ref_logits[t].numpy()) for t in range(s0, len(seq))]
    l_cos = [cosine(card_logits[t], ref_logits[t]) for t in range(s0, len(seq))]
    kls = kl_div(ref_logits[s0:], card_logits[s0:])

    layer_errs = []
    for li in range(8):
        layer_errs.append(dict(
            layer=li, type=ref.layer_types[li],
            rel_err=rel(card_l[li].numpy(), ref_l[li].numpy()),
            cos=cosine(card_l[li], ref_l[li]),
        ))

    res = dict(
        breakdown_ms=breakdown_ms,
        greedy_tokens=len(pred_card),
        greedy_exact_prefix_match=match_prefix,
        teacher_forced_top1_agree=agree_all,
        card_text=tok.decode(pred_card),
        ref_card_weights_text=tok.decode(pred_ref),
        hidden_rel_mean=float(np.mean(h_rels)),
        hidden_rel_max=max(h_rels),
        hidden_cos_min=min(h_cos),
        logits_rel_mean=float(np.mean(l_rels)),
        logits_rel_max=max(l_rels),
        logits_cos_min=min(l_cos),
        kl_mean=float(kls.mean().item()),
        kl_max=float(kls.max().item()),
        layers_0_to_7=layer_errs,
    )
    print(json.dumps(res, indent=1), flush=True)
    out = os.path.join(ROOT, "out/qwen38/analyze_card_decode.json")
    json.dump(res, open(out, "w"), indent=1)
    check_thermal()


if __name__ == "__main__":
    main()
