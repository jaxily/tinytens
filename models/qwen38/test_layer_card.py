"""Card 0 check of one Qwen3.8-27B layer against reference.py on card-layout weights.

Projections and MLP use ttnn.matmul on the dequantised card-layout weights.
DeltaNet conv, gates, recurrence and gated norm, and the attention split, partial
RoPE and output gate, use the new BRISC kernels. Decoder RMSNorm runs on the host
for this first correctness pass.

usage:
  TT_VISIBLE_DEVICES=0 python models/qwen38/test_layer_card.py --layer 0 --tokens 12
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import ttnn  # noqa: E402
from reference import Qwen38Ref, rms_norm  # noqa: E402
from verify_card_layout import decode_matrix  # noqa: E402
from test_kernels_card import L1, launch, rel  # noqa: E402

PROMPT = "The capital of France is Paris. The capital of Germany is"


def load_layer(packed, i, ref):
    w = ref.W.layer(i, torch.bfloat16)
    with safe_open(os.path.join(packed, f"layer{i}.fmt.safetensors"), "pt") as h:
        fm = {k: h.get_tensor(k).numpy() for k in h.keys()}
    path = os.path.join(packed, f"layer{i}.safetensors")
    out = {}
    with safe_open(path, "pt") as h:
        keys = set(h.keys())
    for name, t in w.items():
        if name in fm:
            out[name] = torch.from_numpy(np.ascontiguousarray(decode_matrix(path, name, fm[name]).T))
        elif name in keys:
            with safe_open(path, "pt") as h:
                out[name] = h.get_tensor(name).float()
        else:
            out[name] = t.float()
    return out


class Runner:
    def __init__(self, dev):
        self.dev = dev
        self.core = ttnn.CoreCoord(0, 0)
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(self.core, self.core)])
        gsz = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(gsz.y) for x in range(gsz.x)][:48]
        self.dgrid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        self.wcache = {}

    def mm(self, x, w, key):
        # x [K], w [N, K] -> [N]
        if key not in self.wcache:
            wt = w.T.contiguous().to(torch.bfloat16)
            self.wcache[key] = ttnn.from_torch(wt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                              device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        xt = ttnn.from_torch(x.reshape(1, -1).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        yt = ttnn.matmul(xt, self.wcache[key])
        y = ttnn.to_torch(yt).float().reshape(-1)
        ttnn.deallocate(xt)
        ttnn.deallocate(yt)
        return y

    def conv(self, x, w, hist):
        C = x.numel()
        bx, bw, bh, bo = [L1(self.dev, self.core, z) for z in (x, w, hist, np.zeros(C))]
        launch(self.dev, self.core, self.grid, "short_conv.cpp",
               [bx.addr(), bw.addr(), bh.addr(), bo.addr()], [C], [bx, bw, bh, bo])
        return torch.from_numpy(bo.read().copy()), torch.from_numpy(bh.read().copy().reshape(C, 3))

    def gates(self, a, b, Al, dt, conv):
        bufs = [L1(self.dev, self.core, z) for z in (a, b, Al, dt, np.zeros(48), np.zeros(48), conv,
                                                    np.zeros(48 * 128), np.zeros(48 * 128), np.zeros(48 * 128))]
        launch(self.dev, self.core, self.grid, "deltanet_gates.cpp", [z.addr() for z in bufs], [0], bufs)
        return (torch.from_numpy(bufs[4].read().copy()), torch.from_numpy(bufs[5].read().copy()),
                torch.from_numpy(bufs[7].read().copy()), torch.from_numpy(bufs[8].read().copy()),
                torch.from_numpy(bufs[9].read().copy()))

    def delta(self, S, q, k, v, beta, decay):
        bufs = [L1(self.dev, self.core, z, self.cores) for z in (S, q, k, v, beta, decay, np.zeros(48 * 128))]
        launch(self.dev, self.core, self.dgrid, "deltanet_step.cpp", [z.addr() for z in bufs], [1], bufs, self.cores)
        return torch.from_numpy(bufs[0].read().copy().reshape(48, 128, 128)), torch.from_numpy(bufs[6].read().copy())

    def gnorm(self, o, w, z):
        bufs = [L1(self.dev, self.core, t) for t in (o, w, z, np.zeros(48 * 128))]
        launch(self.dev, self.core, self.grid, "gated_rmsnorm.cpp", [t.addr() for t in bufs], [0], bufs)
        return torch.from_numpy(bufs[3].read().copy())

    def attn_split(self, qg):
        bufs = [L1(self.dev, self.core, z) for z in (qg, np.zeros(24 * 256), np.zeros(24 * 256))]
        launch(self.dev, self.core, self.grid, "gated_attention.cpp", [t.addr() for t in bufs], [0], bufs)
        return torch.from_numpy(bufs[1].read().copy().reshape(24, 256)), torch.from_numpy(bufs[2].read().copy().reshape(24, 256))

    def rope(self, q, k, cos, sin):
        bufs = [L1(self.dev, self.core, z) for z in (q, k, cos, sin)]
        launch(self.dev, self.core, self.grid, "gated_attention.cpp", [t.addr() for t in bufs], [1], bufs)
        return (torch.from_numpy(bufs[0].read().copy().reshape(24, 256)),
                torch.from_numpy(bufs[1].read().copy().reshape(4, 256)))

    def attn_gate(self, o, gate):
        bufs = [L1(self.dev, self.core, z) for z in (o, gate)]
        launch(self.dev, self.core, self.grid, "gated_attention.cpp", [t.addr() for t in bufs], [2], bufs)
        return torch.from_numpy(bufs[0].read().copy().reshape(24, 256))


def delta_layer(run, ref, x, w, st, i):
    h = rms_norm(x, w["input_layernorm.weight"], ref.eps)
    qkv = run.mm(h, w["linear_attn.in_proj_qkv.weight"], (i, "qkv"))
    z = run.mm(h, w["linear_attn.in_proj_z.weight"], (i, "z"))
    b = run.mm(h, w["linear_attn.in_proj_b.weight"], (i, "b"))
    a = run.mm(h, w["linear_attn.in_proj_a.weight"], (i, "a"))
    cw = w["linear_attn.conv1d.weight"].float().reshape(-1, 4)
    conv, st["conv"] = run.conv(qkv, cw, st["conv"])
    beta, decay, q, k, v = run.gates(a, b, w["linear_attn.A_log"], w["linear_attn.dt_bias"], conv)
    st["S"], o = run.delta(st["S"], q, k, v, beta, decay)
    o = run.gnorm(o, w["linear_attn.norm.weight"], z)
    h = run.mm(o, w["linear_attn.out_proj.weight"], (i, "out"))
    x = x + h
    h2 = rms_norm(x, w["post_attention_layernorm.weight"], ref.eps)
    g = run.mm(h2, w["mlp.gate_proj.weight"], (i, "g"))
    u = run.mm(h2, w["mlp.up_proj.weight"], (i, "u"))
    m = run.mm(torch.nn.functional.silu(g) * u, w["mlp.down_proj.weight"], (i, "d"))
    return x + m


def attn_layer(run, ref, x, w, st, i, pos):
    h = rms_norm(x, w["input_layernorm.weight"], ref.eps)
    qg = run.mm(h, w["self_attn.q_proj.weight"], (i, "q"))
    q, gate = run.attn_split(qg)
    k = run.mm(h, w["self_attn.k_proj.weight"], (i, "k")).reshape(4, 256)
    v = run.mm(h, w["self_attn.v_proj.weight"], (i, "v")).reshape(4, 256)
    q = rms_norm(q, w["self_attn.q_norm.weight"], ref.eps)
    k = rms_norm(k, w["self_attn.k_norm.weight"], ref.eps)
    cos, sin = ref.rope(pos)
    q, k = run.rope(q, k, cos, sin)
    st["k"].append(k)
    st["v"].append(v)
    K = torch.stack(st["k"])
    V = torch.stack(st["v"])
    K = K.repeat_interleave(6, 1).permute(1, 0, 2)
    V = V.repeat_interleave(6, 1).permute(1, 0, 2)
    s = (K * q[:, None, :]).sum(-1) * (256 ** -0.5)
    p = torch.softmax(s, -1)
    o = (p[..., None] * V).sum(1)
    o = run.attn_gate(o, gate)
    h = run.mm(o.reshape(-1), w["self_attn.o_proj.weight"], (i, "o"))
    x = x + h
    h2 = rms_norm(x, w["post_attention_layernorm.weight"], ref.eps)
    g = run.mm(h2, w["mlp.gate_proj.weight"], (i, "g"))
    u = run.mm(h2, w["mlp.up_proj.weight"], (i, "u"))
    m = run.mm(torch.nn.functional.silu(g) * u, w["mlp.down_proj.weight"], (i, "d"))
    return x + m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "weights/qwen38_27b_src"))
    ap.add_argument("--packed", default=os.path.join(ROOT, "weights/qwen38_27b_55bpw_card"))
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--tokens", type=int, default=12)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.src)
    ids = tok(PROMPT)["input_ids"][: a.tokens]
    ref = Qwen38Ref(a.src)
    xs = ref.embed_rows(ids).float()
    # advance reference through earlier layers so the tested layer sees its real input
    state = ref.new_state()
    if a.layer:
        prev = ref.forward(ids, n_layers=a.layer, logits=False)
        xs = prev[0].float() if isinstance(prev, tuple) else prev.float()
    w_card = load_layer(a.packed, a.layer, ref)
    gold = []
    st = ref.new_state()[a.layer]
    for t in range(len(ids)):
        gold.append(ref.layer_step(xs[t], a.layer, w_card, st, t))
    gold = torch.stack(gold)

    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    run = Runner(dev)
    kind = ref.layer_types[a.layer]
    stc = dict(conv=torch.zeros(10240, 3), S=torch.zeros(48, 128, 128), k=[], v=[])
    got = []
    try:
        for t in range(len(ids)):
            if kind == "linear_attention":
                got.append(delta_layer(run, ref, xs[t], w_card, stc, a.layer))
            else:
                got.append(attn_layer(run, ref, xs[t], w_card, stc, a.layer, t))
    finally:
        ttnn.close_mesh_device(dev)
    got = torch.stack(got)
    errs = [rel(got[t].numpy(), gold[t].numpy()) for t in range(len(ids))]
    res = dict(layer=a.layer, type=kind, tokens=len(ids), rel_err_per_token=errs,
               max_rel_err=max(errs), mean_rel_err=float(np.mean(errs)))
    if kind == "linear_attention":
        res["state_rel_err"] = rel(stc["S"].numpy(), st.S.numpy())
        res["conv_rel_err"] = rel(stc["conv"].numpy(), st.conv.numpy())
    print(json.dumps(res, indent=1), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
