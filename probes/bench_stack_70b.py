"""80-layer Llama-3.3-70B compressed weight layout resident on one Blackhole card.

No 70B checkpoint is used. Each 70B matrix gets a tile assignment resampled from the
winning 8B recipe's assignment for the matching projection and depth, preserving that
recipe's per-projection bits per weight and balancing bytes across the 8 DRAM banks.
The packed values come from one synthetic matrix per shape. BFP8 embeddings, lm_head
and KV cache are allocated as real DRAM buffers of the exact size.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ttnn  # noqa: E402
import stack_matmul as S  # noqa: E402
from bench_compressed_matmul import timed  # noqa: E402
from bench_down_accuracy import err, thermal  # noqa: E402
from bench_stack_8b import SHAPES, trace_ms  # noqa: E402
from bfp import FMT_INDEX, PROJS, qdq, qdq_bfp2_mse  # noqa: E402

H, FF, KV, NL, V = 8192, 28672, 1024, 80, 128256
DIMS = {"q_proj": (H, H), "k_proj": (H, KV), "v_proj": (H, KV), "o_proj": (H, H),
        "gate_proj": (H, FF), "up_proj": (H, FF), "down_proj": (FF, H)}


def resample(src, K, N, banks=8, share=None):
    """Map an 8B assignment onto a 70B grid with the same BFP4 share, balanced per bank."""
    kt, nt = K // 32, N // 32
    if share is None:
        share = float((src == FMT_INDEX["bfp4"]).mean())
    ri = (np.arange(kt) * src.shape[0]) // kt
    ci = (np.arange(nt) * src.shape[1]) // nt
    grid = (src[ri][:, ci] == FMT_INDEX["bfp4"]).astype(np.float64)
    rng = np.random.default_rng(int(src.sum()) + K + N)
    score = grid + rng.random(grid.shape) * 0.5
    out = np.full((kt, nt), FMT_INDEX["bfp2"], np.int8)
    per = nt // banks
    total = int(round(share * kt * nt))
    for b in range(banks):
        k = total // banks + (1 if b < total % banks else 0)
        s = score[:, b * per:(b + 1) * per].ravel()
        m = np.zeros(s.size, bool)
        if k:
            m[np.argpartition(-s, k - 1)[:k]] = True
        out[:, b * per:(b + 1) * per][m.reshape(kt, per)] = FMT_INDEX["bfp4"]
    return out


def bfp8_bytes(n):
    return n // 1024 * 1088


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--layers", type=int, default=NL)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--cpb", type=int, default=4)
    ap.add_argument("--sbk", type=int, default=32)
    ap.add_argument("--fp32", action="store_true", help="fp32 destination accumulation for every group")
    ap.add_argument("--down-cfg", default="{}")
    ap.add_argument("--kv", type=int, default=4096)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    lay = np.load(args.layout)
    res = {"recipe": args.recipe, "layers": args.layers, "thermal_before": thermal(), "groups": {}, "checks": []}
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=256 << 20)
    try:
        res["dram_total"] = S.dram_total(dev)
        res["dram_start"] = S.dram_used(dev)
        stacks, fns = [], []
        elems = 0
        for name, projs in SHAPES.items():
            K, N = DIMS[projs[0]]
            cfg = dict(cpb=args.cpb, sbk=args.sbk, fp32=args.fp32)
            if name == "down":
                cfg.update(json.loads(args.down_cfg))
            g = S.Geometry(dev, K, N, **cfg)
            x = torch.randn(1, K).to(torch.bfloat16)
            g.set_input(x)
            w = torch.randn(K, N) * 0.02
            q2, q4 = qdq_bfp2_mse(w), qdq(w, "bfp4")
            del w
            # Pack once per distinct assignment pattern; reuse within a chunk for speed.
            keys = [(li, p) for p in projs for li in range(args.layers)]
            A = [resample(lay[f"{(li * 32) // NL}.{p}.a"], K, N) for li, p in keys]
            elems += K * N * len(keys)
            t0 = time.time()
            group = []
            for c0 in range(0, len(keys), args.chunk):
                sub = A[c0:c0 + args.chunk]
                # Every matrix in a chunk shares the first matrix's exact tile pattern so the
                # packed bytes are valid for that assignment.
                li0, p0 = keys[c0]
                avg = float(np.mean([(a == FMT_INDEX["bfp4"]).mean() for a in sub]))
                a0 = resample(lay[f"{(li0 * 32) // NL}.{p0}.a"], K, N, share=avg)
                m = torch.from_numpy(a0 == FMT_INDEX["bfp4"]).repeat_interleave(32, 0).repeat_interleave(32, 1)
                enc = torch.where(m, q4, q2)
                del m
                packed = S.pack_matrix(enc, a0)
                st = S.Stack(g, [a0] * len(sub), (packed for _ in sub))
                if c0 == 0:
                    st.run(0, 1)()
                    ttnn.synchronize_device(dev)
                    c = dict(group=name, K=K, N=N, **err(g.output(), x.float() @ enc))
                    res["checks"].append(c)
                    print(json.dumps(c), flush=True)
                    if not c["finite"] or c["pcc"] < 0.99:
                        raise SystemExit("bad output")
                del enc, packed
                group.append(st)
            del q2, q4
            gc.collect()
            gf = [st.run() for st in group]
            ms = trace_ms(dev, gf, 3)
            res["groups"][name] = dict(K=K, N=N, matrices=len(keys), ms=ms, cfg=cfg,
                                       weight_bytes=sum(s.weight_bytes for s in group),
                                       meta_bytes=sum(s.meta_bytes for s in group),
                                       target_bpw=float(sum(S.TILE_BYTES[a].sum() for a in A) * 8 / (K * N * len(A))))
            res["groups"][name]["bpw"] = res["groups"][name]["weight_bytes"] * 8 / (K * N * len(A))
            print(name, round(time.time() - t0), "s", json.dumps(res["groups"][name]), flush=True)
            stacks.append((g, group))
            fns += gf
            if any(thermal().values()):
                raise SystemExit("thermal trip")

        res["body_dram"] = S.dram_used(dev)
        res["body_weight_bytes"] = sum(v["weight_bytes"] for v in res["groups"].values())
        res["body_meta_bytes"] = sum(v["meta_bytes"] for v in res["groups"].values())
        res["body_bpw"] = res["body_weight_bytes"] * 8 / elems

        def alloc(nbytes):
            per = S.align(nbytes // 8)
            return S.dram_buffer(dev, np.zeros((8, per), np.uint8))
        before = S.dram_used(dev)
        emb = alloc(bfp8_bytes(V * H))
        head = alloc(bfp8_bytes(V * H))
        ttnn.synchronize_device(dev)
        res["head_embed_bytes"] = S.dram_used(dev) - before
        res["kv"] = {}
        for ctx in sorted({2048, args.kv}):
            before = S.dram_used(dev)
            kv = alloc(bfp8_bytes(NL * 2 * KV * ctx))
            ttnn.synchronize_device(dev)
            res["kv"][ctx] = dict(bytes=S.dram_used(dev) - before, total=S.dram_used(dev))
            if ctx != args.kv:
                ttnn.deallocate(kv)
        res["dram_used"] = S.dram_used(dev)
        ms = trace_ms(dev, fns, 5)
        res["ms"] = ms
        res["tok_s"] = 1e3 / ms
        res["gbps"] = res["body_weight_bytes"] / (ms * 1e-3) / 1e9
        print(json.dumps({k: v for k, v in res.items() if k not in ("groups", "checks")}), flush=True)
    finally:
        ttnn.close_mesh_device(dev)
        res["thermal_after"] = thermal()
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
