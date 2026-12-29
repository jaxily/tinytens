"""Full 32-layer Llama-3.1-8B decode weight-matmul stack on one Blackhole card.

All 7 linear projections of all 32 layers are resident in DRAM. The compressed
recipe runs on the multi-layer variant of DRAMStreamingMatmulCompressed; the
baselines are stock ttnn.matmul with bfloat8_b and bfloat4_b weights. Only the
weight matmuls are timed (M = 1); attention, norms and the lm_head are excluded.
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ttnn  # noqa: E402
import stack_matmul as S  # noqa: E402
from bench_compressed_matmul import DEFAULT_SNAP, timed  # noqa: E402
from bench_down_accuracy import err, load_matrix, thermal  # noqa: E402
from bfp import PROJS, Weights, proj_name, qdq  # noqa: E402

SHAPES = {"qkv_o": ["q_proj", "o_proj"], "kv": ["k_proj", "v_proj"], "gu": ["gate_proj", "up_proj"], "down": ["down_proj"]}


def trace_ms(dev, fns, reps=5):
    for f in fns:
        f()
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for f in fns:
        f()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        best = min(best, time.perf_counter() - t0)
    ttnn.release_trace(dev, tid)
    return best * 1e3


def compressed(dev, args):
    lay = np.load(args.layout)
    stacks, checks, per = [], [], {}
    base = S.dram_used(dev)
    for name, projs in SHAPES.items():
        keys = [(li, p) for li in range(args.layers) for p in projs]
        A = [lay[f"{li}.{p}.a"] for li, p in keys]
        K, N = A[0].shape[0] * 32, A[0].shape[1] * 32
        cfg = dict(cpb=args.cpb, sbk=args.sbk, fp32=args.fp32)
        if name == "down":
            cfg.update(json.loads(args.down_cfg))
        g = S.Geometry(dev, K, N, **cfg)
        x = torch.randn(1, K).to(torch.bfloat16)
        g.set_input(x)
        refs = {}

        def it():
            for i, (li, p) in enumerate(keys):
                saved = torch.load(os.path.join(args.weights, f"{li}.pt"), mmap=True)
                enc, a = load_matrix(lay, saved, li, p)
                if li in (0, args.layers // 2, args.layers - 1):
                    refs[i] = (li, p, x.float() @ enc)
                yield S.pack_matrix(enc, a)
        t0 = time.time()
        st = S.Stack(g, A, it())
        print(name, "packed", round(time.time() - t0, 1), "s", st.weight_bytes, flush=True)
        for i, (li, p, r) in refs.items():
            st.run(i, 1)()
            ttnn.synchronize_device(dev)
            c = dict(layer=li, proj=p, **err(g.output(), r))
            checks.append(c)
            if not c["finite"] or c["pcc"] < 0.99:
                raise SystemExit(f"bad output {c}")
        fn = st.run()
        per[name] = dict(K=K, N=N, matrices=len(keys), ms=timed(dev, fn, 10), weight_bytes=st.weight_bytes,
                         meta_bytes=st.meta_bytes, cfg=cfg)
        print(name, json.dumps(per[name]), flush=True)
        stacks.append((g, st, fn))
        gc.collect()
    total = trace_ms(dev, [f for _, _, f in stacks])
    used = S.dram_used(dev) - base
    wb = sum(st.weight_bytes for _, st, _ in stacks)
    mb = sum(st.meta_bytes for _, st, _ in stacks)
    for g, st, _ in stacks:
        st.free(); g.free()
    return dict(name=args.recipe, ms=total, tok_s=1e3 / total, weight_bytes=wb, meta_bytes=mb, dram_bytes=used,
                gbps=wb / (total * 1e-3) / 1e9, groups=per, checks=checks)


def stock(dev, args, dt, fmt):
    W = Weights(args.snap)
    base = S.dram_used(dev)
    xs, ws, checks = {}, [], []
    for li in range(args.layers):
        for p, _ in PROJS:
            w = W.kn(proj_name(li, p))
            K, N = w.shape
            if K not in xs:
                x = torch.randn(1, K).to(torch.bfloat16)
                xs[K] = (x, ttnn.from_torch(x.reshape(1, 1, 1, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev))
            wt = ttnn.from_torch(w, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
            if li == args.layers // 2:
                x, xt = xs[K]
                y = ttnn.to_torch(ttnn.matmul(xt, wt)).reshape(1, N).float()
                checks.append(dict(layer=li, proj=p, **err(y, x.float() @ qdq(w, fmt))))
            ws.append((xs[K][1], wt))
        gc.collect()
    ttnn.synchronize_device(dev)
    used = S.dram_used(dev) - base
    fns = [(lambda x=x, w=w: ttnn.matmul(x, w)) for x, w in ws]
    total = trace_ms(dev, fns)
    for _, w in ws:
        ttnn.deallocate(w)
    for _, xt in xs.values():
        ttnn.deallocate(xt)
    return dict(name=f"ttnn_{fmt}", ms=total, tok_s=1e3 / total, weight_bytes=used, dram_bytes=used,
                gbps=used / (total * 1e-3) / 1e9, checks=checks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default=DEFAULT_SNAP)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--cpb", type=int, default=4)
    ap.add_argument("--sbk", type=int, default=32)
    ap.add_argument("--fp32", action="store_true", help="fp32 destination accumulation for every group")
    ap.add_argument("--down-cfg", default="{}")
    ap.add_argument("--skip-stock", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    res = {"layers": args.layers, "thermal_before": thermal(), "runs": []}
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=256 << 20)
    try:
        res["dram_total"] = S.dram_total(dev)
        r = compressed(dev, args)
        res["runs"].append(r); print(json.dumps({k: v for k, v in r.items() if k not in ("checks", "groups")}), flush=True)
        if not args.skip_stock:
            for dt, fmt in ((ttnn.bfloat8_b, "bfp8"), (ttnn.bfloat4_b, "bfp4")):
                r = stock(dev, args, dt, fmt)
                res["runs"].append(r); print(json.dumps({k: v for k, v in r.items() if k != "checks"}), flush=True)
                if any(thermal().values()):
                    raise SystemExit("thermal trip")
    finally:
        ttnn.close_mesh_device(dev)
        res["thermal_after"] = thermal()
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
