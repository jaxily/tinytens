"""Compare independent and round-robin DRAM streaming on real packed 70B layers."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ttnn  # noqa: E402
import stack_matmul as S  # noqa: E402
from bfp import pcc  # noqa: E402
from decode_8b_card import GROUPS, capture, check_thermal, fuse, trace_ms  # noqa: E402
from decode_fused import Fused  # noqa: E402
from decode_llama_card import reference  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packed", required=True)
    ap.add_argument("--layers", default="0,40")
    ap.add_argument("--sbk", default="64")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    layers = [int(v) for v in args.layers.split(",")]
    meta = json.load(open(os.path.join(args.packed, "packed.json")))
    nc = meta["cores"]
    lay = dict(np.load(os.path.join(args.packed, "layout.npz")))
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    res = []
    try:
        for name, projs in GROUPS.items():
            A = [fuse([lay[f"{li}.{p}.a"] for p in projs], nc) for li in layers]
            K, N = A[0].shape[0] * 32, A[0].shape[1] * 32
            x = torch.randn(K).to(torch.bfloat16)
            parts = []
            for li in layers:
                d = torch.load(os.path.join(args.packed, f"{li}.pt"), mmap=True)
                parts.append([d[name][b].numpy().copy() for b in range(8)])
            ref = reference(x.float(), (parts[0], A[0]))
            first = None
            for sbk in map(int, args.sbk.split(",")):
                g = S.Geometry(dev, K, N, cpb=nc // 8, sbk=sbk, fp32=True)
                st = S.Stack(g, A, iter(parts))
                g.set_input(x)
                for ring in (True, False):
                    g.ring = ring
                    f = Fused(g)
                    f(st, 0)
                    y = g.output().reshape(-1)
                    first = y.clone() if first is None else first
                    reps = max(1, 8 // len(layers))
                    tid = capture(dev, lambda: [f(st, i) for _ in range(reps) for i in range(len(layers))])
                    ms = trace_ms(dev, tid) / reps
                    ttnn.release_trace(dev, tid)
                    r = dict(group=name, K=K, N=N, sbk=sbk, ring=ring, us=ms * 1e3 / len(layers),
                             gbps=st.weight_bytes / (ms * 1e6), pcc=pcc(y, ref),
                             rel_err=float((y - ref).norm() / ref.norm()), identical=bool(torch.equal(y, first)))
                    res.append(r)
                    print(json.dumps(r), flush=True)
                    ttnn.deallocate(f.tab)
                st.free()
                g.free()
                check_thermal()
    finally:
        ttnn.close_mesh_device(dev)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
