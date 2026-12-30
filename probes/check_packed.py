"""Run packed layers from pack_70b_stream.py on a card and compare with the CPU reference."""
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
from decode_8b_card import GROUPS, Layout, check_thermal, fuse, thermal  # noqa: E402
from pack_70b_stream import check_input  # noqa: E402
from decode_llama_card import Config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packed", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    cfg = Config(os.path.join(args.packed, "config.json"))
    meta = json.load(open(os.path.join(args.packed, "packed.json")))
    nc = meta["cores"]
    lay = Layout(os.path.join(args.packed, "layout.npz"), "bfp4", cfg.H)
    refdir = os.path.join(args.packed, "ref")
    compact = not os.path.isdir(refdir)
    if compact:
        refdir = os.path.join(args.packed, "check")
    layers = sorted(int(f[:-3]) for f in os.listdir(refdir) if f.endswith(".pt"))
    lay.validate(len(layers))
    res = {"packed": os.path.basename(args.packed.rstrip("/")), "device": os.environ.get("TT_VISIBLE_DEVICES"),
           "thermal_before": check_thermal(), "checks": []}
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    try:
        for name, projs in GROUPS.items():
            K = cfg.dims[projs[0]][0]
            N = sum(cfg.dims[p][1] for p in projs)
            g = S.Geometry(dev, K, N, cpb=nc // 8, sbk=64, fp32=True)
            x = check_input(K) if compact else torch.randn(K).to(torch.bfloat16)
            g.set_input(x)
            A = [fuse([lay.assign(li, p, *cfg.dims[p]) for p in projs], nc) for li in layers]
            parts = [[t.numpy() for t in torch.load(os.path.join(args.packed, f"{li}.pt"))[name]] for li in layers]
            st = S.Stack(g, A, iter(parts))
            for j, li in enumerate(layers):
                ref = torch.load(os.path.join(refdir, f"{li}.pt"), mmap=True)
                r = ref[name] if compact else fuse([(x.float() @ lay.matrix(ref, li, p))[None] for p in projs], nc)[0]
                st.run(j, 1)()
                y = g.output().reshape(-1)
                c = dict(layer=li, group=name, K=K, N=N, pcc=pcc(y, r), rel_err=float((y - r).norm() / r.norm()))
                res["checks"].append(c)
                print(json.dumps(c), flush=True)
                del ref
            st.free()
            g.free()
            check_thermal()
    finally:
        ttnn.close_mesh_device(dev)
        res["thermal_after"] = thermal()
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
