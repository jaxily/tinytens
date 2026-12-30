"""Card 0 compressed-matmul check and resident-weight timing for Qwen3.8-27B.

Loads bank streams already written in device order. Does not call the ttnn BFP packer.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "probes"))
import ttnn  # noqa: E402
import stack_matmul as S  # noqa: E402
from reference import Qwen38Ref  # noqa: E402
from verify_card_layout import decode_matrix  # noqa: E402


def load_banks(packed, layer, name):
    path = os.path.join(packed, f"layer{layer}.safetensors")
    with safe_open(path, "pt") as h:
        parts = [h.get_tensor(f"{name}.bank{b}").numpy() for b in range(8)]
    with safe_open(os.path.join(packed, f"layer{layer}.fmt.safetensors"), "pt") as h:
        fmt = h.get_tensor(name).numpy()
    return parts, fmt


def rel(a, b):
    a = np.asarray(a, np.float64).reshape(-1)
    b = np.asarray(b, np.float64).reshape(-1)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packed", default=os.path.join(ROOT, "weights/qwen38_27b_55bpw_card"))
    ap.add_argument("--src", default=os.path.join(ROOT, "weights/qwen38_27b_src"))
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--name", default="linear_attn.in_proj_qkv.weight")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    parts, fmt = load_banks(a.packed, a.layer, a.name)
    w_kn = decode_matrix(os.path.join(a.packed, f"layer{a.layer}.safetensors"), a.name, fmt)
    K, N = w_kn.shape
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, K)).astype(np.float32)
    gold = x @ w_kn

    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        geo = S.Geometry(dev, K, N, cpb=4, fp32=True, fidelity=ttnn.MathFidelity.HiFi4)
        before = S.dram_used(dev)
        stack = S.Stack(geo, [fmt], [parts])
        dram = S.dram_used(dev) - before
        geo.set_input(torch.from_numpy(x))
        run = stack.run(0, 1)
        run()
        ttnn.synchronize_device(dev)
        y = geo.output().numpy()
        err = rel(y, gold)
        yy=np.asarray(y,np.float64).reshape(-1); gg=np.asarray(gold,np.float64).reshape(-1)
        pcc=float(np.corrcoef(yy, gg)[0,1])
        print("pcc", pcc, "y0", yy[:4], "g0", gg[:4], flush=True)
        # timed repeats
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            run()
        ttnn.synchronize_device(dev)
        dt = (time.perf_counter() - t0) / iters
        res = dict(layer=a.layer, name=a.name, K=int(K), N=int(N), rel_err=err,
                   dram_bytes=int(dram), dram_total_gib=S.dram_total(dev) / 2**30,
                   matmul_ms=dt * 1e3, weight_bytes=int(stack.weight_bytes))
        print(json.dumps(res, indent=1), flush=True)
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)
        stack.free()
        geo.free()
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
