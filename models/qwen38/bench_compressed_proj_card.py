"""Upload Qwen3.8-27B card-layout projections to Card 0 DRAM and time one token of matmuls.

This is a projection-only benchmark, not full decode. Weights stay compressed in DRAM.
"""
from __future__ import annotations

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

PACKED = os.path.join(ROOT, "weights/qwen38_27b_55bpw_card")


def load_one(layer, name):
    with safe_open(os.path.join(PACKED, f"layer{layer}.safetensors"), "pt") as h:
        parts = [h.get_tensor(f"{name}.bank{b}").numpy() for b in range(8)]
    with safe_open(os.path.join(PACKED, f"layer{layer}.fmt.safetensors"), "pt") as h:
        fmt = h.get_tensor(name).numpy()
    return parts, fmt


def main():
    torch.set_num_threads(2)
    items = []
    for i in range(64):
        with safe_open(os.path.join(PACKED, f"layer{i}.fmt.safetensors"), "pt") as h:
            names = list(h.keys())
        for name in names:
            items.append((i, name))
    print("matrices", len(items), flush=True)

    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    stacks = []
    try:
        base = S.dram_used(dev)
        geos = {}
        for n, (i, name) in enumerate(items):
            parts, fmt = load_one(i, name)
            K, N = fmt.shape[0] * 32, fmt.shape[1] * 32
            if (K, N) not in geos:
                sbk = 32 if (K // 32) % 32 == 0 else 16
                geos[(K, N)] = S.Geometry(dev, K, N, cpb=4, sbk=sbk, fp32=True, fidelity=ttnn.MathFidelity.HiFi4)
            geo = geos[(K, N)]
            stack = S.Stack(geo, [fmt], [parts])
            stacks.append((geo, stack, K))
            del parts
            if n % 40 == 0:
                print("uploaded", n, "dram_gib", (S.dram_used(dev) - base) / 2**30, flush=True)
        used = S.dram_used(dev) - base
        # warmup + time one pass over every projection, one matrix at a time
        for geo, stack, K in stacks:
            geo.set_input(torch.zeros(1, K))
            stack.run(0, 1)()
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        n = 0
        for geo, stack, K in stacks:
            for j in range(stack.n):
                stack.run(0, 1)()
                n += 1
        ttnn.synchronize_device(dev)
        dt = time.perf_counter() - t0
        res = dict(
            matrices=n,
            projection_pass_s=dt,
            projection_only_tok_s_upper=1.0 / dt,
            dram_used_bytes=int(used),
            dram_used_gib=used / 2**30,
            dram_total_gib=S.dram_total(dev) / 2**30,
            note="Projection matmuls only, dispatched one matrix at a time from the host. Not full-model decode and not a trace.",
        )
        print(json.dumps(res, indent=1), flush=True)
        json.dump(res, open(os.path.join(ROOT, "out/qwen38/bench_compressed_proj_card.json"), "w"), indent=1)
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
