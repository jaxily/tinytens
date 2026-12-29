"""Step 3: real CompressedTensor DRAM-streaming matmul on one Blackhole card.

Uses tt-metal's DRAMStreamingMatmulCompressed micro-op on a real Llama-3.1-8B
gate_proj weight. The micro-op rebuilds its metadata on every Python call, so the
built program is captured once and replayed inside a device trace to time only
the kernel. Baselines: plain ttnn.matmul with bfloat8_b / bfloat4_b weights.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ttnn  # noqa: E402
from bfp import (  # noqa: E402
    FMT_INDEX, Weights, assemble, assign, assign_bytes, pcc, proj_name, qdq, qdq_bfp2_mse, tile_pcc,
)
from models.demos.deepseek_v3_b1.compressed_tensor import CompressedTensor  # noqa: E402
import models.demos.deepseek_v3_b1.micro_ops.dram_streaming_matmul_compressed.op as dsm  # noqa: E402
from models.demos.deepseek_v3_b1.tests.unit_tests.test_dram_streaming_matmul import shuffle_tensor_tiles  # noqa: E402

DEFAULT_SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct/snapshots/"
    "a2856192dd7c25b842431f39c179a6c2c2f627d1"
)


def dram_used(dev) -> int:
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
    return int(mv.total_bytes_allocated_per_bank) * int(mv.num_banks)


def timed(dev, fn, iters):
    fn()
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(iters):
        fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        best = min(best, time.perf_counter() - t0)
    ttnn.release_trace(dev, tid)
    return best / iters * 1e3


def shuffle_assignment(a2d, banks):
    # Same permutation as shuffle_tensor_tiles, applied to the tile-format grid.
    t = torch.from_numpy(a2d.astype(np.float32)).repeat_interleave(32, 0).repeat_interleave(32, 1)
    s = shuffle_tensor_tiles(t, 32, banks)
    return s[::32, ::32].to(torch.int8).numpy()


def run_ct(dev, x, w, enc, a2d, cpb, sbk, iters):
    M, K = x.shape
    N = w.shape[1]
    prim = dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    banks = len(prim)
    cores = [ttnn.CoreCoord(c.x + o, c.y) for c in prim for o in range(cpb)]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    dg = dev.dram_grid_size()
    dgrid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dg.x - 1, dg.y - 1))])
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                           ttnn.ShardSpec(dgrid, [K, N // banks], ttnn.ShardOrientation.ROW_MAJOR))
    before = dram_used(dev)
    ct = CompressedTensor.from_bspm(shuffle_tensor_tiles(enc, 32, banks), shuffle_assignment(a2d, banks),
                                    device=dev, memory_config=mc)
    ttnn.synchronize_device(dev)
    nbytes = dram_used(dev) - before
    data_bytes = int(np.prod(list(ct.get_data_tensor().shape)))
    tile = ttnn.Tile([M, 32])
    amc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                            ttnn.ShardSpec(grid, [M, K], ttnn.ShardOrientation.ROW_MAJOR))
    omc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                            ttnn.ShardSpec(grid, [M, N // len(cores)], ttnn.ShardOrientation.ROW_MAJOR))
    at = ttnn.from_torch(x.repeat(len(cores), 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=amc, tile=tile)
    ot = ttnn.from_torch(torch.zeros(M, N, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                         device=dev, memory_config=omc, tile=tile)
    cap = {}
    orig = ttnn.generic_op

    def grab(io, prog):
        cap["io"], cap["prog"] = io, prog
        return orig(io, prog)

    dsm.ttnn.generic_op = grab
    try:
        dsm.DRAMStreamingMatmulCompressed.op(at, ct, ot, subblock_k=sbk, cores_per_bank=cpb)
    finally:
        dsm.ttnn.generic_op = orig
    y = ttnn.to_torch(ot).reshape(M, N).float()
    ms = timed(dev, lambda: orig(cap["io"], cap["prog"]), iters)
    cap.clear()
    ttnn.deallocate(at)
    ttnn.deallocate(ot)
    ct.deallocate()
    return y, nbytes, data_bytes, ms



def bench_recipe(args):
    """Replay a saved recipe's exact tile assignment on every matrix of one decoder layer."""
    import bfp
    lay = np.load(args.layout)
    saved = torch.load(os.path.join(args.weights, f"{args.layer}.pt"), mmap=True)
    W = Weights(args.snap)
    cpb, sbk = map(int, args.recipe_config.split(":"))
    res = []
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    try:
        for p in args.projs.split(","):
            key = f"{args.layer}.{p}"
            a2d = lay[key + ".a"]
            w = W.kn(proj_name(args.layer, p))
            enc = saved[p].float().T.contiguous()
            x = torch.randn(1, w.shape[0]).to(torch.bfloat16)
            ref = x.float() @ w
            if key + ".k" in lay:
                ko = torch.from_numpy(lay[key + ".k"].astype(np.int64))
                w, enc, x = w[ko], enc[ko], x[:, ko]
            if key + ".n" in lay:
                no = torch.from_numpy(lay[key + ".n"].astype(np.int64))
                w, enc, ref = w[:, no], enc[:, no], ref[:, no]
            w, enc, x = w.contiguous(), enc.contiguous(), x.contiguous()
            # Confirm the stored values survive re-packing in their assigned format.
            drift = {}
            for f, i in FMT_INDEX.items():
                m = torch.from_numpy(a2d.ravel() == i)
                if m.any():
                    rq = bfp.to_tiles(qdq(enc, f))[m]
                    drift[f] = float((rq != bfp.to_tiles(enc)[m]).float().mean())
            qref = x.float() @ enc
            try:
                y, nb, db, ms = run_ct(dev, x, w, enc, a2d, cpb, sbk, args.iters)
                r = dict(name=f"{args.recipe}.{p}", layer=args.layer, K=w.shape[0], N=w.shape[1], cores_per_bank=cpb,
                         subblock_k=sbk, dram_bytes=nb, data_bytes=db, packed_bytes=assign_bytes(a2d.ravel()),
                         bpw=nb * 8 / w.numel(), ms=ms, gbps=nb / (ms * 1e-3) / 1e9, packed_gbps=assign_bytes(a2d.ravel()) / (ms * 1e-3) / 1e9,
                         finite=bool(y.isfinite().all()), pcc_vs_fp32=pcc(y, ref), pcc_vs_qref=pcc(y, qref),
                         rel_err_vs_qref=float((y - qref).norm() / qref.norm()), repack_mismatch=drift,
                         tiles={f: int((a2d == i).sum()) for f, i in FMT_INDEX.items() if (a2d == i).any()})
            except Exception as e:
                r = dict(name=f"{args.recipe}.{p}", error=repr(e)[:500])
                res.append(r)
                print(json.dumps(r), flush=True)
                break
            res.append(r)
            print(json.dumps(r), flush=True)
            if not r["finite"]:
                break
            del w, enc
    finally:
        ttnn.close_mesh_device(dev)
        json.dump(res, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default=DEFAULT_SNAP)
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--threshold", type=float, default=0.88)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--configs", default="2:32,4:32")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layout", default="", help="recipe tile-assignment .npz from round3_8b.py")
    ap.add_argument("--weights", default="", help="directory of the recipe's saved per-layer weights")
    ap.add_argument("--recipe", default="recipe")
    ap.add_argument("--recipe-config", default="4:32")
    ap.add_argument("--projs", default="gate_proj,up_proj,down_proj,q_proj,o_proj")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    if args.layout:
        return bench_recipe(args)
    w = Weights(args.snap).kn(proj_name(args.layer, "gate_proj"))
    K, N = w.shape
    x = torch.randn(1, K).to(torch.bfloat16)
    ref = x.float() @ w
    qs = {f: qdq(w, f) for f in ("bfp2", "bfp4", "bfp8")}
    sc = {f: tile_pcc(w, qs[f]) for f in ("bfp2", "bfp4")}
    shape = (K // 32, N // 32)
    opt = qdq_bfp2_mse(w)
    mixed = assign(sc, args.threshold)
    # Force a handful of the least-compressible tiles to bfp8 so all three formats are exercised.
    mixed[np.argsort(sc["bfp4"].numpy())[:64]] = FMT_INDEX["bfp8"]
    variants = {
        "ct_bfp8": (w, np.full(shape, 0, np.int8), qs["bfp8"]),
        "ct_bfp4": (w, np.full(shape, 1, np.int8), qs["bfp4"]),
        "ct_bfp2": (w, np.full(shape, 2, np.int8), qs["bfp2"]),
        "ct_bfp2_mse": (opt, np.full(shape, 2, np.int8), opt),
        f"ct_mixed_{args.threshold}": (w, mixed.reshape(shape), assemble(qs, mixed)),
    }
    res = []
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    try:
        xt = ttnn.from_torch(x.reshape(1, 1, 1, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        for name, dt, f in (("ttnn_bfloat8_b", ttnn.bfloat8_b, "bfp8"), ("ttnn_bfloat4_b", ttnn.bfloat4_b, "bfp4")):
            before = dram_used(dev)
            wt = ttnn.from_torch(w, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
            ttnn.synchronize_device(dev)
            nb = dram_used(dev) - before
            y = ttnn.to_torch(ttnn.matmul(xt, wt)).reshape(1, N).float()
            ms = timed(dev, lambda: ttnn.matmul(xt, wt), args.iters)
            r = dict(name=name, dram_bytes=nb, bpw=nb * 8 / w.numel(), ms=ms, gbps=nb / (ms * 1e-3) / 1e9,
                     finite=bool(y.isfinite().all()), pcc_vs_fp32=pcc(y, ref), pcc_vs_qref=pcc(y, x.float() @ qs[f]))
            res.append(r)
            print(json.dumps(r), flush=True)
            ttnn.deallocate(wt)
        ttnn.deallocate(xt)
        for cfg in args.configs.split(","):
            cpb, sbk = map(int, cfg.split(":"))
            for name, (enc, a2d, qref) in variants.items():
                try:
                    y, nb, db, ms = run_ct(dev, x, w, enc, a2d, cpb, sbk, args.iters)
                    r = dict(name=name, cores_per_bank=cpb, subblock_k=sbk, dram_bytes=nb, data_bytes=db,
                             packed_bytes=assign_bytes(a2d.ravel()), bpw=nb * 8 / w.numel(), ms=ms,
                             gbps=nb / (ms * 1e-3) / 1e9, finite=bool(y.isfinite().all()),
                             pcc_vs_fp32=pcc(y, ref), pcc_vs_qref=pcc(y, x.float() @ qref),
                             rel_err_vs_qref=float((y - x.float() @ qref).norm() / (x.float() @ qref).norm()),
                             tiles={f: int((a2d == i).sum()) for f, i in FMT_INDEX.items() if (a2d == i).any()})
                except Exception as e:  # report and keep going
                    r = dict(name=name, cores_per_bank=cpb, subblock_k=sbk, error=repr(e)[:500])
                res.append(r)
                print(json.dumps(r), flush=True)
    finally:
        ttnn.close_mesh_device(dev)
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
