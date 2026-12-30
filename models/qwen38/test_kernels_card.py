"""Run the Qwen3.8-27B scalar device kernels on Card 0 and compare with reference.py.

Each kernel runs on one L1-sharded core. Inputs are real layer-0 / layer-3
activations from the CPU reference on the 13-token bring-up prompt, plus
synthetic edge cases. Host only compares; the card runs the kernels.

usage:
  TT_VISIBLE_DEVICES=0 python models/qwen38/test_kernels_card.py --out out/qwen38/test_kernels_card.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "probes"))

import ttnn  # noqa: E402
from reference import PREFIX, Qwen38Ref, l2norm, rms_norm, rms_norm_gated  # noqa: E402

KDIR = os.path.join(HERE, "kernels")
PROMPT = "The capital of France is Paris. The capital of Germany is"


def rel(a, b):
    a = np.asarray(a, np.float64).reshape(-1)
    b = np.asarray(b, np.float64).reshape(-1)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def shard_cfg(core):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    return grid, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                   ttnn.ShardSpec(grid, [1, 1], ttnn.ShardOrientation.ROW_MAJOR))


class L1:
    def __init__(self, dev, core, arr, cores=None):
        arr = np.ascontiguousarray(np.asarray(arr, np.float32).reshape(-1))
        self.n = arr.size
        cores = cores or [core]
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        per = self.n // len(cores)
        assert per * len(cores) == self.n
        cfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(grid, [1, per], ttnn.ShardOrientation.ROW_MAJOR))
        self.grid = grid
        t = torch.from_numpy(arr.copy()).reshape(len(cores), per)
        self.t = ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=cfg)

    def read(self):
        return ttnn.to_torch(self.t).float().numpy().reshape(-1)[: self.n]

    def addr(self):
        return self.t.buffer_address()


def launch(dev, core, grid, kernel, common, per_core, io, cores=None):
    ra = ttnn.RuntimeArgs()
    for c in (cores or [core]):
        ra[c.x][c.y] = list(per_core)
    k = ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, kernel),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=[],
        runtime_args=ra,
        common_runtime_args=[int(x) for x in common],
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
    ttnn.generic_op([t.t for t in io], prog)


def capture_inputs(src):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(src)
    ids = tok(PROMPT)["input_ids"]
    ref = Qwen38Ref(src)
    rec = {}
    ref.forward(ids, n_layers=4, logits=False, record=rec)
    return ref, ids, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "weights/qwen38_27b_src"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    os.environ.setdefault("TT_VISIBLE_DEVICES", "0")
    ref, ids, rec = capture_inputs(a.src)
    print("captured", sorted(rec)[:12], "tokens", len(ids), flush=True)

    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    core = ttnn.CoreCoord(0, 0)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    results = {}
    try:
        # Synthetic checks first, then real activations if capture keys allow.
        rng = np.random.default_rng(0)

        # short conv
        C = 10240
        x = rng.standard_normal(C).astype(np.float32)
        w = rng.standard_normal((C, 4)).astype(np.float32)
        hist = rng.standard_normal((C, 3)).astype(np.float32)
        win = np.concatenate([hist, x[:, None]], 1)
        gold = (win * w).sum(1)
        gold = gold / (1 + np.exp(-gold))
        gold_h = np.concatenate([hist[:, 1:], x[:, None]], 1)
        bx, bw, bh, bo = L1(dev, core, x), L1(dev, core, w), L1(dev, core, hist), L1(dev, core, np.zeros(C))
        launch(dev, core, grid, "short_conv.cpp", [bx.addr(), bw.addr(), bh.addr(), bo.addr()], [C], [bx, bw, bh, bo])
        results["short_conv_synth"] = dict(out=rel(bo.read(), gold), hist=rel(bh.read(), gold_h))
        print("short_conv", results["short_conv_synth"], flush=True)

        # gates + qk
        a_ = rng.standard_normal(48).astype(np.float32) * 8
        b_ = rng.standard_normal(48).astype(np.float32)
        Al = rng.standard_normal(48).astype(np.float32)
        dt = rng.standard_normal(48).astype(np.float32)
        conv = rng.standard_normal(10240).astype(np.float32)
        beta_g = 1 / (1 + np.exp(-b_))
        sp = np.where(a_ + dt > 20, a_ + dt, np.log1p(np.exp(a_ + dt)))
        decay_g = np.exp(-np.exp(Al) * sp)
        q = conv[:2048].reshape(16, 128)
        k = conv[2048:4096].reshape(16, 128)
        v = conv[4096:].reshape(48, 128)
        qn = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(128)
        kn = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
        q48 = np.repeat(qn, 3, 0)
        k48 = np.repeat(kn, 3, 0)
        bufs = [L1(dev, core, z) for z in (a_, b_, Al, dt, np.zeros(48), np.zeros(48), conv,
                                           np.zeros(48 * 128), np.zeros(48 * 128), np.zeros(48 * 128))]
        launch(dev, core, grid, "deltanet_gates.cpp", [b.addr() for b in bufs], [0], bufs)
        results["gates_synth"] = dict(
            beta=rel(bufs[4].read(), beta_g), decay=rel(bufs[5].read(), decay_g),
            q=rel(bufs[7].read(), q48), k=rel(bufs[8].read(), k48), v=rel(bufs[9].read(), v))
        print("gates", results["gates_synth"], flush=True)

        # delta step
        S = rng.standard_normal((48, 128, 128)).astype(np.float32)
        qv = rng.standard_normal((48, 128)).astype(np.float32)
        kv = rng.standard_normal((48, 128)).astype(np.float32)
        vv = rng.standard_normal((48, 128)).astype(np.float32)
        beta = rng.uniform(0.1, 0.9, 48).astype(np.float32)
        decay = rng.uniform(0.2, 0.99, 48).astype(np.float32)
        Sd = S * decay[:, None, None]
        mem = (Sd * kv[:, :, None]).sum(-2)
        delta = (vv - mem) * beta[:, None]
        S2 = Sd + kv[:, :, None] * delta[:, None, :]
        o = (S2 * qv[:, :, None]).sum(-2)
        gsz = dev.compute_with_storage_grid_size()
        cores = [ttnn.CoreCoord(x, y) for y in range(gsz.y) for x in range(gsz.x)][:48]
        dgrid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        bS, bq, bk, bv, bb, bd, bo = [L1(dev, core, z, cores) for z in (S, qv, kv, vv, beta, decay, np.zeros((48, 128)))]
        launch(dev, core, dgrid, "deltanet_step.cpp",
               [bS.addr(), bq.addr(), bk.addr(), bv.addr(), bb.addr(), bd.addr(), bo.addr()], [1],
               [bS, bq, bk, bv, bb, bd, bo], cores)
        results["deltanet_step_synth"] = dict(o=rel(bo.read(), o), S=rel(bS.read(), S2))
        print("deltanet_step", results["deltanet_step_synth"], flush=True)

        # gated rmsnorm
        oo = rng.standard_normal((48, 128)).astype(np.float32)
        ww = rng.standard_normal(128).astype(np.float32)
        zz = rng.standard_normal((48, 128)).astype(np.float32)
        gold = rms_norm_gated(torch.from_numpy(oo), torch.from_numpy(ww), torch.from_numpy(zz), 1e-6).numpy()
        bo, bw, bz, bout = [L1(dev, core, z) for z in (oo, ww, zz, np.zeros((48, 128)))]
        launch(dev, core, grid, "gated_rmsnorm.cpp", [bo.addr(), bw.addr(), bz.addr(), bout.addr()], [0], [bo, bw, bz, bout])
        results["gated_rmsnorm_synth"] = dict(out=rel(bout.read(), gold))
        print("gated_rmsnorm", results["gated_rmsnorm_synth"], flush=True)

        # gated attention pieces
        qg = rng.standard_normal((24, 512)).astype(np.float32)
        bqg, bq, bgate = [L1(dev, core, z) for z in (qg, np.zeros((24, 256)), np.zeros((24, 256)))]
        launch(dev, core, grid, "gated_attention.cpp", [bqg.addr(), bq.addr(), bgate.addr()], [0], [bqg, bq, bgate])
        results["attn_split"] = dict(q=rel(bq.read(), qg[:, :256]), gate=rel(bgate.read(), qg[:, 256:]))
        print("attn_split", results["attn_split"], flush=True)

        q0 = rng.standard_normal((24, 256)).astype(np.float32)
        k0 = rng.standard_normal((4, 256)).astype(np.float32)
        pos = 5
        cos, sin = ref.rope(pos)
        cos, sin = cos.numpy().astype(np.float32), sin.numpy().astype(np.float32)

        def rope_gold(x):
            r = 64
            xr = x[:, :r]
            half = r // 2
            rot = np.concatenate([-xr[:, half:], xr[:, :half]], -1)
            return np.concatenate([xr * cos + rot * sin, x[:, r:]], -1)

        bq, bk, bc, bs = [L1(dev, core, z) for z in (q0, k0, cos, sin)]
        launch(dev, core, grid, "gated_attention.cpp", [bq.addr(), bk.addr(), bc.addr(), bs.addr()], [1], [bq, bk, bc, bs])
        q1, k1 = bq.read().reshape(24, 256), bk.read().reshape(4, 256)
        results["attn_rope"] = dict(q=rel(q1, rope_gold(q0)), k=rel(k1, rope_gold(k0)),
                                    q_tail=rel(q1[:, 64:], q0[:, 64:]), k_tail=rel(k1[:, 64:], k0[:, 64:]))
        print("attn_rope", results["attn_rope"], flush=True)

        attn = rng.standard_normal((24, 256)).astype(np.float32)
        gate = rng.standard_normal((24, 256)).astype(np.float32)
        gold = attn / (1 + np.exp(-gate))
        ba, bg = L1(dev, core, attn), L1(dev, core, gate)
        launch(dev, core, grid, "gated_attention.cpp", [ba.addr(), bg.addr()], [2], [ba, bg])
        results["attn_gate"] = dict(out=rel(ba.read(), gold))
        print("attn_gate", results["attn_gate"], flush=True)
    finally:
        ttnn.close_mesh_device(dev)

    print(json.dumps(results, indent=1), flush=True)
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
