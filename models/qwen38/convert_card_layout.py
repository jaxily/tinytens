"""Convert Qwen3.8-27B weights to the Blackhole card byte layout, on the host only.

The earlier CPU pack (weights/qwen38_27b_55bpw) shared each block-float exponent
across 16 consecutive values along the input dimension K. The card stores weights
as [K, N] tiles and shares the exponent across a 16-value face row, i.e. along the
output dimension N. This script re-quantises along N with the device packer's
rounding (round to nearest, ties to even, shared exponent = max float exponent),
re-selects the BFP8/BFP4 tile mix for a 5.5 bpw body, and writes bank-ordered
bytes in the same layout as probes/stack_matmul.py pack_matrix.

It does not import ttnn: calling the ttnn BFP packer initialises the device
cluster, which must stay untouched while the overnight evals run.

Output directory weights/qwen38_27b_55bpw_card:
  layer{i}.safetensors   uint8 bank streams per projection, plus BF16 small tensors
  layer{i}.fmt.safetensors  uint8 tile formats [K/32, N/32] (0=BFP8, 1=BFP4)
  embed/lm_head bank streams (BFP8), norm
  packed.json
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_qwen38 import is_proj  # noqa: E402
from reference import PREFIX, ShardedWeights  # noqa: E402

TILE_BYTES = {0: 1088, 1: 576}  # format index 0 BFP8, 1 BFP4
BITS = {0: 7, 1: 3}
BANKS = 8


def bfp_encode(x: np.ndarray, fmt: int):
    """x: [T, 64, 16] float32 face rows. Returns (codes uint8 [T,64,16], exps uint8 [T,64], dequant float32)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    exp = ((u & 0x7F800000) >> 23).astype(np.int64)
    mant = (u & 0x007FFFFF).astype(np.int64)
    sign = ((u & 0x80000000) >> 31).astype(np.int64)
    shared = exp.max(-1)  # [T, 64]
    m = mant | (1 << 23)
    m = np.where(exp == 0, 0, m)
    diff = np.clip(shared[..., None] - exp, 0, 31)
    m = m >> diff
    bits = BITS[fmt]
    shift = 24 - bits
    kept = m >> shift
    rnd = m & ((1 << shift) - 1)
    tie = 1 << (shift - 1)
    up = (rnd > tie) | ((rnd == tie) & ((kept & 1) == 1))
    kept = kept + up.astype(np.int64)
    kept = np.minimum(kept, (1 << bits) - 1)
    kept = np.where(exp == 0, 0, kept)
    sign = np.where(kept == 0, 0, sign)
    codes = ((sign << bits) | kept).astype(np.uint8)
    val = kept.astype(np.float64) * np.exp2(shared[..., None].astype(np.float64) - 127 - (bits - 1))
    deq = np.where(sign == 1, -val, val).astype(np.float32)
    return codes, shared.astype(np.uint8), deq


def face_rows(tiles: np.ndarray) -> np.ndarray:
    """[T, 32, 32] row-major tiles -> [T, 64, 16] face rows in device order (face 0,1,2,3; 16 rows each)."""
    T = tiles.shape[0]
    f = tiles.reshape(T, 2, 16, 2, 16)  # [T, tr, r, tc, c]
    f = f.transpose(0, 1, 3, 2, 4)  # [T, tr, tc, r, c]
    return np.ascontiguousarray(f.reshape(T, 64, 16))


def from_face_rows(fr: np.ndarray) -> np.ndarray:
    T = fr.shape[0]
    f = fr.reshape(T, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(f.reshape(T, 32, 32))


def pack_codes(codes: np.ndarray, exps: np.ndarray, fmt: int) -> np.ndarray:
    """codes [T,64,16], exps [T,64] -> uint8 [T, tile_bytes] device tile bytes."""
    T = codes.shape[0]
    if fmt == 0:
        data = codes.reshape(T, -1)
    else:
        c = codes.reshape(T, -1)
        data = (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8)
    return np.concatenate([exps, data], axis=1)


def unpack_tile_bytes(buf: np.ndarray, fmt: int) -> np.ndarray:
    """Inverse of pack_codes + bfp_encode, returns [T, 32, 32] float32."""
    T = buf.shape[0]
    exps = buf[:, :64].astype(np.int64)
    data = buf[:, 64:]
    bits = BITS[fmt]
    if fmt == 0:
        codes = data.astype(np.int64)
    else:
        codes = np.empty((T, data.shape[1] * 2), np.int64)
        codes[:, 0::2] = data & 0xF
        codes[:, 1::2] = data >> 4
    codes = codes.reshape(T, 64, 16)
    mag = codes & ((1 << bits) - 1)
    sign = codes >> bits
    val = mag.astype(np.float64) * np.exp2(exps[..., None].astype(np.float64) - 127 - (bits - 1))
    val = np.where(sign == 1, -val, val).astype(np.float32)
    return from_face_rows(val)


def to_device_tiles(w_nk: torch.Tensor) -> np.ndarray:
    """[N, K] -> tiles [kt*nt, 32, 32] in [kt, nt] order, each tile row-major [k, n]."""
    w = w_nk.float().T.contiguous().numpy()
    K, N = w.shape
    return np.ascontiguousarray(w.reshape(K // 32, 32, N // 32, 32).transpose(0, 2, 1, 3).reshape(-1, 32, 32))


def bank_indices(kt: int, nt: int, banks: int = BANKS) -> np.ndarray:
    """[banks, (nt/banks)*kt] tile indices (into [kt, nt] order) in pack_matrix streaming order.

    pack_matrix lays tiles out as x.reshape(kt, 32, banks, nt//banks, 32) then
    transpose(2, 3, 0, 1, 4), so bank b holds, for each of its nt/banks column tiles
    and then each row tile kt, the tile (kt_i, b*(nt/banks) + j).
    """
    idx = np.arange(kt * nt).reshape(kt, nt)
    return idx.reshape(kt, banks, nt // banks).transpose(1, 2, 0).reshape(banks, -1)


def bank_formats(fmt_ktnt: np.ndarray, banks: int = BANKS) -> np.ndarray:
    kt, nt = fmt_ktnt.shape
    return fmt_ktnt.reshape(kt, banks, nt // banks).transpose(1, 2, 0).reshape(banks, -1)


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


CHUNK = 4096  # tiles per chunk, keeps temporaries small


def analyse(w_nk):
    """Per-tile squared errors for BFP8 and BFP4 along N, plus tile energy."""
    td = to_device_tiles(w_nk)
    T = td.shape[0]
    e = {0: np.empty(T), 1: np.empty(T)}
    energy = np.empty(T)
    for s0 in range(0, T, CHUNK):
        fr = face_rows(td[s0:s0 + CHUNK])
        energy[s0:s0 + CHUNK] = (fr.astype(np.float64) ** 2).sum((1, 2))
        for fmt in (0, 1):
            _, _, deq = bfp_encode(fr, fmt)
            e[fmt][s0:s0 + CHUNK] = ((deq.astype(np.float64) - fr) ** 2).sum((1, 2))
    return td, e, energy


def encode_selected(td, fmt_flat):
    """Encode each tile with its selected format. Returns list of per-tile byte arrays."""
    T = td.shape[0]
    out = [None] * T
    for s0 in range(0, T, CHUNK):
        sub = td[s0:s0 + CHUNK]
        fr = face_rows(sub)
        enc = {f: C for f, C in ((0, None), (1, None))}
        for f in (0, 1):
            codes, exps, _ = bfp_encode(fr, f)
            enc[f] = pack_codes(codes, exps, f)
        for j in range(sub.shape[0]):
            out[s0 + j] = enc[int(fmt_flat[s0 + j])][j]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="weights/qwen38_27b_src")
    ap.add_argument("--out", default="weights/qwen38_27b_55bpw_card")
    ap.add_argument("--target-bpw", type=float, default=5.5)
    ap.add_argument("--layers", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(2)
    os.makedirs(a.out, exist_ok=True)
    W = ShardedWeights(a.src)
    nl = W.text["num_hidden_layers"] if not a.layers else a.layers
    frac8 = (a.target_bpw - 4.5) / 4.0
    meta_path = os.path.join(a.out, "packed.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else dict(
        model="Qwen/Qwen3.8-27B", layout="bank-ordered device bytes, exponent shared along N (output)",
        banks=BANKS, target_bpw=a.target_bpw, frac_bfp8=frac8, cores=32, layers={})

    for i in range(nl):
        if str(i) in meta["layers"] and os.path.exists(os.path.join(a.out, f"layer{i}.safetensors")):
            continue
        t0 = time.time()
        lw = W.layer(i, torch.bfloat16)
        cache = {}
        gains = []
        for name, t in lw.items():
            if is_proj(name, t):
                K, N = t.shape[1], t.shape[0]
                if N % (32 * BANKS):
                    continue
                cache[name] = analyse(t)
                e8 = cache[name][1][0]
                e4 = cache[name][1][1]
                en = np.maximum(cache[name][2], 1e-30)
                gains.append((e4 - e8) / en)
        allg = np.concatenate(gains)
        k8 = int(round(frac8 * allg.size))
        thr = np.partition(allg, allg.size - k8)[allg.size - k8] if k8 > 0 else np.inf
        stored, fmts = {}, {}
        bits = elems = 0
        se = sr = 0.0
        per = {}
        for name, t in lw.items():
            if name in cache:
                td, e, energy = cache[name]
                gain = (e[1] - e[0]) / np.maximum(energy, 1e-30)
                use8 = gain >= thr
                K, N = t.shape[1], t.shape[0]
                kt, nt = K // 32, N // 32
                fmt = np.where(use8, 0, 1).astype(np.uint8).reshape(kt, nt)
                fmts[name] = torch.from_numpy(fmt)
                tiles_bytes = encode_selected(td, fmt.reshape(-1))
                idx = bank_indices(kt, nt)
                for b in range(BANKS):
                    stored[f"{name}.bank{b}"] = torch.from_numpy(np.concatenate([tiles_bytes[ti] for ti in idx[b]]))
                err = float(np.where(use8, e[0], e[1]).sum())
                ref = float(energy.sum())
                per[name] = dict(rel_err=(err / ref) ** 0.5, frac_bfp8=float(use8.mean()), shape=[int(N), int(K)])
                bits += int(use8.sum()) * TILE_BYTES[0] * 8 + int((~use8).sum()) * TILE_BYTES[1] * 8
                elems += t.numel()
                se += err
                sr += ref
                del tiles_bytes, td
            else:
                stored[name] = t
                bits += t.numel() * 16
                elems += t.numel()
        save_file(stored, os.path.join(a.out, f"layer{i}.safetensors"))
        save_file(fmts, os.path.join(a.out, f"layer{i}.fmt.safetensors"))
        nbytes = sum(v.numel() * v.element_size() for v in stored.values())
        meta["layers"][str(i)] = dict(type=W.text["layer_types"][i], bpw=bits / elems, elems=elems,
                                      packed_bytes=bits // 8, file_bytes=nbytes, rel_err=(se / sr) ** 0.5,
                                      projections=per, seconds=round(time.time() - t0, 1))
        json.dump(meta, open(meta_path, "w"), indent=1)
        print(f"layer {i} {W.text['layer_types'][i]} bpw {bits / elems:.3f} rel_err {(se / sr) ** 0.5:.4f} "
              f"file {nbytes / 2**20:.1f} MiB {time.time() - t0:.1f}s rss {rss():.2f} GiB", flush=True)
        del lw, cache, stored
        import gc
        gc.collect()

    for name, dst in ((PREFIX + "embed_tokens.weight", "embed"), ("lm_head.weight", "lm_head")):
        if dst in meta:
            continue
        from safetensors import safe_open
        fh = safe_open(os.path.join(W.root, W.map[name]), "pt")
        sl = fh.get_slice(name)
        N, K = sl.get_shape()  # [vocab, hidden]
        kt, nt = K // 32, N // 32
        # Write straight into bank order so the full tile array and its copies are never both resident.
        nt_per = nt // BANKS
        banks_buf = [np.empty((nt_per * kt, TILE_BYTES[0]), np.uint8) for _ in range(BANKS)]
        se = sr = 0.0
        step = 2048  # vocab rows, multiple of 32 * BANKS
        for r0 in range(0, N, step):
            td = to_device_tiles(sl[r0:r0 + step])
            fr = face_rows(td)
            codes, exps, deq = bfp_encode(fr, 0)
            se += float(((deq.astype(np.float64) - fr) ** 2).sum())
            sr += float((fr.astype(np.float64) ** 2).sum())
            pb = pack_codes(codes, exps, 0)
            ntc = (min(step, N - r0)) // 32
            pb = pb.reshape(kt, ntc, -1)
            for lc in range(ntc):
                nt_j = r0 // 32 + lc
                b, j = divmod(nt_j, nt_per)
                for kk in range(kt):
                    banks_buf[b][j * kt + kk] = pb[kk, lc]
            del td, fr, codes, exps, deq, pb
        stored = {f"bank{b}": torch.from_numpy(banks_buf[b].reshape(-1)) for b in range(BANKS)}
        save_file(stored, os.path.join(a.out, f"{dst}.safetensors"))
        meta[dst] = dict(shape=[int(N), int(K)], fmt="bfp8", rel_err=(se / sr) ** 0.5,
                         bytes=int(kt * nt * TILE_BYTES[0]))
        json.dump(meta, open(meta_path, "w"), indent=1)
        print("wrote", dst, meta[dst], f"rss {rss():.2f}", flush=True)
        del fh, sl, banks_buf, stored
        import gc
        gc.collect()

    if "norm" not in meta:
        save_file({"norm": W.get(PREFIX + "norm.weight", torch.bfloat16)}, os.path.join(a.out, "norm.safetensors"))
        meta["norm"] = dict(bytes=10240)
    if len(meta["layers"]) == nl == W.text["num_hidden_layers"]:
        body = sum(v["packed_bytes"] for v in meta["layers"].values())
        total = body + meta["embed"]["bytes"] + meta["lm_head"]["bytes"] + 10240
        elems = sum(v["elems"] for v in meta["layers"].values())
        meta["summary"] = dict(body_bpw=sum(v["bpw"] * v["elems"] for v in meta["layers"].values()) / elems,
                               body_bytes=body, total_bytes=total, total_gib=total / 2**30,
                               mean_rel_err=sum(v["rel_err"] for v in meta["layers"].values()) / len(meta["layers"]),
                               file_bytes=sum(v["file_bytes"] for v in meta["layers"].values()))
        meta["status"] = "complete"
        print("COMPLETE", json.dumps(meta["summary"]), flush=True)
    json.dump(meta, open(meta_path, "w"), indent=1)


if __name__ == "__main__":
    main()
