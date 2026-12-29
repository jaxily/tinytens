"""Fast helpers around tt-metal's CompressedTensor BFP packing.

All weights handled here are in matmul layout [K, N] (input dim first), which is
how ttnn stores them. BFP shares one exponent across each group of 16 values on
the last axis, so orientation matters.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np
import torch
from safetensors import safe_open

import ttnn

# Real packed bytes per 32x32 tile (64 exponent bytes + data).
TILE_BYTES = {"bfp8": 1088, "bfp4": 576, "bfp2": 320, "bfp0": 0}
FMT_INDEX = {"bfp8": 0, "bfp4": 1, "bfp2": 2, "bfp0": 3}
IDX_BYTES = np.array([1088, 576, 320, 0], dtype=np.int64)

_b = ttnn._ttnn.bfp_utils
_PACK = {
    "bfp8": (_b.pack_bfp8, _b.unpack_bfp8),
    "bfp4": (_b.pack_bfp4, _b.unpack_bfp4),
    "bfp2": (_b.pack_bfp2, _b.unpack_bfp2),
}


def qdq(w: torch.Tensor, fmt: str) -> torch.Tensor:
    """Quantize-dequantize a tile-aligned [K, N] matrix with tt-metal's C++ packer."""
    x = np.ascontiguousarray(w.detach().to(torch.float32).numpy())
    h, wd = x.shape
    assert h % 32 == 0 and wd % 32 == 0
    pack, unpack = _PACK[fmt]
    y = np.asarray(unpack(np.asarray(pack(x.ravel())))).reshape(h, wd)
    return torch.from_numpy(y.astype(np.float32, copy=False))


def to_tiles(x: torch.Tensor) -> torch.Tensor:
    h, w = x.shape
    return x.reshape(h // 32, 32, w // 32, 32).permute(0, 2, 1, 3).reshape(-1, 1024)


def from_tiles(t: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return t.reshape(h // 32, w // 32, 32, 32).permute(0, 2, 1, 3).reshape(h, w)


def tile_pcc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = to_tiles(a.float())
    b = to_tiles(b.float())
    a = a - a.mean(1, keepdim=True)
    b = b - b.mean(1, keepdim=True)
    d = a.norm(dim=1) * b.norm(dim=1)
    return torch.where(d > 0, (a * b).sum(1) / d.clamp_min(1e-30), torch.zeros_like(d))


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.double().flatten()
    b = b.double().flatten()
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def assign(scores: dict[str, torch.Tensor], threshold: float) -> np.ndarray:
    """Vectorized equivalent of CompressedTensorAssigner(metric='pcc', formats=[bfp2,bfp4,bfp8])."""
    n = scores["bfp2"].numel()
    out = np.full(n, FMT_INDEX["bfp8"], dtype=np.int8)
    out[(scores["bfp4"] >= threshold).numpy()] = FMT_INDEX["bfp4"]
    out[(scores["bfp2"] >= threshold).numpy()] = FMT_INDEX["bfp2"]
    return out


def assemble(qs: dict[str, torch.Tensor], a: np.ndarray) -> torch.Tensor:
    h, w = qs["bfp2"].shape
    t = torch.empty(a.size, 1024)
    idx = torch.from_numpy(a.astype(np.int64))
    for f, i in FMT_INDEX.items():
        if f in qs:
            m = idx == i
            if m.any():
                t[m] = to_tiles(qs[f])[m]
    return from_tiles(t, h, w)


def assign_bytes(a: np.ndarray) -> int:
    return int(IDX_BYTES[a].sum())


@lru_cache(None)
def hadamard(n: int) -> torch.Tensor:
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / n**0.5


def rot_k(w: torch.Tensor, n: int) -> torch.Tensor:
    """Rotate along K (input axis): W' = Ht W. Must be paired with x' = x H."""
    k, c = w.shape
    H = hadamard(n)
    return (H.T @ w.reshape(k // n, n, c)).reshape(k, c)


def unrot_k(w: torch.Tensor, n: int) -> torch.Tensor:
    k, c = w.shape
    H = hadamard(n)
    return (H @ w.reshape(k // n, n, c)).reshape(k, c)


def rot_n(w: torch.Tensor, n: int) -> torch.Tensor:
    """Rotate along N (output axis): W' = W H. Output must be un-rotated: y = y' Ht."""
    k, c = w.shape
    return (w.reshape(k, c // n, n) @ hadamard(n)).reshape(k, c)


def unrot_n(w: torch.Tensor, n: int) -> torch.Tensor:
    k, c = w.shape
    return (w.reshape(k, c // n, n) @ hadamard(n).T).reshape(k, c)


class Weights:
    def __init__(self, snap: str):
        with open(os.path.join(snap, "model.safetensors.index.json")) as f:
            self.index = json.load(f)["weight_map"]
        self.snap = snap

    def get(self, name: str) -> torch.Tensor:
        with safe_open(os.path.join(self.snap, self.index[name]), framework="pt") as f:
            return f.get_tensor(name)

    def kn(self, name: str) -> torch.Tensor:
        return self.get(name).float().T.contiguous()


PROJS = [
    ("q_proj", "self_attn"),
    ("k_proj", "self_attn"),
    ("v_proj", "self_attn"),
    ("o_proj", "self_attn"),
    ("gate_proj", "mlp"),
    ("up_proj", "mlp"),
    ("down_proj", "mlp"),
]


def proj_name(layer: int, p: str) -> str:
    grp = dict(PROJS)[p]
    return f"model.layers.{layer}.{grp}.{p}.weight"


# Llama-3.3-70B geometry, used for per-projection-type projections.
def proj_elems(h: int, ff: int, kv: int) -> dict[str, int]:
    return {
        "q_proj": h * h, "k_proj": h * kv, "v_proj": h * kv, "o_proj": h * h,
        "gate_proj": h * ff, "up_proj": h * ff, "down_proj": h * ff,
    }


E70 = proj_elems(8192, 28672, 1024)


def project_70b(bpw_by_proj: dict[str, float], head_bits: float = 16.0):
    """Return (avg body bpw, total GB for 70B incl. embeddings + lm_head)."""
    bits = sum(E70[p] * bpw_by_proj[p] for p in E70) * 80
    body = sum(E70.values()) * 80
    head = 2 * 128256 * 8192 * head_bits
    return bits / body, (bits + head) / 8 / 1e9

def qdq_bfp2_mse(w: torch.Tensor, chunk: int = 1 << 20) -> torch.Tensor:
    """BFP2 with a per-group shared exponent chosen for minimum squared error.

    BFP2 is a sign plus one magnitude bit, i.e. {-v, 0, +v} per 16 values with
    v = 2^e. The stock packer sets e from the group's max value; trying e-1 and
    e+1 and keeping the lowest-MSE choice yields an equally valid BFP2 encoding
    that the stock packer stores bit-exactly.
    """
    g_all = w.float().reshape(-1, 16)
    out = torch.empty_like(g_all)
    for i in range(0, g_all.shape[0], chunk):
        out[i:i + chunk] = tern_mse(g_all[i:i + chunk])
    return out.reshape(w.shape)


def tern_mse(g: torch.Tensor) -> torch.Tensor:
    a = g.abs()
    e = torch.floor(torch.log2(a.amax(-1, keepdim=True).clamp_min(1e-30)))
    s = torch.sign(g)
    best = berr = None
    for d in (-1, 0, 1):
        v = torch.exp2(e + d)
        q = s * v * (a >= 0.5 * v)
        err = ((q - g) ** 2).sum(-1, keepdim=True)
        if best is None:
            best, berr = q, err
        else:
            m = err < berr
            best = torch.where(m, q, best)
            berr = torch.where(m, err, berr)
    return best


def bfp_row(row: torch.Tensor, mant_bits: int) -> torch.Tensor:
    """Round a 1-D vector in 16-value groups the way the stock BFP packer does."""
    g = row.view(-1, 16)
    a = g.abs()
    e = torch.floor(torch.log2(a.amax(-1, keepdim=True).clamp_min(1e-30)))
    step = torch.exp2(e + 1 - mant_bits)
    m = torch.round(a / step).clamp(max=(1 << mant_bits) - 1)
    return (torch.sign(g) * m * step).view(-1)


def gptq_bfp2(w: torch.Tensor, h: torch.Tensor, damp: float = 1.5, block: int = 128,
              bfp4_rows: torch.Tensor | None = None) -> torch.Tensor:
    """GPTQ error feedback with BFP2 (MSE-optimal exponent) as the rounder.

    w: [K, N] matmul-layout weight. h: [K, K] uncentered activation covariance.
    Each input row is rounded across N in groups of 16, matching the hardware
    shared-exponent groups.
    """
    k, n = w.shape
    W = w.float().clone()
    H = h.float().clone()
    dead = torch.diag(H) <= 0
    H[dead, dead] = 1
    W[dead] = 0
    idx = torch.arange(k)
    H[idx, idx] += damp * torch.diag(H).mean()
    L = torch.linalg.cholesky(H)
    Hi = torch.cholesky_inverse(L)
    del L, H
    Hinv = torch.linalg.cholesky(Hi, upper=True)
    del Hi
    Q = torch.empty_like(W)
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        Wb = W[i1:i2].clone()
        E = torch.empty_like(Wb)
        Hb = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            row = Wb[i]
            if bfp4_rows is not None and bool(bfp4_rows[i1 + i]):
                q = bfp_row(row, 3)
            else:
                q = tern_mse(row.view(-1, 16)).view(-1)
            Q[i1 + i] = q
            err = (row - q) / Hb[i, i]
            if i + 1 < i2 - i1:
                Wb[i + 1:].addr_(Hb[i, i + 1:], err, alpha=-1)
            E[i] = err
        if i2 < k:
            W[i2:].addmm_(Hinv[i1:i2, i2:].T, E, alpha=-1)
    return Q


def protect_rows(w: torch.Tensor, diag_h: torch.Tensor, frac: float):
    """Order input channels by activation-weighted energy and mark the top frac (tile aligned) for BFP4."""
    k = w.shape[0]
    score = diag_h * (w ** 2).sum(1)
    order = torch.argsort(score, descending=True)
    keep = int(round(frac * k / 32)) * 32
    return order, keep


def gptq_protected(w: torch.Tensor, h: torch.Tensor, frac: float, damp: float = 1.5):
    """GPTQ in importance order with the leading input-channel tiles held at BFP4.

    Returns (weights in original order, assignment over the reordered layout)."""
    order, keep = protect_rows(w, torch.diag(h), frac)
    ws = w[order]
    hs = h[order][:, order]
    mask = torch.zeros(w.shape[0], dtype=torch.bool)
    mask[:keep] = True
    qs = gptq_bfp2(ws, hs, damp=damp, bfp4_rows=mask)
    q = torch.empty_like(w)
    q[order] = qs
    a = np.full((w.shape[0] // 32, w.shape[1] // 32), FMT_INDEX["bfp2"], np.int8)
    a[: keep // 32] = FMT_INDEX["bfp4"]
    return q, a.ravel()
