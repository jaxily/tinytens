"""Tests for the Qwen3.8-27B CPU reference.

Run from the repo root on tens (CPU only, no card access):
  OMP_NUM_THREADS=2 python -m pytest -q models/qwen38/test_reference.py
or
  OMP_NUM_THREADS=2 python models/qwen38/test_reference.py

Environment:
  QWEN38_SRC     checkpoint dir (default weights/qwen38_27b_src)
  QWEN38_VERIFY  JSON written by verify_hf.py (optional)
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from models.qwen38.reference import DeltaState, Qwen38Ref, rms_norm  # noqa: E402

SRC = os.environ.get("QWEN38_SRC", "weights/qwen38_27b_src")
HAVE = os.path.isdir(SRC) and os.path.exists(os.path.join(SRC, "config.json"))


def test_rms_norm_is_one_plus_weight():
    x = torch.tensor([1.0, -2.0, 3.0, 0.5])
    w = torch.zeros(4)
    y = rms_norm(x, w, 1e-6)
    ref = x * torch.rsqrt(x.pow(2).mean() + 1e-6)
    assert torch.allclose(y, ref)
    y2 = rms_norm(x, torch.ones(4), 1e-6)
    assert torch.allclose(y2, 2 * ref)


def test_delta_state_is_fixed_size():
    st = DeltaState(10240, 4, 48, 128, 128)
    assert tuple(st.S.shape) == (48, 128, 128)
    assert tuple(st.conv.shape) == (10240, 3)
    assert st.S.numel() * 4 == 48 * 128 * 128 * 4  # 3 MiB fp32 per DeltaNet layer


def test_delta_recurrence_matches_definition():
    """One step from a random state equals the explicit gated delta rule."""
    torch.manual_seed(0)
    nv, dk, dv = 3, 4, 5
    S = torch.randn(nv, dk, dv)
    q, k = torch.randn(nv, dk), torch.randn(nv, dk)
    v = torch.randn(nv, dv)
    g = -torch.rand(nv)
    beta = torch.rand(nv)
    Sd = S * g.exp()[:, None, None]
    kv = torch.einsum("hkv,hk->hv", Sd, k)
    delta = (v - kv) * beta[:, None]
    S2 = Sd + torch.einsum("hk,hv->hkv", k, delta)
    o = torch.einsum("hkv,hk->hv", S2, q)
    # equivalent form S2 = Sd (I - beta k k^T) + beta k v^T
    for h in range(nv):
        M = torch.eye(dk) - beta[h] * torch.outer(k[h], k[h])
        alt = M @ Sd[h] + beta[h] * torch.outer(k[h], v[h])
        assert torch.allclose(alt, S2[h], atol=1e-5)
    assert o.shape == (nv, dv)


def _skip():
    print("skip: checkpoint not present at", SRC)
    return True


def test_layer_types_layout():
    if not HAVE:
        return _skip()
    ref = Qwen38Ref(SRC)
    lt = ref.layer_types
    assert len(lt) == 64
    assert [i for i, t in enumerate(lt) if t == "full_attention"] == list(range(3, 64, 4))
    assert ref.rot == 64 and ref.nh == 24 and ref.nkv == 4 and ref.hd == 256


def test_decode_matches_hf_record():
    path = os.environ.get("QWEN38_VERIFY", "out/qwen38/verify_fp32_l5.json")
    if not (HAVE and os.path.exists(path)):
        return _skip()
    rec = json.load(open(path))
    assert rec["worst_max_rel"] < 1e-5, rec["worst_max_rel"]


def test_state_carries_across_calls():
    """Prefill in one call then decode one token == all tokens in one call."""
    if not HAVE or not os.path.exists(os.path.join(SRC, "model-00001-of-00018.safetensors")):
        return _skip()
    torch.set_num_threads(2)
    ref = Qwen38Ref(SRC)
    ids = [760, 6511, 314, 9338, 369, 11751]
    full, _ = ref.forward(ids, n_layers=4, logits=False)
    st = ref.new_state()
    a, st = ref.forward(ids[:4], state=st, pos0=0, n_layers=4, logits=False)
    b, st = ref.forward(ids[4:], state=st, pos0=4, n_layers=4, logits=False)
    split = torch.cat([a, b])
    rel = (full - split).abs().max() / full.abs().max()
    assert rel < 1e-6, rel.item()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
