"""Minimal streaming Llama-3 forward pass on CPU (one decoder layer resident at a time)."""
from __future__ import annotations

import json
import math
import os

import torch
import torch.nn.functional as F

from bfp import PROJS, Weights, proj_name


class Llama:
    def __init__(self, snap: str, dtype=torch.bfloat16):
        self.cfg = json.load(open(os.path.join(snap, "config.json")))
        self.W = Weights(snap)
        self.dtype = dtype
        c = self.cfg
        self.nh, self.nkv, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.eps = c["rms_norm_eps"]
        self.nl = c["num_hidden_layers"]
        inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, self.hd, 2).float() / self.hd))
        rs = c["rope_scaling"]
        wl = 2 * math.pi / inv
        old = rs["original_max_position_embeddings"]
        lo, hi = old / rs["low_freq_factor"], old / rs["high_freq_factor"]
        scaled = inv / rs["factor"]
        sm = (old / wl - rs["low_freq_factor"]) / (rs["high_freq_factor"] - rs["low_freq_factor"])
        smooth = (1 - sm) * scaled + sm * inv
        self.inv_freq = torch.where(wl < hi, inv, torch.where(wl > lo, scaled, smooth))

    def rope(self, T, off=0):
        t = torch.arange(off, off + T).float()
        f = torch.outer(t, self.inv_freq)
        emb = torch.cat([f, f], -1)
        return emb.cos(), emb.sin()

    def norm(self, x, w):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (w.float() * y.to(x.dtype).float()).to(x.dtype)

    def layer(self, i):
        d = {p: self.W.get(proj_name(i, p)).to(self.dtype) for p, _ in PROJS}  # HF [N, K]
        d["in_norm"] = self.W.get(f"model.layers.{i}.input_layernorm.weight")
        d["post_norm"] = self.W.get(f"model.layers.{i}.post_attention_layernorm.weight")
        return d

    def _rot(self, x, cs):
        c, s = cs
        x = x.float()
        a, b = x.chunk(2, -1)
        return (x * c + torch.cat([-b, a], -1) * s).to(self.dtype)

    def attn_half(self, h, L, cs, tap=None, cache=None):
        B, T, H = h.shape
        x = self.norm(h, L["in_norm"])
        if tap: tap("qkv", x)
        q = (x @ L["q_proj"].T).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = (x @ L["k_proj"].T).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = (x @ L["v_proj"].T).view(B, T, self.nkv, self.hd).transpose(1, 2)
        q, k = self._rot(q, cs), self._rot(k, cs)
        causal = True
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
                causal = False
            cache["k"], cache["v"] = k, v
        rep = self.nh // self.nkv
        a = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=causal)
        a = a.transpose(1, 2).reshape(B, T, H)
        if tap: tap("o", a)
        return h + a @ L["o_proj"].T

    def mlp_half(self, h, L, tap=None):
        x = self.norm(h, L["post_norm"])
        if tap: tap("gu", x)
        g = F.silu(x @ L["gate_proj"].T) * (x @ L["up_proj"].T)
        if tap: tap("d", g)
        return h + g @ L["down_proj"].T

    def head(self):
        return self.W.get("model.norm.weight"), self.W.get("lm_head.weight").to(self.dtype)

    def logits(self, h, nw, hw):
        return (self.norm(h, nw) @ hw.T).float()
