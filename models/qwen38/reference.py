"""CPU reference for Qwen3.8-27B (text tower of Qwen3_5ForConditionalGeneration).

Streams one safetensors shard-set from disk and keeps only the tensors of the
layer being evaluated, so peak host RAM stays at a few GiB.  All math is done
in float32 unless `dtype` says otherwise.

Decode is token-by-token: every Gated DeltaNet layer carries a fixed-size
recurrent state [48, 128, 128] plus a conv history of 3 inputs, and every
gated-attention layer carries a KV cache.  The math follows
transformers 5.16.1 `modeling_qwen3_5.py`:
  * RMSNorm is (1 + w) * x / rms(x)            (Qwen3_5RMSNorm)
  * DeltaNet: qkv = silu(depthwise causal conv k=4 (in_proj_qkv(x)))
              beta = sigmoid(in_proj_b(x)); g = -exp(A_log) * softplus(a + dt_bias)
              q, k l2-normalised, q scaled by 1/sqrt(128); 16 QK heads repeated to 48 V heads
              S = S * exp(g); delta = (v - S^T k) * beta; S = S + k delta^T; o = S^T q
              o = RMSNorm(o) * w * silu(z); out = out_proj(o)
  * Gated attention: q_proj emits [q | gate] per head, q/k RMSNorm per head,
              partial RoPE on the first 64 of 256 dims, 24 Q / 4 KV heads,
              out = attn * sigmoid(gate); o_proj
"""
from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open

PREFIX = "model.language_model."


class ShardedWeights:
    """Random access to named tensors across a sharded safetensors checkpoint."""

    def __init__(self, root: str):
        self.root = root
        idx = os.path.join(root, "model.safetensors.index.json")
        if os.path.exists(idx):
            self.map = json.load(open(idx))["weight_map"]
        else:
            self.map = {}
            for f in sorted(os.listdir(root)):
                if f.endswith(".safetensors"):
                    with safe_open(os.path.join(root, f), "pt") as h:
                        for k in h.keys():
                            self.map[k] = f
        self.config = json.load(open(os.path.join(root, "config.json")))
        self.text = self.config.get("text_config", self.config)

    def has(self, name: str) -> bool:
        return name in self.map

    def get(self, name: str, dtype=torch.float32) -> torch.Tensor:
        with safe_open(os.path.join(self.root, self.map[name]), "pt") as h:
            t = h.get_tensor(name)
        return t.to(dtype)

    def rows(self, name: str, idx) -> torch.Tensor:
        """Fetch a few rows of a large matrix without materialising it in fp32."""
        with safe_open(os.path.join(self.root, self.map[name]), "pt") as h:
            sl = h.get_slice(name)
            return torch.stack([sl[int(i)].float() for i in idx])

    def layer(self, i: int, dtype=torch.float32) -> dict:
        p = f"{PREFIX}layers.{i}."
        return {k[len(p):]: self.get(k, dtype) for k in self.map if k.startswith(p)}


def rms_norm(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())


def rms_norm_gated(x, w, gate, eps):
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    x = w.float() * x
    return x * F.silu(gate.float())


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class DeltaState:
    def __init__(self, conv_dim, kernel, nv, dk, dv):
        self.conv = torch.zeros(conv_dim, kernel - 1)          # last kernel-1 conv inputs
        self.S = torch.zeros(nv, dk, dv)                        # recurrent state, fp32


class AttnState:
    def __init__(self):
        self.k = []
        self.v = []


class Qwen38Ref:
    def __init__(self, root: str, dtype=torch.float32):
        self.W = ShardedWeights(root)
        c = self.W.text
        self.c = c
        self.dtype = dtype
        self.eps = c["rms_norm_eps"]
        self.hidden = c["hidden_size"]
        self.n_layers = c["num_hidden_layers"]
        self.layer_types = c["layer_types"]
        self.nk, self.nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.dk, self.dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
        self.kernel = c["linear_conv_kernel_dim"]
        self.nh, self.nkv, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        rp = c.get("rope_parameters", {})
        self.theta = rp.get("rope_theta", c.get("rope_theta", 1e7))
        self.rot = int(self.hd * rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0)))
        self.inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.rot, 2, dtype=torch.float32) / self.rot))
        self.embed = None
        self.lm_head = None
        self.final_norm = None

    def embed_rows(self, ids):
        return self.W.rows(PREFIX + "embed_tokens.weight", ids)

    def load_head(self):
        if self.lm_head is None:
            # keep BF16 (2.5 GiB) and upcast in row blocks when projecting
            self.lm_head = self.W.get("lm_head.weight", torch.bfloat16)
            self.final_norm = self.W.get(PREFIX + "norm.weight")

    def project_logits(self, h):
        out = torch.empty(self.lm_head.shape[0])
        for s0 in range(0, self.lm_head.shape[0], 32768):
            blk = self.lm_head[s0:s0 + 32768].float()
            out[s0:s0 + 32768] = blk @ h
        return out

    def layer_weights(self, i):
        return self.W.layer(i, self.dtype)

    def new_state(self):
        st = []
        for t in self.layer_types:
            if t == "linear_attention":
                conv_dim = 2 * self.nk * self.dk + self.nv * self.dv
                st.append(DeltaState(conv_dim, self.kernel, self.nv, self.dk, self.dv))
            else:
                st.append(AttnState())
        return st

    def mlp(self, x, w):
        g = F.silu(x @ w["mlp.gate_proj.weight"].float().T)
        u = x @ w["mlp.up_proj.weight"].float().T
        return (g * u) @ w["mlp.down_proj.weight"].float().T

    def delta_step(self, x, w, st: DeltaState):
        """x: [hidden] -> [hidden]"""
        qkv = w["linear_attn.in_proj_qkv.weight"].float() @ x            # [conv_dim]
        z = w["linear_attn.in_proj_z.weight"].float() @ x                # [nv*dv]
        b = w["linear_attn.in_proj_b.weight"].float() @ x                # [nv]
        a = w["linear_attn.in_proj_a.weight"].float() @ x                # [nv]
        cw = w["linear_attn.conv1d.weight"].float().reshape(-1, self.kernel)  # [conv_dim, k]
        win = torch.cat([st.conv, qkv[:, None]], dim=1)                   # [conv_dim, k]
        conv = F.silu((win * cw).sum(-1))
        st.conv = win[:, 1:].clone()
        kd, vd = self.nk * self.dk, self.nv * self.dv
        q, k, v = conv[:kd], conv[kd:2 * kd], conv[2 * kd:2 * kd + vd]
        q = q.view(self.nk, self.dk)
        k = k.view(self.nk, self.dk)
        v = v.view(self.nv, self.dv)
        rep = self.nv // self.nk
        q = q.repeat_interleave(rep, 0)
        k = k.repeat_interleave(rep, 0)
        q = l2norm(q) * (self.dk ** -0.5)
        k = l2norm(k)
        beta = torch.sigmoid(b)
        g = -w["linear_attn.A_log"].float().exp() * F.softplus(a + w["linear_attn.dt_bias"].float())
        S = st.S * g.exp()[:, None, None]
        kv_mem = (S * k[:, :, None]).sum(-2)                              # [nv, dv]
        delta = (v - kv_mem) * beta[:, None]
        S = S + k[:, :, None] * delta[:, None, :]
        st.S = S
        o = (S * q[:, :, None]).sum(-2)                                  # [nv, dv]
        o = rms_norm_gated(o, w["linear_attn.norm.weight"], z.view(self.nv, self.dv), self.eps)
        return w["linear_attn.out_proj.weight"].float() @ o.reshape(-1)

    def rope(self, pos):
        f = pos * self.inv_freq
        emb = torch.cat((f, f))
        return emb.cos(), emb.sin()

    def attn_step(self, x, w, st: AttnState, pos: int):
        qg = (w["self_attn.q_proj.weight"].float() @ x).view(self.nh, 2 * self.hd)
        q, gate = qg[:, :self.hd], qg[:, self.hd:]
        k = (w["self_attn.k_proj.weight"].float() @ x).view(self.nkv, self.hd)
        v = (w["self_attn.v_proj.weight"].float() @ x).view(self.nkv, self.hd)
        q = rms_norm(q, w["self_attn.q_norm.weight"], self.eps)
        k = rms_norm(k, w["self_attn.k_norm.weight"], self.eps)
        cos, sin = self.rope(pos)
        r = self.rot
        q = torch.cat([q[:, :r] * cos + rotate_half(q[:, :r]) * sin, q[:, r:]], -1)
        k = torch.cat([k[:, :r] * cos + rotate_half(k[:, :r]) * sin, k[:, r:]], -1)
        st.k.append(k)
        st.v.append(v)
        K = torch.stack(st.k)                                            # [T, nkv, hd]
        V = torch.stack(st.v)
        grp = self.nh // self.nkv
        K = K.repeat_interleave(grp, 1).permute(1, 0, 2)                  # [nh, T, hd]
        V = V.repeat_interleave(grp, 1).permute(1, 0, 2)
        s = (K * q[:, None, :]).sum(-1) * (self.hd ** -0.5)               # [nh, T]
        p = torch.softmax(s, -1)
        o = (p[..., None] * V).sum(1)                                    # [nh, hd]
        o = o * torch.sigmoid(gate)
        return w["self_attn.o_proj.weight"].float() @ o.reshape(-1)

    def layer_step(self, x, i, w, st, pos):
        h = rms_norm(x, w["input_layernorm.weight"], self.eps)
        if self.layer_types[i] == "linear_attention":
            h = self.delta_step(h, w, st)
        else:
            h = self.attn_step(h, w, st, pos)
        x = x + h
        h = rms_norm(x, w["post_attention_layernorm.weight"], self.eps)
        return x + self.mlp(h, w)

    def forward(self, ids, state=None, pos0=0, n_layers=None, logits=True, record=None):
        """Run tokens ids one at a time. Returns (logits [T, vocab] or hidden [T, hidden], state).

        Layers are streamed: each layer's weights are loaded once and applied to
        all tokens in order, then freed. `record` (dict) collects per-layer outputs.
        """
        n_layers = self.n_layers if n_layers is None else n_layers
        state = self.new_state() if state is None else state
        ids = list(ids)
        xs = list(self.embed_rows(ids))
        for i in range(n_layers):
            w = self.layer_weights(i)
            for t in range(len(ids)):
                xs[t] = self.layer_step(xs[t], i, w, state[i], pos0 + t)
            del w
            if record is not None:
                record[i] = torch.stack(xs).clone()
        if logits and n_layers == self.n_layers:
            self.load_head()
            out = torch.stack([self.project_logits(rms_norm(x, self.final_norm, self.eps)) for x in xs])
        else:
            out = torch.stack(xs)
        return out, state
