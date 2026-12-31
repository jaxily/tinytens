#!/usr/bin/env python3
"""Two-card pipeline-parallel Llama-family decoder (Card 0: layers 0..split-1, Card 1: layers split..nl-1 + lm_head).

Uses two isolated worker processes (TT_VISIBLE_DEVICES=0 and TT_VISIBLE_DEVICES=1)
connected by direct OS pipes. Only the 16 KiB BF16 hidden vector crosses between
cards per token, which takes <10 us over host RAM and works cleanly with Card 1
on PCIe Gen4 x1. During prefill, Stage 0 streams hidden vectors into the pipe
while Stage 1 consumes them, overlapping both cards.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import struct
import subprocess
import sys
import time

import numpy as np
import torch


def _read_exact(fd: int, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = os.read(fd, n - got)
        if not chunk:
            raise EOFError(f"pipe closed after {got}/{n} bytes")
        mv[got:got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def _write_all(fd: int, data: bytes | memoryview) -> None:
    mv = memoryview(data)
    sent = 0
    n = len(mv)
    while sent < n:
        w = os.write(fd, mv[sent:])
        if w <= 0:
            raise BrokenPipeError("short write on pipe")
        sent += w


def _die_with_parent(parent_pid: int) -> None:
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)
    if os.getppid() != parent_pid:
        raise SystemExit("parent exited")


def _open_devices() -> list[str]:
    found = set()
    for fd in os.listdir("/proc/self/fd"):
        try:
            t = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if t in ("/dev/tenstorrent/0", "/dev/tenstorrent/1"):
            found.add(t)
    return sorted(found)


def _trips(dev_idx: int) -> int:
    with open(f"/sys/class/tenstorrent/tenstorrent!{dev_idx}/tt_therm_trip_count") as f:
        return int(f.read())


def _run_worker(args: argparse.Namespace) -> None:
    if args.parent_pid:
        _die_with_parent(args.parent_pid)
    dev_idx = args.device
    if os.environ.get("TT_VISIBLE_DEVICES") != str(dev_idx):
        raise SystemExit(f"Worker {args.stage} requires TT_VISIBLE_DEVICES={dev_idx}")

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    torch.set_grad_enabled(False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.manual_seed(0)

    import decode_llama_card as L
    import decode_8b_card as D8

    def thermal():
        return {f"tenstorrent!{dev_idx}": _trips(dev_idx)}

    def check_thermal():
        t = thermal()
        if any(t.values()):
            raise SystemExit(f"thermal trip: {t}")
        return t

    L.thermal = D8.thermal = thermal
    L.check_thermal = D8.check_thermal = check_thermal

    cfg = L.Config(os.path.join(args.packed, "config.json"))
    options = argparse.Namespace(
        snap=args.packed, config="", recipe=args.recipe, weights="", packed=args.packed,
        synthetic=False, layout="", uniform="bfp4", max_len=args.max_len, cpb=4, sbk=64,
        ring=False, chunk=4, head_fmt=args.head_fmt, head_chunk=32768, kv_bfp8=args.kv_bfp8,
        sdpa_fp32=False, trace_mb=args.trace_mb, no_verify=args.no_verify, tokens=args.tokens,
        verify_layer=args.layer_start,
    )
    src = L.PackedSource(cfg, options)
    dev = L.ttnn.open_mesh_device(L.ttnn.MeshShape(1, 1), trace_region_size=options.trace_mb << 20)
    try:
        devs = _open_devices()
        other = f"/dev/tenstorrent/{1 - dev_idx}"
        if other in devs:
            raise SystemExit(f"Unexpected access to {other} in stage {args.stage}")
        D = L.LlamaDecoder(
            dev, cfg, src, options,
            layer_start=args.layer_start,
            layer_end=args.layer_end,
            has_emb=(args.stage == 0),
            has_head=(args.stage == 1),
        )
        torch.set_num_threads(2)
        info = {
            "stage": args.stage,
            "device": dev_idx,
            "layer_start": args.layer_start,
            "layer_end": args.layer_end,
            "dram_bytes": D.dram_bytes,
            "body_bytes": D.body_bytes,
            "head_bytes": D.head_bytes,
            "kv_bytes": D.kv_bytes,
            "checks": D.checks,
            "open_devices": devs,
        }
        payload = json.dumps(info).encode("utf-8")
        _write_all(args.reply_fd, struct.pack("<I", len(payload)) + payload)

        h_bytes = cfg.H * 2  # bf16
        v_bytes = cfg.V * 4  # fp32 logits
        cmd_fd = args.cmd_fd
        in_fd = args.in_fd
        out_fd = args.out_fd
        reply_fd = args.reply_fd

        while True:
            hdr = _read_exact(cmd_fd, 1)
            op = hdr[0]
            if op == 0:  # QUIT
                break
            elif op == 1:  # RESET pos=0
                D.pos = 0
                _write_all(reply_fd, b"\x01")
            elif op == 2:  # STEP (1 token)
                if args.stage == 0:
                    (tok,) = struct.unpack("<i", _read_exact(cmd_fd, 4))
                    h_mid = D.forward(tok)
                    raw = h_mid.view(torch.int16).contiguous().numpy().tobytes()
                    _write_all(out_fd, raw)
                else:
                    (want_logits,) = struct.unpack("<B", _read_exact(cmd_fd, 1))
                    raw = _read_exact(in_fd, h_bytes)
                    h_in = torch.from_numpy(np.frombuffer(raw, dtype=np.int16).copy()).view(torch.bfloat16)
                    lg = D.forward(h_in, want_logits=bool(want_logits))
                    if want_logits:
                        _write_all(reply_fd, lg.contiguous().numpy().tobytes())
                    else:
                        _write_all(reply_fd, b"\x01")
            elif op == 3:  # PREFILL (n tokens pipelined)
                (n_toks,) = struct.unpack("<I", _read_exact(cmd_fd, 4))
                if args.stage == 0:
                    toks = struct.unpack(f"<{n_toks}i", _read_exact(cmd_fd, 4 * n_toks))
                    for tok in toks:
                        h_mid = D.forward(tok)
                        raw = h_mid.view(torch.int16).contiguous().numpy().tobytes()
                        _write_all(out_fd, raw)
                else:
                    lg = None
                    for i in range(n_toks):
                        raw = _read_exact(in_fd, h_bytes)
                        h_in = torch.from_numpy(np.frombuffer(raw, dtype=np.int16).copy()).view(torch.bfloat16)
                        lg = D.forward(h_in, want_logits=(i == n_toks - 1))
                    _write_all(reply_fd, lg.contiguous().numpy().tobytes())
            else:
                raise SystemExit(f"unknown op {op}")
    finally:
        try:
            D.close()
        except Exception:
            pass
        L.ttnn.close_mesh_device(dev)


class PipelineLlamaDecoder:
    """Drop-in two-card pipeline decoder with .pos, .prefill(ids), .forward(tok), .close()."""

    def __init__(self, packed: str, recipe: str, max_len: int, tokens: int = 16384,
                 kv_bfp8: bool = True, split: int = 40, head_fmt: str = "bfp8",
                 trace_mb: int = 256, no_verify: bool = False, extra_env: dict | None = None):
        cfg = json.load(open(os.path.join(packed, "config.json")))
        self.H = cfg["hidden_size"]
        self.V = cfg["vocab_size"]
        self.nl = cfg["num_hidden_layers"]
        self.split = split
        self.pos = 0

        # Pipes:
        # cmd0_r/w: coord -> stage0
        # cmd1_r/w: coord -> stage1
        # mid_r/w:  stage0 -> stage1 (16 KiB hidden vectors)
        # rep0_r/w: stage0 -> coord
        # rep1_r/w: stage1 -> coord
        cmd0_r, cmd0_w = os.pipe()
        cmd1_r, cmd1_w = os.pipe()
        mid_r, mid_w = os.pipe()
        rep0_r, rep0_w = os.pipe()
        rep1_r, rep1_w = os.pipe()
        self._coord_fds = [cmd0_w, cmd1_w, rep0_r, rep1_r]
        self.cmd0_w, self.cmd1_w, self.rep0_r, self.rep1_r = cmd0_w, cmd1_w, rep0_r, rep1_r

        py = sys.executable
        script = os.path.abspath(__file__)
        base_env = os.environ.copy()
        base_env.pop("TT_METAL_MOCK_CLUSTER_DESC_PATH", None)
        if extra_env:
            base_env.update(extra_env)

        def spawn(stage, dev_idx, l0, l1, c_r, r_w, in_fd, out_fd):
            env = base_env.copy()
            env["TT_VISIBLE_DEVICES"] = str(dev_idx)
            env["TT_METAL_LOGS_PATH"] = f"/tmp/ttlogs-2card-s{stage}"
            cmd = [
                py, "-u", script, "--worker",
                "--stage", str(stage), "--device", str(dev_idx),
                "--packed", packed, "--recipe", recipe,
                "--max-len", str(max_len), "--tokens", str(tokens),
                "--layer-start", str(l0), "--layer-end", str(l1),
                "--head-fmt", head_fmt, "--trace-mb", str(trace_mb),
                "--cmd-fd", str(c_r), "--reply-fd", str(r_w),
                "--in-fd", str(in_fd), "--out-fd", str(out_fd),
                "--parent-pid", str(os.getpid()),
            ]
            if kv_bfp8:
                cmd.append("--kv-bfp8")
            if no_verify:
                cmd.append("--no-verify")
            pass_fds = [fd for fd in (c_r, r_w, in_fd, out_fd) if fd >= 0]
            return subprocess.Popen(cmd, env=env, pass_fds=pass_fds)

        self.p0 = spawn(0, 0, 0, split, cmd0_r, rep0_w, -1, mid_w)
        self.p1 = spawn(1, 1, split, self.nl, cmd1_r, rep1_w, mid_r, -1)

        # Close child ends in coordinator
        for fd in (cmd0_r, cmd1_r, mid_r, mid_w, rep0_w, rep1_w):
            os.close(fd)

        # Wait for both stages to finish loading & verifying
        self.info = []
        for rfd in (rep0_r, rep1_r):
            (n,) = struct.unpack("<I", _read_exact(rfd, 4))
            self.info.append(json.loads(_read_exact(rfd, n).decode("utf-8")))
        self.dram_bytes = [x["dram_bytes"] for x in self.info]
        self.kv_bytes = [x["kv_bytes"] for x in self.info]
        self.checks = [c for x in self.info for c in x["checks"]]
        self.open_devices = sorted({d for x in self.info for d in x["open_devices"]})

    def reset(self) -> None:
        _write_all(self.cmd0_w, b"\x01")
        _write_all(self.cmd1_w, b"\x01")
        _read_exact(self.rep0_r, 1)
        _read_exact(self.rep1_r, 1)
        self.pos = 0

    def prefill(self, ids: list[int]) -> torch.Tensor:
        n = len(ids)
        _write_all(self.cmd0_w, struct.pack("<BI", 3, n) + struct.pack(f"<{n}i", *ids))
        _write_all(self.cmd1_w, struct.pack("<BI", 3, n))
        raw = _read_exact(self.rep1_r, self.V * 4)
        self.pos += n
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy())

    def forward(self, tok: int, want_logits: bool = True) -> torch.Tensor | None:
        _write_all(self.cmd0_w, struct.pack("<Bi", 2, int(tok)))
        _write_all(self.cmd1_w, struct.pack("<BB", 2, 1 if want_logits else 0))
        self.pos += 1
        if want_logits:
            raw = _read_exact(self.rep1_r, self.V * 4)
            return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy())
        _read_exact(self.rep1_r, 1)
        return None

    def close(self) -> None:
        for wfd in (self.cmd0_w, self.cmd1_w):
            try:
                _write_all(wfd, b"\x00")
            except OSError:
                pass
        for p in (self.p0, self.p1):
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
        for fd in self._coord_fds:
            try:
                os.close(fd)
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--stage", type=int, default=0)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--packed", required=True)
    ap.add_argument("--recipe", default="r5_cal_hi")
    ap.add_argument("--max-len", type=int, default=19200)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--layer-start", type=int, default=0)
    ap.add_argument("--layer-end", type=int, default=40)
    ap.add_argument("--split", type=int, default=40)
    ap.add_argument("--head-fmt", default="bfp8")
    ap.add_argument("--kv-bfp8", action="store_true")
    ap.add_argument("--trace-mb", type=int, default=256)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--cmd-fd", type=int, default=-1)
    ap.add_argument("--reply-fd", type=int, default=-1)
    ap.add_argument("--in-fd", type=int, default=-1)
    ap.add_argument("--out-fd", type=int, default=-1)
    ap.add_argument("--parent-pid", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="Run a short 32-token smoke test on both cards")
    args = ap.parse_args()
    if args.worker:
        _run_worker(args)
        return
    if args.smoke:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from decode_llama_card import load_tokenizer
        tok = load_tokenizer(args.packed)
        D = PipelineLlamaDecoder(args.packed, args.recipe, args.max_len, args.tokens,
                                 kv_bfp8=args.kv_bfp8, split=args.split, head_fmt=args.head_fmt,
                                 trace_mb=args.trace_mb, no_verify=args.no_verify)
        try:
            prompt = tok.apply_chat_template([{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
                                             tokenize=False, add_generation_prompt=True)
            ids = list(tok(prompt, add_special_tokens=False)["input_ids"])
            D.reset()
            t0 = time.perf_counter()
            lg = D.prefill(ids)
            t_pf = time.perf_counter() - t0
            seq = []
            t1 = time.perf_counter()
            for _ in range(32):
                if not torch.isfinite(lg).all():
                    raise SystemExit("non-finite logits in 2-card smoke test")
                nxt = int(lg.argmax())
                seq.append(nxt)
                lg = D.forward(nxt)
            t_dec = time.perf_counter() - t1
            print(json.dumps({
                "smoke": "ok",
                "dram_bytes": D.dram_bytes,
                "kv_bytes": D.kv_bytes,
                "checks": D.checks,
                "prefill_s": round(t_pf, 3),
                "decode_tok_s": round(32 / t_dec, 2),
                "text": tok.decode(seq, clean_up_tokenization_spaces=False),
            }, indent=2), flush=True)
        finally:
            D.close()


if __name__ == "__main__":
    main()
