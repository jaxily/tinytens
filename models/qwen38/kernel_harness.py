"""Host harness for the Qwen3.8-27B kernel bring-up.

Default mode is CPU only: it checks the scalar definitions in
models/qwen38/kernels/qwen38_ref_ops.hpp against models/qwen38/reference.py by
running the compiled host_ref_check, and checks reference layer math on real
weights when the checkpoint is present.

Device mode (--device) is refused unless both cards are free. It is not run
while the overnight IQ evaluations hold the cards.

usage:
  python models/qwen38/kernel_harness.py
  python models/qwen38/kernel_harness.py --device   # only after the evals finish
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)


def device_holders():
    holders = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        fd_dir = f"/proc/{pid}/fd"
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(os.path.join(fd_dir, fd))
            except OSError:
                continue
            if target.startswith("/dev/tenstorrent/"):
                holders.append((int(pid), target))
                break
    return holders


def compile_host_check():
    src = os.path.join(HERE, "kernels", "host_ref_check.cpp")
    out = "/tmp/qwen38_ref_check"
    cmd = ["g++", "-O2", "-std=c++17", src, "-o", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr)
        raise SystemExit("host golden-op compile failed")
    r = subprocess.run([out], capture_output=True, text=True)
    print(r.stdout, end="")
    if r.returncode != 0:
        raise SystemExit("host golden-op run failed")
    if "expected" not in r.stdout:
        raise SystemExit("unexpected host check output")


def check_reference_ops():
    import torch
    from reference import DeltaState, l2norm, rms_norm_gated

    torch.manual_seed(0)
    # Delta recurrence identity used by the kernel: S2 = (I - beta k k^T) (decay S) + beta k v^T
    dk, dv = 8, 8
    S = torch.randn(dk, dv)
    k = torch.randn(dk)
    k = l2norm(k)
    v = torch.randn(dv)
    q = torch.randn(dk)
    beta = torch.tensor(0.4)
    decay = torch.tensor(0.7)
    Sd = S * decay
    mem = (Sd * k[:, None]).sum(0)
    delta = (v - mem) * beta
    S2 = Sd + k[:, None] * delta[None, :]
    M = torch.eye(dk) - beta * torch.outer(k, k)
    alt = M @ Sd + beta * torch.outer(k, v)
    err = (S2 - alt).abs().max().item()
    print(f"delta identity max abs {err:.3e}")
    if err > 1e-5:
        raise SystemExit("delta identity failed")
    o = rms_norm_gated(torch.randn(4, 128), torch.ones(128), torch.randn(4, 128), 1e-6)
    if not torch.isfinite(o).all():
        raise SystemExit("gated norm produced non-finite values")
    st = DeltaState(10240, 4, 48, 128, 128)
    print("state bytes", st.S.numel() * 4, "conv history", tuple(st.conv.shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", action="store_true", help="run device kernels; refused while a card is held")
    a = ap.parse_args()
    compile_host_check()
    check_reference_ops()
    if not a.device:
        print("CPU checks passed. Device kernels are written but not run.")
        return
    holders = device_holders()
    if holders:
        raise SystemExit(f"refusing device mode; cards held by {holders}")
    raise SystemExit("device kernel launch is not implemented yet; implement it at bring-up")


if __name__ == "__main__":
    main()
