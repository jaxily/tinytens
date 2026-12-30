"""Host harness for the Qwen3.8-27B kernel bring-up. CPU only by default.

Checks:
  1. scalar golden ops compile and run (kernels/host_ref_check.cpp)
  2. each device kernel compiles for the host against a dataflow stub, and,
     when the tt-metal RISC-V compiler is present, compiles to a RISC-V object
     without opening a device
  3. the golden DeltaNet recurrence matches the equivalent matrix form

Device mode (--device) refuses to start if any process holds /dev/tenstorrent/*.
It does not launch kernels yet; the launch path is part of the 7 AM bring-up.

usage:
  python models/qwen38/kernel_harness.py
  python models/qwen38/kernel_harness.py --device
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(HERE, "kernels")
DEVICE_KERNELS = [
    "short_conv.cpp",
    "deltanet_gates.cpp",
    "deltanet_step.cpp",
    "gated_rmsnorm.cpp",
    "gated_attention.cpp",
]
RISCV = "/home/jake/tt-metal/runtime/sfpi/compiler/bin/riscv-tt-elf-g++"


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


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        raise SystemExit("command failed: " + " ".join(cmd))
    return r


def compile_host_check():
    out = "/tmp/qwen38_ref_check"
    run(["g++", "-O2", "-std=c++17", os.path.join(KDIR, "host_ref_check.cpp"), "-o", out])
    r = run([out])
    print(r.stdout, end="")


def compile_kernels():
    stub_dir = "/tmp/qwen38_stub"
    os.makedirs(os.path.join(stub_dir, "api", "dataflow"), exist_ok=True)
    shutil.copy(os.path.join(KDIR, "host_dataflow_stub.hpp"),
                os.path.join(stub_dir, "api", "dataflow", "dataflow_api.h"))
    for name in DEVICE_KERNELS:
        src = os.path.join(KDIR, name)
        obj = f"/tmp/qwen38_{name}.o"
        run(["g++", "-std=c++17", "-fsyntax-only", "-I", stub_dir, "-I", KDIR, src])
        print(f"host syntax ok: {name}")
        if os.path.exists(RISCV):
            run([RISCV, "-mcpu=tt-bh", "-std=c++17", "-c", "-O2", "-I", stub_dir, "-I", KDIR, src, "-o", obj])
            print(f"riscv object ok: {name}")
        else:
            print(f"riscv compiler not found; skipped device-ISA compile of {name}")



def execute_kernels_on_host():
    stub = "/tmp/qwen38_stub/api/dataflow/dataflow_api.h"
    os.makedirs(os.path.dirname(stub), exist_ok=True)
    with open(stub, "w") as f:
        f.write("#pragma once\n#include <cstdint>\n#ifndef tt_l1_ptr\n#define tt_l1_ptr\n#endif\n")
    cases = [
        ("conv", "kernel_conv", "short_conv.cpp", "TEST_CONV"),
        ("gates", "kernel_gates", "deltanet_gates.cpp", "TEST_GATES"),
        ("delta", "kernel_delta", "deltanet_step.cpp", "TEST_DELTA"),
        ("gnorm", "kernel_gnorm", "gated_rmsnorm.cpp", "TEST_GNORM"),
        ("attn", "kernel_attn", "gated_attention.cpp", "TEST_ATTN"),
    ]
    src = os.path.join(KDIR, "host_kernel_exec.cpp")
    for tag, rename, kernel, flag in cases:
        out = f"/tmp/qwen38_exec_{tag}"
        run(["g++", "-O2", "-std=c++17", "-D_GNU_SOURCE", "-I", KDIR, "-I", "/tmp/qwen38_stub",
             f"-Dkernel_main={rename}", f'-DKERNEL_FILE="{kernel}"', f"-D{flag}", src, "-o", out])
        r = run([out])
        print(r.stdout, end="")

def check_reference_ops():
    import torch
    sys.path.insert(0, HERE)
    from reference import DeltaState, l2norm, rms_norm_gated

    torch.manual_seed(0)
    dk = 8
    S = torch.randn(dk, dk)
    k = l2norm(torch.randn(dk))
    v = torch.randn(dk)
    beta = torch.tensor(0.4)
    decay = torch.tensor(0.7)
    Sd = S * decay
    mem = (Sd * k[:, None]).sum(0)
    delta = (v - mem) * beta
    S2 = Sd + k[:, None] * delta[None, :]
    alt = (torch.eye(dk) - beta * torch.outer(k, k)) @ Sd + beta * torch.outer(k, v)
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
    ap.add_argument("--device", action="store_true")
    a = ap.parse_args()
    compile_host_check()
    compile_kernels()
    execute_kernels_on_host()
    check_reference_ops()
    if not a.device:
        print("CPU checks passed. Device kernels are written but not run.")
        return
    holders = device_holders()
    if holders:
        raise SystemExit(f"refusing device mode; cards held by {holders}")
    raise SystemExit("device kernel launch is not implemented yet; do it at bring-up")


if __name__ == "__main__":
    main()
