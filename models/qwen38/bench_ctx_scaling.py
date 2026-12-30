#!/usr/bin/env python3
"""Measure Qwen3.8-27B traced decode tok/s against context length on Card 0.

For each attention path (fpu_flash_decode = new tile-cache flash decode, brisc_scalar = old
scalar BRISC attention) the decoder fills its KV cache by decoding up to each window start,
then times 32 consecutive traced steps. Run from the TinyTens root with TT_VISIBLE_DEVICES=0.
"""
import argparse, json, os, sys, time
import ttnn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from decode_qwen38_card import Qwen38CardDecoder

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--paths", default="fpu,brisc", help="comma list of fpu, brisc")
ap.add_argument("--windows", default="16,128,256,512,1024,2048,3072,4096")
ap.add_argument("--max-len", type=int, default=8192)
ap.add_argument("--tokens", type=int, default=32)
ap.add_argument("--out", default="out/qwen38/decode_ctx_scaling.json")
a = ap.parse_args()
if os.environ.get("TT_VISIBLE_DEVICES") != "0":
    raise SystemExit("Run only with TT_VISIBLE_DEVICES=0")

windows = [int(x) for x in a.windows.split(",")]
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=128 << 20)
out = {"note": "traced greedy decode, teacher-forced cycling token ids, windows of %d tokens, max_len %d, Card 0"
       % (a.tokens, a.max_len), "runs": {}}
try:
    for p in a.paths.split(","):
        fa = p == "fpu"
        name = "fpu_flash_decode" if fa else "brisc_scalar"
        D = Qwen38CardDecoder(dev, "weights/qwen38_27b_src", "weights/qwen38_27b_55bpw_card", n_layers=64,
                              max_len=a.max_len, load_head=True, use_trace=True, fpu_attn=fa)
        D.reset()
        rows, wi, tok = [], 0, 1000
        limit = min(a.max_len, windows[-1] + a.tokens)
        while D.pos < limit:
            if wi < len(windows) and D.pos >= windows[wi]:
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                for _ in range(a.tokens):
                    tok = D.step_argmax(tok, use_trace=True)
                dt = time.perf_counter() - t0
                rows.append({"ctx_start": windows[wi], "tokens": a.tokens,
                             "tok_s": round(a.tokens / dt, 3), "ms_per_tok": round(dt * 1e3 / a.tokens, 2)})
                print(name, rows[-1], flush=True)
                wi += 1
            else:
                tok = D.step_argmax(tok, use_trace=True)
        out["runs"][name] = rows
        out["dram_gib_" + name] = D.total_dram_bytes / 2**30
        del D
finally:
    ttnn.close_mesh_device(dev)
json.dump(out, open(a.out, "w"), indent=1)
print("DONE")
