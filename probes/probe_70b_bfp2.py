"""Single-P150 DRAM fit and streaming matmul bandwidth probe for Llama-3.3-70B shapes."""
import argparse
import time
import ttnn


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--iters", type=int, default=200)
    args = p.parse_args()

    # Llama-3.3-70B shapes
    L, H, FF, KV, V = 80, 8192, 28672, 1024, 128256
    dev = ttnn.open_device(device_id=args.device_id)
    try:
        def alloc(shape, dt):
            return ttnn.zeros(shape, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)

        ffb = ((FF * 5 // 9 + 31) // 32) * 32  # 15936: BFP2-equivalent byte count in BFP4 tiles
        keep = [
            alloc((V, H), ttnn.bfloat16),
            alloc((H, V), ttnn.bfloat16),
        ]
        for _ in range(L):
            keep += [
                alloc((H, H), ttnn.bfloat4_b),
                alloc((H, KV), ttnn.bfloat4_b),
                alloc((H, KV), ttnn.bfloat4_b),
                alloc((H, H), ttnn.bfloat4_b),
            ]
            keep += [
                alloc((H, ffb), ttnn.bfloat4_b),
                alloc((H, ffb), ttnn.bfloat4_b),
                alloc((ffb, H), ttnn.bfloat4_b),
            ]
        kv = [alloc((1, 8, 8192, 128), ttnn.bfloat8_b) for _ in range(2 * L)]
        print(f"70B probe allocated {len(keep)} weight tensors + {len(kv)} KV tensors")
        if hasattr(ttnn, "get_memory_view"):
            print(ttnn.get_memory_view(dev, ttnn.BufferType.DRAM))

        x = ttnn.rand((1, 1, 32, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w = keep[2 + 4]
        y = ttnn.matmul(x, w)  # warmup / compile
        ttnn.synchronize_device(dev)

        t0 = time.time()
        for _ in range(args.iters):
            y = ttnn.matmul(x, w)
        ttnn.synchronize_device(dev)
        dt = time.time() - t0

        bytes_per = H * ffb * 0.5625
        print(f"70B MLP-sized matmul: {dt / args.iters * 1e3:.3f} ms/call, ~{bytes_per * args.iters / dt / 1e9:.0f} GB/s")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
