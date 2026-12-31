
import numpy as np, torch, sys

def decode_bfp8_tiles_rowmajor(raw_u8):
    """raw_u8: uint8 [ntiles, 1088] -> float32 [ntiles, 32, 32] row-major within tile."""
    n = raw_u8.shape[0]
    exps = raw_u8[:, :64]
    mant = raw_u8[:, 64:].reshape(n, 4, 16, 16)
    e = exps.reshape(n, 4, 16).astype(np.int32)[:, :, :, None]
    m = mant.astype(np.int32)
    sign = m >> 7
    man = m & 0x7F
    shift = np.zeros_like(man)
    cur = man.copy()
    for s in range(7):
        need = (cur < 0x40) & (man != 0)
        cur = np.where(need, cur << 1, cur)
        shift = np.where(need, s + 1, shift)
    newman = (cur << 1) & 0x7F
    man_n = np.where(man == 0, man, newman)
    exp = e - shift
    denorm = (shift > e) & (man != 0)
    bits = (sign << 31) | (np.maximum(exp, 0) << 23) | (man_n << 16)
    bits = np.where((man == 0) | denorm, sign << 31, bits)
    f = bits.astype(np.uint32).view(np.float32)
    out = np.zeros((n, 32, 32), dtype=np.float32)
    out[:, :16, :16] = f[:, 0]
    out[:, :16, 16:] = f[:, 1]
    out[:, 16:, :16] = f[:, 2]
    out[:, 16:, 16:] = f[:, 3]
    return out

def load_tiles(path):
    import os
    size = os.path.getsize(path)
    hdr = size % 1088
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=hdr)
    return raw.reshape(-1, 1088), hdr

if __name__ == "__main__":
    import ttnn
    path = sys.argv[1]
    tiles, hdr = load_tiles(path)
    print("hdr", hdr, "tiles", tiles.shape[0], flush=True)
    t = ttnn.load_tensor(path)
    ref = ttnn.to_torch(t).to(torch.bfloat16)
    print("ref", tuple(ref.shape), ref.dtype, flush=True)
    dec = decode_bfp8_tiles_rowmajor(np.asarray(tiles))
    H, W = int(ref.shape[-2]), int(ref.shape[-1])
    nt = (W + 31)//32
    kt = tiles.shape[0] // nt
    grid = dec.reshape(kt, nt, 32, 32).transpose(0, 2, 1, 3).reshape(kt*32, nt*32)
    got = torch.from_numpy(grid[:H, :W].copy()).to(torch.bfloat16)
    print("equal", torch.equal(got, ref), "maxdiff", (got.float()-ref.float()).abs().max().item(), flush=True)

