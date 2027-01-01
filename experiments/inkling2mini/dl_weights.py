#!/usr/bin/env python3
"""Rate-limited, resumable download of jannisai/Inkling-2-Mini-BFP4-BFP8-P150A into an HF cache on /mnt/backup.
Single stream, throttled to RATE_MB_S, writes *.incomplete then renames; verifies LFS sha256."""
import hashlib, json, os, sys, time, urllib.request
REPO = "jannisai/Inkling-2-Mini-BFP4-BFP8-P150A"
REV = "d8dae6cf392c545da8d9b1abfb77c9a009c950ae"
HF_HOME = "/mnt/backup/inkling/hf"
RATE = float(os.environ.get("RATE_MB_S", "40")) * 1e6
CHUNK = 4 << 20
d = os.path.join(HF_HOME, "hub", "models--" + REPO.replace("/", "--"))
blobs = os.path.join(d, "blobs"); snap = os.path.join(d, "snapshots", REV)
os.makedirs(blobs, exist_ok=True); os.makedirs(snap, exist_ok=True); os.makedirs(os.path.join(d, "refs"), exist_ok=True)
open(os.path.join(d, "refs", "main"), "w").write(REV)
def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "tinytens-dl"}), timeout=120)
tree = json.load(get(f"https://huggingface.co/api/models/{REPO}/tree/{REV}?recursive=true"))
files = [f for f in tree if f.get("type") == "file"]
total = sum(f["size"] for f in files)
print(f"[{time.strftime(chr(37)+chr(88))}] {len(files)} files, {total/1e9:.2f} GB, rate cap {RATE/1e6:.0f} MB/s", flush=True)
done = 0; t0 = time.time(); sent = 0
for f in sorted(files, key=lambda f: f["path"]):
    p = f["path"]; dst = os.path.join(snap, p); os.makedirs(os.path.dirname(dst), exist_ok=True)
    sha = (f.get("lfs") or {}).get("oid")
    blob = os.path.join(blobs, sha if sha else hashlib.sha1(p.encode()).hexdigest() + ".reg")
    if os.path.lexists(dst) and os.path.exists(os.path.realpath(dst)) and os.path.getsize(os.path.realpath(dst)) == f["size"]:
        done += f["size"]; continue
    if not (os.path.exists(blob) and os.path.getsize(blob) == f["size"]):
        tmp = blob + ".incomplete"; off = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/{p}"
        for attempt in range(20):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "tinytens-dl", **({"Range": f"bytes={off}-"} if off else {})})
                with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "ab" if off and r.status == 206 else "wb") as out:
                    if off and r.status != 206: off = 0
                    while True:
                        b = r.read(CHUNK)
                        if not b: break
                        out.write(b); sent += len(b)
                        ahead = sent / RATE - (time.time() - t0)
                        if ahead > 0: time.sleep(ahead)
                break
            except Exception as e:
                print("retry", p, repr(e), flush=True); time.sleep(10)
                off = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if os.path.getsize(tmp) != f["size"]:
            sys.exit(f"size mismatch {p}: {os.path.getsize(tmp)} != {f["size"]}")
        if sha:
            h = hashlib.sha256()
            with open(tmp, "rb") as fh:
                for b in iter(lambda: fh.read(CHUNK), b""): h.update(b)
            if h.hexdigest() != sha: os.remove(tmp); sys.exit(f"sha256 mismatch {p}")
        os.replace(tmp, blob)
    if os.path.lexists(dst): os.remove(dst)
    os.symlink(os.path.relpath(blob, os.path.dirname(dst)), dst)
    done += f["size"]
    print(f"[{time.strftime(chr(37)+chr(88))}] {done/1e9:.2f}/{total/1e9:.2f} GB {p}", flush=True)
print(f"[{time.strftime(chr(37)+chr(88))}] DONE", flush=True)
