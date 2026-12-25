#!/usr/bin/env python3
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request

REPO = "acaiya/Qwen3.8-27B-W4A16-GPTQ-G128"
OUT = "/data/models/Qwen3.8-27B-GPTQ-G128"
CHUNK = 8 * 1024 * 1024
WORKERS = 24


def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Connection": "close"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def download_chunk(args):
    url, offset, end, path = args
    fd = os.open(path, os.O_WRONLY)
    try:
        for attempt in range(10):
            p = subprocess.run(
                ["curl", "-fsSL", "-m", "180", "-r", f"{offset}-{end}", url],
                capture_output=True,
            )
            if p.returncode == 0 and len(p.stdout) == end - offset + 1:
                os.pwrite(fd, p.stdout, offset)
                return len(p.stdout)
            if attempt == 9:
                raise RuntimeError(f"curl failed rc={p.returncode} len={len(p.stdout)} err={p.stderr[:200]}")
            time.sleep(1 + attempt)
    finally:
        os.close(fd)


def download_small(url, dest, size):
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return
    for attempt in range(10):
        p = subprocess.run(["curl", "-fsSL", "-m", "180", "-o", dest, url], capture_output=True)
        if p.returncode == 0 and os.path.exists(dest) and os.path.getsize(dest) == size:
            return
        if attempt == 9:
            raise RuntimeError(f"small download failed {url} rc={p.returncode} err={p.stderr[:200]}")
        time.sleep(1 + attempt)


def main():
    os.makedirs(OUT, exist_ok=True)
    info = json.loads(get(f"https://modelscope.cn/api/v1/models/{REPO}/repo/files?Revision=master&Recursive=True"))
    files = [f for f in info["Data"]["Files"] if f.get("Type", "blob") == "blob"]
    files.sort(key=lambda f: int(f.get("Size", 0)))
    for f in files:
        path = f["Path"]
        size = int(f.get("Size", 0))
        dest = os.path.join(OUT, path)
        os.makedirs(os.path.dirname(dest) or OUT, exist_ok=True)
        if os.path.exists(dest) and os.path.getsize(dest) == size:
            print(f"SKIP {path} {size}", flush=True)
            continue
        url = f"https://modelscope.cn/models/{REPO}/resolve/master/{path}"
        print(f"GET {path} {size/1e9:.2f}GB", flush=True)
        if size <= CHUNK:
            download_small(url, dest, size)
            continue
        with open(dest, "wb") as fh:
            fh.truncate(size)
        chunks = []
        off = 0
        while off < size:
            end = min(off + CHUNK - 1, size - 1)
            chunks.append((url, off, end, dest))
            off = end + 1
        t0 = time.time()
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for n in ex.map(download_chunk, chunks):
                done += n
        dt = time.time() - t0
        print(f"DONE {path} {done/1e9:.2f}GB in {dt:.1f}s = {done/dt/1e6:.2f}MB/s", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
