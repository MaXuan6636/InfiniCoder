#!/usr/bin/env python3
import concurrent.futures
import json
import os
import sys
import time
import urllib.request

REPO = "acaiya/Qwen3.8-27B-W4A16-GPTQ-G128"
OUT = "/data/models/Qwen3.8-27B-GPTQ-G128"
CHUNK = 8 * 1024 * 1024
WORKERS = 24
UA = {"User-Agent": "Mozilla/5.0"}


def get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def download_chunk(args):
    url, offset, end, path = args
    fd = os.open(path, os.O_WRONLY)
    try:
        for attempt in range(8):
            try:
                req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={offset}-{end}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                if len(data) != end - offset + 1:
                    raise ValueError(f"short read {len(data)} != {end-offset+1}")
                os.pwrite(fd, data, offset)
                return len(data)
            except Exception as e:
                if attempt == 7:
                    raise
                time.sleep(1 + attempt)
    finally:
        os.close(fd)


def main():
    os.makedirs(OUT, exist_ok=True)
    info = json.loads(get(f"https://modelscope.cn/api/v1/models/{REPO}/repo/files?Revision=master&Recursive=True"))
    files = [f for f in info["Data"]["Files"] if f.get("Type", "blob") == "blob"]
    files.sort(key=lambda f: f.get("Size", 0))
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
            for attempt in range(8):
                try:
                    data = get(url, timeout=120)
                    if len(data) != size:
                        raise ValueError(f"short read {len(data)} != {size}")
                    with open(dest, "wb") as fh:
                        fh.write(data)
                    break
                except Exception as e:
                    if attempt == 7:
                        raise
                    time.sleep(2)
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
