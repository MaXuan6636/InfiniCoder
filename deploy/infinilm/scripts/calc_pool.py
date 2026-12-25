import json, math, os
from safetensors import safe_open

d = "/data/models/Qwen3.8-27B-GPTQ-G128-iinlm"
idx = json.load(open(d + "/model.safetensors.index.json"))["weight_map"]
files = sorted(set(idx.values()))
classes = [32*1024, 256*1024, 1024*1024, 2*1024*1024, 4*1024*1024, 8*1024*1024,
           16*1024*1024, 32*1024*1024, 64*1024*1024, 128*1024*1024, 256*1024*1024]

def pool_size(n):
    if n == 0:
        return 0
    for c in classes:
        if n <= c:
            return c
    return n

bpe_map = {"F32": 4, "F16": 2, "BF16": 2, "I32": 4, "I64": 8, "U8": 1, "I8": 1}
tot_raw = 0
tot_pool = 0
dense = 0
n_q = 0
for f in files:
    with safe_open(os.path.join(d, f), framework="pt", device="cpu") as h:
        for k in h.keys():
            sl = h.get_slice(k)
            shp = sl.get_shape()
            n = math.prod(shp)
            dt = sl.get_dtype()
            b = n * bpe_map.get(dt, 2)
            if k.endswith(".qweight"):
                n_q += 1
                tot_raw += b
                tot_pool += pool_size(b)
            elif k.endswith(".scales"):
                tot_raw += b
                tot_pool += pool_size(b)
            elif k.endswith(".qzeros"):
                pass
            elif k.endswith(".g_idx"):
                pass
            else:
                dense += b
print("num W4 qweight", n_q)
print("raw qweight+scales GiB", round(tot_raw / 2**30, 2))
print("pool rounded packed+scales GiB", round(tot_pool / 2**30, 2))
print("dense GiB", round(dense / 2**30, 2))
print("steady total GiB", round((tot_pool + dense) / 2**30, 2))
