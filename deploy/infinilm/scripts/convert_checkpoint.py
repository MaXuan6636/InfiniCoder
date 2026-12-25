#!/usr/bin/env python3
"""Convert fused GPTQ linear_attn checkpoint to InfiniLM Qwen3.5 layout.

- split linear_attn.in_proj_qkv.{qweight,qzeros,scales,g_idx} into q/k/v
- dequantize linear_attn.in_proj_z.* into bf16 dense in_proj_z.weight
- copy everything else unchanged
"""
import json
import os
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

SRC = "/data/models/Qwen3.8-27B-GPTQ-G128"
DST = "/data/models/Qwen3.8-27B-GPTQ-G128-iinlm"

cfg = json.load(open(f"{SRC}/config.json"))
tcfg = cfg["text_config"]
HIDDEN = int(tcfg["hidden_size"])
KEY_DIM = int(tcfg["linear_key_head_dim"]) * int(tcfg["linear_num_key_heads"])
VAL_DIM = int(tcfg["linear_value_head_dim"]) * int(tcfg["linear_num_value_heads"])
print(f"hidden={HIDDEN} key_dim={KEY_DIM} val_dim={VAL_DIM}", flush=True)

src_index = json.load(open(f"{SRC}/model.safetensors.index.json"))
lname = "model.language_model.layers."
# find layer indices that have linear_attn.in_proj_qkv.qweight
layers = sorted({
    int(k.split(".")[3])
    for k in src_index["weight_map"]
    if k.startswith(lname) and ".linear_attn.in_proj_qkv.qweight" in k
})
print("linear_attn layers:", len(layers), layers[:5], "...", flush=True)


def unpack_qweight(qw):
    # qw: [in/8, out] int32 -> [in, out] float32
    return torch.stack([(qw >> (4 * i)) & 0xF for i in range(8)], dim=1).reshape(-1, qw.shape[1]).float()


def unpack_zeros(qz, out_features):
    g = qz.shape[0]
    return torch.stack([(qz >> (4 * i)) & 0xF for i in range(8)], dim=2).reshape(g, out_features).float()


def split_qkv(prefix, tensors_out, prefix_names):
    qw = tensors_out[prefix + ".qweight"]
    qz = tensors_out[prefix + ".qzeros"]
    sc = tensors_out[prefix + ".scales"]
    gi = tensors_out[prefix + ".g_idx"]
    nq, nk, nv = KEY_DIM, KEY_DIM, VAL_DIM
    offsets = [("q", 0, nq, prefix_names[0]), ("k", nq, nq, prefix_names[1]), ("v", nq + nk, nv, prefix_names[2])]
    for name, start, width, newprefix in offsets:
        tensors_out[newprefix + ".qweight"] = qw[:, start:start + width].contiguous().clone()
        tensors_out[newprefix + ".scales"] = sc[:, start:start + width].contiguous().clone()
        tensors_out[newprefix + ".qzeros"] = qz[:, start // 8:(start + width) // 8].contiguous().clone()
        tensors_out[newprefix + ".g_idx"] = gi.contiguous().clone()
    del tensors_out[prefix + ".qweight"], tensors_out[prefix + ".qzeros"], tensors_out[prefix + ".scales"], tensors_out[prefix + ".g_idx"]


def dequant_z(prefix, tensors_out):
    qw = tensors_out[prefix + ".qweight"]
    qz = tensors_out[prefix + ".qzeros"]
    sc = tensors_out[prefix + ".scales"].float()
    gi = tensors_out[prefix + ".g_idx"].long()
    Q = unpack_qweight(qw)                      # [in, out]
    Z = unpack_zeros(qz, qw.shape[1]) + 1.0     # [g, out]
    W = (Q - Z[gi]) * sc[gi]                    # [in, out]
    weight = W.t().contiguous().to(torch.bfloat16)  # [out, in]
    del tensors_out[prefix + ".qweight"], tensors_out[prefix + ".qzeros"], tensors_out[prefix + ".scales"], tensors_out[prefix + ".g_idx"]
    tensors_out[prefix + ".weight"] = weight


def main():
    if os.path.exists(DST):
        shutil.rmtree(DST)
    os.makedirs(DST, exist_ok=True)
    # copy non-safetensors files
    for name in os.listdir(SRC):
        if not name.endswith(".safetensors") and name != "model.safetensors.index.json":
            shutil.copy2(os.path.join(SRC, name), os.path.join(DST, name))
    new_wm = {}
    new_meta = dict(src_index.get("metadata", {}))
    shards = sorted({f for f in os.listdir(SRC) if f.endswith(".safetensors")})
    for shard in shards:
        t0 = time.time()
        print("loading", shard, flush=True)
        sd = load_file(os.path.join(SRC, shard), device="cpu")
        meta = {}
        with safe_open(os.path.join(SRC, shard), framework="pt", device="cpu") as h:
            meta = h.metadata() or {}
        out = {}
        for key, tensor in sd.items():
            if ".linear_attn.in_proj_qkv." in key:
                continue
            if ".linear_attn.in_proj_z." in key:
                continue
            out[key] = tensor
        # process each layer present in this shard via qkv key
        for layer in layers:
            base = f"{lname}{layer}.linear_attn."
            qkv_prefix = base + "in_proj_qkv"
            if (qkv_prefix + ".qweight") not in sd:
                continue
            # move raw tensors into working dict then split/dequant
            work = {}
            for suf in ("qweight", "qzeros", "scales", "g_idx"):
                work[qkv_prefix + "." + suf] = sd[qkv_prefix + "." + suf]
                zprefix = base + "in_proj_z"
                work[zprefix + "." + suf] = sd[zprefix + "." + suf]
            split_qkv(qkv_prefix, work, (base + "in_proj_q", base + "in_proj_k", base + "in_proj_v"))
            dequant_z(base + "in_proj_z", work)
            out.update(work)
        for k in out:
            new_wm[k] = shard
        save_file(out, os.path.join(DST, shard), metadata=meta)
        print(f"saved {shard}: {len(out)} tensors in {time.time()-t0:.1f}s", flush=True)
        del sd, out
    idx_out = {"metadata": new_meta, "weight_map": new_wm}
    json.dump(idx_out, open(f"{DST}/model.safetensors.index.json", "w"), indent=2)
    print("CONVERT_DONE", flush=True)


if __name__ == "__main__":
    main()
