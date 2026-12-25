#!/usr/bin/env python3
import json
import torch
from safetensors import safe_open

QDIR = "/data/models/Qwen3.8-27B-GPTQ-G128"
ODIR = "/mnt/moark-models/Qwen3.8-27B"
qi = json.load(open(f"{QDIR}/model.safetensors.index.json"))["weight_map"]
oi = json.load(open(f"{ODIR}/model.safetensors.index.json"))["weight_map"]

prefix = "model.language_model.layers.0.linear_attn.in_proj_z."
with safe_open(f"{QDIR}/{qi[prefix+'qweight']}", framework="pt", device="cpu") as h:
    qw = h.get_tensor(prefix + "qweight")
    qz = h.get_tensor(prefix + "qzeros")
    sc = h.get_tensor(prefix + "scales")
    gi = h.get_tensor(prefix + "g_idx")
okey = "model.language_model.layers.0.linear_attn.in_proj_z.weight"
with safe_open(f"{ODIR}/{oi[okey]}", framework="pt", device="cpu") as h:
    ref = h.get_tensor(okey)
print("ref", ref.shape, ref.dtype, "qw", qw.shape, "qz", qz.shape, "sc", sc.shape, "gi", gi.shape)
print("gi head", gi[:5].tolist(), gi[-5:].tolist(), "unique", torch.unique(gi).tolist()[:5], "qz unique", torch.unique(qz).tolist()[:5])

in_f, out_f = 5120, 6144
groups = sc.shape[0]
scales = sc.float()  # [g, out]
zeros_word = qz  # [g, out/8]
Z = torch.stack([(zeros_word >> (4 * i)) & 0xF for i in range(8)], dim=2).reshape(groups, out_f).float()  # [g,out]
g = gi.long()  # [in]
# orientation A: nibble i -> input j*8+i
QA = torch.stack([(qw >> (4 * i)) & 0xF for i in range(8)], dim=1).reshape(in_f, out_f).float()
# orientation B: nibble i -> input j*8+(7-i)
QB = torch.stack([(qw >> (4 * (7 - i))) & 0xF for i in range(8)], dim=1).reshape(in_f, out_f).float()
ref_f = ref.float()
for name, Q in [("low-first", QA), ("high-first", QB)]:
    for zname, zval in [("z+1", Z + 1), ("z", Z)]:
        W = (Q - zval[g]) * scales[g]  # [in, out]
        WT = W.t()  # [out,in]
        cos = torch.nn.functional.cosine_similarity(WT.flatten()[::37], ref_f.flatten()[::37], dim=0).item()
        mae = (WT - ref_f).abs().mean().item()
        print(name, zname, "cos", round(cos, 6), "mae", mae, "ref_std", ref_f.std().item(), "w_std", WT.std().item())
