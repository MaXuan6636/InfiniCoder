#!/usr/bin/env python3
"""Release raw GPTQ/AWQ checkpoint tensors after W4 Marlin repack to halve VRAM."""
import sys

ROOT = "/data/InfiniLM/csrc/layers"

# 1) W4Execution: stop retaining raw checkpoint tensors
p = f"{ROOT}/quantization/w4_execution.cpp"
s = open(p).read()
if "raw_leases_(raw)" in s:
    s = s.replace(
        ": owner_(runtime.shared_from_this()), raw_leases_(raw), weight_(prepared.at(\"qweight\")),",
        ": owner_(runtime.shared_from_this()), weight_(prepared.at(\"qweight\")),",
    )
    old = "empty_bias_(prepared.at(\"empty_bias\")), k_(k), n_(n), scheme_(scheme), group_(group), full_(full) {}"
    new = "empty_bias_(prepared.at(\"empty_bias\")), k_(k), n_(n), scheme_(scheme), group_(group), full_(full) { (void)raw; }"
    if old in s:
        s = s.replace(old, new)
    open(p, "w").write(s)
    print("patched", p)
else:
    print("already patched or pattern missing in", p)

ph = f"{ROOT}/quantization/w4_execution.hpp"
h = open(ph).read()
if "    ParamsMap raw_leases_;\n" in h:
    h = h.replace("    ParamsMap raw_leases_;\n", "")
    open(ph, "w").write(h)
    print("patched", ph)

# 2) BaseLinear: drop raw quantized parameters right after successful prepare
pb = f"{ROOT}/linear/base_linear.cpp"
b = open(pb).read()
needle = "    w4_prepared_ = true; // only after every validation, allocation, map copy and final drain succeeded\n    return candidate;"
if needle in b and "local_weights_.clear();" not in b:
    repl = (
        "    w4_prepared_ = true; // only after every validation, allocation, map copy and final drain succeeded\n"
        "    // Release raw checkpoint tensors now that repacked Marlin tensors own their storage.\n"
        "    local_weights_.clear();\n"
        "    bound_params_.clear();\n"
        "    return candidate;"
    )
    b = b.replace(needle, repl)
    open(pb, "w").write(b)
    print("patched", pb)
else:
    print("already patched or pattern missing in", pb)
