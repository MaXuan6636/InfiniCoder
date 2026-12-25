p = "/opt/infinilm-env/lib/python3.12/site-packages/transformers/distributed/fsdp.py"
s = open(p).read()
old = """if is_torch_distributed_available():
    from torch.distributed._composable.fsdp import fully_shard
    try:
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy
except ImportError:
    CPUOffloadPolicy = MixedPrecisionPolicy = None"""
new = """if is_torch_distributed_available():
    from torch.distributed._composable.fsdp import fully_shard
    try:
        from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy
    except ImportError:
        CPUOffloadPolicy = MixedPrecisionPolicy = None"""
if old in s:
    s = s.replace(old, new, 1)
    open(p, "w").write(s)
    print("fixed fsdp indentation")
else:
    print("pattern not found; showing lines")
    lines = s.splitlines()
    for i in range(30, 48):
        print(i + 1, lines[i])
