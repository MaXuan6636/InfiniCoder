p = "/data/InfiniLM/third_party/InfiniCore/submodules/InfiniOps/src/operator.h"
s = open(p).read()
old = '"no active operator implementation supports these parameters"'
new = '"[" + std::string(typeid(Key).name()) + "] no active operator implementation supports these parameters"'
if old in s:
    s = s.replace(old, new, 1)
    open(p, "w").write(s)
    print("patched operator.h error message")
else:
    print("pattern not found; already patched?", "typeid(Key).name()" in s)
