p = "/opt/infinilm-env/lib/python3.12/site-packages/transformers/utils/import_utils.py"
s = open(p).read()
old = 'return is_available and version.parse(torch_version) >= version.parse("2.6.0")'
new = 'return is_available and version.parse(version.parse(torch_version).base_version) >= version.parse("2.6.0")'
if old in s:
    s = s.replace(old, new, 1)
    open(p, "w").write(s)
    print("patched transformers torch version check")
else:
    print("pattern not found; already patched?", new in s)
