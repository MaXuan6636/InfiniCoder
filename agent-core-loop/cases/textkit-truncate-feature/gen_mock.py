"""Generate a mock script for the textkit-truncate-feature case.

This script is for FRAMEWORK verification only (no real model available).
For the real case, replace this with a real model backend via env.
"""
import json
import os

def call(name, **args):
    return {"content": "", "tool_calls": [{"name": name, "arguments": args}]}

truncate_code = (
    'def truncate(text, limit):\n'
    '    """Truncate text to limit chars with ellipsis; raise ValueError on negative limit."""\n'
    '    if limit < 0:\n'
    '        raise ValueError("limit must be non-negative")\n'
    '    if len(text) <= limit:\n'
    '        return text\n'
    '    return text[:limit] + "..."\n'
    '\n'
    '\n'
)

test_code = (
    'import unittest\n'
    '\n'
    'from textkit import truncate\n'
    '\n'
    '\n'
    'class TruncateTest(unittest.TestCase):\n'
    '    def test_over_limit(self):\n'
    '        self.assertEqual(truncate("abcdef", 3), "abc...")\n'
    '\n'
    '    def test_within_limit(self):\n'
    '        self.assertEqual(truncate("abc", 10), "abc")\n'
    '\n'
    '    def test_empty(self):\n'
    '        self.assertEqual(truncate("", 3), "")\n'
    '\n'
    '    def test_negative(self):\n'
    '        with self.assertRaises(ValueError):\n'
    '            truncate("abc", -1)\n'
    '\n'
    '\n'
    'if __name__ == "__main__":\n'
    '    unittest.main()\n'
)

script = [
    call("list_files"),
    call("read_file", path="textkit.py"),
    call("apply_patch", path="textkit.py",
         old="def word_count(text):",
         new=truncate_code + "def word_count(text):"),
    call("write_file", path="test_truncate.py", content=test_code),
    call("run_command", command="python -m unittest discover -s . -p 'test_*.py'"),
    call("finish", summary="Added truncate() with 4 behaviors and unit tests", status="success"),
]

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "mock_script.json")
with open(out, "w", encoding="utf-8") as fh:
    json.dump({"script": script, "finish_summary": "Added truncate feature"},
              fh, ensure_ascii=False, indent=2)
print("mock script written:", len(script), "steps ->", out)
