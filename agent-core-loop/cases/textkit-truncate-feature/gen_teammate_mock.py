"""Generate a mock script in InfiniCoder's native <tool_call> text format.

This lets teammate A's run_agent.sh (the unified entrypoint) drive this same
case during joint debugging, without a real model.
"""
import json
import os

def tc(name, **args):
    inner = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
    return f"<tool_call>\n{inner}\n</tool_call>"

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
    tc("list_files"),
    tc("read_file", path="textkit.py"),
    tc("apply_patch", path="textkit.py", old="def word_count(text):",
       new=truncate_code + "def word_count(text):"),
    tc("write_file", path="test_truncate.py", content=test_code),
    tc("run_command", command="python -m unittest discover -s . -p 'test_*.py'"),
    tc("finish", summary="Added truncate() with 4 behaviors and unit tests", status="success"),
]

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "mock_script_teammate.json")
with open(out, "w", encoding="utf-8") as fh:
    json.dump({"script": script, "finish_summary": "Added truncate feature"},
              fh, ensure_ascii=False, indent=2)
print("teammate-format mock script:", len(script), "steps ->", out)
