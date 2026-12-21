import unittest

from agent.llm.tool_parser import format_tool_schemas, normalize_tool_call, parse_tool_calls


class ToolParserTest(unittest.TestCase):
    def test_parse_tagged_call(self):
        text = 'Let me look.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>'
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "read_file")
        self.assertEqual(calls[0].arguments, {"path": "a.py"})

    def test_parse_fenced_json(self):
        text = '```json\n{"name": "list_files", "arguments": {}}\n```'
        calls = parse_tool_calls(text)
        self.assertEqual(calls[0].name, "list_files")

    def test_parse_raw_json(self):
        calls = parse_tool_calls('{"tool": "finish", "args": {"summary": "done"}}')
        self.assertEqual(calls[0].name, "finish")
        self.assertEqual(calls[0].arguments["summary"], "done")

    def test_invalid_returns_empty(self):
        self.assertEqual(parse_tool_calls("just some text"), [])
        self.assertEqual(parse_tool_calls('<tool_call>{"name": "x", "arguments": "not-json"}</tool_call>'), [])

    def test_parse_deepseek_dsml_multiple_invokes(self):
        text = (
            '\n\n<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="read_file">\n'
            '<｜｜DSML｜｜ parameter name="path" string="true">calc.py</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>\n'
            '<｜｜DSML｜｜ invoke name="read_file">\n'
            '<｜｜DSML｜｜ parameter name="path" string="true">test_calc.py</｜｜DSML｜｜ parameter>\n'
            '<｜｜DSML｜｜ parameter name="start_line" string="false">1</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>\n'
            '</｜｜DSML｜｜ calls>'
        )
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].name, "read_file")
        self.assertEqual(calls[0].arguments, {"path": "calc.py"})
        self.assertEqual(calls[1].arguments, {"path": "test_calc.py", "start_line": 1})

    def test_parse_dsml_ascii_pipes_and_nested_json(self):
        text = (
            '<|DSML| invoke name="apply_patch">'
            '<|DSML| parameter name="path" string="true">a.py</|DSML| parameter>'
            '<|DSML| parameter name="old" string="true">x = 1</|DSML| parameter>'
            '<|DSML| parameter name="replace_all" string="false">true</|DSML| parameter>'
            '</|DSML| invoke>'
        )
        calls = parse_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].arguments, {"path": "a.py", "old": "x = 1", "replace_all": True})

    def test_dsml_ignored_when_no_invoke(self):
        self.assertEqual(parse_tool_calls("<｜｜DSML｜｜ calls></｜｜DSML｜｜ calls>"), [])

    def test_normalize_openai_style(self):
        raw = {"function": {"name": "read_file", "arguments": '{"path": "b.py"}'}}
        self.assertEqual(normalize_tool_call(raw), {"name": "read_file", "arguments": {"path": "b.py"}})

    def test_format_schemas(self):
        schemas = [{"name": "read_file", "description": "Read", "parameters": {
            "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}}, "required": ["path"]}}]
        rendered = format_tool_schemas(schemas)
        self.assertIn("read_file(path: string, start_line?: integer)", rendered)


if __name__ == "__main__":
    unittest.main()
