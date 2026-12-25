"""分层记忆与上下文压缩测试（成员 A 优化）。"""

from __future__ import annotations

import unittest

from agent.memory import ExecutionMemory, HierarchicalMemory, MemoryManager


def _assert_no_orphan_tools(messages: list[dict]) -> bool:
    pending: set[str] = set()
    for msg in messages:
        if msg.get("role") == "tool":
            cid = msg.get("tool_call_id")
            if not cid or cid not in pending:
                return False
            pending.discard(cid)
        for call in msg.get("tool_calls") or []:
            cid = call.get("id")
            if cid:
                pending.add(cid)
    return not pending


class HierarchicalMemoryTest(unittest.TestCase):
    def test_implements_memory_manager_contract(self):
        self.assertIsInstance(HierarchicalMemory(), MemoryManager)

    def test_native_tool_calls_roundtrip_and_safe_compress(self):
        m = HierarchicalMemory(max_history_messages=6, summary_top_k=3)
        m.reset("system", "Fix truncate(text, limit) in textkit.py")
        for i in range(6):
            cid = f"call_{i}"
            m.add_assistant_tool_calls("", [{
                "id": cid, "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "textkit.py"}'},
            }])
            m.add_tool_result(cid, "read_file", f"[tool ok] line {i}: def truncate(text, limit):")
            m.add_observation(f"[observation] step {i} textkit.py")
        m.compress()
        msgs = m.build_messages()
        self.assertEqual(msgs[0]["role"], "system")
        self.assertTrue(_assert_no_orphan_tools(msgs))
        self.assertGreaterEqual(m.stats.compressions, 1)
        self.assertGreater(m.stats.messages_dropped, 0)

    def test_relevance_summary_keeps_key_facts(self):
        m = HierarchicalMemory(max_history_messages=4, summary_top_k=4, summary_max_chars=1200)
        m.reset("system", "Implement truncate in textkit.py")
        m.record_edit("textkit.py", "modified")
        m.record_failure("149021306622", ["AssertionError: truncate() not implemented"])
        # 关键事实在前、无关注释在后：压缩时旧消息被裁掉，相关性摘要应将其捞回
        m.add_observation("ERROR: AssertionError: truncate() not implemented in textkit.py")
        m.add_observation("Edited textkit.py adding truncate(text, limit)")
        for i in range(8):
            m.add_observation(f"filler message {i} nothing important")
        m.compress()
        joined = "\n".join(str(msg.get("content") or "") for msg in m.build_messages())
        self.assertIn("memory summary", joined)
        self.assertIn("textkit.py", joined)
        self.assertIn("149021306622", joined)

    def test_long_term_memory_injection(self):
        m = HierarchicalMemory()
        m.reset("system", "Fix calc.py add function")
        m.record_edit("calc.py", "modified")
        m.repo_knowledge.observe("def add(a, b): return a + b")
        m.record_failure("hash_42", ["AssertionError: add"])
        msgs = m.build_messages()
        joined = "\n".join(str(msg["content"]) for msg in msgs)
        self.assertIn("[long-term memory]", joined)
        self.assertIn("calc.py", joined)
        self.assertIn("add", joined)
        self.assertIn("hash_42", joined)

    def test_repeated_failure_detected(self):
        m = HierarchicalMemory()
        m.reset("system", "task")
        m.record_failure("fp_x", ["error"])
        self.assertFalse(m.failure_record.repeated("fp_x"))
        m.record_failure("fp_x", ["error"])
        self.assertTrue(m.failure_record.repeated("fp_x"))
        self.assertEqual(m.stats.repeated_explorations, 1)

    def test_sliding_mode_still_available(self):
        m = ExecutionMemory(max_history_messages=4)
        m.reset("system", "task")
        for i in range(8):
            m.add_observation(f"msg {i}")
        m.compress()
        self.assertLessEqual(len(m.messages), 4)
        self.assertTrue(_assert_no_orphan_tools(m.build_messages()))

    def test_stable_prefix_with_dynamic_long_term(self):
        """缓存感知：system + 首条任务消息稳定不变，动态长期记忆只追加在尾部。"""
        m = HierarchicalMemory()
        m.reset("system prompt", "Fix truncate in textkit.py")
        prefix = m.build_messages()[:2]
        m.record_edit("textkit.py", "modified")
        m.repo_knowledge.observe("def truncate(text, limit): pass")
        m.record_failure("fp_hash", ["AssertionError: truncate missing"])
        for i in range(5):
            m.add_observation(f"observation {i}")
        msgs = m.build_messages()
        self.assertEqual(msgs[:2], prefix)
        self.assertIn("[long-term memory]", msgs[-1]["content"])
        self.assertIn("AssertionError: truncate missing", msgs[-1]["content"])

    def test_dynamic_compression_by_char_budget(self):
        """上下文字符预算超限时触发自适应压缩，而不必等消息数达到上限。"""
        m = HierarchicalMemory(max_history_messages=100, max_context_chars=600, summary_max_chars=300)
        m.reset("system", "Implement truncate in textkit.py")
        for i in range(20):
            m.add_observation(f"step {i}: " + ("x" * 120))
        before = len(m.messages)
        m.compress()
        self.assertLess(len(m.messages), before)
        self.assertGreaterEqual(m.stats.char_based_compressions, 1)
        self.assertEqual(m.stats.char_based_compressions, m.stats.compressions)
        self.assertTrue(_assert_no_orphan_tools(m.build_messages()))

    def test_observation_truncation_counted(self):
        m = HierarchicalMemory(max_observation_chars=10)
        m.reset("system", "task")
        m.add_observation("a" * 50)
        m.add_tool_result("call_1", "read_file", "b" * 50)
        self.assertEqual(m.stats.observation_truncations, 2)
        self.assertIn("observation_truncations", m.stats_dict())
        self.assertEqual(m.stats_dict()["stage"], "explore")

    def test_compress_with_small_message_limit_preserves_task(self):
        m = HierarchicalMemory(max_history_messages=1, max_context_chars=0)
        m.reset("system", "original task")
        m.add_observation("obs 1")
        m.add_observation("obs 2")
        m.compress()
        msgs = m.build_messages()
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["content"], "original task")
        self.assertTrue(_assert_no_orphan_tools(msgs))


if __name__ == "__main__":
    unittest.main()
