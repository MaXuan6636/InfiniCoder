import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from agent.tools import ToolContext, build_default_executor


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True, text=True)


class ToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="infinicoder_test_"))
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        (self.repo / "src").mkdir()
        (self.repo / "src" / "calc.py").write_text(
            "def add(a, b):\n    return a + b\n\n\nclass Calc:\n    def mul(self, a, b):\n        return a * b\n",
            encoding="utf-8",
        )
        (self.repo / "README.md").write_text("# demo\nhello world\n", encoding="utf-8")
        if shutil.which("git"):
            _git(self.repo, "init")
            _git(self.repo, "config", "user.email", "test@example.com")
            _git(self.repo, "config", "user.name", "test")
            _git(self.repo, "add", ".")
            _git(self.repo, "commit", "-m", "init")
        self.ctx = ToolContext(repo_path=self.repo, output_dir=self.tmp / "out", config={"command_timeout_seconds": 20})
        self.executor = build_default_executor(self.ctx)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_list_files(self):
        result = self.executor.execute("list_files", {})
        self.assertTrue(result.ok)
        self.assertIn("src/calc.py", result.output)
        self.assertIn("README.md", result.output)

    def test_read_file_range(self):
        result = self.executor.execute("read_file", {"path": "src/calc.py", "start_line": 1, "end_line": 2})
        self.assertTrue(result.ok)
        self.assertIn("1\tdef add(a, b):", result.output)
        self.assertNotIn("class Calc", result.output)

    def test_search_and_symbol(self):
        result = self.executor.execute("search_code", {"pattern": "def mul"})
        self.assertTrue(result.ok)
        self.assertIn("src/calc.py:6", result.output)
        symbol = self.executor.execute("get_symbol", {"path": "src/calc.py", "name": "Calc.mul"})
        self.assertTrue(symbol.ok)
        self.assertIn("return a * b", symbol.output)

    def test_apply_patch_and_write_delete(self):
        result = self.executor.execute("apply_patch", {"path": "src/calc.py", "old": "return a + b", "new": "return a + b + 0"})
        self.assertTrue(result.ok)
        self.assertIn("a + b + 0", (self.repo / "src" / "calc.py").read_text(encoding="utf-8"))
        bad = self.executor.execute("apply_patch", {"path": "src/calc.py", "old": "missing text", "new": "x"})
        self.assertFalse(bad.ok)
        created = self.executor.execute("write_file", {"path": "src/new.py", "content": "x = 1\n"})
        self.assertTrue(created.ok)
        self.assertTrue((self.repo / "src" / "new.py").exists())
        deleted = self.executor.execute("delete_file", {"path": "src/new.py"})
        self.assertTrue(deleted.ok)
        self.assertFalse((self.repo / "src" / "new.py").exists())

    def test_path_escape_rejected(self):
        result = self.executor.execute("read_file", {"path": "../outside.txt"})
        self.assertFalse(result.ok)
        self.assertIn("escapes", result.error)

    def test_unknown_tool_and_missing_args(self):
        self.assertFalse(self.executor.execute("nope", {}).ok)
        self.assertFalse(self.executor.execute("read_file", {}).ok)

    def test_run_command(self):
        ok = self.executor.execute("run_command", {"command": 'python -c "print(42)"'})
        self.assertTrue(ok.ok)
        self.assertIn("42", ok.output)
        failed = self.executor.execute("run_command", {"command": 'python -c "import sys; sys.exit(3)"'})
        self.assertFalse(failed.ok)
        self.assertEqual(failed.metadata["returncode"], 3)

    def test_collect_patch_filters_cache_noise(self):
        if not shutil.which("git"):
            self.skipTest("git not available")
        from agent.tools.git import collect_patch
        cache = self.repo / "__pycache__"
        cache.mkdir(exist_ok=True)
        (cache / "calc.cpython-313.pyc").write_bytes(b"\x00\x01")
        (self.repo / "src" / "new_mod.py").write_text("x = 1\n", encoding="utf-8")
        patch = collect_patch(self.repo)
        self.assertIn("src/new_mod.py", patch)
        self.assertNotIn("__pycache__", patch)
        self.assertNotIn(".pyc", patch)

    def test_checkpoint_and_rollback(self):
        if not shutil.which("git"):
            self.skipTest("git not available")
        self.assertTrue(self.executor.execute("apply_patch", {"path": "src/calc.py", "old": "a + b", "new": "a - b"}).ok)
        self.assertTrue(self.executor.execute("checkpoint", {"label": "fixed_add"}).ok)
        self.assertTrue(self.executor.execute("write_file", {"path": "src/extra.py", "content": "y = 2\n"}).ok)
        self.assertTrue(self.executor.execute("apply_patch", {"path": "src/calc.py", "old": "a - b", "new": "a * b"}).ok)
        rolled = self.executor.execute("rollback", {})
        self.assertTrue(rolled.ok, rolled.error)
        content = (self.repo / "src" / "calc.py").read_text(encoding="utf-8")
        self.assertIn("return a - b", content)
        self.assertFalse((self.repo / "src" / "extra.py").exists())


if __name__ == "__main__":
    unittest.main()
