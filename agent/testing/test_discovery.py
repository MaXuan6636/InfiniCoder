"""测试发现：根据仓库内的工程配置文件推断项目类型与常用测试命令（成员 B，MVP）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ProjectInfo:
    languages: list[str] = field(default_factory=list)
    suggested_test_commands: list[str] = field(default_factory=list)


_MARKERS: list[tuple[str, tuple[str, ...], str]] = [
    ("python", ("pyproject.toml", "setup.py", "setup.cfg", "requirements.txt", "pytest.ini", "tox.ini"), "python -m pytest"),
    ("javascript", ("package.json",), "npm test"),
    ("java", ("pom.xml",), "mvn test"),
    ("java", ("build.gradle", "build.gradle.kts"), "gradle test"),
    ("go", ("go.mod",), "go test ./..."),
    ("rust", ("Cargo.toml",), "cargo test"),
    ("cpp", ("CMakeLists.txt",), "ctest --test-dir build --output-on-failure"),
]


def discover_project(repo_path: Path) -> ProjectInfo:
    info = ProjectInfo()
    root = repo_path.resolve()
    for language, markers, command in _MARKERS:
        if any((root / marker).exists()):
            if language not in info.languages:
                info.languages.append(language)
            if command not in info.suggested_test_commands:
                info.suggested_test_commands.append(command)
    # Python：优先使用 pytest，若仓库有 tests 目录则补充 unittest 命令
    if "python" in info.languages and (root / "tests").is_dir():
        fallback = "python -m unittest discover -s tests"
        if fallback not in info.suggested_test_commands:
            info.suggested_test_commands.append(fallback)
    return info
