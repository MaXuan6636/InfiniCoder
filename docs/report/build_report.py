#!/usr/bin/env python3
"""Build the InfiniCoder midterm report PDF from Markdown.

Pipeline (WSL / Ubuntu 24.04):
  1. preprocess Markdown: cover metadata, generated TOC, table captions,
     chapter page breaks, keyword box, Mermaid -> Graphviz PDF figure;
  2. pandoc -> standalone LaTeX (Pandoc default template + local preamble);
  3. xelatex -> PDF (multiple passes for TOC/page references);
  4. report glyph/overfull warnings and copy the PDF to the output path.

Usage:
    python3 docs/report/build_report.py
    python3 docs/report/build_report.py --check
    python3 docs/report/build_report.py --source docs/中期报告.md --output docs/中期报告.pdf
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parent
REPO_ROOT = REPORT_DIR.parents[1]
DEFAULT_SOURCE = REPO_ROOT / "docs" / "中期报告.md"
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "中期报告.pdf"
DEFAULT_BUILD = REPORT_DIR / ".build"

APT_COMMAND = (
    "sudo apt-get update && sudo apt-get install -y --no-install-recommends "
    "pandoc texlive-xetex texlive-lang-chinese texlive-latex-recommended "
    "texlive-latex-extra texlive-fonts-recommended lmodern poppler-utils "
    "graphviz fonts-noto-cjk"
)

REQUIRED_FONTS = (
    "Noto Serif CJK SC",
    "Noto Sans CJK SC",
    "Noto Sans Mono CJK SC",
)
REQUIRED_STYLES = (
    "xeCJK.sty",
    "fontspec.sty",
    "longtable.sty",
    "booktabs.sty",
    "titlesec.sty",
    "titletoc.sty",
    "caption.sty",
    "fancyhdr.sty",
    "enumitem.sty",
    "tcolorbox.sty",
    "lmodern.sty",
)


class BuildError(RuntimeError):
    pass


def latex_escape(text: str) -> str:
    mapping = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(mapping.get(ch, ch) for ch in text)


def check_environment() -> None:
    missing_bins = [
        name
        for name in ("pandoc", "xelatex", "dot", "fc-list", "kpsewhich", "pdftoppm", "pdfinfo")
        if shutil.which(name) is None
    ]
    if missing_bins:
        raise BuildError(
            "缺少可执行文件: "
            + ", ".join(missing_bins)
            + "\n请先在 WSL 终端执行:\n  "
            + APT_COMMAND
        )

    fonts = subprocess.run(
        ["fc-list", ":lang=zh", "family"], text=True, capture_output=True, check=False
    ).stdout
    missing_fonts = [f for f in REQUIRED_FONTS if f not in fonts]
    if missing_fonts:
        raise BuildError(
            "缺少中文字体: "
            + ", ".join(missing_fonts)
            + "\n请安装 fonts-noto-cjk（会提供思源宋体/黑体 Noto CJK 系列）:\n  "
            + APT_COMMAND
        )

    missing_styles = []
    for style in REQUIRED_STYLES:
        found = subprocess.run(
            ["kpsewhich", style], text=True, capture_output=True, check=False
        ).stdout.strip()
        if not found:
            missing_styles.append(style)
    if missing_styles:
        raise BuildError(
            "缺少 LaTeX 宏包文件: "
            + ", ".join(missing_styles)
            + "\n请安装 texlive-xetex / texlive-lang-chinese / texlive-latex-recommended / "
            "texlive-latex-extra / lmodern:\n  "
            + APT_COMMAND
        )


def parse_cover(lines: list[str]) -> dict[str, str]:
    meta = {
        "title": "",
        "subtitle": "",
        "date": "",
        "version": "",
        "team": "",
        "members": "",
        "github": "",
        "unit": "",
    }
    for line in lines:
        s = line.strip()
        if not s:
            continue
        m = re.match(r"^#\s+(.+)$", s)
        if m and not meta["title"]:
            meta["title"] = m.group(1).strip()
            continue
        m = re.match(r"^\*\*(.+?)\*\*$", s)
        if m:
            value = m.group(1).strip()
            if not meta["subtitle"] and not re.match(r"^(版本|作者|队伍|团队|成员|单位|GitHub)", value):
                meta["subtitle"] = value
            continue
        m = re.match(r"^(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日)$", s)
        if m:
            meta["date"] = m.group(1).strip()
            continue
        if any(key in s for key in ("**版本**", "**作者", "**队伍", "**团队", "**成员", "**单位", "**GitHub")):
            for key, value in re.findall(r"\*\*([^*]+)\*\*[：:]\s*([^\u3000]+)", s):
                key = key.strip()
                value = value.strip()
                if "版本" in key:
                    meta["version"] = value
                elif "作者" in key or "队伍" in key or "团队" in key:
                    meta["team"] = value
                elif "成员" in key:
                    meta["members"] = value
                elif "github" in key.lower():
                    meta["github"] = value
                elif "单位" in key:
                    meta["unit"] = value
    if not meta["title"]:
        raise BuildError("未在 Markdown 开头找到一级标题（# 报告标题）")
    return meta


def write_meta_tex(meta: dict[str, str], path: Path) -> None:
    date_match = re.search(r"(\d{4})\s*年\s*(\d{1,2})\s*月", meta["date"])
    team = meta.get("team") or "AlphaVgent"
    if date_match:
        year, month = date_match.group(1), int(date_match.group(2))
        footer = f"{team} · {year} 年 {month} 月"
    else:
        footer = team

    title_first = meta["title"]
    title_second = ""
    if title_first.endswith("中期报告") and len(title_first) > len("中期报告"):
        title_second = "中期报告"
        title_first = title_first[: -len("中期报告")].rstrip()

    values = {
        "CoverTitle": meta["title"],
        "CoverTitleLineOne": title_first,
        "CoverTitleLineTwo": title_second,
        "CoverSubtitle": meta["subtitle"],
        "CoverDate": meta["date"],
        "CoverVersion": meta["version"],
        "CoverTeam": meta["team"],
        "CoverMembers": meta.get("members", ""),
        "CoverGithub": meta.get("github", ""),
        "CoverUnit": meta["unit"],
        "CoverTag": "InfiniCoder 中期报告",
        "CoverFooter": footer,
        "ReportShortTitle": "InfiniCoder 中期报告",
    }
    lines = ["% Generated by docs/report/build_report.py; do not edit."]
    for name, value in values.items():
        lines.append(f"\\newcommand{{\\{name}}}{{{latex_escape(value)}}}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Mermaid flowchart -> Graphviz DOT -> vector PDF
# ---------------------------------------------------------------------------
MERMAID_OPS = {"<-->": "both", "-->": "forward", "---": "none"}
NODE_REF_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\[([^\]]*)\])?$")


def parse_mermaid(source: str) -> tuple[dict[str, str], list[tuple[str, str, str]]]:
    nodes: dict[str, str] = {}
    edges: list[tuple[str, str, str]] = []
    for raw in source.splitlines():
        line = raw.strip()
        if not line or line.startswith("%%"):
            continue
        if re.match(r"^(flowchart|graph)\b", line):
            continue
        if line.startswith(("subgraph", "end", "classDef", "class ", "style ", "linkStyle", "click ")):
            continue

        parts = re.split(r"(<-->|-->|---)", line)
        refs: list[str] = []
        ops: list[str] = []
        for idx, part in enumerate(parts):
            part = part.strip()
            if idx % 2 == 0:
                if not part:
                    continue
                m = NODE_REF_RE.match(part)
                if not m:
                    raise BuildError(f"无法解析 Mermaid 节点: {part!r}")
                nid, label = m.group(1), m.group(2)
                if label is not None:
                    clean = (
                        label.replace("<br/>", "\n")
                        .replace("<br />", "\n")
                        .replace("<br>", "\n")
                        .strip()
                    )
                    nodes[nid] = clean
                elif nid not in nodes:
                    nodes[nid] = nid
                refs.append(nid)
            else:
                ops.append(part)
        if not ops:
            continue
        if len(refs) != len(ops) + 1:
            raise BuildError(f"无法解析 Mermaid 连线: {line!r}")
        for op, src, dst in zip(ops, refs, refs[1:]):
            if op not in MERMAID_OPS:
                raise BuildError(f"不支持的 Mermaid 连线操作符: {op!r}")
            edges.append((src, dst, op))
    if not nodes:
        raise BuildError("Mermaid 代码块为空或没有可解析的节点")
    for src, dst, _ in edges:
        nodes.setdefault(src, src)
        nodes.setdefault(dst, dst)
    return nodes, edges


def dot_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def dot_label(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
    )
    return f'"{escaped}"'


def dot_attr(key: str, value: object) -> str:
    if key in {"penwidth", "fontsize", "width", "height", "nodesep", "ranksep", "pad"}:
        return f"{key}={value}"
    return f"{key}={dot_quote(str(value))}"


def render_mermaid_block(
    source: str, layout: dict, dot_path: Path, pdf_path: Path
) -> None:
    nodes, edges = parse_mermaid(source)
    flowchart_layout = layout.get("flowchart", {}) if layout else {}
    rows = flowchart_layout.get("rows", [])
    layout_applies = bool(rows) and all(
        node in nodes for row in rows for node in row
    )
    if rows and not layout_applies:
        print("警告: mermaid_layout.json 中的节点与 Mermaid 图不完全匹配，回退为自动布局。")

    lines = [
        "digraph architecture {",
        "  graph [rankdir=TB, newrank=true, fontname=\"Noto Sans CJK SC\", "
        "nodesep=0.28, ranksep=0.34, pad=0.10, bgcolor=\"transparent\"];",
        "  node [shape=box, style=\"rounded,filled\", fillcolor=\"#F3F6FA\", "
        "color=\"#5B7FA6\", penwidth=1.0, fontname=\"Noto Sans CJK SC\", "
        "fontsize=10, margin=\"0.08,0.05\"];",
        "  edge [color=\"#5B7FA6\", arrowsize=0.6, penwidth=0.9];",
    ]

    node_styles: dict[str, dict[str, object]] = {}
    for style in flowchart_layout.get("styles", []):
        attrs = style.get("attrs", {})
        for node in style.get("nodes", []):
            node_styles[node] = attrs
    label_overrides = flowchart_layout.get("labels", {})

    # Keep the Mermaid declaration order: Graphviz newrank layout can change
    # when node definitions are reordered.
    for nid in nodes:
        label = label_overrides.get(nid, nodes[nid])
        attrs = [f"label={dot_label(label)}"]
        for key, value in node_styles.get(nid, {}).items():
            attrs.append(dot_attr(key, value))
        lines.append(f"  {nid} [{', '.join(attrs)}];")

    if layout_applies:
        for row in rows:
            present = [n for n in row if n in nodes]
            if len(present) > 1:
                lines.append("  { rank=same; " + "; ".join(present) + "; }")
                for left, right in zip(present, present[1:]):
                    lines.append(f"  {left} -> {right} [style=invis];")
        for left, right in flowchart_layout.get("rank_links", []):
            if left in nodes and right in nodes:
                lines.append(f"  {left} -> {right} [style=invis];")

    for src, dst, op in edges:
        direction = MERMAID_OPS[op]
        if direction == "forward":
            lines.append(f"  {src} -> {dst};")
        else:
            lines.append(f"  {src} -> {dst} [dir={direction}];")

    lines.append("}")
    dot_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = subprocess.run(
        ["dot", "-Tpdf", str(dot_path), "-o", str(pdf_path)],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise BuildError(
            f"Graphviz 渲染失败: {dot_path}\n{result.stderr.strip()}"
        )


def replace_mermaid_blocks(lines: list[str], build_dir: Path, layout: dict) -> list[str]:
    figure_dir = build_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    output: list[str] = []
    i = 0
    figure_index = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if re.match(r"^```mermaid\b", stripped):
            start = i
            i += 1
            block: list[str] = []
            while i < len(lines) and lines[i].strip() != "```":
                block.append(lines[i])
                i += 1
            if i >= len(lines):
                raise BuildError("Mermaid 代码块缺少结束围栏 ```")
            i += 1  # skip closing fence
            figure_index += 1

            preceding = "\n".join(lines[:start])
            matches = re.findall(r"图\s*([0-9]+-[0-9]+)\s*给出([^。\n]+)", preceding)
            if matches:
                number, description = matches[-1]
                caption = f"图 {number}　{description.strip()}"
            else:
                caption = f"图 {figure_index}　架构示意图"

            name = f"architecture-{figure_index}"
            dot_path = figure_dir / f"{name}.dot"
            pdf_path = figure_dir / f"{name}.pdf"
            render_mermaid_block("\n".join(block), layout, dot_path, pdf_path)
            output.append(f"![{caption}](figures/{name}.pdf){{width=100%}}")
            output.append("")
            continue
        if re.match(r"^```\s*$", stripped) and i >= 1 and lines[i - 1].strip() == "```mermaid":
            # Handled by the branch above; kept for clarity.
            output.append(lines[i])
            i += 1
            continue
        output.append(lines[i])
        i += 1
    return output


def raw_block(*commands: str) -> list[str]:
    return ["```{=latex}", *commands, "```", ""]


def estimate_table_height_pt(
    header: list[str], sep_cells: list[str], body: list[list[str]]
) -> float:
    """Rough height estimate for a Pandoc longtable (used for \\Needspace)."""
    ncols = len(header)
    if ncols == 0:
        return 80.0
    dash_counts = []
    for cell in sep_cells:
        m = re.search(r"-+", cell)
        dash_counts.append(len(m.group(0)) if m else 12)
    total_dashes = sum(dash_counts) or 1
    content_width = 453.5 - 8 * (ncols - 1)
    col_widths = [dash_counts[c] / total_dashes * content_width for c in range(ncols)]
    if ncols >= 8:
        font_size, line_factor = 8.0, 1.0
    elif ncols >= 4:
        font_size, line_factor = 9.0, 1.02
    else:
        font_size, line_factor = 10.0, 1.05
    line_height = font_size * 1.2 * 1.22 * line_factor

    def lines_for(cell: str, col: int) -> int:
        capacity = max(1.0, col_widths[col] / (0.5 * font_size))
        return max(1, int(-(-display_width(cell) // capacity)))

    header_lines = max(lines_for(cell, c) for c, cell in enumerate(header))
    row_lines = 0
    for row in body:
        row_lines += max(lines_for(cell, c) for c, cell in enumerate(row))
    # caption + rules + padding
    return 30.0 + (header_lines + row_lines + 1) * line_height


def add_table_keepings(lines: list[str]) -> list[str]:
    """Insert \\Needspace before headings that are immediately followed by a table."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if re.match(r"^#{2,3}\s+", line):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j + 2 < len(lines) and lines[j].strip().startswith("Table:"):
                header = split_table_row(lines[j + 2])
                sep = split_table_row(lines[j + 3]) if j + 3 < len(lines) else []
                body: list[list[str]] = []
                k = j + 4
                while k < len(lines) and lines[k].strip().startswith("|"):
                    body.append(split_table_row(lines[k]))
                    k += 1
                if sep and len(header) == len(sep) and body:
                    height = estimate_table_height_pt(header, sep, body)
                    nlines = int(height / 13.6) + 2
                    out += raw_block(f"\\Needspace{{{nlines}\\baselineskip}}")
        out.append(line)
        i += 1
    return out


SEPARATOR_RE = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$"
)


def split_table_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [cell.strip() for cell in s.split("|")]


def display_width(text: str) -> int:
    text = text.replace("`", "")
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    width = 0
    for ch in text:
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def adjust_table_widths(lines: list[str]) -> list[str]:
    """Rewrite pipe-table separator dashes from cell content widths.

    Pandoc derives relative longtable column widths from the dash counts when a
    pipe table is in width mode, so this prevents short columns (序号/状态) from
    wasting space while wide text/code columns are squeezed.
    """
    out: list[str] = []
    i = 0
    while i < len(lines):
        if (
            i + 1 < len(lines)
            and lines[i].strip().startswith("|")
            and SEPARATOR_RE.match(lines[i + 1].strip())
        ):
            header = split_table_row(lines[i])
            sep_cells = split_table_row(lines[i + 1])
            ncols = len(header)
            if len(sep_cells) == ncols:
                rows = [header]
                body: list[str] = []
                j = i + 2
                while j < len(lines) and lines[j].strip().startswith("|"):
                    cells = split_table_row(lines[j])
                    if len(cells) != ncols:
                        break
                    body.append(lines[j])
                    rows.append(cells)
                    j += 1
                if body:
                    widths = [
                        max(display_width(row[c]) for row in rows)
                        for c in range(ncols)
                    ]
                    weights = [min(max(w, 12), 40) for w in widths]
                    total = sum(weights)
                    dashes: list[str] = []
                    for idx, weight in enumerate(weights):
                        count = max(4, int(round(weight / total * 72)))
                        m = re.match(r"^(:?)-+(:?)$", sep_cells[idx])
                        left, right = (m.group(1), m.group(2)) if m else ("", "")
                        dashes.append(left + "-" * count + right)
                    out.append(lines[i])
                    out.append("| " + " | ".join(dashes) + " |")
                    out.extend(body)
                    i = j
                    continue
        out.append(lines[i])
        i += 1
    return out


def preprocess(
    source_text: str, build_dir: Path, layout: dict
) -> tuple[str, dict[str, str]]:
    lines = source_text.splitlines()
    first_h2 = next(
        (i for i, line in enumerate(lines) if re.match(r"^##\s+", line)), None
    )
    if first_h2 is None:
        raise BuildError("Markdown 中未找到二级标题（## 摘要 等）")
    meta = parse_cover(lines[:first_h2])

    toc_start = next(
        (
            i
            for i in range(first_h2, len(lines))
            if re.match(r"^##\s+目录\s*$", lines[i].strip())
        ),
        None,
    )
    if toc_start is None:
        raise BuildError("Markdown 中未找到 '## 目录' 章节")
    toc_end = next(
        (i for i in range(toc_start + 1, len(lines)) if re.match(r"^##\s+", lines[i])),
        None,
    )
    if toc_end is None:
        raise BuildError("'## 目录' 之后未找到正文标题")

    front = lines[first_h2:toc_start]
    body = lines[toc_end:]

    combined: list[str] = []
    combined += raw_block(r"\makecover", r"\pagenumbering{roman}")
    combined += front
    combined += raw_block(
        r"\clearpage",
        r"\tableofcontents",
        r"\clearpage",
        r"\pagenumbering{arabic}",
    )
    combined += body

    # Keywords -> tinted box right after the abstract.
    keyword_re = re.compile(r"^(?:\*\*)?关键词(?:\*\*)?[：:]\s*(.+)$")
    # Table captions: **表 1-1　标题** -> Pandoc table caption.
    caption_re = re.compile(r"^\*\*(表\s*[0-9A-Z]+-\d+[^*]*)\*\*\s*$")
    transformed: list[str] = []
    for line in combined:
        stripped = line.strip()
        if keyword_re.match(stripped):
            content = keyword_re.match(stripped).group(1).strip()
            transformed += raw_block(
                r"\begin{keywordbox}",
                r"\textbf{关键词：}" + latex_escape(content),
                r"\end{keywordbox}",
            )
            continue
        m = caption_re.match(stripped)
        if m:
            transformed.append(f"Table: {m.group(1).strip()}")
            continue
        transformed.append(line)

    # Start each major chapter on a new page (except 摘要 and 0 引言).
    with_breaks: list[str] = []
    for line in transformed:
        if re.match(r"^##\s+", line):
            heading = line[2:].strip()
            if not heading.startswith("摘要") and not re.match(r"^0\s+", heading):
                with_breaks += raw_block(r"\clearpage")
        with_breaks.append(line)

    with_widths = adjust_table_widths(with_breaks)
    with_keepings = add_table_keepings(with_widths)
    with_figures = replace_mermaid_blocks(with_keepings, build_dir, layout)
    processed = "\n".join(with_figures).rstrip() + "\n"
    return processed, meta


def run_command(
    cmd: list[str], cwd: Path, *, quiet: bool = False
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd, cwd=str(cwd), text=True, capture_output=True, check=False
    )
    if result.returncode != 0 and not quiet:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
    return result


def build(source: Path, output: Path, build_dir: Path, *, strict: bool) -> None:
    check_environment()

    if not source.is_file():
        raise BuildError(f"找不到源文件: {source}")
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)

    layout_path = REPORT_DIR / "mermaid_layout.json"
    layout = (
        json.loads(layout_path.read_text(encoding="utf-8"))
        if layout_path.is_file()
        else {}
    )

    source_text = source.read_text(encoding="utf-8")
    processed, meta = preprocess(source_text, build_dir, layout)
    (build_dir / "processed.md").write_text(processed, encoding="utf-8")
    write_meta_tex(meta, build_dir / "meta.tex")

    author_meta = meta["team"]
    if meta.get("members"):
        author_meta = f"{meta['team']}（{meta['members']}）"
    pandoc_cmd = [
        "pandoc",
        "processed.md",
        "--standalone",
        "--to=latex",
        "--output=report.tex",
        "--shift-heading-level-by=-1",
        "--lua-filter",
        str(REPORT_DIR / "table_filter.lua"),
        "--include-in-header",
        str(build_dir / "meta.tex"),
        "--include-in-header",
        str(REPORT_DIR / "preamble.tex"),
        "-V",
        "documentclass=article",
        "-V",
        "fontsize=11pt",
        "-V",
        "papersize=a4",
        "-V",
        "indent=true",
        "-V",
        "linestretch=1.38",
        "-V",
        "geometry=margin=2.5cm",
        "-V",
        "microtypeoptions=disable",
        "-V",
        "mainfont=Noto Serif CJK SC",
        "-V",
        "sansfont=Noto Sans CJK SC",
        "-V",
        "monofont=Noto Sans Mono CJK SC",
        "-V",
        "CJKmainfont=Noto Serif CJK SC",
        "-V",
        "CJKsansfont=Noto Sans CJK SC",
        "-V",
        "CJKmonofont=Noto Sans Mono CJK SC",
        "-V",
        "colorlinks=true",
        "-V",
        "linkcolor=accent",
        "-V",
        "urlcolor=accent",
        "-V",
        "citecolor=accent",
        "-V",
        f"title-meta={meta['title']}",
        "-V",
        f"author-meta={author_meta}",
    ]
    result = run_command(pandoc_cmd, build_dir)
    if result.returncode != 0:
        raise BuildError("Pandoc 转换失败，请检查上述日志。")

    xelatex_cmd = [
        "xelatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-file-line-error",
        "report.tex",
    ]
    for pass_index in range(1, 4):
        result = run_command(xelatex_cmd, build_dir, quiet=True)
        if result.returncode != 0:
            log_path = build_dir / "report.log"
            log_tail = ""
            if log_path.is_file():
                log_tail = "\n".join(log_path.read_text(errors="ignore").splitlines()[-60:])
            raise BuildError(
                f"XeLaTeX 第 {pass_index} 遍编译失败。\n"
                + log_tail
                + ("\n--- stdout tail ---\n" + result.stdout[-3000:] if result.stdout else "")
            )
        log_text = (build_dir / "report.log").read_text(errors="ignore")
        needs_rerun = any(
            marker in log_text
            for marker in (
                "Rerun to get cross-references right",
                "Rerun to get outlines right",
                "Label(s) may have changed",
            )
        )
        if pass_index >= 2 and not needs_rerun:
            break

    log_text = (build_dir / "report.log").read_text(errors="ignore")
    missing = sorted(
        {
            line.strip()
            for line in log_text.splitlines()
            if "Missing character" in line
        }
    )
    overfull = [
        line.strip()
        for line in log_text.splitlines()
        if line.startswith("Overfull \\hbox") or line.startswith("Overfull \\vbox")
    ]
    if missing:
        print(f"警告: 发现 {len(missing)} 条缺字警告:")
        for item in missing[:20]:
            print("  " + item)
        if strict:
            raise BuildError("严格模式：存在缺字警告，已中止。")
    if overfull:
        print(f"提示: 发现 {len(overfull)} 条 Overfull box（建议逐页检查）:")
        for item in overfull[:20]:
            print("  " + item)
        if len(overfull) > 20:
            print(f"  ... 其余 {len(overfull) - 20} 条见 {build_dir / 'report.log'}")

    pdf_path = build_dir / "report.pdf"
    if not pdf_path.is_file():
        raise BuildError("未生成 report.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pdf_path, output)

    info = subprocess.run(
        ["pdfinfo", str(output)], text=True, capture_output=True, check=False
    ).stdout
    pages = next(
        (line.split(":", 1)[1].strip() for line in info.splitlines() if line.startswith("Pages:")),
        "?",
    )
    size_kb = output.stat().st_size / 1024
    print(f"构建完成: {output}")
    print(f"页数: {pages}，大小: {size_kb:.1f} KiB，中间文件: {build_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Markdown 源文件")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="PDF 输出路径")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD, help="中间文件目录")
    parser.add_argument("--check", action="store_true", help="仅检查构建环境后退出")
    parser.add_argument("--strict", action="store_true", help="出现缺字警告时失败")
    args = parser.parse_args(argv)

    try:
        check_environment()
        if args.check:
            print("环境检查通过：Pandoc、XeLaTeX、Graphviz、Noto CJK 字体与 LaTeX 宏包均可用。")
            return 0
        build(args.source.resolve(), args.output.resolve(), args.build_dir.resolve(), strict=args.strict)
    except BuildError as exc:
        print(f"构建失败: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
