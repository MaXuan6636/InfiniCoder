#!/usr/bin/env bash
# Minimal WSL toolchain verification: Chinese + English + math + table + code.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/infinicoder-latex-smoke.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

for bin in pandoc xelatex pdfinfo pdftotext pdftoppm fc-list; do
  if ! command -v "${bin}" >/dev/null 2>&1; then
    echo "缺少命令: ${bin}；请按 README 的“报告 PDF 构建（WSL）”安装依赖。" >&2
    exit 1
  fi
done

cat > "${TMP_DIR}/test.md" <<'EOF'
---
title: "最小链路测试 Minimal Pipeline Test"
date: "2026-12-25"
---

# 一、中文与英文

这是中文段落，验证 Noto CJK 字体与 XeLaTeX 的中文排版链路。English text with **bold**, *italic*, and `inline code`.

# 二、数学公式

行内公式：$E = mc^2$，以及 $\alpha + \beta = \gamma$。

$$
\int_{0}^{1} x^2 \, \mathrm{d}x = \frac{1}{3}
$$

# 三、表格

| 指标 | 数值 | 说明 |
|:---|---:|:---|
| 中文列 | 42 | 验证表格与右对齐 |
| English | 100% | Markdown pipe table |

```python
def hello(name: str) -> str:
    return f"你好, {name}"
```
EOF

pandoc "${TMP_DIR}/test.md" -o "${TMP_DIR}/test.pdf" --pdf-engine=xelatex \
  -V CJKmainfont="Noto Serif CJK SC" \
  -V CJKsansfont="Noto Sans CJK SC" \
  -V CJKmonofont="Noto Sans Mono CJK SC" \
  -V mainfont="Noto Serif CJK SC" \
  -V sansfont="Noto Sans CJK SC" \
  -V monofont="Noto Sans Mono CJK SC"

pdfinfo "${TMP_DIR}/test.pdf" | grep -q '^Pages: *1'
TEXT="$(pdftotext "${TMP_DIR}/test.pdf" -)"
for needle in "最小链路测试" "Minimal Pipeline Test" "中文列" "English"; do
  if ! grep -q "${needle}" <<<"${TEXT}"; then
    echo "最小测试 PDF 缺少预期文本: ${needle}" >&2
    exit 1
  fi
done
pdftoppm -png -r 110 -f 1 -l 1 "${TMP_DIR}/test.pdf" "${TMP_DIR}/page" >/dev/null
if [[ ! -s "${TMP_DIR}/page-1.png" ]]; then
  echo "PDF 渲染为 PNG 失败。" >&2
  exit 1
fi
echo "最小链路测试通过：中文、英文、数学公式、表格与代码块均正常生成 PDF 并可渲染。"
echo "测试文件: ${TMP_DIR}（脚本退出后自动清理）"
