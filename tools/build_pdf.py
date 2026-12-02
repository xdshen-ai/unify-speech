#!/usr/bin/env python3
"""Build a print-ready PDF from the technical report Markdown.

No pandoc / LaTeX available on the target machine, so this script does three
things:

1. Markdown -> styled HTML (headings, tables, lists, quotes, inline marks).
2. HTML -> PDF via headless Chrome.
3. Page-number overlay via a second Chrome pass + pypdf merge.

Requires: Google Chrome (or set CHROME_BIN), pypdf, pypdfium2.
Linux users typically set CHROME_BIN=/usr/bin/google-chrome.

Usage:
    python3 tools/build_pdf.py docs/technical-report.md docs/VoxCPM-Unify-3B-技术报告.pdf
"""

from __future__ import annotations

import base64
import html
import os
import re
import subprocess
import sys
import tempfile

CHROME = os.environ.get(
    "CHROME_BIN",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)

# --------------------------------------------------------------------------- #
# Markdown -> HTML
# --------------------------------------------------------------------------- #

INLINE_CODE = re.compile(r"`([^`]+)`")
BOLD = re.compile(r"\*\*(.+?)\*\*")
ITALIC = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
NUMUNIT = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?\s*(?:%|pp))(?!\w)")
IMAGE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")

IMG_BASE = "."

_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
         ".svg": "image/svg+xml", ".gif": "image/gif"}


def embed_image(src: str) -> str:
    """Return a data URI for a repo-relative image.

    SVG is preferred on GitHub (crisp, small); for print we swap in the
    same-named PNG when one exists, because Chrome rasterises SVG <img>
    at screen resolution.
    """
    path = os.path.normpath(os.path.join(IMG_BASE, src))
    # SVG is embedded as-is: Chrome keeps it sharp at print resolution, and the
    # data URI avoids needing a second rendered copy in the repo.
    ext = os.path.splitext(path)[1].lower()
    with open(path, "rb") as fh:
        payload = base64.b64encode(fh.read()).decode("ascii")
    return f"data:{_MIME.get(ext, 'application/octet-stream')};base64,{payload}"


def inline(text: str) -> str:
    """Render inline markdown. Code spans are protected from later passes."""
    codes: list[str] = []

    def stash(m: re.Match[str]) -> str:
        codes.append(m.group(1))
        return f"\x00{len(codes) - 1}\x00"

    text = INLINE_CODE.sub(stash, text)
    text = html.escape(text, quote=False)
    text = BOLD.sub(r"<strong>\1</strong>", text)
    text = ITALIC.sub(r"<em>\1</em>", text)
    text = LINK.sub(r'<a href="\2">\1</a>', text)
    text = text.replace("\\|", "|")
    text = NUMUNIT.sub(r'<span class="nw">\1</span>', text)
    for i, code in enumerate(codes):
        text = text.replace(f"\x00{i}\x00", f"<code>{html.escape(code, quote=False)}</code>")
    return text


def is_table_row(line: str) -> bool:
    return line.strip().startswith("|") and line.strip().endswith("|")


def split_row(line: str) -> list[str]:
    # "\\|" is an escaped pipe inside a GFM cell; protect it while splitting
    body = line.strip().strip("|").replace("\\|", "\x00")
    return [c.strip().replace("\x00", "|") for c in body.split("|")]


def align_of(sep: str) -> str | None:
    s = sep.strip().strip(":")
    left, right = sep.strip().startswith(":"), sep.strip().endswith(":")
    if left and right:
        return "center"
    if right:
        return "right"
    if left:
        return "left"
    return None


def render_table(rows: list[str]) -> str:
    header = split_row(rows[0])
    sep = split_row(rows[1])
    aligns = [align_of(s) for s in sep]
    out = ['<table class="grid">', "<thead><tr>"]
    for i, cell in enumerate(header):
        a = f' class="{aligns[i]}"' if i < len(aligns) and aligns[i] else ""
        out.append(f"<th{a}>{inline(cell)}</th>")
    out.append("</tr></thead><tbody>")
    for row in rows[2:]:
        cells = split_row(row)
        out.append("<tr>")
        for i, cell in enumerate(cells):
            a = f' class="{aligns[i]}"' if i < len(aligns) and aligns[i] else ""
            out.append(f"<td{a}>{inline(cell)}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def convert(md: str) -> tuple[str, list[tuple[int, str, str]]]:
    lines = md.split("\n")
    out: list[str] = []
    toc: list[tuple[int, str, str]] = []
    used_slugs: dict[str, int] = {}
    i = 0
    n = len(lines)

    def slug(text: str) -> str:
        base = re.sub(r"[^\w\u4e00-\u9fff\- ]", "", text).strip().lower()
        base = re.sub(r"\s+", "-", base) or "section"
        count = used_slugs.get(base, 0)
        used_slugs[base] = count + 1
        return base if count == 0 else f"{base}-{count}"

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # standalone image with caption
        m_img = IMAGE.match(stripped)
        if m_img:
            alt, src = m_img.group(1), m_img.group(2)
            out.append(
                f'<figure><img src="{embed_image(src)}" alt="">'
                f'<figcaption>{inline(alt)}</figcaption></figure>'
            )
            i += 1
            continue

        # fenced code
        if stripped.startswith("```"):
            i += 1
            buf = []
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            out.append(f"<pre><code>{html.escape(chr(10).join(buf))}</code></pre>")
            continue

        # horizontal rule
        if re.fullmatch(r"-{3,}|\*{3,}|_{3,}", stripped):
            out.append('<hr class="rule">')
            i += 1
            continue

        # heading
        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            level = len(m.group(1))
            text = m.group(2).strip()
            anchor = slug(text)
            if level == 1:
                out.append(f'<h1 id="{anchor}">{inline(text)}</h1>')
            else:
                toc.append((level, text, anchor))
                out.append(f'<h{level} id="{anchor}">{inline(text)}</h{level}>')
            i += 1
            continue

        # table
        if is_table_row(line) and i + 1 < n and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i + 1]):
            block = []
            while i < n and is_table_row(lines[i]):
                block.append(lines[i])
                i += 1
            out.append(render_table(block))
            continue

        # blockquote
        if stripped.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(f'<blockquote>{inline(" ".join(buf))}</blockquote>')
            continue

        # lists
        if re.match(r"^\s*(?:[-*+]|\d+\.)\s+", line):
            ordered = bool(re.match(r"^\s*\d+\.", line))
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>")
            while i < n and re.match(r"^\s*(?:[-*+]|\d+\.)\s+", lines[i]):
                item = re.sub(r"^\s*(?:[-*+]|\d+\.)\s+", "", lines[i])
                out.append(f"<li>{inline(item.strip())}</li>")
                i += 1
            out.append(f"</{tag}>")
            continue

        # paragraph
        buf = [stripped]
        i += 1
        while i < n:
            peek = lines[i].strip()
            if (not peek or peek.startswith("#") or peek.startswith(">")
                    or peek.startswith("```") or re.match(r"^\s*(?:[-*+]|\d+\.)\s+", lines[i])
                    or is_table_row(lines[i]) or re.fullmatch(r"-{3,}", peek)):
                break
            buf.append(peek)
            i += 1
        text = " ".join(buf)
        cls = ' class="ref"' if re.match(r"^\[\d+\]", text) else ""
        out.append(f"<p{cls}>{inline(text)}</p>")

    return "\n".join(out), toc


# --------------------------------------------------------------------------- #
# Page shell
# --------------------------------------------------------------------------- #

CSS = """
@page { size: A4; margin: 20mm 18mm 18mm 18mm; }

* { box-sizing: border-box; }

html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }

body {
  font-family: -apple-system, "PingFang SC", "Helvetica Neue", "Songti SC", sans-serif;
  font-size: 10pt;
  line-height: 1.72;
  color: #1a1a1a;
  margin: 0;
  text-align: left;
  word-break: break-word;
}

/* ---------- cover ---------- */
.cover { page-break-after: always; padding-top: 42mm; }
.cover .kicker {
  font-size: 9pt; letter-spacing: .22em; text-transform: uppercase;
  color: #8a6d3b; margin-bottom: 10mm; font-weight: 600;
}
.cover h1 {
  font-size: 30pt; line-height: 1.25; margin: 0 0 6mm; font-weight: 700;
  letter-spacing: -.01em; border: 0; padding: 0;
  font-family: "Helvetica Neue", "PingFang SC", sans-serif;
}
.cover .sub {
  font-size: 13pt; color: #444; line-height: 1.6; margin: 0 0 14mm;
  font-weight: 400;
}
.cover .meta { font-size: 9.5pt; color: #555; line-height: 2; }
.cover .meta b { color: #1a1a1a; font-weight: 600; }
.cover .rule-thick {
  border-top: 2.5pt solid #1a1a1a; width: 34mm; margin: 0 0 8mm;
}
.cover .foot {
  position: absolute; bottom: 0; font-size: 8.5pt; color: #777;
}

/* ---------- TOC ---------- */
.toc { page-break-after: always; }
.toc h2 {
  font-size: 15pt; margin: 0 0 5mm; border-bottom: 1pt solid #1a1a1a;
  padding-bottom: 2.5mm;
}
.toc ol { list-style: none; padding: 0; margin: 0; column-count: 2; column-gap: 10mm; }
.toc li {
  display: flex; align-items: baseline; margin: 0; padding: .35mm 0;
  font-size: 8.4pt; line-height: 1.35; break-inside: avoid;
}
.toc li.lv2 { font-weight: 600; margin-top: 1.4mm; }
.toc li.lv3 { padding-left: 4.5mm; color: #555; font-weight: 400; font-size: 8.1pt; }
.toc a { display: flex; align-items: baseline; flex: 1 1 auto; min-width: 0; color: inherit; text-decoration: none; }
.toc .t { flex: 0 1 auto; }
.toc .dot { flex: 1 1 auto; border-bottom: .4pt dotted #b9b9b9; margin: 0 2mm; transform: translateY(-.9mm); }
.toc .p { flex: 0 0 auto; font-variant-numeric: tabular-nums; color: #666; font-size: 8.4pt; }

/* ---------- headings ---------- */
h1 {
  font-size: 20pt; line-height: 1.3; margin: 0 0 6mm; padding-bottom: 3mm;
  border-bottom: 1.5pt solid #1a1a1a; page-break-before: always;
}
h1:first-of-type { page-break-before: auto; }
h2 {
  font-size: 14pt; margin: 10mm 0 4mm; page-break-after: avoid;
  line-height: 1.4; font-weight: 700;
}
h3 {
  font-size: 11.5pt; margin: 7mm 0 2.5mm; page-break-after: avoid;
  font-weight: 600; color: #222;
}
h2 + h3 { margin-top: 2mm; }

p { margin: 0 0 3mm; }
p.ref { padding-left: 8mm; text-indent: -8mm; margin-bottom: 2.2mm; }
strong { font-weight: 650; color: #000; }
em { font-style: italic; }

/* ---------- tables ---------- */
table.grid {
  width: 100%; border-collapse: collapse; margin: 4mm 0 5mm;
  font-size: 8.3pt; line-height: 1.5; page-break-inside: avoid;
}
table.grid th {
  background: #f2f3f5; font-weight: 650; text-align: left;
  padding: 1.8mm 2mm; border-bottom: 1pt solid #999;
  border-top: 1pt solid #999;
}
table.grid td { padding: 1.6mm 2mm; border-bottom: .4pt solid #dcdcdc; vertical-align: top; }
table.grid td.right, table.grid th.right { text-align: right; }
table.grid td.center, table.grid th.center { text-align: center; }
table.grid td.left, table.grid th.left { text-align: left; }
table.grid tbody tr:last-child td { border-bottom: 1pt solid #999; }
table.grid td:first-child, table.grid th:first-child { word-break: keep-all; }
table.grid th { word-break: keep-all; }
.nw { white-space: nowrap; }

/* ---------- code ---------- */
code {
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 8.2pt; background: #f1f2f4; padding: .2mm .9mm;
  border-radius: 1.5px; color: #3a3a3a; letter-spacing: -.01em;
}
pre {
  background: #f7f7f9; border-left: 2.5pt solid #999; padding: 3mm 4mm;
  margin: 4mm 0; page-break-inside: avoid; overflow: hidden;
}
pre code { background: none; padding: 0; color: #222; font-size: 8.2pt; line-height: 1.55; }

/* ---------- misc ---------- */
blockquote {
  margin: 4mm 0; padding: 2.5mm 4mm; background: #faf8f3;
  border-left: 2.5pt solid #c8a96b; font-size: 9.3pt; color: #333;
}
hr.rule { border: 0; border-top: .5pt solid #ddd; margin: 6mm 0; }

figure { margin: 5mm 0 7mm; page-break-inside: avoid; text-align: center; }
figure img { width: 100%; display: block; }
figcaption {
  font-size: 8.6pt; line-height: 1.65; color: #4a4a52; text-align: justify;
  margin-top: 3mm; padding: 0 4mm;
}
ul, ol { margin: 0 0 3.5mm; padding-left: 6.5mm; }
li { margin-bottom: 1.2mm; }
a { color: #0b5cad; text-decoration: none; }

/* keep section bodies from splitting awkwardly */
h2, h3, h4 { orphans: 3; widows: 3; }
"""


def build_html(body: str, toc: list[tuple[int, str, str]], title: str, subtitle: str,
               pages: dict[str, int] | None = None) -> str:
    entries = []
    for level, text, anchor in toc:
        if level <= 1:
            continue
        cls = "lv2" if level == 2 else "lv3"
        num = f'<span class="p">{pages[anchor]}</span>' if pages and anchor in pages else ""
        entries.append(
            f'<li class="{cls}"><a href="#{anchor}"><span class="t">{inline(text)}</span>'
            f'<span class="dot"></span></a>{num}</li>'
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>{CSS}</style></head><body>
<section class="cover">
  <div class="kicker">Technical Report</div>
  <div class="rule-thick"></div>
  <h1>{html.escape(title)}</h1>
  <p class="sub">{html.escape(subtitle)}</p>
  <div class="meta">
    <b>版本</b> v1.0.0 · 300k full-task<br>
    <b>发布日期</b> 2026-12-01<br>
    <b>模型</b> VoxCPM-Unify-3B<br>
    <b>许可</b> Apache-2.0
  </div>
</section>
<section class="toc">
  <h2>目录</h2>
  <ol>{''.join(entries)}</ol>
</section>
{body}
</body></html>"""


def chrome_print(html_path: str, pdf_path: str) -> None:
    cmd = [
        CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
        "--no-pdf-header-footer", "--disable-extensions",
        "--virtual-time-budget=10000",
        f"--print-to-pdf={pdf_path}",
        f"file://{os.path.abspath(html_path)}",
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=300)


def page_texts(pdf_path: str) -> list[str]:
    """Extract per-page text with PDFium (same engine Chrome uses to print)."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_path)
    return [doc[i].get_textpage().get_text_range() for i in range(len(doc))]


def norm(text: str) -> str:
    return re.sub(r"\s+", "", text)


def find_body_start(texts: list[str]) -> int:
    """First content page = first page holding the abstract's opening sentence."""
    probe = norm("是一个中英双语的统一语音模型")
    for idx, text in enumerate(texts):
        if probe in norm(text):
            return idx
    return 2


def locate_pages(toc: list[tuple[int, str, str]], texts: list[str], body_start: int) -> dict[str, int]:
    """Map each heading anchor to a printed page number (1-based from body start)."""
    pages: dict[str, int] = {}
    cursor = body_start
    for level, text, anchor in toc:
        if level <= 1:
            continue
        needle = norm(text)
        for idx in range(cursor, len(texts)):
            if needle and needle in norm(texts[idx]):
                pages[anchor] = idx - body_start + 1
                cursor = idx
                break
    return pages


def stamp_page_numbers(pdf_in: str, pdf_out: str, tmpdir: str, body_start: int,
                       title: str = "") -> int:
    """Overlay 'n / total' on content pages only (cover and TOC stay clean)."""
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(pdf_in)
    total = len(reader.pages)
    printed = total - body_start

    boxes = []
    for i in range(total):
        if i < body_start:
            boxes.append('<div class="pg"></div>')
        else:
            boxes.append(f'<div class="pg"><span>{i - body_start + 1} / {printed}</span></div>')

    overlay_html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 0; }}
html, body {{ margin: 0; padding: 0; }}
.pg {{ position: relative; width: 210mm; height: 296.6mm; page-break-after: always; }}
.pg span {{
  position: absolute; right: 18mm; bottom: 9mm;
  font-family: -apple-system, "PingFang SC", sans-serif;
  font-size: 8pt; color: #666;
}}
</style></head><body>{''.join(boxes)}</body></html>"""

    ov_html = os.path.join(tmpdir, "numbers.html")
    ov_pdf = os.path.join(tmpdir, "numbers.pdf")
    with open(ov_html, "w", encoding="utf-8") as fh:
        fh.write(overlay_html)
    chrome_print(ov_html, ov_pdf)

    over = PdfReader(ov_pdf)
    writer = PdfWriter()
    for idx, page in enumerate(reader.pages):
        if idx < len(over.pages):
            page.merge_page(over.pages[idx])
        writer.add_page(page)

    # Chrome writes uncompressed streams; zlib takes the figure-heavy build from
    # ~5 MB down to under 2 MB without touching quality.
    writer.add_metadata({
        "/Title": title,
        "/Subject": "Unified speech understanding and generation",
        "/Creator": "VoxCPM-Unify-3B technical report build",
    })

    for page in writer.pages:
        try:
            page.compress_content_streams()
        except Exception:  # noqa: BLE001 - never fail the build over compression
            pass
    writer.compress_identical_objects()

    with open(pdf_out, "wb") as fh:
        writer.write(fh)
    return printed


def main() -> int:
    src = sys.argv[1] if len(sys.argv) > 1 else "docs/technical-report.md"
    dst = sys.argv[2] if len(sys.argv) > 2 else "docs/VoxCPM-Unify-3B-技术报告.pdf"

    global IMG_BASE
    IMG_BASE = os.path.dirname(os.path.abspath(src))
    md = open(src, encoding="utf-8").read()

    # cover text comes from the markdown so there is a single source of truth
    h1 = re.search(r"^#\s+(.+)$", md, re.M)
    sub = re.search(r"^\*\*(.+?)\*\*$", md, re.M)
    title = h1.group(1).strip() if h1 else "Technical Report"
    subtitle = sub.group(1).strip() if sub else ""

    # the cover already carries the title and subtitle; drop the duplicates
    if md.startswith("# "):
        lines = md.split("\n")[1:]
        while lines and not lines[0].strip():
            lines.pop(0)
        if lines and lines[0].startswith("**"):
            lines.pop(0)
        md = "\n".join(lines)
    body, toc = convert(md)

    with tempfile.TemporaryDirectory() as tmp:
        # pass 1: no TOC page numbers, just to learn the pagination
        html1 = os.path.join(tmp, "pass1.html")
        with open(html1, "w", encoding="utf-8") as fh:
            fh.write(build_html(body, toc, title, subtitle))
        pdf1 = os.path.join(tmp, "pass1.pdf")
        chrome_print(html1, pdf1)

        texts = page_texts(pdf1)
        body_start = find_body_start(texts)
        pages = locate_pages(toc, texts, body_start)

        # pass 2: same layout plus the page numbers, then stamp
        html2 = os.path.join(tmp, "pass2.html")
        with open(html2, "w", encoding="utf-8") as fh:
            fh.write(build_html(body, toc, title, subtitle, pages))
        pdf2 = os.path.join(tmp, "pass2.pdf")
        chrome_print(html2, pdf2)
        printed = stamp_page_numbers(pdf2, dst, tmp, body_start, title)

    size = os.path.getsize(dst) / 1024
    missing = [a for lvl, _, a in toc if lvl > 1 and a not in pages]
    print(f"built {dst}  pages={printed}  size={size:.0f}KB  toc_missing={len(missing)}")
    if missing:
        print("  unresolved:", missing[:6])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
