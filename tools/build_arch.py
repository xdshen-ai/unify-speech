#!/usr/bin/env python3
"""Generate the VoxCPM-Unified-1B architecture figure as SVG.

Layout follows the VoxCPM2 architecture figure (bottom-up: inputs -> shared
backbone -> heads), with two additions highlighted in amber:

  * Qwen3-Omni audio tower + prenet  (understanding branch input)
  * Text head                        (understanding branch output)

Usage:
    python3 tools/build_arch.py assets/architecture.svg
"""

from __future__ import annotations

import sys

W, H = 1600, 1250

FONT = "Helvetica Neue, PingFang SC, Helvetica, Arial, sans-serif"
INK = "#1c1c1e"
MUTED = "#6b6b70"

# --------------------------------------------------------------------------- #
# palette (mirrors the VoxCPM2 figure)
# --------------------------------------------------------------------------- #
C = {
    "orange_f": "#fdf0d5", "orange_s": "#d9a441",   # TSLM
    "purple_f": "#ece3f6", "purple_s": "#8f74bd",   # RALM
    "blue_f":   "#e4eef9", "blue_s":   "#5b8fc9",   # LocDiT / heads
    "green_f":  "#d9ece2", "green_s":  "#4f9b74",   # acoustic
    "pink_f":   "#f9dfdf", "pink_s":   "#c98a8a",   # FSQ
    "lav_f":    "#e6e3f6", "lav_s":    "#8f86c4",   # residual
    "yellow_f": "#fbf4d2", "yellow_s": "#d6bd6a",   # text hidden
    "gray_f":   "#f3f3f4", "gray_s":   "#a0a0a6",
    "new_f":    "#fff4e2", "new_s":    "#e0913a",   # new modules
}

parts: list[str] = []


# --------------------------------------------------------------------------- #
# primitives
# --------------------------------------------------------------------------- #
def esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def box(x, y, w, h, fill, stroke, rx=9, sw=1.6, dash=None, opacity=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
        f'fill="{fill}" fill-opacity="{opacity}" stroke="{stroke}" stroke-width="{sw}"{d}/>'
    )


def label(x, y, s, size=18, weight=400, anchor="middle", fill=INK,
          italic=False, mono=False, spacing=None):
    fam = "SF Mono, Menlo, Consolas, monospace" if mono else FONT
    st = f' font-style="italic"' if italic else ""
    ls = f' letter-spacing="{spacing}"' if spacing else ""
    parts.append(
        f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{st}{ls}>'
        f'{esc(s)}</text>'
    )


def block(x, y, w, h, lines, fill, stroke, rx=9, sw=1.6, dash=None, gap=20):
    """Box with vertically centred lines: [(text, size, weight, colour), ...]."""
    box(x, y, w, h, fill, stroke, rx, sw, dash)
    total = sum(gap for _ in lines) - (gap - max(l[1] for l in lines))
    cy = y + h / 2 - total / 2 + max(l[1] for l in lines)  
    cy = y + h / 2 - (len(lines) - 1) * gap / 2
    for i, (txt, size, weight, col) in enumerate(lines):
        label(x + w / 2, cy + i * gap + size * 0.35, txt, size, weight, fill=col)


def arrow(points, color="#5a5a60", width=1.9, dash=None, head=8.0):
    pts = " ".join(f"{px},{py}" for px, py in points)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(
        f'<polyline points="{pts}" fill="none" stroke="{color}" '
        f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{d}/>'
    )
    (x1, y1), (x2, y2) = points[-2], points[-1]
    dx, dy = x2 - x1, y2 - y1
    ln = (dx * dx + dy * dy) ** 0.5 or 1
    ux, uy = dx / ln, dy / ln
    px, py = -uy, ux
    bx, by = x2 - ux * head, y2 - uy * head
    parts.append(
        f'<polygon points="{x2},{y2} {bx + px * head * 0.42},{by + py * head * 0.42} '
        f'{bx - px * head * 0.42},{by - py * head * 0.42}" fill="{color}"/>'
    )


def tag(x, y, text, fill="#e0913a"):
    w = 16 + 8.2 * len(text)
    box(x, y, w, 20, fill, "none", rx=4, sw=0)
    label(x + w / 2, y + 14, text, 12, 700, fill="#ffffff")


# --------------------------------------------------------------------------- #
# header
# --------------------------------------------------------------------------- #
parts.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
parts.append('<rect x="60" y="46" width="6" height="34" rx="3" fill="#8f74bd"/>')
label(78, 70, "VoxCPM-Unified-1B", 25, 700, anchor="start")
label(80, 92, "one backbone · five speech capabilities", 14, 400, anchor="start", fill=MUTED)

# --------------------------------------------------------------------------- #
# task organisation panel
# --------------------------------------------------------------------------- #
PX, PY, PW, PH = 60, 120, 840, 350
box(PX, PY, PW, PH, "#fcfcfd", "#d8d8de", rx=12, sw=1.4, dash="6 4")
label(PX + 24, PY + 34, "Unified Task Organization", 19, 700, anchor="start")
label(PX + 24, PY + 56, "instruction routing · same weights", 13.5, 400, anchor="start", fill=MUTED)

rows = [
    ("ASR", "audio", "transcript", "asr / transcribe"),
    ("Caption", "audio", "description", "asr / caption"),
    ("QA", "audio + question", "answer", "asr / qa"),
    ("TTS", "text", "audio", "tts / synthesize"),
    ("Voice Design", "text + voice desc.", "audio", "tts / control"),
]
for i, (task, src, dst, route) in enumerate(rows):
    ry = PY + 82 + i * 50
    label(PX + 24, ry + 21, task, 15, 650, anchor="start", fill="#33333a")
    box(PX + 150, ry, 178, 30, "#ffffff", "#c2c2ca", rx=6, sw=1.2)
    label(PX + 239, ry + 20, src, 13, 400, fill="#3d3d44")
    arrow([(PX + 336, ry + 15), (PX + 372, ry + 15)], "#9a9aa2", 1.4, head=6)
    box(PX + 380, ry, 132, 30, "#ffffff", "#c2c2ca", rx=6, sw=1.2)
    label(PX + 446, ry + 20, dst, 13, 400, fill="#3d3d44")
    label(PX + 536, ry + 20, route, 12.5, 400, anchor="start", fill="#8a8a92", mono=True)

# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
Y_IN, H_IN = 1112, 48
block(96, Y_IN, 244, H_IN, [("Audio  (reference / prompt)", 14, 500, "#2f4a3d")],
      C["green_f"], C["green_s"], rx=8)
block(392, Y_IN, 318, H_IN, [("Audio  (to understand)", 14, 500, "#2f4a3d")],
      C["green_f"], C["green_s"], rx=8)
block(768, Y_IN, 216, H_IN, [("Text  (w/ style description)", 13.5, 500, "#4a4a52")],
      C["gray_f"], C["gray_s"], rx=8)
block(1046, Y_IN, 268, H_IN, [("Instruction  task + instr", 13.5, 500, "#4a4a52")],
      C["gray_f"], C["gray_s"], rx=8)

# --------------------------------------------------------------------------- #
# encoders
# --------------------------------------------------------------------------- #
block(112, 1002, 212, 58, [("AudioVAE Encoder", 15, 600, "#2f4a3d"), ("16 kHz", 12.5, 400, MUTED)],
      C["green_f"], C["green_s"], gap=19)
block(112, 918, 212, 56, [("LocEnc  (12L)", 15, 600, "#2f4a3d")], C["green_f"], C["green_s"])

block(372, 1002, 358, 84,
      [("Qwen3-Omni Audio Tower", 15.5, 700, "#8a4a10"),
       ("30B-A3B · full fine-tune · lr 1e-5", 12.5, 400, "#8a5a20")],
      C["new_f"], C["new_s"], dash="7 4", sw=1.9, gap=21)
tag(674, 994, "NEW")

block(372, 922, 358, 52, [("Audio Prenet + 1L bidirectional LM", 13.5, 600, "#8a4a10")],
      C["new_f"], C["new_s"], dash="7 4", sw=1.9)
tag(674, 914, "NEW")

block(788, 1002, 188, 58, [("BPE Tokenization", 14, 600, "#4a4a52")],
      C["gray_f"], C["gray_s"], gap=18)
block(1060, 1002, 244, 58, [("Instruction Embedding", 14, 600, "#4a4a52")],
      C["gray_f"], C["gray_s"], gap=18)

# --------------------------------------------------------------------------- #
# shared backbone
# --------------------------------------------------------------------------- #
TX, TY, TW, TH = 168, 762, 1254, 118
block(TX, TY, TW, TH,
      [("Text-Semantic Language Model  (TSLM)", 23, 700, "#8a4a10")],
      C["orange_f"], C["orange_s"], rx=14, sw=2.2)
label(TX + TW / 2, TY + 88,
      "shared backbone · VoxCPM-1b · 28L × 2048H · seq 4096 · bf16", 14.5, 400, fill="#8a5a20")

# acoustic embedding bypass -> fusion node (drawn first so arrows cross on top)
arrow([(218, 903), (1540, 903), (1540, 668), (1289, 668)], "#4f9b74", 1.8)
label(1552, 800, "E", 13, 600, anchor="start", fill="#2f4a3d", mono=True)

# arrows into the backbone
arrow([(218, 1112), (218, 1062)], "#4f9b74", 1.6)
arrow([(218, 1002), (218, 976)], "#4f9b74", 1.6)
arrow([(218, 918), (218, 881)], "#4f9b74", 1.6)
arrow([(551, 1112), (551, 1088)], "#d99a4a", 1.6)
arrow([(551, 1002), (551, 976)], "#d99a4a", 1.8)
arrow([(551, 914), (551, 881)], "#d99a4a", 1.9)
arrow([(882, 1112), (882, 1062)], "#8a8a92", 1.6)
arrow([(882, 1002), (882, 881)], "#8a8a92", 1.6)
arrow([(1182, 1112), (1182, 1062)], "#8a8a92", 1.6)
arrow([(1182, 1002), (1182, 881)], "#8a8a92", 1.6)

# --------------------------------------------------------------------------- #
# understanding branch (left)
# --------------------------------------------------------------------------- #
UX, UW = 566, 320
block(UX, 690, UW, 52,
      [("Text Head  ·  vocab 73,448", 15, 700, "#1f4a72")],
      C["new_f"], C["new_s"], dash="7 4", sw=1.9)
tag(UX + UW - 4, 682, "NEW")

block(UX, 586, UW, 60,
      [("Text Output", 15.5, 700, "#1f4a72"), ("ASR / Caption / QA", 12.5, 400, MUTED)],
      C["blue_f"], C["blue_s"], gap=19)

arrow([(726, 762), (726, 744)], "#d99a4a", 1.9)
label(738, 757, "H_text", 12, 400, anchor="start", fill=MUTED, mono=True)
arrow([(726, 690), (726, 649)], "#5b8fc9", 1.9)

# --------------------------------------------------------------------------- #
# generation branch (right)
# --------------------------------------------------------------------------- #
block(1150, 692, 246, 52, [("FSQ  512 / 9", 15, 700, "#8a3f3f")],
      C["pink_f"], C["pink_s"], rx=8)

cx, cy = 1273, 668
parts.append(f'<circle cx="{cx}" cy="{cy}" r="15" fill="#ffffff" stroke="#8f74bd" stroke-width="1.8"/>')
label(cx, cy + 6, "\u2295", 18, 700, fill="#6d5aa0")

block(1072, 568, 402, 62, [("Residual Acoustic LM  (RALM / RSLM 8L)", 16, 700, "#4a3a72")],
      C["purple_f"], C["purple_s"], rx=12)
block(1122, 478, 302, 54, [("LocDiT  ·  flow matching × N", 15, 600, "#1f4a72")],
      C["blue_f"], C["blue_s"])
block(1112, 388, 322, 54, [("AudioVAE Decoder  ·  48 kHz", 15, 600, "#2f4a3d")],
      C["green_f"], C["green_s"])
block(1140, 296, 266, 56, [("Target Audio   (TTS / Voice Design)", 14, 600, "#7a5a18")],
      C["yellow_f"], C["yellow_s"], gap=18)

# waveform glyph above the target audio box
_wx, _wy = 1237, 272
for _i, _h in enumerate([6, 14, 22, 30, 22, 14, 26, 18, 8]):
    _x = _wx + _i * 9
    parts.append(f'<line x1="{_x}" y1="{_wy - _h/2}" x2="{_x}" y2="{_wy + _h/2}" '
                 f'stroke="#d9a441" stroke-width="2.4" stroke-linecap="round"/>')

arrow([(1273, 762), (1273, 744)], "#c98a8a", 1.9)
label(1285, 757, "h_i", 12, 400, anchor="start", fill=MUTED, mono=True)
arrow([(1273, 692), (1273, 685)], "#c98a8a", 1.9, head=6)
arrow([(1273, 653), (1273, 632)], "#8f74bd", 1.9)
arrow([(1273, 568), (1273, 534)], "#8f74bd", 1.9)
arrow([(1273, 478), (1273, 444)], "#5b8fc9", 1.9)
arrow([(1273, 388), (1273, 354)], "#4f9b74", 1.9)

# --------------------------------------------------------------------------- #
# branch annotations
# --------------------------------------------------------------------------- #
label(566, 556, "UNDERSTANDING PATH", 12.5, 700, anchor="start", fill="#5b8fc9", spacing="1.2")
label(748, 556, "·  audio → text", 12, 400, anchor="start", fill=MUTED)
label(1245, 196, "GENERATION PATH", 12.5, 700, anchor="start", fill="#4f9b74", spacing="1.2")
label(1392, 196, "·  text → audio", 12, 400, anchor="start", fill=MUTED)

# --------------------------------------------------------------------------- #
# legend
# --------------------------------------------------------------------------- #
LY = 1188
items = [
    ("T", "rect", "#ffffff", "#55555c", "Discrete text token"),
    ("", "circle", C["lav_f"], C["lav_s"], "Continuous speech latent Z"),
    ("", "rect", C["yellow_f"], C["yellow_s"], "Text hidden  H_text"),
    ("", "rect", C["green_f"], C["green_s"], "Acoustic embedding  E"),
    ("", "rect", C["pink_f"], C["pink_s"], "Scalar semantic  h^FSQ"),
    ("", "rect", C["lav_f"], C["lav_s"], "Residual acoustic  h^res"),
    ("", "rect-dash", C["new_f"], C["new_s"], "New in this work"),
]
xs = [66, 286, 546, 776, 1006, 1236, 1446]
for (ch, kind, f, s, txt), x in zip(items, xs):
    if kind == "circle":
        parts.append(f'<circle cx="{x+11}" cy="{LY-6}" r="10" fill="{f}" stroke="{s}" stroke-width="1.5"/>')
    else:
        d = ' stroke-dasharray="5 3"' if kind == "rect-dash" else ""
        parts.append(f'<rect x="{x}" y="{LY-16}" width="22" height="22" rx="{5 if "dash" in kind else 3}" '
                     f'fill="{f}" stroke="{s}" stroke-width="1.5"{d}/>')
    if ch:
        label(x + 11, LY, ch, 12, 700, fill="#3a3a40")
    label(x + 32, LY + 5, txt, 12.5, 400, anchor="start", fill="#4a4a52")

svg = (
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">\n'
    + "\n".join(parts)
    + "\n</svg>\n"
)

out = sys.argv[1] if len(sys.argv) > 1 else "assets/architecture.svg"
with open(out, "w", encoding="utf-8") as fh:
    fh.write(svg)
print(f"wrote {out} ({len(svg)/1024:.1f} KB)")
