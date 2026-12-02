#!/usr/bin/env python3
"""Compact one-glance architecture overview for the report's brief section.

Deliberately simpler than build_arch.py: inputs -> encoders -> shared backbone
-> two output heads, laid out left-to-right so it reads in one pass.

Usage:
    python3 tools/build_arch_overview.py assets/architecture-overview.svg
"""

from __future__ import annotations

import sys

W, H = 1600, 560
FONT = "Helvetica Neue, PingFang SC, Helvetica, Arial, sans-serif"
INK = "#1c1c1e"
MUTED = "#6b6b70"

C = {
    "orange_f": "#fdf0d5", "orange_s": "#d9a441",
    "purple_f": "#ece3f6", "purple_s": "#8f74bd",
    "blue_f": "#e4eef9", "blue_s": "#5b8fc9",
    "green_f": "#d9ece2", "green_s": "#4f9b74",
    "pink_f": "#f9dfdf", "pink_s": "#c98a8a",
    "yellow_f": "#fbf4d2", "yellow_s": "#d6bd6a",
    "gray_f": "#f3f3f4", "gray_s": "#a0a0a6",
    "new_f": "#fff4e2", "new_s": "#e0913a",
}

parts: list[str] = []


def box(x, y, w, h, fill, stroke, rx=10, sw=1.7, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def text(x, y, s, size=17, weight=400, anchor="middle", fill=INK):
    parts.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" '
                 f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s}</text>')


def named(x, y, w, h, lines, fill, stroke, dash=None, gap=21, rx=10):
    box(x, y, w, h, fill, stroke, rx=rx, dash=dash)
    cy = y + h / 2 - (len(lines) - 1) * gap / 2
    for i, (s, size, weight, col) in enumerate(lines):
        text(x + w / 2, cy + i * gap + size * 0.34, s, size, weight, fill=col)


def arrow(pts, color="#5a5a60", width=2.0, head=9.0):
    d = " ".join(f"{a},{b}" for a, b in pts)
    parts.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
                 f'stroke-linejoin="round" stroke-linecap="round"/>')
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    dx, dy = x2 - x1, y2 - y1
    ln = (dx * dx + dy * dy) ** 0.5 or 1
    ux, uy = dx / ln, dy / ln
    px, py = -uy, ux
    bx, by = x2 - ux * head, y2 - uy * head
    parts.append(f'<polygon points="{x2},{y2} {bx + px * head * 0.42},{by + py * head * 0.42} '
                 f'{bx - px * head * 0.42},{by - py * head * 0.42}" fill="{color}"/>')


def tag(x, y, s, fill="#e0913a"):
    w = 15 + 7.6 * len(s)
    box(x, y, w, 19, fill, "none", rx=4, sw=0)
    text(x + w / 2, y + 13.5, s, 11.5, 700, fill="#ffffff")


parts.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

# ---------------------------------------------------------------- inputs ---
IX, IW = 40, 210
inputs = [
    (98, "Audio", "reference / prompt"),
    (244, "Audio", "to understand"),
    (390, "Text", "+ style description"),
]
for y, a, b in inputs:
    box(IX, y, IW, 66, C["green_f"] if a == "Audio" else C["gray_f"],
        C["green_s"] if a == "Audio" else C["gray_s"])
    text(IX + IW / 2, y + 28, a, 17, 600, fill="#2f4a3d" if a == "Audio" else "#4a4a52")
    text(IX + IW / 2, y + 50, b, 14, 400, fill=MUTED)

# -------------------------------------------------------------- encoders ---
EX, EW = 306, 250
named(EX, 98, EW, 66, [("AudioVAE Enc + LocEnc", 16, 600, "#2f4a3d")],
      C["green_f"], C["green_s"])
named(EX, 244, EW, 66, [("Qwen3-Omni tower + prenet", 15.5, 700, "#8a4a10")],
      C["new_f"], C["new_s"], dash="6 3")
tag(EX + EW - 44, 236, "NEW")
named(EX, 390, EW, 66, [("BPE Tokenization", 16, 600, "#4a4a52")],
      C["gray_f"], C["gray_s"])

for y in (131, 277, 423):
    arrow([(IX + IW, y), (EX - 6, y)], "#9a9aa2", 1.8)

# -------------------------------------------------------------- backbone ---
TX, TY, TW, TH = 622, 112, 300, 372
box(TX, TY, TW, TH, C["orange_f"], C["orange_s"], rx=14)
text(TX + TW / 2, TY + TH / 2 - 34, "TSLM", 30, 700, fill="#8a4a10")
text(TX + TW / 2, TY + TH / 2 + 2, "shared backbone", 16, 500, fill="#8a5a20")
text(TX + TW / 2, TY + TH / 2 + 28, "VoxCPM-1b · 28L × 2048H", 14.5, 400, fill="#8a5a20")
text(TX + TW / 2, TY + TH / 2 + 52, "vocab 73,448 · seq 4096", 14.5, 400, fill="#8a5a20")

arrow([(EX + EW, 131), (TX - 6, 131)], "#4f9b74", 1.9)
arrow([(EX + EW, 277), (TX - 6, 277)], "#d99a4a", 2.0)
arrow([(EX + EW, 423), (TX - 6, 423)], "#8a8a92", 1.9)

# ---------------------------------------------------- output: understand ---
RX, RW = 1000, 330
named(RX, 74, RW, 66, [("Text Head", 17, 700, "#1f4a72"), ("vocab 73,448", 13.5, 400, MUTED)],
      C["new_f"], C["new_s"], dash="6 3", gap=19)
tag(RX + RW - 44, 66, "NEW")
named(RX, 176, RW, 62, [("Text  →  ASR / Caption / QA", 15.5, 600, "#1f4a72")],
      C["blue_f"], C["blue_s"])

# ------------------------------------------------------ output: generate ---
named(RX, 296, RW, 68, [("FSQ 512/9  →  RSLM 8L  →  LocDiT", 15, 600, "#4a3a72")],
      C["purple_f"], C["purple_s"])
named(RX, 400, RW, 62, [("AudioVAE Decoder · 48 kHz", 15.5, 600, "#2f4a3d")],
      C["green_f"], C["green_s"])
named(RX + RW + 26, 400, 148, 62, [("Audio", 15.5, 600, "#7a5a18")],
      C["yellow_f"], C["yellow_s"])

# fork from the backbone to the two heads
BX = TX + TW
arrow([(BX, 298), (BX + 32, 298), (BX + 32, 107), (RX - 6, 107)], "#d99a4a", 2.0)
arrow([(BX + 32, 298), (BX + 32, 330), (RX - 6, 330)], "#8f74bd", 2.0)
arrow([(RX + RW / 2, 140), (RX + RW / 2, 172)], "#5b8fc9", 1.9)
arrow([(RX + RW / 2, 364), (RX + RW / 2, 396)], "#8f74bd", 1.9)
arrow([(RX + RW / 2, 140), (RX + RW / 2, 172)], "#5b8fc9", 1.9)
arrow([(RX + RW, 431), (RX + RW + 20, 431)], "#4f9b74", 1.9)

text(800, 536, "one set of weights · task decided by the instruction, not by the network",
     13.5, 400, fill=MUTED)

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">\n'
       + "\n".join(parts) + "\n</svg>\n")

out = sys.argv[1] if len(sys.argv) > 1 else "assets/architecture-overview.svg"
with open(out, "w", encoding="utf-8") as fh:
    fh.write(svg)
print(f"wrote {out}")
