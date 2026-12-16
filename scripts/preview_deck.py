#!/usr/bin/env python3
"""pptx 를 그림으로 대충 그려 보고, 글자가 상자를 넘치는지 검사한다 (LibreOffice 없이 쓰는 눈).

    .venv/bin/python scripts/preview_deck.py [pptx] [outdir]
"""
from __future__ import annotations

import os
import sys

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.util import Emu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "pipeline_deck.pptx")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results", "deck", "preview")

SCALE = 100.0            # px per inch
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def em_width(ch):
    o = ord(ch)
    if o < 128:
        return 0.30 if ch in "il.,:;'|! " else 0.56
    if 0xAC00 <= o <= 0xD7A3 or 0x4E00 <= o <= 0x9FFF:
        return 1.0
    return 0.62


def wrap(text, size_pt, width_in):
    """맑은 고딕의 폭을 근사해 줄을 나눈다. (size_pt: 1em 의 pt)"""
    em_in = size_pt / 72.0
    limit = width_in / em_in
    lines, cur = [], 0.0
    for ch in text:
        w = em_width(ch)
        if cur + w > limit and cur > 0:
            lines.append(cur)
            cur = w
        else:
            cur += w
    lines.append(cur)
    return max(1, len(lines))


def main():
    prs = Presentation(SRC)
    W = prs.slide_width / 914400
    H = prs.slide_height / 914400
    os.makedirs(OUT, exist_ok=True)
    problems = []
    for idx, slide in enumerate(prs.slides, 1):
        img = Image.new("RGB", (int(W * SCALE), int(H * SCALE)), "white")
        d = ImageDraw.Draw(img)
        for sh in slide.shapes:
            l, t = sh.left / 914400, sh.top / 914400
            w, h = sh.width / 914400, sh.height / 914400
            if l < -0.01 or t < -0.01 or l + w > W + 0.01 or t + h > H + 0.01:
                problems.append(f"slide {idx}: {sh.shape_type} outside page "
                                f"({l:.2f},{t:.2f},{l + w:.2f},{t + h:.2f})")
            if sh.shape_type == 13:                                  # PICTURE
                import io
                pic = Image.open(io.BytesIO(sh.image.blob)).convert("RGB")
                pic = pic.resize((max(1, int(w * SCALE)), max(1, int(h * SCALE))))
                img.paste(pic, (int(l * SCALE), int(t * SCALE)))
                d.rectangle([l * SCALE, t * SCALE, (l + w) * SCALE, (t + h) * SCALE],
                            outline=(200, 60, 60), width=2)
                continue
            if sh.has_text_frame and sh.text_frame.text.strip():
                # 글자 상자: 배경 없음. 필요한 줄 수를 재 본다.
                need = 0.0
                for p in sh.text_frame.paragraphs:
                    if not p.runs:
                        continue
                    size = p.runs[0].font.size.pt if p.runs[0].font.size else 18
                    ls = p.line_spacing or 1.2
                    need += wrap(p.text, size, max(w - 0.02, 0.05)) * size * ls / 72.0
                if need > h + 0.06:
                    problems.append(
                        f"slide {idx}: text overflow ({need:.2f}in > {h:.2f}in) "
                        f"{sh.text_frame.text[:34]!r}")
                d.rectangle([l * SCALE, t * SCALE, (l + w) * SCALE, (t + h) * SCALE],
                            outline=(90, 140, 220), width=1)
            else:
                try:
                    fill = tuple(sh.fill.fore_color.rgb) if sh.fill.type == 1 else None
                except Exception:
                    fill = None
                c = fill
                d.rectangle([l * SCALE, t * SCALE, (l + w) * SCALE, (t + h) * SCALE],
                            fill=c, outline=(120, 120, 120))
        img.save(os.path.join(OUT, f"s{idx:02d}.png"))
    print("\n".join(problems) if problems else "no layout problems")
    print("->", OUT)


if __name__ == "__main__":
    main()
