import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from docscan import layout  # noqa: E402


WORDS = "Lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor".split()


def _page(para_gap=0):
    """두 문단(첫 줄 들여쓰기, 끝 줄 짧음, 사이 빈칸 para_gap)의 글 + 3x3 표 + 사진 하나가 있는 합성 페이지."""
    rng = np.random.default_rng(0)
    img = np.full((1400, 1000, 3), 245, np.uint8)
    y = 80
    for para in range(2):
        for i in range(5):
            x0 = 140 if i == 0 else 100
            x1 = 600 if i == 4 else 900
            x = x0
            while x < x1:
                word = WORDS[int(rng.integers(len(WORDS)))]
                (w, _), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                if x + w > x1:
                    break
                cv2.putText(img, word, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
                x += w + 12
            y += 34
        y += para_gap
    for k in range(4):  # 표
        cv2.line(img, (100, 520 + 80 * k), (900, 520 + 80 * k), (0, 0, 0), 2)
        cv2.line(img, (100 + 266 * k, 520), (100 + 266 * k, 760), (0, 0, 0), 2)
    for r in range(3):
        for c in range(3):
            cv2.putText(img, "cell", (130 + 266 * c, 570 + 80 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    yy, xx = np.mgrid[0:300, 0:400]  # 사진: 하늘색 그라데이션 위 어두운 언덕과 해
    photo = np.dstack([200 - yy * 0.4, 160 - yy * 0.2, 90 + xx * 0.1]).astype(np.uint8)
    cv2.ellipse(photo, (200, 300), (260, 120), 0, 180, 360, (40, 90, 50), -1)
    cv2.circle(photo, (320, 70), 35, (60, 200, 240), -1)
    img[900:1200, 300:700] = cv2.GaussianBlur(photo, (5, 5), 1.5)
    return img


@pytest.mark.parametrize("para_gap", [0, 40])
def test_layout_finds_text_table_photo(para_gap):
    # 빈칸 없이 들여쓰기로만 나뉜 문단 (한 블록 안 두 문단), 빈 줄로 나뉜 문단 (두 블록) 모두 문단 2개
    lay = layout.analyze(_page(para_gap))
    kinds = {b.kind for b in lay.blocks}
    assert {"text", "table"} <= kinds
    assert kinds & {"photo", "figure"}
    tab = [b for b in lay.blocks if b.kind == "table"][0]
    assert tab.box[1] < 530 and tab.box[3] > 750
    pic = [b for b in lay.blocks if b.kind in ("photo", "figure")][0]
    assert pic.box[1] < 940 and pic.box[3] > 1170
    paras = sum(len(b.paragraphs) for b in lay.blocks if b.kind == "text" and b.box[3] < 500)
    assert paras == 2
