"""(26차) 레이아웃을 쓰는 글 줄 찾기: 그래프 빼기, 곧은 선 더하기, 단 끊기."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from docscan import dewarp as D  # noqa: E402
from docscan.preprocess import scan_binarize  # noqa: E402

WORDS = "Lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor".split()


def _words(img, x0, x1, y, rng):
    """양쪽 맞춤 조판: 단어 사이를 넓혀 줄이 단 끝(x1)까지 닿게 한다."""
    words, widths, x = [], [], x0
    while True:
        word = WORDS[int(rng.integers(len(WORDS)))]
        (w, _), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        if x + w > x1:
            break
        words.append(word)
        widths.append(w)
        x += w + 10
    gap = (x1 - x0 - sum(widths)) / max(1, len(words) - 1)
    x = float(x0)
    for word, w in zip(words, widths):
        cv2.putText(img, word, (int(round(x)), y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2)
        x += w + gap


def _page():
    """두 단(사이 약 26 px: 닫힘 창 28 px 보다 좁고 1.6·글자 높이보다 넓다) 글, 오른쪽 단은 6 px 어긋남. 아래에 축과 곡선이 있는 그래프, 그 아래 표 선."""
    rng = np.random.default_rng(1)
    img = np.full((1400, 1000, 3), 245, np.uint8)
    for k in range(14):
        _words(img, 60, 487, 80 + 32 * k, rng)
        _words(img, 513, 940, 86 + 32 * k, rng)
    x0, y0, x1, y1 = 120, 600, 880, 900
    cv2.line(img, (x0, y1), (x1, y1), (0, 0, 0), 2)
    cv2.line(img, (x0, y0), (x0, y1), (0, 0, 0), 2)
    xs = np.arange(x0 + 5, x1 - 5)
    ys = (750 + 60 * np.sin((xs - x0) / 90.0)).astype(np.int32)
    cv2.polylines(img, [np.stack([xs, ys], 1).reshape(-1, 1, 2)], False, (30, 30, 30), 2)
    for k in range(3):
        cv2.line(img, (60, 1000 + 60 * k), (940, 1000 + 60 * k), (0, 0, 0), 2)
    return img


def _spans_gutter(xs):
    return xs.min() < 480 and xs.max() > 520


def test_columns_cut_lines_at_gutter():
    img = _page()
    b = scan_binarize(img)
    base = [(x, y) for x, y in D.text_lines(b) if np.median(y) < 560]
    assert any(_spans_gutter(x) for x, _ in base)          # 닫힘이 두 단을 한 줄로 잇는다
    b2, cuts, _extra, info = D.layout_lines(img, b, figures=False, rules=False, columns=True)
    assert info["cuts"] >= 1
    cut = [(x, y) for x, y in D.text_lines(b2, cuts=cuts) if np.median(y) < 560]
    assert not any(_spans_gutter(x) for x, _ in cut)
    assert len(cut) > len(base)


def test_figures_drop_graph_curve_and_rules_add_lines():
    img = _page()
    b = scan_binarize(img)
    b2, _cuts, extra, info = D.layout_lines(img, b, figures=True, rules=True, columns=False)
    assert info["figures"] >= 1
    assert not [y for _, y in D.text_lines(b2) if 610 < np.median(y) < 890]
    # 표의 가로선은 곧은 선으로 더해진다 (높이가 맞는 것)
    ys = sorted(float(np.median(y)) for _, y in extra)
    assert sum(any(abs(y - (1000 + 60 * k)) < 4 for y in ys) for k in range(3)) >= 2
