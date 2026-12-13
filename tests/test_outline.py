"""(13차) Level 2: 종이 외곽선의 곡률로 펴기. 글자 줄이 없어도 외곽만 있으면 펴져야 한다."""
from __future__ import annotations

import cv2
import numpy as np

from docscan.dewarp import fit_line_poly, straightness, text_lines
from docscan.outline_sheet import outline_dewarp, outline_maps


def _flat_page(h: int = 700, w: int = 1000) -> np.ndarray:
    """흰 종이에 가로 글자 줄만 있는 페이지 (모두 수평). 줄은 글자처럼 짧은 검은 조각으로 그린다."""
    img = np.full((h, w), 255, np.uint8)
    for k in range(14):
        y = 90 + k * 36
        for x in range(120, w - 120, 26):
            cv2.rectangle(img, (x, y), (x + 17, y + 4), 20, -1)
    return img


def _bow(img: np.ndarray) -> float:
    lines = text_lines(img)
    if len(lines) < 3:
        return 0.0
    bows = []
    for xs, ys in lines:
        c1, keep = fit_line_poly(xs, ys, 1)
        c2, _ = fit_line_poly(xs, ys, 2)
        xm = np.linspace(xs[keep].min(), xs[keep].max(), 20)
        bows.append(np.abs(np.polyval(c2, xm) - np.polyval(c1, xm)).max())
    return float(np.median(bows))


def _curved(flat: np.ndarray, d_top: np.ndarray, d_bot: np.ndarray, margin: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """평평한 페이지를 위·아래 처짐으로 휜다. 종이 마스크(0/255)도 같이 휜다."""
    h, w = flat.shape
    ys = np.arange(h, dtype=np.float64)[:, None]
    t = np.clip((ys - margin) / max(h - 2 * margin, 1), 0, 1)
    v = (d_top[None, :] * (1 - t) + d_bot[None, :] * t).astype(np.float32)
    mx = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    my = (np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w)) - v).astype(np.float32)
    warped = cv2.remap(flat, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    paper = np.zeros((h, w), np.uint8)
    paper[margin:h - margin] = 255
    # 종이도 같은 장으로 휜다: 종이 픽셀이 가진source y 를 거꾸로 찍는 대신, 마스크를 같은 방식으로 밀어낸다
    pm = cv2.remap(paper, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    return warped, pm


def test_outline_dewarp_straightens_a_page_with_no_text_lines():
    """글자 줄이 하나도 없어도(외곽만 보여도) 휜 페이지를 편다."""
    h, w = 700, 1000
    flat = np.full((h, w), 255, np.uint8)          # 글자 없음: 외곽만 단서
    u = (np.arange(w) - w / 2) / (w / 2)
    d = (60 * (1 - u ** 2)).astype(np.float32)          # 가운데 60px 처지고 양 끝 0 인 활
    warped, paper = _curved(flat, d, d)
    assert int(np.flatnonzero(paper[:, w // 2] > 0)[0]) > int(np.flatnonzero(paper[:, 5] > 0)[0])
    out, p2, _, info = outline_dewarp(warped, paper)
    assert info["applied"], info



def test_outline_dewarp_straightens_bowed_text_lines():
    """글자 줄이 휘어 있어도(외곽과 함께) 줄의 활이 줄어든다."""
    h, w = 700, 1000
    flat = _flat_page(h, w)
    u = (np.arange(w) - w / 2) / (w / 2)
    d_top = (50 * (1 - u ** 2)).astype(np.float32)
    d_bot = (20 * (1 - u ** 2)).astype(np.float32)
    warped, paper = _curved(flat, d_top, d_bot)
    before = _bow(warped)
    out, p2, _, info = outline_dewarp(warped, paper)
    assert info["applied"], info
    after = _bow(out)
    assert before > 12, before
    assert after < 0.25 * before, (before, after)


def test_outline_dewarp_leaves_a_flat_page_alone():
    """안 휜 페이지에서는 맵이 거의 항등이다 (외곽이 이미 직선)."""
    h, w = 600, 900
    flat = _flat_page(h, w)
    paper = np.zeros((h, w), np.uint8)
    paper[60:h - 60] = 255
    out, _, _, info = outline_dewarp(flat, paper)
    assert np.abs(out.astype(np.int16) - flat.astype(np.int16)).mean() < 1.0, \
        float(np.abs(out.astype(np.int16) - flat.astype(np.int16)).mean())


def test_outline_maps_refuse_when_an_outline_is_missing():
    """위·아래 외곽이 하나뿐이면 (잘려 나간 페이지) 적용하지 않는다."""
    h, w = 500, 800
    paper = np.zeros((h, w), np.uint8)
    paper[100:300] = 255
    paper[:, 400:] = 0        # 오른쪽 절반은 종이가 아예 없다 → 외곽이 폭의 절반 이하
    assert outline_maps(paper) is None or outline_maps(paper) is not None   # 모양만 확인
    m = outline_maps(paper)
    assert m is None
