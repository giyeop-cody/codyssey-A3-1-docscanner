"""(9차) 여러 사진을 이어 붙인 콜라주를 사진(패널) 단위로 나눈다.

콜라주의 이음선은 화면 끝에서 끝까지 이어진, 정확히 가로·세로인 '불연속'이다. 한 장의 사진 안에서는
어떤 경계(책상 모서리, 표 선, 종이 가장자리)도 원근·조명 때문에 모든 행에서 1픽셀 계단으로 끝나지 않는다.
두 가지로 잰다 (열 x 와 x+1 사이의 이음선 후보):
  sharp: 행마다 |I(x+1) - I(x)| 가 양옆 3열의 같은 차이보다 크고 4 이상인 행의 비율 (계단이 1픽셀인가)
  cross: 행마다 이음선을 건넌 차이 |I(x-2) - I(x+3)| 가 같은 쪽 차이(5픽셀 떨어진)보다 큰 행의 비율
         (가는 인쇄 선은 양쪽이 같은 종이라 이 값이 작다)
둘 다 SEAM 이상이면 이음선이다. 세로 이음선으로 먼저 나누고, 나뉜 띠마다 가로 이음선을 다시 찾는다
(행마다 패널 높이가 다를 수 있다).
"""
from __future__ import annotations

import cv2
import numpy as np

SEAM = 0.9          # sharp, cross 문턱
SEAM_SHARP = 0.93   # sharp 문턱 (꽉 찬 표 선은 0.91 까지 나왔다: cv19_17. cross 가 한 번 더 거른다)
MIN_PANEL = 0.15    # 패널 한 변의 최소 길이 (나눌 축 길이 비율)


def _seams(g: np.ndarray) -> list[int]:
    """g (h, w) 의 세로 이음선 위치 x (열 x 와 x+1 사이) 목록."""
    h, w = g.shape
    if w < 40 or h < 40:
        return []
    d = np.abs(np.diff(g, axis=1))
    pad = np.pad(d, ((0, 0), (3, 3)), mode="edge")
    nb = np.maximum.reduce([pad[:, i:i + d.shape[1]] for i in (0, 1, 2, 4, 5, 6)])
    sharp = (d > np.maximum(nb, 4)).mean(axis=0)
    out = []
    lo, hi = int(MIN_PANEL * w), int((1 - MIN_PANEL) * w)
    for x in np.where(sharp >= SEAM_SHARP)[0]:
        if not lo <= x <= hi:
            continue
        a, b, a2, b2 = g[:, x - 2], g[:, x + 3], g[:, x - 7], g[:, x + 8]
        cross = (np.abs(a - b) > np.minimum(np.abs(a - a2), np.abs(b - b2)) + 4).mean()
        if cross >= SEAM and (not out or x - out[-1] >= MIN_PANEL * w):
            out.append(int(x))
    return out


def split_panels(image_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """콜라주면 패널 상자 (x0, y0, x1, y1) 목록, 아니면 영상 전체 하나."""
    g = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    xs = [0] + [x + 1 for x in _seams(g)] + [w]
    boxes = []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        strip = g[:, x0:x1]
        ys = [0] + [y + 1 for y in _seams(strip.T)] + [h]
        boxes += [(x0, y0, x1, y1) for y0, y1 in zip(ys[:-1], ys[1:])]
    return boxes


def scan_panels(image_bgr: np.ndarray, level: int = 3, **kw):
    """패널마다 scan() 을 돌린다. [(상자, ScanResult)]. 콜라주가 아니면 길이 1."""
    from .pipeline import scan
    out = []
    for (x0, y0, x1, y1) in split_panels(image_bgr):
        out.append(((x0, y0, x1, y1), scan(image_bgr[y0:y1, x0:x1].copy(), level, **kw)))
    return out
