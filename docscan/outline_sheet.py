"""(13차) 종이 외곽선의 곡률로 펴기: 텍스트 줄 없이도 되는 원통 곡면 모델.

페이지를 '가로 방향으로만 휜 종이'(일반 원통면, generalized cylindrical surface)로 본다. 원근 보정된
영상에서 종이의 위·아래 외곽선은 종이가 평평하면 수평 직선이고, 휘어 있으면 그 곡률만큼 굽는다.
위·아래 외곽선의 처짐 d_top(x), d_bot(x) 을 세로로 잇으면 모선이 가로인 원통면의 세로 변위장이 된다.

    v(x, y) = d_top(x) (1 - t) + d_bot(x) t,   t = (y - y_top(x)) / (y_bot(x) - y_top(x))

가로 방향은 종이가 휜 만큼 눌려 보이므로 외곽선의 기울기로 호 길이를 적분해 되돌린다.

    X(x) = ∫ sqrt(1 + (∂v/∂x)^2) dx  (페이지 세로로 평균)

글자 줄 기반(dewarp.surface_dewarp_maps, cubic_sheet)과 다른 점:
  * 글자가 없어도 된다. 그림·표·도표만 있는 페이지, 여백이 넓은 페이지에도 외곽만 있으면 적용된다.
  * 모델이 외곽 2개뿐이라 국소적인 물결·접힘은 못 따른다. 대신 글자 줄이 적을 때 튀지 않는다.
  * 외곽이 화면 밖으로 잘려 나가면(위나 아래가 보이지 않으면) 쓸 수 없다.

참고: Kim·Koo·Cho, "Document dewarping via text-line based optimization", Pattern Recognition 48(11), 2015
(서울대. 원통면 + 카메라 회전을 세우고 글자 줄·글자 블록의 이산점으로 비용을 최소화), 그 뒤를 잇는
Kil·Seo·Koo·Cho, ICDAR 2017 (글자 줄에 선분을 더함). 여기서는 같은 원통면 모델을 글자 대신
종이 외곽의 곡률로 맞춘다.
"""
from __future__ import annotations

import cv2
import numpy as np

from .dewarp import fit_line_poly, paper_outlines
from .geometry import IMAGE_INTERP

OUTLINE_MIN_SPAN = 0.5   # 위(아래) 외곽선이 폭의 이 비율 이상 이어져야 쓴다
DEV_MAX = 0.12           # 처짐이 높이의 이 비율을 넘으면 외곽이 아니라 다른 것이다 (접힘·배경)
SMOOTH = 0.006           # 처짐 곡선을 부드럽게 하는 시그마 (긴 변 비율)


def _curve(xs: np.ndarray, ys: np.ndarray, w: int, deg: int = 1) -> tuple[np.ndarray, np.ndarray, float]:
    """외곽선 한쪽을 직선에 맞추고, 균일한 x 격자 위의 처짐 d(x) 와 직선식을 돌려준다."""
    coef, keep = fit_line_poly(xs, ys, deg)
    x0, x1 = xs[keep].min(), xs[keep].max()
    grid = np.arange(0, w, 4, dtype=np.float64)
    inside = (grid >= x0) & (grid <= x1)
    d = np.zeros_like(grid)
    d[inside] = np.interp(grid[inside], xs[keep], ys[keep]) - np.polyval(coef, grid[inside])
    # 구간 밖은 끝 기울기를 유지한다 (밖으로 갈수록 발산하는 다항식을 쓰지 않는다)
    if inside.any():
        lo, hi = grid[inside][0], grid[inside][-1]
        d[grid < lo] = np.interp(grid[grid < lo], [lo - 1, lo], [d[inside][0], d[inside][0]])
        d[grid > hi] = d[inside][-1]
    return grid, d, float((x1 - x0) / w)


def _arc_scale(grid: np.ndarray, d: np.ndarray) -> np.ndarray:
    """처짐의 기울기로 가로 눌림을 되돌리는 1차원 축척. X(x) = ∫ sqrt(1 + d'^2) 를 [0, W] 로 정규화."""
    slope = np.gradient(d, grid)
    s = np.sqrt(1.0 + slope ** 2)
    arc = np.concatenate([[0.0], np.cumsum((s[1:] + s[:-1]) * 0.5 * np.diff(grid))])
    if arc[-1] <= 0:
        return grid.copy()
    return (arc - arc[0]) * (grid[-1] - grid[0]) / (arc[-1] - arc[0]) + grid[0]


def _outline_columns(paper: np.ndarray, inphoto: np.ndarray | None, step: int):
    """열마다 종이의 첫(위)·마지막(아래) 픽셀. 화면 위·아래 끝에 닿은 열은 잘려 나간 것이므로 뺀다."""
    h, w = paper.shape[:2]
    out = []
    for which in ("top", "bottom"):
        xs, ys = [], []
        for x in range(0, w, step):
            col = np.flatnonzero(paper[:, x] > 0)
            if not len(col):
                continue
            y = int(col[0] if which == "top" else col[-1])
            if y <= 1 or y >= h - 2:          # 종이가 화면 밖으로 나가 외곽이 보이지 않는 열
                continue
            q = y + (2 if which == "top" else -2)
            if inphoto is not None and not (0 <= q < h and inphoto[q, x] > 0):
                continue
            xs.append(x); ys.append(y + (-0.5 if which == "top" else 0.5))
        if len(xs) < 8:
            out.append(None); continue
        xs = np.array(xs, float); ys = np.array(ys, float)
        coef, keep = fit_line_poly(xs, ys, 1)
        r = ys - np.polyval(coef, xs)
        mad = np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-6
        good = keep & (np.abs(r - np.median(r[keep])) < 4 * 1.4826 * mad)
        if good.sum() < 8 or (xs[good].max() - xs[good].min()) < OUTLINE_MIN_SPAN * w:
            out.append(None); continue
        out.append((xs[good], ys[good]))
    return out[0], out[1]


def outline_dev(paper: np.ndarray) -> float:
    """위·아래 외곽선의 처짐의 최댓값 (외곽이 직선이면 0 에 가깝다). 외곽이 없으면 -1."""
    top, bot = _outline_columns(paper, None, 6)
    if top is None or bot is None:
        return -1.0
    h = paper.shape[0]
    out = 0.0
    for xs, ys in (top, bot):
        coef, keep = fit_line_poly(xs, ys, 1)
        out = max(out, float(np.abs(ys[keep] - np.polyval(coef, xs[keep])).max()))
    return out / max(h, 1)


def outline_maps(paper: np.ndarray, inphoto: np.ndarray | None = None, step: int = 6) -> dict | None:
    """종이 위·아래 외곽선의 곡률로 만든 펴기 맵. 외곽이 부족하면 None.

    돌려주는 것: mx, my (cv2.remap 용, 원본 좌표), info(dict). 맵은 '출력 (u, v) → 입력 (x, y)' 이다.
    """
    h, w = paper.shape[:2]
    top, bot = _outline_columns(paper, inphoto, step)
    if top is None or bot is None:
        return None
    xs_t, ys_t = top
    xs_b, ys_b = bot
    if (xs_t.max() - xs_t.min()) < OUTLINE_MIN_SPAN * w or (xs_b.max() - xs_b.min()) < OUTLINE_MIN_SPAN * w:
        return None
    grid, d_top, span_t = _curve(xs_t, ys_t, w)
    _, d_bot, _ = _curve(xs_b, ys_b, w)
    if max(np.abs(d_top).max(), np.abs(d_bot).max()) > DEV_MAX * h:
        return None
    sig = max(1.0, SMOOTH * max(h, w) / 4.0)          # 격자 간격 4px 기준
    d_top = cv2.GaussianBlur(d_top.reshape(1, -1), (0, 0), sig).ravel()
    d_bot = cv2.GaussianBlur(d_bot.reshape(1, -1), (0, 0), sig).ravel()
    # 열마다 위·아래 외곽의 위치 (곡선) 와 처짐. y_top(x), y_bot(x) 는 직선 + 처짐이다.
    coef_t, keep_t = fit_line_poly(xs_t, ys_t, 1)
    coef_b, keep_b = fit_line_poly(xs_b, ys_b, 1)
    y_top = np.polyval(coef_t, grid) + d_top
    y_bot = np.polyval(coef_b, grid) + d_bot
    span = np.maximum(y_bot - y_top, 1.0)
    # 원통 변위장: v = d_top + (d_bot - d_top) * t,  t = (y - y_top) / span
    #   => v = A(x) + B(x) y,  A = d_top - (d_bot - d_top) y_top / span,  B = (d_bot - d_top) / span
    A = d_top - (d_bot - d_top) * y_top / span
    B = (d_bot - d_top) / span
    arc = _arc_scale(grid, 0.5 * (d_top + d_bot))
    info = {"d_top": float(np.abs(d_top).max()), "d_bot": float(np.abs(d_bot).max()),
            "span_top": span_t, "arc": float(arc[-1] - arc[0] - (grid[-1] - grid[0])),
            "n_top": int(len(xs_t)), "n_bot": int(len(xs_b))}
    # 역맵: 출력 (u, v) → 입력 (x, y).  X = arc(x) 는 단조증가이므로 보간으로 거꾸로 찾는다.
    mx = np.zeros((h, w), np.float32)
    my = np.zeros((h, w), np.float32)
    u = np.arange(w, dtype=np.float64)
    x_of_u = np.interp(u, arc, grid)
    mx[:] = x_of_u[None, :]
    A_u = np.interp(x_of_u, grid, A)
    B_u = np.interp(x_of_u, grid, B)
    for j in range(h):
        # Y = y + v(x, Y) = y + A + B·Y  →  Y(1 - B) = y + A  →  Y = (y + A) / (1 - B)
        my[j] = ((j + A_u) / np.maximum(1.0 - B_u, 1e-3)).astype(np.float32)
    return {"mx": mx, "my": my, "info": info}


def outline_dewarp(img: np.ndarray, paper: np.ndarray, inphoto: np.ndarray | None = None,
                   step: int = 6, interp=IMAGE_INTERP) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict]:
    """외곽 곡률로 편다. (편 영상, 편 종이 마스크, 편 사진 내부 마스크, 정보)"""
    m = outline_maps(paper, inphoto, step)
    if m is None:
        return img, paper, inphoto, {"applied": False, "reason": "no outlines"}
    out = cv2.remap(img, m["mx"], m["my"], interp, borderMode=cv2.BORDER_REPLICATE)
    p2 = cv2.remap(paper, m["mx"], m["my"], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    i2 = None if inphoto is None else cv2.remap(inphoto, m["mx"], m["my"], cv2.INTER_NEAREST,
                                                borderMode=cv2.BORDER_CONSTANT)
    info = dict(m["info"])
    info["applied"] = True
    return out, p2, i2, info
