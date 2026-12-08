"""문서 외곽의 '모양' 판단 (5차): 어느 종이 마스크를 믿을지 고르고, 외곽선이 왜 사각형이 아닌지 가린다.

1) 종이 마스크 가설 3개
   quad  : 고른 사각형 안쪽에서 시작한 GrabCut          (고른 면과 닮은 영역)
   bg    : 사진 테두리 띠를 배경으로 둔 GrabCut          (배경과 다른 것은 모두 종이)
   color : 고른 사각형 안 종이 색과의 색 거리 (Lab)      (종이 색과 같은 영역)
2) 가설 채점: 외곽선 점마다 바로 안쪽/바깥쪽 색 차이(ΔE)의 중앙값 = 그 경계가 실제 색 경계인가.
3) 고르기: 고른 사각형을 덮고 경계 대비가 기준 이상인 가설 중 가장 바깥(큰) 것.
   (표, 접힌 면 하나의 경계는 종이 안쪽 경계라 '더 바깥의 진짜 경계'에 진다.)
4) 외곽선 분석: 다각형으로 줄인 외곽선의 꼭짓점을 '화면 테두리 위'와 '화면 안'으로 나눈다.
   - 꼭짓점이 4개보다 많은데 남는 것이 화면 테두리 위에 있다 -> clipped (사각형인데 꼭짓점이 화면 밖)
   - 화면 안에 오목한 꼭짓점(깊은 홈)이 있다                 -> concave (접힘, 찢김, 손 가림)
   - 화면 안에 볼록한 꼭짓점이 4개보다 많다                  -> multi_corner (모서리 접힘, 둥근 모서리)
   - 화면 테두리를 대부분 따라간다                           -> fills_frame (문서가 화면 전체)
5) 유형에 맞춰 사각형을 만든다: 오목하면 볼록 껍질로 홈을 메우고, 화면 테두리 위의 점은 버린 뒤
   외곽선의 긴 직선 구간들로 4변을 고른다. 화면 밖 꼭짓점은 두 변의 교점으로 외삽되고,
   변 하나가 통째로 화면 밖이면 그 화면 테두리를 변으로 쓴다.
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np

from .geometry import order_points
from .region import background_paper_mask, quad_mask, refit_sides

FRAME_MARGIN = 0.006      # 화면 테두리에서 이 비율(긴 변 기준) 안의 점은 '테두리 위'
MIN_CONTRAST = 8.0        # 가설 경계의 국소 ΔE 중앙값 하한
MIN_COVER = 0.85          # 가설이 고른 사각형을 덮어야 하는 비율
MAX_FRAME_AREA = 0.92     # 가설 면적이 사진의 이 비율을 넘으면 '배경까지 먹은 것'
MIN_GROWTH = 1.15         # 사각형을 바꾸려면 가설이 고른 사각형보다 이만큼 커야 한다
MIN_QUAD_IOU = 0.85       # 새 사각형과 (홈을 메운) 마스크의 IoU 하한
DEEP_DEFECT = 0.025       # 오목한 홈 깊이 / 대각선 이 이상이면 concave
MIN_RING_PAPER = 0.25     # 넓힌 부분(가설 - 고른 사각형) 중 종이 색 픽셀 비율 하한
LEAK_SOLIDITY = 0.88      # 고른 사각형이 닿지 않던 화면 테두리에 새로 닿으면서 이보다 울퉁불퉁하면 '배경으로 샌 것'
SHRINK_MIN_EXCESS = 0.03  # (6차) 사각형 안 '종이 색이 아닌 덩어리'가 사각형의 이 비율 이상이고
SHRINK_MAX_DE = 6.0       #        그 색이 사각형 바로 바깥 배경과 이만큼 가까우면 -> 변이 배경으로 넘어갔다
SHRINK_MAX_OUT = 0.01     #        줄인 사각형은 원래 사각형 밖으로 이 비율 이상 나가면 안 된다
NOTCH_BG_DE = 12.0        # (6차) 홈 안 색이 바깥 배경과 이만큼 가까우면 '종이 모양의 홈'(접힘·찢김)
NOTCH_PAPER_D = 15.0      #        종이 색과 이만큼 가까우면 '마스크가 놓친 종이'(그림자, 주름)


# ------------------------------------------------------------------ 가설
def _fill_largest(m: np.ndarray, seed: np.ndarray | None = None) -> np.ndarray | None:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 1:
        return None
    if seed is not None:  # 시드와 가장 많이 겹치는 덩어리
        ov = np.bincount(lab[seed > 0].ravel(), minlength=n)
        ov[0] = 0
        k = int(np.argmax(ov)) if ov.max() > 0 else 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    else:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    one = (lab == k).astype(np.uint8)
    cs, _ = cv2.findContours(one, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(one)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out


def paper_reference(lab: np.ndarray, quad, l_weight: float = 0.35):
    """고른 사각형 안쪽(침식)에서 글자를 뺀 종이 픽셀의 Lab 중앙값과, 사진 전체의 종이 색 거리 d."""
    h, w = lab.shape[:2]
    qm = quad_mask(quad, (h, w))
    k = max(3, int(0.03 * max(h, w)) | 1)
    inner = cv2.erode(qm, np.ones((k, k), np.uint8)) > 0
    if inner.sum() < 500:
        return None, None, None
    L = lab[..., 0]
    paper = inner & (L >= np.percentile(L[inner], 40))  # 글자, 표 선 같은 어두운 픽셀 제외
    ref = np.median(lab[paper], 0)
    d = np.sqrt((l_weight * (L - ref[0])) ** 2 + (lab[..., 1] - ref[1]) ** 2 + (lab[..., 2] - ref[2]) ** 2)
    return d, paper, inner


def color_paper_mask(image_bgr: np.ndarray, quad, l_weight: float = 0.35) -> np.ndarray | None:
    """고른 사각형 안의 종이 색(글자 제외)을 기준으로, 색 거리가 가까운 연결 영역.

    d = sqrt((w_L * ΔL)^2 + Δa^2 + Δb^2), w_L < 1: 그림자는 주로 밝기를 바꾸므로 밝기 차이는 덜 센다.
    문턱 = 사진 전체 d 의 Otsu 값을 [종이 안 d 의 95% 분위 + 2, 30] 으로 자른 값.
    """
    h, w = image_bgr.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(image_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    d, paper, inner = paper_reference(lab, quad, l_weight)
    if d is None:
        return None
    d8 = np.clip(d * 4, 0, 255).astype(np.uint8)  # 0..64 ΔE -> 0..255
    otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = float(np.clip(otsu / 4, np.percentile(d[paper], 95) + 2, 30))
    m = (d < t).astype(np.uint8)
    kc = max(3, int(0.01 * max(h, w)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((kc, kc), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((kc, kc), np.uint8))
    return _fill_largest(m, inner.astype(np.uint8))


# ------------------------------------------------------------------ 채점
def _contour(mask: np.ndarray) -> np.ndarray | None:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    return max(cs, key=cv2.contourArea).reshape(-1, 2)


def _on_frame(pts: np.ndarray, shape, margin: float = FRAME_MARGIN) -> np.ndarray:
    h, w = shape[:2]
    m = max(3.0, margin * max(h, w))
    p = np.asarray(pts, np.float64)
    return (p[:, 0] <= m) | (p[:, 0] >= w - 1 - m) | (p[:, 1] <= m) | (p[:, 1] >= h - 1 - m)


def boundary_contrast(lab: np.ndarray, mask: np.ndarray, offset: float = 0.006, n: int = 400) -> dict:
    """외곽선(화면 테두리 제외) 점마다 법선 방향 안쪽/바깥쪽 색 차이. 전역 띠 평균과 달리
    경계 일부만 색 경계인 경우(그림자 후광, 다른 물체와 붙음)를 점 단위로 드러낸다."""
    h, w = mask.shape
    c = _contour(mask)
    if c is None or len(c) < 50:
        return {"median": 0.0, "frac": 0.0, "n": 0}
    keep = ~_on_frame(c, mask.shape)
    k = max(3.0, offset * max(h, w))
    s = 5
    idx = np.nonzero(keep)[0]
    if len(idx) < 20:
        return {"median": 0.0, "frac": 0.0, "n": 0}
    idx = idx[np.linspace(0, len(idx) - 1, min(n, len(idx))).astype(int)]
    t = c[(idx + s) % len(c)] - c[(idx - s) % len(c)]
    t = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    p = c[idx].astype(np.float64)
    a = np.clip(np.round(p + k * nrm), [0, 0], [w - 1, h - 1]).astype(int)
    b = np.clip(np.round(p - k * nrm), [0, 0], [w - 1, h - 1]).astype(int)
    ina = mask[a[:, 1], a[:, 0]] > 0
    inside = np.where(ina[:, None], a, b)
    outside = np.where(ina[:, None], b, a)
    de = np.linalg.norm(lab[inside[:, 1], inside[:, 0]] - lab[outside[:, 1], outside[:, 0]], axis=1)
    return {"median": float(np.median(de)), "frac": float((de > 10).mean()), "n": int(len(de))}


# ------------------------------------------------------------------ 외곽선 분석
def analyze_outline(mask: np.ndarray) -> dict:
    """외곽선 다각형의 꼭짓점을 '화면 테두리 위 / 화면 안 볼록 / 화면 안 오목'으로 센다."""
    h, w = mask.shape
    diag = float(np.hypot(h, w))
    c = _contour(mask)
    if c is None or len(c) < 20:
        return {"type": "none"}
    onf = _on_frame(c, mask.shape)
    m = max(3.0, FRAME_MARGIN * max(h, w))
    borders = {"top": c[:, 1] <= m, "bottom": c[:, 1] >= h - 1 - m,
               "left": c[:, 0] <= m, "right": c[:, 0] >= w - 1 - m}
    touched = [k for k, v in borders.items()
               if v.sum() >= 0.03 * (w if k in ("top", "bottom") else h)]
    peri = cv2.arcLength(c.reshape(-1, 1, 2).astype(np.int32), True)
    ap = cv2.approxPolyDP(c.reshape(-1, 1, 2).astype(np.int32), 0.015 * peri, True).reshape(-1, 2)
    area = float(cv2.contourArea(c.reshape(-1, 1, 2).astype(np.int32)))
    # 다각형 꼭짓점: 화면 위 / 볼록 / 오목
    v_on = _on_frame(ap, mask.shape)
    nv = len(ap)
    apf = ap.astype(np.float64)
    u = apf - np.roll(apf, 1, 0)
    v = np.roll(apf, -1, 0) - apf
    cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    sgn = np.sign(np.median(cross)) if nv else 1.0  # 볼록 다각형이 대부분이므로 다수 부호 = 볼록
    convex_in = int(((cross * sgn > 0) & ~v_on).sum())
    reflex_in = int(((cross * sgn < 0) & ~v_on).sum())
    # 볼록 껍질 대비 깊은 홈 (화면 테두리 위 점은 제외: 잘린 모서리는 홈이 아니다)
    hull_idx = cv2.convexHull(c.reshape(-1, 1, 2).astype(np.int32), returnPoints=False)
    deep = []
    try:
        dfs = cv2.convexityDefects(c.reshape(-1, 1, 2).astype(np.int32), hull_idx)
    except cv2.error:
        dfs = None
    if dfs is not None:
        for s_, e_, f_, d_ in dfs.reshape(-1, 4):
            if d_ / 256.0 >= DEEP_DEFECT * diag and not onf[f_]:
                deep.append([int(c[f_][0]), int(c[f_][1]), round(d_ / 256.0 / diag, 3)])
    hull_area = float(cv2.contourArea(cv2.convexHull(c.reshape(-1, 1, 2).astype(np.int32))))
    solidity = abs(area) / (hull_area + 1e-9)
    frame_frac = float(onf.mean())
    if frame_frac >= 0.5 or (len(touched) >= 3 and abs(area) >= 0.8 * h * w):
        kind = "fills_frame"
    elif deep:
        kind = "concave"
    elif touched:
        kind = "clipped"
    elif convex_in <= 4:
        kind = "quad"
    else:
        kind = "multi_corner"
    return {"type": kind, "touched": touched, "frame_frac": round(frame_frac, 3),
            "n_vertices": int(nv), "n_on_frame": int(v_on.sum()), "convex_in": convex_in,
            "reflex_in": reflex_in, "deep": deep, "solidity": round(solidity, 3),
            "polygon": ap.tolist()}


# ------------------------------------------------------------------ 사각형 구성
def _tls(pts: np.ndarray) -> np.ndarray:
    mu = pts.mean(0)
    _, v = np.linalg.eigh((pts - mu).T @ (pts - mu))
    d = v[:, 1]
    n = np.array([-d[1], d[0]])
    return np.array([n[0], n[1], -n @ mu])


def _meet(l1, l2):
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-9:
        return None
    return p[:2] / p[2]


def _dense_polygon(poly: np.ndarray, step: float = 2.0) -> np.ndarray:
    out = []
    for i in range(len(poly)):
        a, b = poly[i].astype(np.float64), poly[(i + 1) % len(poly)].astype(np.float64)
        k = max(1, int(np.linalg.norm(b - a) / step))
        out.append(a + (b - a) * np.linspace(0, 1, k, endpoint=False)[:, None])
    return np.concatenate(out)


def side_lines(curve: np.ndarray, shape, eps: float = 0.01) -> list[tuple[np.ndarray, float]]:
    """닫힌 외곽선을 직선 구간으로 나누고 (화면 테두리 구간 제외), 같은 직선 위 구간을 합친다.
    반환: [(동차 직선, 지지 길이)] 길이 내림차순."""
    h, w = shape[:2]
    diag = float(np.hypot(h, w))
    c = curve.reshape(-1, 1, 2).astype(np.float32)
    ap_idx = cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True).reshape(-1, 2)
    # 꼭짓점 위치를 외곽선 인덱스로 되찾는다
    vi = sorted({int(np.argmin(np.linalg.norm(curve - v, axis=1))) for v in ap_idx})
    if len(vi) < 3:
        return []
    onf = _on_frame(curve, shape)
    segs = []
    for j in range(len(vi)):
        a, b = vi[j], vi[(j + 1) % len(vi)]
        seg = curve[a:b + 1] if b > a else np.concatenate([curve[a:], curve[:b + 1]])
        segf = onf[a:b + 1] if b > a else np.concatenate([onf[a:], onf[:b + 1]])
        seg = seg[~segf]
        L = float(np.linalg.norm(seg[-1] - seg[0])) if len(seg) > 1 else 0.0
        if len(seg) < 8 or L < 0.04 * diag:
            continue
        # 구간 양끝 10% 는 모서리 둥글림이라 뺀다
        cut = max(1, len(seg) // 10)
        core = seg[cut:-cut] if len(seg) > 3 * cut else seg
        segs.append([_tls(core.astype(np.float64)), L])
    merged: list[list] = []
    for ln, L in sorted(segs, key=lambda t: -t[1]):
        n = ln[:2] / np.linalg.norm(ln[:2])
        for mm in merged:
            n2 = mm[0][:2] / np.linalg.norm(mm[0][:2])
            cosang = abs(float(n @ n2))
            off = abs(ln[2] / np.linalg.norm(ln[:2]) * np.sign(n @ n2) - mm[0][2] / np.linalg.norm(mm[0][:2]))
            if cosang > np.cos(np.radians(5)) and off < 0.015 * diag:
                mm[1] += L
                break
        else:
            merged.append([ln, L])
    return [(m_[0], m_[1]) for m_ in merged]


def _frame_lines(shape, touched) -> list[tuple[np.ndarray, float, str]]:
    h, w = shape[:2]
    lines = {"top": np.array([0.0, 1.0, 0.0]), "bottom": np.array([0.0, 1.0, -(h - 1.0)]),
             "left": np.array([1.0, 0.0, 0.0]), "right": np.array([1.0, 0.0, -(w - 1.0)])}
    return [(lines[k], 0.0, k) for k in touched]


def _clip_iou(quad, mask) -> float:
    qm = quad_mask(quad, mask.shape)
    return float((qm & mask).sum()) / (float((qm | mask).sum()) + 1e-9)


def classify_notches(lab: np.ndarray, mask: np.ndarray, deep, dref, k: int = 9) -> list[dict]:
    """외곽선의 깊은 홈마다 '홈 안이 무엇인가'로 원인을 가린다 (꼭짓점이 많은 이유 2: 화면 안).
    - occluder: 홈 안 색이 바깥 배경과도 종이와도 다르다 -> 손이나 물체가 종이를 가렸다 (아모달 완성 대상)
    - shape   : 홈 안 색이 바로 바깥 배경과 같다         -> 종이 자체가 그 모양 (접힘, 찢김, 말림)
    - paper   : 홈 안 색이 종이 색이다                   -> 마스크가 종이를 놓쳤다 (그림자, 주름)
    어느 경우든 사각형은 볼록 껍질 위 직선으로 만든다(가려지거나 접힌 변을 직선으로 이어 붙임). 판정은 기록용이다."""
    if not deep:
        return []
    c = _contour(mask)
    hull = cv2.convexHull(c.reshape(-1, 1, 2).astype(np.int32))
    hm = np.zeros_like(mask)
    cv2.fillPoly(hm, [hull.reshape(-1, 2)], 1)
    notch = ((hm > 0) & (mask == 0)).astype(np.uint8)
    n, lab_cc = cv2.connectedComponents(notch, 8)
    ker = np.ones((k, k), np.uint8)
    outer = (cv2.dilate(hm, ker) > 0) & (hm == 0)  # 껍질 바로 바깥 = 배경 표본
    bg = np.median(lab[outer], 0) if outer.sum() > 50 else None
    res = []
    for x, y, depth in deep:
        # 홈의 가장 깊은 점 근처 홈 성분
        y0, x0 = int(np.clip(y, 0, mask.shape[0] - 1)), int(np.clip(x, 0, mask.shape[1] - 1))
        win = lab_cc[max(0, y0 - k):y0 + k + 1, max(0, x0 - k):x0 + k + 1]
        ids = win[win > 0]
        if len(ids) == 0:
            res.append({"at": [x, y], "depth": depth, "kind": "unknown"})
            continue
        comp = lab_cc == np.bincount(ids).argmax()
        inner = comp & (cv2.erode(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        px = lab[inner if inner.sum() > 20 else comp]
        med = np.median(px, 0)
        d_bg = float(np.linalg.norm(med - bg)) if bg is not None else 1e9
        d_paper = float(np.median(dref[comp])) if dref is not None else 1e9
        if d_paper < NOTCH_PAPER_D:
            kind = "paper"
        elif d_bg < NOTCH_BG_DE:
            kind = "shape"
        else:
            kind = "occluder"
        res.append({"at": [x, y], "depth": depth, "kind": kind, "d_bg": round(d_bg, 1), "d_paper": round(d_paper, 1),
                    "area": int(comp.sum())})
    return res


def quad_from_shape(mask: np.ndarray, info: dict, max_lines: int = 7):
    """외곽선의 긴 직선 구간(+닿은 화면 테두리)에서 4변을 골라 사각형을 만든다.
    오목한 외곽(접힘, 가림)은 볼록 껍질로 홈을 메운 뒤 고른다. 반환: (사각형, 쓴 마스크, IoU, 화면 테두리 변 이름들)"""
    h, w = mask.shape
    c = _contour(mask)
    if c is None:
        return None, mask, 0.0, []
    target = mask
    curve = c.astype(np.float64)
    if info.get("type") in ("concave", "multi_corner") or info.get("deep"):
        hull = cv2.convexHull(c.reshape(-1, 1, 2).astype(np.int32)).reshape(-1, 2)
        curve = _dense_polygon(hull)
        target = np.zeros_like(mask)
        cv2.fillPoly(target, [hull.astype(np.int32)], 1)
    lines = [(ln, L, "") for ln, L in side_lines(curve, mask.shape)[:max_lines]]
    lines += _frame_lines(mask.shape, info.get("touched", []))
    if len(lines) < 4:
        return None, target, 0.0, []
    best, best_s, best_fr = None, -1.0, []
    diag = float(np.hypot(h, w))
    for combo in itertools.combinations(range(len(lines)), 4):
        L4 = [lines[i] for i in combo]
        # 방향으로 두 쌍으로 나눈다: 서로 가장 평행한 짝을 맞은편 변으로
        dirs = [l[0][:2] / np.linalg.norm(l[0][:2]) for l in L4]
        pairs = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
        pi = max(pairs, key=lambda pp: abs(dirs[pp[0][0]] @ dirs[pp[0][1]]) + abs(dirs[pp[1][0]] @ dirs[pp[1][1]]))
        (a, b), (cc, d) = pi
        if abs(dirs[a] @ dirs[b]) < np.cos(np.radians(35)) or abs(dirs[cc] @ dirs[d]) < np.cos(np.radians(35)):
            continue
        order = [L4[a][0], L4[cc][0], L4[b][0], L4[d][0]]
        pts = [_meet(order[i], order[(i + 1) % 4]) for i in range(4)]
        if any(p is None for p in pts):
            continue
        P = np.array(pts)
        if np.any(np.abs(P) > 3 * diag):
            continue
        q = order_points(P)
        if not cv2.isContourConvex(q.reshape(-1, 1, 2).astype(np.float32)):
            continue
        iou = _clip_iou(q, target)
        # 같은 IoU 면 화면 테두리보다 실제 외곽선 직선을 쓴 쪽, 지지 길이가 긴 쪽
        s = iou + 1e-4 * sum(l[1] for l in L4) / diag - 0.005 * sum(1 for l in L4 if l[2])
        if s > best_s:
            best, best_s, best_fr = q, s, [l[2] for l in L4 if l[2]]
    if best is None:
        return None, target, 0.0, []
    tc = _contour(target)
    pts = tc[~_on_frame(tc, mask.shape)].astype(np.float64) if tc is not None else np.zeros((0, 2))
    if len(pts) > 40:
        r = refit_sides(pts, best, bands=(6.0, 3.0), min_pts=25)
        if r is not None and _clip_iou(r, target) >= _clip_iou(best, target) - 0.005:
            best = r
    return order_points(best), target, _clip_iou(best, target), best_fr


def shrink_check(image_bgr: np.ndarray, lab: np.ndarray, quad, cmask: np.ndarray | None):
    """넓히기의 반대: 사각형 한쪽 변이 배경 물체까지 넘어간 경우 (d06: 위쪽 변이 옆 기기의 모서리를 탐).
    사각형 안에서 종이 색 마스크가 덮지 않는 가장 큰 덩어리가 (1) 충분히 크고 (2) 사각형 바로 바깥 배경과 같은 색이면,
    (종이 색 마스크 ∩ 사각형) 으로 사각형을 다시 만든다. 그림이나 색 면(d08, 원근 p18)은 바깥 배경과 색이 달라 걸리지 않는다."""
    if cmask is None:
        return None, {"reason": "no_color_mask"}
    h, w = cmask.shape
    qm = quad_mask(quad, (h, w))
    ex = ((qm > 0) & (cmask == 0)).astype(np.uint8)
    ex = cv2.morphologyEx(ex, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(ex, 8)
    if n <= 1:
        return None, {"reason": "no_excess"}
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    comp = cc == i
    frac = float(comp.sum()) / float(qm.sum())
    outside = (cv2.dilate(qm, np.ones((15, 15), np.uint8)) > 0) & (qm == 0)
    near = outside & (cv2.dilate(comp.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)
    info = {"excess": round(frac, 3)}
    if frac < SHRINK_MIN_EXCESS or near.sum() < 30:
        info["reason"] = "excess_small"
        return None, info
    de = float(np.linalg.norm(np.median(lab[comp], 0) - np.median(lab[near], 0)))
    info["excess_de_to_outside"] = round(de, 1)
    if de > SHRINK_MAX_DE:
        info["reason"] = "excess_is_content"   # 종이 위 그림·색 면
        return None, info
    m = (cmask & qm).astype(np.uint8)
    a = analyze_outline(m)
    q2, target, iou, _ = quad_from_shape(m, a)
    if q2 is None or iou < MIN_QUAD_IOU:
        info["reason"] = "outline_not_quad_like"
        return None, info
    q2m = quad_mask(q2, (h, w))
    out = float((q2m & (qm == 0)).sum()) / (float(q2m.sum()) + 1e-9)
    info.update(quad_iou=round(iou, 3), out_of_quad=round(out, 3))
    if out > SHRINK_MAX_OUT:
        info["reason"] = "not_a_shrink"        # 줄이기는 원래 사각형 안에서만 (d14)
        return None, info
    info["reason"] = "shrunk"
    return q2, info


# ------------------------------------------------------------------ 전체
def resolve(image_bgr: np.ndarray, quad, quad_mask_hyp: np.ndarray | None = None,
            use=("quad", "bg", "color")) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    """고른 사각형(작업 좌표)을 받아 마스크 가설을 고르고 외곽 유형을 판정한다.
    사각형을 바꿔야 하면 (새 사각형, 고른 마스크, 정보), 아니면 (None, 고른 마스크 또는 None, 정보)."""
    from .region import grabcut_paper_mask
    h, w = image_bgr.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(image_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    qm = quad_mask(quad, (h, w))
    qa = float(qm.sum()) + 1e-9
    hyps = {}
    if "quad" in use:
        hyps["quad"] = quad_mask_hyp if quad_mask_hyp is not None else grabcut_paper_mask(image_bgr, quad)
    if "bg" in use:
        hyps["bg"] = background_paper_mask(image_bgr)
    if "color" in use:
        hyps["color"] = color_paper_mask(image_bgr, quad)
    dref, _, _ = paper_reference(lab, quad)
    q_touch = set(analyze_outline(qm)["touched"])
    grown_excl = cv2.dilate(qm, np.ones((7, 7), np.uint8)) == 0
    rows = {}
    for name, m in hyps.items():
        if m is None:
            rows[name] = {"ok": False, "why": "none"}
            continue
        m = (m > 0).astype(np.uint8)
        hyps[name] = m
        area = float(m.sum())
        bc = boundary_contrast(lab, m)
        r = {"cover": round(float((qm & m).sum()) / qa, 3), "growth": round(area / qa, 3),
             "frame": round(area / (h * w), 3), "contrast": round(bc["median"], 1), "frac": round(bc["frac"], 2)}
        why = ""
        if r["cover"] < MIN_COVER:
            why = "not_covering_quad"
        elif r["frame"] > MAX_FRAME_AREA:
            why = "eats_background"
        elif bc["n"] > 0 and bc["median"] < MIN_CONTRAST:
            why = "boundary_not_color_edge"
        elif r["growth"] >= MIN_GROWTH:
            # 넓히는 가설만 추가로 본다: (1) 넓힌 부분이 종이처럼 보이는가 (2) 배경으로 새지 않았는가
            ring = (m > 0) & grown_excl
            rp = float((dref[ring] < 15).mean()) if dref is not None and ring.any() else 0.0
            a = analyze_outline(m)
            new_touch = sorted(set(a["touched"]) - q_touch)
            r.update(ring_paper=round(rp, 2), new_touch=new_touch, solidity=a.get("solidity"))
            if rp < MIN_RING_PAPER:
                why = "grown_part_not_paper"      # 액자 틀, 다른 물체, 그림자 (추가 p09~p11, p20)
            elif new_touch and a.get("solidity", 1.0) < LEAK_SOLIDITY:
                why = "leaks_to_frame"            # 같은 색 배경으로 샘 (07 흰 대리석)
        r["ok"], r["why"] = not why, why
        rows[name] = r
    info = {"hyps": rows}
    ok = [n for n in hyps if rows[n].get("ok")]
    if not ok:
        info.update(chosen=None, changed=False, reason="no_plausible_mask")
        return None, None, info
    chosen = max(ok, key=lambda n: rows[n]["growth"])
    m = hyps[chosen]
    shp = analyze_outline(m)
    info["chosen"] = chosen
    info["shape"] = {k: v for k, v in shp.items() if k != "polygon"}
    info["polygon"] = shp.get("polygon")
    notches = classify_notches(lab, m, shp.get("deep"), dref)
    info["notches"] = notches
    if notches:
        kinds = {x["kind"] for x in notches}
        info["shape"]["cause"] = ("occluded" if "occluder" in kinds else "folded_or_torn" if "shape" in kinds
                                  else "mask_missed_paper")
    q2, target, iou, frame_sides = quad_from_shape(m, shp)
    info.update(quad_iou=round(iou, 3), frame_sides=frame_sides)
    if rows[chosen]["growth"] < MIN_GROWTH:
        q3, sinfo = shrink_check(image_bgr, lab, quad, hyps.get("color"))
        info["shrink"] = sinfo
        if q3 is not None:
            info.update(changed=True, reason="shrink:color")
            return q3, (hyps["color"] & quad_mask(quad, (h, w))).astype(np.uint8), info
        info.update(changed=False, reason="quad_already_matches_paper")
        return None, m, info
    if q2 is None or iou < MIN_QUAD_IOU:
        info.update(changed=False, reason="outline_not_quad_like")
        return None, m, info
    info.update(changed=True, reason=f"{chosen}:{shp['type']}")
    return q2, target, info
