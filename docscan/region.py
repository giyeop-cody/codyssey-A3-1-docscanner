"""Level 1 영역 증거: 그림자에 덜 민감한 특징 위 GrabCut 종이 마스크, 마스크 -> 사각형, 변 재적합.

직선 후보만으로는 그림자 안에 묻힌 변(13, 18)이나 순위가 밀린 변(03)이 조합에 들어가지 못한다.
그래서 '어느 픽셀이 종이인가'를 영역으로 한 번 더 묻는다.

특징 공간 (GrabCut 입력 3채널)
  ch0 = 배경 나누기로 평탄화한 L   (그림자로 어두워진 종이를 다시 밝게)
  ch1 = g * (a - 128) + 128         (g = detect.REGION_GAINS, 기본 1)
  ch2 = g * (b - 128) + 128
처음에는 '그림자는 밝기만 바꾼다'고 보고 g = 4 로 증폭했지만, 실제 그림자는 하늘광 때문에 푸른 빛을 띠어
그림자 속 종이의 색도도 바뀐다. 증폭하면 그 차이가 커져 그림자 속 종이가 배경이 됐다 (13).
GrabCut 은 이 공간에서 전경/배경 색 분포(GMM 5개씩)를 추정하고 그래프 컷으로 경계를 정한다.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import order_points, polygon_area
from .preprocess import flatten_divide


def shadow_invariant(image_bgr: np.ndarray, chroma_gain: float = 1.0) -> np.ndarray:
    lab = cv2.cvtColor(cv2.GaussianBlur(image_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB)
    flat = flatten_divide(lab[..., 0], 0.05)
    a = np.clip((lab[..., 1].astype(np.float32) - 128) * chroma_gain + 128, 0, 255).astype(np.uint8)
    b = np.clip((lab[..., 2].astype(np.float32) - 128) * chroma_gain + 128, 0, 255).astype(np.uint8)
    return cv2.merge([flat, a, b])


def quad_mask(quad, shape) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(quad)).astype(np.int32)], 1)
    return m


def grabcut_paper_mask(image_bgr: np.ndarray, init_quad, erode_ratio: float = 0.025,
                       iters: int = 5, feat: np.ndarray | None = None, scale: float = 0.5) -> np.ndarray | None:
    """init_quad 안쪽(침식)을 '아마 전경', 나머지를 '아마 배경'으로 두고 GrabCut 을 돌린다.

    둘 다 '아마'로 두므로 GrabCut 이 경계를 안팎 어느 쪽으로든 옮길 수 있다.
    (13: 그림자 선을 윗변으로 잡은 사각형에서 시작해도 그림자 안 종이까지 전경으로 넓어진다.)
    """
    H, W = image_bgr.shape[:2]
    feat = shadow_invariant(image_bgr) if feat is None else feat
    if scale != 1.0:  # 속도: GrabCut 은 절반 해상도에서 돌리고 마스크를 원래 크기로 되돌린다.
        feat = cv2.resize(feat, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
        init_quad = np.asarray(init_quad, np.float64) * scale
    h, w = feat.shape[:2]
    qm = quad_mask(init_quad, (h, w))
    k = max(3, int(erode_ratio * max(h, w)) | 1)
    inner = cv2.erode(qm, np.ones((k, k), np.uint8))
    if inner.sum() < 0.02 * h * w or inner.sum() > 0.97 * h * w:
        return None
    mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    mask[inner > 0] = cv2.GC_PR_FGD
    bgm, fgm = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(feat, mask, None, bgm, fgm, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    m = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    # 가장 큰 덩어리만 남기고 구멍(글자, 표)을 메운다.
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == big).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cs, -1, 1, -1)
    if scale != 1.0:
        filled = cv2.resize(filled, (W, H), interpolation=cv2.INTER_NEAREST)
    return filled


def _line_through(pts: np.ndarray) -> np.ndarray:
    mu = pts.mean(0)
    c = pts - mu
    w, v = np.linalg.eigh(c.T @ c)  # 2x2 공분산의 주축 = 총최소제곱 직선 방향 (n x 2 SVD 와 같고 빠르다)
    d = v[:, 1]
    n = np.array([-d[1], d[0]])
    return np.array([n[0], n[1], -n @ mu])


def _corners_from_lines(lines) -> np.ndarray | None:
    out = []
    for i in range(4):
        p = np.cross(lines[i - 1], lines[i])
        if abs(p[2]) < 1e-9:
            return None
        out.append(p[:2] / p[2])
    return np.array(out)


def mask_boundary_points(mask: np.ndarray, frame_margin: int = 3) -> np.ndarray:
    """마스크 외곽선 중 화면 테두리에 붙은 점을 뺀 것 (테두리는 종이의 변이 아니라 사진의 끝)."""
    h, w = mask.shape
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.zeros((0, 2))
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    m = frame_margin
    keep = (c[:, 0] > m) & (c[:, 0] < w - 1 - m) & (c[:, 1] > m) & (c[:, 1] < h - 1 - m)
    return c[keep]


def quads_from_mask(mask: np.ndarray, max_quads: int = 6) -> list[np.ndarray]:
    """마스크 외곽선(화면 테두리 제외)에 직선 4개를 맞춘다.

    1) 외곽선 점으로 Hough 직선 -> 방향 2-군집 -> 4교점 조합 (detect.lines_to_quads 와 같은 방식)
    2) 조합마다 '화면 안으로 자른 사각형'과 마스크의 IoU 로 순위를 매긴다.
    화면 밖 꼭짓점은 교점으로 자연스럽게 외삽된다.
    """
    from .detect import _dedupe_lines, _normalize_line, lines_to_quads  # 순환 import 방지

    h, w = mask.shape
    pts = mask_boundary_points(mask)
    if len(pts) < 40:
        return []
    canvas = np.zeros((h, w), np.uint8)
    canvas[pts[:, 1].astype(int), pts[:, 0].astype(int)] = 255
    lines = cv2.HoughLines(canvas, 1, np.pi / 180, max(20, int(0.05 * min(h, w))))
    if lines is None or len(lines) < 4:
        return []
    raw = [_normalize_line(r, t) for r, t in lines[:300, 0]]
    kept, _ = _dedupe_lines(raw, mask.shape, ang_tol=5.0, rho_tol=0.02)
    cands = lines_to_quads(kept[:12], mask.shape, per_group=6, tag="grabcut")
    scored = []
    for c in cands:
        q = c.quad
        if polygon_area(q) < 0.05 * h * w:
            continue
        qm = quad_mask(q, (h, w))
        inter = float((qm & mask).sum())
        union = float((qm | mask).sum()) + 1e-9
        scored.append((inter / union, q))
    scored.sort(key=lambda t: -t[0])
    out = []
    for _, q in scored[:max_quads]:
        # 각 변을 마스크 외곽선 점에 다시 맞춘다 (Hough 1도 양자화 오차 제거).
        r = refit_sides(pts, q, bands=(10.0, 5.0, 3.0), min_pts=25)
        out.append(r if r is not None else q)
    return out


def refit_sides(pts: np.ndarray, quad, bands=(8.0, 4.0, 2.5), min_pts: int = 30,
                t_range=(0.06, 0.94)) -> np.ndarray | None:
    """각 변 주변 밴드 안의 점들로 직선을 총최소제곱으로 다시 맞추고 이웃 직선의 교점을 꼭짓점으로 삼는다.

    점이 모자란 변(화면 밖, 엣지 없음)은 원래 직선을 유지한다.
    """
    q = order_points(np.asarray(quad, dtype=np.float64)).astype(np.float64)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        L = np.linalg.norm(b - a)
        if L < 1:
            return None
        d = (b - a) / L
        n = np.array([-d[1], d[0]])
        line = np.array([n[0], n[1], -n @ a])
        for band in bands:
            nn = line[:2] / np.linalg.norm(line[:2])
            dist = pts @ nn + line[2] / np.linalg.norm(line[:2])
            t = (pts - a) @ d / L
            sel = pts[(np.abs(dist) <= band) & (t > t_range[0]) & (t < t_range[1])]
            if len(sel) < min_pts:
                break
            line = _line_through(sel)
        lines.append(line)
    c = _corners_from_lines(lines)
    if c is None or not np.all(np.isfinite(c)):
        return None
    return order_points(c)


def background_paper_mask(image_bgr: np.ndarray, ring: float = 0.03, iters: int = 5, scale: float = 0.5):
    """반대 방향의 분할: 사진 테두리 띠를 '확실한 배경', 나머지를 '아마 종이'로 두고 GrabCut.

    quad 에서 시작하는 grabcut_paper_mask 는 '고른 면과 닮은 것'만 종이로 본다. 그래서 색이 다른 면으로
    접힌 전단지나, 표 바깥의 흰 여백은 배경이 된다. 이 마스크는 '배경과 다른 것은 모두 종이'로 보므로
    여러 면을 하나로 잡는다. 종이가 사진 테두리에 걸리면 그 부분은 배경으로 시작하므로 작아질 수 있다.
    """
    H, W = image_bgr.shape[:2]
    feat = shadow_invariant(image_bgr)
    f = cv2.resize(feat, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
    h, w = f.shape[:2]
    r = max(3, int(ring * max(h, w)))
    m = np.full((h, w), cv2.GC_PR_FGD, np.uint8)
    m[:r, :] = cv2.GC_BGD
    m[-r:, :] = cv2.GC_BGD
    m[:, :r] = cv2.GC_BGD
    m[:, -r:] = cv2.GC_BGD
    # (테두리 색과 가까운 픽셀을 '아마 배경'으로 시작하는 변형도 시험했지만, 흰 배경 위 흰 종이(d04)나
    #  종이 옆 노트(03)에서 더 나빠져 쓰지 않는다.)
    bgm, fgm = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(f, m, None, bgm, fgm, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fg = (lab == big).astype(np.uint8)
    cs, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(fg)
    cv2.drawContours(out, cs, -1, 1, -1)
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_NEAREST)


def quad_from_outline(mask: np.ndarray):
    """접힌 종이처럼 외곽이 사각형이 아닐 때: 볼록 껍질을 4점으로 줄인다 (eps 를 키워 가며)."""
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.12, 23):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return order_points(ap.reshape(4, 2).astype(np.float64))
        if len(ap) < 4:
            break
    return None


def ring_contrast(image_bgr: np.ndarray, mask: np.ndarray, k: int = 9) -> float | None:
    """마스크 경계 바로 안쪽 띠와 바깥 띠의 Lab 중앙값 차이 (ΔE). 진짜 종이 외곽이면 크다."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ker = np.ones((k, k), np.uint8)
    m = (mask > 0).astype(np.uint8)
    inner = (m > 0) & (cv2.erode(m, ker) == 0)
    outer = (cv2.dilate(m, ker) > 0) & (m == 0)
    fr = np.zeros(m.shape, bool)
    fr[4:-4, 4:-4] = True
    inner &= fr
    outer &= fr
    if inner.sum() < 50 or outer.sum() < 50:
        return None
    return float(np.linalg.norm(np.median(lab[inner], 0) - np.median(lab[outer], 0)))


def expand_to_paper(image_bgr: np.ndarray, quad, min_growth: float = 1.2, min_cover: float = 0.9,
                    max_frame: float = 0.9, min_iou: float = 0.85, min_ring_de: float = 8.0):
    """고른 사각형이 종이의 일부(표, 접힌 면 하나)인지 보고, 그렇다면 종이 전체 사각형으로 넓힌다.

    조건: 배경 기준 마스크가 (1) 고른 사각형의 min_cover 이상을 덮고, (2) 사각형보다 min_growth 배 이상 크고,
    (3) 사진의 max_frame 미만이며, (4) 경계 안팎 색 차이가 min_ring_de 이상이고 (진짜 외곽),
    (5) 마스크에서 뽑은 새 사각형이 마스크와 min_iou 이상 겹친다.
    반환: (새 사각형 또는 None, 마스크, 정보)
    """
    h, w = image_bgr.shape[:2]
    m = background_paper_mask(image_bgr)
    if m is None:
        return None, None, {"expanded": False, "reason": "no_mask"}
    qm = quad_mask(quad, (h, w))
    qa = float(qm.sum()) + 1e-9
    ma = float(m.sum())
    cover = float((qm & m).sum()) / qa
    info = {"cover": round(cover, 3), "growth": round(ma / qa, 3), "frame": round(ma / (h * w), 3)}
    if cover < min_cover or ma / qa < min_growth or ma / (h * w) > max_frame:
        info.update(expanded=False, reason="not_part_of_bigger_paper")
        return None, m, info
    de = ring_contrast(image_bgr, m)
    info["ring_de"] = None if de is None else round(de, 1)
    if de is not None and de < min_ring_de:
        # 마스크 경계 안팎 색이 같다: 종이 외곽이 아니라 그림자 후광이나 배경 얼룩까지 부푼 것 (예: 추가 p07)
        info.update(expanded=False, reason="mask_boundary_not_paper_edge")
        return None, m, info
    cands = quads_from_mask(m)
    q2 = quad_from_outline(m)
    if q2 is not None:
        cands.append(q2)
    best, best_iou = None, 0.0
    for q in cands:
        qq = quad_mask(q, (h, w))
        iou = float((qq & m).sum()) / (float((qq | m).sum()) + 1e-9)
        if iou > best_iou:
            best, best_iou = q, iou
    info["iou"] = round(best_iou, 3)
    if best is None or best_iou < min_iou:
        info.update(expanded=False, reason="outline_not_quad_like")
        return None, m, info
    info["expanded"] = True
    return order_points(best), m, info
