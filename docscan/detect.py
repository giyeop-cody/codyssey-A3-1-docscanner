"""문서 사각형 검출: Canny + 윤곽선 + approxPolyDP (Level 0) 와 폴백들 (Level 1)."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import is_convex, order_points, polygon_area, validate_quad
from .preprocess import flatten_adaptive, flatten_divide, gaussian_blur, odd, to_gray

GATE_QUALITY = 0.75   # (support + contrast)/2 의 게이트
MIN_AREA = 0.10       # 문서로 볼 수 있는 최소 면적 비율


def gate_for_area(area_ratio: float, base: float = GATE_QUALITY, full: float = MIN_AREA,
                  slope: float = 0.30) -> float:
    """면적이 작은 문서일수록 더 강한 경계 증거를 요구한다.

    종이가 화면의 10% 미만이면 노이즈 사각형(그림 액자, 표 셀, 상자)과 구분할 근거가
    경계 증거밖에 없다. 그래서 게이트를 면적에 비례해 올린다: 10% -> 0.75,
    5% -> 0.90, 2% -> 0.96. (4_1 영수증은 면적 8.5% 에 품질 0.90 이라 통과한다.)
    """
    if area_ratio >= full:
        return base
    return min(0.97, base + slope * (full - area_ratio) / full)


@dataclass
class Candidate:
    quad: np.ndarray          # (4,2) float32, 작업 좌표, 정렬됨
    method: str               # 어떤 규칙에서 나왔는가
    valid: bool = False
    reason: str = ""
    support: float = 0.0      # 네 변이 엣지로 뒷받침되는 비율
    contrast: float = 0.0     # 네 변의 안팎 색이 다른 비율
    area_ratio: float = 0.0
    region: float | None = None   # GrabCut 종이 마스크와의 IoU (영역 단계에서만)
    fill: float = -1.0            # 사각형 안쪽이 종이 색인 비율 (pipeline 이 채운다, -1 = 미계산)
    score: float = 0.0
    extra: dict = field(default_factory=dict)
    partial: bool = False     # (20차) 한 변은 대칭으로 채웠다 — 품질은 관측된 세 변만으로 잰다

    @property
    def quality(self) -> float:
        return 0.5 * (self.support + self.contrast)

    @property
    def combined(self) -> float:
        """영역 단계 이후의 판정값: 경계 증거(품질)와 영역 증거(IoU)의 평균."""
        if self.region is None:
            return self.quality
        return 0.5 * self.quality + 0.5 * self.region


# ---------------------------------------------------------------------------
# 2.3 Canny
# ---------------------------------------------------------------------------
def canny_edges(gray: np.ndarray, blur_k: int = 5, low: int = 50, high: int = 150,
                dilate_iter: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """블러 -> Canny -> (작은 끊김을 잇기 위한) 3x3 팽창. (blurred, edges) 반환."""
    blurred = gaussian_blur(gray, blur_k)
    edges = cv2.Canny(blurred, int(low), int(max(high, low + 1)))
    if dilate_iter > 0:
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=dilate_iter)
    return blurred, edges


# ---------------------------------------------------------------------------
# 2.4 윤곽선 + approxPolyDP
# ---------------------------------------------------------------------------
def contour_quads(edges: np.ndarray, min_area_ratio: float = 0.10, eps_ratio: float = 0.02,
                  top_n: int = 10) -> list[np.ndarray]:
    """면적 상위 contour 를 approxPolyDP 로 근사해 4점인 것만 면적 순으로 돌려준다."""
    h, w = edges.shape[:2]
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:top_n]
    quads = []
    for c in contours:
        if cv2.contourArea(c) < min_area_ratio * h * w:
            break
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps_ratio * peri, True)
        if len(approx) == 4:
            quads.append(order_points(approx.reshape(4, 2)))
    return quads


def detect_level0(image_bgr: np.ndarray, blur_k: int = 5, low: int = 50, high: int = 150,
                  min_area_ratio: float = 0.10, eps_ratio: float = 0.02):
    """미션 기본 파이프라인. 면적이 가장 큰 4점 근사를 그대로 채택한다(검증 없음).

    반환: (quad 또는 None, 중간 산출물 dict)
    """
    gray = to_gray(image_bgr)
    blurred, edges = canny_edges(gray, blur_k, low, high)
    quads = contour_quads(edges, min_area_ratio, eps_ratio)
    steps = {"gray": gray, "blurred": blurred, "edges": edges}
    return (quads[0] if quads else None), steps


# ---------------------------------------------------------------------------
# 게이트 지표: 외곽 직선 지지율 + 변 안팎 색 대비
# ---------------------------------------------------------------------------
def reference_edges(gray: np.ndarray) -> np.ndarray:
    """게이트용 참조 엣지 (평탄화/원본 각각 약한 블러 + 낮은 임계값 Canny 의 합)."""
    flat = flatten_divide(gray)
    e1 = cv2.Canny(cv2.GaussianBlur(flat, (5, 5), 0), 20, 60)
    e2 = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 20, 60)
    return cv2.bitwise_or(e1, e2)


def _side_samples(a, b, step, t0=0.04, t1=0.96):
    n = max(int(np.linalg.norm(b - a) / step), 2)
    t = np.linspace(t0, t1, n)
    return a[None] + t[:, None] * (b - a)[None]


class QuadScorer:
    """한 장의 이미지에 대해 사각형 후보를 평가한다 (거리 변환, Lab 변환을 한 번만 계산).

    support : 네 변 위 샘플점 중 tol 픽셀 안에 엣지가 있는 비율.
              배경 무늬(대리석, 나뭇결)와 그림자 경계도 엣지이므로 이것만으로는 부족하다.
    contrast: 네 변을 사이에 두고 안쪽/바깥쪽 색이 다른 비율.
              문서 경계는 '종이 | 배경'이라 안팎이 다르고, 문서 안쪽의 표 테두리는 '종이 | 종이'라 같다.
              그림자 경계는 밝기만 다르므로 L 에 가중치 0.5 를 준다.
    두 지표 모두 한 변만 크게 빗나가도 떨어지도록 (평균 + 최솟값)/2 를 쓴다.
    화면 밖으로 나간 변은 판정 불가로 보고 결합에서 뺀다. (예전에는 중립값 0.5 를 넣었는데,
    (평균+최솟값)/2 결합 때문에 한 변이 화면 밖인 문서는 품질 상한이 0.69 가 되어
    게이트 0.75 를 원리적으로 통과할 수 없었다.) 판정 가능한 변이 2개 미만이면 0.
    """

    def __init__(self, image_bgr: np.ndarray, ref_edges: np.ndarray | None = None,
                 min_area: float = MIN_AREA):
        self.h, self.w = image_bgr.shape[:2]
        self.min_area = min_area
        gray = to_gray(image_bgr)
        self.ref = reference_edges(gray) if ref_edges is None else ref_edges
        self.dist = cv2.distanceTransform(255 - self.ref, cv2.DIST_L2, 3)
        self.lab = cv2.cvtColor(cv2.GaussianBlur(image_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)

    def _inside(self, pts, m=2):
        return (pts[:, 0] >= m) & (pts[:, 0] < self.w - m) & (pts[:, 1] >= m) & (pts[:, 1] < self.h - m)

    @staticmethod
    def _combine(per):
        per = np.asarray([p for p in per if p is not None], dtype=np.float64)
        if len(per) < 2:
            return 0.0
        return float(0.5 * per.mean() + 0.5 * per.min())

    def support(self, quad, tol: float = 3.0, step: float = 3.0) -> float:
        q = np.asarray(quad, dtype=np.float64)
        per = []
        for i in range(4):
            pts = _side_samples(q[i], q[(i + 1) % 4], step)
            ok = self._inside(pts)
            if ok.sum() < 0.3 * len(pts):
                per.append(None)
                continue
            p = np.round(pts[ok]).astype(int)
            per.append(float((self.dist[p[:, 1], p[:, 0]] <= tol).mean()))
        return self._combine(per)

    def contrast(self, quad, off: float = 6.0, step: float = 4.0, thr: float = 8.0) -> float:
        q = np.asarray(quad, dtype=np.float64)
        c = q.mean(0)
        per = []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            d = (b - a) / (np.linalg.norm(b - a) + 1e-9)
            n = np.array([-d[1], d[0]])
            if np.dot(c - a, n) < 0:
                n = -n  # n 이 안쪽을 향하도록
            pts = _side_samples(a, b, step, 0.05, 0.95)
            pi, po = pts + off * n, pts - off * n
            ok = self._inside(pi, 0) & self._inside(po, 0)
            if ok.sum() < 0.3 * len(pts):
                per.append(None)
                continue
            li = self.lab[pi[ok, 1].astype(int), pi[ok, 0].astype(int)]
            lo = self.lab[po[ok, 1].astype(int), po[ok, 0].astype(int)]
            dd = np.sqrt((0.5 * (li[:, 0] - lo[:, 0])) ** 2 + (li[:, 1] - lo[:, 1]) ** 2 + (li[:, 2] - lo[:, 2]) ** 2)
            per.append(float((dd > thr).mean()))
        return self._combine(per)

    def support_sides(self, quad, tol: float = 3.0, step: float = 3.0):
        """변별 지지율 (4개). 화면 밖으로 나가 판정 불가인 변은 None."""
        q = np.asarray(quad, np.float64)
        out = []
        for i in range(4):
            pts = _side_samples(q[i], q[(i + 1) % 4], step)
            ok = self._inside(pts)
            if ok.sum() < 0.3 * len(pts):
                out.append(None)
                continue
            p = np.round(pts[ok]).astype(int)
            out.append(float((self.dist[p[:, 1], p[:, 0]] <= tol).mean()))
        return out

    def evaluate(self, c: Candidate, min_area: float | None = None) -> Candidate:
        if min_area is None:
            min_area = self.min_area
        c.valid, c.reason = validate_quad(c.quad, (self.h, self.w), min_area=min_area)
        c.area_ratio = polygon_area(c.quad) / float(self.h * self.w)
        if c.valid:
            if c.partial:
                # 대칭으로 채운 변은 엣지가 없는 게 정상이다 — 관측된 세 변만으로 잰다.
                sides = self.support_sides(c.quad)
                keep = [v for v in sides if v is not None]
                c.support = self._combine(keep) if len(keep) >= 3 else 0.0
                c.contrast = self.contrast_partial(c.quad, sides)
            else:
                c.support = self.support(c.quad)
                c.contrast = self.contrast(c.quad)
        return c

    def contrast_partial(self, quad, sides, off: float = 6.0, step: float = 4.0, thr: float = 8.0):
        """지지율이 없는 변(가려진 변) 을 빼고 안팎 색 대비를 잰다."""
        q = np.asarray(quad, np.float64)
        c = q.mean(0)
        per = []
        for i in range(4):
            if sides[i] is None:
                continue
            a, b = q[i], q[(i + 1) % 4]
            d = (b - a) / (np.linalg.norm(b - a) + 1e-9)
            n = np.array([-d[1], d[0]])
            if np.dot(c - a, n) < 0:
                n = -n
            pts = _side_samples(a, b, step, 0.05, 0.95)
            pi, po = pts + off * n, pts - off * n
            ok = self._inside(pi, 0) & self._inside(po, 0)
            if ok.sum() < 0.3 * len(pts):
                continue
            li = self.lab[pi[ok, 1].astype(int), pi[ok, 0].astype(int)]
            lo = self.lab[po[ok, 1].astype(int), po[ok, 0].astype(int)]
            dd = np.sqrt((0.5 * (li[:, 0] - lo[:, 0])) ** 2 + (li[:, 1] - lo[:, 1]) ** 2 + (li[:, 2] - lo[:, 2]) ** 2)
            per.append(float((dd > thr).mean()))
        return self._combine(per)


def complete_by_symmetry(quad, sides, dead: float = 0.15, good: float = 0.5):
    """(20차) 대칭 규칙: 문서는 직사각형이므로, 세 변이 믿을 만하고 한 변만 죽어 있으면
    그 한 변을 마주보는 변의 평행이동으로 채운다(평행사변형 사전 지식).

    가려진 변(손, 그림자, 화면 밖) 은 엣지 지지율이 0 에 가깝다. 네 변을 다시 맞추는 대신
    "반대편 변 + (옆 모서리 − 반대편 모서리)" 로 네 점을 정하면 가려진 쪽이 복원된다.
    반환: (새 꼭짓점 4×2 | None, 믿은 변의 지지율 최솟값)
    """
    q = order_points(np.asarray(quad, np.float64))
    s = [v for v in sides]
    n_dead = sum(1 for v in s if v is not None and v < dead)
    if n_dead != 1:
        return None, None
    k = next(i for i, v in enumerate(s) if v is not None and v < dead)
    alive = [i for i in range(4) if i != k and s[i] is not None]
    if len(alive) != 3 or min(s[i] for i in alive) < good:
        return None, None
    # k 번째 변은 q[k] -> q[k+1]. 마주보는 변은 q[k+2] -> q[k+3] (반대 방향).
    a, b = q[k].copy(), q[(k + 1) % 4].copy()
    c, d = q[(k + 2) % 4].copy(), q[(k + 3) % 4].copy()
    # 마주보는 변을 그 길이·방향 그대로 옮긴다: 새 a = d + (c - b), 새 b = c + (d - a) 와 같은 꼴
    new_a = d + (c - b)
    new_b = c + (d - a)
    out = q.copy()
    out[k], out[(k + 1) % 4] = new_a, new_b
    if not is_convex(out):
        return None, None
    return out, min(s[i] for i in alive)


def edge_support(quad: np.ndarray, ref_edges: np.ndarray, tol: float = 3.0) -> float:
    """(호환용) 단일 사각형의 외곽 직선 지지율."""
    s = QuadScorer.__new__(QuadScorer)
    s.h, s.w = ref_edges.shape[:2]
    s.dist = cv2.distanceTransform(255 - ref_edges, cv2.DIST_L2, 3)
    return QuadScorer.support(s, quad, tol)


# ---------------------------------------------------------------------------
# Level 1 폴백 1: 마스크 (밝은 종이 영역)
# ---------------------------------------------------------------------------
def quad_from_contour(c: np.ndarray) -> tuple[np.ndarray | None, str]:
    """eps 를 키워가며 4점 근사를 찾고, 끝내 안 되면 볼록껍질의 minAreaRect 로 대신한다."""
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return order_points(approx.reshape(4, 2)), f"approx(eps={eps})"
        if len(approx) < 4:
            break
    box = cv2.boxPoints(cv2.minAreaRect(hull))
    return order_points(box), "minAreaRect"


def mask_candidates(gray: np.ndarray, image_bgr: np.ndarray | None = None,
                    min_area_ratio: float = 0.08) -> list[Candidate]:
    """종이는 밝고 채도가 낮다는 가정으로 이진 마스크를 만들고 큰 덩어리를 사각형으로 근사한다."""
    h, w = gray.shape[:2]
    out: list[Candidate] = []
    masks = {}
    b = cv2.GaussianBlur(gray, (7, 7), 0)
    _, m_otsu = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks["mask_otsu"] = m_otsu
    if image_bgr is not None and image_bgr.ndim == 3:
        hsv = cv2.cvtColor(cv2.GaussianBlur(image_bgr, (7, 7), 0), cv2.COLOR_BGR2HSV)
        s, v = hsv[..., 1], hsv[..., 2]
        v_t = max(90, int(np.percentile(v, 40)))
        masks["mask_whiteness"] = (((s < 60) & (v > v_t)) * 255).astype(np.uint8)
    k = odd(max(5, int(0.01 * max(h, w))))
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    for name, m in masks.items():
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, iterations=2)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
            if cv2.contourArea(c) < min_area_ratio * h * w:
                break
            q, how = quad_from_contour(c)
            if q is not None:
                out.append(Candidate(q, f"{name}:{how}"))
    return out


# ---------------------------------------------------------------------------
# Level 1 폴백 2: Hough 직선 4개의 교점
# ---------------------------------------------------------------------------
def _line_h(rho: float, theta: float) -> np.ndarray:
    """rho = x cos(theta) + y sin(theta)  ->  동차 직선 (cos, sin, -rho)."""
    return np.array([np.cos(theta), np.sin(theta), -rho])


def _intersect(l1: np.ndarray, l2: np.ndarray):
    p = np.cross(l1, l2)  # 동차 좌표에서 두 직선의 외적 = 교점
    if abs(p[2]) < 1e-9:
        return None
    return p[:2] / p[2]


def _line_boundary_score(scorer: QuadScorer, rho: float, theta: float, off: float = 6.0) -> float:
    """직선 위 '엣지가 있는' 점들 중 양옆 색이 다른 비율. 문서 안쪽 표 테두리를 걸러낸다."""
    n = np.array([np.cos(theta), np.sin(theta)])
    d = np.array([-n[1], n[0]])
    p0 = n * rho
    L = np.hypot(scorer.w, scorer.h)
    t = np.arange(-L, L, 3.0)
    pts = p0[None] + t[:, None] * d[None]
    ok = scorer._inside(pts, int(off) + 1)
    pts = pts[ok]
    if len(pts) < 10:
        return 0.0
    pi = np.round(pts).astype(int)
    on = scorer.dist[pi[:, 1], pi[:, 0]] <= 2.0
    if on.sum() < 10:
        return 0.0
    pts = pts[on]
    a = scorer.lab[(pts[:, 1] + off * n[1]).astype(int), (pts[:, 0] + off * n[0]).astype(int)]
    b = scorer.lab[(pts[:, 1] - off * n[1]).astype(int), (pts[:, 0] - off * n[0]).astype(int)]
    dd = np.sqrt((0.5 * (a[:, 0] - b[:, 0])) ** 2 + (a[:, 1] - b[:, 1]) ** 2 + (a[:, 2] - b[:, 2]) ** 2)
    return float((dd > 8.0).mean())


def _normalize_line(rho: float, theta: float) -> tuple[float, float]:
    if rho < 0:
        rho, theta = -rho, theta - np.pi
    return float(rho), float(theta)


def _dedupe_lines(lines, shape, weights=None, ang_tol=4.0, rho_tol=0.015):
    """비슷한 직선을 하나로 합친다. weights 가 주어지면 같은 무리의 가중치를 더한다."""
    h, w = shape[:2]
    kept, kw = [], []
    for idx, (rho, theta) in enumerate(lines):
        wt = 1.0 if weights is None else weights[idx]
        for j, (r2, t2) in enumerate(kept):
            dt = abs((theta - t2 + np.pi / 2) % np.pi - np.pi / 2)
            same_dir = abs(((theta - t2) + np.pi) % (2 * np.pi) - np.pi) < np.pi / 2
            if dt < np.radians(ang_tol) and same_dir and abs(rho - r2) < rho_tol * max(h, w):
                kw[j] += wt
                break
        else:
            kept.append((rho, theta))
            kw.append(wt)
    return kept, kw


def lines_to_quads(lines, shape, per_group: int = 8, tag: str = "lines") -> list[Candidate]:
    """직선들을 방향 2-군집으로 나누고 각 군집에서 2개씩 골라 4교점 사각형을 만든다."""
    h, w = shape[:2]
    if len(lines) < 4:
        return []
    ang = np.array([t for _, t in lines])
    vec = np.stack([np.cos(2 * ang), np.sin(2 * ang)], 1).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    cv2.setRNGSeed(0)
    _, lab, _ = cv2.kmeans(vec, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lab = lab.ravel()
    g0 = [lines[i] for i in range(len(lines)) if lab[i] == 0][:per_group]
    g1 = [lines[i] for i in range(len(lines)) if lab[i] == 1][:per_group]
    out = []
    for i in range(len(g0)):
        for j in range(i + 1, len(g0)):
            for k in range(len(g1)):
                for m in range(k + 1, len(g1)):
                    L = [_line_h(*g0[i]), _line_h(*g1[k]), _line_h(*g0[j]), _line_h(*g1[m])]
                    pts = [_intersect(L[a], L[(a + 1) % 4]) for a in range(4)]
                    if any(p is None for p in pts):
                        continue
                    P = np.array(pts)
                    if np.any(np.abs(P) > 2 * max(h, w)):
                        continue
                    out.append(Candidate(order_points(P), tag))
    return out


def hough_candidates(edges: np.ndarray, scorer: QuadScorer | None = None, max_lines: int = 24,
                     per_group: int = 8, tag: str = "hough") -> list[Candidate]:
    """표준 Hough 직선 -> 중복 제거 -> (경계 점수로 재정렬) -> 4교점 사각형."""
    h, w = edges.shape[:2]
    lines = cv2.HoughLines(edges, 1, np.pi / 180, int(0.10 * min(h, w)))
    if lines is None or len(lines) < 4:
        return []
    raw = [_normalize_line(r, t) for r, t in lines[:, 0][:2000]]
    kept, _ = _dedupe_lines(raw, edges.shape)
    kept = kept[: max_lines * 3]
    if scorer is not None:
        sc = [_line_boundary_score(scorer, r, t) for r, t in kept]
        order = np.argsort(sc)[::-1]
        kept = [kept[i] for i in order if sc[i] >= 0.25]
    return lines_to_quads(kept[:max_lines], edges.shape, per_group, tag)


def segment_candidates(gray: np.ndarray, scorer: QuadScorer, max_lines: int = 20,
                       per_group: int = 8, min_len_ratio: float = 0.05) -> list[Candidate]:
    """LSD 선분 -> 같은 직선끼리 합쳐 길이 합을 투표로 삼음 -> (길이 x 경계 점수) 상위 직선 -> 4교점.

    표준 Hough 는 배경 무늬(대리석, 나뭇결)가 많으면 수천 개의 직선을 내서 진짜 문서 변이 묻힌다.
    선분 길이로 투표하면 '길고 곧은' 문서 변이 앞으로 나온다.
    """
    h, w = gray.shape[:2]
    lsd = cv2.createLineSegmentDetector()
    segs = []
    for src in (cv2.GaussianBlur(gray, (3, 3), 0), cv2.GaussianBlur(flatten_divide(gray), (3, 3), 0)):
        out = lsd.detect(src)[0]
        if out is not None:
            segs.append(out.reshape(-1, 4))
    if not segs:
        return []
    segs = np.vstack(segs)
    length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    keep = length >= min_len_ratio * min(h, w)
    segs, length = segs[keep], length[keep]
    order = np.argsort(length)[::-1]
    lines, wts = [], []
    for i in order:
        x1, y1, x2, y2 = segs[i]
        n = np.array([-(y2 - y1), x2 - x1]) / length[i]
        lines.append(_normalize_line(n[0] * x1 + n[1] * y1, np.arctan2(n[1], n[0])))
        wts.append(length[i])
    merged, votes = _dedupe_lines(lines, gray.shape, wts, ang_tol=3.0, rho_tol=0.012)
    score = [v * (0.3 + _line_boundary_score(scorer, r, t)) for (r, t), v in zip(merged, votes)]
    order = np.argsort(score)[::-1][:max_lines]
    return lines_to_quads([merged[i] for i in order], gray.shape, per_group, "lsd")


# ---------------------------------------------------------------------------
# 후보 평가
# ---------------------------------------------------------------------------
def score_candidates(cands: list[Candidate], scorer: QuadScorer, gate: float = GATE_QUALITY,
                     area_aware: bool = False) -> list[Candidate]:
    """규칙: 게이트를 넘은 후보 중 품질 + 0.25*면적 이 가장 큰 것을 문서로 본다.

    - 문서 안쪽 표/인쇄 테두리는 엣지 지지율이 높지만 안팎 색 대비가 낮아 걸러진다.
    - 같은 품질이면 큰 사각형을 고른다 (문서가 주인공이라는 가정).
    - area_aware: 작은 문서에는 gate_for_area 만큼 더 높은 품질을 요구한다.
    """
    for c in cands:
        scorer.evaluate(c)
        if not c.valid:
            c.score = -1.0
            continue
        need = gate_for_area(c.area_ratio) if area_aware else gate
        if c.quality >= need:
            c.score = 1.0 + c.quality + 0.25 * c.area_ratio
        else:
            c.score = c.quality
    return sorted(cands, key=lambda c: c.score, reverse=True)


def level1_candidates(image_bgr: np.ndarray, blur_k: int = 5, low: int = 50, high: int = 150,
                      scorer: QuadScorer | None = None, use_flatten: bool = True,
                      use_mask: bool = True, use_hough: bool = True, use_lsd: bool = True,
                      use_symmetry: bool = False):
    """Level 1 의 폴백 후보 전체를 만든다. (후보 리스트, 중간 산출물) 반환."""
    gray = to_gray(image_bgr)
    scorer = scorer or QuadScorer(image_bgr)
    cands: list[Candidate] = []
    steps = {}
    _, e0 = canny_edges(gray, blur_k, low, high)
    cands += [Candidate(q, "contour") for q in contour_quads(e0)]
    if use_flatten:
        flat = flatten_divide(gray)
        steps["flat_divide"] = flat
        _, e1 = canny_edges(flat, blur_k, low, high)
        steps["edges_flat"] = e1
        cands += [Candidate(q, "contour_flatA") for q in contour_quads(e1)]
        fb = flatten_adaptive(gaussian_blur(gray, blur_k), block=odd(int(0.08 * max(gray.shape))), C=5)
        steps["flat_adaptive"] = fb
        cands += [Candidate(q, "contour_flatB") for q in contour_quads(255 - fb)]
    if use_mask:
        cands += mask_candidates(gray, image_bgr)
    if use_hough:
        # 저대비 경계(흰 종이 + 밝은 배경)는 기본 임계값 Canny 에서 끊기므로 민감한 참조 엣지를 쓴다.
        cands += hough_candidates(scorer.ref, scorer, tag="hough")
        cands += [Candidate(q, "contour_ref") for q in contour_quads(cv2.dilate(scorer.ref, np.ones((3, 3), np.uint8)))]
    if use_lsd:
        cands += segment_candidates(gray, scorer)
    # (20차) 대칭 규칙(게슈탈트 symmetry): 세 변은 믿을 만하고 한 변만 죽어 있는 후보를
    # 평행사변형으로 완성한다 — 가려진 변(손·그림자·화면 밖) 을 되살리려는 시도.
    # 측정 결과: 완성된 후보의 꼭짓점 오차가 0.43~0.49 로 크다. 이유는 **한 변이 통째로 가려지면
    # 대칭만으로는 위치가 정해지지 않는다** 는 것이다 — 평행사변형 조건은 '방향' 만 주고
    # '그 방향으로 얼마나 갈지' 는 남는다(자유도 1). 그래서 기본값은 꺼 둔다.
    if use_symmetry:
        for c in list(cands):
            sides = scorer.support_sides(c.quad)
            new, _ = complete_by_symmetry(c.quad, sides)
            if new is not None:
                cands.append(Candidate(new, c.method + "+symmetry", partial=True))
    return cands, steps


# ---------------------------------------------------------------------------
# Level 1 영역 단계: GrabCut 종이 마스크 + 마스크 사각형 + 변 재적합 + 영역 IoU
# ---------------------------------------------------------------------------
def _clipped_iou(quad, mask: np.ndarray) -> float:
    from .region import quad_mask
    qm = quad_mask(quad, mask.shape)
    inter = float((qm & mask).sum())
    return inter / (float((qm | mask).sum()) + 1e-9)


# 색도 증폭 1 (증폭 안 함): 그림자는 푸른 빛(하늘광)을 띠어 a, b 도 바꾼다. 4배 증폭하면 그림자 속 종이가 배경으로 분류됐다 (13).
# 반복 3회: 첫 시작 사각형이 그림자 경계를 변으로 잡았어도, 다시 고른 사각형에서 GrabCut 을 다시 돌리면 그림자 속 종이까지 넓어진다.
REGION_GAINS = (1.0,)
REGION_ROUNDS = 3


def _rank_with_mask(cands: list[Candidate], mask: np.ndarray,
                    support_trust: float = 0.75) -> list[Candidate]:
    """combined = (품질 + IoU)/2 로 줄 세운다. IoU <= 1 이므로 (품질 + 1)/2 가 현재 1위보다 낮은 후보는
    IoU 를 재지 않아도 1위가 될 수 없다: 품질 순으로 재다가 그 지점에서 멈춘다 (순위 1위는 정확, 나머지는 품질 기준).

    region_trust: 네 변이 모두 실제 엣지로 뒷받침되는 후보(지지율 >= support_trust)는
    영역 마스크를 보조 증거로만 쓴다. 그림자·저대비 종이·액자 그림에서는 GrabCut 이
    종이 일부만 잡는 일이 있어, 제대로 된 사각형이 IoU 때문에 밀리는 것을 막는다.
    (14_2 쿠폰: 품질 0.76, IoU 0.28 -> 예전에는 0.52 로 게이트 미달)
    """
    valid = sorted((c for c in cands if c.valid), key=lambda c: c.quality, reverse=True)
    best = -1.0
    for c in valid:
        if c.support >= support_trust:
            c.region = None          # 경계 증거가 충분하다: 영역 증거는 결합하지 않는다
            c.score = c.quality
            best = max(best, c.score)
            continue
        if (c.quality + 1.0) / 2 < best:
            c.region = None
            c.score = c.quality / 2  # IoU 미측정: 상한보다 낮은 값으로 둔다
            continue
        c.region = _clipped_iou(c.quad, mask)
        c.score = c.combined
        best = max(best, c.score)
    for c in cands:
        if not c.valid:
            c.score = -1.0
    return sorted(cands, key=lambda c: c.score, reverse=True)


def region_stage(image_bgr: np.ndarray, cands: list[Candidate], scorer: QuadScorer,
                 top_k: int = 8, gains=None, rounds=None,
                 trust_support: bool = False) -> tuple[list[Candidate], np.ndarray | None]:
    """경계 증거만으로 고른 1위 후보에서 출발해 GrabCut 으로 '종이 영역'을 다시 추정하고,

    1) 마스크 외곽선에 맞춘 사각형을 새 후보로 더하고,
    2) 상위 후보들의 각 변을 참조 엣지에 다시 맞춘 (재적합) 버전을 더하고,
    3) 모든 후보에 마스크 IoU (region) 를 매겨 combined = (품질 + IoU)/2 로 다시 줄 세운다.

    '가장 큰 사각형' 규칙 대신 '종이 영역과 가장 잘 겹치는 사각형'을 고르게 된다.
    (03, 추가 p16: 종이 + 노트 + 노트북을 엮은 큰 사각형은 IoU 가 낮다.)
    """
    from .region import grabcut_paper_mask, quads_from_mask, refit_sides, shadow_invariant

    gains = REGION_GAINS if gains is None else gains
    rounds = REGION_ROUNDS if rounds is None else rounds
    good = [c for c in cands if c.valid]
    if not good:
        return cands, None
    ys, xs = np.nonzero(scorer.ref)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    feats = {g: shadow_invariant(image_bgr, g) for g in gains}
    allc = list(cands)
    init = good[0].quad
    best_mask = None
    for _ in range(rounds):
        masks = [m for m in (grabcut_paper_mask(image_bgr, init, feat=feats[g]) for g in gains) if m is not None]
        if not masks:
            break
        new = [Candidate(q, "grabcut") for m in masks for q in quads_from_mask(m)]
        seen = [c for c in allc if c.valid][:top_k] + new
        for c in seen:
            r = refit_sides(pts, c.quad)
            if r is not None:
                new.append(Candidate(r, c.method + "+refit"))
        for c in new:
            scorer.evaluate(c)
        allc = allc + new
        # 마스크가 여럿이면 1위 후보의 combined 가 가장 높은 마스크를 쓴다.
        best_s = -2.0
        for m in masks:
            top = _rank_with_mask(allc, m, 0.75 if trust_support else 1.1)[0]
            if top.score > best_s:
                best_s, best_mask = top.score, m
        ranked = _rank_with_mask(allc, best_mask, 0.75 if trust_support else 1.1)
        if _clipped_iou(init, _quad_fill(ranked[0].quad, best_mask.shape)) > 0.95:
            break
        init = ranked[0].quad
    if best_mask is None:
        return cands, None
    return _rank_with_mask(allc, best_mask, 0.75 if trust_support else 1.1), best_mask


def _quad_fill(quad, shape) -> np.ndarray:
    from .region import quad_mask
    return quad_mask(quad, shape)
