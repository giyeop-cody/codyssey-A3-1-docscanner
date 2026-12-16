"""기하 변환: 꼭짓점 정렬(직접 구현), 호모그래피, 출력 크기/종횡비 결정.

좌표 정렬은 미션 제약에 따라 라이브러리 정렬 함수 없이 합/차의 기하 원리로 구현한다.
"""
from __future__ import annotations

import cv2
import numpy as np

# (25차) 영상(마스크가 아닌)을 다시 표본화할 때의 보간. 쌍선형은 반 픽셀 어긋난 곳에서 [0.5 0.5] 평균이 되어 고주파를
# 깎는다: 원근 펴기 + 곡면 펴기로 두 번 거치면 주기 6px 막대의 대비가 0.81 → 0.59 (mtf_eval). 쌍삼차는 0.79.
IMAGE_INTERP = cv2.INTER_CUBIC


# ---------------------------------------------------------------------------
# 2.5 꼭짓점 정렬
# ---------------------------------------------------------------------------
def order_points(pts) -> np.ndarray:
    """4점을 좌상-우상-우하-좌하 순서로 정렬한다.

    좌상 = x+y 최소, 우하 = x+y 최대, 우상 = y-x 최소, 좌하 = y-x 최대.
    문서가 45도 근처로 놓이면 x+y 가 두 점에서 거의 같아져 이 규칙이 모호해진다.
    그 경우(같은 점이 두 역할에 뽑힘)에는 무게중심 기준 각도 정렬로 대신한다.
    """
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = p[:, 0] + p[:, 1]
    d = p[:, 1] - p[:, 0]
    idx = [int(np.argmin(s)), int(np.argmin(d)), int(np.argmax(s)), int(np.argmax(d))]
    if len(set(idx)) == 4:
        return p[idx].astype(np.float32)
    return order_points_angular(p)


def ordering_ambiguous(pts) -> bool:
    """order_points 의 좌상 규칙이 모호한가 (두 역할에 같은 점이 뽑히는가).

    모호하면 order_points 는 각도 정렬로 넘어가는데, 그때는 어느 꼭짓점을 좌상으로 삼을지
    기하만으로 정할 수 없다. 파이프라인은 이 신호를 보고 글줄 방향으로 다시 확인한다.
    """
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = p[:, 0] + p[:, 1]
    d = p[:, 1] - p[:, 0]
    idx = {int(np.argmin(s)), int(np.argmin(d)), int(np.argmax(s)), int(np.argmax(d))}
    return len(idx) != 4


def order_points_angular(pts) -> np.ndarray:
    """무게중심에서 본 각도로 시계방향 정렬 후, 좌하 꼭짓점의 다음(시계방향)을 좌상으로 회전시킨다.

    (26차) 시계방향으로 눕혀 찍힌 넓은 문서(가로 명함 등)는 좌하 꼭짓점의 x+y 가 좌상보다 작아서
    order_points 의 좌상 규칙이 모호해지고 이 함수로 온다. 이때 x+y 최소점은 좌상이 아니라 좌하이므로,
    그 점의 시계방향 다음 점을 좌상으로 삼아야 한다 (cv19_14: 명함이 90° 돌아 나오던 것).
    """
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    c = p.mean(axis=0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])  # 이미지 좌표계(y 아래)에서 증가 = 시계방향
    p = p[np.argsort(ang)]
    bl = int(np.argmax(p[:, 1] - p[:, 0]))
    return np.roll(p, -(bl + 1), axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# 2.6 호모그래피 (학습용 직접 구현 + OpenCV 사용)
# ---------------------------------------------------------------------------
def homography_dlt(src, dst) -> np.ndarray:
    """h33=1 로 고정한 8개 미지수를 4점 대응(8개 식)으로 푼다.

    u = (h11 x + h12 y + h13) / (h31 x + h32 y + 1)
    v = (h21 x + h22 y + h23) / (h31 x + h32 y + 1)
    """
    src = np.asarray(src, dtype=np.float64).reshape(4, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(4, 2)
    A = np.zeros((8, 8))
    b = np.zeros(8)
    for i, ((x, y), (u, v)) in enumerate(zip(src, dst)):
        A[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        A[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        b[2 * i] = u
        b[2 * i + 1] = v
    h = np.linalg.solve(A, b)
    return np.append(h, 1.0).reshape(3, 3)


def apply_homography(H, pts) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ph = np.hstack([p, np.ones((len(p), 1))]) @ H.T
    return ph[:, :2] / ph[:, 2:3]


# ---------------------------------------------------------------------------
# 출력 크기 / 종횡비 (보너스 2)
# ---------------------------------------------------------------------------
def edge_lengths(quad) -> tuple[float, float, float, float]:
    tl, tr, br, bl = np.asarray(quad, dtype=np.float64)
    return (
        float(np.linalg.norm(tr - tl)),
        float(np.linalg.norm(br - tr)),
        float(np.linalg.norm(br - bl)),
        float(np.linalg.norm(bl - tl)),
    )


def output_size_from_edges(quad) -> tuple[int, int]:
    """가로 = 상/하변 중 긴 쪽, 세로 = 좌/우변 중 긴 쪽."""
    top, right, bottom, left = edge_lengths(quad)
    return max(int(round(max(top, bottom))), 1), max(int(round(max(left, right))), 1)


def estimate_aspect_ratio(quad, image_shape) -> float | None:
    """사각형의 실제 가로/세로 비를 사영기하로 추정한다 (Zhang & He, 2007 화이트보드 방법).

    주점은 영상 중심, 화소는 정사각형이라고 가정하고 초점거리 f 를 사각형 자체에서 추정한다.
    원근이 거의 없으면(소실점이 무한대) f 를 풀 수 없으므로 None 을 돌려준다.
    """
    h_img, w_img = image_shape[:2]
    u0, v0 = w_img / 2.0, h_img / 2.0
    tl, tr, br, bl = np.asarray(quad, dtype=np.float64)
    # 논문의 m1..m4 : (0,0) (w,0) (0,h) (w,h) 에 대응
    m1, m2, m3, m4 = [np.array([p[0], p[1], 1.0]) for p in (tl, tr, bl, br)]
    k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
    k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1
    denom = n2[2] * n3[2]
    if abs(denom) < 1e-9:
        return None
    f2 = -((n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0 + n2[2] * n3[2] * u0 * u0)
           + (n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0 + n2[2] * n3[2] * v0 * v0)) / denom
    if not np.isfinite(f2) or f2 <= 0:
        return None
    f = np.sqrt(f2)
    # 현실적인 휴대폰 화각(대각 ~40~100도) 밖의 f 는 수치적으로 불안정한 추정으로 본다.
    diag = np.hypot(w_img, h_img)
    if not (0.4 * diag < f < 3.0 * diag):
        return None
    Ainv = np.array([[1 / f, 0, -u0 / f], [0, 1 / f, -v0 / f], [0, 0, 1]])
    a = Ainv @ n2
    b = Ainv @ n3
    ratio2 = np.dot(a, a) / np.dot(b, b)
    if not np.isfinite(ratio2) or ratio2 <= 0:
        return None
    return float(np.sqrt(ratio2))


def output_size(quad, image_shape=None, mode: str = "auto") -> tuple[int, int]:
    """mode='edges': 변 길이 / 'auto': 사영 종횡비 추정 성공 시 그 비율을 쓰고, 실패 시 변 길이."""
    w, h = output_size_from_edges(quad)
    if mode == "edges" or image_shape is None:
        return w, h
    r = estimate_aspect_ratio(quad, image_shape)
    edge_r = w / h
    # 추정치가 변 길이 비와 2배 이상 다르면 신뢰하지 않는다.
    if r is None or not (0.5 < r / edge_r < 2.0):
        return w, h
    area = w * h
    new_h = int(round(np.sqrt(area / r)))
    return max(int(round(new_h * r)), 1), max(new_h, 1)


def warp(image, quad, size=None, mode: str = "auto", interp=IMAGE_INTERP, border=None):
    """getPerspectiveTransform + warpPerspective (backward mapping, 이중선형 보간)."""
    quad = order_points(quad)
    if size is None:
        size = output_size(quad, image.shape, mode)
    w, h = size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(quad, dst)
    if border is not None:  # 상수로 채움 (마스크를 옮길 때: 화면 밖 = 0)
        return cv2.warpPerspective(image, H, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border), H
    return cv2.warpPerspective(image, H, (w, h), flags=interp, borderMode=cv2.BORDER_REPLICATE), H


# ---------------------------------------------------------------------------
# 사각형 검증 (Level 1)
# ---------------------------------------------------------------------------
def polygon_area(quad) -> float:
    p = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def is_convex(quad) -> bool:
    p = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    signs = []
    for i in range(4):
        a, b, c = p[i], p[(i + 1) % 4], p[(i + 2) % 4]
        signs.append(np.sign((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])))
    return all(s > 0 for s in signs) or all(s < 0 for s in signs)


def interior_angles(quad) -> np.ndarray:
    p = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    out = []
    for i in range(4):
        a, b, c = p[i - 1], p[i], p[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        out.append(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
    return np.array(out)


def validate_quad(quad, image_shape, min_area=0.10, max_area=0.98,
                  min_angle=25.0, max_angle=155.0, max_side_ratio=3.0) -> tuple[bool, str]:
    """볼록성, 면적 비율, 내각, 마주보는 변 길이 비율을 검사한다."""
    q = order_points(quad)
    h, w = image_shape[:2]
    if not is_convex(q):
        return False, "not_convex"
    ar = polygon_area(q) / float(h * w)
    if ar < min_area:
        return False, f"area_small({ar:.2f})"
    if ar > max_area:
        return False, f"area_large({ar:.2f})"
    ang = interior_angles(q)
    if ang.min() < min_angle or ang.max() > max_angle:
        return False, f"angle({ang.min():.0f}-{ang.max():.0f})"
    top, right, bottom, left = edge_lengths(q)
    r1 = max(top, bottom) / max(min(top, bottom), 1e-6)
    r2 = max(left, right) / max(min(left, right), 1e-6)
    if max(r1, r2) > max_side_ratio:
        return False, f"side_ratio({max(r1, r2):.1f})"
    return True, "ok"
