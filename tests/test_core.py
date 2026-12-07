import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docscan.convolution import (conv2d_loop, conv2d_strided, conv2d_vectorized,  # noqa: E402
                                 gaussian_blur_separable, gaussian_kernel)
from docscan.geometry import (apply_homography, estimate_aspect_ratio, homography_dlt,  # noqa: E402
                              order_points, validate_quad)
from docscan.metrics import corner_error  # noqa: E402
from docscan.pipeline import scan  # noqa: E402


# ---------------------------------------------------------------- 정렬
@pytest.mark.parametrize("perm", [[0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]])
def test_order_points_any_input_order(perm):
    pts = np.array([[10, 20], [200, 15], [210, 300], [5, 290]], float)
    out = order_points(pts[perm])
    assert np.allclose(out, pts)


def test_order_points_45deg_diamond_has_four_distinct_corners():
    # 정확히 45도: x+y 최소가 두 점에서 같아지는 경우 -> 각도 정렬 폴백
    pts = np.array([[100, 0], [200, 100], [100, 200], [0, 100]], float)
    out = order_points(pts)
    assert len({tuple(p) for p in out.tolist()}) == 4
    # 시계방향(이미지 좌표)인지: 부호 있는 면적 > 0
    x, y = out[:, 0], out[:, 1]
    assert 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) > 0


# ---------------------------------------------------------------- 호모그래피
def test_homography_dlt_matches_opencv():
    src = np.array([[30, 40], [420, 60], [450, 380], [20, 350]], np.float32)
    dst = np.array([[0, 0], [399, 0], [399, 299], [0, 299]], np.float32)
    H1 = homography_dlt(src, dst)
    H2 = cv2.getPerspectiveTransform(src, dst)
    assert np.allclose(H1, H2 / H2[2, 2], atol=1e-6)
    assert np.allclose(apply_homography(H1, src), dst, atol=1e-4)


def test_aspect_ratio_recovered_from_synthetic_perspective():
    # A4 (1:1.414) 를 가상의 핀홀 카메라로 비스듬히 촬영
    W, H = 210.0, 297.0
    f, cx, cy = 1200.0, 640.0, 480.0
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])

    def rx(a):
        return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])

    def ry(a):
        return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])

    def rz(a):
        return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

    def project(R):
        t = np.array([-W / 2, -H / 2, 600.0])
        P = K @ np.hstack([R[:, :2], t[:, None]])  # 평면(Z=0) -> 이미지: H = K [r1 r2 t]
        img = P @ np.array([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1]]).T
        return (img[:2] / img[2]).T

    quad = project(rx(np.radians(35)) @ ry(np.radians(25)) @ rz(np.radians(20)))
    r = estimate_aspect_ratio(quad, (960, 1280))
    assert r is not None and abs(r - W / H) / (W / H) < 0.01
    # 한 축으로만 기울면 소실점 하나가 무한대 -> f 를 풀 수 없음 -> None (변 길이 방식으로 대체)
    assert estimate_aspect_ratio(project(rx(np.radians(35))), (960, 1280)) is None


def test_validate_quad_rejects_tiny_and_concave():
    shape = (1000, 1000)
    ok, _ = validate_quad([[100, 100], [900, 100], [900, 900], [100, 900]], shape)
    assert ok
    ok, why = validate_quad([[10, 10], [40, 10], [40, 40], [10, 40]], shape)
    assert not ok and why.startswith("area_small")


# ---------------------------------------------------------------- 컨볼루션 (보너스 1)
def test_numpy_gaussian_equals_opencv():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (40, 50)).astype(np.uint8)
    # sigma 를 명시한다 (OpenCV 는 sigma=0, k<=7 일 때 고정 정수 커널 표를 쓴다)
    for k, sig in ((3, 0.8), (5, 1.1), (7, 1.4), (9, 2.0)):
        ref = cv2.GaussianBlur(img.astype(np.float64), (k, k), sig, borderType=cv2.BORDER_REFLECT_101)
        kern = gaussian_kernel(k, sig)
        assert np.allclose(conv2d_vectorized(img, kern), ref, atol=1e-6)
        assert np.allclose(conv2d_strided(img, kern), ref, atol=1e-6)
        assert np.allclose(gaussian_blur_separable(img, k, sig), ref, atol=1e-6)
    small = img[:12, :12]
    assert np.allclose(conv2d_loop(small, gaussian_kernel(5)), conv2d_vectorized(small, gaussian_kernel(5)))


# ---------------------------------------------------------------- 파이프라인 / 지표
def _synthetic_doc():
    img = np.full((600, 800, 3), (60, 90, 120), np.uint8)
    quad = np.array([[220, 80], [610, 130], [570, 540], [160, 500]], np.int32)
    cv2.fillPoly(img, [quad], (245, 245, 245))
    for y in range(160, 460, 30):
        cv2.line(img, (250, y), (520, y + 20), (30, 30, 30), 3)
    return img, quad.astype(float)


@pytest.mark.parametrize("level", [0, 1, 2])
def test_pipeline_finds_synthetic_document(level):
    img, quad = _synthetic_doc()
    res = scan(img, level=level)
    assert res.quad is not None
    err, _ = corner_error(res.quad, quad, img.shape)
    assert err < 0.01
    assert res.scan is not None and res.scan.ndim == 2


def test_corner_error_is_rotation_agnostic():
    gt = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    e, same_order = corner_error(np.roll(gt, 1, axis=0), gt, (100, 100))
    assert e == 0 and same_order  # order_points 가 다시 정렬한다


# ---------------------------------------------------------------- 영역 단계 / 곡면 dewarp
def test_quads_from_mask_extrapolates_off_frame_corner():
    from docscan.region import quads_from_mask
    h, w = 400, 500
    quad = np.array([[120, 60], [460, 90], [540, 430], [90, 360]], float)  # 우하 꼭짓점은 화면 밖
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 1)
    qs = quads_from_mask(mask)
    assert qs
    err, _ = corner_error(qs[0], quad, (h, w))
    assert err < 0.01


def test_refit_sides_snaps_to_edge_points():
    from docscan.region import refit_sides
    true = np.array([[100, 100], [400, 110], [390, 380], [95, 370]], float)
    pts = []
    for i in range(4):
        a, b = true[i], true[(i + 1) % 4]
        t = np.linspace(0, 1, 200)[:, None]
        pts.append(a + t * (b - a))
    pts = np.vstack(pts)
    rough = true + np.array([[4, -3], [-3, 4], [5, 2], [-4, -3]])
    out = refit_sides(pts, rough)
    assert np.abs(out - true).max() < 0.5


def test_off_frame_side_does_not_cap_quality():
    """화면 밖으로 나간 변은 결합에서 빠진다 (예전에는 0.5 를 넣어 품질 상한이 0.69 였다)."""
    from docscan.detect import QuadScorer
    assert QuadScorer._combine([1.0, 1.0, 1.0, None]) == 1.0
    assert QuadScorer._combine([1.0, None, None, None]) == 0.0


def test_surface_dewarp_recovers_synthetic_cylinder():
    from docscan.dewarp import surface_dewarp_maps
    h, w = 600, 800
    rng = np.random.default_rng(0)
    amp = 0.04 * h
    lines = []
    for y0 in np.arange(60, 560, 30):
        xs = np.arange(60, 740, 8, dtype=float)
        ys = y0 + amp * (1 - (2 * xs / w - 1) ** 2) * (0.6 + 0.8 * y0 / h) + rng.normal(0, 0.5, len(xs))
        lines.append((xs, ys))
    maps, info = surface_dewarp_maps((h, w), lines)
    assert maps is not None
    X, Y = maps
    # 펴진 결과에서 각 라인이 지나는 원본 좌표를 따라가면 곡선 y(x) 가 나와야 한다: 같은 출력 행에서
    # Y(x) - y_true(x) 가 x 에 따라 거의 일정해야 한다 (라인마다 상수 이동은 허용).
    for y0 in (120, 300, 480):
        row = int(round(y0 + amp * 0.5))
        dy = Y[row, 60:740] - (amp * (1 - (2 * np.arange(60, 740) / w - 1) ** 2) * (0.6 + 0.8 * Y[row, 60:740] / h))
        assert np.ptp(dy - np.median(dy)) < 2.0
