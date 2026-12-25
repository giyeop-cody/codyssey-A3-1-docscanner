import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docscan.convolution import (conv2d_loop, conv2d_strided, conv2d_vectorized,  # noqa: E402
                                 gaussian_blur_separable, gaussian_kernel)
from docscan.geometry import (apply_homography, estimate_aspect_ratio, homography_dlt,  # noqa: E402
                              order_points, ordering_ambiguous, validate_quad)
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


def test_order_points_clockwise_tilted_card_is_landscape():
    # (26차) cv19_14: 시계방향으로 눕혀 찍힌 가로 명함. 왼쪽 끝 점의 x+y 가 좌상보다 작아
    # x+y 규칙이 모호해지면, 그 점은 좌하이므로 그 다음(시계방향) 점이 좌상이어야 한다.
    pts = np.array([[183.7, 332.3], [623.1, 140.3], [1333.2, 390.5], [1099.0, 825.4]], float)
    out = order_points(pts)
    assert np.allclose(out[0], [623.1, 140.3])   # 좌상 = 가장 위쪽 꼭짓점
    assert np.allclose(out[2], [1099.0, 825.4])  # 우하 = 가장 아래쪽 꼭짓점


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


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_pipeline_finds_synthetic_document(level):
    img, quad = _synthetic_doc()
    res = scan(img, level=level)
    assert res.quad is not None
    err, _ = corner_error(res.quad, quad, img.shape)
    assert err < 0.01
    assert res.scan is not None and res.scan.ndim == 2
    assert res.level == level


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


def test_boundary_maps_identity_for_straight_mask():
    """마스크 경계가 사각형과 일치하면 경계 보정은 원근 변환과 같다 (변위 0)."""
    from docscan.boundary import boundary_maps
    from docscan.region import quad_mask
    quad = np.array([[60, 40], [340, 50], [330, 260], [70, 250]], np.float64)
    mask = quad_mask(quad, (300, 400))
    mx, my, info = boundary_maps((300, 400), quad, mask, (200, 150))
    H = cv2.getPerspectiveTransform(quad.astype(np.float32),
                                    np.array([[0, 0], [199, 0], [199, 149], [0, 149]], np.float32))
    p = cv2.perspectiveTransform(np.array([[[mx[75, 100], my[75, 100]]]], np.float32), H)[0, 0]
    assert abs(p[0] - 100) < 1.5 and abs(p[1] - 75) < 1.5
    assert info["max_offset"] <= 2.0


def test_boundary_maps_follow_bent_edge():
    """위 변이 아래로 휘어 있으면 출력 맨 윗줄은 휜 경계를 읽는다."""
    from docscan.boundary import boundary_maps
    h, w = 300, 400
    mask = np.zeros((h, w), np.uint8)
    xs = np.arange(w)
    top = 60 + (12 * np.sin(np.pi * (xs - 50) / 300)).clip(0)  # 가운데가 12px 아래로
    for x in range(50, 351):
        mask[int(round(top[x])):251, x] = 1
    quad = np.array([[50, 60], [350, 60], [350, 250], [50, 250]], np.float64)
    mx, my, info = boundary_maps((h, w), quad, mask, (301, 191))
    assert info["top"]["used"]
    assert abs(my[0, 150] - top[200]) < 3  # 출력 가운데 열의 맨 윗줄 = 휜 경계


def test_refine_quad_moves_side_to_edge():
    from docscan.refine import refine_quad_fullres
    img = np.full((400, 500, 3), 40, np.uint8)
    true = np.array([[100, 80], [400, 90], [410, 330], [90, 320]], np.float64)
    cv2.fillPoly(img, [true.astype(np.int32)], (230, 230, 230))
    off = true + np.array([[3, 2], [-2, 3], [2, -3], [-3, -2]])
    q, info = refine_quad_fullres(img, off)
    assert info["refined"]
    assert np.abs(q - true).max() < 1.5


def test_resolve_grows_from_inner_rectangle():
    """종이 안쪽 표 사각형에서 시작해도 마스크 가설 선택으로 종이 전체로 넓힌다."""
    from docscan.shape import resolve
    rng = np.random.default_rng(0)
    # 나뭇결 같은 배경 (균일 잡음 배경은 실제 사진과 달리 GrabCut 이 배경 일부를 종이로 남긴다)
    n = cv2.resize(rng.normal(0, 1, (60, 260)).astype(np.float32), (500, 400), interpolation=cv2.INTER_CUBIC)
    img = (np.array([40, 70, 110])[None, None] * (1 + 0.35 * n[..., None])).clip(0, 255).astype(np.uint8)
    paper = np.array([[80, 60], [420, 70], [410, 350], [90, 340]], np.int32)
    cv2.fillPoly(img, [paper], (235, 235, 235))
    table = np.array([[160, 140], [340, 145], [335, 270], [165, 265]], np.float64)
    cv2.polylines(img, [table.astype(np.int32)], True, (20, 20, 20), 2)
    q, m, info = resolve(img, table)
    assert info["changed"], info
    assert np.abs(q - paper).max() < 8


def _poly_mask(pts, shape=(400, 500)):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.int32(pts)], 1)
    return m


def test_outline_clipped_vs_folded():
    """꼭짓점이 4개보다 많을 때: 남는 꼭짓점이 화면 테두리 위면 clipped, 화면 안 오목이면 concave."""
    from docscan.shape import analyze_outline, quad_from_shape
    # 사각형 종이가 화면 아래로 나감: 외곽 다각형은 5~6각형이지만 남는 꼭짓점은 모두 아래 테두리 위
    true = np.array([[120, 60], [430, 90], [470, 520], [60, 480]], np.float64)
    a = analyze_outline(_poly_mask(true))
    assert a["type"] == "clipped" and "bottom" in a["touched"], a
    q, _, iou, _ = quad_from_shape(_poly_mask(true), a)
    assert iou > 0.97
    assert np.abs(q[:2] - true[:2]).max() < 4          # 화면 안 꼭짓점은 그대로
    # 아래 변은 통째로 화면 밖이라 알 수 없다: 좌우 변을 화면 아래 테두리까지 연장한 점이 꼭짓점
    for p, (a0, b0) in zip(q[2:], [(true[1], true[2]), (true[0], true[3])]):
        x_true = a0[0] + (b0[0] - a0[0]) * (399 - a0[1]) / (b0[1] - a0[1])
        assert abs(p[1] - 399) < 1.5 and abs(p[0] - x_true) < 4
    # 변이 보이는 경우: 화면 밖 꼭짓점을 두 변의 교점으로 외삽 (오른쪽 아래만 화면 밖)
    true2 = np.array([[120, 60], [430, 90], [560, 440], [60, 360]], np.float64)
    a = analyze_outline(_poly_mask(true2))
    assert a["type"] == "clipped"
    q, _, _, _ = quad_from_shape(_poly_mask(true2), a)
    assert np.abs(q - true2).max() < 6
    # 두 면으로 접힌 종이 (V 홈): 화면 안에 오목한 꼭짓점
    folded = [[100, 60], [250, 110], [400, 60], [420, 340], [80, 340]]
    a = analyze_outline(_poly_mask(folded))
    assert a["type"] == "concave", a
    q, _, iou, _ = quad_from_shape(_poly_mask(folded), a)
    assert np.abs(q - np.array([[100, 60], [400, 60], [420, 340], [80, 340]])).max() < 5
    # 모서리 하나가 접혀 잘림 (볼록 5각형)
    dog = [[100, 100], [330, 100], [400, 160], [400, 330], [100, 330]]
    a = analyze_outline(_poly_mask(dog))
    assert a["type"] == "multi_corner", a
    q, _, _, _ = quad_from_shape(_poly_mask(dog), a)
    assert np.abs(q - np.array([[100, 100], [400, 100], [400, 330], [100, 330]])).max() < 5


def test_notch_occluder_vs_shape():
    """홈 안 색으로 원인을 가린다: 손(피부색) = occluder, 배경색 = shape (접힘·찢김)."""
    from docscan.shape import analyze_outline, classify_notches, paper_reference
    img = np.full((400, 500, 3), (60, 90, 120), np.uint8)              # 나무색 배경
    paper = np.array([[80, 60], [420, 60], [420, 340], [80, 340]])
    cv2.fillPoly(img, [paper], (235, 235, 235))
    cv2.circle(img, (250, 340), 45, (150, 180, 230), -1)              # 아래 변을 가린 손가락 (피부색)
    m = np.zeros((400, 500), np.uint8)
    cv2.fillPoly(m, [paper], 1)
    cv2.circle(m, (250, 340), 45, 0, -1)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    d, _, _ = paper_reference(lab, paper)
    a = analyze_outline(m)
    kinds = [n["kind"] for n in classify_notches(lab, m, a["deep"], d)]
    assert kinds and set(kinds) == {"occluder"}, kinds
    # 같은 모양의 홈이지만 안이 배경색이면 종이 자체의 모양
    img2 = np.full((400, 500, 3), (60, 90, 120), np.uint8)
    cv2.fillPoly(img2, [paper], (235, 235, 235))
    cv2.circle(img2, (250, 340), 45, (60, 90, 120), -1)
    lab2 = cv2.cvtColor(img2, cv2.COLOR_BGR2LAB).astype(np.float32)
    kinds2 = [n["kind"] for n in classify_notches(lab2, m, a["deep"], d)]
    assert kinds2 and set(kinds2) == {"shape"}, kinds2


def test_shrink_when_side_runs_onto_background_object():
    """사각형 위쪽 변이 옆의 어두운 물체 위로 넘어가면 종이 색 마스크로 줄인다 (d06 같은 경우)."""
    import cv2 as _cv2
    from docscan.shape import shrink_check
    rng = np.random.default_rng(1)
    n = _cv2.resize(rng.normal(0, 1, (60, 260)).astype(np.float32), (500, 400), interpolation=_cv2.INTER_CUBIC)
    img = (np.array([40, 70, 110])[None, None] * (1 + 0.3 * n[..., None])).clip(0, 255).astype(np.uint8)
    cv2.fillPoly(img, [np.array([[0, 0], [500, 0], [500, 90], [0, 90]])], (60, 40, 30))   # 어두운 기기
    paper = np.array([[80, 90], [420, 90], [420, 360], [80, 360]])
    cv2.fillPoly(img, [paper], (235, 235, 235))
    bad = np.array([[80, 40], [420, 40], [420, 360], [80, 360]], np.float64)               # 위로 50px 넘어감
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    from docscan.shape import color_paper_mask
    q, info = shrink_check(img, lab, bad, color_paper_mask(img, bad))
    assert q is not None, info
    assert np.abs(q - paper).max() < 6, (q, info)


def _text_page(h=700, w=500):
    img = np.full((h, w, 3), 245, np.uint8)
    for i, y in enumerate(range(80, h - 60, 30)):
        cv2.putText(img, "scan text line %d" % i, (50, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    ink = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128
    return img, ink


def test_enhance_removes_shadow_and_crease_but_keeps_text():
    """(7차) 진한 그림자와 옅은 구김 선은 지우고 글자는 남긴다."""
    from docscan.enhance import enhance
    img, ink = _text_page()
    d = img.astype(np.float32)
    d[:, :200] *= 0.45                                                     # 왼쪽 그림자
    cv2.line(d, (0, 650), (499, 40), (215, 215, 215), 2)                   # 옅은 구김 선 (반사율 ~0.88)
    clean, binary, info = enhance(d.clip(0, 255).astype(np.uint8), crop=False)
    g = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    far = cv2.dilate(ink.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    assert g[far].mean() > 245 and g[far].std() < 12        # 그림자·구김이 남지 않은 흰 종이
    assert ((binary == 0) & ink).sum() / ink.sum() > 0.9     # 글자는 남는다


def test_enhance_clears_border_background_and_crops_margin():
    """(7차) 종이 마스크 밖의 테두리 배경은 지우고, 빈 여백은 잘라낸다 (글자는 잘리지 않음)."""
    from docscan.enhance import enhance
    img, ink = _text_page()
    paper = np.ones(img.shape[:2], np.uint8)
    paper[:, :30] = 0
    img[:, :30] = (40, 90, 140)                                            # 왼쪽 나뭇결 띠
    clean, binary, info = enhance(img, paper_mask=paper, crop=True)
    assert info.crop is not None
    x0, y0, x1, y1 = info.crop
    ys, xs = np.nonzero(ink)
    assert x0 <= xs.min() and y0 <= ys.min() and x1 > xs.max() and y1 > ys.max()
    assert x0 >= 30 or (binary[:, :30 - x0] == 255).all()   # 배경 띠는 남지 않는다


def test_enhance_keeps_printed_fills_but_removes_soft_shadow():
    """(7차 보강) 칠해진 회색·하늘색 면은 남기고, 부드러운 그림자는 지운다 (경계가 곧고 날카로운가로 가른다)."""
    from docscan.enhance import enhance
    h, w = 1400, 1000
    img = np.full((h, w, 3), 245, np.uint8)
    img[560:640, 80:920] = (235, 210, 185)                                 # 하늘색 머리줄 (BGR)
    img[760:960, 80:400] = (205, 205, 205)                                 # 회색 칸
    for y in list(range(120, 520, 40)) + [610, 820, 880, 940] + list(range(1040, 1300, 40)):
        cv2.putText(img, "scan text line", (100, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
    ink = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gain = 1 - 0.5 / (1 + np.exp(-(xx + 0.6 * yy - 1100) / 40))           # 부드러운 대각선 그림자
    d = (img.astype(np.float32) * gain[..., None]).clip(0, 255).astype(np.uint8)
    clean, binary, info = enhance(d, crop=False)
    g = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    assert info.fill_frac > 0.02
    blue = clean[575:600, 500:900].reshape(-1, 3).astype(np.float32).mean(0)
    assert blue[0] - blue[2] > 20                                         # 하늘색이 남는다 (B > R), 그림자 속에서도
    assert 170 < np.median(g[770:950, 260:390]) < 235                     # 회색 칸이 남는다
    far = cv2.dilate(ink.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    far[540:660] = False
    far[740:980, 60:420] = False
    assert g[far].mean() > 245                                            # 그림자는 지워진다
    assert ((binary == 0) & ink).sum() / ink.sum() > 0.9


def test_table_cells_recover_faint_cell_under_shadow():
    """(8차) 표 선 양쪽 밝기 비로 옅은 칸 음영(반사율 0.93)을 그림자 속에서도 찾는다."""
    from docscan.cells import table_cells
    h, w = 1400, 1000
    img = np.full((h, w, 3), 245, np.uint8)
    img[400:520, 100:400] = 228                                            # 옅은 회색 칸 (245 의 93%)
    for y in (400, 520, 640):
        cv2.line(img, (100, y), (900, y), (30, 30, 30), 2)
    for x in (100, 400, 900):
        cv2.line(img, (x, 400), (x, 640), (30, 30, 30), 2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gain = 1 - 0.4 / (1 + np.exp(-(xx - 500) / 120))                       # 오른쪽으로 어두워지는 조명
    d = (img.astype(np.float32) * gain[..., None]).clip(0, 255).astype(np.uint8)
    labels, colors, info = table_cells(d)
    gray = labels[460, 250]
    assert gray > 0 and 0.88 < colors[gray - 1].mean() < 0.98              # 회색 칸의 반사율
    assert labels[580, 700] == 0 or colors[labels[580, 700] - 1].mean() > 0.98   # 흰 칸은 칠하지 않는다


def test_border_objects_detects_colored_board_but_not_shadow():
    """(8차) 화면 테두리로 들어온 파란 판은 물체로, 무채색 그림자는 물체가 아닌 것으로 본다."""
    from docscan.enhance import border_objects, estimate_background
    img, ink = _text_page()
    img = img.copy()
    h, w = img.shape[:2]
    pts = np.array([[w - 150, 0], [w, 0], [w, 150]], np.int32)
    cv2.fillPoly(img, [pts], (180, 60, 20))                                # 오른쪽 위 파란 판
    d = img.astype(np.float32)
    d[:, :120] *= 0.5                                                      # 왼쪽 그림자
    d = d.clip(0, 255).astype(np.uint8)
    _, shade, _ = estimate_background(d)
    obj = border_objects(d, d.astype(np.float32) / np.maximum(shade, 1))
    assert obj[20, w - 20] == 1
    assert obj[:, :120].mean() < 0.01


def test_diagnose_types_on_synthetic_degradations():
    """(8차) 자동 진단: 그림자·잡음·흐림을 각각 알아본다 (깨끗한 페이지에서는 셋 다 아님)."""
    from docscan.enhance import enhance
    img, ink = _text_page()
    rng = np.random.default_rng(0)
    clean = enhance(img, crop=False)[2].types
    sh = img.astype(np.float32)
    sh[:, :250] *= 0.45
    noisy = img.astype(np.float32) + rng.normal(0, 8, img.shape)
    blurry = cv2.GaussianBlur(img, (0, 0), 2.0)
    t_sh = enhance(sh.clip(0, 255).astype(np.uint8), crop=False)[2].types
    t_no = enhance(noisy.clip(0, 255).astype(np.uint8), crop=False)[2].types
    t_bl = enhance(blurry, crop=False)[2].types
    assert not {"shadow", "noise", "blur"} & set(clean)
    assert "shadow" in t_sh and "noise" in t_no and "blur" in t_bl


def test_border_objects_keeps_colored_content_inside_paper_mask():
    """(9차) 종이 마스크 안의 색 덩어리(명함 모서리, 잡지 색 원)는 남기고, 종이 밖으로 걸친 물체만 지운다."""
    from docscan.enhance import border_objects, estimate_background
    img, ink = _text_page()
    img = img.copy()
    h, w = img.shape[:2]
    cv2.fillPoly(img, [np.array([[w - 150, 0], [w, 0], [w, 150]], np.int32)], (180, 60, 20))   # 인쇄된 삼각형
    cv2.circle(img, (0, h // 2), 70, (120, 150, 215), -1)                                       # 종이 밖에서 들어온 물체
    paper = np.ones((h, w), np.uint8)
    paper[h // 2 - 80:h // 2 + 80, :40] = 0                                                     # 물체 일부가 종이 밖
    _, shade, _ = estimate_background(img)
    r = img.astype(np.float32) / np.maximum(shade, 1)
    obj = border_objects(img, r, paper=paper)
    assert obj[20, w - 20] == 0
    assert obj[h // 2, 50] == 1


def test_split_panels_finds_collage_seams_but_not_single_page():
    """(9차) 서로 다른 사진을 이어 붙인 이음매(전 높이 1px 불연속)는 나누고, 표 선이 있는 한 장은 나누지 않는다."""
    from docscan.multi import split_panels
    rng = np.random.default_rng(0)
    a = cv2.GaussianBlur(rng.integers(60, 120, (400, 300, 3)).astype(np.uint8), (9, 9), 0)
    b = cv2.GaussianBlur(rng.integers(140, 220, (400, 300, 3)).astype(np.uint8), (9, 9), 0)
    boxes = split_panels(np.hstack([a, b]))
    assert len(boxes) == 2 and abs(boxes[0][2] - 300) <= 1
    page, _ = _text_page()
    page = page.copy()
    cv2.line(page, (250, 0), (250, 699), (0, 0, 0), 2)          # 세로 표 선: 양쪽이 같은 종이라 이음매가 아니다
    assert len(split_panels(page)) == 1


def test_enhance_ignores_tiny_paper_mask():
    """(9차) 종이 마스크가 펴진 영상의 30% 미만이면 (검출 실패) 무시해 빈 출력을 막는다."""
    from docscan.enhance import enhance
    img, ink = _text_page()
    paper = np.zeros(img.shape[:2], np.uint8)
    paper[:50, :50] = 1
    clean, _, info = enhance(img, paper_mask=paper, crop=False)
    g = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    assert any("ignored" in n for n in info.notes)
    assert (g[ink] < 128).mean() > 0.8


def test_enhance_graphic_page_keeps_color_regions():
    """(9차) 색 면이 대부분인 그림 위주 문서는 조명만 고치고 색 면을 지우지 않는다."""
    from docscan.enhance import enhance
    img, _ = _text_page()
    img = img.copy()
    cv2.rectangle(img, (0, 0), (499, 420), (60, 140, 220), -1)                  # 주황 바탕 그림
    cv2.circle(img, (250, 210), 120, (200, 80, 40), -1)
    clean, _, info = enhance(img, crop=False)
    assert info.graphic > 0.3 and any(n.startswith("graphic") for n in info.notes)
    lab_in = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(float)
    lab_out = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB).astype(float)
    assert np.abs(lab_out[100, 60, 1:] - lab_in[100, 60, 1:]).max() < 15     # 바탕 색이 유지된다
    assert np.abs(lab_out[210, 250, 1:] - lab_in[210, 250, 1:]).max() < 15


def test_cubic_sheet_identity_and_recovery():
    """(11차) 3차 곡면: θ = 0 이면 항등 맵, 3차원으로 휜 페이지의 줄에서 휨(α, β)을 되찾는다."""
    from docscan.cubic_sheet import Sheet, fit_sheet, invert, sheet_maps
    shape = (600, 450)
    mx, my = sheet_maps(np.zeros(7), shape)
    u, v = np.meshgrid(np.arange(450), np.arange(600))
    assert np.abs(mx - u).max() < 1e-3 and np.abs(my - v).max() < 1e-3
    th = np.array([0, 0, 0, 0, 0, 0.05, -0.55])            # 오른쪽이 말린 페이지
    sh = Sheet(shape)
    lines = []
    for Y in np.linspace(-240, 240, 14):
        X = np.linspace(-200, 200, 60)
        x, y = sh.project(th, X, np.full_like(X, Y))
        lines.append((x, y))
    tf, _ = fit_sheet(lines, shape)
    assert abs(tf[6] - th[6]) < 0.1 and abs(tf[5] - th[5]) < 0.1
    # 되돌린 페이지 좌표에서 줄이 수평이다
    X, Y = invert(sh, tf, lines[3][0], lines[3][1])
    assert np.ptp(Y) < 1.0


def test_multiview_bundle_and_flatten():
    """(12차) 휜 종이 위 점을 움직이는 카메라 4대로 투영 -> 번들 조정이 깊이를 되찾고, 원기둥 격자를 펴면 호 길이가 나온다."""
    import docscan.multiview as mv
    rng = np.random.default_rng(1)
    shape = (900, 700)
    K = mv.intrinsics(shape)
    # 원기둥 면: 깊이 Z = 1 - 0.08 cos(pi x)  (카메라 좌표, 기준 카메라 = 원점)
    N = 300
    X = rng.uniform(-0.25, 0.25, N); Y = rng.uniform(-0.3, 0.3, N)
    Z = 1.0 - 0.08 * np.cos(np.pi * X / 0.5)
    P = np.stack([X, Y, Z], 1)
    def proj(R, t):
        Q = P @ R.T + t
        return np.stack([K[0, 0] * Q[:, 0] / Q[:, 2] + K[0, 2], K[1, 1] * Q[:, 1] / Q[:, 2] + K[1, 2]], 1)
    x = proj(np.eye(3), np.zeros(3))
    obs = []
    for k in range(4):
        a = 2 * np.pi * k / 4
        t = 0.03 * np.array([np.cos(a), np.sin(a), 0.2])
        R = mv._rod(rng.normal(0, 0.02, 3))
        obs.append(proj(R, t) + rng.normal(0, 0.2, (N, 2)))
    par = mv.plane_parallax(x, obs)
    assert max(par) > mv.MIN_PARALLAX
    best = mv.reconstruct(x, obs, K)
    Ze = 1.0 / best[0]
    Z = Z[best[4]]
    assert np.corrcoef(Ze, Z)[0, 1] > 0.98
    assert best[3]["ba_rms"] < 0.5
    # 펼치기: 반원기둥 (반지름 1, 호 길이 pi) 격자
    gr, gc = 8, 25
    th = np.linspace(0, np.pi, gc)
    yy = np.linspace(0, 2, gr)
    T, Yg = np.meshgrid(th, yy)
    P3 = np.stack([np.cos(T), Yg, np.sin(T)], -1).reshape(-1, 3)
    q, strain = mv.flatten(P3, gr, gc)
    g = q.reshape(gr, gc, 2)
    width = np.linalg.norm(g[:, -1] - g[:, 0], axis=1).mean()
    assert strain < 0.01
    assert abs(width - np.pi) / np.pi < 0.02


# ---------------------------------------------------------------- (21차) 규칙: 게이트 통과 후보 우선 · 테두리 사각형
def test_outline_ok_accepts_missing_paper_mask():
    """(21차) 종이 마스크가 없어도 외곽 곡률 결과를 채택 여부를 판정할 수 있어야 한다.

    합성 책 페이지(data/synth_bookwarp) 를 Level 4 로 돌리면 before_paper 가 None 이 되는 경우가
    있었고, np.asarray(None) > 0 이 TypeError 로 전체 스캔을 죽였다.
    """
    from docscan.pipeline import _outline_ok
    img = np.full((200, 300, 3), 250, np.uint8)
    for y in range(40, 180, 24):
        cv2.line(img, (40, y), (260, y), (30, 30, 30), 3)
    ok, why = _outline_ok(img, None, img, None, {"d_top": 3.0, "d_bot": 3.0})
    assert ok is True
    assert why == "ok"


def test_frame_guard_rejects_border_quad_on_textured_background():
    """(21차) 이미지 테두리를 그대로 따진 사각형은 '종이가 화면을 채운다' 검사를 통과해야 한다."""
    from docscan.pipeline import _is_frame_quad, _paper_like_frame
    # 배경만 있는 사진: 테두리가 어두운 나뭇결 -> 종이로 보면 안 된다
    rng = np.random.default_rng(0)
    bg = np.zeros((400, 300, 3), np.uint8)
    bg[:] = (60, 90, 120)
    bg += rng.normal(0, 8, bg.shape).astype(np.int16).clip(-40, 40).astype(np.uint8)
    fq = np.array([[0, 0], [299, 0], [299, 399], [0, 399]], np.float32)
    assert _is_frame_quad(fq, bg.shape)
    assert not _paper_like_frame(bg)
    # 종이가 화면을 가득 채운 사진: 테두리가 밝고 채도가 낮다 -> 통과해야 한다
    paper = np.full((400, 300, 3), 245, np.uint8)
    assert _paper_like_frame(paper)


def test_gate_for_area_raises_bar_for_small_documents():
    """(21차) 작은 문서일수록 더 강한 경계 증거를 요구한다 (노이즈 사각형과 구분할 근거)."""
    from docscan.detect import GATE_QUALITY, MIN_AREA, gate_for_area
    assert gate_for_area(MIN_AREA) == GATE_QUALITY
    assert gate_for_area(0.05) > GATE_QUALITY
    assert gate_for_area(0.02) > gate_for_area(0.05)
    assert gate_for_area(0.40) == GATE_QUALITY      # 큰 문서는 기본 게이트


# ---------------------------------------------------------------- (17차) 규칙: 후보 선택에 종이 색 신뢰
def test_select_key_prefers_paper_colored_candidate():
    """(17차) 게이트를 넘지 못한 장에서는 점수 1위보다 '종이 색인' 후보를 고른다.

    DocUNet 22장은 대부분 게이트를 넘지 못한다. 그때 점수 1위는 표 셀·액자·가방처럼 경계는
    또렷하지만 종이가 아닌 사각형이었다. 종이 색 비율(fill) 이 0.5 미만이면 점수를 절반으로
    깎아 다시 줄세우니 22장 mean IoU 가 0.309 -> 0.428 로 올랐고 실사진 15장은 그대로다.
    """
    from docscan.detect import Candidate
    from docscan.pipeline import SELECT_FILL, _select_key
    good = Candidate(np.zeros((4, 2), np.float32), "a")
    good.support, good.contrast, good.fill = 0.9, 0.9, 0.90
    bad = Candidate(np.zeros((4, 2), np.float32), "b")
    bad.support, bad.contrast, bad.fill = 0.95, 0.95, 0.10
    assert bad.combined >= good.combined          # 점수만 보면 bad 가 이긴다
    assert _select_key(good) > _select_key(bad)   # 종이 색을 보면 good 이 이긴다
    mid = Candidate(np.zeros((4, 2), np.float32), "c")
    mid.support, mid.contrast, mid.fill = 0.9, 0.9, SELECT_FILL
    assert _select_key(mid) == pytest.approx(_select_key(good))


def test_enhance_keeps_gray_step_wedge():
    """(24차) 명도 단계 띠: 검정 → 흰색 12단계가 그림자 아래에서도 모두 단계로 남는다 (어두운 쪽이 검정으로, 옅은 쪽이
    흰색으로 뭉개지지 않는다). experiments/wedge_eval.py 의 small_border_shadow 장면."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    import wedge_eval as we
    from docscan.enhance import enhance
    img, boxes, rb, paper = we.scene("small", True, "shadow", np.random.default_rng(0))
    out, _, _ = enhance(img, crop=False)
    r = we.measure(out, boxes, rb, paper)
    assert r["merged"] == 0, r
    assert r["max_err"] < 0.06, r


def test_enhance_keeps_fine_bars_open():
    """(25차) 흐린 사진의 촘촘한 막대(주기 6~8px)는 회색 면이 아니다: 컬러 결과에서 틈이 흰색으로, 이진 결과에서 막대
    굵기가 그대로 남는다. 바코드 모듈(3px)도 하나도 틀리지 않는다. experiments/mtf_eval.py 의 blur1.0 장면."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    import mtf_eval as me
    from docscan.enhance import enhance
    ideal, groups, codes, tbox = me.draw_chart()
    img = me.camera(ideal, 1.0, 0.25, 2.0, np.random.default_rng(0))
    clean, binary, _ = enhance(img, crop=False)
    ideal1 = cv2.resize(ideal, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    r = me.measure(clean, binary, groups, codes, tbox, ideal1)
    for p in (6, 8, 10):
        assert r[f"v{p}_contrast"] > 0.9 and r[f"h{p}_contrast"] > 0.9, r
        assert r[f"v{p}_binerr"] < 0.05 and r[f"h{p}_binerr"] < 0.05, r
    assert r["ean3_clean"] == 0 and r["ean3_bin"] == 0, r
    assert r["text_bin_bias"] < 1.2, r


def test_fill_outside_paper_uses_paper_color_not_white():
    """(26차) 종이 모서리가 사진 밖으로 잘린 곳은 흰 삼각형으로 두지 않고 종이 가장자리 색으로 채운다 (cv19_16).

    사진 가장자리 색을 그대로 이어 붙이면(Replicate) 모서리에 걸린 펜·손이 줄지어 번지므로 (cv19_10),
    사진 안이면서 종이인 픽셀 중 가장 가까운 것의 색을 쓴다. 사진 안의 배경(펜·손)은 그대로 둔다.
    """
    from docscan.pipeline import _fill_outside_paper
    img = np.zeros((40, 60, 3), np.uint8)
    img[:] = (200, 190, 180)                     # 종이
    img[:, 40:] = (255, 255, 255)                # 사진 밖 (흰 채움)
    img[10:20, 30:36] = (10, 20, 120)            # 사진 안, 종이 위에 놓인 파란 펜
    paper = np.zeros((40, 60), np.uint8)
    paper[:, :40] = 1
    inphoto = np.zeros((40, 60), np.uint8)
    inphoto[:, :40] = 1
    out = _fill_outside_paper(img, paper, inphoto)
    assert tuple(out[5, 50]) == (200, 190, 180)          # 사진 밖 = 종이 가장자리 색
    assert tuple(out[5, 55]) == (200, 190, 180)
    assert tuple(out[15, 32]) == (10, 20, 120)           # 사진 안의 펜은 그대로
    assert tuple(out[30, 5]) == (200, 190, 180)          # 사진 안 종이도 그대로


def test_fill_outside_paper_keeps_white_without_paper_mask():
    from docscan.pipeline import _fill_outside_paper
    img = np.full((10, 10, 3), 255, np.uint8)
    paper = np.zeros((10, 10), np.uint8)      # 종이를 못 찾았다
    inphoto = np.zeros((10, 10), np.uint8)
    inphoto[:, :5] = 1
    out = _fill_outside_paper(img, paper, inphoto)
    assert (out == 255).all()                 # 흰색 그대로


# ---------------------------------------------------------------- (36차) 글줄 방향
def test_ordering_ambiguous_flags_the_45_degree_case():
    # cv19_14: x+y 최소와 y-x 최대가 같은 점에서 뽑혀 순서가 모호하다
    q = np.array([[623.1, 140.3], [1333.2, 390.5], [1099.0, 825.4], [183.7, 332.3]])
    assert ordering_ambiguous(q)
    assert not ordering_ambiguous(np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float))


def _bars_page(rows=40, cols=200):
    img = np.full((120, cols), 255, np.uint8)
    for y in range(10, 110, rows // 4):
        img[y:y + 3, 15:cols - 15] = 0
    return img


def test_vote_rotation_keeps_upright_text():
    from docscan.pipeline import _vote_rotation
    assert _vote_rotation(_bars_page()) == 0


def test_vote_rotation_stands_sideways_text_up():
    from docscan.pipeline import _vote_rotation
    # 90도 누운 글줄: 0도에서는 세로 막대라 글줄이 안 묶이고, 90도에서만 긴 가로줄이 된다
    assert _vote_rotation(np.rot90(_bars_page())) in (1, 3)


def test_vote_rotation_never_flips_180():
    from docscan.pipeline import _vote_rotation
    # 거꾸로 문서는 180도에서 글줄이 같게 잡힌다. 180도는 후보가 아니므로 0 또는 90도다.
    assert _vote_rotation(np.rot90(_bars_page(), 2)) in (0, 1, 3)


def test_select_key_mixes_region_evidence():
    """(33차) 게이트를 넘은 후보가 없을 때 GrabCut 영역 IoU 를 1/4 섞는다 (45_2: 몰딩 직선 대신 종이)."""
    from docscan.detect import Candidate
    from docscan.pipeline import _select_key
    lines = Candidate(np.zeros((4, 2), np.float32), "lsd")
    lines.support, lines.contrast, lines.fill, lines.region = 0.85, 0.73, 0.51, 0.27
    paper = Candidate(np.zeros((4, 2), np.float32), "grabcut")
    paper.support, paper.contrast, paper.fill, paper.region = 0.69, 0.69, 0.93, 0.76
    assert lines.quality > paper.quality            # 경계만 보면 직선 사각형이 이긴다
    assert _select_key(paper) > _select_key(lines)  # 영역을 섞으면 종이가 이긴다
