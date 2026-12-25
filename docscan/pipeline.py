"""레벨형 파이프라인.

싸고 확실한 방법부터 쓰고, 게이트(사각형 검증 + 외곽 직선 지지율)를 통과하면 그 자리에서 멈춘다.
막히면 한 단계씩 보정을 올린다.

Level 0: Gray, 블러, Canny, 윤곽선, approxPolyDP, 정렬, homography, 적응형 이진화 (검증 없음)
Level 1: + 평탄화 2종, 폴백(마스크, Hough, LSD, minAreaRect, 전체 프레임), 사각형 검증,
         GrabCut 종이 영역 IoU 로 후보 재선택 + 변 재적합
Level 2: + 텍스트 라인 2D 곡면 dewarp (차수는 라인 단위 교차검증)
Level 3: (없음, 기록과 분석)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import detect
from .refine import refine_quad_fullres
from .dewarp import dewarp_surface, paper_outlines, straightness, text_lines
from .boundary import upsample_mask
from .geometry import (IMAGE_INTERP, order_points, ordering_ambiguous, output_size, polygon_area,
                       validate_quad, warp)
from .preprocess import resize_max, scan_binarize, to_gray

DEFAULTS = dict(blur_k=5, low=50, high=150)

# 레벨 규칙 (13차): 레벨은 '그 결과를 만들기 위해 사진에서 확인해야 하는 것' 의 수로 정한다.
#   L1 사각형 하나  →  L2 종이 실루엣 위·아래(곡률)  →  L3 실루엣 전체와 사각형의 정합(변 다시 맞추기)
#   →  L4 글자 줄 4 개 이상(2차원 곡면)  →  L5 시차가 있는 프레임 둘 이상(3차원 곡면)
# 각 단계는 임시 결과를 만들고 자기 게이트(처짐·교차검증·재투영 오차)를 통과할 때만 아래 레벨 결과를 바꾼다.
# 그래서 높은 레벨은 낮은 레벨을 절대 망가뜨리지 않는다: 게이트가 거부하면 그 단계는 결과를 그대로 둔다.
GATE_QUALITY = detect.GATE_QUALITY  # (지지율 + 색 대비)/2 게이트
WORK_SIDE = 1000         # 검출은 긴 변 1000px 에서 수행


@dataclass
class ScanResult:
    level: int
    quad: np.ndarray | None          # 원본 좌표, 좌상-우상-우하-좌하
    stage: str                       # 어느 규칙에서 멈췄는가
    support: float = 0.0
    valid: bool = False
    reason: str = ""
    warped: np.ndarray | None = None
    scan: np.ndarray | None = None
    dewarp_info: dict = field(default_factory=dict)
    straight_before: dict = field(default_factory=dict)
    straight_after: dict = field(default_factory=dict)
    refine_info: dict = field(default_factory=dict)
    boundary_info: dict = field(default_factory=dict)
    outline_info: dict = field(default_factory=dict)   # (13차) Level 2: 외곽 곡률로 편 기록
    orient_info: dict = field(default_factory=dict)    # (36차) 글줄 방향으로 90도 누움을 고쳤는가
    expand_info: dict = field(default_factory=dict)
    paper_warped: np.ndarray | None = None   # (11차) 결과 좌표의 종이 마스크 (0/1)
    inphoto_warped: np.ndarray | None = None  # (11차) 결과 좌표에서 원래 사진 안인 곳 (0/1)
    paper_padded: np.ndarray | None = None   # (11차) 자르기 전 여백 결과 좌표의 종이 마스크 (평가용)
    inphoto_padded: np.ndarray | None = None
    clean: np.ndarray | None = None  # (7차) 후처리한 컬러 (그림자·배경·구김·노이즈 제거, 선명화, 여백 자르기)
    enhance_info: object = None
    steps: dict = field(default_factory=dict)  # 시각화용 중간 산출물 (작업 좌표)
    candidates: list = field(default_factory=list)


def _trace(key, img):
    """(29차) TRACE 가 켜져 있으면 중간 결과를 긴 변 1000 px 로 줄여 남긴다 (단계별 정답 비교용)."""
    if TRACE is not None and img is not None:
        TRACE[key] = resize_max(img, 1000)[0].copy()


def _paper_like_frame(small_bgr: np.ndarray, ring: float = 0.04, frac: float = 0.8) -> bool:
    """화면 테두리가 대부분 '밝고 채도 낮은' 종이 색인가? (배경 없이 문서만 찍힌 경우)"""
    h, w = small_bgr.shape[:2]
    r = max(2, int(ring * min(h, w)))
    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros((h, w), bool)
    mask[:r], mask[-r:], mask[:, :r], mask[:, -r:] = True, True, True, True
    s, v = hsv[..., 1][mask], hsv[..., 2][mask]
    return float(((s < 40) & (v > 170)).mean()) >= frac


ALL_RULES = ("flatten", "mask", "hough", "lsd", "region", "full_frame", "expand", "frame_guard",
             "paper_fill")
PAPER_MIN_FILL = 0.25    # 사각형 안쪽 중 '밝고 채도 낮은 종이 색' 의 최소 비율
SELECT_FILL = 0.50       # 이 비율 이상이면 종이로 믿고 점수를 깎지 않는다
# (33차) 게이트를 넘은 후보가 없을 때 GrabCut 영역 IoU 를 이 비율만큼 섞는다. 0 이면 17차 규칙 (경계만).
# 45_2: 기어 몰딩 직선(경계 0.79, 영역 낮음) 대신 종이 GrabCut 후보를 고른다. 0.5 는 영역 마스크가 틀린 14_2 를 망쳤다.
SELECT_REGION_W = 0.25


def _select_key(c) -> float:
    """(17차) 후보를 고르는 기준: 경계 점수 × 종이 색 신뢰. (33차) 영역 증거를 조금 섞는다."""
    b = c.quality
    if SELECT_REGION_W > 0 and c.region is not None:
        b = (1 - SELECT_REGION_W) * c.quality + SELECT_REGION_W * c.region
    return b * (1.0 if c.fill >= SELECT_FILL else 0.5)


def paper_fill(image_bgr: np.ndarray, quad, s_max: int = 70, v_min: int = 110,
                erode: int = 15) -> float:
    """사각형 안쪽(테두리를 조금 깎은 영역)이 종이 색인 비율.

    문서는 대부분 밝고 채도가 낮다. 이 비율이 너무 낮으면 사각형이 종이가 아니라
    다른 물건(색색의 그물망 가방, 풀밭, 간판)을 덮고 있다는 뜻이다.
    """
    h, w = image_bgr.shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(quad, np.float64)).astype(np.int32)], 1)
    k = max(3, int(erode) | 1)
    m = cv2.erode(m, np.ones((k, k), np.uint8))
    if int(m.sum()) < 200:
        return 0.0
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    sel = m > 0
    s, v = hsv[..., 1][sel], hsv[..., 2][sel]
    return float(((s < s_max) & (v > v_min)).mean())


def _is_frame_quad(quad, shape, tol: float = 0.02) -> bool:
    """사각형 네 꼭짓점이 이미지 테두리와 거의 일치하는가 (면적 80% 이상)."""
    h, w = shape[:2]
    q = np.asarray(quad, np.float64)
    ref = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)
    return bool(np.abs(q - ref).max() <= tol * max(h, w))


def detect_quad(small_bgr: np.ndarray, level: int = 1, blur_k: int = 5, low: int = 50, high: int = 150,
                rules: tuple[str, ...] = ALL_RULES):
    """작업 해상도에서 문서 사각형을 찾는다. (quad, stage, quality, valid, reason, steps, cands)

    rules 로 Level 1 폴백을 하나씩 켜고 끌 수 있다 (규칙 누적 실험용).
    """
    q0, steps = detect.detect_level0(small_bgr, blur_k, low, high)
    if level <= 0:
        if q0 is None:
            return None, "L0:none", 0.0, False, "no_4pt_contour", steps, []
        ok, why = validate_quad(q0, small_bgr.shape)
        return q0, "L0:contour", 0.0, ok, why, steps, []

    scorer = detect.QuadScorer(small_bgr)
    steps["ref_edges"] = scorer.ref
    # Level 0 결과가 게이트를 통과하면 바로 멈춘다.
    if q0 is not None:
        c0 = scorer.evaluate(detect.Candidate(q0, "contour"))
        if c0.valid and c0.quality >= detect.gate_for_area(c0.area_ratio) and not (
                "frame_guard" in rules and _is_frame_quad(q0, small_bgr.shape)
                and not _paper_like_frame(small_bgr)):
            return q0, "L0:contour", c0.quality, True, "ok", steps, [c0]
    cands, more = detect.level1_candidates(small_bgr, blur_k, low, high, scorer=scorer,
                                           use_flatten="flatten" in rules, use_mask="mask" in rules,
                                           use_hough="hough" in rules, use_lsd="lsd" in rules)
    steps.update(more)
    cands = detect.score_candidates(cands, scorer)
    if "region" in rules:
        cands, pmask = detect.region_stage(small_bgr, cands, scorer,
                                           trust_support="region_trust" in rules)
        if pmask is not None:
            steps["paper_mask"] = pmask * 255
    good = [c for c in cands if c.valid]
    # 게이트를 넘은 후보 중 가장 위인 것을 고른다. 영역 단계가 순위를 다시 매기면서
    # 게이트를 넘은 후보가 밀릴 수 있어서, '1위가 게이트를 넘는가' 가 아니라
    # '게이트를 넘은 후보가 있는가' 로 판정한다. (14_2: 정답 후보 품질 0.76 이 0.66 짜리에 밀렸다)
    passing = [c for c in good if c.combined >= detect.gate_for_area(c.area_ratio)]
    if passing:
        pick = passing[0]           # 순위(점수) 순서 그대로: 같은 게이트면 품질·면적이 좋은 후보
    else:   # 게이트를 넘은 후보가 없으면 점수 순위 1위를 실패 사례로 돌려준다.
        # 작은 후보는 강한 증거가 있을 때만 쓰므로, 실패 사례에서는 보통 크기 후보를 우선한다.
        pool = [c for c in good if c.area_ratio >= detect.MIN_AREA] or good
        # (17차) 점수 1위 대신 '종이 색으로 믿을 수 있는' 후보를 고른다.
        # 게이트를 넘지 못한 장(실사진 문서 대부분)에서는 점수 1위가 표 셀·액자·가방처럼
        # 경계는 또렷하지만 종이가 아닌 사각형인 경우가 많다. 사각형 안이 종이 색인 비율(fill)이
        # 0.5 이상이면 점수를 그대로 두고, 아니면 절반으로 깎아 다시 줄세운다.
        # DocUNet 22장 mean IoU 0.309 -> 0.428, 실사진 15장 0.940 그대로.
        for c in pool:
            if c.fill < 0:
                c.fill = paper_fill(small_bgr, c.quad)
        pick = max(pool, key=_select_key) if pool else None
    if pick is not None and passing:
        c = pick
        # frame_guard: 이미지 테두리를 그대로 따진 사각형은 '종이가 화면을 채운다'는
        # 검사까지 통과해야 한다. 배경만 있는 사진에서 테두리를 문서로 삼는 오류를 막는다.
        if "frame_guard" in rules and _is_frame_quad(c.quad, small_bgr.shape) \
                and not _paper_like_frame(small_bgr):
            return c.quad, f"L1:{c.method}(frame_quad)", c.combined, False, "frame_quad", steps, cands
        if "paper_fill" in rules and paper_fill(small_bgr, c.quad) < PAPER_MIN_FILL:
            return c.quad, f"L1:{c.method}(not_paper)", c.combined, False, "not_paper", steps, cands
        return c.quad, f"L1:{c.method}", c.combined, True, "ok", steps, cands
    if "full_frame" in rules and _paper_like_frame(small_bgr):
        h, w = small_bgr.shape[:2]
        fq = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        return fq, "L1:full_frame", 0.0, True, "paper_fills_frame", steps, cands
    if good:  # 게이트 미달이지만 그나마 나은 후보 (실패로 기록)
        c = pick
        return c.quad, f"L1:{c.method}(below_gate)", c.combined, False, "below_gate", steps, cands
    return None, "L1:none", 0.0, False, "no_valid_candidate", steps, cands


def _boundary_step(image_bgr, small, s, quad, mask_small, wr):
    """Level 2 (1): 종이 외곽선 전체로 편다 (docscan.boundary). 마스크가 사각형과 맞지 않으면 건너뛴다."""
    from .boundary import boundary_warp, upsample_mask
    from .detect import _clipped_iou
    from .region import grabcut_paper_mask
    q_small = np.asarray(quad, np.float64) * s
    if mask_small is None:
        mask_small = grabcut_paper_mask(small, q_small)
    if mask_small is None:
        return wr, {"applied": False, "reason": "no_mask"}
    m01 = (mask_small > 0).astype(np.uint8)
    iou = _clipped_iou(q_small, m01)
    if iou < BOUNDARY_MIN_IOU:
        return wr, {"applied": False, "reason": "mask_disagrees", "iou": round(iou, 3)}
    # 좌우 경계는 항상 쓴다 (텍스트 라인으로는 못 재는 가로 변위). 위아래 경계는 세로 변위를 텍스트 라인 곡면이
    # 더 정확히 재므로, 라인이 모자라 곡면을 못 쓸 때(그림, 전단지)만 쓴다. (합성 실험: 13.3절)
    n_lines = len(text_lines(scan_binarize(wr)))
    sides = ("left", "right") if n_lines >= 4 else ("top", "bottom", "left", "right")
    mfull = upsample_mask(m01, image_bgr.shape)
    out, info = boundary_warp(image_bgr, quad, mfull, (wr.shape[1], wr.shape[0]), sides=sides)
    pw, _ = boundary_warp(mfull * 255, quad, mfull, (wr.shape[1], wr.shape[0]), interp=cv2.INTER_NEAREST,
                          sides=sides, border=0)
    fr, _ = boundary_warp(_photo_frame(image_bgr.shape) * 255, quad, mfull, (wr.shape[1], wr.shape[0]),
                          interp=cv2.INTER_NEAREST, sides=sides, border=0)
    info.update(applied=True, iou=round(iou, 3), n_lines=n_lines, sides=list(sides), paper_w=(pw > 127).astype(np.uint8),
                inphoto_w=(fr > 127).astype(np.uint8), mask_full=mfull)
    return out, info


BOUNDARY_MIN_IOU = 0.85
BOUNDARY_BOW_SLACK = 0.05  # 처짐 측정 잡음 (같은 이미지 재측정 차이 수준)
FLAT_BEND = 0.01           # (35차) 종이 변·외곽의 휨이 종이 크기의 이 비율 미만이면 평평한 종이로 보고 L3 경계 보정(과, 검출이 유효하면 L2 외곽 곡률)을 하지 않는다
OUTLINE_MIN_AREA = 0.6     # (15차) 외곽 곡률 뒤 종이 면적이 이 비율 미만이면 파편이므로 채택하지 않는다
# (10차) 곡면 dewarp 채택: 라인 단위 교차검증 오차(보지 않은 라인의 곧기)가 '펴지 않음'보다 이만큼 작을 때.
# 처짐(bow, 라인마다 2차식)만 보면 물결처럼 요동치는 줄과 다단 편집의 짧은 줄은 거의 0 으로 재져 켜지지 않았다.
KEEP_FLAT_ASPECT = True  # (29차) 외곽선·경계·곡면 단계가 바꾼 종횡비를 원근 보정(사영 추정)의 종횡비로 되돌린다
ASPECT_TOL = 0.01         # 이 안의 차이는 그대로 둔다
ASPECT_MAX_CHANGE = 0.2   # 이보다 크게 바뀌었으면 단계가 일부러 종이를 다시 잡은 것으로 보고 그대로 둔다
PITCH_EVEN = True         # (31차) L4: 줄 간격을 y 방향으로 고른다 (dewarp.pitch_profile). 곡면 펴기 채택과 상관없이
TRACE = None              # (29차) 평가용: dict 를 넣으면 단계별 중간 결과(줄인 영상)를 남긴다. 평소에는 None
DEWARP_GAIN = 1.6         # flat_err / cv_err 비
DEWARP_MIN_GAIN = 0.4     # flat_err - cv_err (높이 1000 기준 px)
DEWARP_MIN_FLAT_ERR = 0.0  # (29차) 펴기 전 라인 오차 하한(높이 1000 기준). 재 보니 정답과 가까워지는 문턱이 없어 끔 (README 6.8)
DEWARP_USE_BOW = True     # 자기 채점(처짐 감소)으로도 채택. (29차) DocUNet 에서 이 경로만으로 채택된 장은 1 장(50_2, 악화),
                          # 과제 cv19_02(구겨짐)는 이 경로로 조금 나아져 둔다
OUTLINE_LINES = True      # (11차) 곡면 맞춤에 종이 위/아래 외곽선을 더한다
OUTLINE_PADDED = True     # (11차) 여백을 두고 펴고 종이 외곽으로 자른다


INNER_SIDE = 0.7   # (23차) 화면을 채운 종이: 화면 안쪽 변마다 이 비율 이상이 경계(엣지) 위에 있어야 한다
INNER_REACH = 0.15  # (23차) 그리고 꼭짓점이 화면 밖으로 긴 변의 이 비율 넘게 나가지 않아야 한다
                    #        (DocUNet 10_1: 물병 위 종이 대신 탁자 전체가 화면 높이의 33% 밖까지 뻗은 사각형으로 통과했다)


def _inner_sides_ok(small_bgr: np.ndarray, quad, tol: float = 3.0, margin: int = 4) -> tuple[bool, list]:
    """(23차) 사각형의 변 중 화면 안쪽에 놓인 변(표본의 절반 이상이 화면 안, 테두리에서 margin 넘게 떨어짐)만
    경계 지지율을 잰다. 안쪽 변이 하나 이상이고 모두 INNER_SIDE 이상이며, 꼭짓점이 화면 밖으로 INNER_REACH 넘게
    나가지 않고, 안이 종이 색이면 통과. 반환 목록의 마지막 값은 화면 밖으로 나간 정도."""
    h, w = small_bgr.shape[:2]
    ref = detect.reference_edges(to_gray(small_bgr))
    dist = cv2.distanceTransform(255 - ref, cv2.DIST_L2, 3)
    q = order_points(np.asarray(quad, np.float32))
    sups = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        pts = detect._side_samples(a, b, 2.0)
        inside = (pts[:, 0] >= margin) & (pts[:, 0] < w - margin) & (pts[:, 1] >= margin) & (pts[:, 1] < h - margin)
        if inside.mean() < 0.5:
            continue   # 화면 테두리를 따라가거나 화면 밖으로 나간 변
        p = pts[inside].round().astype(int)
        sups.append(round(float((dist[p[:, 1], p[:, 0]] <= tol).mean()), 3))
    reach = max(float(np.max(-q[:, 0])), float(np.max(q[:, 0] - (w - 1))),
                float(np.max(-q[:, 1])), float(np.max(q[:, 1] - (h - 1))), 0.0) / max(h, w)
    ok = bool(sups) and min(sups) >= INNER_SIDE and reach <= INNER_REACH and \
        paper_fill(small_bgr, q) >= PAPER_MIN_FILL
    return ok, sups + [round(reach, 3)]


ORIENT_MIN_LINES = 3      # 회전을 바꾸려면 최소 이만큼의 긴 글줄이 있어야 한다
ORIENT_MIN_GAIN = 1.5     # 0도 보다 글줄이 이 배 이상 많아야 돌린다 (1~2줄 차이는 노이즈다)


def _vote_rotation(binary: np.ndarray, quad=None) -> int:
    """글줄이 가장 많은 90도 회전(0/1/3)을 고른다. 180도는 판단하지 않는다.

    글줄 구조는 180도 회전과 90도/270도 교체에 대해 대칭이다. 그래서 이 투표로는
    '가로글이 세로로 누웠는가'만 알 수 있고 '어느 쪽이 위인가'는 모른다. 180도를 고르면
    글자가 거꾸로 된 결과를 만들므로(22_2·42_2·6_1) 후보에서 아예 뺀다.
    90도와 270도가 동률이면(둘 다 글줄이 많다) 사진에서 더 위에 있는 변이 결과의 윗변이
    되도록 고른다 — 카메라를 대략 수평으로 들고 찍었다는 가정이다.
    """
    counts = {}
    for k in (0, 1, 3):
        b = np.rot90(binary, k) if k else binary
        counts[k] = sum(1 for xs, _ in text_lines(b) if len(xs) >= 8)
    best = max(counts.values())
    if best < max(ORIENT_MIN_LINES, ORIENT_MIN_GAIN * counts[0]):
        return 0
    cands = [k for k in (1, 3) if counts[k] == best]
    if len(cands) > 1 and quad is not None:
        q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
        cands.sort(key=lambda k: float(np.mean([q[k % 4][1], q[(k + 1) % 4][1]])))
    return cands[0] if cands else 0


def _rotate_result(res: "ScanResult", k: int) -> None:
    """결과 좌표계의 영상들을 k*90 도 돌린다. 꼭짓점(원본 좌표)은 그대로 둔다."""
    if not k:
        return
    for name in ("warped", "scan", "clean", "paper_warped", "inphoto_warped",
                 "paper_padded", "inphoto_padded"):
        im = getattr(res, name, None)
        if im is not None:
            setattr(res, name, np.rot90(im, k))
    res.orient_info["rot"] = 90 * k


def scan(image_bgr: np.ndarray, level: int = 4, blur_k: int = 5, low: int = 50, high: int = 150,
         aspect_mode: str = "auto", straight_thr: float = 2.0, rules: tuple[str, ...] = ALL_RULES,
         enhance_output: bool = True) -> ScanResult:
    """이미지 한 장을 지정 레벨까지 처리한다.

    레벨: 0 = 윤곽선만, 1 = 평탄화·폴백·GrabCut·원본 해상도 정밀화, 2 = 종이 위·아래 외곽 곡률로 펴기,
    3 = 종이 외곽선 경계 보정(Coons 패치), 4 = 글줄 곡면으로 펴기(한 장 기준 최고 품질).
    여러 프레임의 시차로 펴기는 scan_multiview 다.
    """
    small, s = resize_max(image_bgr, WORK_SIDE)
    quad_s, stage, sup, valid, reason, steps, cands = detect_quad(small, level, blur_k, low, high, rules)
    res = ScanResult(level=level, quad=None, stage=stage, support=sup, valid=valid, reason=reason,
                     steps=steps, candidates=cands)
    if quad_s is None:
        return res
    if level >= 1 and "expand" in rules:
        # 종이 마스크 가설 3개(사각형/배경/색) 중 하나를 고르고 외곽 유형(화면 밖, 접힘 등)을 판정한다.
        # 고른 사각형이 종이 일부(표, 접힌 면 하나, 화면 밖으로 이어진 종이 안의 표)면 종이 전체로 바꾼다.
        from .shape import resolve
        pm = steps.get("paper_mask")
        q2, bm, res.expand_info = resolve(small, quad_s, None if pm is None else (pm > 0).astype(np.uint8))
        if q2 is not None:
            quad_s = q2
            steps["paper_mask"] = (bm * 255).astype(np.uint8)
            res.stage = stage + "+expand"
            # (23차) 화면을 채운 종이 (cv19_20 콜라주 8번: 종이 아래·오른쪽이 사진 밖): 관문 품질은 네 변의 경계 증거를
            # 재는데, 화면 테두리에 걸친 변에는 경계가 있을 수 없어 품질이 낮다. 화면 안쪽의 변만 다시 잰다.
            if not res.valid and res.reason == "below_gate" and \
                    (res.expand_info.get("shape") or {}).get("type") == "fills_frame":
                ok, sup_in = _inner_sides_ok(small, quad_s)
                res.expand_info["inner_sides"] = sup_in
                if ok:
                    res.valid, res.reason = True, "fills_frame_sides"
                    res.stage = res.stage.replace("(below_gate)", "")
    amb = ordering_ambiguous(quad_s / s)
    quad = order_points(quad_s / s)
    if level >= 1:
        # 원본 해상도에서 변을 다시 맞춘다 (화면 밖 꼭짓점은 변 각도 오차에 민감하다).
        quad, res.refine_info = refine_quad_fullres(image_bgr, quad)
    res.quad = quad
    warped, _ = warp(image_bgr, quad, mode=aspect_mode)
    # 출력이 너무 크면 줄인다 (긴 변 2000px)
    wr, _ = resize_max(warped, 2000)
    _trace("flat", wr)
    flat_ratio = wr.shape[1] / wr.shape[0]
    paper_w = _paper_in_warped(image_bgr, s, quad, steps.get("paper_mask"), wr.shape, aspect_mode)
    inphoto_w = _inphoto_warped(image_bgr.shape, quad, wr.shape, aspect_mode)
    if level >= 2:
        # (13차) Level 2: 종이 위·아래 외곽선의 곡률로 편다. 글자 줄이 없어도 되므로 그림·표 페이지에도 쓸 수 있다.
        try:
            res.outline_info = _outline_step(image_bgr, quad, wr, aspect_mode, steps, small, s)
        except Exception as e:   # (15차) 어떤 단계도 전체 스캔을 죽이지 않는다 (v0.8.0·v0.8.1 의 bmask 크래시)
            res.outline_info = {"applied": False, "error": repr(e)}
        if res.outline_info.get("applied"):
            # 레벨 규칙: 한 단계는 '임시 결과' 를 만들고, 글자 줄로 재서 더 나빠지지 않았을 때만 아래 레벨 결과를
            # 바꾼다. 글자 줄이 없으면(그림·표) 비교할 수 없으므로 종이가 크게 줄지 않았는지로만 본다.
            cand, cp, ci = res.outline_info["img"], res.outline_info["paper_w"], res.outline_info["inphoto_w"]
            _trace("outline", cand)
            ok, why = _outline_ok(wr, paper_w, cand, cp, res.outline_info, flat_gate=res.valid)
            res.outline_info["accepted"] = ok
            if ok:
                wr, paper_w, inphoto_w = cand, cp, ci
            else:
                res.outline_info["reason"] = why
    if level >= 3:   # Level 3: 종이 외곽으로 변(사각형)을 다시 맞춘다 (옛 Level 2)
        try:
            wb, binfo = _boundary_step(image_bgr, small, s, quad, steps.get("paper_mask"), wr)
        except Exception as e:   # (15차) 단계 격리: 경계 보정이 죽으면 아래 단계 결과를 그대로 쓴다
            wb, binfo = None, {"applied": False, "error": repr(e)}
        if binfo.get("applied"):
            _trace("boundary", wb)
            # 텍스트 라인으로 잴 수 있으면 처짐이 커지지 않을 때만 채택한다 (d08, d14 에서 경계 보정이 처짐을 키웠다).
            b0 = straightness(scan_binarize(wr))["bow"]
            b1 = straightness(scan_binarize(wb))["bow"]
            binfo.update(bow_before=b0, bow_after=b1)
            bends = [binfo[k]["bend"] for k in ("top", "bottom", "left", "right")
                     if isinstance(binfo.get(k), dict) and binfo[k].get("used") and binfo[k].get("bend") is not None]
            binfo["max_bend"] = round(max(bends) / min(wr.shape[:2]), 4) if bends else 0.0
            if b0 is not None and b1 is not None and b1 > b0 + BOUNDARY_BOW_SLACK:
                binfo["accepted"] = False
            elif binfo["max_bend"] < FLAT_BEND:
                # (35차) 변이 모두 곧으면(평평한 종이) 경계 보정을 하지 않는다. Coons 혼합은 곧은 변에서도 쌍선형이라
                # 원근의 직선을 휘고, 화면 밖 구간은 끝값을 유지해 꺾였다 (cv19_01 왼쪽 아래).
                binfo["accepted"], binfo["reason"] = False, "flat_sides"
            else:
                binfo["accepted"] = True
                wr = wb
                paper_w = binfo.pop("paper_w", None)
                inphoto_w = binfo.pop("inphoto_w", None)
                if res.outline_info.get("applied"):
                    # 바닥 영상이 바뀌었으니 Level 2 를 그 위에 다시 놓는다 (Level 3 ⊇ Level 2).
                    o2 = _outline_step(image_bgr, quad, wr, aspect_mode, steps, small, s,
                                       sides=binfo.get("sides"), mask_full=binfo.get("mask_full"))
                    if o2.get("applied"):
                        # (15차) 경계 보정 위에 다시 놓을 때도 같은 관문을 지난다. 예전에는 검증 없이 바로
                        # 바꿔 넣어, 644×883 페이지가 293×589 파편으로 바뀌어도 채택됐다.
                        ok2, why2 = _outline_ok(wr, paper_w, o2["img"], o2["paper_w"], res.outline_info,
                                               flat_gate=res.valid)
                        res.outline_info["after_boundary"] = bool(ok2)
                        if ok2:
                            wr = o2.pop("img"); paper_w = o2.pop("paper_w"); inphoto_w = o2.pop("inphoto_w")
                        else:
                            res.outline_info["reason"] = why2
        binfo.pop("paper_w", None)  # 거부됐으면 버린다 (결과 기록에 큰 배열을 남기지 않음)
        binfo.pop("inphoto_w", None)
        bmask = binfo.pop("mask_full", None)
        res.boundary_info = binfo
    res.warped = wr
    _trace("pre_dewarp", wr)
    dw_fill = None
    binary = scan_binarize(wr)
    res.straight_before = straightness(binary)
    # (36차) 꼭짓점 순서가 모호해 각도 폴백을 쓴 경우, 글줄 방향으로 90도 누움을 다시 확인한다.
    # 기하만으로는 4_1·45_1 처럼 영수증이 옆으로 누운 채로 나온다. 글줄은 가로/세로를 구분해 주므로
    # 여기서만 (모호한 6장) 적용하고, 180도는 글줄 구조가 대칭이라 판단하지 않는다.
    rot = _vote_rotation(binary, quad) if amb else 0
    res.orient_info = {"ambiguous": bool(amb), "rot": 90 * rot, "applied": bool(rot)}
    if level >= 4:   # Level 4: 텍스트 라인 2D 곡면으로 펴기 (Level 3 까지는 외곽·변 보정)
        sb = res.straight_before
        # (11차) 여백을 두고 편다: 종이가 사각형 밖으로 볼록하게 나간 곳의 외곽선도 보이도록.
        # 종이 위/아래 외곽선을 글자 줄과 함께 '펴지면 곧아야 할 선'으로 맞추고, 펴진 뒤 종이 외곽으로 자른다.
        pv = None
        if OUTLINE_PADDED and steps.get("paper_mask") is not None:
            mfull = bmask if (bmask is not None and res.boundary_info.get("accepted")) else \
                upsample_mask((steps["paper_mask"] > 0).astype(np.uint8), image_bgr.shape)
            try:
                pv = _padded_views(image_bgr, quad, wr.shape, aspect_mode, mfull,
                                   res.boundary_info.get("sides") if res.boundary_info.get("accepted") else None)
            except Exception as e:   # (15차) 단계 격리
                pv, steps["padded_error"] = None, repr(e)
        if pv is not None:
            try:
                outl = paper_outlines(pv["paper"], pv["inphoto"]) if OUTLINE_LINES else None
            except Exception as e:   # (15차) 단계 격리
                outl, steps["outline_error"] = None, repr(e)
            res.paper_padded, res.inphoto_padded = pv["paper"], pv["inphoto"]
            H0, W0 = wr.shape[:2]
            lim = CROP_MAX * min(W0, H0)
            box = (pv["pad"] - lim, pv["pad"] - lim, pv["pad"] + W0 - 1 + lim, pv["pad"] + H0 - 1 + lim)
            try:
                dw, info, maps = dewarp_surface(pv["img"], return_maps=True, outlines=outl, line_region=pv["region"],
                                                keep_box=box)
            except Exception as e:   # (15차) 단계 격리: 곡면 펴기가 죽으면 보정 없는 결과를 쓴다
                dw, info, maps = None, {"applied": False, "error": repr(e)}, None
        else:
            try:
                dw, info, maps = dewarp_surface(wr, return_maps=True)
            except Exception as e:
                dw, info, maps = None, {"applied": False, "error": repr(e)}, None
        if info.get("applied"):
            k = 1000.0 / wr.shape[0]
            e1, e0 = info["cv_err"] * k, info["flat_err"] * k
            # (10차) 보지 않은 라인에서 곧기가 확실히 나아지면 채택 (자기 채점이 아님).
            cv_ok = e0 >= DEWARP_GAIN * e1 and e0 - e1 >= DEWARP_MIN_GAIN
            if pv is not None:
                # 여백 영상 맵과 원본 읽기 맵을 합쳐 원본에서 한 번만 읽고, 펴진 종이 외곽으로 자른다.
                mx = cv2.remap(pv["mx"], maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                my = cv2.remap(pv["my"], maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                pd = cv2.remap(pv["paper"], maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
                ipd = cv2.remap(pv["inphoto"], maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
                full = (pd, ipd)
                y0, y1, x0, x1 = _paper_crop(pd, ipd, pv["pad"], wr.shape, info)
                dw = cv2.remap(image_bgr, mx[y0:y1, x0:x1], my[y0:y1, x0:x1], IMAGE_INTERP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
                pd, ipd = pd[y0:y1, x0:x1], ipd[y0:y1, x0:x1]
            _trace("dewarp", dw)
            b2 = scan_binarize(dw)
            after = straightness(b2)
            # 예전 기준: 처짐이 크고 (straight_thr) 펴서 줄어들면 채택.
            bow_ok = (sb["bow"] is not None and sb["bow"] > straight_thr
                      and after["bow"] is not None and after["bow"] < sb["bow"])
            # '펴고 나서 처짐이 커지면 버림' 은 넣지 않는다: 펴면 기울었던 라인이 새로 잡혀 라인 집합이 달라지므로
            # 전후 처짐을 비교할 수 없다 (cv19_10: 라인 11 → 19 개, 처짐 0.37 → 1.12 인데 눈으로는 곧아졌다).
            # (29차) 이미 거의 곧은 장을 펴면 나빠진 예(33_1, 57_1)가 있어 하한을 시험했으나, 같은 범위에
            # 펴서 나아진 장(59_2, 12_1, 34_2, 26_1)이 섞여 쪽 단위 교차검증에서 오히려 나빴다. 기본 0 (끔).
            flat_ok = e0 >= DEWARP_MIN_FLAT_ERR
            info.update(cv_gain=round(e0 - e1, 3), cv_ok=bool(cv_ok), bow_ok=bool(bow_ok), flat_ok=bool(flat_ok))
            info["accepted"] = bool((cv_ok and flat_ok) or (DEWARP_USE_BOW and bow_ok))
            if info["accepted"]:
                res.warped, binary = dw, b2
                if pv is not None:
                    dw_fill = _fill_outside_paper(dw, pd, ipd)   # (26차) 사진 밖은 종이 가장자리 색 (흰 삼각형 방지)
                    paper_w, inphoto_w = pd, ipd
                    res.paper_padded, res.inphoto_padded = full
                else:
                    if paper_w is not None:
                        paper_w = cv2.remap(paper_w, maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
                    if inphoto_w is not None:
                        inphoto_w = cv2.remap(inphoto_w, maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        res.dewarp_info = info
        if PITCH_EVEN:
            try:
                from .dewarp import pitch_profile, stretch_map
                sy, pinfo = pitch_profile(binary)
                if sy is not None:
                    h, w = res.warped.shape[:2]
                    mx, my = np.meshgrid(np.arange(w, dtype=np.float32), stretch_map(sy, h))
                    rm = lambda m, it, bd: None if m is None else cv2.remap(m, mx, my, it, borderMode=bd)  # noqa: E731
                    res.warped = rm(res.warped, IMAGE_INTERP, cv2.BORDER_REPLICATE)
                    binary = scan_binarize(res.warped)
                    paper_w = rm(paper_w, cv2.INTER_NEAREST, cv2.BORDER_REPLICATE)
                    inphoto_w = rm(inphoto_w, cv2.INTER_NEAREST, cv2.BORDER_REPLICATE)
                    dw_fill = rm(dw_fill, IMAGE_INTERP, cv2.BORDER_REPLICATE)
                    pinfo["applied"] = True
                res.dewarp_info["pitch"] = pinfo
            except Exception as e:   # 단계 격리
                res.dewarp_info["pitch"] = {"error": repr(e)}
            _trace("pitch", res.warped)
    if KEEP_FLAT_ASPECT and level >= 2:
        # (29차) 펴기 단계들은 결과 크기를 다시 정한다(종이 외곽으로 자르기, 곡면 격자). DocUNet 정답 60장에서
        # 이것이 종횡비 8% 초과 오류를 12 -> 20 장으로 늘렸다. 넓이는 두고 비율만 원근 보정의 것으로 되돌린다.
        h, w = res.warped.shape[:2]
        if ASPECT_TOL < abs((w / h) / flat_ratio - 1) < ASPECT_MAX_CHANGE:
            nw, nh = max(1, round((h * w * flat_ratio) ** 0.5)), max(1, round((h * w / flat_ratio) ** 0.5))
            res.warped = cv2.resize(res.warped, (nw, nh), interpolation=cv2.INTER_CUBIC)
            binary = scan_binarize(res.warped)
            near = lambda m: None if m is None else cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)  # noqa: E731
            paper_w, inphoto_w, dw_fill = near(paper_w), near(inphoto_w), \
                (None if dw_fill is None else cv2.resize(dw_fill, (nw, nh), interpolation=cv2.INTER_CUBIC))
            res.orient_info["aspect_restored"] = [round(w / h, 4), round(flat_ratio, 4)]
    res.straight_after = straightness(binary)
    res.scan = binary
    res.paper_warped, res.inphoto_warped = paper_w, inphoto_w
    if enhance_output and level >= 1:
        # 판정(처짐 등)은 위의 이진화로 끝났다. 출력만 후처리한다.
        from .enhance import enhance
        res.clean, res.scan, res.enhance_info = enhance(res.warped, paper_mask=paper_w)
    if dw_fill is not None:
        # (26차) 사진 밖(종이 모서리가 화면 밖으로 잘린 곳)은 종이 가장자리 색으로. 판정과 후처리는 흰 채움으로
        # 끝낸 뒤에만 바꾼다 (조명 추정이 모서리 색에 좌우되지 않게).
        res.warped = dw_fill
    _rotate_result(res, rot)
    return res


MV_BOW_OK = 1.0          # (12차 보완) 이 아래면 '곧다' (휜 것으로 보는 기준 2.0 의 절반)
MV_TEXT_REFINE = True    # (20차) L5 뒤에 글줄 기반 2D 곡면(L4) 을 한 번 더 얹는다


def sharpest(frames) -> int:
    """(12차) 가장 선명한 프레임 번호 (라플라시안 분산, 가운데 절반에서 고른다: 앞뒤 프레임이 모두 있게)."""
    n = len(frames)
    lo, hi = n // 4, max(n // 4 + 1, n - n // 4)
    def sharp(f):
        g = to_gray(resize_max(f, 800)[0])
        return float(cv2.Laplacian(g, cv2.CV_64F).var())
    return max(range(lo, hi), key=lambda i: sharp(frames[i]))


def scan_multiview(frames, ref: int | None = None, enhance_output: bool = True, focal=None, quad=None,
                   **kw) -> ScanResult:
    """(12차) Level 4: 기준 프레임을 Level 3 으로 스캔한 뒤, 앞뒤 프레임의 시차로 잰 3차원 곡면으로 다시 편다.

    시차가 없거나(카메라가 안 움직임) 품질 관문을 못 넘거나, 펴진 결과의 글줄이 Level 3 보다 더 휘었으면
    Level 3 결과를 그대로 쓴다. res.dewarp_info["multiview"] 에 판단 근거를 남긴다.
    quad: 기준 프레임의 꼭짓점을 직접 줄 때 (앱에서 손으로 고친 꼭짓점). 없으면 Level 3 검출 결과를 쓴다.
    """
    from .multiview import multiview_dewarp
    ref = sharpest(frames) if ref is None else ref
    res = scan(frames[ref], level=4, enhance_output=False, **kw)
    res.level = 5
    mv = {"ref": ref, "frames": len(frames)}
    q = quad if quad is not None else (res.quad if res.valid else None)
    if q is not None and len(frames) >= 2:
        out, info, _ = multiview_dewarp(frames, ref, order_points(np.asarray(q, np.float32)), focal=focal,
                                        return_maps=True)
        mv.update(info)
        if out is not None and info.get("ok"):
            b3 = scan_binarize(out)
            s3, s2 = straightness(b3), res.straight_after
            bow3, bow2 = s3.get("bow"), s2.get("bow")
            # 글줄이 없으면(그림·표) 비교 없이 채택. 있으면 Level 3 보다 1.2 배 넘게 휘지 않거나, 이미 곧아야(MV_BOW_OK) 한다.
            # (12차 보완) Level 3 는 글줄 곧기 자체를 맞추므로 휨 비교에서는 늘 이긴다: 정답 오차가 Level 4 가 훨씬 작은
            # 장면(wave_x: 5.43 -> 1.37)도 1.2 배 규칙만으로는 버려졌다. 휨은 실패(크게 휜 결과)를 거르는 데만 쓴다.
            mv["bow_L3"], mv["bow_L4"] = bow2, bow3
            mv["accepted"] = bool(bow3 is None or bow2 is None or bow3 <= max(1.2 * bow2 + 0.1, MV_BOW_OK))
            if mv["accepted"]:
                # (20차) L5 뒤에 글줄 기반 2D 곡면(L4) 을 한 번 더 — 3D 메시가 표현 못 한 고차 휨을 잡는다.
                # 사용자가 "다시 갤러리에서 불러오면 깨끗해진다" 고 본 효과를 파이프라인 안으로 옮긴 것.
                if MV_TEXT_REFINE:
                    dw, dinfo, _ = dewarp_surface(out, return_maps=True)
                    if dinfo.get("applied") and dinfo.get("accepted", True):
                        out, b3, s3 = dw, scan_binarize(dw), straightness(scan_binarize(dw))
                        mv["text_refine"] = True
                res.warped, res.scan, res.straight_after = out, b3, s3
                res.paper_warped = res.inphoto_warped = None
        else:
            mv["accepted"] = False
    else:
        mv["accepted"] = False
        mv["reason"] = "no valid quad" if len(frames) >= 2 else "single frame"
    res.dewarp_info = dict(res.dewarp_info, multiview=mv)
    if enhance_output:
        from .enhance import enhance
        res.clean, res.scan, res.enhance_info = enhance(res.warped, paper_mask=res.paper_warped)
    return res


OUTLINE_PAD = 0.06   # (11차) 여백 (결과 긴 변 비율)
CROP_MAX = 0.12      # 펴진 종이 외곽으로 자를 때 원래 테두리에서 이보다 멀리(짧은 변 비율) 옮기지 않는다


def _paper_from_photo(img: np.ndarray, inphoto: np.ndarray) -> np.ndarray | None:
    """(13차) 사진 안에서 종이(밝고 무색인 큰 면)를 다시 찾는다. 검출이 변을 직선으로 봤을 때 쓴다."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = (inphoto > 0).astype(np.uint8)
    if m.sum() < 0.2 * m.size:
        return None
    vals = g[m > 0]
    t = float(cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    if t is None:
        return None
    paper = ((g > t) & (m > 0)).astype(np.uint8)
    k = max(3, int(0.004 * max(g.shape)) | 1)
    paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(paper, 8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    keep = (lab == big).astype(np.uint8)
    if keep.sum() < 0.3 * m.sum():
        return None
    return cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def _outline_ok(before_img, before_paper, cand, cand_paper, info, flat_gate=False):
    """(15차) 외곽 곡률 결과를 채택해도 되는가.

    세 가지를 본다: ① 글자 줄이 더 나빠지지 않았나 ② 검증할 글자 줄이 있는가 ③ 종이가 크게 줄지 않았나.
    ② 가 없으면(그림·표) 글자 줄 비교는 할 수 없으므로 ③ 만으로 판단한다. ③ 이 없던 것이 파편의 원인이었다.
    """
    b0 = straightness(scan_binarize(before_img))["bow"]
    b1 = straightness(scan_binarize(cand))["bow"]
    info.update(bow_before=b0, bow_after=b1)
    if b1 is not None and b0 is not None and b1 > b0 + BOUNDARY_BOW_SLACK:
        return False, "bow_worse"
    # (35차) 검출이 유효하면 문턱을 종이 크기에 비례하게: 평평한 종이(외곽 휨 < 1%)는 외곽 곡률로 펴지 않는다
    # (DocUNet 15_1·53_1·63_1 이 나아짐). 검출이 틀린 장(관문 아래·종이 아님)은 외곽으로 자르는 것이 도와
    # (36_2·58_1) 예전 문턱(2 px)을 둔다.
    thr = max(2.0, FLAT_BEND * before_img.shape[1]) if flat_gate else 2.0
    shallow = max(info.get("d_top", 0.0) or 0.0, info.get("d_bot", 0.0) or 0.0) < thr
    if shallow:
        return False, "too_flat"
    # 종이 마스크가 없는 경우(여백 좌표를 만들 수 없었던 경우)에는 비교할 수 없으므로 생략한다.
    n0 = int((np.asarray(before_paper) > 0).sum()) if before_paper is not None else 0
    n1 = int((np.asarray(cand_paper) > 0).sum()) if cand_paper is not None else 0
    if n0 > 0 and n1 < OUTLINE_MIN_AREA * n0:
        return False, "shrink"
    return True, "ok"


def _outline_step(image_bgr, quad, wr, aspect_mode, steps, small=None, s=1.0, sides=None, mask_full=None):
    """(13차) Level 2: 여백을 둔 좌표에서 종이 위·아래 외곽선의 곡률로 펴고, 종이 외곽으로 자른다.

    펴기 전의 결과 좌표(wr) 에 종이 외곽이 보이지 않는다(사각형 꼭짓점까지 펴었으므로). 그래서 원본에서
    여백까지 다시 읽은 좌표(_padded_views) 에서 외곽을 재고, 그 장으로 편 뒤 종이 영역만 자른다.
    """
    from .outline_sheet import outline_dewarp
    if mask_full is None:
        pm = steps.get("paper_mask")
        if pm is None and small is not None:
            # 종이 마스크가 없으면 검출 단계와 같은 방법으로 하나 만든다 (외곽이 보여야 곡률을 잴 수 있다).
            from .region import grabcut_paper_mask
            m = grabcut_paper_mask(small, np.asarray(quad, np.float64) * s)
            if m is not None:
                steps["paper_mask"] = m * 255
                pm = m * 255
        if pm is None:
            return {"applied": False, "reason": "no paper mask"}
        mask_full = upsample_mask((pm > 0).astype(np.uint8), image_bgr.shape)
    pv = _padded_views(image_bgr, quad, wr.shape, aspect_mode, mask_full, sides)
    paper = pv["paper"]
    img_mask = _paper_from_photo(pv["img"], pv["inphoto"])
    if img_mask is not None:
        # 마스크가 사각형과 거의 같으면(검출이 변을 직선으로 봤다) 종이-배경 경계에서 다시 만다.
        from .outline_sheet import outline_dev
        if outline_dev(pv["paper"]) < 0.004 * pv["paper"].shape[0] and outline_dev(img_mask) > outline_dev(pv["paper"]):
            paper = img_mask
    out, p2, i2, info = outline_dewarp(pv["img"], paper, pv["inphoto"])
    if not info.get("applied"):
        return info
    ys, xs = np.nonzero(p2 > 0)
    if len(ys) < 100:
        return {"applied": False, "reason": "no paper after dewarp"}
    pad = 2
    y0, y1 = max(0, int(ys.min()) - pad), min(p2.shape[0], int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(p2.shape[1], int(xs.max()) + 1 + pad)
    info.update(img=out[y0:y1, x0:x1], paper_w=p2[y0:y1, x0:x1],
                inphoto_w=None if i2 is None else i2[y0:y1, x0:x1])
    return info


def _padded_views(image_bgr, quad, wr_shape, aspect_mode, mask_full, boundary_sides=None, pad_ratio=OUTLINE_PAD):
    """결과 좌표 바깥에 여백 pad 를 둔 영상·종이 마스크·사진 안 마스크와, 각 픽셀이 원본에서 읽는 좌표 (mx, my)."""
    H, W = wr_shape[:2]
    pad = int(round(pad_ratio * max(W, H)))
    if boundary_sides is not None:
        from .boundary import boundary_maps
        mx, my, _ = boundary_maps(image_bgr.shape, quad, mask_full, (W, H), sides=boundary_sides, out_pad=pad)
    else:
        w0, h0 = output_size(order_points(quad), image_bgr.shape, aspect_mode)
        dst = np.array([[0, 0], [w0 - 1, 0], [w0 - 1, h0 - 1], [0, h0 - 1]], np.float32)
        Hinv = np.linalg.inv(cv2.getPerspectiveTransform(order_points(quad).astype(np.float32), dst))
        u, v = np.meshgrid(np.arange(-pad, W + pad, dtype=np.float64), np.arange(-pad, H + pad, dtype=np.float64))
        xw, yw = (u + 0.5) * w0 / W - 0.5, (v + 0.5) * h0 / H - 0.5
        den = Hinv[2, 0] * xw + Hinv[2, 1] * yw + Hinv[2, 2]
        mx = ((Hinv[0, 0] * xw + Hinv[0, 1] * yw + Hinv[0, 2]) / den).astype(np.float32)
        my = ((Hinv[1, 0] * xw + Hinv[1, 1] * yw + Hinv[1, 2]) / den).astype(np.float32)
    img = cv2.remap(image_bgr, mx, my, IMAGE_INTERP, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    paper = cv2.remap(mask_full.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inphoto = cv2.remap(_photo_frame(image_bgr.shape), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0)
    # 글자 줄은 원래 결과 영역 또는 종이 위에서만 찾는다 (여백의 배경 무늬, 옆 페이지 글자 제외)
    region = paper.copy()
    region[pad:pad + H, pad:pad + W] = 1
    return {"img": img, "paper": paper, "inphoto": inphoto, "region": region, "mx": mx, "my": my, "pad": pad}


def _paper_crop(paper, inphoto, pad, wr_shape, info):
    """펴진 여백 영상에서 자를 범위. 변마다 종이 외곽(가운데 60% 구간의 중앙값)이 보이면 그곳, 아니면 원래 테두리."""
    H, W = wr_shape[:2]
    Hp, Wp = paper.shape
    lim = CROP_MAX * min(W, H)
    box = {"top": pad, "bottom": pad + H, "left": pad, "right": pad + W}
    how = {}
    for which in box:
        P, V = (paper, inphoto) if which in ("top", "bottom") else (paper.T, inphoto.T)
        n = P.shape[1]
        vals = []
        for x in range(int(0.2 * n), int(0.8 * n), 4):
            col = np.flatnonzero(P[:, x] > 0)
            if not len(col):
                continue
            first = which in ("top", "left")
            y = int(col[0]) if first else int(col[-1]) + 1
            q = y - 3 if first else y + 2
            if 2 <= y <= P.shape[0] - 2 and 0 <= q < P.shape[0] and V[q, x] > 0:
                vals.append(y)
        if len(vals) >= 0.3 * (0.6 * n / 4):
            y = float(np.median(vals))
            if abs(y - box[which]) <= lim:
                box[which] = int(round(y))
                how[which] = "outline"
                continue
        how[which] = "frame"
    info["crop"] = how
    y0, y1 = max(0, box["top"]), min(Hp, box["bottom"])
    x0, x1 = max(0, box["left"]), min(Wp, box["right"])
    return y0, y1, x0, x1


def _fill_outside_paper(img: np.ndarray, paper: np.ndarray, inphoto: np.ndarray) -> np.ndarray:
    """(26차) 사진 밖(종이 모서리가 화면 밖으로 잘린 곳)을 종이 가장자리 색으로 채운다.

    흰색으로 두면 펴진 영상의 모서리에 흰 삼각형이 남는다 (cv19_16). 사진 가장자리 색을 그대로 이어 붙이면
    (BORDER_REPLICATE) 모서리에 펜·손·책상이 걸린 사진에서는 그것이 줄지어 번진다 (cv19_10). 그래서
    사진 안이면서 종이인 픽셀 가운데 가장 가까운 것의 색을 쓴다. 종이를 찾지 못했으면 흰색 그대로 둔다.
    """
    valid = (inphoto > 0) & (paper > 0)
    outside = inphoto == 0
    if not outside.any() or not valid.any():
        return img
    # 가장 가까운 '사진 안 종이' 픽셀 찾기: OpenCV 거리 변환의 픽셀 라벨 (0 인 픽셀마다 래스터 순서로 1, 2, ...)
    src = np.where(valid, 0, 255).astype(np.uint8)
    _d, lab = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(valid)
    near = np.clip(lab - 1, 0, len(ys) - 1)
    out = img.copy()
    out[outside] = img[ys[near[outside]], xs[near[outside]]]
    return out


def _photo_frame(shape, margin: int = 3) -> np.ndarray:
    f = np.zeros(shape[:2], np.uint8)
    f[margin:-margin, margin:-margin] = 1
    return f


def _inphoto_warped(image_shape, quad, shape, aspect_mode):
    """펴진 결과 좌표에서 '원래 사진 안'인 곳 (1). 사진 테두리 3px 은 밖으로 본다."""
    fr = _photo_frame(image_shape)
    fw, _ = warp(fr * 255, quad, size=output_size(order_points(quad), image_shape, aspect_mode),
                 interp=cv2.INTER_NEAREST, border=0)
    fw = cv2.resize(fw, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (fw > 127).astype(np.uint8)


def _paper_in_warped(image_bgr, s, quad, mask_small, shape, aspect_mode):
    """고른 종이 마스크를 펴진 결과 좌표로 옮긴다 (원근 변환만). 화면 밖은 종이 아님(0)."""
    if mask_small is None:
        return None
    from .boundary import upsample_mask
    m = upsample_mask((mask_small > 0).astype(np.uint8), image_bgr.shape)
    mw, _ = warp(m * 255, quad, mode=aspect_mode, interp=cv2.INTER_NEAREST, border=0)
    mw = cv2.resize(mw, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mw > 127).astype(np.uint8)


def draw_quad(image_bgr: np.ndarray, quad, color=(0, 0, 255), thickness: int = 3) -> np.ndarray:
    vis = image_bgr.copy()
    if quad is not None:
        q = np.round(np.asarray(quad)).astype(np.int32)
        cv2.polylines(vis, [q], True, color, thickness, cv2.LINE_AA)
        for i, (x, y) in enumerate(q):
            cv2.circle(vis, (int(x), int(y)), thickness * 3, color, -1)
            cv2.putText(vis, "TL TR BR BL".split()[i], (int(x) + 8, int(y) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6 * thickness / 2, color, max(1, thickness // 2))
    return vis


def area_ratio(quad, shape) -> float:
    h, w = shape[:2]
    return polygon_area(quad) / float(h * w)


__all__ = ["scan", "detect_quad", "draw_quad", "ScanResult", "DEFAULTS", "to_gray", "area_ratio"]
