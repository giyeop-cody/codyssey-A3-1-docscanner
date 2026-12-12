"""채점식 (질문 22): Score = 40*T + 35*S + 25*G.

세 항목은 서로 다른 것을 잰다.
  T (글자)  = max(0, 1 - CER). 정답·제출에 **같은 OCR** 을 돌려 나온 글자열의 편집 거리.
  S (모양)  = MS-SSIM. 정답과 제출을 **크기·위치·방향(닮은변환)** 으로만 맞춘 뒤 겹친 부분끼리.
  G (기하)  = max(0, 1 - d/0.02), d = 대응점 거리의 중앙값 / 정답 대각선.

설계상 지킨 것 (사용자 지적):
  * 정렬은 닮은변환(회전·균일축소·평행이동)만 쓴다. 호모그래피·TPS 같은 강한 비선형 보정은
    제출의 왜곡을 정답 쪽으로 끌어다 숨길 수 있어 S 를 과대평가한다.
  * OCR 이 한쪽에서 실패하거나 글자가 없는 문서(그림·표)면 T 를 억지로 계산하지 않는다 (None).
  * 대응점이 모자라면 G 를 '기하 평가 불가' 로 처리한다 (None). 0 점을 주지 않는다.
"""
from __future__ import annotations

import cv2
import numpy as np

# ---- 상수 (실제 데이터로 검증한 값 — README §26) --------------------------------
WEIGHTS = dict(T=40.0, S=35.0, G=25.0)
G_TAU = 0.02            # d 가 대각선의 2% 면 G=0 (metrics.TAU 와 같은 성공 기준)
MIN_INLIERS = 12        # 이 아래면 대응점 부족 → 기하 평가 불가
MIN_INLIER_RATIO = 0.0  # (검증 결과) 비율 문턱은 걸러내지 못하고 값만 흔들어 0 으로 뒀다 (README §26)
WORK_SIDE = 1000        # 채점 작업 해상도 (정답·제출 공통)
MATCH_RESIZE = 1100     # 특징점 매칭에 쓰는 해상도

MS_WEIGHTS = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333], dtype=np.float64)


# ---------------------------------------------------------------- MS-SSIM
def _ssim_parts(x: np.ndarray, y: np.ndarray, data_range: float = 255.0,
                win: int = 11, sigma: float = 1.5):
    """휘도 항 l 과 대비·구조 항 cs (모두 맵)."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    blur = lambda a: cv2.GaussianBlur(a, (win, win), sigma)
    mx, my = blur(x), blur(y)
    mxx, myy, mxy = mx * mx, my * my, mx * my
    sx = blur(x * x) - mxx
    sy = blur(y * y) - myy
    sxy = blur(x * y) - mxy
    l = (2.0 * mxy + c1) / (mxx + myy + c1)
    cs = (2.0 * sxy + c2) / (sx + sy + c2)
    # 원래 구현은 음수를 0 으로 클램프한다 (작은 패치에서 분산이 0 근처일 때 음수가 나온다).
    return np.maximum(l, 0.0), np.maximum(cs, 0.0)


def ms_ssim(a: np.ndarray, b: np.ndarray, weights: np.ndarray = MS_WEIGHTS,
            data_range: float = 255.0) -> float:
    """두 그레이 영상의 MS-SSIM. 크기가 달라도 b 를 a 크기로 리샘플한다 (정렬은 호출자 책임).

    data_range: 픽셀 값 범위 (8비트 255, 이진화 1.0).
    """
    if a.shape[:2] != b.shape[:2]:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    x = a.astype(np.float64)
    y = b.astype(np.float64)
    n = len(weights)
    val = 1.0
    for i in range(n):
        l, cs = _ssim_parts(x, y, data_range=data_range)
        if i == n - 1:
            val *= float(np.power(np.maximum(l.mean(), 1e-12), weights[i]))
        else:
            val *= float(np.power(np.maximum(cs.mean(), 1e-12), weights[i]))
            # 다음 축척: 2x2 평균 풀링
            x = cv2.blur(x, (2, 2))[::2, ::2]
            y = cv2.blur(y, (2, 2))[::2, ::2]
        if min(x.shape[:2]) < 11:
            break
    return float(val)


# ---------------------------------------------------------------- CER
def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    """글자 오륨 (edit distance / 정답 글자 수). 정답이 비면 1.0 (전부 삽입)."""
    if not ref:
        return 0.0 if not hyp else 1.0
    return min(1.0, _levenshtein(ref, hyp) / len(ref))


_OCR = None


def ocr_text(img: np.ndarray, max_side: int = 1600) -> tuple[str, int]:
    """RapidOCR 로 글자를 읽어 읽기 순서(위→아래, 왼쪽→오른쪽)로 이어 붙인다.

    반환: (글자열, 인식된 글자 상자 수). 엔진이 없거나 모두 실패하면 ('', 0).
    """
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    try:
        result, _ = _OCR(img)
    except Exception:
        return "", 0
    if not result:
        return "", 0
    rows = []
    for item in result:
        box, text, score = item[0], str(item[1]), float(item[2])
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        rows.append((float(np.mean(ys)), float(min(xs)), text))
    rows.sort(key=lambda r: (round(r[0] / 12.0), r[1]))   # 줄 단위로 묶은 뒤 왼쪽부터
    return "".join(r[2] for r in rows), len(rows)


# ---------------------------------------------------------------- 기하 (대응점)
def _sift():
    try:
        return cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.02)
    except cv2.error:                                   # OpenCV 빌드에 따라 없을 수 있다
        return cv2.ORB_create(nfeatures=6000)


def align_similarity(sub_gray: np.ndarray, gt_gray: np.ndarray, ransac: float = 3.0):
    """제출→정답 닮은변환(크기·위치·방향만) 을 RANSAC 으로 추정한다.

    반환: (M 2x3 | None, 인라이어 수, 인라이어 잔차 중앙값(px), 전체 매치 수)
    """
    h1, w1 = sub_gray.shape[:2]
    h2, w2 = gt_gray.shape[:2]
    s1 = min(1.0, MATCH_RESIZE / max(h1, w1))
    s2 = min(1.0, MATCH_RESIZE / max(h2, w2))
    a = cv2.resize(sub_gray, (max(1, int(w1 * s1)), max(1, int(h1 * s1))), interpolation=cv2.INTER_AREA)
    b = cv2.resize(gt_gray, (max(1, int(w2 * s2)), max(1, int(h2 * s2))), interpolation=cv2.INTER_AREA)
    sift = _sift()
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < MIN_INLIERS or len(kb) < MIN_INLIERS:
        return None, 0, float("nan"), 0
    if da.dtype != np.float32:
        da, db = da.astype(np.float32), db.astype(np.float32)
    matches = cv2.BFMatcher().knnMatch(db, da, k=2)          # 정답 → 제출
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        return None, 0, float("nan"), len(good)
    src = np.float32([kb[m.queryIdx].pt for m in good])       # 정답 좌표
    dst = np.float32([ka[m.trainIdx].pt for m in good])       # 제출 좌표
    M, inl = cv2.estimateAffinePartial2D(dst, src, method=cv2.RANSAC,
                                         ransacReprojThreshold=ransac, maxIters=4000,
                                         confidence=0.995)
    if M is None or inl is None:
        return None, 0, float("nan"), len(good)
    mask = inl.ravel().astype(bool)
    n_in = int(mask.sum())
    if n_in < MIN_INLIERS:
        return None, n_in, float("nan"), len(good)
    # 잔차: 정답 좌표계(px, 정답 작업 해상도 기준)
    proj = (M[:, :2] @ dst[mask].T).T + M[:, 2]
    res = np.linalg.norm(proj - src[mask], axis=1)
    # 정답 작업 해상도의 축소율로 되돌린다 (s2 로 줄였으므로 나눈다)
    med = float(np.median(res)) / max(s2, 1e-9)
    return M, n_in, med, len(good)


# ---------------------------------------------------------------- 채점
def corner_g(pred_quad, gt_quad, shape, tau: float = G_TAU):
    """꼭짓점 대응으로 잰 기하 오차 (정답 꼭짓점이 있을 때만 쓸 수 있다).

    d = 네 꼭짓점 거리의 최댓값 / 대각선 (metrics.corner_error 와 같은 정의).
    순환이 밀린 대응(90도 돌아간 출력)은 최솟값을 쓴다.
    """
    h, w = shape[:2]
    diag = float(np.hypot(h, w))
    p = np.asarray(pred_quad, dtype=np.float64)
    g = np.asarray(gt_quad, dtype=np.float64)
    d = min(np.linalg.norm(np.roll(p, k, axis=0) - g, axis=1).max() for k in range(4)) / diag
    return float(d), max(0.0, 1.0 - d / tau)


def normalize(img: np.ndarray, work_side: int = 1400) -> np.ndarray:
    """채점 작업 해상도로 맞춘다 (정답·제출·OCR 모두 이 크기에서 한다)."""
    if max(img.shape[:2]) > work_side:
        k = work_side / max(img.shape[:2])
        img = cv2.resize(img, (max(1, int(img.shape[1] * k)), max(1, int(img.shape[0] * k))),
                         interpolation=cv2.INTER_AREA)
    return img


def score_pair(gt_bgr: np.ndarray, sub_bgr: np.ndarray, align: bool = True,
               gt_ocr: tuple[str, int] | None = None, work_side: int = 1400,
               s_mode: str = "gray", corner: tuple[float, float] | None = None) -> dict:
    """정답·제출 한 쌍을 채점한다. 계산할 수 없는 항목은 None 으로 둔다.

    gt_ocr: 정답 OCR 결과 (글자열, 상자수). 쌍이 여러 제출을 받으면 한 번만 읽고 재사용한다.
    work_side: 채점 작업 해상도. 정답·제출을 함께 이 크기로 맞춘다 — 해상도가 점수를
               좌우하지 않게 하기 위해서다 (Book100 정답은 4891x6600 처럼 크다).
    s_mode: 'gray' (원래 제안) | 'bin' (이진화 뒤 — 조명을 지우고 획 모양만 본다).
    corner: (d, G) — 정답 꼭짓점이 있어 꼭짓점 대응으로 잰 기하 값. 주면 특징점 G 대신 쓴다.
    """
    gt_bgr = normalize(gt_bgr, work_side)
    sub_bgr = normalize(sub_bgr, work_side)
    out = dict(T=None, S=None, G=None, score=None, d=None, cer=None, ms_ssim=None,
               inliers=0, matches=0, coverage=None, notes="")
    gt = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2GRAY)
    sub = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2GRAY)

    # --- 기하: 대응점 (닮은변환) ---
    M, n_in, med, n_all = align_similarity(sub, gt)
    out["inliers"], out["matches"], out["d"] = n_in, n_all, med
    if corner is not None:
        # 정답 꼭짓점이 있다: 특징점 잔차 대신 꼭짓점 대응 오차를 쓴다 (검증 결과, README §26).
        # corner=(None, None) 은 '꼭짓점을 셀 수 없는 제출(자르지 않은 사진)' 이다 —
        # 이때 특징점 G 로 대체하지 않는다. 대체하면 포화된 값(0.94) 이 나와
        # '자르지 않은 사진' 이 '제대로 자른 제출' 보다 높게 보인다.
        out["d"], out["G"] = corner
        if corner[0] is None:
            out["notes"] += "기하평가불가(꼭짓점없음);"
    elif n_in < MIN_INLIERS:
        out["notes"] += "기하평가불가(대응점부족);"
    else:
        diag = float(np.hypot(*gt.shape[:2]))
        out["G"] = max(0.0, 1.0 - med / (G_TAU * diag))
        out["M"] = M

    # --- 모양: 닮은변환으로만 맞춘 뒤 MS-SSIM ---
    if M is not None:
        h, w = gt.shape[:2]
        warped = cv2.warpAffine(sub_bgr, M, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        # 제출이 정답보다 작게 잘린 경우 여백이 흰색으로 채워져 S 를 낮춘다 — 그것도 오류이다.
        ones = np.ones(sub_bgr.shape[:2], np.uint8)
        out["coverage"] = float((cv2.warpAffine(ones, M, (w, h), flags=cv2.INTER_NEAREST) > 0).mean())
        gtw = gt_bgr
        if s_mode == "bin":
            from .preprocess import scan_binarize
            a = scan_binarize(gtw).astype(np.float32)
            b = scan_binarize(warped).astype(np.float32)
            out["S"] = ms_ssim(a, b, data_range=1.0)
        else:
            out["S"] = ms_ssim(cv2.cvtColor(gtw, cv2.COLOR_BGR2GRAY).astype(np.float32),
                               cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32))
        out["ms_ssim"] = out["S"]
    else:
        out["notes"] += "모양평가불가(정렬실패);"

    # --- 글자: 같은 OCR 로 양쪽 읽기 ---
    gt_txt, gt_n = gt_ocr if gt_ocr is not None else ocr_text(gt_bgr)
    sub_img = sub_bgr if M is None else warped
    sub_txt, sub_n = ocr_text(sub_img)
    out["gt_chars"], out["sub_chars"] = len(gt_txt), len(sub_txt)
    if gt_n == 0:
        # 정답에 글자가 없다(그림·표): 글자 점수는 계산할 수 없다 — 억지로 0 을 주지 않는다.
        out["notes"] += "글자없음(그림/표);"
        if sub_n:
            out["notes"] += "제출에만글자;"
    elif sub_n == 0:
        # 정답에는 글자가 있는데 제출에서 못 읽었다: 읽을 수 없는 제출은 실패다 (0 점).
        out["cer"] = 1.0
        out["T"] = 0.0
        out["notes"] += "제출OCR실패;"
    else:
        out["cer"] = cer(gt_txt, sub_txt)
        out["T"] = max(0.0, 1.0 - out["cer"])

    # --- 합계: 있는 항목만으로 계산하고, 비율을 그대로 유지한다(가중 재정규화) ---
    parts = [(WEIGHTS["T"], out["T"]), (WEIGHTS["S"], out["S"]), (WEIGHTS["G"], out["G"])]
    have = [(w, v) for w, v in parts if v is not None]
    if have:
        tot_w = sum(w for w, _ in have)
        out["score"] = 100.0 * sum(w * v for w, v in have) / tot_w
        out["weights_used"] = tot_w
    return out


def score_table(rows: list[dict]) -> dict:
    """쌍별 결과列表에서 평균·개수를 낸다 (항목별로 '있는 것만' 평균)."""
    def avg(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return (float(np.mean(vals)), len(vals)) if vals else (None, 0)
    return {k: avg(k) for k in ("score", "T", "S", "G", "d", "cer", "inliers")}
