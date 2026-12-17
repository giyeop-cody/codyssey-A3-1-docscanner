"""표준 전처리 기법(CLAHE, Bilateral, NLM, Sauvola, 전역 Otsu) 을 우리 방식과 정답 스캔으로 비교한다.

    .venv/bin/python experiments/technique_eval.py          # -> results/technique_eval.csv, 요약 출력
    .venv/bin/python experiments/technique_eval.py figure   # -> results/figures/technique_crops.jpg
    .venv/bin/python experiments/technique_eval.py final    # 기법을 enhance 앞뒤에 넣었을 때 -> results/technique_final.csv
    .venv/bin/python experiments/technique_eval.py detect   # 검출 앞 전처리(CLAHE/Bilateral/NLM) -> results/technique_detect.csv
    .venv/bin/python experiments/technique_eval.py deskew   # Projection 기울기 보정 -> results/technique_deskew.csv

입력: experiments/docunet_gt_eval.py 의 저장본(output/docunet_eval) 과 결과표(results/docunet_gt_eval.csv).
기하가 맞은 사진(꼭짓점·방향 정상, 정합 성공 — 종횡비 차이는 아핀 정합이 흡수)만 쓴다. 기하 오차가 이진화 비교를 흐리지 않도록.

방법: 펴진 결과(_warped.jpg, 긴 변 1000)에 각 기법을 걸어 이진본을 만들고, SIFT 아핀 + 밀집 광류로 정답 스캔
(긴 변 1000, Otsu 이진)에 픽셀 단위로 맞춘다(모든 기법에 같은 변환). 남은 1~2 px 어긋남은 2 px 허용 F-measure 로 흡수한다.
  precision = 결과 잉크 중 정답 잉크(2 px 팽창) 안에 든 비율   (얼룩·그림자를 잉크로 만들면 떨어진다)
  recall    = 정답 잉크 중 결과 잉크(2 px 팽창) 안에 든 비율   (흐린 글자를 잃으면 떨어진다)
ours 는 파이프라인 최종 이진본(_scan.png, enhance) 이다. 잘라내기 때문에 _clean.jpg 로 따로 맞춘다.
"""
from __future__ import annotations

import csv
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from docscan.preprocess import flatten_divide, odd, scan_binarize  # noqa: E402
from docscan.scoring import align_similarity  # noqa: E402

OUT = os.environ.get("DOCUNET_EVAL_OUT") or os.path.join(ROOT, "output", "docunet_eval")
PAIRS = os.path.join(ROOT, "data", "pairs", "docunet")
RESULTS = os.path.join(ROOT, "results")
SIDE = 1000
TOL = 2


def to1000(img):
    s = SIDE / max(img.shape[:2])
    return cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)


def sauvola(gray, win, k=0.2, R=128.0):
    """T = m (1 + k (s/R - 1)). 평균·분산은 상자 필터(적분영상과 같음)로."""
    g = gray.astype(np.float32)
    m = cv2.boxFilter(g, -1, (win, win), borderType=cv2.BORDER_REFLECT)
    m2 = cv2.boxFilter(g * g, -1, (win, win), borderType=cv2.BORDER_REFLECT)
    s = np.sqrt(np.maximum(m2 - m * m, 0))
    t = m * (1 + k * (s / R - 1))
    return np.where(g > t, 255, 0).astype(np.uint8)


def otsu(gray):
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def clahe(gray):
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def gray3(g):
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def methods(bgr):
    """이름 -> (이진본, 걸린 시간 ms)."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    win = odd(max(15, SIDE // 30))
    out = {}

    def t(name, f):
        t0 = time.perf_counter()
        out[name] = (f(), (time.perf_counter() - t0) * 1000)

    t("otsu_raw", lambda: otsu(g))                                        # 그림자 보정 없음
    t("otsu_bg", lambda: otsu(flatten_divide(g, sigma_ratio=0.03)))       # 배경 추정 + 전역
    t("clahe_otsu", lambda: otsu(clahe(g)))                               # CLAHE + 전역
    t("adaptive", lambda: scan_binarize(bgr))                             # 우리 중간 이진화(평탄화+적응형)
    t("sauvola", lambda: sauvola(g, win))
    t("bg_sauvola", lambda: sauvola(flatten_divide(g, sigma_ratio=0.03), win))
    t("clahe_adaptive", lambda: scan_binarize(gray3(clahe(g))))
    t("bilateral_adaptive", lambda: scan_binarize(cv2.bilateralFilter(bgr, 7, 40, 5)))
    t("nlm_adaptive", lambda: scan_binarize(gray3(cv2.fastNlMeansDenoising(g, None, 10, 7, 21))))
    return out


def fmeasure(pred, gt, valid):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TOL + 1, 2 * TOL + 1))
    p = (pred < 128) & valid
    q = (gt < 128) & valid
    pd = cv2.dilate(p.astype(np.uint8), k) > 0
    qd = cv2.dilate(q.astype(np.uint8), k) > 0
    prec = float((p & qd).sum() / max(p.sum(), 1))
    rec = float((q & pd).sum() / max(q.sum(), 1))
    return prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)


def aligned(img_bgr, gt_gray):
    """결과 -> 정답 정합: SIFT 아핀 + 밀집 광류(Farneback). 펴기에서 남은 몇 px 의 휨까지 지워
    기법 사이의 차이가 기하 오차에 묻히지 않게 한다. 반환: (map_x, map_y) 또는 None."""
    from docscan.scoring import _sift
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    sift = _sift()
    ka, da = sift.detectAndCompute(g, None)
    kb, db = sift.detectAndCompute(gt_gray, None)
    if da is None or db is None or len(ka) < 12 or len(kb) < 12:
        return None
    m = cv2.BFMatcher().knnMatch(db.astype(np.float32), da.astype(np.float32), k=2)
    good = [a for a, b in (p for p in m if len(p) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < 12:
        return None
    src = np.float32([ka[a.trainIdx].pt for a in good])
    dst = np.float32([kb[a.queryIdx].pt for a in good])
    A, inl = cv2.estimateAffine2D(dst, src, method=cv2.RANSAC, ransacReprojThreshold=8.0, maxIters=4000)
    if A is None or inl.sum() < 12:
        return None
    h, w = gt_gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx = (A[0, 0] * xx + A[0, 1] * yy + A[0, 2]).astype(np.float32)     # 정답 좌표 -> 결과 좌표
    my = (A[1, 0] * xx + A[1, 1] * yy + A[1, 2]).astype(np.float32)
    wa = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderValue=255)
    flow = cv2.calcOpticalFlowFarneback(gt_gray, wa, None, 0.5, 5, 25, 5, 7, 1.5, 0)
    fx = cv2.remap(mx, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR)
    fy = cv2.remap(my, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR)
    return fx, fy


def warp_bin(b, M, shape):
    mx, my = M
    w = cv2.remap(b, mx, my, cv2.INTER_NEAREST, borderValue=255)
    v = cv2.remap(np.ones_like(b), mx, my, cv2.INTER_NEAREST, borderValue=0) > 0
    return w, v


def ids():
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "docunet_gt_eval.csv"))))
    return [r["id"] for r in rows if r["cause"] in ("맞음", "펴기 잔여(휨·구김)", "종횡비 오류", "펴기가 망침")]


def run():
    res = []
    for pid in ids():
        wp = os.path.join(OUT, pid + "_warped.jpg")
        if not os.path.exists(wp):
            continue
        gt = to1000(cv2.imread(os.path.join(PAIRS, "scan", pid.split("_")[0] + ".png")))
        gg = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)
        gb = otsu(gg)
        w = to1000(cv2.imread(wp))
        M = aligned(w, gg)
        if M is None:
            continue
        cands = methods(w)
        cl = os.path.join(OUT, pid + "_clean.jpg")
        sc = os.path.join(OUT, pid + "_scan.png")
        maps = {}
        if os.path.exists(cl) and os.path.exists(sc):
            # 최종본은 잘라낸 좌표계다. 펴진 결과와의 닮은변환을 찾아 같은 정합(M)을 쓴다 — 모든 기법에 같은 변환.
            c = to1000(cv2.imread(cl))
            Mc, *_ = align_similarity(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), cv2.cvtColor(w, cv2.COLOR_BGR2GRAY))
            if Mc is not None:
                Mi = cv2.invertAffineTransform(Mc)                     # 펴진 좌표 -> 최종본 좌표
                mx, my = M
                maps["ours_final"] = ((Mi[0, 0] * mx + Mi[0, 1] * my + Mi[0, 2]).astype(np.float32),
                                      (Mi[1, 0] * mx + Mi[1, 1] * my + Mi[1, 2]).astype(np.float32))
                b = cv2.resize(cv2.imread(sc, 0), (c.shape[1], c.shape[0]), interpolation=cv2.INTER_AREA)
                cands["ours_final"] = (np.where(b < 128, 0, 255).astype(np.uint8), float("nan"))
        for name, (b, ms) in cands.items():
            wb, v = warp_bin(b, maps.get(name, M), gg.shape)
            p, r, f = fmeasure(wb, gb, v)
            res.append({"id": pid, "method": name, "precision": round(p, 4), "recall": round(r, 4),
                        "f": round(f, 4), "ms": round(ms, 1)})
        print(pid, " ".join(f"{x['method']}={x['f']:.3f}" for x in res if x["id"] == pid), flush=True)
    with open(os.path.join(RESULTS, "technique_eval.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        wr.writeheader()
        wr.writerows(res)
    summary(res)


def summary(res=None, base_name="adaptive"):
    if res is None:
        res = list(csv.DictReader(open(os.path.join(RESULTS, "technique_eval.csv"))))
    by = {}
    for r in res:
        by.setdefault(r["method"], []).append(r)
    base = {r["id"]: float(r["f"]) for r in by.get(base_name, [])}
    print(f"{'method':20s} n   P      R      F     win/loss vs {base_name}  ms")
    for m, rs in by.items():
        P = np.mean([float(r["precision"]) for r in rs])
        R = np.mean([float(r["recall"]) for r in rs])
        F = np.mean([float(r["f"]) for r in rs])
        win = sum(float(r["f"]) > base.get(r["id"], 9) + 0.005 for r in rs)
        loss = sum(float(r["f"]) < base.get(r["id"], -9) - 0.005 for r in rs)
        mv = [float(r["ms"]) for r in rs if r["ms"] == r["ms"] and str(r["ms"]) != "nan"]
        ms = float(np.mean(mv)) if mv else float("nan")
        print(f"{m:20s} {len(rs):3d} {P:.3f} {R:.3f} {F:.3f}  {win:3d}/{loss:<3d}  {ms:7.1f}")


def figure(pid=None, box=(0.25, 0.30, 0.5, 0.25)):
    """한 사진의 같은 부분을 기법별로 잘라 나란히."""
    pid = pid or ids()[0]
    w = to1000(cv2.imread(os.path.join(OUT, pid + "_warped.jpg")))
    gt = to1000(cv2.imread(os.path.join(PAIRS, "scan", pid.split("_")[0] + ".png")))
    gg = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)
    M = aligned(w, gg)
    cands = methods(w)
    tiles = []
    x0, y0 = int(box[0] * gg.shape[1]), int(box[1] * gg.shape[0])
    x1, y1 = x0 + int(box[2] * gg.shape[1]), y0 + int(box[3] * gg.shape[0])

    def tile(img, label):
        t = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        t = t[y0:y1, x0:x1].copy()
        hdr = np.full((24, t.shape[1], 3), 255, np.uint8)
        cv2.putText(hdr, label, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        return np.vstack([hdr, t])

    tiles.append(tile(cv2.remap(w, M[0], M[1], cv2.INTER_LINEAR, borderValue=(255, 255, 255)), f"{pid} input"))
    tiles.append(tile(otsu(gg), "GT scan (Otsu)"))
    for name, (b, _ms) in cands.items():
        tiles.append(tile(warp_bin(b, M, gg.shape)[0], name))
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    os.makedirs(os.path.join(RESULTS, "figures"), exist_ok=True)
    cv2.imwrite(os.path.join(RESULTS, "figures", "technique_crops.jpg"), np.vstack(rows),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


# ------------------------------------------------------------------ 우리 enhance 에 끼워 넣기
def final_eval():
    """기법을 우리 파이프라인(enhance)에 실제로 넣었을 때 최종 이진본이 얼마나 바뀌는지.

    앞: 펴진 결과에 CLAHE(L 채널)·Bilateral·NLM 을 먼저 걸고 enhance.
    뒤: enhance 의 깨끗한 컬러 결과를 우리 이진화 대신 Sauvola / Otsu / 적응형으로 이진화.
    enhance 는 crop=False 로 펴진 좌표를 유지해 모든 변형에 같은 정합을 쓴다.
    """
    from docscan.enhance import enhance
    lab_clahe = lambda b: cv2.cvtColor(cv2.merge([clahe(cv2.cvtColor(b, cv2.COLOR_BGR2LAB)[..., 0]),
                                                  *cv2.split(cv2.cvtColor(b, cv2.COLOR_BGR2LAB))[1:]]),
                                       cv2.COLOR_LAB2BGR)
    pre = {"enh": lambda b: b, "clahe+enh": lab_clahe,
           "bilateral+enh": lambda b: cv2.bilateralFilter(b, 7, 40, 5),
           "nlm+enh": lambda b: cv2.fastNlMeansDenoisingColored(b, None, 7, 7, 7, 21)}
    path = os.path.join(RESULTS, "technique_final.csv")
    res = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    done = {r["id"] for r in res}
    win = odd(max(15, SIDE // 30))
    for pid in ids():
        wp = os.path.join(OUT, pid + "_warped.jpg")
        if pid in done or not os.path.exists(wp):
            continue
        gt = to1000(cv2.imread(os.path.join(PAIRS, "scan", pid.split("_")[0] + ".png")))
        gg = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)
        gb = otsu(gg)
        w = to1000(cv2.imread(wp))
        M = aligned(w, gg)
        if M is None:
            continue
        cands = {}
        for name, f in pre.items():
            t0 = time.perf_counter()
            clean, binary, _info = enhance(f(w), crop=False)
            cands[name] = (binary, (time.perf_counter() - t0) * 1000)
            if name == "enh":
                cg = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
                cands["enh+sauvola"] = (sauvola(cg, win), cands[name][1])
                cands["enh+otsu"] = (otsu(cg), cands[name][1])
                cands["enh+adaptive"] = (scan_binarize(clean), cands[name][1])
        row = []
        for name, (b, ms) in cands.items():
            wb, v = warp_bin(b, M, gg.shape)
            p, r, f = fmeasure(wb, gb, v)
            row.append({"id": pid, "method": name, "precision": round(p, 4), "recall": round(r, 4),
                        "f": round(f, 4), "ms": round(ms, 1)})
        res += row
        print(pid, " ".join(f"{x['method']}={x['f']:.3f}" for x in row), flush=True)
        with open(path, "w", newline="") as fo:
            wr = csv.DictWriter(fo, fieldnames=list(row[0].keys()))
            wr.writeheader()
            wr.writerows(res)
    summary(res, base_name="enh")


# ------------------------------------------------------------------ 검출 앞 전처리
def detect_eval():
    """detect_quad(Level 1, 작업 해상도 1000) 앞에 전처리를 끼워 꼭짓점 적중률을 잰다.

    정답 꼭짓점은 긴 변 1000 좌표이므로 작업 영상 좌표와 같다. 적중 = 가장 나쁜 꼭짓점 거리 / 대각선 <= 0.02.
    """
    import json
    from docscan.pipeline import detect_quad
    from docscan.preprocess import resize_max
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    from docunet_gt_eval import corner_d, photos
    gtc = json.load(open(os.path.join(ROOT, "data", "docunet_gt_corners_full.json")))
    pre = {
        "none": lambda b: b,
        "clahe": lambda b: cv2.cvtColor(cv2.merge([clahe(cv2.cvtColor(b, cv2.COLOR_BGR2LAB)[..., 0]),
                                                   *cv2.split(cv2.cvtColor(b, cv2.COLOR_BGR2LAB))[1:]]),
                                        cv2.COLOR_LAB2BGR),
        "bilateral": lambda b: cv2.bilateralFilter(b, 9, 50, 7),
        "nlm": lambda b: cv2.fastNlMeansDenoisingColored(b, None, 7, 7, 7, 21),
    }
    path = os.path.join(RESULTS, "technique_detect.csv")
    rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    done = {(r["id"], r["pre"]) for r in rows}
    for pid, p in photos():
        lab = gtc.get(pid)
        if not lab or not lab.get("quad"):
            continue
        small, _s = resize_max(cv2.imread(p), 1000)
        gq = np.asarray(lab["quad"], float)
        for name, f in pre.items():
            if (pid, name) in done:
                continue
            t0 = time.perf_counter()
            b = f(small)
            tp = (time.perf_counter() - t0) * 1000
            quad, stage, quality, valid, *_ = detect_quad(b, level=1)
            d = corner_d(None if quad is None else np.asarray(quad).reshape(4, 2), gq, small.shape)
            rows.append({"id": pid, "pre": name, "corner_d": d, "hit": int(d is not None and d <= 0.02),
                         "stage": stage, "pre_ms": round(tp, 1),
                         "quality": round(float(quality or 0), 4), "valid": int(bool(valid))})
            print(pid, name, d, stage, flush=True)
        with open(path, "w", newline="") as fo:
            w = csv.DictWriter(fo, fieldnames=["id", "pre", "corner_d", "hit", "stage", "pre_ms",
                                                    "quality", "valid"])
            w.writeheader()
            w.writerows(rows)
    base = {r["id"]: int(r["hit"]) for r in rows if r["pre"] == "none"}
    for name in pre:
        rs = [r for r in rows if r["pre"] == name]
        gain = sum(int(r["hit"]) > base[r["id"]] for r in rs)
        lose = sum(int(r["hit"]) < base[r["id"]] for r in rs)
        print(f"{name:10s} hit {sum(int(r['hit']) for r in rs)}/{len(rs)}  +{gain} -{lose}  "
              f"pre {np.mean([float(r['pre_ms']) for r in rs]):.0f} ms")
    # 여러 전처리로 검출해 품질 점수(유효 우선, 그다음 quality)가 가장 높은 사각형을 고르면?
    by = {}
    for r in rows:
        by.setdefault(r["id"], {})[r["pre"]] = r
    for combo in (("none", "bilateral"), ("none", "nlm"), ("none", "bilateral", "nlm"), tuple(pre)):
        hit = 0
        for d in by.values():
            cs = [d[c] for c in combo if c in d]
            best = max(cs, key=lambda r: (int(r.get("valid") or 0), float(r.get("quality") or 0)))
            hit += int(best["hit"])
        print("select", "+".join(combo), f"hit {hit}/{len(by)}",
              "oracle", sum(any(int(d[c]["hit"]) for c in combo if c in d) for d in by.values()))


# ------------------------------------------------------------------ Projection 기울기 보정
def projection_angle(binary, span=5.0, step=0.1):
    """가로 투영(행별 잉크 합)의 분산이 가장 큰 회전각. 글줄이 수평일 때 행 합이 가장 뾰족하다."""
    ink = (binary < 128).astype(np.float32)
    s = 800 / max(ink.shape)
    ink = cv2.resize(ink, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = ink.shape
    c = (w / 2, h / 2)
    best, ba = -1.0, 0.0
    for a in np.arange(-span, span + 1e-9, step):
        r = cv2.warpAffine(ink, cv2.getRotationMatrix2D(c, a, 1.0), (w, h))
        v = float(np.var(r.sum(axis=1)))
        if v > best:
            best, ba = v, a
    return ba


def deskew_eval():
    """펴진 결과의 남은 기울기(정답과 맞춘 닮은변환의 회전각) 를 Projection 보정 전후로 잰다."""
    res = []
    for pid in ids():
        wp = os.path.join(OUT, pid + "_warped.jpg")
        if not os.path.exists(wp):
            continue
        gt = to1000(cv2.imread(os.path.join(PAIRS, "scan", pid.split("_")[0] + ".png")))
        gg = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)
        w = to1000(cv2.imread(wp))
        M, *_ = align_similarity(cv2.cvtColor(w, cv2.COLOR_BGR2GRAY), gg)
        if M is None:
            continue
        a0 = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        t0 = time.perf_counter()
        a = projection_angle(scan_binarize(w))
        h, ww = w.shape[:2]
        r = cv2.warpAffine(w, cv2.getRotationMatrix2D((ww / 2, h / 2), a, 1.0), (ww, h),
                           flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        ms = (time.perf_counter() - t0) * 1000
        M1, *_ = align_similarity(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), gg)
        a1 = float(np.degrees(np.arctan2(M1[1, 0], M1[0, 0]))) if M1 is not None else float("nan")
        res.append({"id": pid, "before_deg": round(a0, 2), "proj_deg": round(float(a), 2), "after_deg": round(a1, 2),
                    "ms": round(ms, 1)})
        print(res[-1], flush=True)
    with open(os.path.join(RESULTS, "technique_deskew.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        wr.writeheader()
        wr.writerows(res)
    b = np.array([abs(r["before_deg"]) for r in res])
    a = np.array([abs(r["after_deg"]) for r in res])
    print(f"n={len(res)} |angle| mean {b.mean():.2f} -> {np.nanmean(a):.2f}, median {np.median(b):.2f} -> "
          f"{np.nanmedian(a):.2f}; better {int((a < b - 0.1).sum())} worse {int((a > b + 0.1).sum())}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run()
    elif cmd == "summary":
        summary()
    elif cmd == "final":
        final_eval()
    elif cmd == "detect":
        detect_eval()
    elif cmd == "deskew":
        deskew_eval()
    elif cmd == "figure":
        figure(*(sys.argv[2:3]))
