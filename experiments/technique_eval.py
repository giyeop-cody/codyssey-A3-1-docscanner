"""표준 전처리 기법(CLAHE, Bilateral, NLM, Sauvola, 전역 Otsu) 을 우리 방식과 정답 스캔으로 비교한다.

    .venv/bin/python experiments/technique_eval.py          # -> results/technique_eval.csv, 요약 출력
    .venv/bin/python experiments/technique_eval.py figure   # -> results/figures/technique_crops.jpg

입력: experiments/docunet_gt_eval.py 의 저장본(output/docunet_eval) 과 결과표(results/docunet_gt_eval.csv).
기하가 맞은 사진(꼭짓점 정상·방향 정상·정렬 성공)만 쓴다. 기하 오차가 이진화 비교를 흐리지 않도록.

방법: 펴진 결과(_warped.jpg, 긴 변 1000)에 각 기법을 걸어 이진본을 만들고, SIFT 닮은변환으로 정답 스캔
(긴 변 1000, Otsu 이진)에 맞춘다. 펴기가 완벽하지 않아 몇 px 어긋나므로 2 px 허용 F-measure 로 잰다.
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
    M, n, _m, _n = align_similarity(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), gt_gray)
    return M


def warp_bin(b, M, shape):
    w = cv2.warpAffine(b, M, (shape[1], shape[0]), flags=cv2.INTER_NEAREST, borderValue=255)
    v = cv2.warpAffine(np.ones_like(b), M, (shape[1], shape[0]), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    return w, v


def ids():
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "docunet_gt_eval.csv"))))
    return [r["id"] for r in rows if r["cause"] in ("맞음", "펴기 잔여(휨·구김)")]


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
        if os.path.exists(cl) and os.path.exists(sc):
            c = to1000(cv2.imread(cl))
            Mc = aligned(c, gg)
            if Mc is not None:
                b = cv2.resize(cv2.imread(sc, 0), (c.shape[1], c.shape[0]), interpolation=cv2.INTER_AREA)
                cands["ours_final"] = (np.where(b < 128, 0, 255).astype(np.uint8), float("nan"))
        for name, (b, ms) in cands.items():
            wb, v = warp_bin(b, Mc if name == "ours_final" else M, gg.shape)
            p, r, f = fmeasure(wb, gb, v)
            res.append({"id": pid, "method": name, "precision": round(p, 4), "recall": round(r, 4),
                        "f": round(f, 4), "ms": round(ms, 1)})
        print(pid, " ".join(f"{x['method']}={x['f']:.3f}" for x in res if x["id"] == pid), flush=True)
    with open(os.path.join(RESULTS, "technique_eval.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        wr.writeheader()
        wr.writerows(res)
    summary(res)


def summary(res=None):
    if res is None:
        res = list(csv.DictReader(open(os.path.join(RESULTS, "technique_eval.csv"))))
    by = {}
    for r in res:
        by.setdefault(r["method"], []).append(r)
    base = {r["id"]: float(r["f"]) for r in by.get("adaptive", [])}
    print(f"{'method':20s} n   P      R      F     win/loss vs adaptive  ms")
    for m, rs in by.items():
        P = np.mean([float(r["precision"]) for r in rs])
        R = np.mean([float(r["recall"]) for r in rs])
        F = np.mean([float(r["f"]) for r in rs])
        win = sum(float(r["f"]) > base.get(r["id"], 9) + 0.005 for r in rs)
        loss = sum(float(r["f"]) < base.get(r["id"], -9) - 0.005 for r in rs)
        ms = np.nanmean([float(r["ms"]) for r in rs])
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

    tiles.append(tile(cv2.warpAffine(w, M, (gg.shape[1], gg.shape[0]), borderValue=(255, 255, 255)), f"{pid} input"))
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


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run()
    elif cmd == "summary":
        summary()
    elif cmd == "figure":
        figure(*(sys.argv[2:3]))
