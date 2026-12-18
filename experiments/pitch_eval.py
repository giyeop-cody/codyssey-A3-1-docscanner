"""(31차) 곡면 모델 다음 단계: 펴진 결과에 남은 휨은 어느 방향인가, 줄 간격 고르기가 정답에 가까워지게 하나.

    .venv/bin/python experiments/pitch_eval.py decomp   # 남은 광류를 x·y 로 나누고 모양(x 만 / y 만 / 2D)을 본다
    .venv/bin/python experiments/pitch_eval.py run      # 줄 간격 고르기: 그대로 / 정방향 / 반대 / 뒤집기 (대조 실험)
    .venv/bin/python experiments/pitch_eval.py score    # -> results/pitch_eval.csv 와 요약
    .venv/bin/python experiments/pitch_eval.py synth    # 합성 휜 쪽 24장 (layout_dewarp_eval 의 장면, 정답 평평한 쪽): 잉크 IoU

대상: stage_eval.py (STAGE_TAG=v30) 가 남긴 기하가 맞은 60장의 최종 결과(긴 변 1000)와 정답 스캔.
정답 방향으로 돌려서 잰다 (방향 판단은 이 실험의 대상이 아니다). res 는 docunet_gt_eval.affine_residual 과 같다.
대조: 반대 배율(1/s)·위아래 뒤집은 배율도 잰다. 정방향만 나아지면 지표의 우연(보간 흐림 등)이 아니다.
"""
from __future__ import annotations

import csv
import os
import pickle
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import docunet_gt_eval as G  # noqa: E402
from docscan.dewarp import pitch_profile, stretch_map  # noqa: E402
from docscan.preprocess import scan_binarize  # noqa: E402

STAGE = os.path.join(G.OUT, "stage_v30")
PKL = os.path.join(G.OUT, "pitch_eval.pkl")
CSV = os.path.join(G.RESULTS, "pitch_eval.csv")


def _items():
    for r in sorted(csv.DictReader(open(os.path.join(G.RESULTS, "stage_eval_v30.csv"))), key=lambda r: r["id"]):
        im = cv2.imread(os.path.join(STAGE, f"{r['id']}_final.jpg"))
        rot = int(r["rot_final"] or 0)
        if rot:
            im = np.ascontiguousarray(np.rot90(im, k=-rot // 90))
        gt = cv2.cvtColor(cv2.imread(os.path.join(G.PAIRS, "scan", r["id"].split("_")[0] + ".png")),
                          cv2.COLOR_BGR2GRAY)   # metrics() 와 같은 회색 변환 (imread 회색과 달라 res 가 흔들린다)
        yield r["id"], im, gt


def _flow(sub, gt):
    """affine_residual 과 같은 정합 뒤의 광류 (64x64 로 줄임, 밖은 nan)."""
    from docscan.scoring import _sift
    g, s = G._area_resize(gt), G._area_resize(sub)
    sift = _sift()
    ka, da = sift.detectAndCompute(s, None)
    kb, db = sift.detectAndCompute(g, None)
    m = cv2.BFMatcher().knnMatch(db.astype(np.float32), da.astype(np.float32), k=2)
    good = [a for a, b in (p for p in m if len(p) == 2) if a.distance < 0.75 * b.distance]
    src = np.float32([ka[a.trainIdx].pt for a in good])
    dst = np.float32([kb[a.queryIdx].pt for a in good])
    A, _ = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=8.0, maxIters=4000)
    w = cv2.warpAffine(s, A, (g.shape[1], g.shape[0]), borderValue=255)
    v = cv2.warpAffine(np.ones_like(s), A, (g.shape[1], g.shape[0]), borderValue=0) > 0
    f = cv2.calcOpticalFlowFarneback(g, w, None, 0.5, 5, 25, 5, 7, 1.5, 0)
    return cv2.resize(np.where(v[..., None], f, np.nan).astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)


def decomp():
    yy, xx = np.mgrid[0:64, 0:64] / 63 * 2 - 1
    basis = lambda P, Q, x, y: np.stack([x ** p * y ** q for p in range(P + 1) for q in range(Q + 1)], 1)  # noqa: E731
    mags, expl = [], {}
    for pid, im, gt in _items():
        try:
            f = _flow(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), gt)
        except Exception:
            continue
        m = ~np.isnan(f[..., 0])
        mags.append([np.abs(f[..., 0][m]).mean(), np.abs(f[..., 1][m]).mean()])
        for ci, c in enumerate(("x", "y")):
            z = f[..., ci][m] - f[..., ci][m].mean()
            for name, (P, Q) in {"x only": (3, 0), "y only": (0, 3), "2D 3x3": (3, 3), "2D 5x5": (5, 5)}.items():
                A = basis(P, Q, xx[m], yy[m])
                cf, *_ = np.linalg.lstsq(A, z, rcond=None)
                expl.setdefault((c, name), []).append(1 - np.mean(np.abs(z - A @ cf)) / np.mean(np.abs(z)))
    print(len(mags), "장  평균 |광류 x|, |광류 y| =", np.round(np.mean(mags, 0), 2))
    for k, v in expl.items():
        print(f"광류 {k[0]} 를 '{k[1]}' 함수로 설명하는 몫: {np.mean(v):.2f}")


def _apply(im, s):
    h, w = im.shape[:2]
    mx, my = np.meshgrid(np.arange(w, dtype=np.float32), stretch_map(s, h))
    return cv2.remap(im, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


MODES = ("pitch", "height", "agree")


def run():
    """모드마다 정방향을 재고, 기본 모드(dewarp.PITCH_MODE)는 반대·뒤집기 대조도 잰다."""
    from docscan import dewarp as D
    res = pickle.load(open(PKL, "rb")) if os.path.exists(PKL) else {}
    for pid, im, gt in _items():
        if pid in res:
            continue
        g = lambda x: G.affine_residual(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), gt)[0]  # noqa: E731
        b = scan_binarize(im)
        # 지표 잡음: 정답을 imread 회색으로 바꾸면 화소가 조금 달라진다. 같은 결과에서 res 가 얼마나 흔들리나
        gt2 = cv2.imread(os.path.join(G.PAIRS, "scan", pid.split("_")[0] + ".png"), 0)
        o = {"base": g(im), "base_alt": G.affine_residual(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), gt2)[0], "info": {}}
        for m in MODES:
            s, info = pitch_profile(b, mode=m)
            o["info"][m] = info
            if s is not None:
                o[m] = g(_apply(im, s))
                if m == D.PITCH_MODE:
                    o.update(inv=g(_apply(im, 1 / s)), flip=g(_apply(im, s[::-1])))
        res[pid] = o
        pickle.dump(res, open(PKL, "wb"))
        print(pid, {k: (None if v is None else round(v, 2)) for k, v in o.items() if k != "info"}, flush=True)


def score():
    from docscan import dewarp as D
    res = pickle.load(open(PKL, "rb"))
    rows = []
    for pid, o in sorted(res.items()):
        r = dict(id=pid, res_base=o["base"], res_base_altgray=o.get("base_alt"))
        for m in MODES:
            r[f"res_{m}"] = o.get(m)
            r[f"ratio_{m}"] = o["info"][m].get("ratio")
        r.update(res_inverse=o.get("inv"), res_flipped=o.get("flip"),
                 slope_pitch=o["info"]["pitch"].get("slope_pitch"), slope_height=o["info"]["pitch"].get("slope_height"))
        rows.append(r)
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["res_base"] is not None]
    z = [abs(r["res_base_altgray"] - r["res_base"]) for r in ok if r["res_base_altgray"] is not None]
    print("지표 잡음 (같은 결과, 정답 회색 변환만 다름): 평균 |차| %.2f, 1 px 넘게 다른 장 %d" % (np.mean(z), sum(x > 1 for x in z)))
    print("%d 장 평균 res 그대로 %.3f" % (len(ok), np.mean([r["res_base"] for r in ok])))
    for m in MODES:
        fin = [r[f"res_{m}"] if r[f"res_{m}"] is not None else r["res_base"] for r in ok]
        d = np.array(fin) - np.array([r["res_base"] for r in ok])
        print("  %-6s 적용 %2d 장  평균 %.3f  1 px 넘게 나아짐 %d / 나빠짐 %d" % (
            m, sum(r[f"res_{m}"] is not None for r in ok), np.mean(fin), (d < -1).sum(), (d > 1).sum()))
    ap = [r for r in ok if None not in (r[f"res_{D.PITCH_MODE}"], r["res_inverse"], r["res_flipped"])]
    if ap:
        print("대조 (%s 적용 %d 장): 그대로 %.3f  정방향 %.3f  반대 %.3f  뒤집기 %.3f" % ((D.PITCH_MODE, len(ap)) + tuple(
            np.mean([r[k] for r in ap]) for k in ("res_base", f"res_{D.PITCH_MODE}", "res_inverse", "res_flipped"))))


def synth(n=24):
    """정답을 아는 합성 장면: 정답 사각형으로 원근 보정 -> dewarp_surface -> 줄 간격 고르기. 잉크 IoU (eval_dewarp)."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import layout_dewarp_eval as L
    import make_synth_bookwarp as B
    import eval_dewarp as E
    import docscan.dewarp as D
    from docscan.geometry import order_points, warp
    rows = []
    for i in range(n):
        page, meta = L.render(i)
        rng = np.random.default_rng(100 + i)
        amp, amp_y = float(rng.uniform(18, 46)), float(rng.uniform(10, 40))
        photo, q = B.compose(B.curl(page, amp, amp_y), seed=i)
        gt = E.normalize(E.ink(page))
        wr = warp(photo, order_points(np.asarray(q, np.float64)), size=(page.shape[1], page.shape[0]))[0]
        out, _ = D.dewarp_surface(wr)
        iou = lambda x: E.ink_iou(E.normalize(E.ink(x)), gt)  # noqa: E731
        s, info = pitch_profile(scan_binarize(out))
        r = dict(i=i, kind=meta["kind"], base=iou(out), spread=info.get("spread"), ratio=info.get("ratio"))
        r["pitch"] = iou(_apply(out, s)) if s is not None else r["base"]
        r["inverse"] = iou(_apply(out, 1 / s)) if s is not None else r["base"]
        rows.append(r)
        print(r, flush=True)
    with open(os.path.join(G.RESULTS, "pitch_eval_synth.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    d = np.array([r["pitch"] - r["base"] for r in rows])
    print("잉크 IoU: 펴기 뒤 %.4f -> 줄 간격 고르기 %.4f (반대 %.4f), 나아짐 %d / 나빠짐 %d (0.005 기준)" % (
        np.mean([r["base"] for r in rows]), np.mean([r["pitch"] for r in rows]), np.mean([r["inverse"] for r in rows]),
        (d > 0.005).sum(), (d < -0.005).sum()))


if __name__ == "__main__":
    {"decomp": decomp, "run": run, "score": score, "synth": synth}[sys.argv[1]]()
