"""(29차 규칙 1) 글줄을 씨앗으로 한 꼭짓점 후보: 후보 '생성' 실패 30 장을 줄일 수 있나.

    .venv/bin/python experiments/textseed_eval.py run     # 101 장: 글줄 묶음 둘레를 잘라 detect_quad(L1)를 다시 돌림
    .venv/bin/python experiments/textseed_eval.py score   # results/textseed_eval.csv 와 요약

생각: 종이가 사진 일부만 차지하거나 배경이 복잡하면 후보에 정답이 없다(생성 실패). 글줄은 종이 위에만 있으니
글줄 묶음을 찾아 그 둘레만 잘라 키운 뒤 같은 검출기를 다시 돌리면 정답 후보가 나올 수 있다.
  text_block  블랙햇 잉크 맵을 0..175도로 돌려 가며 가로로 닫고, 글자 조각 여럿이 이어진 납작한 성분(글줄)이
              가장 길게 잡히는 각도를 고른다. 줄을 문단 덩어리로 묶어 가장 큰 덩어리를 쓴다.
  crop_quad   덩어리 둘레(+0.8 배 여백)를 잘라 긴 변 1000 으로 키우고 detect_quad(level=1). 찾은 사각형이
              잘린 상자 테두리에 닿으면 상자를 1.5 배로 넓혀 다시(최대 3 번).
고르기: 기본 결과와 글줄 후보 중 어느 것을 쓸지. 두 사각형을 각각 펴서 글줄 수를 세고, 글줄 후보 쪽이
1.5 배 넘게 많고 유효할 때만 바꾼다 (펴서 글이 더 많이 보이면 종이를 더 잘 잡은 것).
"""
from __future__ import annotations

import csv
import os
import pickle
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from docunet_gt_eval import OUT, corner_d, photos  # noqa: E402
from docscan.geometry import warp  # noqa: E402
from docscan.preprocess import resize_max  # noqa: E402

PKL = os.path.join(OUT, "textseed.pkl")
CSV = os.path.join(ROOT, "results", "textseed_eval.csv")
GT = os.path.join(ROOT, "data", "docunet_gt_corners_full.json")
HIT = 0.02
LINE_RATIO = 1.5
def _ink(small):
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    t = max(18, float(cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]))
    return (bh > t).astype(np.uint8)

def _lines_at(ink, ang, kx=11, max_h=12):
    h, w = ink.shape
    c = (w / 2, h / 2)
    D = int(np.hypot(h, w)) + 2
    M = cv2.getRotationMatrix2D(c, ang, 1.0)
    M[0, 2] += (D - w) / 2; M[1, 2] += (D - h) / 2
    r = cv2.warpAffine(ink, M, (D, D), flags=cv2.INTER_NEAREST)
    cl = cv2.morphologyEx(r, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cl, 8)
    ok = (st[:, 3] >= 3) & (st[:, 3] <= max_h) & (st[:, 2] >= 5 * st[:, 3]) & (st[:, 4] >= 0.4 * st[:, 2] * st[:, 3])
    ok[0] = False
    # 글줄은 글자 조각 여럿이 이어진 것이다: 닫기 전 성분 수가 줄 길이/높이의 1/3 이상 (나뭇결·줄눈은 한두 조각)
    nr, labr = cv2.connectedComponents(r, connectivity=8)
    sel = r > 0
    pairs = np.unique(np.stack([lab[sel], labr[sel]], 1), axis=0)
    nch = np.bincount(pairs[:, 0], minlength=n)
    ok &= nch >= np.maximum(3, st[:, 2] / np.maximum(st[:, 3], 1) / 3.0)
    return ok, lab, st, M, D

def text_block(small, min_lines=4, step=5):
    ink = _ink(small)
    best = None
    for ang in range(0, 180, step):
        ok, lab, st, M, D = _lines_at(ink, ang)
        sc = float(st[ok, 2].sum())
        if best is None or sc > best[0]:
            best = (sc, ang)
    ang = best[1]
    for a in (ang - 2, ang + 2):     # 세밀하게
        ok, lab, st, M, D = _lines_at(ink, a)
        sc = float(st[ok, 2].sum())
        if sc > best[0]:
            best = (sc, a)
    ang = best[1]
    ok, lab, st, M, D = _lines_at(ink, ang)
    idx = np.flatnonzero(ok)
    if len(idx) < min_lines:
        return None, {"n": int(len(idx))}
    m = np.isin(lab, idx).astype(np.uint8)
    hm = float(np.median(st[idx, 3]))
    # 줄끼리 이어 문단 덩어리: 세로로 줄 간격만큼, 가로로 글자 몇 개만큼
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (int(6 * hm) | 1, int(5 * hm) | 1))
    grown = cv2.dilate(m, k)
    n, lab2, st2, _ = cv2.connectedComponentsWithStats(grown, 8)
    score = np.zeros(n)
    cnt = np.zeros(n, int)
    for i in idx:
        x, y, w, h = st[i, :4]
        j = lab2[y + h // 2, x + w // 2]
        score[j] += w
        cnt[j] += 1
    score[0] = 0
    b = int(np.argmax(score))
    if cnt[b] < min_lines:
        return None, {"n": int(cnt[b])}
    blk = ((lab2 == b) & (m > 0)).astype(np.uint8)
    Mi = cv2.invertAffineTransform(M)
    blk = cv2.warpAffine(blk, Mi, (small.shape[1], small.shape[0]), flags=cv2.INTER_NEAREST)
    return blk, {"n": int(cnt[b]), "ang": ang, "h": hm}

def crop_quad(small, pad=0.8, min_side=0.12, grow=1.5, tries=3):
    """글줄 묶음 둘레를 잘라 키운 뒤 기존 검출기(detect_quad Level 1)를 다시 돌린다.
    찾은 사각형이 잘린 상자 테두리에 닿으면(종이가 잘렸다) 상자를 grow 배 넓혀 한 번 더 찾는다."""
    from docscan.pipeline import detect_quad
    blk, info = text_block(small)
    if blk is None:
        return None, info
    ys, xs = np.nonzero(blk)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    H, W = small.shape[:2]
    side = max(x1 - x0, y1 - y0, min_side * max(H, W))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = (0.5 + pad) * side
    info["hull"] = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)).reshape(-1, 2).tolist()
    out = None
    for t in range(tries):
        X0, X1 = int(max(0, cx - half)), int(min(W, cx + half))
        Y0, Y1 = int(max(0, cy - half)), int(min(H, cy + half))
        info["box"] = (X0, Y0, X1, Y1)
        if (X1 - X0) * (Y1 - Y0) > 0.9 * H * W:     # 이미 사진 대부분이면 다시 돌릴 뜻이 없다
            info["skip"] = "box_is_frame"
            break
        crop = small[Y0:Y1, X0:X1]
        s = 1000.0 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        q, stage, qual, valid, reason, steps, cands = detect_quad(crop, level=1)
        info.update(stage=stage, valid=bool(valid), quality=float(qual or 0), reason=reason, tries=t + 1)
        if q is None:
            break
        q = np.asarray(q, np.float32).reshape(4, 2)
        out = q / s + [X0, Y0]
        ch, cw = crop.shape[:2]
        m = 0.01 * max(ch, cw)
        touch = []
        for edge, cond in (("l", X0 > 0 and (q[:, 0] <= m).sum() >= 2), ("r", X1 < W and (q[:, 0] >= cw - 1 - m).sum() >= 2),
                           ("t", Y0 > 0 and (q[:, 1] <= m).sum() >= 2), ("b", Y1 < H and (q[:, 1] >= ch - 1 - m).sum() >= 2)):
            if cond:
                touch.append(edge)
        info["touch"] = "".join(touch)
        if not touch:
            break
        half *= grow
    return out, info


def line_count(small, quad):
    """사각형으로 편 영상(높이 1000)의 글줄 수와 길이 합."""
    if quad is None:
        return 0, 0
    w = warp(small, np.asarray(quad, np.float32).reshape(4, 2))
    s = 1000.0 / w.shape[0]
    w = cv2.resize(w, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    ok, lab, st, M, D = _lines_at(_ink(w), 0)
    return int(ok.sum()), int(st[ok, 2].sum())


def run():
    import json
    gtc = json.load(open(GT))
    from docscan.pipeline import detect_quad
    res = pickle.load(open(PKL, "rb")) if os.path.exists(PKL) else {}
    for pid, p in photos():
        if pid in res or not (gtc.get(pid) or {}).get("quad"):
            continue
        small, _ = resize_max(cv2.imread(p), 1000)
        gt = np.array(gtc[pid]["quad"])
        t = time.time()
        q, info = crop_quad(small)
        dt = time.time() - t
        info.pop("hull", None)
        bq = detect_quad(small, level=1)[0]     # 기본 검출 (파이프라인과 같은 작업 해상도)
        bq = None if bq is None else np.asarray(bq, np.float32).reshape(4, 2)
        res[pid] = dict(d=None if q is None else corner_d(q, gt, small.shape), info=info, sec=dt,
                        base=None if bq is None else corner_d(bq, gt, small.shape),
                        lines_base=line_count(small, bq), lines_text=line_count(small, q))
        pickle.dump(res, open(PKL, "wb"))
        print(pid, "base", res[pid]["base"], "text", res[pid]["d"], res[pid]["lines_base"], res[pid]["lines_text"],
              round(dt, 1), flush=True)


def score():
    res = pickle.load(open(PKL, "rb"))
    hit = lambda d: d is not None and d <= HIT  # noqa: E731
    rows, n = [], dict(base=0, text=0, union=0, chosen=0, gain=0, loss=0)
    for pid, r in sorted(res.items()):
        lb, lt = r["lines_base"][0], r["lines_text"][0]
        swap = r["d"] is not None and r["info"].get("valid") and lt > LINE_RATIO * max(lb, 1)
        d = r["d"] if swap else r["base"]
        n["base"] += hit(r["base"]); n["text"] += hit(r["d"]); n["union"] += hit(r["base"]) or hit(r["d"])
        n["chosen"] += hit(d); n["gain"] += hit(d) and not hit(r["base"]); n["loss"] += hit(r["base"]) and not hit(d)
        rows.append(dict(id=pid, base_d=r["base"], text_d=r["d"], valid=r["info"].get("valid"),
                         stage=r["info"].get("stage"), lines_base=lb, lines_text=lt, swap=bool(swap),
                         sec=round(r["sec"], 1)))
    with open(CSV, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    print(len(rows), n, "mean sec", round(np.mean([r["sec"] for r in res.values()]), 1))


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]]()
