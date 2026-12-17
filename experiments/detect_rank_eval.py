"""DocUNet 꼭짓점 오류는 '후보 순위' 문제인가 '후보 생성' 문제인가, 그리고 순위를 바꾸면 나아지나.

    .venv/bin/python experiments/detect_rank_eval.py collect   # detect_quad(Level 1) 후보를 모아 output/docunet_eval/cands.pkl
    .venv/bin/python experiments/detect_rank_eval.py report    # 아래 세 가지를 잰다

  oracle   후보 중 하나라도 정답(꼭짓점 2%)에 맞는 장 수 — 순위를 완벽히 고쳐도 이 위로는 못 간다
  learned  후보 특징(combined·넓이·대비·지지·fill·출처 규칙)으로 로지스틱 순위기를 쪽 단위 5겹 교차검증으로 학습
  text     후보 안에 든 글자 같은 획(블랙햇 작은 성분)의 몫으로 순위를 바꾸는 규칙 몇 가지
정답 꼭짓점은 긴 변 1000 px 좌표 = 작업 해상도 좌표 (data/docunet_gt_corners_full.json, 101장).
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from docunet_gt_eval import OUT, corner_d, photos  # noqa: E402

PKL = os.path.join(OUT, "cands.pkl")
H = lambda d: d is not None and d <= 0.02  # noqa: E731


def ink_map(small):
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    n, lab, st, _ = cv2.connectedComponentsWithStats((bh > 25).astype(np.uint8))
    keep = np.zeros(n, bool)
    keep[1:] = (st[1:, 4] >= 4) & (st[1:, 4] <= 300) & (st[1:, 2] <= 30) & (st[1:, 3] <= 30)
    return keep[lab]


def collect():
    from docscan.pipeline import detect_quad
    from docscan.preprocess import resize_max
    gtc = json.load(open(os.path.join(ROOT, "data", "docunet_gt_corners_full.json")))
    out = {}
    for pid, p in photos():
        lab = gtc.get(pid)
        if not lab or not lab.get("quad"):
            continue
        small, _ = resize_max(cv2.imread(p), 1000)
        q, stage, _q, _v, _r, _s, cands = detect_quad(small, level=1)
        gq = np.asarray(lab["quad"], float)
        ink = ink_map(small)
        tot = max(int(ink.sum()), 1)
        cs = []
        for c in cands:
            quad = np.asarray(c.quad).reshape(4, 2)
            m = np.zeros(ink.shape, np.uint8)
            cv2.fillConvexPoly(m, np.int32(quad), 1)
            inside = int((ink & (m > 0)).sum())
            cs.append(dict(d=corner_d(quad, gq, small.shape), method=c.method, comb=c.combined, area=c.area_ratio,
                           fill=c.fill, contrast=c.contrast, support=c.support,
                           cover=inside / tot, dens=inside / max(int(m.sum()), 1)))
        out[pid] = dict(sel=corner_d(None if q is None else np.asarray(q).reshape(4, 2), gq, small.shape),
                        stage=stage, cands=cs)
        print(pid, out[pid]["sel"], len(cs), flush=True)
    pickle.dump(out, open(PKL, "wb"))


def _ev(o, pick):
    hit = gain = lose = 0
    for v in o.values():
        if not v["cands"]:
            hit += H(v["sel"])
            continue
        h = H(pick(v["cands"])["d"])
        hit += h
        gain += h and not H(v["sel"])
        lose += (not h) and H(v["sel"])
    return hit, gain, lose


def report():
    o = pickle.load(open(PKL, "rb"))
    base = sum(H(v["sel"]) for v in o.values())
    oracle = sum(any(H(c["d"]) for c in v["cands"]) for v in o.values())
    print(f"n={len(o)}  selected {base}  oracle(any candidate) {oracle}  -> 순위 문제 {oracle - base}, "
          f"후보 생성 문제 {len(o) - oracle}")
    best = lambda key: (lambda cs: max(cs, key=key))  # noqa: E731
    print("comb (현재)", _ev(o, best(lambda c: c["comb"])))
    for name, key in [("comb*cover", lambda c: c["comb"] * c["cover"]),
                      ("comb^2*cover*dens^.25", lambda c: c["comb"] ** 2 * c["cover"] * c["dens"] ** .25)]:
        print(name, _ev(o, best(key)))
    for th in (0.3, 0.5, 0.7):
        def veto(cs, th=th):
            ok = [c for c in cs if c["cover"] >= th]
            return max(ok or cs, key=lambda c: c["comb"])
        print(f"veto cover<{th}", _ev(o, veto))
    for dl in (0.02, 0.05):
        def band(cs, dl=dl):
            b = max(c["comb"] for c in cs)
            return max([c for c in cs if c["comb"] >= b - dl], key=lambda c: c["cover"])
        print(f"band {dl} by cover", _ev(o, band))
    # 학습한 순위기 (쪽 단위 5겹 교차검증)
    meths = sorted({c["method"].split("+")[0] for v in o.values() for c in v["cands"]})

    def feat(c):
        f = [c["comb"], c["area"], c["area"] ** 2, c["contrast"], c["support"],
             c["fill"] if c["fill"] >= 0 else 0.5, float(c["fill"] < 0)]
        return f + [float(c["method"].split("+")[0] == k) for k in meths] + \
            [float("refit" in c["method"]), float("expand" in c["method"])]

    ids = sorted(o)
    pages = sorted({i.split("_")[0] for i in ids})
    np.random.default_rng(0).shuffle(pages)
    fold = {p: i % 5 for i, p in enumerate(pages)}
    hit = gain = lose = 0
    for k in range(5):
        tr = [i for i in ids if fold[i.split("_")[0]] != k]
        X = np.array([feat(c) for i in tr for c in o[i]["cands"]])
        y = np.array([H(c["d"]) for i in tr for c in o[i]["cands"]], float)
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - mu) / sd
        w, b = np.zeros(Z.shape[1]), 0.0
        sw = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
        for _ in range(400):
            g = (1 / (1 + np.exp(-(Z @ w + b))) - y) * sw
            w -= 0.5 * (Z.T @ g / len(y) + w / len(y))
            b -= 0.5 * g.mean()
        for i in (i for i in ids if fold[i.split("_")[0]] == k):
            cs = o[i]["cands"]
            if not cs:
                hit += H(o[i]["sel"])
                continue
            s = ((np.array([feat(c) for c in cs]) - mu) / sd) @ w + b
            h = H(cs[int(np.argmax(s))]["d"])
            hit += h
            gain += h and not H(o[i]["sel"])
            lose += (not h) and H(o[i]["sel"])
    print("learned ranker (5-fold by page)", (hit, gain, lose))


if __name__ == "__main__":
    {"collect": collect, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
