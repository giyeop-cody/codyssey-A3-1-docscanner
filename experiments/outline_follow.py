"""(11차) 휜·접힌 종이에서 결과가 실제 외곽선을 따르는가, 단순화한 외곽을 따르는가.

펴진 좌표(원근 변환 + 여백)로 종이 마스크를 옮겨, 네 변마다 마스크 경계가 직선 변에서 벗어난 양 δ(t) 를 잰다
(boundary._side_offsets, 사진 테두리에 걸린 점 제외). 그리고 세 가지 모델과의 차이를 잰다 (높이·너비 1000 px 기준 px).
  straight : δ = 0           사각형 4점의 원근 변환만 쓴 경우 (외곽을 직선으로 단순화)
  used     : 파이프라인이 실제로 쓴 경계 곡선 (경계 보정이 채택되지 않았거나 그 변을 쓰지 않았으면 0)
  free     : 같은 다항식 맞춤을 상한(6%)·변 선택 없이 맞춘 곡선 (곡선 모델 자체의 한계)
변마다 '버려진 이유'(변 선택, 상한, 유효 점 부족, 마스크 불일치, 경계 보정 거부)를 함께 남긴다.
    python experiments/outline_follow.py [dewarp|docunet|all]
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from docscan.boundary import _poly_cv_fit, _side_offsets, upsample_mask  # noqa: E402
from docscan.geometry import output_size  # noqa: E402
from docscan.pipeline import scan  # noqa: E402

SIDES = (("top", "row"), ("bottom", "row"), ("left", "col"), ("right", "col"))


def side_data(image_shape, quad, mask_full, size, pad_ratio=0.06):
    W, H = size
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    Hm = cv2.getPerspectiveTransform(np.asarray(quad, np.float32), dst)
    pad = int(round(pad_ratio * max(W, H)))
    Hp = np.array([[1, 0, pad], [0, 1, pad], [0, 0, 1]], np.float64) @ Hm
    canvas = (W + 2 * pad, H + 2 * pad)
    M = cv2.warpPerspective(mask_full.astype(np.uint8), Hp, canvas, flags=cv2.INTER_NEAREST, borderValue=0)
    frame = np.ones(image_shape[:2], np.uint8)
    frame[:3], frame[-3:], frame[:, :3], frame[:, -3:] = 0, 0, 0, 0
    V = cv2.warpPerspective(frame, Hp, canvas, flags=cv2.INTER_NEAREST, borderValue=0)
    out = {}
    for which, axis in SIDES:
        length = W if axis == "row" else H
        out[which] = _side_offsets(M, V, pad, length, axis, which)
    return out, M, pad


def analyze(item):
    key, path = item
    img = cv2.imread(path)
    res = scan(img, level=2, enhance_output=False)
    row = {"id": key, "stage": res.stage}
    pm = res.steps.get("paper_mask")
    if res.quad is None or pm is None:
        row["skip"] = "no_quad_or_mask"
        return row, None
    s = 1000.0 / max(img.shape[:2])
    mfull = upsample_mask((cv2.resize(pm, None, fx=1, fy=1) > 0).astype(np.uint8), img.shape)
    w0, h0 = output_size(res.quad, img.shape)
    k = min(1.0, 2000.0 / max(w0, h0))
    W, H = int(round(w0 * k)), int(round(h0 * k))
    sd, M, pad = side_data(img.shape, res.quad, mfull, (W, H))
    norm = 1000.0 / min(W, H)
    bi = res.boundary_info
    accepted = bool(bi.get("applied") and bi.get("accepted"))
    row.update(boundary_applied=bool(bi.get("applied")), boundary_accepted=accepted,
               boundary_reason=bi.get("reason", ""), sides_used=",".join(bi.get("sides", [])),
               dewarp=bool(res.dewarp_info.get("accepted")))
    cap = 0.06 * min(W, H)
    per = {}
    for which, _ in SIDES:
        t, d, ok = sd[which]
        r = {"valid": round(float(ok.mean()), 2)}
        if ok.sum() < 10:
            r["why"] = "no_boundary"
            per[which] = r
            continue
        obs = d[ok]
        tt = t[ok]
        si = bi.get(which, {}) if accepted else {}
        if accepted and which not in bi.get("sides", []):
            why = "side_not_selected(text_lines)"
        elif not bi.get("applied"):
            why = "boundary_off:" + str(bi.get("reason", ""))
        elif not accepted:
            why = "boundary_rejected(bow)"
        elif not si.get("used"):
            why = si.get("reason") or f"valid<{0.3}"
        else:
            why = "used:" + si.get("deg", "")
        # 실제로 쓴 곡선을 boundary_maps 와 같은 방식으로 다시 만든다
        used = np.zeros_like(obs)
        if why.startswith("used"):
            okc = np.abs(obs) <= cap
            model, name, keep = _poly_cv_fit(tt[okc], obs[okc], allow_hinge=False)
            tmin, tmax = tt[okc][keep].min(), tt[okc][keep].max()
            used = np.clip(model(np.clip(tt, tmin, tmax)), -cap, cap)
            r["trimmed"] = round(1 - float(keep.mean()), 3)
        model_f, name_f, keep_f = _poly_cv_fit(tt, obs, allow_hinge=False)
        free = model_f(tt)
        r.update(why=why, over_cap=round(float((np.abs(obs) > cap).mean()), 3),
                 straight_p95=round(float(np.percentile(np.abs(obs), 95)) * norm, 1),
                 used_p95=round(float(np.percentile(np.abs(obs - used), 95)) * norm, 1),
                 free_p95=round(float(np.percentile(np.abs(obs - free), 95)) * norm, 1),
                 free_deg=name_f, free_trimmed=round(1 - float(keep_f.mean()), 3))
        per[which] = r
    row["sides"] = per
    return row, None


def items(which):
    out = []
    if which in ("dewarp", "all"):
        out += [(os.path.splitext(os.path.basename(f))[0], f) for f in sorted(glob.glob("data/extra/dewarp/*"))]
    if which in ("docunet", "all"):
        out += [("docunet_" + os.path.splitext(os.path.basename(f))[0], f) for f in sorted(glob.glob("data/extra/docunet/*"))]
    if which in ("cv19", "all"):
        out += [(os.path.splitext(os.path.basename(f))[0], f) for f in sorted(glob.glob("data/images/cv19_*.png"))]
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "dewarp"
    with Pool(4) as p:
        rows = [r for r, _ in p.imap(analyze, items(which))]
    os.makedirs("results", exist_ok=True)
    with open(f"results/outline_follow_{which}.json", "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    flat = []
    for r in rows:
        for sname, sv in r.get("sides", {}).items():
            flat.append({"id": r["id"], "stage": r["stage"], "side": sname, **{k: v for k, v in sv.items()},
                         "boundary_accepted": r.get("boundary_accepted"), "dewarp": r.get("dewarp")})
    keys = ["id", "stage", "side", "why", "valid", "over_cap", "straight_p95", "used_p95", "free_p95", "free_deg",
            "free_trimmed", "trimmed", "boundary_accepted", "dewarp"]
    with open(f"results/outline_follow_{which}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(flat)
    print(len(rows), "images,", len(flat), "sides")
