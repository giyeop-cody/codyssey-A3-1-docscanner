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
    res = scan(img, level=3, enhance_output=False)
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


def final_outline(paper, inphoto, step=4):
    """최종 결과 좌표에서 네 변의 종이 외곽이 직선에서 벗어난 정도 (p95 |잔차|, 짧은 변 1000 px 기준).
    결과 영상 끝에 닿은 열(종이가 잘림)과 사진 밖 열은 뺀다. 펴기가 외곽을 따랐다면 외곽은 직선이다."""
    from docscan.dewarp import fit_line_poly
    h, w = paper.shape[:2]
    norm = 1000.0 / min(h, w)
    out = {}
    for which in ("top", "bottom", "left", "right"):
        P, V = (paper, inphoto) if which in ("top", "bottom") else (paper.T, inphoto.T)
        hh, ww = P.shape
        band = int(0.15 * hh)
        xs, ys = [], []
        for x in range(0, ww, step):
            col = np.flatnonzero(P[:, x] > 0)
            if not len(col):
                continue
            first = which in ("top", "left")
            y = int(col[0]) if first else int(col[-1])
            if first and not (2 <= y <= band):
                continue
            if not first and not (hh - 1 - band <= y <= hh - 3):
                continue
            q = y - 3 if first else y + 3
            if V is not None and not (0 <= q < hh and V[q, x] > 0):
                continue
            xs.append(x)
            ys.append(y)
        if len(xs) < 0.3 * ww / step:
            out[which] = None
            continue
        xs, ys = np.array(xs, float), np.array(ys, float)
        c = np.polyfit(xs, ys, 1)
        r = np.abs(ys - np.polyval(c, xs))
        out[which] = round(float(np.percentile(r, 95)) * norm, 1)
    return out


def analyze_final(item):
    key, path = item
    img = cv2.imread(path)
    res = scan(img, level=3, enhance_output=False)
    if res.paper_warped is None:
        return {"id": key, "stage": res.stage, "skip": "no_mask"}
    fo = final_outline(res.paper_warped, res.inphoto_warped)
    if res.paper_padded is not None:  # 자르기 전 여백 영상: 결과 테두리에 잘리지 않은 외곽
        fo.update({f"pad_{k}": v for k, v in final_outline(res.paper_padded, res.inphoto_padded).items()})
    di = res.dewarp_info
    return {"id": key, "stage": res.stage, **{f"final_{k}": v for k, v in fo.items()},
            "dewarp": bool(di.get("accepted")), "n_outlines": di.get("n_outlines", 0), "model": di.get("model"),
            "cv_gain": di.get("cv_gain"), "boundary": bool(res.boundary_info.get("accepted")),
            "bow_after": res.straight_after.get("bow")}


def items(which):
    out = []
    if which in ("dewarp", "all"):
        out += [(os.path.splitext(os.path.basename(f))[0], f) for f in sorted(glob.glob("data/extra/dewarp/*"))]
    if which in ("docunet", "all"):
        out += [("docunet_" + os.path.splitext(os.path.basename(f))[0], f) for f in sorted(glob.glob("data/extra/docunet/*"))]
    if which in ("cv19", "all"):
        out += [(os.path.splitext(os.path.basename(f))[0], f) for f in sorted(glob.glob("data/images/cv19_*.png"))]
    return out


def figure(ids, out="results/figures/outline_follow.jpg", dataset="dewarp"):
    """펴진 좌표(원근 변환만 + 여백)에 실제 마스크 경계(초록), 파이프라인이 쓴 경계(빨강),
    제한 없이 맞춘 곡선(하늘색)을 겹친다. 빨강이 직선이면 그 변은 '단순화한 외곽'을 따른 것이다."""
    from docscan.preprocess import resize_max
    tiles = []
    for key in ids:
        path = glob.glob(f"data/extra/{dataset}/{key.replace('docunet_', '')}.*")[0]
        img = cv2.imread(path)
        res = scan(img, level=3, enhance_output=False)
        pm = res.steps.get("paper_mask")
        mfull = upsample_mask((pm > 0).astype(np.uint8), img.shape)
        w0, h0 = output_size(res.quad, img.shape)
        k = min(1.0, 2000.0 / max(w0, h0))
        W, H = int(round(w0 * k)), int(round(h0 * k))
        sd, M, pad = side_data(img.shape, res.quad, mfull, (W, H))
        dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
        Hp = np.array([[1, 0, pad], [0, 1, pad], [0, 0, 1]], np.float64) @ cv2.getPerspectiveTransform(
            np.asarray(res.quad, np.float32), dst)
        vis = cv2.warpPerspective(img, Hp, (W + 2 * pad, H + 2 * pad), borderValue=(40, 40, 40))
        vis = (0.75 * vis).astype(np.uint8)
        bi = res.boundary_info
        accepted = bool(bi.get("applied") and bi.get("accepted"))
        cap = 0.06 * min(W, H)
        th = max(2, int(0.004 * max(W, H)))
        for which, axis in SIDES:
            t, d, ok = sd[which]
            length = W if axis == "row" else H
            if ok.sum() < 10:
                continue
            tt, obs = t[ok], d[ok]
            free = _poly_cv_fit(tt, obs, allow_hinge=False)[0](np.linspace(0, 1, length))
            used = np.zeros(length)
            if accepted and which in bi.get("sides", []) and bi.get(which, {}).get("used"):
                okc = np.abs(obs) <= cap
                model, _, keep = _poly_cv_fit(tt[okc], obs[okc], allow_hinge=False)
                tmin, tmax = tt[okc][keep].min(), tt[okc][keep].max()
                used = np.clip(model(np.clip(np.linspace(0, 1, length), tmin, tmax)), -cap, cap)
            base = pad if which in ("top", "left") else pad + (H if axis == "row" else W) - 1
            s = np.arange(length) + pad

            def pts(off, sel=None):
                o = base + off
                p = np.stack([s, o], 1) if axis == "row" else np.stack([o, s], 1)
                return p if sel is None else p[sel]
            obs_full = np.full(length, np.nan)
            obs_full[(tt * (length - 1)).round().astype(int)] = obs
            for p in pts(obs_full, ok).astype(int):
                cv2.circle(vis, tuple(p), th, (80, 220, 80), -1)
            cv2.polylines(vis, [pts(free).astype(np.int32)], False, (230, 200, 60), th)
            cv2.polylines(vis, [pts(used).astype(np.int32)], False, (40, 40, 240), th)
        vis, _ = resize_max(vis, 700)
        cv2.putText(vis, key, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        tiles.append(vis)
    hmax = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    wmax = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 6, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out



def figure_v11(ids, out="results/figures/outline_follow_v11.jpg"):
    """(11차) 왼쪽: 여백만 두고 글자 줄로 편 결과, 오른쪽: 외곽선도 함께 맞춘 결과. 초록 = 결과 좌표의 종이 외곽."""
    import docscan.pipeline as P
    rows = []
    for key in ids:
        img = cv2.imread(glob.glob(f"data/extra/dewarp/{key}.*")[0])
        pair = []
        for lines in (False, True):
            P.OUTLINE_PADDED, P.OUTLINE_LINES = True, lines
            res = scan(img, level=3, enhance_output=False)
            vis = res.warped.copy()
            if res.paper_warped is not None:
                cs, _ = cv2.findContours((res.paper_warped > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(vis, cs, -1, (0, 200, 0), max(2, vis.shape[0] // 300))
            h = 700
            vis = cv2.resize(vis, (int(vis.shape[1] * h / vis.shape[0]), h))
            cv2.putText(vis, f"{key} {'text+outline' if lines else 'text only'}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 0, 255), 2)
            pair.append(vis)
        rows.append(np.hstack([pair[0], np.full((700, 8, 3), 255, np.uint8), pair[1]]))
    wmax = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 8, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    grid = np.vstack(rows)
    k = min(1.0, 2400 / grid.shape[1])
    cv2.imwrite(out, cv2.resize(grid, None, fx=k, fy=k), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "figure11":
        figure_v11(sys.argv[2].split(","))
        sys.exit(0)
    which = sys.argv[1] if len(sys.argv) > 1 else "dewarp"
    if which.startswith("final"):
        # python experiments/outline_follow.py final <set> <tag> [off]  -> results/outline_final_<set>_<tag>.csv
        import docscan.pipeline as P
        mode = sys.argv[4] if len(sys.argv) > 4 else "on"
        P.OUTLINE_LINES = mode not in ("off", "padonly")
        P.OUTLINE_PADDED = mode != "off"
        with Pool(4) as p:
            rows = list(p.imap(analyze_final, items(sys.argv[2])))
        keys = ["id", "stage", "final_top", "final_bottom", "final_left", "final_right", "final_pad_top", "final_pad_bottom", "final_pad_left", "final_pad_right", "dewarp", "n_outlines",
                "model", "cv_gain", "boundary", "bow_after", "skip"]
        fn = f"results/outline_final_{sys.argv[2]}_{sys.argv[3]}.csv"
        with open(fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(fn)
        sys.exit(0)
    if which == "figure":
        print(figure(sys.argv[2].split(",")))
        sys.exit(0)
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
