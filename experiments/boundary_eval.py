"""경계 곡선 보정 평가: 배경 위에 놓인 페이지에 정답을 아는 변형(휨, 구김)을 입히고 정답 변위로 잰다.

7절의 합성 곡률은 페이지만 있는 이미지라 가장자리가 보이지 않고, 양방향 곡률의 가로 변위도
가장자리에서 0 이라 경계 곡선으로는 잴 수 없었다. 실제 종이는 휘면 가장자리도 같이 휜다.
그래서 여기서는 페이지를 배경(나뭇결 같은 잡음) 위에 놓고 페이지와 배경 전체를 변형한다.

변형 종류
  bend    : 낮은 주파수 무작위 변위 (가로, 세로 모두, 페이지 높이의 1.5~3%, 페이지당 0.2~0.7 주기).
            종이는 늘어나지 않으므로 실제 휨은 낮은 주파수이고 가장자리도 함께 휜다.
  crumple : bend + 무작위 접힘선 3~4개 (접힌 쪽이 기울어 짧아 보이도록 접힘선 법선 방향으로 압축)

방법 (모두 정답 사각형 = 변형된 페이지 꼭짓점에서 시작해, 검출 오차와 분리한다)
  homography      : 원근 변환만
  surface         : 원근 변환 + 텍스트 라인 2D 곡면 (7절)
  boundary        : 경계 곡선 Coons 패치 (마스크는 GrabCut)
  boundary+surface: 둘 다

지표: 출력 각 픽셀이 실제로 읽은 평평한 페이지 좌표와 있어야 할 좌표의 차이 (페이지 높이 1000 기준 px).
  err_y, err_x : 행/열 중앙값을 뺀 잔차 (곧기, 7절과 같은 정의)
  abs          : 중앙값을 빼지 않은 전체 위치 오차의 평균 (페이지 안 위치가 맞는가)

python experiments/boundary_eval.py -> results/boundary_eval.csv, results/figures/boundary_synthetic.jpg
"""
from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from docscan.boundary import boundary_maps, upsample_mask  # noqa: E402
from docscan.dewarp import paper_outlines, surface_dewarp_maps, text_lines  # noqa: E402
from docscan.pipeline import scan, scan_binarize  # noqa: E402
from docscan.preprocess import resize_max  # noqa: E402
from docscan.region import grabcut_paper_mask  # noqa: E402

from common import OUTPUT, RESULTS, FIGURES, load_image  # noqa: E402

KEYS = ("cv19_05", "cv19_11", "cv19_19", "cv19_12")


def background(h, w, rng):
    """나뭇결 비슷한 어두운 배경."""
    n = rng.normal(0, 1, (h // 8 + 2, w // 2 + 2)).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    n = cv2.GaussianBlur(n, (0, 0), 2)
    base = np.array([40, 70, 110], np.float32)  # BGR 갈색
    img = base[None, None] * (1 + 0.25 * n[..., None])
    return np.clip(img, 0, 255).astype(np.uint8)


def make_field(h, w, box, kind, rng):
    """d(p): 변형된 좌표 p 에서 평평한 캔버스 좌표 = p + d(p). box = 페이지 (x0, y0, pw, ph)."""
    x0, y0, pw, ph = box
    amp = ph * rng.uniform(0.015, 0.03)
    modes = []
    for _ in range(3):
        modes.append((rng.uniform(0.2, 0.7), rng.uniform(0.2, 0.7), rng.uniform(0, 2 * np.pi),
                      rng.uniform(0, 2 * np.pi), rng.normal(0, 1), rng.normal(0, 1)))
    creases = []
    if kind == "fold":
        # (6차) 접힌 종이: 페이지를 가로지르는 곧은 접힘선 1~2개 (가로 또는 세로 ±10도), 굽힘은 약하게
        amp *= 0.3
        for _ in range(rng.integers(1, 3)):
            ang = rng.choice([0.0, np.pi / 2]) + np.radians(rng.uniform(-10, 10))
            n = np.array([np.cos(ang), np.sin(ang)])
            c = np.array([x0 + pw * rng.uniform(0.3, 0.7), y0 + ph * rng.uniform(0.3, 0.7)])
            creases.append((n, c, rng.uniform(0.03, 0.06) * rng.choice([-1, 1])))
    if kind == "crumple":
        for _ in range(rng.integers(3, 5)):
            ang = rng.uniform(0, np.pi)
            n = np.array([np.cos(ang), np.sin(ang)])
            c = np.array([x0 + pw * rng.uniform(0.25, 0.75), y0 + ph * rng.uniform(0.25, 0.75)])
            creases.append((n, c, rng.uniform(0.02, 0.05) * rng.choice([-1, 1])))

    def d(X, Y):
        U = (X - x0) / pw
        V = (Y - y0) / ph
        dx = np.zeros_like(X, dtype=np.float64)
        dy = np.zeros_like(X, dtype=np.float64)
        for fu, fv, pu, pv, ax, ay in modes:
            s = np.cos(2 * np.pi * fu * U + pu) * np.cos(2 * np.pi * fv * V + pv)
            dx += amp * ax * s / 3
            dy += amp * ay * s / 3
        for n, c, a in creases:
            sd = (X - c[0]) * n[0] + (Y - c[1]) * n[1]
            k = a * np.maximum(sd, 0) / np.sqrt(1 + (sd / (0.02 * ph)) ** -2 + 1e-12)  # 접힘선에서 꺾임 (약간 둥글게)
            dx += k * n[0]
            dy += k * n[1]
        return dx, dy
    return d


def deform(canvas, d):
    h, w = canvas.shape[:2]
    X, Y = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dx, dy = d(X, Y)
    return cv2.remap(canvas, (X + dx).astype(np.float32), (Y + dy).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


def invert_point(c, d, iters=30):
    p = np.array(c, np.float64)
    for _ in range(iters):
        dx, dy = d(np.array([p[0]]), np.array([p[1]]))
        p = np.array(c) - np.array([dx[0], dy[0]])
    return p


def errors(X, Y, d, box):
    """출력 (W, H) 픽셀이 읽은 변형 좌표 (X, Y) -> 평평한 페이지 좌표와 이상적 좌표의 차이."""
    x0, y0, pw, ph = box
    H, W = X.shape
    dx, dy = d(X.astype(np.float64), Y.astype(np.float64))
    fx = X + dx - x0
    fy = Y + dy - y0
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    ix = u * (pw - 1) / (W - 1)
    iy = v * (ph - 1) / (H - 1)
    rx, ry = fx - ix, fy - iy
    m = np.zeros((H, W), bool)
    m[int(.03 * H):int(.97 * H), int(.03 * W):int(.97 * W)] = True
    s = 1000.0 / ph
    # 가장자리 띠 (3~12%): 배경이 들어오거나 종이가 잘리는 곳
    band = np.zeros((H, W), bool)
    band[int(.03 * H):int(.97 * H), int(.03 * W):int(.97 * W)] = True
    band[int(.12 * H):int(.88 * H), int(.12 * W):int(.88 * W)] = False
    ry_s = ry - np.median(ry, axis=1, keepdims=True)
    rx_s = rx - np.median(rx, axis=0, keepdims=True)
    ab = np.hypot(rx, ry)
    return {"err_y": float(np.abs(ry_s[m]).mean() * s), "err_x": float(np.abs(rx_s[m]).mean() * s),
            "abs": float(ab[m].mean() * s), "abs95": float(np.percentile(ab[m], 95) * s),
            "abs_edge": float(ab[band].mean() * s)}


def compose_surface(img_out, X, Y, mask_full=None):
    lines = text_lines(scan_binarize(img_out))
    if len(lines) < 4:
        return X, Y, False
    if mask_full is not None:
        # (11차) 종이 위/아래 외곽선을 '곧아야 할 선'으로 더한다 (펴진 좌표로 옮긴 마스크에서)
        pw = cv2.remap(mask_full.astype(np.uint8), X, Y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        fr = np.zeros(mask_full.shape[:2], np.uint8)
        fr[3:-3, 3:-3] = 1
        ip = cv2.remap(fr, X, Y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        lines = lines + paper_outlines(pw, ip)
    maps, info = surface_dewarp_maps(img_out.shape, lines)
    if maps is None:
        return X, Y, False
    Xs, Ys = maps
    X2 = cv2.remap(X.astype(np.float32), Xs, Ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    Y2 = cv2.remap(Y.astype(np.float32), Xs, Ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return X2, Y2, True


def run_case(flat, kind, seed):
    rng = np.random.default_rng(seed)
    ph, pw = flat.shape[:2]
    mg = int(0.12 * ph)
    h, w = ph + 2 * mg, pw + 2 * mg
    canvas = background(h, w, rng)
    canvas[mg:mg + ph, mg:mg + pw] = flat
    box = (mg, mg, pw, ph)
    d = make_field(h, w, box, kind, rng)
    img = deform(canvas, d)
    corners = [(mg, mg), (mg + pw - 1, mg), (mg + pw - 1, mg + ph - 1), (mg, mg + ph - 1)]
    quad = np.array([invert_point(c, d) for c in corners], np.float32)
    W, H = pw, ph
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    Hm = cv2.getPerspectiveTransform(quad, dst)
    Hinv = np.linalg.inv(Hm)
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    den = Hinv[2, 0] * u + Hinv[2, 1] * v + Hinv[2, 2]
    Xh = ((Hinv[0, 0] * u + Hinv[0, 1] * v + Hinv[0, 2]) / den).astype(np.float32)
    Yh = ((Hinv[1, 0] * u + Hinv[1, 1] * v + Hinv[1, 2]) / den).astype(np.float32)

    small, s = resize_max(img, 1000)
    m = grabcut_paper_mask(small, quad * s)
    mask_full = upsample_mask(m, img.shape) if m is not None else None

    out = {}
    out["homography"] = (Xh, Yh)
    warped = cv2.remap(img, Xh, Yh, cv2.INTER_LINEAR)
    Xs, Ys, ok = compose_surface(warped, Xh, Yh)
    out["surface"] = (Xs, Ys)
    binfo = {}
    if mask_full is not None:
        Xb, Yb, binfo = boundary_maps(img.shape, quad, mask_full, (W, H))
        out["boundary"] = (Xb, Yb)
        wb = cv2.remap(img, Xb, Yb, cv2.INTER_LINEAR)
        Xbs, Ybs, _ = compose_surface(wb, Xb, Yb)
        out["boundary+surface"] = (Xbs, Ybs)
        Xx, Yx, _ = boundary_maps(img.shape, quad, mask_full, (W, H), sides=("left", "right"))
        wx = cv2.remap(img, Xx, Yx, cv2.INTER_LINEAR)
        Xxs, Yxs, _ = compose_surface(wx, Xx, Yx)
        out["boundary_x+surface"] = (Xxs, Yxs)
        Xo, Yo, _ = compose_surface(wx, Xx, Yx, mask_full)
        out["boundary_x+surface+outline"] = (Xo, Yo)   # (11차)
        # (6차) 꺾인 직선 모델(접힘선마다 따로 펴기)을 켠 비교군. 채택하지 않아 기본은 다항식만 쓴다.
        Xp, Yp, _ = boundary_maps(img.shape, quad, mask_full, (W, H), sides=("left", "right"), allow_hinge=True)
        wp = cv2.remap(img, Xp, Yp, cv2.INTER_LINEAR)
        Xps, Yps, _ = compose_surface(wp, Xp, Yp)
        out["boundary_x_hinge+surface"] = (Xps, Yps)
    res = {k: errors(X, Y, d, box) for k, (X, Y) in out.items()}
    imgs = {k: cv2.remap(img, X, Y, cv2.INTER_LINEAR) for k, (X, Y) in out.items()}
    return img, quad, res, imgs, binfo


def main():
    rows, panel = [], []
    for key in KEYS:
        # 평평한 원본: Level 1 출력을 그 자리에서 만든다 (output/ 의 파일은 Level 2 결과라 다른 실험과 함께 돌면 바뀐다)
        flat = scan(load_image(key), level=1).warped
        flat, _ = resize_max(flat, 1000)
        for kind in ("bend", "crumple", "fold"):
            for seed in range(3):
                img, quad, res, imgs, binfo = run_case(flat, kind, seed + 100 * KEYS.index(key))
                row = {"id": key, "kind": kind, "seed": seed}
                for meth, e in res.items():
                    for mk, mv in e.items():
                        row[f"{mk}_{meth}"] = round(mv, 2)
                row["boundary_info"] = {k: v.get("deg") for k, v in binfo.items() if isinstance(v, dict)}
                rows.append(row)
                print(row)
                if seed == 0 and key in ("cv19_05", "cv19_11"):
                    v = img.copy()
                    cv2.polylines(v, [np.int32(quad)], True, (0, 0, 255), 3)
                    tiles = [v] + [imgs[k] for k in ("homography", "surface", "boundary+surface") if k in imgs]
                    tiles = [cv2.resize(t, (int(t.shape[1] * 420 / t.shape[0]), 420)) for t in tiles]
                    panel.append(np.hstack(tiles))
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("id", "kind", "seed"), k))
    with open(os.path.join(RESULTS, "boundary_eval.csv"), "w", newline="", encoding="utf-8") as fp:
        wr = csv.DictWriter(fp, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    if panel:
        W = max(p.shape[1] for p in panel)
        panel = [cv2.copyMakeBorder(p, 0, 0, 0, W - p.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in panel]
        cv2.imwrite(os.path.join(FIGURES, "boundary_synthetic.jpg"), np.vstack(panel), [cv2.IMWRITE_JPEG_QUALITY, 85])
    # 요약
    for kind in ("bend", "crumple", "fold"):
        rs = [r for r in rows if r["kind"] == kind]
        print(kind, {m: {k: round(float(np.mean([r[f"{k}_{m}"] for r in rs if f"{k}_{m}" in r])), 2)
                         for k in ("err_y", "err_x", "abs", "abs_edge")}
                     for m in ("homography", "surface", "boundary", "boundary+surface", "boundary_x+surface",
                               "boundary_x_hinge+surface", "boundary_x+surface+outline")})


if __name__ == "__main__":
    main()
