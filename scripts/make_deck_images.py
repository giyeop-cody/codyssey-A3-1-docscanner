#!/usr/bin/env python3
"""프레젠테이션용 중간 이미지를 만든다 (docs/deck_img/).

각 단계가 실제로 무엇을 보는지 한 장씩 남긴다. 글자는 이미지에 넣지 않고 슬라이드 캡션으로 설명한다.
    PYTHONPATH=.:scripts .venv/bin/python scripts/make_deck_images.py
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from make_synth_bookwarp import MARGIN, W, H, background, compose, curl, render_page  # noqa: E402
from docscan.preprocess import (flatten_adaptive, flatten_divide, gaussian_blur, odd,  # noqa: E402
                                resize_max, scan_binarize, to_gray)
from docscan.detect import (QuadScorer, _side_samples, canny_edges, contour_quads,  # noqa: E402
                            level1_candidates, score_candidates)
from docscan.geometry import order_points, warp                    # noqa: E402
from docscan.region import grabcut_paper_mask                      # noqa: E402

OUT = os.path.join(ROOT, "docs", "deck_img")
os.makedirs(OUT, exist_ok=True)
Q = 88


def save(name, img, max_side=1400):
    if max(img.shape[:2]) > max_side:
        img, _ = resize_max(img, max_side)
    cv2.imwrite(os.path.join(OUT, name), img, [cv2.IMWRITE_JPEG_QUALITY, Q])


def shadow(img, strength=0.45):
    """대각선 그림자를 겹친다 (후처리 데모용)."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx / w * 0.7 + yy / h * 0.5)
    band = np.exp(-((t - 0.55) ** 2) / (2 * 0.13 ** 2))
    return np.clip(img.astype(np.float32) * (1 - strength * band)[..., None], 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 장면
page = render_page(7)
flat_photo, flat_q = compose(page, 7)
curved = curl(page, 74, 52)
curved_photo, curved_q = compose(curved, 7)
save("photo_flat.jpg", flat_photo, 1200)
save("photo_curved.jpg", curved_photo, 1200)
save("gt_flat.jpg", page, 900)

# ---------------------------------------------------------------- 전처리
small, s = resize_max(flat_photo, 1000)
gray = to_gray(small)
blurred, edges = canny_edges(gray)
flatA = flatten_divide(gray)
flatB = flatten_adaptive(gaussian_blur(gray, 5), block=odd(int(0.08 * max(gray.shape))), C=5)
save("p_gray.jpg", gray, 900)
save("p_blur.jpg", blurred, 900)
save("p_edges.jpg", cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), 900)
save("p_flatA.jpg", flatA, 900)
save("p_flatB.jpg", flatB, 900)

# ---------------------------------------------------------------- 윤곽과 4점
contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv2.contourArea, reverse=True)
vis = small.copy()
cv2.drawContours(vis, contours[10:], -1, (210, 210, 210), 1)
cv2.drawContours(vis, contours[:10], -1, (0, 165, 255), 2)
save("contours.jpg", vis, 1100)

quads = contour_quads(edges)
q0 = quads[0] if quads else None
vis = small.copy()
cv2.polylines(vis, [np.round(q0).astype(np.int32)], True, (0, 0, 255), 3, cv2.LINE_AA)
for p in q0:
    cv2.circle(vis, tuple(np.round(p).astype(int)), 10, (0, 255, 255), -1)
save("quad_l0.jpg", vis, 1100)

# ---------------------------------------------------------------- 지지율
scorer = QuadScorer(small)
vis = small.copy()
q = np.asarray(q0, np.float64)
for i in range(4):
    pts = _side_samples(q[i], q[(i + 1) % 4], 6.0)
    ok = scorer._inside(pts)
    p = np.round(pts[ok]).astype(int)
    hit = scorer.dist[p[:, 1], p[:, 0]] <= 3.0
    for pp, h in zip(p, hit):
        cv2.circle(vis, tuple(pp), 2, (0, 255, 0) if h else (0, 0, 255), -1)
    mid = ((q[i] + q[(i + 1) % 4]) / 2)
    out = mid + (mid - q.mean(0)) * 0.13
    cv2.putText(vis, f"{hit.mean():.2f}", tuple(out.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(vis, f"{hit.mean():.2f}", tuple(out.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
cv2.polylines(vis, [np.round(q).astype(np.int32)], True, (255, 200, 0), 2, cv2.LINE_AA)
save("support.jpg", vis, 1100)

# ---------------------------------------------------------------- 후보 6갈래 (한 장에 하나씩)
cands, _ = level1_candidates(small, scorer=scorer)
cands = score_candidates(cands, scorer)
colors = {"contour": (0, 255, 255), "contour_flatA": (0, 165, 255), "contour_flatB": (255, 0, 255),
          "mask": (255, 255, 0), "hough": (0, 255, 0), "lsd": (255, 0, 0), "contour_ref": (128, 255, 0)}
best = {}
for c in cands:
    if not c.valid:
        continue
    k = c.method.split(":")[0]
    if k not in best:
        best[k] = c
order = ["contour", "contour_flatA", "contour_flatB", "mask", "hough", "lsd"]
panels = []
for k in order:
    v = small.copy()
    if k in best:
        cv2.polylines(v, [np.round(best[k].quad).astype(np.int32)], True, colors.get(k, (255, 255, 255)),
                      3, cv2.LINE_AA)
        cv2.polylines(v, [np.round(best[k].quad).astype(np.int32)], True, (0, 0, 0), 1, cv2.LINE_AA)
    panels.append(resize_max(v, 620)[0])
save("candidates6.jpg", np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])]), 1900)

# ---------------------------------------------------------------- 마스크 가설 3개
from docscan import shape as shape_mod                                   # noqa: E402
from docscan.region import background_paper_mask                         # noqa: E402

hyps = {"quad": grabcut_paper_mask(small, q0), "bg": background_paper_mask(small),
        "color": shape_mod.color_paper_mask(small, q0)}
panels = []
for name, m in hyps.items():
    v = small.copy()
    if m is not None:
        ov = v.copy()
        ov[m > 0] = (0.25 * ov[m > 0] + 0.75 * np.array([0, 200, 255])).astype(np.uint8)
        v = cv2.addWeighted(v, 0.25, ov, 0.75, 0)
    cv2.polylines(v, [np.round(q0).astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(v, name, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(v, name, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    panels.append(resize_max(v, 620)[0])
save("masks3.jpg", np.hstack(panels), 1900)

# ---------------------------------------------------------------- 정밀화 (한 변 확대)
from docscan.refine import edge_points_along, _robust_line                 # noqa: E402
qf = order_points(np.asarray(q0, np.float64) / s)
h, w = flat_photo.shape[:2]
diag = float(np.hypot(h, w))
labf = cv2.cvtColor(flat_photo, cv2.COLOR_BGR2LAB)
g = cv2.GaussianBlur(labf[..., 0].astype(np.float32), (0, 0), max(1.0, diag / 1500))
gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
pts, sg = edge_points_along(g, gx, gy, qf[3], qf[0], max(4.0, 0.006 * diag), max(2.0, diag / 600))
ln = _robust_line(pts)

# 전체: L0 의 사각형(빨강) 과 정밀화 뒤 네 점(파랑)
vis = flat_photo.copy()
cv2.polylines(vis, [np.round(qf).astype(np.int32)], True, (0, 0, 255), 3, cv2.LINE_AA)
# 네 변을 같은 방식으로 다시 맞춘 뒤 교차점을 꼭짓점으로 쓴다 (파이프라인과 같은 순서)
from docscan.refine import refine_quad_fullres                             # noqa: E402
qr, _rinfo = refine_quad_fullres(flat_photo, qf)
cv2.polylines(vis, [np.round(qr).astype(np.int32)], True, (255, 0, 0), 3, cv2.LINE_AA)
save("refine_full.jpg", vis, 1200)

# 확대: 왼쪽 변의 중간. 초록 = 기울기 최대점, 파랑 = 로버스트 직선, 빨강 = L0 의 변
mid = (qf[3] + qf[0]) / 2
r = 190
x0, y0 = int(mid[0]), int(mid[1])
x0 = int(min(qf[3][0], qf[0][0]))
crop = flat_photo[max(0, y0 - r):y0 + r, max(0, x0 - r):x0 + r].copy()
ox, oy = max(0, x0 - r), max(0, y0 - r)
for p in pts:
    cv2.circle(crop, (int(p[0] - ox), int(p[1] - oy)), 3, (0, 255, 0), -1)
d = (qf[0] - qf[3]) / np.linalg.norm(qf[0] - qf[3])
c0 = np.median(pts, axis=0)
cv2.line(crop, (int(c0[0] + d[0] * -r - ox), int(c0[1] + d[1] * -r - oy)),
        (int(c0[0] + d[0] * r - ox), int(c0[1] + d[1] * r - oy)), (255, 0, 0), 2, cv2.LINE_AA)
cv2.line(crop, (int(qf[3][0] - ox), int(qf[3][1] - oy)), (int(qf[0][0] - ox), int(qf[0][1] - oy)),
        (0, 0, 255), 2, cv2.LINE_AA)
save("refine.jpg", cv2.resize(crop, None, fx=2.2, fy=2.2, interpolation=cv2.INTER_NEAREST), 1100)

# ---------------------------------------------------------------- 원근 보정
warped, _ = warp(flat_photo, qf, mode="auto")
wr, _ = resize_max(warped, 1400)
save("warp.jpg", wr, 1400)

# ---------------------------------------------------------------- L2: 외곽 곡률 (휜 종이)
from docscan.pipeline import _padded_views, upsample_mask                          # noqa: E402
from docscan.dewarp import paper_outlines, text_lines, dewarp_surface             # noqa: E402
cq = order_points(np.asarray(curved_q, np.float64))
cwr = resize_max(warp(curved_photo, cq, mode="auto")[0], 1400)[0]
csmall, cs = resize_max(curved_photo, 1000)
_m = grabcut_paper_mask(csmall, cq * cs)
mfull = upsample_mask((_m > 0).astype(np.uint8), curved_photo.shape) if _m is not None else \
    np.ones(curved_photo.shape[:2], np.uint8)
pv = _padded_views(curved_photo, cq, cwr.shape, "auto", mfull)
outl = paper_outlines(pv["paper"], pv["inphoto"])
vis = pv["img"].copy()
for xs, ys in outl:
    cv2.polylines(vis, [np.stack([xs, ys], 1).astype(np.int32)], False, (0, 0, 255), 5, cv2.LINE_AA)
save("outline.jpg", vis, 1400)
pad0 = pv["pad"]
zx0 = int(pv["img"].shape[1] * 0.30)
z = vis[max(0, pad0 - 30):pad0 + 120, zx0:zx0 + 420]
save("outline_zoom.jpg", cv2.resize(z, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST), 1400)

# ---------------------------------------------------------------- L3: 경계 보정
# 사각형(빨강)과 달리 종이 외곽(초록)은 곡선이다. 여백 좌표에서 사각형은 [pad, pad+W]x[pad, pad+H] 이다.
cs, _ = cv2.findContours(pv["paper"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
vis = pv["img"].copy()
H0, W0 = cwr.shape[:2]
pad = pv["pad"]
rect = np.float32([[pad, pad], [pad + W0 - 1, pad], [pad + W0 - 1, pad + H0 - 1], [pad, pad + H0 - 1]])
cv2.drawContours(vis, cs, -1, (0, 255, 0), 4)
cv2.polylines(vis, [np.round(rect).astype(np.int32)], True, (0, 0, 255), 3, cv2.LINE_AA)
save("boundary.jpg", vis, 1400)
zx, zy = pad + 30, pad + 30
z = vis[max(0, zy - 90):zy + 150, max(0, zx - 90):zx + 150]
save("boundary_zoom.jpg", cv2.resize(z, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST), 1000)

# ---------------------------------------------------------------- L4: 글줄 곡면
binary = scan_binarize(cwr)
lines = text_lines(binary)
vis = cwr.copy()
for xs, ys in lines:
    cv2.polylines(vis, [np.stack([xs, ys], 1).astype(np.int32)], False, (0, 0, 255), 3, cv2.LINE_AA)
save("textlines.jpg", vis, 1400)
dw, dinfo = dewarp_surface(cwr)
gt_small = cv2.resize(page, (cwr.shape[1], cwr.shape[0]), interpolation=cv2.INTER_AREA)
save("dewarp_ba.jpg", np.hstack([cwr, dw]), 1800)
save("dewarp_gt.jpg", np.hstack([cwr, dw, gt_small]), 2200)

# ---------------------------------------------------------------- 후처리
from docscan.enhance import enhance                                              # noqa: E402
shadowed = shadow(warp(flat_photo, qf, mode="auto")[0], 0.30)
clean, scanbin, einfo = enhance(shadowed)
box = (int(0.06 * clean.shape[1]), int(0.10 * clean.shape[0]),
       int(0.62 * clean.shape[1]), int(0.60 * clean.shape[0]))
save("enhance_ba.jpg", np.hstack([shadowed[box[1]:box[3], box[0]:box[2]],
                                  clean[box[1]:box[3], box[0]:box[2]]]), 1500)
save("scan_binary.jpg", scanbin, 1200)

# ---------------------------------------------------------------- L5: 두 프레임 (시차)
from docscan.multiview import track as mv_track                                  # noqa: E402

PAPER_SHIFT, BG_SHIFT = 30.0, 13.0      # 종이가 배경보다 카메라에 가까우니 더 많이 움직인다


def compose_pair(curved, seed):
    """같은 장면을 카메라를 조금 옮겨 두 번 찍는다. 종이(가까움)와 배경(먼 곳)이 다르게 움직인다."""
    rng = np.random.default_rng(seed + 2000)
    pw, ph = MARGIN * 2 + W, MARGIN * 2 + H
    bg = background(seed, (ph, pw))
    jit = lambda: rng.normal(0, 26, 2)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[MARGIN, MARGIN], [MARGIN + W, MARGIN],
                      [MARGIN + W, MARGIN + H], [MARGIN, MARGIN + H]]) \
        + np.float32([jit() for _ in range(4)])
    M = cv2.getPerspectiveTransform(src, dst)
    paper = cv2.warpPerspective(curved, M, (pw, ph), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((H, W), 255, np.uint8), M, (pw, ph))
    sh = cv2.GaussianBlur(cv2.warpPerspective(np.full((H, W), 255, np.uint8), M, (pw, ph)), (0, 0), 26)
    sh = np.roll(sh, (18, 22), axis=(0, 1))

    def shot(dx):
        Mp = np.float32([[1, 0, dx], [0, 1, 0], [0, 0, 1]])
        b = cv2.warpPerspective(bg, np.float32([[1, 0, dx * BG_SHIFT / PAPER_SHIFT], [0, 1, 0], [0, 0, 1]]),
                                (pw, ph), borderMode=cv2.BORDER_REPLICATE)
        s2 = cv2.warpPerspective(sh, Mp, (pw, ph), borderMode=cv2.BORDER_REPLICATE)
        out = (b.astype(np.float32) * (1.0 - 0.45 * s2[..., None] / 255.0)).astype(np.uint8)
        pp = cv2.warpPerspective(paper, Mp, (pw, ph), borderMode=cv2.BORDER_REPLICATE)
        mm = cv2.warpPerspective(mask, Mp, (pw, ph), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        m3 = np.repeat((mm > 127)[..., None], 3, axis=2)
        out[m3] = pp[m3]
        return out, mm

    f1, m1 = shot(0.0)
    f2, m2 = shot(PAPER_SHIFT)
    q1 = dst + np.float32([0, 0])
    q2 = dst + np.float32([PAPER_SHIFT, 0])
    return f1, f2, m1, q1, q2


f1, f2, m1, q1, q2 = compose_pair(curved, 7)
save("mv_frame1.jpg", resize_max(f1, 1200)[0], 1200)
save("mv_frame2.jpg", resize_max(f2, 1200)[0], 1200)

g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
x, obs = mv_track(g1, [g2], (m1 > 127).astype(np.uint8) * 255)
d = np.linalg.norm(obs[0] - x, axis=1)
good = np.isfinite(d) & (d > 12)
v1, v2 = f1.copy(), f2.copy()
idx = np.argsort(-np.where(good, d, -1))[:220]
for i in idx:
    a = tuple(np.round(x[i]).astype(int))
    b = tuple(np.round(obs[0][i]).astype(int))
    cv2.line(v1, a, b, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.circle(v1, a, 2, (0, 0, 255), -1)
    cv2.circle(v2, b, 2, (0, 200, 0), -1)
save("mv_frames.jpg", np.hstack([resize_max(v1, 900)[0], resize_max(v2, 900)[0]]), 1900)

# 시차 확대: 종이 가장자리가 놓인 같은 화면 위치를 두 프레임에서 잘라 비교한다.
# 두 패널은 같은 좌표로 잘랐으므로 가운데 세로선 기준으로 종이가 얼마나 밀렸는지 보인다.
row = int(m1.shape[0] * 0.55)
ex = int(np.argmax(m1[row] > 127))
rx, ry = 120, 300
panels = []
for fr in (f1, f2):
    y0, y1 = max(0, row - ry), min(fr.shape[0], row + ry)
    x0, x1 = max(0, ex - rx), min(fr.shape[1], ex + rx)
    p = cv2.resize(fr[y0:y1, x0:x1].copy(), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    h, w = p.shape[:2]
    cv2.line(p, (w // 2, 0), (w // 2, h), (0, 0, 255), 2)
    panels.append(p)
save("mv_parallax.jpg", np.hstack(panels), 1500)

print("saved", len(os.listdir(OUT)), "files ->", OUT)
print("lines", len(lines), "dewarp", {k: dinfo.get(k) for k in ("applied", "method", "cv_err")})
print("tracks", len(x), "enhance", einfo.types)
