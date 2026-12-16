"""(질문 28) 학습 기반 3D 문서 모델(UVDoc) 과 우리 파이프라인을 같은 사진으로 비교한다.

`results/scans/cv19_*_warped.jpg` 는 실제 문서를 인위적으로 휘게 만든 사진이고 `*_scanned.png` 이 정답이다.
두 방법 똑같이 정답과 비교한다 — MS-SSIM(밝기/구조) 과 글줄 곧기(bow).

  PYTHONPATH=. .venv/bin/python scripts/uvdoc_vs_ours.py [--uvdoc /tmp/UVDoc-main]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from docscan.pipeline import scan, detect_quad            # noqa: E402
from docscan.dewarp import straightness                   # noqa: E402
from docscan.preprocess import scan_binarize, resize_max  # noqa: E402
from docscan.geometry import order_points, warp           # noqa: E402
from docscan.scoring import ms_ssim                       # noqa: E402


def bow(img):
    s = straightness(scan_binarize(img))
    return s["bow"]


def run_uvdoc(model, img_bgr, IMG_SIZE):
    import torch
    from utils import bilinear_unwarping
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    inp = torch.from_numpy(cv2.resize(img, tuple(IMG_SIZE)).transpose(2, 0, 1)).unsqueeze(0)
    with torch.no_grad():
        pts, _ = model(inp)
    size = img.shape[:2][::-1]
    un = bilinear_unwarping(warped_img=torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0),
                            point_positions=pts.unsqueeze(0) if pts.dim() == 3 else pts,
                            img_size=tuple(size))
    out = (un[0].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def score_geom(gt_bgr, sub_bgr):
    """score_pair 의 기하(G)·모양(S) 부분만: 닮은변환으로 맞춘 뒤 잰다."""
    from docscan.scoring import normalize, align_similarity, ms_ssim, G_TAU, MIN_INLIERS
    gt_bgr = normalize(gt_bgr, 1400)
    sub_bgr = normalize(sub_bgr, 1400)
    gt = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2GRAY)
    sub = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2GRAY)
    M, n_in, med, _ = align_similarity(sub, gt)
    out = {"S": None, "G": None, "inliers": n_in}
    if n_in >= MIN_INLIERS:
        diag = float(np.hypot(*gt.shape[:2]))
        out["G"] = float(max(0.0, 1.0 - med / (G_TAU * diag)))
    if M is not None:
        h, w = gt.shape[:2]
        warped = cv2.warpAffine(sub_bgr, M, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        out["S"] = float(ms_ssim(cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32),
                                 cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)))
    return out


def crop_page(img):
    """출력에서 종이를 다시 찾아 잘라 낸다 — 두 방법에 똑같이 적용하는 뒷처리."""
    for lvl in (0, 1):
        q = detect_quad(img, lvl)[0]
        if q is not None:
            w, _ = warp(img, order_points(q.astype(np.float32)))
            return w
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uvdoc", default="/tmp/UVDoc-main")
    ap.add_argument("--limit", type=int, default=8)
    a = ap.parse_args()
    sys.path.insert(0, a.uvdoc)
    from utils import IMG_SIZE
    from model import UVDocnet
    import torch

    model = UVDocnet(num_filter=32, kernel_size=5)
    ckpt = torch.load(os.path.join(a.uvdoc, "model", "best_model.pkl"), map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    rows = []
    for wp in sorted(glob.glob(os.path.join(ROOT, "results", "scans", "cv19_*_warped.jpg")))[: a.limit]:
        stem = os.path.basename(wp).replace("_warped.jpg", "")
        gt_p = os.path.join(ROOT, "results", "scans", stem + "_scanned.png")
        if not os.path.exists(gt_p):
            continue
        warped = cv2.imread(wp)
        gt = cv2.imread(gt_p)
        if warped is None or gt is None:
            continue
        gt = resize_max(gt, 1400)[0]

        ours = scan(warped, level=4, enhance_output=False).warped
        ours_c = crop_page(ours)
        uv = run_uvdoc(model, warped, IMG_SIZE)
        uv_c = crop_page(uv)

        # 정답과 특징점 정렬을 먼저 한 뒤 비교한다 — 크기·위치가 조금만 어긋나도 SSIM 이 무너진다.
        # (docscan.scoring.score_pair 에서 OCR 부분만 뺀 것과 같다 — 글자 점수는 여기서 안 본다.)
        r_ours = score_geom(gt, ours_c)
        r_uv = score_geom(gt, uv_c)
        rows.append({"page": stem,
                     "S_ours": r_ours["S"], "S_uvdoc": r_uv["S"],
                     "G_ours": r_ours["G"], "G_uvdoc": r_uv["G"]})
        f = lambda v: "  -  " if v is None else f"{v:.4f}"
        print(f"{stem}: S 우리 {f(r_ours['S'])} / UVDoc {f(r_uv['S'])}   "
              f"G 우리 {f(r_ours['G'])} / UVDoc {f(r_uv['G'])}", flush=True)
        cv2.imwrite(os.path.join(ROOT, ".tmp", f"cmp_{stem}_ours.jpg"), ours_c)
        cv2.imwrite(os.path.join(ROOT, ".tmp", f"cmp_{stem}_uvdoc.jpg"), uv_c)

    if rows:
        def m(k):
            v = [r[k] for r in rows if r[k] is not None]
            return float(np.mean(v)) if v else float("nan")
        print(f"\n평균 ({len(rows)}쪽)  S 우리 {m('S_ours'):.4f} / UVDoc {m('S_uvdoc'):.4f}   "
              f"G 우리 {m('G_ours'):.4f} / UVDoc {m('G_uvdoc'):.4f}")
    json.dump(rows, open(os.path.join(ROOT, ".tmp", "uvdoc_vs_ours.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
