#!/usr/bin/env python3
"""평탄화(dewarp) 정답 이미지와 비교한다.

정답 데이터
  1) 실제 사진 4쌍  : data/extra/dewarpnet/{inp,uw}/  (DewarpNet eval, MIT)
                     inp = 휘어진 문서 사진, uw = 그 문서의 평탄화 정답
  2) 합성 책 페이지 : data/synth_bookwarp/           (scripts/make_synth_bookwarp.py)
                     gt_flat = 정확한 평평한 페이지, gt_quad = 사진 속 종이 꼭짓점

지표
  ink_iou  : 잉크(글자) 마스크를 종이 영역에 맞춰 정규화한 뒤 겹친 비율.
             글자 위치가 어긋나면 바로 떨어진다 (크기·여백 차이에는 둔감).
  bow      : 결과의 글줄 휨(px). 0 에 가까울수록 펴진 것이다.

    python3 scripts/eval_dewarp.py                 # 둘 다
    python3 scripts/eval_dewarp.py --real          # 실제 사진 4쌍만
    python3 scripts/eval_dewarp.py --synth         # 합성만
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
from docscan.pipeline import scan  # noqa: E402
from docscan.dewarp import straightness  # noqa: E402
from docscan.preprocess import scan_binarize  # noqa: E402

OUT = os.path.join(ROOT, "results", "figures", "dewarp_eval")


def ink(img: np.ndarray, border: float = 0.03) -> np.ndarray:
    """글자·선의 잉크 마스크 (0/1). 가장자리 border 비율은 지운다.

    결과 이미지는 종이를 자르는 네 꼭짓점이 정답과 몇 픽셀씩 다르므로, 테두리에 배경(나무·그림자)
    한 줄이 남는 경우가 있다. 그 어두운 줄이 잉크로 잡히면 잉크 경계 상자가 위아래로 늘어나
    정규화가 틀어져, 실제로는 잘 펴진 결과까지 0.4 점을 받는다. 그래서 양쪽 모두 테두리를 지운다.
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.GaussianBlur(g, (3, 3), 0)
    m = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    m = (m > 0).astype(np.uint8)
    if border > 0:
        h, w = m.shape
        dy, dx = int(h * border), int(w * border)
        m[:dy] = 0
        m[h - dy:] = 0
        m[:, :dx] = 0
        m[:, w - dx:] = 0
    return m


def normalize(mask: np.ndarray, h: int = 900) -> np.ndarray:
    """잉크 경계 상자로 잘라 같은 높이로 맞춘다 (여백·배율 차이 제거)."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 50:
        return np.zeros((h, h // 2), np.uint8)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = mask[y0:y1, x0:x1]
    k = h / m.shape[0]
    return cv2.resize(m.astype(np.float32), (max(1, int(m.shape[1] * k)), h),
                      interpolation=cv2.INTER_NEAREST).astype(np.uint8)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    a, b = a[:h, :w], b[:h, :w]
    k = np.ones((5, 5), np.uint8)
    ad, bd = cv2.dilate(a, k), cv2.dilate(b, k)
    inter = float((a & bd).sum() + (ad & b).sum())
    return inter / max(float(a.sum() + b.sum()), 1.0)


def ink_iou(a: np.ndarray, b: np.ndarray) -> float:
    """잉크 IoU. 배율·위치가 조금 달라도 최대가 되도록 맞춘 뒤 잰다.

    결과와 정답은 종이를 자르는 방식이 달라 여백이 몇 % 씩 차이난다. 그 차이를
    지표에 섞지 않기 위해 배율 0.90~1.10, 이동 ±24px 를 훑어 최댓값을 쓴다.
    남는 차이는 글자 위치의 실제 어긋남(휨·왜곡)이다.
    """
    if a.sum() < 50 or b.sum() < 50:
        return 0.0
    best = 0.0
    H = b.shape[0]
    for scale in (0.90, 0.95, 1.0, 1.05, 1.10):
        aa = cv2.resize(a.astype(np.float32), (max(1, int(a.shape[1] * scale)), H),
                        interpolation=cv2.INTER_NEAREST).astype(np.uint8)
        for dy in (-24, -12, 0, 12, 24):
            for dx in (-24, -12, 0, 12, 24):
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                ash = cv2.warpAffine(aa, M, (b.shape[1], H), flags=cv2.INTER_NEAREST)
                v = _iou(ash, b)
                if v > best:
                    best = v
    return best


def bow_of(img: np.ndarray) -> float:
    try:
        s = straightness(scan_binarize(img))
        return float(s.get("bow", 0.0))
    except Exception:  # noqa: BLE001
        return float("nan")


def sheet(photo, out, gt, path, title):
    def rs(im, h=520):
        k = h / im.shape[0]
        return cv2.resize(im, (max(1, int(im.shape[1] * k)), h))
    a, b, c = rs(photo), rs(out), rs(gt)
    for im, t in ((a, "photo"), (b, "result"), (c, "GT flat")):
        cv2.rectangle(im, (0, 0), (im.shape[1] - 1, 26), (255, 255, 255), -1)
        cv2.putText(im, t, (5, 19), 0, 0.6, (0, 0, 0), 2)
    W = a.shape[1] + b.shape[1] + c.shape[1] + 16
    canvas = np.full((520, W, 3), 255, np.uint8)
    x = 0
    for im in (a, b, c):
        canvas[:, x:x + im.shape[1]] = im
        x += im.shape[1] + 8
    cv2.putText(canvas, title, (6, 512), 0, 0.7, (0, 0, 0), 4)
    cv2.putText(canvas, title, (6, 512), 0, 0.7, (0, 255, 255), 2)
    cv2.imwrite(path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def run(photo: np.ndarray, gt: np.ndarray, name: str, save: bool, level: int = 4):
    res = scan(photo, level=level, enhance_output=False)
    out = res.warped if res.warped is not None else photo
    iou = ink_iou(normalize(ink(out)), normalize(ink(gt)))
    row = dict(name=name, ink_iou=round(iou, 3), bow=round(bow_of(out), 1),
               gt_bow=round(bow_of(gt), 1), stage=res.stage, valid=bool(res.valid))
    if save:
        sheet(photo, out, gt, os.path.join(OUT, f"{name}.jpg"),
              f"{name}  ink_iou={iou:.3f}  bow={row['bow']:.1f}  {res.stage}")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--level", type=int, default=4)
    args = ap.parse_args()
    if not args.real and not args.synth:
        args.real = args.synth = True
    os.makedirs(OUT, exist_ok=True)
    rows = []
    if args.real:
        for p in sorted(glob.glob(os.path.join(ROOT, "data/extra/dewarpnet/inp/*.png"))):
            name = os.path.splitext(os.path.basename(p))[0]
            gt_p = os.path.join(ROOT, "data/extra/dewarpnet/uw", f"{name}.png")
            if not os.path.exists(gt_p):
                continue
            photo, gt = cv2.imread(p), cv2.imread(gt_p)
            rows.append(run(photo, gt, f"real_{name}", True, args.level))
            print(rows[-1])
    if args.synth:
        for p in sorted(glob.glob(os.path.join(ROOT, "data/synth_bookwarp/*.png"))):
            name = os.path.splitext(os.path.basename(p))[0]
            gt_p = os.path.join(ROOT, "data/synth_bookwarp", f"{name}_gt.png")
            if not os.path.exists(gt_p):
                continue
            photo, gt = cv2.imread(p), cv2.imread(gt_p)
            rows.append(run(photo, gt, f"synth_{name}", True, args.level))
            print(rows[-1])
    if not rows:
        print("평가할 짝이 없다. scripts/fetch_dewarp_datasets.py / make_synth_bookwarp.py 를 먼저 실행")
        return
    ious = [r["ink_iou"] for r in rows]
    print(f"\nn={len(rows)}  mean ink_iou={np.mean(ious):.3f}  "
          f"min={np.min(ious):.3f}  max={np.max(ious):.3f}")
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump(rows, fp, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
