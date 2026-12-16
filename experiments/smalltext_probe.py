"""작은 글씨 후처리 진단: 글자 크기별로 enhance() 가 획을 어떻게 바꾸는지 잰다.

합성 페이지(흰 종이 + 크기별 텍스트)를 살짝 흐리게 하고 노이즈를 더한 뒤 enhance() 를 돌려,
원본의 굵은 잉크(>127)와 결과 이진 스캔본을 겹쳐 재현율·정밀도·획 두께·글자 구멍 수를 재고,
크기별 확대 몽타주를 저장한다.

    python experiments/smalltext_probe.py [--save results/smalltext]
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from docscan import enhance as E  # noqa: E402

H, W = 2000, 1500
SCALES = [0.35, 0.5, 0.7, 1.0, 1.5]      # cv2.putText fontScale (대략 8/12/16/24/36 px 줄)
LINES = ["The quick brown fox jumps 0123456789", "Pack my box with five dozen liquor jugs",
         "How vexingly quick daft zebras jump 12345"]


def page() -> tuple[np.ndarray, np.ndarray, list]:
    """(선명한 합성 원본, 잉크 마스크, 줄 상자들). 크기마다 8 줄."""
    img = np.full((H, W, 3), 250, np.uint8)
    ink = np.zeros((H, W), np.uint8)
    boxes = []            # (y0, y1, fontScale)
    y = 80
    for sc in SCALES:
        for rep in range(8):
            txt = LINES[rep % len(LINES)]
            cv2.putText(img, txt, (90, y), cv2.FONT_HERSHEY_SIMPLEX, sc, (25, 25, 25), max(1, round(2.2 * sc)), cv2.LINE_AA)
            m = np.zeros((H, W), np.uint8)
            cv2.putText(m, txt, (90, y), cv2.FONT_HERSHEY_SIMPLEX, sc, 255, max(1, round(2.2 * sc)), cv2.LINE_AA)
            ys = np.nonzero(m.any(axis=1))[0]
            boxes.append((int(ys.min()), int(ys.max()) + 1, sc))
            ink |= m
            y += int(24 * sc) + 14
        y += 30
    return img, ink, boxes


def camera(img: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(img, (0, 0), 0.55)
    rng = np.random.default_rng(0)
    n = rng.normal(0, 2.0, g.shape).astype(np.float32)
    return np.clip(g.astype(np.float32) + n, 0, 255).astype(np.uint8)


def measure(ref: np.ndarray, got: np.ndarray, box: tuple[int, int]) -> dict:
    y0, y1 = box
    r = ref[y0:y1] > 127
    g = got[y0:y1] > 0
    inter = np.logical_and(r, g).sum()
    rec, prec = inter / max(1, r.sum()), inter / max(1, g.sum())
    dt = cv2.distanceTransform(g.astype(np.uint8), cv2.DIST_L2, 5) if g.any() else np.zeros_like(g, float)
    # 구멍(글자 안 흰 곳) 수: 배경 연결 성분 중 줄 상자 안에 있는 것
    nbg = cv2.connectedComponents((~g).astype(np.uint8), 8)[0] - 1
    nref = cv2.connectedComponents((~r).astype(np.uint8), 8)[0] - 1
    return dict(rec=rec, prec=prec, f1=2 * rec * prec / max(1e-6, rec + prec),
                area=g.sum() / max(1, r.sum()), stroke=2 * (np.percentile(dt[g], 90) if g.any() else 0.0),
                holes=nbg, holes_ref=nref)


def crop(img: np.ndarray, box: tuple, x0=60, x1=760, zoom=4, hh=48) -> np.ndarray:
    y0, y1 = box[0], box[1]
    c = img[max(0, y0 - 4):y1 + 4, x0:x1]
    if c.ndim == 2:
        c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
    c = cv2.resize(c, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    pad = np.full((hh * zoom, c.shape[1], 3), 255, np.uint8)
    pad[:min(pad.shape[0], c.shape[0])] = c[:pad.shape[0]]
    return pad


def run(img: np.ndarray, ink: np.ndarray, boxes: list, tag: str, save: str | None = None, **kw) -> np.ndarray:
    out, binary, info = E.enhance(img, paper_mask=None, crop=False, remove_border=False, **kw)
    outb = (cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) < 128).astype(np.uint8)
    print(f"\n== {tag}")
    for sc in SCALES:
        rows = np.zeros(ink.shape, bool)
        for (y0, y1, s) in boxes:
            if s == sc:
                rows[max(0, y0 - 3):y1 + 3] = True
        r, g = (ink > 127) & rows, (binary == 0) & rows
        inter = np.logical_and(r, g).sum()
        rec, prec = inter / max(1, r.sum()), inter / max(1, g.sum())
        dt = cv2.distanceTransform(g.astype(np.uint8), cv2.DIST_L2, 5) if g.any() else np.zeros_like(g, float)
        stroke = 2 * (np.percentile(dt[g], 90) if g.any() else 0.0)
        # 글자 구멍: 줄 상자 안 배경 성분 수 (원본과 비교)
        holes = 0
        for (y0, y1, s) in boxes:
            if s != sc:
                continue
            sub = g[y0:y1]
            holes += cv2.connectedComponents((~sub).astype(np.uint8), 8)[0] - 1
        gc = (outb > 0) & rows
        ic = np.logical_and(r, gc).sum()
        crec, cprec = ic / max(1, r.sum()), ic / max(1, gc.sum())
        print(f"  fontScale {sc:4.2f} (~{int(24*sc):2d}px line): bin rec {rec:.2f} prec {prec:.2f} "
              f"area {g.sum()/max(1, r.sum()):.2f} stroke {stroke:.1f}px holes {holes} | "
              f"color rec {crec:.2f} prec {cprec:.2f} area {gc.sum()/max(1, r.sum()):.2f}")
    if save:
        panels = [crop(img, next(b for b in boxes if b[2] == sc)) for sc in SCALES]
        cv2.imwrite(save, np.hstack(panels))
    return binary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="results/smalltext")
    args = ap.parse_args()
    clean, ink, boxes = page()
    img = camera(clean)
    os.makedirs(args.save, exist_ok=True)
    cv2.imwrite(os.path.join(args.save, "input.png"), img)
    # 몽타주: 행 = 변형, 열 = 크기 (4배 확대). 각 블록의 첫 줄만.
    picks = [boxes[8 * k] for k in range(len(SCALES))]
    variants: list[tuple[str, dict]] = [
        ("baseline", {}),
        ("no sharpen", dict(sharpen=False)),
        ("sigma 0.5", dict(sharpen=True)),
    ]
    # 작은 글씨에 맞춘 커널: 획 ~2px, L=2000 -> STROKE 0.002 (sk=5), LOCAL_INK 0.003 (lk=7)
    results = {}
    for tag, kw in variants:
        results[tag] = run(img, ink, boxes, tag, **kw)
    E.STROKE, E.LOCAL_INK = 0.002, 0.003
    for tag, kw in (("small kernels", {}), ("small kernels + no sharpen", dict(sharpen=False))):
        results[tag] = run(img, ink, boxes, tag, **kw)
    E.STROKE, E.LOCAL_INK = 0.008, 0.012
    E.LOCAL_INK = 0.0005
    results["LOCAL_INK 1px"] = run(img, ink, boxes, "LOCAL_INK 1px (lk=3)")
    E.LOCAL_INK = 0.012
    # 샤프닝 세기/시그마 변형: enhance 안의 값을 직접 바꿀 수 없어 모듈 상수로 시그마만 흉내
    E.SHARPEN = 0.3
    results["sharpen 0.3"] = run(img, ink, boxes, "sharpen 0.3")
    E.SHARPEN = 0.6
    montage = []
    for tag in ["input"] + list(results):
        if tag == "input":
            montage.append(np.hstack([crop(img, b) for b in picks]))
        else:
            montage.append(np.hstack([crop(results[tag], b) for b in picks]))
    cv2.imwrite(os.path.join(args.save, "compare.png"), np.vstack(montage))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
