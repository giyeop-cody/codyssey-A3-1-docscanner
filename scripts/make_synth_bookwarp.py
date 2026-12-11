#!/usr/bin/env python3
"""합성 '책 페이지 휨' 데이터셋을 만든다 (정답이 정확히 알려진 평탄화 벤치마크).

실제 사진의 평탄화 정답은 구하기 어렵다(같은 페이지의 평평한 스캔본이 있어야 한다).
그래서 평평한 페이지를 먼저 그리고, 그것을 알고 있는 변환으로 휘게 만든다.

    gt_flat  ->  (휨 변위)  ->  (원근 변환)  ->  사진 (배경+그림자 위)

변위는 가장자리에서 0 이 되도록(sin 곱) 만들어 종이 경계가 자기 자리에 남게 한다.
그래서 사진 속 종이 꼭짓점(gt_quad)은 원근 행렬로 정확히 계산된다.

    python3 scripts/make_synth_bookwarp.py            # data/synth_bookwarp/ 에 8장
    python3 scripts/make_synth_bookwarp.py --n 16
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "synth_bookwarp")

W, H = 1000, 1400            # 평평한 페이지 크기
MARGIN = 210                 # 사진에서 종이 둘레의 배경 여백

TEXT = [
    ("Document Rectification Benchmark", 1.15, 3),
    ("Synthetic page with known flat ground truth", 0.62, 2),
    ("", 0.5, 1),
    ("1. Purpose", 0.75, 2),
    ("This page is rendered first and warped afterwards, so the flat", 0.5, 1),
    ("image is an exact ground truth for any dewarping method. The", 0.5, 1),
    ("displacement field vanishes on the paper border, therefore the", 0.5, 1),
    ("paper corners in the photograph are known exactly.", 0.5, 1),
    ("", 0.5, 1),
    ("2. Method", 0.75, 2),
    ("A smooth curl is applied in the flat domain, then a projective", 0.5, 1),
    ("transform maps the page onto a background with a soft shadow.", 0.5, 1),
    ("Text lines are straight in the ground truth and curved in the", 0.5, 1),
    ("photograph, which is the situation a scanner has to undo.", 0.5, 1),
    ("", 0.5, 1),
    ("3. Measurements", 0.75, 2),
    ("+----------------------+----------+----------+", 0.42, 1),
    ("| quantity             | before   | after    |", 0.42, 1),
    ("+----------------------+----------+----------+", 0.42, 1),
    ("| line bow (px)        |   18.4   |    0.6   |", 0.42, 1),
    ("| corner error (px)    |   42.1   |    3.2   |", 0.42, 1),
    ("| ink IoU              |   0.71   |   0.94   |", 0.42, 1),
    ("+----------------------+----------+----------+", 0.42, 1),
    ("", 0.5, 1),
    ("4. Conclusion", 0.75, 2),
    ("Every step of the pipeline can be scored against this page.", 0.5, 1),
    ("No manual labelling is required, and new pages cost nothing.", 0.5, 1),
]


def render_page(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    page = np.full((H, W, 3), 246, np.uint8)
    cv2.rectangle(page, (0, 0), (W - 1, H - 1), (238, 238, 238), 1)
    y = 110
    for text, scale, weight in TEXT:
        if not text:
            y += 26
            continue
        color = (28, 28, 28) if weight >= 2 else (52, 52, 52)
        th = 2 if weight >= 3 else 1
        cv2.putText(page, text, (92, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)
        y += int(34 * scale) + 16
    # 문서 번호·날짜 (모서리 글자: 페이지 경계를 잡는 데 도움)
    cv2.putText(page, f"page {seed % 97 + 1}", (92, H - 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (70, 70, 70), 1, cv2.LINE_AA)
    cv2.putText(page, "codyssey docscan", (W - 330, H - 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (70, 70, 70), 1, cv2.LINE_AA)
    # 밝기 불균일 (종이의 미세한 음영)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    shade = 1.0 + 0.03 * np.sin(xx / W * 3.1 + seed) * np.cos(yy / H * 2.3)
    page = np.clip(page.astype(np.float32) * shade[..., None], 0, 255).astype(np.uint8)
    return page


def curl(page: np.ndarray, amp_x: float, amp_y: float) -> np.ndarray:
    """평평한 페이지를 부드럽게 휘게 한다 (가장자리 변위 0)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    du = amp_x * np.sin(np.pi * xx / W) * np.sin(np.pi * yy / H)
    dv = amp_y * np.sin(np.pi * xx / W) * np.sin(np.pi * yy / H)
    return cv2.remap(page, xx + du, yy + dv, interpolation=cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE)


def background(seed: int, shape) -> np.ndarray:
    """나무 결이 있는 배경 + 종이 그림자."""
    rng = np.random.default_rng(seed + 1000)
    h, w = shape
    base = np.zeros((h, w, 3), np.float32)
    base[:] = (92, 128, 168)                      # 따뜻한 갈색 (BGR)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grain = (np.sin(xx / 7.0 + 3 * np.sin(yy / 90.0)) * 6
             + np.sin(xx / 23.0) * 4 + rng.normal(0, 3, (h, w)))
    base += grain[..., None]
    return np.clip(base, 0, 255).astype(np.uint8)


def compose(curved: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """휜 페이지를 배경 위에 놓고 그림자를 넣는다. (사진, 종이 꼭짓점) 반환."""
    rng = np.random.default_rng(seed + 2000)
    pw, ph = MARGIN * 2 + W, MARGIN * 2 + H
    bg = background(seed, (ph, pw))
    # 종이 꼭짓점을 조금씩 흔든 원근 변환
    jit = lambda: rng.normal(0, 26, 2)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[MARGIN, MARGIN], [MARGIN + W, MARGIN],
                      [MARGIN + W, MARGIN + H], [MARGIN, MARGIN + H]]) \
        + np.float32([jit() for _ in range(4)])
    M = cv2.getPerspectiveTransform(src, dst)
    paper = cv2.warpPerspective(curved, M, (pw, ph), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((H, W), 255, np.uint8), M, (pw, ph))
    # 그림자: 종이 마스크을 옮겨 번지게 한 뒤 배경을 어둡게
    sh = cv2.GaussianBlur(cv2.warpPerspective(np.full((H, W), 255, np.uint8), M, (pw, ph)), (0, 0), 26)
    sh = np.roll(sh, (18, 22), axis=(0, 1))
    bgf = bg.astype(np.float32) * (1.0 - 0.45 * sh[..., None] / 255.0)
    out = bgf.astype(np.uint8)
    m3 = np.repeat((mask > 127)[..., None], 3, axis=2)
    out[m3] = paper[m3]
    return out, dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    index = {}
    for i in range(args.n):
        rng = np.random.default_rng(i)
        page = render_page(i)
        amp_x = float(rng.uniform(18, 46))
        amp_y = float(rng.uniform(14, 38))
        curved = curl(page, amp_x, amp_y)
        photo, quad = compose(curved, i)
        name = f"book_{i:02d}"
        cv2.imwrite(os.path.join(OUT, f"{name}_gt.png"), page)
        cv2.imwrite(os.path.join(OUT, f"{name}.png"), photo)
        index[name] = dict(quad=np.round(quad, 1).tolist(), amp=[round(amp_x, 1), round(amp_y, 1)],
                           gt=f"{name}_gt.png", photo=f"{name}.png")
        print(name, "amp", index[name]["amp"], "quad", index[name]["quad"][0])
    with open(os.path.join(OUT, "index.json"), "w", encoding="utf-8") as fp:
        json.dump({"_comment": "합성 책 페이지. photo = 휘고 기울어진 사진, gt = 정확한 평평한 페이지, "
                              "quad = 사진 속 종이 꼭짓점(좌상-우상-우하-좌하).",
                   "pages": index}, fp, ensure_ascii=False, indent=1)
    print(f"{args.n} pages -> {OUT}")


if __name__ == "__main__":
    main()
