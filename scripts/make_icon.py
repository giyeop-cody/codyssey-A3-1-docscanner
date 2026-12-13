#!/usr/bin/env python3
"""첨부된 아이콘 그림에서 바탕을 지우고 런처 아이콘(mipmap 5밀도)을 만든다.

바탕 없는 아이콘: 회색 바탕과 그림자를 지우고 본체(폴더·종이·빛줄)만 남긴 뒤, 512 캔버스에
여백 4%로 맞춘다. 같은 그림을 mdpi 48 ~ xxxhdpi 192 로 내보낸다.

    python3 scripts/make_icon.py [원본.png]

원본을 주지 않으면 /tmp/arena-coding-uploads/image-1.png 를 쓴다. Python 패키지: opencv-python-headless, numpy.
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DENSITIES = {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}
MODULES = [os.path.join(ROOT, "android", "plain"), os.path.join(ROOT, "android", "app", "src", "main")]
CANVAS = 512
MARGIN = 0.04          # 본체를 둘러싼 여백 (캔버스 비율)


def cutout(rgb: np.ndarray) -> np.ndarray:
    """바탕을 지운 알파(0~255) 를 돌려준다.

    파란 폴더는 채도가 높고 종이는 밝다 → 확실한 전경. 회색 바탕은 채도가 낮고 중간 밝기 → 확실한 배경.
    그 둘을 씨앗으로 GrabCut 을 돌려 나머지(반투명 빛줄·그림자 가장자리)를 가른다.
    """
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    s = hsv[..., 1].astype(np.int32)
    v = hsv[..., 2].astype(np.int32)
    fg = ((s > 80) | (v > 228)).astype(np.uint8)
    bg = ((s < 40) & (v < 210)).astype(np.uint8)
    ring = np.zeros((h, w), np.uint8)
    ring[:4, :] = 1; ring[-4:, :] = 1; ring[:, :4] = 1; ring[:, -4:] = 1
    bg[ring > 0] = 1; fg[ring > 0] = 0

    mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    mask[bg > 0] = cv2.GC_BGD
    mask[fg > 0] = cv2.GC_FGD
    mask[(bg == 0) & (fg == 0)] = cv2.GC_PR_FGD
    cv2.setRNGSeed(0)                     # GrabCut 의 GMM 초기화가 전역 난수를 쓴다
    cv2.grabCut(rgb, mask, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64),
                8, cv2.GC_INIT_WITH_MASK)
    a = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # 가장 큰 덩어리만 남긴다 (떨어진 먼지·그림자 조각)
    n, lab, st, _ = cv2.connectedComponentsWithStats(a, 8)
    if n > 1:
        a = ((lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)) * 255
    # 바깥과 이어지지 않은 빈틈(폴더 안쪽)은 채운다
    ff = a.copy()
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    a = cv2.bitwise_or(a, cv2.bitwise_not(ff))
    # 테두리의 회색 프린지를 1px 깎고 부드럽게
    a = cv2.erode(a, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.GaussianBlur(a, (0, 0), 0.8)


def compose(rgb: np.ndarray, alpha: np.ndarray, margin: float = MARGIN) -> np.ndarray:
    """본체를 512 캔버스에 맞춘다. margin 은 본체 둘레의 여백 비율."""
    ys, xs = np.nonzero(alpha > 8)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    crop, ca = rgb[y0:y1 + 1, x0:x1 + 1], alpha[y0:y1 + 1, x0:x1 + 1]
    inner = int(CANVAS * (1 - 2 * margin))
    sc = min(inner / crop.shape[1], inner / crop.shape[0])
    nw, nh = max(1, int(crop.shape[1] * sc)), max(1, int(crop.shape[0] * sc))
    canvas = np.zeros((CANVAS, CANVAS, 4), np.uint8)
    ox, oy = (CANVAS - nw) // 2, (CANVAS - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw, :3] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas[oy:oy + nh, ox:ox + nw, 3] = cv2.resize(ca, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "/tmp/arena-coding-uploads/image-1.png"
    im = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise SystemExit("cannot read " + src)
    rgb = im[..., :3].copy()
    alpha = cutout(rgb)
    rgba = compose(rgb, alpha)
    # 적응형 아이콘의 앞면: 런처가 가장자리를 잘라 내므로(안전 구역 = 안쪽 66%) 본체를 더 작게 둔다.
    fg = compose(rgb, alpha, margin=0.20)
    written = 0
    for mod in MODULES:
        for name, px in DENSITIES.items():
            d = os.path.join(mod, "res", "mipmap-" + name)
            os.makedirs(d, exist_ok=True)
            small = cv2.resize(rgba, (px, px), interpolation=cv2.INTER_AREA)
            for f in ("ic_launcher.png", "ic_launcher_round.png"):
                cv2.imwrite(os.path.join(d, f), small)
                written += 1
            cv2.imwrite(os.path.join(d, "ic_launcher_foreground.png"),
                        cv2.resize(fg, (px, px), interpolation=cv2.INTER_AREA))
            written += 1
    print(f"{written} icons from {src}")
    prev = os.path.join(ROOT, ".tmp", "icon_preview.png")
    os.makedirs(os.path.dirname(prev), exist_ok=True)
    bg = np.full((CANVAS, CANVAS, 3), 255, np.uint8)
    al = rgba[..., 3:4].astype(np.float32) / 255
    cv2.imwrite(prev, (rgba[..., :3].astype(np.float32) * al + bg * (1 - al)).astype(np.uint8))
    print("preview:", prev)


if __name__ == "__main__":
    main()
