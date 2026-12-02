"""단계별 시각화 (원본 -> 전처리 -> 엣지 -> 윤곽선 -> 변환 결과)."""
from __future__ import annotations

import cv2
import numpy as np

from .pipeline import ScanResult, draw_quad
from .preprocess import resize_max

STEP_NAMES = ["1 Original", "2 Preprocessed", "3 Edges", "4 Contours", "5 Result"]


def _bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def step_images(image_bgr: np.ndarray, res: ScanResult) -> dict[str, np.ndarray]:
    """GUI 창과 보고서 그림에 쓰는 다섯 단계 이미지 (작업 해상도)."""
    small, s = resize_max(image_bgr, 1000)
    pre = res.steps.get("blurred", cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    edges = res.steps.get("edges", np.zeros(small.shape[:2], np.uint8))
    # 윤곽선 창: 모든 큰 contour(초록) + 최종 사각형(빨강)
    cont = small.copy()
    cs, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cs = sorted(cs, key=cv2.contourArea, reverse=True)[:10]
    cv2.drawContours(cont, cs, -1, (0, 200, 0), 1)
    color = (0, 0, 255) if res.valid else (0, 165, 255)
    cont = draw_quad(cont, None if res.quad is None else res.quad * s, color, 3)
    cv2.putText(cont, res.stage, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    if res.scan is not None:
        result = res.scan
    else:
        result = np.full((400, 300), 255, np.uint8)
        cv2.putText(result, "NOT FOUND", (40, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    return dict(zip(STEP_NAMES, [small, pre, edges, cont, result]))


def montage(images: dict[str, np.ndarray], height: int = 360, label: bool = True) -> np.ndarray:
    tiles = []
    for name, img in images.items():
        img = _bgr(img)
        h, w = img.shape[:2]
        t = cv2.resize(img, (max(1, int(w * height / h)), height), interpolation=cv2.INTER_AREA)
        if label:
            cv2.rectangle(t, (0, 0), (t.shape[1], 28), (0, 0, 0), -1)
            cv2.putText(t, name, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
        tiles.append(np.full((height, 6, 3), 255, np.uint8))
    return np.hstack(tiles[:-1])
