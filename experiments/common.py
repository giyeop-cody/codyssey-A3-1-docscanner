"""실험 공통: 데이터 경로, 조건표, 정답 꼭짓점 로딩."""
from __future__ import annotations

import csv
import json
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "data")
IMAGES = os.path.join(DATA, "images")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(RESULTS, "figures")
OUTPUT = os.path.join(RESULTS, "scans")
CONDITIONS = ["단순 배경 + 정면", "그림자", "45도 이상 기울어짐", "복잡한 배경"]
CONDITIONS_EN = {"단순 배경 + 정면": "simple+frontal", "그림자": "shadow",
                 "45도 이상 기울어짐": "tilted>=45", "복잡한 배경": "complex bg"}

for d in (RESULTS, FIGURES, OUTPUT):
    os.makedirs(d, exist_ok=True)


def load_conditions() -> list[dict]:
    with open(os.path.join(DATA, "conditions.csv"), encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def load_gt() -> dict:
    with open(os.path.join(DATA, "gt_corners.json"), encoding="utf-8") as fp:
        g = json.load(fp)
    return {k: v for k, v in g.items() if not k.startswith("_")}


def load_gt_fixed() -> dict:
    """공식 정답 + 라벨 오류 교정(data/gt_corrections.json) 을 덮어쓴 정답."""
    g = load_gt()
    path = os.path.join(DATA, "gt_corrections.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fp:
            for k, v in json.load(fp).items():
                if not k.startswith("_"):
                    g[k] = v["corners"]
    return g


def load_image(key: str):
    path = os.path.join(IMAGES, f"{key}.png")
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"{path} 가 없습니다. python scripts/fetch_images.py 로 내려받으세요.")
    return img


def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # 한글 글꼴: 있으면 쓰고, 없으면 영문 라벨만으로도 읽히게 그린다.
    for name in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Malgun Gothic", "Noto Sans CJK KR"):
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    return plt
