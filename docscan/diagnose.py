"""펴진 문서 영상의 '열화 유형' 자동 진단.

enhance 가 이미 계산한 중간 결과(조명 shade, 반사율 r, 배경 띠, 각 규칙의 검출량)에서 유형별 점수를 하나씩 재고
문턱을 넘으면 그 유형으로 본다. 점수는 모두 '조명에 불변'이거나 '조명을 나눈 뒤'의 값이라, 한 유형이 다른 유형의
점수를 끌어올리지 않도록 골랐다.

유형        점수                                              근거
shadow      종이 위 조명 shade 밝기의 2% / 98% 분위 비         Retinex: I = R·S. 반사율 R 은 종이에서 일정하니 S 의 폭이 곧 조명 불균일
crease      씨앗 없는 약한 어두움(히스테리시스가 지운 픽셀) 비율   구김은 얕고 가는 음영: 글자 씨앗(진한 획) 근처가 아닌 약한 어두움
noise       종이 위 (영상 − 3×3 중앙값) 의 MAD                  흰 종이는 국소적으로 평평: 중앙값과의 차이는 센서 잡음 σ 를 잰다
blur        글자 가장자리 최대 기울기 / 글자 대비               날카로운 계단은 1~2 px 에 끝난다. 흐리면 같은 대비가 넓게 퍼진다
object      테두리 물체 면적 (border_objects)                   손·판·클립: 상대 채도, 흰 바탕 비율
background  종이 마스크 밖 테두리 띠 면적                       dewarp 뒤 남은 책상·천
fills       칠해진 면 + 표 칸 면적                              면의 경계(Retinex 적분) / 칸 반사율 그래프
graphic     (9차) 종이 색과 색도가 다른 면적 비율                 '흰 종이 + 글자' 가정이 깨진 문서: 보수 모드로 처리
"""
from __future__ import annotations

import cv2
import numpy as np

SHADOW_RATIO = 0.7     # shade 2%/98% 분위 비가 이보다 작으면 그림자·조명 불균일
CREASE_FRAC = 0.0025   # 씨앗 없는 약한 어두움이 종이의 0.25% 넘게
NOISE_SIGMA = 4.0      # 3×3 중앙값 잔차의 MAD×1.48 (8비트 밝기)
BLUR_SHARP = 0.3       # 가장자리 기울기 / 대비 (1/px). 작으면 흐림
OBJECT_FRAC = 0.002
BACKGROUND_FRAC = 0.01
FILL_FRAC = 0.005
GRAPHIC_FRAC = 0.3     # (9차) 글자 지운 종이 위에서 종이 색과 색도가 GRAPHIC_AB 넘게 다른 비율
GRAPHIC_AB = 12.0


def graphic_fraction(img: np.ndarray, paper: np.ndarray | None = None, scale: float = 0.25,
                     stroke: float = 0.008) -> float:
    """(9차) 그림 위주 문서(전단지, 잡지 광고)인가: 글자 획을 지운 작은 영상에서, 종이 마스크 안의
    '종이 색과 색도(Lab a, b)가 GRAPHIC_AB 넘게 다른' 픽셀의 비율. 종이 색 = 밝은 절반의 중앙 색도.

    그림자는 색도를 거의 바꾸지 않으므로(Retinex 의 무채색 조명) 이 값은 그림자에 둔감하다.
    표준 20장과 page_dewarp 글자 페이지는 0.14 이하, 색 바탕 전단지(ex_d08, ex_d09)는 0.5 이상이었다.
    """
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    k = max(3, int(stroke * max(small.shape[:2]) * 1.5)) | 1
    fine = cv2.medianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE,
                                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), 3)
    lab = cv2.cvtColor(fine, cv2.COLOR_BGR2LAB).astype(np.float32)
    if paper is None:
        m = np.ones(lab.shape[:2], np.uint8)
    else:
        m = cv2.resize(paper.astype(np.uint8), (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
    if m.mean() < 0.05:
        m[:] = True
    L = lab[..., 0]
    br = m & (L >= np.percentile(L[m], 50))
    ref = np.median(lab[br][:, 1:], axis=0)
    dab = np.hypot(lab[..., 1] - ref[0], lab[..., 2] - ref[1])
    return float((dab[m] > GRAPHIC_AB).mean())


def _mask(border: np.ndarray) -> np.ndarray:
    m = border == 0
    return m if m.mean() >= 0.05 else np.ones_like(m, bool)


def shade_ratio(shade: np.ndarray, m: np.ndarray) -> float:
    sl = cv2.cvtColor(np.clip(shade, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    v = sl[m]
    return float(np.percentile(v, 2) / max(np.percentile(v, 98), 1.0))


def noise_sigma(img: np.ndarray, r: np.ndarray, m: np.ndarray) -> float:
    """흰 종이(반사율 > 0.85) 위에서 (영상 - 3x3 중앙값) 의 MAD x 1.4826 = 가우스 잡음 σ 의 강건한 추정."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    paper = m & (np.clip(r, 0, 2).mean(axis=2) > 0.85)
    if not paper.any():
        return 0.0
    res = np.abs(g.astype(np.float32) - cv2.medianBlur(g, 3).astype(np.float32))
    return float(1.4826 * np.median(res[paper]))


def sharpness(r: np.ndarray, m: np.ndarray) -> float:
    """반사율 밝기의 기울기 상위 0.5% / 글자 대비. 계단 경계 폭(px)의 역수에 비례한다."""
    lum = (np.clip(r, 0, 1.2).mean(axis=2) * 255).astype(np.float32)
    lum = cv2.GaussianBlur(lum, (0, 0), 0.7)   # 잡음이 기울기를 부풀리지 않도록
    gm = np.hypot(cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)) / 8
    contrast = float(np.percentile(lum[m], 95) - np.percentile(lum[m], 0.5))
    return float(np.percentile(gm[m], 99.5) / max(contrast, 1.0))


def features(img: np.ndarray, shade: np.ndarray, r: np.ndarray, border: np.ndarray, info) -> dict:
    m = _mask(border)
    return {
        "shadow": shade_ratio(shade, m), "crease": float(info.crease_frac),
        "noise": noise_sigma(img, r, m), "blur": sharpness(r, m),
        "object": float(info.objects_frac), "background": float(info.border_frac),
        "fills": float(info.fill_frac), "graphic": float(getattr(info, "graphic", 0.0)),
    }


def classify(f: dict) -> list[str]:
    types = []
    if f["shadow"] < SHADOW_RATIO:
        types.append("shadow")
    if f["crease"] > CREASE_FRAC:
        types.append("crease")
    if f["noise"] > NOISE_SIGMA:
        types.append("noise")
    if f["blur"] < BLUR_SHARP:
        types.append("blur")
    if f["object"] > OBJECT_FRAC:
        types.append("object")
    if f["background"] > BACKGROUND_FRAC:
        types.append("background")
    if f["fills"] > FILL_FRAC:
        types.append("fills")
    if f.get("graphic", 0.0) > GRAPHIC_FRAC:
        types.append("graphic")
    return types
