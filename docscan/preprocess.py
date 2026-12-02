"""전처리: 그레이스케일, 가우시안 블러, 조명 평탄화 2종, 적응형 이진화."""
from __future__ import annotations

import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    """Y = 0.299R + 0.587G + 0.114B (OpenCV 는 BGR 순서)."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def odd(k: int) -> int:
    k = max(int(k), 1)
    return k if k % 2 == 1 else k + 1


def gaussian_blur(gray: np.ndarray, ksize: int) -> np.ndarray:
    """I_blur = I * G_sigma. ksize<=1 이면 블러를 생략한다."""
    k = odd(ksize)
    if k <= 1:
        return gray.copy()
    return cv2.GaussianBlur(gray, (k, k), 0)


def resize_max(image: np.ndarray, max_side: int = 1000) -> tuple[np.ndarray, float]:
    """긴 변을 max_side 로 맞춘다. 반환 scale 은 (작업 좌표) = scale * (원본 좌표)."""
    h, w = image.shape[:2]
    s = max_side / float(max(h, w))
    if s >= 1.0:
        return image.copy(), 1.0
    return cv2.resize(image, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA), s


# ---------------------------------------------------------------------------
# 2.2 조명 평탄화
# ---------------------------------------------------------------------------
def flatten_divide(gray: np.ndarray, sigma_ratio: float = 0.05, eps: float = 1.0) -> np.ndarray:
    """기법 A: 배경 나누기. I = L*R 모델에서 큰 커널 블러로 L 을 추정해 나눈다.

    B = G_{sigma_large} * I,  I_flat = clip(255 * I / (B + eps))
    """
    h, w = gray.shape[:2]
    sigma = max(3.0, sigma_ratio * max(h, w))
    # 글씨(어두운 획)가 배경 추정을 끌어내리지 않도록 닫힘(최대값 성격) 연산 후 블러한다.
    k = odd(int(sigma))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.GaussianBlur(closed.astype(np.float32), (0, 0), sigma)
    flat = 255.0 * gray.astype(np.float32) / (bg + eps)
    return np.clip(flat, 0, 255).astype(np.uint8)


def flatten_adaptive(gray: np.ndarray, block: int = 51, C: int = 10,
                     method: int = cv2.ADAPTIVE_THRESH_GAUSSIAN_C) -> np.ndarray:
    """기법 B: 적응형 이진화. T(x,y) = (주변 b x b 블록의 (가중)평균) - C."""
    return cv2.adaptiveThreshold(gray, 255, method, cv2.THRESH_BINARY, odd(max(block, 3)), C)


# ---------------------------------------------------------------------------
# 2.7 후처리
# ---------------------------------------------------------------------------
def scan_binarize(warped_bgr: np.ndarray, block_ratio: float = 1 / 30, C: int = 12,
                  use_flatten: bool = True) -> np.ndarray:
    """warp 된 종이 영역에 평탄화 + 적응형 이진화를 적용해 스캔본을 만든다.

    블록 크기는 글씨 획 두께보다 충분히 크도록 출력 크기에 비례해 잡는다.
    """
    gray = to_gray(warped_bgr)
    if use_flatten:
        gray = flatten_divide(gray, sigma_ratio=0.03)
    h, w = gray.shape[:2]
    block = odd(max(15, int(max(h, w) * block_ratio)))
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return flatten_adaptive(gray, block=block, C=C)


def histogram_stats(gray: np.ndarray) -> dict:
    """p(k)=h(k)/HW, mu, sigma^2, Otsu 임계값과 클래스 간 분리도(eta)."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    k = np.arange(256)
    mu = float((k * p).sum())
    var = float(((k - mu) ** 2 * p).sum())
    omega = np.cumsum(p)
    mu_k = np.cumsum(k * p)
    denom = omega * (1 - omega)
    sb = np.zeros_like(denom)
    nz = denom > 1e-12
    sb[nz] = (mu * omega[nz] - mu_k[nz]) ** 2 / denom[nz]
    t = int(np.argmax(sb))
    eta = float(sb[t] / var) if var > 0 else 0.0
    dark = float(p[:64].sum())
    return {"mean": mu, "std": var ** 0.5, "otsu_t": t, "otsu_eta": eta, "dark_frac": dark,
            "p5": float(np.percentile(gray, 5)), "p95": float(np.percentile(gray, 95))}
