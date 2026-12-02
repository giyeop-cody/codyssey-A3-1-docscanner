"""보너스 1: OpenCV 없이 NumPy 만으로 가우시안 블러 (컨볼루션 = 패치와 필터의 내적)."""
from __future__ import annotations

import numpy as np


def gaussian_kernel(ksize: int, sigma: float | None = None) -> np.ndarray:
    """G(x,y) = exp(-(x^2+y^2)/(2 sigma^2)) / (2 pi sigma^2), 합이 1이 되도록 정규화.

    sigma 를 주지 않으면 OpenCV 와 같은 규칙 sigma = 0.3*((k-1)*0.5 - 1) + 0.8 을 쓴다.
    """
    if sigma is None or sigma <= 0:
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
    r = ksize // 2
    ax = np.arange(-r, r + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def _pad(img: np.ndarray, r: int) -> np.ndarray:
    # OpenCV 기본 경계(BORDER_REFLECT_101)와 같은 방식
    return np.pad(img, r, mode="reflect")


def conv2d_loop(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """이중 for 문 버전: 모든 위치에서 패치와 커널의 내적을 직접 계산한다."""
    img = img.astype(np.float64)
    kh, kw = kernel.shape
    r = kh // 2
    p = _pad(img, r)
    h, w = img.shape
    out = np.zeros((h, w), np.float64)
    k = kernel[::-1, ::-1]  # 컨볼루션은 커널을 뒤집는다 (가우시안은 대칭이라 결과 동일)
    for y in range(h):
        for x in range(w):
            acc = 0.0
            for i in range(kh):
                for j in range(kw):
                    acc += p[y + i, x + j] * k[i, j]
            out[y, x] = acc
    return out


def conv2d_loop_patch(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """이중 for 문(픽셀) + NumPy 내적(패치). 'for 문 2개' 버전의 현실적인 형태."""
    img = img.astype(np.float64)
    r = kernel.shape[0] // 2
    p = _pad(img, r)
    h, w = img.shape
    k = kernel[::-1, ::-1]
    out = np.empty((h, w), np.float64)
    ks = kernel.shape[0]
    for y in range(h):
        for x in range(w):
            out[y, x] = np.sum(p[y:y + ks, x:x + ks] * k)
    return out


def conv2d_vectorized(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """벡터화 버전: 커널 원소마다 '이동한 이미지 전체'에 가중치를 곱해 더한다 (k^2 번의 배열 연산)."""
    img = img.astype(np.float64)
    kh, kw = kernel.shape
    r = kh // 2
    p = _pad(img, r)
    h, w = img.shape
    k = kernel[::-1, ::-1]
    out = np.zeros((h, w), np.float64)
    for i in range(kh):
        for j in range(kw):
            out += k[i, j] * p[i:i + h, j:j + w]
    return out


def conv2d_strided(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """sliding_window_view 로 (H, W, k, k) 패치 텐서를 만든 뒤 einsum 으로 한 번에 내적."""
    img = img.astype(np.float64)
    r = kernel.shape[0] // 2
    p = _pad(img, r)
    win = np.lib.stride_tricks.sliding_window_view(p, kernel.shape)
    return np.einsum("ijkl,kl->ij", win, kernel[::-1, ::-1])


def gaussian_blur_separable(img: np.ndarray, ksize: int, sigma: float | None = None) -> np.ndarray:
    """가우시안은 분리 가능: G(x,y) = g(x) g(y). 2D (k^2) 대신 1D 두 번 (2k)."""
    k2 = gaussian_kernel(ksize, sigma)
    g = k2.sum(axis=0)  # 1D 커널
    img = img.astype(np.float64)
    r = ksize // 2
    h, w = img.shape
    p = _pad(img, r)
    tmp = np.zeros((h + 2 * r, w), np.float64)
    for j in range(ksize):
        tmp += g[j] * p[:, j:j + w]
    out = np.zeros((h, w), np.float64)
    for i in range(ksize):
        out += g[i] * tmp[i:i + h, :]
    return out


def gaussian_blur_numpy(img: np.ndarray, ksize: int, sigma: float | None = None) -> np.ndarray:
    return np.clip(np.round(conv2d_vectorized(img, gaussian_kernel(ksize, sigma))), 0, 255).astype(np.uint8)
