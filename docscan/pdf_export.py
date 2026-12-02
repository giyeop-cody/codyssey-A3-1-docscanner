"""보너스 3: 처리된 이미지를 PDF 로 저장 (보너스 3 한정 Pillow 허용)."""
from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np


def save_pdf(images: Iterable[np.ndarray], path: str, dpi: int = 200) -> str:
    """OpenCV 이미지(BGR 또는 흑백) 여러 장을 페이지별로 담은 PDF 하나로 저장한다."""
    from PIL import Image  # 보너스 3 에서만 사용

    pages = []
    for img in images:
        if img.ndim == 2:
            pages.append(Image.fromarray(img).convert("L"))
        else:
            pages.append(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    if not pages:
        raise ValueError("저장할 이미지가 없습니다")
    pages[0].save(path, "PDF", resolution=dpi, save_all=True, append_images=pages[1:])
    return path
