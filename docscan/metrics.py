"""평가 지표: 꼭짓점 오차 (6.1 성공 판정)."""
from __future__ import annotations

import numpy as np

from .geometry import order_points

TAU = 0.02  # 성공 기준: 최대 꼭짓점 오차 <= 대각선의 2%


def corner_error(pred, gt, shape) -> tuple[float, bool]:
    """e = max_k ||p_k - p_k^gt|| / sqrt(H^2 + W^2).

    문서가 90도 돌아간 채 펴진 경우(정렬 순서가 한 칸 밀림)도 '4점은 맞았다'로 보고
    4가지 순환 대응 중 최솟값을 쓴다. 두 번째 반환값은 순서까지 맞았는지 여부.
    """
    h, w = shape[:2]
    diag = float(np.hypot(h, w))
    p = order_points(pred).astype(np.float64)
    g = order_points(gt).astype(np.float64)
    errs = [np.linalg.norm(np.roll(p, k, axis=0) - g, axis=1).max() / diag for k in range(4)]
    best = int(np.argmin(errs))
    return float(errs[best]), best == 0


def is_success(err: float | None, tau: float = TAU) -> bool:
    return err is not None and err <= tau
