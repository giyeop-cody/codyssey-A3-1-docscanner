"""(11차) 3차 곡면(cubic sheet) 모델 펴기: page_dewarp (Matt Zucker, 2016) 방식을 OpenCV + NumPy 로 다시 구현.

페이지를 '가로 방향으로만 휜 종이' 로 본다. 페이지 좌표 (X, Y) 의 점은 높이 Z(X) 에 있다.
    Z(X) = W * (a s^3 + b s^2 + c s),  s = (X + W/2) / W,  a = α + β, b = -2α - β, c = α
(양 끝 s = 0, 1 에서 Z = 0, 기울기 α, β). 이 3차원 점을 회전 R, 이동 t 의 카메라(초점 f)로 찍은 것이 영상이다:
    (x, y) = c + f * (R P + t)_{xy} / (R P + t)_z,  P = (X, Y, Z(X))
글자 줄 j 는 페이지 위의 수평선 Y = Y_j 이다. 관측한 줄 위 점 (x_i, y_i) 에 대해, 점마다 X_i, 줄마다 Y_j 는
안쪽에서 풀고 (x 는 정확히 맞추고 y 잔차의 중앙값이 0 이 되게), 바깥에서는 자세와 휨 7개
(회전 3, 가로 이동 1, α, β) 만 Levenberg–Marquardt 로 맞춘다 (원본은 SciPy 로 점마다의 X 까지 함께 최적화).
세로 이동 ty 는 줄 높이 Y_j 전체를 옮기는 것과 같아 (정해지지 않는 자유도) 0 으로 둔다.

2D 곡면(dewarp.surface_dewarp_maps)과 다른 점:
  * 전역 모델(변수 7개)이라 줄이 적거나 여백이 넓어도 안정적이다. 대신 물결·접힘처럼 국소적인 휨은 못 따른다.
  * 3차원 휨을 아니까 가로 방향의 눌림(휜 곳의 글자가 좁아 보임)도 호 길이로 편다. 2D 곡면은 세로만 옮긴다.
초점 f 는 알 수 없다 (원근 보정된 영상). 원본처럼 긴 변의 1.2 배로 둔다: 휨의 깊이와 f 는 함께만 정해지므로
호 길이 보정의 크기는 이 가정에 달려 있다.
"""
from __future__ import annotations

import cv2
import numpy as np

FOCAL = 1.2          # 초점 = 긴 변 × FOCAL
MAX_PTS = 40         # 줄마다 최대 점 수 (계산량)
LM_ITERS = 15


class Sheet:
    def __init__(self, shape):
        self.h, self.w = shape[:2]
        self.c = np.array([self.w / 2.0, self.h / 2.0])
        self.f = FOCAL * max(self.w, self.h)

    # θ = [rx, ry, rz, tx, ty, α, β]
    def z(self, th, X):
        a, b = th[5], th[6]
        s = (X + self.w / 2.0) / self.w
        return self.w * (((a + b) * s - (2 * a + b)) * s + a) * s

    def dz(self, th, X):
        a, b = th[5], th[6]
        s = (X + self.w / 2.0) / self.w
        return (3 * (a + b) * s - 2 * (2 * a + b)) * s + a

    def project(self, th, X, Y):
        R, _ = cv2.Rodrigues(np.asarray(th[:3], np.float64).reshape(3, 1))
        Z = self.z(th, X)
        px = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * Z + th[3]
        py = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * Z + th[4]
        pz = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * Z + self.f
        return self.c[0] + self.f * px / pz, self.c[1] + self.f * py / pz


def _prep(lines, max_pts=MAX_PTS):
    xs, ys, lid = [], [], []
    for j, (lx, ly) in enumerate(lines):
        k = np.linspace(0, len(lx) - 1, min(len(lx), max_pts)).round().astype(int)
        xs.append(np.asarray(lx, float)[k])
        ys.append(np.asarray(ly, float)[k])
        lid.append(np.full(len(k), j))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(lid)


def _inner(sh, th, x, y, lid, n, X=None, Yl=None, iters=3):
    """θ 고정: 점마다 X (x 를 정확히 맞춤), 줄마다 Y (y 잔차 중앙값 0). 반환: y 잔차, X, Yl"""
    if X is None:
        X = x - sh.c[0]
    if Yl is None:
        Yl = np.array([np.median(y[lid == j]) for j in range(n)]) - sh.c[1]
    for _ in range(iters):
        Y = Yl[lid]
        for _ in range(3):   # X: 뉴턴
            px, _ = sh.project(th, X, Y)
            px2, _ = sh.project(th, X + 0.5, Y)
            d = (px2 - px) / 0.5
            X = X - (px - x) / np.where(np.abs(d) > 1e-3, d, 1e-3)
        _, py = sh.project(th, X, Y)
        _, py2 = sh.project(th, X, Y + 0.5)
        r = py - y
        dY = (py2 - py) / 0.5
        q = r / np.where(np.abs(dY) > 1e-3, dY, 1e-3)
        # 줄마다 높이 보정 = 잘린 평균 (중앙값을 줄마다 구하는 반복문은 느렸다: 줄 50개 영상 하나에 4분)
        lim = 2.5 * 1.4826 * np.median(np.abs(q - np.median(q))) + 1.0
        qc = np.clip(q, np.median(q) - lim, np.median(q) + lim)
        step = np.bincount(lid, qc, minlength=n) / np.maximum(np.bincount(lid, minlength=n), 1)
        Yl = Yl - step
    Y = Yl[lid]
    px, py = sh.project(th, X, Y)
    return py - y, X, Yl


STARTS = ([0, 0], [0.3, -0.3], [-0.3, 0.3], [0.5, 0.0], [0.0, -0.5])   # (α, β) 시작값
ROT_MAX = 0.35       # 회전 한도 (rad). 넓으면 x 축 큰 기울기(-0.6)의 지역 최솟값에 빠졌다


def _robust_cost(r):
    s = 1.4826 * np.median(np.abs(r)) + 1e-6
    k = np.abs(r) < 2.5 * s + 1.0
    return float(np.mean(np.minimum(np.abs(r), 2.5 * s + 1.0) ** 2)), k


def fit_sheet(lines, shape, starts=None):
    """여러 시작값에서 맞추고 강건 비용이 가장 작은 것. 반환: θ (7,), 잔차
    starts: θ 시작값 목록 (없으면 (α, β) = STARTS, 나머지 0)"""
    best = (None, None, np.inf)
    if starts is None:
        starts = [[0, 0, 0, 0, 0, a, b] for a, b in STARTS]
    for t0 in starts:
        th, r = _fit_sheet_once(lines, shape, t0)
        if th is None:
            continue
        c, _ = _robust_cost(r)
        if c < best[2]:
            best = (th, r, c)
    return best[0], best[1]


def _fit_sheet_once(lines, shape, th0=None):
    if len(lines) < 3:
        return None, None
    sh = Sheet(shape)
    x, y, lid = _prep(lines)
    n = len(lines)
    th = np.zeros(7) if th0 is None else np.array(th0, float)
    r, X, Yl = _inner(sh, th, x, y, lid, n)
    wgt = np.ones_like(r)
    lam = 1e-2
    free = [0, 1, 2, 3, 5, 6]   # ty (4) 는 고정
    eps = np.array([1e-3, 1e-3, 1e-3, 0.5, 1e-3, 1e-3])
    scale = np.array([1.0, 1.0, 1.0, sh.w, 1.0, 1.0])
    cost = float(np.sum(wgt * r ** 2))
    for _ in range(LM_ITERS):
        J = np.empty((len(r), len(free)))
        for k, p in enumerate(free):
            t2 = th.copy()
            t2[p] += eps[k]
            r2, _, _ = _inner(sh, t2, x, y, lid, n, X.copy(), Yl.copy(), iters=2)
            J[:, k] = (r2 - r) / eps[k]
        Js = J * scale            # 변수 단위를 맞춘다
        A = Js.T @ (Js * wgt[:, None])
        g = Js.T @ (wgt * r)
        improved = False
        for _ in range(6):
            t2 = th.copy()
            t2[free] += -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g) * scale
            if abs(t2[5]) > 3 or abs(t2[6]) > 3 or np.abs(t2[:3]).max() > ROT_MAX or abs(t2[3]) > 0.5 * sh.w:
                lam *= 10
                continue
            r2, X2, Y2 = _inner(sh, t2, x, y, lid, n, X.copy(), Yl.copy())
            c2 = float(np.sum(wgt * r2 ** 2))
            if c2 < cost:
                rel = (cost - c2) / max(cost, 1e-9)
                th, r, X, Yl, cost = t2, r2, X2, Y2, c2
                lam = max(lam / 3, 1e-6)
                improved = True
                break
            lam *= 10
        # 큰 잔차(글자 아래로 처진 획, 이웃 줄과 붙은 곳)는 MAD 기준으로 뺀다
        s = 1.4826 * np.median(np.abs(r)) + 1e-6
        wgt = (np.abs(r) < 2.5 * s + 1.0).astype(float)
        cost = float(np.sum(wgt * r ** 2))
        if (not improved and lam > 1e6) or (improved and rel < 1e-4):
            break
    return th, r


def line_errors(th, lines, shape):
    """θ 고정, 줄마다 높이만 맞췄을 때의 중앙 |잔차| (2D 곡면 교차검증과 같은 정의)"""
    sh = Sheet(shape)
    x, y, lid = _prep(lines)
    r, _, _ = _inner(sh, th, x, y, lid, len(lines))
    return np.array([np.median(np.abs(r[lid == j] - np.median(r[lid == j]))) for j in range(len(lines))])


def fit_sheet_cv(lines, shape, folds: int = 5, seed: int = 0, test_idx=None, th_full=None):
    """줄 단위 k-겹 교차검증 오차. test_idx 가 주어지면 그 줄들만 시험한다 (외곽선은 학습에만)."""
    n = len(lines)
    idx = np.arange(n) if test_idx is None else np.asarray(test_idx)
    if len(idx) < 3:
        return None
    k = min(folds, len(idx))
    fold_of = np.full(n, -1)
    fold_of[idx] = np.random.default_rng(seed).permutation(len(idx)) % k
    err = []
    for fo in range(k):
        tr = [lines[i] for i in range(n) if fold_of[i] != fo]
        te = [lines[i] for i in range(n) if fold_of[i] == fo]
        # 전체 맞춤 θ 에서 시작하면 한 번으로 충분하다 (시간). 없으면 여러 시작값.
        th, _ = fit_sheet(tr, shape, starts=None if th_full is None else [th_full, [0, 0, 0, 0, 0, 0, 0]])
        if th is None or not te:
            continue
        err.extend(line_errors(th, te, shape).tolist())
    return float(np.mean(err)) if err else None


def arc_table(sh, th, span=1.0, n=8001):
    """X → 호 길이 A(X) 표 (A(0) = 0)."""
    Xg = np.linspace(-span * sh.w, span * sh.w, n)
    ds = np.sqrt(1 + sh.dz(th, Xg) ** 2)
    A = np.concatenate([[0], np.cumsum((ds[1:] + ds[:-1]) / 2 * np.diff(Xg))])
    return Xg, A - np.interp(0.0, Xg, A)


def invert(sh, th, x, y, iters=8):
    """영상 좌표 (x, y) → 페이지 (X, Y): 2x2 뉴턴."""
    X, Y = x - sh.c[0], y - sh.c[1]
    for _ in range(iters):
        px, py = sh.project(th, X, Y)
        ax, ay = sh.project(th, X + 0.5, Y)
        bx, by = sh.project(th, X, Y + 0.5)
        a, b, c, d = (ax - px) / .5, (bx - px) / .5, (ay - py) / .5, (by - py) / .5
        det = a * d - b * c
        det = np.where(np.abs(det) > 1e-6, det, 1e-6)
        ex, ey = px - x, py - y
        X = X - (d * ex - b * ey) / det
        Y = Y - (-c * ex + a * ey) / det
    return X, Y


def _frame(sh, th, shape):
    """페이지 (U, Y) → 출력 (u, v) 의 가로·세로 배율과 이동: 입력 영상 안쪽 격자를 페이지로 되돌린 위치에 최소제곱.
    (네 끝을 출력 끝에 맞추면 여백 영상의 배경까지 끌려 들어왔다: d05 왼쪽 옆 페이지.)
    페이지가 출력 밖으로 밀려 잘리는지는 dewarp._choose_cubic 이 따로 검사한다."""
    h, w = shape[:2]
    gx, gy = np.meshgrid(np.linspace(0.1 * w, 0.9 * w, 25), np.linspace(0.1 * h, 0.9 * h, 25))
    GX, GY = invert(sh, th, gx.ravel(), gy.ravel())
    Xg, A = arc_table(sh, th)
    GU = np.interp(GX, Xg, A)
    sx, ox = np.polyfit(GU, gx.ravel(), 1)
    sy, oy = np.polyfit(GY, gy.ravel(), 1)
    return Xg, A, sx, ox, sy, oy


def sheet_forward(th, shape, x, y):
    """원본 좌표 (x, y) → 펴진 출력 좌표 (u, v). sheet_maps 의 역."""
    sh = Sheet(shape)
    Xg, A, sx, ox, sy, oy = _frame(sh, th, shape)
    X, Y = invert(sh, th, np.asarray(x, float), np.asarray(y, float))
    return sx * np.interp(X, Xg, A) + ox, sy * Y + oy


def sheet_maps(th, shape):
    """출력 (u, v) → 원본 좌표.

    페이지 좌표 (호 길이 U, Y) 를 출력 좌표로 옮기는 배율·이동 (가로, 세로 따로) 은, 입력 영상의 격자점을
    페이지로 되돌려 보낸 위치에 최소제곱으로 맞춘다 (_frame). 카메라 회전·이동을 그대로 되돌리면 페이지 전체가
    밀리고 작아졌다 (회전 0.05 rad 이면 f × 0.05 ≈ 130 px 이동). 이렇게 하면 크기와 위치는 입력 그대로이고,
    휨(세로)과 휜 곳의 가로 눌림만 펴진다. 회전(rz)으로 기운 글자 줄은 페이지 축에 맞춰 수평이 된다.
    """
    sh = Sheet(shape)
    h, w = shape[:2]
    Xg, A, sx, ox, sy, oy = _frame(sh, th, shape)
    U = (np.arange(w, dtype=np.float64) - ox) / sx
    Xu = np.interp(U, A, Xg)
    Yv = (np.arange(h, dtype=np.float64) - oy) / sy
    XX, YY = np.meshgrid(Xu, Yv)
    mx, my = sh.project(th, XX.ravel(), YY.ravel())
    return mx.reshape(h, w).astype(np.float32), my.reshape(h, w).astype(np.float32)
