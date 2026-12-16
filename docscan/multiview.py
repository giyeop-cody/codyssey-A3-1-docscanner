"""(12차) Level 3: 여러 프레임의 시차(parallax)로 종이의 3차원 모양을 재고 펴기.

한 장의 사진으로 휜 종이를 펴려면 '글줄은 원래 곧다', '종이는 원기둥처럼 휜다' 같은 가정이 필요하다 (Level 2).
카메라가 조금이라도 움직인 프레임이 여러 장 있으면, 종이의 각 점이 프레임마다 얼마나 다르게 움직이는지(시차)로
깊이를 직접 잴 수 있다. 가까운(솟은) 점은 많이, 먼 점은 적게 움직인다. 글줄이 없는 그림·표에도 쓸 수 있다.

순서
 1. 추적: 기준 프레임의 종이 안에서 모서리 특징점을 골라 KLT(피라미드 Lucas-Kanade)로 다른 프레임까지 따라간다.
    정방향·역방향 추적이 어긋나는 점은 버린다.
 2. 시차 확인: 프레임마다 호모그래피(평면 가정)를 맞추고 남는 잔차(평면에서 벗어난 움직임)의 크기를 잰다.
    카메라가 거의 안 움직였거나 회전만 했으면 깊이를 알 수 없으므로 여기서 그만둔다 (Level 2 로 돌아감).
 3. 번들 조정: 기준 카메라를 원점으로 두고, 프레임마다 자세(회전 ω, 이동 t)와 점마다 역깊이 ρ 를
    재투영 오차가 최소가 되게 함께 푼다 (Levenberg-Marquardt, Huber 가중). 축척은 정할 수 없으므로 평균 ρ = 1 로 고정한다.
 4. 깊이 곡면: 점마다의 깊이에 매끄러운 쌍삼차 B-스플라인 곡면 Z(x, y) 를 맞춘다 (2차 차분 정규화, 강건 재가중).
 5. 펼치기: 종이 영역에 격자를 깔고 각 마디를 3차원으로 올린 뒤, 이웃 마디 사이의 3차원 거리를 지키도록
    평면에 펼친다 (등거리 펼치기, 가우스-뉴턴). 종이는 늘어나지 않으므로 펼친 모양이 원래 종이다.
 6. 네 꼭짓점이 직사각형이 되도록 맞추고, 펼친 격자를 삼각형마다 뒤집어 원본을 읽는 remap 지도를 만든다.

외부 의존 없이 OpenCV + NumPy 만 쓴다.
"""
from __future__ import annotations

import cv2
import numpy as np

FOCAL = 1.2            # 초점거리 = FOCAL * max(w, h) (보정 정보가 없을 때; cubic_sheet 과 같음)
MAX_TRACKS = 900
FB_MAX = 0.7           # 정방향-역방향 추적 차이 (px)
MIN_TRACKS = 60
MIN_PARALLAX = 0.5     # 평면 호모그래피(최소제곱)를 뺀 잔차의 90 백분위 (px). 이보다 작으면 깊이를 잴 수 없다
BA_ITERS = 200
HUBER = 1.0            # px
SPLINE_N = 7           # B-스플라인 조절점 (한 축)
SPLINE_SMOOTH = 0.003
# (20차) 종이는 가행곡면(developable surface) 이다 — 가우스 곡률 K = z_xx·z_yy − z_xy² 이 0 이다.
# 이것은 3D 문서 모델링에서 쓰는 고전 규칙이고, 학습과 무관하다. 아래 fit() 이 이를 벌점으로 넣는다.
DEVELOPABLE = False      # 기본값 꺼짐 — 측정 결과(README 28.9): 살짝 휜 페이지에서는 오히려 나빴다
DEVELOP_W = 0.02
DEVELOP_MODE = "ruling"   # "ruling" | "gauss"
MESH = 24              # 펼치기 격자 (긴 축 마디 수)


def intrinsics(shape, focal=None):
    h, w = shape[:2]
    f = focal if focal is not None else FOCAL * max(w, h)
    return np.array([[f, 0, (w - 1) / 2.0], [0, f, (h - 1) / 2.0], [0, 0, 1.0]])


# ---------------------------------------------------------------- 1. 추적

def track(ref_gray, others, region_mask, max_pts=MAX_TRACKS):
    """기준 프레임의 특징점을 다른 프레임들까지 KLT 로 따라간다. obs[k] 는 (N, 2), 실패는 NaN."""
    h, w = ref_gray.shape[:2]
    md = max(4, int(0.008 * max(h, w)))
    p0 = cv2.goodFeaturesToTrack(ref_gray, max_pts, 0.005, md, mask=region_mask, blockSize=7)
    if p0 is None:
        return np.zeros((0, 2)), []
    p0 = p0.reshape(-1, 2).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01)
    obs = []
    for g in others:
        p1, st, _ = cv2.calcOpticalFlowPyrLK(ref_gray, g, p0, None, winSize=(25, 25), maxLevel=4, criteria=crit)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(g, ref_gray, p1, None, winSize=(25, 25), maxLevel=4, criteria=crit)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(pb - p0, axis=1) < FB_MAX)
        ok &= (p1[:, 0] >= 0) & (p1[:, 0] < g.shape[1]) & (p1[:, 1] >= 0) & (p1[:, 1] < g.shape[0])
        o = p1.astype(np.float64)
        o[~ok] = np.nan
        obs.append(o)
    return p0.astype(np.float64), obs


def plane_parallax(x, obs):
    """프레임마다 호모그래피(RANSAC)를 맞춘 뒤 남는 잔차의 중앙값 (px), 그리고 호모그래피 정상점 표시."""
    par, inl = [], []
    for o in obs:
        ok = np.isfinite(o[:, 0])
        if ok.sum() < 12:
            par.append(0.0); inl.append(ok)
            continue
        H, _ = cv2.findHomography(x[ok], o[ok], 0)          # 최소제곱: 휜 종이 전체에 평면 하나를 맞춘다
        if H is None:
            par.append(0.0); inl.append(ok)
            continue
        pr = cv2.perspectiveTransform(x[ok].reshape(-1, 1, 2), H).reshape(-1, 2)
        r = np.linalg.norm(pr - o[ok], axis=1)
        par.append(float(np.percentile(r, 90)))
        inl.append(ok)
    return par


# ---------------------------------------------------------------- 3. 번들 조정

def _rod(w):
    R, _ = cv2.Rodrigues(np.asarray(w, np.float64).reshape(3, 1))
    return R


def bundle(x, obs, K, iters=BA_ITERS, rho0=None, poses0=None):
    """기준 카메라 = 단위 자세. 다른 프레임의 자세 (ω_k, t_k) 와 점마다 역깊이 ρ_i 를 푼다.

    점 i 의 3차원 위치는 X_i = b_i / ρ_i (b_i = K⁻¹[x_i, 1], 깊이 1 인 광선). 반환: rho, Rs, ts, info.
    """
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    N, F = len(x), len(obs)
    b = np.stack([(x[:, 0] - cx) / f, (x[:, 1] - cy) / f, np.ones(N)], 1)
    rho = np.ones(N) if rho0 is None else rho0.copy()
    Rs = [np.eye(3) for _ in range(F)] if poses0 is None else [p[0].copy() for p in poses0]
    ts = [np.zeros(3) for _ in range(F)] if poses0 is None else [np.ravel(p[1]).astype(np.float64) for p in poses0]
    valid = [np.isfinite(o[:, 0]) for o in obs]
    npar = 6 * F + N
    lam = 1e-2

    def residuals(Rs, ts, rho):
        res, wts = [], []
        for k in range(F):
            v = valid[k]
            P = (b[v] / rho[v, None]) @ Rs[k].T + ts[k]
            pr = np.stack([f * P[:, 0] / P[:, 2] + cx, f * P[:, 1] / P[:, 2] + cy], 1)
            res.append(pr - obs[k][v])
        return res

    def cost(res):
        c = 0.0
        for r in res:
            e = np.linalg.norm(r, axis=1)
            c += np.sum(np.where(e < HUBER, 0.5 * e ** 2, HUBER * (e - 0.5 * HUBER)))
        return c + 0.5 * (1e3 * (rho.mean() - 1.0)) ** 2

    res = residuals(Rs, ts, rho)
    c0 = cost(res)
    it = -1
    for it in range(iters):
        JTJ = np.zeros((npar, npar))
        JTr = np.zeros(npar)
        for k in range(F):
            v = np.where(valid[k])[0]
            Xc = b[v] / rho[v, None]
            RX = Xc @ Rs[k].T
            P = RX + ts[k]
            iz = 1.0 / P[:, 2]
            # d proj / d P  (n, 2, 3)
            dp = np.zeros((len(v), 2, 3))
            dp[:, 0, 0] = f * iz; dp[:, 0, 2] = -f * P[:, 0] * iz ** 2
            dp[:, 1, 1] = f * iz; dp[:, 1, 2] = -f * P[:, 1] * iz ** 2
            # d P / d ω = -[RX]x ,  d P / d t = I ,  d P / d ρ = -R b / ρ²
            skew = np.zeros((len(v), 3, 3))
            skew[:, 0, 1] = RX[:, 2]; skew[:, 0, 2] = -RX[:, 1]
            skew[:, 1, 0] = -RX[:, 2]; skew[:, 1, 2] = RX[:, 0]
            skew[:, 2, 0] = RX[:, 1]; skew[:, 2, 1] = -RX[:, 0]
            Jw = dp @ skew                                         # (n, 2, 3)
            Jt = dp                                                # (n, 2, 3)
            Jr = np.einsum("nij,nj->ni", dp, -(b[v] @ Rs[k].T) / rho[v, None] ** 2)   # (n, 2)
            r = res[k]
            e = np.linalg.norm(r, axis=1)
            wgt = np.where(e < HUBER, 1.0, HUBER / np.maximum(e, 1e-9))
            Jp = np.concatenate([Jw, Jt], 2) * wgt[:, None, None]   # (n, 2, 6)
            sl = slice(6 * k, 6 * k + 6)
            JTJ[sl, sl] += np.einsum("nia,nib->ab", Jp, np.concatenate([Jw, Jt], 2))
            JTr[sl] += np.einsum("nia,ni->a", Jp, r)
            cross = np.einsum("nia,ni->na", Jp, Jr)                # (n, 6)
            JTJ[sl, 6 * F + v] += cross.T
            JTJ[6 * F + v, sl] += cross
            JTJ[6 * F + v, 6 * F + v] += wgt * np.sum(Jr * Jr, 1)
            JTr[6 * F + v] += wgt * np.sum(Jr * r, 1)
        # 축척 고정: mean(ρ) = 1
        g = np.zeros(npar); g[6 * F:] = 1e3 / N
        JTJ += np.outer(g, g)
        JTr += g * (1e3 * (rho.mean() - 1.0))
        improved = False
        for _ in range(8):
            A = JTJ + lam * np.diag(np.diag(JTJ) + 1e-6)
            try:
                d = -np.linalg.solve(A, JTr)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            nRs = [_rod(d[6 * k:6 * k + 3]) @ Rs[k] for k in range(F)]
            nts = [ts[k] + d[6 * k + 3:6 * k + 6] for k in range(F)]
            nrho = np.clip(rho + d[6 * F:], 0.05, 20.0)
            nres = residuals(nRs, nts, nrho)
            rho_bak, rho = rho, nrho
            c1 = cost(nres)
            if c1 < c0:
                Rs, ts, res = nRs, nts, nres
                rel = (c0 - c1) / max(c0, 1e-12)
                c0 = c1
                lam = max(lam / 3, 1e-7)
                improved = True
                break
            rho = rho_bak
            lam *= 5
        if not improved or rel < 1e-6:
            break
    fmed = [float(np.median(np.linalg.norm(r, axis=1))) if len(r) else np.inf for r in res]
    perr = np.zeros(N)
    for k in range(F):
        perr[valid[k]] = np.maximum(perr[valid[k]], np.linalg.norm(res[k], axis=1))
    e = np.concatenate([np.linalg.norm(r, axis=1) for r in res]) if res else np.zeros(1)
    base = max(np.linalg.norm(t) for t in ts) if ts else 0.0
    return rho, Rs, ts, {"ba_cost": float(c0), "ba_rms": float(np.sqrt(np.mean(np.minimum(e, 5 * HUBER) ** 2))),
                         "ba_med": float(np.median(e)), "baseline": float(base), "ba_iters": it + 1,
                         "frame_med": fmed, "point_err": perr}


def _triangulate_rho(x, o, K, R, t):
    """기준(단위 자세)과 (R, t) 프레임에서 점마다 역깊이 (깊이 1 인 광선 기준). 실패는 NaN."""
    ok = np.isfinite(o[:, 0])
    P0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = K @ np.hstack([R, np.reshape(t, (3, 1))])
    rho = np.full(len(x), np.nan)
    if ok.sum() < 8:
        return rho
    X = cv2.triangulatePoints(P0, P1, x[ok].T, o[ok].T)
    z = X[2] / X[3]
    rho[ok] = np.where(z > 0, 1.0 / np.maximum(z, 1e-9), np.nan)
    return rho


def _init_candidates(x, obs, K, par):
    """프레임마다 (R, t) 후보: 필수행렬 + 호모그래피 분해. 그 프레임으로 삼각측량한 점으로 나머지 프레임은 PnP."""
    out = []
    for k0 in np.argsort(par)[::-1]:
        if par[k0] >= MIN_PARALLAX * 0.5:
            out += _init_from(x, obs, K, int(k0))
    return out


def _init_from(x, obs, K, k0):
    o = obs[k0]
    ok = np.isfinite(o[:, 0])
    cands = []
    E, m = cv2.findEssentialMat(x[ok], o[ok], K, cv2.RANSAC, 0.999, 0.5)
    if E is not None and E.shape == (3, 3):
        _, R, t, _ = cv2.recoverPose(E, x[ok], o[ok], K, mask=m.copy())
        cands.append((R, t.ravel()))
    H, _ = cv2.findHomography(x[ok], o[ok], cv2.RANSAC, 3.0)
    if H is not None:
        n, Rs, ts, ns = cv2.decomposeHomographyMat(H, K)
        for R, t, nn in zip(Rs, ts, ns):
            if nn[2, 0] < 0:            # 평면 법선이 카메라 쪽을 향해야 한다 (z<0 방향)
                cands.append((R, t.ravel()))
    out = []
    for R, t in cands:
        if np.linalg.norm(t) < 1e-9:
            continue
        rho = _triangulate_rho(x, o, K, R, t)
        good = np.isfinite(rho)
        if good.sum() < 0.6 * ok.sum():
            continue
        sc = np.nanmedian(rho)
        rho = np.where(good, rho / sc, 1.0)
        t = t / sc                       # 깊이 축척을 평균 깊이 ~1 에 맞춘다
        X = x_rays(x, K) / rho[:, None]
        poses = []
        for k, ok_k in enumerate(obs):
            if k == k0:
                poses.append((R, t)); continue
            v = np.isfinite(ok_k[:, 0])
            if v.sum() < 8:
                poses.append((np.eye(3), np.zeros(3))); continue
            okp, rv, tv, _ = cv2.solvePnPRansac(X[v], ok_k[v], K, None, reprojectionError=2.0,
                                                 flags=cv2.SOLVEPNP_ITERATIVE)
            poses.append((_rod(rv) if okp else np.eye(3), tv.ravel() if okp else np.zeros(3)))
        out.append((np.clip(rho, 0.05, 20), poses))
    return out


def _repair(x, obs, K, r):
    """번들 조정 결과 r 에서 자세가 어긋난 프레임(재투영 중앙값 > 2 px)을 수렴한 점으로 PnP 해 다시 넣고 재조정.
    그래도 어긋나면 그 프레임을 뺀다. 반환 (r, 쓴 프레임 번호)."""
    rho, Rs, ts, bi = r
    keep = list(range(len(obs)))
    bad = [k for k, m in enumerate(bi["frame_med"]) if m > 2.0]
    if not bad:
        return r, keep
    X = x_rays(x, K) / rho[:, None]
    Rs, ts = list(Rs), list(ts)
    for k in bad:
        v = np.isfinite(obs[k][:, 0])
        ok, rv, tv, _ = cv2.solvePnPRansac(X[v], obs[k][v], K, None, reprojectionError=2.0, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            Rs[k], ts[k] = _rod(rv), tv.ravel()
    r = bundle(x, obs, K, rho0=rho, poses0=list(zip(Rs, ts)))
    bad = [k for k, m in enumerate(r[3]["frame_med"]) if m > 2.0]
    if bad and len(bad) < len(obs):
        keep = [k for k in keep if k not in bad]
        r = bundle(x, [obs[k] for k in keep], K, rho0=r[0], poses0=[(r[1][k], r[2][k]) for k in keep])
    return r, keep


def reconstruct(x, obs, K):
    """초기 자세 후보마다 번들 조정(+어긋난 프레임 수리) -> 쓴 프레임이 많고 재투영 오차가 작은 해."""
    par = plane_parallax(x, obs)
    best, best_key = None, None
    for rho0, poses0 in _init_candidates(x, obs, K, par):
        r, keep = _repair(x, obs, K, bundle(x, obs, K, rho0=rho0, poses0=poses0))
        key = (-len(keep), r[3]["ba_rms"])
        if best is None or key < best_key:
            best, best_key = r, key
            best[3]["dropped_frames"] = len(obs) - len(keep)
    if best is None:
        return None
    # 점 이상치(배경·종이 테두리에 걸린 추적, 가림)를 빼고 다시 푼다
    keep_pts = np.ones(len(x), bool)
    perr = best[3]["point_err"]
    thr = max(3.0 * best[3]["ba_med"], 1.0)
    if (perr > thr).any() and (perr <= thr).sum() >= MIN_TRACKS:
        keep_pts = perr <= thr
        dropped = best[3].get("dropped_frames", 0)
        r = reconstruct_fixed(x[keep_pts], [o[keep_pts] for o in obs], K, best, keep_pts)
        if r is not None:
            best = r
            best[3]["dropped_frames"] = dropped
    best[3]["outlier_pts"] = int((~keep_pts).sum())
    best[3].pop("frame_med", None)
    best[3].pop("point_err", None)
    return best + (keep_pts,)


def reconstruct_fixed(x, obs, K, prev, keep_pts):
    """이전 해(자세, 역깊이)에서 출발해 남은 점으로 다시 번들 조정 (_repair 포함)."""
    rho0 = prev[0][keep_pts]
    F = len(obs)
    if len(prev[1]) != F:          # 프레임을 뺀 해였으면 처음부터
        return None
    r, keep = _repair(x, obs, K, bundle(x, obs, K, rho0=rho0, poses0=list(zip(prev[1], prev[2]))))
    if len(keep) < F:
        r[3]["dropped_frames"] = F - len(keep)
    return r


def x_rays(x, K):
    return np.stack([(x[:, 0] - K[0, 2]) / K[0, 0], (x[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(x))], 1)


# ---------------------------------------------------------------- 4. 깊이 곡면 (쌍삼차 B-스플라인)

def _bspline_basis(t, n):
    """t in [0, 1] -> 조절점 n 개 균일 3차 B-스플라인의 (첫 조절점 번호, 가중치 4개)."""
    s = np.clip(t, 0, 1) * (n - 3)
    i = np.minimum(np.floor(s).astype(int), n - 4)
    u = s - i
    B = np.stack([(1 - u) ** 3, 3 * u ** 3 - 6 * u ** 2 + 4, -3 * u ** 3 + 3 * u ** 2 + 3 * u + 1, u ** 3], 1) / 6.0
    return i, B


class DepthSurface:
    """이미지 좌표 (x, y) -> 깊이 Z. 상자 box = (x0, y0, x1, y1) 위에 조절점 n×n."""

    def __init__(self, box, n=SPLINE_N):
        self.box, self.n = box, n
        self.c = None

    def _design(self, x, y):
        x0, y0, x1, y1 = self.box
        ix, Bx = _bspline_basis((x - x0) / (x1 - x0), self.n)
        iy, By = _bspline_basis((y - y0) / (y1 - y0), self.n)
        A = np.zeros((len(x), self.n * self.n))
        rows = np.arange(len(x))
        for a in range(4):
            for c in range(4):
                A[rows, (iy + a) * self.n + ix + c] += By[:, a] * Bx[:, c]
        return A

    def _second_ops(self):
        """조절점 격자에서 2차 미분(z_xx, z_yy, z_xy) 을 내는 행렬. 균일 B-스플라인이라
        조절점에서의 2차 미분은 조절점 값의 2차 차분과 비례한다."""
        n = self.n
        N = n * n
        xx, yy, xy = [], [], []
        for j in range(n):
            for i in range(1, n - 1):
                r = np.zeros(N); r[j * n + i - 1], r[j * n + i], r[j * n + i + 1] = 1, -2, 1; xx.append(r)
        for j in range(1, n - 1):
            for i in range(n):
                r = np.zeros(N); r[(j - 1) * n + i], r[j * n + i], r[(j + 1) * n + i] = 1, -2, 1; yy.append(r)
        for j in range(1, n - 1):
            for i in range(1, n - 1):
                r = np.zeros(N)
                r[(j - 1) * n + i - 1] += 0.25; r[(j - 1) * n + i + 1] -= 0.25
                r[(j + 1) * n + i - 1] -= 0.25; r[(j + 1) * n + i + 1] += 0.25
                xy.append(r)
        return np.array(xx), np.array(yy), np.array(xy)

    def _developable_rows(self, Dxx, Dyy, Dxy):
        """가우스 곡률 K = z_xx·z_yy − z_xy² 을 0 으로 끄는 벌점 행.

        DEVELOP_MODE == "ruling": 현재 곡면에서 '주곡률이 작은 방향' 을 찾아 그 방향 곡률을 0 으로
            끈다. 가행곡면은 한 방향 곡률이 0 이므로 이것이 K=0 의 충분조건이다. 강하다.
        DEVELOP_MODE == "gauss" : K 자체를 현재 값 주변에서 선형화해 끈다. 부드럽다.
        """
        a = Dxx @ self.c; b = Dxy @ self.c; d = Dyy @ self.c
        m = min(len(a), len(b), len(d))
        a, b, d = a[:m], b[:m], d[:m]
        if DEVELOP_MODE == "gauss":
            sc = (np.mean(np.abs(a)) + np.mean(np.abs(d)) + 1e-12) ** 2
            rows = (d[:, None] * Dxx[:m] + a[:, None] * Dyy[:m] - 2 * b[:, None] * Dxy[:m]) / sc
            return rows
        tr = (a + d) / 2.0
        disc = np.sqrt(((a - d) / 2.0) ** 2 + b ** 2)
        l1, l2 = tr + disc, tr - disc                     # 고유값 두 개
        use1 = np.abs(l1) <= np.abs(l2)                   # 절댓값이 작은 쪽 = 곡률 0 인 방향
        lam = np.where(use1, l1, l2)
        # (H - lam I) v = 0 인 단위 고유벡터
        vx = np.where(np.abs(b) > 1e-12, b, 1.0)
        vy = np.where(np.abs(b) > 1e-12, lam - a, 0.0)
        nv = np.sqrt(vx ** 2 + vy ** 2) + 1e-12
        vx, vy = vx / nv, vy / nv
        return vx[:, None] ** 2 * Dxx[:m] + 2 * vx[:, None] * vy[:, None] * Dxy[:m] + vy[:, None] ** 2 * Dyy[:m]

    def fit(self, x, y, z, smooth=SPLINE_SMOOTH, rounds=4):
        n = self.n
        A = self._design(x, y)
        D = []
        for j in range(n):            # 2차 차분 (가로, 세로)
            for i in range(1, n - 1):
                r = np.zeros(n * n); r[j * n + i - 1], r[j * n + i], r[j * n + i + 1] = 1, -2, 1; D.append(r)
                r = np.zeros(n * n); r[(i - 1) * n + j], r[i * n + j], r[(i + 1) * n + j] = 1, -2, 1; D.append(r)
        D = np.array(D)
        Dxx, Dyy, Dxy = self._second_ops() if DEVELOPABLE else (None, None, None)
        wgt = np.ones(len(z))
        lam = smooth * len(z) / D.shape[0]
        dev = None
        for it in range(rounds):
            Aw = A * wgt[:, None]
            M = Aw.T @ A + lam * D.T @ D + 1e-9 * np.eye(n * n)
            if DEVELOPABLE and it > 0:                     # 첫 회차는 그냥 맞추고 둘째부터 곡률을 본다
                dev = self._developable_rows(Dxx, Dyy, Dxy)
                M = M + DEVELOP_W * len(z) / max(1, dev.shape[0]) * (dev.T @ dev)
            self.c = np.linalg.solve(M, Aw.T @ z)
            r = A @ self.c - z
            s = 1.4826 * np.median(np.abs(r)) + 1e-9
            wgt = np.where(np.abs(r) < 2.5 * s, 1.0, 2.5 * s / np.abs(r))
        self.resid = float(1.4826 * np.median(np.abs(A @ self.c - z)))
        self.inlier = wgt >= 1.0
        return self

    def __call__(self, x, y):
        return self._design(np.ravel(x), np.ravel(y)) @ self.c


# ---------------------------------------------------------------- 5. 등거리 펼치기

def _mesh_edges(gr, gc):
    idx = np.arange(gr * gc).reshape(gr, gc)
    e = [np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1),
         np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], 1),
         np.stack([idx[:-1, :-1].ravel(), idx[1:, 1:].ravel()], 1),
         np.stack([idx[:-1, 1:].ravel(), idx[1:, :-1].ravel()], 1)]
    return np.concatenate(e)


def flatten(P, gr, gc, iters=30):
    """3차원 격자 마디 P (gr*gc, 3) 를 이웃 거리(가로·세로·대각선)를 지키며 평면에 펼친다."""
    E = _mesh_edges(gr, gc)
    L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    q = (P - c) @ Vt[:2].T                                   # 맞춤 평면에 투영 (초기값)
    g = q.reshape(gr, gc, 2)                                 # 거울상이면 뒤집는다 (격자의 가로×세로 방향이 오른손)
    a, b = g[0, -1] - g[0, 0], g[-1, 0] - g[0, 0]
    if a[0] * b[1] - a[1] * b[0] < 0:
        q[:, 1] = -q[:, 1]
    n = len(P)
    for _ in range(iters):
        d = q[E[:, 0]] - q[E[:, 1]]
        ln = np.linalg.norm(d, axis=1) + 1e-12
        r = ln - L
        u = d / ln[:, None]
        J = np.zeros((len(E), 2 * n))
        rows = np.arange(len(E))
        for a in range(2):
            J[rows, 2 * E[:, 0] + a] = u[:, a]
            J[rows, 2 * E[:, 1] + a] = -u[:, a]
        JTJ = J.T @ J + 1e-6 * np.eye(2 * n)
        dq = -np.linalg.solve(JTJ, J.T @ r)
        q = q + dq.reshape(n, 2)
        if np.abs(dq).max() < 1e-4 * np.abs(L).mean():
            break
    d = q[E[:, 0]] - q[E[:, 1]]
    strain = float(np.median(np.abs(np.linalg.norm(d, axis=1) - L) / L))
    return q, strain


# ---------------------------------------------------------------- 6. 지도 만들기

def _bilinear(quad, s, t):
    tl, tr, br, bl = [np.asarray(p, np.float64) for p in quad]
    s, t = s[..., None], t[..., None]
    return (1 - s) * (1 - t) * tl + s * (1 - t) * tr + s * t * br + (1 - s) * t * bl


def mesh_maps(img_pts, flat_pts, gr, gc, out_w, out_h):
    """평면 좌표(출력 픽셀) flat_pts 와 원본 좌표 img_pts 가 짝인 격자를 삼각형마다 뒤집어 remap 지도를 만든다."""
    mx = np.full((out_h, out_w), -1, np.float32)
    my = np.full((out_h, out_w), -1, np.float32)
    idx = np.arange(gr * gc).reshape(gr, gc)
    tris = np.concatenate([np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:]], -1).reshape(-1, 3),
                           np.stack([idx[:-1, :-1], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 3)])
    for tri in tris:
        F = flat_pts[tri]; I = img_pts[tri]
        x0, y0 = np.floor(F.min(0)).astype(int); x1, y1 = np.ceil(F.max(0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, out_w - 1), min(y1, out_h - 1)
        if x1 < x0 or y1 < y0:
            continue
        T = np.array([[F[1, 0] - F[0, 0], F[2, 0] - F[0, 0]], [F[1, 1] - F[0, 1], F[2, 1] - F[0, 1]]])
        det = np.linalg.det(T)
        if abs(det) < 1e-9:
            continue
        Ti = np.linalg.inv(T)
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        dx, dy = xx - F[0, 0], yy - F[0, 1]
        l1 = Ti[0, 0] * dx + Ti[0, 1] * dy
        l2 = Ti[1, 0] * dx + Ti[1, 1] * dy
        inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l1 + l2 <= 1 + 1e-6)
        if not inside.any():
            continue
        px = I[0, 0] + l1 * (I[1, 0] - I[0, 0]) + l2 * (I[2, 0] - I[0, 0])
        py = I[0, 1] + l1 * (I[1, 1] - I[0, 1]) + l2 * (I[2, 1] - I[0, 1])
        mx[yy[inside], xx[inside]] = px[inside]
        my[yy[inside], xx[inside]] = py[inside]
    return mx, my


def _quad_mask(shape, quad, shrink=0.015):
    q = np.asarray(quad, np.float64)
    c = q.mean(0)
    q = c + (q - c) * (1 - shrink)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 255)
    return m


WORK_SIDE = 1200       # 추적·번들 조정은 긴 변 1200 px 에서 하고, 지도는 원본 해상도로 만든다
GATE_BA_RMS = 0.6      # 재투영 오차 (작업 해상도 px)
GATE_CORNER = 0.02     # 펼친 네 꼭짓점이 직사각형에서 벗어난 정도 (출력 높이 비율)
GATE_STRAIN = 0.01


def multiview_dewarp(frames, ref, quad, focal=None, out_height=None, return_maps=False, mesh=MESH, pad=0.06,
                     work_side=WORK_SIDE):
    """frames: BGR 프레임 목록 (같은 크기), ref: 기준 프레임 번호, quad: 기준 프레임에서 종이 네 꼭짓점 (tl, tr, br, bl).

    반환 (out, info[, (mx, my)]). 깊이를 잴 수 없으면 out = None 이고 info["reason"] 에 까닭을 적는다.
    focal 은 원본 해상도 px. info["ok"] 는 품질 관문(재투영, 꼭짓점, 늘어남)을 모두 통과했는가.
    """
    img = frames[ref]
    sc = min(1.0, work_side / max(img.shape[:2]))
    quad_full = np.asarray(quad, np.float64)
    if sc < 1.0:
        frames = [cv2.resize(f, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) for f in frames]
        quad = quad_full * sc
        focal = None if focal is None else focal * sc
    shape = frames[ref].shape
    K = intrinsics(shape, focal)
    info = {"frames": len(frames), "work_scale": round(sc, 4)}
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f for f in frames]
    others = [g for i, g in enumerate(gray) if i != ref]
    x, obs = track(gray[ref], others, _quad_mask(shape, quad))
    info["tracks"] = len(x)
    if len(x) < MIN_TRACKS:
        info["reason"] = "too few tracks"
        return (None, info, None) if return_maps else (None, info)
    par = plane_parallax(x, obs)
    info["parallax"] = round(max(par), 3) if par else 0.0
    if not par or max(par) < MIN_PARALLAX:
        info["reason"] = "no parallax (camera barely moved)"
        return (None, info, None) if return_maps else (None, info)
    # 시차가 큰 프레임을 우선 (최대 6장)
    order = np.argsort(par)[::-1][:6]
    obs = [obs[i] for i in order if par[i] >= 0.5 * MIN_PARALLAX]
    keep = np.sum([np.isfinite(o[:, 0]) for o in obs], 0) >= 1
    x, obs = x[keep], [o[keep] for o in obs]
    best = reconstruct(x, obs, K)
    if best is None:
        info["reason"] = "pose init failed"
        return (None, info, None) if return_maps else (None, info)
    rho, Rs, ts, bi, keep_pts = best
    x = x[keep_pts]
    info.update(bi)
    Z = 1.0 / rho
    # 재투영이 나쁜 점은 곡면 맞춤에서 뺀다
    surf = DepthSurface((quad_box := _box(quad, shape)))
    surf.fit(x[:, 0], x[:, 1], Z)
    info["depth_resid"] = round(surf.resid, 5)
    # 격자: 꼭짓점 사각형 (+ 여백) 위 쌍선형 격자
    W0 = 0.5 * (np.linalg.norm(np.subtract(quad[1], quad[0])) + np.linalg.norm(np.subtract(quad[2], quad[3])))
    H0 = 0.5 * (np.linalg.norm(np.subtract(quad[3], quad[0])) + np.linalg.norm(np.subtract(quad[2], quad[1])))
    if W0 >= H0:
        gc, gr = mesh, max(6, int(round(mesh * H0 / W0)))
    else:
        gr, gc = mesh, max(6, int(round(mesh * W0 / H0)))
    s, t = np.meshgrid(np.linspace(-pad, 1 + pad, gc), np.linspace(-pad, 1 + pad, gr))
    ip = _bilinear(quad, s, t).reshape(-1, 2)
    zz = surf(ip[:, 0], ip[:, 1])
    P = np.stack([(ip[:, 0] - K[0, 2]) / K[0, 0] * zz, (ip[:, 1] - K[1, 2]) / K[1, 1] * zz, zz], 1)
    q, strain = flatten(P, gr, gc)
    info["strain"] = round(strain, 5)
    # 네 꼭짓점의 펼친 위치 -> 직사각형 (닮음 변환)
    qg = q.reshape(gr, gc, 2)

    def at(si, ti):
        fs = (si + pad) / (1 + 2 * pad) * (gc - 1); ft = (ti + pad) / (1 + 2 * pad) * (gr - 1)
        i0, j0 = min(int(fs), gc - 2), min(int(ft), gr - 2)
        a, c = fs - i0, ft - j0
        return ((1 - a) * (1 - c) * qg[j0, i0] + a * (1 - c) * qg[j0, i0 + 1] + a * c * qg[j0 + 1, i0 + 1]
                + (1 - a) * c * qg[j0 + 1, i0])

    corners = np.array([at(0, 0), at(1, 0), at(1, 1), at(0, 1)])
    Wf = 0.5 * (np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3]))
    Hf = 0.5 * (np.linalg.norm(corners[3] - corners[0]) + np.linalg.norm(corners[2] - corners[1]))
    oh = int(out_height or round(H0 / sc))
    ow = int(round(oh * Wf / Hf))
    dst = np.array([[0, 0], [ow - 1, 0], [ow - 1, oh - 1], [0, oh - 1]], np.float64)
    M, _ = cv2.estimateAffinePartial2D(corners.astype(np.float32), dst.astype(np.float32), method=cv2.LMEDS)
    fp = q @ M[:, :2].T + M[:, 2]
    info["aspect"] = round(Wf / Hf, 4)
    info["corner_fit"] = round(float(np.abs(corners @ M[:, :2].T + M[:, 2] - dst).max() / oh), 4)
    mx, my = mesh_maps(ip / sc, fp, gr, gc, ow, oh)
    from .geometry import IMAGE_INTERP
    out = cv2.remap(img, mx, my, IMAGE_INTERP, borderMode=cv2.BORDER_REPLICATE)
    info["ok"] = bool(info["ba_rms"] < GATE_BA_RMS and info["corner_fit"] < GATE_CORNER and info["strain"] < GATE_STRAIN)
    info["reason"] = "ok" if info["ok"] else "quality gate"
    return (out, info, (mx, my)) if return_maps else (out, info)


def _box(quad, shape):
    q = np.asarray(quad, np.float64)
    h, w = shape[:2]
    x0, y0 = q.min(0); x1, y1 = q.max(0)
    mx, my = 0.05 * (x1 - x0), 0.05 * (y1 - y0)
    return (max(x0 - mx, 0), max(y0 - my, 0), min(x1 + mx, w - 1), min(y1 + my, h - 1))
