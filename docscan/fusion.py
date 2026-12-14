"""(15차) 조합 정합: 글자 줄과 종이 실루엣(위/아래 외곽선)을 한 변위장으로 합친다.

지금까지 Level 4 는 글자 줄과 종이 외곽선을 같은 무게의 '곧아야 할 선' 으로 한 곡면에 맞췄다
(dewarp.dewarp_surface). 그러면 두 증거가 말하는 것이 다를 때(마스크 오차, 접힌 모서리, 외곽만 남은 여백)
수가 많은 쪽이 이긴다. 이 모듈은 설계문서의 권장안을 구현한다:

    f = argmin  Σ_e  w_e ‖f - f_e‖²  +  λ ‖∇²f‖² ,   w_e = 1/σ_e²

  * σ_e 는 그 증거가 다른 증거로 설명되는 정도(교차검증 잔차)다. 글자 줄은 자기만으로 맞춘 곡면의
    교차검증 오차, 외곽선은 글자 줄 곡면이 그 외곽선을 얼마나 설명하는지로 잰다.
  * ‖∇²f‖² 는 격자 점이 없는 여백에서 곡면가 크게 휘는 것을 막는다(외삽 안정화).
  * 두 증거가 2px(p95) 이상 어긋나면 그 외곽선은 '다른 것을 말하는 것' 으로 보고 빼고, 오차가 작은 쪽만 쓴다.

후보(조합)는 세 가지이고, 보지 않은 글자 줄의 오차로 고른다:
    text   글자 줄만 (외곽선 없음)              — 외곽이 없거나 어긋날 때
    plain  글자 줄 + 외곽선, 같은 무게 (기존)   — 둘이 같은 곡면을 말할 때
    fused  글자 줄 + 외곽선, 역분산 무게 + 평활 — 둘이 같은 곡면을 말하지만 잡음이 다를 때
"""
from __future__ import annotations

import cv2
import numpy as np

from .dewarp import _basis, _support, EXTRAP_CAP
from .geometry import IMAGE_INTERP

FUSED_LAMBDA = 2e-3     # λ / 평균 무게 (‖∇²f‖² 항의 배율)
CONFLICT_PX = 8.0       # 외곽선 잔차가 이보다 크고 글자 줄 오차의 4배 넘으면 어긋난 것 (마스크 오차·접힘).
                        # 외곽선은 글자가 없는 여백의 증거이므로, 글자 줄 곡면과 조금 다른 것은 어긋난 것이 아니다.
FUSION_MIN_GAIN = 0.02  # fused 가 text 보다 이 비율 넘게 나아야 채택
FUSION_FORCE = None     # 실험용: "text" | "plain" | "fused" 를 강제한다


def _laplacian_matrix(P: int, Q: int, n: int = 41) -> np.ndarray:
    """M_kl = ∫ ‖∇²φ_k‖ ‖∇²φ_l‖ dudv  (u,v ∈ [-1,1], 단항식 기저). 수치 미분으로 격자 적분."""
    g = np.linspace(-1, 1, n)
    du = g[1] - g[0]
    U, V = np.meshgrid(g, g, indexing="ij")
    idx = [(p, q) for p in range(1, P + 1) for q in range(Q + 1)]
    d2 = []
    for p, q in idx:
        f = U ** p * V ** q
        fuu = np.gradient(np.gradient(f, du, axis=0), du, axis=0)
        fvv = np.gradient(np.gradient(f, du, axis=1), du, axis=1)
        d2.append((fuu + fvv).ravel())
    D = np.array(d2)
    return (D @ D.T) * du * du


def fit_weighted(curves, size, P: int, Q: int, weights, lam: float = 0.0, n_grid: int = 41):
    """y_i = t_j + f(u_i, v_i) 를 점 무게 w_j, 평활 λ 로 맞춘다. 반환 (f 계수, 절편들, keep mask)."""
    L, A = size
    n = len(curves)
    u = np.concatenate([2 * c[0] / L - 1 for c in curves])
    y = np.concatenate([c[1] for c in curves])
    v = 2 * y / A - 1
    lid = np.concatenate([np.full(len(c[0]), j) for j, c in enumerate(curves)])
    w = np.concatenate([np.full(len(c[0]), float(wj)) for c, wj in zip(curves, weights)])
    Phi = _basis(u, v, P, Q)
    E = np.eye(n)[lid]
    Amat = np.hstack([E, Phi])
    D = np.zeros((Amat.shape[1], Amat.shape[1]))
    if lam > 0:
        D[n:, n:] = _laplacian_matrix(P, Q) * (lam * float(np.mean(w)))
    keep = np.ones(len(y), bool)
    coef = None
    for _ in range(3):
        Aw, yw = Amat[keep], y[keep]
        W = w[keep]
        H = Aw.T @ (Aw * W[:, None]) + D
        g = Aw.T @ (W * yw)
        z = np.linalg.solve(H + 1e-9 * np.eye(H.shape[0]), g)
        coef, t = z[n:], z[:n]
        r = y - Amat @ z
        s = 1.4826 * np.median(np.abs(r[keep])) + 1e-6
        keep = np.abs(r) < 2.5 * s + 1.0
        if keep.sum() < len(curves) + 4:
            keep = np.ones(len(y), bool)
            break
    return coef, t, keep, (u, v, y, lid)


def _maps_from_coef(shape, coef, P, Q, lines):
    """fit_weighted 의 계수로 remap 좌표를 만든다 (surface_dewarp_maps 와 같은 고정점·지지 범위·외삽 한도)."""
    h, w = shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    lo, hi, y0, y1 = _support(lines, h, w)
    su = np.concatenate([2 * l[0] / w - 1 for l in lines])
    sv = np.concatenate([2 * l[1] / h - 1 for l in lines])
    gs = _basis(su, sv, P, Q) @ coef
    cap = EXTRAP_CAP * float(np.percentile(gs, 99) - np.percentile(gs, 1))
    Y = ys.copy()
    for _ in range(4):
        vn = (2 * Y / h - 1).ravel()
        g = (_basis((2 * xs / w - 1).ravel(), vn, P, Q) @ coef).reshape(h, w)
        Yc = np.clip(Y, y0, y1)
        r = np.clip(np.round(Yc).astype(int), 0, h - 1)
        xc = np.clip(xs, lo[r], hi[r])
        gc = (_basis((2 * xc / w - 1).ravel(), (2 * Yc / h - 1).ravel(), P, Q) @ coef).reshape(h, w)
        g = gc + np.clip(g - gc, -cap, cap)
        Y = ys + g
    return (xs.astype(np.float32), Y.astype(np.float32)), cap


def _curve_sigma(curve, coef, size, P, Q):
    """곡선 하나가 곡면 f 를 얼마나 따르는가: 절편을 뺀 중앙 |잔차| (px)."""
    L, A = size
    u = 2 * curve[0] / L - 1
    v = 2 * curve[1] / A - 1
    pred = _basis(u, v, P, Q) @ coef
    r = curve[1] - pred
    r = r - np.median(r)
    return float(1.4826 * np.median(np.abs(r)) + 1e-3)


def _cv_err(text, extra, size, P, Q, weights, lam, folds=5, seed=0):
    """보지 않은 글자 줄의 중앙 |잔차| 평균. 학습 = 나머지 글자 줄 + extra."""
    n, nt = len(text) + len(extra), len(text)
    curves = list(text) + list(extra)
    L, A = size
    u = np.concatenate([2 * c[0] / L - 1 for c in curves])
    y = np.concatenate([c[1] for c in curves])
    v = 2 * y / A - 1
    lid = np.concatenate([np.full(len(c[0]), j) for j, c in enumerate(curves)])
    k = min(folds, max(nt, 1))
    fold_of = np.full(n, -1)
    fold_of[:nt] = np.random.default_rng(seed).permutation(nt) % k
    err = []
    for f in range(k):
        tr_lines = np.flatnonzero(fold_of != f)
        if len(tr_lines) < 3 or len(tr_lines) == n:
            continue
        remap = -np.ones(n, int)
        remap[tr_lines] = np.arange(len(tr_lines))
        tr = remap[lid] >= 0
        coef, t, keep, _ = fit_weighted([curves[i] for i in tr_lines], size, P, Q,
                                        [weights[i] for i in tr_lines], lam)
        te = ~tr
        pred = _basis(u[te], v[te], P, Q) @ coef
        res = y[te] - pred
        for j in np.unique(lid[te]):
            m = lid[te] == j
            err.append(np.median(np.abs(res[m] - np.median(res[m]))))
    return float(np.mean(err)) if err else None


def _measure(img, maps, region=None):
    """후보 변위장을 적용한 뒤 글자 줄 직선성을 잰다 (region 이 주어지면 그 안만)."""
    from .preprocess import scan_binarize
    from .dewarp import straightness
    out = cv2.remap(img, maps[0], maps[1], IMAGE_INTERP, borderMode=cv2.BORDER_REPLICATE)
    b = scan_binarize(out)
    if region is not None:
        b = np.where(region > 0, b, 255).astype(np.uint8)
    s = straightness(b)
    return None if s["bow"] is None else (s["bow"], s["residual"])


def choose_fusion(text, outlines, shape, folds=5, seed=0, force=None, img=None, region=None):
    """후보 세 가지를 보지 않은 글자 줄로 비교한다. 반환: (maps, info).

    info: {"method": "text"|"plain"|"fused", "cv": {...}, "sigmas": {...}, "conflict": [...]}
    """
    from .dewarp import fit_surface_cv
    h, w = shape[:2]
    info = {"method": "text", "cv": {}, "n_outlines": len(outlines or [])}
    force = force or FUSION_FORCE
    if not text:
        return None, info
    fy = fit_surface_cv(text, (w, h))
    if fy is None:
        return None, info
    _, (P, Q), e_text, flat_err = fy
    info["model"] = [P, Q]
    info["cv"]["text"] = round(e_text, 3)
    info["flat_err"] = round(flat_err, 3)
    # 외곽선이 다른 증거와 어긋나는지: 모두 넣은 곡면(plain) 에서 각 곡선의 잔차로 잰다.
    # 글자 줄만의 곡면으로 재면 외곽선은 여백(글자가 없는 곳)이라 늘 '어긋난 것' 으로 나온다.
    curves_all = list(text) + list(outlines or [])
    coef_a, _, _, _ = fit_weighted(curves_all, (w, h), P, Q, [1.0] * len(curves_all), 0.0)
    sig_all = np.array([_curve_sigma(c, coef_a, (w, h), P, Q) for c in curves_all])
    s_text = float(np.median(sig_all[:len(text)])) if len(text) else 1.0
    keep_out, conflicts = [], []
    for j, o in enumerate(outlines or []):
        so = float(sig_all[len(text) + j])
        if so > max(CONFLICT_PX, 4.0 * s_text):
            conflicts.append(round(so, 2))
        else:
            keep_out.append((o, so))
    info["sigma_text"] = round(s_text, 3)
    info["conflict"] = conflicts
    info["n_outlines_kept"] = len(keep_out)
    if not keep_out:
        coef, _, _, _ = fit_weighted(text, (w, h), P, Q, [1.0] * len(text), 0.0)
        maps, cap = _maps_from_coef(shape, coef, P, Q, text)
        info.update(method="text", cv_err=round(e_text, 3), extrap_cap=round(cap, 2))
        return maps, info
    curves = list(text) + [o for o, _ in keep_out]
    wts_plain = [1.0] * len(curves)
    wts_fused = [1.0 / max(s, 1e-3) ** 2 for s in sig_all[:len(text)]] + \
                [1.0 / max(s, 1e-3) ** 2 for _, s in keep_out]
    e_plain = _cv_err(text, [o for o, _ in keep_out], (w, h), P, Q, wts_plain, 0.0, folds, seed)
    e_fused = _cv_err(text, [o for o, _ in keep_out], (w, h), P, Q, wts_fused, FUSED_LAMBDA, folds, seed)
    info["cv"].update(plain=None if e_plain is None else round(e_plain, 3),
                      fused=None if e_fused is None else round(e_fused, 3))
    cands = [("text", e_text)]
    if e_plain is not None:
        cands.append(("plain", e_plain))
    if e_fused is not None:
        cands.append(("fused", e_fused))
    best, eb = min(cands, key=lambda t: t[1])
    if force in ("text", "plain", "fused"):
        forced = [c for c in cands if c[0] == force]
        if forced:
            best, eb = forced[0]
    # fused 는 확실히 나을 때만: 평활이 미세한 차이를 만들 수 있으므로.
    if best == "fused" and force is None and eb > (1 - FUSION_MIN_GAIN) * e_text:
        best, eb = min([c for c in cands if c[0] != "fused"], key=lambda t: t[1])
    if best == "fused":
        coef, _, _, _ = fit_weighted(curves, (w, h), P, Q, wts_fused, FUSED_LAMBDA)
    elif best == "plain":
        coef, _, _, _ = fit_weighted(curves, (w, h), P, Q, wts_plain, 0.0)
    else:
        coef, _, _, _ = fit_weighted(text, (w, h), P, Q, [1.0] * len(text), 0.0)
    maps, cap = _maps_from_coef(shape, coef, P, Q, text)
    info.update(method=best, cv_err=round(eb, 3), extrap_cap=round(cap, 2))
    if img is not None and force is None and len(cands) > 1:
        # (15차) 보지 않은 글자 줄 오차는 여백(글자가 없는 곳)의 개선을 보지 못한다. 외곽선은 바로 그 여백의
        # 증거이므로, 후보를 실제로 적용해 본 뒤 글자 줄 직선성(처짐·잔차)이 둘 다 나아질 때만 합친다.
        m_text, _ = _maps_from_coef(shape, fit_weighted(text, (w, h), P, Q, [1.0] * len(text), 0.0)[0], P, Q, text)
        base = _measure(img, m_text, region)
        scored = {"text": base}
        for name, wts, lam in (("plain", wts_plain, 0.0), ("fused", wts_fused, FUSED_LAMBDA)):
            c2, _, _, _ = fit_weighted(curves, (w, h), P, Q, wts, lam)
            m2, _ = _maps_from_coef(shape, c2, P, Q, text)
            scored[name] = _measure(img, m2, region)
        info["measure"] = {k: None if v is None else [round(v[0], 3), round(v[1], 3)] for k, v in scored.items()}
        pick = "text"
        if base is not None:
            for name in ("plain", "fused"):
                v = scored[name]
                if v is None:
                    continue
                if v[0] <= base[0] + 0.02 and v[1] <= base[1] + 0.02 and (v[0] + v[1]) < (base[0] + base[1]) - 0.02:
                    pick = name
        info["method"] = pick
        coef = {"text": fit_weighted(text, (w, h), P, Q, [1.0] * len(text), 0.0)[0],
                "plain": fit_weighted(curves, (w, h), P, Q, wts_plain, 0.0)[0],
                "fused": fit_weighted(curves, (w, h), P, Q, wts_fused, FUSED_LAMBDA)[0]}[pick]
        maps, cap = _maps_from_coef(shape, coef, P, Q, text)
        info.update(extrap_cap=round(cap, 2))
    return maps, info
