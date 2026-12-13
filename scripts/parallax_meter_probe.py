"""(질문 26) 실시간 시차 계기(parallax meter) 의 판정 규칙을 물리적으로 올바른 두 장으로 검증한다.

왜 필요한가 — `plane_parallax` 는 "평면 호모그래피를 뺀 뒤 남는 잔차" 다. 평면은 카메라가 움직여도
잔차가 0 이다. 그래서 0 이 나오는 이유가 둘이다.

  (a) 카메라가 거의 안 움직였다      -> 흐름 자체가 0
  (b) 종이가 평평하다 (휨이 없다)   -> 흐름은 있는데 종이 안 잔차만 0

L5(시차) 로 얻는 것은 종이의 휨이므로 (b) 는 실패가 아니라 "쓸 게 없다" 다. 앱은 이 둘을 구분해야 한다.
그래서 계기는 두 값을 함께 본다.

  flow  : 추적점이 화면에서 움직인 거리의 중앙값 (px)  -> 카메라가 움직였는가
  paper : 종이 영역의 평면 시차 잔차 (px)             -> 휨이 있는가

장면: 텍스처 배경(평면) 앞에 페이지(높이장 z = A·sin(πu)·sin(πv), 가장자리 0) 을 두고 두 카메라
위치에서 스플랫팅으로 찍는다. 배경도 세계 좌표 텍스처라 카메라가 움직이면 같이 움직인다.

  PYTHONPATH=. .venv/bin/python scripts/parallax_meter_probe.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docscan.multiview import track, plane_parallax, _quad_mask   # noqa: E402
from docscan.preprocess import resize_max                          # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from make_synth_bookwarp import render_page                        # noqa: E402

PAGE_W, PAGE_H = 210.0, 297.0
PAGE_Z = 480.0                   # 페이지 앞면까지 거리 (mm)
BG_Z = PAGE_Z - 22.0             # 배경은 종이 뒤 22mm
BG_HALF = 420.0                  # 배경 평면의 반폭 (mm)
RW, RH = 1200, 1500              # 렌더 크기
F = 1.2 * RW                     # MultiView.FOCAL 과 같은 가정
K = np.array([[F, 0, (RW - 1) / 2.0], [0, F, (RH - 1) / 2.0], [0, 0, 1.0]])


def pose(rx_deg: float, ty_mm: float):
    a = np.radians(rx_deg)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return R, np.array([ty_mm, 0.0, 0.0])


def project(P, R, t):
    Xc = (R @ P.T).T + t
    z = Xc[:, 2]
    s = np.maximum(z, 1e-6)
    uv = np.stack([(Xc[:, 0] * F) / s + K[0, 2], (Xc[:, 1] * F) / s + K[1, 2]], 1)
    ok = (z > 1e-6) & (uv[:, 0] >= 0) & (uv[:, 0] < RW) & (uv[:, 1] >= 0) & (uv[:, 1] < RH)
    return uv, ok


def splat(img, zbuf, uv, colors, z):
    order = np.argsort(-z)                      # 먼 것부터 -> 나중(가까운) 것이 덮어쓴다
    u = np.round(uv[order, 0]).astype(np.int32)
    v = np.round(uv[order, 1]).astype(np.int32)
    m = (u >= 0) & (u < RW) & (v >= 0) & (v < RH)
    img[v[m], u[m]] = colors[order][m]


def render(amp_mm: float, ty_mm: float, seed: int = 3, lift: float = 0.0, occl: float = 0.0):
    """한 장 렌더. 반환 (BGR, 종이 꼭짓점 4x2)."""
    rng = np.random.default_rng(seed)
    R, t = pose(0.0, ty_mm)

    # --- 배경: 세계 좌표 텍스처 (평면 z=BG_Z)
    tex = rng.integers(20, 60, (900, 900, 3), np.uint8)
    for _ in range(500):
        cx, cy = rng.integers(0, 900, 2)
        cv2.circle(tex, (int(cx), int(cy)), int(rng.integers(5, 18)),
                   tuple(int(c) for c in rng.integers(70, 240, 3)), -1)
    bg = np.zeros((RH, RW, 3), np.uint8)
    zbuf = np.full((RH, RW), 1e9)
    # 배경은 평면이므로 스플랫팅하지 말고 호모그래피로 정확히 찍는다 — 구멍이 생기면 뒤에서 inpaint 가
    # 흰색으로 채워 버려서 종이와 배경의 대비가 사라진다(검출 벤치마크가 무너진다).
    A = np.array([[2 * BG_HALF / (tex.shape[1] - 1), 0, -BG_HALF],
                  [0, 2 * BG_HALF / (tex.shape[0] - 1), -BG_HALF],
                  [0, 0, 1.0]])
    Hb = K @ np.column_stack([R[:, 0], R[:, 1], R[:, 2] * BG_Z + t]) @ A
    bg = cv2.warpPerspective(tex, Hb, (RW, RH), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    zbuf[:] = BG_Z

    # --- 종이: 높이장
    page = render_page(seed)
    page = cv2.resize(page, (700, int(700 * page.shape[0] / page.shape[1])), interpolation=cv2.INTER_AREA)
    ph, pw = page.shape[:2]
    nu, nv = 900, 1270
    uu, vv = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
    # lift: 모서리 한 군데를 들어 올린다(개가 접힌 귀퉁이). 실루엣이 곡선이 되는 경우다.
    corner = np.exp(-(((uu - 0.97) ** 2 + (vv - 0.03) ** 2) / 0.02))
    Z = PAGE_Z + amp_mm * np.sin(np.pi * uu) * np.sin(np.pi * vv) + lift * corner
    Pp = np.stack([(uu.ravel() - 0.5) * PAGE_W, (vv.ravel() - 0.5) * PAGE_H, Z.ravel()], 1)
    uvp, okp = project(Pp, R, t)
    cols = page[(vv.ravel() * (ph - 1)).astype(int), (uu.ravel() * (pw - 1)).astype(int)]
    splat(bg, zbuf, uvp[okp], cols[okp], Pp[okp, 2])

    # 구멍 메우기
    holes = (cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY) == 0).astype(np.uint8)
    if holes.any():
        holes = cv2.dilate(holes, np.ones((2, 2), np.uint8))
        bg = cv2.inpaint(bg, holes, 2, cv2.INPAINT_TELEA)

    cq, _ = project(np.array([[-PAGE_W / 2, -PAGE_H / 2, PAGE_Z], [PAGE_W / 2, -PAGE_H / 2, PAGE_Z + lift],
                              [PAGE_W / 2, PAGE_H / 2, PAGE_Z], [-PAGE_W / 2, PAGE_H / 2, PAGE_Z]]), R, t)
    # occl: 종이의 오른쪽 변 일부를 손/사물로 가린다 — 아모달 완성을 시험하는 경우
    if occl > 0:
        x0, x1 = cq[:, 0].min(), cq[:, 0].max()
        y0, y1 = cq[:, 1].min(), cq[:, 1].max()
        cv2.rectangle(bg, (int(x1 - occl * (x1 - x0)), int(y0 + 0.05 * (y1 - y0))),
                      (int(x1) + 12, int(y0 + (0.05 + occl * 1.2) * (y1 - y0))), (28, 22, 18), -1)
    return bg, cq


def meter(f1, f2, quad):
    """앱이 할 계산: 흐름(px) 과 종이 안 평면 시차 잔차(px)."""
    g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
    inside = _quad_mask(g1.shape, quad, shrink=0.03)
    out = {}
    x, obs = track(g1, [g2], inside)
    if len(obs) and len(x):
        d = np.linalg.norm(obs[0] - x, axis=1)
        d = d[np.isfinite(d)]
        out["flow"] = round(float(np.median(d)), 2) if d.size else 0.0
        par = plane_parallax(x, obs)
        out["paper"] = round(float(max(par)), 2)
    else:
        out["flow"] = out["paper"] = 0.0
    out["tracks"] = int(len(x))
    return out


# 임계값은 MultiView 의 관문과 맞춘다: MIN_PARALLAX = 0.5 px (그보다 작으면 파이프라인이 거부한다)
T_MOVE = 2.0        # 흐름이 이보다 작으면 카메라가 거의 안 움직인 것
T_FLAT = 12.0       # 이만큼 움직였는데도 종이 잔차가 없으면 평평한 문서


def judge(flow: float, paper: float) -> str:
    if flow < T_MOVE:
        return "카메라가 거의 안 움직임 — 옆으로 5~10cm 옮기세요"
    if paper >= 0.5:
        return "시차(휨) 충분 — L5 가능"
    if flow < T_FLAT:
        return "조금 더 움직이세요 — 아직 시차가 부족합니다"
    return "움직였지만 문서가 평평함 — L5 로 얻을 게 없음 (L1/L2 로 충분)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, ".tmp", "parallax_meter.json"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    cases = [
        ("평평 + 이동 0mm",            0.0, 0.0),
        ("평평 + 이동 8mm",            0.0, 8.0),
        ("휨 12mm + 이동 0mm",        12.0, 0.0),
        ("휨 12mm + 이동 8mm",        12.0, 8.0),
        ("휨 12mm + 이동 3mm",        12.0, 3.0),
        ("휨 30mm + 이동 8mm",        30.0, 8.0),
    ]
    rows = []
    for name, amp, ty in cases:
        f1, q = render(amp, 0.0)
        f2, _ = render(amp, ty)
        m = meter(f1, f2, q)
        j = judge(m["flow"], m["paper"])
        rows.append({"case": name, "amp_mm": amp, "ty_mm": ty, **m, "judge": j})
        print(f"{name:24s} flow={m['flow']:7.2f}px paper={m['paper']:6.2f}px ({m['tracks']:4d}점) -> {j}",
              flush=True)
        cv2.imwrite(os.path.join(ROOT, ".tmp", f"pm_{len(rows)}.png"), f1)
        cv2.imwrite(os.path.join(ROOT, ".tmp", f"pm_{len(rows)}_b.png"), f2)

    json.dump(rows, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("\n기대: 이동 0 -> flow 0 / 평평+이동 -> flow>0, paper 0 / 휨+이동 -> 둘 다 >0")


if __name__ == "__main__":
    main()
