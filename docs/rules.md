# 문서 스캐너 규칙 목록 — 이론 · 수식 · 구현

이 문서는 `docscan/` 과 `android/core/` 에 들어 있는 규칙을 전부 한자리에 모은 것이다.
모든 규칙은 **고전 CV(기하·통계)** 이다. 신경망은 채점용 OCR(`rapidocr_onnxruntime`) 하나뿐이고,
이미지를 펴는 데는 쓰이지 않는다.

기호: 이미지 좌표 `(x, y)`, 카메라 내부행렬 `K`, 회전 `R`, 이동 `t`, 역깊이 `ρ`.

---

## 1. 검출 — L0 (빠른 경로)

**이론.** 종이 가장자리는 보통 화면에서 가장 강한 폐곡선이다. 휨이 있어도 **말림은 가장자리에서
0** 이므로(3D 문서 모델의 기본 가정) 바깥 경계는 사각형의 사영으로 남는다.

**수식.**

1. Canny: `I = GaussianBlur(gray, 5×5)`, `E = Canny(I, 50, 150)`
2. `findContours(E, RETR_LIST)` → 면적 상위 `top_n=10`
3. `approxPolyDP(c, ε·P, closed)` with `ε = 0.02`, `P = arcLength(c)`
4. `len(approx) == 4` 인 것만 후보

**구현.** `docscan/detect.py::canny_edges`, `contour_quads`, `detect_level0` (800 px, PC 22 ms)

**측정.** 합성 10장(휨 0~30 mm, 모서리 들어올림 0~45 mm)에서 꼭짓점 오차 **0.29%** (대각선 비),
10/10 성공 — 휨이 커도 오차가 움직이지 않는다. 규칙이 맞다는 뜻.

---

## 2. 후보 평가 — QuadScorer

**이론.** 엣지 지지율만으로는 배경 무늬(대리석, 나뭇결)와 그림자 경계도 통과한다. 문서 경계는
`종이 | 배경` 이라 **안팎 색이 다르고**, 문서 안쪽의 표 테두리는 `종이 | 종이` 라 같다. 그래서 둘을 같이 본다.

**수식.**

- 외곽 지지율 (변 `i`별로 샘플 점 `p`):

      support_i = (1/|P|) · Σ_p [ dist(p) ≤ 3 px ]      (dist = 거리변환 of 255−edges)

- 안팎 색 대비 (Lab, `off=6` px 안쪽 `p_i`/바깥 `p_o`):

      Δ = sqrt( (0.5·ΔL)² + Δa² + Δb² ),   contrast_i = (1/|P|)·Σ_p [ Δ > 8 ]

- 변별 결합 (한 변만 무너져도 떨어지게):

      q = ½·mean_i(q_i) + ½·min_i(q_i)

- 품질과 관문:

      quality = (support + contrast) / 2
      gate = 0.75  (면적 < 10% 면 gate = min(0.97, 0.75 + 0.30·(0.10 − a)/0.10))

**구현.** `docscan/detect.py::QuadScorer`, `gate_for_area`, `score_candidates`

**측정.** 101장 실사진에서 현재 규칙 G = 0.460, 오라클(최선 후보) 0.543 — **규칙 개정의 상한은
+0.1** 이고, 틀린 사진 중 후보에 답이 있는 경우는 10/101 뿐이다. 그래서 규칙보다 **후보 생성** 을
바꿔야 한다.

---

## 3. 사각형 타당성 — validate_quad

**수식.**

    볼록: cross(v_i, v_{i+1}) 부호 일치
    면적: 0.10 ≤ area/(H·W) ≤ 0.98
    내각: 25° ≤ θ_i ≤ 155°
    마주보는 변 비율: max(r1, r2) ≤ 3.0,  r1 = max(top,bottom)/min(top,bottom)

**구현.** `docscan/geometry.py::validate_quad`

---

## 4. L1 — 원근 보정

**이론.** 종이가 평면일 때 종이 위의 점과 이미지 점은 호모그래피로 대응한다.

**수식.**

    [u, v, 1]ᵀ ∼ H · [x, y, 1]ᵀ,  H = getPerspectiveTransform(quad, dst)
    출력 크기: dst = (0,0), (W−1,0), (W−1,H−1), (0,H−1)

**구현.** `docscan/geometry.py::warp`, `output_size`

---

## 5. L2 — 외곽 곡률

**이론.** 펴진 좌표에서 종이의 **위/아래 실루엣** 은 본래 직선이다. 휘어 있다면 그 만큼 다시 펴야 한다.

**수식.** 열마다 위(아래)에서 처음(마지막) 종이 픽셀 `(x, y)` 를 모아

    y(x) = polyfit(x, y, deg=4)   (잔차 2.5·MAD 밖은 버리고 다시 맞춤)

**구현.** `docscan/dewarp.py::paper_outlines`, `pipeline.py::_outline_step`, `_outline_ok`

---

## 6. L3 — 경계 보정

**이론.** 경계는 국소적으로만 휘므로 전역 다항식보다 **매듭(hinge) 기저** 가 맞다. 차수는
교차검증으로 고른다.

**수식.**

    y(t) = β₀ + Σ_j β_j · max(0, t − κ_j)     (κ_j: 매듭)
    차수 선택: 5-겹 CV 오차가 최소인 p (p ≤ 8)

**구현.** `docscan/boundary.py::_hinge_basis`, `_poly_cv_fit`, `boundary_maps`

---

## 7. L4 — 글줄 기반 2D 곡면

**이론.** 글줄은 인쇄 시 직선이었다. 휘어 보이는 글줄을 다시 직선으로 만드는 변위장을 추정한다.

**수식.**

1. 글줄 추출: 이진화 → 가로 방향 닫기(`kx = max(9, w/35)`) → 연결요소 → 열별 중심 `(xs, ys)`
2. 줄별 피팅: `y = poly(x, deg)`, 이상치는 `|r| < 2.5·1.4826·MAD + 1` 안만 사용
3. 변위장: 줄 `i`의 목표(평균 y)와의 차 `δ_i(x) = y_i(x) − ȳ_i`, 세로 방향 선형 보간

      delta(x, y) = interp(y; ȳ_i → δ_i(x))

4. 2D 곡면: `(u, v) → y` 를 `Σ β_pq u^p v^q` 로 맞추고, **교차검증** 으로 `(P, Q)` 선택
5. 적용: `map_y = y + delta(x, y)`, `remap`

**구현.** `docscan/dewarp.py::text_lines`, `fit_line_poly`, `displacement_field`, `fit_surface_cv`,
`dewarp_surface` / Kotlin `Dewarp.kt`

**측정.** L5 출력에 이걸 한 번 더 얹으면 글줄 곧기(bow) **0.4445 → 0.2003 (−55%)**.

---

## 8. L5 — 다중 뷰 시차 (3D 재구성)

**이론.** 한 장만으로는 깊이를 알 수 없다. 카메라가 움직이면 같은 점이 다른 곳에 보이고, 그 차이
(시차)에서 깊이를 잡는다. 종이는 **늘어나지 않으므로(등거리)** 3D 격자를 평면에 펼 수 있다.

### 8.1 추적 (KLT)

    I(x, t) ≈ I(x + d, t+1)  →  광류 d (pyramidal LK, 25×25 창, 4 단)
    전방·후방 추적 차이 < 0.7 px 인 점만 사용 (FB 체크)

`docscan/multiview.py::track` (최대 900 점)

### 8.2 평면 시차 (깊이를 잴 수 있는가)

각 프레임에 최소제곱 호모그래피 `H` 를 맞추고 남는 잔차:

    r_i = ‖ H·x_i − o_i ‖,   parallax_k = percentile_90(r)

`parallax_k < 0.5 px` 이면 "no parallax" 로 거부.

`docscan/multiview.py::plane_parallax`

### 8.3 번들 조정 (BA)

점 `i`의 3D 위치는 역깊이로 `X_i = b_i / ρ_i`, `b_i = K⁻¹[x_i, 1]`.

    투영:  π(R, t, X) = [ f·X/Z + cx ,  f·Y/Z + cy ]
    잔차:  r_ik = π(R_k, t_k, b_i/ρ_i) − o_ik
    비용:  Σ_ik Huber(‖r_ik‖) + ½·(10³·(mean(ρ) − 1))²        (스케일 고정)

    Huber(e) = ½e²            (e < 1 px)
             = e − ½          (e ≥ 1 px)

    정규방정식: (JᵀJ + λ·diag(JᵀJ)) δ = −Jᵀr    (Levenberg–Marquardt, λ 1e-2 시작)
    점 변수는 Schur 보수로 소거 — (6F × 6F) 계만 푼다.

`docscan/multiview.py::bundle` (Kotlin `MultiView.bundle`, BA_ITERS=150)

### 8.4 깊이 곡면 (B-spline)

    Z(x, y) = Σ_{a,b} c_ab · B_a(x) · B_b(y)     (조절점 7×7, 균일 3차)

    min_c  Σ_i w_i·(Z(x_i, y_i) − Z_i)²  +  λ·‖D²c‖²      (D²: 2차 차분 = 평활)
    가중치 w_i = 1 (|r| < 2.5·1.4826·MAD), 밖은 2.5·MAD/|r|  (로버스트 재가중)

`docscan/multiview.py::DepthSurface.fit`

### 8.5 등거리 펼치기 (isometry)

종이는 늘어나지 않으므로 3D 격자의 변 길이를 보존하며 평면에 펼친다.

    min_q  Σ_e ( ‖q_a − q_b‖ − L_e )² ,   L_e = ‖P_a − P_b‖ (3D 변 길이)

가우스-뉴턴으로 풀고, 남는 변형률을 `strain = median(|ΔL|/L)` 로 잰다.

`docscan/multiview.py::flatten` (MESH=24, 30 회)

### 8.6 지도와 관문

    remap: out(p) = img( map(p) )      (map = 평면 격자 → 원본 좌표, 쌍선형)

    채택: ba_rms < 0.6 px  and  corner_fit < 0.02  and  strain < 0.01

`docscan/multiview.py::multiview_dewarp`

**측정.** 두 장(65쌍)으로는 시차 0 이 60%, 관문 통과 0. 손을 움직인 5~9장은 통과할 수 있다.

---

## 9. 채점

    T = max(0, 1 − CER)                    글자 (OCR)
    S = MS-SSIM(정렬 뒤)                    모양
    G = max(0, 1 − d / (0.02·diag))         기하 (꼭짓점 대응)

    score = 100 · (40T + 35S + 25G) / 100

`docscan/scoring.py` — 정렬은 SIFT + 닮은변환(RANSAC 3.0)

---

## 10. 앱 쪽 규칙 (실시간)

### 10.1 시차 계기

    flow  = median_i ‖ o_i − x_i ‖          (추적점이 화면에서 움직인 거리)
    paper = percentile_90( ‖ H·x_i − o_i ‖ ) (종이 영역의 평면 시차 잔차)

    flow < 2        → "카메라가 거의 안 움직임 — 옆으로 5~10 cm"
    paper ≥ 0.5     → "시차(휨) 충분"
    flow < 12       → "조금 더 움직이기"
    그 외           → "문서가 평평함 — L5 로 얻을 게 없음"

`LiveScanActivity.measureParallax`, `plain/CameraController.meter`

### 10.2 선명도 (프레임 선별)

    sharp = sqrt( mean(L²) − mean(L)² ),   L = Laplacian(resize(gray, 240×180))

프레임은 `sharp ≥ 0.5·max` 인 것만 남긴다 — **순위로 고르면 시차가 가장 작은 프레임만 남는다.**

`LiveScanActivity.sharpness`, `plain/CameraController.sharp`

---

## 11. 3D 문서의 고전 규칙 — 적용해 본 것

### 11.1 가행곡면 (L5 깊이 곡면)

**이론.** 구기지 않은 종이는 가행곡면이다. 가우스 곡률이 0.

    K = z_xx · z_yy − z_xy² = 0

**구현.** `DepthSurface.fit` 에 벌점을 더했다. 조절점마다 헤세 행렬을 만들고 **주곡률이 작은
방향** `v` 의 곡률을 0 으로 끈다.

    penalty = Σ_p ( v_pᵀ H_p v_p )²,   H = [[z_xx, z_xy], [z_xy, z_yy]]
    v = (H − λI) 의 고유벡터, λ = |λ| 가 작은 쪽

**측정.** 휨 12 mm: bow 0.4445 → **0.2346** (좋아짐). 휨 8 mm: 0.2763 → **0.6821** (나빠짐).
→ **기본값 꺼둠** (`DEVELOPABLE = False`). 살짝 휜 페이지에서는 잡음에 구조를 만들어 버린다.

### 11.2 말림은 가장자리에서 0 (윤곽 검출)

**이론.** 말림이 가장자리에서 0 이면 바깥 경계는 호모그래피로 남는다 → 네 모서리는 정확하다.

**측정.** 합성 10장(휨 0~30 mm, 들어올림 0~45 mm)에서 꼭짓점 오차 **0.29%**, 10/10.
→ **이미 규칙대로 동작** 한다. 넣을 자리가 없었다.

### 11.3 등거리 (이미 들어 있음)

8.5 의 `flatten` 이 정확히 이 규칙이다.

---

## 11.5 게슈탈트 규칙 — 어디에 이미 들어 있는가

게슈탈트 규칙은 학습 이전의 **지각 조직화** 규칙이다. 이미지를 펴는 데 바로 쓸 수 있고, 실제로
이 파이프라인에는 대부분 **이미 들어 있다** (이름을 붙이지 않았을 뿐).

| 게슈탈트 | 뜻 | 이 파이프라인에서의 구현 |
|---|---|---|
| **good continuation** (좋은 연속) | 같은 방향의 선분은 이어진다 | `_dedupe_lines`(각도 3°·rho 1.2% 안에서 병합), `fit_line_poly`(L2/L4) |
| **closure** (폐쇄) | 닫힌 윤곽을 선호한다 | `findContours(closed)`, L4의 `connectedComponentsWithStats` |
| **amodal completion** (아모달 완성) | 가린 부분을 채워 전체를 본다 | Hough/LSD 로 **직선을 외삽**하고 `lines_to_quads` 로 4교점을 만든다 — 가려진 변을 순연장으로 완성하는 것 |
| **proximity** (근접) | 가까운 것끼리 묶는다 | `_dedupe_lines`의 rho 허용 오차 |
| **figure / ground** (전경·배경) | 안팎을 나눈다 | `QuadScorer.contrast` — 변을 사이에 두고 안쪽/바깥쪽 Lab 색이 다른가 |
| **common fate** (공동 운명) | 같이 움직이는 것끼리 묶는다 | L5의 KLT — 같은 광류를 따라가는 점들 |
| **Prägnanz** (간결성) | 가장 단순한 해를 고른다 | `score_candidates` — 품질 + 0.25·면적 최대 |
| **symmetry** (대칭) | 대칭인 것을 선호한다 | **없음** — 유일하게 빠진 규칙 (마주보는 변이 평행·등장이라는 사전 지식) |

**검증 — 아모달 완성이 실제로 동작하는가.** 합성 장면에서 종이의 오른쪽 변을 손으로 가린 뒤
검출했다 (`render(..., occl=…)`).

| 한 변의 가림 | L0 | L1 꼭짓점 오차(대각선 비) |
|---|---|---|
| 0% | ok | 0.0028 |
| 15% | 실패 | 0.0056 |
| 30% | 실패 | 0.0080 |
| 50% | 실패 | 0.0115 |
| 70% | 실패 | 0.0050 |

L0(4점 근사만) 은 가리면 바로 무너진다. L1 은 **70% 까지 가려도 오차 1% 대** 다 — 직선을 외삽해
교점을 만드는 방식이 곧 아모달 완성이기 때문이다. 즉 이 규칙은 이미 들어 있었다.

**남은 것 하나 — 대칭.** 마주보는 두 변이 평행하고 길이가 같다는 사전 지식은 쓰지 않고 있었다.
해서 넣어 봤다(`detect.py::complete_by_symmetry`): 세 변의 지지율이 0.5 이상이고 한 변만 0.15
미만이면, 그 변을 평행사변형으로 완성하고 품질은 **관측된 세 변만으로** 잰다(`Candidate.partial`).

**그런데 안 된다.** 완성된 후보의 꼭짓점 오차가 **0.43~0.49** 로 컸다. 이유는 구조적이다:

> **한 변이 통째로 가려지면 대칭만으로는 위치가 정해지지 않는다.** 평행사변형 조건
> `AB ∥ DC`, `|AB| = |DC|` 은 그 변의 **방향과 길이** 만 정해 준다. 그 방향으로 **얼마나
> 옮길지**(자유도 1) 는 남는다. 그걸 정하려면 다른 단서 — 종이 마스크(GrabCut) 나 글줄이
> 차지하는 범위 — 가 필요하다.

그래서 `use_symmetry=False` 가 기본값이다. 대신 지금 파이프라인이 쓰는 **직선 외삽 + 4교점**
방식이 살아남는 이유도 같다: 그쪽은 가려진 변이 아니라 **보이는 옆 변의 방향** 을 쓰기 때문에
자유도가 남지 않는다.



---

## 12. 측정으로 알게 된 한계

| 항목 | 값 | 뜻 |
|---|---|---|
| 검출 G (101장) | 0.460 / 오라클 0.543 | 규칙 개정의 상한 +0.1 — 후보 생성을 바꿔야 한다 |
| 두 장 시차 | 65쌍 중 60% 시차 0 | 두 장으로는 안 된다 |
| L5 관문 | 두 장 0/65 통과 | 프레임 5~9장은 필요 |
| 실제 실패 6/20 | 구겨진 종이 | 가행곡면이 아님 — 기하 규칙이 아니라 관문 문제 |
| L5→L4 재처리 | bow 0.4445 → 0.2003 | 두 모델을 거치면 잔여 휨이 줄어든다 |
| UVDoc (학습) | S 0.5193 vs 우리 0.6155 | 평균은 우리가 이김, 단 8쌍 중 2쌍은 UVDoc 승 |
