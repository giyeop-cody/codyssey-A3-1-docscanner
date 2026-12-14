# 비슷한 오픈소스 조사 — 빌릴 것, 빌리지 않을 것

같은 문제(사진 속 종이를 스캔본으로)를 푸는 오픈소스를 찾아 코드까지 읽고, **우리 파이프라인에 바로 적용할 수 있는 것**만 모았다.
논문 목록이 아니라 '어느 파일의 어떤 생각을 우리의 어느 단계에 넣을지'를 적었다.

- 조사 대상: GitHub 검출기·펴기·후처리 구현 20여 개 + 논문 코드
- 기준: 전통 CV(우리와 같은 접근) 우선, 딥러닝은 비교 대상으로만
- 라이선스는 §5 에 따로 적었다 — **GPL 코드는 가져올 수 없다**

---

## 0. 우선순위 — 지금 바로 넣을 것 7개

| # | 가져올 것 | 어디서 | 우리에서 무엇이 달라지는가 | 비용 |
|---|---|---|---|---|
| 1 | **글줄을 페이지 경계까지 연장** + 쌍 선택 | ScanTailor `DistortionModelBuilder.cpp` | 좌우 여백의 외삽이 사라진다 | 중 |
| 2 | **호 길이(현/활)로 높이 추정** | ScanTailor `CylindricalSurfaceDewarper.cpp` | `DEVELOPABLE` 의 상수 K 를 없앤다 | 중 |
| 3 | **꼭짓점–화면 테두리 거리** 검사 | OSS-DocumentScanner `DocumentDetector.cpp` | 잘린 문서를 게이트 전에 거른다 | 하 |
| 4 | **Hough 교차점 클러스터링** | OSS-DocumentScanner (같은 파일) | 윤곽이 뭉개져도 꼭짓점 4개를 복구한다 | 중 |
| 5 | **책 접힘선 검출 → 두 페이지 분할** | OSS-DocumentScanner `detectGutterAndSplit` | 현재 없는 단계. 책 펼침 사진이 가능해진다 | 중 |
| 6 | **종이와 다르게 움직이는 것 보호** | ScanTailor picture zones | 스티커·부착 사진이 일그러지지 않는다 | 중 |
| 7 | **전용 deskew 단계** | ScanTailor `stages/deskew` | L0 이 실패해도 기울기만은 고친다 | 하 |

### 0.1 측정 결과 (21차) — 7개 모두 기본값은 꺼둔다

위 7개를 하나씩 우리 손으로 구현하고 정답이 있는 데이터로 재었다. 자세한 표와 이유는 `docs/HISTORY.md` §29.

| # | 항목 | 측정 | 판정 |
|---|---|---|---|
| 1 | 글줄 연장 | 합성 16장 ink 0.591→0.504, bow 0.175→0.304 | 꺼둠 (`LINE_EXTEND=False`) |
| 2 | 호 길이 높이 | 3차 곡면 0.387 vs 2D 곡면 0.591 | 안 넣음 |
| 3 | 테두리 거리 | 테두리 2% 안 16장 IoU 0.577 / 나머지 0.679. 단 cv19_12 는 0.001 에서 0.980 | 안 넣음 |
| 4 | Hough 교차점 | 실패장 코너 오차 276~756 px = 영역 오류 | 안 넣음 |
| 5 | 접힘선 분할 | 펼침 사진 데이터 없음 | 안 넣음 |
| 6 | 그림 영역 보호 | 해당 정답 데이터 없음 | 안 넣음 |
| 7 | 전용 deskew | 글줄 기울기 0.83°→0.09° 이지만 **종이 윗변 0.31°→1.43° 악화** | 안 넣음 |

⑦이 실패한 이유가 핵심이다: **펴기 뒤 남는 오차는 회전이 아니라 전단(shear)** 이다. 같은 페이지에서
글줄 기울기가 위 −0.2°, 가운데 −2.9°, 아래 −1.8° 다. 글줄 중앙값으로 돌리면 중간만 맞고 위·아래가
더 틀어진다. ScanTailor 의 deskew 는 '이미 바로 펴진 페이지' 의 남은 회전을 잡는 단계라 우리 전제와 다르다.

---

## 1. 전체 조사표

| 프로젝트 | ★ | 언어 | 라이선스 | 하는 일 | 우리와 겹치는 단계 |
|---|---|---|---|---|---|
| [scantailor-experimental](https://github.com/ImageProcessing-ElectronicPublications/scantailor-experimental) | 156 | C++ | **GPL-3.0** | 스캔본 후처리 도구의 사실상 표준. 기울기·여백·내용 영역·펴기까지 한 줄로 | L2·L3·L4·후처리 |
| [OSS-DocumentScanner](https://github.com/ossappscollective/OSS-DocumentScanner) | 2753 | C++ | MIT | NativeScript 앱. OpenCV 검출 + OCR + PDF | L0·L1·게이트 |
| [mzucker/page_dewarp](https://github.com/mzucker/page_dewarp) | 1533 | Python | MIT | 3차 곡면(cubic sheet) 펴기의 원조 | L4 (`docscan/cubic_sheet.py` 가 이미 재구현) |
| [lmmx/page-dewarp](https://github.com/lmmx/page-dewarp) | 258 | Python | MIT | 위 포크. 라이브러리 API + CLI 로 정리 | L4 |
| [stnamjef/page_dewarp](https://github.com/stnamjef/page_dewarp) | 34 | C++ | MIT | 위 C++ 이식 (속도) | L4 |
| [UVDoc](https://github.com/tanguymagne/UVDoc) | 278 | C++ | MIT | 신경망 그리드 회귀 (ONNX 32MB, CPU 430ms) | L4 대안 (HISTORY.md §28.8 에서 이미 비교) |
| [DocTr-Plus](https://github.com/fh2019ustc/DocTr-Plus) | 547 | Python | 미상 | 꼭짓점 검출 없이 펴는 트랜스포머 | L4 대안 |
| [DocScanner](https://github.com/fh2019ustc/DocScanner) | 368 | Python | 미상 | 점진 학습(progressive) 기반 펴기 | L4 대안 |
| [Doc-Image-Tool](https://github.com/jiangnanboy/Doc-Image-Tool) | 147 | Python | MIT | 표백·그림자·선명화·휨 교정 실용 도구 | 후처리 |
| [OpenCV-Document-Scanner](https://github.com/andrewdcampbell/OpenCV-Document-Scanner) | 648 | Python | 없음 | LSD + 최대 사각형 + 내각 범위 검사 | L0 |
| [AndroidScannerDemo](https://github.com/jhansireddy/AndroidScannerDemo) | 1091 | C++ | MIT | 안드로이드 스캔 라이브러리 | L0·L1 |
| [OpenNoteScanner](https://github.com/allgood/OpenNoteScanner) | 1548 | Kotlin | 미상 | 안드로이드 필기 노트 스캔 | 전체 UI |
| [naps2](https://github.com/cyanfish/naps2) | 4918 | C# | 미상 | 스캔 → PDF, 배치 파이프라인 | 제품 구조 |
| [OpenScan](https://github.com/ethereal-developers/OpenScan) | 1900 | Dart | BSD-3 | 플러터 앱 (검출은 ML Kit 위임) | 제품 구조 |
| [paperwork](https://github.com/openpaperwork/paperwork) / [paperless](https://github.com/zhoubear/open-paperless) | 2360 / 2753 | Python | — | 문서 관리 + 일괄 처리 | 배치 구조 |

---

## 2. 항목별 상세

### 2.1 글줄을 페이지 경계까지 연장 + 쌍으로 모델 고르기 (ScanTailor) — 우선순위 1

`src/dewarping/DistortionModelBuilder.cpp` 의 `tryBuildModel()` 과 `fitExtendedSpline()`.

1. 추적한 글줄을 **세로 위치 순으로 정렬**한다.
2. 각 글줄은 `fitExtendedSpline()` 로 **좌우 페이지 경계까지 직선 연장**한 뒤 스플라인을 맞춘다. 마지막 두 점의 방향으로 곧게 이어 붙이는 것이라 비용이 거의 없다.
3. 모델은 **위 곡선 하나 + 아래 곡선 하나**만으로 만든다 (중간 줄은 둘 사이를 보간).
4. 후보 쌍을 고를 때 **RANSAC**: 가장 위·가장 아래 쌍으로 시작해 양끝 16개끼리의 조합을 전부 시험하고(256쌍), 그 뒤엔 무작위 쌍을 더 시험한다. 각 쌍으로 만든 모델의 **전체 오차**를 재어 최솟값을 취한다.

**우리 상태 (먼저 확인할 것).** `docscan/dewarp.py` 의 `reject_flow_outliers()` 가 이미 **줄 단위 교차검증**으로 이상치를 버린다 — 그 줄을 빼고 맞춘 곡면이 그 줄을 설명하는지를 재고 중앙값의 3배를 넘으면 버린다. 그러니 '이상치를 버린다'는 아이디어는 이미 있다.

**그래도 빌릴 것은 두 가지.**

- **좌우 연장.** 우리는 글줄이 짧으면(문단이 짧을 때) 장이 좌우 여백에서 **외삽**된다. 연장하면 여백에서도 같은 모델이 이어진다. 비용이 거의 없이 효과가 크다.
- **쌍 선택.** 우리는 전체 줄로 한 번 맞추고 그 결과를 교차검증으로 거른다. 표가 페이지 대부분을 차지하면 표의 행끼리는 서로 일관되므로 **진짜 페이지의 줄이 버려질 수 있다**. ScanTailor 은 후보 쌍을 바꿔가며 '모든 줄에 대한 오차'로 고르므로, 소수의 좋은 줄이 살아남을 여지가 있다.

**적용.** (a) `text_lines()` 뒤에 좌우 연장 (몇 줄), (b) `dewarp_surface()` 에 위/아래 쌍 순회를 '후보' 로 추가하고 기존의 `too_flat`·`cv_gain` 판정으로 둘 중 하나를 고른다. 기존 판정은 그대로 둔다.

### 2.2 호 길이로 높이 추정 (ScanTailor) — 우선순위 2

`src/dewarping/CylindricalSurfaceDewarper.cpp`. 페이지를 **원통면**으로 본다: 위·아래 두 곡선이 곧선(generatrix)의 양 끝이고, 중간의 가로줄은 두 곡선을 잇는 직선이다.

핵심은 높이(부풀기)를 상수가 아니라 **기하에서** 구한다는 것이다.

```
bx = 0.5 * ((y2 + y1) - 1.0) * coeff_h_w      # 가로 방향 눌림
by = 1.0 - (y2 - y1)                          # 세로 방향 눌림
elevation = depth_perception / (1.0 + coeff_h_w) * (bx + by)   # ±0.5 로 클리핑
```

`coeff_h_w` 는 원근 행렬에서 나오는 값이라 **사진마다 다시 계산된다**. 휜 곳은 활이 길어서(=현보다 길다) 화면에서 짧아 보인다는 사실을 쓴다.

**우리에게 왜 필요한가.** 우리는 20차에 `DEVELOPABLE`(가행곡면)을 시험했다가 `K` 라는 **튜닝 상수** 때문에 접었다 — 12mm 활은 좋아졌지만(0.4445→0.2346) 8mm는 나빠졌다(0.2763→0.6821). ScanTailor는 상수가 아니라 현/활 비율로 높이를 정하므로 휨의 크기가 달라져도 같은 식이 유지된다. `docscan/cubic_sheet.py` 의 `FOCAL = 1.2` 도 같은 종류의 가정인데, 이쪽은 초점과 높이가 함께만 정해지므로 어쩔 수 없다.

**적용.** `cubic_sheet.py` 에 `K` 대신 호 길이 기반 높이를 넣고, 8mm/12mm 두 경우를 다시 잰다. 둘 다 좋아지면 `DEVELOPABLE=True` 를 되살린다.

### 2.3 꼭짓점–화면 테두리 거리 (OSS-DocumentScanner) — 우선순위 3

`cpp/src/DocumentDetector.cpp` 의 `findSquares()`.

```cpp
int marge = (int)(scaledWidth * options.minDistanceFromBorderFactor) + options.borderSize;
for (p : approx) if (p.x < marge || p.x >= W-marge || p.y < marge || p.y >= H-marge) shouldIgnore = true;
```

꼭짓점이 화면 가장자리에 붙어 있으면 그 사각형은 **문서가 아니라 화면을 채운 무엇**이다(배경, 책상, 손). 같은 파일에 면적 상한도 있다: `maxAllowedArea = (W-2b)(H-2b) * 0.92` — 92% 를 넘는 사각형은 버린다.

**우리 상태.** `docscan/geometry.py` 의 `validate_quad()` 는 볼록성·면적(0.10~0.98)·내각(25~155°)·변 길이 비(≤3) 만 본다. **테두리 거리 검사가 없다.** 0.98 상한은 0.92 보다 느슨하다.

**적용.** `validate_quad()` 에 인수 `min_border_ratio=0.02` 를 추가해 4줄로 끝낸다. 게이트 미달 사유를 `too_close_to_border` 로 남기면 디버깅에도 좋다.

### 2.4 Hough 교차점 클러스터링 (OSS-DocumentScanner) — 우선순위 4

같은 파일, 사각형을 찾은 뒤.

1. 찾은 윤곽을 **흰 선으로 마스크에 그린다** (`polylines(..., thickness=5)`).
2. 그 마스크에 `HoughLinesP` 를 돌린다.
3. 선분 두 개씩의 **교차점을 전부 계산**하고, 가까운 것끼리 **클러스터링**한다 (`clusterIntersectionPoints`, 거리 문턱 = min(W,H)/10).
4. 클러스터가 **정확히 4개**이면 그 대표점으로 꼭짓점을 **교체**한다.

**왜 필요한가.** `approxPolyDP` 는 윤곽이 조금만 뭉개져도 꼭짓점을 크게 움직인다. 반면 Hough 는 **변 전체의 직선성**을 보므로 근사보다 강하다. 우리의 L1 은 이미 `hough`·`lsd` 갈래가 있지만, 그것은 '직선으로 사각형을 새로 만드는' 갈래다. 이 방식은 **기존 사각형의 변을 살리고 꼭짓점만 다시 맞추는** 것이라 성격이 다르다.

**적용.** `docscan/detect.py` 의 `level1_candidates()` 에 `contour_ref` 갈래가 이미 있는데, 그 안에 이 보정을 넣거나 `contour_hough` 를 7번째 갈래로 더한다.

### 2.5 책 접힘선 검출 → 두 페이지 분할 (OSS-DocumentScanner) — 우선순위 5

`detectGutterAndSplit()`: 가로 방향 Sobel 의 **열별 에너지 합**을 구하고(반경 15 로 평활), 가운데 50% 구간에서 **최솟값**을 찾는다 — 접힌 부분은 가로 대비가 약하기 때문이다. 그 열을 기준으로 좌우로 나누되, 한쪽 폭이 전체의 `minPageWidthRatio` 보다 좁으면 그쪽은 페이지로 보지 않는다.

**우리 상태.** 없다. 책을 펼쳐 찍으면 두 페이지가 한 사각형으로 잡히고, 가운데 접힘 부분이 펴기에서 크게 일그러진다. `docscan/multiview.py` 도 두 프레임이지 두 페이지가 아니다.

**적용.** L0 앞에 값싼 전처기로 넣는다: 열 에너지의 최솟값이 주변보다 충분히 낮고 그 위치가 가운데 부근이면 두 페이지로 나눠 각각 검출한다. 기본은 off — 한 장 문서에서는 그런 골이 없어야 하므로, 골이 흐릿하면 아무것도 하지 않는다.

### 2.6 종이와 다르게 움직이는 것 보호 (ScanTailor picture zones) — 우선순위 6

ScanTailor 는 펴기 전에 **그림 영역을 따로 지정**해 그 곳에는 곡면 변위를 적용하지 않는다.

**우리 상태 — 대부분은 이미 괜찮다.** 펴기는 페이지 전체에 얇은 변위장을 얹는데, **종이와 함께 휘는 인쇄물**(도표, 사진, 표)에는 이것이 정답이다. 또 `text_lines()` 가 '획 두께 수준만 남기고' 두꺼운 덩어리는 줄 추출에서 빼므로, 큰 그림이 곡면을 끌어당기지도 않는다. `enhance.py` 의 `graphic_fraction` 은 후처리에서 면의 색을 지우는 문제를 막는 다른 목적의 장치다.

**남은 구멍은 하나다.** 종이와 **다르게** 움직이는 것 — 스티커, 부착 사진, 접힌 포스트잇, 클립. 이런 것은 종이의 곡면을 따르지 않으므로 펴기가 일그러뜨리는데, 현재는 이것을 알아보지 못한다.

**적용.** 자동 검출부터 하지 않는다. 먼저 `dewarp_surface(..., keep_regions=[...])` 인자를 만들어 그 안의 변위를 주변 값으로 채우고(가장자리에서 불연속이 생기지 않게), 검출(두꺼운 덩어리 + 종이 색이 아닌 색)은 그 다음에 붙인다.

### 2.7 전용 deskew 단계 (ScanTailor `stages/deskew`) — 우선순위 7

내용 마스크에서 지배적인 각도를 찾아 이미지를 돌린다. ScanTailor 는 이것을 **펴기와 별개의 단계**로 둔다.

**우리 상태.** 기울기는 4점 호모그래피에 맡기고 있다. L0 이 실패해 원근 보정 없이 넘어가면 기울기도 그대로 남는다.

**적용.** 원근 보정을 건너뛴 경로에만 쓰는 안전망으로, 글줄 각도의 중앙값으로 회전한다.

---

## 3. 이미 우리가 갖고 있는 것 (중복해 만들지 말 것)

| 남이 한 것 | 우리 구현 | 상태 |
|---|---|---|
| 3차 곡면 펴기 (page_dewarp) | `docscan/cubic_sheet.py` | 재구현됨. LM 7변수, 교차검증까지 있음 |
| 글줄 검출 | `docscan/dewarp.py` `text_lines()`·`reject_flow_outliers()` | 있음 (줄 단위 교차검증까지) |
| 마스크 3종 | `region.grabcut_paper_mask`·`background_paper_mask`·`shape.color_paper_mask` | 있음, 세 갈래 투표 |
| Hough·LSD 후보 | `detect.level1_candidates()` | 있음 |
| 지지율 게이트 | `detect.QuadScorer` | 있음 (0.75) |
| 후처리 (그림자·반사율) | `enhance.py` | 있음, ScanTailor 보다 자세함 (`fill_regions`·`table_cells`) |
| 표 칸 인식 | `cells.py` | 있음 (ScanTailor 에는 없음) |
| 두 프레임 시차 | `multiview.py` | 있음 (오픈소스 대부분에 없음) |
| 합성 정답 데이터 | `make_synth_bookwarp.py` | 있음 — 남들은 데이터셋을 받아야 함 |

즉 **검출·게이트·마스크·후처리는 이미 오픈소스 평균보다 앞서 있고**, 모자란 것은 §0 의 1·2·5·6 (펴기의 안정성과 책·그림 처리) 이다.

---

## 4. 딥러닝 계열과 데이터셋 (비교 대상용)

논문·코드 목록은 [Awesome-Document-Image-Rectification](https://github.com/fh2019ustc/Awesome-Document-Image-Rectification) (575★) 가 가장 정리가 잘 돼 있다. 우리 입장에서 쓸 것은 셋이다.

- **UVDoc** (MIT, ONNX 32MB, CPU 430ms): 그리드 회귀. 우리 0.6155 / UVDoc 0.5193 (8쪽 S). 이미 비교했고, **폴백 후보**로만 남긴다.
- **DocTr-Plus**: 꼭짓점 검출이 필요 없다(unrestricted). 우리의 L0·L1 이 실패하는 장면에서 마지막 수단이 될 수 있다.
- **DocScanner**: 점진 학습. 같은 맥락.

데이터셋: DocUNet(실제), Doc3D(합성 3D), WarpDoc, PaperEdge, Inv3D. 우리는 합성 정답을 직접 만들므로(`make_synth_bookwarp.py`) **정답이 필요한 실험은 데이터셋 없이도** 돌릴 수 있다 — 이 점은 우리가 더 유리하다.

---

## 5. 라이선스

| 프로젝트 | 라이선스 | 코드 복사 |
|---|---|---|
| OSS-DocumentScanner | MIT | 가능 (저작권 고지) |
| page_dewarp 계열 | MIT | 가능 |
| UVDoc | MIT | 가능 |
| OpenScan | BSD-3 | 가능 |
| **ScanTailor** | **GPL-3.0** | **불가** — 아이디어(알고리즘)만 참고하고 구현은 우리가 다시 쓴다 |
| DocTr-Plus·DocScanner | 표기 없음 | 확인 전까지 코드는 쓰지 않는다 |

이 저장소에는 최상위 `LICENSE` 가 없다. **GPL 코드를 섞으면 배포 조건이 바뀌므로** §2.1·2.2·2.6 은 '생각만' 가져오고, 코드는 우리 손으로 쓴다. MIT 쪽(2.3·2.4·2.5)은 파일 머리에 출처를 남기고 가져올 수 있다.

---

## 6. 적용 순서 제안

1. **2.3** (테두리 거리) — 4줄, 바로.
2. **2.1** (글줄 쌍 RANSAC) — 펴기가 흔들리는 사진에서 가장 크게 체감된다.
3. **2.4** (Hough 교차점) — 검출 게이트 통과율을 올린다.
4. **2.2** (호 길이 높이) — 20차에 접은 `DEVELOPABLE` 을 조건부로 되살릴 수 있는지 먼저 측정.
5. **2.5·2.6·2.7** — 책 펼침·그림·안전망. 새 장면을 열 때 함께.
