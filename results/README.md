# results/ — 결과 색인

**규칙 하나.** 사람이 열어 보는 산출물은 전부 이 폴더에 있다. 실행할 때마다 생기는
중간물만 `output/` 에 두고, `output/` 은 Git 에 올리지 않는다 (`scripts/`·`scanner.py` 가 다시 만든다).

## 폴더

| 경로 | 내용 | 만드는 스크립트 |
|---|---|---|
| `results/*.csv`, `*.json` | 측정표·요약 (아래 표) | `experiments/*.py` |
| `results/figures/` | 보고서 그림 (성공률, 오차 분포, 비교 사진) | `experiments/*.py` |
| `results/gallery/` | 결과 갤러리 모아 보기 시트 (cv19 4장, DocUNet 17장) | `experiments/gallery.py` |
| `results/compare/` | 원본 \| 최종 결과 비교 165장 (`index.csv` 에 단계·펴기·진단 기록) | `experiments/export_extra.py` |
| `results/scans/` | 과제 20장 최종 결과물 (`*_steps.jpg` 단계 몽타주, `*_warped.jpg` 펴진 컬러, `*_scanned.png` 이진화) | `experiments/evaluate.py` |
| `results/android/` | Python / Kotlin 꼭짓점·후처리 패리티 비교표 | `experiments/android_parity.py` |
| `results/deck/` | 발표 자료 슬라이드·미리보기 | `scripts/make_deck.py` |
| `results/smalltext/` | 작은 글자 처리 비교 그림 | `experiments/smalltext_probe.py` |

`results/gallery/{cv19,docunet,docunet_all}/` 낱장 50장은 `experiments/gallery.py` 로 다시 만들 수
있어서 올리지 않는다. 모아 보기 시트만 올린다.

## 표

| 파일 | 내용 |
|---|---|
| `levels.csv`, `summary_by_condition.csv`, `summary.json` | 과제 20장 × Level 0/1/2 검출 성공률 (원본 해상도) |
| `ablation.csv` | Level 1 폴백 규칙을 하나씩 켠 가소 실험 |
| `param_grid.csv`, `param_grid_summary.json` | Canny·블러·ε 격자 탐색 |
| `failure_attempts.csv` | 실패 장에 7가지 조정을 각각 시도한 기록 |
| `dewarp_eval.csv`, `layout_dewarp_eval.csv`, `outline_follow_dewarp.csv` | 곡면 펴기 (합성 곡률, 레이아웃 종류, 외곽선 추적) |
| `outline_final_dewarp_*.csv` | 외곽선 펴기의 중간 스냅샷 (v10~v11e). 본문이 인용하는 버전이라 남겨 둔다 |
| `boundary_eval.csv`, `wedge_eval.csv`, `multiview_eval.csv` | 경계 보정, 쐐기 보정, 여러 프레임 시차 |
| `enhance_eval.csv`, `enhance_extra.csv`, `enhance_types*.csv` | 후처리 (조명·면·글자), 유형별 판정 |
| `faint_eval.csv`, `mtf_eval.csv`, `cubic_eval.csv`, `figure_hole_eval.csv` | 옅은 글자, 선명도(MTF), 보간법, 그림 구멍 |
| `bonus_aspect.csv`, `bonus_convolution.csv` | 보너스 2 (종횡비), 보너스 1 (합성곱) |
| `extra_persp.csv`, `extra_dewarp.csv`, `extra_summary.json` | 추가 원근·곡률 이미지 평가 |
| `eda_stats.csv`, `eda_darkening.csv`, `shape_types.csv` | 데이터 분포, 어둡게 만든 영상, 종이 외곽 유형 |
| `docunet_gt_eval.csv` | DocUNet 130장 × 정답 스캔 비교 (꼭짓점·방향·종횡비·남은 휨 `res`·원인), 그림은 `figures/docunet_gt_*.jpg` |
| `technique_eval.csv`, `technique_final.csv` | 표준 기법(CLAHE·Bilateral·NLM·Sauvola·Otsu) 이진화 F — 단독 / enhance 앞뒤에 넣었을 때 |
| `technique_detect.csv`, `technique_deskew.csv` | 검출 앞 전처리별 꼭짓점 적중, Projection 기울기 보정 전후 각도 |
| `stage_eval.csv`, `stage_eval_v30.csv` | (29·30차) 기하가 맞은 60장의 단계별(원근만·외곽선·경계·펴기 전후·최종) `res`·종횡비·관문 판단. v30 은 종횡비 지키기를 넣은 뒤 |
| `pitch_eval.csv`, `pitch_eval_synth.csv` | (31차) 줄 간격 고르기: DocUNet 60장 `res` (모드별·반대·뒤집기 대조·지표 잡음), 합성 24장 잉크 IoU |
| `xstretch_cubic.csv`, `xstretch_korean.csv` | (32차) 가로 눌림: DocUNet 에서 3차 곡면 강제 (res·x·y), 한글 합성에서 음절 주기 단서 설정별 잉크 IoU |
| `textseed_eval.csv` | (30차) 글줄 묶음에서 출발한 꼭짓점 후보 vs 기본 검출 (101장, 꼭짓점 거리·편 결과의 글줄 수) |
