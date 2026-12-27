"""(7차) 펴진 결과의 후처리: 배경 띠 제거, 그림자 제거, 구김 자국 제거, 노이즈 제거, 글자 선명화, 빈 여백 자르기.

검출과 dewarp 판단(처짐 측정 등)에는 쓰지 않고 마지막 출력에만 적용한다.

순서와 이유
1. 조명(배경) 추정  B_c = median( close( I_c ) )  (채널마다, 1/4 해상도)
   닫힘(최댓값 성격) 연산이 글자처럼 가는 어두운 획을 지우므로 B 는 '글자 없는 종이 밝기'다.
2. 배경 띠 찾기: 파이프라인이 고른 종이 마스크를 펴진 좌표로 옮겨, 테두리에 닿은 '종이 아님' 덩어리를 지운다.
   마스크가 없을 때만 색으로 추정한다: B 는 글자가 없어 종이와 배경(책상, 천)의 색 차이만 남는다.
   B 의 종이 기준색과 색 거리가 크고 화면 테두리에 닿은 굵은 덩어리 = dewarp 뒤 남은 배경.
   (그림자는 밝기만 바뀌므로 L 에 0.35 가중치: 그림자 속 종이를 배경으로 오인하지 않게)
3. 그림자 제거  r_c = I_c / B_c  (반사율). 그림자, 조명 기울기, 종이 색(누런 종이)이 함께 사라진다.
4. 글자 / 구김 / 노이즈 가르기 (Canny 히스테리시스와 같은 생각):
   r < INK_CORE, 또는 좁고 깊은 획  : 확실한 글자 (씨앗)
   r < FAINT           : 약한 어두운 픽셀. 씨앗 가까이(글자 가장자리)면 살리고, 아니면 지운다.
                         → 씨앗이 없는 옅은 선(구김 자국, 접힌 그늘)과 점 노이즈가 사라진다.
   그 밖               : 종이 (흰색)
5. 글자 선명화: 남긴 글자에 언샤프 마스크.
6. 빈 여백 자르기: 남긴 내용(글자, 사진)의 경계 상자 + 여백.

(11차) 색 손실: 종이만 흰색으로 정규화한다. 회색 표 칸·그라데이션·옅은 색 인쇄물은 종이가 아니라 '면'이다.
   면을 조명으로 삼키면 r = I/S ≈ 1 이 되어 하얗게 날아간다. 네 곳을 고쳤다.
   a. separate_fills: 경계 팽창을 k//2 에서 2px 로. 커널 절반을 넓히면 경계 마스크가 페이지 대부분을 덮어
      기울기가 거의 다 지워지고 조명 S 가 한 색으로 눌린다.
   b. fill_regions: 날카로운 경계로 닫힌 안쪽은 조명이 아니다. 그 안의 기울기도 지워 면의 색이 전부
      tone(bg/shade) 으로 들어오게 한다. 적분의 상수는 면 밖(종이)의 중앙값으로 맞춘다.
   c. fill_layer: 면 색을 중앱값 하나로 누르지 않고 덩어리 안 정규화 컨볼루션으로 국소 색을 구한다
      (그라데이션·농담 보존). 조명이 삼킨 면은 종이 수준 대비 어두움으로 따로 찾는다.
   d. 크기 상한(FILL_MAX) 대신 '테두리를 따라 얇게 붙었는가'로 거른다. 표가 페이지 대부분이어도 면이다.
   e. cells.py: 칸 색의 바탕을 가장 넓은 영역이 아니라 가장 밝은 영역(종이)으로 잡는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .preprocess import scan_binarize

INK_CORE = 0.55      # 반사율이 이보다 작으면 확실한 글자 (종이 대비 45% 이상 어두움)
FAINT = 0.86         # 이보다 밝으면 종이. 사이 값은 글자 씨앗 근처일 때만 남긴다
CORE_REACH = 0.004   # 씨앗에서 이 거리(긴 변 비율) 안의 약한 픽셀만 글자 가장자리로 본다
BG_KERNEL = 0.025    # 조명 추정 닫힘 커널 (긴 변 비율): 글자 높이보다 커야 한다
LARGE_KERNEL = 0.12   # 색 도형 자리의 조명을 주변 종이에서 채울 때의 범위 (긴 변 비율)
PAPER_AB = 22.0      # 조명 추정에서 종이로 볼 색도 거리 (Lab a, b). 그림자의 푸른 기(13)보다 크게
BG_DIST = 22.0       # 배경 띠: 종이 기준색과의 색 거리 문턱
BG_BAND = 0.15       # 배경 띠는 가장자리에서 이 비율 안쪽까지만 찾는다
SEED_SW = 1.6        # 깊이를 재는 닫힘 = 획 두께의 이 배
RESTORE_KEPT = 0.5  # (34차) 입력 이진화의 글자 성분 중 결과에서 이 비율보다 적게 남은 것을 되살린다. 0 이면 끔
RESTORE_SPAN = 0.5   # 되살린 성분의 가장 어두운 곳은 국소 종이보다 이만큼 아래를 검정으로 두고 잰다
RESTORE_CONTRAST = 0.12   # 되살릴 성분은 국소 종이보다 이만큼 어두워야 한다 (종이 결·잡음 제외)
HYST_REL = 0.12     # (34차) 씨앗 근처에서 국소 종이보다 이만큼 어두우면 히스테리시스 후보 (구김 대비 0.05~0.1 보다 커야)
HAIRLINE = 0.08     # (34차) 가는 획(헤어라인) 대비 하한. 0 이면 끔
SEED_HYST = True     # (34차) 씨앗이 닿은 약한 성분은 글자 크기면 통째로 남긴다
RULE_KEEP = True     # (36차) 가로·세로로 곧고 가는 옅은 선(표 괘선)은 씨앗이 없어도 남긴다
RULE_LEN = 0.03      # 괘선으로 볼 최소 길이 (긴 변 비율)
RULE_CONTRAST = 0.06 # 괘선 조각의 국소 대비(옆 종이 - 선) 중앙값 하한. 구김은 넓고 얕아 이보다 작다
RULE_CLUTTER = 0.03  # (37차) 괘선 양옆 띠(RULE_RING x 획 두께) 중 깨끗한 쪽에도 씨앗 없는 옅은 잡티가 이 비율을 넘으면 배경 무늬(나뭇결·풀)
RULE_RING = 6
RULE_FRINGE = 7      # 잡티를 셀 때 선 자신의 가장자리(이 크기 사각형으로 넓힌 곳)는 뺀다
RULE_CROWD = 0.3     # (37차) 선에 수직으로 ±RULE_CROWD_R x t 안에 나란한 괘선 픽셀이 이 비율을 넘으면 줄무늬(천·블라인드)
RULE_CROWD_R = 2
RULE_CROWD_CROSS = True  # (38차) 수직 괘선에 닿은 선은 밀도 기준에서 뺀다 (그래프 눈금선)
RULE_REGATE = True   # (38차) 잡티 판정을 단계마다 처음 괘선에서 다시 한다 (흐린 글씨 페이지의 표 선)
RULE_PERP = 0.5        # (39차) 잡티를 셀 때 선에 수직으로 뻗은 긴 옅은 선(그래프 눈금선)은 뺀다. 길이 = 이 값 x 띠 폭
RULE_PERP_TOUCH = True  # 선에 닿은(이어진) 수직 선만 뺀다
SPECKLE = 0.0015     # 한 변이 이보다 작은(긴 변 비율, 1700px 에서 약 2.5px) 씨앗 덩어리는 점 노이즈로 본다
SHARPEN = 0.6        # 언샤프 마스크 세기
NOISE_SPECKLE = 1.5  # 잡음으로 진단되면 점 노이즈 크기 배율
BLUR_INK = 0.08
PATTERN_LIFT = 0.1   # (25차) 획 사이 틈의 국소 최댓값이 종이(FAINT)보다 이만큼 어두우면 '흐려서 메워지는 틈'(바코드, 촘촘한 선)
PATTERN_ON = 0.06    # (25차) 면 안쪽 픽셀이 덩어리 중앙값에서 이만큼 안이면 '면 색에 머문' 픽셀
PATTERN_BUSY = 0.6   # (25차) 그리고 안쪽 픽셀의 이 비율 넘게 7px 안에서 밝기가 바뀌어야 무늬 (명도 단계 띠는 단 경계만)
PATTERN_FLAT = 0.6   # (25차) 그런 픽셀이 이 비율보다 적은 면 덩어리는 면이 아니라 무늬(막대·망점)
PATTERN_RANGE = 0.2  # (25차) 그 창 안의 밝기 범위(국소 최댓값 − 최솟값)가 이보다 커야 무늬로 본다 (옅은 글자·잡음 제외)
BLUR_TEXT_DEPTH = 0.08   # (12차) 흐린 글씨: 국소 바탕보다 이만큼만 어두워도 글자로 본다 (씨앗 근처만)
FAINT_TEXT = 0.015     # (9차) 씨앗 없이 지운 약한 픽셀 비율이 이를 넘으면 흐린 글씨로 보고 씨앗 기준을 완화
RELAX_CORE = 0.15     # 완화: 진한 획 문턱 INK_CORE + 0.15
RELAX_DEPTH = 0.5     # 완화: 국소 깊이 문턱 DEPTH x 0.5      # 흐림으로 진단되면 이진 스캔본의 글자 문턱을 이만큼 낮춘다 (번진 가장자리를 덜 칠한다)
EDGE_GROW = 0.006     # 종이 마스크 경계에서 이만큼(긴 변 비율) 더 지운다: 가장자리 그늘선
CROP_MARGIN = 0.02   # 자를 때 남기는 여백 (긴 변 비율)
THICK = 0.012        # 이보다 굵은 약한 면은 내용(사진, 음영 상자)으로 보고 남긴다 (긴 변 비율)
THICK_SPAN = 0.3     # (24차) 굵은 무채색 덩어리의 창(THICK) 안 밝기 범위가 이보다 크면 늘이고(바코드), 작으면 반사율을 옮긴다(명도 단계)
THICK_SEED = 0.6     # (24차) 넓히기 씨앗: 굵은 덩어리의 5 백분위 밝기가 이보다 어두워야 한다 (구김 그늘 제외)
THICK_GROW = 0.05    # (24차) 굵은 덩어리와 이어진 옅은 영역이 화면의 이 비율보다 작을 때만 덩어리째 남긴다
STROKE = 0.008       # 획 깊이를 재는 닫힘 커널 (긴 변 비율): 작은 글씨 획보다 굵게
DEPTH = 0.22         # 주변보다 이만큼 어두운 좁은 획은 글자 씨앗
LOCAL_INK = 0.012    # 글자 대비를 늘릴 때 획 중심(국소 최솟값)을 찾는 범위 (긴 변 비율)
CHROMA = 0.15        # 반사율의 채널 간 차이가 이보다 크면 색이 있는 내용으로 보고 남긴다
FILL_TEXT_DEPTH = 0.05  # (14차) 면 위 글자 씨앗: 면 색으로 나눈 뒤 국소 대비(닫힘 - 값)가 이보다 큰 좁은 획
LIGHT_SEED_LUM = 0.90  # (14차) 옅은 글자 씨앗·이진본 글자 판정의 밝기 윗끝 (면의 농담·잡음은 이보다 밝다)
LIGHT_FAINT = 0.93    # (14차) 면 위·가는 색 글씨가 글자일 수 있는 밝기 윗끝. 종이의 FAINT(0.86)보다 높다
LIGHT_CORE_LO = 0.62  # (14차) 획 중심(국소 최솟값)이 이보다 어두우면 검은 글자: 지금 방식 그대로
LIGHT_CORE_HI = 0.82  # (14차) 획 중심이 이보다 밝으면 옅은 글자: 배경을 1에 둔 대비 곡선으로 늘인다
LIGHT_GAMMA = 3.0     # (14차) 옅은 글자의 대비 곡선: 배경(종이·면 색)을 1에 두고 중간톤을 내린다
# (7차 보강) 칠해진 면(회색·하늘색 머리줄, 음영 칸)과 그림자 가르기: Retinex 기울기 분리
EDGE_STEP = 0.02     # 조명 추정(1/4 해상도)의 log 밝기가 한 픽셀에 이만큼 넘게 바뀌면 경계 후보
EDGE_SHARP = 0.5     # 그 한 픽셀 변화가 양옆 4px 에 걸친 전체 변화의 이 비율 이상 (그림자 반그림자는 넓게 퍼진다)
EDGE_AXIS = 2.0      # 경계에 수직인 방향의 기울기가 평행 방향의 이 배 이상 (문서 축에 맞은 가로·세로 경계)
EDGE_END = 0.02     # 경계가 양쪽 화면 끝에서 이 비율 안까지 이어지면 면의 경계가 아니다
EDGE_LINE = 0.04     # 그런 경계가 이 길이(긴 변 비율) 이상 곧게 이어져야 인쇄된 면의 경계
EDGE_GAP = 5          # (24차) 곧은 경계의 길이를 잴 때 이을 틈 (1/4 해상도 픽셀): 맞닿은 수직 경계에서 끊긴 자리
FILL_DEPTH = 0.6    # 면으로 칠할 픽셀은 면 깊이의 이 비율 이상 어두워야 한다 (옅게 번진 얼룩 제외)
DARK_FILL = 0.5     # 이보다 어두운 면은 이진 스캔본에서 검게 칠한다
FILL_MAX = 0.2      # 이보다 큰(면적 비율) 덩어리는 면이 아니다 (콜라주의 다른 종이, 배경)
FILL_EDGE = 0.4     # 면 후보 둘레 중 찾은 경계와 겹쳐야 하는 비율
FILL_STROKE = 0.05   # (12차) fine 에는 어둡지만 조명 추정(bg) 에서 사라지는 덩어리는 글자 획이다 (면은 bg 에 남는다)
FILL_STEP = 0.06     # (12차) 무색 면은 바로 바깥의 종이(그림자 포함)보다 이만큼 더 어두워야 한다 (그림자는 바깥도 같이 어둡다)
FILL_CHROMA = 8.0    # (12차) 종이와의 Lab 색도(a, b) 거리가 이보다 크면 색이 있는 면이다 (그림자는 명도만 바꾼다)
FILL_FRAME = 0.1     # (12차) 면 둘레 중 화면 테두리에 닿은 비율이 이보다 크면 면이 아니라 배경·손·머리카락이다
FILL_HUE = 5.0       # (13차) 면과 같은 색으로 보는 Lab(a, b) 거리. 연한 면의 빠진 조각을 채운다
FILL_INK = 0.15     # (12차) 조명을 뺀 뒤 종이보다 이만큼은 어두워야 글자 획이다 (그보다 밝으면 얇은 면일 수 있다)
TONE_MIN = 0.03      # 면 색이 종이보다 이만큼(가장 어두운 채널 기준) 어두워야 면으로 그린다
PALE_AB = 8.0        # (22차) 조명 추정: 종이와의 Lab 색도 거리가 이보다 크고
PALE_RATIO = 0.35    #        어두워진 정도(ΔL)의 이 배보다 크면 옅은 색 내용이다. 그림자는 많이 어두워지고 색은 조금
                     #        변한다(실사진 손 그림자·깊은 그림자에서 한 픽셀도 걸리지 않음), 옅은 색은 조금 어두워지고 색이 변한다
TRANSFER_LO = 0.03   # (22차) 전사: 종이에서 가장 어두운 채널이 이보다 덜 벗어나면 종이(흰색)
TRANSFER_HI = 0.08   #        이보다 더 벗어나면 보정된 반사율을 그대로 옮긴다 (사이는 부드럽게 섞는다)
TRANSFER_CHROMA = 0.04  # (22차) 반사율 채널 차이가 이보다 크면 색이 있는 내용
TRANSFER_TOP = 0.06  #        가장 밝은 채널이 1 - 이 값보다 밝아야 옅은 색 (무채색 구김·그림자 잔여는 모든 채널이 어둡다)
RESID_GRID = 12      # (23차) 보정 잔여 점검 그리드: 긴 변을 이 수의 칸으로 나눈다
RESID_DEV = 0.04     #        칸의 조명 차이 bg/shade 중앙값이 1 에서 이만큼 벗어나고 면 색으로 설명되지 않으면 잔여 칸
RESID_SPREAD = 0.06  #        이어진 잔여 칸들의 값 범위가 이보다 크면 조명(그림자) 잔여, 작으면 고른 면이라 남긴다
PAPER_MIN = 0.3       # (9차) 종이 마스크가 펴진 영상의 이 비율 미만이면 믿지 않는다
INK_MIN = 0.005       # (15차) 입력 잉크가 이 비율 미만이면 글자 보존 점검을 하지 않는다 (거의 빈 종이)
INK_KEEP = 0.5        # (15차) 결과 잉크가 입력의 이 비율 미만으로 줄면 후처리를 되돌린다
AREA_KEEP = 0.25      # (15차) 결과 면적이 입력 종이 면적의 이 비율 미만이면 되돌린다 (7차 의 52×87 조각)
ISLAND_DARK = 0.6     # (9차) 검은 섬: 조명 추정이 종이 밝기의 이 배 미만
ISLAND_MAX = 0.15     # 검은 섬 최대 면적 (화면 비율)
ISLAND_SHARP = 0.22   # 검은 섬 윤곽 날카로움 문턱 (그림자 <= 0.19, 인쇄된 검은 도형 >= 0.25)
OBJ_CHROMA = 0.25     # 테두리 물체: 상대 채도 (max-min)/max 문턱
OBJ_WHITE = 0.3       # 테두리 물체: 창 안 '종이 흰색'(반사율 > 0.85) 비율이 이보다 낮으면 종이가 아니다
OBJ_WIN = 0.02        # 창 크기 (긴 변 비율, 밀도 창은 그 2배)
OBJ_MIN = 0.002       # 최소 면적 (화면 비율)
OBJ_PAPER = 0.95      # 덩어리의 이 비율 이상이 종이 마스크 안이면 문서 내용으로 보고 남긴다


@dataclass
class EnhanceInfo:
    border_frac: float = 0.0           # 배경 띠로 지운 면적 비율
    crease_frac: float = 0.0           # 구김·노이즈로 지운 약한 픽셀 비율
    speckles: int = 0                  # 지운 점 노이즈 덩어리 수
    crop: tuple | None = None          # (x0, y0, x1, y1), 원래 크기 기준
    fill_frac: float = 0.0             # 칠해진 면으로 살린 면적 비율
    objects_frac: float = 0.0          # 테두리 물체(손, 판, 클립, 무늬 바닥)로 지운 면적 비율
    cells: int = 0                     # 표 칸 음영으로 살린 칸 수
    graphic: float = 0.0               # (9차) 종이 색이 아닌 면적 비율 (그림 위주 문서 판정)
    rejected: bool = False             # (15차) 채택 전 점검에서 걸려 후처리를 되돌렸다
    ink_in: float = 0.0                # (15차) 입력 이진화의 잉크 비율
    ink_out: float = 0.0               # (15차) 결과 이진화의 잉크 비율
    transfer_frac: float = 0.0         # (22차) 지우지 않고 반사율을 그대로 옮긴 면적 비율
    residual_cells: int = 0            # (23차) 보정 잔여(면 분리가 만든 그림자 잔여)로 고친 그리드 칸 수
    types: list = field(default_factory=list)       # 자동 진단한 열화 유형 (diagnose.py)
    scores: dict = field(default_factory=dict)      # 유형별 점수
    notes: list = field(default_factory=list)


def _stroke_scale(lum: np.ndarray, border: np.ndarray) -> tuple[float, float]:
    """(획 두께, 글자 높이) px. 어두운 픽셀의 연결 성분마다 거리 변환 최댓값으로 획 두께를 잰다.

    작은 글씨는 성분(글자) 수가 많아 중앙값이 작은 글씨 쪽으로 기운다. 사진·그림만 있으면 값이 커져
    커널이 종전 크기(긴 변 비율)로 돌아간다. 잉크가 거의 없으면 (0, 0).
    """
    ink = ((lum < 0.5 * (INK_CORE + FAINT)) & (border == 0)).astype(np.uint8)
    if int(ink.sum()) < 64:
        return 0.0, 0.0
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    n, cc, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    widths, heights = [], []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 4:
            continue
        roi = cc[y:y + h, x:x + w] == i
        widths.append(2.0 * float(dt[y:y + h, x:x + w][roi].max()))
        heights.append(float(h))
    if not widths:
        return 0.0, 0.0
    # 중앙값이 아니라 낮은 분위(15%)를 쓴다: 크기가 섞인 페이지에서 작은 글씨 쪽에 맞춰야
    # 작은 글씨가 뭉개지지 않는다. 큰 글씨만 있는 페이지에서도 커널이 지나치게 작아지지 않는다.
    return float(np.percentile(widths, 15)), float(np.percentile(heights, 15))


def _transfer(r: np.ndarray, done: np.ndarray, keepout: np.ndarray, sw: float) -> tuple[np.ndarray, float]:
    """(22차) 종이가 아닌 나머지를 옮겨 적는다. 반환: (h, w, 4) [옮길 색 3 + 옮길 곳 1], 옮긴 면적 비율.

    D = 1 - (가장 어두운 채널의 반사율): 종이에서 벗어난 정도. D 가 TRANSFER_LO 아래면 종이, TRANSFER_HI 위면 반사율
    그대로, 사이는 섞는다 (경계가 무른 면이 계단 없이 종이로 이어진다). 옮길 곳은 D > TRANSFER_LO 인 '옅은 색' 덩어리:
    - 채널 차이 > TRANSFER_CHROMA 이고
    - 가장 밝은 채널이 종이 수준(> 1 - TRANSFER_TOP): 옅은 색 잉크는 빛을 한두 채널만 빼므로 한 채널은 종이처럼
      밝다. 남은 그림자·구김 음영은 모든 채널을 함께 어둡게 해서(푸른 그늘이라도) 이 조건을 넘지 못한다.
    - 글자 주변 색수차 테두리처럼 가는 것은 열기로 떼어 낸다.
    무채색 음영(구겨진 종이의 얼룩, 그늘)은 옮기지 않는다: 반사율만으로는 옅은 회색 면과 가를 수 없고, 옅은
    회색 칸은 표 칸(cells.py)이 선 비로 따로 찾는다. 이미 글자·면으로 처리한 곳(done)과 배경 띠 근처(keepout)는
    건드리지 않는다.
    """
    rc = np.clip(r, 0, 1)
    D = 1 - rc.min(axis=2)
    dev = (D > TRANSFER_LO) & ~keepout
    tint = dev & ((rc.max(axis=2) - rc.min(axis=2)) > TRANSFER_CHROMA) & (rc.max(axis=2) > 1 - TRANSFER_TOP)
    ko = _odd(max(5, 2.5 * sw))
    where = cv2.morphologyEx(tint.astype(np.uint8), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko))) > 0
    where &= ~done
    return np.concatenate([_paper_white(r), where[..., None].astype(np.float32)], axis=2), float(where.mean())


def _paper_white(r: np.ndarray) -> np.ndarray:
    """(22차) 종이에 가까운 반사율만 흰색으로: 가장 어두운 채널이 TRANSFER_LO 보다 덜 벗어나면 1, TRANSFER_HI 보다 더
    벗어나면 반사율 그대로, 사이는 섞는다. 채널을 같은 비율로 섞으므로 색조가 그대로 남는다."""
    rc = np.clip(r, 0, 1)
    D = 1 - rc.min(axis=2)
    t = np.clip((D - TRANSFER_LO) / (TRANSFER_HI - TRANSFER_LO), 0, 1)[..., None]
    return 1 - t * (1 - rc)


def _unsharp(img: np.ndarray, L: int, sw: float, amount: float) -> np.ndarray:
    """언샤프 마스크. 시그마와 세기는 획 두께에 맞춘다.

    가는 획(1~2px)에 σ≈1 블러를 걸면 획 양옆으로 흰·검은 헤일로가 생겨 작은 글씨가 오히려 뭉개진다.
    획이 얇을수록 시그마와 세기를 함께 줄인다.
    """
    sig = max(0.5, min(max(0.8, L / 2000), 0.55 * sw))
    amt = amount * min(1.0, max(0.4, sw / 2.5))
    blur = cv2.GaussianBlur(img, (0, 0), sig)
    return cv2.addWeighted(img, 1 + amt, blur, -amt, 0)


def _odd(k: int) -> int:
    k = max(3, int(k))
    return k if k % 2 else k + 1


def _poisson(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """기울기장 (gx, gy) 를 적분한다: 노이만 경계 조건의 푸아송 방정식을 DCT 로 푼다 (상수는 0)."""
    h, w = gx.shape
    div = gx.copy()
    div[:, 1:] -= gx[:, :-1]
    div += gy
    div[1:, :] -= gy[:-1, :]
    H, W = h + h % 2, w + w % 2           # cv2.dct 는 짝수 크기만 받는다
    d = np.zeros((H, W), np.float32)
    d[:h, :w] = div
    f = cv2.dct(d)
    yy, xx = np.mgrid[0:H, 0:W]
    den = (2 * np.cos(np.pi * yy / H) - 2) + (2 * np.cos(np.pi * xx / W) - 2)
    den[0, 0] = 1
    f /= den
    f[0, 0] = 0
    return cv2.idct(f)[:h, :w]


def fill_edges(fine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """인쇄된 면의 경계 (세로 경계 vx, 가로 경계 vy). fine 은 글자 획만 지운 작은 해상도 영상.

    칠해진 면   : 한두 픽셀에 끝나는 날카로운 계단, 문서 축에 맞은 곧은 가로·세로 선 (표 칸, 머리줄)
    그림자      : 넓게 퍼진 반그림자, 비스듬하거나 휜 경계
    """
    lg = np.log(fine.astype(np.float32) + 1)
    lum = lg.mean(axis=2)
    ax = np.zeros_like(lum)
    ax[:, :-1] = np.abs(np.diff(lg, axis=1)).max(axis=2)   # 밝기는 같고 색만 다른 면(하늘색)도 잡는다
    ay = np.zeros_like(lum)
    ay[:-1] = np.abs(np.diff(lg, axis=0)).max(axis=2)
    R = 4
    pad = np.pad(lum, R, mode="edge")
    spanx = np.abs(pad[R:-R, 2 * R:] - pad[R:-R, :-2 * R])
    spany = np.abs(pad[2 * R:, R:-R] - pad[:-2 * R, R:-R])
    ax = np.where(ax >= EDGE_SHARP * spanx, ax, 0)
    ay = np.where(ay >= EDGE_SHARP * spany, ay, 0)
    mx = cv2.dilate(ax, np.ones((3, 3), np.uint8))
    my = cv2.dilate(ay, np.ones((3, 3), np.uint8))
    sx = ((ax > EDGE_STEP) & (ax > EDGE_AXIS * my)).astype(np.uint8)
    sy = ((ay > EDGE_STEP) & (ay > EDGE_AXIS * mx)).astype(np.uint8)
    n = _odd(EDGE_LINE * max(lum.shape))
    # (24차) 곧은 경계가 맞닿은 수직 경계(명도 단계 띠의 칸 경계, 표의 세로 선)와 만나는 T 자 자리에서는 축 검사에
    # 걸려 몇 픽셀씩 끊긴다. 칸이 좁으면 끊긴 조각이 모두 EDGE_LINE 보다 짧아 띠의 위아래 경계를 통째로 잃었다.
    # 길이를 재기 전에 GAP 픽셀 이하의 틈은 잇는다 (경계 픽셀로 남기는 것은 여전히 원래 sx, sy 뿐이다).
    g = EDGE_GAP
    vx = cv2.morphologyEx(cv2.morphologyEx(cv2.dilate(sx, np.ones((1, 2), np.uint8)), cv2.MORPH_CLOSE, np.ones((g, 1), np.uint8)),
                          cv2.MORPH_OPEN, np.ones((n, 1), np.uint8)) & sx
    vy = cv2.morphologyEx(cv2.morphologyEx(cv2.dilate(sy, np.ones((2, 1), np.uint8)), cv2.MORPH_CLOSE, np.ones((1, g), np.uint8)),
                          cv2.MORPH_OPEN, np.ones((1, n), np.uint8)) & sy
    # 화면 끝에서 끝까지(양쪽 테두리 근처까지) 이어진 곧은 경계는 면이 아니라 날카로운 그림자나 종이 가장자리다
    # (인쇄된 면은 종이 여백 안에서 끝난다)
    for v, axis in ((vx, 0), (vy, 1)):
        m, cc, st, _ = cv2.connectedComponentsWithStats(v, 8)
        pad = EDGE_END * v.shape[axis]
        if axis == 0:
            a, b = st[1:, cv2.CC_STAT_TOP], st[1:, cv2.CC_STAT_TOP] + st[1:, cv2.CC_STAT_HEIGHT]
        else:
            a, b = st[1:, cv2.CC_STAT_LEFT], st[1:, cv2.CC_STAT_LEFT] + st[1:, cv2.CC_STAT_WIDTH]
        long_ = np.where((a <= pad) & (b >= v.shape[axis] - pad))[0] + 1
        if len(long_):
            v[np.isin(cc, long_)] = 0
    return vx, vy


def fill_regions(vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """면의 경계(vx | vy)로 둘러싸인 안쪽. 경계를 둑으로 보고 화면 테두리에서 채운 바깥과 가른다.

    인쇄된 면(표 칸, 머리줄, 음영 상자)은 날카로운 경계로 닫혀 있고, 그림자·구김은 열려 있거나 무르다.
    닫힌 안쪽은 조명이 아니라 '면'이므로 색을 그대로 보존해야 한다.
    """
    bar = cv2.dilate((vx | vy), np.ones((3, 3), np.uint8))
    # 열림(긴 커널)이 선 끝을 깎아 모서리가 1~3px 벌어진다. 그 틈으로 물이 새어 안쪽이 '바깥'이 되어 버린다.
    # 작은 닫힘으로 모서리만 잇는다 (너무 크면 열린 그림자 경계까지 닫혀 조명이 지워진다).
    ck = max(5, int(0.012 * max(bar.shape)) | 1)
    bar = cv2.morphologyEx(bar, cv2.MORPH_CLOSE, np.ones((ck, ck), np.uint8))
    h, w = bar.shape
    ff = bar.copy()
    m = np.zeros((h + 2, w + 2), np.uint8)
    for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if ff[y, x] == 0:
            cv2.floodFill(ff, m, (x, y), 2)
    return (ff != 2).astype(np.uint8)


def separate_fills(bg: np.ndarray, fine: np.ndarray, k: int, edges: tuple | None = None,
                   region: np.ndarray | None = None) -> tuple[np.ndarray, tuple]:
    """조명 추정 bg (글자 없는 밝기, 작은 해상도) 를 조명 S 와 면의 경계 마스크로 나눈다.

    bg 에는 그림자와 칠해진 면(회색·하늘색 칸)이 함께 남는다. 밝기만으로는 둘을 가를 수 없지만 경계가 다르다.
    Retinex 처럼 log bg 의 기울기 중 '면의 경계'만 0 으로 지우고 나머지를 다시 적분하면 그림자만 남은 조명 S 가 된다.
    경계는 모서리가 살아 있는 fine 에서 찾고, bg 의 닫힘(커널 k)이 모서리를 둥글린 만큼 넓혀 지운다.
    """
    vx, vy = fill_edges(fine) if edges is None else edges
    # (11차) 닫힘(k) 이 모서리를 둥글린 만큼만 넓혀야 한다. k//2(조명 커널의 절반, 2000px 에서 25px) 을
    # 넓히면 경계 마스크가 페이지 대부분을 덮어 기울기가 거의 다 지워지고, 조명 S 가 한 색으로 눌린다.
    # 그러면 면의 색이 tone 이 아니라 조명으로 넘어가 하얗게 날아간다.
    g = 2
    ex = cv2.dilate(vx, np.ones((g, 3), np.uint8))
    ey = cv2.dilate(vy, np.ones((3, g), np.uint8))
    lg = np.log(bg.astype(np.float32) + 1)
    gx = np.zeros_like(lg)
    gx[:, :-1] = lg[:, 1:] - lg[:, :-1]
    gy = np.zeros_like(lg)
    gy[:-1] = lg[1:] - lg[:-1]
    if region is not None:
        # (12차) 2차 적분: 면이라고 알아낸 곳의 경계만 지운다. 면이 아닌 곳(표 줄 안의 그림자진 종이)의
        # 기울기까지 지우면 조명이 그림자를 따라가지 못해 종이가 회색으로 남는다.
        ex = ex & (region > 0).astype(np.uint8)
        ey = ey & (region > 0).astype(np.uint8)
    gx[ex > 0] = 0
    gy[ey > 0] = 0
    # (11차) 닫힌 면의 안쪽은 조명이 아니다. 경계에서만 기울기를 지우면 안쪽의 기울기(그라데이션, 고른 회색)
    # 가 조명 S 에 남아 r = I/S ≈ 1 이 되며 면이 하얗게 날아간다. 안쪽의 기울기도 지워 S 를 평평하게 하면
    # 면의 색이 전부 tone(bg/shade) 으로 들어온다.
    inside = fill_regions(vx, vy)
    if region is not None:
        # 면(region) 안은 닫혀 있지 않아도 조명이 아니다: 면의 농담·그라데이션이 조명으로 새어 들어가면
        # 면 바깥의 조명 수준까지 틀어진다.
        inside = ((inside > 0) | (region > 0)).astype(np.uint8)
    if inside.any():
        gx[inside > 0] = 0
        gy[inside > 0] = 0
    S = np.stack([_poisson(gx[..., c], gy[..., c]) for c in range(3)], axis=2)
    # 적분은 상수를 정하지 못한다. 면의 안쪽을 지웠으면 전체 중앙값이 면 색에 걸려 종이가 면 색으로 나온다
    # (표가 페이지 대부분인 문서). 상수는 면 밖, 즉 종이 픽셀의 중앙값으로 맞춘다.
    paper_px = (inside == 0) if inside.any() else np.ones_like(lg[..., 0], bool)
    if paper_px.mean() >= 0.05:
        S += np.median((lg - S)[paper_px].reshape(-1, 3), axis=0)
    else:
        S += np.median((lg - S).reshape(-1, 3), axis=0)   # 대부분이 종이라 상수는 중앙값으로 맞춘다
    S = np.clip(np.exp(S) - 1, 1, 255)
    return S, (vx, vy)


_ZONE_LOG = None   # 디버그: (24차) 굵은 덩어리 넓히기 전후를 기록한다
_DEBUG = None      # 시험용: dict 를 넣으면 중간 마스크를 담는다
_FILL_LOG = None   # 디버그: 리스트를 넣으면 덩어리별 판정을 기록한다


def _drop_specks(m: np.ndarray, min_area: int) -> np.ndarray:
    """min_area 보다 작은 연결 성분만 지운다. 열림(opening) 과 달리 면의 가장자리 한 줄을 깎지 않는다."""
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    keep = np.zeros(n, np.uint8)
    keep[1:] = (st[1:, cv2.CC_STAT_AREA] >= min_area)
    return keep[cc]


def _holes(m: np.ndarray) -> np.ndarray:
    """m 에 둘러싸인 안쪽(화면 테두리와 이어지지 않은 빈틈). 면 위의 글자 자리처럼 면에 완전히 닫인 곳이다."""
    h, w = m.shape
    ff = (m == 0).astype(np.uint8)
    pad = np.zeros((h + 2, w + 2), np.uint8)
    for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if ff[y, x] == 1:
            cv2.floodFill(ff, pad, (x, y), 2)
    return (ff == 1).astype(np.uint8)


def _box(c):
    ys, xs = np.nonzero(c)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(ys) else None


def _fill_comp(ctx: dict, comp: np.ndarray, label: str) -> tuple[np.ndarray, str, np.ndarray]:
    """면 후보 덩어리 하나를 검사해 (면 픽셀, 사유, 면 색) 를 돌려준다. 면이 아니면 빈 comp.

    면의 조건 (12차):
      - 조명 추정(illum) 에도 남는다. 글자 획은 닫힘 커널보다 가늘어 illum 에서 사라진다.
      - 색이 있는 픽셀(Lab 색도) 이거나, 그 자리의 조명(면 바로 바깥의 조명을 안으로 퍼준 것)보다 FILL_STEP
        만큼 더 어둡다. 그림자진 종이는 바깥도 함께 어두우므로 조명을 따라가고 여기서 걸러진다.
      - 화면 테두리에서 들어오지 않는다 (손·머리카락·옷·책상).
      - 둘레가 찾은 '면의 경계'와 겹친다 (그림자의 무른 경계와 가른다).
    면 색은 종이 = 1 인 반사율. 면 안의 조명은 바깥의 조명을 그대로 이어온 것으로 보아 그림자진 면도 고른 색이 된다.
    """
    fine, shade, depth_i, chroma, near, frame = (ctx[k] for k in ("fine", "shade", "depth_i", "chroma", "near", "frame"))
    depth_b = ctx["depth_b"]
    h, w = comp.shape
    bl = ctx["bl"]
    empty = np.zeros_like(comp)

    def done(c, why, col=None):
        if _FILL_LOG is not None:
            m = c > 0
            st = None
            if m.any():
                st = (round(float(np.median(depth_b[m])), 2), round(float(np.median(depth_i[m])), 2),
                      round(float(np.median(chroma[m])), 1))
            _FILL_LOG.append((label, why, int(m.sum()), _box(c), st))
        return c, why, col

    m = comp > 0
    if m.sum() < 20:
        return done(empty, "small")
    # (11차) 면이 화면 테두리를 따라 얇게 붙어 있으면 종이 밖의 배경(책상, 다른 종이)이다. 닫힌 면은 아무리
    # 커도 면이고(표가 페이지 대부분을 덮는 문서) 그림자진 여백과 이어져 테두리에 닿을 수도 있으므로, 크기나
    # 테두리 접촉이 아니라 '안쪽으로 얼마나 들어왔는가'로 거른다.
    iy, ix = int(0.15 * h), int(0.15 * w)
    inner = np.zeros_like(comp)
    inner[iy:h - iy, ix:w - ix] = 1
    # (12차) 화면 테두리에 닿지 않은 면(펴진 페이지의 가장자리에 있는 색 띠·표)은 안쪽 15% 바깥이라도 면이다.
    # 테두리에서 들어온 것만 배경으로 본다.
    touches = (cv2.dilate(comp, np.ones((5, 5), np.uint8)) > 0) & (frame > 0)
    if touches.any() and (comp & inner).sum() <= 0.2 * comp.sum():
        return done(empty, "border")
    # 글자 획(제목의 굵은 글자)은 종이보다 어두운 색 덩어리지만 조명 추정에서 사라진다. 면은 남는다.
    stroke = depth_b - depth_i
    # 면 안의 조명: 면 바로 바깥(경계의 평평한 띠를 넘어선 4~7px 바깥)의 조명을 안으로 부드럽게 퍼준다.
    # 그림자가 면을 지나가도 면 색은 고르게 나온다.
    ys, xs = np.nonzero(m)
    ww, hh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    ring = ((cv2.dilate(comp, np.ones((15, 15), np.uint8)) > 0) & ~(cv2.dilate(comp, np.ones((9, 9), np.uint8)) > 0))
    ring = ring.astype(np.float32)
    if ring.sum() < 4:
        return done(empty, "isolated")
    mr = bl(ring, 2.0)
    s_out = np.stack([bl(shade[..., c] * ring, 2.0) / np.maximum(mr, 1e-6) for c in range(3)], axis=2)
    s_out = np.where((mr > 0.05)[..., None], s_out, 0.0)
    fallback = np.median(s_out[ring > 0].reshape(-1, 3), axis=0) if (ring > 0).any() else np.ones(3, np.float32)
    # 바깥 조명을 안으로 퍼 줄 때는 가까운 고리가 있는 동안은 그것을 쓰고, 면의 한가운데처럼 고리가 멀어져
    # 고리의 값이 거의 닿지 않는 곳(정규화 컨볼루션의 분모가 작다)만 더 넓은 창으로 받는다. 길쭉한 면(표의
    # 머리줄)의 가운데를 고리 전체의 중앙값으로 메우면 면의 어두운 쪽(그림자 속)까지 밝은 쪽 조명으로
    # 계산되어 면 색에 얼룩이 생긴다.
    sig_o = max(4.0, min(ww, hh) / 4.0)
    s_in = np.zeros_like(s_out)
    have = np.zeros(ring.shape, bool)
    sig = sig_o
    while True:
        den = bl(ring, sig)
        ok = (den > 0.02) & ~have
        if ok.any():
            v = np.stack([bl(s_out[..., c] * ring, sig) / np.maximum(den, 1e-6) for c in range(3)], axis=2)
            s_in[ok] = v[ok]
            have |= ok
        if (have | (comp == 0)).all() or sig > max(w, h):
            break
        sig *= 2
    s_in = np.where(have[..., None], s_in, fallback)
    tin = fine.astype(np.float32) / np.maximum(s_in, 1.0)          # 그 자리의 조명을 빼면 면의 반사율
    # 무색 덩어리는 경계를 사이에 두고 반사율이 떨어져야 면이다. 그림자의 어두운 부분(후보 문턱 근처)은
    # 경계 양옆이 거의 같아서 여기서 걸러진다.
    known = ctx["known"]
    trusted = known is not None and (m & (known > 0)).sum() >= 0.5 * m.sum()
    if np.median(chroma[m]) < FILL_CHROMA and not trusted:
        rp = ring > 0
        if rp.sum() >= 4 and (np.median(tin.min(axis=2)[rp]) - np.median(tin.min(axis=2)[m])) < FILL_STEP:
            return done(empty, "flat")
    # 픽셀별 문턱은 면의 보통 어두움에 맞춘다: 옅은 면(연회색 칸)은 조명 추정의 2% 오차에도 문턱을 넘지 못해
    # 구멍이 생기고, 진한 면 옆의 그림자는 여전히 걸린다.
    step_med = float(np.median((1 - tin.min(axis=2))[m]))
    # 조명 추정에서 사라진 어두움은 그 자리의 조명보다 FILL_INK 만큼 어두울 때만 글자다. 그림자 속의 얇은 면은
    # 닫힘 커널에 지워져 글자처럼 보이지만 조명을 빼면 면의 밝기다.
    ink = (stroke > FILL_STROKE) & ((1 - tin.min(axis=2)) >= FILL_INK)
    fillpx = ((chroma >= FILL_CHROMA) | ((1 - tin.min(axis=2)) >= min(FILL_STEP, 0.5 * step_med))) & ~ink
    if trusted:
        fillpx = fillpx | ((known > 0) & m)
    comp = _drop_specks(comp & fillpx.astype(np.uint8), 4)
    if not comp.any():
        return done(comp, "shadow")
    # 글자 획을 뺀 뒤에도 덩어리가 글자(획)이면 면이 아니다. 색 띠 바로 위에 붙은 글자 줄과 한 조각이 되어도
    # 글자 픽셀은 이미 빠졌으므로 색 띠는 살아 남는다.
    if np.median(stroke[comp > 0]) > FILL_STROKE:
        return done(empty, "stroke")
    ys, xs = np.nonzero(comp > 0)
    ww, hh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    m = comp > 0
    m = comp > 0
    # 화면 테두리에서 들어온 것(손, 머리카락, 옷, 책상)은 종이에 인쇄된 면이 아니다.
    # 침식의 기본 테두리 처리는 화면 밖을 채운 것으로 보아 가장자리 줄을 깎지 않는다. 테두리에 닿았는지
    # 재려면 화면 밖을 비어 있는 것으로 보아야 한다.
    perim = m & ~(cv2.erode(comp, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0)
    if (perim & (frame > 0)).sum() > FILL_FRAME * perim.sum():
        return done(empty, "frame")
    # 얇고 곧은 띠(장식 줄)는 둘레가 모두 긴 변이라, 한쪽 가장자리 위에 글자가 붖어 경계를 못 찾으면 둘레의
    # 절반을 잃는다. 띠가 길고 빈틈이 없으면(그림자 덩어리는 뭉툭하다) 요구 비율을 낮춘다.
    thin = (min(ww, hh) <= 5) and (comp.sum() >= 0.7 * ww * hh)
    if near[perim].mean() < (0.5 * FILL_EDGE if thin else FILL_EDGE):
        return done(empty, "edge")
    # 경계를 못 찾은 쪽(머리줄 끝)으로 조명이 새면 덩어리가 삐져나온다: 맞닿은 경계들의 범위로 자른다.
    # 경계가 덩어리의 한쪽 모서리에만 있으면 그 상자로 자르면 면이 거의 사라지므로(12차) 절반 이상이 남을 때만 자른다.
    x0, y0 = max(0, xs.min() - 3), max(0, ys.min() - 3)
    x1, y1 = min(w, xs.max() + 4), min(h, ys.max() + 4)
    ey, exn = np.nonzero(near[y0:y1, x0:x1])
    if len(ey) and len(exn):
        box = np.zeros_like(comp)
        box[y0 + ey.min():y0 + ey.max() + 1, x0 + exn.min():x0 + exn.max() + 1] = 1
        if (comp & box).sum() >= 0.5 * comp.sum():
            comp = comp & box
    if not comp.any():
        return done(comp, "box")
    # (11차) 면 색은 덩어리 안에서도 부드럽게 바뀐다(그라데이션, 음영 칸, 지도의 농담). 덩어리 안 정규화
    # 컨볼루션으로 글자를 걷어 내고 그 변화는 남긴다. 메운 구멍(글자 자리)은 색 계산에서는 뺀다: 글자의
    # 어두움이 번져 글자 주변의 면 색이 어두워진다.
    m = ((comp > 0) & ~ink).astype(np.float32)
    if m.sum() < 0.5 * (comp > 0).sum():
        m = (comp > 0).astype(np.float32)
    sig = max(1.0, min(ww, hh) / 6.0)
    num = cv2.GaussianBlur(tin * m[..., None], (0, 0), sig)
    den = cv2.GaussianBlur(m, (0, 0), sig)[..., None]
    c = np.where(den > 1e-3, num / np.maximum(den, 1e-6), 1.0)
    # 번진 얼룩은 면보다 옅다: 국소 면 깊이(1 - c)의 FILL_DEPTH 이상 어두운 픽셀만 면으로 칠한다
    depth = 1 - c.min(axis=2)
    comp = _drop_specks(comp & (depth_b >= FILL_DEPTH * np.maximum(depth, 1e-3)).astype(np.uint8), 4)
    # 면 위의 글자 주변(번진 가장자리)이나 면의 옅은 부분은 글자·얼룩으로 빠졌지만 면이다. 구멍과 홈을 메운다:
    # 후보 픽셀 중 면의 보통 어두움의 30% 는 되는 곳만(그림자는 조명을 빼면 거의 1 이라 걸린다). 가느다란 덩어리(글줄)는 메우면 글자가 면에
    # 붙어 사라지므로 안쪽에 여유가 있는 면만 메운다.
    if comp.any() and cv2.distanceTransform(comp, cv2.DIST_L2, 5).max() >= 3.0:
        # 면에 완전히 닫인 빈틈(면 위의 글자)은 면으로 본다. 글자 자리를 비워 두면 2차 적분에서 조명이 글자를
        # 따라가 글자가 지워진다.
        # 면보다 밝은 구멍(회색 상자의 흰 글자)은 면이 아니라 글자다: 메우지 않는다. 작은 해상도에서 흰
        # 글자는 면보다 조금 밝은 정도로만 남으므로 어두움 문턱만으로는 가를 수 없다.
        deep = ((1 - tin.min(axis=2)) >= 0.3 * step_med).astype(np.uint8)
        lvl = float(np.median(tin.min(axis=2)[comp > 0]))
        deep &= (tin.min(axis=2) <= lvl + 0.03).astype(np.uint8)
        comp = comp | (_holes(comp) & deep)
        comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)) & ctx["cand"] & deep
    return done(comp, "fill" if comp.any() else "shallow", c)


def fill_layer(bg: np.ndarray, shade: np.ndarray, edges: np.ndarray, illum: np.ndarray,
               known: np.ndarray | None = None) -> np.ndarray:
    """칠해진 면의 색 (종이 = 1). 면 후보 = 조명 보정 결과가 종이보다 TONE_MIN 넘게 어두운 덩어리.

    적분이 경계를 다 못 잡으면 그림자 일부가 면처럼 새어 나온다 (얼룩). 그래서 덩어리마다 _fill_comp 의
    검사를 통과한 픽셀만 면으로 칠하고, 색은 덩어리 안에서 부드럽게 따라간다(그라데이션 보존).
    후보는 찾은 경계에서 잘라 조각별로 본다: 그림자가 표·머리줄에 붙어 한 덩어리가 되어도 표는 면, 그림자는
    따로 심사된다. illum 은 estimate_background 의 조명 추정 bg (글자 획이 사라진 밝기)이다. known 은 1차에서
    면으로 인정한 픽셀(2차 적분용)이다: 2차에서는 조명이 바뀌어 옅은 면이 문턱 아래로 떨어질 수 있으므로 이미
    인정한 면은 다시 심사하지 않고 색만 다시 구한다.
    """
    t = np.clip(bg.astype(np.float32) / np.maximum(shade, 1.0), 0, 1)
    # (11차) 조명 추정(bg) 이 넓은 면의 농담을 조명으로 삼켜 t ≈ 1 이 되면 면이 후보조차 되지 못한다.
    # 종이 수준(전체의 밝은 90% 분위) 대비 어두운 곳을 따로 후보로 넣는다. 그림자도 어둡지만 경계가 무르므로
    # '둘레가 면의 경계와 겹치는가' 검사에서 걸러진다. 두 후보를 한 덩어리로 합치면 그림자가 면에 붙어
    # 면 색을 흐리게 만들므로 따로따로 돌린 뒤 합친다.
    paper_lvl = np.percentile(bg.reshape(-1, 3), 90, axis=0)
    tb = np.clip(bg.astype(np.float32) / np.maximum(paper_lvl, 1.0), 0, 1)
    cand_t = ((1 - t.min(axis=2)) > TONE_MIN).astype(np.uint8)
    cand_b = ((1 - tb.min(axis=2)) > TONE_MIN).astype(np.uint8)
    # (12차) 종이 수준 대비 어두움. 조명 추정(illum) 쪽에는 글자 획이 사라지고 면만 남는다.
    lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = np.median(lab[lab[..., 0] >= np.percentile(lab[..., 0], 50)].reshape(-1, 3), axis=0)
    h, w = t.shape[:2]
    frame = np.zeros((h, w), np.uint8)
    frame[:2] = frame[-2:] = 1
    frame[:, :2] = frame[:, -2:] = 1
    near = cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0
    cand_all = ((cand_t | cand_b) > 0).astype(np.uint8)
    chroma = np.hypot(lab[..., 1] - ref[1], lab[..., 2] - ref[2])
    ctx = {"fine": bg, "shade": shade, "depth_b": 1 - tb.min(axis=2),
           "depth_i": 1 - np.clip(illum.astype(np.float32) / np.maximum(paper_lvl, 1.0), 0, 1).min(axis=2),
           "chroma": chroma,
           "near": near, "frame": frame, "cand": cand_all, "known": known,
           "bl": lambda x, sig: cv2.GaussianBlur(x.astype(np.float32), (0, 0), sig)}
    out = np.ones_like(t)
    colored = (chroma >= FILL_CHROMA).astype(np.uint8)
    for cand, label in ((cand_t, "t"), (cand_b, "b")):
        # 남은 글자 얼룩(굵은 제목)을 떼어 낸다. 열림은 면 가장자리 2px 도 깎으므로 조각을 키울 때는 열림 전 후보로 채운다.
        core = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        # 얇고 긴 색 띠(장식 줄, 형광펜)는 5x5 열림에 지워진다. 색이 있고 한 줄로 길게 이어진 것만 살린다.
        line = np.zeros_like(core)
        for ker in (cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)), cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7))):
            line |= cv2.morphologyEx(cand, cv2.MORPH_OPEN, ker) & colored
        core |= line
        n, cc = cv2.connectedComponents(core, 8)
        for i in range(1, n):
            comp0 = (cc == i).astype(np.uint8)
            # 경계(과 그 주변 띠)에서 조각을 낸다. 조각은 경계 띠만큼 다시 키워 면 가장자리가 빠지지 않게 한다.
            n2, cc2 = cv2.connectedComponents(comp0 & (~near).astype(np.uint8), 8)
            for j in range(1, n2):
                piece = cv2.dilate((cc2 == j).astype(np.uint8), np.ones((7, 7), np.uint8)) & cand.astype(np.uint8)
                comp, _why, c = _fill_comp(ctx, piece, label)
                if comp.any():
                    sel = comp > 0
                    out[sel] = np.minimum(out[sel], np.clip(c, 0, 1)[sel])
            # 얇은 색 띠는 띠 자체를 조각으로 한다: 바로 위에 붙은 글자 줄의 경계 근처로 제외되지 않게.
            n3, cc3 = cv2.connectedComponents(line & comp0, 8)
            for j in range(1, n3):
                piece = cv2.dilate((cc3 == j).astype(np.uint8), np.ones((5, 5), np.uint8)) & cand.astype(np.uint8)
                comp, _why, c = _fill_comp(ctx, piece, label)
                if comp.any():
                    sel = comp > 0
                    out[sel] = np.minimum(out[sel], np.clip(c, 0, 1)[sel])
    # (13차) 연한 면(민트 칸 따위)은 색도가 문턱 부근이라 일부 픽셀만 면으로 인정되고 나머지는 종이로 남는다.
    # 그러면 한 칸이 회색 조각으로 얼룩진다. 면과 같은 색도(a, b) 의 픽셀까지 면으로 보고 면 색을 넓혀 준다.
    # 종이는 색도가 거의 0 이라 딸려 들어가지 않고, 글자는 어두워서 색을 받아도 글자로 남는다.
    mask = (out.min(axis=2) < 1 - 1e-6).astype(np.float32)
    if mask.any():
        sig = 0.012 * max(out.shape[:2])
        den = cv2.GaussianBlur(mask, (0, 0), sig)
        num = cv2.GaussianBlur(lab[..., 1:3].astype(np.float32) * mask[..., None], (0, 0), sig)
        fab = num / np.maximum(den[..., None], 1e-3)
        sim = np.hypot(lab[..., 1] - fab[..., 0], lab[..., 2] - fab[..., 1])
        tnum = cv2.GaussianBlur(out * mask[..., None], (0, 0), sig)
        tone_near = tnum / np.maximum(den[..., None], 1e-3)
        # 면보다 밝은 픽셀(회색 칸 안의 흰 글자)은 면이 아니다: 색도가 같아도 밝기로 가른다.
        fill_l = cv2.GaussianBlur(lab[..., 0] * mask, (0, 0), sig) / np.maximum(den, 1e-3)
        extra = (sim < FILL_HUE) & (den > 0.35) & (mask < 0.5) & (lab[..., 0] <= fill_l + 14)
        out[extra] = np.minimum(out[extra], np.clip(tone_near[extra], 0, 1))
    return out


def dark_islands(bg: np.ndarray, small: np.ndarray) -> np.ndarray:
    """(9차) 조명 추정 bg 에 남은 '검은 섬' 마스크 (작은 해상도). 섬 = bg 밝기가 종이(75% 분위)의 ISLAND_DARK 배
    미만인 덩어리 중 화면 테두리에 닿지 않고, 면적이 ISLAND_MAX 이하이며, 윤곽의 날카로움(경계에서 한 픽셀
    log 밝기 차 / 양옆 4픽셀 차, 중앙값)이 ISLAND_SHARP 이상인 것.
    잰 값: 카메라 0.25~0.42, 그림자(13, 01, 18, d03, d04)는 모두 테두리에 닿고 0.04~0.19."""
    ks = _odd(STROKE * max(small.shape[:2]) * 1.5)
    fine = cv2.medianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE,
                                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))), 3)
    lum = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = (lum < ISLAND_DARK * np.percentile(lum, 75)).astype(np.uint8)
    out = np.zeros_like(m)
    if not m.any():
        return out
    lg = np.log(cv2.cvtColor(fine, cv2.COLOR_BGR2GRAY).astype(np.float32) + 1)
    R = 4
    pad = np.pad(lg, R, mode="edge")
    sp = np.maximum(np.abs(pad[R:-R, 2 * R:] - pad[R:-R, :-2 * R]), np.abs(pad[2 * R:, R:-R] - pad[:-2 * R, R:-R]))
    g1 = np.maximum(np.abs(cv2.Sobel(lg, cv2.CV_32F, 1, 0, ksize=1)), np.abs(cv2.Sobel(lg, cv2.CV_32F, 0, 1, ksize=1))) / 2
    ratio = g1 / np.maximum(sp, 1e-3)
    hh, ww = m.shape
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, 8)
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if a < 0.002 * m.size or a > ISLAND_MAX * m.size:
            continue
        if x <= 1 or y <= 1 or x + bw >= ww - 1 or y + bh >= hh - 1:
            continue
        comp = (cc == i).astype(np.uint8)
        ring = ((cv2.dilate(comp, np.ones((3, 3), np.uint8)) - comp) > 0) & (sp > 0.1)
        if ring.any() and np.median(ratio[ring]) >= ISLAND_SHARP:
            out[comp > 0] = 1
    return cv2.dilate(out, np.ones((3, 3), np.uint8))


def estimate_background(img: np.ndarray, kernel: float = BG_KERNEL, scale: float = 0.25,
                        fills: bool = True, grid_out: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """채널마다 '글자 없는 종이 밝기' bg, 거기서 칠해진 면을 뺀 조명 shade, 면 색 tone (종이 = 1) 을 원래 크기로 돌려준다.

    fills=False 면 shade = bg (칠해진 면도 조명으로 보고 지운다, 7차 첫 버전).
    grid_out: 리스트를 주면 보정 잔여 칸 지도(residual_grid)를 덧붙인다.
    """
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    k = _odd(kernel * max(small.shape[:2]))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, ker)
    bg = cv2.medianBlur(bg, _odd(k // 2))
    # (시도 후 제외) 커널보다 큰 검은 도형은 닫힘으로 메워지지 않아 '어두운 조명'으로 보이고 속이 하얗게 빈다.
    # 큰 커널 추정으로 메우면 검은 도형은 살지만, 깊은 그림자(13: 종이 밝기의 34%)도 같은 규칙에 걸려
    # 그림자 경계에 검은 띠가 생겼다. 밝기만으로는 둘을 가를 수 없어 그림자 제거를 택했다.
    k2 = _odd(LARGE_KERNEL * max(small.shape[:2]))
    # 종이와 색도(a, b)가 다른 곳(색 도형, 사진)은 조명이 아니라 내용이다: 그 자리의 조명은 주변 종이에서
    # 정규화 컨볼루션으로 채운다. 그림자는 색도를 거의 바꾸지 않으므로 그대로 조명으로 남는다.
    lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    bright = lab[..., 0] >= np.percentile(lab[..., 0], 50)
    ref = np.median(lab[bright], axis=0)
    ab = np.hypot(lab[..., 1] - ref[1], lab[..., 2] - ref[2])
    # (22차) 옅은 색(메모지, 연한 하늘색 칸, 번진 형광펜)은 색도 거리가 22 보다 작아 조명으로 흡수되고 하얗게 지워졌다.
    # 그림자와는 '어두워진 만큼에 비해 색이 얼마나 변했나' 로 가른다 (그림자: 크게 어두워지고 색은 조금).
    dL = np.maximum(ref[0] - lab[..., 0], 0)
    paper = ((ab < PAPER_AB) & ~(ab > np.maximum(PALE_AB, PALE_RATIO * dL))).astype(np.float32)
    # (9차) 검은 섬: 커널보다 큰 검은 도형(카탈로그의 카메라)은 닫힘으로 메워지지 않아 조명처럼 보인다.
    # 그림자와의 차이: 그림자는 화면 밖의 물체가 드리워 테두리에서 들어오고 반그림자로 윤곽이 무르다.
    # 테두리에 닿지 않고 윤곽이 날카로운 어두운 섬만 내용으로 보고, 그 자리의 조명은 주변 종이에서 채운다.
    paper[dark_islands(bg, small) > 0] = 0
    if 0.2 < paper.mean() < 0.999:
        sig = k2 / 3
        num = cv2.GaussianBlur(bg.astype(np.float32) * paper[..., None], (0, 0), sig)
        den = cv2.GaussianBlur(paper, (0, 0), sig)[..., None]
        fill = num / np.maximum(den, 1e-3)
        bg = np.where(paper[..., None] > 0, bg.astype(np.float32), fill).clip(0, 255).astype(np.uint8)
    if fills:
        ks = _odd(STROKE * max(small.shape[:2]) * 1.5)   # 글자 획만 지우는 작은 닫힘: 작은 칸과 모서리가 남는다
        fine = cv2.medianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE,
                                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))), 3)
        shade, (vx, vy) = separate_fills(bg, fine, k)
        tone = fill_layer(fine, shade, vx | vy, bg)
        keep = cv2.dilate((tone.min(axis=2) < 1).astype(np.uint8), np.ones((7, 7), np.uint8))
        shade, (vx, vy) = separate_fills(bg, fine, k, (vx & keep, vy & keep), region=keep)
        tone = fill_layer(fine, shade, vx | vy, bg, known=(tone.min(axis=2) < 1).astype(np.uint8))
        shade, cmap = residual_grid(bg, shade, tone)
        if grid_out is not None:
            grid_out.append(cmap)
    else:
        shade, tone = bg.astype(np.float32), np.ones(bg.shape, np.float32)
    up = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
    return up(bg), up(shade), up(tone)


def residual_grid(bg: np.ndarray, shade: np.ndarray, tone: np.ndarray,
                  grid: int = RESID_GRID) -> tuple[np.ndarray, np.ndarray]:
    """(23차) 보정 후 남은 부분을 그리드로 찾아 고친다. 반환: (고친 shade, 칸 지도 (gh, gw): 0 정상 / 1 잔여 / 2 고른 면).

    면 분리(separate_fills)는 bg 의 계단 중 '면의 경계'를 지우고 다시 적분한다. 강한 그림자의 날카로운 경계를 면의
    경계로 잘못 지우면 그림자 쪽 조명이 들어 올려지는데(shade > bg), 면 색(tone)은 붙지 않아 그 자리 반사율이 0.7~0.9 로
    남는다 (cv19_09: 페이지 왼쪽 위 쐐기에만). 이런 잔여는 페이지 전체가 아니라 일부에만 생기므로 칸마다 따진다.
      - 칸의 q = bg/shade 중앙값 (면 색이 붙은 화소는 뺀다). q 가 1 에서 RESID_DEV 넘게 벗어나면 '면 분리가 조명을
        바꿨는데 면 색으로 설명되지 않는' 칸이다.
      - 이어진 잔여 칸 덩어리의 q 범위가 RESID_SPREAD 보다 크면 조명 잔여다: 적분이 만든 기울기가 남는다.
        인쇄된 면은 한 색이라 q 가 고르다 — 이런 덩어리는 내용으로 보고 그대로 둔다.
    조명 잔여 칸(과 이웃 한 칸, 부드럽게)은 면 분리 전의 bg 를 조명으로 쓴다. bg 는 그림자 경계를 그대로 따른다.
    면 색(tone)이 붙은 화소는 건드리지 않는다: 그림자 속의 진짜 칠한 면은 면 분리 조명으로 나눠야 색이 남는다.
    잔여 칸 안의 표 칸은 그림자를 뺀 영상에서 다시 찾는다 (enhance 의 table_cells).
    """
    h, w = bg.shape[:2]
    s = max(4, int(np.ceil(max(h, w) / grid)))
    gh, gw = -(-h // s), -(-w // s)
    q = (bg.astype(np.float32) / np.maximum(shade, 1.0)).mean(axis=2)
    filled = tone.min(axis=2) < 1 - TONE_MIN / 2
    qm = np.ones((gh, gw), np.float32)
    for i in range(gh):
        for j in range(gw):
            sl = (slice(i * s, (i + 1) * s), slice(j * s, (j + 1) * s))
            free = ~filled[sl]
            if free.mean() > 0.5:
                qm[i, j] = float(np.median(q[sl][free]))
    dev = (np.abs(qm - 1) > RESID_DEV).astype(np.uint8)
    cmap = np.zeros((gh, gw), np.uint8)
    n, cc = cv2.connectedComponents(dev, connectivity=8)
    for k in range(1, n):
        comp = cc == k
        cmap[comp] = 1 if float(qm[comp].max() - qm[comp].min()) > RESID_SPREAD else 2
    resid = (cmap == 1).astype(np.uint8)
    if not resid.any():
        return shade, cmap
    resid = cv2.dilate(resid, np.ones((3, 3), np.uint8))
    m = cv2.resize(resid.astype(np.float32), (gw * s, gh * s), interpolation=cv2.INTER_NEAREST)[:h, :w]
    m = cv2.GaussianBlur(m, (0, 0), s / 2)
    m = np.where(filled, 0, m)[..., None]   # 면 색이 붙은 화소는 면 분리 조명을 그대로 쓴다 (그림자 속 하늘색 머리줄)
    return shade * (1 - m) + bg.astype(np.float32) * m, cmap


def border_background(bg: np.ndarray, dist: float = BG_DIST, band: float = BG_BAND) -> np.ndarray:
    """dewarp 뒤 가장자리에 남은 배경(책상, 천, 옆 물체) 마스크. bg 는 estimate_background 결과."""
    h, w = bg.shape[:2]
    lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    # (11차) 기준색은 화면 중앙이 아니라 '가장 밝은 큰 면', 즉 종이다. 표가 페이지 대부분을 덮으면 중앙이
    # 회색 면이 되고, 종이인 흰 여백이 기준과 달라 배경 띠로 몰린다. 그러면 면 전체가 배경에 닿은 것으로
    # 보려 지워진다. 밝은 쪽(종이)을 기준으로 잡으면 어두운 배경(책상)만 배경 띠로 남는다.
    L0 = lab[..., 0]
    bright = L0 >= np.percentile(L0, 70)
    ref = np.median(lab[bright].reshape(-1, 3), axis=0) if bright.any() else \
        np.median(lab.reshape(-1, 3), axis=0)
    d = np.sqrt((0.35 * (lab[..., 0] - ref[0])) ** 2 + (lab[..., 1] - ref[1]) ** 2 + (lab[..., 2] - ref[2]) ** 2)
    m = (d > dist).astype(np.uint8)
    # 가장자리 띠 안에서만, 화면 테두리에 닿은 덩어리만
    bh, bw = int(band * h), int(band * w)
    inner = np.zeros_like(m)
    inner[bh:h - bh, bw:w - bw] = 1
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        touches = x == 0 or y == 0 or x + ww >= w or y + hh >= h
        if not touches or area < 0.002 * h * w:
            continue
        comp = lab_cc == i
        if (comp & (inner > 0)).sum() > 0.2 * area:  # 안쪽 깊숙이 들어온 것은 배경 띠가 아니다 (사진, 색 상자)
            continue
        out[comp] = 1
    return out


def border_objects(img: np.ndarray, r: np.ndarray, scale: float = 0.25, paper: np.ndarray | None = None) -> np.ndarray:
    """dewarp 뒤 화면 테두리로 들어온 '문서 아닌 물체'(손, 판, 클립, 돌 무늬 바닥) 마스크.

    두 단서를 쓴다. 둘 다 조명에 불변이라 그림자는 걸리지 않는다.
      - 상대 채도 (max-min)/max: 무채색 그림자는 세 채널을 같은 배율로 줄이므로 값이 그대로다.
        종이·검은 글씨는 0 근처, 손·파란 판·플라스틱 클립은 크다.
      - 반사율 r 에서 '종이 흰색' 픽셀의 넓은 창 비율: 종이는 글자가 빽빽해도 창(긴 변의 2·OBJ_WIN)의
        절반 넘게가 흰 바탕이다 (20장 안쪽 1% 분위 0.33~0.66). 키보드·클립·어두운 판은 이 비율이 낮다.
    테두리에 닿은 덩어리만 물체로 본다. 색 덩어리가 마주 보는 두 변에 다 닿으면 문서의 색 띠로 보고 남긴다.
    (9차) 종이 마스크(paper)가 있으면, 덩어리의 OBJ_PAPER 이상이 마스크 안인 것은 문서 내용(명함의 파란 모서리,
    잡지의 색 원, 전단지의 색 바탕)으로 보고 남긴다. 종이 위에 놓인 집게·손가락도 남지만, 인쇄물을 지우는 손해가
    더 크다 (비대칭 비용). 종이 밖으로 걸친 물체(책상 소품, 휴대폰)만 지운다.
    """
    h, w = img.shape[:2]
    sw, sh = max(8, int(w * scale)), max(8, int(h * scale))
    im = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    rs = cv2.resize(np.clip(r, 0, 1.2), (sw, sh), interpolation=cv2.INTER_AREA)
    k = _odd(OBJ_WIN * max(sw, sh))
    rel = (im.max(2) - im.min(2)) / np.maximum(im.max(2), 1)
    col = (cv2.blur((rel > OBJ_CHROMA).astype(np.float32), (k, k)) > 0.5).astype(np.uint8)
    white = (rs.mean(2) > 0.85).astype(np.float32)
    tex = (cv2.blur(white, (2 * k + 1, 2 * k + 1)) < OBJ_WHITE).astype(np.uint8)
    ps = None if paper is None else cv2.resize(paper.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    out = np.zeros((sh, sw), np.uint8)
    for m, need_one_side in ((col, True), (tex, False)):
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        n, cc, st, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            x, y, ww, hh, area = st[i]
            if area < OBJ_MIN * sw * sh:
                continue
            l, t, rr, b = x == 0, y == 0, x + ww >= sw, y + hh >= sh
            if not (l or t or rr or b):
                continue
            if need_one_side and ((l and rr) or (t and b)):
                continue
            comp = cc == i
            if ps is not None and ps[comp].mean() >= OBJ_PAPER:
                continue
            out[comp] = 1
    out = cv2.dilate(out, np.ones((3, 3), np.uint8))
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST)


def border_from_paper_mask(paper: np.ndarray, grow: float = EDGE_GROW) -> np.ndarray:
    """펴진 좌표의 종이 마스크(파이프라인이 고른 것)에서, 화면 테두리에 닿은 '종이 아님' 덩어리.

    종이 가장자리의 그늘선(1~수 px)까지 지우도록 grow(긴 변 비율)만큼 넓힌다.
    """
    h, w = paper.shape[:2]
    non = (paper == 0).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(non, 8)
    out = np.zeros_like(non)
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if x == 0 or y == 0 or x + ww >= w or y + hh >= h:
            out[cc == i] = 1
    k = _odd(grow * max(h, w))
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def _enhance_graphic(img, paper_mask, crop, remove_border, sharpen, info):
    """(9차) 그림 위주 문서의 보수 모드. 색 바탕·사진이 종이의 절반 넘게 덮으면 '흰 종이 위 글자' 가정으로
    지우는 규칙(구김 히스테리시스, 칠해진 면, 표 칸, 테두리 물체)이 내용을 지운다. 그래서 조명만 고친다:
    종이 색(밝고 종이 색도에 가까운) 픽셀에서만 큰 커널의 정규화 컨볼루션으로 조명을 채워 나누고,
    종이 픽셀이 너무 적으면 채널별 상위 밝기로 화이트 밸런스만 맞춘다. 배경 띠(종이 마스크 밖)만 지운다.
    """
    h, w = img.shape[:2]
    L = max(h, w)
    s = 0.25
    small = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA).astype(np.float32)
    k = _odd(STROKE * max(small.shape[:2]) * 1.5)
    fine = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    lab = cv2.cvtColor(fine.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    Lc = lab[..., 0]
    ref = np.median(lab[Lc >= np.percentile(Lc, 75)][:, 1:], axis=0)
    paper = ((np.hypot(lab[..., 1] - ref[0], lab[..., 2] - ref[1]) < 8) & (Lc >= np.percentile(Lc, 60))).astype(np.float32)
    white = np.percentile(fine.reshape(-1, 3), 99, axis=0)
    if paper.mean() > 0.05:
        sig = _odd(LARGE_KERNEL * max(small.shape[:2])) / 2
        num = cv2.GaussianBlur(fine * paper[..., None], (0, 0), sig)
        den = cv2.GaussianBlur(paper, (0, 0), sig)[..., None]
        shade = np.where(den > 1e-2, num / np.maximum(den, 1e-6), white)
        shade = np.maximum(shade, 0.5 * white)   # 종이가 없는 곳에서 조명을 과하게 낮추지 않는다
    else:
        shade = np.broadcast_to(white, fine.shape).copy()
    shade = cv2.resize(shade, (w, h), interpolation=cv2.INTER_LINEAR)
    r = np.clip(img.astype(np.float32) / np.maximum(shade, 1.0), 0, 1)
    border = border_from_paper_mask(paper_mask) if (remove_border and paper_mask is not None) else np.zeros((h, w), np.uint8)
    info.border_frac = float(border.mean())
    out = (r * 255).astype(np.uint8)
    if sharpen:
        out = _unsharp(out, L, 0.008 * L, SHARPEN / 2)
    out[border > 0] = 255
    lum = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    binary = np.where((lum < 128) & (border == 0), 0, 255).astype(np.uint8)
    info.notes.append("graphic: illumination only (no crease / fill / object rules)")
    from .diagnose import classify, features
    info.scores = features(img, shade, r, border, info)
    info.types = classify(info.scores)
    return out, binary, info


def _restore_glyphs(img, r, lum, out, keepout, L, speckle=SPECKLE):
    """(34차) 지운 글자 되살리기. out 을 제자리에서 고치고 되살린 픽셀 마스크를 돌려준다.

    입력 영상의 적응형 이진화(scan_binarize: 국소 평균보다 어두운 픽셀)로 '글자 크기' 성분을 찾고, 그 성분이 결과에서
    RESTORE_KEPT 보다 적게 남았으면 성분 픽셀을 국소 대비로 다시 그린다 (성분의 가장 어두운 곳 → 검정, 국소 종이 → 흰색).
    흐리고 작은 글씨(획 깊이가 얕아 씨앗이 없는 글자, 가는 헤어라인)는 씨앗 규칙에서 구김으로 지워지지만
    적응형 이진화에서는 글자 모양 그대로 남는다. 구김·접힌 선은 길어서 글자 크기를 넘고, 종이 결은 대비가 작아 빠진다.
    """
    from .preprocess import scan_binarize
    h, w = lum.shape
    g = ((scan_binarize(img) < 128) & ~keepout).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(g, 8)
    if n <= 1:
        return np.zeros((h, w), bool)
    ko = (out.mean(axis=2) < 0.8).ravel()
    area = st[:, cv2.CC_STAT_AREA].astype(np.float64)
    kept = np.bincount(cc.ravel(), weights=ko, minlength=n) / np.maximum(area, 1)
    big = cv2.dilate(lum, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(0.01 * L), _odd(0.01 * L))))
    paper = np.minimum(big, 1.0)
    lsum = np.bincount(cc.ravel(), weights=lum.ravel(), minlength=n) / np.maximum(area, 1)
    psum = np.bincount(cc.ravel(), weights=paper.ravel(), minlength=n) / np.maximum(area, 1)
    cmin = np.full(n, 2.0)
    np.minimum.at(cmin, cc.ravel(), lum.ravel())
    ext = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    # 점 노이즈보다 작은 성분은 되살리지 않는다 (씨앗의 점 노이즈 기준과 같다. 잡음 진단이면 커진다)
    ok = ((kept < RESTORE_KEPT) & (area >= max(6.0, (speckle * L) ** 2)) & (ext <= 0.04 * L)
          & (psum - cmin > 2 * RESTORE_CONTRAST) & (psum - lsum > RESTORE_CONTRAST))
    ok[0] = False
    if not ok.any():
        return np.zeros((h, w), bool)
    m = ok[cc]
    lo = np.minimum(cmin, psum - RESTORE_SPAN)[cc]   # 대비가 약한 성분을 검정까지 늘이지 않는다 (흐린 글자가 덩어리로)
    v = np.clip((lum - lo) / np.maximum(paper - lo, 0.05), 0, 1)
    gentle = r * (v / np.maximum(lum, 1e-3))[..., None]
    out[m] = np.minimum(out[m], np.clip(gentle[m], 0, 1))
    return m


def _rule_lines(lum, faint, sw, L):
    """(36차) 표 괘선: 펴진 영상에서 가로·세로로 곧게 길고(긴 변의 RULE_LEN 이상) 가는(획 두께 수준) 옅은 선.

    옅은 회색 괘선(반사율 0.75~0.85)은 진한 글자 씨앗이 근처에 없어 구김 자국으로 지워졌다 (cv19_01 표 안쪽 선).
    구김과의 차이: 괘선은 축에 나란하고, 폭이 1~3 px 로 좁아 옆 종이와의 국소 대비가 크다.
    구김은 기울어 있고 넓고 얕다. 조각마다 양쪽 대비(두 옆 종이 중 어두운 쪽 - 선)의 평균이 RULE_CONTRAST 이상인
    것만 괘선으로 본다: 종이 가장자리·그림자 경계는 한쪽이 배경이라 걸러진다 (cv19_03·04 의 종이 테두리)."""
    k = max(15, int(RULE_LEN * L))
    t = max(4, int(round(2.5 * sw)) + 1)       # 이보다 두꺼우면 괘선이 아니라 면·굵은 내용
    near_paper = cv2.dilate(lum, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t + 1, 2 * t + 1)))
    contrast = np.minimum(near_paper, 1.0) - lum

    def two_sided(axis):
        # 인쇄 괘선은 양쪽이 모두 종이다. 종이 가장자리·그림자 경계는 한쪽이 배경이라 한쪽 대비만 크다.
        sides = []
        for sgn in (1, -1):
            m = np.zeros_like(lum)
            n_ = lum.shape[axis]
            for d in range(2, t + 2):
                idx = np.clip(np.arange(n_) - sgn * d, 0, n_ - 1)   # 가장자리는 끝값 (앱과 같게)
                m = np.maximum(m, np.take(lum, idx, axis=axis))
            sides.append(m)
        return np.minimum(np.minimum(sides[0], sides[1]), 1.0) - lum
    # 후보는 FAINT 보다 조금 밝은 선 가장자리까지 (괘선 이음이 끊기지 않게). 남기는 것은 아래에서 faint 와 겹친 곳만.
    f = (faint | ((lum < 0.93) & (contrast > 0.04))).astype(np.uint8)
    out = np.zeros(lum.shape, bool)
    found = []
    for line_k, thick_k, tol, ax in (((k, 1), (1, t), (1, 3), 0), ((1, k), (t, 1), (3, 1), 1)):
        # 펴진 영상에도 1~2 px 기울기가 남는다: 선에 수직으로 3 px 묶은 뒤 길이로 열고, 원래 후보와 겹친 곳만 쓴다
        fb = cv2.dilate(f, cv2.getStructuringElement(cv2.MORPH_RECT, tol))
        ln = cv2.morphologyEx(fb, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, line_k)) & f
        fat = cv2.morphologyEx(ln, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, thick_k))
        ln = (ln > 0) & ~(cv2.dilate(fat, np.ones((3, 3), np.uint8)) > 0)
        n, cc = cv2.connectedComponents(ln.astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        idx = cc.ravel()
        cnt = np.bincount(idx, minlength=n)
        csum = np.bincount(idx, weights=two_sided(ax).ravel(), minlength=n)
        mean_c = csum / np.maximum(cnt, 1)        # 중앙값 대신 평균 (조각마다 빠르게)
        ok = mean_c >= RULE_CONTRAST
        ok[0] = False
        found.append((ax, n, cc, idx, cnt, ok))
    for ax, n, cc, idx, cnt, ok in found:
        if RULE_CROWD < 1:
            # (37차) 줄무늬(천·블라인드·나뭇결)는 나란한 선이 촘촘하다. 표 괘선 사이는 적어도 글줄 하나만큼 떨어진다.
            sel = ok[cc]
            R = RULE_CROWD_R * t
            band = cv2.blur(sel.astype(np.float32), (1, 2 * R + 1) if ax == 0 else (2 * R + 1, 1))
            crowd = np.bincount(idx, weights=band.ravel(), minlength=n) / np.maximum(cnt, 1)
            bad = crowd > RULE_CROWD
            if RULE_CROWD_CROSS and bad.any():
                # (38차) 수직 괘선(축·표 테두리)에 닿은 선은 줄무늬가 아니라 격자다: 그래프 눈금선은 세로축에서 시작하고,
                # 축·자료선 옆에서 촘촘해 보여도 줄무늬로 버리지 않는다 (48_2). 천 줄무늬는 한 방향뿐이다.
                other = [o for o in found if o[0] != ax]
                if other:
                    _, _, cco, _, _, oko = other[0]
                    perp = cv2.dilate(oko[cco].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    touch = np.zeros(n, bool)
                    touch[np.unique(cc[perp & (cc > 0)])] = True
                    bad &= ~touch
            ok &= ~bad
        out |= ok[cc]
    return out & faint


def _shift_clamp(a, dy, dx):
    """a 를 (dy, dx) 만큼 민다. 가장자리는 끝 값으로 채운다 (앱과 같게)."""
    h, w = a.shape
    ys = np.clip(np.arange(h) - dy, 0, h - 1)
    xs = np.clip(np.arange(w) - dx, 0, w - 1)
    return a[ys][:, xs]


def _rule_uncluttered(rules, clutter, sw):
    """(37차) 괘선 조각 가운데 양옆 띠(폭 RULE_RING x 획 두께) 중 깨끗한 쪽의 씨앗 없는 옅은 픽셀 비율이
    RULE_CLUTTER 이하인 것만 남긴다. 배경 무늬 속 선은 양쪽이 다 지저분하지만, 만화 칸 테두리·그림 상자
    테두리는 한쪽(여백)이 깨끗하다 (57_1)."""
    r = int(max(3, round(RULE_RING * sw)))
    n, cc = cv2.connectedComponents(rules.astype(np.uint8), connectivity=8)
    if n <= 1:
        return rules
    F = RULE_FRINGE
    clut_h = clut_v = clutter
    if RULE_PERP > 0:
        # (39차) 그래프 세로축 오른쪽의 눈금선, 왼쪽의 눈금 숫자는 둘 다 씨앗 없는 옅은 픽셀이라 양쪽 띠가 다 '지저분'했다
        # (48_2). 축에서 수직으로 뻗은 긴 가는 선은 격자이지 무늬가 아니다. 눈금선은 기울어 있을 수 있어
        # 선 방향으로 넓힌 뒤 길이로 연다. 나뭇결·줄무늬는 괘선과 같은 방향이라 그대로 잡티로 남는다.
        ln_ = max(5, int(RULE_PERP * r))
        tol = max(3, r // 3) | 1
        c8 = clutter.astype(np.uint8)
        hl = (cv2.morphologyEx(cv2.dilate(c8, np.ones((tol, 1), np.uint8)), cv2.MORPH_OPEN,
                               np.ones((1, ln_), np.uint8)) > 0) & clutter      # 가로로 긴 잡티 (세로선용)
        vl = (cv2.morphologyEx(cv2.dilate(c8, np.ones((1, tol), np.uint8)), cv2.MORPH_OPEN,
                               np.ones((ln_, 1), np.uint8)) > 0) & clutter      # 세로로 긴 잡티 (가로선용)
        if RULE_PERP_TOUCH:
            rd = cv2.dilate(rules.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            for m in (hl, vl):
                nm, cm = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
                tm = np.zeros(nm, bool)
                tm[np.unique(cm[rd & m])] = True
                tm[0] = False
                m &= tm[cm]
        clut_v = clutter & ~hl
        clut_h = clutter & ~vl
    if F > 1:
        # 선 자신의 가장자리(점선의 점 둘레, 번진 테두리)는 잡티로 세지 않는다
        fr = ~(cv2.dilate(rules.astype(np.uint8), np.ones((F, F), np.uint8)) > 0)
        clut_h = clut_h & fr
        clut_v = clut_v & fr
    ru = rules.astype(np.float32)
    o = F // 2 + 1 + r // 2
    bh = cv2.blur(clut_h.astype(np.float32), (2 * r + 1, r))          # 가로선의 위/아래 띠
    bv = cv2.blur(clut_v.astype(np.float32), (r, 2 * r + 1))          # 세로선의 왼/오른 띠
    side_h = np.minimum(_shift_clamp(bh, o, 0), _shift_clamp(bh, -o, 0))
    side_v = np.minimum(_shift_clamp(bv, 0, o), _shift_clamp(bv, 0, -o))
    horiz = cv2.blur(ru, (2 * r + 1, 1)) >= cv2.blur(ru, (1, 2 * r + 1))
    dens = np.where(horiz, side_h, side_v)
    idx = cc.ravel()
    cnt = np.bincount(idx, minlength=n)
    dsum = np.bincount(idx, weights=dens.ravel(), minlength=n)
    ok = dsum / np.maximum(cnt, 1) <= RULE_CLUTTER
    ok[0] = False
    if _DEBUG is not None:
        _DEBUG.setdefault('rule_dens', []).append((cc, dsum / np.maximum(cnt, 1), side_h, side_v, clut_h, clut_v))
    return ok[cc]


def enhance(warped_bgr: np.ndarray, paper_mask: np.ndarray | None = None, crop: bool = True,
            remove_border: bool = True, remove_crease: bool = True,
            sharpen: bool = True, keep_fills: bool = True, adaptive: bool = True) -> tuple[np.ndarray, np.ndarray, EnhanceInfo]:
    """(깨끗한 컬러, 이진 스캔본, 정보) 를 돌려준다.

    paper_mask: 펴진 좌표의 종이 마스크 (0/1). 주면 그 밖의 테두리 덩어리를 배경으로 지운다.
                없으면 색 기반 추정(border_background)을 쓴다.
    """
    info = EnhanceInfo()
    img = warped_bgr
    h, w = img.shape[:2]
    L = max(h, w)
    if paper_mask is not None and paper_mask.mean() < PAPER_MIN:
        # (9차) 펴진 영상은 사각형을 종이에 맞춰 편 것이라 대부분이 종이여야 한다. 마스크가 이보다 작으면
        # 마스크를 옮기다 실패한 것으로 보고 (DocUNet 44_1: 0%) 색 기반 배경 추정으로 돌아간다.
        info.notes.append(f"paper mask {paper_mask.mean():.0%} < {PAPER_MIN:.0%}: ignored")
        paper_mask = None
    if adaptive:
        from .diagnose import GRAPHIC_FRAC, graphic_fraction
        info.graphic = graphic_fraction(img, paper_mask)
        if info.graphic > GRAPHIC_FRAC:
            return _enhance_graphic(img, paper_mask, crop, remove_border, sharpen, info)
    grid = []
    bg, shade, tone = estimate_background(img, fills=keep_fills, grid_out=grid)
    info.residual_cells = int((grid[0] == 1).sum()) if grid else 0
    if not remove_border:
        border = np.zeros((h, w), np.uint8)
    elif paper_mask is not None:
        border = border_from_paper_mask(paper_mask)
    else:
        border = border_background(bg)

    # 3. 그림자 제거: 반사율 r = I / B (채널마다). 배경 띠 위의 B 는 종이가 아니므로 쓰지 않는다.
    r = img.astype(np.float32) / np.maximum(shade, 1.0)
    if remove_border:
        obj = border_objects(img, r, paper=paper_mask)
        info.objects_frac = float(obj.mean())
        border = border | obj
    info.border_frac = float(border.mean())
    # 칠해진 면(tone < 1) 위에서는 면 색을 종이처럼 보고 글자를 가른다: r / tone. 마지막에 면 색을 다시 곱한다.
    # 면 색은 글자·구김·노이즈가 지워진 bg 에서 왔으므로 면이 고르게 나온다. 종이(tone = 1)는 그대로.
    is_fill = (tone.min(axis=2) < 1 - TONE_MIN / 2) & (border == 0)
    if is_fill.any() and border.any():
        # 배경 띠(나뭇결 등)에서 번진 면은 버린다: 배경 띠에 닿은 면 덩어리
        n, cc = cv2.connectedComponents(is_fill.astype(np.uint8), connectivity=8)
        near_b = cv2.dilate(border, np.ones((5, 5), np.uint8)) > 0
        # (11차) 면 덩어리가 배경 띠에 '조금' 닿는다고 지우면 안 된다. 표가 페이지 대부분이면 흰 여백이
        # 배경 띠로 잡혀 면 전체가 닿은 것으로 보인다. 둘레의 절반 이상이 배경 띠인 것만 번진 면으로 버린다.
        for i in range(1, n):
            comp_i = cc == i
            ring_i = (cv2.dilate(comp_i.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~comp_i
            if ring_i.any() and near_b[ring_i].mean() > 0.5:
                is_fill[comp_i] = False
    if is_fill.any():
        # (25차) 촘촘한 무늬(주기 8px 이하 막대 묶음, 바코드, 망점)는 1/4 해상도의 면 찾기에서 평균 회색 면으로 보인다.
        # 면이라면 안쪽 픽셀 대부분이 덩어리의 중앙값(면 색)에 머문다: 글자는 절반이 안 되므로 중앙값은 면 색이다
        # (조명은 r 에서 이미 나눴다). 흐린 막대 무늬는 밝기가 막대와 틈 사이를 오가서 중앙값 근처에 머무는 픽셀이 적다.
        # (국소 중앙값 창은 막대 주기와 맞물려 막대나 틈 한쪽 값을 고르므로 쓰지 않는다.) 안쪽 픽셀 중
        # 중앙값에서 PATTERN_ON 이내인 것이 PATTERN_FLAT 보다 적으면 면이 아니라 무늬로 보고 글자처럼 다룬다.
        lum_r = cv2.cvtColor(np.clip(r, 0, 1.2).astype(np.float32), cv2.COLOR_BGR2GRAY)
        n, cc = cv2.connectedComponents(is_fill.astype(np.uint8), connectivity=8)
        inner = cv2.erode(is_fill.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        cnt = np.bincount(cc.ravel(), weights=inner.ravel(), minlength=n)
        # 무늬는 거의 모든 곳에서 가까이(7px) 밝기가 바뀐다. 명도 단계 띠처럼 고른 면 여럿이 붙은 덩어리는 중앙값에
        # 머무는 픽셀이 적어도 단 경계 근처만 바뀌므로 면으로 둔다.
        kr7 = np.ones((7, 7), np.uint8)
        busy = (cv2.dilate(lum_r, kr7) - cv2.erode(lum_r, kr7)) > 2 * PATTERN_ON
        up = np.zeros(n)
        bz = np.bincount(cc.ravel(), weights=(busy & inner).ravel(), minlength=n)
        for i in np.nonzero(cnt >= 50)[0]:
            if i == 0:
                continue
            v = lum_r[(cc == i) & inner]
            up[i] = float((np.abs(v - np.median(v)) < PATTERN_ON).sum())
        bad = (up < PATTERN_FLAT * cnt) & (bz > PATTERN_BUSY * cnt) & (cnt >= 50)
        bad[0] = False
        if _DEBUG is not None:
            _DEBUG['fillfrac'] = [(tuple(int(v) for v in np.argwhere(cc == i).mean(0)), round(float(up[i] / max(cnt[i], 1)), 2), round(float(bz[i] / max(cnt[i], 1)), 2)) for i in range(1, n)]
        if bad.any():
            pm_ = bad[cc]
            is_fill &= ~pm_
            tone = np.where(pm_[..., None], 1.0, tone).astype(np.float32)
            info.notes.append(f"pattern: {int(bad.sum())} fill(s) are patterns")
    div = tone.copy()
    if keep_fills:
        # 표 칸의 옅은 음영 (cells.py): 선 양쪽 밝기 비로 푼 칸 반사율. 경계로 찾은 면보다 우선한다.
        from .cells import table_cells
        cl, ccol, cinfo = table_cells(img)
        if info.residual_cells:
            # (23차) 그림자가 표를 가로지르면 선을 따라 잰 밝기 비가 고르지 않아 칸이 버려진다 (cv19_09 의 회색 머리줄).
            # 잔여를 고친 페이지에서는 그림자를 뺀 영상으로 한 번 더 찾고, 아직 칸이 아닌 곳의 칸만 보탠다.
            rimg = np.clip(img / np.maximum(shade, 1.0) * 235, 0, 255).astype(np.uint8)
            cl2, ccol2, _ = table_cells(rimg)
            ccol = list(ccol)
            for i2, col2 in enumerate(ccol2, 1):
                m2 = cl2 == i2
                if (cl[m2] > 0).mean() < 0.5:
                    ccol.append(col2)
                    cl = np.where(m2 & (cl == 0), len(ccol), cl)
            cinfo = {"cells": len(ccol)}
        info.cells = int(cinfo.get("cells", 0))
        for i, col in enumerate(ccol, 1):
            m = (cl == i) & (border == 0)
            if not m.any():
                continue
            # 조명 shade 가 이 칸의 음영을 이미 흡수했을 수 있다: 칸 안 '글자 아닌' 픽셀의 r 수준으로 나눈다
            ri = r[m]
            lvl = np.percentile(ri, 75, axis=0)
            # (11차) 칸 색은 경계로 찾은 면 색보다 옅게 나올 수 있다(표가 페이지 대부분이면 바탕 기준이
            # 밀린다). 둘 중 어두운 쪽이 칸의 음영이다: 회색 칸이 하얗게 날아가는 쪽은 택하지 않는다.
            # (22차) 칸 색도 같은 기준: 옅은 색 칸이 조명에 흡수되지 않게 되면(estimate_background) 면 색은 1 로,
            # 선 비로 푼 칸 색은 실제보다 옅게 나올 수 있다. 칸 안 반사율 수준과 비교해 어두운 쪽을 다시 입힌다.
            # 칸 안 조명이 고르지 않으면 75 분위는 밝은 쪽으로 밀리므로 칠할 색은 글자 아닌 픽셀의 중앙값으로 잰다.
            lv = np.maximum(np.minimum(lvl, col), 0.05)
            bright = ri[ri.min(axis=1) > 0.6]
            med = np.median(bright, axis=0) if len(bright) > 20 else lvl
            tone[m] = np.minimum(tone[m], np.clip(np.minimum(med, col), 0.05, 1.0))
            div[m] = lv
            is_fill |= m
    info.fill_frac = float(is_fill.mean())
    r_raw = r
    lum_abs = cv2.cvtColor(np.clip(r, 0, 1) * 255, cv2.COLOR_BGR2GRAY) / 255
    if is_fill.any():
        r = np.where(is_fill[..., None], r / np.maximum(div, 0.05), r)
    r = np.clip(r, 0, 1.2)
    # 진단에 따른 규칙 조절 (diagnose.py). 잡음이면 반사율에 3x3 중앙값을 먼저 걸고 점 노이즈 크기를 키운다,
    # 흐림이면 언샤프 마스크를 세게 건다. 나머지 규칙은 픽셀마다 스스로 검출하므로 항상 켜 둔다.
    from .diagnose import BLUR_SHARP, NOISE_SIGMA, _mask, noise_sigma, sharpness
    dm = _mask(border)
    noisy = adaptive and noise_sigma(img, r_raw, dm) > NOISE_SIGMA
    blurry = adaptive and sharpness(r_raw, dm) < BLUR_SHARP
    speckle, sharpen_amt = SPECKLE, SHARPEN
    if noisy:
        speckle = SPECKLE * NOISE_SPECKLE
        info.notes.append(f"noise: speckle x{NOISE_SPECKLE}")
    ink_mid = 0.5 * (INK_CORE + FAINT)
    if blurry:
        sharpen_amt = SHARPEN * 2
        ink_mid -= BLUR_INK
        info.notes.append(f"blur: unsharp x2, ink threshold -{BLUR_INK}")
    lum = cv2.cvtColor(np.clip(r * 255 / 1.2, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) * 1.2 / 255

    # 4. 글자 / 구김 / 노이즈
    # (10차) 커널은 페이지 크기가 아니라 획 두께에 맞춘다. 긴 변 0.8% 닫힘(2000px 에서 16px)과
    # 0.4% 씨앗 확장(8px)을 획 1~2px 짜리 작은 글씨에 걸면 옆 글자·구멍이 붙어 더 알아보기 어려워진다.
    sw, _gh = _stroke_scale(lum, border)
    sw = max(1.0, sw if sw > 0 else STROKE * L)          # 잉크가 없으면 종전 크기(긴 변 비율)
    sk = _odd(min(max(SEED_SW * sw, 3), STROKE * L))          # 깊이를 재는 닫힘
    reach = _odd(min(max(1.6 * sw, 3), 2 * CORE_REACH * L + 1))   # 씨앗에서 글자 가장자리까지
    lk = _odd(min(max(2.2 * sw, 3), LOCAL_INK * L))       # 획 중심(국소 최솟값)을 찬 범위
    # 작은 글씨는 흐려서 반사율이 0.6~0.8 에 머문다. 대신 '좁고 깊은' 어두운 획이다:
    # 작은 닫힘(블랙햇)으로 잰 국소 깊이가 크면 씨앗으로 본다. 구김 자국은 넓고 얕아 깊이가 작다.
    depth = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sk, sk))) - lum
    if blurry:
        # 흐린 글씨는 획이 넓게 번져 작은 닫힘으로는 바탕이 돌아오지 않아 깊이가 거의 잡히지 않는다(씨앗 없음).
        # 번진 획 두께에 맞춘 닫힘으로도 잰다. 구김은 이보다 넓고 얕아 여전히 깊이가 작다.
        skb = _odd(min(max(2.5 * sw, 5), STROKE * L))
        depth = np.maximum(depth, cv2.morphologyEx(lum, cv2.MORPH_CLOSE,
                                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (skb, skb))) - lum)
        # 번진 글씨는 반사율이 0.85~0.95 에 머는다: '국소 바탕보다 조금 어두운' 픽셀도 글자로 보고 씨앗 근처만 남긴다.
        reach = max(reach, _odd(min(max(2.5 * sw, 5), 2 * CORE_REACH * L + 1)))
    # 배경 띠(손, 책상)과 그 경계의 어두운 선(손 그림자의 가장자리, 종이 가장자리 그늘)은 글자가 아니다:
    # 띠에서 EDGE_GROW 만큼 안쪽까지 글자로 보지 않는다.
    kg = _odd(max(3, EDGE_GROW * L))
    keepout = cv2.dilate(border, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kg, kg))) > 0
    faint = ((lum < FAINT) | (blurry & (depth > BLUR_TEXT_DEPTH))) & ~keepout
    if remove_crease:
        tk = _odd(max(THICK * L, 2.5 * sw))
        thick = cv2.morphologyEx(faint.astype(np.uint8), cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tk, tk))) > 0
        colorful = (r.max(axis=2) - r.min(axis=2)) > CHROMA
        # (14차) 가는 색 글씨(연한 파란 글자)는 밝기가 FAINT 위에 머문다. 색이 있는 픽셀은 글자 후보로 본다.
        faint = faint | (colorful & (lum < LIGHT_FAINT) & ~keepout)
    else:
        colorful = np.zeros((h, w), bool)
    # (14차) 색이 있는 면 위의 글자는 면 색으로 나눈 뒤에도 대비가 작다(옅은 인쇄 글자: 같은 잉크가 흰 종이에서
    # 0.45, 분홍 칸에서 0.56). 종이 기준 FAINT 로는 글자 가장자리가 '종이'로 판정되어 지워진다.
    if is_fill.any():
        faint = faint | (is_fill & (lum < LIGHT_FAINT) & ~keepout)
    # (14차) 면 위 글자 씨앗을 찾을 영역: 면 마스크는 잉크를 빼므로 면 위의 글자는 구멍이다. 구멍을 메우고(닫힘)
    # 바깥 1px 을 뺀 내부에서만 찾는다 — 면과 종이의 경계는 국소 대비가 커서 글자처럼 보이기 때문이다.
    if is_fill.any():
        kz = _odd(2 * sw + 1)
        solid = cv2.morphologyEx(is_fill.astype(np.uint8), cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kz, kz)))
        fill_zone = cv2.erode(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    else:
        fill_zone = np.zeros((h, w), bool)
    # (9차) 자기 점검: 씨앗 없이 지운 약한 픽셀이 종이의 FAINT_TEXT 를 넘으면 구김이 아니라 흐린 글씨다
    # (구김은 0.01~1%, 흐린 작은 글씨 페이지 DocUNet 11_2 는 15%). 씨앗 기준을 완화해 한 번 더 가른다.
    hyst_add = np.zeros((h, w), bool)
    rules = _rule_lines(lum, faint, sw, L) if (RULE_KEEP and remove_crease) else np.zeros((h, w), bool)
    if rules.any() and border.any():
        # 글자 씨앗과 같은 규칙: 배경 띠에 닿는 선은 종이 가장자리·접힘 그늘이다 (cv19_04 왼쪽 접힘선)
        zone_r = cv2.dilate(border, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * kg - 2, 3 * kg - 2))) > 0
        n_r, cc_r = cv2.connectedComponents(rules.astype(np.uint8), connectivity=8)
        touch_r = np.zeros(n_r, bool)
        touch_r[cc_r[zone_r]] = True
        touch_r[0] = False
        rules &= ~touch_r[cc_r]
    rules0 = rules
    if rules.any():
        info.notes.append(f"rules kept: {rules.mean():.2%} px")
    for ink_core, deep in ((INK_CORE, DEPTH), (INK_CORE + RELAX_CORE, DEPTH * (0.35 if blurry else RELAX_DEPTH))):
        core = ((lum < ink_core) | ((depth > deep) & (lum < FAINT))).astype(np.uint8)
        # (14차) 면 위 글자는 국소 대비가 작아 전역 DEPTH(0.22)로는 씨앗이 되지 못한다. 면 안에서는
        # '면보다 조금만 어두운 좁은 획'도 씨앗으로 본다 (구김·면의 농담은 이보다 넓고 얕아 깊이가 작다).
        if fill_zone.any():
            core = (core | (fill_zone & (depth > FILL_TEXT_DEPTH) & (lum < LIGHT_SEED_LUM))).astype(np.uint8)
        core[keepout] = 0
        if border.any():
            # 배경 띠(손·책상)에 붙어서 시작하는 어두운 성분은 띠의 그림자 가장자리·그늘선이다: 손이 플래시를
            # 막아 생긴 그림자의 경계는 좁고 깊어 글자 씨앗처럼 보이지만 띠에서 떨어져 끝난다.
            zone = cv2.dilate(border, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * kg - 2, 3 * kg - 2))) > 0
            if zone.any():
                n_c, cc_c = cv2.connectedComponents(core, connectivity=8)
                touch = np.zeros(n_c, bool)
                touch[cc_c[zone]] = True
                touch[0] = False
                core = np.where(touch[cc_c], 0, core).astype(np.uint8)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(core, 8)
        small = np.where(stats[1:, cv2.CC_STAT_AREA] < (speckle * L) ** 2)[0] + 1
        if len(small):
            core[np.isin(cc, small)] = 0
        info.speckles = int(len(small))
        if not remove_crease:
            keep = faint
            break
        near = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))) > 0
        # 씨앗이 없어도 지우면 안 되는 것: 굵은 면(사진, 음영 상자)과 색이 있는 픽셀(색 글씨, 도표).
        # 구김 자국은 가늘고 무채색이다.
        near = near | thick | colorful
        if (rules0 if RULE_REGATE else rules).any() and RULE_CLUTTER < 1:
            # (37차) 배경 무늬(나뭇결, 풀밭, 천)에도 축에 나란한 가는 선 조각이 많다. 표 괘선 주변의 옅은 픽셀은
            # 거의 모두 글자(씨앗 근처)나 괘선 자신이지만, 무늬 속 선 조각 주변은 씨앗 없는 잡티로 가득하다.
            # (38차) 단계마다 처음 괘선(rules0)에서 다시 가른다. 엄격한 씨앗 단계에서는 흐린 글자(아직 씨앗 없음)가
            # 잡티로 세져 표 선이 지워지는데, 그 결과를 완화 단계로 넘기면 글자가 씨앗을 얻은 뒤에도 돌아오지 않는다 (48_2).
            src = rules0 if RULE_REGATE else rules
            rules = _rule_uncluttered(src, faint & ~near & ~src, sw)
        near_seed = near            # 흐린 글씨 판정(아래 crease_frac)은 괘선과 무관하게 씨앗으로만 한다 (47_1)
        near = near | rules
        keep = faint & near
        if SEED_HYST:
            # (34차) 히스테리시스: 작은 글자의 가는 획(세리프 'a' 의 둥근 부분)은 씨앗에서 reach(1px)보다 멀어 지워졌다.
            # 씨앗이 닿은 약한 성분이 글자 크기면 통째로 남긴다 (DocUNet 20_1 "matches" → "m tch s").
            fc = faint & ~thick
            if HYST_REL > 0:
                # 씨앗 근처(글자 높이 안)에서는 절대 문턱(FAINT) 대신 국소 종이보다 HYST_REL 이상 어두운 것도 후보
                pl = np.minimum(cv2.dilate(lum, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lk + 2, lk + 2))), 1.0)
                gk = _odd(max(3, max(_gh, 4 * sw)))
                ng = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gk, gk))) > 0
                fc = fc | (ng & (lum < pl - HYST_REL) & ~keepout & ~thick)
            fc = fc.astype(np.uint8)
            n_f, cc_f, st_f, _ = cv2.connectedComponentsWithStats(fc, 8)
            hasseed = np.zeros(n_f, bool)
            hasseed[np.unique(cc_f[core > 0])] = True
            gh_ = max(_gh, 4 * sw)
            small_f = (st_f[:, cv2.CC_STAT_WIDTH] <= 3 * gh_) & (st_f[:, cv2.CC_STAT_HEIGHT] <= 2 * gh_)
            # 굵은 덩어리(사진, 명도 띠)에 붙은 옅은 성분은 글자가 아니라 그 덩어리의 옅은 끝이다 (아래 zone 이 옮겨 적는다)
            tt = np.zeros(n_f, bool)
            tt[np.unique(cc_f[cv2.dilate(thick.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0])] = True
            whole = hasseed & small_f & ~tt
            whole[0] = False
            hyst_add = whole[cc_f] & ~keep
            keep = keep | whole[cc_f]
        info.crease_frac = float((faint & ~near_seed).mean())
        if info.crease_frac <= FAINT_TEXT or not adaptive:
            break
        info.notes.append(f"faint text: {info.crease_frac:.1%} faint pixels without seed -> relaxed seeds")
    # (24차) 굵은 덩어리의 옅은 쪽 끝(명도 단계 띠의 70~90% 칸, 사진의 밝은 부분)은 반사율이 FAINT(0.86) 언저리라
    # 픽셀마다 잡음에 따라 남거나 하얗게 지워져 얼룩이 된다 (cv19_11 의 명도 단계). 굵은 덩어리와 이어진 '종이보다
    # 조금이라도 어두운' 영역을 덩어리째 남긴다. 그 영역이 크면(그림자 잔여가 남은 종이와 이어짐) 굵은 덩어리 둘레
    # tk 만큼만 넓힌다. 남긴 곳은 아래에서 반사율을 옮겨 적고, 종이에 가까운 값은 _paper_white 가 흰색으로 잇는다.
    if remove_crease and thick.any():
        lightc = ((lum < 1 - TRANSFER_LO) & ~keepout).astype(np.uint8)
        n_l, cc_l, st_l, _ = cv2.connectedComponentsWithStats(lightc, 8)
        # 씨앗은 진한 부분이 있는 굵은 덩어리만: 구김 그늘(cv19_04)은 굵어도 가장 어두운 곳이 0.7 이라 씨앗이 아니다.
        n_t, cc_t = cv2.connectedComponents(thick.astype(np.uint8), connectivity=8)
        dark_t = np.zeros(n_t, bool)
        for i in range(1, n_t):
            dark_t[i] = np.percentile(lum[cc_t == i], 5) < THICK_SEED
        seed = dark_t[cc_t]
        hit = np.zeros(n_l, bool)
        hit[np.unique(cc_l[seed])] = True
        hit[0] = False
        hit &= st_l[:, cv2.CC_STAT_AREA] < THICK_GROW * h * w
        zone = hit[cc_l] | ((cv2.dilate(seed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tk, tk))) > 0)
                            & (lightc > 0))
        zone &= ~(colorful | (keep & ~thick))   # 글자·색 내용은 종전대로
        if _ZONE_LOG is not None:
            _ZONE_LOG.append(dict(lum=lum, thick=thick.copy(), zone=zone.copy()))
        thick = thick | zone
        keep = keep | zone
    # (14차) 면 위 씨앗은 면의 잡음 점(1~3px)도 건다. 글자는 획이 이어져 덩어리가 크므로, 면 안에서 덩어리가
    # 4px 미만인 것은 지운다 (글자의 점·가느다란 조각은 주변 획과 이어져 남는다).
    if fill_zone.any() and keep.any():
        ft = (keep & fill_zone).astype(np.uint8)
        _n, _cc, _st, _ = cv2.connectedComponentsWithStats(ft, 8)
        _small = np.where(_st[1:, cv2.CC_STAT_AREA] < 4)[0] + 1
        if len(_small):
            keep = keep & ~np.isin(_cc, _small)
    # 남길 픽셀은 반사율을 [INK_CORE*0.5, FAINT] → [0, 1] 로 늘리고, 나머지는 종이(흰색)
    lo, hi = INK_CORE * 0.5, FAINT
    stretched = np.clip((r - lo) / (hi - lo), 0, 1)
    # 글자는 국소 최솟값(획 중심)을 검정으로: 대비가 낮은 작은 글씨(d12)도 진하게 나온다.
    # 사진·색 내용은 위의 전역 늘이기를 그대로 써서 명암을 보존한다.
    rmin = cv2.erode(lum, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lk, lk)))
    rmin = cv2.GaussianBlur(rmin, (0, 0), lk / 2)
    lo_l = np.minimum(rmin, hi - 0.2)[..., None]
    local = np.clip((r - lo_l) / (hi - lo_l), 0, 1)
    text = ~(thick | colorful) if remove_crease else np.ones((h, w), bool)
    # (25차) 촘촘한 무늬(바코드 막대 사이, 가는 선 묶음, 작은 글자의 속공간)는 흐림 때문에 틈이 종이 밝기까지 올라가지
    # 못한다. 흰 점을 종이(FAINT)에 둔 늘이기는 이 틈을 회색으로, 이진화 문턱(ink_mid ≈ 0.7)은 검정으로 메운다
    # (mtf_eval: 주기 4~8px 막대가 회색 덩어리). 틈 쪽도 국소값을 쓴다: 창 안 최댓값을 흰 점으로 다시 늘인다.
    # 국소 최댓값이 종이에 닿는 곳(보통 글자)은 그대로라 글자 굵기는 바뀌지 않는다.
    rmax = cv2.dilate(lum, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lk, lk)))
    rmax = cv2.GaussianBlur(rmax, (0, 0), lk / 4)
    hi_l = np.minimum(rmax, hi)
    pat = (np.clip((hi - rmax) / PATTERN_LIFT, 0, 1)
           * np.clip((hi_l - rmin - PATTERN_RANGE) / 0.1, 0, 1)) * text
    lo_p = rmin[..., None]
    patterned = np.clip((r - lo_p) / np.maximum(hi_l - rmin, 0.05)[..., None], 0, 1)
    # (22차) 색이 있는 남긴 내용은 늘이지 않고 옮겨 적는다. 흰 점이 FAINT(0.86)인 늘이기는 0.86 보다 밝은 채널을
    # 모두 1로 잘라 옅은 색의 색조를 지웠다 (연분홍 칸 → 거의 흰색). 종이에 가까운 잡음만 희게 한다.
    # 굵은 무채색 면은 종전대로 늘인다: 그대로 옮기면 남은 그림자·구김 음영이 회색 얼룩으로 남는다 (cv19_09).
    # (24차) 굵은 무채색 내용(사진, 회색 상자, 명도 단계 띠)도 옮겨 적는다. 글자용 늘이기 [0.275, 0.86] → [0, 1] 은
    # 반사율 0.3 아래를 모두 검정으로, 0.86 위를 모두 흰색으로 잘라 명도 단계 12개 중 7개를 합쳤다 (wedge_eval).
    # 23차 그리드 잔여 보정으로 그림자 잔여가 조명에서 빠지므로, cv19_09 의 회색 얼룩 걱정은 조명 쪽에서 막는다.
    # 다만 국소 대비가 큰 굵은 덩어리(흐려서 막대가 붙은 바코드, 흰 바탕의 검은 도형)는 종전처럼 늘여 선명하게 둔다:
    # 명도 단계·회색 상자는 이웃 명도 차가 작아(≤ 0.1) 창 안 범위가 작고, 바코드는 0.5 를 넘는다.
    if remove_crease:
        kr = cv2.getStructuringElement(cv2.MORPH_RECT, (tk, tk))
        span = cv2.dilate(lum, kr) - cv2.erode(lum, kr)
        crisp = np.clip((span - THICK_SPAN) / 0.1, 0, 1)[..., None]
        thick_out = (1 - crisp) * _paper_white(r) + crisp * stretched
    else:
        thick_out = _paper_white(r)
    stretched = np.where(text[..., None], np.minimum(stretched, local),
                         np.where(colorful[..., None], _paper_white(r), thick_out))
    stretched = (1 - pat[..., None]) * stretched + pat[..., None] * patterned
    if _DEBUG is not None:
        _DEBUG.update(is_fill=is_fill, tone=tone, lum=lum, thick=thick, text=text, pat=pat, keep=keep, colorful=colorful, rmin=rmin, rmax=rmax, lk=lk, sw=sw, core=core, faint=faint, depth=depth, stretched=stretched, reach=reach, speckle=speckle)
    # (14차) 옅은 글자(연한 인쇄 글자, 가는 색 글씨, 면 위 글자)는 획 중심 밝기가 0.65~0.85 에 머문다.
    # 종이 기준 FAINT(0.86)으로 늘이면 하얗게 클리핑되므로, 획 중심이 옅은 글자에만 '배경을 1에 둔 대비 곡선'을
    # 섞어 건다. 획 중심이 어두운 검은 글자는 지금 그대로라 가장자리가 두꺼워지지 않는다.
    # 채널 비율은 지키므로 색은 그대로이고, 곡선의 기준점이 1 이라 면 색도 그대로 남는다.
    light = np.clip((rmin - LIGHT_CORE_LO) / (LIGHT_CORE_HI - LIGHT_CORE_LO), 0, 1)
    light = (light * light * (3 - 2 * light))[..., None]
    g = np.maximum(lum, 1e-3)[..., None]
    curved = r * (np.clip((g - lo) / (1 - lo), 0, 1) ** LIGHT_GAMMA) / g
    stretched = np.where((keep & text)[..., None], (1 - light) * stretched + light * curved, stretched)
    light_text = keep & text & (light[..., 0] > 0.5)   # (14차) 이진 스캔본에서도 옅은 글자는 글자다
    # (34차) 헤어라인: 옆 줄기보다 옅은 가는 획은 국소 최솟값(rmin, 옆 줄기)으로 늘이면 거의 흰색이 된다.
    # 자기 획 중심(3x3 최솟값)과 국소 종이 사이로 다시 늘인다. 흐림 진단이면 끈다 (번진 막대가 굵어진다, mtf_eval).
    hair = np.zeros((h, w), bool)
    if HAIRLINE > 0 and not blurry:
        k3 = np.ones((3, 3), np.uint8)
        m3 = cv2.erode(lum, k3)
        paper_l = np.minimum(cv2.dilate(lum, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lk + 2, lk + 2))), 1.0)
        hair = keep & text & (m3 > rmin + 0.1) & (paper_l - m3 > HAIRLINE) & (lum < paper_l - HAIRLINE / 2)
        h3 = np.clip((lum - m3) / np.maximum(paper_l - m3, 0.05), 0, 1)
        stretched = np.where(hair[..., None], np.minimum(stretched, h3[..., None] * r / np.maximum(lum, 1e-3)[..., None]), stretched)
        hair &= lum < 0.5 * (m3 + paper_l)
        if _DEBUG is not None:
            _DEBUG['hair'] = hair
    out = np.ones_like(r)
    # (22차) 전사: 글자로 남기지 않은 화소라도 종이에서 벗어난 내용(옅은 색 면, 번진 형광펜, 아주 옅은 회색 칸)은
    # 지우지 않고 그림자를 뺀 반사율을 그대로 옮긴다. 종이로 만드는 것은 종이뿐이다.
    # 단, 가는 무채색 자국(구김, 접힌 선)과 잡음 수준의 차이는 지금처럼 흰색: 색이 있거나 굵은(면) 곳만 옮긴다.
    if remove_crease:
        transfer, info.transfer_frac = _transfer(r_raw, keep | is_fill, keepout, sw)
        out = np.where(transfer[..., 3:] > 0, transfer[..., :3], out)
    out[keep] = stretched[keep]
    out = np.where(is_fill[..., None], out * tone, out)   # 면 색을 다시 입힌다
    # (34차) 지운 글자 되살리기 (_restore_glyphs). 잡음 진단이면 끈다 (잡음 점이 글자 크기 성분으로 되살아난다).
    restored = np.zeros((h, w), bool)
    if RESTORE_KEPT > 0 and remove_crease and not noisy:
        restored = _restore_glyphs(img, r, lum, out, keepout | (border > 0), L, speckle)
        if restored.any():
            info.notes.append(f"restored glyphs: {restored.mean():.2%} px")
    out = (out * 255).astype(np.uint8)

    # 5. 글자 선명화 (언샤프 마스크) — 종이는 이미 255 라 변하지 않는다
    if sharpen:
        out = _unsharp(out, L, sw, sharpen_amt)

    ink = keep & ((lum < ink_mid) | (core > 0)) | light_text
    # (25차) 이진 스캔본의 문턱.
    # 무채색 글자는 국소 최솟값(획 중심)과 최댓값(주변 종이·틈)의 가운데로 가른다. 흐린 가장자리가 50% 를 지나는 곳이
    # 실제 경계라 획 굵기가 그대로 나온다. 종전 문턱(ink_mid ≈ 0.62~0.7)은 흐린 사진에서 글자를 25~38% 굵게,
    # 촘촘한 막대(바코드)는 틈을 메웠다 (mtf_eval). 씨앗(core)도 가운데보다 어두운 쪽만 검정으로 둔다.
    mid = np.minimum(0.5 * (rmin + np.minimum(rmax, 1.0)), ink_mid)
    ink = np.where(keep & text & ~light_text, (lum < mid) | ((core > 0) & (lum < 0.5 * (rmin + 1))), ink)
    added = ((hair | restored) & ~ink) | hyst_add   # (34차) 이번에 더한 글자 픽셀: 채택 점검에서는 뺀다
    ink |= hair | restored
    ink |= is_fill & (lum_abs < DARK_FILL)   # 이진 스캔본: 진한 면(빨간 상자 등)은 검게, 옅은 면은 희게
    binary = np.where(ink, 0, 255).astype(np.uint8)

    # 진단: 각 규칙의 검출량과 조명·반사율에서 유형 점수를 잰다 (diagnose.py)
    from .diagnose import classify, features
    info.scores = features(img, shade, r_raw, border, info)
    info.types = classify(info.scores)

    # 6. 빈 여백 자르기
    restored_c = added
    content = ink   # 글자 + 남긴 사진·색 내용
    if crop and content.any():
        ys, xs = np.nonzero(content)
        m = int(CROP_MARGIN * L)
        x0, x1 = max(0, xs.min() - m), min(w, xs.max() + 1 + m)
        y0, y1 = max(0, ys.min() - m), min(h, ys.max() + 1 + m)
        if (x1 - x0) * (y1 - y0) < 0.97 * h * w:
            out, binary = out[y0:y1, x0:x1], binary[y0:y1, x0:x1]
            restored_c = restored_c[y0:y1, x0:x1]
            info.crop = (int(x0), int(y0), int(x1), int(y1))
    # (15차) 채택 전 점검: 후처리는 '더 깨끗한 같은 문서' 를 만들어야 한다. 글자가 절반 이상 사라지거나
    # 종이가 크게 잘려 나가면(7차 6669a91: 900×600 사진 → 52×87 조각) 하지 않은 쪽을 돌려준다.
    # 펴진 영상은 대부분 종이이므로 면적은 종이 마스크 기준으로 재고, 마스크가 없으면 글자만 본다.
    in_bin = scan_binarize(img)
    ink_in = float((in_bin < 128).mean())
    # (34차) 되살린 글자·헤어라인·히스테리시스로 더한 픽셀은 빼고 잰다: 남은 글자를 메우는 보조이지,
    # 대부분을 지운 결과를 채택하게 하는 근거가 아니다 (그런 페이지는 종전대로 후처리하지 않은 쪽을 돌려준다)
    ink_out = float(((binary < 128) & ~restored_c).mean())
    area_in = float(paper_mask.mean()) if paper_mask is not None else None
    area_out = (out.shape[0] * out.shape[1]) / float(h * w)
    info.ink_in, info.ink_out = round(ink_in, 4), round(ink_out, 4)
    bad_ink = ink_in >= INK_MIN and ink_out < INK_KEEP * ink_in
    bad_area = area_in is not None and area_in >= PAPER_MIN and area_out < AREA_KEEP * area_in
    if bad_ink or bad_area:
        info.rejected = True
        info.notes.append("rejected: ink %.1f%%->%.1f%% area %.0f%%" % (100 * ink_in, 100 * ink_out, 100 * area_out))
        return img, in_bin, info
    return out, binary, info
