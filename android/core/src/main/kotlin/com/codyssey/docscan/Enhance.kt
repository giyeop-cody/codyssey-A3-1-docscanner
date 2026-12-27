package com.codyssey.docscan

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * 펴진 결과의 기본 후처리 (docscan/enhance.py 의 1단계 부분).
 * 조명(배경) 추정 -> 배경 띠·테두리 물체 지우기 -> 반사율 r = I / B (그림자 제거)
 * -> 글자/구김/노이즈 가르기 (히스테리시스) -> 대비 늘이기 -> 언샤프 -> 이진 스캔본 -> 여백 자르기.
 * (11차) 칠해진 면(회색 표 칸·그라데이션·옅은 색 인쇄물)은 조명이 아니라 면으로 보고 색을 보존한다 (Fills.kt).
 * (아직 없음: 검은 섬, 그림 위주 모드, 잡음·흐림 진단)
 */
object Enhance {
    const val INK_CORE = 0.55
    const val FAINT = 0.86
    const val CORE_REACH = 0.004
    const val BG_KERNEL = 0.025
    const val LARGE_KERNEL = 0.12
    const val PAPER_AB = 22.0
    const val PALE_AB = 8.0          // (22차) 조명 추정: 색도 거리가 이보다 크고
    const val PALE_RATIO = 0.35      //        어두워진 정도(ΔL)의 이 배보다 크면 옅은 색 내용 (종이 아님)
    const val TRANSFER_LO = 0.03     // (22차) 전사: 가장 어두운 채널이 이보다 덜 벗어나면 종이(흰색)
    const val TRANSFER_HI = 0.08     //        이보다 더 벗어나면 보정된 반사율 그대로 (사이는 섞는다)
    const val TRANSFER_CHROMA = 0.04 //        채널 차이가 이보다 크고
    const val TRANSFER_TOP = 0.06    //        가장 밝은 채널이 1 - 이 값보다 밝은 '옅은 색' 덩어리만 옮긴다
    const val BG_DIST = 22.0
    const val BG_BAND = 0.15
    const val SPECKLE = 0.0015
    const val SHARPEN = 0.6
    const val FAINT_TEXT = 0.015
    const val RELAX_CORE = 0.15
    const val RELAX_DEPTH = 0.5
    const val EDGE_GROW = 0.006
    const val CROP_MARGIN = 0.02
    const val THICK = 0.012
    const val ISLAND_DARK = 0.6     // (9차 이식) 검은 섬: 조명 추정이 종이 밝기(75% 분위)의 이 배 미만
    const val ISLAND_MAX = 0.15     //            최대 면적 (화면 비율)
    const val ISLAND_SHARP = 0.22   //            윤곽 날카로움 문턱 (그림자 <= 0.19, 인쇄된 검은 도형 >= 0.25)
    const val RESID_GRID = 12       // (23차 이식) 보정 잔여 점검 그리드: 긴 변을 이 수의 칸으로 나눈다
    const val RESID_DEV = 0.04      //            칸의 bg/shade 중앙값이 1 에서 이만큼 벗어나면 잔여 후보
    const val RESID_SPREAD = 0.06   //            이어진 잔여 칸 값 범위가 이보다 크면 조명 잔여, 작으면 고른 면
    const val THICK_SPAN = 0.3      // (24차) 굵은 무채색 덩어리의 창 안 밝기 범위가 이보다 크면 늘이고(바코드), 작으면 반사율을 옮긴다
    const val THICK_SEED = 0.6      // (24차) 넓히기 씨앗: 굵은 덩어리의 5 백분위 밝기가 이보다 어두워야 한다 (구김 그늘 제외)
    const val THICK_GROW = 0.05     // (24차) 굵은 덩어리와 이어진 옅은 영역이 화면의 이 비율보다 작을 때만 덩어리째 남긴다
    const val STROKE = 0.008
    const val DEPTH = 0.22
    const val LOCAL_INK = 0.012
    const val CHROMA = 0.15
    const val FILL_TEXT_DEPTH = 0.05  // (14차) 면 위 글자 씨앗: 면 색으로 나눈 뒤 국소 대비가 이보다 큰 좁은 획
    const val LIGHT_SEED_LUM = 0.90   // (14차) 옅은 글자 씨앗·이진본 글자 판정의 밝기 윗끝 (면의 농담·잡음은 더 밝다)
    const val LIGHT_FAINT = 0.93      // (14차) 면 위·가는 색 글씨가 글자일 수 있는 밝기 윗끝 (FAINT 보다 높다)
    const val LIGHT_CORE_LO = 0.62    // (14차) 획 중심(국소 최솟값)이 이보다 어두우면 검은 글자: 지금 방식 그대로
    const val LIGHT_CORE_HI = 0.82    // (14차) 획 중심이 이보다 밝으면 옅은 글자: 배경을 1에 둔 대비 곡선으로 늘인다
    const val LIGHT_GAMMA = 3.0       // (14차) 옅은 글자의 대비 곡선: 배경(종이·면 색)을 1에 두고 중간톤을 내린다
    const val PAPER_MIN = 0.3
    const val OBJ_CHROMA = 0.25
    const val OBJ_WHITE = 0.3
    const val OBJ_WIN = 0.02
    const val OBJ_MIN = 0.002
    const val OBJ_PAPER = 0.95
    const val DARK_FILL = 0.5
    const val BLUR_SHARP = 0.3     // (12차) 가장자리 기울기 / 대비. 이보다 작으면 흐린 글씨다
    const val BLUR_INK = 0.08      // 흐림이면 이진 스캔본의 글자 문턱을 이만큼 낮춘다
    // (25차) 촘촘한 무늬(바코드, 가는 선 묶음)
    const val PATTERN_LIFT = 0.1    // 틈의 국소 최댓값이 종이(FAINT)보다 이만큼 어두우면 '흐려서 메워지는 틈'
    const val PATTERN_RANGE = 0.2   // 그 창 안의 밝기 범위가 이보다 커야 무늬 (옅은 글자·잡음 제외)
    const val PATTERN_ON = 0.06     // 면 안쪽 픽셀이 덩어리 중앙값에서 이만큼 안이면 '면 색에 머문' 픽셀
    const val PATTERN_FLAT = 0.6    // 그런 픽셀이 이 비율보다 적고
    const val PATTERN_BUSY = 0.6    // 7px 안에서 밝기가 바뀌는 픽셀이 이 비율보다 많은 면 덩어리는 면이 아니라 무늬
    const val BLUR_TEXT_DEPTH = 0.08   // 흐린 글씨: 국소 바탕보다 이만큼만 어두워도 글자로 본다 (씨앗 근처만)
    private const val DIST_L2 = 2      // org.opencv.imgproc.Imgproc.DIST_L2 (openpnp 4.9.0 바인딩에 상수가 없다)
    const val INK_MIN = 0.005      // (15차) 입력 잉크가 이 비율 미만이면 글자 보존 점검을 하지 않는다
    const val INK_KEEP = 0.5       // (15차) 결과 잉크가 입력의 이 비율 미만으로 줄면 후처리를 되돌린다
    const val AREA_KEEP = 0.25     // (15차) 결과 면적이 입력 종이 면적의 이 비율 미만이면 되돌린다
    // (34차 이식) 작은·가는 글자를 구김으로 지우지 않기 (enhance.py 와 같은 값). var: 검증에서 끄고 비교한다.
    @JvmField var SEED_HYST = true      // 씨앗이 닿은 약한 성분이 글자 크기면 통째로 남긴다
    @JvmField var HYST_REL = 0.12       // 씨앗 근처에서 국소 종이보다 이만큼 어두우면 히스테리시스 후보
    @JvmField var RULE_KEEP = true      // (36차) 가로·세로로 곧고 가는 옅은 선(표 괘선)은 씨앗이 없어도 남긴다
    const val RULE_LEN = 0.03           // 괘선으로 볼 최소 길이 (긴 변 비율)
    const val RULE_CONTRAST = 0.06      // 괘선 조각의 양쪽 대비 평균 하한. 구김은 넓고 얕아 이보다 작다
    @JvmField var RULE_CLUTTER = 0.03   // (37차) 괘선 둘레에 씨앗 없는 옅은 잡티가 이 비율을 넘으면 배경 무늬(나뭇결·풀)
    const val RULE_RING = 6.0           // 둘레 반경 (획 두께 배수)
    const val RULE_FRINGE = 7           // 잡티를 셀 때 선 자신의 가장자리(이 크기 사각형으로 넓힌 곳)는 뺀다
    @JvmField var RULE_CROWD = 0.3      // (37차) 선에 수직으로 ±RULE_CROWD_R x t 안의 나란한 괘선 픽셀 비율 상한 (줄무늬)
    const val RULE_CROWD_R = 2
    @JvmField var RULE_CROWD_CROSS = true  // (38차) 수직 괘선에 닿은 선은 밀도 기준에서 뺀다 (그래프 눈금선)
    @JvmField var RULE_REGATE = true       // (38차) 잡티 판정을 단계마다 처음 괘선에서 다시 한다
    @JvmField var RULE_PERP = 0.5          // (39차) 잡티를 셀 때 선에 수직으로 뻗은 옅은 선 조각(그래프 눈금선)은 뺀다. 길이 = 이 값 x 띠 폭
    @JvmField var RULE_PERP_TOUCH = true   // 선에 닿은 수직 조각만 뺀다
    @JvmField var HAIRLINE = 0.08       // 가는 획(헤어라인) 대비 하한. 0 이면 끔
    @JvmField var RESTORE_KEPT = 0.5    // 입력 이진화의 글자 성분 중 결과에 이 비율보다 적게 남은 것을 되살린다. 0 이면 끔
    const val RESTORE_SPAN = 0.5        // 되살린 성분: 국소 종이보다 이만큼 아래를 검정으로 두고 잰다
    const val RESTORE_CONTRAST = 0.12   // 되살릴 성분은 국소 종이보다 이만큼 어두워야 한다
    const val NOISE_SIGMA = 4.0         // (diagnose.py) 3x3 중앙값 잔차의 MAD x 1.48. 넘으면 잡음: 되살리기를 끈다

    class Info {
        var borderFrac = 0.0
        var objectsFrac = 0.0
        var creaseFrac = 0.0
        var fillFrac = 0.0
        var speckles = 0
        var crop: IntArray? = null
        var rejected = false          // (15차) 채택 전 점검에서 걸려 후처리를 되돌렸다
        var inkIn = 0.0               // (15차) 입력 이진화의 잉크 비율
        var inkOut = 0.0              // (15차) 결과 이진화의 잉크 비율
        var transferFrac = 0.0        // (22차) 옮겨 적은(전사한) 옅은 색 면적 비율
        var cells = 0                 // (22차) 표 칸 음영으로 살린 칸 수 (Cells.kt)
        var residualCells = 0         // (23차 이식) 보정 잔여로 고친 그리드 칸 수
        val notes = ArrayList<String>()
    }

    class Result(val clean: Mat, val binary: Mat, val info: Info)

    private fun kodd(k: Double): Int { val kk = max(3, k.toInt()); return if (kk % 2 == 1) kk else kk + 1 }

    /** (획 두께, 글자 높이) px. 어두운 픽셀의 연결 성분마다 거리 변환 최댓값으로 잰다. 낮은 분위(15%)를 써서
     *  크기가 섞인 페이지에서 작은 글씨 쪽에 맞춘다. 잉크가 거의 없으면 0. */
    private fun strokeScale(lum: FloatArray, border: ByteArray, h: Int, w: Int): Pair<Double, Double> {
        var cnt = 0
        val ink = ByteArray(h * w)
        for (i in 0 until h * w)
            if (border[i].toInt() == 0 && lum[i] < 0.5 * (INK_CORE + FAINT)) { ink[i] = 1; cnt++ }
        if (cnt < 64) return 0.0 to 0.0
        val src = MatIO.u8(ink, h, w)
        val dt = Mat(); Imgproc.distanceTransform(src, dt, DIST_L2, 5)
        val dtf = MatIO.floats(dt)
        val lab = Mat(); val st = Mat(); val cent = Mat()
        val n = Imgproc.connectedComponentsWithStats(src, lab, st, cent, 8, CvType.CV_32S)
        val lbl = IntArray(h * w); lab.get(0, 0, lbl)
        val sta = IntArray(n * 5); st.get(0, 0, sta)
        val widths = ArrayList<Float>()
        val heights = ArrayList<Float>()
        for (i in 1 until n) {
            val x = sta[i * 5]; val y = sta[i * 5 + 1]; val bw = sta[i * 5 + 2]; val bh = sta[i * 5 + 3]
            if (sta[i * 5 + 4] < 4) continue
            var mx = 0f
            for (yy in y until y + bh) {
                val row = yy * w
                for (xx in x until x + bw) if (lbl[row + xx] == i && dtf[row + xx] > mx) mx = dtf[row + xx]
            }
            widths.add(2f * mx)
            heights.add(bh.toFloat())
        }
        return if (widths.isEmpty()) 0.0 to 0.0
        else Stats.percentile(widths.toFloatArray(), 15.0) to Stats.percentile(heights.toFloatArray(), 15.0)
    }

    /** (12차) 흐림 진단: 반사율 밝기의 기울기 상위 0.5% / 글자 대비. 계단 경계 폭(px)의 역수에 비례한다. */
    private fun sharpness(r: FloatArray, m: ByteArray, h: Int, w: Int): Double {
        val n = h * w
        val lum = FloatArray(n) { (r[3 * it].coerceIn(0f, 1.2f) + r[3 * it + 1].coerceIn(0f, 1.2f) + r[3 * it + 2].coerceIn(0f, 1.2f)) / 3f * 255f }
        val lm = MatIO.f32(lum, h, w)
        val lb = Mat(); Imgproc.GaussianBlur(lm, lb, Size(0.0, 0.0), 0.7)   // 잡음이 기울기를 부풀리지 않도록
        val gx = Mat(); val gy = Mat()
        Imgproc.Sobel(lb, gx, CvType.CV_32F, 1, 0, 3)
        Imgproc.Sobel(lb, gy, CvType.CV_32F, 0, 1, 3)
        val gxf = MatIO.floats(gx); val gyf = MatIO.floats(gy); val lbf = MatIO.floats(lb)
        val idx = ArrayList<Int>()
        for (i in 0 until n) if (m[i].toInt() != 0) idx.add(i)
        if (idx.isEmpty()) return 1.0
        val gm = FloatArray(idx.size) { hypot(gxf[idx[it]].toDouble(), gyf[idx[it]].toDouble()).toFloat() / 8f }
        val lv = FloatArray(idx.size) { lbf[idx[it]] }
        val contrast = Stats.percentile(lv, 95.0) - Stats.percentile(lv, 0.5)
        return Stats.percentile(gm, 99.5) / max(contrast, 1.0)
    }

    /** 언샤프 마스크: 시그마와 세기를 획 두께에 맞춘다 (가는 획에 σ≈1 블러는 헤일로를 만든다). */
    private fun unsharp(img: Mat, L: Int, sw: Double, amount: Double): Mat {
        val sig = max(0.5, min(max(0.8, L / 2000.0), 0.55 * sw))
        val amt = amount * min(1.0, max(0.4, sw / 2.5))
        val blur = Mat(); Imgproc.GaussianBlur(img, blur, Size(0.0, 0.0), sig)
        val out = Mat(); Core.addWeighted(img, 1 + amt, blur, -amt, 0.0, out)
        return out
    }
    /**
     * (36차) 표 괘선 (enhance._rule_lines): 가로·세로로 길고(긴 변의 RULE_LEN 이상) 가는 옅은 선.
     * 옅은 회색 괘선은 진한 글자 씨앗이 근처에 없어 구김으로 지워졌다 (cv19_01 표 안쪽 선).
     * 조각마다 양쪽 대비(두 옆 종이 중 어두운 쪽 - 선) 평균이 RULE_CONTRAST 이상이어야 한다:
     * 종이 가장자리·그림자 경계는 한쪽이 배경이라 걸러진다.
     */
    private class Found(val horiz: Boolean, val nc: Int, val cc: IntArray, val cnt: IntArray, val ok: BooleanArray)

    private fun ruleLines(lum: FloatArray, lumM: Mat, faint: BooleanArray, sw: Double, L: Int, h: Int, w: Int): BooleanArray {
        val n = h * w
        val k = max(15, (RULE_LEN * L).toInt())
        val t = max(4, (2.5 * sw).roundToInt() + 1)
        val npM = Mat(); Imgproc.dilate(lumM, npM, ellipse(2 * t + 1))
        val np = MatIO.floats(npM)
        val f = ByteArray(n) { if (faint[it] || (lum[it] < 0.93f && min(np[it], 1f) - lum[it] > 0.04f)) 1 else 0 }
        val fM = MatIO.u8(f, h, w)
        val out = BooleanArray(n)
        val found = ArrayList<Found>()
        fun rect(a: Int, b: Int) = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(a.toDouble(), b.toDouble()))
        for (horiz in listOf(true, false)) {
            val fb = Mat(); Imgproc.dilate(fM, fb, if (horiz) rect(1, 3) else rect(3, 1))
            val lnM = Mat(); Imgproc.morphologyEx(fb, lnM, Imgproc.MORPH_OPEN, if (horiz) rect(k, 1) else rect(1, k))
            val lb = MatIO.bytes(lnM)
            val ln = ByteArray(n) { if (lb[it].toInt() != 0 && f[it].toInt() != 0) 1 else 0 }
            val fatM = Mat(); Imgproc.morphologyEx(MatIO.u8(ln, h, w), fatM, Imgproc.MORPH_OPEN, if (horiz) rect(1, t) else rect(t, 1))
            val fatD = Mat(); Imgproc.dilate(fatM, fatD, rect(3, 3))
            val fd = MatIO.bytes(fatD)
            for (i in 0 until n) if (fd[i].toInt() != 0) ln[i] = 0
            val lab = Mat()
            val nc = Imgproc.connectedComponents(MatIO.u8(ln, h, w), lab, 8, CvType.CV_32S)
            if (nc <= 1) continue
            val cc = IntArray(n); lab.get(0, 0, cc)
            val cnt = IntArray(nc); val sum = DoubleArray(nc)
            for (y in 0 until h) for (x in 0 until w) {
                val i = y * w + x; val c = cc[i]
                if (c == 0) continue
                // 선에 수직인 양쪽 2..t+1 px 의 최댓값(옆 종이) 중 어두운 쪽 - 선
                var a = 0f; var b = 0f
                for (d in 2..t + 1) {
                    if (horiz) {
                        a = max(a, lum[min(h - 1, y + d) * w + x]); b = max(b, lum[max(0, y - d) * w + x])
                    } else {
                        a = max(a, lum[y * w + min(w - 1, x + d)]); b = max(b, lum[y * w + max(0, x - d)])
                    }
                }
                cnt[c]++; sum[c] += (min(min(a, b), 1f) - lum[i]).toDouble()
            }
            val ok = BooleanArray(nc) { it != 0 && sum[it] / max(cnt[it], 1) >= RULE_CONTRAST }
            found.add(Found(horiz, nc, cc, cnt, ok))
        }
        for (fd in found) {
            val nc = fd.nc; val cc = fd.cc; val cnt = fd.cnt; val ok = fd.ok; val horiz = fd.horiz
            if (RULE_CROWD < 1) {
                // (37차) 줄무늬(천·블라인드·나뭇결)는 나란한 선이 촘촘하다. 표 괘선 사이는 적어도 글줄 하나만큼 떨어진다.
                val R = RULE_CROWD_R * t
                val selM = Mat(); MatIO.u8(ByteArray(n) { if (ok[cc[it]]) 1 else 0 }, h, w).convertTo(selM, CvType.CV_32F)
                val bM = Mat(); Imgproc.blur(selM, bM, if (horiz) Size(1.0, (2 * R + 1).toDouble()) else Size((2 * R + 1).toDouble(), 1.0))
                val bd = MatIO.floats(bM)
                val cs = DoubleArray(nc)
                for (i in 0 until n) { val c = cc[i]; if (c != 0) cs[c] += bd[i].toDouble() }
                val bad = BooleanArray(nc) { it != 0 && cs[it] / max(cnt[it], 1) > RULE_CROWD }
                val other = found.firstOrNull { it.horiz != horiz }
                if (RULE_CROWD_CROSS && other != null && bad.any { it }) {
                    // (38차) 수직 괘선(축·표 테두리)에 닿은 선은 격자다: 그래프 눈금선은 줄무늬로 버리지 않는다 (48_2)
                    val pd = Mat()
                    Imgproc.dilate(MatIO.u8(ByteArray(n) { if (other.ok[other.cc[it]]) 1 else 0 }, h, w), pd, rect(5, 5))
                    val pb = MatIO.bytes(pd)
                    for (i in 0 until n) { val c = cc[i]; if (c != 0 && pb[i].toInt() != 0) bad[c] = false }
                }
                for (c in 1 until nc) if (bad[c]) ok[c] = false
            }
            for (i in 0 until n) if (ok[cc[i]]) out[i] = true
        }
        for (i in 0 until n) if (!faint[i]) out[i] = false
        return out
    }

    /** (37차) 괘선 조각 가운데 양옆 띠(RULE_RING x 획 두께) 중 깨끗한 쪽의 씨앗 없는 옅은 픽셀 비율이 RULE_CLUTTER 이하인 것만 (enhance._rule_uncluttered) */
    private fun ruleUncluttered(rules: BooleanArray, clutter: ByteArray, sw: Double, h: Int, w: Int): BooleanArray {
        val n = h * w
        val r = max(3, (RULE_RING * sw).roundToInt())
        val lab = Mat()
        val nc = Imgproc.connectedComponents(MatIO.u8(ByteArray(n) { if (rules[it]) 1 else 0 }, h, w), lab, 8, CvType.CV_32S)
        if (nc <= 1) return rules
        val cc = IntArray(n); lab.get(0, 0, cc)
        val rulesM = MatIO.u8(ByteArray(n) { if (rules[it]) 1 else 0 }, h, w)
        var clutH = ByteArray(n) { if (clutter[it].toInt() != 0) 1 else 0 }
        var clutV = clutH.copyOf()
        if (RULE_PERP > 0) {
            // (39차) 그래프 세로축 옆의 눈금선 조각은 씨앗 없는 옅은 픽셀이라 띠를 '지저분'하게 만들었다 (48_2).
            // 선에 수직으로 뻗은 조각은 격자이지 무늬가 아니다. 기울 수 있어 선 방향으로 넓힌 뒤 길이로 연다.
            val ln = max(5, (RULE_PERP * r).toInt())
            val tol = max(3, r / 3) or 1
            val c8 = MatIO.u8(clutH, h, w)
            fun lines(dil: Mat, open: Mat): BooleanArray {
                val a = Mat(); Imgproc.dilate(c8, a, dil)
                val b = Mat(); Imgproc.morphologyEx(a, b, Imgproc.MORPH_OPEN, open)
                val bb = MatIO.bytes(b)
                return BooleanArray(n) { bb[it].toInt() != 0 && clutH[it].toInt() != 0 }
            }
            val hz = lines(rectK(1, tol), rectK(ln, 1))      // 가로로 뻗은 조각 (세로선 옆)
            val vt = lines(rectK(tol, 1), rectK(1, ln))      // 세로로 뻗은 조각 (가로선 옆)
            if (RULE_PERP_TOUCH) {
                val rdM = Mat(); Imgproc.dilate(rulesM, rdM, rectK(5, 5))
                val rd = MatIO.bytes(rdM)
                for (m in arrayOf(hz, vt)) {
                    val lb = Mat()
                    val nm = Imgproc.connectedComponents(MatIO.u8(ByteArray(n) { if (m[it]) 1 else 0 }, h, w), lb, 8, CvType.CV_32S)
                    val cm = IntArray(n); lb.get(0, 0, cm)
                    val tm = BooleanArray(nm)
                    for (i in 0 until n) if (m[i] && rd[i].toInt() != 0) tm[cm[i]] = true
                    tm[0] = false
                    for (i in 0 until n) m[i] = m[i] && tm[cm[i]]
                }
            }
            clutV = ByteArray(n) { if (clutH[it].toInt() != 0 && !hz[it]) 1 else 0 }
            clutH = ByteArray(n) { if (clutH[it].toInt() != 0 && !vt[it]) 1 else 0 }
        }
        if (RULE_FRINGE > 1) {
            // 선 자신의 가장자리(점선의 점 둘레, 번진 테두리)는 잡티로 세지 않는다
            val rd = Mat()
            Imgproc.dilate(rulesM, rd,
                Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(RULE_FRINGE.toDouble(), RULE_FRINGE.toDouble())))
            val rb = MatIO.bytes(rd)
            for (i in 0 until n) if (rb[i].toInt() != 0) { clutH[i] = 0; clutV[i] = 0 }
        }
        // 가로선은 위/아래 띠, 세로선은 왼/오른 띠 가운데 깨끗한 쪽만 본다 (만화 칸 테두리는 여백 쪽이 깨끗하다, 57_1)
        val o = RULE_FRINGE / 2 + 1 + r / 2
        val cfH = Mat(); MatIO.u8(clutH, h, w).convertTo(cfH, CvType.CV_32F)
        val cfV = Mat(); MatIO.u8(clutV, h, w).convertTo(cfV, CvType.CV_32F)
        val bhM = Mat(); Imgproc.blur(cfH, bhM, Size((2 * r + 1).toDouble(), r.toDouble()))
        val bvM = Mat(); Imgproc.blur(cfV, bvM, Size(r.toDouble(), (2 * r + 1).toDouble()))
        val bh = MatIO.floats(bhM); val bv = MatIO.floats(bvM)
        val rf = Mat(); MatIO.u8(ByteArray(n) { if (rules[it]) 1 else 0 }, h, w).convertTo(rf, CvType.CV_32F)
        val hlM = Mat(); Imgproc.blur(rf, hlM, Size((2 * r + 1).toDouble(), 1.0))
        val vlM = Mat(); Imgproc.blur(rf, vlM, Size(1.0, (2 * r + 1).toDouble()))
        val hl = MatIO.floats(hlM); val vl = MatIO.floats(vlM)
        val d = FloatArray(n)
        for (y in 0 until h) for (x in 0 until w) {
            val i = y * w + x
            if (!rules[i]) continue
            d[i] = if (hl[i] >= vl[i]) {
                val ya = min(max(y - o, 0), h - 1); val yb = min(max(y + o, 0), h - 1)
                min(bh[ya * w + x], bh[yb * w + x])
            } else {
                val xa = min(max(x - o, 0), w - 1); val xb = min(max(x + o, 0), w - 1)
                min(bv[y * w + xa], bv[y * w + xb])
            }
        }
        val cnt = IntArray(nc); val sum = DoubleArray(nc)
        for (i in 0 until n) { val c = cc[i]; if (c != 0) { cnt[c]++; sum[c] += d[i].toDouble() } }
        val ok = BooleanArray(nc) { it != 0 && sum[it] / max(cnt[it], 1) <= RULE_CLUTTER }
        return BooleanArray(n) { ok[cc[it]] }
    }

    private fun rectK(a: Int, b: Int) = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(a.toDouble(), b.toDouble()))
    private fun ellipse(k: Int) = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(k.toDouble(), k.toDouble()))
    private fun sz(w: Int, h: Int) = Size(w.toDouble(), h.toDouble())

    @Volatile private var lastResidual = 0

    /** (9차 이식, Python dark_islands) 조명 추정 bg 에 남은 '검은 섬' 마스크 (작은 해상도): bg 밝기가 종이(75% 분위)의
     *  ISLAND_DARK 배 미만인 덩어리 중 화면 테두리에 닿지 않고, 면적이 ISLAND_MAX 이하이며, 윤곽이 날카로운 것. */
    private fun darkIslands(bg: Mat, small: Mat): ByteArray {
        val sh = small.rows(); val sw = small.cols(); val n = sh * sw
        val gM = Mat(); Imgproc.cvtColor(bg, gM, Imgproc.COLOR_BGR2GRAY)
        val lum = MatIO.bytes(gM)
        val p75 = Stats.percentileU8(lum, 75.0)
        val m = ByteArray(n) { if (lum[it].u() < ISLAND_DARK * p75) 1 else 0 }
        val out = ByteArray(n)
        if (m.none { it.toInt() != 0 }) return out
        val ks = kodd(STROKE * max(sh, sw) * 1.5)
        val fM = Mat(); Imgproc.morphologyEx(small, fM, Imgproc.MORPH_CLOSE, ellipse(ks))
        Imgproc.medianBlur(fM, fM, 3)
        val fg = Mat(); Imgproc.cvtColor(fM, fg, Imgproc.COLOR_BGR2GRAY)
        val fb = MatIO.bytes(fg)
        val lg = FloatArray(n) { ln(fb[it].u() + 1f) }
        val R = 4
        fun at(y: Int, x: Int) = lg[y.coerceIn(0, sh - 1) * sw + x.coerceIn(0, sw - 1)]
        val sp = FloatArray(n); val ratio = FloatArray(n)
        for (y in 0 until sh) for (x in 0 until sw) {
            val i = y * sw + x
            sp[i] = max(abs(at(y, x + R) - at(y, x - R)), abs(at(y + R, x) - at(y - R, x)))
            // Sobel ksize=1 은 [-1 0 1] (BORDER_REFLECT_101): 양옆 차의 절반이 한 픽셀 기울기
            fun rf(v: Int, nmax: Int) = if (v < 0) -v else if (v >= nmax) 2 * nmax - 2 - v else v
            val gx = abs(lg[y * sw + rf(x + 1, sw)] - lg[y * sw + rf(x - 1, sw)])
            val gy = abs(lg[rf(y + 1, sh) * sw + x] - lg[rf(y - 1, sh) * sw + x])
            ratio[i] = max(gx, gy) / 2f / max(sp[i], 1e-3f)
        }
        val labM = Mat(); val stM = Mat(); val cenM = Mat()
        val nc = Imgproc.connectedComponentsWithStats(MatIO.u8(m, sh, sw), labM, stM, cenM, 8, CvType.CV_32S)
        val cc = IntArray(n); labM.get(0, 0, cc)
        val cm = MatIO.u8(m, sh, sw)
        for (c in 1 until nc) {
            val x = stM.get(c, 0)[0].toInt(); val y = stM.get(c, 1)[0].toInt()
            val bw = stM.get(c, 2)[0].toInt(); val bh = stM.get(c, 3)[0].toInt(); val a = stM.get(c, 4)[0]
            if (a < 0.002 * n || a > ISLAND_MAX * n) continue
            if (x <= 1 || y <= 1 || x + bw >= sw - 1 || y + bh >= sh - 1) continue
            val comp = ByteArray(n) { if (cc[it] == c) 1 else 0 }
            val dM = Mat(); Imgproc.dilate(MatIO.u8(comp, sh, sw), dM, Mat.ones(3, 3, CvType.CV_8U))
            val db = MatIO.bytes(dM)
            val vals = ArrayList<Float>()
            for (i in 0 until n) if (db[i].toInt() != 0 && comp[i].toInt() == 0 && sp[i] > 0.1f) vals.add(ratio[i])
            if (vals.isNotEmpty() && Stats.median(vals.toFloatArray()) >= ISLAND_SHARP)
                for (i in 0 until n) if (comp[i].toInt() != 0) out[i] = 1
        }
        cm.release()
        val oM = Mat(); Imgproc.dilate(MatIO.u8(out, sh, sw), oM, Mat.ones(3, 3, CvType.CV_8U))
        return MatIO.bytes(oM)
    }

    /** (23차 이식, Python residual_grid) 면 분리가 남긴 그림자 잔여를 그리드로 찾아 그 칸의 조명만 bg 로 되돌린다.
     *  반환: (고친 shade, 잔여 칸 수). bg, shade 는 작은 해상도 float (sh*sw*3), tone 은 0..1. */
    private fun residualGrid(bg: FloatArray, shade: FloatArray, tone: FloatArray, h: Int, w: Int): Pair<FloatArray, Int> {
        val n = h * w
        val s = max(4, ceil(max(h, w) / RESID_GRID.toDouble()).toInt())
        val gh = (h + s - 1) / s; val gw = (w + s - 1) / s
        val q = FloatArray(n) { i -> (0 until 3).sumOf { c -> (bg[3 * i + c] / max(shade[3 * i + c], 1f)).toDouble() }.toFloat() / 3f }
        val filled = BooleanArray(n) { i -> min(tone[3 * i], min(tone[3 * i + 1], tone[3 * i + 2])) < 1 - Fills.TONE_MIN / 2 }
        val qm = FloatArray(gh * gw) { 1f }
        for (gi in 0 until gh) for (gj in 0 until gw) {
            val vals = ArrayList<Float>(); var tot = 0
            for (y in gi * s until min(h, (gi + 1) * s)) for (x in gj * s until min(w, (gj + 1) * s)) {
                tot++; val i = y * w + x
                if (!filled[i]) vals.add(q[i])
            }
            if (vals.size > 0.5 * tot) qm[gi * gw + gj] = Stats.median(vals.toFloatArray()).toFloat()
        }
        val dev = ByteArray(gh * gw) { if (abs(qm[it] - 1f) > RESID_DEV) 1 else 0 }
        val labM = Mat()
        val nc = Imgproc.connectedComponents(MatIO.u8(dev, gh, gw), labM, 8, CvType.CV_32S)
        val cc = IntArray(gh * gw); labM.get(0, 0, cc)
        val resid = ByteArray(gh * gw)
        for (c in 1 until nc) {
            var lo = Float.MAX_VALUE; var hi = -Float.MAX_VALUE
            for (k in cc.indices) if (cc[k] == c) { lo = min(lo, qm[k]); hi = max(hi, qm[k]) }
            if (hi - lo > RESID_SPREAD) for (k in cc.indices) if (cc[k] == c) resid[k] = 1
        }
        val nRes = resid.count { it.toInt() != 0 }
        if (nRes == 0) return shade to 0
        val rd = Mat(); Imgproc.dilate(MatIO.u8(resid, gh, gw), rd, Mat.ones(3, 3, CvType.CV_8U))
        val rb = MatIO.bytes(rd)
        val mf = FloatArray(n) { i -> val y = i / w; val x = i % w; rb[(y / s) * gw + (x / s)].toFloat() }
        val mb = Mat(); Imgproc.GaussianBlur(MatIO.f32(mf, h, w), mb, Size(0.0, 0.0), s / 2.0)
        val m = MatIO.floats(mb)
        val out = FloatArray(n * 3) { j -> val i = j / 3; val a = if (filled[i]) 0f else m[i]; shade[j] * (1 - a) + bg[j] * a }
        return out to nRes
    }

    /** 채널마다 '글자 없는 종이 밝기' (원래 크기). (bg uint8, 조명 shade float h*w*3, 면 색 tone u8 h*w*3) */
    fun estimateBackground(img: Mat, scale: Double = 0.25): Triple<Mat, FloatArray, ByteArray> {
        val h = img.rows(); val w = img.cols()
        val small = Mat(); Imgproc.resize(img, small, sz(max(8, (w * scale).toInt()), max(8, (h * scale).toInt())), 0.0, 0.0, Imgproc.INTER_AREA)
        val sh = small.rows(); val sw = small.cols()
        val k = kodd(BG_KERNEL * max(sh, sw))
        var bg = Mat(); Imgproc.morphologyEx(small, bg, Imgproc.MORPH_CLOSE, ellipse(k))
        Imgproc.medianBlur(bg, bg, kodd((k / 2).toDouble()))
        val k2 = kodd(LARGE_KERNEL * max(sh, sw))
        // 종이와 색도가 다른 곳(색 도형, 사진)의 조명은 주변 종이에서 정규화 컨볼루션으로 채운다.
        val labM = Mat(); Imgproc.cvtColor(bg, labM, Imgproc.COLOR_BGR2Lab)
        val lab = MatIO.bytes(labM)
        val n = sh * sw
        val Lv = ByteArray(n) { lab[3 * it] }
        val med = Stats.percentileU8(Lv, 50.0)
        val bright = { i: Int -> Lv[i].u() >= med }
        val ra = Stats.percentileU8(ByteArray(n) { lab[3 * it + 1] }, 50.0, n, bright)
        val rb = Stats.percentileU8(ByteArray(n) { lab[3 * it + 2] }, 50.0, n, bright)
        val rl = Stats.percentileU8(Lv, 50.0, n, bright)
        // (22차) 옅은 색 내용(연분홍 칸, 메모지, 번진 형광펜)은 PAPER_AB 보다 색도 차이가 작아 조명으로 흡수되어
        // 반사율이 1(흰색)이 됐다. 그림자는 많이 어두워지고 색은 조금 바뀐다(ΔL 크고 ab 작음), 옅은 색은 조금 어두워지고
        // 색이 바뀐다: ab > max(PALE_AB, PALE_RATIO·ΔL) 이면 종이에서 뺀다.
        val paper = FloatArray(n) {
            val ab = hypot(lab[3 * it + 1].u() - ra, lab[3 * it + 2].u() - rb)
            val dL = max(rl - Lv[it].u(), 0.0)
            if (ab < PAPER_AB && !(ab > max(PALE_AB, PALE_RATIO * dL))) 1f else 0f
        }
        // (9차 이식) 검은 섬(인쇄된 검은 도형, 카메라 사진)은 종이가 아니다: 조명을 주변 종이에서 채운다
        val isl = darkIslands(bg, small)
        for (i in 0 until n) if (isl[i].toInt() != 0) paper[i] = 0f
        val pm = paper.average()
        if (pm > 0.2 && pm < 0.999) {
            val sig = k2 / 3.0
            val bgb = MatIO.bytes(bg)
            val num = FloatArray(n * 3) { bgb[it].u() * paper[it / 3] }
            val nb = Mat(); Imgproc.GaussianBlur(MatIO.f32(num, sh, sw, 3), nb, Size(0.0, 0.0), sig)
            val db = Mat(); Imgproc.GaussianBlur(MatIO.f32(paper, sh, sw, 1), db, Size(0.0, 0.0), sig)
            val nf = MatIO.floats(nb); val df = MatIO.floats(db)
            val out = ByteArray(n * 3) { i ->
                if (paper[i / 3] > 0) bgb[i] else {
                    val v = nf[i] / max(df[i / 3], 1e-3f)
                    (if (v <= 0f) 0 else if (v >= 255f) 255 else floor(v).toInt()).toByte()
                }
            }
            bg = MatIO.u8(out, sh, sw, 3)
        }
        val bgUp = Mat(); Imgproc.resize(bg, bgUp, sz(w, h), 0.0, 0.0, Imgproc.INTER_LINEAR)
        val bgF = Mat(); bg.convertTo(bgF, CvType.CV_32F)
        // (11차) 칠해진 면을 조명에서 떼어 낸다: 조명 S 와 면 색 tone 으로 나눈다.
        val bgS = MatIO.floats(bgF)
        val ks = kodd(STROKE * max(sh, sw) * 1.5)
        val fineM = Mat(); Imgproc.morphologyEx(small, fineM, Imgproc.MORPH_CLOSE, ellipse(ks))
        Imgproc.medianBlur(fineM, fineM, 3)
        val fine = MatIO.bytes(fineM)
        val fineF = FloatArray(sh * sw * 3) { fine[it].u().toFloat() }
        var (shadeS, ed) = Fills.separate(bgS, fine, sh, sw, k)
        var tone = Fills.layer(fineF, shadeS, union(ed.first, ed.second), sh, sw, bgS, null)
        // (12차) 면이 남은 곳의 경계만 다시 써서 조명을 한 번 더 정제한다. 표 줄 안의 그림자진 종이는
        // 면이 아니므로 그곳의 기울기는 지우지 않는다(지우면 조명이 그림자를 따라가지 못해 종이가 회색으로 남는다).
        val known = ByteArray(sh * sw) { i -> if (min(tone[3 * i], min(tone[3 * i + 1], tone[3 * i + 2])) < 1f) 1 else 0 }
        val kd = Mat(); Imgproc.dilate(MatIO.u8(known, sh, sw), kd, Mat.ones(7, 7, CvType.CV_8U))
        val keep = MatIO.bytes(kd)
        val vx2 = ByteArray(sh * sw) { if (ed.first[it].toInt() != 0 && keep[it].toInt() != 0) 1 else 0 }
        val vy2 = ByteArray(sh * sw) { if (ed.second[it].toInt() != 0 && keep[it].toInt() != 0) 1 else 0 }
        val (shade2, _) = Fills.separate(bgS, fine, sh, sw, k, Pair(vx2, vy2), keep)
        tone = Fills.layer(fineF, shade2, union(vx2, vy2), sh, sw, bgS, known)
        // (24차 이식) 조명은 Python 과 같이 면을 뗀 조명(shade2)을 쓴다. 지금까지는 bg 를 그대로 조명으로 써서 닫힘 커널보다
        // 굵은 고른 내용(작은 명도 단계 띠, 회색 상자)이 조명으로 흡수되어 하얗게 지워졌다. 면 분리가 남기는 그림자 잔여는
        // 그리드 점검(residualGrid, 23차)으로 그 칸만 bg 로 되돌린다.
        val (shadeFix, nResid) = residualGrid(bgS, shade2, tone, sh, sw)
        lastResidual = nResid
        val shUp = Mat(); Imgproc.resize(MatIO.f32(shadeFix, sh, sw, 3), shUp, sz(w, h), 0.0, 0.0, Imgproc.INTER_LINEAR)
        // 면 색은 메모리를 아끼려고 u8 (0..255 = 0..1) 로 원래 크기에 올린다
        val toneM = MatIO.f32(tone, sh, sw, 3)
        val tone8 = Mat(); toneM.convertTo(tone8, CvType.CV_8U, 255.0)
        val toneUp = Mat(); Imgproc.resize(tone8, toneUp, sz(w, h), 0.0, 0.0, Imgproc.INTER_LINEAR)
        return Triple(bgUp, MatIO.floats(shUp), MatIO.bytes(toneUp))
    }

    private fun union(a: ByteArray, b: ByteArray) = ByteArray(a.size) { if (a[it].toInt() != 0 || b[it].toInt() != 0) 1 else 0 }

    /** 테두리에 닿은 덩어리 (stats 로) 를 out 에 1 로 칠한다. keep(i, x,y,w,h,area) 가 true 인 것만. */
    /** (25차 이식) 1/4 해상도의 면 찾기에서 평균 회색으로 보인 촘촘한 무늬(막대 묶음·바코드)는 면이 아니다.
     *  면이면 안쪽 픽셀 대부분이 덩어리 중앙값(면 색)에 머문다. 무늬는 중앙값 근처 픽셀이 적고 거의 모든 곳에서
     *  7px 안에 밝기가 바뀐다 (명도 단계 띠는 단 경계에서만 바뀌어 면으로 남는다). 무늬 덩어리는 면에서 빼고 tone = 1. */
    private fun rejectPatternFills(isFill: BooleanArray, r: FloatArray, tone: ByteArray, h: Int, w: Int): String? {
        val n = h * w
        val lumR = FloatArray(n) {
            min(1.2f, 0.114f * r[3 * it] + 0.587f * r[3 * it + 1] + 0.299f * r[3 * it + 2])
        }
        val fillB = ByteArray(n) { if (isFill[it]) 1 else 0 }
        val lab = Mat()
        val m = Imgproc.connectedComponents(MatIO.u8(fillB, h, w), lab, 8, CvType.CV_32S)
        val cc = IntArray(n); lab.get(0, 0, cc)
        val inM = Mat(); Imgproc.erode(MatIO.u8(fillB, h, w), inM, ellipse(5))
        val inner = MatIO.bytes(inM)
        val lm = MatIO.f32(lumR, h, w)
        val k7 = Mat.ones(7, 7, CvType.CV_8U)
        val dM = Mat(); Imgproc.dilate(lm, dM, k7); val eM = Mat(); Imgproc.erode(lm, eM, k7)
        val dv = MatIO.floats(dM); val ev = MatIO.floats(eM)
        val vals = Array(m) { ArrayList<Float>() }
        val busy = IntArray(m)
        for (i in 0 until n) if (inner[i].toInt() != 0 && cc[i] > 0) {
            vals[cc[i]].add(lumR[i])
            if (dv[i] - ev[i] > 2 * PATTERN_ON) busy[cc[i]]++
        }
        val bad = BooleanArray(m)
        for (i in 1 until m) {
            val v = vals[i]
            if (v.size < 50) continue
            val sorted = v.toFloatArray(); sorted.sort()
            val med = if (sorted.size % 2 == 1) sorted[sorted.size / 2] else 0.5f * (sorted[sorted.size / 2 - 1] + sorted[sorted.size / 2])
            val on = v.count { abs(it - med) < PATTERN_ON }
            bad[i] = on < PATTERN_FLAT * v.size && busy[i] > PATTERN_BUSY * v.size
        }
        val nb = bad.count { it }
        if (nb == 0) return null
        for (i in 0 until n) if (bad[cc[i]]) {
            isFill[i] = false; tone[3 * i] = -1; tone[3 * i + 1] = -1; tone[3 * i + 2] = -1
        }
        return "pattern: $nb fill(s) are patterns"
    }

    private fun components(m: ByteArray, h: Int, w: Int, keep: (Int, Int, Int, Int, Int, Int, IntArray) -> Boolean): ByteArray {
        val lab = Mat(); val st = Mat(); val cen = Mat()
        val n = Imgproc.connectedComponentsWithStats(MatIO.u8(m, h, w), lab, st, cen, 8, CvType.CV_32S)
        val cc = IntArray(h * w); lab.get(0, 0, cc)
        val s = IntArray(n * 5); st.get(0, 0, s)
        val ok = BooleanArray(n)
        for (i in 1 until n) ok[i] = keep(i, s[5 * i], s[5 * i + 1], s[5 * i + 2], s[5 * i + 3], s[5 * i + 4], cc)
        return ByteArray(h * w) { if (ok[cc[it]]) 1 else 0 }
    }

    /** 펴진 좌표 종이 마스크 밖의, 화면 테두리에 닿은 덩어리 (가장자리 그늘선까지 grow 만큼 넓힘). */
    fun borderFromPaperMask(paper: ByteArray, h: Int, w: Int): ByteArray {
        val non = ByteArray(h * w) { if (paper[it].toInt() == 0) 1 else 0 }
        val out = components(non, h, w) { _, x, y, ww, hh, _, _ -> x == 0 || y == 0 || x + ww >= w || y + hh >= h }
        val k = kodd(EDGE_GROW * max(h, w))
        val d = Mat(); Imgproc.dilate(MatIO.u8(out, h, w), d, ellipse(k))
        return MatIO.bytes(d)
    }

    /** 종이 마스크가 없을 때: 조명 추정 bg 의 색이 종이 기준색과 먼, 테두리에 닿은 덩어리. */
    fun borderBackground(bg: Mat): ByteArray {
        val h = bg.rows(); val w = bg.cols()
        val labM = Mat(); Imgproc.cvtColor(bg, labM, Imgproc.COLOR_BGR2Lab)
        val lab = MatIO.bytes(labM)
        // (11차) 기준색은 화면 중앙이 아니라 '가장 밝은 큰 면', 즉 종이다. 표가 페이지 대부분을 덮으면 중앙이
        // 회색 면이 되고, 종이인 흰 여백이 기준과 달라 배경 띠로 몰린다. 그러면 면 전체가 배경에 닿은 것으로
        // 보여 지워진다. 밝은 쪽(종이)을 기준으로 잡으면 어두운 배경(책상)만 배경 띠로 남는다.
        val thr = Stats.percentileU8(ByteArray(h * w) { lab[3 * it] }, 70.0)
        val bright = { i: Int -> lab[3 * i].u() >= thr }
        val ref = DoubleArray(3) { c -> Stats.percentileU8(ByteArray(h * w) { lab[3 * it + c] }, 50.0, h * w, bright) }
        val m = ByteArray(h * w) {
            val dl = 0.35 * (lab[3 * it].u() - ref[0]); val da = lab[3 * it + 1].u() - ref[1]; val db = lab[3 * it + 2].u() - ref[2]
            if (sqrt(dl * dl + da * da + db * db) > BG_DIST) 1 else 0
        }
        val bh = (BG_BAND * h).toInt(); val bw = (BG_BAND * w).toInt()
        return components(m, h, w) { i, x, y, ww, hh, area, cc ->
            val touches = x == 0 || y == 0 || x + ww >= w || y + hh >= h
            if (!touches || area < 0.002 * h * w) false else {
                var deep = 0
                for (yy in max(y, bh) until min(y + hh, h - bh)) for (xx in max(x, bw) until min(x + ww, w - bw))
                    if (cc[yy * w + xx] == i) deep++
                deep <= 0.2 * area
            }
        }
    }

    /** 화면 테두리로 들어온 문서 아닌 물체 (상대 채도, 흰 바탕 비율). */
    fun borderObjects(img: Mat, r: FloatArray, paper: ByteArray?, scale: Double = 0.25): ByteArray {
        val h = img.rows(); val w = img.cols()
        val sw = max(8, (w * scale).toInt()); val sh = max(8, (h * scale).toInt())
        val imS = Mat(); Imgproc.resize(img, imS, sz(sw, sh), 0.0, 0.0, Imgproc.INTER_AREA)
        val rc = FloatArray(r.size) { r[it].coerceIn(0f, 1.2f) }
        val rsM = Mat(); Imgproc.resize(MatIO.f32(rc, h, w, 3), rsM, sz(sw, sh), 0.0, 0.0, Imgproc.INTER_AREA)
        val im = MatIO.bytes(imS); val rs = MatIO.floats(rsM)
        val n = sw * sh
        val k = kodd(OBJ_WIN * max(sw, sh))
        val rel = FloatArray(n) {
            val b = im[3 * it].u(); val g = im[3 * it + 1].u(); val rr = im[3 * it + 2].u()
            val mx = max(b, max(g, rr)); val mn = min(b, min(g, rr))
            if ((mx - mn).toFloat() / max(mx, 1) > OBJ_CHROMA) 1f else 0f
        }
        val white = FloatArray(n) { if ((rs[3 * it] + rs[3 * it + 1] + rs[3 * it + 2]) / 3 > 0.85f) 1f else 0f }
        fun boxBlur(a: FloatArray, kk: Int): FloatArray {
            val o = Mat(); Imgproc.blur(MatIO.f32(a, sh, sw), o, Size(kk.toDouble(), kk.toDouble())); return MatIO.floats(o)
        }
        val colB = boxBlur(rel, k); val texB = boxBlur(white, 2 * k + 1)
        val col = ByteArray(n) { if (colB[it] > 0.5f) 1 else 0 }
        val tex = ByteArray(n) { if (texB[it] < OBJ_WHITE) 1 else 0 }
        val ps: ByteArray? = paper?.let {
            val o = Mat(); Imgproc.resize(MatIO.u8(it, h, w), o, sz(sw, sh), 0.0, 0.0, Imgproc.INTER_NEAREST); MatIO.bytes(o)
        }
        val out = ByteArray(n)
        for ((m0, needOneSide) in listOf(col to true, tex to false)) {
            val mc = Mat(); Imgproc.morphologyEx(MatIO.u8(m0, sh, sw), mc, Imgproc.MORPH_CLOSE, Mat.ones(k, k, CvType.CV_8U))
            val sel = components(MatIO.bytes(mc), sh, sw) { i, x, y, ww, hh, area, cc ->
                if (area < OBJ_MIN * sw * sh) return@components false
                val l = x == 0; val t = y == 0; val rr = x + ww >= sw; val b = y + hh >= sh
                if (!(l || t || rr || b)) return@components false
                if (needOneSide && ((l && rr) || (t && b))) return@components false
                if (ps != null) {
                    var inP = 0
                    for (yy in y until y + hh) for (xx in x until x + ww) { val j = yy * sw + xx; if (cc[j] == i && ps[j].toInt() != 0) inP++ }
                    if (inP >= OBJ_PAPER * area) return@components false
                }
                true
            }
            for (j in 0 until n) if (sel[j].toInt() != 0) out[j] = 1
        }
        val d = Mat(); Imgproc.dilate(MatIO.u8(out, sh, sw), d, Mat.ones(3, 3, CvType.CV_8U))
        val up = Mat(); Imgproc.resize(d, up, sz(w, h), 0.0, 0.0, Imgproc.INTER_NEAREST)
        return MatIO.bytes(up)
    }

    /** (24차) 진한 부분(5 백분위 밝기 < THICK_SEED)이 있는 굵은 덩어리와 이어진 옅은 영역(lum < 1 - TRANSFER_LO)을
     *  덩어리째 굵은 내용·남길 픽셀로 넓힌다. 그 영역이 화면의 THICK_GROW 이상이면(그림자 잔여가 남은 종이와 이어짐)
     *  씨앗 둘레 tk 만큼만. 글자로 남긴 픽셀과 색 내용은 건드리지 않는다. thick, keep 을 고친다. */
    private fun growThick(thick: BooleanArray, keep: BooleanArray, lum: FloatArray, keepout: ByteArray,
                          colorful: BooleanArray, tk: Int, h: Int, w: Int) {
        val n = h * w
        if (!thick.any { it }) return
        val labT = Mat()
        val nT = Imgproc.connectedComponents(MatIO.u8(ByteArray(n) { if (thick[it]) 1 else 0 }, h, w), labT, 8, CvType.CV_32S)
        val ccT = IntArray(n); labT.get(0, 0, ccT)
        val hist = Array(nT) { IntArray(256) }
        for (i in 0 until n) if (ccT[i] > 0) hist[ccT[i]][(lum[i] / 1.2f * 255).toInt().coerceIn(0, 255)]++
        val dark = BooleanArray(nT)
        for (t in 1 until nT) {
            val tot = hist[t].sum(); var acc = 0; var b = 0
            while (b < 255 && acc + hist[t][b] < 0.05 * tot) { acc += hist[t][b]; b++ }
            dark[t] = (b + 0.5) / 255.0 * 1.2 < THICK_SEED
        }
        val seed = ByteArray(n) { if (dark[ccT[it]]) 1 else 0 }
        val lightc = ByteArray(n) { if (lum[it] < 1 - TRANSFER_LO && keepout[it].toInt() == 0) 1 else 0 }
        val labL = Mat(); val stL = Mat(); val cenL = Mat()
        val nL = Imgproc.connectedComponentsWithStats(MatIO.u8(lightc, h, w), labL, stL, cenL, 8, CvType.CV_32S)
        val ccL = IntArray(n); labL.get(0, 0, ccL)
        val hit = BooleanArray(nL)
        for (i in 0 until n) if (seed[i].toInt() != 0) hit[ccL[i]] = true
        hit[0] = false
        for (l in 1 until nL) if (stL.get(l, Imgproc.CC_STAT_AREA)[0] >= THICK_GROW * n) hit[l] = false
        val dM = Mat(); Imgproc.dilate(MatIO.u8(seed, h, w), dM, ellipse(tk))
        val db = MatIO.bytes(dM)
        for (i in 0 until n) {
            val z = hit[ccL[i]] || (db[i].toInt() != 0 && lightc[i].toInt() != 0)
            if (z && !colorful[i] && !(keep[i] && !thick[i])) { thick[i] = true; keep[i] = true }
        }
    }

    /** (22차) 종이에 가까운 반사율만 흰색: 가장 어두운 채널이 TRANSFER_LO 보다 덜 벗어나면 1, TRANSFER_HI 보다 더
     *  벗어나면 반사율 그대로, 사이는 섞는다 (채널을 같은 비율로 섞어 색조는 그대로). */
    private fun paperWhite(r: FloatArray, i: Int, c: Int): Double {
        val a = r[3 * i].coerceIn(0f, 1f); val b = r[3 * i + 1].coerceIn(0f, 1f); val d = r[3 * i + 2].coerceIn(0f, 1f)
        val dev = 1.0 - min(a, min(b, d))
        val t = ((dev - TRANSFER_LO) / (TRANSFER_HI - TRANSFER_LO)).coerceIn(0.0, 1.0)
        return 1 - t * (1 - r[3 * i + c].coerceIn(0f, 1f))
    }

    /** (22차) 옮겨 적을 곳: 종이에서 벗어났고(TRANSFER_LO) 색이 있으며 한 채널은 종이처럼 밝은 덩어리 (옅은 색 잉크는
     *  빛을 한두 채널만 뺀다; 남은 그림자·구김 음영은 모든 채널을 함께 어둡게 한다). 가는 것(색수차 테두리)은 열기로
     *  떼고, 이미 글자·면으로 처리한 곳(done)과 배경 띠 근처(keepout)는 뺀다. Python enhance._transfer 와 같다. */
    private fun transferMask(r: FloatArray, done: BooleanArray, keepout: ByteArray, sw: Double, h: Int, w: Int): BooleanArray {
        val n = h * w
        val tint = ByteArray(n) {
            val a = r[3 * it].coerceIn(0f, 1f); val b = r[3 * it + 1].coerceIn(0f, 1f); val d = r[3 * it + 2].coerceIn(0f, 1f)
            val lo = min(a, min(b, d)); val hi = max(a, max(b, d))
            if (keepout[it].toInt() == 0 && 1 - lo > TRANSFER_LO && hi - lo > TRANSFER_CHROMA && hi > 1 - TRANSFER_TOP) 1 else 0
        }
        val m = Mat(); Imgproc.morphologyEx(MatIO.u8(tint, h, w), m, Imgproc.MORPH_OPEN, ellipse(kodd(max(5.0, 2.5 * sw))))
        val mb = MatIO.bytes(m)
        return BooleanArray(n) { mb[it].toInt() != 0 && !done[it] }
    }

    /** (깨끗한 컬러, 이진 스캔본, 정보). paperMask: 펴진 좌표 종이 마스크 (0/1), 없으면 null. */
    /** (34차 이식, diagnose.noise_sigma) 흰 종이(반사율 평균 > 0.85) 위에서 (영상 - 3x3 중앙값) 의 MAD x 1.4826. */
    private fun noiseSigma(img: Mat, r: FloatArray, m: ByteArray, n: Int): Double {
        val g = Mat(); Imgproc.cvtColor(img, g, Imgproc.COLOR_BGR2GRAY)
        val md = Mat(); Imgproc.medianBlur(g, md, 3)
        val gb = MatIO.bytes(g); val mb = MatIO.bytes(md)
        val res = ArrayList<Float>()
        for (i in 0 until n) {
            if (m[i].toInt() == 0) continue
            val mean = (r[3 * i].coerceIn(0f, 2f) + r[3 * i + 1].coerceIn(0f, 2f) + r[3 * i + 2].coerceIn(0f, 2f)) / 3f
            if (mean > 0.85f) res.add(abs(gb[i].u() - mb[i].u()).toFloat())
        }
        return if (res.isEmpty()) 0.0 else 1.4826 * Stats.median(res.toFloatArray())
    }

    /** (34차 이식, enhance._restore_glyphs) 지운 글자 되살리기. 입력의 적응형 이진화로 찾은 글자 크기 성분이 결과에서
     *  RESTORE_KEPT 보다 적게 남았으면 국소 대비로 다시 그린다 (out 을 제자리에서 고친다). 되살린 픽셀 마스크를 돌려준다. */
    private fun restoreGlyphs(img: Mat, r: FloatArray, lum: FloatArray, lumM: Mat, out: ByteArray, keepout: ByteArray,
                              border: ByteArray, L: Int, h: Int, w: Int): BooleanArray {
        val n = h * w
        val res = BooleanArray(n)
        val ib = MatIO.bytes(Pre.scanBinarize(img))
        val g = ByteArray(n) { if (ib[it].u() < 128 && keepout[it].toInt() == 0 && border[it].toInt() == 0) 1 else 0 }
        val lab = Mat(); val st = Mat(); val cen = Mat()
        val m = Imgproc.connectedComponentsWithStats(MatIO.u8(g, h, w), lab, st, cen, 8, CvType.CV_32S)
        if (m <= 1) return res
        val cc = IntArray(n); lab.get(0, 0, cc)
        val sa = IntArray(m * 5); st.get(0, 0, sa)
        val k = kodd(0.01 * L)
        val bigM = Mat(); Imgproc.dilate(lumM, bigM, ellipse(k))
        val paper = MatIO.floats(bigM).also { for (i in it.indices) it[i] = min(it[i], 1f) }
        val keptN = DoubleArray(m); val lsum = DoubleArray(m); val psum = DoubleArray(m)
        val cmin = FloatArray(m) { 2f }
        for (i in 0 until n) {
            val l = cc[i]
            if (l == 0) continue
            if ((out[3 * i].u() + out[3 * i + 1].u() + out[3 * i + 2].u()) / (3.0 * 255) < 0.8) keptN[l] += 1.0
            lsum[l] += lum[i]; psum[l] += paper[i]
            if (lum[i] < cmin[l]) cmin[l] = lum[i]
        }
        val minA = max(6.0, (SPECKLE * L) * (SPECKLE * L))
        val ok = BooleanArray(m)
        val lo = FloatArray(m)
        for (l in 1 until m) {
            val area = sa[5 * l + 4].toDouble()
            val ext = max(sa[5 * l + 2], sa[5 * l + 3])
            val pm = psum[l] / area; val lm = lsum[l] / area
            ok[l] = keptN[l] / area < RESTORE_KEPT && area >= minA && ext <= 0.04 * L &&
                pm - cmin[l] > 2 * RESTORE_CONTRAST && pm - lm > RESTORE_CONTRAST
            lo[l] = min(cmin[l].toDouble(), pm - RESTORE_SPAN).toFloat()
        }
        for (i in 0 until n) {
            val l = cc[i]
            if (l == 0 || !ok[l]) continue
            res[i] = true
            val v = ((lum[i] - lo[l]) / max(paper[i] - lo[l], 0.05f)).coerceIn(0f, 1f)
            val sc = v / max(lum[i], 1e-3f)
            for (c in 0 until 3) {
                val gv = floor((r[3 * i + c] * sc).coerceIn(0f, 1f) * 255.0).toInt()
                if (gv < out[3 * i + c].u()) out[3 * i + c] = gv.toByte()
            }
        }
        return res
    }

    fun enhance(img: Mat, paperMask0: ByteArray?, crop: Boolean = true, sharpen: Boolean = true,
                relaxFaint: Boolean = true): Result {
        val info = Info()
        val h = img.rows(); val w = img.cols(); val n = h * w
        val L = max(h, w)
        var paperMask = paperMask0
        if (paperMask != null) {
            val frac = paperMask.count { it.toInt() != 0 }.toDouble() / n
            if (frac < PAPER_MIN) { info.notes.add("paper mask ${"%.0f".format(frac * 100)}% < 30%: ignored"); paperMask = null }
        }
        val (bg, shade, tone) = estimateBackground(img)
        val border = if (paperMask != null) borderFromPaperMask(paperMask, h, w) else borderBackground(bg)
        // 그림자 제거: 반사율 r = I / B
        val px = MatIO.bytes(img)
        var r = FloatArray(n * 3) { px[it].u() / max(shade[it], 1f) }
        val obj = borderObjects(img, r, paperMask)
        info.objectsFrac = obj.count { it.toInt() != 0 }.toDouble() / n
        for (i in 0 until n) if (obj[i].toInt() != 0) border[i] = 1
        info.borderFrac = border.count { it.toInt() != 0 }.toDouble() / n
        // (11차) 칠해진 면: 면 색으로 한 번 더 나눠 글자만 가른 뒤, 마지막에 면 색을 다시 입힌다.
        // 종이만 흰색으로 정규화되고 회색 표 칸·그라데이션·옅은 색 인쇄물은 색을 그대로 남긴다.
        val isFill = BooleanArray(n) {
            border[it].toInt() == 0 &&
                min(tone[3 * it].u(), min(tone[3 * it + 1].u(), tone[3 * it + 2].u())) / 255f < 1f - Fills.TONE_MIN / 2
        }
        var anyFill = false
        for (i in 0 until n) if (isFill[i]) { anyFill = true; break }
        if (anyFill) {
            var anyBorder = false
            for (i in 0 until n) if (border[i].toInt() != 0) { anyBorder = true; break }
            if (anyBorder) {
                // 배경 띠에 둘레의 절반 이상이 닿은 면은 번진 것이므로 버린다
                val fillB = ByteArray(n) { if (isFill[it]) 1 else 0 }
                val lab = Mat(); val st = Mat(); val cen = Mat()
                val m = Imgproc.connectedComponentsWithStats(MatIO.u8(fillB, h, w), lab, st, cen, 8, CvType.CV_32S)
                val cc = IntArray(n); lab.get(0, 0, cc)
                val sa = IntArray(m * 5); st.get(0, 0, sa)
                val er = Mat(); Imgproc.erode(MatIO.u8(fillB, h, w), er, Mat.ones(3, 3, CvType.CV_8U))
                val eb = MatIO.bytes(er)
                val ring = ByteArray(n) { if (fillB[it].toInt() != 0 && eb[it].toInt() == 0) 1 else 0 }
                val nearB = Mat()
                Imgproc.dilate(MatIO.u8(ByteArray(n) { if (border[it].toInt() != 0) 1 else 0 }, h, w), nearB,
                    Mat.ones(5, 5, CvType.CV_8U))
                val nb = MatIO.bytes(nearB)
                for (i in 1 until m) {
                    val x = sa[5 * i]; val y = sa[5 * i + 1]; val ww = sa[5 * i + 2]; val hh = sa[5 * i + 3]
                    var rc = 0; var rn = 0
                    for (yy in y until y + hh) {
                        val row = yy * w
                        for (xx in x until x + ww) {
                            val j = row + xx
                            if (cc[j] == i && ring[j].toInt() != 0) { rc++; if (nb[j].toInt() != 0) rn++ }
                        }
                    }
                    if (rc > 0 && rn.toDouble() / rc > 0.5) for (j in 0 until n) if (cc[j] == i) isFill[j] = false
                }
            }
        }
        if (anyFill) rejectPatternFills(isFill, r, tone, h, w)?.let { info.notes.add(it) }
        // (22차 이식) 표 칸의 옅은 음영 (Cells.kt = cells.py): 선 양쪽 밝기 비로 푼 칸 반사율. 경계로 찾은 면보다 우선한다.
        // 조명 추정이 넓은 옅은 칸(0.95 회색, 큰 연파랑 면)을 조명으로 삼켜 하얗게 지웠다.
        val div = FloatArray(n * 3) { tone[it].u() / 255f }
        var cells = try { Cells.tableCells(img) } catch (e: Exception) { null }
        info.residualCells = lastResidual
        if (info.residualCells > 0) {
            // (23차 이식) 그림자가 표를 가로지르면 선을 따라 잰 비가 고르지 않아 칸이 버려진다: 그림자를 뺀 영상으로
            // 한 번 더 찾고, 아직 칸이 아닌 곳의 칸만 보탠다.
            val rb = ByteArray(n * 3) { (px[it].u() / max(shade[it], 1f) * 235f).roundToInt().coerceIn(0, 255).toByte() }
            val c2 = try { Cells.tableCells(MatIO.u8(rb, h, w, 3)) } catch (e: Exception) { null }
            if (c2 != null && c2.colors.isNotEmpty()) {
                val labels = cells?.labels?.copyOf() ?: IntArray(n)
                val colors = ArrayList(cells?.colors ?: emptyList())
                val tot = IntArray(c2.colors.size + 1); val hit = IntArray(c2.colors.size + 1)
                for (i in 0 until n) { val l = c2.labels[i]; if (l > 0) { tot[l]++; if (labels[i] > 0) hit[l]++ } }
                for (l in 1..c2.colors.size) {
                    if (tot[l] == 0 || hit[l] >= 0.5 * tot[l]) continue
                    colors.add(c2.colors[l - 1])
                    for (i in 0 until n) if (c2.labels[i] == l && labels[i] == 0) labels[i] = colors.size
                }
                cells = Cells.Result(labels, colors, colors.size)
            }
        }
        info.cells = cells?.cells ?: 0
        val members = if (cells == null) emptyList() else List(cells.colors.size) { ArrayList<Int>() }
        if (cells != null) for (i in 0 until n) {
            val l = cells.labels[i]
            if (l > 0 && border[i].toInt() == 0) members[l - 1].add(i)
        }
        if (cells != null) for ((ci, col) in cells.colors.withIndex()) {
            val idxs = members[ci]
            if (idxs.isEmpty()) continue
            // 조명이 칸 음영을 이미 흡수했을 수 있다: 칸 안 '글자 아닌' 픽셀의 r 수준(75 분위)으로 나눈다
            val lvl = DoubleArray(3) { c -> Stats.percentile(FloatArray(idxs.size) { r[3 * idxs[it] + c] }, 75.0) }
            // 칠할 색은 글자 아닌 픽셀의 중앙값 (칸 안 조명이 고르지 않으면 75 분위가 밝은 쪽으로 밀린다)
            val bright = idxs.filter { min(r[3 * it], min(r[3 * it + 1], r[3 * it + 2])) > 0.6f }
            val med = if (bright.size > 20) DoubleArray(3) { c -> Stats.median(FloatArray(bright.size) { r[3 * bright[it] + c] }) } else lvl
            for (c in 0 until 3) {
                val lv = max(min(lvl[c], col[c].toDouble()), 0.05).toFloat()
                val tc = min(med[c], col[c].toDouble()).coerceIn(0.05, 1.0)
                for (i in idxs) {
                    val t8 = min(tone[3 * i + c].u(), (tc * 255).roundToInt())
                    tone[3 * i + c] = t8.toByte()
                    div[3 * i + c] = lv
                }
            }
            for (i in idxs) isFill[i] = true
        }
        var fillCnt = 0
        for (i in 0 until n) if (isFill[i]) fillCnt++
        info.fillFrac = fillCnt.toDouble() / n
        // 이진 스캔본에서 '진한 면' 판정에 쓸 반사율 (면 색으로 나누기 전)
        val lumAbs = FloatArray(n) {
            0.114f * r[3 * it].coerceIn(0f, 1f) + 0.587f * r[3 * it + 1].coerceIn(0f, 1f) +
                0.299f * r[3 * it + 2].coerceIn(0f, 1f)
        }
        val r0 = r
        r = FloatArray(n * 3) { if (isFill[it / 3]) r0[it] / max(div[it], 0.05f) else r0[it] }
        r = FloatArray(n * 3) { r[it].coerceIn(0f, 1.2f) }
        // (12차) 흐림 진단: 가장자리 기울기 / 대비가 작으면 글자 획이 넓게 번려 있다.
        val dm = ByteArray(n) { if (border[it].toInt() == 0) 1 else 0 }
        val dmUse = if (dm.count { it.toInt() != 0 } >= 0.05 * n) dm else ByteArray(n) { 1 }
        val blurry = sharpness(r0, dmUse, h, w) < BLUR_SHARP
        // (34차 이식) 잡음 진단은 되살리기를 끄는 데만 쓴다 (잡음 점이 글자 크기 성분으로 되살아난다)
        val noisy = RESTORE_KEPT > 0 && noiseSigma(img, r0, dmUse, n) > NOISE_SIGMA
        if (noisy) info.notes.add("noise: glyph restore off")
        if (blurry) info.notes.add("blur: unsharp x2, ink threshold -$BLUR_INK")
        val sharpenAmt = if (blurry) SHARPEN * 2 else SHARPEN
        var inkMid = 0.5 * (INK_CORE + FAINT)
        if (blurry) inkMid -= BLUR_INK
        // lum = gray(uint8(r*255/1.2)) * 1.2/255
        val r8 = ByteArray(n * 3) { floor((r[it] * 255f / 1.2f).toDouble()).toInt().coerceIn(0, 255).toByte() }
        val g8 = Mat(); Imgproc.cvtColor(MatIO.u8(r8, h, w, 3), g8, Imgproc.COLOR_BGR2GRAY)
        val gb = MatIO.bytes(g8)
        val lum = FloatArray(n) { gb[it].u() * 1.2f / 255f }
        val lumM = MatIO.f32(lum, h, w)
        // (10차) 커널은 페이지 크기가 아니라 획 두께에 맞춘다: 작은 글씨(획 1~2px)에 긴 변 0.8% 닫힘과
        // 0.4% 씨앗 확장을 걸면 옆 글자·구멍이 붙어 더 알아보기 어려워진다.
        val (sw0, gh0) = strokeScale(lum, border, h, w)
        val sw = max(1.0, if (sw0 > 0) sw0 else STROKE * L)
        val lk = kodd(min(max(2.2 * sw, 3.0), LOCAL_INK * L))
        // 국소 깊이 (작은 닫힘 - 원래): 좁고 깊은 획 = 글자
        val sk = kodd(min(max(1.6 * sw, 3.0), STROKE * L))
        var reach = kodd(min(max(1.6 * sw, 3.0), 2 * CORE_REACH * L + 1))
        val cl = Mat(); Imgproc.morphologyEx(lumM, cl, Imgproc.MORPH_CLOSE, ellipse(sk))
        val clf = MatIO.floats(cl)
        var depth = FloatArray(n) { clf[it] - lum[it] }
        if (blurry) {
            // 흐린 글씨는 획이 넓게 번져 작은 닫힘으로는 바탕이 돌아오지 않아 깊이가 거의 잡히지 않는다(씨앗 없음).
            // 번진 획 두께에 맞춘 닫힘으로도 잰다. 구김은 이보다 넓고 얕아 여전히 깊이가 작다.
            val skb = kodd(min(max(2.5 * sw, 5.0), STROKE * L))
            val cl2 = Mat(); Imgproc.morphologyEx(lumM, cl2, Imgproc.MORPH_CLOSE, ellipse(skb))
            val cl2f = MatIO.floats(cl2)
            depth = FloatArray(n) { max(depth[it], cl2f[it] - lum[it]) }
            reach = max(reach, kodd(min(max(2.5 * sw, 5.0), 2 * CORE_REACH * L + 1)))
        }
        // 배경 띠(손, 책상)과 그 경계의 어두운 선(손 그림자의 가장자리, 종이 가장자리 그늘)은 글자가 아니다:
        // 띠에서 EDGE_GROW 만큼 안쪽까지 글자로 보지 않는다.
        val kg = kodd(max(3.0, EDGE_GROW * L))
        val koM = Mat(); Imgproc.dilate(MatIO.u8(border, h, w), koM, ellipse(kg))
        val keepout = MatIO.bytes(koM)
        // 번진 글씨는 반사율이 0.85~0.95 에 머는다: '국소 바탕보다 조금 어두운' 픽셀도 글자로 보고 씨앗 근처만 남긴다.
        val faint = BooleanArray(n) {
            (lum[it] < FAINT || (blurry && depth[it] > BLUR_TEXT_DEPTH)) && keepout[it].toInt() == 0
        }
        val tk = kodd(max(THICK * L, 2.5 * sw))
        val thM = Mat(); Imgproc.morphologyEx(MatIO.u8(ByteArray(n) { if (faint[it]) 1 else 0 }, h, w), thM, Imgproc.MORPH_OPEN, ellipse(tk))
        val thb = MatIO.bytes(thM)
        val thick = BooleanArray(n) { thb[it].toInt() != 0 }
        val colorful = BooleanArray(n) {
            val a = r[3 * it]; val b = r[3 * it + 1]; val c = r[3 * it + 2]
            max(a, max(b, c)) - min(a, min(b, c)) > CHROMA
        }
        // (14차) 가는 색 글씨(연한 파란 글자)와 면 위 글자는 밝기가 FAINT 위에 머문다. 색이 있거나 면 위인
        // 픽셀은 글자 후보로 본다. 배경 띠(keepout)는 그대로 뺀다.
        for (i in 0 until n)
            if (keepout[i].toInt() == 0 && lum[i] < LIGHT_FAINT && (colorful[i] || isFill[i])) faint[i] = true
        // (14차) 면 위 글자 씨앗을 찾을 영역: 면 마스크는 잉크를 빼므로 면 위의 글자는 구멍이다. 구멍을 메우고
        // (닫힘) 바깥쪽을 뺀 내부에서만 찾는다 — 면과 종이의 경계는 국소 대비가 커서 글자처럼 보이기 때문이다.
        var fillZone: BooleanArray? = null
        if (isFill.any { it }) {
            val kz = kodd(2 * sw + 1)
            val solidM = Mat()
            Imgproc.morphologyEx(MatIO.u8(ByteArray(n) { if (isFill[it]) 1 else 0 }, h, w), solidM,
                                 Imgproc.MORPH_CLOSE, ellipse(kz))
            val innerM = Mat(); Imgproc.erode(solidM, innerM, ellipse(5))
            val ib = MatIO.bytes(innerM)
            fillZone = BooleanArray(n) { ib[it].toInt() != 0 }
        }
        var keep = BooleanArray(n)
        var core = ByteArray(n)
        var anyBorder = false
        for (i in 0 until n) if (border[i].toInt() != 0) { anyBorder = true; break }
        val zone = if (anyBorder) {
            val kz = 3 * kg - 2
            val zM = Mat(); Imgproc.dilate(MatIO.u8(border, h, w), zM, ellipse(if (kz % 2 == 1) kz else kz + 1))
            MatIO.bytes(zM)
        } else null
        val deepRelax = if (blurry) 0.35 else RELAX_DEPTH
        var hystAdd = BooleanArray(n)
        // (34차 이식) 히스테리시스 후보에 쓰는 국소 종이 (씨앗과 무관해 한 번만 잰다)
        val plH = if (SEED_HYST && HYST_REL > 0) {
            val pM = Mat(); Imgproc.dilate(lumM, pM, ellipse(lk + 2)); MatIO.floats(pM)
        } else null
        val ghH = max(gh0, 4 * sw)
        var thickTouch: ByteArray? = null
        var rules = if (RULE_KEEP) ruleLines(lum, lumM, faint, sw, L, h, w) else BooleanArray(n)
        if (zone != null && rules.any { it }) {
            // 글자 씨앗과 같은 규칙: 배경 띠에 닿는 선은 종이 가장자리·접힘 그늘이다 (cv19_04)
            val labR = Mat()
            val nR = Imgproc.connectedComponents(MatIO.u8(ByteArray(n) { if (rules[it]) 1 else 0 }, h, w), labR, 8, CvType.CV_32S)
            val ccR = IntArray(n); labR.get(0, 0, ccR)
            val touch = BooleanArray(nR)
            for (i in 0 until n) if (zone[i].toInt() != 0) touch[ccR[i]] = true
            touch[0] = false
            for (i in 0 until n) if (touch[ccR[i]]) rules[i] = false
        }
        val rules0 = rules.copyOf()
        if (rules.any { it }) info.notes.add("rules kept: ${"%.2f".format(100.0 * rules.count { it } / n)}% px")
        for ((inkCore, deep) in listOf(INK_CORE to DEPTH, (INK_CORE + RELAX_CORE) to DEPTH * deepRelax)) {
            val fz = fillZone
            val c0 = ByteArray(n) {
                val base = keepout[it].toInt() == 0 && (lum[it] < inkCore || (depth[it] > deep && lum[it] < FAINT))
                // (14차) 면 위 글자는 국소 대비가 작아 전역 DEPTH 로는 씨앗이 되지 못한다. 면 안에서는
                // '면보다 조금만 어두운 좁은 획'도 씨앗으로 본다 (구김·면의 농담은 이보다 넓고 얕아 깊이가 작다).
                val fs = fz != null && fz[it] && keepout[it].toInt() == 0 &&
                        depth[it] > FILL_TEXT_DEPTH && lum[it] < LIGHT_SEED_LUM
                if (base || fs) 1 else 0
            }
            val minA = (SPECKLE * L) * (SPECKLE * L)
            var nSmall = 0
            core = components(c0, h, w) { _, _, _, _, _, area, _ -> if (area < minA) { nSmall++; false } else true }
            info.speckles = nSmall
            if (zone != null) {
                // 배경 띠(손·책상)에 붙어서 시작하는 어두운 성분은 띠의 그림자 가장자리·그늘선이다: 손이 플래시를
                // 막아 생긴 그림자의 경계는 좁고 깊어 글자 씨앗처럼 보이지만 띠에서 떨어져 끝난다.
                val labC = Mat(); val stC = Mat(); val cenC = Mat()
                val nC = Imgproc.connectedComponentsWithStats(MatIO.u8(core, h, w), labC, stC, cenC, 8, CvType.CV_32S)
                if (nC > 1) {
                    val ccC = IntArray(n); labC.get(0, 0, ccC)
                    val touch = BooleanArray(nC)
                    for (i in 0 until n) if (zone[i].toInt() != 0) touch[ccC[i]] = true
                    touch[0] = false
                    core = ByteArray(n) { if (touch[ccC[it]]) 0 else core[it] }
                }
            }
            val nearM = Mat(); Imgproc.dilate(MatIO.u8(core, h, w), nearM, ellipse(reach))
            val nb = MatIO.bytes(nearM)
            var crease = 0
            val nearSeed = BooleanArray(n) { nb[it].toInt() != 0 || thick[it] || colorful[it] }
            if (RULE_CLUTTER < 1 && (if (RULE_REGATE) rules0 else rules).any { it }) {
                // (37차) 배경 무늬 속 선 조각은 둘레가 씨앗 없는 잡티로 가득하다. 표 괘선 둘레는 글자·괘선 자신뿐이다.
                // (38차) 단계마다 처음 괘선에서 다시 가른다: 엄격한 단계에서 흐린 글자가 잡티로 세져 지워진 표 선이
                // 완화 단계에서 돌아오게 (48_2)
                val src = if (RULE_REGATE) rules0 else rules
                val cl = ByteArray(n) { if (faint[it] && !nearSeed[it] && !src[it]) 1 else 0 }
                rules = ruleUncluttered(src, cl, sw, h, w)
            }
            keep = BooleanArray(n) {
                // 흐린 글씨 판정(crease)은 괘선과 무관하게 씨앗으로만 한다 (47_1)
                if (faint[it] && !nearSeed[it]) crease++
                faint[it] && (nearSeed[it] || rules[it])
            }
            if (SEED_HYST) {
                // (34차 이식) 히스테리시스: 작은 글자의 가는 획(세리프 'a' 의 둥근 부분)은 씨앗에서 reach 보다 멀어 지워졌다.
                // 씨앗이 닿은 약한 성분이 글자 크기면 통째로 남긴다. 씨앗 근처(글자 높이 안)에서는 절대 문턱(FAINT) 대신
                // 국소 종이보다 HYST_REL 이상 어두운 것도 후보. 굵은 덩어리에 붙은 성분은 그 덩어리의 옅은 끝이라 뺀다.
                val ng = if (plH != null) {
                    val nM = Mat(); Imgproc.dilate(MatIO.u8(core, h, w), nM, ellipse(kodd(max(3.0, ghH)))); MatIO.bytes(nM)
                } else null
                val fc = ByteArray(n) {
                    val base = faint[it] && !thick[it]
                    val rel = ng != null && ng[it].toInt() != 0 && lum[it] < min(plH!![it], 1f) - HYST_REL &&
                        keepout[it].toInt() == 0 && !thick[it]
                    if (base || rel) 1 else 0
                }
                val labF = Mat(); val stF = Mat(); val cenF = Mat()
                val nF = Imgproc.connectedComponentsWithStats(MatIO.u8(fc, h, w), labF, stF, cenF, 8, CvType.CV_32S)
                val ccF = IntArray(n); labF.get(0, 0, ccF)
                val sF = IntArray(nF * 5); stF.get(0, 0, sF)
                if (thickTouch == null) {
                    val tM = Mat(); Imgproc.dilate(MatIO.u8(ByteArray(n) { if (thick[it]) 1 else 0 }, h, w), tM, Mat.ones(3, 3, CvType.CV_8U))
                    thickTouch = MatIO.bytes(tM)
                }
                val hasSeed = BooleanArray(nF); val tt = BooleanArray(nF)
                for (i in 0 until n) {
                    if (core[i].toInt() != 0) hasSeed[ccF[i]] = true
                    if (thickTouch!![i].toInt() != 0) tt[ccF[i]] = true
                }
                val whole = BooleanArray(nF) {
                    it > 0 && hasSeed[it] && !tt[it] && sF[5 * it + 2] <= 3 * ghH && sF[5 * it + 3] <= 2 * ghH
                }
                hystAdd = BooleanArray(n) { whole[ccF[it]] && !keep[it] }
                for (i in 0 until n) if (hystAdd[i]) keep[i] = true
            }
            info.creaseFrac = crease.toDouble() / n
            if (info.creaseFrac <= FAINT_TEXT || !relaxFaint) break
            info.notes.add("faint text: ${"%.1f".format(info.creaseFrac * 100)}% faint pixels without seed -> relaxed seeds")
        }
        // (24차) 굵은 덩어리의 옅은 쪽 끝(명도 단계 70~90% 칸, 사진의 밝은 부분)은 FAINT 언저리라 픽셀마다 남거나
        // 지워져 얼룩이 된다. 진한 부분이 있는 굵은 덩어리와 이어진 '종이보다 조금이라도 어두운' 영역을 덩어리째 남긴다.
        growThick(thick, keep, lum, keepout, colorful, tk, h, w)
        // (14차) 면 위 씨앗은 면의 잡음 점(1~3px)도 건다. 글자는 획이 이어져 덩어리가 크므로, 면 안에서 덩어리가
        // 4px 미만인 것은 지운다 (글자의 점·가느다란 조각은 주변 획과 이어져 남는다).
        fillZone?.let { fz ->
            if (keep.any { it }) {
                val ft = ByteArray(n) { if (keep[it] && fz[it]) 1 else 0 }
                val kept = components(ft, h, w) { _, _, _, _, _, area, _ -> area >= 4 }
                for (i in 0 until n) if (fz[i] && kept[i].toInt() == 0) keep[i] = false
            }
        }
        // 대비 늘이기: 전역 [INK_CORE*0.5, FAINT] -> [0,1], 글자는 국소 최솟값(획 중심)을 검정으로
        val lo = INK_CORE * 0.5; val hi = FAINT
        val er = Mat(); Imgproc.erode(lumM, er, ellipse(lk))
        Imgproc.GaussianBlur(er, er, Size(0.0, 0.0), lk / 2.0)
        val rmin = MatIO.floats(er)
        // (25차) 촘촘한 무늬는 흐림 때문에 틈이 종이 밝기까지 못 올라간다: 틈 쪽도 국소값(창 안 최댓값)을 흰 점으로 늘인다
        val dmx = Mat(); Imgproc.dilate(lumM, dmx, ellipse(lk))
        Imgproc.GaussianBlur(dmx, dmx, Size(0.0, 0.0), lk / 4.0)
        val rmax = MatIO.floats(dmx)
        // (24차) 굵은 무채색 덩어리는 반사율을 옮긴다. 국소 대비가 큰 곳(흐려 붙은 바코드 막대)만 종전처럼 늘인다.
        val kr = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(tk.toDouble(), tk.toDouble()))
        val dlM = Mat(); Imgproc.dilate(lumM, dlM, kr)
        val elM = Mat(); Imgproc.erode(lumM, elM, kr)
        val dl = MatIO.floats(dlM); val el = MatIO.floats(elM)
        val out = ByteArray(n * 3)
        val lightText = BooleanArray(n)
        // (34차 이식) 헤어라인: 옆 줄기보다 옅은 가는 획은 국소 최솟값(rmin, 옆 줄기)으로 늘이면 거의 흰색이 된다.
        // 자기 획 중심(3x3 최솟값)과 국소 종이 사이로 다시 늘인다. 흐림 진단이면 끈다 (번진 막대가 굵어진다).
        val hair = BooleanArray(n)
        val useHair = HAIRLINE > 0 && !blurry
        var m3 = FloatArray(0); var paperL = FloatArray(0)
        if (useHair) {
            val e3 = Mat(); Imgproc.erode(lumM, e3, Mat.ones(3, 3, CvType.CV_8U)); m3 = MatIO.floats(e3)
            val pM = Mat(); Imgproc.dilate(lumM, pM, ellipse(lk + 2))
            paperL = MatIO.floats(pM).also { for (i in it.indices) it[i] = min(it[i], 1f) }
        }
        val transfer = transferMask(r0, BooleanArray(n) { keep[it] || isFill[it] }, keepout, sw, h, w)
        info.transferFrac = transfer.count { it }.toDouble() / n
        for (i in 0 until n) {
            if (!keep[i]) {
                // (22차) 전사: 글자로 남기지 않은 화소라도 옅은 색 덩어리는 그림자를 뺀 반사율을 그대로 옮긴다
                if (transfer[i]) for (c in 0 until 3) out[3 * i + c] = floor(paperWhite(r0, i, c) * 255).toInt().toByte()
                else { out[3 * i] = -1; out[3 * i + 1] = -1; out[3 * i + 2] = -1 }
                continue
            }
            if (colorful[i]) {
                // (22차) 색이 있는 남긴 내용은 늘이지 않고 옮겨 적는다: FAINT(0.86) 흰 점 늘이기는 옅은 색의 밝은 채널을
                // 1 로 잘라 색조를 지웠다. 굵은 무채색 면은 종전대로 늘인다 (남은 그림자 음영이 얼룩으로 남지 않게).
                for (c in 0 until 3) out[3 * i + c] = floor(paperWhite(r, i, c) * 255).toInt().toByte()
                continue
            }
            val text = !(thick[i] || colorful[i])
            val loL = min(rmin[i].toDouble(), hi - 0.2)
            // (14차) 옅은 글자(연한 인쇄 글자·가는 색 글씨·면 위 글자)는 획 중심 밝기가 0.65~0.85 에 머문다.
            // 종이 기준 FAINT 로 늘이면 하얗게 클리핑되므로, 획 중심이 옅은 글자에만 '배경을 1에 둔 대비 곡선'을
            // 섞어 건다. 검은 글자는 그대로라 가장자리가 두꺼워지지 않는다. 채널 비율은 지키므로 색은 그대로다.
            val t = ((rmin[i] - LIGHT_CORE_LO) / (LIGHT_CORE_HI - LIGHT_CORE_LO)).coerceIn(0.0, 1.0)
            val light = t * t * (3 - 2 * t)
            lightText[i] = text && light > 0.5
            val isHair = useHair && text && m3[i] > rmin[i] + 0.1f && paperL[i] - m3[i] > HAIRLINE &&
                lum[i] < paperL[i] - HAIRLINE / 2
            val h3 = if (isHair) ((lum[i] - m3[i]) / max(paperL[i] - m3[i], 0.05f)).coerceIn(0f, 1f) / max(lum[i], 1e-3f) else 0f
            if (isHair) hair[i] = lum[i] < 0.5f * (m3[i] + paperL[i])
            val g = max(lum[i].toDouble(), 1e-3)
            val curvedG = ((g - lo) / (1 - lo)).coerceIn(0.0, 1.0).pow(LIGHT_GAMMA)
            val crisp = ((dl[i] - el[i] - THICK_SPAN) / 0.1).coerceIn(0.0, 1.0)
            val hiL = min(rmax[i].toDouble(), hi)
            val pat = if (!text) 0.0 else ((hi - rmax[i]) / PATTERN_LIFT).coerceIn(0.0, 1.0) *
                ((hiL - rmin[i] - PATTERN_RANGE) / 0.1).coerceIn(0.0, 1.0)
            for (c in 0 until 3) {
                val v = r[3 * i + c].toDouble()
                var s = ((v - lo) / (hi - lo)).coerceIn(0.0, 1.0)
                if (text) s = min(s, ((v - loL) / (hi - loL)).coerceIn(0.0, 1.0))
                if (pat > 0) s = (1 - pat) * s + pat * ((v - rmin[i]) / max(hiL - rmin[i], 0.05)).coerceIn(0.0, 1.0)
                if (text) s = (1 - light) * s + light * (v * curvedG / g)
                else s = (1 - crisp) * paperWhite(r, i, c) + crisp * s
                if (isHair) s = min(s, h3 * v)
                out[3 * i + c] = floor(s * 255).toInt().toByte()
            }
        }
        // 면 색을 다시 입힌다 (종이는 tone = 1 이라 그대로 흰색)
        for (i in 0 until n) if (isFill[i]) for (c in 0 until 3) {
            val v = out[3 * i + c].u() * (tone[3 * i + c].u() / 255f)
            out[3 * i + c] = v.roundToInt().coerceIn(0, 255).toByte()
        }
        // (34차 이식) 지운 글자 되살리기 (restoreGlyphs). 잡음 진단이면 끈다.
        val restored = if (RESTORE_KEPT > 0 && !noisy) restoreGlyphs(img, r, lum, lumM, out, keepout, border, L, h, w) else BooleanArray(n)
        val nRest = restored.count { it }
        if (nRest > 0) info.notes.add("restored glyphs: ${"%.2f".format(100.0 * nRest / n)}% px")
        var clean = MatIO.u8(out, h, w, 3)
        if (sharpen) clean = unsharp(clean, L, sw, sharpenAmt)
        // (25차) 무채색 글자는 국소 최솟값과 최댓값의 가운데로 가른다: 흐린 가장자리가 50% 를 지나는 곳이 실제 경계
        // (34차 이식) 이번에 더한 글자 픽셀(헤어라인·되살리기·히스테리시스): 채택 점검의 잉크 비율에서는 뺀다
        val added = BooleanArray(n)
        val bin = ByteArray(n) {
            val inkText0 = if (keep[it] && !(thick[it] || colorful[it]) && !lightText[it]) {
                val mid = min(0.5 * (rmin[it] + min(rmax[it], 1f)), inkMid)
                lum[it] < mid || (core[it].toInt() != 0 && lum[it] < 0.5 * (rmin[it] + 1))
            } else keep[it] && (lum[it] < inkMid || core[it].toInt() != 0) || lightText[it]
            if (((hair[it] || restored[it]) && !inkText0) || hystAdd[it]) added[it] = true
            val inkText = inkText0 || hair[it] || restored[it]
            val inkFill = isFill[it] && lumAbs[it] < DARK_FILL
            if (inkText || inkFill) 0 else -1
        }
        var binary = MatIO.u8(bin, h, w)
        if (crop) {
            var x0 = w; var y0 = h; var x1 = -1; var y1 = -1
            for (i in 0 until n) if (bin[i].toInt() == 0) {
                val y = i / w; val x = i % w
                if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y
            }
            if (x1 >= 0) {
                val m = (CROP_MARGIN * L).toInt()
                val cx0 = max(0, x0 - m); val cx1 = min(w, x1 + 1 + m); val cy0 = max(0, y0 - m); val cy1 = min(h, y1 + 1 + m)
                if ((cx1 - cx0).toLong() * (cy1 - cy0) < 0.97 * h * w) {
                    val rect = Rect(cx0, cy0, cx1 - cx0, cy1 - cy0)
                    clean = Mat(clean, rect).clone(); binary = Mat(binary, rect).clone()
                    info.crop = intArrayOf(cx0, cy0, cx1, cy1)
                }
            }
        }
        // (15차) 채택 전 점검: 후처리는 '더 깨끗한 같은 문서' 를 만들어야 한다. 글자가 절반 이상 사라지거나
        // 종이가 크게 잘려 나가면(7차: 900×600 사진 → 52×87 조각) 하지 않은 쪽을 돌려준다.
        val inBin = Pre.scanBinarize(img)
        val ib = MatIO.bytes(inBin)
        var inkInN = 0
        for (i in 0 until n) if (ib[i].u() < 128) inkInN++   // (34차) u(): 부호 있는 바이트(255 = -1)로 세면 입력·결과 모두 늘 100% 였다
        val ob = MatIO.bytes(binary)
        var inkOutN = 0
        val cr = info.crop
        val cx0 = cr?.get(0) ?: 0; val cy0 = cr?.get(1) ?: 0; val bw = binary.cols()
        for (i in 0 until ob.size) if (ob[i].u() < 128 && !added[(cy0 + i / bw) * w + cx0 + i % bw]) inkOutN++
        val areaOut = clean.rows().toLong() * clean.cols() / (h.toDouble() * w)
        val areaIn = paperMask?.let { pm -> pm.count { it.toInt() != 0 }.toDouble() / n }
        info.inkIn = inkInN.toDouble() / n
        info.inkOut = if (ob.isEmpty()) 0.0 else inkOutN.toDouble() / ob.size
        val badInk = info.inkIn >= INK_MIN && info.inkOut < INK_KEEP * info.inkIn
        val badArea = areaIn != null && areaIn >= PAPER_MIN && areaOut < AREA_KEEP * areaIn
        if (badInk || badArea) {
            info.rejected = true
            info.notes.add("rejected: ink %.1f%%->%.1f%% area %.0f%%".format(100 * info.inkIn, 100 * info.inkOut, 100 * areaOut))
            return Result(img, inBin, info)
        }
        return Result(clean, binary, info)
    }
}
