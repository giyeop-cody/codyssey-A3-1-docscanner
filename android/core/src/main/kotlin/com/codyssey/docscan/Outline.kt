package com.codyssey.docscan

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/**
 * (13차) Level 2: 종이 위·아래 외곽선의 곡률로 펴기. 글자 줄이 없어도 되는 원통 곡면 모델.
 *
 * 페이지를 '가로 방향으로만 휜 종이'(일반 원통면)로 본다. 원근 보정된 좌표에서 종이의 위·아래 외곽선은
 * 종이가 평평하면 수평 직선이고, 휘어 있으면 그 곡률만큼 굽는다. 두 외곽선의 처짐 dTop(x), dBot(x) 을
 * 세로로 잇은 것이 페이지의 세로 변위장이다.
 *
 *     v(x, y) = dTop(x) (1 - t) + dBot(x) t,   t = (y - yTop(x)) / (yBot(x) - yTop(x))
 *     Y = y + v(x, Y)  →  Y (1 - B) = y + A  →  y = (Y + A) / (1 - B)
 *
 * 가로 방향은 종이가 휜 만큼 눌려 보이므로 외곽선의 기울기로 호 길이를 적분해 되돌린다.
 *
 * docscan/outline_sheet.py 와 같은 식이다. 참고: Kim·Koo·Cho, "Document dewarping via text-line based
 * optimization", Pattern Recognition 48(11), 2015 (서울대) 와 그 뒤를 잇는 Kil·Seo·Koo·Cho, ICDAR 2017.
 */
object Outline {
    const val MIN_SPAN = 0.5      // 위(아래) 외곽선이 폭의 이 비율 이상 이어져야 쓴다
    const val DEV_MAX = 0.12       // 처짐이 높이의 이 비율을 넘으면 외곽이 아니다 (접힘·배경)
    const val SMOOTH = 0.006       // 처짐 곡선을 부드럽게 하는 시그마 (긴 변 비율)
    const val STEP = 6             // 외곽선을 재는 열 간격

    class Maps(val mx: FloatArray, val my: FloatArray, val sh: Int, val sw: Int, val info: Map<String, Any>)

    /** 열마다 종이의 첫(위)·마지막(아래) 픽셀. 화면 끝에 닿은 열은 잘려 나간 것이므로 뺀다. */
    private fun columns(paper: ByteArray, inphoto: ByteArray?, sh: Int, sw: Int, which: Int): Pair<FloatArray, FloatArray>? {
        val xs = ArrayList<Float>(); val ys = ArrayList<Float>()
        for (x in 0 until sw step STEP) {
            var first = -1; var last = -1
            for (y in 0 until sh) if (paper[y * sw + x].toInt() != 0) { if (first < 0) first = y; last = y }
            if (first < 0) continue
            val y = if (which == 0) first else last
            if (y <= 1 || y >= sh - 2) continue
            val q = y + (if (which == 0) 2 else -2)
            if (inphoto != null && !(q in 0 until sh && inphoto[q * sw + x].toInt() != 0)) continue
            xs.add(x.toFloat()); ys.add(y + (if (which == 0) -0.5f else 0.5f))
        }
        if (xs.size < 8) return null
        return xs.toFloatArray() to ys.toFloatArray()
    }

    /** 1차 직선에 맞추고 튀는 점을 뺀 뒤 (xs, ys, 기울기·절편) 를 돌려준다. */
    private fun robustLine(xs: FloatArray, ys: FloatArray): Triple<FloatArray, FloatArray, DoubleArray>? {
        var (a, b) = fit(xs, ys)
        for (it in 0 until 2) {
            val r = FloatArray(xs.size) { i -> ys[i] - (a * xs[i] + b) }
            val med = median(r)
            val mad = median(FloatArray(r.size) { i -> abs(r[i] - med) }) + 1e-6f
            val keep = ArrayList<Int>()
            for (i in xs.indices) if (abs(r[i] - med) < 4f * 1.4826f * mad) keep.add(i)
            if (keep.size < 8) return null
            val kx = FloatArray(keep.size) { xs[keep[it]] }; val ky = FloatArray(keep.size) { ys[keep[it]] }
            val (a2, b2) = fit(kx, ky); a = a2; b = b2
            if (it == 1) {
                val mx = FloatArray(keep.size) { xs[keep[it]] }; val my = FloatArray(keep.size) { ys[keep[it]] }
                return Triple(mx, my, doubleArrayOf(a.toDouble(), b.toDouble()))
            }
        }
        return Triple(xs, ys, doubleArrayOf(a.toDouble(), b.toDouble()))
    }

    private fun fit(xs: FloatArray, ys: FloatArray): Pair<Float, Float> {
        val n = xs.size
        var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0
        for (i in 0 until n) { sx += xs[i]; sy += ys[i]; sxx += xs[i].toDouble() * xs[i]; sxy += xs[i].toDouble() * ys[i] }
        val d = n * sxx - sx * sx
        if (abs(d) < 1e-9) return 0f to (sy / n).toFloat()
        val a = (n * sxy - sx * sy) / d
        return a.toFloat() to ((sy - a * sx) / n).toFloat()
    }

    private fun median(v: FloatArray): Float {
        val s = v.sortedArray()
        return if (s.size % 2 == 1) s[s.size / 2] else 0.5f * (s[s.size / 2 - 1] + s[s.size / 2])
    }

    /** 외곽선의 처짐 (직선에서 떨어진 최대 거리). 외곽이 없으면 -1. */
    fun deviation(paper: ByteArray, sh: Int, sw: Int): Double {
        var worst = 0.0
        for (which in 0..1) {
            val c = columns(paper, null, sh, sw, which) ?: return -1.0
            val (xs, ys, l) = robustLine(xs0(c), ys0(c)) ?: return -1.0
            var m = 0f
            for (i in xs.indices) m = max(m, abs(ys[i] - (l[0].toFloat() * xs[i] + l[1].toFloat())))
            worst = max(worst, m.toDouble())
        }
        return worst
    }

    private fun xs0(c: Pair<FloatArray, FloatArray>) = c.first
    private fun ys0(c: Pair<FloatArray, FloatArray>) = c.second

    /**
     * 외곽 곡률로 만든 펴기 맵. 출력 (u, v) → 입력 (x, y). 외곽이 부족하면 null.
     * paper/inphoto: 결과 좌표(여백 포함)의 0/1 마스크, sh×sw.
     */
    fun maps(paper: ByteArray, inphoto: ByteArray?, sh: Int, sw: Int): Maps? {
        val top = columns(paper, inphoto, sh, sw, 0) ?: return null
        val bot = columns(paper, inphoto, sh, sw, 1) ?: return null
        val (tx, ty) = top; val (bx, by) = bot
        if ((tx.max() - tx.min()) < MIN_SPAN * sw || (bx.max() - bx.min()) < MIN_SPAN * sw) return null
        val lt = robustLine(tx, ty) ?: return null
        val lb = robustLine(bx, by) ?: return null
        // 균일한 x 격자 위의 처짐 d(x)
        val grid = IntArray(sw / 4) { it * 4 }
        val dTop = FloatArray(grid.size); val dBot = FloatArray(grid.size)
        for (i in grid.indices) {
            dTop[i] = devAt(lt, grid[i]); dBot[i] = devAt(lb, grid[i])
        }
        if (max(dTop.max(), dBot.max()) > DEV_MAX * sh || max(-dTop.min(), -dBot.min()) > DEV_MAX * sh) return null
        val sig = max(1.0, SMOOTH * max(sh, sw) / 4.0)
        val dTopS = smooth(dTop, sig); val dBotS = smooth(dBot, sig)
        // 열마다 위·아래 외곽 위치 (직선 + 처짐)
        val yTop = FloatArray(grid.size) { i -> (lt.third[0].toFloat() * grid[i] + lt.third[1].toFloat()) + dTopS[i] }
        val yBot = FloatArray(grid.size) { i -> (lb.third[0].toFloat() * grid[i] + lb.third[1].toFloat()) + dBotS[i] }
        val span = FloatArray(grid.size) { max(yBot[it] - yTop[it], 1f) }
        val A = FloatArray(grid.size) { dTopS[it] - (dBotS[it] - dTopS[it]) * yTop[it] / span[it] }
        val B = FloatArray(grid.size) { (dBotS[it] - dTopS[it]) / span[it] }
        // 가로 호 길이 보정: X(x) = ∫ sqrt(1 + d'^2)
        val arc = FloatArray(grid.size)
        var acc = 0f
        arc[0] = 0f
        for (i in 1 until grid.size) {
            val d = 0.5f * (slope(dTopS, dBotS, i) + slope(dTopS, dBotS, i - 1))
            acc += sqrt(1.0 + d.toDouble() * d).toFloat() * (grid[i] - grid[i - 1])
            arc[i] = acc
        }
        val total = arc[arc.size - 1]
        if (total <= 0f) return null
        val scale = (grid[grid.size - 1] - grid[0]) / total
        for (i in arc.indices) arc[i] = (arc[i] - arc[0]) * scale + grid[0]
        val mx = FloatArray(sh * sw); val my = FloatArray(sh * sw)
        val u = FloatArray(sw) { it.toFloat() }
        val xOfU = FloatArray(sw) { interp(it.toFloat(), arc, grid.map { v -> v.toFloat() }.toFloatArray()) }
        for (j in 0 until sh) for (i in 0 until sw) {
            val k = j * sw + i
            val x = xOfU[i]
            mx[k] = x
            val a = interp(x, grid.map { v -> v.toFloat() }.toFloatArray(), A)
            val b = interp(x, grid.map { v -> v.toFloat() }.toFloatArray(), B)
            my[k] = ((j + a) / max(1f - b, 1e-3f))
        }
        val info = mapOf("d_top" to dTopS.max(), "d_bot" to dBotS.max(), "arc" to (total * scale))
        return Maps(mx, my, sh, sw, info)
    }

    private fun slope(dTop: FloatArray, dBot: FloatArray, i: Int): Float {
        val j0 = max(0, i - 1); val j1 = minOf(dTop.size - 1, i + 1)
        val dx = (j1 - j0) * 4f
        return if (dx <= 0f) 0f else ((dTop[j1] + dBot[j1]) - (dTop[j0] + dBot[j0])) * 0.5f / dx
    }

    private fun devAt(l: Triple<FloatArray, FloatArray, DoubleArray>, x: Int): Float {
        val xs = l.first; val ys = l.second
        if (xs.isEmpty()) return 0f
        val line = (l.third[0] * x + l.third[1]).toFloat()
        return interp(x.toFloat(), xs, ys) - line
    }

    private fun interp(x: Float, xs: FloatArray, ys: FloatArray): Float {
        if (xs.isEmpty()) return 0f
        if (x <= xs[0]) return ys[0]
        if (x >= xs[xs.size - 1]) return ys[ys.size - 1]
        var lo = 0; var hi = xs.size - 1
        while (hi - lo > 1) { val m = (lo + hi) / 2; if (xs[m] <= x) lo = m else hi = m }
        val t = if (xs[hi] - xs[lo] < 1e-6f) 0f else (x - xs[lo]) / (xs[hi] - xs[lo])
        return ys[lo] + t * (ys[hi] - ys[lo])
    }

    private fun smooth(v: FloatArray, sig: Double): FloatArray {
        val m = Mat(); Imgproc.GaussianBlur(MatIO.f32(v, 1, v.size, 1), m, Size(0.0, 0.0), sig)
        return MatIO.floats(m)
    }

    /**
     * 외곽 곡률로 편다. img: 여백을 둔 영상, paper/inphoto: 같은 좌표의 0/1 마스크.
     * 돌려주는 것: 편 영상과 그 위의 종이·사진 내부 마스크 (모두 종이 영역으로 자른다), 정보.
     */
    fun dewarp(img: Mat, paper: ByteArray, inphoto: ByteArray?): Result {
        val sh = img.rows(); val sw = img.cols()
        val m = maps(paper, inphoto, sh, sw)
            ?: return Result(null, null, null, mapOf("applied" to false, "reason" to "no outlines"))
        val mxM = MatIO.f32(m.mx, sh, sw, 1); val myM = MatIO.f32(m.my, sh, sw, 1)
        val out = Mat()
        Imgproc.remap(img, out, mxM, myM, Imgproc.INTER_LINEAR, org.opencv.core.Core.BORDER_REPLICATE)
        val pm = Mat(); Imgproc.remap(MatIO.u8(paper, sh, sw, 1), pm, mxM, myM, Imgproc.INTER_NEAREST,
            org.opencv.core.Core.BORDER_CONSTANT, Scalar0)
        val p2 = MatIO.bytes(pm)
        val i2 = if (inphoto == null) null else {
            val im = Mat(); Imgproc.remap(MatIO.u8(inphoto, sh, sw, 1), im, mxM, myM, Imgproc.INTER_NEAREST,
                org.opencv.core.Core.BORDER_CONSTANT, Scalar0)
            MatIO.bytes(im)
        }
        // 종이 영역으로 자른다
        var y0 = sh; var y1 = 0; var x0 = sw; var x1 = 0
        for (y in 0 until sh) for (x in 0 until sw) if (p2[y * sw + x].toInt() != 0) {
            if (y < y0) y0 = y; if (y > y1) y1 = y; if (x < x0) x0 = x; if (x > x1) x1 = x
        }
        if (y1 <= y0 || x1 <= x0 || (y1 - y0) * (x1 - x0) < 100)
            return Result(null, null, null, mapOf("applied" to false, "reason" to "no paper after dewarp"))
        y0 = max(0, y0 - 2); x0 = max(0, x0 - 2); y1 = minOf(sh - 1, y1 + 2); x1 = minOf(sw - 1, x1 + 2)
        val cropped = Mat(out, org.opencv.core.Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1)).clone()
        val ch = cropped.rows(); val cw = cropped.cols()
        val pc = ByteArray(ch * cw) { i -> p2[(y0 + i / cw) * sw + (x0 + i % cw)] }
        val ic = if (i2 == null) null else ByteArray(ch * cw) { i -> i2[(y0 + i / cw) * sw + (x0 + i % cw)] }
        val info = HashMap<String, Any>(m.info)
        info["applied"] = true
        return Result(cropped, pc, ic, info)
    }

    private val Scalar0 = org.opencv.core.Scalar(0.0, 0.0, 0.0, 0.0)

    class Result(val out: Mat?, val paper: ByteArray?, val inphoto: ByteArray?, val info: Map<String, Any>)
}
