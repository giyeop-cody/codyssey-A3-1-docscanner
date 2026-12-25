package com.codyssey.docscan

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Level 2: 글자 줄 2D 곡면 펴기 (docscan/dewarp.py 의 text_lines, fit_surface_cv, surface_dewarp_maps,
 * reject_flow_outliers 를 옮김). 경계 곡선 보정, 외곽선 줄, 3차 곡면은 아직 옮기지 않았다.
 *
 * 펴진 문서에서 글자 줄은 곧아야 한다: 모든 줄을 한 번에 y = t_j + g(u, v) 로 맞추고
 * (g 는 u^p v^q 다항식, 차수는 줄 단위 교차검증으로 고름), 출력 (x, y) 가 읽을 원본 Y 를 Y = y + g(x, Y) 로 푼다.
 * 휴대폰에서 빠르도록 줄 찾기와 맞춤은 긴 변 WORK 픽셀로 줄인 영상에서 하고, 변위만 원래 크기로 키운다.
 */
object Dewarp {
    const val WORK = 1200
    const val MAX_P = 6
    const val MAX_Q = 3
    const val EXTRAP_CAP = 1.0
    const val FLOW_OUTLIER = 3.0
    const val FLOW_MIN_PX = 0.004
    const val FLOW_MIN_LINES = 10
    const val GAIN = 1.6          // pipeline.DEWARP_GAIN
    const val MIN_GAIN = 0.4      // pipeline.DEWARP_MIN_GAIN (높이 1000 기준 px)
    const val MIN_FLAT_ERR = 0.0  // pipeline.DEWARP_MIN_FLAT_ERR (29차: 시험했으나 끔)
    const val USE_BOW = true      // pipeline.DEWARP_USE_BOW
    const val STRAIGHT_THR = 2.0
    // (35차) 평평한 종이: 기울기·사다리꼴만 고치는 단순 모델(P≤1, Q≤1)이 곡면만큼 맞으면 단순 모델로 편다.
    // 높은 차수 곡면은 글줄 없는 가장자리에서 외삽하며 인쇄 테두리·표 선을 꺾었다 (dewarp.py FLAT_LINEAR).
    @JvmField var FLAT_LINEAR = true
    const val FLAT_LIN_RATIO = 1.25   // 단순 모델 교차검증 오차 <= 이 배 × 곡면 오차 + FLAT_LIN_PX (높이 1000 기준 px)
    const val FLAT_LIN_PX = 0.15
    const val FLAT_LIN_MAX = 1.0      // 단순 모델 오차가 이보다 크면(구겨짐) 쓰지 않는다
    // (35차, 앱만) 오차 차이가 이 이하여도 단순 모델. 앱은 줄인 해상도의 글자 줄만으로 곡면을 맞춰 곡면 오차가
    // Python 보다 작게 나와(cv19_01: 0.50 대 0.77) 비율 기준에서 떨어졌다. 0.45 px(높이 1000) 차이는 눈에 띄지 않는다.
    const val FLAT_LIN_GAP = 0.45

    class Line(val xs: DoubleArray, val ys: DoubleArray)

    class Info(val nLines: Int, val model: IntArray?, val cvErr: Double, val flatErr: Double, val applied: Boolean,
               val accepted: Boolean, val bowBefore: Double?, val bowAfter: Double?, val dropped: Int, val reason: String,
               val method: String = "surface", val linErr: Double? = null, val surfErr: Double? = null)

    /** 글자(검정) 이진 영상에서 줄 중심선 표본. */
    fun textLines(binary: Mat, minWidthRatio: Double = 0.2, step: Int = 6): List<Line> {
        val h = binary.rows(); val w = binary.cols()
        val ink = Mat(); Imgproc.threshold(binary, ink, 127.0, 255.0, Imgproc.THRESH_BINARY_INV)
        val kx = max(9, w / 35)
        val merged = Mat()
        Imgproc.morphologyEx(ink, merged, Imgproc.MORPH_CLOSE, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(kx.toDouble(), 1.0)))
        Imgproc.morphologyEx(merged, merged, Imgproc.MORPH_OPEN, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size((kx / 2).toDouble(), 1.0)))
        val lab = Mat(); val stats = Mat(); val cent = Mat()
        val n = Imgproc.connectedComponentsWithStats(merged, lab, stats, cent, 8, CvType.CV_32S)
        val L = IntArray(h * w); lab.get(0, 0, L)
        val st = IntArray(n * 5); stats.get(0, 0, st)
        val out = ArrayList<Line>()
        for (i in 1 until n) {
            val x = st[i * 5]; val y = st[i * 5 + 1]; val bw = st[i * 5 + 2]; val bh = st[i * 5 + 3]
            if (bw < minWidthRatio * w || bh > 0.06 * h || bh < 2) continue
            val xs = ArrayList<Double>(); val ys = ArrayList<Double>()
            var cx = 0
            while (cx < bw) {
                var s = 0.0; var c = 0
                for (yy in y until y + bh) if (L[yy * w + x + cx] == i) { s += yy - y; c++ }
                if (c > 0) { xs.add((x + cx).toDouble()); ys.add(y + s / c) }
                cx += step
            }
            if (xs.size >= 8) out.add(Line(xs.toDoubleArray(), ys.toDoubleArray()))
        }
        return out
    }

    /** y(x) 다항식, 큰 잔차를 버리고 다시 맞춘다. 반환 (계수, 남긴 표본). */
    fun fitLinePoly(xs: DoubleArray, ys: DoubleArray, deg: Int = 2, iters: Int = 2): Pair<DoubleArray, BooleanArray> {
        var keep = BooleanArray(xs.size) { true }
        var coef = Lin.polyfit(xs, ys, deg)
        repeat(iters) {
            val r = DoubleArray(xs.size) { ys[it] - Lin.polyval(coef, xs[it]) }
            val med = Lin.median(r)
            val s = 1.4826 * Lin.median(DoubleArray(r.size) { abs(r[it] - med) }) + 1e-6
            val k = BooleanArray(r.size) { abs(r[it]) < 2.5 * s + 1.0 }
            if (k.count { it } < deg + 3) return Pair(coef, keep)
            keep = k
            coef = Lin.polyfit(xs, ys, deg, keep)
        }
        return Pair(coef, keep)
    }

    /** 줄 곧기: 줄마다 2차 곡선과 직선의 최대 차이의 중앙값 (높이 1000 기준). 줄이 3개 미만이면 null. */
    fun bow(binary: Mat): Double? {
        val h = binary.rows()
        val lines = textLines(binary)
        if (lines.size < 3) return null
        val bows = DoubleArray(lines.size) { j ->
            val l = lines[j]
            val (c1, _) = fitLinePoly(l.xs, l.ys, 1)
            val (c2, _) = fitLinePoly(l.xs, l.ys, 2)
            val lo = l.xs.min(); val hi = l.xs.max()
            var m = 0.0
            for (k in 0 until 20) { val x = lo + (hi - lo) * k / 19; m = max(m, abs(Lin.polyval(c2, x) - Lin.polyval(c1, x))) }
            m
        }
        return Lin.median(bows) * 1000.0 / h
    }

    // ------------------------------------------------------------------ 2D 곡면

    private fun basis(u: Double, v: Double, P: Int, Q: Int, out: DoubleArray) {
        var k = 0
        var up = u
        for (p in 1..P) {
            var vq = 1.0
            for (q in 0..Q) { out[k++] = up * vq; vq *= v }
            up *= u
        }
    }

    private class Samples(val u: DoubleArray, val v: DoubleArray, val y: DoubleArray, val lid: IntArray)

    private fun samples(curves: List<Line>, L: Double, A: Double): Samples {
        val n = curves.sumOf { it.xs.size }
        val u = DoubleArray(n); val v = DoubleArray(n); val y = DoubleArray(n); val lid = IntArray(n)
        var k = 0
        curves.forEachIndexed { j, c ->
            for (i in c.xs.indices) { u[k] = 2 * c.xs[i] / L - 1; y[k] = c.ys[i]; v[k] = 2 * c.ys[i] / A - 1; lid[k] = j; k++ }
        }
        return Samples(u, v, y, lid)
    }

    /**
     * y_i = t_{lid_i} + f(u_i, v_i). 줄 절편 t_j 는 줄마다 평균으로 소거해 곡면 계수만 푼다 (최소제곱 해는 같다).
     * 큰 잔차는 MAD 로 버리고 다시 맞춘다 (iters 번). sel: 쓸 표본, lidMap: 표본의 줄 번호 -> 맞춤용 번호 (-1 은 제외).
     */
    private fun fitSurface(s: Samples, sel: BooleanArray, nLines: Int, P: Int, Q: Int, iters: Int = 3): DoubleArray {
        if (Native.use) return Native.surfaceFit(s.u, s.v, s.y, s.lid, ByteArray(sel.size) { if (sel[it]) 1 else 0 }, nLines, P, Q, iters)
        val k = P * (Q + 1)
        val B = DoubleArray(k)
        val n = s.y.size
        var keep = sel.copyOf()
        var c = DoubleArray(k)
        val tj = DoubleArray(nLines)
        repeat(iters) {
            val cnt = IntArray(nLines); val sy = DoubleArray(nLines); val sb = DoubleArray(nLines * k)
            for (i in 0 until n) if (keep[i]) {
                val j = s.lid[i]; basis(s.u[i], s.v[i], P, Q, B)
                cnt[j]++; sy[j] += s.y[i]; for (a in 0 until k) sb[j * k + a] += B[a]
            }
            val M = DoubleArray(k * k); val r = DoubleArray(k); val d = DoubleArray(k)
            for (i in 0 until n) if (keep[i]) {
                val j = s.lid[i]; basis(s.u[i], s.v[i], P, Q, B)
                val ny = s.y[i] - sy[j] / cnt[j]
                for (a in 0 until k) d[a] = B[a] - sb[j * k + a] / cnt[j]
                for (a in 0 until k) { r[a] += d[a] * ny; for (b in a until k) M[a * k + b] += d[a] * d[b] }
            }
            var tr = 0.0
            for (a in 0 until k) { for (b in 0 until a) M[a * k + b] = M[b * k + a]; tr += M[a * k + a] }
            for (a in 0 until k) M[a * k + a] += 1e-12 * tr + 1e-12
            c = Lin.solveSym(M, r, k) ?: DoubleArray(k)
            for (j in 0 until nLines) {
                if (cnt[j] == 0) { tj[j] = 0.0; continue }
                var bc = 0.0; for (a in 0 until k) bc += sb[j * k + a] / cnt[j] * c[a]
                tj[j] = sy[j] / cnt[j] - bc
            }
            val res = DoubleArray(n); val rk = ArrayList<Double>()
            for (i in 0 until n) if (sel[i]) {
                basis(s.u[i], s.v[i], P, Q, B)
                var f = 0.0; for (a in 0 until k) f += B[a] * c[a]
                res[i] = s.y[i] - tj[s.lid[i]] - f
                if (keep[i]) rk.add(abs(res[i]))
            }
            val sc = 1.4826 * Lin.median(rk.toDoubleArray()) + 1e-6
            keep = BooleanArray(n) { sel[it] && abs(res[it]) < 2.5 * sc + 1.0 }
        }
        return c
    }

    /** 줄마다, 그 줄이 빠진 학습으로 맞춘 곡면의 시험 오차 (중앙 |잔차 - 중앙값|). 순서 = 줄 번호, 없으면 NaN. */
    private fun cvLineErrs(s: Samples, n: Int, P: Int, Q: Int, folds: Int = 5): DoubleArray {
        val k = min(folds, n)
        // Python 과 같은 묶음: fold_of = default_rng(0).permutation(n) % k (표에 없으면 java Random)
        val perm = FoldPerm.perm(n) ?: (0 until n).toMutableList().also { it.shuffle(java.util.Random(0)) }.toIntArray()
        val foldOf = IntArray(n) { perm[it] % k }
        if (Native.use) return Native.surfaceCvErrs(s.u, s.v, s.y, s.lid, n, P, Q, foldOf, k)
        val err = DoubleArray(n) { Double.NaN }
        val B = DoubleArray(P * (Q + 1))
        for (f in 0 until k) {
            val remap = IntArray(n) { -1 }; var m = 0
            for (j in 0 until n) if (foldOf[j] != f) remap[j] = m++
            if (m < 3) continue
            val tr = Samples(s.u, s.v, s.y, IntArray(s.y.size) { max(remap[s.lid[it]], 0) })
            val sel = BooleanArray(s.y.size) { remap[s.lid[it]] >= 0 }
            val c = fitSurface(tr, sel, m, P, Q)
            for (j in 0 until n) {
                if (foldOf[j] != f) continue
                val res = ArrayList<Double>()
                for (i in s.y.indices) if (s.lid[i] == j) {
                    basis(s.u[i], s.v[i], P, Q, B)
                    var g = 0.0; for (a in B.indices) g += B[a] * c[a]
                    res.add(s.y[i] - g)
                }
                val ra = res.toDoubleArray(); val md = Lin.median(ra)
                err[j] = Lin.median(DoubleArray(ra.size) { abs(ra[it] - md) })
            }
        }
        return err
    }

    class Fit(val c: DoubleArray, val P: Int, val Q: Int, val cvErr: Double, val flatErr: Double)

    /** 곡면 차수 (P, Q) 를 줄 단위 교차검증으로 고르고 전체로 다시 맞춘다. */
    @JvmOverloads fun fitSurfaceCv(curves: List<Line>, L: Double, A: Double, maxP: Int = MAX_P, maxQ: Int = MAX_Q): Fit? {
        val n = curves.size
        if (n < 3) return null
        val s = samples(curves, L, A)
        val flat = curves.map { c -> val md = Lin.median(c.ys); Lin.median(DoubleArray(c.ys.size) { abs(c.ys[it] - md) }) }.average()
        var best: Triple<Double, Int, Int>? = null
        for (P in 1..maxP) for (Q in 0..maxQ) {
            if (P * (Q + 1) > 0.5 * n * 3) continue
            val e = cvLineErrs(s, n, P, Q).filter { !it.isNaN() }
            if (e.isEmpty()) continue
            val m = e.average()
            if (best == null || m < best.first - 1e-9) best = Triple(m, P, Q)
        }
        val b = best ?: return null
        val c = fitSurface(s, BooleanArray(s.y.size) { true }, n, b.second, b.third)
        return Fit(c, b.second, b.third, b.first, flat)
    }

    /** (11차) 다른 줄들의 흐름을 잇지 않는 줄(손 가장자리, 서명 등)을 버린다. 반환 (남긴 줄, 버린 수). */
    fun rejectFlowOutliers(lines: List<Line>, w: Int, h: Int, minKeep: Int = 4): Pair<List<Line>, Int> {
        if (lines.size < max(minKeep + 1, FLOW_MIN_LINES)) return Pair(lines, 0)
        val f = fitSurfaceCv(lines, w.toDouble(), h.toDouble()) ?: return Pair(lines, 0)
        val e = cvLineErrs(samples(lines, w.toDouble(), h.toDouble()), lines.size, f.P, f.Q)
        if (e.any { it.isNaN() }) return Pair(lines, 0)
        val lim = max(FLOW_OUTLIER * Lin.median(e), FLOW_MIN_PX * h)
        val keep = lines.filterIndexed { i, _ -> e[i] <= lim }
        if (keep.size < minKeep) return Pair(lines, 0)
        return Pair(keep, lines.size - keep.size)
    }

    /** (35차) 단순 모델의 변위: Y = y + g(x, Y) 를 그대로 푼다. 곧은 선이 곧게 남으므로 외삽을 막지 않는다. */
    fun displacementLinear(f: Fit, w: Int, h: Int): FloatArray {
        val B = DoubleArray(f.P * (f.Q + 1))
        val out = FloatArray(h * w)
        for (yy in 0 until h) for (xx in 0 until w) {
            val u = 2.0 * xx / w - 1
            var Y = yy.toDouble(); var gv = 0.0
            repeat(4) {
                basis(u, 2 * Y / h - 1, f.P, f.Q, B)
                gv = 0.0; for (a in B.indices) gv += B[a] * f.c[a]
                Y = yy + gv
            }
            out[yy * w + xx] = gv.toFloat()
        }
        return out
    }

    /** 원본 Y = y + g 의 변위 g (h×w, 작업 해상도). 라인이 덮지 않는 곳의 외삽은 줄 위 변화폭까지만. */
    fun displacement(f: Fit, lines: List<Line>, w: Int, h: Int): FloatArray {
        val P = f.P; val Q = f.Q; val B = DoubleArray(P * (Q + 1))
        fun g(x: Double, y: Double): Double {
            basis(2 * x / w - 1, 2 * y / h - 1, P, Q, B)
            var s = 0.0; for (a in B.indices) s += B[a] * f.c[a]; return s
        }
        // 지지 범위: 행 띠마다 x 의 [lo, hi], 전체 y 의 [y0, y1]
        val bins = 24
        val blo = DoubleArray(bins) { Double.POSITIVE_INFINITY }; val bhi = DoubleArray(bins) { Double.NEGATIVE_INFINITY }
        var y0 = Double.MAX_VALUE; var y1 = -Double.MAX_VALUE
        val gl = ArrayList<Double>()
        for (l in lines) {
            val ymin = l.ys.min(); val ymax = l.ys.max(); val xmin = l.xs.min(); val xmax = l.xs.max()
            y0 = min(y0, ymin); y1 = max(y1, ymax)
            val i0 = (ymin / h * bins).toInt().coerceIn(0, bins - 1); val i1 = (ymax / h * bins).toInt().coerceIn(0, bins - 1)
            for (i in i0..i1) { blo[i] = min(blo[i], xmin); bhi[i] = max(bhi[i], xmax) }
            for (i in l.xs.indices) gl.add(g(l.xs[i], l.ys[i]))
        }
        val ga = gl.toDoubleArray()
        val cap = EXTRAP_CAP * (Lin.percentile(ga, 99.0) - Lin.percentile(ga, 1.0))
        val cs = ArrayList<Double>(); val los = ArrayList<Double>(); val his = ArrayList<Double>()
        for (i in 0 until bins) if (blo[i].isFinite()) { cs.add((i + 0.5) * h / bins); los.add(blo[i]); his.add(bhi[i]) }
        fun interp(t: Double, xs: List<Double>, ys: List<Double>): Double {
            if (t <= xs[0]) return ys[0]
            if (t >= xs.last()) return ys.last()
            var j = 1; while (xs[j] < t) j++
            val a = (t - xs[j - 1]) / (xs[j] - xs[j - 1]); return ys[j - 1] + a * (ys[j] - ys[j - 1])
        }
        val lo = DoubleArray(h) { interp(it.toDouble(), cs, los) }; val hi = DoubleArray(h) { interp(it.toDouble(), cs, his) }
        val out = FloatArray(h * w)
        for (yy in 0 until h) for (xx in 0 until w) {
            val x = xx.toDouble(); val y = yy.toDouble()
            var Y = y; var gv = 0.0
            repeat(4) {
                val g0 = g(x, Y)
                val Yc = Y.coerceIn(y0, y1)
                val r = Yc.roundToInt().coerceIn(0, h - 1)
                val xc = x.coerceIn(lo[r], max(lo[r], hi[r]))
                val gc = g(xc, Yc)
                gv = gc + (g0 - gc).coerceIn(-cap, cap)
                Y = y + gv
            }
            out[yy * w + xx] = gv.toFloat()
        }
        return out
    }

    /**
     * 펴진 영상 하나에 Level 2 곡면 펴기를 시도한다. 채택되면 (펴진 영상, 지도) 를, 아니면 (null, null) 과 이유.
     * 채택: 보지 않은 줄의 곧기가 확실히 나아지거나 (교차검증), 처짐이 2.0 넘다가 줄어들 때 (pipeline.py 와 같음).
     */
    fun dewarp(warped: Mat, minLines: Int = 4): Triple<Mat?, Pair<Mat, Mat>?, Info> {
        val H = warped.rows(); val W = warped.cols()
        val (small, sc) = Pre.resizeMax(warped, WORK)
        val h = small.rows(); val w = small.cols()
        val bin = Pre.scanBinarize(small)
        val before = bow(bin)
        var lines = textLines(bin)
        val (kept, dropped) = rejectFlowOutliers(lines, w, h, minLines); lines = kept
        if (lines.size < minLines) return Triple(null, null, Info(lines.size, null, 0.0, 0.0, false, false, before, null, dropped, "text_lines_insufficient"))
        val full = fitSurfaceCv(lines, w.toDouble(), h.toDouble())
            ?: return Triple(null, null, Info(lines.size, null, 0.0, 0.0, false, false, before, null, dropped, "fit_failed"))
        var f = full; var method = "surface"; var eLin: Double? = null
        if (FLAT_LINEAR) {
            val lin = fitSurfaceCv(lines, w.toDouble(), h.toDouble(), 1, 1)
            if (lin != null) {
                val el = lin.cvErr * 1000.0 / h; val ef = full.cvErr * 1000.0 / h
                eLin = el
                if ((el <= FLAT_LIN_RATIO * ef + FLAT_LIN_PX || el - ef <= FLAT_LIN_GAP) && el <= FLAT_LIN_MAX) { f = lin; method = "linear" }
            }
        }
        val g = if (method == "linear") displacementLinear(f, w, h) else displacement(f, lines, w, h)
        // 변위를 원래 크기로 키우고 (값도 배율만큼), 원본 좌표 지도를 만든다
        val gm = MatIO.f32(g, h, w)
        val gup = Mat(); Imgproc.resize(gm, gup, Size(W.toDouble(), H.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
        val gf = MatIO.floats(gup)
        val k = (1.0 / sc).toFloat()
        val mxa = FloatArray(H * W); val mya = FloatArray(H * W)
        for (y in 0 until H) for (x in 0 until W) { val i = y * W + x; mxa[i] = x.toFloat(); mya[i] = y + gf[i] * k }
        val mx = MatIO.f32(mxa, H, W); val my = MatIO.f32(mya, H, W)
        val out = Mat(); Imgproc.remap(warped, out, mx, my, Geo.IMAGE_INTERP, org.opencv.core.Core.BORDER_REPLICATE)
        val e1 = f.cvErr * 1000.0 / h; val e0 = f.flatErr * 1000.0 / h
        val cvOk = e0 >= GAIN * e1 && e0 - e1 >= MIN_GAIN
        val (outSmall, _) = Pre.resizeMax(out, WORK)
        val after = bow(Pre.scanBinarize(outSmall))
        val bowOk = before != null && before > STRAIGHT_THR && after != null && after < before
        val acc = (cvOk && e0 >= MIN_FLAT_ERR) || (USE_BOW && bowOk)
        val info = Info(lines.size, intArrayOf(f.P, f.Q), e1, e0, true, acc, before, after, dropped, if (acc) "ok" else "no_gain",
                        method, eLin, full.cvErr * 1000.0 / h)
        return if (acc) Triple(out, Pair(mx, my), info) else Triple(null, null, info)
    }
}
