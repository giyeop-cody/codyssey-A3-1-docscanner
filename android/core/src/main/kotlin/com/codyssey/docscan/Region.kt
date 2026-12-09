package com.codyssey.docscan

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round
import kotlin.math.sqrt

/** Level 1 영역 증거 (docscan/region.py + detect.region_stage). */
object Region {
    const val ROUNDS = 3

    /** GrabCut 입력: [배경 나누기한 L, a, b]. */
    fun shadowInvariant(img: Mat): Mat {
        val b = Mat(); Imgproc.GaussianBlur(img, b, Size(5.0, 5.0), 0.0)
        val lab = Mat(); Imgproc.cvtColor(b, lab, Imgproc.COLOR_BGR2Lab)
        val ch = ArrayList<Mat>(); Core.split(lab, ch)
        ch[0] = Pre.flattenDivide(ch[0], 0.05)
        return Mat().also { Core.merge(ch, it) }
    }

    fun quadMask(q: Quad, h: Int, w: Int): Mat {
        val m = Mat.zeros(h, w, CvType.CV_8U)
        val pts = MatOfPoint(*q.map { Point(round(it.x), round(it.y)) }.toTypedArray())
        Imgproc.fillPoly(m, listOf(pts), Scalar(1.0))
        return m
    }

    fun iou(a: Mat, b: Mat): Double {
        val i = Mat(); Core.bitwise_and(a, b, i)
        val u = Mat(); Core.bitwise_or(a, b, u)
        return Core.countNonZero(i) / (Core.countNonZero(u) + 1e-9)
    }

    fun clippedIou(q: Quad, mask: Mat) = iou(quadMask(q, mask.rows(), mask.cols()), mask)

    /** 가장 큰 덩어리만 남기고 구멍을 메운다 (0/1). */
    private fun largestFilled(m: Mat): Mat? {
        val lab = Mat(); val st = Mat(); val cen = Mat()
        val n = Imgproc.connectedComponentsWithStats(m, lab, st, cen, 8, CvType.CV_32S)
        if (n <= 1) return null
        var big = 1; var ba = -1
        for (i in 1 until n) { val a = st.get(i, Imgproc.CC_STAT_AREA)[0].toInt(); if (a > ba) { ba = a; big = i } }
        val one = Mat(); Core.compare(lab, Scalar(big.toDouble()), one, Core.CMP_EQ)
        val cs = ArrayList<MatOfPoint>()
        Imgproc.findContours(one, cs, Mat(), Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_NONE)
        val filled = Mat.zeros(m.size(), CvType.CV_8U)
        Imgproc.drawContours(filled, cs, -1, Scalar(1.0), -1)
        return filled
    }

    /** init 사각형 안쪽(침식)을 '아마 전경', 나머지를 '아마 배경'으로 두고 GrabCut (절반 해상도). */
    fun grabcutPaperMask(img: Mat, init: Quad, feat0: Mat? = null, erodeRatio: Double = 0.025,
                         iters: Int = 5, scale: Double = 0.5): Mat? {
        val H = img.rows(); val W = img.cols()
        var feat = feat0 ?: shadowInvariant(img)
        var q = init
        if (scale != 1.0) {
            val f = Mat(); Imgproc.resize(feat, f, Size((W * scale).toInt().toDouble(), (H * scale).toInt().toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            feat = f; q = init.scaled(scale)
        }
        val h = feat.rows(); val w = feat.cols()
        val qm = quadMask(q, h, w)
        val k = max(3, (erodeRatio * max(h, w)).toInt() or 1)
        val inner = Mat(); Imgproc.erode(qm, inner, Mat.ones(k, k, CvType.CV_8U))
        val s = Core.countNonZero(inner)
        if (s < 0.02 * h * w || s > 0.97 * h * w) return null
        val mask = Mat(h, w, CvType.CV_8U, Scalar(Imgproc.GC_PR_BGD.toDouble()))
        mask.setTo(Scalar(Imgproc.GC_PR_FGD.toDouble()), inner)
        val bgm = Mat(); val fgm = Mat()
        try {
            Core.setRNGSeed(0)
            Imgproc.grabCut(feat, mask, Rect(), bgm, fgm, iters, Imgproc.GC_INIT_WITH_MASK)
        } catch (e: Exception) { return null }
        val fg = Mat(); Core.bitwise_and(mask, Mat(mask.size(), CvType.CV_8U, Scalar(1.0)), fg)   // GC_FGD=1, GC_PR_FGD=3
        var filled = largestFilled(fg) ?: return null
        if (scale != 1.0) {
            val up = Mat(); Imgproc.resize(filled, up, Size(W.toDouble(), H.toDouble()), 0.0, 0.0, Imgproc.INTER_NEAREST)
            filled = up
        }
        return filled
    }

    /** 총최소제곱 직선 (가중치 선택). 동차 직선 (a, b, c). */
    fun lineThrough(xs: DoubleArray, ys: DoubleArray, n: Int, wts: DoubleArray? = null): DoubleArray {
        var sw = 0.0; var mx = 0.0; var my = 0.0
        for (i in 0 until n) { val w = wts?.get(i) ?: 1.0; sw += w; mx += w * xs[i]; my += w * ys[i] }
        mx /= sw; my /= sw
        var sxx = 0.0; var sxy = 0.0; var syy = 0.0
        for (i in 0 until n) {
            val w = wts?.get(i) ?: 1.0
            val dx = xs[i] - mx; val dy = ys[i] - my
            sxx += w * dx * dx; sxy += w * dx * dy; syy += w * dy * dy
        }
        // 2x2 대칭 행렬의 큰 고윳값 방향
        val tr = sxx + syy; val det = sxx * syy - sxy * sxy
        val l1 = tr / 2 + sqrt(max(tr * tr / 4 - det, 0.0))
        var dx: Double; var dy: Double
        if (abs(sxy) > 1e-12) { dx = l1 - syy; dy = sxy } else if (sxx >= syy) { dx = 1.0; dy = 0.0 } else { dx = 0.0; dy = 1.0 }
        val nn = hypot(dx, dy); dx /= nn; dy /= nn
        val a = -dy; val b = dx
        return doubleArrayOf(a, b, -(a * mx + b * my))
    }

    fun cornersFromLines(lines: List<DoubleArray>): List<P>? {
        val out = ArrayList<P>()
        for (i in 0 until 4) {
            val p = Detect.cross(lines[(i + 3) % 4], lines[i])
            if (abs(p[2]) < 1e-9) return null
            out.add(P(p[0] / p[2], p[1] / p[2]))
        }
        if (out.any { !it.x.isFinite() || !it.y.isFinite() }) return null
        return out
    }

    /** 점 집합 (xs, ys). */
    class Pts(val xs: DoubleArray, val ys: DoubleArray) { val size get() = xs.size }

    /** 각 변 주변 밴드 안의 점들로 직선을 다시 맞추고 이웃 교점을 꼭짓점으로. */
    fun refitSides(pts: Pts, quad: Quad, bands: DoubleArray = doubleArrayOf(8.0, 4.0, 2.5), minPts: Int = 30,
                   t0: Double = 0.06, t1: Double = 0.94): Quad? {
        val q = Geo.orderPoints(quad)
        val lines = ArrayList<DoubleArray>()
        val bx = DoubleArray(pts.size); val by = DoubleArray(pts.size)
        for (i in 0 until 4) {
            val a = q[i]; val b = q[(i + 1) % 4]
            val L = (b - a).norm()
            if (L < 1) return null
            val d = (b - a) / L
            var line = doubleArrayOf(-d.y, d.x, -(-d.y * a.x + d.x * a.y))
            for (band in bands) {
                val nn = hypot(line[0], line[1])
                val nx = line[0] / nn; val ny = line[1] / nn; val c = line[2] / nn
                var cnt = 0
                for (j in 0 until pts.size) {
                    val x = pts.xs[j]; val y = pts.ys[j]
                    if (abs(x * nx + y * ny + c) > band) continue
                    val t = ((x - a.x) * d.x + (y - a.y) * d.y) / L
                    if (t > t0 && t < t1) { bx[cnt] = x; by[cnt] = y; cnt++ }
                }
                if (cnt < minPts) break
                line = lineThrough(bx, by, cnt)
            }
            lines.add(line)
        }
        val c = cornersFromLines(lines) ?: return null
        return Geo.orderPoints(c)
    }

    /** 마스크 외곽선 중 화면 테두리에 붙은 점을 뺀 것. */
    fun maskBoundaryPoints(mask: Mat, margin: Int = 3): Pts {
        val h = mask.rows(); val w = mask.cols()
        val cs = ArrayList<MatOfPoint>()
        Imgproc.findContours(mask.clone(), cs, Mat(), Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_NONE)
        if (cs.isEmpty()) return Pts(DoubleArray(0), DoubleArray(0))
        val c = cs.maxBy { Cv.contourArea(it) }.toArray()
            .filter { it.x > margin && it.x < w - 1 - margin && it.y > margin && it.y < h - 1 - margin }
        return Pts(DoubleArray(c.size) { c[it].x }, DoubleArray(c.size) { c[it].y })
    }

    /** 마스크 외곽선에 직선 4개를 맞춘 사각형들 (IoU 순). */
    fun quadsFromMask(mask: Mat, maxQuads: Int = 6): List<Quad> {
        val h = mask.rows(); val w = mask.cols()
        val pts = maskBoundaryPoints(mask)
        if (pts.size < 40) return emptyList()
        val canvas = ByteArray(h * w)
        for (i in 0 until pts.size) canvas[pts.ys[i].toInt() * w + pts.xs[i].toInt()] = 255.toByte()
        val lm = Mat()
        Imgproc.HoughLines(MatIO.u8(canvas, h, w), lm, 1.0, Math.PI / 180, max(20, (0.05 * min(h, w)).toInt()))
        if (lm.empty() || lm.rows() < 4) return emptyList()
        val f = FloatArray(lm.rows() * 2); lm.get(0, 0, f)
        val raw = (0 until min(lm.rows(), 300)).map { Detect.normalizeLine(f[2 * it].toDouble(), f[2 * it + 1].toDouble()) }
        val kept = Detect.dedupeLines(raw, h, w, angTol = 5.0, rhoTol = 0.02).first
        val cands = Detect.linesToQuads(kept.take(12), h, w, 6, "grabcut")
        val scored = ArrayList<Pair<Double, Quad>>()
        for (c in cands) {
            if (Geo.polygonArea(c.quad) < 0.05 * h * w) continue
            scored.add(clippedIou(c.quad, mask) to c.quad)
        }
        return scored.sortedByDescending { it.first }.take(maxQuads).map { (_, q) ->
            refitSides(pts, q, doubleArrayOf(10.0, 5.0, 3.0), 25) ?: q
        }
    }

    /** combined = (품질 + IoU)/2 로 줄 세운다 (상한으로 IoU 계산을 건너뜀). */
    fun rankWithMask(cands: List<Candidate>, mask: Mat): List<Candidate> {
        val valid = cands.filter { it.valid }.sortedByDescending { it.quality }
        var best = -1.0
        for (c in valid) {
            if ((c.quality + 1.0) / 2 < best) { c.region = null; c.score = c.quality / 2; continue }
            c.region = clippedIou(c.quad, mask)
            c.score = c.combined
            best = max(best, c.score)
        }
        for (c in cands) if (!c.valid) c.score = -1.0
        return cands.sortedByDescending { it.score }
    }

    /** GrabCut 종이 마스크 + 마스크 사각형 + 변 재적합 + 영역 IoU 로 후보 재선택. */
    fun regionStage(img: Mat, cands: List<Candidate>, scorer: QuadScorer, topK: Int = 8): Pair<List<Candidate>, Mat?> {
        val good = cands.filter { it.valid }
        if (good.isEmpty()) return cands to null
        val rb = MatIO.bytes(scorer.ref)
        var n = 0
        for (b in rb) if (b.toInt() != 0) n++
        val xs = DoubleArray(n); val ys = DoubleArray(n)
        var k = 0
        for (i in rb.indices) if (rb[i].toInt() != 0) { xs[k] = (i % scorer.w).toDouble(); ys[k] = (i / scorer.w).toDouble(); k++ }
        val pts = Pts(xs, ys)
        val feat = shadowInvariant(img)
        var allc: List<Candidate> = cands
        var init = good[0].quad
        var bestMask: Mat? = null
        for (round in 0 until ROUNDS) {
            val m = grabcutPaperMask(img, init, feat) ?: break
            val new = ArrayList<Candidate>(quadsFromMask(m).map { Candidate(it, "grabcut") })
            val seen = allc.filter { it.valid }.take(topK) + new.toList()
            for (c in seen) refitSides(pts, c.quad)?.let { new.add(Candidate(it, c.method + "+refit")) }
            for (c in new) scorer.evaluate(c)
            allc = allc + new
            bestMask = m
            val ranked = rankWithMask(allc, m)
            if (clippedIou(init, quadMask(ranked[0].quad, m.rows(), m.cols())) > 0.95) break
            init = ranked[0].quad
        }
        val bm = bestMask ?: return cands to null
        return rankWithMask(allc, bm) to bm
    }
}
