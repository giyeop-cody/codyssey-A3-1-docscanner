package com.codyssey.docscan

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.RotatedRect
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round
import kotlin.math.sin
import kotlin.math.sqrt

/** 사각형 후보 (docscan/detect.py Candidate). */
class Candidate(val quad: Quad, val method: String) {
    var valid = false
    var reason = ""
    var support = 0.0
    var contrast = 0.0
    var areaRatio = 0.0
    var region: Double? = null
    var score = 0.0
    val quality get() = 0.5 * (support + contrast)
    val combined get() = region?.let { 0.5 * quality + 0.5 * it } ?: quality
}

/** 한 장에 대해 사각형 후보를 평가한다: 외곽 직선 지지율 + 변 안팎 색 대비. */
class QuadScorer(img: Mat, refEdges: Mat? = null) {
    val h = img.rows()
    val w = img.cols()
    val ref: Mat = refEdges ?: Detect.referenceEdges(Pre.toGray(img))
    val dist: FloatArray
    val lab: FloatArray   // h*w*3

    init {
        val inv = Mat(); Core.bitwise_not(ref, inv)
        val d = Mat(); Imgproc.distanceTransform(inv, d, Cv.DIST_L2, 3)
        dist = MatIO.floats(d)
        val b = Mat(); Imgproc.GaussianBlur(img, b, Size(5.0, 5.0), 0.0)
        val l = Mat(); Imgproc.cvtColor(b, l, Imgproc.COLOR_BGR2Lab)
        val bytes = MatIO.bytes(l)
        lab = FloatArray(bytes.size) { bytes[it].u().toFloat() }
    }

    fun inside(x: Double, y: Double, m: Int = 2) = x >= m && x < w - m && y >= m && y < h - m

    fun distAt(x: Int, y: Int) = dist[y * w + x]

    /** 두 Lab 픽셀의 색 차 (L 가중 0.5). */
    fun labDiff(x1: Int, y1: Int, x2: Int, y2: Int): Double {
        val i = (y1 * w + x1) * 3; val j = (y2 * w + x2) * 3
        val dl = 0.5 * (lab[i] - lab[j]); val da = (lab[i + 1] - lab[j + 1]).toDouble(); val db = (lab[i + 2] - lab[j + 2]).toDouble()
        return sqrt(dl * dl + da * da + db * db)
    }

    fun support(q: Quad, tol: Double = 3.0, step: Double = 3.0): Double {
        val per = ArrayList<Double?>()
        for (i in 0 until 4) {
            val pts = Detect.sideSamples(q[i], q[(i + 1) % 4], step)
            val ok = pts.filter { inside(it.x, it.y) }
            if (ok.size < 0.3 * pts.size) { per.add(null); continue }
            per.add(ok.count { distAt(round(it.x).toInt(), round(it.y).toInt()) <= tol }.toDouble() / ok.size)
        }
        return combine(per)
    }

    fun contrast(q: Quad, off: Double = 6.0, step: Double = 4.0, thr: Double = 8.0): Double {
        val c = P(q.sumOf { it.x } / 4, q.sumOf { it.y } / 4)
        val per = ArrayList<Double?>()
        for (i in 0 until 4) {
            val a = q[i]; val b = q[(i + 1) % 4]
            val d = (b - a) / ((b - a).norm() + 1e-9)
            var n = P(-d.y, d.x)
            if (((c - a) dot n) < 0) n = n * -1.0
            val pts = Detect.sideSamples(a, b, step, 0.05, 0.95)
            var cnt = 0; var hit = 0
            for (p in pts) {
                val pi = p + n * off; val po = p - n * off
                if (!(inside(pi.x, pi.y, 0) && inside(po.x, po.y, 0))) continue
                cnt++
                if (labDiff(pi.x.toInt(), pi.y.toInt(), po.x.toInt(), po.y.toInt()) > thr) hit++
            }
            per.add(if (cnt < 0.3 * pts.size) null else hit.toDouble() / cnt)
        }
        return combine(per)
    }

    fun evaluate(c: Candidate): Candidate {
        val (ok, why) = Geo.validateQuad(c.quad, h, w)
        c.valid = ok; c.reason = why
        c.areaRatio = Geo.polygonArea(c.quad) / (h.toDouble() * w)
        if (ok) { c.support = support(c.quad); c.contrast = contrast(c.quad) }
        return c
    }

    companion object {
        /** (평균 + 최솟값)/2. 판정 불가(화면 밖) 변은 뺀다. 2개 미만이면 0. */
        fun combine(per: List<Double?>): Double {
            val v = per.filterNotNull()
            if (v.size < 2) return 0.0
            return 0.5 * v.average() + 0.5 * v.min()
        }
    }
}

/** 극좌표 직선 (rho = x cos + y sin). */
data class Line(val rho: Double, val theta: Double)

object Detect {
    const val GATE_QUALITY = 0.75

    fun cannyEdges(gray: Mat, blurK: Int = 5, low: Int = 50, high: Int = 150, dilateIter: Int = 1): Mat {
        val blurred = Pre.gaussianBlur(gray, blurK)
        val e = Mat(); Imgproc.Canny(blurred, e, low.toDouble(), max(high, low + 1).toDouble())
        if (dilateIter > 0) Imgproc.dilate(e, e, Mat.ones(3, 3, CvType.CV_8U), Point(-1.0, -1.0), dilateIter)
        return e
    }

    private fun findContours(bin: Mat, mode: Int, method: Int = Imgproc.CHAIN_APPROX_SIMPLE): List<MatOfPoint> {
        val cs = ArrayList<MatOfPoint>()
        Imgproc.findContours(bin.clone(), cs, Mat(), mode, method)
        return cs
    }

    fun toQuad(m: MatOfPoint2f): List<P> = m.toArray().map { P(it.x, it.y) }

    /** 면적 상위 윤곽선의 4점 근사 (Level 0). */
    fun contourQuads(edges: Mat, minAreaRatio: Double = 0.10, epsRatio: Double = 0.02, topN: Int = 10): List<Quad> {
        val h = edges.rows(); val w = edges.cols()
        val cs = findContours(edges, Imgproc.RETR_LIST).map { it to Cv.contourArea(it) }
            .sortedByDescending { it.second }.take(topN)
        val out = ArrayList<Quad>()
        for ((c, area) in cs) {
            if (area < minAreaRatio * h * w) break
            val c2 = MatOfPoint2f(*c.toArray())
            val peri = Cv.arcLength(c2, true)
            val ap = MatOfPoint2f(); Cv.approxPolyDP(c2, ap, epsRatio * peri, true)
            if (ap.rows() == 4) out.add(Geo.orderPoints(toQuad(ap)))
        }
        return out
    }

    fun detectLevel0(img: Mat, blurK: Int = 5, low: Int = 50, high: Int = 150): Quad? {
        val e = cannyEdges(Pre.toGray(img), blurK, low, high)
        return contourQuads(e).firstOrNull()
    }

    fun referenceEdges(gray: Mat): Mat {
        val flat = Pre.flattenDivide(gray)
        fun ce(src: Mat): Mat {
            val b = Mat(); Imgproc.GaussianBlur(src, b, Size(5.0, 5.0), 0.0)
            return Mat().also { Imgproc.Canny(b, it, 20.0, 60.0) }
        }
        return Mat().also { Core.bitwise_or(ce(flat), ce(gray), it) }
    }

    fun sideSamples(a: P, b: P, step: Double, t0: Double = 0.04, t1: Double = 0.96): List<P> {
        val n = max(((b - a).norm() / step).toInt(), 2)
        return List(n) { i -> val t = t0 + (t1 - t0) * i / (n - 1); a + (b - a) * t }
    }

    // ------------------------------------------------------------------ 마스크 후보
    fun quadFromContour(c: MatOfPoint): Pair<Quad, String> {
        val idx = MatOfInt(); Cv.convexHull(c, idx)
        val pts = c.toArray()
        val hull = MatOfPoint2f(*idx.toArray().map { pts[it] }.toTypedArray())
        val peri = Cv.arcLength(hull, true)
        for (eps in doubleArrayOf(0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1)) {
            val ap = MatOfPoint2f(); Cv.approxPolyDP(hull, ap, eps * peri, true)
            if (ap.rows() == 4) return Geo.orderPoints(toQuad(ap)) to "approx(eps=$eps)"
            if (ap.rows() < 4) break
        }
        val box: RotatedRect = Cv.minAreaRect(hull)
        val bp = Mat(); Cv.boxPoints(box, bp)
        val f = FloatArray(8); bp.get(0, 0, f)
        return Geo.orderPoints(List(4) { P(f[2 * it].toDouble(), f[2 * it + 1].toDouble()) }) to "minAreaRect"
    }

    fun maskCandidates(gray: Mat, img: Mat?, minAreaRatio: Double = 0.08): List<Candidate> {
        val h = gray.rows(); val w = gray.cols()
        val out = ArrayList<Candidate>()
        val masks = LinkedHashMap<String, Mat>()
        val b = Mat(); Imgproc.GaussianBlur(gray, b, Size(7.0, 7.0), 0.0)
        val otsu = Mat(); Imgproc.threshold(b, otsu, 0.0, 255.0, Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU)
        masks["mask_otsu"] = otsu
        if (img != null && img.channels() == 3) {
            val bb = Mat(); Imgproc.GaussianBlur(img, bb, Size(7.0, 7.0), 0.0)
            val hsv = Mat(); Imgproc.cvtColor(bb, hsv, Imgproc.COLOR_BGR2HSV)
            val px = MatIO.bytes(hsv)
            val n = h * w
            val v = ByteArray(n) { px[3 * it + 2] }
            val vt = max(90, Stats.percentileU8(v, 40.0).toInt())
            val m = ByteArray(n) { if (px[3 * it + 1].u() < 60 && px[3 * it + 2].u() > vt) 255.toByte() else 0 }
            masks["mask_whiteness"] = MatIO.u8(m, h, w)
        }
        val k = Pre.odd(max(5, (0.01 * max(h, w)).toInt())).toDouble()
        val ker = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(k, k))
        for ((name, m0) in masks) {
            val m = Mat()
            Imgproc.morphologyEx(m0, m, Imgproc.MORPH_OPEN, ker)
            Imgproc.morphologyEx(m, m, Imgproc.MORPH_CLOSE, ker, Point(-1.0, -1.0), 2)
            val cs = findContours(m, Imgproc.RETR_EXTERNAL).map { it to Cv.contourArea(it) }
                .sortedByDescending { it.second }.take(3)
            for ((c, area) in cs) {
                if (area < minAreaRatio * h * w) break
                val (q, how) = quadFromContour(c)
                out.add(Candidate(q, "$name:$how"))
            }
        }
        return out
    }

    // ------------------------------------------------------------------ 직선 후보
    fun lineH(l: Line) = doubleArrayOf(cos(l.theta), sin(l.theta), -l.rho)

    fun cross(a: DoubleArray, b: DoubleArray) = doubleArrayOf(
        a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    fun intersect(l1: DoubleArray, l2: DoubleArray): P? {
        val p = cross(l1, l2)
        if (abs(p[2]) < 1e-9) return null
        return P(p[0] / p[2], p[1] / p[2])
    }

    /** 직선 위 엣지 점들 중 양옆 색이 다른 비율. */
    fun lineBoundaryScore(s: QuadScorer, l: Line, off: Double = 6.0): Double {
        val n = P(cos(l.theta), sin(l.theta)); val d = P(-n.y, n.x); val p0 = n * l.rho
        val L = hypot(s.w.toDouble(), s.h.toDouble())
        val m = off.toInt() + 1
        var cntIn = 0; var on = 0; var hit = 0
        var t = -L
        val onPts = ArrayList<P>()
        while (t < L) {
            val p = p0 + d * t
            t += 3.0
            if (!s.inside(p.x, p.y, m)) continue
            cntIn++
            if (s.distAt(round(p.x).toInt(), round(p.y).toInt()) <= 2.0) onPts.add(p)
        }
        if (cntIn < 10 || onPts.size < 10) return 0.0
        for (p in onPts) {
            on++
            val a = p + n * off; val b = p - n * off
            if (s.labDiff(a.x.toInt(), a.y.toInt(), b.x.toInt(), b.y.toInt()) > 8.0) hit++
        }
        return hit.toDouble() / on
    }

    fun normalizeLine(rho: Double, theta: Double): Line = if (rho < 0) Line(-rho, theta - PI) else Line(rho, theta)

    private fun pmod(a: Double, m: Double): Double { val r = a % m; return if (r < 0) r + m else r }

    /** 비슷한 직선을 하나로 합친다 (가중치 합). */
    fun dedupeLines(lines: List<Line>, h: Int, w: Int, weights: List<Double>? = null,
                    angTol: Double = 4.0, rhoTol: Double = 0.015): Pair<List<Line>, List<Double>> {
        val kept = ArrayList<Line>(); val kw = ArrayList<Double>()
        val tolA = Math.toRadians(angTol); val tolR = rhoTol * max(h, w)
        for ((idx, l) in lines.withIndex()) {
            val wt = weights?.get(idx) ?: 1.0
            var merged = false
            for (j in kept.indices) {
                val k = kept[j]
                val dt = abs(pmod(l.theta - k.theta + PI / 2, PI) - PI / 2)
                val sameDir = abs(pmod((l.theta - k.theta) + PI, 2 * PI) - PI) < PI / 2
                if (dt < tolA && sameDir && abs(l.rho - k.rho) < tolR) { kw[j] += wt; merged = true; break }
            }
            if (!merged) { kept.add(l); kw.add(wt) }
        }
        return kept to kw
    }

    /** 방향 2-군집 (k-means on (cos2θ, sin2θ)) 에서 2개씩 골라 4교점 사각형. */
    fun linesToQuads(lines: List<Line>, h: Int, w: Int, perGroup: Int = 8, tag: String = "lines"): List<Candidate> {
        if (lines.size < 4) return emptyList()
        val data = Mat(lines.size, 2, CvType.CV_32F)
        val arr = FloatArray(lines.size * 2)
        lines.forEachIndexed { i, l -> arr[2 * i] = cos(2 * l.theta).toFloat(); arr[2 * i + 1] = sin(2 * l.theta).toFloat() }
        data.put(0, 0, arr)
        val labels = Mat(); val centers = Mat()
        Core.setRNGSeed(0)
        Core.kmeans(data, 2, labels, TermCriteria(TermCriteria.EPS + TermCriteria.COUNT, 30, 1e-3), 3,
            Core.KMEANS_PP_CENTERS, centers)
        val lab = IntArray(lines.size); labels.get(0, 0, lab)
        val g0 = lines.indices.filter { lab[it] == 0 }.map { lines[it] }.take(perGroup)
        val g1 = lines.indices.filter { lab[it] == 1 }.map { lines[it] }.take(perGroup)
        val out = ArrayList<Candidate>()
        val lim = 2.0 * max(h, w)
        for (i in g0.indices) for (j in i + 1 until g0.size) for (k in g1.indices) for (m in k + 1 until g1.size) {
            val L = listOf(lineH(g0[i]), lineH(g1[k]), lineH(g0[j]), lineH(g1[m]))
            val pts = (0 until 4).map { intersect(L[it], L[(it + 1) % 4]) }
            if (pts.any { it == null }) continue
            val P4 = pts.filterNotNull()
            if (P4.any { abs(it.x) > lim || abs(it.y) > lim }) continue
            out.add(Candidate(Geo.orderPoints(P4), tag))
        }
        return out
    }

    /** numpy argsort(x)[::-1] 근사: 안정 오름차순 후 뒤집기. */
    private fun argsortDesc(v: List<Double>): List<Int> = v.indices.sortedBy { v[it] }.reversed()

    private fun houghLines(edges: Mat, thr: Int): List<Line> {
        val lm = Mat()
        Imgproc.HoughLines(edges, lm, 1.0, PI / 180, thr)
        if (lm.empty()) return emptyList()
        val f = FloatArray(lm.rows() * 2); lm.get(0, 0, f)
        return List(lm.rows()) { Line(f[2 * it].toDouble(), f[2 * it + 1].toDouble()) }
    }

    fun houghCandidates(edges: Mat, scorer: QuadScorer?, maxLines: Int = 24, perGroup: Int = 8, tag: String = "hough"): List<Candidate> {
        val h = edges.rows(); val w = edges.cols()
        val lines = houghLines(edges, (0.10 * min(h, w)).toInt())
        if (lines.size < 4) return emptyList()
        val raw = lines.take(2000).map { normalizeLine(it.rho, it.theta) }
        var kept = dedupeLines(raw, h, w).first.take(maxLines * 3)
        if (scorer != null) {
            val sc = kept.map { lineBoundaryScore(scorer, it) }
            kept = argsortDesc(sc).filter { sc[it] >= 0.25 }.map { kept[it] }
        }
        return linesToQuads(kept.take(maxLines), h, w, perGroup, tag)
    }

    /** LSD 선분 -> 같은 직선끼리 길이 합 투표 -> (투표 x 경계 점수) 상위 직선 -> 4교점. */
    fun segmentCandidates(gray: Mat, scorer: QuadScorer, maxLines: Int = 20, perGroup: Int = 8,
                          minLenRatio: Double = 0.05): List<Candidate> {
        val h = gray.rows(); val w = gray.cols()
        val lsd = Imgproc.createLineSegmentDetector()
        val segs = ArrayList<FloatArray>()
        for (src0 in listOf(gray, Pre.flattenDivide(gray))) {
            val src = Mat(); Imgproc.GaussianBlur(src0, src, Size(3.0, 3.0), 0.0)
            val o = Mat(); lsd.detect(src, o)
            if (o.empty()) continue
            val f = FloatArray(o.rows() * 4); o.get(0, 0, f)
            for (i in 0 until o.rows()) segs.add(f.copyOfRange(4 * i, 4 * i + 4))
        }
        if (segs.isEmpty()) return emptyList()
        val minLen = minLenRatio * min(h, w)
        val items = segs.map { s -> s to hypot((s[2] - s[0]).toDouble(), (s[3] - s[1]).toDouble()) }
            .filter { it.second >= minLen }
        val order = argsortDesc(items.map { it.second })
        val lines = ArrayList<Line>(); val wts = ArrayList<Double>()
        for (i in order) {
            val (s, len) = items[i]
            val nx = -(s[3] - s[1]) / len; val ny = (s[2] - s[0]) / len
            lines.add(normalizeLine(nx * s[0] + ny * s[1], atan2(ny, nx)))
            wts.add(len)
        }
        val (merged, votes) = dedupeLines(lines, h, w, wts, 3.0, 0.012)
        val score = merged.indices.map { votes[it] * (0.3 + lineBoundaryScore(scorer, merged[it])) }
        val top = argsortDesc(score).take(maxLines).map { merged[it] }
        return linesToQuads(top, h, w, perGroup, "lsd")
    }

    /** 게이트를 넘은 후보 중 품질 + 0.25*면적 최대. */
    fun scoreCandidates(cands: List<Candidate>, scorer: QuadScorer, gate: Double = GATE_QUALITY): List<Candidate> {
        for (c in cands) {
            scorer.evaluate(c)
            c.score = when {
                !c.valid -> -1.0
                c.quality >= gate -> 1.0 + c.quality + 0.25 * c.areaRatio
                else -> c.quality
            }
        }
        return cands.sortedByDescending { it.score }
    }

    fun level1Candidates(img: Mat, scorer: QuadScorer, blurK: Int = 5, low: Int = 50, high: Int = 150): List<Candidate> {
        val gray = Pre.toGray(img)
        val c = ArrayList<Candidate>()
        c += contourQuads(cannyEdges(gray, blurK, low, high)).map { Candidate(it, "contour") }
        val flat = Pre.flattenDivide(gray)
        c += contourQuads(cannyEdges(flat, blurK, low, high)).map { Candidate(it, "contour_flatA") }
        val fb = Pre.flattenAdaptive(Pre.gaussianBlur(gray, blurK), Pre.odd((0.08 * max(gray.rows(), gray.cols())).toInt()), 5)
        val inv = Mat(); Core.bitwise_not(fb, inv)
        c += contourQuads(inv).map { Candidate(it, "contour_flatB") }
        c += maskCandidates(gray, img)
        c += houghCandidates(scorer.ref, scorer, tag = "hough")
        val rd = Mat(); Imgproc.dilate(scorer.ref, rd, Mat.ones(3, 3, CvType.CV_8U))
        c += contourQuads(rd).map { Candidate(it, "contour_ref") }
        c += segmentCandidates(gray, scorer)
        return c
    }
}
