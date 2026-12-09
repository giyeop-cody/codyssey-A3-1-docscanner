package com.codyssey.docscan

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sign

/** 원본 해상도에서 변 정밀화 (docscan/refine.py). */
object Refine {
    private class Grad(val gx: FloatArray, val gy: FloatArray, val h: Int, val w: Int) {
        fun bil(a: FloatArray, x: Double, y: Double): Double {
            val x0 = floor(x).toInt(); val y0 = floor(y).toInt()
            val fx = x - x0; val fy = y - y0
            val i = y0 * w + x0
            return (a[i] * (1 - fx) + a[i + 1] * fx) * (1 - fy) + (a[i + w] * (1 - fx) + a[i + w + 1] * fx) * fy
        }
    }

    private fun robustLine(xs: DoubleArray, ys: DoubleArray, iters: Int = 5, k: Double = 1.5): DoubleArray {
        val n = xs.size
        var line = Region.lineThrough(xs, ys, n)
        val w = DoubleArray(n)
        repeat(iters) {
            val r = DoubleArray(n) { abs(xs[it] * line[0] + ys[it] * line[1] + line[2]) }
            val s = max(1.4826 * Stats.median(FloatArray(n) { r[it].toFloat() }), 0.5)
            for (i in 0 until n) w[i] = if (r[i] <= k * s) 1.0 else k * s / max(r[i], 1e-9)
            line = Region.lineThrough(xs, ys, n, w)
        }
        return line
    }

    data class Info(val refined: Boolean, val reason: String = "", val nPts: List<Int> = emptyList())

    fun refineQuadFullres(img: Mat, quad: Quad, searchRatio: Double = 0.006, minPts: Int = 12,
                          maxShiftRatio: Double = 0.01): Pair<Quad, Info> {
        val q = Geo.orderPoints(quad)
        val h = img.rows(); val w = img.cols()
        val diag = hypot(h.toDouble(), w.toDouble())
        val lab = Mat(); Imgproc.cvtColor(img, lab, Imgproc.COLOR_BGR2Lab)
        val l = Mat(); org.opencv.core.Core.extractChannel(lab, l, 0)
        val lf = Mat(); l.convertTo(lf, CvType.CV_32F)
        val g = Mat(); Imgproc.GaussianBlur(lf, g, Size(0.0, 0.0), max(1.0, diag / 1500))
        val gxm = Mat(); Imgproc.Sobel(g, gxm, CvType.CV_32F, 1, 0, 3)
        val gym = Mat(); Imgproc.Sobel(g, gym, CvType.CV_32F, 0, 1, 3)
        val gr = Grad(MatIO.floats(gxm), MatIO.floats(gym), h, w)
        val search = max(4.0, searchRatio * diag)
        val step = max(2.0, diag / 600)
        val lines = ArrayList<DoubleArray>(); val npts = ArrayList<Int>()
        val margin = 3
        for (i in 0 until 4) {
            val a = q[i]; val b = q[(i + 1) % 4]
            val L = (b - a).norm()
            val d = (b - a) / L
            val n = P(-d.y, d.x)
            val orig = doubleArrayOf(n.x, n.y, -(n dot a))
            // 변 위 샘플점마다 법선 방향 기울기 최대 위치 (포물선 서브픽셀)
            val px = ArrayList<Double>(); val py = ArrayList<Double>(); val sg = ArrayList<Double>()
            val offs = ArrayList<Double>().apply { var o = -search; while (o < search + 1) { add(o); o += 1.0 } }
            var t = 0.05 * L
            while (t < 0.95 * L) {
                val p = a + d * t
                t += step
                val okO = ArrayList<Double>(); val gn = ArrayList<Double>()
                for (o in offs) {
                    val qx = p.x + o * n.x; val qy = p.y + o * n.y
                    if (qx >= margin && qx < w - 1 - margin && qy >= margin && qy < h - 1 - margin) {
                        okO.add(o)
                        gn.add(gr.bil(gr.gx, qx, qy) * n.x + gr.bil(gr.gy, qx, qy) * n.y)
                    }
                }
                if (okO.size < 0.9 * offs.size) continue
                var bi = 0
                for (j in gn.indices) if (abs(gn[j]) > abs(gn[bi])) bi = j
                if (bi == 0 || bi == gn.size - 1) continue
                val y0 = abs(gn[bi - 1]); val y1 = abs(gn[bi]); val y2 = abs(gn[bi + 1])
                val den = y0 - 2 * y1 + y2
                val sub = if (abs(den) < 1e-9) 0.0 else 0.5 * (y0 - y2) / den
                val pp = p + n * (okO[bi] + sub)
                px.add(pp.x); py.add(pp.y); sg.add(sign(gn[bi]))
            }
            var line = orig
            var cnt = px.size
            if (px.size >= minPts) {
                val major = sign(sg.sum()).let { if (it == 0.0) 1.0 else it }
                val sel = sg.indices.filter { sg[it] == major }
                cnt = sel.size
                if (sel.size >= minPts) {
                    val xs = DoubleArray(sel.size) { px[sel[it]] }; val ys = DoubleArray(sel.size) { py[sel[it]] }
                    var cand = robustLine(xs, ys)
                    if (cand[0] * orig[0] + cand[1] * orig[1] < 0) cand = DoubleArray(3) { -cand[it] }
                    val mx = xs.average(); val my = ys.average()
                    val shift = abs(orig[0] * mx + orig[1] * my + orig[2])
                    val ang = Math.toDegrees(acos(abs(cand[0] * orig[0] + cand[1] * orig[1]).coerceIn(-1.0, 1.0)))
                    if (shift <= maxShiftRatio * diag && ang < 3.0) line = cand
                }
            }
            lines.add(line); npts.add(cnt)
        }
        val out = ArrayList<P>()
        for (i in 0 until 4) {
            val p = Detect.cross(lines[(i + 3) % 4], lines[i])
            if (abs(p[2]) < 1e-12) return q to Info(false, "parallel")
            out.add(P(p[0] / p[2], p[1] / p[2]))
        }
        val o = Geo.orderPoints(out)
        if ((0 until 4).maxOf { (o[it] - q[it]).norm() } > 0.08 * diag) return q to Info(false, "corner_jump")
        return o to Info(true, nPts = npts)
    }
}
