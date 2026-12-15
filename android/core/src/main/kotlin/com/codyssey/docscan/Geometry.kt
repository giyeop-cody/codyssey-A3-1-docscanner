package com.codyssey.docscan

import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round
import kotlin.math.sign
import kotlin.math.sqrt

/** 기하 변환 (docscan/geometry.py). */
object Geo {
    /** (25차) 영상(마스크 아닌)을 다시 표본화하는 보간. 쌍선형을 두 번 거치면 주기 6px 막대 대비가 0.81 → 0.59, 쌍삼차는 0.79. */
    const val IMAGE_INTERP = Imgproc.INTER_CUBIC

    /** 좌상-우상-우하-좌하. 좌상 = x+y 최소, 우하 = 최대, 우상 = y-x 최소, 좌하 = 최대. 모호하면 각도 정렬. */
    fun orderPoints(pts: List<P>): Quad {
        require(pts.size == 4)
        val s = pts.map { it.x + it.y }
        val d = pts.map { it.y - it.x }
        val idx = listOf(argmin(s), argmin(d), argmax(s), argmax(d))
        if (idx.toSet().size == 4) return idx.map { pts[it] }
        return orderAngular(pts)
    }

    fun orderAngular(pts: List<P>): Quad {
        // (26차) 시계방향으로 눕혀 찍힌 넓은 문서는 좌하 꼭짓점의 x+y 가 좌상보다 작아 x+y 규칙이 모호해진다.
        // 이때는 그 점이 좌하이므로, 그 다음(시계방향) 점을 좌상으로 삼는다 (cv19_14: 명함이 90° 돌아 나오던 것).
        val cx = pts.sumOf { it.x } / 4; val cy = pts.sumOf { it.y } / 4
        val sorted = pts.sortedBy { atan2(it.y - cy, it.x - cx) }
        val bl = argmax(sorted.map { it.y - it.x })
        return List(4) { sorted[(bl + 1 + it) % 4] }
    }

    private fun argmin(v: List<Double>): Int { var b = 0; for (i in v.indices) if (v[i] < v[b]) b = i; return b }
    private fun argmax(v: List<Double>): Int { var b = 0; for (i in v.indices) if (v[i] > v[b]) b = i; return b }

    fun edgeLengths(q: Quad): DoubleArray = doubleArrayOf(
        (q[1] - q[0]).norm(), (q[2] - q[1]).norm(), (q[2] - q[3]).norm(), (q[3] - q[0]).norm())

    fun outputSizeFromEdges(q: Quad): Pair<Int, Int> {
        val (top, right, bottom, left) = edgeLengths(q).toList()
        return max(round(max(top, bottom)).toInt(), 1) to max(round(max(left, right)).toInt(), 1)
    }

    private fun cross(a: DoubleArray, b: DoubleArray) = doubleArrayOf(
        a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    private fun dot(a: DoubleArray, b: DoubleArray) = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    /** Zhang & He (2007) 화이트보드 종횡비. 원근이 약하면 null. */
    fun estimateAspectRatio(q: Quad, h: Int, w: Int): Double? {
        val u0 = w / 2.0; val v0 = h / 2.0
        fun hv(p: P) = doubleArrayOf(p.x, p.y, 1.0)
        val m1 = hv(q[0]); val m2 = hv(q[1]); val m3 = hv(q[3]); val m4 = hv(q[2])
        val k2 = dot(cross(m1, m4), m3) / dot(cross(m2, m4), m3)
        val k3 = dot(cross(m1, m4), m2) / dot(cross(m3, m4), m2)
        val n2 = DoubleArray(3) { k2 * m2[it] - m1[it] }
        val n3 = DoubleArray(3) { k3 * m3[it] - m1[it] }
        val denom = n2[2] * n3[2]
        if (abs(denom) < 1e-9) return null
        val f2 = -((n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0 + n2[2] * n3[2] * u0 * u0) +
                (n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0 + n2[2] * n3[2] * v0 * v0)) / denom
        if (!f2.isFinite() || f2 <= 0) return null
        val f = sqrt(f2)
        val diag = hypot(w.toDouble(), h.toDouble())
        if (!(0.4 * diag < f && f < 3.0 * diag)) return null
        fun ainv(n: DoubleArray) = doubleArrayOf((n[0] - u0 * n[2]) / f, (n[1] - v0 * n[2]) / f, n[2])
        val a = ainv(n2); val b = ainv(n3)
        val r2 = dot(a, a) / dot(b, b)
        if (!r2.isFinite() || r2 <= 0) return null
        return sqrt(r2)
    }

    fun outputSize(q: Quad, h: Int, w: Int, mode: String = "auto"): Pair<Int, Int> {
        val (ew, eh) = outputSizeFromEdges(q)
        if (mode == "edges") return ew to eh
        val r = estimateAspectRatio(q, h, w)
        val er = ew.toDouble() / eh
        if (r == null || !(0.5 < r / er && r / er < 2.0)) return ew to eh
        val area = ew.toDouble() * eh
        val nh = round(sqrt(area / r)).toInt()
        return max(round(nh * r).toInt(), 1) to max(nh, 1)
    }

    fun matOf(q: Quad) = MatOfPoint2f(*q.map { Point(it.x, it.y) }.toTypedArray())

    /** getPerspectiveTransform + warpPerspective. border 가 주어지면 상수로 채운다. */
    fun warp(img: Mat, quad: Quad, size: Pair<Int, Int>? = null, mode: String = "auto",
             interp: Int = IMAGE_INTERP, border: Double? = null): Pair<Mat, Mat> {
        val q = orderPoints(quad)
        val (w, h) = size ?: outputSize(q, img.rows(), img.cols(), mode)
        val dst = listOf(P(0.0, 0.0), P(w - 1.0, 0.0), P(w - 1.0, h - 1.0), P(0.0, h - 1.0))
        val H = Cv.getPerspectiveTransform(matOf(q), matOf(dst))
        val out = Mat()
        if (border != null) Imgproc.warpPerspective(img, out, H, Size(w.toDouble(), h.toDouble()), interp,
            Core.BORDER_CONSTANT, Scalar.all(border))
        else Imgproc.warpPerspective(img, out, H, Size(w.toDouble(), h.toDouble()), interp, Core.BORDER_REPLICATE)
        return out to H
    }

    fun polygonArea(q: List<P>): Double {
        var s = 0.0
        for (i in q.indices) { val a = q[i]; val b = q[(i + 1) % q.size]; s += a.x * b.y - a.y * b.x }
        return 0.5 * abs(s)
    }

    fun isConvex(q: Quad): Boolean {
        val signs = (0 until 4).map { i ->
            val a = q[i]; val b = q[(i + 1) % 4]; val c = q[(i + 2) % 4]
            sign((b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x))
        }
        return signs.all { it > 0 } || signs.all { it < 0 }
    }

    fun interiorAngles(q: Quad): DoubleArray = DoubleArray(4) { i ->
        val a = q[(i + 3) % 4]; val b = q[i]; val c = q[(i + 1) % 4]
        val v1 = a - b; val v2 = c - b
        val cs = (v1 dot v2) / (v1.norm() * v2.norm() + 1e-9)
        Math.toDegrees(acos(cs.coerceIn(-1.0, 1.0)))
    }

    /** 볼록성, 면적 비율, 내각, 마주보는 변 길이 비율. */
    fun validateQuad(quad: Quad, h: Int, w: Int, minArea: Double = 0.10, maxArea: Double = 0.98,
                     minAngle: Double = 25.0, maxAngle: Double = 155.0, maxSideRatio: Double = 3.0): Pair<Boolean, String> {
        val q = orderPoints(quad)
        if (!isConvex(q)) return false to "not_convex"
        val ar = polygonArea(q) / (h.toDouble() * w)
        if (ar < minArea) return false to "area_small"
        if (ar > maxArea) return false to "area_large"
        val ang = interiorAngles(q)
        if (ang.min() < minAngle || ang.max() > maxAngle) return false to "angle"
        val e = edgeLengths(q)
        val r1 = max(e[0], e[2]) / max(min(e[0], e[2]), 1e-6)
        val r2 = max(e[3], e[1]) / max(min(e[3], e[1]), 1e-6)
        if (max(r1, r2) > maxSideRatio) return false to "side_ratio"
        return true to "ok"
    }
}
