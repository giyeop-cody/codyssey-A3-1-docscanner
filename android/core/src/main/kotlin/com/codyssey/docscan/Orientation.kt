package com.codyssey.docscan

import org.opencv.core.Core
import org.opencv.core.Mat

/**
 * (15차) 문서 회전 추정: 결과가 항상 정방향이 되도록 0/90/180/270 을 가린다.
 *
 * 1) 글자 줄은 가로로만 검출된다. 사진에서 줄이 보이지 않고 90° 돌린 뒤에 보이면 옆으로 누운 것이다.
 * 2) 180° 은 글줄의 좌우 정렬로 가린다. 문서의 글줄은 보통 왼쪽 끝이 맞춰져 있고 오른쪽 끝이 들쭉날쭉하다.
 *    왼쪽 끝의 흩어짐이 오른쪽 끝보다 크면 뒤집혀 있는 것이다.
 *
 * 입력은 이진 영상(잉크 = 검정). 글자 줄이 4개 미만이면 모른다(0).
 */
object Orientation {
    /** 결과를 시계방향으로 돌려야 하는 각도. */
    fun estimate(binary: Mat): Int {
        val l0 = lines(binary)
        val turned = Mat()
        try { Core.rotate(binary, turned, Core.ROTATE_90_CLOCKWISE) } catch (e: Throwable) { return 0 }
        val l90 = lines(turned)
        return if (l90.size > l0.size) (90 + flip180(turned, l90)) % 360 else flip180(binary, l0)
    }

    private fun lines(binary: Mat): List<Dewarp.Line> =
        try { Dewarp.textLines(binary, minWidthRatio = 0.15) } catch (e: Throwable) { ArrayList() }

    /** 이미 가로가 된 글줄에서 180° 를 가린다. 종이 테두리처럼 폭의 95% 넘게 이어진 줄은 글자가 아니므로 뺀다. */
    private fun flip180(binary: Mat, lines: List<Dewarp.Line>): Int {
        val left = ArrayList<Double>(); val right = ArrayList<Double>()
        for (l in lines) {
            if (l.xs.size < 10) continue
            val lo = l.xs.minOrNull() ?: continue; val hi = l.xs.maxOrNull() ?: continue
            if (hi - lo > 0.95 * binary.cols()) continue
            left.add(lo); right.add(hi)
        }
        if (left.size < 4) return 0
        val vl = variance(left); val vr = variance(right)
        // 왼쪽이 더 들쭉거리면(오른쪽이 맞춰져 있으면) 뒤집혀 있다.
        return if (vl > 1.5 * vr) 180 else 0
    }

    private fun variance(v: List<Double>): Double {
        if (v.isEmpty()) return 0.0
        var s = 0.0
        for (x in v) s += x
        val m = s / v.size
        var q = 0.0
        for (x in v) q += (x - m) * (x - m)
        return q / v.size
    }

    /** Mat 을 돌린다 (0 이면 그대로). */
    fun rotate(src: Mat, degrees: Int): Mat {
        val d = ((degrees % 360) + 360) % 360
        if (d == 0) return src
        val dst = Mat()
        Core.rotate(src, dst, when (d) {
            90 -> Core.ROTATE_90_CLOCKWISE
            180 -> Core.ROTATE_180
            else -> Core.ROTATE_90_COUNTERCLOCKWISE
        })
        return dst
    }
}
