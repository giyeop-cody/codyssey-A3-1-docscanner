package com.codyssey.docscan

import org.opencv.core.CvType
import org.opencv.core.Mat
import kotlin.math.floor

/** 점 (이미지 좌표: x 오른쪽, y 아래). */
data class P(val x: Double, val y: Double) {
    operator fun plus(o: P) = P(x + o.x, y + o.y)
    operator fun minus(o: P) = P(x - o.x, y - o.y)
    operator fun times(k: Double) = P(x * k, y * k)
    operator fun div(k: Double) = P(x / k, y / k)
    infix fun dot(o: P) = x * o.x + y * o.y
    fun norm() = kotlin.math.hypot(x, y)
}

typealias Quad = List<P>

fun Quad.scaled(k: Double): Quad = map { it * k }

/** Mat <-> 배열 (연속 메모리로 한 번에 복사; JNI 호출을 픽셀마다 하지 않는다). */
object MatIO {
    fun bytes(m: Mat): ByteArray {
        val c = if (m.isContinuous) m else m.clone()
        val a = ByteArray((c.total() * c.channels()).toInt())
        c.get(0, 0, a)
        return a
    }

    fun floats(m: Mat): FloatArray {
        val c0 = if (m.isContinuous) m else m.clone()
        val c = if (c0.depth() == CvType.CV_32F) c0 else Mat().also { c0.convertTo(it, CvType.CV_32F) }
        val a = FloatArray((c.total() * c.channels()).toInt())
        c.get(0, 0, a)
        return a
    }

    fun u8(a: ByteArray, h: Int, w: Int, ch: Int = 1): Mat {
        val m = Mat(h, w, CvType.CV_8UC(ch))
        m.put(0, 0, a)
        return m
    }

    fun f32(a: FloatArray, h: Int, w: Int, ch: Int = 1): Mat {
        val m = Mat(h, w, CvType.CV_32FC(ch))
        m.put(0, 0, a)
        return m
    }

    /** numpy 의 clip(0,255).astype(uint8) 와 같이 버림으로 바꾼다 (OpenCV convertTo 는 반올림). */
    fun f32ToU8Trunc(m: Mat): Mat {
        val f = floats(m)
        val b = ByteArray(f.size) { i ->
            val v = f[i]
            (if (v.isNaN() || v <= 0f) 0 else if (v >= 255f) 255 else floor(v.toDouble()).toInt()).toByte()
        }
        return u8(b, m.rows(), m.cols(), m.channels())
    }
}

fun Byte.u(): Int = toInt() and 0xff

object Stats {
    /** numpy.percentile (linear). */
    fun percentile(values: FloatArray, q: Double): Double {
        if (values.isEmpty()) return 0.0
        val s = values.copyOf(); s.sort()
        val idx = q / 100.0 * (s.size - 1)
        val lo = floor(idx).toInt()
        val hi = minOf(lo + 1, s.size - 1)
        val f = idx - lo
        return s[lo] + (s[hi] - s[lo]) * f
    }

    /** uint8 값 배열의 백분위 (히스토그램으로, numpy linear 와 같다). */
    fun percentileU8(values: ByteArray, q: Double, n: Int = values.size, mask: ((Int) -> Boolean)? = null): Double {
        val hist = IntArray(256)
        var cnt = 0
        for (i in 0 until n) if (mask == null || mask(i)) { hist[values[i].u()]++; cnt++ }
        if (cnt == 0) return 0.0
        val idx = q / 100.0 * (cnt - 1)
        val lo = floor(idx).toLong()
        val f = idx - lo
        fun valueAt(rank: Long): Int {
            var acc = 0L
            for (v in 0..255) { acc += hist[v]; if (acc > rank) return v }
            return 255
        }
        val a = valueAt(lo)
        val b = valueAt(minOf(lo + 1, (cnt - 1).toLong()))
        return a + (b - a) * f
    }

    fun median(values: FloatArray): Double = percentile(values, 50.0)
}
