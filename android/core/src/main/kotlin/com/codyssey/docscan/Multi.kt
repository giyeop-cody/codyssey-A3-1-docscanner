package com.codyssey.docscan

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * (9차·23차 이식) 여러 사진을 이어 붙인 콜라주를 사진(패널) 단위로 나눈다 — Python docscan/multi.py 와 같다.
 *
 * 콜라주의 이음선은 화면 끝에서 끝까지 이어진, 정확히 가로·세로인 '불연속'이다. 한 장의 사진 안의 경계(책상 모서리,
 * 표 선, 종이 가장자리)는 원근·조명 때문에 모든 행에서 1픽셀 계단으로 끝나지 않는다.
 *   sharp: 행마다 |I(x+1) - I(x)| 가 양옆 3열의 같은 차이보다 크고 4 이상인 행의 비율
 *   cross: 행마다 이음선을 건넌 차이 |I(x-2) - I(x+3)| 가 같은 쪽 차이(5픽셀 떨어진)보다 큰 행의 비율
 * (23차) 패널 가장자리에 남은 사진 사이의 흰(검은) 여백 줄을 걷는다. 흰 여백은 흰 종이와 이어져 보여 사진 틀을
 * 종이 변으로 잡거나(수료증) 종이 영역이 여백을 타고 번졌다.
 */
object Multi {
    const val SEAM = 0.9
    const val SEAM_SHARP = 0.93
    const val MIN_PANEL = 0.15
    const val GUTTER_STD = 6.0
    const val GUTTER_MAX = 0.06
    const val GUTTER_LO = 30.0
    const val GUTTER_HI = 225.0

    /** 상자 (x0, y0, x1, y1). */
    data class Box(val x0: Int, val y0: Int, val x1: Int, val y1: Int) {
        val w get() = x1 - x0
        val h get() = y1 - y0
    }

    /** g (h*w, 행 우선) 의 세로 이음선 위치 x (열 x 와 x+1 사이) 목록. */
    private fun seams(g: FloatArray, h: Int, w: Int): List<Int> {
        if (w < 40 || h < 40) return emptyList()
        val dw = w - 1
        // d[y][x] = |g[y][x+1] - g[y][x]|
        val d = FloatArray(h * dw)
        for (y in 0 until h) for (x in 0 until dw) d[y * dw + x] = abs(g[y * w + x + 1] - g[y * w + x])
        fun dAt(y: Int, x: Int): Float = d[y * dw + x.coerceIn(0, dw - 1)]   // np.pad mode="edge"
        val out = ArrayList<Int>()
        val lo = (MIN_PANEL * w).toInt(); val hi = ((1 - MIN_PANEL) * w).toInt()
        for (x in 0 until dw) {
            if (x < lo || x > hi) continue
            var cnt = 0
            for (y in 0 until h) {
                var nb = 4f
                for (o in intArrayOf(-3, -2, -1, 1, 2, 3)) nb = max(nb, dAt(y, x + o))
                if (dAt(y, x) > nb) cnt++
            }
            if (cnt.toDouble() / h < SEAM_SHARP) continue
            if (x - 7 < 0 || x + 8 >= w) continue
            var cr = 0
            for (y in 0 until h) {
                val a = g[y * w + x - 2]; val b = g[y * w + x + 3]; val a2 = g[y * w + x - 7]; val b2 = g[y * w + x + 8]
                if (abs(a - b) > min(abs(a - a2), abs(b - b2)) + 4) cr++
            }
            if (cr.toDouble() / h >= SEAM && (out.isEmpty() || x - out.last() >= MIN_PANEL * w)) out.add(x)
        }
        return out
    }

    private fun transpose(g: FloatArray, h: Int, w: Int): FloatArray {
        val t = FloatArray(h * w)
        for (y in 0 until h) for (x in 0 until w) t[x * h + y] = g[y * w + x]
        return t
    }

    /** 콜라주면 패널 상자 목록, 아니면 영상 전체 하나. */
    fun splitPanels(img: Mat): List<Box> {
        val gm = Mat(); Imgproc.cvtColor(img, gm, Imgproc.COLOR_BGR2GRAY)
        val gf = Mat(); gm.convertTo(gf, CvType.CV_32F)
        val g = MatIO.floats(gf)
        val h = img.rows(); val w = img.cols()
        val xs = listOf(0) + seams(g, h, w).map { it + 1 } + listOf(w)
        val boxes = ArrayList<Box>()
        for (k in 0 until xs.size - 1) {
            val x0 = xs[k]; val x1 = xs[k + 1]; val sw = x1 - x0
            val strip = FloatArray(h * sw)
            for (y in 0 until h) for (x in 0 until sw) strip[y * sw + x] = g[y * w + x0 + x]
            val ys = listOf(0) + seams(transpose(strip, h, sw), sw, h).map { it + 1 } + listOf(h)
            for (j in 0 until ys.size - 1) boxes.add(trimGutter(g, w, Box(x0, ys[j], x1, ys[j + 1])))
        }
        return boxes
    }

    /** (23차) 패널 가장자리의 고른(표준편차 < GUTTER_STD) 흰색·검은색 줄을 GUTTER_MAX 까지 걷는다. */
    private fun trimGutter(g: FloatArray, w: Int, b: Box): Box {
        val ph = b.h; val pw = b.w
        fun stat(n: Int, get: (Int) -> Float): Boolean {
            var s = 0.0; var s2 = 0.0
            for (i in 0 until n) { val v = get(i).toDouble(); s += v; s2 += v * v }
            val m = s / n
            val sd = sqrt(max(0.0, s2 / n - m * m))
            return sd < GUTTER_STD && (m > GUTTER_HI || m < GUTTER_LO)
        }
        val col = BooleanArray(pw) { x -> stat(ph) { y -> g[(b.y0 + y) * w + b.x0 + x] } }
        val row = BooleanArray(ph) { y -> stat(pw) { x -> g[(b.y0 + y) * w + b.x0 + x] } }
        fun run(flags: BooleanArray, n: Int): Int {
            // 이음선 칸(1~2px, 옆 사진의 끝)이 여백 앞에 붙어 있을 수 있다: 그만큼은 건너뛰고 고른 줄의 연속을 센다
            val lim = min(flags.size, (GUTTER_MAX * n).toInt())
            for (s0 in 0 until 3) {
                var k = s0
                while (k < lim && flags[k]) k++
                if (k - s0 >= 3) return k
            }
            return 0
        }
        val l = run(col, pw); val r = run(col.reversedArray(), pw)
        val t = run(row, ph); val bt = run(row.reversedArray(), ph)
        return Box(b.x0 + l, b.y0 + t, b.x1 - r, b.y1 - bt)
    }
}
