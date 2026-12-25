package com.codyssey.docscan

import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Level 2: 종이 외곽선 곡선 보정 (docscan/boundary.py 의 간화 이식).
 *
 * 꼭짓점 4개의 원근 변환은 가장자리가 직선이라고 가정하므로, 휜 가장자리는 배경을 들이거나 종이를 자른다.
 * Python 은 원본 영상에서 투시 변환의 역으로 지도를 만들지만, 앱 은 이미 펴진 좌표계의 종이 마스크에서
 * 네 변이 직선(출력 테두리)에서 어긋난 거리 δ(t) 를 재어 같은 Coons 패치로 내부를 민다:
 *     x_src(u, v) = u + (1 - u/W)·δ_left(v) + (u/W)·δ_right(v)
 *     y_src(u, v) = v + (1 - v/H)·δ_top(u) + (v/H)·δ_bottom(u)
 * δ 는 강건한 3차 곡선으로 매끄럽게 맞춘다 (잔차가 큰 표본은 MAD 로 잘라 낸다).
 * 펴진 뒤 글줄이 오히려 더 휘면(처짐이 BOW_SLACK 넘게 커지면) 원본을 그대로 돌려준다.
 */
object Boundary {
    class Info(val applied: Boolean, val reason: String, val maxOffset: Double, val used: List<String>, val maxBend: Double = 0.0)

    class Result(val out: Mat?, val maps: Pair<Mat, Mat>?, val info: Info)

    private const val MAX_OFFSET = 0.06     // 한 변이 민 최대 거리 (짧은 변 비율)
    private const val MIN_VALID = 0.3       // 변마다 유효 표본 비율
    private const val BOW_SLACK = 0.05      // pipeline.BOUNDARY_BOW_SLACK
    // (35차) 쓰인 변의 휨(곡선 − 직선의 최대 차)이 모두 짧은 변의 이 비율 미만이면 평평한 종이로 보고 하지 않는다.
    // Coons 혼합은 곧은 변에서도 원근의 직선을 휜다 (pipeline.FLAT_BEND).
    @JvmField var FLAT_BEND = 0.01

    private class Side(val used: Boolean, val curve: DoubleArray, val valid: Double, val reason: String, val bend: Double = 0.0)

    private fun side(paper: ByteArray, h: Int, w: Int, which: Int, cap: Double): Side {
        val along = if (which < 2) w else h          // 변을 따라가는 길이
        val across = if (which < 2) h else w         // 변에 수직인 길이
        val ts = DoubleArray(along); val ds = DoubleArray(along); val ok = BooleanArray(along)
        val band = (cap + 2).toInt()
        for (j in 0 until along) {
            var found = -1
            when (which) {
                0 -> { var y = 0; while (y <= min(band, h - 1)) { if (paper[y * w + j] != 0.toByte()) { found = y; break }; y++ } }
                1 -> { var y = h - 1; while (y >= max(0, h - 1 - band)) { if (paper[y * w + j] != 0.toByte()) { found = y; break }; y-- } }
                2 -> { var x = 0; while (x <= min(band, w - 1)) { if (paper[j * w + x] != 0.toByte()) { found = x; break }; x++ } }
                else -> { var x = w - 1; while (x >= max(0, w - 1 - band)) { if (paper[j * w + x] != 0.toByte()) { found = x; break }; x-- } }
            }
            ts[j] = j.toDouble() / max(1, along - 1)
            if (found < 0) {
                ds[j] = 0.0; ok[j] = false
            } else {
                ds[j] = when (which) {
                    0 -> found.toDouble()                       // 위: 종이가 아래에서 시작 (+)
                    1 -> found - (across - 1).toDouble()        // 아래: 종이가 안쪽에서 끝남 (-)
                    2 -> found.toDouble()                       // 왼쪽 (+)
                    else -> found - (across - 1).toDouble()     // 오른쪽 (-)
                }
                ok[j] = abs(ds[j]) <= cap
            }
        }
        val nOk = ok.count { it }
        val valid = nOk.toDouble() / along
        if (valid < MIN_VALID) return Side(false, DoubleArray(along), valid, "few_valid")
        // 3차 강건 곡선: 잔차가 큰 표본(말린 모서리, 그림자 오분할)은 MAD 로 잘라 낸다.
        var keep = ok.clone()
        var coef = DoubleArray(1)
        for (iter in 0 until 3) {
            coef = Lin.polyfit(ts, ds, 3, keep)
            val res = DoubleArray(along) { ds[it] - Lin.polyval(coef, ts[it]) }
            val keptRes = res.filterIndexed { i, _ -> keep[i] }.toDoubleArray()
            val med = Lin.median(keptRes)
            val mad = 1.4826 * Lin.median(keptRes.map { abs(it - med) }.toDoubleArray()) + 1e-6
            for (j in 0 until along) keep[j] = ok[j] && abs(res[j] - med) <= 3.0 * mad + 1.0
            if (keep.count { it } < 8) break
        }
        if (keep.count { it } < 8) return Side(false, DoubleArray(along), valid, "few_inliers")
        coef = Lin.polyfit(ts, ds, 3, keep)
        val curve = DoubleArray(along) { Lin.polyval(coef, ts[it]).coerceIn(-cap, cap) }
        // 곧은 선에서 벗어난 정도: 관측 구간에서 곡선과 그 1차 맞춤의 최대 차 (boundary.py 의 bend)
        val kt = ts.filterIndexed { i, _ -> keep[i] }
        val t0 = kt.min(); val t1 = kt.max()
        val to = DoubleArray(64) { t0 + (t1 - t0) * it / 63.0 }
        val co = DoubleArray(64) { Lin.polyval(coef, to[it]) }
        val lc = Lin.polyfit(to, co, 1, BooleanArray(64) { true })
        val bend = (0 until 64).maxOf { abs(co[it] - Lin.polyval(lc, to[it])) }
        return Side(true, curve, valid, "ok", bend)
    }

    /** wr: 펴진 영상, paper: 같은 크기의 종이 마스크(0/1). 편 영상과 지도(원본 좌표)를 돌려준다. */
    fun warp(wr: Mat, paper: ByteArray): Result {
        val h = wr.rows(); val w = wr.cols()
        if (paper.size != h * w) return Result(null, null, Info(false, "mask_size", 0.0, emptyList()))
        val cap = MAX_OFFSET * min(h, w)
        val sides = arrayOf(side(paper, h, w, 0, cap), side(paper, h, w, 1, cap),
                            side(paper, h, w, 2, cap), side(paper, h, w, 3, cap))
        val names = arrayOf("top", "bottom", "left", "right")
        val used = names.filterIndexed { i, _ -> sides[i].used }
        if (used.isEmpty()) return Result(null, null, Info(false, "no_side", 0.0, used))
        val maxOff = sides.filter { it.used }.maxOf { s -> s.curve.maxOf { abs(it) } }
        val maxBend = sides.filter { it.used }.maxOf { it.bend } / min(h, w)
        if (maxBend < FLAT_BEND) return Result(null, null, Info(false, "flat_sides", maxOff, used, maxBend))
        // 관측되지 않은 변은 0 (그대로)
        val top = if (sides[0].used) sides[0].curve else DoubleArray(w)
        val bottom = if (sides[1].used) sides[1].curve else DoubleArray(w)
        val left = if (sides[2].used) sides[2].curve else DoubleArray(h)
        val right = if (sides[3].used) sides[3].curve else DoubleArray(h)
        val mx = FloatArray(h * w); val my = FloatArray(h * w)
        for (v in 0 until h) {
            val b = v.toDouble() / max(1, h - 1)
            val dl = left[v]; val dr = right[v]
            val row = v * w
            for (u in 0 until w) {
                val a = u.toDouble() / max(1, w - 1)
                mx[row + u] = (u + (1 - a) * dl + a * dr).toFloat()
                my[row + u] = (v + (1 - b) * top[u] + b * bottom[u]).toFloat()
            }
        }
        val maps = Pair(MatIO.f32(mx, h, w), MatIO.f32(my, h, w))
        val out = Mat()
        Imgproc.remap(wr, out, maps.first, maps.second, Geo.IMAGE_INTERP,
                      org.opencv.core.Core.BORDER_CONSTANT, Scalar(255.0, 255.0, 255.0))
        // 글줄이 오히려 더 휘면(경계 보정이 처짐을 키웠다) 버린다.
        val before = Dewarp.bow(Pre.scanBinarize(wr))
        val after = Dewarp.bow(Pre.scanBinarize(out))
        if (before != null && after != null && after > before + BOW_SLACK)
            return Result(null, null, Info(false, "bow_worse ${"%.2f".format(before)}->${"%.2f".format(after)}", maxOff, used, maxBend))
        return Result(out, maps, Info(true, "ok", maxOff, used, maxBend))
    }
}
