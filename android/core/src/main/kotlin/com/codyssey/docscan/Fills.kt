package com.codyssey.docscan

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/**
 * (11차) 색 손실 방지: 종이만 흰색으로 정규화하고 칠해진 면(회색 표 칸·그라데이션·옅은 색 인쇄물)은 보존한다.
 *
 * 반사율 r = I / S 에서 조명 S 를 추정할 때 넓은 면의 농담을 조명으로 삼키면 r ≈ 1 이 되어 면이 하얗게 날아간다.
 * 면과 조명은 경계의 날카로움으로 가른다: 인쇄된 면은 날카로운 경계로 닫혀 있고, 그림자·구김은 열려 있거나 무르다.
 *
 * docscan/enhance.py 의 fill_regions / separate_fills / fill_layer 를 옮긴 것이며, 0.25 배율의 작은 영상에서 돈다.
 */
object Fills {
    const val EDGE_STEP = 0.02
    const val EDGE_SHARP = 0.5
    const val EDGE_AXIS = 2.0
    const val EDGE_END = 0.02
    const val EDGE_LINE = 0.04
    const val FILL_DEPTH = 0.6
    const val FILL_EDGE = 0.4
    const val TONE_MIN = 0.03

    private fun odd(k: Double): Int { val kk = max(3, k.toInt()); return if (kk % 2 == 1) kk else kk + 1 }
    private fun ones(h: Int, w: Int): Mat = Mat.ones(h, w, CvType.CV_8U)
    private fun u8(m: ByteArray, sh: Int, sw: Int): Mat = MatIO.u8(m, sh, sw, 1)
    private fun f32(a: FloatArray, sh: Int, sw: Int, ch: Int = 1): Mat = MatIO.f32(a, sh, sw, ch)

    fun orPublic(a: ByteArray, b: ByteArray) = union(a, b)
    private fun union(a: ByteArray, b: ByteArray) = ByteArray(a.size) { if (a[it].toInt() != 0 || b[it].toInt() != 0) 1 else 0 }
    private fun intersect(a: ByteArray, b: ByteArray) = ByteArray(a.size) { if (a[it].toInt() != 0 && b[it].toInt() != 0) 1 else 0 }

    /** 인쇄된 면의 경계 (세로 vx, 가로 vy). fine 은 글자 획만 지운 작은 해상도 BGR 영상. */
    fun edges(fine: ByteArray, sh: Int, sw: Int): Pair<ByteArray, ByteArray> {
        val n = sh * sw
        val lg = FloatArray(n * 3) { ln((fine[it].u() + 1f).toDouble()).toFloat() }
        val lum = FloatArray(n) { (lg[3 * it] + lg[3 * it + 1] + lg[3 * it + 2]) / 3f }
        val ax = FloatArray(n)
        val ay = FloatArray(n)
        for (y in 0 until sh) {
            val row = y * sw
            for (x in 0 until sw - 1) {
                val i = 3 * (row + x)
                val j = i + 3
                ax[row + x] = max(abs(lg[j] - lg[i]), max(abs(lg[j + 1] - lg[i + 1]), abs(lg[j + 2] - lg[i + 2])))
            }
        }
        for (y in 0 until sh - 1) {
            val row = y * sw
            for (x in 0 until sw) {
                val i = 3 * (row + x)
                val j = i + 3 * sw
                ay[row + x] = max(abs(lg[j] - lg[i]), max(abs(lg[j + 1] - lg[i + 1]), abs(lg[j + 2] - lg[i + 2])))
            }
        }
        // 한 픽셀의 변화가 양옆(위아래) 4px 에 걸친 변화의 EDGE_SHARP 배 이상이어야 날카로운 경계다
        val R = 4
        for (y in 0 until sh) {
            val y0 = max(0, y - R); val y1 = min(sh - 1, y + R)
            for (x in 0 until sw) {
                val i = y * sw + x
                val x0 = max(0, x - R); val x1 = min(sw - 1, x + R)
                val sx = abs(lum[y * sw + x1] - lum[y * sw + x0])
                val sy = abs(lum[y1 * sw + x] - lum[y0 * sw + x])
                if (ax[i] < EDGE_SHARP * sx) ax[i] = 0f
                if (ay[i] < EDGE_SHARP * sy) ay[i] = 0f
            }
        }
        val axM = f32(ax, sh, sw); val mxM = Mat(); Imgproc.dilate(axM, mxM, ones(3, 3))
        val ayM = f32(ay, sh, sw); val myM = Mat(); Imgproc.dilate(ayM, myM, ones(3, 3))
        val mxf = MatIO.floats(mxM); val myf = MatIO.floats(myM)
        val sx = ByteArray(n) { if (ax[it] > EDGE_STEP && ax[it] > EDGE_AXIS * myf[it]) 1 else 0 }
        val sy = ByteArray(n) { if (ay[it] > EDGE_STEP && ay[it] > EDGE_AXIS * mxf[it]) 1 else 0 }
        val nl = odd(EDGE_LINE * max(sh, sw))
        val sxD = Mat(); Imgproc.dilate(u8(sx, sh, sw), sxD, ones(1, 2))
        val vxM = Mat(); Imgproc.morphologyEx(sxD, vxM, Imgproc.MORPH_OPEN, ones(nl, 1))
        val vxb = MatIO.bytes(vxM)
        val vx = ByteArray(n) { if (vxb[it].toInt() != 0 && sx[it].toInt() != 0) 1 else 0 }
        val syD = Mat(); Imgproc.dilate(u8(sy, sh, sw), syD, ones(2, 1))
        val vyM = Mat(); Imgproc.morphologyEx(syD, vyM, Imgproc.MORPH_OPEN, ones(1, nl))
        val vyb = MatIO.bytes(vyM)
        val vy = ByteArray(n) { if (vyb[it].toInt() != 0 && sy[it].toInt() != 0) 1 else 0 }
        return trimLong(vx, 0, sh, sw) to trimLong(vy, 1, sh, sw)
    }

    /** 화면 끝에서 끝까지 이어진 곧은 경계는 면이 아니라 날카로운 그림자나 종이 가장자리다. */
    private fun trimLong(v: ByteArray, axis: Int, sh: Int, sw: Int): ByteArray {
        val out = v.copyOf()
        val lab = Mat(); val st = Mat(); val cen = Mat()
        val m = Imgproc.connectedComponentsWithStats(u8(v, sh, sw), lab, st, cen, 8, CvType.CV_32S)
        if (m <= 1) return out
        val cc = IntArray(sh * sw); lab.get(0, 0, cc)
        val s = IntArray(m * 5); st.get(0, 0, s)
        val len = if (axis == 0) sh else sw
        val pad = EDGE_END * len
        val drop = BooleanArray(m)
        for (i in 1 until m) {
            val a = if (axis == 0) s[5 * i + 1] else s[5 * i]
            val b = if (axis == 0) a + s[5 * i + 3] else a + s[5 * i + 2]
            if (a <= pad && b >= len - pad) drop[i] = true
        }
        for (j in out.indices) if (drop[cc[j]]) out[j] = 0
        return out
    }

    /**
     * 면의 경계로 둘러싸인 안쪽. 경계를 둑으로 보고 화면 테두리에서 채운 바깥과 가른다.
     * 닫힌 안쪽은 조명이 아니라 '면'이므로 색을 그대로 보존해야 한다.
     */
    fun regions(vx: ByteArray, vy: ByteArray, sh: Int, sw: Int): ByteArray {
        val bar = union(vx, vy)
        val d = Mat(); Imgproc.dilate(u8(bar, sh, sw), d, ones(3, 3))
        // 열림(긴 커널)이 선 끝을 깎아 모서리가 1~3px 벌어진다. 작은 닫힘으로 모서리만 잇는다.
        val ck = max(5, odd(0.012 * max(sh, sw)))
        val c = Mat(); Imgproc.morphologyEx(d, c, Imgproc.MORPH_CLOSE, ones(ck, ck))
        val ff = c.clone()
        val mask = Mat.zeros(sh + 2, sw + 2, CvType.CV_8U)
        for ((x, y) in listOf(0 to 0, sw - 1 to 0, 0 to sh - 1, sw - 1 to sh - 1)) {
            if (ff.get(y, x)[0] == 0.0) Imgproc.floodFill(ff, mask, Point(x.toDouble(), y.toDouble()), Scalar(2.0))
        }
        val b = MatIO.bytes(ff)
        return ByteArray(sh * sw) { if (b[it].toInt() != 2) 1 else 0 }
    }

    /** 기울기장을 적분한다: 노이만 경계 조건의 푸아송 방정식을 DCT 로 푼다 (상수는 0). */
    private fun poisson(gx: FloatArray, gy: FloatArray, sh: Int, sw: Int): FloatArray {
        val n = sh * sw
        val div = gx.copyOf()
        for (y in 0 until sh) {
            val row = y * sw
            for (x in 1 until sw) div[row + x] -= gx[row + x - 1]
        }
        for (i in 0 until n) div[i] += gy[i]
        for (y in 1 until sh) {
            val row = y * sw
            for (x in 0 until sw) div[row + x] -= gy[row - sw + x]
        }
        val H = sh + (sh % 2); val W = sw + (sw % 2)
        val d = FloatArray(H * W)
        for (y in 0 until sh) {
            val row = y * W
            val src = y * sw
            for (x in 0 until sw) d[row + x] = div[src + x]
        }
        val dM = f32(d, H, W)
        val fM = Mat(); Core.dct(dM, fM)
        val fa = MatIO.floats(fM)
        for (y in 0 until H) for (x in 0 until W) {
            val i = y * W + x
            var den = (2 * cos(Math.PI * y / H) - 2) + (2 * cos(Math.PI * x / W) - 2)
            if (i == 0) den = 1.0
            fa[i] = (fa[i] / den).toFloat()
        }
        fa[0] = 0f
        val oM = Mat(); Core.idct(f32(fa, H, W), oM)
        val o = MatIO.floats(oM)
        return FloatArray(n) { o[(it / sw) * W + (it % sw)] }
    }

    /**
     * 조명 추정 bg (글자 없는 밝기) 를 조명 S 와 면의 경계 마스크로 나눈다.
     * bg 에는 그림자와 칠해진 면이 함께 남는다. log bg 의 기울기 중 '면의 경계'만 0 으로 지우고 다시 적분하면
     * 그림자만 남은 조명 S 가 된다. (S, (vx, vy))
     */
    fun separate(bg: FloatArray, fine: ByteArray, sh: Int, sw: Int, k: Int,
                 edgePair: Pair<ByteArray, ByteArray>? = null): Pair<FloatArray, Pair<ByteArray, ByteArray>> {
        val n = sh * sw
        val (vx, vy) = edgePair ?: edges(fine, sh, sw)
        val g = 2   // 닫힘이 모서리를 둥글린 만큼만 넓힌다. 커널 절반을 넓히면 페이지 대부분이 덮여 조명이 한 색으로 눌린다.
        val exM = Mat(); Imgproc.dilate(u8(vx, sh, sw), exM, ones(g, 3))
        val eyM = Mat(); Imgproc.dilate(u8(vy, sh, sw), eyM, ones(3, g))
        val ex = MatIO.bytes(exM); val ey = MatIO.bytes(eyM)
        val lg = FloatArray(n * 3) { ln((bg[it] + 1f).toDouble()).toFloat() }
        val gx = FloatArray(n * 3)
        val gy = FloatArray(n * 3)
        for (y in 0 until sh) {
            val row = 3 * y * sw
            for (x in 0 until sw - 1) {
                val i = row + 3 * x
                for (c in 0 until 3) gx[i + c] = lg[i + 3 + c] - lg[i + c]
            }
        }
        for (y in 0 until sh - 1) {
            val row = 3 * y * sw
            for (x in 0 until sw) {
                val i = row + 3 * x
                for (c in 0 until 3) gy[i + c] = lg[i + 3 * sw + c] - lg[i + c]
            }
        }
        // 닫힌 면의 안쪽은 조명이 아니다. 경계에서만 기울기를 지우면 안쪽의 기울기(그라데이션, 고른 회색)가
        // 조명 S 에 남아 r = I/S ≈ 1 이 되며 면이 하얗게 날아간다.
        val inside = regions(vx, vy, sh, sw)
        var insideCnt = 0
        for (i in 0 until n) if (inside[i].toInt() != 0) insideCnt++
        for (i in 0 until n) {
            val ins = insideCnt > 0 && inside[i].toInt() != 0
            if (ex[i].toInt() != 0 || ins) { gx[3 * i] = 0f; gx[3 * i + 1] = 0f; gx[3 * i + 2] = 0f }
            if (ey[i].toInt() != 0 || ins) { gy[3 * i] = 0f; gy[3 * i + 1] = 0f; gy[3 * i + 2] = 0f }
        }
        val S = FloatArray(n * 3)
        for (c in 0 until 3) {
            val gc = FloatArray(n) { gx[3 * it + c] }
            val hc = FloatArray(n) { gy[3 * it + c] }
            val p = poisson(gc, hc, sh, sw)
            for (i in 0 until n) S[3 * i + c] = p[i]
        }
        // 적분은 상수를 정하지 못한다. 면의 안쪽을 지웠으면 전체 중앙값이 면 색에 걸려 종이가 면 색으로 나온다.
        // 상수는 면 밖, 즉 종이 픽셀의 중앙값으로 맞춘다.
        val paperCnt = if (insideCnt > 0) n - insideCnt else n
        val usePaper = insideCnt > 0 && paperCnt >= 0.05 * n
        for (c in 0 until 3) {
            val vals = FloatArray(if (usePaper) paperCnt else n)
            var j = 0
            for (i in 0 until n) if (!usePaper || inside[i].toInt() == 0) { vals[j++] = lg[3 * i + c] - S[3 * i + c] }
            val add = Stats.median(vals).toFloat()
            for (i in 0 until n) S[3 * i + c] += add
        }
        for (i in S.indices) S[i] = (exp(S[i].toDouble()).toFloat() - 1f).coerceIn(1f, 255f)
        return S to (vx to vy)
    }

    /**
     * 칠해진 면의 색 (종이 = 1). 면 후보 = 조명 보정 결과가 종이보다 TONE_MIN 넘게 어두운 덩어리.
     * 둘레의 FILL_EDGE 이상이 찾은 '면의 경계'와 겹칠 때만 면으로 인정하고, 색은 덩어리 안에서 부드럽게 따라간다.
     */
    fun layer(fine: FloatArray, shade: FloatArray, edges: ByteArray, sh: Int, sw: Int): FloatArray {
        val n = sh * sw
        val t = FloatArray(n * 3)
        val tb = FloatArray(n * 3)
        for (i in 0 until n) for (c in 0 until 3) t[3 * i + c] = (fine[3 * i + c] / max(shade[3 * i + c], 1f)).coerceIn(0f, 1f)
        // 조명 추정이 넓은 면의 농담을 조명으로 삼켜 t ≈ 1 이 되면 면이 후보조차 되지 못한다.
        // 종이 수준(밝은 90% 분위) 대비 어두운 곳을 따로 후보로 넣는다.
        val pl = FloatArray(3) { c -> Stats.percentile(FloatArray(n) { fine[3 * it + c] }, 90.0).toFloat() }
        for (i in 0 until n) for (c in 0 until 3) tb[3 * i + c] = (fine[3 * i + c] / max(pl[c], 1f)).coerceIn(0f, 1f)
        val nearM = Mat(); Imgproc.dilate(u8(edges, sh, sw), nearM, ones(5, 5))
        val near = MatIO.bytes(nearM)
        val out = FloatArray(n * 3) { 1f }
        for (pass in 0 until 2) {
            val src = if (pass == 0) t else tb
            val cand = ByteArray(n) {
                val mn = min(src[3 * it], min(src[3 * it + 1], src[3 * it + 2]))
                if (1f - mn > TONE_MIN) 1 else 0
            }
            val openM = Mat(); Imgproc.morphologyEx(u8(cand, sh, sw), openM, Imgproc.MORPH_OPEN, ones(5, 5))
            val cm = MatIO.bytes(openM)
            val lab = Mat(); val st = Mat(); val cen = Mat()
            val m = Imgproc.connectedComponentsWithStats(u8(cm, sh, sw), lab, st, cen, 8, CvType.CV_32S)
            if (m <= 1) continue
            val cc = IntArray(n); lab.get(0, 0, cc)
            val s = IntArray(m * 5); st.get(0, 0, s)
            val iy = (0.15 * sh).toInt(); val ix = (0.15 * sw).toInt()
            for (i in 1 until m) {
                val area = s[5 * i + 4]
                if (area < 20) continue
                val x = s[5 * i]; val y = s[5 * i + 1]; val ww = s[5 * i + 2]; val hh = s[5 * i + 3]
                // 테두리를 따라 얇게 붙은 것은 종이 밖의 배경이다. 크기가 아니라 '안쪽으로 얼마나 들어왔는가'로 거른다.
                var inCnt = 0
                for (yy in y until y + hh) {
                    val row = yy * sw
                    for (xx in x until x + ww)
                        if (cc[row + xx] == i && yy >= iy && yy < sh - iy && xx >= ix && xx < sw - ix) inCnt++
                }
                if (inCnt <= 0.2 * area) continue
                var ringCnt = 0; var ringNear = 0
                for (yy in y until y + hh) {
                    val row = yy * sw
                    for (xx in x until x + ww) {
                        if (cc[row + xx] != i) continue
                        var boundary = false
                        for (dy in -1..1) {
                            for (dx in -1..1) {
                                if (dy == 0 && dx == 0) continue
                                val ny = yy + dy; val nx = xx + dx
                                if (ny < 0 || ny >= sh || nx < 0 || nx >= sw) continue
                                if (cc[ny * sw + nx] != i) boundary = true
                            }
                        }
                        if (boundary) { ringCnt++; if (near[row + xx].toInt() != 0) ringNear++ }
                    }
                }
                if (ringCnt > 0 && ringNear.toDouble() / ringCnt < FILL_EDGE) continue
                // 경계를 못 찾은 쪽으로 조명이 새면 덩어리가 삐져나온다: 맞닿은 경계들의 범위로 자른다
                val x0 = max(0, x - 3); val y0 = max(0, y - 3)
                val x1 = min(sw, x + ww + 3); val y1 = min(sh, y + hh + 3)
                var ex0 = Int.MAX_VALUE; var ey0 = Int.MAX_VALUE; var ex1 = -1; var ey1 = -1
                for (yy in y0 until y1) {
                    val row = yy * sw
                    for (xx in x0 until x1) if (edges[row + xx].toInt() != 0) {
                        if (xx < ex0) ex0 = xx; if (xx > ex1) ex1 = xx
                        if (yy < ey0) ey0 = yy; if (yy > ey1) ey1 = yy
                    }
                }
                if (ex1 < 0) continue
                // 면 색은 덩어리 안에서도 부드럽게 바뀐다(그라데이션·음영). 중앙값 하나로 눌러 칠하면 그 변화가 사라진다.
                val sig = max(1.0, min(ww, hh) / 6.0)
                val pad = (4 * sig + 2).toInt()
                val bx0 = max(0, x - pad); val by0 = max(0, y - pad)
                val bx1 = min(sw, x + ww + pad); val by1 = min(sh, y + hh + pad)
                val bw = bx1 - bx0; val bh = by1 - by0
                val mask = ByteArray(bw * bh)
                val sArr = FloatArray(bw * bh * 3)
                for (yy in 0 until bh) {
                    val row = (by0 + yy) * sw + bx0
                    for (xx in 0 until bw) {
                        val j = row + xx
                        if (cc[j] != i) continue
                        val gy = by0 + yy; val gx = bx0 + xx
                        if (gy < ey0 || gy > ey1 || gx < ex0 || gx > ex1) continue
                        mask[yy * bw + xx] = 1
                        sArr[3 * (yy * bw + xx)] = src[3 * j]
                        sArr[3 * (yy * bw + xx) + 1] = src[3 * j + 1]
                        sArr[3 * (yy * bw + xx) + 2] = src[3 * j + 2]
                    }
                }
                val numM = Mat(); Imgproc.GaussianBlur(f32(sArr, bh, bw, 3), numM, Size(0.0, 0.0), sig)
                val denM = Mat()
                Imgproc.GaussianBlur(f32(FloatArray(bw * bh) { mask[it].toFloat() }, bh, bw), denM, Size(0.0, 0.0), sig)
                val num = MatIO.floats(numM); val den = MatIO.floats(denM)
                val cVal = FloatArray(bw * bh * 3) {
                    if (den[it / 3] > 1e-3f) num[it] / max(den[it / 3], 1e-6f) else 1f
                }
                // 번진 얼룩은 면보다 옅다: 국소 면 깊이의 FILL_DEPTH 이상 어두운 픽셀만 면으로 칠한다
                val keepM = ByteArray(bw * bh) { i2 ->
                    if (mask[i2].toInt() == 0) 0 else {
                        val d = 1f - min(cVal[3 * i2], min(cVal[3 * i2 + 1], cVal[3 * i2 + 2]))
                        val j = (by0 + i2 / bw) * sw + bx0 + i2 % bw
                        val mn = min(src[3 * j], min(src[3 * j + 1], src[3 * j + 2]))
                        if (1f - mn >= FILL_DEPTH * max(d, 1e-3f)) 1 else 0
                    }
                }
                val kM = Mat(); Imgproc.morphologyEx(u8(keepM, bh, bw), kM, Imgproc.MORPH_OPEN, ones(3, 3))
                val kb = MatIO.bytes(kM)
                for (i2 in 0 until bw * bh) if (kb[i2].toInt() != 0) {
                    val j = (by0 + i2 / bw) * sw + bx0 + i2 % bw
                    for (c in 0 until 3) out[3 * j + c] = min(out[3 * j + c], cVal[3 * i2 + c])
                }
            }
        }
        return out
    }
}
