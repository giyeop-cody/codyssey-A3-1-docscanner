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
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/**
 * (11차) 색 손실 방지: 종이만 흰색으로 정규화하고 칠해진 면(회색 표 칸·그라데이션·옅은 색 인쇄물)은 보존한다.
 *
 * 반사율 r = I / S 에서 조명 S 를 추정할 때 넓은 면의 농담을 조명으로 삼키면 r ≈ 1 이 되어 면이 하얗게 날아간다.
 * 면과 조명은 경계의 날카로움으로 가른다: 인쇄된 면은 날카로운 경계로 닫혀 있고, 그림자·구김은 열려 있거나 무르다.
 *
 * (12차) 표 줄 안의 그림자진 종이가 면으로 오인되어 얼룩이 생기는 것을 막는다. 면 후보 덩어리마다 따로 심사한다:
 *   - 조명 추정(큰 닫힘)에도 남는가 (글자 획은 사라진다),
 *   - 색이 있거나, 바로 바깥의 조명을 빼면 종이보다 뚜렷이 어두운가 (그림자는 바깥도 함께 어둡다),
 *   - 화면 테두리에서 들어오지 않는가 (손·머리카락·책상), 둘레가 찾은 경계와 겹치는가 (그림자의 무른 경계).
 * 면 색은 면 바로 바깥의 조명을 안으로 퍼 준 것으로 빼서 구하므로 그림자 속의 면도 고른 색이 된다.
 *
 * docscan/enhance.py 의 fill_edges / fill_regions / separate_fills / fill_layer / _fill_comp 를 옮긴 것이며,
 * 0.25 배율의 작은 영상에서 돈다. 마스크는 ByteArray(0/1), 영상은 FloatArray(h*w*3, BGR 0..255) 다.
 */
object Fills {
    const val EDGE_STEP = 0.02
    const val EDGE_SHARP = 0.5
    const val EDGE_AXIS = 2.0
    const val EDGE_END = 0.02
    const val EDGE_LINE = 0.04
    const val EDGE_GAP = 5          // (24차) 곧은 경계 길이를 잴 때 이을 틈 (1/4 해상도 픽셀): 맞닿은 수직 경계에서 끊긴 자리
    const val FILL_DEPTH = 0.6
    const val FILL_EDGE = 0.4
    const val TONE_MIN = 0.03
    const val FILL_STROKE = 0.05   // fine 에는 어둡지만 조명 추정(bg) 에서 사라지는 덩어리는 글자 획이다
    const val FILL_STEP = 0.06     // 무색 면은 바로 바깥의 종이(그림자 포함)보다 이만큼 더 어두워야 한다
    const val FILL_CHROMA = 8.0    // 종이와의 Lab 색도(a, b) 거리가 이보다 크면 색이 있는 면이다
    const val FILL_FRAME = 0.1     // 면 둘레 중 화면 테두리에 닿은 비율이 이보다 크면 배경·손·머리카락이다
    const val FILL_HUE = 5.0      // 면과 같은 색으로 보는 Lab(a, b) 거리: 연한 면의 빠진 조각을 채운다
    const val FILL_INK = 0.15      // 조명을 뺀 뒤 종이보다 이만큼은 어두워야 글자 획이다

    private fun odd(k: Double): Int { val kk = max(3, k.toInt()); return if (kk % 2 == 1) kk else kk + 1 }
    private fun ones(h: Int, w: Int): Mat = Mat.ones(h, w, CvType.CV_8U)
    private fun rect(w: Int, h: Int) = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(w.toDouble(), h.toDouble()))
    private fun u8(m: ByteArray, sh: Int, sw: Int): Mat = MatIO.u8(m, sh, sw, 1)
    private fun f32(a: FloatArray, sh: Int, sw: Int, ch: Int = 1): Mat = MatIO.f32(a, sh, sw, ch)

    private fun union(a: ByteArray, b: ByteArray) = ByteArray(a.size) { if (a[it].toInt() != 0 || b[it].toInt() != 0) 1 else 0 }
    private fun intersect(a: ByteArray, b: ByteArray) = ByteArray(a.size) { if (a[it].toInt() != 0 && b[it].toInt() != 0) 1 else 0 }
    private fun count(m: ByteArray): Int { var c = 0; for (v in m) if (v.toInt() != 0) c++; return c }
    private fun min3(a: FloatArray, i: Int): Float = min(a[3 * i], min(a[3 * i + 1], a[3 * i + 2]))
    private fun medianWhere(v: FloatArray, m: ByteArray): Double {
        var c = 0
        for (i in m.indices) if (m[i].toInt() != 0) c++
        if (c == 0) return 0.0
        val vals = FloatArray(c)
        var j = 0
        for (i in m.indices) if (m[i].toInt() != 0) vals[j++] = v[i]
        return Stats.median(vals)
    }
    private fun dilate(m: ByteArray, sh: Int, sw: Int, ker: Mat): ByteArray {
        val d = Mat(); Imgproc.dilate(u8(m, sh, sw), d, ker); return MatIO.bytes(d)
    }
    private fun blur(a: FloatArray, sh: Int, sw: Int, ch: Int, sig: Double): FloatArray {
        val b = Mat(); Imgproc.GaussianBlur(f32(a, sh, sw, ch), b, Size(0.0, 0.0), sig); return MatIO.floats(b)
    }

    /** minArea 보다 작은 연결 성분만 지운다. 열림(opening) 과 달리 면의 가장자리 한 줄을 깎지 않는다. */
    private fun dropSpecks(m: ByteArray, sh: Int, sw: Int, minArea: Int): ByteArray {
        val lab = Mat(); val st = Mat(); val cen = Mat()
        val n = Imgproc.connectedComponentsWithStats(u8(m, sh, sw), lab, st, cen, 4, CvType.CV_32S)
        val out = ByteArray(sh * sw)
        if (n <= 1) return out
        val cc = IntArray(sh * sw); lab.get(0, 0, cc)
        val s = IntArray(n * 5); st.get(0, 0, s)
        val keep = BooleanArray(n) { it > 0 && s[5 * it + 4] >= minArea }
        for (i in out.indices) if (keep[cc[i]]) out[i] = 1
        return out
    }

    /** m 에 둘러싸인 안쪽(화면 테두리와 이어지지 않은 빈틈). 면 위의 글자 자리처럼 면에 완전히 닫힌 곳이다. */
    private fun holes(m: ByteArray, sh: Int, sw: Int): ByteArray {
        val ff = MatIO.u8(ByteArray(sh * sw) { if (m[it].toInt() == 0) 1 else 0 }, sh, sw)
        val pad = Mat.zeros(sh + 2, sw + 2, CvType.CV_8U)
        for ((x, y) in listOf(0 to 0, sw - 1 to 0, 0 to sh - 1, sw - 1 to sh - 1)) {
            if (ff.get(y, x)[0] == 1.0) Imgproc.floodFill(ff, pad, Point(x.toDouble(), y.toDouble()), Scalar(2.0))
        }
        val b = MatIO.bytes(ff)
        return ByteArray(sh * sw) { if (b[it] == 1.toByte()) 1 else 0 }
    }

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
        // (24차) T 자로 맞닿은 수직 경계(명도 단계 칸, 표의 세로 선)에서 끊긴 틈은 길이를 재기 전에 잇는다
        val sxD = Mat(); Imgproc.dilate(u8(sx, sh, sw), sxD, ones(1, 2))
        Imgproc.morphologyEx(sxD, sxD, Imgproc.MORPH_CLOSE, ones(EDGE_GAP, 1))
        val vxM = Mat(); Imgproc.morphologyEx(sxD, vxM, Imgproc.MORPH_OPEN, ones(nl, 1))
        val vxb = MatIO.bytes(vxM)
        val vx = ByteArray(n) { if (vxb[it].toInt() != 0 && sx[it].toInt() != 0) 1 else 0 }
        val syD = Mat(); Imgproc.dilate(u8(sy, sh, sw), syD, ones(2, 1))
        Imgproc.morphologyEx(syD, syD, Imgproc.MORPH_CLOSE, ones(1, EDGE_GAP))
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
     * 그림자만 남은 조명 S 가 된다.
     *
     * region (12차, 2차 적분): 면이라고 알아낸 곳. 그곳의 경계만 지우고(면이 아닌 곳의 기울기까지 지우면 조명이
     * 그림자를 따라가지 못해 종이가 회색으로 남는다) 닫혀 있지 않아도 면 안의 기울기는 조명이 아니다.
     */
    fun separate(bg: FloatArray, fine: ByteArray, sh: Int, sw: Int, k: Int,
                 edgePair: Pair<ByteArray, ByteArray>? = null, region: ByteArray? = null): Pair<FloatArray, Pair<ByteArray, ByteArray>> {
        val n = sh * sw
        val (vx, vy) = edgePair ?: edges(fine, sh, sw)
        val g = 2   // 닫힘이 모서리를 둥글린 만큼만 넓힌다. 커널 절반을 넓히면 페이지 대부분이 덮여 조명이 한 색으로 눌린다.
        var ex = dilate(vx, sh, sw, ones(g, 3))
        var ey = dilate(vy, sh, sw, ones(3, g))
        if (region != null) { ex = intersect(ex, region); ey = intersect(ey, region) }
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
        var inside = regions(vx, vy, sh, sw)
        if (region != null) inside = union(inside, region)
        val insideCnt = count(inside)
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

    /** 덩어리 하나를 심사하는 동안 쓰는 입력들 (docscan/enhance.py _fill_comp 의 ctx). */
    private class Ctx(val fine: FloatArray, val shade: FloatArray, val depthB: FloatArray, val depthI: FloatArray,
                      val chroma: FloatArray, val near: ByteArray, val frame: ByteArray, val cand: ByteArray,
                      val known: ByteArray?, val sh: Int, val sw: Int)

    /**
     * 면 후보 덩어리 하나를 검사해 (면 픽셀, 면 색, 사유) 를 돌려준다. 면이 아니면 빈 comp.
     *
     * 면의 조건 (12차):
     *   - 조명 추정(illum) 에도 남는다. 글자 획은 닫힘 커널보다 가늘어 illum 에서 사라진다.
     *   - 색이 있는 픽셀(Lab 색도) 이거나, 그 자리의 조명(면 바로 바깥의 조명을 안으로 퍼 준 것)보다 어둡다.
     *     그림자진 종이는 바깥도 함께 어두우므로 조명을 따라가고 여기서 걸러진다.
     *   - 화면 테두리에서 들어오지 않는다 (손·머리카락·옷·책상). 둘레가 찾은 '면의 경계'와 겹친다.
     * 면 색은 종이 = 1 인 반사율. 면 안의 조명은 바깥의 조명을 그대로 이어온 것으로 본다.
     */
    private fun comp(ctx: Ctx, compIn: ByteArray, label: String): Triple<ByteArray, FloatArray?, String> {
        val sh = ctx.sh; val sw = ctx.sw; val n = sh * sw
        var comp = compIn.copyOf()
        val empty = ByteArray(n)
        var m = count(comp)
        if (m < 20) return Triple(empty, null, "small")

        // 면이 화면 테두리를 따라 얇게 붙어 있으면 종이 밖의 배경(책상, 다른 종이)이다. 닫힌 면은 아무리 커도 면이고
        // 그림자진 여백과 이어져 테두리에 닿을 수도 있으므로, 크기가 아니라 '안쪽으로 얼마나 들어왔는가'로 거른다.
        // (12차) 테두리에 닿지 않은 면(펴진 페이지의 가장자리에 있는 색 띠·표)은 안쪽 15% 바깥이라도 면이다.
        val iy = (0.15 * sh).toInt(); val ix = (0.15 * sw).toInt()
        var inner = 0
        for (y in 0 until sh) {
            val row = y * sw
            val inY = y >= iy && y < sh - iy
            for (x in 0 until sw) if (comp[row + x].toInt() != 0 && inY && x >= ix && x < sw - ix) inner++
        }
        if (inner <= 0.2 * m) {
            val touch = intersect(dilate(comp, sh, sw, ones(5, 5)), ctx.frame)
            if (count(touch) > 0) return Triple(empty, null, "border")
        }
        // 글자 획(제목의 굵은 글자)은 종이보다 어두운 색 덩어리지만 조명 추정에서 사라진다. 면은 남는다.
        val stroke = FloatArray(n) { ctx.depthB[it] - ctx.depthI[it] }

        // 면 안의 조명: 면 바로 바깥(경계의 평평한 띠를 넘어선 4~7px 바깥)의 조명을 안으로 부드럽게 퍼 준다.
        // 그림자가 면을 지나가도 면 색은 고르게 나온다.
        var xs0 = sw; var ys0 = sh; var xs1 = -1; var ys1 = -1
        for (i in 0 until n) if (comp[i].toInt() != 0) {
            val y = i / sw; val x = i % sw
            if (x < xs0) xs0 = x; if (x > xs1) xs1 = x; if (y < ys0) ys0 = y; if (y > ys1) ys1 = y
        }
        var ww = xs1 - xs0 + 1; var hh = ys1 - ys0 + 1
        val ringOut = dilate(comp, sh, sw, ones(15, 15))
        val ringIn = dilate(comp, sh, sw, ones(9, 9))
        val ring = ByteArray(n) { if (ringOut[it].toInt() != 0 && ringIn[it].toInt() == 0) 1 else 0 }
        val ringCnt = count(ring)
        if (ringCnt < 4) return Triple(empty, null, "isolated")
        val ringF = FloatArray(n) { if (ring[it].toInt() != 0) 1f else 0f }
        val mr = blur(ringF, sh, sw, 1, 2.0)
        val sOut = FloatArray(n * 3)
        for (c in 0 until 3) {
            val num = FloatArray(n) { ctx.shade[3 * it + c] * ringF[it] }
            val nb = blur(num, sh, sw, 1, 2.0)
            for (i in 0 until n) sOut[3 * i + c] = if (mr[i] > 0.05f) nb[i] / max(mr[i], 1e-6f) else 0f
        }
        val ringVals = FloatArray(ringCnt * 3)
        run {
            var j = 0
            for (i in 0 until n) if (ring[i].toInt() != 0) for (c in 0 until 3) ringVals[j++] = sOut[3 * i + c]
        }
        val fallback = FloatArray(3) { c -> Stats.median(FloatArray(ringCnt) { ringVals[3 * it + c] }).toFloat() }
        // 바깥 조명을 안으로 퍼 줄 때는 가까운 고리가 있는 동안은 그것을 쓰고, 면의 한가운데처럼 고리가 멀어져
        // 분모가 작아진 곳만 더 넓은 창으로 받는다. 길쭉한 면의 가운데를 고리 전체의 중앙값으로 메우면 면의
        // 어두운 쪽(그림자 속)까지 밝은 쪽 조명으로 계산되어 면 색에 얼룩이 생긴다.
        val sigO = max(4.0, min(ww, hh) / 4.0)
        val sIn = FloatArray(n * 3)
        val have = ByteArray(n)
        var sig = sigO
        while (true) {
            val den = blur(ringF, sh, sw, 1, sig)
            val num = FloatArray(n * 3) { sOut[it] * ringF[it / 3] }
            val nb = blur(num, sh, sw, 3, sig)
            var all = true
            for (i in 0 until n) {
                val need = comp[i].toInt() != 0 && have[i].toInt() == 0
                if (need && !(den[i] > 0.02f)) all = false
                if (need && den[i] > 0.02f) {
                    for (c in 0 until 3) sIn[3 * i + c] = nb[3 * i + c] / max(den[i], 1e-6f)
                    have[i] = 1
                }
            }
            if (all || sig > max(sh, sw)) break
            sig *= 2
        }
        for (i in 0 until n) if (have[i].toInt() == 0) for (c in 0 until 3) sIn[3 * i + c] = fallback[c]
        val tin = FloatArray(n * 3) { ctx.fine[it] / max(sIn[it], 1f) }   // 그 자리의 조명을 빼면 면의 반사율
        val tinMin = FloatArray(n) { min3(tin, it) }

        // 1차에서 면으로 인정한 픽셀은 2차에서 다시 심사하지 않는다: 조명이 바뀌어 옅은 면이 문턱 아래로 떨어질 수 있다.
        val known = ctx.known
        val trusted = known != null && run {
            var c = 0
            for (i in 0 until n) if (comp[i].toInt() != 0 && known[i].toInt() != 0) c++
            c >= 0.5 * m
        }
        // 무색 덩어리는 경계를 사이에 두고 반사율이 떨어져야 면이다. 그림자의 어두운 부분은 경계 양옆이 거의 같다.
        val chromaMed = medianWhere(ctx.chroma, comp)
        if (chromaMed < FILL_CHROMA && !trusted) {
            val rMed = medianWhere(tinMin, ring); val mMed = medianWhere(tinMin, comp)
            if (ringCnt >= 4 && rMed - mMed < FILL_STEP) return Triple(empty, null, "flat")
        }
        // 픽셀별 문턱은 면의 보통 어두움에 맞춘다: 옅은 면(연회색 칸)은 조명 추정의 2% 오차에도 문턱을 넘지 못해
        // 구멍이 생기고, 진한 면 옆의 그림자는 여전히 걸린다.
        val stepMed = medianWhere(FloatArray(n) { 1f - tinMin[it] }, comp).toFloat()
        // 조명 추정에서 사라진 어두움은 그 자리의 조명보다 FILL_INK 만큼 어두울 때만 글자다. 그림자 속의 얇은 면은
        // 닫힘 커널에 지워져 글자처럼 보이지만 조명을 빼면 면의 밝기다.
        val ink = ByteArray(n) { if (stroke[it] > FILL_STROKE && 1f - tinMin[it] >= FILL_INK) 1 else 0 }
        val fillPx = ByteArray(n) { i ->
            val coloredPx = ctx.chroma[i] >= FILL_CHROMA || 1f - tinMin[i] >= min(FILL_STEP, 0.5 * stepMed)
            if (coloredPx && ink[i].toInt() == 0) 1 else 0
        }
        if (trusted) for (i in 0 until n) if (known[i].toInt() != 0 && comp[i].toInt() != 0) fillPx[i] = 1
        comp = dropSpecks(intersect(comp, fillPx), sh, sw, 4)
        if (count(comp) == 0) return Triple(comp, null, "shadow")
        // 글자 획을 뺀 뒤에도 덩어리가 글자(획)이면 면이 아니다. 색 띠 바로 위에 붙은 글자 줄과 한 조각이 되어도
        // 글자 픽셀은 이미 빠졌으므로 색 띠는 살아 남는다.
        if (medianWhere(stroke, comp) > FILL_STROKE) return Triple(empty, null, "stroke")
        xs0 = sw; ys0 = sh; xs1 = -1; ys1 = -1
        for (i in 0 until n) if (comp[i].toInt() != 0) {
            val y = i / sw; val x = i % sw
            if (x < xs0) xs0 = x; if (x > xs1) xs1 = x; if (y < ys0) ys0 = y; if (y > ys1) ys1 = y
        }
        ww = xs1 - xs0 + 1; hh = ys1 - ys0 + 1

        // 화면 테두리에서 들어온 것(손, 머리카락, 옷, 책상)은 종이에 인쇄된 면이 아니다.
        // 침식의 기본 테두리 처리는 화면 밖을 채운 것으로 보아 가장자리 줄을 깎지 않는다. 테두리에 닿았는지
        // 재려면 화면 밖을 비어 있는 것으로 보아야 한다.
        val er = Mat(); Imgproc.erode(u8(comp, sh, sw), er, ones(3, 3), Point(-1.0, -1.0), 1, Core.BORDER_CONSTANT, Scalar(0.0))
        val erb = MatIO.bytes(er)
        val perim = ByteArray(n) { if (comp[it].toInt() != 0 && erb[it].toInt() == 0) 1 else 0 }
        val perimCnt = count(perim)
        if (count(intersect(perim, ctx.frame)) > FILL_FRAME * perimCnt) return Triple(empty, null, "frame")
        // 얇고 곧은 색 띠(장식 줄)는 둘레가 모두 긴 변이라, 한쪽 가장자리 위에 글자가 붙어 경계를 못 찾으면 둘레의
        // 절반을 잃는다. 색이 있고 길게 이어진 띠는 경계 검사를 건너뛴다 (그림자는 무색이고 뭉툭하다).
        val thin = min(ww, hh) <= 5 && m >= 0.7 * ww * hh && chromaMed >= FILL_CHROMA
        if (!thin) {
            var nearCnt = 0
            for (i in 0 until n) if (perim[i].toInt() != 0 && ctx.near[i].toInt() != 0) nearCnt++
            if (perimCnt == 0 || nearCnt.toDouble() / perimCnt < FILL_EDGE) return Triple(empty, null, "edge")
        }
        // 경계를 못 찾은 쪽(머리줄 끝)으로 조명이 새면 덩어리가 삐져나온다: 맞닿은 경계들의 범위로 자른다.
        // 경계가 덩어리의 한쪽 모서리에만 있으면 그 상자로 자르면 면이 거의 사라지므로 절반 이상이 남을 때만 자른다.
        val x0 = max(0, xs0 - 3); val y0 = max(0, ys0 - 3)
        val x1 = min(sw, xs1 + 4); val y1 = min(sh, ys1 + 4)
        var exn0 = Int.MAX_VALUE; var eyn0 = Int.MAX_VALUE; var exn1 = -1; var eyn1 = -1
        for (y in y0 until y1) {
            val row = y * sw
            for (x in x0 until x1) if (ctx.near[row + x].toInt() != 0) {
                if (x < exn0) exn0 = x; if (x > exn1) exn1 = x
                if (y < eyn0) eyn0 = y; if (y > eyn1) eyn1 = y
            }
        }
        if (exn1 >= 0) {
            val box = ByteArray(n)
            for (y in eyn0..eyn1) for (x in exn0..exn1) box[y * sw + x] = 1
            val inBox = count(intersect(comp, box))
            if (inBox >= 0.5 * count(comp)) comp = intersect(comp, box)
        }
        val compCnt = count(comp)
        if (compCnt == 0) return Triple(comp, null, "box")
        m = compCnt

        // (11차) 면 색은 덩어리 안에서도 부드럽게 바뀐다(그라데이션, 음영 칸, 지도의 농담). 덩어리 안 정규화
        // 컨볼루션으로 글자를 걷어 내고 그 변화는 남긴다. 메운 구멍(글자 자리)은 색 계산에서는 뺀다.
        var mCol = intersect(comp, ByteArray(n) { if (ink[it].toInt() != 0) 0 else 1 })
        if (count(mCol) < 0.5 * m) mCol = comp
        val sigC = max(1.0, min(ww, hh) / 6.0)
        val mF = FloatArray(n) { if (mCol[it].toInt() != 0) 1f else 0f }
        val denC = blur(mF, sh, sw, 1, sigC)
        val cVal = FloatArray(n * 3)
        for (c in 0 until 3) {
            val num = FloatArray(n) { tin[3 * it + c] * mF[it] }
            val nb = blur(num, sh, sw, 1, sigC)
            for (i in 0 until n) cVal[3 * i + c] = if (denC[i] > 1e-3f) nb[i] / max(denC[i], 1e-6f) else 1f
        }
        // 번진 얼룩은 면보다 옅다: 국소 면 깊이(1 - c)의 FILL_DEPTH 이상 어두운 픽셀만 면으로 칠한다
        val depthC = FloatArray(n) { 1f - min3(cVal, it) }
        comp = dropSpecks(intersect(comp, ByteArray(n) {
            if (ctx.depthB[it] >= FILL_DEPTH * max(depthC[it], 1e-3f)) 1 else 0
        }), sh, sw, 4)
        // 면 위의 글자 주변(번진 가장자리)이나 면의 옅은 부분은 글자·얼룩으로 빠졌지만 면이다. 구멍과 홈을 메운다:
        // 후보 픽셀 중 면의 보통 어두움의 30% 는 되는 곳만. 가느다란 덩어리(글줄)는 메우면 글자가 면에 붙어
        // 사라지므로 안쪽에 여유가 있는 면만 메운다.
        if (count(comp) > 0) {
            val dt = Mat(); Imgproc.distanceTransform(u8(comp, sh, sw), dt, Cv.DIST_L2, 5)
            val dtf = MatIO.floats(dt)
            var dtMax = 0f
            for (v in dtf) if (v > dtMax) dtMax = v
            if (dtMax >= 3f) {
                // 면에 완전히 닫힌 빈틈(면 위의 글자)은 면으로 본다. 글자 자리를 비워 두면 2차 적분에서 조명이
                // 글자를 따라가 글자가 지워진다. 면보다 밝은 구멍(회색 상자의 흰 글자)은 면이 아니라 글자다.
                var deep = ByteArray(n) { if (1f - tinMin[it] >= 0.3 * stepMed) 1 else 0 }
                val lvl = medianWhere(tinMin, comp)
                deep = intersect(deep, ByteArray(n) { if (tinMin[it] <= lvl + 0.03) 1 else 0 })
                val holesDeep = intersect(holes(comp, sh, sw), deep)
                comp = union(comp, holesDeep)
                val cl = Mat(); Imgproc.morphologyEx(u8(comp, sh, sw), cl, Imgproc.MORPH_CLOSE, ones(11, 11))
                val clb = MatIO.bytes(cl)
                comp = intersect(intersect(ByteArray(n) { if (clb[it].toInt() != 0) 1 else 0 }, ctx.cand), deep)
            }
        }
        return Triple(comp, cVal, if (count(comp) > 0) "fill" else "shallow")
    }

    /**
     * 칠해진 면의 색 (종이 = 1). 면 후보 = 조명 보정 결과(t) 또는 종이 수준 대비 어두움(b)이 TONE_MIN 을 넘는 덩어리.
     *
     * 적분이 경계를 다 못 잡으면 그림자 일부가 면처럼 새어 나온다 (얼룩). 그래서 덩어리(조각)마다 comp 의 검사를
     * 통과한 픽셀만 면으로 칠하고, 색은 덩어리 안에서 부드럽게 따라간다(그라데이션 보존).
     * illum 은 큰 닫힘으로 만든 조명 추정 bg (글자 획이 사라진 밝기), known 은 1차에서 면으로 인정한 픽셀(2차용)이다.
     */
    fun layer(fine: FloatArray, shade: FloatArray, edges: ByteArray, sh: Int, sw: Int,
              illum: FloatArray, known: ByteArray? = null): FloatArray {
        val n = sh * sw
        val t = FloatArray(n * 3)
        val tb = FloatArray(n * 3)
        for (i in 0 until n) for (c in 0 until 3) t[3 * i + c] = (fine[3 * i + c] / max(shade[3 * i + c], 1f)).coerceIn(0f, 1f)
        // 조명 추정이 넓은 면의 농담을 조명으로 삼켜 t ≈ 1 이 되면 면이 후보조차 되지 못한다.
        // 종이 수준(밝은 90% 분위) 대비 어두운 곳을 따로 후보로 넣는다. 두 후보는 따로 돌린 뒤 합친다.
        val pl = FloatArray(3) { c -> Stats.percentile(FloatArray(n) { fine[3 * it + c] }, 90.0).toFloat() }
        for (i in 0 until n) for (c in 0 until 3) tb[3 * i + c] = (fine[3 * i + c] / max(pl[c], 1f)).coerceIn(0f, 1f)
        // 종이와의 색도. 조명 추정(illum) 쪽에는 글자 획이 사라지고 면만 남는다.
        val lab = Mat(); Imgproc.cvtColor(MatIO.u8(ByteArray(n * 3) { fine[it].toInt().coerceIn(0, 255).toByte() }, sh, sw, 3), lab, Imgproc.COLOR_BGR2Lab)
        val labB = MatIO.bytes(lab)
        val lvMed = Stats.percentileU8(ByteArray(n) { labB[3 * it] }, 50.0)
        val refA = Stats.percentileU8(ByteArray(n) { labB[3 * it + 1] }, 50.0, n) { labB[3 * it].u() >= lvMed }
        val refB = Stats.percentileU8(ByteArray(n) { labB[3 * it + 2] }, 50.0, n) { labB[3 * it].u() >= lvMed }
        val chroma = FloatArray(n) { hypot(labB[3 * it + 1].u() - refA, labB[3 * it + 2].u() - refB).toFloat() }
        val frame = ByteArray(n)
        for (x in 0 until sw) { frame[x] = 1; frame[(sh - 1) * sw + x] = 1; if (sh > 1) { frame[sw + x] = 1; frame[(sh - 2) * sw + x] = 1 } }
        for (y in 0 until sh) { frame[y * sw] = 1; frame[y * sw + sw - 1] = 1; if (sw > 1) { frame[y * sw + 1] = 1; frame[y * sw + sw - 2] = 1 } }
        val near = dilate(edges, sh, sw, ones(5, 5))
        val notNear = ByteArray(n) { if (near[it].toInt() != 0) 0 else 1 }
        val candT = ByteArray(n) { if (1f - min3(t, it) > TONE_MIN) 1 else 0 }
        val candB = ByteArray(n) { if (1f - min3(tb, it) > TONE_MIN) 1 else 0 }
        val ctx = Ctx(fine, shade,
                      FloatArray(n) { 1f - min3(tb, it) },
                      FloatArray(n) { i ->
                          1f - min((illum[3 * i] / max(pl[0], 1f)).coerceIn(0f, 1f),
                                   min((illum[3 * i + 1] / max(pl[1], 1f)).coerceIn(0f, 1f), (illum[3 * i + 2] / max(pl[2], 1f)).coerceIn(0f, 1f)))
                      },
                      chroma, near, frame, union(candT, candB), known, sh, sw)
        val out = FloatArray(n * 3) { 1f }
        val colored = ByteArray(n) { if (chroma[it] >= FILL_CHROMA) 1 else 0 }
        for ((cand, label) in listOf(candT to "t", candB to "b")) {
            // 남은 글자 얼룩(굵은 제목)을 떼어 낸다. 열림은 면 가장자리 2px 도 깎으므로 조각을 키울 때는 열림 전 후보로 채운다.
            val openM = Mat(); Imgproc.morphologyEx(u8(cand, sh, sw), openM, Imgproc.MORPH_OPEN, ones(5, 5))
            var core = MatIO.bytes(openM)
            // 얇고 긴 색 띠(장식 줄, 형광펜)는 5x5 열림에 지워진다. 색이 있고 한 줄로 길게 이어진 것만 살린다.
            var line = ByteArray(n)
            for (ker in listOf(rect(7, 1), rect(1, 7))) {
                val lm = Mat(); Imgproc.morphologyEx(u8(cand, sh, sw), lm, Imgproc.MORPH_OPEN, ker)
                val lb = MatIO.bytes(lm)
                line = union(line, ByteArray(n) { if (lb[it].toInt() != 0 && colored[it].toInt() != 0) 1 else 0 })
            }
            core = union(core, line)
            val labM = Mat(); val st = Mat(); val cen = Mat()
            val m = Imgproc.connectedComponentsWithStats(u8(core, sh, sw), labM, st, cen, 8, CvType.CV_32S)
            if (m <= 1) continue
            val cc = IntArray(n); labM.get(0, 0, cc)
            for (i in 1 until m) {
                val comp0 = ByteArray(n) { if (cc[it] == i) 1 else 0 }
                // 경계(과 그 주변 띠)에서 조각을 낸다. 조각은 경계 띠만큼 다시 키워 면 가장자리가 빠지지 않게 한다.
                val src = intersect(comp0, notNear)
                val lab2 = Mat(); val st2 = Mat(); val cen2 = Mat()
                val m2 = Imgproc.connectedComponentsWithStats(u8(src, sh, sw), lab2, st2, cen2, 8, CvType.CV_32S)
                val cc2 = IntArray(n); if (m2 > 1) lab2.get(0, 0, cc2)
                for (j in 1 until m2) {
                    val piece0 = ByteArray(n) { if (cc2[it] == j) 1 else 0 }
                    val piece = intersect(dilate(piece0, sh, sw, ones(7, 7)), cand)
                    val (res, cVal, _) = comp(ctx, piece, label)
                    if (cVal != null && count(res) > 0) {
                        for (p in 0 until n) if (res[p].toInt() != 0) for (c in 0 until 3)
                            out[3 * p + c] = min(out[3 * p + c], cVal[3 * p + c].coerceIn(0f, 1f))
                    }
                }
                // 얇은 색 띠는 띠 자체를 조각으로 한다: 바로 위에 붙은 글자 줄의 경계 근처로 제외되지 않게.
                val lab3 = Mat(); val st3 = Mat(); val cen3 = Mat()
                val m3 = Imgproc.connectedComponentsWithStats(u8(intersect(line, comp0), sh, sw), lab3, st3, cen3, 8, CvType.CV_32S)
                val cc3 = IntArray(n); if (m3 > 1) lab3.get(0, 0, cc3)
                for (j in 1 until m3) {
                    val piece0 = ByteArray(n) { if (cc3[it] == j) 1 else 0 }
                    val piece = intersect(dilate(piece0, sh, sw, ones(5, 5)), cand)
                    val (res, cVal, _) = comp(ctx, piece, label)
                    if (cVal != null && count(res) > 0) {
                        for (p in 0 until n) if (res[p].toInt() != 0) for (c in 0 until 3)
                            out[3 * p + c] = min(out[3 * p + c], cVal[3 * p + c].coerceIn(0f, 1f))
                    }
                }
            }
        }
        // (13차) 연한 면(민트 칸 따위)은 색도가 문턱 부근이라 일부 픽셀만 면으로 인정되고 나머지는 종이로 남는다.
        // 그러면 한 칸이 회색 조각으로 얼룩진다. 면과 같은 색도(a, b) 의 픽셀까지 면으로 보고 면 색을 넓혀 준다.
        // 종이는 색도가 거의 0 이라 딸려 들어가지 않고, 면보다 밝은 픽셀(회색 칸 안의 흰 글자)은 밝기로 가른다.
        val mask = FloatArray(n) { if (min3(out, it) < 1f - 1e-6f) 1f else 0f }
        if (mask.any { it > 0f }) {
            val sig = 0.012 * max(sh, sw)
            val den = blur(mask, sh, sw, 1, sig)
            val fabA = blur(FloatArray(n) { labB[3 * it + 1].u() * mask[it] }, sh, sw, 1, sig)
            val fabB = blur(FloatArray(n) { labB[3 * it + 2].u() * mask[it] }, sh, sw, 1, sig)
            val toneNear = blur(FloatArray(n * 3) { out[it] * mask[it / 3] }, sh, sw, 3, sig)
            val fillL = blur(FloatArray(n) { labB[3 * it].u() * mask[it] }, sh, sw, 1, sig)
            for (i in 0 until n) {
                if (mask[i] > 0.5f || den[i] <= 0.35f) continue
                val d = hypot((labB[3 * i + 1].u() - fabA[i] / max(den[i], 1e-3f)).toDouble(),
                              (labB[3 * i + 2].u() - fabB[i] / max(den[i], 1e-3f)).toDouble())
                val l = labB[3 * i].u().toFloat()
                if (d < FILL_HUE && l <= fillL[i] / max(den[i], 1e-3f) + 14f)
                    for (c in 0 until 3) out[3 * i + c] = min(out[3 * i + c], (toneNear[3 * i + c] / max(den[i], 1e-3f)).coerceIn(0f, 1f))
            }
        }
        return out
    }
}
