package com.codyssey.docscan

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * 펴진 결과의 기본 후처리 (docscan/enhance.py 의 1단계 부분).
 * 조명(배경) 추정 -> 배경 띠·테두리 물체 지우기 -> 반사율 r = I / B (그림자 제거)
 * -> 글자/구김/노이즈 가르기 (히스테리시스) -> 대비 늘이기 -> 언샤프 -> 이진 스캔본 -> 여백 자르기.
 * (11차) 칠해진 면(회색 표 칸·그라데이션·옅은 색 인쇄물)은 조명이 아니라 면으로 보고 색을 보존한다 (Fills.kt).
 * (아직 없음: 검은 섬, 그림 위주 모드, 잡음·흐림 진단)
 */
object Enhance {
    const val INK_CORE = 0.55
    const val FAINT = 0.86
    const val CORE_REACH = 0.004
    const val BG_KERNEL = 0.025
    const val LARGE_KERNEL = 0.12
    const val PAPER_AB = 22.0
    const val BG_DIST = 22.0
    const val BG_BAND = 0.15
    const val SPECKLE = 0.0015
    const val SHARPEN = 0.6
    const val FAINT_TEXT = 0.015
    const val RELAX_CORE = 0.15
    const val RELAX_DEPTH = 0.5
    const val EDGE_GROW = 0.006
    const val CROP_MARGIN = 0.02
    const val THICK = 0.012
    const val STROKE = 0.008
    const val DEPTH = 0.22
    const val LOCAL_INK = 0.012
    const val CHROMA = 0.15
    const val PAPER_MIN = 0.3
    const val OBJ_CHROMA = 0.25
    const val OBJ_WHITE = 0.3
    const val OBJ_WIN = 0.02
    const val OBJ_MIN = 0.002
    const val OBJ_PAPER = 0.95
    const val DARK_FILL = 0.5
    private const val DIST_L2 = 2      // org.opencv.imgproc.Imgproc.DIST_L2 (openpnp 4.9.0 바인딩에 상수가 없다)

    var debug = false

    class Info {
        var borderFrac = 0.0
        var objectsFrac = 0.0
        var creaseFrac = 0.0
        var fillFrac = 0.0
        var speckles = 0
        var crop: IntArray? = null
        val notes = ArrayList<String>()
    }

    class Result(val clean: Mat, val binary: Mat, val info: Info)

    private fun kodd(k: Double): Int { val kk = max(3, k.toInt()); return if (kk % 2 == 1) kk else kk + 1 }

    /** (획 두께 px) 어두운 픽셀의 연결 성분마다 거리 변환 최댓값으로 잰다. 낮은 분위(15%)를 써서
     *  크기가 섞인 페이지에서 작은 글씨 쪽에 맞춘다. 잉크가 거의 없으면 0. */
    private fun strokeWidth(lum: FloatArray, border: ByteArray, h: Int, w: Int): Double {
        var cnt = 0
        val ink = ByteArray(h * w)
        for (i in 0 until h * w)
            if (border[i].toInt() == 0 && lum[i] < 0.5 * (INK_CORE + FAINT)) { ink[i] = 1; cnt++ }
        if (cnt < 64) return 0.0
        val src = MatIO.u8(ink, h, w)
        val dt = Mat(); Imgproc.distanceTransform(src, dt, DIST_L2, 5)
        val dtf = MatIO.floats(dt)
        val lab = Mat(); val st = Mat(); val cent = Mat()
        val n = Imgproc.connectedComponentsWithStats(src, lab, st, cent, 8, CvType.CV_32S)
        val lbl = IntArray(h * w); lab.get(0, 0, lbl)
        val sta = IntArray(n * 5); st.get(0, 0, sta)
        val widths = ArrayList<Float>()
        for (i in 1 until n) {
            val x = sta[i * 5]; val y = sta[i * 5 + 1]; val bw = sta[i * 5 + 2]; val bh = sta[i * 5 + 3]
            if (sta[i * 5 + 4] < 4) continue
            var mx = 0f
            for (yy in y until y + bh) {
                val row = yy * w
                for (xx in x until x + bw) if (lbl[row + xx] == i && dtf[row + xx] > mx) mx = dtf[row + xx]
            }
            widths.add(2f * mx)
        }
        return if (widths.isEmpty()) 0.0 else Stats.percentile(widths.toFloatArray(), 15.0)
    }

    /** 언샤프 마스크: 시그마와 세기를 획 두께에 맞춘다 (가는 획에 σ≈1 블러는 헤일로를 만든다). */
    private fun unsharp(img: Mat, L: Int, sw: Double, amount: Double): Mat {
        val sig = max(0.5, min(max(0.8, L / 2000.0), 0.55 * sw))
        val amt = amount * min(1.0, max(0.4, sw / 2.5))
        val blur = Mat(); Imgproc.GaussianBlur(img, blur, Size(0.0, 0.0), sig)
        val out = Mat(); Core.addWeighted(img, 1 + amt, blur, -amt, 0.0, out)
        return out
    }
    private fun ellipse(k: Int) = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(k.toDouble(), k.toDouble()))
    private fun sz(w: Int, h: Int) = Size(w.toDouble(), h.toDouble())

    /** 채널마다 '글자 없는 종이 밝기' (원래 크기). (bg uint8, 조명 shade float h*w*3, 면 색 tone u8 h*w*3) */
    fun estimateBackground(img: Mat, scale: Double = 0.25): Triple<Mat, FloatArray, ByteArray> {
        val h = img.rows(); val w = img.cols()
        val small = Mat(); Imgproc.resize(img, small, sz(max(8, (w * scale).toInt()), max(8, (h * scale).toInt())), 0.0, 0.0, Imgproc.INTER_AREA)
        val sh = small.rows(); val sw = small.cols()
        val k = kodd(BG_KERNEL * max(sh, sw))
        var bg = Mat(); Imgproc.morphologyEx(small, bg, Imgproc.MORPH_CLOSE, ellipse(k))
        Imgproc.medianBlur(bg, bg, kodd((k / 2).toDouble()))
        val k2 = kodd(LARGE_KERNEL * max(sh, sw))
        // 종이와 색도가 다른 곳(색 도형, 사진)의 조명은 주변 종이에서 정규화 컨볼루션으로 채운다.
        val labM = Mat(); Imgproc.cvtColor(bg, labM, Imgproc.COLOR_BGR2Lab)
        val lab = MatIO.bytes(labM)
        val n = sh * sw
        val Lv = ByteArray(n) { lab[3 * it] }
        val med = Stats.percentileU8(Lv, 50.0)
        val bright = { i: Int -> Lv[i].u() >= med }
        val ra = Stats.percentileU8(ByteArray(n) { lab[3 * it + 1] }, 50.0, n, bright)
        val rb = Stats.percentileU8(ByteArray(n) { lab[3 * it + 2] }, 50.0, n, bright)
        val paper = FloatArray(n) { if (hypot(lab[3 * it + 1].u() - ra, lab[3 * it + 2].u() - rb) < PAPER_AB) 1f else 0f }
        val pm = paper.average()
        if (pm > 0.2 && pm < 0.999) {
            val sig = k2 / 3.0
            val bgb = MatIO.bytes(bg)
            val num = FloatArray(n * 3) { bgb[it].u() * paper[it / 3] }
            val nb = Mat(); Imgproc.GaussianBlur(MatIO.f32(num, sh, sw, 3), nb, Size(0.0, 0.0), sig)
            val db = Mat(); Imgproc.GaussianBlur(MatIO.f32(paper, sh, sw, 1), db, Size(0.0, 0.0), sig)
            val nf = MatIO.floats(nb); val df = MatIO.floats(db)
            val out = ByteArray(n * 3) { i ->
                if (paper[i / 3] > 0) bgb[i] else {
                    val v = nf[i] / max(df[i / 3], 1e-3f)
                    (if (v <= 0f) 0 else if (v >= 255f) 255 else floor(v).toInt()).toByte()
                }
            }
            bg = MatIO.u8(out, sh, sw, 3)
        }
        val bgUp = Mat(); Imgproc.resize(bg, bgUp, sz(w, h), 0.0, 0.0, Imgproc.INTER_LINEAR)
        val bgF = Mat(); bg.convertTo(bgF, CvType.CV_32F)
        val shUp = Mat(); Imgproc.resize(bgF, shUp, sz(w, h), 0.0, 0.0, Imgproc.INTER_LINEAR)
        // (11차) 칠해진 면을 조명에서 떼어 낸다: 조명 S 와 면 색 tone 으로 나눈다.
        val bgS = MatIO.floats(bgF)
        val ks = kodd(STROKE * max(sh, sw) * 1.5)
        val fineM = Mat(); Imgproc.morphologyEx(small, fineM, Imgproc.MORPH_CLOSE, ellipse(ks))
        Imgproc.medianBlur(fineM, fineM, 3)
        val fine = MatIO.bytes(fineM)
        val fineF = FloatArray(sh * sw * 3) { fine[it].u().toFloat() }
        var (shadeS, ed) = Fills.separate(bgS, fine, sh, sw, k)
        var tone = Fills.layer(fineF, shadeS, union(ed.first, ed.second), sh, sw)
        // 면이 남은 곳의 경계만 다시 써서 조명을 한 번 더 정제한다
        var keep = ByteArray(sh * sw) { i -> if (min(tone[3 * i], min(tone[3 * i + 1], tone[3 * i + 2])) < 1f) 1 else 0 }
        val kd = Mat(); Imgproc.dilate(MatIO.u8(keep, sh, sw), kd, Mat.ones(7, 7, CvType.CV_8U))
        keep = MatIO.bytes(kd)
        val vx2 = ByteArray(sh * sw) { if (ed.first[it].toInt() != 0 && keep[it].toInt() != 0) 1 else 0 }
        val vy2 = ByteArray(sh * sw) { if (ed.second[it].toInt() != 0 && keep[it].toInt() != 0) 1 else 0 }
        val (shade2, _) = Fills.separate(bgS, fine, sh, sw, k, Pair(vx2, vy2))
        tone = Fills.layer(fineF, shade2, union(vx2, vy2), sh, sw)
        // 면 색은 메모리를 아끼려고 u8 (0..255 = 0..1) 로 원래 크기에 올린다
        if (debug) {
            var mn = 9f
            for (i in 0 until sh * sw) { val v = min(tone[3 * i], min(tone[3 * i + 1], tone[3 * i + 2])); if (v < mn) mn = v }
            var k1 = 0
            for (i in 0 until sh * sw) if (keep[i].toInt() != 0) k1++
            println("DIAG estBg toneMin=$mn keep=" + (100.0 * k1 / (sh * sw)).toInt() + "%")
        }
        val toneM = MatIO.f32(tone, sh, sw, 3)
        val tone8 = Mat(); toneM.convertTo(tone8, CvType.CV_8U, 255.0)
        val toneUp = Mat(); Imgproc.resize(tone8, toneUp, sz(w, h), 0.0, 0.0, Imgproc.INTER_LINEAR)
        return Triple(bgUp, MatIO.floats(shUp), MatIO.bytes(toneUp))
    }

    private fun union(a: ByteArray, b: ByteArray) = ByteArray(a.size) { if (a[it].toInt() != 0 || b[it].toInt() != 0) 1 else 0 }

    /** 테두리에 닿은 덩어리 (stats 로) 를 out 에 1 로 칠한다. keep(i, x,y,w,h,area) 가 true 인 것만. */
    private fun components(m: ByteArray, h: Int, w: Int, keep: (Int, Int, Int, Int, Int, Int, IntArray) -> Boolean): ByteArray {
        val lab = Mat(); val st = Mat(); val cen = Mat()
        val n = Imgproc.connectedComponentsWithStats(MatIO.u8(m, h, w), lab, st, cen, 8, CvType.CV_32S)
        val cc = IntArray(h * w); lab.get(0, 0, cc)
        val s = IntArray(n * 5); st.get(0, 0, s)
        val ok = BooleanArray(n)
        for (i in 1 until n) ok[i] = keep(i, s[5 * i], s[5 * i + 1], s[5 * i + 2], s[5 * i + 3], s[5 * i + 4], cc)
        return ByteArray(h * w) { if (ok[cc[it]]) 1 else 0 }
    }

    /** 펴진 좌표 종이 마스크 밖의, 화면 테두리에 닿은 덩어리 (가장자리 그늘선까지 grow 만큼 넓힘). */
    fun borderFromPaperMask(paper: ByteArray, h: Int, w: Int): ByteArray {
        val non = ByteArray(h * w) { if (paper[it].toInt() == 0) 1 else 0 }
        val out = components(non, h, w) { _, x, y, ww, hh, _, _ -> x == 0 || y == 0 || x + ww >= w || y + hh >= h }
        val k = kodd(EDGE_GROW * max(h, w))
        val d = Mat(); Imgproc.dilate(MatIO.u8(out, h, w), d, ellipse(k))
        return MatIO.bytes(d)
    }

    /** 종이 마스크가 없을 때: 조명 추정 bg 의 색이 종이 기준색과 먼, 테두리에 닿은 덩어리. */
    fun borderBackground(bg: Mat): ByteArray {
        val h = bg.rows(); val w = bg.cols()
        val labM = Mat(); Imgproc.cvtColor(bg, labM, Imgproc.COLOR_BGR2Lab)
        val lab = MatIO.bytes(labM)
        // (11차) 기준색은 화면 중앙이 아니라 '가장 밝은 큰 면', 즉 종이다. 표가 페이지 대부분을 덮으면 중앙이
        // 회색 면이 되고, 종이인 흰 여백이 기준과 달라 배경 띠로 몰린다. 그러면 면 전체가 배경에 닿은 것으로
        // 보여 지워진다. 밝은 쪽(종이)을 기준으로 잡으면 어두운 배경(책상)만 배경 띠로 남는다.
        val thr = Stats.percentileU8(ByteArray(h * w) { lab[3 * it] }, 70.0)
        val bright = { i: Int -> lab[3 * i].u() >= thr }
        val ref = DoubleArray(3) { c -> Stats.percentileU8(ByteArray(h * w) { lab[3 * it + c] }, 50.0, h * w, bright) }
        val m = ByteArray(h * w) {
            val dl = 0.35 * (lab[3 * it].u() - ref[0]); val da = lab[3 * it + 1].u() - ref[1]; val db = lab[3 * it + 2].u() - ref[2]
            if (sqrt(dl * dl + da * da + db * db) > BG_DIST) 1 else 0
        }
        val bh = (BG_BAND * h).toInt(); val bw = (BG_BAND * w).toInt()
        return components(m, h, w) { i, x, y, ww, hh, area, cc ->
            val touches = x == 0 || y == 0 || x + ww >= w || y + hh >= h
            if (!touches || area < 0.002 * h * w) false else {
                var deep = 0
                for (yy in max(y, bh) until min(y + hh, h - bh)) for (xx in max(x, bw) until min(x + ww, w - bw))
                    if (cc[yy * w + xx] == i) deep++
                deep <= 0.2 * area
            }
        }
    }

    /** 화면 테두리로 들어온 문서 아닌 물체 (상대 채도, 흰 바탕 비율). */
    fun borderObjects(img: Mat, r: FloatArray, paper: ByteArray?, scale: Double = 0.25): ByteArray {
        val h = img.rows(); val w = img.cols()
        val sw = max(8, (w * scale).toInt()); val sh = max(8, (h * scale).toInt())
        val imS = Mat(); Imgproc.resize(img, imS, sz(sw, sh), 0.0, 0.0, Imgproc.INTER_AREA)
        val rc = FloatArray(r.size) { r[it].coerceIn(0f, 1.2f) }
        val rsM = Mat(); Imgproc.resize(MatIO.f32(rc, h, w, 3), rsM, sz(sw, sh), 0.0, 0.0, Imgproc.INTER_AREA)
        val im = MatIO.bytes(imS); val rs = MatIO.floats(rsM)
        val n = sw * sh
        val k = kodd(OBJ_WIN * max(sw, sh))
        val rel = FloatArray(n) {
            val b = im[3 * it].u(); val g = im[3 * it + 1].u(); val rr = im[3 * it + 2].u()
            val mx = max(b, max(g, rr)); val mn = min(b, min(g, rr))
            if ((mx - mn).toFloat() / max(mx, 1) > OBJ_CHROMA) 1f else 0f
        }
        val white = FloatArray(n) { if ((rs[3 * it] + rs[3 * it + 1] + rs[3 * it + 2]) / 3 > 0.85f) 1f else 0f }
        fun boxBlur(a: FloatArray, kk: Int): FloatArray {
            val o = Mat(); Imgproc.blur(MatIO.f32(a, sh, sw), o, Size(kk.toDouble(), kk.toDouble())); return MatIO.floats(o)
        }
        val colB = boxBlur(rel, k); val texB = boxBlur(white, 2 * k + 1)
        val col = ByteArray(n) { if (colB[it] > 0.5f) 1 else 0 }
        val tex = ByteArray(n) { if (texB[it] < OBJ_WHITE) 1 else 0 }
        val ps: ByteArray? = paper?.let {
            val o = Mat(); Imgproc.resize(MatIO.u8(it, h, w), o, sz(sw, sh), 0.0, 0.0, Imgproc.INTER_NEAREST); MatIO.bytes(o)
        }
        val out = ByteArray(n)
        for ((m0, needOneSide) in listOf(col to true, tex to false)) {
            val mc = Mat(); Imgproc.morphologyEx(MatIO.u8(m0, sh, sw), mc, Imgproc.MORPH_CLOSE, Mat.ones(k, k, CvType.CV_8U))
            val sel = components(MatIO.bytes(mc), sh, sw) { i, x, y, ww, hh, area, cc ->
                if (area < OBJ_MIN * sw * sh) return@components false
                val l = x == 0; val t = y == 0; val rr = x + ww >= sw; val b = y + hh >= sh
                if (!(l || t || rr || b)) return@components false
                if (needOneSide && ((l && rr) || (t && b))) return@components false
                if (ps != null) {
                    var inP = 0
                    for (yy in y until y + hh) for (xx in x until x + ww) { val j = yy * sw + xx; if (cc[j] == i && ps[j].toInt() != 0) inP++ }
                    if (inP >= OBJ_PAPER * area) return@components false
                }
                true
            }
            for (j in 0 until n) if (sel[j].toInt() != 0) out[j] = 1
        }
        val d = Mat(); Imgproc.dilate(MatIO.u8(out, sh, sw), d, Mat.ones(3, 3, CvType.CV_8U))
        val up = Mat(); Imgproc.resize(d, up, sz(w, h), 0.0, 0.0, Imgproc.INTER_NEAREST)
        return MatIO.bytes(up)
    }

    /** (깨끗한 컬러, 이진 스캔본, 정보). paperMask: 펴진 좌표 종이 마스크 (0/1), 없으면 null. */
    fun enhance(img: Mat, paperMask0: ByteArray?, crop: Boolean = true, sharpen: Boolean = true,
                relaxFaint: Boolean = true): Result {
        val info = Info()
        val h = img.rows(); val w = img.cols(); val n = h * w
        val L = max(h, w)
        var paperMask = paperMask0
        if (paperMask != null) {
            val frac = paperMask.count { it.toInt() != 0 }.toDouble() / n
            if (frac < PAPER_MIN) { info.notes.add("paper mask ${"%.0f".format(frac * 100)}% < 30%: ignored"); paperMask = null }
        }
        val (bg, shade, tone) = estimateBackground(img)
        val border = if (paperMask != null) borderFromPaperMask(paperMask, h, w) else borderBackground(bg)
        // 그림자 제거: 반사율 r = I / B
        val px = MatIO.bytes(img)
        var r = FloatArray(n * 3) { px[it].u() / max(shade[it], 1f) }
        val obj = borderObjects(img, r, paperMask)
        info.objectsFrac = obj.count { it.toInt() != 0 }.toDouble() / n
        for (i in 0 until n) if (obj[i].toInt() != 0) border[i] = 1
        info.borderFrac = border.count { it.toInt() != 0 }.toDouble() / n
        // (11차) 칠해진 면: 면 색으로 한 번 더 나눠 글자만 가른 뒤, 마지막에 면 색을 다시 입힌다.
        // 종이만 흰색으로 정규화되고 회색 표 칸·그라데이션·옅은 색 인쇄물은 색을 그대로 남긴다.
        val isFill = BooleanArray(n) {
            border[it].toInt() == 0 &&
                min(tone[3 * it].u(), min(tone[3 * it + 1].u(), tone[3 * it + 2].u())) / 255f < 1f - Fills.TONE_MIN / 2
        }
        var anyFill = false
        for (i in 0 until n) if (isFill[i]) { anyFill = true; break }
        if (anyFill) {
            var anyBorder = false
            for (i in 0 until n) if (border[i].toInt() != 0) { anyBorder = true; break }
            if (anyBorder) {
                // 배경 띠에 둘레의 절반 이상이 닿은 면은 번진 것이므로 버린다
                val fillB = ByteArray(n) { if (isFill[it]) 1 else 0 }
                val lab = Mat(); val st = Mat(); val cen = Mat()
                val m = Imgproc.connectedComponentsWithStats(MatIO.u8(fillB, h, w), lab, st, cen, 8, CvType.CV_32S)
                val cc = IntArray(n); lab.get(0, 0, cc)
                val sa = IntArray(m * 5); st.get(0, 0, sa)
                val er = Mat(); Imgproc.erode(MatIO.u8(fillB, h, w), er, Mat.ones(3, 3, CvType.CV_8U))
                val eb = MatIO.bytes(er)
                val ring = ByteArray(n) { if (fillB[it].toInt() != 0 && eb[it].toInt() == 0) 1 else 0 }
                val nearB = Mat()
                Imgproc.dilate(MatIO.u8(ByteArray(n) { if (border[it].toInt() != 0) 1 else 0 }, h, w), nearB,
                    Mat.ones(5, 5, CvType.CV_8U))
                val nb = MatIO.bytes(nearB)
                for (i in 1 until m) {
                    val x = sa[5 * i]; val y = sa[5 * i + 1]; val ww = sa[5 * i + 2]; val hh = sa[5 * i + 3]
                    var rc = 0; var rn = 0
                    for (yy in y until y + hh) {
                        val row = yy * w
                        for (xx in x until x + ww) {
                            val j = row + xx
                            if (cc[j] == i && ring[j].toInt() != 0) { rc++; if (nb[j].toInt() != 0) rn++ }
                        }
                    }
                    if (rc > 0 && rn.toDouble() / rc > 0.5) for (j in 0 until n) if (cc[j] == i) isFill[j] = false
                }
            }
        }
        var fillCnt = 0
        for (i in 0 until n) if (isFill[i]) fillCnt++
        info.fillFrac = fillCnt.toDouble() / n
        // 이진 스캔본에서 '진한 면' 판정에 쓸 반사율 (면 색으로 나누기 전)
        val lumAbs = FloatArray(n) {
            0.114f * r[3 * it].coerceIn(0f, 1f) + 0.587f * r[3 * it + 1].coerceIn(0f, 1f) +
                0.299f * r[3 * it + 2].coerceIn(0f, 1f)
        }
        val r0 = r
        r = FloatArray(n * 3) { if (isFill[it / 3]) r0[it] / max(tone[it].u() / 255f, 0.05f) else r0[it] }
        r = FloatArray(n * 3) { r[it].coerceIn(0f, 1.2f) }
        val inkMid = 0.5 * (INK_CORE + FAINT)
        // lum = gray(uint8(r*255/1.2)) * 1.2/255
        val r8 = ByteArray(n * 3) { floor((r[it] * 255f / 1.2f).toDouble()).toInt().coerceIn(0, 255).toByte() }
        val g8 = Mat(); Imgproc.cvtColor(MatIO.u8(r8, h, w, 3), g8, Imgproc.COLOR_BGR2GRAY)
        val gb = MatIO.bytes(g8)
        val lum = FloatArray(n) { gb[it].u() * 1.2f / 255f }
        val lumM = MatIO.f32(lum, h, w)
        // (10차) 커널은 페이지 크기가 아니라 획 두께에 맞춘다: 작은 글씨(획 1~2px)에 긴 변 0.8% 닫힘과
        // 0.4% 씨앗 확장을 걸면 옆 글자·구멍이 붙어 더 알아보기 어려워진다.
        val sw0 = strokeWidth(lum, border, h, w)
        val sw = max(1.0, if (sw0 > 0) sw0 else STROKE * L)
        // 국소 깊이 (작은 닫힘 - 원래): 좁고 깊은 획 = 글자
        val sk = kodd(min(max(1.6 * sw, 3.0), STROKE * L))
        val cl = Mat(); Imgproc.morphologyEx(lumM, cl, Imgproc.MORPH_CLOSE, ellipse(sk))
        val clf = MatIO.floats(cl)
        val depth = FloatArray(n) { clf[it] - lum[it] }
        val faint = BooleanArray(n) { lum[it] < FAINT && border[it].toInt() == 0 }
        val tk = kodd(max(THICK * L, 2.5 * sw))
        val thM = Mat(); Imgproc.morphologyEx(MatIO.u8(ByteArray(n) { if (faint[it]) 1 else 0 }, h, w), thM, Imgproc.MORPH_OPEN, ellipse(tk))
        val thb = MatIO.bytes(thM)
        val thick = BooleanArray(n) { thb[it].toInt() != 0 }
        val colorful = BooleanArray(n) {
            val a = r[3 * it]; val b = r[3 * it + 1]; val c = r[3 * it + 2]
            max(a, max(b, c)) - min(a, min(b, c)) > CHROMA
        }
        var keep = BooleanArray(n)
        var core = ByteArray(n)
        for ((inkCore, deep) in listOf(INK_CORE to DEPTH, (INK_CORE + RELAX_CORE) to DEPTH * RELAX_DEPTH)) {
            val c0 = ByteArray(n) {
                if (border[it].toInt() == 0 && (lum[it] < inkCore || (depth[it] > deep && lum[it] < FAINT))) 1 else 0
            }
            val minA = (SPECKLE * L) * (SPECKLE * L)
            var nSmall = 0
            core = components(c0, h, w) { _, _, _, _, _, area, _ -> if (area < minA) { nSmall++; false } else true }
            info.speckles = nSmall
            val reach = kodd(min(max(1.6 * sw, 3.0), 2 * CORE_REACH * L + 1))
            val nearM = Mat(); Imgproc.dilate(MatIO.u8(core, h, w), nearM, ellipse(reach))
            val nb = MatIO.bytes(nearM)
            var crease = 0
            keep = BooleanArray(n) {
                val near = nb[it].toInt() != 0 || thick[it] || colorful[it]
                if (faint[it] && !near) crease++
                faint[it] && near
            }
            info.creaseFrac = crease.toDouble() / n
            if (info.creaseFrac <= FAINT_TEXT || !relaxFaint) break
            info.notes.add("faint text: ${"%.1f".format(info.creaseFrac * 100)}% faint pixels without seed -> relaxed seeds")
        }
        // 대비 늘이기: 전역 [INK_CORE*0.5, FAINT] -> [0,1], 글자는 국소 최솟값(획 중심)을 검정으로
        val lo = INK_CORE * 0.5; val hi = FAINT
        val lk = kodd(min(max(2.2 * sw, 3.0), LOCAL_INK * L))
        val er = Mat(); Imgproc.erode(lumM, er, ellipse(lk))
        Imgproc.GaussianBlur(er, er, Size(0.0, 0.0), lk / 2.0)
        val rmin = MatIO.floats(er)
        val out = ByteArray(n * 3)
        for (i in 0 until n) {
            if (!keep[i]) { out[3 * i] = -1; out[3 * i + 1] = -1; out[3 * i + 2] = -1; continue }
            val text = !(thick[i] || colorful[i])
            val loL = min(rmin[i].toDouble(), hi - 0.2)
            for (c in 0 until 3) {
                val v = r[3 * i + c].toDouble()
                var s = ((v - lo) / (hi - lo)).coerceIn(0.0, 1.0)
                if (text) s = min(s, ((v - loL) / (hi - loL)).coerceIn(0.0, 1.0))
                out[3 * i + c] = floor(s * 255).toInt().toByte()
            }
        }
        // 면 색을 다시 입힌다 (종이는 tone = 1 이라 그대로 흰색)
        for (i in 0 until n) if (isFill[i]) for (c in 0 until 3) {
            val v = out[3 * i + c].u() * (tone[3 * i + c].u() / 255f)
            out[3 * i + c] = v.roundToInt().coerceIn(0, 255).toByte()
        }
        var clean = MatIO.u8(out, h, w, 3)
        if (sharpen) clean = unsharp(clean, L, sw, SHARPEN)
        val bin = ByteArray(n) {
            val inkText = keep[it] && (lum[it] < inkMid || core[it].toInt() != 0)
            val inkFill = isFill[it] && lumAbs[it] < DARK_FILL
            if (inkText || inkFill) 0 else -1
        }
        var binary = MatIO.u8(bin, h, w)
        if (crop) {
            var x0 = w; var y0 = h; var x1 = -1; var y1 = -1
            for (i in 0 until n) if (bin[i].toInt() == 0) {
                val y = i / w; val x = i % w
                if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y
            }
            if (x1 >= 0) {
                val m = (CROP_MARGIN * L).toInt()
                val cx0 = max(0, x0 - m); val cx1 = min(w, x1 + 1 + m); val cy0 = max(0, y0 - m); val cy1 = min(h, y1 + 1 + m)
                if ((cx1 - cx0).toLong() * (cy1 - cy0) < 0.97 * h * w) {
                    val rect = Rect(cx0, cy0, cx1 - cx0, cy1 - cy0)
                    clean = Mat(clean, rect).clone(); binary = Mat(binary, rect).clone()
                    info.crop = intArrayOf(cx0, cy0, cx1, cy1)
                }
            }
        }
        return Result(clean, binary, info)
    }
}
