package com.codyssey.docscan

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.exp
import kotlin.math.max
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * (11차) 색 손실 회귀 테스트: 종이만 흰색으로 정규화하고, 회색 표 칸·그라데이션·옅은 색 인쇄물은 색을 남긴다.
 * Python tests/test_color.py 와 같은 사례다.
 */
class ColorTest {
    @BeforeTest fun load() { nu.pattern.OpenCV.loadLocally() }

    private fun blank(h: Int = 900, w: Int = 1100, v: Int = 250): Mat {
        val a = ByteArray(h * w * 3) { v.toByte() }
        return MatIO.u8(a, h, w, 3)
    }

    private fun fill(img: Mat, y0: Int, y1: Int, x0: Int, x1: Int, b: Int, g: Int, r: Int) {
        img.submat(Rect(x0, y0, x1 - x0, y1 - y0)).setTo(Scalar(b.toDouble(), g.toDouble(), r.toDouble()))
    }

    private fun gray(img: Mat): ByteArray {
        val g = Mat(); Imgproc.cvtColor(img, g, Imgproc.COLOR_BGR2GRAY)
        return MatIO.bytes(g)
    }

    private fun meanWhere(g: ByteArray, w: Int, y0: Int, y1: Int, x0: Int, x1: Int, minV: Int): Double {
        var sum = 0.0; var cnt = 0
        for (y in y0 until y1) for (x in x0 until x1) {
            val v = g[y * w + x].u()
            if (v > minV) { sum += v; cnt++ }
        }
        return if (cnt == 0) 0.0 else sum / cnt
    }

    private fun medianOf(g: ByteArray, w: Int, y0: Int, y1: Int, x0: Int, x1: Int): Double {
        val v = ArrayList<Float>()
        for (y in y0 until y1) for (x in x0 until x1) v.add(g[y * w + x].u().toFloat())
        return Stats.percentile(v.toFloatArray(), 50.0)
    }

    @Test fun grayCellKeepsGray() {
        val img = blank()
        fill(img, 150, 500, 150, 700, 200, 200, 200)
        Imgproc.putText(img, "Cell A1 123", Point(190.0, 250.0), Imgproc.FONT_HERSHEY_SIMPLEX, 1.0, Scalar(30.0, 30.0, 30.0), 2, Imgproc.LINE_AA)
        val r = Enhance.enhance(img, null, crop = false)
        val g = gray(r.clean)
        val w = r.clean.cols()
        val mean = meanWhere(g, w, 160, 490, 160, 690, 120)
        assertTrue(mean in 175.0..230.0, "gray cell -> $mean")
        assertTrue(g[50 * w + 50].u() > 245, "paper must stay white")
        assertTrue(r.info.fillFrac > 0.05, "fill frac ${r.info.fillFrac}")
    }

    @Test fun pageWideTableKeepsGray() {
        val img = blank()
        fill(img, 100, 700, 100, 1000, 180, 180, 180)
        for (i in 0 until 4) {
            val y = 170 + i * 140
            Imgproc.line(img, Point(100.0, y.toDouble()), Point(1000.0, y.toDouble()), Scalar(60.0, 60.0, 60.0), 2)
            Imgproc.putText(img, "row $i", Point(140.0, (y + 80).toDouble()), Imgproc.FONT_HERSHEY_SIMPLEX, 0.9,
                Scalar(90.0, 90.0, 90.0), 2, Imgproc.LINE_AA)
        }
        val r = Enhance.enhance(img, null, crop = false)
        val g = gray(r.clean)
        val med = medianOf(g, r.clean.cols(), 200, 650, 150, 950)
        assertTrue(med in 155.0..215.0, "page-wide gray table -> $med")
    }

    @Test fun smoothGradientIsNotFlattened() {
        val img = blank()
        for (y in 150 until 750) {
            val v = 250 - 100 * (y - 150) / 600
            img.row(y).colRange(150, 750).setTo(Scalar(v.toDouble(), v.toDouble(), v.toDouble()))
        }
        val r = Enhance.enhance(img, null, crop = false)
        val g = gray(r.clean)
        val w = r.clean.cols()
        val top = meanWhere(g, w, 150, 170, 400, 500, -1)
        val bottom = meanWhere(g, w, 730, 750, 400, 500, -1)
        assertTrue(top - bottom > 40, "gradient flattened: top $top bottom $bottom")
    }

    @Test fun gradientInsideCellIsKept() {
        val img = blank()
        for (y in 150 until 500) {
            val v = 240 - 60 * (y - 150) / 350
            img.row(y).colRange(150, 700).setTo(Scalar(v.toDouble(), v.toDouble(), v.toDouble()))
        }
        val r = Enhance.enhance(img, null, crop = false)
        val g = gray(r.clean)
        val w = r.clean.cols()
        val top = meanWhere(g, w, 150, 165, 400, 500, -1)
        val bottom = meanWhere(g, w, 485, 500, 400, 500, -1)
        assertTrue(top - bottom > 20, "cell gradient flattened: top $top bottom $bottom")
        assertTrue(bottom < 235, "dark end of the cell vanished: $bottom")
    }

    @Test fun paleColoredPrintIsKept() {
        val img = blank()
        Imgproc.putText(img, "PALE RED 0123", Point(120.0, 300.0), Imgproc.FONT_HERSHEY_SIMPLEX, 1.6,
            Scalar(170.0, 170.0, 235.0), 3, Imgproc.LINE_AA)   // BGR: 옅은 빨강
        val r = Enhance.enhance(img, null, crop = false)
        val c = MatIO.bytes(r.clean)
        val w = r.clean.cols()
        var maxChroma = 0
        for (y in 200 until 330) for (x in 110 until 800) {
            val i = 3 * (y * w + x)
            val mx = maxOf(c[i].u(), c[i + 1].u(), c[i + 2].u())
            val mn = minOf(c[i].u(), c[i + 1].u(), c[i + 2].u())
            if (mx - mn > maxChroma) maxChroma = mx - mn
        }
        assertTrue(maxChroma > 40, "pale colour vanished: chroma $maxChroma")
        val g = gray(r.clean)
        var minLum = 255
        for (y in 200 until 330) for (x in 110 until 800) { val v = g[y * w + x].u(); if (v < minLum) minLum = v }
        assertTrue(minLum < 235, "pale text is not distinguishable from paper")
    }

    @Test fun grayBodyTextStaysReadable() {
        val img = blank()
        Imgproc.putText(img, "Gray body text 0123456789", Point(80.0, 300.0), Imgproc.FONT_HERSHEY_SIMPLEX, 1.2,
            Scalar(185.0, 185.0, 185.0), 3, Imgproc.LINE_AA)
        val r = Enhance.enhance(img, null, crop = false)
        val g = gray(r.clean)
        val w = r.clean.cols()
        var minLum = 255
        for (y in 220 until 330) for (x in 70 until 900) { val v = g[y * w + x].u(); if (v < minLum) minLum = v }
        assertTrue(minLum < 140, "gray text vanished: min $minLum")
        val b = MatIO.bytes(r.binary)
        var ink = 0
        for (y in 220 until 330) for (x in 70 until 900) if (b[y * w + x].toInt() == 0) ink++
        assertTrue(ink > 0.01 * (110 * 830), "gray text missing from the binary scan: $ink px")
    }

    @Test fun shadedBoxWithWhiteTextKeepsBoth() {
        val img = blank()
        fill(img, 150, 400, 150, 700, 200, 200, 200)
        Imgproc.putText(img, "WHITE ON GRAY", Point(180.0, 290.0), Imgproc.FONT_HERSHEY_SIMPLEX, 1.2,
            Scalar(255.0, 255.0, 255.0), 3, Imgproc.LINE_AA)
        val r = Enhance.enhance(img, null, crop = false)
        val g = gray(r.clean)
        val med = medianOf(g, r.clean.cols(), 150, 400, 150, 700)
        assertTrue(med in 180.0..230.0, "gray box vanished: $med")
        val v = ArrayList<Float>()
        for (y in 150 until 400) for (x in 150 until 700) v.add(g[y * r.clean.cols() + x].u().toFloat())
        assertTrue(Stats.percentile(v.toFloatArray(), 99.0) > 240, "white text vanished")
    }

    /** 실사진(공부방 시간표) 의 구조: 굵은 색 제목, 민트 머리줄과 분홍 칸이 있는 표, 왼쪽에서 들어온 손 그림자. */
    private fun shadowedTablePage(): Mat {
        val img = blank(1000, 1200, 248)
        Imgproc.putText(img, "SUMMER CLASS", Point(250.0, 250.0), Imgproc.FONT_HERSHEY_SIMPLEX, 3.4,
            Scalar(200.0, 120.0, 40.0), 15, Imgproc.LINE_AA)
        for (i in 0 until 4) {   // ㅂ·ㅁ 같은 막힌 글자 (굵은 획의 사각형)
            val x = 130 + i * 70
            fill(img, 150, 240, x, x + 50, 200, 120, 40)
            fill(img, 168, 222, x + 14, x + 36, 248, 248, 248)
        }
        Imgproc.putText(img, " timetable 2026 ", Point(330.0, 330.0), Imgproc.FONT_HERSHEY_SIMPLEX, 1.1,
            Scalar(40.0, 40.0, 40.0), 2, Imgproc.LINE_AA)
        fill(img, 420, 500, 200, 1000, 225, 240, 238)   // 연한 민트 머리줄
        fill(img, 540, 640, 200, 1000, 215, 205, 240)   // 분홍 칸
        for (y in listOf(420, 500, 540, 640, 720, 800))
            Imgproc.line(img, Point(200.0, y.toDouble()), Point(1000.0, y.toDouble()), Scalar(60.0, 60.0, 60.0), 3)
        for (x in listOf(200, 600, 1000))
            Imgproc.line(img, Point(x.toDouble(), 420.0), Point(x.toDouble(), 800.0), Scalar(60.0, 60.0, 60.0), 3)
        Imgproc.putText(img, "season 07:00", Point(240.0, 600.0), Imgproc.FONT_HERSHEY_SIMPLEX, 1.0, Scalar(40.0, 20.0, 90.0), 2, Imgproc.LINE_AA)
        Imgproc.putText(img, "23:00", Point(700.0, 600.0), Imgproc.FONT_HERSHEY_SIMPLEX, 1.0, Scalar(40.0, 20.0, 90.0), 2, Imgproc.LINE_AA)
        for (y in listOf(690, 770, 870, 920))
            Imgproc.putText(img, "row text 11:00 - 22:00", Point(240.0, y.toDouble()), Imgproc.FONT_HERSHEY_SIMPLEX, 1.0,
                Scalar(30.0, 30.0, 30.0), 2, Imgproc.LINE_AA)
        val px = MatIO.bytes(img)
        val w = 1200
        for (y in 0 until 1000) for (x in 0 until w) {   // 왼쪽 가장자리에서 들어온 손
            val sh = exp(-(((x - 60) / 300.0) * ((x - 60) / 300.0) + ((y - 600) / 380.0) * ((y - 600) / 380.0)))
            val f = 1 - 0.5 * sh
            val i = 3 * (y * w + x)
            for (c in 0 until 3) px[i + c] = (px[i + c].u() * f).toInt().coerceIn(0, 255).toByte()
        }
        return MatIO.u8(px, 1000, w, 3)
    }

    /** (12차) 굵은 색 제목은 면이 아니다. 면으로 인정하면 조명이 글자를 삼켜 속이 비고 회색 테두리만 남는다. */
    @Test fun coloredTitleIsNotHollowedByFillDetection() {
        val img = shadowedTablePage()
        val r = Enhance.enhance(img, null, crop = false)
        val gIn = gray(img); val gOut = gray(r.clean)
        val w = img.cols()
        var inkIn = 0; var inkOut = 0; var mid = 0; var cnt = 0
        for (y in 120 until 260) for (x in 120 until 1150) {
            val a = gIn[y * w + x].u(); val b = gOut[y * w + x].u()
            if (a < 128) inkIn++
            if (b < 128) inkOut++
            if (b > 128 && b < 235) mid++
            cnt++
        }
        assertTrue(inkIn > 500, "title ink $inkIn")
        assertTrue(inkOut >= 0.9 * inkIn, "title erased: $inkOut / $inkIn")
        assertTrue(mid.toDouble() / cnt < 0.03, "gray/colour halo around the title: ${"%.3f".format(mid.toDouble() / cnt)}")
    }

    /** (12차) 손·머리카락 그림자는 표 줄 안의 종이를 어둡게 해도 면이 아니다. 얼룩 없이 흰 종이가 되고 분홍 칸은 분홍으로 남는다. */
    @Test fun handShadowOnTableAndMarginLeavesNoPatches() {
        val img = shadowedTablePage()
        val r = Enhance.enhance(img, null, crop = false)
        val gIn = gray(img); val gOut = gray(r.clean)
        val c = MatIO.bytes(r.clean)
        val w = img.cols()
        // 그림자가 든 표 안 흰 칸과 표 밖 여백: 글자 근처(15px)를 빼고는 흰 종이. 칠해진 두 줄은 제외.
        fun far(y: Int, x: Int): Boolean {
            val inTable = y in 400 until 820 && x in 180 until 1020
            val inMargin = y in 100 until 380 && x in 150 until 1100
            if (!inTable && !inMargin) return false
            if (y in 410 until 510 && x in 190 until 1010) return false
            if (y in 530 until 650 && x in 190 until 1010) return false
            for (dy in -7..7) for (dx in -7..7) {
                val yy = y + dy; val xx = x + dx
                if (yy < 0 || yy >= 1000 || xx < 0 || xx >= w) continue
                if (gIn[yy * w + xx].u() < 140) return false
            }
            return true
        }
        var leftSum = 0.0; var leftN = 0; var marginSum = 0.0; var marginN = 0
        for (y in 420 until 800) for (x in 205 until 590) if (far(y, x)) { leftSum += gOut[y * w + x].u(); leftN++ }
        for (y in 560 until 800) for (x in 20 until 195) if (far(y, x)) { marginSum += gOut[y * w + x].u(); marginN++ }
        val left = if (leftN > 0) leftSum / leftN else 0.0
        val margin = if (marginN > 0) marginSum / marginN else 0.0
        assertTrue(leftN > 0 && left > 240, "shadowed paper inside the table left gray patches: $left")
        assertTrue(marginN > 0 && margin > 240, "margin shadow remained: $margin")
        var bSum = 0.0; var rSum = 0.0; var pn = 0
        for (y in 560 until 630) for (x in 230 until 990) {
            val i = 3 * (y * w + x)
            if (minOf(c[i].u(), c[i + 1].u(), c[i + 2].u()) > 120) { bSum += c[i].u(); rSum += c[i + 2].u(); pn++ }
        }
        assertTrue(pn > 0 && rSum / pn - bSum / pn > 20, "pink cell lost its colour: B ${bSum / max(pn, 1)} R ${rSum / max(pn, 1)}")
        assertTrue(r.info.fillFrac > 0.05, "fill frac ${r.info.fillFrac}")
    }


    @Test fun enhanceKeepsInkOnTextPage() {
        // (15차) 채택 전 점검: 글자가 절반 이상 사라지면 후처리를 되돌려야 한다. 보통 페이지에서는 걸리지 않는다.
        val img = blank()
        for (i in 0 until 8) {
            Imgproc.putText(img, "Line $i alpha beta 12345", Point(120.0, (140 + i * 80).toDouble()),
                Imgproc.FONT_HERSHEY_SIMPLEX, 1.1, Scalar(25.0, 25.0, 25.0), 2, Imgproc.LINE_AA)
        }
        val r = Enhance.enhance(img, null, crop = false)
        assertTrue(!r.info.rejected, "rejected: ink ${r.info.inkIn}->${r.info.inkOut}")
        assertTrue(r.info.inkOut >= 0.5 * r.info.inkIn, "ink ${r.info.inkIn}->${r.info.inkOut}")
        assertTrue(r.clean.rows() == img.rows() && r.clean.cols() == img.cols())
    }
}
