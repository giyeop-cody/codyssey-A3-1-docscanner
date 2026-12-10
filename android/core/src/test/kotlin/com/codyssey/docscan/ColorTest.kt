package com.codyssey.docscan

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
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
        println("DIAG grayCell borderFrac=${r.info.borderFrac}")
        assertTrue(mean in 175.0..230.0, "gray cell -> $mean")
        assertTrue(g[50 * w + 50].u() > 245, "paper must stay white")
        assertTrue(r.info.fillFrac > 0.05, "fill frac ${r.info.fillFrac}")
    }

    @Test fun pageWideTableKeepsGray() {
        Enhance.debug = true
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
        println("DIAG pageWide med=$med fillFrac=${r.info.fillFrac} borderFrac=${r.info.borderFrac} objectsFrac=${r.info.objectsFrac}")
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

    @Test fun diagFills() {
        val img = blank()
        fill(img, 100, 700, 100, 1000, 180, 180, 180)
        for (i in 0 until 4) {
            val y = 170 + i * 140
            Imgproc.line(img, Point(100.0, y.toDouble()), Point(1000.0, y.toDouble()), Scalar(60.0, 60.0, 60.0), 2)
        }
        val h = img.rows(); val w = img.cols()
        val small = Mat(); Imgproc.resize(img, small, Size((w * 0.25).toInt().toDouble(), (h * 0.25).toInt().toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        val sh = small.rows(); val sw = small.cols()
        var ks = max(3, (0.008 * max(sh, sw) * 1.5).toInt()); if (ks % 2 == 0) ks++
        val fineM = Mat(); Imgproc.morphologyEx(small, fineM, Imgproc.MORPH_CLOSE,
            Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(ks.toDouble(), ks.toDouble())))
        Imgproc.medianBlur(fineM, fineM, 3)
        val fine = MatIO.bytes(fineM)
        val (vx, vy) = Fills.edges(fine, sh, sw)
        var nvx = 0; var nvy = 0
        for (i in vx.indices) { if (vx[i].toInt() != 0) nvx++; if (vy[i].toInt() != 0) nvy++ }
        val inside = Fills.regions(vx, vy, sh, sw)
        var ins = 0
        for (i in inside.indices) if (inside[i].toInt() != 0) ins++
        var kb = max(3, (0.025 * max(sh, sw)).toInt()); if (kb % 2 == 0) kb++
        val bgM = Mat(); Imgproc.morphologyEx(small, bgM, Imgproc.MORPH_CLOSE,
            Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(kb.toDouble(), kb.toDouble())))
        var kb2 = max(3, kb / 2); if (kb2 % 2 == 0) kb2++
        Imgproc.medianBlur(bgM, bgM, kb2)
        val bgF = Mat(); bgM.convertTo(bgF, CvType.CV_32F)
        val (shade, _) = Fills.separate(MatIO.floats(bgF), fine, sh, sw, kb)
        val fineF = FloatArray(sh * sw * 3) { fine[it].u().toFloat() }
        var toneM = FloatArray(sh * sw * 3) { 1f }
        toneM = Fills.layer(fineF, shade, Fills.orPublic(vx, vy), sh, sw)
        val v = ArrayList<Float>()
        for (y in 0 until sh) for (x in 0 until sw) {
            val mn = minOf(toneM[3 * (y * sw + x)], toneM[3 * (y * sw + x) + 1], toneM[3 * (y * sw + x) + 2])
            v.add(mn)
        }
        println("DIAG sh=$sh sw=$sw edges vx=$nvx vy=$nvy inside=" + (100.0 * ins / (sh * sw)).toInt() + "% toneMin=" + Stats.percentile(v.toFloatArray(), 50.0))
    }
}
