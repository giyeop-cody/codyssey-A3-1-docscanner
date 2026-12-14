package com.codyssey.docscan

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** (22·23차 이식) 콜라주 패널 분할(Multi.kt)과 표 칸 음영(Cells.kt). Python tests/test_core.py 의 같은 이름 테스트와 같은 장면. */
class PanelCellTest {
    @BeforeTest fun load() { nu.pattern.OpenCV.loadLocally() }

    private fun noise(h: Int, w: Int, lo: Double, hi: Double, seed: Long): Mat {
        val m = Mat(h, w, CvType.CV_8UC3)
        Core.setRNGSeed(seed.toInt())
        Core.randu(m, lo, hi)
        Imgproc.GaussianBlur(m, m, Size(9.0, 9.0), 0.0)
        return m
    }

    @Test fun splitsCollageSeamButNotTableLine() {
        val img = Mat(); Core.hconcat(listOf(noise(400, 300, 60.0, 120.0, 1), noise(400, 300, 140.0, 220.0, 2)), img)
        val boxes = Multi.splitPanels(img)
        assertEquals(2, boxes.size)
        assertTrue(abs(boxes[0].x1 - 300) <= 1, "seam at ${boxes[0].x1}")
        assertEquals(0, boxes[0].x0)                            // 흐린 사진 열은 여백이 아니다 (밝기 극단이 아님)
        val page = Mat(700, 500, CvType.CV_8UC3, Scalar(235.0, 235.0, 235.0))
        for (y in 60 until 640 step 40) Imgproc.putText(page, "scan text line", Point(40.0, y.toDouble()), 0, 0.8, Scalar(20.0, 20.0, 20.0), 2)
        Imgproc.line(page, Point(250.0, 0.0), Point(250.0, 699.0), Scalar(0.0, 0.0, 0.0), 2)
        assertEquals(1, Multi.splitPanels(page).size)
    }

    @Test fun trimsWhiteGutterBetweenPhotos() {
        // (23차) 사진 사이 10px 흰 여백: 이음선이 여백 한쪽에 잡혀도 패널에 여백이 남지 않아야 한다
        val gut = Mat(400, 10, CvType.CV_8UC3, Scalar(250.0, 250.0, 250.0))
        val img = Mat(); Core.hconcat(listOf(noise(400, 300, 60.0, 120.0, 3), gut, noise(400, 300, 140.0, 200.0, 4)), img)
        val boxes = Multi.splitPanels(img)
        assertEquals(2, boxes.size)
        for (b in boxes) {
            val sub = img.submat(b.y0, b.y1, b.x0, b.x1)
            for (x in intArrayOf(0, sub.cols() - 1)) {
                val mean = MatOfDouble(); val sd = MatOfDouble()
                val g = Mat(); Imgproc.cvtColor(sub.col(x), g, Imgproc.COLOR_BGR2GRAY)
                Core.meanStdDev(g, mean, sd)
                assertTrue(!(sd.toArray()[0] < 6 && mean.toArray()[0] > 225), "gutter column left in panel $b")
            }
        }
    }

    @Test fun tableCellsFindFaintCellUnderShadow() {
        // Python test_table_cells_recover_faint_cell_under_shadow: 옅은 회색 칸(반사율 0.93), 오른쪽으로 어두워지는 조명
        val h = 1400; val w = 1000
        val img = Mat(h, w, CvType.CV_8UC3, Scalar(245.0, 245.0, 245.0))
        Imgproc.rectangle(img, Point(100.0, 400.0), Point(399.0, 519.0), Scalar(228.0, 228.0, 228.0), -1)
        for (y in intArrayOf(400, 520, 640)) Imgproc.line(img, Point(100.0, y.toDouble()), Point(900.0, y.toDouble()), Scalar(30.0, 30.0, 30.0), 2)
        for (x in intArrayOf(100, 400, 900)) Imgproc.line(img, Point(x.toDouble(), 400.0), Point(x.toDouble(), 640.0), Scalar(30.0, 30.0, 30.0), 2)
        val px = MatIO.bytes(img)
        for (y in 0 until h) for (x in 0 until w) {
            val gain = 1 - 0.4 / (1 + kotlin.math.exp(-(x - 500) / 120.0))
            for (c in 0 until 3) { val i = 3 * (y * w + x) + c; px[i] = (px[i].u() * gain).toInt().coerceIn(0, 255).toByte() }
        }
        val res = Cells.tableCells(MatIO.u8(px, h, w, 3))
        val l = res.labels[460 * w + 250]
        assertTrue(l > 0, "faint cell not found")
        val col = res.colors[l - 1]
        assertTrue(col.average() in 0.88..0.98, "cell colour ${col.toList()}")
        val wl = res.labels[580 * w + 700]
        assertTrue(wl == 0 || res.colors[wl - 1].average() > 0.98)   // 흰 칸은 칠하지 않는다
    }

    @Test fun keepsGrayStepWedge() {
        // (24차) 명도 단계 띠 (wedge_eval 의 small_border_shadow 와 같은 장면): 검정 → 흰색 12단계가 모두 단계로 남는다
        val h = 1400; val w = 1000
        val steps = doubleArrayOf(0.04, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00)
        val refl = FloatArray(h * w) { 1f }
        val x0 = 300; val x1 = 700; val y0 = 520; val y1 = 570
        val edges = IntArray(steps.size + 1) { Math.round(x0 + (x1 - x0) * it / steps.size.toDouble()).toInt() }
        for (k in steps.indices) for (y in y0 until y1) for (x in edges[k] until edges[k + 1]) refl[y * w + x] = steps[k].toFloat()
        val m = Mat(h, w, CvType.CV_32F); m.put(0, 0, refl)
        for (e in edges) Imgproc.line(m, Point(e.toDouble(), y0.toDouble()), Point(e.toDouble(), (y1 - 1).toDouble()), Scalar(0.1), 2)
        Imgproc.rectangle(m, Point(x0.toDouble(), y0.toDouble()), Point((x1 - 1).toDouble(), (y1 - 1).toDouble()), Scalar(0.1), 2)
        for (y in intArrayOf(150, 250, 350, 800, 900, 1000)) Imgproc.putText(m, "The quick brown fox 2024", Point(80.0, y.toDouble()), 0, 1.0, Scalar(0.08), 2)
        m.get(0, 0, refl)
        val px = ByteArray(h * w * 3)
        for (y in 0 until h) for (x in 0 until w) {
            val lt = (0.62 + 0.38 * (0.5 * x / w + 0.5 * y / h)) * (1 - 0.35 * kotlin.math.exp(-(((x - 650) / 300.0).let { it * it } + ((y - 560) / 260.0).let { it * it })))
            for (c in 0 until 3) px[3 * (y * w + x) + c] = (255 * 0.93 * refl[y * w + x] * lt).toInt().coerceIn(0, 255).toByte()
        }
        val out = Enhance.enhance(MatIO.u8(px, h, w, 3), null, crop = false).clean
        val g = Mat(); Imgproc.cvtColor(out, g, Imgproc.COLOR_BGR2GRAY)
        val gb = MatIO.bytes(g)
        val vals = steps.indices.map { k ->
            val cx = (edges[k] + edges[k + 1]) / 2
            val v = IntArray(9) { gb[(545 + (it / 3 - 1) * 5) * w + cx + (it % 3 - 1) * 3].u() }.sorted()[4]
            v / 255.0
        }
        for (k in steps.indices) assertTrue(abs(vals[k] - steps[k]) < 0.06, "step ${steps[k]} -> ${vals[k]}  all $vals")
        for (k in 1 until steps.size) assertTrue(vals[k] > vals[k - 1] + 0.02, "steps merged: $vals")
    }

    @Test fun keepsFineBarsOpen() {
        // (25차) 흐린 사진의 촘촘한 막대 (mtf_eval): 1/4 해상도 면 찾기가 회색 면으로 보던 주기 6px 막대의 틈이 흰색으로,
        // 이진 결과의 막대 굵기가 그대로 남는다.
        val h = 600; val w = 800
        val refl = FloatArray(h * w) { 1f }
        val p = 6; val x0 = 300; val y0 = 200; val y1 = 380
        for (k in 0 until 16) for (y in y0 until y1) for (x in x0 + k * p until x0 + k * p + p / 2) refl[y * w + x] = 0.05f
        val m = Mat(h, w, CvType.CV_32F); m.put(0, 0, refl)
        for (y in intArrayOf(80, 130, 460, 510)) Imgproc.putText(m, "The quick brown fox 2024", Point(60.0, y.toDouble()), 0, 1.0, Scalar(0.05), 2)
        Imgproc.GaussianBlur(m, m, Size(0.0, 0.0), 1.0)
        m.get(0, 0, refl)
        val px = ByteArray(h * w * 3)
        for (i in 0 until h * w) for (c in 0 until 3) px[3 * i + c] = (225 * refl[i] * (1 - 0.2 * (i % w) / w)).toInt().coerceIn(0, 255).toByte()
        val r = Enhance.enhance(MatIO.u8(px, h, w, 3), null, crop = false)
        val g = Mat(); Imgproc.cvtColor(r.clean, g, Imgproc.COLOR_BGR2GRAY)
        val gb = MatIO.bytes(g); val bb = MatIO.bytes(r.binary)
        var gap = 0.0; var bar = 0.0; var bad = 0; var cnt = 0
        for (y in y0 + 20 until y1 - 20) for (k in 0 until 15) {
            bar += gb[y * w + x0 + k * p + 1].u(); gap += gb[y * w + x0 + k * p + 4].u()
            for (dx in 0 until p) {
                val dark = bb[y * w + x0 + k * p + dx].u() < 128
                if (dark != (dx < p / 2)) bad++
                cnt++
            }
        }
        val n = (y1 - y0 - 40) * 15.0
        assertTrue((gap - bar) / n / 255 > 0.9, "bar contrast ${(gap - bar) / n / 255}")
        assertTrue(bad.toDouble() / cnt < 0.05, "binary bar error ${bad.toDouble() / cnt}")
    }
}
