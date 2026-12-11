package com.codyssey.docscan

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import kotlin.math.hypot
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class CoreTest {
    @BeforeTest fun load() { nu.pattern.OpenCV.loadLocally() }

    private val truth = listOf(P(310.0, 180.0), P(1010.0, 240.0), P(960.0, 1180.0), P(250.0, 1120.0))

    /** 어두운 책상 위 흰 종이 + 글자 줄 (원근으로 기운 사각형). */
    private fun synthetic(): Mat {
        val img = Mat(1400, 1300, CvType.CV_8UC3, Scalar(60.0, 70.0, 90.0))
        Imgproc.fillPoly(img, listOf(MatOfPoint(*truth.map { Point(it.x, it.y) }.toTypedArray())), Scalar(235.0, 238.0, 240.0))
        for (k in 0 until 14) {
            val t = 0.12 + k * 0.055
            val a = truth[0] + (truth[3] - truth[0]) * t; val b = truth[1] + (truth[2] - truth[1]) * t
            Imgproc.line(img, Point(a.x + (b.x - a.x) * 0.1, a.y + (b.y - a.y) * 0.1),
                Point(a.x + (b.x - a.x) * 0.8, a.y + (b.y - a.y) * 0.8), Scalar(30.0, 30.0, 30.0), 4)
        }
        return img
    }

    @Test fun orderPoints() {
        val q = Geo.orderPoints(listOf(truth[2], truth[0], truth[3], truth[1]))
        assertEquals(truth, q)
    }

    @Test fun validate() {
        assertTrue(Geo.validateQuad(truth, 1400, 1300).first)
        val thin = listOf(P(0.0, 0.0), P(1000.0, 0.0), P(1000.0, 30.0), P(0.0, 30.0))
        assertEquals("area_small", Geo.validateQuad(thin, 1400, 1300).second)
    }

    @Test fun scanFindsPaper() {
        val r = Pipeline.scan(synthetic())
        val q = assertNotNull(r.quad)
        val err = q.indices.maxOf { hypot(q[it].x - truth[it].x, q[it].y - truth[it].y) }
        assertTrue(err < 3.0, "corner error $err px, stage ${r.detection.stage}")
        val clean = assertNotNull(r.clean)
        assertTrue(clean.rows() > 500 && clean.cols() > 400)
        val scan = assertNotNull(r.scan)
        assertTrue(org.opencv.core.Core.countNonZero(scan) > 0.5 * scan.total())   // 대부분 흰 종이
    }

    @Test fun level4Pipeline() {
        val r = Pipeline.scan(synthetic(), level = 4)
        assertEquals(4, r.level)
        val d = assertNotNull(r.dewarp)
        assertTrue(d.nLines >= 4, "lines ${d.nLines}")
        assertTrue(!d.accepted || (r.bow ?: 0.0) < 2.0)   // 곧은 줄: 펴지 않거나, 펴도 곧게
        assertNotNull(r.clean)
    }

    @Test fun lin() {
        val c = Lin.polyfit(doubleArrayOf(0.0, 1.0, 2.0, 3.0), doubleArrayOf(1.0, 3.0, 7.0, 13.0), 2)
        assertEquals(7.0, Lin.polyval(c, 2.0), 1e-9)
        assertEquals(2.5, Lin.median(doubleArrayOf(4.0, 1.0, 2.0, 3.0)), 1e-12)
        assertEquals(listOf(2, 0, 1), FoldPerm.perm(3)!!.toList())   // numpy default_rng(0).permutation(3)
    }
}
