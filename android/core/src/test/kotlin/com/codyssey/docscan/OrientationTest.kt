package com.codyssey.docscan

import org.opencv.core.Mat
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * (15차) 문서 회전 추정: 결과가 항상 정방향이 되어야 한다.
 * 왼쪽이 맞춰져 있고 오른쪽이 들쭉날쭉한 글줄 페이지를 0/90/180/270 으로 돌려 가린다.
 */
class OrientationTest {
    @BeforeTest fun load() { nu.pattern.OpenCV.loadLocally() }

    /** 왼쪽 정렬(오른쪽 들쭉날쭉) 글줄 페이지의 이진 영상. */
    private fun page(h: Int = 300, w: Int = 400): Mat {
        val b = ByteArray(h * w) { 255.toByte() }
        for (j in 0 until 9) {
            val y = 30 + j * 28
            val x1 = 380 - j * 15
            for (x in 20 until x1) { b[y * w + x] = 0; b[(y + 1) * w + x] = 0 }
        }
        return MatIO.u8(b, h, w)
    }

    @Test fun uprightPageIsUpright() {
        assertEquals(0, Orientation.estimate(page()))
    }

    @Test fun upsideDownPageIsDetected() {
        assertEquals(180, Orientation.estimate(Orientation.rotate(page(), 180)))
    }

    @Test fun sidewaysPagesAreDetected() {
        assertEquals(90, Orientation.estimate(Orientation.rotate(page(), 270)))
        assertEquals(270, Orientation.estimate(Orientation.rotate(page(), 90)))
    }
}
