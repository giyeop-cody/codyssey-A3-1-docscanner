package com.codyssey.docscan

import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.imgcodecs.Imgcodecs
import java.io.File
import kotlin.math.abs
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** C++ 커널과 Kotlin 판이 같은 답을 내는지 (라이브러리가 없으면 건너뜀). 합성 장면은 MV_SCENES 가 있을 때만. */
class NativeParityTest {
    @BeforeTest fun load() { nu.pattern.OpenCV.loadLocally() }

    private fun <T> both(f: () -> T): Pair<T, T> {
        Native.enabled = false
        val k = f()
        Native.enabled = true
        return Pair(k, f())
    }

    private fun maxDiff(a: Mat, b: Mat): Double {
        val d = Mat(); Core.absdiff(a, b, d); return Core.minMaxLoc(d).maxVal
    }

    @Test fun kernels() {
        if (!Native.loaded) { println("native library not loaded: skipped"); return }
        // 2차원 곡면: 휜 줄 12 개
        val lines = (0 until 12).map { j ->
            val xs = DoubleArray(60) { 20.0 + it * 10 }
            Dewarp.Line(xs, DoubleArray(60) { 80.0 + j * 70 + 0.00004 * (xs[it] - 300) * (xs[it] - 300) * (1 + 0.1 * j) + (it % 3) * 0.3 })
        }
        val (fk, fn) = both { Dewarp.fitSurfaceCv(lines, 640.0, 960.0)!! }
        assertEquals(fk.P, fn.P); assertEquals(fk.Q, fn.Q)
        assertEquals(fk.cvErr, fn.cvErr, 1e-9)
        for (i in fk.c.indices) assertEquals(fk.c[i], fn.c[i], 1e-7 * (1 + abs(fk.c[i])))
    }

    @Test fun scenes() {
        if (!Native.loaded) return
        val root = System.getenv("MV_SCENES")?.let { File(it) } ?: return
        for (d in root.listFiles()!!.filter { it.isDirectory }.sorted()) {
            val meta = File(d, "meta.txt").readLines()
            val (ref, oh) = meta[0].split(" ").map { it.toInt() }
            val qv = meta[1].split(" ").map { it.toDouble() }
            val quad = List(4) { P(qv[2 * it], qv[2 * it + 1]) }
            val frames = (0 until 5).map { Imgcodecs.imread(File(d, "f$it.png").path) }
            val warped = Imgcodecs.imread(File(d, "warped.png").path)
            val t = LongArray(4)
            val (k3, n3) = both {
                val t0 = System.nanoTime(); val r = MultiView.dewarp(frames, ref, quad, outHeight = oh)
                t[if (Native.enabled) 1 else 0] = (System.nanoTime() - t0) / 1_000_000; r
            }
            val (k2, n2) = both {
                val t0 = System.nanoTime(); val r = Dewarp.dewarp(warped)
                t[if (Native.enabled) 3 else 2] = (System.nanoTime() - t0) / 1_000_000; r
            }
            assertEquals(k3.ok, n3.ok, d.name); assertEquals(k3.reason, n3.reason, d.name)
            assertEquals(k2.third.accepted, n2.third.accepted, d.name)
            assertEquals(k2.third.model?.toList(), n2.third.model?.toList(), d.name)
            val m3 = if (k3.maps != null && n3.maps != null) maxDiff(k3.maps!!.first, n3.maps!!.first) else 0.0
            val m2 = if (k2.second != null && n2.second != null) maxDiff(k2.second!!.second, n2.second!!.second) else 0.0
            println("${d.name}: L3 ${n3.reason} rms K ${"%.5f".format(k3.info["ba_rms"] ?: 0.0)} N ${"%.5f".format(n3.info["ba_rms"] ?: 0.0)} map diff ${"%.4f".format(m3)} px, ${t[0]} -> ${t[1]} ms | L2 ${n2.third.reason} map diff ${"%.4f".format(m2)} px, ${t[2]} -> ${t[3]} ms")
            assertTrue(m3 < 0.05 && m2 < 0.05, "map diff L3 $m3 L2 $m2")
        }
    }
}
