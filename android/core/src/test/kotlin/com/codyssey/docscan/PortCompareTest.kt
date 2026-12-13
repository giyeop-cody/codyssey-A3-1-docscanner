package com.codyssey.docscan

import org.opencv.core.Mat
import org.opencv.imgcodecs.Imgcodecs
import java.io.DataOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.test.BeforeTest
import kotlin.test.Test

/** Python 과 비교용: MV_SCENES 폴더의 합성 장면에 L2/L3 을 돌려 지도를 저장 (없으면 건너뜀). */
class PortCompareTest {
    @BeforeTest fun load() { nu.pattern.OpenCV.loadLocally() }

    private fun save(m: Mat, f: File) {
        val a = MatIO.floats(m)
        val bb = ByteBuffer.allocate(4 * (a.size + 2)).order(ByteOrder.LITTLE_ENDIAN)
        bb.putFloat(m.rows().toFloat()); bb.putFloat(m.cols().toFloat()); for (v in a) bb.putFloat(v)
        f.writeBytes(bb.array())
    }

    @Test fun scenes() {
        val root = System.getenv("MV_SCENES")?.let { File(it) } ?: return
        for (d in root.listFiles()!!.filter { it.isDirectory }.sorted()) {
            val meta = File(d, "meta.txt").readLines()
            val (ref, oh) = meta[0].split(" ").map { it.toInt() }
            val qv = meta[1].split(" ").map { it.toDouble() }
            val quad = List(4) { P(qv[2 * it], qv[2 * it + 1]) }
            val frames = (0 until 5).map { Imgcodecs.imread(File(d, "f$it.png").path) }
            var t0 = System.nanoTime()
            val r = MultiView.dewarp(frames, ref, quad, outHeight = oh)
            val t3 = (System.nanoTime() - t0) / 1e9
            File(d, "l3_info.txt").writeText("${r.ok} ${r.reason} ${"%.2f".format(t3)}s ${r.info}")
            r.maps?.let { save(it.first, File(d, "l3_mx.f32")); save(it.second, File(d, "l3_my.f32")) }
            t0 = System.nanoTime()
            val (_, maps, info) = Dewarp.dewarp(Imgcodecs.imread(File(d, "warped.png").path))
            val t2 = (System.nanoTime() - t0) / 1e9
            maps?.let { save(it.first, File(d, "l2_mx.f32")); save(it.second, File(d, "l2_my.f32")) }
            val base = Pipeline.scan(frames[ref], level = 3)
            val mv = Pipeline.scanMultiview(base, frames, ref, quad)
            r.out?.let { println("  bow3 direct ${Dewarp.bow(Pre.scanBinarize(it))} size ${it.cols()}x${it.rows()} lines ${Dewarp.textLines(Pre.scanBinarize(it)).size}") }
            println("${d.name}: pipeline L3 quad ${base.quad != null} -> level ${mv.level} accepted ${mv.mvAccepted} ${mv.multiview?.reason} bow3 ${base.bow} bow4 ${mv.bow} ${mv.timings}")
            println("${d.name}: L3 ${r.ok} ${r.reason} ${"%.2f".format(t3)}s ${r.info} | L2 ${info.accepted} ${info.reason} model ${info.model?.toList()} lines ${info.nLines} cv ${"%.3f".format(info.cvErr)} flat ${"%.3f".format(info.flatErr)} drop ${info.dropped} ${"%.2f".format(t2)}s")
        }
    }
}
