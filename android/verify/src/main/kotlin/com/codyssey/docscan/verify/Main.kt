package com.codyssey.docscan.verify

import com.codyssey.docscan.MatIO
import com.codyssey.docscan.Pipeline
import org.opencv.imgcodecs.Imgcodecs
import java.io.File

/**
 * PC 검증: 이미지마다 Kotlin 파이프라인을 돌려 꼭짓점·단계·시간을 JSON 줄로 쓴다.
 *   gradle :verify:run --args="<출력 jsonl> <출력 폴더 또는 -> <이미지...>"
 * Python 쪽 기준값(experiments/android_parity.py)과 비교한다.
 */
fun main(args: Array<String>) {
    nu.pattern.OpenCV.loadLocally()
    if (args[0] == "--debug") { args.drop(1).forEach { Debug.run(it) }; return }
    // --parity: 후처리 비교용 (흐린 글씨 완화 끔, 펴진 영상·종이 마스크도 저장)
    val parity = args[0] == "--parity"
    val a = if (parity) args.drop(1) else args.toList()
    val outJson = File(a[0])
    val outDir = a[1].takeIf { it != "-" }?.let { File(it).apply { mkdirs() } }
    outJson.parentFile?.mkdirs()
    outJson.bufferedWriter().use { wr ->
        for (path in a.drop(2)) {
            val img = Imgcodecs.imread(path)
            val id = File(path).nameWithoutExtension
            val t0 = System.nanoTime()
            val r = Pipeline.scan(img, relaxFaint = !parity)
            val ms = (System.nanoTime() - t0) / 1_000_000
            val q = r.quad?.joinToString(",", "[", "]") { "[%.2f,%.2f]".format(it.x, it.y) } ?: "null"
            val tm = r.timings.entries.joinToString(",", "{", "}") { "\"${it.key}\":${it.value}" }
            wr.write("{\"id\":\"$id\",\"stage\":\"${r.detection.stage}\",\"valid\":${r.detection.valid}," +
                    "\"quality\":${"%.4f".format(r.detection.quality)},\"refined\":${r.refine?.refined ?: false}," +
                    "\"quad\":$q,\"ms\":$ms,\"timings\":$tm}\n")
            println("$id  ${r.detection.stage}  q=${"%.3f".format(r.detection.quality)}  ${ms}ms")
            if (outDir != null) {
                val ext = if (parity) "png" else "jpg"
                r.clean?.let { Imgcodecs.imwrite(File(outDir, "${id}_clean.$ext").path, it) }
                if (parity) {
                    r.warped?.let { Imgcodecs.imwrite(File(outDir, "${id}_warped.png").path, it) }
                    r.paperWarped?.let { pw -> Imgcodecs.imwrite(File(outDir, "${id}_paper.png").path,
                        MatIO.u8(ByteArray(pw.size) { if (pw[it].toInt() != 0) -1 else 0 }, r.warped!!.rows(), r.warped!!.cols())) }
                }
                r.scan?.let { Imgcodecs.imwrite(File(outDir, "${id}_scan.png").path, it) }
            }
        }
    }
}
