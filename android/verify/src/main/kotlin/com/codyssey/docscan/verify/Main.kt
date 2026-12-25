package com.codyssey.docscan.verify

import com.codyssey.docscan.MatIO
import com.codyssey.docscan.Pipeline
import com.codyssey.docscan.Dewarp
import com.codyssey.docscan.Boundary
import com.codyssey.docscan.Enhance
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
    if (args[0] == "--enhance") { enhanceOnly(args.drop(1)); return }
    // --parity: 후처리 비교용 (흐린 글씨 완화 끔, 펴진 영상·종이 마스크도 저장)
    val parity = args[0] == "--parity"
    var a = if (parity) args.drop(1) else args.toList()
    // --flat-off: 35차 평평한 종이 규칙을 끈 비교 (단순 모델, 경계·외곽 평평 판정)
    if (a[0] == "--flat-off") { Dewarp.FLAT_LINEAR = false; Boundary.FLAT_BEND = 0.0; a = a.drop(1) }
    // --l4: 앱의 Level 4 (외곽 곡률 + 경계 보정 + 글줄 펴기)
    var level = 1
    if (a[0] == "--l4") { level = 4; a = a.drop(1) }
    val outJson = File(a[0])
    val outDir = a[1].takeIf { it != "-" }?.let { File(it).apply { mkdirs() } }
    outJson.parentFile?.mkdirs()
    outJson.bufferedWriter().use { wr ->
        for (path in a.drop(2)) {
            val img = Imgcodecs.imread(path)
            val id = File(path).nameWithoutExtension
            val t0 = System.nanoTime()
            val r = Pipeline.scan(img, level = level, relaxFaint = !parity)
            val ms = (System.nanoTime() - t0) / 1_000_000
            val q = r.quad?.joinToString(",", "[", "]") { "[%.2f,%.2f]".format(it.x, it.y) } ?: "null"
            val tm = r.timings.entries.joinToString(",", "{", "}") { "\"${it.key}\":${it.value}" }
            wr.write("{\"id\":\"$id\",\"stage\":\"${r.detection.stage}\",\"valid\":${r.detection.valid}," +
                    "\"quality\":${"%.4f".format(r.detection.quality)},\"refined\":${r.refine?.refined ?: false}," +
                    "\"quad\":$q,\"ms\":$ms,\"timings\":$tm," +
                    "\"dewarp\":\"${r.dewarp?.method ?: ""}:${r.dewarp?.accepted ?: false}\"," +
                    "\"lin_err\":${r.dewarp?.linErr ?: "null"},\"surf_err\":${r.dewarp?.surfErr ?: "null"}," +
                    "\"boundary\":\"${r.boundary?.reason ?: ""}\",\"bend\":${r.boundary?.maxBend ?: "null"}," +
                    "\"outline\":\"${r.outline?.get("reason") ?: r.outline?.get("applied") ?: ""}\"}\n")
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

/**
 * (34차) 후처리만 비교: 펴진 영상 <id>_w.png (옆에 <id>_pm.png 종이 마스크가 있으면 함께)를 Enhance.enhance 에 넣는다.
 *   gradle :verify:run --args="--enhance <출력 폴더> [--old] <id>_w.png ..."
 * <출력>/<id>_clean.png, <id>_bin.png 와 info.jsonl. --old 는 34차 규칙(히스테리시스·헤어라인·되살리기)을 끈다.
 */
fun enhanceOnly(a: List<String>) {
    val outDir = File(a[0]).apply { mkdirs() }
    val old = a.getOrNull(1) == "--old"
    if (old) { Enhance.SEED_HYST = false; Enhance.HAIRLINE = 0.0; Enhance.RESTORE_KEPT = 0.0 }
    File(outDir, "info.jsonl").bufferedWriter().use { wr ->
        for (path in a.drop(if (old) 2 else 1)) {
            val f = File(path)
            val id = f.name.removeSuffix("_w.png")
            val img = Imgcodecs.imread(path)
            val pmF = File(f.parentFile, "${id}_pm.png")
            val pm = if (pmF.exists()) MatIO.bytes(Imgcodecs.imread(pmF.path, Imgcodecs.IMREAD_GRAYSCALE)).let { b ->
                ByteArray(b.size) { if (b[it].toInt() != 0) 1 else 0 } } else null
            val t0 = System.nanoTime()
            val r = Enhance.enhance(img, pm)
            val ms = (System.nanoTime() - t0) / 1_000_000
            Imgcodecs.imwrite(File(outDir, "${id}_clean.png").path, r.clean)
            Imgcodecs.imwrite(File(outDir, "${id}_bin.png").path, r.binary)
            val notes = r.info.notes.joinToString(",", "[", "]") { "\"" + it.replace("\"", "'") + "\"" }
            wr.write("{\"id\":\"$id\",\"rejected\":${r.info.rejected},\"ink_in\":${"%.4f".format(r.info.inkIn)}," +
                "\"ink_out\":${"%.4f".format(r.info.inkOut)},\"ms\":$ms,\"notes\":$notes}\n")
            wr.flush()
            println("$id ${ms}ms rejected=${r.info.rejected} ${r.info.notes}")
        }
    }
}
