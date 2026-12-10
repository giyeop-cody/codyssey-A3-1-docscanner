package com.codyssey.docscan.app

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.RadioGroup
import android.widget.TextView
import android.widget.Toast
import com.codyssey.docscan.Pipeline
import org.opencv.android.OpenCVLoader
import org.opencv.core.Mat
import java.io.File
import java.util.concurrent.Executors

/**
 * plain 판 1단계 앱 (androidx 없음): 촬영/갤러리 -> 자동 검출(Level 0/1 + GrabCut) -> 꼭짓점 수정 -> 원근 변환 + 기본 후처리 -> 저장/공유.
 * app/ 의 MainActivity 와 같은 흐름이고, 결과 받기는 startActivityForResult, 백그라운드는 단일 스레드 실행기로 한다.
 */
class MainActivity : Activity() {
    private lateinit var status: TextView
    private lateinit var quadView: QuadEditView
    private lateinit var resultView: ImageView
    private lateinit var btnApply: Button
    private lateinit var outButtons: List<Button>
    private lateinit var mode: RadioGroup

    private val worker = Executors.newSingleThreadExecutor()
    private var input: Mat? = null
    private var result: Pipeline.ScanResult? = null
    private val captureFile by lazy { File(File(cacheDir, "capture").apply { mkdirs() }, "capture.jpg") }

    companion object { private const val REQ_CAPTURE = 1; private const val REQ_PICK = 2 }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        if (!OpenCVLoader.initLocal()) Toast.makeText(this, "OpenCV 를 불러오지 못했습니다", Toast.LENGTH_LONG).show()
        status = v(R.id.status)
        quadView = v(R.id.quadView)
        resultView = v(R.id.result)
        btnApply = v(R.id.btnApply)
        mode = v(R.id.mode)
        outButtons = listOf(v(R.id.btnJpg), v(R.id.btnPdf), v(R.id.btnShare))

        v<Button>(R.id.btnCamera).setOnClickListener {
            val uri = CacheProvider.uriFor(captureFile)
            val i = Intent(MediaStore.ACTION_IMAGE_CAPTURE).putExtra(MediaStore.EXTRA_OUTPUT, uri)
                .addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION)
            try { startActivityForResult(i, REQ_CAPTURE) } catch (e: Exception) { toast("카메라 앱이 없습니다") }
        }
        v<Button>(R.id.btnGallery).setOnClickListener {
            val i = Intent(Intent.ACTION_GET_CONTENT).setType("image/*").addCategory(Intent.CATEGORY_OPENABLE)
            startActivityForResult(Intent.createChooser(i, getString(R.string.pick_photo)), REQ_PICK)
        }
        quadView.onChanged = { btnApply.isEnabled = input != null }
        btnApply.setOnClickListener { reRender() }
        mode.setOnCheckedChangeListener { _, _ -> showResult() }
        outButtons[0].setOnClickListener { current()?.let { b -> save { ImageIO.saveJpg(this, b) } } }
        outButtons[1].setOnClickListener { current()?.let { b -> save { ImageIO.savePdf(this, b) } } }
        outButtons[2].setOnClickListener { current()?.let { share(it) } }

        if (intent?.action == Intent.ACTION_SEND) {
            @Suppress("DEPRECATION")
            (intent.getParcelableExtra<Uri>(Intent.EXTRA_STREAM))?.let { process(it) }
        }
    }

    /** API 23 의 findViewById 는 제네릭이 아니다. */
    @Suppress("UNCHECKED_CAST")
    private fun <T : View> v(id: Int): T = findViewById(id) as T

    override fun onDestroy() { worker.shutdownNow(); super.onDestroy() }

    @Deprecated("plain Activity API")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK) return
        when (requestCode) {
            REQ_CAPTURE -> if (captureFile.length() > 0) process(CacheProvider.uriFor(captureFile))
            REQ_PICK -> data?.data?.let { process(it) }
        }
    }

    private fun toast(s: String) = Toast.makeText(this, s, Toast.LENGTH_SHORT).show()

    /** 백그라운드에서 work 를 돌리고 UI 스레드에서 done 을 부른다. */
    private fun <T> bg(work: () -> T, done: (T?, Throwable?) -> Unit) {
        worker.execute {
            val r = try { Result.success(work()) } catch (e: Throwable) { Result.failure(e) }
            runOnUiThread { if (!isDestroyed) done(r.getOrNull(), r.exceptionOrNull()) }
        }
    }

    private fun busy(msg: String?) {
        status.text = msg ?: getString(R.string.hint)
        btnApply.isEnabled = false
        outButtons.forEach { it.isEnabled = msg == null && result != null }
    }

    private class Loaded(val bmp: Bitmap, val mat: Mat, val res: Pipeline.ScanResult)

    private fun process(uri: Uri) {
        busy(getString(R.string.working))
        bg({
            val b = ImageIO.load(this, uri)
            val m = ImageIO.toMat(b)
            Loaded(b, m, Pipeline.scan(m))
        }) { r, e ->
            if (r == null) { busy(null); status.text = "오류: ${e?.message}"; return@bg }
            input = r.mat; result = r.res
            quadView.set(ImageIO.preview(r.bmp), r.mat.cols(), r.mat.rows(), r.res.quad)
            busy(null)
            status.text = describe(r.res)
            showResult()
        }
    }

    private fun reRender() {
        val m = input ?: return
        val det = result?.detection ?: return
        val q = quadView.quad()
        busy(getString(R.string.working))
        bg({ Pipeline.render(m, q, det) }) { r, e ->
            busy(null)
            if (r == null) { status.text = "오류: ${e?.message}"; return@bg }
            result = r
            status.text = "꼭짓점 수정 적용 · " + timings(r)
            showResult()
        }
    }

    private fun describe(r: Pipeline.ScanResult): String {
        val d = r.detection
        val head = when {
            r.quad == null -> "문서를 찾지 못했습니다. 꼭짓점을 직접 맞추고 '꼭짓점 적용'을 누르세요."
            !d.valid -> "확신이 낮습니다 (${d.stage}). 꼭짓점을 확인하세요."
            else -> "검출: ${d.stage}  품질 %.2f".format(d.quality)
        }
        return head + "\n" + timings(r)
    }

    private fun timings(r: Pipeline.ScanResult) = r.timings.entries.joinToString(" · ") { "${it.key} ${it.value}ms" }

    private fun current(): Bitmap? {
        val r = result ?: return null
        val m = when (mode.checkedRadioButtonId) {
            R.id.modeBw -> r.scan
            R.id.modeRaw -> r.warped
            else -> r.clean ?: r.warped
        } ?: return null
        return ImageIO.toBitmap(m)
    }

    private fun showResult() {
        val b = current()
        resultView.setImageBitmap(b)
        outButtons.forEach { it.isEnabled = b != null }
        if (input != null && result?.quad == null) btnApply.isEnabled = true
    }

    private fun save(block: () -> Uri) {
        bg({ block() }) { _, e -> if (e == null) toast("저장했습니다 (DocScan 폴더)") else toast("저장 실패: ${e.message}") }
    }

    private fun share(b: Bitmap) {
        bg({ ImageIO.shareFile(this, b) }) { f, e ->
            if (f == null) { toast("공유 실패: ${e?.message}"); return@bg }
            val uri = CacheProvider.uriFor(f)
            startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
                type = "image/jpeg"; putExtra(Intent.EXTRA_STREAM, uri); addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }, getString(R.string.share)))
        }
    }
}
