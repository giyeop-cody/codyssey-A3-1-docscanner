package com.codyssey.docscan.app

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.view.TextureView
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
import java.io.PrintWriter
import java.io.StringWriter
import java.util.concurrent.Executors

/**
 * plain 판 앱 (androidx 없음).
 * 시작 화면 = 카메라 미리보기 (Camera2). [촬영] 또는 [갤러리] -> 자동 검출(Level 0/1 + GrabCut) -> 결과 화면에서
 * 꼭짓점 수정·모드 선택·저장/공유, [다시 찍기] 로 카메라 화면에 돌아간다.
 */
class MainActivity : Activity() {
    private lateinit var cameraScreen: View
    private lateinit var resultScreen: View
    private lateinit var camStatus: TextView
    private lateinit var btnCamera: Button
    private lateinit var status: TextView
    private lateinit var quadView: QuadEditView
    private lateinit var resultView: ImageView
    private lateinit var btnApply: Button
    private lateinit var outButtons: List<Button>
    private lateinit var mode: RadioGroup
    private lateinit var camera: CameraController

    private val worker = Executors.newSingleThreadExecutor()
    private var input: Mat? = null
    private var result: Pipeline.ScanResult? = null
    private var cvReady = false
    private var showingResult = false
    private val captureFile by lazy { File(File(cacheDir, "capture").apply { mkdirs() }, "capture.jpg") }

    companion object {
        private const val REQ_CAPTURE = 1
        private const val REQ_PICK = 2
        private const val REQ_PERM = 3
        private const val CRASH = "crash.txt"
    }

    /** API 23 의 findViewById 는 제네릭이 아니다. */
    @Suppress("UNCHECKED_CAST")
    private fun <T : View> v(id: Int): T = findViewById(id) as T

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        installCrashLog()
        setContentView(R.layout.activity_main)
        cameraScreen = v(R.id.cameraScreen); resultScreen = v(R.id.resultScreen)
        camStatus = v(R.id.camStatus); btnCamera = v(R.id.btnCamera)
        status = v(R.id.status); quadView = v(R.id.quadView); resultView = v(R.id.result)
        btnApply = v(R.id.btnApply); mode = v(R.id.mode)
        outButtons = listOf(v(R.id.btnJpg), v(R.id.btnPdf), v(R.id.btnShare))
        camera = CameraController(this, v<TextureView>(R.id.preview)) { msg -> runOnUiThread { camStatus.text = msg } }

        // OpenCV: libc++_shared 를 먼저 올린 뒤 opencv_java5
        cvReady = try {
            System.loadLibrary("c++_shared")
            OpenCVLoader.initLocal()
        } catch (e: Throwable) { false }
        if (!cvReady) showError("OpenCV 를 불러오지 못했습니다 (네이티브 라이브러리). 기기 ABI 가 arm64 가 아닐 수 있습니다.")

        btnCamera.setOnClickListener { takePhoto() }
        v<Button>(R.id.btnGallery).setOnClickListener {
            val i = Intent(Intent.ACTION_GET_CONTENT).setType("image/*").addCategory(Intent.CATEGORY_OPENABLE)
            try { startActivityForResult(Intent.createChooser(i, getString(R.string.pick_photo)), REQ_PICK) }
            catch (e: Exception) { showError("갤러리를 열지 못했습니다: ${e.message}") }
        }
        v<Button>(R.id.btnRetake).setOnClickListener { showCamera() }
        quadView.onChanged = { btnApply.isEnabled = input != null }
        btnApply.setOnClickListener { reRender() }
        mode.setOnCheckedChangeListener { _, _ -> showResult() }
        outButtons[0].setOnClickListener { current()?.let { b -> save { ImageIO.saveJpg(this, b) } } }
        outButtons[1].setOnClickListener { current()?.let { b -> save { ImageIO.savePdf(this, b) } } }
        outButtons[2].setOnClickListener { current()?.let { share(it) } }

        showLastCrash()
        if (intent?.action == Intent.ACTION_SEND) {
            @Suppress("DEPRECATION")
            (intent.getParcelableExtra<Uri>(Intent.EXTRA_STREAM))?.let { process(it) }
        }
    }

    override fun onResume() {
        super.onResume()
        if (!showingResult) startCamera()
    }

    override fun onPause() {
        camera.stop()
        super.onPause()
    }

    override fun onDestroy() { worker.shutdownNow(); super.onDestroy() }

    @Deprecated("Activity API")
    override fun onBackPressed() {
        if (showingResult) showCamera() else @Suppress("DEPRECATION") super.onBackPressed()
    }

    // ------------------------------------------------------------------ 카메라

    private fun hasCameraPerm() = checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun startCamera() {
        if (hasCameraPerm()) {
            camStatus.text = getString(R.string.cam_hint)
            camera.start()
        } else {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), REQ_PERM)
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQ_PERM) return
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            if (!showingResult) startCamera()
        } else {
            camStatus.text = getString(R.string.no_camera_perm)
        }
    }

    private fun takePhoto() {
        if (!hasCameraPerm() || !camera.isOpen) {
            // 권한이 없거나 카메라를 못 열었으면 시스템 카메라 앱으로
            val uri = CacheProvider.uriFor(captureFile)
            val i = Intent(MediaStore.ACTION_IMAGE_CAPTURE).putExtra(MediaStore.EXTRA_OUTPUT, uri)
                .addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION)
            try { startActivityForResult(i, REQ_CAPTURE) } catch (e: Exception) { showError("카메라 앱이 없습니다") }
            return
        }
        btnCamera.isEnabled = false
        camStatus.text = getString(R.string.working)
        camera.capture { bytes ->
            captureFile.writeBytes(bytes)
            runOnUiThread {
                btnCamera.isEnabled = true
                process(CacheProvider.uriFor(captureFile))
            }
        }
    }

    private fun showCamera() {
        showingResult = false
        resultScreen.visibility = View.GONE
        cameraScreen.visibility = View.VISIBLE
        btnCamera.isEnabled = true
        startCamera()
    }

    private fun showResultScreen() {
        showingResult = true
        camera.stop()
        cameraScreen.visibility = View.GONE
        resultScreen.visibility = View.VISIBLE
    }

    @Deprecated("Activity API")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK) return
        when (requestCode) {
            REQ_CAPTURE -> if (captureFile.length() > 0) process(CacheProvider.uriFor(captureFile))
            REQ_PICK -> data?.data?.let { process(it) }
        }
    }

    // ------------------------------------------------------------------ 처리

    private fun toast(s: String) = Toast.makeText(this, s, Toast.LENGTH_SHORT).show()

    private fun showError(msg: String) {
        AlertDialog.Builder(this).setTitle("오류").setMessage(msg).setPositiveButton("확인", null).show()
    }

    private fun stack(e: Throwable): String = StringWriter().also { e.printStackTrace(PrintWriter(it)) }.toString()

    /** 백그라운드에서 work 를 돌리고 UI 스레드에서 done 을 부른다. */
    private fun <T> bg(work: () -> T, done: (T?, Throwable?) -> Unit) {
        worker.execute {
            val r = try { Result.success(work()) } catch (e: Throwable) { Result.failure(e) }
            runOnUiThread { if (!isDestroyed) done(r.getOrNull(), r.exceptionOrNull()) }
        }
    }

    private fun busy(msg: String?) {
        status.text = msg ?: ""
        btnApply.isEnabled = false
        outButtons.forEach { it.isEnabled = msg == null && result != null }
    }

    private class Loaded(val bmp: Bitmap, val mat: Mat, val res: Pipeline.ScanResult)

    private fun process(uri: Uri) {
        if (!cvReady) { showError("OpenCV 가 없어 처리할 수 없습니다."); return }
        showResultScreen()
        resultView.setImageBitmap(null)
        busy(getString(R.string.working))
        bg({
            val b = ImageIO.load(this, uri)
            val m = ImageIO.toMat(b)
            Loaded(b, m, Pipeline.scan(m))
        }) { r, e ->
            if (r == null) {
                busy(null); status.text = "오류: ${e?.message}"
                showError("사진을 처리하지 못했습니다.\n\n" + (e?.let { stack(it) } ?: "").take(1500))
                return@bg
            }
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

    // ------------------------------------------------------------------ 충돌 기록 (기기 없이 고치기 위해)

    private fun installCrashLog() {
        val prev = Thread.getDefaultUncaughtExceptionHandler()
        val f = File(filesDir, CRASH)
        Thread.setDefaultUncaughtExceptionHandler { t, e ->
            try { f.writeText("${t.name}\n${stack(e)}") } catch (_: Throwable) {}
            prev?.uncaughtException(t, e)
        }
    }

    private fun showLastCrash() {
        val f = File(filesDir, CRASH)
        if (!f.exists()) return
        val txt = f.readText().take(2500)
        f.delete()
        AlertDialog.Builder(this).setTitle("지난번 실행이 비정상 종료되었습니다").setMessage(txt)
            .setPositiveButton("확인", null).show()
    }
}
