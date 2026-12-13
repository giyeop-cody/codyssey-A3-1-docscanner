package com.codyssey.docscan.app

import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.widget.Button
import android.widget.ImageView
import android.widget.RadioGroup
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.content.IntentCompat
import androidx.lifecycle.lifecycleScope
import com.codyssey.docscan.Pipeline
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.opencv.android.OpenCVLoader
import org.opencv.core.Mat
import java.io.File

/**
 * 1단계 앱: 촬영/갤러리 -> 자동 검출(Level 0/1 + GrabCut) -> 꼭짓점 수정 -> 원근 변환 + 기본 후처리 -> 저장/공유.
 * 처리는 백그라운드 스레드(Dispatchers.Default)에서 한다.
 */
class MainActivity : AppCompatActivity() {
    private lateinit var status: TextView
    private lateinit var quadView: QuadEditView
    private lateinit var resultView: ImageView
    private lateinit var btnApply: Button
    private lateinit var outButtons: List<Button>
    private lateinit var mode: RadioGroup

    private var input: Mat? = null                 // 파이프라인 입력 (BGR, 긴 변 <= MAX_INPUT)
    private var result: Pipeline.ScanResult? = null
    private var captureUri: Uri? = null

    private val takePicture = registerForActivityResult(ActivityResultContracts.TakePicture()) { ok ->
        if (ok) captureUri?.let { process(it) }
    }
    // (19차) 촬영은 실시간 꼭짓점 화면(LiveScanActivity) 으로. 카메라를 못 쓰면 시스템 카메라로 돌아간다.
    private val requestCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) liveScan.launch(Intent(this, LiveScanActivity::class.java)) else launchSystemCamera()
    }
    private val liveScan = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { res ->
        val data = res.data
        when {
            res.resultCode == RESULT_OK && data?.data != null -> process(data.data!!)
            data?.getBooleanExtra("fallback", false) == true -> launchSystemCamera()
        }
    }
    private val pickImage = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        uri?.let { process(it) }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        if (!OpenCVLoader.initLocal()) {
            Toast.makeText(this, "OpenCV 를 불러오지 못했습니다", Toast.LENGTH_LONG).show()
        }
        status = findViewById(R.id.status)
        quadView = findViewById(R.id.quadView)
        resultView = findViewById(R.id.result)
        btnApply = findViewById(R.id.btnApply)
        mode = findViewById(R.id.mode)
        outButtons = listOf(findViewById(R.id.btnJpg), findViewById(R.id.btnPdf), findViewById(R.id.btnShare))

        findViewById<Button>(R.id.btnCamera).setOnClickListener {
            if (ContextCompat.checkSelfPermission(this, android.Manifest.permission.CAMERA) ==
                android.content.pm.PackageManager.PERMISSION_GRANTED) {
                liveScan.launch(Intent(this, LiveScanActivity::class.java))
            } else {
                requestCamera.launch(android.Manifest.permission.CAMERA)   // 거부하면 시스템 카메라로
            }
        }
        findViewById<Button>(R.id.btnGallery).setOnClickListener {
            pickImage.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }
        quadView.onChanged = { btnApply.isEnabled = input != null }
        btnApply.setOnClickListener { reRender() }
        mode.setOnCheckedChangeListener { _, _ -> showResult() }
        outButtons[0].setOnClickListener { current()?.let { save { ImageIO.saveJpg(this, it) } } }
        outButtons[1].setOnClickListener { current()?.let { save { ImageIO.savePdf(this, it) } } }
        outButtons[2].setOnClickListener { current()?.let { share(it) } }

        if (intent?.action == Intent.ACTION_SEND) {
            IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)?.let { process(it) }
        }
    }

    /** 시스템 카메라 앱에 한 장을 맡긴다 (CameraX 를 쓸 수 없을 때의 폴백). */
    private fun launchSystemCamera() {
        val f = File(File(cacheDir, "capture").apply { mkdirs() }, "capture.jpg")
        captureUri = FileProvider.getUriForFile(this, "$packageName.files", f)
        takePicture.launch(captureUri!!)
    }

    private fun busy(msg: String?) {
        status.text = msg ?: getString(R.string.hint)
        btnApply.isEnabled = false
        outButtons.forEach { it.isEnabled = msg == null && result != null }
    }

    /** 사진 한 장을 읽어 자동으로 스캔한다. 촬영 화면이 이미 처리했다면(시차 포함) 그 결과를 그대로 쓴다. */
    private fun process(uri: Uri) {
        ScanHolder.take(uri)?.let { p ->
            input = p.input; result = p.result
            quadView.set(ImageIO.preview(ImageIO.toBitmap(p.input)), p.input.cols(), p.input.rows(), p.result.quad)
            busy(null)
            status.text = p.note + "\n" + describe(p.result)
            showResult()
            return
        }
        busy(getString(R.string.working))
        lifecycleScope.launch {
            try {
                val (bmp, mat, res) = withContext(Dispatchers.Default) {
                    val b = ImageIO.load(this@MainActivity, uri)
                    val m = ImageIO.toMat(b)
                    Triple(b, m, Pipeline.scan(m))
                }
                input = mat; result = res
                quadView.set(ImageIO.preview(bmp), mat.cols(), mat.rows(), res.quad)
                busy(null)
                status.text = describe(res)
                showResult()
            } catch (e: Throwable) {
                busy(null); status.text = "오류: ${e.message}"
            }
        }
    }

    /** 손으로 고친 꼭짓점으로 다시 편다 (검출의 종이 마스크는 쓰지 않는다). */
    private fun reRender() {
        val m = input ?: return
        val det = result?.detection ?: return
        val q = quadView.quad()
        busy(getString(R.string.working))
        lifecycleScope.launch {
            val res = withContext(Dispatchers.Default) { Pipeline.render(m, q, det) }
            result = res
            busy(null)
            status.text = "꼭짓점 수정 적용 · " + timings(res)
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
        lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) { block() }
                Toast.makeText(this@MainActivity, "저장했습니다 (DocScan 폴더)", Toast.LENGTH_SHORT).show()
            } catch (e: Throwable) {
                Toast.makeText(this@MainActivity, "저장 실패: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun share(b: Bitmap) {
        lifecycleScope.launch {
            val f = withContext(Dispatchers.IO) { ImageIO.shareFile(this@MainActivity, b) }
            val uri = FileProvider.getUriForFile(this@MainActivity, "$packageName.files", f)
            startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
                type = "image/jpeg"; putExtra(Intent.EXTRA_STREAM, uri); addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }, getString(R.string.share)))
        }
    }
}
