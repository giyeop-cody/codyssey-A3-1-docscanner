package com.codyssey.docscan.app

import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Matrix
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.codyssey.docscan.Geo
import com.codyssey.docscan.MultiView
import com.codyssey.docscan.Pipeline
import com.codyssey.docscan.Pre
import com.codyssey.docscan.scaled          // Quad.scaled 확장 (다른 패키지라 import 필요)
import org.opencv.android.Utils
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import java.io.File
import java.util.concurrent.Executors

/**
 * (19차) 실시간 꼭짓점 화면. CameraX 미리보기 프레임을 축소해 검출만 돌리고(긴 변 800 px, **Level 0** —
 * 윤곽선만 쓰는 빠른 경로, PC 에서 22 ms 측정) 결과를 프리뷰 위에 그린다. 정밀 검출(종이 마스크·원본 해상도
 * 정밀화)은 촬영 뒤 파이프라인이 하므로, 이 화면의 꼭짓점은 '어디를 비춰야 하는지' 를 알려주는 정도다.
 * 셔터를 누르면 고해상도 한 장을 찍어 MainActivity 에 돌려준다.
 *
 * 시차(Level 4) 는 링 버퍼의 프레임으로 셔터 뒤에 시도한다. 그리고 **셔터를 누르기 전에** 프레임 사이의
 * (1) 카메라 움직임(흐름 px) 과 (2) 종이의 휨(평면 시차 잔차 px) 을 재서 보여 준다 — L5 는 "카메라가
 * 움직였는가" 와 "종이가 휘었는가" 를 따로 보기 때문에, 둘을 한 문장으로 알려 주지 않으면 사용자는
 * "시차가 안 되네" 만 보게 된다 (README 28.5).
 */
class LiveScanActivity : AppCompatActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var overlay: QuadOverlayView
    private lateinit var status: TextView
    private lateinit var imageCapture: ImageCapture
    private val executor = Executors.newSingleThreadExecutor()
    private var lastMs = 0L
    private var frameW = 1
    private var frameH = 1
    private var cameraReady = false
    // (20차) 시차(Level 4) 용 프레임 링 버퍼: 최근 1.2 초(10 fps × 12 장). 셔터 순간에 이 프레임들로
    // scanMultiview 를 돌린다 — "한 장 더" 가 아니라 "이 한 장을 찍는 동안의 프레임" 을 쓴다.
    /** 링 버퍼의 한 칸: 시각, 회색 프레임, 선명도(라플라시안 분산 — 클수록 또렷). */
    private class RF(val t: Long, val g: Mat, val sharp: Double)

    private val ring = ArrayDeque<RF>()
    private val RING_N = 40                                 // 8 초 @ 5 fps — 시차는 프레임 수가 아니라 '떨어진 두 장' 에서 나온다
    private val RING_GAP_MS = 200L                          // 5 fps 로 솎아 메모리를 아낀다 (40 × 690 kB ≈ 28 MB)
    private var lastRingMs = 0L
    private var lastQuad: List<Point>? = null               // 시차를 재는 구역(종이 안)
    private var lastMeterMs = 0L
    private var meterText = ""
    private val mainHandler = Handler(Looper.getMainLooper())
    private var shotT = 0L
    @Volatile private var capturing = false   // 셔터 뒤에는 안내 문구를 계기가 덮어쓰지 않게

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_live_scan)
        previewView = findViewById(R.id.previewView)
        overlay = findViewById(R.id.overlay)
        status = findViewById(R.id.liveStatus)
        previewView.scaleType = PreviewView.ScaleType.FIT_CENTER   // 오버레이와 같은 '가운데 맞춤'
        findViewById<Button>(R.id.btnLiveCancel).setOnClickListener { cancel() }
        findViewById<Button>(R.id.btnShutter).setOnClickListener { capture() }
        if (!hasCameraPermission()) {
            status.text = "카메라 권한이 없어 실시간 검출을 켤 수 없습니다. 시스템 카메라로 돌아갑니다."
            fallback(); return
        }
        startCamera()
    }

    private fun hasCameraPermission() =
        ContextCompat.checkSelfPermission(this, android.Manifest.permission.CAMERA) ==
            android.content.pm.PackageManager.PERMISSION_GRANTED

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get()
                // 미리보기와 분석 프레임의 화면비를 맞춘다 — 오버레이는 프레임 좌표를 '가운데 맞춤' 으로
                // 그리므로, 두 스트림의 화면비가 다르면 꼭짓점이 옆으로 밀린다.
                val preview = Preview.Builder()
                    .setTargetResolution(android.util.Size(960, 720))
                    .build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
                // 검출은 긴 변 800 px 이면 충분하고(PC 22 ms), 더 크면 프레임이 밀린다.
                val analysis = ImageAnalysis.Builder()
                    .setTargetResolution(android.util.Size(960, 720))   // 촬영본(4:3) 과 화면비를 맞춘다
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()
                analysis.setAnalyzer(executor) { image -> analyze(image); image.close() }
                imageCapture = ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                    .build()
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis, imageCapture)
                cameraReady = true
                status.text = "문서를 비추면 꼭짓점이 실시간으로 표시됩니다."
            } catch (e: Exception) {
                status.text = "카메라를 시작하지 못했습니다: ${e.message}"
                fallback()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    /** 한 프레임: 회전을 돌려 바로 세우고, 축소해 검출만 한다. 초당 10 장을 넘지 않게 걸러 얹는다. */
    private fun analyze(image: androidx.camera.core.ImageProxy) {
        val now = System.currentTimeMillis()
        if (now - lastMs < 100) return
        lastMs = now
        val bmp = try {
            image.toBitmap()
        } catch (e: Exception) {
            return
        }
        val rot = image.imageInfo.rotationDegrees
        val upright = if (rot == 0) bmp else Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height,
            Matrix().apply { postRotate(rot.toFloat()) }, true)
        val rgba = Mat()
        Utils.bitmapToMat(upright, rgba)
        val bgr = Mat()
        Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
        // 시차용 프레임은 회색으로, 5 fps 로 솎아 남긴다 (매 프레임을 다 저장하면 1.5 초치밖에 안 남는다)
        if (now - lastRingMs >= RING_GAP_MS) {
            lastRingMs = now
            val g = Mat()
            Imgproc.cvtColor(bgr, g, Imgproc.COLOR_BGR2GRAY)
            synchronized(ring) {
                ring.addLast(RF(now, g, sharpness(g)))
                while (ring.size > RING_N) ring.removeFirst().g.release()
            }
        }
        val (small, s) = Pre.resizeMax(bgr, 800)
        val det = Pipeline.detectQuad(small, 0)     // 빠른 경로: 윤곽선만 (정밀 검출은 촬영 뒤)
        val q = det.quad?.scaled(1.0 / s)          // 프레임 좌표로
        frameW = bgr.cols(); frameH = bgr.rows()
        if (q != null) lastQuad = q
        // (20차) 시차 계기: 가장 오래된 프레임과 가장 새 프레임 사이의 움직임/휨. 0.4 초에 한 번이면 충분하다.
        if (now - lastMeterMs >= 400) {
            lastMeterMs = now
            val m = measureParallax()
            if (m != null) meterText = m
        }
        val mt = meterText
        runOnUiThread {
            overlay.update(frameW, frameH, q, det.valid)
            if (capturing) return@runOnUiThread
            status.text = when {
                q == null -> "문서를 찾지 못했습니다. 종이가 화면에 다 들어오게 비추세요."
                !det.valid -> "확신이 낮습니다 (${det.stage}). 꼭짓점을 확인하세요."
                else -> "문서를 찾았습니다. $mt"
            }
        }
        rgba.release(); bgr.release(); small.release()
        if (upright !== bmp) upright.recycle()
        bmp.recycle()
    }

    private fun capture() {
        if (!cameraReady) { fallback(); return }
        shotT = System.currentTimeMillis()
        capturing = true
        val f = File(File(cacheDir, "capture").apply { mkdirs() }, "capture.jpg")
        val uri = FileProvider.getUriForFile(this, "$packageName.files", f)
        val opts = ImageCapture.OutputFileOptions.Builder(f).build()
        imageCapture.takePicture(opts, executor, object : ImageCapture.OnImageSavedCallback {
            override fun onImageSaved(result: ImageCapture.OutputFileResults) {
                // (20차) 누른 뒤 1 초 동안 프레임을 더 모은다 — 누르고 나서 움직여도 늦지 않다.
                runOnUiThread { status.text = "찍었습니다 — 이대로 조금만 더 움직여 주세요 (1초)" }
                mainHandler.postDelayed({ executor.execute { processStill(uri) } }, 1000)
            }
            override fun onError(e: ImageCaptureException) {
                runOnUiThread {
                    Toast.makeText(this@LiveScanActivity, "촬영 실패: ${e.message}", Toast.LENGTH_LONG).show()
                    fallback()
                }
            }
        })
    }

    /**
     * (20차) 선명도. 라플라시안의 분산 — 흐릿한(움직임 때문에 번진) 프레임은 값이 작다.
     * 240 px 로 줄여 재므로 한 프레임에 1 ms 도 걸리지 않는다.
     */
    private fun sharpness(g: Mat): Double {
        return try {
            val sm = Mat()
            Imgproc.resize(g, sm, org.opencv.core.Size(240.0, 180.0), 0.0, 0.0, Imgproc.INTER_AREA)
            val lap = Mat()
            Imgproc.Laplacian(sm, lap, CvType.CV_64F)
            val m = org.opencv.core.Core.mean(lap).val[0]
            val m2 = org.opencv.core.Core.mean(lap.mul(lap)).val[0]
            sm.release(); lap.release()
            Math.sqrt(Math.max(0.0, m2 - m * m))
        } catch (_: Throwable) {
            0.0
        }
    }

    /** 종이 영역(마스크). 꼭짓점이 없으면 화면 전체 — 이때는 휨 잔차에 배경이 섞인다. */
    private fun regionMask(quad: List<Point>?, w: Int, h: Int): Mat {
        val m = Mat.zeros(h, w, CvType.CV_8U)
        if (quad != null && quad.size == 4) {
            val cx = quad.sumOf { it.x } / 4; val cy = quad.sumOf { it.y } / 4
            val pts = quad.map { Point(cx + (it.x - cx) * 0.97, cy + (it.y - cy) * 0.97) }
            Imgproc.fillConvexPoly(m, MatOfPoint(*pts.toTypedArray()), Scalar(255.0))
        } else {
            Imgproc.rectangle(m, Point(0.0, 0.0), Point(w - 1.0, h - 1.0), Scalar(255.0), -1)
        }
        return m
    }

    /**
     * (20차) 시차 계기. 링 버퍼의 양 끝 프레임 사이에서
     *   flow  = 추적점이 화면에서 움직인 거리의 중앙값 (px)  -> 카메라가 움직였는가
     *   paper = 종이 영역의 평면 시차 잔차 (px)             -> 종이가 휘었는가 (L5 로 얻을 게 있는가)
     * 를 재고, 두 값으로 안내 문장을 고른다. 임계값은 MultiView.MIN_PARALLAX(0.5 px) 와 맞춘다 —
     * 그보다 작으면 파이프라인이 어차피 거부한다.
     */
    private fun measureParallax(): String? {
        val snap = synchronized(ring) { ring.toList() }
        if (snap.size < 2) return null
        val a = snap.first(); val b = snap.last()
        if (b.t - a.t < 500) return null
        val g0 = a.g; val g1 = b.g
        val region = try { regionMask(lastQuad, g0.cols(), g0.rows()) } catch (_: Throwable) { null } ?: return null
        return try {
            val t = MultiView.track(g0, listOf(g1), region, 200)
            if (t.n == 0 || t.obs.isEmpty()) null
            else {
                val d = DoubleArray(t.n) { i ->
                    if (t.ok(0, i)) Math.hypot(t.obs[0][2 * i] - t.x[2 * i], t.obs[0][2 * i + 1] - t.x[2 * i + 1])
                    else Double.NaN
                }.filter { !it.isNaN() }.sorted().toDoubleArray()
                val flow = if (d.isEmpty()) 0.0 else d[d.size / 2]
                val paper = MultiView.planeParallax(t).maxOrNull() ?: 0.0
                val verdict = when {
                    flow < 2.0 -> "카메라가 거의 안 움직였습니다 — 옆으로 5~10cm 옮기세요"
                    paper >= MultiView.MIN_PARALLAX -> "시차(휨) 충분 — 셔터를 누르세요"
                    flow < 12.0 -> "조금 더 움직여 주세요 — 아직 시차가 부족합니다"
                    else -> "문서가 평평합니다 — L5 로 얻을 게 없습니다 (L1/L2 로 충분)"
                }
                String.format(java.util.Locale.US, "움직임 %.1fpx · 휨 %.1fpx — %s", flow, paper, verdict)
            }
        } catch (_: Throwable) {
            null
        } finally {
            region.release()
        }
    }

    /**
     * (20차) 찍힌 한 장을 파이프라인으로 처리하고, 링 버퍼의 프레임으로 시차(Level 4) 를 시도한다.
     * 채택되지 않으면 Level 1 결과를 그대로 쓴다 — scanMultiview 가 그렇게 설계되어 있다.
     */
    private fun processStill(uri: Uri) {
        try {
            val bmp = ImageIO.load(this, uri)
            val still = ImageIO.toMat(bmp)
            val base = Pipeline.scan(still)
            var res = base
            var note = ""
            val snap = synchronized(ring) { ring.toList() }
            // (20차) 흐릿한 프레임은 뺀다 — 번진 프레임의 추적 오차가 번들 조정을 흔든다.
            // 단 "가장 또렷한 것만" 고르면 시차가 가장 작은 프레임만 남으므로(움직이면 흐려진다)
            // 절대 순위가 아니라 최댓값의 절반 이하만 자른다. 시간적 폭은 그대로 보존된다.
            val best = snap.maxOfOrNull { it.sharp } ?: 0.0
            val kept = snap.filter { it.sharp >= 0.5 * best }.ifEmpty { snap }
            val frames = kept.map { it.g }
            val times = kept.map { it.t }
            if (frames.size < 3) {
                note = "시차 미적용: 프레임 ${frames.size}장 (3장 이상 필요)"
            } else {
                val ref = times.indices.minByOrNull { Math.abs(times[it] - shotT) } ?: frames.lastIndex
                val (smallF, sf) = Pre.resizeMax(frames[ref], 800)
                val detF = Pipeline.detectQuad(smallF, 1)
                val qf = detF.quad?.let { Geo.orderPoints(it.scaled(1.0 / sf)) }
                if (qf == null) {
                    note = "시차 미적용: 기준 프레임에서 꼭짓점을 못 찾음"
                } else {
                    val fw = maxOf(frames[ref].cols(), frames[ref].rows()).toDouble()
                    val outScale = maxOf(still.cols(), still.rows()).toDouble() / fw
                    val mv = Pipeline.scanMultiview(base, frames, ref, qf, 1.2 * fw, still, outScale)
                    res = mv
                    note = if (mv.mvAccepted) "시차 적용 (프레임 ${frames.size}장)"
                           else "시차 미적용: ${mv.multiview?.reason ?: "관문 미통과"}"
                }
            }
            ScanHolder.pending = ScanHolder.Pending(uri, still, res, note)
            runOnUiThread {
                setResult(RESULT_OK, Intent().setData(uri))
                finish()
            }
        } catch (e: Throwable) {
            runOnUiThread {
                Toast.makeText(this@LiveScanActivity, "처리 실패: ${e.message}", Toast.LENGTH_LONG).show()
                fallback()
            }
        }
    }

    /** 카메라를 못 쓰면 시스템 카메라(TakePicture) 로 돌아간다 — MainActivity 가 받는다. */
    private fun fallback() {
        setResult(RESULT_CANCELED, Intent().putExtra("fallback", true))
        finish()
    }

    private fun cancel() {
        setResult(RESULT_CANCELED, Intent())
        finish()
    }

    override fun onDestroy() {
        super.onDestroy()
        executor.shutdown()
        synchronized(ring) { ring.forEach { it.g.release() }; ring.clear() }
    }
}
