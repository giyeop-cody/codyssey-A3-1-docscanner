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
import android.hardware.camera2.CameraCharacteristics
import android.widget.Button
import android.widget.ImageView
import android.widget.RadioGroup
import android.widget.TextView
import android.widget.Toast
import com.codyssey.docscan.Geo
import com.codyssey.docscan.MatIO
import com.codyssey.docscan.Multi
import com.codyssey.docscan.Native
import com.codyssey.docscan.Orientation
import com.codyssey.docscan.P
import com.codyssey.docscan.Pipeline
import com.codyssey.docscan.Pre
import com.codyssey.docscan.Quad
import org.opencv.android.OpenCVLoader
import kotlin.math.abs
import kotlin.math.max
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.PrintWriter
import java.io.StringWriter
import java.util.concurrent.Executors

/**
 * plain 판 앱 (androidx 없음).
 * 시작 화면 = 카메라 미리보기 (Camera2). [촬영] 또는 [갤러리] -> 자동 검출(Level 0/1 + GrabCut) -> 결과 화면에서
 * 꼭짓점 수정·레벨/모드 선택·저장/공유, [다시 찍기] 로 카메라 화면에 돌아간다.
 * 레벨: L1 원근 변환, L2 외곽 곡률, L3 경계 보정, L4 글줄 큐빅 리맵 (사진 한 장), L5 다중 프레임 시차 펴기
 * (촬영할 때 앞뒤 미리보기 프레임; 갤러리는 불가). 네 레벨을 모두 계산해 두고, 채택된 가장 높은 레벨을 먼저 보여 준다.
 */
class MainActivity : Activity() {
    private lateinit var cameraScreen: View
    private lateinit var resultScreen: View
    private lateinit var camStatus: TextView
    private lateinit var btnCamera: Button
    private lateinit var btnFacing: Button
    private lateinit var status: TextView
    private lateinit var quadView: QuadEditView
    private lateinit var resultView: ZoomImageView
    private lateinit var btnApply: Button
    private lateinit var outButtons: List<Button>
    private lateinit var mode: RadioGroup
    private lateinit var levelGroup: RadioGroup
    private val levelIds = intArrayOf(R.id.lvl1, R.id.lvl2, R.id.lvl3, R.id.lvl4, R.id.lvl5)
    private lateinit var camera: CameraController

    private val worker = Executors.newSingleThreadExecutor()
    private var input: Mat? = null
    private var result: Pipeline.ScanResult? = null
    private var levels = arrayOfNulls<Pipeline.ScanResult>(5)   // L1~L5 (L2~L5 는 채택됐을 때만)
    private var burst: CameraController.Burst? = null
    @Volatile private var capturing = false      // (20차) 셔터 뒤 1 초는 계기가 안내 문구를 덮어쓰지 않게
    private var lastL4: Pipeline.ScanResult? = null             // L4 시도 결과 (채택 안 됐어도 이유 표시용)
    private var addingShot = false                               // '한 장 더' 로 돌아온 촬영인가 (프레임을 모은다)
    private var orientation = 0                                  // (15차) 문서를 정방향으로 만든 회전 (0/90/180/270)
    private var detectOk = false                                  // (15차) 검출이 성공했나 (레벨을 계산할 수 있다)
    private var baseWarp: Mat? = null                             // (15차) 레벨이 함께 쓰는 원근 변환 결과
    private var computing = -1                                    // (15차) 지금 계산 중인 레벨 (중복 요청 막기)
    private var paperOutline: List<P> = emptyList()               // (15차) 검출한 종이의 실제 외곽선 (원본 좌표)
    private var fullScreen = false                                // (15차) 전체화면 (마지막으로 만진 쪽을 크게)
    private var fullSide = 0                                      // 0 = 결과 미리보기, 1 = 꼭짓점 보정
    private lateinit var stageProgress: android.widget.ProgressBar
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
        camStatus = v(R.id.camStatus); btnCamera = v(R.id.btnCamera); btnFacing = v(R.id.btnFacing)
        status = v(R.id.status); quadView = v(R.id.quadView); resultView = v(R.id.result)
        stageProgress = v(R.id.stageProgress)
        btnApply = v(R.id.btnApply); mode = v(R.id.mode); levelGroup = v(R.id.level)
        outButtons = listOf(v(R.id.btnJpg), v(R.id.btnPdf), v(R.id.btnShare))
        camera = CameraController(this, v<TextureView>(R.id.preview)) { msg -> runOnUiThread { camStatus.text = msg } }
        // (20차) 시차 계기: "움직였는가" 와 "휘었는가" 를 따로 보여 준다 — 셔터를 누르기 전에 알 수 있다.
        camera.onParallax = { msg -> runOnUiThread { if (!capturing) camStatus.text = msg } }

        // OpenCV: libc++_shared 를 먼저 올린 뒤 opencv_java5
        cvReady = try {
            System.loadLibrary("c++_shared")
            OpenCVLoader.initLocal()
        } catch (e: Throwable) { false }
        if (!cvReady) showError("OpenCV 를 불러오지 못했습니다 (네이티브 라이브러리). 기기 ABI 가 arm64 가 아닐 수 있습니다.")

        btnCamera.setOnClickListener { takePhoto() }
        // (14차) 전면/후면 전환: 문서를 찍을 때 책에 따라 후면 카메라를 쓰지만, 셀프 문서촬영 등에 전면도 쓸 수 있다.
        btnFacing.setOnClickListener {
            val f = camera.toggleFacing()
            btnFacing.text = getString(if (f == CameraCharacteristics.LENS_FACING_FRONT) R.string.front_camera else R.string.back_camera)
        }
        v<Button>(R.id.btnGallery).setOnClickListener {
            val i = Intent(Intent.ACTION_GET_CONTENT).setType("image/*").addCategory(Intent.CATEGORY_OPENABLE)
            try { startActivityForResult(Intent.createChooser(i, getString(R.string.pick_photo)), REQ_PICK) }
            catch (e: Exception) { showError("갤러리를 열지 못했습니다: ${e.message}") }
        }
        v<Button>(R.id.btnRetake).setOnClickListener { showCamera() }
        v<Button>(R.id.btnAddShot).setOnClickListener { addShot() }
        quadView.onChanged = { btnApply.isEnabled = input != null }
        v<Button>(R.id.btnFull).setOnClickListener { toggleFullscreen() }
        // (15차) 어느 쪽을 크게 볼지 기억한다 (전체화면은 마지막으로 만진 쪽을 쓴다)
        quadView.setOnTouchListener { v, e ->
            if (e.actionMasked == android.view.MotionEvent.ACTION_DOWN) fullSide = 1
            false
        }
        resultView.setOnTouchListener { v, e ->
            if (e.actionMasked == android.view.MotionEvent.ACTION_DOWN) fullSide = 0
            false
        }
        btnApply.setOnClickListener { reRender() }
        mode.setOnCheckedChangeListener { _, _ -> showResult() }
        levelGroup.setOnCheckedChangeListener { _, id ->
            val k = levelIds.indexOf(id)
            if (k < 0) return@setOnCheckedChangeListener
            if (levels[k] != null) { result = levels[k]; showResult() }
            else if (k == 4) { if (burst != null && computing < 0) rerunL4() }   // L5: 모아 둔 프레임으로 시차 계산
            else if (detectOk && computing < 0) computeLevel(k)   // (15차) 아직 계산하지 않은 레벨은 이 때 계산한다
        }
        outButtons[0].setOnClickListener { current()?.let { b -> save { ImageIO.saveJpg(this, b) } } }
        outButtons[1].setOnClickListener { current()?.let { b -> save { ImageIO.savePdf(this, b) } } }
        outButtons[2].setOnClickListener { current()?.let { share(it) } }

        showLastCrash()
        if (intent?.action == Intent.ACTION_SEND) {
            @Suppress("DEPRECATION")
            (intent.getParcelableExtra<Uri>(Intent.EXTRA_STREAM))?.let { process(it, null) }
        }
    }

    override fun onResume() {
        super.onResume()
        if (capturing) {   // 셔터 뒤 1 초 안에 앱을 벗어나 onBurst 가 오지 않은 경우: 셔터를 다시 켠다
            capturing = false            // addingShot 은 그대로: 다음 셔터가 '한 장 더' 를 이어 간다
            btnCamera.isEnabled = true
            camStatus.text = ""
        }
        if (!showingResult) startCamera()
    }

    override fun onPause() {
        camera.stop()
        super.onPause()
    }

    override fun onDestroy() { worker.shutdownNow(); super.onDestroy() }

    @Deprecated("Activity API")
    override fun onBackPressed() {
        when {
            fullScreen -> toggleFullscreen()
            addingShot -> { addingShot = false; showResultScreen() }   // '한 장 더' 를 취소하고 결과로 돌아간다
            showingResult -> showCamera()
            else -> @Suppress("DEPRECATION") super.onBackPressed()
        }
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
        capturing = true
        // (20차) 누른 뒤 1 초 동안 프레임을 더 모은다 — 그동안 폰을 옮겨야 시차가 생긴다.
        camStatus.text = getString(R.string.hint_move_for_parallax)
        camera.captureBurst(onJpeg = { bytes -> captureFile.writeBytes(bytes) }, onBurst = { b ->
            runOnUiThread {
                btnCamera.isEnabled = true
                capturing = false
                camStatus.text = ""
                if (addingShot) { addingShot = false; addFrames(b) }
                else process(CacheProvider.uriFor(captureFile), b)
            }
        })
    }

    /** '한 장 더': 결과 화면의 기준 사진과 L1~L3 은 그대로 두고, 프레임만 더 모아 L4 를 다시 계산한다. */
    private fun addShot() {
        if (burst == null || input == null) { toast(getString(R.string.need_frames)); return }
        addingShot = true
        showingResult = false
        resultScreen.visibility = View.GONE
        cameraScreen.visibility = View.VISIBLE
        btnCamera.isEnabled = true
        camStatus.text = getString(R.string.hint_add_shot)
        startCamera()
    }

    /** 새로 찍은 묶음의 프레임을 모아 둔 뒤 L4 만 다시 돌린다. 기준 사진(jpegTime) 은 첫 촬영 그대로다. */
    private fun addFrames(b: CameraController.Burst?) {
        val base = burst
        if (b == null || base == null) { showResultScreen(); status.text = getString(R.string.need_frames); return }
        val seen = base.frames.map { it.t }.toHashSet()
        val merged = base.frames + b.frames.filter { seen.add(it.t) }
        // (14차) 두 번째 카메라 프레임도 같은 방식으로 모은다 (초점거리는 그 카메라의 것).
        val seen2 = base.frames2.map { it.t }.toHashSet()
        val merged2 = base.frames2 + b.frames2.filter { seen2.add(it.t) }
        burst = CameraController.Burst(merged, base.jpegTime, base.sensorOrientation,
                                       base.focalPx ?: b.focalPx, merged2, base.focalPx2 ?: b.focalPx2)
        showResultScreen()
        rerunL4()
    }

    /** 모아 둔 프레임으로 L5 만 다시 계산한다 (L1~L4 결과는 재사용). */
    private fun rerunL4() {
        val m = input ?: return
        val r4 = levels[3] ?: levels[2] ?: levels[1] ?: levels[0] ?: return
        val q = r4.quad ?: return
        busy(getString(R.string.working))
        bg({ runL4(m, r4, q) }) { l4, e ->
            busy(null)
            if (e != null) { status.text = "오류: ${e.message}"; return@bg }
            lastL4 = l4
            levels[4] = if (l4?.mvAccepted == true) l4 else null
            (levelGroup.findViewById(levelIds[4]) as View).isEnabled = levels[4] != null || detectOk
            if (l4?.mvAccepted == true) {
                result = l4
                if (levelGroup.checkedRadioButtonId != levelIds[4]) levelGroup.check(levelIds[4]) else showResult()
            }
            // (20차) 왜 시차가 안 쓰였는지도 보여 준다 — "프레임은 있는데 왜 안 되지" 를 알 수 있어야 한다.
            val why = l4?.takeIf { !it.mvAccepted }?.multiview?.reason
            status.text = "프레임 ${burst?.frames?.size ?: 0}장 · " + levelText() +
                (if (why != null) " · 시차 미적용: $why" else "")
        }
    }

    /**
     * (15차) 전체화면: 상태·레벨·모드·저장 단추를 감추고 마지막으로 만든 쪽(미리보기 또는 꼭짓점 보정)을
     * 화면 가득 채운다. 두 번 누르면 돌아온다. 두 뷰 모두 핀치로 확대할 수 있다.
     */
    private fun toggleFullscreen() {
        fullScreen = !fullScreen
        val big = if (fullSide == 0) resultView else quadView
        val small = if (fullSide == 0) quadView else resultView
        val gone = if (fullScreen) View.GONE else View.VISIBLE
        // 상단 단추 줄은 남긴다: 그 속의 '화면 복원' 이 전체화면을 끄는 유일한 눈에 보이는 출구다.
        listOf<android.view.View>(v(R.id.cardStatus), v(R.id.level), v(R.id.mode), v(R.id.rowOut))
            .forEach { it.visibility = gone }
        fun lp(view: android.view.View, height: Int, weight: Float) {
            val p = view.layoutParams as android.widget.LinearLayout.LayoutParams
            p.height = height; p.weight = weight; view.layoutParams = p
        }
        if (fullScreen) {
            lp(big, android.view.ViewGroup.LayoutParams.MATCH_PARENT, 0f)
            lp(small, 0, 0f)
            small.visibility = View.GONE
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility = (View.SYSTEM_UI_FLAG_IMMERSIVE or View.SYSTEM_UI_FLAG_FULLSCREEN
                    or View.SYSTEM_UI_FLAG_HIDE_NAVIGATION or View.SYSTEM_UI_FLAG_LAYOUT_STABLE
                    or View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN or View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION)
        } else {
            lp(big, 0, 1f); lp(small, 0, 1f)
            small.visibility = View.VISIBLE
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility = View.SYSTEM_UI_FLAG_VISIBLE
            quadView.resetZoom(); resultView.resetZoom()
        }
        v<Button>(R.id.btnFull).text = getString(if (fullScreen) R.string.window_restore else R.string.fullscreen)
    }

    private fun showCamera() {
        showingResult = false
        burst = null; levels = arrayOfNulls(5); lastL4 = null; input = null; result = null
        orientation = 0; detectOk = false; paperOutline = emptyList()
        if (fullScreen) toggleFullscreen()
        if (computing < 0) { baseWarp?.release(); baseWarp = null }   // 계산 중인 스레드가 쓰고 있으면 두고 간다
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
            // 시스템 카메라 앱으로 찍으면 앞뒤 프레임이 없다: '한 장 더' 에서는 결과를 덮어쓰지 않고 돌아간다
            REQ_CAPTURE -> if (addingShot) { addingShot = false; showResultScreen(); toast(getString(R.string.need_frames)) }
                           else if (captureFile.length() > 0) process(CacheProvider.uriFor(captureFile), null)
            REQ_PICK -> data?.data?.let { pickPanel(it) }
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
        stageProgress.visibility = if (msg == null) View.GONE else View.VISIBLE
        stageProgress.isIndeterminate = msg != null
        btnApply.isEnabled = false
        outButtons.forEach { it.isEnabled = msg == null && result != null }
    }

    /** (15차) 단계 이름을 UI 에 보인다. 처리는 백그라운드이므로 UI 스레드로 옮긴다. */
    private fun stage(name: String) {
        runOnUiThread {
            if (isDestroyed) return@runOnUiThread
            stageProgress.visibility = View.VISIBLE
            status.text = name
        }
    }

    private class Loaded(val bmp: Bitmap, val mat: Mat, val lv: Array<Pipeline.ScanResult?>, val l4: Pipeline.ScanResult?)

    /** (14차) 프레임을 초점거리 비율 s 로 줄인 뒤 목록 크기(tw×th)에 가운데를 맞춰 넣는다 (넘치면 자른다). */
    private fun rescale(g: Mat, s: Double?, tw: Int, th: Int): Mat {
        var m = g
        if (s != null && Math.abs(s - 1.0) > 1e-3) {
            val r = Mat()
            Imgproc.resize(g, r, Size(Math.max(8.0, Math.round(g.cols() * s).toDouble()),
                                      Math.max(8.0, Math.round(g.rows() * s).toDouble())), 0.0, 0.0, Imgproc.INTER_AREA)
            m = r
        }
        if (m.cols() == tw && m.rows() == th) return m
        val cw = minOf(m.cols(), tw); val ch = minOf(m.rows(), th)
        val out = Mat.zeros(th, tw, m.type())
        val sx = (m.cols() - cw) / 2; val sy = (m.rows() - ch) / 2
        m.submat(Rect(sx, sy, cw, ch)).copyTo(out.submat(Rect((tw - cw) / 2, (th - ch) / 2, cw, ch)))
        return out
    }

    /** 사진 m 과 꼭짓점 quad (사진 좌표) 로 Level 4 를 돌린다. 프레임이 없거나 비율이 다르면 null. */
    private fun runL4(m: Mat, base: Pipeline.ScanResult, quad: Quad?): Pipeline.ScanResult? {
        val b = burst ?: return null
        if (quad == null || b.frames.size < 3) return null
        val rot = when ((b.sensorOrientation % 360 + 360) % 360) {
            90 -> Core.ROTATE_90_CLOCKWISE; 180 -> Core.ROTATE_180; 270 -> Core.ROTATE_90_COUNTERCLOCKWISE; else -> -1
        }
        // (15차) 사진을 정방향으로 돌렸으면 프레임도 같은 각도로 돌린다 (시차 계산은 같은 좌표계에서 해야 한다).
        val docRot = when (orientation) {
            90 -> Core.ROTATE_90_CLOCKWISE; 180 -> Core.ROTATE_180
            270 -> Core.ROTATE_90_COUNTERCLOCKWISE; else -> -1
        }
        fun gray(f: CameraController.Frame): Mat {
            var g = MatIO.u8(f.y, f.h, f.w)
            if (rot >= 0) { val t = Mat(); Core.rotate(g, t, rot); g = t }
            if (docRot >= 0) { val t = Mat(); Core.rotate(g, t, docRot); g = t }
            return g
        }
        // (20차) 흐릿한 프레임은 뺀다 — 번진 프레임의 추적 오차가 번들 조정을 흔든다.
        // "가장 또렷한 것만" 고르면 움직이지 않은(=시차 0) 프레임만 남으므로 절대 순위가 아니라
        // 최댓값의 절반 이하만 자른다. 시간적 폭은 보존되고 L5 는 그 중 시차 큰 6 장을 고른다.
        val best = b.frames.maxOfOrNull { it.sharp } ?: 0.0
        val idx = b.frames.indices.filter { b.frames[it].sharp >= 0.5 * best }.ifEmpty { b.frames.indices.toList() }
        val frames = idx.map { gray(b.frames[it]) }
        val fw = frames[0].cols(); val fh = frames[0].rows()
        if (Math.abs(m.cols().toDouble() / m.rows() - fw.toDouble() / fh) > 0.02) return null   // 사진과 흐름의 화각이 다름
        // (14차) 두 번째 카메라 프레임은 초점거리가 다르다. 첫 카메라의 초점거리로 크기를 맞추면(주점은 이미지
        // 중심) 두 카메라의 K 가 같아져 MultiView 의 한 개 K 로 그대로 쓸 수 있다. 비율이 다르면 가운데를 맞춰 자른다.
        val s2 = if (b.focalPx != null && b.focalPx2 != null && b.focalPx2 > 0) b.focalPx / b.focalPx2 else null
        val best2 = b.frames2.maxOfOrNull { it.sharp } ?: 0.0
        val idx2 = b.frames2.indices.filter { b.frames2[it].sharp >= 0.5 * best2 }.ifEmpty { b.frames2.indices.toList() }
        val frames2 = idx2.map { rescale(gray(b.frames2[it]), s2, fw, fh) }
        val all = frames + frames2
        val k = m.cols().toDouble() / fw
        val refPos = idx.minByOrNull { Math.abs(b.frames[it].t - b.jpegTime) } ?: idx.first()
        val ref = idx.indexOf(refPos)
        return Pipeline.scanMultiview(base, all, ref, quad.map { P(it.x / k, it.y / k) }, b.focalPx, m, k)
    }

    /**
     * (15차) L1 (원근), L2 (외곽 곡률), L3 (경계 보정), L4 (글줄 큐빅 리맵), L5 (시차) 중 한 레벨만 계산한다. 원근 변환(비싸다)은 [baseWarp] 를 돌려쓰고, 바깥 단계(경계·외곽·글줄) 는
     * 그 레벨에 필요한 것만 돈다. 사용자가 고른 레벨만 계산하므로 한 장의 대기 시간은 예전의 1/5 이다.
     */
    private fun computeLevel(k: Int, m: Mat = input!!, quad: Quad? = null, det: Pipeline.Detection? = null,
                             mask: Mat? = null): Pipeline.ScanResult? {
        val q = quad ?: levels[3]?.quad ?: levels[0]?.quad ?: return null
        val src = result ?: levels.firstNotNullOfOrNull { it }
        val d = det ?: src?.detection ?: return null
        val pm = mask ?: if (quad == null) d.paperMask else null
        val ri = if (quad == null) src?.refine else null
        val bw = baseWarp
        return try {
            when (k) {
                0 -> Pipeline.render(m, q, d, ri, pm, warpCache = bw, onStage = { s -> stage("L1 · $s") })
                1 -> Pipeline.render(m, q, d, ri, pm, outline = true, warpCache = bw, onStage = { s -> stage("L2 · $s") })
                2 -> Pipeline.render(m, q, d, ri, pm, boundary = true, warpCache = bw, onStage = { s -> stage("L3 · $s") })
                // L4 는 기하 보정 전부를 겹친다: 경계 보정 → 외곽 곡률 → 글줄 큐빅. 각 단계는 제 관문이
                // 스스로 적용 여부를 정하므로 (자동 판단) 종이가 평평하면 아무것도 바뀌지 않는다.
                3 -> Pipeline.render(m, q, d, ri, pm, boundary = true, outline = true, dewarp = true, warpCache = bw,
                                     onStage = { s -> stage("L4 · $s") })
                else -> null
            }
        } catch (e: Throwable) { null }
    }

    /** (15차) 레벨 버튼을 눌렀는데 그 레벨이 아직 없으면 백그라운드에서 만든다. */
    private fun computeLevel(k: Int) {
        val m = input ?: return
        if (levels[0]?.quad == null && levels[3]?.quad == null) return
        computing = k
        busy("L${k + 1} 계산 중…")
        bg({ computeLevel(k, m) }) { r, e ->
            computing = -1
            busy(null)
            if (r == null || e != null) { status.text = "L${k + 1} 계산 실패"; return@bg }
            levels[k] = r
            (levelGroup.findViewById(levelIds[k]) as View).isEnabled = true
            result = r
            if (levelGroup.checkedRadioButtonId == levelIds[k]) showResult()
            status.text = describe(levels[0] ?: r)
        }
    }

    /**
     * (15차) 검출한 종이 마스크에서 실제 종이 외곽선(곡선)을 뽑는다. 사각형 꼭짓점만 보이면 앱이 곡률을
     * 무시한다고 보이므로, 종이 가장자리를 함께 그려 무엇을 따라가는지 보이게 한다.
     */
    private fun paperOutline(det: Pipeline.Detection): List<P> {
        val pm = det.paperMask ?: return emptyList()
        val k = det.maskScale
        return try {
            val m = Mat()
            Imgproc.threshold(pm, m, 127.0, 255.0, Imgproc.THRESH_BINARY)
            val cs = ArrayList<MatOfPoint>()
            Imgproc.findContours(m, cs, Mat(), Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_NONE)
            // 이 OpenCV 바인딩에는 contourArea/approxPolyDP 가 없어 넓이와 단순화를 직접 계산한다.
            var best: Array<org.opencv.core.Point>? = null
            var bestArea = 0.0
            for (c in cs) {
                val a = c.toArray(); val ar = abs(shoelace(a))
                if (ar > bestArea) { bestArea = ar; best = a }
            }
            val pts = best ?: return emptyList()
            val step = max(1, pts.size / 240)          // 점을 줄여 그리기 부담을 없앤다
            val out = ArrayList<P>(pts.size / step + 1)
            var i = 0
            while (i < pts.size) { out.add(P(pts[i].x * k, pts[i].y * k)); i += step }
            out
        } catch (e: Throwable) { emptyList() }
    }

    private fun shoelace(a: Array<org.opencv.core.Point>): Double {
        var s = 0.0
        for (i in a.indices) {
            val j = (i + 1) % a.size
            s += a[i].x * a[j].y - a[j].x * a[i].y
        }
        return s / 2
    }

    /** (15차) 원근 변환은 레벨마다 같으므로 한 번만 한다. */
    private fun makeBaseWarp(m: Mat, q: Quad) {
        if (baseWarp != null) return
        baseWarp = try {
            val (w, _) = Geo.warp(m, q, mode = "auto")
            Pre.resizeMax(w, Pipeline.OUT_SIDE).first
        } catch (e: Throwable) { null }
    }

    /**
     * (23차 이식) 갤러리 사진이 여러 사진을 이어 붙인 콜라주이면 이음선으로 패널을 나누고 (Multi.splitPanels, Python
     * docscan/multi.split_panels 와 같은 규칙·같은 결과) 어느 패널을 스캔할지 고르게 한다. 한 장이면 바로 스캔한다.
     */
    private fun pickPanel(uri: Uri) {
        if (!cvReady) { showError("OpenCV 가 없어 처리할 수 없습니다."); return }
        showResultScreen()
        resultView.setImageBitmap(null)
        busy(getString(R.string.working))
        bg({
            val bmp = ImageIO.load(this, uri)
            val m = ImageIO.toMat(bmp)
            val boxes = try { Multi.splitPanels(m) } catch (e: Throwable) { emptyList() }
            Triple(bmp, m, boxes)
        }) { r, e ->
            if (r == null) { busy(null); showError("사진을 열지 못했습니다.\n\n${e?.message}"); return@bg }
            val (bmp, m, boxes) = r
            if (boxes.size <= 1) { process(uri, null, Pair(bmp, m)); return@bg }
            busy(null)
            // 번호를 붙인 미리보기: 패널마다 테두리와 번호를 그린다
            val (sm, k) = Pre.resizeMax(m, 1200)
            val thick = max(2, (4 * k).toInt())
            boxes.forEachIndexed { i, bx ->
                val p0 = Point(bx.x0 * k + thick, bx.y0 * k + thick); val p1 = Point(bx.x1 * k - thick, bx.y1 * k - thick)
                Imgproc.rectangle(sm, p0, p1, Scalar(0.0, 120.0, 255.0, 255.0), thick)
                val t = Point(p0.x + 6 * thick, p0.y + 22 * thick)
                Imgproc.putText(sm, "${i + 1}", t, Imgproc.FONT_HERSHEY_SIMPLEX, 1.6 * thick / 2.5, Scalar(255.0, 255.0, 255.0, 255.0), thick * 3)
                Imgproc.putText(sm, "${i + 1}", t, Imgproc.FONT_HERSHEY_SIMPLEX, 1.6 * thick / 2.5, Scalar(0.0, 120.0, 255.0, 255.0), thick)
            }
            val pv = ImageView(this).apply { setImageBitmap(ImageIO.toBitmap(sm)); adjustViewBounds = true }
            sm.release()
            val names = boxes.mapIndexed { i, bx -> "패널 ${i + 1}  (${bx.x1 - bx.x0}×${bx.y1 - bx.y0})" }.toTypedArray()
            AlertDialog.Builder(this).setTitle("사진 ${boxes.size}장을 이어 붙인 콜라주입니다 — 스캔할 패널을 고르세요")
                .setView(pv)
                .setItems(names) { _, i ->
                    val bx = boxes[i]
                    val sub = m.submat(bx.y0, bx.y1, bx.x0, bx.x1).clone()
                    val sb = Bitmap.createBitmap(bmp, bx.x0, bx.y0, bx.x1 - bx.x0, bx.y1 - bx.y0)
                    m.release()
                    process(uri, null, Pair(sb, sub))
                }
                .setNegativeButton("전체 그대로") { _, _ -> process(uri, null, Pair(bmp, m)) }
                .setOnCancelListener { m.release(); showCamera() }
                .show()
        }
    }

    private fun process(uri: Uri, b: CameraController.Burst?, pre: Pair<Bitmap, Mat>? = null) {
        if (!cvReady) { showError("OpenCV 가 없어 처리할 수 없습니다."); return }
        burst = b
        showResultScreen()
        resultView.setImageBitmap(null)
        busy(getString(R.string.working))
        bg({
            val bmp = pre?.first ?: ImageIO.load(this, uri)
            var m = pre?.second ?: ImageIO.toMat(bmp)
            // (15차) 회전 추정: 문서가 항상 정방향이 되게 한다. 검출 전에 돌려 모든 레벨이 같은 방향에서 계산된다.
            stage("회전 추정")
            val rot = try { Orientation.estimate(Pre.scanBinarize(Pre.resizeMax(m, 900).first)) } catch (e: Throwable) { 0 }
            if (rot != 0) m = Orientation.rotate(m, rot)
            orientation = rot
            // L4 (자동 검출 + 글줄 곡면) 를 먼저 계산해 바로 보여 주고, 나머지 레벨은 그 뒤에 채운다.
            val auto = Pipeline.scan(m, level = 4) { s -> stage("L4 · $s") }
            paperOutline = paperOutline(auto.detection)
            detectOk = auto.quad != null
            baseWarp?.release(); baseWarp = null
            if (auto.quad != null) makeBaseWarp(m, auto.quad!!)
            // (15차) L4 만 먼저 계산해 보여 주고, 나머지 레벨은 사용자가 고를 때 계산한다.
            runOnUiThread { if (!isDestroyed) firstResult(bmp, m, auto, rot) }
            Loaded(bmp, m, arrayOf(null, null, null, auto, null), null)
        }) { r, e ->
            if (r == null) {
                busy(null); status.text = "오류: ${e?.message}"
                showError("사진을 처리하지 못했습니다.\n\n" + (e?.let { stack(it) } ?: "").take(1500))
                return@bg
            }
            input = r.mat
            quadView.set(ImageIO.preview(upright(r.bmp)), r.mat.cols(), r.mat.rows(), r.lv[3]?.quad, paperOutline)
            busy(null)
        }
    }

    private fun reRender() {
        val m = input ?: return
        if (levels[3] == null && levels[0] == null) return
        val q = quadView.quad() ?: return
        val k = levelIds.indexOf(levelGroup.checkedRadioButtonId).let { if (it < 0) 3 else it }
        // (15차) 손으로 고친 꼭짓점으로 다시: 이미 있는 레벨은 모두 지난 결과이므로 지우고 고른 레벨만 다시 만든다.
        val det = levels.firstNotNullOfOrNull { it }?.detection ?: return
        levels = arrayOfNulls(5); lastL4 = null
        baseWarp?.release(); baseWarp = null; detectOk = true
        busy(getString(R.string.working))
        bg({
            makeBaseWarp(m, q)
            computeLevel(k, m, q, det)
        }) { r, e ->
            busy(null)
            if (r == null || e != null) { status.text = "오류: ${e?.message}"; return@bg }
            levels[k] = r
            // (15차) 고른 레벨은 바로 보이고, 나머지는 누르면 계산한다.
            for (j in 0 until 5) (levelGroup.findViewById(levelIds[j]) as View).isEnabled = detectOk && (j != 4 || burst != null)
            result = r
            if (levelGroup.checkedRadioButtonId != levelIds[k]) levelGroup.check(levelIds[k]) else showResult()
            status.text = "꼭짓점 수정 적용\n" + levelText()
        }
    }

    /** (15차) 회전 보정이 있으면 미리보기 비트맵도 같은 방향으로 돌린다. */
    private fun upright(bmp: Bitmap): Bitmap {
        if (orientation == 0) return bmp
        val mm = android.graphics.Matrix().apply { postRotate(orientation.toFloat()) }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, mm, true)
    }

    /** (15차) L4 결과를 먼저 보여 준다. L1~L3·L5 는 계산되는 대로 채워진다. */
    private fun firstResult(bmp: Bitmap, m: Mat, r4: Pipeline.ScanResult, rot: Int) {
        input = m
        levels = arrayOfNulls(5)
        levels[3] = r4
        quadView.set(ImageIO.preview(upright(bmp)), m.cols(), m.rows(), r4.quad, paperOutline)
        result = r4
        for (k in 0 until 5) (levelGroup.findViewById(levelIds[k]) as View).isEnabled = detectOk && (k != 4 || burst != null)
        if (levelGroup.checkedRadioButtonId != levelIds[3]) levelGroup.check(levelIds[3]) else showResult()
        status.text = (if (rot != 0) "회전 보정 ${rot}° · " else "") + "L4 표시 · 다른 레벨은 고르면 계산합니다"
    }

    /**
     * (15차) 보고 있는 결과에 어느 보정이 적용됐는지. 레벨은 '어디까지 겹쳤나' 이고, 각 단계의 적용 여부는
     * 그 단계의 관문(교차검증·처짐 비교·오차 비교)이 스스로 정한다. 이 문자열이 자동 판단의 근거다.
     */
    private fun levelText(): String {
        val r = result ?: levels[3] ?: levels[0] ?: return ""
        // 종이 마스크가 없으면 외곽·경계 보정은 시도조차 할 수 없다 (앱이 종이 가장자리를 모른다).
        val noMask = r.paperWarped == null
        fun sag(o: Map<String, Any>) = "위 %.1f·아래 %.1fpx".format(
            (o["d_top"] as? Float) ?: 0f, (o["d_bot"] as? Float) ?: 0f)
        val o = r.outline
        val l2 = when {
            o == null -> if (noMask) "외곽 곡률 안 함 (종이 가장자리를 못 찾음)" else "외곽 곡률 -"
            o["applied"] == true -> "외곽 곡률 적용 (${sag(o)})"
            else -> "외곽 곡률 안 함 (${o["reason"] ?: "?"}, ${sag(o)})"
        }
        val b = r.boundary
        val l3 = when {
            b == null -> if (noMask) "경계 보정 안 함 (종이 가장자리를 못 찾음)" else "경계 보정 -"
            b.applied -> "경계 보정 적용 (${b.used.joinToString("+")}, 최대 %.1fpx)".format(b.maxOffset)
            else -> "경계 보정 안 함 (${b.reason})"
        }
        val d = r.dewarp
        val l4 = when {
            d == null -> "글줄 큐빅 -"
            d.accepted -> "글줄 큐빅 적용 (글줄 ${d.nLines}개)"
            else -> "글줄 큐빅 안 함 (${d.reason}, 글줄 ${d.nLines}개)"
        }
        val mv = r.multiview
        val l5 = when {
            burst == null -> "시차 없음 (앞뒤 프레임이 없음)"
            mv == null -> "시차 없음 (화각이 다르거나 꼭짓점 없음)"
            r.mvAccepted -> "시차 적용 (시차 %.1fpx, 재투영 %.2fpx)".format(
                mv.info["parallax"] as? Double ?: 0.0, mv.info["ba_rms"] as? Double ?: 0.0)
            else -> "시차 안 함 (${mv.reason})"
        }
        return "$l2 · $l3 · $l4 · $l5"
    }

    private fun describe(r: Pipeline.ScanResult): String {
        val d = r.detection
        val rot = if (orientation != 0) "회전 보정 ${orientation}° · " else ""
        val head = when {
            r.quad == null -> "문서를 찾지 못했습니다. 꼭짓점을 직접 맞추고 '꼭짓점 적용'을 누르세요."
            !d.valid -> "확신이 낮습니다 (${d.stage}). 꼭짓점을 확인하세요."
            else -> rot + "검출: ${d.stage}  품질 %.2f".format(d.quality)
        }
        return head + "\n" + levelText() + "\n" + timings(result ?: r)
    }

    private fun timings(r: Pipeline.ScanResult) =
        r.timings.entries.joinToString(" · ") { "${it.key} ${it.value}ms" } + if (Native.loaded) " · 계산 C++" else " · 계산 Kotlin"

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
