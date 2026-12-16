package com.codyssey.docscan.app

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Size
import android.view.Surface
import android.view.TextureView
import android.widget.FrameLayout
import com.codyssey.docscan.MatIO
import com.codyssey.docscan.MultiView
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import kotlin.math.abs

/**
 * Camera2 로 뒤 카메라 미리보기(TextureView)와 JPEG 촬영을 한다 (androidx CameraX 없이).
 * 화면은 세로 고정이므로 JPEG 방향 = 센서 방향. 콜백은 카메라 스레드에서 오므로 UI 갱신은 부르는 쪽에서 runOnUiThread.
 *
 * Level 3 (다중 프레임 시차): 미리보기와 함께 작은 YUV 흐름(긴 변 1280 이하)을 받아 밝기(Y)만 링 버퍼에 늘 PRE 장
 * 남겨 둔다 (약 15 fps). 촬영을 누르면 누르기 '전' 에 쌓여 있던 PRE 장만으로 묶음을 바로 돌려준다.
 * 누른 뒤를 기다리지 않으므로 결과가 바로 나오고, 셔터 뒤에 폰을 옮겨 맞출 필요가 없다.
 * 프레임은 센서 방향 그대로 (회전은 받는 쪽에서). 세 흐름(미리보기+YUV+JPEG)을 못 받는 기기면 YUV 없이 연다.
 *
 * (14차) 전면/후면 선택: [facing] 을 바꾸면 카메라를 다시 연다.
 * (14차) 동시 후면 카메라: API 30+ 의 getConcurrentCameraIds() 조합이 있으면 두 번째 후면 카메라(초점거리가 다른
 * 것, 예: 광각+망원)도 함께 열어 자기만의 YUV 흐름을 받는다. 두 카메라는 같은 순간에 다른 위치에서 찍으므로,
 * 폰을 움직이지 않아도 시차(L5)가 생긴다. 두 카메라의 초점거리는 각각 Burst.focalPx / focalPx2 로 넘긴다.
 * 조합이 없거나 열기 실패하면 한 대로만 동작한다.
 */
class CameraController(private val ctx: Context, private val view: TextureView, private val onError: (String) -> Unit) {
    private val manager = ctx.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private var thread: HandlerThread? = null
    private var handler: Handler? = null
    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var sensorOrientation = 90
    private var previewSize = Size(1920, 1080)
    private var opening = false
    private var stream: ImageReader? = null
    private var streamSize = Size(1280, 960)
    private var withStream = true
    private var focalMm = 0f; private var sensorWmm = 0f
    private var facing = CameraCharacteristics.LENS_FACING_BACK
    // (14차) 두 번째 카메라 (동시 조합): 자기 세션·자기 YUV 흐름·자기 링 버퍼
    private var device2: CameraDevice? = null
    private var session2: CameraCaptureSession? = null
    private var stream2: ImageReader? = null
    private var streamSize2 = Size(1280, 960)
    private var focalMm2 = 0f; private var sensorWmm2 = 0f
    private var camId = ""; private var camId2 = ""
    private var lastFrameT2 = 0L
    private val ring2 = ArrayDeque<Frame>()

    /** 밝기 프레임 (센서 방향, w×h, 줄 간격 없이 채움). t = 센서 시각 (ns, JPEG 와 같은 시계). */
    /** sharp: 선명도(밝기 차분 절댓값의 평균) — 클수록 또렷. 번진 프레임은 작다. */
    class Frame(val y: ByteArray, val w: Int, val h: Int, val t: Long, val sharp: Double = 0.0)
    class Burst(val frames: List<Frame>, val jpegTime: Long, val sensorOrientation: Int, val focalPx: Double?,
                val frames2: List<Frame> = emptyList(), val focalPx2: Double? = null)

    private val ring = ArrayDeque<Frame>()
    private var lastFrameT = 0L
    private var pendingJpegT = 0L

    companion object {
        const val PRE = 40           // (20차) 누르기 전에 남겨 둘 프레임 — 5 fps × 40 = 8 초
        const val POST = 8           // (20차) 누른 뒤에도 더 모을 프레임
        const val POST_MS = 1000L    // (20차) 누른 뒤 프레임을 모으는 시간
        const val FRAME_GAP_NS = 200_000_000L  // (20차) 약 5 fps 로 솎는다 — 15 fps 로 모으면 1.5 초치밖에 안 남는다
    }

    val hasStream get() = stream != null && withStream

    /** (20차) 시차 계기 결과 ("움직임 24.0px · 휨 1.9px — 시차(휨) 충분"). 카메라 스레드에서 부른다. */
    var onParallax: ((String) -> Unit)? = null
    private var lastMeterNs = 0L

    val isOpen get() = device != null

    /** 짝 카메라(초점거리가 다른 뒤 카메라)도 함께 켜졌는가. */
    val hasPair get() = stream2 != null

    val isFront get() = facing == CameraCharacteristics.LENS_FACING_FRONT

    /** 전면/후면을 바꿔 다시 연다. 돌아오는 값 = 새 방향 (LENS_FACING_*). */
    fun toggleFacing(): Int {
        facing = if (facing == CameraCharacteristics.LENS_FACING_FRONT) CameraCharacteristics.LENS_FACING_BACK
                 else CameraCharacteristics.LENS_FACING_FRONT
        closeCameras()
        if (view.isAvailable) open()
        return facing
    }

    /** 미리보기를 시작한다 (권한이 있어야 한다). 화면이 아직 준비되지 않았으면 준비되는 대로 연다. */
    fun start() {
        if (thread == null) {
            thread = HandlerThread("camera").also { it.start() }
            handler = Handler(thread!!.looper)
        }
        if (view.isAvailable) open() else view.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(st: SurfaceTexture, w: Int, h: Int) = open()
            override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, w: Int, h: Int) = fitView()
            override fun onSurfaceTextureDestroyed(st: SurfaceTexture) = true
            override fun onSurfaceTextureUpdated(st: SurfaceTexture) {}
        }
    }

    fun stop() {
        closeCameras()
        thread?.quitSafely(); thread = null; handler = null
    }

    private fun closeCameras() {
        try { session?.close() } catch (_: Exception) {}
        try { device?.close() } catch (_: Exception) {}
        try { reader?.close() } catch (_: Exception) {}
        try { stream?.close() } catch (_: Exception) {}
        try { session2?.close() } catch (_: Exception) {}
        try { device2?.close() } catch (_: Exception) {}
        try { stream2?.close() } catch (_: Exception) {}
        session = null; device = null; reader = null; stream = null; opening = false
        session2 = null; device2 = null; stream2 = null
        camId = ""; camId2 = ""
        synchronized(ring) { ring.clear() }
        synchronized(ring2) { ring2.clear() }
    }

    private fun backCamera(): String? = manager.cameraIdList.firstOrNull {
        manager.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) == facing
    } ?: manager.cameraIdList.firstOrNull()

    /** (14차) API 30+ 동시 조합에서 지금 카메라와 함께 열 수 있는 다른 후면 카메라를 고른다 (초점거리가 다른 것).
     *  이 앱은 compileSdk 23 으로 빌드하므로 API 30 메서드는 리플렉션으로 부른다. */
    private fun pairCamera(id: String): String? {
        if (Build.VERSION.SDK_INT < 30) return null
        return try {
            val sets = CameraManager::class.java.getMethod("getConcurrentCameraIds").invoke(manager)
                as? Set<Set<String>> ?: return null
            val set = sets.firstOrNull { it.contains(id) } ?: return null
            set.filter { it != id }.maxByOrNull { cid ->
                val c = manager.getCameraCharacteristics(cid)
                val back = c.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
                val f = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 0f
                (if (back) 1000f else 0f) + f
            }
        } catch (_: Exception) { null }
    }

    @SuppressLint("MissingPermission")
    private fun open() {
        if (device != null || opening) return
        try {
            val id = backCamera() ?: return onError("카메라를 찾지 못했습니다")
            camId = id
            val ch = manager.getCameraCharacteristics(id)
            sensorOrientation = ch.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
            val map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
            // 사진: 가장 큰 JPEG (긴 변 4032 이하로 제한해 메모리를 아낀다)
            val jpegs = map.getOutputSizes(ImageFormat.JPEG).sortedByDescending { it.width.toLong() * it.height }
            val photo = jpegs.firstOrNull { maxOf(it.width, it.height) <= 4032 } ?: jpegs.first()
            // 미리보기: 사진과 비율이 같고 긴 변 1920 이하 중 가장 큰 것
            val ratio = photo.width.toDouble() / photo.height
            val previews = map.getOutputSizes(SurfaceTexture::class.java).filter { maxOf(it.width, it.height) <= 1920 }
            previewSize = previews.filter { abs(it.width.toDouble() / it.height - ratio) < 0.02 }
                .maxByOrNull { it.width * it.height } ?: previews.maxByOrNull { it.width * it.height } ?: Size(1280, 720)
            reader = ImageReader.newInstance(photo.width, photo.height, ImageFormat.JPEG, 2)
            // Level 3 흐름: 사진과 비율이 같은 YUV, 긴 변 1280 이하 중 가장 큰 것
            val yuvs = map.getOutputSizes(ImageFormat.YUV_420_888).filter { maxOf(it.width, it.height) <= 1280 }
            streamSize = yuvs.filter { abs(it.width.toDouble() / it.height - ratio) < 0.02 }.maxByOrNull { it.width * it.height }
                ?: yuvs.maxByOrNull { it.width * it.height } ?: Size(640, 480)
            focalMm = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 0f
            sensorWmm = ch.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width ?: 0f
            stream = if (withStream) ImageReader.newInstance(streamSize.width, streamSize.height, ImageFormat.YUV_420_888, 4).also {
                it.setOnImageAvailableListener({ r -> onStreamImage(r) }, handler)
            } else null
            fitView()
            opening = true
            manager.openCamera(id, object : CameraDevice.StateCallback() {
                override fun onOpened(cam: CameraDevice) { opening = false; device = cam; createSession() }
                override fun onDisconnected(cam: CameraDevice) { opening = false; cam.close(); device = null }
                override fun onError(cam: CameraDevice, error: Int) {
                    opening = false; cam.close(); device = null; onError("카메라 오류 ($error)")
                }
            }, handler)
        } catch (e: Exception) {
            opening = false
            onError("카메라를 열지 못했습니다: ${e.message}")
        }
    }

    /** 세로 화면에서 미리보기 비율이 늘어나지 않도록 TextureView 크기를 맞춘다 (화면 안에 맞춤). */
    private fun fitView() {
        view.post {
            val parent = view.parent as? FrameLayout ?: return@post
            val pw = parent.width; val ph = parent.height
            if (pw == 0 || ph == 0) return@post
            // 센서가 90/270 도면 세로 화면에서 가로·세로가 바뀐다
            val rotated = sensorOrientation % 180 != 0
            val bw = if (rotated) previewSize.height else previewSize.width
            val bh = if (rotated) previewSize.width else previewSize.height
            val s = minOf(pw.toDouble() / bw, ph.toDouble() / bh)
            val lp = view.layoutParams as FrameLayout.LayoutParams
            lp.width = (bw * s).toInt(); lp.height = (bh * s).toInt()
            lp.gravity = android.view.Gravity.CENTER
            view.layoutParams = lp
        }
    }

    /** (14차) 두 번째 후면 카메라를 연다: 미리보기 없이 YUV 흐름만 받는다. 실패하면 한 대로만 동작한다. */
    @SuppressLint("MissingPermission")
    private fun openPair() {
        if (device == null || device2 != null || stream2 != null) return
        val id = camId
        if (id.isEmpty()) return
        val id2 = try { pairCamera(id) } catch (_: Exception) { null } ?: return
        try {
            val ch = manager.getCameraCharacteristics(id2)
            val map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return
            val ratio = streamSize.width.toDouble() / streamSize.height
            val yuvs = map.getOutputSizes(ImageFormat.YUV_420_888).filter { maxOf(it.width, it.height) <= 1280 }
            streamSize2 = yuvs.filter { abs(it.width.toDouble() / it.height - ratio) < 0.05 }
                .maxByOrNull { it.width * it.height } ?: yuvs.maxByOrNull { it.width * it.height } ?: return
            focalMm2 = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 0f
            sensorWmm2 = ch.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width ?: 0f
            camId2 = id2
            stream2 = ImageReader.newInstance(streamSize2.width, streamSize2.height, ImageFormat.YUV_420_888, 4).also {
                it.setOnImageAvailableListener({ r -> onStreamImage2(r) }, handler)
            }
            manager.openCamera(id2, object : CameraDevice.StateCallback() {
                override fun onOpened(cam: CameraDevice) { device2 = cam; createSession2() }
                override fun onDisconnected(cam: CameraDevice) { cam.close(); device2 = null; closePair() }
                override fun onError(cam: CameraDevice, error: Int) { cam.close(); device2 = null; closePair() }
            }, handler)
        } catch (_: Exception) {
            closePair()
        }
    }

    private fun closePair() {
        try { session2?.close() } catch (_: Exception) {}
        try { device2?.close() } catch (_: Exception) {}
        try { stream2?.close() } catch (_: Exception) {}
        session2 = null; device2 = null; stream2 = null
    }

    @Suppress("DEPRECATION")
    private fun createSession2() {
        val cam = device2 ?: return
        val yuv = stream2?.surface ?: return
        try {
            cam.createCaptureSession(listOf(yuv), object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    if (device2 == null) return
                    session2 = s
                    val req = cam.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                        addTarget(yuv)
                        set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                        set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                    }
                    try { s.setRepeatingRequest(req.build(), null, handler) } catch (_: Exception) { closePair() }
                }
                override fun onConfigureFailed(s: CameraCaptureSession) { closePair() }
            }, handler)
        } catch (_: Exception) {
            closePair()
        }
    }

    /** 두 번째 카메라의 YUV 한 장: 첫 번째와 같은 방식으로 자기 링 버퍼에 넣는다. */
    private fun onStreamImage2(r: ImageReader) {
        val img = r.acquireLatestImage() ?: return
        try {
            val t = img.timestamp
            if (t - lastFrameT2 < FRAME_GAP_NS) return
            lastFrameT2 = t
            val pl = img.planes[0]
            val w = img.width; val h = img.height; val rs = pl.rowStride
            val buf = pl.buffer
            val y = ByteArray(w * h)
            if (rs == w) { buf.position(0); buf.get(y, 0, w * h) }
            else for (row in 0 until h) { buf.position(row * rs); buf.get(y, row * w, w) }
            synchronized(ring2) {
                ring2.addLast(Frame(y, w, h, t, sharp(y, w, h)))
                while (ring2.size > PRE + POST + 2) ring2.removeFirst()   // (20차) 뒷면과 같은 길이
            }
        } catch (_: Exception) {
        } finally { img.close() }
    }

    private fun createSession() {
        val cam = device ?: return
        val st = view.surfaceTexture ?: return
        st.setDefaultBufferSize(previewSize.width, previewSize.height)
        val surface = Surface(st)
        val jpeg = reader!!.surface
        val yuv = stream?.surface
        try {
            @Suppress("DEPRECATION")
            cam.createCaptureSession(listOfNotNull(surface, jpeg, yuv), object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    if (device == null) return
                    session = s
                    val req = cam.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                        addTarget(surface)
                        if (yuv != null) addTarget(yuv)
                        set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                        set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                    }
                    try { s.setRepeatingRequest(req.build(), null, handler) } catch (e: Exception) { onError("미리보기 실패: ${e.message}") }
                    openPair()
                }
                override fun onConfigureFailed(s: CameraCaptureSession) {
                    if (yuv != null) {   // 세 흐름을 못 받는 기기: YUV 없이 다시 연다 (Level 3 는 쓰지 못함)
                        withStream = false
                        try { stream?.close() } catch (_: Exception) {}
                        stream = null
                        createSession()
                    } else onError("카메라 세션 구성 실패")
                }
            }, handler)
        } catch (e: Exception) {
            onError("카메라 세션 실패: ${e.message}")
        }
    }

    /**
     * (20차) 선명도. 4 픽셀마다 한 번씩 옆 픽셀과의 밝기 차를 더한다 — 번진(흐릿한) 프레임은 차가 작다.
     * OpenCV 없이 카메라 스레드에서 바로 계산해 프레임당 1 ms 도 걸리지 않는다.
     */
    private fun sharp(y: ByteArray, w: Int, h: Int): Double {
        var sum = 0L
        var n = 0
        var i = 0
        while (i < y.size - 4) {
            val a = y[i].toInt() and 0xff
            val b = y[i + 4].toInt() and 0xff
            sum += if (a > b) a - b else b - a
            n++
            i += 4
        }
        return if (n == 0) 0.0 else sum.toDouble() / n
    }

    /** YUV 한 장: 밝기만 꺼내 링 버퍼에 넣는다 (카메라 스레드). */
    private fun onStreamImage(r: ImageReader) {
        val img = r.acquireLatestImage() ?: return
        try {
            val t = img.timestamp
            if (t - lastFrameT < FRAME_GAP_NS) return
            lastFrameT = t
            val pl = img.planes[0]
            val w = img.width; val h = img.height; val rs = pl.rowStride
            val buf = pl.buffer
            val y = ByteArray(w * h)
            if (rs == w) { buf.position(0); buf.get(y, 0, w * h) }
            else for (row in 0 until h) { buf.position(row * rs); buf.get(y, row * w, w) }
            synchronized(ring) {
                ring.addLast(Frame(y, w, h, t, sharp(y, w, h)))
                while (ring.size > PRE + POST + 2) ring.removeFirst()
            }
            if (t - lastMeterNs > 500_000_000L) { lastMeterNs = t; meter() }
        } catch (_: Exception) {
        } finally { img.close() }
    }

    /**
     * (20차) 시차 계기. 링 버퍼의 양 끝 프레임으로
     *   flow  = 추적점이 화면에서 움직인 거리의 중앙값 (px)  -> 카메라가 움직였는가
     *   paper = 종이 영역의 평면 시차 잔차 (px)             -> 종이가 휘었는가
     * 를 재서 한 문장으로 알려 준다. 임계값은 MultiView.MIN_PARALLAX(0.5 px) 와 맞춘다.
     * 평면은 카메라가 움직여도 잔차가 0 이라, "안 움직였다" 와 "평평하다" 를 따로 재야 구분된다.
     */
    private fun meter() {
        val cb = onParallax ?: return
        val snap = synchronized(ring) { ring.toList() }
        if (snap.size < 2) return
        val f0 = snap.first(); val f1 = snap.last()
        if (f1.t - f0.t < 500_000_000L) return
        var g0: Mat? = null
        var g1: Mat? = null
        var region: Mat? = null
        try {
            g0 = MatIO.u8(f0.y, f0.h, f0.w)
            g1 = MatIO.u8(f1.y, f1.h, f1.w)
            val a = g0!!; val b = g1!!
            if (a.cols() != b.cols() || a.rows() != b.rows()) return
            region = Mat.ones(a.rows(), a.cols(), CvType.CV_8U)
            val tr = MultiView.track(a, listOf(b), region!!, 200)
            if (tr.n == 0 || tr.obs.isEmpty()) return
            val d = DoubleArray(tr.n) { i ->
                if (tr.ok(0, i)) Math.hypot(tr.obs[0][2 * i] - tr.x[2 * i], tr.obs[0][2 * i + 1] - tr.x[2 * i + 1])
                else Double.NaN
            }.filter { !it.isNaN() }.sorted().toDoubleArray()
            val flow = if (d.isEmpty()) 0.0 else d[d.size / 2]
            val paper = MultiView.planeParallax(tr).maxOrNull() ?: 0.0
            val verdict = when {
                flow < 2.0 -> "카메라가 거의 안 움직였습니다 — 옆으로 5~10cm 옮기세요"
                paper >= MultiView.MIN_PARALLAX -> "시차(휨) 충분 — 셔터를 누르세요"
                flow < 12.0 -> "조금 더 움직여 주세요 — 아직 시차가 부족합니다"
                else -> "문서가 평평합니다 — L5 로 얻을 게 없습니다 (L1/L2 로 충분)"
            }
            cb(String.format(java.util.Locale.US, "움직임 %.1fpx · 휨 %.1fpx — %s", flow, paper, verdict))
        } catch (_: Throwable) {
        } finally {
            region?.release(); g0?.release(); g1?.release()
        }
    }

    /**
     * (20차) 누르기 전 프레임과 누른 뒤 POST_MS 동안의 프레임을 합쳐 묶음을 만든다.
     * 예전에는 누르기 전 프레임만 썼다 — 셔터를 누를 때는 폰이 거의 멈춰 있어 시차가 0 이 되고,
     * L5 가 "시차 없음" 으로 거부됐다. 누른 뒤에도 조금 더 모으고, 그동안 화면에 "옆으로 움직이세요"
     * 를 보여야 사용자가 폰을 옮긴다.
     */
    private fun buildBurst(): Burst? {
        val jpegT = pendingJpegT
        if (jpegT == 0L) return null
        val limit = jpegT + POST_MS * 1_000_000L
        val pre = synchronized(ring) { ring.filter { it.t <= jpegT }.takeLast(PRE) }
        val post = synchronized(ring) { ring.filter { it.t > jpegT && it.t <= limit }.take(POST) }
        val frames = pre + post
        if (frames.size < 3) return null
        val fpx = if (focalMm > 0 && sensorWmm > 0)
            focalMm.toDouble() / sensorWmm * maxOf(frames[0].w, frames[0].h) else null
        // (14차) 두 번째 카메라의 누르기 전 프레임. 두 카메라의 센서 시각은 같은 시계다.
        val frames2 = synchronized(ring2) { ring2.filter { it.t <= limit }.takeLast(PRE + POST) }   // (20차) 누른 뒤 포함
        val fpx2 = if (frames2.isNotEmpty() && focalMm2 > 0 && sensorWmm2 > 0)
            focalMm2.toDouble() / sensorWmm2 * maxOf(frames2[0].w, frames2[0].h) else null
        return Burst(frames, jpegT, sensorOrientation, fpx, frames2, fpx2)
    }

    /**
     * 사진 한 장 + (흐름이 있으면) 누르기 전·뒤 프레임 묶음. JPEG 가 오면 onJpeg 를 부르고, POST_MS 뒤에
     * onBurst 를 부른다 (그동안 누른 뒤 프레임을 모은다). 흐름이 없으면 onBurst(null). 둘 다 카메라 스레드.
     * 카메라가 그 사이 멈추면 (stop: quitSafely 가 아직 때가 안 된 메시지를 버린다) onBurst 는 오지 않는다:
     * 부르는 쪽이 onResume 에서 촬영 상태를 풀어야 한다.
     */
    fun captureBurst(onJpeg: (ByteArray) -> Unit, onBurst: (Burst?) -> Unit) {
        if (!hasStream) { capture { onJpeg(it); onBurst(null) }; return }
        pendingJpegT = 0L
        capture(onJpegTime = { t -> pendingJpegT = t },
                onJpeg = { b ->
                    onJpeg(b)
                    // (20차) 누른 뒤 프레임까지. 스레드가 이미 멈추는 중이면 기다리지 않고 지금 묶는다.
                    val h = handler
                    if (h == null || !h.postDelayed({ onBurst(buildBurst()) }, POST_MS)) onBurst(buildBurst())
                })
    }

    /** 사진 한 장을 찍어 JPEG 바이트를 돌려준다 (카메라 스레드에서 호출됨). onJpegTime: 사진의 센서 시각. */
    fun capture(onJpegTime: ((Long) -> Unit)? = null, onJpeg: (ByteArray) -> Unit) {
        val cam = device; val s = session; val r = reader
        if (cam == null || s == null || r == null) return onError("카메라가 준비되지 않았습니다")
        r.setOnImageAvailableListener({ rd ->
            val img = rd.acquireLatestImage() ?: return@setOnImageAvailableListener
            try {
                val buf = img.planes[0].buffer
                val bytes = ByteArray(buf.remaining()).also { buf.get(it) }
                onJpegTime?.invoke(img.timestamp)
                onJpeg(bytes)
            } finally { img.close() }
        }, handler)
        try {
            val req = cam.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                addTarget(r.surface)
                set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                set(CaptureRequest.JPEG_ORIENTATION, sensorOrientation)
                set(CaptureRequest.JPEG_QUALITY, 95.toByte())
            }
            s.capture(req.build(), null, handler)
        } catch (e: Exception) {
            onError("촬영 실패: ${e.message}")
        }
    }
}
