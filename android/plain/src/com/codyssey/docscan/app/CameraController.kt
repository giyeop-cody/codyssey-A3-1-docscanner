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
import android.os.Handler
import android.os.HandlerThread
import android.util.Size
import android.view.Surface
import android.view.TextureView
import android.widget.FrameLayout
import kotlin.math.abs

/**
 * Camera2 로 뒤 카메라 미리보기(TextureView)와 JPEG 촬영을 한다 (androidx CameraX 없이).
 * 화면은 세로 고정이므로 JPEG 방향 = 센서 방향. 콜백은 카메라 스레드에서 오므로 UI 갱신은 부르는 쪽에서 runOnUiThread.
 *
 * Level 3 (다중 프레임 시차): 미리보기와 함께 작은 YUV 흐름(긴 변 1280 이하)을 받아 밝기(Y)만 링 버퍼에 늘 PRE 장
 * 남겨 둔다 (약 15 fps). 촬영을 누르면 JPEG 와 함께, 누르기 전 PRE 장 + 누른 뒤 POST 장을 돌려준다.
 * 프레임은 센서 방향 그대로 (회전은 받는 쪽에서). 세 흐름(미리보기+YUV+JPEG)을 못 받는 기기면 YUV 없이 연다.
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

    /** 밝기 프레임 (센서 방향, w×h, 줄 간격 없이 채움). t = 센서 시각 (ns, JPEG 와 같은 시계). */
    class Frame(val y: ByteArray, val w: Int, val h: Int, val t: Long)
    class Burst(val frames: List<Frame>, val jpegTime: Long, val sensorOrientation: Int, val focalPx: Double?)

    private val ring = ArrayDeque<Frame>()
    private var lastFrameT = 0L
    private var pending: ((Burst?) -> Unit)? = null
    private var pendingJpegT = 0L
    private var pendingDeadline = 0L

    companion object {
        const val PRE = 9            // 누르기 전에 남겨 둘 프레임
        const val POST = 6           // 누른 뒤 더 모을 프레임
        const val FRAME_GAP_NS = 60_000_000L   // 약 15 fps 로 솎는다
        const val POST_TIMEOUT_MS = 1500L
    }

    val hasStream get() = stream != null && withStream

    val isOpen get() = device != null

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
        try { session?.close() } catch (_: Exception) {}
        try { device?.close() } catch (_: Exception) {}
        try { reader?.close() } catch (_: Exception) {}
        try { stream?.close() } catch (_: Exception) {}
        session = null; device = null; reader = null; stream = null; opening = false
        synchronized(ring) { ring.clear() }
        pending?.invoke(null); pending = null
        thread?.quitSafely(); thread = null; handler = null
    }

    private fun backCamera(): String? = manager.cameraIdList.firstOrNull {
        manager.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
    } ?: manager.cameraIdList.firstOrNull()

    @SuppressLint("MissingPermission")
    private fun open() {
        if (device != null || opening) return
        try {
            val id = backCamera() ?: return onError("카메라를 찾지 못했습니다")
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

    /** YUV 한 장: 밝기만 꺼내 링 버퍼에 넣는다 (카메라 스레드). */
    private fun onStreamImage(r: ImageReader) {
        val img = r.acquireLatestImage() ?: return
        try {
            val t = img.timestamp
            val want = pending != null
            if (!want && t - lastFrameT < FRAME_GAP_NS) return
            if (want && t - lastFrameT < FRAME_GAP_NS / 2) return
            lastFrameT = t
            val pl = img.planes[0]
            val w = img.width; val h = img.height; val rs = pl.rowStride
            val buf = pl.buffer
            val y = ByteArray(w * h)
            if (rs == w) { buf.position(0); buf.get(y, 0, w * h) }
            else for (row in 0 until h) { buf.position(row * rs); buf.get(y, row * w, w) }
            synchronized(ring) {
                ring.addLast(Frame(y, w, h, t))
                while (ring.size > PRE + POST + 2) ring.removeFirst()
            }
            checkPending()
        } catch (_: Exception) {
        } finally { img.close() }
    }

    /** 누른 뒤 프레임이 다 모였거나 시간이 지나면 묶음을 넘긴다. */
    private fun checkPending() {
        val cb = pending ?: return
        if (pendingJpegT == 0L) return   // JPEG 를 아직 못 받음
        val (after, done) = synchronized(ring) {
            val a = ring.count { it.t > pendingJpegT }
            Pair(a, a >= POST || System.currentTimeMillis() > pendingDeadline)
        }
        if (!done) return
        pending = null
        val frames = synchronized(ring) {
            val before = ring.filter { it.t <= pendingJpegT }.takeLast(PRE)
            before + ring.filter { it.t > pendingJpegT }.take(POST)
        }
        val fpx = if (focalMm > 0 && sensorWmm > 0 && frames.isNotEmpty())
            focalMm.toDouble() / sensorWmm * maxOf(frames[0].w, frames[0].h) else null
        cb(if (frames.size >= 3 && after >= 0) Burst(frames, pendingJpegT, sensorOrientation, fpx) else null)
    }

    /**
     * 사진 한 장 + (흐름이 있으면) 앞뒤 프레임 묶음. onJpeg 는 JPEG 가 오자마자, onBurst 는 누른 뒤 프레임까지 모이면
     * (최대 POST_TIMEOUT_MS) 부른다. 흐름이 없으면 onBurst(null). 둘 다 카메라 스레드.
     */
    fun captureBurst(onJpeg: (ByteArray) -> Unit, onBurst: (Burst?) -> Unit) {
        if (!hasStream) { capture { onJpeg(it); onBurst(null) }; return }
        pendingJpegT = 0L
        pendingDeadline = Long.MAX_VALUE
        pending = onBurst
        capture(onJpegTime = { t -> pendingJpegT = t; pendingDeadline = System.currentTimeMillis() + POST_TIMEOUT_MS },
            onJpeg = { b -> onJpeg(b); checkPending() })   // 뒤 프레임이 JPEG 보다 먼저 다 모였을 수도 있다
        // 누른 뒤 흐름이 끊겨도 묶음을 넘기도록 시간 초과 확인
        handler?.postDelayed({ if (pendingJpegT != 0L) { pendingDeadline = 0L; checkPending() } }, POST_TIMEOUT_MS + 3000)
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
