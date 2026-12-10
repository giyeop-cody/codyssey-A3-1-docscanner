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
        session = null; device = null; reader = null; opening = false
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
        try {
            @Suppress("DEPRECATION")
            cam.createCaptureSession(listOf(surface, jpeg), object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    if (device == null) return
                    session = s
                    val req = cam.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                        addTarget(surface)
                        set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                        set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                    }
                    try { s.setRepeatingRequest(req.build(), null, handler) } catch (e: Exception) { onError("미리보기 실패: ${e.message}") }
                }
                override fun onConfigureFailed(s: CameraCaptureSession) = onError("카메라 세션 구성 실패")
            }, handler)
        } catch (e: Exception) {
            onError("카메라 세션 실패: ${e.message}")
        }
    }

    /** 사진 한 장을 찍어 JPEG 바이트를 돌려준다 (카메라 스레드에서 호출됨). */
    fun capture(onJpeg: (ByteArray) -> Unit) {
        val cam = device; val s = session; val r = reader
        if (cam == null || s == null || r == null) return onError("카메라가 준비되지 않았습니다")
        r.setOnImageAvailableListener({ rd ->
            val img = rd.acquireLatestImage() ?: return@setOnImageAvailableListener
            try {
                val buf = img.planes[0].buffer
                val bytes = ByteArray(buf.remaining()).also { buf.get(it) }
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
