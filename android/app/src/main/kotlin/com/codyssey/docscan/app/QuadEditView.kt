package com.codyssey.docscan.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import com.codyssey.docscan.P
import com.codyssey.docscan.Quad
import kotlin.math.hypot
import kotlin.math.min

/** 원본 사진 위에 사각형을 그리고, 꼭짓점을 끌어서 고칠 수 있게 한다 (좌표는 원본 픽셀). */
class QuadEditView @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {
    private var bitmap: Bitmap? = null
    private var imgW = 1; private var imgH = 1     // 원본(파이프라인 입력) 크기
    private val pts = Array(4) { floatArrayOf(0f, 0f) }
    private var hasQuad = false
    private var outline: List<P> = emptyList()   // (15차) 검출한 종이의 실제 외곽선 (곡선)
    private var drag = -1
    private val dst = RectF()
    // (15차) 확대·이동: 결과 화면이 좁아 외곽선을 못 본다는 지적이 있었다.
    private var zoom = 1f
    private var panX = 0f; private var panY = 0f
    private var lastX = 0f; private var lastY = 0f
    private var pinchStart = 0f; private var pinchZoom = 1f
    private val scale = android.view.ScaleGestureDetector(context,
        object : android.view.ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(d: android.view.ScaleGestureDetector): Boolean {
                val k = d.scaleFactor
                val z = (zoom * k).coerceIn(1f, 8f)
                if (z == zoom) return false
                zoomAt(d.focusX, d.focusY, z)
                return true
            }
        })
    private val gestures = android.view.GestureDetector(context,
        object : android.view.GestureDetector.SimpleOnGestureListener() {
            override fun onDown(e: MotionEvent) = true
            override fun onDoubleTap(e: MotionEvent): Boolean {
                // 두 번 탭: 맞춤(1배) ↔ 3배
                if (zoom > 1.01f) { zoom = 1f; panX = 0f; panY = 0f; invalidate() }
                else zoomAt(e.x, e.y, 3f)
                return true
            }
        })
    var onChanged: (() -> Unit)? = null

    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(224, 83, 61); strokeWidth = 5f; style = Paint.Style.STROKE }
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(50, 224, 83, 61); style = Paint.Style.FILL }
    private val handle = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; style = Paint.Style.FILL }
    private val handleEdge = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(224, 83, 61); strokeWidth = 4f; style = Paint.Style.STROKE }
    // 종이 외곽선: 앱이 종이의 실제 가장자리(휜 윗면·아랫면 포함)를 따고 있다는 것을 보여 준다.
    private val edge = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(34, 211, 238); strokeWidth = 4f; style = Paint.Style.STROKE }
    private val edgeShadow = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(110, 0, 0, 0); strokeWidth = 8f; style = Paint.Style.STROKE }

    /** preview: 화면 표시용으로 줄인 비트맵, w/h: 원본 크기. quad 가 null 이면 가장자리 안쪽 사각형으로 시작. */
    fun set(preview: Bitmap, w: Int, h: Int, quad: Quad?, paperOutline: List<P> = emptyList()) {
        bitmap = preview; imgW = w; imgH = h
        outline = paperOutline
        val q = quad ?: listOf(P(0.05 * w, 0.05 * h), P(0.95 * w, 0.05 * h), P(0.95 * w, 0.95 * h), P(0.05 * w, 0.95 * h))
        for (i in 0 until 4) { pts[i][0] = q[i].x.toFloat(); pts[i][1] = q[i].y.toFloat() }
        hasQuad = true
        invalidate()
    }

    fun quad(): Quad = pts.map { P(it[0].toDouble(), it[1].toDouble()) }

    private fun layoutRect() {
        val s = min(width.toFloat() / imgW, height.toFloat() / imgH) * zoom
        val dw = imgW * s; val dh = imgH * s
        val cx = width / 2f + panX; val cy = height / 2f + panY
        dst.set(cx - dw / 2, cy - dh / 2, cx + dw / 2, cy + dh / 2)
        // 확대한 상태에서 사진 중심이 화면 밖으로 나가지 않게 한다
        if (dst.width() > width) panX = panX.coerceIn(-(dst.width() - width) / 2, (dst.width() - width) / 2)
        else panX = 0f
        if (dst.height() > height) panY = panY.coerceIn(-(dst.height() - height) / 2, (dst.height() - height) / 2)
        else panY = 0f
        if (panX != cx - width / 2f || panY != cy - height / 2f) {
            dst.offset(width / 2f + panX - cx, height / 2f + panY - cy)
        }
    }

    /** 손가락 아래 (fx, fy) 에 있던 사진 점이 그대로 있도록 확대한다. */
    private fun zoomAt(fx: Float, fy: Float, z: Float) {
        if (imgW <= 0 || imgH <= 0) return
        val s0 = min(width.toFloat() / imgW, height.toFloat() / imgH) * zoom
        val left0 = width / 2f + panX - imgW * s0 / 2f
        val top0 = height / 2f + panY - imgH * s0 / 2f
        val xImg = (fx - left0) / s0; val yImg = (fy - top0) / s0
        zoom = z
        val s1 = min(width.toFloat() / imgW, height.toFloat() / imgH) * zoom
        panX = fx - xImg * s1 + imgW * s1 / 2f - width / 2f
        panY = fy - yImg * s1 + imgH * s1 / 2f - height / 2f
        if (zoom <= 1.001f) { zoom = 1f; panX = 0f; panY = 0f }
        invalidate()
    }

    fun resetZoom() { zoom = 1f; panX = 0f; panY = 0f; invalidate() }

    private fun toView(x: Float, y: Float) = floatArrayOf(dst.left + x / imgW * dst.width(), dst.top + y / imgH * dst.height())

    override fun onDraw(canvas: Canvas) {
        val b = bitmap ?: return
        layoutRect()
        canvas.drawBitmap(b, null, dst, null)
        if (!hasQuad) return
        val path = Path()
        pts.forEachIndexed { i, p -> val v = toView(p[0], p[1]); if (i == 0) path.moveTo(v[0], v[1]) else path.lineTo(v[0], v[1]) }
        path.close()
        canvas.drawPath(path, fill); canvas.drawPath(path, line)
        // 종이의 실제 외곽선(곡선)을 사각형 위에 그린다. 사각형이 종이를 감싸는 직선이므로, 종이 가장자리가
        // 휘어 있으면 두 선이 갈라진다 — 그 간격이 보정할 곡률이다. (사각형 아래에 그리면 반투명 채움에
        // 가려져 보이지 않는다.)
        if (outline.size >= 3) {
            val op = Path()
            outline.forEachIndexed { i, p ->
                val v = toView(p.x.toFloat(), p.y.toFloat())
                if (i == 0) op.moveTo(v[0], v[1]) else op.lineTo(v[0], v[1])
            }
            op.close()
            canvas.drawPath(op, edgeShadow); canvas.drawPath(op, edge)
        }
        val r = 18f * resources.displayMetrics.density / 2
        for (p in pts) { val v = toView(p[0], p[1]); canvas.drawCircle(v[0], v[1], r, handle); canvas.drawCircle(v[0], v[1], r, handleEdge) }
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (!hasQuad || bitmap == null) return false
        scale.onTouchEvent(e); gestures.onTouchEvent(e)
        layoutRect()
        // 화면 밖 꼭짓점(외삽)도 잡을 수 있도록 사진 밖 여백까지 허용한다
        val x = ((e.x - dst.left) / dst.width() * imgW).coerceIn(-0.5f * imgW, 1.5f * imgW)
        val y = ((e.y - dst.top) / dst.height() * imgH).coerceIn(-0.5f * imgH, 1.5f * imgH)
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                lastX = e.x; lastY = e.y
                parent?.requestDisallowInterceptTouchEvent(true)
                val tol = 40f * resources.displayMetrics.density
                var best = -1; var bd = Float.MAX_VALUE
                for (i in 0 until 4) {
                    val v = toView(pts[i][0], pts[i][1])
                    val d = hypot(v[0] - e.x, v[1] - e.y)
                    if (d < bd) { bd = d; best = i }
                }
                drag = if (bd <= tol) best else -1
                return true
            }
            MotionEvent.ACTION_POINTER_DOWN -> { drag = -1; lastX = e.x; lastY = e.y; return true }
            MotionEvent.ACTION_MOVE -> {
                if (e.pointerCount >= 2) return true          // 핀치는 ScaleGestureDetector 가 처리한다
                if (drag >= 0) { pts[drag][0] = x; pts[drag][1] = y; invalidate(); return true }
                if (zoom > 1.01f) {                           // 확대했으면 한 손가락으로 끈다
                    panX += e.x - lastX; panY += e.y - lastY
                    lastX = e.x; lastY = e.y
                    invalidate(); return true
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                if (drag >= 0) { drag = -1; onChanged?.invoke(); return true }
            }
        }
        return true
    }
}
