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
    var onChanged: (() -> Unit)? = null

    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(224, 83, 61); strokeWidth = 5f; style = Paint.Style.STROKE }
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(50, 224, 83, 61); style = Paint.Style.FILL }
    private val handle = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; style = Paint.Style.FILL }
    private val handleEdge = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(224, 83, 61); strokeWidth = 4f; style = Paint.Style.STROKE }
    // 종이 외곽선: 앱이 종이의 실제 가장자리(휜 윗면·아랫면 포함)를 따고 있다는 것을 보여 준다.
    private val edge = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(34, 211, 238); strokeWidth = 3f; style = Paint.Style.STROKE }
    private val edgeShadow = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(90, 0, 0, 0); strokeWidth = 6f; style = Paint.Style.STROKE }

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
        val s = min(width.toFloat() / imgW, height.toFloat() / imgH)
        val dw = imgW * s; val dh = imgH * s
        dst.set((width - dw) / 2, (height - dh) / 2, (width + dw) / 2, (height + dh) / 2)
    }

    private fun toView(x: Float, y: Float) = floatArrayOf(dst.left + x / imgW * dst.width(), dst.top + y / imgH * dst.height())

    override fun onDraw(canvas: Canvas) {
        val b = bitmap ?: return
        layoutRect()
        canvas.drawBitmap(b, null, dst, null)
        if (!hasQuad) return
        // 종이의 실제 외곽선(곡선)을 먼저 그린다. 사각형은 그 종이를 감싸는 직선 사각형이므로, 종이 가장자리가
        // 휘어 있으면 두 선이 갈라진다 — 그 간격이 보정할 곡률이다.
        if (outline.size >= 3) {
            val op = Path()
            outline.forEachIndexed { i, p ->
                val v = toView(p.x.toFloat(), p.y.toFloat())
                if (i == 0) op.moveTo(v[0], v[1]) else op.lineTo(v[0], v[1])
            }
            op.close()
            canvas.drawPath(op, edgeShadow); canvas.drawPath(op, edge)
        }
        val path = Path()
        pts.forEachIndexed { i, p -> val v = toView(p[0], p[1]); if (i == 0) path.moveTo(v[0], v[1]) else path.lineTo(v[0], v[1]) }
        path.close()
        canvas.drawPath(path, fill); canvas.drawPath(path, line)
        val r = 18f * resources.displayMetrics.density / 2
        for (p in pts) { val v = toView(p[0], p[1]); canvas.drawCircle(v[0], v[1], r, handle); canvas.drawCircle(v[0], v[1], r, handleEdge) }
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (!hasQuad || bitmap == null) return false
        layoutRect()
        // 화면 밖 꼭짓점(외삽)도 잡을 수 있도록 사진 밖 여백까지 허용한다
        val x = ((e.x - dst.left) / dst.width() * imgW).coerceIn(-0.5f * imgW, 1.5f * imgW)
        val y = ((e.y - dst.top) / dst.height() * imgH).coerceIn(-0.5f * imgH, 1.5f * imgH)
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val tol = 40f * resources.displayMetrics.density
                var best = -1; var bd = Float.MAX_VALUE
                for (i in 0 until 4) {
                    val v = toView(pts[i][0], pts[i][1])
                    val d = hypot(v[0] - e.x, v[1] - e.y)
                    if (d < bd) { bd = d; best = i }
                }
                drag = if (bd <= tol) best else -1
                if (drag >= 0) parent?.requestDisallowInterceptTouchEvent(true)
                return drag >= 0
            }
            MotionEvent.ACTION_MOVE -> if (drag >= 0) { pts[drag][0] = x; pts[drag][1] = y; invalidate(); return true }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> if (drag >= 0) { drag = -1; onChanged?.invoke(); return true }
        }
        return false
    }
}
