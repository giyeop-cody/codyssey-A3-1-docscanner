package com.codyssey.docscan.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.util.AttributeSet
import android.view.View
import com.codyssey.docscan.P
import com.codyssey.docscan.Quad
import kotlin.math.min

/**
 * (19차) 카메라 프리뷰 위에 검출한 꼭짓점만 그린다. 비트맵을 들지 않아 매 프레임 다시 그려도 가볍다.
 * 좌표는 분석 프레임 픽셀 — 프리뷰와 같은 '가운데 맞춤' 으로 그려야 겹친다.
 */
class QuadOverlayView @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {
    private var imgW = 1f
    private var imgH = 1f
    private var quad: Quad? = null
    private var state = 0            // 0 = 못 찾음, 1 = 확신 낮음, 2 = 정상

    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply { strokeWidth = 4f; style = Paint.Style.STROKE }
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val handle = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; style = Paint.Style.FILL }
    private val handleEdge = Paint(Paint.ANTI_ALIAS_FLAG).apply { strokeWidth = 3f; style = Paint.Style.STROKE }
    private val shadow = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(110, 0, 0, 0); strokeWidth = 8f; style = Paint.Style.STROKE
    }

    /** w/h: 분석 프레임 크기, q: 프레임 좌표의 꼭짓점(없으면 null), ok: 검출 확신. */
    fun update(w: Int, h: Int, q: Quad?, ok: Boolean) {
        imgW = w.toFloat(); imgH = h.toFloat(); quad = q
        state = when { q == null -> 0; ok -> 2; else -> 1 }
        val c = when (state) {
            2 -> Color.rgb(34, 211, 238)
            1 -> Color.rgb(245, 158, 11)
            else -> Color.rgb(224, 83, 61)
        }
        line.color = c
        fill.color = Color.argb(45, Color.red(c), Color.green(c), Color.blue(c))
        handleEdge.color = c
        contentDescription = when (state) {
            2 -> "문서를 찾았습니다"
            1 -> "확신이 낮습니다"
            else -> "문서를 찾지 못했습니다"
        }
        invalidate()
    }

    private fun fitRect(): floatArray {
        val s = min(width / imgW, height / imgH)
        val dw = imgW * s; val dh = imgH * s
        return floatArrayOf((width - dw) / 2f, (height - dh) / 2f, dw, dh)
    }

    private fun toView(x: Double, y: Double, r: FloatArray) =
        floatArrayOf(r[0] + x.toFloat() / imgW * r[2], r[1] + y.toFloat() / imgH * r[3])

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val q = quad ?: return
        val r = fitRect()
        val path = Path()
        q.forEachIndexed { i, p ->
            val v = toView(p.x, p.y, r)
            if (i == 0) path.moveTo(v[0], v[1]) else path.lineTo(v[0], v[1])
        }
        path.close()
        canvas.drawPath(path, shadow)
        canvas.drawPath(path, fill)
        canvas.drawPath(path, line)
        val rad = 14f * resources.displayMetrics.density
        q.forEach { p ->
            val v = toView(p.x, p.y, r)
            canvas.drawCircle(v[0], v[1], rad, handle)
            canvas.drawCircle(v[0], v[1], rad, handleEdge)
        }
    }
}
