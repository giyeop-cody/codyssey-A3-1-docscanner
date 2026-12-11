package com.codyssey.docscan.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.util.AttributeSet
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.widget.ImageView
import kotlin.math.min

/**
 * (15차) 핀치로 확대·축소하고 한 손가락으로 끌어 옮기는 결과 미리보기.
 *
 * 결과 화면이 좁아서 외곽선·글자를 확인하기 어렵다는 지적이 있었다. 두 번 탭하면 맞춤(1배)과 2.5배를
 * 오간다. `Matrix` 로만 그리므로 (`ScaleType.MATRIX`) 처음에 맞춤 행렬을 스스로 계산한다.
 */
class ZoomImageView @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : ImageView(ctx, attrs) {
    private val m = Matrix()
    private var zoom = 1f
    private var lastX = 0f
    private var lastY = 0f

    private val scale = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(d: ScaleGestureDetector): Boolean {
            val k = d.scaleFactor
            if (zoom * k < 1f) return false                       // 맞춤보다 작아지지 않는다
            zoom *= k
            m.postScale(k, k, d.focusX, d.focusY)                  // 손가락 아래를 고정한다
            imageMatrix = m
            return true
        }
    })

    private val gestures = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
        override fun onDown(e: MotionEvent) = true
        override fun onDoubleTap(e: MotionEvent): Boolean {
            if (zoom > 1.01f) {
                fit()
            } else {
                val k = 2.5f
                zoom = k
                m.postScale(k, k, e.x, e.y)
                imageMatrix = m
            }
            return true
        }
    })

    /** 맞춤(1배) 행렬: 이미지를 뷰에 맞춰 가운데 놓는다. */
    private fun fit() {
        val d = drawable ?: return
        val iw = d.intrinsicWidth.toFloat(); val ih = d.intrinsicHeight.toFloat()
        if (iw <= 0 || ih <= 0) return
        val s = min(width / iw, height / ih)
        m.reset()
        m.postScale(s, s)
        m.postTranslate((width - iw * s) / 2f, (height - ih * s) / 2f)
        zoom = 1f
        imageMatrix = m
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        fit()
    }

    override fun setImageBitmap(bm: Bitmap?) {
        super.setImageBitmap(bm)
        setScaleType(ScaleType.MATRIX)
        post { fit() }
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        scale.onTouchEvent(e)
        gestures.onTouchEvent(e)
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                lastX = e.x; lastY = e.y
                parent?.requestDisallowInterceptTouchEvent(true)
            }
            MotionEvent.ACTION_MOVE -> if (e.pointerCount == 1) {
                m.postTranslate(e.x - lastX, e.y - lastY)
                lastX = e.x; lastY = e.y
                imageMatrix = m
            }
            MotionEvent.ACTION_POINTER_DOWN -> { lastX = e.x; lastY = e.y }
        }
        return true
    }

    fun resetZoom() = fit()
}
