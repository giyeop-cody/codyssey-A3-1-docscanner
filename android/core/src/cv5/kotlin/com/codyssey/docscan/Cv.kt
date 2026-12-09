package com.codyssey.docscan

import org.opencv.core.Mat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.RotatedRect
import org.opencv.geometry.Geometry

/** OpenCV 5.x 호환층. OpenCV 5 는 윤곽선·기하 함수를 org.opencv.geometry.Geometry 로 옮겼다. */
object Cv {
    const val VERSION = 5
    val DIST_L2: Int get() = Geometry.DIST_L2
    fun contourArea(c: Mat): Double = Geometry.contourArea(c)
    fun arcLength(c: MatOfPoint2f, closed: Boolean): Double = Geometry.arcLength(c, closed)
    fun approxPolyDP(c: MatOfPoint2f, out: MatOfPoint2f, eps: Double, closed: Boolean) = Geometry.approxPolyDP(c, out, eps, closed)
    fun convexHull(c: MatOfPoint, idx: MatOfInt) = Geometry.convexHull(c, idx)
    fun minAreaRect(c: MatOfPoint2f): RotatedRect = Geometry.minAreaRect(c)
    fun boxPoints(r: RotatedRect, out: Mat) = Geometry.boxPoints(r, out)
    fun getPerspectiveTransform(src: Mat, dst: Mat): Mat = Geometry.getPerspectiveTransform(src, dst)
}
