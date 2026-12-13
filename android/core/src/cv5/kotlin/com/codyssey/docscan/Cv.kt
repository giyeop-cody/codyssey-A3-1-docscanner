package com.codyssey.docscan

import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.MatOfPoint3f
import org.opencv.core.RotatedRect
import org.opencv.geometry.Geometry

/** OpenCV 5.x 호환층. OpenCV 5 는 윤곽선·기하 함수를 org.opencv.geometry.Geometry 로 옮겼다. */
private typealias GEO = org.opencv.geometry.Geometry
private typealias FEAT = org.opencv.features.Features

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

    // (12차) Level 3: 특징점 추적과 다시점 기하
    fun goodFeaturesToTrack(img: Mat, out: MatOfPoint, maxCorners: Int, quality: Double, minDist: Double, mask: Mat, block: Int) =
        FEAT.goodFeaturesToTrack(img, out, maxCorners, quality, minDist, mask, block)
    fun findHomography(src: MatOfPoint2f, dst: MatOfPoint2f, method: Int, thr: Double): Mat = GEO.findHomography(src, dst, method, thr)
    fun findEssentialMat(p1: Mat, p2: Mat, K: Mat, method: Int, prob: Double, thr: Double, mask: Mat): Mat =
        GEO.findEssentialMat(p1, p2, K, method, prob, thr, 1000, mask)
    fun recoverPose(E: Mat, p1: Mat, p2: Mat, K: Mat, R: Mat, t: Mat, mask: Mat): Int = GEO.recoverPose(E, p1, p2, K, R, t, mask)
    fun decomposeHomographyMat(H: Mat, K: Mat, Rs: MutableList<Mat>, ts: MutableList<Mat>, ns: MutableList<Mat>): Int =
        GEO.decomposeHomographyMat(H, K, Rs, ts, ns)
    fun triangulatePoints(P1: Mat, P2: Mat, x1: Mat, x2: Mat, out4: Mat) = GEO.triangulatePoints(P1, P2, x1, x2, out4)
    fun solvePnPRansac(obj: MatOfPoint3f, img: MatOfPoint2f, K: Mat, rvec: Mat, tvec: Mat, reproj: Float): Boolean =
        GEO.solvePnPRansac(obj, img, K, MatOfDouble(), rvec, tvec, false, 100, reproj, 0.99, Mat(), GEO.SOLVEPNP_ITERATIVE)
    fun rodrigues(src: Mat, dst: Mat) = GEO.Rodrigues(src, dst)
    fun estimateAffinePartial2D(from: Mat, to: Mat): Mat = GEO.estimateAffinePartial2D(from, to, Mat(), GEO.LMEDS)
    val RANSAC: Int get() = GEO.RANSAC
    val LMEDS: Int get() = GEO.LMEDS
}
