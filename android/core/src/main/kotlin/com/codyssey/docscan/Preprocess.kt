package com.codyssey.docscan

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.round

/** 전처리 (docscan/preprocess.py). */
object Pre {
    fun odd(k: Int): Int { val kk = max(k, 1); return if (kk % 2 == 1) kk else kk + 1 }

    fun toGray(img: Mat): Mat {
        if (img.channels() == 1) return img.clone()
        return Mat().also { Imgproc.cvtColor(img, it, Imgproc.COLOR_BGR2GRAY) }
    }

    fun gaussianBlur(gray: Mat, ksize: Int): Mat {
        val k = odd(ksize)
        if (k <= 1) return gray.clone()
        return Mat().also { Imgproc.GaussianBlur(gray, it, Size(k.toDouble(), k.toDouble()), 0.0) }
    }

    /** 긴 변을 maxSide 로. scale: (작업 좌표) = scale * (원본 좌표). */
    fun resizeMax(img: Mat, maxSide: Int = 1000): Pair<Mat, Double> {
        val h = img.rows(); val w = img.cols()
        val s = maxSide / max(h, w).toDouble()
        if (s >= 1.0) return img.clone() to 1.0
        val out = Mat()
        Imgproc.resize(img, out, Size(round(w * s), round(h * s)), 0.0, 0.0, Imgproc.INTER_AREA)
        return out to s
    }

    /** 기법 A: 배경 나누기. I_flat = 255 * I / (G_sigma * close(I) + 1). */
    fun flattenDivide(gray: Mat, sigmaRatio: Double = 0.05, eps: Double = 1.0): Mat {
        val sigma = max(3.0, sigmaRatio * max(gray.rows(), gray.cols()))
        val k = odd(sigma.toInt())
        val closed = Mat()
        Imgproc.morphologyEx(gray, closed, Imgproc.MORPH_CLOSE,
            Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(k.toDouble(), k.toDouble())))
        val cf = Mat(); closed.convertTo(cf, CvType.CV_32F)
        val bg = Mat(); Imgproc.GaussianBlur(cf, bg, Size(0.0, 0.0), sigma)
        Core.add(bg, Scalar(eps), bg)
        val gf = Mat(); gray.convertTo(gf, CvType.CV_32F)
        val flat = Mat(); Core.divide(gf, bg, flat, 255.0)
        return MatIO.f32ToU8Trunc(flat)
    }

    /** 기법 B: 적응형 이진화. */
    fun flattenAdaptive(gray: Mat, block: Int = 51, c: Int = 10): Mat {
        val out = Mat()
        Imgproc.adaptiveThreshold(gray, out, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
            Imgproc.THRESH_BINARY, odd(max(block, 3)), c.toDouble())
        return out
    }

    /** 펴진 결과의 이진 스캔본 (평탄화 + 적응형 이진화). */
    fun scanBinarize(warped: Mat, blockRatio: Double = 1.0 / 30, c: Int = 12): Mat {
        var g = flattenDivide(toGray(warped), 0.03)
        val block = odd(max(15, (max(g.rows(), g.cols()) * blockRatio).toInt()))
        val b = Mat(); Imgproc.GaussianBlur(g, b, Size(3.0, 3.0), 0.0); g = b
        return flattenAdaptive(g, block, c)
    }
}
