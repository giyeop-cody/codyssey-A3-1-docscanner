package com.codyssey.docscan.app

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.graphics.pdf.PdfDocument
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.roundToInt

/** 비트맵 <-> OpenCV Mat(BGR), 사진 읽기, JPG/PDF 저장. */
object ImageIO {
    /** 파이프라인 입력 상한 (긴 변). 원본 해상도 정밀화가 큰 배열을 쓰므로 메모리를 위해 줄인다. */
    const val MAX_INPUT = 3000

    /** URI 의 사진을 읽는다. ImageDecoder 가 EXIF 회전을 적용하고, 긴 변이 MAX_INPUT 을 넘으면 줄여서 읽는다. */
    fun load(ctx: Context, uri: Uri): Bitmap {
        val src = ImageDecoder.createSource(ctx.contentResolver, uri)
        return ImageDecoder.decodeBitmap(src) { dec, info, _ ->
            val w = info.size.width; val h = info.size.height
            val s = MAX_INPUT.toDouble() / max(w, h)
            if (s < 1.0) dec.setTargetSize((w * s).roundToInt(), (h * s).roundToInt())
            dec.allocator = ImageDecoder.ALLOCATOR_SOFTWARE   // Utils.bitmapToMat 은 하드웨어 비트맵을 못 읽는다
            dec.isMutableRequired = true
        }.let { if (it.config != Bitmap.Config.ARGB_8888) it.copy(Bitmap.Config.ARGB_8888, false) else it }
    }

    fun toMat(b: Bitmap): Mat {
        val rgba = Mat(); Utils.bitmapToMat(b, rgba)
        return Mat().also { Imgproc.cvtColor(rgba, it, Imgproc.COLOR_RGBA2BGR) }
    }

    fun toBitmap(m: Mat): Bitmap {
        val rgba = Mat()
        Imgproc.cvtColor(m, rgba, if (m.channels() == 1) Imgproc.COLOR_GRAY2RGBA else Imgproc.COLOR_BGR2RGBA)
        val b = Bitmap.createBitmap(m.cols(), m.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, b)
        return b
    }

    fun preview(b: Bitmap, maxSide: Int = 1600): Bitmap {
        val s = maxSide.toFloat() / max(b.width, b.height)
        if (s >= 1f) return b
        return Bitmap.createBitmap(b, 0, 0, b.width, b.height, Matrix().apply { setScale(s, s) }, true)
    }

    private fun stamp() = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    /** Pictures/DocScan 에 JPG 로 저장한다. */
    fun saveJpg(ctx: Context, b: Bitmap): Uri {
        val v = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "scan_${stamp()}.jpg")
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/DocScan")
        }
        val uri = ctx.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, v)!!
        ctx.contentResolver.openOutputStream(uri)!!.use { b.compress(Bitmap.CompressFormat.JPEG, 92, it) }
        return uri
    }

    /** A4 비율과 상관없이 결과 크기 그대로 한 쪽짜리 PDF 를 Download/DocScan 에 저장한다 (72 dpi 기준 포인트). */
    fun savePdf(ctx: Context, b: Bitmap, widthPt: Int = 595): Uri {
        val doc = PdfDocument()
        val hPt = (widthPt.toDouble() * b.height / b.width).roundToInt()
        val page = doc.startPage(PdfDocument.PageInfo.Builder(widthPt, hPt, 1).create())
        page.canvas.drawBitmap(b, null, android.graphics.RectF(0f, 0f, widthPt.toFloat(), hPt.toFloat()),
            android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG))
        doc.finishPage(page)
        val v = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, "scan_${stamp()}.pdf")
            put(MediaStore.Downloads.MIME_TYPE, "application/pdf")
            put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/DocScan")
        }
        val uri = ctx.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, v)!!
        ctx.contentResolver.openOutputStream(uri)!!.use { doc.writeTo(it) }
        doc.close()
        return uri
    }

    /** 공유용 임시 파일 (FileProvider 캐시). */
    fun shareFile(ctx: Context, b: Bitmap): File {
        val dir = File(ctx.cacheDir, "share").apply { mkdirs() }
        return File(dir, "scan_${stamp()}.jpg").also { f -> f.outputStream().use { b.compress(Bitmap.CompressFormat.JPEG, 92, it) } }
    }
}
