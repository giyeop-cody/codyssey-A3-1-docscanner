package com.codyssey.docscan.app

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.pdf.PdfDocument
import android.media.ExifInterface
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

/**
 * plain 판 ImageIO: API 23 android.jar 로 컴파일하므로 ImageDecoder(API 28) 대신 BitmapFactory + ExifInterface(경로)를 쓰고,
 * API 29 상수(RELATIVE_PATH, Downloads)는 문자열/URI 로 직접 적는다. 실행은 minSdk 29 이상.
 */
object ImageIO {
    const val MAX_INPUT = 3000
    private const val RELATIVE_PATH = "relative_path"                     // MediaStore.MediaColumns.RELATIVE_PATH (API 29)
    private val DOWNLOADS: Uri = Uri.parse("content://media/external/downloads")   // MediaStore.Downloads.EXTERNAL_CONTENT_URI

    /** URI 의 사진을 캐시로 복사한 뒤 줄여 읽고 EXIF 회전을 적용한다. */
    fun load(ctx: Context, uri: Uri): Bitmap {
        val tmp = File(ctx.cacheDir, "load.jpg")
        if (uri.authority != CacheProvider.AUTHORITY) {
            ctx.contentResolver.openInputStream(uri)!!.use { inp -> tmp.outputStream().use { inp.copyTo(it) } }
        }
        val f = if (uri.authority == CacheProvider.AUTHORITY) File(File(ctx.cacheDir, uri.pathSegments[0]), uri.pathSegments[1]) else tmp
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(f.path, bounds)
        var sample = 1
        while (max(bounds.outWidth, bounds.outHeight) / (sample * 2) >= MAX_INPUT) sample *= 2
        val opts = BitmapFactory.Options().apply { inSampleSize = sample; inPreferredConfig = Bitmap.Config.ARGB_8888 }
        var b = BitmapFactory.decodeFile(f.path, opts) ?: throw IllegalArgumentException("사진을 읽지 못했습니다")
        val s = MAX_INPUT.toFloat() / max(b.width, b.height)
        val m = Matrix()
        if (s < 1f) m.postScale(s, s)
        when (ExifInterface(f.path).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
            ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
        }
        if (!m.isIdentity) b = Bitmap.createBitmap(b, 0, 0, b.width, b.height, m, true)
        return b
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

    fun saveJpg(ctx: Context, b: Bitmap): Uri {
        val v = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "scan_${stamp()}.jpg")
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/DocScan")
        }
        val uri = ctx.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, v)!!
        ctx.contentResolver.openOutputStream(uri)!!.use { b.compress(Bitmap.CompressFormat.JPEG, 92, it) }
        return uri
    }

    fun savePdf(ctx: Context, b: Bitmap, widthPt: Int = 595): Uri {
        val doc = PdfDocument()
        val hPt = (widthPt.toDouble() * b.height / b.width).roundToInt()
        val page = doc.startPage(PdfDocument.PageInfo.Builder(widthPt, hPt, 1).create())
        page.canvas.drawBitmap(b, null, RectF(0f, 0f, widthPt.toFloat(), hPt.toFloat()), Paint(Paint.FILTER_BITMAP_FLAG))
        doc.finishPage(page)
        val v = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, "scan_${stamp()}.pdf")
            put(MediaStore.MediaColumns.MIME_TYPE, "application/pdf")
            put(RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/DocScan")
        }
        val uri = ctx.contentResolver.insert(DOWNLOADS, v)!!
        ctx.contentResolver.openOutputStream(uri)!!.use { doc.writeTo(it) }
        doc.close()
        return uri
    }

    fun shareFile(ctx: Context, b: Bitmap): File {
        val dir = File(ctx.cacheDir, "share").apply { mkdirs() }
        return File(dir, "scan_${stamp()}.jpg").also { f -> f.outputStream().use { b.compress(Bitmap.CompressFormat.JPEG, 92, it) } }
    }
}
