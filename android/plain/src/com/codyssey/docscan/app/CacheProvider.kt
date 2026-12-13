package com.codyssey.docscan.app

import android.content.ContentProvider
import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.database.MatrixCursor
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.provider.OpenableColumns
import java.io.File
import java.io.FileNotFoundException

/** androidx FileProvider 대신 쓰는 작은 제공자: cache/capture, cache/share 아래 파일만 읽기·쓰기로 내준다. */
class CacheProvider : ContentProvider() {
    companion object {
        const val AUTHORITY = "com.codyssey.docscan.app.files"
        private val DIRS = setOf("capture", "share")

        fun uriFor(f: File): Uri = Uri.Builder().scheme("content").authority(AUTHORITY)
            .appendPath(f.parentFile!!.name).appendPath(f.name).build()
    }

    override fun onCreate() = true

    private fun fileOf(uri: Uri): File {
        val seg = uri.pathSegments
        if (seg.size != 2 || seg[0] !in DIRS || seg[1].contains("/") || seg[1].startsWith(".")) throw FileNotFoundException(uri.toString())
        val ctx: Context = context!!
        return File(File(ctx.cacheDir, seg[0]), seg[1])
    }

    override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor {
        val f = fileOf(uri)
        val m = if (mode.contains('w')) {
            f.parentFile?.mkdirs()
            ParcelFileDescriptor.MODE_READ_WRITE or ParcelFileDescriptor.MODE_CREATE or ParcelFileDescriptor.MODE_TRUNCATE
        } else ParcelFileDescriptor.MODE_READ_ONLY
        return ParcelFileDescriptor.open(f, m)
    }

    override fun query(uri: Uri, projection: Array<out String>?, selection: String?, args: Array<out String>?, sort: String?): Cursor {
        val f = fileOf(uri)
        val cols = projection ?: arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE)
        val row = cols.map { if (it == OpenableColumns.SIZE) f.length() as Any else if (it == OpenableColumns.DISPLAY_NAME) f.name else null }
        return MatrixCursor(cols, 1).apply { addRow(row.toTypedArray()) }
    }

    override fun getType(uri: Uri) = if (uri.lastPathSegment?.endsWith(".jpg") == true) "image/jpeg" else "application/octet-stream"
    override fun insert(uri: Uri, values: ContentValues?): Uri? = null
    override fun delete(uri: Uri, selection: String?, args: Array<out String>?) = 0
    override fun update(uri: Uri, values: ContentValues?, selection: String?, args: Array<out String>?) = 0
}
