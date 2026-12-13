package com.codyssey.docscan.app

import android.net.Uri
import com.codyssey.docscan.Pipeline
import org.opencv.core.Mat

/**
 * (20차) 촬영 화면(LiveScanActivity) 이 처리까지 끝낸 결과를 MainActivity 에 넘기는 통로.
 * Mat 은 Intent 에 담을 수 없어 프로세스 안의 한 칸짜리 홀더를 쓴다 — 앱이 단일 흐름이라
 * 화면 사이가 짧아 이 정도로 충분하다.
 */
object ScanHolder {
    class Pending(val uri: Uri, val input: Mat, val result: Pipeline.ScanResult, val note: String)

    @Volatile
    var pending: Pending? = null

    fun take(uri: Uri): Pending? {
        val p = pending
        return if (p != null && p.uri == uri) { pending = null; p } else null
    }
}
