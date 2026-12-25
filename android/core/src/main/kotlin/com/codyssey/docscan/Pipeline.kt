package com.codyssey.docscan

import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 파이프라인 (docscan/pipeline.py 의 Level 0/1 + 정밀화 + 원근 변환 + Level 2 종이 외곽선 곡선 +
 * Level 3 글줄 곡면 + Level 4 다중 프레임 시차 + 기본 후처리).
 * 싸고 확실한 방법부터 쓰고 게이트(사각형 검증 + 지지율·색 대비)를 통과하면 멈춘다.
 */
object Pipeline {
    const val BOW_SLACK = 0.05      // 처짐 측정 잡음 (같은 이미지를 다시 재 차이 수준)
    const val WORK_SIDE = 1000
    const val OUT_SIDE = 2000
    const val MV_BOW_OK = 1.0   // 이 아래면 곧다 (휜 것으로 보는 기준 2.0 의 절반)
    const val MV_TEXT_REFINE = true   // (20차) L5 뒤에 글줄 기반 2D 곡면(L4) 을 한 번 더 얹는다
    const val OUTLINE_MIN_AREA = 0.6  // (15차) 외곽 곡률 뒤 종이 면적이 이 비율 미만이면 파편이다

    class Detection(val quad: Quad?, val stage: String, val quality: Double, val valid: Boolean,
                    val reason: String, val paperMask: Mat?, val candidates: List<Candidate>,
                    val maskScale: Double = 1.0) {   // (15차) 종이 마스크 한 픽셀이 원본에서 몇 픽셀인가
        fun scaled(k: Double) = Detection(quad, stage, quality, valid, reason, paperMask, candidates, k)
    }

    class ScanResult(
        val detection: Detection,
        val paperWarped: ByteArray?,     // 펴진 좌표 종이 마스크 (0/1)
        val quad: Quad?,                 // 원본 좌표, 좌상-우상-우하-좌하
        val refine: Refine.Info?,
        val warped: Mat?,                // 원근 변환 결과 (긴 변 OUT_SIDE 이하)
        val clean: Mat?,                 // 후처리한 컬러
        val scan: Mat?,                  // 이진 스캔본
        val enhance: Enhance.Info?,
        val timings: Map<String, Long>,
        val level: Int = 1,
        val dewarp: Dewarp.Info? = null,          // Level 3 글줄 곡면 펴기 판단
        val boundary: Boundary.Info? = null,      // Level 2 종이 외곽선 곡선 보정 판단
        val multiview: MultiView.Result? = null,  // Level 4 시도 결과 (채택 여부는 mvAccepted)
        val mvAccepted: Boolean = false,
        val bow: Double? = null,                  // 결과의 글줄 휨 (높이 1000 기준, 줄이 3개 미만이면 null)
        val outline: Map<String, Any>? = null     // (15차) 외곽 곡률 단계의 판정 (적용 여부·이유·처짐)
    )

    /** 화면 테두리가 대부분 밝고 채도 낮은 종이 색인가 (문서만 꽉 차게 찍힌 경우). */
    fun paperLikeFrame(small: Mat, ring: Double = 0.04, frac: Double = 0.8): Boolean {
        val h = small.rows(); val w = small.cols()
        val r = max(2, (ring * min(h, w)).toInt())
        val hsv = Mat(); Imgproc.cvtColor(small, hsv, Imgproc.COLOR_BGR2HSV)
        val px = MatIO.bytes(hsv)
        var tot = 0; var ok = 0
        for (y in 0 until h) for (x in 0 until w) {
            if (!(y < r || y >= h - r || x < r || x >= w - r)) continue
            tot++
            val i = (y * w + x) * 3
            if (px[i + 1].u() < 40 && px[i + 2].u() > 170) ok++
        }
        return ok.toDouble() / tot >= frac
    }

    fun detectQuad(small: Mat, level: Int = 1, blurK: Int = 5, low: Int = 50, high: Int = 150): Detection {
        val h = small.rows(); val w = small.cols()
        val q0 = Detect.detectLevel0(small, blurK, low, high)
        if (level <= 0) {
            if (q0 == null) return Detection(null, "L0:none", 0.0, false, "no_4pt_contour", null, emptyList())
            val (ok, why) = Geo.validateQuad(q0, h, w)
            return Detection(q0, "L0:contour", 0.0, ok, why, null, emptyList())
        }
        val scorer = QuadScorer(small)
        if (q0 != null) {
            val c0 = scorer.evaluate(Candidate(q0, "contour"))
            if (c0.valid && c0.quality >= Detect.GATE_QUALITY)
                return Detection(q0, "L0:contour", c0.quality, true, "ok", null, listOf(c0))
        }
        var cands = Detect.scoreCandidates(Detect.level1Candidates(small, scorer, blurK, low, high), scorer)
        val (ranked, pmask) = Region.regionStage(small, cands, scorer)
        cands = ranked
        val good = cands.filter { it.valid }
        if (good.isNotEmpty() && good[0].combined >= Detect.GATE_QUALITY) {
            val c = good[0]
            return Detection(c.quad, "L1:${c.method}", c.combined, true, "ok", pmask, cands)
        }
        if (paperLikeFrame(small)) {
            val fq = listOf(P(0.0, 0.0), P(w - 1.0, 0.0), P(w - 1.0, h - 1.0), P(0.0, h - 1.0))
            return Detection(fq, "L1:full_frame", 0.0, true, "paper_fills_frame", pmask, cands)
        }
        if (good.isNotEmpty()) {
            val c = good[0]
            return Detection(c.quad, "L1:${c.method}(below_gate)", c.combined, false, "below_gate", pmask, cands)
        }
        return Detection(null, "L1:none", 0.0, false, "no_valid_candidate", pmask, cands)
    }

    /** 종이 마스크(작업 해상도)를 펴진 결과 좌표로 옮긴다. 화면 밖은 0. */
    fun paperInWarped(img: Mat, quad: Quad, maskSmall: Mat?, outH: Int, outW: Int): ByteArray? {
        if (maskSmall == null) return null
        val mf = Mat(); maskSmall.convertTo(mf, org.opencv.core.CvType.CV_32F)
        val up = Mat(); Imgproc.resize(mf, up, Size(img.cols().toDouble(), img.rows().toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
        val f = MatIO.floats(up)
        val m255 = MatIO.u8(ByteArray(f.size) { if (f[it] >= 0.5f) -1 else 0 }, img.rows(), img.cols())
        val (mw, _) = Geo.warp(m255, quad, interp = Imgproc.INTER_NEAREST, border = 0.0)
        val r = Mat(); Imgproc.resize(mw, r, Size(outW.toDouble(), outH.toDouble()), 0.0, 0.0, Imgproc.INTER_NEAREST)
        val b = MatIO.bytes(r)
        return ByteArray(b.size) { if (b[it].u() > 127) 1 else 0 }
    }

    /** 이미지 한 장: 검출 -> 원본 해상도 정밀화 -> 원근 변환 -> (선택) 기본 후처리. */
    fun scan(img: Mat, level: Int = 1, enhanceOutput: Boolean = true, aspectMode: String = "auto",
             relaxFaint: Boolean = true, onStage: ((String) -> Unit)? = null): ScanResult {
        val t = LinkedHashMap<String, Long>()
        var t0 = System.nanoTime()
        onStage?.invoke("문서 검출")
        val (small, s) = Pre.resizeMax(img, WORK_SIDE)
        val det = detectQuad(small, level).scaled(1.0 / s)
        t["detect"] = (System.nanoTime() - t0) / 1_000_000
        if (det.quad == null) return ScanResult(det, null, null, null, null, null, null, null, t)
        var quad = Geo.orderPoints(det.quad.scaled(1.0 / s))
        var rinfo: Refine.Info? = null
        if (level >= 1) {
            t0 = System.nanoTime()
            onStage?.invoke("꼭짓점 정밀화")
            val (q, i) = Refine.refineQuadFullres(img, quad); quad = q; rinfo = i
            t["refine"] = (System.nanoTime() - t0) / 1_000_000
        }
        return render(img, quad, det, rinfo, if (level >= 1 && enhanceOutput) det.paperMask else null,
            level >= 1 && enhanceOutput, aspectMode, relaxFaint, t,
            dewarp = level >= 4, boundary = level >= 3, outline = level >= 2, onStage = onStage)
    }

    /**
     * 주어진 사각형(원본 좌표)으로 원근 변환과 후처리만 한다. 앱에서 꼭짓점을 손으로 고친 뒤에도 쓴다
     * (그때는 검출의 종이 마스크가 맞지 않으므로 paperMaskSmall = null: 배경 띠를 색으로 추정한다).
     */
    fun render(img: Mat, quad0: Quad, det: Detection, rinfo: Refine.Info? = null, paperMaskSmall: Mat? = null,
               enhanceOutput: Boolean = true, aspectMode: String = "auto", relaxFaint: Boolean = true,
               t: MutableMap<String, Long> = LinkedHashMap(), dewarp: Boolean = false,
               boundary: Boolean = false, outline: Boolean = false, onStage: ((String) -> Unit)? = null,
               warpCache: Mat? = null): ScanResult {
        val quad = Geo.orderPoints(quad0)
        var t0 = System.nanoTime()
        onStage?.invoke("원근 변환")
        var wr: Mat = if (warpCache != null) warpCache else {
            val (warped, _) = Geo.warp(img, quad, mode = aspectMode)
            Pre.resizeMax(warped, OUT_SIDE).first
        }
        t["warp"] = (System.nanoTime() - t0) / 1_000_000
        var paperW = if (enhanceOutput) paperInWarped(img, quad, paperMaskSmall, wr.rows(), wr.cols()) else null
        var binfo: Boundary.Info? = null
        if (boundary && paperW != null) {   // Level 2: 종이 외곽선 곡선으로 휜 가장자리를 편다 (Boundary.kt)
            t0 = System.nanoTime()
            onStage?.invoke("경계 보정")
            try {   // (15차) 단계 격리: 어떤 단계도 전체 스캔을 죽이지 않는다
                val b = Boundary.warp(wr, paperW)
                binfo = b.info
                if (b.out != null && b.maps != null) {
                    val m = Mat(); Imgproc.remap(MatIO.u8(paperW, wr.rows(), wr.cols()), m,
                        b.maps.first, b.maps.second, Imgproc.INTER_NEAREST, org.opencv.core.Core.BORDER_REPLICATE)
                    paperW = MatIO.bytes(m)
                    wr = b.out
                }
            } catch (e: Throwable) { t["boundary_error"] = 1L }
            t["boundary"] = (System.nanoTime() - t0) / 1_000_000
        }
        var oinfo: Map<String, Any>? = null
        if (outline && paperW != null) {   // (13차) Level 2: 종이 외곽선의 곡률로 편다 (Outline.kt)
            t0 = System.nanoTime()
            onStage?.invoke("외곽 곡률")
            val pad = (0.06 * max(wr.rows(), wr.cols())).roundToInt()
            val ph = wr.rows() + 2 * pad; val pw = wr.cols() + 2 * pad
            val padded = Mat(ph, pw, wr.type(), org.opencv.core.Scalar.all(255.0))
            wr.copyTo(padded.submat(org.opencv.core.Rect(pad, pad, wr.cols(), wr.rows())))
            val pm = ByteArray(ph * pw)
            for (y in 0 until wr.rows()) for (x in 0 until wr.cols())
                pm[(y + pad) * pw + (x + pad)] = paperW!![y * wr.cols() + x]
            val r = try {   // (15차) 단계 격리
                Outline.dewarp(padded, pm, null)
            } catch (e: Throwable) { t["outline_error"] = 1L; null }
            if (r != null) {
            oinfo = r.info
            if (r.out != null && r.paper != null) {
                // 레벨 규칙: 임시 결과를 만들고, ① 글줄이 더 휘어지지 않고 ② 검증할 글줄이 있고 ③ 종이가 크게
                // 줄지 않았을 때만 아래 레벨 결과를 바꾼다. ③ 이 없어 644×883 페이지가 293×589 파편으로 바뀌어도
                // 채택됐다 (15차).
                val b0 = Dewarp.bow(Pre.scanBinarize(wr)); val b1 = Dewarp.bow(Pre.scanBinarize(r.out))
                val worse = b0 != null && b1 != null && b1 > b0 + BOW_SLACK
                // (35차) 검출이 유효하면 문턱을 폭의 1% 로: 평평한 종이는 외곽 곡률로 펴지 않는다.
                // 검출이 틀린 장은 외곽으로 자르는 것이 도와 예전 문턱(2 px)을 둔다 (pipeline._outline_ok flat_gate).
                val thr = if (det.valid) max(2.0, Boundary.FLAT_BEND * wr.cols()).toFloat() else 2f
                val shallow = max((r.info["d_top"] as? Float) ?: 0f, (r.info["d_bot"] as? Float) ?: 0f) < thr
                val n0 = paperW!!.count { it.toInt() != 0 }
                val n1 = r.paper!!.count { it.toInt() != 0 }
                val shrink = n0 > 0 && n1 < OUTLINE_MIN_AREA * n0
                if (!worse && !shallow && !shrink) { wr = r.out; paperW = r.paper }
                else oinfo = oinfo + mapOf("applied" to false, "reason" to when {
                    worse -> "bow_worse"; shallow -> "too_flat"; else -> "shrink"
                })
            }
            }
            t["outline"] = (System.nanoTime() - t0) / 1_000_000
        }
        var dinfo: Dewarp.Info? = null
        val level = if (dewarp) 4 else if (binfo?.applied == true) 3 else if (oinfo?.get("applied") == true) 2 else 1
        if (dewarp) {   // Level 4: 글줄이 곧게 펴지도록 2차원 곡면으로 다시 읽기 (교차검증으로 이득이 있을 때만)
            t0 = System.nanoTime()
            onStage?.invoke("글줄 펴기")
            var dw: Triple<Mat?, Pair<Mat, Mat>?, Dewarp.Info>? = null
            try {   // (15차) 단계 격리
                dw = Dewarp.dewarp(wr)
            } catch (e: Throwable) { t["dewarp_error"] = 1L }
            val out = dw?.first; val maps = dw?.second; val info = dw?.third
            dinfo = info
            if (out != null && maps != null) {
                paperW = paperW?.let { pw ->   // 종이 마스크도 같은 지도로 (out 은 wr 과 같은 크기)
                    val m = Mat(); Imgproc.remap(MatIO.u8(pw, wr.rows(), wr.cols()), m,
                        maps.first, maps.second, Imgproc.INTER_NEAREST, org.opencv.core.Core.BORDER_REPLICATE)
                    MatIO.bytes(m)
                }
                wr = out
            }
            t["dewarp"] = (System.nanoTime() - t0) / 1_000_000
        }
        val bow = if (dewarp) Dewarp.bow(Pre.scanBinarize(wr)) else null
        if (!enhanceOutput) return ScanResult(det, null, quad, rinfo, wr, null, Pre.scanBinarize(wr), null, t, level, dinfo,
                                              boundary = binfo, bow = bow, outline = oinfo)
        t0 = System.nanoTime()
        onStage?.invoke("후처리")
        val e = try {   // (15차) 단계 격리: 후처리가 죽으면 하지 않은 결과를 돌려준다
            Enhance.enhance(wr, paperW, relaxFaint = relaxFaint)
        } catch (ex: Throwable) {
            t["enhance_error"] = 1L
            Enhance.Result(wr.clone(), Pre.scanBinarize(wr), Enhance.Info())
        }
        t["enhance"] = (System.nanoTime() - t0) / 1_000_000
        return ScanResult(det, paperW, quad, rinfo, wr, e.clean, e.binary, e.info, t, level, dinfo, boundary = binfo, bow = bow,
                         outline = oinfo)
    }

    /** 가장 선명한 프레임 (라플라시안 분산, 가운데 절반에서: 앞뒤 프레임이 모두 있게). */
    fun sharpest(frames: List<Mat>): Int {
        val n = frames.size
        val lo = n / 4; val hi = max(n / 4 + 1, n - n / 4)
        return (lo until hi).maxByOrNull { i ->
            val (s, _) = Pre.resizeMax(frames[i], 800)
            val g = Mat(); if (s.channels() == 3) Imgproc.cvtColor(s, g, Imgproc.COLOR_BGR2GRAY) else s.copyTo(g)
            val l = Mat(); Imgproc.Laplacian(g, l, org.opencv.core.CvType.CV_64F)
            val m = org.opencv.core.MatOfDouble(); val sd = org.opencv.core.MatOfDouble(); org.opencv.core.Core.meanStdDev(l, m, sd)
            sd.toArray()[0].let { it * it }
        } ?: 0
    }

    /**
     * Level 4: 여러 프레임의 시차로 잰 3차원 곡면으로 편다. base = 같은 장면의 Level 3 결과 (사진 한 장 기준).
     * frames: 미리보기 흐름 프레임 (BGR, 같은 크기), ref: 사진과 같은 순간의 프레임, quadFrames: 프레임 좌표의 꼭짓점.
     * outImg / outScale: 결과를 고해상도 사진에서 읽는다 (사진 좌표 = 프레임 좌표 × outScale). focal: 프레임 해상도 초점거리 (px).
     * 관문을 못 넘거나 결과 글줄이 Level 3 보다 1.2 배 넘게, 그리고 MV_BOW_OK 보다 더 휘면 base 를 그대로 돌려준다 (multiview 에 근거).
     */
    fun scanMultiview(base: ScanResult, frames: List<Mat>, ref: Int, quadFrames: Quad, focal: Double? = null,
                      outImg: Mat? = null, outScale: Double = 1.0, enhanceOutput: Boolean = true, relaxFaint: Boolean = true): ScanResult {
        val t = LinkedHashMap(base.timings)
        var t0 = System.nanoTime()
        val q = Geo.orderPoints(quadFrames)
        val W0 = 0.5 * ((q[1] - q[0]).norm() + (q[2] - q[3]).norm()) * outScale
        val H0 = 0.5 * ((q[3] - q[0]).norm() + (q[2] - q[1]).norm()) * outScale
        val oh = (if (H0 >= W0) min(H0, OUT_SIDE.toDouble()) else min(H0, OUT_SIDE * H0 / W0)).roundToInt()
        val r = try { MultiView.dewarp(frames, ref, q, focal, outImg, outScale, oh) }
                catch (e: Exception) { MultiView.Result(null, false, "error: ${e.message}", emptyMap()) }
        t["multiview"] = (System.nanoTime() - t0) / 1_000_000
        val out0 = r.out
        if (out0 == null || !r.ok) return copyMv(base, r, false, base.bow, t)
        var out: Mat = out0
        // (20차) L5 출력에 글줄 기반 2D 곡면(L4) 을 한 번 더 얹는다 — "다시 갤러리에서 불러오면
        // 더 깔끔해진다" 는 사용자 관찰의 정체다. L5 의 깊이 모델은 B-spline(7) + 24 메시라 매끈한
        // 저차만 표현할 수 있어, 철부 근처나 모서리 말림 같은 고차 휨이 남는다. 글줄 모델은 다른 오차를
        // 가지므로 두 모델을 거치면 잔여 휨이 줄어든다 (scripts/residual_probe.py: bow 0.444 -> 0.200).
        // L4 는 라인이 모자라면 스스로 applied=false 를 돌려주므로 그대로 둔다.
        if (MV_TEXT_REFINE) {
            val (dw, _, di) = Dewarp.dewarp(out)
            if (di.applied && di.accepted && dw != null) {
                out.release(); out = dw
                t["text_refine"] = (System.nanoTime() - t0) / 1_000_000
            }
        }
        val b3s = Pre.scanBinarize(out)
        val bow3 = Dewarp.bow(b3s); val bow2 = base.bow
        val accept = bow3 == null || bow2 == null || bow3 <= max(1.2 * bow2 + 0.1, MV_BOW_OK)   // Level 3 는 휨 비교에서 늘 이기므로 실패만 거른다
        if (!accept) return copyMv(base, r, false, base.bow, t)
        if (!enhanceOutput) return ScanResult(base.detection, null, base.quad, base.refine, out, null, b3s, null, t, 5, base.dewarp, base.boundary, r, true, bow3)
        t0 = System.nanoTime()
        val e = Enhance.enhance(out, null, relaxFaint = relaxFaint)
        t["enhance"] = (System.nanoTime() - t0) / 1_000_000
        return ScanResult(base.detection, null, base.quad, base.refine, out, e.clean, e.binary, e.info, t, 5, base.dewarp, base.boundary, r, true, bow3)
    }

    private fun copyMv(b: ScanResult, r: MultiView.Result, acc: Boolean, bow: Double?, t: Map<String, Long>) =
        ScanResult(b.detection, b.paperWarped, b.quad, b.refine, b.warped, b.clean, b.scan, b.enhance, t, b.level, b.dewarp, b.boundary, r, acc, bow,
                   outline = b.outline)
}
