package com.codyssey.docscan

import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.min

/**
 * 1단계 파이프라인 (docscan/pipeline.py 의 Level 0/1 + 정밀화 + 원근 변환 + 기본 후처리).
 * 싸고 확실한 방법부터 쓰고 게이트(사각형 검증 + 지지율·색 대비)를 통과하면 멈춘다.
 */
object Pipeline {
    const val WORK_SIDE = 1000
    const val OUT_SIDE = 2000

    class Detection(val quad: Quad?, val stage: String, val quality: Double, val valid: Boolean,
                    val reason: String, val paperMask: Mat?, val candidates: List<Candidate>)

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
             relaxFaint: Boolean = true): ScanResult {
        val t = LinkedHashMap<String, Long>()
        var t0 = System.nanoTime()
        val (small, s) = Pre.resizeMax(img, WORK_SIDE)
        val det = detectQuad(small, level)
        t["detect"] = (System.nanoTime() - t0) / 1_000_000
        if (det.quad == null) return ScanResult(det, null, null, null, null, null, null, null, t)
        var quad = Geo.orderPoints(det.quad.scaled(1.0 / s))
        var rinfo: Refine.Info? = null
        if (level >= 1) {
            t0 = System.nanoTime()
            val (q, i) = Refine.refineQuadFullres(img, quad); quad = q; rinfo = i
            t["refine"] = (System.nanoTime() - t0) / 1_000_000
        }
        return render(img, quad, det, rinfo, if (level >= 1 && enhanceOutput) det.paperMask else null,
            level >= 1 && enhanceOutput, aspectMode, relaxFaint, t)
    }

    /**
     * 주어진 사각형(원본 좌표)으로 원근 변환과 후처리만 한다. 앱에서 꼭짓점을 손으로 고친 뒤에도 쓴다
     * (그때는 검출의 종이 마스크가 맞지 않으므로 paperMaskSmall = null: 배경 띠를 색으로 추정한다).
     */
    fun render(img: Mat, quad0: Quad, det: Detection, rinfo: Refine.Info? = null, paperMaskSmall: Mat? = null,
               enhanceOutput: Boolean = true, aspectMode: String = "auto", relaxFaint: Boolean = true,
               t: MutableMap<String, Long> = LinkedHashMap()): ScanResult {
        val quad = Geo.orderPoints(quad0)
        var t0 = System.nanoTime()
        val (warped, _) = Geo.warp(img, quad, mode = aspectMode)
        val (wr, _) = Pre.resizeMax(warped, OUT_SIDE)
        t["warp"] = (System.nanoTime() - t0) / 1_000_000
        if (!enhanceOutput) return ScanResult(det, null, quad, rinfo, wr, null, Pre.scanBinarize(wr), null, t)
        t0 = System.nanoTime()
        val paperW = paperInWarped(img, quad, paperMaskSmall, wr.rows(), wr.cols())
        val e = Enhance.enhance(wr, paperW, relaxFaint = relaxFaint)
        t["enhance"] = (System.nanoTime() - t0) / 1_000_000
        return ScanResult(det, paperW, quad, rinfo, wr, e.clean, e.binary, e.info, t)
    }
}
