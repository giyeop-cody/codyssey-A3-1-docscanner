package com.codyssey.docscan.verify

import com.codyssey.docscan.*
import org.opencv.imgcodecs.Imgcodecs

/** 후보 단계별 상위 목록 (Python 과 비교용). */
object Debug {
    fun fmt(c: Candidate) = "%-28s v=%s q=%.4f s=%.4f reg=%s %s".format(c.method, c.valid, c.quality, c.score,
        c.region?.let { "%.4f".format(it) } ?: "-", c.quad.joinToString(" ") { "(%.1f,%.1f)".format(it.x, it.y) })

    fun run(path: String) {
        val (small, _) = Pre.resizeMax(Imgcodecs.imread(path), Pipeline.WORK_SIDE)
        val scorer = QuadScorer(small)
        val raw = Detect.level1Candidates(small, scorer)
        println("counts: " + raw.groupBy { it.method.substringBefore(':') }.mapValues { it.value.size })
        val sc = Detect.scoreCandidates(raw, scorer)
        println("-- scored top 6"); sc.take(6).forEach { println(fmt(it)) }
        val m = Region.grabcutPaperMask(small, sc.first { it.valid }.quad)
        println("-- grabcut round 1: mask px=" + (m?.let { org.opencv.core.Core.countNonZero(it) } ?: 0))
        if (m != null) Region.quadsFromMask(m).forEach { q -> println("mask quad " + q.joinToString(" ") { "(%.1f,%.1f)".format(it.x, it.y) }) }
        val (rk, _) = Region.regionStage(small, sc, scorer)
        println("-- region top 6"); rk.take(6).forEach { println(fmt(it)) }
    }
}
