package com.codyssey.docscan

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * (22차 이식) 표 칸의 옅은 음영 — Python docscan/cells.py 와 같다.
 *
 * 표의 가는 선 양쪽 밝기 비(log 차)는 조명이 선 폭 안에서 거의 같으므로 두 칸 반사율의 비다. 칸을 마디로, 선을 사이로
 * 하는 그래프에서 최소제곱으로 칸마다 log 반사율을 푼다. 기준은 '풀린 반사율이 가장 밝은 넓은 영역' (= 종이) 이다:
 * 밝기 중앙값(조명을 탄다)으로 고르면 밝게 비친 옅은 회색 칸이 기준이 되어 그 칸이 지워졌다 (22차).
 * 조명 추정(닫힘)은 넓은 옅은 칸을 조명으로 삼키므로 (0.95 회색 칸 → 흰색) 이 경로로 따로 살린다.
 */
object Cells {
    const val LINE_LEN = 0.05
    const val SHORT_LEN = 0.015
    const val GAP = 0.012
    const val INK_LOCAL = 0.88
    const val CELL_MIN = 0.0006
    const val CELL_MAX = 0.2
    const val CELL_TONE = 0.025
    const val CELL_DARK = 0.6
    const val SPREAD = 0.03
    const val PAIR_MIN = 8
    const val SCALE = 0.5

    /** labels: 원래 크기 h*w (0 = 음영 칸 아님, i = colors[i-1]), colors: 칸별 BGR 반사율 (0..1). */
    class Result(val labels: IntArray, val colors: List<FloatArray>, val cells: Int)

    private fun ones(h: Int, w: Int): Mat = Mat.ones(h, w, CvType.CV_8U)
    private fun odd(v: Int) = v or 1

    fun tableCells(img: Mat): Result {
        val h = img.rows(); val w = img.cols()
        val empty = Result(IntArray(h * w), emptyList(), 0)
        val sm = Mat()
        Imgproc.resize(img, sm, Size(max(8, (w * SCALE).toInt()).toDouble(), max(8, (h * SCALE).toInt()).toDouble()),
            0.0, 0.0, Imgproc.INTER_AREA)
        val sh = sm.rows(); val sw = sm.cols(); val n = sh * sw
        val L = max(sh, sw)
        val gM = Mat(); Imgproc.cvtColor(sm, gM, Imgproc.COLOR_BGR2GRAY)
        val gF = Mat(); gM.convertTo(gF, CvType.CV_32F)
        val k = odd((0.03 * L).toInt())
        val blur = Mat(); Imgproc.blur(gF, blur, Size(k.toDouble(), k.toDouble()))
        val g = MatIO.floats(gF); val gb = MatIO.floats(blur)
        val ink = ByteArray(n) { if (g[it] < INK_LOCAL * gb[it]) 1 else 0 }
        // 굵은 어두운 덩어리(그림자 띠, 집게, 진한 면)는 선 후보에서 뺀다
        val thM = Mat(); Imgproc.morphologyEx(MatIO.u8(ink, sh, sw), thM, Imgproc.MORPH_OPEN, ones(5, 5))
        Imgproc.dilate(thM, thM, ones(3, 3))
        val th = MatIO.bytes(thM)
        for (i in 0 until n) if (th[i].toInt() != 0) ink[i] = 0
        val inkM = MatIO.u8(ink, sh, sw)
        val nl = max(9, (LINE_LEN * L).toInt())
        val gap = odd(max(3, (GAP * L).toInt()))
        val inkh = Mat(); Imgproc.morphologyEx(inkM, inkh, Imgproc.MORPH_CLOSE, ones(1, gap))
        val inkv = Mat(); Imgproc.morphologyEx(inkM, inkv, Imgproc.MORPH_CLOSE, ones(gap, 1))
        val hlM = Mat(); Imgproc.morphologyEx(inkh, hlM, Imgproc.MORPH_OPEN, ones(1, nl))
        val vlM = Mat(); Imgproc.morphologyEx(inkv, vlM, Imgproc.MORPH_OPEN, ones(nl, 1))
        val hl = MatIO.bytes(hlM); val vl = MatIO.bytes(vlM)
        // 두 긴 선을 잇는 짧은 곧은 선만 표의 선으로 인정한다
        val ns = max(5, (SHORT_LEN * L).toInt())
        for (pass in 0..1) {
            val longB = if (pass == 0) hl else vl
            val src = if (pass == 0) inkv else inkh
            val ker = if (pass == 0) ones(ns, 1) else ones(1, ns)
            val shortM = Mat(); Imgproc.morphologyEx(src, shortM, Imgproc.MORPH_OPEN, ker)
            val nearM = Mat(); Imgproc.dilate(MatIO.u8(longB, sh, sw), nearM, ones(5, 5))
            val near = MatIO.bytes(nearM)
            val lab = Mat(); val st = Mat(); val cen = Mat()
            val m = Imgproc.connectedComponentsWithStats(shortM, lab, st, cen, 8, CvType.CV_32S)
            val cc = IntArray(n); lab.get(0, 0, cc)
            val sa = IntArray(m * 5); st.get(0, 0, sa)
            val okc = BooleanArray(m)
            for (i in 1 until m) {
                val x = sa[5 * i]; val y = sa[5 * i + 1]; val ww = sa[5 * i + 2]; val hh = sa[5 * i + 3]
                fun nr(yy: Int, xx: Int) = near[yy * sw + xx].toInt() != 0
                okc[i] = if (pass == 0) {
                    ww <= 6 && (x until x + ww).any { nr(y, it) } && (x until x + ww).any { nr(y + hh - 1, it) }
                } else {
                    hh <= 6 && (y until y + hh).any { nr(it, x) } && (y until y + hh).any { nr(it, x + ww - 1) }
                }
            }
            val dst = if (pass == 0) vl else hl
            for (i in 0 until n) if (okc[cc[i]]) dst[i] = 1
        }
        var anyH = false; var anyV = false
        for (i in 0 until n) { if (hl[i].toInt() != 0) anyH = true; if (vl[i].toInt() != 0) anyV = true }
        if (!(anyH && anyV)) return empty
        val linesM = Mat(); Imgproc.dilate(MatIO.u8(ByteArray(n) { if (hl[it].toInt() != 0 || vl[it].toInt() != 0) 1 else 0 }, sh, sw),
            linesM, ones(3, 3))
        val lines = MatIO.bytes(linesM)
        val labM = Mat()
        val nreg = Imgproc.connectedComponents(MatIO.u8(ByteArray(n) { if (lines[it].toInt() == 0) 1 else 0 }, sh, sw),
            labM, 4, CvType.CV_32S)
        val lab = IntArray(n); labM.get(0, 0, lab)
        // 글자를 지운 밝기 (글자 획보다 큰 닫힘)
        val ks = odd(max(3, (0.012 * L).toInt()))
        val tfM = Mat(); Imgproc.morphologyEx(sm, tfM, Imgproc.MORPH_CLOSE,
            Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(ks.toDouble(), ks.toDouble())))
        val tf = MatIO.bytes(tfM)
        val lg = FloatArray(n * 3) { ln(tf[it].u() + 1f) }
        // 선 양쪽 표본: 가로선은 위·아래, 세로선은 왼·오른쪽으로 d 만큼 떨어진 점. 키 (lo, hi) 마다 x_lo - x_hi 를 모은다
        val groups = HashMap<Long, ArrayList<FloatArray>>()
        for (pass in 0..1) {
            val mask = if (pass == 0) hl else vl
            val dy = if (pass == 0) 1 else 0; val dx = 1 - dy
            var idx = 0
            for (p in 0 until n) {
                if (mask[p].toInt() == 0) continue
                if (idx++ % 2 != 0) continue                          // ys[::2]
                val ys = p / sw; val xs = p % sw
                for (d in 2 until 8) {
                    val y0 = ys - d * dy; val x0 = xs - d * dx; val y1 = ys + d * dy; val x1 = xs + d * dx
                    if (y0 < 0 || x0 < 0 || y1 >= sh || x1 >= sw) continue
                    val a = lab[y0 * sw + x0]; val b = lab[y1 * sw + x1]
                    if (a <= 0 || b <= 0 || a == b) continue
                    val i0 = y0 * sw + x0; val i1 = y1 * sw + x1
                    val sgn = if (a < b) 1f else -1f
                    val v = FloatArray(3) { c -> sgn * (lg[3 * i0 + c] - lg[3 * i1 + c]) }
                    val key = min(a, b).toLong() * nreg + max(a, b)
                    groups.getOrPut(key) { ArrayList() }.add(v)
                    break
                }
            }
        }
        if (groups.isEmpty()) return empty
        data class Row(val a: Int, val b: Int, val d: DoubleArray, val c: Int)
        val rows = ArrayList<Row>()
        val spread = HashMap<Int, Double>()
        for (key in groups.keys.sorted()) {
            val seg = groups[key]!!
            if (seg.size < PAIR_MIN) continue
            val a = (key / nreg).toInt(); val b = (key % nreg).toInt()
            val med = DoubleArray(3) { c -> Stats.median(FloatArray(seg.size) { seg[it][c] }) }
            val mean = FloatArray(seg.size) { (seg[it][0] + seg[it][1] + seg[it][2]) / 3f }
            val q = Stats.percentile(mean, 75.0) - Stats.percentile(mean, 25.0)
            // (24차) 섞인 쌍(선을 따라 비가 고르지 않음)은 풀이에 넣지 않고, 영역은 모든 쌍이 섞였을 때만 섞인 영역이다
            if (q <= SPREAD) rows.add(Row(a, b, med, seg.size))
            for (r in intArrayOf(a, b)) spread[r] = min(spread[r] ?: Double.POSITIVE_INFINITY, q)
        }
        if (rows.isEmpty()) return empty
        val areas = IntArray(nreg)
        for (i in 0 until n) areas[lab[i]]++
        areas[0] = 0
        val total = n.toDouble()
        // 처음 기준: 넓은 영역 중 밝기 중앙값이 가장 밝은 곳 (나중에 풀린 반사율로 다시 잡는다)
        var anchor = -1; var bestMed = Double.NEGATIVE_INFINITY
        run {
            val big = (1 until nreg).filter { areas[it] > 0.02 * total }
            if (big.isNotEmpty()) {
                val vals = HashMap<Int, ArrayList<Float>>()
                for (r in big) vals[r] = ArrayList()
                for (i in 0 until n) vals[lab[i]]?.add((lg[3 * i] + lg[3 * i + 1] + lg[3 * i + 2]) / 3f)
                for (r in big) {
                    val md = Stats.median(vals[r]!!.toFloatArray())
                    if (md > bestMed) { bestMed = md; anchor = r }
                }
            } else anchor = (1 until nreg).maxByOrNull { areas[it] } ?: 1
        }
        val used = (rows.flatMap { listOf(it.a, it.b) } + anchor).toSortedSet().toList()
        val idx = HashMap<Int, Int>(); used.forEachIndexed { i, r -> idx[r] = i }
        val nu = used.size
        // 정규방정식 (A^T A) x = A^T B, 기준 행 가중 100 (x_anchor = 0). 이어지지 않은 칸 때문에 작은 릿지를 더한다.
        val ata = DoubleArray(nu * nu)
        val atb = Array(3) { DoubleArray(nu) }
        for (r in rows) {
            val wgt = sqrt(r.c.toDouble())
            val ia = idx[r.a]!!; val ib = idx[r.b]!!
            val w2 = wgt * wgt
            ata[ia * nu + ia] += w2; ata[ib * nu + ib] += w2
            ata[ia * nu + ib] -= w2; ata[ib * nu + ia] -= w2
            for (c in 0 until 3) { atb[c][ia] += w2 * r.d[c]; atb[c][ib] -= w2 * r.d[c] }
        }
        val ian = idx[anchor]!!
        ata[ian * nu + ian] += 100.0 * 100.0
        for (i in 0 until nu) ata[i * nu + i] += 1e-9
        val sol = ArrayList<DoubleArray>()
        for (c in 0 until 3) sol.add(Lin.solveSym(ata, atb[c], nu) ?: return empty)
        var x = sol.toTypedArray()
        // 기준과 이어진 칸만 믿는다
        val adj = HashMap<Int, HashSet<Int>>()
        for (r in rows) { adj.getOrPut(r.a) { HashSet() }.add(r.b); adj.getOrPut(r.b) { HashSet() }.add(r.a) }
        val seen = hashSetOf(anchor); val stack = ArrayDeque(listOf(anchor))
        while (stack.isNotEmpty()) for (v in adj[stack.removeLast()] ?: emptySet<Int>()) if (seen.add(v)) stack.addLast(v)
        // (22차) 이어진 넓은 영역 중 풀린 반사율이 가장 밝은 쪽(= 종이)으로 기준을 다시 잡는다
        val bigSeen = used.filter { it in seen && areas[it] > 0.02 * total }
        if (bigSeen.isNotEmpty()) {
            val top = bigSeen.maxByOrNull { r -> (x[0][idx[r]!!] + x[1][idx[r]!!] + x[2][idx[r]!!]) / 3 }!!
            if (top != anchor) {
                val it0 = idx[top]!!
                x = Array(3) { c -> val off = x[c][it0]; DoubleArray(nu) { x[c][it] - off } }
                anchor = top
            }
        }
        val sel = IntArray(nreg)
        val colors = ArrayList<FloatArray>()
        for (r in used) {
            if (r == anchor || r !in seen) continue
            val R = DoubleArray(3) { c -> exp(x[c][idx[r]!!]) }
            if (!(CELL_MIN * total <= areas[r] && areas[r] <= CELL_MAX * total)) continue
            val rmin = R.min(); val rmax = R.max()
            if (1 - rmin < CELL_TONE || rmax > 1.05 || rmin < CELL_DARK || (spread[r] ?: 0.0) > SPREAD) continue
            colors.add(FloatArray(3) { c -> R[c].coerceIn(0.0, 1.0).toFloat() })
            sel[r] = colors.size
        }
        if (colors.isEmpty()) return empty
        // 칸이 화면 테두리에 닿으면 표 칸이 아니다
        val m = IntArray(n) { sel[lab[it]] }
        val touch = BooleanArray(colors.size + 1)
        for (yy in 0 until sh) for (xx in 0 until sw) {
            val v = m[yy * sw + xx]
            if (v != 0 && (yy == 0 || xx == 0 || yy == sh - 1 || xx == sw - 1)) touch[v] = true
        }
        for (i in 0 until n) if (touch[m[i]]) m[i] = 0
        // 원래 크기로 (INTER_NEAREST 와 같은 좌표: floor(x * sw / w))
        val full = IntArray(h * w)
        val present = HashSet<Int>()
        for (yy in 0 until h) {
            val sy = min(sh - 1, (yy * sh.toDouble() / h).toInt())
            for (xx in 0 until w) {
                val v = m[sy * sw + min(sw - 1, (xx * sw.toDouble() / w).toInt())]
                full[yy * w + xx] = v
                if (v != 0) present.add(v)
            }
        }
        return Result(full, colors, present.size)
    }
}
