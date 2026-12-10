package com.codyssey.docscan

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.MatOfPoint3f
import org.opencv.core.Point
import org.opencv.core.Point3
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Level 3: 여러 프레임의 시차로 종이의 3차원 모양을 재고 펴기 (docscan/multiview.py 를 옮김).
 * 추적(KLT) -> 시차 확인 -> 번들 조정(자세 + 점마다 역깊이) -> B-스플라인 깊이 곡면 -> 등거리 펼치기 -> remap.
 * 번들 조정은 점 변수를 Schur 보수로 소거해 (6F × 6F) 계만 푼다 (Python 은 전체 계를 그대로 풀었다; 해는 같다).
 */
object MultiView {
    const val FOCAL = 1.2
    const val MAX_TRACKS = 900
    const val FB_MAX = 0.7
    const val MIN_TRACKS = 60
    const val MIN_PARALLAX = 0.5
    const val BA_ITERS = 150
    const val HUBER = 1.0
    const val SPLINE_N = 7
    const val SPLINE_SMOOTH = 0.003
    const val MESH = 24
    const val WORK_SIDE = 1200
    const val GATE_BA_RMS = 0.6
    const val GATE_CORNER = 0.02
    const val GATE_STRAIN = 0.01
    const val MAX_FRAMES = 6

    class Intr(val f: Double, val cx: Double, val cy: Double) {
        fun mat(): Mat = Mat(3, 3, CvType.CV_64F).also { it.put(0, 0, f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0) }
    }

    fun intrinsics(w: Int, h: Int, focal: Double? = null) = Intr(focal ?: FOCAL * max(w, h), (w - 1) / 2.0, (h - 1) / 2.0)

    /** 점 묶음: 기준 프레임 좌표 x (N), 다른 프레임 관측 obs[k] (N, 실패는 NaN). 좌표는 [x0,y0,x1,y1,...]. */
    class Tracks(val x: DoubleArray, val obs: List<DoubleArray>) {
        val n get() = x.size / 2
        fun subset(keep: BooleanArray): Tracks {
            val idx = keep.indices.filter { keep[it] }
            fun pick(a: DoubleArray) = DoubleArray(idx.size * 2) { val i = idx[it / 2]; a[2 * i + it % 2] }
            return Tracks(pick(x), obs.map { pick(it) })
        }
        fun ok(k: Int, i: Int) = !obs[k][2 * i].isNaN()
    }

    // ------------------------------------------------------------------ 1. 추적

    fun track(refGray: Mat, others: List<Mat>, region: Mat, maxPts: Int = MAX_TRACKS): Tracks {
        val h = refGray.rows(); val w = refGray.cols()
        val md = max(4, (0.008 * max(h, w)).toInt())
        val corners = MatOfPoint()
        Cv.goodFeaturesToTrack(refGray, corners, maxPts, 0.005, md.toDouble(), region, 7)
        val pts = corners.toArray()
        if (pts.isEmpty()) return Tracks(DoubleArray(0), emptyList())
        val p0 = MatOfPoint2f(*pts.map { Point(it.x, it.y) }.toTypedArray())
        val crit = TermCriteria(TermCriteria.EPS + TermCriteria.COUNT, 40, 0.01)
        val n = pts.size
        val x = DoubleArray(2 * n) { if (it % 2 == 0) pts[it / 2].x else pts[it / 2].y }
        val obs = others.map { g ->
            val p1 = MatOfPoint2f(); val st = MatOfByte(); val err = MatOfFloat()
            Video.calcOpticalFlowPyrLK(refGray, g, p0, p1, st, err, Size(25.0, 25.0), 4, crit)
            val pb = MatOfPoint2f(); val st2 = MatOfByte()
            Video.calcOpticalFlowPyrLK(g, refGray, p1, pb, st2, MatOfFloat(), Size(25.0, 25.0), 4, crit)
            val a1 = p1.toArray(); val ab = pb.toArray(); val s1 = st.toArray(); val s2 = st2.toArray()
            val o = DoubleArray(2 * n) { Double.NaN }
            for (i in 0 until n) {
                val ok = s1[i].toInt() == 1 && s2[i].toInt() == 1 && hypot(ab[i].x - x[2 * i], ab[i].y - x[2 * i + 1]) < FB_MAX &&
                    a1[i].x >= 0 && a1[i].x < g.cols() && a1[i].y >= 0 && a1[i].y < g.rows()
                if (ok) { o[2 * i] = a1[i].x; o[2 * i + 1] = a1[i].y }
            }
            o
        }
        return Tracks(x, obs)
    }

    private fun mop(a: DoubleArray, idx: List<Int>) = MatOfPoint2f(*idx.map { Point(a[2 * it], a[2 * it + 1]) }.toTypedArray())

    /** 프레임마다 최소제곱 호모그래피(평면 하나)를 뺀 잔차의 90 백분위 (px). */
    fun planeParallax(t: Tracks): DoubleArray = DoubleArray(t.obs.size) { k ->
        val idx = (0 until t.n).filter { t.ok(k, it) }
        if (idx.size < 12) return@DoubleArray 0.0
        val H = Cv.findHomography(mop(t.x, idx), mop(t.obs[k], idx), 0, 3.0)
        if (H.empty()) return@DoubleArray 0.0
        val pr = MatOfPoint2f(); Core.perspectiveTransform(mop(t.x, idx), pr, H)
        val a = pr.toArray()
        val r = DoubleArray(idx.size) { hypot(a[it].x - t.obs[k][2 * idx[it]], a[it].y - t.obs[k][2 * idx[it] + 1]) }
        Lin.percentile(r, 90.0)
    }

    // ------------------------------------------------------------------ 3. 번들 조정

    /** 회전 행렬 (행 우선 9). */
    private fun rod(w0: Double, w1: Double, w2: Double): DoubleArray {
        val th = sqrt(w0 * w0 + w1 * w1 + w2 * w2)
        if (th < 1e-12) return doubleArrayOf(1.0, -w2, w1, w2, 1.0, -w0, -w1, w0, 1.0)
        val kx = w0 / th; val ky = w1 / th; val kz = w2 / th
        val c = kotlin.math.cos(th); val s = kotlin.math.sin(th); val v = 1 - c
        return doubleArrayOf(
            c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s,
            ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s,
            kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v)
    }

    private fun mul(a: DoubleArray, b: DoubleArray) = DoubleArray(9) { val i = it / 3; val j = it % 3; a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j] }

    class Pose(val R: DoubleArray, val t: DoubleArray)

    class BA(val rho: DoubleArray, val poses: List<Pose>, val cost: Double, val rms: Double, val med: Double,
             val baseline: Double, val iters: Int, val frameMed: DoubleArray, val pointErr: DoubleArray) {
        var dropped = 0
        var outliers = 0
    }

    private fun rays(t: Tracks, K: Intr) = DoubleArray(t.n * 2) { if (it % 2 == 0) (t.x[it] - K.cx) / K.f else (t.x[it] - K.cy) / K.f }

    fun bundle(t: Tracks, K: Intr, rho0: DoubleArray, poses0: List<Pose>, iters: Int = BA_ITERS): BA {
        val N = t.n; val F = t.obs.size
        val b = rays(t, K)
        var rho = rho0.copyOf()
        var Rs = poses0.map { it.R.copyOf() }; var ts = poses0.map { it.t.copyOf() }
        val f = K.f; val cx = K.cx; val cy = K.cy

        // 재투영 잔차 [k][2i], 관측 없으면 NaN
        fun residuals(Rs: List<DoubleArray>, ts: List<DoubleArray>, rho: DoubleArray): List<DoubleArray> = List(F) { k ->
            val R = Rs[k]; val tt = ts[k]; val o = t.obs[k]
            DoubleArray(2 * N) { j ->
                val i = j / 2
                if (o[2 * i].isNaN()) Double.NaN else {
                    val X0 = b[2 * i] / rho[i]; val X1 = b[2 * i + 1] / rho[i]; val X2 = 1.0 / rho[i]
                    val P0 = R[0] * X0 + R[1] * X1 + R[2] * X2 + tt[0]
                    val P1 = R[3] * X0 + R[4] * X1 + R[5] * X2 + tt[1]
                    val P2 = R[6] * X0 + R[7] * X1 + R[8] * X2 + tt[2]
                    if (j % 2 == 0) f * P0 / P2 + cx - o[2 * i] else f * P1 / P2 + cy - o[2 * i + 1]
                }
            }
        }

        fun cost(res: List<DoubleArray>): Double {
            var c = 0.0
            for (r in res) for (i in 0 until N) {
                if (r[2 * i].isNaN()) continue
                val e = hypot(r[2 * i], r[2 * i + 1])
                c += if (e < HUBER) 0.5 * e * e else HUBER * (e - 0.5 * HUBER)
            }
            return c
        }

        var res: List<DoubleArray>
        var c0: Double
        var it = -1
        if (Native.use) {   // 같은 LM 반복을 C++ 로
            val obs = DoubleArray(F * 2 * N).also { a -> for (k in 0 until F) System.arraycopy(t.obs[k], 0, a, k * 2 * N, 2 * N) }
            val pz = DoubleArray(F * 12).also { a -> for (k in 0 until F) { System.arraycopy(Rs[k], 0, a, 12 * k, 9); System.arraycopy(ts[k], 0, a, 12 * k + 9, 3) } }
            val r = Native.bundle(b, obs, rho, pz, f, cx, cy, iters, HUBER)
            Rs = List(F) { k -> pz.copyOfRange(12 * k, 12 * k + 9) }; ts = List(F) { k -> pz.copyOfRange(12 * k + 9, 12 * k + 12) }
            c0 = r[0]; it = r[1].toInt() - 1
            res = residuals(Rs, ts, rho)
        } else {
        res = residuals(Rs, ts, rho)
        c0 = cost(res)
        var lam = 1e-2
        val nc = 6 * F
        for (iter in 0 until iters) {
            it = iter
            val U = DoubleArray(nc * nc); val gc = DoubleArray(nc)
            val Wm = DoubleArray(N * nc)        // W[i][kblock]
            val V = DoubleArray(N); val gp = DoubleArray(N)
            val Jc = DoubleArray(12); val Jr = DoubleArray(2)
            for (k in 0 until F) {
                val R = Rs[k]; val tt = ts[k]; val r = res[k]
                for (i in 0 until N) {
                    if (r[2 * i].isNaN()) continue
                    val X0 = b[2 * i] / rho[i]; val X1 = b[2 * i + 1] / rho[i]; val X2 = 1.0 / rho[i]
                    val RX0 = R[0] * X0 + R[1] * X1 + R[2] * X2
                    val RX1 = R[3] * X0 + R[4] * X1 + R[5] * X2
                    val RX2 = R[6] * X0 + R[7] * X1 + R[8] * X2
                    val P0 = RX0 + tt[0]; val P1 = RX1 + tt[1]; val P2 = RX2 + tt[2]
                    val iz = 1.0 / P2
                    // dp/dP
                    val a00 = f * iz; val a02 = -f * P0 * iz * iz; val a11 = f * iz; val a12 = -f * P1 * iz * iz
                    // dP/dω = -[RX]x : rows [0, RX2, -RX1], [-RX2, 0, RX0], [RX1, -RX0, 0]
                    // Jw = dp * skew
                    Jc[0] = a02 * RX1; Jc[1] = a00 * RX2 + a02 * (-RX0); Jc[2] = a00 * (-RX1)
                    Jc[6] = a11 * (-RX2) + a12 * RX1; Jc[7] = a12 * (-RX0); Jc[8] = a11 * RX0
                    // Jt = dp
                    Jc[3] = a00; Jc[4] = 0.0; Jc[5] = a02
                    Jc[9] = 0.0; Jc[10] = a11; Jc[11] = a12
                    // dP/dρ = -R b / ρ²
                    val ir2 = 1.0 / (rho[i] * rho[i])
                    val d0 = -(R[0] * b[2 * i] + R[1] * b[2 * i + 1] + R[2]) * ir2
                    val d1 = -(R[3] * b[2 * i] + R[4] * b[2 * i + 1] + R[5]) * ir2
                    val d2 = -(R[6] * b[2 * i] + R[7] * b[2 * i + 1] + R[8]) * ir2
                    Jr[0] = a00 * d0 + a02 * d2; Jr[1] = a11 * d1 + a12 * d2
                    val rx = r[2 * i]; val ry = r[2 * i + 1]
                    val e = hypot(rx, ry)
                    val wgt = if (e < HUBER) 1.0 else HUBER / max(e, 1e-9)
                    val o = 6 * k
                    for (a in 0 until 6) {
                        val ja0 = Jc[a]; val ja1 = Jc[6 + a]
                        gc[o + a] += wgt * (ja0 * rx + ja1 * ry)
                        Wm[i * nc + o + a] += wgt * (ja0 * Jr[0] + ja1 * Jr[1])
                        for (bb in 0 until 6) U[(o + a) * nc + o + bb] += wgt * (ja0 * Jc[bb] + ja1 * Jc[6 + bb])
                    }
                    V[i] += wgt * (Jr[0] * Jr[0] + Jr[1] * Jr[1])
                    gp[i] += wgt * (Jr[0] * rx + Jr[1] * ry)
                }
            }
            var improved = false; var rel = 0.0
            for (tries in 0 until 8) {
                // LM: 대각 (1 + λ) 배
                val S = DoubleArray(nc * nc); val rhs = DoubleArray(nc)
                for (a in 0 until nc) { for (bb in 0 until nc) S[a * nc + bb] = U[a * nc + bb]; S[a * nc + a] += lam * U[a * nc + a] + 1e-6; rhs[a] = gc[a] }
                val Vd = DoubleArray(N) { V[it] + lam * V[it] + 1e-6 }
                for (i in 0 until N) {
                    val vi = 1.0 / Vd[i]; val base = i * nc
                    for (a in 0 until nc) {
                        val wa = Wm[base + a]; if (wa == 0.0) continue
                        rhs[a] -= wa * vi * gp[i]
                        for (bb in 0 until nc) { val wb = Wm[base + bb]; if (wb != 0.0) S[a * nc + bb] -= wa * vi * wb }
                    }
                }
                val dc = Lin.solveSym(S, DoubleArray(nc) { -rhs[it] }, nc)
                if (dc == null) { lam *= 10; continue }
                val dp = DoubleArray(N) { i ->
                    var s = gp[i]; val base = i * nc
                    for (a in 0 until nc) s += Wm[base + a] * dc[a]
                    -s / Vd[i]
                }
                val nRs = List(F) { k -> mul(rod(dc[6 * k], dc[6 * k + 1], dc[6 * k + 2]), Rs[k]) }
                val nts = List(F) { k -> DoubleArray(3) { ts[k][it] + dc[6 * k + 3 + it] } }
                val nrho = DoubleArray(N) { (rho[it] + dp[it]).coerceIn(0.05, 20.0) }
                // 축척 고정: 평균 역깊이 1 (투영은 그대로)
                val m = nrho.average()
                for (i in 0 until N) nrho[i] /= m
                val nts2 = nts.map { tt -> DoubleArray(3) { tt[it] * m } }
                val nres = residuals(nRs, nts2, nrho)
                val c1 = cost(nres)
                if (c1 < c0) {
                    Rs = nRs; ts = nts2; rho = nrho; res = nres
                    rel = (c0 - c1) / max(c0, 1e-12); c0 = c1
                    lam = max(lam / 3, 1e-7); improved = true; break
                }
                lam *= 5
            }
            if (!improved || rel < 1e-6) break
        }
        }
        val fmed = DoubleArray(F) { k ->
            val e = (0 until N).filter { !res[k][2 * it].isNaN() }.map { hypot(res[k][2 * it], res[k][2 * it + 1]) }
            if (e.isEmpty()) Double.POSITIVE_INFINITY else Lin.median(e.toDoubleArray())
        }
        val perr = DoubleArray(N)
        val all = ArrayList<Double>()
        for (k in 0 until F) for (i in 0 until N) if (!res[k][2 * i].isNaN()) {
            val e = hypot(res[k][2 * i], res[k][2 * i + 1]); perr[i] = max(perr[i], e); all.add(e)
        }
        val ea = all.toDoubleArray()
        val rms = if (ea.isEmpty()) 0.0 else sqrt(ea.map { min(it, 5 * HUBER).let { v -> v * v } }.average())
        val base = ts.maxOfOrNull { sqrt(it[0] * it[0] + it[1] * it[1] + it[2] * it[2]) } ?: 0.0
        return BA(rho, List(F) { Pose(Rs[it], ts[it]) }, c0, rms, Lin.median(ea), base, it + 1, fmed, perr)
    }

    private fun toMat3(a: DoubleArray) = Mat(3, 3, CvType.CV_64F).also { it.put(0, 0, *a) }
    private fun fromMat(m: Mat): DoubleArray { val a = DoubleArray((m.total() * m.channels()).toInt()); m.get(0, 0, a); return a }

    private fun triangulateRho(t: Tracks, k: Int, K: Intr, R: DoubleArray, tt: DoubleArray): DoubleArray {
        val idx = (0 until t.n).filter { t.ok(k, it) }
        val rho = DoubleArray(t.n) { Double.NaN }
        if (idx.size < 8) return rho
        val Km = K.mat()
        val P0 = Mat(3, 4, CvType.CV_64F); P0.put(0, 0, K.f, 0.0, K.cx, 0.0, 0.0, K.f, K.cy, 0.0, 0.0, 0.0, 1.0, 0.0)
        val Rt = Mat(3, 4, CvType.CV_64F); Rt.put(0, 0, R[0], R[1], R[2], tt[0], R[3], R[4], R[5], tt[1], R[6], R[7], R[8], tt[2])
        val P1 = Mat(); Core.gemm(Km, Rt, 1.0, Mat(), 0.0, P1)
        val x1 = Mat(2, idx.size, CvType.CV_64F); val x2 = Mat(2, idx.size, CvType.CV_64F)
        x1.put(0, 0, *DoubleArray(idx.size) { t.x[2 * idx[it]] }); x1.put(1, 0, *DoubleArray(idx.size) { t.x[2 * idx[it] + 1] })
        x2.put(0, 0, *DoubleArray(idx.size) { t.obs[k][2 * idx[it]] }); x2.put(1, 0, *DoubleArray(idx.size) { t.obs[k][2 * idx[it] + 1] })
        val X = Mat(); Cv.triangulatePoints(P0, P1, x1, x2, X)
        val Xd = Mat(); X.convertTo(Xd, CvType.CV_64F)
        val a = fromMat(Xd); val m = idx.size
        for (j in 0 until m) { val z = a[2 * m + j] / a[3 * m + j]; rho[idx[j]] = if (z > 0) 1.0 / max(z, 1e-9) else Double.NaN }
        return rho
    }

    private fun pnp(t: Tracks, k: Int, K: Intr, X: DoubleArray): Pose? {
        val idx = (0 until t.n).filter { t.ok(k, it) }
        if (idx.size < 8) return null
        val obj = MatOfPoint3f(*idx.map { Point3(X[3 * it], X[3 * it + 1], X[3 * it + 2]) }.toTypedArray())
        val img = mop(t.obs[k], idx)
        val rv = Mat(); val tv = Mat()
        if (!Cv.solvePnPRansac(obj, img, K.mat(), rv, tv, 2.0f)) return null
        val r = fromMat(rv.let { m -> Mat().also { m.convertTo(it, CvType.CV_64F) } })
        val tt = fromMat(tv.let { m -> Mat().also { m.convertTo(it, CvType.CV_64F) } })
        return Pose(rod(r[0], r[1], r[2]), tt)
    }

    private fun points3(t: Tracks, K: Intr, rho: DoubleArray): DoubleArray {
        val b = rays(t, K)
        return DoubleArray(3 * t.n) { val i = it / 3; when (it % 3) { 0 -> b[2 * i] / rho[i]; 1 -> b[2 * i + 1] / rho[i]; else -> 1.0 / rho[i] } }
    }

    private fun initFrom(t: Tracks, K: Intr, k0: Int): List<Pair<DoubleArray, List<Pose>>> {
        val idx = (0 until t.n).filter { t.ok(k0, it) }
        val p1 = mop(t.x, idx); val p2 = mop(t.obs[k0], idx)
        val cands = ArrayList<Pose>()
        val mask = Mat()
        val E = Cv.findEssentialMat(p1, p2, K.mat(), Cv.RANSAC, 0.999, 0.5, mask)
        if (!E.empty() && E.rows() == 3 && E.cols() == 3) {
            val R = Mat(); val tv = Mat()
            Cv.recoverPose(E, p1, p2, K.mat(), R, tv, mask.clone())
            cands.add(Pose(fromMat(R), fromMat(tv)))
        }
        val H = Cv.findHomography(p1, p2, Cv.RANSAC, 3.0)
        if (!H.empty()) {
            val Rl = ArrayList<Mat>(); val tl = ArrayList<Mat>(); val nl = ArrayList<Mat>()
            Cv.decomposeHomographyMat(H, K.mat(), Rl, tl, nl)
            for (j in Rl.indices) if (fromMat(nl[j])[2] < 0) cands.add(Pose(fromMat(Rl[j]), fromMat(tl[j])))
        }
        val out = ArrayList<Pair<DoubleArray, List<Pose>>>()
        for (c in cands) {
            val tn = sqrt(c.t.sumOf { it * it })
            if (tn < 1e-9) continue
            var rho = triangulateRho(t, k0, K, c.R, c.t)
            val good = rho.count { !it.isNaN() }
            if (good < 0.6 * idx.size) continue
            val sc = Lin.median(rho.filter { !it.isNaN() }.toDoubleArray())
            rho = DoubleArray(t.n) { if (rho[it].isNaN()) 1.0 else (rho[it] / sc).coerceIn(0.05, 20.0) }
            val tt = DoubleArray(3) { c.t[it] / sc }
            val X = points3(t, K, rho)
            val poses = List(t.obs.size) { k ->
                if (k == k0) Pose(c.R, tt) else pnp(t, k, K, X) ?: Pose(doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), DoubleArray(3))
            }
            out.add(Pair(rho, poses))
        }
        return out
    }

    /** 어긋난 프레임(재투영 중앙값 > 2 px)을 수렴한 점으로 PnP 해 다시 넣고, 그래도 어긋나면 뺀다. */
    private fun repair(t: Tracks, K: Intr, r0: BA): Pair<BA, List<Int>> {
        var keep = t.obs.indices.toList()
        val bad = keep.filter { r0.frameMed[it] > 2.0 }
        if (bad.isEmpty()) return Pair(r0, keep)
        val X = points3(t, K, r0.rho)
        val poses = r0.poses.toMutableList()
        for (k in bad) pnp(t, k, K, X)?.let { poses[k] = it }
        var r = bundle(t, K, r0.rho, poses)
        val bad2 = keep.filter { r.frameMed[it] > 2.0 }
        if (bad2.isNotEmpty() && bad2.size < keep.size) {
            keep = keep.filter { it !in bad2 }
            r = bundle(Tracks(t.x, keep.map { t.obs[it] }), K, r.rho, keep.map { r.poses[it] })
        }
        return Pair(r, keep)
    }

    class Recon(val ba: BA, val keepPts: BooleanArray, val frames: List<Int>)

    fun reconstruct(t: Tracks, K: Intr): Recon? {
        val par = planeParallax(t)
        var best: Pair<BA, List<Int>>? = null
        val order = par.indices.sortedByDescending { par[it] }.filter { par[it] >= 0.5 * MIN_PARALLAX }.take(3)
        for (k0 in order) for ((rho0, poses0) in initFrom(t, K, k0)) {
            val r = repair(t, K, bundle(t, K, rho0, poses0))
            val b = best
            if (b == null || r.second.size > b.second.size || (r.second.size == b.second.size && r.first.rms < b.first.rms)) best = r
        }
        val (ba0, frames) = best ?: return null
        var ba = ba0
        ba.dropped = t.obs.size - frames.size
        var keepPts = BooleanArray(t.n) { true }
        val thr = max(3.0 * ba.med, 1.0)
        val bad = ba.pointErr.count { it > thr }
        if (bad > 0 && t.n - bad >= MIN_TRACKS) {
            keepPts = BooleanArray(t.n) { ba.pointErr[it] <= thr }
            val sub = Tracks(t.x, frames.map { t.obs[it] }).subset(keepPts)
            val (r, kf) = repair(sub, K, bundle(sub, K, ba.rho.filterIndexed { i, _ -> keepPts[i] }.toDoubleArray(), ba.poses))
            val dropped = ba.dropped
            ba = r; ba.dropped = dropped + (frames.size - kf.size)
            ba.outliers = bad
        }
        return Recon(ba, keepPts, frames)
    }

    // ------------------------------------------------------------------ 4. 깊이 곡면

    class DepthSurface(val x0: Double, val y0: Double, val x1: Double, val y1: Double, val n: Int = SPLINE_N) {
        var c = DoubleArray(n * n)
        var resid = 0.0

        private fun basis(t0: Double, out: DoubleArray): Int {
            val s = t0.coerceIn(0.0, 1.0) * (n - 3)
            val i = min(floor(s).toInt(), n - 4)
            val u = s - i
            out[0] = (1 - u) * (1 - u) * (1 - u) / 6; out[1] = (3 * u * u * u - 6 * u * u + 4) / 6
            out[2] = (-3 * u * u * u + 3 * u * u + 3 * u + 1) / 6; out[3] = u * u * u / 6
            return i
        }

        private fun row(x: Double, y: Double, out: DoubleArray) {
            out.fill(0.0)
            val bx = DoubleArray(4); val by = DoubleArray(4)
            val ix = basis((x - x0) / (x1 - x0), bx); val iy = basis((y - y0) / (y1 - y0), by)
            for (a in 0 until 4) for (cc in 0 until 4) out[(iy + a) * n + ix + cc] += by[a] * bx[cc]
        }

        fun fit(xs: DoubleArray, ys: DoubleArray, z: DoubleArray, smooth: Double = SPLINE_SMOOTH, rounds: Int = 4): DepthSurface {
            val m = n * n; val N = z.size
            val A = Array(N) { DoubleArray(m).also { r -> row(xs[it], ys[it], r) } }
            val DtD = DoubleArray(m * m); var nd = 0
            fun addD(i0: Int, i1: Int, i2: Int) {
                val idx = intArrayOf(i0, i1, i2); val v = doubleArrayOf(1.0, -2.0, 1.0)
                for (a in 0 until 3) for (b in 0 until 3) DtD[idx[a] * m + idx[b]] += v[a] * v[b]
                nd++
            }
            for (j in 0 until n) for (i in 1 until n - 1) { addD(j * n + i - 1, j * n + i, j * n + i + 1); addD((i - 1) * n + j, i * n + j, (i + 1) * n + j) }
            val lam = smooth * N / nd
            var wgt = DoubleArray(N) { 1.0 }
            repeat(rounds) {
                val M = DoubleArray(m * m); val r = DoubleArray(m)
                for (k in 0 until N) {
                    val a = A[k]; val w = wgt[k]
                    for (p in 0 until m) { if (a[p] == 0.0) continue; r[p] += w * a[p] * z[k]; for (q in 0 until m) if (a[q] != 0.0) M[p * m + q] += w * a[p] * a[q] }
                }
                for (p in 0 until m * m) M[p] += lam * DtD[p]
                for (p in 0 until m) M[p * m + p] += 1e-9
                c = Lin.solveSym(M, r, m) ?: c
                val res = DoubleArray(N) { k -> var s = -z[k]; for (p in 0 until m) s += A[k][p] * c[p]; s }
                val s = 1.4826 * Lin.median(DoubleArray(N) { abs(res[it]) }) + 1e-9
                wgt = DoubleArray(N) { if (abs(res[it]) < 2.5 * s) 1.0 else 2.5 * s / abs(res[it]) }
                resid = s - 1e-9
            }
            return this
        }

        operator fun invoke(x: Double, y: Double): Double {
            val r = DoubleArray(n * n); row(x, y, r)
            var s = 0.0; for (p in r.indices) s += r[p] * c[p]; return s
        }
    }

    // ------------------------------------------------------------------ 5. 등거리 펼치기

    private fun meshEdges(gr: Int, gc: Int): List<IntArray> {
        val e = ArrayList<IntArray>()
        for (r in 0 until gr) for (c in 0 until gc) {
            val i = r * gc + c
            if (c + 1 < gc) e.add(intArrayOf(i, i + 1))
            if (r + 1 < gr) e.add(intArrayOf(i, i + gc))
            if (r + 1 < gr && c + 1 < gc) e.add(intArrayOf(i, i + gc + 1))
            if (r + 1 < gr && c >= 1) e.add(intArrayOf(i, i + gc - 1))
        }
        return e
    }

    /** 3차원 마디 P (3n) 를 이웃 거리(가로·세로·대각선)를 지키며 평면에 펼친다. 반환 (평면 좌표 2n, 늘어남 중앙값). */
    fun flatten(P: DoubleArray, gr: Int, gc: Int, iters: Int = 30): Pair<DoubleArray, Double> {
        val n = gr * gc
        val E = meshEdges(gr, gc)
        fun d3(a: Int, b: Int) = sqrt((0 until 3).sumOf { (P[3 * a + it] - P[3 * b + it]).let { v -> v * v } })
        val L = DoubleArray(E.size) { d3(E[it][0], E[it][1]) }
        // 맞춤 평면에 투영 (주성분 두 축)
        val c = DoubleArray(3) { k -> (0 until n).sumOf { P[3 * it + k] } / n }
        val cov = Mat(3, 3, CvType.CV_64F)
        val cv = DoubleArray(9)
        for (i in 0 until n) for (a in 0 until 3) for (b in 0 until 3) cv[a * 3 + b] += (P[3 * i + a] - c[a]) * (P[3 * i + b] - c[b])
        cov.put(0, 0, *cv)
        val ev = Mat(); val evec = Mat(); Core.eigen(cov, ev, evec)
        val V = fromMat(evec)    // 행 = 고유벡터, 큰 값부터
        val q = DoubleArray(2 * n) { val i = it / 2; val a = it % 2; (0 until 3).sumOf { k -> (P[3 * i + k] - c[k]) * V[a * 3 + k] } }
        run {   // 거울상이면 뒤집는다
            val ax = q[2 * (gc - 1)] - q[0]; val ay = q[2 * (gc - 1) + 1] - q[1]
            val bx = q[2 * ((gr - 1) * gc)] - q[0]; val by = q[2 * ((gr - 1) * gc) + 1] - q[1]
            if (ax * by - ay * bx < 0) for (i in 0 until n) q[2 * i + 1] = -q[2 * i + 1]
        }
        val bw = 2 * (gc + 1) + 1
        val m = 2 * n
        val meanL = L.average()
        if (Native.use) Native.flattenGN(q, IntArray(2 * E.size) { E[it / 2][it % 2] }, L, bw, iters)
        else for (iter in 0 until iters) {
            val band = DoubleArray(m * (bw + 1)); val g = DoubleArray(m)
            for ((ei, e) in E.withIndex()) {
                val a = e[0]; val b = e[1]
                val dx = q[2 * a] - q[2 * b]; val dy = q[2 * a + 1] - q[2 * b + 1]
                val ln = hypot(dx, dy) + 1e-12
                val r = ln - L[ei]
                val ux = dx / ln; val uy = dy / ln
                val idx = intArrayOf(2 * a, 2 * a + 1, 2 * b, 2 * b + 1)
                val jv = doubleArrayOf(ux, uy, -ux, -uy)
                for (p in 0 until 4) {
                    g[idx[p]] += jv[p] * r
                    for (s in 0 until 4) {
                        val i = idx[p]; val j = idx[s]
                        if (j >= i) band[i * (bw + 1) + (j - i)] += jv[p] * jv[s]
                    }
                }
            }
            for (i in 0 until m) band[i * (bw + 1)] += 1e-6
            val dq = Lin.solveBand(band, DoubleArray(m) { -g[it] }, m, bw) ?: break
            var mx = 0.0
            for (i in 0 until m) { q[i] += dq[i]; mx = max(mx, abs(dq[i])) }
            if (mx < 1e-4 * meanL) break
        }
        val strain = Lin.median(DoubleArray(E.size) { ei ->
            val a = E[ei][0]; val b = E[ei][1]
            abs(hypot(q[2 * a] - q[2 * b], q[2 * a + 1] - q[2 * b + 1]) - L[ei]) / L[ei]
        })
        return Pair(q, strain)
    }

    // ------------------------------------------------------------------ 6. 지도

    /** 평면(출력 픽셀) 좌표 fp 와 원본 좌표 ip 가 짝인 격자를 삼각형마다 뒤집어 remap 지도 (없는 곳 -1). */
    fun meshMaps(ip: DoubleArray, fp: DoubleArray, gr: Int, gc: Int, ow: Int, oh: Int): Pair<Mat, Mat> {
        val mx = FloatArray(ow * oh) { -1f }; val my = FloatArray(ow * oh) { -1f }
        if (Native.use) { Native.meshMaps(ip, fp, gr, gc, ow, oh, mx, my); return Pair(MatIO.f32(mx, oh, ow), MatIO.f32(my, oh, ow)) }
        val tris = ArrayList<IntArray>()
        for (r in 0 until gr - 1) for (c in 0 until gc - 1) {
            val i = r * gc + c
            tris.add(intArrayOf(i, i + 1, i + gc + 1)); tris.add(intArrayOf(i, i + gc + 1, i + gc))
        }
        for (t in tris) {
            val F0x = fp[2 * t[0]]; val F0y = fp[2 * t[0] + 1]
            val F1x = fp[2 * t[1]]; val F1y = fp[2 * t[1] + 1]
            val F2x = fp[2 * t[2]]; val F2y = fp[2 * t[2] + 1]
            val x0 = max(floor(minOf(F0x, F1x, F2x)).toInt(), 0); val x1 = min(ceil(maxOf(F0x, F1x, F2x)).toInt(), ow - 1)
            val y0 = max(floor(minOf(F0y, F1y, F2y)).toInt(), 0); val y1 = min(ceil(maxOf(F0y, F1y, F2y)).toInt(), oh - 1)
            if (x1 < x0 || y1 < y0) continue
            val t00 = F1x - F0x; val t01 = F2x - F0x; val t10 = F1y - F0y; val t11 = F2y - F0y
            val det = t00 * t11 - t01 * t10
            if (abs(det) < 1e-9) continue
            val i00 = t11 / det; val i01 = -t01 / det; val i10 = -t10 / det; val i11 = t00 / det
            val I0x = ip[2 * t[0]]; val I0y = ip[2 * t[0] + 1]
            val dIx1 = ip[2 * t[1]] - I0x; val dIy1 = ip[2 * t[1] + 1] - I0y
            val dIx2 = ip[2 * t[2]] - I0x; val dIy2 = ip[2 * t[2] + 1] - I0y
            for (yy in y0..y1) for (xx in x0..x1) {
                val dx = xx - F0x; val dy = yy - F0y
                val l1 = i00 * dx + i01 * dy; val l2 = i10 * dx + i11 * dy
                if (l1 >= -1e-6 && l2 >= -1e-6 && l1 + l2 <= 1 + 1e-6) {
                    mx[yy * ow + xx] = (I0x + l1 * dIx1 + l2 * dIx2).toFloat()
                    my[yy * ow + xx] = (I0y + l1 * dIy1 + l2 * dIy2).toFloat()
                }
            }
        }
        return Pair(MatIO.f32(mx, oh, ow), MatIO.f32(my, oh, ow))
    }

    class Result(val out: Mat?, val ok: Boolean, val reason: String, val info: Map<String, Any?>, val maps: Pair<Mat, Mat>? = null)

    /**
     * frames: 같은 크기의 BGR 프레임, ref: 기준 번호, quad: 기준 프레임의 종이 꼭짓점 (tl, tr, br, bl, 프레임 좌표).
     * outImg / outScale: 결과를 다른(더 큰) 영상에서 읽을 때 (기준 프레임과 같은 순간의 사진). 원본 좌표 = 프레임 좌표 × outScale.
     * focal: 프레임 해상도의 초점거리 (px). 모르면 1.2 × 긴 변.
     */
    fun dewarp(frames: List<Mat>, ref: Int, quad: Quad, focal: Double? = null, outImg: Mat? = null, outScale: Double = 1.0,
               outHeight: Int? = null, mesh: Int = MESH, pad: Double = 0.06): Result {
        val info = LinkedHashMap<String, Any?>()
        val img0 = frames[ref]
        val sc = min(1.0, WORK_SIDE.toDouble() / max(img0.rows(), img0.cols()))
        val small = if (sc < 1.0) frames.map { f -> Mat().also { Imgproc.resize(f, it, Size(), sc, sc, Imgproc.INTER_AREA) } } else frames
        val q = quad.map { it * sc }
        val w = small[ref].cols(); val h = small[ref].rows()
        val K = intrinsics(w, h, focal?.let { it * sc })
        info["frames"] = frames.size
        val gray = small.map { f -> if (f.channels() == 3) Mat().also { Imgproc.cvtColor(f, it, Imgproc.COLOR_BGR2GRAY) } else f }
        // 종이 영역 (꼭짓점 사각형을 1.5% 줄임)
        val cxq = q.sumOf { it.x } / 4; val cyq = q.sumOf { it.y } / 4
        val region = Mat.zeros(h, w, CvType.CV_8U)
        Imgproc.fillConvexPoly(region, MatOfPoint(*q.map { Point(cxq + (it.x - cxq) * 0.985, cyq + (it.y - cyq) * 0.985) }.toTypedArray()), Scalar(255.0))
        var t = track(gray[ref], gray.filterIndexed { i, _ -> i != ref }, region)
        info["tracks"] = t.n
        if (t.n < MIN_TRACKS) return Result(null, false, "too few tracks", info)
        val par = planeParallax(t)
        info["parallax"] = par.maxOrNull() ?: 0.0
        if (par.isEmpty() || par.max() < MIN_PARALLAX) return Result(null, false, "no parallax (camera barely moved)", info)
        val order = par.indices.sortedByDescending { par[it] }.take(MAX_FRAMES).filter { par[it] >= 0.5 * MIN_PARALLAX }
        t = Tracks(t.x, order.map { t.obs[it] })
        val keep0 = BooleanArray(t.n) { i -> t.obs.indices.any { t.ok(it, i) } }
        t = t.subset(keep0)
        val rec = reconstruct(t, K) ?: return Result(null, false, "pose init failed", info)
        val ba = rec.ba
        info["ba_rms"] = ba.rms; info["baseline"] = ba.baseline; info["ba_iters"] = ba.iters
        info["dropped_frames"] = ba.dropped; info["outlier_pts"] = ba.outliers
        val tk = t.subset(rec.keepPts)
        val n = tk.n
        val xs = DoubleArray(n) { tk.x[2 * it] }; val ys = DoubleArray(n) { tk.x[2 * it + 1] }
        val Z = DoubleArray(n) { 1.0 / ba.rho[it] }
        val qx0 = q.minOf { it.x }; val qx1 = q.maxOf { it.x }; val qy0 = q.minOf { it.y }; val qy1 = q.maxOf { it.y }
        val mxp = 0.05 * (qx1 - qx0); val myp = 0.05 * (qy1 - qy0)
        val surf = DepthSurface(max(qx0 - mxp, 0.0), max(qy0 - myp, 0.0), min(qx1 + mxp, w - 1.0), min(qy1 + myp, h - 1.0)).fit(xs, ys, Z)
        info["depth_resid"] = surf.resid
        val W0 = 0.5 * ((q[1] - q[0]).norm() + (q[2] - q[3]).norm())
        val H0 = 0.5 * ((q[3] - q[0]).norm() + (q[2] - q[1]).norm())
        val gc: Int; val gr: Int
        if (W0 >= H0) { gc = mesh; gr = max(6, (mesh * H0 / W0).roundToInt()) } else { gr = mesh; gc = max(6, (mesh * W0 / H0).roundToInt()) }
        val ip = DoubleArray(2 * gr * gc); val P = DoubleArray(3 * gr * gc)
        for (r in 0 until gr) for (c in 0 until gc) {
            val s = -pad + (1 + 2 * pad) * c / (gc - 1); val tt = -pad + (1 + 2 * pad) * r / (gr - 1)
            val px = (1 - s) * (1 - tt) * q[0].x + s * (1 - tt) * q[1].x + s * tt * q[2].x + (1 - s) * tt * q[3].x
            val py = (1 - s) * (1 - tt) * q[0].y + s * (1 - tt) * q[1].y + s * tt * q[2].y + (1 - s) * tt * q[3].y
            val i = r * gc + c
            ip[2 * i] = px; ip[2 * i + 1] = py
            val z = surf(px, py)
            P[3 * i] = (px - K.cx) / K.f * z; P[3 * i + 1] = (py - K.cy) / K.f * z; P[3 * i + 2] = z
        }
        val (fq, strain) = flatten(P, gr, gc)
        info["strain"] = strain
        fun at(si: Double, ti: Double): P {
            val fs = (si + pad) / (1 + 2 * pad) * (gc - 1); val ft = (ti + pad) / (1 + 2 * pad) * (gr - 1)
            val i0 = min(fs.toInt(), gc - 2); val j0 = min(ft.toInt(), gr - 2)
            val a = fs - i0; val cc = ft - j0
            fun g(j: Int, i: Int) = P(fq[2 * (j * gc + i)], fq[2 * (j * gc + i) + 1])
            return g(j0, i0) * ((1 - a) * (1 - cc)) + g(j0, i0 + 1) * (a * (1 - cc)) + g(j0 + 1, i0 + 1) * (a * cc) + g(j0 + 1, i0) * ((1 - a) * cc)
        }
        val corners = listOf(at(0.0, 0.0), at(1.0, 0.0), at(1.0, 1.0), at(0.0, 1.0))
        val Wf = 0.5 * ((corners[1] - corners[0]).norm() + (corners[2] - corners[3]).norm())
        val Hf = 0.5 * ((corners[3] - corners[0]).norm() + (corners[2] - corners[1]).norm())
        val oh = outHeight ?: (H0 / sc * outScale).roundToInt()
        val ow = (oh * Wf / Hf).roundToInt()
        val dst = listOf(P(0.0, 0.0), P(ow - 1.0, 0.0), P(ow - 1.0, oh - 1.0), P(0.0, oh - 1.0))
        val M = Cv.estimateAffinePartial2D(Geo.matOf(corners), Geo.matOf(dst))
        if (M.empty()) return Result(null, false, "corner fit failed", info)
        val m = fromMat(M.let { mm -> Mat().also { mm.convertTo(it, CvType.CV_64F) } })
        val fp = DoubleArray(fq.size) { val i = it / 2; if (it % 2 == 0) m[0] * fq[2 * i] + m[1] * fq[2 * i + 1] + m[2] else m[3] * fq[2 * i] + m[4] * fq[2 * i + 1] + m[5] }
        var cf = 0.0
        for (k in 0 until 4) {
            val px = m[0] * corners[k].x + m[1] * corners[k].y + m[2]; val py = m[3] * corners[k].x + m[4] * corners[k].y + m[5]
            cf = max(cf, max(abs(px - dst[k].x), abs(py - dst[k].y)) / oh)
        }
        info["aspect"] = Wf / Hf; info["corner_fit"] = cf
        val k = outScale / sc
        val (mx, my) = meshMaps(DoubleArray(ip.size) { ip[it] * k }, fp, gr, gc, ow, oh)
        val src = outImg ?: img0
        val out = Mat(); Imgproc.remap(src, out, mx, my, Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE)
        val ok = ba.rms < GATE_BA_RMS && cf < GATE_CORNER && strain < GATE_STRAIN
        return Result(out, ok, if (ok) "ok" else "quality gate", info, Pair(mx, my))
    }
}
