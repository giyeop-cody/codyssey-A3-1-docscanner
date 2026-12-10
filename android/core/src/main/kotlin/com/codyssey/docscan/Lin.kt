package com.codyssey.docscan

import kotlin.math.abs
import kotlin.math.sqrt

/** 작은 선형대수 (Level 2/3 용). 행렬은 행 우선 DoubleArray. */
object Lin {
    /** 대칭 양의 (준)정부호 A x = b. Cholesky 가 실패하면 부분 피벗 가우스 소거. A, b 는 바뀌지 않는다. */
    fun solveSym(A: DoubleArray, b: DoubleArray, n: Int): DoubleArray? {
        val L = A.copyOf()
        var ok = true
        for (j in 0 until n) {
            var d = L[j * n + j]
            for (k in 0 until j) d -= L[j * n + k] * L[j * n + k]
            if (d <= 1e-300) { ok = false; break }
            val ljj = sqrt(d); L[j * n + j] = ljj
            for (i in j + 1 until n) {
                var s = L[i * n + j]
                for (k in 0 until j) s -= L[i * n + k] * L[j * n + k]
                L[i * n + j] = s / ljj
            }
        }
        if (!ok) return solveGauss(A, b, n)
        val y = DoubleArray(n)
        for (i in 0 until n) { var s = b[i]; for (k in 0 until i) s -= L[i * n + k] * y[k]; y[i] = s / L[i * n + i] }
        val x = DoubleArray(n)
        for (i in n - 1 downTo 0) { var s = y[i]; for (k in i + 1 until n) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i] }
        return x
    }

    fun solveGauss(A0: DoubleArray, b0: DoubleArray, n: Int): DoubleArray? {
        val A = A0.copyOf(); val b = b0.copyOf()
        for (c in 0 until n) {
            var p = c
            for (r in c + 1 until n) if (abs(A[r * n + c]) > abs(A[p * n + c])) p = r
            if (abs(A[p * n + c]) < 1e-300) return null
            if (p != c) {
                for (k in 0 until n) { val t = A[c * n + k]; A[c * n + k] = A[p * n + k]; A[p * n + k] = t }
                val t = b[c]; b[c] = b[p]; b[p] = t
            }
            for (r in c + 1 until n) {
                val f = A[r * n + c] / A[c * n + c]
                if (f == 0.0) continue
                for (k in c until n) A[r * n + k] -= f * A[c * n + k]
                b[r] -= f * b[c]
            }
        }
        val x = DoubleArray(n)
        for (i in n - 1 downTo 0) { var s = b[i]; for (k in i + 1 until n) s -= A[i * n + k] * x[k]; x[i] = s / A[i * n + i] }
        return x
    }

    /**
     * 띠 대칭 행렬 Cholesky 풀이. band[i * (bw + 1) + d] = A[i][i + d] (d = 0..bw). 반환 x 또는 null.
     * 펼치기 격자처럼 이웃끼리만 엮인 큰 계에서 O(n bw²).
     */
    fun solveBand(band: DoubleArray, b: DoubleArray, n: Int, bw: Int): DoubleArray? {
        val w = bw + 1
        val L = band.copyOf()       // 같은 배치에 상삼각 U (A = Uᵀ U), U[i][i+d]
        for (i in 0 until n) {
            var d = L[i * w]
            val k0 = maxOf(0, i - bw)
            for (k in k0 until i) { val u = L[k * w + (i - k)]; d -= u * u }
            if (d <= 1e-300) return null
            val uii = sqrt(d); L[i * w] = uii
            for (j in i + 1..minOf(n - 1, i + bw)) {
                var s = L[i * w + (j - i)]
                val kk = maxOf(0, j - bw)
                for (k in maxOf(k0, kk) until i) s -= L[k * w + (i - k)] * L[k * w + (j - k)]
                L[i * w + (j - i)] = s / uii
            }
        }
        val y = DoubleArray(n)
        for (i in 0 until n) {
            var s = b[i]
            for (k in maxOf(0, i - bw) until i) s -= L[k * w + (i - k)] * y[k]
            y[i] = s / L[i * w]
        }
        val x = DoubleArray(n)
        for (i in n - 1 downTo 0) {
            var s = y[i]
            for (j in i + 1..minOf(n - 1, i + bw)) s -= L[i * w + (j - i)] * x[j]
            x[i] = s / L[i * w]
        }
        return x
    }

    fun median(a: DoubleArray, n: Int = a.size): Double {
        if (n == 0) return 0.0
        val s = a.copyOf(n); s.sort()
        return if (n % 2 == 1) s[n / 2] else 0.5 * (s[n / 2 - 1] + s[n / 2])
    }

    /** numpy.percentile (linear). */
    fun percentile(a: DoubleArray, q: Double, n: Int = a.size): Double {
        if (n == 0) return 0.0
        val s = a.copyOf(n); s.sort()
        val idx = q / 100.0 * (n - 1)
        val lo = idx.toInt(); val hi = minOf(lo + 1, n - 1)
        return s[lo] + (s[hi] - s[lo]) * (idx - lo)
    }

    /** numpy.polyfit (최소제곱, 계수는 높은 차수부터). */
    fun polyfit(x: DoubleArray, y: DoubleArray, deg: Int, mask: BooleanArray? = null): DoubleArray {
        val m = deg + 1
        val A = DoubleArray(m * m); val r = DoubleArray(m)
        // 수치 안정을 위해 x 를 [−1, 1] 로 옮겨 맞춘 뒤 원래 좌표의 계수로 되돌린다
        var lo = Double.MAX_VALUE; var hi = -Double.MAX_VALUE
        for (i in x.indices) if (mask == null || mask[i]) { lo = minOf(lo, x[i]); hi = maxOf(hi, x[i]) }
        val c = 0.5 * (lo + hi); val s = maxOf(0.5 * (hi - lo), 1e-9)
        val pw = DoubleArray(2 * m)
        for (i in x.indices) {
            if (mask != null && !mask[i]) continue
            val t = (x[i] - c) / s
            var p = 1.0
            for (k in 0 until 2 * m - 1) { pw[k] = p; p *= t }
            for (a in 0 until m) { r[a] += pw[a] * y[i]; for (b in 0 until m) A[a * m + b] += pw[a + b] }
        }
        for (a in 0 until m) A[a * m + a] += 1e-12
        val ct = solveSym(A, r, m) ?: DoubleArray(m)      // 낮은 차수부터, t 의 다항식
        // t = (x - c)/s  ->  x 의 다항식 (낮은 차수부터)
        val out = DoubleArray(m)
        val binom = Array(m) { DoubleArray(m) }
        for (n in 0 until m) { binom[n][0] = 1.0; for (k in 1..n) binom[n][k] = binom[n - 1][k - 1] + (if (k <= n - 1) binom[n - 1][k] else 0.0) }
        for (n in 0 until m) {
            val f = ct[n] / Math.pow(s, n.toDouble())
            for (k in 0..n) out[k] += f * binom[n][k] * Math.pow(-c, (n - k).toDouble())
        }
        return out.reversedArray()
    }

    fun polyval(c: DoubleArray, x: Double): Double { var v = 0.0; for (a in c) v = v * x + a; return v }
}
