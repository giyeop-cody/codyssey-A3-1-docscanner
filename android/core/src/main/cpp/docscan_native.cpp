// 문서 스캐너 네이티브 커널 (JNI). OpenCV 호출은 Java 바인딩으로 이미 네이티브에서 돌기 때문에,
// 여기에는 Kotlin 으로 직접 짠 무거운 수치 반복만 옮긴다. 표준 C++ 만 쓴다 (OpenCV C++ ABI 에 묶이지 않게).
// 각 함수는 Kotlin 판(Dewarp.kt, MultiView.kt)과 같은 식을 같은 순서로 계산한다. Kotlin 이 고르는 쪽은 Native.kt.
//
//   Dewarp:    surfaceCvErrs  — 줄 단위 k-겹 교차검증 (2차원 곡면 맞춤 + 시험 줄 오차)
//              surfaceFit     — 전체 표본으로 곡면 맞춤
//   MultiView: bundle         — 번들 조정 (LM, 점 변수 Schur 소거)
//              flattenGN      — 등거리 펼치기 Gauss–Newton (띠 행렬 Cholesky)
//              meshMaps       — 삼각형 격자 -> remap 지도
#include <jni.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace {

using std::vector;

double median(vector<double> a) {
    size_t n = a.size();
    if (n == 0) return 0.0;
    std::sort(a.begin(), a.end());
    return n % 2 ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

vector<double> solveGauss(vector<double> A, vector<double> b, int n, bool& ok) {
    ok = true;
    for (int c = 0; c < n; c++) {
        int p = c;
        for (int r = c + 1; r < n; r++) if (std::fabs(A[r * n + c]) > std::fabs(A[p * n + c])) p = r;
        if (std::fabs(A[p * n + c]) < 1e-300) { ok = false; return {}; }
        if (p != c) {
            for (int k = 0; k < n; k++) std::swap(A[c * n + k], A[p * n + k]);
            std::swap(b[c], b[p]);
        }
        for (int r = c + 1; r < n; r++) {
            double f = A[r * n + c] / A[c * n + c];
            if (f == 0.0) continue;
            for (int k = c; k < n; k++) A[r * n + k] -= f * A[c * n + k];
            b[r] -= f * b[c];
        }
    }
    vector<double> x(n);
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int k = i + 1; k < n; k++) s -= A[i * n + k] * x[k];
        x[i] = s / A[i * n + i];
    }
    return x;
}

// Lin.solveSym: Cholesky, 실패하면 부분 피벗 가우스 소거
vector<double> solveSym(const vector<double>& A, const vector<double>& b, int n, bool& ok) {
    vector<double> L(A);
    ok = true;
    for (int j = 0; j < n && ok; j++) {
        double d = L[j * n + j];
        for (int k = 0; k < j; k++) d -= L[j * n + k] * L[j * n + k];
        if (d <= 1e-300) { ok = false; break; }
        double ljj = std::sqrt(d);
        L[j * n + j] = ljj;
        for (int i = j + 1; i < n; i++) {
            double s = L[i * n + j];
            for (int k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
            L[i * n + j] = s / ljj;
        }
    }
    if (!ok) return solveGauss(A, b, n, ok);
    vector<double> y(n), x(n);
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[i * n + k] * y[k];
        y[i] = s / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = y[i];
        for (int k = i + 1; k < n; k++) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
    return x;
}

// Lin.solveBand: 띠 대칭 행렬 (band[i*(bw+1)+d] = A[i][i+d])
bool solveBand(const vector<double>& band, const vector<double>& b, int n, int bw, vector<double>& x) {
    const int w = bw + 1;
    vector<double> L(band);
    for (int i = 0; i < n; i++) {
        double d = L[(size_t)i * w];
        int k0 = std::max(0, i - bw);
        for (int k = k0; k < i; k++) { double u = L[(size_t)k * w + (i - k)]; d -= u * u; }
        if (d <= 1e-300) return false;
        double uii = std::sqrt(d);
        L[(size_t)i * w] = uii;
        for (int j = i + 1; j <= std::min(n - 1, i + bw); j++) {
            double s = L[(size_t)i * w + (j - i)];
            int kk = std::max(0, j - bw);
            for (int k = std::max(k0, kk); k < i; k++) s -= L[(size_t)k * w + (i - k)] * L[(size_t)k * w + (j - k)];
            L[(size_t)i * w + (j - i)] = s / uii;
        }
    }
    vector<double> y(n);
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int k = std::max(0, i - bw); k < i; k++) s -= L[(size_t)k * w + (i - k)] * y[k];
        y[i] = s / L[(size_t)i * w];
    }
    x.assign(n, 0.0);
    for (int i = n - 1; i >= 0; i--) {
        double s = y[i];
        for (int k = i + 1; k <= std::min(n - 1, i + bw); k++) s -= L[(size_t)i * w + (k - i)] * x[k];
        x[i] = s / L[(size_t)i * w];
    }
    return true;
}

// ------------------------------------------------------------------ Dewarp (2차원 곡면)

inline void basis(double u, double v, int P, int Q, double* out) {
    int k = 0;
    double up = u;
    for (int p = 1; p <= P; p++) {
        double vq = 1.0;
        for (int q = 0; q <= Q; q++) { out[k++] = up * vq; vq *= v; }
        up *= u;
    }
}

// Dewarp.fitSurface: y = t_line + f(u, v), 줄 절편은 줄 평균으로 소거, MAD 로 큰 잔차를 버리며 iters 번
vector<double> fitSurface(const double* u, const double* v, const double* y, const int* lid, const vector<char>& sel,
                          int n, int nLines, int P, int Q, int iters) {
    const int k = P * (Q + 1);
    vector<double> B(k), c(k, 0.0), tj(nLines);
    vector<char> keep(sel);
    for (int it = 0; it < iters; it++) {
        vector<int> cnt(nLines, 0);
        vector<double> sy(nLines, 0.0), sb((size_t)nLines * k, 0.0);
        for (int i = 0; i < n; i++) if (keep[i]) {
            int j = lid[i];
            basis(u[i], v[i], P, Q, B.data());
            cnt[j]++; sy[j] += y[i];
            for (int a = 0; a < k; a++) sb[(size_t)j * k + a] += B[a];
        }
        vector<double> M((size_t)k * k, 0.0), r(k, 0.0), d(k);
        for (int i = 0; i < n; i++) if (keep[i]) {
            int j = lid[i];
            basis(u[i], v[i], P, Q, B.data());
            double ny = y[i] - sy[j] / cnt[j];
            for (int a = 0; a < k; a++) d[a] = B[a] - sb[(size_t)j * k + a] / cnt[j];
            for (int a = 0; a < k; a++) {
                r[a] += d[a] * ny;
                for (int b = a; b < k; b++) M[a * k + b] += d[a] * d[b];
            }
        }
        double tr = 0.0;
        for (int a = 0; a < k; a++) { for (int b = 0; b < a; b++) M[a * k + b] = M[b * k + a]; tr += M[a * k + a]; }
        for (int a = 0; a < k; a++) M[a * k + a] += 1e-12 * tr + 1e-12;
        bool ok;
        vector<double> cs = solveSym(M, r, k, ok);
        c = ok ? cs : vector<double>(k, 0.0);
        for (int j = 0; j < nLines; j++) {
            if (cnt[j] == 0) { tj[j] = 0.0; continue; }
            double bc = 0.0;
            for (int a = 0; a < k; a++) bc += sb[(size_t)j * k + a] / cnt[j] * c[a];
            tj[j] = sy[j] / cnt[j] - bc;
        }
        vector<double> res(n, 0.0), rk;
        for (int i = 0; i < n; i++) if (sel[i]) {
            basis(u[i], v[i], P, Q, B.data());
            double f = 0.0;
            for (int a = 0; a < k; a++) f += B[a] * c[a];
            res[i] = y[i] - tj[lid[i]] - f;
            if (keep[i]) rk.push_back(std::fabs(res[i]));
        }
        double sc = 1.4826 * median(rk) + 1e-6;
        for (int i = 0; i < n; i++) keep[i] = sel[i] && std::fabs(res[i]) < 2.5 * sc + 1.0;
    }
    return c;
}

// ------------------------------------------------------------------ MultiView

void rod(double w0, double w1, double w2, double* R) {
    double th = std::sqrt(w0 * w0 + w1 * w1 + w2 * w2);
    if (th < 1e-12) {
        double r[9] = {1.0, -w2, w1, w2, 1.0, -w0, -w1, w0, 1.0};
        std::copy(r, r + 9, R);
        return;
    }
    double kx = w0 / th, ky = w1 / th, kz = w2 / th;
    double c = std::cos(th), s = std::sin(th), v = 1 - c;
    double r[9] = {c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s,
                   ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s,
                   kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v};
    std::copy(r, r + 9, R);
}

void mul3(const double* a, const double* b, double* out) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) out[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
}

struct BAProblem {
    int N, F;
    const double* b;    // 기준 광선 (2N)
    const double* obs;  // F × 2N, 관측 없음 = NaN
    double f, cx, cy, huber;
};

// 재투영 잔차 res[k*2N + 2i ..]
void residuals(const BAProblem& p, const vector<double>& poses, const vector<double>& rho, vector<double>& res) {
    const int N = p.N;
    res.assign((size_t)p.F * 2 * N, NAN);
    for (int k = 0; k < p.F; k++) {
        const double* R = &poses[k * 12];
        const double* t = R + 9;
        const double* o = p.obs + (size_t)k * 2 * N;
        double* r = &res[(size_t)k * 2 * N];
        for (int i = 0; i < N; i++) {
            if (std::isnan(o[2 * i])) continue;
            double X0 = p.b[2 * i] / rho[i], X1 = p.b[2 * i + 1] / rho[i], X2 = 1.0 / rho[i];
            double P0 = R[0] * X0 + R[1] * X1 + R[2] * X2 + t[0];
            double P1 = R[3] * X0 + R[4] * X1 + R[5] * X2 + t[1];
            double P2 = R[6] * X0 + R[7] * X1 + R[8] * X2 + t[2];
            r[2 * i] = p.f * P0 / P2 + p.cx - o[2 * i];
            r[2 * i + 1] = p.f * P1 / P2 + p.cy - o[2 * i + 1];
        }
    }
}

double cost(const BAProblem& p, const vector<double>& res) {
    double c = 0.0;
    for (size_t j = 0; j < res.size(); j += 2) {
        if (std::isnan(res[j])) continue;
        double e = std::hypot(res[j], res[j + 1]);
        c += e < p.huber ? 0.5 * e * e : p.huber * (e - 0.5 * p.huber);
    }
    return c;
}

}  // namespace

extern "C" {

JNIEXPORT jint JNICALL Java_com_codyssey_docscan_Native_version(JNIEnv*, jclass) { return 1; }

// 곡면 계수 (P*(Q+1)). sel: 쓸 표본 (0/1)
JNIEXPORT jdoubleArray JNICALL Java_com_codyssey_docscan_Native_surfaceFit(
        JNIEnv* env, jclass, jdoubleArray ju, jdoubleArray jv, jdoubleArray jy, jintArray jlid, jbyteArray jsel,
        jint nLines, jint P, jint Q, jint iters) {
    const int n = env->GetArrayLength(jy);
    vector<double> u(n), v(n), y(n);
    vector<int> lid(n);
    vector<char> sel(n);
    env->GetDoubleArrayRegion(ju, 0, n, u.data());
    env->GetDoubleArrayRegion(jv, 0, n, v.data());
    env->GetDoubleArrayRegion(jy, 0, n, y.data());
    env->GetIntArrayRegion(jlid, 0, n, lid.data());
    env->GetByteArrayRegion(jsel, 0, n, reinterpret_cast<jbyte*>(sel.data()));
    vector<double> c = fitSurface(u.data(), v.data(), y.data(), lid.data(), sel, n, nLines, P, Q, iters);
    jdoubleArray out = env->NewDoubleArray((jsize)c.size());
    env->SetDoubleArrayRegion(out, 0, (jsize)c.size(), c.data());
    return out;
}

// 줄마다 교차검증 시험 오차 (중앙 |잔차 - 중앙값|), 줄 n 개, 없으면 NaN. foldOf: 줄의 묶음 번호
JNIEXPORT jdoubleArray JNICALL Java_com_codyssey_docscan_Native_surfaceCvErrs(
        JNIEnv* env, jclass, jdoubleArray ju, jdoubleArray jv, jdoubleArray jy, jintArray jlid, jint nl,
        jint P, jint Q, jintArray jfold, jint k) {
    const int n = env->GetArrayLength(jy);
    vector<double> u(n), v(n), y(n);
    vector<int> lid(n), foldOf(nl);
    env->GetDoubleArrayRegion(ju, 0, n, u.data());
    env->GetDoubleArrayRegion(jv, 0, n, v.data());
    env->GetDoubleArrayRegion(jy, 0, n, y.data());
    env->GetIntArrayRegion(jlid, 0, n, lid.data());
    env->GetIntArrayRegion(jfold, 0, nl, foldOf.data());
    const int kk = P * (Q + 1);
    vector<double> err(nl, NAN), B(kk);
    vector<vector<int>> byLine(nl);
    for (int i = 0; i < n; i++) byLine[lid[i]].push_back(i);
    for (int f = 0; f < k; f++) {
        vector<int> remap(nl, -1);
        int m = 0;
        for (int j = 0; j < nl; j++) if (foldOf[j] != f) remap[j] = m++;
        if (m < 3) continue;
        vector<int> tl(n);
        vector<char> sel(n);
        for (int i = 0; i < n; i++) { tl[i] = std::max(remap[lid[i]], 0); sel[i] = remap[lid[i]] >= 0; }
        vector<double> c = fitSurface(u.data(), v.data(), y.data(), tl.data(), sel, n, m, P, Q, 3);
        for (int j = 0; j < nl; j++) {
            if (foldOf[j] != f) continue;
            vector<double> res;
            for (int i : byLine[j]) {
                basis(u[i], v[i], P, Q, B.data());
                double g = 0.0;
                for (int a = 0; a < kk; a++) g += B[a] * c[a];
                res.push_back(y[i] - g);
            }
            double md = median(res);
            for (double& r : res) r = std::fabs(r - md);
            err[j] = median(res);
        }
    }
    jdoubleArray out = env->NewDoubleArray(nl);
    env->SetDoubleArrayRegion(out, 0, nl, err.data());
    return out;
}

// 번들 조정. rho (N) 와 poses (F × 12: R 행 우선 9 + t 3) 를 고쳐 쓴다. 반환 {비용, 반복 수}
JNIEXPORT jdoubleArray JNICALL Java_com_codyssey_docscan_Native_bundle(
        JNIEnv* env, jclass, jdoubleArray jb, jdoubleArray jobs, jdoubleArray jrho, jdoubleArray jposes,
        jdouble f, jdouble cx, jdouble cy, jint iters, jdouble huber) {
    const int N = env->GetArrayLength(jrho);
    const int F = env->GetArrayLength(jposes) / 12;
    vector<double> b(2 * N), obs((size_t)F * 2 * N), rho(N), poses((size_t)F * 12);
    env->GetDoubleArrayRegion(jb, 0, 2 * N, b.data());
    env->GetDoubleArrayRegion(jobs, 0, (jsize)obs.size(), obs.data());
    env->GetDoubleArrayRegion(jrho, 0, N, rho.data());
    env->GetDoubleArrayRegion(jposes, 0, (jsize)poses.size(), poses.data());
    BAProblem p{N, F, b.data(), obs.data(), f, cx, cy, huber};

    vector<double> res;
    residuals(p, poses, rho, res);
    double c0 = cost(p, res);
    double lam = 1e-2;
    int it = -1;
    const int nc = 6 * F;
    vector<double> U, gc, Wm, V, gp, S, rhs, Vd, dp, nposes, nrho, nres;
    for (int iter = 0; iter < iters; iter++) {
        it = iter;
        U.assign((size_t)nc * nc, 0.0); gc.assign(nc, 0.0); Wm.assign((size_t)N * nc, 0.0);
        V.assign(N, 0.0); gp.assign(N, 0.0);
        double Jc[12], Jr[2];
        for (int k = 0; k < F; k++) {
            const double* R = &poses[k * 12];
            const double* tt = R + 9;
            const double* r = &res[(size_t)k * 2 * N];
            for (int i = 0; i < N; i++) {
                if (std::isnan(r[2 * i])) continue;
                double X0 = b[2 * i] / rho[i], X1 = b[2 * i + 1] / rho[i], X2 = 1.0 / rho[i];
                double RX0 = R[0] * X0 + R[1] * X1 + R[2] * X2;
                double RX1 = R[3] * X0 + R[4] * X1 + R[5] * X2;
                double RX2 = R[6] * X0 + R[7] * X1 + R[8] * X2;
                double P0 = RX0 + tt[0], P1 = RX1 + tt[1], P2 = RX2 + tt[2];
                double iz = 1.0 / P2;
                double a00 = f * iz, a02 = -f * P0 * iz * iz, a11 = f * iz, a12 = -f * P1 * iz * iz;
                Jc[0] = a02 * RX1; Jc[1] = a00 * RX2 + a02 * (-RX0); Jc[2] = a00 * (-RX1);
                Jc[6] = a11 * (-RX2) + a12 * RX1; Jc[7] = a12 * (-RX0); Jc[8] = a11 * RX0;
                Jc[3] = a00; Jc[4] = 0.0; Jc[5] = a02;
                Jc[9] = 0.0; Jc[10] = a11; Jc[11] = a12;
                double ir2 = 1.0 / (rho[i] * rho[i]);
                double d0 = -(R[0] * b[2 * i] + R[1] * b[2 * i + 1] + R[2]) * ir2;
                double d1 = -(R[3] * b[2 * i] + R[4] * b[2 * i + 1] + R[5]) * ir2;
                double d2 = -(R[6] * b[2 * i] + R[7] * b[2 * i + 1] + R[8]) * ir2;
                Jr[0] = a00 * d0 + a02 * d2; Jr[1] = a11 * d1 + a12 * d2;
                double rx = r[2 * i], ry = r[2 * i + 1];
                double e = std::hypot(rx, ry);
                double wgt = e < huber ? 1.0 : huber / std::max(e, 1e-9);
                int o = 6 * k;
                for (int a = 0; a < 6; a++) {
                    double ja0 = Jc[a], ja1 = Jc[6 + a];
                    gc[o + a] += wgt * (ja0 * rx + ja1 * ry);
                    Wm[(size_t)i * nc + o + a] += wgt * (ja0 * Jr[0] + ja1 * Jr[1]);
                    for (int bb = 0; bb < 6; bb++) U[(size_t)(o + a) * nc + o + bb] += wgt * (ja0 * Jc[bb] + ja1 * Jc[6 + bb]);
                }
                V[i] += wgt * (Jr[0] * Jr[0] + Jr[1] * Jr[1]);
                gp[i] += wgt * (Jr[0] * rx + Jr[1] * ry);
            }
        }
        bool improved = false;
        double rel = 0.0;
        for (int tries = 0; tries < 8; tries++) {
            S.assign((size_t)nc * nc, 0.0); rhs.assign(nc, 0.0);
            for (int a = 0; a < nc; a++) {
                for (int bb = 0; bb < nc; bb++) S[(size_t)a * nc + bb] = U[(size_t)a * nc + bb];
                S[(size_t)a * nc + a] += lam * U[(size_t)a * nc + a] + 1e-6;
                rhs[a] = gc[a];
            }
            Vd.resize(N);
            for (int i = 0; i < N; i++) Vd[i] = V[i] + lam * V[i] + 1e-6;
            for (int i = 0; i < N; i++) {
                double vi = 1.0 / Vd[i];
                const double* Wi = &Wm[(size_t)i * nc];
                for (int a = 0; a < nc; a++) {
                    double wa = Wi[a];
                    if (wa == 0.0) continue;
                    rhs[a] -= wa * vi * gp[i];
                    for (int bb = 0; bb < nc; bb++) { double wb = Wi[bb]; if (wb != 0.0) S[(size_t)a * nc + bb] -= wa * vi * wb; }
                }
            }
            vector<double> neg(nc);
            for (int a = 0; a < nc; a++) neg[a] = -rhs[a];
            bool ok;
            vector<double> dc = solveSym(S, neg, nc, ok);
            if (!ok) { lam *= 10; continue; }
            dp.resize(N);
            for (int i = 0; i < N; i++) {
                double s = gp[i];
                const double* Wi = &Wm[(size_t)i * nc];
                for (int a = 0; a < nc; a++) s += Wi[a] * dc[a];
                dp[i] = -s / Vd[i];
            }
            nposes.resize(poses.size());
            nrho.resize(N);
            for (int i = 0; i < N; i++) nrho[i] = std::min(std::max(rho[i] + dp[i], 0.05), 20.0);
            double m = 0.0;
            for (int i = 0; i < N; i++) m += nrho[i];
            m /= N;
            for (int i = 0; i < N; i++) nrho[i] /= m;   // 축척 고정: 평균 역깊이 1
            for (int k = 0; k < F; k++) {
                double dR[9];
                rod(dc[6 * k], dc[6 * k + 1], dc[6 * k + 2], dR);
                mul3(dR, &poses[k * 12], &nposes[k * 12]);
                for (int q = 0; q < 3; q++) nposes[k * 12 + 9 + q] = (poses[k * 12 + 9 + q] + dc[6 * k + 3 + q]) * m;
            }
            residuals(p, nposes, nrho, nres);
            double c1 = cost(p, nres);
            if (c1 < c0) {
                poses.swap(nposes); rho.swap(nrho); res.swap(nres);
                rel = (c0 - c1) / std::max(c0, 1e-12);
                c0 = c1;
                lam = std::max(lam / 3, 1e-7);
                improved = true;
                break;
            }
            lam *= 5;
        }
        if (!improved || rel < 1e-6) break;
    }
    env->SetDoubleArrayRegion(jrho, 0, N, rho.data());
    env->SetDoubleArrayRegion(jposes, 0, (jsize)poses.size(), poses.data());
    double outv[2] = {c0, (double)(it + 1)};
    jdoubleArray out = env->NewDoubleArray(2);
    env->SetDoubleArrayRegion(out, 0, 2, outv);
    return out;
}

// 펼치기 Gauss–Newton: q (2n, 초기값 -> 결과) 를 고쳐 쓴다. edges (2E), L (E). 반환 반복 수
JNIEXPORT jint JNICALL Java_com_codyssey_docscan_Native_flattenGN(
        JNIEnv* env, jclass, jdoubleArray jq, jintArray jedges, jdoubleArray jL, jint bw, jint iters) {
    const int m = env->GetArrayLength(jq);
    const int E = env->GetArrayLength(jL);
    vector<double> q(m), L(E);
    vector<int> e(2 * E);
    env->GetDoubleArrayRegion(jq, 0, m, q.data());
    env->GetDoubleArrayRegion(jL, 0, E, L.data());
    env->GetIntArrayRegion(jedges, 0, 2 * E, e.data());
    double meanL = 0.0;
    for (double l : L) meanL += l;
    meanL /= std::max(E, 1);
    const int w = bw + 1;
    vector<double> band, g, dq;
    int done = 0;
    for (int it = 0; it < iters; it++) {
        done = it + 1;
        band.assign((size_t)m * w, 0.0);
        g.assign(m, 0.0);
        for (int ei = 0; ei < E; ei++) {
            int a = e[2 * ei], bb = e[2 * ei + 1];
            double dx = q[2 * a] - q[2 * bb], dy = q[2 * a + 1] - q[2 * bb + 1];
            double ln = std::hypot(dx, dy) + 1e-12;
            double r = ln - L[ei];
            double ux = dx / ln, uy = dy / ln;
            int idx[4] = {2 * a, 2 * a + 1, 2 * bb, 2 * bb + 1};
            double jv[4] = {ux, uy, -ux, -uy};
            for (int p = 0; p < 4; p++) {
                g[idx[p]] += jv[p] * r;
                for (int s = 0; s < 4; s++) {
                    int i = idx[p], j = idx[s];
                    if (j >= i) band[(size_t)i * w + (j - i)] += jv[p] * jv[s];
                }
            }
        }
        for (int i = 0; i < m; i++) band[(size_t)i * w] += 1e-6;
        for (int i = 0; i < m; i++) g[i] = -g[i];
        if (!solveBand(band, g, m, bw, dq)) break;
        double mx = 0.0;
        for (int i = 0; i < m; i++) { q[i] += dq[i]; mx = std::max(mx, std::fabs(dq[i])); }
        if (mx < 1e-4 * meanL) break;
    }
    env->SetDoubleArrayRegion(jq, 0, m, q.data());
    return done;
}

// 삼각형 격자 지도: fp (출력 픽셀 좌표) -> ip (원본 좌표). mx, my (ow*oh) 에 쓴다, 없는 곳 -1
JNIEXPORT void JNICALL Java_com_codyssey_docscan_Native_meshMaps(
        JNIEnv* env, jclass, jdoubleArray jip, jdoubleArray jfp, jint gr, jint gc, jint ow, jint oh,
        jfloatArray jmx, jfloatArray jmy) {
    const int n = gr * gc;
    vector<double> ip(2 * n), fp(2 * n);
    env->GetDoubleArrayRegion(jip, 0, 2 * n, ip.data());
    env->GetDoubleArrayRegion(jfp, 0, 2 * n, fp.data());
    vector<float> mx((size_t)ow * oh, -1.f), my((size_t)ow * oh, -1.f);
    for (int r = 0; r < gr - 1; r++)
        for (int c = 0; c < gc - 1; c++) {
            int i = r * gc + c;
            int tris[2][3] = {{i, i + 1, i + gc + 1}, {i, i + gc + 1, i + gc}};
            for (auto& t : tris) {
                double F0x = fp[2 * t[0]], F0y = fp[2 * t[0] + 1];
                double F1x = fp[2 * t[1]], F1y = fp[2 * t[1] + 1];
                double F2x = fp[2 * t[2]], F2y = fp[2 * t[2] + 1];
                int x0 = std::max((int)std::floor(std::min({F0x, F1x, F2x})), 0);
                int x1 = std::min((int)std::ceil(std::max({F0x, F1x, F2x})), ow - 1);
                int y0 = std::max((int)std::floor(std::min({F0y, F1y, F2y})), 0);
                int y1 = std::min((int)std::ceil(std::max({F0y, F1y, F2y})), oh - 1);
                if (x1 < x0 || y1 < y0) continue;
                double t00 = F1x - F0x, t01 = F2x - F0x, t10 = F1y - F0y, t11 = F2y - F0y;
                double det = t00 * t11 - t01 * t10;
                if (std::fabs(det) < 1e-9) continue;
                double i00 = t11 / det, i01 = -t01 / det, i10 = -t10 / det, i11 = t00 / det;
                double I0x = ip[2 * t[0]], I0y = ip[2 * t[0] + 1];
                double dIx1 = ip[2 * t[1]] - I0x, dIy1 = ip[2 * t[1] + 1] - I0y;
                double dIx2 = ip[2 * t[2]] - I0x, dIy2 = ip[2 * t[2] + 1] - I0y;
                for (int yy = y0; yy <= y1; yy++)
                    for (int xx = x0; xx <= x1; xx++) {
                        double dx = xx - F0x, dy = yy - F0y;
                        double l1 = i00 * dx + i01 * dy, l2 = i10 * dx + i11 * dy;
                        if (l1 >= -1e-6 && l2 >= -1e-6 && l1 + l2 <= 1 + 1e-6) {
                            mx[(size_t)yy * ow + xx] = (float)(I0x + l1 * dIx1 + l2 * dIx2);
                            my[(size_t)yy * ow + xx] = (float)(I0y + l1 * dIy1 + l2 * dIy2);
                        }
                    }
            }
        }
    env->SetFloatArrayRegion(jmx, 0, ow * oh, mx.data());
    env->SetFloatArrayRegion(jmy, 0, ow * oh, my.data());
}

}  // extern "C"
