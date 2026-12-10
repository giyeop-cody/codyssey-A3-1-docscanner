package com.codyssey.docscan

/**
 * 네이티브 커널 (src/main/cpp/docscan_native.cpp, libdocscan_native.so). 라이브러리가 없으면 Kotlin 판을 쓴다
 * (NDK 없이 만든 APK, PC 검증). [enabled] 를 끄면 라이브러리가 있어도 Kotlin 판으로 돌린다 (비교 시험용).
 */
object Native {
    val loaded: Boolean = try { System.loadLibrary("docscan_native"); version() >= 1 } catch (e: Throwable) { false }

    @Volatile var enabled = true
    val use get() = loaded && enabled

    @JvmStatic external fun version(): Int
    @JvmStatic external fun surfaceFit(u: DoubleArray, v: DoubleArray, y: DoubleArray, lid: IntArray, sel: ByteArray,
                                       nLines: Int, P: Int, Q: Int, iters: Int): DoubleArray
    @JvmStatic external fun surfaceCvErrs(u: DoubleArray, v: DoubleArray, y: DoubleArray, lid: IntArray, nLines: Int,
                                          P: Int, Q: Int, foldOf: IntArray, k: Int): DoubleArray
    /** rho, poses (F×12: R 9 + t 3) 를 고쳐 쓴다. 반환 {비용, 반복 수}. */
    @JvmStatic external fun bundle(b: DoubleArray, obs: DoubleArray, rho: DoubleArray, poses: DoubleArray,
                                   f: Double, cx: Double, cy: Double, iters: Int, huber: Double): DoubleArray
    /** q 를 고쳐 쓴다. 반환 반복 수. */
    @JvmStatic external fun flattenGN(q: DoubleArray, edges: IntArray, L: DoubleArray, bw: Int, iters: Int): Int
    @JvmStatic external fun meshMaps(ip: DoubleArray, fp: DoubleArray, gr: Int, gc: Int, ow: Int, oh: Int,
                                     mx: FloatArray, my: FloatArray)
}
