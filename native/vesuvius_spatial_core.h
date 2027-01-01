/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 mh0pe
 *
 * Shared eight-voxel cell-key and 27-neighbor spatial lookup core.
 * Byte-identical across vesuvius-accelerators/native/vesuvius_spatial_core.h and
 * cut-and-rejoin/vesuvius_spatial_core.h (verified via SHA-256).
 *
 * Uses C99 statement macros for the loop bodies so they expand directly inside
 * the exported functions with zero wrapper symbol/label/OpenMP-outline drift
 * across ClangIR (.cir / .ll), GCC machine code, and zword decompilation.
 *
 * Compile callers with -std=c99 -O3 -ffp-contract=off -fPIC -shared
 * (optionally -fopenmp). Keep floating-point contraction off to preserve
 * bit-exact (d0*d0 + d1*d1) + d2*d2 evaluation and strict `<` tie-breaking.
 */
#ifndef VESUVIUS_SPATIAL_CORE_H
#define VESUVIUS_SPATIAL_CORE_H

#include <stdint.h>

static inline int64_t py_floordiv8(int64_t v) {
    return v >= 0 ? (v / 8) : ((v - 7) / 8);
}

static inline int64_t make_cell_key(int64_t b0, int64_t b1, int64_t b2) {
    return (int64_t)(((uint64_t)b0 << 40) | ((uint64_t)b1 << 20) | (uint64_t)b2);
}

static inline int64_t lower_bound_i64(const int64_t *arr, int64_t n, int64_t key) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

#ifdef _OPENMP
#define VESUVIUS_OMP_FOR_KEYS _Pragma("omp parallel for schedule(static) if(n >= 4096)")
#define VESUVIUS_OMP_FOR_NEAREST _Pragma("omp parallel for schedule(static) if(n_q >= 1024)")
#else
#define VESUVIUS_OMP_FOR_KEYS
#define VESUVIUS_OMP_FOR_NEAREST
#endif

#define VESUVIUS_KEYS_CPU_F32_BODY(P, n, out) \
    VESUVIUS_OMP_FOR_KEYS \
    for (int64_t i = 0; i < (n); ++i) { \
        int64_t b0 = py_floordiv8((int64_t)(P)[i * 3 + 0]); \
        int64_t b1 = py_floordiv8((int64_t)(P)[i * 3 + 1]); \
        int64_t b2 = py_floordiv8((int64_t)(P)[i * 3 + 2]); \
        (out)[i] = make_cell_key(b0, b1, b2); \
    }

#define VESUVIUS_KEYS_CPU_F64_BODY(P, n, out) \
    VESUVIUS_OMP_FOR_KEYS \
    for (int64_t i = 0; i < (n); ++i) { \
        int64_t b0 = py_floordiv8((int64_t)(P)[i * 3 + 0]); \
        int64_t b1 = py_floordiv8((int64_t)(P)[i * 3 + 1]); \
        int64_t b2 = py_floordiv8((int64_t)(P)[i * 3 + 2]); \
        (out)[i] = make_cell_key(b0, b1, b2); \
    }

#define VESUVIUS_NEAREST_HASH_F32_BODY(Q, n_q, P, K_sorted, I_sorted, n_k, rad, out) \
    const double rad2 = (rad) * (rad); \
    VESUVIUS_OMP_FOR_NEAREST \
    for (int64_t i = 0; i < (n_q); ++i) { \
        const float q0 = (Q)[i * 3 + 0]; \
        const float q1 = (Q)[i * 3 + 1]; \
        const float q2 = (Q)[i * 3 + 2]; \
        const int64_t b0 = py_floordiv8((int64_t)q0); \
        const int64_t b1 = py_floordiv8((int64_t)q1); \
        const int64_t b2 = py_floordiv8((int64_t)q2); \
        double best = rad2; \
        int64_t best_idx = -1; \
        for (int a = -1; a <= 1; ++a) { \
            const int64_t c0 = b0 + a; \
            if (c0 < 0) continue; \
            for (int b = -1; b <= 1; ++b) { \
                const int64_t c1 = b1 + b; \
                if (c1 < 0) continue; \
                for (int e = -1; e <= 1; ++e) { \
                    const int64_t c2 = b2 + e; \
                    if (c2 < 0) continue; \
                    const int64_t kk = make_cell_key(c0, c1, c2); \
                    int64_t j = lower_bound_i64((K_sorted), (n_k), kk); \
                    while (j < (n_k) && (K_sorted)[j] == kk) { \
                        const int64_t w = (I_sorted)[j]; \
                        ++j; \
                        const float d0 = (P)[w * 3 + 0] - q0; \
                        const float d1 = (P)[w * 3 + 1] - q1; \
                        const float d2 = (P)[w * 3 + 2] - q2; \
                        const float r = (d0 * d0 + d1 * d1) + d2 * d2; \
                        if ((double)r < best) { \
                            best = (double)r; \
                            best_idx = w; \
                        } \
                    } \
                } \
            } \
        } \
        (out)[i] = best_idx; \
    }

#define VESUVIUS_NEAREST_HASH_F64_BODY(Q, n_q, P, K_sorted, I_sorted, n_k, rad, out) \
    const double rad2 = (rad) * (rad); \
    VESUVIUS_OMP_FOR_NEAREST \
    for (int64_t i = 0; i < (n_q); ++i) { \
        const double q0 = (Q)[i * 3 + 0]; \
        const double q1 = (Q)[i * 3 + 1]; \
        const double q2 = (Q)[i * 3 + 2]; \
        const int64_t b0 = py_floordiv8((int64_t)q0); \
        const int64_t b1 = py_floordiv8((int64_t)q1); \
        const int64_t b2 = py_floordiv8((int64_t)q2); \
        double best = rad2; \
        int64_t best_idx = -1; \
        for (int a = -1; a <= 1; ++a) { \
            const int64_t c0 = b0 + a; \
            if (c0 < 0) continue; \
            for (int b = -1; b <= 1; ++b) { \
                const int64_t c1 = b1 + b; \
                if (c1 < 0) continue; \
                for (int e = -1; e <= 1; ++e) { \
                    const int64_t c2 = b2 + e; \
                    if (c2 < 0) continue; \
                    const int64_t kk = make_cell_key(c0, c1, c2); \
                    int64_t j = lower_bound_i64((K_sorted), (n_k), kk); \
                    while (j < (n_k) && (K_sorted)[j] == kk) { \
                        const int64_t w = (I_sorted)[j]; \
                        ++j; \
                        const double d0 = (P)[w * 3 + 0] - q0; \
                        const double d1 = (P)[w * 3 + 1] - q1; \
                        const double d2 = (P)[w * 3 + 2] - q2; \
                        const double r = (d0 * d0 + d1 * d1) + d2 * d2; \
                        if (r < best) { \
                            best = r; \
                            best_idx = w; \
                        } \
                    } \
                } \
            } \
        } \
        (out)[i] = best_idx; \
    }

#endif /* VESUVIUS_SPATIAL_CORE_H */
