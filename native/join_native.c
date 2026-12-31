/*
 * libjoin_native.so — OpenMP AVX-512 native CPU kernels for Vesuvius join/stitch.
 *
 * Exact mathematical parity with:
 *   - stitch6_opt.find_all(p, k)
 *   - dip_opt._kern(vol, A, N, E, lo0, lo1, lo2, max0, max1, max2)
 *   - stitch.py nearest(Q, P, K, I, rad=5.5) & score.py keys(P)
 *
 * Compile with:
 *   gcc -O3 -march=native -ffp-contract=off -fopenmp -shared -fPIC \
 *       join_native.c -lm -o libjoin_native.so
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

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

/* -------------------------------------------------------------------------
 * 1. find_all_native — parallel union-find root & turn-offset traversal
 *    Read-only on p and k; bounded loop step < n.
 * ------------------------------------------------------------------------- */
void find_all_native(
    const int64_t * __restrict__ p,
    const int64_t * __restrict__ k,
    int64_t n,
    int64_t * __restrict__ root,
    int64_t * __restrict__ off
) {
    if (n <= 0) return;
    #pragma omp parallel for schedule(static) if(n >= 4096)
    for (int64_t i = 0; i < n; ++i) {
        int64_t x = i;
        uint64_t s = 0;
        for (int64_t step = 0; step < n; ++step) {
            int64_t px = p[x];
            if (px == x) break;
            if (px < 0 || px >= n) break;
            s += (uint64_t)k[x];
            x = px;
        }
        root[i] = x;
        off[i] = (int64_t)s;
    }
}

/* -------------------------------------------------------------------------
 * 2. trilinear_sample_cpu — exact FP64 trilinear sampling matching
 *    dip_opt._kern (per-corner boundary fallback + uint8(min(255.0, v+0.5)))
 * ------------------------------------------------------------------------- */
void trilinear_sample_cpu_bounds(
    const uint8_t * __restrict__ vol,
    int64_t Z, int64_t Y, int64_t X,
    const double * __restrict__ A,
    const double * __restrict__ N,
    const double * __restrict__ E,
    int64_t n_pts, int64_t n_e,
    int64_t lo0, int64_t lo1, int64_t lo2,
    int64_t max0, int64_t max1, int64_t max2,
    uint8_t * __restrict__ out
) {
    if (n_pts <= 0 || n_e <= 0) return;
    const int64_t stride_z = Y * X;
    const int64_t stride_y = X;

    /* Tile width of 64 points avoids cache-line thrashing on out[l * n_pts + i] */
    const int64_t TILE = 64;
    const int64_t n_tiles = (n_pts + TILE - 1) / TILE;

    if (n_e <= 64) {
        #pragma omp parallel for schedule(static) if(n_pts >= 256)
        for (int64_t t = 0; t < n_tiles; ++t) {
            const int64_t i0 = t * TILE;
            const int64_t i1 = (i0 + TILE < n_pts) ? (i0 + TILE) : n_pts;
            const int64_t cnt = i1 - i0;
            uint8_t buf[64 * 64];

            for (int64_t ii = 0; ii < cnt; ++ii) {
                const int64_t i = i0 + ii;
                const double az = A[i * 3 + 0];
                const double ay = A[i * 3 + 1];
                const double ax = A[i * 3 + 2];
                const double nz_ = N[i * 3 + 0];
                const double ny_ = N[i * 3 + 1];
                const double nx_ = N[i * 3 + 2];

                for (int64_t l = 0; l < n_e; ++l) {
                    const double el = E[l];
                    const double z = az + el * nz_;
                    const double y = ay + el * ny_;
                    const double x = ax + el * nx_;
                    if (!isfinite(z) || !isfinite(y) || !isfinite(x)) {
                        buf[l * TILE + ii] = 0;
                        continue;
                    }
                    const double af = floor(z);
                    const double bf = floor(y);
                    const double df = floor(x);
                    if (af + (double)lo0 < 0.0 || bf + (double)lo1 < 0.0 || df + (double)lo2 < 0.0 ||
                        af + (double)lo0 + 1.0 >= (double)max0 ||
                        bf + (double)lo1 + 1.0 >= (double)max1 ||
                        df + (double)lo2 + 1.0 >= (double)max2) {
                        buf[l * TILE + ii] = 0;
                        continue;
                    }
                    const int64_t a = (int64_t)af;
                    const int64_t b = (int64_t)bf;
                    const int64_t d = (int64_t)df;
                    const double fz = z - (double)a;
                    const double fy = y - (double)b;
                    const double fx = x - (double)d;
                    const double omz = 1.0 - fz;
                    const double omy = 1.0 - fy;
                    const double omx = 1.0 - fx;
                    double v;
                    if (a >= 0 && b >= 0 && d >= 0 && a + 1 < Z && b + 1 < Y && d + 1 < X) {
                        const uint8_t *p00 = vol + a * stride_z + b * stride_y + d;
                        const uint8_t *p01 = p00 + stride_y;
                        const uint8_t *p10 = p00 + stride_z;
                        const uint8_t *p11 = p10 + stride_y;
                        v = (
                            (((double)p00[0] * omz) * omy) * omx
                            + (((double)p00[1] * omz) * omy) * fx
                            + (((double)p01[0] * omz) * fy) * omx
                            + (((double)p01[1] * omz) * fy) * fx
                            + (((double)p10[0] * fz) * omy) * omx
                            + (((double)p10[1] * fz) * omy) * fx
                            + (((double)p11[0] * fz) * fy) * omx
                            + (((double)p11[1] * fz) * fy) * fx
                        );
                    } else {
                        v = 0.0;
                        for (int p = 0; p < 2; ++p) {
                            const int64_t za = a + p;
                            if (za < 0 || za >= Z) continue;
                            const double wz = p ? fz : omz;
                            const uint8_t *pz = vol + za * stride_z;
                            for (int q = 0; q < 2; ++q) {
                                const int64_t yb = b + q;
                                if (yb < 0 || yb >= Y) continue;
                                const double wzy = wz * (q ? fy : omy);
                                const uint8_t *pzy = pz + yb * stride_y;
                                for (int r = 0; r < 2; ++r) {
                                    const int64_t xd = d + r;
                                    if (xd < 0 || xd >= X) continue;
                                    v += ((double)pzy[xd] * wzy) * (r ? fx : omx);
                                }
                            }
                        }
                    }
                    double rv = v + 0.5;
                    if (rv > 255.0) rv = 255.0;
                    if (rv < 0.0) rv = 0.0;
                    buf[l * TILE + ii] = (uint8_t)rv;
                }
            }
            for (int64_t l = 0; l < n_e; ++l) {
                memcpy(out + l * n_pts + i0, buf + l * TILE, (size_t)cnt);
            }
        }
    } else {
        #pragma omp parallel for schedule(static) if(n_pts >= 256)
        for (int64_t i = 0; i < n_pts; ++i) {
            const double az = A[i * 3 + 0];
            const double ay = A[i * 3 + 1];
            const double ax = A[i * 3 + 2];
            const double nz_ = N[i * 3 + 0];
            const double ny_ = N[i * 3 + 1];
            const double nx_ = N[i * 3 + 2];
            for (int64_t l = 0; l < n_e; ++l) {
                const double el = E[l];
                const double z = az + el * nz_;
                const double y = ay + el * ny_;
                const double x = ax + el * nx_;
                if (!isfinite(z) || !isfinite(y) || !isfinite(x)) {
                    out[l * n_pts + i] = 0;
                    continue;
                }
                const double af = floor(z);
                const double bf = floor(y);
                const double df = floor(x);
                if (af + (double)lo0 < 0.0 || bf + (double)lo1 < 0.0 || df + (double)lo2 < 0.0 ||
                    af + (double)lo0 + 1.0 >= (double)max0 ||
                    bf + (double)lo1 + 1.0 >= (double)max1 ||
                    df + (double)lo2 + 1.0 >= (double)max2) {
                    out[l * n_pts + i] = 0;
                    continue;
                }
                const int64_t a = (int64_t)af;
                const int64_t b = (int64_t)bf;
                const int64_t d = (int64_t)df;
                const double fz = z - (double)a;
                const double fy = y - (double)b;
                const double fx = x - (double)d;
                const double omz = 1.0 - fz;
                const double omy = 1.0 - fy;
                const double omx = 1.0 - fx;
                double v;
                if (a >= 0 && b >= 0 && d >= 0 && a + 1 < Z && b + 1 < Y && d + 1 < X) {
                    const uint8_t *p00 = vol + a * stride_z + b * stride_y + d;
                    const uint8_t *p01 = p00 + stride_y;
                    const uint8_t *p10 = p00 + stride_z;
                    const uint8_t *p11 = p10 + stride_y;
                    v = (
                        (((double)p00[0] * omz) * omy) * omx
                        + (((double)p00[1] * omz) * omy) * fx
                        + (((double)p01[0] * omz) * fy) * omx
                        + (((double)p01[1] * omz) * fy) * fx
                        + (((double)p10[0] * fz) * omy) * omx
                        + (((double)p10[1] * fz) * omy) * fx
                        + (((double)p11[0] * fz) * fy) * omx
                        + (((double)p11[1] * fz) * fy) * fx
                    );
                } else {
                    v = 0.0;
                    for (int p = 0; p < 2; ++p) {
                        const int64_t za = a + p;
                        if (za < 0 || za >= Z) continue;
                        const double wz = p ? fz : omz;
                        const uint8_t *pz = vol + za * stride_z;
                        for (int q = 0; q < 2; ++q) {
                            const int64_t yb = b + q;
                            if (yb < 0 || yb >= Y) continue;
                            const double wzy = wz * (q ? fy : omy);
                            const uint8_t *pzy = pz + yb * stride_y;
                            for (int r = 0; r < 2; ++r) {
                                const int64_t xd = d + r;
                                if (xd < 0 || xd >= X) continue;
                                v += ((double)pzy[xd] * wzy) * (r ? fx : omx);
                            }
                        }
                    }
                }
                double rv = v + 0.5;
                if (rv > 255.0) rv = 255.0;
                if (rv < 0.0) rv = 0.0;
                out[l * n_pts + i] = (uint8_t)rv;
            }
        }
    }
}

void trilinear_sample_cpu(
    const uint8_t * __restrict__ vol,
    int64_t Z, int64_t Y, int64_t X,
    const double * __restrict__ A,
    const double * __restrict__ N,
    const double * __restrict__ E,
    int64_t n_pts, int64_t n_e,
    uint8_t * __restrict__ out
) {
    trilinear_sample_cpu_bounds(
        vol, Z, Y, X, A, N, E, n_pts, n_e,
        0, 0, 0, Z + 2, Y + 2, X + 2, out
    );
}

/* -------------------------------------------------------------------------
 * 3. keys_cpu — exact match to score.py keys(P)
 * ------------------------------------------------------------------------- */
void keys_cpu_f32(const float * __restrict__ P, int64_t n, int64_t * __restrict__ out) {
    #pragma omp parallel for schedule(static) if(n >= 4096)
    for (int64_t i = 0; i < n; ++i) {
        int64_t b0 = py_floordiv8((int64_t)P[i * 3 + 0]);
        int64_t b1 = py_floordiv8((int64_t)P[i * 3 + 1]);
        int64_t b2 = py_floordiv8((int64_t)P[i * 3 + 2]);
        out[i] = make_cell_key(b0, b1, b2);
    }
}

void keys_cpu_f64(const double * __restrict__ P, int64_t n, int64_t * __restrict__ out) {
    #pragma omp parallel for schedule(static) if(n >= 4096)
    for (int64_t i = 0; i < n; ++i) {
        int64_t b0 = py_floordiv8((int64_t)P[i * 3 + 0]);
        int64_t b1 = py_floordiv8((int64_t)P[i * 3 + 1]);
        int64_t b2 = py_floordiv8((int64_t)P[i * 3 + 2]);
        out[i] = make_cell_key(b0, b1, b2);
    }
}

/* -------------------------------------------------------------------------
 * 4. nearest_hash_cpu — exact match to stitch.py nearest(Q, P, K, I, rad=5.5)
 *    Cell size 8, 27-neighbor search (-1..1)^3, strict `<` tie-breaking in
 *    (a, b, e, j) order. Matches both float32 (cutw.load) and float64 inputs.
 * ------------------------------------------------------------------------- */
void nearest_hash_cpu_f32(
    const float * __restrict__ Q, int64_t n_q,
    const float * __restrict__ P, int64_t n_p,
    const int64_t * __restrict__ K_sorted,
    const int64_t * __restrict__ I_sorted,
    int64_t n_k,
    double rad,
    int64_t * __restrict__ out
) {
    (void)n_p;
    const double rad2 = rad * rad;
    #pragma omp parallel for schedule(static) if(n_q >= 1024)
    for (int64_t i = 0; i < n_q; ++i) {
        const float q0 = Q[i * 3 + 0];
        const float q1 = Q[i * 3 + 1];
        const float q2 = Q[i * 3 + 2];
        const int64_t b0 = py_floordiv8((int64_t)q0);
        const int64_t b1 = py_floordiv8((int64_t)q1);
        const int64_t b2 = py_floordiv8((int64_t)q2);
        double best = rad2;
        int64_t best_idx = -1;

        for (int a = -1; a <= 1; ++a) {
            const int64_t c0 = b0 + a;
            if (c0 < 0) continue;
            for (int b = -1; b <= 1; ++b) {
                const int64_t c1 = b1 + b;
                if (c1 < 0) continue;
                for (int e = -1; e <= 1; ++e) {
                    const int64_t c2 = b2 + e;
                    if (c2 < 0) continue;
                    const int64_t kk = make_cell_key(c0, c1, c2);
                    int64_t j = lower_bound_i64(K_sorted, n_k, kk);
                    while (j < n_k && K_sorted[j] == kk) {
                        const int64_t w = I_sorted[j];
                        ++j;
                        const float d0 = P[w * 3 + 0] - q0;
                        const float d1 = P[w * 3 + 1] - q1;
                        const float d2 = P[w * 3 + 2] - q2;
                        const float r = (d0 * d0 + d1 * d1) + d2 * d2;
                        if ((double)r < best) {
                            best = (double)r;
                            best_idx = w;
                        }
                    }
                }
            }
        }
        out[i] = best_idx;
    }
}

void nearest_hash_cpu(
    const double * __restrict__ Q, int64_t n_q,
    const double * __restrict__ P, int64_t n_p,
    const int64_t * __restrict__ K_sorted,
    const int64_t * __restrict__ I_sorted,
    int64_t n_k,
    double rad,
    int64_t * __restrict__ out
) {
    (void)n_p;
    const double rad2 = rad * rad;
    #pragma omp parallel for schedule(static) if(n_q >= 1024)
    for (int64_t i = 0; i < n_q; ++i) {
        const double q0 = Q[i * 3 + 0];
        const double q1 = Q[i * 3 + 1];
        const double q2 = Q[i * 3 + 2];
        const int64_t b0 = py_floordiv8((int64_t)q0);
        const int64_t b1 = py_floordiv8((int64_t)q1);
        const int64_t b2 = py_floordiv8((int64_t)q2);
        double best = rad2;
        int64_t best_idx = -1;

        for (int a = -1; a <= 1; ++a) {
            const int64_t c0 = b0 + a;
            if (c0 < 0) continue;
            for (int b = -1; b <= 1; ++b) {
                const int64_t c1 = b1 + b;
                if (c1 < 0) continue;
                for (int e = -1; e <= 1; ++e) {
                    const int64_t c2 = b2 + e;
                    if (c2 < 0) continue;
                    const int64_t kk = make_cell_key(c0, c1, c2);
                    int64_t j = lower_bound_i64(K_sorted, n_k, kk);
                    while (j < n_k && K_sorted[j] == kk) {
                        const int64_t w = I_sorted[j];
                        ++j;
                        const double d0 = P[w * 3 + 0] - q0;
                        const double d1 = P[w * 3 + 1] - q1;
                        const double d2 = P[w * 3 + 2] - q2;
                        const double r = (d0 * d0 + d1 * d1) + d2 * d2;
                        if (r < best) {
                            best = r;
                            best_idx = w;
                        }
                    }
                }
            }
        }
        out[i] = best_idx;
    }
}
