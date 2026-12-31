#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef void (*dsysv_fn)(
    const char *uplo, const int32_t *n, const int32_t *nrhs,
    double *a, const int32_t *lda, int32_t *ipiv,
    double *b, const int32_t *ldb,
    double *work, const int32_t *lwork, int32_t *info
);

static inline double tps_val(int64_t r2, const double *lut, int32_t lut_max) {
    if (r2 == 0) return 0.0;
    if (r2 < lut_max) return lut[r2];
    double rf = (double)r2;
    return rf * log(sqrt(rf));
}

/*
 * Solves thin-plate-spline (smoothing=sm, degree=1, 2D integer coords) for n_b query points.
 * Assumes idx is shape (n_b, k) int64 row-major, A_y/A_x are (n_a,) int64, X is (n_a, s) float64 row-major,
 * b_y/b_x are (n_b,) int64, out is (n_b, s) float64 row-major, status is (n_b,) int32 (0=ok, else fallback).
 */
int tps_solve_batch(
    dsysv_fn dsysv,
    int32_t n_b, int32_t k, int32_t s,
    const int64_t *A_y, const int64_t *A_x,
    const double *X,
    const int64_t *b_y, const int64_t *b_x,
    const int64_t *idx,
    const double *lut, int32_t lut_max,
    double sm,
    double *out,
    int32_t *status
) {
    int32_t n_tot = k + 3;
    char uplo = 'L';
    int32_t lwork = -1, info = 0;
    double wk_query = 0.0;

    double *lhs = (double *)malloc((size_t)n_tot * (size_t)n_tot * sizeof(double));
    double *rhs = (double *)malloc((size_t)n_tot * (size_t)s * sizeof(double));
    int32_t *ipiv = (int32_t *)malloc((size_t)n_tot * sizeof(int32_t));
    int64_t *ny = (int64_t *)malloc((size_t)k * sizeof(int64_t));
    int64_t *nx = (int64_t *)malloc((size_t)k * sizeof(int64_t));
    double *py = (double *)malloc((size_t)k * sizeof(double));
    double *px = (double *)malloc((size_t)k * sizeof(double));
    double *vec = (double *)malloc((size_t)n_tot * sizeof(double));
    if (!lhs || !rhs || !ipiv || !ny || !nx || !py || !px || !vec) {
        free(lhs); free(rhs); free(ipiv); free(ny); free(nx); free(py); free(px); free(vec);
        return -1;
    }

    dsysv(&uplo, &n_tot, &s, lhs, &n_tot, ipiv, rhs, &n_tot, &wk_query, &lwork, &info);
    lwork = (info == 0 && wk_query > 0) ? (int32_t)wk_query : (n_tot * 64);
    if (lwork < n_tot * 64) lwork = n_tot * 64;
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    if (!work) {
        free(lhs); free(rhs); free(ipiv); free(ny); free(nx); free(py); free(px); free(vec);
        return -1;
    }

    int32_t ok_count = 0;
    for (int32_t q = 0; q < n_b; q++) {
        const int64_t *nbr = idx + (size_t)q * (size_t)k;
        int64_t ymin = A_y[nbr[0]], ymax = ymin;
        int64_t xmin = A_x[nbr[0]], xmax = xmin;
        for (int32_t i = 0; i < k; i++) {
            int64_t yi = A_y[nbr[i]];
            int64_t xi = A_x[nbr[i]];
            ny[i] = yi;
            nx[i] = xi;
            if (yi < ymin) ymin = yi;
            if (yi > ymax) ymax = yi;
            if (xi < xmin) xmin = xi;
            if (xi > xmax) xmax = xi;
        }

        double sy_sh = 0.5 * (double)(ymin + ymax);
        double sx_sh = 0.5 * (double)(xmin + xmax);
        double sy_sc = 0.5 * (double)(ymax - ymin);
        double sx_sc = 0.5 * (double)(xmax - xmin);
        if (sy_sc == 0.0) sy_sc = 1.0;
        if (sx_sc == 0.0) sx_sc = 1.0;
        for (int32_t i = 0; i < k; i++) {
            py[i] = ((double)ny[i] - sy_sh) / sy_sc;
            px[i] = ((double)nx[i] - sx_sh) / sx_sc;
        }

        /* Build ONLY lower triangle (column-major Fortran layout) since uplo='L' */
        for (int32_t j = 0; j < k; j++) {
            double *col = lhs + (size_t)j * (size_t)n_tot;
            int64_t yj = ny[j], xj = nx[j];
            col[j] = sm;
            for (int32_t i = j + 1; i < k; i++) {
                int64_t dy = ny[i] - yj;
                int64_t dx = nx[i] - xj;
                col[i] = tps_val(dy * dy + dx * dx, lut, lut_max);
            }
            col[k]     = 1.0;
            col[k + 1] = py[j];
            col[k + 2] = px[j];
        }
        for (int32_t j = k; j < n_tot; j++) {
            double *col = lhs + (size_t)j * (size_t)n_tot;
            for (int32_t i = j; i < n_tot; i++) col[i] = 0.0;
        }

        /* RHS column-major (n_tot, s) */
        for (int32_t c = 0; c < s; c++) {
            double *rcol = rhs + (size_t)c * (size_t)n_tot;
            for (int32_t i = 0; i < k; i++) {
                rcol[i] = X[(size_t)nbr[i] * (size_t)s + (size_t)c];
            }
            rcol[k] = 0.0;
            rcol[k + 1] = 0.0;
            rcol[k + 2] = 0.0;
        }

        dsysv(&uplo, &n_tot, &s, lhs, &n_tot, ipiv, rhs, &n_tot, work, &lwork, &info);
        if (info != 0) {
            status[q] = info;
            continue;
        }
        status[q] = 0;
        ok_count++;

        int64_t qy = b_y[q], qx = b_x[q];
        for (int32_t i = 0; i < k; i++) {
            int64_t dy = qy - ny[i];
            int64_t dx = qx - nx[i];
            vec[i] = tps_val(dy * dy + dx * dx, lut, lut_max);
        }
        vec[k]     = 1.0;
        vec[k + 1] = ((double)qy - sy_sh) / sy_sc;
        vec[k + 2] = ((double)qx - sx_sh) / sx_sc;

        double *oq = out + (size_t)q * (size_t)s;
        for (int32_t c = 0; c < s; c++) {
            const double *rcol = rhs + (size_t)c * (size_t)n_tot;
            double acc = 0.0;
            for (int32_t i = 0; i < n_tot; i++) {
                acc += vec[i] * rcol[i];
            }
            oq[c] = acc;
        }
    }

    free(work); free(lhs); free(rhs); free(ipiv); free(ny); free(nx); free(py); free(px); free(vec);
    return ok_count;
}
