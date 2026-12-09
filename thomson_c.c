#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

/*
 * High-performance Thomson problem energy and tangent-projected gradient kernels.
 *
 * 1. thomson_energy_grad:
 *    Full N(N-1)/2 evaluation with SoA layout for AVX2 vectorization and
 *    extended-precision outer accumulation of energy.
 *
 * 2. thomson_sym_energy_grad:
 *    Exploits exact point-group symmetry G: evaluates interactions only between
 *    n_reps orbit representatives (with multiplicities rep_weights[a]) and all
 *    n_total points. Gives ~|G|/2 speedup with exact energy and pulled-back
 *    representative gradients (tangent-projected).
 *
 * 3. thomson_energy_grad_ld:
 *    80-bit long-double accumulation for ultra-high-precision final polishing
 *    to ||grad|| < 1e-12 even at N=4352.
 */

double thomson_energy_grad(int n, const double *pts, double *grad) {
    double *xs = (double *)malloc((size_t)n * sizeof(double));
    double *ys = (double *)malloc((size_t)n * sizeof(double));
    double *zs = (double *)malloc((size_t)n * sizeof(double));
    double *inv_norm = (double *)malloc((size_t)n * sizeof(double));
    if (!xs || !ys || !zs || !inv_norm) {
        free(xs); free(ys); free(zs); free(inv_norm);
        return NAN;
    }

    for (int i = 0; i < n; i++) {
        double px = pts[3 * i + 0];
        double py = pts[3 * i + 1];
        double pz = pts[3 * i + 2];
        double r2 = px * px + py * py + pz * pz;
        double inv_r = (r2 > 0.0) ? (1.0 / sqrt(r2)) : 0.0;
        inv_norm[i] = inv_r;
        xs[i] = px * inv_r;
        ys[i] = py * inv_r;
        zs[i] = pz * inv_r;
    }

    long double total_energy = 0.0L;

    if (grad) {
        double *gx_tot = (double *)calloc((size_t)n, sizeof(double));
        double *gy_tot = (double *)calloc((size_t)n, sizeof(double));
        double *gz_tot = (double *)calloc((size_t)n, sizeof(double));
        if (!gx_tot || !gy_tot || !gz_tot) {
            free(xs); free(ys); free(zs); free(inv_norm);
            free(gx_tot); free(gy_tot); free(gz_tot);
            return NAN;
        }

        #pragma omp parallel
        {
            double *gx_p = (double *)calloc((size_t)n, sizeof(double));
            double *gy_p = (double *)calloc((size_t)n, sizeof(double));
            double *gz_p = (double *)calloc((size_t)n, sizeof(double));
            long double e_priv = 0.0L;

            #pragma omp for schedule(static, 16)
            for (int i = 0; i < n; i++) {
                double xi = xs[i];
                double yi = ys[i];
                double zi = zs[i];
                double gix = 0.0, giy = 0.0, giz = 0.0;
                double ei = 0.0;

                for (int j = i + 1; j < n; j++) {
                    double dx = xi - xs[j];
                    double dy = yi - ys[j];
                    double dz = zi - zs[j];
                    double r2 = dx * dx + dy * dy + dz * dz;
                    double inv_r = 1.0 / sqrt(r2);
                    double inv_r3 = inv_r * inv_r * inv_r;

                    ei += inv_r;

                    double fx = dx * inv_r3;
                    double fy = dy * inv_r3;
                    double fz = dz * inv_r3;

                    gix -= fx;
                    giy -= fy;
                    giz -= fz;

                    gx_p[j] += fx;
                    gy_p[j] += fy;
                    gz_p[j] += fz;
                }

                e_priv += (long double)ei;
                gx_p[i] += gix;
                gy_p[i] += giy;
                gz_p[i] += giz;
            }

            #pragma omp critical
            {
                total_energy += e_priv;
                for (int k = 0; k < n; k++) {
                    gx_tot[k] += gx_p[k];
                    gy_tot[k] += gy_p[k];
                    gz_tot[k] += gz_p[k];
                }
            }
            free(gx_p); free(gy_p); free(gz_p);
        }

        for (int i = 0; i < n; i++) {
            double xi = xs[i], yi = ys[i], zi = zs[i];
            double gx = gx_tot[i], gy = gy_tot[i], gz = gz_tot[i];
            double dot = xi * gx + yi * gy + zi * gz;
            double inv_r = inv_norm[i];
            grad[3 * i + 0] = (gx - dot * xi) * inv_r;
            grad[3 * i + 1] = (gy - dot * yi) * inv_r;
            grad[3 * i + 2] = (gz - dot * zi) * inv_r;
        }

        free(gx_tot); free(gy_tot); free(gz_tot);
    } else {
        #pragma omp parallel
        {
            long double e_priv = 0.0L;
            #pragma omp for schedule(static, 16)
            for (int i = 0; i < n; i++) {
                double xi = xs[i], yi = ys[i], zi = zs[i];
                double ei = 0.0;
                for (int j = i + 1; j < n; j++) {
                    double dx = xi - xs[j];
                    double dy = yi - ys[j];
                    double dz = zi - zs[j];
                    double r2 = dx * dx + dy * dy + dz * dz;
                    ei += 1.0 / sqrt(r2);
                }
                e_priv += (long double)ei;
            }
            #pragma omp critical
            {
                total_energy += e_priv;
            }
        }
    }

    free(xs); free(ys); free(zs); free(inv_norm);
    return (double)total_energy;
}


/*
 * Symmetry-reduced Thomson energy & gradient.
 * all_pts: (n_total, 3) normalized unit vectors on S^2.
 * rep_indices: length n_reps, index in [0, n_total) of each orbit representative.
 * rep_weights: length n_reps, orbit size s_a (sum s_a == n_total).
 * rep_grad: (n_reps, 3) output; stores tangent-projected s_a * grad_{x_{r_a}} E
 *           (or NULL if only energy is needed).
 *
 * Valid whenever the full set all_pts is invariant under an orthogonal group G
 * and each orbit has representative rep_indices[a] of multiplicity rep_weights[a].
 */
double thomson_sym_energy_grad(
    int n_total,
    const double *all_pts,
    int n_reps,
    const int *rep_indices,
    const double *rep_weights,
    double *rep_grad
) {
    double *xs = (double *)malloc((size_t)n_total * sizeof(double));
    double *ys = (double *)malloc((size_t)n_total * sizeof(double));
    double *zs = (double *)malloc((size_t)n_total * sizeof(double));
    if (!xs || !ys || !zs) {
        free(xs); free(ys); free(zs);
        return NAN;
    }

    for (int i = 0; i < n_total; i++) {
        xs[i] = all_pts[3 * i + 0];
        ys[i] = all_pts[3 * i + 1];
        zs[i] = all_pts[3 * i + 2];
    }

    long double total_energy = 0.0L;

    #pragma omp parallel
    {
        long double e_priv = 0.0L;

        #pragma omp for schedule(static)
        for (int a = 0; a < n_reps; a++) {
            int idx = rep_indices[a];
            double w = rep_weights[a];
            double xi = xs[idx];
            double yi = ys[idx];
            double zi = zs[idx];
            double ei = 0.0;
            double gix = 0.0, giy = 0.0, giz = 0.0;

            if (rep_grad) {
                for (int j = 0; j < idx; j++) {
                    double dx = xi - xs[j];
                    double dy = yi - ys[j];
                    double dz = zi - zs[j];
                    double r2 = dx * dx + dy * dy + dz * dz;
                    double inv_r = 1.0 / sqrt(r2);
                    double inv_r3 = inv_r * inv_r * inv_r;
                    ei += inv_r;
                    gix -= dx * inv_r3;
                    giy -= dy * inv_r3;
                    giz -= dz * inv_r3;
                }
                for (int j = idx + 1; j < n_total; j++) {
                    double dx = xi - xs[j];
                    double dy = yi - ys[j];
                    double dz = zi - zs[j];
                    double r2 = dx * dx + dy * dy + dz * dz;
                    double inv_r = 1.0 / sqrt(r2);
                    double inv_r3 = inv_r * inv_r * inv_r;
                    ei += inv_r;
                    gix -= dx * inv_r3;
                    giy -= dy * inv_r3;
                    giz -= dz * inv_r3;
                }
                double dot = xi * gix + yi * giy + zi * giz;
                rep_grad[3 * a + 0] = w * (gix - dot * xi);
                rep_grad[3 * a + 1] = w * (giy - dot * yi);
                rep_grad[3 * a + 2] = w * (giz - dot * zi);
            } else {
                for (int j = 0; j < idx; j++) {
                    double dx = xi - xs[j];
                    double dy = yi - ys[j];
                    double dz = zi - zs[j];
                    ei += 1.0 / sqrt(dx * dx + dy * dy + dz * dz);
                }
                for (int j = idx + 1; j < n_total; j++) {
                    double dx = xi - xs[j];
                    double dy = yi - ys[j];
                    double dz = zi - zs[j];
                    ei += 1.0 / sqrt(dx * dx + dy * dy + dz * dz);
                }
            }

            e_priv += 0.5L * (long double)w * (long double)ei;
        }

        #pragma omp critical
        {
            total_energy += e_priv;
        }
    }

    free(xs); free(ys); free(zs);
    return (double)total_energy;
}


/*
 * Extended-precision (80-bit long double) full 3N energy & tangent-projected gradient.
 * Eliminates radial-projection cancellation error when polishing to ||grad|| < 1e-12.
 */
double thomson_energy_grad_ld(int n, const double *pts, double *grad) {
    long double *xs = (long double *)malloc((size_t)n * sizeof(long double));
    long double *ys = (long double *)malloc((size_t)n * sizeof(long double));
    long double *zs = (long double *)malloc((size_t)n * sizeof(long double));
    long double *inv_norm = (long double *)malloc((size_t)n * sizeof(long double));
    long double *gx_tot = (long double *)calloc((size_t)n, sizeof(long double));
    long double *gy_tot = (long double *)calloc((size_t)n, sizeof(long double));
    long double *gz_tot = (long double *)calloc((size_t)n, sizeof(long double));
    if (!xs || !ys || !zs || !inv_norm || !gx_tot || !gy_tot || !gz_tot) {
        free(xs); free(ys); free(zs); free(inv_norm);
        free(gx_tot); free(gy_tot); free(gz_tot);
        return NAN;
    }

    for (int i = 0; i < n; i++) {
        long double px = (long double)pts[3 * i + 0];
        long double py = (long double)pts[3 * i + 1];
        long double pz = (long double)pts[3 * i + 2];
        long double r2 = px * px + py * py + pz * pz;
        long double inv_r = (r2 > 0.0L) ? (1.0L / sqrtl(r2)) : 0.0L;
        inv_norm[i] = inv_r;
        xs[i] = px * inv_r;
        ys[i] = py * inv_r;
        zs[i] = pz * inv_r;
    }

    long double total_energy = 0.0L;

    #pragma omp parallel
    {
        long double *gx_p = (long double *)calloc((size_t)n, sizeof(long double));
        long double *gy_p = (long double *)calloc((size_t)n, sizeof(long double));
        long double *gz_p = (long double *)calloc((size_t)n, sizeof(long double));
        long double e_priv = 0.0L;

        #pragma omp for schedule(static, 16)
        for (int i = 0; i < n; i++) {
            long double xi = xs[i], yi = ys[i], zi = zs[i];
            long double gix = 0.0L, giy = 0.0L, giz = 0.0L;
            long double ei = 0.0L;

            for (int j = i + 1; j < n; j++) {
                long double dx = xi - xs[j];
                long double dy = yi - ys[j];
                long double dz = zi - zs[j];
                long double r2 = dx * dx + dy * dy + dz * dz;
                long double inv_r = 1.0L / sqrtl(r2);
                long double inv_r3 = inv_r * inv_r * inv_r;

                ei += inv_r;

                long double fx = dx * inv_r3;
                long double fy = dy * inv_r3;
                long double fz = dz * inv_r3;

                gix -= fx;
                giy -= fy;
                giz -= fz;

                gx_p[j] += fx;
                gy_p[j] += fy;
                gz_p[j] += fz;
            }

            e_priv += ei;
            gx_p[i] += gix;
            gy_p[i] += giy;
            gz_p[i] += giz;
        }

        #pragma omp critical
        {
            total_energy += e_priv;
            for (int k = 0; k < n; k++) {
                gx_tot[k] += gx_p[k];
                gy_tot[k] += gy_p[k];
                gz_tot[k] += gz_p[k];
            }
        }
        free(gx_p); free(gy_p); free(gz_p);
    }

    if (grad) {
        for (int i = 0; i < n; i++) {
            long double xi = xs[i], yi = ys[i], zi = zs[i];
            long double gx = gx_tot[i], gy = gy_tot[i], gz = gz_tot[i];
            long double dot = xi * gx + yi * gy + zi * gz;
            long double inv_r = inv_norm[i];
            grad[3 * i + 0] = (double)((gx - dot * xi) * inv_r);
            grad[3 * i + 1] = (double)((gy - dot * yi) * inv_r);
            grad[3 * i + 2] = (double)((gz - dot * zi) * inv_r);
        }
    }

    free(xs); free(ys); free(zs); free(inv_norm);
    free(gx_tot); free(gy_tot); free(gz_tot);
    return (double)total_energy;
}
