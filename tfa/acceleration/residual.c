/* Assemble the residual regressor's selected columns from full query batches. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

enum { QUANTILES = 99, SUMMARY = 7 };

static double logadd(double a, double b) {
    if (a == b) {
        return a + log(2.0);
    }
    if (a > b) {
        return a + log1p(exp(b - a));
    }
    return b + log1p(exp(a - b));
}

static int compare(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Valid quantiles are already sorted except for roundoff allowed by the original
   summary routine. Sort those rare rows before evaluating the Bayes point. */
static int bayes_point(const double *q, double *answer) {
    double y[QUANTILES], right[QUANTILES + 1];
    int ordered = 1;
    for (size_t i = 0; i < QUANTILES; ++i) {
        if (!isfinite(q[i]) || (i > 0 && q[i] - q[i - 1] < -1e-12)) {
            return 1;
        }
        if (i > 0 && q[i] < q[i - 1]) {
            ordered = 0;
        }
        y[i] = q[i];
    }
    if (!ordered) {
        qsort(y, QUANTILES, sizeof(double), compare);
    }
    double anchor = y[QUANTILES / 2];
    right[QUANTILES] = -INFINITY;
    for (size_t i = QUANTILES; i-- > 0;) {
        y[i] -= anchor;
        if (!isfinite(y[i])) {
            return 2;
        }
        right[i] = logadd(right[i + 1], y[i]);
    }
    double left = -INFINITY;
    for (size_t i = 0; i < QUANTILES; ++i) {
        double previous = left;
        left = logadd(left, -y[i]);
        if (left + y[i] >= right[i + 1] - y[i]) {
            double candidate = y[i];
            if (i > 0) {
                double stationary = 0.5 * right[i] - 0.5 * previous;
                if (stationary < candidate) {
                    candidate = stationary;
                }
            }
            *answer = candidate + anchor;
            return 0;
        }
    }
    return 2;
}

/* The single-request path writes the selected features directly into one
   contiguous row, preserving the fitted feature order. */
static int prepare_row(const double *compact, const double *q, const double *state,
                       const int64_t *keep, size_t compact_width, size_t keep_count,
                       const int64_t *lower, const int64_t *upper,
                       const double *interval, const double *offset, double *base, double *output) {
    int status = bayes_point(q, base);
    if (status != 0) {
        return status;
    }
    double summary[SUMMARY] = {*base};
    for (size_t i = 0; i < 3; ++i) {
        double low = q[lower[i]];
        double high = q[upper[i]];
        summary[i + 1] = lower[i] == upper[i] ? low : ((high - low) / interval[i]) * offset[i] + low;
    }
    summary[4] = summary[2] - summary[1];
    summary[5] = summary[3] - summary[2];
    summary[6] = summary[3] - summary[1];

    for (size_t i = 0; i < keep_count; ++i) {
        size_t column = (size_t)keep[i];
        if (column < compact_width) {
            output[i] = compact[column];
        } else if (column < compact_width + SUMMARY) {
            output[i] = summary[column - compact_width];
        } else {
            output[i] = state[column - compact_width - SUMMARY];
        }
    }
    return 0;
}

size_t tfa_prepare_residual(const double *query, const double *quantiles, const double *operators,
                            const int64_t *keep, size_t count, size_t query_width, size_t state_width,
                            size_t keep_count, const int64_t *lower, const int64_t *upper,
                            const double *interval, const double *offset, double *base, double *output) {
    for (size_t i = 0; i < count; ++i) {
        if (prepare_row(query + i * query_width, quantiles + i * QUANTILES, operators + i * state_width,
                        keep, query_width, keep_count, lower, upper, interval, offset,
                        base + i, output + i * keep_count) != 0) {
            return i + 1;
        }
    }
    return 0;
}
