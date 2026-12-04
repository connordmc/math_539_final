#ifndef GPFA_TYPES_H
#define GPFA_TYPES_H

/*
 * types.h — basic scalar types, matrix/vector views, and helper macros.
 *
 * Conventions used across the whole project:
 *   - All floating point math is f64 (double).
 *   - Matrices are COLUMN-MAJOR (like LAPACK / MATLAB / Yu et al.):
 *         element (i, j) lives at data[i + j * stride]
 *     so a column is contiguous. Y (q x T) stores one time bin per column,
 *     which means y_{:,t} is a contiguous vector.
 *   - `stride` >= rows. Normally stride == rows; a larger stride lets a Mat
 *     be a *view* (sub-block) of a bigger matrix without copying.
 *   - Mat/Vec never own memory. Memory always comes from an Arena.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

typedef double   f64;
typedef float    f32;
typedef int32_t  i32;
typedef int64_t  i64;
typedef uint8_t  u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int      b32;

#define KB(x) ((u64)(x) << 10)
#define MB(x) ((u64)(x) << 20)
#define GB(x) ((u64)(x) << 30)

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define ARRAY_COUNT(a) (sizeof(a) / sizeof((a)[0]))

#define ASSERT(cond)                                                        \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "ASSERT failed: %s  (%s:%d)\n", #cond,          \
                    __FILE__, __LINE__);                                    \
            abort();                                                        \
        }                                                                   \
    } while (0)

#define TODO(msg) /* marker for unimplemented outline steps */

/* Dense column-major matrix view. */
typedef struct {
    i32  rows;
    i32  cols;
    i32  stride;   /* leading dimension (>= rows) */
    f64 *data;
} Mat;

/* Dense vector view (contiguous). */
typedef struct {
    i32  n;
    f64 *data;
} Vec;

/* Element access: MAT(m, i, j) is an lvalue. */
#define MAT(m, i, j) ((m).data[(size_t)(i) + (size_t)(j) * (size_t)(m).stride])
#define VEC(v, i)    ((v).data[(i)])

/* Column j of m as a Vec view (no copy). */
static inline Vec mat_col(Mat m, i32 j) {
    Vec v = { m.rows, m.data + (size_t)j * (size_t)m.stride };
    return v;
}

/* Sub-block view m[r0:r0+nr, c0:c0+nc] (no copy). */
static inline Mat mat_view(Mat m, i32 r0, i32 c0, i32 nr, i32 nc) {
    Mat s = { nr, nc, m.stride, m.data + (size_t)r0 + (size_t)c0 * (size_t)m.stride };
    return s;
}

#endif /* GPFA_TYPES_H */
