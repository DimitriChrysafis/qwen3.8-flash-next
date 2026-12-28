#include "kernel.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "util.h"

#define Q4_CHUNK_MIN (1 << 18)
#define Q4_UNPACK_MIN 16
#define Q4_UNPACK_ROWS 64
#define BF16_CHUNK_MIN (1 << 18)
#define BF16_DOT_MAX 2

static float sum_squares(const float *x, size_t n) {
    float ss;
    vDSP_svesq(x, 1, &ss, n);
    return ss;
}

void kernel_rmsnorm(const float *x, const float *w, size_t n, float eps,
                    float *y) {
    float ss = sum_squares(x, n);
    float r = 1.0f / sqrtf(ss / (float)n + eps);
    if (w) {
        for (size_t i = 0; i < n; i++) y[i] = x[i] * r * w[i];
    } else {
        for (size_t i = 0; i < n; i++) y[i] = x[i] * r;
    }
}

void kernel_rmsnorm_grouped(const float *x, const float *w, size_t n,
                            size_t group, size_t rows, float eps, float *y) {
    size_t groups = n / group;
    size_t groups_per_row = rows ? groups / rows : groups;
    for (size_t g = 0; g < groups; g++) {
        const float *xg = x + g * group;
        const float *wg = w ? w + (g % groups_per_row) * group : NULL;
        kernel_rmsnorm(xg, wg, group, eps, y + g * group);
    }
}

#define EXP_BLOCK 512

// t[i] = 1 + exp(-x[i])
static void logistic_denominator(const float *x, int n, float *t) {
    for (int i = 0; i < n; i++) t[i] = -x[i];
    vvexpf(t, t, &n);
    for (int i = 0; i < n; i++) t[i] += 1.0f;
}

void kernel_silu(const float *x, size_t n, float *y) {
    float t[EXP_BLOCK];
    for (size_t at = 0; at < n; at += EXP_BLOCK) {
        int len = (int)(n - at < EXP_BLOCK ? n - at : EXP_BLOCK);
        logistic_denominator(x + at, len, t);
        for (int i = 0; i < len; i++) y[at + i] = x[at + i] / t[i];
    }
}

void kernel_sigmoid(const float *x, size_t n, float *y) {
    float t[EXP_BLOCK];
    for (size_t at = 0; at < n; at += EXP_BLOCK) {
        int len = (int)(n - at < EXP_BLOCK ? n - at : EXP_BLOCK);
        logistic_denominator(x + at, len, t);
        for (int i = 0; i < len; i++) y[at + i] = 1.0f / t[i];
    }
}

void kernel_add(const float *a, const float *b, size_t n, float *y) {
    for (size_t i = 0; i < n; i++) y[i] = a[i] + b[i];
}

void kernel_scale(const float *x, float s, size_t n, float *y) {
    for (size_t i = 0; i < n; i++) y[i] = x[i] * s;
}

void kernel_mul(const float *a, const float *b, size_t n, float *y) {
    for (size_t i = 0; i < n; i++) y[i] = a[i] * b[i];
}

void kernel_softmax(float *x, size_t n) {
    float top, sum;
    int count = (int)n;
    vDSP_maxv(x, 1, &top, n);
    for (size_t i = 0; i < n; i++) x[i] -= top;
    vvexpf(x, x, &count);
    vDSP_sve(x, 1, &sum, n);
    float inv = 1.0f / sum;
    for (size_t i = 0; i < n; i++) x[i] *= inv;
}

void kernel_l2norm(const float *x, size_t n, float eps, float *y) {
    float r = 1.0f / sqrtf(sum_squares(x, n) + eps);
    for (size_t i = 0; i < n; i++) y[i] = x[i] * r;
}

void kernel_rope_partial(const float *x, size_t rows, size_t n, size_t d,
                         const float *cos, const float *sin, float *y) {
    size_t half = d / 2;
    for (size_t r = 0; r < rows; r++) {
        const float *xr = x + r * n;
        float *yr = y + r * n;
        for (size_t i = 0; i < half; i++) {
            float x0 = xr[i], x1 = xr[i + half];
            yr[i] = x0 * cos[i] - x1 * sin[i];
            yr[i + half] = x0 * sin[i] + x1 * cos[i];
        }
        if (d < n) memcpy(yr + d, xr + d, (n - d) * sizeof(float));
    }
}

void kernel_rope_partial_rows(const float *x, size_t rows, size_t n, size_t d,
                              const float *cos, const float *sin, float *y) {
    size_t half = d / 2;
    for (size_t r = 0; r < rows; r++) {
        const float *xr = x + r * n;
        const float *cr = cos + r * half;
        const float *sr = sin + r * half;
        float *yr = y + r * n;
        for (size_t i = 0; i < half; i++) {
            float x0 = xr[i], x1 = xr[i + half];
            yr[i] = x0 * cr[i] - x1 * sr[i];
            yr[i + half] = x0 * sr[i] + x1 * cr[i];
        }
        if (d < n) memcpy(yr + d, xr + d, (n - d) * sizeof(float));
    }
}

// quickselect-based partial selection: partition so the k largest values'
// indices occupy out[0..k)
static void kth_largest(const float *x, int *idx, size_t n, size_t k) {
    size_t lo = 0, hi = n;
    for (;;) {
        size_t pivot = lo + (hi - lo) / 2;
        float pv = x[idx[pivot]];
        int tmp = idx[pivot];
        idx[pivot] = idx[hi - 1];
        idx[hi - 1] = tmp;
        size_t store = lo;
        for (size_t i = lo; i < hi - 1; i++) {
            if (x[idx[i]] > pv) {
                tmp = idx[i];
                idx[i] = idx[store];
                idx[store] = tmp;
                store++;
            }
        }
        tmp = idx[store];
        idx[store] = idx[hi - 1];
        idx[hi - 1] = tmp;
        if (store == k - 1) return;
        if (store < k - 1) lo = store + 1;
        else hi = store;
    }
}

#define TOPK_STACK_INTS 1024

void kernel_topk_indices(const float *x, size_t n, size_t k, int *out) {
    if (k == 0 || n == 0) return;
    if (k >= n) {
        for (size_t i = 0; i < n; i++) out[i] = (int)i;
        return;
    }
    int stack_idx[TOPK_STACK_INTS];
    int *idx = n <= TOPK_STACK_INTS ? stack_idx : xmalloc(n * sizeof(int));
    for (size_t i = 0; i < n; i++) idx[i] = (int)i;
    kth_largest(x, idx, n, k);
    memcpy(out, idx, k * sizeof(int));
    if (idx != stack_idx) free(idx);
}

void kernel_dequant_q4(const uint32_t *q, const float *scales,
                       const float *biases, size_t rows, size_t cols,
                       size_t group_size, float *out) {
    size_t words = cols / 8; // 8 nibbles per u32
    size_t groups = cols / group_size;
    for (size_t r = 0; r < rows; r++) {
        const uint32_t *qr = q + r * words;
        const float *sr = scales + r * groups;
        const float *br = biases + r * groups;
        float *orow = out + r * cols;
        for (size_t g = 0; g < groups; g++) {
            float s = sr[g], b = br[g];
            for (size_t w = 0; w < group_size / 8; w++) {
                uint32_t v = qr[g * (group_size / 8) + w];
                for (int i = 0; i < 8; i++) {
                    orow[g * group_size + w * 8 + i] =
                        (float)((v >> (4 * i)) & 0xF) * s + b;
                }
            }
        }
    }
}

void kernel_dequant_q4_row(const uint32_t *q, const float *scales,
                           const float *biases, size_t cols,
                           size_t group_size, float *out) {
    kernel_dequant_q4(q, scales, biases, 1, cols, group_size, out);
}

void gemm_fp32(int M, int N, int K, const float *A, const float *W,
               float *C) {
    if (M <= 0 || N <= 0) return;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, A, K,
                W, K, 0.0f, C, N);
}

// bf16 x fp32 matmul via BNNS (AMX-accelerated on apple silicon)
// C[M,N] = A[M,K] @ W^T[N,K]
// bf16 x fp32 matmul via BNNS (AMX-accelerated on apple silicon)
// C[M,N] = A[M,K] @ W^T[N,K]
static void bnns_bf16(int M, int N, int K, const float *A, const uint16_t *W, float *C) {
    BNNSNDArrayDescriptor iA = {
        .layout = BNNSDataLayoutRowMajorMatrix,
        .data_type = BNNSDataTypeFloat32,
        .data = (void *)A,
        .size = {K, M, 1, 1},
        .stride = {1, K, K * M, K * M},
    };
    BNNSNDArrayDescriptor iB = {
        .layout = BNNSDataLayoutRowMajorMatrix,
        .data_type = BNNSDataTypeBFloat16,
        .data = (void *)W,
        .size = {K, N, 1, 1},
        .stride = {1, K, K * N, K * N},
    };
    BNNSNDArrayDescriptor o = {
        .layout = BNNSDataLayoutRowMajorMatrix,
        .data_type = BNNSDataTypeFloat32,
        .data = C,
        .size = {N, M, 1, 1},
        .stride = {1, N, N * M, N * M},
    };
    static void *workspace = NULL;
    static size_t workspace_size = 0;
    size_t need = (size_t)BNNSMatMulWorkspaceSize(false, true, 1.0f, &iA, &iB,
                                                  &o, NULL);
    if (need > workspace_size) {
        free(workspace);
        workspace = xmalloc(need ? need : 1);
        workspace_size = need;
    }
    int rc = BNNSMatMul(false, true, 1.0f, &iA, &iB, &o, workspace, NULL);
    if (rc != 0) {
        fprintf(stderr, "gemm_bf16: BNNSMatMul failed rc=%d\n", rc);
        abort();
    }
}

typedef struct {
    int M, N, K, chunk;
    const float *A;
    const uint16_t *W;
    float *C;
} bf16_job;

static float dot_bf16(const float *x, const uint16_t *w, int n) {
    float32x4_t sum[4];
    for (int i = 0; i < 4; i++) sum[i] = vdupq_n_f32(0);
    int at = 0;
    for (; at + 16 <= n; at += 16) {
        uint16x8_t a = vld1q_u16(w + at), b = vld1q_u16(w + at + 8);
        float32x4_t wide[4] = {vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a), 16)),
                               vreinterpretq_f32_u32(vshll_high_n_u16(a, 16)),
                               vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)),
                               vreinterpretq_f32_u32(vshll_high_n_u16(b, 16))};
        for (int i = 0; i < 4; i++) sum[i] = vfmaq_f32(sum[i], wide[i], vld1q_f32(x + at + i * 4));
    }
    float out = vaddvq_f32(vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3])));
    for (; at < n; at++) out += x[at] * bf16_to_f32(w[at]);
    return out;
}

static void bf16_rows(void *context, size_t chunk) {
    const bf16_job *j = context;
    int first = (int)chunk * j->chunk;
    int last = first + j->chunk < j->N ? first + j->chunk : j->N;
    for (int n = first; n < last; n++)
        for (int m = 0; m < j->M; m++)
            j->C[(size_t)m * j->N + n] =
                dot_bf16(j->A + (size_t)m * j->K, j->W + (size_t)n * j->K, j->K);
}

void gemm_bf16(int M, int N, int K, const float *A, const uint16_t *W, float *C) {
    if (M <= 0 || N <= 0) return;
    if (M > BF16_DOT_MAX) {
        bnns_bf16(M, N, K, A, W, C);
        return;
    }
    int least = BF16_CHUNK_MIN / (M * K) + 1, even = (N + 31) / 32;
    bf16_job job = {.M = M, .N = N, .K = K, .chunk = even > least ? even : least,
                    .A = A, .W = W, .C = C};
    size_t chunks = (size_t)((N + job.chunk - 1) / job.chunk);
    if (chunks > 1) dispatch_apply_f(chunks, DISPATCH_APPLY_AUTO, &job, bf16_rows);
    else bf16_rows(&job, 0);
}

typedef struct {
    int M, N, K, group_size, chunk;
    const float *A;
    const uint8_t *fixed;       // activations as 16-bit fixed point, see to_fixed
    const float *steps, *sums;  // per token and group
    const uint32_t *W;
    const void *scales, *biases;
    int bf16;
    float *C;
} q4_job;

// the values 0..15 as bf16 bytes, so one table lookup widens a nibble
static const uint8_t NIBBLE_LOW[16] = {0,    0x80, 0,    0x40, 0x80, 0xa0, 0xc0, 0xe0,
                                       0,    0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70};
static const uint8_t NIBBLE_HIGH[16] = {0,    0x3f, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
                                        0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41};

static inline void widen_q4(const uint8_t *packed, float32x4_t out[8]) {
    const uint8x16_t low = vld1q_u8(NIBBLE_LOW), high = vld1q_u8(NIBBLE_HIGH);
    uint8x16_t bytes = vld1q_u8(packed);
    uint8x16_t even = vandq_u8(bytes, vdupq_n_u8(15));
    uint8x16_t odd = vshrq_n_u8(bytes, 4);
    uint8x16_t nibbles[2] = {vzip1q_u8(even, odd), vzip2q_u8(even, odd)};
    for (int i = 0; i < 2; i++) {
        uint8x16_t l = vqtbl1q_u8(low, nibbles[i]);
        uint8x16_t h = vqtbl1q_u8(high, nibbles[i]);
        uint16x8_t first = vreinterpretq_u16_u8(vzip1q_u8(l, h));
        uint16x8_t second = vreinterpretq_u16_u8(vzip2q_u8(l, h));
        out[i * 4] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(first), 16));
        out[i * 4 + 1] = vreinterpretq_f32_u32(vshll_high_n_u16(first, 16));
        out[i * 4 + 2] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(second), 16));
        out[i * 4 + 3] = vreinterpretq_f32_u32(vshll_high_n_u16(second, 16));
    }
}

// activations as 16-bit fixed point with one step per group. each 32 values
// are stored as low bytes then high bytes, even positions before odd ones, to
// line up with the nibbles of a packed weight row
static void to_fixed(const float *x, int groups, int group_size, uint8_t *out, float *steps,
                     float *sums) {
    for (int g = 0; g < groups; g++, x += group_size) {
        float top;
        vDSP_maxmgv(x, 1, &top, (vDSP_Length)group_size);
        vDSP_sve(x, 1, &sums[g], (vDSP_Length)group_size);
        steps[g] = top / 32767.0f;
        float inv = top > 0 ? 32767.0f / top : 0;
        for (int at = 0; at < group_size; at += 32, out += 64) {
            int16x8_t v[4];
            for (int i = 0; i < 4; i++) {
                float32x4_t a = vmulq_n_f32(vld1q_f32(x + at + i * 8), inv);
                float32x4_t b = vmulq_n_f32(vld1q_f32(x + at + i * 8 + 4), inv);
                v[i] = vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(a)), vcvtnq_s32_f32(b));
            }
            uint8x16_t even0 = vreinterpretq_u8_s16(vuzp1q_s16(v[0], v[1]));
            uint8x16_t even1 = vreinterpretq_u8_s16(vuzp1q_s16(v[2], v[3]));
            uint8x16_t odd0 = vreinterpretq_u8_s16(vuzp2q_s16(v[0], v[1]));
            uint8x16_t odd1 = vreinterpretq_u8_s16(vuzp2q_s16(v[2], v[3]));
            vst1q_u8(out, vuzp1q_u8(even0, even1));
            vst1q_u8(out + 16, vuzp1q_u8(odd0, odd1));
            vst1q_u8(out + 32, vuzp2q_u8(even0, even1));
            vst1q_u8(out + 48, vuzp2q_u8(odd0, odd1));
        }
    }
}

// one weight row against m rows of fixed point activations
static inline __attribute__((always_inline)) void dot_q4(
    const int m, const uint8_t *x, size_t stride, const float *steps, const float *sums,
    const uint8_t *w, const float *scales, const float *biases, int groups, int group_size,
    float *c, int N) {
    const uint8x16_t mask = vdupq_n_u8(15);
    float32x4_t total[4];
    float shift[4] = {0};
    for (int t = 0; t < m; t++) total[t] = vdupq_n_f32(0);
    for (int g = 0; g < groups; g++) {
        uint32x4_t low[4];
        int32x4_t high[4];
        for (int t = 0; t < m; t++) {
            low[t] = vdupq_n_u32(0);
            high[t] = vdupq_n_s32(0);
        }
        for (int at = 0; at < group_size; at += 32, w += 16, x += 64) {
            uint8x16_t packed = vld1q_u8(w);
            uint8x16_t even = vandq_u8(packed, mask), odd = vshrq_n_u8(packed, 4);
            for (int t = 0; t < m; t++) {
                const uint8_t *q = x + t * stride;
                low[t] = vdotq_u32(low[t], even, vld1q_u8(q));
                low[t] = vdotq_u32(low[t], odd, vld1q_u8(q + 16));
                high[t] = vdotq_s32(high[t], vreinterpretq_s8_u8(even),
                                    vreinterpretq_s8_u8(vld1q_u8(q + 32)));
                high[t] = vdotq_s32(high[t], vreinterpretq_s8_u8(odd),
                                    vreinterpretq_s8_u8(vld1q_u8(q + 48)));
            }
        }
        for (int t = 0; t < m; t++) {
            int32x4_t sum = vaddq_s32(vshlq_n_s32(high[t], 8), vreinterpretq_s32_u32(low[t]));
            total[t] = vfmaq_n_f32(total[t], vcvtq_f32_s32(sum), scales[g] * steps[t * groups + g]);
            shift[t] += biases[g] * sums[t * groups + g];
        }
    }
    for (int t = 0; t < m; t++) c[(size_t)t * N] = shift[t] + vaddvq_f32(total[t]);
}

static void row_scales(const q4_job *j, int n, float *scales, float *biases) {
    int groups = j->K / j->group_size;
    size_t row = (size_t)n * groups;
    if (!j->bf16) {
        memcpy(scales, (const float *)j->scales + row, (size_t)groups * sizeof(float));
        memcpy(biases, (const float *)j->biases + row, (size_t)groups * sizeof(float));
        return;
    }
    for (int g = 0; g < groups; g++) {
        scales[g] = bf16_to_f32(((const uint16_t *)j->scales)[row + g]);
        biases[g] = bf16_to_f32(((const uint16_t *)j->biases)[row + g]);
    }
}

// single threaded sgemm for use inside parallel tasks
static void task_sgemm(int M, int N, int K, const float *A, const float *W, float *C, int stride) {
    enum BLAS_THREADING before = BLASGetThreading();
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1, A, K, W, K, 0, C, stride);
    BLASSetThreading(before);
}

#define Q4_SCALES_STACK 128

// decoding a row costs the same for any number of tokens, so larger batches
// decode a few rows at a time and hand them to sgemm
static void q4_unpacked(const q4_job *j, int first, int last, float *scales, float *biases) {
    int groups = j->K / j->group_size;
    float *dense = xmalloc((size_t)Q4_UNPACK_ROWS * j->K * sizeof(float));
    for (int at = first; at < last; at += Q4_UNPACK_ROWS) {
        int rows = last - at < Q4_UNPACK_ROWS ? last - at : Q4_UNPACK_ROWS;
        float *out = dense;
        for (int n = at; n < at + rows; n++) {
            const uint8_t *w = (const uint8_t *)(j->W + (size_t)n * (j->K / 8));
            row_scales(j, n, scales, biases);
            for (int g = 0; g < groups; g++) {
                float32x4_t bias = vdupq_n_f32(biases[g]);
                for (int i = 0; i < j->group_size; i += 32, w += 16, out += 32) {
                    float32x4_t q[8];
                    widen_q4(w, q);
                    for (int v = 0; v < 8; v++) vst1q_f32(out + v * 4, vfmaq_n_f32(bias, q[v], scales[g]));
                }
            }
        }
        task_sgemm(j->M, rows, j->K, j->A, dense, j->C + at, j->N);
    }
    free(dense);
}

static void q4_fixed(const q4_job *j, int first, int last, float *scales, float *biases) {
    int groups = j->K / j->group_size;
    for (int n = first; n < last; n++) {
        row_scales(j, n, scales, biases);
        const uint8_t *w = (const uint8_t *)(j->W + (size_t)n * (j->K / 8));
        for (int m = 0; m < j->M; m += 4) {
            const uint8_t *x = j->fixed + (size_t)m * j->K * 2;
            const float *steps = j->steps + (size_t)m * groups;
            const float *sums = j->sums + (size_t)m * groups;
            float *c = j->C + (size_t)m * j->N + n;
            switch (j->M - m) {
#define DOT(count) \
    dot_q4(count, x, (size_t)j->K * 2, steps, sums, w, scales, biases, groups, j->group_size, c, j->N)
                case 1: DOT(1); break;
                case 2: DOT(2); break;
                case 3: DOT(3); break;
                default: DOT(4);
#undef DOT
            }
        }
    }
}

static void q4_rows(void *context, size_t chunk) {
    const q4_job *j = context;
    int groups = j->K / j->group_size;
    int first = (int)chunk * j->chunk;
    int last = first + j->chunk < j->N ? first + j->chunk : j->N;
    float local[2 * Q4_SCALES_STACK];
    float *buffer = groups <= Q4_SCALES_STACK ? local : xmalloc(2 * (size_t)groups * sizeof(float));
    if (j->M >= Q4_UNPACK_MIN)
        q4_unpacked(j, first, last, buffer, buffer + groups);
    else
        q4_fixed(j, first, last, buffer, buffer + groups);
    if (buffer != local) free(buffer);
}

#define Q4_DECODE_STACK_BYTES (32 * 1024)

static void run_q4(q4_job *job, int threaded) {
    if (job->M <= 0 || job->N <= 0) return;
    if (job->group_size % 32) {
        fprintf(stderr, "gemm_q4: group size %d is not a multiple of 32\n", job->group_size);
        abort();
    }
    int groups = job->K / job->group_size, unpack = job->M >= Q4_UNPACK_MIN;
    size_t row = (size_t)groups * 2 * sizeof(float) + (size_t)job->K * 2;
    size_t need = unpack ? 0 : (size_t)job->M * row;
    _Alignas(16) float stack_space[Q4_DECODE_STACK_BYTES / sizeof(float)];
    float *steps = NULL;
    if (!unpack) {
        steps = need <= sizeof(stack_space) ? stack_space : xmalloc(need);
        float *sums = steps + (size_t)job->M * groups;
        uint8_t *fixed = (uint8_t *)(sums + (size_t)job->M * groups);
        for (int m = 0; m < job->M; m++)
            to_fixed(job->A + (size_t)m * job->K, groups, job->group_size,
                     fixed + (size_t)m * job->K * 2, steps + (size_t)m * groups,
                     sums + (size_t)m * groups);
        job->steps = steps;
        job->sums = sums;
        job->fixed = fixed;
    }
    job->chunk = job->N;
    if (threaded) {
        int least = Q4_CHUNK_MIN / (job->M * job->K) + 1;
        int even = unpack ? Q4_UNPACK_ROWS : (job->N + 63) / 64;
        job->chunk = even > least ? even : least;
    }
    size_t chunks = (size_t)((job->N + job->chunk - 1) / job->chunk);
    if (chunks > 1) {
        dispatch_apply_f(chunks, DISPATCH_APPLY_AUTO, job, q4_rows);
    } else {
        q4_rows(job, 0);
    }
    if (steps && steps != stack_space) free(steps);
}

void gemm_q4(int M, int N, int K, const float *A, const uint32_t *W,
             const float *scales, const float *biases, int group_size, float *C) {
    q4_job job = {.M = M, .N = N, .K = K, .group_size = group_size, .A = A, .W = W,
                  .scales = scales, .biases = biases, .C = C};
    run_q4(&job, 1);
}

void gemm_q4_serial(int M, int N, int K, const float *A, const uint32_t *W, const void *scales,
                    const void *biases, int bf16, int group_size, float *C) {
    q4_job job = {.M = M, .N = N, .K = K, .group_size = group_size, .A = A, .W = W,
                  .scales = scales, .biases = biases, .bf16 = bf16, .C = C};
    run_q4(&job, 0);
}

#define CONV_TAPS_STACK 2048
#define CONV_ONFLY_ROWS 4

void kernel_conv1d_depthwise(const float *x, size_t seq, size_t ch,
                             const uint16_t *w, size_t k, size_t d,
                             size_t first, float *y) {
    size_t rows = seq > first ? seq - first : 0;
    if (rows == 0) return;
    float taps_stack[CONV_TAPS_STACK];
    float *taps = NULL;
    if (ch == 0 || k <= (size_t)CONV_TAPS_STACK / ch) taps = taps_stack;
    else if (rows > CONV_ONFLY_ROWS) taps = xmalloc(k * ch * sizeof(float));
    if (taps) {
        for (size_t i = 0; i < k; i++)
            for (size_t c = 0; c < ch; c++) taps[i * ch + c] = bf16_to_f32(w[c * k + i]);
    }
    memset(y, 0, rows * ch * sizeof(float));
    for (size_t t = first; t < seq; t++) {
        float *row = y + (t - first) * ch;
        for (size_t i = 0; i < k; i++) {
            size_t back = (k - 1 - i) * d;
            if (back > t) continue;
            const float *src = x + (t - back) * ch;
            if (taps) {
                const float *tap = taps + i * ch;
                for (size_t c = 0; c < ch; c++) row[c] += src[c] * tap[c];
            } else {
                for (size_t c = 0; c < ch; c++)
                    row[c] += src[c] * bf16_to_f32(w[c * k + i]);
            }
        }
    }
    if (taps && taps != taps_stack) free(taps);
}

void kernel_delta_step(float *state, const float *q, const float *k,
                       const float *v, float decay, float beta, size_t rows,
                       size_t cols, float *y) {
    for (size_t r = 0; r < rows; r++) {
#pragma clang fp reassociate(on) contract(fast)
        float *s = state + r * cols;
        float seen = 0, out = 0;
        for (size_t i = 0; i < cols; i++) seen += s[i] * k[i];
        float delta = (v[r] - seen * decay) * beta;
        for (size_t i = 0; i < cols; i++) {
            s[i] = s[i] * decay + k[i] * delta;
            out += s[i] * q[i];
        }
        y[r] = out;
    }
}
