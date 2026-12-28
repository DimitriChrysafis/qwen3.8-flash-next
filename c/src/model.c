#include "model.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "kernel.h"
#include "tokenizer.h"
#include "util.h"

// ---------------------------------------------------------------------------
// config

#define READ_AHEAD_MAX 32
#define LOOKAHEAD_RATE 0.1
#define LOOKAHEAD_ROWS 64

typedef struct {
    int hidden_size, num_layers, num_attn_heads, num_kv_heads, head_dim;
    int64_t vocab_size;
    int num_experts, num_experts_per_tok, moe_intermediate_size;
    int shared_expert_intermediate_size;
    int linear_num_key_heads, linear_num_value_heads;
    int linear_key_head_dim, linear_value_head_dim, linear_conv_kernel_dim;
    int hc_count, hc_lowrank;
    int indexer_n_heads, indexer_kv_heads, indexer_head_dim, indexer_budget;
    int indexer_compress_ratio;
    int ngram_size, heads_per_ngram;
    int split_ngram_parts, ple_embed_dim, ple_conv_kernel_size;
    int64_t eos_token_id;
    float partial_rotary_factor, rope_theta;
    int layer_types[QMODEL_MAX_LAYERS];
    int ple_layer; // 0-based
} qcfg;

static int dimension(const json_value *text, const char *key, int fallback) {
    const json_value *v = json_obj_get(text, key);
    if (!v) return fallback;
    int64_t n = json_num_i64(v);
    return n > 0 && n <= INT_MAX ? (int)n : 0;
}

static int load_cfg(qcfg *c, const char *dir, err_t *err) {
    memset(c, 0, sizeof(*c));
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", dir);
    FILE *f = fopen(path, "rb");
    if (!f) {
        err_set(err, "cannot open %s", path);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    if (len < 1 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        err_set(err, "cannot read %s", path);
        return -1;
    }
    char *buf = xmalloc((size_t)len + 1);
    size_t got = fread(buf, 1, (size_t)len, f);
    fclose(f);
    if (got != (size_t)len) {
        free(buf);
        err_set(err, "short read of %s", path);
        return -1;
    }
    buf[got] = 0;
    char jerr[256];
    json_value *root = json_parse(buf, got, jerr, sizeof(jerr));
    free(buf);
    if (!root) {
        err_set(err, "config.json: %s", jerr);
        return -1;
    }
    json_value *text = json_obj_get(root, "text_config");
    if (!text) text = root;
    if (!text || text->type != JSON_OBJ) {
        err_set(err, "config.json: no text_config");
        json_free(root);
        return -1;
    }
    c->hidden_size = dimension(text, "hidden_size", 0);
    c->num_layers = dimension(text, "num_hidden_layers", 0);
    c->num_attn_heads = dimension(text, "num_attention_heads", 0);
    c->num_kv_heads = dimension(text, "num_key_value_heads", 0);
    c->head_dim = dimension(text, "head_dim", 0);
    c->vocab_size = json_num_i64(json_obj_get(text, "vocab_size"));
    c->num_experts = dimension(text, "num_experts", 0);
    c->num_experts_per_tok = dimension(text, "num_experts_per_tok", 0);
    c->moe_intermediate_size = dimension(text, "moe_intermediate_size", 0);
    c->shared_expert_intermediate_size =
        dimension(text, "shared_expert_intermediate_size", 0);
    c->linear_num_key_heads = dimension(text, "linear_num_key_heads", 0);
    c->linear_num_value_heads = dimension(text, "linear_num_value_heads", 0);
    c->linear_key_head_dim = dimension(text, "linear_key_head_dim", 0);
    c->linear_value_head_dim = dimension(text, "linear_value_head_dim", 0);
    c->linear_conv_kernel_dim = dimension(text, "linear_conv_kernel_dim", 4);
    c->hc_count = dimension(text, "hc_count", 0);
    c->hc_lowrank = dimension(text, "hc_lowrank", 0);
    c->indexer_n_heads = dimension(text, "indexer_n_heads", 0);
    c->indexer_kv_heads = dimension(text, "indexer_kv_heads", 1);
    c->indexer_head_dim = dimension(text, "indexer_head_dim", 0);
    c->indexer_budget = dimension(text, "indexer_budget", 0);
    c->indexer_compress_ratio = dimension(text, "indexer_compress_ratio", 0);
    c->ngram_size = dimension(text, "ngram_size", 3);
    c->heads_per_ngram = dimension(text, "heads_per_ngram", 0);
    c->split_ngram_parts = dimension(text, "split_ngram_parts", 0);
    c->ple_embed_dim = dimension(text, "ple_embed_dim", 0);
    c->ple_conv_kernel_size = dimension(text, "ple_conv_kernel_size", 0);
    json_value *eos = json_obj_get(text, "eos_token_id");
    if (eos && eos->type == JSON_ARR && eos->u.arr.n) eos = eos->u.arr.items[0];
    if (eos && eos->type != JSON_NUM) {
        err_set(err, "config.json: invalid eos_token_id");
        json_free(root);
        return -1;
    }
    c->eos_token_id = eos ? json_num_i64(eos) : 248044;
    json_value *rp = json_obj_get(text, "rope_parameters");
    json_value *theta = json_obj_get(rp, "rope_theta");
    json_value *fraction = json_obj_get(rp, "partial_rotary_factor");
    if (!theta) theta = json_obj_get(text, "rope_theta");
    if (!fraction) fraction = json_obj_get(text, "partial_rotary_factor");
    c->rope_theta = theta ? (float)json_num_f64(theta) : 10000000.0f;
    c->partial_rotary_factor = fraction ? (float)json_num_f64(fraction) : 0.25f;
    if (!(c->rope_theta > 0 && isfinite(c->rope_theta)) ||
        !(c->partial_rotary_factor > 0 && c->partial_rotary_factor <= 1)) {
        err_set(err, "config.json: invalid rotary embedding parameters");
        json_free(root);
        return -1;
    }
    json_value *lt = json_obj_get(text, "layer_types");
    int has_full = 0, has_linear = 0;
    int interval = dimension(text, "full_attention_interval", 4);
    if (lt && lt->type == JSON_ARR && !lt->u.arr.n) lt = NULL;
    if (c->num_layers < 1 || c->num_layers > QMODEL_MAX_LAYERS ||
        (lt && (lt->type != JSON_ARR || lt->u.arr.n != (size_t)c->num_layers)) ||
        (!lt && interval < 1)) {
        err_set(err, "config.json: invalid attention layer layout");
        json_free(root);
        return -1;
    }
    for (int i = 0; i < c->num_layers; i++) {
        if (!lt) {
            c->layer_types[i] = (i + 1) % interval == 0;
        } else {
            json_value *v = lt->u.arr.items[i];
            if (v->type != JSON_STR || (strcmp(v->u.str.s, "full_attention") &&
                                        strcmp(v->u.str.s, "linear_attention"))) {
                err_set(err, "config.json: invalid attention type at layer %d", i);
                json_free(root);
                return -1;
            }
            c->layer_types[i] = strcmp(v->u.str.s, "full_attention") == 0;
        }
        if (c->layer_types[i]) has_full = 1;
        else has_linear = 1;
    }
    json_value *ids = json_obj_get(text, "ple_layer_ids");
    if (ids && (ids->type != JSON_ARR || ids->u.arr.n != 1)) {
        err_set(err, "config.json: the C runtime requires one PLE layer");
        json_free(root);
        return -1;
    }
    c->ple_layer = ids ? (int)json_num_i64(ids->u.arr.items[0]) - 1 : 1;
    json_value *quant = json_obj_get(root, "quantization");
    json_value *bits = json_obj_get(quant, "bits");
    int qbits = bits ? (int)json_num_i64(bits) : 4;
    json_free(root);
    if (qbits != 4 || c->hidden_size < 1 || c->vocab_size < 1 || c->vocab_size > INT_MAX ||
        c->hc_count < 1 || c->hc_lowrank < 1 || c->num_experts_per_tok < 1 ||
        c->num_experts_per_tok > c->num_experts || c->moe_intermediate_size < 1 ||
        c->shared_expert_intermediate_size < 1) {
        err_set(err, "config.json: invalid dimensions or unsupported quantization");
        return -1;
    }
    if (c->ngram_size < 2 || c->ngram_size > NGRAM_MAX_SIZE || c->heads_per_ngram < 1 ||
        c->heads_per_ngram > NGRAM_MAX_HEADS / (c->ngram_size - 1) ||
        c->ple_embed_dim < 1 || c->ple_embed_dim % ((c->ngram_size - 1) * c->heads_per_ngram) ||
        c->split_ngram_parts < 1 || c->ple_layer < 0 || c->ple_layer >= c->num_layers ||
        c->ple_conv_kernel_size < 1) {
        err_set(err, "config.json: invalid PLE geometry");
        return -1;
    }
    int rotary = (int)(c->head_dim * (double)c->partial_rotary_factor);
    if (has_full && (rotary < 2 || rotary % 2 || rotary > c->indexer_head_dim ||
                     c->num_kv_heads < 1 || c->num_attn_heads < 1 ||
                     c->num_attn_heads % c->num_kv_heads || c->head_dim < 1 ||
                     c->indexer_n_heads < 1 || c->indexer_kv_heads != 1 ||
                     c->indexer_head_dim < 1 || c->indexer_budget < 1 ||
                     c->indexer_compress_ratio < 1)) {
        err_set(err, "config.json: invalid full attention dimensions");
        return -1;
    }
    if (has_linear && (c->linear_num_key_heads < 1 || c->linear_num_value_heads < 1 ||
                       c->linear_num_value_heads % c->linear_num_key_heads ||
                       c->linear_key_head_dim < 1 || c->linear_value_head_dim < 1 ||
                       c->linear_conv_kernel_dim < 1)) {
        err_set(err, "config.json: invalid linear attention dimensions");
        return -1;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// weights

typedef struct {
    st_tensor *parts[3];
    int group_size;
} matrix;

typedef struct mweight {
    struct mweight *next;
    int rows, cols, group_size;
    uint16_t *bf16;
    uint32_t *q;
    float *scales, *biases;
} mweight;

static void linear_forward(const mweight *w, int n, const float *x, float *out) {
    if (w->q)
        gemm_q4(n, w->rows, w->cols, x, w->q, w->scales, w->biases, w->group_size, out);
    else
        gemm_bf16(n, w->rows, w->cols, x, w->bf16, out);
}

// quantized checkpoints keep scales/biases beside the weight without the
// ".weight" suffix ("<base>.weight" -> "<base>.scales")
static void side_name(char *out, size_t cap, const char *weight_name,
                      const char *suffix) {
    size_t n = strlen(weight_name);
    if (n > 7 && strcmp(weight_name + n - 7, ".weight") == 0) n -= 7;
    snprintf(out, cap, "%.*s.%s", (int)n, weight_name, suffix);
}

// ---------------------------------------------------------------------------
// model

// an expert stays packed: gate, up and down, each as q4 words, scales, biases
typedef struct {
    st_tensor *parts[9];
    size_t offset[10];
    int bf16[3], group_size[3];
} expert_layout;

typedef struct {
    // attention
    mweight *q_proj, *k_proj, *v_proj, *o_proj;
    float *q_norm, *k_norm;
    mweight *idx_qk;
    float *idx_q_norm, *idx_k_norm;
    // linear attention
    mweight *in_qkv, *in_z, *in_a, *in_b, *out_proj;
    uint16_t *conv1d, *ple_conv1d;
    float *lin_norm;
    float *a_log, *dt_bias;
    // moe
    mweight *gate, *sh_g, *sh_u, *sh_d, *sh_gate;
    // hyper connections
    float *ah_norm, *mh_norm;
    mweight *ah_down, *ah_up, *ah_inject, *mh_down, *mh_up, *mh_inject;
    // ple
    mweight *ple_key, *ple_val;
    float *ple_norm_key, *ple_norm_query, *ple_norm_conv;
    // caches
    float *k_cache, *v_cache, *idx_keys, *idx_blocks;
    int kv_len, kv_cap;
    float *conv_state, *rec_state, *ple_state;
    expert_layout experts;
} qlayer;

// an expert being read, nine parts into one block
typedef struct {
    uint64_t key;
    int64_t row;
    uint8_t *block;
    io_job jobs[9];
} expert_read;

static int expert_read_wait(expert_read *r) {
    int status = 0;
    for (int j = 0; j < 9; j++) {
        int rc = io_job_wait(&r->jobs[j]);
        if (rc) status = rc;
    }
    return status;
}

struct qmodel {
    qcfg cfg;
    st_index ix;
    matrix embed, *shards;
    mweight *weights, *lm_head;
    float *mix_norm;
    mweight *mix_down, *mix_up;
    ngram_geo ng;
    int64_t history[NGRAM_MAX_SIZE - 1];
    qlayer layers[QMODEL_MAX_LAYERS];
    int n_layers;
    cache_t expert_cache, ple_cache;
    double *expert_heat; // [layers, experts] log2 of decayed route counts
    double *route_clock; // [layers] log2 weight of the newest token
    expert_read *reads[READ_AHEAD_MAX]; // started before their layer asked
    int n_reads, prefetch;
    float *guess;      // centered router logits predicted for guess_layer
    float *guess_bias; // [layers, experts] mean error of past predictions
    int64_t *guess_seen;
    int guess_layer;
    int64_t ple_rows_per_shard;
    qstats stats;
    tokenizer *tok;
};

static void qlayer_free(qlayer *l) {
    free(l->conv1d);
    free(l->ple_conv1d);
    free(l->q_norm);
    free(l->k_norm);
    free(l->idx_q_norm);
    free(l->idx_k_norm);
    free(l->lin_norm);
    free(l->a_log);
    free(l->dt_bias);
    free(l->ah_norm);
    free(l->mh_norm);
    free(l->ple_norm_key);
    free(l->ple_norm_query);
    free(l->ple_norm_conv);
    free(l->k_cache);
    free(l->v_cache);
    free(l->idx_keys);
    free(l->idx_blocks);
    free(l->conv_state);
    free(l->rec_state);
    free(l->ple_state);
    memset(l, 0, sizeof(*l));
}

void model_free(qmodel *m) {
    if (!m) return;
    for (int i = 0; i < m->n_layers; i++) qlayer_free(&m->layers[i]);
    free(m->mix_norm);
    free(m->shards);
    while (m->weights) {
        mweight *w = m->weights;
        m->weights = w->next;
        free(w->bf16);
        free(w->q);
        free(w->scales);
        free(w->biases);
        free(w);
    }
    for (int i = 0; i < m->n_reads; i++) {
        expert_read_wait(m->reads[i]);
        free(m->reads[i]->block);
        free(m->reads[i]);
    }
    free(m->guess);
    free(m->guess_bias);
    free(m->guess_seen);
    free(m->expert_heat);
    free(m->route_clock);
    cache_destroy(&m->expert_cache);
    cache_destroy(&m->ple_cache);
    st_index_close(&m->ix);
    free(m);
}

void model_reset_caches(qmodel *m) {
    ngram_reset(&m->ng, m->history);
    for (int i = 0; i < m->n_layers; i++) {
        qlayer *l = &m->layers[i];
        l->kv_len = 0;
        if (l->conv_state) memset(l->conv_state, 0, (size_t)(m->cfg.linear_conv_kernel_dim - 1) * (2 * m->cfg.linear_num_key_heads * m->cfg.linear_key_head_dim + m->cfg.linear_num_value_heads * m->cfg.linear_value_head_dim) * sizeof(float));
        if (l->rec_state) memset(l->rec_state, 0, (size_t)m->cfg.linear_num_value_heads * m->cfg.linear_value_head_dim * m->cfg.linear_key_head_dim * sizeof(float));
        if (l->ple_state) memset(l->ple_state, 0, (size_t)((m->cfg.ple_conv_kernel_size - 1) * m->cfg.ngram_size) * (m->cfg.hc_count * m->cfg.hidden_size) * sizeof(float));
    }
}

void model_set_prefetch(qmodel *m, int experts) { m->prefetch = experts; }

int64_t model_vocab(const qmodel *m) { return m->cfg.vocab_size; }
int64_t model_eos(const qmodel *m) { return m->cfg.eos_token_id; }
const qstats *model_stats(const qmodel *m) { return &m->stats; }
void model_set_tokenizer(qmodel *m, tokenizer *tok) { m->tok = tok; }

#define EXPERT_BATCH 32
#define ROUTE_DECAY_BITS 0.0740005814437767

// ---------------------------------------------------------------------------
// expert + ple stores

typedef struct {
    qmodel *m;
    int layer;
    err_t *err;
} loader;

static st_tensor *required(loader *p, const char *suffix) {
    char name[512];
    if (p->layer >= 0) {
        snprintf(name, sizeof(name), "model.layers.%d.%s", p->layer, suffix);
        suffix = name;
    }
    st_tensor *t = st_find(&p->m->ix, suffix);
    if (!t) err_set(p->err, "missing tensor %s", suffix);
    return t;
}

static int load_matrix(loader *p, const char *name, matrix *a, int64_t rows, int cols) {
    st_tensor *w = a->parts[0] = required(p, name);
    if (!w) return -1;
    if (w->ndim != 2 || w->shape[0] <= 0 || (rows && w->shape[0] != rows)) goto invalid;
    if (w->dtype == ST_BF16 && w->shape[1] == cols) return 0;
    if (w->dtype != ST_U32 || cols % 8 || w->shape[1] != cols / 8) goto invalid;
    char side[512];
    side_name(side, sizeof(side), w->name, "scales");
    st_tensor *s = a->parts[1] = st_find(&p->m->ix, side);
    side_name(side, sizeof(side), w->name, "biases");
    st_tensor *b = a->parts[2] = st_find(&p->m->ix, side);
    if (!s || (s->dtype != ST_BF16 && s->dtype != ST_F32) || s->ndim != 2 ||
        s->shape[0] != w->shape[0] || s->shape[1] < 1 || cols % s->shape[1]) goto invalid;
    if (b && (b->dtype != s->dtype || b->ndim != 2 ||
              b->shape[0] != s->shape[0] || b->shape[1] != s->shape[1])) goto invalid;
    a->group_size = (int)(cols / s->shape[1]);
    if (a->group_size % 32 == 0) return 0;
invalid:
    err_set(p->err, "invalid shape or dtype for %s", w->name);
    return -1;
}

static void expand_f32(float *out, const void *src, size_t n, st_dtype type) {
    if (type == ST_F32) {
        memcpy(out, src, n * sizeof(float));
    } else {
        const uint16_t *bf = src;
        for (size_t i = 0; i < n; i++) out[i] = bf16_to_f32(bf[i]);
    }
}

static int read_f32(loader *p, st_tensor *t, float **out, size_t n) {
    if (!t) return -1;
    if ((t->dtype != ST_BF16 && t->dtype != ST_F32) ||
        t->nbytes != n * st_dtype_size(t->dtype)) {
        err_set(p->err, "invalid shape or dtype for %s", t->name);
        return -1;
    }
    *out = xmalloc(n * sizeof(float));
    if (t->dtype == ST_F32) return st_read_tensor(&p->m->ix, t, *out, p->err);
    uint16_t *raw = xmalloc(t->nbytes);
    int status = st_read_tensor(&p->m->ix, t, raw, p->err);
    if (!status) expand_f32(*out, raw, n, ST_BF16);
    free(raw);
    return status;
}

static int vector(loader *p, const char *name, float **out, size_t n) {
    return read_f32(p, required(p, name), out, n);
}

static int convolution(loader *p, const char *name, uint16_t **out, int channels, int taps) {
    st_tensor *t = required(p, name);
    if (!t) return -1;
    if (t->dtype != ST_BF16 || t->shape[0] != channels || t->shape[1] != taps ||
        !(t->ndim == 2 || (t->ndim == 3 && t->shape[2] == 1))) {
        err_set(p->err, "expected BF16 depthwise convolution for %s", t->name);
        return -1;
    }
    *out = xmalloc(t->nbytes);
    return st_read_tensor(&p->m->ix, t, *out, p->err);
}

static int weight(loader *p, const char *name, mweight **out, int rows, int cols) {
    matrix a = {0};
    if (load_matrix(p, name, &a, rows, cols)) return -1;
    st_tensor *t = a.parts[0];
    mweight *w = *out = xcalloc(1, sizeof(*w));
    w->next = p->m->weights;
    p->m->weights = w;
    w->rows = rows;
    w->cols = cols;
    if (!a.group_size) {
        w->bf16 = xmalloc(t->nbytes);
        return st_read_tensor(&p->m->ix, t, w->bf16, p->err);
    }
    w->group_size = a.group_size;
    w->q = xmalloc(t->nbytes);
    size_t n = (size_t)rows * (cols / a.group_size);
    if (st_read_tensor(&p->m->ix, t, w->q, p->err) || read_f32(p, a.parts[1], &w->scales, n))
        return -1;
    if (a.parts[2]) return read_f32(p, a.parts[2], &w->biases, n);
    w->biases = xcalloc(n, sizeof(float));
    return 0;
}

static int load_i64(loader *p, const char *name, int64_t *out, size_t n) {
    st_tensor *t = required(p, name);
    if (!t) return -1;
    if (t->dtype != ST_I64 || t->nbytes != n * sizeof(*out)) {
        err_set(p->err, "invalid shape or dtype for %s", t->name);
        return -1;
    }
    return st_read_tensor(&p->m->ix, t, out, p->err);
}

static size_t tensor_row_bytes(const st_tensor *t) {
    return t ? (size_t)(t->nbytes / (uint64_t)t->shape[0]) : 0;
}

static void expand_rows(const matrix *a, uint8_t *const raw[3], size_t n, float *out) {
    st_tensor *w = a->parts[0], *s = a->parts[1];
    if (!s) {
        expand_f32(out, raw[0], n * w->shape[1], ST_BF16);
        return;
    }
    size_t cols = (size_t)w->shape[1] * 8, groups = (size_t)s->shape[1];
    size_t side = tensor_row_bytes(s);
    float local[256];
    float *scales = groups <= 128 ? local : xmalloc(2 * groups * sizeof(float));
    float *biases = scales + groups;
    if (!a->parts[2]) memset(biases, 0, groups * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        expand_f32(scales, raw[1] + i * side, groups, s->dtype);
        if (a->parts[2]) expand_f32(biases, raw[2] + i * side, groups, s->dtype);
        kernel_dequant_q4_row((const uint32_t *)raw[0] + i * w->shape[1],
                              scales, biases, cols, a->group_size, out + i * cols);
    }
    if (scales != local) free(scales);
}

static void row_buffers(const matrix *a, size_t n, uint8_t *raw[3]) {
    size_t w = n * tensor_row_bytes(a->parts[0]);
    size_t s = n * tensor_row_bytes(a->parts[1]);
    raw[0] = xmalloc(w + s + n * tensor_row_bytes(a->parts[2]));
    raw[1] = raw[0] + w;
    raw[2] = raw[1] + s;
}

static int read_embeddings(qmodel *m, const int64_t *tokens, size_t n, float *out, err_t *err) {
    uint8_t *raw[3];
    row_buffers(&m->embed, n, raw);
    int status = 0;
    for (int j = 0; j < 3 && m->embed.parts[j]; j++) {
        status = st_read_rows(&m->ix, m->embed.parts[j], tokens, n, raw[j], err);
        if (status) break;
    }
    if (!status) expand_rows(&m->embed, raw, n, out);
    free(raw[0]);
    return status;
}

typedef struct {
    uint8_t *block;
    expert_read *read; // still filling the block, or NULL when cached
    int first, count; // span in the token list
    int status;
    double ready;
} expert_task;

typedef struct {
    const expert_layout *layout;
    expert_task *tasks;
    const int *tokens;
    const float *x;
    float *out; // [listed tokens from first, d]
    float *work;
    size_t stride;
    int first, d, inter;
} expert_batch;

static int expert_layout_init(qmodel *m, int layer, expert_layout *e, err_t *err) {
    static const char *const proj[3] = {"gate", "up", "down"};
    static const char *const kind[3] = {"weight", "scales", "biases"};
    e->offset[0] = 0;
    for (int i = 0; i < 9; i++) {
        char name[256];
        snprintf(name, sizeof(name), "model.layers.%d.mlp.switch_mlp.%s_proj.%s", layer,
                 proj[i / 3], kind[i % 3]);
        st_tensor *t = e->parts[i] = st_find(&m->ix, name);
        if (!t || t->ndim != 3 || t->shape[0] != m->cfg.num_experts) {
            err_set(err, "missing or invalid expert tensor %s", name);
            return -1;
        }
        e->offset[i + 1] = e->offset[i] + (size_t)(t->nbytes / (uint64_t)t->shape[0]);
    }
    const qcfg *c = &m->cfg;
    for (int part = 0; part < 3; part++) {
        st_tensor **t = e->parts + part * 3;
        int rows = part == 2 ? c->hidden_size : c->moe_intermediate_size;
        int cols = part == 2 ? c->moe_intermediate_size : c->hidden_size;
        if (t[0]->dtype != ST_U32 || cols % 8 || t[0]->shape[2] != cols / 8 ||
            t[0]->shape[1] != rows || t[1]->shape[1] != rows || t[2]->shape[1] != rows ||
            t[1]->shape[2] < 1 || t[1]->shape[2] != t[2]->shape[2] ||
            cols % t[1]->shape[2] || (cols / t[1]->shape[2]) % 32 ||
            (t[1]->dtype != ST_BF16 && t[1]->dtype != ST_F32) || t[1]->dtype != t[2]->dtype) {
            err_set(err, "invalid expert layout for %s", t[0]->name);
            return -1;
        }
        e->bf16[part] = t[1]->dtype == ST_BF16;
        e->group_size[part] = (int)(cols / t[1]->shape[2]);
    }
    return 0;
}

static uint64_t expert_key(int layer, int64_t expert) {
    return ((uint64_t)(uint32_t)layer << 32) | (uint32_t)expert;
}

static expert_read *expert_read_start(qmodel *m, int layer, int64_t expert) {
    const expert_layout *layout = &m->layers[layer].experts;
    expert_read *r = xmalloc(sizeof(*r));
    r->key = expert_key(layer, expert);
    r->row = expert;
    r->block = xmalloc(layout->offset[9]);
    for (int j = 0; j < 9; j++)
        st_read_rows_async(&m->ix, layout->parts[j], &r->row, 1, r->block + layout->offset[j],
                           &r->jobs[j]);
    m->stats.expert_loads++;
    m->stats.expert_bytes += layout->offset[9];
    return r;
}

static int expert_read_find(const qmodel *m, uint64_t key) {
    for (int i = 0; i < m->n_reads; i++)
        if (m->reads[i]->key == key) return i;
    return -1;
}

static void expert_read_ahead(qmodel *m, int layer, const int *experts, int count) {
    for (int i = 0; i < count && m->n_reads < READ_AHEAD_MAX; i++) {
        uint64_t key = expert_key(layer, experts[i]);
        if (cache_peek(&m->expert_cache, key) || expert_read_find(m, key) >= 0) continue;
        m->reads[m->n_reads++] = expert_read_start(m, layer, experts[i]);
    }
}

// cache a finished read and free it
static void expert_read_finish(qmodel *m, expert_read *r, int status) {
    int layer = (int)(r->key >> 32);
    if (status || !cache_put(&m->expert_cache, r->key, r->block,
                             m->layers[layer].experts.offset[9], 0, 0))
        free(r->block);
    else
        cache_rescore(&m->expert_cache, r->key,
                      m->expert_heat[(size_t)layer * m->cfg.num_experts + r->row]);
    free(r);
}

// wrong guesses still go to the cache, once they have been read
static void expert_reads_harvest(qmodel *m, int layer) {
    int kept = 0;
    for (int i = 0; i < m->n_reads; i++) {
        expert_read *r = m->reads[i];
        int done = (int)(r->key >> 32) != layer;
        for (int j = 0; done && j < 9; j++) done = io_job_done(&r->jobs[j]);
        if (done) expert_read_finish(m, r, expert_read_wait(r));
        else m->reads[kept++] = r;
    }
    m->n_reads = kept;
}

static void expert_project(const expert_batch *b, const uint8_t *block, int part, int n,
                           int rows, int cols, const float *x, float *y) {
    const size_t *offset = b->layout->offset + part * 3;
    gemm_q4_serial(n, rows, cols, x, (const uint32_t *)(block + offset[0]), block + offset[1],
                   block + offset[2], b->layout->bf16[part], b->layout->group_size[part], y);
}

static void expert_run(void *context, size_t index) {
    const expert_batch *b = context;
    expert_task *task = &b->tasks[index];
    if (task->read) {
        task->status = expert_read_wait(task->read);
        task->ready = now_s();
    }
    if (task->status) return;
    int n = task->count, d = b->d, inter = b->inter;
    float *gate = b->work + (size_t)(task->first - b->first) * b->stride;
    float *up = gate + (size_t)n * inter;
    const float *x = b->x + (size_t)b->tokens[task->first] * d;
    if (n > 1) {
        float *gathered = up + (size_t)n * inter;
        for (int i = 0; i < n; i++)
            memcpy(gathered + (size_t)i * d, b->x + (size_t)b->tokens[task->first + i] * d,
                   (size_t)d * sizeof(float));
        x = gathered;
    }
    expert_project(b, task->block, 0, n, inter, d, x, gate);
    expert_project(b, task->block, 1, n, inter, d, x, up);
    kernel_silu(gate, (size_t)n * inter, gate);
    kernel_mul(gate, up, (size_t)n * inter, gate);
    expert_project(b, task->block, 2, n, d, inter, gate, b->out + (size_t)(task->first - b->first) * d);
}

#define PLE_BATCH 1024

typedef struct {
    int64_t gid;
    size_t at;
} ple_want;

typedef struct {
    const matrix *shard;
    int64_t row;
    uint8_t *raw[3];
    io_job jobs[3];
    size_t first, last; // span in the sorted want list
} ple_read;

static int compare_want(const void *left, const void *right) {
    const ple_want *a = left, *b = right;
    return (a->gid > b->gid) - (a->gid < b->gid);
}

static int ple_read_start(qmodel *m, ple_read *r, err_t *err) {
    r->shard = &m->shards[r->row / m->ple_rows_per_shard];
    r->row %= m->ple_rows_per_shard;
    row_buffers(r->shard, 1, r->raw);
    for (int j = 0; j < 3 && r->shard->parts[j]; j++) {
        if (st_read_rows_async(&m->ix, r->shard->parts[j], &r->row, 1, r->raw[j], &r->jobs[j])) {
            err_set(err, "PLE row %lld out of range", (long long)r->row);
            return -1;
        }
    }
    return 0;
}

static int ple_rows_load(qmodel *m, const int64_t *gids, size_t n, float *out,
                         err_t *err) {
    size_t width = (size_t)(m->cfg.ple_embed_dim / m->ng.ngram_heads);
    ple_want *want = xmalloc(n * sizeof(*want));
    size_t missing = 0;
    for (size_t i = 0; i < n; i++) {
        const float *v = cache_get(&m->ple_cache, (uint64_t)gids[i]);
        if (v) memcpy(out + i * width, v, width * sizeof(float));
        else want[missing++] = (ple_want){.gid = gids[i], .at = i};
    }
    qsort(want, missing, sizeof(*want), compare_want);
    ple_read *reads = missing ? xmalloc(PLE_BATCH * sizeof(*reads)) : NULL;
    int status = 0;
    for (size_t next = 0; next < missing && !status;) {
        size_t count = 0;
        while (count < PLE_BATCH && next < missing && !status) {
            ple_read *r = &reads[count++];
            memset(r, 0, sizeof(*r));
            r->row = want[next].gid;
            r->first = next;
            while (next < missing && want[next].gid == want[r->first].gid) next++;
            r->last = next;
            status = ple_read_start(m, r, err);
        }
        for (size_t i = 0; i < count; i++) {
            ple_read *r = &reads[i];
            for (int j = 0; j < 3; j++) {
                int rc = r->jobs[j].out ? io_job_wait(&r->jobs[j]) : 0;
                if (rc && !status) {
                    err_set(err, "PLE row read failed: %s", strerror(rc));
                    status = -1;
                }
            }
            if (!status) {
                float *v = xmalloc(width * sizeof(float));
                expand_rows(r->shard, r->raw, 1, v);
                for (size_t k = r->first; k < r->last; k++)
                    memcpy(out + want[k].at * width, v, width * sizeof(float));
                m->stats.ple_loads++;
                m->stats.ple_bytes += width * sizeof(float);
                if (!cache_put(&m->ple_cache, (uint64_t)want[r->first].gid, v,
                               width * sizeof(float), 0, 0))
                    free(v);
            }
            free(r->raw[0]);
        }
    }
    free(reads);
    free(want);
    return status;
}

// ---------------------------------------------------------------------------
// layer forward helpers

static void dump_values(const float *x, size_t count, const char *format, ...) {
    const char *dir = getenv("QWEN_DUMP_DIR");
    if (!dir) return;
    char path[1024];
    int offset = snprintf(path, sizeof(path), "%s/", dir);
    if (offset < 0 || (size_t)offset >= sizeof(path)) return;
    va_list args;
    va_start(args, format);
    int len = vsnprintf(path + offset, sizeof(path) - offset, format, args);
    va_end(args);
    if (len < 0 || (size_t)len >= sizeof(path) - offset) return;
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(x, sizeof(float), count, f);
        fclose(f);
    }
}

// x: [n, hc*d] hyper state; returns mixed [n, d] and optionally inject [n, hc]
static void gated_residual(const float *x, const float *hc_norm,
                           mweight *down, mweight *up, mweight *inject,
                           int hc, int d, int lowrank, int n, float *mixed,
                           float *inject_out, float *scratch) {
    // normed = rmsnorm_grouped(x, hc_norm) over groups of d
    kernel_rmsnorm_grouped(x, hc_norm, (size_t)n * hc * d, (size_t)d, (size_t)n, 1e-6f, scratch);
    float *w = scratch + (size_t)n * hc * d; // [n, lowrank]
    float *tmp = w + (size_t)n * lowrank;    // [n, hc*d]
    // w = silu(down(normed) / hc)
    linear_forward(down, n, scratch, w);
    kernel_scale(w, 1.0f / hc, (size_t)n * lowrank, w);
    kernel_silu(w, (size_t)n * lowrank, w);
    // w = sigmoid(up(w)) -> [n, hc, d]
    linear_forward(up, n, w, tmp);
    kernel_sigmoid(tmp, (size_t)n * hc * d, tmp);
    if (getenv("QWEN_DUMP_DIR")) {
        static unsigned long call = 0;
        size_t count = (size_t)n * hc * d;
        dump_values(x, count, "gr_x_%lu_n%d.bin", call, n);
        dump_values(scratch, count, "gr_normed_%lu_n%d.bin", call, n);
        dump_values(tmp, count, "gr_w_%lu_n%d.bin", call++, n);
    }
    // mixed = mean over hc of tmp * normed
    for (int t = 0; t < n; t++) {
        for (int i = 0; i < d; i++) {
            float acc = 0;
            for (int h = 0; h < hc; h++) {
                acc += tmp[(size_t)t * hc * d + h * d + i] *
                       scratch[(size_t)t * hc * d + h * d + i];
            }
            mixed[(size_t)t * d + i] = acc / hc;
        }
    }
    if (inject_out) {
        // inject = 2 * sigmoid(block_inject(normed) / hc) -> [n, hc]
        linear_forward(inject, n, scratch, inject_out);
        kernel_scale(inject_out, 1.0f / hc, (size_t)n * hc, inject_out);
        kernel_sigmoid(inject_out, (size_t)n * hc, inject_out);
        kernel_scale(inject_out, 2.0f, (size_t)n * hc, inject_out);
    }
    
}

static void kv_reserve(const qcfg *c, qlayer *l, int rows) {
    if (rows <= l->kv_cap) return;
    int cap = l->kv_cap ? l->kv_cap : 256;
    while (cap < rows) cap *= 2;
    size_t kv_row = (size_t)c->num_kv_heads * c->head_dim * sizeof(float);
    size_t idx_row = (size_t)c->indexer_head_dim * sizeof(float);
    l->k_cache = xrealloc(l->k_cache, (size_t)cap * kv_row);
    l->v_cache = xrealloc(l->v_cache, (size_t)cap * kv_row);
    l->idx_keys = xrealloc(l->idx_keys, (size_t)cap * idx_row);
    l->idx_blocks = xrealloc(l->idx_blocks, (size_t)(cap / c->indexer_compress_ratio + 1) * idx_row);
    l->kv_cap = cap;
}

static void rope_tables(const qcfg *c, int half, int first, int step, int count,
                        float *cos_out, float *sin_out) {
    for (int i = 0; i < half; i++) {
        float inv = powf(c->rope_theta, -(2.0f * i) / (2 * half));
        for (int t = 0; t < count; t++) {
            float angle = (float)(first + t * step) * inv;
            cos_out[(size_t)t * half + i] = cosf(angle);
            sin_out[(size_t)t * half + i] = sinf(angle);
        }
    }
}

// mean of each block of raw indexer keys, normalized and rotated to the block start
static void index_blocks(const qcfg *c, qlayer *l, int half, int first, int last) {
    if (last <= first) return;
    int dim = c->indexer_head_dim, ratio = c->indexer_compress_ratio;
    float *tables = xmalloc((size_t)(last - first) * half * 2 * sizeof(float));
    float *sines = tables + (size_t)(last - first) * half;
    rope_tables(c, half, first * ratio, ratio, last - first, tables, sines);
    for (int b = first; b < last; b++) {
        const float *raw = l->idx_keys + (size_t)b * ratio * dim;
        float *block = l->idx_blocks + (size_t)b * dim;
        for (int i = 0; i < dim; i++) {
            float acc = 0;
            for (int j = 0; j < ratio; j++) acc += raw[(size_t)j * dim + i];
            block[i] = acc / ratio;
        }
        kernel_rmsnorm(block, l->idx_k_norm, (size_t)dim, 1e-6f, block);
    }
    kernel_rope_partial_rows(l->idx_blocks + (size_t)first * dim, (size_t)(last - first),
                             (size_t)dim, (size_t)half * 2, tables, sines,
                             l->idx_blocks + (size_t)first * dim);
    free(tables);
}

typedef struct {
    int start, end;
} key_span;

typedef struct {
    const qcfg *c;
    const qlayer *l;
    const float *q;     // [n, h*hd]
    const float *idx_q; // [n, idx_heads*idx_dim]
    float *q_gate;      // [n, h, 2*hd]
    float *out;         // [n, h*hd]
    key_span *spans;    // [n, max_spans]
    int *span_counts;   // [n]
    int offset, max_spans;
} attn_job;

// keys token t may attend to: its best indexer blocks plus its own partial block
static void attn_select(void *ctx, size_t t) {
    attn_job *job = ctx;
    const qcfg *c = job->c;
    int ratio = c->indexer_compress_ratio, dim = c->indexer_head_dim;
    int topk = c->indexer_budget / ratio;
    int end = job->offset + (int)t + 1;
    int visible = end / ratio;
    key_span *spans = job->spans + t * job->max_spans;
    if (visible <= topk) {
        spans[0] = (key_span){0, end};
        job->span_counts[t] = 1;
        return;
    }
    float *score = xcalloc((size_t)visible * 2, sizeof(float));
    float *dot = score + visible;
    const float *q = job->idx_q + t * c->indexer_n_heads * dim;
    for (int h = 0; h < c->indexer_n_heads; h++) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, visible, dim, 1, job->l->idx_blocks, dim,
                    q + (size_t)h * dim, 1, 0, dot, 1);
        for (int b = 0; b < visible; b++) score[b] += dot[b] > 0 ? dot[b] : 0;
    }
    int *top = xmalloc((size_t)topk * sizeof(int));
    kernel_topk_indices(score, (size_t)visible, (size_t)topk, top);
    uint8_t *keep = xcalloc((size_t)visible + 1, 1);
    for (int i = 0; i < topk; i++) keep[top[i]] = 1;
    keep[visible] = end > visible * ratio;
    int count = 0;
    for (int b = 0; b <= visible; b++) {
        if (!keep[b]) continue;
        int first = b * ratio, last = b < visible ? first + ratio : end;
        if (count && spans[count - 1].end == first) spans[count - 1].end = last;
        else spans[count++] = (key_span){first, last};
    }
    job->span_counts[t] = count;
    free(keep);
    free(top);
    free(score);
}

static void attn_head(void *ctx, size_t i) {
    attn_job *job = ctx;
    const qcfg *c = job->c;
    size_t t = i / c->num_attn_heads, head = i % c->num_attn_heads;
    size_t dim = c->head_dim, row = c->num_kv_heads * dim;
    size_t kv_head = head / (c->num_attn_heads / c->num_kv_heads);
    const float *keys = job->l->k_cache + kv_head * dim;
    const float *values = job->l->v_cache + kv_head * dim;
    key_span full = {0, job->offset + (int)t + 1};
    const key_span *spans = job->spans ? job->spans + t * job->max_spans : &full;
    int count = job->spans ? job->span_counts[t] : 1;
    size_t total = 0;
    for (int s = 0; s < count; s++) total += (size_t)(spans[s].end - spans[s].start);
    float local[2048];
    float *weights = total <= 2048 ? local : xmalloc(total * sizeof(float));
    float *at = weights;
    for (int s = 0; s < count; s++) {
        int len = spans[s].end - spans[s].start;
        cblas_sgemv(CblasRowMajor, CblasNoTrans, len, (int)dim, 1.0f / sqrtf((float)dim),
                    keys + spans[s].start * row, (int)row, job->q + i * dim, 1, 0, at, 1);
        at += len;
    }
    kernel_softmax(weights, total);
    float *out = job->out + i * dim;
    memset(out, 0, dim * sizeof(float));
    at = weights;
    for (int s = 0; s < count; s++) {
        int len = spans[s].end - spans[s].start;
        cblas_sgemv(CblasRowMajor, CblasTrans, len, (int)dim, 1,
                    values + spans[s].start * row, (int)row, at, 1, 1, out, 1);
        at += len;
    }
    if (weights != local) free(weights);
    float *gate = job->q_gate + (i * 2 + 1) * dim;
    kernel_sigmoid(gate, dim, gate);
    kernel_mul(out, gate, dim, out);
}

// full attention with QSA indexer. x: [n, d]; out: [n, d]
static void attention_forward(qmodel *m, qlayer *l, const float *x, int n,
                              float *out, float *scratch) {
    qcfg *c = &m->cfg;
    int h = c->num_attn_heads, hd = c->head_dim, kvh = c->num_kv_heads;
    int half = (int)(hd * c->partial_rotary_factor) / 2;
    int ihd = c->indexer_head_dim, idx_out = c->indexer_n_heads * ihd;
    int offset = l->kv_len, total = offset + n;
    kv_reserve(c, l, total);

    float *qk = scratch;                                  // [n, idx_out + ihd]
    float *idx_q = qk + (size_t)n * (idx_out + ihd);      // [n, idx_out]
    float *q_gate = idx_q + (size_t)n * idx_out;          // [n, h, 2*hd]
    float *q = q_gate + (size_t)n * h * hd * 2;           // [n, h*hd]
    float *attn_out = q + (size_t)n * h * hd;             // [n, h*hd]
    float *rope_cos = attn_out + (size_t)n * h * hd;      // [n, half]
    float *rope_sin = rope_cos + (size_t)n * half;        // [n, half]
    float *k = l->k_cache + (size_t)offset * kvh * hd;
    rope_tables(c, half, offset, 1, n, rope_cos, rope_sin);

    linear_forward(l->idx_qk, n, x, qk);
    linear_forward(l->q_proj, n, x, q_gate);
    linear_forward(l->k_proj, n, x, k);
    linear_forward(l->v_proj, n, x, l->v_cache + (size_t)offset * kvh * hd);
    dump_values(q_gate, (size_t)n * h * hd * 2, "attn_qraw_n%d.bin", n);

    for (int t = 0; t < n; t++) {
        const float *cs = rope_cos + (size_t)t * half, *sn = rope_sin + (size_t)t * half;
        const float *raw = qk + (size_t)t * (idx_out + ihd);
        float *iq = idx_q + (size_t)t * idx_out;
        for (int hh = 0; hh < c->indexer_n_heads; hh++)
            kernel_rmsnorm(raw + (size_t)hh * ihd, l->idx_q_norm, (size_t)ihd, 1e-6f,
                           iq + (size_t)hh * ihd);
        kernel_rope_partial(iq, (size_t)c->indexer_n_heads, (size_t)ihd, (size_t)half * 2, cs, sn, iq);
        memcpy(l->idx_keys + (size_t)(offset + t) * ihd, raw + idx_out, (size_t)ihd * sizeof(float));

        float *qt = q + (size_t)t * h * hd;
        for (int hh = 0; hh < h; hh++)
            kernel_rmsnorm(q_gate + ((size_t)t * h + hh) * hd * 2, l->q_norm, (size_t)hd, 1e-6f,
                           qt + (size_t)hh * hd);
        kernel_rope_partial(qt, (size_t)h, (size_t)hd, (size_t)half * 2, cs, sn, qt);
        float *kt = k + (size_t)t * kvh * hd;
        for (int hh = 0; hh < kvh; hh++)
            kernel_rmsnorm(kt + (size_t)hh * hd, l->k_norm, (size_t)hd, 1e-6f, kt + (size_t)hh * hd);
        kernel_rope_partial(kt, (size_t)kvh, (size_t)hd, (size_t)half * 2, cs, sn, kt);
    }
    int blocks = total / c->indexer_compress_ratio;
    index_blocks(c, l, half, offset / c->indexer_compress_ratio, blocks);
    l->kv_len = total;
    dump_values(l->idx_keys, (size_t)total * ihd, "idx_keys_n%d.bin", n);
    dump_values(q, (size_t)n * h * hd, "attn_q_n%d.bin", n);
    dump_values(k, (size_t)n * kvh * hd, "attn_k_n%d.bin", n);

    int topk = c->indexer_budget / c->indexer_compress_ratio;
    attn_job job = {.c = c, .l = l, .q = q, .idx_q = idx_q, .q_gate = q_gate, .out = attn_out,
                    .offset = offset, .max_spans = topk + 1};
    if (blocks > topk) {
        job.spans = xmalloc((size_t)n * job.max_spans * sizeof(key_span));
        job.span_counts = xmalloc((size_t)n * sizeof(int));
        dispatch_apply_f((size_t)n, DISPATCH_APPLY_AUTO, &job, attn_select);
    }
    dispatch_apply_f((size_t)n * h, DISPATCH_APPLY_AUTO, &job, attn_head);
    free(job.spans);
    free(job.span_counts);
    linear_forward(l->o_proj, n, attn_out, out);
}

typedef struct {
    const qcfg *c;
    const qlayer *l;
    const float *qkv, *a, *b;
    float *out;
    int n;
} delta_job;

static void delta_head(void *ctx, size_t h) {
    const delta_job *job = ctx;
    const qcfg *c = job->c;
    size_t hk = c->linear_num_key_heads, hv = c->linear_num_value_heads;
    size_t dk = c->linear_key_head_dim, dv = c->linear_value_head_dim;
    size_t kh = h / (hv / hk);
    float *state = job->l->rec_state + h * dv * dk;
    float rate = -expf(job->l->a_log[h]);
    for (size_t t = 0; t < (size_t)job->n; t++) {
        float decay = expf(rate * log1pf(expf(job->a[t * hv + h] + job->l->dt_bias[h])));
        float beta = 1.0f / (1.0f + expf(-job->b[t * hv + h]));
        const float *row = job->qkv + t * (2 * hk * dk + hv * dv);
        kernel_delta_step(state, row + kh * dk, row + (hk + kh) * dk,
                          row + 2 * hk * dk + h * dv, decay, beta, dv, dk,
                          job->out + (t * hv + h) * dv);
    }
}

// gated deltanet. x: [n, d]; out: [n, d]
static void deltanet_forward(qmodel *m, qlayer *l, const float *x, int n,
                             float *out, float *scratch) {
    qcfg *c = &m->cfg;
    int hk = c->linear_num_key_heads, hv = c->linear_num_value_heads;
    int dk = c->linear_key_head_dim, dv = c->linear_value_head_dim;
    int key_dim = hk * dk, value_dim = hv * dv;
    int conv_dim = key_dim * 2 + value_dim;
    int kconv = c->linear_conv_kernel_dim;
    size_t history = (size_t)(kconv - 1) * conv_dim;
    float *conv_in = scratch;
    float *conv_out = conv_in + history + (size_t)n * conv_dim;
    float *z = conv_out + (size_t)n * conv_dim;
    float *a = z + (size_t)n * value_dim, *b = a + (size_t)n * hv;

    memcpy(conv_in, l->conv_state, history * sizeof(float));
    linear_forward(l->in_qkv, n, x, conv_in + history);
    linear_forward(l->in_z, n, x, z);
    linear_forward(l->in_a, n, x, a);
    linear_forward(l->in_b, n, x, b);
    memcpy(l->conv_state, conv_in + (size_t)n * conv_dim, history * sizeof(float));
    kernel_conv1d_depthwise(conv_in, (size_t)(kconv - 1) + n, conv_dim,
                            l->conv1d, kconv, 1, kconv - 1, conv_out);
    kernel_silu(conv_out, (size_t)n * conv_dim, conv_out);
    dump_values(conv_out, (size_t)n * conv_dim, "deltanet_conv_n%d.bin", n);

    float scale_q = 1.0f / sqrtf((float)dk);
    for (int t = 0; t < n; t++) {
        for (int h = 0; h < hk; h++) {
            float *q = conv_out + (size_t)t * conv_dim + h * dk;
            float *k = q + key_dim;
            kernel_l2norm(q, dk, 1e-6f, q);
            kernel_l2norm(k, dk, 1e-6f, k);
            kernel_scale(q, scale_q, dk, q);
        }
    }

    float *out_raw = conv_in;
    delta_job job = {.c = c, .l = l, .qkv = conv_out, .a = a, .b = b, .out = out_raw, .n = n};
    dispatch_apply_f((size_t)hv, DISPATCH_APPLY_AUTO, &job, delta_head);

    dump_values(out_raw, (size_t)n * value_dim, "deltanet_rec_n%d.bin", n);
    for (int t = 0; t < n; t++) {
        for (int h = 0; h < hv; h++) {
            float *orow = out_raw + ((size_t)t * hv + h) * dv;
            float *zrow = z + ((size_t)t * hv + h) * dv;
            kernel_rmsnorm(orow, l->lin_norm, (size_t)dv, 1e-6f, orow);
            kernel_sigmoid(zrow, (size_t)dv, zrow);
            kernel_mul(orow, zrow, (size_t)dv, orow);
        }
    }
    
    linear_forward(l->out_proj, n, out_raw, out);
}

// experts are evicted by how often they were routed to, each token counting
// ROUTE_DECAY_BITS (5%) less than the next
static void route_record(qmodel *m, int layer, const int *experts, int count) {
    double now = m->route_clock[layer] += ROUTE_DECAY_BITS;
    double *heat = m->expert_heat + (size_t)layer * m->cfg.num_experts;
    for (int i = 0; i < count; i++) {
        double old = heat[experts[i]];
        heat[experts[i]] = now + log2(1.0 + exp2(old - now));
        cache_rescore(&m->expert_cache, expert_key(layer, experts[i]), heat[experts[i]]);
    }
}

static void center(float *x, int n) {
    float mean;
    vDSP_meanv(x, 1, &mean, (vDSP_Length)n);
    for (int i = 0; i < n; i++) x[i] -= mean;
}

typedef struct {
    int expert;
    int votes;
    float best;
} route_vote;

static int compare_votes(const void *left, const void *right) {
    const route_vote *a = left, *b = right;
    if (a->votes != b->votes) return b->votes - a->votes;
    return (a->best < b->best) - (a->best > b->best);
}

// run the next layer's router on this layer's state and start reading the
// experts it picks. long prompts vote with a sample of their tokens
static void lookahead_start(qmodel *m, int layer, const float *h, int n) {
    qcfg *c = &m->cfg;
    int n_exp = c->num_experts, d = c->hidden_size, hc_dim = c->hc_count * d;
    m->guess_layer = -1;
    if (m->prefetch < 1 || layer >= c->num_layers) return;
    qlayer *l = &m->layers[layer];
    int step = (n - 1) / LOOKAHEAD_ROWS + 1, rows = (n - 1) / step + 1;
    float *state = xmalloc((size_t)rows * (d + 3 * hc_dim + c->hc_lowrank) * sizeof(float));
    float *mixed = state + (size_t)rows * hc_dim;
    for (int t = 0; t < rows; t++)
        memcpy(state + (size_t)t * hc_dim, h + (size_t)t * step * hc_dim, (size_t)hc_dim * sizeof(float));
    gated_residual(state, l->mh_norm, l->mh_down, l->mh_up, NULL, c->hc_count, d, c->hc_lowrank,
                   rows, mixed, NULL, mixed + (size_t)rows * d);
    linear_forward(l->gate, rows, mixed, m->guess);
    free(state);
    m->guess_layer = layer;
    const float *bias = m->guess_bias + (size_t)layer * n_exp;
    int per_token = m->prefetch < n_exp ? m->prefetch : n_exp;
    float *scores = xmalloc((size_t)n_exp * sizeof(float));
    int *top = xmalloc((size_t)per_token * sizeof(int));
    route_vote *votes = xcalloc((size_t)n_exp, sizeof(*votes));
    for (int t = 0; t < rows; t++) {
        float *row = m->guess + (size_t)t * n_exp;
        center(row, n_exp);
        kernel_add(row, bias, (size_t)n_exp, scores);
        kernel_topk_indices(scores, (size_t)n_exp, (size_t)per_token, top);
        for (int i = 0; i < per_token; i++) {
            route_vote *v = &votes[top[i]];
            float score = scores[top[i]];
            if (!v->votes++ || score > v->best) v->best = score;
        }
    }
    int count = 0;
    for (int e = 0; e < n_exp; e++) {
        if (!votes[e].votes) continue;
        votes[count] = votes[e];
        votes[count++].expert = e;
    }
    qsort(votes, (size_t)count, sizeof(*votes), compare_votes);
    for (int i = 0; i < count; i++) expert_read_ahead(m, layer, &votes[i].expert, 1);
    free(votes);
    free(top);
    free(scores);
}

// move the bias toward the error of the last guess
static void lookahead_learn(qmodel *m, int layer, const float *logits, int n) {
    if (m->guess_layer != layer) return;
    size_t n_exp = (size_t)m->cfg.num_experts;
    int step = (n - 1) / LOOKAHEAD_ROWS + 1, rows = (n - 1) / step + 1;
    double seen = (double)(m->guess_seen[layer] += rows);
    double rate = fmax(1 - pow(1 - LOOKAHEAD_RATE, rows), rows / seen);
    float *row = xmalloc(n_exp * 2 * sizeof(float)), *drift = row + n_exp;
    memset(drift, 0, n_exp * sizeof(float));
    for (int t = 0; t < rows; t++) {
        memcpy(row, logits + (size_t)t * step * n_exp, n_exp * sizeof(float));
        center(row, (int)n_exp);
        for (size_t e = 0; e < n_exp; e++) drift[e] += row[e] - m->guess[(size_t)t * n_exp + e];
    }
    float *bias = m->guess_bias + (size_t)layer * n_exp;
    for (size_t e = 0; e < n_exp; e++) bias[e] += (float)rate * (drift[e] / rows - bias[e]);
    free(row);
}

// run a batch of experts in parallel, cached ones first so they compute while
// the others are read, and add their weighted outputs to out
static int experts_forward(qmodel *m, int layer, const int *ids, int count, const int *ends,
                           int first, int last, const int *tokens, const float *share,
                           const float *x, float *out, int rest, const float *h, int n,
                           float *workspace, err_t *err) {
    int d = m->cfg.hidden_size;
    expert_task tasks[EXPERT_BATCH];
    size_t stride = 2 * m->cfg.moe_intermediate_size + (n > 1 ? d : 0);
    size_t rows = last - first;
    float *results = n == 1 ? workspace : xmalloc(rows * (d + stride) * sizeof(float));
    int cached = 0, loading = 0, status = 0;
    double started = now_s();
    for (int i = 0; i < count; i++) {
        uint64_t key = expert_key(layer, ids[i]);
        uint8_t *block = cache_get(&m->expert_cache, key);
        int at = block ? cached++ : count - ++loading;
        int begin = i ? ends[ids[i - 1]] : first;
        tasks[at] = (expert_task){.block = block, .first = begin, .count = ends[ids[i]] - begin};
        if (block) continue;
        int found = expert_read_find(m, key);
        if (found < 0) {
            tasks[at].read = expert_read_start(m, layer, ids[i]);
        } else {
            tasks[at].read = m->reads[found];
            m->reads[found] = m->reads[--m->n_reads];
        }
        tasks[at].block = tasks[at].read->block;
    }
    if (rest) expert_read_ahead(m, layer, ids + count, rest);
    else lookahead_start(m, layer + 1, h, n);
    expert_batch batch = {.layout = &m->layers[layer].experts, .tasks = tasks, .tokens = tokens,
                          .x = x, .out = results, .first = first, .d = d,
                          .work = results + rows * d, .stride = stride,
                          .inter = m->cfg.moe_intermediate_size};
    dispatch_apply_f((size_t)count, DISPATCH_APPLY_AUTO, &batch, expert_run);
    double ready = started;
    for (int i = cached; i < count; i++) {
        if (tasks[i].ready > ready) ready = tasks[i].ready;
        if (tasks[i].status && !status) {
            status = -1;
            err_set(err, "expert row read failed for layer %d: %s", layer,
                    strerror(tasks[i].status));
        }
    }
    for (int i = first; !status && i < last; i++) {
        const float *result = results + (size_t)(i - first) * d;
        float *y = out + (size_t)tokens[i] * d;
        for (int j = 0; j < d; j++) y[j] += share[i] * result[j];
    }
    for (int i = cached; i < count; i++) expert_read_finish(m, tasks[i].read, tasks[i].status);
    m->stats.expert_wait_seconds += ready - started;
    if (n > 1) free(results);
    return status;
}

// moe. x: [n, d]; h: [n, hc*d] state behind x; out: [n, d]
static int moe_forward(qmodel *m, qlayer *l, const float *x, const float *h, int n, float *out,
                       float *scratch, err_t *err) {
    qcfg *c = &m->cfg;
    int d = c->hidden_size;
    int topk = c->num_experts_per_tok;
    int n_exp = c->num_experts;
    int shared = c->shared_expert_intermediate_size;
    // per-call buffers come from the layer scratch (free after the gated
    // residual that ran just before us)
    int *unique = (int *)scratch;
    int *idx = unique + (size_t)n * topk;
    int *tok_ids = idx + (size_t)n * topk;
    float *weights = (float *)(tok_ids + (size_t)n * topk);
    float *logits = weights + (size_t)n * topk;
    float *share = logits + (size_t)n * n_exp; // weight of each listed token
    float *sh = share + (size_t)n * topk;
    float *sh_out = sh + (size_t)n * shared;
    int layer = (int)(l - m->layers);
    linear_forward(l->gate, n, x, logits);
    for (int t = 0; t < n; t++) {
        kernel_topk_indices(logits + (size_t)t * n_exp, (size_t)n_exp, (size_t)topk,
                            idx + (size_t)t * topk);
        // softmax over selected
        float mx = -1e30f;
        for (int s = 0; s < topk; s++) {
            float v = logits[(size_t)t * n_exp + idx[(size_t)t * topk + s]];
            if (v > mx) mx = v;
        }
        float sum = 0;
        for (int s = 0; s < topk; s++) {
            float v = logits[(size_t)t * n_exp + idx[(size_t)t * topk + s]];
            float e = expf(v - mx);
            weights[(size_t)t * topk + s] = e;
            sum += e;
        }
        for (int s = 0; s < topk; s++) weights[(size_t)t * topk + s] /= sum;
        route_record(m, layer, idx + (size_t)t * topk, topk);
    }
    memset(out, 0, (size_t)n * d * sizeof(float));
    lookahead_learn(m, layer, logits, n);
    // group the token list by expert
    int *start = (int *)logits;
    memset(start, 0, (size_t)n_exp * sizeof(int));
    for (int i = 0; i < n * topk; i++) start[idx[i]]++;
    int nunique = 0;
    for (int e = 0, offset = 0; e < n_exp; e++) {
        int count = start[e];
        if (count) unique[nunique++] = e;
        start[e] = offset;
        offset += count;
    }
    for (int i = 0; i < n * topk; i++) {
        int at = start[idx[i]]++;
        tok_ids[at] = i / topk;
        share[at] = weights[i];
    }
    int status = 0;
    for (int from = 0, first = 0; !status && from < nunique; from += EXPERT_BATCH) {
        int count = nunique - from < EXPERT_BATCH ? nunique - from : EXPERT_BATCH;
        int last = start[unique[from + count - 1]];
        status = experts_forward(m, layer, unique + from, count, start, first, last, tok_ids,
                                 share, x, out, nunique - from - count, h, n, sh, err);
        first = last;
    }
    expert_reads_harvest(m, layer + 1);
    if (status) return -1;
    // shared expert
    {
        float *gatev = sh_out + (size_t)n * d;
        linear_forward(l->sh_g, n, x, sh);
        linear_forward(l->sh_u, n, x, sh_out);
        kernel_silu(sh, (size_t)n * shared, sh);
        kernel_mul(sh, sh_out, (size_t)n * shared, sh);
        linear_forward(l->sh_d, n, sh, sh_out);
        linear_forward(l->sh_gate, n, x, gatev);
        for (int t = 0; t < n; t++) {
            float g = 1.0f / (1.0f + expf(-gatev[t]));
            for (int j = 0; j < d; j++) {
                out[(size_t)t * d + j] += g * sh_out[(size_t)t * d + j];
            }
        }
    }
    return 0;
}

typedef struct {
    qmodel *m;
    int64_t *gids;
    size_t count;
    float *rows;
    int status, running;
    err_t err;
    pthread_t thread;
} ple_fetch;

static void *ple_fetch_main(void *arg) {
    ple_fetch *f = arg;
    f->status = ple_rows_load(f->m, f->gids, f->count, f->rows, &f->err);
    return NULL;
}

// embedding rows depend only on token ids, so read them while earlier layers run
static int ple_fetch_start(ple_fetch *f, qmodel *m, const int64_t *tokens, size_t n,
                           err_t *err) {
    qcfg *c = &m->cfg;
    *f = (ple_fetch){.m = m, .count = n * m->ng.ngram_heads};
    f->gids = xmalloc(f->count * sizeof(int64_t));
    ngram_update(&m->ng, m->history, tokens, n, f->gids);
    f->rows = xmalloc(n * c->ple_embed_dim * sizeof(float));
    if (!c->ple_layer) {
        double start = now_s();
        f->status = ple_rows_load(m, f->gids, f->count, f->rows, err);
        m->stats.ple_wait_seconds += now_s() - start;
        return f->status;
    }
    int rc = pthread_create(&f->thread, NULL, ple_fetch_main, f);
    f->running = rc == 0;
    if (rc) err_set(err, "cannot start PLE reader: %s", strerror(rc));
    return rc ? -1 : 0;
}

static int ple_fetch_wait(ple_fetch *f, err_t *err) {
    if (!f->running) return f->status;
    double started = now_s();
    pthread_join(f->thread, NULL);
    f->m->stats.ple_wait_seconds += now_s() - started;
    f->running = 0;
    if (f->status && err) *err = f->err;
    return f->status;
}

// adds the per layer embedding to h in place
static void ple_forward(qmodel *m, qlayer *l, float *h, const float *emb, int n, float *scratch) {
    qcfg *c = &m->cfg;
    int d = c->hidden_size;
    int hc = c->hc_count;
    int hc_dim = hc * d;
    float *key = scratch;                                      // [n, hc_dim]
    float *value = key + (size_t)n * hc_dim;                   // [n, d]
    float *query = value + (size_t)n * d;                      // [n, hc_dim]
    float *gated = key;
    float *conv_in = query;
    dump_values(emb, (size_t)n * c->ple_embed_dim, "ple_emb_n%d.bin", n);

    // key = norm_key(key_proj(emb)) [n, hc, d]
    linear_forward(l->ple_key, n, emb, key);
    kernel_rmsnorm_grouped(key, l->ple_norm_key, (size_t)n * hc_dim, (size_t)d,
                           (size_t)n, 1e-6f, key);
    // value = value_proj(emb) [n, d]
    linear_forward(l->ple_val, n, emb, value);
    // query = norm_query(h) [n, hc, d]
    kernel_rmsnorm_grouped(h, l->ple_norm_query, (size_t)n * hc_dim, (size_t)d, (size_t)n, 1e-6f, query);
    
    // gate = sum(key*query)/sqrt(d) [n, hc]
    for (int t = 0; t < n; t++) {
        for (int hh = 0; hh < hc; hh++) {
            const float *kr = key + ((size_t)t * hc + hh) * d;
            const float *qr = query + ((size_t)t * hc + hh) * d;
            float acc = 0;
            for (int i = 0; i < d; i++) acc += kr[i] * qr[i];
            float gate = acc / sqrtf((float)d);
            float gabs = fabsf(gate);
            float g2 = sqrtf(gabs > 1e-6f ? gabs : 1e-6f) * (gate >= 0 ? 1.0f : -1.0f);
            float sg = 1.0f / (1.0f + expf(-g2));
            for (int i = 0; i < d; i++) {
                gated[(size_t)t * hc_dim + hh * d + i] = sg * value[(size_t)t * d + i];
            }
        }
    }
    // norm_conv + short conv (dilated)
    
    {
        int state_len = (c->ple_conv_kernel_size - 1) * c->ngram_size;
        // the residual adds the un-normed gated; the conv consumes the normed
        // version (colibri: gated + short_conv(norm_conv(gated)))
        memcpy(conv_in, l->ple_state, (size_t)state_len * hc_dim * sizeof(float));
        kernel_rmsnorm_grouped(gated, l->ple_norm_conv, (size_t)n * hc_dim,
                               (size_t)d, (size_t)n, 1e-6f,
                               conv_in + (size_t)state_len * hc_dim);
        memcpy(l->ple_state, conv_in + (size_t)n * hc_dim, (size_t)state_len * hc_dim * sizeof(float));
        float *conv_out = conv_in + (size_t)(state_len + n) * hc_dim;
        kernel_conv1d_depthwise(conv_in, (size_t)(state_len + n), (size_t)hc_dim,
                                l->ple_conv1d,
                                (size_t)c->ple_conv_kernel_size, (size_t)c->ngram_size,
                                (size_t)state_len, conv_out);
        kernel_silu(conv_out, (size_t)n * hc_dim, conv_out);
        
        for (size_t i = 0; i < (size_t)n * hc_dim; i++) h[i] += gated[i] + conv_out[i];
    }
}

// ---------------------------------------------------------------------------
// forward

static void add_residual(float *h, const float *branch, const float *inject,
                         size_t n, int hc, int d) {
    for (size_t t = 0; t < n; t++) {
        for (int channel = 0; channel < hc; channel++) {
            float scale = inject[t * hc + channel];
            float *dest = h + (t * hc + channel) * d;
            for (int j = 0; j < d; j++) dest[j] += scale * branch[t * d + j];
        }
    }
}

static size_t forward_workspace(const qcfg *c, size_t n) {
    size_t d = c->hidden_size, hd = d * c->hc_count;
    size_t hv = c->linear_num_value_heads, v = hv * c->linear_value_head_dim;
    size_t conv = 2 * (size_t)c->linear_num_key_heads * c->linear_key_head_dim + v;
    size_t history = (size_t)(c->ple_conv_kernel_size - 1) * c->ngram_size;
    size_t inter = c->moe_intermediate_size;
    size_t topk = c->num_experts_per_tok;
    size_t shared_width = c->shared_expert_intermediate_size;
    size_t shared = n * (shared_width + (shared_width > d ? shared_width : d + 1));
    size_t routed = n == 1 ? topk * (d + 2 * inter) : 0;
    size_t sizes[] = {
        n * ((2 * c->indexer_n_heads + 1) * c->indexer_head_dim +
             (4 * c->num_attn_heads + 1) * c->head_dim),
        n * (2 * conv + v + 2 * hv) + (c->linear_conv_kernel_dim - 1) * conv,
        (3 * n + history) * hd + n * d,
        n * (2 * hd + c->hc_lowrank),
        n * (5 * topk + c->num_experts) + (shared > routed ? shared : routed),
    };
    size_t peak = 0;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); i++)
        if (sizes[i] > peak) peak = sizes[i];
    return peak;
}

int model_forward(qmodel *m, const int64_t *tokens, size_t n, int decode,
                  size_t keep, float *logits, err_t *err) {
    qcfg *c = &m->cfg;
    if (n < 1 || !keep || n > INT_MAX) {
        err_set(err, "model_forward: invalid input length or logits count");
        return -1;
    }
    if (keep > n) keep = n;
    if (decode && n != 1) {
        err_set(err, "model_forward: decode expects one token");
        return -1;
    }
    int d = c->hidden_size;
    int hc = c->hc_count;
    int hc_dim = hc * d;
    double t0 = now_s();
    size_t hidden = n * hc_dim;
    size_t mixed_size = n * (2 * d + hc);
    size_t workspace = forward_workspace(c, n);
    float *scratch = xmalloc((hidden + mixed_size + workspace) * sizeof(float));
    float *h = scratch;
    float *mixed = h + hidden;
    float *inject = mixed + n * d;
    float *branch = inject + n * hc;
    float *work = branch + n * d;
    int status = -1;
    ple_fetch fetch = {0};

    for (size_t i = 0; i < n; i++) {
        if (tokens[i] < 0 || tokens[i] >= c->vocab_size) {
            err_set(err, "token %lld out of range", (long long)tokens[i]);
            goto out;
        }
    }
    if (read_embeddings(m, tokens, n, mixed, err) != 0) goto out;
    for (size_t t = 0; t < n; t++)
        for (int channel = 0; channel < hc; channel++)
            memcpy(h + (t * hc + channel) * d, mixed + t * d, (size_t)d * sizeof(float));
    dump_values(h, hidden, "embed_n%zu.bin", n);

    if (ple_fetch_start(&fetch, m, tokens, n, err) != 0) goto out;
    for (int i = 0; i < c->num_layers; i++) {
        qlayer *l = &m->layers[i];
        if (i == c->ple_layer) {
            if (ple_fetch_wait(&fetch, err) != 0) goto out;
            ple_forward(m, l, h, fetch.rows, (int)n, work);
        }
        gated_residual(h, l->ah_norm, l->ah_down, l->ah_up, l->ah_inject, hc, d,
                       c->hc_lowrank, (int)n, mixed, inject, work);
        dump_values(mixed, n * d, "mixed_%02d_n%zu.bin", i, n);
        if (c->layer_types[i] == 1)
            attention_forward(m, l, mixed, (int)n, branch, work);
        else
            deltanet_forward(m, l, mixed, (int)n, branch, work);
        dump_values(branch, n * d, "attn_%02d_n%zu.bin", i, n);
        add_residual(h, branch, inject, n, hc, d);

        gated_residual(h, l->mh_norm, l->mh_down, l->mh_up, l->mh_inject, hc, d,
                       c->hc_lowrank, (int)n, mixed, inject, work);
        if (moe_forward(m, l, mixed, h, (int)n, branch, work, err) != 0) goto out;
        dump_values(branch, n * d, "moe_%02d_n%zu.bin", i, n);
        add_residual(h, branch, inject, n, hc, d);
        dump_values(h, hidden, "layer_%02d_n%zu.bin", i, n);
    }
    gated_residual(h + (n - keep) * hc_dim, m->mix_norm, m->mix_down, m->mix_up, NULL, hc, d,
                   c->hc_lowrank, (int)keep, mixed, NULL, work);
    dump_values(mixed, keep * d, "layer_final_n%zu.bin", n);
    // lm_head
    linear_forward(m->lm_head, (int)keep, mixed, logits);
    if (decode) m->stats.decode_calls++;
    else m->stats.prefill_calls++;
    status = 0;
out:
    if (fetch.running) pthread_join(fetch.thread, NULL);
    free(fetch.gids);
    free(fetch.rows);
    free(scratch);
    m->stats.forward_seconds += now_s() - t0;
    return status;
}

// ---------------------------------------------------------------------------
// load

static int load_ngrams(loader *p) {
    qmodel *m = p->m;
    const qcfg *c = &m->cfg;
    p->layer = c->ple_layer;
    ngram_geo *g = &m->ng;
    g->ngram_size = c->ngram_size;
    g->heads_per_ngram = c->heads_per_ngram;
    g->ngram_heads = (g->ngram_size - 1) * g->heads_per_ngram;
    g->eos_token_id = c->eos_token_id;
    if (load_i64(p, "ple.ple_embedding.layer_multipliers", g->multipliers, g->ngram_size) ||
        load_i64(p, "ple.ple_embedding.ngram_heads_offsets", g->offsets, g->ngram_heads) ||
        load_i64(p, "ple.ple_embedding.ngram_heads_vocab_sizes", g->sizes, g->ngram_heads))
        return -1;
    m->shards = xcalloc(c->split_ngram_parts, sizeof(*m->shards));
    for (int i = 0; i < c->split_ngram_parts; i++) {
        char name[128];
        snprintf(name, sizeof(name), "ple.ple_embedding.ngram_embedding.shard_%d.weight", i);
        if (load_matrix(p, name, &m->shards[i], m->ple_rows_per_shard,
                        c->ple_embed_dim / g->ngram_heads)) return -1;
        m->ple_rows_per_shard = m->shards[i].parts[0]->shape[0];
    }
    int64_t rows = m->ple_rows_per_shard * c->split_ngram_parts;
    for (int h = 0; h < g->ngram_heads; h++) {
        if (g->sizes[h] < 1 || g->offsets[h] < 0 || g->offsets[h] > rows - g->sizes[h]) {
            err_set(p->err, "PLE head %d outside embedding table", h);
            return -1;
        }
    }
    return 0;
}

static int load_layer(loader *p, int i) {
    const qcfg *c = &p->m->cfg;
    qlayer *l = &p->m->layers[i];
    int d = c->hidden_size, hc = c->hc_count, hcd = hc * d, lr = c->hc_lowrank;
    int shared = c->shared_expert_intermediate_size;
    p->layer = i;
    if (c->layer_types[i]) {
        int hd = c->head_dim, q = c->num_attn_heads * hd, kv = c->num_kv_heads * hd;
        int ihd = c->indexer_head_dim, idx = (c->indexer_n_heads + 1) * ihd;
        if (weight(p, "self_attn.q_proj.weight", &l->q_proj, q * 2, d) ||
            weight(p, "self_attn.k_proj.weight", &l->k_proj, kv, d) ||
            weight(p, "self_attn.v_proj.weight", &l->v_proj, kv, d) ||
            weight(p, "self_attn.o_proj.weight", &l->o_proj, d, q) ||
            vector(p, "self_attn.q_norm.weight", &l->q_norm, hd) ||
            vector(p, "self_attn.k_norm.weight", &l->k_norm, hd) ||
            weight(p, "self_attn.indexer.index_qk_proj.weight", &l->idx_qk, idx, d) ||
            vector(p, "self_attn.indexer.q_layernorm.weight", &l->idx_q_norm, ihd) ||
            vector(p, "self_attn.indexer.k_layernorm.weight", &l->idx_k_norm, ihd)) return -1;
    } else {
        int hv = c->linear_num_value_heads, dv = c->linear_value_head_dim;
        int v = hv * dv, conv = 2 * c->linear_num_key_heads * c->linear_key_head_dim + v;
        if (weight(p, "linear_attn.in_proj_qkv.weight", &l->in_qkv, conv, d) ||
            weight(p, "linear_attn.in_proj_z.weight", &l->in_z, v, d) ||
            weight(p, "linear_attn.in_proj_a.weight", &l->in_a, hv, d) ||
            weight(p, "linear_attn.in_proj_b.weight", &l->in_b, hv, d) ||
            weight(p, "linear_attn.out_proj.weight", &l->out_proj, d, v) ||
            convolution(p, "linear_attn.conv1d.weight", &l->conv1d, conv, c->linear_conv_kernel_dim) ||
            vector(p, "linear_attn.norm.weight", &l->lin_norm, dv) ||
            vector(p, "linear_attn.A_log", &l->a_log, hv) ||
            vector(p, "linear_attn.dt_bias", &l->dt_bias, hv)) return -1;
        l->conv_state = xcalloc((size_t)(c->linear_conv_kernel_dim - 1) * conv, sizeof(float));
        l->rec_state = xcalloc((size_t)v * c->linear_key_head_dim, sizeof(float));
    }
    if (weight(p, "mlp.gate.weight", &l->gate, c->num_experts, d) ||
        weight(p, "mlp.shared_expert.gate_proj.weight", &l->sh_g, shared, d) ||
        weight(p, "mlp.shared_expert.up_proj.weight", &l->sh_u, shared, d) ||
        weight(p, "mlp.shared_expert.down_proj.weight", &l->sh_d, d, shared) ||
        weight(p, "mlp.shared_expert_gate.weight", &l->sh_gate, 1, d) ||
        expert_layout_init(p->m, i, &l->experts, p->err)) return -1;
    if (vector(p, "attn_hyper_connection.hc_norm.weight", &l->ah_norm, hcd) ||
        weight(p, "attn_hyper_connection.input_mix_weight_down.weight", &l->ah_down, lr, hcd) ||
        weight(p, "attn_hyper_connection.input_mix_weight_up.weight", &l->ah_up, hcd, lr) ||
        weight(p, "attn_hyper_connection.block_inject_weight.weight", &l->ah_inject, hc, hcd) ||
        vector(p, "mlp_hyper_connection.hc_norm.weight", &l->mh_norm, hcd) ||
        weight(p, "mlp_hyper_connection.input_mix_weight_down.weight", &l->mh_down, lr, hcd) ||
        weight(p, "mlp_hyper_connection.input_mix_weight_up.weight", &l->mh_up, hcd, lr) ||
        weight(p, "mlp_hyper_connection.block_inject_weight.weight", &l->mh_inject, hc, hcd)) return -1;
    dump_values(l->ah_norm, hcd < 128 ? hcd : 128, "w_ah_norm_%d.bin", i);
    if (i == c->ple_layer) {
        if (weight(p, "ple.key_proj.weight", &l->ple_key, hcd, c->ple_embed_dim) ||
            weight(p, "ple.value_proj.weight", &l->ple_val, d, c->ple_embed_dim) ||
            convolution(p, "ple.conv1d.weight", &l->ple_conv1d, hcd, c->ple_conv_kernel_size) ||
            vector(p, "ple.norm_key.weight", &l->ple_norm_key, hcd) ||
            vector(p, "ple.norm_query.weight", &l->ple_norm_query, hcd) ||
            vector(p, "ple.norm_conv.weight", &l->ple_norm_conv, hcd)) return -1;
        int state_len = (c->ple_conv_kernel_size - 1) * c->ngram_size;
        l->ple_state = xcalloc((size_t)state_len * hcd, sizeof(float));
    }
    return 0;
}

qmodel *model_load(const char *dir, int io_workers, uint64_t expert_budget,
                   uint64_t ple_budget, err_t *err) {
    qmodel *m = xcalloc(1, sizeof(qmodel));
    qcfg *c = &m->cfg;
    cache_init(&m->expert_cache, expert_budget, CACHE_POLICY_SCORE, 0);
    cache_init(&m->ple_cache, ple_budget, CACHE_POLICY_LRU, 0);
    m->expert_cache.free_value = m->ple_cache.free_value = free;
    if (load_cfg(c, dir, err) || st_index_open(&m->ix, dir, io_workers, err)) goto fail;

    loader p = {.m = m, .layer = -1, .err = err};
    int d = c->hidden_size, hcd = d * c->hc_count, lr = c->hc_lowrank;
    if (load_matrix(&p, "model.embed_tokens.weight", &m->embed, c->vocab_size, d) ||
        weight(&p, "lm_head.weight", &m->lm_head, (int)c->vocab_size, d) ||
        vector(&p, "model.hyper_connection_mixer.hc_norm.weight", &m->mix_norm, hcd) ||
        weight(&p, "model.hyper_connection_mixer.input_mix_weight_down.weight", &m->mix_down, lr, hcd) ||
        weight(&p, "model.hyper_connection_mixer.input_mix_weight_up.weight", &m->mix_up, hcd, lr) ||
        load_ngrams(&p)) goto fail;
    for (int i = 0; i < c->num_layers; i++) {
        m->n_layers++;
        if (load_layer(&p, i)) goto fail;
    }
    m->stats.startup_bytes = m->ix.bytes_read;
    m->prefetch = 6;
    m->guess = xmalloc((size_t)LOOKAHEAD_ROWS * c->num_experts * sizeof(float));
    m->guess_layer = -1;
    size_t experts = (size_t)c->num_layers * c->num_experts;
    m->guess_bias = xcalloc(experts, sizeof(float));
    m->guess_seen = xcalloc(c->num_layers, sizeof(int64_t));
    m->route_clock = xcalloc(c->num_layers, sizeof(double));
    m->expert_heat = xmalloc(experts * sizeof(double));
    for (size_t i = 0; i < experts; i++) m->expert_heat[i] = -INFINITY;
    model_reset_caches(m);
    return m;
fail:
    model_free(m);
    return NULL;
}
