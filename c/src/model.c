#include "model.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <pthread.h>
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
    int full_attention_interval;
    int num_experts, num_experts_per_tok, moe_intermediate_size;
    int shared_expert_intermediate_size;
    int linear_num_key_heads, linear_num_value_heads;
    int linear_key_head_dim, linear_value_head_dim, linear_conv_kernel_dim;
    int hc_count, hc_lowrank;
    int indexer_n_heads, indexer_kv_heads, indexer_head_dim, indexer_budget;
    int indexer_compress_ratio;
    int ngram_size, heads_per_ngram;
    int64_t ngram_vocab_size_base;
    int split_ngram_parts, ple_embed_dim, ple_conv_kernel_size;
    int64_t eos_token_id;
    float partial_rotary_factor, rope_theta, rms_norm_eps;
    int layer_types[QMODEL_MAX_LAYERS];
    int n_layers;
    int ple_layer; // 0-based
    int group_size, bits, ple_group_size;
    int64_t seed;
} qcfg;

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
    fseek(f, 0, SEEK_SET);
    char *buf = xmalloc((size_t)len + 1);
    size_t got = fread(buf, 1, (size_t)len, f);
    fclose(f);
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
    c->hidden_size = (int)json_num_i64(json_obj_get(text, "hidden_size"));
    c->num_layers = (int)json_num_i64(json_obj_get(text, "num_hidden_layers"));
    c->num_attn_heads = (int)json_num_i64(json_obj_get(text, "num_attention_heads"));
    c->num_kv_heads = (int)json_num_i64(json_obj_get(text, "num_key_value_heads"));
    c->head_dim = (int)json_num_i64(json_obj_get(text, "head_dim"));
    c->vocab_size = json_num_i64(json_obj_get(text, "vocab_size"));
    c->full_attention_interval = (int)json_num_i64(json_obj_get(text, "full_attention_interval"));
    c->num_experts = (int)json_num_i64(json_obj_get(text, "num_experts"));
    c->num_experts_per_tok = (int)json_num_i64(json_obj_get(text, "num_experts_per_tok"));
    c->moe_intermediate_size = (int)json_num_i64(json_obj_get(text, "moe_intermediate_size"));
    c->shared_expert_intermediate_size =
        (int)json_num_i64(json_obj_get(text, "shared_expert_intermediate_size"));
    c->linear_num_key_heads = (int)json_num_i64(json_obj_get(text, "linear_num_key_heads"));
    c->linear_num_value_heads = (int)json_num_i64(json_obj_get(text, "linear_num_value_heads"));
    c->linear_key_head_dim = (int)json_num_i64(json_obj_get(text, "linear_key_head_dim"));
    c->linear_value_head_dim = (int)json_num_i64(json_obj_get(text, "linear_value_head_dim"));
    c->linear_conv_kernel_dim = (int)json_num_i64(json_obj_get(text, "linear_conv_kernel_dim"));
    c->hc_count = (int)json_num_i64(json_obj_get(text, "hc_count"));
    c->hc_lowrank = (int)json_num_i64(json_obj_get(text, "hc_lowrank"));
    c->indexer_n_heads = (int)json_num_i64(json_obj_get(text, "indexer_n_heads"));
    c->indexer_kv_heads = (int)json_num_i64(json_obj_get(text, "indexer_kv_heads"));
    c->indexer_head_dim = (int)json_num_i64(json_obj_get(text, "indexer_head_dim"));
    c->indexer_budget = (int)json_num_i64(json_obj_get(text, "indexer_budget"));
    c->indexer_compress_ratio = (int)json_num_i64(json_obj_get(text, "indexer_compress_ratio"));
    c->ngram_size = (int)json_num_i64(json_obj_get(text, "ngram_size"));
    c->heads_per_ngram = (int)json_num_i64(json_obj_get(text, "heads_per_ngram"));
    c->ngram_vocab_size_base = json_num_i64(json_obj_get(text, "ngram_vocab_size_base"));
    c->split_ngram_parts = (int)json_num_i64(json_obj_get(text, "split_ngram_parts"));
    c->ple_embed_dim = (int)json_num_i64(json_obj_get(text, "ple_embed_dim"));
    c->ple_conv_kernel_size = (int)json_num_i64(json_obj_get(text, "ple_conv_kernel_size"));
    c->eos_token_id = json_num_i64(json_obj_get(text, "eos_token_id"));
    c->partial_rotary_factor = (float)json_num_f64(json_obj_get(text, "partial_rotary_factor"));
    c->seed = json_num_i64(json_obj_get(text, "seed"));
    json_value *rp = json_obj_get(text, "rope_parameters");
    c->rope_theta = rp ? (float)json_num_f64(json_obj_get(rp, "rope_theta")) : 10000000.0f;
    if (rp) {
        json_value *prf = json_obj_get(rp, "partial_rotary_factor");
        if (prf) c->partial_rotary_factor = (float)json_num_f64(prf);
    }
    if (c->partial_rotary_factor <= 0.0f || c->partial_rotary_factor > 1.0f) {
        c->partial_rotary_factor = 1.0f;
    }
    c->rms_norm_eps = 1e-6f;
    json_value *lt = json_obj_get(text, "layer_types");
    if (lt && lt->type == JSON_ARR) {
        c->n_layers = 0;
        for (size_t i = 0; i < lt->u.arr.n && i < QMODEL_MAX_LAYERS; i++) {
            json_value *v = lt->u.arr.items[i];
            if (v->type == JSON_STR && strcmp(v->u.str.s, "full_attention") == 0)
                c->layer_types[c->n_layers++] = 1;
            else
                c->layer_types[c->n_layers++] = 0;
        }
    } else {
        for (int i = 0; i < c->num_layers; i++) {
            c->layer_types[i] = ((i + 1) % c->full_attention_interval == 0) ? 1 : 0;
        }
        c->n_layers = c->num_layers;
    }
    json_value *ple_ids = json_obj_get(text, "ple_layer_ids");
    if (ple_ids && ple_ids->type == JSON_ARR && ple_ids->u.arr.n > 0) {
        c->ple_layer = (int)json_num_i64(ple_ids->u.arr.items[0]) - 1;
    } else {
        c->ple_layer = 0;
    }
    json_value *quant = json_obj_get(root, "quantization");
    c->group_size = quant ? (int)json_num_i64(json_obj_get(quant, "group_size")) : 64;
    c->bits = quant ? (int)json_num_i64(json_obj_get(quant, "bits")) : 4;
    c->ple_group_size = c->group_size;
    if (quant) {
        char pname[512];
        snprintf(pname, sizeof(pname),
                 "model.layers.%d.ple.ple_embedding.ngram_embedding.shard_0", c->ple_layer);
        json_value *pq = json_obj_get(quant, pname);
        if (pq && pq->type == JSON_OBJ) {
            c->ple_group_size = (int)json_num_i64(json_obj_get(pq, "group_size"));
            if (c->ple_group_size <= 0) c->ple_group_size = 32;
        }
    }
    json_free(root);
    if (c->hidden_size < 1 || c->num_layers < 1 || c->vocab_size < 1) {
        err_set(err, "config.json: missing required fields");
        return -1;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// weights

typedef struct {
    char name[160];
    st_tensor *t;
    int is_q4;
    const uint16_t *bf16;
    const uint32_t *q;
    float *scales, *biases;
    int64_t rows, cols;
} mweight;

typedef struct {
    mweight **items; // stable element pointers; weights are handed out as
                     // mweight * and must not move after mw_find
    size_t n, cap;
} mwset;

static mweight *mw_add(mwset *s, const char *name) {
    if (s->n == s->cap) {
        s->cap = s->cap ? s->cap * 2 : 64;
        s->items = xrealloc(s->items, s->cap * sizeof(mweight *));
    }
    mweight *w = xcalloc(1, sizeof(mweight));
    s->items[s->n++] = w;
    snprintf(w->name, sizeof(w->name), "%s", name);
    return w;
}

static mweight *mw_find(mwset *s, const char *name) {
    for (size_t i = 0; i < s->n; i++) {
        if (strcmp(s->items[i]->name, name) == 0) return s->items[i];
    }
    return NULL;
}

// linear layer dispatch: q4 weights use the packed gemm, bf16 use bnns
static void linear_forward(mweight *w, int M, int N, int K, const float *A,
                           float *C, int group_size) {
    if (w->is_q4) {
        K = (int)w->cols * 8; // packed q4: shape[1] counts u32 words
        gemm_q4(M, N, K, A, w->q, w->scales, w->biases, group_size, C);
    } else {
        gemm_bf16(M, N, K, A, w->bf16, C);
    }
}

// quantized checkpoints keep scales/biases beside the weight without the
// ".weight" suffix ("<base>.weight" -> "<base>.scales")
static void side_name(char *out, size_t cap, const char *weight_name,
                      const char *suffix) {
    size_t n = strlen(weight_name);
    if (n > 7 && strcmp(weight_name + n - 7, ".weight") == 0) n -= 7;
    snprintf(out, cap, "%.*s.%s", (int)n, weight_name, suffix);
}

// load a tensor into a mweight (q4 if scales exist, else bf16). scales and
// biases are converted to fp32.
static int mw_load(mwset *s, st_index *ix, const char *name, err_t *err) {
    if (mw_find(s, name)) return 0;
    st_tensor *t = st_find(ix, name);
    if (!t) {
        err_set(err, "missing tensor %s", name);
        return -1;
    }
    if (t->ndim < 2) {
        err_set(err, "unexpected shape for %s", name);
        return -1;
    }
    mweight *w = mw_add(s, name);
    w->t = t;
    w->rows = t->shape[0];
    w->cols = t->shape[1];
    char sn[512], bn[512];
    side_name(sn, sizeof(sn), name, "scales");
    side_name(bn, sizeof(bn), name, "biases");
    st_tensor *st_scales = st_find(ix, sn);
    st_tensor *st_biases = st_find(ix, bn);
    if (st_scales) {
        w->is_q4 = 1;
        if (t->dtype != ST_U32) {
            err_set(err, "quantized tensor %s must be U32", name);
            return -1;
        }
        size_t nq = (size_t)t->nbytes / 4;
        w->q = xmalloc(t->nbytes);
        if (st_read_tensor(ix, t, (void *)w->q, err) != 0) return -1;
        size_t ngroups = (size_t)st_scales->nbytes / 2;
        w->scales = xmalloc(ngroups * sizeof(float));
        w->biases = xmalloc(ngroups * sizeof(float));
        uint16_t *raws = xmalloc(st_scales->nbytes);
        uint16_t *rawb = xmalloc(st_biases ? st_biases->nbytes : 1);
        if (st_read_tensor(ix, st_scales, raws, err) != 0) return -1;
        if (st_biases) {
            if (st_read_tensor(ix, st_biases, rawb, err) != 0) return -1;
        } else {
            for (size_t i = 0; i < ngroups; i++) rawb[i] = 0;
        }
        for (size_t i = 0; i < ngroups; i++) {
            w->scales[i] = bf16_to_f32(raws[i]);
            w->biases[i] = bf16_to_f32(rawb[i]);
        }
        free(raws);
        free(rawb);
        (void)nq;
    } else {
        w->is_q4 = 0;
        if (t->dtype != ST_BF16) {
            err_set(err, "dense tensor %s must be BF16 (got dtype %d)", name, t->dtype);
            return -1;
        }
        w->bf16 = xmalloc(t->nbytes);
        if (st_read_tensor(ix, t, (void *)w->bf16, err) != 0) return -1;
    }
    return 0;
}

// load a small bf16 tensor as fp32 vector
static int mw_load_f32(const float **out, size_t *n, st_index *ix, const char *name,
                       err_t *err) {
    st_tensor *t = st_find(ix, name);
    if (!t) {
        err_set(err, "missing tensor %s", name);
        return -1;
    }
    size_t cnt = (size_t)(t->nbytes / 2);
    uint16_t *raw = xmalloc(t->nbytes);
    if (st_read_tensor(ix, t, raw, err) != 0) {
        free(raw);
        return -1;
    }
    float *outv = xmalloc(cnt * sizeof(float));
    for (size_t i = 0; i < cnt; i++) outv[i] = bf16_to_f32(raw[i]);
    free(raw);
    *out = outv;
    *n = cnt;
    return 0;
}

static int mw_load_i64(int64_t **out, size_t *n, st_index *ix, const char *name,
                       err_t *err) {
    st_tensor *t = st_find(ix, name);
    if (!t) {
        err_set(err, "missing tensor %s", name);
        return -1;
    }
    size_t cnt = (size_t)(t->nbytes / 8);
    int64_t *outv = xmalloc(cnt * sizeof(int64_t));
    if (st_read_tensor(ix, t, outv, err) != 0) {
        free(outv);
        return -1;
    }
    *out = outv;
    *n = cnt;
    return 0;
}

// ---------------------------------------------------------------------------
// model

// an expert stays packed: gate, up and down, each as q4 words, scales, biases
typedef struct {
    st_tensor *parts[9];
    size_t offset[10];
    int bf16;
} expert_layout;

typedef struct {
    mweight *w;
    int is_full;
    int is_ple;
    // attention
    mweight *q_proj, *k_proj, *v_proj, *o_proj;
    const float *q_norm, *k_norm;
    mweight *idx_qk;
    const float *idx_q_norm, *idx_k_norm;
    // linear attention
    mweight *in_qkv, *in_z, *in_a, *in_b, *out_proj, *conv1d;
    const float *lin_norm;
    const float *a_log, *dt_bias;
    // moe
    mweight *gate, *sh_g, *sh_u, *sh_d, *sh_gate;
    // hyper connections
    const float *ah_norm, *mh_norm;
    mweight *ah_down, *ah_up, *ah_inject, *mh_down, *mh_up, *mh_inject;
    // ple
    mweight *ple_key, *ple_val, *ple_conv1d;
    const float *ple_norm_key, *ple_norm_query, *ple_norm_conv;
    // caches
    float *k_cache, *v_cache, *idx_keys, *idx_blocks;
    int kv_len, kv_cap;
    float *conv_state, *rec_state, *ple_state;
    expert_layout experts;
    int64_t prev_ctx[2];
    int has_prev;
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
    mwset mw;
    mweight *embed, *lm_head;
    const float *mix_norm;
    mweight *mix_down, *mix_up;
    int64_t *ng_mult, *ng_offsets, *ng_sizes;
    size_t ng_nheads;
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
    uint64_t expert_budget, ple_budget;
    int64_t ple_rows_per_shard;
    qstats stats;
    tokenizer *tok;
};

static void qlayer_free(qlayer *l) {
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
    free(m->ng_mult);
    free(m->ng_offsets);
    free(m->ng_sizes);
    for (size_t i = 0; i < m->mw.n; i++) {
        free((void *)m->mw.items[i]->bf16);
        free((void *)m->mw.items[i]->q);
        free(m->mw.items[i]->scales);
        free(m->mw.items[i]->biases);
        free(m->mw.items[i]);
    }
    free(m->mw.items);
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
    for (int i = 0; i < m->n_layers; i++) {
        qlayer *l = &m->layers[i];
        l->kv_len = 0;
        l->has_prev = 0;
        l->prev_ctx[0] = m->cfg.eos_token_id;
        l->prev_ctx[1] = m->cfg.eos_token_id;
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
    int64_t rows_per_shard;
    uint64_t total_ple_rows;
} stores;

// dequantize nrows already-read raw rows of a q4 tensor into fp32
// (nrows x cols). group_size applies to the q4 path.
static int dequant_raw(st_tensor *t, st_tensor *st_scales, st_tensor *st_biases,
                       const uint8_t *rawq, const uint8_t *raws,
                       const uint8_t *rawb, size_t nrows, float *out,
                       int group_size) {
    // 2d tensors are [rows, cols]; 3d tensors (expert blocks) are
    // [rows, sub, cols] and one row dequantizes to sub * cols values
    int64_t sub = t->ndim == 3 ? t->shape[1] : 1;
    int64_t cols = t->shape[1] * (t->ndim == 3 ? t->shape[2] : 1);
    cols = cols * 8; // q4: stored cols = cols/8
    size_t row_bytes_q = (size_t)(t->nbytes / (uint64_t)t->shape[0]);
    size_t scale_size = st_scales->dtype == ST_BF16 ? 2 : 4;
    size_t row_bytes_s = (size_t)(st_scales->nbytes / (uint64_t)st_scales->shape[0]);
    size_t groups_per_row = row_bytes_s / scale_size / (size_t)sub;
    size_t vals_per_sub = (size_t)(cols / sub);
    for (size_t r = 0; r < nrows; r++) {
        const uint32_t *qrow = (const uint32_t *)(rawq + r * row_bytes_q);
        float scales[512], biases[512];
        float *sp = scales, *bp = biases;
        if (groups_per_row * (size_t)sub > 512) {
            sp = xmalloc(groups_per_row * (size_t)sub * sizeof(float));
            bp = xmalloc(groups_per_row * (size_t)sub * sizeof(float));
        }
        const uint16_t *srow = (const uint16_t *)(raws + r * row_bytes_s);
        const uint16_t *brow = (const uint16_t *)(rawb + r * row_bytes_s);
        if (scale_size == 2) {
            for (size_t g = 0; g < groups_per_row * (size_t)sub; g++) {
                sp[g] = bf16_to_f32(srow[g]);
                bp[g] = bf16_to_f32(brow[g]);
            }
        } else {
            memcpy(sp, raws + r * row_bytes_s,
                   groups_per_row * (size_t)sub * sizeof(float));
            memcpy(bp, rawb + r * row_bytes_s,
                   groups_per_row * (size_t)sub * sizeof(float));
        }
        for (int64_t s = 0; s < sub; s++) {
            kernel_dequant_q4_row(qrow + (size_t)s * (vals_per_sub / 8),
                                  sp + (size_t)s * groups_per_row,
                                  bp + (size_t)s * groups_per_row,
                                  vals_per_sub, group_size,
                                  out + r * (size_t)cols + (size_t)s * vals_per_sub);
        }
        if (sp != scales) {
            free(sp);
            free(bp);
        }
    }
    return 0;
}

// read rows of a q4 (or plain bf16) tensor and expand into fp32
// (nrows x cols). group_size applies to the q4 path.
static int read_dequant_rows(qmodel *m, mweight *w, const int64_t *rows,
                             size_t nrows, float *out, int group_size,
                             err_t *err) {
    if (nrows == 0) return 0;
    st_tensor *t = w->t;
    // 2d tensors are [rows, cols]; 3d tensors (expert blocks) are
    // [rows, sub, cols] and one row dequantizes to sub * cols values
    int64_t sub = t->ndim == 3 ? t->shape[1] : 1;
    int64_t cols = t->shape[1] * (t->ndim == 3 ? t->shape[2] : 1);
    char sn[512], bn[512];
    side_name(sn, sizeof(sn), t->name, "scales");
    side_name(bn, sizeof(bn), t->name, "biases");
    st_tensor *st_scales = st_find(&m->ix, sn);
    st_tensor *st_biases = st_find(&m->ix, bn);
    if (!st_scales) {
        // plain bf16 rows
        if (t->dtype != ST_BF16) {
            err_set(err, "tensor %s must be BF16 or quantized", t->name);
            return -1;
        }
        size_t row_bytes = (size_t)(t->nbytes / (uint64_t)t->shape[0]);
        uint8_t *raw = xmalloc(row_bytes * nrows);
        if (st_read_rows(&m->ix, t, rows, nrows, raw, err) != 0) {
            free(raw);
            return -1;
        }
        for (size_t r = 0; r < nrows; r++) {
            const uint16_t *rowp = (const uint16_t *)(raw + r * row_bytes);
            float *orow = out + r * (size_t)(sub * cols);
            for (int64_t i = 0; i < sub * cols; i++) orow[i] = bf16_to_f32(rowp[i]);
        }
        free(raw);
        return 0;
    }
    cols = cols * 8; // q4: stored cols = cols/8
    size_t row_bytes_q = (size_t)(t->nbytes / (uint64_t)t->shape[0]);
    size_t row_bytes_s = (size_t)(st_scales->nbytes / (uint64_t)st_scales->shape[0]);
    uint8_t *rawq = xmalloc(row_bytes_q * nrows);
    uint8_t *raws = xmalloc(row_bytes_s * nrows);
    uint8_t *rawb = xmalloc(row_bytes_s * nrows);
    if (st_read_rows(&m->ix, t, rows, nrows, rawq, err) != 0) goto fail;
    if (st_read_rows(&m->ix, st_scales, rows, nrows, raws, err) != 0) goto fail;
    if (st_biases) {
        if (st_read_rows(&m->ix, st_biases, rows, nrows, rawb, err) != 0) goto fail;
    } else {
        memset(rawb, 0, row_bytes_s * nrows);
    }
    int rc = dequant_raw(t, st_scales, st_biases, rawq, raws, rawb, nrows, out,
                         group_size);
    free(rawq);
    free(raws);
    free(rawb);
    return rc;
fail:
    free(rawq);
    free(raws);
    free(rawb);
    return -1;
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
    int first, d, inter, group_size;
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
        if (!t) {
            err_set(err, "missing expert tensor %s", name);
            return -1;
        }
        e->offset[i + 1] = e->offset[i] + (size_t)(t->nbytes / (uint64_t)t->shape[0]);
    }
    e->bf16 = e->parts[1]->dtype == ST_BF16;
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
    m->ix.rows_read += 9;
    m->stats.expert_loads++;
    m->stats.expert_bytes += layout->offset[9];
    return r;
}

static int expert_read_find(const qmodel *m, uint64_t key) {
    for (int i = 0; i < m->n_reads; i++)
        if (m->reads[i]->key == key) return i;
    return -1;
}

static void expert_read_ahead(qmodel *m, int layer, const int64_t *experts, int count) {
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
                   block + offset[2], b->layout->bf16, b->group_size, y);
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
    float *x = xmalloc((size_t)n * (d + 2 * inter) * sizeof(float));
    float *gate = x + (size_t)n * d, *up = gate + (size_t)n * inter;
    for (int i = 0; i < n; i++)
        memcpy(x + (size_t)i * d, b->x + (size_t)b->tokens[task->first + i] * d,
               (size_t)d * sizeof(float));
    expert_project(b, task->block, 0, n, inter, d, x, gate);
    expert_project(b, task->block, 1, n, inter, d, x, up);
    kernel_silu(gate, (size_t)n * inter, gate);
    kernel_mul(gate, up, (size_t)n * inter, gate);
    expert_project(b, task->block, 2, n, d, inter, gate, b->out + (size_t)(task->first - b->first) * d);
    free(x);
}

#define PLE_BATCH 1024

typedef struct {
    int64_t gid;
    size_t at;
} ple_want;

typedef struct {
    st_tensor *parts[3]; // weight, scales, biases; the last two may be absent
    int64_t row;
    uint8_t *raw[3];
    io_job jobs[3];
    size_t first, last; // span in the sorted want list
} ple_read;

static int compare_want(const void *left, const void *right) {
    const ple_want *a = left, *b = right;
    return (a->gid > b->gid) - (a->gid < b->gid);
}

static size_t tensor_row_bytes(const st_tensor *t) {
    return t ? (size_t)(t->nbytes / (uint64_t)t->shape[0]) : 0;
}

static int ple_read_start(qmodel *m, ple_read *r, err_t *err) {
    static const char *const kind[3] = {"weight", "scales", "biases"};
    char name[256];
    for (int j = 0; j < 3; j++) {
        snprintf(name, sizeof(name),
                 "model.layers.%d.ple.ple_embedding.ngram_embedding.shard_%lld.%s",
                 m->cfg.ple_layer, (long long)(r->row / m->ple_rows_per_shard), kind[j]);
        r->parts[j] = st_find(&m->ix, name);
        if (j == 0 && !r->parts[0]) {
            err_set(err, "missing PLE shard tensor %s", name);
            return -1;
        }
    }
    r->row %= m->ple_rows_per_shard;
    size_t side = tensor_row_bytes(r->parts[1]);
    r->raw[0] = xcalloc(1, tensor_row_bytes(r->parts[0]) + 2 * side);
    r->raw[1] = r->raw[0] + tensor_row_bytes(r->parts[0]);
    r->raw[2] = r->raw[1] + side;
    for (int j = 0; j < 3; j++) {
        if (r->parts[j] &&
            st_read_rows_async(&m->ix, r->parts[j], &r->row, 1, r->raw[j], &r->jobs[j]) != 0) {
            err_set(err, "PLE row %lld out of range", (long long)r->row);
            r->parts[j] = NULL;
            return -1;
        }
    }
    return 0;
}

static int ple_rows_load(qmodel *m, const int64_t *gids, size_t n, float *out,
                         err_t *err) {
    int nhead = (m->cfg.ngram_size - 1) * m->cfg.heads_per_ngram;
    size_t width = (size_t)(m->cfg.ple_embed_dim / nhead);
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
                int rc = r->parts[j] && r->jobs[j].out ? io_job_wait(&r->jobs[j]) : 0;
                if (rc && !status) {
                    err_set(err, "PLE row read failed: %s", strerror(rc));
                    status = -1;
                }
            }
            if (!status) {
                float *v = xmalloc(width * sizeof(float));
                if (r->parts[1]) {
                    dequant_raw(r->parts[0], r->parts[1], r->parts[2], r->raw[0], r->raw[1],
                                r->raw[2], 1, v, m->cfg.ple_group_size);
                } else {
                    for (size_t k = 0; k < width; k++)
                        v[k] = bf16_to_f32(((const uint16_t *)r->raw[0])[k]);
                }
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

// x: [n, hc*d] hyper state; returns mixed [n, d] and optionally inject [n, hc]
static void gated_residual(const float *x, const float *hc_norm,
                           mweight *down, mweight *up, mweight *inject,
                           int hc, int d, int lowrank, int n, float *mixed,
                           float *inject_out, float *scratch) {
    // normed = rmsnorm_grouped(x, hc_norm) over groups of d
    kernel_rmsnorm_grouped(x, hc_norm, (size_t)n * hc * d, (size_t)d, (size_t)n, 1e-6f, scratch);
    {
        const char *dd = getenv("QWEN_DUMP_DIR");
        if (dd) {
            static unsigned long call = 0;
            char path[1024];
            snprintf(path, sizeof(path), "%s/gr_x_%lu_n%zu.bin", dd, call, (size_t)n);
            FILE *f = fopen(path, "wb");
            if (f) {
                fwrite(x, sizeof(float), (size_t)n * hc * d, f);
                fclose(f);
            }
            snprintf(path, sizeof(path), "%s/gr_normed_%lu_n%zu.bin", dd, call++, (size_t)n);
            f = fopen(path, "wb");
            if (f) {
                fwrite(scratch, sizeof(float), (size_t)n * hc * d, f);
                fclose(f);
            }
        }
    }
    float *w = scratch + (size_t)n * hc * d; // [n, lowrank]
    float *tmp = w + (size_t)n * lowrank;    // [n, hc*d]
    // w = silu(down(normed) / hc)
    linear_forward(down, n, (int)down->rows, (int)down->cols, scratch, w, 64);
    kernel_scale(w, 1.0f / hc, (size_t)n * lowrank, w);
    kernel_silu(w, (size_t)n * lowrank, w);
    // w = sigmoid(up(w)) -> [n, hc, d]
    linear_forward(up, n, (int)up->rows, (int)up->cols, w, tmp, 64);
    kernel_sigmoid(tmp, (size_t)n * hc * d, tmp);
    {
        const char *dd = getenv("QWEN_DUMP_DIR");
        if (dd) {
            static unsigned long call = 0;
            char path[1024];
            snprintf(path, sizeof(path), "%s/gr_w_%lu_n%zu.bin", dd, call++, (size_t)n);
            FILE *f = fopen(path, "wb");
            if (f) {
                fwrite(tmp, sizeof(float), (size_t)n * hc * d, f);
                fclose(f);
            }
        }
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
        gemm_bf16(n, (int)inject->rows, (int)inject->cols, scratch, inject->bf16,
                  inject_out);
        kernel_scale(inject_out, 1.0f / hc, (size_t)n * hc, inject_out);
        kernel_sigmoid(inject_out, (size_t)n * hc, inject_out);
        kernel_scale(inject_out, 2.0f, (size_t)n * hc, inject_out);
    }
    
}

static void dump_floats(const char *name, int n, const float *x, size_t count) {
    const char *dir = getenv("QWEN_DUMP_DIR");
    if (!dir) return;
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s_n%d.bin", dir, name, n);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(x, sizeof(float), count, f);
    fclose(f);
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
    const key_span *spans = job->spans + t * job->max_spans;
    int count = job->span_counts[t];
    size_t total = 0;
    for (int s = 0; s < count; s++) total += (size_t)(spans[s].end - spans[s].start);
    float *weights = xmalloc(total * sizeof(float));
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
    free(weights);
    float *gate = job->q_gate + (i * 2 + 1) * dim;
    kernel_sigmoid(gate, dim, gate);
    kernel_mul(out, gate, dim, out);
}

// full attention with QSA indexer. x: [n, d]; out: [n, d]
static void attention_forward(qmodel *m, qlayer *l, const float *x, int n,
                              float *out, float *scratch) {
    qcfg *c = &m->cfg;
    int d = c->hidden_size;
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

    gemm_bf16(n, idx_out + ihd, d, x, l->idx_qk->bf16, qk);
    linear_forward(l->q_proj, n, h * hd * 2, d, x, q_gate, 64);
    linear_forward(l->k_proj, n, kvh * hd, d, x, k, 64);
    linear_forward(l->v_proj, n, kvh * hd, d, x, l->v_cache + (size_t)offset * kvh * hd, 64);
    dump_floats("attn_qraw", n, q_gate, (size_t)n * h * hd * 2);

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
    dump_floats("idx_keys", n, l->idx_keys, (size_t)total * ihd);
    dump_floats("attn_q", n, q, (size_t)n * h * hd);
    dump_floats("attn_k", n, k, (size_t)n * kvh * hd);

    int topk = c->indexer_budget / c->indexer_compress_ratio;
    int max_spans = blocks <= topk ? 1 : topk + 1;
    attn_job job = {.c = c, .l = l, .q = q, .idx_q = idx_q, .q_gate = q_gate, .out = attn_out,
                    .spans = xmalloc((size_t)n * max_spans * sizeof(key_span)),
                    .span_counts = xmalloc((size_t)n * sizeof(int)),
                    .offset = offset, .max_spans = max_spans};
    if (max_spans == 1) for (int t = 0; t < n; t++) attn_select(&job, (size_t)t);
    else dispatch_apply_f((size_t)n, DISPATCH_APPLY_AUTO, &job, attn_select);
    dispatch_apply_f((size_t)n * h, DISPATCH_APPLY_AUTO, &job, attn_head);
    free(job.spans);
    free(job.span_counts);
    linear_forward(l->o_proj, n, d, h * hd, attn_out, out, 64);
}

typedef struct {
    const qcfg *c;
    const qlayer *l;
    const float *q, *k, *v, *a, *b;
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
        kernel_delta_step(state, job->q + (t * hk + kh) * dk, job->k + (t * hk + kh) * dk,
                          job->v + (t * hv + h) * dv, decay, beta, dv, dk,
                          job->out + (t * hv + h) * dv);
    }
}

// gated deltanet. x: [n, d]; out: [n, d]
static void deltanet_forward(qmodel *m, qlayer *l, const float *x, int n,
                             float *out, float *scratch) {
    qcfg *c = &m->cfg;
    int d = c->hidden_size;
    int hk = c->linear_num_key_heads, hv = c->linear_num_value_heads;
    int dk = c->linear_key_head_dim, dv = c->linear_value_head_dim;
    int key_dim = hk * dk, value_dim = hv * dv;
    int conv_dim = key_dim * 2 + value_dim;
    int kconv = c->linear_conv_kernel_dim;
    float *mixed = scratch;                       // [n, conv_dim]
    float *z = mixed + (size_t)n * conv_dim;      // [n, value_dim]
    float *ab = z + (size_t)n * value_dim;        // [n, 2*hv]
    float *conv_in = ab + (size_t)n * 2 * hv;     // [(kconv-1)+n, conv_dim]
    float *conv_out = conv_in + (size_t)((kconv - 1) + n) * conv_dim; // [n, conv_dim]
    float *qkvbuf = conv_out + (size_t)n * conv_dim;                 // [n, conv_dim]
    float *a = ab, *b = ab + (size_t)n * hv;
    float *out_raw = qkvbuf + (size_t)n * conv_dim;                  // [n, hv*dv]
    float *g = out_raw + (size_t)n * hv * dv;                        // [n, hv]
    

    linear_forward(l->in_qkv, n, conv_dim, d, x, mixed, 64);
    
    linear_forward(l->in_z, n, value_dim, d, x, z, 64);
    
    gemm_bf16(n, hv, d, x, l->in_a->bf16, a);
    
    
    gemm_bf16(n, hv, d, x, l->in_b->bf16, b);
    
    memcpy(conv_in, l->conv_state, (size_t)(kconv - 1) * conv_dim * sizeof(float));
    memcpy(conv_in + (size_t)(kconv - 1) * conv_dim, mixed, (size_t)n * conv_dim * sizeof(float));
    
    memcpy(l->conv_state, conv_in + (size_t)n * conv_dim, (size_t)(kconv - 1) * conv_dim * sizeof(float));
    // conv1d depthwise over conv_in (kconv-1+n rows), take last n rows
    kernel_conv1d_depthwise(conv_in, (size_t)((kconv - 1) + n), (size_t)conv_dim,
                            l->conv1d->bf16, (size_t)kconv, 1, (size_t)(kconv - 1), conv_out);
    kernel_silu(conv_out, (size_t)n * conv_dim, conv_out);
    {
        const char *dd = getenv("QWEN_DUMP_DIR");
        if (dd) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/deltanet_conv_n%zu.bin", dd, (size_t)n);
            FILE *f = fopen(path, "wb");
            if (f) {
                fwrite(conv_out, sizeof(float), (size_t)n * conv_dim, f);
                fclose(f);
            }
        }
    }
    // split q/k/v
    
    // q/k/v are interleaved per token in the conv output [n, conv_dim]
    float *q = qkvbuf, *k = qkvbuf + (size_t)n * key_dim, *v = qkvbuf + (size_t)n * (key_dim * 2);
    for (int t = 0; t < n; t++) {
        const float *row = conv_out + (size_t)t * conv_dim;
        memcpy(q + (size_t)t * key_dim, row, (size_t)key_dim * sizeof(float));
        memcpy(k + (size_t)t * key_dim, row + key_dim, (size_t)key_dim * sizeof(float));
        memcpy(v + (size_t)t * value_dim, row + 2 * key_dim, (size_t)value_dim * sizeof(float));
    }
    
    // l2norm q/k and scale q
    float scale_q = 1.0f / sqrtf((float)dk);
    for (int t = 0; t < n; t++) {
        for (int hh = 0; hh < hk; hh++) {
            kernel_l2norm(q + ((size_t)t * hk + hh) * dk, (size_t)dk, 1e-6f, q + ((size_t)t * hk + hh) * dk);
            kernel_l2norm(k + ((size_t)t * hk + hh) * dk, (size_t)dk, 1e-6f, k + ((size_t)t * hk + hh) * dk);
            kernel_scale(q + ((size_t)t * hk + hh) * dk, scale_q, (size_t)dk, q + ((size_t)t * hk + hh) * dk);
        }
    }
    
    
    delta_job job = {.c = c, .l = l, .q = q, .k = k, .v = v, .a = a, .b = b, .out = out_raw, .n = n};
    dispatch_apply_f((size_t)hv, DISPATCH_APPLY_AUTO, &job, delta_head);

    // rmsnorm_gated + out_proj
    {
        const char *dd = getenv("QWEN_DUMP_DIR");
        if (dd) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/deltanet_rec_n%zu.bin", dd, (size_t)n);
            FILE *f = fopen(path, "wb");
            if (f) {
                fwrite(out_raw, sizeof(float), (size_t)n * hv * dv, f);
                fclose(f);
            }
        }
    }
    for (int t = 0; t < n; t++) {
        for (int h = 0; h < hv; h++) {
            float *orow = out_raw + ((size_t)t * hv + h) * dv;
            float *zrow = z + ((size_t)t * hv + h) * dv;
            kernel_rmsnorm(orow, l->lin_norm, (size_t)dv, 1e-6f, orow);
            kernel_sigmoid(zrow, (size_t)dv, zrow);
            kernel_mul(orow, zrow, (size_t)dv, orow);
        }
    }
    
    linear_forward(l->out_proj, n, d, value_dim, out_raw, out, 64);
    (void)g;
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
    int64_t expert;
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
    if (m->prefetch < 1 || layer >= c->n_layers) return;
    qlayer *l = &m->layers[layer];
    int step = (n - 1) / LOOKAHEAD_ROWS + 1, rows = (n - 1) / step + 1;
    float *state = xmalloc((size_t)rows * (d + 3 * hc_dim + c->hc_lowrank) * sizeof(float));
    float *mixed = state + (size_t)rows * hc_dim;
    for (int t = 0; t < rows; t++)
        memcpy(state + (size_t)t * hc_dim, h + (size_t)t * step * hc_dim, (size_t)hc_dim * sizeof(float));
    gated_residual(state, l->mh_norm, l->mh_down, l->mh_up, NULL, c->hc_count, d, c->hc_lowrank,
                   rows, mixed, NULL, mixed + (size_t)rows * d);
    gemm_bf16(rows, n_exp, d, mixed, l->gate->bf16, m->guess);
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
static int experts_forward(qmodel *m, int layer, const int64_t *ids, int count, const int *ends,
                           int first, int last, const int *tokens, const float *share,
                           const float *x, float *out, int rest, const float *h, int n,
                           err_t *err) {
    int d = m->cfg.hidden_size;
    expert_task tasks[EXPERT_BATCH];
    float *results = xmalloc((size_t)(last - first) * d * sizeof(float));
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
                          .inter = m->cfg.moe_intermediate_size, .group_size = m->cfg.group_size};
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
    free(results);
    return status;
}

// moe. x: [n, d]; h: [n, hc*d] state behind x; out: [n, d]
static int moe_forward(qmodel *m, qlayer *l, const float *x, const float *h, int n, float *out,
                       float *scratch, err_t *err) {
    qcfg *c = &m->cfg;
    int d = c->hidden_size;
    int topk = c->num_experts_per_tok;
    int n_exp = c->num_experts;
    int moe_inter = c->moe_intermediate_size;
    // per-call buffers come from the layer scratch (free after the gated
    // residual that ran just before us)
    int64_t *unique = (int64_t *)scratch;
    int *idx = (int *)(unique + (size_t)n * topk);
    int *tok_ids = idx + (size_t)n * topk;
    float *weights = (float *)(tok_ids + (size_t)n * topk);
    float *logits = weights + (size_t)n * topk;
    float *share = logits + (size_t)n * n_exp; // weight of each listed token
    float *sh = share + (size_t)n * topk;
    float *sh_out = sh + (size_t)n * moe_inter;
    int layer = (int)(l - m->layers);
    gemm_bf16(n, n_exp, d, x, l->gate->bf16, logits);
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
    int *start = xcalloc((size_t)n_exp + 1, sizeof(int));
    for (int i = 0; i < n * topk; i++) start[idx[i] + 1]++;
    int nunique = 0;
    for (int e = 0; e < n_exp; e++) {
        if (start[e + 1]) unique[nunique++] = e;
        start[e + 1] += start[e];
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
                                 share, x, out, nunique - from - count, h, n, err);
        first = last;
    }
    free(start);
    expert_reads_harvest(m, layer + 1);
    if (status) return -1;
    // shared expert
    {
        float *gatev = sh_out + (size_t)n * d;
        linear_forward(l->sh_g, n, moe_inter, d, x, sh, 64);
        linear_forward(l->sh_u, n, moe_inter, d, x, sh_out, 64);
        kernel_silu(sh, (size_t)n * moe_inter, sh);
        kernel_mul(sh, sh_out, (size_t)n * moe_inter, sh);
        linear_forward(l->sh_d, n, d, moe_inter, sh, sh_out, 64);
        gemm_bf16(n, 1, d, x, l->sh_gate->bf16, gatev);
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
static int ple_fetch_start(ple_fetch *f, qmodel *m, qlayer *l, const int64_t *tokens, size_t n,
                           err_t *err) {
    qcfg *c = &m->cfg;
    int ctx_len = c->ngram_size - 1, heads = ctx_len * c->heads_per_ngram;
    int64_t *hist = xmalloc((ctx_len + n) * sizeof(int64_t));
    for (int i = 0; i < ctx_len; i++) hist[i] = l->has_prev ? l->prev_ctx[i] : c->eos_token_id;
    memcpy(hist + ctx_len, tokens, n * sizeof(int64_t));
    memcpy(l->prev_ctx, hist + n, (size_t)ctx_len * sizeof(int64_t));
    l->has_prev = 1;
    ngram_geo g = {.ngram_size = c->ngram_size, .heads_per_ngram = c->heads_per_ngram,
                   .ngram_heads = heads, .vocab_size = c->vocab_size,
                   .eos_token_id = c->eos_token_id};
    memcpy(g.sizes, m->ng_sizes, (size_t)heads * sizeof(int64_t));
    memcpy(g.offsets, m->ng_offsets, (size_t)heads * sizeof(int64_t));
    memcpy(g.multipliers, m->ng_mult, (size_t)g.ngram_size * sizeof(int64_t));
    *f = (ple_fetch){.m = m, .count = n * heads};
    f->gids = xmalloc((ctx_len + n) * heads * sizeof(int64_t));
    ngram_indices(&g, hist, ctx_len + n, f->gids);
    memmove(f->gids, f->gids + (size_t)ctx_len * heads, f->count * sizeof(int64_t));
    free(hist);
    f->rows = xmalloc(n * c->ple_embed_dim * sizeof(float));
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
    if (f->status) *err = f->err;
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
    float *gated = query + (size_t)n * hc_dim;                 // [n, hc_dim]
    float *conv_in = gated + (size_t)n * hc_dim;               // [ple_state_len + n, hc_dim]
    {
        const char *dd = getenv("QWEN_DUMP_DIR");
        if (dd) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/ple_emb_n%zu.bin", dd, (size_t)n);
            FILE *f = fopen(path, "wb");
            if (f) {
                fwrite(emb, sizeof(float), (size_t)n * c->ple_embed_dim, f);
                fclose(f);
            }
        }
    }
    
    // key = norm_key(key_proj(emb)) [n, hc, d]
    // the projectors use the global group size; only the ngram embedding
    // shards are quantized at ple_group_size
    linear_forward(l->ple_key, n, hc_dim, c->ple_embed_dim, emb, key,
                   m->cfg.group_size);
    kernel_rmsnorm_grouped(key, l->ple_norm_key, (size_t)n * hc_dim, (size_t)d,
                           (size_t)n, 1e-6f, key);
    // value = value_proj(emb) [n, d]
    linear_forward(l->ple_val, n, d, c->ple_embed_dim, emb, value,
                   m->cfg.group_size);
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
        float *gated_normed = conv_in + (size_t)(state_len + n) * hc_dim +
                              (size_t)n * hc_dim; // past conv_out's full span
        kernel_rmsnorm_grouped(gated, l->ple_norm_conv, (size_t)n * hc_dim,
                               (size_t)d, (size_t)n, 1e-6f, gated_normed);
        memcpy(conv_in, l->ple_state, (size_t)state_len * hc_dim * sizeof(float));
        memcpy(conv_in + (size_t)state_len * hc_dim, gated_normed, (size_t)n * hc_dim * sizeof(float));
        memcpy(l->ple_state, conv_in + (size_t)n * hc_dim, (size_t)state_len * hc_dim * sizeof(float));
        float *conv_out = conv_in + (size_t)(state_len + n) * hc_dim;
        kernel_conv1d_depthwise(conv_in, (size_t)(state_len + n), (size_t)hc_dim,
                                l->ple_conv1d->bf16,
                                (size_t)c->ple_conv_kernel_size, (size_t)c->ngram_size,
                                (size_t)state_len, conv_out);
        kernel_silu(conv_out, (size_t)n * hc_dim, conv_out);
        
        for (size_t i = 0; i < (size_t)n * hc_dim; i++) h[i] += gated[i] + conv_out[i];
    }
}

// ---------------------------------------------------------------------------
// forward

int model_forward(qmodel *m, const int64_t *tokens, size_t n, int decode,
                  size_t keep, float *logits, err_t *err) {
    qcfg *c = &m->cfg;
    if (n < 1) {
        err_set(err, "model_forward: empty input");
        return -1;
    }
    if (keep > n) keep = n;
    if (decode && n != 1) {
        err_set(err, "model_forward: decode expects one token");
        return -1;
    }
    static const char *dump_dir = NULL;
    if (!dump_dir) dump_dir = getenv("QWEN_DUMP_DIR");
    int d = c->hidden_size;
    int hc = c->hc_count;
    int hc_dim = hc * d;
    double t0 = now_s();
    // scratch sizing: attention path needs the most
    size_t max_fn_scratch = 0; // per-layer function scratch (attention/deltanet/ple/gr)
    {
        // attention
        size_t need = (size_t)n * ((2 * c->indexer_n_heads + 1) * c->indexer_head_dim +
                                   5 * c->num_attn_heads * c->head_dim);
        if (need > max_fn_scratch) max_fn_scratch = need;
        // deltanet
        int conv_dim = 2 * c->linear_num_key_heads * c->linear_key_head_dim +
                       c->linear_num_value_heads * c->linear_value_head_dim;
        need = (size_t)n * (3 * conv_dim + c->linear_num_value_heads * c->linear_value_head_dim +
                            3 * c->linear_num_value_heads) +
               (size_t)(c->linear_conv_kernel_dim - 1) * conv_dim +
               (size_t)n * d;
        if (need > max_fn_scratch) max_fn_scratch = need;
        // ple
        int state_len = (c->ple_conv_kernel_size - 1) * c->ngram_size;
        need = (size_t)n * c->ple_embed_dim + (size_t)n * hc_dim * 3 + (size_t)n * d +
               (size_t)(state_len + 3 * n) * hc_dim;
        if (need > max_fn_scratch) max_fn_scratch = need;
        // gated residual: normed + w + tmp + inject
        need = (size_t)n * hc_dim + (size_t)n * c->hc_lowrank + (size_t)n * hc_dim +
               (size_t)n * hc + (size_t)n * d;
        if (need > max_fn_scratch) max_fn_scratch = need;
        // moe: unique/idx/tok_ids/weights + router logits + expert workspace
        need = (size_t)n * (size_t)(4 * c->num_experts_per_tok + c->num_experts +
                                    3 * d + 3 * c->moe_intermediate_size) + 2;
        if (need > max_fn_scratch) max_fn_scratch = need;
    }
    size_t scratch_bytes = (size_t)n * hc_dim * 2 + max_fn_scratch + (size_t)n * 1024;
    float *scratch = xmalloc(scratch_bytes * sizeof(float));
    int status = -1;
    ple_fetch fetch = {0};
    // embed: gather + dequant
    float *h = scratch; // [n, hc_dim]
    float *h2 = h + (size_t)n * hc_dim;
    {
        // rows of embed for each token
        int64_t *rows = xmalloc(n * sizeof(int64_t));
        for (size_t i = 0; i < n; i++) {
            if (tokens[i] < 0 || tokens[i] >= c->vocab_size) {
                err_set(err, "token %lld out of range", (long long)tokens[i]);
                free(rows);
                free(scratch);
                return -1;
            }
            rows[i] = tokens[i];
        }
        float *emb = xmalloc((size_t)n * d * sizeof(float));
        if (read_dequant_rows(m, m->embed, rows, n, emb, m->cfg.group_size, err) != 0) {
            free(rows);
            free(emb);
            free(scratch);
            return -1;
        }
        free(rows);
        // tile hc times
        for (size_t t = 0; t < n; t++) {
            for (int hh = 0; hh < hc; hh++) {
                memcpy(h + ((size_t)t * hc + hh) * d, emb + (size_t)t * d, (size_t)d * sizeof(float));
            }
        }
        free(emb);
    }
    if (dump_dir) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/embed_n%zu.bin", dump_dir, n);
        FILE *f = fopen(path, "wb");
        if (f) {
            fwrite(h, sizeof(float), (size_t)n * hc_dim, f);
            fclose(f);
        }
    }
    // per layer
    
    if (ple_fetch_start(&fetch, m, &m->layers[c->ple_layer], tokens, n, err) != 0) goto out;
    float *fn_scratch = h2 + (size_t)n * hc_dim;
    for (int i = 0; i < c->n_layers; i++) {
        qlayer *l = &m->layers[i];
        // ple first
        if (i == c->ple_layer) {
            if (ple_fetch_wait(&fetch, err) != 0) goto out;
            ple_forward(m, l, h, fetch.rows, (int)n, fn_scratch);
        }
        // attention / deltanet with hyper connections
        float *mixed = h2;               // [n, d]
        float *x = mixed + (size_t)n * d; // [n, d]
        float *inject = x + (size_t)n * d; // [n, hc]
        float *attn_out = inject + (size_t)n * hc; // [n, d]
        gated_residual(h, l->ah_norm, l->ah_down, l->ah_up, l->ah_inject, hc, d,
                       c->hc_lowrank, (int)n, mixed, inject, fn_scratch);
        if (dump_dir) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/mixed_%02d_n%zu.bin", dump_dir, i, n);
            FILE *f = fopen(path, "wb");
            if (f) {
                fwrite(mixed, sizeof(float), (size_t)n * d, f);
                fclose(f);
            }
        }
        
        if (c->layer_types[i] == 1) {
            attention_forward(m, l, mixed, (int)n, attn_out, fn_scratch);
        } else {
            
            deltanet_forward(m, l, mixed, (int)n, attn_out, fn_scratch);
        }
        if (dump_dir) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/attn_%02d_n%zu.bin", dump_dir, i, n);
            FILE *f = fopen(path, "wb");
            if (f) {
                fwrite(attn_out, sizeof(float), (size_t)n * d, f);
                fclose(f);
            }
        }
        
        // h = hyper + attn_out * inject
        for (int t = 0; t < (int)n; t++) {
            for (int hh = 0; hh < hc; hh++) {
                float inj = inject[(size_t)t * hc + hh];
                for (int j = 0; j < d; j++) {
                    h[((size_t)t * hc + hh) * d + j] += inj * attn_out[(size_t)t * d + j];
                }
            }
        }
        // moe with hyper connections
        
        gated_residual(h, l->mh_norm, l->mh_down, l->mh_up, l->mh_inject, hc, d,
                       c->hc_lowrank, (int)n, mixed, inject, fn_scratch);
        if (moe_forward(m, l, mixed, h, (int)n, attn_out, fn_scratch, err) != 0) goto out;
        if (dump_dir) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/moe_%02d_n%zu.bin", dump_dir, i, n);
            FILE *f = fopen(path, "wb");
            if (f) {
                fwrite(attn_out, sizeof(float), (size_t)n * d, f);
                fclose(f);
            }
        }
        
        
        for (int t = 0; t < (int)n; t++) {
            for (int hh = 0; hh < hc; hh++) {
                float inj = inject[(size_t)t * hc + hh];
                for (int j = 0; j < d; j++) {
                    h[((size_t)t * hc + hh) * d + j] += inj * attn_out[(size_t)t * d + j];
                }
            }
        }
        if (dump_dir) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/layer_%02d_n%zu.bin", dump_dir, i, n);
            FILE *f = fopen(path, "wb");
            if (f) {
                fwrite(h, sizeof(float), (size_t)n * hc_dim, f);
                fclose(f);
            }
        }
    }
    // final mixer (no inject)
    gated_residual(h + (n - keep) * hc_dim, m->mix_norm, m->mix_down, m->mix_up, NULL, hc, d,
                   c->hc_lowrank, (int)keep, h2, NULL, fn_scratch);
    if (dump_dir) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/layer_final_n%zu.bin", dump_dir, n);
        FILE *f = fopen(path, "wb");
        if (f) {
            fwrite(h2, sizeof(float), keep * d, f);
            fclose(f);
        }
    }
    // lm_head
    linear_forward(m->lm_head, (int)keep, (int)c->vocab_size, d, h2, logits, 64);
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

qmodel *model_load(const char *dir, int io_workers, uint64_t expert_budget,
                   uint64_t ple_budget, err_t *err) {
    qmodel *m = xcalloc(1, sizeof(qmodel));
    m->expert_budget = expert_budget;
    m->ple_budget = ple_budget;
    if (load_cfg(&m->cfg, dir, err) != 0) goto fail;
    qcfg *c = &m->cfg;
    if (st_index_open(&m->ix, dir, io_workers, err) != 0) goto fail;
    // ngram tensors
    {
        char nm[512];
        snprintf(nm, sizeof(nm), "model.layers.%d.ple.ple_embedding.layer_multipliers", c->ple_layer);
        if (mw_load_i64(&m->ng_mult, &m->ng_nheads, &m->ix, nm, err) != 0) goto fail;
        snprintf(nm, sizeof(nm), "model.layers.%d.ple.ple_embedding.ngram_heads_offsets", c->ple_layer);
        if (mw_load_i64(&m->ng_offsets, &m->ng_nheads, &m->ix, nm, err) != 0) goto fail;
        snprintf(nm, sizeof(nm), "model.layers.%d.ple.ple_embedding.ngram_heads_vocab_sizes", c->ple_layer);
        if (mw_load_i64(&m->ng_sizes, &m->ng_nheads, &m->ix, nm, err) != 0) goto fail;
        int64_t total = m->ng_offsets[m->ng_nheads - 1] + m->ng_sizes[m->ng_nheads - 1];
        (void)total;
        // the shard shape is the authority; total/split rounds down and
        // silently misroutes every gid after the first shard
        {
            char pname[512];
            snprintf(pname, sizeof(pname),
                     "model.layers.%d.ple.ple_embedding.ngram_embedding.shard_0.weight",
                     c->ple_layer);
            st_tensor *shard0 = st_find(&m->ix, pname);
            if (!shard0 || shard0->shape[0] < 1) {
                err_set(err, "missing PLE shard_0 tensor");
                goto fail;
            }
            m->ple_rows_per_shard = shard0->shape[0];
        }
        if (m->ple_rows_per_shard < 1) {
            err_set(err, "invalid PLE table geometry");
            goto fail;
        }
    }
    cache_init(&m->expert_cache, expert_budget, CACHE_POLICY_SCORE, 0);
    cache_init(&m->ple_cache, ple_budget, CACHE_POLICY_LRU, 0);
    m->expert_cache.free_value = free;
    m->prefetch = 6;
    m->guess = xmalloc((size_t)LOOKAHEAD_ROWS * c->num_experts * sizeof(float));
    m->guess_layer = -1;
    m->guess_bias = xcalloc((size_t)c->n_layers * c->num_experts, sizeof(float));
    m->guess_seen = xcalloc((size_t)c->n_layers, sizeof(int64_t));
    m->route_clock = xcalloc((size_t)c->n_layers, sizeof(double));
    m->expert_heat = xmalloc((size_t)c->n_layers * c->num_experts * sizeof(double));
    for (size_t i = 0; i < (size_t)c->n_layers * c->num_experts; i++) m->expert_heat[i] = -INFINITY;
    m->ple_cache.free_value = free;
    // dense weights
    {
        char nm[512];
        if (mw_load(&m->mw, &m->ix, "model.embed_tokens.weight", err) != 0) goto fail;
        if (mw_load(&m->mw, &m->ix, "lm_head.weight", err) != 0) goto fail;
        m->embed = mw_find(&m->mw, "model.embed_tokens.weight");
        m->lm_head = mw_find(&m->mw, "lm_head.weight");
        snprintf(nm, sizeof(nm), "model.hyper_connection_mixer.hc_norm.weight");
        if (mw_load_f32(&m->mix_norm, &(size_t){0}, &m->ix, nm, err) != 0) goto fail;
        snprintf(nm, sizeof(nm), "model.hyper_connection_mixer.input_mix_weight_down.weight");
        if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
        snprintf(nm, sizeof(nm), "model.hyper_connection_mixer.input_mix_weight_up.weight");
        if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
        m->mix_down = mw_find(&m->mw, "model.hyper_connection_mixer.input_mix_weight_down.weight");
        m->mix_up = mw_find(&m->mw, "model.hyper_connection_mixer.input_mix_weight_up.weight");
    }
    m->n_layers = c->n_layers;
    for (int i = 0; i < c->n_layers; i++) {
        qlayer *l = &m->layers[i];
        l->is_full = c->layer_types[i];
        l->is_ple = (i == c->ple_layer);
        char nm[512];
        if (l->is_full) {
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_proj.weight", i);
            if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_proj.weight", i);
            if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.v_proj.weight", i);
            if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.o_proj.weight", i);
            if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_norm.weight", i);
            if (mw_load_f32(&l->q_norm, &(size_t){0}, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_norm.weight", i);
            if (mw_load_f32(&l->k_norm, &(size_t){0}, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.indexer.index_qk_proj.weight", i);
            if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.indexer.q_layernorm.weight", i);
            if (mw_load_f32(&l->idx_q_norm, &(size_t){0}, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.indexer.k_layernorm.weight", i);
            if (mw_load_f32(&l->idx_k_norm, &(size_t){0}, &m->ix, nm, err) != 0) goto fail;
            char qn[256];
            snprintf(qn, sizeof(qn), "model.layers.%d.self_attn.q_proj.weight", i);
            l->q_proj = mw_find(&m->mw, qn);
            snprintf(qn, sizeof(qn), "model.layers.%d.self_attn.k_proj.weight", i);
            l->k_proj = mw_find(&m->mw, qn);
            snprintf(qn, sizeof(qn), "model.layers.%d.self_attn.v_proj.weight", i);
            l->v_proj = mw_find(&m->mw, qn);
            snprintf(qn, sizeof(qn), "model.layers.%d.self_attn.o_proj.weight", i);
            l->o_proj = mw_find(&m->mw, qn);
            snprintf(qn, sizeof(qn), "model.layers.%d.self_attn.indexer.index_qk_proj.weight", i);
            l->idx_qk = mw_find(&m->mw, qn);
        } else {
            snprintf(nm, sizeof(nm), "model.layers.%d.linear_attn.in_proj_qkv.weight", i);
            if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.linear_attn.in_proj_z.weight", i);
            if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.linear_attn.in_proj_a.weight", i);
            if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.linear_attn.in_proj_b.weight", i);
            if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.linear_attn.out_proj.weight", i);
            if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.linear_attn.conv1d.weight", i);
            if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.linear_attn.norm.weight", i);
            if (mw_load_f32(&l->lin_norm, &(size_t){0}, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.linear_attn.A_log", i);
            if (mw_load_f32(&l->a_log, &(size_t){0}, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.linear_attn.dt_bias", i);
            if (mw_load_f32(&l->dt_bias, &(size_t){0}, &m->ix, nm, err) != 0) goto fail;
            char qn[256];
            snprintf(qn, sizeof(qn), "model.layers.%d.linear_attn.in_proj_qkv.weight", i);
            l->in_qkv = mw_find(&m->mw, qn);
            snprintf(qn, sizeof(qn), "model.layers.%d.linear_attn.in_proj_z.weight", i);
            l->in_z = mw_find(&m->mw, qn);
            snprintf(qn, sizeof(qn), "model.layers.%d.linear_attn.in_proj_a.weight", i);
            l->in_a = mw_find(&m->mw, qn);
            snprintf(qn, sizeof(qn), "model.layers.%d.linear_attn.in_proj_b.weight", i);
            l->in_b = mw_find(&m->mw, qn);
            snprintf(qn, sizeof(qn), "model.layers.%d.linear_attn.out_proj.weight", i);
            l->out_proj = mw_find(&m->mw, qn);
            snprintf(qn, sizeof(qn), "model.layers.%d.linear_attn.conv1d.weight", i);
            l->conv1d = mw_find(&m->mw, qn);
            int conv_dim = 2 * c->linear_num_key_heads * c->linear_key_head_dim +
                           c->linear_num_value_heads * c->linear_value_head_dim;
            l->conv_state = xcalloc((size_t)(c->linear_conv_kernel_dim - 1) * conv_dim, sizeof(float));
            l->rec_state = xcalloc((size_t)c->linear_num_value_heads * c->linear_value_head_dim * c->linear_key_head_dim, sizeof(float));
        }
        // moe
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.gate.weight", i);
        if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.shared_expert.gate_proj.weight", i);
        if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.shared_expert.up_proj.weight", i);
        if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.shared_expert.down_proj.weight", i);
        if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.shared_expert_gate.weight", i);
        if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
        char qn[256];
        snprintf(qn, sizeof(qn), "model.layers.%d.mlp.gate.weight", i);
        l->gate = mw_find(&m->mw, qn);
        snprintf(qn, sizeof(qn), "model.layers.%d.mlp.shared_expert.gate_proj.weight", i);
        l->sh_g = mw_find(&m->mw, qn);
        snprintf(qn, sizeof(qn), "model.layers.%d.mlp.shared_expert.up_proj.weight", i);
        l->sh_u = mw_find(&m->mw, qn);
        snprintf(qn, sizeof(qn), "model.layers.%d.mlp.shared_expert.down_proj.weight", i);
        l->sh_d = mw_find(&m->mw, qn);
        snprintf(qn, sizeof(qn), "model.layers.%d.mlp.shared_expert_gate.weight", i);
        l->sh_gate = mw_find(&m->mw, qn);
        if (expert_layout_init(m, i, &l->experts, err) != 0) goto fail;
        // hyper connections
        snprintf(nm, sizeof(nm), "model.layers.%d.attn_hyper_connection.hc_norm.weight", i);
        if (mw_load_f32(&l->ah_norm, &(size_t){0}, &m->ix, nm, err) != 0) goto fail;
        {
            const char *dd = getenv("QWEN_DUMP_DIR");
            if (dd) {
                char path[1024];
                snprintf(path, sizeof(path), "%s/w_ah_norm_%d.bin", dd, i);
                FILE *f = fopen(path, "wb");
                if (f) {
                    fwrite(l->ah_norm, sizeof(float), (size_t)128, f);
                    fclose(f);
                }
            }
        }
        snprintf(nm, sizeof(nm), "model.layers.%d.attn_hyper_connection.input_mix_weight_down.weight", i);
        if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
        snprintf(nm, sizeof(nm), "model.layers.%d.attn_hyper_connection.input_mix_weight_up.weight", i);
        if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
        snprintf(nm, sizeof(nm), "model.layers.%d.attn_hyper_connection.block_inject_weight.weight", i);
        if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp_hyper_connection.hc_norm.weight", i);
        if (mw_load_f32(&l->mh_norm, &(size_t){0}, &m->ix, nm, err) != 0) goto fail;
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp_hyper_connection.input_mix_weight_down.weight", i);
        if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp_hyper_connection.input_mix_weight_up.weight", i);
        if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp_hyper_connection.block_inject_weight.weight", i);
        if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
        snprintf(qn, sizeof(qn), "model.layers.%d.attn_hyper_connection.input_mix_weight_down.weight", i);
        l->ah_down = mw_find(&m->mw, qn);
        snprintf(qn, sizeof(qn), "model.layers.%d.attn_hyper_connection.input_mix_weight_up.weight", i);
        l->ah_up = mw_find(&m->mw, qn);
        snprintf(qn, sizeof(qn), "model.layers.%d.attn_hyper_connection.block_inject_weight.weight", i);
        l->ah_inject = mw_find(&m->mw, qn);
        snprintf(qn, sizeof(qn), "model.layers.%d.mlp_hyper_connection.input_mix_weight_down.weight", i);
        l->mh_down = mw_find(&m->mw, qn);
        snprintf(qn, sizeof(qn), "model.layers.%d.mlp_hyper_connection.input_mix_weight_up.weight", i);
        l->mh_up = mw_find(&m->mw, qn);
        snprintf(qn, sizeof(qn), "model.layers.%d.mlp_hyper_connection.block_inject_weight.weight", i);
        l->mh_inject = mw_find(&m->mw, qn);
        // ple
        if (l->is_ple) {
            snprintf(nm, sizeof(nm), "model.layers.%d.ple.key_proj.weight", i);
            if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.ple.value_proj.weight", i);
            if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.ple.conv1d.weight", i);
            if (mw_load(&m->mw, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.ple.norm_key.weight", i);
            if (mw_load_f32(&l->ple_norm_key, &(size_t){0}, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.ple.norm_query.weight", i);
            if (mw_load_f32(&l->ple_norm_query, &(size_t){0}, &m->ix, nm, err) != 0) goto fail;
            snprintf(nm, sizeof(nm), "model.layers.%d.ple.norm_conv.weight", i);
            if (mw_load_f32(&l->ple_norm_conv, &(size_t){0}, &m->ix, nm, err) != 0) goto fail;
            snprintf(qn, sizeof(qn), "model.layers.%d.ple.key_proj.weight", i);
            l->ple_key = mw_find(&m->mw, qn);
            snprintf(qn, sizeof(qn), "model.layers.%d.ple.value_proj.weight", i);
            l->ple_val = mw_find(&m->mw, qn);
            snprintf(qn, sizeof(qn), "model.layers.%d.ple.conv1d.weight", i);
            l->ple_conv1d = mw_find(&m->mw, qn);
            int state_len = (c->ple_conv_kernel_size - 1) * c->ngram_size;
            l->ple_state = xcalloc((size_t)state_len * c->hc_count * c->hidden_size, sizeof(float));
        }
    }
    // cross-check ngram geometry against recomputation
    {
        ngram_geo g;
        memset(&g, 0, sizeof(g));
        g.ngram_size = c->ngram_size;
        g.heads_per_ngram = c->heads_per_ngram;
        g.ngram_heads = (c->ngram_size - 1) * c->heads_per_ngram;
        g.vocab_size = c->vocab_size;
        g.eos_token_id = c->eos_token_id;
        ngram_geo_compute(&g, c->ngram_vocab_size_base, c->seed, 0);
        for (size_t i = 0; i < m->ng_nheads; i++) {
            if (g.sizes[i] != m->ng_sizes[i] || g.offsets[i] != m->ng_offsets[i]) {
                        break;
            }
        }
        for (int i = 0; i < c->ngram_size; i++) {
            if (g.multipliers[i] != m->ng_mult[i]) {
                        break;
            }
        }
    }
    model_reset_caches(m);
    return m;
fail:
    model_free(m);
    return NULL;
}
