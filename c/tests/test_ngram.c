#include "ngram.h"
#include "test.h"

static void test_chunked_indices(void) {
    enum { N = 257 };
    int64_t tokens[N], batch[N * NGRAM_MAX_HEADS], chunks[N * NGRAM_MAX_HEADS];
    for (int size = 2; size <= NGRAM_MAX_SIZE; size++) {
        ngram_geo g = {.ngram_size = size, .heads_per_ngram = 2, .vocab_size = 500,
                       .eos_token_id = size % 2 ? 0 : 17};
        ngram_geo_compute(&g, 31, 1234, 0);
        g.multipliers[1] = -13;
        for (int t = 0; t < N; t++)
            tokens[t] = t % 37 < 2 ? g.eos_token_id : (t * 13) % g.vocab_size;
        ngram_indices(&g, tokens, N, batch);
        int64_t history[NGRAM_MAX_SIZE - 1];
        ngram_reset(&g, history);
        for (int t = 0; t < N; t++)
            ngram_update(&g, history, tokens + t, 1, chunks + t * g.ngram_heads);
        for (int t = 0; t < N; t++) {
            for (int h = 0; h < g.ngram_heads; h++) {
                int64_t mixed = 0;
                int padding = 0;
                for (int q = 0; q <= 1 + h / g.heads_per_ngram; q++) {
                    if (q && (t < q || tokens[t - q] == g.eos_token_id)) padding = 1;
                    int64_t token = padding ? g.eos_token_id : tokens[t - q];
                    mixed ^= token * g.multipliers[q];
                }
                int64_t want = g.offsets[h] + (mixed % g.sizes[h] + g.sizes[h]) % g.sizes[h];
                int at = t * g.ngram_heads + h;
                CHECK(batch[at] == want && chunks[at] == want);
            }
        }
    }
}

int main(void) {
    RUN_TEST(test_chunked_indices);
    return test_summary("ngram");
}
