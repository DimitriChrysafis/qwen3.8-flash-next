#include <math.h>
#include <stdint.h>

#include "util.h"
#include "sampling.h"
#include "test.h"

// first-draw uniforms for these seeds are ~0.28, ~0.56 and ~0.92
enum { SEED_LOW = 1, SEED_MID = 2, SEED_HIGH = 19 };

static void check_sample(const char *what, const float *logits, int64_t vocab,
                         double temperature, double top_p, uint64_t seed,
                         int64_t want) {
    uint64_t rng = (uint64_t)seed;
    int64_t got = sample_token(logits, vocab, temperature, top_p, &rng);
    CHECK_MSG(got == want, "%s: got %lld want %lld", what, (long long)got,
              (long long)want);
}

static void test_greedy_tie(void) {
    check_sample("greedy tie keeps first max",
                 (float[]){1.0f, 3.0f, 3.0f, 2.0f}, 4, 0.0, 1.0, SEED_LOW, 1);
    check_sample("greedy ignores top_p", (float[]){1.0f, 3.0f, 3.0f, 2.0f}, 4,
                 0.0, 0.5, SEED_LOW, 1);
    check_sample("greedy all equal", (float[]){5.0f, 5.0f, 5.0f}, 3, 0.0, 1.0,
                 SEED_LOW, 0);
}

static void test_top_p1_draw(void) {
    uint64_t seed = 0;
    float uniform[] = {0, 0, 0, 0};
    sample_token(uniform, 4, 1, 1, &seed);
    CHECK(seed != 0);

    check_sample("top_p=1 high draw", (float[]){0.0f, 0.0f}, 2, 1.0, 1.0,
                 SEED_MID, 1);
    check_sample("top_p=1 low draw", (float[]){0.0f, 0.0f}, 2, 1.0, 1.0,
                 SEED_LOW, 0);
    float unequal[] = {(float)log(0.6), (float)log(0.3), (float)log(0.1)};
    check_sample("top_p=1 tail draw", unequal, 3, 1.0, 1.0, SEED_HIGH, 2);
}

static void test_nucleus_crossing(void) {
    // probs 0.5/0.3/0.2; the 0.3 token crosses top_p=0.6 and must be kept
    float logits[] = {(float)log(0.5), (float)log(0.3), (float)log(0.2)};
    check_sample("nucleus keeps crossing token", logits, 3, 1.0, 0.6,
                 SEED_HIGH, 1);
    check_sample("nucleus low draw", logits, 3, 1.0, 0.6, SEED_LOW, 0);
    check_sample("exact cutoff", (float[]){0, 0}, 2, 1.0, 0.5, SEED_HIGH, 0);
}

static void test_nucleus_ties(void) {
    // equal probs 0.25; top_p=0.6 keeps three tokens in index order
    check_sample("nucleus ties high draw", (float[]){0.0f, 0.0f, 0.0f, 0.0f}, 4,
                 1.0, 0.6, SEED_HIGH, 2);
    check_sample("nucleus ties low draw", (float[]){0.0f, 0.0f, 0.0f, 0.0f}, 4,
                 1.0, 0.6, SEED_LOW, 0);
}

static void test_single_token(void) {
    check_sample("one token greedy", (float[]){7.0f}, 1, 0.0, 1.0, SEED_LOW, 0);
    check_sample("one token top_p=1", (float[]){7.0f}, 1, 1.0, 1.0, SEED_LOW,
                 0);
    check_sample("one token nucleus", (float[]){7.0f}, 1, 1.0, 0.5, SEED_HIGH,
                 0);
}

static void test_large_vocab_smoke(void) {
    const int64_t vocab = 200000;
    const int64_t peak = 123456;
    float *logits = xmalloc((size_t)vocab * sizeof(float));
    for (int64_t i = 0; i < vocab; i++) logits[i] = -30.0f;
    logits[peak] = 0.0f;
    check_sample("large vocab greedy", logits, vocab, 0.0, 1.0, SEED_LOW,
                 peak);
    check_sample("large vocab top_p=1", logits, vocab, 1.0, 1.0, SEED_LOW,
                 peak);
    check_sample("large vocab nucleus", logits, vocab, 1.0, 0.5, SEED_HIGH,
                 peak);
    free(logits);
}

int main(void) {
    RUN_TEST(test_greedy_tie);
    RUN_TEST(test_top_p1_draw);
    RUN_TEST(test_nucleus_crossing);
    RUN_TEST(test_nucleus_ties);
    RUN_TEST(test_single_token);
    RUN_TEST(test_large_vocab_smoke);
    return test_summary("sampling");
}
