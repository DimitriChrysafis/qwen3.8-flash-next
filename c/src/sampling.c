#include "sampling.h"
#include "util.h"

static double uniform(uint64_t *state) {
    uint64_t x = *state ? *state : 0x9e3779b97f4a7c15ull;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return (double)((x * 0x2545F4914F6CDD1Dull) >> 11) / (double)(1ull << 53);
}

typedef struct {
    double weight;
    int64_t id;
} candidate;

static int descending(const void *left, const void *right) {
    const candidate *a = left, *b = right;
    if (a->weight != b->weight) return a->weight > b->weight ? -1 : 1;
    return (a->id > b->id) - (a->id < b->id);
}

int64_t sample_token(const float *logits, int64_t vocab, double temperature,
                     double top_p, uint64_t *rng) {
    int64_t best = 0;
    for (int64_t i = 1; i < vocab; i++)
        if (logits[i] > logits[best]) best = i;
    if (temperature <= 0.0 || vocab < 1) return best;

    double max = logits[best], mass = 0;
    candidate *items = xmalloc((size_t)vocab * sizeof(*items));
    for (int64_t i = 0; i < vocab; i++) {
        items[i] = (candidate){exp((logits[i] - max) / temperature), i};
        mass += items[i].weight;
    }
    int64_t keep = vocab;
    if (top_p < 1.0) {
        qsort(items, (size_t)vocab, sizeof(*items), descending);
        double cutoff = top_p * mass;
        keep = 0;
        mass = 0;
        do {
            mass += items[keep++].weight;
        } while (keep < vocab && mass < cutoff);
    }
    double draw = uniform(rng) * mass;
    int64_t i = 0;
    while (i + 1 < keep && draw >= items[i].weight) {
        draw -= items[i].weight;
        i++;
    }
    int64_t token = items[i].id;
    free(items);
    return token;
}
