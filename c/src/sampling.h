#ifndef QWEN_SAMPLING_H
#define QWEN_SAMPLING_H

#include <stdint.h>

int64_t sample_token(const float *logits, int64_t vocab, double temperature,
                     double top_p, uint64_t *rng);

#endif
