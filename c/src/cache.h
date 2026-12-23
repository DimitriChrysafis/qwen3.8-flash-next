#ifndef QWEN_CACHE_H
#define QWEN_CACHE_H

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

#define CACHE_POLICY_LRU 0
#define CACHE_POLICY_LFU 1
#define CACHE_POLICY_ADAPTIVE 2
#define CACHE_POLICY_SCORE 3 // lowest cache_rescore value goes first

typedef struct cache_entry cache_entry;
typedef struct cache_heap cache_heap;
typedef struct cache_part cache_part;

struct cache_heap {
    cache_entry **data;
    size_t len, cap;
};

struct cache_part {
    uint32_t id;
    int used;
    uint64_t bytes;
    cache_heap heaps[2];
    size_t over_idx;
};

struct cache_entry {
    uint64_t key;
    void *value;
    uint64_t nbytes;
    int pinned;
    int hot;
    uint64_t freq;
    uint64_t touched;
    double score;
    size_t g_idx;
    size_t p_idx;
    int in_heap;
};

typedef struct {
    uint64_t max_bytes;
    int policy;
    int partitions;
    void (*free_value)(void *value);
    cache_entry **slots;
    size_t nslots, count;
    uint64_t bytes, peak_bytes, unpinned_bytes;
    uint64_t hits, misses, evictions, rejected, pinned_count, hot_count;
    uint64_t seq;
    cache_heap g_heaps[2];
    cache_part *parts;
    size_t part_cap, part_count;
    uint32_t *over_list;
    size_t over_len, over_cap;
    pthread_mutex_t lock;
} cache_t;

void cache_init(cache_t *c, uint64_t max_bytes, int policy, int partitions);
void cache_destroy(cache_t *c);

void *cache_peek(cache_t *c, uint64_t key);
void *cache_get(cache_t *c, uint64_t key);
int cache_put(cache_t *c, uint64_t key, void *value, uint64_t nbytes, int pin,
              int hot);

int cache_pin(cache_t *c, uint64_t key);
int cache_unpin(cache_t *c, uint64_t key);
int cache_mark_hot(cache_t *c, uint64_t key, int hot);
int cache_rescore(cache_t *c, uint64_t key, double score);

typedef struct {
    uint64_t hits, misses, evictions, rejected, pinned;
    uint64_t bytes, peak_bytes, size, hot;
} cache_stats;

cache_stats cache_snapshot(cache_t *c);

#endif
