#include "cache.h"

#include <stdlib.h>
#include <string.h>

#include "util.h"

static const size_t NO_IDX = (size_t)-1;

static uint32_t hash_key(uint64_t key) {
    uint64_t z = key + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (uint32_t)(z ^ (z >> 31));
}

static size_t slot_for(cache_t *c, uint64_t key) {
    return (size_t)hash_key(key) & (c->nslots - 1);
}

static cache_entry *find_slot(cache_t *c, uint64_t key) {
    size_t i = slot_for(c, key);
    while (c->slots[i]) {
        if (c->slots[i]->key == key) return c->slots[i];
        i = (i + 1) & (c->nslots - 1);
    }
    return NULL;
}

static uint32_t partition_of(uint64_t key) {
    return (uint32_t)(key >> 32);
}

static double entry_score(const cache_t *c, const cache_entry *e) {
    if (c->policy == CACHE_POLICY_LRU) return 0.0;
    if (c->policy == CACHE_POLICY_LFU) return (double)e->freq;
    if (c->policy == CACHE_POLICY_SCORE) return e->score;
    return (double)(e->freq + (e->hot ? 4 : 0)) /
           (double)(e->nbytes ? e->nbytes : 1);
}

static int entry_less(const cache_t *c, const cache_entry *a,
                      const cache_entry *b) {
    if (c->policy == CACHE_POLICY_LRU) return a->touched < b->touched;
    double sa = entry_score(c, a);
    double sb = entry_score(c, b);
    return sa < sb || (sa == sb && a->touched < b->touched);
}

static void set_idx(cache_entry *e, int is_global, size_t idx) {
    if (is_global) e->g_idx = idx;
    else e->p_idx = idx;
}

static size_t get_idx(const cache_entry *e, int is_global) {
    return is_global ? e->g_idx : e->p_idx;
}

static void heap_sift_up(const cache_t *c, cache_heap *h, int is_global,
                         size_t i) {
    cache_entry *e = h->data[i];
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (!entry_less(c, e, h->data[p])) break;
        h->data[i] = h->data[p];
        set_idx(h->data[i], is_global, i);
        i = p;
    }
    h->data[i] = e;
    set_idx(e, is_global, i);
}

static void heap_sift_down(const cache_t *c, cache_heap *h, int is_global,
                           size_t i) {
    cache_entry *e = h->data[i];
    size_t n = h->len;
    while (1) {
        size_t l = (i << 1) + 1;
        if (l >= n) break;
        size_t r = l + 1;
        size_t best = (r < n && entry_less(c, h->data[r], h->data[l])) ? r : l;
        if (!entry_less(c, h->data[best], e)) break;
        h->data[i] = h->data[best];
        set_idx(h->data[i], is_global, i);
        i = best;
    }
    h->data[i] = e;
    set_idx(e, is_global, i);
}

static void heap_push(const cache_t *c, cache_heap *h, int is_global,
                      cache_entry *e) {
    if (h->len == h->cap) {
        size_t ncap = h->cap ? h->cap * 2 : 16;
        h->data = xrealloc(h->data, ncap * sizeof(*h->data));
        h->cap = ncap;
    }
    size_t i = h->len++;
    h->data[i] = e;
    set_idx(e, is_global, i);
    heap_sift_up(c, h, is_global, i);
}

static void heap_remove(const cache_t *c, cache_heap *h, int is_global,
                        cache_entry *e) {
    size_t i = get_idx(e, is_global);
    if (i == NO_IDX || i >= h->len) return;
    size_t last = --h->len;
    set_idx(e, is_global, NO_IDX);
    if (i == last) return;
    cache_entry *rep = h->data[last];
    h->data[i] = rep;
    set_idx(rep, is_global, i);
    if (i > 0 && entry_less(c, rep, h->data[(i - 1) >> 1])) {
        heap_sift_up(c, h, is_global, i);
    } else {
        heap_sift_down(c, h, is_global, i);
    }
}

static void heap_update(const cache_t *c, cache_heap *h, int is_global,
                        cache_entry *e) {
    size_t i = get_idx(e, is_global);
    if (i == NO_IDX || i >= h->len) return;
    if (i > 0 && entry_less(c, e, h->data[(i - 1) >> 1])) {
        heap_sift_up(c, h, is_global, i);
    } else {
        heap_sift_down(c, h, is_global, i);
    }
}

static void grow_parts(cache_t *c) {
    size_t ncap = c->part_cap ? c->part_cap * 2 : 64;
    cache_part *np = xcalloc(ncap, sizeof(*np));
    size_t mask = ncap - 1;
    for (size_t i = 0; i < c->part_cap; i++) {
        if (!c->parts[i].used) continue;
        size_t j = (size_t)hash_key(c->parts[i].id) & mask;
        while (np[j].used) j = (j + 1) & mask;
        np[j] = c->parts[i];
    }
    free(c->parts);
    c->parts = np;
    c->part_cap = ncap;
}

static cache_part *find_part(cache_t *c, uint32_t id, int create) {
    if (!c->part_cap) {
        if (!create) return NULL;
        grow_parts(c);
    }
    if (create && (c->part_count + 1) * 4 > c->part_cap * 3) grow_parts(c);
    size_t mask = c->part_cap - 1;
    size_t i = (size_t)hash_key(id) & mask;
    while (c->parts[i].used) {
        if (c->parts[i].id == id) return &c->parts[i];
        i = (i + 1) & mask;
    }
    if (!create) return NULL;
    c->parts[i].used = 1;
    c->parts[i].id = id;
    c->parts[i].bytes = 0;
    c->parts[i].over_idx = NO_IDX;
    c->part_count++;
    return &c->parts[i];
}

static void update_over_fair(cache_t *c, cache_part *p) {
    if (c->partitions <= 0 || c->max_bytes == 0) return;
    uint64_t fair = c->max_bytes / (uint64_t)c->partitions;
    int over = p->bytes > fair;
    if (over && p->over_idx == NO_IDX) {
        if (c->over_len == c->over_cap) {
            size_t ncap = c->over_cap ? c->over_cap * 2 : 16;
            c->over_list = xrealloc(c->over_list, ncap * sizeof(*c->over_list));
            c->over_cap = ncap;
        }
        p->over_idx = c->over_len;
        c->over_list[c->over_len++] = p->id;
    } else if (!over && p->over_idx != NO_IDX) {
        size_t idx = p->over_idx;
        size_t last = --c->over_len;
        if (idx != last) {
            uint32_t moved = c->over_list[last];
            c->over_list[idx] = moved;
            cache_part *mp = find_part(c, moved, 0);
            if (mp) mp->over_idx = idx;
        }
        p->over_idx = NO_IDX;
    }
}

static void add_to_heaps(cache_t *c, cache_entry *e) {
    if (e->pinned || e->in_heap) return;
    int hi = e->hot ? 1 : 0;
    heap_push(c, &c->g_heaps[hi], 1, e);
    if (c->partitions > 0 && c->max_bytes > 0) {
        cache_part *p = find_part(c, partition_of(e->key), 1);
        heap_push(c, &p->heaps[hi], 0, e);
    }
    e->in_heap = 1;
}

static void remove_from_heaps(cache_t *c, cache_entry *e) {
    if (!e->in_heap) return;
    int hi = e->hot ? 1 : 0;
    heap_remove(c, &c->g_heaps[hi], 1, e);
    if (c->partitions > 0 && c->max_bytes > 0) {
        cache_part *p = find_part(c, partition_of(e->key), 0);
        if (p) heap_remove(c, &p->heaps[hi], 0, e);
    }
    e->in_heap = 0;
}

static void update_in_heaps(cache_t *c, cache_entry *e) {
    if (!e->in_heap) return;
    int hi = e->hot ? 1 : 0;
    heap_update(c, &c->g_heaps[hi], 1, e);
    if (c->partitions > 0 && c->max_bytes > 0) {
        cache_part *p = find_part(c, partition_of(e->key), 0);
        if (p) heap_update(c, &p->heaps[hi], 0, e);
    }
}

static void remove_from_table(cache_t *c, cache_entry *e) {
    size_t i = slot_for(c, e->key);
    while (c->slots[i] && c->slots[i] != e) i = (i + 1) & (c->nslots - 1);
    if (!c->slots[i]) return;
    c->slots[i] = NULL;
    size_t j = (i + 1) & (c->nslots - 1);
    while (c->slots[j]) {
        size_t h = slot_for(c, c->slots[j]->key);
        size_t dist_ij = (j - i) & (c->nslots - 1);
        size_t dist_ih = (h - i) & (c->nslots - 1);
        if (dist_ih == 0 || dist_ih > dist_ij) {
            c->slots[i] = c->slots[j];
            c->slots[j] = NULL;
            i = j;
        }
        j = (j + 1) & (c->nslots - 1);
    }
}

static void grow_table(cache_t *c) {
    size_t ncap = c->nslots * 2;
    cache_entry **ns = xcalloc(ncap, sizeof(cache_entry *));
    size_t mask = ncap - 1;
    for (size_t i = 0; i < c->nslots; i++) {
        cache_entry *e = c->slots[i];
        if (!e) continue;
        size_t j = (size_t)hash_key(e->key) & mask;
        while (ns[j]) j = (j + 1) & mask;
        ns[j] = e;
    }
    free(c->slots);
    c->slots = ns;
    c->nslots = ncap;
}

static cache_entry *pick_victim(cache_t *c) {
    if (c->pinned_count >= c->count) return NULL;
    if (c->partitions > 0 && c->max_bytes > 0 && c->over_len > 0) {
        for (int hi = 0; hi < 2; hi++) {
            cache_entry *best = NULL;
            for (size_t k = 0; k < c->over_len; k++) {
                cache_part *p = find_part(c, c->over_list[k], 0);
                if (!p || p->heaps[hi].len == 0) continue;
                cache_entry *cand = p->heaps[hi].data[0];
                if (!best || entry_less(c, cand, best)) best = cand;
            }
            if (best) return best;
        }
    }
    if (c->g_heaps[0].len > 0) return c->g_heaps[0].data[0];
    if (c->g_heaps[1].len > 0) return c->g_heaps[1].data[0];
    return NULL;
}

void cache_init(cache_t *c, uint64_t max_bytes, int policy, int partitions) {
    memset(c, 0, sizeof(*c));
    c->max_bytes = max_bytes;
    c->policy = policy;
    c->partitions = partitions;
    c->nslots = 1024;
    c->slots = xcalloc(c->nslots, sizeof(cache_entry *));
    pthread_mutex_init(&c->lock, NULL);
}

void cache_destroy(cache_t *c) {
    for (size_t i = 0; i < c->nslots; i++) {
        if (c->slots[i] && c->free_value) c->free_value(c->slots[i]->value);
        free(c->slots[i]);
    }
    free(c->slots);
    free(c->g_heaps[0].data);
    free(c->g_heaps[1].data);
    for (size_t i = 0; i < c->part_cap; i++) {
        if (!c->parts[i].used) continue;
        free(c->parts[i].heaps[0].data);
        free(c->parts[i].heaps[1].data);
    }
    free(c->parts);
    free(c->over_list);
    pthread_mutex_destroy(&c->lock);
    memset(c, 0, sizeof(*c));
}

void *cache_peek(cache_t *c, uint64_t key) {
    pthread_mutex_lock(&c->lock);
    cache_entry *e = find_slot(c, key);
    void *v = e ? e->value : NULL;
    pthread_mutex_unlock(&c->lock);
    return v;
}

void *cache_get(cache_t *c, uint64_t key) {
    pthread_mutex_lock(&c->lock);
    cache_entry *e = find_slot(c, key);
    void *v = NULL;
    if (e) {
        e->freq++;
        e->touched = ++c->seq;
        update_in_heaps(c, e);
        c->hits++;
        v = e->value;
    } else {
        c->misses++;
    }
    pthread_mutex_unlock(&c->lock);
    return v;
}

static void drop_entry(cache_t *c, cache_entry *e) {
    remove_from_heaps(c, e);
    if (c->partitions > 0 && c->max_bytes > 0) {
        cache_part *p = find_part(c, partition_of(e->key), 0);
        if (p) {
            p->bytes -= e->nbytes;
            update_over_fair(c, p);
        }
    }
    if (c->free_value) c->free_value(e->value);
    c->bytes -= e->nbytes;
    if (e->pinned) c->pinned_count--;
    else c->unpinned_bytes -= e->nbytes;
    if (e->hot) c->hot_count--;
    remove_from_table(c, e);
    free(e);
    c->count--;
}

int cache_put(cache_t *c, uint64_t key, void *value, uint64_t nbytes, int pin,
              int hot) {
    pthread_mutex_lock(&c->lock);
    if (c->max_bytes > 0 && nbytes > c->max_bytes) {
        c->rejected++;
        pthread_mutex_unlock(&c->lock);
        return 0;
    }
    cache_entry *old = find_slot(c, key);
    if (c->max_bytes > 0) {
        uint64_t pinned_other = (c->bytes - c->unpinned_bytes) -
                                (old && old->pinned ? old->nbytes : 0);
        if (nbytes > c->max_bytes - pinned_other) {
            c->rejected++;
            pthread_mutex_unlock(&c->lock);
            return 0;
        }
    }
    if (old) {
        pin = pin || old->pinned;
        hot = hot || old->hot;
        drop_entry(c, old);
    }
    uint64_t evicted = 0;
    while (c->max_bytes > 0 && nbytes > c->max_bytes - c->bytes) {
        cache_entry *victim = pick_victim(c);
        if (!victim) {
            c->rejected++;
            pthread_mutex_unlock(&c->lock);
            return 0;
        }
        drop_entry(c, victim);
        evicted++;
    }
    cache_entry *e = xcalloc(1, sizeof(cache_entry));
    if (c->count + 1 > c->nslots * 3 / 4) grow_table(c);
    e->key = key;
    e->value = value;
    e->nbytes = nbytes;
    e->pinned = pin ? 1 : 0;
    e->hot = hot ? 1 : 0;
    e->freq = 1;
    e->touched = ++c->seq;
    e->g_idx = NO_IDX;
    e->p_idx = NO_IDX;
    size_t i = slot_for(c, key);
    while (c->slots[i]) i = (i + 1) & (c->nslots - 1);
    c->slots[i] = e;
    c->bytes += nbytes;
    if (c->bytes > c->peak_bytes) c->peak_bytes = c->bytes;
    c->count++;
    if (e->pinned) c->pinned_count++;
    else c->unpinned_bytes += nbytes;
    if (e->hot) c->hot_count++;
    if (c->partitions > 0 && c->max_bytes > 0) {
        cache_part *p = find_part(c, partition_of(key), 1);
        p->bytes += nbytes;
        update_over_fair(c, p);
    }
    add_to_heaps(c, e);
    c->evictions += evicted;
    pthread_mutex_unlock(&c->lock);
    return 1;
}

int cache_pin(cache_t *c, uint64_t key) {
    pthread_mutex_lock(&c->lock);
    cache_entry *e = find_slot(c, key);
    int ok = 0;
    if (e && !e->pinned) {
        remove_from_heaps(c, e);
        e->pinned = 1;
        c->pinned_count++;
        c->unpinned_bytes -= e->nbytes;
        ok = 1;
    }
    pthread_mutex_unlock(&c->lock);
    return ok;
}

int cache_unpin(cache_t *c, uint64_t key) {
    pthread_mutex_lock(&c->lock);
    cache_entry *e = find_slot(c, key);
    int ok = 0;
    if (e && e->pinned) {
        e->pinned = 0;
        c->pinned_count--;
        c->unpinned_bytes += e->nbytes;
        add_to_heaps(c, e);
        ok = 1;
    }
    pthread_mutex_unlock(&c->lock);
    return ok;
}

int cache_rescore(cache_t *c, uint64_t key, double score) {
    pthread_mutex_lock(&c->lock);
    cache_entry *e = find_slot(c, key);
    if (e) {
        e->score = score;
        update_in_heaps(c, e);
    }
    pthread_mutex_unlock(&c->lock);
    return e != NULL;
}

int cache_mark_hot(cache_t *c, uint64_t key, int hot) {
    pthread_mutex_lock(&c->lock);
    cache_entry *e = find_slot(c, key);
    int ok = 0;
    if (e) {
        int nhot = hot ? 1 : 0;
        if (e->hot != nhot) {
            remove_from_heaps(c, e);
            c->hot_count += nhot ? 1 : (uint64_t)-1;
            e->hot = nhot;
            add_to_heaps(c, e);
        }
        ok = 1;
    }
    pthread_mutex_unlock(&c->lock);
    return ok;
}

cache_stats cache_snapshot(cache_t *c) {
    pthread_mutex_lock(&c->lock);
    cache_stats s = {
        .hits = c->hits,
        .misses = c->misses,
        .evictions = c->evictions,
        .rejected = c->rejected,
        .pinned = c->pinned_count,
        .bytes = c->bytes,
        .peak_bytes = c->peak_bytes,
        .size = c->count,
        .hot = c->hot_count,
    };
    pthread_mutex_unlock(&c->lock);
    return s;
}
