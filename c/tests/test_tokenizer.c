#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "test.h"
#include "tokenizer.h"
#include "util.h"

static const char *tiny =
    "{\"added_tokens\":["
    "{\"id\":10,\"content\":\"<|endoftext|>\",\"special\":true},"
    "{\"id\":11,\"content\":\"<|im_end|>\"},"
    "{\"id\":12,\"content\":\"<|tool|>\",\"special\":false},"
    "{\"id\":13,\"content\":\"<|im_end|>!\"}],"
    "\"model\":{\"vocab\":{\"!\":0,\"H\":1,\"i\":2,\"\\u0120\":3,\"Hi\":4,"
    "\"\\u0120i\":5,\"\\u0120Hi\":6,\"\\u00c3\":7,\"\\u00a9\":8,\"x\":9},"
    "\"merges\":[\"H i\",\"\\u0120 i\",\"\\u0120 Hi\"]}}";

static const char *ranked =
    "{\"model\":{\"merges\":[[\"b\",\"c\"],[\"a\",\"b\"],[\"a\",\"bc\"],[\"a\",\"a\"],[\"a\",\"c\"]],"
    "\"vocab\":{\"a\":0,\"b\":1,\"c\":2,\"ab\":3,\"bc\":4,\"abc\":5,\"aa\":6,"
    "\"\\u00e2\":7,\"\\u0124\":8,\"\\u00ac\":9,\"\\u00f0\":10,\"\\u0141\":11,"
    "\"\\u013a\":12,\"\\u0122\":13,\"\\u0120\":14,\"\\u010a\":15}}}";

static tokenizer *load(const char *json) {
    char dir[] = "/tmp/qwen_tok_XXXXXX", path[128];
    if (!mkdtemp(dir)) return NULL;
    snprintf(path, sizeof(path), "%s/tokenizer.json", dir);
    if (json) {
        FILE *f = fopen(path, "wb");
        if (!f) {
            rmdir(dir);
            return NULL;
        }
        fputs(json, f);
        fclose(f);
    }
    tokenizer *t = tokenizer_load(dir);
    unlink(path);
    rmdir(dir);
    return t;
}

typedef struct {
    const char *input;
    int n;
    int64_t ids[8];
} example;

static void check_examples(tokenizer *t, const example *cases) {
    for (const example *e = cases; e->input; e++) {
        int64_t ids[8];
        int n = tokenizer_encode(t, e->input, ids, e->n);
        CHECK_MSG(n == e->n && !memcmp(ids, e->ids, n * sizeof(*ids)), "encode %s", e->input);
        if (n > 0) CHECK(tokenizer_encode(t, e->input, ids, n - 1) == -1);
        char *text = tokenizer_decode(t, e->ids, e->n);
        CHECK_MSG(!strcmp(text, e->input), "decode %s", e->input);
        free(text);
    }
}

static void test_roundtrip(void) {
    tokenizer *t = load(tiny);
    CHECK(t != NULL);
    if (!t) return;
    CHECK(tokenizer_eos(t) == 10);
    CHECK(tokenizer_special(t, "<|im_end|>") == 11);
    CHECK(tokenizer_special(t, "<|tool|>") == 12);
    CHECK(tokenizer_special(t, "<|im_end|>!") == 13);
    CHECK(tokenizer_special(t, "<|nope|>") == -1);
    CHECK(tokenizer_special(t, "<|im_end|") == -1);
    CHECK(tokenizer_special(t, "") == -1);
    const example cases[] = {
        {"", 0, {0}}, {"Hi", 1, {4}}, {" i", 1, {5}}, {" Hi", 1, {6}},
        {"Hi i", 2, {4, 5}}, {"x!", 2, {9, 0}}, {"é", 2, {7, 8}},
        {"Hi i!é", 5, {4, 5, 0, 7, 8}}, {"Hi<|im_end|> i", 3, {4, 11, 5}},
        {"x<|im_end|>x", 3, {9, 11, 9}}, {"x<|im_end|>", 2, {9, 11}},
        {"<|im_end|>x", 2, {11, 9}}, {"x<|endoftext|>x", 3, {9, 10, 9}},
        {"<|tool|>", 1, {12}}, {"x<|tool|>x", 3, {9, 12, 9}},
        {"Hi<|tool|>i", 3, {4, 12, 2}}, {"<|im_end|>!", 1, {13}},
        {"<|im_end|>", 1, {11}}, {"x<|im_end|>!x", 3, {9, 13, 9}}, {0}
    };
    check_examples(t, cases);
    char *text = tokenizer_decode(t, (int64_t[]){-1, 4, 999, 11}, 4);
    CHECK(!strcmp(text, "Hi<|im_end|>"));
    free(text);
    tokenizer_free(t);
}

static void test_rank_and_bytes(void) {
    tokenizer *t = load(ranked);
    CHECK(t != NULL);
    if (!t) return;
    CHECK(tokenizer_eos(t) == -1);
    const example cases[] = {
        {"abc", 1, {5}}, {"abcabc", 2, {5, 5}}, {"ac", 2, {0, 2}},
        {"aaa", 2, {6, 0}}, {"aaaa", 2, {6, 6}}, {"€", 3, {7, 8, 9}},
        {"😀", 4, {10, 11, 12, 13}}, {"a€ b\nc", 8, {0, 7, 8, 9, 14, 1, 15, 2}}, {0}
    };
    check_examples(t, cases);
    char run[1001];
    int64_t ids[500];
    memset(run, 'a', 1000);
    run[1000] = 0;
    CHECK(tokenizer_encode(t, run, ids, 500) == 500);
    CHECK(ids[0] == 6 && ids[499] == 6);
    CHECK(tokenizer_encode(t, run, ids, 499) == -1);
    run[999] = 'z';
    CHECK(tokenizer_encode(t, run, ids, 500) == -1);
    tokenizer_free(t);
}

static void test_load(void) {
    tokenizer *t = load("{\"model\":{\"vocab\":{\"x\":0}},"
                        "\"added_tokens\":[{\"id\":1,\"content\":\"日本語\"}]}");
    CHECK(t != NULL);
    if (!t) return;
    check_examples(t, (example[]){{"xx日本語", 3, {0, 0, 1}}, {0}});
    tokenizer_free(t);
    CHECK(load(NULL) == NULL);
    CHECK(load("x") == NULL);
    CHECK(load("{\"version\":\"1.0\",\"x\":1}") == NULL);
    CHECK(load("{\"model\":{\"vocab\":{\"x\":0},\"merges\":[[\"x\"]]}}") == NULL);
}

int main(void) {
    RUN_TEST(test_roundtrip);
    RUN_TEST(test_rank_and_bytes);
    RUN_TEST(test_load);
    return test_summary("tokenizer");
}
