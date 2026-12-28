#include <errno.h>
#include <getopt.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "chat.h"
#include "model.h"
#include "sampling.h"
#include "tokenizer.h"
#include "util.h"

typedef struct {
    const char *model_dir;
    const char *prompt;
    const char *command;
    const char *system;
    int max_tokens;
    int runs;
    double temperature;
    double top_p;
    uint64_t seed;
    int chat;
    int thinking;
    int io_workers;
    double expert_budget_gib;
    double ple_budget_gib;
    int expert_prefetch;
    int ple_prefetch;
} cli_opts;

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s --model DIR <generate|benchmark> [options]\n"
            "\n"
            "options:\n"
            "  --model DIR          model directory (config.json + safetensors)\n"
            "  --prompt TEXT        prompt (generate) or token ids as text (benchmark)\n"
            "  --chat               wrap the prompt as a chat turn (generate only)\n"
            "  --system TEXT        system message for --chat\n"
            "  --no-thinking        disable the thinking block in --chat\n"
            "  --max-tokens N       tokens to generate (default 64)\n"
            "  --temperature T      sampling temperature (default 0)\n"
            "  --top-p P            nucleus sampling (default 1)\n"
            "  --seed N             sampling seed (default 0)\n"
            "  --runs N             benchmark runs (default 1)\n"
            "  --expert-budget-gib  expert cache budget (default 8)\n"
            "  --ple-budget-gib     ple cache budget (default 1)\n"
            "  --io-workers N       disk read threads (default 12)\n"
            "  --expert-prefetch N  experts to read ahead per token (default 6)\n"
            "  --ple-prefetch N     ple rows to prefetch (default 8)\n",
            prog);
}

static int parse_cli(int argc, char **argv, cli_opts *o) {
    memset(o, 0, sizeof(*o));
    o->max_tokens = 64;
    o->thinking = 1;
    o->temperature = 0.0;
    o->top_p = 1.0;
    o->runs = 1;
    o->io_workers = 12;
    o->expert_budget_gib = 8.0;
    o->ple_budget_gib = 1.0;
    o->expert_prefetch = 6;
    o->ple_prefetch = 8;
    static const struct option longopts[] = {
        {"model", required_argument, NULL, 'm'},
        {"prompt", required_argument, NULL, 'p'},
        {"max-tokens", required_argument, NULL, 'n'},
        {"temperature", required_argument, NULL, 't'},
        {"top-p", required_argument, NULL, 'P'},
        {"seed", required_argument, NULL, 's'},
        {"runs", required_argument, NULL, 'r'},
        {"expert-budget-gib", required_argument, NULL, 'e'},
        {"ple-budget-gib", required_argument, NULL, 'l'},
        {"io-workers", required_argument, NULL, 'w'},
        {"expert-prefetch", required_argument, NULL, 'x'},
        {"ple-prefetch", required_argument, NULL, 'y'},
        {"chat", no_argument, NULL, 'c'},
        {"system", required_argument, NULL, 'S'},
        {"no-thinking", no_argument, NULL, 'T'},
        {"help", no_argument, NULL, 'h'},
        {NULL, 0, NULL, 0},
    };
    int c;
    while ((c = getopt_long(argc, argv, "m:p:n:t:P:s:r:e:l:w:x:y:cS:Th", longopts, NULL)) != -1) {
        char *end;
        long count = 0;
        double value = 0;
        errno = 0;
        if (strchr("nrwxy", c)) {
            count = strtol(optarg, &end, 10);
            if (errno || end == optarg || *end || count < 0 || count > INT_MAX ||
                (!count && (c == 'r' || c == 'w'))) goto invalid;
        } else if (strchr("tPel", c)) {
            value = strtod(optarg, &end);
            if (errno || end == optarg || *end || !isfinite(value) || value < 0 ||
                (c == 'P' && (value == 0 || value > 1)) ||
                ((c == 'e' || c == 'l') && (value < 0x1p-30 || value >= 0x1p34))) goto invalid;
        }
        switch (c) {
            case 'm': o->model_dir = optarg; break;
            case 'p': o->prompt = optarg; break;
            case 'n': o->max_tokens = (int)count; break;
            case 't': o->temperature = value; break;
            case 'P': o->top_p = value; break;
            case 's':
                o->seed = strtoull(optarg, &end, 10);
                if (errno || *optarg == '-' || end == optarg || *end) goto invalid;
                break;
            case 'r': o->runs = (int)count; break;
            case 'e': o->expert_budget_gib = value; break;
            case 'l': o->ple_budget_gib = value; break;
            case 'w': o->io_workers = (int)count; break;
            case 'x': o->expert_prefetch = (int)count; break;
            case 'y': o->ple_prefetch = (int)count; break;
            case 'c': o->chat = 1; break;
            case 'S': o->system = optarg; break;
            case 'T': o->thinking = 0; break;
            case 'h': usage(argv[0]); return -1;
            default: usage(argv[0]); return -1;
        }
    }
    if (optind < argc) o->command = argv[optind];
    if (!o->model_dir || !o->command || optind + 1 != argc ||
        (strcmp(o->command, "generate") != 0 && strcmp(o->command, "benchmark") != 0)) {
        usage(argv[0]);
        return -1;
    }
    if (!o->prompt) {
        fprintf(stderr, "%s requires --prompt\n", o->command);
        return -1;
    }
    if (o->runs != 1 && strcmp(o->command, "benchmark") != 0) {
        fprintf(stderr, "--runs only applies to benchmark\n");
        return -1;
    }
    if (o->chat && strcmp(o->command, "generate") != 0) {
        fprintf(stderr, "--chat only applies to generate\n");
        return -1;
    }
    if (o->system && !o->chat) {
        fprintf(stderr, "--system requires --chat\n");
        return -1;
    }
    return 0;
invalid:
    fprintf(stderr, "invalid numeric argument: %s\n", optarg);
    return -1;
}

// parse a comma-separated token id list
static int parse_ids(const char *text, int64_t *ids, int cap) {
    int n = 0;
    const char *p = text;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '[' || *p == ']') p++;
        if (!*p) break;
        char *end;
        long long v = strtoll(p, &end, 10);
        if (end == p) return -1;
        if (n >= cap) return -1;
        ids[n++] = v;
        p = end;
    }
    return n;
}

static void print_stats(qmodel *m, double load_seconds, double prefill_seconds,
                        double gen_seconds, int64_t prompt_tokens, int64_t gen_tokens,
                        int runs) {
    const qstats *st = model_stats(m);
    double decode_tokens = gen_tokens - runs > 0 ? gen_tokens - runs : 0;
    printf("{\n");
    printf("  \"prompt_tokens\": %lld,\n", (long long)prompt_tokens);
    printf("  \"generated_tokens\": %lld,\n", (long long)gen_tokens);
    printf("  \"load_seconds\": %.3f,\n", load_seconds);
    printf("  \"prefill_seconds\": %.3f,\n", prefill_seconds);
    printf("  \"prefill_tokens_per_second\": %.2f,\n",
           prefill_seconds > 0 ? prompt_tokens / prefill_seconds : 0.0);
    printf("  \"generation_seconds\": %.3f,\n", gen_seconds);
    printf("  \"generation_tokens_per_second\": %.2f,\n",
           gen_seconds > 0 ? decode_tokens / gen_seconds : 0.0);
    printf("  \"expert_loads\": %llu,\n", (unsigned long long)st->expert_loads);
    printf("  \"ple_loads\": %llu,\n", (unsigned long long)st->ple_loads);
    printf("  \"startup_bytes\": %llu,\n", (unsigned long long)st->startup_bytes);
    printf("  \"expert_bytes\": %llu,\n", (unsigned long long)st->expert_bytes);
    printf("  \"ple_bytes\": %llu,\n", (unsigned long long)st->ple_bytes);
    printf("  \"expert_wait_seconds\": %.3f,\n", st->expert_wait_seconds);
    printf("  \"ple_wait_seconds\": %.3f,\n", st->ple_wait_seconds);
    printf("  \"forward_seconds\": %.3f\n", st->forward_seconds);
    printf("}\n");
}

int main(int argc, char **argv) {
    cli_opts o;
    if (parse_cli(argc, argv, &o) != 0) return 1;
    err_t err = {0};
    double t0 = now_s();
    qmodel *m = model_load(o.model_dir, o.io_workers,
                           (uint64_t)(o.expert_budget_gib * (1ull << 30)),
                           (uint64_t)(o.ple_budget_gib * (1ull << 30)), &err);
    if (!m) {
        fprintf(stderr, "model_load failed: %s\n", err.msg);
        return 1;
    }
    model_set_prefetch(m, o.expert_prefetch);
    double load_seconds = now_s() - t0;
    int64_t vocab = model_vocab(m);
    int64_t eos = model_eos(m);

    // tokenize the prompt (raw byte ids when no tokenizer is available)
    enum { MAX_PROMPT = 4096 };
    int64_t ids[MAX_PROMPT];
    int n_ids = 0;
    int generate = strcmp(o.command, "generate") == 0;
    tokenizer *tok = generate ? tokenizer_load(o.model_dir) : NULL;
    int64_t chat_stop = -1;
    char *rendered = NULL;
    const char *prompt = o.prompt;
    if (o.chat) {
        rendered = chat_render(o.system, o.prompt, o.thinking);
        prompt = rendered;
        if (tok) chat_stop = tokenizer_special(tok, "<|im_end|>");
    }
    if (generate) {
        if (tok) {
            n_ids = tokenizer_encode(tok, prompt, ids, MAX_PROMPT);
            if (n_ids < 0) {
                fprintf(stderr, "tokenizer failed\n");
                free(rendered);
                tokenizer_free(tok);
                model_free(m);
                return 1;
            }
            model_set_tokenizer(m, tok);
        } else {
            fprintf(stderr, "warning: no tokenizer available, using raw byte ids\n");
            size_t len = strlen(prompt);
            if (len > MAX_PROMPT) {
                fprintf(stderr, "prompt exceeds %d bytes\n", MAX_PROMPT);
                free(rendered);
                model_free(m);
                return 1;
            }
            n_ids = (int)len;
            for (int i = 0; i < n_ids; i++) ids[i] = (unsigned char)prompt[i];
        }
    } else {
        n_ids = parse_ids(o.prompt, ids, MAX_PROMPT);
        if (n_ids < 0) {
            fprintf(stderr, "cannot parse prompt as token ids\n");
            free(rendered);
            model_free(m);
            return 1;
        }
    }
    if (n_ids < 1) {
        fprintf(stderr, "empty prompt\n");
        tokenizer_free(tok);
        free(rendered);
        model_free(m);
        return 1;
    }
    free(rendered);

    float *logits = xmalloc((size_t)vocab * sizeof(float));
    uint64_t rng = o.seed;
    double prefill_seconds = 0, gen_seconds = 0;
    int64_t gen_tokens = 0;
    int64_t *generated = generate ? xmalloc((size_t)o.max_tokens * sizeof(int64_t)) : NULL;
    int runs = o.runs;

    for (int r = 0; r < runs; r++) {
        model_reset_caches(m);
        double t1 = now_s();
        if (model_forward(m, ids, (size_t)n_ids, 0, 1, logits, &err) != 0) {
            fprintf(stderr, "prefill failed: %s\n", err.msg);
            return 1;
        }
        prefill_seconds += now_s() - t1;

        double t2 = now_s();
        for (int step = 0; step < o.max_tokens; step++) {
            int64_t token = sample_token(logits, vocab, o.temperature, o.top_p, &rng);
            if (generate) generated[step] = token;
            gen_tokens++;
            if (token == eos || token == chat_stop) break;
            if (step + 1 < o.max_tokens) {
                if (model_forward(m, &token, 1, 1, 1, logits, &err) != 0) {
                    fprintf(stderr, "decode failed: %s\n", err.msg);
                    return 1;
                }
            }
        }
        gen_seconds += now_s() - t2;
    }

    if (generate) {
        if (tok) {
            int n_print = gen_tokens;
            if (o.chat) {
                while (n_print > 0 && (generated[n_print - 1] == eos ||
                                       generated[n_print - 1] == chat_stop)) {
                    n_print--;
                }
            }
            char *text = tokenizer_decode(tok, generated, (size_t)n_print);
            if (text) {
                printf("%s\n", text);
                free(text);
            }
        } else {
            printf("generated tokens: ");
            for (int i = 0; i < gen_tokens; i++) {
                if (i) printf(" ");
                printf("%lld", (long long)generated[i]);
            }
            printf("\n");
        }
    }
    print_stats(m, load_seconds, prefill_seconds, gen_seconds, (int64_t)n_ids * runs,
                gen_tokens, runs);

    free(logits);
    free(generated);
    tokenizer_free(tok);
    model_free(m);
    return 0;
}
