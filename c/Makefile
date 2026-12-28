CC ?= clang
PYTHON ?= python3
CFLAGS ?= -std=c11 -O3 -Wall -Wextra -Wno-unused-parameter -Isrc -I.
DEPFLAGS = -MMD -MP
LDLIBS = -framework Accelerate -licucore

OBJDIR = build
LIBOBJ = $(patsubst src/%.c,$(OBJDIR)/%.o,$(filter-out src/main.c,$(wildcard src/*.c)))

BIN = qwen38

all: $(BIN)

$(OBJDIR):
	mkdir -p $(OBJDIR)

$(OBJDIR)/%.o: src/%.c | $(OBJDIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c -o $@ $<

-include $(wildcard $(OBJDIR)/*.d)

$(BIN): $(LIBOBJ) $(OBJDIR)/main.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

TESTS = test_json test_safetensors test_reader test_cache test_kernel test_ngram test_model test_tokenizer test_chat test_sampling

test: $(TESTS)
	@for t in $(TESTS); do ./$$t || exit 1; done

parity: test_model
	PYTHONPATH=../src:../tests $(PYTHON) tests/parity.py

test_%: tests/test_%.c $(LIBOBJ) | $(OBJDIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -MF $(OBJDIR)/$@.d -o $@ $< $(LIBOBJ) $(LDLIBS)

clean:
	rm -rf $(OBJDIR) $(TESTS) $(BIN)

.PHONY: all test parity clean
