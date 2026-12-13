# GPFA — build
#
#   make                 build all apps + tests (optimized)
#   make test            build and run the tests
#   make test-rng        build and run one suite (test-arena, test-linalg, ...)
#   make DEBUG=1 test    -O0 -g with AddressSanitizer + UBSan (catches arena overruns)
#   make ACCEL=1 ...     also compile the Apple Accelerate reference paths
#                        (only used to cross-check / benchmark your own linalg)
#   make clean

CC      ?= clang
CSTD    := -std=c11
WARN    := -Wall -Wextra -Wshadow -Wno-unused-parameter -Wno-unused-variable \
           -Wno-unused-function
# -Wno-unused-* only because the .c files are still outlines. Remove these
# flags once you start filling in the code.

ifeq ($(DEBUG),1)
  OPT   := -O0 -g -fsanitize=address,undefined -fno-omit-frame-pointer -DGPFA_DEBUG
else
  OPT   := -O3 -mcpu=native -DNDEBUG
  # Useful when optimizing linalg.c:  -Rpass=loop-vectorize -Rpass-missed=loop-vectorize
endif

LDLIBS  := -lm
ifeq ($(ACCEL),1)
  OPT    += -DGPFA_USE_ACCELERATE
  LDLIBS += -framework Accelerate
endif

CFLAGS  := $(CSTD) $(WARN) $(OPT)
LDFLAGS := $(filter -fsanitize=%,$(OPT))

BUILD   := build
CORE_SRC := $(wildcard src/core/*.c)
CORE_OBJ := $(patsubst src/core/%.c,$(BUILD)/core/%.o,$(CORE_SRC))

APPS    := train compare_baselines bench_estep kalman_eval
TESTS   := test_arena test_rng test_timer test_linalg test_estep test_fa_limit

APP_BINS  := $(addprefix $(BUILD)/,$(APPS))
TEST_BINS := $(addprefix $(BUILD)/,$(TESTS))

.PHONY: all test clean

# Keep build/core/*.o after `make test-xxx`. Objects made only on the way to a
# pattern-rule target count as "intermediate", and make would delete them,
# forcing a full recompile next time.
.SECONDARY:
all: $(APP_BINS) $(TEST_BINS)

$(BUILD)/core/%.o: src/core/%.c $(wildcard src/core/*.h) | $(BUILD)/core
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%: src/apps/%.c $(CORE_OBJ) | $(BUILD)
	$(CC) $(CFLAGS) $< $(CORE_OBJ) -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD)/test_%: tests/test_%.c tests/test_main.h $(CORE_OBJ) | $(BUILD)
	$(CC) $(CFLAGS) $< $(CORE_OBJ) -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD) $(BUILD)/core:
	mkdir -p $@

test: $(TEST_BINS)
	@for t in $(TEST_BINS); do echo "== $$t"; ./$$t || exit 1; done

# Run one test suite: `make test-rng` builds and runs build/test_rng.
test-%: $(BUILD)/test_%
	./$<

clean:
	rm -rf $(BUILD)
