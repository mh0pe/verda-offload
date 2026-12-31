CC ?= cc
PYTHON ?= python3
OPENMP ?= -fopenmp
HAVE_LZMA := $(shell printf '#include <lzma.h>\nint main(void){return 0;}\n' | $(CC) -x c - -llzma -o /dev/null 2>/dev/null && echo 1 || echo 0)

TARGETS := native/libjoin_native.so native/libtps_v3.so native/libfast_search.so
ifeq ($(HAVE_LZMA),1)
TARGETS += native/liblzma_mt.so
endif

.PHONY: all test
all: $(TARGETS)

native/libjoin_native.so: native/join_native.c native/vesuvius_spatial_core.h
	$(CC) $(CFLAGS) -O3 -std=c99 -ffp-contract=off $(OPENMP) -fPIC -shared $< -o $@ -lm

native/libtps_v3.so: native/tps_v3.c
	$(CC) $(CFLAGS) -O3 -std=c99 -ffp-contract=off -fPIC -shared $< -o $@ -lm

native/libfast_search.so: native/fast_search.c
	$(CC) $(CFLAGS) -O3 -std=c99 -fPIC -shared $< -o $@ -lm

native/liblzma_mt.so: native/lzma_mt.c
	$(CC) $(CFLAGS) -O3 -std=c99 -fPIC -shared $< -o $@ -llzma

test: all
	$(PYTHON) -m pytest -q
