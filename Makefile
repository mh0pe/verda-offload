CC ?= cc
PYTHON ?= python3
OPENMP ?= -fopenmp

.PHONY: all test
all: native/libjoin_native.so

native/libjoin_native.so: native/join_native.c
	$(CC) $(CFLAGS) -O3 -std=c99 -ffp-contract=off $(OPENMP) -fPIC -shared $< -o $@ -lm

test: all
	$(PYTHON) -m pytest -q
