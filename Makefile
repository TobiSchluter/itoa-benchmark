# Convenience wrapper around the CMake build + plotting pipeline.
#
#   make               configure+build+run+plot with g++-16 (default)
#   make PRESET=clang21 ...   use clang++-21 instead
#   make build         just build
#   make run           run the benchmark (writes result/<preset>.csv)
#   make plots         (re)generate PNGs from the CSV
#   make venv          create the Python venv used for plotting
#   make clean         remove the current build tree
#
# Extra benchmark flags go through ARGS, e.g.:
#   make run ARGS="--modes=admixture --admix=4,5;9,10 --types=u64,i64"

PRESET ?= gcc16
BUILDDIR := build/$(PRESET)
CSV := result/$(PRESET).csv
VENV := .venv
PY := $(VENV)/bin/python

ARGS ?=

.PHONY: all build run plots venv configure clean clean-all

all: run plots

configure:
	cmake --preset $(PRESET)

build: configure
	cmake --build $(BUILDDIR) -j

run: build
	cd $(BUILDDIR) && ./itoa --out=../../$(CSV) $(ARGS)

$(PY):
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install -q matplotlib numpy

venv: $(PY)

# Functions kept in the _zmij subset plots: the zmij variants plus the
# null baseline.
ZMIJ_PLOT_ONLY := null,zmij_scalar,zmij_x64_v1,zmij_x64_v2,zmij_x64_v3,zmij_x64_v4,zmij_x64_native,zmij_jeaiii,zmij_chain64,zmij_chain64s,zmij_chain866,zmij_chain866x3

plots: $(PY)
	$(PY) plot_results.py $(CSV) --outdir result/plots_zen5/$(PRESET)
	$(PY) plot_results.py $(CSV) --outdir result/plots_zen5/$(PRESET) --suffix _zmij --only $(ZMIJ_PLOT_ONLY)

clean:
	rm -rf build/$(PRESET)

clean-all:
	rm -rf build/gcc16 build/clang21
