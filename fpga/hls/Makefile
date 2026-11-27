# C-simulation of the SNN v2 core with plain g++ (no Xilinx tools needed).
#   make tv     -> export test vectors from the Python golden model (needs the git-ignored assets)
#   make csim   -> build + run the testbench (exit 0 = bit-exact)
PY      ?= ../../.venv/bin/python
CXX     ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas

all: csim

build/tb_snn_core: snn_core.cpp tb_snn_core.cpp snn_core.h hls_shim.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ snn_core.cpp tb_snn_core.cpp

tv:
	cd ../.. && $(PY) scripts/f1_export_vectors.py

csim: build/tb_snn_core
	./build/tb_snn_core tv

clean:
	rm -rf build

.PHONY: all tv csim clean
