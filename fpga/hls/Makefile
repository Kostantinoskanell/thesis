# C-simulation of the SNN v2 core with plain g++ (no Xilinx tools needed).
#   make tv     -> export test vectors from the Python golden model (needs the git-ignored assets)
#   make csim   -> build + run the testbench (exit 0 = bit-exact)
#   make tv_f2  -> F2 vectors (closed-loop MuJoCo episode + open-loop stress), scripts/f2_export_vectors.py
#   make csim_f2 -> forward core + plasticity engine (snn_system) C-sim on tv_f2/* (exit 0 = bit-exact)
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

build/tb_plast_engine: snn_system.cpp snn_system.h plast_engine.cpp plast_engine.h tb_plast_engine.cpp snn_core.cpp snn_core.h hls_shim.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ snn_system.cpp plast_engine.cpp tb_plast_engine.cpp

tv_f2:
	cd ../.. && $(PY) scripts/f2_export_vectors.py

csim_f2: build/tb_plast_engine
	./build/tb_plast_engine $(sort $(dir $(wildcard tv_f2/*/expected.bin)))

clean:
	rm -rf build

.PHONY: all tv csim tv_f2 csim_f2 clean
