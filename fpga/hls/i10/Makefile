# I10 g++ C-simulation (WSL; header-only Vitis ap_int). Vectors: scripts/i10_vectors.py -> $(TV)/{sstar,dense}/*
#   make csim   -> D1 (CLK), D2 (EVT), D2b (CG) and the dense twin on every vector directory (exit 0 = bit-exact)
CXX ?= g++
VITIS_INC ?= /mnt/c/AMDDesignTools/2026.1/Vitis/include
TV ?= /mnt/c/Users/hapos/i10_build/tv
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -Wno-unused-parameter -isystem $(VITIS_INC)
SRC := i10_common.h ../hls_shim.h tb_i10.cpp
all: csim
build/tb_sstar%: sstar_core.cpp $(SRC)
	mkdir -p build
	$(CXX) $(CXXFLAGS) -DI10_MODE=$* -o $@ sstar_core.cpp tb_i10.cpp
build/tb_dense: dense_core.cpp $(SRC)
	mkdir -p build
	$(CXX) $(CXXFLAGS) -DI10_DENSE -o $@ dense_core.cpp tb_i10.cpp
csim: build/tb_sstar0 build/tb_sstar1 build/tb_sstar2 build/tb_dense
	./build/tb_sstar0 $(TV)/sstar/csim $(TV)/sstar/window
	./build/tb_sstar1 $(TV)/sstar/csim $(TV)/sstar/window
	./build/tb_sstar2 $(TV)/sstar/csim $(TV)/sstar/window
	./build/tb_dense $(TV)/dense/csim $(TV)/dense/window
csim_sstar: build/tb_sstar0 build/tb_sstar1 build/tb_sstar2
	./build/tb_sstar0 $(TV)/sstar/csim $(TV)/sstar/window
	./build/tb_sstar1 $(TV)/sstar/csim $(TV)/sstar/window
	./build/tb_sstar2 $(TV)/sstar/csim $(TV)/sstar/window
clean:
	rm -rf build
.PHONY: all csim csim_sstar clean
