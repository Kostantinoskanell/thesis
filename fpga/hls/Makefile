# C-simulation of the SNN v2 core with plain g++ (no Xilinx tools needed to run; the header-only Vitis
# ap_int.h is used for the F4 narrow types, VITIS_INC below).
#   make tv     -> export test vectors from the Python golden model (needs the git-ignored assets)
#   make csim   -> build + run the testbench (exit 0 = bit-exact)
#   make tv_f2  -> F2 vectors (closed-loop MuJoCo episode + open-loop stress), scripts/f2_export_vectors.py
#   make csim_f2 -> forward core + plasticity engine (snn_system) C-sim on tv_f2/* (exit 0 = bit-exact)
#   make csim_infer -> inference-only top snn_infer (F3) on tv/ frozen + ThreshAdapt (exit 0 = bit-exact)
# F4 build variants (same sources, snn_types.h):
#   (default)  narrow ap_int<W> types = the synthesised IP; diagnostic weight checksums recomputed by the
#              testbench from the DUT memories
#   DIAG=1     -DSNN_DIAG: the IP itself computes the PE_LEARN weight checksums (F3 behaviour)
#   WIDE=1     -DSNN_WIDE: the F3 int32/int64 C types (reference)
#   make range -> -DSNN_RANGE: every narrowed signal records min/max/overflows; prints the width table
#                 (RANGE,... lines) for all three testbenches; fails on any overflow
PY      ?= ../../.venv/bin/python
CXX     ?= g++
VITIS_INC ?= /mnt/c/AMDDesignTools/2026.1/Vitis/include
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas
VARIANT :=
ifeq ($(WIDE),1)
VARIANT += -DSNN_WIDE
endif
ifeq ($(DIAG),1)
VARIANT += -DSNN_DIAG
endif
DEFS := -isystem $(VITIS_INC) $(VARIANT)
SRCS_CORE := snn_core.cpp snn_core.h snn_types.h hls_shim.h

all: csim

build/tb_snn_core: $(SRCS_CORE) tb_snn_core.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(DEFS) -o $@ snn_core.cpp tb_snn_core.cpp

tv:
	cd ../.. && $(PY) scripts/f1_export_vectors.py

csim: build/tb_snn_core
	./build/tb_snn_core tv

build/tb_plast_engine: snn_system.cpp snn_system.h snn_infer.cpp snn_infer.h plast_engine.cpp plast_engine.h tb_plast_engine.cpp $(SRCS_CORE)
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(DEFS) -o $@ snn_system.cpp plast_engine.cpp tb_plast_engine.cpp

build/tb_snn_infer: snn_infer.cpp snn_infer.h tb_snn_core.cpp $(SRCS_CORE)
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(DEFS) -DTB_INFER -o $@ snn_infer.cpp tb_snn_core.cpp

csim_infer: build/tb_snn_infer
	./build/tb_snn_infer tv

tv_f2:
	cd ../.. && $(PY) scripts/f2_export_vectors.py

csim_f2: build/tb_plast_engine
	./build/tb_plast_engine $(sort $(dir $(wildcard tv_f2/*/expected.bin)))

# range proof: separate binaries (build/range/), so they never mix with the default build
RFLAGS := -std=c++17 -O1 -Wall -Wextra -Wno-unknown-pragmas -DSNN_RANGE
range:
	mkdir -p build/range
	$(CXX) $(RFLAGS) -o build/range/tb_snn_core snn_core.cpp tb_snn_core.cpp
	$(CXX) $(RFLAGS) -DTB_INFER -o build/range/tb_snn_infer snn_infer.cpp tb_snn_core.cpp
	$(CXX) $(RFLAGS) -o build/range/tb_plast_engine snn_system.cpp plast_engine.cpp tb_plast_engine.cpp
	./build/range/tb_snn_core tv > build/range/core.txt
	./build/range/tb_snn_infer tv > build/range/infer.txt
	./build/range/tb_plast_engine $(sort $(dir $(wildcard tv_f2/*/expected.bin))) > build/range/f2.txt
	grep -h "PASS\|FAIL\|RANGE-SUMMARY" build/range/*.txt

clean:
	rm -rf build

.PHONY: all tv csim csim_infer tv_f2 csim_f2 range clean
