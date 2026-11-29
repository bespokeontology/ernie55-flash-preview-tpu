# SPDX-License-Identifier: Apache-2.0
# Pure-C++17 build system for ERNIE-5.5-Flash-Preview WHT128-HLUT4 Google Cloud TPU companion tools.

CXX        ?= g++
PREFIX_MAP := -ffile-prefix-map=$(CURDIR)=. -fmacro-prefix-map=$(CURDIR)=.
CXXFLAGS   := -std=c++17 -O3 -march=native -Wall -Wextra -Werror $(PREFIX_MAP)

.PHONY: all verify-cpu verify-sanitize clean

all: tools/ernie55_hf_pull tools/tpu_sanitize_verifier tpu/libernie55_cpu_avx512_hlut4.so tpu/test_cpu_hlut4

tools/ernie55_hf_pull: tools/ernie55_hf_pull.cpp include/ernie55_json.hpp
	$(CXX) $(CXXFLAGS) -pthread -Iinclude $< -o $@

tools/tpu_sanitize_verifier: tools/tpu_sanitize_verifier.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

tpu/libernie55_cpu_avx512_hlut4.so: tpu/ernie55_cpu_avx512_hlut4.cpp
	$(CXX) $(CXXFLAGS) -fopenmp -shared -fPIC $< -o $@

tpu/test_cpu_hlut4: tpu/ernie55_cpu_avx512_hlut4.cpp
	$(CXX) $(CXXFLAGS) -fopenmp -DERNIE55_CPU_HLUT4_MAIN $< -o $@

verify-cpu: tpu/test_cpu_hlut4
	./tpu/test_cpu_hlut4

verify-sanitize: tools/tpu_sanitize_verifier
	./tools/tpu_sanitize_verifier .

clean:
	rm -f tools/ernie55_hf_pull tools/tpu_sanitize_verifier tpu/libernie55_cpu_avx512_hlut4.so tpu/test_cpu_hlut4
