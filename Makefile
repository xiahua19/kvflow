CXX ?= g++
CXXFLAGS ?= -O2 -g
CXXFLAGS += -std=c++20 -Wall -Wextra -Wno-unused-parameter -pthread -Iinclude -MMD -MP
LDFLAGS += -pthread
LDLIBS += -lrt

BUILD := build
LIB := $(BUILD)/libkvflow.a
SHLIB := $(BUILD)/libkvflow.so

CORE_SRC := $(wildcard src/*.cpp)
CORE_OBJ := $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(CORE_SRC))
PIC_OBJ := $(patsubst src/%.cpp,$(BUILD)/pic/%.o,$(CORE_SRC))

TEST_SRC := $(wildcard tests/*.cpp)
TEST_OBJ := $(patsubst tests/%.cpp,$(BUILD)/test/%.o,$(TEST_SRC))

# A header change must rebuild every translation unit that includes it: the
# C++ ABI uses default arguments, which are baked into the caller's symbol.
ALL_OBJ := $(CORE_OBJ) $(PIC_OBJ) $(TEST_OBJ) $(BUILD)/tool/demo.o
-include $(ALL_OBJ:.o=.d)

VLLM_PYTHON ?= python3

.PHONY: all lib tests demo python-tests vllm-e2e vllm-bench web-tests bench clean

all: lib

lib: $(LIB) $(SHLIB)

$(BUILD)/obj/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/pic/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -fPIC -c $< -o $@

$(LIB): $(CORE_OBJ)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(SHLIB): $(PIC_OBJ)
	@mkdir -p $(dir $@)
	$(CXX) -shared -o $@ $^ $(LDFLAGS) $(LDLIBS)

tests: $(BUILD)/kvflow_tests

$(BUILD)/kvflow_tests: $(TEST_OBJ) $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

$(BUILD)/test/%.o: tests/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

demo: $(BUILD)/kvflow_demo

$(BUILD)/kvflow_demo: $(BUILD)/tool/demo.o $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

$(BUILD)/tool/demo.o: tools/demo.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# The Python suite drives the shared library through the ctypes adapter; it
# needs nothing but python3 and build/libkvflow.so.
python-tests: $(SHLIB)
	PYTHONPATH=python python3 -m unittest discover -s python/tests

# Real vLLM on CPU: the same prompts with and without the connector must
# produce identical tokens, and kvflow must report restored pages. Needs a
# python with torch + vllm (VLLM_PYTHON) and the opt-125m weights cached.
vllm-e2e: $(SHLIB)
	PYTHONPATH=python $(VLLM_PYTHON) python/tests/e2e_vllm_cpu.py \
	    --out $(BUILD)/vllm-e2e/kvflow.json
	PYTHONPATH=python $(VLLM_PYTHON) python/tests/e2e_vllm_cpu.py \
	    --baseline --out $(BUILD)/vllm-e2e/baseline.json
	$(VLLM_PYTHON) python/tests/e2e_vllm_cpu.py \
	    --compare $(BUILD)/vllm-e2e/kvflow.json $(BUILD)/vllm-e2e/baseline.json

# Prefix-KV benchmark on CPU vLLM. One engine per mode, VLLM_CPU_KVCACHE_SPACE=2
# GiB and a process-tree RSS/MemAvailable guard keep the memory bounded; the
# SSD tier uses build/bench-ssd on the ext4 volume, not /tmp (tmpfs).
vllm-bench: $(SHLIB)
	@mkdir -p $(BUILD)/vllm-bench
	@for m in none local kvflow-host kvflow-tiered local-reset kvflow-local; do \
	   PYTHONPATH=python $(VLLM_PYTHON) bench/bench_vllm_cpu.py --mode $$m \
	       --out $(BUILD)/vllm-bench/$$m.json || exit 1; \
	 done
	$(VLLM_PYTHON) bench/bench_vllm_cpu.py --report $(BUILD)/vllm-bench/*.json

# The dashboard's own headless tests, plus a pass over payloads dumped from a
# live engine (web/test/dump_live.py writes them). The dump directory is
# cleared first: the workload is deterministic, so a leftover SSD directory from
# the previous run would be recovered and the engine would store nothing.
web-tests:
	node web/test/test_pure.mjs
	rm -rf $(BUILD)/live
	python3 web/test/dump_live.py $(BUILD)/live
	node web/test/test_live.mjs $(BUILD)/live

# CPU data-plane comparison against nano-lmcache's core prefix cache: same
# prompts, same page size, same page budget, host tier only. Needs python3 and
# the sibling nano-lmcache checkout at ../src.
bench: $(BUILD)/kvflow_bench
	python3 bench/bench_vs_nano_lmcache.py

$(BUILD)/kvflow_bench: bench/bench_dataplane.cpp $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LIB) $(LDFLAGS) $(LDLIBS)

clean:
	rm -rf $(BUILD)
