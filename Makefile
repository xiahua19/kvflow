CXX ?= g++
CXXFLAGS ?= -O2 -g
CXXFLAGS += -std=c++20 -Wall -Wextra -Wno-unused-parameter -pthread -Iinclude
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

.PHONY: all lib tests demo python-tests web-tests bench clean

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
