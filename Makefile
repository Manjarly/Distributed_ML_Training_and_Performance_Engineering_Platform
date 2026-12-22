.PHONY: build-cpp test benchmark clean

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    LIB_EXT := dylib
    SHARED_FLAGS := -dynamiclib
else
    LIB_EXT := so
    SHARED_FLAGS := -shared
endif

CXX ?= clang++
CXXFLAGS := -O3 -std=c++17 -fPIC -pthread -Wall -Wextra
TARGET := cpp/libfused_ops.$(LIB_EXT)

build-cpp: $(TARGET)

$(TARGET): cpp/fused_ops.cpp
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) -o $(TARGET) cpp/fused_ops.cpp
	@echo "Built native C++17 fused ops library: $(TARGET)"

test: build-cpp
	pytest tests/ -v

benchmark: build-cpp
	python3 benchmarks/run_benchmarks.py

clean:
	rm -f cpp/libfused_ops.dylib cpp/libfused_ops.so
	rm -rf .pytest_cache __pycache__ */__pycache__ */*/__pycache__ checkpoints/
