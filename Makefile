NVCC ?= nvcc
ifndef CUDA_ARCH
CUDA_ARCH := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | awk -F. '/^[0-9]+\.[0-9]+$$/ { print "sm_" $$1 $$2; exit }')
CUDA_ARCH := $(or $(CUDA_ARCH),sm_80)
endif
NVCCFLAGS ?= -O2
PYTHON ?= python3
EXAMPLE ?= all

CUDA_SOURCES := $(wildcard cuda/*.cu)
CUDA_BUILD_DIR := build/cuda/$(CUDA_ARCH)
CUDA_EXPORT_SOURCES := $(patsubst cuda/%.cu,$(CUDA_BUILD_DIR)/exports/%.export.cu,$(CUDA_SOURCES))
CUDA_LIBRARY := $(CUDA_BUILD_DIR)/libkernels.so

.PHONY: cuda run run-cuda run-triton bench bench-cuda bench-triton memory memory-cuda memory-triton clean
cuda: $(CUDA_LIBRARY)

# Depend on the source directory so removing a kernel also triggers a relink.
$(CUDA_LIBRARY): $(CUDA_EXPORT_SOURCES) $(CUDA_SOURCES) runner/export_elementwise.cuh $(abspath cuda)
	$(NVCC) -std=c++17 -arch=$(CUDA_ARCH) $(NVCCFLAGS) --shared -Xcompiler=-fPIC -Icuda -Irunner $(CUDA_EXPORT_SOURCES) -o $@

$(CUDA_BUILD_DIR)/exports/%.export.cu: Makefile
	@mkdir -p $(@D)
	@printf '#include <export_elementwise.cuh>\n#include <%s.cu>\nEXPORT_ELEMENTWISE_KERNEL(%s)\n' '$*' '$*' > $@

run-cuda: $(CUDA_LIBRARY)
	$(PYTHON) -m runner --backend cuda --cuda-library "$<" "$(EXAMPLE)"

run-triton:
	$(PYTHON) -m runner --backend triton "$(EXAMPLE)"

run bench memory:
	@status=0; \
	$(MAKE) --silent --no-print-directory $@-cuda || status=$$?; \
	$(MAKE) --silent --no-print-directory $@-triton || status=$$?; \
	exit $$status

bench-cuda: $(CUDA_LIBRARY)
	@$(PYTHON) -m runner --backend cuda --cuda-library "$<" "$(EXAMPLE)" --benchmark

bench-triton:
	@$(PYTHON) -m runner --backend triton "$(EXAMPLE)" --benchmark

memory-cuda: $(CUDA_LIBRARY)
	@$(PYTHON) -m runner --backend cuda --cuda-library "$<" "$(EXAMPLE)" --memory

memory-triton:
	@$(PYTHON) -m runner --backend triton "$(EXAMPLE)" --memory

clean:
	$(RM) -r -- build/cuda
