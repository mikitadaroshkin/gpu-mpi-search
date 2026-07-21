# Build the tiled CUDA kernels.
#
# There is no GPU required to COMPILE these kernels -- only the CUDA toolkit.
# The default `objects` target compiles each .cu to an object file and is the
# proof that the device code is well-formed. `ptx` emits the device assembly,
# and `verbose` prints per-kernel register and shared-memory usage from ptxas.
#
# Running the resulting binaries (the `run-*` conveniences) requires an NVIDIA
# GPU and driver, which this build machine does not have.

NVCC    ?= nvcc
ARCH    ?= sm_70
NVFLAGS ?= -O3 -arch=$(ARCH)

SRCS    := tiled_matmul.cu tiled_cosine.cu
OBJS    := $(SRCS:.cu=.o)
PTXS    := $(SRCS:.cu=.ptx)

.PHONY: all objects ptx verbose clean

all: objects

# Compile-only: proves the kernels build with nvcc, no GPU needed.
objects: $(OBJS)

%.o: %.cu
	$(NVCC) $(NVFLAGS) -c $< -o $@

# Device assembly.
ptx: $(PTXS)

%.ptx: %.cu
	$(NVCC) $(NVFLAGS) -ptx $< -o $@

# Compile with ptxas verbose output: registers + shared-memory bytes per kernel.
verbose:
	$(NVCC) $(NVFLAGS) -Xptxas -v -c tiled_matmul.cu -o tiled_matmul.o
	$(NVCC) $(NVFLAGS) -Xptxas -v -c tiled_cosine.cu -o tiled_cosine.o

clean:
	rm -f $(OBJS) $(PTXS) tiled_matmul tiled_cosine
