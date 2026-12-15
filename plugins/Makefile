####################################################################
# GSParLib multi-backend runtime plugins.
# Build the selected backend plugins as shared libraries (.so).
# Run this Makefile from the plugins directory.
#
# By default, all five backends are selected. Set BACKENDS to build
# only the plugins whose development libraries are installed.
#
# Example:
#     make BACKENDS="cuda hip_amd opencl"
#
# The default output directory is plugins/build/. The runtime loader
# searches for the following plugin filenames:
#     libgspar_backend_cuda.so
#     libgspar_backend_hip_amd.so
#     libgspar_backend_hip_nvidia.so
#     libgspar_backend_hip_intel.so
#     libgspar_backend_opencl.so
#
# The build rules track plugin source files, not their included
# headers or compiler flags. Use make -B to force a rebuild after
# changing headers or build configuration.
####################################################################

# Use the POSIX shell to execute build commands.
SHELL := /bin/sh

####################################################################
# Shared backend configuration.
# Load the installation paths shared by the plugins and examples.
####################################################################
include ../config/make.def

####################################################################
# Common build configuration.
# Compile all plugins with a standard C++ compiler using shared
# compiler and linker settings.
####################################################################
# C++ compiler used for the host-side plugin sources.
CXX ?= g++

# Directory for the generated shared libraries.
BUILD_DIR?= build

# Use C++17, optimization, warnings, and position-independent code.
CXXFLAGS_COMMON ?= -std=c++17 -O3 -Wall -Wextra -fPIC

# Include the common GSParLib source directory.
INCLUDES_COMMON ?= -I../source

# Link each plugin as a shared library.
LDFLAGS_SO ?= -shared

####################################################################
# Backend selection and common targets.
# Select the plugins to build using a space-separated list of
# backend names. Individual build targets are also available.
####################################################################
BACKENDS ?= cuda hip_amd hip_nvidia hip_intel opencl

# Declare common targets and selected backend targets as phony.
.PHONY: all help clean $(BACKENDS:%=build-%)

# Build all selected backend plugins.
all: $(BACKENDS:%=build-%)

# Display the available targets and examples of backend selection.
help:
	@echo "GSParLib plugins build"
	@echo ""
	@echo "Targets:"
	@echo "  make [BACKENDS=\"...\"]     Build selected plugins (default: all)"
	@echo "  make build-cuda             Build CUDA plugin"
	@echo "  make build-hip_amd          Build HIP (AMD) plugin"
	@echo "  make build-hip_nvidia       Build HIP (NVIDIA) plugin"
	@echo "  make build-hip_intel        Build HIP (Intel/ChipStar) plugin"
	@echo "  make build-opencl           Build OpenCL plugin"
	@echo "  make clean                  Remove build outputs"
	@echo ""
	@echo "Examples:"
	@echo "  make BACKENDS=\"opencl\""
	@echo "  make BACKENDS=\"cuda hip_amd opencl\""
	@echo ""
	@echo "Edit ../config/make.def to configure backend installation paths."

# Create the output directory before building any plugin.
$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

####################################################################
# CUDA plugin.
# Compile against the CUDA Driver API and NVRTC for runtime kernel
# compilation. Embed the CUDA library directory in the runtime
# library search path.
####################################################################
CUDA_SRC := cuda/gspar_backend_cuda.cpp
CUDA_SO  := $(BUILD_DIR)/libgspar_backend_cuda.so

build-cuda: $(CUDA_SO)

$(CUDA_SO): $(CUDA_SRC) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) $(INCLUDES_COMMON) \
		-I$(CUDA_PATH)/include \
		-o $@ $< \
		$(LDFLAGS_SO) \
		-L$(CUDA_PATH)/lib64 -lcuda -lnvrtc -ldl \
		-Wl,-rpath,$(CUDA_PATH)/lib64

####################################################################
# HIP AMD plugin.
# Select the AMD HIP platform and link against the ROCm HIP runtime
# and HIPRTC. Embed the ROCm library directory in the runtime
# library search path.
####################################################################
HIP_AMD_SRC := hip_amd/gspar_backend_hip_amd.cpp
HIP_AMD_SO  := $(BUILD_DIR)/libgspar_backend_hip_amd.so

build-hip_amd: $(HIP_AMD_SO)

$(HIP_AMD_SO): $(HIP_AMD_SRC) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) $(INCLUDES_COMMON) \
		-I$(HIP_PATH)/include -I$(HIP_PATH)/include/hip -D__HIP_PLATFORM_AMD__ \
		-o $@ $< \
		$(LDFLAGS_SO) \
		-L$(HIP_PATH)/lib -lamdhip64 -lhiprtc -ldl \
		-Wl,-rpath,$(HIP_PATH)/lib

####################################################################
# HIP NVIDIA plugin.
# Select the NVIDIA HIP platform using HIP headers and the compatible
# CUDA Toolkit. Link against the CUDA runtime, driver, and NVRTC,
# and embed the compatible CUDA library directory in the runtime
# library search path.
####################################################################
HIP_NVIDIA_SRC := hip_nvidia/gspar_backend_hip_nvidia.cpp
HIP_NVIDIA_SO  := $(BUILD_DIR)/libgspar_backend_hip_nvidia.so

build-hip_nvidia: $(HIP_NVIDIA_SO)

$(HIP_NVIDIA_SO): $(HIP_NVIDIA_SRC) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) $(INCLUDES_COMMON) \
		-I$(HIP_NVIDIA_PATH)/include -I$(HIP_NVIDIA_PATH)/include/hip -D__HIP_PLATFORM_NVIDIA__ \
		-I$(CUDA_PATH_FOR_HIP_COMPATIBILITY)/include \
		-o $@ $< \
		$(LDFLAGS_SO) \
		-L$(CUDA_PATH_FOR_HIP_COMPATIBILITY)/lib64 -lcudart -lcuda -lnvrtc -ldl \
		-Wl,-rpath,$(CUDA_PATH_FOR_HIP_COMPATIBILITY)/lib64

####################################################################
# HIP Intel plugin.
# Select the SPIR-V HIP platform provided by ChipStar. Use both
# source and build-generated headers and link against the CHIP
# library. Embed the ChipStar build and library directories in
# the runtime library search path.
####################################################################
HIP_INTEL_SRC := hip_intel/gspar_backend_hip_intel.cpp
HIP_INTEL_SO  := $(BUILD_DIR)/libgspar_backend_hip_intel.so

build-hip_intel: $(HIP_INTEL_SO)

$(HIP_INTEL_SO): $(HIP_INTEL_SRC) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) $(INCLUDES_COMMON) \
		-I$(CHIP_HIP_PATH)/include -I$(CHIPSTAR_INCLUDE) -I$(CHIPSTAR_BUILD_INCLUDE) -D__HIP_PLATFORM_SPIRV__ \
		-o $@ $< \
		$(LDFLAGS_SO) \
		-L$(CHIPSTAR_BUILD_DIR) -L$(CHIPSTAR_BUILD_LIB) -L$(CHIPSTAR_BUILD_LIB64) -lCHIP -ldl \
		-Wl,-rpath,$(CHIPSTAR_BUILD_DIR) -Wl,-rpath,$(CHIPSTAR_BUILD_LIB) -Wl,-rpath,$(CHIPSTAR_BUILD_LIB64)

####################################################################
# OpenCL plugin.
# Use the OpenCL headers and library available through the compiler
# and linker search paths. The OpenCL loader provides access to
# the installed vendor implementations.
####################################################################
OPENCL_SRC := opencl/gspar_backend_opencl.cpp
OPENCL_SO  := $(BUILD_DIR)/libgspar_backend_opencl.so

build-opencl: $(OPENCL_SO)

$(OPENCL_SO): $(OPENCL_SRC) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) $(INCLUDES_COMMON) \
		-o $@ $< \
		$(LDFLAGS_SO) \
		-lOpenCL -ldl

####################################################################
# Build cleanup.
# Remove build outputs while preserving the output directory and its
# .gitignore file.
####################################################################
clean:
	@if [ -d "$(BUILD_DIR)" ]; then \
		find "$(BUILD_DIR)" -mindepth 1 -maxdepth 1 ! -name .gitignore -exec rm -rf -- {} +; \
	fi
