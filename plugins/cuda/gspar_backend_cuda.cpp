// --------------------------------------------------------------------
// GSParLib Multi-Backend Runtime Plugin (CUDA).
// Adapts the CUDA backend of the GSParLib Driver API to the C ABI
// defined in GSPar_PluginABI.hpp.
// The runtime loader uses this interface to access NVIDIA GPUs alongside
// devices exposed by other plugins.
// --------------------------------------------------------------------

#include "../../source/runtime/GSPar_PluginABI.hpp"

#include "../../source/GSPar_CUDA.hpp"

#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <string>

// --------------------------------------------------------------------
// Handles for runtime, device, memory, and kernel objects.
// Memory and kernel handles also store a device reference to select
// the correct CUDA context during multi-GPU execution.
// --------------------------------------------------------------------
struct gspar_runtime_context_t {
    // CUDA instance used to initialize the backend and discover devices.
    GSPar::Driver::CUDA::Instance* instance = nullptr;
};

struct gspar_device_handle_t {
    // Device managed by the Driver API.
    GSPar::Driver::CUDA::Device* device = nullptr; 
    // Device identifier within this backend.
    size_t backend_device_id = 0;
    // Prevents concurrent kernel compilation through the same handle.
    std::mutex compile_mutex; 
};

struct gspar_memory_handle_t {
    // Memory object allocated on the device.
    GSPar::Driver::CUDA::MemoryObject* memory = nullptr;
    // Device associated with the memory object.
    GSPar::Driver::CUDA::Device* device = nullptr;
};

struct gspar_kernel_handle_t {
    // Kernel compiled for the device.
    GSPar::Driver::CUDA::Kernel* kernel = nullptr;
    // Device associated with the kernel.
    GSPar::Driver::CUDA::Device* device = nullptr;
};

namespace {
// --------------------------------------------------------------------
// Error reporting.
// Keep error messages in thread-local storage so concurrent calls do not
// overwrite another thread's message.
// --------------------------------------------------------------------
thread_local std::string last_error_message;

// Store the error message for the current thread.
static void set_last_error(const std::string& message) { last_error_message = message; }

// Copy a string to a fixed-size buffer and ensure null termination.
static inline void copy_c_string(char* destination, size_t destination_size_bytes, const std::string& source_string) {
    if (!destination || destination_size_bytes == 0) return;
    std::snprintf(destination, destination_size_bytes, "%s", source_string.c_str());
    destination[destination_size_bytes - 1] = '\0';
}

// Return a success status without an error message.
static gspar_status_message_t success_status() { return {GSPAR_STATUS_OK, nullptr}; }

// Store the error message and return it with the corresponding status.
static gspar_status_message_t status_with_message(gspar_status_t status, const std::string& message) {
    set_last_error(message);
    return {status, last_error_message.c_str()};
}

// --------------------------------------------------------------------
// Plugin identification.
// The runtime loader uses the ABI version to check plugin compatibility
// and the plugin name to identify the backend implementation.
// --------------------------------------------------------------------
// Return the ABI version implemented by this plugin.
static gspar_abi_version_t cuda_get_abi_version() {
    return {GSPAR_PLUGIN_ABI_VERSION_MAJOR, GSPAR_PLUGIN_ABI_VERSION_MINOR};
}

// Return the name of this plugin.
static const char* cuda_get_plugin_name() { return "cuda"; }

// --------------------------------------------------------------------
// Runtime initialization and destruction.
// Each plugin context stores a reference to the CUDA instance, which
// provides access to the NVIDIA GPUs through the GSParLib Driver API.
// --------------------------------------------------------------------
static gspar_runtime_context_t* cuda_runtime_create() {
    try {
        // Allocate the plugin context.
        auto* runtime_context = new (std::nothrow) gspar_runtime_context_t();
        if (!runtime_context) return nullptr;

        // Obtain the singleton instance of the CUDA backend.
        runtime_context->instance = GSPar::Driver::CUDA::Instance::getInstance();

        // Initialize the CUDA runtime before device discovery.
        runtime_context->instance->init();

        return runtime_context;
    } catch (GSPar::GSParException& exception) {
        set_last_error(exception.what());
        return nullptr;
    } catch (const std::exception& exception) {
        set_last_error(exception.what());
        return nullptr;
    } catch (...) {
        set_last_error("Unknown exception in cuda_runtime_create");
        return nullptr;
    }
}

// Destroy the plugin context without destroying the CUDA instance,
// whose lifetime is managed by the Driver API.
static void cuda_runtime_destroy(gspar_runtime_context_t* runtime_context) {
    delete runtime_context;
}

// --------------------------------------------------------------------
// Device discovery.
// Each plugin enumerates the devices available through its backend.
// The runtime loader combines the devices exposed by all loaded plugins
// into a unified device list, assigning a global index to each device.
// --------------------------------------------------------------------
// Return the number of GPUs available through the CUDA backend.
static size_t cuda_get_device_count(gspar_runtime_context_t* runtime_context) {
    if (!runtime_context || !runtime_context->instance) return 0;
    try {
        return static_cast<size_t>(runtime_context->instance->getGpuCount());
    } catch (...) {
        set_last_error("cuda_get_device_count: exception");
        return 0;
    }
}

// Retrieve device information using the local device index.
static gspar_status_message_t cuda_get_device_info(gspar_runtime_context_t* runtime_context, size_t backend_device_index, gspar_device_info_t* output_device_info) {
    if (!runtime_context || !runtime_context->instance || !output_device_info) {
        return status_with_message(GSPAR_STATUS_INVALID_ARGUMENT, "cuda_get_device_info: invalid argument");
    }

    try {
        // Check whether the device index is valid within this backend.
        if (backend_device_index >= static_cast<size_t>(runtime_context->instance->getGpuCount())) {
            return status_with_message(GSPAR_STATUS_NOT_FOUND, "cuda_get_device_info: device index out of range");
        }

        // Retrieve the device object from the Driver API.
        auto* device = runtime_context->instance->getGpu(backend_device_index);
        if (!device) {
            return status_with_message(GSPAR_STATUS_NOT_FOUND, "cuda_get_device_info: device not found");
        }

        // Initialize the device information structure.
        std::memset(output_device_info, 0, sizeof(*output_device_info));
        
        // Identify the backend and the device within that backend.
        output_device_info->backend = GSPAR_BACKEND_CUDA;
        output_device_info->backend_device_id = backend_device_index;
        copy_c_string(output_device_info->name, sizeof(output_device_info->name), device->getName());

        // Retrieve hardware properties through the Driver API and store
        // them in the device information structure shared by all plugins.
        output_device_info->global_memory_bytes = static_cast<size_t>(device->getGlobalMemorySizeBytes());
        output_device_info->shared_memory_per_compute_unit_bytes = static_cast<size_t>(device->getSharedMemoryPerComputeUnitSizeBytes());
        output_device_info->compute_units = static_cast<size_t>(device->getComputeUnitsCount());
        output_device_info->max_threads_per_block = static_cast<size_t>(device->getMaxThreadsPerBlock());
        output_device_info->warp_size = static_cast<size_t>(device->getWarpSize());
        output_device_info->clock_rate_mhz = static_cast<size_t>(device->getClockRateMHz());
        output_device_info->integrated = device->isIntegratedMainMemory() ? 1u : 0u;
        output_device_info->available = 1u;

        // Retrieve additional CUDA memory properties when available.
        output_device_info->memory_clock_rate_mhz = 0;
#ifdef CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE
        output_device_info->memory_clock_rate_mhz = static_cast<size_t>(device->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE) / 1000);
#endif

        output_device_info->memory_bus_width_bits = 0;
#ifdef CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH
        output_device_info->memory_bus_width_bits = static_cast<size_t>(device->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH));
#endif

        return success_status();
    } catch (GSPar::GSParException& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (const std::exception& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (...) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, "Unknown exception in cuda_get_device_info");
    }
}

// --------------------------------------------------------------------
// Device handles.
// The plugin creates a handle for an existing Driver API device object,
// allowing the runtime to access the device through the common C ABI.
// --------------------------------------------------------------------
// Open a device using its local index within this backend.
static gspar_device_handle_t* cuda_open_device(gspar_runtime_context_t* runtime_context, size_t backend_device_index) {
    if (!runtime_context || !runtime_context->instance) {
        set_last_error("cuda_open_device: invalid runtime context");
        return nullptr;
    }

    try {
        // Check whether the device index is valid within this backend.
        if (backend_device_index >= static_cast<size_t>(runtime_context->instance->getGpuCount())) {
            set_last_error("cuda_open_device: device index out of range");
            return nullptr;
        }

        // Retrieve the existing device object from the Driver API.
        auto* device = runtime_context->instance->getGpu(backend_device_index);
        if (!device) {
            set_last_error("cuda_open_device: device not found");
            return nullptr;
        }

        // Allocate a handle for the selected device.
        auto* device_handle = new (std::nothrow) gspar_device_handle_t();
        if (!device_handle) return nullptr;
        
        // Store the device reference and its local identifier.
        device_handle->device = device;
        device_handle->backend_device_id = backend_device_index;
        
        return device_handle;
    } catch (GSPar::GSParException& exception) {
        set_last_error(exception.what());
        return nullptr;
    } catch (const std::exception& exception) {
        set_last_error(exception.what());
        return nullptr;
    } catch (...) {
        set_last_error("Unknown exception in cuda_open_device");
        return nullptr;
    }
}

// Destroy the device handle without destroying the device object,
// whose lifetime is managed by the Driver API.
static void cuda_close_device(gspar_device_handle_t* device_handle) {
    delete device_handle;
}

// --------------------------------------------------------------------
// Memory allocation.
// Allocate memory on the selected device through the Driver API and
// create a memory handle that can be accessed through the common C ABI.
// --------------------------------------------------------------------
static gspar_memory_handle_t* cuda_memory_allocate(gspar_device_handle_t* device_handle, size_t size_bytes, void* host_pointer, size_t memory_flags) {
    if (!device_handle || !device_handle->device) {
        set_last_error("cuda_memory_allocate: invalid device");
        return nullptr;
    }

    try {
        // Translate the memory access flags into Driver API parameters.
        const bool read_only  = (memory_flags & GSPAR_MEMORY_FLAG_READ_ONLY) != 0;
        const bool write_only = (memory_flags & GSPAR_MEMORY_FLAG_WRITE_ONLY) != 0;

        // Allocate memory on the selected device.
        auto* memory = device_handle->device->malloc(static_cast<long>(size_bytes), host_pointer, read_only, write_only);
        if (!memory) {
            set_last_error("cuda_memory_allocate: backend returned null");
            return nullptr;
        }

        // Allocate a handle for the memory object.
        auto* memory_handle = new (std::nothrow) gspar_memory_handle_t();
        if (!memory_handle) {
            // Release the memory object if the handle cannot be allocated.
            delete memory;
            return nullptr;
        }
        
        // Store the memory object and its associated device.
        // The device reference is used to restore the correct CUDA context
        // during subsequent memory transfers and deallocation.
        memory_handle->memory = memory;
        memory_handle->device = device_handle->device;
        
        return memory_handle;
    } catch (GSPar::GSParException& exception) {
        set_last_error(exception.what());
        return nullptr;
    } catch (const std::exception& exception) {
        set_last_error(exception.what());
        return nullptr;
    } catch (...) {
        set_last_error("Unknown exception in cuda_memory_allocate");
        return nullptr;
    }
}

// --------------------------------------------------------------------
// Memory transfers and deallocation.
// Since a host thread may operate on multiple GPUs, the CUDA context
// associated with the memory object must be activated before performing
// memory transfers or releasing device memory.
// --------------------------------------------------------------------
// Transfer data from host memory to device memory.
static gspar_status_message_t cuda_memory_copy_in(gspar_memory_handle_t* memory_handle) {
    if (!memory_handle || !memory_handle->memory) return status_with_message(GSPAR_STATUS_INVALID_ARGUMENT, "cuda_memory_copy_in: invalid memory handle");

    try {
        // Activate the CUDA context of the associated device.
        if (memory_handle->device) memory_handle->device->getContext();
        
        // Perform the transfer through the Driver API.
        memory_handle->memory->copyIn();
        
        return success_status();
    } catch (GSPar::GSParException& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (const std::exception& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (...) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, "Unknown exception in cuda_memory_copy_in");
    }
}

// Transfer data from device memory to host memory.
static gspar_status_message_t cuda_memory_copy_out(gspar_memory_handle_t* memory_handle) {
    if (!memory_handle || !memory_handle->memory) return status_with_message(GSPAR_STATUS_INVALID_ARGUMENT, "cuda_memory_copy_out: invalid memory handle");

    try {
        // Activate the CUDA context of the associated device.
        if (memory_handle->device) memory_handle->device->getContext();
        
        // Perform the transfer through the Driver API.
        memory_handle->memory->copyOut();
        
        return success_status();
    } catch (GSPar::GSParException& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (const std::exception& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (...) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, "Unknown exception in cuda_memory_copy_out");
    }
}

// Release device memory and destroy the corresponding memory handle.
static void cuda_memory_destroy(gspar_memory_handle_t* memory_handle) {
    if (!memory_handle) return;
    
    try {
        // Activate the CUDA context of the associated device.
        if (memory_handle->device) memory_handle->device->getContext();
    } catch (...) {
        // Continue cleanup if context activation fails.
    }
    
    // Destroy the memory object to release the allocated device memory.
    delete memory_handle->memory;
    memory_handle->memory = nullptr;
    
    // Destroy the memory handle.
    delete memory_handle;
}

// --------------------------------------------------------------------
// Kernel creation and destruction.
// Each kernel is compiled at runtime through the Driver API for a
// specific GPU. The associated device is stored in the kernel handle
// to select the correct CUDA context during subsequent operations.
// --------------------------------------------------------------------
// Compile a kernel for the selected device.
static gspar_kernel_handle_t* cuda_kernel_create(gspar_device_handle_t* device_handle, const char* kernel_source, const char* kernel_name) {
    if (!device_handle || !device_handle->device || !kernel_source || !kernel_name) {
        set_last_error("cuda_kernel_create: invalid argument");
        return nullptr;
    }

    try {
        // Activate the device context before compilation and module loading.
        device_handle->device->getContext();
        
        // Prevent concurrent kernel compilation through the same device handle.
        std::lock_guard<std::mutex> compilation_lock(device_handle->compile_mutex);
        
        // Create the kernel object, compile its source code, and load
        // the resulting module through the Driver API.
        auto* kernel = new (std::nothrow) GSPar::Driver::CUDA::Kernel(device_handle->device, std::string(kernel_source), std::string(kernel_name));
        if (!kernel) {
            set_last_error("cuda_kernel_create: allocation failed");
            return nullptr;
        }

        // Allocate a handle for the kernel object.
        auto* kernel_handle = new (std::nothrow) gspar_kernel_handle_t();
        if (!kernel_handle) {
            // Destroy the kernel object if the handle cannot be allocated.
            delete kernel;
            return nullptr;
        }
        
        // Store the kernel object and its associated device.
        // The device reference is used to restore the correct CUDA context
        // during kernel execution, synchronization, and destruction.
        kernel_handle->kernel = kernel;
        kernel_handle->device = device_handle->device;
        
        return kernel_handle;
    } catch (GSPar::GSParException& exception) {
        set_last_error(exception.what());
        return nullptr;
    } catch (const std::exception& exception) {
        set_last_error(exception.what());
        return nullptr;
    } catch (...) {
        set_last_error("Unknown exception in cuda_kernel_create");
        return nullptr;
    }
}

// Destroy the kernel object and its corresponding handle.
static void cuda_kernel_destroy(gspar_kernel_handle_t* kernel_handle) {
    if (!kernel_handle) return;
    
    try {
        // Activate the CUDA context of the associated device.
        if (kernel_handle->device) kernel_handle->device->getContext();
    } catch (...) {
        // Continue cleanup if context activation fails.
    }
    
    // Destroy the kernel object and release its associated resources.
    delete kernel_handle->kernel;
    kernel_handle->kernel = nullptr;
    
    // Destroy the kernel handle.
    delete kernel_handle;
}

// --------------------------------------------------------------------
// Kernel configuration and parameters.
// The runtime configures the number of threads per block and sets
// kernel parameters through the common C ABI. The plugin forwards
// these operations to the corresponding Driver API kernel object.
// --------------------------------------------------------------------
// Set the number of threads per block in the X dimension.
static gspar_status_message_t cuda_kernel_set_threads_per_block_x(gspar_kernel_handle_t* kernel_handle, size_t threads_per_block_x) {
    if (!kernel_handle || !kernel_handle->kernel) return status_with_message(GSPAR_STATUS_INVALID_ARGUMENT, "cuda_kernel_set_threads_per_block_x: invalid kernel handle");

    try {
        kernel_handle->kernel->setNumThreadsPerBlockForX(static_cast<unsigned long>(threads_per_block_x));
        
        return success_status();
    } catch (GSPar::GSParException& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (const std::exception& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (...) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, "Unknown exception in cuda_kernel_set_threads_per_block_x");
    }
}

// Clear previously registered parameters before setting new ones.
static gspar_status_message_t cuda_kernel_clear_parameters(gspar_kernel_handle_t* kernel_handle) {
    if (!kernel_handle || !kernel_handle->kernel) return status_with_message(GSPAR_STATUS_INVALID_ARGUMENT, "cuda_kernel_clear_parameters: invalid kernel handle");

    try {
        kernel_handle->kernel->clearParameters();
        return success_status();
    } catch (GSPar::GSParException& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (const std::exception& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (...) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, "Unknown exception in cuda_kernel_clear_parameters");
    }
}

// Register a device memory object as a kernel parameter.
static gspar_status_message_t cuda_kernel_set_parameter_memory(gspar_kernel_handle_t* kernel_handle, gspar_memory_handle_t* memory_handle) {
    if (!kernel_handle || !kernel_handle->kernel || !memory_handle || !memory_handle->memory) {
        return status_with_message(GSPAR_STATUS_INVALID_ARGUMENT, "cuda_kernel_set_parameter_memory: invalid argument");
    }

    try {
        // Pass the Driver API memory object stored in the memory handle.
        kernel_handle->kernel->setParameter(memory_handle->memory);
        
        return success_status();
    } catch (GSPar::GSParException& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (const std::exception& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (...) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, "Unknown exception in cuda_kernel_set_parameter_memory");
    }
}

// Register a kernel parameter passed by value.
static gspar_status_message_t cuda_kernel_set_parameter_value(gspar_kernel_handle_t* kernel_handle, size_t parameter_size_bytes, const void* parameter_data) {
    if (!kernel_handle || !kernel_handle->kernel || !parameter_data || parameter_size_bytes == 0) {
        return status_with_message(GSPAR_STATUS_INVALID_ARGUMENT, "cuda_kernel_set_parameter_value: invalid argument");
    }

    try {
        // Pass the parameter size and data without requiring its original type.
        kernel_handle->kernel->setParameter(parameter_size_bytes, const_cast<void*>(parameter_data));
        
        return success_status();
    } catch (GSPar::GSParException& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (const std::exception& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (...) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, "Unknown exception in cuda_kernel_set_parameter_value");
    }
}

// --------------------------------------------------------------------
// Asynchronous kernel execution.
// Kernel launch and synchronization are separate operations to allow
// the runtime to launch kernels on multiple GPUs, potentially from
// different vendors, before waiting for their completion.
// --------------------------------------------------------------------
// Launch a kernel without waiting for its completion.
static gspar_status_message_t cuda_kernel_launch(gspar_kernel_handle_t* kernel_handle, size_t global_size_x) {
    if (!kernel_handle || !kernel_handle->kernel) return status_with_message(GSPAR_STATUS_INVALID_ARGUMENT, "cuda_kernel_launch: invalid kernel handle");

    try {
        // Activate the CUDA context of the associated device.
        if (kernel_handle->device) kernel_handle->device->getContext();
        
        // Define the total number of work-items in the X dimension.
        GSPar::Driver::Dimensions dimensions(static_cast<unsigned long>(global_size_x), 0, 0);
        
        // Launch the kernel asynchronously through the Driver API.
        kernel_handle->kernel->runAsync(dimensions);
        
        return success_status();
    } catch (GSPar::GSParException& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (const std::exception& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (...) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, "Unknown exception in cuda_kernel_launch");
    }
}

// Wait for the completion of a previously launched kernel.
static gspar_status_message_t cuda_kernel_wait(gspar_kernel_handle_t* kernel_handle) {
    if (!kernel_handle || !kernel_handle->kernel) return status_with_message(GSPAR_STATUS_INVALID_ARGUMENT, "cuda_kernel_wait: invalid kernel handle");

    try {
        // Activate the CUDA context of the associated device.
        if (kernel_handle->device) kernel_handle->device->getContext();
        
        // Wait for kernel completion through the Driver API.
        kernel_handle->kernel->waitAsync();
        
        return success_status();
    } catch (GSPar::GSParException& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (const std::exception& exception) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, exception.what());
    } catch (...) {
        return status_with_message(GSPAR_STATUS_BACKEND_ERROR, "Unknown exception in cuda_kernel_wait");
    }
}

// --------------------------------------------------------------------
// Plugin function table.
// All plugins expose the same set of operations through the common C ABI.
// Each plugin maps these operations to its backend implementation,
// allowing the runtime to access different GPU backends uniformly.
// --------------------------------------------------------------------
static const gspar_plugin_vtable_t plugin_vtable = {
    // Plugin identification and ABI version.
    cuda_get_abi_version, // .get_abi_version
    cuda_get_plugin_name, // .plugin_name

    // Runtime initialization and destruction.
    cuda_runtime_create, // .runtime_create
    cuda_runtime_destroy, // .runtime_destroy

    // Device discovery and hardware properties.
    cuda_get_device_count, // .get_device_count
    cuda_get_device_info, // .get_device_info

    // Device handle creation and destruction.
    cuda_open_device, // .open_device
    cuda_close_device, // .close_device

    // Memory allocation, transfers, and deallocation.
    cuda_memory_allocate, // .memory_allocate
    cuda_memory_copy_in, // .memory_copy_in
    cuda_memory_copy_out, // .memory_copy_out
    cuda_memory_destroy, // .memory_destroy

    // Kernel creation and destruction.
    cuda_kernel_create, // .kernel_create
    cuda_kernel_destroy, // .kernel_destroy

    // Kernel configuration and parameters.
    cuda_kernel_set_threads_per_block_x, // .kernel_set_threads_per_block_x
    cuda_kernel_clear_parameters, // .kernel_clear_parameters
    cuda_kernel_set_parameter_memory, // .kernel_set_parameter_memory
    cuda_kernel_set_parameter_value, // .kernel_set_parameter_value

    // Asynchronous kernel execution and synchronization.
    cuda_kernel_launch, // .kernel_launch
    cuda_kernel_wait, // .kernel_wait
};

} // namespace

// --------------------------------------------------------------------
// Plugin entry point.
// After loading the shared library, the runtime loader retrieves this
// function to obtain the plugin function table. The C linkage prevents
// C++ name mangling, allowing the same symbol name to be used across
// all plugins.
// --------------------------------------------------------------------
extern "C" const gspar_plugin_vtable_t* gspar_get_plugin_vtable() {
    return &plugin_vtable;
}
