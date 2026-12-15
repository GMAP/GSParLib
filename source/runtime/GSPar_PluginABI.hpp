#pragma once

// --------------------------------------------------------------------
// GSParLib Multi-Backend Runtime Plugin ABI.
// Defines the common C interface between the runtime and its plugins.
// Each plugin implements this interface using its own Driver API backend,
// allowing the runtime to access GPUs from different vendors without
// knowledge of the underlying backend implementations.
// --------------------------------------------------------------------

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// --------------------------------------------------------------------
// ABI versioning.
// The runtime loader checks the plugin ABI version before using the
// function table to access the backend.
// --------------------------------------------------------------------
#define GSPAR_PLUGIN_ABI_VERSION_MAJOR 1u
#define GSPAR_PLUGIN_ABI_VERSION_MINOR 0u

typedef struct gspar_abi_version_t {
    // Major version of the plugin ABI.
    size_t major;
    // Minor version of the plugin ABI.
    size_t minor;
} gspar_abi_version_t;

// --------------------------------------------------------------------
// Status and error reporting.
// Plugins report errors through status codes and messages rather than
// allowing C++ exceptions to cross the ABI boundary.
// --------------------------------------------------------------------
typedef enum gspar_status_t {
    GSPAR_STATUS_SUCCESS = 0,
    GSPAR_STATUS_ERROR = 1,
    GSPAR_STATUS_INVALID_ARGUMENT = 2,
    GSPAR_STATUS_NOT_SUPPORTED = 3,
    GSPAR_STATUS_OUT_OF_MEMORY = 4,
    GSPAR_STATUS_BACKEND_ERROR = 5,
    GSPAR_STATUS_INTERNAL_ERROR = 6,
    GSPAR_STATUS_NOT_FOUND = 7
} gspar_status_t;

typedef struct gspar_status_message_t {
    // Status code returned by the plugin operation.
    gspar_status_t status;
    // Error message stored by the plugin, valid until the next ABI call
    // to the same plugin on the current host thread. The caller must not
    // free this string.
    const char* message;
} gspar_status_message_t;

// Return a success status code without a message structure.
#define GSPAR_STATUS_OK (GSPAR_STATUS_SUCCESS)

// Return a success status with no error message.
#define GSPAR_STATUS_MESSAGE_OK ((gspar_status_message_t){GSPAR_STATUS_SUCCESS, NULL})

// --------------------------------------------------------------------
// Handles for runtime, device, memory, and kernel objects.
// Each plugin defines these structures internally. The runtime passes
// pointers to these objects without accessing their implementation.
// --------------------------------------------------------------------
// Context used to access the backend instance.
typedef struct gspar_runtime_context_t gspar_runtime_context_t;

// Handle for a device selected within the backend.
typedef struct gspar_device_handle_t gspar_device_handle_t;

// Handle for a memory object allocated through the backend.
typedef struct gspar_memory_handle_t gspar_memory_handle_t;

// Handle for a kernel created through the backend.
typedef struct gspar_kernel_handle_t gspar_kernel_handle_t;

// --------------------------------------------------------------------
// Memory access flags.
// Flags are passed as a bitmask and translated into backend-specific
// allocation parameters. Plugins may ignore unsupported flags.
// --------------------------------------------------------------------
typedef enum gspar_memory_flags_t {
    GSPAR_MEMORY_FLAG_NONE = 0u, // No specific access restriction requested.
    GSPAR_MEMORY_FLAG_READ_ONLY = 1u << 0, // Read-only access.
    GSPAR_MEMORY_FLAG_WRITE_ONLY = 1u << 1, // Write-only access.
    // Reserved for future memory flags, such as pinned and managed memory.
} gspar_memory_flags_t;

// --------------------------------------------------------------------
// Backend identification.
// Each plugin reports the backend through which a device is accessed.
// --------------------------------------------------------------------
typedef enum gspar_backend_kind_t {
    GSPAR_BACKEND_UNKNOWN = 0,
    GSPAR_BACKEND_CUDA = 1,
    GSPAR_BACKEND_HIP_AMD = 2,
    GSPAR_BACKEND_HIP_NVIDIA = 3,
    GSPAR_BACKEND_HIP_INTEL = 4,
    GSPAR_BACKEND_OPENCL = 5
} gspar_backend_kind_t;

// Maximum device name buffer size, including the null terminator.
#ifndef GSPAR_DEVICE_NAME_MAX
#define GSPAR_DEVICE_NAME_MAX 256
#endif

// --------------------------------------------------------------------
// Device information.
// All plugins report device properties using the same structure. The
// runtime loader uses the backend and local device identifier to access
// devices in its unified device list.
// --------------------------------------------------------------------
typedef struct gspar_device_info_t {
    // Backend through which the device is accessed.
    gspar_backend_kind_t backend;
    // Device identifier within this backend, not the global runtime index.
    size_t backend_device_id;
    // Indicates whether the device is available for execution (1 if usable).
    size_t available;

    // Device name reported by the backend.
    char name[GSPAR_DEVICE_NAME_MAX];

    // Total global memory capacity in bytes.
    size_t global_memory_bytes;
    // Number of compute units reported by the backend.
    size_t compute_units;
    // Maximum number of threads per block.
    size_t max_threads_per_block;

    // Number of threads in a warp or equivalent execution group.
    size_t warp_size;
    // Shared memory capacity per compute unit in bytes.
    size_t shared_memory_per_compute_unit_bytes;

    // Device clock rate in MHz.
    size_t clock_rate_mhz;
    // Memory clock rate in MHz.
    size_t memory_clock_rate_mhz;
    // Memory bus width in bits.
    size_t memory_bus_width_bits;

    // Indicates whether the device is integrated (1 if integrated).
    size_t integrated;
} gspar_device_info_t;

// --------------------------------------------------------------------
// Plugin entry point.
// Each shared library exports gspar_get_plugin_vtable with C linkage.
// The runtime loader resolves this symbol to obtain the function table.
// --------------------------------------------------------------------
typedef struct gspar_plugin_vtable_t gspar_plugin_vtable_t;

#define GSPAR_PLUGIN_GET_VTABLE_SYMBOL "gspar_get_plugin_vtable"

// --------------------------------------------------------------------
// Plugin identification.
// These function pointer types define how the runtime retrieves the ABI
// version and the name of the plugin.
// --------------------------------------------------------------------
// Return the ABI version implemented by the plugin.
typedef gspar_abi_version_t (*gspar_get_abi_version_function_pointer)(void);

// Return the name of the plugin.
typedef const char* (*gspar_get_plugin_name_function_pointer)(void);

// --------------------------------------------------------------------
// Runtime initialization and destruction.
// The runtime creates a separate context for each plugin to access
// its backend without exposing backend-specific objects.
// --------------------------------------------------------------------
// Initialize the backend and return its plugin context.
typedef gspar_runtime_context_t* (*gspar_runtime_create_function_pointer)(void);

// Destroy the plugin context.
typedef void (*gspar_runtime_destroy_function_pointer)(gspar_runtime_context_t* runtime_context);

// --------------------------------------------------------------------
// Device discovery and handles.
// Device indices are local to each backend. The runtime uses them to
// retrieve device information and obtain handles for selected devices.
// --------------------------------------------------------------------
// Return the number of devices available through the backend.
typedef size_t (*gspar_get_device_count_function_pointer)(gspar_runtime_context_t* runtime_context);

// Store the properties of a selected device in the supplied structure.
typedef gspar_status_message_t (*gspar_get_device_info_function_pointer)(
    gspar_runtime_context_t* runtime_context,
    size_t backend_device_index,
    gspar_device_info_t* output_device_info
);

// Open a device using its local index within the backend.
typedef gspar_device_handle_t* (*gspar_open_device_function_pointer)(
    gspar_runtime_context_t* runtime_context,
    size_t backend_device_index
);

// Destroy the handle associated with the selected device.
typedef void (*gspar_close_device_function_pointer)(gspar_device_handle_t* device_handle);

// --------------------------------------------------------------------
// Memory allocation, transfers, and deallocation.
// Each memory operation accesses a device-specific memory object through
// a handle, without exposing the underlying backend memory type.
// --------------------------------------------------------------------
// Allocate memory on the selected device and return a memory handle.
typedef gspar_memory_handle_t* (*gspar_memory_allocate_function_pointer)(
    gspar_device_handle_t* device_handle,
    size_t size_bytes,
    void* host_pointer, // Optional host memory pointer; may be NULL.
    size_t memory_flags // Bitmask defined by gspar_memory_flags_t.
);

// Transfer data from host memory to device memory.
typedef gspar_status_message_t (*gspar_memory_copy_in_function_pointer)(gspar_memory_handle_t* memory_handle);

// Transfer data from device memory to host memory.
typedef gspar_status_message_t (*gspar_memory_copy_out_function_pointer)(gspar_memory_handle_t* memory_handle);

// Release device memory and destroy the corresponding handle.
typedef void (*gspar_memory_destroy_function_pointer)(gspar_memory_handle_t* memory_handle);

// --------------------------------------------------------------------
// Kernel creation and destruction.
// Each plugin prepares the supplied kernel source for the selected
// device and returns a handle to the resulting kernel object.
// --------------------------------------------------------------------
// Create a kernel for the selected device.
typedef gspar_kernel_handle_t* (*gspar_kernel_create_function_pointer)(
    gspar_device_handle_t* device_handle,
    const char* kernel_source,
    const char* kernel_name
);

// Destroy the kernel object and its corresponding handle.
typedef void (*gspar_kernel_destroy_function_pointer)(gspar_kernel_handle_t* kernel_handle);

// --------------------------------------------------------------------
// Kernel parameters.
// The runtime passes device memory handles and values through separate
// operations so the plugin can register them with the backend kernel.
// --------------------------------------------------------------------
// Clear previously registered parameters before setting new ones.
typedef gspar_status_message_t (*gspar_kernel_clear_parameters_function_pointer)(gspar_kernel_handle_t* kernel_handle);

// Register a device memory object as a kernel parameter.
typedef gspar_status_message_t (*gspar_kernel_set_parameter_memory_function_pointer)(
    gspar_kernel_handle_t* kernel_handle,
    gspar_memory_handle_t* memory_handle
);

// Register a parameter by passing its size and data.
typedef gspar_status_message_t (*gspar_kernel_set_parameter_value_function_pointer)(
    gspar_kernel_handle_t* kernel_handle,
    size_t parameter_size_bytes,
    const void* parameter_data
);

// --------------------------------------------------------------------
// Kernel launch configuration.
// The plugin translates the requested execution dimensions into the
// launch configuration required by its backend.
// --------------------------------------------------------------------
// Set the number of threads per block in the X dimension.
typedef gspar_status_message_t (*gspar_kernel_set_threads_per_block_x_function_pointer)(
    gspar_kernel_handle_t* kernel_handle,
    size_t threads_per_block_x
);

// --------------------------------------------------------------------
// Asynchronous kernel execution.
// Kernel launch and synchronization are separate operations to allow
// the runtime to submit work to multiple GPUs, potentially from
// different vendors, before waiting for completion.
// --------------------------------------------------------------------
// Launch a kernel with the total number of work-items in the X dimension.
typedef gspar_status_message_t (*gspar_kernel_launch_function_pointer)(
    gspar_kernel_handle_t* kernel_handle,
    size_t global_size_x
);

// Wait for the completion of a previously launched kernel.
typedef gspar_status_message_t (*gspar_kernel_wait_function_pointer)(gspar_kernel_handle_t* kernel_handle);

// --------------------------------------------------------------------
// Plugin function table.
// Each plugin provides function pointers in the same order so the
// runtime can access different backends through a common interface.
// All operations must be thread-safe unless documented otherwise.
// --------------------------------------------------------------------
struct gspar_plugin_vtable_t {
    // Plugin identification and ABI version.
    gspar_get_abi_version_function_pointer get_abi_version;
    gspar_get_plugin_name_function_pointer plugin_name;

    // Runtime initialization and destruction.
    gspar_runtime_create_function_pointer  runtime_create;
    gspar_runtime_destroy_function_pointer runtime_destroy;

    // Device discovery and hardware properties.
    gspar_get_device_count_function_pointer get_device_count;
    gspar_get_device_info_function_pointer  get_device_info;

    // Device handle creation and destruction.
    gspar_open_device_function_pointer      open_device;
    gspar_close_device_function_pointer     close_device;

    // Memory allocation, transfers, and deallocation.
    gspar_memory_allocate_function_pointer memory_allocate;
    gspar_memory_copy_in_function_pointer  memory_copy_in;
    gspar_memory_copy_out_function_pointer memory_copy_out;
    gspar_memory_destroy_function_pointer  memory_destroy;

    // Kernel creation and destruction.
    gspar_kernel_create_function_pointer kernel_create;
    gspar_kernel_destroy_function_pointer kernel_destroy;

    // Kernel configuration and parameters.
    gspar_kernel_set_threads_per_block_x_function_pointer kernel_set_threads_per_block_x;
    gspar_kernel_clear_parameters_function_pointer        kernel_clear_parameters;
    gspar_kernel_set_parameter_memory_function_pointer    kernel_set_parameter_memory;
    gspar_kernel_set_parameter_value_function_pointer     kernel_set_parameter_value;

    // Asynchronous kernel execution and synchronization.
    gspar_kernel_launch_function_pointer kernel_launch;
    gspar_kernel_wait_function_pointer   kernel_wait;
};

#ifdef __cplusplus
} // extern "C"
#endif
