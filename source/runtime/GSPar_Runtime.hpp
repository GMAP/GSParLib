#pragma once

// --------------------------------------------------------------------
// GSParLib Runtime API.
// Provides C++ abstractions for device, memory, and kernel objects over
// the common plugin C ABI. Each object forwards operations to the plugin
// associated with its backend without exposing backend-specific objects.
// --------------------------------------------------------------------

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "GSPar_PluginABI.hpp"
#include "../GSPar_Base.hpp"

namespace GSPar {
namespace Runtime {

// --------------------------------------------------------------------
// String conversion and error reporting.
// Convert strings returned through the C ABI and translate unsuccessful
// plugin operations into GSPar exceptions on the C++ runtime side.
// --------------------------------------------------------------------
// Return an empty C string when the supplied pointer is null.
inline const char* _gspar_c_string_or_empty(const char* string) {
    return string ? string : "";
}

// Convert a fixed-size character array without reading beyond its bounds.
inline std::string _gspar_string_from_c_array(const char* character_array, size_t array_size) {
    if (!character_array || array_size == 0) return {};
    size_t string_length = 0;
    while (string_length < array_size && character_array[string_length] != '\0') ++string_length;
    return std::string(character_array, string_length);
}

// Return the name associated with a backend identifier.
inline const char* backendKindToCString(gspar_backend_kind_t backend_kind) {
    switch (backend_kind) {
        case GSPAR_BACKEND_UNKNOWN: return "Unknown";
        case GSPAR_BACKEND_CUDA: return "CUDA";
        case GSPAR_BACKEND_HIP_AMD: return "HIP_AMD";
        case GSPAR_BACKEND_HIP_NVIDIA: return "HIP_NVIDIA";
        case GSPAR_BACKEND_HIP_INTEL: return "HIP_INTEL";
        case GSPAR_BACKEND_OPENCL: return "OpenCL";
        default: return "Unknown";
    }
}

// Convert an unsuccessful plugin status into a GSPar exception.
inline void _gspar_throw_if_failed(const gspar_status_message_t& status_message, const char* operation_name) {
    if (status_message.status == GSPAR_STATUS_SUCCESS) return;
    const std::string message =
        std::string("[GSPar] ") + _gspar_c_string_or_empty(operation_name) + ": " + _gspar_c_string_or_empty(status_message.message);
    throw GSParException(message, "");
}

// Throw a GSPar exception if the plugin returns a null handle.
template <class HandleType>
inline HandleType* _gspar_throw_if_null(HandleType* handle, const char* operation_name) {
    if (handle) return handle;
    const std::string message = std::string("[GSPar] ") + _gspar_c_string_or_empty(operation_name) + ": returned NULL";
    throw GSParException(message, "");
}

// --------------------------------------------------------------------
// Plugin state and device information.
// The runtime loader stores the state of each loaded plugin and converts
// device properties from the C ABI into a common C++ representation.
// --------------------------------------------------------------------
// Store the information needed to access a loaded plugin.
struct PluginState {
    // Path or name used by the loader to open the shared library.
    std::string library_path;
    // Shared library handle managed by the runtime loader.
    void* library_handle = nullptr;
    // Function table provided by the loaded plugin.
    const gspar_plugin_vtable_t* plugin_vtable = nullptr;
    // Plugin context created through the runtime_create operation.
    gspar_runtime_context_t* runtime_context = nullptr;
    // Name reported by the plugin.
    std::string plugin_name;
    // Version information stored by the runtime loader.
    std::string plugin_version;
};

// Represent device properties independently of the backend.
struct DeviceInfo {
    // Backend through which the device is accessed.
    gspar_backend_kind_t backend = GSPAR_BACKEND_UNKNOWN;
    // Device index within its backend, not the global runtime index.
    size_t backendDeviceIndex = 0;

    // Name of the backend.
    std::string backendName;
    // Device name reported by the backend.
    std::string deviceName;

    // Indicates whether the device is available for execution.
    bool available = false;

    // Total global memory capacity in bytes.
    size_t globalMemoryBytes = 0;
    // Number of compute units reported by the backend.
    size_t computeUnits = 0;
    // Maximum number of threads per block.
    size_t maxThreadsPerBlock = 0;
    // Number of threads in a warp or equivalent execution group.
    size_t warpSize = 0;
    // Shared memory capacity per compute unit in bytes.
    size_t sharedMemoryPerComputeUnitBytes = 0;
    // Device clock rate in MHz.
    size_t clockRateMHz = 0;
    // Memory clock rate in MHz.
    size_t memoryClockRateMHz = 0;
    // Memory bus width in bits.
    size_t memoryBusWidthBits = 0;
    // Indicates whether the device is integrated.
    bool integrated = false;
};

// Convert the device information returned through the ABI into a C++ object.
inline DeviceInfo toDeviceInfo(const gspar_device_info_t& abi_device_info) {
    DeviceInfo device_info;
    // Copy the backend identification and device availability.
    device_info.backend = abi_device_info.backend;
    device_info.backendDeviceIndex = abi_device_info.backend_device_id;
    device_info.backendName = backendKindToCString(abi_device_info.backend);
    device_info.deviceName = _gspar_string_from_c_array(abi_device_info.name, sizeof(abi_device_info.name));
    device_info.available = (abi_device_info.available != 0);

    // Copy the hardware properties reported by the plugin.
    device_info.globalMemoryBytes = abi_device_info.global_memory_bytes;
    device_info.computeUnits = abi_device_info.compute_units;
    device_info.maxThreadsPerBlock = abi_device_info.max_threads_per_block;
    device_info.warpSize = abi_device_info.warp_size;
    device_info.sharedMemoryPerComputeUnitBytes = abi_device_info.shared_memory_per_compute_unit_bytes;
    device_info.clockRateMHz = abi_device_info.clock_rate_mhz;
    device_info.memoryClockRateMHz = abi_device_info.memory_clock_rate_mhz;
    device_info.memoryBusWidthBits = abi_device_info.memory_bus_width_bits;
    device_info.integrated = (abi_device_info.integrated != 0);
    
    return device_info;
}

// Forward declarations of the runtime abstractions.

class Device;
class Kernel;

// --------------------------------------------------------------------
// Memory object.
// Represents device memory associated with a host pointer and a size.
// Transfers and deallocation are performed through the plugin that
// created the memory handle.
// --------------------------------------------------------------------
class MemoryObject {
public:
    // Construct an empty memory object.
    MemoryObject() = default;

    // Associate the memory handle with its plugin, allocation size, and host pointer.
    MemoryObject(std::shared_ptr<PluginState> plugin_state,
                 gspar_memory_handle_t* memory_handle,
                 size_t size_bytes,
                 void* host_pointer)
        : plugin_state_(std::move(plugin_state)), memory_handle_(memory_handle), size_bytes_(size_bytes), host_pointer_(host_pointer) {}

    // Prevent copying so the same memory handle is not released twice.
    MemoryObject(const MemoryObject&) = delete;
    MemoryObject& operator=(const MemoryObject&) = delete;

    // Transfer responsibility for releasing the memory handle to another object.
    MemoryObject(MemoryObject&& other_memory) noexcept { *this = std::move(other_memory); }
    MemoryObject& operator=(MemoryObject&& other_memory) noexcept {
        if (this == &other_memory) return *this;
        // Release any handle already associated with this object.
        destroy();
        // Transfer the plugin reference and the associated handle.
        plugin_state_ = std::move(other_memory.plugin_state_);
        memory_handle_ = other_memory.memory_handle_;
        size_bytes_ = other_memory.size_bytes_;
        host_pointer_ = other_memory.host_pointer_;
        // Reset the source handle to prevent releasing the same resource twice.
        other_memory.memory_handle_ = nullptr;
        other_memory.size_bytes_ = 0;
        other_memory.host_pointer_ = nullptr;
        return *this;
    }

    // Release the memory handle when the object is destroyed.
    ~MemoryObject() { destroy(); }

    // Return the allocation size in bytes.
    size_t sizeBytes() const { return size_bytes_; }
    
    // Return the host pointer associated with the allocation.
    void* hostPointer() const { return host_pointer_; }
    
    // Return the memory handle used by the plugin ABI.
    gspar_memory_handle_t* handle() const { return memory_handle_; }

    // Transfer data from host memory to device memory.
    void copyIn() {
        _gspar_throw_if_failed(plugin_state_->plugin_vtable->memory_copy_in(memory_handle_), "memory_copy_in");
    }
    
    // Transfer data from device memory to host memory.
    void copyOut() {
        _gspar_throw_if_failed(plugin_state_->plugin_vtable->memory_copy_out(memory_handle_), "memory_copy_out");
    }

    // Verify the original host pointer and allocation size before copying to device memory.
    void copyIn(const void* host_pointer, size_t size_bytes) {
        if (host_pointer != host_pointer_ || size_bytes != size_bytes_) {
            throw GSParException("[GSPar] copyIn(host,bytes): host pointer/size must match the MemoryObject binding", "");
        }
        copyIn();
    }
    
    // Verify the original host pointer and size before copying to host memory.
    void copyOut(void* host_pointer, size_t size_bytes) {
        if (host_pointer != host_pointer_ || size_bytes != size_bytes_) {
            throw GSParException("[GSPar] copyOut(host,bytes): host pointer/size must match the MemoryObject binding", "");
        }
        copyOut();
    }

    // Release device memory through the plugin and reset the stored handle.
    void destroy() {
        if (!memory_handle_) return;
        plugin_state_->plugin_vtable->memory_destroy(memory_handle_);
        memory_handle_ = nullptr;
        size_bytes_ = 0;
        host_pointer_ = nullptr;
    }

private:
    // Shared reference to the state of the associated plugin.
    std::shared_ptr<PluginState> plugin_state_;
    
    // Memory handle returned by the plugin.
    gspar_memory_handle_t* memory_handle_ = nullptr;
    
    // Size of the allocation in bytes.
    size_t size_bytes_ = 0;
    
    // Host pointer associated with the allocation.
    void* host_pointer_ = nullptr;
};

// --------------------------------------------------------------------
// Kernel.
// Represents a kernel created for a selected device. Configuration,
// parameters, asynchronous execution, and synchronization are
// forwarded to the plugin associated with the kernel handle.
// --------------------------------------------------------------------
class Kernel {
public:
    // Construct an empty kernel object.
    Kernel() = default;

    // Associate the kernel handle with the plugin that created it.
    Kernel(std::shared_ptr<PluginState> plugin_state, gspar_kernel_handle_t* kernel_handle)
        : plugin_state_(std::move(plugin_state)), kernel_handle_(kernel_handle) {}

    // Prevent copying so the same kernel handle is not destroyed twice.
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    // Transfer responsibility for destroying the kernel handle to another object.
    Kernel(Kernel&& other_kernel) noexcept { *this = std::move(other_kernel); }
    Kernel& operator=(Kernel&& other_kernel) noexcept {
        if (this == &other_kernel) return *this;
        // Release any handle already associated with this object.
        destroy();
        // Transfer the plugin reference and the associated handle.
        plugin_state_ = std::move(other_kernel.plugin_state_);
        kernel_handle_ = other_kernel.kernel_handle_;
        // Reset the source handle to prevent releasing the same resource twice.
        other_kernel.kernel_handle_ = nullptr;
        return *this;
    }

    // Destroy the kernel handle when the object is destroyed.
    ~Kernel() { destroy(); }

    // Return the kernel handle used by the plugin ABI.
    gspar_kernel_handle_t* handle() const { return kernel_handle_; }

    // Clear previously registered kernel parameters.
    void clearParameters() {
        _gspar_throw_if_failed(plugin_state_->plugin_vtable->kernel_clear_parameters(kernel_handle_), "kernel_clear_parameters");
    }

    // Set the number of threads per block in the X dimension.
    void setNumThreadsPerBlockForX(size_t threads_per_block_x) {
        _gspar_throw_if_failed(plugin_state_->plugin_vtable->kernel_set_threads_per_block_x(kernel_handle_, threads_per_block_x),
                               "kernel_set_threads_per_block_x");
    }

    // Preserve the alternative name for configuring threads per block.
    void setThreadsPerBlockX(size_t threads_per_block_x) { setNumThreadsPerBlockForX(threads_per_block_x); }

    // Register a device memory object as a kernel parameter.
    void setParameterMemory(const MemoryObject& memory) {
        _gspar_throw_if_failed(plugin_state_->plugin_vtable->kernel_set_parameter_memory(kernel_handle_, memory.handle()),
                               "kernel_set_parameter_memory");
    }

    // Preserve the overload with a constness flag, which the ABI does not carry.
    void setParameterMemory(const MemoryObject& memory, bool /*is_constant*/) { setParameterMemory(memory); }

    // Register a typed value by passing its address and size in bytes.
    template <class ParameterType>
    void setParameter(const ParameterType& parameter_value) {
        setParameterBytes(&parameter_value, sizeof(ParameterType));
    }

    // Register a parameter by passing its data and size in bytes.
    void setParameterBytes(const void* parameter_data, size_t parameter_size_bytes) {
        _gspar_throw_if_failed(plugin_state_->plugin_vtable->kernel_set_parameter_value(kernel_handle_, parameter_size_bytes, parameter_data),
                               "kernel_set_parameter_value");
    }

    // Launch a one-dimensional kernel without waiting for completion.
    void launch1D(size_t global_size_x) {
        _gspar_throw_if_failed(plugin_state_->plugin_vtable->kernel_launch(kernel_handle_, global_size_x), "kernel_launch");
    }

    // Preserve the alternative name for one-dimensional kernel execution.
    void launch(size_t global_size_x) { launch1D(global_size_x); }

    // Wait for completion of a previously launched kernel.
    void wait() {
        _gspar_throw_if_failed(plugin_state_->plugin_vtable->kernel_wait(kernel_handle_), "kernel_wait");
    }

    // Destroy the kernel through the plugin and reset the stored handle.
    void destroy() {
        if (!kernel_handle_) return;
        plugin_state_->plugin_vtable->kernel_destroy(kernel_handle_);
        kernel_handle_ = nullptr;
    }

private:
    // Shared reference to the state of the associated plugin.
    std::shared_ptr<PluginState> plugin_state_;
    
    // Kernel handle returned by the plugin.
    gspar_kernel_handle_t* kernel_handle_ = nullptr;
};

// --------------------------------------------------------------------
// Device.
// Represents a device selected from the unified runtime device list.
// The device handle and plugin state identify the backend used for
// memory allocation and kernel creation.
// --------------------------------------------------------------------
class Device {
public:
    // Construct an empty device object.
    Device() = default;

    // Associate a device handle with its plugin, properties, and global index.
    Device(std::shared_ptr<PluginState> plugin_state,
           gspar_device_handle_t* device_handle,
           const gspar_device_info_t& device_info,
           size_t globalDeviceIndex)
        : plugin_state_(std::move(plugin_state)),
          device_handle_(device_handle),
          globalDeviceIndex_(globalDeviceIndex),
          device_info_(toDeviceInfo(device_info)) {}

    // Prevent copying so the same device handle is not closed twice.
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    // Transfer responsibility for closing the device handle to another object.
    Device(Device&& other_device) noexcept { *this = std::move(other_device); }
    Device& operator=(Device&& other_device) noexcept {
        if (this == &other_device) return *this;
        // Release any handle already associated with this object.
        close();
        // Transfer the plugin reference and the associated handle.
        plugin_state_ = std::move(other_device.plugin_state_);
        device_handle_ = other_device.device_handle_;
        globalDeviceIndex_ = other_device.globalDeviceIndex_;
        device_info_ = std::move(other_device.device_info_);
        // Reset the source handle to prevent releasing the same resource twice.
        other_device.device_handle_ = nullptr;
        other_device.globalDeviceIndex_ = 0;
        return *this;
    }

    // Close the device handle when the object is destroyed.
    ~Device() { close(); }

    // Return the device index within the unified runtime device list.
    size_t globalDeviceIndex() const { return globalDeviceIndex_; }
    
    // Return the backend identifier.
    gspar_backend_kind_t backendKind() const { return device_info_.backend; }
    
    // Return the backend name.
    const std::string& backendName() const { return device_info_.backendName; }
    
    // Return the device name.
    const std::string& deviceName() const { return device_info_.deviceName; }
    
    // Return the hardware properties and identification of the device.
    const DeviceInfo& info() const { return device_info_; }

    // Return the device handle used by the plugin ABI.
    gspar_device_handle_t* handle() const { return device_handle_; }

    // Allocate a specified number of bytes on the selected device.
    MemoryObject malloc(size_t size_bytes, void* host_pointer = nullptr, size_t memory_flags = 0) {
        auto* memory_handle = _gspar_throw_if_null(plugin_state_->plugin_vtable->memory_allocate(device_handle_, size_bytes, host_pointer, memory_flags),
                                         "memory_allocate");
        // Wrap the returned memory handle with its plugin and host association.
        return MemoryObject(plugin_state_, memory_handle, size_bytes, host_pointer);
    }

    // Create a kernel for the selected device using its source code and name.
    Kernel createKernelFromSource(const std::string& kernel_source, const std::string& kernel_name) {
        auto* kernel_handle = _gspar_throw_if_null(plugin_state_->plugin_vtable->kernel_create(device_handle_, kernel_source.c_str(), kernel_name.c_str()),
                                       "kernel_create");
        // Wrap the returned kernel handle with its associated plugin.
        return Kernel(plugin_state_, kernel_handle);
    }

    // Close the device handle through its associated plugin.
    void close() {
        if (!device_handle_) return;
        plugin_state_->plugin_vtable->close_device(device_handle_);
        device_handle_ = nullptr;
    }

private:
    // Shared reference to the state of the associated plugin.
    std::shared_ptr<PluginState> plugin_state_;
    
    // Device handle returned by the plugin.
    gspar_device_handle_t* device_handle_ = nullptr;
    
    // Device index within the unified runtime device list.
    size_t globalDeviceIndex_ = 0;
    
    // Device information converted from the common ABI structure.
    DeviceInfo device_info_;
};

} // namespace Runtime
} // namespace GSPar
