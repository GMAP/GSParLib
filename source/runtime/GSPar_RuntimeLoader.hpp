#pragma once

// --------------------------------------------------------------------
// GSParLib Runtime Loader.
// Discovers and loads backend plugins at runtime through the common C
// ABI and combines their devices into a unified list. Each device is
// associated with its plugin and local index so the runtime can access
// GPUs from different vendors without knowledge of their implementations.
// --------------------------------------------------------------------

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <dlfcn.h>

// --------------------------------------------------------------------
// File system support.
// Use the C++17 file system interface when available. Otherwise, use
// POSIX file status operations to locate plugin shared libraries.
// --------------------------------------------------------------------
#if __cplusplus >= 201703L && __has_include(<filesystem>)
  #include <filesystem>
  #define GSPAR_RUNTIME_HAS_FILESYSTEM 1
#else
  #include <sys/stat.h>
  #define GSPAR_RUNTIME_HAS_FILESYSTEM 0
#endif

#include "GSPar_Runtime.hpp"

namespace GSPar {
namespace Runtime {

// --------------------------------------------------------------------
// Runtime loader.
// A single loader manages the plugin contexts and the unified device
// list. Initialization is performed once, even when multiple host
// threads access the loader concurrently.
// --------------------------------------------------------------------
class RuntimeLoader {
public:
    // Store the identification information of a loaded plugin.
    struct LoadedPlugin {
        // Path or name used to open the shared library.
        std::string library_path;
        // Name reported by the plugin.
        std::string plugin_name;
        // Version information associated with the plugin.
        std::string plugin_version;
    };

    // Represent a device in the unified runtime device list.
    struct FlatDevice {
        // Device index within the unified runtime device list.
        size_t global_device_index = 0;
        // Index of the plugin through which the device is accessed.
        size_t plugin_index = 0;
        // Device index used when opening the device through its plugin.
        size_t backend_device_index = 0;
        // Original device information returned through the common C ABI.
        gspar_device_info_t abi_device_info{};
        // Device information converted into the C++ runtime representation.
        DeviceInfo device_info;
    };

    // Return the singleton loader after initialization.
    static RuntimeLoader& get() {
        static RuntimeLoader instance;
        instance.ensureInitialized();
        return instance;
    }

    // Prevent copying so the same plugin resources are not released twice.
    RuntimeLoader(const RuntimeLoader&) = delete;
    RuntimeLoader& operator=(const RuntimeLoader&) = delete;

    // Destroy plugin contexts before closing their shared libraries.
    ~RuntimeLoader() {
        for (auto& plugin_state : plugin_states_) {
            if (!plugin_state) continue;

            // Release the context through the plugin that created it.
            if (plugin_state->plugin_vtable && plugin_state->runtime_context) {
                plugin_state->plugin_vtable->runtime_destroy(plugin_state->runtime_context);
                plugin_state->runtime_context = nullptr;
            }

            // Keep the HIP Intel shared library loaded as a backend-specific exception.
            if (plugin_state->library_handle && plugin_state->plugin_name != "hip_intel") {
                dlclose(plugin_state->library_handle);
                plugin_state->library_handle = nullptr;
            }
        }
    }

    // Return the number of devices in the unified runtime device list.
    size_t getDeviceCount() {
        ensureInitialized();
        return devices_.size();
    }

    // Return the unified list of devices exposed by the loaded plugins.
    const std::vector<FlatDevice>& getDevices() {
        ensureInitialized();
        return devices_;
    }

    // Return identification information for all loaded plugins.
    const std::vector<LoadedPlugin>& getLoadedPlugins() {
        ensureInitialized();
        return loaded_plugins_public_;
    }

    // Print the unified device list with backend and hardware information.
    void printDevices(std::ostream& output_stream = std::cout) {
        ensureInitialized();
        output_stream << "GSPar RuntimeLoader: " << loaded_plugins_public_.size() << " plugin(s), "
           << devices_.size() << " device(s)\n";

        for (const auto& device : devices_) {
            // Retrieve the identification information of the associated plugin.
            const auto& loaded_plugin = loaded_plugins_public_.at(device.plugin_index);
            output_stream << "  [" << device.global_device_index << "] "
               << loaded_plugin.plugin_name << " (" << loaded_plugin.plugin_version << ")"
               << " :: " << device.device_info.backendName
               << " :: " << device.device_info.deviceName
               << " :: mem=" << device.device_info.globalMemoryBytes
               << "B CU=" << device.device_info.computeUnits
               << " avail=" << (device.device_info.available ? "yes" : "no")
               << "\n";
        }
    }

    // Open a device using its index within the unified runtime device list.
    std::unique_ptr<Device> openDevice(size_t global_device_index) {
        ensureInitialized();

        // Check whether the global device index is valid.
        if (global_device_index >= devices_.size()) {
            throw GSParException("[GSPar] openDevice: invalid global device index", "");
        }

        // Identify the plugin and its local device index from the unified list.
        const FlatDevice& device = devices_[global_device_index];
        auto plugin_state = plugin_states_.at(device.plugin_index);

        // Open the selected device through its associated plugin.
        auto* device_handle = _gspar_throw_if_null(
            plugin_state->plugin_vtable->open_device(plugin_state->runtime_context, device.backend_device_index),
            "device_open");

        // Wrap the returned handle with its plugin and device information.
        return std::make_unique<Device>(plugin_state, device_handle, device.abi_device_info, device.global_device_index);
    }

    // Return the default and user-specified plugin search directories.
    static std::vector<std::string> defaultSearchDirectories() {
        std::vector<std::string> search_directories;

        // Search the plugin build directory and the current working directory.
        search_directories.emplace_back("plugins/build");
        search_directories.emplace_back("./plugins/build");
        search_directories.emplace_back(".");

        // Append directories specified in the GSPAR_PLUGIN_PATH environment
        // variable, using a colon as the directory separator.
        if (const char* environment_value = std::getenv("GSPAR_PLUGIN_PATH")) {
            std::string plugin_path(environment_value);
            size_t directory_start = 0;
            while (directory_start < plugin_path.size()) {
                size_t directory_end = plugin_path.find(':', directory_start);
                if (directory_end == std::string::npos) directory_end = plugin_path.size();
                const std::string directory = plugin_path.substr(directory_start, directory_end - directory_start);
                if (!directory.empty()) search_directories.push_back(directory);
                directory_start = directory_end + 1;
            }
        }
        return search_directories;
    }

private:
    // Restrict construction to the singleton loader.
    RuntimeLoader() = default;

    // Initialize the loader once across all host threads.
    void ensureInitialized() {
        std::call_once(initialization_flag_, [&] { initializePluginsAndDevices(); });
    }

    // Check for an Intel GPU through the vendor identifiers exposed by
    // the Linux Direct Rendering Manager (DRM).
    static bool hasIntelGpu() {
        for (size_t card_index = 0; card_index < 64; ++card_index) {
            char vendor_file_path[64];
            std::snprintf(vendor_file_path, sizeof(vendor_file_path), "/sys/class/drm/card%zu/device/vendor", card_index);

            // Skip entries that do not expose a readable vendor identifier.
            FILE* vendor_file = std::fopen(vendor_file_path, "r");
            if (!vendor_file) continue;

            // Compare the vendor identifier against the Intel PCI vendor ID.
            char vendor_identifier[16] = {0};
            const bool intel_gpu_found = std::fgets(vendor_identifier, sizeof(vendor_identifier), vendor_file) &&
                               std::string(vendor_identifier).find("0x8086") == 0;
            std::fclose(vendor_file);

            if (intel_gpu_found) return true;
        }
        return false;
    }

#if GSPAR_RUNTIME_HAS_FILESYSTEM
    // Check whether a file exists without throwing a file system exception.
    static bool fileExists(const std::filesystem::path& file_path) {
        std::error_code error_code;
        return std::filesystem::exists(file_path, error_code) && !error_code;
    }
#else
    // Check whether a file exists using the POSIX file status interface.
    static bool fileExists(const std::string& file_path) {
        struct stat file_status;
        return ::stat(file_path.c_str(), &file_status) == 0;
    }
#endif

    // --------------------------------------------------------------------
    // Plugin discovery and device enumeration.
    // Search for known plugin libraries, initialize their contexts, and
    // assign a global index to each device that can be queried. The local
    // index and plugin association are retained to open the device later.
    // --------------------------------------------------------------------
    void initializePluginsAndDevices() {
        // Restrict discovery to known plugin filenames.
        static const char* plugin_filenames[] = {
            "libgspar_backend_cuda.so",
            "libgspar_backend_hip.so",
            "libgspar_backend_hip_nvidia.so",
            "libgspar_backend_hip_amd.so",
            "libgspar_backend_hip_intel.so",
            "libgspar_backend_opencl.so",
            "libgspar_backend_levelzero.so"
        };

        const auto search_directories = defaultSearchDirectories();

        for (const char* plugin_filename : plugin_filenames) {
            // Skip the HIP Intel plugin when no Intel GPU is detected.
            if (std::string(plugin_filename) == "libgspar_backend_hip_intel.so" && !hasIntelGpu()) continue;

            std::string library_path;

#if GSPAR_RUNTIME_HAS_FILESYSTEM
            // Search the configured directories in their original order.
            for (const auto& directory : search_directories) {
                std::filesystem::path candidate_path = std::filesystem::path(directory) / plugin_filename;
                if (fileExists(candidate_path)) { library_path = candidate_path.string(); break; }
            }
            // Let the dynamic linker resolve the filename if no explicit path was found.
            if (library_path.empty()) library_path = plugin_filename;
#else
            // Construct candidate paths manually when std::filesystem is unavailable.
            for (const auto& directory : search_directories) {
                std::string candidate_path = directory;
                if (!candidate_path.empty() && candidate_path.back() != '/') candidate_path.push_back('/');
                candidate_path += plugin_filename;
                if (fileExists(candidate_path)) { library_path = candidate_path; break; }
            }
            // Let the dynamic linker resolve the filename if no explicit path was found.
            if (library_path.empty()) library_path = plugin_filename;
#endif

            loadPlugin(library_path);
        }

        // Combine the devices exposed by all initialized plugins into one list.
        size_t global_device_index = 0;
        for (size_t plugin_index = 0; plugin_index < plugin_states_.size(); ++plugin_index) {
            auto plugin_state = plugin_states_[plugin_index];
            if (!plugin_state || !plugin_state->plugin_vtable || !plugin_state->runtime_context) continue;

            // Enumerate devices using the indices local to this plugin.
            const size_t device_count = plugin_state->plugin_vtable->get_device_count(plugin_state->runtime_context);
            for (size_t backend_device_index = 0; backend_device_index < device_count; ++backend_device_index) {
                gspar_device_info_t abi_device_info{};
                const auto status_message = plugin_state->plugin_vtable->get_device_info(plugin_state->runtime_context, backend_device_index, &abi_device_info);
                if (status_message.status != GSPAR_STATUS_SUCCESS) {
                    // Skip devices whose properties could not be retrieved.
                    continue;
                }

                // Store the global index, plugin association, and local device index.
                FlatDevice device;
                device.global_device_index = global_device_index++;
                device.plugin_index = plugin_index;
                device.backend_device_index = backend_device_index;

                // Preserve the original ABI properties and their C++ representation.
                device.abi_device_info = abi_device_info;
                device.device_info = toDeviceInfo(abi_device_info);
                devices_.push_back(std::move(device));
            }
        }
    }

    // --------------------------------------------------------------------
    // Plugin loading.
    // Open a shared library and resolve its common entry point to obtain
    // the function table. Store the table and the plugin context so
    // subsequent operations can be dispatched to the associated backend.
    // --------------------------------------------------------------------
    void loadPlugin(const std::string& library_path) {
        // Avoid loading a plugin again using the same path or filename.
        for (const auto& loaded_plugin : loaded_plugins_public_) {
            if (loaded_plugin.library_path == library_path) return;
        }

        // Resolve symbols immediately and keep them local to the shared library.
        void* library_handle = dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!library_handle) {
            // Missing plugin libraries are permitted.
            return;
        }

        // Resolve the common C entry point exported by every plugin.
        using get_plugin_vtable_function_pointer = const gspar_plugin_vtable_t* (*)();
        auto* entry_point_symbol = dlsym(library_handle, GSPAR_PLUGIN_GET_VTABLE_SYMBOL);
        if (!entry_point_symbol) {
            dlclose(library_handle);
            return;
        }

        // Convert the resolved symbol into a function pointer and retrieve the table.
        auto get_plugin_vtable = reinterpret_cast<get_plugin_vtable_function_pointer>(entry_point_symbol);
        const gspar_plugin_vtable_t* plugin_vtable = get_plugin_vtable();
        if (!plugin_vtable) {
            dlclose(library_handle);
            return;
        }

        // Store the shared library handle, function table, and plugin identification.
        auto plugin_state = std::make_shared<PluginState>();
        plugin_state->library_path = library_path;
        plugin_state->library_handle = library_handle;
        plugin_state->plugin_vtable = plugin_vtable;
        plugin_state->plugin_name = _gspar_c_string_or_empty(plugin_vtable->plugin_name ? plugin_vtable->plugin_name() : nullptr);
        plugin_state->plugin_version = "";

        // Initialize the backend through its common ABI operation.
        plugin_state->runtime_context = plugin_vtable->runtime_create ? plugin_vtable->runtime_create() : nullptr;
        if (!plugin_state->runtime_context) {
            // Retain the loaded plugin for diagnostics without enumerating its devices.
            plugin_states_.push_back(std::move(plugin_state));
            loaded_plugins_public_.push_back({library_path, plugin_states_.back()->plugin_name, plugin_states_.back()->plugin_version});
            return;
        }

        // Keep the internal plugin state and public identification lists in the same order.
        plugin_states_.push_back(std::move(plugin_state));
        loaded_plugins_public_.push_back({library_path, plugin_states_.back()->plugin_name, plugin_states_.back()->plugin_version});
    }

private:
    // Synchronization flag used to initialize the loader once.
    std::once_flag initialization_flag_;
    
    // Internal state of each loaded plugin.
    std::vector<std::shared_ptr<PluginState>> plugin_states_;
    
    // Public identification information, indexed in the same order as plugin_states_.
    std::vector<LoadedPlugin> loaded_plugins_public_;
    
    // Unified list of devices exposed by all initialized plugins.
    std::vector<FlatDevice> devices_;
};

} // namespace Runtime
} // namespace GSPar
