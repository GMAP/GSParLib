#pragma once

// --------------------------------------------------------------------
// GSParLib Runtime Diagnostics.
// Provides optional helpers to print the unified device list and the
// environment variables used for plugin discovery and runtime compilation.
// The functions are inline so this header can be included directly.
// --------------------------------------------------------------------

#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "GSPar_RuntimeLoader.hpp"

namespace GSPar {
namespace Runtime {
namespace Print {

// --------------------------------------------------------------------
// Environment diagnostics.
// Report the configuration relevant to plugin discovery, backend
// dependencies, and runtime compilation without changing the environment.
// --------------------------------------------------------------------
// Return the value of an environment variable or an empty string if unset.
inline std::string getEnvironmentVariable(const char* variable_name) {
    const char* environment_value = std::getenv(variable_name);
    return environment_value ? std::string(environment_value) : std::string();
}

// Print the relevant environment variables and their descriptions.
inline void printEnvironment(std::ostream& output_stream = std::cout, bool only_set_environment = true) {
    // Store the names and descriptions of the environment variables to report.
    const std::vector<std::pair<const char*, const char*>> environment_variables = {
        {"GSPAR_PLUGIN_DIR", "Single directory containing backend plugins (*.so)"},
        {"GSPAR_PLUGIN_DIRS", "Colon-separated list of directories containing plugins (*.so)"},
        {"LD_LIBRARY_PATH", "Dynamic loader search path (may be required by backend deps)"},
        {"GSPAR_CLANG_BIN", "Path to clang used by runtime compilation (if applicable)"},
        {"GSPAR_CLANG_RES_DIR", "Clang resource dir (clang --print-resource-dir)"},
        {"GSPAR_GCC_INC_DIR", "GCC include dir (gcc -print-file-name=include)"},
        {"GSPAR_CUDA_PATH", "CUDA toolkit root (for CUDA / HIP-NVIDIA paths)"},
        {"GSPAR_HIP_PATH", "ROCm HIP root (for HIP-AMD paths)"},
        {"GSPAR_CHIPSTAR_PATH", "ChipStar root (for HIP-Intel paths)"},
        {"GSPAR_OPENCL_ICD", "OpenCL ICD override (optional)"},
        {"GSPAR_EXTRA_INCLUDES", "Extra include flags appended to JIT compilation"},
        {"GSPAR_EXTRA_DEFINES", "Extra -D flags appended to JIT compilation"},
    };

    output_stream << "[GSPar] Runtime environment\n";
    for (const auto& environment_variable : environment_variables) {
        const std::string environment_value = getEnvironmentVariable(environment_variable.first);

        // Skip unset or empty variables when only configured values are requested.
        if (only_set_environment && environment_value.empty()) {
            continue;
        }

        // Print the variable name, its current value, and its description.
        output_stream << "  " << environment_variable.first << " = " << (environment_value.empty() ? "<unset>" : environment_value) << "\n";
        if (environment_variable.second && *environment_variable.second) {
            output_stream << "      # " << environment_variable.second << "\n";
        }
    }
    output_stream << std::flush;
}

// --------------------------------------------------------------------
// Device and runtime diagnostics.
// Use the runtime loader to report devices exposed by the loaded plugins
// and optionally display the environment used to configure the runtime.
// --------------------------------------------------------------------
// Print the unified list of devices through the runtime loader.
inline void printDevices(std::ostream& output_stream = std::cout) {
    RuntimeLoader::get().printDevices(output_stream);
}

// Print the device list and, optionally, the runtime environment.
inline void printDiagnostics(std::ostream& output_stream = std::cout,
                             bool print_environment = true,
                             bool only_set_environment = true) {
    output_stream << "[GSPar] Runtime diagnostics\n";
    printDevices(output_stream);
    if (print_environment) {
        printEnvironment(output_stream, only_set_environment);
    }
}

} // namespace Print
} // namespace Runtime
} // namespace GSPar
