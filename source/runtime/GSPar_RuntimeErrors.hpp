#pragma once

// --------------------------------------------------------------------
// GSParLib Multi-Backend Runtime Error Reporting.
// Provides header-only utilities to represent plugin status codes and
// messages and convert backend failures into GSPar exceptions.
// --------------------------------------------------------------------

#include <string>
#include <utility>

#include "GSPar_PluginABI.hpp"
#include "../GSPar_Base.hpp"

namespace GSPar {
namespace Runtime {

// --------------------------------------------------------------------
// Runtime error codes.
// Identify failures related to plugin loading, ABI compatibility,
// runtime arguments, and backend operations.
// --------------------------------------------------------------------
enum class RuntimeErrorCode {
    Success = 0,
    PluginLoadFailed,
    SymbolMissing,
    AbiMismatch,
    InvalidArgument,
    BackendFailure
};

// --------------------------------------------------------------------
// Status representation.
// Store the status code and a copy of the error message so the runtime
// does not depend on the lifetime of the string returned by the plugin.
// --------------------------------------------------------------------
struct Status {
    // Status code returned by the operation.
    gspar_status_t status_code = GSPAR_STATUS_SUCCESS;
    // Error message stored by the runtime.
    std::string message;

    // Construct a success status without an error message.
    Status() = default;

    // Construct a status from a status code and an optional message.
    Status(gspar_status_t code, std::string status_message = {}) : status_code(code), message(std::move(status_message)) {}

    // Copy the status code and message returned through the common C ABI.
    explicit Status(const gspar_status_message_t& status_message)
        : status_code(status_message.status), message(status_message.message ? status_message.message : "") {}

    // Check whether the operation completed successfully.
    bool isSuccess() const { return status_code == GSPAR_STATUS_SUCCESS; }
};

// Return a success status without an error message.
inline Status success_status() { return Status{GSPAR_STATUS_SUCCESS, {}}; }

// Return an error status with the supplied message.
inline Status error_status(std::string message) { return Status{GSPAR_STATUS_ERROR, std::move(message)}; }

// --------------------------------------------------------------------
// Exception handling.
// Convert unsuccessful status codes into GSPar exceptions on the
// runtime side, without propagating exceptions across the common C ABI.
// --------------------------------------------------------------------
// Check the status returned by a plugin operation.
inline void throwIfFailed(const gspar_status_message_t& status_message,
                          const std::string& operation_name = std::string()) {
    if (status_message.status == GSPAR_STATUS_SUCCESS) {
        return;
    }

    // Copy the plugin message or use a default message if none is provided.
    std::string message = (status_message.message ? status_message.message : "GSPar runtime backend error");
    
    // Include the operation name when provided.
    if (!operation_name.empty()) {
        message = operation_name + ": " + message;
    }

    // Throw a GSPar exception with the message and no additional details.
    throw GSPar::GSParException(message, std::string());
}

// Check a status already stored by the runtime.
inline void throwIfFailed(const Status& status, const std::string& operation_name = std::string()) {
    if (status.isSuccess()) {
        return;
    }

    // Use the stored message or a default message if it is empty.
    std::string message = status.message.empty() ? "GSPar runtime backend error" : status.message;
    
    // Include the operation name when provided.
    if (!operation_name.empty()) {
        message = operation_name + ": " + message;
    }

    throw GSPar::GSParException(message, std::string());
}

// --------------------------------------------------------------------
// Plugin error reporting helpers.
// Plugins can store error messages in thread-local storage to prevent
// concurrent host threads from overwriting each other's messages.
// The runtime must copy the message before subsequent calls to the
// same plugin and must not free the returned string.
// --------------------------------------------------------------------
namespace PluginHelpers {

// Return a success status without an error message through the C ABI.
inline gspar_status_message_t success_status() { return {GSPAR_STATUS_OK, nullptr}; }

// Copy the supplied error message into thread-local storage.
inline gspar_status_message_t error_status(const std::string& message) {
    thread_local std::string last_error_message;
    last_error_message = message;
    return gspar_status_message_t{GSPAR_STATUS_ERROR, last_error_message.c_str()};
}

// Move the supplied error message into thread-local storage.
inline gspar_status_message_t error_status(std::string&& message) {
    thread_local std::string last_error_message;
    last_error_message = std::move(message);
    return gspar_status_message_t{GSPAR_STATUS_ERROR, last_error_message.c_str()};
}

} // namespace PluginHelpers

} // namespace Runtime
} // namespace GSPar
