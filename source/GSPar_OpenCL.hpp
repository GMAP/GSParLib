// --------------------------------------------------------------------
// GSParLib Driver API (OpenCL).
// Implements the GPU programming abstractions of the Driver API using
// OpenCL for device operations and runtime kernel compilation.
// --------------------------------------------------------------------

#ifndef __GSPAR_OPENCL_INCLUDED__
#define __GSPAR_OPENCL_INCLUDED__

#include <string>
#include <map>
#include <mutex>
#include <CL/opencl.h>
#include <regex>
#include <iostream>
#include <cstring>
#include <vector>
#ifdef GSPAR_DEBUG
#include <sstream>
#include <thread>
#endif

// Define vendor-specific execution-group queries when absent from the OpenCL headers.
#ifndef CL_DEVICE_WARP_SIZE_NV
#define CL_DEVICE_WARP_SIZE_NV 0x4003
#endif

#ifndef CL_DEVICE_WAVEFRONT_WIDTH_AMD
#define CL_DEVICE_WAVEFRONT_WIDTH_AMD 0x4043
#endif

#ifndef CL_DEVICE_SUB_GROUP_SIZES_INTEL
#define CL_DEVICE_SUB_GROUP_SIZES_INTEL 0x4108
#endif

// Select the OpenCL device type at compile time.
// Use -DGSPAR_OPENCL_DEVICE_TYPE=CL_DEVICE_TYPE_GPU for GPUs or
// -DGSPAR_OPENCL_DEVICE_TYPE=CL_DEVICE_TYPE_CPU for CPUs.
#ifndef GSPAR_OPENCL_DEVICE_TYPE
#define GSPAR_OPENCL_DEVICE_TYPE CL_DEVICE_TYPE_GPU
#endif

// --------------------------------------------------------------------
// Forward declarations.
// Declare the OpenCL Driver API classes before including the shared base
// classes that depend on these types.
// --------------------------------------------------------------------

namespace GSPar {
    namespace Driver {
        namespace OpenCL {
            class Exception;
            class ExecutionFlow;
            class AsyncExecutionSupport;
            class Instance;
            class Device;
            class Kernel;
            class MemoryObject;
            class ChunkedMemoryObject;
            class StreamElement;
            class KernelGenerator;
        }
    }
}

#include "GSPar_BaseGPUDriver.hpp"

// --------------------------------------------------------------------
// Driver API declarations.
// Define the OpenCL implementations of the shared GPU programming
// abstractions used by the Driver API and Pattern API.
// --------------------------------------------------------------------
namespace GSPar {
    namespace Driver {
        namespace OpenCL {

            // --------------------------------------------------------------------
            // Error reporting.
            // Translate OpenCL error codes into Driver API exceptions.
            // Program build failures can also include the compiler log.
            // --------------------------------------------------------------------

            // Represent errors reported by OpenCL operations.
            class Exception :
                public BaseException<cl_int> {
            protected:
                std::string getErrorString(cl_int code) override;

            public:
                explicit Exception(std::string msg, std::string details = "");
                explicit Exception(cl_int code, std::string details = "");

                static Exception* checkError(cl_int code, std::string details = "");
                static void throwIfFailed(cl_int code, std::string details = "");

                explicit Exception(cl_int code, cl_program program, cl_device_id device);
                static Exception* checkError(cl_int code, cl_program program, cl_device_id device);
                static void throwIfFailed(cl_int code, cl_program program, cl_device_id device);
            };

            // --------------------------------------------------------------------
            // Execution flows.
            // Represent execution flows using OpenCL command queues to submit
            // operations and synchronize their completion.
            // --------------------------------------------------------------------

            class ExecutionFlow :
                virtual public BaseExecutionFlow<ExecutionFlow, Device, cl_command_queue> {
            public:
                ExecutionFlow();
                explicit ExecutionFlow(Device* device);
                virtual ~ExecutionFlow();
                cl_command_queue start() override;
                void synchronize() override;

                static cl_command_queue checkAndStartFlow(Device* device, ExecutionFlow* executionFlow = NULL);
            };

            // --------------------------------------------------------------------
            // Asynchronous execution support.
            // Track OpenCL events and the execution flow associated with asynchronous
            // operations, and provide mechanisms to wait for their completion.
            // --------------------------------------------------------------------

            class AsyncExecutionSupport :
                virtual public BaseAsyncExecutionSupport<cl_event*> {
            protected:
                // Number of OpenCL events associated with the asynchronous operation.
                unsigned int numAsyncEvents = 0;
                // Sequential kernel launches from multiple host threads have been
                // observed to hang in clWaitForEvents.
                // Synchronize the associated execution flow with clFinish when available
                // instead of waiting for individual events.
                // Related reports:
                // https://github.com/fangq/mcxcl/commit/135dc825e2905253ab0626a2b335dfee8b6e741e
                // https://community.intel.com/t5/OpenCL/Is-there-a-driver-watchdog-time-limit-for-Intel-GPU-on-Linux/td-p/1108291
                ExecutionFlow *executionFlow = nullptr;
            public:
                AsyncExecutionSupport(cl_event *asyncObjs = NULL, unsigned int numAsyncEvents = 0);
                virtual ~AsyncExecutionSupport();
                void setBaseAsyncObject(cl_event *asyncObject) override;
                void waitAsync() override;

                void releaseBaseAsyncObject();
                void setBaseAsyncObject(cl_event *asyncObject, unsigned int numAsyncEvents);
                void setExecutionFlowToSynchronize(ExecutionFlow *flow) {
                    this->executionFlow = flow;
                }
                static void waitAllAsync(std::initializer_list<AsyncExecutionSupport*> asyncs);
            };

            // --------------------------------------------------------------------
            // Backend initialization and device discovery.
            // Manage the OpenCL singleton instance and enumerate devices across
            // the available OpenCL platforms using the configured device type.
            // --------------------------------------------------------------------

            class Instance : public BaseInstance<ExecutionFlow, Device, Kernel, MemoryObject, ChunkedMemoryObject, KernelGenerator> {
            protected:
                // Singleton instance of the OpenCL backend.
                static Instance *instance;
                void loadGpuList() override;

            public:
                Instance();
                virtual ~Instance();
                void init() override;
                unsigned int getGpuCount() override;

                static Instance* getInstance();
            };

            // --------------------------------------------------------------------
            // Device management.
            // Represent a device, manage its OpenCL context and default execution
            // flow, expose hardware properties, and create memory and kernel objects.
            // --------------------------------------------------------------------

            class Device :
                public BaseDevice<ExecutionFlow, Kernel, MemoryObject, ChunkedMemoryObject, cl_context, cl_device_id, cl_command_queue> {
            private:
                // Protect access to the device attribute cache.
                mutable std::mutex attributeCacheMutex;
                // Store previously queried hardware attributes.
                std::map<cl_device_info, void*> attributeCache;

            public:
                using BaseDevice<ExecutionFlow, Kernel, MemoryObject, ChunkedMemoryObject, cl_context, cl_device_id, cl_command_queue>::malloc;

                Device();
                explicit Device(cl_device_id deviceId);
                virtual ~Device();
                ExecutionFlow* getDefaultExecutionFlow() override;
                cl_context getContext() override;
                cl_command_queue startDefaultExecutionFlow() override;
                const std::string getName() override;
                unsigned int getComputeUnitsCount() override;
                unsigned int getWarpSize() override;
                unsigned int getMaxThreadsPerBlock() override;
                unsigned long getGlobalMemorySizeBytes() override;
                unsigned long getLocalMemorySizeBytes() override;
                unsigned long getSharedMemoryPerComputeUnitSizeBytes() override;
                unsigned int getClockRateMHz() override;
                bool isIntegratedMainMemory() override;
                MemoryObject* malloc(long size, void* hostPtr = nullptr, bool readOnly = false, bool writeOnly = false) override;
                MemoryObject* malloc(long size, const void* hostPtr = nullptr) override;
                ChunkedMemoryObject* mallocChunked(unsigned int chunks, long chunkSize, void** hostPtr = nullptr, bool readOnly = false, bool writeOnly = false) override;
                ChunkedMemoryObject* mallocChunked(unsigned int chunks, long chunkSize, const void** hostPtr = nullptr) override;
                Kernel* prepareKernel(const std::string kernelSource, const std::string kernelName) override;
                std::vector<Kernel*> prepareKernels(const std::string kernelSource, const std::vector<std::string> kernelNames) override;

                template<class T>
                const T* queryInfoDevice(cl_device_info paramName, bool cacheable = true);
                cl_program compileOCLProgram(std::string source);
            };

            // --------------------------------------------------------------------
            // Kernel management and execution.
            // Manage runtime-compiled kernels, register parameters, configure launch
            // dimensions, and submit asynchronous execution through command queues.
            // --------------------------------------------------------------------

            class Kernel :
                public BaseKernel<ExecutionFlow, Device, MemoryObject, ChunkedMemoryObject, cl_event*>,
                public AsyncExecutionSupport {
            private:
                // OpenCL program built from the kernel source.
                cl_program oclProgram;
                // Kernel handle used to launch the kernel.
                cl_kernel oclKernel;
                // Indicates whether the OpenCL program is shared rather than owned.
                bool isPrecompiled;
                // Store previously queried kernel work-group attributes.
                std::map<cl_kernel_work_group_info, void*> attributeCache;

                void loadOclKernel(const std::string kernelName);

            public:
                Kernel();
                Kernel(Device* device, const std::string kernelSource, const std::string kernelName);
                virtual ~Kernel();
                virtual void cloneInto(BaseKernelBase* baseOther) override;
                int setParameter(MemoryObject* memoryObject) override;
                int setParameter(ChunkedMemoryObject* chunkedMemoryObject) override;
                int setParameter(size_t parmSize, void* parm) override;
                int setParameter(size_t parmSize, const void* parm) override;
                Dimensions getNumBlocksAndThreadsFor(Dimensions dims) override;
                void runAsync(Dimensions max, ExecutionFlow* executionFlow = NULL) override;

                template<class T>
                T* queryInfo(cl_kernel_work_group_info param, bool cacheable = true);
                Kernel(Device* device, cl_program oclProgram, const std::string kernelName);
            };

            // --------------------------------------------------------------------
            // Memory allocation and transfers.
            // Represent a device memory allocation and its associated host memory,
            // supporting synchronous and asynchronous data transfers.
            // --------------------------------------------------------------------

            class MemoryObject :
                public BaseMemoryObject<Exception, ExecutionFlow, Device, cl_mem, cl_event*>,
                public AsyncExecutionSupport {
            private:
                void copy(bool in, bool async, ExecutionFlow* executionFlow = NULL);
                void allocDeviceMemory();

            public:
                MemoryObject(Device* device, size_t size, void* hostPtr, bool readOnly, bool writeOnly);
                MemoryObject(Device* device, size_t size, const void* hostPtr);
                virtual ~MemoryObject();
                void copyIn() override;
                void copyOut() override;
                void copyInAsync(ExecutionFlow* executionFlow = NULL) override;
                void copyOutAsync(ExecutionFlow* executionFlow = NULL) override;
            };

            // --------------------------------------------------------------------
            // Chunked memory allocation and transfers.
            // Represent multiple host memory chunks in one device allocation and
            // support transfers of individual chunks or the entire allocation.
            // --------------------------------------------------------------------

            class ChunkedMemoryObject :
                public BaseChunkedMemoryObject<Exception, ExecutionFlow, Device, cl_mem, cl_event*>,
                public AsyncExecutionSupport {
            private:
                void copy(bool in, bool async, unsigned int chunkFrom, unsigned int chunkTo, ExecutionFlow* executionFlow = NULL);
                void allocDeviceMemory();

            public:
                ChunkedMemoryObject(Device* device, unsigned int chunks, size_t chunkSize, void** hostPointers, bool readOnly, bool writeOnly);
                ChunkedMemoryObject(Device* device, unsigned int chunks, size_t chunkSize, const void** hostPointers);
                virtual ~ChunkedMemoryObject();
                // Transfer all chunks between host and device memory.
                virtual void copyIn() override;
                virtual void copyOut() override;
                virtual void copyInAsync(ExecutionFlow* executionFlow = NULL) override;
                virtual void copyOutAsync(ExecutionFlow* executionFlow = NULL) override;
                // Transfer an individual chunk between host and device memory.
                virtual void copyIn(unsigned int chunk);
                virtual void copyOut(unsigned int chunk);
                virtual void copyInAsync(unsigned int chunk, ExecutionFlow* executionFlow = NULL);
                virtual void copyOutAsync(unsigned int chunk, ExecutionFlow* executionFlow = NULL);
            };

            // --------------------------------------------------------------------
            // Stream elements.
            // Combine execution flow and asynchronous execution support for a
            // stream element associated with a device.
            // --------------------------------------------------------------------

            class StreamElement :
                public BaseStreamElement<ExecutionFlow, Device, cl_event*, cl_command_queue>,
                public AsyncExecutionSupport,
                public ExecutionFlow {
            private:
                Kernel* kernel;
                cl_kernel oclKernel = NULL;

            public:
                explicit StreamElement(Device* device);
                ~StreamElement();
            };

            // --------------------------------------------------------------------
            // Kernel source generation.
            // Generate the OpenCL device functions, qualifiers, and parameter code
            // required by the shared Pattern API.
            // --------------------------------------------------------------------

            class KernelGenerator :
                public BaseKernelGenerator {
            public:
                static const std::string KERNEL_PREFIX;
                static const std::string GLOBAL_MEMORY_PREFIX;
                static const std::string SHARED_MEMORY_PREFIX;
                static const std::string CONSTANT_PREFIX;
                static const std::string DEVICE_FUNCTION_PREFIX;
                const std::string getKernelPrefix() override;
                std::string generateStdFunctions() override;
                std::string replaceMacroKeywords(std::string kernelSource) override;
                std::string generateInitKernel(Pattern::BaseParallelPattern* pattern, Dimensions dims) override;
                std::string generateParams(Pattern::BaseParallelPattern* pattern, Dimensions dims) override;
                std::string generateStdVariables(Pattern::BaseParallelPattern* pattern, Dimensions dims) override;
                std::string generateBatchedParametersInitialization(Pattern::BaseParallelPattern* pattern, Dimensions dims) override;

            };

        }
    }
}

#endif

// --------------------------------------------------------------------
// Driver API implementation.
// Implement the declared abstractions through OpenCL device operations
// and runtime kernel compilation.
// --------------------------------------------------------------------
using namespace GSPar::Driver::OpenCL;

// extern "C" void CL_CALLBACK ocl_pfn_notify(const char *errinfo, const void *private_info, size_t cb, void *user_data) {
//     std::cerr << "OpenCL notified an error: " << errinfo << std::endl;
// }

// --------------------------------------------------------------------
// Error reporting.
// Translate OpenCL error codes into Driver API exceptions.
// Program build failures can also include the compiler log.
// --------------------------------------------------------------------

// Retrieve the symbolic name associated with an OpenCL error code.
std::string Exception::getErrorString(cl_int code) {
    switch(code) {
        // Runtime and JIT compiler errors.
        case 0: return "CL_SUCCESS";
        case -1: return "CL_DEVICE_NOT_FOUND";
        case -2: return "CL_DEVICE_NOT_AVAILABLE";
        case -3: return "CL_COMPILER_NOT_AVAILABLE";
        case -4: return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
        case -5: return "CL_OUT_OF_RESOURCES";
        case -6: return "CL_OUT_OF_HOST_MEMORY";
        case -7: return "CL_PROFILING_INFO_NOT_AVAILABLE";
        case -8: return "CL_MEM_COPY_OVERLAP";
        case -9: return "CL_IMAGE_FORMAT_MISMATCH";
        case -10: return "CL_IMAGE_FORMAT_NOT_SUPPORTED";
        case -11: return "CL_BUILD_PROGRAM_FAILURE";
        case -12: return "CL_MAP_FAILURE";
        case -13: return "CL_MISALIGNED_SUB_BUFFER_OFFSET";
        case -14: return "CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST";
        case -15: return "CL_COMPILE_PROGRAM_FAILURE";
        case -16: return "CL_LINKER_NOT_AVAILABLE";
        case -17: return "CL_LINK_PROGRAM_FAILURE";
        case -18: return "CL_DEVICE_PARTITION_FAILED";
        case -19: return "CL_KERNEL_ARG_INFO_NOT_AVAILABLE";

        // Invalid argument and operation errors.
        case -30: return "CL_INVALID_VALUE";
        case -31: return "CL_INVALID_DEVICE_TYPE";
        case -32: return "CL_INVALID_PLATFORM";
        case -33: return "CL_INVALID_DEVICE";
        case -34: return "CL_INVALID_CONTEXT";
        case -35: return "CL_INVALID_QUEUE_PROPERTIES";
        case -36: return "CL_INVALID_COMMAND_QUEUE";
        case -37: return "CL_INVALID_HOST_PTR";
        case -38: return "CL_INVALID_MEM_OBJECT";
        case -39: return "CL_INVALID_IMAGE_FORMAT_DESCRIPTOR";
        case -40: return "CL_INVALID_IMAGE_SIZE";
        case -41: return "CL_INVALID_SAMPLER";
        case -42: return "CL_INVALID_BINARY";
        case -43: return "CL_INVALID_BUILD_OPTIONS";
        case -44: return "CL_INVALID_PROGRAM";
        case -45: return "CL_INVALID_PROGRAM_EXECUTABLE";
        case -46: return "CL_INVALID_KERNEL_NAME";
        case -47: return "CL_INVALID_KERNEL_DEFINITION";
        case -48: return "CL_INVALID_KERNEL";
        case -49: return "CL_INVALID_ARG_INDEX";
        case -50: return "CL_INVALID_ARG_VALUE";
        case -51: return "CL_INVALID_ARG_SIZE";
        case -52: return "CL_INVALID_KERNEL_ARGS";
        case -53: return "CL_INVALID_WORK_DIMENSION";
        case -54: return "CL_INVALID_WORK_GROUP_SIZE";
        case -55: return "CL_INVALID_WORK_ITEM_SIZE";
        case -56: return "CL_INVALID_GLOBAL_OFFSET";
        case -57: return "CL_INVALID_EVENT_WAIT_LIST";
        case -58: return "CL_INVALID_EVENT";
        case -59: return "CL_INVALID_OPERATION";
        case -60: return "CL_INVALID_GL_OBJECT";
        case -61: return "CL_INVALID_BUFFER_SIZE";
        case -62: return "CL_INVALID_MIP_LEVEL";
        case -63: return "CL_INVALID_GLOBAL_WORK_SIZE";
        case -64: return "CL_INVALID_PROPERTY";
        case -65: return "CL_INVALID_IMAGE_DESCRIPTOR";
        case -66: return "CL_INVALID_COMPILER_OPTIONS";
        case -67: return "CL_INVALID_LINKER_OPTIONS";
        case -68: return "CL_INVALID_DEVICE_PARTITION_COUNT";

        // Extension-specific errors.
        case -1000: return "CL_INVALID_GL_SHAREGROUP_REFERENCE_KHR";
        case -1001: return "CL_PLATFORM_NOT_FOUND_KHR";
        case -1002: return "CL_INVALID_D3D10_DEVICE_KHR";
        case -1003: return "CL_INVALID_D3D10_RESOURCE_KHR";
        case -1004: return "CL_D3D10_RESOURCE_ALREADY_ACQUIRED_KHR";
        case -1005: return "CL_D3D10_RESOURCE_NOT_ACQUIRED_KHR";
        default: return "Unknown OpenCL error";
    }
}

Exception::Exception(std::string msg, std::string details) : BaseException(msg, details) { }
Exception::Exception(cl_int code, std::string details) : BaseException(code, details) {
    // Call the virtual function after base-class construction.
    this->msg = this->getErrorString(code);
}
Exception* Exception::checkError(cl_int code, std::string details) {
    return BaseException::checkError<Exception>(code, CL_SUCCESS, details);
}
void Exception::throwIfFailed(cl_int code, std::string details) {
    BaseException::throwIfFailed<Exception>(code, CL_SUCCESS, details);
}

// Include the OpenCL program build log when compilation fails.
Exception::Exception(cl_int code, cl_program program, cl_device_id device) : Exception(code) {
    if (code == CL_BUILD_PROGRAM_FAILURE) {
        size_t log_size;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        char *log = new char[log_size];
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
        this->msg += std::string(" - ") + std::string(log);
    }
}
Exception* Exception::checkError(cl_int code, cl_program program, cl_device_id device) {
    if (code != CL_SUCCESS) {
        return new Exception(code, program, device);
    }
    return NULL;
}
void Exception::throwIfFailed(cl_int code, cl_program program, cl_device_id device) {
    Exception* ex = Exception::checkError(code, program, device);
    if (ex != NULL) {
        throw *ex;
    }
}

// --------------------------------------------------------------------
// Execution flows.
// Represent execution flows using OpenCL command queues to submit
// operations and synchronize their completion.
// --------------------------------------------------------------------

ExecutionFlow::ExecutionFlow() : BaseExecutionFlow() { }
ExecutionFlow::ExecutionFlow(Device* device) : BaseExecutionFlow(device) { }
// Release the command queue and report any error encountered during cleanup.
ExecutionFlow::~ExecutionFlow() {
    // Report cleanup errors without throwing from the destructor.
    if (this->flowObject) {
        #ifdef GSPAR_DEBUG
            std::stringstream ss; // Using stringstream eases multi-threaded debugging
            ss << "[" << std::this_thread::get_id() << " GSPar ExFlow] Releasing command queue " << this << std::endl;
            std::cout << ss.str();
            ss.str("");
        #endif
        Exception* ex = Exception::checkError( clReleaseCommandQueue(this->flowObject) );
        if (ex != nullptr) {
            std::cerr << "Failed when releasing OpenCL command queue of execution flow: ";
            std::cerr << ex->what() << " - " << ex->getDetails() << std::endl;
            delete ex;
        }
    }
}
// Create an OpenCL command queue on demand for the associated device.
cl_command_queue ExecutionFlow::start() {
    if (!this->device) {
        // An execution flow requires an associated device.
        throw Exception("A device is required to start an execution flow", defaultExceptionDetails());
    }
    if (!this->flowObject) {
        this->device = device;
        cl_int status;
        this->flowObject = clCreateCommandQueue(device->getContext(), device->getBaseDeviceObject(), 0, &status);
        throwExceptionIfFailed(status);
    }
    return this->getBaseFlowObject();
}
// Wait for all operations submitted to this execution flow.
void ExecutionFlow::synchronize() {
    #ifdef GSPAR_DEBUG
        std::stringstream ss; // Using stringstream eases multi-threaded debugging
        ss << "[" << std::this_thread::get_id() << " GSPar ExFlow " << this << "] Synchronizing" << std::endl;
        std::cout << ss.str();
        ss.str("");
    #endif
    // clEnqueueMarker(cl_command_queue, cl_event) is deprecated in OpenCL 1.2

    // cl_event evt;
    // throwExceptionIfFailed( clEnqueueMarkerWithWaitList(this->getBaseFlowObject(), 0, NULL, &evt) );
    // throwExceptionIfFailed( clWaitForEvents(1, &evt) );
    // throwExceptionIfFailed( clReleaseEvent(evt) );
    throwExceptionIfFailed( clFinish(this->flowObject) );
}
// Obtain the supplied execution flow or the default flow of the device.
cl_command_queue ExecutionFlow::checkAndStartFlow(Device* device, ExecutionFlow* executionFlow) {
    return BaseExecutionFlow::checkAndStartFlow(device, executionFlow);
}

// --------------------------------------------------------------------
// Asynchronous execution support.
// Track OpenCL events and the execution flow associated with asynchronous
// operations, and provide mechanisms to wait for their completion.
// --------------------------------------------------------------------

AsyncExecutionSupport::AsyncExecutionSupport(cl_event *asyncObjs, unsigned int numAsyncEvents) :
        BaseAsyncExecutionSupport(asyncObjs), numAsyncEvents(numAsyncEvents) { }
// Release the recorded events without propagating exceptions from the destructor.
AsyncExecutionSupport::~AsyncExecutionSupport() {
    try {
        this->releaseBaseAsyncObject();
    } catch (GSPar::GSParException &ex) { // We don't throw exceptions on destructors
        std::cerr << "Failed when releasing OpenCL event on AsyncExecutionSupport destructor: ";
        std::cerr << ex.what() << " - " << ex.getDetails() << std::endl;
        this->asyncObject = NULL;
    }
}
// Register a single event for asynchronous synchronization.
void AsyncExecutionSupport::setBaseAsyncObject(cl_event *asyncObject) {
    this->setBaseAsyncObject(asyncObject, 1);
}
// Replace the recorded events and update their count.
void AsyncExecutionSupport::setBaseAsyncObject(cl_event *asyncObject, unsigned int numAsyncEvents) {
    this->releaseBaseAsyncObject(); // Release current object
    BaseAsyncExecutionSupport::setBaseAsyncObject(asyncObject);
    this->numAsyncEvents = numAsyncEvents;
}
// Synchronize the recorded execution flow or wait for its associated events.
void AsyncExecutionSupport::waitAsync() {
    if (this->executionFlow) {
        this->executionFlow->synchronize();
    } else if (this->asyncObject) {
        #ifdef GSPAR_DEBUG
            std::stringstream ss; // Using stringstream eases multi-threaded debugging
            ss << "[" << std::this_thread::get_id() << " GSPar Async " << this << "] Waiting for " << this->numAsyncEvents << " events: " << this->asyncObject << std::endl;
            std::cout << ss.str();
            ss.str("");

            // CL_QUEUED: 3
            // CL_SUBMITTED: 2
            // CL_RUNNING: 1
            // CL_COMPLETE: 0
            cl_int status;
            throwExceptionIfFailed( clGetEventInfo(*this->asyncObject, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(cl_int), &status, NULL) );
            // CL_COMMAND_NDRANGE_KERNEL: 4592
            // CL_COMMAND_TASK: 4593
            // CL_COMMAND_NATIVE_KERNEL: 4594
            // CL_COMMAND_READ_BUFFER: 4595
            // CL_COMMAND_WRITE_BUFFER: 4596
            // CL_COMMAND_COPY_BUFFER: 4597
            // CL_COMMAND_READ_IMAGE: 4598
            // CL_COMMAND_WRITE_IMAGE: 4599
            // CL_COMMAND_COPY_IMAGE: 4600
            // CL_COMMAND_COPY_BUFFER_TO_IMAGE: 4602
            // CL_COMMAND_COPY_IMAGE_TO_BUFFER: 4601
            // CL_COMMAND_MAP_BUFFER: 4603
            // CL_COMMAND_MAP_IMAGE: 4604
            // CL_COMMAND_UNMAP_MEM_OBJECT: 4605
            // CL_COMMAND_MARKER: 4606
            // CL_COMMAND_ACQUIRE_GL_OBJECTS: 4607
            // CL_COMMAND_RELEASE_GL_OBJECTS: 4608
            // CL_COMMAND_READ_BUFFER_RECT: 4609
            // CL_COMMAND_WRITE_BUFFER_RECT: 4610
            // CL_COMMAND_COPY_BUFFER_RECT: 4611
            // CL_COMMAND_USER: 4612
            // CL_COMMAND_BARRIER: 4613
            // CL_COMMAND_MIGRATE_MEM_OBJECTS: 4614
            // CL_COMMAND_FILL_BUFFER: 4615
            // CL_COMMAND_FILL_IMAGE: 4616
            // CL_COMMAND_GL_FENCE_SYNC_OBJECT_KHR: 8205
            cl_command_type type;
            throwExceptionIfFailed( clGetEventInfo(*this->asyncObject, CL_EVENT_COMMAND_TYPE, sizeof(cl_command_type), &type, NULL) );

            ss << "[" << std::this_thread::get_id() << " GSPar Async " << this << "] Event " << this->asyncObject << " of type " << type << " is of status " << status << std::endl;
            std::cout << ss.str();
            ss.str("");
        #endif

        throwExceptionIfFailed( clWaitForEvents(this->numAsyncEvents, this->asyncObject) );
    }
    this->releaseBaseAsyncObject();
}
// Release the recorded events and clear the asynchronous execution state.
void AsyncExecutionSupport::releaseBaseAsyncObject() {
    if (this->executionFlow) {
        // Clear the non-owning execution flow reference.
        this->executionFlow = nullptr;
    }
    if (this->asyncObject) {
        #ifdef GSPAR_DEBUG
            std::stringstream ss; // Using stringstream eases multi-threaded debugging
            ss << "[" << std::this_thread::get_id() << " GSPar Async " << this << "] Releasing " << this->numAsyncEvents << " events: " << this->asyncObject << std::endl;
            std::cout << ss.str();
            ss.str("");
        #endif
        for (unsigned int i = 0; i < this->numAsyncEvents; i++) {
            throwExceptionIfFailed( clReleaseEvent(this->asyncObject[i]) );
        }
        this->asyncObject = NULL;
    }
    this->clearRunningAsync(); // We can't be running async since we don't have the async objects anymore
}
// Wait for the events associated with the supplied objects.
void AsyncExecutionSupport::waitAllAsync(std::initializer_list<AsyncExecutionSupport*> asyncs) {
    std::vector<cl_event> oclEvents;
    #ifdef GSPAR_DEBUG
        std::stringstream ss; // Using stringstream eases multi-threaded debugging
        ss << "[" << std::this_thread::get_id() << " GSPar Async] Waiting for all async events" << std::endl;
        std::cout << ss.str();
        ss.str("");
    #endif
    for (auto async : asyncs) {
        // std::cout << "Waiting for all cl_events " << async->asyncObject << " " << *async->asyncObject << std::endl;
        oclEvents.insert(oclEvents.end(), async->getBaseAsyncObject(), async->getBaseAsyncObject()+async->numAsyncEvents);
    }
    if (oclEvents.size() > 0) {
        throwExceptionIfFailed( clWaitForEvents(oclEvents.size(), oclEvents.data()) );
    }
    for (auto async : asyncs) {
        async->releaseBaseAsyncObject();
    }
}

// --------------------------------------------------------------------
// Backend initialization and device discovery.
// Manage the OpenCL singleton instance and enumerate devices across
// the available OpenCL platforms using the configured device type.
// --------------------------------------------------------------------

Instance *Instance::instance = nullptr;

// Rebuild the device list by enumerating the configured device type across platforms.
void Instance::loadGpuList() {
    this->clearGpuList();
    
    // Query the available OpenCL platforms.
    cl_uint platformCount;
    throwExceptionIfFailed(clGetPlatformIDs(0, NULL, &platformCount));

    cl_platform_id* platforms = new cl_platform_id[platformCount];
    throwExceptionIfFailed(clGetPlatformIDs(platformCount, platforms, NULL));

    for (unsigned int i = 0; i < platformCount; ++i) {
        cl_uint deviceCount = 0;
        // Skip platforms that do not expose devices of the selected type.
        cl_int status = clGetDeviceIDs(platforms[i], GSPAR_OPENCL_DEVICE_TYPE, 0, NULL, &deviceCount);
        if (status == CL_DEVICE_NOT_FOUND){
            continue;
        }
        throwExceptionIfFailed(status);

        cl_device_id* deviceIds = new cl_device_id[deviceCount];
        throwExceptionIfFailed(clGetDeviceIDs(platforms[i], GSPAR_OPENCL_DEVICE_TYPE, deviceCount, deviceIds, NULL));

        for (unsigned int d = 0; d < deviceCount; ++d) {
            this->devices.push_back(new Device(deviceIds[d]));
        }

        delete[] deviceIds;
    }

    delete[] platforms;
}

Instance::Instance() : BaseInstance(Runtime::GSPAR_RT_OPENCL) { }
Instance::~Instance() {
    #ifdef GSPAR_DEBUG
        std::stringstream ss; // Using stringstream eases multi-threaded debugging
        ss << "[" << std::this_thread::get_id() << " GSPar Instance] Deleting Singleton instance " << this << std::endl;
        std::cout << ss.str();
        ss.str("");
    #endif
    Instance::instance = nullptr;
}
// Return the singleton instance, creating it on the first request.
Instance* Instance::getInstance() {
    // TODO: Implement thread-safe singleton initialization.
    if (!instance) {
        instance = new Instance();
    }
    return instance;
}

// Mark the OpenCL backend as initialized.
void Instance::init() {
    this->instanceInitiated = true;
}

// Count the devices of the configured type across the available platforms.
unsigned int Instance::getGpuCount() {
    cl_uint numPlatforms = 0;

    cl_int err = clGetPlatformIDs(0, nullptr, &numPlatforms);
    if (err != CL_SUCCESS || numPlatforms == 0){
        return 0;
    }

    std::vector<cl_platform_id> platforms(numPlatforms);
    clGetPlatformIDs(numPlatforms, platforms.data(), nullptr);

    int gpuCount = 0;

    for (cl_uint i = 0; i < numPlatforms; ++i) {
        cl_uint numDevices = 0;
        // err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 0, nullptr, &numDevices);
        err = clGetDeviceIDs(platforms[i], GSPAR_OPENCL_DEVICE_TYPE, 0, nullptr, &numDevices);
        if (err == CL_SUCCESS){
            gpuCount += numDevices;
        }
    }

    return gpuCount;
}

// --------------------------------------------------------------------
// Device management.
// Represent a device, manage its OpenCL context and default execution
// flow, expose hardware properties, and create memory and kernel objects.
// --------------------------------------------------------------------

Device::Device() : BaseDevice() { }
// Store the native OpenCL device identifier.
Device::Device(cl_device_id device) {
    this->setBaseDeviceObject(device);
}
// Release the default execution flow and OpenCL context.
Device::~Device() {
    // Report cleanup errors without throwing from the destructor.
    if (this->defaultExecutionFlow) {
        delete this->defaultExecutionFlow;
        this->defaultExecutionFlow = NULL;
    }

    if (this->libContext) {
        #ifdef GSPAR_DEBUG
            std::stringstream ss; // Using stringstream eases multi-threaded debugging
            ss << "[" << std::this_thread::get_id() << " GSPar Device] Releasing context " << this << std::endl;
            std::cout << ss.str();
            ss.str("");
        #endif
        Exception* ex = Exception::checkError( clReleaseContext(this->libContext) );
        if (ex) {
            std::cerr << "Failed when releasing device context on Device's destructor: ";
            std::cerr << ex->what() << " - " << ex->getDetails() << std::endl;
            delete ex;
        }
        this->libContext = NULL;
    }
}
// Create the default execution flow on demand.
ExecutionFlow* Device::getDefaultExecutionFlow() {
    if (!this->defaultExecutionFlow) {
        this->defaultExecutionFlow = new ExecutionFlow(this);
    }
    return this->defaultExecutionFlow;
}
// Create the OpenCL context for the associated device on demand under a mutex.
cl_context Device::getContext() {
    if (!this->libContext) {
        std::lock_guard<std::mutex> lock(this->libContextMutex);
        if (!this->libContext) { // Check if someone changed it while we were waiting for the lock
            cl_int status;
            // TODO: Add a CL_CALLBACK for asynchronous context error notifications.
            cl_context context = clCreateContext(NULL, 1, &this->libDevice, NULL, NULL, &status);
            throwExceptionIfFailed(status);
            this->setContext(context);
        }
        // The lock is released automatically when leaving the scope.
    }
    return this->libContext;
}
// Start the default execution flow and return its OpenCL command queue.
cl_command_queue Device::startDefaultExecutionFlow() {
    return this->getDefaultExecutionFlow()->start();
}
// Retrieve the device name reported by OpenCL.
const std::string Device::getName() {
    return this->queryInfoDevice<char>(CL_DEVICE_NAME);
}
// Retrieve the number of compute units reported by OpenCL.
unsigned int Device::getComputeUnitsCount() {
    return *(this->queryInfoDevice<cl_uint>(CL_DEVICE_MAX_COMPUTE_UNITS));
}
// --------------------------------------------------------------------
// Returns the device execution-group width used by the OpenCL backend.
//
// OpenCL does not define a vendor-independent "warp size" concept. Therefore,
// this method queries the closest vendor-specific equivalent:
//
// - NVIDIA: warp size, through CL_DEVICE_WARP_SIZE_NV.
// - AMD: wavefront width, through CL_DEVICE_WAVEFRONT_WIDTH_AMD.
// - Intel: supported sub-group sizes, through CL_DEVICE_SUB_GROUP_SIZES_INTEL.
//
// If none of the vendor-specific queries succeeds, the method returns 32 as a
// conservative fallback. This avoids returning invalid or uninitialized data
// when a vendor-specific OpenCL extension is not available.
//
// @return The device execution-group width, or 32 if it cannot be queried.
// --------------------------------------------------------------------
unsigned int Device::getWarpSize() {
    // Get the underlying OpenCL device handled by this GSParLib device object.
    cl_device_id device = this->getBaseDeviceObject();
    cl_int status;

    // Try the NVIDIA-specific query first. On NVIDIA OpenCL devices, this
    // returns the warp size, typically 32 work-items.
    cl_uint warp_size_nv = 0;
    status = clGetDeviceInfo(
        device,
        CL_DEVICE_WARP_SIZE_NV,
        sizeof(cl_uint),
        &warp_size_nv,
        NULL
    );

    // Use the NVIDIA value only if the query succeeded and returned a valid size.
    if(status == CL_SUCCESS && warp_size_nv > 0){
        return (unsigned int)warp_size_nv;
    }

    // If the NVIDIA query failed, try the AMD-specific query. On AMD OpenCL
    // devices, this returns the wavefront width, typically 64 work-items.
    size_t wavefront_width_amd = 0;
    status = clGetDeviceInfo(
        device,
        CL_DEVICE_WAVEFRONT_WIDTH_AMD,
        sizeof(size_t),
        &wavefront_width_amd,
        NULL
    );

    // Use the AMD value only if the query succeeded and returned a valid size.
    if(status == CL_SUCCESS && wavefront_width_amd > 0){
        return (unsigned int)wavefront_width_amd;
    }

    // If neither NVIDIA nor AMD queries succeeded, try the Intel-specific query.
    // Intel exposes a list of supported sub-group sizes instead of a single
    // warp/wavefront width value.
    size_t subgroup_sizes_size = 0;
    status = clGetDeviceInfo(
        device,
        CL_DEVICE_SUB_GROUP_SIZES_INTEL,
        0,
        NULL,
        &subgroup_sizes_size
    );

    // The first Intel query returns the amount of memory needed to store the
    // list of supported sub-group sizes.
    if(status == CL_SUCCESS && subgroup_sizes_size >= sizeof(size_t)){
        size_t subgroup_sizes_count = subgroup_sizes_size / sizeof(size_t);
        size_t* subgroup_sizes = new size_t[subgroup_sizes_count];

        // Retrieve the actual list of supported Intel sub-group sizes.
        status = clGetDeviceInfo(
            device,
            CL_DEVICE_SUB_GROUP_SIZES_INTEL,
            subgroup_sizes_size,
            subgroup_sizes,
            NULL
        );

        if(status == CL_SUCCESS){
            size_t selected_subgroup_size = 0;

            // Prefer 32 when available because it is a common execution-group
            // width and matches the usual NVIDIA warp size. If 32 is not
            // available, keep the largest supported sub-group size.
            for(size_t i = 0; i < subgroup_sizes_count; i++){
                if(subgroup_sizes[i] == 32){
                    selected_subgroup_size = 32;
                    break;
                }

                if(subgroup_sizes[i] > selected_subgroup_size){
                    selected_subgroup_size = subgroup_sizes[i];
                }
            }

            // Release the temporary array allocated for the Intel query.
            delete[] subgroup_sizes;

            // Return the selected Intel sub-group size if a valid value was found.
            if(selected_subgroup_size > 0){
                return (unsigned int)selected_subgroup_size;
            }
        }
        else{
            // Release the temporary array even if the second Intel query failed.
            delete[] subgroup_sizes;
        }
    }

    // Final fallback for devices that do not expose any of the vendor-specific
    // queries above. This prevents returning invalid or uninitialized data.
    return 32;
}
// Retrieve the device limit on the work-group size.
unsigned int Device::getMaxThreadsPerBlock() {
    return *(this->queryInfoDevice<size_t>(CL_DEVICE_MAX_WORK_GROUP_SIZE));
}
// Retrieve the total global memory capacity in bytes.
unsigned long Device::getGlobalMemorySizeBytes() {
    return *(this->queryInfoDevice<cl_ulong>(CL_DEVICE_GLOBAL_MEM_SIZE));
}
// Retrieve the local memory capacity in bytes.
unsigned long Device::getLocalMemorySizeBytes() {
    return *(this->queryInfoDevice<cl_ulong>(CL_DEVICE_LOCAL_MEM_SIZE));
}
// Retrieve the global memory cache size reported by OpenCL.
unsigned long Device::getSharedMemoryPerComputeUnitSizeBytes() {
    return *(this->queryInfoDevice<cl_ulong>(CL_DEVICE_GLOBAL_MEM_CACHE_SIZE));
}
// Retrieve the device clock rate in MHz.
unsigned int Device::getClockRateMHz() {
    return *(this->queryInfoDevice<cl_uint>(CL_DEVICE_MAX_CLOCK_FREQUENCY));
}
// Check whether OpenCL reports unified host and device memory.
bool Device::isIntegratedMainMemory() {
    // CL_DEVICE_HOST_UNIFIED_MEMORY is deprecated in OpenCL 1.2
    // should probably use CL_DEVICE_SVM_CAPABILITIES instead in OpenCL 2.0
    return *(this->queryInfoDevice<cl_bool>(CL_DEVICE_HOST_UNIFIED_MEMORY));
}
// Allocate device memory and associate it with a host pointer and access flags.
MemoryObject* Device::malloc(long size, void* hostPtr, bool readOnly, bool writeOnly) {
    return new MemoryObject(this, size, hostPtr, readOnly, writeOnly);
}
// Allocate device memory associated with a constant host pointer.
MemoryObject* Device::malloc(long size, const void* hostPtr) {
    return new MemoryObject(this, size, hostPtr);
}
// Allocate device memory for multiple host chunks with the specified access flags.
ChunkedMemoryObject* Device::mallocChunked(unsigned int chunks, long chunkSize, void** hostPointers, bool readOnly, bool writeOnly) {
    return new ChunkedMemoryObject(this, chunks, chunkSize, hostPointers, readOnly, writeOnly);
}
// Allocate device memory associated with constant host chunks.
ChunkedMemoryObject* Device::mallocChunked(unsigned int chunks, long chunkSize, const void** hostPointers) {
    return new ChunkedMemoryObject(this, chunks, chunkSize, hostPointers);
}
// Create a runtime-compiled kernel for the selected device.
Kernel* Device::prepareKernel(const std::string kernel_source, const std::string kernel_name) {
    return new Kernel(this, kernel_source, kernel_name);
}
// Build a program once and create kernel objects sharing that program.
std::vector<Kernel*> Device::prepareKernels(const std::string kernelSource, const std::vector<std::string> kernelNames) {
    cl_program oclProgram = this->compileOCLProgram(kernelSource);

    std::vector<Kernel*> kernels;
    for (auto name : kernelNames) {
        kernels.push_back(new Kernel(this, oclProgram, name));
    }
    return kernels;
}
// Retrieve a device attribute, optionally using the protected cache.
template<class T>
const T* Device::queryInfoDevice(cl_device_info paramName, bool cacheable) {
    //https://www.khronos.org/registry/OpenCL/sdk/1.2/docs/man/xhtml/clGetDeviceInfo.html
    if (cacheable) { // Check if the attribute is cached
        std::lock_guard<std::mutex> lock(this->attributeCacheMutex); // Auto-unlock, RAII
        auto it = this->attributeCache.find(paramName);
        if (it != this->attributeCache.end()) {
            return (T*)it->second;
        }
    }

    size_t valueSize;
    clGetDeviceInfo(this->getBaseDeviceObject(), paramName, 0, NULL, &valueSize);
    T* value = new T[valueSize];
    clGetDeviceInfo(this->getBaseDeviceObject(), paramName, valueSize, value, NULL);
    if (cacheable) { // Stores the attribute in cache
        std::lock_guard<std::mutex> lock(this->attributeCacheMutex); // Auto-unlock, RAII
        this->attributeCache[paramName] = value;
    }
    return value;
}
// Build the complete kernel source as an OpenCL program.
cl_program Device::compileOCLProgram(std::string source) {
#ifdef GSPAR_DEBUG
    std::stringstream ss; // Using stringstream eases multi-threaded debugging
    ss << "[GSPar Device " << this << "] Kernel received to compile: \n" << source << std::endl;
    std::cout << ss.str();
    ss.str("");
#endif

    // Enable OpenCL extensions and prepend the standard device functions.
    std::string openclExtensions = "#pragma OPENCL EXTENSION all: enable\n";
    std::string completeKernelSource = "";
    completeKernelSource.append(openclExtensions);
    completeKernelSource.append(Instance::getInstance()->getKernelGenerator()->generateStdFunctions());
    completeKernelSource.append(Instance::getInstance()->getKernelGenerator()->replaceMacroKeywords(source));

#ifdef GSPAR_DEBUG
    ss << "[GSPar Device " << this << "] Complete kernel for compilation: \n" << completeKernelSource << std::endl;
    std::cout << ss.str();
    ss.str("");
#endif

    cl_program oclProgram;
    cl_device_id devId = this->getBaseDeviceObject();

    // Map the portable GSParLib qualifiers to OpenCL-specific definitions.
    std::string macrosGspar = "";
    macrosGspar.append("-D GSPAR_DEVICE_KERNEL=" + KernelGenerator::KERNEL_PREFIX);
    macrosGspar.append(" -D GSPAR_DEVICE_GLOBAL_MEMORY=" + KernelGenerator::GLOBAL_MEMORY_PREFIX);
    macrosGspar.append(" -D GSPAR_DEVICE_SHARED_MEMORY=" + KernelGenerator::SHARED_MEMORY_PREFIX);
    macrosGspar.append(" -D GSPAR_DEVICE_CONSTANT=" + KernelGenerator::CONSTANT_PREFIX);
    macrosGspar.append(" -D GSPAR_DEVICE_FUNCTION=" + KernelGenerator::DEVICE_FUNCTION_PREFIX);
    const char *compilationOptions = macrosGspar.c_str();

#ifdef GSPAR_DEBUG
    ss << "[GSPar Device " << this << "] Compiling kernel with arguments: " << compilationOptions;
    ss << std::endl;
    std::cout << ss.str();
    ss.str("");
#endif

    cl_int status;
    const char* src = completeKernelSource.c_str();
    // Create the OpenCL program from the complete source.
    oclProgram = clCreateProgramWithSource(this->getContext(), 1, &src, NULL, &status);
    Exception::throwIfFailed(status, oclProgram, devId);

    // Build the program for the associated device.
    status = clBuildProgram(oclProgram, 1, &devId, compilationOptions, NULL, NULL);
    Exception::throwIfFailed(status, oclProgram, devId);

    return oclProgram;
}

// --------------------------------------------------------------------
// Kernel management and execution.
// Manage runtime-compiled kernels, register parameters, configure launch
// dimensions, and submit asynchronous execution through command queues.
// --------------------------------------------------------------------

// Create the named kernel from the compiled OpenCL program.
void Kernel::loadOclKernel(const std::string kernelName) {
    cl_int status;
    this->oclKernel = clCreateKernel(this->oclProgram, kernelName.c_str(), &status);
    Exception::throwIfFailed(status, this->oclProgram, this->device->getBaseDeviceObject());
    this->kernelName = kernelName;
}

Kernel::Kernel() : BaseKernel() { }
// Compile the supplied source and create the requested kernel.
Kernel::Kernel(Device* device, const std::string kernelSource, const std::string kernelName) : BaseKernel(device, kernelSource, kernelName) {
    this->oclProgram = device->compileOCLProgram(kernelSource);

    this->isPrecompiled = false; //Kernel owns oclProgram

    this->loadOclKernel(kernelName);
}
// Create a kernel using an existing OpenCL program.
Kernel::Kernel(Device* device, cl_program oclProgram, const std::string kernelName) : BaseKernel(device) {
    this->oclProgram = oclProgram;
    this->isPrecompiled = true; //Kernel shares oclProgram

    this->loadOclKernel(kernelName);
}
// Release the kernel and its program if owned.
Kernel::~Kernel() {
    #ifdef GSPAR_DEBUG
        std::stringstream ss; // Using stringstream eases multi-threaded debugging
    #endif
    if (!this->isPrecompiled && this->oclProgram) {
        #ifdef GSPAR_DEBUG
            ss << "[" << std::this_thread::get_id() << " GSPar Kernel] Releasing oclProgram " << this << std::endl;
            std::cout << ss.str();
            ss.str("");
        #endif
        Exception* ex = Exception::checkError( clReleaseProgram(this->oclProgram) ); // We don't throw exceptions on destructors
        if (ex != nullptr) {
            std::cerr << "Failed when releasing OpenCL program on Kernel destructor: ";
            std::cerr << ex->what() << " - " << ex->getDetails() << std::endl;
            delete ex;
        }
        this->oclProgram = NULL;
    }
    if (this->oclKernel) {
        #ifdef GSPAR_DEBUG
            ss << "[" << std::this_thread::get_id() << " GSPar Kernel " << this << "] Releasing oclKernel" << std::endl;
            std::cout << ss.str();
            ss.str("");
        #endif
        Exception* ex = Exception::checkError( clReleaseKernel(this->oclKernel) ); // We don't throw exceptions on destructors
        if (ex != nullptr) {
            std::cerr << "Failed when releasing OpenCL kernel on Kernel destructor: ";
            std::cerr << ex->what() << " - " << ex->getDetails() << std::endl;
            delete ex;
        }
        this->oclKernel = NULL;
    }
}
// Copy the kernel state and create a separate kernel handle using the shared program.
void Kernel::cloneInto(BaseKernelBase* baseOther) {
    BaseKernel::cloneInto(baseOther);
    Kernel* other = static_cast<Kernel*>(baseOther);
    other->oclProgram = this->oclProgram;
    // cl_kernel objects are not thread-safe (OpenCL 1.2 Specification p. 360)
    other->loadOclKernel(this->kernelName);
    // The original kernel retains ownership of its program. Further cloning
    // requires that the program remain valid.
    // TODO: Verify the lifetime of the shared program when cloning kernels.
    // this->isPrecompiled = true;
    other->isPrecompiled = true;
}
// Register a device memory object as a kernel parameter.
int Kernel::setParameter(MemoryObject* memoryObject) {
    cl_mem oclObject = memoryObject->getBaseMemoryObject();
    throwExceptionIfFailed( clSetKernelArg(this->oclKernel, this->parameterCount++, sizeof(cl_mem), &oclObject) );
    return this->parameterCount;
}
// Register a chunked device memory object as a kernel parameter.
int Kernel::setParameter(ChunkedMemoryObject* chunkedMemoryObject) {
    cl_mem oclObject = chunkedMemoryObject->getBaseMemoryObject();
    throwExceptionIfFailed( clSetKernelArg(this->oclKernel, this->parameterCount++, sizeof(cl_mem), &oclObject) );
    return this->parameterCount;
}
// Forward a mutable value parameter to the common registration method.
int Kernel::setParameter(size_t parm_size, void* parm) {
    // clSetKernelArg accepts a constant pointer to the argument data.
    return this->setParameter(parm_size, const_cast<const void*>(parm));
}
// Register a value parameter using clSetKernelArg, which copies the argument data.
int Kernel::setParameter(size_t parm_size, const void* parm) {
    // The application may reuse the argument storage after clSetKernelArg returns.
    // https://www.khronos.org/registry/OpenCL/sdk/1.2/docs/man/xhtml/clSetKernelArg.html
    throwExceptionIfFailed( clSetKernelArg(this->oclKernel, this->parameterCount++, parm_size, parm) );
    return this->parameterCount;
}
// Determine launch dimensions using the kernel and device work-group limits.
GSPar::Driver::Dimensions Kernel::getNumBlocksAndThreadsFor(Dimensions dims) {

    // The device and kernel work-group limits may differ.
    // Use the kernel-specific limit; the device-wide limit is retained below
    // as a historical alternative.
    // unsigned int maxThreadsPerBlock = this->device->getMaxThreadsPerBlock(); //CL_DEVICE_MAX_WORK_GROUP_SIZE
    // Retrieve the kernel-specific work-group limit.
    const size_t *kernelWorkGroupSize = this->queryInfo<size_t>(CL_KERNEL_WORK_GROUP_SIZE);
    unsigned int maxThreadsPerBlock = *kernelWorkGroupSize;

    // TODO: Check the supported work-item dimensions; GSParLib uses up to three.
    // Retrieve the device limit for each work-item dimension.
    const size_t* maxWorkItemSizes = this->device->queryInfoDevice<size_t>(CL_DEVICE_MAX_WORK_ITEM_SIZES);
    size_t maxThreadsDimension[3]; // Copying data to remove constness
    memcpy(maxThreadsDimension, maxWorkItemSizes, sizeof(size_t) * 3);

    return this->getNumBlocksAndThreads(dims, maxThreadsPerBlock, maxThreadsDimension);
}
// Configure and launch the kernel asynchronously in an OpenCL command queue.
void Kernel::runAsync(Dimensions dims, ExecutionFlow* executionFlow) {

    #ifdef GSPAR_DEBUG
        std::stringstream ss; // Using stringstream eases multi-threaded debugging
        ss << "[" << std::this_thread::get_id() << " GSPar Kernel " << this << "] Running kernel async with " << this->parameterCount << " parameters for " << dims.toString() << " in flow " << executionFlow << std::endl;
        std::cout << ss.str();
        ss.str("");
    #endif

    cl_command_queue oclQueue = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);

    if (!dims.x) {
        throw Exception("The first dimension is required to run a kernel");
    }

    // Calculate the local and global work sizes for the requested workload.
    Dimensions blocksAndThreads = this->getNumBlocksAndThreadsFor(dims);

    int dimensions = dims.getCount();

    size_t localSize[dimensions];
    size_t globalSize[dimensions];
    for (int d = 0; d < dimensions; d++) {
        localSize[d] = blocksAndThreads[d].max;
        globalSize[d] = blocksAndThreads[d].min * localSize[d];
    }

    // Set shared memory - https://community.khronos.org/t/dynamically-allocated-shared-memory/1562
    //if (this->sharedMemoryBytes > 0) {
    //    throwExceptionIfFailed( clSetKernelArg(this->oclKernel, this->parameterCount++, this->sharedMemoryBytes, NULL) );
    //}
    
    // Set dynamic local memory.
    //
    // For OpenCL string kernels, dynamic shared memory is represented as an
    // internal trailing __local kernel argument inserted by
    // KernelGenerator::replaceMacroKeywords().
    //
    // The normal parameters were already configured through setParameter(),
    // so the __local argument index is exactly parameterCount.
    //
    // Do not increment parameterCount here. runAsync() can be called more
    // than once for the same Kernel object. If parameterCount is incremented
    // during launch, the __local argument index becomes wrong on the next run.
    if (this->sharedMemoryBytes > 0) {
        const cl_uint localMemoryArgIndex = static_cast<cl_uint>(this->parameterCount);
        throwExceptionIfFailed(
            clSetKernelArg(
                this->oclKernel,
                localMemoryArgIndex,
                static_cast<size_t>(this->sharedMemoryBytes),
                NULL
            )
        );
    }

    #ifdef GSPAR_DEBUG
        ss << "[" << std::this_thread::get_id() << " GSPar Kernel " << this << "] Shall start " << dims.toString() << " threads: ";
        ss << "starting (" << globalSize[0];
        if (dims.y) ss << "," << globalSize[1];
        if (dims.z) ss << "," << globalSize[2];
        ss << ") threads ";
        ss << "divided in blocks of (" << localSize[0];
        if (dims.y) ss << "," << localSize[1];
        if (dims.z) ss << "," << localSize[2];
        ss << ") threads ";
        ss << "using " << this->sharedMemoryBytes << " bytes of shared memory in execution flow " << executionFlow << std::endl;
        std::cout << ss.str();
        ss.str("");
    #endif

    // Allocate an event to track the submitted operation.
    cl_event *evt = new cl_event;
    // Submit the kernel with the configured work sizes.
    throwExceptionIfFailed( clEnqueueNDRangeKernel(oclQueue, this->oclKernel, dimensions, NULL, globalSize, localSize, 0, NULL, evt) );
    #ifdef GSPAR_DEBUG
        ss << "[" << std::this_thread::get_id() << " GSPar Kernel " << this << "] Setting evt to wait: " << evt << std::endl;
        std::cout << ss.str();
        ss.str("");
    #endif

    this->setBaseAsyncObject(evt); // setBaseAsyncObject sets runningAsync to false
    // Synchronize the execution flow instead of waiting for individual events.
    this->setExecutionFlowToSynchronize(executionFlow ? executionFlow : this->device->getDefaultExecutionFlow());
    this->runningAsync = true;
}
// Retrieve a kernel work-group attribute, optionally using the cache.
template<class T>
T* Kernel::queryInfo(cl_kernel_work_group_info param, bool cacheable) {
    // https://www.khronos.org/registry/OpenCL/sdk/1.2/docs/man/xhtml/clGetKernelWorkGroupInfo.html
    if (cacheable) { // Check if the attribute is cached
        auto it = this->attributeCache.find(param);
        if (it != this->attributeCache.end()) {
            return (T*)it->second;
        }
    }

    size_t valueSize;
    throwExceptionIfFailed( clGetKernelWorkGroupInfo(this->oclKernel, this->device->getBaseDeviceObject(), param, 0, NULL, &valueSize) );
    T* value = new T[valueSize];
    throwExceptionIfFailed( clGetKernelWorkGroupInfo(this->oclKernel, this->device->getBaseDeviceObject(), param, valueSize, value, NULL) );
    if (cacheable) { // Stores the attribute in cache
        this->attributeCache[param] = value;
    }
    return value;
}


// --------------------------------------------------------------------
// Memory allocation and transfers.
// Represent a device memory allocation and its associated host memory,
// supporting synchronous and asynchronous data transfers.
// --------------------------------------------------------------------

// Enqueue a memory transfer using the requested direction and synchronization mode.
void MemoryObject::copy(bool in, bool async, ExecutionFlow* executionFlow) {
    // Allocate an event to track the submitted operation.
    cl_event *evt = new cl_event;
    cl_bool blocking = async ? CL_FALSE : CL_TRUE;
    int numEvtsToWait = 0;
    cl_event *evtToWait = NULL;
    if (this->getBaseAsyncObject()) {
        numEvtsToWait = this->numAsyncEvents;
        evtToWait = this->asyncObject;
        #ifdef GSPAR_DEBUG
            std::stringstream ss; // Using stringstream eases multi-threaded debugging
            ss << "[" << std::this_thread::get_id() << " GSPar MemObj " << this << "] Already has an async event: " << evtToWait << ", binding two events" << std::endl;
            std::cout << ss.str();
            ss.str("");
        #endif
    }

    cl_command_queue oclQueue = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);

    if (in) {
        throwExceptionIfFailed( clEnqueueWriteBuffer(
            oclQueue, this->devicePtr,
            blocking, 0, this->size, this->hostPtr,
            numEvtsToWait, evtToWait, evt) );
    } else { //copy out
        throwExceptionIfFailed( clEnqueueReadBuffer(
            oclQueue, this->devicePtr,
            blocking, 0, this->size, this->hostPtr,
            numEvtsToWait, evtToWait, evt) );
    }
    if (this->getBaseAsyncObject()) { // Releases old async event handler
        this->releaseBaseAsyncObject();
    }
    if (async) {
        #ifdef GSPAR_DEBUG
            std::stringstream ss; // Using stringstream eases multi-threaded debugging
            ss << "[" << std::this_thread::get_id() << " GSPar MemObj " << this << "] Setting evt " << evt << " from queue " << oclQueue << " to wait" << std::endl;
            std::cout << ss.str();
            ss.str("");
        #endif

        this->setBaseAsyncObject(evt); // setBaseAsyncObject sets runningAsync to false
        // Synchronize the execution flow instead of waiting for individual events.
        this->setExecutionFlowToSynchronize(executionFlow ? executionFlow : this->device->getDefaultExecutionFlow());
        this->runningAsync = true;
    }
}

// Allocate an OpenCL buffer using the specified memory access flags.
void MemoryObject::allocDeviceMemory() {
    cl_int status;

    // The base class validates the memory access flags.
    cl_mem_flags ocl_flags = CL_MEM_READ_WRITE;
    if (this->isReadOnly()) {
        ocl_flags = CL_MEM_READ_ONLY;
    } else if (this->isWriteOnly()) {
        ocl_flags = CL_MEM_WRITE_ONLY;
    }

    this->devicePtr = clCreateBuffer(device->getContext(), ocl_flags, size, NULL, &status);
    throwExceptionIfFailed(status);
}
// Allocate device memory associated with a host pointer and access flags.
MemoryObject::MemoryObject(Device* device, size_t size, void* hostPtr, bool readOnly, bool writeOnly) : BaseMemoryObject(device, size, hostPtr, readOnly, writeOnly) {
    this->allocDeviceMemory();
}
// Allocate device memory associated with a constant host pointer.
MemoryObject::MemoryObject(Device* device, size_t size, const void* hostPtr) : BaseMemoryObject(device, size, hostPtr) {
    this->allocDeviceMemory();
}
// Release the OpenCL memory object.
MemoryObject::~MemoryObject() {
    if (this->devicePtr) {
        #ifdef GSPAR_DEBUG
            std::stringstream ss; // Using stringstream eases multi-threaded debugging
            ss << "[" << std::this_thread::get_id() << " GSPar MemObj] Releasing Memory Object " << this << std::endl;
            std::cout << ss.str();
            ss.str("");
        #endif
        Exception* ex = Exception::checkError( clReleaseMemObject(this->devicePtr) ); // We don't throw exceptions on destructors
        if (ex != nullptr) {
            std::cerr << "Failed when releasing OpenCL memory object: ";
            std::cerr << ex->what() << " - " << ex->getDetails() << std::endl;
            delete ex;
        }
        this->devicePtr = NULL;
    }
}
// Transfer data from host memory to device memory synchronously.
void MemoryObject::copyIn() { copy(true, false); }
// Transfer data from device memory to host memory synchronously.
void MemoryObject::copyOut() { copy(false, false); }
// Enqueue a host-to-device transfer asynchronously.
void MemoryObject::copyInAsync(ExecutionFlow* executionFlow) { copy(true, true, executionFlow); }
// Enqueue a device-to-host transfer asynchronously.
void MemoryObject::copyOutAsync(ExecutionFlow* executionFlow) { copy(false, true, executionFlow); }

// --------------------------------------------------------------------
// Chunked memory allocation and transfers.
// Represent multiple host memory chunks in one device allocation and
// support transfers of individual chunks or the entire allocation.
// --------------------------------------------------------------------

// Transfer the selected range of host memory chunks using OpenCL buffer offsets.
void ChunkedMemoryObject::copy(bool in, bool async, unsigned int chunkFrom, unsigned int chunkTo, ExecutionFlow* executionFlow) {
    unsigned int numChunksToCopy = chunkTo - chunkFrom;
    cl_event *newEvents = new cl_event[numChunksToCopy];

    cl_bool blocking = async ? CL_FALSE : CL_TRUE;
    unsigned int currentNumEvents = 0;
    cl_event *currentEvents = NULL;
    if (this->getBaseAsyncObject()) {
        currentNumEvents = this->numAsyncEvents;
        currentEvents = this->asyncObject;
    }

    cl_command_queue oclQueue = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);

    for (unsigned int chunk = chunkFrom, evtIdx = 0; chunk < chunkTo; chunk++, evtIdx++) {
        if (in) {
            throwExceptionIfFailed( clEnqueueWriteBuffer(
                oclQueue, this->devicePtr,
                blocking, chunk * this->getChunkSize(), this->getChunkSize(), this->hostPointers[chunk],
                currentNumEvents, currentEvents, &newEvents[evtIdx]) );
        } else { //copy out
            throwExceptionIfFailed( clEnqueueReadBuffer(
                oclQueue, this->devicePtr,
                blocking, chunk * this->getChunkSize(), this->getChunkSize(), this->hostPointers[chunk],
                currentNumEvents, currentEvents, &newEvents[evtIdx]) );
        }
    }
    if (this->getBaseAsyncObject()) { // Releases old async event handler
        this->releaseBaseAsyncObject();
    }
    if (async) {
        #ifdef GSPAR_DEBUG
            std::stringstream ss; // Using stringstream eases multi-threaded debugging
            ss << "[" << std::this_thread::get_id() << " GSPar ChunkedMemObj " << this << "] Setting evts (" << numChunksToCopy << ") to wait: " << newEvents << std::endl;
            std::cout << ss.str();
            ss.str("");
        #endif
        this->setBaseAsyncObject(newEvents, numChunksToCopy); // setBaseAsyncObject sets runningAsync to false
        // Synchronize the execution flow instead of waiting for individual events.
        this->setExecutionFlowToSynchronize(executionFlow ? executionFlow : this->device->getDefaultExecutionFlow());
        this->runningAsync = true;
    }
}

// Allocate a single OpenCL buffer for all host memory chunks.
void ChunkedMemoryObject::allocDeviceMemory() {
    cl_int status;

    // The base class validates the memory access flags.
    cl_mem_flags ocl_flags = CL_MEM_READ_WRITE;
    if (this->isReadOnly()) {
        ocl_flags = CL_MEM_READ_ONLY;
    } else if (this->isWriteOnly()) {
        ocl_flags = CL_MEM_WRITE_ONLY;
    }

    // Allocate a contiguous buffer for all memory chunks.
    this->devicePtr = clCreateBuffer(device->getContext(), ocl_flags, this->getChunkSize() * this->chunks, NULL, &status);
    throwExceptionIfFailed(status);
}
// Allocate device memory for multiple host chunks with the specified access flags.
ChunkedMemoryObject::ChunkedMemoryObject(Device* device, unsigned int chunks, size_t chunkSize, void** hostPointers, bool readOnly, bool writeOnly) :
        BaseChunkedMemoryObject(device, chunks, chunkSize, hostPointers, readOnly, writeOnly) {
    this->allocDeviceMemory();
}
// Allocate device memory associated with constant host chunks.
ChunkedMemoryObject::ChunkedMemoryObject(Device* device, unsigned int chunks, size_t chunkSize, const void** hostPointers) :
        BaseChunkedMemoryObject(device, chunks, chunkSize, hostPointers) {
    this->allocDeviceMemory();
}
ChunkedMemoryObject::~ChunkedMemoryObject() {
    // The memory object destructor releases the device allocation.
}
// Transfer all chunks between host and device memory.
void ChunkedMemoryObject::copyIn() { copy(true, false, 0, this->chunks); }
void ChunkedMemoryObject::copyOut() { copy(false, false, 0, this->chunks); }
void ChunkedMemoryObject::copyInAsync(ExecutionFlow* executionFlow) { copy(true, true, 0, this->chunks, executionFlow); }
void ChunkedMemoryObject::copyOutAsync(ExecutionFlow* executionFlow) { copy(false, true, 0, this->chunks, executionFlow); }
// Transfer an individual chunk between host and device memory.
void ChunkedMemoryObject::copyIn(unsigned int chunk) { copy(true, false, chunk, chunk+1); }
void ChunkedMemoryObject::copyOut(unsigned int chunk) { copy(false, false, chunk, chunk+1); }
void ChunkedMemoryObject::copyInAsync(unsigned int chunk, ExecutionFlow* executionFlow) { copy(true, true, chunk, chunk+1, executionFlow); }
void ChunkedMemoryObject::copyOutAsync(unsigned int chunk, ExecutionFlow* executionFlow) { copy(false, true, chunk, chunk+1, executionFlow); }

// --------------------------------------------------------------------
// Stream elements.
// Combine execution flow and asynchronous execution support for a
// stream element associated with a device.
// --------------------------------------------------------------------

// Start the execution flow associated with the stream element.
StreamElement::StreamElement(Device* device) : BaseStreamElement(device) {
    // Call the virtual function after base-class construction.
    this->start();
}

StreamElement::~StreamElement() { }

// --------------------------------------------------------------------
// Kernel source generation.
// Generate the OpenCL device functions, qualifiers, and parameter code
// required by the shared Pattern API.
// --------------------------------------------------------------------

const std::string KernelGenerator::KERNEL_PREFIX = "__kernel";
const std::string KernelGenerator::GLOBAL_MEMORY_PREFIX = "__global";
const std::string KernelGenerator::SHARED_MEMORY_PREFIX = "__local";
const std::string KernelGenerator::CONSTANT_PREFIX = "__constant";
const std::string KernelGenerator::DEVICE_FUNCTION_PREFIX = "";

// Return the OpenCL qualifier used to declare a kernel function.
const std::string KernelGenerator::getKernelPrefix() {
    return KernelGenerator::KERNEL_PREFIX + " void";
}
// TODO: Test the generated functions for all supported atomic operations.
// Generate the standard device functions and atomic operations in OpenCL C.
std::string KernelGenerator::generateStdFunctions() {
    return R"CLC(    
    
#ifdef cl_khr_fp64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
#ifdef cl_khr_int64_base_atomics
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#endif
#ifdef cl_khr_int64_extended_atomics
#pragma OPENCL EXTENSION cl_khr_int64_extended_atomics : enable
#endif

// ------------------------------------------------------------------
// Builtins
// ------------------------------------------------------------------
size_t gspar_get_global_id(unsigned int dimension) { return get_global_id(dimension); }
size_t gspar_get_thread_id(unsigned int dimension) { return get_local_id(dimension); }
size_t gspar_get_block_id(unsigned int dimension) { return get_group_id(dimension); }
size_t gspar_get_block_size(unsigned int dimension) { return get_local_size(dimension); }
size_t gspar_get_grid_size(unsigned int dimension) { return get_num_groups(dimension); }

void gspar_synchronize_local_threads() { barrier(CLK_LOCAL_MEM_FENCE); }

// ------------------------------------------------------------------
// Atomic helpers (bit-cast for CAS loops)
// NOTE: OpenCL provides as_type() bitcasts (as_uint/as_float/as_ulong/as_double/...)
// ------------------------------------------------------------------
// ------------------------------------------------------------------
// Atomic helpers (bit-cast for CAS loops) - OpenCL-safe (no as_* on long long)
// ------------------------------------------------------------------
inline uint gspar_bitcast_u32(float x) {
    union { float f; uint u; } tmp;
    tmp.f = x;
    return tmp.u;
}
inline float gspar_bitcast_f32(uint x) {
    union { uint u; float f; } tmp;
    tmp.u = x;
    return tmp.f;
}
inline ulong gspar_bitcast_u64(double x) {
    union { double d; ulong u; } tmp;
    tmp.d = x;
    return tmp.u;
}
inline double gspar_bitcast_f64(ulong x) {
    union { ulong u; double d; } tmp;
    tmp.u = x;
    return tmp.d;
}
inline ulong gspar_bitcast_u64_ll(long long x) {
    union { long long s; ulong u; } tmp;
    tmp.s = x;
    return tmp.u;
}
inline long long gspar_bitcast_ll_u64(ulong x) {
    union { ulong u; long long s; } tmp;
    tmp.u = x;
    return tmp.s;
}

// Internal CAS helpers (use atom_cmpxchg for widest compatibility with legacy atomics)
inline unsigned int gspar_cas_u32(volatile __global unsigned int* p,
                                 unsigned int compare, unsigned int val) {
    return atom_cmpxchg(p, compare, val);
}
inline unsigned long gspar_cas_u64(volatile __global unsigned long* p,
                                  unsigned long compare, unsigned long val) {
    return atom_cmpxchg(p, compare, val);
}

// ------------------------------------------------------------------
// Typed implementations (always available)
// Naming convention: gspar_atomic_<op>_<type>
// These return the old value, matching HIP atomic semantics.
// ------------------------------------------------------------------

// ADD
inline int gspar_atomic_add_int(__global int* address, int val) {
    return atomic_add((volatile __global int*)address, val);
}
inline unsigned int gspar_atomic_add_uint(__global unsigned int* address, unsigned int val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        old = gspar_cas_u32(p, assumed, assumed + val);
    } while (assumed != old);
    return old;
}
inline float gspar_atomic_add_float(__global float* address, float val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        float cur = gspar_bitcast_f32(assumed);
        float next = cur + val;
        old = gspar_cas_u32(p, assumed, gspar_bitcast_u32(next));
    } while (assumed != old);
    return gspar_bitcast_f32(old);
}
inline double gspar_atomic_add_double(__global double* address, double val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    do {
        assumed = old;
        double cur = gspar_bitcast_f64(assumed);
        double next = cur + val;
        old = gspar_cas_u64(p, assumed, gspar_bitcast_u64(next));
    } while (assumed != old);
    return gspar_bitcast_f64(old);
}
inline long long gspar_atomic_add_longlong(__global long long* address, long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    do {
        assumed = old;
        long long cur = gspar_bitcast_ll_u64(assumed);
        long long next = cur + val;
        old = gspar_cas_u64(p, assumed, gspar_bitcast_u64_ll(next));
    } while (assumed != old);
    return gspar_bitcast_ll_u64(old);
}
inline unsigned long long gspar_atomic_add_ulonglong(__global unsigned long long* address,
                                                     unsigned long long val) {
    // Treat as 64-bit unsigned bits via unsigned long CAS (OpenCL long == 64-bit)
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    unsigned long v = (unsigned long)val;
    do {
        assumed = old;
        old = gspar_cas_u64(p, assumed, assumed + v);
    } while (assumed != old);
    return (unsigned long long)old;
}
inline unsigned long gspar_atomic_add_ulong(__global unsigned long* address, unsigned long val) {
    return (unsigned long)gspar_atomic_add_ulonglong((__global unsigned long long*)address,
                                                     (unsigned long long)val);
}
inline long gspar_atomic_add_long(__global long* address, long val) {
    return (long)gspar_atomic_add_longlong((__global long long*)address, (long long)val);
}

// SUB
inline int gspar_atomic_sub_int(__global int* address, int val) {
    return atomic_add((volatile __global int*)address, -val);
}
inline unsigned int gspar_atomic_sub_uint(__global unsigned int* address, unsigned int val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        old = gspar_cas_u32(p, assumed, assumed - val);
    } while (assumed != old);
    return old;
}
inline float gspar_atomic_sub_float(__global float* address, float val) {
    return gspar_atomic_add_float(address, -val);
}
inline double gspar_atomic_sub_double(__global double* address, double val) {
    return gspar_atomic_add_double(address, -val);
}
inline long long gspar_atomic_sub_longlong(__global long long* address, long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    do {
        assumed = old;
        long long cur = gspar_bitcast_ll_u64(assumed);
        long long next = cur - val;
        old = gspar_cas_u64(p, assumed, gspar_bitcast_u64_ll(next));
    } while (assumed != old);
    return gspar_bitcast_ll_u64(old);
}
inline unsigned long long gspar_atomic_sub_ulonglong(__global unsigned long long* address,
                                                     unsigned long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    unsigned long v = (unsigned long)val;
    do {
        assumed = old;
        old = gspar_cas_u64(p, assumed, assumed - v);
    } while (assumed != old);
    return (unsigned long long)old;
}
inline unsigned long gspar_atomic_sub_ulong(__global unsigned long* address, unsigned long val) {
    return (unsigned long)gspar_atomic_sub_ulonglong((__global unsigned long long*)address,
                                                     (unsigned long long)val);
}
inline long gspar_atomic_sub_long(__global long* address, long val) {
    return (long)gspar_atomic_sub_longlong((__global long long*)address, (long long)val);
}

// MUL
inline int gspar_atomic_mul_int(__global int* address, int val) {
    volatile __global int* p = (volatile __global int*)address;
    int old = *p, assumed;
    do {
        assumed = old;
        old = atom_cmpxchg(p, assumed, assumed * val);
    } while (assumed != old);
    return old;
}

inline unsigned int gspar_atomic_mul_uint(__global unsigned int* address, unsigned int val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        old = gspar_cas_u32(p, assumed, assumed * val);
    } while (assumed != old);
    return old;
}

inline float gspar_atomic_mul_float(__global float* address, float val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        float cur = gspar_bitcast_f32(assumed);
        float next = cur * val;
        old = gspar_cas_u32(p, assumed, gspar_bitcast_u32(next));
    } while (assumed != old);
    return gspar_bitcast_f32(old);
}

inline double gspar_atomic_mul_double(__global double* address, double val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    do {
        assumed = old;
        double cur = gspar_bitcast_f64(assumed);
        double next = cur * val;
        old = gspar_cas_u64(p, assumed, gspar_bitcast_u64(next));
    } while (assumed != old);
    return gspar_bitcast_f64(old);
}

inline long long gspar_atomic_mul_longlong(__global long long* address, long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    do {
        assumed = old;
        long long cur = gspar_bitcast_ll_u64(assumed);
        long long next = cur * val;
        old = gspar_cas_u64(p, assumed, gspar_bitcast_u64_ll(next));
    } while (assumed != old);
    return gspar_bitcast_ll_u64(old);
}

inline unsigned long long gspar_atomic_mul_ulonglong(__global unsigned long long* address,
                                                     unsigned long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    unsigned long v = (unsigned long)val;
    do {
        assumed = old;
        old = gspar_cas_u64(p, assumed, assumed * v);
    } while (assumed != old);
    return (unsigned long long)old;
}

inline unsigned long gspar_atomic_mul_ulong(__global unsigned long* address, unsigned long val) {
    return (unsigned long)gspar_atomic_mul_ulonglong((__global unsigned long long*)address,
                                                     (unsigned long long)val);
}
inline long gspar_atomic_mul_long(__global long* address, long val) {
    return (long)gspar_atomic_mul_longlong((__global long long*)address, (long long)val);
}

// DIV
// NOTE: division by 0 is user responsibility; behavior follows device semantics.
inline int gspar_atomic_div_int(__global int* address, int val) {
    volatile __global int* p = (volatile __global int*)address;
    int old = *p, assumed;
    do {
        assumed = old;
        old = atom_cmpxchg(p, assumed, assumed / val);
    } while (assumed != old);
    return old;
}

inline unsigned int gspar_atomic_div_uint(__global unsigned int* address, unsigned int val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        old = gspar_cas_u32(p, assumed, assumed / val);
    } while (assumed != old);
    return old;
}

inline float gspar_atomic_div_float(__global float* address, float val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        float cur = gspar_bitcast_f32(assumed);
        float next = cur / val;
        old = gspar_cas_u32(p, assumed, gspar_bitcast_u32(next));
    } while (assumed != old);
    return gspar_bitcast_f32(old);
}

inline double gspar_atomic_div_double(__global double* address, double val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    do {
        assumed = old;
        double cur = gspar_bitcast_f64(assumed);
        double next = cur / val;
        old = gspar_cas_u64(p, assumed, gspar_bitcast_u64(next));
    } while (assumed != old);
    return gspar_bitcast_f64(old);
}

inline long long gspar_atomic_div_longlong(__global long long* address, long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    do {
        assumed = old;
        long long cur = gspar_bitcast_ll_u64(assumed);
        long long next = cur / val;
        old = gspar_cas_u64(p, assumed, gspar_bitcast_u64_ll(next));
    } while (assumed != old);
    return gspar_bitcast_ll_u64(old);
}

inline unsigned long long gspar_atomic_div_ulonglong(__global unsigned long long* address,
                                                     unsigned long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    unsigned long v = (unsigned long)val;
    do {
        assumed = old;
        old = gspar_cas_u64(p, assumed, assumed / v);
    } while (assumed != old);
    return (unsigned long long)old;
}

inline unsigned long gspar_atomic_div_ulong(__global unsigned long* address, unsigned long val) {
    return (unsigned long)gspar_atomic_div_ulonglong((__global unsigned long long*)address,
                                                     (unsigned long long)val);
}
inline long gspar_atomic_div_long(__global long* address, long val) {
    return (long)gspar_atomic_div_longlong((__global long long*)address, (long long)val);
}

// MIN
inline int gspar_atomic_min_int(__global int* address, int val) {
    return atomic_min((volatile __global int*)address, val);
}
inline unsigned int gspar_atomic_min_uint(__global unsigned int* address, unsigned int val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        unsigned int next = (val < assumed) ? val : assumed;
        old = gspar_cas_u32(p, assumed, next);
    } while (assumed != old);
    return old;
}
inline float gspar_atomic_min_float(__global float* address, float val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        float cur = gspar_bitcast_f32(assumed);
        float next = (val < cur) ? val : cur;
        old = gspar_cas_u32(p, assumed, gspar_bitcast_u32(next));
    } while (assumed != old);
    return gspar_bitcast_f32(old);
}
inline double gspar_atomic_min_double(__global double* address, double val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    do {
        assumed = old;
        double cur = gspar_bitcast_f64(assumed);
        double next = (val < cur) ? val : cur;
        old = gspar_cas_u64(p, assumed, gspar_bitcast_u64(next));
    } while (assumed != old);
    return gspar_bitcast_f64(old);
}
inline long long gspar_atomic_min_longlong(__global long long* address, long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    do {
        assumed = old;
        long long cur = gspar_bitcast_ll_u64(assumed);
        long long next = (val < cur) ? val : cur;
        old = gspar_cas_u64(p, assumed, gspar_bitcast_u64_ll(next));
    } while (assumed != old);
    return gspar_bitcast_ll_u64(old);
}
inline unsigned long long gspar_atomic_min_ulonglong(__global unsigned long long* address,
                                                     unsigned long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    unsigned long v = (unsigned long)val;
    do {
        assumed = old;
        unsigned long next = (v < assumed) ? v : assumed;
        old = gspar_cas_u64(p, assumed, next);
    } while (assumed != old);
    return (unsigned long long)old;
}
inline unsigned long gspar_atomic_min_ulong(__global unsigned long* address, unsigned long val) {
    return (unsigned long)gspar_atomic_min_ulonglong((__global unsigned long long*)address,
                                                     (unsigned long long)val);
}
inline long gspar_atomic_min_long(__global long* address, long val) {
    return (long)gspar_atomic_min_longlong((__global long long*)address, (long long)val);
}

// MAX
inline int gspar_atomic_max_int(__global int* address, int val) {
    return atomic_max((volatile __global int*)address, val);
}
inline unsigned int gspar_atomic_max_uint(__global unsigned int* address, unsigned int val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        unsigned int next = (val > assumed) ? val : assumed;
        old = gspar_cas_u32(p, assumed, next);
    } while (assumed != old);
    return old;
}
inline float gspar_atomic_max_float(__global float* address, float val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        float cur = gspar_bitcast_f32(assumed);
        float next = (val > cur) ? val : cur;
        old = gspar_cas_u32(p, assumed, gspar_bitcast_u32(next));
    } while (assumed != old);
    return gspar_bitcast_f32(old);
}
inline double gspar_atomic_max_double(__global double* address, double val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    do {
        assumed = old;
        double cur = gspar_bitcast_f64(assumed);
        double next = (val > cur) ? val : cur;
        old = gspar_cas_u64(p, assumed, gspar_bitcast_u64(next));
    } while (assumed != old);
    return gspar_bitcast_f64(old);
}
inline long long gspar_atomic_max_longlong(__global long long* address, long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    do {
        assumed = old;
        long long cur = gspar_bitcast_ll_u64(assumed);
        long long next = (val > cur) ? val : cur;
        old = gspar_cas_u64(p, assumed, gspar_bitcast_u64_ll(next));
    } while (assumed != old);
    return gspar_bitcast_ll_u64(old);
}
inline unsigned long long gspar_atomic_max_ulonglong(__global unsigned long long* address,
                                                     unsigned long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    unsigned long v = (unsigned long)val;
    do {
        assumed = old;
        unsigned long next = (v > assumed) ? v : assumed;
        old = gspar_cas_u64(p, assumed, next);
    } while (assumed != old);
    return (unsigned long long)old;
}
inline unsigned long gspar_atomic_max_ulong(__global unsigned long* address, unsigned long val) {
    return (unsigned long)gspar_atomic_max_ulonglong((__global unsigned long long*)address,
                                                     (unsigned long long)val);
}
inline long gspar_atomic_max_long(__global long* address, long val) {
    return (long)gspar_atomic_max_longlong((__global long long*)address, (long long)val);
}

// EXCH
inline int gspar_atomic_exch_int(__global int* address, int val) {
    return atomic_xchg((volatile __global int*)address, val);
}
inline unsigned int gspar_atomic_exch_uint(__global unsigned int* address, unsigned int val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        old = gspar_cas_u32(p, assumed, val);
    } while (assumed != old);
    return old;
}
inline float gspar_atomic_exch_float(__global float* address, float val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    unsigned int v = gspar_bitcast_u32(val);
    do {
        assumed = old;
        old = gspar_cas_u32(p, assumed, v);
    } while (assumed != old);
    return gspar_bitcast_f32(old);
}
inline double gspar_atomic_exch_double(__global double* address, double val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    unsigned long v = gspar_bitcast_u64(val);
    do {
        assumed = old;
        old = gspar_cas_u64(p, assumed, v);
    } while (assumed != old);
    return gspar_bitcast_f64(old);
}
inline long long gspar_atomic_exch_longlong(__global long long* address, long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    unsigned long v = gspar_bitcast_u64_ll(val);
    do {
        assumed = old;
        old = gspar_cas_u64(p, assumed, v);
    } while (assumed != old);
    return gspar_bitcast_ll_u64(old);
}
inline unsigned long long gspar_atomic_exch_ulonglong(__global unsigned long long* address,
                                                      unsigned long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    unsigned long v = (unsigned long)val;
    do {
        assumed = old;
        old = gspar_cas_u64(p, assumed, v);
    } while (assumed != old);
    return (unsigned long long)old;
}
inline unsigned long gspar_atomic_exch_ulong(__global unsigned long* address, unsigned long val) {
    return (unsigned long)gspar_atomic_exch_ulonglong((__global unsigned long long*)address,
                                                      (unsigned long long)val);
}
inline long gspar_atomic_exch_long(__global long* address, long val) {
    return (long)gspar_atomic_exch_longlong((__global long long*)address, (long long)val);
}

// CAS
inline int gspar_atomic_cas_int(__global int* address, int compare, int val) {
    return atom_cmpxchg((volatile __global int*)address, compare, val);
}
inline unsigned int gspar_atomic_cas_uint(__global unsigned int* address,
                                         unsigned int compare, unsigned int val) {
    return atom_cmpxchg((volatile __global unsigned int*)address, compare, val);
}
inline float gspar_atomic_cas_float(__global float* address, float compare, float val) {
    unsigned int old = atom_cmpxchg((volatile __global unsigned int*)address,
                                   gspar_bitcast_u32(compare),
                                   gspar_bitcast_u32(val));
    return gspar_bitcast_f32(old);
}
inline double gspar_atomic_cas_double(__global double* address, double compare, double val) {
    unsigned long old = atom_cmpxchg((volatile __global unsigned long*)address,
                                    gspar_bitcast_u64(compare),
                                    gspar_bitcast_u64(val));
    return gspar_bitcast_f64(old);
}
inline long long gspar_atomic_cas_longlong(__global long long* address, long long compare, long long val) {
    unsigned long old = atom_cmpxchg((volatile __global unsigned long*)address,
                                    gspar_bitcast_u64_ll(compare),
                                    gspar_bitcast_u64_ll(val));
    return gspar_bitcast_ll_u64(old);
}
inline unsigned long long gspar_atomic_cas_ulonglong(__global unsigned long long* address,
                                                     unsigned long long compare,
                                                     unsigned long long val) {
    unsigned long old = atom_cmpxchg((volatile __global unsigned long*)address,
                                    (unsigned long)compare,
                                    (unsigned long)val);
    return (unsigned long long)old;
}
inline unsigned long gspar_atomic_cas_ulong(__global unsigned long* address,
                                            unsigned long compare, unsigned long val) {
    return (unsigned long)gspar_atomic_cas_ulonglong((__global unsigned long long*)address,
                                                     (unsigned long long)compare,
                                                     (unsigned long long)val);
}
inline long gspar_atomic_cas_long(__global long* address, long compare, long val) {
    return (long)gspar_atomic_cas_longlong((__global long long*)address, (long long)compare, (long long)val);
}

// AND / OR / XOR (integers only)
inline int gspar_atomic_and_int(__global int* address, int val) {
    return atomic_and((volatile __global int*)address, val);
}
inline unsigned int gspar_atomic_and_uint(__global unsigned int* address, unsigned int val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        old = gspar_cas_u32(p, assumed, assumed & val);
    } while (assumed != old);
    return old;
}
inline int gspar_atomic_or_int(__global int* address, int val) {
    return atomic_or((volatile __global int*)address, val);
}
inline unsigned int gspar_atomic_or_uint(__global unsigned int* address, unsigned int val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        old = gspar_cas_u32(p, assumed, assumed | val);
    } while (assumed != old);
    return old;
}
inline int gspar_atomic_xor_int(__global int* address, int val) {
    return atomic_xor((volatile __global int*)address, val);
}
inline unsigned int gspar_atomic_xor_uint(__global unsigned int* address, unsigned int val) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        old = gspar_cas_u32(p, assumed, assumed ^ val);
    } while (assumed != old);
    return old;
}

// 64-bit bitwise ops (use CAS)
inline unsigned long long gspar_atomic_and_ulonglong(__global unsigned long long* address,
                                                     unsigned long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    unsigned long v = (unsigned long)val;
    do {
        assumed = old;
        old = gspar_cas_u64(p, assumed, assumed & v);
    } while (assumed != old);
    return (unsigned long long)old;
}
inline unsigned long long gspar_atomic_or_ulonglong(__global unsigned long long* address,
                                                    unsigned long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    unsigned long v = (unsigned long)val;
    do {
        assumed = old;
        old = gspar_cas_u64(p, assumed, assumed | v);
    } while (assumed != old);
    return (unsigned long long)old;
}
inline unsigned long long gspar_atomic_xor_ulonglong(__global unsigned long long* address,
                                                     unsigned long long val) {
    volatile __global unsigned long* p = (volatile __global unsigned long*)address;
    unsigned long old = *p, assumed;
    unsigned long v = (unsigned long)val;
    do {
        assumed = old;
        old = gspar_cas_u64(p, assumed, assumed ^ v);
    } while (assumed != old);
    return (unsigned long long)old;
}
inline unsigned long gspar_atomic_and_ulong(__global unsigned long* address, unsigned long val) {
    return (unsigned long)gspar_atomic_and_ulonglong((__global unsigned long long*)address, (unsigned long long)val);
}
inline unsigned long gspar_atomic_or_ulong(__global unsigned long* address, unsigned long val) {
    return (unsigned long)gspar_atomic_or_ulonglong((__global unsigned long long*)address, (unsigned long long)val);
}
inline unsigned long gspar_atomic_xor_ulong(__global unsigned long* address, unsigned long val) {
    return (unsigned long)gspar_atomic_xor_ulonglong((__global unsigned long long*)address, (unsigned long long)val);
}

// INC / DEC (unsigned int only, like HIP list)
inline unsigned int gspar_atomic_inc_uint(__global unsigned int* address) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        old = gspar_cas_u32(p, assumed, assumed + 1u);
    } while (assumed != old);
    return old;
}
inline unsigned int gspar_atomic_dec_uint(__global unsigned int* address) {
    volatile __global unsigned int* p = (volatile __global unsigned int*)address;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        old = gspar_cas_u32(p, assumed, assumed - 1u);
    } while (assumed != old);
    return old;
}

// ------------------------------------------------------------------
// "Official" HIP-like API names for OpenCL (no suffix), via overloads.
// This matches HIP interface: user calls gspar_atomic_add(), etc.
// Enabled only on Clang-based OpenCL compilers.
// ------------------------------------------------------------------
#ifdef __clang__
#define GSPAR_OVERLOADABLE __attribute__((overloadable))

// add
GSPAR_OVERLOADABLE inline int gspar_atomic_add(__global int* a, int v) { return gspar_atomic_add_int(a, v); }
GSPAR_OVERLOADABLE inline unsigned int gspar_atomic_add(__global unsigned int* a, unsigned int v) { return gspar_atomic_add_uint(a, v); }
GSPAR_OVERLOADABLE inline float gspar_atomic_add(__global float* a, float v) { return gspar_atomic_add_float(a, v); }
GSPAR_OVERLOADABLE inline double gspar_atomic_add(__global double* a, double v) { return gspar_atomic_add_double(a, v); }
GSPAR_OVERLOADABLE inline long long gspar_atomic_add(__global long long* a, long long v) { return gspar_atomic_add_longlong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long long gspar_atomic_add(__global unsigned long long* a, unsigned long long v) { return gspar_atomic_add_ulonglong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long gspar_atomic_add(__global unsigned long* a, unsigned long v) { return gspar_atomic_add_ulong(a, v); }
GSPAR_OVERLOADABLE inline long gspar_atomic_add(__global long* a, long v) { return gspar_atomic_add_long(a, v); }

// sub
GSPAR_OVERLOADABLE inline int gspar_atomic_sub(__global int* a, int v) { return gspar_atomic_sub_int(a, v); }
GSPAR_OVERLOADABLE inline unsigned int gspar_atomic_sub(__global unsigned int* a, unsigned int v) { return gspar_atomic_sub_uint(a, v); }
GSPAR_OVERLOADABLE inline float gspar_atomic_sub(__global float* a, float v) { return gspar_atomic_sub_float(a, v); }
GSPAR_OVERLOADABLE inline double gspar_atomic_sub(__global double* a, double v) { return gspar_atomic_sub_double(a, v); }
GSPAR_OVERLOADABLE inline long long gspar_atomic_sub(__global long long* a, long long v) { return gspar_atomic_sub_longlong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long long gspar_atomic_sub(__global unsigned long long* a, unsigned long long v) { return gspar_atomic_sub_ulonglong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long gspar_atomic_sub(__global unsigned long* a, unsigned long v) { return gspar_atomic_sub_ulong(a, v); }
GSPAR_OVERLOADABLE inline long gspar_atomic_sub(__global long* a, long v) { return gspar_atomic_sub_long(a, v); }

// mul
GSPAR_OVERLOADABLE inline int gspar_atomic_mul(__global int* a, int v) { return gspar_atomic_mul_int(a, v); }
GSPAR_OVERLOADABLE inline unsigned int gspar_atomic_mul(__global unsigned int* a, unsigned int v) { return gspar_atomic_mul_uint(a, v); }
GSPAR_OVERLOADABLE inline float gspar_atomic_mul(__global float* a, float v) { return gspar_atomic_mul_float(a, v); }
GSPAR_OVERLOADABLE inline double gspar_atomic_mul(__global double* a, double v) { return gspar_atomic_mul_double(a, v); }
GSPAR_OVERLOADABLE inline long long gspar_atomic_mul(__global long long* a, long long v) { return gspar_atomic_mul_longlong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long long gspar_atomic_mul(__global unsigned long long* a, unsigned long long v) { return gspar_atomic_mul_ulonglong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long gspar_atomic_mul(__global unsigned long* a, unsigned long v) { return gspar_atomic_mul_ulong(a, v); }
GSPAR_OVERLOADABLE inline long gspar_atomic_mul(__global long* a, long v) { return gspar_atomic_mul_long(a, v); }

// div
GSPAR_OVERLOADABLE inline int gspar_atomic_div(__global int* a, int v) { return gspar_atomic_div_int(a, v); }
GSPAR_OVERLOADABLE inline unsigned int gspar_atomic_div(__global unsigned int* a, unsigned int v) { return gspar_atomic_div_uint(a, v); }
GSPAR_OVERLOADABLE inline float gspar_atomic_div(__global float* a, float v) { return gspar_atomic_div_float(a, v); }
GSPAR_OVERLOADABLE inline double gspar_atomic_div(__global double* a, double v) { return gspar_atomic_div_double(a, v); }
GSPAR_OVERLOADABLE inline long long gspar_atomic_div(__global long long* a, long long v) { return gspar_atomic_div_longlong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long long gspar_atomic_div(__global unsigned long long* a, unsigned long long v) { return gspar_atomic_div_ulonglong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long gspar_atomic_div(__global unsigned long* a, unsigned long v) { return gspar_atomic_div_ulong(a, v); }
GSPAR_OVERLOADABLE inline long gspar_atomic_div(__global long* a, long v) { return gspar_atomic_div_long(a, v); }

// min
GSPAR_OVERLOADABLE inline int gspar_atomic_min(__global int* a, int v) { return gspar_atomic_min_int(a, v); }
GSPAR_OVERLOADABLE inline unsigned int gspar_atomic_min(__global unsigned int* a, unsigned int v) { return gspar_atomic_min_uint(a, v); }
GSPAR_OVERLOADABLE inline float gspar_atomic_min(__global float* a, float v) { return gspar_atomic_min_float(a, v); }
GSPAR_OVERLOADABLE inline double gspar_atomic_min(__global double* a, double v) { return gspar_atomic_min_double(a, v); }
GSPAR_OVERLOADABLE inline long long gspar_atomic_min(__global long long* a, long long v) { return gspar_atomic_min_longlong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long long gspar_atomic_min(__global unsigned long long* a, unsigned long long v) { return gspar_atomic_min_ulonglong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long gspar_atomic_min(__global unsigned long* a, unsigned long v) { return gspar_atomic_min_ulong(a, v); }
GSPAR_OVERLOADABLE inline long gspar_atomic_min(__global long* a, long v) { return gspar_atomic_min_long(a, v); }

// max
GSPAR_OVERLOADABLE inline int gspar_atomic_max(__global int* a, int v) { return gspar_atomic_max_int(a, v); }
GSPAR_OVERLOADABLE inline unsigned int gspar_atomic_max(__global unsigned int* a, unsigned int v) { return gspar_atomic_max_uint(a, v); }
GSPAR_OVERLOADABLE inline float gspar_atomic_max(__global float* a, float v) { return gspar_atomic_max_float(a, v); }
GSPAR_OVERLOADABLE inline double gspar_atomic_max(__global double* a, double v) { return gspar_atomic_max_double(a, v); }
GSPAR_OVERLOADABLE inline long long gspar_atomic_max(__global long long* a, long long v) { return gspar_atomic_max_longlong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long long gspar_atomic_max(__global unsigned long long* a, unsigned long long v) { return gspar_atomic_max_ulonglong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long gspar_atomic_max(__global unsigned long* a, unsigned long v) { return gspar_atomic_max_ulong(a, v); }
GSPAR_OVERLOADABLE inline long gspar_atomic_max(__global long* a, long v) { return gspar_atomic_max_long(a, v); }

// exch
GSPAR_OVERLOADABLE inline int gspar_atomic_exch(__global int* a, int v) { return gspar_atomic_exch_int(a, v); }
GSPAR_OVERLOADABLE inline unsigned int gspar_atomic_exch(__global unsigned int* a, unsigned int v) { return gspar_atomic_exch_uint(a, v); }
GSPAR_OVERLOADABLE inline float gspar_atomic_exch(__global float* a, float v) { return gspar_atomic_exch_float(a, v); }
GSPAR_OVERLOADABLE inline double gspar_atomic_exch(__global double* a, double v) { return gspar_atomic_exch_double(a, v); }
GSPAR_OVERLOADABLE inline long long gspar_atomic_exch(__global long long* a, long long v) { return gspar_atomic_exch_longlong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long long gspar_atomic_exch(__global unsigned long long* a, unsigned long long v) { return gspar_atomic_exch_ulonglong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long gspar_atomic_exch(__global unsigned long* a, unsigned long v) { return gspar_atomic_exch_ulong(a, v); }
GSPAR_OVERLOADABLE inline long gspar_atomic_exch(__global long* a, long v) { return gspar_atomic_exch_long(a, v); }

// cas
GSPAR_OVERLOADABLE inline int gspar_atomic_cas(__global int* a, int c, int v) { return gspar_atomic_cas_int(a, c, v); }
GSPAR_OVERLOADABLE inline unsigned int gspar_atomic_cas(__global unsigned int* a, unsigned int c, unsigned int v) { return gspar_atomic_cas_uint(a, c, v); }
GSPAR_OVERLOADABLE inline float gspar_atomic_cas(__global float* a, float c, float v) { return gspar_atomic_cas_float(a, c, v); }
GSPAR_OVERLOADABLE inline double gspar_atomic_cas(__global double* a, double c, double v) { return gspar_atomic_cas_double(a, c, v); }
GSPAR_OVERLOADABLE inline long long gspar_atomic_cas(__global long long* a, long long c, long long v) { return gspar_atomic_cas_longlong(a, c, v); }
GSPAR_OVERLOADABLE inline unsigned long long gspar_atomic_cas(__global unsigned long long* a, unsigned long long c, unsigned long long v) { return gspar_atomic_cas_ulonglong(a, c, v); }
GSPAR_OVERLOADABLE inline unsigned long gspar_atomic_cas(__global unsigned long* a, unsigned long c, unsigned long v) { return gspar_atomic_cas_ulong(a, c, v); }
GSPAR_OVERLOADABLE inline long gspar_atomic_cas(__global long* a, long c, long v) { return gspar_atomic_cas_long(a, c, v); }

// and/or/xor
GSPAR_OVERLOADABLE inline int gspar_atomic_and(__global int* a, int v) { return gspar_atomic_and_int(a, v); }
GSPAR_OVERLOADABLE inline unsigned int gspar_atomic_and(__global unsigned int* a, unsigned int v) { return gspar_atomic_and_uint(a, v); }

GSPAR_OVERLOADABLE inline int gspar_atomic_or(__global int* a, int v) { return gspar_atomic_or_int(a, v); }
GSPAR_OVERLOADABLE inline unsigned int gspar_atomic_or(__global unsigned int* a, unsigned int v) { return gspar_atomic_or_uint(a, v); }

GSPAR_OVERLOADABLE inline int gspar_atomic_xor(__global int* a, int v) { return gspar_atomic_xor_int(a, v); }
GSPAR_OVERLOADABLE inline unsigned int gspar_atomic_xor(__global unsigned int* a, unsigned int v) { return gspar_atomic_xor_uint(a, v); }

GSPAR_OVERLOADABLE inline unsigned long long gspar_atomic_and(__global unsigned long long* a, unsigned long long v) { return gspar_atomic_and_ulonglong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long long gspar_atomic_or(__global unsigned long long* a, unsigned long long v) { return gspar_atomic_or_ulonglong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long long gspar_atomic_xor(__global unsigned long long* a, unsigned long long v) { return gspar_atomic_xor_ulonglong(a, v); }

GSPAR_OVERLOADABLE inline unsigned long gspar_atomic_and(__global unsigned long* a, unsigned long v) { return gspar_atomic_and_ulong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long gspar_atomic_or(__global unsigned long* a, unsigned long v) { return gspar_atomic_or_ulong(a, v); }
GSPAR_OVERLOADABLE inline unsigned long gspar_atomic_xor(__global unsigned long* a, unsigned long v) { return gspar_atomic_xor_ulong(a, v); }

// inc/dec
GSPAR_OVERLOADABLE inline unsigned int gspar_atomic_inc(__global unsigned int* a) { return gspar_atomic_inc_uint(a); }
GSPAR_OVERLOADABLE inline unsigned int gspar_atomic_dec(__global unsigned int* a) { return gspar_atomic_dec_uint(a); }

#undef GSPAR_OVERLOADABLE
#endif // __clang__

)CLC";
}

// Translate portable GSParLib source macros into OpenCL-specific definitions.
std::string KernelGenerator::replaceMacroKeywords(std::string kernelSource) {
    kernelSource = std::regex_replace(kernelSource, std::regex("unsigned\\s+long\\s+long"), "ulong");
    kernelSource = std::regex_replace(kernelSource, std::regex("GSPAR_DEVICE_MACRO_BEGIN"), "#define");
    kernelSource = std::regex_replace(kernelSource, std::regex("GSPAR_DEVICE_MACRO_END"), "\n");

    // --------------------------------------------------------------------
    // Dynamic shared/local memory for string kernels.
    //
    // User code:
    //   GSPAR_DEVICE_SHARED_MEMORY VALUE_TYPE shared_data[];
    //
    // CUDA/HIP:
    //   extern __shared__ VALUE_TYPE shared_data[];
    //
    // OpenCL cannot use an incomplete __local array inside the kernel body.
    // Therefore, for OpenCL, we transform the declaration into an internal
    // trailing kernel argument:
    //   __local VALUE_TYPE* shared_data
    //
    // The application does not call setParameter() for this argument.
    // It is configured internally in Kernel::runAsync() using
    // setSharedMemoryAllocation().
    // --------------------------------------------------------------------
    // Identify dynamic shared memory declarations in the kernel source.
    std::regex dynamicSharedRegex(
        R"(GSPAR_DEVICE_SHARED_MEMORY\s+([A-Za-z_][A-Za-z0-9_]*(?:\s+[A-Za-z_][A-Za-z0-9_]*)*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*\]\s*;)"
    );

    std::smatch match;

    if (std::regex_search(kernelSource, match, dynamicSharedRegex)) {
        const std::string sharedType = match[1].str();
        const std::string sharedName = match[2].str();

        const size_t declarationPosition =
            static_cast<size_t>(match.position(0));

        const size_t kernelPosition =
            kernelSource.rfind("GSPAR_DEVICE_KERNEL", declarationPosition);

        if (kernelPosition != std::string::npos) {
            const size_t openParen = kernelSource.find('(', kernelPosition);

            if (openParen != std::string::npos &&
                openParen < declarationPosition) {

                int depth = 0;
                size_t closeParen = std::string::npos;

                for (size_t i = openParen; i < kernelSource.size(); ++i) {
                    if (kernelSource[i] == '(') {
                        ++depth;
                    } else if (kernelSource[i] == ')') {
                        --depth;

                        if (depth == 0) {
                            closeParen = i;
                            break;
                        }
                    }
                }

                if (closeParen != std::string::npos &&
                    closeParen < declarationPosition) {

                    std::string params =
                        kernelSource.substr(
                            openParen + 1,
                            closeParen - openParen - 1
                        );

                    const size_t first =
                        params.find_first_not_of(" \t\n\r");

                    const size_t last =
                        params.find_last_not_of(" \t\n\r");

                    bool hasRegularParams = false;

                    if (first != std::string::npos) {
                        const std::string trimmedParams =
                            params.substr(first, last - first + 1);

                        hasRegularParams = (trimmedParams != "void");
                    }

                    const std::string localArgument =
                        std::string(hasRegularParams ? ", " : "") +
                        KernelGenerator::SHARED_MEMORY_PREFIX + " " +
                        sharedType + "* " + sharedName;

                    // Append the internal local-memory argument to the kernel signature.
                    kernelSource.insert(closeParen, localArgument);
                }
            }
        }
    }

    // --------------------------------------------------------------------
    // Remove the original body declaration.
    //
    // Before:
    //   GSPAR_DEVICE_SHARED_MEMORY VALUE_TYPE shared_data[];
    //
    // After OpenCL rewriting, shared_data already exists as:
    //   __local VALUE_TYPE* shared_data
    // --------------------------------------------------------------------
    kernelSource = std::regex_replace(
        kernelSource,
        dynamicSharedRegex,
        ""
    );

    return kernelSource;
}
// No additional initialization code is required by the OpenCL backend.
std::string KernelGenerator::generateInitKernel(Pattern::BaseParallelPattern* pattern, Dimensions max) {
    return "";
}
// Generate the kernel parameters, including address-space qualifiers.
std::string KernelGenerator::generateParams(Pattern::BaseParallelPattern* pattern, Dimensions dims) {
    std::string r = "";
    for(int d = 0; d < dims.getCount(); d++) {
        if (dims.is(d)) {
            std::string varName = this->getStdVarNameForDimension(pattern->getStdVarNames(), d);
            r += "const unsigned long gspar_max_" + varName + ",";
            if (dims[d].min && !pattern->isBatched()) {
                // TODO: Support minimum indices in batched execution.
                r += "const unsigned long gspar_min_" + varName + ",";
            }
        }
    }
    if (pattern->isBatched()) {
        // Preserve the parameter name used by other generation methods.
        r += "unsigned int gspar_batch_size,";
    }
    for(auto &param : pattern->getParameterList()) {
        if (param->direction != Pattern::ParameterDirection::GSPAR_PARAM_NONE) {
            if (param->paramValueType == Pattern::ParameterValueType::GSPAR_PARAM_POINTER || param->isBatched()) { // Batched values are always pointers
                r += KernelGenerator::GLOBAL_MEMORY_PREFIX + " ";
            }
            if (param->direction == Pattern::ParameterDirection::GSPAR_PARAM_IN && param->isConstant()) {
                r += "const ";
            }
            r += param->toKernelParameter() + ",";
        }
    }
    if (pattern->isUsingSharedMemory()) {
        auto shmem = pattern->getSharedMemoryParameter();
        r += KernelGenerator::SHARED_MEMORY_PREFIX + " " + shmem->toString();
    } else {
        if (!r.empty()) r.pop_back(); // removes last comma
    }
    return r;
}
// Generate the standard work-item indices and batch offsets.
std::string KernelGenerator::generateStdVariables(Pattern::BaseParallelPattern* pattern, Dimensions dims) {
    std::array<std::string, 3> patternNames = pattern->getStdVarNames();

    // OpenCL get_global_id returns a size_t, so this is the type of our std variables
    // https://www.khronos.org/registry/OpenCL/specs/opencl-1.2.pdf#page=244
    std::string r;
    for(int d = 0; d < dims.getCount(); d++) {
        if (dims.is(d)) {
            std::string varName = this->getStdVarNameForDimension(patternNames, d);
            if (pattern->isBatched()) {
                r += "size_t gspar_global_" + varName;
            } else {
                r += "size_t " + varName;
            }
            r += " = gspar_get_global_id(" + std::to_string(d) + ")";
            if (dims[d].min && !pattern->isBatched()) {
                // TODO: Support minimum indices in batched execution.
                r += " + gspar_min_" + varName;
            }
            r += "; \n";
            // TODO: Support multidimensional batches.
            if (pattern->isBatched()) {
                // Use integer division to determine the batch index.
                r += "size_t gspar_batch_" + varName + " = ((size_t)(gspar_global_" + varName + " / " + std::to_string(dims[d].max) + ")); \n";
                r += "size_t gspar_offset_" + varName + " = gspar_batch_" + varName + " * " + std::to_string(dims[d].max) + "; \n";
                // Preserve the variable names used by other generation methods.
                r += "size_t " + varName + " = gspar_global_" + varName + " - gspar_offset_" + varName + "; \n";
            }
        }
    }
    return r;
}
// Generate the initialization code for batched kernel parameters.
std::string KernelGenerator::generateBatchedParametersInitialization(Pattern::BaseParallelPattern* pattern, Dimensions dims) {
    std::array<std::string, 3> patternNames = pattern->getStdVarNames();
    // TODO: Support multidimensional batches.
    std::string stdVarFirstDimension = this->getStdVarNameForDimension(patternNames, 0);

    std::string r = "";
    for(auto &param : pattern->getParameterList()) {
        if (param->isBatched()) {
            if (param->paramValueType == Pattern::ParameterValueType::GSPAR_PARAM_POINTER) {
                r += "__global ";
            }
            r += param->type.getFullName() + " " + param->name + " = ";
            if (param->paramValueType == Pattern::ParameterValueType::GSPAR_PARAM_POINTER) {
                r += "&" + param->getKernelParameterName() + "[gspar_offset_" + stdVarFirstDimension + "]";
            } else if (param->paramValueType == Pattern::ParameterValueType::GSPAR_PARAM_VALUE) {
                r += param->getKernelParameterName() + "[gspar_batch_" + stdVarFirstDimension + "]";
            }
            r += ";\n";
        }
    }
    return r;
}
