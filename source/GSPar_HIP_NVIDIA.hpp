// --------------------------------------------------------------------
// GSParLib Driver API (HIP NVIDIA).
// Implements the GPU programming abstractions of the Driver API using
// HIP for device operations and HIPRTC for runtime kernel compilation.
// --------------------------------------------------------------------

#ifndef __GSPAR_HIP_INCLUDED__
#define __GSPAR_HIP_INCLUDED__

// Select the NVIDIA HIP platform.
#ifndef __HIP_PLATFORM_NVIDIA__
#define __HIP_PLATFORM_NVIDIA__
#endif

#include <string>
#include <vector>
#include <map>
#include <mutex>
#include <regex>
#include <iostream>
#include <cstring>
#include <typeinfo>

#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#include <hip/hiprtc.h>

// Use void* for compatibility with HIP memory allocation and copy functions on NVIDIA GPUs.
using GSParHipDevicePtr = void*;

#ifdef GSPAR_DEBUG
#include <sstream>
#endif

// --------------------------------------------------------------------
// Forward declarations.
// Declare the HIP Driver API classes before including the shared base
// classes that depend on these types.
// --------------------------------------------------------------------

namespace GSPar {
    namespace Driver {
        namespace HIP {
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
// Define the HIP NVIDIA implementations of the shared GPU programming
// abstractions used by the Driver API and Pattern API.
// --------------------------------------------------------------------
namespace GSPar {
    namespace Driver {
        namespace HIP {

            // --------------------------------------------------------------------
            // Error reporting.
            // Translate HIP and HIPRTC error codes into Driver API exceptions.
            // Compilation failures can also include the compiler log.
            // --------------------------------------------------------------------

            // Represent errors reported by HIP runtime operations.
            class Exception :
                public BaseException<hipError_t> {
            protected:
                std::string getErrorString(hipError_t code) override;

            public:
                explicit Exception(std::string msg, std::string details = "");
                explicit Exception(hipError_t code, std::string details = "");

                static Exception* checkError(hipError_t code, std::string details = "");
                static void throwIfFailed(hipError_t code, std::string details = "");
            };

            #define throwCompilationExceptionIfFailed( code, hipProgram ) CompilationException::throwIfFailed( code, hipProgram, defaultExceptionDetails() )

            // Represent errors reported by HIPRTC compilation operations.
            class CompilationException :
                public BaseException<hiprtcResult> {
            protected:
                std::string getErrorString(hiprtcResult code) override;

            public:
                explicit CompilationException(std::string msg, std::string details = "");
                explicit CompilationException(hiprtcResult code, std::string details = "");

                static CompilationException* checkError(hiprtcResult code, std::string details = "");
                static void throwIfFailed(hiprtcResult code, std::string details = "");
                static void throwIfFailed(hiprtcResult code, hiprtcProgram hipProgram, std::string details = "");
            };

            // --------------------------------------------------------------------
            // Execution flows.
            // Represent execution flows using HIP streams to submit operations
            // and synchronize their completion.
            // --------------------------------------------------------------------

            class ExecutionFlow :
                virtual public BaseExecutionFlow<ExecutionFlow, Device, hipStream_t> {
            public:
                ExecutionFlow();
                explicit ExecutionFlow(Device* device);
                virtual ~ExecutionFlow();
                hipStream_t start() override;
                void synchronize() override;

                static hipStream_t checkAndStartFlow(Device* device, ExecutionFlow* executionFlow = NULL);
            };

            // --------------------------------------------------------------------
            // Asynchronous execution support.
            // Track the HIP stream associated with asynchronous operations and
            // provide mechanisms to wait for their completion.
            // --------------------------------------------------------------------

            class AsyncExecutionSupport :
                virtual public BaseAsyncExecutionSupport<hipStream_t> {
            public:
                AsyncExecutionSupport(hipStream_t asyncObj = NULL);
                void waitAsync() override;

                static void waitAllAsync(std::initializer_list<AsyncExecutionSupport*> asyncs);
            };

            // --------------------------------------------------------------------
            // Backend initialization and device discovery.
            // Manage the HIP singleton instance, initialize the runtime, and
            // enumerate the GPUs available through this backend.
            // --------------------------------------------------------------------

            class Instance :
                public BaseInstance<ExecutionFlow, Device, Kernel, MemoryObject, ChunkedMemoryObject, KernelGenerator> {
            protected:
                // Singleton instance of the HIP NVIDIA backend.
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
            // Represent a GPU, manage its primary HIP context and default execution
            // flow, expose hardware properties, and create memory and kernel objects.
            // --------------------------------------------------------------------

            class Device :
                public BaseDevice<ExecutionFlow, Kernel, MemoryObject, ChunkedMemoryObject, hipCtx_t, hipDevice_t*, hipStream_t> {
            private:
                // Protect access to the device attribute cache.
                mutable std::mutex attributeCacheMutex;
                // Store previously queried hardware attributes.
                std::map<hipDeviceAttribute_t, int> attributeCache;
                // Device identifier within the HIP backend.
                int deviceId;

            public:
                using BaseDevice<ExecutionFlow, Kernel, MemoryObject, ChunkedMemoryObject, hipCtx_t, hipDevice_t*, hipStream_t>::malloc;
                
                Device();
                explicit Device(int ordinal);
                virtual ~Device();
                ExecutionFlow* getDefaultExecutionFlow() override;
                hipCtx_t getContext() override;
                hipStream_t startDefaultExecutionFlow() override;
                unsigned int getDeviceId();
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

                const int queryInfoNumeric(hipDeviceAttribute_t paramName, bool cacheable = true);
                std::tuple<hiprtcProgram, hipModule_t> compileHipProgramAndLoadModule(std::string source, const std::string programName);
            };

            // --------------------------------------------------------------------
            // Kernel management and execution.
            // Manage runtime-compiled kernels, register parameters, configure launch
            // dimensions, and submit asynchronous execution through HIP streams.
            // --------------------------------------------------------------------

            class Kernel :
                public BaseKernel<ExecutionFlow, Device, MemoryObject, ChunkedMemoryObject, hipStream_t>,
                public AsyncExecutionSupport {
            private:
                // HIPRTC program used to compile the kernel source.
                hiprtcProgram hipProgram = NULL;
                // Loaded module containing the compiled kernel.
                hipModule_t hipModule = NULL;
                // Function handle used to launch the kernel.
                hipFunction_t hipFunction = NULL;
                // Addresses of the arguments passed to the HIP kernel launch.
                std::vector<void*> kernelParams;
                // Indicates whether the HIPRTC program is shared rather than owned.
                bool isPrecompiled;
                // Store previously queried kernel attributes.
                std::map<hipFunction_attribute, int> attributeCache;

                void loadHipFunction(const std::string kernelName);

            public:
                Kernel();
                Kernel(Device* device, const std::string kernelSource, const std::string kernelName);
                virtual ~Kernel();
                virtual void cloneInto(BaseKernelBase* baseOther) override;
                int setParameter(MemoryObject* memoryObject) override;
                int setParameter(ChunkedMemoryObject* chunkedMemoryObject) override;
                int setParameter(size_t parmSize, void* parm) override;
                int setParameter(size_t parmSize, const void* parm) override;
                void clearParameters() override;
                Dimensions getNumBlocksAndThreadsFor(Dimensions dims) override;
                void runAsync(Dimensions max, ExecutionFlow* executionFlow = NULL) override;

                Kernel(Device* device, hiprtcProgram hipProgram, hipModule_t hipModule, const std::string kernelName);
                const int queryInfoNumeric(hipFunction_attribute paramName, bool cacheable = true);
            };

            // --------------------------------------------------------------------
            // Memory allocation and transfers.
            // Represent a device memory allocation and its associated host memory,
            // supporting synchronous and asynchronous data transfers.
            // --------------------------------------------------------------------

            class MemoryObject :
                public BaseMemoryObject<Exception, ExecutionFlow, Device, GSParHipDevicePtr*, hipStream_t>,
                public AsyncExecutionSupport {
            private:
                void allocDeviceMemory();
            public:
                MemoryObject(Device* device, size_t size, void* hostPtr, bool readOnly, bool writeOnly);
                MemoryObject(Device* device, size_t size, const void* hostPtr);
                virtual ~MemoryObject();
                virtual void pinHostMemory() override;
                virtual void copyIn() override;
                virtual void copyOut() override;
                virtual void copyInAsync(ExecutionFlow* executionFlow = NULL) override;
                virtual void copyOutAsync(ExecutionFlow* executionFlow = NULL) override;
            };

            // --------------------------------------------------------------------
            // Chunked memory allocation and transfers.
            // Represent multiple host memory chunks in one device allocation and
            // support transfers of individual chunks or the entire allocation.
            // --------------------------------------------------------------------

            class ChunkedMemoryObject :
                public BaseChunkedMemoryObject<Exception, ExecutionFlow, Device, GSParHipDevicePtr*, hipStream_t>,
                public AsyncExecutionSupport {
            private:
                void allocDeviceMemory();

            public:
                ChunkedMemoryObject(Device* device, unsigned int chunks, size_t chunkSize, void** hostPointers, bool readOnly, bool writeOnly);
                ChunkedMemoryObject(Device* device, unsigned int chunks, size_t chunkSize, const void** hostPointers);
                virtual ~ChunkedMemoryObject();
                virtual void pinHostMemory() override;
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
                public BaseStreamElement<ExecutionFlow, Device, hipStream_t, hipStream_t>,
                public AsyncExecutionSupport,
                public ExecutionFlow {
            private:
                Kernel* kernel;

            public:
                explicit StreamElement(Device* device);
                ~StreamElement();
            };

            // --------------------------------------------------------------------
            // Kernel source generation.
            // Generate the HIP device functions, qualifiers, and parameter code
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
                // Provide double-precision atomic addition for older NVIDIA architectures.
                static const std::string ATOMIC_ADD_POLYFILL;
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
// Implement the declared abstractions through HIP runtime operations
// and HIPRTC kernel compilation.
// --------------------------------------------------------------------
using namespace GSPar::Driver::HIP;

// --------------------------------------------------------------------
// Error reporting.
// Translate HIP and HIPRTC error codes into Driver API exceptions.
// Compilation failures can also include the compiler log.
// --------------------------------------------------------------------

// Retrieve the HIP error name and description.
std::string Exception::getErrorString(hipError_t code) {
    const char* errName = hipGetErrorName(code);
    const char* errString = hipGetErrorString(code);
    std::string res(errName ? errName : "hipError");
    res.append(": ");
    res.append(errString ? errString : "(unknown HIP error)");
    return res;
}
Exception::Exception(std::string msg, std::string details) : BaseException(msg, details) { }
Exception::Exception(hipError_t code, std::string details) : BaseException(code, details) {
    this->msg = this->getErrorString(code);
}
Exception* Exception::checkError(hipError_t code, std::string details) {
    return BaseException::checkError<Exception>(code, hipSuccess, details);
}
void Exception::throwIfFailed(hipError_t code, std::string details) {
    BaseException::throwIfFailed<Exception>(code, hipSuccess, details);
}
// Retrieve the HIPRTC error description.
std::string CompilationException::getErrorString(hiprtcResult code) {
    const char* errString = hiprtcGetErrorString(code);
    return std::string(errString ? errString : "hiprtcError");
}
CompilationException::CompilationException(std::string msg, std::string details) : BaseException(msg, details) { }
CompilationException::CompilationException(hiprtcResult code, std::string details) : BaseException(code, details) {
    this->msg = this->getErrorString(code);
}
CompilationException* CompilationException::checkError(hiprtcResult code, std::string details) {
    return BaseException::checkError<CompilationException>(code, HIPRTC_SUCCESS, details);
}
void CompilationException::throwIfFailed(hiprtcResult code, std::string details) {
    BaseException::throwIfFailed<CompilationException>(code, HIPRTC_SUCCESS, details);
}
// Include the HIPRTC compiler log when compilation fails.
void CompilationException::throwIfFailed(hiprtcResult code, hiprtcProgram hipProgram, std::string details) {
    if (code == HIPRTC_ERROR_COMPILATION) {
        // Retrieve the compiler log and append it to the exception details.
        size_t logSize = 0;
        hiprtcGetProgramLogSize(hipProgram, &logSize);
        char* log = new char[logSize];
        hiprtcGetProgramLog(hipProgram, log);
        details += "\n" + std::string(log);
        delete[] log;
    }
    BaseException::throwIfFailed<CompilationException>(code, HIPRTC_SUCCESS, details);
}

// --------------------------------------------------------------------
// Execution flows.
// Represent execution flows using HIP streams to submit operations
// and synchronize their completion.
// --------------------------------------------------------------------

ExecutionFlow::ExecutionFlow() : BaseExecutionFlow() { }
ExecutionFlow::ExecutionFlow(Device* device) : BaseExecutionFlow(device) { }
// Release the HIP stream and report any error encountered during cleanup.
ExecutionFlow::~ExecutionFlow() {
    #ifdef GSPAR_DEBUG
        std::stringstream ss;
    #endif
    if (this->flowObject) {
        #ifdef GSPAR_DEBUG
            ss << "[GSPar Execution Flow " << this << "] clearing hipStream_t" << std::endl;
            std::cout << ss.str();
            ss.str("");
        #endif
        Exception* ex = Exception::checkError( hipStreamDestroy(this->flowObject) );
        if (ex != nullptr) {
            std::cerr << "Failed when releasing HIP stream of execution flow: ";
            std::cerr << ex->what() << " - " << ex->getDetails() << std::endl;
            delete ex;
        }
        this->flowObject = NULL;
    }
}
// Create a non-blocking HIP stream on demand for the associated device.
hipStream_t ExecutionFlow::start() {
    if (!this->device) {
        throw Exception("A device is required to start an execution flow", defaultExceptionDetails());
    }
    if (!this->flowObject) {
        this->device->getContext();
        hipStream_t stream;
        throwExceptionIfFailed( hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) );
        this->setBaseFlowObject(stream);
    }
    return this->getBaseFlowObject();
}
// Wait for all operations submitted to this execution flow.
void ExecutionFlow::synchronize() {
    throwExceptionIfFailed( hipStreamSynchronize(this->getBaseFlowObject()) );
}
// Obtain the supplied execution flow or the default flow of the device.
hipStream_t ExecutionFlow::checkAndStartFlow(Device* device, ExecutionFlow* executionFlow) {
    return BaseExecutionFlow::checkAndStartFlow(device, executionFlow);
}

// --------------------------------------------------------------------
// Asynchronous execution support.
// Track the HIP stream associated with asynchronous operations and
// provide mechanisms to wait for their completion.
// --------------------------------------------------------------------

AsyncExecutionSupport::AsyncExecutionSupport(hipStream_t asyncObj) : BaseAsyncExecutionSupport(asyncObj) { }
// Wait for operations associated with the recorded HIP stream.
void AsyncExecutionSupport::waitAsync() {
    if (this->asyncObject) {
        throwExceptionIfFailed( hipStreamSynchronize(this->asyncObject) );
        this->runningAsync = false;
    }
}
// Synchronize the HIP streams associated with the supplied objects.
void AsyncExecutionSupport::waitAllAsync(std::initializer_list<AsyncExecutionSupport*> asyncs) {
    for (auto async : asyncs) {
        throwExceptionIfFailed( hipStreamSynchronize(async->getBaseAsyncObject()) );
    }
}

// --------------------------------------------------------------------
// Backend initialization and device discovery.
// Manage the HIP singleton instance, initialize the runtime, and
// enumerate the GPUs available through this backend.
// --------------------------------------------------------------------

Instance *Instance::instance = nullptr;
// Rebuild the list of device objects from the GPUs reported by HIP.
void Instance::loadGpuList() {
    this->init();
    this->clearGpuList();

    unsigned int gpuCount = this->getGpuCount();
    for (unsigned int i = 0; i < gpuCount; ++i) {
        this->devices.push_back(new Device(i));
    }
}
Instance::Instance() : BaseInstance(Runtime::GSPAR_RT_HIP) { }
Instance::~Instance() {
    Instance::instance = nullptr;
}
// Return the singleton instance, creating it on the first request.
Instance* Instance::getInstance() {
    if (!instance) {
        instance = new Instance();
    }
    return instance;
}
// Initialize the HIP runtime if it has not already been initialized.
void Instance::init() {
    if (!this->instanceInitiated) {
        throwExceptionIfFailed( hipInit(0) );
        this->instanceInitiated = true;
    }
}
// Query the number of GPUs available through HIP.
unsigned int Instance::getGpuCount() {
    this->init();
    int gpuCount = 0;
    throwExceptionIfFailed( hipGetDeviceCount(&gpuCount) );
    return gpuCount;
}

// --------------------------------------------------------------------
// Device management.
// Represent a GPU, manage its primary HIP context and default execution
// flow, expose hardware properties, and create memory and kernel objects.
// --------------------------------------------------------------------

Device::Device() : BaseDevice() { }
// Retrieve the native HIP device associated with the supplied ordinal.
Device::Device(int ordinal) {
    this->libDevice = new hipDevice_t;
    this->deviceId = ordinal;
    throwExceptionIfFailed( hipDeviceGet(this->libDevice, ordinal) );
}
// Release the default execution flow and retained primary context.
Device::~Device() {
#ifdef GSPAR_DEBUG
    std::cout << "[GSPar Device " << this << "] Destructing";
#endif
    if (this->defaultExecutionFlow) {
        delete this->defaultExecutionFlow;
        this->defaultExecutionFlow = NULL;
    }

    if (this->libContext && this->libDevice) {
        Exception* ex = Exception::checkError( hipCtxSynchronize() );
        if (ex) {
            std::cerr << "Failed when waiting for context to synchronize on Device's destructor: ";
            std::cerr << ex->what() << " - " << ex->getDetails() << std::endl;
            delete ex;
        }

        ex = Exception::checkError( hipDevicePrimaryCtxRelease(*this->libDevice) );
        if (ex) {
            std::cerr << "Failed when releasing primary device context on Device's destructor: ";
            std::cerr << ex->what() << " - " << ex->getDetails() << std::endl;
            delete ex;
        }
        this->libContext = NULL;
    }
    if (this->libDevice) {
        delete this->libDevice;
        this->libDevice = NULL;
    }
#ifdef GSPAR_DEBUG
    std::cout << "[GSPar Device " << this << "] Destructed successfully";
#endif
}
// Create the default execution flow on demand under a mutex.
ExecutionFlow* Device::getDefaultExecutionFlow() {
    std::lock_guard<std::mutex> lock(this->defaultExecutionFlowMutex);
    if (!this->defaultExecutionFlow) {
        this->defaultExecutionFlow = new ExecutionFlow(this);
    }
    return this->defaultExecutionFlow;
}
// Retain the primary context on demand and make it current on the host thread.
hipCtx_t Device::getContext() {
    // Retain the primary context only once for this device object.
    if (!this->libContext) {
        std::lock_guard<std::mutex> lock(this->libContextMutex);
        if (!this->libContext) {
            hipCtx_t context;
            throwExceptionIfFailed( hipDevicePrimaryCtxRetain(&context, *this->libDevice) );
            this->setContext(context);
        }
    }
    // Make the retained context current for the calling host thread.
    throwExceptionIfFailed( hipCtxSetCurrent(this->libContext) );
    return this->libContext;
}
// Start the default execution flow and return its HIP stream.
hipStream_t Device::startDefaultExecutionFlow() {
    return this->getDefaultExecutionFlow()->start();
}
// Activate the device context and return the backend device identifier.
unsigned int Device::getDeviceId() {
    this->getContext();
    return this->deviceId;
}
// Retrieve the device name using a dynamically allocated character buffer.
const std::string Device::getName() {
    this->getContext();
    int default_size = 256;
    char* name = new char[default_size];
    throwExceptionIfFailed( hipDeviceGetName(name, default_size, *this->getBaseDeviceObject()) );
    while (default_size <= 16384 && std::string(name).length() > (size_t)default_size) {
        default_size *= 2;
        delete[] name;
        name = new char[default_size];
        throwExceptionIfFailed( hipDeviceGetName(name, default_size, *this->getBaseDeviceObject()) );
    }
    std::string res(name);
    delete[] name;
    return res;
}
// Retrieve the number of compute units reported by HIP.
unsigned int Device::getComputeUnitsCount() {
    this->getContext();
    return this->queryInfoNumeric(hipDeviceAttributeMultiprocessorCount);
}
// Retrieve the hardware execution group size reported by HIP.
unsigned int Device::getWarpSize() {
    this->getContext();
    return this->queryInfoNumeric(hipDeviceAttributeWarpSize);
}
// Retrieve the device limit on the number of threads per block.
unsigned int Device::getMaxThreadsPerBlock() {
    this->getContext();
    return this->queryInfoNumeric(hipDeviceAttributeMaxThreadsPerBlock);
}
// Retrieve the total global memory capacity in bytes.
unsigned long Device::getGlobalMemorySizeBytes() {
    this->getContext();
    size_t bytes = 0;
    throwExceptionIfFailed( hipDeviceTotalMem(&bytes, *this->getBaseDeviceObject()) );
    return static_cast<unsigned long>(bytes);
}
// Retrieve the shared memory capacity per thread block in bytes.
unsigned long Device::getLocalMemorySizeBytes() {
    this->getContext();
    return this->queryInfoNumeric(hipDeviceAttributeMaxSharedMemoryPerBlock);
}
// Retrieve the shared memory capacity per compute unit in bytes.
unsigned long Device::getSharedMemoryPerComputeUnitSizeBytes() {
    this->getContext();
    return this->queryInfoNumeric(hipDeviceAttributeMaxSharedMemoryPerMultiprocessor);
}
// Retrieve the device clock rate and convert it from kHz to MHz.
unsigned int Device::getClockRateMHz() {
    this->getContext();
    return (this->queryInfoNumeric(hipDeviceAttributeClockRate) / 1000);
}
// Check whether HIP reports the GPU as an integrated device.
bool Device::isIntegratedMainMemory() {
    this->getContext();
    return this->queryInfoNumeric(hipDeviceAttributeIntegrated);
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
// Activate the device context and create a runtime-compiled kernel.
Kernel* Device::prepareKernel(const std::string kernel_source, const std::string kernel_name) {
    this->getContext();
    return new Kernel(this, kernel_source, kernel_name);
}
// Compile a program once and create kernel objects sharing its program and module.
std::vector<Kernel*> Device::prepareKernels(const std::string kernelSource, const std::vector<std::string> kernelNames) {
    this->getContext();
    std::string programName = "program_" + kernelNames.front();
    // Reuse the same compiled program and module for all requested kernels.
    auto programAndModule = this->compileHipProgramAndLoadModule(kernelSource, programName);
    hiprtcProgram hipProgram = std::get<0>(programAndModule);
    hipModule_t hipModule = std::get<1>(programAndModule);

    std::vector<Kernel*> kernels;
    for (auto name : kernelNames) {
        kernels.push_back(new Kernel(this, hipProgram, hipModule, name));
    }
    return kernels;
}
// Retrieve a numeric device attribute, optionally using the protected cache.
const int Device::queryInfoNumeric(hipDeviceAttribute_t paramName, bool cacheable) {
    if (cacheable) {
        std::lock_guard<std::mutex> lock(this->attributeCacheMutex);
        auto it = this->attributeCache.find(paramName);
        if (it != this->attributeCache.end()) {
            return it->second;
        }
    }

    int pi = 0;
    throwExceptionIfFailed( hipDeviceGetAttribute(&pi, paramName, *this->getBaseDeviceObject()) );
    if (cacheable) {
        std::lock_guard<std::mutex> lock(this->attributeCacheMutex);
        this->attributeCache[paramName] = pi;
    }
    return pi;
}
// Compile the complete kernel source with HIPRTC and load the resulting module.
std::tuple<hiprtcProgram, hipModule_t>
Device::compileHipProgramAndLoadModule(std::string source, const std::string programName) {
#ifdef GSPAR_DEBUG
    std::stringstream ss;
    ss << "[GSPar Device " << this << "] Kernel received to compile: [" << programName << "] = \n"
       << source << std::endl;
    std::cout << ss.str();
    ss.str("");
#endif

    // Prepare the complete kernel source, including any required atomic polyfill.
    std::string completeKernelSource;

    int computeCapabilityMajor = this->queryInfoNumeric(hipDeviceAttributeComputeCapabilityMajor);
    // Provide double-precision atomic addition for compute capabilities below 6.0.
    if (computeCapabilityMajor > 0 && computeCapabilityMajor < 6) {
        completeKernelSource.append(KernelGenerator::ATOMIC_ADD_POLYFILL);
    }

    // Prepend the standard device functions and translate the macro keywords.
    completeKernelSource.append(Instance::getInstance()->getKernelGenerator()->generateStdFunctions());
    completeKernelSource.append(Instance::getInstance()->getKernelGenerator()->replaceMacroKeywords(source));

#ifdef GSPAR_DEBUG
    ss << "[GSPar Device " << this << "] Complete kernel for compilation: [" << programName << "] = \n"
       << completeKernelSource << std::endl;
    std::cout << ss.str();
    ss.str("");
#endif

    hiprtcProgram hipProgram = nullptr;
    hipModule_t hipModule = nullptr;

    // Create the HIPRTC program from the complete source.
    throwCompilationExceptionIfFailed(
        hiprtcCreateProgram(&hipProgram, completeKernelSource.c_str(), programName.c_str(), 0, NULL, NULL),
        hipProgram
    );

    // Prepare the HIPRTC compilation options.
    std::vector<std::string> optStorage;
    std::vector<const char*> options;

    // Specify the C++ standard for runtime compilation.
    optStorage.push_back("--std=c++17");

    // Map the portable GSParLib qualifiers to HIP-specific definitions.
    optStorage.push_back("-DGSPAR_DEVICE_KERNEL=" + KernelGenerator::KERNEL_PREFIX);
    optStorage.push_back("-DGSPAR_DEVICE_GLOBAL_MEMORY=" + KernelGenerator::GLOBAL_MEMORY_PREFIX);
    optStorage.push_back("-DGSPAR_DEVICE_SHARED_MEMORY=" + KernelGenerator::SHARED_MEMORY_PREFIX);
    optStorage.push_back("-DGSPAR_DEVICE_CONSTANT=" + KernelGenerator::CONSTANT_PREFIX);
    optStorage.push_back("-DGSPAR_DEVICE_FUNCTION=" + KernelGenerator::DEVICE_FUNCTION_PREFIX);

    // Rebuild the option pointers after modifying their backing strings.
    auto rebuildOptions = [&]() {
        options.clear();
        options.reserve(optStorage.size());
        for (auto &s : optStorage) {
            options.push_back(s.c_str());
        }
    };

    // Compile using native, default, and fallback architecture options.
    hiprtcResult rc = HIPRTC_SUCCESS;

    // Retrieve the compute capability of the selected NVIDIA GPU.
    int maj = 0, min = 0;
    (void) hipDeviceGetAttribute(&maj, hipDeviceAttributeComputeCapabilityMajor, *this->getBaseDeviceObject());
    (void) hipDeviceGetAttribute(&min, hipDeviceAttributeComputeCapabilityMinor, *this->getBaseDeviceObject());

#ifdef GSPAR_DEBUG
    ss << "[GSPar Device " << this << "] NVIDIA compute capability detected: "
       << maj << "." << min << std::endl;
    std::cout << ss.str();
    ss.str("");
#endif

    std::string nativeArchOpt;
    std::string chosenMode = "default (no explicit arch)";

    if (maj > 0) {
        nativeArchOpt = std::string("--gpu-architecture=compute_") + std::to_string(maj) + std::to_string(min);
        optStorage.push_back(nativeArchOpt);

#ifdef GSPAR_DEBUG
        ss << "[GSPar Device " << this << "] HIPRTC: trying NATIVE arch: " << nativeArchOpt << std::endl;
        std::cout << ss.str();
        ss.str("");
#endif

        chosenMode = "native";
    }

    // Attempt compilation using the native architecture when available.
    rebuildOptions();
    rc = hiprtcCompileProgram(hipProgram, (int)options.size(), options.data());

    // Retry compilation without an explicit architecture if the first attempt fails.
    if (rc != HIPRTC_SUCCESS) {
        if (!nativeArchOpt.empty()) {
            // Remove the native architecture option.
            optStorage.pop_back();
        }

#ifdef GSPAR_DEBUG
        ss << "[GSPar Device " << this << "] HIPRTC: native arch compile failed; trying DEFAULT (no explicit arch)"
           << std::endl;
        std::cout << ss.str();
        ss.str("");
#endif

        chosenMode = "default (no explicit arch)";
        rebuildOptions();
        rc = hiprtcCompileProgram(hipProgram, (int)options.size(), options.data());
    }

    // Retry compilation using compute_60 as a conservative fallback.
    if (rc != HIPRTC_SUCCESS) {
        optStorage.push_back("--gpu-architecture=compute_60");

#ifdef GSPAR_DEBUG
        ss << "[GSPar Device " << this << "] HIPRTC: default compile failed; trying FALLBACK arch: "
           << "--gpu-architecture=compute_60" << std::endl;
        std::cout << ss.str();
        ss.str("");
#endif

        chosenMode = "fallback (compute_60)";
        rebuildOptions();
        rc = hiprtcCompileProgram(hipProgram, (int)options.size(), options.data());
    }

#ifdef GSPAR_DEBUG
    if (rc == HIPRTC_SUCCESS) {
        ss << "[GSPar Device " << this << "] HIPRTC: compilation succeeded using mode: " << chosenMode << std::endl;
        std::cout << ss.str();
        ss.str("");
    }
#endif

    // Report compilation failure with the HIPRTC program log.
    throwCompilationExceptionIfFailed(rc, hipProgram);

#ifdef GSPAR_DEBUG
    ss << "[GSPar Device " << this << "] Compiled kernel with " << options.size() << " options: ";
    for (auto* o : options) ss << o << " ";
    ss << std::endl;
    std::cout << ss.str();
    ss.str("");
#endif

    // Retrieve the compiled device code from HIPRTC.
    size_t codeSize = 0;
    throwCompilationExceptionIfFailed(hiprtcGetCodeSize(hipProgram, &codeSize), hipProgram);

    char* code = new char[codeSize];
    throwCompilationExceptionIfFailed(hiprtcGetCode(hipProgram, code), hipProgram);

    // Load the compiled code as a HIP module.
    throwExceptionIfFailed( hipModuleLoadDataEx(&hipModule, code, 0, nullptr, nullptr) );

    delete[] code;

    return std::make_tuple(hipProgram, hipModule);
}

// --------------------------------------------------------------------
// Kernel management and execution.
// Manage runtime-compiled kernels, register parameters, configure launch
// dimensions, and submit asynchronous execution through HIP streams.
// --------------------------------------------------------------------

// Retrieve the named kernel function from the loaded HIP module.
void Kernel::loadHipFunction(const std::string kernelName) {
    throwExceptionIfFailed( hipModuleGetFunction(&this->hipFunction, this->hipModule, kernelName.c_str()) );
}
Kernel::Kernel() : BaseKernel() { }
// Compile the supplied source and retrieve the requested kernel function.
Kernel::Kernel(Device* device, const std::string kernelSource, const std::string kernelName) : BaseKernel(device, kernelSource, kernelName) {
    std::string programName = "program_" + kernelName;

    auto programAndModule = this->device->compileHipProgramAndLoadModule(kernelSource, programName);
    this->hipProgram = std::get<0>(programAndModule);
    this->hipModule  = std::get<1>(programAndModule);

    this->isPrecompiled = false; // The kernel owns the HIPRTC program.

    this->loadHipFunction(kernelName);

    #ifdef GSPAR_DEBUG
        std::stringstream ss;
        int deviceRegsPerBlock = this->device->queryInfoNumeric(hipDeviceAttributeMaxRegistersPerBlock);
        int funcNumRegs = this->queryInfoNumeric(HIP_FUNC_ATTRIBUTE_NUM_REGS);
        funcNumRegs = (int)(funcNumRegs * 1.15); // Include a 15% register usage margin.
        ss << "[GSPar Kernel " << this << "] " << this->kernelName << " Device Num regs is " << deviceRegsPerBlock << ", Func Num regs is " << funcNumRegs << "." << std::endl;
        std::cout << ss.str();
        ss.str("");
    #endif  
}
// Create a kernel using an existing HIPRTC program and loaded module.
Kernel::Kernel(Device* device, hiprtcProgram hipProgram, hipModule_t hipModule, const std::string kernelName) : BaseKernel(device) {
    this->hipProgram = hipProgram;
    this->isPrecompiled = true; // The kernel shares the HIPRTC program.
    this->hipModule = hipModule;
    this->loadHipFunction(kernelName);
}
// Wait for pending execution and destroy the HIPRTC program if owned.
Kernel::~Kernel() {
#ifdef GSPAR_DEBUG
    std::stringstream ss;
    ss << "[GSPar Kernel " << this << "] Destructing..." << std::endl;
    std::cout << ss.str();
    ss.str("");
#endif
    if (this->isRunningAsync()) {
        this->waitAsync();
    }
    if (!this->isPrecompiled && this->hipProgram) {
        hiprtcDestroyProgram(&this->hipProgram);
    }
}
// Copy the kernel state and share the compiled program with another kernel object.
void Kernel::cloneInto(BaseKernelBase* baseOther) {
    BaseKernel::cloneInto(baseOther);
    Kernel* other = static_cast<Kernel*>(baseOther);
    other->hipProgram  = this->hipProgram;
    other->hipModule   = this->hipModule;
    other->hipFunction = this->hipFunction;
    other->kernelParams = this->kernelParams;
    this->isPrecompiled = true; // The HIPRTC program is now shared.
    other->isPrecompiled = true;
    other->attributeCache = this->attributeCache;
}
// Register a device memory object as a kernel parameter.
int Kernel::setParameter(MemoryObject* memoryObject) {
    GSParHipDevicePtr* hipObject = memoryObject->getBaseMemoryObject();
    this->kernelParams.push_back(hipObject);
    return ++this->parameterCount;
}
// Register a chunked device memory object as a kernel parameter.
int Kernel::setParameter(ChunkedMemoryObject* chunkedMemoryObject) {
    GSParHipDevicePtr* hipObject = chunkedMemoryObject->getBaseMemoryObject();
    this->kernelParams.push_back(hipObject);
    return ++this->parameterCount;
}
// Register a value parameter, copying small values into a separate buffer.
int Kernel::setParameter(size_t parm_size, void* parm) {
    void *parmPtr = parm;
    // Copy small parameters so their values are stored separately from the caller.
    if (parm_size <= sizeof(unsigned long long)) {
        parmPtr = new unsigned char[parm_size];
        memcpy(parmPtr, parm, parm_size);
    }
    this->kernelParams.push_back(parmPtr);
    return ++this->parameterCount;
}
// Forward a constant value parameter to the common registration method.
int Kernel::setParameter(size_t parm_size, const void* parm) {
    return this->setParameter(parm_size, const_cast<void*>(parm));
}
// Clear the registered kernel parameters and reset the base parameter state.
void Kernel::clearParameters() {
    BaseKernel::clearParameters();
    this->kernelParams.clear();
}
// Determine launch dimensions using the device limits and kernel register usage.
GSPar::Driver::Dimensions Kernel::getNumBlocksAndThreadsFor(Dimensions dims) {
    #ifdef GSPAR_DEBUG
        std::stringstream ss;
        ss.str("");
    #endif

    unsigned int deviceMaxThreadsPerBlock = this->device->getMaxThreadsPerBlock();

    // Estimate the maximum number of threads per block based on register usage.
    int deviceRegsPerBlock = this->device->queryInfoNumeric(hipDeviceAttributeMaxRegistersPerBlock);
    int funcNumRegs = this->queryInfoNumeric(HIP_FUNC_ATTRIBUTE_NUM_REGS);
    funcNumRegs = (int)(funcNumRegs * 1.15); // Include a 15% register usage margin.

    unsigned int regsMaxThreadsPerBlock = (unsigned int)((double)deviceRegsPerBlock / (double)funcNumRegs);

    // Use the more restrictive of the register-based limit and the device limit.
    unsigned int actualMaxThreadsPerBlock = deviceMaxThreadsPerBlock;
    if (regsMaxThreadsPerBlock < deviceMaxThreadsPerBlock) {
        actualMaxThreadsPerBlock = regsMaxThreadsPerBlock;
    }

    #ifdef GSPAR_DEBUG
        ss << "[GSPar Kernel " << this << "] " << this->kernelName << " Device Num regs is " << deviceRegsPerBlock << ", Func Num regs is " << funcNumRegs << ", so max threads per block is " << regsMaxThreadsPerBlock;
        ss << ". Max threads per block of device is " << deviceMaxThreadsPerBlock << ", but actual max threads is " << actualMaxThreadsPerBlock << std::endl;
        std::cout << ss.str();
        ss.str("");
    #endif

    // Retrieve the hardware limit for each block dimension.
    size_t maxThreadsDimension[SUPPORTED_DIMS] = {
        (size_t)this->device->queryInfoNumeric(hipDeviceAttributeMaxBlockDimX),
        (size_t)this->device->queryInfoNumeric(hipDeviceAttributeMaxBlockDimY),
        (size_t)this->device->queryInfoNumeric(hipDeviceAttributeMaxBlockDimZ),
    };

    return this->getNumBlocksAndThreads(dims, actualMaxThreadsPerBlock, maxThreadsDimension);
}
// Configure and launch the kernel asynchronously in a HIP stream.
void Kernel::runAsync(Dimensions dims, ExecutionFlow* executionFlow) {

    #ifdef GSPAR_DEBUG
        std::stringstream ss;
        ss << "[GSPar Kernel " << this << "] Running kernel async with " << this->kernelParams.size() << " parameters for " << dims.toString() << " in flow " << executionFlow << std::endl;
        std::cout << ss.str();
        ss.str("");
    #endif

    hipStream_t hipStream = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);

    if (!dims.x) {
        throw Exception("The first dimension is required to run a kernel");
    }

    // Calculate the grid and block dimensions for the requested workload.
    Dimensions blocksAndThreads = this->getNumBlocksAndThreadsFor(dims);

    unsigned int numBlocks[SUPPORTED_DIMS] = {
        (unsigned int)blocksAndThreads.x.min,
        (unsigned int)blocksAndThreads.y.min,
        (unsigned int)blocksAndThreads.z.min
    };
    unsigned int numThreads[SUPPORTED_DIMS] = {
        (unsigned int)blocksAndThreads.x.max,
        (unsigned int)blocksAndThreads.y.max,
        (unsigned int)blocksAndThreads.z.max
    };

    #ifdef GSPAR_DEBUG
        ss << "[GSPar Kernel " << this << "] Starting kernel with " << this->kernelParams.size() << " parameters" << std::endl;
        ss << "[GSPar Kernel " << this << "] Shall start " << dims.toString() << " threads: ";
        ss << "starting (" << numThreads[0] << "," << numThreads[1] << "," << numThreads[2] << ") threads ";
        ss << "in (" << numBlocks[0] << "," << numBlocks[1] << "," << numBlocks[2] << ") blocks ";
        ss << "using " << this->sharedMemoryBytes << " bytes of shared memory in execution flow " << executionFlow << " (hipStream " << hipStream << ")" << std::endl;
        std::cout << ss.str();
        ss.str("");
    #endif

    // Submit the kernel with its registered parameters and dynamic shared memory size.
    throwExceptionIfFailed( hipModuleLaunchKernel(this->hipFunction,
        numBlocks[0], numBlocks[1], numBlocks[2],
        numThreads[0], numThreads[1], numThreads[2],
        this->sharedMemoryBytes, hipStream, this->kernelParams.data(), NULL) );

    this->setBaseAsyncObject(hipStream);
    // Record that the kernel has been submitted for asynchronous execution.
    this->runningAsync = true;
}
// Retrieve a numeric kernel attribute, optionally using the cache.
const int Kernel::queryInfoNumeric(hipFunction_attribute paramName, bool cacheable) {
    if (cacheable) {
        auto it = this->attributeCache.find(paramName);
        if (it != this->attributeCache.end()) {
            return it->second;
        }
    }

    int pi = 0;
    throwExceptionIfFailed( hipFuncGetAttribute(&pi, paramName, this->hipFunction) );
    if (cacheable) {
        this->attributeCache[paramName] = pi;
    }
    return pi;
}

// --------------------------------------------------------------------
// Memory allocation and transfers.
// Represent a device memory allocation and its associated host memory,
// supporting synchronous and asynchronous data transfers.
// --------------------------------------------------------------------

// Activate the device context and allocate the requested memory region.
void MemoryObject::allocDeviceMemory() {
    this->device->getContext(); // Activate the HIP context of the associated device.

    this->devicePtr = new GSParHipDevicePtr;
    throwExceptionIfFailed( hipMalloc(this->devicePtr, size) );
}
MemoryObject::MemoryObject(Device* device, size_t size, void* hostPtr, bool readOnly, bool writeOnly) : BaseMemoryObject(device, size, hostPtr, readOnly, writeOnly) {
    this->allocDeviceMemory();
}
MemoryObject::MemoryObject(Device* device, size_t size, const void* hostPtr) : BaseMemoryObject(device, size, hostPtr) {
    this->allocDeviceMemory();
}
// Release device memory and unregister pinned host memory if necessary.
MemoryObject::~MemoryObject() {
    if (this->devicePtr) {
        hipFree(*(this->devicePtr));
        this->devicePtr = NULL;
    }
    if (this->isPinnedHostMemory()) {
        hipHostUnregister(this->hostPtr);
    }
}
// Register the associated host memory with HIP for pinned memory access.
void MemoryObject::pinHostMemory() {
    if (!this->isPinnedHostMemory()) {
        hipError_t result = hipHostRegister(this->hostPtr, this->size, 0);
        if (result != hipErrorHostMemoryAlreadyRegistered) {
            throwExceptionIfFailed(result);
        }
    }
    BaseMemoryObject::pinHostMemory();
}
// Transfer data from host memory to device memory synchronously.
void MemoryObject::copyIn() {
    throwExceptionIfFailed(
        hipMemcpy(*(this->devicePtr), this->hostPtr, this->size, hipMemcpyHostToDevice)
    );
}
// Transfer data from device memory to host memory synchronously.
void MemoryObject::copyOut() {
    throwExceptionIfFailed(
        hipMemcpy(this->hostPtr, *(this->devicePtr), this->size, hipMemcpyDeviceToHost)
    );
}
// Enqueue a host-to-device transfer and record its associated stream.
void MemoryObject::copyInAsync(ExecutionFlow* executionFlow) {
    hipStream_t hipStream = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);
    throwExceptionIfFailed(
        hipMemcpyAsync(*(this->devicePtr), this->hostPtr, this->size,
                       hipMemcpyHostToDevice, hipStream)
    );
    this->setBaseAsyncObject(hipStream);
}
// Enqueue a device-to-host transfer and record its associated stream.
void MemoryObject::copyOutAsync(ExecutionFlow* executionFlow) {
    hipStream_t hipStream = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);
    throwExceptionIfFailed(
        hipMemcpyAsync(this->hostPtr, *(this->devicePtr), this->size,
                       hipMemcpyDeviceToHost, hipStream)
    );
    this->setBaseAsyncObject(hipStream);
}

// --------------------------------------------------------------------
// Chunked memory allocation and transfers.
// Represent multiple host memory chunks in one device allocation and
// support transfers of individual chunks or the entire allocation.
// --------------------------------------------------------------------

// Allocate a contiguous device memory region for all chunks.
void ChunkedMemoryObject::allocDeviceMemory() {
    this->device->getContext();
    this->devicePtr = new GSParHipDevicePtr;
    throwExceptionIfFailed( hipMalloc(this->devicePtr, this->getChunkSize() * this->chunks) );
}
ChunkedMemoryObject::ChunkedMemoryObject(Device* device, unsigned int chunks, size_t chunkSize, void** hostPointers, bool readOnly, bool writeOnly) :
        BaseChunkedMemoryObject(device, chunks, chunkSize, hostPointers, readOnly, writeOnly) {
    this->allocDeviceMemory();
}
ChunkedMemoryObject::ChunkedMemoryObject(Device* device, unsigned int chunks, size_t chunkSize, const void** hostPointers) :
        BaseChunkedMemoryObject(device, chunks, chunkSize, hostPointers) {
    this->allocDeviceMemory();
}
ChunkedMemoryObject::~ChunkedMemoryObject() { }
void ChunkedMemoryObject::pinHostMemory() {
    // TODO: Implement pinned host memory for chunked memory objects.
}
// Transfer all host chunks to their corresponding device memory regions.
void ChunkedMemoryObject::copyIn() {
    for (unsigned int chunk = 0; chunk < this->chunks; chunk++) {
        this->copyIn(chunk);
    }
}
// Transfer all device memory chunks to their corresponding host regions.
void ChunkedMemoryObject::copyOut() {
    for (unsigned int chunk = 0; chunk < this->chunks; chunk++) {
        this->copyOut(chunk);
    }
}
// Enqueue host-to-device transfers for all chunks in the same stream.
void ChunkedMemoryObject::copyInAsync(ExecutionFlow* executionFlow) {
    hipStream_t hipStream = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);

    // Use a byte-addressable pointer to locate individual chunks.
    char* base = static_cast<char*>(*this->devicePtr);
    for (unsigned int chunk = 0; chunk < this->chunks; chunk++) {
        void* dst = static_cast<void*>(base + chunk * this->getChunkSize());
        throwExceptionIfFailed(
            hipMemcpyAsync(dst, this->hostPointers[chunk],
                           this->getChunkSize(),
                           hipMemcpyHostToDevice,
                           hipStream)
        );
    }
    this->setBaseAsyncObject(hipStream);
}
// Enqueue device-to-host transfers for all chunks in the same stream.
void ChunkedMemoryObject::copyOutAsync(ExecutionFlow* executionFlow) {
    hipStream_t hipStream = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);

    // Use a byte-addressable pointer to locate individual chunks.
    char* base = static_cast<char*>(*this->devicePtr);
    for (unsigned int chunk = 0; chunk < this->chunks; chunk++) {
        void* src = static_cast<void*>(base + chunk * this->getChunkSize());
        throwExceptionIfFailed(
            hipMemcpyAsync(this->hostPointers[chunk], src,
                           this->getChunkSize(),
                           hipMemcpyDeviceToHost,
                           hipStream)
        );
    }
    this->setBaseAsyncObject(hipStream);
}
// Transfer a selected host chunk to its corresponding device memory region.
void ChunkedMemoryObject::copyIn(unsigned int chunk) {
    // Use a byte-addressable pointer to locate individual chunks.
    char* base = static_cast<char*>(*this->devicePtr);
    void* dst = static_cast<void*>(base + chunk * this->getChunkSize());
    throwExceptionIfFailed(
        hipMemcpy(dst, this->hostPointers[chunk],
                  this->getChunkSize(),
                  hipMemcpyHostToDevice)
    );
}
// Transfer a selected device chunk to its corresponding host memory region.
void ChunkedMemoryObject::copyOut(unsigned int chunk) {
    // Use a byte-addressable pointer to locate individual chunks.
    char* base = static_cast<char*>(*this->devicePtr);
    void* src = static_cast<void*>(base + chunk * this->getChunkSize());
    throwExceptionIfFailed(
        hipMemcpy(this->hostPointers[chunk], src,
                  this->getChunkSize(),
                  hipMemcpyDeviceToHost)
    );
}
// Enqueue a host-to-device transfer for a selected chunk.
void ChunkedMemoryObject::copyInAsync(unsigned int chunk, ExecutionFlow* executionFlow) {
    hipStream_t hipStream = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);
    // Use a byte-addressable pointer to locate individual chunks.
    char* base = static_cast<char*>(*this->devicePtr);
    void* dst = static_cast<void*>(base + chunk * this->getChunkSize());
    throwExceptionIfFailed(
        hipMemcpyAsync(dst, this->hostPointers[chunk],
                       this->getChunkSize(),
                       hipMemcpyHostToDevice,
                       hipStream)
    );
    this->setBaseAsyncObject(hipStream);
}
// Enqueue a device-to-host transfer for a selected chunk.
void ChunkedMemoryObject::copyOutAsync(unsigned int chunk, ExecutionFlow* executionFlow) {
    hipStream_t hipStream = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);
    // Use a byte-addressable pointer to locate individual chunks.
    char* base = static_cast<char*>(*this->devicePtr);
    void* src = static_cast<void*>(base + chunk * this->getChunkSize());
    throwExceptionIfFailed(
        hipMemcpyAsync(this->hostPointers[chunk], src,
                       this->getChunkSize(),
                       hipMemcpyDeviceToHost,
                       hipStream)
    );
    this->setBaseAsyncObject(hipStream);
}

// --------------------------------------------------------------------
// Stream elements.
// Combine execution flow and asynchronous execution support for a
// stream element associated with a device.
// --------------------------------------------------------------------

// Start the execution flow associated with the stream element.
StreamElement::StreamElement(Device* device) : BaseStreamElement(device) {
    this->start();
}

StreamElement::~StreamElement() { }

// --------------------------------------------------------------------
// Kernel source generation.
// Generate the HIP device functions, qualifiers, and parameter code
// required by the shared Pattern API.
// --------------------------------------------------------------------

const std::string KernelGenerator::KERNEL_PREFIX = "extern \"C\" __global__";
const std::string KernelGenerator::GLOBAL_MEMORY_PREFIX = "";
const std::string KernelGenerator::SHARED_MEMORY_PREFIX = "extern __shared__";
const std::string KernelGenerator::CONSTANT_PREFIX = "const";
const std::string KernelGenerator::DEVICE_FUNCTION_PREFIX = "__device__";
// Provide double-precision atomic addition using compare-and-swap for older NVIDIA GPUs.
const std::string KernelGenerator::ATOMIC_ADD_POLYFILL = ""
    "__device__ double atomicAdd(double* address, double val){ \n"
    "    unsigned long long int* address_as_ull = (unsigned long long int*)address; \n"
    "    unsigned long long int old = *address_as_ull, assumed; \n"
    "    do { \n"
    "        assumed = old; \n"
    "        old = atomicCAS(address_as_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed))); \n"
    "    } while (assumed != old); \n"
    "    return __longlong_as_double(old); \n"
    "} \n";

// Return the qualifier and return type used for generated kernel declarations.
const std::string KernelGenerator::getKernelPrefix() {
    return KernelGenerator::KERNEL_PREFIX + " void";
}
// TODO: Test all atomic operations.
// Generate portable device-side functions for use in HIP kernels.
std::string KernelGenerator::generateStdFunctions() {
    Dimensions dims({1, 1, 1});

    // Generate the standard device functions for thread and block indexing.
    std::string builtins;
    {
        std::string gspar_get_gid = "__device__ size_t gspar_get_global_id(unsigned int dimension) {\n";
        std::string gspar_get_tid = "__device__ size_t gspar_get_thread_id(unsigned int dimension) {\n";
        std::string gspar_get_bid = "__device__ size_t gspar_get_block_id(unsigned int dimension) {\n";
        std::string gspar_get_bsize = "__device__ size_t gspar_get_block_size(unsigned int dimension) {\n";
        std::string gspar_get_gridsize = "__device__ size_t gspar_get_grid_size(unsigned int dimension) {\n";

        for (int d = 0; d < dims.getCount(); d++) {
            std::string dimName = dims.getName(d);
            gspar_get_gid += "   if (dimension == " + std::to_string(d) + ") return blockIdx." + dimName +
                             " * blockDim." + dimName + " + threadIdx." + dimName + ";\n";
            gspar_get_tid += "   if (dimension == " + std::to_string(d) + ") return threadIdx." + dimName + ";\n";
            gspar_get_bid += "   if (dimension == " + std::to_string(d) + ") return blockIdx." + dimName + ";\n";
            gspar_get_bsize += "   if (dimension == " + std::to_string(d) + ") return blockDim." + dimName + ";\n";
            gspar_get_gridsize += "   if (dimension == " + std::to_string(d) + ") return gridDim." + dimName + ";\n";
        }

        gspar_get_gid += "   return 0; }\n";
        gspar_get_tid += "   return 0; }\n";
        gspar_get_bid += "   return 0; }\n";
        gspar_get_bsize += "   return 0; }\n";
        gspar_get_gridsize += "   return 0; }\n";

        builtins = gspar_get_gid + gspar_get_tid + gspar_get_bid + gspar_get_bsize + gspar_get_gridsize;
    }

    // Append the standard synchronization and atomic device functions.
    return builtins + R"GS(
    
extern "C" __device__ void gspar_synchronize_local_threads() { __syncthreads(); }

// ------------------------------------------------------------------
// Atomic helpers (bit-cast for CAS loops)
// ------------------------------------------------------------------
__device__ __forceinline__ unsigned int gspar_bitcast_u32(float x) {
    union { float f; unsigned int u; } tmp; tmp.f = x; return tmp.u;
}
__device__ __forceinline__ float gspar_bitcast_f32(unsigned int x) {
    union { unsigned int u; float f; } tmp; tmp.u = x; return tmp.f;
}
__device__ __forceinline__ unsigned long long gspar_bitcast_u64(double x) {
    union { double d; unsigned long long u; } tmp; tmp.d = x; return tmp.u;
}
__device__ __forceinline__ double gspar_bitcast_f64(unsigned long long x) {
    union { unsigned long long u; double d; } tmp; tmp.u = x; return tmp.d;
}
__device__ __forceinline__ unsigned long long gspar_bitcast_u64_ll(long long x) {
    union { long long s; unsigned long long u; } tmp; tmp.s = x; return tmp.u;
}
__device__ __forceinline__ long long gspar_bitcast_ll_u64(unsigned long long x) {
    union { unsigned long long u; long long s; } tmp; tmp.u = x; return tmp.s;
}

// ------------------------------------------------------------------
// gspar_atomic_add (type-dispatched by overload)
// ------------------------------------------------------------------
__device__ __forceinline__ int gspar_atomic_add(int* address, int val) { return atomicAdd(address, val); }
__device__ __forceinline__ unsigned int gspar_atomic_add(unsigned int* address, unsigned int val) { return atomicAdd(address, val); }
__device__ __forceinline__ unsigned long long gspar_atomic_add(unsigned long long* address, unsigned long long val) { return atomicAdd(address, val); }
__device__ __forceinline__ float gspar_atomic_add(float* address, float val) { return atomicAdd(address, val); }
__device__ __forceinline__ double gspar_atomic_add(double* address, double val) { return atomicAdd(address, val); }

__device__ __forceinline__ long long gspar_atomic_add(long long* address, long long val) {
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        long long cur = gspar_bitcast_ll_u64(assumed);
        long long next = cur + val;
        old = atomicCAS(addr, assumed, gspar_bitcast_u64_ll(next));
    } while (assumed != old);
    return gspar_bitcast_ll_u64(old);
}

__device__ __forceinline__ unsigned long gspar_atomic_add(unsigned long* address, unsigned long val) {
#if __SIZEOF_LONG__ == 8
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        unsigned long long next = (unsigned long long)assumed + (unsigned long long)val;
        old = atomicCAS(addr, assumed, next);
    } while (assumed != old);
    return (unsigned long)old;
#else
    unsigned int* addr = (unsigned int*)address;
    unsigned int old = *addr, assumed;
    do {
        assumed = old;
        unsigned int next = assumed + (unsigned int)val;
        old = atomicCAS(addr, assumed, next);
    } while (assumed != old);
    return (unsigned long)old;
#endif
}

// ------------------------------------------------------------------
// gspar_atomic_sub
// ------------------------------------------------------------------
__device__ __forceinline__ int gspar_atomic_sub(int* address, int val) { return atomicSub(address, val); }
__device__ __forceinline__ unsigned int gspar_atomic_sub(unsigned int* address, unsigned int val) { return atomicSub(address, val); }
__device__ __forceinline__ float gspar_atomic_sub(float* address, float val) { return atomicAdd(address, -val); }
__device__ __forceinline__ double gspar_atomic_sub(double* address, double val) { return atomicAdd(address, -val); }

__device__ __forceinline__ unsigned long long gspar_atomic_sub(unsigned long long* address, unsigned long long val) {
    unsigned long long old = *address, assumed;
    do {
        assumed = old;
        unsigned long long next = assumed - val;
        old = atomicCAS(address, assumed, next);
    } while (assumed != old);
    return old;
}

__device__ __forceinline__ long long gspar_atomic_sub(long long* address, long long val) {
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        long long cur = gspar_bitcast_ll_u64(assumed);
        long long next = cur - val;
        old = atomicCAS(addr, assumed, gspar_bitcast_u64_ll(next));
    } while (assumed != old);
    return gspar_bitcast_ll_u64(old);
}

__device__ __forceinline__ unsigned long gspar_atomic_sub(unsigned long* address, unsigned long val) {
#if __SIZEOF_LONG__ == 8
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        unsigned long long next = assumed - (unsigned long long)val;
        old = atomicCAS(addr, assumed, next);
    } while (assumed != old);
    return (unsigned long)old;
#else
    unsigned int* addr = (unsigned int*)address;
    unsigned int old = *addr, assumed;
    do {
        assumed = old;
        unsigned int next = assumed - (unsigned int)val;
        old = atomicCAS(addr, assumed, next);
    } while (assumed != old);
    return (unsigned long)old;
#endif
}

// ------------------------------------------------------------------
// gspar_atomic_mul / gspar_atomic_div (CAS-loop emulation)
// NOTE: These return the old value (same convention as other gspar atomics).
// ------------------------------------------------------------------

// MUL
__device__ __forceinline__ int gspar_atomic_mul(int* address, int val) {
    int old = *address, assumed;
    do {
        assumed = old;
        old = atomicCAS(address, assumed, assumed * val);
    } while (assumed != old);
    return old;
}

__device__ __forceinline__ unsigned int gspar_atomic_mul(unsigned int* address, unsigned int val) {
    unsigned int old = *address, assumed;
    do {
        assumed = old;
        old = atomicCAS(address, assumed, assumed * val);
    } while (assumed != old);
    return old;
}

__device__ __forceinline__ unsigned long long gspar_atomic_mul(unsigned long long* address, unsigned long long val) {
    unsigned long long old = *address, assumed;
    do {
        assumed = old;
        old = atomicCAS(address, assumed, assumed * val);
    } while (assumed != old);
    return old;
}

__device__ __forceinline__ long long gspar_atomic_mul(long long* address, long long val) {
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        long long cur = gspar_bitcast_ll_u64(assumed);
        long long next = cur * val;
        old = atomicCAS(addr, assumed, gspar_bitcast_u64_ll(next));
    } while (assumed != old);
    return gspar_bitcast_ll_u64(old);
}

__device__ __forceinline__ float gspar_atomic_mul(float* address, float val) {
    unsigned int* addr = (unsigned int*)address;
    unsigned int old = *addr, assumed;
    do {
        assumed = old;
        float cur = gspar_bitcast_f32(assumed);
        float next = cur * val;
        old = atomicCAS(addr, assumed, gspar_bitcast_u32(next));
    } while (assumed != old);
    return gspar_bitcast_f32(old);
}

__device__ __forceinline__ double gspar_atomic_mul(double* address, double val) {
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        double cur = gspar_bitcast_f64(assumed);
        double next = cur * val;
        old = atomicCAS(addr, assumed, gspar_bitcast_u64(next));
    } while (assumed != old);
    return gspar_bitcast_f64(old);
}

__device__ __forceinline__ unsigned long gspar_atomic_mul(unsigned long* address, unsigned long val) {
#if __SIZEOF_LONG__ == 8
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        unsigned long long next = assumed * (unsigned long long)val;
        old = atomicCAS(addr, assumed, next);
    } while (assumed != old);
    return (unsigned long)old;
#else
    unsigned int* addr = (unsigned int*)address;
    unsigned int old = *addr, assumed;
    do {
        assumed = old;
        unsigned int next = assumed * (unsigned int)val;
        old = atomicCAS(addr, assumed, next);
    } while (assumed != old);
    return (unsigned long)old;
#endif
}

// DIV
// NOTE: division by 0 is user responsibility; behavior follows device semantics.
__device__ __forceinline__ int gspar_atomic_div(int* address, int val) {
    int old = *address, assumed;
    do {
        assumed = old;
        old = atomicCAS(address, assumed, assumed / val);
    } while (assumed != old);
    return old;
}

__device__ __forceinline__ unsigned int gspar_atomic_div(unsigned int* address, unsigned int val) {
    unsigned int old = *address, assumed;
    do {
        assumed = old;
        old = atomicCAS(address, assumed, assumed / val);
    } while (assumed != old);
    return old;
}

__device__ __forceinline__ unsigned long long gspar_atomic_div(unsigned long long* address, unsigned long long val) {
    unsigned long long old = *address, assumed;
    do {
        assumed = old;
        old = atomicCAS(address, assumed, assumed / val);
    } while (assumed != old);
    return old;
}

__device__ __forceinline__ long long gspar_atomic_div(long long* address, long long val) {
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        long long cur = gspar_bitcast_ll_u64(assumed);
        long long next = cur / val;
        old = atomicCAS(addr, assumed, gspar_bitcast_u64_ll(next));
    } while (assumed != old);
    return gspar_bitcast_ll_u64(old);
}

__device__ __forceinline__ float gspar_atomic_div(float* address, float val) {
    unsigned int* addr = (unsigned int*)address;
    unsigned int old = *addr, assumed;
    do {
        assumed = old;
        float cur = gspar_bitcast_f32(assumed);
        float next = cur / val;
        old = atomicCAS(addr, assumed, gspar_bitcast_u32(next));
    } while (assumed != old);
    return gspar_bitcast_f32(old);
}

__device__ __forceinline__ double gspar_atomic_div(double* address, double val) {
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        double cur = gspar_bitcast_f64(assumed);
        double next = cur / val;
        old = atomicCAS(addr, assumed, gspar_bitcast_u64(next));
    } while (assumed != old);
    return gspar_bitcast_f64(old);
}

__device__ __forceinline__ unsigned long gspar_atomic_div(unsigned long* address, unsigned long val) {
#if __SIZEOF_LONG__ == 8
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        unsigned long long next = assumed / (unsigned long long)val;
        old = atomicCAS(addr, assumed, next);
    } while (assumed != old);
    return (unsigned long)old;
#else
    unsigned int* addr = (unsigned int*)address;
    unsigned int old = *addr, assumed;
    do {
        assumed = old;
        unsigned int next = assumed / (unsigned int)val;
        old = atomicCAS(addr, assumed, next);
    } while (assumed != old);
    return (unsigned long)old;
#endif
}

// ------------------------------------------------------------------
// gspar_atomic_min
// ------------------------------------------------------------------
__device__ __forceinline__ int gspar_atomic_min(int* address, int val) { return atomicMin(address, val); }
__device__ __forceinline__ unsigned int gspar_atomic_min(unsigned int* address, unsigned int val) { return atomicMin(address, val); }
__device__ __forceinline__ unsigned long long gspar_atomic_min(unsigned long long* address, unsigned long long val) { return atomicMin(address, val); }

__device__ __forceinline__ long long gspar_atomic_min(long long* address, long long val) {
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        long long cur = gspar_bitcast_ll_u64(assumed);
        long long next = (val < cur) ? val : cur;
        old = atomicCAS(addr, assumed, gspar_bitcast_u64_ll(next));
    } while (assumed != old);
    return gspar_bitcast_ll_u64(old);
}

__device__ __forceinline__ float gspar_atomic_min(float* address, float val) {
    unsigned int* addr = (unsigned int*)address;
    unsigned int old = *addr, assumed;
    do {
        assumed = old;
        float cur = gspar_bitcast_f32(assumed);
        float next = (val < cur) ? val : cur;
        old = atomicCAS(addr, assumed, gspar_bitcast_u32(next));
    } while (assumed != old);
    return gspar_bitcast_f32(old);
}

__device__ __forceinline__ double gspar_atomic_min(double* address, double val) {
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        double cur = gspar_bitcast_f64(assumed);
        double next = (val < cur) ? val : cur;
        old = atomicCAS(addr, assumed, gspar_bitcast_u64(next));
    } while (assumed != old);
    return gspar_bitcast_f64(old);
}

__device__ __forceinline__ unsigned long gspar_atomic_min(unsigned long* address, unsigned long val) {
#if __SIZEOF_LONG__ == 8
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        unsigned long long next = ((unsigned long long)val < assumed) ? (unsigned long long)val : assumed;
        old = atomicCAS(addr, assumed, next);
    } while (assumed != old);
    return (unsigned long)old;
#else
    unsigned int* addr = (unsigned int*)address;
    unsigned int old = *addr, assumed;
    do {
        assumed = old;
        unsigned int v = (unsigned int)val;
        unsigned int next = (v < assumed) ? v : assumed;
        old = atomicCAS(addr, assumed, next);
    } while (assumed != old);
    return (unsigned long)old;
#endif
}

// ------------------------------------------------------------------
// gspar_atomic_max
// ------------------------------------------------------------------
__device__ __forceinline__ int gspar_atomic_max(int* address, int val) { return atomicMax(address, val); }
__device__ __forceinline__ unsigned int gspar_atomic_max(unsigned int* address, unsigned int val) { return atomicMax(address, val); }
__device__ __forceinline__ unsigned long long gspar_atomic_max(unsigned long long* address, unsigned long long val) { return atomicMax(address, val); }

__device__ __forceinline__ long long gspar_atomic_max(long long* address, long long val) {
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        long long cur = gspar_bitcast_ll_u64(assumed);
        long long next = (val > cur) ? val : cur;
        old = atomicCAS(addr, assumed, gspar_bitcast_u64_ll(next));
    } while (assumed != old);
    return gspar_bitcast_ll_u64(old);
}

__device__ __forceinline__ float gspar_atomic_max(float* address, float val) {
    unsigned int* addr = (unsigned int*)address;
    unsigned int old = *addr, assumed;
    do {
        assumed = old;
        float cur = gspar_bitcast_f32(assumed);
        float next = (val > cur) ? val : cur;
        old = atomicCAS(addr, assumed, gspar_bitcast_u32(next));
    } while (assumed != old);
    return gspar_bitcast_f32(old);
}

__device__ __forceinline__ double gspar_atomic_max(double* address, double val) {
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        double cur = gspar_bitcast_f64(assumed);
        double next = (val > cur) ? val : cur;
        old = atomicCAS(addr, assumed, gspar_bitcast_u64(next));
    } while (assumed != old);
    return gspar_bitcast_f64(old);
}

__device__ __forceinline__ unsigned long gspar_atomic_max(unsigned long* address, unsigned long val) {
#if __SIZEOF_LONG__ == 8
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        unsigned long long v = (unsigned long long)val;
        unsigned long long next = (v > assumed) ? v : assumed;
        old = atomicCAS(addr, assumed, next);
    } while (assumed != old);
    return (unsigned long)old;
#else
    unsigned int* addr = (unsigned int*)address;
    unsigned int old = *addr, assumed;
    do {
        assumed = old;
        unsigned int v = (unsigned int)val;
        unsigned int next = (v > assumed) ? v : assumed;
        old = atomicCAS(addr, assumed, next);
    } while (assumed != old);
    return (unsigned long)old;
#endif
}

// ------------------------------------------------------------------
// gspar_atomic_exch
// ------------------------------------------------------------------
__device__ __forceinline__ int gspar_atomic_exch(int* address, int val) { return atomicExch(address, val); }
__device__ __forceinline__ unsigned int gspar_atomic_exch(unsigned int* address, unsigned int val) { return atomicExch(address, val); }
__device__ __forceinline__ unsigned long long gspar_atomic_exch(unsigned long long* address, unsigned long long val) { return atomicExch(address, val); }
__device__ __forceinline__ float gspar_atomic_exch(float* address, float val) { return atomicExch(address, val); }

__device__ __forceinline__ double gspar_atomic_exch(double* address, double val) {
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    unsigned long long v = gspar_bitcast_u64(val);
    do { assumed = old; old = atomicCAS(addr, assumed, v); } while (assumed != old);
    return gspar_bitcast_f64(old);
}

__device__ __forceinline__ long long gspar_atomic_exch(long long* address, long long val) {
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    unsigned long long v = gspar_bitcast_u64_ll(val);
    do { assumed = old; old = atomicCAS(addr, assumed, v); } while (assumed != old);
    return gspar_bitcast_ll_u64(old);
}

__device__ __forceinline__ unsigned long gspar_atomic_exch(unsigned long* address, unsigned long val) {
#if __SIZEOF_LONG__ == 8
    unsigned long long* addr = (unsigned long long*)address;
    unsigned long long old = *addr, assumed;
    unsigned long long v = (unsigned long long)val;
    do { assumed = old; old = atomicCAS(addr, assumed, v); } while (assumed != old);
    return (unsigned long)old;
#else
    unsigned int* addr = (unsigned int*)address;
    unsigned int old = *addr, assumed;
    unsigned int v = (unsigned int)val;
    do { assumed = old; old = atomicCAS(addr, assumed, v); } while (assumed != old);
    return (unsigned long)old;
#endif
}

// ------------------------------------------------------------------
// gspar_atomic_cas
// ------------------------------------------------------------------
__device__ __forceinline__ int gspar_atomic_cas(int* address, int compare, int val) { return atomicCAS(address, compare, val); }
__device__ __forceinline__ unsigned int gspar_atomic_cas(unsigned int* address, unsigned int compare, unsigned int val) { return atomicCAS(address, compare, val); }
__device__ __forceinline__ unsigned long long gspar_atomic_cas(unsigned long long* address, unsigned long long compare, unsigned long long val) { return atomicCAS(address, compare, val); }

__device__ __forceinline__ float gspar_atomic_cas(float* address, float compare, float val) {
    unsigned int old = atomicCAS((unsigned int*)address, gspar_bitcast_u32(compare), gspar_bitcast_u32(val));
    return gspar_bitcast_f32(old);
}

__device__ __forceinline__ double gspar_atomic_cas(double* address, double compare, double val) {
    unsigned long long old = atomicCAS((unsigned long long*)address, gspar_bitcast_u64(compare), gspar_bitcast_u64(val));
    return gspar_bitcast_f64(old);
}

__device__ __forceinline__ long long gspar_atomic_cas(long long* address, long long compare, long long val) {
    unsigned long long old = atomicCAS((unsigned long long*)address, gspar_bitcast_u64_ll(compare), gspar_bitcast_u64_ll(val));
    return gspar_bitcast_ll_u64(old);
}

__device__ __forceinline__ unsigned long gspar_atomic_cas(unsigned long* address, unsigned long compare, unsigned long val) {
#if __SIZEOF_LONG__ == 8
    unsigned long long old = atomicCAS((unsigned long long*)address, (unsigned long long)compare, (unsigned long long)val);
    return (unsigned long)old;
#else
    unsigned int old = atomicCAS((unsigned int*)address, (unsigned int)compare, (unsigned int)val);
    return (unsigned long)old;
#endif
}

// ------------------------------------------------------------------
// gspar_atomic_and / or / xor
// ------------------------------------------------------------------
__device__ __forceinline__ int gspar_atomic_and(int* address, int val) { return atomicAnd(address, val); }
__device__ __forceinline__ unsigned int gspar_atomic_and(unsigned int* address, unsigned int val) { return atomicAnd(address, val); }
__device__ __forceinline__ unsigned long long gspar_atomic_and(unsigned long long* address, unsigned long long val) { return atomicAnd(address, val); }

__device__ __forceinline__ unsigned long gspar_atomic_and(unsigned long* address, unsigned long val) {
#if __SIZEOF_LONG__ == 8
    return (unsigned long)atomicAnd((unsigned long long*)address, (unsigned long long)val);
#else
    return (unsigned long)atomicAnd((unsigned int*)address, (unsigned int)val);
#endif
}

__device__ __forceinline__ int gspar_atomic_or(int* address, int val) { return atomicOr(address, val); }
__device__ __forceinline__ unsigned int gspar_atomic_or(unsigned int* address, unsigned int val) { return atomicOr(address, val); }
__device__ __forceinline__ unsigned long long gspar_atomic_or(unsigned long long* address, unsigned long long val) { return atomicOr(address, val); }

__device__ __forceinline__ unsigned long gspar_atomic_or(unsigned long* address, unsigned long val) {
#if __SIZEOF_LONG__ == 8
    return (unsigned long)atomicOr((unsigned long long*)address, (unsigned long long)val);
#else
    return (unsigned long)atomicOr((unsigned int*)address, (unsigned int)val);
#endif
}

__device__ __forceinline__ int gspar_atomic_xor(int* address, int val) { return atomicXor(address, val); }
__device__ __forceinline__ unsigned int gspar_atomic_xor(unsigned int* address, unsigned int val) { return atomicXor(address, val); }
__device__ __forceinline__ unsigned long long gspar_atomic_xor(unsigned long long* address, unsigned long long val) { return atomicXor(address, val); }

__device__ __forceinline__ unsigned long gspar_atomic_xor(unsigned long* address, unsigned long val) {
#if __SIZEOF_LONG__ == 8
    return (unsigned long)atomicXor((unsigned long long*)address, (unsigned long long)val);
#else
    return (unsigned long)atomicXor((unsigned int*)address, (unsigned int)val);
#endif
}

// ------------------------------------------------------------------
// gspar_atomic_inc / gspar_atomic_dec
// HIP atomicInc/atomicDec require 2 args: (address, limit)
// We provide both: (1) default wrap semantics, (2) explicit limit.
// ------------------------------------------------------------------
__device__ __forceinline__ unsigned int gspar_atomic_inc(unsigned int* address) {
    return atomicInc(address, 0xFFFFFFFFu);
}
__device__ __forceinline__ unsigned int gspar_atomic_dec(unsigned int* address) {
    return atomicDec(address, 0xFFFFFFFFu);
}
__device__ __forceinline__ unsigned int gspar_atomic_inc(unsigned int* address, unsigned int limit) {
    return atomicInc(address, limit);
}
__device__ __forceinline__ unsigned int gspar_atomic_dec(unsigned int* address, unsigned int limit) {
    return atomicDec(address, limit);
}

)GS";
}
// Translate the portable macro delimiters into preprocessor directives.
std::string KernelGenerator::replaceMacroKeywords(std::string kernelSource) {
    kernelSource = std::regex_replace(kernelSource, std::regex("GSPAR_DEVICE_MACRO_BEGIN"), "#define");
    kernelSource = std::regex_replace(kernelSource, std::regex("GSPAR_DEVICE_MACRO_END"), "\n");
    return kernelSource;
}
// Generate the shared memory declaration when requested by the pattern.
std::string KernelGenerator::generateInitKernel(Pattern::BaseParallelPattern* pattern, Dimensions dims) {
    std::string r = "";
    if (pattern->isUsingSharedMemory()) {
        auto shmem = pattern->getSharedMemoryParameter();
        r += KernelGenerator::SHARED_MEMORY_PREFIX + " " + shmem->getNonPointerTypeName() + " " + shmem->name + "[];";
    }
    return r;
}
// Generate the kernel parameter list, including dimension bounds and pattern parameters.
std::string KernelGenerator::generateParams(Pattern::BaseParallelPattern* pattern, Dimensions dims) {
    std::string r = "";
    for(int d = 0; d < dims.getCount(); d++) {
        if (dims.is(d)) {
            std::string varName = this->getStdVarNameForDimension(pattern->getStdVarNames(), d);
            r += "const unsigned long gspar_max_" + varName + ",";
            if (dims[d].min && !pattern->isBatched()) {
                r += "const unsigned long gspar_min_" + varName + ",";
            }
        }
    }
    if (pattern->isBatched()) {
        r += "unsigned int gspar_batch_size,";
    }
    for(auto &param : pattern->getParameterList()) {
        if (param->direction != Pattern::ParameterDirection::GSPAR_PARAM_NONE) {
            if (param->direction == Pattern::ParameterDirection::GSPAR_PARAM_IN && param->isConstant()) {
                r += "const ";
            }
            r += param->toKernelParameter() + ",";
        }
    }
    if (!r.empty()) r.pop_back();
    return r;
}
// Generate thread indices and batch-relative offsets for active dimensions.
std::string KernelGenerator::generateStdVariables(Pattern::BaseParallelPattern* pattern, Dimensions dims) {
    std::array<std::string, 3> patternNames = pattern->getStdVarNames();

    std::string r;
    for(int d = 0; d < dims.getCount(); d++) {
        if (dims[d]) {
            std::string varName = this->getStdVarNameForDimension(patternNames, d);
            if (pattern->isBatched()) {
                r += "size_t gspar_global_" + varName;
            } else {
                r += "size_t " + varName;
            }
            r += " = gspar_get_global_id(" + std::to_string(d) + ")";
            if (dims[d].min && !pattern->isBatched()) {
                r += " + gspar_min_" + varName;
            }
            r += "; \n";
            if (pattern->isBatched()) {
                r += "size_t gspar_batch_" + varName + " = ((size_t)(gspar_global_" + varName + " / gspar_max_" + varName + ")); \n";
                r += "size_t gspar_offset_" + varName + " = gspar_batch_" + varName + " * gspar_max_" + varName + "; \n";
                r += "size_t " + varName + " = gspar_global_" + varName + " - gspar_offset_" + varName + "; \n";
            }
        }
    }
    return r;
}
// Generate local parameter initialization using the corresponding batch or offset.
std::string KernelGenerator::generateBatchedParametersInitialization(Pattern::BaseParallelPattern* pattern, Dimensions max) {
    std::array<std::string, 3> patternNames = pattern->getStdVarNames();
    std::string stdVarFirstDimension = this->getStdVarNameForDimension(patternNames, 0);

    std::string r = "";
    for(auto &param : pattern->getParameterList()) {
        if (param->isBatched()) {
            if (param->direction == Pattern::ParameterDirection::GSPAR_PARAM_IN && param->isConstant()) {
                r += "const ";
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
