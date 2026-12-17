// --------------------------------------------------------------------
// GSParLib Driver API (CUDA).
// Implements the GPU programming abstractions of the Driver API using
// CUDA for device operations and NVRTC for runtime kernel compilation.
// --------------------------------------------------------------------

#ifndef __GSPAR_CUDA_INCLUDED__
#define __GSPAR_CUDA_INCLUDED__

#include <string>
#include <vector>
#include <map>
#include <mutex>
#include <cuda.h>
#include <nvrtc.h>
#include <regex>
#include <iostream>
#include <cstring>
#include <typeinfo>
#ifdef GSPAR_DEBUG
#include <sstream>
#endif

// --------------------------------------------------------------------
// Forward declarations.
// Declare the CUDA Driver API classes before including the shared base
// classes that depend on these types.
// --------------------------------------------------------------------

namespace GSPar {
    namespace Driver {
        namespace CUDA {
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
// Define the CUDA implementations of the shared GPU programming
// abstractions used by the Driver API and Pattern API.
// --------------------------------------------------------------------
namespace GSPar {
    namespace Driver {
        namespace CUDA {

            // --------------------------------------------------------------------
            // Error reporting.
            // Translate CUDA and NVRTC error codes into Driver API exceptions.
            // Compilation failures can also include the compiler log.
            // --------------------------------------------------------------------

            // Represent errors reported by CUDA Driver API operations.
            class Exception :
                public BaseException<CUresult> {
            protected:
                std::string getErrorString(CUresult code) override;

            public:
                explicit Exception(std::string msg, std::string details = "");
                explicit Exception(CUresult code, std::string details = "");

                static Exception* checkError(CUresult code, std::string details = "");
                static void throwIfFailed(CUresult code, std::string details = "");
            };

            #define throwCompilationExceptionIfFailed( code, cudaProgram ) CompilationException::throwIfFailed( code, cudaProgram, defaultExceptionDetails() )

            // Represent errors reported by NVRTC compilation operations.
            class CompilationException :
                public BaseException<nvrtcResult> {
            protected:
                std::string getErrorString(nvrtcResult code) override;

            public:
                explicit CompilationException(std::string msg, std::string details = "");
                explicit CompilationException(nvrtcResult code, std::string details = "");

                static CompilationException* checkError(nvrtcResult code, std::string details = "");
                static void throwIfFailed(nvrtcResult code, std::string details = "");
                static void throwIfFailed(nvrtcResult code, nvrtcProgram cudaProgram, std::string details = "");
            };

            // --------------------------------------------------------------------
            // Execution flows.
            // Represent execution flows using CUDA streams to submit operations
            // and synchronize their completion.
            // --------------------------------------------------------------------

            class ExecutionFlow :
                virtual public BaseExecutionFlow<ExecutionFlow, Device, CUstream> {
            public:
                ExecutionFlow();
                explicit ExecutionFlow(Device* device);
                virtual ~ExecutionFlow();
                CUstream start() override;
                void synchronize() override;

                static CUstream checkAndStartFlow(Device* device, ExecutionFlow* executionFlow = NULL);
            };

            // --------------------------------------------------------------------
            // Asynchronous execution support.
            // Track the CUDA stream associated with asynchronous operations and
            // provide mechanisms to wait for their completion.
            // --------------------------------------------------------------------

            class AsyncExecutionSupport :
                virtual public BaseAsyncExecutionSupport<CUstream> {
            public:
                AsyncExecutionSupport(CUstream asyncObj = NULL);
                void waitAsync() override;

                static void waitAllAsync(std::initializer_list<AsyncExecutionSupport*> asyncs);
            };

            // --------------------------------------------------------------------
            // Backend initialization and device discovery.
            // Manage the CUDA singleton instance, initialize the runtime, and
            // enumerate the GPUs available through this backend.
            // --------------------------------------------------------------------

            class Instance :
                public BaseInstance<ExecutionFlow, Device, Kernel, MemoryObject, ChunkedMemoryObject, KernelGenerator> {
            protected:
                // Singleton instance of the CUDA backend.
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
            // Represent a GPU, manage its primary CUDA context and default execution
            // flow, expose hardware properties, and create memory and kernel objects.
            // --------------------------------------------------------------------

            class Device :
                public BaseDevice<ExecutionFlow, Kernel, MemoryObject, ChunkedMemoryObject, CUcontext, CUdevice*, CUstream> {
            private:
                // Protect access to the device attribute cache.
                mutable std::mutex attributeCacheMutex;
                // Store previously queried hardware attributes.
                std::map<CUdevice_attribute, int> attributeCache;
                // Device identifier within the CUDA backend.
                int deviceId;

            public:
                using BaseDevice<ExecutionFlow, Kernel, MemoryObject, ChunkedMemoryObject, CUcontext, CUdevice*, CUstream>::malloc;
                
                Device();
                explicit Device(int ordinal);
                virtual ~Device();
                ExecutionFlow* getDefaultExecutionFlow() override;
                CUcontext getContext() override;
                CUstream startDefaultExecutionFlow() override;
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

                // const char* queryInfoText(cl_device_info paramName);
                const int queryInfoNumeric(CUdevice_attribute paramName, bool cacheable = true);
                std::tuple<nvrtcProgram, CUmodule> compileCudaProgramAndLoadModule(std::string source, const std::string programName);
            };

            // --------------------------------------------------------------------
            // Kernel management and execution.
            // Manage runtime-compiled kernels, register parameters, configure launch
            // dimensions, and submit asynchronous execution through CUDA streams.
            // --------------------------------------------------------------------

            class Kernel :
                public BaseKernel<ExecutionFlow, Device, MemoryObject, ChunkedMemoryObject, CUstream>,
                public AsyncExecutionSupport {
            private:
                // NVRTC program used to compile the kernel source.
                nvrtcProgram cudaProgram = NULL;
                // Loaded module containing the compiled kernel.
                CUmodule cudaModule = NULL;
                // Function handle used to launch the kernel.
                CUfunction cudaFunction = NULL;
                // Addresses of the arguments passed to the CUDA kernel launch.
                std::vector<void*> kernelParams;
                // Indicates whether the NVRTC program is shared rather than owned.
                bool isPrecompiled;
                // Store previously queried kernel attributes.
                std::map<CUfunction_attribute, int> attributeCache;

                void loadCudaFunction(const std::string kernelName);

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

                Kernel(Device* device, nvrtcProgram cudaProgram, CUmodule cudaModule, const std::string kernelName);
                const int queryInfoNumeric(CUfunction_attribute paramName, bool cacheable = true);
            };

            // --------------------------------------------------------------------
            // Memory allocation and transfers.
            // Represent a device memory allocation and its associated host memory,
            // supporting synchronous and asynchronous data transfers.
            // --------------------------------------------------------------------

            class MemoryObject :
                public BaseMemoryObject<Exception, ExecutionFlow, Device, CUdeviceptr*, CUstream>,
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
                public BaseChunkedMemoryObject<Exception, ExecutionFlow, Device, CUdeviceptr*, CUstream>,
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
                public BaseStreamElement<ExecutionFlow, Device, CUstream, CUstream>,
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
            // Generate the CUDA device functions, qualifiers, and parameter code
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
// Implement the declared abstractions through CUDA Driver API operations
// and NVRTC kernel compilation.
// --------------------------------------------------------------------
using namespace GSPar::Driver::CUDA;

// --------------------------------------------------------------------
// Error reporting.
// Translate CUDA and NVRTC error codes into Driver API exceptions.
// Compilation failures can also include the compiler log.
// --------------------------------------------------------------------

// Retrieve the CUDA error name and description.
std::string Exception::getErrorString(CUresult code) {
    const char* errName;
    cuGetErrorName(code, &errName);
    const char* errString;
    cuGetErrorString(code, &errString);
    std::string res(errName);
    res.append(": ");
    res.append(errString);
    return res;
}
Exception::Exception(std::string msg, std::string details) : BaseException(msg, details) { }
Exception::Exception(CUresult code, std::string details) : BaseException(code, details) {
    // Retrieve the error description after base construction.
    this->msg = this->getErrorString(code);
}
Exception* Exception::checkError(CUresult code, std::string details) {
    return BaseException::checkError<Exception>(code, CUDA_SUCCESS, details);
}
void Exception::throwIfFailed(CUresult code, std::string details) {
    // Exception* ex = Exception::checkError(code, details);
    // if (ex) std::cerr << "Exception: " << ex->what() << " - " << ex->getDetails() << std::endl;
    BaseException::throwIfFailed<Exception>(code, CUDA_SUCCESS, details);
}

// Retrieve the NVRTC error description.
std::string CompilationException::getErrorString(nvrtcResult code) {
    const char* errString = nvrtcGetErrorString(code);
    return std::string(errString);
}
CompilationException::CompilationException(std::string msg, std::string details) : BaseException(msg, details) { }
CompilationException::CompilationException(nvrtcResult code, std::string details) : BaseException(code, details) {
    // Retrieve the error description after base construction.
    this->msg = this->getErrorString(code);
}
CompilationException* CompilationException::checkError(nvrtcResult code, std::string details) {
    return BaseException::checkError<CompilationException>(code, NVRTC_SUCCESS, details);
}
void CompilationException::throwIfFailed(nvrtcResult code, std::string details) {
    BaseException::throwIfFailed<CompilationException>(code, NVRTC_SUCCESS, details);
}
// Include the NVRTC compiler log when compilation fails.
void CompilationException::throwIfFailed(nvrtcResult code, nvrtcProgram cudaProgram, std::string details) {
    if (code == NVRTC_ERROR_COMPILATION) {
        // Retrieve the compiler log and append it to the exception details.
        size_t logSize;
        nvrtcGetProgramLogSize(cudaProgram, &logSize);
        char* log = new char[logSize];
        nvrtcGetProgramLog(cudaProgram, log);
        details += "\n" + std::string(log);
    }
    BaseException::throwIfFailed<CompilationException>(code, NVRTC_SUCCESS, details);
}

// --------------------------------------------------------------------
// Execution flows.
// Represent execution flows using CUDA streams to submit operations
// and synchronize their completion.
// --------------------------------------------------------------------

ExecutionFlow::ExecutionFlow() : BaseExecutionFlow() { }
ExecutionFlow::ExecutionFlow(Device* device) : BaseExecutionFlow(device) { }
// Release the CUDA stream and report any error encountered during cleanup.
ExecutionFlow::~ExecutionFlow() {
    // Report cleanup failures without throwing exceptions.
    #ifdef GSPAR_DEBUG
        std::stringstream ss; // Use a string stream to group debug output.
    #endif
    if (this->flowObject) {
        // In case the device is still doing work in the stream when cuStreamDestroy() is called,
        // the function will return immediately and the resources associated with the stream will
        // be released automatically once the device has completed all work in the stream.
        // https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html
        #ifdef GSPAR_DEBUG
            ss << "[GSPar Execution Flow " << this << "] clearing CUstream" << std::endl;
            std::cout << ss.str();
            ss.str("");
        #endif
        Exception* ex = Exception::checkError( cuStreamDestroy(this->flowObject) );
        if (ex != nullptr) {
            std::cerr << "Failed when releasing cuda stream of execution flow: ";
            std::cerr << ex->what() << " - " << ex->getDetails() << std::endl;
            delete ex;
        }

        this->flowObject = NULL;
    }
}
// Create a non-blocking CUDA stream on demand for the associated device.
CUstream ExecutionFlow::start() {
    // #ifdef GSPAR_DEBUG
    //     std::stringstream ss; // Using stringstream eases multi-threaded debugging
    //     ss << "[GSPar CUDA "<<this<<"] Starting execution flow " << this << " in device " << this->device << std::endl;
    //     std::cout << ss.str();
    //     ss.str("");
    // #endif

    if (!this->device) {
        // A device is required to create an execution flow.
        throw Exception("A device is required to start an execution flow", defaultExceptionDetails());
    }
    if (!this->flowObject) {
        this->device->getContext(); // Activate the device context before creating the stream.
        CUstream stream;
        throwExceptionIfFailed( cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) );
        this->setBaseFlowObject(stream);
    }
    return this->getBaseFlowObject();
}
// Wait for all operations submitted to this execution flow.
void ExecutionFlow::synchronize() {
    throwExceptionIfFailed( cuStreamSynchronize(this->getBaseFlowObject()) );
}
// Obtain the supplied execution flow or the default flow of the device.
CUstream ExecutionFlow::checkAndStartFlow(Device* device, ExecutionFlow* executionFlow) {
    return BaseExecutionFlow::checkAndStartFlow(device, executionFlow);
}

// --------------------------------------------------------------------
// Asynchronous execution support.
// Track the CUDA stream associated with asynchronous operations and
// provide mechanisms to wait for their completion.
// --------------------------------------------------------------------

AsyncExecutionSupport::AsyncExecutionSupport(CUstream asyncObj) : BaseAsyncExecutionSupport(asyncObj) { }
// Wait for operations associated with the recorded CUDA stream.
void AsyncExecutionSupport::waitAsync() {
    if (this->asyncObject) {
        throwExceptionIfFailed( cuStreamSynchronize(this->asyncObject) );
        this->runningAsync = false;
    }
};
// Synchronize the CUDA streams associated with the supplied objects.
void AsyncExecutionSupport::waitAllAsync(std::initializer_list<AsyncExecutionSupport*> asyncs) {
    for (auto async : asyncs) {
        throwExceptionIfFailed( cuStreamSynchronize(async->getBaseAsyncObject()) );
    }
}

// --------------------------------------------------------------------
// Backend initialization and device discovery.
// Manage the CUDA singleton instance, initialize the runtime, and
// enumerate the GPUs available through this backend.
// --------------------------------------------------------------------

Instance *Instance::instance = nullptr;

// Rebuild the list of device objects from the GPUs reported by CUDA.
void Instance::loadGpuList() {
    this->init();
    this->clearGpuList();

    unsigned int gpuCount = this->getGpuCount();
    for (unsigned int i = 0; i < gpuCount; ++i) {
        this->devices.push_back(new Device(i));
    }
}

Instance::Instance() : BaseInstance(Runtime::GSPAR_RT_CUDA) { }
Instance::~Instance() {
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

// Initialize the CUDA Driver API if it has not already been initialized.
void Instance::init() {
    if (!this->instanceInitiated) {
        throwExceptionIfFailed( cuInit(0) );
        this->instanceInitiated = true;
    }
}

// Query the number of GPUs available through CUDA.
unsigned int Instance::getGpuCount() {
    this->init();
    int gpuCount = 0;
    throwExceptionIfFailed( cuDeviceGetCount(&gpuCount) );
    return gpuCount;
}

// --------------------------------------------------------------------
// Device management.
// Represent a GPU, manage its primary CUDA context and default execution
// flow, expose hardware properties, and create memory and kernel objects.
// --------------------------------------------------------------------

Device::Device() : BaseDevice() { }
// Retrieve the native CUDA device associated with the supplied ordinal.
Device::Device(int ordinal) {
    this->libDevice = new CUdevice;
    this->deviceId = ordinal;
    throwExceptionIfFailed( cuDeviceGet(this->libDevice, ordinal) );
}
// Release the default execution flow and retained primary context.
Device::~Device() {
    // Report cleanup failures without throwing exceptions.
#ifdef GSPAR_DEBUG
    std::cout << "[GSPar Device " << this << "] Destructing";
#endif
    if (this->defaultExecutionFlow) {
        delete this->defaultExecutionFlow;
        this->defaultExecutionFlow = NULL;
    }

    if (this->libContext && this->libDevice) {
        Exception* ex = Exception::checkError( cuCtxSynchronize() );
        if (ex) {
            std::cerr << "Failed when waiting for context to synchronize on Device's destructor: ";
            std::cerr << ex->what() << " - " << ex->getDetails() << std::endl;
            delete ex;
        }


        ex = Exception::checkError( cuDevicePrimaryCtxRelease(*this->libDevice) );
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
    std::lock_guard<std::mutex> lock(this->defaultExecutionFlowMutex); // Release the mutex automatically at scope exit.
    if (!this->defaultExecutionFlow) {
        this->defaultExecutionFlow = new ExecutionFlow(this);
    }
    return this->defaultExecutionFlow;
}
// Retain the primary context on demand and make it current on the host thread.
CUcontext Device::getContext() {
    if (!this->libContext) {
        std::lock_guard<std::mutex> lock(this->libContextMutex); // Release the mutex automatically at scope exit.
        if (!this->libContext) { // Check the context again after acquiring the mutex.
            CUcontext context;
            throwExceptionIfFailed( cuDevicePrimaryCtxRetain(&context, *this->libDevice) );
            this->setContext(context);
        }
    }
    // Make the retained context current for the calling host thread.
    throwExceptionIfFailed( cuCtxSetCurrent(this->libContext) );
    return this->libContext;
}
// Start the default execution flow and return its CUDA stream.
CUstream Device::startDefaultExecutionFlow() {
    return this->getDefaultExecutionFlow()->start();
}
// Activate the device context and return the backend device identifier.
unsigned int Device::getDeviceId() {
    this->getContext(); // Activate the device context.
    return this->deviceId;
}
// Retrieve the device name using a dynamically allocated character buffer.
const std::string Device::getName() {
    this->getContext(); // Activate the device context.
    unsigned int default_size = 256;
    char* name = new char[default_size];
    throwExceptionIfFailed( cuDeviceGetName(name, default_size, *this->getBaseDeviceObject()) );
    // Retry with a larger buffer if the name exceeds the current capacity.
    while (default_size <= 16384 && std::string(name).length() > default_size) {
        default_size *= 2;
        delete name;
        name = new char[default_size];
        throwExceptionIfFailed( cuDeviceGetName(name, default_size, *this->getBaseDeviceObject()) );
    }
    return name;
}
// Retrieve the number of streaming multiprocessors reported by CUDA.
unsigned int Device::getComputeUnitsCount() {
    this->getContext(); // Activate the device context.
    return this->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
}
// Retrieve the hardware warp size reported by CUDA.
unsigned int Device::getWarpSize() {
    this->getContext(); // Activate the device context.
    return this->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_WARP_SIZE);
}
// Retrieve the device limit on the number of threads per block.
unsigned int Device::getMaxThreadsPerBlock() {
    this->getContext(); // Activate the device context.
    return this->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK);
}
// Retrieve the total global memory capacity in bytes.
unsigned long Device::getGlobalMemorySizeBytes() {
    this->getContext(); // Activate the device context.
    unsigned long bytes;
    throwExceptionIfFailed( cuDeviceTotalMem(&bytes, *this->getBaseDeviceObject()) );
    return bytes;
}
// Retrieve the shared memory capacity per thread block in bytes.
unsigned long Device::getLocalMemorySizeBytes() {
    this->getContext(); // Activate the device context.
    return this->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK);
}
// Retrieve the shared memory capacity per streaming multiprocessor in bytes.
unsigned long Device::getSharedMemoryPerComputeUnitSizeBytes() {
    this->getContext(); // Activate the device context.
    return this->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR);
}
// Retrieve the device clock rate and convert it from kHz to MHz.
unsigned int Device::getClockRateMHz() {
    this->getContext(); // Activate the device context.
    return (this->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_CLOCK_RATE) / 1000);
}
// Check whether CUDA reports the GPU as an integrated device.
bool Device::isIntegratedMainMemory() {
    this->getContext(); // Activate the device context.
    return this->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_INTEGRATED);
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
    this->getContext(); // Activate the device context.
    return new Kernel(this, kernel_source, kernel_name);
}
// Compile a program once and create kernel objects sharing its program and module.
std::vector<Kernel*> Device::prepareKernels(const std::string kernelSource, const std::vector<std::string> kernelNames) {
    this->getContext(); // Activate the device context.
    
    std::string programName = "program_" + kernelNames.front();
    
    auto programAndModule = this->compileCudaProgramAndLoadModule(kernelSource, programName);
    nvrtcProgram cudaProgram = std::get<0>(programAndModule);
    CUmodule cudaModule = std::get<1>(programAndModule);

    std::vector<Kernel*> kernels;
    // Reuse the same compiled program and module for all requested kernels.
    for (auto name : kernelNames) {
        kernels.push_back(new Kernel(this, cudaProgram, cudaModule, name));
    }
    return kernels;
}
// Retrieve a numeric device attribute, optionally using the protected cache.
const int Device::queryInfoNumeric(CUdevice_attribute paramName, bool cacheable) {
    // Serialize access to the shared attribute cache.
    // https://www.quora.com/Is-it-thread-safe-to-write-to-distinct-keys-different-key-for-each-thread-in-a-std-map-in-C-for-keys-that-have-existing-entries-in-the-map/answer/John-R-Grout
    if (cacheable) { // Check whether the attribute is cached.
        std::lock_guard<std::mutex> lock(this->attributeCacheMutex); // Release the mutex automatically at scope exit.
        auto it = this->attributeCache.find(paramName);
        if (it != this->attributeCache.end()) {
            return it->second;
        }
    }

    int pi;
    throwExceptionIfFailed( cuDeviceGetAttribute(&pi, paramName, *this->getBaseDeviceObject()) );
    if (cacheable) { // Store the queried attribute in the cache.
        std::lock_guard<std::mutex> lock(this->attributeCacheMutex); // Release the mutex automatically at scope exit.
        this->attributeCache[paramName] = pi;
    }
    return pi;
}

// Compile the complete kernel source with NVRTC and load the resulting module.
std::tuple<nvrtcProgram, CUmodule>
Device::compileCudaProgramAndLoadModule(std::string source, const std::string programName) {
#ifdef GSPAR_DEBUG
    std::stringstream ss; // Use a string stream to group debug output.
    ss << "[GSPar Device " << this << "] Kernel received to compile: [" << programName << "] = \n"
       << source << std::endl;
    std::cout << ss.str();
    ss.str("");
#endif

    // Determine the target architecture from the device compute capability.
    int computeCapabilityMajor = this->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
    int computeCapabilityMinor = this->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
    std::string computeCapabilityArg =
        "--gpu-architecture=compute_" + std::to_string(computeCapabilityMajor) + std::to_string(computeCapabilityMinor);

#ifdef GSPAR_DEBUG
    ss << "[GSPar Device " << this << "] NVIDIA compute capability detected: "
       << computeCapabilityMajor << "." << computeCapabilityMinor << std::endl;
    std::cout << ss.str();
    ss.str("");
#endif

    // Prepend the standard device functions and translate the macro keywords.
    std::string completeKernelSource = "";
    if (computeCapabilityMajor < 6) {
        // Supply double-precision atomic addition for compute capabilities below 6.0.
        // https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#atomicadd
        completeKernelSource.append(KernelGenerator::ATOMIC_ADD_POLYFILL);
    }
    completeKernelSource.append(Instance::getInstance()->getKernelGenerator()->generateStdFunctions());
    completeKernelSource.append(Instance::getInstance()->getKernelGenerator()->replaceMacroKeywords(source));

#ifdef GSPAR_DEBUG
    ss << "[GSPar Device " << this << "] Complete kernel for compilation: [" << programName << "] = \n"
       << completeKernelSource << std::endl;
    std::cout << ss.str();
    ss.str("");
#endif

    nvrtcProgram cudaProgram;
    CUmodule cudaModule;

    // Create the NVRTC program from the complete source.
    throwCompilationExceptionIfFailed(
        nvrtcCreateProgram(&cudaProgram, completeKernelSource.c_str(), programName.c_str(), 0, NULL, NULL),
        cudaProgram
    );

    // Prepare the NVRTC compilation options.
    const char* baseOptions[6];
    baseOptions[0] = "--device-as-default-execution-space";
    // Map the portable GSParLib qualifiers to CUDA-specific definitions.
    std::string gsparMacroKernel = "--define-macro=GSPAR_DEVICE_KERNEL=" + KernelGenerator::KERNEL_PREFIX;
    baseOptions[1] = gsparMacroKernel.c_str();
    std::string gsparMacroGlobalMemory = "--define-macro=GSPAR_DEVICE_GLOBAL_MEMORY=" + KernelGenerator::GLOBAL_MEMORY_PREFIX;
    baseOptions[2] = gsparMacroGlobalMemory.c_str();
    std::string gsparMacroSharedMemory = "--define-macro=GSPAR_DEVICE_SHARED_MEMORY=" + KernelGenerator::SHARED_MEMORY_PREFIX;
    baseOptions[3] = gsparMacroSharedMemory.c_str();
    std::string gsparMacroConstant = "--define-macro=GSPAR_DEVICE_CONSTANT=" + KernelGenerator::CONSTANT_PREFIX;
    baseOptions[4] = gsparMacroConstant.c_str();
    std::string gsparMacroDevFunction = "--define-macro=GSPAR_DEVICE_FUNCTION=" + KernelGenerator::DEVICE_FUNCTION_PREFIX;
    baseOptions[5] = gsparMacroDevFunction.c_str();

    // Attempt compilation with the native architecture, default options, and a fallback architecture.
    nvrtcResult rc = NVRTC_SUCCESS;
    std::string chosenMode = "default (no explicit arch)";

    // Build the NVRTC option array with or without an explicit architecture.
    auto compileWithArchOpt = [&](const char* archOptOrNull, const char* modeLabel) -> nvrtcResult {
        if (archOptOrNull) {
#ifdef GSPAR_DEBUG
            ss << "[GSPar Device " << this << "] NVRTC: trying " << modeLabel << " arch: " << archOptOrNull << std::endl;
            std::cout << ss.str();
            ss.str("");
#endif
            const char* opts[7] = { baseOptions[0], archOptOrNull, baseOptions[1], baseOptions[2],
                                    baseOptions[3], baseOptions[4], baseOptions[5] };

#ifdef GSPAR_DEBUG
            ss << "[GSPar Device " << this << "] Compiling kernel with 7 options: ";
            for (int i = 0; i < 7; i++) ss << opts[i] << " ";
            ss << std::endl;
            std::cout << ss.str();
            ss.str("");
#endif
            return nvrtcCompileProgram(cudaProgram, 7, opts);
        } else {
#ifdef GSPAR_DEBUG
            ss << "[GSPar Device " << this << "] NVRTC: trying " << modeLabel << " (no explicit arch)" << std::endl;
            std::cout << ss.str();
            ss.str("");
#endif
            const char* opts[6] = { baseOptions[0], baseOptions[1], baseOptions[2],
                                    baseOptions[3], baseOptions[4], baseOptions[5] };

#ifdef GSPAR_DEBUG
            ss << "[GSPar Device " << this << "] Compiling kernel with 6 options: ";
            for (int i = 0; i < 6; i++) ss << opts[i] << " ";
            ss << std::endl;
            std::cout << ss.str();
            ss.str("");
#endif
            return nvrtcCompileProgram(cudaProgram, 6, opts);
        }
    };

    // First, compile for the architecture reported by the device.
    rc = compileWithArchOpt(computeCapabilityArg.c_str(), "NATIVE");
    chosenMode = "native";

    // Retry without an explicit architecture if native compilation fails.
    if (rc != NVRTC_SUCCESS) {
#ifdef GSPAR_DEBUG
        ss << "[GSPar Device " << this << "] NVRTC: native arch compile failed; trying DEFAULT (no explicit arch)"
           << std::endl;
        std::cout << ss.str();
        ss.str("");
#endif
        rc = compileWithArchOpt(nullptr, "DEFAULT");
        chosenMode = "default (no explicit arch)";
    }

    // Retry with compute capability 6.0 if default compilation fails.
    if (rc != NVRTC_SUCCESS) {
        const char* fallbackArch = "--gpu-architecture=compute_60";
#ifdef GSPAR_DEBUG
        ss << "[GSPar Device " << this << "] NVRTC: default compile failed; trying FALLBACK arch: "
           << fallbackArch << std::endl;
        std::cout << ss.str();
        ss.str("");
#endif
        rc = compileWithArchOpt(fallbackArch, "FALLBACK");
        chosenMode = "fallback (compute_60)";
    }

#ifdef GSPAR_DEBUG
    if (rc == NVRTC_SUCCESS) {
        ss << "[GSPar Device " << this << "] NVRTC: compilation succeeded using mode: " << chosenMode << std::endl;
        std::cout << ss.str();
        ss.str("");
    }
#endif

    // Report the compilation error and include the NVRTC compiler log if available.
    throwCompilationExceptionIfFailed(rc, cudaProgram);

    // Retrieve the compiled PTX code from NVRTC.
    size_t ptxSize;
    throwCompilationExceptionIfFailed(nvrtcGetPTXSize(cudaProgram, &ptxSize), cudaProgram);
    char* ptxSource = new char[ptxSize];
    throwCompilationExceptionIfFailed(nvrtcGetPTX(cudaProgram, ptxSource), cudaProgram);

    // Load the PTX as a CUDA module and collect JIT error diagnostics.
    unsigned int error_buffer_size = 1024;
    std::vector<CUjit_option> options;
    std::vector<void*> values;
    char* error_log = new char[error_buffer_size];

    options.push_back(CU_JIT_ERROR_LOG_BUFFER);
    values.push_back(error_log);
    options.push_back(CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES);
    values.push_back((void*)(uintptr_t)error_buffer_size); // https://developer.nvidia.com/nvidia_bug/2917596
    options.push_back(CU_JIT_TARGET_FROM_CUCONTEXT);
    values.push_back(0);

    Exception::throwIfFailed(
        cuModuleLoadDataEx(&cudaModule, ptxSource, options.size(), options.data(), values.data()),
        error_log
    );

    return std::make_tuple(cudaProgram, cudaModule);
}

// --------------------------------------------------------------------
// Kernel management and execution.
// Manage runtime-compiled kernels, register parameters, configure launch
// dimensions, and submit asynchronous execution through CUDA streams.
// --------------------------------------------------------------------

// Retrieve the named kernel function from the loaded CUDA module.
void Kernel::loadCudaFunction(const std::string kernelName) {
    throwExceptionIfFailed( cuModuleGetFunction(&this->cudaFunction, this->cudaModule, kernelName.c_str()) );
}

Kernel::Kernel() : BaseKernel() { }
// Compile the supplied source and retrieve the requested kernel function.
Kernel::Kernel(Device* device, const std::string kernelSource, const std::string kernelName) : BaseKernel(device, kernelSource, kernelName) {
    std::string programName = "program_" + kernelName;

    auto programAndModule = this->device->compileCudaProgramAndLoadModule(kernelSource, programName);
    this->cudaProgram = std::get<0>(programAndModule);
    this->cudaModule = std::get<1>(programAndModule);

    this->isPrecompiled = false; // The kernel owns the NVRTC program.

    this->loadCudaFunction(kernelName);

    #ifdef GSPAR_DEBUG
        std::stringstream ss; // Use a string stream to group debug output.
        ss.str("");
        // See Kernel::getNumBlocksAndThreadsFor for explanation on this code.
        int deviceRegsPerBlock = this->device->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK);
        int funcNumRegs = this->queryInfoNumeric(CU_FUNC_ATTRIBUTE_NUM_REGS);
        funcNumRegs *= 1.15; // Allow a 15% register usage margin.
        ss << "[GSPar Kernel " << this << "] " << this->kernelName << " Device Num regs is " << deviceRegsPerBlock << ", Func Num regs is " << funcNumRegs << "." << std::endl;
        std::cout << ss.str();
        ss.str("");
    #endif  
}
// Create a kernel using an existing NVRTC program and loaded module.
Kernel::Kernel(Device* device, nvrtcProgram cudaProgram, CUmodule cudaModule, const std::string kernelName) : BaseKernel(device) {
    this->cudaProgram = cudaProgram;
    this->isPrecompiled = true; // The kernel shares the NVRTC program.

    this->cudaModule = cudaModule;

    this->loadCudaFunction(kernelName);
}
// Wait for pending execution and destroy the NVRTC program if owned.
Kernel::~Kernel() {
#ifdef GSPAR_DEBUG
    std::stringstream ss; // Use a string stream to group debug output.
    ss << "[GSPar Kernel " << this << "] Destructing..." << std::endl;
    std::cout << ss.str();
    ss.str("");
#endif
    if (this->isRunningAsync()) {
        this->waitAsync();
    }
    if (!this->isPrecompiled && this->cudaProgram) {
        nvrtcDestroyProgram(&this->cudaProgram); // Do not throw exceptions during cleanup.
    }
}
// Copy the kernel state and share the compiled program with another kernel object.
void Kernel::cloneInto(BaseKernelBase* baseOther) {
    BaseKernel::cloneInto(baseOther);
    Kernel* other = static_cast<Kernel*>(baseOther);
    other->cudaProgram = this->cudaProgram;
    other->cudaModule = this->cudaModule;
    other->cudaFunction = this->cudaFunction;
    other->kernelParams = this->kernelParams;
    // TODO: Define ownership of the shared NVRTC program.
    this->isPrecompiled = true; // The NVRTC program is now shared.
    other->isPrecompiled = true;
    other->attributeCache = this->attributeCache;
}
// Register a device memory object as a kernel parameter.
int Kernel::setParameter(MemoryObject* memoryObject) {
    CUdeviceptr* cudaObject = memoryObject->getBaseMemoryObject();
    this->kernelParams.push_back(cudaObject);
    return ++this->parameterCount;
}
// Register a chunked device memory object as a kernel parameter.
int Kernel::setParameter(ChunkedMemoryObject* chunkedMemoryObject) {
    CUdeviceptr* cudaObject = chunkedMemoryObject->getBaseMemoryObject();
    this->kernelParams.push_back(cudaObject);
    return ++this->parameterCount;
}
// Register a value parameter, copying small values into a separate buffer.
int Kernel::setParameter(size_t parm_size, void* parm) {
    void *parmPtr = parm;
    if (parm_size <= sizeof(unsigned long long)) { // Copy small value parameters.
        // TODO: Determine whether all parameters should be copied.
        parmPtr = new unsigned char[parm_size];
        memcpy(parmPtr, parm, parm_size);
    }
    this->kernelParams.push_back(parmPtr);
    return ++this->parameterCount;
}
// Forward a constant value parameter to the common registration method.
int Kernel::setParameter(size_t parm_size, const void* parm) {
    // The CUDA kernel launch interface expects an array of mutable pointers.
    // Reference: https://migocpp.wordpress.com/2018/04/16/cuda-runtime-templates/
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
        std::stringstream ss; // Use a string stream to group debug output.
        ss.str("");
    #endif

    unsigned int deviceMaxThreadsPerBlock = this->device->getMaxThreadsPerBlock();

    // #ifdef GSPAR_DEBUG
    //     ss << "[GSPar Kernel " << this << "] Max threads per block in device " << this->device << ": " << deviceMaxThreadsPerBlock << std::endl;
    //     std::cout << ss.str();
    //     ss.str("");
    // #endif

    // Estimate the maximum number of threads per block based on register usage.
    int deviceRegsPerBlock = this->device->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK);
    int funcNumRegs = this->queryInfoNumeric(CU_FUNC_ATTRIBUTE_NUM_REGS);
    // Allow a register usage margin of 15% to reduce launch resource failures.
    // Exact register-based limits have caused CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES.
    // The raytracer test is an example of this behavior.
    funcNumRegs *= 1.15; // Allow a 15% register usage margin.

    unsigned int regsMaxThreadsPerBlock = (double)deviceRegsPerBlock/funcNumRegs; // Register-based limit on threads per block.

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
        (size_t)this->device->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X),
        (size_t)this->device->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y),
        (size_t)this->device->queryInfoNumeric(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z),
    };

    // #ifdef GSPAR_DEBUG
    //     ss << "[GSPar Kernel " << this << "] Max threads per dimension is " << maxThreadsDimension[0] << " x " << maxThreadsDimension[1] << " x " << maxThreadsDimension[2] << std::endl;
    //     std::cout << ss.str();
    //     ss.str("");
    // #endif

    return this->getNumBlocksAndThreads(dims, actualMaxThreadsPerBlock, maxThreadsDimension);
}
// Configure and launch the kernel asynchronously in a CUDA stream.
void Kernel::runAsync(Dimensions dims, ExecutionFlow* executionFlow) {

    #ifdef GSPAR_DEBUG
        std::stringstream ss; // Use a string stream to group debug output.
        ss << "[GSPar Kernel " << this << "] Running kernel async with " << this->kernelParams.size() << " parameters for " << dims.toString() << " in flow " << executionFlow << std::endl;
        std::cout << ss.str();
        ss.str("");
    #endif

    CUstream cudaStream = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);

    if (!dims.x) {
        throw Exception("The first dimension is required to run a kernel");
    }

    // #ifdef GSPAR_DEBUG
    //     ss << "[GSPar Kernel " << this << "] Checking max threads per block in device " << this->device << std::endl;
    //     std::cout << ss.str();
    //     ss.str("");
    // #endif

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
        ss << "using " << this->sharedMemoryBytes << " bytes of shared memory in execution flow " << executionFlow << " (CUstream " << cudaStream << ")" << std::endl;
        std::cout << ss.str();
        ss.str("");
    #endif

    // Submit the kernel with its registered parameters and dynamic shared memory size.
    throwExceptionIfFailed( cuLaunchKernel(this->cudaFunction,
        numBlocks[0], numBlocks[1], numBlocks[2], // Grid dimensions.
        numThreads[0], numThreads[1], numThreads[2], // Block dimensions.
        this->sharedMemoryBytes, cudaStream, this->kernelParams.data(), NULL) );

    // #ifdef GSPAR_DEBUG
    //     ss << "[GSPar Kernel " << this << "] Started kernel execution in execution flow " << executionFlow << " (CUstream " << cudaStream << ")" << std::endl;
    //     std::cout << ss.str();
    //     ss.str("");
    // #endif

    // Record that the kernel has been submitted for asynchronous execution.
    this->setBaseAsyncObject(cudaStream);

    this->runningAsync = true;
}
// Retrieve a numeric kernel attribute, optionally using the cache.
const int Kernel::queryInfoNumeric(CUfunction_attribute paramName, bool cacheable) {
    if (cacheable) { // Check whether the attribute is cached.
        // Kernel objects are not intended to be shared among host threads.
        auto it = this->attributeCache.find(paramName);
        if (it != this->attributeCache.end()) {
            return it->second;
        }
    }

    int pi;
    throwExceptionIfFailed( cuFuncGetAttribute(&pi, paramName, this->cudaFunction) );
    if (cacheable) { // Store the queried attribute in the cache.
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
    this->device->getContext(); // Activate the device context before allocation.

    this->devicePtr = new CUdeviceptr; // Allocate storage for the device pointer.
    throwExceptionIfFailed( cuMemAlloc(this->devicePtr, size) );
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
        cuMemFree(*(this->devicePtr)); // Do not throw exceptions during cleanup.
        this->devicePtr = NULL;
    }
    if (this->isPinnedHostMemory()) {
        cuMemHostUnregister(this->hostPtr); // Do not throw exceptions during cleanup.
    }
}
// Register the associated host memory with CUDA for pinned memory access.
void MemoryObject::pinHostMemory() {
    if (!this->isPinnedHostMemory()) { // TODO: Implement thread safety.
        CUresult result = cuMemHostRegister(this->hostPtr, this->size, 0);
        if (result != CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED) {
            throwExceptionIfFailed(result);
        }
    }
    BaseMemoryObject::pinHostMemory();
}

// Transfer data from host memory to device memory synchronously.
void MemoryObject::copyIn() {
    throwExceptionIfFailed( cuMemcpyHtoD(*(this->devicePtr), this->hostPtr, this->size) );
}
// Transfer data from device memory to host memory synchronously.
void MemoryObject::copyOut() {
    throwExceptionIfFailed( cuMemcpyDtoH(this->hostPtr, *(this->devicePtr), this->size) );
}
// Enqueue a host-to-device transfer and record its associated stream.
void MemoryObject::copyInAsync(ExecutionFlow* executionFlow) {
    CUstream cudaStream = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);
    throwExceptionIfFailed( cuMemcpyHtoDAsync(*(this->devicePtr), this->hostPtr, this->size, cudaStream) );
    this->setBaseAsyncObject(cudaStream);
}
// Enqueue a device-to-host transfer and record its associated stream.
void MemoryObject::copyOutAsync(ExecutionFlow* executionFlow) {
    CUstream cudaStream = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);
    throwExceptionIfFailed( cuMemcpyDtoHAsync(this->hostPtr, *(this->devicePtr), this->size, cudaStream) );
    this->setBaseAsyncObject(cudaStream);
}

// --------------------------------------------------------------------
// Chunked memory allocation and transfers.
// Represent multiple host memory chunks in one device allocation and
// support transfers of individual chunks or the entire allocation.
// --------------------------------------------------------------------

// Allocate a contiguous device memory region for all chunks.
void ChunkedMemoryObject::allocDeviceMemory() {
    this->device->getContext(); // Activate the device context before allocation.

    this->devicePtr = new CUdeviceptr; // Allocate storage for the device pointer.
    throwExceptionIfFailed( cuMemAlloc(this->devicePtr, this->getChunkSize() * this->chunks) ); // Allocate memory for all chunks.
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
    // Keep this override empty to avoid invoking the base implementation.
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
    CUstream cudaStream = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);
    for (unsigned int chunk = 0; chunk < this->chunks; chunk++) {
        // Reuse the selected stream instead of starting a flow for each chunk.
        throwExceptionIfFailed( cuMemcpyHtoDAsync((CUdeviceptr)((unsigned char*)(*this->devicePtr)+(chunk*this->getChunkSize())), this->hostPointers[chunk], this->getChunkSize(), cudaStream) );
    }
    this->setBaseAsyncObject(cudaStream);
}
// Enqueue device-to-host transfers for all chunks in the same stream.
void ChunkedMemoryObject::copyOutAsync(ExecutionFlow* executionFlow) {
    CUstream cudaStream = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);
    for (unsigned int chunk = 0; chunk < this->chunks; chunk++) {
        // Reuse the selected stream instead of starting a flow for each chunk.
        throwExceptionIfFailed( cuMemcpyDtoHAsync(this->hostPointers[chunk], (CUdeviceptr)((unsigned char*)(*this->devicePtr)+(chunk*this->getChunkSize())), this->getChunkSize(), cudaStream) );
    }
    this->setBaseAsyncObject(cudaStream);
}
// Transfer a selected host chunk to its corresponding device memory region.
void ChunkedMemoryObject::copyIn(unsigned int chunk) {
    throwExceptionIfFailed( cuMemcpyHtoD((CUdeviceptr)((unsigned char*)(*this->devicePtr)+(chunk*this->getChunkSize())), this->hostPointers[chunk], this->getChunkSize()) );
}
// Transfer a selected device chunk to its corresponding host memory region.
void ChunkedMemoryObject::copyOut(unsigned int chunk) {
    throwExceptionIfFailed( cuMemcpyDtoH(this->hostPointers[chunk], (CUdeviceptr)((unsigned char*)(*this->devicePtr)+(chunk*this->getChunkSize())), this->getChunkSize()) );
}
// Enqueue a host-to-device transfer for a selected chunk.
void ChunkedMemoryObject::copyInAsync(unsigned int chunk, ExecutionFlow* executionFlow) {
    CUstream cudaStream = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);
    throwExceptionIfFailed( cuMemcpyHtoDAsync((CUdeviceptr)((unsigned char*)(*this->devicePtr)+(chunk*this->getChunkSize())), this->hostPointers[chunk], this->getChunkSize(), cudaStream) );
    this->setBaseAsyncObject(cudaStream);
}
// Enqueue a device-to-host transfer for a selected chunk.
void ChunkedMemoryObject::copyOutAsync(unsigned int chunk, ExecutionFlow* executionFlow) {
    CUstream cudaStream = ExecutionFlow::checkAndStartFlow(this->device, executionFlow);
    throwExceptionIfFailed( cuMemcpyDtoHAsync(this->hostPointers[chunk], (CUdeviceptr)((unsigned char*)(*this->devicePtr)+(chunk*this->getChunkSize())), this->getChunkSize(), cudaStream) );
    this->setBaseAsyncObject(cudaStream);
}

// --------------------------------------------------------------------
// Stream elements.
// Combine execution flow and asynchronous execution support for a
// stream element associated with a device.
// --------------------------------------------------------------------

// Start the execution flow associated with the stream element.
StreamElement::StreamElement(Device* device) : BaseStreamElement(device) {
    // Start the flow after base construction.
    this->start();
}

StreamElement::~StreamElement() { }

// --------------------------------------------------------------------
// Kernel source generation.
// Generate the CUDA device functions, qualifiers, and parameter code
// required by the shared Pattern API.
// --------------------------------------------------------------------

const std::string KernelGenerator::KERNEL_PREFIX = "extern \"C\" __global__";
const std::string KernelGenerator::GLOBAL_MEMORY_PREFIX = "";
const std::string KernelGenerator::SHARED_MEMORY_PREFIX = "extern __shared__";
const std::string KernelGenerator::CONSTANT_PREFIX = "const";
const std::string KernelGenerator::DEVICE_FUNCTION_PREFIX = "__device__";
// Provide double-precision atomic addition for older CUDA architectures.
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
// Generate portable device-side functions for use in CUDA kernels.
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

// Backward-compatible names
__device__ __forceinline__ int gspar_atomic_add_int(int* valq, int delta) { return gspar_atomic_add(valq, delta); }
__device__ __forceinline__ double gspar_atomic_add_double(double* valq, double delta) { return gspar_atomic_add(valq, delta); }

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
            if (dims[d].min && !pattern->isBatched()) { // Match the condition used in generateStdVariables.
                // TODO: Support minimum bounds in batched patterns.
                r += "const unsigned long gspar_min_" + varName + ",";
            }
        }
    }
    if (pattern->isBatched()) {
        // Keep the batch size name consistent with the other generation methods.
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
    if (!r.empty()) r.pop_back(); // Remove the trailing comma.
    return r;
}
// Generate thread indices and batch-relative offsets for active dimensions.
std::string KernelGenerator::generateStdVariables(Pattern::BaseParallelPattern* pattern, Dimensions dims) {
    std::array<std::string, 3> patternNames = pattern->getStdVarNames();

    std::string r;
    for(int d = 0; d < dims.getCount(); d++) {
        if (dims[d]) {
            std::string varName = this->getStdVarNameForDimension(patternNames, d);
            // CUDA provides built-in thread and block indices using unsigned integers.
            // Use size_t to maintain consistency with the OpenCL driver.
            if (pattern->isBatched()) {
                r += "size_t gspar_global_" + varName;
            } else {
                r += "size_t " + varName;
            }
            r += " = gspar_get_global_id(" + std::to_string(d) + ")";
            if (dims[d].min && !pattern->isBatched()) { // Match the condition used in generateParams.
                // TODO: Support minimum bounds in batched patterns.
                r += " + gspar_min_" + varName;
            }
            r += "; \n";
            // TODO: Support multidimensional batches.
            if (pattern->isBatched()) {
                // Use integer division to determine the batch index.
                r += "size_t gspar_batch_" + varName + " = ((size_t)(gspar_global_" + varName + " / gspar_max_" + varName + ")); \n";
                r += "size_t gspar_offset_" + varName + " = gspar_batch_" + varName + " * gspar_max_" + varName + "; \n";
                // Keep the offset and index names consistent with the other generation methods.
                r += "size_t " + varName + " = gspar_global_" + varName + " - gspar_offset_" + varName + "; \n";
            }
        }
    }
    return r;
}
// Generate local parameter initialization using the corresponding batch or offset.
std::string KernelGenerator::generateBatchedParametersInitialization(Pattern::BaseParallelPattern* pattern, Dimensions max) {
    std::array<std::string, 3> patternNames = pattern->getStdVarNames();
    // TODO: Support multidimensional batches.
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
