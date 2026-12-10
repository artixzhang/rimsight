// Pure C-ABI native TensorRT inference shim for RimSight.
// Decouples GPU deployment from PyTorch CUDA & Python version bindings.
// Compatible with BOTH TensorRT 8.x (e.g. JetPack 5.1.1 / CUDA 11.4 on Unitree G1)
// and TensorRT 10.x (modern Linux CUDA PCs / JetPack 6).

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

class QuietLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kERROR) {
            std::fprintf(stderr, "[rimsight-trt][ERROR] %s\n", msg);
        }
    }
};

QuietLogger g_logger;

void write_err(char* buf, int buf_len, const std::string& msg) {
    if (!buf || buf_len <= 0) return;
    std::snprintf(buf, static_cast<size_t>(buf_len), "%s", msg.c_str());
}

struct TrtHandle {
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;

    std::string input_name;
    std::string output_name;
    int input_binding_idx = -1;
    int output_binding_idx = -1;

    std::vector<int> input_dims;
    std::vector<int> output_dims;
    size_t input_elems = 0;
    size_t output_elems = 0;

    void* d_input = nullptr;
    void* d_output = nullptr;
    std::vector<void*> bindings;
    std::mutex mu;

    ~TrtHandle() {
        if (stream) cudaStreamSynchronize(stream);
        if (d_input) cudaFree(d_input);
        if (d_output) cudaFree(d_output);
        if (stream) cudaStreamDestroy(stream);
    }
};

size_t volume(const nvinfer1::Dims& d, std::vector<int>& out_dims) {
    out_dims.clear();
    size_t v = 1;
    for (int i = 0; i < d.nbDims; ++i) {
        int dim = static_cast<int>(d.d[i]);
        out_dims.push_back(dim);
        if (dim <= 0) return 0;
        v *= static_cast<size_t>(dim);
    }
    return v;
}

}  // namespace

extern "C" {

int trt_version() {
    return static_cast<int>(getInferLibVersion());
}

void* trt_create(const char* engine_path, char* err_buf, int err_buf_len) {
    if (!engine_path || !engine_path[0]) {
        write_err(err_buf, err_buf_len, "Empty engine path");
        return nullptr;
    }

    cudaError_t init_ce = cudaSetDevice(0);
    if (init_ce != cudaSuccess) {
        write_err(err_buf, err_buf_len, std::string("cudaSetDevice(0) failed: ") + cudaGetErrorString(init_ce));
        return nullptr;
    }

    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        write_err(err_buf, err_buf_len, std::string("Cannot open engine file: ") + engine_path);
        return nullptr;
    }
    std::streamsize fsize = file.tellg();
    if (fsize <= 0) {
        write_err(err_buf, err_buf_len, std::string("Empty engine file: ") + engine_path);
        return nullptr;
    }
    file.seekg(0, std::ios::beg);
    std::vector<char> blob(static_cast<size_t>(fsize));
    if (!file.read(blob.data(), fsize)) {
        write_err(err_buf, err_buf_len, "Failed to read engine file bytes");
        return nullptr;
    }

    auto h = std::make_unique<TrtHandle>();
    h->runtime.reset(nvinfer1::createInferRuntime(g_logger));
    if (!h->runtime) {
        write_err(err_buf, err_buf_len, "createInferRuntime failed");
        return nullptr;
    }

    h->engine.reset(h->runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!h->engine) {
        write_err(
            err_buf,
            err_buf_len,
            "deserializeCudaEngine failed (engine must be built with the same TensorRT version & GPU architecture)"
        );
        return nullptr;
    }

    h->context.reset(h->engine->createExecutionContext());
    if (!h->context) {
        write_err(err_buf, err_buf_len, "createExecutionContext failed");
        return nullptr;
    }

#if NV_TENSORRT_MAJOR >= 10
    const int nb = h->engine->getNbIOTensors();
    for (int i = 0; i < nb; ++i) {
        const char* name = h->engine->getIOTensorName(i);
        auto mode = h->engine->getTensorIOMode(name);
        auto dtype = h->engine->getTensorDataType(name);
        if (dtype != nvinfer1::DataType::kFLOAT) {
            write_err(err_buf, err_buf_len, std::string("Expected FP32 I/O tensor for ") + name);
            return nullptr;
        }
        auto dims = h->engine->getTensorShape(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT && h->input_name.empty()) {
            h->input_name = name;
            h->input_elems = volume(dims, h->input_dims);
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT && h->output_name.empty()) {
            h->output_name = name;
            h->output_elems = volume(dims, h->output_dims);
        }
    }
    if (h->input_name.empty() || h->output_name.empty()) {
        write_err(err_buf, err_buf_len, "Engine must expose at least one FP32 input and one FP32 output tensor");
        return nullptr;
    }
#else
    const int nb = h->engine->getNbBindings();
    for (int i = 0; i < nb; ++i) {
        auto dtype = h->engine->getBindingDataType(i);
        if (dtype != nvinfer1::DataType::kFLOAT) {
            write_err(err_buf, err_buf_len, "Expected FP32 I/O bindings (build with trtexec --fp16, keeping default FP32 I/O)");
            return nullptr;
        }
        auto dims = h->engine->getBindingDimensions(i);
        if (h->engine->bindingIsInput(i) && h->input_binding_idx < 0) {
            h->input_binding_idx = i;
            h->input_elems = volume(dims, h->input_dims);
        } else if (!h->engine->bindingIsInput(i) && h->output_binding_idx < 0) {
            h->output_binding_idx = i;
            h->output_elems = volume(dims, h->output_dims);
        }
    }
    if (h->input_binding_idx < 0 || h->output_binding_idx < 0) {
        write_err(err_buf, err_buf_len, "Engine must expose at least one input and one output binding");
        return nullptr;
    }
#endif

    if (h->input_elems == 0 || h->output_elems == 0) {
        write_err(err_buf, err_buf_len, "Dynamic tensor dimensions are not supported; export static ONNX (batch=1)");
        return nullptr;
    }

    cudaError_t ce = cudaStreamCreate(&h->stream);
    if (ce != cudaSuccess) {
        write_err(err_buf, err_buf_len, std::string("cudaStreamCreate failed: ") + cudaGetErrorString(ce));
        return nullptr;
    }

    ce = cudaMalloc(&h->d_input, h->input_elems * sizeof(float));
    if (ce != cudaSuccess) {
        write_err(err_buf, err_buf_len, std::string("cudaMalloc(input) failed: ") + cudaGetErrorString(ce));
        return nullptr;
    }

    ce = cudaMalloc(&h->d_output, h->output_elems * sizeof(float));
    if (ce != cudaSuccess) {
        write_err(err_buf, err_buf_len, std::string("cudaMalloc(output) failed: ") + cudaGetErrorString(ce));
        return nullptr;
    }

#if NV_TENSORRT_MAJOR >= 10
    if (!h->context->setTensorAddress(h->input_name.c_str(), h->d_input) ||
        !h->context->setTensorAddress(h->output_name.c_str(), h->d_output)) {
        write_err(err_buf, err_buf_len, "setTensorAddress failed");
        return nullptr;
    }
#else
    h->bindings.assign(static_cast<size_t>(h->engine->getNbBindings()), nullptr);
    h->bindings[static_cast<size_t>(h->input_binding_idx)] = h->d_input;
    h->bindings[static_cast<size_t>(h->output_binding_idx)] = h->d_output;
#endif

    return static_cast<void*>(h.release());
}

int trt_get_input_shape(void* handle, int* dims_out, int max_dims) {
    if (!handle || !dims_out) return -1;
    auto* h = static_cast<TrtHandle*>(handle);
    int n = static_cast<int>(h->input_dims.size());
    int copy_n = n < max_dims ? n : max_dims;
    for (int i = 0; i < copy_n; ++i) dims_out[i] = h->input_dims[i];
    return n;
}

int trt_get_output_shape(void* handle, int* dims_out, int max_dims) {
    if (!handle || !dims_out) return -1;
    auto* h = static_cast<TrtHandle*>(handle);
    int n = static_cast<int>(h->output_dims.size());
    int copy_n = n < max_dims ? n : max_dims;
    for (int i = 0; i < copy_n; ++i) dims_out[i] = h->output_dims[i];
    return n;
}

// Direct cached-host synchronous inference (avoids Tegra/Jetson uncached cudaMallocHost read penalty!)
int trt_infer(
    void* handle,
    const float* input_f32,
    int input_elems,
    float* output_f32,
    int output_elems,
    char* err_buf,
    int err_buf_len
) {
    if (!handle || !input_f32 || !output_f32) {
        write_err(err_buf, err_buf_len, "Null pointer passed to trt_infer");
        return -1;
    }
    auto* h = static_cast<TrtHandle*>(handle);
    if (static_cast<size_t>(input_elems) != h->input_elems ||
        static_cast<size_t>(output_elems) != h->output_elems) {
        write_err(err_buf, err_buf_len, "Input/output element count mismatch");
        return -2;
    }

    std::lock_guard<std::mutex> lock(h->mu);

    cudaError_t ce = cudaSetDevice(0);
    if (ce != cudaSuccess) {
        write_err(err_buf, err_buf_len, std::string("cudaSetDevice(0) failed: ") + cudaGetErrorString(ce));
        return -3;
    }

    ce = cudaMemcpyAsync(
        h->d_input,
        input_f32,
        h->input_elems * sizeof(float),
        cudaMemcpyHostToDevice,
        h->stream
    );
    if (ce != cudaSuccess) {
        write_err(err_buf, err_buf_len, std::string("cudaMemcpyAsync H2D failed: ") + cudaGetErrorString(ce));
        return -3;
    }

#if NV_TENSORRT_MAJOR >= 10
    bool ok = h->context->enqueueV3(h->stream);
#else
    bool ok = h->context->enqueueV2(h->bindings.data(), h->stream, nullptr);
#endif
    if (!ok) {
        write_err(err_buf, err_buf_len, "TensorRT enqueue failed");
        return -4;
    }

    ce = cudaMemcpyAsync(
        output_f32,
        h->d_output,
        h->output_elems * sizeof(float),
        cudaMemcpyDeviceToHost,
        h->stream
    );
    if (ce != cudaSuccess) {
        write_err(err_buf, err_buf_len, std::string("cudaMemcpyAsync D2H failed: ") + cudaGetErrorString(ce));
        return -5;
    }

    ce = cudaStreamSynchronize(h->stream);
    if (ce != cudaSuccess) {
        write_err(err_buf, err_buf_len, std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(ce));
        return -6;
    }
    return 0;
}

int trt_infer_submit(
    void* handle,
    const float* input_f32,
    int input_elems,
    char* err_buf,
    int err_buf_len
) {
    if (!handle || !input_f32) {
        write_err(err_buf, err_buf_len, "Null pointer passed to trt_infer_submit");
        return -1;
    }
    auto* h = static_cast<TrtHandle*>(handle);
    if (static_cast<size_t>(input_elems) != h->input_elems) {
        write_err(err_buf, err_buf_len, "Input element count mismatch");
        return -2;
    }
    std::lock_guard<std::mutex> lock(h->mu);
    cudaError_t ce = cudaSetDevice(0);
    if (ce != cudaSuccess) {
        write_err(err_buf, err_buf_len, std::string("cudaSetDevice(0) failed: ") + cudaGetErrorString(ce));
        return -3;
    }
    ce = cudaMemcpyAsync(
        h->d_input, input_f32, h->input_elems * sizeof(float), cudaMemcpyHostToDevice, h->stream
    );
    if (ce != cudaSuccess) {
        write_err(err_buf, err_buf_len, std::string("cudaMemcpyAsync H2D failed: ") + cudaGetErrorString(ce));
        return -3;
    }
#if NV_TENSORRT_MAJOR >= 10
    bool ok = h->context->enqueueV3(h->stream);
#else
    bool ok = h->context->enqueueV2(h->bindings.data(), h->stream, nullptr);
#endif
    if (!ok) {
        write_err(err_buf, err_buf_len, "TensorRT enqueue failed");
        return -4;
    }
    return 0;
}

int trt_infer_wait(
    void* handle,
    float* output_f32,
    int output_elems,
    char* err_buf,
    int err_buf_len
) {
    if (!handle || !output_f32) {
        write_err(err_buf, err_buf_len, "Null pointer passed to trt_infer_wait");
        return -1;
    }
    auto* h = static_cast<TrtHandle*>(handle);
    if (static_cast<size_t>(output_elems) != h->output_elems) {
        write_err(err_buf, err_buf_len, "Output element count mismatch");
        return -2;
    }
    std::lock_guard<std::mutex> lock(h->mu);
    cudaError_t ce = cudaSetDevice(0);
    if (ce != cudaSuccess) {
        write_err(err_buf, err_buf_len, std::string("cudaSetDevice(0) failed: ") + cudaGetErrorString(ce));
        return -6;
    }
    ce = cudaMemcpyAsync(
        output_f32, h->d_output, h->output_elems * sizeof(float), cudaMemcpyDeviceToHost, h->stream
    );
    if (ce != cudaSuccess) {
        write_err(err_buf, err_buf_len, std::string("cudaMemcpyAsync D2H failed: ") + cudaGetErrorString(ce));
        return -5;
    }
    ce = cudaStreamSynchronize(h->stream);
    if (ce != cudaSuccess) {
        write_err(err_buf, err_buf_len, std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(ce));
        return -6;
    }
    return 0;
}

void trt_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<TrtHandle*>(handle);
}

}  // extern "C"
