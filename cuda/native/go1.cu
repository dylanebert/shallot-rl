#include <cuda.h>
#include <cuda_runtime.h>
#include <node_api.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
void check(napi_status status) {
    if (status != napi_ok) throw std::runtime_error("Invalid Go1 pointer probe argument");
}
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char *name = "CUDA driver error";
        cuGetErrorName(status, &name);
        throw std::runtime_error(name);
    }
}

template <napi_value (*Fn)(napi_env, napi_callback_info)>
napi_value guarded(napi_env env, napi_callback_info info) {
    try { return Fn(env, info); }
    catch (const std::exception &e) { napi_throw_error(env, nullptr, e.what()); return nullptr; }
}

CUdeviceptr address(napi_env env, napi_value value) {
    uint64_t ptr;
    bool exact;
    check(napi_get_value_bigint_uint64(env, value, &ptr, &exact));
    if (!ptr || !exact) throw std::runtime_error("Expected a nonzero device address");
    return ptr;
}

napi_value contexts(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value arg;
    check(napi_get_cb_info(env, info, &argc, &arg, nullptr, nullptr));
    if (argc != 1) throw std::runtime_error("Expected a device address");
    CUcontext owner, current;
    check(cuPointerGetAttribute(&owner, CU_POINTER_ATTRIBUTE_CONTEXT, address(env, arg)));
    check(cuCtxGetCurrent(&current));
    napi_value out, value;
    check(napi_create_array_with_length(env, 2, &out));
    check(napi_create_bigint_uint64(env, reinterpret_cast<uintptr_t>(owner), &value));
    check(napi_set_element(env, out, 0, value));
    check(napi_create_bigint_uint64(env, reinterpret_cast<uintptr_t>(current), &value));
    check(napi_set_element(env, out, 1, value));
    return out;
}

__global__ void copyWords(const uint32_t *source, uint32_t *out, size_t count) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = source[i];
}

napi_value readBodies(napi_env env, napi_callback_info info) {
    size_t argc = 2, count;
    napi_value args[2];
    check(napi_get_cb_info(env, info, &argc, args, nullptr, nullptr));
    if (argc != 2) throw std::runtime_error("Expected device address and destination");
    const auto ptr = address(env, args[0]);
    napi_typedarray_type type;
    void *out;
    check(napi_get_typedarray_info(env, args[1], &type, &count, &out, nullptr, nullptr));
    if (type != napi_uint32_array || !count) throw std::runtime_error("Expected body words");
    uint32_t *buffer;
    const size_t bytes = count * sizeof(*buffer);
    // Stream-ordered allocation, not a cudaMalloc that could serialize the producer.
    check(cudaMallocAsync(&buffer, bytes, cudaStreamLegacy));
    try {
        copyWords<<<(count + 255) / 256, 256, 0, cudaStreamLegacy>>>(
            reinterpret_cast<const uint32_t *>(ptr), buffer, count);
        check(cudaGetLastError());
        check(cudaMemcpy(out, buffer, bytes, cudaMemcpyDeviceToHost));
    } catch (...) {
        cudaFreeAsync(buffer, cudaStreamLegacy);
        throw;
    }
    check(cudaFreeAsync(buffer, cudaStreamLegacy));
    return args[1];
}

__global__ void fillTargets(float *out, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = (1 + i % 17) * 0.03125f;
}

napi_value writeTargets(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    check(napi_get_cb_info(env, info, &argc, args, nullptr, nullptr));
    if (argc != 2) throw std::runtime_error("Expected target address and count");
    uint32_t count;
    check(napi_get_value_uint32(env, args[1], &count));
    if (!count || count > 12u * 65535u) throw std::runtime_error("Invalid target count");
    fillTargets<<<(count + 255) / 256, 256, 0, cudaStreamLegacy>>>(
        reinterpret_cast<float *>(address(env, args[0])), count);
    check(cudaGetLastError());
    return args[1];
}
#include "forward-reward.cuh"
#include "go1-task.cuh"
#include "go1-binding.cuh"
#include "cartpole-task.cuh"
#include "humanoid-task.cuh"
#include "ant-task.cuh"
#include "berkeley-task.cuh"
#include "op3-task.cuh"
} // namespace

NAPI_MODULE_INIT() {
    napi_property_descriptor methods[] = {
        {"contexts", nullptr, guarded<contexts>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"readBodies", nullptr, guarded<readBodies>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"writeTargets", nullptr, guarded<writeTargets>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"createCartpole", nullptr, guarded<cartpole::create>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"cartpoleCommand", nullptr, guarded<cartpole::command>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"createAnt", nullptr, guarded<ant::create>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"antCommand", nullptr, guarded<ant::command>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"createBerkeley", nullptr, guarded<berkeley::create>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"berkeleyCommand", nullptr, guarded<berkeley::execute>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"createOp3", nullptr, guarded<op3::create>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"op3Command", nullptr, guarded<op3::execute>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"createHumanoid", nullptr, guarded<humanoid::create>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"humanoidCommand", nullptr, guarded<humanoid::command>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"createTask", nullptr, guarded<createTask>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"taskCommand", nullptr, guarded<taskCommand>, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, sizeof(methods)/sizeof(methods[0]), methods);
    return exports;
}
