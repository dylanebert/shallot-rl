// Brax 0.14.2 PPO update (shallot-rl's float64 reference) on cuBLASLt, as a Node-API addon.
// Matrices are row-major with Flax's [input, output] weights, the layout shallot-rl's
// parameters cross the host in. GEMMs use CUBLAS_COMPUTE_32F: float32, no TF32.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <node_api.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <map>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA(call)                                                                     \
    do {                                                                               \
        cudaError_t e = (call);                                                        \
        if (e != cudaSuccess) throw std::runtime_error(std::string(#call ": ") + cudaGetErrorString(e)); \
    } while (0)
#define LT(call)                                                                       \
    do {                                                                               \
        cublasStatus_t s = (call);                                                     \
        if (s != CUBLAS_STATUS_SUCCESS)                                                \
            throw std::runtime_error(std::string(#call ": cublas status ") + std::to_string(s)); \
    } while (0)

constexpr size_t WORKSPACE = 32 << 20;
constexpr int METRICS = 11;

// Row-major C[m,n] = op(A)[m,k] op(B)[k,n] + beta C, as column-major C^T = op(B)^T op(A)^T.
struct Gemm {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t a{}, b{}, c{};
    cublasLtMatmulHeuristicResult_t heuristic{};
    Gemm(cublasLtHandle_t lt, bool ta, bool tb, int m, int n, int k, float beta) {
        cublasOperation_t first = tb ? CUBLAS_OP_T : CUBLAS_OP_N, second = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
        LT(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &first, sizeof(first)));
        LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &second, sizeof(second)));
        LT(cublasLtMatrixLayoutCreate(&a, CUDA_R_32F, tb ? k : n, tb ? n : k, tb ? k : n));
        LT(cublasLtMatrixLayoutCreate(&b, CUDA_R_32F, ta ? m : k, ta ? k : m, ta ? m : k));
        LT(cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, n, m, n));
        cublasLtMatmulPreference_t preference;
        LT(cublasLtMatmulPreferenceCreate(&preference));
        size_t workspace = WORKSPACE;
        LT(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &workspace, sizeof(workspace)));
        int found = 0;
        LT(cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, c, preference, 1, &heuristic, &found));
        cublasLtMatmulPreferenceDestroy(preference);
        if (!found) throw std::runtime_error("cuBLASLt found no algorithm");
        this->beta = beta;
    }
    float beta;
    void run(cublasLtHandle_t lt, cudaStream_t stream, void* workspace, const float* A, const float* B,
             float* C) const {
        const float one = 1;
        LT(cublasLtMatmul(lt, op, &one, B, a, A, b, &beta, C, c, C, c, &heuristic.algo, workspace,
                          WORKSPACE, stream));
    }
    void destroy() {
        cublasLtMatrixLayoutDestroy(a);
        cublasLtMatrixLayoutDestroy(b);
        cublasLtMatrixLayoutDestroy(c);
        cublasLtMatmulDescDestroy(op);
    }
};

__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ float softplus(float x) { return fmaxf(x, 0.0f) + logf(1.0f + expf(-fabsf(x))); }
__device__ float jacobian(float x) { return 2.0f * (0.6931471805599453f - x - softplus(-2.0f * x)); }

// One block per channel; both passes center on the old mean, as Brax's running statistics.
__global__ void normalize(const float* rollout, int rows, int stride, float* mean, float* variance,
                          float* deviation, double count, int shardRows = 0, int gap = 0) {
    __shared__ double tree[1024];
    __shared__ double next;
    int channel = blockIdx.x, lane = threadIdx.x;
    double old = mean[channel], sum = 0;
    for (int r = lane; r < rows; r += blockDim.x) sum += rollout[(size_t)r * stride + (shardRows ? r / shardRows * gap : 0) + channel] - old;
    tree[lane] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (lane < s) tree[lane] += tree[lane + s];
        __syncthreads();
    }
    if (lane == 0) next = old + tree[0] / count;
    __syncthreads();
    double updated = next;
    sum = 0;
    for (int r = lane; r < rows; r += blockDim.x) {
        double x = rollout[(size_t)r * stride + (shardRows ? r / shardRows * gap : 0) + channel];
        sum += (x - old) * (x - updated);
    }
    __syncthreads();
    tree[lane] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (lane < s) tree[lane] += tree[lane + s];
        __syncthreads();
    }
    if (lane == 0) {
        double v = variance[channel] + tree[0];
        variance[channel] = (float)v;
        mean[channel] = (float)updated;
        deviation[channel] = (float)fmin(1e6, fmax(1e-6, sqrt(fmax(0.0, v) / count)));
    }
}

struct Shape {
    int o, a, t, trajectories, minibatches, epochs, n, b, row, v;
    float learningRate, discounting, gaeLambda, rewardScaling, maxGradNorm, clippingEpsilon, entropyCost;
};

// Minibatch rows [0,n) are samples, [n,n+b) the bootstrap observations of its trajectories.
__global__ void gather(Shape s, const float* rollout, const unsigned* perm, int epoch, int batch,
                       const float* mean, const float* deviation, float* input, int worlds = 0) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (size_t)(s.n + s.b) * s.o) return;
    int j = id % s.o, sample = id / s.o, sequence = sample / s.t, time = sample % s.t;
    if (sample >= s.n) sequence = sample - s.n, time = s.t;
    size_t index = perm[(size_t)epoch * s.trajectories + (size_t)batch * s.b + sequence];
    size_t offset;
    if (worlds) {
        size_t world = index % worlds;
        offset = ((index / worlds) * worlds * (s.t + 1) +
                  (time == s.t ? worlds * s.t + world : world * s.t + time)) * s.o + j;
    } else {
        offset = time == s.t ? (size_t)s.trajectories * s.t * s.row + index * s.o + j
                             : (index * s.t + time) * s.row + j;
    }
    input[id] = (rollout[offset] - mean[j]) / deviation[j];
}

// pre holds the unbiased GEMM output; the backward pass adds the bias again rather than
// the forward pass writing it back, a third less memory traffic.
__device__ float swish(float z) {
    float c = fmaxf(z, -120.0f);
    return c / (1.0f + expf(-c));
}
__global__ void activate(size_t count, int width, const float* bias, const float* pre, float* act, bool last) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    float z = pre[id] + bias[id % width];
    act[id] = last ? z : swish(z);
}

// The activation's backward pass, with the layer's bias gradient as a by-product: each
// block sums its CHUNK rows per column into partial, and columnSum adds the partials.
// 256 threads span 256 / width rows for the narrow layers; a 512-wide layer
// uses one lane per column.
// Under a single linear output unit, outputDelta and outputWeight stand in for the output
// layer's input gradient (their outer product), and weightPartial gathers its weight
// gradient from the recomputed activations, so neither GEMV runs.
constexpr int CHUNK = 64;
__global__ void swishBackward(int rows, int width, const float* bias, const float* pre, float* delta,
                              float* partial, const float* outputDelta, const float* outputWeight,
                              float* weightPartial) {
    __shared__ float tree[2][512];
    int lanes = blockDim.x / width, j = threadIdx.x % width, lane = threadIdx.x / width;
    int start = blockIdx.x * CHUNK, end = min(start + CHUNK, rows);
    float b = bias[j], w = outputDelta ? outputWeight[j] : 0, sum = 0, weightSum = 0;
    for (int r = start + lane; r < end; r += lanes) {
        size_t id = (size_t)r * width + j;
        float pz = pre[id] + b, incoming = outputDelta ? outputDelta[r] * w : delta[id];
        float z = fminf(fmaxf(pz, -120.0f), 20.0f), s = sigmoid(z);
        float d = incoming * (s + z * s * (1.0f - s));
        delta[id] = d;
        sum += d;
        if (outputDelta) weightSum += swish(pz) * outputDelta[r];
    }
    tree[0][threadIdx.x] = sum, tree[1][threadIdx.x] = weightSum;
    __syncthreads();
    if (lane) return;
    for (int l = 1; l < lanes; l++) sum += tree[0][l * width + j], weightSum += tree[1][l * width + j];
    partial[(size_t)blockIdx.x * width + j] = sum;
    if (outputDelta) weightPartial[(size_t)blockIdx.x * width + j] = weightSum;
}

// Reduce one CHUNK of output deltas, with adjacent lanes reading adjacent columns.
__global__ void outputBiasPartial(int rows, int width, const float* delta, float* partial) {
    __shared__ float sums[256];
    int j = blockIdx.y * blockDim.x + threadIdx.x;
    int lane = threadIdx.y, index = lane * blockDim.x + threadIdx.x;
    int start = blockIdx.x * CHUNK, end = min(start + CHUNK, rows);
    float sum = 0;
    if (j < width)
        for (int r = start + lane; r < end; r += blockDim.y)
            sum += delta[(size_t)r * width + j];
    sums[index] = sum;
    __syncthreads();
    if (lane || j >= width) return;
    for (int l = 1; l < blockDim.y; ++l) sum += sums[l * blockDim.x + threadIdx.x];
    partial[(size_t)blockIdx.x * width + j] = sum;
}

// One block per column.
__global__ void columnSum(int chunks, int width, const float* partial, float* out) {
    __shared__ double tree[128];
    int j = blockIdx.x, lane = threadIdx.x;
    double sum = 0;
    for (int c = lane; c < chunks; c += 128) sum += partial[(size_t)c * width + j];
    tree[lane] = sum;
    __syncthreads();
    for (int stride = 64; stride > 0; stride /= 2) {
        if (lane < stride) tree[lane] += tree[lane + stride];
        __syncthreads();
    }
    if (!lane) out[j] = (float)tree[0];
}

__global__ void gae(Shape s, const float* rollout, const unsigned* perm, int epoch, int batch,
                    const float* value, float* returns, float* advantage) {
    int sequence = blockIdx.x * blockDim.x + threadIdx.x;
    if (sequence >= s.b) return;
    size_t index = perm[(size_t)epoch * s.trajectories + (size_t)batch * s.b + sequence];
    float carry = 0, nextValue = value[s.n + sequence], nextReturn = nextValue;
    for (int time = s.t - 1; time >= 0; time--) {
        int sample = sequence * s.t + time;
        const float* r = rollout + (index * s.t + time) * s.row + s.o + s.a;
        float reward = s.rewardScaling * r[1], mask = 1.0f - r[3];
        float continuation = 1.0f - (1.0f - r[2]) * mask, v = value[sample];
        float delta = (reward + s.discounting * continuation * nextValue - v) * mask;
        carry = delta + s.discounting * continuation * mask * s.gaeLambda * carry;
        float result = carry + v;
        returns[sample] = result;
        advantage[sample] = (reward + s.discounting * continuation * nextReturn - v) * mask;
        nextValue = v;
        nextReturn = result;
    }
}

// One block: advantage mean and deviation over the minibatch.
__global__ void moments(int n, const float* advantage, double* stats) {
    __shared__ double tree[1024];
    int lane = threadIdx.x;
    double sum = 0;
    for (int i = lane; i < n; i += blockDim.x) sum += advantage[i];
    tree[lane] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (lane < s) tree[lane] += tree[lane + s];
        __syncthreads();
    }
    double mean = tree[0] / n;
    __syncthreads();
    sum = 0;
    for (int i = lane; i < n; i += blockDim.x) sum += (advantage[i] - mean) * (advantage[i] - mean);
    tree[lane] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (lane < s) tree[lane] += tree[lane + s];
        __syncthreads();
    }
    if (lane == 0) stats[0] = mean, stats[1] = sqrt(tree[0] / n) + 1e-8;
}

// Clipped surrogate, value and entropy terms per sample, and their output deltas.
// shallot-rl's entropy generator (iteration.ts, entropyNoise in its reference): the draw at
// flat index e over [epoch, minibatch, sample, action] is gaussian(e ^ hash(noiseKey)).
static __host__ __device__ uint32_t hash(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}
__device__ float uniform(uint32_t x) { return ((float)(hash(x) >> 8) + 0.5f) / 16777216.0f; }
__device__ float gaussian(uint32_t x) {
    return sqrtf(-2.0f * logf(uniform(x))) * cosf(6.28318530718f * uniform(x ^ 0xa511e9b3u));
}
// Draws [first, first + count); key is hash(noiseKey).
__global__ void drawNoise(uint32_t count, uint32_t first, uint32_t key, float* out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = gaussian((first + i) ^ key);
}

__device__ double warpSum(double x) {
    for (int offset = 16; offset > 0; offset /= 2) x += __shfl_xor_sync(0xffffffff, x, offset);
    return x;
}

// One warp per sample, its lanes over the actions.
// The entropy draws come from key, hash(noiseKey), rather than a buffer.
__global__ void loss(Shape s, const float* rollout, uint32_t key, const unsigned* perm, int epoch,
                     int batch, int global, const double* stats, const float* logits, const float* value,
                     const float* returns, float* advantage, float* policyDelta, float* valueDelta,
                     float* terms) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (i >= s.n) return;
    int a = s.a;
    float adv = (float)((advantage[i] - stats[0]) / stats[1]);
    size_t index = perm[(size_t)epoch * s.trajectories + (size_t)batch * s.b + i / s.t];
    const float* r = rollout + (index * s.t + i % s.t) * s.row;
    const float* out = logits + (size_t)i * 2 * a;
    uint32_t draws = (uint32_t)(((size_t)global * s.n + i) * a);
    double logProb = 0, entropy = 0;  // the lanes' tree sum in double, nearer the reference than float
    for (int j = lane; j < a; j += 32) {
        float mu = out[j], scale = softplus(out[a + j]) + 0.001f, raw = r[s.o + j];
        float x = raw / scale - mu / scale;
        logProb += -0.5f * x * x - 0.9189385332046727f - logf(scale) - jacobian(raw);
        entropy += 1.4189385332046727f + logf(scale) + jacobian(mu + scale * gaussian((draws + j) ^ key));
    }
    logProb = warpSum(logProb), entropy = warpSum(entropy);
    float ratio = expf((float)logProb - r[s.o + a]);
    float n = s.n;
    float error = value[i] - returns[i];
    float lower = 1.0f - s.clippingEpsilon, upper = 1.0f + s.clippingEpsilon;
    if (!lane) {
        advantage[i] = adv;
        terms[i * 3] = -fminf(ratio * adv, fminf(fmaxf(ratio, lower), upper) * adv) / n;
        terms[i * 3 + 1] = 0.25f * error * error / n;
        terms[i * 3 + 2] = -s.entropyCost * (float)entropy / n;
        valueDelta[i] = 0.5f * error / n;
    }
    bool active = (adv >= 0 && ratio <= upper) || (adv < 0 && ratio >= lower);
    float coefficient = active ? -adv * ratio / n : 0.0f;
    float* d = policyDelta + (size_t)i * 2 * a;
    for (int j = lane; j < a; j += 32) {
        float mu = out[j], scale = softplus(out[a + j]) + 0.001f, diff = r[s.o + j] - mu;
        float z = gaussian((draws + j) ^ key), t = tanhf(mu + scale * z);
        d[j] = coefficient * diff / (scale * scale) + 2.0f * s.entropyCost * t / n;
        d[a + j] = (coefficient * (diff * diff / (scale * scale * scale) - 1.0f / scale) +
                    s.entropyCost * (2.0f * t * z - 1.0f / scale) / n) *
                   sigmoid(out[a + j]);
    }
}

// Loss sums and Brax's distribution sums and extrema over a span of a minibatch's samples.
struct Summary {
    double sums[6];  // policy, value and entropy terms, KL, scale and location
    float extrema[4];  // scale max and min, location max and min
    __device__ void identity() {
        for (double& x : sums) x = 0;
        extrema[0] = extrema[2] = -1e30f, extrema[1] = extrema[3] = 1e30f;
    }
    __device__ void combine(const Summary& o) {
        for (int c = 0; c < 6; c++) sums[c] += o.sums[c];
        extrema[0] = fmaxf(extrema[0], o.extrema[0]), extrema[1] = fminf(extrema[1], o.extrema[1]);
        extrema[2] = fmaxf(extrema[2], o.extrema[2]), extrema[3] = fminf(extrema[3], o.extrema[3]);
    }
};
constexpr int SUMMARY = 256;
__device__ void reduce(Summary* tree, Summary own) {
    int lane = threadIdx.x;
    tree[lane] = own;
    __syncthreads();
    for (int stride = SUMMARY / 2; stride > 0; stride /= 2) {
        if (lane < stride) tree[lane].combine(tree[lane + stride]);
        __syncthreads();
    }
}

// One thread per sample and action, one partial Summary per block.
__global__ void summarize(Shape s, const float* rollout, const unsigned* perm, int epoch, int batch,
                          const float* logits, const float* terms, Summary* partials) {
    __shared__ Summary tree[SUMMARY];
    int e = blockIdx.x * SUMMARY + threadIdx.x, a = s.a, i = e / a, j = e % a;
    Summary own;
    own.identity();
    if (i < s.n) {
        if (!j)
            for (int c = 0; c < 3; c++) own.sums[c] = terms[i * 3 + c];
        size_t index = perm[(size_t)epoch * s.trajectories + (size_t)batch * s.b + i / s.t];
        const float* old = rollout + (size_t)s.trajectories * s.t * s.row + (size_t)s.trajectories * s.o +
                           (index * s.t + i % s.t) * 2 * a;
        float loc = logits[(size_t)i * 2 * a + j], scale = softplus(logits[(size_t)i * 2 * a + a + j]) + 0.001f;
        float oldScale = softplus(old[a + j]) + 0.001f, gap = old[j] - loc;
        own.sums[3] = logf(scale / oldScale + 1e-5f) + (oldScale * oldScale + gap * gap) / (2.0f * scale * scale) - 0.5f;
        own.sums[4] = scale, own.sums[5] = loc;
        own.extrema[0] = own.extrema[1] = scale, own.extrema[2] = own.extrema[3] = loc;
    }
    reduce(tree, own);
    if (threadIdx.x == 0) partials[blockIdx.x] = tree[0];
}

// One block: the partials' loss terms and metrics, averaged over minibatches.
__global__ void finish(Shape s, int count, int global, const Summary* partials, float* lossTerms,
                       float* metrics) {
    __shared__ Summary tree[SUMMARY];
    Summary own;
    own.identity();
    for (int p = threadIdx.x; p < count; p += SUMMARY) own.combine(partials[p]);
    reduce(tree, own);
    if (threadIdx.x == 0) {
        const Summary& t = tree[0];
        double na = (double)s.n * s.a;
        float total = (float)(t.sums[0] + t.sums[1] + t.sums[2]);
        float out[METRICS] = {total,
                              (float)t.sums[0],
                              (float)t.sums[1],
                              (float)t.sums[2],
                              (float)(t.sums[3] / s.n),
                              (float)(t.sums[4] / na),
                              t.extrema[0],
                              t.extrema[1],
                              (float)(t.sums[5] / na),
                              t.extrema[2],
                              t.extrema[3]};
        for (int c = 0; c < 4; c++) lossTerms[c] = out[c];
        for (int c = 0; c < METRICS; c++) {
            float previous = global ? metrics[c] : 0.0f;
            metrics[c] = previous + (out[c] - previous) / (float)(global + 1);
        }
    }
}

// The global gradient norm in two passes: CLIP blocks each sum a grid-strided share of the
// squares into partial, then one block sums the partials into the clip scale. One block
// over every parameter left the device nearly idle (36 ms of Go1's 128 minibatches).
constexpr int CLIP = 160;
__global__ void clipPartial(size_t count, const float* gradient, double* partial) {
    __shared__ double tree[256];
    int lane = threadIdx.x;
    double sum = 0;
    for (size_t i = (size_t)blockIdx.x * 256 + lane; i < count; i += (size_t)CLIP * 256) {
        double g = gradient[i];
        sum += g * g;
    }
    tree[lane] = sum;
    __syncthreads();
    for (int step = 128; step > 0; step /= 2) {
        if (lane < step) tree[lane] += tree[lane + step];
        __syncthreads();
    }
    if (!lane) partial[blockIdx.x] = tree[0];
}
__global__ void clipScale(const double* partial, float limit, double* scale) {
    __shared__ double tree[256];
    int lane = threadIdx.x;
    tree[lane] = lane < CLIP ? partial[lane] : 0;
    __syncthreads();
    for (int step = 128; step > 0; step /= 2) {
        if (lane < step) tree[lane] += tree[lane + step];
        __syncthreads();
    }
    if (!lane) *scale = limit / fmax((double)limit, sqrt(tree[0]));
}

__global__ void adam(size_t count, float* gradient, float* parameters, float* first, float* second,
                     float firstCorrection, float secondCorrection, float learningRate, const double* scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float g = gradient[i];
    if (scale) gradient[i] = g *= (float)*scale;
    float m = 0.9f * first[i] + 0.1f * g, v = 0.999f * second[i] + 0.001f * g * g;
    parameters[i] -= learningRate * (m / firstCorrection) / (sqrtf(v / secondCorrection) + 1e-8f);
    first[i] = m, second[i] = v;
}

template <typename T>
T* device(size_t count) {
    T* p = nullptr;
    CUDA(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)));
    CUDA(cudaMemset(p, 0, std::max<size_t>(count, 1) * sizeof(T)));
    return p;
}
static unsigned blocks(size_t count, int width = 256) { return (unsigned)((count + width - 1) / width); }

#include "actor.cuh"

struct Layer {
    std::string name;
    int input, width;
    size_t weight, bias;
    float *pre, *act, *delta;
    Gemm *forward, *weightGradient, *biasGradient, *inputGradient;
};

struct Learner {
    Shape s{};
    std::vector<Layer> policy, value;
    size_t parameters = 0;
    float *weights, *gradient, *first, *second, *mean, *variance, *deviation;
    float *criticRows{}, *criticInput{}, *criticMean{}, *criticVariance{}, *criticDeviation{};
    int worlds = 0;
    float *rollout, *input, *returns, *advantage, *terms, *lossTerms, *metrics, *ones;
    unsigned* perm;
    double *stats, *clipPartials;
    Summary* partials;
    float* columns;
    size_t rolloutSize, permSize;
    uint32_t noiseKey = 0;
    uint64_t count = 0;
    uint32_t step = 0;
    cublasLtHandle_t lt;
    cudaStream_t stream;
    cudaEvent_t acted;
    void* workspace;
    std::vector<Gemm*> gemms;
    // SHALLOT_RL_CUDA_PROFILE=1: an event before each launch, the last update's GPU ms per label.
    bool profiling = getenv("SHALLOT_RL_CUDA_PROFILE") != nullptr;
    std::vector<cudaEvent_t> events;
    std::vector<std::string> labels;
    std::map<std::string, double> profile;
    std::map<std::string, int> launches;
    void mark(const std::string& label) {
        if (!profiling) return;
        if (labels.size() == events.size()) {
            cudaEvent_t event;
            CUDA(cudaEventCreate(&event));
            events.push_back(event);
        }
        CUDA(cudaEventRecord(events[labels.size()], stream));
        labels.push_back(label);
    }
    static double since(std::chrono::steady_clock::time_point start) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }

    Gemm* gemm(bool ta, bool tb, int m, int n, int k, float beta = 0) {
        gemms.push_back(new Gemm(lt, ta, tb, m, n, k, beta));
        return gemms.back();
    }
    std::vector<Layer> network(const char* name, const std::vector<int>& hidden, int output, int samples, int inputs) {
        std::vector<int> sizes{inputs};
        sizes.insert(sizes.end(), hidden.begin(), hidden.end());
        sizes.push_back(output);
        std::vector<Layer> layers;
        for (size_t i = 1; i < sizes.size(); i++) {
            Layer l{std::string(name) + "." + std::to_string(i - 1), sizes[i - 1], sizes[i]};
            l.weight = parameters;
            parameters += (size_t)l.input * l.width;
            l.bias = parameters;
            parameters += l.width;
            layers.push_back(l);
        }
        for (size_t i = 0; i < layers.size(); i++) {
            Layer& l = layers[i];
            size_t cells = (size_t)samples * l.width;
            l.pre = device<float>(cells), l.act = device<float>(cells), l.delta = device<float>(cells);
            l.forward = gemm(false, false, samples, l.width, l.input);
            l.weightGradient = gemm(true, false, l.input, l.width, s.n);
            if (i + 1 < layers.size() && 256 % l.width && l.width != 512)
                throw std::runtime_error("hidden layer widths must divide 256 or equal 512");
            l.inputGradient = i ? gemm(false, true, s.n, l.input, l.width) : nullptr;
        }
        return layers;
    }
    Learner(Shape shape, const std::vector<int>& p, const std::vector<int>& v) : s(shape) {
        LT(cublasLtCreate(&lt));
        CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA(cudaEventCreateWithFlags(&acted, cudaEventDisableTiming));
        CUDA(cudaMalloc(&workspace, WORKSPACE));
        policy = network("policy", p, 2 * s.a, s.n, s.o);
        value = network("value", v, 1, s.n + s.b, s.v ? s.v : s.o);
        value.back().biasGradient = gemm(false, false, 1, value.back().width, s.n);
        if (s.v) {
            criticRows = device<float>((size_t)s.trajectories * (s.t + 1) * s.v);
            criticInput = device<float>((size_t)(s.n + s.b) * s.v);
            criticMean = device<float>(s.v), criticVariance = device<float>(s.v), criticDeviation = device<float>(s.v);
        }
        weights = device<float>(parameters), gradient = device<float>(parameters);
        first = device<float>(parameters), second = device<float>(parameters);
        mean = device<float>(s.o), variance = device<float>(s.o), deviation = device<float>(s.o);
        size_t samples = (size_t)s.trajectories * s.t;
        rolloutSize = samples * s.row + (size_t)s.trajectories * s.o + samples * 2 * s.a;
        permSize = (size_t)s.epochs * s.trajectories;
        rollout = device<float>(rolloutSize), perm = device<unsigned>(permSize);
        input = device<float>((size_t)(s.n + s.b) * s.o);
        returns = device<float>(s.n), advantage = device<float>(s.n), terms = device<float>((size_t)s.n * 3);
        lossTerms = device<float>(4), metrics = device<float>(METRICS), stats = device<double>(2);
        clipPartials = device<double>(CLIP);
        partials = device<Summary>(blocks((size_t)s.n * s.a, SUMMARY));
        columns = device<float>((size_t)((s.n + CHUNK - 1) / CHUNK) * std::max(1024, policy.back().width));
        std::vector<float> one(s.n, 1.0f);
        ones = device<float>(s.n);
        CUDA(cudaMemcpy(ones, one.data(), s.n * sizeof(float), cudaMemcpyHostToDevice));
    }
    void forward(std::vector<Layer>& net, int samples, const float* x) {
        for (size_t i = 0; i < net.size(); i++) {
            Layer& l = net[i];
            mark(l.name + " forward gemm");
            l.forward->run(lt, stream, workspace, x, weights + l.weight, l.pre);
            size_t cells = (size_t)samples * l.width;
            mark(l.name + " activate");
            activate<<<blocks(cells), 256, 0, stream>>>(cells, l.width, weights + l.bias, l.pre, l.act,
                                                        i + 1 == net.size());
            x = l.act;
        }
    }
    void backward(std::vector<Layer>& net, const float* x0) {
        for (size_t i = net.size(); i-- > 0;) {
            Layer& l = net[i];
            const float* x = i ? net[i - 1].act : x0;
            bool unit = i && i + 1 == net.size() && l.width == 1;  // fused into the swish backward below
            if (!unit) {
                mark(l.name + " weight gradient gemm");
                l.weightGradient->run(lt, stream, workspace, x, l.delta, gradient + l.weight);
            }
            int chunks = (s.n + CHUNK - 1) / CHUNK;
            if (i + 1 == net.size()) {
                if (&net == &policy) {
                    int columnsPerBlock = std::min(256, l.width);
                    dim3 grid(chunks, (l.width + columnsPerBlock - 1) / columnsPerBlock);
                    dim3 lanes(columnsPerBlock, std::min(CHUNK, 256 / columnsPerBlock));
                    mark(l.name + " bias gradient partial");
                    outputBiasPartial<<<grid, lanes, 0, stream>>>(s.n, l.width, l.delta, columns);
                    mark(l.name + " bias gradient sum");
                    columnSum<<<l.width, 128, 0, stream>>>(chunks, l.width, columns, gradient + l.bias);
                } else {
                    mark(l.name + " bias gradient gemm");
                    l.biasGradient->run(lt, stream, workspace, ones, l.delta, gradient + l.bias);
                }
            }
            if (i) {
                Layer& previous = net[i - 1];
                if (!unit) {
                    mark(l.name + " input gradient gemm");
                    l.inputGradient->run(lt, stream, workspace, l.delta, weights + l.weight, previous.delta);
                }
                mark(previous.name + " swish backward");
                swishBackward<<<chunks, std::max(256, previous.width), 0, stream>>>(
                    s.n, previous.width, weights + previous.bias, previous.pre, previous.delta, columns,
                    unit ? l.delta : nullptr, weights + l.weight, columns + (size_t)chunks * 512);
                mark(previous.name + " bias gradient sum");
                columnSum<<<previous.width, 128, 0, stream>>>(chunks, previous.width, columns,
                                                              gradient + previous.bias);
                if (unit) {
                    mark(l.name + " unit weight gradient sum");
                    columnSum<<<previous.width, 128, 0, stream>>>(chunks, previous.width,
                                                                  columns + (size_t)chunks * 512,
                                                                  gradient + l.weight);
                }
            }
        }
    }
    void waitForRollout() {
        CUDA(cudaEventRecord(acted, cudaStreamLegacy));
        CUDA(cudaStreamWaitEvent(stream, acted, 0));
    }
    void update() {
        size_t rows = (size_t)s.trajectories * s.t;
        count += rows;
        labels.clear();
        auto start = std::chrono::steady_clock::now();
        mark("normalize");
        normalize<<<s.o, 1024, 0, stream>>>(rollout, (int)rows, s.row, mean, variance, deviation, (double)count);
        if (s.v) mark("critic normalize");
        if (s.v) normalize<<<s.v, 1024, 0, stream>>>(criticRows, (int)rows, s.v, criticMean, criticVariance,
                                                          criticDeviation, (double)count, worlds * s.t, worlds * s.v);
        for (int epoch = 0; epoch < s.epochs; epoch++)
            for (int batch = 0; batch < s.minibatches; batch++) {
                int global = epoch * s.minibatches + batch;
                size_t cells = (size_t)(s.n + s.b) * s.o;
                mark("gather");
                gather<<<blocks(cells), 256, 0, stream>>>(s, rollout, perm, epoch, batch, mean, deviation, input);
                forward(policy, s.n, input);
                if (s.v) {
                    Shape critic = s;
                    critic.o = s.v;
                    mark("critic gather");
                    gather<<<blocks((size_t)(s.n + s.b) * s.v), 256, 0, stream>>>(
                        critic, criticRows, perm, epoch, batch, criticMean, criticDeviation, criticInput, worlds);
                }
                forward(value, s.n + s.b, s.v ? criticInput : input);
                const float* baseline = value.back().act;
                mark("gae");
                gae<<<blocks(s.b), 256, 0, stream>>>(s, rollout, perm, epoch, batch, baseline, returns, advantage);
                mark("moments");
                moments<<<1, 1024, 0, stream>>>(s.n, advantage, stats);
                mark("loss");
                loss<<<blocks((size_t)s.n * 32), 256, 0, stream>>>(s, rollout, hash(noiseKey), perm, epoch, batch, global, stats,
                                                      policy.back().act, baseline, returns, advantage,
                                                      policy.back().delta, value.back().delta, terms);
                mark("summarize");
                summarize<<<blocks((size_t)s.n * s.a, SUMMARY), SUMMARY, 0, stream>>>(s, rollout, perm, epoch, batch,
                                                                         policy.back().act, terms, partials);
                mark("finish");
                finish<<<1, SUMMARY, 0, stream>>>(s, (int)blocks((size_t)s.n * s.a, SUMMARY), global, partials, lossTerms,
                                                  metrics);
                backward(policy, input);
                backward(value, s.v ? criticInput : input);
                step = std::min<uint32_t>(step + 1, 2147483647u);
                if (s.maxGradNorm) {
                    mark("clip norm");
                    clipPartial<<<CLIP, 256, 0, stream>>>(parameters, gradient, clipPartials);
                    clipScale<<<1, 256, 0, stream>>>(clipPartials, s.maxGradNorm, stats);
                }
                mark("adam");
                adam<<<blocks(parameters), 256, 0, stream>>>(parameters, gradient, weights, first, second,
                                                            (float)(1 - std::pow(0.9, step)),
                                                            (float)(1 - std::pow(0.999, step)), s.learningRate,
                                                            s.maxGradNorm ? stats : nullptr);
            }
        mark("end");
        CUDA(cudaGetLastError());
        double enqueue = since(start);
        CUDA(cudaStreamSynchronize(stream));
        if (!profiling) return;
        for (auto it = profile.begin(); it != profile.end();)
            it = it->first.rfind("host ", 0) == 0 ? std::next(it) : profile.erase(it);
        launches.clear();
        for (size_t i = 0; i + 1 < labels.size(); i++) {
            float ms;
            CUDA(cudaEventElapsedTime(&ms, events[i], events[i + 1]));
            profile[labels[i]] += ms;
            launches[labels[i]]++;
        }
        profile["host enqueue"] = enqueue;
        profile["host update"] = since(start);
    }
    void act(int worlds, const float* observations, int stride, float* actions, float* output,
             ActorRows layout, ActorNoise noise) {
        for (int first = 0; first < worlds;) {
            int rows = std::min(std::min(s.n, worlds - first), 65535 * ACTOR_TILE);
            actorInput<<<blocks(size_t(rows) * s.o), 256, 0, cudaStreamLegacy>>>(
                rows, s.o, stride, observations + size_t(first) * stride, mean, deviation, input);
            const float* x = input;
            for (const Layer& layer : policy) {
                dim3 threads(ACTOR_TILE, ACTOR_TILE);
                dim3 tiles(blocks(layer.width, ACTOR_TILE), blocks(rows, ACTOR_TILE));
                actorDense<<<tiles, threads, 0, cudaStreamLegacy>>>(
                    rows, layer.input, layer.width, x, weights + layer.weight, weights + layer.bias,
                    &layer != &policy.back(), layer.pre);
                x = layer.pre;  // Leave the last update's logits (policy.back().act) intact.
            }
            actorSample<<<blocks(rows), 256, 0, cudaStreamLegacy>>>(rows, s.a, first, x, noise, actions, output, layout);
            first += rows;
        }
        CUDA(cudaGetLastError());
    }

    ~Learner() {
        for (Gemm* g : gemms) g->destroy(), delete g;
        for (cudaEvent_t e : events) cudaEventDestroy(e);
        for (auto* net : {&policy, &value})
            for (Layer& l : *net) cudaFree(l.pre), cudaFree(l.act), cudaFree(l.delta);
        for (void* p : std::vector<void*>{weights, gradient, first, second, mean, variance, deviation, rollout,
                                          perm, input, returns, advantage, terms, lossTerms, metrics,
                                          stats, clipPartials, partials, columns, ones, workspace, criticRows, criticInput,
                                          criticMean, criticVariance, criticDeviation})
            cudaFree(p);
        cudaEventDestroy(acted);
        cudaStreamDestroy(stream);
        cublasLtDestroy(lt);
    }
};

// ---- Node-API ----
#define NAPI(call)                                                       \
    do {                                                                 \
        if ((call) != napi_ok) throw std::runtime_error("napi: " #call); \
    } while (0)

static napi_value property(napi_env env, napi_value object, const char* name) {
    napi_value value;
    NAPI(napi_get_named_property(env, object, name, &value));
    return value;
}
static int integer(napi_env env, napi_value value) {
    int32_t result;
    NAPI(napi_get_value_int32(env, value, &result));
    return result;
}
static std::vector<int> integers(napi_env env, napi_value array) {
    uint32_t length;
    NAPI(napi_get_array_length(env, array, &length));
    std::vector<int> result(length);
    for (uint32_t i = 0; i < length; i++) {
        napi_value element;
        NAPI(napi_get_element(env, array, i, &element));
        result[i] = integer(env, element);
    }
    return result;
}
// A typed array's bytes; throws unless it holds exactly `bytes` when given.
static void* bytesOf(napi_env env, napi_value value, size_t* length, size_t bytes = SIZE_MAX) {
    napi_typedarray_type type;
    size_t count, offset;
    void* data;
    napi_value buffer;
    NAPI(napi_get_typedarray_info(env, value, &type, &count, &data, &buffer, &offset));
    *length = count * 4;
    if (bytes != SIZE_MAX && *length != bytes) throw std::runtime_error("typed array has the wrong length");
    return data;
}
static void upload(napi_env env, napi_value value, void* target, size_t bytes) {
    size_t length;
    void* data = bytesOf(env, value, &length, bytes);
    CUDA(cudaMemcpy(target, data, bytes, cudaMemcpyHostToDevice));
}
static napi_value download(napi_env env, const void* source, size_t count, napi_typedarray_type type) {
    void* data;
    napi_value buffer, array;
    NAPI(napi_create_arraybuffer(env, count * 4, &data, &buffer));
    CUDA(cudaMemcpy(data, source, count * 4, cudaMemcpyDeviceToHost));
    NAPI(napi_create_typedarray(env, type, count, buffer, 0, &array));
    return array;
}
static napi_value hostArray(napi_env env, const void* source, size_t count, napi_typedarray_type type) {
    void* data;
    napi_value buffer, array;
    NAPI(napi_create_arraybuffer(env, count * 4, &data, &buffer));
    memcpy(data, source, count * 4);
    NAPI(napi_create_typedarray(env, type, count, buffer, 0, &array));
    return array;
}
template <size_t N, size_t Minimum = N>
static std::vector<napi_value> arguments(napi_env env, napi_callback_info info) {
    size_t argc = N;
    std::vector<napi_value> argv(N);
    NAPI(napi_get_cb_info(env, info, &argc, argv.data(), nullptr, nullptr));
    if (argc < Minimum) throw std::runtime_error("wrong argument count");
    return argv;
}
static bool isUndefined(napi_env env, napi_value value) {
    if (!value) return true;
    napi_valuetype type;
    NAPI(napi_typeof(env, value, &type));
    return type == napi_undefined;
}

static Learner* unwrap(napi_env env, napi_value value) {
    void* learner;
    NAPI(napi_get_value_external(env, value, &learner));
    if (!learner) throw std::runtime_error("learner was disposed");
    return (Learner*)learner;
}
template <typename F>
static napi_value guard(napi_env env, F body) {
    try {
        return body();
    } catch (const std::exception& e) {
        napi_throw_error(env, nullptr, e.what());
        return nullptr;
    }
}

// gemm(a, b, m, n, k, transposeA, transposeB): row-major float32 C[m,n], the binding's narrow check.
static napi_value Gemm_(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto argv = arguments<7>(env, info);
        int m = integer(env, argv[2]), n = integer(env, argv[3]), k = integer(env, argv[4]);
        bool ta, tb;
        NAPI(napi_get_value_bool(env, argv[5], &ta));
        NAPI(napi_get_value_bool(env, argv[6], &tb));
        cublasLtHandle_t lt;
        LT(cublasLtCreate(&lt));
        float *A = device<float>((size_t)m * k), *B = device<float>((size_t)k * n), *C = device<float>((size_t)m * n);
        void* workspace;
        CUDA(cudaMalloc(&workspace, WORKSPACE));
        upload(env, argv[0], A, (size_t)m * k * 4);
        upload(env, argv[1], B, (size_t)k * n * 4);
        Gemm g(lt, ta, tb, m, n, k, 0);
        g.run(lt, 0, workspace, A, B, C);
        CUDA(cudaDeviceSynchronize());
        napi_value result = download(env, C, (size_t)m * n, napi_float32_array);
        g.destroy();
        cudaFree(A), cudaFree(B), cudaFree(C), cudaFree(workspace);
        cublasLtDestroy(lt);
        return result;
    });
}

// create(shape, state): state carries weights, mean, variance, deviation, counters and optional moments.
static napi_value Create(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto argv = arguments<2>(env, info);
        napi_value shape = argv[0], state = argv[1];
        Shape s{};
        s.o = integer(env, property(env, shape, "observations"));
        bool hasValue;
        NAPI(napi_has_named_property(env, shape, "valueObservations", &hasValue));
        if (hasValue) s.v = integer(env, property(env, shape, "valueObservations"));
        s.a = integer(env, property(env, shape, "actions"));
        s.t = integer(env, property(env, shape, "steps"));
        s.trajectories = integer(env, property(env, shape, "trajectories"));
        s.minibatches = integer(env, property(env, shape, "minibatches"));
        s.epochs = integer(env, property(env, shape, "epochs"));
        auto coefficient = [&](const char* name, float fallback) {
            napi_valuetype type;
            auto value = property(env, shape, name);
            NAPI(napi_typeof(env, value, &type));
            if (type == napi_undefined) return fallback;
            double number;
            NAPI(napi_get_value_double(env, value, &number));
            return (float)number;
        };
        s.learningRate = coefficient("learningRate", 0.001f);
        s.discounting = coefficient("discounting", 0.995f);
        s.gaeLambda = coefficient("gaeLambda", 0.95f);
        s.rewardScaling = coefficient("rewardScaling", 10.0f);
        s.maxGradNorm = coefficient("maxGradNorm", 0.0f);
        s.clippingEpsilon = coefficient("clippingEpsilon", 0.3f);
        s.entropyCost = coefficient("entropyCost", 0.01f);
        if (s.o <= 0 || s.a <= 0 || s.t <= 0 || s.epochs <= 0 || s.minibatches <= 0 ||
            s.trajectories % s.minibatches)
            throw std::runtime_error("invalid PPO shape");
        s.b = s.trajectories / s.minibatches, s.n = s.b * s.t, s.row = s.o + s.a + 4;
        auto* learner = new Learner(s, integers(env, property(env, shape, "policy")),
                                    integers(env, property(env, shape, "value")));
        try {
            size_t P = learner->parameters * 4, O = s.o * 4;
            upload(env, property(env, state, "weights"), learner->weights, P);
            upload(env, property(env, state, "mean"), learner->mean, O);
            upload(env, property(env, state, "variance"), learner->variance, O);
            upload(env, property(env, state, "deviation"), learner->deviation, O);
            if (s.v) {
                auto critic = property(env, state, "valueNormalizer");
                upload(env, property(env, critic, "mean"), learner->criticMean, s.v * 4);
                upload(env, property(env, critic, "variance"), learner->criticVariance, s.v * 4);
                upload(env, property(env, critic, "deviation"), learner->criticDeviation, s.v * 4);
            }
            for (auto [name, target] : {std::pair{"first", learner->first}, {"second", learner->second}}) {
                bool has;
                NAPI(napi_has_named_property(env, state, name, &has));
                if (has) upload(env, property(env, state, name), target, P);
            }
            size_t length;
            auto* counters = (uint32_t*)bytesOf(env, property(env, state, "counters"), &length);
            if (length < 12) throw std::runtime_error("counters need three entries");
            learner->count = counters[0] | ((uint64_t)counters[1] << 32);
            learner->step = counters[2];
        } catch (...) {
            delete learner;
            throw;
        }
        napi_value external;
        NAPI(napi_create_external(env, learner, nullptr, nullptr, &external));
        return external;
    });
}

static napi_value Read(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto argv = arguments<2, 1>(env, info);
        Learner* l = unwrap(env, argv[0]);
        int mode = isUndefined(env, argv[1]) ? 0 : integer(env, argv[1]);
        const auto F = napi_float32_array;
        if (mode == 2) return download(env, l->metrics, METRICS, F);
        napi_value result;
        NAPI(napi_create_object(env, &result));
        auto set = [&](const char* name, napi_value value) {
            NAPI(napi_set_named_property(env, result, name, value));
        };
        set("weights", download(env, l->weights, l->parameters, F));
        set("gradient", download(env, l->gradient, l->parameters, F));
        set("first", download(env, l->first, l->parameters, F));
        set("second", download(env, l->second, l->parameters, F));
        set("mean", download(env, l->mean, l->s.o, F));
        set("variance", download(env, l->variance, l->s.o, F));
        set("deviation", download(env, l->deviation, l->s.o, F));
        if (l->s.v) {
            napi_value critic;
            NAPI(napi_create_object(env, &critic));
            for (auto [name, target] : {std::pair{"mean", l->criticMean}, {"variance", l->criticVariance},
                                        {"deviation", l->criticDeviation}})
                NAPI(napi_set_named_property(env, critic, name, download(env, target, l->s.v, F)));
            set("valueNormalizer", critic);
        }
        uint32_t counters[3] = {(uint32_t)l->count, (uint32_t)(l->count >> 32), l->step};
        set("counters", hostArray(env, counters, 3, napi_uint32_array));
        if (mode == 1) return result;
        set("metrics", download(env, l->metrics, METRICS, F));
        set("terms", download(env, l->lossTerms, 4, F));
        set("returns", download(env, l->returns, l->s.n, F));
        set("advantages", download(env, l->advantage, l->s.n, F));
        set("logits", download(env, l->policy.back().act, (size_t)l->s.n * 2 * l->s.a, F));
        set("baselines", download(env, l->value.back().act, l->s.n, F));
        return result;
    });
}

static float* pointer(napi_env env, napi_value value) {
    uint64_t ptr;
    bool exact;
    NAPI(napi_get_value_bigint_uint64(env, value, &ptr, &exact));
    if (!exact || !ptr || ptr % alignof(float)) throw std::runtime_error("Invalid CUDA device pointer");
    return reinterpret_cast<float*>(ptr);
}

static napi_value Act(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto argv = arguments<4, 2>(env, info);
        auto* l = unwrap(env, argv[0]);
        auto args = argv[1];
        auto get = [&](const char* name) { return property(env, args, name); };
        auto word = [&](const char* name) { return integer(env, get(name)); };
        auto key = [&](const char* name) {
            uint32_t result;
            NAPI(napi_get_value_uint32(env, get(name), &result));
            return result;
        };
        int worlds = word("worlds"), stride = word("observationStride"), offset = word("observationOffset");
        ActorRows layout{size_t(word("outputStride")), word("rawOffset"), word("logProbabilityOffset"),
                         word("meanOffset"), word("logitOffset")};
        if (word("outputStride") <= 0 || worlds <= 0 || offset < 0 || stride < l->s.o || offset > stride - l->s.o ||
            layout.stride < l->s.a || layout.raw < 0 || layout.raw > layout.stride - l->s.a ||
            layout.mean < 0 || layout.mean > layout.stride - l->s.a ||
            layout.logit < 0 || layout.logit > layout.stride - l->s.a ||
            layout.logProbability < 0 || layout.logProbability >= layout.stride)
            throw std::runtime_error("Invalid actor row layout");
        bool deterministic;
        NAPI(napi_get_value_bool(env, get("deterministic"), &deterministic));
        ActorNoise noise{deterministic, hash(key("seed") ^ key("counter")) ^ key("step"), nullptr};
        if (!isUndefined(env, get("evaluation"))) {
            noise.evaluator = true;
            noise.key = key("seed") ^ key("step");
        }
        if (!isUndefined(env, argv[2])) noise.draws = pointer(env, argv[2]);
        if (!isUndefined(env, argv[3])) noise.fixture = pointer(env, argv[3]);
        l->act(worlds, pointer(env, get("observations")) + offset, stride, pointer(env, get("actions")),
               pointer(env, get("output")), layout, noise);
        // Preserve ordering for the standalone actor.
        l->waitForRollout();
        napi_value undefined;
        NAPI(napi_get_undefined(env, &undefined));
        return undefined;
    });
}

// Test-only device storage for observing the actor's writes and exact draws.
// Result rows contain float observations/rewards and uint32 flags.
__global__ void rolloutCapture(Shape s, int worlds, int time, int stride, int observation,
                               int reward, int terminated, int truncated, const float* result,
                               float* row, float* terminal) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(worlds) * s.o) return;
    size_t world = i / s.o;
    int lane = i % s.o;
    const float* r = result + world * stride;
    float* out = row + world * s.t * s.row;
    if (reward < 0) out[lane] = r[observation + lane];
    else {
        if (lane == 0) {
            out[s.o + s.a + 1] = r[reward];
            out[s.o + s.a + 2] = 1.0f - float(__float_as_uint(r[terminated]));
            out[s.o + s.a + 3] = float(__float_as_uint(r[truncated]));
        }
        if (time == s.t - 1) terminal[i] = r[observation + lane];
    }
}

__global__ void shuffle(unsigned* permutation, int trajectories, unsigned key) {
    unsigned epoch = blockIdx.x;
    unsigned* p = permutation + size_t(epoch) * trajectories;
    for (int j = 0; j < trajectories; ++j) p[j] = j;
    key ^= hash(epoch);
    for (unsigned j = trajectories - 1; j > 0; --j) {
        unsigned k = min(unsigned(uniform(key ^ j) * float(j + 1)), j);
        unsigned x = p[j]; p[j] = p[k]; p[k] = x;
    }
}

static unsigned u32(napi_env env, napi_value value) {
    unsigned n;
    NAPI(napi_get_value_uint32(env, value, &n));
    return n;
}

static int rolloutWorlds(napi_env env, Learner* l, napi_value value) {
    int worlds = integer(env, value);
    if (worlds <= 0 || l->s.trajectories % worlds) throw std::runtime_error("Invalid rollout worlds");
    return worlds;
}

static napi_value RolloutStep(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto a = arguments<3>(env, info);
        auto* l = unwrap(env, a[0]);
        auto get = [&](const char* name) { return property(env, a[1], name); };
        auto word = [&](const char* name) { return integer(env, get(name)); };
        bool after;
        NAPI(napi_get_value_bool(env, a[2], &after));
        Shape s = l->s;
        int worlds = rolloutWorlds(env, l, get("worlds")), step = word("step");
        int stride = word("resultStride"), obs = word("observationOffset");
        int reward = word("rewardOffset"), done = word("terminatedOffset"), cut = word("truncatedOffset");
        if (step < 0 || step / s.t >= s.trajectories / worlds || stride < s.o || obs < 0 || obs > stride - s.o ||
            reward < 0 || reward >= stride || done < 0 || done >= stride || cut < 0 || cut >= stride)
            throw std::runtime_error("Invalid rollout step layout");
        size_t sequence = size_t(step / s.t) * worlds;
        size_t sample = sequence * s.t + step % s.t;
        size_t samples = size_t(s.trajectories) * s.t;
        auto* result = pointer(env, get("results"));
        auto* actions = after ? nullptr : pointer(env, get("actions"));
        unsigned key = after ? 0 : hash(u32(env, get("seed")) ^ u32(env, get("counter"))) ^ unsigned(step);
        auto* row = l->rollout + sample * s.row;
        auto* terminal = l->rollout + samples * s.row;
        rolloutCapture<<<blocks(size_t(worlds) * s.o), 256, 0, cudaStreamLegacy>>>(
            s, worlds, step % s.t, stride, obs, after ? reward : -1, done, cut, result, row, terminal + sequence * s.o);
        if (!after) {
            if (l->profiling) {
                auto marker = get("actorStartEvent");
                napi_valuetype type;
                NAPI(napi_typeof(env, marker, &type));
                if (type == napi_bigint)
                    CUDA(cudaEventRecord(reinterpret_cast<cudaEvent_t>(pointer(env, marker)), cudaStreamLegacy));
            }
            ActorRows layout{size_t(s.t) * s.row, s.o, s.o + s.a, 0, s.a,
                terminal + size_t(s.trajectories) * s.o + sample * 2 * s.a, size_t(s.t) * 2 * s.a};
            l->act(worlds, result + obs, stride, actions, row, layout, {false, key, nullptr});
        }
        CUDA(cudaGetLastError());
        return (napi_value)nullptr;
    });
}

static napi_value CriticShard(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto a = arguments<3>(env, info);
        auto* l = unwrap(env, a[0]);
        int worlds = rolloutWorlds(env, l, a[1]), chunk = integer(env, a[2]);
        if (!l->s.v || chunk < 0 || chunk >= l->s.trajectories / worlds)
            throw std::runtime_error("Invalid critic shard");
        napi_value result;
        NAPI(napi_create_bigint_uint64(env, reinterpret_cast<uint64_t>(
            l->criticRows + size_t(chunk) * worlds * (l->s.t + 1) * l->s.v), &result));
        return result;
    });
}

static napi_value RolloutDraws(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto a = arguments<3>(env, info);
        auto* l = unwrap(env, a[0]);
        shuffle<<<l->s.epochs, 1, 0, cudaStreamLegacy>>>(l->perm, l->s.trajectories, hash(u32(env, a[1]) ^ u32(env, a[2])));
        CUDA(cudaGetLastError());
        return (napi_value)nullptr;
    });
}

static napi_value UpdateDevice(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto a = arguments<3>(env, info);
        auto* l = unwrap(env, a[0]);
        l->worlds = rolloutWorlds(env, l, a[1]);
        l->noiseKey = u32(env, a[2]);
        l->profile.clear();
        l->waitForRollout();
        l->update();
        return (napi_value)nullptr;
    });
}

static napi_value RolloutTestRead(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto a = arguments<3>(env, info);
        auto* l = unwrap(env, a[0]);
        rolloutWorlds(env, l, a[1]);
        switch (integer(env, a[2])) {
        case 0: return download(env, l->rollout, l->rolloutSize, napi_float32_array);
        case 1: return download(env, l->perm, l->permSize, napi_uint32_array);
        case 2: return download(env, l->criticRows, size_t(l->s.trajectories) * (l->s.t + 1) * l->s.v, napi_float32_array);
        default: throw std::runtime_error("Invalid test rollout region");
        }
    });
}

static napi_value RolloutTestWrite(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto a = arguments<4>(env, info);
        auto* l = unwrap(env, a[0]);
        upload(env, a[1], l->rollout, l->rolloutSize * 4);
        upload(env, a[2], l->perm, l->permSize * 4);
        if (l->s.v) upload(env, a[3], l->criticRows, size_t(l->s.trajectories) * (l->s.t + 1) * l->s.v * 4);
        return (napi_value)nullptr;
    });
}

static napi_value ActorTestBuffer(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto argv = arguments<3, 1>(env, info);
        int count = integer(env, argv[0]);
        if (count < 0) throw std::runtime_error("Invalid test buffer size");
        if (isUndefined(env, argv[1])) {
            float* ptr = device<float>(count);
            CUDA(cudaMemset(ptr, 0, size_t(count) * sizeof(float)));
            napi_value result;
            NAPI(napi_create_bigint_uint64(env, reinterpret_cast<uintptr_t>(ptr), &result));
            return result;
        }
        auto* ptr = pointer(env, argv[1]);
        if (count) {
            if (isUndefined(env, argv[2])) return download(env, ptr, count, napi_float32_array);
            upload(env, argv[2], ptr, size_t(count) * sizeof(float));
            CUDA(cudaStreamSynchronize(cudaStreamLegacy));
            return argv[2];
        }
        CUDA(cudaFree(ptr));
        napi_value undefined;
        NAPI(napi_get_undefined(env, &undefined));
        return undefined;
    });
}

// noise(noiseKey, first, count): entropy draws [first, first + count) as update draws them.
static napi_value Noise(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto argv = arguments<3>(env, info);
        uint32_t key, first, count;
        NAPI(napi_get_value_uint32(env, argv[0], &key));
        NAPI(napi_get_value_uint32(env, argv[1], &first));
        NAPI(napi_get_value_uint32(env, argv[2], &count));
        float* draws = device<float>(count);
        drawNoise<<<blocks(count), 256>>>(count, first, hash(key), draws);
        CUDA(cudaDeviceSynchronize());
        napi_value result = download(env, draws, count, napi_float32_array);
        cudaFree(draws);
        return result;
    });
}

// profile(learner): the last update's milliseconds and launches by label, when
// SHALLOT_RL_CUDA_PROFILE is set; host entries count once.
static napi_value Profile(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto argv = arguments<1>(env, info);
        Learner* l = unwrap(env, argv[0]);
        napi_value result;
        NAPI(napi_create_object(env, &result));
        for (auto& [label, ms] : l->profile) {
            napi_value entry, value, count;
            NAPI(napi_create_object(env, &entry));
            NAPI(napi_create_double(env, ms, &value));
            NAPI(napi_create_int32(env, l->launches.count(label) ? l->launches[label] : 1, &count));
            NAPI(napi_set_named_property(env, entry, "ms", value));
            NAPI(napi_set_named_property(env, entry, "count", count));
            NAPI(napi_set_named_property(env, result, label.c_str(), entry));
        }
        return result;
    });
}

// Caller supplies the buffer layout; these bindings only move its bytes.
static napi_value CopyDevice(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto a = arguments<4>(env, info);
        CUDA(cudaMemcpyAsync(pointer(env, a[0]) + integer(env, a[1]), pointer(env, a[2]),
                            size_t(integer(env, a[3])) * 4, cudaMemcpyDeviceToDevice, cudaStreamLegacy));
        return (napi_value)nullptr;
    });
}

struct RaceEvaluation {
    const float* root;
    int stride;
    double x, y, z, axisX, axisZ;
};

// Physics stores the center of mass; score the model's root origin instead.
__device__ double coursePosition(RaceEvaluation race, int world) {
    const float* row = race.root + size_t(world) * race.stride;
    const double x = row[4], y = row[5], z = row[6], w = row[7];
    const double tx = 2 * (y * race.z - z * race.y);
    const double ty = 2 * (z * race.x - x * race.z);
    const double tz = 2 * (x * race.y - y * race.x);
    const double originX = row[0] - (race.x + w * tx + y * tz - z * ty);
    const double originZ = row[2] - (race.z + w * tz + x * ty - y * tx);
    return race.axisX * originX + race.axisZ * originZ;
}

__global__ void evaluationStart(int worlds, RaceEvaluation race, double* starts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < worlds) starts[i] = coursePosition(race, i);
}

__global__ void evaluationSum(int worlds, const uint32_t* results, int stride,
                              int reward, int terminated, int truncated, int step, uint32_t* state,
                              RaceEvaluation race) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= worlds || (step && state[2 * worlds + i])) return;
    const uint32_t* row = results + size_t(i) * stride;
    float sum = step ? __uint_as_float(state[i]) : 0.0f;
    state[i] = __float_as_uint(sum + __uint_as_float(row[reward]));
    state[worlds + i] = step ? state[worlds + i] + 1 : 1;
    // 0: active, 1: fall, 2: lateral bound, 3: time limit, 4: other task failure.
    state[2 * worlds + i] = row[terminated] ? row[terminated] : row[truncated] ? 3 : 0;
    if (race.root) {
        // Pad to four 32-bit planes to align the two double planes for any world count.
        auto* position = reinterpret_cast<double*>(state + 4 * worlds);
        const double distance = coursePosition(race, i) - position[i];
        position[worlds + i] = isfinite(distance) ? distance : 0.0;
    }
}

static RaceEvaluation raceEvaluation(napi_env env, const napi_value* a) {
    if (isUndefined(env, a[0])) return {};
    RaceEvaluation race{reinterpret_cast<const float*>(pointer(env, a[0])), integer(env, a[1])};
    double* fields[] = {&race.x, &race.y, &race.z, &race.axisX, &race.axisZ};
    for (int i = 0; i < 5; ++i) NAPI(napi_get_value_double(env, a[2+i], fields[i]));
    return race;
}

static napi_value EvaluationStart(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto a = arguments<9>(env, info);
        const int worlds = integer(env, a[0]);
        evaluationStart<<<blocks(worlds), 256, 0, cudaStreamLegacy>>>(worlds,
            raceEvaluation(env, a.data() + 2), reinterpret_cast<double*>(pointer(env, a[1]) + 4 * worlds));
        CUDA(cudaGetLastError());
        return (napi_value)nullptr;
    });
}

static napi_value EvaluationSum(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto a = arguments<15, 8>(env, info);
        int worlds = integer(env, a[0]);
        evaluationSum<<<blocks(worlds), 256, 0, cudaStreamLegacy>>>(worlds,
            reinterpret_cast<uint32_t*>(pointer(env, a[1])), integer(env, a[2]),
            integer(env, a[3]), integer(env, a[4]), integer(env, a[5]), integer(env, a[6]),
            reinterpret_cast<uint32_t*>(pointer(env, a[7])), raceEvaluation(env, a.data() + 8));
        CUDA(cudaGetLastError());
        return (napi_value)nullptr;
    });
}

static napi_value DeviceDescription(napi_env env, napi_callback_info) {
    return guard(env, [&] {
        int device, driver, runtime;
        cudaDeviceProp props;
        CUDA(cudaGetDevice(&device));
        CUDA(cudaGetDeviceProperties(&props, device));
        CUDA(cudaDriverGetVersion(&driver));
        CUDA(cudaRuntimeGetVersion(&runtime));
        napi_value result, value;
        NAPI(napi_create_object(env, &result));
        NAPI(napi_create_string_utf8(env, props.name, NAPI_AUTO_LENGTH, &value));
        NAPI(napi_set_named_property(env, result, "device", value));
        for (auto [name, version] : {std::pair{"driver", driver}, {"cudaRuntime", runtime},
                                    {"cublasLt", int(cublasLtGetVersion())}}) {
            NAPI(napi_create_int32(env, version, &value));
            NAPI(napi_set_named_property(env, result, name, value));
        }
        return result;
    });
}

static napi_value Synchronize(napi_env env, napi_callback_info) {
    return guard(env, [&] {
        CUDA(cudaDeviceSynchronize());
        return (napi_value)nullptr;
    });
}

static napi_value Destroy(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto argv = arguments<1>(env, info);
        delete unwrap(env, argv[0]);
        napi_value undefined;
        NAPI(napi_get_undefined(env, &undefined));
        return undefined;
    });
}

NAPI_MODULE_INIT() {
    napi_property_descriptor methods[] = {
        {"gemm", nullptr, Gemm_, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"create", nullptr, Create, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"updateDevice", nullptr, UpdateDevice, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"rolloutStep", nullptr, RolloutStep, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"criticShard", nullptr, CriticShard, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"rolloutDraws", nullptr, RolloutDraws, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"rolloutTestRead", nullptr, RolloutTestRead, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"rolloutTestWrite", nullptr, RolloutTestWrite, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"noise", nullptr, Noise, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"act", nullptr, Act, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"actorTestBuffer", nullptr, ActorTestBuffer, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"deviceBuffer", nullptr, ActorTestBuffer, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"copyDevice", nullptr, CopyDevice, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"evaluationStart", nullptr, EvaluationStart, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"evaluationSum", nullptr, EvaluationSum, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"deviceDescription", nullptr, DeviceDescription, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"synchronize", nullptr, Synchronize, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"profile", nullptr, Profile, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"read", nullptr, Read, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"destroy", nullptr, Destroy, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, sizeof(methods) / sizeof(*methods), methods);
    return exports;
}
