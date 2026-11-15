// Brax 0.14.2 PPO update (shallot-rl's float64 reference) on cuBLASLt, as a Node-API addon.
// Matrices are row-major with Flax's [input, output] weights, the layout shallot-rl's
// parameters cross the host in. GEMMs use CUBLAS_COMPUTE_32F: float32, no TF32.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <node_api.h>

#include <cmath>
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
                          float* deviation, double count) {
    __shared__ double tree[1024];
    __shared__ double next;
    int channel = blockIdx.x, lane = threadIdx.x;
    double old = mean[channel], sum = 0;
    for (int r = lane; r < rows; r += blockDim.x) sum += rollout[(size_t)r * stride + channel] - old;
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
        double x = rollout[(size_t)r * stride + channel];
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
    int o, a, t, trajectories, minibatches, epochs, n, b, row;
};

// Minibatch rows [0,n) are samples, [n,n+b) the bootstrap observations of its trajectories.
__global__ void gather(Shape s, const float* rollout, const unsigned* perm, int epoch, int batch,
                       const float* mean, const float* deviation, float* input) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (size_t)(s.n + s.b) * s.o) return;
    int j = id % s.o, sample = id / s.o, sequence = sample / s.t, time = sample % s.t;
    if (sample >= s.n) sequence = sample - s.n, time = s.t;
    size_t index = perm[(size_t)epoch * s.trajectories + (size_t)batch * s.b + sequence];
    size_t offset = time == s.t ? (size_t)s.trajectories * s.t * s.row + index * s.o + j
                                : (index * s.t + time) * s.row + j;
    input[id] = (rollout[offset] - mean[j]) / deviation[j];
}

__global__ void activate(size_t count, int width, const float* bias, float* pre, float* act, bool last) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    float z = pre[id] + bias[id % width];
    pre[id] = z;
    float c = fmaxf(z, -120.0f);
    act[id] = last ? z : c / (1.0f + expf(-c));
}

__global__ void swishBackward(size_t count, const float* pre, float* delta) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    float z = fminf(fmaxf(pre[id], -120.0f), 20.0f), s = sigmoid(z);
    delta[id] *= s + z * s * (1.0f - s);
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
        float reward = 10.0f * r[1], mask = 1.0f - r[3];
        float continuation = 1.0f - (1.0f - r[2]) * mask, v = value[sample];
        float delta = (reward + 0.995f * continuation * nextValue - v) * mask;
        carry = delta + 0.995f * continuation * mask * 0.95f * carry;
        float result = carry + v;
        returns[sample] = result;
        advantage[sample] = (reward + 0.995f * continuation * nextReturn - v) * mask;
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
__global__ void loss(Shape s, const float* rollout, const float* noise, const unsigned* perm, int epoch,
                     int batch, int global, const double* stats, const float* logits, const float* value,
                     const float* returns, float* advantage, float* policyDelta, float* valueDelta,
                     float* terms) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n) return;
    int a = s.a;
    float adv = (float)((advantage[i] - stats[0]) / stats[1]);
    advantage[i] = adv;
    size_t index = perm[(size_t)epoch * s.trajectories + (size_t)batch * s.b + i / s.t];
    const float* r = rollout + (index * s.t + i % s.t) * s.row;
    const float* out = logits + (size_t)i * 2 * a;
    const float* z = noise + (size_t)global * s.n * a + (size_t)i * a;
    float logProb = 0, entropy = 0;
    for (int j = 0; j < a; j++) {
        float mu = out[j], scale = softplus(out[a + j]) + 0.001f, raw = r[s.o + j];
        float x = raw / scale - mu / scale;
        logProb += -0.5f * x * x - 0.9189385332046727f - logf(scale) - jacobian(raw);
        entropy += 1.4189385332046727f + logf(scale) + jacobian(mu + scale * z[j]);
    }
    float ratio = expf(logProb - r[s.o + a]);
    float n = s.n;
    float error = value[i] - returns[i];
    terms[i * 3] = -fminf(ratio * adv, fminf(fmaxf(ratio, 0.7f), 1.3f) * adv) / n;
    terms[i * 3 + 1] = 0.25f * error * error / n;
    terms[i * 3 + 2] = -0.01f * entropy / n;
    bool active = (adv >= 0 && ratio <= 1.3f) || (adv < 0 && ratio >= 0.7f);
    float coefficient = active ? -adv * ratio / n : 0.0f;
    float* d = policyDelta + (size_t)i * 2 * a;
    for (int j = 0; j < a; j++) {
        float mu = out[j], scale = softplus(out[a + j]) + 0.001f, diff = r[s.o + j] - mu;
        float t = tanhf(mu + scale * z[j]);
        d[j] = coefficient * diff / (scale * scale) + 0.02f * t / n;
        d[a + j] = (coefficient * (diff * diff / (scale * scale * scale) - 1.0f / scale) +
                    0.01f * (2.0f * t * z[j] - 1.0f / scale) / n) *
                   sigmoid(out[a + j]);
    }
    valueDelta[i] = 0.5f * error / n;
}

// One block: loss sums and Brax's distribution metrics, averaged over minibatches.
__global__ void summarize(Shape s, const float* rollout, const unsigned* perm, int epoch, int batch,
                          int global, const float* logits, const float* terms, float* lossTerms,
                          float* metrics) {
    constexpr int W = 256;
    __shared__ double sums[5][W];
    __shared__ float extrema[4][W];
    int lane = threadIdx.x, a = s.a;
    double policy = 0, value = 0, entropy = 0, kl = 0, scaleSum = 0, locSum = 0;
    float scaleMax = -1e30f, scaleMin = 1e30f, locMax = -1e30f, locMin = 1e30f;
    for (int i = lane; i < s.n; i += W) {
        policy += terms[i * 3], value += terms[i * 3 + 1], entropy += terms[i * 3 + 2];
        size_t index = perm[(size_t)epoch * s.trajectories + (size_t)batch * s.b + i / s.t];
        const float* old = rollout + (size_t)s.trajectories * s.t * s.row + (size_t)s.trajectories * s.o +
                           (index * s.t + i % s.t) * 2 * a;
        for (int j = 0; j < a; j++) {
            float loc = logits[(size_t)i * 2 * a + j], scale = softplus(logits[(size_t)i * 2 * a + a + j]) + 0.001f;
            float oldScale = softplus(old[a + j]) + 0.001f, gap = old[j] - loc;
            kl += logf(scale / oldScale + 1e-5f) + (oldScale * oldScale + gap * gap) / (2.0f * scale * scale) - 0.5f;
            scaleSum += scale, locSum += loc;
            scaleMax = fmaxf(scaleMax, scale), scaleMin = fminf(scaleMin, scale);
            locMax = fmaxf(locMax, loc), locMin = fminf(locMin, loc);
        }
    }
    double values[5] = {policy, value, entropy, kl, 0};
    for (int c = 0; c < 4; c++) sums[c][lane] = values[c];
    sums[4][lane] = scaleSum;
    extrema[0][lane] = scaleMax, extrema[1][lane] = scaleMin, extrema[2][lane] = locMax, extrema[3][lane] = locMin;
    __shared__ double locTree[W];
    locTree[lane] = locSum;
    __syncthreads();
    for (int stride = W / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            for (int c = 0; c < 5; c++) sums[c][lane] += sums[c][lane + stride];
            locTree[lane] += locTree[lane + stride];
            extrema[0][lane] = fmaxf(extrema[0][lane], extrema[0][lane + stride]);
            extrema[1][lane] = fminf(extrema[1][lane], extrema[1][lane + stride]);
            extrema[2][lane] = fmaxf(extrema[2][lane], extrema[2][lane + stride]);
            extrema[3][lane] = fminf(extrema[3][lane], extrema[3][lane + stride]);
        }
        __syncthreads();
    }
    if (lane == 0) {
        double na = (double)s.n * a;
        float total = (float)(sums[0][0] + sums[1][0] + sums[2][0]);
        float out[METRICS] = {total,
                                (float)sums[0][0],
                                (float)sums[1][0],
                                (float)sums[2][0],
                                (float)(sums[3][0] / s.n),
                                (float)(sums[4][0] / na),
                                extrema[0][0],
                                extrema[1][0],
                                (float)(locTree[0] / na),
                                extrema[2][0],
                                extrema[3][0]};
        for (int c = 0; c < 4; c++) lossTerms[c] = out[c];
        for (int c = 0; c < METRICS; c++) {
            float previous = global ? metrics[c] : 0.0f;
            metrics[c] = previous + (out[c] - previous) / (float)(global + 1);
        }
    }
}

__global__ void adam(size_t count, const float* gradient, float* parameters, float* first, float* second,
                     float firstCorrection, float secondCorrection) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float g = gradient[i];
    float m = 0.9f * first[i] + 0.1f * g, v = 0.999f * second[i] + 0.001f * g * g;
    parameters[i] -= 0.001f * (m / firstCorrection) / (sqrtf(v / secondCorrection) + 1e-8f);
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

struct Layer {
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
    float *rollout, *noise, *input, *returns, *advantage, *terms, *lossTerms, *metrics, *ones;
    unsigned* perm;
    double* stats;
    size_t rolloutSize, noiseSize, permSize;
    uint64_t count = 0;
    uint32_t step = 0;
    cublasLtHandle_t lt;
    cudaStream_t stream;
    void* workspace;
    std::vector<Gemm*> gemms;

    Gemm* gemm(bool ta, bool tb, int m, int n, int k, float beta = 0) {
        gemms.push_back(new Gemm(lt, ta, tb, m, n, k, beta));
        return gemms.back();
    }
    std::vector<Layer> network(const std::vector<int>& hidden, int output, int samples) {
        std::vector<int> sizes{s.o};
        sizes.insert(sizes.end(), hidden.begin(), hidden.end());
        sizes.push_back(output);
        std::vector<Layer> layers;
        for (size_t i = 1; i < sizes.size(); i++) {
            Layer l{sizes[i - 1], sizes[i]};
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
            l.biasGradient = gemm(false, false, 1, l.width, s.n);
            l.inputGradient = i ? gemm(false, true, s.n, l.input, l.width) : nullptr;
        }
        return layers;
    }
    Learner(Shape shape, const std::vector<int>& p, const std::vector<int>& v) : s(shape) {
        LT(cublasLtCreate(&lt));
        CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA(cudaMalloc(&workspace, WORKSPACE));
        policy = network(p, 2 * s.a, s.n);
        value = network(v, 1, s.n + s.b);
        weights = device<float>(parameters), gradient = device<float>(parameters);
        first = device<float>(parameters), second = device<float>(parameters);
        mean = device<float>(s.o), variance = device<float>(s.o), deviation = device<float>(s.o);
        size_t samples = (size_t)s.trajectories * s.t;
        rolloutSize = samples * s.row + (size_t)s.trajectories * s.o + samples * 2 * s.a;
        noiseSize = (size_t)s.epochs * samples * s.a;
        permSize = (size_t)s.epochs * s.trajectories;
        rollout = device<float>(rolloutSize), noise = device<float>(noiseSize), perm = device<unsigned>(permSize);
        input = device<float>((size_t)(s.n + s.b) * s.o);
        returns = device<float>(s.n), advantage = device<float>(s.n), terms = device<float>((size_t)s.n * 3);
        lossTerms = device<float>(4), metrics = device<float>(METRICS), stats = device<double>(2);
        std::vector<float> one(s.n, 1.0f);
        ones = device<float>(s.n);
        CUDA(cudaMemcpy(ones, one.data(), s.n * sizeof(float), cudaMemcpyHostToDevice));
    }
    void forward(std::vector<Layer>& net, int samples) {
        const float* x = input;
        for (size_t i = 0; i < net.size(); i++) {
            Layer& l = net[i];
            l.forward->run(lt, stream, workspace, x, weights + l.weight, l.pre);
            size_t cells = (size_t)samples * l.width;
            activate<<<blocks(cells), 256, 0, stream>>>(cells, l.width, weights + l.bias, l.pre, l.act,
                                                        i + 1 == net.size());
            x = l.act;
        }
    }
    void backward(std::vector<Layer>& net) {
        for (size_t i = net.size(); i-- > 0;) {
            Layer& l = net[i];
            const float* x = i ? net[i - 1].act : input;
            l.weightGradient->run(lt, stream, workspace, x, l.delta, gradient + l.weight);
            l.biasGradient->run(lt, stream, workspace, ones, l.delta, gradient + l.bias);
            if (i) {
                Layer& previous = net[i - 1];
                l.inputGradient->run(lt, stream, workspace, l.delta, weights + l.weight, previous.delta);
                size_t cells = (size_t)s.n * previous.width;
                swishBackward<<<blocks(cells), 256, 0, stream>>>(cells, previous.pre, previous.delta);
            }
        }
    }
    void update() {
        size_t rows = (size_t)s.trajectories * s.t;
        count += rows;
        normalize<<<s.o, 1024, 0, stream>>>(rollout, (int)rows, s.row, mean, variance, deviation, (double)count);
        for (int epoch = 0; epoch < s.epochs; epoch++)
            for (int batch = 0; batch < s.minibatches; batch++) {
                int global = epoch * s.minibatches + batch;
                size_t cells = (size_t)(s.n + s.b) * s.o;
                gather<<<blocks(cells), 256, 0, stream>>>(s, rollout, perm, epoch, batch, mean, deviation, input);
                forward(policy, s.n);
                forward(value, s.n + s.b);
                const float* baseline = value.back().act;
                gae<<<blocks(s.b), 256, 0, stream>>>(s, rollout, perm, epoch, batch, baseline, returns, advantage);
                moments<<<1, 1024, 0, stream>>>(s.n, advantage, stats);
                loss<<<blocks(s.n), 256, 0, stream>>>(s, rollout, noise, perm, epoch, batch, global, stats,
                                                      policy.back().act, baseline, returns, advantage,
                                                      policy.back().delta, value.back().delta, terms);
                summarize<<<1, 256, 0, stream>>>(s, rollout, perm, epoch, batch, global, policy.back().act,
                                                  terms, lossTerms, metrics);
                backward(policy);
                backward(value);
                step = std::min<uint32_t>(step + 1, 2147483647u);
                adam<<<blocks(parameters), 256, 0, stream>>>(parameters, gradient, weights, first, second,
                                                            (float)(1 - std::pow(0.9, step)),
                                                            (float)(1 - std::pow(0.999, step)));
            }
        CUDA(cudaGetLastError());
        CUDA(cudaStreamSynchronize(stream));
    }
    ~Learner() {
        for (Gemm* g : gemms) g->destroy(), delete g;
        for (auto* net : {&policy, &value})
            for (Layer& l : *net) cudaFree(l.pre), cudaFree(l.act), cudaFree(l.delta);
        for (void* p : std::vector<void*>{weights, gradient, first, second, mean, variance, deviation, rollout,
                                          noise, perm, input, returns, advantage, terms, lossTerms, metrics,
                                          stats, ones, workspace})
            cudaFree(p);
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
template <size_t N>
static std::vector<napi_value> arguments(napi_env env, napi_callback_info info) {
    size_t argc = N;
    std::vector<napi_value> argv(N);
    NAPI(napi_get_cb_info(env, info, &argc, argv.data(), nullptr, nullptr));
    if (argc != N) throw std::runtime_error("wrong argument count");
    return argv;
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
        s.a = integer(env, property(env, shape, "actions"));
        s.t = integer(env, property(env, shape, "steps"));
        s.trajectories = integer(env, property(env, shape, "trajectories"));
        s.minibatches = integer(env, property(env, shape, "minibatches"));
        s.epochs = integer(env, property(env, shape, "epochs"));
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

// update(learner, rollout, noise, permutation): one iteration's epochs of minibatches.
static napi_value Update(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto argv = arguments<4>(env, info);
        Learner* l = unwrap(env, argv[0]);
        upload(env, argv[1], l->rollout, l->rolloutSize * 4);
        upload(env, argv[2], l->noise, l->noiseSize * 4);
        upload(env, argv[3], l->perm, l->permSize * 4);
        l->update();
        napi_value undefined;
        NAPI(napi_get_undefined(env, &undefined));
        return undefined;
    });
}

static napi_value Read(napi_env env, napi_callback_info info) {
    return guard(env, [&] {
        auto argv = arguments<1>(env, info);
        Learner* l = unwrap(env, argv[0]);
        napi_value result;
        NAPI(napi_create_object(env, &result));
        auto set = [&](const char* name, napi_value value) {
            NAPI(napi_set_named_property(env, result, name, value));
        };
        const auto F = napi_float32_array;
        set("weights", download(env, l->weights, l->parameters, F));
        set("gradient", download(env, l->gradient, l->parameters, F));
        set("first", download(env, l->first, l->parameters, F));
        set("second", download(env, l->second, l->parameters, F));
        set("mean", download(env, l->mean, l->s.o, F));
        set("variance", download(env, l->variance, l->s.o, F));
        set("deviation", download(env, l->deviation, l->s.o, F));
        uint32_t counters[3] = {(uint32_t)l->count, (uint32_t)(l->count >> 32), l->step};
        set("counters", hostArray(env, counters, 3, napi_uint32_array));
        set("metrics", download(env, l->metrics, METRICS, F));
        set("terms", download(env, l->lossTerms, 4, F));
        set("returns", download(env, l->returns, l->s.n, F));
        set("advantages", download(env, l->advantage, l->s.n, F));
        set("logits", download(env, l->policy.back().act, (size_t)l->s.n * 2 * l->s.a, F));
        set("baselines", download(env, l->value.back().act, l->s.n, F));
        return result;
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
        {"update", nullptr, Update, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"read", nullptr, Read, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"destroy", nullptr, Destroy, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, sizeof(methods) / sizeof(*methods), methods);
    return exports;
}
