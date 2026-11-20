struct ActorRows {
    size_t stride;
    int raw, logProbability, mean, logit;
    float* distribution{};
    size_t distributionStride{};
};

struct ActorNoise {
    bool deterministic;
    uint32_t key;
    float* draws;
    const float* fixture = nullptr;
    bool evaluator{};
};

__device__ float actorDraw(ActorNoise noise, uint32_t index) {
    if (noise.deterministic) return 0.0f;
    if (!noise.evaluator) return gaussian(noise.key ^ hash(index));
    uint32_t x = hash((index + 1u) * 0x9e3779b9u ^ noise.key);
    float u = (float(x >> 8u) + 0.5f) / 16777216.0f;
    float v = (float(hash(x) >> 8u) + 0.5f) / 16777216.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.28318530718f * v);
}

__global__ void actorInput(int rows, int width, int stride, const float* observations,
                           const float* mean, const float* deviation, float* out) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * width) return;
    int j = i % width;
    out[i] = (observations[i / width * stride + j] - mean[j]) / deviation[j];
}

// One tile of the row-major product; weights retain Flax's [input, output] order.
constexpr int ACTOR_TILE = 16;
__global__ void actorDense(int rows, int inputs, int outputs, const float* x, const float* weights,
                           const float* bias, bool hidden, float* out) {
    __shared__ float a[ACTOR_TILE][ACTOR_TILE], b[ACTOR_TILE][ACTOR_TILE];
    int j = blockIdx.x * ACTOR_TILE + threadIdx.x;
    int i = blockIdx.y * ACTOR_TILE + threadIdx.y;
    float sum = j < outputs ? bias[j] : 0;
    for (int k = 0; k < inputs; k += ACTOR_TILE) {
        int u = k + threadIdx.x, v = k + threadIdx.y;
        a[threadIdx.y][threadIdx.x] = i < rows && u < inputs ? x[size_t(i) * inputs + u] : 0;
        b[threadIdx.y][threadIdx.x] = j < outputs && v < inputs ? weights[size_t(v) * outputs + j] : 0;
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < ACTOR_TILE; ++p) sum += a[threadIdx.y][p] * b[p][threadIdx.x];
        __syncthreads();
    }
    if (i < rows && j < outputs)
        out[size_t(i) * outputs + j] = hidden ? sum * sigmoid(sum) : sum;
}

__global__ void actorSample(int worlds, int width, int first, const float* logits, ActorNoise noise,
                            float* actions, float* output, ActorRows layout) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= worlds) return;
    size_t base = size_t(first + i) * width;
    const float* logit = logits + size_t(i) * 2 * width;
    float* row = output + size_t(first + i) * layout.stride;
    float* distribution = layout.distribution
        ? layout.distribution + size_t(first + i) * layout.distributionStride : row;
    float lp = 0;
    for (int j = 0; j < width; ++j) {
        float z = noise.fixture ? noise.fixture[base + j] : actorDraw(noise, uint32_t(base + j));
        if (noise.draws) noise.draws[base + j] = z;
        float mu = logit[j], scaleLogit = logit[width + j];
        float scale = softplus(scaleLogit) + 0.001f;
        float raw = mu + scale * z;
        actions[base + j] = tanhf(raw);
        row[layout.raw + j] = raw;
        distribution[layout.mean + j] = mu;
        distribution[layout.logit + j] = scaleLogit;
        float standard = raw / scale - mu / scale;
        lp += -0.5f * standard * standard - 0.9189385332046727f - logf(scale) - jacobian(raw);
    }
    row[layout.logProbability] = lp;
}
