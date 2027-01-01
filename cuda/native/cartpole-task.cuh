namespace cartpole {
struct Result {
    float observation[5], finalObservation[5], reward;
    uint32_t terminated, truncated, steps, random;
};
struct Params {
    float positionRange, angleRange, velocityStddev, low, high, forceScale;
    float positionMargin, velocityMargin, controlBaseline, gaussian, phaseWidth, uniformScale;
    uint32_t episodeLength, nonfiniteExponent, hashA, hashB, increment, uniformShift;
    uint32_t position, cosine, sine, velocity, hingeVelocity, size, actionSize;
};
struct Buffers {
    uint32_t worlds;
    const float* bodies;
    float *actions, *forces;
    uint32_t* mask;
    float4* states;
    Result* results;
};
constexpr unsigned bodyCount = 3, cart = 1, pole = 2, bodyStride = 68;
constexpr unsigned position = 0, rotation = 4, linear = 8, angular = 12;

__device__ uint32_t mix(Params p, uint32_t x) {
    x = (x ^ (x >> 16)) * p.hashA;
    x = (x ^ (x >> 15)) * p.hashB;
    return x ^ (x >> 16);
}
__device__ float uniform(Params p, uint32_t x) {
    return (float(mix(p, x) >> p.uniformShift) + .5f) / p.uniformScale;
}
__device__ void randomize(Buffers b, Params p, unsigned w) {
    auto& row = b.results[w];
    uint32_t state = row.random;
    float x = 2 * p.positionRange * uniform(p, state += p.increment) - p.positionRange;
    float angle = 2 * p.angleRange * uniform(p, state += p.increment) - p.angleRange;
    float radius = p.velocityStddev * sqrtf(-2 * logf(uniform(p, state += p.increment)));
    float phase = p.phaseWidth * uniform(p, state += p.increment);
    b.states[w] = make_float4(x, angle, radius * cosf(phase), radius * sinf(phase));
    row.random = state;
    row.steps = 0;
    b.mask[w] = 1;
}
__device__ void observe(Buffers b, Params p, unsigned w) {
    const float* c = b.bodies + (w * bodyCount + cart) * bodyStride;
    const float* a = c + bodyStride;
    const float *q = a + rotation;
    float* obs = b.results[w].observation;
    obs[p.position] = c[position];
    obs[p.cosine] = 1 - 2 * (q[0] * q[0] + q[2] * q[2]);
    obs[p.sine] = 2 * (q[0] * q[1] - q[2] * q[3]);
    obs[p.velocity] = c[linear];
    obs[p.hingeVelocity] = a[angular + 2] - c[angular + 2];
}
__device__ bool finite(Params p, float x) {
    return (__float_as_uint(x) & p.nonfiniteExponent) != p.nonfiniteExponent;
}
__device__ float tolerance(Params p, float x) {
    return expf(-.5f * x * x * p.gaussian);
}
enum Op { Start, Force, Evaluate, Observe, WriteActions };
template<Op op>
__global__ void run(Buffers b, Params p, uint32_t seed) {
    unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= b.worlds) return;
    auto& row = b.results[w];
    if constexpr (op == Start) {
        row = {};
        row.random = mix(p, seed ^ mix(p, w + 1));
        randomize(b, p, w);
    } else if constexpr (op == Force) {
        b.forces[w] = p.forceScale * fminf(p.high, fmaxf(p.low, b.actions[w]));
    } else if constexpr (op == Observe) {
        if (b.mask[w]) observe(b, p, w);
    } else {
        observe(b, p, w);
        bool valid = true;
        for (unsigned id = cart; id <= pole; ++id) {
            const float* a = b.bodies + (w * bodyCount + id) * bodyStride;
            for (int i = 0; i < 4; ++i) {
                valid &= finite(p, a[rotation + i]);
                if (i < 3) valid &= finite(p, a[position + i]) && finite(p, a[linear + i]) && finite(p, a[angular + i]);
            }
        }
        for (int i = 0; i < 5; ++i) row.finalObservation[i] = row.observation[i];
        const float action = b.actions[w];
        const float centered = (1 + tolerance(p, row.observation[p.position] / p.positionMargin)) / 2;
        const float velocity = (1 + tolerance(p, row.observation[p.hingeVelocity] / p.velocityMargin)) / 2;
        const float control = (p.controlBaseline + fmaxf(0, 1 - action * action)) / (p.controlBaseline + 1);
        row.reward = valid ? ((row.observation[p.cosine] + 1) / 2) * centered * control * velocity : 0;
        row.terminated = !valid;
        row.truncated = ++row.steps >= p.episodeLength && valid;
        b.mask[w] = 0;
        if (row.terminated || row.truncated) randomize(b, p, w);
    }
}

struct Task { Buffers b; Params p; };
napi_value create(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value a[5], out;
    check(napi_get_cb_info(env, info, &argc, a, nullptr, nullptr));
    if (argc != 5) throw std::runtime_error("Invalid Cartpole creation arguments");
    auto result = a[2], body = a[3], params = a[4];
#define WORD(name) field(env, result, #name, offsetof(Result, name) / 4)
    field(env, result, "stride", sizeof(Result) / 4);
    WORD(observation); WORD(finalObservation); WORD(reward); WORD(terminated);
    WORD(truncated); WORD(steps); WORD(random);
#undef WORD
    field(env, body, "stride", bodyStride);
    field(env, body, "position", position);
    field(env, body, "rotation", rotation);
    field(env, body, "linearVelocity", linear);
    field(env, body, "angularVelocity", angular);
    field(env, body, "count", bodyCount);
    field(env, body, "cart", cart);
    field(env, body, "pole", pole);
#define PARAM(name) field(env, params, #name, offsetof(Params, name) / 4)
    field(env, params, "stride", sizeof(Params) / 4);
    PARAM(positionRange); PARAM(angleRange); PARAM(velocityStddev);
    PARAM(low); PARAM(high); PARAM(forceScale);
    PARAM(positionMargin); PARAM(velocityMargin); PARAM(controlBaseline);
    PARAM(gaussian); PARAM(phaseWidth); PARAM(uniformScale);
    PARAM(episodeLength); PARAM(nonfiniteExponent);
    PARAM(hashA); PARAM(hashB); PARAM(increment); PARAM(uniformShift);
    PARAM(position); PARAM(cosine); PARAM(sine); PARAM(velocity); PARAM(hingeVelocity);
    PARAM(size); PARAM(actionSize);
#undef PARAM
    auto task = std::make_unique<Task>();
    auto& b = task->b;
    auto ptr = [&](const char* name) { return address(env, prop(env, a[0], name)); };
    b = {number(env, prop(env, a[0], "worlds")), reinterpret_cast<float*>(ptr("bodies")),
        reinterpret_cast<float*>(ptr("actions")), reinterpret_cast<float*>(ptr("forces")),
        reinterpret_cast<uint32_t*>(ptr("resetMask")), reinterpret_cast<float4*>(ptr("resetStates")),
        reinterpret_cast<Result*>(ptr("results"))};
    const auto* row = data(env, a[1], napi_uint32_array, sizeof(Params) / 4);
    __builtin_memcpy(&task->p, row, sizeof(Params));
    const auto& p = task->p;
    if (p.size != sizeof(Result::observation) / 4 || p.actionSize != 1 ||
        p.position != 0 || p.cosine != 1 || p.sine != 2 || p.velocity != 3 || p.hingeVelocity != 4)
        throw std::runtime_error("Invalid Cartpole observation or action layout");
    check(napi_create_external(env, task.get(), [](napi_env, void* data, void*) { delete static_cast<Task*>(data); }, nullptr, &out));
    task.release();
    return out;
}
napi_value command(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value a[3];
    check(napi_get_cb_info(env, info, &argc, a, nullptr, nullptr));
    if (argc != 3) throw std::runtime_error("Invalid Cartpole command arguments");
    void* ptr;
    check(napi_get_value_external(env, a[0], &ptr));
    const auto& [b, p] = *static_cast<Task*>(ptr);
    unsigned blocks = (b.worlds + 63) / 64;
    const auto op = number(env, a[1]);
    if (op == WriteActions) {
        check(cudaMemcpy(b.actions, data(env, a[2], napi_float32_array, b.worlds),
            b.worlds * sizeof(float), cudaMemcpyHostToDevice));
        return nullptr;
    }
    uint32_t seed = number(env, a[2]);
    switch (op) {
        case Start: run<Start><<<blocks, 64, 0, cudaStreamLegacy>>>(b, p, seed); break;
        case Force: run<Force><<<blocks, 64, 0, cudaStreamLegacy>>>(b, p, seed); break;
        case Evaluate: run<Evaluate><<<blocks, 64, 0, cudaStreamLegacy>>>(b, p, seed); break;
        case Observe: run<Observe><<<blocks, 64, 0, cudaStreamLegacy>>>(b, p, seed); break;
        default: throw std::runtime_error("Invalid Cartpole command");
    }
    check(cudaGetLastError());
    return nullptr;
}
} // namespace cartpole
