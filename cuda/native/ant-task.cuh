namespace ant {
using humanoid::V;
using humanoid::Q;
using humanoid::dot;
using humanoid::cross;
using humanoid::inverse;
using humanoid::multiply;
using humanoid::xyz;

// ABI dimensions. The task's constants and geometry come from TypeScript.
constexpr unsigned actions = 8, bodyCount = 10;
constexpr unsigned jointAngles = 5, rootLinear = jointAngles + actions,
                   rootAngular = rootLinear + 3, jointRates = rootAngular + 3,
                   observations = jointRates + actions;
struct Joint {
    double parent, child;
    V axis, anchor;
    double home;
};
struct Params {
    double actions, observations, episodeSteps, minHeight, maxHeight, forwardPerDisplacement,
        surviveReward, controlWeight, contactReward, positionNoise, angleNoise, linearNoise,
        angularNoise, bodyCount, bodyStride, position, rotation, linearVelocity, angularVelocity;
    Q up;
    V rootPosition, centers[ant::bodyCount - 1];
    Joint joints[ant::actions];
};
struct Result {
    float observation[observations], finalObservation[observations], reward;
    uint32_t terminated, truncated, steps;
    float forward, survive, control, contact, previousX;
    uint32_t rng;
};
struct ResetBody {
    float4 origin, rotation, linear, angular;
};
struct Buffers {
    unsigned worlds;
    const float* bodies;
    const float* actions;
    uint32_t* mask;
    ResetBody* states;
    Result* results;
};
struct Task {
    Buffers b;
    Params p;
};

__device__ V vector(const float* p) { return {p[0], p[1], p[2]}; }
__device__ Q quaternion(const float* p) { return {p[0], p[1], p[2], p[3]}; }
__device__ float4 pack(V v) { return {float(v.x), float(v.y), float(v.z), 0}; }
__device__ float4 pack(Q q) { return {float(q.x), float(q.y), float(q.z), float(q.w)}; }
// A sandwich also works on float32 body quaternions whose norms are not exactly one.
__device__ V rotateBody(Q q, V v) {
    return xyz(multiply(multiply(q, Q{v.x, v.y, v.z, 0}), inverse(q)));
}

// Expand q * v * conjugate(q), retaining the norm factor for non-unit q.
template <class S> __device__ humanoid::Vec<S> rotateObserved(humanoid::Quat<S> q, humanoid::Vec<S> v) {
    const auto axis = xyz(q);
    const S norm = dot(axis, axis) + q.w * q.w;
    const auto t = cross(axis, v) * S(2);
    return v * norm + t * q.w + cross(axis, t);
}

struct World {
    const float* rows;
    const Params& p;
    __device__ const float* body(unsigned i) const { return rows + i * unsigned(p.bodyStride); }
    __device__ Q rotation(unsigned i) const { return quaternion(body(i) + unsigned(p.rotation)); }
    __device__ V angular(unsigned i) const { return vector(body(i) + unsigned(p.angularVelocity)); }
    __device__ V root() const { return vector(body(1) + unsigned(p.position)); }
    __device__ void observe(float* o) const {
        const auto q = rotation(1);
        const auto zup = inverse(p.up);
        const auto torso = multiply(zup, q);
        o[0] = float(root().y);
        o[1] = float(torso.w);
        o[2] = float(torso.x);
        o[3] = float(torso.y);
        o[4] = float(torso.z);
        const auto v = rotateObserved(zup, vector(body(1) + unsigned(p.linearVelocity)));
        const auto w = rotateObserved(inverse(q), angular(1));
        o[rootLinear] = float(v.x);
        o[rootLinear + 1] = float(v.y);
        o[rootLinear + 2] = float(v.z);
        o[rootAngular] = float(w.x);
        o[rootAngular + 1] = float(w.y);
        o[rootAngular + 2] = float(w.z);
        for (unsigned j = 0; j < actions; ++j) {
            const auto& joint = p.joints[j];
            const unsigned a = joint.parent, b = joint.child;
            const auto qa = humanoid::narrow(rotation(a));
            const auto axis = humanoid::narrow(joint.axis);
            const auto rel = multiply(inverse(qa), humanoid::narrow(rotation(b)));
            const float projected = dot(xyz(rel), axis);
            o[jointAngles + j] = 2 * atan2f(rel.w < 0 ? -projected : projected, fabsf(rel.w));
            o[jointRates + j] = dot(humanoid::narrow(angular(b)) - humanoid::narrow(angular(a)),
                                    rotateObserved(qa, axis));
        }
    }
};

// The Go1 counter/hash stream, with an open uniform for Box–Muller.
__device__ double uniform(uint32_t& rng) {
    return (double(hash(rng += 0x9e3779b9u)) + 0.5) * 0x1p-32;
}
__device__ double noise(uint32_t& rng, double scale) { return (2 * uniform(rng) - 1) * scale; }
__device__ double normal(uint32_t& rng, double scale) {
    const double u = uniform(rng), v = uniform(rng);
    return scale * sqrt(-2 * log(u)) * cospi(2 * v);
}

__device__ void sample(ResetBody* states, uint32_t& rng, const Params& p) {
    V origin[bodyCount - 1], linear[bodyCount - 1], angular[bodyCount - 1];
    Q rotation[bodyCount - 1];
    origin[0] = p.rootPosition + V{noise(rng, p.positionNoise), noise(rng, p.positionNoise),
                                   noise(rng, p.positionNoise)};
    Q q{noise(rng, p.angleNoise), noise(rng, p.angleNoise), noise(rng, p.angleNoise),
        1 + noise(rng, p.angleNoise)};
    const double norm = sqrt(dot(xyz(q), xyz(q)) + q.w * q.w);
    rotation[0] = multiply(p.up, {q.x / norm, q.y / norm, q.z / norm, q.w / norm});
    linear[0] = V{normal(rng, p.linearNoise), normal(rng, p.linearNoise),
                  normal(rng, p.linearNoise)};
    angular[0] = rotateBody(rotation[0], {normal(rng, p.angularNoise), normal(rng, p.angularNoise),
                                          normal(rng, p.angularNoise)});
    for (const auto& j : p.joints) {
        const unsigned a = unsigned(j.parent) - 1, b = unsigned(j.child) - 1;
        const double half = (j.home + noise(rng, p.angleNoise)) * 0.5;
        const V v = j.axis * sin(half);
        rotation[b] = multiply(rotation[a], {v.x, v.y, v.z, cos(half)});
        const V offset = rotateBody(rotation[a], j.anchor);
        origin[b] = origin[a] + offset;
        linear[b] = linear[a] + cross(angular[a], offset);
        angular[b] = angular[a] + rotateBody(rotation[a], j.axis) * normal(rng, p.angularNoise);
    }
    for (unsigned i = 0; i < bodyCount - 1; ++i) {
        const V comLinear = linear[i] + cross(angular[i], rotateBody(rotation[i], p.centers[i]));
        states[i] = {pack(origin[i]), pack(rotation[i]), pack(comLinear), pack(angular[i])};
    }
}

enum Op { Reset, Evaluate, Observe };
template <Op op> __global__ void run(Buffers b, Params p, uint32_t seed) {
    const unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= b.worlds) return;
    auto& r = b.results[w];
    const World world{b.bodies + w * bodyCount * unsigned(p.bodyStride), p};
    auto* states = b.states + w * (bodyCount - 1);
    if constexpr (op == Reset) {
        r = {};
        r.rng = hash(seed ^ hash(w));
        b.mask[w] = 1;
        sample(states, r.rng, p);
    } else if constexpr (op == Observe) {
        if (b.mask[w]) {
            world.observe(r.observation);
            r.previousX = float(world.root().x);
        }
    } else {
        world.observe(r.finalObservation);
        for (unsigned i = 0; i < observations; ++i) r.observation[i] = r.finalObservation[i];
        const auto pos = world.root();
        r.forward = float((pos.x - r.previousX) * p.forwardPerDisplacement);
        r.previousX = float(pos.x);
        r.survive = float(p.surviveReward);
        double squares = 0;
        for (unsigned j = 0; j < actions; ++j) {
            const double a = b.actions[w * actions + j];
            squares += a * a;
        }
        r.control = float(-p.controlWeight * squares);
        r.contact = float(p.contactReward);
        r.reward = r.forward + r.survive + r.control + r.contact;
        r.terminated = pos.y < p.minHeight || pos.y > p.maxHeight;
        r.truncated = ++r.steps == unsigned(p.episodeSteps) && !r.terminated;
        b.mask[w] = r.terminated || r.truncated;
        if (b.mask[w]) {
            r.steps = 0;
            sample(states, r.rng, p);
        }
    }
}

napi_value create(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value a[4], out;
    check(napi_get_cb_info(env, info, &argc, a, nullptr, nullptr));
    if (argc != 4) throw std::runtime_error("Invalid Ant task arguments");
#define WORD(name) field(env, a[2], #name, offsetof(Result, name) / 4)
    field(env, a[2], "stride", sizeof(Result) / 4);
    field(env, a[2], "observations", observations);
    WORD(observation);
    WORD(finalObservation);
    WORD(reward);
    WORD(terminated);
    WORD(truncated);
    WORD(steps);
    WORD(forward);
    WORD(survive);
    WORD(control);
    WORD(contact);
    WORD(previousX);
    WORD(rng);
#undef WORD
#define PARAM(name) field(env, a[3], #name, offsetof(Params, name) / 8)
    field(env, a[3], "stride", sizeof(Params) / 8);
    PARAM(actions);
    PARAM(observations);
    PARAM(episodeSteps);
    PARAM(minHeight);
    PARAM(maxHeight);
    PARAM(forwardPerDisplacement);
    PARAM(surviveReward);
    PARAM(controlWeight);
    PARAM(contactReward);
    PARAM(positionNoise);
    PARAM(angleNoise);
    PARAM(linearNoise);
    PARAM(angularNoise);
    PARAM(bodyCount);
    PARAM(bodyStride);
    PARAM(position);
    PARAM(rotation);
    PARAM(linearVelocity);
    PARAM(angularVelocity);
    PARAM(up);
    PARAM(rootPosition);
    PARAM(centers);
    PARAM(joints);
#undef PARAM
    auto task = std::make_unique<Task>();
    auto ptr = [&](const char* name) { return address(env, prop(env, a[0], name)); };
    task->b = {number(env, prop(env, a[0], "worlds")), reinterpret_cast<float*>(ptr("bodies")),
               reinterpret_cast<float*>(ptr("actions")), reinterpret_cast<uint32_t*>(ptr("resetMask")),
               reinterpret_cast<ResetBody*>(ptr("resetStates")), reinterpret_cast<Result*>(ptr("results"))};
    __builtin_memcpy(&task->p, data(env, a[1], napi_float64_array, sizeof(Params) / 8), sizeof(Params));
    const auto& p = task->p;
    if (p.actions != actions || p.observations != observations || p.bodyCount != bodyCount ||
        p.bodyStride != 68 ||
        p.position != 0 || p.rotation != 4 || p.linearVelocity != 8 || p.angularVelocity != 12)
        throw std::runtime_error("Invalid Ant body or observation layout");
    for (unsigned i = 0; i < actions; ++i) {
        const auto& j = p.joints[i];
        if (j.child != i + 2 || j.parent < 1 || j.parent >= j.child)
            throw std::runtime_error("Invalid Ant joint layout");
    }
    check(napi_create_external(env, task.get(),
        [](napi_env, void* data, void*) { delete static_cast<Task*>(data); }, nullptr, &out));
    task.release();
    return out;
}

napi_value command(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value a[3];
    check(napi_get_cb_info(env, info, &argc, a, nullptr, nullptr));
    if (argc < 2) throw std::runtime_error("Expected Ant task and command");
    void* external;
    check(napi_get_value_external(env, a[0], &external));
    auto& t = *static_cast<Task*>(external);
    constexpr unsigned threads = 128;
    const auto blocks = (t.b.worlds + threads - 1) / threads;
    switch (number(env, a[1])) {
        case Reset:
            if (argc != 3) throw std::runtime_error("Expected Ant reset seed");
            run<Reset><<<blocks, threads>>>(t.b, t.p, number(env, a[2]));
            break;
        case Evaluate: run<Evaluate><<<blocks, threads>>>(t.b, t.p, 0); break;
        case Observe: run<Observe><<<blocks, threads>>>(t.b, t.p, 0); break;
        default: throw std::runtime_error("Invalid Ant task command");
    }
    check(cudaGetLastError());
    return a[0];
}
} // namespace ant
