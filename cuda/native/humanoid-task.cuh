namespace humanoid {
// Fixed row dimensions are ABI checks, not task parameters.
constexpr unsigned actions = 21, observations = 67, bodyCount = 14, groupCount = 12,
                   landmarkCount = 4;
template <class S> struct Vec {
    S x, y, z;
};
template <class S> struct Quat {
    S x, y, z, w;
};
using V = Vec<double>;
using Q = Quat<double>;
using F = Vec<float>;
using Qf = Quat<float>;
struct Landmark {
    double body;
    V offset;
};
struct Body {
    V center;
    double mass;
};
struct Group {
    double parent, child, size, sign, handed;
    Q inverseRest;
    V first, a, b, c;
};
struct Params {
    double jointAngles, headHeight, extremities, vertical, comVelocity, rootVelocity, torsoSpin,
        jointRates;
    double standHeight, heightMargin, standFalloff, uprightMargin, controlBaseline, moveWeight,
        targetSpeed;
    double actions, observations, torso, episodeLength, firstBody, invalidReward, quaternion,
        vectors[3];
    double bodyStride, position, rotation, linearVelocity, angularVelocity;
    V head;
    Landmark landmarks[landmarkCount];
    Body bodies[bodyCount];
    Group groups[groupCount];
};
struct Result {
    float observation[observations], finalObservation[observations], reward;
    uint32_t terminated, truncated, steps, state;
};
struct Buffers {
    unsigned worlds;
    const float* bodies;
    const float* actions;
    uint32_t* mask;
    Result* results;
};
struct Task {
    Buffers b;
    Params p;
};

template <class S> __device__ Vec<S> operator+(Vec<S> a, Vec<S> b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
template <class S> __device__ Vec<S> operator-(Vec<S> a, Vec<S> b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
template <class S> __device__ Vec<S> operator*(Vec<S> a, S s) {
    return {a.x * s, a.y * s, a.z * s};
}
template <class S> __device__ S dot(Vec<S> a, Vec<S> b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
template <class S> __device__ Vec<S> cross(Vec<S> a, Vec<S> b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <class S> __device__ Vec<S> xyz(Quat<S> q) { return {q.x, q.y, q.z}; }
template <class S> __device__ Quat<S> inverse(Quat<S> q) { return {-q.x, -q.y, -q.z, q.w}; }
__device__ Qf narrow(Q q) { return {float(q.x), float(q.y), float(q.z), float(q.w)}; }
__device__ F narrow(V v) { return {float(v.x), float(v.y), float(v.z)}; }
template <class S> __device__ Quat<S> multiply(Quat<S> a, Quat<S> b) {
    const auto v = xyz(b) * a.w + xyz(a) * b.w + cross(xyz(a), xyz(b));
    return {v.x, v.y, v.z, a.w * b.w - dot(xyz(a), xyz(b))};
}
template <class S> __device__ Vec<S> rotate(Quat<S> q, Vec<S> v) {
    const auto t = cross(xyz(q), v) * S(2);
    return v + t * q.w + cross(xyz(q), t);
}
// Match the shader's fused float32 matrix products outside the wide rate solve.
__device__ F rotate(Qf q, F v) {
    const auto [x, y, z, w] = q;
    return {
        fmaf(1 - 2 * fmaf(y, y, z * z), v.x,
             fmaf(2 * fmaf(x, y, -z * w), v.y, 2 * fmaf(x, z, y * w) * v.z)),
        fmaf(2 * fmaf(x, y, z * w), v.x,
             fmaf(1 - 2 * fmaf(x, x, z * z), v.y, 2 * fmaf(y, z, -x * w) * v.z)),
        fmaf(2 * fmaf(x, z, -y * w), v.x,
             fmaf(2 * fmaf(y, z, x * w), v.y, (1 - 2 * fmaf(x, x, y * y)) * v.z)),
    };
}
__device__ F zup(F v) { return {v.x, -v.z, v.y}; }
__device__ V vec(const float* row) { return {row[0], row[1], row[2]}; }
__device__ void put(float* out, double offset, F v) {
    auto i = unsigned(offset);
    out[i] = v.x;
    out[i + 1] = v.y;
    out[i + 2] = v.z;
}
struct World {
    const float* rows;
    const Params& p;
    __device__ const float* body(unsigned id) const { return rows + id * unsigned(p.bodyStride); }
    __device__ Q quat(unsigned id) const {
        auto q = body(id) + unsigned(p.rotation);
        return {q[0], q[1], q[2], q[3]};
    }
    __device__ V angular(unsigned id) const { return vec(body(id) + unsigned(p.angularVelocity)); }
    __device__ V linear(unsigned id) const { return vec(body(id) + unsigned(p.linearVelocity)); }
    __device__ F origin(unsigned id, Qf q) const {
        return narrow(vec(body(id) + unsigned(p.position))) -
               rotate(q, narrow(p.bodies[id].center));
    }
    __device__ bool invalid() const {
        for (unsigned b = p.firstBody; b < bodyCount; ++b) {
            const auto* row = body(b);
            for (unsigned j = 0; j < 4; ++j)
                if (isnan(row[unsigned(p.quaternion) + j]))
                    return true;
            for (double lane : p.vectors)
                for (unsigned j = 0; j < 3; ++j)
                    if (isnan(row[unsigned(lane) + j]))
                        return true;
        }
        return false;
    }
    __device__ void observe(float* out) const {
        unsigned i = 0;
        auto* angle = out + unsigned(p.jointAngles);
        auto* rate = out + unsigned(p.jointRates);
        for (const auto& g : p.groups) {
            const Q qa = quat(g.parent), qb = quat(g.child);
            const Qf rel =
                multiply(narrow(g.inverseRest), multiply(inverse(narrow(qa)), narrow(qb)));
            const F a = narrow(g.a), b = narrow(g.b), c = narrow(g.c);
            const float handed = g.handed;
            const V omega = angular(g.child) - angular(g.parent);
            // The motor-dual solve needs the residual precision of the reference.
            const V last = rotate(qb, g.c);
            if (g.size == 1) {
                const float t = dot(xyz(rel), c);
                angle[i] = atan2f(2 * rel.w * t, rel.w * rel.w - t * t);
                rate[i++] = dot(omega, last);
                continue;
            }
            const V first = rotate(qa, g.first);
            const V normal = cross(first, last);
            const double det = dot(normal, normal);
            const F rc = rotate(rel, c);
            angle[i] = atan2f(-handed * dot(b, rc), dot(c, rc));
            rate[i++] = dot(omega, cross(last, normal)) / det;
            if (g.size == 3) {
                angle[i] = asinf(fmaxf(-1.f, fminf(1.f, handed * dot(a, rc))));
                rate[i++] = g.sign * dot(omega, normal) / sqrt(det);
            }
            angle[i] = atan2f(-handed * dot(a, rotate(rel, b)), dot(a, rotate(rel, a)));
            rate[i++] = dot(omega, cross(normal, first)) / det;
        }
        const Qf q = narrow(quat(p.torso)), qi = inverse(q);
        const F pos = origin(p.torso, q), spin = narrow(angular(p.torso));
        out[unsigned(p.headHeight)] = (pos + rotate(q, narrow(p.head))).y;
        for (unsigned k = 0; k < landmarkCount; ++k) {
            const auto& l = p.landmarks[k];
            const Qf ql = narrow(quat(l.body));
            put(out, p.extremities + 3 * k,
                rotate(qi, origin(l.body, ql) + rotate(ql, narrow(l.offset)) - pos));
        }
        F com{};
        double mass = 0;
        for (unsigned b = 0; b < bodyCount; ++b) {
            const double m = p.bodies[b].mass;
            if (m != 0)
                com = com + narrow(linear(b)) * float(m);
            mass += m;
        }
        put(out, p.vertical, rotate(qi, {0, 1, 0}));
        put(out, p.comVelocity, zup(com * (1 / float(mass))));
        put(out, p.rootVelocity,
            zup(narrow(linear(p.torso)) -
                cross(spin, rotate(q, narrow(p.bodies[unsigned(p.torso)].center)))));
        put(out, p.torsoSpin, rotate(qi, spin));
    }
};

enum Op { Reset, Evaluate, Observe };
template <Op op> __global__ void run(Buffers b, const __grid_constant__ Params p) {
    const unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= b.worlds)
        return;
    auto& r = b.results[w];
    const World world{b.bodies + w * bodyCount * unsigned(p.bodyStride), p};
    if constexpr (op == Reset) {
        r = {};
        b.mask[w] = 1;
    } else if constexpr (op == Observe) {
        if (b.mask[w])
            world.observe(r.observation);
    } else {
        world.observe(r.finalObservation);
        for (unsigned i = 0; i < observations; ++i)
            r.observation[i] = r.finalObservation[i];
        const bool invalid = world.invalid();
        auto* o = r.observation;
        float height =
            fmaxf(0, (float(p.standHeight) - o[unsigned(p.headHeight)]) / float(p.heightMargin));
        float stand = expf(-float(p.standFalloff) * height * height);
        float upright =
            fminf(1, fmaxf(0, (o[unsigned(p.vertical) + 2] + 1) / float(p.uprightMargin)));
        float control = 0;
        for (unsigned j = 0; j < actions; ++j) {
            float a = b.actions[w * actions + j];
            control += fmaxf(0, 1 - a * a);
        }
        control = (float(p.controlBaseline) + control / actions) / (float(p.controlBaseline) + 1);
        const auto c = unsigned(p.comVelocity);
        float speed = sqrtf(o[c] * o[c] + o[c + 1] * o[c + 1]);
        float moving = (float(p.moveWeight) * fminf(speed, float(p.targetSpeed)) + 1) /
                       (float(p.moveWeight) + 1);
        r.reward = invalid ? p.invalidReward : stand * upright * control * moving;
        r.terminated = invalid;
        r.truncated = ++r.steps >= p.episodeLength && !invalid;
        b.mask[w] = r.terminated || r.truncated;
        if (b.mask[w])
            r.steps = 0;
    }
}

napi_value create(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value a[4], out;
    check(napi_get_cb_info(env, info, &argc, a, nullptr, nullptr));
    if (argc != 4)
        throw std::runtime_error("Invalid humanoid task arguments");
#define WORD(name) field(env, a[2], #name, offsetof(Result, name) / 4)
    field(env, a[2], "stride", sizeof(Result) / 4);
    WORD(observation);
    WORD(finalObservation);
    WORD(reward);
    WORD(terminated);
    WORD(truncated);
    WORD(steps);
    WORD(state);
#undef WORD
#define PARAM(name) field(env, a[3], #name, offsetof(Params, name) / 8)
    field(env, a[3], "stride", sizeof(Params) / 8);
    PARAM(jointAngles);
    PARAM(headHeight);
    PARAM(extremities);
    PARAM(vertical);
    PARAM(comVelocity);
    PARAM(rootVelocity);
    PARAM(torsoSpin);
    PARAM(jointRates);
    PARAM(standHeight);
    PARAM(heightMargin);
    PARAM(standFalloff);
    PARAM(uprightMargin);
    PARAM(controlBaseline);
    PARAM(moveWeight);
    PARAM(targetSpeed);
    PARAM(actions);
    PARAM(observations);
    PARAM(torso);
    PARAM(episodeLength);
    PARAM(firstBody);
    PARAM(invalidReward);
    PARAM(quaternion);
    PARAM(vectors);
    PARAM(bodyStride);
    PARAM(position);
    PARAM(rotation);
    PARAM(linearVelocity);
    PARAM(angularVelocity);
    PARAM(head);
    PARAM(landmarks);
    PARAM(bodies);
    PARAM(groups);
#undef PARAM
    auto task = std::make_unique<Task>();
    auto ptr = [&](const char* name) { return address(env, prop(env, a[0], name)); };
    task->b = {number(env, prop(env, a[0], "worlds")), reinterpret_cast<float*>(ptr("bodies")),
               reinterpret_cast<float*>(ptr("actions")),
               reinterpret_cast<uint32_t*>(ptr("resetMask")),
               reinterpret_cast<Result*>(ptr("results"))};
    __builtin_memcpy(&task->p, data(env, a[1], napi_float64_array, sizeof(Params) / 8),
                     sizeof(Params));
    const auto& p = task->p;
    if (p.actions != actions || p.observations != observations || p.bodyStride != 68 ||
        p.position != 0 || p.rotation != 4 || p.linearVelocity != 8 || p.angularVelocity != 12 ||
        p.quaternion != p.rotation || p.vectors[0] != p.position ||
        p.vectors[1] != p.linearVelocity || p.vectors[2] != p.angularVelocity ||
        p.jointAngles != 0 || p.headHeight != actions || p.extremities != p.headHeight + 1 ||
        p.vertical != p.extremities + 3 * landmarkCount || p.comVelocity != p.vertical + 3 ||
        p.rootVelocity != p.comVelocity + 3 || p.torsoSpin != p.rootVelocity + 3 ||
        p.jointRates != p.torsoSpin + 3 || p.jointRates + actions != observations ||
        p.torso >= bodyCount || p.firstBody >= bodyCount)
        throw std::runtime_error("Invalid humanoid body or observation layout");
    unsigned n = 0;
    for (const auto& g : p.groups) {
        if (g.parent >= bodyCount || g.child >= bodyCount ||
            (g.size != 1 && g.size != 2 && g.size != 3))
            throw std::runtime_error("Invalid humanoid joint group");
        n += g.size;
    }
    if (n != actions)
        throw std::runtime_error("Invalid humanoid joint count");
    for (const auto& l : p.landmarks)
        if (l.body >= bodyCount)
            throw std::runtime_error("Invalid humanoid landmark body");
    check(napi_create_external(
        env, task.get(), [](napi_env, void* data, void*) { delete static_cast<Task*>(data); },
        nullptr, &out));
    task.release();
    return out;
}

napi_value command(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value a[2];
    check(napi_get_cb_info(env, info, &argc, a, nullptr, nullptr));
    if (argc != 2)
        throw std::runtime_error("Invalid humanoid command arguments");
    void* ptr;
    check(napi_get_value_external(env, a[0], &ptr));
    const auto& [b, p] = *static_cast<Task*>(ptr);
    const unsigned blocks = (b.worlds + 63) / 64;
    switch (number(env, a[1])) {
    case Reset:
        run<Reset><<<blocks, 64, 0, cudaStreamLegacy>>>(b, p);
        break;
    case Evaluate:
        run<Evaluate><<<blocks, 64, 0, cudaStreamLegacy>>>(b, p);
        break;
    case Observe:
        run<Observe><<<blocks, 64, 0, cudaStreamLegacy>>>(b, p);
        break;
    default:
        throw std::runtime_error("Invalid humanoid command");
    }
    check(cudaGetLastError());
    return nullptr;
}
} // namespace humanoid
