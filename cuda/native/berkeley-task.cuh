// Included by go1.cu; the flat parameter and geometry rows come from TypeScript.
namespace berkeley {
constexpr int actions = 12, bodies = 14, observations = 52, values = 114, terms = 21;
constexpr double pi = 3.14159265358979323846;
using V = Vec<double>;
struct Joint {
    double parent, child, frameA[4], frameB[4], offset[3], rest[4], local[4], anchor[3];
    double midpoint, lower, upper, gain, cap, home, hip, knee, pose;
};
struct Params {
    ForwardReward forward;
    double dt, episodeSteps, actionScale, commandRange[3], zeroProbability, commandSteps;
    double pushInterval[2], pushMagnitude[2], translation, halfYaw, poseScale[2], velocity;
    double initialPhase[2], frequency[2], noise[33], floorExtent, floorBottom, floorTop;
    double footExtent[3], footBody[2], gravity, rewardDt, rewardCap, sigma, threshold;
    double heightTarget, swingHeight, phaseSigma, airTime[2], softLimitFactor, weights[terms];
    double root[3], rootRotation[4], centers[bodies - 1][3];
    Joint joints[actions];
};
struct History {
    uint32_t rng, steps, commandStep, pushInterval, pushStep;
    uint32_t renewals, pushes, resets;
    bool fresh, contact[2];
    double command[3], phase[2], frequency, air[2], peak[2];
    double startX, startZ;
    V previousImu;
    float action[actions], force[actions];
};
struct Result {
    float observation[observations], finalObservation[observations], reward;
    uint32_t terminated, truncated, steps;
    float valueObservation[values], finalValueObservation[values], scaledTerms[terms], rawTerms[terms];
};
struct Buffers {
    unsigned worlds;
    float4* rows;
    float* targets;
    uint32_t* mask;
    float4* reset;
    const float* actions;
    Result* results;
    History* history;
    const Params* params;
};
__device__ double draw(History& h) {
    return (hash(h.rng += 0x9e3779b9u) >> 8) * 0x1p-24;
}
__device__ double uniform(History& h, double lower, double upper) {
    return lower + (upper - lower) * draw(h);
}
__device__ double bound(double x, double lo, double hi) { return fmin(hi, fmax(lo, x)); }
__device__ float4 quaternion(const double* p) { return {float(p[0]), float(p[1]), float(p[2]), float(p[3])}; }
__device__ V rotateSample(float4 q, V v) {
    const auto u = xyz<double>(q);
    return (dot(u,u) + double(q.w)*q.w) * v + 2. * cross(u, cross(u,v) + double(q.w)*v);
}
__device__ V zup(V v) { return {v.x, -v.z, v.y}; }
__device__ float4 pack(V v) { return {float(v.x), float(v.y), float(v.z), 0}; }
__device__ float4 yaw(double half) { return {0, 0, float(sin(half)), float(cos(half))}; }
__device__ void command(History& h, const Params& p) {
    for (int k = 0; k < 3; ++k) h.command[k] = uniform(h, -p.commandRange[k], p.commandRange[k]);
    if (draw(h) < p.zeroProbability) for (double& x : h.command) x = 0;
}
struct World {
    float4* rows;
    const Params& p;
    __device__ float4& body(int b, int lane) const { return rows[b * (bodyStride / 4) + lane / 4]; }
    __device__ float4 q(int b) const { return body(b, bodyRotation); }
    __device__ V spin(int b) const { return xyz<double>(body(b, bodyAngular)); }
    __device__ V lever(int b) const { return -1. * rotateSample(q(b), vec<double>(p.centers[b - 1])); }
    __device__ V site(int b) const { return xyz<double>(body(b, bodyPosition)) + lever(b); }
    __device__ V velocity(int b) const { return xyz<double>(body(b, bodyLinear)) + cross(spin(b), lever(b)); }
    __device__ V axis(const Joint& j) const {
        const auto f = j.frameA;
        return rotateSample(q(int(j.parent)), V{2*(f[0]*f[2] + f[3]*f[1]),
            2*(f[1]*f[2] - f[3]*f[0]), 1-2*(f[0]*f[0] + f[1]*f[1])});
    }
    __device__ double angle(const Joint& j) const {
        const auto asDouble = [](float4 q) { return humanoid::Q{q.x, q.y, q.z, q.w}; };
        const auto frame = [](const double* q) { return humanoid::Q{q[0], q[1], q[2], q[3]}; };
        const auto qa = humanoid::multiply(asDouble(q(int(j.parent))), frame(j.frameA));
        const auto qb = humanoid::multiply(asDouble(q(int(j.child))), frame(j.frameB));
        const auto rel = humanoid::multiply(humanoid::inverse(qa), qb);
        const double sign = rel.w < 0 ? -1 : 1;
        return j.midpoint + 2 * atan2(sign * rel.z, fabs(rel.w));
    }
    __device__ bool contact(int b) const {
        const V center = site(b);
        for (int k = 0; k < 8; ++k) {
            const auto v = center + rotateSample(q(b), V{(k & 1 ? 1 : -1) * p.footExtent[0],
                (k & 2 ? 1 : -1) * p.footExtent[1], (k & 4 ? 1 : -1) * p.footExtent[2]});
            if (v.y <= p.floorTop && v.y >= p.floorBottom &&
                fabs(v.x) <= p.floorExtent && fabs(v.z) <= p.floorExtent) return true;
        }
        return false;
    }
};
__device__ void reset(Buffers b, unsigned i, History& h, const Params& p, bool automatic = false) {
    if (!automatic) {
        const uint32_t rng = h.rng;
        h = {};
        h.rng = rng;
    }
    h.steps = 0;
    h.fresh = true;
    V origin[bodies - 1];
    float4 rotation[bodies - 1];
    origin[0] = vec<double>(p.root) + V{uniform(h, -p.translation, p.translation), 0,
        uniform(h, -p.translation, p.translation)};
    const double half = p.forward.enabled ? (uniform(h, -p.forward.yawNoise, p.forward.yawNoise) - p.forward.heading) * .5 : uniform(h, -p.halfYaw, p.halfYaw);
    rotation[0] = multiply(quaternion(p.rootRotation), yaw(half));
    h.startX = float(origin[0].x); h.startZ = float(origin[0].z);
    for (int k = 0; k < actions; ++k) {
        const auto& j = p.joints[k];
        const int a = int(j.parent) - 1, c = int(j.child) - 1;
        const double theta = j.home * uniform(h, p.poseScale[0], p.poseScale[1]);
        rotation[c] = multiply(multiply(multiply(rotation[a], quaternion(j.rest)), yaw(theta * .5)), quaternion(j.local));
        origin[c] = origin[a] + rotate(rotation[a], vec<double>(j.offset)) - rotate(rotation[c], vec<double>(j.anchor));
    }
    const auto v = V{uniform(h, -p.velocity, p.velocity), uniform(h, -p.velocity, p.velocity), uniform(h, -p.velocity, p.velocity)};
    const auto spin = rotate(rotation[0], V{uniform(h, -p.velocity, p.velocity), uniform(h, -p.velocity, p.velocity), uniform(h, -p.velocity, p.velocity)});
    for (int k = 0; k < 2; ++k) {
        h.air[k] = h.peak[k] = 0;
        h.contact[k] = false;
    }
    for (int k = 0; k < actions; ++k) h.action[k] = h.force[k] = 0;
    if (!automatic) {
        h.frequency = uniform(h, p.frequency[0], p.frequency[1]);
        for (int k = 0; k < 2; ++k) h.phase[k] = p.initialPhase[k];
        command(h, p);
        h.pushInterval = uint32_t(round(uniform(h, p.pushInterval[0], p.pushInterval[1]) / p.dt));
    }
    auto* states = b.reset + i * (bodies - 1) * 4;
    for (int k = 0; k < bodies - 1; ++k) {
        const V center = origin[k] + rotate(rotation[k], vec<double>(p.centers[k]));
        states[4 * k] = pack(origin[k]);
        states[4 * k + 1] = rotation[k];
        states[4 * k + 2] = pack(V{v.x, v.z, -v.y} + cross(spin, center - origin[0]));
        states[4 * k + 3] = pack(spin);
    }
    b.mask[i] = 1;
}
struct Sample {
    V imu, local, gyro, gravity, spin, footVelocity[2], origin;
    double height, angle[actions], rate[actions];
    V footPosition[2];
    bool contact[2];
};
__device__ Sample sample(World w) {
    Sample s;
    s.imu = w.velocity(1);
    const auto q = inverse(w.q(1));
    s.local = rotateSample(q, s.imu);
    s.gyro = rotateSample(q, w.spin(1));
    s.gravity = rotateSample(q, V{0, -1, 0});
    s.spin = zup(w.spin(1));
    s.origin = w.site(1);
    s.height = s.origin.y;
    for (int k = 0; k < actions; ++k) {
        const auto& j = w.p.joints[k];
        s.angle[k] = w.angle(j);
        s.rate[k] = dot(w.spin(int(j.child)) - w.spin(int(j.parent)), w.axis(j));
    }
    for (int k = 0; k < 2; ++k) {
        const int b = int(w.p.footBody[k]);
        s.footPosition[k] = w.site(b);
        s.footVelocity[k] = zup(w.velocity(b));
        s.contact[k] = w.contact(b);
    }
    return s;
}
__device__ void observe(const Sample& s, History& h, const Params& p, float4 q, float* o, float* v) {
    const V accel = rotateSample(inverse(q), V{0, p.gravity, 0} +
        (h.fresh ? V{0, 0, 0} : (1 / p.dt) * (s.imu - h.previousImu)));
    h.previousImu = s.imu;
    h.fresh = false;
    for (int k = 0; k < 3; ++k) {
        o[k] = float(s.local[k] + p.noise[k] * uniform(h, -1, 1));
    }
    for (int k = 0; k < 3; ++k) o[3+k] = float(s.gyro[k] + p.noise[3+k] * uniform(h, -1, 1));
    for (int k = 0; k < 3; ++k) o[6+k] = float(s.gravity[k] + p.noise[6+k] * uniform(h, -1, 1));
    for (int k = 0; k < 3; ++k) {
        o[9+k] = float(h.command[k]);
        v[52+k] = float(s.gyro[k]);
        v[55+k] = float(accel[k]);
        v[58+k] = float(s.gravity[k]);
        v[61+k] = float(s.local[k]);
        v[64+k] = float(s.spin[k]);
    }
    if (p.forward.enabled) {
        const auto facing = rotateSample(q, V{1, 0, 0});
        const double heading = atan2(facing.z, facing.x) - p.forward.heading;
        o[9] = float(cos(heading));
        o[10] = float(sin(heading));
        o[11] = float(p.forward.sideways(s.origin.x,s.origin.z,h.startX,h.startZ));
    }
    for (int k = 0; k < actions; ++k) {
        const auto e = s.angle[k] - p.joints[k].home;
        o[12+k] = float(e + p.noise[9+k] * uniform(h, -1, 1));
        v[67+k] = float(e);
    }
    for (int k = 0; k < actions; ++k) {
        o[24+k] = float(s.rate[k] + p.noise[21+k] * uniform(h, -1, 1));
        o[36+k] = h.action[k];
        v[79+k] = float(s.rate[k]);
        v[92+k] = h.force[k];
    }
    v[91] = float(s.height);
    for (int k = 0; k < 2; ++k) {
        o[48+k] = float(cos(h.phase[k]));
        o[50+k] = float(sin(h.phase[k]));
        v[104+k] = s.contact[k];
        for (int j = 0; j < 3; ++j) v[106+3*k+j] = float(s.footVelocity[k][j]);
        v[112+k] = float(h.air[k]);
    }
    for (int k = 0; k < observations; ++k) v[k] = o[k];
}
__device__ double sq(double x) { return x*x; }
__device__ double desired(double phase, double height) {
    const double x = (phase + pi) / (2*pi);
    const double t = x <= 0.5 ? 2*x : 2*x-1;
    const double bezier = t*t*(3-2*t);
    return height * (x <= 0.5 ? bezier : 1-bezier);
}
__device__ bool invalid(double v, bool forward) { return forward ? !isfinite(v) : isnan(v); }
__device__ bool invalid(V v, bool forward) {
    return invalid(v.x, forward) || invalid(v.y, forward) || invalid(v.z, forward);
}
__device__ void transition(Buffers b, unsigned i, World w, History& h, Result& out) {
    const auto s = sample(w);
    const auto& p = w.p;
    V cmd = vec<double>(h.command);
    double headingError = 0;
    if (p.forward.race()) {
        const auto facing = rotateSample(w.q(1), V{1, 0, 0});
        const double heading = headingError = p.forward.relativeHeading(facing.x, facing.z);
        cmd = V{p.forward.target * cos(heading), p.forward.target * sin(heading), 0};
    }
    const double norm = sqrt(dot(cmd, cmd));
    const bool moving = norm > p.threshold;
    const bool forward = p.forward.enabled;
    const bool fallen = forward ? isfinite(s.height) && s.height <= p.forward.minimumHeight : s.gravity.z > 0;
    bool sensorInvalid = invalid(s.height, forward) || invalid(s.gravity, forward) ||
        invalid(s.imu, forward) || invalid(s.spin, forward);
    double term[terms]{}, effort = 0;
    term[0] = exp(-(sq(cmd.x - s.local.x) + sq(cmd.y - s.local.y)) / p.sigma);
    term[1] = exp(-sq(cmd.z - s.gyro.z) / p.sigma);
    term[2] = sq(s.imu.y);
    term[3] = sq(s.spin.x) + sq(s.spin.y);
    term[4] = sq(s.gravity.x) + sq(s.gravity.y);
    term[5] = sq(s.height - p.heightTarget);
    term[14] = 1;
    for (int k = 0; k < actions; ++k) {
        const auto& j = p.joints[k];
        const double a = b.actions[i*actions+k], force = h.force[k], e = s.angle[k] - j.home;
        const double half = (j.upper - j.lower) * .5 * p.softLimitFactor;
        sensorInvalid |= invalid(s.angle[k], forward) || invalid(s.rate[k], forward);
        effort += sq(a);
        term[6] += fabs(force);
        term[7] += sq(a - h.action[k]);
        term[8] += fabs(s.rate[k] * force);
        term[16] += norm < p.threshold ? fabs(e) : 0;
        term[17] += fabs(cmd.y) > p.threshold && j.hip ? fabs(e) : 0;
        term[18] += j.knee ? fabs(e) : 0;
        term[19] += fmax(0., fabs(s.angle[k] - j.midpoint) - half);
        term[20] += sq(e) * j.pose;
    }
    for (int k = 0; k < 2; ++k) {
        const bool first = h.air[k] > 0 && (s.contact[k] || h.contact[k]);
        h.air[k] += p.dt;
        if (forward) sensorInvalid |= invalid(s.footPosition[k], true);
        const double footHeight = s.footPosition[k].y;
        h.peak[k] = fmax(h.peak[k], footHeight);
        term[9] += s.contact[k] ? hypot(s.imu.x, s.imu.z) : 0;
        term[10] += fabs(footHeight - p.swingHeight) * sqrt(hypot(s.footVelocity[k].x, s.footVelocity[k].y));
        term[11] += first ? sq(h.peak[k] / p.swingHeight - 1) : 0;
        term[12] += first && moving ? fmin(h.air[k] - p.airTime[0], p.airTime[1] - p.airTime[0]) : 0;
        term[13] += sq(footHeight - desired(h.phase[k], p.swingHeight));
    }
    term[13] = exp(-term[13] / p.phaseSigma);
    observe(s, h, p, w.q(1), out.finalObservation, out.finalValueObservation);
    if (forward) for (float value : out.finalValueObservation) sensorInvalid |= !isfinite(value);
    const bool healthy = !fallen && !sensorInvalid;
    const bool lateral = p.forward.outside(p.forward.sideways(s.origin.x,s.origin.z,h.startX,h.startZ));
    const unsigned termination = p.forward.termination(fallen, lateral, sensorInvalid);
    term[15] = termination != 0;
    double total = 0;
    for (int k = 0; k < terms; ++k) {
        const double weighted = p.weights[k] == 0 ? 0 : term[k] * p.weights[k] * p.rewardDt * (k == 0 ? p.forward.linearScale(headingError) : 1.);
        out.scaledTerms[k] = float(weighted);
        out.rawTerms[k] = float(term[k]);
        total += weighted;
    }
    out.reward = float(p.forward.enabled && !p.forward.race() ? p.forward.score(s.imu.x,s.imu.z,healthy,effort) : bound(total, 0, p.rewardCap));
    out.steps = ++h.steps;
    out.terminated = termination;
    out.truncated = !termination && h.steps >= unsigned(p.episodeSteps);
    if (++h.commandStep >= unsigned(p.commandSteps)) {
        command(h, p);
        h.commandStep = 0;
        ++h.renewals;
    }
    if (out.terminated) h.commandStep = 0;
    for (int k = 0; k < 2; ++k) {
        h.phase[k] = fmod(h.phase[k] + 2*pi*h.frequency*p.dt + pi, 2*pi) - pi;
    }
    if (out.terminated || out.truncated) {
        // Keep joystick clocks and gait state, but draw fresh physics and
        // clear action and contact history rather than restoring cached data/obs.
        reset(b, i, h, p, true);
        ++h.resets;
    } else {
        b.mask[i] = 0;
        for (int k = 0; k < 2; ++k) {
            h.contact[k] = s.contact[k];
            if (s.contact[k]) h.air[k] = h.peak[k] = 0;
        }
        for (int k = 0; k < actions; ++k) h.action[k] = b.actions[i*actions+k];
        for (int k = 0; k < observations; ++k) out.observation[k] = out.finalObservation[k];
        for (int k = 0; k < values; ++k) out.valueObservation[k] = out.finalValueObservation[k];
    }
}

__global__ void setClocks(Buffers b, unsigned world, unsigned episode, unsigned commandAge, unsigned pushAge) {
    auto& h = b.history[world];
    h.steps = episode;
    h.commandStep = commandAge;
    h.pushStep = pushAge;
}

enum Operation { Initialize, Control, Transition, Observe };
template<Operation op> __global__ void run(Buffers b, uint32_t seed) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.worlds) return;
    const World w{b.rows + i * bodies * (bodyStride / 4), *b.params};
    auto& h = b.history[i];
    auto& r = b.results[i];
    if constexpr (op == Initialize) {
        h.rng = hash(seed ^ hash(i));
        r = {};
        reset(b, i, h, w.p);
    } else if constexpr (op == Control) {
        const double angle = uniform(h, 0, 2*pi);
        const double magnitude = uniform(h, w.p.pushMagnitude[0], w.p.pushMagnitude[1]);
        if (++h.pushStep == h.pushInterval) {
            h.pushStep = 0;
            ++h.pushes;
            const V impulse = {magnitude*cos(angle), 0, -magnitude*sin(angle)};
            // A free-joint velocity impulse translates every link at unchanged relative velocity.
            for (int j = 1; j < bodies; ++j) {
                auto& v = w.body(j, bodyLinear);
                v.x += float(impulse.x);
                v.z += float(impulse.z);
            }
        }
        for (int k = 0; k < actions; ++k) {
            const auto& j = w.p.joints[k];
            const float target = float(j.home) + float(w.p.actionScale) * b.actions[i*actions+k];
            b.targets[i*actions+k] = target;
            h.force[k] = float(bound(j.gain * (bound(target, float(j.lower), float(j.upper)) - w.angle(j)), -j.cap, j.cap));
        }
    } else if constexpr (op == Transition) {
        transition(b, i, w, h, r);
    } else if (b.mask[i]) {
        observe(sample(w), h, w.p, w.q(1), r.observation, r.valueObservation);
    }
}

__global__ void capture(Buffers b, float* output, unsigned steps, unsigned time) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size_t(b.worlds) * values) return;
    const size_t w = i / values, lane = i % values;
    const auto& r = b.results[w];
    if (time < steps) output[(w * steps + time)*values + lane] = r.valueObservation[lane];
    else output[size_t(b.worlds)*steps*values + i] = r.truncated ? r.finalValueObservation[lane] : r.valueObservation[lane];
}
struct Task {
    Buffers b{};
    Params* params{};
    History* history{};
    ~Task() { cudaFree(history); cudaFree(params); }
};
napi_value create(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value a[4], out;
    check(napi_get_cb_info(env, info, &argc, a, nullptr, nullptr));
    if (argc != 4) throw std::runtime_error("Expected Berkeley pointers, parameters and layouts");
    field(env, a[2], "stride", sizeof(Result)/4);
    field(env, a[2], "observations", observations);
    field(env, a[2], "valueObservations", values);
#define RESULT(fieldName) field(env, a[2], #fieldName, offsetof(Result, fieldName)/4)
    RESULT(observation); RESULT(finalObservation); RESULT(reward); RESULT(terminated); RESULT(truncated);
    RESULT(steps); RESULT(valueObservation); RESULT(finalValueObservation); RESULT(scaledTerms); RESULT(rawTerms);
#undef RESULT
    field(env, a[3], "stride", sizeof(Params)/8);
#define P(fieldName) field(env, a[3], #fieldName, offsetof(Params, fieldName)/8)
    P(forward);
    P(dt); P(episodeSteps); P(actionScale); P(commandRange); P(zeroProbability); P(commandSteps);
    P(pushInterval); P(pushMagnitude); P(translation); P(halfYaw); P(poseScale); P(velocity);
    P(initialPhase); P(frequency); P(noise); P(floorExtent); P(floorBottom); P(floorTop); P(footExtent);
    P(footBody); P(gravity); P(rewardDt); P(rewardCap); P(sigma); P(threshold); P(heightTarget);
    P(swingHeight); P(phaseSigma); P(airTime); P(softLimitFactor); P(weights); P(root); P(rootRotation);
    P(centers); P(joints);
#undef P
    auto task = std::make_unique<Task>();
    const auto* params = static_cast<const Params*>(data(env, a[1], napi_float64_array, sizeof(Params)/8));
    auto addr = [&](const char* name) { return address(env, prop(env, a[0], name)); };
    const auto worlds = number(env, prop(env, a[0], "worlds"));
    if (worlds == 0 || params->dt <= 0) throw std::runtime_error("Invalid Berkeley task dimensions");
    check(cudaMalloc(&task->params, sizeof(Params)));
    check(cudaMalloc(&task->history, size_t(worlds)*sizeof(History)));
    check(cudaMemcpy(task->params, params, sizeof(Params), cudaMemcpyHostToDevice));
    task->b = {worlds, reinterpret_cast<float4*>(addr("bodies")), reinterpret_cast<float*>(addr("targets")),
        reinterpret_cast<uint32_t*>(addr("resetMask")), reinterpret_cast<float4*>(addr("resetStates")),
        reinterpret_cast<float*>(addr("actions")), reinterpret_cast<Result*>(addr("results")), task->history,
        task->params};
    check(napi_create_external(env, task.get(), [](napi_env, void* p, void*) { delete static_cast<Task*>(p); }, nullptr, &out));
    task.release();
    return out;
}
napi_value execute(napi_env env, napi_callback_info info) {
    size_t argc = 6;
    napi_value a[6];
    check(napi_get_cb_info(env, info, &argc, a, nullptr, nullptr));
    if (argc < 2) throw std::runtime_error("Expected Berkeley handle and command");
    void* handle;
    check(napi_get_value_external(env, a[0], &handle));
    auto& t = *static_cast<Task*>(handle);
    auto b = t.b;
    const unsigned blocks = (b.worlds+127)/128;
    const unsigned op = number(env, a[1]);
    switch (op) {
        case 0:
            if (argc != 3) throw std::runtime_error("Expected Berkeley reset seed");
            run<Initialize><<<blocks,128,0,cudaStreamLegacy>>>(b, number(env,a[2])); break;
        case 1: run<Control><<<blocks,128,0,cudaStreamLegacy>>>(b,0); break;
        case 2: run<Transition><<<blocks,128,0,cudaStreamLegacy>>>(b,0); break;
        case 3: run<Observe><<<blocks,128,0,cudaStreamLegacy>>>(b,0); break;
        case 4:
            if (argc != 5) throw std::runtime_error("Expected Berkeley value capture output, length and time");
            capture<<<(size_t(b.worlds)*values+255)/256,256,0,cudaStreamLegacy>>>(b,
                reinterpret_cast<float*>(address(env,a[2])), number(env,a[3]), number(env,a[4])); break;
        case 5: {
            if (argc != 3) throw std::runtime_error("Expected Berkeley diagnostics output");
            std::vector<History> rows(b.worlds);
            check(cudaMemcpy(rows.data(), b.history, rows.size()*sizeof(History), cudaMemcpyDeviceToHost));
            auto* out = static_cast<double*>(data(env, a[2], napi_float64_array, size_t(b.worlds)*2));
            for (unsigned i = 0; i < b.worlds; ++i) {
                out[2*i] = rows[i].frequency;
                out[2*i+1] = rows[i].pushInterval;
            }
            break;
        }
        case 6: {
            if (argc != 6 || number(env, a[2]) >= b.worlds) throw std::runtime_error("Invalid Berkeley fixture clocks");
            setClocks<<<1,1,0,cudaStreamLegacy>>>(b, number(env,a[2]), number(env,a[3]), number(env,a[4]), number(env,a[5]));
            break;
        }
        case 7: {
            if (argc != 3) throw std::runtime_error("Expected Berkeley event counts output");
            std::vector<History> rows(b.worlds);
            check(cudaMemcpy(rows.data(), b.history, rows.size()*sizeof(History), cudaMemcpyDeviceToHost));
            auto* out = static_cast<double*>(data(env, a[2], napi_float64_array, size_t(b.worlds)*3));
            for (unsigned i = 0; i < b.worlds; ++i) {
                out[3*i] = rows[i].renewals;
                out[3*i+1] = rows[i].pushes;
                out[3*i+2] = rows[i].resets;
            }
            break;
        }
        case 8: setRaceTarget(env, a[2], &t.params->forward); break;
        default: throw std::runtime_error("Unknown Berkeley task command");
    }
    check(cudaGetLastError());
    return a[0];
}
} // namespace berkeley
