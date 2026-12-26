// Included by go1.cu. All task data is uploaded by src/go1-task.ts.
struct Result {
    float observation[48], finalObservation[48], reward;
    uint32_t terminated, truncated, steps, state;
    float valueObservation[123], finalValueObservation[123], terms[16];
};
constexpr int observations = sizeof(Result::observation) / sizeof(float);
constexpr int valueObservations = sizeof(Result::valueObservation) / sizeof(float);
constexpr int rewardTerms = sizeof(Result::terms) / sizeof(float);
constexpr int cachedWords = observations + valueObservations;

struct History {
    uint32_t rng, wait, steps, fresh;
    float command[3], startX, previousVelocity[4], previousResidual[3], action[12], force[12], startZ;
    float contact[4], air[4], peak[4];
};
struct ResetPose {
    double position[3], rotation[4], center[3];
};
struct Joint {
    double parent, child, axis[3], midpoint, lower, upper, cap, home, softLower, softUpper, poseFactor;
};
struct Foot {
    double body, lever[3];
};
struct Params {
    ForwardReward forward;
    double commandRange[3], nonzero[3], replace, meanWait;
    double translation, halfYaw, linear, angular, pivot;
    double noise[33], actionScale, driveGain, imuLever[3];
    double floorExtent, floorBottom, floorTop, radius, gravity, hz, dt, episodeSteps;
    double rewardDt, rewardCap, moving, sigma, swingHeight, airTime, weights[16];
    ResetPose pose[13];
    Joint joint[12];
    Foot foot[4];
    double bodyCount, resetBodyCount, targetCount, bodyStride;
    double position, rotation, linearVelocity, angularVelocity, torso;
};

// Borrowed physics ABI, verified against the TypeScript row at create.
constexpr int resetBodyCount = sizeof(Params::pose) / sizeof(ResetPose);
constexpr int bodyCount = resetBodyCount + 1; // ground
constexpr int targetCount = sizeof(Params::joint) / sizeof(Joint);
constexpr int footCount = sizeof(Params::foot) / sizeof(Foot);
constexpr int bodyStride = 68; // f32 words
constexpr int bodyPosition = 0, bodyRotation = 4, bodyLinear = 8, bodyAngular = 12;
constexpr int vec4Words = sizeof(float4) / sizeof(float);
constexpr int resetVec4s = 4;

template <class T> struct Vec {
    T x, y, z;
    __device__ T operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
};
template <class T> __device__ Vec<T> operator+(Vec<T> a, Vec<T> b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
template <class T> __device__ Vec<T> operator-(Vec<T> a, Vec<T> b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
template <class T> __device__ Vec<T> operator*(T s, Vec<T> a) {
    return {s * a.x, s * a.y, s * a.z};
}
template <class T> __device__ T dot(Vec<T> a, Vec<T> b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
template <class T> __device__ Vec<T> cross(Vec<T> a, Vec<T> b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <class T, class U> __device__ Vec<T> xyz(U a) {
    return {T(a.x), T(a.y), T(a.z)};
}
template <class T> __device__ Vec<T> vec(const double *a) {
    return {T(a[0]), T(a[1]), T(a[2])};
}
template <class T> __device__ Vec<T> rotate(float4 q, Vec<T> v) {
    auto u = xyz<T>(q);
    return v + T(2) * cross(u, cross(u, v) + T(q.w) * v);
}
__device__ float4 inverse(float4 q) {
    return {-q.x, -q.y, -q.z, q.w};
}
__device__ float4 multiply(float4 a, float4 b) {
    auto u = xyz<float>(a), v = xyz<float>(b);
    auto t = a.w * v + b.w * u + cross(u, v);
    return {t.x, t.y, t.z, a.w * b.w - dot(u, v)};
}
__device__ Vec<float> zup(Vec<float> v) {
    return {v.x, -v.z, v.y};
}
__device__ float4 word(Vec<float> a) {
    return {a.x, a.y, a.z, 0};
}
__device__ uint32_t hash(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}
__device__ float random(History &h) {
    return (hash(h.rng += 0x9e3779b9u) >> 8) * 0x1p-24f;
}
__device__ float signedDraw(History &h) {
    return 2 * random(h) - 1;
}
__device__ Vec<float> signed3(History &h) {
    return {signedDraw(h), signedDraw(h), signedDraw(h)};
}
__device__ uint32_t wait(History &h, const Params &p) {
    return uint32_t(round(-p.meanWait * log1p(-double(random(h)))));
}
__device__ float clamp(float a, float lo, float hi) {
    return fminf(fmaxf(a, lo), hi);
}

struct TaskBuffers {
    const float4 *bodies;
    float *targets;
    uint32_t *mask;
    float4 *reset;
    const float *actions;
    Result *results;
    History *history;
    float *first;
    const Params *params;
    uint32_t worlds;
};
struct World {
    const float4 *bodies;
    const Params &p;
    __device__ float4 body(int b, int lane) const {
        return bodies[b * (bodyStride / vec4Words) + lane / vec4Words];
    }
    __device__ float4 q(int b) const { return body(b, bodyRotation); }
    __device__ int torso() const { return int(p.torso); }
    template <class T> __device__ Vec<T> omega(int b) const { return xyz<T>(body(b, bodyAngular)); }
    template <class T> __device__ Vec<T> velocity(int b, const double *lever) const {
        return xyz<T>(body(b, bodyLinear)) + cross(omega<T>(b), rotate(q(b), vec<T>(lever)));
    }
    // The WGSL pairs f32 words here; use the oracle's double hinge coordinate.
    __device__ double angle(int i) const {
        const Joint &j = p.joint[i];
        const float4 a = q(int(j.parent)), c = q(int(j.child));
        const auto av = xyz<double>(a), cv = xyz<double>(c), axis = vec<double>(j.axis);
        const double z =
            double(a.w) * dot(cv, axis) - double(c.w) * dot(av, axis) + dot(cross(cv, av), axis);
        const double w = double(a.w) * c.w + dot(av, cv);
        const double theta = 2 * atan2(z, w);
        constexpr double pi = 3.14159265358979323846;
        return theta - 2 * pi * floor((theta - j.midpoint + pi) / (2 * pi));
    }
    __device__ void joints(float *angles, float *rates) const {
        for (int i = 0; i < targetCount; i++) {
            int parent = int(p.joint[i].parent);
            angles[i] = float(angle(i));
            rates[i] = float(dot(rotate(q(parent), vec<double>(p.joint[i].axis)),
                                 omega<double>(int(p.joint[i].child)) - omega<double>(parent)));
        }
    }
    __device__ void feet(Vec<float> *out) const {
        for (int k = 0; k < footCount; k++)
            out[k] = zup(velocity<float>(int(p.foot[k].body), p.foot[k].lever));
    }
};
__device__ World world(TaskBuffers b, unsigned i) {
    return {b.bodies + i * bodyCount * (bodyStride / vec4Words), *b.params};
}

__global__ void initialize(TaskBuffers b, uint32_t seed) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.worlds)
        return;
    const Params &p = *b.params;
    History h{};
    h.rng = hash(seed ^ hash(i));
    const Vec<float> translation{float(p.translation) * signedDraw(h), 0,
                                 float(p.translation) * signedDraw(h)};
    const float half = p.forward.enabled
        ? float((p.forward.yawNoise * signedDraw(h) - p.forward.heading) * .5)
        : float(p.halfYaw) * signedDraw(h);
    const float4 yaw{0, sinf(half), 0, cosf(half)};
    const auto linear = float(p.linear) * signed3(h);
    const auto &root = p.pose[int(p.torso) - 1].rotation;
    const auto spin =
        rotate(multiply(yaw, {float(root[0]), float(root[1]), float(root[2]), float(root[3])}),
               float(p.angular) * signed3(h));
    h.fresh = 1;
    h.wait = wait(h, p);
    for (int k = 0; k < 3; k++)
        h.command[k] = float(p.commandRange[k]) * signedDraw(h);
    auto states = b.reset + i * resetBodyCount * resetVec4s;
    for (int k = 0; k < resetBodyCount; k++) {
        const auto &pose = p.pose[k];
        const auto &q = pose.rotation;
        const auto pos = translation + rotate(yaw, vec<float>(pose.position));
        const auto rot = multiply(yaw, {float(q[0]), float(q[1]), float(q[2]), float(q[3])});
        if (p.forward.enabled && k + 1 == int(p.torso)) { h.startX = pos.x; h.startZ = pos.z; }
        const auto center = pos + rotate(rot, vec<float>(pose.center));
        states[resetVec4s * k] = word(pos);
        states[resetVec4s * k + 1] = rot;
        states[resetVec4s * k + 2] =
            word(linear +
                 cross(spin, center - Vec<float>{translation.x, float(p.pivot), translation.z}));
        states[resetVec4s * k + 3] = word(spin);
    }
    b.mask[i] = 1;
    b.history[i] = h;
    b.results[i] = Result{};
}

__global__ void control(TaskBuffers b) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.worlds)
        return;
    const World w = world(b, i);
    for (int k = 0; k < targetCount; k++) {
        const auto &j = w.p.joint[k];
        const float goal = float(j.home) + float(w.p.actionScale) * b.actions[i * targetCount + k];
        b.targets[i * targetCount + k] = goal;
        const float command = clamp(goal, float(j.lower), float(j.upper));
        b.history[i].force[k] =
            clamp(float(w.p.driveGain * (command - w.angle(k))), -float(j.cap), float(j.cap));
    }
}

__device__ void observe(World w, History &h, const float *angles, const float *rates,
                        const Vec<float> *feet, float *policy, float *value) {
    const int torso = w.torso();
    auto q = inverse(w.q(torso));
    auto gyro = rotate(q, w.omega<float>(torso));
    auto gravity = rotate(q, Vec<float>{0, -1, 0});
    // Keep the IMU frame difference in double without changing the History row.
    auto velocity = w.velocity<double>(torso, w.p.imuLever);
    auto high = xyz<float>(velocity);
    auto local = rotate(q, high);
    Vec<double> specific{0, w.p.gravity, 0};
    if (!h.fresh)
        for (int k = 0; k < 3; k++) {
            const double delta =
                w.p.hz * (velocity[k] - (double(h.previousVelocity[k]) + h.previousResidual[k]));
            if (k == 0)
                specific.x += delta;
            if (k == 1)
                specific.y += delta;
            if (k == 2)
                specific.z += delta;
        }
    auto accel = rotate(q, specific);
    auto spin = zup(w.omega<float>(torso));
    for (int k = 0; k < 3; k++) {
        h.previousVelocity[k] = high[k];
        h.previousResidual[k] = float(velocity[k] - high[k]);
        policy[k] = local[k];
        policy[3 + k] = gyro[k];
        policy[6 + k] = gravity[k];
        policy[45 + k] = h.command[k];
        value[observations + k] = gyro[k];
        value[51 + k] = float(accel[k]);
        value[54 + k] = gravity[k];
        value[57 + k] = local[k];
        value[60 + k] = spin[k];
    }
    if (w.p.forward.enabled) {
        const auto facing = rotate(w.q(torso), Vec<double>{1, 0, 0});
        const auto pos = xyz<double>(w.body(torso, bodyPosition)) - rotate(w.q(torso), vec<double>(w.p.pose[torso - 1].center));
        const double heading = atan2(facing.z, facing.x) - w.p.forward.heading;
        policy[45] = float(cos(heading));
        policy[46] = float(sin(heading));
        policy[47] = float(w.p.forward.sideways(pos.x, pos.z, h.startX, h.startZ));
    }
    for (int k = 0; k < targetCount; k++) {
        policy[9 + k] = value[63 + k] = angles[k] - float(w.p.joint[k].home);
        policy[21 + k] = value[75 + k] = rates[k];
        policy[33 + k] = h.action[k];
        value[87 + k] = h.force[k];
        value[103 + k] = feet[k / 3][k % 3];
    }
    for (int k = 0; k < footCount; k++) {
        value[99 + k] = h.contact[k];
        value[115 + k] = h.air[k];
        value[119 + k] = 0;
    }
    for (int k = 0; k < 33; k++)
        policy[k] += float(w.p.noise[k]) * signedDraw(h);
    for (int k = 0; k < observations; k++)
        value[k] = policy[k];
}

__device__ double outside(double x, double lo, double hi) {
    return fmax(0., fmax(lo - x, x - hi));
}
__global__ void transition(TaskBuffers b) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.worlds)
        return;
    World w = world(b, i);
    const Params &p = w.p;
    History h = b.history[i];
    Result &out = b.results[i];
    float angles[targetCount], rates[targetCount], heights[footCount];
    Vec<float> feet[footCount];
    bool contacts[footCount], first[footCount], sensorInvalid = false;
    w.joints(angles, rates);
    w.feet(feet);
    for (int k = 0; k < footCount; k++) {
        int foot = int(p.foot[k].body);
        auto site = xyz<double>(w.body(foot, bodyPosition)) + rotate(w.q(foot), vec<double>(p.foot[k].lever));
        heights[k] = float(site.y);
        if (p.forward.enabled) sensorInvalid |= !isfinite(site.x) || !isfinite(site.y) || !isfinite(site.z);
        Vec<double> excess{outside(site.x, -p.floorExtent, p.floorExtent),
                           outside(site.y, p.floorBottom, p.floorTop),
                           outside(site.z, -p.floorExtent, p.floorExtent)};
        contacts[k] = dot(excess, excess) <= p.radius * p.radius;
        first[k] = h.air[k] > 0 && (contacts[k] || h.contact[k] > 0);
        h.air[k] += float(p.dt);
        h.peak[k] = fmaxf(h.peak[k], heights[k]);
    }
    // Observe before replacing the previous action, contact and command.
    observe(w, h, angles, rates, feet, out.finalObservation, out.finalValueObservation);
    h.fresh = 0;
    const int torso = w.torso();
    const auto q = w.q(torso);
    const auto up = zup(rotate(q, Vec<float>{0, 0, 1}));
    const auto imu = w.velocity<float>(torso, p.imuLever);
    const auto local = rotate(inverse(q), imu);
    const auto spin = zup(w.omega<float>(torso));
    const auto gyro = rotate(inverse(q), w.omega<float>(torso));
    Vec<float> cmd{h.command[0], h.command[1], h.command[2]};
    double length = sqrtf(dot(cmd, cmd));
    double threshold = float(p.moving), headingError = 0;
    if (p.forward.race()) {
        const auto facing = rotate(q, Vec<double>{1, 0, 0});
        const double heading = headingError = p.forward.relativeHeading(facing.x, facing.z);
        const double x = p.forward.target * cos(heading), y = p.forward.target * sin(heading);
        cmd = Vec<float>{float(x), float(y), 0};
        length = hypot(x, y);
        threshold = p.moving;
    }
    const auto pos = xyz<double>(w.body(torso, bodyPosition)) - rotate(q, vec<double>(p.pose[torso - 1].center));
    if (p.forward.enabled) {
        sensorInvalid |= !isfinite(pos.y);
        for (float value : out.finalValueObservation) sensorInvalid |= !isfinite(value);
    }
    const bool fallen = p.forward.enabled ? isfinite(pos.y) && pos.y <= p.forward.minimumHeight : up.z < 0;
    const unsigned done = p.forward.termination(fallen, p.forward.outside(p.forward.sideways(pos.x, pos.z, h.startX, h.startZ)), sensorInvalid);
    const bool moving = length > threshold;
    const auto delta = cmd - local;
    const float yaw = cmd.z - gyro.z;
    float r[rewardTerms]{};
    r[0] = expf(-(delta.x * delta.x + delta.y * delta.y) / float(p.sigma));
    r[1] = expf(-yaw * yaw / float(p.sigma));
    r[2] = imu.y * imu.y;
    r[3] = spin.x * spin.x + spin.y * spin.y;
    r[4] = up.x * up.x + up.y * up.y;
    r[6] = float(done != 0);
    float forceSq = 0, forceAbs = 0, pose = 0;
    for (int k = 0; k < targetCount; k++) {
        const auto &j = p.joint[k];
        const float error = angles[k] - float(j.home), a = b.actions[i * targetCount + k];
        if (length < threshold)
            r[5] += fabsf(error);
        pose += error * error * float(j.poseFactor);
        const float force = h.force[k], change = a - h.action[k];
        forceSq += force * force;
        forceAbs += fabsf(force);
        r[9] += change * change;
        r[10] += fabsf(rates[k] * force);
        r[15] +=
            fmaxf(0, float(j.softLower) - angles[k]) + fmaxf(0, angles[k] - float(j.softUpper));
        h.action[k] = a;
    }
    r[7] = expf(-pose);
    r[8] = sqrtf(forceSq) + forceAbs;
    for (int k = 0; k < footCount; k++) {
        const float speed = feet[k].x * feet[k].x + feet[k].y * feet[k].y;
        if (moving && contacts[k])
            r[11] += speed;
        r[12] += fabsf(heights[k] - float(p.swingHeight)) * sqrtf(sqrtf(speed));
        if (moving && first[k]) {
            const float error = h.peak[k] / float(p.swingHeight) - 1;
            r[13] += error * error;
            r[14] += h.air[k] - float(p.airTime);
        }
        h.contact[k] = float(contacts[k]);
        if (contacts[k])
            h.air[k] = h.peak[k] = 0;
    }
    float reward = 0;
    for (int k = 0; k < rewardTerms; k++) {
        out.terms[k] = r[k] * float(p.weights[k]) * float(p.rewardDt);
        if (k == 0 && p.forward.race()) out.terms[k] *= p.forward.linearScale(headingError);
        reward += out.terms[k];
    }
    out.reward = clamp(reward, 0, float(p.rewardCap));
    if (p.forward.enabled && !p.forward.race()) {
        const auto velocity = xyz<double>(w.body(torso, bodyLinear)) - cross(w.omega<double>(torso), rotate(q, vec<double>(p.pose[torso - 1].center)));
        double effort = 0;
        for (float a : h.action) effort += double(a) * a;
        out.reward = float(p.forward.score(velocity.x, velocity.z, !fallen && !sensorInvalid, effort));
    }
    out.steps = ++h.steps;
    out.terminated = done;
    const bool truncated = h.steps >= uint32_t(p.episodeSteps) && !done;
    out.truncated = truncated;
    const bool due = h.wait <= 1;
    if (due) {
        float candidate[3];
        for (int k = 0; k < 3; k++)
            candidate[k] = float(p.commandRange[k]) * signedDraw(h);
        for (int k = 0; k < 3; k++)
            if (random(h) >= float(p.nonzero[k]))
                candidate[k] = 0;
        for (int k = 0; k < 3; k++)
            if (random(h) < float(p.replace))
                h.command[k] = candidate[k];
    }
    if (done || due)
        h.wait = wait(h, p);
    else
        h.wait--;
    // The cached wrapper restarts physics and the clock but carries task info.
    const bool reset = done || truncated;
    b.mask[i] = reset;
    if (reset) {
        h.steps = 0;
        h.fresh = 1;
    }
    const float *cached = b.first + i * cachedWords;
    for (int k = 0; k < observations; k++)
        out.observation[k] = reset ? cached[k] : out.finalObservation[k];
    for (int k = 0; k < valueObservations; k++)
        out.valueObservation[k] = reset ? cached[observations + k] : out.finalValueObservation[k];
    b.history[i] = h;
}

__global__ void cacheFirstObservation(TaskBuffers b) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.worlds || !b.mask[i])
        return;
    World w = world(b, i);
    float angles[targetCount], rates[targetCount];
    Vec<float> feet[footCount];
    w.joints(angles, rates);
    w.feet(feet);
    Result &out = b.results[i];
    observe(w, b.history[i], angles, rates, feet, out.observation, out.valueObservation);
    float *cached = b.first + i * cachedWords;
    for (int k = 0; k < observations; k++)
        cached[k] = out.observation[k];
    for (int k = 0; k < valueObservations; k++)
        cached[observations + k] = out.valueObservation[k];
}

__global__ void valueCapture(TaskBuffers b, float *output, unsigned steps, unsigned time) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size_t(b.worlds) * valueObservations)
        return;
    size_t w = i / valueObservations, lane = i % valueObservations;
    const Result &r = b.results[w];
    if (time < steps)
        output[(w * steps + time) * valueObservations + lane] = r.valueObservation[lane];
    else
        output[size_t(b.worlds) * steps * valueObservations + i] =
            r.truncated && !r.terminated ? r.finalValueObservation[lane] : r.valueObservation[lane];
}
