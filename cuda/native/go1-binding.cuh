// Included by go1.cu after the device kernels.
uint32_t number(napi_env env, napi_value value) {
    uint32_t out;
    check(napi_get_value_uint32(env, value, &out));
    return out;
}
napi_value prop(napi_env env, napi_value object, const char *key) {
    napi_value out;
    check(napi_get_named_property(env, object, key, &out));
    return out;
}
void field(napi_env env, napi_value object, const char *name, size_t expected) {
    if (number(env, prop(env, object, name)) != expected)
        throw std::runtime_error(name);
}
void layouts(napi_env env, napi_value result, napi_value history, napi_value params) {
#define WORD(layout, type, name) field(env, layout, #name, offsetof(type, name) / 4)
    field(env, result, "stride", sizeof(Result) / 4);
    field(env, result, "observations", sizeof(Result::observation) / 4);
    field(env, result, "valueObservations", sizeof(Result::valueObservation) / 4);
    field(env, result, "rewardTerms", sizeof(Result::terms) / 4);
    WORD(result, Result, observation);
    WORD(result, Result, finalObservation);
    WORD(result, Result, reward);
    WORD(result, Result, terminated);
    WORD(result, Result, truncated);
    WORD(result, Result, steps);
    WORD(result, Result, state);
    WORD(result, Result, valueObservation);
    WORD(result, Result, finalValueObservation);
    WORD(result, Result, terms);
    field(env, history, "stride", sizeof(History) / 4);
    WORD(history, History, rng);
    WORD(history, History, wait);
    WORD(history, History, steps);
    WORD(history, History, fresh);
    WORD(history, History, command);
    WORD(history, History, previousVelocity);
    WORD(history, History, previousResidual);
    WORD(history, History, action);
    WORD(history, History, force);
    WORD(history, History, contact);
    WORD(history, History, air);
    WORD(history, History, peak);
#undef WORD
#define PARAM(name) field(env, params, #name, offsetof(Params, name) / 8)
    field(env, params, "stride", sizeof(Params) / 8);
    PARAM(forward);
    PARAM(commandRange);
    PARAM(nonzero);
    PARAM(replace);
    PARAM(meanWait);
    PARAM(translation);
    PARAM(halfYaw);
    PARAM(linear);
    PARAM(angular);
    PARAM(pivot);
    PARAM(noise);
    PARAM(actionScale);
    PARAM(driveGain);
    PARAM(imuLever);
    PARAM(floorExtent);
    PARAM(floorBottom);
    PARAM(floorTop);
    PARAM(radius);
    PARAM(gravity);
    PARAM(hz);
    PARAM(dt);
    PARAM(episodeSteps);
    PARAM(rewardDt);
    PARAM(rewardCap);
    PARAM(moving);
    PARAM(sigma);
    PARAM(swingHeight);
    PARAM(airTime);
    PARAM(weights);
    PARAM(pose);
    PARAM(joint);
    PARAM(foot);
    PARAM(bodyCount);
    PARAM(resetBodyCount);
    PARAM(targetCount);
    PARAM(bodyStride);
    PARAM(position);
    PARAM(rotation);
    PARAM(linearVelocity);
    PARAM(angularVelocity);
    PARAM(torso);
#undef PARAM
}

void physicsLayout(const Params &p) {
    if (p.bodyCount != bodyCount || p.resetBodyCount != resetBodyCount ||
        p.targetCount != targetCount)
        throw std::runtime_error("Go1 physics body, reset body or target count mismatch");
    if (p.bodyStride != bodyStride || p.position != bodyPosition ||
        p.rotation != bodyRotation || p.linearVelocity != bodyLinear ||
        p.angularVelocity != bodyAngular)
        throw std::runtime_error("Go1 physics body stride or lane mismatch");
    // Ground then torso, then one child per target in actuator order.
    if (p.torso != 1)
        throw std::runtime_error("Go1 physics torso ID mismatch");
    for (int i = 0; i < targetCount; i++) {
        const auto &j = p.joint[i];
        if (j.child != p.torso + 1 + i || !(j.parent >= p.torso && j.parent < j.child) ||
            j.parent != floor(j.parent))
            throw std::runtime_error("Go1 physics joint body ID mismatch");
    }
    for (int i = 0; i < footCount; i++) {
        const double body = p.foot[i].body;
        if (!(body > p.torso && body < bodyCount) || body != floor(body))
            throw std::runtime_error("Go1 physics foot body ID mismatch");
        for (int j = 0; j < i; j++)
            if (p.foot[j].body == body)
                throw std::runtime_error("Duplicate Go1 physics foot body ID");
    }
}

constexpr unsigned retainedWords = cachedWords + 3;
__global__ void retain(TaskBuffers b, uint32_t *output) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.worlds * retainedWords) return;
    const auto &row = b.results[i / retainedWords];
    const unsigned j = i % retainedWords;
    output[i] = j < observations ? __float_as_uint(row.observation[j]) :
        j < cachedWords ? __float_as_uint(row.valueObservation[j - observations]) :
        j == cachedWords ? __float_as_uint(row.reward) : j == cachedWords + 1 ? row.terminated : row.truncated;
}

struct TaskAllocation {
    TaskBuffers b{};
    float *actions = nullptr, *capture = nullptr;
    Params *params = nullptr;
    uint32_t *rollout = nullptr;
    unsigned rolloutSteps = 0;
    std::vector<cudaEvent_t> events;
    unsigned valueSteps = 0;
    ~TaskAllocation() { release(); }
    void release() {
        for (const void *ptr :
             {static_cast<const void *>(actions), static_cast<const void *>(b.results),
              static_cast<const void *>(b.history), static_cast<const void *>(b.first),
              static_cast<const void *>(params), static_cast<const void *>(capture),
              static_cast<const void *>(rollout)})
            if (ptr)
                cudaFree(const_cast<void *>(ptr));
        b = {};
        actions = nullptr;
        params = nullptr;
        capture = nullptr;
        rollout = nullptr;
        for (auto &event : events) {
            if (event) cudaEventDestroy(event);
            event = nullptr;
        }
    }
};
void finalizeTask(napi_env, void *data, void *) {
    delete static_cast<TaskAllocation *>(data);
}

template <class T> void allocate(T **ptr, size_t count) {
    check(cudaMalloc(ptr, count * sizeof(T)));
}
void *data(napi_env env, napi_value val, napi_typedarray_type expected, size_t size) {
    napi_typedarray_type type;
    size_t len;
    void *out;
    check(napi_get_typedarray_info(env, val, &type, &len, &out, nullptr, nullptr));
    if (type != expected || len != size)
        throw std::runtime_error("Unexpected Go1 task array type or length");
    return out;
}
napi_value createTask(napi_env env, napi_callback_info info) {
    size_t argc = 7;
    napi_value a[7], out;
    check(napi_get_cb_info(env, info, &argc, a, nullptr, nullptr));
    if (argc != 7)
        throw std::runtime_error("Expected Go1 task configuration");
    layouts(env, a[4], a[5], a[6]);
    auto t = std::make_unique<TaskAllocation>();
    auto &b = t->b;
    b.worlds = number(env, a[0]);
    const Params &p =
        *static_cast<const Params *>(data(env, a[2], napi_float64_array, sizeof(Params) / 8));
    physicsLayout(p);
    t->valueSteps = number(env, a[3]);
    if (!b.worlds || b.worlds > 65535)
        throw std::runtime_error("Invalid Go1 task dimensions");
    b.bodies = reinterpret_cast<const float4 *>(address(env, prop(env, a[1], "bodies")));
    b.targets = reinterpret_cast<float *>(address(env, prop(env, a[1], "targets")));
    b.mask = reinterpret_cast<uint32_t *>(address(env, prop(env, a[1], "resetMask")));
    b.reset = reinterpret_cast<float4 *>(address(env, prop(env, a[1], "resetStates")));
    allocate(&t->actions, b.worlds * targetCount);
    b.actions = t->actions;
    check(cudaMemsetAsync(t->actions, 0, b.worlds * targetCount * sizeof(float), cudaStreamLegacy));
    allocate(&b.results, b.worlds);
    allocate(&b.history, b.worlds);
    allocate(&b.first, b.worlds * cachedWords);
    allocate(&t->params, 1);
    b.params = t->params;
    check(cudaMemcpy(t->params, &p, sizeof(p), cudaMemcpyHostToDevice));
    if (t->valueSteps)
        allocate(&t->capture, size_t(b.worlds) * (size_t(t->valueSteps) + 1) * valueObservations);
    check(napi_create_external(env, t.get(), finalizeTask, nullptr, &out));
    t.release();
    return out;
}

napi_value taskCommand(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value a[5]{};
    check(napi_get_cb_info(env, info, &argc, a, nullptr, nullptr));
    if (argc < 2)
        throw std::runtime_error("Expected Go1 task command");
    void *ptr;
    check(napi_get_value_external(env, a[0], &ptr));
    auto &t = *static_cast<TaskAllocation *>(ptr);
    auto b = t.b;
    if (!b.worlds)
        throw std::runtime_error("Disposed Go1 task");
    const unsigned blocks = (b.worlds + 63) / 64;
    switch (number(env, a[1])) {
    case 0:
        initialize<<<blocks, 64, 0, cudaStreamLegacy>>>(b, number(env, a[2]));
        break;
    case 1:
        control<<<blocks, 64, 0, cudaStreamLegacy>>>(b);
        break;
    case 2:
        transition<<<blocks, 64, 0, cudaStreamLegacy>>>(b);
        break;
    case 3:
        cacheFirstObservation<<<blocks, 64, 0, cudaStreamLegacy>>>(b);
        break;
    case 4: {
        const size_t count = b.worlds * targetCount;
        check(cudaMemcpy(t.actions, data(env, a[2], napi_float32_array, count), count * 4,
                         cudaMemcpyHostToDevice));
        break;
    }
    case 5: {
        const unsigned kind = number(env, a[2]);
        const void *src;
        size_t count;
        switch (kind) {
        case 0:
            src = b.bodies;
            count = size_t(b.worlds) * bodyCount * bodyStride;
            break;
        case 1:
            src = b.results;
            count = size_t(b.worlds) * sizeof(Result) / 4;
            break;
        case 2:
            src = b.history;
            count = size_t(b.worlds) * sizeof(History) / 4;
            break;
        case 3:
            src = t.capture;
            count = size_t(b.worlds) * (size_t(t.valueSteps) + 1) * valueObservations;
            break;
        default:
            throw std::runtime_error("Unknown Go1 task read");
        }
        if (!src)
            throw std::runtime_error("Go1 task read from missing allocation");
        check(cudaMemcpy(data(env, a[3], kind == 2 ? napi_uint32_array : napi_float32_array, count),
                         src, count * 4, cudaMemcpyDeviceToHost));
        break;
    }
    case 6: {
        const size_t offset = number(env, a[2]), capacity = size_t(b.worlds) * sizeof(History) / 4;
        size_t count;
        void *src;
        napi_typedarray_type type;
        check(napi_get_typedarray_info(env, a[3], &type, &count, &src, nullptr, nullptr));
        if (type != napi_uint32_array || offset > capacity || count > capacity - offset)
            throw std::runtime_error("Invalid Go1 task history write");
        check(cudaMemcpy(reinterpret_cast<uint32_t *>(b.history) + offset, src, count * 4,
                         cudaMemcpyHostToDevice));
        break;
    }
    case 7: {
        const unsigned time = number(env, a[2]);
        float* target = t.capture;
        unsigned steps = t.valueSteps;
        if (argc >= 5) {
            uint64_t address;
            bool exact;
            check(napi_get_value_bigint_uint64(env, a[3], &address, &exact));
            if (!exact || !address || address % alignof(float))
                throw std::runtime_error("Invalid Go1 value capture pointer");
            target = reinterpret_cast<float*>(address);
            steps = number(env, a[4]);
        }
        if (!target || !steps || time > steps)
            throw std::runtime_error("Invalid Go1 value capture time");
        valueCapture<<<(b.worlds * valueObservations + 127) / 128, 128, 0, cudaStreamLegacy>>>(
            b, target, steps, time);
        break;
    }
    case 8: {
        t.release();
        break;
    }
    case 9: {
        const unsigned steps = number(env, a[2]);
        if (!steps || t.rollout) throw std::runtime_error("Invalid Go1 rollout allocation");
        allocate(&t.rollout, size_t(b.worlds) * steps * retainedWords);
        t.rolloutSteps = steps;
        break;
    }
    case 10: {
        const unsigned step = number(env, a[2]);
        if (step >= t.rolloutSteps) throw std::runtime_error("Invalid Go1 rollout step");
        const unsigned words = b.worlds * retainedWords;
        retain<<<(words + 127) / 128, 128, 0, cudaStreamLegacy>>>(b, t.rollout + size_t(step) * words);
        break;
    }
    case 11: {
        const size_t count = size_t(b.worlds) * t.rolloutSteps * retainedWords;
        check(cudaMemcpy(data(env, a[3], napi_uint32_array, count), t.rollout, count * 4,
                         cudaMemcpyDeviceToHost));
        break;
    }
    case 12: {
        const unsigned count = number(env, a[2]);
        if (count < 2) throw std::runtime_error("Expected at least two timing markers");
        if (t.events.size() < count) t.events.resize(count);
        for (auto &event : t.events)
            if (!event) check(cudaEventCreate(&event));
        break;
    }
    case 13: {
        const unsigned i = number(env, a[2]);
        if (i >= t.events.size() || !t.events[i]) throw std::runtime_error("Invalid Go1 timing marker");
        check(cudaEventRecord(t.events[i], cudaStreamLegacy));
        break;
    }
    case 14: {
        const unsigned intervals = number(env, a[2]);
        if (intervals >= t.events.size()) throw std::runtime_error("Invalid timing interval count");
        auto *ms = static_cast<float *>(data(env, a[3], napi_float32_array, intervals));
        check(cudaEventSynchronize(t.events[intervals]));
        for (unsigned i = 0; i < intervals; ++i)
            check(cudaEventElapsedTime(ms + i, t.events[i], t.events[i + 1]));
        break;
    }
    case 15: {
        napi_value out, results, actions;
        check(napi_create_object(env, &out));
        check(napi_create_bigint_uint64(env, reinterpret_cast<uintptr_t>(b.results), &results));
        check(napi_create_bigint_uint64(env, reinterpret_cast<uintptr_t>(t.actions), &actions));
        check(napi_set_named_property(env, out, "results", results));
        check(napi_set_named_property(env, out, "actions", actions));
        return out;
    }
    case 16: {
        const unsigned i = number(env, a[2]);
        if (i >= t.events.size()) throw std::runtime_error("Invalid Go1 timing marker");
        napi_value out;
        check(napi_create_bigint_uint64(env, reinterpret_cast<uintptr_t>(t.events[i]), &out));
        return out;
    }
    case 17:
        setRaceTarget(env, a[2], &t.params->forward);
        break;
    default:
        throw std::runtime_error("Unknown Go1 task command");
    }
    check(cudaGetLastError());
    napi_value out;
    check(napi_get_undefined(env, &out));
    return out;
}
