#pragma once

struct ForwardReward {
    double enabled, heading, axisX, axisZ, bound, yawNoise, weight, controlWeight, distinctEndReasons, minimumHeight, target, start;
    __device__ double linearScale() const { return race() ? target / start : 1.; }
    __device__ bool race() const { return isfinite(target); }
    __device__ double relativeHeading(double x, double z) const { return atan2(z, x) - heading; }
    // Rollout records keep the existing binary termination flag.
    __device__ unsigned termination(bool fallen, bool lateral, bool other = false) const {
        if (!distinctEndReasons) return fallen || lateral || other;
        return fallen ? 1 : lateral ? 2 : other ? 4 : 0;
    }
    __device__ double sideways(double x, double z, double startX, double startZ) const {
        return axisX * (z - startZ) - axisZ * (x - startX);
    }
    __device__ bool outside(double offset) const { return enabled && bound >= 0 && fabs(offset) > bound; }
    __device__ double score(double x, double z, bool healthy, double effort) const {
        const double speed = axisX * x + axisZ * z;
        return weight * ((isfinite(speed) ? speed : 0) + double(healthy)) - controlWeight * effort;
    }
};

static void setRaceTarget(napi_env env, napi_value value, ForwardReward* forward) {
    double target;
    check(napi_get_value_double(env, value, &target));
    if (!std::isfinite(target)) throw std::runtime_error("Race target must be finite");
    check(cudaMemcpy(&forward->target, &target, sizeof(target), cudaMemcpyHostToDevice));
}
