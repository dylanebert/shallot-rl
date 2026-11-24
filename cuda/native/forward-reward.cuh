#pragma once

struct ForwardReward {
    double enabled, heading, axisX, axisZ, bound, yawNoise, weight, controlWeight;
    __device__ double sideways(double x, double z, double startX, double startZ) const {
        return axisX * (z - startZ) - axisZ * (x - startX);
    }
    __device__ bool outside(double offset) const { return enabled && bound >= 0 && fabs(offset) > bound; }
    __device__ double score(double x, double z, bool healthy, double effort) const {
        const double speed = axisX * x + axisZ * z;
        return weight * ((isfinite(speed) ? speed : 0) + double(healthy)) - controlWeight * effort;
    }
};
