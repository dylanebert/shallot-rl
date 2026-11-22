"""Measure Warp capacity counters at every physics substep of a Berkeley rollout."""
import argparse
import json
import time

import jax
import jax.numpy as jp
from mujoco import mjx
from mujoco_playground import registry
from mujoco_playground._src import mjx_env, wrapper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--njmax", type=int, required=True)
    parser.add_argument("--naconmax", type=int, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    env = registry.load("BerkeleyHumanoidJoystickFlatTerrain", config_overrides={
        "impl": "warp", "njmax": args.njmax, "naconmax": args.naconmax,
    })
    reset, step = env.reset, env.step
    counters = ("nefc", "nacon", "ncollision")

    def measured_reset(key):
        state = reset(key)
        state.metrics.update({name: jp.int32(0) for name in counters})
        return state

    def measured_step(state, action):
        peaks = None

        def physics(model, data, ctrl, n_substeps):
            def substep(data, _):
                data = mjx.step(model, data.replace(ctrl=ctrl))
                impl = data._impl
                return data, jp.stack([jp.max(getattr(impl, name)) for name in counters])

            nonlocal peaks
            data, counts = jax.lax.scan(substep, data, None, n_substeps)
            peaks = counts.max(axis=0)
            return data

        original = mjx_env.step
        mjx_env.step = physics
        try:
            state = step(state, action)
        finally:
            mjx_env.step = original
        state.metrics.update(zip(counters, peaks))
        return state

    env.reset, env.step = measured_reset, measured_step
    wrapped = wrapper.wrap_for_brax_training(env)
    reset_key, action_key = jax.random.split(jax.random.PRNGKey(0))
    state = jax.jit(wrapped.reset)(jax.random.split(reset_key, 8192))

    @jax.jit
    def rollout(state, key):
        def advance(carry, _):
            state, key = carry
            key, sample = jax.random.split(key)
            action = jp.tanh(jax.random.normal(sample, (8192, env.action_size)))
            state = wrapped.step(state, action)
            peaks = jp.stack([state.metrics[name].max() for name in counters])
            pushes = jp.count_nonzero(jp.any(state.info["push"] != 0, axis=-1))
            return (state, key), (peaks, pushes)

        (state, key), (peaks, pushes) = jax.lax.scan(advance, (state, key), None, 50)
        return state, key, peaks.max(axis=0), pushes.sum()

    peaks = jp.zeros(3, dtype=jp.int32)
    pushes = 0
    for i in range(20):
        state, action_key, observed, pushed = rollout(state, action_key)
        peaks = jp.maximum(peaks, observed)
        pushes += int(pushed)
        print(json.dumps(dict(controlSteps=50 * (i + 1), peakNefc=int(peaks[0]),
                              peakNacon=int(peaks[1]), peakNcollision=int(peaks[2]),
                              pushes=pushes, wallSeconds=time.monotonic() - start)), flush=True)


if __name__ == "__main__":
    main()
