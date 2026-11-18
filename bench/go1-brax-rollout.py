"""Evaluate the first episode of each of 8192 worlds with a Brax checkpoint."""
import json
import sys

import jax
import jax.numpy as jp
from export_go1_brax import load_go1
from mujoco_playground import registry
from mujoco_playground._src import wrapper

CONFIG = dict(impl='warp', ctrl_dt=1 / 60, sim_dt=1 / 240, episode_length=1200)

def main(path):
    _, infer = load_go1(path)
    env = wrapper.wrap_for_brax_training(
        registry.load('Go1JoystickFlatTerrain', config_overrides=CONFIG),
        episode_length=1200,
    )
    count = 8192
    keys = jax.random.split(jax.random.PRNGKey(42), count)

    @jax.jit
    def evaluate(keys):
        def step(carry, _):
            state, alive, rewards, steps, falls = carry
            action, _ = infer(state.obs, jax.random.key(0))
            state = env.step(state, action)
            done = state.done.astype(bool)
            falls = falls | (alive & done & ~state.info['truncation'].astype(bool))
            return (state, alive & ~done, rewards + jp.where(alive, state.reward, 0),
                    steps + alive, falls), None

        initial = (env.reset(keys), jp.ones(count, bool), jp.zeros(count),
                   jp.zeros(count, int), jp.zeros(count, bool))
        (_, alive, rewards, steps, falls), _ = jax.lax.scan(step, initial, None, length=1200)
        return jp.sum(alive), jp.sum(rewards), jp.sum(steps), jp.sum(falls)

    alive, reward, steps, falls = map(float, evaluate(keys))
    if alive:
        raise RuntimeError('An episode exceeded the cutoff')
    print(json.dumps(dict(worlds=count, falls=int(falls), steps=int(steps),
                          terminationRate=falls / count, rewardPerStep=reward / steps)))

if __name__ == '__main__':
    main(sys.argv[1])
