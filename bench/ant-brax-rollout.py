"""Export the final Brax Ant policy and score each world's first episode."""
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jp
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint, networks

from brax_ant import transfer_environment


def load_policy(path):
    # Brax 0.14.2 cannot decode the serialized null default mean initializer.
    config = json.loads((path / 'ppo_network_config.json').read_text())
    expected = dict(
        activation='silu', distribution_type='tanh_normal',
        policy_hidden_layer_sizes=[32] * 4, value_hidden_layer_sizes=[256] * 5,
        mean_kernel_init_fn=None, use_distributional_critic=False,
    )
    if (not config['normalize_observations'] or config['action_size'] != 8 or
            any(config['network_factory_kwargs'].get(k) != v for k, v in expected.items())):
        raise ValueError('Expected the default normalized Ant PPO network')
    nets = networks.make_ppo_networks(
        (27,), 8, preprocess_observations_fn=running_statistics.normalize,
    )
    params = checkpoint.load(path)
    return params, networks.make_inference_fn(nets)(params, deterministic=True)


def export(params, act, path):
    def layers(tree, count):
        return [{key: value.tolist() for key, value in tree['params'][f'hidden_{i}'].items()}
                for i in range(count)]

    stats, actor, critic = params
    obs = jp.sin(jp.arange(8 * 27, dtype=jp.float32).reshape(8, 27) * 0.17)
    actions, _ = act(obs, jax.random.key(17))
    with open(path, 'w') as file:
        json.dump(dict(actor=layers(actor, 5), critic=layers(critic, 6),
                       mean=stats.mean.tolist(), std=stats.std.tolist(),
                       observations=obs.tolist(), actions=actions.tolist()),
                  file, allow_nan=False, separators=(',', ':'))


def rollout(act):
    env = transfer_environment()
    worlds, horizon, seed = 4096, 3000, 42
    key = jax.random.key(seed)
    state = jax.jit(jax.vmap(env.reset))(jax.random.split(key, worlds))
    step = jax.vmap(env.step)

    def advance(_, carry):
        state, alive, returns, lengths = carry
        actions, _ = act(state.obs, key)
        state = step(state, actions)
        return (state, alive & ~state.done.astype(bool),
                returns + jp.where(alive, state.reward, 0), lengths + alive)

    # Chunk the scan to keep the process interruptible and avoid unrolling the episode.
    chunk = jax.jit(lambda carry: jax.lax.fori_loop(0, 100, advance, carry))
    carry = state, jp.ones(worlds, bool), jp.zeros(worlds), jp.zeros(worlds, jp.int32)
    for _ in range(horizon // 100):
        carry = chunk(carry)
    _, alive, returns, lengths = carry
    steps = int(lengths.sum())
    healthy = int(alive.sum())
    print(json.dumps(dict(worlds=worlds, horizon=horizon, seed=seed, dt=float(env.dt),
                          healthy=healthy, terminated=worlds - healthy, steps=steps,
                          terminationRate=1 - healthy / worlds,
                          rewardPerStep=float(returns.sum()) / steps)))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    final = max((p for p in root.iterdir() if p.name.isdecimal()), key=lambda p: int(p.name))
    params, act = load_policy(final)
    print(f'checkpoint={final}', flush=True)
    export(params, act, sys.argv[2])
    rollout(act)
