"""Ant's published PPO schedule, with the unit's MJX backend."""
import math

from brax import envs

# https://github.com/google/brax/blob/c8605294264a7b7546268adbb4beabc9eb624000/notebooks/training.ipynb
PPO = dict(
    num_timesteps=50_000_000,
    num_evals=10,
    reward_scaling=10,
    episode_length=1000,
    normalize_observations=True,
    action_repeat=1,
    unroll_length=5,
    num_minibatches=32,
    num_updates_per_batch=4,
    discounting=0.97,
    learning_rate=3e-4,
    entropy_cost=1e-2,
    num_envs=4096,
    batch_size=2048,
)


def environment():
    return envs.get_environment('ant', backend='mjx')


def transfer_environment():
    env = environment()
    env.sys = env.sys.tree_replace({'opt.timestep': 1 / 240})
    env._n_frames = 4
    if not math.isclose(float(env.dt), 1 / 60, rel_tol=1e-7):
        raise ValueError(f'Unexpected Ant control timestep: {env.dt}')
    return env
