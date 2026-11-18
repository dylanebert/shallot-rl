"""Matched reset plus open-loop replay of the port policy's first actions."""
import json
import sys

import jax
import jax.numpy as jp
from mujoco import mjx
from mujoco_playground import registry
from mujoco_playground._src import mjx_env
from export_go1_brax import load_go1
import numpy as np
from scipy.spatial.transform import Rotation

from importlib import import_module

port_qpos = import_module('go1-policy-video').port_qpos


def main(path, trace, phases=None):
    env = registry.load('Go1JoystickFlatTerrain', config_overrides=dict(
        impl='warp', ctrl_dt=1 / 60, sim_dt=1 / 240, episode_length=1200,
        **{'noise_config.level': 0.0}))
    _, infer = load_go1(path)
    qpos = port_qpos(trace)
    rows = trace['diagnostics']
    up = Rotation.from_rotvec([np.pi / 2, 0, 0])
    rotor = Rotation.from_quat(qpos[:, 3:7], scalar_first=True)
    spin = up.apply(np.array([row['angularVelocity'] for row in rows]))
    offset = rotor[:len(rows)].apply(trace['model'][0]['center'])
    velocity = up.apply(np.array([row['linearVelocity'] for row in rows])) - np.cross(spin, offset)
    local_spin = rotor[:len(rows)].inv().apply(spin)
    port_obs = np.array([row['obs'] for row in rows], np.float32)
    critic = np.array([row['critic'] for row in rows], np.float32)
    port_clean = np.concatenate([critic[:, 57:60], critic[:, 48:51], critic[:, 54:57],
                                 critic[:, 63:87], port_obs[:, 33:]], axis=-1)
    port_actions = np.array([row['actions'] for row in rows], np.float32)
    port_targets = np.array([row['targets'] for row in rows], np.float32)
    port_qvel = np.concatenate([velocity, local_spin, critic[:, 75:87]], axis=-1)
    q0, v0 = jp.asarray(qpos[0], jp.float32), jp.asarray(port_qvel[0], jp.float32)

    @jax.jit
    def replay(actions, noise, histories):
        initial = env.reset(jax.random.PRNGKey(42))
        data = mjx_env.make_data(env.mj_model, qpos=q0, qvel=v0, ctrl=q0[7:],
                                 impl='warp', naconmax=env._config.naconmax,
                                 njmax=env._config.njmax)
        initial = initial.replace(data=mjx.forward(env.mjx_model, data))

        def step(state, inputs):
            action, eps, history = inputs
            info = dict(state.info)
            info['last_act'] = history[:12]
            info['command'] = history[12:]
            state = state.replace(info=info)
            obs = env._get_obs(state.data, dict(info))
            clean = obs['state']
            recovered = clean + eps
            predicted, _ = infer(dict(state=recovered), jax.random.key(0))
            next_state = env.step(state, action)
            return next_state, (clean, predicted, state.data.qpos, state.data.qvel,
                                next_state.data.ctrl, next_state.data.actuator_force)

        _, report = jax.lax.scan(step, initial, (actions, noise, histories))
        return report

    obs, actions, positions, velocities, targets, force = map(np.asarray, replay(
        jp.asarray(port_actions), jp.asarray(port_obs - port_clean), jp.asarray(port_obs[:, 33:])))
    obs_groups = dict(linvel=slice(0, 3), gyro=slice(3, 6), gravity=slice(6, 9),
                      joint_pos=slice(9, 21), joint_vel=slice(21, 33), history=slice(33, 48))
    for i in range(len(rows)):
        err = np.abs(obs[i] - port_clean[i])
        print(json.dumps(dict(frame=i,
                              obs={k: float(err[s].max()) for k, s in obs_groups.items()},
                              action=float(np.abs(actions[i] - port_actions[i]).max()),
                              target=float(np.abs(targets[i] - port_targets[i]).max()),
                              jointPosition=float(np.abs(positions[i, 7:] - qpos[i, 7:]).max()),
                              jointVelocity=float(np.abs(velocities[i, 6:] - port_qvel[i, 6:]).max()),
                              actuatorForce=float(np.abs(force[i] - critic[i + 1, 87:99]).max()) if i + 1 < len(rows) else None)))

    if phases is not None:
        @jax.jit
        def first_substep(target):
            data = mjx_env.make_data(env.mj_model, qpos=q0, qvel=v0, ctrl=target,
                                     impl='warp', naconmax=env._config.naconmax,
                                     njmax=env._config.njmax)
            data = mjx.forward(env.mjx_model, data)
            force_at_start = data.actuator_force
            data = mjx.forward(env.mjx_model, mjx.step(env.mjx_model, data))
            return force_at_start, data.cvel[:, :3], data.qvel[6:]

        start_force, pg_spin, pg_rates = map(np.asarray, first_substep(jp.asarray(port_targets[0])))
        body_model = trace['model']
        body_ids = [env.mj_model.body(body['name']).id for body in body_model]
        rotations = Rotation.from_quat(np.asarray(trace['poses'][0])[:, 3:])
        parent_ids = [body['parent'] for body in body_model[1:]]
        axes = up.apply(rotations[parent_ids].apply([body['hinge']['axis'] for body in body_model[1:]]))

        def rates(spin):
            return np.sum((spin[1:] - spin[parent_ids]) * axes, axis=-1)

        pg_projected = rates(pg_spin[body_ids])
        port_rates = {k: rates(up.apply(spins)) for k, spins in phases.items()}
        worst = int(np.argmax(np.abs(port_rates['relax'] - pg_projected)))
        print(json.dumps(dict(substep=1, joint=body_model[worst + 1]['name'],
                              initialForceError=float(np.abs(start_force - critic[1, 87:99]).max()),
                              playgroundRate=float(pg_rates[worst]),
                              playgroundProjectedRate=float(pg_projected[worst]),
                              portRates={k: float(x[worst]) for k, x in port_rates.items()})))


if __name__ == '__main__':
    with open(sys.argv[2]) as file:
        trace = json.load(file)
    phases = None
    if len(sys.argv) > 3:
        with open(sys.argv[3]) as file:
            phases = json.load(file)
    main(sys.argv[1], trace, phases)
