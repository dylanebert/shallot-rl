"""Measure the first episode of each Berkeley Humanoid world, with pre-reset diagnostics."""
import json
import sys

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco_playground import registry
from mujoco_playground._src import wrapper

from export_berkeley_brax import load_berkeley

COUNT, HORIZON = 8192, 1200
CONFIG = dict(impl='warp', ctrl_dt=1 / 60, sim_dt=1 / 240, episode_length=HORIZON)


def home_inertia(model):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
    mujoco.mj_forward(model, data)
    offset = data.xipos[1:] - data.subtree_com[1]
    rotations = data.ximat[1:].reshape(-1, 3, 3)
    diagonal = (rotations ** 2 * model.body_inertia[1:, None, :]).sum(axis=(0, 2))
    diagonal += ((np.sum(offset ** 2, axis=1, keepdims=True) - offset ** 2)
                 * model.body_mass[1:, None]).sum(axis=0)
    # The port is Y-up (MJCF x, z, -y).
    return diagonal[[0, 2, 1]].tolist()


def main(path):
    _, infer = load_berkeley(path)
    task = registry.load('BerkeleyHumanoidJoystickFlatTerrain', config_overrides=CONFIG)
    model = task.mj_model
    assert task.n_substeps == 4
    reset, step = task.reset, task.step
    children = model.jnt_bodyid[1:]
    parents = model.body_parentid[children]
    axes = jp.array(model.jnt_axis[1:])
    # At zero joint angle the child axis is rotated into the parent by body_quat.
    parent_local = np.empty_like(model.jnt_axis[1:])
    for out, child, axis in zip(parent_local, children, model.jnt_axis[1:]):
        mujoco.mju_rotVecQuat(out, axis, model.body_quat[child])
    parent_local = jp.array(parent_local)
    names = ('linear', 'angular', 'hinge', 'bendRate')

    def measured_reset(key):
        state = reset(key)
        state.metrics.update({name: jp.zeros(()) for name in (*names, 'terminated')})
        return state

    def measured_step(state, action):
        state = step(state, action)
        data = state.data
        # MuJoCo cvel is expressed at the kinematic tree COM; shift it to each link COM.
        angular = data.cvel[:, :3]
        linear = data.cvel[1:, 3:] + jp.cross(angular[1:], data.xipos[1:] - data.subtree_com[1])
        parent_axes = jp.einsum('nij,nj->ni', data.xmat[parents], parent_local)
        child_axes = jp.einsum('nij,nj->ni', data.xmat[children], axes)
        angles = jp.arctan2(jp.linalg.norm(jp.cross(parent_axes, child_axes), axis=-1),
                           jp.sum(parent_axes * child_axes, axis=-1))
        delta = angular[children] - angular[parents]
        off_axis = delta - jp.sum(delta * parent_axes, axis=-1, keepdims=True) * parent_axes
        state.metrics.update(terminated=state.done,
                             linear=jp.max(jp.linalg.norm(linear, axis=-1)),
                             angular=jp.max(jp.linalg.norm(angular[1:], axis=-1)),
                             hinge=jp.max(angles), bendRate=jp.max(jp.linalg.norm(off_axis, axis=-1)))
        return state

    task.reset, task.step = measured_reset, measured_step
    env = wrapper.wrap_for_brax_training(task, episode_length=HORIZON)

    @jax.jit
    def evaluate(keys):
        def tick(carry, _):
            state, alive = carry
            action, _ = infer(state.obs, jax.random.key(0))
            state = env.step(state, action)
            done = state.done.astype(bool)
            # A fall on the final step is a termination, not a timeout.
            terminated = state.metrics['terminated'].astype(bool)
            stats = (jp.sum(alive & terminated), jp.sum(alive),
                     jp.sum(jp.where(alive, state.reward, 0)),
                     *(jp.max(jp.where(alive, state.metrics[name], 0)) for name in names))
            return (state, alive & ~done), stats

        (_, alive), stats = jax.lax.scan(tick, (env.reset(keys), jp.ones(COUNT, bool)),
                                         None, length=HORIZON)
        return jp.sum(alive), stats

    alive, (falls, steps, rewards, *kinematics) = evaluate(jax.random.split(jax.random.PRNGKey(42), COUNT))
    if int(alive):
        raise RuntimeError('An episode exceeded the cutoff')
    trace = [dict(step=i, terminated=int(f), active=int(n),
                  **{name: float(v) for name, v in zip(names, speeds)})
             for i, (f, n, *speeds) in enumerate(zip(*map(np.asarray, (falls, steps, *kinematics))), 1)]
    terminated, steps, reward = int(falls.sum()), int(steps.sum()), float(rewards.sum())
    print(json.dumps(dict(worlds=COUNT, healthy=COUNT - terminated, terminated=terminated,
                          terminationRate=terminated / COUNT, steps=steps, meanLength=steps / COUNT,
                          rewardPerStep=reward / steps, rewardPerStepInPortUnits=reward / steps * (0.02 / task.dt),
                          homeInertia=home_inertia(model),
                          trace=trace), allow_nan=False))


if __name__ == '__main__':
    main(sys.argv[1])
