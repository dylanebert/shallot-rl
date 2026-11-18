"""Render recorded port poses and Playground's deterministic Go1 rollout."""
import json
import os
import subprocess
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def port_qpos(trace):
    poses = np.array(trace['poses'])
    roots = poses[:, 0]
    up = Rotation.from_rotvec([np.pi / 2, 0, 0])
    root_rot = Rotation.from_quat(roots[:, 3:])
    quat = (up * root_rot).as_quat(scalar_first=True)
    origin = roots[:, :3] - root_rot.apply(trace['model'][0]['center'])
    qpos = [up.apply(origin), quat]
    for i, body in enumerate(trace['model'][1:], start=1):
        parent = Rotation.from_quat(poses[:, body['parent'], 3:])
        child = Rotation.from_quat(poses[:, i, 3:])
        relative = (parent.inv() * child).as_quat()
        angle = 2 * np.arctan2(relative[:, :3] @ body['hinge']['axis'], relative[:, 3])
        mid = body['midpoint']
        qpos.append((mid + (angle - mid + np.pi) % (2 * np.pi) - np.pi)[:, None])
    return np.concatenate(qpos, axis=1)


def playground_qpos(path):
    import jax
    import jax.numpy as jp
    from export_go1_brax import load_go1
    from mujoco_playground import registry

    env = registry.load('Go1JoystickFlatTerrain', config_overrides=dict(
        impl='warp', ctrl_dt=1 / 60, sim_dt=1 / 240, episode_length=1200))
    _, infer = load_go1(path)

    @jax.jit
    def rollout(key):
        first = env.reset(key)

        def step(state, _):
            action, _ = infer(state.obs, jax.random.key(0))
            next_state = jax.lax.cond(state.done != 0, lambda: state,
                                     lambda: env.step(state, action))
            return next_state, (next_state.data.qpos, next_state.done)

        _, (poses, done) = jax.lax.scan(step, first, None, length=1200)
        return jp.concatenate([first.data.qpos[None], poses]), done

    # Use the exact reset key of world zero in the wide evaluation.
    key = jax.random.split(jax.random.split(jax.random.PRNGKey(42), 8192)[0])[..., 1]
    poses, done = map(np.asarray, rollout(key))
    falls = np.flatnonzero(done)
    return env.mj_model, poses[:falls[0] + 2] if len(falls) else poses


def pose_port(model, data, trace, frame):
    up = Rotation.from_rotvec([np.pi / 2, 0, 0])
    for body, row in zip(trace['model'], trace['poses'][frame]):
        q = Rotation.from_quat(row[3:])
        origin = up.apply(row[:3] - q.apply(body['center']))
        orientation = up * q
        idx = model.body(body['name']).id
        data.xpos[idx] = origin
        data.xmat[idx] = orientation.as_matrix().ravel()
        start = model.body_geomadr[idx]
        for i in range(start, start + model.body_geomnum[idx]):
            data.geom_xpos[i] = origin + orientation.apply(model.geom_pos[i])
            local = Rotation.from_quat(model.geom_quat[i], scalar_first=True)
            data.geom_xmat[i] = (orientation * local).as_matrix().ravel()


def render(model, poses, output, trace=None):
    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 480
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = model.body('trunk').id
    camera.distance = 2.0
    camera.azimuth = 135
    camera.elevation = -20
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y', '-f',
           'rawvideo', '-pixel_format', 'rgb24', '-video_size', '640x480',
           '-framerate', '60', '-i', '-', '-an', '-c:v', 'libx264',
           '-pix_fmt', 'yuv420p', output]
    with mujoco.Renderer(model, height=480, width=640) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as video:
        for frame, pose in enumerate(poses):
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            if trace is not None:
                pose_port(model, data, trace, frame)
            renderer.update_scene(data, camera=camera)
            video.stdin.write(renderer.render().tobytes())
        video.stdin.close()
        if video.wait():
            raise RuntimeError('ffmpeg failed')


if __name__ == '__main__':
    mode, source, output = sys.argv[1:]
    trace = None
    if mode == 'port':
        from mujoco_playground._src.locomotion.go1 import go1_constants
        model = mujoco.MjModel.from_xml_path(str(go1_constants.FEET_ONLY_FLAT_TERRAIN_XML))
        with open(source) as file:
            trace = json.load(file)
            poses = port_qpos(trace)
    elif mode == 'playground':
        model, poses = playground_qpos(source)
    else:
        raise ValueError('Expected port or playground')
    render(model, poses, output, trace)
