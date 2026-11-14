"""Diagnostic: an exported Playground HumanoidWalk policy on CPU MuJoCo at 60 Hz / 4 substeps.
Usage: mjtransfer.py <export.json> <episodes> <stochastic 0|1> <armature scale>"""
import json, sys
import numpy as np, mujoco
path, episodes, stochastic, armature = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
p = json.load(open(path))
layers = []
i = 0
while f"['params']['hidden_{i}']['kernel']" in p["policy"]:
    layers.append((np.array(p["policy"][f"['params']['hidden_{i}']['kernel']"]), np.array(p["policy"][f"['params']['hidden_{i}']['bias']"])))
    i += 1
mean, std = np.array(p["mean"]), np.array(p["std"])
xml = "/home/bits/kex/reference/mujoco-playground/mujoco_playground/_src/dm_control_suite/xmls/humanoid.xml"
from mujoco_playground._src.dm_control_suite import common
m = mujoco.MjModel.from_xml_string(open(xml).read(), common.get_assets())
m.opt.timestep = 1 / 240
m.dof_armature[6:] *= armature
import os
if os.environ.get("LIMIT") == "hard":
    m.jnt_solimp[1:] = [0.9, 0.95, 0.001, 0.5, 2]
if os.environ.get("CONTACT") == "hard":
    m.geom_solref[:, 0] = 0.005
if os.environ.get("DAMPING"):
    m.dof_damping[6:] *= float(os.environ["DAMPING"])
d = mujoco.MjData(m)
head, torso = m.body("head").id, m.body("torso").id
ext = [m.body(s + l).id for s in ("left_", "right_") for l in ("hand", "foot")]
sens = m.sensor("torso_subtreelinvel")
def obs():
    R = d.xmat[torso].reshape(3, 3)
    return np.concatenate([d.qpos[7:], [d.xpos[head, 2]], ((d.xpos[ext] - d.xpos[torso]) @ R).ravel(), R[2], d.sensordata[sens.adr[0]:sens.adr[0] + 3], d.qvel])
def tol_gauss(x, lo, margin):
    dd = np.maximum(lo - x, 0) / margin
    return np.exp(np.log(0.1) * dd * dd)
MASK = np.ones(21)
if os.environ.get("MASK"):
    MASK = np.zeros(21); MASK[[int(x) for x in os.environ["MASK"].split(",")]] = 1
rng = np.random.default_rng(0)
out = []
for e in range(episodes):
    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
    total = 0
    for t in range(1500):
        x = (obs() - mean) / std
        for k, (w, b) in enumerate(layers):
            x = x @ w + b
            if k < len(layers) - 1: x = x / (1 + np.exp(-x))
        loc, scale = x[:21], np.log1p(np.exp(x[21:])) + 0.001
        a = np.tanh(loc + stochastic * scale * rng.standard_normal(21) * MASK)
        d.ctrl[:] = a
        for _ in range(4): mujoco.mj_step(m, d)
        R = d.xmat[torso].reshape(3, 3)
        standing = tol_gauss(d.xpos[head, 2], 1.4, 0.35)
        upright = np.clip((R[2, 2] + 1) / 1.9, 0, 1)
        control = (4 + np.maximum(0, 1 - a * a).mean()) / 5
        v = d.sensordata[sens.adr[0]:sens.adr[0] + 2]
        move = (5 * np.clip(np.linalg.norm(v), 0, 1) + 1) / 6
        total += standing * upright * control * move
    out.append(total / 1500)
print(json.dumps(dict(env={k: os.environ.get(k) for k in ("LIMIT", "CONTACT", "DAMPING", "MASK")}, mean=float(np.mean(out)), stochastic=stochastic, armatureScale=armature, returns=out)))
