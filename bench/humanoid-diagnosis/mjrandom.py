import sys, numpy as np, mujoco
from mujoco_playground._src.dm_control_suite import common
xml = "/home/bits/kex/reference/mujoco-playground/mujoco_playground/_src/dm_control_suite/xmls/humanoid.xml"
for arm in (1.0, 0.0):
    m = mujoco.MjModel.from_xml_string(open(xml).read(), common.get_assets()); m.opt.timestep = 1 / 240
    m.dof_armature[6:] *= arm
    d = mujoco.MjData(m); rng = np.random.default_rng(0); head = m.body("head").id
    hs, vs, nan = [], [], 0
    for t in range(1500):
        d.ctrl[:] = np.tanh(rng.standard_normal(21) * 0.75)
        for _ in range(4): mujoco.mj_step(m, d)
        if np.isnan(d.qvel).any(): nan += 1; mujoco.mj_resetData(m, d)
        hs.append(d.xpos[head, 2]); vs.append(np.abs(d.qvel).max())
    print(dict(armature=arm, headMax=round(max(hs), 2), headMean=round(float(np.mean(hs)), 3), qvelMax=round(max(vs), 1), qvelMedian=round(float(np.median(vs)), 1), nanResets=nan, warnings=[int(w.number) for w in d.warning]))
