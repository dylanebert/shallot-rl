"""Diagnostic: Playground HumanoidWalk with one model change, then train_playground.py unchanged.
VARIANT=noarmature sets every hinge's armature to zero."""
import os, runpy, sys
from mujoco_playground._src.dm_control_suite import humanoid
from mujoco_playground._src import mjx_env
variant = os.environ["VARIANT"]
original = humanoid.Humanoid._post_init
def post_init(self):
    if variant == "noarmature":
        self._mj_model.dof_armature[6:] = 0.0
    else:
        raise SystemExit(f"unknown variant {variant}")
    self._mjx_model = mjx_env.put_model(self._mj_model, impl=self._config.impl)
    print(f"VARIANT {variant}: armature {self._mj_model.dof_armature.tolist()}", flush=True)
    original(self)
humanoid.Humanoid._post_init = post_init
sys.argv = [sys.argv[1]] + sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
