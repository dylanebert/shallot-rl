"""Export a Playground PPO checkpoint's normalizer and policy params to JSON."""
import json, sys
import numpy as np
import jax
from brax.training.agents.ppo import checkpoint
path, out = sys.argv[1], sys.argv[2]
params = checkpoint.load(path)
norm, policy = params[0], params[1]
print("parts", len(params), [type(x).__name__ for x in params], "count", type(norm.count))
leaves = jax.tree_util.tree_flatten_with_path(policy)[0]
value = jax.tree_util.tree_flatten_with_path(params[2])[0] if len(params) > 2 else []
print([(jax.tree_util.keystr(k), np.shape(v)) for k, v in leaves])
json.dump({"mean": np.asarray(norm.mean).tolist(), "std": np.asarray(norm.std).tolist(),
           "count": float(np.asarray(norm.count).astype(np.float64)) if not hasattr(norm.count, "hi") else float(int(np.asarray(norm.count.hi)) * 2**32 + int(np.asarray(norm.count.lo))), "policy": {jax.tree_util.keystr(k): np.asarray(v).tolist() for k, v in leaves}, "value": {jax.tree_util.keystr(k): np.asarray(v).tolist() for k, v in value}}, open(out, "w"))
