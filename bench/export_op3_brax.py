"""Export the OP3 checkpoint and independent deterministic Brax inference samples."""
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jp
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint, networks

OBSERVATIONS, ACTIONS = 147, 20
POLICY, VALUE = (128,) * 4, (256,) * 5


def load_op3(path):
    # The stock Brax 0.14.2 config loader treats a null mean initializer as a name.
    config = json.loads((Path(path) / 'ppo_network_config.json').read_text())
    kwargs = config['network_factory_kwargs']
    expected = dict(activation='silu', distribution_type='tanh_normal',
                    policy_hidden_layer_sizes=list(POLICY), value_hidden_layer_sizes=list(VALUE),
                    policy_obs_key='state', value_obs_key='state', mean_kernel_init_fn=None,
                    policy_network_kernel_init_fn='lecun_uniform',
                    value_network_kernel_init_fn='lecun_uniform',
                    state_dependent_std=False, use_distributional_critic=False)
    if (not config['normalize_observations'] or config['action_size'] != ACTIONS or
            config['observation_size']['shape'] != [OBSERVATIONS] or
            any(kwargs.get(k) != v for k, v in expected.items())):
        raise ValueError(f'Unexpected OP3 PPO configuration: {config}')
    nets = networks.make_ppo_networks(
        OBSERVATIONS, ACTIONS,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=POLICY, value_hidden_layer_sizes=VALUE,
        policy_obs_key='state', value_obs_key='state',
    )
    params = checkpoint.load(path)
    return params, networks.make_inference_fn(nets)(params, deterministic=True)


def extract(path):
    (stats, actor, critic), infer = load_op3(path)

    def layers(tree, count):
        params = tree['params']
        return [dict(kernel=params[f'hidden_{i}']['kernel'].tolist(),
                     bias=params[f'hidden_{i}']['bias'].tolist()) for i in range(count)]

    obs = jp.sin(jp.arange(8 * OBSERVATIONS, dtype=jp.float32).reshape(8, OBSERVATIONS) * 0.17)
    actions, _ = infer(obs, jax.random.key(17))
    return dict(actor=layers(actor, len(POLICY) + 1), critic=layers(critic, len(VALUE) + 1),
                mean=stats.mean.tolist(), std=stats.std.tolist(),
                observations=obs.tolist(), actions=actions.tolist())


if __name__ == '__main__':
    with open(sys.argv[2], 'w') as file:
        json.dump(extract(sys.argv[1]), file, allow_nan=False, separators=(',', ':'))
