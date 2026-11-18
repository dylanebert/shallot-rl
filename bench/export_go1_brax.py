"""Extract Go1's Brax tensors and independent deterministic inference samples.

Run with Playground's Python. Use '-' instead of a checkpoint path to generate
an initialized network with nonidentity observation statistics for a loader test.
"""
import json
import sys

import jax
import jax.numpy as jp
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint, networks


def go1_networks():
    widths = (512, 256, 128)
    return networks.make_ppo_networks(
        dict(state=48, privileged_state=123), 12,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=widths, value_hidden_layer_sizes=widths,
        value_obs_key='privileged_state',
    )


def load_go1(path):
    # Brax 0.14.2 load_config looks up the serialized null mean initializer
    # as a name. Go1's factory uses its default (None) for that argument.
    from pathlib import Path
    config = json.loads((Path(path) / 'ppo_network_config.json').read_text())
    kwargs = config['network_factory_kwargs']
    expected = dict(activation='silu', distribution_type='tanh_normal',
                    policy_hidden_layer_sizes=[512, 256, 128],
                    value_hidden_layer_sizes=[512, 256, 128],
                    policy_obs_key='state', value_obs_key='privileged_state',
                    policy_network_kernel_init_fn='lecun_uniform',
                    value_network_kernel_init_fn='lecun_uniform',
                    mean_kernel_init_fn=None, use_distributional_critic=False)
    if (not config['normalize_observations'] or config['action_size'] != 12 or
            any(kwargs.get(k) != v for k, v in expected.items())):
        raise ValueError('Unexpected Go1 PPO configuration')
    params = checkpoint.load(path)
    return params, networks.make_inference_fn(go1_networks())(params, deterministic=True)


def extract(path):
    sizes = dict(state=48, privileged_state=123)
    if path == '-':
        nets = go1_networks()
        stats = running_statistics.init_state({k: jp.zeros(n) for k, n in sizes.items()})
        stats = stats.replace(
            mean={k: jp.linspace(-0.5, 0.4, n) for k, n in sizes.items()},
            std={k: jp.linspace(0.5, 1.5, n) for k, n in sizes.items()},
        )
        params = (stats, nets.policy_network.init(jax.random.key(15)),
                  nets.value_network.init(jax.random.key(16)))
        infer = networks.make_inference_fn(nets)(params, deterministic=True)
    else:
        params, infer = load_go1(path)

    def layers(tree):
        tree = tree['params']
        return [dict(kernel=tree[f'hidden_{i}']['kernel'].tolist(),
                     bias=tree[f'hidden_{i}']['bias'].tolist()) for i in range(4)]

    stats, actor, critic = params
    obs = {k: jp.sin(jp.arange(8 * n, dtype=jp.float32).reshape(8, n) * 0.17)
           for k, n in sizes.items()}
    actions, _ = infer(obs, jax.random.key(17))
    return dict(actor=layers(actor), critic=layers(critic),
                mean={k: stats.mean[k].tolist() for k in sizes},
                std={k: stats.std[k].tolist() for k in sizes},
                observations=obs['state'].tolist(), actions=actions.tolist())


if __name__ == '__main__':
    with open(sys.argv[2], 'w') as file:
        json.dump(extract(sys.argv[1]), file, allow_nan=False, separators=(',', ':'))
