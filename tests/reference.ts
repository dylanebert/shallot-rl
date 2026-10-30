import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics";

// Independent float64 reference from Playground cartpole.py _get_obs and
// _dense_reward and reward.py tolerance/_sigmoids, not the environment kernels.
// MuJoCo's zz/xz matrix entries become yy/xy in the port's y-up coordinates.
export function observation(rows: Float32Array, world: number): number[] {
    const cart = (world * 3 + 1) * BODY_LAYOUT.stride;
    const pole = cart + BODY_LAYOUT.stride;
    const [x, y, z, w] = rows.subarray(
        pole + BODY_LAYOUT.rotation,
        pole + BODY_LAYOUT.rotation + 4,
    );
    // Rotate local upright (0,1,0) via quaternion multiplication q*v*conjugate(q).
    const cosine = w * w - x * x + y * y - z * z;
    const sine = 2 * (x * y - w * z);
    return [
        rows[cart + BODY_LAYOUT.position],
        cosine,
        sine,
        rows[cart + BODY_LAYOUT.linearVelocity],
        rows[pole + BODY_LAYOUT.angularVelocity + 2] - rows[cart + BODY_LAYOUT.angularVelocity + 2],
    ];
}

function tolerance(x: number, margin: number, quadratic = false): number {
    if (x === 0) return 1;
    const distance = Math.abs(x) / margin;
    if (quadratic) return distance < 1 ? 1 - distance ** 2 : 0;
    const scaled = distance * Math.sqrt(-2 * Math.log(0.1));
    return Math.exp(-0.5 * scaled ** 2);
}

export function reward(obs: number[], action: number): number {
    const upright = (obs[1] + 1) / 2;
    const centered = (1 + tolerance(obs[0], 2)) / 2;
    const smallControl = (4 + tolerance(action, 1, true)) / 5;
    const smallVelocity = (1 + tolerance(obs[4], 5)) / 2;
    return upright * centered * smallControl * smallVelocity;
}
