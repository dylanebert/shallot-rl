import { BODY_LAYOUT, conjugate, qmul, rotate, UP } from "@dylanebert/shallot-gpu-physics/rows";

const B = BODY_LAYOUT;
const axes = [
    [0, 0, 1],
    [-Math.SQRT1_2, Math.SQRT1_2, 0],
    [0, 0, 1],
    [Math.SQRT1_2, Math.SQRT1_2, 0],
] as const;

/** Float64 reconstruction of ant.py's q[2:] and qd, in MJCF joint order. */
export function antObservation(rows: Float32Array, world: number) {
    const start = world * 10 * B.stride;
    const slice = (body: number, offset: number, width: number) => {
        const lane = start + body * B.stride + offset;
        return rows.subarray(lane, lane + width);
    };
    const q = (body: number) => Array.from(slice(body, B.rotation, 4));
    const omega = (body: number) => Array.from(slice(body, B.angularVelocity, 3));
    const inverseUp = conjugate(UP);
    const [x, y, z, w] = qmul(inverseUp, q(1));
    const pos = [slice(1, B.position, 3)[1], w, x, y, z];
    const vel = [
        ...rotate(inverseUp, Array.from(slice(1, B.linearVelocity, 3))),
        ...rotate(conjugate(q(1)), omega(1)),
    ];
    for (let j = 0; j < 8; j++) {
        const child = j + 2;
        const parent = j % 2 ? child - 1 : 1;
        const axis = axes[j % axes.length];
        const rel = qmul(conjugate(q(parent)), q(child));
        const projection = axis.reduce((sum, a, i) => sum + rel[i] * a, 0);
        const angle = 2 * Math.atan2(projection, rel[3]);
        pos.push(angle - 2 * Math.PI * Math.floor((angle + Math.PI) / (2 * Math.PI)));
        const parentFrameRate = rotate(
            conjugate(q(parent)),
            omega(child).map((v, i) => v - omega(parent)[i]),
        );
        vel.push(axis.reduce((sum, a, i) => sum + parentFrameRate[i] * a, 0));
    }
    return [...pos, ...vel];
}

/** ant.py's default terms, in 0.05 s control-step units at 60 Hz. */
export function antTransition(
    x0: number,
    x1: number,
    z: number,
    action: ArrayLike<number>,
    scale: number,
) {
    const dt = 1 / 60;
    const forward = (x1 - x0) / (dt * Math.sqrt(scale));
    const survive = 1; // Included even on the unhealthy, terminal transition.
    const control = -0.5 * Array.from(action).reduce((sum, a) => sum + a ** 2, 0);
    const contact = 0;
    const terms = { forward, survive, control, contact };
    const factor = dt / 0.05;
    return {
        forward: terms.forward * factor,
        survive: terms.survive * factor,
        control: terms.control * factor,
        contact: terms.contact * factor,
        reward: (forward + survive + control + contact) * factor,
        terminated: Number(z < 0.2 * scale || z > scale),
    };
}
