// CPU observation and reward for standard-physics policy replay.
// Playground humanoid.py at d59156e0; geometry/inertia from the translated model.
import { BODY_LAYOUT, humanoidModel } from "@dylanebert/shallot-gpu-physics/rows";
import { HUMANOID_TASK as T } from "./humanoid-task";

type V = readonly number[];
const dot = (a: V, b: V) => a.reduce((s, x, i) => s + x * b[i], 0);
const cross = (a: V, b: V) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];
const unit = (v: V) => v.map((x) => x / Math.hypot(...v));
const add = (a: V, b: V) => a.map((x, i) => x + b[i]);
const sub = (a: V, b: V) => a.map((x, i) => x - b[i]);
const scale = (a: V, s: number) => a.map((x) => x * s);
const conjugate = (q: V) => [-q[0], -q[1], -q[2], q[3]];
function multiply(a: V, b: V) {
    return [
        ...add(
            add(scale(b.slice(0, 3), a[3]), scale(a.slice(0, 3), b[3])),
            cross(a.slice(0, 3), b.slice(0, 3)),
        ),
        a[3] * b[3] - dot(a.slice(0, 3), b.slice(0, 3)),
    ];
}
function matrix(q: V) {
    const [x, y, z, w] = q;
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ];
}
const apply = (m: number[][], v: V) => m.map((row) => dot(row, v));
const rotate = (q: V, v: V) => apply(matrix(q), v);
const zup = (v: V) => [v[0], -v[2], v[1]];
const model = humanoidModel();
const joints = T.jointGroups.map((group) => {
    const { a: parent, b: child } = model.motors[group[0]];
    const rest = multiply(conjugate(model.bodies[parent].rotation), model.bodies[child].rotation);
    const axes = group.map((i) => {
        const motor = model.motors[i];
        return motor.frame === "a" ? rotate(conjugate(rest), motor.axis) : motor.axis;
    });
    return { parent, child, rest, axes };
});
export function evaluateHumanoidCPU(rows: Float32Array, action: Float32Array) {
    const field = (b: number, offset: number, n = 3) =>
        Array.from(
            rows.subarray(b * BODY_LAYOUT.stride + offset, b * BODY_LAYOUT.stride + offset + n),
        );
    const q = (b: number) => field(b, BODY_LAYOUT.rotation, 4);
    const omega = (b: number) => field(b, BODY_LAYOUT.angularVelocity);
    const velocity = (b: number) => field(b, BODY_LAYOUT.linearVelocity);
    const origin = (b: number) =>
        sub(field(b, BODY_LAYOUT.position), rotate(q(b), model.bodies[b].center));
    const angles: number[] = [],
        rates: number[] = [];
    for (const { parent, child, rest, axes } of joints) {
        const relative = multiply(conjugate(rest), multiply(conjugate(q(parent)), q(child)));
        if (axes.length === 1) {
            const projection = dot(relative.slice(0, 3), axes[0]);
            angles.push(
                Math.atan2(2 * relative[3] * projection, relative[3] ** 2 - projection ** 2),
            );
        } else {
            const a = axes[0],
                c = axes.at(-1)!;
            const b = axes.length === 3 ? axes[1] : unit(cross(c, a));
            const h = dot(cross(a, b), c),
                m = matrix(relative);
            angles.push(Math.atan2(-h * dot(b, apply(m, c)), dot(c, apply(m, c))));
            if (axes.length === 3)
                angles.push(Math.asin(Math.max(-1, Math.min(1, h * dot(a, apply(m, c))))));
            angles.push(Math.atan2(-h * dot(a, apply(m, b)), dot(a, apply(m, a))));
        }
        // Translation's instantaneous hinge basis: first carried by parent+rest,
        // last by child, middle is their signed normal. Rates solve omega=A qdot.
        const first = rotate(multiply(q(parent), rest), axes[0]),
            last = rotate(q(child), axes.at(-1)!);
        const worldAxes =
            axes.length === 1
                ? [last]
                : [
                      first,
                      ...(axes.length === 3
                          ? [
                                scale(
                                    unit(cross(first, last)),
                                    Math.sign(dot(cross(axes[0], axes[2]), axes[1])),
                                ),
                            ]
                          : []),
                      last,
                  ];
        const relativeOmega = sub(omega(child), omega(parent));
        if (axes.length === 1) rates.push(dot(last, relativeOmega));
        else {
            if (axes.length === 2) worldAxes.push(unit(cross(first, last)));
            const determinant = dot(worldAxes[0], cross(worldAxes[1], worldAxes[2]));
            for (let k = 0; k < axes.length; k++)
                rates.push(
                    dot(relativeOmega, cross(worldAxes[(k + 1) % 3], worldAxes[(k + 2) % 3])) /
                        determinant,
                );
        }
    }
    const torso = q(T.torso),
        torsoPos = origin(T.torso),
        inverse = conjugate(torso);
    const head = add(torsoPos, rotate(torso, T.head));
    const extremities = T.extremities.flatMap((point) => {
        const p = origin(point.body);
        const landmark = "offset" in point ? add(p, rotate(q(point.body), point.offset)) : p;
        return rotate(inverse, sub(landmark, torsoPos));
    });
    const vertical = rotate(inverse, [0, 1, 0]);
    let com = [0, 0, 0],
        mass = 0;
    for (let b = 1; b < model.bodies.length; b++) {
        mass += model.bodies[b].mass;
        com = add(com, scale(velocity(b), model.bodies[b].mass));
    }
    com = zup(scale(com, 1 / mass));
    const root = zup(
        sub(velocity(T.torso), cross(omega(T.torso), rotate(torso, model.bodies[T.torso].center))),
    );
    const obs = new Array<number>(T.observations);
    const L = T.layout;
    obs[L.headHeight] = head[1];
    for (const [offset, lanes] of [
        [L.jointAngles, angles],
        [L.extremities, extremities],
        [L.vertical, vertical],
        [L.comVelocity, com],
        [L.rootVelocity, root],
        [L.torsoSpin, rotate(inverse, omega(T.torso))],
        [L.jointRates, rates],
    ] as const)
        lanes.forEach((value, i) => {
            obs[offset + i] = value;
        });
    const r = T.reward;
    const standing = Math.exp(
        -r.standFalloff * (Math.max(0, r.standHeight - head[1]) / r.heightMargin) ** 2,
    );
    const upright = Math.max(0, Math.min(1, (vertical[2] + 1) / r.uprightMargin));
    const smallControl =
        (r.controlBaseline +
            Array.from(action).reduce((s, a) => s + Math.max(0, 1 - a * a), 0) / T.actions) /
        (r.controlBaseline + 1);
    const move =
        (r.moveWeight * Math.min(r.targetSpeed, Math.hypot(com[0], com[1])) + 1) /
        (r.moveWeight + 1);
    const invalid = model.bodies.some(
        (_, b) =>
            b >= T.termination.firstBody &&
            (field(b, T.termination.quaternion, 4).some(Number.isNaN) ||
                T.termination.vectors.some((offset) => field(b, offset).some(Number.isNaN))),
    );
    return {
        obs,
        reward: invalid ? T.termination.reward : standing * upright * smallControl * move,
        invalid,
    };
}
