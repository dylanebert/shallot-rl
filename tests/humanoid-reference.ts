// Float64 transcription of Playground humanoid.py at d59156e0. Geometry and
// inertia are the public translated model's; all observation/reward math is here.
import { BODY_LAYOUT, humanoidModel } from "@dylanebert/shallot-gpu-physics";

type V = number[];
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
// XML body indices after jointless bodies are welded. Axes are authored in
// child frames, in qpos order, and normalized as MuJoCo normalizes them.
const joints: [number, number, V[]][] = [
    [
        1,
        2,
        [
            [0, 0, 1],
            [0, 1, 0],
        ],
    ],
    [2, 3, [[1, 0, 0]]],
    [
        3,
        4,
        [
            [1, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
        ],
    ],
    [4, 5, [[0, -1, 0]]],
    [
        5,
        6,
        [
            [0, 1, 0],
            [1, 0, 0.5],
        ],
    ],
    [
        3,
        7,
        [
            [-1, 0, 0],
            [0, 0, -1],
            [0, 1, 0],
        ],
    ],
    [7, 8, [[0, -1, 0]]],
    [
        8,
        9,
        [
            [0, 1, 0],
            [1, 0, 0.5],
        ],
    ],
    [
        1,
        10,
        [
            [2, 1, 1],
            [0, -1, 1],
        ],
    ],
    [10, 11, [[0, -1, 1]]],
    [
        1,
        12,
        [
            [2, -1, 1],
            [0, 1, 1],
        ],
    ],
    [12, 13, [[0, -1, -1]]],
];
export function humanoidReference(rows: Float32Array, action: Float32Array) {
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
    for (const [parent, child, raw] of joints) {
        const axes = raw.map(unit);
        const rest =
            child === 2 || child === 3
                ? [0, -0.002 / Math.sqrt(1.000004), 0, 1 / Math.sqrt(1.000004)]
                : [0, 0, 0, 1];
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
    const torso = q(1),
        torsoPos = origin(1),
        inverse = conjugate(torso);
    const head = add(torsoPos, rotate(torso, [0, 0, 0.19]));
    const extremities = [
        add(origin(13), rotate(q(13), [0.18, -0.18, 0.18])),
        origin(9),
        add(origin(11), rotate(q(11), [0.18, 0.18, 0.18])),
        origin(6),
    ].flatMap((p) => rotate(inverse, sub(p, torsoPos)));
    const vertical = rotate(inverse, [0, 1, 0]);
    let com = [0, 0, 0],
        mass = 0;
    for (let b = 1; b < model.bodies.length; b++) {
        mass += model.bodies[b].mass;
        com = add(com, scale(velocity(b), model.bodies[b].mass));
    }
    com = zup(scale(com, 1 / mass));
    const root = zup(sub(velocity(1), cross(omega(1), rotate(torso, model.bodies[1].center))));
    const obs = [
        ...angles,
        head[1],
        ...extremities,
        ...vertical,
        ...com,
        ...root,
        ...rotate(inverse, omega(1)),
        ...rates,
    ];
    const standing = Math.exp(-Math.log(10) * (Math.max(0, 1.4 - head[1]) / 0.35) ** 2);
    const upright = Math.max(0, Math.min(1, (vertical[2] + 1) / 1.9));
    const smallControl =
        (4 + Array.from(action).reduce((s, a) => s + Math.max(0, 1 - a * a), 0) / 21) / 5;
    const move = (5 * Math.min(1, Math.hypot(com[0], com[1])) + 1) / 6;
    const invalid = model.bodies.some(
        (_, b) =>
            b > 0 && [...q(b), ...field(b, 0), ...velocity(b), ...omega(b)].some(Number.isNaN),
    );
    return { obs, reward: invalid ? 0 : standing * upright * smallControl * move, invalid };
}
