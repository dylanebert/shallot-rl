import {
    antModel,
    berkeleyFootHalfExtents,
    berkeleyModel,
    conjugate,
    go1Model,
    op3Model,
    rotate,
} from "@dylanebert/shallot-gpu-physics/rows";

export type ReplayBody = "go1" | "op3" | "berkeley" | "ant";
type Vec3 = [number, number, number];
type Rotation = [number, number, number, number];
type Form =
    | { form: "box"; size: Vec3 }
    | { form: "capsule"; size: [radius: number, length: number]; segments: number; rings: number }
    | { form: "cylinder"; size: [radius: number, halfLength: number] };

/** Body indices include the ground at 0. Offsets are relative to the recorded center of mass.
 * Boxes use full extents. Capsules and eight-sided cylinders run along local +Y. */
export type ReplayPart = Form & {
    body: number;
    offset: Vec3;
    rotation: Rotation;
    dark: boolean;
};

const vec = ([x, y, z]: readonly number[], scale: number): Vec3 => [
    x * scale,
    y * scale,
    z * scale,
];
const sub = ([x, y, z]: readonly number[], [a, b, c]: readonly number[]): Vec3 => [
    x - a,
    y - b,
    z - c,
];
const box = (size: Vec3): Form => ({ form: "box", size });
const capsule = (radius: number, length: number, segments = 8, rings = 4): Form => ({
    form: "capsule",
    size: [radius, length],
    segments,
    rings,
});
const cylinder = (radius: number, halfLength: number): Form => ({
    form: "cylinder",
    size: [radius, halfLength],
});

export function segmentRotation(x: number, y: number, z: number): Rotation {
    const norm = Math.hypot(z, -x, 1 + y);
    return norm > 1e-8 ? [z / norm, 0, -x / norm, (1 + y) / norm] : [1, 0, 0, 0];
}

function along([x, y, z]: readonly number[], length: number): Rotation {
    return segmentRotation(x / length, y / length, z / length);
}

export function replayDressing(
    body: ReplayBody,
    scale = 1,
): { bodyCount: number; parts: ReplayPart[] } {
    const parts: ReplayPart[] = [];
    const add = (
        body: number,
        shape: Form,
        offset: Vec3,
        dark = false,
        rotation: Rotation = [0, 0, 0, 1],
    ) => {
        parts.push({ ...shape, body, offset, rotation, dark });
    };
    if (body === "ant") {
        const ant = antModel(scale);
        add(1, box(vec([0.46, 0.46, 0.26], scale)), [0, 0, 0]);
        for (const joint of ant.joints) {
            const link = ant.bodies[joint.b - 1];
            const length = Math.hypot(...link.center);
            const shape = capsule(ant.radius * 0.83, 2 * length);
            const rotation = along(link.center, length);
            if (joint.a === 1) add(1, shape, vec(joint.anchorA, 0.5), false, rotation);
            add(joint.b, shape, [0, 0, 0], false, rotation);
            add(
                joint.b,
                cylinder(0.09 * scale, 0.075 * scale),
                vec(link.center, -1),
                true,
                segmentRotation(...joint.axis),
            );
            if (link.foot)
                add(
                    joint.b,
                    capsule(ant.radius, 0.03 * scale),
                    sub(link.foot, link.center),
                    true,
                    rotation,
                );
        }
        return { bodyCount: ant.bodies.length + 1, parts };
    }
    if (body === "op3") {
        const model = op3Model(scale);
        const offset = (i: number, p: Vec3) => sub(p, model[i].center);
        add(1, box(vec([0.081, 0.109, 0.136], scale)), offset(0, vec([-0.011, 0, 0.064], scale)));
        add(
            3,
            box(vec([0.071, 0.086, 0.067], scale)),
            offset(2, vec([0.002, -0.018, 0.029], scale)),
        );
        for (const [i, link] of model.entries()) {
            if (link.axis)
                add(
                    i + 1,
                    cylinder(0.019 * scale, 0.017 * scale),
                    offset(i, [0, 0, 0]),
                    true,
                    segmentRotation(link.axis[0], link.axis[1], link.axis[2]),
                );
            for (const foot of link.feet)
                add(i + 1, box(vec(foot.halfExtents, 2)), offset(i, foot.center), true);
        }
        for (const [i, link] of model.entries()) {
            if (!/(sho_roll|el_link|hip_pitch|knee_link)/.test(link.name)) continue;
            const end = model.find((child) => child.parent === i)?.offset ?? [
                0,
                (link.name.startsWith("l_") ? 0.079 : -0.079) * scale,
                0,
            ];
            const length = Math.hypot(...end);
            const radius = (/hip|knee/.test(link.name) ? 0.022 : 0.018) * scale;
            add(
                i + 1,
                capsule(radius, Math.max(0, length - radius * 1.6)),
                offset(i, vec(end, 0.5)),
                false,
                along(end, length),
            );
        }
        return { bodyCount: model.length + 1, parts };
    }
    if (body === "berkeley") {
        const model = berkeleyModel();
        const offset = (i: number, p: Vec3) => vec(sub(p, model[i].center), scale);
        add(1, box(vec([0.21, 0.22, 0.29], scale)), offset(0, [0.01, 0, 0.11]));
        for (const [i, link] of model.entries()) {
            if (!link.hinge && !link.foot) continue;
            const frame = conjugate(link.localFrame);
            const rotation = segmentRotation(...rotate(frame, [0, 0, 1]));
            if (link.hinge)
                add(
                    i + 1,
                    cylinder(0.033 * scale, 0.034 * scale),
                    offset(i, link.anchor),
                    true,
                    rotation,
                );
            if (link.foot) {
                add(
                    i + 1,
                    box(vec(berkeleyFootHalfExtents, 2 * scale)),
                    offset(i, [0, 0, 0]),
                    true,
                );
                add(
                    i + 1,
                    cylinder(0.027 * scale, 0.0325 * scale),
                    offset(i, rotate(frame, [0, 0.0430961687, 0.0255])),
                    true,
                    rotation,
                );
            }
        }
        for (let i = 1; i < model.length; i++) {
            const end = model.find((child) => child.parent === i)?.offset;
            if (!end) continue;
            const length = Math.hypot(...end);
            const radius = length > 0.1 ? 0.028 : 0.021;
            add(
                i + 1,
                capsule(radius * scale, Math.max(0, length - radius) * scale),
                offset(i, vec(end, 0.5)),
                false,
                along(end, length),
            );
        }
        return { bodyCount: model.length + 1, parts };
    }
    const model = go1Model();
    add(1, box(vec([0.38, 0.13, 0.11], scale)), vec(model[0].center, -scale));
    add(1, box(vec([0.08, 0.084, 0.076], scale)), vec(sub([0.214, 0, 0], model[0].center), scale));
    for (let i = 1; i < model.length; i++) {
        const { center, hinge, foot } = model[i];
        const end = model[i + 1]?.parent === i ? model[i + 1].offset : [0, 0, -0.213];
        const length = Math.hypot(...end);
        const radius = i % 3 === 1 ? 0.038 : i % 3 === 2 ? 0.024 : 0.017;
        add(
            i + 1,
            capsule(radius * scale, length * scale, 32, 16),
            vec(sub(vec(end, 0.5), center), scale),
            false,
            along(end, length),
        );
        if (hinge) {
            const [x, y, z] = hinge.axis;
            add(
                i + 1,
                cylinder(0.046 * scale, (foot ? 0.031 : 0.02) * scale),
                vec(center, -scale),
                true,
                segmentRotation(x, y, z),
            );
        }
    }
    return { bodyCount: model.length + 1, parts };
}
