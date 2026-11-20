import { ACTION_COUNT, BODY_LAYOUT, humanoidModel } from "@dylanebert/shallot-gpu-physics/rows";

// XML qpos order, not actuator order (abdomen and ankles differ).
// Relative Euler chart: remove the authored parent-to-child rest rotation.
// Singles retain the principal signed twist about their XML axis. For groups,
// decompose about first / middle / last XML axes; a two-axis group completes
// the basis with last × first and discards that middle swing coordinate.
// This names a projection, not a recovered MuJoCo qpos off its hinge manifold.
const jointGroups = [
    [1, 0],
    [2],
    [3, 4, 5],
    [6],
    [8, 7],
    [9, 10, 11],
    [12],
    [14, 13],
    [15, 16],
    [17],
    [18, 19],
    [20],
];
const layout = {
    jointAngles: 0,
    headHeight: ACTION_COUNT,
    extremities: ACTION_COUNT + 1,
    vertical: ACTION_COUNT + 13,
    comVelocity: ACTION_COUNT + 16,
    rootVelocity: ACTION_COUNT + 19,
    torsoSpin: ACTION_COUNT + 22,
    jointRates: ACTION_COUNT + 25,
};
const observations = layout.jointRates + ACTION_COUNT;
const flags = 2 * observations + 1;
export const HUMANOID_RESULT = {
    observation: 0,
    finalObservation: observations,
    reward: 2 * observations,
    terminated: flags,
    truncated: flags + 1,
    steps: flags + 2,
    state: flags + 3,
    stride: flags + 4,
} as const;

// The head and both hands are welded spheres. Select their local centers
// from the translated model, rather than duplicating the XML coordinates.
const torso = 1;
const shapes = humanoidModel().shapes;
function weldedCenter(body: number) {
    const shape = shapes.find((s) => s.body === body && s.a.every((x, i) => x === s.b[i]));
    if (!shape) throw new Error(`Missing humanoid landmark on body ${body}`);
    return shape.a;
}

export const HUMANOID_TASK = {
    actions: ACTION_COUNT,
    observations,
    layout,
    jointGroups,
    torso,
    head: weldedCenter(torso),
    extremities: [
        { body: 13, offset: weldedCenter(13) },
        { body: 9 },
        { body: 11, offset: weldedCenter(11) },
        { body: 6 },
    ],
    reward: {
        standHeight: 1.4,
        heightMargin: 0.35,
        standFalloff: Math.log(10),
        uprightMargin: 1.9,
        controlBaseline: 4,
        moveWeight: 5,
        targetSpeed: 1,
    },
    // Any NaN in a nonground body's pose or velocity ends the episode.
    termination: {
        firstBody: torso,
        quaternion: BODY_LAYOUT.rotation,
        vectors: [BODY_LAYOUT.position, BODY_LAYOUT.linearVelocity, BODY_LAYOUT.angularVelocity],
        reward: 0,
    },
    // Seeds are accepted by the task interface but do not randomize this pose.
    reset: { defaultSeed: 0 },
    episodeLength: 1500,
} as const;
