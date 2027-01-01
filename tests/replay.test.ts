import { expect, test } from "bun:test";
import {
    Camera,
    CameraMode,
    createApp,
    MeshPlugin,
    PointLight,
    Transform,
} from "@dylanebert/shallot";
import { RenderLayers } from "@dylanebert/shallot/rendering";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { humanoidModel, rotate } from "@dylanebert/shallot-gpu-physics/rows";
import { RECORDED_TASKS, type RecordedTask, type RecordedWorld, readFrame } from "../src/record";
import { ReplayScene } from "../src/replay";
import { recordFixture, taskHeader } from "./record-fixture";

await setupGlobals();

type World = Awaited<ReturnType<typeof createApp>>["world"];
type Quaternion = [number, number, number, number];
type Triple = [number, number, number];

async function staged(
    task: RecordedTask,
    worlds: number,
    body: (scene: ReplayScene, world: World) => void,
) {
    const scene = ReplayScene.forRecord(taskHeader(task, worlds));
    const app = await createApp({ defaults: false, plugins: [MeshPlugin, scene.plugin] });
    try {
        body(scene, app.world);
    } finally {
        app.dispose();
    }
}

const place = (world: World, entity: number): Triple => {
    const { x, y, z } = world.storage(Transform).translation;
    return [x.get(entity), y.get(entity), z.get(entity)];
};
const turn = (world: World, entity: number): Quaternion => {
    const { x, y, z, w } = world.storage(Transform).rotation;
    return [x.get(entity), y.get(entity), z.get(entity), w.get(entity)];
};
const near = (actual: readonly number[], expected: readonly number[], tolerance = 1e-5) => {
    for (const [i, x] of actual.entries())
        if (!(Math.abs(x - expected[i]) <= tolerance))
            throw new Error(`lane ${i} is ${x}, not ${expected[i]}`);
};

/** Everything a pose moves, by entity. */
function posed(scene: ReplayScene, world: World) {
    const { arrows, grids } = scene as unknown as {
        arrows: number[][];
        grids: { lines: [number, number][] }[];
    };
    const moved = [
        ...scene.entities.flat(),
        ...scene.geometry.map(({ entity }) => entity),
        ...scene.cameras,
        ...scene.lights,
        ...arrows.flat(),
        ...grids.flatMap(({ lines }) => lines.flat()),
    ];
    const { scale } = world.storage(Transform);
    return moved.map((e) => [
        ...place(world, e),
        ...turn(world, e),
        scale.x.get(e),
        scale.y.get(e),
        scale.z.get(e),
    ]);
}

test.each(Object.keys(RECORDED_TASKS) as RecordedTask[])(
    "%s draws each recorded pose, whatever it drew before",
    async (task) => {
        const header = taskHeader(task, 4);
        const frames = recordFixture(header, 6)
            .slice(1)
            .map((bytes) => readFrame(header, bytes));
        // A walker far from where it was, so its floor marks have to follow.
        for (const world of frames[3]) for (const pose of world.poses) pose.position[0] += 7.3;
        const fresh: ReturnType<typeof posed>[] = [];
        for (const frame of frames)
            await staged(task, 4, (scene, world) => {
                scene.pose(world, frame);
                fresh.push(posed(scene, world));
                for (const [w, { poses }] of frame.entries()) {
                    const stage = [scene.offset(w), 0, 0];
                    for (const [b, pose] of poses.entries()) {
                        near(
                            place(world, scene.entities[w][b]),
                            pose.position.map((x, i) => x + stage[i]),
                        );
                        near(turn(world, scene.entities[w][b]), pose.rotation);
                    }
                }
                // What is drawn hangs from the body's center of mass.
                expect(scene.geometry.length > 0).toBe(task !== "cartpole");
                for (const part of scene.geometry) {
                    const pose = frame[part.world].poses[part.body];
                    const arm = rotate(pose.rotation as Quaternion, part.position as Triple);
                    near(
                        place(world, part.entity),
                        pose.position.map(
                            (x, i) => x + arm[i] + (i === 0 ? scene.offset(part.world) : 0),
                        ),
                    );
                    const [x, y, z] = [
                        [1, 0, 0],
                        [0, 1, 0],
                        [0, 0, 1],
                    ].map((axis) =>
                        rotate(
                            pose.rotation as Quaternion,
                            rotate(part.rotation as Quaternion, axis as Triple),
                        ),
                    );
                    const drawn = turn(world, part.entity);
                    near(rotate(drawn, [1, 0, 0]), x);
                    near(rotate(drawn, [0, 1, 0]), y);
                    near(rotate(drawn, [0, 0, 1]), z);
                }
                expect(() => scene.pose(world, frame.slice(1))).toThrow(
                    "Record world count changed",
                );
            });
        await staged(task, 4, (scene, world) => {
            for (const i of [3, 0, 5, 3, 1, 4, 2, 0]) {
                scene.pose(world, frames[i]);
                expect(posed(scene, world)).toEqual(fresh[i]);
            }
        });
    },
);

const sizes = [
    [1344, 768],
    [1023, 569],
] as const;
test.each(Object.keys(RECORDED_TASKS) as RecordedTask[])(
    "%s tiles cover the canvas once, and a world is drawn in its own alone",
    async (task) => {
        for (const worlds of [1, 2, 4, 9])
            await staged(task, worlds, (scene, world) => {
                for (const [width, height] of sizes) {
                    scene.resize(world, width, height);
                    expect(scene.tiles).toHaveLength(worlds);
                    for (const [w, tile] of scene.tiles.entries()) {
                        expect(Math.min(tile.x, tile.y)).toBeGreaterThanOrEqual(0);
                        expect(tile.x + tile.width).toBeLessThanOrEqual(width);
                        expect(tile.y + tile.height).toBeLessThanOrEqual(height);
                        for (const other of scene.tiles.slice(w + 1))
                            expect(
                                tile.x + tile.width <= other.x || tile.y + tile.height <= other.y,
                            ).toBe(true);
                        // 6.09 m holds the cart's whole travel and a level pole at each end.
                        if (task === "cartpole") {
                            expect(6.09 / tile.span).toBeGreaterThan(0.8);
                            expect(6.09 / tile.span).toBeLessThan(0.92);
                        }
                    }
                    const area = scene.tiles.reduce((sum, t) => sum + t.width * t.height, 0);
                    if (worlds !== 2) expect(area).toBe(width * height);
                }
                if (task === "cartpole") return;
                const { mask } = world.storage(RenderLayers);
                const layers = scene.cameras.map((camera) => mask.get(camera));
                expect(new Set(layers).size).toBe(worlds);
                for (const { entity, world: w } of scene.geometry)
                    expect(mask.get(entity)).toBe(layers[w]);
                for (const [w, light] of scene.lights.entries())
                    expect(mask.get(light)).toBe(layers[w]);
            });
    },
);

test("the humanoid's camera keeps MuJoCo's offset from its center of mass", async () => {
    const header = taskHeader("humanoid", 2);
    const frame = readFrame(header, recordFixture(header, 1)[1]);
    const { bodies } = humanoidModel();
    const links = bodies.slice(1);
    const mass = links.reduce((sum, body) => sum + body.mass, 0);
    const mean = (at: (i: number) => readonly number[]) =>
        [0, 1, 2].map((k) => links.reduce((sum, { mass }, i) => sum + mass * at(i)[k], 0) / mass);
    const rest = mean((i) => {
        const arm = rotate(links[i].rotation, links[i].center);
        return links[i].position.map((x, k) => x + arm[k]);
    });
    await staged("humanoid", 2, (scene, world) => {
        scene.pose(world, frame);
        for (const [w, camera] of scene.cameras.entries()) {
            const center = mean((i) => frame[w].poses[i + 1].position);
            // humanoid.xml's side camera in y-up: pos (0, 1, 3) from a torso at (0, 1.5, 0).
            const home = [scene.offset(w), 2.5, 3];
            near(
                place(world, camera),
                center.map((x, i) => x + home[i] - rest[i]),
            );
            near(rotate(turn(world, camera), [0, 0, -1]), [
                0,
                -1 / Math.sqrt(5),
                -2 / Math.sqrt(5),
            ]);
            expect(world.storage(Camera).mode.get(camera)).toBe(CameraMode.Perspective);
            expect(world.storage(Camera).fov.get(camera)).toBe(45);
            expect(world.storage(PointLight).shadowMapsEnabled.get(scene.lights[w])).toBe(1);
        }
    });
});

test.each(["go1", "op3", "berkeley-humanoid"] as const)(
    "%s's arrow points where its command asks it to go",
    async (task) => {
        const quarter = Math.SQRT1_2;
        // Facing +X and then -Z, asked forward, left and nowhere. Left of +X is -Z.
        for (const [rotation, command, direction] of [
            [
                [0, 0, 0, 1],
                [2, 0, 0],
                [1, 0, 0],
            ],
            [
                [0, 0, 0, 1],
                [0, 2, 0],
                [0, 0, -1],
            ],
            [
                [0, quarter, 0, quarter],
                [2, 0, 0],
                [0, 0, -1],
            ],
            [
                [0, quarter, 0, quarter],
                [0, 2, 0],
                [-1, 0, 0],
            ],
            [[0, 0, 0, 1], [0, 0, 1], undefined],
        ] as [Quaternion, Triple, Triple | undefined][])
            await staged(task, 1, (scene, world) => {
                const poses = scene.entities[0].map(() => ({ position: [3, 1, 2], rotation }));
                const frame: RecordedWorld = {
                    poses,
                    command,
                    action: 0,
                    reward: 0,
                    episodeStep: 1,
                    ended: false,
                };
                scene.pose(world, [frame]);
                const [[shaft]] = (scene as unknown as { arrows: number[][] }).arrows;
                const { scale } = world.storage(Transform);
                if (!direction) {
                    expect(scale.z.get(shaft)).toBe(0);
                    return;
                }
                expect(scale.x.get(shaft)).toBeCloseTo(0.5, 6);
                near(rotate(turn(world, shaft), [1, 0, 0]), direction);
                const [x, , z] = place(world, shaft);
                near([x, z], [3 + direction[0] / 4, 2 + direction[2] / 4]);
            });
    },
);
