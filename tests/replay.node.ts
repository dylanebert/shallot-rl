import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Camera, CameraMode, createApp, MeshPlugin, Transform } from "@dylanebert/shallot";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { frameBytes, HEADER_BYTES, parseHeader, readFrame } from "../src/record";
import { ReplayScene } from "../src/replay";

await setupGlobals();

const bytes = readFileSync(process.argv[2]);
const header = parseHeader(bytes);
const size = frameBytes(header);
const humanoid = header.shape?.[0] === 67;
const scene = new ReplayScene(header.worlds, humanoid);
const app = await createApp({ defaults: false, plugins: [MeshPlugin, scene.plugin] });
function checkFraming(scene: ReplayScene, app: Awaited<ReturnType<typeof createApp>>): void {
    for (const [width, height] of [
        [1344, 768],
        [1024, 568],
    ]) {
        scene.resize(app.world, width, height);
        for (let w = 0; w < scene.worlds; w++) {
            const tile = scene.tiles[w];
            const camera = scene.cameras[w];
            assert.equal(app.world.storage(Camera).mode.get(camera), CameraMode.Orthographic);
            assert.equal(app.world.storage(Transform).translation.x.get(camera), scene.offset(w));
            const span =
                (app.world.storage(Camera).size.get(camera) * 2 * tile.width) / tile.height;
            assert.ok(6.09 / span > 0.8 && 6.09 / span < 0.92);
            assert.ok(tile.x + tile.width <= width && tile.y + tile.height <= height);
        }
    }
}
try {
    if (!humanoid) checkFraming(scene, app);
    for (const worlds of [1, 8]) {
        const otherScene = new ReplayScene(worlds);
        const otherApp = await createApp({
            defaults: false,
            plugins: [MeshPlugin, otherScene.plugin],
        });
        try {
            checkFraming(otherScene, otherApp);
        } finally {
            otherApp.dispose();
        }
    }
    console.log("Node: one camera per tile, full travel fills width with margin (1, 2, 8 worlds)");
    let count = 0;
    for (let offset = HEADER_BYTES; offset + size <= bytes.length; offset += size) {
        const frame = readFrame(header, bytes.subarray(offset, offset + size));
        scene.pose(app.world, frame);
        app.world.step(1 / 60);
        const transform = app.world.storage(Transform);
        for (let w = 0; w < header.worlds; w++) {
            for (let b = 0; b < (header.shape?.[2] ?? 3); b++) {
                const entity = scene.entities[w][b];
                const expected = frame[w].poses[b];
                assert.deepEqual(
                    [
                        transform.translation.x.get(entity),
                        transform.translation.y.get(entity),
                        transform.translation.z.get(entity),
                    ],
                    [
                        Math.fround(expected.position[0] + scene.offset(w)),
                        ...expected.position.slice(1),
                    ],
                    `frame ${count}, world ${w}, body ${b} position`,
                );
                assert.deepEqual(
                    [
                        transform.rotation.x.get(entity),
                        transform.rotation.y.get(entity),
                        transform.rotation.z.get(entity),
                        transform.rotation.w.get(entity),
                    ],
                    expected.rotation,
                    `frame ${count}, world ${w}, body ${b} rotation`,
                );
            }
        }
        // Render primitives live in body-local frames about the recorded COM.
        for (const g of scene.geometry) {
            const expected = frame[g.world].poses[g.body];
            const [x, y, z, w] = expected.rotation;
            const [a, b, c] = g.position;
            const rotated = [
                (1 - 2 * (y * y + z * z)) * a + 2 * (x * y - z * w) * b + 2 * (x * z + y * w) * c,
                2 * (x * y + z * w) * a + (1 - 2 * (x * x + z * z)) * b + 2 * (y * z - x * w) * c,
                2 * (x * z - y * w) * a + 2 * (y * z + x * w) * b + (1 - 2 * (x * x + y * y)) * c,
            ];
            const actual = [
                transform.translation.x.get(g.entity),
                transform.translation.y.get(g.entity),
                transform.translation.z.get(g.entity),
            ];
            actual.forEach((value, i) => {
                assert.ok(
                    Math.abs(
                        value -
                            (expected.position[i] +
                                rotated[i] +
                                (i === 0 ? scene.offset(g.world) : 0)),
                    ) < 1e-5,
                    `frame ${count} render geometry ${g.entity} axis ${i}`,
                );
            });
        }
        count++;
    }
    assert.equal(count, Math.floor((bytes.length - HEADER_BYTES) / size));
    console.log(
        `Node: ${count} frames × ${header.worlds} worlds × ${header.shape?.[2] ?? 3} poses equal the record`,
    );
} finally {
    app.dispose();
}
