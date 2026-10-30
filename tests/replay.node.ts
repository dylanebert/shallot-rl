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
const scene = new ReplayScene(header.worlds);
const app = await createApp({ defaults: false, plugins: [MeshPlugin, scene.plugin] });
try {
    for (const aspect of [16 / 9, 9 / 16]) {
        scene.resize(app.world, aspect * 900, 900);
        const camera = app.world.storage(Camera);
        assert.equal(camera.mode.get(scene.camera), CameraMode.Orthographic);
        const transform = app.world.storage(Transform);
        assert.equal(transform.translation.x.get(scene.camera), 0);
        if (header.worlds > 1) {
            assert.ok(
                scene.offset(1) - scene.offset(0) > 2 * 3.045,
                "full pole extents need a gap",
            );
        }
        assert.equal(transform.translation.y.get(scene.camera), 1);
        assert.equal(transform.rotation.w.get(scene.camera), 1);
        const halfHeight = camera.size.get(scene.camera);
        for (let w = 0; w < header.worlds; w++) {
            // Travel + cart half-width + full pole including its capsule cap.
            const extent = 1.8 + 0.2 + 1 + 0.045;
            if (w > 0) {
                const previousRight = (scene.offset(w - 1) + extent) / (halfHeight * aspect);
                const left = (scene.offset(w) - extent) / (halfHeight * aspect);
                assert.ok(previousRight < left, `world ${w}, aspect ${aspect}: separated extents`);
            }
            for (const cart of [-1.8, 1.8]) {
                // Flat in both directions (toward/away from neighbors), down, and up.
                for (const [dx, dy] of [
                    [-1, 0],
                    [1, 0],
                    [0, -1],
                    [0, 1],
                ]) {
                    for (const edge of [-0.2, 0.2]) {
                        const x = scene.offset(w) + cart + edge + dx * 1.045;
                        const y = 1 + dy * 1.045;
                        const projectedX = x / (halfHeight * aspect);
                        const projectedY =
                            (y - transform.translation.y.get(scene.camera)) / halfHeight;
                        assert.ok(Math.abs(projectedX) < 1, `world ${w}, aspect ${aspect}: pole x`);
                        assert.ok(Math.abs(projectedY) < 1, `world ${w}, aspect ${aspect}: pole y`);
                    }
                }
            }
        }
    }
    console.log("Node: orthographic full pole extents inside both aspect ratios without overlap");
    let count = 0;
    for (let offset = HEADER_BYTES; offset + size <= bytes.length; offset += size) {
        const frame = readFrame(header, bytes.subarray(offset, offset + size));
        scene.pose(app.world, frame);
        app.world.step(1 / 60);
        const transform = app.world.storage(Transform);
        for (let w = 0; w < header.worlds; w++) {
            for (let b = 0; b < 3; b++) {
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
        count++;
    }
    assert.equal(count, 605);
    console.log(`Node: ${count} frames × ${header.worlds} worlds × 3 poses equal the record`);
} finally {
    app.dispose();
}
