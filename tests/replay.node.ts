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
        assert.equal(transform.translation.y.get(scene.camera), 1.5);
        assert.equal(transform.rotation.w.get(scene.camera), 1);
        const halfHeight = camera.size.get(scene.camera);
        for (let w = 0; w < header.worlds; w++) {
            // Full rail, cart at either travel limit, and upright capsule tip.
            for (const x of [-2.02, 2.02]) {
                for (const y of [0.9, 2.045]) {
                    const projectedX = (scene.offset(w) + x) / (halfHeight * aspect);
                    const projectedY = (y - transform.translation.y.get(scene.camera)) / halfHeight;
                    assert.ok(Math.abs(projectedX) < 1, `world ${w}, aspect ${aspect}: rail x`);
                    assert.ok(Math.abs(projectedY) < 1, `world ${w}, aspect ${aspect}: pole y`);
                }
            }
        }
    }
    console.log("Node: orthographic rail and upright pole projections inside both aspect ratios");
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
