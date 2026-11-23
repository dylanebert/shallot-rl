import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import {
    createApp,
    Materials,
    Meshes,
    type MeshHandle,
    MeshInstance,
    MeshMaterial,
    MeshPlugin,
    Transform,
} from "@dylanebert/shallot";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { go1Model, rotate } from "@dylanebert/shallot-gpu-physics/rows";
import { replayDressing } from "@dylanebert/shallot-rl";
import { ReplayScene } from "../src/replay";

const cast = [
    ["go1", 1],
    ["op3", 1.83],
    ["berkeley", 1],
    ["ant", 0.585],
] as const;

await setupGlobals();

async function dressingFrame(body: (typeof cast)[number][0], scale: number) {
    const scene = new ReplayScene(
        1,
        false,
        body === "go1",
        body === "op3",
        body === "ant",
        body === "berkeley",
        scale,
    );
    const app = await createApp({ defaults: false, plugins: [MeshPlugin] });
    const { world } = app;
    try {
        const meshes = world.resource(Meshes);
        // Record source bytes before the mesh registry packs them for the GPU.
        const digests = new Map<MeshHandle, string>();
        const add = meshes.add.bind(meshes);
        meshes.add = (mesh) => {
            if ("indexBase" in mesh) return add(mesh);
            const handle = add(mesh);
            digests.set(
                handle,
                createHash("sha256").update(mesh.vertices).update(mesh.indices).digest("hex"),
            );
            return handle;
        };
        await scene.plugin.initialize?.(world);
        meshes.add = add;
        scene.pose(world, [
            {
                poses: scene.entities[0].map((_, i) => ({
                    position: [i / 16, 1 + i / 32, -i / 64],
                    rotation: [0.5, 0.5, 0.5, 0.5],
                })),
                action: 0,
                reward: 0,
                episodeStep: 1,
                ended: false,
            },
        ]);
        const t = world.storage(Transform);
        const materials = world.resource(Materials);
        return scene.geometry.map(({ entity, body }) => {
            const handle = world.storage(MeshInstance).mesh.get(entity) as MeshHandle;
            const material = materials.get(world.storage(MeshMaterial).material.get(entity))!;
            return {
                body,
                mesh: digests.get(handle) ?? meshes.get(handle)!.name,
                translation: [
                    t.translation.x.get(entity),
                    t.translation.y.get(entity),
                    t.translation.z.get(entity),
                ],
                rotation: [
                    t.rotation.x.get(entity),
                    t.rotation.y.get(entity),
                    t.rotation.z.get(entity),
                    t.rotation.w.get(entity),
                ],
                scale: [t.scale.x.get(entity), t.scale.y.get(entity), t.scale.z.get(entity)],
                color: [...material.baseColor],
            };
        });
    } finally {
        app.dispose();
    }
}

test("Go1 has exactly one dark cylinder centered on each hinge and aligned to its axis", () => {
    const scale = 1.5;
    const { parts } = replayDressing("go1", scale);
    const rings = parts.filter((part) => part.dark && part.form === "cylinder");
    expect(rings).toHaveLength(12);
    for (const [i, { center, hinge, foot }] of go1Model().entries()) {
        if (!hinge) continue;
        const matches = rings.filter((part) => part.body === i + 1);
        expect(matches).toHaveLength(1);
        const [ring] = matches;
        expect(ring.size).toEqual([0.046 * scale, (foot ? 0.031 : 0.02) * scale]);
        const axis = rotate(ring.rotation, [0, 1, 0]);
        for (const j of [0, 1, 2] as const) {
            expect(ring.offset[j]).toBeCloseTo(-center[j] * scale, 12);
            expect(axis[j]).toBeCloseTo(hinge.axis[j], 12);
        }
    }
});

test("Go1's body and leg shapes take the body color", () => {
    const { parts } = replayDressing("go1");
    expect(parts.filter((part) => part.form !== "cylinder" && part.dark)).toEqual([]);
});

for (const [body, scale] of cast) {
    test(`${body} replay dressing matches the fixed-frame golden`, async () => {
        const actual = await dressingFrame(body, scale);
        expect(actual).toEqual(
            await Bun.file(`${import.meta.dir}/fixtures/replay-${body}.json`).json(),
        );
    });
    test(`${body} exports only boxes, capsules or cylinders`, () => {
        for (const part of replayDressing(body, scale).parts)
            expect(["box", "capsule", "cylinder"]).toContain(part.form);
    });
}
