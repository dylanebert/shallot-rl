import { expect, test } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import {
    antModel,
    BODY_LAYOUT as B,
    berkeleyModel,
    go1Model,
    rotate,
} from "@dylanebert/shallot-gpu-physics/rows";

type V = [number, number, number];
const sub = (a: V, b: V) => a.map((x, i) => x - b[i]) as V;
const cross = ([x, y, z]: V, [a, b, c]: V): V => [y * c - z * b, z * a - x * c, x * b - y * a];

// The links of a sampled start share the joint that holds them: both move it alike.
const cases = {
    Ant: {
        load: async () => (await import("../src/ant-task")).CudaAntTask,
        links: antModel(1).bodies,
        joints: antModel(1).joints.map(({ a, b }) => [a, b]),
    },
    Berkeley: {
        load: async () => (await import("../src/berkeley-task")).CudaBerkeleyTask,
        links: berkeleyModel(),
        joints: berkeleyModel().flatMap((_, i) => (i ? [[1, i + 1]] : [])),
    },
    Go1: {
        load: async () => (await import("../src/go1-task")).CudaGo1Task,
        links: go1Model(),
        joints: go1Model().flatMap((_, i) => (i ? [[1, i + 1]] : [])),
    },
};

for (const [name, { load, links, joints }] of Object.entries(cases))
    test.skipIf(!cudaAvailable())(
        `CUDA ${name} starts with every link moving as its joint does`,
        async () => {
            const worlds = 32;
            const task = new (await load())(worlds);
            try {
                task.reset(5);
                const rows = task.readBodies();
                let worst = 0;
                let fastest = 0;
                for (let w = 0; w < worlds; w++) {
                    const lane = (body: number, offset: number, n = 3) => {
                        const at = (w * (links.length + 1) + body) * B.stride + offset;
                        return Array.from(rows.subarray(at, at + n));
                    };
                    const at = (body: number, point: V) => {
                        const arm = sub(point, lane(body, B.position) as V);
                        const swing = cross(lane(body, B.angularVelocity) as V, arm);
                        return lane(body, B.linearVelocity).map((x, i) => x + swing[i]);
                    };
                    for (const [a, b] of joints) {
                        const center = rotate(
                            lane(b, B.rotation, 4) as [number, number, number, number],
                            links[b - 1].center as V,
                        );
                        const origin = sub(lane(b, B.position) as V, center as V);
                        const [parent, child] = [at(a, origin), at(b, origin)];
                        parent.forEach((x, i) => {
                            worst = Math.max(worst, Math.abs(x - child[i]));
                            fastest = Math.max(fastest, Math.abs(x));
                        });
                    }
                }
                expect(fastest).toBeGreaterThan(0.1);
                expect(worst).toBeLessThan(1e-5);
            } finally {
                task.dispose();
            }
        },
    );
