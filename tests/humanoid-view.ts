// Static browser fixture for the tile pixel test; no training or physics.
import { runApp, Transform } from "@dylanebert/shallot";
import { humanoidModel } from "@dylanebert/shallot-gpu-physics";
import type { RecordedWorld } from "../src/record";
import { ReplayScene } from "../src/replay";

const scene = new ReplayScene(2, true);
const app = await runApp({ plugins: [scene.plugin] });
const model = humanoidModel();
const frame: RecordedWorld[] = [0, 1].map(() => ({
    poses: model.bodies.map((b) => {
        const [x, y, z, q] = b.rotation,
            [a, c, d] = b.center;
        const t = [2 * (y * d - z * c), 2 * (z * a - x * d), 2 * (x * c - y * a)];
        return {
            position: [
                b.position[0] + a + q * t[0] + y * t[2] - z * t[1],
                b.position[1] + c + q * t[1] + z * t[0] - x * t[2],
                b.position[2] + d + q * t[2] + x * t[1] - y * t[0],
            ],
            rotation: [...b.rotation],
        };
    }),
    action: 0,
    reward: 0,
    episodeStep: 1,
    ended: false,
}));
// A distinct pose makes another world's geometry detectable even when COMs coincide.
frame[0].poses[6].position[1] += 0.5;
scene.resize(app.world, 800, 400);
scene.pose(app.world, frame);
Object.assign(window, {
    viewTest: {
        stretch() {
            const g = scene.geometry.find((g) => g.world === 0 && g.body === 1)!;
            app.world.storage(Transform).scale.set(g.entity, 100, 1, 1);
        },
        overlap() {
            for (let b = 1; b < frame[0].poses.length; b++) frame[0].poses[b].position[0] += 20;
            scene.pose(app.world, frame);
        },
    },
});
