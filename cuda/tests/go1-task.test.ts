import { expect, test } from "bun:test";
import { cudaAvailable } from "@dylanebert/shallot-gpu-physics/cuda";
import { BODY_LAYOUT } from "@dylanebert/shallot-gpu-physics/rows";
import { GO1_RESULT_LAYOUT as R } from "@dylanebert/shallot-rl";
import { registerGo1Tests } from "@dylanebert/shallot-rl/testing/go1";
import { JoystickReference } from "../../tests/go1-reference";
import { CudaGo1Task } from "../src/go1-task";
import { cuda } from "./go1-task-backend";

if (cudaAvailable()) registerGo1Tests("cuda", cuda);
else test.skip("cuda Go1 task (requires linux-x64 and /dev/nvidia0)", () => {});

// The accelerometer is 60 times a difference of velocities, so it magnifies what float32 drops
// from a fast torso. No schedule here moves one faster than 4 m/s.
test.skipIf(!cudaAvailable())("Go1's accelerometer stays within 1e-5 at 30 m/s", () => {
    const task = new CudaGo1Task(1);
    try {
        task.reset(3);
        const reference = new JoystickReference(3, 0);
        reference.reset();
        const action = new Float32Array(12);
        let before = task.readBodies();
        for (let step = 0; step < 8; step++) {
            task.step(
                () => {
                    const after = task.readBodies();
                    const expected = reference.step(before, after, [...action]).value;
                    const actual = task.readResult().subarray(R.finalValueObservation);
                    for (let i = 51; i < 54; i++)
                        expect(Math.abs(actual[i] - expected[i]), `step ${step}`).toBeLessThan(
                            1e-5,
                        );
                    before = after;
                },
                (mark) => {
                    if (mark !== 2) return;
                    const lane = BODY_LAYOUT.stride + BODY_LAYOUT.linearVelocity;
                    task.physics.writeBodies(
                        lane,
                        Float32Array.of(30 + 0.0137 * step, 0.3 * step, -17 - 0.0071 * step),
                    );
                },
            );
        }
    } finally {
        task.dispose();
    }
});
