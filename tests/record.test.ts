import { expect, test } from "bun:test";
import {
    HEADER_BYTES,
    headerBytes,
    parseHeader,
    RECORDED_TASKS,
    type RecordedTask,
    type RecordHeader,
    readFrame,
} from "../src/record";
import { environmentStep, frameAtStep, stepsPerFrame, taskTitle } from "../web/frame-info";
import { recordFixture, taskHeader } from "./record-fixture";

const tasks = Object.keys(RECORDED_TASKS) as RecordedTask[];

/** Where each task's result row holds the command its frame was scored on, written apart from the source. */
const commandWord: Partial<Record<RecordedTask, number>> = {
    go1: 48 + 45,
    op3: 2 * 147 + 28,
    "berkeley-humanoid": 52 + 9,
};

test.each(tasks)("a %s record decodes every world's own poses, actions and result", (task) => {
    const header = taskHeader(task, 3);
    const [prefix, frame] = recordFixture(header, 1);
    expect(parseHeader(prefix)).toEqual(header);
    const [observations, actions, bodies] = RECORDED_TASKS[task].shape;
    const floats = new Float32Array(frame.buffer);
    const words = new Uint32Array(frame.buffer);
    const decoded = readFrame(header, frame);
    expect(decoded).toHaveLength(3);
    for (const [w, world] of decoded.entries()) {
        for (const [b, pose] of world.poses.entries()) {
            const at = (w * bodies + b) * header.bodyStride;
            expect(pose.position).toEqual([...floats.subarray(at, at + 3)]);
            expect(pose.rotation).toEqual([...floats.subarray(at + 4, at + 8)]);
        }
        expect(world.poses).toHaveLength(bodies);
        const action = 3 * bodies * header.bodyStride + w * actions;
        expect(world.action).toBe(floats[action]);
        if (task !== "cartpole")
            expect(world.actions).toEqual([...floats.subarray(action, action + actions)]);
        const result = 3 * (bodies * header.bodyStride + actions) + (w * header.resultBytes) / 4;
        expect(world.reward).toBe(floats[result + 2 * observations]);
        expect(world.episodeStep).toBe(words[result + 2 * observations + 3]);
        const command = commandWord[task];
        expect(world.command).toEqual(
            command === undefined
                ? undefined
                : [...floats.subarray(result + command, result + command + 3)],
        );
        // A fall and a time limit each end an episode.
        for (const flag of [1, 2]) {
            words[result + 2 * observations + flag] = 1;
            expect(readFrame(header, frame).map(({ ended }) => ended)).toEqual(
                decoded.map((_, other) => other === w),
            );
            words[result + 2 * observations + flag] = 0;
        }
    }
    expect(() => readFrame(header, frame.subarray(4))).toThrow("Incomplete frame");
});

test("a header is refused when any field would misread its frames", () => {
    const go1 = taskHeader("go1", 4);
    const ant = taskHeader("ant", 4);
    const changes: [RecordHeader, Partial<Record<keyof RecordHeader, unknown>>][] = [
        [go1, { format: "shallot-task-2" }],
        [go1, { shape: undefined }],
        [go1, { shape: [48, 12] }],
        [go1, { shape: [48, 12, 0] }],
        [go1, { shape: [48, 12.5, 14] }],
        [go1, { stepsPerFrame: 0 }],
        [go1, { stepsPerFrame: 1.5 }],
        [go1, { scale: 1.83 }],
        [ant, { scale: 0 }],
        [ant, { scale: "1" }],
        [go1, { worlds: 0 }],
        [go1, { worlds: 1.5 }],
        [go1, { hz: 50 }],
        [go1, { bodyStride: go1.bodyStride + 1 }],
        [go1, { position: go1.position + 1 }],
        [go1, { rotation: go1.rotation + 1 }],
        ...tasks.map((task): (typeof changes)[number] => {
            const header = taskHeader(task, 4);
            return [header, { resultBytes: header.resultBytes + 4 }];
        }),
    ];
    for (const [header, change] of changes)
        expect(() => parseHeader(headerBytes({ ...header, ...change } as RecordHeader))).toThrow(
            new Error("Unsupported rollout record"),
        );
    expect(parseHeader(headerBytes({ ...ant, scale: 0.585 })).scale).toBe(0.585);
});

test("the longest header fits its fixed size", () => {
    const header = { ...taskHeader("op3", 4096), scale: 1 / 3, seed: 0xffffffff, complete: false };
    const bytes = headerBytes({ ...header, policy: "deterministic", stepsPerFrame: 65536 });
    expect(bytes).toHaveLength(HEADER_BYTES);
    expect(() => headerBytes({ ...header, policy: "x".repeat(HEADER_BYTES) })).toThrow(
        "Record header too large",
    );
});

test("records made before headers carried a step count still read and place their frames", () => {
    for (const task of ["cartpole", "humanoid"] as const) {
        const { stepsPerFrame: _, ...legacy } = taskHeader(task, 4);
        expect(parseHeader(headerBytes(legacy))).toEqual(legacy);
        expect(stepsPerFrame({ ...legacy, policy: "ppo" })).toBe(2048);
        expect(stepsPerFrame({ ...legacy, policy: "deterministic" })).toBe(1);
    }
    expect(stepsPerFrame(taskHeader("go1", 4, "ppo", 8192))).toBe(8192);
    expect(stepsPerFrame(taskHeader("cartpole", 1, "deterministic"))).toBe(1);
});

test("timeline steps and frames round-trip, clamped to the record", () => {
    for (const steps of [1, 2048, 8192])
        for (let i = 0; i < 50; i++) expect(frameAtStep((i + 1) * steps, 50, steps)).toBe(i);
    expect(environmentStep(3)).toBe(4 * 2048);
    expect([0, 1e9].map((step) => frameAtStep(step, 50))).toEqual([0, 49]);
    expect(frameAtStep(100, 0)).toBe(0);
});

test("the page's name follows the recorded task", () => {
    expect(tasks.map((task) => taskTitle(taskHeader(task, 1)))).toEqual(
        [
            "Cartpole",
            "HumanoidWalk",
            "Go1JoystickFlatTerrain",
            "Op3Joystick",
            "Ant",
            "Berkeley Humanoid",
        ].map((name) => `${name} · Shallot`),
    );
});
