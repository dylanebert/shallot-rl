import type { PPOShape } from "@dylanebert/shallot-rl";
import type { ActorArguments } from "../src";
import type { InitialState } from "../src/native";

/** Feed host fixtures to the real CUDA actor; return packed rows in referenceAction order. */
export async function inferFixture(
    shape: PPOShape,
    initial: InitialState,
    input: Float32Array,
    noise?: Float32Array,
) {
    const { native } = await import("../src/native");
    const a = shape.actions,
        worlds = input.length / shape.observations;
    const buffers: bigint[] = [];
    const buffer = (size: number, data?: Float32Array) => {
        const pointer = native.actorTestBuffer(size);
        buffers.push(pointer);
        if (data) native.actorTestBuffer(size, pointer, data);
        return pointer;
    };
    const handle = native.create(shape, initial);
    try {
        const args: ActorArguments = {
            worlds,
            observations: buffer(input.length, input),
            observationStride: shape.observations,
            observationOffset: 0,
            actions: buffer(worlds * a),
            output: buffer(worlds * (3 * a + 1)),
            outputStride: 3 * a + 1,
            rawOffset: 0,
            logProbabilityOffset: a,
            meanOffset: a + 1,
            logitOffset: 2 * a + 1,
            deterministic: !noise,
            seed: 0,
            counter: 0,
            step: 0,
        };
        native.act(handle, args, undefined, noise && buffer(noise.length, noise));
        const actions = native.actorTestBuffer(worlds * a, args.actions);
        const rest = native.actorTestBuffer(worlds * args.outputStride, args.output);
        return Array.from({ length: worlds }, (_, i) => [
            ...actions.subarray(i * a, (i + 1) * a),
            ...rest.subarray(i * args.outputStride, (i + 1) * args.outputStride),
        ]);
    } finally {
        for (const pointer of buffers) native.actorTestBuffer(0, pointer);
        native.destroy(handle);
    }
}
