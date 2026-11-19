import { BODY_LAYOUT, CartpoleBatch } from "@dylanebert/shallot-gpu-physics";
import tgpu from "typegpu";
import * as d from "typegpu/data";
import * as std from "typegpu/std";
import { CARTPOLE_RANDOM, CARTPOLE_TASK } from "./cartpole-task";
import { gaussianTolerance } from "./math";

export interface BoxSpace {
    readonly shape: readonly number[];
    readonly low: number;
    readonly high: number;
    readonly dtype: "float32";
}

const {
    reset,
    action: actionSpec,
    episodeLength,
    observation,
    reward,
    termination,
} = CARTPOLE_TASK;
const positionWidth = 2 * reset.positionRange;
const angleWidth = 2 * reset.angleRange;
const phaseWidth = 2 * Math.PI;
const controlNormalization = reward.controlBaseline + 1;

// Packed, world-major result rows. finalObservation is the pre-reset observation;
// observation is the next policy input (same-step autoreset).
const Result = d.struct({
    observation: d.arrayOf(d.f32, observation.size),
    finalObservation: d.arrayOf(d.f32, observation.size),
    reward: d.f32,
    terminated: d.u32,
    truncated: d.u32,
    steps: d.u32,
    random: d.u32,
});
const layout = tgpu.bindGroupLayout({
    bodies: { storage: d.arrayOf(d.f32), access: "readonly" },
    actions: { storage: d.arrayOf(d.f32), access: "readonly" },
    results: { storage: d.arrayOf(Result), access: "mutable" },
    forces: { storage: d.arrayOf(d.f32), access: "mutable" },
    states: { storage: d.arrayOf(d.vec4f), access: "mutable" },
    mask: { storage: d.arrayOf(d.u32), access: "mutable" },
    params: { uniform: d.vec2u },
});
const hash = tgpu.fn(
    [d.u32],
    d.u32,
)((input) => {
    "use gpu";
    let x = input;
    x = (x ^ (x >>> 16)) * d.u32(CARTPOLE_RANDOM.hashA);
    x = (x ^ (x >>> 15)) * d.u32(CARTPOLE_RANDOM.hashB);
    return x ^ (x >>> 16);
});
const uniform = tgpu.fn(
    [d.u32],
    d.f32,
)((state) => {
    "use gpu";
    // Strictly inside (0,1), including after f32 rounding, for Box-Muller.
    return (
        (d.f32(hash(state) >>> CARTPOLE_RANDOM.uniformShift) + 0.5) / CARTPOLE_RANDOM.uniformScale
    );
});
const randomize = tgpu.fn([d.u32])((w) => {
    "use gpu";
    let state = layout.$.results[w].random;
    state += d.u32(CARTPOLE_RANDOM.increment);
    const x = positionWidth * uniform(state) - reset.positionRange;
    state += d.u32(CARTPOLE_RANDOM.increment);
    const angle = angleWidth * uniform(state) - reset.angleRange;
    state += d.u32(CARTPOLE_RANDOM.increment);
    const radius = reset.velocityStddev * std.sqrt(-2 * std.log(uniform(state)));
    state += d.u32(CARTPOLE_RANDOM.increment);
    const phase = phaseWidth * uniform(state);
    layout.$.states[w] = d.vec4f(x, angle, radius * std.cos(phase), radius * std.sin(phase));
    layout.$.results[w].random = state;
    layout.$.results[w].steps = 0;
    layout.$.mask[w] = 1;
});
const stride = BODY_LAYOUT.stride;
const position = BODY_LAYOUT.position;
const rotation = BODY_LAYOUT.rotation;
const linear = BODY_LAYOUT.linearVelocity;
const angular = BODY_LAYOUT.angularVelocity;
const observe = tgpu.fn([d.u32])((w) => {
    "use gpu";
    const cart = (w * 3 + 1) * stride;
    const pole = cart + stride;
    const qx = layout.$.bodies[pole + rotation];
    const qy = layout.$.bodies[pole + rotation + 1];
    const qz = layout.$.bodies[pole + rotation + 2];
    const qw = layout.$.bodies[pole + rotation + 3];
    layout.$.results[w].observation[observation.position] = layout.$.bodies[cart + position];
    layout.$.results[w].observation[observation.cosine] = 1 - 2 * (qx * qx + qz * qz);
    // MuJoCo's xz matrix entry after mapping z-up into the port's y-up frame.
    layout.$.results[w].observation[observation.sine] = 2 * (qx * qy - qz * qw);
    layout.$.results[w].observation[observation.velocity] = layout.$.bodies[cart + linear];
    layout.$.results[w].observation[observation.hingeVelocity] =
        layout.$.bodies[pole + angular + 2] - layout.$.bodies[cart + angular + 2];
});
const start = tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(
    ({ id }) => {
        "use gpu";
        const w = id.x;
        if (w >= layout.$.params.y) return;
        layout.$.results[w].random = hash(layout.$.params.x ^ hash(w + 1));
        layout.$.results[w].reward = 0;
        layout.$.results[w].terminated = 0;
        layout.$.results[w].truncated = 0;
        for (let i = d.u32(0); i < observation.size; i++)
            layout.$.results[w].finalObservation[i] = 0;
        randomize(w);
    },
);
const force = tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(
    ({ id }) => {
        "use gpu";
        if (id.x >= layout.$.params.y) return;
        layout.$.forces[id.x] =
            actionSpec.forceScale *
            std.clamp(layout.$.actions[id.x], actionSpec.low, actionSpec.high);
    },
);
const evaluate = tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(
    ({ id }) => {
        "use gpu";
        const w = id.x;
        if (w >= layout.$.params.y) return;
        observe(w);
        let finite = true;
        for (let b = d.u32(1); b <= 2; b++) {
            const base = (w * 3 + b) * stride;
            for (let i = d.u32(0); i < 4; i++) {
                finite =
                    finite &&
                    (std.bitcastF32toU32(layout.$.bodies[base + rotation + i]) &
                        termination.nonfiniteExponent) !==
                        termination.nonfiniteExponent;
                if (i < 3) {
                    finite =
                        finite &&
                        (std.bitcastF32toU32(layout.$.bodies[base + position + i]) &
                            termination.nonfiniteExponent) !==
                            termination.nonfiniteExponent;
                    finite =
                        finite &&
                        (std.bitcastF32toU32(layout.$.bodies[base + linear + i]) &
                            termination.nonfiniteExponent) !==
                            termination.nonfiniteExponent;
                    finite =
                        finite &&
                        (std.bitcastF32toU32(layout.$.bodies[base + angular + i]) &
                            termination.nonfiniteExponent) !==
                            termination.nonfiniteExponent;
                }
            }
        }
        for (let i = d.u32(0); i < observation.size; i++)
            layout.$.results[w].finalObservation[i] = layout.$.results[w].observation[i];
        const x = layout.$.results[w].observation[observation.position];
        const cosine = layout.$.results[w].observation[observation.cosine];
        const omega = layout.$.results[w].observation[observation.hingeVelocity];
        const action = layout.$.actions[w];
        // Playground tolerance: Gaussian with value_at_margin=0.1; quadratic control.
        const centered = (1 + gaussianTolerance(x / reward.positionMargin)) / 2;
        const smallControl =
            (reward.controlBaseline + std.max(0, 1 - action * action)) / controlNormalization;
        const smallVelocity = (1 + gaussianTolerance(omega / reward.velocityMargin)) / 2;
        layout.$.results[w].reward = std.select(
            0,
            ((cosine + 1) / 2) * centered * smallControl * smallVelocity,
            finite,
        );
        layout.$.results[w].steps += 1;
        layout.$.results[w].terminated = d.u32(!finite);
        layout.$.results[w].truncated = d.u32(layout.$.results[w].steps >= episodeLength);
        layout.$.mask[w] = 0;
        if (!finite || layout.$.results[w].steps >= episodeLength) randomize(w);
    },
);
const afterReset = tgpu.computeFn({
    workgroupSize: [64],
    in: { id: d.builtin.globalInvocationId },
})(({ id }) => {
    "use gpu";
    if (id.x >= layout.$.params.y) return;
    if (layout.$.mask[id.x] !== 0) observe(id.x);
});

/** Device-resident vector environment, same-step autoreset. No method reads back. */
export class CartpoleBalance {
    readonly physics: CartpoleBatch;
    readonly singleActionSpace: BoxSpace = {
        shape: [actionSpec.size],
        low: actionSpec.low,
        high: actionSpec.high,
        dtype: "float32",
    };
    readonly singleObservationSpace: BoxSpace = {
        shape: [observation.size],
        low: -Infinity,
        high: Infinity,
        dtype: "float32",
    };
    readonly actionSpace: BoxSpace;
    readonly observationSpace: BoxSpace;
    readonly actions: GPUBuffer;
    /** Storage result schema, usable by a device learner without layout duplication. */
    readonly resultSchema = Result;
    readonly results: GPUBuffer;
    private readonly root;
    private readonly params;
    private readonly group: GPUBindGroup;
    private readonly pipelines: GPUComputePipeline[];

    constructor(
        readonly device: GPUDevice,
        readonly numEnvs: number,
    ) {
        this.physics = new CartpoleBatch(device, numEnvs);
        this.root = tgpu.initFromDevice({ device });
        this.actionSpace = { ...this.singleActionSpace, shape: [numEnvs, actionSpec.size] };
        this.observationSpace = {
            ...this.singleObservationSpace,
            shape: [numEnvs, observation.size],
        };
        const storage = (size: number) =>
            device.createBuffer({
                size,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            });
        this.actions = storage(numEnvs * 4);
        this.results = storage(numEnvs * d.sizeOf(Result));
        this.params = this.root.createBuffer(d.vec2u).$usage("uniform");
        this.group = this.root.unwrap(
            this.root.createBindGroup(layout, {
                bodies: this.root
                    .createBuffer(
                        d.arrayOf(d.f32, this.physics.bodies.size / 4),
                        this.physics.bodies,
                    )
                    .$usage("storage"),
                actions: this.root
                    .createBuffer(d.arrayOf(d.f32, numEnvs), this.actions)
                    .$usage("storage"),
                results: this.root
                    .createBuffer(d.arrayOf(Result, numEnvs), this.results)
                    .$usage("storage"),
                forces: this.root
                    .createBuffer(d.arrayOf(d.f32, numEnvs), this.physics.forces)
                    .$usage("storage"),
                states: this.root
                    .createBuffer(d.arrayOf(d.vec4f, numEnvs), this.physics.resetStates)
                    .$usage("storage"),
                mask: this.root
                    .createBuffer(d.arrayOf(d.u32, numEnvs), this.physics.resetMask)
                    .$usage("storage"),
                params: this.params,
            }),
        );
        this.pipelines = [start, force, evaluate, afterReset].map((compute) =>
            this.root.unwrap(this.root.createComputePipeline({ compute })),
        );
        this.reset();
    }

    private dispatch(
        encoder: GPUCommandEncoder,
        pipeline: number,
        timestampWrites?: GPUComputePassTimestampWrites,
    ): void {
        const pass = encoder.beginComputePass({ timestampWrites });
        pass.setPipeline(this.pipelines[pipeline]);
        pass.setBindGroup(0, this.group);
        pass.dispatchWorkgroups(Math.ceil(this.numEnvs / 64));
        pass.end();
    }

    /** Seed is a u32; resetting with the same seed reproduces all worlds on this device. */
    reset(seed = 0): GPUBuffer {
        if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)
            throw new Error("seed must be a u32");
        this.params.write(d.vec2u(seed, this.numEnvs));
        const encoder = this.device.createCommandEncoder();
        this.dispatch(encoder, 0);
        this.physics.encodeReset(encoder);
        this.dispatch(encoder, 3);
        this.device.queue.submit([encoder.finish()]);
        return this.results;
    }

    /** Encode actions -> physics -> results -> finished-world reset, without submission. */
    encode(
        encoder: GPUCommandEncoder,
        timestamps?: (stage: string) => GPUComputePassTimestampWrites,
    ): void {
        this.dispatch(encoder, 1, timestamps?.("force"));
        this.physics.encode(encoder, timestamps);
        this.dispatch(encoder, 2, timestamps?.("evaluate"));
        // The upstream reset has no timestamp hook. Empty passes bracket it only
        // when profiling; this span includes their overhead, not just reset work.
        const reset = timestamps?.("resetSpan");
        if (reset)
            encoder
                .beginComputePass({
                    timestampWrites: {
                        querySet: reset.querySet,
                        beginningOfPassWriteIndex: reset.beginningOfPassWriteIndex,
                    },
                })
                .end();
        this.physics.encodeReset(encoder);
        if (reset)
            encoder
                .beginComputePass({
                    timestampWrites: {
                        querySet: reset.querySet,
                        endOfPassWriteIndex: reset.endOfPassWriteIndex,
                    },
                })
                .end();
        this.dispatch(encoder, 3, timestamps?.("afterReset"));
    }

    /** Caller writes one action per world into actions before calling step. */
    step(): GPUBuffer {
        const encoder = this.device.createCommandEncoder();
        this.encode(encoder);
        this.device.queue.submit([encoder.finish()]);
        return this.results;
    }

    dispose(): void {
        this.physics.dispose();
        this.actions.destroy();
        this.results.destroy();
        this.params.destroy();
    }
}
