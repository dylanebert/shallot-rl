import { BODY_LAYOUT, CartpoleBatch } from "@dylanebert/shallot-gpu-physics";
import tgpu from "typegpu";
import * as d from "typegpu/data";
import * as std from "typegpu/std";

export interface BoxSpace {
    readonly shape: readonly number[];
    readonly low: number;
    readonly high: number;
    readonly dtype: "float32";
}

// Packed, world-major result rows. finalObservation is the pre-reset observation;
// observation is the next policy input (same-step autoreset).
const Result = d.struct({
    observation: d.arrayOf(d.f32, 5),
    finalObservation: d.arrayOf(d.f32, 5),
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
    x = (x ^ (x >>> 16)) * d.u32(0x7feb352d);
    x = (x ^ (x >>> 15)) * d.u32(0x846ca68b);
    return x ^ (x >>> 16);
});
const uniform = tgpu.fn(
    [d.u32],
    d.f32,
)((state) => {
    "use gpu";
    // Strictly inside (0,1), including after f32 rounding, for Box-Muller.
    return (d.f32(hash(state) >>> 9) + 0.5) / 8388608;
});
const randomize = tgpu.fn([d.u32])((w) => {
    "use gpu";
    let state = layout.$.results[w].random;
    state += d.u32(0x9e3779b9);
    const x = 0.2 * uniform(state) - 0.1;
    state += d.u32(0x9e3779b9);
    const angle = 0.068 * uniform(state) - 0.034;
    state += d.u32(0x9e3779b9);
    const radius = 0.01 * std.sqrt(-2 * std.log(uniform(state)));
    state += d.u32(0x9e3779b9);
    const phase = 6.283185307179586 * uniform(state);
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
    layout.$.results[w].observation[0] = layout.$.bodies[cart + position];
    layout.$.results[w].observation[1] = 1 - 2 * (qx * qx + qz * qz);
    // MuJoCo's xz matrix entry after mapping z-up into the port's y-up frame.
    layout.$.results[w].observation[2] = 2 * (qx * qy - qz * qw);
    layout.$.results[w].observation[3] = layout.$.bodies[cart + linear];
    layout.$.results[w].observation[4] =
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
        for (let i = d.u32(0); i < 5; i++) layout.$.results[w].finalObservation[i] = 0;
        randomize(w);
    },
);
const force = tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(
    ({ id }) => {
        "use gpu";
        if (id.x >= layout.$.params.y) return;
        layout.$.forces[id.x] = 10 * std.clamp(layout.$.actions[id.x], -1, 1);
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
                    (std.bitcastF32toU32(layout.$.bodies[base + rotation + i]) & 0x7f800000) !==
                        0x7f800000;
                if (i < 3) {
                    finite =
                        finite &&
                        (std.bitcastF32toU32(layout.$.bodies[base + position + i]) & 0x7f800000) !==
                            0x7f800000;
                    finite =
                        finite &&
                        (std.bitcastF32toU32(layout.$.bodies[base + linear + i]) & 0x7f800000) !==
                            0x7f800000;
                    finite =
                        finite &&
                        (std.bitcastF32toU32(layout.$.bodies[base + angular + i]) & 0x7f800000) !==
                            0x7f800000;
                }
            }
        }
        for (let i = d.u32(0); i < 5; i++)
            layout.$.results[w].finalObservation[i] = layout.$.results[w].observation[i];
        const x = layout.$.results[w].observation[0];
        const cosine = layout.$.results[w].observation[1];
        const omega = layout.$.results[w].observation[4];
        const action = layout.$.actions[w];
        // Playground tolerance: Gaussian with value_at_margin=0.1; quadratic control.
        const centered = (1 + std.exp(-0.5 * (x / 2) * (x / 2) * 4.605170185988092)) / 2;
        const smallControl = (4 + std.max(0, 1 - action * action)) / 5;
        const smallVelocity =
            (1 + std.exp(-0.5 * (omega / 5) * (omega / 5) * 4.605170185988092)) / 2;
        layout.$.results[w].reward = std.select(
            0,
            ((cosine + 1) / 2) * centered * smallControl * smallVelocity,
            finite,
        );
        layout.$.results[w].steps += 1;
        layout.$.results[w].terminated = d.u32(!finite);
        layout.$.results[w].truncated = d.u32(layout.$.results[w].steps >= 600);
        layout.$.mask[w] = 0;
        if (!finite || layout.$.results[w].steps >= 600) randomize(w);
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
    readonly singleActionSpace: BoxSpace = { shape: [1], low: -1, high: 1, dtype: "float32" };
    readonly singleObservationSpace: BoxSpace = {
        shape: [5],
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
        this.actionSpace = { ...this.singleActionSpace, shape: [numEnvs, 1] };
        this.observationSpace = { ...this.singleObservationSpace, shape: [numEnvs, 5] };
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
