import { expect, test } from "bun:test";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import tgpu from "typegpu";
import * as d from "typegpu/data";
import * as std from "typegpu/std";
import {
    gaussianTolerance,
    saturatedTanh,
    sigmoid,
    sigmoid4,
    softplus,
    swish,
    swish4,
    swishDerivative,
    swishDerivative4,
    swishProduct,
    tanhLogJacobian,
} from "../src/math";

const io = tgpu.bindGroupLayout({
    input: { storage: d.arrayOf(d.f32), access: "readonly" },
    output: { storage: d.arrayOf(d.f32), access: "mutable" },
});
const f32Max = Math.fround(3.4028234663852886e38);
// log(F32_MAX) rounds upward; its predecessor is the last valid f32 exponent.
const maxExpArgument = Math.fround(Math.log(f32Max)) - 2 ** -17;
const extremes = [
    -f32Max,
    -1e30,
    -1000,
    -200,
    -111,
    -90,
    -45,
    -20,
    -10,
    -1,
    -1e-8,
    0,
    1e-8,
    1,
    10,
    20,
    45,
    90,
    111,
    200,
    1000,
    1e30,
    f32Max,
    0,
];
const sigmoidExtremes = [...extremes, -Infinity, Infinity, 0, 0];
const swishExtremes = [...extremes, -Infinity, 0, 0, 0];
const derivativeExtremes = [...extremes, -Infinity, Infinity, 0, 0];
const logistic = (x: number) => 1 / (1 + Math.exp(-x));
const plus = (x: number) => Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)));
const derivative = (x: number) => {
    if (x === -Infinity) return 0;
    if (x === Infinity) return 1;
    const s = logistic(x);
    return s + x * s * (1 - s);
};
const exp = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return std.exp(x);
});
const log = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return std.log(x);
});
const decay1 = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return std.pow(0.9, x);
});
const decay2 = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return std.pow(0.999, x);
});
const scaleLog = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return std.log(softplus(x) + 0.001);
});
const gaussianRadius = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return std.sqrt(-2 * std.log(x));
});

for (const [name, fn, inputs, reference, packed = false] of [
    ["tanh", saturatedTanh, [...extremes, -Infinity, Infinity], Math.tanh],
    ["sigmoid", sigmoid, sigmoidExtremes, logistic],
    ["sigmoid packed", sigmoid4, sigmoidExtremes, logistic, true],
    ["swish", swish, swishExtremes, (x: number) => (x === -Infinity ? 0 : x * logistic(x))],
    [
        "swish inference product",
        swishProduct,
        swishExtremes,
        (x: number) => (x === -Infinity ? 0 : x * logistic(x)),
    ],
    [
        "swish packed",
        swish4,
        swishExtremes,
        (x: number) => (x === -Infinity ? 0 : x * logistic(x)),
        true,
    ],
    ["swish derivative", swishDerivative, derivativeExtremes, derivative],
    ["swish derivative packed", swishDerivative4, derivativeExtremes, derivative, true],
    ["softplus", softplus, extremes, plus],
    ["log scale", scaleLog, extremes, (x: number) => Math.log(plus(x) + 0.001)],
    // Larger Jacobians are genuinely outside float32's representable range.
    [
        "tanh log Jacobian",
        tanhLogJacobian,
        [
            -f32Max / 2,
            -f32Max / 4,
            -1e30,
            -1000,
            -111,
            -10,
            -1,
            0,
            1,
            10,
            111,
            1000,
            1e30,
            f32Max / 4,
            f32Max / 2,
        ],
        (x: number) => 2 * (Math.LN2 - x - plus(-2 * x)),
    ],
    [
        "Gaussian tolerance",
        gaussianTolerance,
        [...extremes, -Infinity, Infinity],
        (x: number) => Math.exp(-0.5 * x * x * 4.605170185988092),
    ],
    // exp above log(F32_MAX) is truly unrepresentable; do not clip PPO ratios.
    [
        "exp representable domain",
        exp,
        [-f32Max, -1e30, -1000, -104, -90, -10, -1, 0, 1, 10, 80, 88, maxExpArgument],
        Math.exp,
    ],
    ["log positive domain", log, [2 ** -126, 2 ** -25, 0.001, 0.5, 1, 2, 1e30, f32Max], Math.log],
    [
        "Gaussian radius",
        gaussianRadius,
        [2 ** -25, 2 ** -24, 0.001, 0.5, 1],
        (x: number) => Math.sqrt(-2 * Math.log(x)),
    ],
    [
        "Adam decay .9",
        decay1,
        [1, 2, 10, 100, 1000, 45057, 46080, 2 ** 32],
        (x: number) => Math.pow(Math.fround(0.9), x),
    ],
    [
        "Adam decay .999",
        decay2,
        [1, 2, 10, 100, 1000, 45057, 46080, 2 ** 32],
        (x: number) => Math.pow(Math.fround(0.999), x),
    ],
] as const) {
    test(`device extremes: ${name}`, async () => {
        await setupGlobals();
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter || adapter.info.device === "null-backend")
            throw new Error("Real GPU required");
        const device = await adapter.requestDevice();
        device.addEventListener("uncapturederror", (e) => {
            throw new Error(e.error.message);
        });
        const root = tgpu.initFromDevice({ device });
        const data = new Float32Array(inputs);
        const input = root.createBuffer(d.arrayOf(d.f32, data.length), data).$usage("storage");
        const output = root.createBuffer(d.arrayOf(d.f32, data.length)).$usage("storage");
        const read = device.createBuffer({
            size: data.byteLength,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        try {
            const body = packed
                ? `let base=id.x*4u;if(base>=${data.length}u){return;}let value=fun(vec4f(io.input[base],io.input[base+1u],io.input[base+2u],io.input[base+3u]));io.output[base]=value.x;io.output[base+1u]=value.y;io.output[base+2u]=value.z;io.output[base+3u]=value.w;`
                : `if(id.x<${data.length}u){io.output[id.x]=fun(io.input[id.x]);}`;
            const compute = tgpu
                .computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(
                    `{${body}}`,
                )
                .$uses({ io: io.$, fun: fn });
            const group = root.createBindGroup(io, { input, output });
            const e = device.createCommandEncoder();
            root.createComputePipeline({ compute }).with(io, group).with(e).dispatchWorkgroups(1);
            e.copyBufferToBuffer(root.unwrap(output), 0, read, 0, data.byteLength);
            device.queue.submit([e.finish()]);
            await read.mapAsync(GPUMapMode.READ);
            const values = new Float32Array(read.getMappedRange());
            for (let i = 0; i < data.length; i++) {
                const expected = reference(data[i]);
                expect(Number.isFinite(values[i]), `${name}(${data[i]})`).toBe(true);
                expect(Math.abs(values[i] - expected), `${name}(${data[i]})`).toBeLessThanOrEqual(
                    // Same relative tolerance as the learner's float64 parity;
                    // retain an absolute floor for near-zero transcendental output.
                    Math.max(2e-7, Math.abs(expected) * 1e-4),
                );
            }
            read.unmap();
        } finally {
            read.destroy();
            root.destroy();
            device.destroy();
        }
    }, 30000);
}

for (const [name, body, safe] of [
    ["tanh", "return tanh(x);", saturatedTanh],
    ["swish", "return x/(1.0+exp(-x));", swish],
    ["swish inference product", "return x*(1.0/(1.0+exp(-x)));", swishProduct],
    ["swish derivative", "let s=1.0/(1.0+exp(-x));return s+x*s*(1.0-s);", swishDerivative],
] as const) {
    const native = tgpu.fn([d.f32], d.f32)(`(x:f32)->f32{${body}}`);
    test(`${name} bound matches rounded limits and audits native identity`, async () => {
        await setupGlobals();
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter || adapter.info.device === "null-backend")
            throw new Error("Real GPU required");
        const device = await adapter.requestDevice();
        device.addEventListener("uncapturederror", (e) => {
            throw new Error(e.error.message);
        });
        const root = tgpu.initFromDevice({ device });
        const data = new Float32Array([
            ...Array.from({ length: 161 }, (_, i) => (i - 80) / 4),
            -1000,
            -111,
            -45,
            -1e30,
            45,
            111,
            1000,
            1e30,
            f32Max,
            -Infinity,
        ]);
        const input = root.createBuffer(d.arrayOf(d.f32, data.length), data).$usage("storage");
        const output = root.createBuffer(d.arrayOf(d.f32, data.length * 2)).$usage("storage");
        const read = device.createBuffer({
            size: data.byteLength * 2,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        try {
            const compute = tgpu
                .computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(
                    `{if(id.x<${data.length}u){let x=io.input[id.x];io.output[2u*id.x]=native(x);io.output[2u*id.x+1u]=safe(x);}}`,
                )
                .$uses({ io: io.$, safe, native });
            const group = root.createBindGroup(io, { input, output });
            const e = device.createCommandEncoder();
            root.createComputePipeline({ compute })
                .with(io, group)
                .with(e)
                .dispatchWorkgroups(Math.ceil(data.length / 64));
            e.copyBufferToBuffer(root.unwrap(output), 0, read, 0, data.byteLength * 2);
            device.queue.submit([e.finish()]);
            await read.mapAsync(GPUMapMode.READ);
            const range = read.getMappedRange(),
                values = new Float32Array(range),
                bits = new Uint32Array(range);
            let nativeNonFinite = 0;
            let finiteMismatches = 0;
            for (let i = 0; i < data.length; i++) {
                expect(Number.isFinite(values[2 * i + 1])).toBe(true);
                if (!Number.isFinite(values[2 * i])) nativeNonFinite++;
                else if (bits[2 * i + 1] !== bits[2 * i]) {
                    // Metal also has finite one-ULP tanh errors in the saturated
                    // tail (e.g. 15.75). Require the corrected, rounded limit.
                    expect(name).toBe("tanh");
                    expect(Math.abs(data[i])).toBeGreaterThan(10);
                    expect(values[2 * i + 1]).toBe(Math.fround(Math.tanh(data[i])));
                    expect(Math.abs(values[2 * i + 1] - values[2 * i])).toBeLessThanOrEqual(
                        2 ** -24,
                    );
                    finiteMismatches++;
                }
            }
            // The comparison's 4090 must preserve all finite native results.
            if (adapter.info.vendor === "nvidia") expect(finiteMismatches).toBe(0);
            console.log(
                JSON.stringify({
                    adapter: adapter.info.device,
                    function: name,
                    nativeFiniteChecked: data.length - nativeNonFinite,
                    nativeNonFinite,
                    finiteMismatches,
                }),
            );
            read.unmap();
        } finally {
            read.destroy();
            root.destroy();
            device.destroy();
        }
    }, 30000);
}
