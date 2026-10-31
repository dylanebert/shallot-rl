import tgpu from "typegpu";
import * as d from "typegpu/data";
import * as std from "typegpu/std";

// Keep the original operation order in scalar and packed network kernels.
function activationFunctions<T extends d.F32 | d.Vec4f>(type: T, name: string, one: string) {
    const sigmoid = tgpu.fn(
        [type],
        type,
    )(`(x: ${name}) -> ${name} { return ${one}/(${one}+exp(-x)); }`);
    // Swish and its derivative have already rounded to zero below -120.
    // Clamping only that tail also removes inf/inf and inf*0 at -infinity.
    const swish = tgpu.fn(
        [type],
        type,
    )(`(x: ${name}) -> ${name} { let z=max(x,${name}(-120.0)); return z/(${one}+exp(-z)); }`);
    // Above 20 its float32 derivative has likewise rounded to one.
    const derivative = tgpu
        .fn(
            [type],
            type,
        )(
            `(x: ${name}) -> ${name} { let z=clamp(x,${name}(-120.0),${name}(20.0)); let s=sigmoid(z); return s+z*s*(${one}-s); }`,
        )
        .$uses({ sigmoid });
    const product = tgpu
        .fn(
            [type],
            type,
        )(`(x: ${name}) -> ${name} { let z=max(x,${name}(-120.0)); return z*sigmoid(z); }`)
        .$uses({ sigmoid });
    return { sigmoid, swish, derivative, product };
}
const scalar = activationFunctions(d.f32, "f32", "1.0");
const packed = activationFunctions(d.vec4f, "vec4f", "vec4f(1.0)");
export const sigmoid = scalar.sigmoid;
export const swish = scalar.swish;
export const swishProduct = scalar.product;
/** CPU float32 form of the bounded product used by inference kernels. */
export function swishProductCPU(x: number): number {
    const f = Math.fround;
    const z = Math.max(f(x), -120);
    return f(z * f(1 / f(1 + f(Math.exp(-z)))));
}
export const swishDerivative = scalar.derivative;
export const sigmoid4 = packed.sigmoid;
export const swish4 = packed.swish;
export const swishDerivative4 = packed.derivative;

export const softplus = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return std.max(x, 0) + std.log(1 + std.exp(-std.abs(x)));
});
// Float32 tanh has already rounded to +/-1 well inside |x|=10. This
// prevents Dawn/Metal's large-positive-argument inf/inf without changing it.
export const saturatedTanh = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return std.tanh(std.clamp(x, -10, 10));
});
export const tanhLogJacobian = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return 2 * (Math.LN2 - x - softplus(-2 * x));
});
// Playground's Gaussian tolerance, value_at_margin=0.1. Its exponent is never
// positive, even if squaring a very large finite normalized distance overflows.
export const gaussianTolerance = tgpu.fn(
    [d.f32],
    d.f32,
)((x) => {
    "use gpu";
    return std.exp(-0.5 * x * x * 4.605170185988092);
});
