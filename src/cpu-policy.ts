import { saturatedTanh, swishProductCPU } from "./math";
import { type PPOShape, ppoLayout } from "./ppo";

/** Independent float32 MLP; Brax deterministic inference is tanh(mean). */
export class CPUPolicy {
    readonly layout;
    readonly values: Float32Array;
    constructor(
        readonly shape: PPOShape,
        values: Float32Array,
    ) {
        if (shape.observations !== 5 || shape.actions !== 1)
            throw new Error("Expected a cartpole policy");
        this.layout = ppoLayout(shape);
        if (values.length < this.layout.deviation + 5) throw new Error("Incomplete checkpoint");
        this.values = values.slice(0, this.layout.deviation + 5);
        for (const value of this.values) {
            if (!Number.isFinite(value)) throw new Error("Non-finite checkpoint");
        }
        for (let j = 0; j < 5; j++) {
            if (!(this.values[this.layout.deviation + j] > 0))
                throw new Error("Invalid normalizer deviation");
        }
    }
    action(observation: ArrayLike<number>): number {
        if (observation.length !== 5) throw new Error("Expected five observations");
        const f = Math.fround,
            p = this.values,
            l = this.layout;
        let input = Float32Array.from({ length: 5 }, (_, j) =>
            f(f(f(observation[j]) - p[l.mean + j]) / p[l.deviation + j]),
        );
        for (let i = 0; i < l.p.layers.length; i++) {
            const layer = l.p.layers[i];
            const last = i === l.p.layers.length - 1;
            const output = new Float32Array(layer.width);
            for (let j = 0; j < layer.width; j++) {
                let z = p[layer.bias + j];
                for (let k = 0; k < layer.input; k++)
                    z = f(z + f(input[k] * p[layer.weight + k * layer.width + j]));
                output[j] = last ? z : swishProductCPU(z);
            }
            input = output;
        }
        return f(saturatedTanh(input[0]));
    }
}

export async function loadPolicy(path: string): Promise<CPUPolicy> {
    const base = path.replace(/\.(bin|json)$/, "");
    const metadata = await Bun.file(`${base}.json`).json();
    if (metadata.format !== "shallot-ppo-1") throw new Error("Unsupported checkpoint");
    const bytes = await Bun.file(`${base}.bin`).arrayBuffer();
    if (bytes.byteLength !== metadata.bytes + 16) throw new Error("Checkpoint size mismatch");
    return new CPUPolicy(metadata.shape, new Float32Array(bytes));
}
