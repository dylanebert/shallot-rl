import type { ForwardReward } from "./forward-reward";
import { saturatedTanh, swishProductCPU } from "./math";
import { type PPOShape, ppoLayout } from "./ppo";

/** Independent float32 MLP; Brax deterministic inference is tanh(mean). */
export class CPUPolicy {
    readonly layout;
    readonly values: Float32Array;
    readonly shape: PPOShape;
    readonly scale: number;
    readonly forwardReward?: ForwardReward;
    constructor(shape: PPOShape, values: Float32Array, scale = 1, forwardReward?: ForwardReward) {
        this.shape = shape;
        this.scale = scale;
        this.forwardReward = forwardReward;
        if (!Number.isFinite(scale) || scale <= 0) throw new Error("Invalid checkpoint scale");
        if (
            !Number.isSafeInteger(shape.observations) ||
            shape.observations < 1 ||
            (shape.valueObservations !== undefined &&
                (!Number.isSafeInteger(shape.valueObservations) || shape.valueObservations < 1)) ||
            !Number.isSafeInteger(shape.actions) ||
            shape.actions < 1
        )
            throw new Error("Invalid policy dimensions");
        this.layout = ppoLayout(shape);
        if (values.length < this.layout.checkpointEnd) throw new Error("Incomplete checkpoint");
        this.values = values.slice(0, this.layout.checkpointEnd);
        for (const value of this.values) {
            if (!Number.isFinite(value)) throw new Error("Non-finite checkpoint");
        }
        const actor = { deviation: this.layout.deviation, size: shape.observations };
        const critic = this.layout.valueNormalizer;
        for (const { deviation, size } of critic ? [actor, critic] : [actor]) {
            for (let j = 0; j < size; j++) {
                if (!(this.values[deviation + j] > 0))
                    throw new Error("Invalid normalizer deviation");
            }
        }
    }
    action(observation: ArrayLike<number>): number {
        if (this.shape.actions !== 1) throw new Error("Use actions() for a multi-action policy");
        return this.actions(observation)[0];
    }
    actions(observation: ArrayLike<number>): Float32Array {
        const input = this.logits(observation);
        return Float32Array.from({ length: this.shape.actions }, (_, i) =>
            Math.fround(saturatedTanh(input[i])),
        );
    }
    /** Each lane gets its own stream; the seed is interpreted as a uint32. */
    sampled(seed: number): RunnerPolicy {
        let state = seed >>> 0;
        // Mulberry32, with open-interval uniforms for Box–Muller.
        const uniform = () => {
            state = (state + 0x6d2b79f5) >>> 0;
            let x = Math.imul(state ^ (state >>> 15), state | 1);
            x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
            return (((x ^ (x >>> 14)) >>> 0) + 0.5) / 2 ** 32;
        };
        return {
            scale: this.scale,
            forwardReward: this.forwardReward,
            actions: (observation) => {
                const logits = this.logits(observation);
                const width = this.shape.actions;
                return Float32Array.from({ length: width }, (_, j) => {
                    const s = logits[width + j];
                    const scale = Math.max(0, s) + Math.log1p(Math.exp(-Math.abs(s))) + 0.001;
                    const noise =
                        Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
                    return Math.tanh(logits[j] + scale * noise);
                });
            },
        };
    }
    private logits(observation: ArrayLike<number>): Float32Array {
        if (observation.length !== this.shape.observations)
            throw new Error("Observation size mismatch");
        const f = Math.fround,
            p = this.values,
            l = this.layout;
        let input = Float32Array.from({ length: this.shape.observations }, (_, j) =>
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
        return input;
    }
}

export type RunnerPolicy = Pick<CPUPolicy, "actions" | "scale" | "forwardReward">;

export async function loadPolicy(path: string): Promise<CPUPolicy> {
    const base = path.replace(/\.(bin|json)$/, "");
    const metadata = await Bun.file(`${base}.json`).json();
    if (metadata.format !== "shallot-ppo-1") throw new Error("Unsupported checkpoint");
    const bytes = await Bun.file(`${base}.bin`).arrayBuffer();
    if (bytes.byteLength !== metadata.bytes + 16) throw new Error("Checkpoint size mismatch");
    const forward: ForwardReward | undefined = metadata.forwardReward;
    const race = forward?.race;
    // Checkpoints before linear weight scaling used a fixed weight at every target.
    const forwardReward =
        race && race.start === undefined
            ? { ...forward, race: { ...race, start: race.target } }
            : forward;
    return new CPUPolicy(metadata.shape, new Float32Array(bytes), metadata.scale, forwardReward);
}
