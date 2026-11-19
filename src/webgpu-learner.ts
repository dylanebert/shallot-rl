import type {
    HostLearnerParameters,
    HostRolloutBatch,
    Learner,
    Parameters,
    RolloutBatch,
} from "./learner";
import type { PPO } from "./ppo";
import { LOSS_METRICS } from "./ppo-metrics";
import type { ValueRollout } from "./value-rollout";

async function readBuffers(device: GPUDevice, spans: [GPUBuffer, number, number][]) {
    const size = spans.reduce((sum, [, , bytes]) => sum + bytes, 0);
    const staging = device.createBuffer({
        size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
        const e = device.createCommandEncoder();
        let offset = 0;
        for (const [buffer, start, bytes] of spans) {
            e.copyBufferToBuffer(buffer, start, staging, offset, bytes);
            offset += bytes;
        }
        device.queue.submit([e.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        return staging.getMappedRange().slice(0);
    } finally {
        staging.unmap();
        staging.destroy();
    }
}

/** The batch's host staging, kept across iterations: allocating it for each readback
 * cost as much as copying into it. key holds the iteration's [seed, counter] draw state,
 * copied by Iteration's draws before the counter advances.
 */
export class BatchReadback {
    private staging?: GPUBuffer;
    constructor(
        readonly ppo: PPO,
        readonly key: GPUBuffer,
    ) {}
    buffer() {
        const p = this.ppo;
        this.staging ??= p.device.createBuffer({
            size: p.rollout.size + p.permutation.size + 8,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        return this.staging;
    }
    dispose() {
        this.staging?.destroy();
        this.staging = undefined;
    }
}

export class DeviceRolloutBatch implements RolloutBatch {
    readonly shape;
    private host?: Promise<HostRolloutBatch>;
    constructor(
        readonly ppo: PPO,
        readonly readback: BatchReadback,
        readonly valueRollout?: ValueRollout,
    ) {
        this.shape = ppo.shape;
    }
    /** Views of the mapped value staging, valid until release(). */
    async readValueObservations() {
        return this.valueRollout?.read();
    }
    /** Views of the mapped staging, not copies; release() detaches them. */
    readHost() {
        this.host ??= (async () => {
            const p = this.ppo;
            const staging = this.readback.buffer();
            const e = p.device.createCommandEncoder();
            const r = p.rollout.size;
            const n = p.permutation.size;
            e.copyBufferToBuffer(p.rollout, 0, staging, 0, r);
            e.copyBufferToBuffer(p.permutation, 0, staging, r, n);
            e.copyBufferToBuffer(this.readback.key, 0, staging, r + n, 8);
            p.device.queue.submit([e.finish()]);
            await staging.mapAsync(GPUMapMode.READ);
            const data = staging.getMappedRange();
            const [seed, counter] = new Uint32Array(data, r + n, 2);
            return {
                rollout: new Float32Array(data, 0, r / 4),
                permutation: new Uint32Array(data, r, n / 4),
                // The noise kernel's hash input, b1[0]+b1[1]*0x9e3779b9 in u32.
                noiseKey: (seed + Math.imul(counter, 0x9e3779b9)) >>> 0,
            };
        })();
        return this.host;
    }
    /** Unmaps a read batch once its update has resolved. */
    async release() {
        await this.valueRollout?.release();
        if (!this.host) return;
        await this.host;
        this.readback.buffer().unmap();
    }
}

export class WebGPULearner implements Learner {
    constructor(readonly ppo: PPO) {}
    /** A live device result; consume before the next update. */
    readonly parameters: Parameters = { readHost: () => this.readParameters() };
    private async readParameters(): Promise<HostLearnerParameters> {
        const p = this.ppo;
        const l = p.layout;
        const v = l.valueNormalizer;
        const data = await readBuffers(p.device, [
            [p.memory, 0, l.parameters * 4],
            [p.memory, l.mean * 4, p.shape.observations * 4],
            [p.memory, l.variance * 4, p.shape.observations * 4],
            [p.memory, l.deviation * 4, p.shape.observations * 4],
            [p.counters, 0, 12],
            [p.memory, l.metrics * 4, LOSS_METRICS.length * 4],
            ...(v
                ? ([v.mean, v.variance, v.deviation].map((start) => [
                      p.memory,
                      start * 4,
                      v.size * 4,
                  ]) as [GPUBuffer, number, number][])
                : []),
        ]);
        let offset = 0;
        const floats = (n: number) => {
            const value = new Float32Array(data, offset, n);
            offset += n * 4;
            return value;
        };
        const weights = floats(l.parameters);
        const mean = floats(p.shape.observations);
        const variance = floats(p.shape.observations);
        const deviation = floats(p.shape.observations);
        const counters = new Uint32Array(data, offset, 3);
        offset += 12;
        const metrics = floats(LOSS_METRICS.length);
        const valueNormalizer = v && {
            mean: floats(v.size),
            variance: floats(v.size),
            deviation: floats(v.size),
        };
        return {
            weights,
            mean,
            variance,
            deviation,
            counters,
            metrics,
            ...(valueNormalizer && { valueNormalizer }),
        };
    }
    async update(batch: RolloutBatch): Promise<Parameters> {
        if (!(batch instanceof DeviceRolloutBatch) || batch.ppo !== this.ppo)
            throw new Error("WebGPU learner requires its actor's device batch");
        for (let first = 0; first < this.ppo.shape.epochs * this.ppo.shape.minibatches; first++) {
            const e = this.ppo.device.createCommandEncoder();
            this.ppo.encodeUpdate(e, first, first + 1);
            this.ppo.device.queue.submit([e.finish()]);
            void this.ppo.device.queue.onSubmittedWorkDone();
            await new Promise<void>((resolve) => setImmediate(resolve));
        }
        await this.ppo.device.queue.onSubmittedWorkDone();
        return this.parameters;
    }
    async apply(parameters: Parameters) {
        if (parameters === this.parameters) return;
        const value = await parameters.readHost();
        const p = this.ppo;
        const l = p.layout;
        const layout = l.valueNormalizer;
        const stats = value.valueNormalizer;
        if (layout && !stats) throw new Error("Learner returned no critic normalizer");
        for (const [offset, data] of [
            [0, value.weights],
            [l.mean, value.mean],
            [l.variance, value.variance],
            [l.deviation, value.deviation],
            [l.metrics, value.metrics],
        ] as const)
            p.device.queue.writeBuffer(p.memory, offset * 4, data);
        if (layout && stats)
            for (const key of ["mean", "variance", "deviation"] as const)
                p.device.queue.writeBuffer(p.memory, layout[key] * 4, stats[key]);
        p.device.queue.writeBuffer(p.counters, 0, value.counters);
    }
    // PPO belongs to the actor, which also uses it for inference and checkpoints.
    dispose() {}
}
