import type {
    HostParameters,
    HostRolloutBatch,
    Learner,
    Parameters,
    RolloutBatch,
} from "./learner";
import type { PPO } from "./ppo";
import { LOSS_METRICS } from "./ppo-metrics";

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

/** The batch's host staging, kept across iterations: allocating 1.9 GB of mappable
 * memory for each readback cost as much as copying into it. */
export class BatchReadback {
    private staging?: GPUBuffer;
    constructor(readonly ppo: PPO) {}
    buffer() {
        const p = this.ppo;
        this.staging ??= p.device.createBuffer({
            size: p.rollout.size + p.noise.size + p.permutation.size,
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
        readonly readback = new BatchReadback(ppo),
    ) {
        this.shape = ppo.shape;
    }
    /** Views of the mapped staging, not copies; release() detaches them. */
    readHost() {
        this.host ??= (async () => {
            const p = this.ppo;
            const staging = this.readback.buffer();
            const e = p.device.createCommandEncoder();
            let offset = 0;
            for (const buffer of [p.rollout, p.noise, p.permutation]) {
                e.copyBufferToBuffer(buffer, 0, staging, offset, buffer.size);
                offset += buffer.size;
            }
            p.device.queue.submit([e.finish()]);
            await staging.mapAsync(GPUMapMode.READ);
            const data = staging.getMappedRange();
            const r = p.rollout.size;
            const n = p.noise.size;
            return {
                rollout: new Float32Array(data, 0, r / 4),
                noise: new Float32Array(data, r, n / 4),
                permutation: new Uint32Array(data, r + n, p.permutation.size / 4),
            };
        })();
        return this.host;
    }
    /** Unmaps a read batch once its update has resolved. */
    async release() {
        if (!this.host) return;
        await this.host;
        this.readback.buffer().unmap();
    }
}

export class WebGPULearner implements Learner {
    constructor(readonly ppo: PPO) {}
    /** A live device result; consume before the next update. */
    readonly parameters: Parameters = { readHost: () => this.readParameters() };
    private async readParameters(): Promise<HostParameters> {
        const p = this.ppo;
        const l = p.layout;
        const data = await readBuffers(p.device, [
            [p.memory, 0, l.parameters * 4],
            [p.memory, l.mean * 4, p.shape.observations * 4],
            [p.memory, l.variance * 4, p.shape.observations * 4],
            [p.memory, l.deviation * 4, p.shape.observations * 4],
            [p.counters, 0, 12],
            [p.memory, l.metrics * 4, LOSS_METRICS.length * 4],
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
        return {
            weights,
            mean,
            variance,
            deviation,
            counters,
            metrics: floats(LOSS_METRICS.length),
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
        for (const [offset, data] of [
            [0, value.weights],
            [l.mean, value.mean],
            [l.variance, value.variance],
            [l.deviation, value.deviation],
            [l.metrics, value.metrics],
        ] as const)
            p.device.queue.writeBuffer(p.memory, offset * 4, data);
        p.device.queue.writeBuffer(p.counters, 0, value.counters);
    }
    // PPO belongs to the actor, which also uses it for inference and checkpoints.
    dispose() {}
}
