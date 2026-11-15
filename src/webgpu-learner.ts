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

export class DeviceRolloutBatch implements RolloutBatch {
    readonly shape;
    private host?: Promise<HostRolloutBatch>;
    constructor(readonly ppo: PPO) {
        this.shape = ppo.shape;
    }
    readHost() {
        this.host ??= readBuffers(this.ppo.device, [
            [this.ppo.rollout, 0, this.ppo.rollout.size],
            [this.ppo.noise, 0, this.ppo.noise.size],
            [this.ppo.permutation, 0, this.ppo.permutation.size],
        ]).then((data) => {
            const r = this.ppo.rollout.size;
            const n = this.ppo.noise.size;
            return {
                rollout: new Float32Array(data, 0, r / 4),
                noise: new Float32Array(data, r, n / 4),
                permutation: new Uint32Array(data, r + n),
            };
        });
        return this.host;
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
