import type { Environment } from "../src/task";

/** Environment fields in Iteration's [outer, world, time, observation+action+4] rows.
 * Each outer/world shard has its own binding to stay below storage binding limits.
 * Policy fields are left zero; terminal observations follow the trainer's separate span.
 */
export class EnvironmentRollout {
    readonly shards: {
        outer: number;
        first: number;
        count: number;
        rows: GPUBuffer;
        terminal: GPUBuffer;
    }[] = [];
    private readonly before: ((e: GPUCommandEncoder) => void)[][] = [];
    private readonly after: ((e: GPUCommandEncoder) => void)[][] = [];
    constructor(
        device: GPUDevice,
        env: Environment,
        count: number,
        observations: number,
        actions: number,
    ) {
        const o = observations,
            a = actions,
            r = 2 * o + 5,
            s = o + a + 4;
        const buffer = (size: number) =>
            device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        for (let outer = 0; outer < 16; outer++) {
            for (let first = 0; first < count; first += 2048) {
                const n = Math.min(2048, count - first);
                const rows = buffer(n * 30 * s * 4),
                    terminal = buffer(n * o * 4);
                this.shards.push({ outer, first, count: n, rows, terminal });
                const kernel = (code: string) => {
                    const pipeline = device.createComputePipeline({
                        layout: "auto",
                        compute: {
                            module: device.createShaderModule({
                                code: `
@group(0) @binding(0) var<storage,read> result:array<u32>;
@group(0) @binding(1) var<storage,read_write> rows:array<u32>;
@group(0) @binding(2) var<storage,read_write> terminal:array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) {
let i=id.x; if(i>=${n}u){return;} let base=(i+${first}u)*${r}u; ${code}
}`,
                            }),
                            entryPoint: "main",
                        },
                    });
                    const layout = pipeline.getBindGroupLayout(0);
                    const usesTerminal = code.includes("terminal[");
                    const group = device.createBindGroup({
                        layout,
                        entries: [env.results, rows, ...(usesTerminal ? [terminal] : [])].map(
                            (b, binding) => ({ binding, resource: { buffer: b } }),
                        ),
                    });
                    return (e: GPUCommandEncoder) => {
                        const p = e.beginComputePass();
                        p.setPipeline(pipeline);
                        p.setBindGroup(0, group);
                        p.dispatchWorkgroups(Math.ceil(n / 64));
                        p.end();
                    };
                };
                for (let time = 0; time < 30; time++) {
                    const step = outer * 30 + time;
                    const row = `let row=(i*30u+${time}u)*${s}u;`;
                    (this.before[step] ??= []).push(
                        kernel(`${row} for(var j=0u;j<${o}u;j++){rows[row+j]=result[base+j];}`),
                    );
                    (this.after[step] ??= []).push(
                        kernel(`${row}
rows[row+${o + a + 1}u]=result[base+${2 * o}u];
rows[row+${o + a + 2}u]=bitcast<u32>(1.0-f32(result[base+${2 * o + 1}u]));
rows[row+${o + a + 3}u]=bitcast<u32>(f32(result[base+${2 * o + 2}u]));
${time === 29 ? `for(var j=0u;j<${o}u;j++){terminal[i*${o}u+j]=result[base+j];}` : ""}`),
                    );
                }
            }
        }
    }
    encode(e: GPUCommandEncoder, step: number, env: Environment) {
        for (const f of this.before[step]) f(e);
        env.encode(e);
        for (const f of this.after[step]) f(e);
    }
    dispose() {
        for (const s of this.shards) {
            s.rows.destroy();
            s.terminal.destroy();
        }
    }
}
