// Diagnostic: one-step action pulse on a deterministic walking gait; divergence from the unpulsed run.
// Usage: bun scratch/pulse.ts <export.json> <motor> <value> <step>
import { runStandardHumanoid } from "../../src/standard-humanoid";

const [path, motor, value, at] = process.argv.slice(2);
const p = await Bun.file(path).json();
const layers: { w: number[][]; b: number[] }[] = [];
for (let i = 0; p.policy[`['params']['hidden_${i}']['kernel']`]; i++)
    layers.push({
        w: p.policy[`['params']['hidden_${i}']['kernel']`],
        b: p.policy[`['params']['hidden_${i}']['bias']`],
    });
let delta = 0;
const swish = (x: number) => x / (1 + Math.exp(-x));
async function run(pulse: boolean) {
    let step = 0;
    const trace: number[][] = [];
    const policy = {
        actions(obs: ArrayLike<number>) {
            let x = Array.from(obs, (v, j) => (v - p.mean[j]) / p.std[j]);
            layers.forEach((l, k) => {
                const y = l.b.map((b, c) => x.reduce((s, v, r) => s + v * l.w[r][c], b));
                x = k < layers.length - 1 ? y.map(swish) : y;
            });
            const a = Float32Array.from(x.slice(0, 21), Math.tanh);
            if (step === Number(at)) {
                delta = -Math.sign(a[Number(motor)]) * Number(value);
                if (pulse) a[Number(motor)] += delta;
            }
            step++;
            return a;
        },
    };
    await runStandardHumanoid(policy as never, 1, 0, (frame) => {
        const f = new Float32Array(frame.buffer.slice(0));
        trace.push(Array.from(f.subarray(f.length - 139, f.length - 139 + 67)));
    });
    return trace;
}
const base = await run(false),
    hit = await run(true);
const s = Number(at);
const out = [1, 2, 5, 10, 20, 30].map((k) => {
    const a = base[s + k],
        b = hit[s + k];
    return {
        after: k,
        dAngles: Math.hypot(...a.slice(0, 21).map((v, j) => v - b[j])),
        dHead: b[21] - a[21],
        dRates: Math.hypot(...a.slice(46).map((v, j) => v - b[46 + j])),
        dRoot: Math.hypot(...a.slice(40, 46).map((v, j) => v - b[40 + j])),
    };
});
console.log(
    JSON.stringify({
        motor,
        delta,
        at,
        out: out.map((o) =>
            Object.fromEntries(Object.entries(o).map(([k, v]) => [k, +(+v).toFixed(4)])),
        ),
    }),
);
