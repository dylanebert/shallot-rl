// Diagnostic: a Playground (MuJoCo) HumanoidWalk policy run deterministically on the port's
// translated humanoid in Shallot standard physics. Usage: bun scratch/transfer.ts <export.json> [episodes]
import { runStandardHumanoid } from "../../src/standard-humanoid";

const [path, episodes = "1"] = process.argv.slice(2);
const p = await Bun.file(path).json();
const layers: { w: number[][]; b: number[] }[] = [];
for (let i = 0; ; i++) {
    const w = p.policy[`['params']['hidden_${i}']['kernel']`];
    if (!w) break;
    layers.push({ w, b: p.policy[`['params']['hidden_${i}']['bias']`] });
}
const STOCHASTIC = Number(process.env.STOCHASTIC ?? 0);
const stds: number[] = [];
const MASK = process.env.MASK?.split(",").map(Number);
const swish = (x: number) => x / (1 + Math.exp(-x));
const policy = {
    actions(obs: ArrayLike<number>) {
        let x = Array.from(obs, (v, j) => (v - p.mean[j]) / p.std[j]);
        layers.forEach((l, k) => {
            const y = l.b.map((b, c) => x.reduce((s, v, r) => s + v * l.w[r][c], b));
            x = k < layers.length - 1 ? y.map(swish) : y;
        });
        const std = x.slice(21, 42).map((v) => Math.log1p(Math.exp(v)) + 0.001);
        stds.push(std.reduce((a, b) => a + b) / 21);
        const noise = () =>
            Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
        return Float32Array.from(x.slice(0, 21), (m, j) =>
            Math.tanh(
                STOCHASTIC && (!MASK || MASK.includes(j)) ? m + STOCHASTIC * std[j] * noise() : m,
            ),
        );
    },
};
const trace: number[][] = [];
const returns = await runStandardHumanoid(policy as never, Number(episodes), 0, (frame) => {
    const f = new Float32Array(frame.buffer.slice(0));
    const base = f.length - 139;
    const n = trace.length;
    if (n % 60 === 0)
        trace.push(
            [
                n / 60,
                f[base + 21],
                f[base + 36],
                Math.hypot(f[base + 37], f[base + 38]),
                f[base + 134],
            ].map((v) => +v.toFixed(3)),
        );
    else trace.push([]);
});
console.log(JSON.stringify({ returns, meanStd: stds.reduce((a, b) => a + b) / stds.length }));
for (const row of trace) if (row.length) console.log(row.join("\t"));
