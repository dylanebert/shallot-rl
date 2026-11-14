// Usage: bun --preload ./bench/preload.ts scratch/warm.ts <export.json> <seed> <iterations> <out>
import { HUMANOID } from "../../src/humanoid";
import { trainWarm } from "./train-warm";

const [warm, seed, iterations, out] = process.argv.slice(2);
await trainWarm(warm, Number(seed), out, undefined, HUMANOID, Number(iterations));
process.exit(0);
