import { shallot } from "@dylanebert/shallot/bun";
import { plugin } from "bun";

// Before any import of the scene or physics, whose source it rewrites.
plugin(shallot({ root: import.meta.dir }));
const { RECORDED_TASKS } = await import("./src/record");
const [command, target, ...args] = process.argv.slice(2);
if (command === "standard" && target && Object.hasOwn(RECORDED_TASKS, target)) {
    const { standardCommand } = await import("./src/standard-command");
    console.log(JSON.stringify(await standardCommand(target as keyof typeof RECORDED_TASKS, args)));
} else if (command === "watch" && target) {
    const { watchCommand } = await import("./src/watch");
    const { file, server } = await watchCommand(target, args);
    console.log(`Replay ${file}: ${server.url}`);
} else {
    const help = command === "--help" || command === "-h" || command === "help";
    (help ? console.log : console.error)(
        "Train in shallot-rl-cuda: bun run train <cartpole|humanoid|go1|op3|ant|berkeley-humanoid> [--seed 0] [--out directory] [--threshold reward-per-step] [--iterations count] [--checkpoint-every environment-steps] [--snapshot-every environment-steps] [--scale factor (ant or op3)]\nbun run cli standard <cartpole|humanoid|go1|op3|ant|berkeley-humanoid> --checkpoint <checkpoint.bin> [--episodes 1] [--seed 0] [--record standard.slrl]\nbun run cli watch <record-or-run-directory> [--port 3000]",
    );
    if (!help) process.exitCode = 1;
}
