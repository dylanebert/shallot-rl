import { closeSync, openSync, writeSync } from "node:fs";
import { loadPolicy } from "./cpu-policy";
import { commandFlags } from "./flags";
import { headerBytes, RECORDED_TASKS, type RecordedTask, recordHeaderFromCounts } from "./record";
import { runStandard } from "./standard";
import { runStandardAnt } from "./standard-ant";
import { runStandardBerkeley } from "./standard-berkeley";
import { runStandardGo1 } from "./standard-go1";
import { runStandardHumanoid } from "./standard-humanoid";
import { runStandardOp3 } from "./standard-op3";

const runners = {
    cartpole: runStandard,
    humanoid: runStandardHumanoid,
    go1: runStandardGo1,
    op3: runStandardOp3,
    ant: runStandardAnt,
    "berkeley-humanoid": runStandardBerkeley,
} as const satisfies Record<RecordedTask, unknown>;

/** Run a checkpoint on standard physics and record every frame. A refusal comes before the record is created. */
export async function standardCommand(target: RecordedTask, args: string[]) {
    const { text, integer } = commandFlags(args);
    const policy = await loadPolicy(text("checkpoint", ""));
    const episodes = integer("episodes", 1);
    const seed = integer("seed", 0, 0);
    if (seed > 0xffffffff) throw new Error("Seed must fit u32");
    const { shape, words } = RECORDED_TASKS[target];
    const [observations, actions, bodies] = shape;
    if (policy.shape.observations !== observations || policy.shape.actions !== actions)
        throw new Error(`Checkpoint dimensions do not match ${target}`);
    const scale = target === "ant" || target === "op3" ? policy.scale : undefined;
    const header = {
        ...recordHeaderFromCounts({
            resultBytes: words * 4,
            actions,
            bodies,
            numEnvs: 1,
            worlds: 1,
            policy: "deterministic",
            seed,
        }),
        ...(scale !== undefined && scale !== 1 ? { scale } : {}),
    };
    const record = text("record", "standard.slrl");
    const fd = openSync(record, "wx");
    try {
        writeSync(fd, headerBytes({ ...header, complete: false }));
        const returns = await runners[target](policy, episodes, seed, (frame) => {
            writeSync(fd, frame);
        });
        writeSync(fd, headerBytes({ ...header, complete: true }), 0, 256, 0);
        return {
            backend: "standard",
            scale: target === "op3" ? scale : undefined,
            episodes,
            seed,
            returns,
            meanReturnPerStep: returns.reduce((a, b) => a + b, 0) / episodes,
            record,
        };
    } finally {
        closeSync(fd);
    }
}
