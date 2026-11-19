import { expect, test } from "bun:test";
import { evaluationProgress } from "../src/evaluation-progress";

test("trained evaluation stamps only after drain, reset, checkpoint, evaluation and device completion", async () => {
    const events: string[] = [];
    const device = Promise.withResolvers<void>();
    const syncing = Promise.withResolvers<void>();
    const pending = evaluationProgress({
        drain: async () => {
            events.push("drain");
        },
        reset: () => {
            events.push("reset");
        },
        checkpoint: async () => {
            events.push("checkpoint");
        },
        evaluate: async () => {
            events.push("evaluate");
            return 42;
        },
        synchronize: () => {
            events.push("synchronize");
            syncing.resolve();
            return device.promise;
        },
        now: () => events.push("clock"),
    });
    await syncing.promise;
    expect(events).toEqual([
        "clock",
        "drain",
        "reset",
        "checkpoint",
        "clock",
        "evaluate",
        "synchronize",
    ]);
    device.resolve();
    expect(await pending).toEqual({ reward: 42, wallSeconds: 8, preparationSeconds: 4 });
    expect(events.at(-1)).toBe("clock");
});
