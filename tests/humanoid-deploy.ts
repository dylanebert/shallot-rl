import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import os from "node:os";
import { type CPUPolicy, loadPolicy } from "../src/cpu-policy";
import { HUMANOID_TASK as T } from "../src/humanoid-task";
import { runStandardHumanoid } from "../src/standard-humanoid";

export interface HumanoidDeployCase {
    name: string;
    checkpoint: string;
    sha256: string;
    /** Returns mean per-step rewards, one per deterministic episode. */
    runPort(
        policy: Pick<CPUPolicy, "shape" | "values">,
        episodes: number,
        seed: number,
    ): Promise<{ port: number[]; adapter?: string; portSeconds?: number }>;
}

export function registerHumanoidDeployTest({
    name,
    checkpoint,
    sha256,
    runPort,
}: HumanoidDeployCase) {
    test(`${name}: its standard episode pays within 5% of the port`, async () => {
        expect(
            createHash("sha256")
                .update(await Bun.file(checkpoint).bytes())
                .digest("hex"),
        ).toBe(sha256);
        const policy = await loadPolicy(checkpoint);
        // The start and the policy hold no randomness, so a second episode only shows the reset.
        const episodes = 2;
        const { port, adapter, portSeconds } = await runPort(
            { shape: policy.shape, values: policy.values },
            episodes,
            0,
        );
        const standardStart = performance.now();
        const standard = await runStandardHumanoid(policy, episodes, 0);
        const standardSeconds = (performance.now() - standardStart) / 1000;
        const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
        const portMean = mean(port),
            standardMean = mean(standard);
        const relativeDifference = Math.abs(standardMean - portMean) / Math.abs(portMean);
        console.log(
            JSON.stringify({
                checkpoint,
                sha256,
                episodes,
                stepsPerEpisode: T.episodeLength,
                host: os.hostname(),
                cpu: os.cpus()[0]?.model,
                bun: Bun.version,
                adapter,
                port,
                standard,
                portMean,
                standardMean,
                portSeconds,
                standardSeconds,
                relativeDifference,
            }),
        );
        expect(port).toEqual(Array(episodes).fill(port[0]));
        expect(standard).toEqual(Array(episodes).fill(standard[0]));
        expect(Number.isFinite(relativeDifference)).toBe(true);
        expect(relativeDifference).toBeLessThanOrEqual(0.05);
    }, 60_000);
}
