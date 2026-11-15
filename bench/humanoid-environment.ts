import os from "node:os";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { HumanoidWalk } from "../src";
import { EnvironmentRollout } from "./environment-rollout";
import { GpuLoadGate } from "./gpu-load";
import { hostLoad } from "./load";

/** Trainer-matched environment-only rollout: 16 unrolls of 30, no learner/policy. */
export async function humanoidEnvironment(counts: number[], diagnostic = false) {
    if (diagnostic && os.platform() !== "darwin") throw new Error("Diagnostics are Mac-only");
    if (!counts.length) counts.push(2048);
    if (counts.some((n) => !Number.isSafeInteger(n) || n < 1))
        throw new Error("Invalid world count");
    let invalid = false;
    const load = (label: string) => {
        const sample = hostLoad();
        console.log(JSON.stringify({ label, ...sample }));
        invalid ||= sample.competingCpu > 100;
        return sample.competingCpu;
    };
    if (load("start") > 100 && !diagnostic)
        throw new Error("Competing CPU exceeds 100%; refusing to start");
    const timer = setInterval(() => load("interval"), 60000);
    const gate =
        os.platform() === "linux"
            ? new GpuLoadGate(process.pid, (v) => console.log(JSON.stringify(v)))
            : undefined;
    await setupGlobals();
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter || adapter.info.device === "null-backend" || adapter.info.isFallbackAdapter)
        throw new Error("Real adapter required");
    const device = await adapter.requestDevice();
    device.addEventListener("uncapturederror", (event) => {
        throw new Error(event.error.message);
    });
    console.log(
        JSON.stringify({
            host: os.hostname(),
            cpu: os.cpus()[0]?.model,
            os: `${os.type()} ${os.release()}`,
            bun: Bun.version,
            adapter: Object.fromEntries(
                ["vendor", "architecture", "device", "description", "isFallbackAdapter"].map(
                    (key) => [key, (adapter.info as unknown as Record<string, unknown>)[key]],
                ),
            ),
            packages: Object.fromEntries(
                await Promise.all(
                    [
                        "@dylanebert/shallot",
                        "@dylanebert/shallot-gpu-physics",
                        "webgpu",
                        "typegpu",
                    ].map(async (name) => [
                        name,
                        (
                            await Bun.file(
                                new URL(`../node_modules/${name}/package.json`, import.meta.url),
                            ).json()
                        ).version,
                    ]),
                ),
            ),
            counts,
            outer: 16,
            inner: 30,
            calls: 22,
            steps: 10560,
            dt: 1 / 60,
        }),
    );
    console.log(
        "Zero actions; retained trainer-layout observations, rewards, termination/truncation masks and terminal observations over 16x30 nested rollout, 22 asynchronous calls, final queue completion. Initial reset, compilation and >=2s warmup excluded; no timed readback. Environment includes observation, reward, NaN termination and default-pose autoreset at 1500 steps. Physics-alone is a separate zero-action rollout without evaluation/reset, not a trajectory-matched ablation. Port dt=1/60, four substeps; Playground dt=.025, cached autoreset at 1000. Translation: grouped hinge cone limits, lost twist, one spring/group, hinge armature carried as child-body inertia (also resists absolute rotation); maximal vs reduced coordinates. No learner or policy timed.",
    );
    try {
        await gate?.start();
        for (const count of counts) {
            const env = new HumanoidWalk(device, count);
            const history = new EnvironmentRollout(device, env, count, 67, 21);
            try {
                const rates: Record<string, number> = {};
                for (const boundary of ["physics-alone", "environment"]) {
                    const batch = boundary === "environment" ? env : env.physics;
                    async function rollout() {
                        const start = performance.now();
                        for (let call = 0; call < 22; call++) {
                            const encoder = device.createCommandEncoder();
                            for (let outer = 0; outer < 16; outer++)
                                for (let inner = 0; inner < 30; inner++) {
                                    if (boundary === "environment")
                                        history.encode(encoder, outer * 30 + inner, env);
                                    else batch.encode(encoder);
                                }
                            device.queue.submit([encoder.finish()]);
                        }
                        await device.queue.onSubmittedWorkDone();
                        return performance.now() - start;
                    }
                    const warm = performance.now();
                    do {
                        env.reset();
                        await device.queue.onSubmittedWorkDone();
                        await rollout();
                    } while (performance.now() - warm < 2000);
                    env.reset();
                    await device.queue.onSubmittedWorkDone();
                    gate?.window(boundary, "begin", count);
                    const ms = await rollout();
                    gate?.window(boundary, "end", count);
                    rates[boundary] = ms;
                    console.log(
                        JSON.stringify({
                            count,
                            boundary,
                            ms,
                            worldStepsPerSecond: (count * 10560 * 1000) / ms,
                            simulatedSecondsPerSecond: (count * 10560 * 1000) / ms / 60,
                        }),
                    );
                    load(`after ${count} ${boundary}`);
                }
                console.log(
                    JSON.stringify({
                        count,
                        environmentOverPhysics: rates.environment / rates["physics-alone"] - 1,
                        addedMicrosecondsPerBatchedStep:
                            ((rates.environment - rates["physics-alone"]) * 1000) / 10560,
                    }),
                );
            } finally {
                history.dispose();
                env.dispose();
            }
        }
        load("end");
    } finally {
        clearInterval(timer);
        if (gate) {
            const result = await gate.stop();
            invalid ||= !result.valid;
        }
        device.destroy();
    }
    console.log(
        diagnostic
            ? "DIAGNOSTIC: Mac only, not qualification"
            : `Run ${invalid ? "INVALID" : "valid"}`,
    );
    if (invalid) process.exitCode = 1;
}
