/** Match Brax's progress boundary: training cleanup and checkpoint, then evaluation. */
export async function evaluationProgress<T>({
    drain,
    reset,
    checkpoint,
    evaluate,
    synchronize,
    now,
}: {
    drain?: () => Promise<void>;
    reset?: () => void;
    checkpoint?: () => Promise<void>;
    evaluate: () => Promise<T>;
    synchronize: () => Promise<void>;
    now: () => number;
}) {
    const before = now();
    if (drain) await drain();
    reset?.();
    if (checkpoint) await checkpoint();
    const ready = now();
    const reward = await evaluate();
    await synchronize();
    const wallSeconds = now();
    return { reward, wallSeconds, preparationSeconds: ready - before };
}
