import type { PPOShape } from "./ppo";
import type { RecordHeader } from "./record";
import type { TrainingSchedule } from "./training-schedule";

export interface TrainingBackendOptions {
    seed: number;
    task: string;
    scale?: number;
    forwardReward?: import("./forward-reward").ForwardReward;
    schedule: TrainingSchedule;
    shape: PPOShape;
}

export interface TrainingBackend {
    description: Readonly<Record<string, unknown>>;
    recordHeader: RecordHeader;
    reset(): void | Promise<void>;
    /** Capture the recorded worlds before autoreset during this rollout. */
    rollout(): void | Promise<void>;
    learn(): Promise<void>;
    losses(): Promise<Record<string, number>>;
    /** Contiguous record frames since the last drain, without a file header. */
    drain(): Promise<Uint8Array>;
    /** Enqueue the epoch reset before returning; preserve the policy and learner state. */
    resetEnvironment(seed: number): void;
    /** Compact PPO snapshot, including the three counters and four padding bytes. */
    checkpoint(): Promise<ArrayBuffer>;
    evaluateZeroAction(): Promise<number>;
    evaluate(index: number): Promise<{
        meanEpisodeLength: number;
        fallShare: number;
        lateralBoundShare: number;
        timeLimitShare: number;
        episodeReward: number;
        rewardPerStep: number;
        losses: Record<string, number>;
    }>;
    synchronize(): Promise<void>;
    dispose(): void;
}

export type TrainingBackendFactory = (
    options: TrainingBackendOptions,
) => TrainingBackend | Promise<TrainingBackend>;
