import type { PPOShape } from "./ppo";
import type { RecordHeader } from "./record";
import type { TrainingSchedule } from "./training-schedule";

/** Root displacement along the course from reset to the final pre-reset frame. */
export type CourseEpisode = readonly [displacement: number, seconds: number, episodeReward: number];

export function summarizeCourseEpisodes(episodes: readonly CourseEpisode[]) {
    let displacement = 0;
    let seconds = 0;
    let reward = 0;
    for (const [dx, elapsed, episodeReward] of episodes) {
        displacement += dx;
        seconds += elapsed;
        reward += episodeReward;
    }
    return { episodeReward: reward / episodes.length, forwardSpeed: displacement / seconds };
}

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
    /** Apply the new m/s target to training and evaluation worlds without replacing learner state. */
    setRaceTarget?(target: number): void | Promise<void>;
    evaluateZeroAction(): Promise<number | { episodeReward: number; forwardSpeed: number }>;
    evaluate(index: number): Promise<{
        /** Course displacement divided by elapsed seconds, summed over the evaluated episodes. */
        forwardSpeed?: number;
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
