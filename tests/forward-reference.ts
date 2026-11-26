import type { ForwardReward } from "../src/forward-reward";

export function forwardReference(
    option: ForwardReward,
    start: ArrayLike<number>,
    origin: ArrayLike<number>,
    facing: ArrayLike<number>,
    velocity: ArrayLike<number>,
    healthy: boolean,
    action: readonly number[],
) {
    const axis = option.heading ?? 0;
    const x = Math.cos(axis),
        z = Math.sin(axis);
    const lateral = (origin[2] - start[2]) * x - (origin[0] - start[0]) * z;
    const relative = Math.atan2(facing[2], facing[0]) - axis;
    const forward = velocity[0] * x + velocity[2] * z;
    const command = [Math.cos(relative), Math.sin(relative), lateral];
    const invalid = !command.every(Number.isFinite);
    return {
        command,
        raceCommand: option.race
            ? ([option.race.target * command[0], option.race.target * command[1], 0] as const)
            : undefined,
        invalid,
        reward: option.race
            ? undefined
            : ((Number.isFinite(forward) ? forward : 0) +
                  Number(healthy && !invalid) -
                  0.5 * action.reduce((s, a) => s + a * a, 0)) /
              3,
        outside: option.lateralBound !== undefined && Math.abs(lateral) > option.lateralBound,
    };
}
