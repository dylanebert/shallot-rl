import { antTask } from "./ant-task";
import { op3Task } from "./op3-task";

export type ForwardReward = {
    /** Course direction in radians from world +X toward +Z. Defaults to +X. */
    heading?: number;
    /** Maximum sideways displacement from the episode's spawn, in world meters. */
    lateralBound?: number;
    race?: { target: number; start: number };
};

export function raceCommand(target: number, facing: ArrayLike<number>, heading: number) {
    // The joystick's positive lateral axis is -Z when facing world +X.
    const [cos, sin] = courseCommand(facing, heading, 0);
    return [target * cos, target * sin, 0] as const;
}

const ant = antTask();
export const forwardYawNoise = ant.angleNoise;

const op3 = op3Task();
const healthyHeightFraction = op3.fall.height / op3.root[1];

export function forwardMinimumHeight(standingHeight: number) {
    return healthyHeightFraction * standingHeight;
}

export function forwardParameters(
    options: ForwardReward | undefined,
    distinctEndReasons: boolean,
    minimumHeight: number,
) {
    const [x, z] = forwardAxis(options ?? {});
    return Float64Array.of(
        Number(options !== undefined),
        options?.heading ?? 0,
        x,
        z,
        options?.lateralBound ?? -1,
        forwardYawNoise,
        ant.surviveReward,
        ant.controlWeight,
        Number(distinctEndReasons),
        minimumHeight,
        ...(options?.race ? [options.race.target, options.race.start] : []),
    );
}

export function forwardReward(speed: number, healthy: boolean, action: ArrayLike<number>) {
    let effort = 0;
    for (let i = 0; i < action.length; i++) effort += action[i] ** 2;
    // A failed sensor may leave no measurable velocity on the terminal frame.
    const measured = Number.isFinite(speed) ? speed : 0;
    return (
        measured * ant.surviveReward +
        Number(healthy) * ant.surviveReward -
        ant.controlWeight * effort
    );
}

export function forwardAxis(options: ForwardReward) {
    const heading = options.heading ?? 0;
    return [Math.cos(heading), Math.sin(heading)] as const;
}

export function forwardProjection(axis: readonly [number, number], x: number, z: number) {
    return axis[0] * x + axis[1] * z;
}

export function courseCommand(facing: ArrayLike<number>, heading: number, sideways: number) {
    const angle = Math.atan2(facing[2], facing[0]) - heading;
    return [Math.cos(angle), Math.sin(angle), sideways];
}

export function outsideLateralBound(options: ForwardReward | undefined, offset: number) {
    return options?.lateralBound !== undefined && Math.abs(offset) > options.lateralBound;
}

export function sidewaysProjection(axis: readonly [number, number], x: number, z: number) {
    return axis[0] * z - axis[1] * x;
}
