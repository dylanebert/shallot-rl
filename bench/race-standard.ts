import { berkeleyTask } from "../src/berkeley-task";
import { loadPolicy, type RunnerPolicy } from "../src/cpu-policy";
import { GO1_RESULT_LAYOUT } from "../src/go1-layout";
import { go1Task } from "../src/go1-task";
import { OP3_FRAME, op3Task } from "../src/op3-task";
import { runStandardBerkeley } from "../src/standard-berkeley";
import { runStandardGo1 } from "../src/standard-go1";
import { runStandardOp3 } from "../src/standard-op3";
import { BERKELEY, GO1, OP3 } from "../src/task";
import { type CourseEpisode, summarizeCourseEpisodes } from "../src/training-backend";

const [body, ...args] = Bun.argv.slice(2);
const options = new Map<string, string>();
for (let i = 0; i < args.length; i += 2) {
    const [flag, value] = [args[i], args[i + 1]];
    if (
        !["--checkpoint", "--joystick", "--episodes"].includes(flag) ||
        !value ||
        value.startsWith("--")
    )
        throw new Error(`Invalid option: ${flag}`);
    options.set(flag, value);
}
const joystick = options.get("--joystick");
const checkpoint = options.get("--checkpoint");
const episodes = Number(options.get("--episodes") ?? 10);
if (joystick && checkpoint) throw new Error("Choose --checkpoint or --joystick, not both");
if (!Number.isSafeInteger(episodes) || episodes < 1) throw new Error("Invalid episode count");
const path = joystick ?? checkpoint;
const policy = path ? await loadPolicy(path) : undefined;
if (checkpoint && !policy?.forwardReward?.race) throw new Error("Expected a race checkpoint");
if (joystick && policy?.forwardReward) throw new Error("Expected a joystick checkpoint");
const scale = policy?.scale ?? (body === "op3" ? 1.83 : 1);
const config =
    body === "go1"
        ? { run: runStandardGo1, spec: GO1, task: go1Task() }
        : body === "op3"
          ? { run: runStandardOp3, spec: OP3, task: op3Task(scale) }
          : body === "berkeley-humanoid" || body === "berkeley"
            ? { run: runStandardBerkeley, spec: BERKELEY, task: berkeleyTask() }
            : undefined;
if (!config) throw new Error("Expected go1, op3 or berkeley-humanoid");
if (
    policy &&
    (policy.shape.actions !== config.spec.actions ||
        policy.shape.observations !== config.spec.observations)
)
    throw new Error("Checkpoint dimensions do not match the body");
const { run, task, spec } = config;
const timeLimitSeconds = task.episodeSteps * ("controlDt" in task ? task.controlDt : task.dt);
const { start } = task.raceCurriculum;
const target = policy?.forwardReward?.race?.target ?? start;
const forwardReward = policy?.forwardReward ?? { race: { target, start } };

async function evaluate(actions: RunnerPolicy["actions"]) {
    const measured: CourseEpisode[] = [];
    await run({ actions, scale, forwardReward }, episodes, 0, () => {}, true, undefined, {
        courseEpisode: (...episode) => {
            measured.push(episode);
        },
    });
    if (measured.length !== episodes)
        throw new Error(`Expected ${episodes} episodes, measured ${measured.length}`);
    return summarizeCourseEpisodes(measured, timeLimitSeconds);
}

const started = performance.now();
const zeroAction = await evaluate(() => new Float32Array(spec.actions));
const tracking = policy
    ? await evaluate((observation) => {
          if (!joystick) return policy.actions(observation);
          const adapted = Float32Array.from(observation);
          if (body === "op3") {
              for (let offset = 6; offset < adapted.length; offset += OP3_FRAME)
                  adapted.set([target, 0, 0], offset);
          } else
              adapted.set([target, 0, 0], body === "go1" ? GO1_RESULT_LAYOUT.observations - 3 : 9);
          return policy.actions(adapted);
      })
    : undefined;
console.log(
    JSON.stringify({
        body,
        scale,
        target,
        episodes,
        zeroAction,
        tracking,
        wallSeconds: (performance.now() - started) / 1000,
    }),
);
if (joystick && tracking && zeroAction.episodeReward >= tracking.episodeReward)
    process.exitCode = 1;
