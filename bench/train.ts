import { hostLoad } from "./load";

let invalid = false;
function load() {
    const value = hostLoad();
    console.log(JSON.stringify({ load: value }));
    invalid ||= value.competingCpu > 100;
    return value.competingCpu;
}
if (load() > 100) throw new Error("Load gate refused start");
const timer = setInterval(load, 60000);
const child = Bun.spawn(["bun", "run", "cli", "train", "cartpole", ...process.argv.slice(2)], {
    stdout: "inherit",
    stderr: "inherit",
});
const status = await child.exited;
clearInterval(timer);
load();
console.log(
    status !== 0 ? `Training failed (exit ${status})` : invalid ? "Run INVALID" : "Run valid",
);
process.exitCode = status || (invalid ? 1 : 0);
