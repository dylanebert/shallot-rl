// Installs the pinned CUDA redistributables (cuda.json) into one prefix, verified by sha256.
// The prefix is shared across checkouts; the build links against it and records it as rpath.
import { existsSync, mkdirSync, renameSync, rmSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import manifest from "../cuda.json";

export const prefix = join(
    process.env.SHALLOT_RL_CUDA_HOME ??
        join(process.env.XDG_CACHE_HOME ?? join(homedir(), ".cache"), "shallot-rl-cuda"),
    manifest.release,
);

async function run(command: string[]) {
    const child = Bun.spawn(command, { stdout: "inherit", stderr: "inherit" });
    if ((await child.exited) !== 0) throw new Error(`${command[0]} failed`);
}

export async function install() {
    const done = join(prefix, ".complete");
    if (existsSync(done)) return prefix;
    if (process.platform !== "linux" || process.arch !== "x64")
        throw new Error("The CUDA learner builds on linux-x86_64 only");
    const staging = `${prefix}.partial`;
    rmSync(staging, { recursive: true, force: true });
    mkdirSync(staging, { recursive: true });
    for (const [name, component] of Object.entries(manifest.components)) {
        const archive = join(staging, `${name}.tar.xz`);
        console.log(`${name} ${component.version}`);
        await run(["curl", "-fsSL", "-o", archive, manifest.base + component.path]);
        const hash = new Bun.CryptoHasher("sha256");
        hash.update(await Bun.file(archive).arrayBuffer());
        if (hash.digest("hex") !== component.sha256) throw new Error(`${name}: sha256 mismatch`);
        await run(["tar", "-xJf", archive, "-C", staging, "--strip-components=1"]);
        rmSync(archive);
    }
    await Bun.write(join(staging, ".complete"), `${manifest.release}\n`);
    rmSync(prefix, { recursive: true, force: true });
    renameSync(staging, prefix);
    return prefix;
}

if (import.meta.main) console.log(await install());
