import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

/** The benchmark's PID in the rows below; nothing runs under it. */
export const BENCH = 4242;
/** A row's fields for the benchmark at work. */
export const own = `${BENCH} C 90`;

/** An `nvidia-smi` of the test's own, in a directory to put first on the path. */
export function fakeMonitor() {
    const dir = mkdtempSync(join(tmpdir(), "gpu-monitor-"));
    /** Puts an `nvidia-smi` on the path whose monitor prints a row a second, its clock run ahead so none is waited for. */
    function monitor(rows: (second: number) => string[], then = "exec sleep 60") {
        const began = Date.now() - 2000;
        const lines = Array.from({ length: 12 }, (_, second) => {
            const at = new Date(began + second * 1000);
            const two = (n: number) => String(n).padStart(2, "0");
            const date = `${at.getFullYear()}${two(at.getMonth() + 1)}${two(at.getDate())}`;
            const clock = [at.getHours(), at.getMinutes(), at.getSeconds()].map(two).join(":");
            return rows(second).map((row) => ` ${date} ${clock} 0 ${row} 2 - - - - client`);
        }).flat();
        const file = join(dir, "nvidia-smi");
        writeFileSync(join(dir, "rows"), `# gpu pid\n${lines.join("\n")}\n`);
        // Under gpu-run the benchmark is the monitor's sibling, waiting in bash for its start.
        const bench = `if [ "$SIBLING" ]; then until pid=$(pgrep -P $PPID bash); do :; done; fi`;
        const print = `sed "s/ ${BENCH} / \${pid:-${BENCH}} /" "${dir}/rows"`;
        writeFileSync(file, `#!/bin/sh\n${bench}\n${print}\n${then}\n`);
        chmodSync(file, 0o755);
    }
    return { dir, monitor, remove: () => rmSync(dir, { recursive: true, force: true }) };
}
