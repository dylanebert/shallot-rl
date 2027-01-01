/** A command's `--name value` options. */
export function commandFlags(args: string[]) {
    function text(name: string, fallback: string): string {
        const at = args.indexOf(`--${name}`);
        if (at < 0) return fallback;
        const value = args[at + 1];
        if (!value || value.startsWith("--")) throw new Error(`Missing --${name} value`);
        return value;
    }
    function integer(name: string, fallback: number, least = 1): number {
        const value = Number(text(name, String(fallback)));
        if (!Number.isSafeInteger(value) || value < least) throw new Error(`Invalid --${name}`);
        return value;
    }
    return { text, integer };
}
