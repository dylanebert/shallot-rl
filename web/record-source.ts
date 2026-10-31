import { frameBytes, HEADER_BYTES, parseHeader, type RecordHeader } from "../src/record";

/** Random-access, bounded pose bytes. Completed records need no further metadata polls. */
export class RecordSource {
    header!: RecordHeader;
    length = 0;
    complete = false;
    private chunks = new Map<number, Uint8Array>();
    private pending = new Set<number>();
    private get chunkFrames(): number {
        return Math.max(1, Math.min(240, Math.floor((1024 * 1024) / frameBytes(this.header))));
    }
    constructor(private readonly url: string) {}
    async refresh(): Promise<void> {
        if (this.complete) return;
        const response = await fetch(`${this.url}&offset=0&length=${HEADER_BYTES}`, {
            cache: "no-store",
        });
        if (!response.ok) throw new Error(`Record fetch: ${response.status}`);
        this.header = parseHeader(new Uint8Array(await response.arrayBuffer()));
        this.complete = response.headers.get("X-Record-Complete") !== "false";
        this.length = Math.floor(
            (Number(response.headers.get("X-Record-Bytes")) - HEADER_BYTES) /
                frameBytes(this.header),
        );
        // A growing tail chunk may have gained frames since the last metadata request.
        if (!this.complete) this.chunks.delete(Math.floor((this.length - 1) / this.chunkFrames));
    }
    frame(index: number): Uint8Array | undefined {
        const chunk = Math.floor(index / this.chunkFrames);
        const size = frameBytes(this.header);
        const bytes = this.chunks.get(chunk);
        const offset = (index % this.chunkFrames) * size;
        if (bytes && offset + size <= bytes.length) return bytes.subarray(offset, offset + size);
        return undefined;
    }
    async load(index: number): Promise<void> {
        const chunk = Math.floor(index / this.chunkFrames);
        if (index < 0 || index >= this.length || this.frame(index) || this.pending.has(chunk))
            return;
        this.pending.add(chunk);
        try {
            const size = frameBytes(this.header);
            const offset = HEADER_BYTES + chunk * this.chunkFrames * size;
            const response = await fetch(
                `${this.url}&offset=${offset}&length=${this.chunkFrames * size}`,
                { cache: "no-store" },
            );
            if (!response.ok) throw new Error(`Record fetch: ${response.status}`);
            this.chunks.set(chunk, new Uint8Array(await response.arrayBuffer()));
            while (this.chunks.size > 3) this.chunks.delete(this.chunks.keys().next().value!);
        } finally {
            this.pending.delete(chunk);
        }
    }
}
