import { setDefaultTimeout } from "bun:test";
import { shallot } from "@dylanebert/shallot/bun";
import { plugin } from "bun";

// To end a hang. A busy machine makes a test slow without making it wrong.
setDefaultTimeout(10_000);
plugin(shallot({ root: import.meta.dir }));
