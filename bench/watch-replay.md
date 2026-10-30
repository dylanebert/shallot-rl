# Stage 5: watch and replay evidence

Mac only; no omarchy or pre-land check was run. The screenshot is for the person's judgment, not a claim of visual acceptance.

## Checks

```text
bun check
✓ No type errors in 281 files
bun run lint
Checked 17 files. No fixes applied.
bun run test
6 pass, 0 fail, 1886294 expect() calls (2.42s)
Node: 605 frames × 2 worlds × 3 poses equal the record
```

The added test captures 605 environment steps independently of the recorder, compares every recorded body/action/result byte, checks decoded positions/quaternions/actions/rewards, crosses the 600-step autoreset, drains five full rings plus a partial ring, and launches the page's actual scene in Node v26.12.0 with headless Dawn. Every entity's position (with its presentation offset) and quaternion equals the recorded pose at every frame after a world step. No physics is installed in the player.

### Red demonstrations

Each mutation below was applied alone, `bun test tests/record.gpu.test.ts` exited 1, and the source was restored before the next run. Logs from this work session are `/tmp/rl-red-<name>.log`. None of the mutations remain.

| Name | Broken behavior | Red assertion |
| --- | --- | --- |
| header | Serialize policy as `broken` | Parsed header differs from recorder header |
| length | Append four extra bytes to every drain | File length differs from 256 + 605 frames |
| ring-bodies | Copy body rows from source offset 4 instead of 0 | Recorded frame differs from independent snapshot |
| ring-actions | Copy actions from offset 4 | Same byte-for-byte assertion |
| ring-results | Copy results from offset 4 | Same byte-for-byte assertion |
| decode-position | Decode position one float late | Decoded position differs from raw record |
| decode-rotation | Decode quaternion one float late | Decoded quaternion differs from raw record |
| decode-action | Add 1 to decoded action | Decoded action differs from raw record |
| decode-reward | Add 1 to decoded reward | Decoded reward differs from raw record |
| ended | Always decode false | Frame 599 must end the episode |
| episode-step | Add 1 to decoded episode step | Frame 600 must have episode step 1 |
| scene-position | Add 1 m in scene pose application | Node: frame 0, world 0, body 0 position |
| scene-rotation | Add 1 to scene quaternion w | Node: frame 0, world 0, body 0 rotation |

Separately, the Node playback runner was given a real record cut to 604 complete frames; it exited 1 with `604 !== 605` (`/tmp/rl-red-node-count.log`). Initial implementation runs also failed on a missing MeshPlugin and then missing Node WebGPU globals; the passing runner installs Dawn through Shallot's public `webgpu` export and includes MeshPlugin.

## Recording throughput

Command: `bun --preload ./bench/preload.ts bench/recording.ts`.

Host COMP-KH9RDKWXK7, Apple M4 Max, Darwin 25.6.0, macOS 26.7 build 25G229, Metal 3, Bun 1.4.3; Shallot 0.10.2, webgpu 0.6.2 and physics pinned at `7ed51892da5a64f19532b5d9f08f4085d2c571ea` (the existing lockfile). Adapter `apple / metal-3 / apple-m4-max`, real Dawn Metal device. 2048 worlds, 10200 measured steps per condition, GPU random policy seed 0, four recorded worlds, 120-step ring. At least two seconds warmup per condition before the alternating pairs.

Asynchronous end-to-end boundary includes policy, environment encoding and submission, and batch completion. Recording additionally includes ring copies, staging/map, CPU byte copy and append to a real file. Both conditions wait at 120-step batch boundaries. Initial reset/compilation and file open/header/close are excluded. No per-step readback; timing includes each batch's host work, not just GPU pass time.

| Pair / order | Off ms | On ms | Off world-steps/s | On world-steps/s | On/off throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 off/on | 1579.699 | 1603.740 | 13,223,785 | 13,025,556 | 98.501% |
| 1 on/off | 1584.798 | 1613.536 | 13,181,234 | 12,946,469 | 98.219% |
| 2 off/on | 1580.108 | 1613.683 | 13,220,364 | 12,945,297 | 97.919% |
| 3 on/off | 1587.630 | 1627.723 | 13,157,725 | 12,833,635 | 97.537% |

All four pairs meet the >=95% bar. Raw session output: `/tmp/rl-record-bench.log`. Task differences remain 60 Hz/four substeps and no joint damping; this comparison is the same Shallot environment on both sides, not another Playground comparison.

## Browser and screenshot

Real rollout generated with:

```sh
bun run cli run cartpole --steps 1200 --record /tmp/cartpole-stage5-full.slrl
bun run cli watch /tmp/cartpole-stage5.slrl --port 3105
```

The watched file initially contained the first 605 frames of that rollout. A Playwright Chromium smoke run (headless, `--enable-unsafe-webgpu --use-angle=metal`, 1440×900) paused and scrubbed to frame 100, confirmed pause held, resumed and confirmed advance, followed to frame 604, appended 111 bytes and confirmed no partial frame was shown, then appended the remaining real rollout and followed to frame 1199. No page or GPU errors. It then scrubbed back and captured while playing. Session script: `/tmp/rl-browser-smoke.ts`.

Screenshot: [`../artifacts/cartpole-replay.png`](../artifacts/cartpole-replay.png). The first headless Chromium attempt without the Metal flag selected SwiftShader and lost its device; the Metal capture above succeeded. The app itself needs a WebGPU browser.

No brief correction was needed. The stage remains subject to the person's judgment of the page's look before stage 6.
