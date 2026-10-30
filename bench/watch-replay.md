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

## Orthographic and live-control correction

The camera now looks along the rail normal with no perspective. A canvas ResizeObserver fits the centered row to the viewport width with a 12% margin, subject to a minimum vertical extent for the upright pole. The Node playback test checks CameraMode.Orthographic and projects every recorded world's rail endpoints and upright pole bounds at 16:9 and 9:16. Changing the camera to perspective made the test fail (`/tmp/rl-red-ortho.log`, exit 1); the mutation was restored.

Playback state has a separate test: Live is visible only behind a growing record, returning to the edge resumes following, and completion hides it. Removing the growing condition made it fail (`/tmp/rl-red-live.log`, exit 1); the mutation was restored. The writer marks the initial header incomplete and rewrites it complete after the final drain; the watch endpoint reports that state on each poll. Legacy headers without this field are treated as complete. An interrupted/crashed writer that never finalizes its header remains incomplete, rather than guessing completion from a pause in growth. These two header writes are outside the measured stepping/draining boundary; the recorder and its hot path are unchanged, so the recording throughput evidence above stands.

Final checks: `bun check` (283 files, no type errors), `bun run lint` (19 files, no fixes), `bun run test` (7 pass, 0 fail, 1886304 assertions), including Node's 605 frames × 2 worlds × 3 poses equal to the record.

Browser scripts `/tmp/rl-live-browser.ts` and `/tmp/rl-ortho-capture.ts` used the real 1200-step `/tmp/cartpole-ortho.slrl` rollout. They checked Live hidden at the edge, visible after scrubbing back during growth, following from 605 to 1200 frames after Live, hidden on completion, and pause/scrub/resume. The latter captured `artifacts/cartpole-replay.png` during playback at 1440×900 with no page errors. No pre-land check was run.

UI inventory: kept the collapsible Cartpole · replay title to identify the subject and let the viewer uncover the scene; Playback's Play/Pause to stop and inspect motion; Step slider with current step and total length as the sole recording position; conditional Live to return to the newest recorded step; transient loading/error output so a blank scene has a reason; world number to distinguish simulations; episode and episode step to locate resets; reward to see task performance. Removed Frame (duplicate recording position), Follow live (an unexplained persistent mode), each world's duplicate global step, and normalized action (an opaque unitless policy value unnecessary for watching motion). Each world's episode position now reads “episode E, step S”. The screenshot remains for the person's judgment, not a claim of visual acceptance.

### Full pole clearance correction

The next visual review found that a fallen pole could overlap its neighbor or reach the viewport edge. Spacing is now 6.6 m: each world's conservative horizontal half-extent is 1.8 m travel + 0.2 m cart half-width + 1 m pole + 0.045 m capsule cap, leaving a 0.51 m gap. Framing uses that full row extent with the same 12% margin, centers vertically on the rail at y=1, and includes the pole both above and below it. The extended Node test projects the bounds for carts at both limits with poles flat in either direction, straight down, and upright, at 16:9 and 9:16; it also checks projected neighboring extents are strictly separated. Against the previous spacing it failed with `full pole extents need a gap` (`/tmp/rl-red-full-pole.log`, exit 1), before the fix.

Per the person's correction, the slider's fixed 48 px output now shows only the current step, not the recording length; the previous inventory's position/length description is superseded. Other UI choices are unchanged. Fresh real-record playback capture at step 113, with fallen poles: `artifacts/cartpole-replay.png`. Browser pause/scrub/resume passed and no page errors were observed.

Checks after this correction: `bun check` (283 files, no type errors); `bun run lint` (19 files, no fixes); `bun run test` (7 pass, 0 fail, 1886304 assertions), including full-pole framing and 605-frame playback equality. Recording code is untouched. No pre-land check was run.

### Scene-anchored readouts

Read `/Users/dylan.ebert/kex/shallot/examples/world-ui/src/delivery.ts` as the positioning precedent. Each readout is now centered under its own rail, below even a hanging pole, instead of in the viewport corner. Browser text stays in DOM outputs but is placed through Shallot's public `worldToViewport`; its box and type size scale with the scene. Episode, episode step, and reward remain; “World N” is removed because position identifies the cart. A shared world-space readout rectangle feeds placement and the framing test. The minimum vertical framing extent now includes its bottom edge.

The Node framing test includes each readout rectangle's corners and separation from neighbors, for 1, 2, and 8 worlds at 16:9 and 9:16. Before increasing the vertical framing extent, it failed with `readout y inside viewport` (`/tmp/rl-red-readout.log`, exit 1). The existing full-pole checks and 605-frame playback equality still pass. Browser capture script `/tmp/rl-ortho-capture.ts` additionally checked actual DOM bounds at 1440×810 and 810×1440: inside the viewport, below the rail row, symmetric about their rail centers, no neighboring overlap, no text width overflow, and no World prefix. Fresh screenshot during real-record playback with fallen poles at step 118: `artifacts/cartpole-replay.png`; no page errors.

Final checks: `bun check` (283 files, no type errors), `bun run lint` (19 files, no fixes), `bun run test` (7 pass, 0 fail, 1886304 assertions). Recording code remains unchanged. No pre-land check was run.
