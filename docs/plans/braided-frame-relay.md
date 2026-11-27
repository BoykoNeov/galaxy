# Braided frame relay — the movie pipeline's CPU tail, and the spiral's look

Session record, 2026-09-05. The ask: *"improve project visuals/performance;
if not all work can be done in this session, write a detailed plan for it that
can be executed by a lesser model."* This doc is both: what landed (with the
measured numbers) and, at the end, the step-by-step plan for what did not.

## Where the time went — measured first

The S2 measurement (`unfurling-argent-arms.md`) said the 120k movie was
frame-prep-bound (~3 h of O(N²) kNN). H1 replaced that with a kd-tree; nobody
had re-measured. So the session opened by re-measuring, on the production box,
in release:

| stage (120k `spiral`, FULL 1280×720) | before | 2026-09-05 |
| --- | --- | --- |
| `prepare` per snapshot (`disk-scaling --render-probe`) | 176 s | **0.1 s** (7 s for 61 snapshots) |
| `prepare`, 25 retained S0 snapshots through the real pipeline | — | 4.0 s |
| GPU splat render per frame | 6–10 ms | 10 ms |
| **rendered + graded** per frame, serial loop (193 frames) | — | **3.56 s** (686.8 s total) |
| `regrade` alone, 193 retained EXRs | — | 4 m 58 s = **1.55 s/frame** |

So the pipeline was no longer prep-bound — it was **grade-bound**, by two
orders of magnitude over the GPU work it wraps: EXR write → EXR read → bloom →
local tone (a 193-tap separable Gaussian at σ = 32 px, twice over 0.9 Mpx) →
16-bit PNG deflate, all single-threaded, all serialised behind the render of
the next frame. A 481-frame FULL movie spent ~12 min in that loop on a 16-core
box using one core. The `render-probe` never saw it because it times
`render_frame` alone; the "render 6 ms/frame → 3 s" column in S2 was true and
irrelevant.

## What landed

All TDD: red gates committed first (`159eb07`), then the implementation.

| Item | Where | Gate | Measured |
| --- | --- | --- | --- |
| `FrameSink` — bounded worker pool for the per-frame CPU tail | `xtask/src/frame_sink.rs`, `tests/frame_sink.rs`; wired in `run_movie` and `regrade` | every item once; job errors surface with their message (finish AND fail-fast submit); pool really overlaps; 0 workers clamps to 1 | 193-frame FULL movie (idle box): **686.8 s → 57.2 s** (12×); 9-frame look-dev 12.6 s → 1.2 s; 3-frame regrade 3.9 s → 1.1 s |
| `[look] exposure` — the movie-grade exposure knob | `spec.rs` (`LookSpec::exposure` → `Scenario::exposure`), `run_movie` `GradeConfig` | absent = `None` = 1.0 bit-identical; declared maps verbatim; 0 / negative / nan / inf rejected naming the knob | needed for the bake below: a palette scale is NOT an exposure (the SF compression proxy lerps toward an absolute blue-white) |
| `grade_pixels` / `grade_to_png` — grade from the read-back `HdrImage`, no EXR round trip | `grade/src/lib.rs`, `tests/grade_pixels.rs`; `grade_file` now delegates | PNG **byte-identical** to `grade_file` on the same frame (bloom + local on); size mismatch and bad config are `Config` errors | — |
| Shared wgpu device in `galaxy-render` (H10) | `render/src/context.rs`; `Renderer::new` uses it | two `Renderer::new()` ⇒ exactly one device created | `cargo test -p galaxy-render` in parallel: 4/4 clean (was 4/4 flaking) |
| N3 — S2 prep column re-measured | `HURDLES.md` H1, S2 table note | — | 176 s → 0.1 s per snapshot |

**Byte-identity, checked end to end, not just in the unit gate.** The same
9-frame look-dev scenario rendered by the old serial binary and the new pooled
one gives identical PNGs for all 9 frames, and `regrade` of the same 3 EXRs
gives identical PNGs. The EXR *files* differ in bytes (same size, first
difference after the header, same decoded pixels — regrading both sets
identically gives identical PNGs): the `exr` crate compresses chunks on its own
thread pool and lays them out in completion order. That was already true of
the serial writer; it is chunk order, not content.

**Where the remaining time is.** With the pool, the 193-frame movie is
throughput-bound on the *grade tail*, not the render thread: `render thread
42.9 s` on the bright candidate look was the render thread blocking on
backpressure, and the same movie at the baked (dim) look ran `render thread
8.6 s` — the 16-bit PNG deflate is content-dependent (a bright, noisy frame
compresses several times slower than a mostly-black one). 15 workers on 8
physical cores (16 logical) gave ~7× on the tail, which is the physical-core
count; the blur is memory-bound. So P1 below (in-frame blur parallelism) buys
less on a long movie than on a single frame, and the honest next lever for a
long movie is the *cost* of the tail — P1b.

**Design notes.**
- Workers = cores − 1 (one stays with the render thread), queue bound = 2×
  workers frames: a 720p `HdrImage` is ~15 MB, so the bound is what stops a
  long movie holding every frame while the CPU catches up. `regrade` uses all
  cores (no render thread).
- The render loop's `emit` closure now only renders and `submit`s; the
  `mid-frame sanity` flux print still happens on the render thread from the
  same image. `sink.finish()` runs before ffmpeg so every frame is on disk or
  the first failure aborts the movie.
- `grade_file` (EXR → PNG) is unchanged in behaviour and still the `regrade`
  path; it is now `read EXR → grade_to_png`, one code path for the arithmetic.

## The spiral's look — what the retained 120k frames actually show

With the pipeline fast enough to iterate (a 25-snapshot, 193-frame FULL movie
from retained snapshots now takes ~1–2 min instead of 12), the shipped
`spiral` preset was rendered at FULL from S0's retained 120k snapshots
(`M:\claud_projects\temp\s0_n120k`, steps 0–2400 every 100). Verdict: **the
shipped look does not show the spiral S0 measured.** Three separate causes,
each confirmed by an A/B in `M:\claud_projects\temp\perf_2026-09-05\`:

1. **The 80k dark-halo dots drown the 40k-particle disk.** The halo palette
   entry is dim (0.05) but there are twice as many of them and they cover the
   whole frame; the disk reads as a bright blob inside a dot cloud. Hiding
   the halo (palette `[0, 0, 0]`) is the single biggest change — dark matter
   does not shine, and the other presets' "dim halo" convention was a choice
   for encounters where the halo's *shape* is part of the story.
2. **The core saturates to a flat white sheet.** Peak pixel 244 at exposure
   1.0; `[look.local_tone] strength = 2` at σ = 32 px cannot recover it and,
   worse, flattens exactly the ~100 px-scale surface-density features an arm
   is. Regrading at 0.03× exposure (equivalently palette × 0.03) brings the
   bar out; local tone should be *off* for this preset.
3. **The arms are a 10–40 % surface-density modulation on 40k particles.**
   A face-on histogram of the disk particles, divided by its own azimuthal
   mean (`hist/resid_2400.png`), shows a bar plus a faint, patchy trailing
   S — exactly the "flocculent recurrent transient" S0's numbers described.
   With `max_splat_px = 2` every particle is a distinct dot and the eye sees
   shot noise; the modulation only reads once splats overlap into a smooth
   field (≈ 3–4 px caps, or uncapped ~0.03 world units).

None of this contradicts S0: the arms are *measurable* at 3.6–13× the noise
floor and *faint*. The honest hero shot of a stars-only 40k disk is a strong
bar with faint flocculent arms; the sharp blue arms of the original ask are
S3's (gas + star formation), as the plan already said.

**What was baked (2026-09-05, `xtask/scenarios/spiral.toml`):** halo palette
`[0, 0, 0]`, `exposure = 0.03` (the new `[look]` knob), `[look.local_tone]`
removed, `max_splat_px = 3.0`. Rendered from the 25 retained snapshots in
58 s (`lookdev\baked\`): a resolved disk of stars around a bright bar, no
halo fog, no white sheet; the arms are not visually distinct — the residual
map says they are a 10–40 % modulation and the render is now faithful to
that. Palette hue, ramps and rig are unchanged (still S4's). The A/B
candidates (`fullA_cap3` = the same look at exposure 1, then regraded;
`fullB_s003` = uncapped 0.03-world splats, softer and dimmer, rejected as a
smooth blob) are retained beside it.

## Next steps — the executable plan

Each step is self-contained, TDD where there is code, with the gate and the
expected number written down so the executor can tell done from not-done.
Do them in order; none needs a design decision.

### Status, 2026-11-27 — P1 + P3 landed, P2 skipped, P6 parked

Measured on the same box, release, every run at below-normal priority, A/B
pairs alternated back to back (only the deltas are meaningful). The 193-frame
runs re-render the 25 retained S0 snapshots (`--reuse-snapshots`) under the
baked `spiral` preset and under `lookdev\v1_nohalo_cap6.toml` (the local-tone
look: bloom + local 2/32).

| measurement | before | after P1 |
| --- | --- | --- |
| single-frame regrade, bloom + local tone (`frame_00150.exr`) | 0.89 s | **0.39 s** |
| single-frame regrade, bloom only | 0.47 s | 0.37 s |
| single-frame regrade, neither (EXR read + tonemap + deflate + process) | 0.31 s | 0.30 s |
| 193 frames, baked `spiral` (mean of 3) | 8.7 s | 8.3 s |
| 193 frames, local-tone look (mean of 3) | 15.2 s | 15.0 s |

(The 193-frame `spiral` movie now measures ~8 s "rendered + graded" — the
pre-P1 binary of this session, same retained snapshots. The September log
`lookdev\baked.log` shows **49.8 s for that same stage** (render thread 8.6 s,
so the render side matches today's 6–7 s; the tail is what was ~6× slower),
and that box was recorded as idle. Not reproduced; cause not investigated. The
rustc toolchain moved to 1.100 in between; the `Cargo.lock` crate versions for
the grade path did not.)

- **P3 landed** (`a4641cb`). The tail split, first reading: EXR write 5–7
  worker-s against 108–215 worker-s of grade+PNG over 193 frames — **3–6 %**.
- **P2 skipped** by its own rule (EXR < 20 % of the tail). The disk-space
  argument (≈ 8 MB of EXR per 720p frame) is real but not a speed one; build
  `--no-exr` when a run is short of disk, not before.
- **P1 landed** (`428d2d4` oracle, `6ad694b` implementation). Besides the two
  blurs, `reduce`/`expand`, the up-add and mix loops, the flux sort
  (`par_sort_unstable_by(total_cmp)` gives the identical sorted vector; the f64
  sum stays serial) and the tonemap pack are row-parallel. No honest red test
  existed — an oracle copied from the serial code passes against the serial
  code — so the oracle went in first as a characterization gate, mutation-
  checked (reversing the blur's tap order fails it). End to end: the 3
  retained `ab\exr` frames regrade byte-identical to `ab\base\`, and both
  193-frame movies give 0 differing PNGs against the pre-change binary. Long
  movies did not slow down: the 15 frame workers and the in-frame tasks share
  rayon's global pool; nothing on the render thread uses rayon.
- **What the tail is now.** In long movies the cores were already full, so P1
  moved nothing there; the cost that remains is the *work*: the local-tone
  look spends ~1.1 worker-s/frame against ~0.6 for the spiral (bloom only),
  i.e. local tone is ~45 % of a local-tone movie's tail. That is P1b's target
  (~15 s → ~9 s on this 193-frame movie, an estimate). In a single frame P1
  already made local tone nearly free (0.02 s), so P1b only pays on long
  movies.
- **P6 parked — the premise was half wrong.** Dropping zero-emission splats
  at upload keeps RGB bit-identical (0 of 193 frames differ, ~4 % faster on
  the spiral, 3/3 runs), but the splat fragment shader writes `vec4(emissive ·
  g, g)` — it accumulates the kernel *coverage* `g` into alpha whether or not
  the splat emits. So a black splat is not a no-op in A, and P6 changes the
  alpha channel of every retained EXR (the gate written for it,
  `black_rows_do_not_change_*`, fails on the old code in A only). Nothing in
  the pipeline reads A (grade drops it), and coverage of invisible particles
  is arguably wrong anyway, but it is an output change → user's call.
  (Decided 2026-11-27: landed, see below.)

### Status, 2026-11-27 (later) — P5 + P6 landed (user's call)

- **P6:** `render.rs::gpu_splats` drops zero-emission rows at upload;
  `render/tests/black_splats.rs` pins "black rows ≡ rows deleted" (stars
  ortho + perspective, all-black ≡ empty, gas + scatter + shadows). EXR
  alpha changes (black splats no longer add coverage); RGB does not.
- **P5:** `max_splat_px` and `[look.local_tone] radius` are pixels *as seen
  at QUICK 360p*; `spec.rs::build_scenario` multiplies them by
  `resolution_scale(height)` = height/360 (QUICK ×1, FULL 720p ×2).
  `spiral` rewritten 3.0 → 1.5 (FULL unchanged, QUICK now 1.5 px);
  `gasrich` / `gasrich-sf` keep 2.0 / local 2.0, so their FULL renders now
  draw a 4 px cap and blur at 64 px. `regrade --local-radius` stays literal
  (pass 64 on FULL EXRs); bloom is not scaled (tuned at 720p).
- **End-to-end check:** the 193-frame FULL `spiral` re-rendered from the 25
  retained S0 snapshots with both changes: **0 of 193 PNGs differ** (byte
  compare) from the September `lookdev\baked\frames`.
- P1b still awaits a user call.

### P1 — Parallelise the local-tone and bloom blurs inside one frame

**Why.** The pool spreads *frames* across cores; a single frame is still
~1.5 s of one core, which is what a single-frame render, the `temp-demo` /
`volume-demo` contact sheets and the regrade of a short movie pay. Inside
`grade`, the cost is the separable Gaussian: `local::blur_scalar` (rows then
columns, 6σ+1 taps) and `bloom::blur`.

**How.** Row passes are independent per row and column passes independent
per column. Add `rayon` to `grade/Cargo.toml` (`rayon = { workspace = true }`)
and use `par_chunks_mut(w)` over output rows in the row pass and
`par_chunks_mut(w)` over output rows in the column pass (each output row
gathers from `rows[s*w..]` with `s = reflect(y + j − r, h)`, so the column
pass is also row-parallel — do NOT parallelise across `j`, that would race
the accumulation). Keep the per-pixel arithmetic and the accumulation order
over `j` exactly as they are: the result must stay **bit-identical**.

**Gates (red first).**
- `grade/tests/local.rs`: new test `blur_is_bit_identical_to_serial_reference`
  — copy today's `blur_scalar` into the test as `reference_blur`, run both on
  an LCG image 97×61 with σ = 7, assert `assert_eq!` on every `f32` (bits, via
  `to_bits()`), and the same for `bloom::blur` through `bloom()` with
  `levels = 3`. This is the same "brute reference stays as the oracle" pattern
  H1 used.
- `local_operator_recovers_blob_structure` and every bloom test stay green
  untouched.
- Timing: `regrade` of the 3 retained EXRs in
  `M:\claud_projects\temp\perf_2026-09-05\spiral_full_reuse\ab\exr` with the
  base settings — expect the per-frame cost to drop from ~1.5 s toward
  ~0.3 s on 16 cores (the PNG deflate, ~0.2 s, is the serial remainder).

### P2 — Drop the EXR write from the hot path when nobody asked for it

**Why.** `write_exr` is 8 MB of ZIP-compressed float per 720p frame. The EXR
layer exists so frames can be regraded without re-rendering (M6a), which is
valuable — but not on every render. With the pool it is off the critical
path already, so this is a smaller win than P1: measure first with the
per-phase timing below; skip P2 if EXR write is < 20 % of the tail.

**How.** Add `--no-exr` to the movie CLI (`xtask/src/main.rs`, parsed beside
`--reuse-snapshots`); when set, the sink job skips `write_exr`. Print a line
saying the EXR layer was skipped so a later `regrade` failing to find frames
is explained.

**Gates.** A `main.rs`-level parse test is not available (the CLI parse is
inline); gate it end to end instead: run the 9-frame look-dev
(`M:\claud_projects\temp\perf_2026-09-05\lookdev\v1_nohalo_cap6.toml`
with `--reuse-snapshots --no-exr`) and check `exr/` is empty while `frames/`
holds 9 PNGs byte-identical to the retained `v1_nohalo_cap6/frames/`.

### P3 — Per-phase timing in the movie loop (render / exr / grade / png)

**Why.** This session had to reconstruct the profile from three separate runs.
`run_movie` already prints sim/prep/voxel/render phases; the render phase now
hides four sub-costs on two thread classes.

**How.** In the sink job, wrap `write_exr` and `grade_to_png` in
`Instant::now()` pairs and accumulate into two `AtomicU64` nanosecond counters
(captured by the closure via `Arc`). After `sink.finish()`, print
`grade tail: exr X s, grade Y s over N frames (Z workers)` alongside the
existing line. Pure diagnostic; no gate beyond the gate run staying green and
the line appearing in a QUICK `spiral` run.

### P1b — Make the local-tone surround cheap (not bit-identical — a look call)

**Why.** The σ = 32 px separable Gaussian is 2 × 193 taps over 0.9 Mpx per
frame and memory-bound; it is most of the ~1.5 s tail whenever
`[look.local_tone]` is on (every encounter preset). A surround that wide
carries no detail above ~1/(2σ) cycles/px, so computing it on a 4× downsampled
luminance (σ = 8, 49 taps, 58k px) and bilinearly upsampling is ~60× less
work and differs from the exact blur at the ~1e-3 level in the gain — invisible
after 16-bit quantisation in practice, but NOT bit-identical, so it changes
every local-tone golden and every retained movie's regrade.

**How.** Add `LocalToneConfig::surround_downsample: u32` (default 1 = today,
bit-identical); when > 1, box-reduce `lum` by that factor (average of k×k
blocks, reflect-padded edge), blur with σ/k, bilinear-upsample to full size,
then the existing gain path. Gate (red first): factor 1 is bit-identical to
today (`assert_eq!` bits); factor 4 on the blob test image gives a gain within
2e-3 of the exact surround everywhere; `local_operator_recovers_blob_structure`
passes at factor 4 as well. Bake `surround_downsample = 4` into the pipeline
default ONLY after a regrade A/B of the retained
`spiral_full_reuse\exr` frames (the base settings, exposure 1, local 2/32)
shows no visible difference at 1:1 — record the max per-pixel 16-bit delta in
the plan. This is the one item here that changes output; it is the user's call
to take, which is why it is not P1.

### P4 — Bake the FULL spiral look (S4 stage 1) — DONE 2026-09-05

**Status:** done, see "What was baked" above. Kept here so the recipe is
reusable for the next look revision.

**How.** Render the 25 retained snapshots through each candidate `.toml` in
`M:\claud_projects\temp\perf_2026-09-05\lookdev\` (`fullA_cap3.toml`,
`fullB_s003.toml`) with `--reuse-snapshots` (copy the `.snap` files into
`<out>/snapshots/` first — the movie reads them from there), then `regrade`
the winner's `exr/` at exposures 0.1 / 0.03 / 0.01 with `--tonemap aces` and
`--tonemap asinh --beta 0.2`, no `--local`. Look at frames 150–192 (t ≈ 37–48,
where S0 measured the cleanest trailing sweep). Pick the exposure that keeps
the bar unsaturated while the outer disk is still visible; bake it as a
palette scale (there is no `[look] exposure` key — the disk palette entry IS
the brightness multiplier; a regrade exposure of 0.03 ≡ palette
`[0.03, 0.0216, 0.0135]`). Delete `[look.local_tone]`, set `max_splat_px`
(3.0) or `splat_size` (0.03, uncapped) per the winner, halo palette `[0,0,0]`.
Update the preset header (it currently says LOOK KNOBS ARE PROVISIONAL —
keep the provenance paragraph, replace the provisional note with what was
chosen and where the A/B lives). The `xtask/tests/scenario_build.rs` preset
reproduction gates pin `disk`/`dm`/`cuspy`, not `spiral`, so no literal needs
changing — check with `cargo test -p galaxy-xtask` anyway.

### P5 — Resolution-relative look knobs (the pinprick deferral) — DONE 2026-11-27

**Why.** `max_splat_px` and `[look.local_tone].radius` are pixel-literal; the
docs at both knobs say FULL wants ~3× the QUICK value and nobody re-tunes.
Every FULL render so far has run with QUICK-tuned pixel values.

**How.** In `spec.rs`, keep the keys and their meaning at the QUICK reference
height, and scale them in `run_movie` when building `RenderConfig` /
`GradeConfig`: `scale = s.height as f32 / QUICK_H as f32` (exactly 1.0 for
QUICK, 2.0 for FULL 720p), `max_splat_px * scale`, `local.radius * scale`.
Document at the knobs that pixel values are *as seen at 360p*. Because QUICK
scales by exactly 1.0 the QUICK goldens are unchanged; FULL output changes,
which is the point — say so in the DESIGN.md bullet.

**Gates (red first).** In `xtask/src/lib.rs` add
`pub fn resolution_scale(height: u32) -> f32` and a unit test: 360 → 1.0
exactly, 720 → 2.0 exactly, 1080 → 3.0. In `xtask/tests/scenario_build.rs`
add a test that a scenario with `max_splat_px = 2.0` builds a FULL
`RenderConfig` with `max_splat_px == 4.0` and a QUICK one with `2.0` (find
how the existing tests build a `Scenario` from a TOML string and reuse it).
Then re-run the `spiral` P4 look at FULL — the baked cap was chosen at 720p,
so divide it by 2 when this lands (a 3 px FULL cap becomes `1.5` in the
file), and note that in the preset header.

### P6 — Skip zero-brightness splats before upload — DONE 2026-11-27

**Why.** With the halo hidden, 80k of the spiral's 120k splats are black. The
GPU draws them anyway (10 ms/frame is cheap, so this is a tidy-up, not a
win — do it last or not at all). `GasSplats::Hidden` relies on frame rows
staying aligned across subframes, so the filter must happen at upload time in
`render_frame_with_gas`, not in `prepare`.

**Gate.** Golden render tests in `render/tests/` stay bit-identical (a black
splat adds exact +0.0 under additive blending, so dropping it cannot change a
pixel); add a test that a frame with half its splats at zero brightness
renders identically with and without them.

### Not planned here (recorded so it is not re-derived)

- The sim is now the bottleneck again (28–39 min at 120k, ~71 min at 200k);
  H6 says the GPU is slower there. Nothing cheap remains on the CPU tree path
  that S2 did not already measure.
- The hydro presets (`gasrich*`) have their own render-side items (F2 gas
  texture reuse across subframes, F4 sliding grid window) in
  `settling-cinder-vigil.md`; the sink makes F2 less urgent (texture upload
  is on the render thread, ~10 ms class) — re-measure with P3 before doing it.
- Sharper arms need gas + star formation (S3) or more disk particles (N1b),
  not look knobs. The look-dev above is the ceiling of what stars-only 40k
  can show.
