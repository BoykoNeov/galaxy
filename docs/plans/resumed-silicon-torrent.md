# resumed-silicon-torrent — resume a stopped run, then make the long runs fast on the GPU

**Status: G1a–G1c DONE (2026-12-02); G1d measured; G1e (watchdog-safe GPU run commands) DONE; R parked; G2–G4 not started.** Written at the user's request while the
S3c bulge + gas full run (`unfurling-argent-arms.md`, "S3b + S3c") was projecting ~18–21 h
on the CPU with the RTX 5090 at 2 % use. Order: **R first** (small, protects every long
run that follows), **then G** (large, measurement-gated). Neither starts while the S3c
full run is still going — they would compete with it for the machine.

## Why

- A 120k-particle gas + star-formation run to t = 48 now costs a working day. If the
  process dies (reboot, update, a mistaken kill) every hour is lost: snapshots are saved
  every 40 steps, but the program can only start from step 0.
- The CPU path is already well used (S3c full run: ~12 of 16 threads busy on average,
  measured 2026-12-01). The GPU is the unused resource.

## Part R — resume from a saved snapshot

**Goal.** `galaxy-xtask <toml> <outdir> --resume` continues a stopped run from its last
complete snapshot and, at the end, renders the whole movie exactly as an unbroken run
would.

What the code already gives us (checked 2026-12-01):
- `State` (`core/src/state.rs`) is fully written to each `.snap`: positions, velocities,
  ids, progenitor, kind, internal energy `u`, formation time, time.
- Star formation draws are a pure function of `(particle id, epoch, seed)`
  (`sim/src/star_formation.rs:118`), not a running random stream, so they can be resumed
  if the epoch counter is restored.

What has to be solved:
1. **Mass is stored as f32** (`io/src/snapshot.rs:172`, the one lossy column). A run
   resumed from a snapshot therefore drifts slightly from the unbroken run. Choose: store
   mass f64 in a new snapshot version, or write a separate small full-precision
   checkpoint file next to the snapshots.
2. **Stepper state not in `State`**: per-particle timestep levels (rungs), the
   star-formation epoch, smoothing-length guesses, any accumulated "time since last SF
   check". List every one, then either save it or prove it is safely rebuilt at a
   synchronised step (snapshots are taken when all particles are in step).
3. **A half-written last snapshot** (killed mid-write) must be detected and skipped.
4. Frames are only rendered after the sim ends; resume must render from ALL snapshots
   (old + new), the way `--reuse-snapshots` already does.

**Gate (red tests first):** a short run stopped at a snapshot and resumed must match the
unbroken run — bit-identical if the full stepper state is saved, otherwise within a stated
tolerance justified in the test. Plus: a truncated last snapshot is skipped, not loaded.

## Part G — make the long runs fast on the GPU

**Goal.** The S3c-class run (120k particles, gas, star formation, individual timesteps)
several times faster on the RTX 5090 than on the CPU, with results matching the CPU path
within the tolerances the existing GPU oracles already use.

What we already know (from `kindled-resident-cascade.md` and S2 in
`unfurling-argent-arms.md`):
- The GPU gas path exists and is correct, but was 3× **slower** on a small test
  (2,500 gas particles: the card sits idle, time goes on hand-offs; the gas search grid
  over-gathers).
- GPU gravity was 1.5× faster at 120k but **slower** at 240k: our GPU tree build scales
  far worse with N than the CPU one. That is a flaw in our code, not a hardware limit.
- Individual timesteps make ~14 tiny real steps per planned one (S3c probe), each moving
  only a few particles — the worst shape for a GPU unless the small steps stay on-card.
- Star formation, cooling and the timestep scheduling run on the CPU only, so a GPU
  gravity solver would still ship data back and forth every tiny step.

Steps, each gated on the one before:
- **G0 — measure, no code change.** On a short S3c-like run: time split between gravity,
  gas density, gas forces, star formation, scheduling, snapshot/IO; how many particles a
  typical tiny step moves. Profile the GPU tree build at 120k vs 240k and name the stage
  that scales badly. **Decision point:** report to the user with numbers; only continue
  if the measured upside is worth it.
- **G1 — fix GPU tree-build scaling** so GPU gravity stays ahead as N grows.
- **G2 — gas search on the GPU without over-gathering** (the "max-h" fix already
  identified in `kindled-resident-cascade.md`, D4).
- **G3 — keep the tiny steps on the card**: individual-timestep scheduling and star
  formation on the GPU, so a step does not round-trip to the CPU.
- **G4 — full S3c-class A/B**: GPU vs CPU on the same scenario, wall clock and the same
  science checks (where stars form, arm strength), before any long run switches over.

Every step follows the repo's TDD rule: red tests against the CPU path as the oracle,
committed separately, then the implementation.

### G0 results (2026-12-02) — measured on the S3c bulge+gas run's own snapshots

Instrument: a throwaway probe (not in the repo) loading S3c snapshots t = 0, 24, 48
(137,612 particles; gas 8,000 → 2,865 → 2,111 as stars form). CPU numbers are best-of-3 on
16 threads at below-normal priority; GPU numbers are the resident stepper's busy time per
step (submit → completion), in the new polite mode.

| per step at 137k        | t=0    | t=24   | t=48   |
|-------------------------|--------|--------|--------|
| CPU gravity (BH, all N) | 535 ms | 548 ms | 557 ms |
| CPU gas (density+forces)| 153 ms | 21 ms  | 14 ms  |
| CPU whole adaptive step | 731 ms | 596 ms | 557 ms |
| GPU gas+gravity step    | 644 ms | 630 ms | 610 ms |
| GPU gravity-only step   |   —    | 535 ms |   —    |
| steps per planned 0.02  | 3.4    | 19.4   | 15.1   |
| per-particle-rung saving| 3.1×   | 13.2×  | 10.2×  |

What it says:
1. **Gravity is the whole cost.** 92–100 % of a CPU step after the gas thins out. Gas,
   CFL and star-formation fields together are a few percent.
2. **The GPU is not faster at all on this galaxy**: GPU gravity 535 ms/step = CPU
   548 ms. The M4l bench measured ~0.1–0.4 ms/step on a *uniform* cluster up to 1M, so
   this is ~1000× off — a pathology of our GPU tree on a concentrated galaxy (cusp +
   bulge + halo out to large radius), not a hardware limit. Leading suspect, untested:
   the Morton-code grid spans the far halo, so the dense centre collapses into shared codes
   and a degenerate, deep tree. **G1 must find this first; it is the biggest lever.**
3. **The global step is the second lever.** Every tiny step (forced by a handful of gas
   particles) recomputes gravity for all 137k particles. With per-particle rungs, 10–13×
   fewer particle updates per planned step mid-run (only 3× at t=0).
4. **Polite mode cannot help while one step is 0.6 s.** A step is one GPU submit;
   the chunk size bottoms out at 1 step and the longest single submit was 1.0–1.2 s, so
   video still freezes for that long. Polite only works once a step is milliseconds
   (fixing (2) fixes this too), or by splitting a step into several submits.

Polite mode itself (`PoliteConfig` on `GpuResidentLeapfrog`): opt-in, bit-identical
trajectory (gate 11), one small submit in flight, wait, 2 ms pause, chunks sized to
~4 ms of GPU work. Not yet wired into the xtask run commands.

> **Correction (2026-12-02, G1 probe):** point 2's "~1000× off the uniform-cluster bench"
> is WRONG. `bench_step_cost` (M4l) timed `step_many` without waiting for the GPU — it
> measured how fast work is *queued*, not done. Timed honestly, a uniform ball at the same
> N costs **251 ms/step**, not 0.1–0.4 ms. The galaxy is only ~2× worse than uniform, and
> both are slow. See G1 below.

### G1 — diagnosis (2026-12-02), measured per stage

Instrument: throwaway probe (`W:\temp\claude\g1-probe`, not in the repo) timing each
LBVH build stage synchronously (submit + readback, so real GPU time) on the S3c t = 24
snapshot (137,612 particles) and on a uniform ball of the same N.

| per gravity eval, 137k        | galaxy | galaxy, r < 5 only | uniform ball |
|-------------------------------|--------|--------------------|--------------|
| bbox + Morton codes           | 1 ms   | 1 ms               | 1 ms         |
| sort (single GPU thread)      | 74 ms  | 72 ms              | 74 ms        |
| Karras build + aggregate (aggregate single-thread) | 109 ms | 107 ms | 109 ms |
| flatten structure (single thread) | 72 ms | 73 ms          | 73 ms        |
| traversal (+ upload)          | **284 ms** | 17.5 ms        | 11–14 ms     |
| Morton codes shared with another particle | 95 % | 6 % | 0 %     |
| tree depth max / mean         | 44 / 39 | 39 / 24           | 23 / 18      |
| resident step, timed honestly | 523 ms | 254 ms             | 251 ms       |

Two independent costs:
1. **~250 ms of single-invocation build stages** (sort, aggregate, flatten structure —
   written serial in M4d–M4f for unarguable correctness, named "scale refinement
   deferred"). Shape-independent.
2. **Traversal on the galaxy, 20× the uniform cost**, caused by Morton *resolution*: one
   particle at r = 442 stretches the 1024³ grid to cells 0.47 wide (> the half-mass radius
   0.74), so 95 % of particles share a code and the tie-break splits them by array index,
   not space → overlapping boxes, near-direct-sum walks. Dropping the 2 % of particles
   beyond r = 5 (box 100× smaller) brings traversal to 17.5 ms vs uniform 11.4 ms: the
   concentration itself costs only ~1.5×. **Code resolution is the lever.**

### G1 — steps

- **G1a — parallel build stages, 30-bit codes unchanged.** Multi-workgroup stable LSD
  radix sort (per-block histogram → scan → stable scatter with in-block rank);
  level-synchronous aggregate and flatten keyed on each internal node's Karras prefix
  length δ (a child's δ is strictly greater than its parent's, so processing δ high→low
  folds children first and low→high assigns parents' DFS slots first; ≤ 64 levels for
  30-bit codes + index tie-break). DFS slot arithmetic needs no subtree-size pass: an
  internal node over leaves [lo, hi] has 2(hi−lo+1)−1 nodes, and leaf k's body slot is k.
  New standalone `GpuLbvhParallel` (sort / build / build_flat) gated against the CPU
  references: sort, topology and flatten structure **bit-exact**, AABB exact, com/mass at
  the existing tolerance (a different shader may round differently). Edge cases: N not a
  multiple of 256, N ≥ 2¹⁷, all codes equal across many workgroups (the stability trap),
  monotone chain, ~95 %-shared galaxy-like codes. Then `FusedCore` switches to these
  kernels; the serial kernels stay as reference-grade stages.
- **G1b — honest `bench_step_cost`**: wait for completion inside the timed region; add a
  concentrated case (cusp + far outlier) beside the uniform one. Correct DESIGN M4l
  (its "MAX_BATCH = 64 safe to ≥1M" rested on the broken timing). Until steps are fast,
  no non-polite `step_many` at S3c scale (64 × 0.5 s would trip the ~2 s driver watchdog).
- **G1c — 60-bit Morton keys** (two 30-bit words: high and low 10 bits of 20-bit lanes),
  CPU references and GPU together; δ ≤ 96 levels. Red test: a cusp + far-outlier cloud has
  < 1 % shared codes.
- **G1d — re-measure on the S3c snapshot** and report. Expectation: gravity tens of ms per
  step, not the uniform ball's ~14 ms; then GPU gas (~95 ms/step at t = 24 in G0) is the
  biggest cost, i.e. G2.

### G1 results (2026-12-02)

Commits: G1a parallel build (`4fa6196`), G1b honest bench (`caa644b`), G1c 60-bit keys.

| resident step, timed to completion, 137,612 particles | galaxy (S3c t=24) | uniform ball |
|-------------------------------------------------------|-------------------|--------------|
| before G1 (single-thread stages, 30-bit keys)          | 523 ms            | 251 ms       |
| G1a: parallel sort / aggregate / flatten               | 283 ms            | 12.7 ms      |
| G1c: + 60-bit keys (galaxy: 0.04 % shared, was 95 %)   | **23 ms**         | 17.8 ms      |
| CPU Barnes–Hut gravity, 16 threads (G0)                | 548 ms            | —            |

GPU gravity on the galaxy is now ~24× the CPU. **But the real run also pays for gas every
step.** The G0 probe re-run on G0's own t = 24 snapshot (`snapshot_00000030`, 2,865 gas),
timed to completion in polite mode:

| per step, t = 24 snapshot  | CPU (16 threads) | GPU in G0 | GPU after G1 |
|----------------------------|------------------|-----------|--------------|
| gravity                    | 575 ms           | 535 ms    | 19.5 ms      |
| gas (density + forces)     | 23 ms            | ~95 ms    | 84 ms        |
| whole gas + gravity step   | ~600 ms          | 630 ms    | **103.5 ms** (5.8× the CPU) |

(GPU gas = whole step − gravity-only step; G1 did not touch the gas kernels.) The GPU gas is
now 81 % of a GPU step and ~3.5× *slower* than the CPU's gas on 2.9k particles — G2 is the
next lever, not more gravity work. Still open:
- ~~**Full-speed `step_many` is NOT watchdog-safe for GPU gas runs at this N** (G1b)~~ —
  **fixed for the run commands (G1e, 2026-12-02, user pick "option A")**: one full-speed submit
  could hold 64 × ~104 ms ≈ 6.6 s of GPU work, over Windows' ~2 s driver-reset (TDR) limit. The
  xtask GPU gas commands now set `PoliteConfig::watchdog_safe()` (chunks sized from measured GPU
  time to 250 ms, no pause); the stepper default and the M4k submit gate are unchanged. Gate 12
  checks the chunk-size rule on fixed timings (1 ms/step → 64, 104 ms/step → 2, 300 ms/step → 1);
  small runs keep 64-step submits (xtask GPU run tests same wall time). Still open: the ignored
  bench in `xtask/src/main.rs` steps full speed (not a run command); a single step ≳ 2 s cannot
  be chunked; a per-step cost jump > 8× between chunks could still overshoot.
- **Fixed per-step overhead** ~12–17 ms even on small/uniform inputs: 24 sort dispatches plus
  2 × 96 level dispatches, each its own compute pass. Candidates: skip all-zero high digits,
  bound the level loop by the actual max δ, fewer passes.
- **Gas** (G2) — 84 ms/step of GPU SPH (above), the largest GPU cost by far.
