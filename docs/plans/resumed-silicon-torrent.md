# resumed-silicon-torrent — resume a stopped run, then make the long runs fast on the GPU

**Status: PLANNED (2026-12-01), not started.** Written at the user's request while the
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
