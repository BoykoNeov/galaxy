# Scientific hurdles — the open-problem ledger

The cross-cutting register of the *physics and numerics* problems this engine
has actually hit, as opposed to the per-series plans in `docs/plans/` (indexed
in `docs/plans/README.md`) and the milestone log in `DESIGN.md`. One entry per
hurdle: the evidence (where it was measured), the mechanism, what has been done,
and what is still open — with the gate that decides it. Read this before
choosing physics work; add an entry when a run teaches something the plans did
not predict.

Status legend: **RESOLVED** (landed + gated), **TOOLED** (the instrument to
settle it exists, the experiment has not been run), **MEASURED** (the experiment
has run and is written down here, but it did not close the question), **OPEN**,
**PARKED** (deliberately not pursued until a stated trigger).

---

## H1 — Frame preparation was the pipeline's ceiling (O(N²) kNN) — RESOLVED

- **Evidence.** `unfurling-argent-arms.md`, S2 RESULT: at 120k particles the
  per-snapshot `prepare` took 176 s (2 h 59 m for 61 snapshots) against 27 min
  of physics, growing as N^2.6; at 200k the extrapolated floor was 8–12 h. The
  cause was singular: `renderprep::knn_density`, a brute O(N²) neighbour sum
  shared by the density boost, size-by-density and the compression proxy.
- **Done (this sweep).** `knn_density` / `knn_neighbourhood` are an exact
  kd-tree k-nearest search; the brute loops survive as `reference_knn_*`, the
  oracle. Gated **bit-for-bit** (the k-th distance is an order statistic both
  paths compute with the same expression; the prune is a valid lower bound) on
  uniform, 1000:1 clustered, fully-tied lattice and coincident clouds plus a
  proptest sweep. Measured 146× at N = 40k, k = 32 on 4 cores (53 ms vs 7.65 s).
- **Re-measured 2026-09-05** (`disk-scaling --rungs 120000 --render-probe`,
  release, production box): prep is **0.1 s/snapshot — 7 s for the 61-snapshot
  run**, against 176 s/snapshot (2 h 59 m) before. On the retained S0 120k
  snapshots the whole movie-pipeline `prepare` pass took 4.0 s for 25 snapshots.
  The S2 table is updated; H1 is closed. What the same measurement then
  exposed is the *next* ceiling — the serial CPU grade of each frame — recorded
  in `plans/braided-frame-relay.md` and fixed there.

## H2 — The outer disk heats out of the amplifying regime — MEASURED; it is the halo's RESPONSE, not its graininess

- **Evidence (S0).** σ_R falls only 0.279 → 0.233 from 6k to 120k particles
  (decelerating, not 1/N), and the outer disk (R ≳ 1.4) reaches Q ≈ 3.2 at every
  rung. Arms survive (GO) but are open-pitch, flocculent and bar-dominated. The
  timestep was ruled out (16× dt refinement left σ_R unchanged).
- **Mechanism, the two candidates.** (a) shot noise + two-body relaxation from the
  **live halo** (numerical — 80k halo particles heat a 40k disk), (b) **self-heating
  by the non-axisymmetric structure** the live halo permits (physical — a strong bar
  and swing-amplified arms scatter stars). More particles attack (a) only.
- **The instrument.** `core::ExternalPotential`, `solvers::ExternalField<S, P>` and
  `ic::RigidHalo<H>` (any `SphericalHalo` as a rigid analytic field, the same
  `G M(<r)/r²` the disk IC's rotation curve is built on). Reachable two ways:
  `galaxy-xtask isolated-disk --rigid-halo` (S0's own runner, so the arms are
  measured through the same loop the baseline was) and the scenario knob
  `[model.galaxy].halo.rigid = true` on `disk-plummer-single`.

### The experiment, run — three arms

Same seed, same 40k-particle disk realization (`ExponentialDisk::sample` draws disk
positions from a stream independent of the halo count, so the ICs differ only by the
recentre), same `dt` = 0.02003, same `eps` = 0.02, same 2400 steps / 6 rotations,
all read with `arm-strength --rmax 1.746` so the binning is literally identical:

| arm | dir under `M:/claud_projects/temp/` | halo |
| --- | --- | --- |
| live, baseline | `s0_n120k` | 80k live particles |
| live, 2× resolution | `h2_heavy_halo` | 160k live particles, **half the particle mass** |
| rigid | `h2_rigid_120k` | 0 particles + analytic field |

Wall times were 28 min / 54 min / 4 m 11 s respectively, but do **not** mine a
scaling law out of those three numbers: the baseline ran under the dev opt-2
profile and the other two under release, at three different particle counts.
Cross-profile, they bound rather than measure. The one same-profile pair is the
two release runs — 200k in 54 m 47 s against 40k in 4 m 11 s — and even that is a
5× change in N, so read it as "a rigid arm is roughly an order of magnitude
cheaper here", not as an exponent.

**Read σ_R at fixed radius, not as a disk mean.** The live arms move mass inward
(Σ at R = 0.073 ends at 0.4556 / 0.3822 against the rigid arm's 0.2191; innermost
bin counts 3030 / 2542 vs 1457), so a particle-weighted mean over the whole disk
mixes heating with radial migration into the hot bar region. H2's claim is about
the *outer* disk, so the outer annuli are the number that matches the sentence:

| σ_R growth, t = 0 → t = 48 | live 80k | live 160k | rigid |
| --- | --- | --- | --- |
| R = 1.237 (0.1081 at t=0) | 0.2033 (**+88%**) | 0.2021 (**+87%**) | 0.1481 (**+37%**) |
| R = 1.382 (0.0902) | 0.1979 (**+119%**) | 0.1925 (**+113%**) | 0.1373 (**+52%**) |
| R = 1.528 (0.0797) | 0.1803 (**+126%**) | 0.1908 (**+139%**) | 0.1203 (**+51%**) |
| R = 1.673 (0.0661) | 0.1768 (**+168%**) | 0.1730 (**+162%**) | 0.1149 (**+74%**) |
| disk-mean σ_R (for continuity) | 0.2334 (+64%) | 0.2388 (+68%) | 0.1726 (+21%) |
| σ_z | 0.1132 (+14%) | 0.1130 (+14%) | 0.1021 (+3%) |
| Q at R = 1.38 / 1.53 | 3.17 / 3.19 | 3.40 / 3.32 | 1.94 / 1.99 |
| A₂/floor at R = 0.22 (the bar) | **12.8** | **11.1** | **2.2** |
| Σ at R = 0.22 | 0.2472 | 0.2675 | 0.1896 |

**What this settles: halo resolution is not the lever.** Doubling the halo particle
count — halving each halo particle's mass, which halves the two-body relaxation
heating rate — changed the outer heating by **nothing**, at every radius, and not
even consistently in the sign of the wobble (+88 → +87, +119 → +113, +126 → +139,
+168 → +162). If relaxation off the halo were carrying this, halving the perturber
mass had to move it. It did not. So S0's original reading — *more particles will not
help* — is **restored**, and this ledger's earlier "mostly numerical" verdict, which
was written from the rigid arm alone, is **withdrawn**.

**What this then implies about the rigid arm.** Rigid differs from live in exactly
two ways: the halo's particle graininess, and the halo's dynamical *response*. The
resolution ladder above rules the first one out as the driver (halving it does
nothing, so removing it cannot do much either). The remaining difference is the
response — and the bar row shows it plainly: both live arms build a strong bar
(A₂/floor 12.8 and 11.1) and the rigid arm does not (2.2), which is textbook, since
a live halo absorbs the bar's angular momentum and a rigid one cannot (Athanassoula
2003). So the rigid arm's cool, Q ≈ 2 outer disk is most likely a disk that never
grew the structure that heats it.

**The production recommendation, unchanged and now better supported: do NOT switch
the spiral presets to a rigid halo.** When the rigid arm looked like noise removal
this was caution; now that the heating tracks the bar, a rigid halo is deleting
physics, not noise. It stays what it was built to be — a controlled instrument for
isolating halo effects, and a roughly order-of-magnitude cheaper runner for
look-dev where the bar is not the subject (it carries a third of the particles).

**Still open — the untested variable.** Every arm above ran **40k disk particles**.
Shot noise *in the disk*, swing-amplified into transient spirals that then scatter
stars, is a live candidate this experiment does not touch, and it is the classic
mechanism for exactly this signature. The discriminating run is a **disk-N ladder**
at fixed halo (e.g. 40k → 80k → 160k disk against the same 80k live halo); if outer
σ_R growth falls with disk N, the heating is amplified particle noise and the lever
is disk resolution, and if it is flat, the heating is the bar and arms doing real
physics, which is then a modelling choice (bar strength) rather than a bug.

**Fourth arm, 2026-11-27 — a cuspy live halo makes it worse, not better**
(`plans/unfurling-argent-arms.md` S0b). Same disk and seed, a Hernquist halo with
the same mass inside 2R_d, so only the centre is denser. Cusp resolved (halo pull
≥ 0.97 of analytic from r = 0.22 out), energy bounded (|ΔE/E| ≤ 8.3e-4). The bar at
R = 0.218 went 9.5 → **31.8× the floor**, grew to ~2R_d, and mean σ_R at t = 48 went
0.233 → **0.342**. That supports reading (b): when the structure grows stronger,
the disk heats more. It goes through a clean two-armed spiral at t ≈ 10–14 first.

**Fifth arm, 2026-11-27 — a hot bulge does not hold the bar down for long**
(`plans/unfurling-argent-arms.md` S0c). A 0.1-mass Hernquist bulge (a = 0.1) in
the total potential, against a matched bulge-free control at the same ε = 0.01.
Halving ε alone moved the late bar 9.5 → 12.8× the floor. With the bulge it is
**18.8×** — the bar is held down for ~1.5 rotations, then grows shorter but
stronger than the control's. Mean σ_R at t = 48: 0.238 control, **0.287** bulge
(from 0.143 / 0.135). Again, a stronger centre structure heats the disk more. But
the arms in between are far stronger and recur (11/25 snapshots vs 1/25).

**Caveats pinned.**

- `arm-strength` bins about the ORIGIN and never recentres. That is safe here:
  `ExponentialDisk::sample` puts the sampled disk's COM exactly at the origin,
  which is exactly where the rigid field is centred, so the disk starts on the
  field centre and only sloshes at O(R/√N) ≈ 0.25% at 40k — two orders below the
  100%+ outer σ_R signal. The live arms are pinned by their halo particles.
- Q at fixed radius is a **compound**, not a clean comparator: the rigid arm keeps
  more outer mass (Σ at R = 1.382 is 0.0160 vs 0.0123 / 0.0119 live), so part of the
  3.17 → 1.94 gap is the denominator, and κ is not identical either once a live halo
  has been reshaped. σ_R at fixed radius carries the argument; Q is context.
- The arms ran under different cargo profiles (the baseline under dev opt-2, the
  other two under release). f64 without fast-math is bit-stable across opt levels,
  and the t = 0 rows agree to four decimals (0.1425 vs 0.1426) across the whole
  readout, which is the evidence. `eps`, `dt`, step count and snapshot cadence were
  confirmed equal from the three run headers.
- `run` is the FIXED-dt driver and never consults `ForceSolver::max_stable_dt`, so
  `RigidHalo`'s `2/ω_max` leapfrog bound does not protect either rigid path. It does
  not need to: v1 rigid is Plummer-only, whose central bound at these parameters is
  2.0 against a `dt` of 0.02. A cuspy rigid halo has a bound of **zero** at its
  centre, so wiring one up means wiring up a `dt` check with it.

## H3 — Warm (Toomre-Q) disk in a cuspy halo — RESOLVED, one caveat pinned

- **Evidence.** DESIGN M5f/M5g deferred it: "the warm path leans on ρ(r), which
  diverges at a cusp". Consequence: `cuspy`, `retro`, `inclined`, `dolly` run
  COLD disks, which survive one flyby but fragment over a full merger.
- **Finding.** The caution does not bite: ρ enters only via the shell mass
  4πR²ρ ∝ R → 0, so κ² = Ω² + G M'/R² is finite for all R > 0. Gated on
  Hernquist and truncated NFW: κ vs the definitional form into the inner cusp,
  the cusp fingerprint κ/Ω → √3 (core → 2), Q recovery, the exact Binney &
  Tremaine drift oracle, a realization's per-radius Q, and a resolved-cusp
  evolve-and-stay-put run (dE 6e-5, dLz 1e-3, r_half 12%, rms-z ratio ≈ 1).
- **Bug found and fixed.** The drift's d ln κ central difference straddled
  r_max, where Σ → 0 and κ jumps: the outermost 1e-5 shell streamed at ~2× v_c.
  Stencil now stays inside the truncation (affects ~1e-5 of the disk mass in
  every warm disk, Plummer included).
- **Caveat pinned as behaviour.** Constant-Q σ_R ∝ Σ/κ vanishes as √R at a cusp
  centre, so the "pressure" νσ_R² rises outward and the asymmetric drift turns
  NEGATIVE inside ~0.66 Rd (crossover 0.33 for the fiducial; peak 0.09 σ_R).
  Physically consistent within the Jeans model but not what real cusped
  galaxies do (they carry a hot bulge). **Refinement:** a σ_R floor or a
  σ_R ∝ exp(−R/2Rd) profile (Hernquist 1993 / MakeDisk style). Gate exists
  (`constant_q_in_a_cusp_over_rotates_inside_0p4_scale_lengths`) so the change
  is knowing.
- **Scope call left to the user.** Switching the cuspy presets to
  `toomre_q ≈ 1.5` changes the shipped movies (the preset-reproduction gates
  pin today's fields). The physics is now gated; flipping the presets is a
  look decision.

## H4 — Spurious shear viscosity in rotating gas — RESOLVED (CPU), GPU parked

- **Evidence.** DESIGN M7b: "Monaghan (1992) artificial viscosity (α=1, β=2;
  Balsara deferred)". The S3 subject is gas in a differentially-rotating disk,
  exactly where plain Monaghan viscosity reads shear as approach and drives
  inward angular-momentum transport and heating that are not physics.
- **Done (this sweep).** `HydroParams.balsara` (default off, bit-identical)
  applies Balsara (1995): Π_ij → Π_ij·½(f_i+f_j), f = |∇·v|/(|∇·v|+|∇×v|+1e-4 c/h).
  Gated: < 3% of the viscous force and heating survive in a curved shear flow,
  a uniform compression keeps its heating to 0.1%, momentum + angular momentum
  at roundoff, parallel ≡ serial ≡ active. GPU SPH entry points reject it loud.
- **Knob landed.** `[model.gas] balsara = true` → `HydroParams.balsara`
  (`docs/plans/anchored-argent-keel.md` N2). Gated: `balsara = false` written out
  is bit-identical to omitting the key, `true` moves the gas trajectory, the
  shipped `gasrich*` presets are untouched, and the GPU backends reject it loud
  (their kernels do not implement the switch and would otherwise run plain
  Monaghan viscosity while the scenario asked for the switch). Turn it ON for the
  S3 gas disk. GPU port only if GPU SPH becomes the production path (H6 says it
  is not).
- **Test lesson worth keeping.** On a symmetric stencil a *linear* velocity
  field has ∇²v = 0, so the net viscous force cancels exactly; force-level
  viscosity gates need curvature (v = k y²), gradient-level gates do not.

## H5 — f32 GPU precision floor from coordinate-scale cancellation — PARKED

- **Evidence.** DESIGN M4: unit-box forces match f64 to < 3e-4 RMS; a rigid
  offset to |x| ≈ 5000 degrades to ~5e-3 RMS (worst pair ≈ √2·D·ε_f32/ε). The
  double-single position accumulator (M4j) fixed the *drift*, not the
  *difference* xᵢ − xⱼ.
- **Fix, when needed.** Origin-rebase per step (subtract the COM or a tile
  origin before narrowing) or df64 for the pair difference. Trigger: any
  production run with the GPU path and coordinates ≫ the system scale.

## H6 — The GPU-resident LBVH scales worse than the CPU tree — PARKED

- **Evidence.** S2: GPU 1.55× faster at 120k, 0.76× (slower) at 240k; p ≈ 2.3
  vs the CPU tree's 1.11. Cause named in M4d/e/f: the single-invocation sort,
  aggregate and flatten-structure stages are serial.
- **Refinements named.** Parallel stable radix scatter (per-tile ranks + scanned
  offsets), parallel atomic-flag aggregation (needs device-scope fences), an
  Euler-tour flatten. **Trigger:** a real ≥ 10⁶ target; below that the CPU
  tree is the production solver and this is not on the path.

## H7 — Vertical structure of the disk ICs — OPEN, small

- **Evidence.** Cold sech² layer has v_z = 0 (a geometric profile that settles;
  rms-z ratio 1.7–2.6 over an orbit in a cusp). Warm σ_z = √(πGΣ hz) is the
  self-gravitating value only — the halo's extra vertical pull under-supports
  it (measured this sweep: warm cuspy rms-z ratio in [0.97, 1.75] over one
  orbit, vs the cold layer's ~2×).
- **Refinement.** Vertical Jeans with the halo term: σ_z² from
  ∂(νσ_z²)/∂z = −ν ∂Φ_tot/∂z integrated through the combined potential
  (Hernquist 1993 §2). Gate: rms-z ratio stays within ±20% over several orbits
  in both a core and a cusp.

## H8 — Star formation is tuned to a sprinkle — OPEN (S3)

- **Evidence.** `gasrich-sf` forms 329 stars over an entire merger; blue arms
  need newborns to be a visually dominant, arm-correlated population.
- **Plan.** Re-tune `rho_thresh`/`efficiency` against the isolated gas disk's
  density regime; verify by correlating newborn positions with the A₂ phase
  from the S0 `arm-strength` tool (a measurement, not an eyeball). Run with
  the Balsara switch on (H4). SF is CPU-only, consistent with H6.

## H9 — Energy diagnostic is O(N²) — PARKED

- **Evidence.** `solvers::potential` sums all pairs (7e9 at 120k) — fine at
  snapshot cadence (61 calls ≈ minutes), wrong if diagnostics ever move
  per-step. A tree-walked potential (the BH tree already exists) is the fix;
  it must use the softened kernel to stay consistent with the force.

## H10 — Concurrent wgpu adapter requests race in the render tests — RESOLVED

- **Evidence.** S2 addendum: `Renderer::new()` requests its own adapter per
  call while `galaxy-gpu` shares one via `OnceLock`; a random render test fails
  each run. Workaround `-p galaxy-render --test-threads=1`. Fix: share the
  device. Engineering, not physics — listed because it masquerades as a
  regression.
- **Done (2026-09-05, `plans/braided-frame-relay.md`).** `render/src/context.rs`
  holds one `OnceLock` device per process (same pattern as `gpu/src/context.rs`,
  kept separate because the render device needs `FLOAT32_BLENDABLE`); gated by
  "two `Renderer::new()` create exactly one device". `cargo test -p
  galaxy-render` in default parallel mode: 4/4 runs clean. The
  `--test-threads=1` workaround is no longer needed; `gate.ps1` runs the crate
  like any other.

## H12 — The 120k spiral does not read as a spiral in the render — MEASURED

- **Evidence.** `plans/braided-frame-relay.md`: the shipped `spiral` preset
  rendered at FULL from S0's retained 120k snapshots shows a saturated white
  core inside a cloud of halo dots, at every snapshot. S0's own measurement
  (A₂ at 3.6–13× the shot-noise floor, R = 0.07–1.24) stands; a face-on
  histogram of the disk particles divided by its azimuthal mean shows the
  bar and a faint, patchy trailing S at t = 48.
- **Mechanism.** Three things, separable by A/B: (1) 80k dark-halo splats
  over 40k disk splats — the halo hides the subject; (2) additive core
  saturation (peak pixel 244 at exposure 1) that the σ = 32 px local tone
  cannot fix and whose surround scale flattens ~100 px arm features; (3) a
  10–40 % surface-density modulation carried by ~4 px-spaced particles drawn
  as 2 px dots — shot noise to the eye until splats overlap into a field.
  The physics is not in question; the *rendering of a stars-only 40k disk*
  cannot show more than a bar with faint flocculent arms.
- **Done (2026-09-05).** Baked into `spiral.toml`: halo palette black,
  `[look] exposure = 0.03` (new knob — a palette scale is not an exposure,
  the SF proxy lerps toward an absolute colour), local tone removed, 3 px
  splat cap. A resolved disk around a bright bar; the arms remain faint.
- **What decides it.** Look knobs give a bar plus faint arms (that is P4,
  done). Sharp arms need
  dissipative gas and star formation — S3 in `unfurling-argent-arms.md` — or a
  disk-N ladder (N1b in `anchored-argent-keel.md`). Do not tune knobs past
  what the residual map shows is there.
- **2026-11-27 — first visible arms, from a denser centre.** With a cuspy
  Hernquist halo (`unfurling-argent-arms.md` S0b) the 120k disk grows a strong
  two-armed spiral at ~1.5 rotations (A₂ ≈ 0.5, against S0's 0.1–0.2), and the
  shipped `spiral` look shows it plainly from reused snapshots. It is a phase,
  not a steady state: by 3 rotations it is a ring + bar and by 6 a long bar. So
  amplitude, not the look, was what kept the arms invisible.
- **2026-11-27 — a hot bulge makes the arms recur.** With a 0.1-mass bulge
  (`unfurling-argent-arms.md` S0c) the arms show in 11/25 snapshots, in three
  episodes (t ≈ 10–16, 22–28, 38–42), 15–23× the noise floor, wound and trailing;
  the clearest spiral yet is at t = 12–14. It still ends barred (NO-GO on the
  bar). Rendered from those snapshots (bulge as visible stars, exposure 0.03 →
  0.01 because the bulge saturates the core): a bright bulge with faint wound
  arms around it, readable at t = 10–16 and ~26.

## H13 — The live halo starts out of equilibrium with the disk — OPEN, measured

- **Evidence (2026-11-27, `plans/unfurling-argent-arms.md` S0c).** S0's own
  120k run: halo r10 0.524 → 0.312 and r50 1.304 → 0.885 by t = 2 (a quarter
  rotation), then flat. With S0c's bulge (lighter halo 0.766 + 0.1 bulge) r10
  falls 0.524 → 0.265. The halo is sampled from its ISOLATED distribution function
  (`SphericalHalo::sample`), ignoring the disk's 0.4 of mass, so it is too cold for
  the potential it actually sits in and falls inward once.
- **Why it matters.** Every disk run so far starts with a violent first quarter
  rotation in the halo; the disk is built on the analytic halo mass profile, which
  the contracted halo no longer matches. The S0c bulge (built in the full potential)
  rides the contraction (r50 −9.6%).
- **The disk's centre swings out too (found 2026-11-27, S3).** Disk stars inside
  R < 0.1 go 726 → 161 between t = 0 and t = 0.8 in the plain gas-free `spiral`
  preset, so a face-on picture shows a hole at the centre. It refills by t = 2
  (966 in the ε = 0.01 control). Likely the same root: the central stars' speeds
  are set for a halo that then contracts under them. It first looked like a gas
  bug; the gas-free run reproduces it to within 2 stars (161 vs 163). The gas
  in the same runs empties from the centre in the same interval (159 → 7 inside
  R < 0.1) and, being dissipative, may not refill the same way.
- **Fix.** The same Eddington-in-the-total-potential construction the bulge already
  uses (`ExponentialDisk::bulge_distribution_function`), applied to the halo.
  Gate: halo r10 / r50 hold within 5% over the first rotation. It changes every
  disk preset's ICs, so the presets' reproduction gates move with it — a user call.

## H14 — The SPH neighbour gather is all-pairs on a disk with a thin edge — OPEN, measured

- **Evidence (2026-11-27, `plans/unfurling-argent-arms.md` S3).** Every SPH pass
  (density at fixed h, forces, ∇·v, Balsara, the CFL bound) builds its hash grid
  at `SUPPORT·h_max` and gathers within that radius for every particle. In the
  gas-rich spiral (8000 gas), a few edge particles at r ≈ 2.5 have h ≈ 0.8, so each
  particle gathers ~6000 neighbours against the ~49 it needs (123×). Measured cost:
  gas adds ~0.22 s to a 0.47 s gravity evaluation (≈ 30% of a step), and the CFL
  pass alone costs 0.8 s (run once per 16-step block).
- **Why it is not urgent at 8k gas.** It is a flat overhead, not what made the run
  slow (that was the step count, H13's central start-up). But it grows as N_gas²:
  doubling the gas for sharper arms makes it 4× worse.
- **Fix.** Return exactly the coupled pairs, `r ≤ 2·max(h_i, h_j)`, sorted
  ascending: bin particles by h into a few classes, one grid per class, query
  class c at `2·max(h_i, h_max,c)`, filter, merge, sort. Consumers already gate
  each pair and kernels are exactly 0 beyond support, so sums keep the same terms
  in the same order — bit-identical. Before building: pin current outputs
  bit-for-bit on a cloud with a dense core plus a few far large-h particles (the
  existing tests may not exercise wide reach), and check each kernel and gradient
  is exactly 0 at and beyond 2h. Leave the density bisection's own occupancy
  grid alone unless a profile points at it. A thinner gas IC layer (H7's gas
  analogue) only cuts it 5×.

## H11 — Cosmology / PM / TreePM (the 10⁸ door) — PARKED

- The `Background` trait and swappable `ForceSolver` keep the door open; nothing
  behind it is built. Trigger: a cosmological or ≥ 10⁷ target. Until then every
  measured ceiling (H1, H6) has been elsewhere.
