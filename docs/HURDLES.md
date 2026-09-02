# Scientific hurdles — the open-problem ledger

The cross-cutting register of the *physics and numerics* problems this engine
has actually hit, as opposed to the per-series plans in `docs/plans/` (indexed
in `docs/plans/README.md`) and the milestone log in `DESIGN.md`. One entry per
hurdle: the evidence (where it was measured), the mechanism, what has been done,
and what is still open — with the gate that decides it. Read this before
choosing physics work; add an entry when a run teaches something the plans did
not predict.

Status legend: **RESOLVED** (landed + gated), **TOOLED** (the instrument to
settle it exists, the experiment has not been run), **OPEN**, **PARKED**
(deliberately not pursued until a stated trigger).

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
- **Still to do.** Re-run `galaxy-xtask disk-scaling --render-probe` at 120k on
  the production box and record the new prep-per-snapshot number in the S2
  table. Expectation: prep drops from ~3 h to well under a minute for the run,
  making the 120k–200k spiral movie sim-bound.

## H2 — The outer disk heats out of the amplifying regime regardless of N — TOOLED

- **Evidence.** S0 RESULT: σ_R falls only 0.279 → 0.233 from 6k to 120k
  particles (decelerating, not 1/N), and the outer disk (R ≳ 1.4) reaches
  Q ≈ 3.2 at every rung. Arms survive (GO) but are open-pitch, flocculent and
  bar-dominated. The timestep was ruled out (16× dt refinement left σ_R
  unchanged).
- **Mechanism, unresolved.** Two candidates the S0 data cannot separate:
  (a) shot noise + two-body relaxation from the **live halo** (numerical —
  80k halo particles heat a 40k disk), (b) **self-heating by the transient
  spirals themselves** (physical — swing-amplified arms scatter stars; real
  isolated stellar disks heat this way too). More particles attack (a) only.
- **Done (this sweep).** The instrument: `core::ExternalPotential`,
  `solvers::ExternalField<S, P>` (adds a rigid analytic field to any
  `ForceSolver`; `inner: None` = test particles) and `ic::RigidHalo<H>` (any
  `SphericalHalo` as that field, the same `G M(<r)/r²` the disk IC's rotation
  curve is built on). Gated: a cold disk with **zero** halo particles holds one
  orbit at r_half 1.3% / r90 2.6% (live-halo band: 20%), L_z to the tree's
  own 1.3e-4 monopole leak, test particles conserve their own E to 2e-8.
- **The experiment (next).** Re-run S0's 120k configuration with the halo rigid
  (40k disk particles only, ~3× cheaper). Same `arm-strength` tool, same
  criterion. Readout: if σ_R(R, t) in the outer disk still climbs to Q ≈ 3 →
  the heating is (b), physical, and the lever is **gas** (dissipative; S3) — not
  N and not the halo. If σ_R stays flat → it was (a), and the production
  spiral runs should use the rigid halo (or a much heavier live halo). Needs the
  `[model]` rigid-halo knob in xtask (specified in `anchored-argent-keel.md`).
- **Caveat recorded.** A lone disk is recentred on its own COM by `sample`, so
  with no halo particles it sits O(R/√N) off the rigid centre (a slosh mode:
  5% at N = 400, 0.25% at 40k). Skip the recentre when the halo is rigid if
  that ever matters.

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
- **Still to do.** A `[model.gas] balsara = true` knob (spec → `HydroParams`);
  ON for the S3 gas disk. GPU port only if GPU SPH becomes the production path
  (H6 says it is not).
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

## H10 — Concurrent wgpu adapter requests race in the render tests — OPEN

- **Evidence.** S2 addendum: `Renderer::new()` requests its own adapter per
  call while `galaxy-gpu` shares one via `OnceLock`; a random render test fails
  each run. Workaround `-p galaxy-render --test-threads=1`. Fix: share the
  device. Engineering, not physics — listed because it masquerades as a
  regression.

## H11 — Cosmology / PM / TreePM (the 10⁸ door) — PARKED

- The `Background` trait and swappable `ForceSolver` keep the door open; nothing
  behind it is built. Trigger: a cosmological or ≥ 10⁷ target. Until then every
  measured ceiling (H1, H6) has been elsewhere.
