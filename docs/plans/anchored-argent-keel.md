# Anchored argent keel — the scientific-hurdle sweep

Session record, 2026-09-02. The ask: *"improve/solve the scientific hurdles of
the project; improve project structure and plan."* This doc records which
hurdles were chosen and why, what landed (with the measured numbers), what the
runs taught that the plans had not predicted, and the plan that follows. The
durable cross-cutting register is `docs/HURDLES.md`; this is the session's
narrative and its next-step contract.

## Why these four

The repo's own measurements named them, in this order of leverage:

1. **S2 RESULT** (`unfurling-argent-arms.md`): the movie pipeline's ceiling at
   100k–200k was not the solver but `renderprep`'s brute O(N²) kNN — ~3 h of
   frame prep per 120k run against 27 min of physics, N^2.6. Fixing it makes
   the spiral showpiece sim-bound. (→ H1)
2. **S0 RESULT**: the outer disk heats to Q ≈ 3.2 at every N, and the plan's
   own contingency was "an analytic external-potential term". S0 did not force
   it, but the *question it leaves* — halo shot noise or disk self-heating? —
   cannot be answered without it. (→ H2)
3. **DESIGN M5f/M5g**: the warm disk in a cusp was deferred on a ρ-divergence
   caution, leaving every cuspy preset cold and one-flyby-only. (→ H3)
4. **DESIGN M7b**: "Balsara deferred", while S3 heads into a differentially-
   rotating gas disk — the case where plain Monaghan viscosity is wrong. (→ H4)

Each was done TDD: red tests committed separately, then the implementation.

## What landed

| Item | Where | Gate headline | Measured |
| --- | --- | --- | --- |
| kd-tree kNN, brute as `reference_*` oracle | `renderprep/src/density.rs`, `tests/knn_fast.rs` | tree ≡ brute **bit-for-bit** on uniform / clustered / tied / coincident + proptest | 146× at N=40k, k=32 (53 ms vs 7.65 s, 4 cores) |
| warm disk in a cusp | `ic/tests/warm_disk_in_cuspy_halo{,_stability}.rs`, fix in `ic/src/disk.rs` | κ definitional, κ/Ω → √3, Q recovery, B&T drift oracle, realization, stability | stability: dE 6e-5, dLz 1e-3, r_half 12%, rms-z ≈ 1 |
| rigid external potential | `core::ExternalPotential`, `solvers::ExternalField`, `ic::RigidHalo` (+ `SphericalHalo::potential`) | composition exact, Kepler, Δp = M g dt, forwarding, active ≡ full; −dΦ/dr ≡ G M/r² all models; disk with 0 halo particles holds | r_half 1.3%, r90 2.6%, L_z 1.3e-4, test particles E 2e-8 / L 2e-14 |
| Balsara switch | `solvers/src/sph/balsara.rs`, `HydroParams.balsara`, GPU asserts | curl = 2Ω, f→1 / f→0, < 3% viscous force+heating in curved shear, momentum roundoff, GPU rejects | frozen-bits isothermal regression unchanged |
| rigid-field timestep bound (follow-up) | `ExternalPotential::max_stable_dt`, `ExternalField` dt composition, `sim::diagnose_dt_bound{,s}` | bound = finite-difference tidal tensor on every halo model; Plummer core = hand form; far field = 2/Ω vs the disk IC's own Ω; cusp centre = 0; 0.9× bounded / 1.5× blows up | closes the review trap below |

Structure: `gate.sh` (Linux twin of `gate.ps1`, `--no-gpu` for adapter-less
boxes), `docs/plans/README.md` (plan index), `docs/HURDLES.md` (this ledger),
navigation block at the top of `DESIGN.md`, `CLAUDE.md` docs map.

## What the runs taught (not predicted by the plans)

- **The cusp caution was aimed at the wrong quantity.** ρ diverges, 4πR²ρ does
  not; every warm quantity is finite for R > 0. The real defect was elsewhere:
  the drift stencil straddled r_max and streamed the outermost shell at 2× v_c
  (found by the finiteness sweep, fixed, ~1e-5 of the disk mass).
- **Constant-Q in a cusp over-rotates inside ~0.66 Rd.** σ_R ∝ Σ/κ → 0 as √R,
  so νσ_R² rises outward and the Jeans drift goes negative (peak 0.09 σ_R).
  Consistent, small, pinned as behaviour; a σ_R floor is the refinement.
- **The Plummer core does not read κ/Ω → 2 with a disk present** — the disk's
  own M ∝ R² dominates a core's R³ at small R. The discriminator needs a
  negligible-mass disk. (A test-oracle lesson, recorded so it is not re-learnt.)
- **Barnes-Hut leaks angular momentum at O(θ²)** — a rigid spherical field
  exerts no torque, so the 1.3e-4 L_z drift is the tree's non-antisymmetric
  monopoles, not the field. DirectSum would be roundoff.
- **A lone disk is recentred off the rigid centre.** `sample(0, n)` moves the
  disk COM to the origin, so with no halo particles the disk sits O(R/√N) off
  the potential centre (slosh mode). Negligible at 40k (0.25%); the per-particle
  E and L invariants are the honest test-particle gate.
- **Linear velocity fields carry no net viscous force on a symmetric stencil**
  (∇²v = 0). Force-level viscosity gates need curvature; the heating does not.

### Follow-up landed: the rigid field can now constrain `dt`

Review of the row above found that a rigid halo contributed **no timestep bound
at all**: `ExternalField` forwarded both `ForceSolver` dt methods straight to the
inner solver, and in test-particle mode (no inner solver) returned `+∞`. No live
caller, so it was a trap for N1 rather than a bug.

Narrower than the review's phrasing, and worth knowing which knob already covers
you: `ExternalField::gravity_active_cached` DOES add the field's acceleration, so
under the individual driver with `subcycle_gravity = true` the field was already
folded into the per-particle `dt` through the `η√(ε/|a|)` criterion. The gap was
the adaptive driver, and the individual driver without gravity subcycling.

What a rigid field genuinely imposes is the **leapfrog stability limit** `2/ω_max`,
with `ω_max²` the largest positive eigenvalue of the tidal tensor `∂²Φ/∂x∂x`
(locally three decoupled oscillators; KDK is stable for exactly `ω·dt ≤ 2`). For a
spherical model the eigenvalues are closed forms of the same `M(<r)`, `ρ(r)` the
force uses: `λ_t = G M/r³` (tangential, = Ω²) and `λ_r = 4πGρ − 2G M/r³` (radial,
negative outside a core ⇒ no bound). At `r = 0` both go to `4πGρ(0)/3`.

Two things to carry forward into N1:

- **This bounds the step; it does not make it accurate.** At `courant ≈ 0.25` the
  bound still leaves ≈ 1/12 of an orbit per step — stable, but visibly precessing.
  Accuracy stays the caller's Courant number, exactly as for the hydro CFL.
- **A cuspy rigid halo has a bound of ZERO at its centre**, because `ρ → ∞` there.
  That is honest, not a failure of the formula — but it means "no usable bound"
  now has two opposite causes, and the drivers used to blame both on "no gas".
  They are now separate messages (`no timestep bound` vs `timestep bound
  collapsed`), gated in `sim/tests/timestep_bound_diagnostics.rs`. A rigid Plummer
  is finite at its centre and is the safe default for N1; a rigid Hernquist/NFW
  needs particles kept out of the cusp or the centre softened.

## Next steps (with gates)

- **N1 — rigid-halo knob + the S0 rerun (the H2 experiment).**
  `[model.galaxy] halo = { ..., rigid = true }` on `disk-plummer-single`
  (later the pair kinds): `build_scenario` samples `n_halo = 0` and records the
  halo model on `Scenario`; `simulate_snapshots` wraps the gravity solver in
  `ExternalField::new(solver, RigidHalo(halo))`. Rejections: GPU backend
  (`GpuResidentLeapfrog` has no external-field hook) and gas SPH paths until
  wired. Gates: a rigid `spiral` build has exactly `n_disk` particles, all
  `Progenitor(1)`; the simulate seam produces the same snapshot bytes as a
  hand-assembled `ExternalField` run; `[rig]`/`[look]` untouched. Then run
  S0's 120k config rigid and read σ_R(R, t) against the live run — the
  decision table is in `HURDLES.md` H2.
- **N2 — `[model.gas] balsara = true`.** Spec knob → `HydroParams.balsara`;
  gate: gasrich presets stay byte-identical with the knob absent; the S3 gas
  disk runs with it on. GPU backend rejects (already asserted in the kernels;
  add the readable front-end error).
- **N3 — re-measure S2 prep at 120k** with `disk-scaling --render-probe` on
  the production box; update the S2 table. Expected: prep ≪ sim.
- **N4 — scope call: warm cuspy presets.** `toomre_q = 1.5` on
  `cuspy`/`retro`/`inclined`/`dolly` is now gated physics; it changes the
  shipped movies, so it is the user's call (update the preset-reproduction
  literals when taken).
- **N5 — σ_R floor in the cusp** (H3 caveat), then **combined-potential σ_z**
  (H7). Small IC work, each with a stability gate.
- **N6 — CI.** A GitHub Actions job running `./gate.sh --no-gpu` (fmt →
  clippy → CPU tests). Not added blind: the opt-2 test build on a 2-core
  runner should be timed once before committing a workflow.
- **N7 — share the wgpu device in `galaxy-render`** (H10) so the GPU suites run
  in parallel again.
