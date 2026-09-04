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

## N1 + N2 — LANDED, and what N1's experiment measured

### N1 — the rigid-halo knob, two doors

Both reach the same substitution: the halo's gravity supplied as the smooth
`-G M(<r)/r^2` its particles would have sampled, instead of sampling them.

- **`galaxy-xtask isolated-disk --rigid-halo`** — the instrument. S0's whole
  particle ladder ran through this runner, so the H2 experiment had to run
  through it too or the comparison would not be controlled. The solver choice
  moved into `galaxy_xtask::isolated_disk` to be testable at all, the same
  extraction `simulate` made for the movie pipeline's gas-gated choice (M7c, D6);
  the CPU and GPU arms are gated byte-identical to the loop the binary inlined
  before.
- **`[model.galaxy].halo.rigid = true`** on `disk-plummer-single` — the
  production knob. `build_scenario` samples `counts.halo = 0` and records the
  Plummer model on `Scenario`; `simulate_snapshots` wraps gravity in
  `ExternalField::new(BarnesHut, RigidHalo(halo))`.

Gated: a rigid build is exactly `counts.disk` particles all tagged
`Progenitor(1)`, the simulate seam is byte-identical to a hand-assembled
`ExternalField`, a scenario without the key is the pre-H2 pipeline byte-for-byte,
and every shipped preset stays live. Rejections, all loud: `rigid` on a
two-galaxy kind (its halos MOVE; `ExternalPotential` is a fixed field at the
origin — and `PlummerSpec` is shared, so the key parses there and would otherwise
be silently ignored), `rigid` alongside live halo particles (the halo mass would
be counted twice), gas + rigid at the simulate seam, and `--rigid-halo --gpu`.

**The palette rule was deliberately not relaxed.** A rigid scenario still has TWO
progenitors: the halo is a model the disk orbits in, not a population that
stopped existing, and disk particles keep `Progenitor(1)` — so palette index 1
must still be there. The shipped `spiral` preset needs no `[look]` edit to go
rigid.

### The H2 experiment: halo resolution ruled out, the bar is the suspect

Full numbers and provenance in `../HURDLES.md` H2. Three arms, same seed, same
bit-identical 40k disk realization, same dt/eps, 6 rotations, identical binning.
Quote sigma_R at FIXED RADIUS, not the disk mean: the live arms migrate mass
inward into the hot bar region, so a whole-disk mean mixes heating with migration.

| at t = 48 | live 80k halo | live 160k halo | rigid halo |
| --- | --- | --- | --- |
| sigma_R growth at R = 1.382 | +119% | +113% | +52% |
| sigma_R growth at R = 1.673 | +168% | +162% | +74% |
| Q at R = 1.38 / 1.53 | 3.17 / 3.19 | 3.40 / 3.32 | 1.94 / 1.99 |
| A2/floor at R = 0.22 (the bar) | 12.8 | 11.1 | 2.2 |

Doubling the halo particle count halves each halo particle's mass, and so halves
the two-body relaxation heating rate. It changed the outer heating by NOTHING, at
every radius. Halo resolution is not the lever, and S0's original "more particles
will not help" is restored. The first reading taken off the rigid arm alone —
"mostly numerical" — is withdrawn; it is written up as withdrawn in H2 rather than
left to be found by whoever reads the ledger next.

That re-reads the rigid arm. Rigid differs from live in exactly two ways:
graininess and the halo's dynamical RESPONSE. The ladder rules out the first, so
what is left is the second — and the bar row says it plainly: both live arms grow a
strong bar, the rigid arm does not, because a live halo absorbs the bar's angular
momentum and a rigid one cannot (Athanassoula 2003). The rigid disk is cool because
it never grew the structure that heats it.

So the production recommendation is unchanged and better supported: do NOT ship the
spiral movies on a rigid halo. It stays a controlled instrument, plus a cheap runner
for look-dev where the bar is not the subject.

Cost worth recording, with the caveat attached: the rigid arm ran 40k particles
in 4 m 11 s against the live baseline's 120k in 28 min, but those two crossed
cargo profiles (release vs dev opt-2), so that ratio bounds rather than measures.
The clean same-profile pair is the two release runs, 40k in 4 m 11 s against 200k
in 54 m 47 s. Either way a rigid arm is roughly an order of magnitude cheaper,
which is what makes a ladder of rigid runs affordable at all.

### N2 — `[model.gas] balsara`

`[model.gas] balsara = true` -> `HydroParams.balsara`. Gated: `balsara = false`
WRITTEN OUT is bit-identical to omitting the key (stronger than the
knob-absent gate the plan first named — omitting it tests serde's default,
writing it tests the whole path from the key through `Scenario` into
`HydroParams`), `true` moves the gas trajectory, the shipped `gasrich*` presets
are untouched, and the GPU backends reject it loud with a readable message rather
than at a kernel assert. Threaded at the ONE `HydroParams` construction site, so
the adiabatic arm (`..hydro`) and the individual arm cannot pick up one and miss
the other.

## Next steps (with gates)

- **N1b — the disk-N ladder** (the ONE variable H2's three arms did not move:
  every arm ran 40k disk particles). `isolated-disk --n-disk 40000/80000/160000`
  against a fixed 80k live halo, read with `arm-strength --rmax 1.746`, comparing
  outer sigma_R growth at fixed radius. Falling with disk N => the heating is
  swing-amplified DISK shot noise and the lever is disk resolution; flat => it is
  the bar and arms doing real physics, which makes it a modelling choice rather
  than a bug. Note the readout must be per-annulus, not the disk mean.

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
