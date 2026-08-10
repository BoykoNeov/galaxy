# Long-horizon roadmap — M7 and beyond

Decided 2026-07-03. This is the strategic ordering document: it records what
comes after each milestone, which tracks are independent, and which future
options conflict with decisions already landed. Per-session detail stays in
the per-series plan docs (M7: `deep-orbiting-sunbeam.md`); architecture
rationale stays in DESIGN.md. This doc only orders the work.

Governing sequence (user-locked):

1. **Finish M7, view-first reorder** — visuals sooner; GPU SPH pulled in only
   when a measured runtime justifies it.
2. **Visual improvements track** — the compatible/orthogonal render work.
3. **Physics track** — energy equation chain, scale path, cosmology.

---

## Phase 1 — M7 completion, reordered view-first

**PHASE 1 IS COMPLETE — M7a–M7f all landed.** The order they ran, kept for the
record (and because the reorder argument below is still the reusable part):

| Order | Session | One-liner | Depends on | Status |
|---|---|---|---|---|
| 1 | **M7d** | Renderprep voxelization + frame-data v2 | M7a (landed) | landed |
| 2 | **M7e** | Volumetric raymarch + full star attenuation | M7d | landed |
| 3 | **M7b** | SPH forces + `GravitySph` + CFL sentinel + shock tube | M7a | landed |
| 4 | **M7c** | Gas-disk IC + evolve-and-stay-put + first gas merger | M7b | landed |
| 5 | **M7f** | scenario knobs, `gasrich` preset, tuning, showpiece | M7c + M7e | landed |

**Why the reorder is safe:** every M7d/M7e correctness gate is analytic or
synthetic — single-particle kernel exactness, uniform-slab transmittance,
two-star depth ordering, gas-off ≡ M6g golden, GPU march ≡ CPU mirror. None
needs gas *dynamics* to exist. The plan's own dependency table already said
M7d depends only on M7a.

**Demo adjustments under the reorder:**
- M7d/M7e demo on **static synthetic gas** — a hand-rolled sech² disk
  distribution (positions only) or a retained stellar snapshot re-tagged
  `Species::Gas`, voxelized and rendered as an inclined dust-lane disk over
  the stellar splats. ~80% of the look with zero SPH force code.
- The "money demo" (dynamically shocked merger dust lanes) moves to **M7c**,
  which by then renders through the already-landed volumetric path.
- Accepted cost: κ/emissivity knobs eyeballed on static gas get re-tuned on
  real merger gas — M7f budgets that tuning pass anyway.
- The owed **M7a demo** (density-coloring side-by-side + timing) slots
  naturally into the M7d session, which touches the same density machinery.

### GPU SPH — decision gate, not a scheduled session

GPU SPH does **not** run before M7b under any reordering: the project's
oracle-first GPU discipline (the LBVH lineage) requires a validated CPU
reference to gate against, and CPU SPH forces don't exist until M7b. M7a's
fixed gather order / parallel≡serial bit-exactness were designed so the GPU
port slots in later without rework — deferral accrues no interest.

**The gate:** at M7c, measure the full-res wall-clock (2·10⁵ gas, ~1500
steps) for a complete merger sim.
- **> ~30 min and actually painful** → insert the GPU SPH session right after
  M7c (before or after M7f, whichever hurts less), gated bit-for-bit /
  tolerance-gated against the CPU stack under the evolve-and-stay-put and
  shock-tube gates.
- **Otherwise** → GPU SPH is the M8-era opener on the physics track, on the
  standing "perf pass only if runtime actually hurts" posture.

**RESOLVED — the session ran and GPU SPH is BUILT** (series
`kindled-resident-cascade.md`, G1–G6): grid build + query, adaptive-h density,
symmetric hydro force with Monaghan viscosity, the CFL reduction, and a
GPU-resident no-readback minimum, wired onto `GpuResidentLeapfrog` behind
`simulate_snapshots --gpu`. It is **correct but not yet a win**: at QUICK it is
SLOWER than the CPU (52.5 s → 169.7 s), because 2500 gas is below the GPU
crossover, the device is under-occupied, and the frozen coarse `h_max`
over-gathers. **The performance verdict is deferred to large-N**, where it was
always the point; it is blocked behind the D4 max-h LBVH endpoint and adaptive
dt. So the standing posture holds — the CPU path is what ships, and the
`--gpu` branch is opt-in. Two live incompatibilities, both fail loud rather
than silently degrade: **adiabatic gas** (GPU adiabatic is deferred) and **star
formation**. The one structural hazard to remember: the frozen `h_max` is only
safe under CONTRACTION, so an expanding post-pericenter field silently breaks
Newton's third law with no gate going red — mitigated by re-uploading per
snapshot interval.

## Phase 2 — visual improvements (after M7f)

Ordered by value-per-effort; all compatible with the landed M7 contracts.

1. **Starlight scattering on gas** — DONE (plan `scattered-starlit-veil`):
   unshadowed single scatter from ≤ 8³ clustered stellar point lights,
   HG phase, `[look.gas] scattering`/`anisotropy` knobs, gasrich ships it
   ON (σ=800, g=0.5 from the QUICK A/B bracket).
   `scattering = 0` is gated bit-identical to the pre-scatter render,
   so the "judge the plain M7e look" decision stays open as a one-knob
   toggle. Per-light shadow volumes — DONE (plan `umbral-lantern-lattice`):
   baked 32³ light→sample transmittance per light (K×voxels compute
   prepass), `[look.gas] shadows` bool, gasrich ships it ON; off is gated
   bit-identical to unshadowed v1. Octree clustering + scatter tint — DONE
   (plan `tinted-octree-lanterns`): adaptive octree cut replaces the 8³
   binning (`REFINE_TOL` frozen at `1e-2`, K ≈ 18–24 lights/frame), and
   `[look.gas] scatter_tint` tints the scattered radiance (gasrich ships
   `[0.6, 0.8, 1.3]`); neutral tint is bit-identical. DDA/hierarchical bake —
   DONE (plan `hollow-lantern-stride`): empty-space skipping over an occupancy
   pyramid, **bit-identical** to the brute bake (a skipped sample adds
   κ·0·ds = 0, a float no-op, so the gate is `assert_eq`), ±1 dilation is the
   correctness argument and the mip pyramid is pure perf (2.1× → 8.3×);
   `[look.gas].shadow_bake = "dda"` opt-in, which `gasrich` ships.
2. **Camera / cinematics** — largely DELIVERED by the M6 series: the camera
   rig, orbit-tilt/dolly paths, the perspective projection with world-space
   vertex projection and surface-brightness-conserving 1/d² flux, and `[rig]`
   as scenario data with presets. Still open as the cheap-filler it was always
   meant to be: more rig kinds and shot-specific paths. Orthogonal to
   everything.
3. **HDR video encode** — long-standing deferral; EXR chain is ready for it.
4. **Blender gas consumer** — Cycles volumetrics reading the frame-data v2
   gas block. DESIGN always named Cycles best-in-class here; this is the
   contract's second consumer and a good format-stability test.
5. **Half-res gas march + upsample** — perf-gated only; do not build ahead
   of measured raymarch pain.
6. **Temperature-dependent gas color** — **DONE** (series
   `incandescent-nebular-veil.md`, H1–H5), unblocked by the energy equation.
   Renderprep deposits the internal-energy moment `N = Σ mⱼuⱼW` co-registered
   with ρ off ONE shared adaptive-h solve (`deposit_gas_with_temperature`); the
   CPU march and its WGSL mirror compute `ū = N/max(ρ, 1e-20)` and lerp a fixed
   cold→hot band (a temporally-constant uniform — a per-frame data max would
   flicker). `[look.gas.temperature]` is the scenario knob; absent ⇒ flat-tint,
   bit-identical, and the moment grids are never deposited. The showpiece is the
   `gasrich-adiabatic` preset (γ=5/3), which is EOS-conditional in practice:
   isothermal gas renders a correct flat tint. Deferred: `j = j(T)` emissivity
   coupling, multi-stop physical color curves, frame-data v3 (item 4).
   **Open:** the 2026-07-14 full-res look-dev picks were never baked back into
   the preset — see that plan's Status section.
7. **Grade + splat controls** — DONE, unlisted when this doc was written but
   real visual-track work (plans `pinprick-starfield`, `render-more-controls`).
   A flux-conserving screen-space PSF cap (`max_splat_px`) on BOTH projections;
   grade LEVELS (black/white/gamma, neutral is bit-identical); and a **local
   adaptive tonemap** — a per-pixel scalar gain from a large-σ low-pass of
   exposed luminance, applied before the unchanged global curve, hue-exact and
   never-brightening. The last one is the actual fix for the approach
   "white-blob": that blob is star-splat PILING, not gas, so the flux-conserving
   cap can only redistribute it, never reduce it. Baked as `[look.local_tone]`
   (a GRADE section — whole-frame, not gas-gated); `gasrich` ships strength 2.0.
8. **Star coloring dials** — DONE (plan in `dispersion-coloring-dials`):
   `--color dispersion` colors STARS by local velocity dispersion σ_v (the
   honest dynamical temperature of a collisionless system, T ∝ σ²), with two
   orthogonal toggles — `--dispersion-palette blue-arms|blackbody` and
   `--dispersion-reference full|luminous` (σ_ref over positive-σ rows only, so
   `luminous` drops dark halo particles from the scale). Defaults keep the
   shipped look. Note the deliberate NON-coupling: `blackbody` matches the gas
   temperature scale, but the shipped default `blue-arms` inverts it (cold
   tails blue, hot bulge amber) — stars and gas are on ONE scale only if you
   ask for it.

Standing rejection that shapes all of these: **no camera-dependent quantity
at prep time** (the D9/Doppler-hue rule). Any visual feature must compute
view-dependent terms at render time or it re-couples Contract 3 to a view
axis.

## Phase 3 — physics track

Two independent chains; interleave with Phase 2 as appetite dictates.

**Chain A — gas physics depth** (strictly ordered):
1. **GPU SPH** — **BUILT** (G1–G6, `kindled-resident-cascade.md`); see the
   resolved Phase-1 gate above. Correct, opt-in `--gpu`, but slower than the
   CPU at QUICK — the perf verdict is deferred to large-N and blocked behind
   the D4 max-h LBVH endpoint. Not compatible with adiabatic gas or star
   formation (both reject loud).
2. **Energy equation** — **DONE** (series `smoldering-thermal-ledger.md`,
   E1–E4). Adiabatic EOS via an evolved per-particle internal energy `u`
   (the computationally-lighter variant, NOT the Springel–Hernquist entropy
   formulation — that path stays open as a third `Eos` variant). Re-enables
   total energy as an oscillation-bounded conservation gate on the adiabatic
   *fixed-dt* path (D4 renegotiated below). E4 landed per-particle adiabatic
   CFL (`v_sig,i` with `c_s,i=√(γ(γ−1)u_i)`) and the positive-`u` floor
   (bounded, reported leak). It unblocked temperature-dependent color, which
   has since SHIPPED (Phase 2 item 6); the frame-data payload decision that
   item owed came out as "in-memory moment grid, disk format stays v2" — the
   D8 renegotiation below. Deferred: GPU adiabatic, grad-h `f_i` terms,
   Balsara switch.
3. **Radiative cooling/heating.**
4. **Star formation** — **DONE** (series `natal-ember-forge.md`, S1–S6, plus a
   smooth-interp follow-up). Dense converging gas converts to collisionless
   stars via the `Species` column with a `formation_time` column (snapshot v4),
   age-tinted at prep time; `[physics.star_formation]` + `[look.age]` are the
   scenario knobs and `gasrich-sf` is the shipped preset. The follow-up made SF
   compatible with the M6c Hermite subframe interp — an in-place conversion
   changes the splat count, which fixed-length interp cannot pair, so SF movies
   prep as `GasSplats::Hidden` (full-N, gas at zero brightness) and a newborn
   fades in for free. **Still open here: FEEDBACK** (the half this item
   originally bundled), and with it the two consequences this line predicted —
   the M6e density→blue proxy and the fail-loud `Q_gas ≥ 1` IC gate are both
   still in force, because conversion alone doesn't make fragmentation
   physical.
5. Accuracy riders, any time after M7b: grad-h terms, Balsara switch,
   individual/adaptive timesteps. GLOBAL block-adaptive dt is **DONE**
   (series `courant-quickening-cadence.md`, A1–A5) and E4 fed it the
   per-particle adiabatic CFL. INDIVIDUAL (per-particle power-of-two rung)
   timesteps are now **DONE** too (series `laddered-ember-cadence.md`,
   I1–I8 + I-grav): `[sim.individual]` is a layered toggle
   (`fixed-dt | hydro-only | hydro+gravity`), and **hydro-only is the shipped
   mode at 1.71× full-res**. hydro+gravity stays a droppable toggle, NOT the
   default: caching the tree across a block floods the finest rungs at full
   res (measured on both code paths; the QUICK 2.55× win is a QUICK-only
   artifact). The staleness-vs-chaos root cause is investigated and
   **unresolved** — the instantaneous force-injection controls are
   structurally confounded — which does not affect what ships. grad-h +
   Balsara still open.

**Chain B — scale + cosmology** (independent of Chain A):
1. **TreePM / ParticleMesh solvers** behind `ForceSolver` —
   `GravitySph<G>` is generic over G, so gas rides along untouched.
2. **Cross-step GPU state residency** for the tree solvers; the 10⁷–10⁸
   crossover measurement sets the BH knee from data.
3. **Comoving integration** — Friedmann a(t), Hubble drag (the isolated
   integrator lift DESIGN sketched).
4. **Periodic boundary conditions** — required by PM; the one place Chain B
   collides with current infrastructure (hash grid, Barnes-Hut, shock-tube
   harness all assume open boundaries). Budget it as real work, not a flag.
5. **Cosmological ICs** — Zel'dovich pancake gate, then Santa Barbara
   cluster (the eventual Chain A + Chain B meet-point).

Infrastructure deferrals, slot anywhere: checkpoint/restart in `sim`, HDF5
behind the `validation` feature.

## Standing constraints (do not violate; renegotiate explicitly)

- **h/ρ never stored in `State`** — `accelerations(&State)` is immutable;
  stored per-particle solver outputs go stale (D2's hard argument).
- **Voxel payload carries physical scalar FIELDS; the mapping stays render
  uniforms (D8, RENEGOTIATED by `incandescent-nebular-veil`).** The payload is
  ρ *and* the internal-energy moment `N = Σ mⱼuⱼW` (a genuine physics output,
  like ρ); what stays render-side is the *mapping* of those fields to
  color / emission / opacity. So a look change — colormap endpoints, the
  `[u_lo, u_hi]` band, κ, j — still iterates at re-render cost, never re-prep;
  the rule that moved is "one channel" not "no look at prep time". Test for a
  future channel: a physical field may be deposited, a look knob may not.
  The **serialized** frame-data format stays **v2 (ρ only)** — the moment grid
  rides in memory on the movie path, and the on-disk temperature channel is
  deferred with the Blender consumer below.
- **No prep-time camera dependence** — subframe cameras exist only at render
  time (D9; same rule that deferred Doppler hue).
- **Gas compositing is ordered, never additive-splat** — absorption does not
  commute (the CLAUDE.md gotcha).
- **Total energy gate is EOS-conditional (D4, renegotiated by the energy
  equation series).** ISOTHERMAL runs remain an implicit heat bath with NO
  energy gate (momentum + shock-tube oracle only). ADIABATIC runs on the
  *fixed-dt* path DO gate total energy — oscillation-bounded at the ~%-level
  (tolerance justified by the deferred grad-h `f_i` terms, not 1e-6). The
  *adaptive-dt* path forfeits it on both EOS (variable dt isn't symplectic);
  its gates are convergence-to-fine-reference + D2b contraction-staleness.
  The negative-`u` floor is a known, documented, bounded/reported
  non-conservation (`u ← max(u,u_min)`, energy injected is accumulated).
- **10⁸ gas ≠ this SPH** — CPU SPH is explicitly not the 10⁸ path; scale
  comes from GPU SPH or a different hydro method.

## The one strategic fork

**SPH vs. moving-mesh / AMR hydro.** Everything above is additive; this is
the only genuine either/or. The particle-only SoA `State`, snapshot format,
and kernel-deposition renderprep all assume Lagrangian particles — switching
hydro method later means rewriting the gas half. SPH's known weaknesses
(contact discontinuities, subsonic turbulence) are acceptable for merger
dust-lane visuals, which is the project's aim; the fork is recorded so the
choice is conscious, and it is **decided: SPH** for this project's scope.
