# A big MW-like disk galaxy with blue spiral arms

Scoping doc, written 2026-08-10. The ask: *"simulate a big galaxy with a lot of
stars, like the Milky Way or Andromeda, with blue spiral arms."* Everything
shipped so far is a **two-galaxy encounter** at ~17k particles whose disks are
deliberately built **not** to have spiral structure. This plan takes the engine
to a single, well-resolved, self-gravitating disk that grows its own arms and
lights them blue with newly-formed stars.

**This is a scoping doc.** The first milestone (S0) is a **measurement that is a
go/no-go**. Do not write the scenario preset until the number is in hand.

---

## Scope call (made 2026-08-10 by the user, from three offered forks)

| Fork | Chosen | Rejected alternative |
| --- | --- | --- |
| How the arms arise | **Isolated disk, self-excited — but measure first (S0)** | Companion-driven grand design (cheaper, reuses the two-galaxy path) |
| How the arms go blue | **Star formation (physical)** — gas compresses in arms → young stars → age color | The `initial-radius` ramp (free, but a global gradient: arms would not be bluer than the gaps) |
| Compute budget | **Push to 100k–200k particles** | Stay near the proven ~20–50k / open-ended large-N hunt |

Consequence of picking *both* "SF blue" and "100k–200k": those two asks pull
against each other (gas+SF is the expensive path; N is going up). S2 and S3 have
to be costed together, not independently.

---

## Framing: "a lot of stars"

The Milky Way has ~10¹¹ stars. Nobody simulates that. The standard is 10⁵–10⁷
particles as a **sampling** of the stellar distribution — each particle is a
~10⁵–10⁶ M☉ parcel, not a star. The honest deliverable is *a well-resolved
disk*, not a Milky-Way star count.

Where this engine actually stands: `DESIGN.md:5` targets 10⁵–10⁶ and the
architecture was built for it (swappable `ForceSolver`, ~62 B/particle → <100 MB
at 10⁶), but **everything actually run here has been ~17k**, and the GPU path
measured *slower* than CPU at QUICK with the large-N verdict deferred
(`kindled-resident-cascade.md`, G6). So 100k–200k is architectural intent, not a
measured capability — S2 is a real timing pass, not a config edit.

Also on "MW-like": the Milky Way is **SBbc** — *barred*, with somewhat flocculent
arms. A self-gravitating N-body disk naturally produces a bar plus recurrent,
transient, multi-arm spirals. That reads MW-like. A frozen two-arm grand design
is *not* what this will produce, and promising one would be wrong.

---

## ⚠ CRITICAL: the binding constraint is numerical heating, and it fails SILENTLY

Spiral arms in a stellar disk are swing-amplified density waves. They need a
disk that is (a) **massive enough** to self-gravitate and (b) **cool enough**
(Toomre Q ≈ 1.0–1.5) to amplify. Both shipped disk presets are built to defeat
exactly this:

- `disk_mass = 0.15` against `halo = { mass = 1.0 }` — deliberately **submaximal**,
  documented in `ic/src/disk.rs` as *the stabilization mechanism*: "the rotation is
  dominated by the smooth halo potential and the cold self-gravitating disk stays
  close to its initial profile."
- `toomre_q = 1.5` — warm, chosen to *suppress* fragmentation over an encounter.

So step one is inverting both. But raising the disk mass and cooling it runs
straight into the constraint that no dial fixes:

> **There is no rigid / analytic external-potential term in this engine.** Every
> gravitating thing is a live particle (checked 2026-08-10: no `external`,
> `rigid`, or `StaticPotential` anywhere in `solvers/` or `sim/`).

A live halo sampled with a comparable number of particles heats the disk by
two-body relaxation and halo-particle shot noise. Heating raises Q, and a disk
with Q ≳ 2 does not amplify — the arms never grow, or grow and damp. **This
failure is silent**: it renders as a smooth, featureless disk, with no gate red
and no error. Discovering it *after* the 100k–200k scale work would be the
expensive way to learn it.

Two prior findings from this repo point at the same place and are inputs, not
speculation:

- **`equilibrium-IC-stability-validates-DF-shape`** — a virial ratio ≈ 1 does
  *not* validate the velocity DF; only an evolve-and-stay-put run does. An
  isolated-galaxy run **is** that test, and `ExponentialDisk` has never had it.
  Its own doc comments concede the sech² vertical layer is a *geometric* profile
  with `v_z = 0` that "settles toward the midplane and phase-mixes thinner" —
  declared fine for one encounter, never checked over the ~10 rotations this
  needs.
- **`cuspy-live-halo-disk-needs-resolved-cusp`** — "MW-like" implies a flat
  rotation curve, which points to NFW, which is precisely the case that
  over-rotates and flies apart unless the cusp is resolved. Either stay Plummer
  (safer, less realistic curve) or budget the resolution for the cusp. **Name the
  trade; do not pick it silently.** S0 runs Plummer first for that reason.

---

## S0 — the go/no-go: do arms grow, and do they survive?

A cheap experiment driving the **existing** `ExponentialDisk` IC directly. No
scenario-spec changes (S1 does that) — the point is to learn whether S1–S4 are
worth building at all, before any plumbing exists to bias the answer.

**Measure, do not eyeball.** A render of a noisy disk is exactly the thing a
human eye invents arms in. The primary observable is the mass-weighted Fourier
amplitude of the surface density, per radial bin, per snapshot:

```text
A_m(R, t) = |Σ_j m_j e^{i m φ_j}| / Σ_j m_j        (j over disk stars in bin R)
```

- `A_2` is the bisymmetric (two-arm / bar) power, `A_4` the four-arm power.
- `arg(Σ) / m` is the **pattern phase**, which distinguishes a coherent rotating
  pattern from uncorrelated noise, and lets a pattern speed be read off later.
- **The shot-noise floor is mandatory output.** For `N` particles at random
  phases, `E|Σ e^{imφ}|² = N`, so a *perfectly axisymmetric* disk still reports
  `A_m ≈ 1/√N` per bin. At 1000 particles/bin that is 0.032. A verdict that does
  not compare against this floor is meaningless — the tool prints both.

Secondary observables, which explain a null result rather than just recording it:

- **σ_R(R, t)** — direct heating readout. Arms that grow then vanish while σ_R
  climbs = numerical heating; arms that never grow while σ_R is flat = a
  too-stable configuration (disk fraction / Q), which is dial-fixable.
- **Q(R, t)** — coarse binned estimate, `Q = σ_R κ / (3.36 G Σ)`, with Σ from
  binned annulus mass and κ from the measured rotation curve. This is the number
  that says *"the disk heated out of the amplifying regime"* in one quantity.

**Sweep** (few rotations of wall-clock each, at modest N so it stays cheap):
disk-to-halo mass fraction, Q₀ ≈ 1.2, and **at least two (N_disk, N_halo)
points** — the N dependence is the whole question. Halo particle count is a
first-class variable here, not a filler: if arms appear only at large N_halo,
that is the "needs an analytic external potential" verdict in disguise.

**Success criterion, fixed before running:** `A_2` in the disk body rises to
several × the shot-noise floor and **persists over ≥ 5 rotations** rather than
decaying back into it. Persistent recurrent transients count as success;
this is a real disk behavior, not a compromise.

### S0 PRECONDITION RESULT (measured 2026-08-10): the timestep is calibrated, and the heating is real

Before sweeping anything, the experiment had to rule out its own worst
confounder: **an under-resolved timestep heats a disk exactly like live-halo shot
noise does.** Had that gone unchecked, S0 could have concluded "heating erases
the arms" when the truth was "the integrator did." Same seed, same N (2000 disk
+ 4000 halo), 2 rotations, `--steps-per-rotation` refined 16×:

| steps/rotation | dt | energy drift at t = 16 | σ_R at t = 16 |
| --- | --- | --- | --- |
| 100 | 0.080 | **+1.8e-2** (monotonic climb) | 0.2495 |
| 400 | 0.020 | +1.8e-4 | 0.2479 |
| 1600 | 0.005 | −3.2e-4 | 0.2404 |

Two readings, and they point opposite ways — which is the whole value of the
check:

1. **The integrator needed fixing.** At 100 steps/rotation energy climbs 1.8%
   monotonically — that run was heating itself. 400 steps/rotation is 100×
   better and 1600 buys nothing further, so **dt is converged at ~400
   steps/rotation** (`dt ≈ 0.02` here, and it scales with T_orb so it follows the
   model). That is now the sweep default, chosen from data rather than from a
   `dt·v/ε` hand-wave.
2. **The heating is NOT the integrator.** σ_R rises 0.143 → ~0.24 over two
   rotations and is essentially *unchanged* across a 16× dt refinement
   (0.2495/0.2479/0.2404). So the heating S0 is worried about is physical or
   particle-noise in origin, and survives into the real question: **does its rate
   fall with N?** (Two-body relaxation ∝ 1/N — if it does not fall, the
   external-potential precondition is the answer.)

That reordered the sweep on the advisor's call: **N is the dominant axis, so the
N-ladder runs first.** The (disk fraction, Q) variations only mean something if
heating flattens with N; if Q still doubles per rotation at the top rung, those
sub-sweeps would be measuring noise.

A side benefit worth keeping: the measured Q at t = 0 comes out at 1.0–1.3
against the IC's `Q₀ = 1.2` — an independent check that `toomre_q_profile`'s
estimator is sound, using the IC's own target as the oracle.

### S0 N-LADDER (measured 2026-08-10, in progress): heating falls with N, and what grows is a BAR

All rungs: disk mass 0.4 vs unit Plummer halo, Q₀ = 1.2, ε = 0.02, 400
steps/rotation, **6 rotations** at R = 2R_d, same seed. Energy drift stays flat
at ~−5e-4 (no monotonic climb) at every rung, so the integrator is not in play.

| N (disk + halo) | σ_R at t = 48 | peak A₂/floor | late-run | retention |
| --- | --- | --- | --- | --- |
| 6k (2k + 4k) | 0.279 | 4.4× | 3.0× | 66% |
| 15k (5k + 10k) | 0.250 | 6.4× | 4.8× | 75% |
| 60k (20k + 40k) | *pending* | | | |

Two things are already clear:

1. **Heating does fall with N**, as two-body relaxation (∝ 1/N) predicts — the
   2k-disk run reached σ_R ≈ 0.24 in *two* rotations, the 5k-disk run took
   *six*. The amplitude simultaneously strengthens and holds better (4.4× → 6.4×
   peak, 66% → 75% retention). So this is not the "arms cannot grow through halo
   noise" dead end, and the external-potential precondition is not (yet) forced.
2. **What is growing is a bar, not spiral arms.** This is the phase column doing
   the job it was built for. At t = 24 the inner four bins sit at phase ≈ 2.6,
   2.66, 2.60, 2.67; at t = 48 the bins at R = 0.22/0.37/0.51 read 0.186/0.175/
   3.131 (≈ 0 once folded into [0, π)). **Constant phase across radius = a bar.**
   The peak amplitude also sits at R = 0.22, inside one scale length. Meanwhile
   the outer disk heats to Q ≈ 2.5–3.5 and its amplitudes fall to 0.9–1.4× the
   floor — i.e. non-detections. The disk is making a bar and heating its
   outskirts out of the amplifying regime.

A bar is not itself a failure — the Milky Way is barred, and an SBbc reads as bar
*plus* arms. But bar-only is not the ask, so the open question is whether a
better-resolved outer disk stays cool enough to carry winding-phase structure
above its floor.

If it does not, the levers (in preference order, none of them yet run) are:

- **A cuspy halo or a central bulge.** The shipped `Plummer` halo is CORED, and
  cored halos are strongly bar-unstable; a central mass concentration raises an
  inner Lindblad resonance barrier that suppresses the bar and leaves the disk's
  spiral modes. `ic/` already has `Nfw`/`Hernquist`/`TruncatedNfw` and the runner
  hardcodes Plummer, so this is a flag, not new physics — but
  `cuspy-live-halo-disk-needs-resolved-cusp` applies and the cusp must be
  resolved.
- **Gas.** Worth flagging because it converges with the user's own scope call:
  gas is *dissipative*, so it resists exactly the heating that is flattening the
  outer disk here, and in real galaxies it is what makes arms sharp. The S3 "blue
  arms via star formation" route therefore also helps the S0 problem rather than
  merely riding on it.
- **Lower disk fraction** — weakens the bar, but weakens the arms too. A last
  resort.

**If it fails:** the honest answer is *"this needs an analytic external-potential
term first."* That is a bounded, nameable piece of work (a `ForceSolver` that
adds a closed-form halo `g` — the IC already computes exactly this analytic `g`
for its rotation curve, so the physics is written and only needs wiring into the
force path). Naming it as a precondition is a fine outcome for S0. It is *not*
a reason to silently fall back to the companion-driven route the user declined.

**Where the code goes:** the pure, testable analysis in `xtask/src/lib.rs` and
the CLI reporter in `xtask/src/main.rs`, consuming a snapshot directory —
mirroring `rung-spread` (I0) and `grav-rung-spread` (I0b), which are the two
existing precedents for "a go/no-go measurement that leaves the shipped force
path textually untouched."

---

## Milestones after the gate

Everything below is **contingent on S0**, and S0's result may reorder it.

- **S1 — single-galaxy scenario kind.** Cheap: pure wiring, no new physics.
  `ModelTable` (`xtask/src/spec.rs:646`) requires both `galaxy1` and `galaxy2`
  as non-`Option`, which is the only thing hard-wiring scenarios to pairs; the
  `ExponentialDisk` IC with its swappable `SphericalHalo` already exists. A new
  kind also needs `[orbit]` to become optional and the two-progenitor palette
  assumptions relaxed to one galaxy's worth.
- **S2 — scale to 100k–200k.** A measured timing pass, not a config change:
  where the CPU Barnes-Hut path tops out, whether the GPU-resident path finally
  wins above the crossover it lost at QUICK, memory, and snapshot I/O at this N.
  Softening `eps` must come down with N or the extra particles buy nothing —
  resolution is force resolution, not just particle count.
- **S3 — blue arms via star formation.** The chain exists (`natal-ember-forge`
  S1–S6, `[look.age]`) but is tuned to a *sprinkle*: `gasrich-sf` forms **329
  stars** over an entire merger. Blue arms need newborns to be a visually
  dominant, **arm-correlated** population — a real re-tune of `rho_thresh` /
  `efficiency` against the isolated disk's density regime, verified by
  correlating newborn positions against the `A_2` phase from S0's tool rather
  than by eye. Note SF is CPU-only (`simulate.rs:95` rejects GPU loud), which
  couples directly to S2's backend answer.
- **S4 — the hero render.** Single-galaxy framing (face-on for arms, or a slow
  tilt), and a re-tune of the resolution-literal look knobs: `max_splat_px` and
  `[look.local_tone].radius` are both documented as tuned at QUICK 360p and
  wanting ~3× at 1080p.

## Risks held open

- **Bar dominance.** A cool massive disk often forms a strong bar that consumes
  the spiral power. Real (MW is barred), but a bar-only disk is not the ask —
  `A_2(R)` shape separates the two: a bar is `A_2` concentrated at small R with a
  nearly constant phase, spirals are `A_2` at large R with a winding phase.
- **Vertical settling.** The `v_z = 0` sech² layer is unvalidated over this
  duration (see above); a thinning disk is *more* unstable, which flatters S0's
  verdict for the wrong reason. σ_z belongs in the S0 report for that reason.
- **The SF ↔ scale cost collision.** Named in the scope call; resolved at S2/S3
  with numbers, not by preference.
