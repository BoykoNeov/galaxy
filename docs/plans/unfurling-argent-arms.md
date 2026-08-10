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

### S0 RESULT (measured 2026-08-10): **GO** — a barred spiral forms, and it tightens with N

All rungs: disk mass 0.4 vs unit Plummer halo, Q₀ = 1.2, ε = 0.02, 400
steps/rotation, **6 rotations** at R = 2R_d, same seed. Energy drift stays flat
at ~−5e-4 (no monotonic climb) at every rung, so the integrator is not in play.

| N (disk + halo) | σ_R at t = 48 | peak A₂/floor | late-run | retention | wall clock |
| --- | --- | --- | --- | --- | --- |
| 6k (2k + 4k) | 0.279 | 4.4× | 3.0× | 66% | 266 s |
| 15k (5k + 10k) | 0.250 | 6.4× | 4.8× | 75% | 255 s |
| 60k (20k + 40k) | 0.244 | 11.8× | 7.8× | 66% | ~20 min |
| 120k (40k + 80k) | 0.233 | **14.4×** | **12.3×** | 85% | **28 min** |

**The criterion, as written before the run, is met**: A₂ rises to many times the
shot-noise floor and is still there at the end — 14.4× peak, 12.3× late-run
mean, 85% retention, over the full **6 rotations** (the plan asked for ≥5; that
was not shaved). Every rung's energy drift is flat at ~5e-4 with no monotonic
climb, so the integrator is not manufacturing any of this.

**1. Heating flattens with N — it does not vanish.** σ_R goes 0.279 → 0.250 →
0.244 → 0.233. That is a decelerating trend, *not* the 1/N falloff pure two-body
relaxation would give, and the outer disk (R ≳ 1.4) still reaches Q ≈ 3.2 at
every rung. **More particles will not fix the outer disk.** That is the honest
read, and it is what makes the levers below matter for S3/S4 rather than being
optional polish.

**2. The morphology resolves with N: bar at 15k → barred spiral at 120k.** This
is the phase machinery doing the job it was built for, and it needed
[`phase_delta`] to be trustworthy — comparing folded phases by eye lets the same
profile be called either way, depending on which wraps the reader silently
allows.

- **15k, t = 48**: R = 0.22/0.37/0.51 read phase 0.186/0.175/3.131 (≈ 0 folded)
  — flat across radius, i.e. **a bar**, with the outer disk at 0.9–1.4× floor
  (non-detections).
- **60k, t = 48**: Δφ per bin is +0.073, +0.094, +0.145, +0.163 — same-signed but
  *tiny*, 0.475 rad over ΔR = 0.44. Do **not** quote this as a 66° spiral pitch:
  a drift this small over the bar's own radial range is a near-flat phase, i.e.
  still **the bar**, barely swept. Beyond R = 0.66 the disk collapses to ~2×
  floor — nothing to measure a pitch on.
- **120k**: detections run continuously from R = 0.07 to 1.24 at 3.6–13.0× floor.
  The phase is flat across R = 0.22–0.51 (**the bar**) and sweeps outside it, and
  the sweep is **predominantly negative across snapshots** — at t = 36 uniformly
  so (−0.039, −0.483, −0.178, −0.222, −0.546, −0.551, every bin a detection at
  3.1–11.2× floor). That is a clean trailing sweep of 2.02 rad over ΔR = 0.73:
  `R·dφ/dR ≈ 1.61` ⇒ pitch ≈ **32°**, squarely in the range real spirals occupy.
  At t = 48 the sweep is shallower over a wider span (pitch ≈ 44°).

So: **a bar with trailing arms off its ends — the SBbc morphology the Milky Way
has.** Two honest qualifications, both from the data rather than around it:

- **The pitch varies snapshot to snapshot** (≈32° at t = 36, ≈44° at t = 48, with
  mixed-sign bins at t = 24). That is the signature of **recurrent transient
  arms**, the known behaviour of isolated N-body disks — not one steady
  grand-design pattern. Promising a frozen two-arm spiral would be wrong.
- **There is no monotone pitch-vs-N trend.** The 60k number was measured on the
  bar, so "66° → 44° as N rises" is not a supported claim and was removed. What
  *is* monotone across all four rungs is amplitude, retention, radial extent of
  detections, and falling σ_R — which is what carries the verdict.

**3. It is a coherent rotating pattern, not structure-shaped noise.** The
discriminator is phase advance at *fixed* radius between consecutive snapshots: a
real pattern rotates steadily, noise re-randomizes. At 120k **all 12 radial bins
show a same-signed advance** in a narrow band (0.53–1.06 rad/snapshot), with
|mean|/scatter up to 4.55 over 11–20 qualifying pairs each. Noise would give
mean ≈ 0 with random signs. The advance also varies far less with radius than
*material* rotation would (which spans ~2× across this range and would wrap sign
at the inner radii), so this is a wave, not particles orbiting.

**Scale finding, which doubles as the S2 answer:** 120k particles ran 2400 steps
/ 6 rotations in **28 minutes** on the CPU Barnes-Hut path. The user's chosen
100k–200k budget is comfortably producible today, with no GPU work required.

### Consequences for the rest of the plan

The precondition is discharged: arms grow, persist, strengthen and tighten with
N, and no analytic-external-potential work is forced. What S0 *also* establishes
is that a stars-only isolated disk gives a **bar-dominated, open-pitch,
flocculent** spiral whose outer disk heats out regardless of N. Tightening that
toward the ask is the next scope call — the levers are:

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

None of these were run: the S0 question was "can arms grow," and it is answered.
Which lever to spend on is a scope decision that belongs to the user *with these
numbers in hand*, not a default to be picked here.

**(Pre-run contingency, retained for the record — not triggered.)** Had S0
failed, the honest answer would have been *"this needs an analytic
external-potential term first"* — a bounded, nameable piece of work (a
`ForceSolver` adding a closed-form halo `g`; the IC already computes exactly that
`g` for its rotation curve, so the physics is written and only needs wiring into
the force path). It would *not* have been a reason to silently fall back to the
companion-driven route the user declined.

**Where the code goes:** the pure, testable analysis in `xtask/src/lib.rs` and
the CLI reporter in `xtask/src/main.rs`, consuming a snapshot directory —
mirroring `rung-spread` (I0) and `grav-rung-spread` (I0b), which are the two
existing precedents for "a go/no-go measurement that leaves the shipped force
path textually untouched."

---

## Milestones after the gate

Everything below is **contingent on S0**, and S0's result may reorder it.

- **S1 — single-galaxy scenario kind. LANDED 2026-08-10** (`kind =
  "disk-plummer-single"` + the `spiral` preset). It was the predicted pure wiring:
  the `ExponentialDisk` IC is driven directly (no `DiskCollision`), two progenitors
  (halo 0, disk 1) instead of four, and no orbit.

  What the wiring actually cost, beyond adding a variant:

  - **`[orbit]` is now `Option`, enforced in BOTH directions.** The model match
    yields the progenitor count *and* whether the kind has an orbit at all, from
    one place, so those two facts about a model cannot drift apart. A missing
    `[orbit]` on an encounter is now an error rather than a silent default — that
    direction is the one a naive `Option` flip would have lost.
  - **Per-kind galaxy-key presence.** `[model]` is a strict superset of every
    kind's keys, so `galaxy` vs `galaxy1`/`galaxy2` is checked per kind (serde
    cannot express "these two, not that one" on a shared table) — same shape as
    `RigTable`'s per-kind knob checks.
  - **`inclination_deg`/`argument_deg` are rejected on the single kind.** They are
    measured against an orbital plane a single galaxy does not have, so accepting
    them would silently do nothing; the error names `[rig]` as where view angles
    live.
  - **Gas-free in v1, rejected loud.** Gas on ONE disk would silently touch four
    predicates written against the pair kind (`[look.gas]`-iff-gas, SF-needs-gas,
    `sound_speed`/`gas_look` gating, and the gas progenitor tag against a 2-entry
    palette), so it belongs to S3 where it is the subject. **S3 precondition
    noted:** `renderprep::palette_color` indexes `palette[progenitor % len]` — it
    wraps rather than panics, so a gas tag (progenitor 4) against a 2-entry palette
    would silently take the *halo* color. That must be handled explicitly, not
    discovered visually.

  The `spiral` preset carries S0's 120k GO configuration verbatim (40k disk + 80k
  halo, disk 0.4 against a unit halo, Q₀ = 1.2, ε = 0.02, 2400 steps = 6 rotations
  at ~400 steps/rotation), with S0's 15k rung as the QUICK preview. Its gates are
  **relational, not literal**: steps-per-rotation is computed from the disk's own
  orbital period, so the cadence S0 measured as converged still binds if someone
  re-derives `dt`.

  **Discharged end-to-end by a QUICK confirm render**
  (`M:\claud_projects\temp\s1_spiral_quick`, 61 snapshots → 481 frames): no parse
  test can show that the two-progenitor palette assumptions really are relaxed, and
  the pipeline runs the whole way through with no orbit and a 2-entry palette.
  `arm-strength` on those same snapshots reproduces S0's 15k rung — A₂ peaking at
  **5.3×** the shot-noise floor (S0: 6.4×), 3.5× late-run, 66% retention — which
  independently confirms the preset really is S0's configuration, measured by S0's
  own tool through the new code path.

  **But QUICK is a wiring preview, not a look preview: the arms are measurable and
  NOT visible there.** 5000 disk particles carrying a 10–38% density modulation,
  seen through 10000 halo dots, is below what an eye picks out. That cuts both ways
  and is written into the preset header — a featureless QUICK frame is *not*
  evidence of no arms, which is the same eyeball trap S0 was built to avoid. The
  visual showpiece is the 120k FULL run (S0: continuous detections at 3.6–13× the
  floor over R = 0.07–1.24), and producing it is S2/S4's job.

  One look knob had to move for a non-aesthetic reason: `frame_percentile` is 0.85,
  not the encounter presets' 0.92–0.98, because two thirds of the particles are an
  unbounded Plummer halo while the disk stops at `r_max = 2.0` — a percentile tuned
  on an encounter frames a small bright disk in a large empty field. The confirm
  render also forced `[look.local_tone] strength = 2.0` in: a single galaxy packs its
  whole disk mass inside R < 0.5 of a ~2.2-wide frame, so the core saturates into a
  flat white sheet the global curve cannot recover (the A/B is `frames` vs
  `rg_local2` in the retained dir). The rest of the look (palette, ramps, rig, splat
  size) is provisional and belongs to S4.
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
