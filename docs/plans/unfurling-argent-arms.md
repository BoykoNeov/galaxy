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

> **Measured later, and the mechanism named here did NOT survive** (2026-09-04,
> `../HURDLES.md` H2). The rigid-potential instrument this section asks for was
> built and run as a three-arm experiment. Doubling the halo particle count —
> halving each halo particle's mass, and so halving the relaxation heating rate —
> changed the outer heating by nothing. Halo shot noise is not what heats this
> disk; the live halo's dynamical *response*, and the strong bar it permits, is
> the suspect. The failure mode described above is still real and still silent —
> only its cause is different.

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
read — and it was re-tested head-on in `../HURDLES.md` H2 with a doubled
halo and survived unchanged. It is what makes the levers below matter for
S3/S4 rather than being optional polish.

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
**Confirmed and sharpened by the S2 RESULT below** (measured ladder to 280k; the
GPU is not merely unnecessary but *slower* above ~200k, and the real ceiling turned
out to be frame preparation rather than the solver).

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

## S0b — the denser-centre lever (scope call 2026-11-27, gate fixed BEFORE the run)

**Ask.** "Work on the proper representation of a spiral galaxy." The shipped
`spiral` render is faithful to its data (H12): a strong bar with faint arms. So the
gap is physics, not look. Of the levers listed above, the user chose the **denser
centre first**, measured, with gas + star formation (S3) to follow on whichever
disk wins.

**Why it should work.** The shipped Plummer halo is CORED, so the inner disk is
disk-dominated: inside R = 0.25 the disk outweighs the halo **2.5 : 1**. A
self-gravity-dominated centre is exactly what goes bar-unstable. Swap in a
**Hernquist** halo (ρ ∝ 1/r cusp) with the *same* total mass and the *same* mass
inside R = 2R_d = 1, and only the centre changes:

| R | Plummer a = 1: M_halo(<R) | Hernquist b = 0.6818: M_halo(<R) | disk M(<R) | disk : halo, Plummer → Hernquist |
| --- | --- | --- | --- | --- |
| 0.25 | 0.0143 | 0.0720 | 0.0361 | 2.5 → **0.50** |
| 0.5 | 0.0894 | 0.1790 | 0.1057 | 1.18 → **0.59** |
| 1.0 | 0.3536 | 0.3536 | 0.2376 | 0.67 → 0.67 (matched) |

b solves r²/(r+b)² = r³/(r²+a²)^{3/2} at r = 1, a = 1: b = 2^{3/4} − 1 = 0.6818.
Matching at R = 1 keeps the outer rotation curve, the orbital period (so `dt`),
and the outer disk's self-gravity — the part that swing-amplifies arms — unchanged.

**Honest prior.** Not a sure thing. A concentrated *live* halo also has more
resonant material to absorb a bar's angular momentum, which in long runs can make
bars *stronger* (Athanassoula & Misiriotis 2002); the cusp delays bar growth, and
whether that delay outlasts 6 rotations is what is being measured. A separate
stellar bulge is the next lever if this one fails.

**The run.** `isolated-disk --halo hernquist --halo-scale 0.6818`, everything else
S0's 120k GO rung: 40k disk + 80k halo, M_d 0.4, R_d 0.5, Q 1.2, ε 0.02, seed
`0x00C0FFEE`, 6 rotations at 400 steps/rotation. The disk *positions* are the
baseline's exactly (independent seed stream); only the halo and the disk
velocities built on it differ. **Baseline** = the retained S0 120k live run
(`M:\claud_projects\temp\s0_n120k`), not re-run.

**Validity checks (must pass, or the arm numbers mean nothing):**

- *Cusp resolved.* `isolated-disk --balance`: the halo-only Barnes-Hut pull at the
  disk particles over the analytic G M(<r)/r². Pass: ≥ 0.9 in every bin with
  r ≥ 0.1 (5 ε). A low-resolution cusp pulls several-fold too weakly and the disk
  flies apart (memory `cuspy-live-halo-disk-needs-resolved-cusp`).
- *Timestep still converged.* `arm-strength --energy`: |ΔE/E| stays ≤ 1e-3 and
  oscillates rather than climbs (the cusp shortens central orbit times, so S0's
  dt calibration does not automatically carry over).

**Gate** — `arm-strength --rmax 1.746 --detail 25`, read over the last third of
the run (t ≥ 34, 8 snapshots) by the script in the run directory:

| quantity | baseline (Plummer) | GO needs |
| --- | --- | --- |
| BAR: mean A₂/floor at R = 0.218 | 9.54 | **≤ 4.8** (halved) |
| ARMS: mean of max A₂/floor over R = 0.655–1.237 | 6.78 | **≥ 5.0** |
| TRAIL: snapshots with net-trailing phase over the arm bins | 6/8 | **≥ 5/8** |

Readings fixed in advance: **GO** → a `spiral`-variant preset on the Hernquist
halo, and S3 (gas) builds on it. **Bar halved but arms < 5** → the centre
over-stabilised the disk; the next knob (cooler Q or heavier disk) is the user's
call. **Bar not halved** → the halo cusp is not enough; a stellar bulge is next.

### S0b RESULT (measured 2026-11-27): **NO-GO** — the denser centre made the bar 3.3× STRONGER

Run `W:\temp\claude\denser-centre\hernquist_120k` (1374 s, release, CPU),
readouts `hernquist_detail.txt` / `baseline_plummer_detail.txt`, face-on montage
`faceon.png` beside them.

**Validity — both checks pass.** Halo-only pull / analytic, Hernquist: 0.967 at
r = 0.218, 0.997–1.011 from 0.364 out (Plummer: 0.92 inner bin, 0.96–1.006 beyond).
The innermost bin (r < 0.146, ~3.5% of the disk) gets **0.79** — the softening
deficit on a 1/r cusp, inside the pre-registered r ≥ 0.1 cut, far from the
several-fold collapse of an unresolved cusp. Energy: worst |ΔE/E| = 8.3e-4,
bounded and oscillating (−7.6e-4 → −2.1e-4 → −6.0e-4), so the matched `dt` (same
T_orb, 0.02003) still holds.

| quantity (t ≥ 34, 8 snapshots) | Plummer baseline | Hernquist | GO needs |
| --- | --- | --- | --- |
| BAR: A₂/floor at R = 0.218 | 9.54 | **31.76** | ≤ 4.8 — **FAIL** |
| ARMS: max A₂/floor, R = 0.655–1.237 | 6.78 | 35.24 | ≥ 5.0 — passes, but **is the bar** |
| TRAIL: net-trailing snapshots | 6/8 | 7/8 | ≥ 5/8 — passes, but **is the bar** |

**ARMS and TRAIL pass on paper and must not be read as arms.** At t = 48 the m = 2
phase is FLAT (1.94–2.05 rad) from R = 0.07 out to R = 0.95: a single straight bar
of amplitude 0.6 reaching ~2 R_d, i.e. into the very bins the gate reserved for
arms; its "trailing" sums are −0.3…−0.7 rad of near-flat phase. The gate was
written for S0's short bar and could not tell a long bar from arms — a lesson for
the next gate: require WINDING (|Δphase| across the arm bins), not just a sign.
The disk also ran much hotter (mean σ_R 0.342 vs 0.233 at t = 48).

**What it did instead — the unexpected part.** The Hernquist disk grows a
**clean two-armed grand-design trailing spiral** first: at t = 10 the phase winds
1.58 → 0.15 rad over R = 0.5–1.5 at 9–25× the floor, and the face-on map at t = 12
(1.5 rotations) is the textbook two-armed spiral the baseline never shows. Then it
goes spiral (t ≈ 8–14) → ring + bar (t ≈ 24) → long thin bar (t ≥ 34). That is the
Athanassoula & Misiriotis (2002) prior from the plan coming true: a concentrated
halo first holds the bar back and lets the disk's own spiral modes grow, then
feeds the bar angular momentum until it dominates.

**Confound, noted (does not change the verdict).** The Hernquist inner disk
started colder and slightly over-rotating: constant-Q σ_R → 0 at a cusp centre
(H3's pinned caveat; t = 0 σ_R at R = 0.073 / 0.218 is 0.108 / 0.155 vs
Plummer's 0.172 / 0.212 — the same target Q, but less random motion in absolute terms)
plus the 0.79 softened-force shortfall inside r = 0.146 against an analytic-v_c
IC. Both could have helped seed the bar; a hot bulge would remove both.

**The spiral phase survives the real renderer.** The shipped `spiral` look,
`--reuse-snapshots` on steps 500/600 (`render_spiral_phase\`) shows a readable
two-armed spiral — the first frame of this series where the arms are visible —
and on steps 2300/2400 (`render_bar_phase\`) a bright straight bar in a round disk.
The disk sits small in frame (the frame percentile reaches into the Hernquist
halo's longer r⁻⁴ tail), a framing knob, not physics.

**Reading, as fixed in advance:** bar not halved ⇒ the halo cusp is not the
lever; a hot **stellar bulge** is the next physics lever. The spiral phase found
here is a second, cheaper route to the picture (a movie window over the spiral
phase); which to take is the user's call.

---

## S0c — a hot stellar bulge (scope call 2026-11-27, everything below fixed BEFORE the run)

**Ask.** After S0b the user chose the bulge: a hot, non-rotating ball of old stars
at the centre, the classic bar suppressor (it raises the inner Lindblad resonance
barrier and makes the centre dynamically hot).

**Model.** S0's disk (40k, M_d 0.4, R_d 0.5, Q 1.2, ε 0.02, seed `0x00C0FFEE`) in
S0's cored Plummer halo (a = 1, 80k), plus a **Hernquist bulge M_b = 0.1
(B/D = 0.25), a = 0.1 (0.2 R_d)**. **Mass inside 2R_d is matched to the
baseline** by lightening the halo to **M_h = 0.7662** (halo M(<1) 0.2709 + bulge
M(<1) 0.0826 = the baseline halo's 0.3536), so v_c, T_orb, dt = 0.02003 and every
snapshot time line up with S0. Halo positions are unchanged (the Plummer sampler
uses mass fractions only); its velocities scale. Cost of matching, noted: a
lighter halo can absorb less bar angular momentum.

**IC design (`ExponentialDisk::with_bulge`).** The disk's v_c and κ include the
bulge; bulge stars have the disk particles' mass, are tagged `Progenitor(2)`,
come AFTER the disk, draw from their own PRNG stream and are recentred on their
own, so halo + disk positions are bit-identical to the same disk without a bulge.
Bulge velocities come from Eddington inversion of the bulge density in the
**total** spherical potential (halo + bulge + the disk's spherical average, the
same approximation the rotation curve already uses), so the bulge starts in
equilibrium with everything, not just itself. Gated against the isotropic Jeans
equation, an independent oracle. Rejected loud in v1: bulge + gas, and bulge in
`DiskCollision` (tag 2 is the second galaxy's halo there).

**Validity checks (pass lines fixed now):**

- *Centre resolved.* The `--balance` probe, generalised: halo AND bulge massive,
  measured at the disk + bulge particles against G(M_h + M_b)(<r)/r², in 10 bins
  over r < 0.5. Pass: ≥ 0.9 in every bin centred at r ≥ 0.06 (3ε). 14% of the
  bulge mass sits inside 3ε, so this is the check that can fail. On failure the
  cheap probe chooses between ε = 0.01 (then re-measure dt) and a = 0.2.
- *Timestep.* Total energy cannot see a mis-integrated core holding a few % of the
  mass, so: one rotation at 400 vs 800 steps/rotation, comparing the bulge's 10 /
  50 / 90% mass radii and the halo's 10% radius at t = T_orb. Pass: the two runs
  agree within 3%, and the bulge's 50% radius moves ≤ 10% from t = 0.
- Energy: |ΔE/E| ≤ 1e-3 and oscillating, as before.

**Gate v2** (`W:\temp\claude\denser-centre\gate2.py`). S0b showed fixed arm bins
plus a trailing sign let a long bar pass as arms. Per snapshot: BAR = A₂/floor at
R = 0.218. If BAR ≥ 3 the bar extends outward while A/floor ≥ 3 and the phase stays
within 0.35 rad of the R = 0.218 phase. Otherwise there is no bar and the arm
search starts at R = 0.218. ARMS = the longest run of consecutive bins beyond the
bar's end, up to R = 1.237, with A/floor ≥ 4. They count only if the run spans
≥ 3 bins AND winds by W ≤ −0.6 rad (trailing). Verdicts on what exists already,
recorded before the bulge run so the gate is calibrated on known answers:

| run | snapshots with arms | late (t ≥ 34) mean BAR | late arms | reads as |
| --- | --- | --- | --- | --- |
| Plummer baseline (S0) | 5/25, scattered | 9.54 | 3/8 | bar + intermittent faint arms ✓ |
| Hernquist (S0b) | 7/25, t = 10–18 | 31.76 | 0/8 | spiral phase, then a long bar ✓ |

**Centre probe, run 2026-11-27 (before any evolution).** At ε = 0.02 the
spheroid pull in the r = 0.05–0.1 bin is **0.836 → FAIL**. Of the two pre-named
fallbacks, ε = 0.01 (a = 0.1) **passes** (0.936 at r = 0.075, ≥ 0.967 beyond) and
a = 0.2 at ε = 0.02 (halo re-matched to 0.8037) **fails** (0.811). So S0c runs at
**ε = 0.01**. Halving ε also changes the disk's own force resolution, so the
comparison is no longer against S0's ε = 0.02 run alone: a **matched control** —
the bulge-free S0 galaxy (unit Plummer halo) at ε = 0.01 — runs too, and the BAR
halving is judged against THAT control's late mean BAR, not 9.54. (Both numbers
are reported.) The timestep A/B above runs at ε = 0.01.

**Timestep A/B, run (ε = 0.01, one rotation, `dt_ab_radii.txt`): PASS.** At
t = T_orb, 400 vs 800 steps/rotation: bulge r10 0.0495 / 0.0498, r50 0.2035 /
0.2013, r90 1.2527 / 1.2552, halo r10 0.2933 / 0.2936 — all within 1.1% (line:
3%). Bulge r50 moves 0.2251 → 0.2035 = −9.6% from t = 0 (line: ≤ 10%, a narrow
pass), almost all of it in the first quarter rotation, then flat.
**Not predicted — the halo contracts at the start, in the baseline too.** Halo
r10 0.524 → 0.265 by t = 2 here, then holds; S0's own run does the same (r10
0.524 → 0.312, r50 1.304 → 0.885 by t = 2). The halo is drawn from its *isolated*
Plummer DF and ignores the disk's (and now the bulge's) pull, so it falls inward
once. Pre-existing and shared by both arms; the bulge's −9.6% is it riding that
contraction. Logged as `../HURDLES.md` H13.

**GO line:** late mean BAR ≤ 4.8 (half of baseline) AND arms in ≥ 5/8 late
snapshots. Readings fixed in advance: **GO** → a bulge preset (needs a third
palette entry: tag 2 would wrap to the black halo colour on today's 2-entry
palette) and S3 builds on it. **Bar halved, arms < 5/8** → the bulge
over-stabilised; the arms need a cooler or heavier disk, or gas. **Bar not
halved** → a heavier bulge (M_b 0.2) is the one follow-up worth a run, then gas.

### S0c RESULT (2026-11-27): NO-GO on the line fixed in advance — and what the bulge did instead

Runs (120k + 9612 bulge stars, ε = 0.01, 6 rotations, 25 snapshots), all under
`W:\temp\claude\denser-centre\`: `bulge_120k\` and the matched control
`control_eps010\`; readouts `*_detail.txt` (`arm-strength --rmax 1.746 --detail
25 --energy --eps 0.01`), verdicts `*_gate2.txt`, bulge radii `bulge_120k_radii.txt`,
face-on montage `faceon_bulge.png` (rows: control, bulge; t = 0, 12, 14, 24, 26,
40, 48).

| run | snapshots with arms | late (t ≥ 34) mean BAR | late arms | max \|ΔE/E\| |
| --- | --- | --- | --- | --- |
| S0 baseline, ε = 0.02 | 5/25 | 9.54 | 3/8 | — |
| **matched control, ε = 0.01** | 1/25 | **12.84** | 0/8 | 5.8e-4 |
| **bulge, ε = 0.01** | **11/25** | **18.75** | 3/8 | 9.1e-4 |

**Verdict: NO-GO.** The line was late BAR ≤ half the control (≤ 6.42; ≤ 4.8 against
S0's 9.54) AND arms ≥ 5/8. The bulge did not halve the bar — the late bar is
1.46× the control's (2.0× S0's) and still rising at the end (26.8 vs 15.1 at
t = 48). Halving ε alone already moved the bulge-free bar 9.54 → 12.84.

**What the bulge did instead (not a soft GO — recorded because the line does not
see it):**
- *Early it does hold the bar down* — BAR 4.4 vs 5.8 at t = 8, 6.3 vs 9.4 at
  t = 10 — but only for ~1.5 rotations.
- *Late the bar is SHORTER but stronger at its centre.* The bulge run's bar
  ends at R ≈ 0.22–0.36 all run; the control's grows to 0.65–0.80 by t = 42.
- *The arms are far better.* Arms in 11/25 snapshots vs 1/25, spanning
  R = 0.36–1.24 with trailing winding down to W = −2.95 rad, peaks 15–23× the
  noise floor (control: ≤ 10×). They RECUR, in three episodes (t ≈ 10–16, 22–28,
  38–42), instead of S0b's single phase. The face-on montage shows a clean
  two-armed, wound spiral at t = 12–14 — the clearest spiral this project has
  produced — and an S-shaped bar-plus-arms at t = 24–26; both runs end barred.

**Validity lines.** Centre probe and timestep A/B pass (above). Energy passes in
both runs: the drift is one step of −9.1e-4 (bulge) / −5.8e-4 (control) in the
first quarter rotation — the halo contraction (H13) — then relaxes back toward 0;
it does not grow. *Bulge size over the full run:* the ≤ 10% line was scoped to the
one-rotation check, where it passed (−9.6%). Over six rotations the bulge r50 dips
to −14.7% (t = 26) and ends at −12.8%. All of it happens by t = 2 (H13); from t = 2
on it holds 0.192–0.204 (±3%). A tighter bulge would, if anything, fight the bar
harder, so this does not explain the NO-GO.

**Next lever: a user call.** The pre-registered follow-up (a heavier bulge,
M_b 0.2) assumed a bulge weakens the bar; here the late bar grew stronger, which
undercuts that reasoning. The candidates are a heavier bulge, gas, the H13 halo
fix, or a showcase render of the arm-rich bulge run.

**User call (2026-11-27): the showcase render.** The movie pipeline has no bulge
in its scenario model and checks the particle count, so it reuses the run's
snapshots through a COPY with the bulge's tag 2 rewritten to 1 (bulge stars drawn
as disk stars, same particle mass 1e-5), and a temporary copy of `spiral.toml`
counting 49612 luminous stars. All under `W:\temp\claude\denser-centre\`:
`render_bulge_dim\movie.mp4` (+ its `spiral_bulge_dim.toml`, `frames\`) and the
A/B sheet `render_ab.png` (rows: shipped exposure 0.03, 0.01, bulge drawn black;
columns t = 12, 14, 26, 40). At the shipped exposure the bulge saturates the
whole centre (peak pixel 1725 vs 444 for S0b's render) and no arms show; hiding
the bulge still leaves a burnt core. **Exposure 0.01 with the bulge visible reads
best:** a bright round bulge with wound two-armed structure around it at
t = 10–16, an S-shaped bar-plus-arms at t ≈ 26, a bar by t = 40. The arms are
faint against the disk's shot noise — one colour, no gas — so this is a
"spiral with a bulge" look, not a grand-design showpiece. Not shipped as a preset:
that needs a scenario-level bulge (model + count + a third palette entry).

## S3 — gas and star formation in the spiral (scope call 2026-11-27, gates fixed BEFORE the full run)

**Ask.** The user, after the bulge movie: "all stars appear the same color, our aim
is realistic looking spiral galaxy, so maybe gas and star formation in the arms (or
just density of stars?), your call". Real spiral arms are blue because young,
bright stars are born there from gas that the arms compress. Colouring old stars by
density would fake that; the original scope call already chose "blue via STAR
FORMATION (physical, not the cheap initial-radius ramp)". So: gas plus star
formation. The density colouring stays the fallback if gas cannot be produced.

**Model.** The `spiral` preset unchanged (40k disk stars, 80k Plummer halo, ε 0.02,
dt 0.02, Q 1.2, seed `0x00C0FFEE`). It is NOT built on the bulge run, because a
bulge cannot carry gas in v1. Added:
- **Gas = 15% of the disk mass** (the Milky Way's gas is ~10–15% of its disk). It
  takes that share of the same exponential, so the rotation curve is unchanged.
- **8000 gas particles.** That makes a gas particle about as heavy as a star
  particle (7.5e-6 vs 8.5e-6); unequal masses would heat the lighter species.
- **Isothermal sound speed 0.04.** That gives v_c/c_s ≈ 20 (MW ≈ 22) and a gas
  Toomre Q of 1.6 at its minimum (R = 0.26) and 2.6 at R = 1. That is cold enough
  to respond to the arms; the IC refuses Q < 1.
- **Balsara switch on.** Plain artificial viscosity reads shear as compression and
  drives false inflow in a rotating disk (`../HURDLES.md` H4).

Gas is tagged `Progenitor(2)` in the single kind (re-tagged from the IC's 4), and a
star formed from gas keeps that tag. So the palette is [halo, disk, gas-born stars].

**The timestep trap, closed by construction.** The adaptive gas driver sizes its
step from the gas alone, with no cap. Warm, quiet gas would let the stars step far
above the 0.02 that S0 measured as converged, and the disk would heat with no
warning. First plan: `[sim.individual] mode = "hydro-only"` with
`dt_base_cap = 0.02` (stars on the base rung at ≤ 0.02, gas subcycling below).
**Measured too slow, replaced:** the probe below cost 152 s for the first
interval on that driver against 64.5 s on the adaptive driver (which rebuilds
the gravity tree once per step, not on every fine tick). So the adaptive driver
gained a hard ceiling, `[sim.adaptive] dt_max` (default ∞ = byte-identical,
TDD'd in `sim::plan_block`, shared by the CPU and GPU adaptive drivers), and
the run uses `dt_max = 0.02`. Every step is then ≤ 0.02 for stars and gas alike.

**Cost probe (full counts, 80 steps = 1.6 time units, `W:\temp\claude\spiral-gas\`).**
On the individual driver: 427 s, with the second interval 1.8× the first while
the gas settles. That is 7.6× the gas-free cost, ~3.6 h for 6 rotations, hence
the switch. Two findings on the way:
- *A latent IC bug:* `ExponentialDisk::sample_gas` never filled the `u` /
  `formation_time` columns for gas rows (both newer than the sampler; the pair IC
  rebuilds its State, so it never surfaced). Fixed, TDD.
- *A hole at the disk centre at t = 0.8* (stars inside R < 0.1: 726 → 163) is
  NOT the gas: the gas-free preset gives 161. It is a start-up swing of the
  central stars that refills by t = 2. Logged under `../HURDLES.md` H13.

The probe's gas also collapses vertically at the start: its sampled layer
ignores the stars' and halo's pull, so z_rms(R < 1) goes 0.040 → 0.015 and the
central gas density rises 5× by t = 1.6. That start-up surge is not arm
compression. The density threshold is therefore read from the settled disk.

**Threshold method changed (2026-11-27, before any SF run; pass lines
unchanged).** A gas-only run cannot reach t ≈ 10–14 affordably: with nothing
removing the densest gas, the step keeps shrinking. Intervals took about 65 s,
181 s and 383 s; the solver's own per-particle limit at t = 1.6 is 0.0015.
Measured with the real solver (`GravitySph` on the snapshots):
- *Cost per force evaluation is flat* (0.69 → 0.74 s; gravity 0.47–0.54 s);
  only the step count climbs.
- *The step is set by a few hundred central gas particles:* the ring the
  start-up swing throws out to R ≈ 0.2, which then crashes back in (t = 0.8–1.6),
  and then gas falling into R ≈ 0.05 (t = 2.4). That is the `../HURDLES.md` H13
  start-up, not the arms.

Gas spiral filaments already exist by t = 2.4. So the threshold is read there:
- gas density median 0.31;
- p90 1.9;
- the R = 0.3–0.6 band's p90 2.0;
- the centre 3–8.

ρ_thresh = 1.0 sits between the background and the arm peaks. Efficiency 0.05
per free-fall time; age fade τ = 2. First a short run to t = 4, to check that the
wall time per interval stops climbing and to see where stars form. Expected risk,
written now: an early central burst (a blue centre at t ≈ 1–3, the opposite of a
real galaxy) from that same start-up pile-up. Gate line 2 is what catches it.

**Short run to t = 4 (`W:\temp\claude\spiral-gas\sf4\`, 2026-11-27).**
- *Timing:* intervals of 61, 166, 345, 222 and 269 s. The SF run is slower than the
  gas-only one at first, then stops climbing once the central knot is converted
  (580 stars formed, 92.8% of the gas left).
- *What formed:* by t = 3.2–4.0 the gas has gathered into a round ring, R ≈
  0.45 → 0.6, with a hole in the middle, and the new stars sit on it. Not arms.

**Gate script bug, found and fixed before any verdict (pass lines unchanged).**
- *The bug:* `sf_gate.py` line 1 wrapped *twice* the angle difference into
  −90°…+90° and then halved it. That can never exceed 45°, so every star counted
  as on-arm, and the first reading of the short run said "100%".
- *Fixed:* it now wraps the plain difference (the m = 2 fold) before the ±45° test.
- *Null test (each young star given a random angle):* 42% and 54%, which is chance.
- *Real reading after the fix:* 54% and 60%, also chance, as a ring should score.

**The ring is the start-up wave (H13), and the gas-free disks shed it.**
- *Comparison* (`ringcheck.png`): old stars of the gas-free control
  (`denser-centre\control_eps010`) and of the bulge run (`denser-centre\bulge_120k`)
  at t = 2–10.
- *Both ring the same way:* a ring leaves the centre, crosses the disk (R ≈ 1.2 at
  t = 6) and is gone by t = 8. In the bulge run a two-armed spiral starts at t = 10.

**Stop rule for the full run (`sf48\`), fixed before its snapshots exist.**
- *Moved from t = 6.4 to t = 8.8.* The gas-free disks still ring at t = 6, so the
  earlier point could not tell the two cases apart.
- *If at t = 8.8 the gas is still a closed ring and the gate finds no arms,* the gas
  is holding the wave the stars shed. Then stop, and fix H13 (draw the halo's
  velocities in the full galaxy potential, the way the bulge is already drawn)
  before any bulge + gas run.
- *Note:* the gas run uses ε = 0.02, the control ε = 0.01.
- **Outcome at t = 8.8: the rule fired as written, and the run was kept going (user
  call).** Two checks made afterwards show neither condition is decisive this early:
  - *No arms yet is normal here.* The gas-free no-bulge control (`control_eps010`)
    has no gate arms until t = 16. The bulge run shows them from t = 8.
  - *But the no-bulge galaxy barely makes arms at all.* Over the whole run the
    gas-free control finds arms at only 4 of 25 checks (t = 16, 30, 44, 48), below
    the 5-of-25 line. The gas-free bulge run finds them at 16 of 25. So if `sf48`
    fails the arms line, that is the galaxy, not the gas. The bulge + gas run is
    the real test of whether gas sharpens arms.
  - *The gas ring is not stuck.* In the radial gas profile, the outer gas peak follows
    the star wave outward (0.83 → 1.53 for gas, 0.78 → 1.58 for stars, t = 4.0 → 8.0)
    and fades. The inner "ring" is the rim of the central gas disc, which moves slowly
    outward (R ≈ 0.47 at t = 5.6 → 0.73 at t = 8.8). *Two readings fit that profile:*
    the disc refilling the gap the wave swept, or a ring the growing bar drives
    (bar strength 2.4 → 9.2 over the same time, and a slowing bar moves its rings
    out). Before H13 is called the fix, check whether the rim radius tracks the bar
    length. If it does, the H13 fix may not remove the ring.
  - *Score so far:* bar strength climbs from 2.4 to 9.2 (t = 6.4 → 8.8), 84% of the gas
    is left, and on-arm young stars average 60% against the 65% line.
  - The decision moves to the end of the run. If arms never form, fix H13 before
    bulge + gas.
- **Final outcome (run ended t = 48, 2026-11-28; log `W:\temp\claude\spiral-gas\gate_final.log`,
  montage `faceon_sf48_final.png`).** Scored against the lines below:
  1. **On the arms: FAIL**, 60.5% (33 snapshots with ≥ 30 counted young stars;
     each holds only 10–80 stars, so single rows are noisy). In the montage the
     formed stars sit mostly in a central clump while the gas row shows clear,
     many-armed trailing spirals. Reading from the pictures, not measured: stars
     form where the gas piles up in the middle, not along the arms.
  2. **Keeps forming: PASS**, 31.4% of the formed mass after t = 24; 62.8% of the
     gas left at t = 48.
  3. **Stellar arms: PASS, and the guard above did not trigger.** At the control's
     2.0 spacing (nearest snapshot to each check) the old-star disk shows arms in
     10 of 25 checks (13 with the other tie-break; 27 of all 61 snapshots, t = 14.4
     – 41.6), against 4 of 25 for the gas-free no-bulge control. Not a claim that
     gas causes arms: the gas run's star disk is also 15% lighter (disk mass
     scaled by 1 − f), and it is one realization.
  4. **Step: PASS** by construction (`dt_max = 0.02`).
  - The bar column jumps between neighbouring rows (11.1 → 5.0 → 8.1 at
    t = 36.8–38.4) and reads 2.4 at t = 48, so the "2.4 → 9.2" climb quoted at
    t = 8.8 is not a trend. Do not quote bar strength from single rows.
  - The ring-vs-bar check is moot: arms did form.
  - **The movie shows none of this.** Frame 300 of the run's movie is a pale round
    cloud of dots with a white core: no arms, no visible gas, no blue young
    stars. The halo is already black and the camera is near face-on (10–30° tilt),
    so the arms are buried by the 40k evenly bright old stars and the
    0.03 exposure set for the bar. The physics made gas arms; the picture does
    not show them yet. That is the look pass's job.
  - Pre-fixed reading for line 1: tune the threshold before anything else. Next
    run awaits the user's call (threshold tune vs the bulge + gas probe).

**Tuning method, fixed now** (the merger's numbers do not carry over):
- *Density threshold.* Set between the gas density at t = 0 and the arm peaks at
  the first arm episode (t ≈ 10–14), read from the gas column of a gas-only run.
- *Efficiency.* Chosen so the gas is not used up early: the depletion time should
  be at least about twice the run.
- *Age tint fade time.* A fraction of a rotation (about 2 of 8). With the merger's
  6, young stars would drift off the arms and the blue would smear into a ring.

**Gate (`W:\temp\claude\spiral-gas\sf_gate.py`).** Per snapshot:
- Gate v2's bar end and arm run, read off the OLD stellar disk (tag 1).
- *Young stars* = formed stars younger than the fade time.
- *On-arm fraction* = the share of young stars, in bins beyond the bar's end out to
  R = 1.237 where the old disk's A₂/floor ≥ 3, that lie within ±45° of the nearest
  old-disk m=2 crest. A uniform spread gives 50%.

Lines:
1. **On the arms:** mean on-arm fraction ≥ 65%, over the snapshots with ≥ 30
   counted young stars.
2. **Keeps forming:** ≥ 25% of the formed mass forms after t = 24, and ≥ 30% of the
   gas is left at t = 48.
3. **The stellar arms survive:** gate v2 finds arms in ≥ 5/25 snapshots, S0's
   own count.
4. **Stars stay calibrated:** the base step never exceeds 0.02 (by construction;
   confirmed from the run's step log).

No energy line: isothermal gas is a heat bath, so total energy is not conserved by
design.

Readings fixed in advance:
- **All pass** → a gas preset and the look pass: the age tint, a young-star
  luminosity boost if the blue is too faint, and the gas look retuned for this
  density regime.
- **1 fails** → stars form, but not on the arms: tune the threshold before
  anything else.
- **2 fails** → efficiency down, or more gas.
- **3 fails** → the gas changed the disk's dynamics; report it before anything is
  shipped.

---

## S3b + S3c — the picture pass and the bulge + gas run, side by side (planned 2026-11-28; both RUN — S3c full run finished 2026-12-02, results under "Step 2 result")

**Ask (2026-11-28).** The user picked both next steps offered after `sf48`: (1) a
picture pass on the `sf48` data, to make the gas arms and young stars visible in the
movie, with no new simulation; and (2) a bulge + gas test, first a short probe and
then the full run. Both are to run at the same time, in a later session. This
section is the plan for that session.

**Why the young stars are in the centre (answer given to the user 2026-11-28; a
reading, not a measurement).** Star formation uses one fixed density threshold
(ρ_thresh 1.0). The central gas sits at 3–8, so it crosses the threshold easily
and all the time. The arm peaks sit near 2, so they only just cross it. Raising the
threshold would leave only the centre forming stars. Blue arms probably need a
threshold *relative to the local mean density at that radius*, or the central
start-up pile-up removed (`../HURDLES.md` H13). That is the **threshold-tune
step. It is NOT part of S3b or S3c.**

### Step 0 — shared setup, once, before either track

1. **Rebuild the release binary, once.** It is
   `M:\claud_projects\galaxy\target\release\galaxy-xtask.exe`, built 2026-11-27
   18:08. Bulge + gas support landed later that day at 20:06 (`b4b6b38`), so the
   old binary refuses the probe. Run `cargo build --release -p galaxy-xtask`
   inside the below-normal wrapper.
2. **Run both tracks from one copy:** `W:\temp\claude\spiral-gas\bin\galaxy-xtask.exe`.
   Windows locks a running `.exe`, so a sim running for hours out of
   `target\release` would block every rebuild. With the copy, both tracks run the
   same build and the repo stays free to rebuild.
3. **One folder per track,** so cleanup can tell them apart:
   `W:\temp\claude\spiral-gas\look\` for S3b and `W:\temp\claude\spiral-gas\bulgegas\`
   for S3c. Three folders are **cited by this plan and are kept**:
   `W:\temp\claude\spiral-gas\sf48\`, `W:\temp\claude\denser-centre\bulge_120k\` and
   `W:\temp\claude\denser-centre\control_eps010\`.
4. **Disk space.** W: had 295 GB free on 2026-11-28; check again with
   `Get-PSDrive W`. One full run is about 0.6 GB of snapshots plus frames and EXRs.
5. **Priority.** Every sim, render and build runs as
   `cmd //v:on //c "start /belownormal /b /wait <cmd> & exit !errorlevel!"`.
6. **Order, chosen so the cost numbers stay clean:**
   - Launch the S3c probe first.
   - While it runs, S3b does only light work: link the snapshot folders, write
     the variant TOMLs, write the comparison-sheet script.
   - S3b's renders start when the probe ends.
   - Then launch the S3c full run in the background, and S3b renders beside it.
   - The full run's wall time is not a gate, but it is contaminated by the renders
     (the S2 measurement trap). Never quote it as a cost figure.
7. **If the two tracks run as two sessions instead of one:**
   - Each session writes only its own subsection below.
   - Each runs `git pull --rebase` before every push.
   - The `README.md` status row is edited only at a session's close-out.

### S3b — picture pass on the `sf48` data (no new simulation)

**What this pass can and cannot show (fixed now):**
- **Can show:** the gas arms, and the old-star arms the gate measured (10 of 25
  checks), lifted out of the even haze of 40k old stars. In the montage
  (`W:\temp\claude\spiral-gas\faceon_sf48_final.png`) the gas row has clear,
  many-armed trailing spirals at t = 16, 24, 32 and 40.
- **Cannot show:** blue young stars along the arms. The formed stars sit in a
  central clump (on-arm 60.5%). A young-star brightness boost on this data gives
  mostly a **blue core**, the opposite of a real galaxy. That is an expected
  outcome of this data, not a failure of the look.
- **Not allowed as a shortcut:** `--color dispersion`, or recolouring old stars by
  density. Both contradict the scope call, which is blue via star formation.

**Likely first cause of the invisible gas (checked in code 2026-11-28).**
`[look] exposure` is a grade setting (`GradeConfig::exposure`, set in
`xtask/src/main.rs` near line 3605). It scales the whole HDR frame, which includes
the composited gas raymarch. So the gas emissivity of 20, picked for presets
graded at exposure 1, acts as about 0.6 at the spiral's exposure of 0.03.
- To match its old brightness the gas would need an emissivity near 20 / 0.03 ≈
  600. Sweep 200, 600 and 2000.
- Gas density here differs from the encounter presets, so 600 is a starting point,
  not an answer.
- A risk: about 5–6k gas particles on the 128³ voxel grid may smear the thin
  filaments. If the arms render as a blur at every emissivity, that is the grid,
  not the knob.

**Settings to try, one at a time, each against the baseline:**
1. **Gas emissivity** (above). Gas **opacity** (now 100) comes second. Opacity
   darkens the light behind the gas, which can add realistic dust lanes or swallow
   the arms.
   **Result (2026-12-01): the cause was right, and emissivity alone brings the
   arms out.** The sweep was 200 / 600 / 2000 against the baseline, with sheets in
   `W:\temp\claude\spiral-gas\look\sheet_e*.png`.
   - **At 2000:** blue trailing arms are plain at t = 16 and 24, and faint at
     t = 32 and 40.
   - **At 600:** the arms are faint at 16 and 24, and barely there later.
   - **At 200:** about the same as the baseline.
   - **The core is not clipped at any of them.** At t = 40 the share of pixels at
     255 goes 0.020% (baseline) → 0.021% (600) → 0.025% (2000), and the peak
     pixel line is 170 → 178 → 195.
   - **Why the arms fade later:** in the data itself the gas arms thin out late
     (the face-on gas map, column 3), so the grid-smear risk is not what limits
     them.
   - The user judges. **User pick (2026-12-01): 2000.** Their direction: aim for
     blue *stars* (clumps on the arms) rather than diffuse blue glow, and less
     yellow overall.
   **Steps 2–3 result (2026-12-01), all on top of emissivity 2000,
   `sf_progenitors = [2]`, sheets `W:\temp\claude\spiral-gas\look\sheet_d*.png`
   (baseline column = e2000):**
   - `palette[1]` × 0.5 (d50) and × 0.25 (d25). Dimming the old disk is the
     big lever: at × 0.25 the spiral arms read clearly at **all four** times,
     including t = 32 and 40 where e2000 was a white blob. Lit-pixel blue/red
     ratio 0.97 (e2000) → 1.03 (d50) → 1.13 (d25); core at 255 at t = 40 falls
     0.025% → 0.007% → 0.005%.
   - `[look.age] boost = 3` on top of d50 (d50b3): **no visible change**, lit-pixel
     colour identical to d50; only the very core brightens a hair (at-255 0.0066%
     → 0.0072%). As predicted: this run's young stars sit in the centre, not on
     the arms, so a young-star boost has nothing to light up on the arms.
   - Why boost 3 is invisible (measured d50 vs d50b3): only 1–2% of pixels change,
     by at most 12 levels. With tau = 2 and ~40–50 births per time unit, < ~100
     stars are "young" at any moment, against ~40k disk + 8k gas splats. A much
     larger boost (~30) and longer tau would show specks, mostly central here —
     deferred to the bulge run's data.
   - **User pick (2026-12-01): d25** (emissivity 2000, `sf_progenitors = [2]`,
     `palette[1] = [0.25, 0.18, 0.1125]`, no boost) — the look carried into S3d.
   - So the blue now comes from the gas glow, not from stars. Blue *stars* on the
     arms need stars born there, which is the S3c run's question, not a look knob.
2. **Dim the old disk relative to the gas, but NOT by darkening its palette alone.**
   The star-formation compression proxy blends toward a fixed absolute colour, so
   a dimmed palette makes the compressed regions the brightest thing in the frame
   (`spiral.toml` header). The safe route:
   - First remove tag 1 from `sf_progenitors`. That makes it `[2]`, and the proxy
     no longer touches old stars. The age tint is already inert on old stars,
     which carry no formation time.
   - Then dim `palette[1]`.
   - The other levers are a smaller `max_splat_px` and `exposure`.
3. **`[look.age] boost`** (default 0), small values such as 2–5, and only after
   steps 1–2. Read the result for the blue-core effect described above.
4. **Exposure and local tone:** `galaxy-xtask regrade <exr_dir> <png_dir> --exposure E`
   on a variant's EXRs. This needs no re-render. On 720p frames pass
   `--local-radius 64` to match the movie.
5. **Camera, last:** the rig tilts 10–30°, and arms are a face-on structure. A
   smaller tilt is allowed only if 1–4 are not enough.

**How each variant is run.**
- Start from a copy of `W:\temp\claude\spiral-gas\sf48.toml` and change only the
  `[look*]` keys. Keep the full counts: `--reuse-snapshots` refuses a
  particle-count mismatch.
- Render with `<bin> <variant.toml> W:\temp\claude\spiral-gas\look\<variant>
  --reuse-snapshots`. That folder's `snapshots\` are hard links to
  `sf48\snapshots\`, or a 589 MB copy if links fail.
- **Never render into `sf48\`.** Its `frames\`, `exr\` and `movie.mp4` are the
  baseline. Re-renders from the same snapshots are pixel-identical, so the
  baseline is a valid control.
- Cost, from `sf48.log`: prep 3.5 s, gas voxelize 4.2 s, render and grade 20.5 s,
  then mp4. About a minute per variant, so sweeping freely is cheap.

**The check (fixed before any render).**
- **Frames:** 160, 240, 320 and 400 (8 frames per snapshot interval, so frame =
  10·t, giving t = 16, 24, 32, 40). The montage shows gas arms at all four, and
  the gate found old-star arms over t = 14.4–41.6.
- **One comparison sheet per candidate:** for each time, the baseline
  `sf48\frames` frame, the candidate frame, and the matching montage panel side
  by side.
- **Pass:**
  - the gas arms are visible in all four frames, AND
  - the core is not clipped to white (report the render's peak-pixel line and the
    share of pixels at 255).
- **The user judges** from the sheet. My job is to make the sheet and say what
  changed, not to declare the winner alone.
- **Output:** the winning look as a temp TOML. It does not become a preset on
  `sf48` data; it moves to the bulge + gas data in S3d.

### S3c — bulge + gas: short probe, then the full run

**Why this run is the real test.**
- The gas-free no-bulge disk makes arms at only 4 of 25 checks. The gas-free bulge
  disk makes them at 16 of 25 (S3 above).
- So whether gas sharpens arms has to be tested on the bulge galaxy.
- The H13 stop rule does not block it: that rule said to fix H13 first only if no
  arms ever formed, and `sf48` formed arms.

**The user's call overrides a reading fixed in advance, named here.**
- S3's reading for a line-1 fail was "tune the threshold before anything else".
  The user chose bulge + gas first.
- So the star-formation settings are **unchanged from `sf48`**: ρ_thresh 1.0,
  efficiency 0.05, τ 2. The gas recipe is held fixed and only the galaxy changes.
- **Line 1 (young stars on the arms) is expected to FAIL again,** for the reason at
  the top of this section. A second fail there is not new information.
- With a bulge the centre is deeper, so the central clump may be worse.
- This run tests **line 3**: do the old-star arms survive or sharpen with gas. It
  also tests **line 2**: does star formation keep going.

**Model.** `W:\temp\claude\spiral-gas\bulgegas_probe.toml`:
- the S0c bulge (mass 0.1, scale 0.1), halo 0.7662, ε 0.01;
- `sf48`'s gas and star-formation block;
- tags: halo 0, disk 1, bulge 2, gas and gas-born stars 3.

The matched control is `W:\temp\claude\denser-centre\bulge_120k\`: gas-free, with
the same bulge, halo, ε and seed. It is **not** `sf48`, which used ε 0.02 and halo
1.0 with no bulge. The same caveat as S3 applies: the gas run's star disk is 15%
lighter (disk mass × 0.85), and this is one realization.

**Step 1 — probe to t = 4** (200 steps, a snapshot every 20, so 11 snapshots).
Output goes to `W:\temp\claude\spiral-gas\bulgegas\probe\`. Lines fixed now:
- **Cost.** Reference figures:
  - `sf48` took 32145 real steps for 2400 nominal (13.4×), and 21282 s (5.9 h) to
    reach t = 48.
  - The no-bulge `sf4` probe took 1063 s, in intervals of 61, 166, 345, 222 and
    269 s.

  Project the full run from the mean of the probe's last 3 intervals ×
  60 intervals. Do not use the early start-up intervals, which run long. The
  intervals must stop climbing by the end of the probe, as `sf4`'s did.
  - **GO** if the projection is **≤ 18 h** (about 3× `sf48`).
  - **Above 18 h:** do not launch. Report and ask the user.
  - No render may run during the probe (step 0.6), so this number is clean.
- **Central burst.** Report the share of gas converted by t = 4, and the share of
  formed stars inside R < 0.1 and inside R < 0.3.
  - **Stop and report** if ≥ 20% of the gas is converted by t = 4 (`sf4`
    converted 7.2%). That would mean the bulge drains the gas into a central burst.
  - Stars forming in the centre first is not a stop on its own. `sf4` did that too.
- **Step.** Report the smallest step taken. Stars stay at ≤ 0.02 by construction
  (`dt_max`).

**Step 1 result (run 2026-12-01): GO on both lines; the full run was launched.**
- **Correction to the cost line above.** "× 60 intervals" assumes 40-step
  intervals. The probe saves every **20** steps, so × 60 would give half the real
  cost. The projection used instead is seconds per nominal step (mean of the last
  3 intervals ÷ 20) × 2400. Script: `W:\temp\claude\spiral-gas\bulgegas\cost.py`.
  It reads the snapshot file times, and on `sf4` it reproduces 61/166/345/222/269 s.
- **Check that the control matches:** the IC line has halo 80000, bulge 9612 and
  ε 0.01, the same as `bulge_120k` (9612 bulge stars). The disk particle mass is
  8.5e-6, i.e. × 0.85, as expected.
- **Cost:** 2865 real steps for 200 nominal (14.3×; `sf48` 13.4×), 2512 s. The
  intervals were 76 97 143 177 242 345 331 298 317 **485** s. They flattened at
  about 300–350 s, then the last interval jumped. The projection is **12.2 h**,
  so **GO** (≤ 18 h). Two bounds make it a floor, not a forecast: at the worst
  interval (485 s) it is 16.2 h, and the same method came out about 25% low on
  `sf4` → `sf48`. The full run is watched and stopped if its intervals head past
  18 h.
- **Central burst: no stop.** Gas converted by t = 4 is **11.3%** (line 20%;
  `sf4` 7.2%). Of the formed stars, **2.6%** sit inside R < 0.1 and **37%** inside
  R < 0.3 (`sf4`: 0% and 55%). The deeper centre did NOT pull star formation
  inward over the first t = 4. Script: `bulgegas\burst.py`; radii are measured
  from the old disk's centre of mass.
- **Smallest step:** not printed by the binary, so it is not reported. The mean
  step is 0.02 / 14.3 ≈ 0.0014.

**Step 2 — full run to t = 48.**
- Use a copy of the probe TOML with 2400 steps and a snapshot every 40: 61
  snapshots, the house cadence. Output goes to
  `W:\temp\claude\spiral-gas\bulgegas\full\`.
- It runs in the background from the binary copy, and will likely outlive the
  session (5.9 h or more).
- Its own movie uses the probe's look. That movie is not the deliverable; S3d is.

**Scoring.**
- Use `W:\temp\claude\spiral-gas\sf_gate.py` with `GAS_PROG=3`. Its "old disk" is
  tag 1 only (line 101, checked 2026-11-28), so the bulge is excluded.
- Lines: S3's four, unchanged.
- **Re-run the gate on `bulge_120k` in the same session** with the same script and
  spacing, rather than quoting 16/25. S0c's own text says 11/25 for the same run on
  a different spacing. Compare only numbers measured side by side.
- Readings fixed now:
  - **Line 3 at or above the control's count:** gas does not hurt the bulge
    galaxy's arms. If it is clearly above, that is a hint that gas sharpens them
    (one realization, lighter disk).
  - **Line 3 clearly below the control:** gas damps the arms. Report this before
    any preset.
  - **Line 1 fails:** expected (above). The threshold-tune step is next.

**Step 2 result (finished 2026-12-02 05:42): all four lines FAIL; line 3 below the
control.**
- **Cost:** 70602 real steps for 2400 nominal (29.4×; the probe 14.3×), **46244 s =
  12.8 h**. The mid-run projection had climbed to 21 h; it came down at the end. 61
  snapshots + 481 frames + movie in `W:\temp\claude\spiral-gas\bulgegas\full\`.
- Gate output: `W:\temp\claude\spiral-gas\bulgegas\gate_full.txt` and
  `gate_bulge120k.txt` (same script, same session). Note the script takes the
  **snapshot folder**, not the run folder (`...\full\snapshots`).
- **Line 1 (young stars on the arms): 57.7%** over 41 counted snapshots (line 65%;
  `sf48` 60.5%). Expected fail. Near the 50% of a uniform spread: young stars now form
  across the disk (≈ 850 alive at once at t ≈ 5–12, vs < 100 in `sf48`), but not
  preferentially on the arms.
- **Line 2 (star formation keeps going): FAIL both parts.** 12.8% of formed mass
  forms after t = 24 (line 25%; `sf48` 31.4%); gas left at the end 26.4% (line 30%;
  `sf48` 62.8%). The bulge galaxy turns gas into stars fast early (51% gone by t = 13)
  and then runs low. 5889 stars formed.
- **Line 3 (old-star arms): clearly BELOW the control.** At the times both runs have
  (t = 0, 4, …, 48; 13 checks) the gas run shows arms at 4/13, `bulge_120k` at 7/13.
  Over all its own snapshots the gas run has arms at 21/61 (34%), all between t = 6
  and t = 30 plus one at t = 40.8; the control 16/25 (64%), through t = 44. Per the
  reading fixed above: **gas damps the bulge galaxy's arms** (one realization,
  15% lighter star disk).
- **Unplanned observation — the bar.** The control's bar grows to A/floor 26.8 at
  t = 48; the gas run's stays at ≤ 10 throughout (≤ 5 after t = 36). Gas + bulge
  suppresses the bar that S0b/S0c could not. Not a gate line; worth an H-entry if
  it holds up.

**S3d first look (2026-12-02):** d25 moved onto this data —
`W:\temp\claude\spiral-gas\look\bd25.toml` (4-entry palette: halo black, disk
d25 × 0.25, bulge `[1.0, 0.8, 0.55]` undimmed, gas-born blue; `sf_progenitors = [3]`;
emissivity 2000) and `bd25b30.toml` (same + `[look.age] boost = 30, tau = 4`). Sheets:
`look\sheet_bd25.png`, `look\sheet_bd25b30.png` (left column = `sf48` d25; the
right "gas" column is `sf48`'s gas, not this run's).
- The undimmed bulge is a large white core: 0.19–0.22% of pixels at 255 (d25 on
  `sf48`: ≤ 0.005%). Blue/red of lit pixels 1.01–1.03 (d25 on `sf48`: 1.13).
- **The young-star boost is visible on this data** (it was not on `sf48`): bright
  blue-white knots along the arms at t = 16 and 24. Exposure re-check and a dimmer
  bulge are the open knobs. The user judges.

### S3d — where the two tracks meet: the final render (after both)

Moving S3b's look onto S3c's data is not a copy-paste.
- **The palette grows from 3 entries to 4:** halo, disk, bulge, gas-born.
  `palette[prog % len]` **wraps silently**, so a 3-entry palette would give
  gas-born stars (tag 3) the HALO colour, which is black.
  - Re-index `sf_progenitors` (gas-born moves from 2 to 3).
  - Give `look.ramps` 4 entries.
  - Carry any change S3b made to tag 1 (the old disk) as is.
  - The bulge needs its own entry; it is old stars.
- **Exposure must be re-checked on bulge data.** The bulge saturated the old 0.03
  exposure in S0c, and 0.01 read best there. Use `regrade` on the EXRs.
- Then re-render the bulge + gas snapshots with `--reuse-snapshots` and apply the
  same four-frame check. The user judges.
- A shipped preset from this is a separate user call.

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

  ### S2 RESULT (measured 2026-08-10): the solver does **not** top out in the band — frame preparation does, by an order of magnitude

  Tool: `galaxy-xtask disk-scaling` (`xtask/src/main.rs`), which builds the S0 disk
  at each rung and times a burst of real steps rather than a whole run. Ladder is
  S0's 2:1 halo:disk split, ε = 0.02 at every rung, θ = 0.5, seed `0x00C0FFEE`;
  bursts are 40 steps (the shipped snapshot interval), best of 2 after a warmup
  burst; **all five rungs in one process**. Projections are the shipped `spiral`
  cadence — 2400 steps, 61 snapshots.

  | N | CPU ms/step | ns per particle-step | 2400-step run | state MB | 61 snapshots |
  | --- | --- | --- | --- | --- | --- |
  | 120000 | 646.25 | 5385.4 | 25m51s | 9.5 | 0.54 GB |
  | 160000 | 925.65 | 5785.3 | 37m02s | 12.7 | 0.72 GB |
  | 200000 | 1347.99 | 6739.9 | 53m55s | 15.8 | 0.90 GB |
  | 240000 | 1504.16 | 6267.3 | 1h00m | 19.0 | 1.08 GB |
  | 280000 | 1759.98 | 6285.7 | 1h10m | 22.2 | 1.26 GB |

  **Read the `run` column as a floor, not as the answer to "is this
  producible".** It is the t = 0 cost, at ε = 0.02, with no clustering. One
  measured correction always applies: re-timing 120k on a *late-run* state
  (S0's t = 48 snapshot) gives 729.55 ms/step against 556.72 at t = 0, a **1.31×
  clustering factor** as the disk builds structure and the tree deepens. At 200k
  that turns 53m55s into **~71 min**, which is the number to plan against.

  **Scaling is textbook Barnes-Hut, with no knee anywhere up to 280k.** Cost per
  particle-step is flat — 5385 → 6286 ns, a 1.17× spread across a 2.33× range in N.
  Do **not** read the adjacent-rung exponents off this table (they come out 1.25,
  1.68, 0.60, 1.02): the rungs are only 1.2–1.33× apart, so the ±7% run-to-run
  noise is amplified into meaningless swings. The robust figure is end-to-end,
  **p(120k→280k) = 1.18**, and the ordering-bias control below caps the inflation
  from running small rungs first at 6%, giving a corrected **p ≈ 1.11** against a
  theoretical 1.05–1.1.

  **The measurement protocol had to be fixed before any of this was readable, and
  that is the methodological finding.** 120k was measured five times and spanned
  556.72 / 602.10 / 637.08 / 646.25 / 688.82 / 723.16 ms/step — a 1.30× spread wide
  enough to swallow most of the effects being looked for. Isolating it:

  - The three *clean, CPU-only* measurements land at 602.10 / 637.08 / 646.25 — a
    7% band. That is the honest noise floor, and it is what the exponents above
    are quoted against.
  - **Ordering bias is bounded at 6%**, measured deliberately: 120k run solo gives
    602.10, and the same 120k run *after* a 200k rung in the same process gives
    637.08. A small-to-large ladder therefore inflates exponents, never deflates
    them — which is why the corrected p is a *lower* bound of 1.11.
  - The high outlier (723.16) came from the process that also ran the GPU solver.

  **A "cliff" at 240k appeared, and was entirely an artifact of that GPU
  co-residency.** The first ladder measured 240k at **2867.91** ms/step (11950 ns
  per particle-step — double every other rung), which read as a hard scaling wall
  just above the requested band. Re-measured CPU-only in the ladder above, the same
  configuration costs **1504.16** ms/step (6267 ns): **1.91× apart**, and the wall
  does not exist.

  The obvious explanation — GPU buffers evicting the tree from this chip's 96 MB
  V-cache — was tested and is **wrong**. Running 240k *alone* but still with the
  GPU backend enabled reproduces the clean CPU number to 0.2% (1507.16 vs
  1504.16). So GPU presence is not what did it; the artifact needed the
  *accumulation* of three earlier rungs' resident GPU steppers in the same
  process. The mechanism is therefore still unidentified, and the operational
  lesson is the one that matters: **a long-lived multi-rung process drifts by up
  to 1.9×, so a rung must be compared only against rungs measured beside it.**
  Left unchecked this would have been written up as a scaling wall.

  **Memory and snapshot I/O are non-issues at every rung.** The particle arrays top
  out at 22.2 MB (280k); snapshot writing runs at 95–665 MB/s, so the 0.54–1.26 GB
  of a full run costs under 0.1 min against a run measured in tens of minutes. The
  byte-size estimator (`snapshot_file_bytes`, 79 bytes/particle over a header) was
  checked against a real `galaxy_io` stream at every rung and matched exactly.

  **What actually tops out is `renderprep`, and it is not close.** Measured with
  the full per-snapshot prepare, on the snapshot cadence:

  | N | prep per snapshot | × 61 snapshots | render | simulation, for scale |
  | --- | --- | --- | --- | --- |
  | 15000 | 0.7 s | 45s | 4 ms/frame → 2s | 1m45s |
  | 60000 | 26.9 s | 27m18s | 6 ms/frame → 3s | 8m29s |
  | 120000 | 176.2 s | **2h59m** | 6 ms/frame → 3s | 27m33s |

  > **Re-measured 2026-09-05, after the kd-tree kNN landed (`../HURDLES.md` H1):
  > prep at 120k is 0.1 s/snapshot — 7 s for the 61-snapshot run, ~1700× less
  > than the 176 s/snapshot above.** The 120k movie is now sim-bound, as H1
  > predicted; the table above is kept as the record of what the measurement
  > found. The render column was also wrong in a way the probe could not see:
  > the *graded* frame costs ~1.5 s of serial CPU (bloom + local tone + 16-bit
  > PNG), not the 6 ms of GPU splatting — `plans/parallel-frame-sink.md`.

  Frame preparation grows as **N^2.6–2.7** — *worse* than the O(N²) its algorithm
  predicts, so extrapolation is a floor, not an estimate. At 200k the floor is
  **≥8h17m** for 61 snapshots and the measured rate gives **~11h55m**, against a
  simulation of under an hour. Actual image rendering is negligible at every rung
  (seconds for the whole 481-frame movie).

  The cause is known, local, and singular: `renderprep::knn_density` is a brute
  O(N²) neighbour sum, run once per snapshot, shared by the density boost, the
  size-by-density term, and the star-formation compression proxy. The repo already
  contains three spatial structures that could replace it. **Not folded into S2** —
  S2 was asked to measure where the pipeline tops out, and it has: at 100k–200k the
  answer is the neighbour-density pass, at roughly 10× the cost of the physics.
  Whether to fix it is a scope call, not a bug.

  **The GPU answer is no, and it gets worse with N — the opposite of the reason to
  want it.** Both rungs measured with CPU and GPU in the same process, so the
  ratio is internal to one process; the GPU numbers also reproduce to within 0.7%
  across two independent processes (the CPU column was the contaminated one, never
  the GPU column).

  | N | CPU ms/step | GPU ms/step | GPU speedup |
  | --- | --- | --- | --- |
  | 120000 | 638.22 | 411.72 | **1.55×** |
  | 240000 | 1507.16 | 1985.54 | **0.76×** (slower) |

  The GPU-resident LBVH path scales as **p ≈ 2.3** across that doubling against
  the CPU tree's 1.11, so its advantage inverts between 120k and 240k: 55% faster
  at the bottom of the band, 25% *slower* just above the top of it. S0's prior —
  "producible today, with no GPU work required" — holds, and now with the stronger
  form: GPU work would not merely be unnecessary, it would be a regression at the
  scales S2 is about.

  **This is a speed verdict, not an accuracy one — accuracy passes.** The f32 LBVH
  field disagrees with the CPU tree by max 2.82e-2 / p99 8.31e-3 / p50 3.30e-3 at
  120k and max 2.98e-2 / p99 6.64e-3 / p50 3.47e-3 at 240k. The right yardstick is
  not zero but *the error the pipeline already accepts*: on this same
  configuration the θ = 0.5 tree's own error against exact direct summation is
  **3.3e-2**. The GPU agrees with the tree about as closely as the tree agrees
  with the truth, and typically 10× closer than that. So if the GPU path is ever
  wanted for a reason other than speed, f32 is not what blocks it.

  `isolated-disk --gpu` (added by S2 so the f32 question is answerable through a
  whole run, not a one-shot force diff) was **exercised once end-to-end** at 15k
  against a matched CPU control: GPU peak 4.8× / 78% retention, CPU peak 4.3× /
  83%. That discharges a committed-but-never-run code path — it is **not** offered
  as an accuracy verdict, because 15k arm amplitude is shot-noise dominated (S1's
  15k QUICK gave 5.3× and S0's gave 6.4× for the *same* configuration, so
  run-to-run scatter at this N already exceeds any plausible f32 effect). The
  force-agreement numbers above are what carry the accuracy claim.

  **Softening: ε can come down with N as the plan requires, and the cadence
  survives it — no re-calibration needed.** This was the one item that could have
  invalidated every run-time number above, since S0's 400 steps/rotation was
  calibrated at ε = 0.02 and a tighter softening tightens the stable step.
  Measured three independent ways at 200k, with ε = 0.016869 (= 0.02·(120k/N)^⅓,
  the N^(−1/3) scaling, `eps_for_n`):

  1. **Stable step tightens 9.5%.** The limiting per-particle
     `dt = η·√(ε/|a|)` goes 1.3279e-1 → 1.2128e-1 (`grav-rung-spread` on the same
     200k state at both ε). That is essentially the √ε the theory predicts (8.9%),
     which incidentally proves the tightest particle is *not* softening-dominated.
  2. **Energy drift degrades 9.7%** — worst excursion −4.33e-4 → −4.75e-4, settled
     −1.25e-4 → −1.31e-4 over 2 rotations at 400 steps/rotation. Both are
     **bounded and oscillating, not climbing**, which is the leapfrog signature and
     the criterion S0 used. For scale, the cadence S0 *rejected* (100
     steps/rotation) showed +1.8e-2 climbing monotonically — both runs here sit
     ~40× below that.
  3. **The spiral is unchanged.** Peak A₂ 9.5× the noise floor at ε = 0.02 vs
     **9.6×** at ε = 0.016869, 90% retention in both.

  The two costs agreeing at ~9.5% from independent measurements (accelerations vs
  energy) is the cross-check. And S0 left ~4× headroom at 400 steps/rotation (100
  failed, 400 succeeded, 1600 bought nothing), so a 10% tightening is absorbed
  without spending a step. **Recommendation: scale ε, keep the cadence.**

  | N | ε = 0.02·(120k/N)^⅓ |
  | --- | --- |
  | 120000 | 0.02 (anchor, S0's value) |
  | 160000 | 0.0182 |
  | 200000 | 0.0169 |
  | 280000 | 0.0151 |

  ### S2 verdict

  **100k–200k is producible on the CPU today, and the softening scales into it for
  free.** At 200k: ~54 min of stepping at t = 0, **~71 min** once late-time
  clustering is counted, ε = 0.0169, cadence unchanged at 400 steps/rotation. The
  solver is not the constraint and neither is memory or I/O.

  Two things did **not** go the way the milestone anticipated:

  - **The GPU does not win above a crossover — it loses one.** 1.55× ahead at 120k,
    0.76× (slower) at 240k, because it scales at p ≈ 2.3 against the CPU's 1.11.
  - **The ceiling is `renderprep`, not the physics**, by roughly 10× at 120k and
    widening as N^2.6–2.7. Producing a *movie* at 200k is an 8–12 hour frame-prep
    job attached to a 1-hour simulation. Fixing that is the single highest-value
    piece of work this measurement uncovered, and it is one brute O(N²) loop with
    three existing spatial structures in-repo that could replace it.

  **⚠ Unrelated pre-existing flake found while gating S2** (recorded here because
  it will otherwise be rediscovered as a phantom regression): `galaxy-render`'s
  GPU tests fail intermittently with
  `RenderError::MissingFeature("FLOAT32_BLENDABLE")`. `Renderer::new()` requests
  its **own** wgpu adapter per call, while `galaxy-gpu` shares one via a
  `OnceLock`; libtest runs tests within a binary on parallel threads, so the
  concurrent adapter requests race. **Signature: a different random GPU test
  fails each run** — observed 4 gate runs, 4 distinct victims — so if the failing
  test name keeps changing, it is this and not a regression in the named test.
  Workaround, verified 2/2 clean against 4/4 failing:
  `cargo test -p galaxy-render -- --test-threads=1` (the rest of the workspace,
  123 binaries, is green in parallel). The real fix — give `galaxy-render` the
  same shared device — is **not done**; it is a separate crate and outside S2.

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
  wanting ~3× at 1080p. (Done 2026-11-27, braided-frame-relay P5: both now
  scale with frame height automatically.)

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
