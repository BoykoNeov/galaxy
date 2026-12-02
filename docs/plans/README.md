# Plan documents — index

Each plan is a scoping + decision record for one series of sessions, written
before the work and amended with measured results as it lands. Codenames are
deliberate (a plan outlives the milestone number it started under); this index
maps them to subjects. Status is as of the last edit of this file — the
authoritative state of any item is the plan itself and the matching `DESIGN.md`
milestone bullet.

| Plan | Subject | Status |
| --- | --- | --- |
| `cinematic-toomre-bloom.md` | M6 — "the beautiful": asinh grade, bloom, Hermite 60 fps, camera rig, coloring v2, `scenario.toml` zoo, perspective camera | landed (M6a–g) |
| `courant-quickening-cadence.md` | Global block-adaptive timestepping on the SPH path | landed |
| `dazzling-dreaming-crescent.md` | M4b — CPU LBVH reference solver | landed |
| `deep-orbiting-sunbeam.md` | M7 — "the breathing": isothermal SPH + volumetric dust-lane render | landed (M7a–f); riders in `long-burning-beacon` |
| `hollow-lantern-stride.md` | DDA / hierarchical shadow bake | landed |
| `incandescent-nebular-veil.md` | Temperature-dependent gas emission color | landed |
| `kindled-resident-cascade.md` | GPU-SPH on the resident stepper | landed; **not a speed win at the measured N** (see S2 in `unfurling-argent-arms`) |
| `laddered-ember-cadence.md` | Individual (per-particle rung) timesteps on the SPH path | landed |
| `long-burning-beacon.md` | Long-horizon roadmap — M7 and beyond | living roadmap |
| `luminous-morton-vanguard.md` | M4c — GPU Morton + bounding-box kernel | landed |
| `natal-ember-forge.md` | Physical star formation (gas → star conversion) | landed; tuned to a "sprinkle" (329 stars per merger) — S3 re-tune open |
| `pinprick-starfield.md` | Screen-space cap on splat size | landed |
| `radiant-karras-lantern.md` | M4e — GPU Karras tree build + aggregation | landed |
| `scattered-starlit-veil.md` | Single-scatter starlight on gas | landed |
| `settling-cinder-vigil.md` | M7 review follow-ups — deferred perf/memory work | partially open |
| `smoldering-thermal-ledger.md` | The energy equation (adiabatic SPH) | landed |
| `stellar-nursery-glow.md` | Color stars by ambient gas density | landed |
| `tinted-octree-lanterns.md` | Adaptive light clustering + scatter tint | landed |
| `umbral-lantern-lattice.md` | Per-light shadow volumes | landed |
| `unfurling-argent-arms.md` | A big MW-like disk galaxy with blue spiral arms (S0–S4) | S0 GO, S1 + S2 landed; S0b (cuspy halo) NO-GO for the bar, but gives a visible two-armed spiral PHASE; S0c (hot bulge) NO-GO for the bar (late bar 1.5× the control) but the arms recur, 11/25 snapshots; showcase render of the bulge run done (temp, not a preset); S3 gas + star-formation run done (gas arms form; young stars form in the centre, not on the arms); S3b picture pass done (user pick d25: gas ×100, old disk at quarter brightness); **S3c bulge + gas full run done 2026-12-02 (12.8 h): all four lines fail, gas damps the arms (4/13 vs control 7/13) but the bar stays weak; young-star boost now visible on its render**; star-formation threshold tune and S4 open |
| `braided-frame-relay.md` | Movie-pipeline CPU tail (parallel frame sink, in-memory grade), shared render device (H10), the FULL spiral look (H12) — and the executable follow-up plan (P1–P6) | landed (P1, P3, P4, P5, P6); P2 skipped (EXR < 20 % of tail); **P1b awaits a user call** (changes the local-tone look) |
| `resumed-silicon-torrent.md` | Resume a stopped run from its snapshots (R), then make the long gas + star-formation runs fast on the GPU (G0 measure → G1–G4) | G1a–G1c done 2026-12-02 (GPU gravity on the S3c galaxy 523 → 23 ms/step); G1e: GPU gas run commands now chunk under the driver watchdog; R parked in git stash; G2–G4 open |
| `anchored-argent-keel.md` | Scientific-hurdle sweep: kd-tree kNN, warm disk in a cusp, rigid external potential, Balsara switch — and the plan that follows from them | landed; **N1 + N2 landed and H2 measured over three arms** — halo resolution ruled out, the bar is the suspect, disk-N still open (`../HURDLES.md` H2) |

The cross-cutting register of *open scientific problems* — as opposed to
per-series plans — is [`../HURDLES.md`](../HURDLES.md).
