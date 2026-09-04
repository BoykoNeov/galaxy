//! Gates for the rigid-halo scenario knob (`[model.galaxy].halo.rigid`,
//! `docs/plans/anchored-argent-keel.md` N1, `docs/HURDLES.md` H2): the production
//! spelling of the same substitution `isolated-disk --rigid-halo` makes — the halo's
//! gravity supplied as the analytic field its particles would have sampled.
//!
//! Three things have to hold at once, and the third is the one that is easy to lose:
//!
//! 1. **Turning it on really removes the particles and really adds the field.** A
//!    rigid build carries exactly `counts.disk` particles, all tagged `Progenitor(1)`,
//!    and the simulate seam wraps the gravity solver in `ExternalField`.
//! 2. **Leaving it off changes nothing.** Every shipped scenario predates the knob;
//!    absent, the pipeline must be the pre-H2 one byte-for-byte.
//! 3. **A knob that would silently do nothing is refused.** `PlummerSpec` is shared
//!    with the two-galaxy kinds, so `rigid = true` PARSES there the moment the field
//!    exists. A pair kind that accepted it and ignored it is exactly the failure this
//!    front-end's `deny_unknown_fields` stance exists to prevent.
//!
//! The palette rule is deliberately NOT relaxed: a rigid scenario still has two
//! progenitors. The halo is a model the disk orbits in, not a population that stopped
//! existing, and disk particles keep `Progenitor(1)` — so palette index 1 must still
//! be there. The shipped `spiral` preset's `[look]` needs no edit to go rigid.

use std::path::{Path, PathBuf};

use galaxy_core::{LeapfrogKdk, Progenitor, StaticBackground};
use galaxy_ic::{Plummer, RigidHalo};
use galaxy_sim::{run, DirectorySink, SimConfig};
use galaxy_solvers::{BarnesHut, ExternalField};
use galaxy_xtask::simulate::{simulate_snapshots, Backend};
use galaxy_xtask::spec::{build_scenario, parse_scenario_toml, preset, Scenario};
use galaxy_xtask::{G, THETA};

// --- fixtures -----------------------------------------------------------------

const HALO_MASS: f64 = 1.0;
const HALO_SCALE: f64 = 1.0;

/// A `disk-plummer-single` scenario shaped like the shipped `spiral` preset (S1's
/// two-progenitor palette included) but tiny enough to integrate in a test. `{HALO}`
/// is the `[model.galaxy].halo` inline table and `{COUNTS}` the halo counts, so the
/// live and rigid variants differ ONLY in those two places.
fn single_toml(halo: &str, counts: &str) -> String {
    format!(
        r#"
name = "rigidtest"
seed = 3

[model]
kind = "disk-plummer-single"

[model.galaxy]
disk_mass = 0.4
scale_length = 0.5
hz_frac = 0.1
rmax_frac = 4.0
toomre_q = 1.2
halo = {halo}

[model.counts.full]
{counts}
disk = 600

[model.counts.quick]
{counts}
disk = 400

[sim]
dt = 0.01
n_steps = 20
snapshot_every = 10
eps = 0.05

[look]
splat_size = 0.12
frame_percentile = 0.85
palette = [[0.05, 0.035, 0.025], [1.0, 0.72, 0.45]]
sf_progenitors = [1]

[[look.ramps]]
inner = [0.05, 0.035, 0.025]
outer = [0.05, 0.035, 0.025]

[[look.ramps]]
inner = [1.0, 0.35, 0.1]
outer = [0.55, 0.75, 1.0]

[rig]
kind = "orbit-tilt"
azimuth_deg = [-30.0, 30.0]
tilt_deg = [10.0, 30.0]
window = 6
"#
    )
}

fn rigid_toml() -> String {
    single_toml(
        &format!("{{ mass = {HALO_MASS}, scale = {HALO_SCALE}, rigid = true }}"),
        "halo = 0",
    )
}

fn live_toml() -> String {
    single_toml(
        &format!("{{ mass = {HALO_MASS}, scale = {HALO_SCALE} }}"),
        "halo = 500",
    )
}

fn built(toml: &str) -> Scenario {
    let spec = parse_scenario_toml(toml).expect("scenario must parse");
    build_scenario(&spec, true) // QUICK
}

fn err(toml: &str) -> String {
    parse_scenario_toml(toml).expect_err("this scenario must be rejected")
}

fn tempdir(tag: &str) -> PathBuf {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "rigid_scen_{tag}_{:?}",
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    base
}

fn snaps(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "snap"))
        .collect();
    v.sort();
    v
}

fn assert_same_snapshots(a: &Path, b: &Path) {
    let (fa, fb) = (snaps(a), snaps(b));
    assert!(!fa.is_empty(), "no snapshots written to {}", a.display());
    assert_eq!(fa.len(), fb.len(), "snapshot counts differ");
    for (x, y) in fa.iter().zip(&fb) {
        assert_eq!(x.file_name(), y.file_name());
        assert_eq!(
            std::fs::read(x).unwrap(),
            std::fs::read(y).unwrap(),
            "snapshot {} differs",
            x.file_name().unwrap().to_string_lossy()
        );
    }
}

/// The `SimConfig` the simulate step builds from a scenario — mirrored here so the
/// hand-assembled control runs the same loop with the same timing.
fn cfg_of(s: &Scenario) -> SimConfig {
    SimConfig {
        dt: s.dt,
        n_steps: s.n_steps,
        snapshot_every: s.snapshot_every,
        softening: s.eps,
        rng_seed: s.seed,
        config_hash: 0,
        units: "nbody-G1".to_string(),
        sf: s.sf,
    }
}

// --- turning it on ------------------------------------------------------------

/// The substitution itself: no halo particles sampled, the halo model carried on the
/// runtime bundle instead. The two-progenitor palette is untouched — the disk keeps
/// `Progenitor(1)`, so index 1 must still exist.
#[test]
fn a_rigid_scenario_samples_the_disk_alone_and_carries_the_halo_model() {
    let s = built(&rigid_toml());
    assert_eq!(
        s.state.len(),
        400,
        "a rigid build is the disk COUNT alone (QUICK disk = 400), no halo particles"
    );
    assert!(
        s.state.progenitor.iter().all(|p| *p == Progenitor(1)),
        "every particle in a rigid build is a disk particle"
    );
    assert_eq!(
        s.rigid_halo,
        Some(Plummer::new(G, HALO_MASS, HALO_SCALE)),
        "the halo the disk's rotation curve was built on is the field it orbits in"
    );
    assert_eq!(
        s.ramp.len(),
        2,
        "a rigid scenario still has two progenitors — `[look]` needs no edit"
    );
    assert!(
        s.info.contains("rigid"),
        "the run header must say the halo is rigid, not print `halo 0`; got: {}",
        s.info
    );
}

/// The wiring: the simulate seam must build exactly
/// `ExternalField::new(BarnesHut, RigidHalo(halo))` — the decorator, the scenario's
/// own ε and the pipeline θ, wrapped in that order — under the unchanged
/// `LeapfrogKdk` + `DirectorySink` + `run` loop.
#[test]
fn the_rigid_simulate_seam_is_a_hand_assembled_external_field() {
    let s = built(&rigid_toml());

    let via_seam = tempdir("seam");
    simulate_snapshots(&s, &via_seam, Backend::Cpu).unwrap();

    let by_hand = tempdir("hand");
    let mut state = s.state.clone();
    let mut solver = ExternalField::new(
        BarnesHut::new(G, s.eps, THETA),
        RigidHalo(Plummer::new(G, HALO_MASS, HALO_SCALE)),
    );
    let mut integ = LeapfrogKdk::new();
    let mut sink = DirectorySink::new(&by_hand).unwrap();
    run(
        &mut state,
        &mut solver,
        &mut integ,
        &StaticBackground,
        &cfg_of(&s),
        &mut sink,
    )
    .unwrap();

    assert_same_snapshots(&via_seam, &by_hand);
}

// --- leaving it off -----------------------------------------------------------

/// The default-off identity: the same scenario without `rigid` is the pre-H2
/// pipeline — a live halo in the IC and bare Barnes-Hut in the solver.
#[test]
fn a_live_scenario_is_the_pre_h2_pipeline() {
    let s = built(&live_toml());
    assert_eq!(s.rigid_halo, None, "no `rigid` key ⇒ a live halo");
    assert_eq!(s.state.len(), 900, "QUICK halo 500 + disk 400");

    let via_seam = tempdir("live_seam");
    simulate_snapshots(&s, &via_seam, Backend::Cpu).unwrap();

    let by_hand = tempdir("live_hand");
    let mut state = s.state.clone();
    let mut solver = BarnesHut::new(G, s.eps, THETA);
    let mut integ = LeapfrogKdk::new();
    let mut sink = DirectorySink::new(&by_hand).unwrap();
    run(
        &mut state,
        &mut solver,
        &mut integ,
        &StaticBackground,
        &cfg_of(&s),
        &mut sink,
    )
    .unwrap();

    assert_same_snapshots(&via_seam, &by_hand);
}

/// The shipped presets predate the knob and must stay live — `spiral` in particular,
/// since it is the scenario H2 is about.
#[test]
fn the_shipped_presets_are_all_live() {
    for name in ["spiral", "disk", "cuspy", "dm", "gasrich"] {
        let text = preset(name).unwrap_or_else(|| panic!("preset `{name}` missing"));
        let spec = parse_scenario_toml(text).unwrap();
        let s = build_scenario(&spec, true);
        assert_eq!(
            s.rigid_halo, None,
            "preset `{name}` must be untouched by the rigid-halo knob"
        );
    }
}

// --- refusing what would silently do nothing ----------------------------------

/// `PlummerSpec` is shared with the two-galaxy kinds, so `rigid = true` parses there
/// the moment the field exists. A pair kind has two halos with two MOVING centres,
/// which a rigid `ExternalPotential` cannot express — so it must be refused, not
/// ignored.
#[test]
fn rigid_on_a_two_galaxy_kind_is_rejected_loud() {
    let toml = r#"
name = "pair"
seed = 1

[model]
kind = "disk-plummer"

[model.galaxy1]
disk_mass = 0.15
scale_length = 0.5
hz_frac = 0.1
rmax_frac = 4.0
halo = { mass = 1.0, scale = 1.0, rigid = true }

[model.galaxy2]
disk_mass = 0.1
scale_length = 0.45
hz_frac = 0.1
rmax_frac = 4.0
halo = { mass = 0.7, scale = 0.9 }

[model.counts.full]
halo1 = 800
disk1 = 600
halo2 = 600
disk2 = 500

[model.counts.quick]
halo1 = 200
disk1 = 150
halo2 = 150
disk2 = 120

[orbit]
eccentricity = 1.0
pericenter = 1.5
separation = 8.0

[sim]
dt = 0.01
n_steps = 20
snapshot_every = 10
eps = 0.05

[look]
splat_size = 0.12
frame_percentile = 0.9
palette = [[1.0,1.0,1.0],[1.0,1.0,1.0],[1.0,1.0,1.0],[1.0,1.0,1.0]]
sf_progenitors = [1]

[[look.ramps]]
inner = [1.0,1.0,1.0]
outer = [1.0,1.0,1.0]

[[look.ramps]]
inner = [1.0,1.0,1.0]
outer = [1.0,1.0,1.0]

[[look.ramps]]
inner = [1.0,1.0,1.0]
outer = [1.0,1.0,1.0]

[[look.ramps]]
inner = [1.0,1.0,1.0]
outer = [1.0,1.0,1.0]

[rig]
kind = "orbit-tilt"
azimuth_deg = [-30.0, 30.0]
tilt_deg = [10.0, 30.0]
window = 6
"#;
    let e = err(toml);
    assert!(
        e.contains("rigid") && e.contains("disk-plummer-single"),
        "the error must say which kind the knob is for, got: {e}"
    );
}

/// A rigid halo REPLACES the particles. Keeping both counts the halo mass twice —
/// once in the tree walk, once in the field.
#[test]
fn rigid_with_live_halo_particles_is_rejected_loud() {
    let toml = single_toml(
        &format!("{{ mass = {HALO_MASS}, scale = {HALO_SCALE}, rigid = true }}"),
        "halo = 100",
    );
    let e = err(&toml);
    assert!(
        e.contains("rigid") && e.contains("halo"),
        "the error must say the halo would be counted twice, got: {e}"
    );
}

/// `counts.halo` defaults to 0 so a rigid scenario can omit it — which must NOT
/// become a way for a LIVE scenario to quietly ship with no halo at all.
#[test]
fn a_live_scenario_still_needs_a_positive_halo_count() {
    let toml = single_toml(
        &format!("{{ mass = {HALO_MASS}, scale = {HALO_SCALE} }}"),
        "# no halo key",
    );
    let e = err(&toml);
    assert!(
        e.contains("halo") && e.contains("positive"),
        "a live scenario with no halo particles must fail loud, got: {e}"
    );
}

/// Unreachable through the front-end (v1 allows rigid only on the gas-free
/// single-galaxy kind), and gated anyway: the SPH composite is not wrapped, so a
/// gas-rich rigid run would silently drop the halo. Refuse at the seam rather than
/// leave the next person to discover it.
#[test]
fn gas_plus_a_rigid_halo_is_rejected_at_the_simulate_seam() {
    let mut s = built(&rigid_toml());
    s.sound_speed = Some(0.1); // hand-set: the spec cannot express this

    let e = simulate_snapshots(&s, &tempdir("gas_rigid"), Backend::Cpu)
        .expect_err("gas + rigid halo must not run");
    let msg = e.to_string();
    assert!(
        msg.contains("rigid") && msg.contains("gas"),
        "the error must name the unsupported combination, got: {msg}"
    );
}
