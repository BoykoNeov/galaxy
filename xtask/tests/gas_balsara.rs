//! Gates for the Balsara shear-switch knob (`[model.gas].balsara`,
//! `docs/plans/anchored-argent-keel.md` N2, `docs/HURDLES.md` H4).
//!
//! The physics — that the switch really suppresses viscosity in pure shear and leaves
//! compression alone — is `galaxy-solvers`' gate. What is gated here is only that the
//! scenario front-end can reach it, and that reaching for it is a deliberate act:
//!
//! * **Off is bit-identical.** Checked with `balsara = false` *written out*, not just
//!   omitted. Omitting it tests serde's default; writing it tests the whole path from
//!   the TOML key through `Scenario` into `HydroParams` — the same bool, so identity
//!   MUST hold, and any wiring slip that made `false` mean something else shows here.
//! * **On is not a no-op.** The same scenario with the switch on must produce a
//!   different gas trajectory, or the knob is decorative.
//! * **The GPU says no.** The GPU SPH kernels do not implement the switch. Running
//!   there would step the gas with plain Monaghan viscosity while the scenario says
//!   otherwise — a silent wrong answer, which is the one thing this pipeline's
//!   rejections exist to prevent.

use std::path::{Path, PathBuf};

use galaxy_xtask::simulate::{simulate_snapshots, Backend};
use galaxy_xtask::spec::{build_scenario, parse_scenario_toml, preset, Scenario};

/// A small gas-rich `disk-plummer`, QUICK counts sized for the adaptive-h density pass
/// (≥48 gas particles per galaxy). `{BALSARA}` is the extra `[model.gas]` line, so the
/// variants differ only there.
fn gas_toml(balsara_line: &str) -> String {
    format!(
        r#"
name = "balsaratest"
seed = 11

[model]
kind = "disk-plummer"

[model.gas]
fraction = 0.3
sound_speed = 0.1
{balsara_line}

[model.galaxy1]
disk_mass = 0.15
scale_length = 0.5
hz_frac = 0.1
rmax_frac = 4.0
toomre_q = 1.5
halo = {{ mass = 1.0, scale = 1.0 }}

[model.galaxy2]
disk_mass = 0.1
scale_length = 0.45
hz_frac = 0.1
rmax_frac = 4.0
toomre_q = 1.5
halo = {{ mass = 0.7, scale = 0.9 }}

[model.counts.full]
halo1 = 800
disk1 = 600
halo2 = 600
disk2 = 500
gas1 = 400
gas2 = 300

[model.counts.quick]
halo1 = 200
disk1 = 150
halo2 = 150
disk2 = 120
gas1 = 150
gas2 = 120

[orbit]
eccentricity = 1.0
pericenter = 1.5
separation = 8.0

[sim]
dt = 0.001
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
"#
    )
}

fn built(balsara_line: &str) -> Scenario {
    let spec = parse_scenario_toml(&gas_toml(balsara_line)).expect("scenario must parse");
    build_scenario(&spec, true) // QUICK
}

fn tempdir(tag: &str) -> PathBuf {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("balsara_{tag}_{:?}", std::thread::current().id()));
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

fn run_to(tag: &str, s: &Scenario) -> Vec<Vec<u8>> {
    let dir = tempdir(tag);
    simulate_snapshots(s, &dir, Backend::Cpu).expect("the CPU gas path completes");
    let files = snaps(&dir);
    assert!(!files.is_empty(), "no snapshots written");
    files.iter().map(|p| std::fs::read(p).unwrap()).collect()
}

/// Writing `balsara = false` must be the plain-Monaghan pipeline, byte-for-byte —
/// the whole path from the TOML key to `HydroParams`, not just serde's default.
#[test]
fn balsara_false_written_out_is_the_plain_monaghan_pipeline() {
    let absent = built("");
    let explicit = built("balsara = false");
    assert!(!absent.balsara, "absent ⇒ off");
    assert!(!explicit.balsara, "`false` ⇒ off");
    assert_eq!(
        run_to("absent", &absent),
        run_to("explicit_false", &explicit),
        "`balsara = false` must be bit-identical to omitting the key"
    );
}

/// On is not decorative: the switch scales `Π_ij`, so the gas trajectory must move.
#[test]
fn balsara_true_changes_the_gas_trajectory() {
    let off = built("balsara = false");
    let on = built("balsara = true");
    assert!(on.balsara, "`true` ⇒ on");

    let (a, b) = (run_to("off", &off), run_to("on", &on));
    assert_eq!(a.len(), b.len(), "same snapshot cadence");
    assert_eq!(
        a[0], b[0],
        "the t=0 snapshot is the unintegrated IC and must be identical"
    );
    assert_ne!(
        a[1..],
        b[1..],
        "the Balsara switch did not reach HydroParams — the gas felt the same viscosity"
    );
}

/// The GPU SPH kernels do not implement the switch, so running there would step the
/// gas with plain Monaghan viscosity while the scenario asks for the shear switch.
/// Refuse at the front end with a readable message, rather than at a kernel assert.
#[test]
fn balsara_on_the_gpu_is_rejected_loud() {
    let s = built("balsara = true");
    let e = simulate_snapshots(&s, &tempdir("gpu"), Backend::Gpu)
        .expect_err("balsara + GPU must be rejected");
    let msg = e.to_string();
    assert!(
        msg.to_lowercase().contains("balsara") && msg.contains("CPU"),
        "the error must name the knob and say it is CPU-only, got: {msg}"
    );
}

/// The shipped gas presets predate the knob and stay on plain Monaghan viscosity —
/// turning it on changes their movies, which is a look decision, not a wiring one.
#[test]
fn the_shipped_gas_presets_are_plain_monaghan() {
    for name in ["gasrich", "gasrich-sf", "gasrich-adiabatic"] {
        let text = preset(name).unwrap_or_else(|| panic!("preset `{name}` missing"));
        let spec = parse_scenario_toml(text).unwrap();
        let s = build_scenario(&spec, true);
        assert!(
            !s.balsara,
            "preset `{name}` must be untouched by the Balsara knob"
        );
    }
}
