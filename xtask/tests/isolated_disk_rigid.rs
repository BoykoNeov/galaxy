//! Gates for the `isolated-disk` runner's force-solver seam, and for the rigid-halo
//! backend the H2 experiment runs on (`docs/HURDLES.md` H2,
//! `docs/plans/anchored-argent-keel.md` N1).
//!
//! Two contracts, and they pull in opposite directions on purpose:
//!
//! 1. **Nothing moved.** S0's whole particle ladder — the baseline the H2 experiment
//!    is compared against — was measured through this loop. Extracting it into a lib
//!    seam must leave the CPU and GPU paths byte-for-byte what they were: plain
//!    Barnes-Hut, plain `DirectorySink`, plain `galaxy_sim::run`.
//! 2. **The rigid arm is really a different force field.** The failure mode that
//!    would ruin the experiment is a `--rigid-halo` run that quietly integrates a
//!    bare disk with no halo gravity at all: it produces snapshots, `arm-strength`
//!    reads them, and the disk flies apart in a way that reads as a physics result.
//!    So the rigid path is pinned twice — byte-identical to a hand-assembled
//!    `ExternalField` (the wiring), and holding a disk that the same run without the
//!    field visibly expands (the physics).
//!
//! Deliberately NOT re-gated here: that the field is the right field. `RigidHalo`'s
//! `−G M(<r)/r²` against the disk IC's own rotation curve is `galaxy-ic`'s gate, and
//! the `acc[i] += field(x_i)` composition is `galaxy-solvers`'.

use std::path::{Path, PathBuf};

use galaxy_core::{LeapfrogKdk, State, StaticBackground};
use galaxy_ic::{ExponentialDisk, Plummer, RigidHalo};
use galaxy_sim::{run, DirectorySink, SimConfig};
use galaxy_solvers::{BarnesHut, ExternalField};
use galaxy_xtask::isolated_disk::{backend_from_flags, run_isolated_disk, DiskBackend};
use galaxy_xtask::{G, THETA};

// --- fixtures -----------------------------------------------------------------

/// S0's disk shape at a test-sized particle count: near-maximal disk mass (the arms'
/// energy source, and what makes the no-halo control fly apart), cool Q, unit Plummer
/// halo. Small enough that a whole orbit costs a fraction of a second.
const N_DISK: usize = 2_000;
const DISK_MASS: f64 = 0.4;
const SCALE_LENGTH: f64 = 0.5;
const HALO_MASS: f64 = 1.0;
const HALO_SCALE: f64 = 1.0;
const TOOMRE_Q: f64 = 1.2;
/// Softening: coarser than S0's 0.02, because 2000 particles resolve less than 40k
/// and an over-fine ε buys only two-body noise here.
const EPS: f64 = 0.05;

fn halo() -> Plummer {
    Plummer::new(G, HALO_MASS, HALO_SCALE)
}

fn disk() -> ExponentialDisk<Plummer> {
    ExponentialDisk::new(
        DISK_MASS,
        SCALE_LENGTH,
        0.1 * SCALE_LENGTH,
        4.0 * SCALE_LENGTH,
        halo(),
    )
    .with_toomre_q(TOOMRE_Q)
}

/// A disk sampled with NO halo particles — the IC both H2 arms' rigid runs use.
fn rigid_ic(seed: u64) -> State {
    disk().sample(0, N_DISK, seed)
}

fn cfg(dt: f64, n_steps: u64, snapshot_every: u64) -> SimConfig {
    SimConfig {
        dt,
        n_steps,
        snapshot_every,
        softening: EPS,
        rng_seed: 0,
        config_hash: 0,
        units: "nbody-G1".to_string(),
        sf: None,
    }
}

fn tempdir(tag: &str) -> PathBuf {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "isolated_rigid_{tag}_{:?}",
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

/// Byte-compare two snapshot directories, failing with the first file that differs.
fn assert_same_snapshots(a: &Path, b: &Path) {
    let (fa, fb) = (snaps(a), snaps(b));
    assert!(!fa.is_empty(), "no snapshots written to {}", a.display());
    assert_eq!(
        fa.len(),
        fb.len(),
        "snapshot counts differ: {} vs {}",
        fa.len(),
        fb.len()
    );
    for (x, y) in fa.iter().zip(&fb) {
        assert_eq!(
            x.file_name(),
            y.file_name(),
            "snapshot names differ at the same index"
        );
        assert_eq!(
            std::fs::read(x).unwrap(),
            std::fs::read(y).unwrap(),
            "snapshot {} differs",
            x.file_name().unwrap().to_string_lossy()
        );
    }
}

/// Spherical half-mass radius about the origin — the rigid field's centre, and where
/// `ExponentialDisk::sample`'s final recentre puts the sampled disk's COM.
fn half_mass_radius(s: &State) -> f64 {
    let mut rm: Vec<(f64, f64)> = s
        .pos
        .iter()
        .zip(&s.mass)
        .map(|(p, &m)| (p.length(), m))
        .collect();
    rm.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = 0.5 * rm.iter().map(|(_, m)| m).sum::<f64>();
    let mut acc = 0.0;
    for (r, m) in &rm {
        acc += m;
        if acc >= half {
            return *r;
        }
    }
    rm.last().map(|(r, _)| *r).unwrap_or(0.0)
}

// --- flag resolution ----------------------------------------------------------

#[test]
fn flags_resolve_to_the_three_backends() {
    assert_eq!(
        backend_from_flags(false, None, 40_000).unwrap(),
        DiskBackend::Cpu,
        "no flags ⇒ S0's CPU Barnes-Hut baseline"
    );
    assert_eq!(
        backend_from_flags(true, None, 40_000).unwrap(),
        DiskBackend::Gpu,
        "--gpu alone ⇒ the LBVH accuracy probe"
    );
    assert_eq!(
        backend_from_flags(false, Some(halo()), 0).unwrap(),
        DiskBackend::Rigid(halo()),
        "--rigid-halo with no halo particles ⇒ the H2 arm"
    );
}

/// The GPU LBVH solver has no external-field hook, so a `--gpu --rigid-halo` run
/// would integrate a disk with NO halo gravity at all — snapshots that look like a
/// physics result and are not one. Reject it at the flag, not in the run loop.
#[test]
fn rigid_halo_on_the_gpu_is_rejected_loud() {
    let e = backend_from_flags(true, Some(halo()), 0)
        .expect_err("--gpu --rigid-halo must not resolve to a backend");
    assert!(
        e.contains("rigid") && e.to_lowercase().contains("gpu"),
        "the error must name both flags it is refusing, got: {e}"
    );
}

/// A rigid halo REPLACES the halo particles. Keeping both counts the halo mass
/// twice — a run that is neither arm of the experiment.
#[test]
fn rigid_halo_with_live_halo_particles_is_rejected_loud() {
    let e = backend_from_flags(false, Some(halo()), 80_000)
        .expect_err("--rigid-halo alongside live halo particles must not resolve");
    assert!(
        e.contains("rigid") && e.contains("halo"),
        "the error must say the halo would be counted twice, got: {e}"
    );
}

// --- the seam did not move the shipped paths ----------------------------------

/// S0's baseline path, byte-for-byte: the seam must be the same Barnes-Hut +
/// `LeapfrogKdk` + `DirectorySink` + `run` loop the binary inlined before. Every S0
/// number the H2 experiment is compared against was produced by that loop.
#[test]
fn the_cpu_backend_is_the_pre_seam_barnes_hut_loop() {
    let c = cfg(0.01, 20, 10);

    let via_seam = tempdir("cpu_seam");
    let mut s = rigid_ic(7);
    run_isolated_disk(&mut s, &c, DiskBackend::Cpu, &via_seam).unwrap();

    let by_hand = tempdir("cpu_hand");
    let mut s2 = rigid_ic(7);
    let mut solver = BarnesHut::new(G, c.softening, THETA);
    let mut integ = LeapfrogKdk::new();
    let mut sink = DirectorySink::new(&by_hand).unwrap();
    run(
        &mut s2,
        &mut solver,
        &mut integ,
        &StaticBackground,
        &c,
        &mut sink,
    )
    .unwrap();

    assert_same_snapshots(&via_seam, &by_hand);
}

/// The rigid arm, byte-for-byte: `ExternalField::new(BarnesHut, RigidHalo(halo))`
/// under the same loop. Pins WHICH solver the backend builds — the decorator, the
/// same ε, the same θ, wrapped in that order.
#[test]
fn the_rigid_backend_is_barnes_hut_wrapped_in_the_analytic_halo() {
    let c = cfg(0.01, 20, 10);

    let via_seam = tempdir("rigid_seam");
    let mut s = rigid_ic(7);
    run_isolated_disk(&mut s, &c, DiskBackend::Rigid(halo()), &via_seam).unwrap();

    let by_hand = tempdir("rigid_hand");
    let mut s2 = rigid_ic(7);
    let mut solver = ExternalField::new(BarnesHut::new(G, c.softening, THETA), RigidHalo(halo()));
    let mut integ = LeapfrogKdk::new();
    let mut sink = DirectorySink::new(&by_hand).unwrap();
    run(
        &mut s2,
        &mut solver,
        &mut integ,
        &StaticBackground,
        &c,
        &mut sink,
    )
    .unwrap();

    assert_same_snapshots(&via_seam, &by_hand);
}

// --- the rigid arm is a different force field ---------------------------------

/// The no-op guard: same IC, same loop, only the backend differs — the trajectories
/// must diverge from the very first snapshot after t = 0. (The t = 0 snapshot is the
/// unintegrated IC and is identical by construction, which is why this compares the
/// LAST one.)
#[test]
fn the_rigid_field_actually_changes_the_trajectory() {
    let c = cfg(0.01, 20, 20);

    let bare = tempdir("noop_bare");
    let mut s = rigid_ic(7);
    run_isolated_disk(&mut s, &c, DiskBackend::Cpu, &bare).unwrap();

    let rigid = tempdir("noop_rigid");
    let mut s2 = rigid_ic(7);
    run_isolated_disk(&mut s2, &c, DiskBackend::Rigid(halo()), &rigid).unwrap();

    let (fb, fr) = (snaps(&bare), snaps(&rigid));
    assert_eq!(
        fb.len(),
        2,
        "expected the t=0 IC plus one integrated output"
    );
    assert_eq!(
        std::fs::read(&fb[0]).unwrap(),
        std::fs::read(&fr[0]).unwrap(),
        "the t=0 snapshot is the unintegrated IC and must be identical"
    );
    assert_ne!(
        std::fs::read(&fb[1]).unwrap(),
        std::fs::read(&fr[1]).unwrap(),
        "the rigid backend integrated the SAME field as the bare one — the external \
         field is not attached"
    );
}

/// The physics statement of the same thing, and the one that would catch a field
/// that is attached but inert (a zero field, a field at the wrong centre, a sign
/// slip). The disk's rotation curve is built for halo + disk gravity; supply only
/// the disk's and it is centrifugally over-supported and expands.
///
/// One orbit at R = 2 R_d. Tolerances are qualitative on purpose — this separates
/// "held" from "flew apart", not a precision claim about either.
#[test]
fn the_rigid_halo_holds_a_disk_the_bare_run_expands() {
    let d = disk();
    let r_ref = 2.0 * SCALE_LENGTH;
    let t_orbit = std::f64::consts::TAU * r_ref / d.circular_velocity(r_ref);
    let n_steps = 400_u64;
    let c = cfg(t_orbit / n_steps as f64, n_steps, n_steps);

    let r0 = half_mass_radius(&rigid_ic(7));

    let mut s_rigid = rigid_ic(7);
    run_isolated_disk(
        &mut s_rigid,
        &c,
        DiskBackend::Rigid(halo()),
        &tempdir("phys_rigid"),
    )
    .unwrap();
    let ratio_rigid = half_mass_radius(&s_rigid) / r0;

    let mut s_bare = rigid_ic(7);
    run_isolated_disk(&mut s_bare, &c, DiskBackend::Cpu, &tempdir("phys_bare")).unwrap();
    let ratio_bare = half_mass_radius(&s_bare) / r0;

    assert!(
        (0.85..1.25).contains(&ratio_rigid),
        "a disk in its own rigid halo should stay put over one orbit, r_half ratio \
         was {ratio_rigid:.3}"
    );
    assert!(
        ratio_bare > 1.4,
        "the same disk with NO halo gravity is centrifugally over-supported and must \
         visibly expand; r_half ratio was only {ratio_bare:.3} — if this is the \
         control that failed, the Cpu backend is picking up a halo it should not have"
    );
}
