//! Evolve-and-stay-put gate for the WARM disk in a CUSPY halo — the dynamical
//! counterpart of `warm_disk_in_cuspy_halo.rs`, mirroring
//! `disk_in_cuspy_halo_stability.rs` (cold) at the same cusp-resolving resolution
//! (N_halo = 6000, ε = 0.01 r_s: the M5f finding that a live cusp must be RESOLVED
//! for the disk to read the force it was placed on).
//!
//! What this adds over the cold gate: the warm disk carries dispersion set by the
//! constant-Q prescription and a mean streaming reduced by asymmetric drift — both
//! derived under the epicyclic approximation in a potential whose inner κ/Ω is √3,
//! not the core's 2. A wrong drift sign or a mis-scaled σ would show up here as
//! a radial breathing (r_half / r_90 drift) the analytic gates cannot see, exactly
//! as the finding `equilibrium-IC-stability-validates-DF-shape` warns. Bands are
//! the cold gate's — a warm disk must do at least as well radially; the RMS-z
//! ratio is expected to STAY NEAR 1 (the sheet now has vertical support) where the
//! cold sheet settled by ~2×.

use galaxy_core::{DVec3, Integrator, LeapfrogKdk, Progenitor, State, StaticBackground};
use galaxy_ic::{ExponentialDisk, Hernquist};
use galaxy_solvers::BarnesHut;

const N_HALO: usize = 6000;
const N_DISK: usize = 1500;
const SEED: u64 = 0x5AB1E;
const EPS_FRAC: f64 = 0.01;
const Q: f64 = 1.5;

#[test]
fn warm_disk_holds_together_in_cuspy_halo() {
    let d = fiducial();
    let mut s = d.sample(N_HALO, N_DISK, SEED);
    let mut solver = BarnesHut::new(d.g, EPS_FRAC * d.halo.scale_radius, 0.5);
    let mut integ = LeapfrogKdk::new();
    let bg = StaticBackground;

    let t_orbit = std::f64::consts::TAU * d.scale_length / d.circular_velocity(d.scale_length);
    let dt = 0.02;
    let steps = (t_orbit / dt).round() as usize;

    let e0 = galaxy_core::diagnostics::total_energy(&s, &solver);
    let lz0 = angular_momentum(&s).z;
    let (rhalf0, r90_0, rmsz0) = disk_shape(&s);

    let mut max_e_err = 0.0_f64;
    let mut max_lz_err = 0.0_f64;
    let mut max_rhalf_dev = 0.0_f64;
    let mut max_r90_dev = 0.0_f64;
    let mut max_rmsz_ratio = 1.0_f64;
    let mut min_rmsz_ratio = 1.0_f64;

    let energy_every = steps / 5;
    for step in 1..=steps {
        integ.step(&mut s, &mut solver, &bg, dt);
        if step % 10 == 0 {
            let lz = angular_momentum(&s).z;
            max_lz_err = max_lz_err.max(((lz - lz0) / lz0).abs());
            let (rhalf, r90, rmsz) = disk_shape(&s);
            max_rhalf_dev = max_rhalf_dev.max(((rhalf - rhalf0) / rhalf0).abs());
            max_r90_dev = max_r90_dev.max(((r90 - r90_0) / r90_0).abs());
            max_rmsz_ratio = max_rmsz_ratio.max(rmsz / rmsz0);
            min_rmsz_ratio = min_rmsz_ratio.min(rmsz / rmsz0);
        }
        if step % energy_every == 0 {
            let e = galaxy_core::diagnostics::total_energy(&s, &solver);
            max_e_err = max_e_err.max(((e - e0) / e0).abs());
        }
    }
    eprintln!(
        "warm cuspy disk over one orbit: dE {max_e_err:.2e} dLz {max_lz_err:.2e} \
         r_half dev {max_rhalf_dev:.3} r90 dev {max_r90_dev:.3} rms-z ratio \
         [{min_rmsz_ratio:.2}, {max_rmsz_ratio:.2}]"
    );

    assert!(max_e_err < 0.02, "energy not conserved: {max_e_err:e}");
    assert!(max_lz_err < 0.02, "L_z not conserved: {max_lz_err:e}");
    assert!(
        max_rhalf_dev < 0.20,
        "disk half-mass radius drifted grossly: {max_rhalf_dev}"
    );
    assert!(
        max_r90_dev < 0.20,
        "disk 90% Lagrangian radius drifted grossly: {max_r90_dev}"
    );
    // The warm sheet has vertical support (σ_z), so unlike the cold v_z = 0 layer
    // it should neither collapse nor puff up by a large factor.
    assert!(
        (0.5..2.0).contains(&max_rmsz_ratio) && min_rmsz_ratio > 0.5,
        "disk thickness changed grossly: ratio in [{min_rmsz_ratio}, {max_rmsz_ratio}]"
    );
}

fn fiducial() -> ExponentialDisk<Hernquist> {
    let halo = Hernquist::new(1.0, 1.0, 1.0);
    ExponentialDisk::new(0.1, 0.5, 0.05, 2.0, halo).with_toomre_q(Q)
}

fn angular_momentum(s: &State) -> DVec3 {
    (0..s.len()).fold(DVec3::ZERO, |l, i| l + s.pos[i].cross(s.vel[i]) * s.mass[i])
}

/// (cylindrical half-mass radius, 90% Lagrangian radius, RMS z) of the disk
/// population about its own centre of mass.
fn disk_shape(s: &State) -> (f64, f64, f64) {
    let idx: Vec<usize> = (0..s.len())
        .filter(|&i| s.progenitor[i] == Progenitor(1))
        .collect();
    let com = idx.iter().fold(DVec3::ZERO, |c, &i| c + s.pos[i]) / idx.len() as f64;
    let mut r: Vec<f64> = idx
        .iter()
        .map(|&i| {
            let p = s.pos[i] - com;
            (p.x * p.x + p.y * p.y).sqrt()
        })
        .collect();
    r.sort_by(|a, b| a.total_cmp(b));
    let rmsz = (idx
        .iter()
        .map(|&i| (s.pos[i].z - com.z).powi(2))
        .sum::<f64>()
        / idx.len() as f64)
        .sqrt();
    (r[r.len() / 2], r[(r.len() * 9) / 10], rmsz)
}
