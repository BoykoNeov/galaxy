//! `RigidHalo<H>` — any `SphericalHalo` as a rigid analytic external potential —
//! and the `SphericalHalo::potential` it rides on.
//!
//! Gates:
//!   - closed-form acceleration and potential for Plummer and Hernquist, hand
//!     forms written inline; the origin is finite (a = 0, Φ(0) finite);
//!   - for every halo model the (g, Φ) pair is CONSISTENT: dΦ/dr by central
//!     difference equals G M(<r)/r² = |a| — the property the energy diagnostic
//!     depends on;
//!   - |a| = G M(<r)/r² against each model's own enclosed mass (truncated NFW has
//!     no closed form; this ties the field to the mass profile the disk IC uses);
//!   - the payoff: a cold disk with ZERO halo particles, self-gravitating under
//!     Barnes-Hut inside a rigid Plummer halo, holds equilibrium over an orbit —
//!     and, with no halo shot noise, holds it TIGHTER than the live-halo gate
//!     (`disk_stability.rs`: r_half < 0.20); the rigid field exerts no torque, so
//!     L_z is held to the tree's own O(θ²) monopole leak, 20× under the live band;
//!   - test-particle mode: a negligible-mass disk in the rigid halo is a set of
//!     exact circular orbits, so every particle's cylindrical radius stays put.

use galaxy_core::{
    DVec3, ExternalPotential, Integrator, LeapfrogKdk, Progenitor, State, StaticBackground,
};
use galaxy_ic::{ExponentialDisk, Hernquist, Nfw, Plummer, RigidHalo, SphericalHalo, TruncatedNfw};
use galaxy_solvers::{BarnesHut, ExternalField};

const G: f64 = 1.0;

#[test]
fn plummer_rigid_field_matches_the_closed_form() {
    let (m, a) = (2.0, 0.7);
    let h = RigidHalo(Plummer::new(G, m, a));
    for p in [
        DVec3::new(0.3, -0.2, 0.1),
        DVec3::new(-1.5, 0.0, 2.0),
        DVec3::new(0.0, 5.0, 0.0),
    ] {
        let r2 = p.length_squared();
        let want_a = -p * (G * m / (r2 + a * a).powf(1.5));
        let want_phi = -G * m / (r2 + a * a).sqrt();
        assert!((h.acceleration(p) - want_a).length() < 1e-14 * want_a.length());
        assert!((h.potential(p) - want_phi).abs() < 1e-14 * want_phi.abs());
    }
    assert_eq!(h.acceleration(DVec3::ZERO), DVec3::ZERO);
    assert!((h.potential(DVec3::ZERO) + G * m / a).abs() < 1e-14);
}

#[test]
fn hernquist_rigid_field_matches_the_closed_form() {
    let (m, a) = (1.0, 1.3);
    let h = RigidHalo(Hernquist::new(G, m, a));
    for p in [DVec3::new(0.2, 0.1, -0.3), DVec3::new(-2.0, 1.0, 0.5)] {
        let r = p.length();
        // M(<r) = M r²/(r+a)² ⇒ |a| = G M /(r+a)².
        let want_a = -p / r * (G * m / ((r + a) * (r + a)));
        let want_phi = -G * m / (r + a);
        assert!((h.acceleration(p) - want_a).length() < 1e-14 * want_a.length());
        assert!((h.potential(p) - want_phi).abs() < 1e-14 * want_phi.abs());
    }
    assert_eq!(h.acceleration(DVec3::ZERO), DVec3::ZERO);
    assert!(h.potential(DVec3::ZERO).is_finite());
}

/// dΦ/dr by central difference must equal G M(<r)/r² = |a| for every model: Φ
/// rises outward toward zero, so the radial acceleration is `a_r = −dΦ/dr = −G M/r²`.
fn assert_field_consistent<H: SphericalHalo + Copy>(name: &str, halo: H, radii: &[f64]) {
    let rigid = RigidHalo(halo);
    for &r in radii {
        let dr = 1e-5 * r;
        let dphi_dr = (halo.potential(r + dr) - halo.potential(r - dr)) / (2.0 * dr);
        let g_enc = G * halo.enclosed_mass(r) / (r * r);
        assert!(
            (dphi_dr - g_enc).abs() < 1e-6 * g_enc,
            "{name}: dΦ/dr = {dphi_dr} vs G M(<r)/r² = {g_enc} at r = {r}"
        );
        // And the field itself: radial, inward, magnitude G M(<r)/r², Φ forwarded.
        let p = DVec3::new(r, 0.0, 0.0);
        let a = rigid.acceleration(p);
        assert!((a.x + g_enc).abs() < 1e-12 * g_enc && a.y == 0.0 && a.z == 0.0);
        let q = DVec3::new(0.0, 0.6 * r, 0.8 * r); // same radius, other direction
        assert!((rigid.acceleration(q).length() - g_enc).abs() < 1e-12 * g_enc);
        assert_eq!(rigid.potential(q), halo.potential(r));
    }
}

#[test]
fn every_halo_model_has_a_consistent_force_potential_pair() {
    let radii = [0.05, 0.3, 1.0, 3.0, 12.0];
    assert_field_consistent("Plummer", Plummer::new(G, 1.0, 1.0), &radii);
    assert_field_consistent("Hernquist", Hernquist::new(G, 1.0, 1.0), &radii);
    assert_field_consistent("NFW", Nfw::new(G, 1.0, 1.0, 10.0), &radii);
    // Truncated NFW: inside r_vir, across the skirt, and beyond the outer edge.
    let t = TruncatedNfw::new(Nfw::new(G, 1.0, 1.0, 10.0), 1.0);
    assert_field_consistent("TruncatedNfw", t, &[0.1, 1.0, 5.0, 9.9, 10.5, 12.0]);
}

// ---------- the payoff: a disk with no halo particles ----------

const N_DISK: usize = 1500;
const SEED: u64 = 0x5AB1E;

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

fn lz(s: &State) -> f64 {
    (0..s.len())
        .map(|i| s.pos[i].cross(s.vel[i]).z * s.mass[i])
        .sum()
}

#[test]
fn cold_disk_in_a_rigid_plummer_halo_holds_equilibrium_without_halo_particles() {
    let halo = Plummer::new(G, 1.0, 1.0);
    let d = ExponentialDisk::new(0.1, 0.5, 0.05, 2.0, halo);
    // ZERO halo particles: the halo is the rigid field.
    let mut s = d.sample(0, N_DISK, SEED);
    assert_eq!(s.len(), N_DISK);
    assert!(s.progenitor.iter().all(|&p| p == Progenitor(1)));

    let mut solver = ExternalField::new(BarnesHut::new(G, 0.05, 0.5), RigidHalo(halo));
    let mut integ = LeapfrogKdk::new();
    let bg = StaticBackground;
    let t_orbit = std::f64::consts::TAU * d.scale_length / d.circular_velocity(d.scale_length);
    let dt = 0.02;
    let steps = (t_orbit / dt).round() as usize;

    let e0 = galaxy_core::diagnostics::total_energy(&s, &solver);
    let lz0 = lz(&s);
    let (rhalf0, r90_0, rmsz0) = disk_shape(&s);
    let (mut max_e, mut max_lz, mut max_rh, mut max_r90, mut max_rz) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 1.0_f64);
    for step in 1..=steps {
        integ.step(&mut s, &mut solver, &bg, dt);
        if step % 10 == 0 {
            max_lz = max_lz.max(((lz(&s) - lz0) / lz0).abs());
            let (rh, r90, rz) = disk_shape(&s);
            max_rh = max_rh.max(((rh - rhalf0) / rhalf0).abs());
            max_r90 = max_r90.max(((r90 - r90_0) / r90_0).abs());
            max_rz = max_rz.max(rz / rmsz0);
        }
        if step % (steps / 5) == 0 {
            let e = galaxy_core::diagnostics::total_energy(&s, &solver);
            max_e = max_e.max(((e - e0) / e0).abs());
        }
    }
    eprintln!("rigid-halo cold disk: dE {max_e:.2e} dLz {max_lz:.2e} r_half {max_rh:.3} r90 {max_r90:.3} rms-z ratio {max_rz:.2}");
    assert!(max_e < 0.01, "energy not conserved: {max_e:e}");
    // A spherical rigid field exerts no torque about the origin, so what is left
    // is the TREE's own leak: Barnes-Hut monopole forces are not pairwise
    // antisymmetric, so the disk's self-gravity carries an O(θ²) internal torque
    // (measured 1.3e-4 at θ = 0.5; DirectSum would be roundoff). Still 20× under
    // the live-halo band (2e-2), which is dominated by halo shot noise.
    assert!(max_lz < 1e-3, "L_z not conserved: {max_lz:e}");
    // No halo shot noise ⇒ far tighter than the live-halo band (0.20): measured
    // 0.013 / 0.026.
    assert!(max_rh < 0.05, "half-mass radius drifted: {max_rh}");
    assert!(max_r90 < 0.05, "90% radius drifted: {max_r90}");
    assert!(max_rz < 3.0, "disk puffed up: {max_rz}");
}

#[test]
fn test_particle_disk_in_a_rigid_halo_conserves_every_particle_s_energy_and_l() {
    // A negligible-mass disk with self-gravity OFF: each particle moves in the
    // rigid spherical field alone, so its OWN energy ½v² + Φ(r) and angular-momentum
    // vector are exact invariants (leapfrog: bounded E oscillation, L to roundoff).
    // That is the honest test-particle gate. The naive one — "every cylindrical
    // radius stays put" — is confounded by the IC: `sample(0, n)` recentres the
    // disk on its own COM, which for a lone disk shifts it off the rigid centre by
    // O(R/√N) (a sloshing mode; 5% at N = 400, 0.25% at the 40k production
    // count), so radii are only gated loosely on the outer disk.
    let halo = Plummer::new(G, 1.0, 1.0);
    let d = ExponentialDisk::new(1e-9, 0.5, 0.005, 2.0, halo);
    let n = 4000;
    let mut s = d.sample(0, n, SEED);
    let rigid = RigidHalo(halo);
    let mut solver: ExternalField<BarnesHut, RigidHalo<Plummer>> =
        ExternalField::test_particles(rigid);
    let mut integ = LeapfrogKdk::new();
    let bg = StaticBackground;
    let energy = |p: DVec3, v: DVec3| 0.5 * v.length_squared() + rigid.potential(p);
    let e0: Vec<f64> = (0..n).map(|i| energy(s.pos[i], s.vel[i])).collect();
    let l0: Vec<DVec3> = (0..n).map(|i| s.pos[i].cross(s.vel[i])).collect();
    let r0: Vec<f64> = s
        .pos
        .iter()
        .map(|p| (p.x * p.x + p.y * p.y).sqrt())
        .collect();
    let dt = 0.005;
    let (mut max_de, mut max_dl, mut max_dr) = (0.0_f64, 0.0_f64, 0.0_f64);
    for _ in 0..2000 {
        integ.step(&mut s, &mut solver, &bg, dt);
        for i in 0..n {
            max_de = max_de.max(((energy(s.pos[i], s.vel[i]) - e0[i]) / e0[i]).abs());
            max_dl = max_dl.max((s.pos[i].cross(s.vel[i]) - l0[i]).length() / l0[i].length());
            if r0[i] > 0.3 {
                let r = (s.pos[i].x * s.pos[i].x + s.pos[i].y * s.pos[i].y).sqrt();
                max_dr = max_dr.max(((r - r0[i]) / r0[i]).abs());
            }
        }
    }
    eprintln!("test-particle disk: max |dE/E| {max_de:.2e} max |dL|/L {max_dl:.2e} max |dR|/R {max_dr:.3}");
    // Leapfrog energy error is O((Ω dt)²) ≈ 5e-5 here; L is exact for a central force.
    assert!(max_de < 1e-3, "per-particle energy drifted: {max_de:e}");
    assert!(
        max_dl < 1e-12,
        "per-particle angular momentum drifted: {max_dl:e}"
    );
    // Outer-disk radii: the COM slosh (~0.8% at N = 4000) plus the O((z/R)²) wobble.
    assert!(max_dr < 0.05, "outer-disk radii wandered: {max_dr}");
}
