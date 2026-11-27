//! Gates for the hot stellar bulge (S0c, `docs/plans/unfurling-argent-arms.md`):
//! `ExponentialDisk::with_bulge`.
//!
//! What has to be true for the S0c run to mean anything:
//!
//! 1. **The potential is the rotation curve's.** `relative_potential` is the
//!    spherical total the bulge's DF is built in; its slope must be exactly the pull
//!    v_c²/r the disk is placed on, and it must fall as G M_total / r far out.
//! 2. **The bulge joins the disk's dynamics.** v_c and κ include the Hernquist mass
//!    (hand formula / numerical definition, never the code's own expression).
//! 3. **The baseline is untouched.** Halo + disk positions bit-identical to the same
//!    disk without a bulge; bulge stars appended, tagged `Progenitor(2)`, with the
//!    disk star mass.
//! 4. **The bulge starts in equilibrium with EVERYTHING.** Its radial velocity
//!    dispersion matches the isotropic Jeans equation in the TOTAL potential — an
//!    oracle independent of the Eddington machinery that produced the velocities.
//!    An isolated-Hernquist DF (the shortcut) would be too cold and fail here.
//! 5. **Combinations that would silently misbehave fail loud**: a bulge in
//!    `DiskCollision` (tag 2 is the second galaxy's halo there).
//! 6. **Bulge + gas (S3, user call 2026-11-27; replaces v1's bulge + gas
//!    rejection).** The gas layer rides on the bulge IC without moving it: halo,
//!    disk and bulge positions bit-identical to the gas-free bulge IC, only the disk
//!    stars lighter by (1 − f), the bulge mass untouched, the whole system's COM and
//!    momentum zero, and the gas's stability scan sees the bulge's κ. The builder
//!    order (bulge then gas, or gas then bulge) does not matter.

use galaxy_core::{DVec3, Progenitor, State};
use galaxy_ic::{DiskCollision, ExponentialDisk, Hernquist, Plummer};

const G: f64 = 1.0;
const DISK_MASS: f64 = 0.4;
const RD: f64 = 0.5;
const R_MAX: f64 = 2.0;
/// S0c's halo: lightened so halo + bulge mass inside 2R_d matches S0's unit halo.
const HALO_MASS: f64 = 0.7662;
const BULGE_MASS: f64 = 0.1;
const BULGE_A: f64 = 0.1;
/// Bulge stars are drawn only inside r_t = 50 a. An untruncated Hernquist tail puts
/// a few of 10k stars at r ~ 1e3, which drags a plain-mean recentre off by ~a (the
/// first green attempt measured the median radius 20% high). Inside r_t the
/// profile is exact, and the undrawn outer shell exerts no force there.
const R_T: f64 = 50.0 * BULGE_A;
/// Hand formula: fraction of the Hernquist mass inside r_t, (r_t / (r_t + a))².
fn f_t() -> f64 {
    (R_T / (R_T + BULGE_A)).powi(2)
}

fn halo() -> Plummer {
    Plummer::new(G, HALO_MASS, 1.0)
}

fn bare_disk() -> ExponentialDisk<Plummer> {
    ExponentialDisk::new(DISK_MASS, RD, 0.1 * RD, R_MAX, halo()).with_toomre_q(1.2)
}

fn bulge() -> Hernquist {
    Hernquist::new(G, BULGE_MASS, BULGE_A)
}

fn disk() -> ExponentialDisk<Plummer> {
    bare_disk().with_bulge(bulge())
}

/// Hand formula: Hernquist M(<r) = M r² / (r + a)².
fn bulge_m(r: f64) -> f64 {
    BULGE_MASS * r * r / ((r + BULGE_A) * (r + BULGE_A))
}

/// Total enclosed mass in the IC's spherical approximation, assembled by hand.
fn m_total(d: &ExponentialDisk<Plummer>, r: f64) -> f64 {
    halo().enclosed_mass(r) + bulge_m(r) + d.disk_enclosed_mass(r)
}

// --- 1. the potential ---------------------------------------------------------

/// Radii for finite differences: none within a stencil of r_max (the H3 straddle).
const RADII: [f64; 7] = [0.02, 0.07, 0.3, 0.9, 1.5, 2.5, 4.0];

#[test]
fn potential_slope_is_the_pull_with_and_without_a_bulge() {
    for d in [bare_disk(), disk()] {
        for r in RADII {
            let h = 1e-5 * r;
            let slope = -(d.relative_potential(r + h) - d.relative_potential(r - h)) / (2.0 * h);
            let pull = d.circular_velocity(r).powi(2) / r;
            assert!(
                (slope / pull - 1.0).abs() < 1e-6,
                "r = {r}: -dPsi/dr = {slope}, v_c^2/r = {pull}"
            );
        }
    }
}

#[test]
fn potential_falls_as_total_mass_over_r_far_out() {
    for (d, m_tot) in [
        (bare_disk(), HALO_MASS + DISK_MASS),
        (disk(), HALO_MASS + DISK_MASS + BULGE_MASS),
    ] {
        let r = 1e5;
        let psi = d.relative_potential(r);
        assert!(
            (psi * r / (G * m_tot) - 1.0).abs() < 1e-4,
            "Psi(1e5) * r / G M = {}",
            psi * r / (G * m_tot)
        );
        assert!(d.relative_potential(0.0).is_finite() && d.relative_potential(0.0) > 0.0);
    }
}

// --- 2. rotation curve and epicyclic frequency --------------------------------

#[test]
fn bulge_adds_its_hernquist_mass_to_the_rotation_curve() {
    let d = disk();
    for r in RADII {
        let want = (G * m_total(&d, r) / r).sqrt();
        let got = d.circular_velocity(r);
        assert!((got / want - 1.0).abs() < 1e-12, "r = {r}: {got} vs {want}");
    }
    assert!((d.total_mass() - (HALO_MASS + DISK_MASS + BULGE_MASS)).abs() < 1e-12);
}

#[test]
fn epicyclic_frequency_with_a_bulge_matches_its_definition() {
    // kappa^2 = R dOmega^2/dR + 4 Omega^2, Omega^2 = v_c^2/R^2, by central difference.
    let d = disk();
    let omega2 = |r: f64| (d.circular_velocity(r) / r).powi(2);
    for r in [0.05, 0.2, 0.5, 1.0, 1.5] {
        let h = 1e-5 * r;
        let def = r * (omega2(r + h) - omega2(r - h)) / (2.0 * h) + 4.0 * omega2(r);
        let got = d.epicyclic_frequency(r).powi(2);
        assert!((got / def - 1.0).abs() < 1e-5, "r = {r}: {got} vs {def}");
    }
}

// --- 3. sampling layout -------------------------------------------------------

const N_HALO: usize = 2_000;
const N_DISK: usize = 4_000;
const SEED: u64 = 0x00C0_FFEE;

#[test]
fn bulge_stars_are_appended_with_the_disk_star_mass() {
    let d = disk();
    let n_bulge = d.bulge_particle_count(N_DISK);
    // 1000 stars of the disk-star mass would carry the whole bulge; only the
    // fraction inside r_t is drawn: round(1000 * (50/51)^2) = 961.
    assert_eq!(n_bulge, (1_000.0 * f_t()).round() as usize);
    assert_eq!(n_bulge, 961);
    assert_eq!(bare_disk().bulge_particle_count(N_DISK), 0);
    assert_eq!(bare_disk().bulge(), None);
    assert_eq!(d.bulge(), Some(bulge()));

    let s = d.sample(N_HALO, N_DISK, SEED);
    s.assert_consistent();
    assert_eq!(s.len(), N_HALO + N_DISK + n_bulge);
    for (i, p) in s.progenitor.iter().enumerate() {
        let want = if i < N_HALO {
            0
        } else if i < N_HALO + N_DISK {
            1
        } else {
            2
        };
        assert_eq!(*p, Progenitor(want), "particle {i}");
    }
    let m_disk = s.mass[N_HALO];
    for &m in &s.mass[N_HALO + N_DISK..] {
        assert!((m - BULGE_MASS / 1_000.0).abs() < 1e-18);
        assert!(
            (m / m_disk - 1.0).abs() < 1e-12,
            "bulge {m} vs disk {m_disk}"
        );
    }
    let ids: Vec<u64> = s.id.iter().map(|i| i.0).collect();
    assert_eq!(ids, (0..s.len() as u64).collect::<Vec<_>>());
    assert!(s.formation_time.iter().all(|&t| t == State::PRIMORDIAL));
}

#[test]
fn halo_and_disk_positions_are_bit_identical_to_the_bulge_free_disk() {
    let with = disk().sample(N_HALO, N_DISK, SEED);
    let without = bare_disk().sample(N_HALO, N_DISK, SEED);
    let n = N_HALO + N_DISK;
    assert_eq!(&with.pos[..n], &without.pos[..], "positions must not move");
    assert_eq!(&with.mass[..n], &without.mass[..]);
    // The disk's VELOCITIES must change — it now orbits in a deeper potential.
    let moved = (N_HALO..n)
        .filter(|&i| with.vel[i] != without.vel[i])
        .count();
    assert!(moved > N_DISK / 2, "only {moved} disk velocities changed");
}

#[test]
fn the_bulge_is_recentred_on_its_own() {
    let s = disk().sample(N_HALO, N_DISK, SEED);
    let b = N_HALO + N_DISK..s.len();
    let m: f64 = s.mass[b.clone()].iter().sum();
    let com = b.clone().fold(DVec3::ZERO, |a, i| a + s.pos[i] * s.mass[i]) / m;
    let mom = b.fold(DVec3::ZERO, |a, i| a + s.vel[i] * s.mass[i]);
    assert!(com.length() < 1e-12, "bulge COM {com:?}");
    assert!(mom.length() < 1e-12, "bulge momentum {mom:?}");
}

#[test]
fn no_bulge_star_is_drawn_beyond_the_truncation_radius() {
    let s = disk().sample(0, 40_000, SEED);
    let r_far = s.pos[40_000..]
        .iter()
        .map(|x| x.length())
        .fold(0.0, f64::max);
    // Recentring moves stars by at most the (tiny) mean offset.
    assert!(r_far <= 1.01 * R_T, "farthest bulge star at r = {r_far}");
    assert!(
        r_far > 0.5 * R_T,
        "the tail up to r_t should be populated: {r_far}"
    );
}

// --- 4. equilibrium -----------------------------------------------------------

/// Bulge-only sample big enough for 3-7% dispersion statistics: 40k disk stars at
/// 1e-5 each => 10k-star bulge mass, 9612 drawn inside r_t. No halo particles (the halo's pull is analytic in
/// the potential the bulge was built in, whether or not it is sampled).
fn big_bulge() -> Vec<(DVec3, DVec3)> {
    let d = disk();
    let s = d.sample(0, 40_000, SEED);
    (40_000..s.len()).map(|i| (s.pos[i], s.vel[i])).collect()
}

#[test]
fn bulge_half_mass_radius_is_hernquist() {
    let mut r: Vec<f64> = big_bulge().iter().map(|(x, _)| x.length()).collect();
    assert_eq!(r.len(), 9_612);
    r.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = r[r.len() / 2];
    // Median of the truncated profile: M(<r)/M = f_t / 2, so r/(r+a) = sqrt(f_t/2).
    let q = (f_t() / 2.0).sqrt();
    let want = BULGE_A * q / (1.0 - q);
    assert!(
        (median / want - 1.0).abs() < 0.03,
        "median {median} vs {want}"
    );
}

/// Isotropic Jeans oracle: sigma_r^2(r) = (1/rho_b) Int_r^inf rho_b G M_tot / r'^2 dr',
/// by log-spaced trapezoid — independent of the Eddington inversion.
fn jeans_sigma2(d: &ExponentialDisk<Plummer>, r: f64) -> f64 {
    let b = bulge();
    let (n, r_hi) = (6000, 1e5);
    let ln = (r_hi / r).ln();
    let mut sum = 0.0;
    let mut prev: Option<(f64, f64)> = None;
    for k in 0..=n {
        let rr = r * (ln * k as f64 / n as f64).exp();
        // integrand in d(ln r): rho_b G M / r^2 * r
        let f = b.density(rr) * G * m_total(d, rr) / rr;
        if let Some((pr, pf)) = prev {
            sum += 0.5 * (f + pf) * (rr / pr).ln();
        }
        prev = Some((rr, f));
    }
    sum / b.density(r)
}

#[test]
fn bulge_dispersion_matches_isotropic_jeans_in_the_total_potential() {
    let d = disk();
    let stars = big_bulge();
    // (r_lo, r_hi, tolerance): ~830 / 1390 / 1940 / 1960 / 1860 stars per bin.
    for (lo, hi, tol) in [
        (0.02, 0.05, 0.12),
        (0.05, 0.1, 0.08),
        (0.1, 0.2, 0.07),
        (0.2, 0.4, 0.07),
        (0.4, 1.0, 0.07),
    ] {
        let (mut vr2, mut vt2, mut oracle, mut n) = (0.0, 0.0, 0.0, 0usize);
        for (x, v) in &stars {
            let r = x.length();
            if r < lo || r >= hi {
                continue;
            }
            let rhat = *x / r;
            let v_r = v.dot(rhat);
            vr2 += v_r * v_r;
            vt2 += (*v - rhat * v_r).length_squared();
            oracle += jeans_sigma2(&d, r);
            n += 1;
        }
        let (vr2, vt2, oracle) = (vr2 / n as f64, vt2 / n as f64, oracle / n as f64);
        assert!(
            (vr2 / oracle - 1.0).abs() < tol,
            "r in [{lo}, {hi}) ({n} stars): <v_r^2> = {vr2:.5}, Jeans = {oracle:.5}"
        );
        // Isotropy: two tangential components each carry sigma_r^2.
        assert!(
            (vt2 / (2.0 * vr2) - 1.0).abs() < tol + 0.03,
            "r in [{lo}, {hi}): <v_t^2>/2 = {:.5} vs <v_r^2> = {vr2:.5}",
            vt2 / 2.0
        );
    }
}

#[test]
fn bulge_distribution_function_is_non_negative() {
    let d = disk();
    let df = d.bulge_distribution_function().expect("a bulge was set");
    let psi0 = d.relative_potential(0.0);
    assert!((df.psi_max() / psi0 - 1.0).abs() < 1e-9);
    for k in 1..2000 {
        let e = psi0 * k as f64 / 2000.0;
        assert!(df.f(e) >= 0.0, "f({e}) = {} < 0", df.f(e));
    }
    assert!(bare_disk().bulge_distribution_function().is_none());
}

// --- 5. fail-loud combinations ------------------------------------------------

#[test]
#[should_panic(expected = "bulge")]
fn a_bulge_in_a_disk_collision_is_rejected() {
    let _ = DiskCollision::new(disk(), bare_disk(), 1.0, 1.0, 5.0);
}

#[test]
#[should_panic(expected = "G")]
fn a_bulge_with_a_different_g_is_rejected() {
    let _ = bare_disk().with_bulge(Hernquist::new(2.0, BULGE_MASS, BULGE_A));
}

// --- 6. bulge + gas (S3) -------------------------------------------------------

const GAS_F: f64 = 0.15;
const GAS_CS: f64 = 0.05;
const N_GAS: usize = 1_500;

#[test]
fn bulge_and_gas_builders_commute() {
    let a = disk()
        .with_gas(GAS_F, GAS_CS)
        .sample_gas(N_HALO, N_DISK, N_GAS, SEED);
    let b = bare_disk()
        .with_gas(GAS_F, GAS_CS)
        .with_bulge(bulge())
        .sample_gas(N_HALO, N_DISK, N_GAS, SEED);
    assert_eq!(a.pos, b.pos);
    assert_eq!(a.vel, b.vel);
    assert_eq!(a.mass, b.mass);
}

#[test]
fn gas_rides_on_the_bulge_ic_without_moving_it() {
    let d = disk();
    let n_bulge = d.bulge_particle_count(N_DISK);
    let dry = d.sample(N_HALO, N_DISK, SEED);
    let wet = d
        .with_gas(GAS_F, GAS_CS)
        .sample_gas(N_HALO, N_DISK, N_GAS, SEED);
    wet.assert_consistent();
    let n_star = N_HALO + N_DISK + n_bulge;
    assert_eq!(wet.len(), n_star + N_GAS);
    // Halo, disk and bulge: same positions and velocities as the gas-free bulge IC
    // (gas splits the disk MASS but leaves v_c, κ and every star's draw alone).
    assert_eq!(&wet.pos[..n_star], &dry.pos[..]);
    assert_eq!(&wet.vel[..n_star], &dry.vel[..]);
    // Masses: halo unchanged, disk stars × (1 − f), bulge unchanged.
    assert_eq!(&wet.mass[..N_HALO], &dry.mass[..N_HALO]);
    for i in N_HALO..N_HALO + N_DISK {
        assert!((wet.mass[i] - dry.mass[i] * (1.0 - GAS_F)).abs() <= 1e-15 * dry.mass[i]);
    }
    assert_eq!(
        &wet.mass[N_HALO + N_DISK..n_star],
        &dry.mass[N_HALO + N_DISK..]
    );
    // Tags: halo 0, disk 1, bulge 2 (collisionless), then gas at the IC's body-frame
    // gas tag 4.
    for i in 0..wet.len() {
        let (want, gas) = if i < N_HALO {
            (0, false)
        } else if i < N_HALO + N_DISK {
            (1, false)
        } else if i < n_star {
            (2, false)
        } else {
            (4, true)
        };
        assert_eq!(wet.progenitor[i], Progenitor(want), "particle {i}");
        assert_eq!(
            wet.kind[i] == galaxy_core::Species::Gas,
            gas,
            "particle {i}"
        );
    }
    // Gas mass is f of the disk mass.
    let m_gas: f64 = wet.mass[n_star..].iter().sum();
    assert!(
        (m_gas - GAS_F * DISK_MASS).abs() < 1e-12,
        "gas mass {m_gas}"
    );
    // The whole system is centred and at rest.
    let mt: f64 = wet.mass.iter().sum();
    let com = (0..wet.len()).fold(DVec3::ZERO, |a, i| a + wet.pos[i] * wet.mass[i]) / mt;
    let mom = (0..wet.len()).fold(DVec3::ZERO, |a, i| a + wet.vel[i] * wet.mass[i]);
    assert!(com.length() < 1e-12, "system COM {com:?}");
    assert!(mom.length() < 1e-12, "system momentum {mom:?}");
}

#[test]
fn gas_stability_sees_the_bulge() {
    // The bulge raises κ (most at small R), so min Q_gas can only go up. Hand
    // check at R = 0.3: Q_gas = c_s κ / (π G f Σ), κ from its definition
    // κ² = Ω² + G M'(R)/R² with the bulge shell 4πR²ρ_b added — compared through
    // the ratio, which needs only the κs.
    let with = disk().with_gas(GAS_F, GAS_CS);
    let without = bare_disk().with_gas(GAS_F, GAS_CS);
    assert!(disk().check_gas(GAS_F, GAS_CS).is_ok());
    assert!(with.min_gas_toomre_q() >= without.min_gas_toomre_q());
    let r = 0.3;
    let ratio = with.gas_toomre_q(r) / without.gas_toomre_q(r);
    let kratio = disk().epicyclic_frequency(r) / bare_disk().epicyclic_frequency(r);
    assert!(
        (ratio - kratio).abs() < 1e-12,
        "Q ratio {ratio} vs κ ratio {kratio}"
    );
    assert!(kratio > 1.0);
}
