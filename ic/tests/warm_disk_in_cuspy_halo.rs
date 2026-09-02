//! The WARM (Toomre-Q) exponential disk in a CUSPY halo — the follow-up DESIGN
//! M5f/M5g scoped out with the caution that "the warm path leans on ρ(r), which
//! diverges at a cusp". This file settles that caution with gates instead of a
//! caveat, because it is what blocks the cuspy encounter presets (`cuspy`, `retro`,
//! `inclined`) from running warm — and a cold disk survives one flyby but
//! fragments over the several orbits of a full merger.
//!
//! The physics of why the worry does not bite: the only place the halo density
//! enters the warm kinematics is the shell-mass term of the closed-form epicyclic
//! frequency, κ² = Ω² + G·M'(R)/R² with M'(R) = 4πR²·ρ_halo(R) + 2πR·Σ(R). For a
//! ρ ∝ r⁻¹ cusp the shell mass 4πR²ρ ∝ R → 0: the *product* is finite and vanishes
//! at the centre even though ρ itself diverges. Everything downstream (σ_R = Q·3.36·
//! G Σ/κ, σ_φ = σ_R·κ/2Ω, the asymmetric-drift bracket with its central-difference
//! d ln κ/d ln R) is then finite for every R > 0, and R = 0 is guarded.
//!
//! The discriminating cusp signature, and the gate that would catch the wrong
//! halo profile feeding κ: with M(<r) ∝ r² inside a ρ ∝ r⁻¹ cusp, Ω² ∝ 1/R and the
//! definitional κ² = R dΩ²/dR + 4Ω² = 3Ω² — so κ/Ω → √3 at the centre. In a
//! Plummer CORE (M ∝ r³, solid body) κ/Ω → 2. Both Hernquist and NFW must land on
//! √3; a disk in a core must not.
//!
//! Layers, mirroring `warm_disk.rs` (Plummer): analytic self-consistency against
//! independent closed forms (hand-derived cuspy enclosed masses, the definitional
//! κ), a finiteness sweep into the cusp, statistical recovery on a realization,
//! and — in `warm_disk_in_cuspy_halo_stability.rs` — the evolve-and-stay-put run.

use galaxy_core::{DVec3, Progenitor, State};
use galaxy_ic::{ExponentialDisk, Hernquist, Nfw, Plummer, TruncatedNfw};

const PI: f64 = std::f64::consts::PI;
/// Stellar Toomre factor (π is the gas value).
const TOOMRE_FACTOR: f64 = 3.36;

// ---------- fiducial galaxies ----------

fn hernquist_warm(q: f64) -> ExponentialDisk<Hernquist> {
    let halo = Hernquist::new(1.0, 1.0, 1.0);
    ExponentialDisk::new(0.1, 0.5, 0.05, 2.0, halo).with_toomre_q(q)
}

fn nfw_warm(q: f64) -> ExponentialDisk<TruncatedNfw> {
    // M_vir 1, r_s 1, c 10 ⇒ r_vir 10; every disk radius sits far inside r_vir,
    // where the truncated halo IS the NFW closed form.
    let halo = TruncatedNfw::new(Nfw::new(1.0, 1.0, 1.0, 10.0), 1.0);
    ExponentialDisk::new(0.1, 0.5, 0.05, 2.0, halo).with_toomre_q(q)
}

// ---------- independent closed forms ----------

fn hernquist_enclosed(m: f64, a: f64, r: f64) -> f64 {
    m * r * r / ((r + a) * (r + a))
}

fn nfw_enclosed(m_vir: f64, r_s: f64, c: f64, r: f64) -> f64 {
    let m_c = (1.0 + c).ln() - c / (1.0 + c);
    let x = r / r_s;
    m_vir / m_c * ((1.0 + x).ln() - x / (1.0 + x))
}

fn disk_enclosed(md: f64, rd: f64, r_max: f64, r: f64) -> f64 {
    let f = |x: f64| 1.0 - (1.0 + x / rd) * (-x / rd).exp();
    md * f(r.min(r_max)) / f(r_max)
}

/// Independent Σ(R) for either fiducial (same disk parameters).
fn sigma_indep(md: f64, rd: f64, r_max: f64, r: f64) -> f64 {
    let u = r_max / rd;
    let sigma0 = md / (2.0 * PI * rd * rd * (1.0 - (1.0 + u) * (-u).exp()));
    if r > r_max {
        0.0
    } else {
        sigma0 * (-r / rd).exp()
    }
}

/// Definitional κ² = R dΩ²/dR + 4Ω² from an independent v_c(R) closure.
fn kappa_definitional(v_c: &dyn Fn(f64) -> f64, r: f64) -> f64 {
    let omega2 = |rr: f64| {
        let v = v_c(rr);
        (v / rr) * (v / rr)
    };
    let h = 1e-5 * r;
    let domega2_dr = (omega2(r + h) - omega2(r - h)) / (2.0 * h);
    (r * domega2_dr + 4.0 * omega2(r)).sqrt()
}

fn v_c_hernquist(d: &ExponentialDisk<Hernquist>, r: f64) -> f64 {
    let m = hernquist_enclosed(d.halo.total_mass, d.halo.scale_radius, r)
        + disk_enclosed(d.disk_mass, d.scale_length, d.r_max, r);
    (d.g * m / r).sqrt()
}

fn v_c_nfw(d: &ExponentialDisk<TruncatedNfw>, r: f64) -> f64 {
    let b = d.halo.base;
    let m = nfw_enclosed(b.virial_mass, b.scale_radius, b.concentration, r)
        + disk_enclosed(d.disk_mass, d.scale_length, d.r_max, r);
    (d.g * m / r).sqrt()
}

// ============================================================================
// 1. analytic self-consistency in the cusp
// ============================================================================

#[test]
fn epicyclic_frequency_matches_definitional_form_in_a_cusp() {
    let dh = hernquist_warm(1.5);
    let dn = nfw_warm(1.5);
    // Radii reach into the inner cusp (0.02 = Rd/25) where the shell-mass term
    // is most different from a core.
    for &r in &[0.02_f64, 0.05, 0.2, 0.5, 1.0, 1.5] {
        let want_h = kappa_definitional(&|rr| v_c_hernquist(&dh, rr), r);
        let got_h = dh.epicyclic_frequency(r);
        assert!(
            (got_h - want_h).abs() < 1e-3 * want_h,
            "Hernquist κ({r}) = {got_h} vs definitional {want_h}"
        );
        let want_n = kappa_definitional(&|rr| v_c_nfw(&dn, rr), r);
        let got_n = dn.epicyclic_frequency(r);
        assert!(
            (got_n - want_n).abs() < 1e-3 * want_n,
            "NFW κ({r}) = {got_n} vs definitional {want_n}"
        );
    }
}

#[test]
fn cusp_epicyclic_ratio_tends_to_sqrt3_while_a_core_tends_to_2() {
    // The cusp fingerprint: M(<r) ∝ r² ⇒ κ² = 3Ω² at the centre, so κ/Ω → √3. A
    // Plummer core is solid-body (M ∝ r³) ⇒ κ/Ω → 2. Measured on a NEGLIGIBLE-mass
    // disk: the exponential disk's own cylindrical mass is ∝ R² too and would
    // otherwise dominate a core's ∝ R³ at small R and drag the core ratio to √3 as
    // well (which is exactly what a first run of this gate showed).
    let r = 5e-4;
    let sqrt3 = 3.0_f64.sqrt();
    let tiny = 1e-9;
    let ratio_h = {
        let d = ExponentialDisk::new(tiny, 0.5, 0.05, 2.0, Hernquist::new(1.0, 1.0, 1.0))
            .with_toomre_q(1.5);
        d.epicyclic_frequency(r) / d.orbital_frequency(r)
    };
    let ratio_n = {
        let halo = TruncatedNfw::new(Nfw::new(1.0, 1.0, 1.0, 10.0), 1.0);
        let d = ExponentialDisk::new(tiny, 0.5, 0.05, 2.0, halo).with_toomre_q(1.5);
        d.epicyclic_frequency(r) / d.orbital_frequency(r)
    };
    for (name, ratio) in [("Hernquist", ratio_h), ("NFW", ratio_n)] {
        assert!(
            (ratio - sqrt3).abs() < 0.01 * sqrt3,
            "{name}: κ/Ω at R={r} is {ratio}, expected → √3 in a ρ ∝ r⁻¹ cusp"
        );
    }
    let dp =
        ExponentialDisk::new(tiny, 0.5, 0.05, 2.0, Plummer::new(1.0, 1.0, 1.0)).with_toomre_q(1.5);
    let core_ratio = dp.epicyclic_frequency(r) / dp.orbital_frequency(r);
    assert!(
        (core_ratio - 2.0).abs() < 0.01 * 2.0,
        "Plummer core: κ/Ω at R={r} is {core_ratio}, expected → 2 (solid body)"
    );
}

#[test]
fn radial_dispersion_recovers_input_q_in_a_cusp() {
    let q = 1.4;
    let dh = hernquist_warm(q);
    let dn = nfw_warm(q);
    for &r in &[0.05_f64, 0.3, 0.6, 1.0, 1.4] {
        let sigma = sigma_indep(0.1, 0.5, 2.0, r);
        let q_h = dh.radial_dispersion(r) * kappa_definitional(&|rr| v_c_hernquist(&dh, rr), r)
            / (TOOMRE_FACTOR * dh.g * sigma);
        assert!(
            (q_h - q).abs() < 1e-3 * q,
            "Hernquist: recovered Q({r}) = {q_h} vs input {q}"
        );
        let q_n = dn.radial_dispersion(r) * kappa_definitional(&|rr| v_c_nfw(&dn, rr), r)
            / (TOOMRE_FACTOR * dn.g * sigma);
        assert!(
            (q_n - q).abs() < 1e-3 * q,
            "NFW: recovered Q({r}) = {q_n} vs input {q}"
        );
    }
}

#[test]
fn warm_kinematics_are_finite_all_the_way_into_the_cusp() {
    // The direct answer to "ρ diverges at the cusp": sweep 10⁻⁷ Rd → r_max on a log
    // grid and require every kinematic quantity finite and physically ordered.
    let dh = hernquist_warm(1.5);
    let dn = nfw_warm(1.5);
    let n = 240;
    for i in 0..=n {
        let r = 5e-8 * (2.0_f64 / 5e-8).powf(i as f64 / n as f64);
        for (name, sr, sphi, sz, vbar, vc, rho) in [
            (
                "Hernquist",
                dh.radial_dispersion(r),
                dh.azimuthal_dispersion(r),
                dh.vertical_dispersion(r),
                dh.mean_azimuthal_velocity(r),
                dh.circular_velocity(r),
                dh.halo.density(r),
            ),
            (
                "NFW",
                dn.radial_dispersion(r),
                dn.azimuthal_dispersion(r),
                dn.vertical_dispersion(r),
                dn.mean_azimuthal_velocity(r),
                dn.circular_velocity(r),
                dn.halo.density(r),
            ),
        ] {
            assert!(rho.is_finite() && rho > 0.0, "{name}: ρ_halo({r}) = {rho}");
            for (what, v) in [("σ_R", sr), ("σ_φ", sphi), ("σ_z", sz), ("v̄_φ", vbar)] {
                assert!(v.is_finite() && v >= 0.0, "{name}: {what}({r}) = {v}");
            }
            // In the disk BODY the asymmetric drift lowers the streaming speed. It
            // does NOT inside ~0.65 Rd of this cusp — see the dedicated gate below.
            if r >= 0.4 {
                assert!(
                    vbar <= vc * (1.0 + 1e-12),
                    "{name}: v̄_φ({r}) = {vbar} > v_c = {vc}"
                );
            }
        }
    }
    // The TRUNCATION EDGE: the drift's d ln κ/d ln R central difference must not
    // straddle r_max, where Σ drops to zero and κ jumps — a straddle blows the
    // bracket up and streams the edge at ~2× v_c (found by this sweep). At and
    // just inside r_max the lag must be the ordinary positive body value.
    for &r in &[2.0_f64, 2.0 * (1.0 - 5e-6), 2.0 * (1.0 - 1e-4), 1.99] {
        for (name, vbar, vc) in [
            (
                "Hernquist",
                dh.mean_azimuthal_velocity(r),
                dh.circular_velocity(r),
            ),
            (
                "NFW",
                dn.mean_azimuthal_velocity(r),
                dn.circular_velocity(r),
            ),
        ] {
            assert!(
                vbar < vc && vbar > 0.8 * vc,
                "{name}: edge streaming v̄_φ({r}) = {vbar} vs v_c = {vc}"
            );
        }
    }
    // σ_R → 0 at the centre: σ_R ∝ Σ/κ with κ ∝ R^(−1/2) in the cusp ⇒ σ_R ∝ √R.
    let (a, b) = (dh.radial_dispersion(1e-6), dh.radial_dispersion(4e-6));
    assert!(
        (b / a - 2.0).abs() < 0.02,
        "σ_R should scale as √R in the cusp: ratio {}",
        b / a
    );
}

/// Independent asymmetric-drift bracket (Binney & Tremaine eq. 4.228, midplane,
/// aligned ellipsoid) built ONLY from the independent closed forms:
/// `κ²/(4Ω²) − 1 − d ln(ν σ_R²)/d ln R`, with ν ∝ Σ (constant scale height),
/// σ_R² ∝ (Σ/κ)² ⇒ d ln(νσ_R²)/d ln R = 3·d lnΣ/d lnR − 2·d lnκ/d lnR, the exact
/// exponential slope −R/Rd, and d lnκ/d lnR by central difference of the
/// definitional κ.
fn drift_bracket_indep(v_c: &dyn Fn(f64) -> f64, rd: f64, r: f64) -> f64 {
    let kappa = kappa_definitional(v_c, r);
    let omega = v_c(r) / r;
    let ratio2 = kappa * kappa / (4.0 * omega * omega);
    let h = 1e-4_f64;
    let dln_kappa = (kappa_definitional(v_c, r * h.exp()).ln()
        - kappa_definitional(v_c, r * (-h).exp()).ln())
        / (2.0 * h);
    ratio2 - 1.0 - (3.0 * (-r / rd) - 2.0 * dln_kappa)
}

#[test]
fn mean_streaming_matches_the_jeans_asymmetric_drift_oracle_in_a_cusp() {
    // v̄_φ² = v_c² − σ_R²·bracket, every factor from an independent closed form.
    // Radii span the inner cusp (where the bracket is NEGATIVE, see below) through
    // the disk body.
    let d = hernquist_warm(1.5);
    let v_c = |rr: f64| v_c_hernquist(&d, rr);
    for &r in &[0.05_f64, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.6] {
        let vc = v_c(r);
        let sigma = sigma_indep(0.1, 0.5, 2.0, r);
        let sigma_r = 1.5 * TOOMRE_FACTOR * d.g * sigma / kappa_definitional(&v_c, r);
        let want2 = vc * vc - sigma_r * sigma_r * drift_bracket_indep(&v_c, 0.5, r);
        let want = want2.max(0.0).sqrt();
        let got = d.mean_azimuthal_velocity(r);
        assert!(
            (got - want).abs() < 1e-3 * vc,
            "R={r}: v̄_φ = {got} vs Jeans oracle {want} (v_c = {vc})"
        );
    }
}

#[test]
fn constant_q_in_a_cusp_over_rotates_inside_0p4_scale_lengths() {
    // A pinned MODELLING CAVEAT, not a bug (recorded in docs/HURDLES.md): the
    // constant-Q prescription σ_R = Q·3.36·GΣ/κ vanishes as √R at a cusp centre
    // (κ ∝ R^(−1/2)), so the "pressure" ν σ_R² RISES outward there. Its gradient
    // then pushes inward, and the Jeans equation balances it with FASTER-than-
    // circular streaming: the drift bracket is 3R/Rd − 1.25 in the pure-cusp limit
    // (negative inside 0.42 Rd); with the disk's own mass and the finite κ slope
    // the measured crossover for this fiducial sits at R ≈ 0.33 = 0.66 Rd. The
    // effect is small — |v̄_φ − v_c| peaks at ~9% of σ_R — but it is real and
    // pinned here so a future σ_R floor (the named refinement; real cusped
    // galaxies carry a hot bulge instead) changes it knowingly.
    let d = hernquist_warm(1.5);
    assert!(
        d.mean_azimuthal_velocity(0.05) > d.circular_velocity(0.05),
        "inner cusp should over-rotate under constant Q"
    );
    assert!(
        d.mean_azimuthal_velocity(0.5) < d.circular_velocity(0.5),
        "disk body should lag v_c"
    );
    // The measured crossover: 0.33 for this fiducial; bracket it.
    let lag = |r: f64| d.circular_velocity(r) - d.mean_azimuthal_velocity(r);
    assert!(
        lag(0.25) < 0.0 && lag(0.4) > 0.0,
        "crossover not in (0.25, 0.4)"
    );
    // And the over-rotation is a small fraction of the dispersion, never a
    // runaway: measured peak ≈ 0.09 σ_R at R ≈ 0.05.
    for &r in &[0.02_f64, 0.05, 0.1, 0.15, 0.25] {
        assert!(
            (d.mean_azimuthal_velocity(r) - d.circular_velocity(r)).abs()
                <= 0.2 * d.radial_dispersion(r),
            "R={r}: over-rotation exceeds 0.2 σ_R"
        );
    }
}

// ============================================================================
// 2. statistical validation of a realization (Hernquist)
// ============================================================================

const N_HALO: usize = 3000;
const N_DISK: usize = 6000;
const SEED: u64 = 0xC0FFEE;

/// (R, v_φ, v_R, v_z) in the cylindrical basis.
fn cylindrical(p: DVec3, v: DVec3) -> (f64, f64, f64, f64) {
    let r = (p.x * p.x + p.y * p.y).sqrt();
    let v_phi = (p.x * v.y - p.y * v.x) / r;
    let v_r = (p.x * v.x + p.y * v.y) / r;
    (r, v_phi, v_r, v.z)
}

fn disk_indices(s: &State) -> Vec<usize> {
    (0..s.len())
        .filter(|&i| s.progenitor[i] == Progenitor(1))
        .collect()
}

#[test]
fn warm_cuspy_realization_recovers_input_q_per_radius() {
    let q = 1.4;
    let d = hernquist_warm(q);
    let s = d.sample(N_HALO, N_DISK, SEED);
    let idx = disk_indices(&s);
    let edges = [0.2_f64, 0.4, 0.6, 0.8, 1.0, 1.2];
    for w in edges.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        let (mut s_vr, mut s_vr2, mut s_r, mut n) = (0.0, 0.0, 0.0, 0usize);
        for &i in &idx {
            let (r, _, v_r, _) = cylindrical(s.pos[i], s.vel[i]);
            if r >= lo && r < hi {
                s_vr += v_r;
                s_vr2 += v_r * v_r;
                s_r += r;
                n += 1;
            }
        }
        assert!(n > 100, "bin [{lo},{hi}) underpopulated: {n}");
        let mean = s_vr / n as f64;
        let sigma_r_meas = (s_vr2 / n as f64 - mean * mean).max(0.0).sqrt();
        let mean_r = s_r / n as f64;
        let q_meas = sigma_r_meas * kappa_definitional(&|rr| v_c_hernquist(&d, rr), mean_r)
            / (TOOMRE_FACTOR * d.g * sigma_indep(0.1, 0.5, 2.0, mean_r));
        assert!(
            (q_meas - q).abs() < 0.15 * q,
            "bin [{lo},{hi}): measured Q={q_meas} vs input {q}"
        );
    }
}

#[test]
fn warm_cuspy_realization_mean_vphi_lags_v_c() {
    let d = hernquist_warm(1.5);
    let s = d.sample(N_HALO, N_DISK, SEED);
    let idx = disk_indices(&s);
    let edges = [0.4_f64, 0.7, 1.0, 1.3];
    for w in edges.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        let (mut s_vphi, mut s_r, mut n) = (0.0, 0.0, 0usize);
        for &i in &idx {
            let (r, v_phi, _, _) = cylindrical(s.pos[i], s.vel[i]);
            if r >= lo && r < hi {
                s_vphi += v_phi;
                s_r += r;
                n += 1;
            }
        }
        assert!(n > 80, "bin [{lo},{hi}) underpopulated: {n}");
        let mean_vphi = s_vphi / n as f64;
        let mean_r = s_r / n as f64;
        let vc = v_c_hernquist(&d, mean_r);
        let vbar = d.mean_azimuthal_velocity(mean_r);
        // The sample mean rides the drifting v̄_φ, not v_c — and lags v_c.
        assert!(
            mean_vphi < vc,
            "bin [{lo},{hi}): ⟨v_φ⟩={mean_vphi} ≥ v_c={vc}"
        );
        assert!(
            (mean_vphi - vbar).abs() < 0.05 * vc,
            "bin [{lo},{hi}): ⟨v_φ⟩={mean_vphi} vs v̄_φ={vbar} (v_c={vc})"
        );
    }
}

#[test]
fn warm_cuspy_positions_match_cold_and_stay_zero_com() {
    // Warmth perturbs only velocities (the separate velocity PRNG stream), in a
    // cusp exactly as in a core; and the galaxy is still delivered zero-COM /
    // zero-momentum.
    let cold = ExponentialDisk::new(0.1, 0.5, 0.05, 2.0, Hernquist::new(1.0, 1.0, 1.0));
    let warm = cold.with_toomre_q(1.5);
    let sc = cold.sample(500, 800, SEED);
    let sw = warm.sample(500, 800, SEED);
    // The whole-galaxy recentre shifts every position by the (tiny) velocity-
    // independent COM, so positions agree to roundoff, not bit-for-bit.
    for i in 0..sc.len() {
        assert!(
            (sc.pos[i] - sw.pos[i]).length() < 1e-12,
            "position {i} moved with warmth"
        );
    }
    assert!(
        (0..sw.len()).any(|i| (sc.vel[i] - sw.vel[i]).length() > 1e-6),
        "warm velocities identical to cold"
    );
    let (mut mom, mut com, mut mtot) = (DVec3::ZERO, DVec3::ZERO, 0.0);
    for i in 0..sw.len() {
        mom += sw.vel[i] * sw.mass[i];
        com += sw.pos[i] * sw.mass[i];
        mtot += sw.mass[i];
    }
    assert!(mom.length() < 1e-9 * mtot, "net momentum {mom:?}");
    assert!((com / mtot).length() < 1e-9, "COM {:?}", com / mtot);
}
