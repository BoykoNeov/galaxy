//! Gates for S0b's additions to the `isolated-disk` runner
//! (`docs/plans/unfurling-argent-arms.md`, "S0b — the denser-centre lever"):
//! the `--halo` profile choice, and the cusp-resolution probe behind `--balance`.
//!
//! The probe is what licenses every arm number the S0b run produces. A live cusp
//! sampled too coarsely pulls several-fold too weakly near the centre, the disk
//! over-rotates and flies apart, and `arm-strength` would happily measure the wreck
//! (memory `cuspy-live-halo-disk-needs-resolved-cusp`). So both halves of the probe
//! are pinned against hand-written fields, never against their own output:
//!
//! * `radial_force_ratio` reads an exact point-mass field as exactly 1, a
//!   half-strength field as exactly ½, and ignores tangential pull.
//! * `halo_only_accelerations` gives a disk particle exactly the softened pull of
//!   the halo mass and nothing from the other disk particles.

use galaxy_core::{DVec3, Progenitor, State};
use galaxy_xtask::isolated_disk::{
    halo_only_accelerations, radial_force_ratio, spheroid_accelerations, HaloProfile,
};
use galaxy_xtask::G;

// --- HaloProfile --------------------------------------------------------------

#[test]
fn halo_profile_parses_both_profiles() {
    assert_eq!("plummer".parse::<HaloProfile>(), Ok(HaloProfile::Plummer));
    assert_eq!(
        "hernquist".parse::<HaloProfile>(),
        Ok(HaloProfile::Hernquist)
    );
}

#[test]
fn halo_profile_rejects_unknown_names_and_lists_the_valid_ones() {
    // NFW is a real profile in `galaxy-ic`, but the runner does not offer it: an
    // unknown name must fail loud, not fall back to the baseline Plummer halo (which
    // would silently re-run the control and report it as the experiment).
    for bad in ["nfw", "Hernquist ", "", "plumer"] {
        let err = bad.parse::<HaloProfile>().expect_err(bad);
        assert!(
            err.contains("plummer") && err.contains("hernquist"),
            "error for {bad:?} should name the valid profiles, got {err:?}"
        );
    }
}

// --- radial_force_ratio -------------------------------------------------------

const GM: f64 = 3.0;

/// Targets spread through 3D (not just the plane — the ratio is spherical), at
/// radii covering every bin of a 4-bin, r_max = 2 grid.
fn targets() -> Vec<DVec3> {
    let mut v = Vec::new();
    for k in 0..40 {
        let r = 0.05 + 1.9 * (k as f64) / 40.0;
        let th = 0.3 + 0.7 * k as f64;
        let ph = 1.1 * k as f64;
        v.push(DVec3::new(
            r * th.sin() * ph.cos(),
            r * th.sin() * ph.sin(),
            r * th.cos(),
        ));
    }
    v
}

/// Exact unsoftened point-mass field −GM x / |x|³.
fn point_mass(x: DVec3) -> DVec3 {
    -x * (GM / x.length().powi(3))
}

#[test]
fn ratio_is_one_in_an_exact_point_mass_field() {
    let pos = targets();
    let acc: Vec<DVec3> = pos.iter().map(|&x| point_mass(x)).collect();
    let bins = radial_force_ratio(&pos, &acc, |_| GM, 4, 2.0);
    assert_eq!(bins.len(), 4);
    assert_eq!(bins.iter().map(|b| b.count).sum::<usize>(), pos.len());
    for (i, b) in bins.iter().enumerate() {
        assert!(
            (b.r - (i as f64 + 0.5) * 0.5).abs() < 1e-12,
            "bin centre {b:?}"
        );
        assert!(b.count > 0, "fixture should fill every bin: {b:?}");
        assert!((b.ratio - 1.0).abs() < 1e-12, "bin {i}: {b:?}");
    }
}

#[test]
fn ratio_reads_a_half_strength_field_as_one_half() {
    let pos = targets();
    let acc: Vec<DVec3> = pos.iter().map(|&x| 0.5 * point_mass(x)).collect();
    for b in radial_force_ratio(&pos, &acc, |_| GM, 4, 2.0) {
        assert!((b.ratio - 0.5).abs() < 1e-12, "{b:?}");
    }
}

#[test]
fn ratio_uses_the_enclosed_mass_at_each_radius() {
    // A uniform-density sphere: G M(<r) = GM r³, so the field is −GM x (linear).
    // Feeding the same field with the right M(<r) must read 1 everywhere; this is
    // what distinguishes "divides by M(<r)/r²" from "divides by a constant".
    let pos = targets();
    let acc: Vec<DVec3> = pos.iter().map(|&x| -GM * x).collect();
    for b in radial_force_ratio(&pos, &acc, |r| GM * r.powi(3), 4, 2.0) {
        assert!((b.ratio - 1.0).abs() < 1e-12, "{b:?}");
    }
}

#[test]
fn ratio_ignores_tangential_acceleration() {
    let pos = targets();
    let acc: Vec<DVec3> = pos
        .iter()
        .map(|&x| {
            // Any vector perpendicular to x, as large as the radial pull itself.
            let t = x.cross(DVec3::new(0.3, -0.7, 0.2)).normalize() * point_mass(x).length();
            point_mass(x) + t
        })
        .collect();
    for b in radial_force_ratio(&pos, &acc, |_| GM, 4, 2.0) {
        assert!((b.ratio - 1.0).abs() < 1e-12, "{b:?}");
    }
}

#[test]
fn ratio_leaves_empty_bins_nan_and_skips_targets_outside_r_max() {
    let pos = vec![DVec3::new(0.1, 0.0, 0.0), DVec3::new(5.0, 0.0, 0.0)];
    let acc: Vec<DVec3> = pos.iter().map(|&x| point_mass(x)).collect();
    let bins = radial_force_ratio(&pos, &acc, |_| GM, 4, 2.0);
    assert_eq!(bins[0].count, 1);
    assert!((bins[0].ratio - 1.0).abs() < 1e-12);
    for b in &bins[1..] {
        assert_eq!(b.count, 0, "{b:?}");
        assert!(b.ratio.is_nan(), "{b:?}");
    }
}

// --- halo_only_accelerations --------------------------------------------------

#[test]
fn halo_only_pull_is_the_softened_pull_of_the_halo_mass_alone() {
    // One heavy halo particle at the origin and three massive DISK particles. With
    // the disk masses counted, each disk particle would also feel the other two; the
    // probe must give exactly the halo's softened pull and nothing else.
    let eps = 0.05;
    let m_halo = 2.0;
    let pos = vec![
        DVec3::ZERO,
        DVec3::new(1.0, 0.0, 0.0),
        DVec3::new(0.0, 1.2, 0.0),
        DVec3::new(0.9, 0.1, -0.4),
    ];
    let mut state = State::from_phase_space(
        pos.clone(),
        vec![DVec3::ZERO; 4],
        vec![m_halo, 0.5, 0.5, 0.5],
    );
    state.progenitor = vec![Progenitor(0), Progenitor(1), Progenitor(1), Progenitor(1)];
    let before = state.clone();

    let acc = halo_only_accelerations(&state, eps);
    assert_eq!(acc.len(), 4);
    assert_eq!(state, before, "the probe must not modify the state");
    for i in 1..4 {
        let x = pos[i];
        let want = -x * (G * m_halo / (x.length_squared() + eps * eps).powf(1.5));
        assert!(
            (acc[i] - want).length() <= 1e-12 * want.length(),
            "disk particle {i}: got {:?}, want {want:?}",
            acc[i]
        );
    }
    // The halo particle itself feels nothing: the only other mass is massless.
    assert!(acc[0].length() < 1e-14, "halo self-pull {:?}", acc[0]);
}

#[test]
fn spheroid_pull_counts_the_halo_and_the_bulge_but_not_the_disk() {
    // S0c: the centre-resolution probe must see the BULGE's cusp too. A halo particle
    // (tag 0) and a bulge particle (tag 2) are massive; the disk particles (tag 1)
    // are massless targets. Each disk particle must feel exactly the two softened
    // point masses, and nothing from the other disk particles.
    let eps = 0.05;
    let (m_halo, m_bulge) = (2.0, 0.7);
    // Far from the halo particle: Barnes-Hut lumps nearby masses into one monopole
    // (its normal approximation), so the two sources must sit where every cell
    // holding both is opened; cells holding one massive particle plus massless disk
    // particles have their COM exactly on it, so the expectation stays exact.
    let x_bulge = DVec3::new(0.0, 0.0, -3.0);
    let pos = vec![
        DVec3::ZERO,
        DVec3::new(1.0, 0.0, 0.0),
        DVec3::new(0.0, 1.2, 0.0),
        x_bulge,
        DVec3::new(0.9, 0.1, -0.4),
    ];
    let mut state = State::from_phase_space(
        pos.clone(),
        vec![DVec3::ZERO; 5],
        vec![m_halo, 0.5, 0.5, m_bulge, 0.5],
    );
    state.progenitor = vec![
        Progenitor(0),
        Progenitor(1),
        Progenitor(1),
        Progenitor(2),
        Progenitor(1),
    ];
    let before = state.clone();

    let acc = spheroid_accelerations(&state, eps);
    assert_eq!(acc.len(), 5);
    assert_eq!(state, before, "the probe must not modify the state");
    let pull = |x: DVec3, src: DVec3, m: f64| {
        let d = src - x;
        d * (G * m / (d.length_squared() + eps * eps).powf(1.5))
    };
    for i in [1, 2, 4] {
        let want = pull(pos[i], DVec3::ZERO, m_halo) + pull(pos[i], x_bulge, m_bulge);
        assert!(
            (acc[i] - want).length() <= 1e-12 * want.length(),
            "disk particle {i}: got {:?}, want {want:?}",
            acc[i]
        );
    }
    // The bulge particle feels the halo only (no self-pull, disk massless).
    let want = pull(x_bulge, DVec3::ZERO, m_halo);
    assert!((acc[3] - want).length() <= 1e-12 * want.length());
}
