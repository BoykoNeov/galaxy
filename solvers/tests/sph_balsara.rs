//! Balsara (1995) shear switch gates. Expectations are hand-derived from the
//! switch's definition and from exact properties of linear velocity fields on a
//! lattice, never read back from the functions under test.
//!
//! Why it matters here: the S3 subject of `docs/plans/unfurling-argent-arms.md`
//! is gas in a differentially-rotating disk. Plain Monaghan viscosity reads shear
//! as approach (half of every particle's neighbours approach it in a shear flow)
//! and drives a spurious inward angular-momentum transport plus artificial
//! heating. The switch must (a) leave a pure compression at full viscosity,
//! (b) kill the viscosity in pure shear / rigid rotation, (c) keep the pairwise
//! force antisymmetric and central so momentum gates stay at roundoff, and
//! (d) be bit-identical OFF (the default).

use galaxy_core::{DVec3, ForceSolver, Species, State};
use galaxy_solvers::sph::{
    balsara_factors, hydro_accel_and_dudt, hydro_accel_and_dudt_active,
    hydro_accel_and_dudt_serial, hydro_accelerations, velocity_curl, velocity_divergence,
    DensityConfig, GravitySph, HydroParams,
};
use proptest::prelude::*;

/// Cubic lattice, spacing `s`, `nx³` points.
fn lattice(nx: usize, s: f64) -> Vec<DVec3> {
    let mut pos = Vec::with_capacity(nx * nx * nx);
    for x in 0..nx {
        for y in 0..nx {
            for z in 0..nx {
                pos.push(DVec3::new(x as f64, y as f64, z as f64) * s);
            }
        }
    }
    pos
}

/// Interior indices: at least `margin` from every face (kernel support fully
/// inside the lattice, so the gather sees the full stencil).
fn interior(pos: &[DVec3], nx: usize, s: f64, margin: f64) -> Vec<usize> {
    let hi = (nx - 1) as f64 * s;
    (0..pos.len())
        .filter(|&i| {
            let p = pos[i];
            [p.x, p.y, p.z]
                .iter()
                .all(|&c| c >= margin && c <= hi - margin)
        })
        .collect()
}

/// Uniform-lattice SPH inputs: unit mass, ρ = m/s³ (the M7a lattice value),
/// h = 1.25 s (its quadrature point).
fn lattice_fields(n: usize, s: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    (vec![1.0; n], vec![1.0 / (s * s * s); n], vec![1.25 * s; n])
}

fn centroid(pos: &[DVec3]) -> DVec3 {
    pos.iter().copied().fold(DVec3::ZERO, |a, b| a + b) / pos.len() as f64
}

const NX: usize = 9;
const S: f64 = 1.0;

// ---------- curl estimator ----------

#[test]
fn curl_of_rigid_rotation_is_twice_omega() {
    // v = Ω ẑ × x ⇒ ∇×v = 2Ω ẑ exactly; the lattice gather recovers it to kernel
    // quadrature accuracy on interior particles (sign included — this pins the
    // orientation convention of the estimator).
    let pos = lattice(NX, S);
    let omega = 0.4;
    let vel: Vec<DVec3> = pos.iter().map(|&p| DVec3::Z.cross(p) * omega).collect();
    let (m, rho, h) = lattice_fields(pos.len(), S);
    let curl = velocity_curl(&pos, &vel, &m, &rho, &h);
    for &i in &interior(&pos, NX, S, 2.5 * S) {
        let want = DVec3::Z * (2.0 * omega);
        assert!(
            (curl[i] - want).length() < 0.05 * want.length(),
            "particle {i}: curl {:?} vs 2Ω ẑ = {want:?}",
            curl[i]
        );
    }
}

#[test]
fn curl_of_a_radial_flow_is_exactly_zero() {
    // v = −k (x − c): every pair term is m_j ∇W_ij × (v_j − v_i) with ∇W_ij ∥ r_ij
    // ∥ (v_j − v_i), so each cross product is EXACTLY zero — no tolerance.
    let pos = lattice(6, S);
    let c = centroid(&pos);
    let vel: Vec<DVec3> = pos.iter().map(|&p| (p - c) * (-0.3)).collect();
    let (m, rho, h) = lattice_fields(pos.len(), S);
    let curl = velocity_curl(&pos, &vel, &m, &rho, &h);
    assert!(
        curl.iter().all(|c| c.length() < 1e-14),
        "radial flow has nonzero curl"
    );
}

#[test]
fn divergence_and_curl_share_the_gather_convention() {
    // Planar shear v = (k y, 0, 0): ∇·v = 0 exactly (per-pair: (v_j−v_i)·∇W has
    // both signs symmetrically — the lattice sum cancels to roundoff) and
    // ∇×v = −k ẑ. The lattice recovers both on interior particles.
    let pos = lattice(NX, S);
    let k = 0.5;
    let vel: Vec<DVec3> = pos.iter().map(|&p| DVec3::new(k * p.y, 0.0, 0.0)).collect();
    let (m, rho, h) = lattice_fields(pos.len(), S);
    let div = velocity_divergence(&pos, &vel, &m, &rho, &h);
    let curl = velocity_curl(&pos, &vel, &m, &rho, &h);
    for &i in &interior(&pos, NX, S, 2.5 * S) {
        assert!(div[i].abs() < 1e-12 * k, "shear ∇·v = {}", div[i]);
        let want = DVec3::Z * (-k);
        assert!(
            (curl[i] - want).length() < 0.05 * k,
            "shear curl {:?} vs {want:?}",
            curl[i]
        );
    }
}

// ---------- the factor ----------

#[test]
fn factor_is_one_for_pure_compression() {
    let pos = lattice(NX, S);
    let c = centroid(&pos);
    let vel: Vec<DVec3> = pos.iter().map(|&p| (p - c) * (-0.3)).collect();
    let (m, rho, h) = lattice_fields(pos.len(), S);
    let cs = vec![1.0; pos.len()];
    let f = balsara_factors(&pos, &vel, &m, &rho, &h, &cs);
    for &i in &interior(&pos, NX, S, 2.5 * S) {
        // |∇·v| = 0.9, curl = 0, floor = 1e-4·1/1.25 ⇒ f = 0.9/(0.9 + 8e-5) ≈ 0.99991.
        assert!(f[i] > 0.999, "compression f = {}", f[i]);
        assert!(f[i] <= 1.0);
    }
}

#[test]
fn factor_vanishes_for_rigid_rotation_and_planar_shear() {
    let pos = lattice(NX, S);
    let (m, rho, h) = lattice_fields(pos.len(), S);
    let cs = vec![1.0; pos.len()];
    let rot: Vec<DVec3> = pos.iter().map(|&p| DVec3::Z.cross(p) * 0.4).collect();
    let shear: Vec<DVec3> = pos
        .iter()
        .map(|&p| DVec3::new(0.5 * p.y, 0.0, 0.0))
        .collect();
    for (name, vel) in [("rotation", rot), ("shear", shear)] {
        let f = balsara_factors(&pos, &vel, &m, &rho, &h, &cs);
        for &i in &interior(&pos, NX, S, 2.5 * S) {
            assert!(f[i] < 0.02, "{name}: f = {} should vanish", f[i]);
            assert!(f[i] >= 0.0);
        }
    }
}

#[test]
fn factor_is_bounded_in_the_unit_interval_and_floored_when_static() {
    // Random cloud: f ∈ [0, 1] everywhere. A static cloud (no gradients at all)
    // gives 0/floor = exactly 0 — the floor keeps it finite, not NaN.
    let pos = lattice(6, S);
    let vel: Vec<DVec3> = (0..pos.len())
        .map(|i| {
            let t = i as f64;
            DVec3::new((t * 0.7).sin(), (t * 1.3).cos(), (t * 0.4).sin()) * 0.3
        })
        .collect();
    let (m, rho, h) = lattice_fields(pos.len(), S);
    let cs = vec![0.8; pos.len()];
    let f = balsara_factors(&pos, &vel, &m, &rho, &h, &cs);
    assert!(
        f.iter().all(|&x| (0.0..=1.0).contains(&x)),
        "f out of [0,1]"
    );
    let f0 = balsara_factors(&pos, &vec![DVec3::ZERO; pos.len()], &m, &rho, &h, &cs);
    assert!(
        f0.iter().all(|&x| x == 0.0),
        "static cloud should give f = 0 exactly"
    );
    assert!(balsara_factors(&[], &[], &[], &[], &[], &[]).is_empty());
}

// ---------- the switch in the force ----------

/// `(pos, vel, mass, rho, h, u)` hydro inputs.
type HydroInputs = (
    Vec<DVec3>,
    Vec<DVec3>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
);

/// Shear-flow lattice state with CURVATURE, v = (k y², 0, 0): divergence-free
/// (f → 0), and — unlike a linear shear, whose viscous force cancels exactly on a
/// symmetric stencil because ∇²v = 0 — carrying a real net viscous force
/// (∇²v = 2k) on every interior particle.
fn shear_inputs() -> HydroInputs {
    let pos = lattice(NX, S);
    let vel: Vec<DVec3> = pos
        .iter()
        .map(|&p| DVec3::new(0.1 * p.y * p.y, 0.0, 0.0))
        .collect();
    let (m, rho, h) = lattice_fields(pos.len(), S);
    let u = vec![0.0; pos.len()];
    (pos, vel, m, rho, h, u)
}

fn params(balsara: bool, alpha: f64, beta: f64) -> HydroParams {
    HydroParams {
        alpha,
        beta,
        balsara,
        ..HydroParams::default()
    }
}

#[test]
fn off_is_the_default_and_is_bit_identical_to_the_pre_switch_force() {
    assert!(!HydroParams::default().balsara);
    let (pos, vel, m, rho, h, u) = shear_inputs();
    let a_default = hydro_accelerations(&pos, &vel, &m, &rho, &h, &u, &HydroParams::default());
    let a_off = hydro_accelerations(&pos, &vel, &m, &rho, &h, &u, &params(false, 1.0, 2.0));
    assert_eq!(a_default, a_off);
}

#[test]
fn switch_suppresses_the_viscous_force_in_planar_shear() {
    // Shear ⇒ f ≈ 0 ⇒ the switched force must sit within a few % of the INVISCID
    // force, where the plain force is far from it (the viscous stress is O(1) of
    // the pressure term here).
    let (pos, vel, m, rho, h, u) = shear_inputs();
    let a_off = hydro_accelerations(&pos, &vel, &m, &rho, &h, &u, &params(false, 1.0, 2.0));
    let a_on = hydro_accelerations(&pos, &vel, &m, &rho, &h, &u, &params(true, 1.0, 2.0));
    let a_inv = hydro_accelerations(&pos, &vel, &m, &rho, &h, &u, &params(false, 0.0, 0.0));
    let mut visc_off = 0.0;
    let mut visc_on = 0.0;
    for &i in &interior(&pos, NX, S, 2.5 * S) {
        visc_off += (a_off[i] - a_inv[i]).length();
        visc_on += (a_on[i] - a_inv[i]).length();
    }
    assert!(
        visc_off > 1e-3,
        "plain viscosity should act in shear: {visc_off}"
    );
    assert!(
        visc_on < 0.03 * visc_off,
        "switch left {visc_on} of {visc_off} viscous force in pure shear"
    );
}

#[test]
fn switch_keeps_the_full_viscosity_in_a_pure_compression() {
    // A UNIFORM compression has no net viscous force on a symmetric stencil
    // (∇²v = 0) — the viscosity shows up as heating, Σ_j ½Π_ij (v_ij·∇W̄) > 0.
    // With f ≈ 0.9999 on both ends of every pair, the switched heating must match
    // the plain heating to 0.1%.
    let pos = lattice(NX, S);
    let c = centroid(&pos);
    let vel: Vec<DVec3> = pos.iter().map(|&p| (p - c) * (-0.3)).collect();
    let (m, rho, h) = lattice_fields(pos.len(), S);
    let u = vec![0.0; pos.len()];
    let (_, du_off) = hydro_accel_and_dudt(&pos, &vel, &m, &rho, &h, &u, &params(false, 1.0, 2.0));
    let (_, du_on) = hydro_accel_and_dudt(&pos, &vel, &m, &rho, &h, &u, &params(true, 1.0, 2.0));
    let (_, du_inv) = hydro_accel_and_dudt(&pos, &vel, &m, &rho, &h, &u, &params(false, 0.0, 0.0));
    for &i in &interior(&pos, NX, S, 2.5 * S) {
        let heat_off = du_off[i] - du_inv[i];
        let heat_on = du_on[i] - du_inv[i];
        assert!(heat_off > 1e-6, "no viscous heating in a compression?");
        assert!(
            (heat_on - heat_off).abs() < 1e-3 * heat_off,
            "particle {i}: switched heating {heat_on} vs plain {heat_off}"
        );
    }
}

#[test]
fn viscous_heating_is_suppressed_with_the_force() {
    // The ½Π_ij term in du/dt rides the same scaled Π, so shear heating vanishes
    // with the shear force (energy conservation would otherwise be broken).
    let (pos, vel, m, rho, h, u) = shear_inputs();
    let (_, du_off) = hydro_accel_and_dudt(&pos, &vel, &m, &rho, &h, &u, &params(false, 1.0, 2.0));
    let (_, du_on) = hydro_accel_and_dudt(&pos, &vel, &m, &rho, &h, &u, &params(true, 1.0, 2.0));
    let idx = interior(&pos, NX, S, 2.5 * S);
    let heat_off: f64 = idx.iter().map(|&i| du_off[i]).sum();
    let heat_on: f64 = idx.iter().map(|&i| du_on[i]).sum();
    assert!(heat_off > 0.0, "shear must heat under plain viscosity");
    assert!(
        heat_on < 0.03 * heat_off,
        "switch left heating {heat_on} of {heat_off}"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(30))]
    /// The symmetric ½(f_i+f_j) keeps the pair force antisymmetric AND central:
    /// linear + angular momentum to roundoff with the switch on.
    #[test]
    fn momentum_conserved_to_roundoff_with_switch_on(seed in 1u64..5000) {
        let n = 60usize;
        let mut lcg = seed | 1;
        let mut nf = || { lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((lcg >> 11) as f64)/((1u64<<53) as f64) };
        let pos: Vec<DVec3> = (0..n).map(|_| DVec3::new(nf()-0.5, nf()-0.5, nf()-0.5) * 6.0).collect();
        let vel: Vec<DVec3> = (0..n).map(|_| DVec3::new(nf()-0.5, nf()-0.5, nf()-0.5) * 2.0).collect();
        let mass: Vec<f64> = (0..n).map(|_| 0.5 + nf()).collect();
        let rho: Vec<f64> = (0..n).map(|_| 0.5 + nf()).collect();
        let h: Vec<f64> = (0..n).map(|_| 0.8 + 0.6 * nf()).collect();
        let u = vec![0.0; n];
        let acc = hydro_accelerations(&pos, &vel, &mass, &rho, &h, &u, &params(true, 1.0, 2.0));
        let (mut p, mut l, mut fs, mut ls) = (DVec3::ZERO, DVec3::ZERO, 0.0, 0.0);
        for i in 0..n {
            let f = acc[i] * mass[i];
            p += f; fs += f.length();
            let tau = pos[i].cross(f);
            l += tau; ls += tau.length();
        }
        prop_assert!(p.length() < 1e-9 * fs, "linear momentum residual {} vs {fs}", p.length());
        prop_assert!(l.length() < 1e-9 * ls, "angular momentum residual {} vs {ls}", l.length());
    }
}

#[test]
fn parallel_serial_and_active_paths_agree_bit_for_bit_with_switch_on() {
    let (pos, vel, m, rho, h, u) = shear_inputs();
    let p = params(true, 1.0, 2.0);
    let (a_par, du_par) = hydro_accel_and_dudt(&pos, &vel, &m, &rho, &h, &u, &p);
    let (a_ser, du_ser) = hydro_accel_and_dudt_serial(&pos, &vel, &m, &rho, &h, &u, &p);
    assert_eq!(a_par, a_ser);
    assert_eq!(du_par, du_ser);
    let all: Vec<usize> = (0..pos.len()).collect();
    let act = hydro_accel_and_dudt_active(&pos, &vel, &m, &rho, &h, &u, &p, &all);
    for i in 0..pos.len() {
        assert_eq!(act[i].0, a_par[i]);
        assert_eq!(act[i].1, du_par[i]);
    }
}

#[test]
fn gravity_sph_carries_the_switch_through_its_own_density_solve() {
    // The composite recomputes ρ/h itself; with the switch on, a shearing gas
    // lattice must feel (nearly) the inviscid force, exactly as the bare path does.
    let pos = lattice(NX, S);
    let vel: Vec<DVec3> = pos
        .iter()
        .map(|&p| DVec3::new(0.1 * p.y * p.y, 0.0, 0.0))
        .collect();
    let n = pos.len();
    let mut state = State::from_phase_space(pos.clone(), vel, vec![1.0; n]);
    state.kind = vec![Species::Gas; n];
    let run = |p: HydroParams| {
        let mut s: GravitySph<galaxy_solvers::DirectSum> =
            GravitySph::hydro_only(p, DensityConfig::default());
        let mut acc = vec![DVec3::ZERO; n];
        s.accelerations(&state, &mut acc);
        acc
    };
    let a_off = run(params(false, 1.0, 2.0));
    let a_on = run(params(true, 1.0, 2.0));
    let a_inv = run(params(false, 0.0, 0.0));
    let (mut v_off, mut v_on) = (0.0, 0.0);
    for &i in &interior(&pos, NX, S, 2.5 * S) {
        v_off += (a_off[i] - a_inv[i]).length();
        v_on += (a_on[i] - a_inv[i]).length();
    }
    assert!(v_off > 1e-3);
    assert!(v_on < 0.05 * v_off, "composite left {v_on} of {v_off}");
}
