//! `ExternalField<S, P>` — the `ForceSolver` decorator that adds a rigid analytic
//! external potential to a wrapped solver, or runs test particles in it alone.
//!
//! Gates, with expectations derived independently of the decorator:
//!   - composition is exact: `acc = inner_acc + field.acceleration(x)` bit-for-bit
//!     (one `+` of the same two values), potential energy = inner + Σ mᵢ Φ(xᵢ);
//!   - test-particle mode drops self-gravity entirely;
//!   - a point-mass field reproduces Kepler: bounded energy oscillation (leapfrog),
//!     angular momentum to roundoff, (a, e) preserved, small precession — the M0
//!     two-body gate moved onto a rigid centre;
//!   - a uniform field changes total momentum by exactly M·g·dt per KDK step (an
//!     external field is SUPPOSED to break momentum conservation, by that amount);
//!   - every non-force trait method forwards to the inner solver (coupled pairs,
//!     SF fields), and the active-subset path matches the full path on the active
//!     rows;
//!   - the two timestep bounds are the MINIMUM of the inner solver's and the
//!     field's own leapfrog stability limit — a rigid field is a restoring force
//!     like any other, so it must be able to constrain the step (including in
//!     test-particle mode, where there is no inner solver to constrain it).

use galaxy_core::{
    diagnostics, DVec3, ExternalPotential, ForceSolver, Integrator, LeapfrogKdk, SfFields, State,
    StaticBackground,
};
use galaxy_solvers::{DirectSum, ExternalField};

const PI: f64 = std::f64::consts::PI;

/// Uniform field: a = g, Φ = −g·x.
struct Uniform(DVec3);
impl ExternalPotential for Uniform {
    fn acceleration(&self, _pos: DVec3) -> DVec3 {
        self.0
    }
    fn potential(&self, pos: DVec3) -> f64 {
        -self.0.dot(pos)
    }
    /// ∂²Φ/∂x∂x ≡ 0: no restoring force in any direction, and a constant
    /// acceleration is integrated EXACTLY by leapfrog at any dt.
    fn max_stable_dt(&self, _pos: DVec3) -> f64 {
        f64::INFINITY
    }
}

/// Point mass GM at the origin (unsoftened).
struct PointMass(f64);
impl ExternalPotential for PointMass {
    fn acceleration(&self, pos: DVec3) -> DVec3 {
        let r2 = pos.length_squared();
        -pos * (self.0 / (r2 * r2.sqrt()))
    }
    fn potential(&self, pos: DVec3) -> f64 {
        -self.0 / pos.length()
    }
    /// Eigenvalues of ∂²Φ/∂x∂x for Φ = −GM/r are (−2GM/r³, GM/r³, GM/r³): the
    /// radial one stretches (no bound), the two tangential ones are the circular
    /// frequency Ω² = GM/r³. So dt ≤ 2/Ω = 2 r^{3/2}/√(GM); the singular centre
    /// admits no stable step at all.
    fn max_stable_dt(&self, pos: DVec3) -> f64 {
        let r = pos.length();
        if r == 0.0 {
            return 0.0;
        }
        2.0 * r * r.sqrt() / self.0.sqrt()
    }
}

/// Isotropic harmonic field: a = −ω²x, Φ = ½ω²|x|². Every tidal eigenvalue is ω²,
/// so its bound is 2/ω EVERYWHERE — a field whose limit is finite, uniform in
/// space, and known by hand, which is what the composition gates need.
struct Harmonic(f64);
impl ExternalPotential for Harmonic {
    fn acceleration(&self, pos: DVec3) -> DVec3 {
        -pos * (self.0 * self.0)
    }
    fn potential(&self, pos: DVec3) -> f64 {
        0.5 * self.0 * self.0 * pos.length_squared()
    }
    fn max_stable_dt(&self, _pos: DVec3) -> f64 {
        2.0 / self.0
    }
}

/// A mock inner solver with distinctive, checkable forwarding behaviour.
struct Mock;
impl ForceSolver for Mock {
    fn accelerations(&mut self, state: &State, acc: &mut [DVec3]) {
        for (i, a) in acc.iter_mut().enumerate() {
            *a = DVec3::new(i as f64, 0.0, state.pos[i].x);
        }
    }
    fn accelerations_active(&mut self, state: &State, active: &[usize], acc: &mut [DVec3]) {
        // Only the active rows are defined (the trait contract); poison the rest.
        for a in acc.iter_mut() {
            *a = DVec3::splat(f64::NAN);
        }
        for &i in active {
            acc[i] = DVec3::new(i as f64, 0.0, state.pos[i].x);
        }
    }
    fn potential_energy(&self, _state: &State) -> f64 {
        -7.5
    }
    fn max_stable_dt(&self, _state: &State) -> f64 {
        0.123
    }
    fn max_stable_dt_per_particle(&self, state: &State) -> Vec<f64> {
        (0..state.len()).map(|i| (i + 1) as f64 / 10.0).collect()
    }
    fn coupled_pairs(&self, _state: &State) -> Vec<(usize, usize)> {
        vec![(0, 2)]
    }
    fn sf_fields(&self, state: &State) -> SfFields {
        let n = state.len();
        SfFields {
            rho: (0..n).map(|i| i as f64).collect(),
            div_v: vec![-1.0; n],
        }
    }
}

fn three_bodies() -> State {
    State::from_phase_space(
        vec![
            DVec3::new(0.3, -0.2, 0.1),
            DVec3::new(-1.1, 0.4, 0.0),
            DVec3::new(0.7, 0.9, -0.6),
        ],
        vec![
            DVec3::new(0.1, 0.0, 0.0),
            DVec3::ZERO,
            DVec3::new(0.0, -0.2, 0.3),
        ],
        vec![1.0, 2.0, 0.5],
    )
}

#[test]
fn composition_adds_the_field_to_the_inner_forces_exactly() {
    let s = three_bodies();
    let g = DVec3::new(0.0, 0.0, -0.4);
    let mut inner = DirectSum::new(1.0, 0.05);
    let mut want = vec![DVec3::ZERO; 3];
    inner.accelerations(&s, &mut want);
    for (i, w) in want.iter_mut().enumerate() {
        *w += Uniform(g).acceleration(s.pos[i]);
    }
    let mut ext = ExternalField::new(DirectSum::new(1.0, 0.05), Uniform(g));
    let mut got = vec![DVec3::ZERO; 3];
    ext.accelerations(&s, &mut got);
    assert_eq!(got, want, "acc must be inner + field, bit-for-bit");
    // Potential energy: inner + Σ m Φ.
    let u_field: f64 = (0..3).map(|i| s.mass[i] * (-g.dot(s.pos[i]))).sum();
    let want_u = inner.potential_energy(&s) + u_field;
    assert!((ext.potential_energy(&s) - want_u).abs() < 1e-12 * want_u.abs());
}

#[test]
fn test_particle_mode_has_no_self_gravity() {
    let s = three_bodies();
    let gm = 2.0;
    let mut ext: ExternalField<DirectSum, PointMass> = ExternalField::test_particles(PointMass(gm));
    let mut got = vec![DVec3::ZERO; 3];
    ext.accelerations(&s, &mut got);
    for i in 0..3 {
        let r = s.pos[i].length();
        let want = -s.pos[i] * gm / (r * r * r);
        assert!(
            (got[i] - want).length() < 1e-14,
            "particle {i}: {got:?} vs {want:?}"
        );
    }
    let want_u: f64 = (0..3).map(|i| -s.mass[i] * gm / s.pos[i].length()).sum();
    assert!((ext.potential_energy(&s) - want_u).abs() < 1e-12 * want_u.abs());
}

/// Osculating (a, e, eccentricity vector) for a test particle about a fixed GM.
fn elements(r: DVec3, v: DVec3, mu: f64) -> (f64, f64, DVec3) {
    let energy = 0.5 * v.length_squared() - mu / r.length();
    let a = -mu / (2.0 * energy);
    let h = r.cross(v);
    let e_vec = v.cross(h) / mu - r / r.length();
    (a, e_vec.length(), e_vec)
}

#[test]
fn point_mass_field_reproduces_kepler() {
    let mu = 1.0_f64;
    let (a0, e0) = (1.0_f64, 0.6);
    let r_apo = a0 * (1.0 + e0);
    let v_apo = (mu * (1.0 - e0) / (a0 * (1.0 + e0))).sqrt();
    let mut s = State::from_phase_space(
        vec![DVec3::new(r_apo, 0.0, 0.0)],
        vec![DVec3::new(0.0, v_apo, 0.0)],
        vec![0.3],
    );
    let period = 2.0 * PI * (a0.powi(3) / mu).sqrt();
    let mut solver: ExternalField<DirectSum, PointMass> =
        ExternalField::test_particles(PointMass(mu));
    let mut integ = LeapfrogKdk::new();
    let bg = StaticBackground;
    let steps_per_orbit = 8000;
    let dt = period / steps_per_orbit as f64;

    let e_init = diagnostics::total_energy(&s, &solver);
    let l0 = diagnostics::total_angular_momentum(&s);
    let (_, _, evec0) = elements(s.pos[0], s.vel[0], mu);
    let ang0 = evec0.y.atan2(evec0.x);
    let mut max_e = 0.0_f64;
    for _ in 0..5 * steps_per_orbit {
        integ.step(&mut s, &mut solver, &bg, dt);
        let e = diagnostics::total_energy(&s, &solver);
        max_e = max_e.max(((e - e_init) / e_init).abs());
        let l = diagnostics::total_angular_momentum(&s);
        assert!((l - l0).length() < 1e-12 * l0.length(), "L not conserved");
    }
    // Leapfrog: bounded oscillation of O(dt²) relative size, no drift.
    assert!(max_e < 1e-5, "energy error {max_e:e}");
    let (a, e, evec) = elements(s.pos[0], s.vel[0], mu);
    assert!((a - a0).abs() < 1e-4 * a0, "a drifted: {a}");
    assert!((e - e0).abs() < 1e-4, "e drifted: {e}");
    let precession = (evec.y.atan2(evec.x) - ang0).abs();
    assert!(
        precession < 1e-2,
        "apsidal precession {precession} rad over 5 orbits"
    );
}

#[test]
fn uniform_field_changes_total_momentum_by_exactly_m_g_dt_per_step() {
    // An external field breaks momentum conservation — by exactly M·g per unit
    // time. Under KDK (two half-kicks of the same constant acceleration) each step
    // adds M·g·dt to the total momentum, whatever the self-gravity does (the inner
    // forces are antisymmetric and cancel in the total).
    let mut s = three_bodies();
    let g = DVec3::new(0.2, -0.1, 0.05);
    let m_tot: f64 = s.mass.iter().sum();
    let mut solver = ExternalField::new(DirectSum::new(1.0, 0.1), Uniform(g));
    let mut integ = LeapfrogKdk::new();
    let bg = StaticBackground;
    let dt = 0.01;
    let p0 = diagnostics::total_momentum(&s);
    for step in 1..=50 {
        integ.step(&mut s, &mut solver, &bg, dt);
        let want = p0 + g * (m_tot * dt * step as f64);
        let got = diagnostics::total_momentum(&s);
        assert!(
            (got - want).length() < 1e-12 * m_tot * g.length() * step as f64 + 1e-14,
            "step {step}: Δp {got:?} vs {want:?}"
        );
    }
}

#[test]
fn non_force_methods_forward_to_the_inner_solver() {
    let s = three_bodies();
    let ext = ExternalField::new(Mock, Uniform(DVec3::Z));
    assert_eq!(ext.max_stable_dt(&s), 0.123);
    assert_eq!(ext.max_stable_dt_per_particle(&s), vec![0.1, 0.2, 0.3]);
    assert_eq!(ext.coupled_pairs(&s), vec![(0, 2)]);
    let sf = ext.sf_fields(&s);
    assert_eq!(sf.rho, vec![0.0, 1.0, 2.0]);
    assert_eq!(sf.div_v, vec![-1.0; 3]);
    // Test-particle mode falls back to the trait defaults.
    let tp: ExternalField<Mock, Uniform> = ExternalField::test_particles(Uniform(DVec3::Z));
    assert_eq!(tp.max_stable_dt(&s), f64::INFINITY);
    assert!(tp.coupled_pairs(&s).is_empty());
    assert_eq!(tp.sf_fields(&s).rho, vec![0.0; 3]);
}

#[test]
fn active_subset_path_matches_the_full_path_on_active_rows() {
    let s = three_bodies();
    let g = DVec3::new(0.0, 0.5, 0.0);
    let mut ext = ExternalField::new(Mock, Uniform(g));
    let mut full = vec![DVec3::ZERO; 3];
    ext.accelerations(&s, &mut full);
    let mut part = vec![DVec3::ZERO; 3];
    ext.accelerations_active(&s, &[0, 2], &mut part);
    assert_eq!(part[0], full[0]);
    assert_eq!(part[2], full[2]);
    // Row 1 was inactive: the decorator must not have added the field to a row the
    // inner solver left undefined (poisoned NaN by the mock stays NaN, not NaN+g —
    // either way it must not be READ as a finite force).
    assert!(part[1].x.is_nan());
    // The fused path adds the field once and leaves du/dt to the inner solver.
    let mut acc = vec![DVec3::ZERO; 3];
    let mut dudt = vec![9.0; 3];
    ext.accel_and_dudt(&s, &mut acc, &mut dudt);
    assert_eq!(acc, full);
    assert_eq!(dudt, vec![0.0; 3]);
}

#[test]
fn empty_state_is_a_no_op() {
    let s = State::from_phase_space(vec![], vec![], vec![]);
    let mut ext = ExternalField::new(DirectSum::new(1.0, 0.1), Uniform(DVec3::X));
    let mut acc: Vec<DVec3> = Vec::new();
    ext.accelerations(&s, &mut acc);
    assert!(acc.is_empty());
    assert_eq!(ext.potential_energy(&s), 0.0);
}

// --------------------------------------------------------------------------
// The timestep bound (the trap this closes): a rigid field is a restoring force
// like any other, so it MUST be able to constrain the step. Before this, both
// `ForceSolver` dt methods forwarded blindly to the inner solver and returned
// `+∞` in test-particle mode — a field could pull arbitrarily hard with nothing
// in the run loop noticing.
// --------------------------------------------------------------------------

#[test]
fn timestep_bounds_take_the_min_of_the_inner_solver_and_the_field() {
    let s = three_bodies();
    // Field TIGHTER than the inner solver: 2/ω = 0.05 ⇒ ω = 40.
    let tight = ExternalField::new(Mock, Harmonic(40.0));
    assert_eq!(tight.max_stable_dt(&s), 0.05);
    assert_eq!(tight.max_stable_dt_per_particle(&s), vec![0.05, 0.05, 0.05]);

    // Field LOOSER than the inner solver: 2/ω = 1.0 ⇒ ω = 2. The inner solver's
    // own limits must come through untouched (the min is not a blanket clamp).
    let loose = ExternalField::new(Mock, Harmonic(2.0));
    assert_eq!(loose.max_stable_dt(&s), 0.123);
    assert_eq!(loose.max_stable_dt_per_particle(&s), vec![0.1, 0.2, 0.3]);

    // Mixed, which needs a field whose bound VARIES across the rows (a harmonic
    // field's is the same everywhere, so it can only bind all rows or none): a point
    // mass binds only the innermost particle here, the other two keep the inner
    // solver's own limit. Expectation from the hand form 2 r^{3/2}/√(GM).
    let gm = 36.0_f64;
    let mixed = ExternalField::new(Mock, PointMass(gm));
    let inner = [0.1_f64, 0.2, 0.3];
    let want: Vec<f64> = s
        .pos
        .iter()
        .zip(inner)
        .map(|(p, dt)| {
            let r = p.length();
            dt.min(2.0 * r * r.sqrt() / gm.sqrt())
        })
        .collect();
    assert!(
        want[0] < inner[0] && want[1] == inner[1] && want[2] == inner[2],
        "testbed must actually mix the two sources, got {want:?}"
    );
    assert_eq!(mixed.max_stable_dt_per_particle(&s), want);
    assert_eq!(mixed.max_stable_dt(&s), want[0]);
}

#[test]
fn test_particle_mode_is_bounded_by_the_field_alone() {
    let s = three_bodies();
    // No inner solver ⇒ the field is the ONLY thing that can constrain dt.
    let tp: ExternalField<Mock, Harmonic> = ExternalField::test_particles(Harmonic(8.0));
    assert_eq!(tp.max_stable_dt(&s), 0.25);
    assert_eq!(tp.max_stable_dt_per_particle(&s), vec![0.25; 3]);

    // A spatially varying field: the scalar bound is the MIN over the rows, and the
    // per-particle vector is row-wise. Hand form for a point mass: 2 r^{3/2}/√(GM).
    let gm = 3.0;
    let tp: ExternalField<Mock, PointMass> = ExternalField::test_particles(PointMass(gm));
    let want: Vec<f64> = s
        .pos
        .iter()
        .map(|p| {
            let r = p.length();
            2.0 * r * r.sqrt() / gm.sqrt()
        })
        .collect();
    assert_eq!(tp.max_stable_dt_per_particle(&s), want);
    assert_eq!(
        tp.max_stable_dt(&s),
        want.iter().cloned().fold(f64::INFINITY, f64::min)
    );

    // A field with no positive tidal eigenvalue still reports `+∞` — a uniform
    // field really is exactly integrable, and claiming a bound would be a lie.
    let tp: ExternalField<Mock, Uniform> = ExternalField::test_particles(Uniform(DVec3::Z));
    assert_eq!(tp.max_stable_dt(&s), f64::INFINITY);
    assert_eq!(tp.max_stable_dt_per_particle(&s), vec![f64::INFINITY; 3]);
}

/// Peak displacement of a test particle released at rest at `x0` after `steps` KDK
/// steps of size `dt` in the field, in units of `x0`.
fn peak_excursion<P: ExternalPotential>(field: P, x0: f64, dt: f64, steps: usize) -> f64 {
    let mut s = State::from_phase_space(
        vec![DVec3::new(x0, 0.0, 0.0)],
        vec![DVec3::ZERO],
        vec![1.0e-30],
    );
    let mut solver: ExternalField<DirectSum, P> = ExternalField::test_particles(field);
    let mut integ = LeapfrogKdk::new();
    let bg = StaticBackground;
    let mut peak = 0.0_f64;
    for _ in 0..steps {
        integ.step(&mut s, &mut solver, &bg, dt);
        peak = peak.max(s.pos[0].length() / x0);
    }
    peak
}

#[test]
fn the_reported_bound_is_the_actual_leapfrog_stability_threshold() {
    // The bound is a claim about the integrator, so integrate and check it. On a
    // harmonic oscillator KDK is stable for exactly ω·dt ≤ 2, i.e. dt ≤ 2/ω — the
    // number `max_stable_dt` returns. Probe either side, never AT it (ω·dt = 2 is
    // marginally stable and would flake).
    let omega = 3.0;
    let field = Harmonic(omega);
    let limit = field.max_stable_dt(DVec3::ZERO);
    assert!((limit - 2.0 / omega).abs() < 1e-15);

    // Just inside: bounded oscillation. The amplitude at ω·dt → 2 is inflated by the
    // modified invariant (a factor 1/√(1 − ω²dt²/4) ≈ 2.3 here), but it is BOUNDED —
    // that is the whole content of "stable".
    let inside = peak_excursion(Harmonic(omega), 1.0, 0.9 * limit, 4000);
    assert!(
        inside < 3.0,
        "0.9× the bound must stay bounded, peak = {inside}×x0"
    );

    // Just outside: the KDK map turns hyperbolic and the amplitude grows
    // geometrically — no saturation, because the field is harmonic everywhere.
    let outside = peak_excursion(Harmonic(omega), 1.0, 1.5 * limit, 200);
    assert!(
        outside > 1e12,
        "1.5× the bound must blow up, peak = {outside}×x0"
    );
}
