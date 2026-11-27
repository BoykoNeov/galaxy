//! What the variable-dt drivers SAY when there is no usable timestep bound.
//!
//! Both drivers refuse to start without one, and both used to blame the same
//! cause — "no gas". That was true while the only source of a bound was the SPH
//! CFL. A rigid external potential (`ExternalField` + `RigidHalo`) is now a second
//! source, and it fails a different way: near the singular centre of a cuspy halo
//! the stability limit does not go to `+∞`, it goes to **zero**. The two are
//! opposite problems — nothing constrains the step, versus nothing survives it —
//! and a run that reports the wrong one sends the next person to the wrong knob.
//!
//! Gates: each of the four refusal sites (adaptive at t=0 and mid-run; individual
//! at t=0 and mid-run) names the cause it actually hit. Driven by mock solvers
//! that return the bound directly, so these test the DRIVER's diagnosis and
//! nothing else. Plus the other side of the same change: a gas-free run in a rigid
//! halo, which the adaptive driver used to refuse outright, now starts and lands.

use galaxy_core::{DVec3, ForceSolver, LeapfrogKdk, State, StaticBackground};
use galaxy_io::Header;
use galaxy_sim::{
    run_adaptive, run_individual, AdaptiveConfig, IndividualConfig, SimError, SnapshotSink,
    ThermalArm,
};

#[derive(Default)]
struct NullSink;
impl SnapshotSink for NullSink {
    fn emit(&mut self, _header: &Header, _state: &State) -> Result<(), SimError> {
        Ok(())
    }
}

/// A force-free solver reporting a scripted bound: the first call returns
/// `first`, every later call returns `later`. Force-free so the state never
/// moves and the ONLY thing under test is the driver's reaction to the bound.
struct ScriptedBound {
    first: f64,
    later: f64,
    calls: std::cell::Cell<u32>,
}
impl ScriptedBound {
    fn new(first: f64, later: f64) -> Self {
        ScriptedBound {
            first,
            later,
            calls: std::cell::Cell::new(0),
        }
    }
    fn next(&self) -> f64 {
        let n = self.calls.get();
        self.calls.set(n + 1);
        if n == 0 {
            self.first
        } else {
            self.later
        }
    }
}
impl ForceSolver for ScriptedBound {
    fn accelerations(&mut self, _state: &State, acc: &mut [DVec3]) {
        acc.fill(DVec3::ZERO);
    }
    fn potential_energy(&self, _state: &State) -> f64 {
        0.0
    }
    fn max_stable_dt(&self, _state: &State) -> f64 {
        self.next()
    }
    fn max_stable_dt_per_particle(&self, state: &State) -> Vec<f64> {
        vec![self.next(); state.len()]
    }
}

fn two_particles() -> State {
    State::from_phase_space(
        vec![DVec3::new(1.0, 0.0, 0.0), DVec3::new(-1.0, 0.0, 0.0)],
        vec![DVec3::ZERO; 2],
        vec![1.0; 2],
    )
}

fn adaptive_cfg() -> AdaptiveConfig {
    AdaptiveConfig {
        courant: 0.25,
        max_growth: 1.2,
        dt_max: f64::INFINITY,
        block_steps: 8,
        output_dt: 0.5,
        n_outputs: 2,
        softening: 0.05,
        rng_seed: 0,
        config_hash: 0,
        units: "test".to_string(),
        sf: None,
    }
}

fn individual_cfg() -> IndividualConfig {
    IndividualConfig {
        courant: 0.25,
        dt_base_cap: 0.1,
        r_max: 8,
        n_limit: 8,
        cache_gravity_tree: false,
        subcycle_gravity: false,
        grav_eta: 1.0,
        eos: ThermalArm::Isothermal,
        output_dt: 0.5,
        n_outputs: 2,
        softening: 0.05,
        rng_seed: 0,
        config_hash: 0,
        units: "test".to_string(),
        sf: None,
    }
}

fn adaptive_err(first: f64, later: f64) -> String {
    let mut s = two_particles();
    let mut solver = ScriptedBound::new(first, later);
    let mut integ = LeapfrogKdk::new();
    match run_adaptive(
        &mut s,
        &mut solver,
        &mut integ,
        &StaticBackground,
        &adaptive_cfg(),
        &mut NullSink,
    ) {
        Err(SimError::Config(m)) => m,
        other => panic!("expected a Config error, got {other:?}"),
    }
}

fn individual_err(first: f64, later: f64) -> String {
    let mut s = two_particles();
    let mut solver = ScriptedBound::new(first, later);
    match run_individual(
        &mut s,
        &mut solver,
        &StaticBackground,
        &individual_cfg(),
        &mut NullSink,
    ) {
        Err(SimError::Config(m)) => m,
        other => panic!("expected a Config error, got {other:?}"),
    }
}

/// "Nothing constrains the step" — the caller should reach for the fixed-dt run.
fn is_unbounded(msg: &str) -> bool {
    msg.contains("no timestep bound") && !msg.contains("collapsed")
}

/// "The bound went to zero" — a particle is somewhere no step survives.
fn is_collapsed(msg: &str) -> bool {
    msg.contains("timestep bound collapsed")
}

#[test]
fn an_unbounded_state_is_reported_as_unbounded_not_as_a_collapse() {
    let at_start = adaptive_err(f64::INFINITY, f64::INFINITY);
    assert!(
        is_unbounded(&at_start),
        "adaptive, no bound at t=0: {at_start}"
    );
    let at_start = individual_err(f64::INFINITY, f64::INFINITY);
    assert!(
        is_unbounded(&at_start),
        "individual, no bound at t=0: {at_start}"
    );
}

#[test]
fn a_collapsed_bound_is_reported_as_a_collapse_not_as_a_missing_one() {
    // A rigid cusp at t = 0: a particle starts on the singularity.
    let at_start = adaptive_err(0.0, 0.0);
    assert!(
        is_collapsed(&at_start),
        "adaptive, collapsed at t=0: {at_start}"
    );
    let at_start = individual_err(0.0, 0.0);
    assert!(
        is_collapsed(&at_start),
        "individual, collapsed at t=0: {at_start}"
    );

    // …and mid-run, when a particle falls in during the run: a healthy first
    // block, then the bound goes to zero.
    let mid = adaptive_err(0.1, 0.0);
    assert!(is_collapsed(&mid), "adaptive, collapsed mid-run: {mid}");
    let mid = individual_err(0.1, 0.0);
    assert!(is_collapsed(&mid), "individual, collapsed mid-run: {mid}");
}

#[test]
fn a_nan_bound_is_a_collapse_too_and_never_slips_through() {
    // NaN is neither positive nor `+∞`; it means the state is unphysical, which is
    // the same class of failure as a zero bound and must not be silently rung-clamped.
    let at_start = adaptive_err(f64::NAN, f64::NAN);
    assert!(is_collapsed(&at_start), "adaptive, NaN at t=0: {at_start}");
    let at_start = individual_err(f64::NAN, f64::NAN);
    assert!(
        is_collapsed(&at_start),
        "individual, NaN at t=0: {at_start}"
    );
}

// --------------------------------------------------------------------------
// The other half of the change: a run the adaptive driver used to REFUSE.
// A collisionless disk in a rigid halo has no gas, so before the field could
// report a bound this returned "no finite CFL bound (gas present)" and stopped.
// It is exactly the configuration `unfurling-argent-arms` S0 wants (a disk with
// zero halo particles), so the door being open is the point of the change — not
// a physics gate, a "it starts, it runs, it lands" one.
// --------------------------------------------------------------------------

#[test]
fn a_gas_free_run_in_a_rigid_halo_is_now_accepted_by_the_adaptive_driver() {
    use galaxy_ic::{Plummer, RigidHalo, SphericalHalo};
    use galaxy_solvers::{BarnesHut, ExternalField};

    let halo = Plummer::new(1.0, 1.0, 1.0);
    // Test particles on circular orbits well outside the core, where the bound is
    // ~2/Ω and a courant of 0.25 gives a comfortably resolved orbit.
    let (pos, vel): (Vec<DVec3>, Vec<DVec3>) = (1..=8)
        .map(|k| {
            let r = 1.0 + 0.25 * k as f64;
            // v_c = sqrt(G M(<r)/r), from the halo's own enclosed mass.
            let vc = (halo.g() * halo.enclosed_mass(r) / r).sqrt();
            (DVec3::new(r, 0.0, 0.0), DVec3::new(0.0, vc, 0.0))
        })
        .unzip();
    let n = pos.len();
    let mut s = State::from_phase_space(pos, vel, vec![1e-12; n]);
    let r0: Vec<f64> = s.pos.iter().map(|p| p.length()).collect();

    let mut solver: ExternalField<BarnesHut, RigidHalo<Plummer>> =
        ExternalField::test_particles(RigidHalo(halo));
    let mut integ = LeapfrogKdk::new();
    let cfg = AdaptiveConfig {
        n_outputs: 4,
        output_dt: 1.0,
        ..adaptive_cfg()
    };
    let summary = run_adaptive(
        &mut s,
        &mut solver,
        &mut integ,
        &StaticBackground,
        &cfg,
        &mut NullSink,
    )
    .expect("a rigid field must supply the bound a gas-free state cannot");

    assert_eq!(summary.snapshots_emitted, 5, "IC + one per output time");
    assert!(summary.steps > 0, "the run must actually take steps");
    assert!(
        (summary.final_time - 4.0).abs() < 1e-12,
        "must land on the last output time, got {}",
        summary.final_time
    );
    // The step it chose was stable: every orbit is still an orbit.
    for (i, p) in s.pos.iter().enumerate() {
        let r = p.length();
        assert!(
            (r - r0[i]).abs() < 0.1 * r0[i],
            "particle {i}: r {r} drifted off its circular orbit at {}",
            r0[i]
        );
    }
}
