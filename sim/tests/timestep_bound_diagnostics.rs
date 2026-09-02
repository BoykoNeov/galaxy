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
//! nothing else.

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
