//! `galaxy-sim`: the headless stepping engine.
//!
//! Drives `IC → (solver + integrator) stepping loop → snapshots`. The engine is
//! deliberately thin: it owns the time loop and the snapshot cadence and nothing
//! else. Force accuracy lives in the `ForceSolver`, the time discretization in the
//! `Integrator`, and the on-disk format in `galaxy-io` — all injected, so the
//! engine never needs to change when any of them is swapped (the 10^8 / cosmology
//! door stays open).
//!
//! Snapshots are delivered through a [`SnapshotSink`], so the same loop can write
//! numbered files ([`DirectorySink`]) in production or capture states in memory in
//! a test. Checkpoint/restart is a later milestone, not on the M2 path.

use std::path::{Path, PathBuf};

use galaxy_core::{Background, DVec3, ForceSolver, Integrator, State};
use galaxy_io::Header;

pub mod individual;
pub mod star_formation;

pub use star_formation::{form_stars, FormationSummary, StarFormationConfig};

/// Errors from a simulation run.
#[derive(thiserror::Error, Debug)]
pub enum SimError {
    /// A snapshot could not be written.
    #[error("snapshot error: {0}")]
    Snapshot(#[from] galaxy_io::SnapshotError),
    /// The run configuration is invalid.
    #[error("invalid simulation config: {0}")]
    Config(String),
}

/// Diagnose a timestep bound the variable-dt drivers cannot use, distinguishing the
/// two opposite ways it fails. `+∞` means NOTHING constrains the step — no gas, and
/// no external field with a finite stability limit — and the caller wants the
/// fixed-dt `run`. Anything else non-positive (0, negative, NaN) means the bound
/// COLLAPSED: some particle sits where no step is stable, typically the singular
/// centre of a cuspy rigid halo, or the state has blown up. Returns `None` when the
/// bound is usable. The two used to share one message blaming "no gas", which for a
/// collapsed bound points at the wrong knob entirely.
fn diagnose_dt_bound(limit: f64, what: &str, when: &str) -> Option<String> {
    if limit.is_finite() && limit > 0.0 {
        None
    } else if limit == f64::INFINITY {
        Some(format!(
            "no timestep bound {when}: nothing constrains the step ({what} = +inf) — the              state has no gas and no external field with a finite stability limit. Use the              fixed-dt `run` for a collisionless run."
        ))
    } else {
        Some(format!(
            "timestep bound collapsed {when}: {what} = {limit}, so no step at all is stable.              A particle is where the force law is singular — the centre of a cuspy rigid              halo (soften it or keep particles out of it) — or the state has blown up."
        ))
    }
}

/// [`diagnose_dt_bound`] for the per-particle vector. A single non-positive entry is
/// a collapse and is reported with the row that caused it: one particle in a cusp
/// does not make the others unusable, but it does make the run wrong — and rung
/// assignment would silently clamp it to the finest rung rather than complain.
/// An all-`+∞` vector is the unbounded case. `None` when the vector is usable.
fn diagnose_dt_bounds(dt: &[f64], when: &str) -> Option<String> {
    if let Some((i, &d)) = dt.iter().enumerate().find(|(_, &d)| d.is_nan() || d <= 0.0) {
        return diagnose_dt_bound(d, &format!("max_stable_dt_per_particle[{i}]"), when);
    }
    if !dt.iter().any(|d| d.is_finite()) {
        return diagnose_dt_bound(
            f64::INFINITY,
            "every max_stable_dt_per_particle entry",
            when,
        );
    }
    None
}

/// Configuration for a run. Physics (G, θ) lives in the injected solver; this is
/// the time loop, the snapshot cadence, and the metadata stamped into headers.
#[derive(Clone, Debug, PartialEq)]
pub struct SimConfig {
    /// Timestep.
    pub dt: f64,
    /// Number of steps to integrate.
    pub n_steps: u64,
    /// Emit a snapshot every `snapshot_every` steps (must be ≥ 1). The initial
    /// conditions (step 0) and the final step are always emitted.
    pub snapshot_every: u64,
    /// Softening length to record in snapshot headers (must match the solver's).
    pub softening: f64,
    /// RNG seed that produced the IC, recorded in headers.
    pub rng_seed: u64,
    /// Scenario config hash, recorded in headers.
    pub config_hash: u64,
    /// Units tag, recorded in headers.
    pub units: String,
    /// Star formation (S4/F4): `Some(cfg)` applies the [`form_stars`] recipe once
    /// per snapshot interval at the output-cadence sync site; `None` ⇒ the operator
    /// is never called and every existing byte-path is untouched (the SF-off gate).
    pub sf: Option<StarFormationConfig>,
}

/// Summary returned by [`run`].
#[derive(Clone, Debug, PartialEq)]
pub struct RunSummary {
    /// Number of steps integrated.
    pub steps: u64,
    /// Simulation time after the final step.
    pub final_time: f64,
    /// Total number of snapshots emitted (including the IC and the final step).
    pub snapshots_emitted: u64,
}

/// A consumer of snapshots produced during a run.
pub trait SnapshotSink {
    /// Consume one snapshot. Called for the IC, at the configured cadence, and for
    /// the final step.
    fn emit(&mut self, header: &Header, state: &State) -> Result<(), SimError>;
}

/// A [`SnapshotSink`] that writes each snapshot to a numbered file in a directory,
/// named `snapshot_<step>.snap`.
pub struct DirectorySink {
    dir: PathBuf,
    written: u64,
}

impl DirectorySink {
    /// Create (or reuse) the output directory.
    pub fn new(dir: impl AsRef<Path>) -> Result<Self, SimError> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir).map_err(|e| SimError::Snapshot(e.into()))?;
        Ok(Self { dir, written: 0 })
    }

    /// Number of files written so far.
    pub fn written(&self) -> u64 {
        self.written
    }
}

impl SnapshotSink for DirectorySink {
    fn emit(&mut self, header: &Header, state: &State) -> Result<(), SimError> {
        let path = self.dir.join(format!("snapshot_{:08}.snap", header.step));
        galaxy_io::write_file(path, header, state)?;
        self.written += 1;
        Ok(())
    }
}

/// Run the stepping loop: emit the IC, integrate `n_steps`, emitting a snapshot
/// every `snapshot_every` steps and always capturing the final step.
pub fn run(
    state: &mut State,
    solver: &mut dyn ForceSolver,
    integ: &mut dyn Integrator,
    bg: &dyn Background,
    config: &SimConfig,
    sink: &mut dyn SnapshotSink,
) -> Result<RunSummary, SimError> {
    if config.snapshot_every == 0 {
        return Err(SimError::Config("snapshot_every must be >= 1".to_string()));
    }
    if !config.dt.is_finite() || config.dt <= 0.0 {
        return Err(SimError::Config(format!(
            "dt must be a positive finite number, got {}",
            config.dt
        )));
    }

    let mut emitted = 0u64;

    // Step 0: the initial conditions (no SF fires at the IC).
    emit_snapshot(state, 0, config, sink)?;
    emitted += 1;
    let mut last_emitted_step = 0u64;

    // Star-formation bookkeeping (S4): a per-run SF-call ordinal and the sim-time of
    // the previous SF call. Owned by `apply_star_formation`; inert when `sf` is None.
    let mut sf_epoch = 0u64;
    let mut last_sf_time = 0.0_f64;

    for step in 1..=config.n_steps {
        integ.step(state, solver, bg, config.dt);
        if step % config.snapshot_every == 0 {
            apply_star_formation(
                state,
                solver,
                config.sf.as_ref(),
                &mut sf_epoch,
                &mut last_sf_time,
            );
            emit_snapshot(state, step, config, sink)?;
            emitted += 1;
            last_emitted_step = step;
        }
    }

    // Always capture the final step, unless it already landed on the cadence.
    if last_emitted_step != config.n_steps {
        apply_star_formation(
            state,
            solver,
            config.sf.as_ref(),
            &mut sf_epoch,
            &mut last_sf_time,
        );
        emit_snapshot(state, config.n_steps, config, sink)?;
        emitted += 1;
    }

    Ok(RunSummary {
        steps: config.n_steps,
        final_time: state.time,
        snapshots_emitted: emitted,
    })
}

/// Apply the star-formation operator at an output-cadence synchronization point
/// (S4/F4). Called right before each NON-IC snapshot emit on ALL THREE stepping
/// loops (`run` / `run_adaptive` / `run_individual`); factoring it here makes
/// "identical semantics on every path" structural rather than three copied blocks
/// that must be eyeball-verified to agree.
///
/// `None` ⇒ an early return that touches nothing, so every existing byte-path is
/// bit-identical (the SF-off gate). `Some(cfg)` runs the recipe: pull the D2-clean
/// SPH fields (`ρ`, `∇·v`) transiently from the solver, then convert in place.
///
/// The helper OWNS the two pieces of per-run bookkeeping so they cannot drift
/// between loops:
/// - `epoch` is a pure SF-call ordinal (starts at 0, pre-incremented to 1 on the
///   first call) — identical across loops by construction, so the deterministic
///   `(id, epoch, seed)` draw makes the SAME conversions on every path given the
///   same synced candidates (F3/F4). It equals the output index `k` on the
///   adaptive/individual paths (aligned grids ⇒ it equals `step / snapshot_every`
///   on the fixed-dt path too).
/// - `dt_elapsed = state.time − last_sf_time` is the sim-time since the previous
///   SF call; `last_sf_time` starts at `0.0` (the IC time). Exact even for `run`'s
///   short final-interval emit (a partial interval).
///
/// NOTE (all three loops): the integrator / internal stepper caches accelerations
/// across the sync boundary, so a just-converted star carries its gas-era hydro
/// acceleration for one opening half-kick. This is a conscious scope line — no gate
/// tests the post-conversion trajectory, `&mut dyn Integrator` cannot be re-primed,
/// and the error is O(one half-kick) at the coarse snapshot cadence.
fn apply_star_formation(
    state: &mut State,
    solver: &mut dyn ForceSolver,
    sf: Option<&StarFormationConfig>,
    epoch: &mut u64,
    last_sf_time: &mut f64,
) {
    let Some(cfg) = sf else {
        return; // SF off ⇒ byte-identical to the pre-SF pipeline.
    };
    // Pure SF-call ordinal (1, 2, …) and the sim-time since the previous call. Both
    // are owned here so they cannot drift between the three loops.
    *epoch += 1;
    let dt_elapsed = state.time - *last_sf_time;
    *last_sf_time = state.time;
    // Transient, D2-clean SPH fields (ρ, ∇·v) — fresh Vecs, nothing stored on State.
    let fields = solver.sf_fields(state);
    form_stars(state, &fields.rho, &fields.div_v, dt_elapsed, cfg, *epoch);
}

/// Stamp a header for the current state and hand it to the sink.
fn emit_snapshot(
    state: &State,
    step: u64,
    config: &SimConfig,
    sink: &mut dyn SnapshotSink,
) -> Result<(), SimError> {
    let header = Header::for_state(
        state,
        step,
        config.softening,
        config.rng_seed,
        config.config_hash,
        config.units.as_str(),
    );
    sink.emit(&header, state)
}

// ---------------------------------------------------------------------------
// Global block-adaptive timestepping (plan: courant-quickening-cadence.md).
//
// Adaptive dt on the SPH path: the loop holds `dt` fixed across a BLOCK of ≤
// `block_steps` steps, recomputing it at each block boundary from the solver's CFL
// limit (`ForceSolver::max_stable_dt`). Snapshots land on a TIME cadence
// (`output_dt`), not a step count — variable dt breaks even step spacing (D3).
//
// The adaptive path deliberately forfeits leapfrog reversibility + energy
// oscillation (variable dt is not symplectic — D2); its gates are full-duration
// convergence to a fine-dt reference and contraction staleness (D2b), NOT the
// fixed-dt invariant gates, and there is NO energy gate (isothermal = heat bath).
// See the plan doc.
// ---------------------------------------------------------------------------

/// Policy + schedule for [`run_adaptive`]. `courant` and the safety controls are
/// timestep POLICY and live here (in the loop's config), never in the solver — the
/// solver reports only the physics CFL limit.
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptiveConfig {
    /// Courant number applied to the solver's CFL limit: the block's target dt is
    /// `courant · max_stable_dt`. Must be in (0, 1); < 1 gives the stability margin
    /// that also absorbs mid-block bound tightening (D2b).
    pub courant: f64,
    /// Per-block dt growth cap: `dt_target ≤ max_growth · dt_prev` (must be ≥ 1).
    /// Bounds how fast dt ramps back up after a contraction — dt SHRINKS instantly
    /// (no cap), GROWS gradually (D2b). `dt_prev` tracks the CFL/growth target, not
    /// the landing-clamped dt, so a short final block does not throttle the next.
    pub max_growth: f64,
    /// Hard ceiling on the step: `dt_target ≤ dt_max`, on top of the CFL and growth
    /// limits. `f64::INFINITY` = no cap (every run before S3 of unfurling-argent-arms,
    /// byte-identical). The solver's bound is the GAS CFL only, so in a run whose
    /// stars need a calibrated step (the spiral's 0.02 = 400 steps/rotation) warm,
    /// quiet gas would otherwise let the stars step far past it. Must be > 0.
    pub dt_max: f64,
    /// Max steps held at one dt before re-querying the bound (the block size `B`;
    /// must be ≥ 1, and ≤ the GPU `MAX_BATCH` on the resident path). Bounded by D2b.
    pub block_steps: u64,
    /// Sim-time between emitted snapshots (must be > 0). Snapshots land exactly on
    /// integer multiples of this via a per-interval final-block clamp (D3).
    pub output_dt: f64,
    /// Number of output intervals; the run ends at `n_outputs · output_dt` (≥ 1).
    pub n_outputs: u64,
    /// Softening length recorded in headers (must match the solver's).
    pub softening: f64,
    /// RNG seed that produced the IC, recorded in headers.
    pub rng_seed: u64,
    /// Scenario config hash, recorded in headers.
    pub config_hash: u64,
    /// Units tag, recorded in headers.
    pub units: String,
    /// Star formation (S4/F4): `Some(cfg)` applies the [`form_stars`] recipe once
    /// per output interval at the sync site (right before each `k · output_dt`
    /// emit); `None` ⇒ byte-identical to the pre-SF adaptive path.
    pub sf: Option<StarFormationConfig>,
}

/// One block's decision from [`plan_block`]: run `n_steps` at uniform `dt`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockPlan {
    /// Number of steps to run at `dt` this block (≥ 1).
    pub n_steps: u64,
    /// Uniform dt for these steps. `≤ dt_target` always; on the interval's final
    /// block it is `remaining / n_steps` so the block lands exactly on the output
    /// time (D3).
    pub dt: f64,
    /// The CFL/growth-limited target dt — the growth memory the caller carries into
    /// the next block as `dt_prev` (NOT `dt`, which may be clamped down to land).
    pub dt_target: f64,
    /// True iff this block reaches `remaining` exactly (the interval's final block).
    pub lands: bool,
}

/// Decide the next block: apply the Courant number + growth cap to the current CFL
/// `limit` (the `c_cfl = 1` value from [`ForceSolver::max_stable_dt`]), then size
/// the block to advance `remaining` sim-time — a full `block_steps` block at
/// `dt_target` if the interval does not fit, else a landing block of
/// `dt = remaining / n` (≤ `dt_target`) that reaches the output time exactly.
///
/// Pure (no stepping) so the D2b contraction-staleness property is unit-testable.
/// Requires `limit`, `prev_target`, `remaining` finite positive and a valid `cfg`.
pub fn plan_block(limit: f64, prev_target: f64, remaining: f64, cfg: &AdaptiveConfig) -> BlockPlan {
    // Courant number on the CFL limit, then the growth cap: dt SHRINKS instantly
    // (the `.min` with `courant·limit` wins on a tightening bound) but GROWS at most
    // `max_growth×` per block (D2b). The growth memory `prev_target` is the previous
    // block's `dt_target`, never its landing-clamped `dt`.
    // The hard ceiling `dt_max` (S3) applies last: it can only tighten the target,
    // so an infinite cap is an exact no-op (`x.min(inf) == x`).
    let dt_target = (cfg.courant * limit)
        .min(cfg.max_growth * prev_target)
        .min(cfg.dt_max);

    if remaining > dt_target * cfg.block_steps as f64 {
        // The interval does not fit in one block — advance a full block at dt_target
        // and re-query the bound next block (does not land on the output time).
        BlockPlan {
            n_steps: cfg.block_steps,
            dt: dt_target,
            dt_target,
            lands: false,
        }
    } else {
        // Final block of the interval: split `remaining` into whole steps of uniform
        // dt = remaining/n ≤ dt_target, landing exactly on the output time (D3). The
        // `max(1)` guards a huge bound (remaining/dt_target < 1 ⇒ a single step).
        let n = (remaining / dt_target).ceil().max(1.0) as u64;
        BlockPlan {
            n_steps: n,
            dt: remaining / n as f64,
            dt_target,
            lands: true,
        }
    }
}

/// Run the global block-adaptive stepping loop (plan: courant-quickening-cadence).
/// Emits the IC (time 0) then a snapshot at each output time `k · output_dt`
/// (`k = 1..=n_outputs`), holding dt fixed across blocks of ≤ `block_steps` and
/// recomputing it at block boundaries from `solver.max_stable_dt`. Header `step` is
/// the output index `k`; header/state time is the exact `k · output_dt`.
///
/// Errors on an invalid config, or if the timestep bound is not finite positive — in
/// either of the two opposite ways: `+∞` (nothing constrains the step; use the
/// fixed-dt [`run`] for a collisionless run) or non-positive (the bound collapsed —
/// a particle is where no step is stable). See [`diagnose_dt_bound`].
pub fn run_adaptive(
    state: &mut State,
    solver: &mut dyn ForceSolver,
    integ: &mut dyn Integrator,
    bg: &dyn Background,
    config: &AdaptiveConfig,
    sink: &mut dyn SnapshotSink,
) -> Result<RunSummary, SimError> {
    // Validate the policy + schedule.
    if !(config.courant.is_finite() && config.courant > 0.0) {
        return Err(SimError::Config(format!(
            "courant must be a positive finite number, got {}",
            config.courant
        )));
    }
    if !(config.max_growth.is_finite() && config.max_growth >= 1.0) {
        return Err(SimError::Config(format!(
            "max_growth must be a finite number >= 1, got {}",
            config.max_growth
        )));
    }
    if config.block_steps == 0 {
        return Err(SimError::Config("block_steps must be >= 1".to_string()));
    }
    if config.dt_max.is_nan() || config.dt_max <= 0.0 {
        return Err(SimError::Config(format!(
            "dt_max must be positive (may be inf), got {}",
            config.dt_max
        )));
    }
    if !(config.output_dt.is_finite() && config.output_dt > 0.0) {
        return Err(SimError::Config(format!(
            "output_dt must be a positive finite number, got {}",
            config.output_dt
        )));
    }
    if config.n_outputs == 0 {
        return Err(SimError::Config("n_outputs must be >= 1".to_string()));
    }

    // Adaptive dt needs a finite POSITIVE bound to size the step. Both ways of not
    // having one are fatal, but they are opposite problems and get separate messages
    // (see `diagnose_dt_bound`).
    let limit0 = solver.max_stable_dt(state);
    if let Some(msg) = diagnose_dt_bound(limit0, "max_stable_dt", "at t = 0") {
        return Err(SimError::Config(msg));
    }

    // Step 0: the IC, stamped at time 0 (output index 0 ↔ time 0 is the cadence
    // contract). Emit before any integration, mirroring `run`.
    state.time = 0.0;
    emit_adaptive(state, 0, config, sink)?;
    let mut emitted = 1u64;

    // Seed the growth memory with the initial CFL target so the first block is
    // uncapped (`min(courant·limit0, max_growth·prev)` = `courant·limit0`).
    let mut prev_target = config.courant * limit0;
    let mut total_steps = 0u64;
    let mut t = 0.0_f64;
    // Star-formation bookkeeping (S4): the SF-call ordinal equals `k` here (one call
    // per output interval); inert when `sf` is None. Same helper as `run`.
    let mut sf_epoch = 0u64;
    let mut last_sf_time = 0.0_f64;

    for k in 1..=config.n_outputs {
        let t_target = k as f64 * config.output_dt;
        // Relative epsilon so FP wander cannot spawn a zero-length trailing block.
        let eps = 1e-12 * t_target.max(config.output_dt);
        while t < t_target - eps {
            let limit = solver.max_stable_dt(state);
            if let Some(msg) =
                diagnose_dt_bound(limit, "max_stable_dt", &format!("mid-run (t = {t})"))
            {
                return Err(SimError::Config(msg));
            }
            let plan = plan_block(limit, prev_target, t_target - t, config);
            // Hold `plan.dt` fixed across the block; the cached position-only accel
            // carries across the dt change (velocity-Verlet) — do NOT reprime.
            for _ in 0..plan.n_steps {
                integ.step(state, solver, bg, plan.dt);
            }
            t += plan.dt * plan.n_steps as f64;
            prev_target = plan.dt_target;
            total_steps += plan.n_steps;
        }
        // Land exactly on the output time (kill accumulated FP wander before emit).
        t = t_target;
        state.time = t_target;
        // SF fires once, at the synced output time (state.time == t_target is set), so
        // any formed star stamps `formation_time = t_target`.
        apply_star_formation(
            state,
            solver,
            config.sf.as_ref(),
            &mut sf_epoch,
            &mut last_sf_time,
        );
        emit_adaptive(state, k, config, sink)?;
        emitted += 1;
    }

    Ok(RunSummary {
        steps: total_steps,
        final_time: config.n_outputs as f64 * config.output_dt,
        snapshots_emitted: emitted,
    })
}

/// Stamp a header for an adaptive-run snapshot (output index `k`, time already set
/// on `state`) and hand it to the sink.
fn emit_adaptive(
    state: &State,
    k: u64,
    config: &AdaptiveConfig,
    sink: &mut dyn SnapshotSink,
) -> Result<(), SimError> {
    let header = Header::for_state(
        state,
        k,
        config.softening,
        config.rng_seed,
        config.config_hash,
        config.units.as_str(),
    );
    sink.emit(&header, state)
}

// ---------------------------------------------------------------------------
// Individual (per-particle rung) timestepping (plan: laddered-ember-cadence.md).
//
// The THIRD stepping path, beside fixed-dt `run` and global-adaptive
// `run_adaptive` — neither of those byte-paths is touched. Each gas particle sits
// on its own power-of-two rung below a per-block base dt and is re-integrated only
// when its rung is due (I1/I2 rung policy, I3 `ActiveSetKdk` mechanic). This driver
// owns the block loop: re-derive `dt_base` + rungs at each base-block boundary from
// the solver's per-particle CFL vector, sub-cycle the block via `ActiveSetKdk`, and
// emit snapshots on a TIME cadence (base dt varies block to block — a step count is
// meaningless, exactly as on the adaptive path, D3).
//
// I4a = `hydro-only` lever (a): gas CFL rungs, collisionless stars on the coarsest
// rung. Gates: full-DURATION convergence to a fine-courant reference (PRIMARY, on a
// testbed with a genuine ≥3-rung spread — else it is fixed-dt in disguise) and a
// momentum BOUNDED-DRIFT diagnostic (kick-active-only forfeits exact conservation —
// drift ∝ courant, so it shrinks as courant → 0; NOT a roundoff tripwire). No energy
// gate (isothermal heat bath + variable per-particle dt, D4/D2 carry over). The
// Saitoh–Makino timestep limiter + shock-wakeup gate are I4b; the thermal `u`-kick
// arm is I5; `[sim.individual].mode` scenario/snapshot wiring is owed before I6.
// ---------------------------------------------------------------------------

/// Which equation-of-state arm [`run_individual`] steps the gas on — the physics
/// stepper choice INSIDE the driver, orthogonal to the `mode` (which *driver path*)
/// that the scenario layer selects. Derived from the scenario's gas EOS (the solver's
/// [`Eos`](galaxy_solvers::sph::Eos)), NOT from `mode`: `Isothermal` routes to the
/// [`ActiveSetKdk`](individual::ActiveSetKdk) mechanic (no `u` evolution — the frozen
/// I3/I4a/I4b byte-path), `Adiabatic` routes to
/// [`ActiveSetKdkThermal`](individual::ActiveSetKdkThermal), which evolves the
/// per-particle internal energy `u` and applies the positive-`u` floor `u_min` (E4b).
/// A single `run_individual` dispatches on this — there is no second driver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ThermalArm {
    /// Isothermal gas: step `vel`/`pos` only, `u` untouched (bit-identical to the
    /// pre-thermal individual byte-path).
    Isothermal,
    /// Adiabatic gas: also evolve `u` via `du/dt`, flooring the just-kicked active
    /// subset at `u_min` (`u_min = 0.0` is inert on any positive-`u` run).
    Adiabatic {
        /// Positive internal-energy floor `u ← max(u, u_min)`; the injected energy is
        /// reported as [`IndividualSummary::u_floor_energy`].
        u_min: f64,
    },
}

/// Policy + schedule for [`run_individual`]. Timestep POLICY (`courant`, the base-dt
/// cap, the rung depth) lives here in the loop's config, never in the solver — the
/// solver reports only the per-particle physics CFL vector.
#[derive(Clone, Debug, PartialEq)]
pub struct IndividualConfig {
    /// Courant number applied to each particle's CFL limit: a particle's safe
    /// sub-step is `courant · dt_i` and the base step is `courant · dt_coarsest`
    /// (capped). Must be in (0, 1]; < 1 gives the stability margin. Halving it
    /// halves every particle's step uniformly while the rung STRUCTURE is unchanged
    /// (as long as `dt_base_cap` does not bind) — the property the convergence gate
    /// leans on.
    pub courant: f64,
    /// Cap on the base (coarsest-rung) timestep: `dt_base = min(courant·dt_coarsest,
    /// dt_base_cap)`. A scenario ceiling that keeps the diffuse majority from an
    /// unbounded coarse step. Must be > 0. When it does NOT bind, the rung structure
    /// is courant-invariant (see `courant`); when it binds, finer courant pushes
    /// particles to finer rungs — keep it non-binding on convergence testbeds.
    pub dt_base_cap: f64,
    /// Maximum rung depth: the finest sub-step is `dt_base / 2^r_max`. A particle
    /// needing a finer step than `r_max` allows CLAMPS there and steps coarser than
    /// its CFL limit — bounded under-resolution with no red gate, so `r_max` must be
    /// chosen large enough for the run's dynamic range (a tracked I6 hazard; NOT what
    /// the I4b limiter covers — that is neighbour-rung coupling). Must be in [1, 60]
    /// (the rung set is tracked in a `u64` bitmask for the summary diagnostics).
    pub r_max: u32,
    /// Saitoh–Makino timestep-limiter depth (I4b): after CFL rung assignment, no gas
    /// particle may sit more than `n_limit` rungs coarser than a force-coupled
    /// neighbour — the coarser one is refined (woken) to within `n_limit`. This is
    /// CORRECTNESS (a slow particle struck by a shock from a fast neighbour must wake
    /// before mis-integrating it), not a speed dial. `n_limit = 1` is the standard
    /// value (adjacent rungs only). Setting `n_limit >= r_max` makes the constraint
    /// unreachable (rungs span `[0, r_max]`) ⇒ the limiter is skipped entirely and the
    /// rungs are exactly the CFL assignment — the non-binding setting the fixed-dt-in-
    /// disguise gates (and I4a) run at, so those paths stay byte-identical.
    pub n_limit: u32,
    /// Rebuild the gravity tree ONCE per base block and walk it STALE on every fine
    /// tick, instead of rebuilding a fresh tree each fine tick. When `true`, the driver
    /// calls [`ForceSolver::rebuild_gravity_cache`] at each base-block start and the
    /// solver's active path walks the cached tree ([`ForceSolver::gravity_active_cached`]);
    /// requires a caching gravity solver (`TreeGravity`) for the build to actually reduce
    /// (with a non-caching solver the trait defaults make it a correct-but-unaccelerated
    /// full fresh walk). This is a WALK optimization independent of rung structure — it is
    /// ON for BOTH `hydro-only` tree caching (stars on rung 0, gravity walked stale
    /// once/block: the shipping speedup) AND `hydro+gravity` (which additionally folds
    /// gravity into the rungs — see `subcycle_gravity`). `false` = the fresh path,
    /// byte-identical to a bare `BarnesHut`. The stale far-cell COMs are a bounded
    /// approximation that vanishes as `courant → 0` (convergence-gated).
    pub cache_gravity_tree: bool,
    /// I-grav (`hydro+gravity` mode): when `true`, fold the gravitational criterion
    /// `η·√(ε/|a|)` into the per-particle `dt` (via [`individual::combined_particle_dt`])
    /// so collisionless stars get FINITE rungs (subcycled below the base block). `false`
    /// = `hydro-only` (stars stay on rung 0). Requires `cache_gravity_tree` (subcycling
    /// walks the cached tree for `|a_grav|` and the fine-tick force) — the driver rejects
    /// `subcycle_gravity` without it.
    pub subcycle_gravity: bool,
    /// The gravitational-rung accuracy factor `η` (I-grav POLICY), scaling the
    /// gravitational TIMESCALE `√(ε/|a|)` in [`individual::combined_particle_dt`].
    /// `courant` is then applied uniformly to the combined hydro/gravity `dt`, so a
    /// star's safe step is `courant·η·√(ε/|a|)` and the rung structure stays
    /// courant-invariant (halving `courant` halves every step ⇒ same rungs — the
    /// property the convergence gate leans on). `η = 1.0` makes gravity share the
    /// hydro `courant` (`courant·√(ε/|a|)`). Unused when `subcycle_gravity` is `false`.
    pub grav_eta: f64,
    /// Which EOS arm to step the gas on (isothermal vs adiabatic). Selects the
    /// stepper INSIDE the driver; derived from the scenario's gas EOS, never from the
    /// `mode`. `ThermalArm::Isothermal` keeps the frozen I3/I4a/I4b byte-path.
    pub eos: ThermalArm,
    /// Sim-time between emitted snapshots (must be > 0). Snapshots land exactly on
    /// integer multiples of this via a per-interval final-block clamp (D3) — the
    /// only place all rungs are synchronized (pos+vel consistent).
    pub output_dt: f64,
    /// Number of output intervals; the run ends at `n_outputs · output_dt` (≥ 1).
    pub n_outputs: u64,
    /// Softening length recorded in headers (must match the solver's).
    pub softening: f64,
    /// RNG seed that produced the IC, recorded in headers.
    pub rng_seed: u64,
    /// Scenario config hash, recorded in headers.
    pub config_hash: u64,
    /// Units tag, recorded in headers.
    pub units: String,
    /// Star formation (S4/F4): `Some(cfg)` applies the [`form_stars`] recipe once
    /// per output interval at the sync site (the only place all rungs are
    /// synchronized); `None` ⇒ byte-identical to the pre-SF individual path.
    pub sf: Option<StarFormationConfig>,
}

/// Summary returned by [`run_individual`]: the shared [`RunSummary`] plus the rung
/// DIAGNOSTICS the convergence gate needs to prove the run genuinely exercised the
/// multi-rung machinery (a single-rung run reduces to fixed-dt `LeapfrogKdk`, already
/// bit-pinned in I3, and would make the gates vacuous).
#[derive(Clone, Debug, PartialEq)]
pub struct IndividualSummary {
    /// The shared run summary (steps = base blocks integrated, final time, snapshots).
    pub run: RunSummary,
    /// The finest (largest) rung assigned to any particle over the whole run. A gate
    /// asserts this is `< r_max`, proving the reference run is not itself
    /// under-resolved (clamped) — which would make convergence meaningless.
    pub max_rung: u32,
    /// The number of DISTINCT rungs assigned over the whole run. A gate asserts this
    /// is ≥ 3 on the convergence/momentum testbed — genuine active-subset stepping,
    /// not fixed-dt in disguise.
    pub distinct_rungs: usize,
    /// Energy injected by the positive-`u` floor over the whole run: `Σ mᵢ(u_min −
    /// u_raw)` summed over every clamp (≥ 0), the bounded reported non-conservation of
    /// the adiabatic arm (E4b). Always `0.0` on the isothermal arm (no `u`) and on any
    /// adiabatic run whose `u` stayed above `u_min`.
    pub u_floor_energy: f64,
}

/// Run the individual-timestep stepping loop (plan: laddered-ember-cadence.md,
/// `hydro-only` mode / I4a). Emits the IC (time 0) then a snapshot at each output
/// time `k · output_dt` (`k = 1..=n_outputs`). Each base block re-derives `dt_base`
/// and the per-particle rungs from `solver.max_stable_dt_per_particle`, then
/// sub-cycles the block with an internally-owned [`individual::ActiveSetKdk`],
/// kicking only the active subset each fine tick. Header `step` is the output index
/// `k`; header/state time is the exact `k · output_dt`.
///
/// Errors on an invalid config, or if no gas is present (all per-particle CFL limits
/// are `+∞` — the individual path has no finite base dt to size; use the fixed-dt
/// [`run`] for collisionless runs, per Scope).
pub fn run_individual(
    state: &mut State,
    solver: &mut dyn ForceSolver,
    bg: &dyn Background,
    config: &IndividualConfig,
    sink: &mut dyn SnapshotSink,
) -> Result<IndividualSummary, SimError> {
    // Validate the policy + schedule (mirrors run_adaptive's up-front checks).
    if !(config.courant.is_finite() && config.courant > 0.0) {
        return Err(SimError::Config(format!(
            "courant must be a positive finite number, got {}",
            config.courant
        )));
    }
    // Positive; `+∞` is allowed (a non-binding cap), NaN is not.
    if config.dt_base_cap.is_nan() || config.dt_base_cap <= 0.0 {
        return Err(SimError::Config(format!(
            "dt_base_cap must be positive (may be +∞), got {}",
            config.dt_base_cap
        )));
    }
    // r_max is tracked in a u64 rung-bitmask for the summary — cap it well below 64.
    if !(1..=60).contains(&config.r_max) {
        return Err(SimError::Config(format!(
            "r_max must be in [1, 60], got {}",
            config.r_max
        )));
    }
    if !(config.output_dt.is_finite() && config.output_dt > 0.0) {
        return Err(SimError::Config(format!(
            "output_dt must be a positive finite number, got {}",
            config.output_dt
        )));
    }
    if config.n_outputs == 0 {
        return Err(SimError::Config("n_outputs must be >= 1".to_string()));
    }
    // Gravity subcycling folds `|a_grav|` (walked on the cached tree) into the rungs, so
    // it REQUIRES the cache. `hydro-only` caching (cache without subcycle) is fine — it
    // just walks the cache stale without folding. Reject the incoherent combination.
    if config.subcycle_gravity && !config.cache_gravity_tree {
        return Err(SimError::Config(
            "subcycle_gravity requires cache_gravity_tree — gravity subcycling walks the \
             cached tree for both |a_grav| and the fine-tick force"
                .to_string(),
        ));
    }

    // The individual path needs at least one finite POSITIVE per-particle limit to
    // size the base dt. An all-`+∞` (collisionless) state has none — use the fixed-dt
    // `run` for those, per Scope. A zero/NaN entry is the opposite failure and gets
    // its own message (see `diagnose_dt_bounds`); left unchecked it would silently
    // clamp that particle to the finest rung instead.
    let dt_pp0 = solver.max_stable_dt_per_particle(state);
    if let Some(msg) = diagnose_dt_bounds(&dt_pp0, "at t = 0") {
        return Err(SimError::Config(msg));
    }

    // Step 0: the IC, stamped at time 0 (output index 0 ↔ time 0). Emit before any
    // integration, mirroring `run` / `run_adaptive`.
    state.time = 0.0;
    emit_individual(state, 0, config, sink)?;
    let mut emitted = 1u64;

    // The stepper is owned by the driver (the rung SCHEDULE is the driver's job); its
    // cached accelerations carry across base blocks (the closing kick becomes the next
    // opening kick) even as `dt_base` changes block to block — velocity-Verlet, so no
    // reprime, exactly as `run_adaptive` reuses the cached accel across a dt change.
    // Dispatch the EOS arm behind one `BlockStepper` seam: isothermal keeps the frozen
    // `ActiveSetKdk` byte-path; adiabatic uses the `u`-evolving `ActiveSetKdkThermal`.
    let mut stepper: Box<dyn individual::BlockStepper> = match config.eos {
        ThermalArm::Isothermal => Box::new(individual::ActiveSetKdk::new()),
        ThermalArm::Adiabatic { u_min } => {
            Box::new(individual::ActiveSetKdkThermal::with_u_floor(u_min))
        }
    };

    // Rung diagnostics for the summary (the convergence/momentum gates prove the run
    // genuinely engaged the multi-rung machinery). `seen` bit `r` set ⇒ rung `r` used.
    let mut seen_rungs: u64 = 0;
    let mut total_blocks = 0u64;
    let mut t = 0.0_f64;
    // Star-formation bookkeeping (S4): the SF-call ordinal equals `k` here (one call
    // per output interval — the only place all rungs are synchronized); inert when
    // `sf` is None. Same helper as `run` / `run_adaptive`.
    let mut sf_epoch = 0u64;
    let mut last_sf_time = 0.0_f64;

    for k in 1..=config.n_outputs {
        let t_target = k as f64 * config.output_dt;
        // Relative epsilon so FP wander cannot spawn a zero-length trailing block.
        let eps = 1e-12 * t_target.max(config.output_dt);
        while t < t_target - eps {
            // Re-derive the base dt and rungs from the current per-particle CFL vector
            // (I1 → I2). The bound moves and its spatial spread changes as the gas
            // evolves, so this is recomputed every base block.
            let mut dt_pp = solver.max_stable_dt_per_particle(state);
            // Rebuild the gravity tree ONCE per base block (the driver owns the
            // block-boundary rebuild) whenever a cached mode is active — `hydro-only`
            // tree caching (the shipping speedup: build once vs a fresh octree every
            // fine tick) AND `hydro+gravity`. The frozen cache then serves the fine-tick
            // active walk inside `step_block` at the CURRENT (drifted) positions, with
            // only the far-cell COMs stale (a bounded, convergence-gated approximation).
            // With a non-caching solver this is a no-op and the walk falls back to fresh.
            if config.cache_gravity_tree {
                solver.rebuild_gravity_cache(state);
            }
            // I-grav (`hydro+gravity`): fold the gravitational criterion into the
            // per-particle `dt` so collisionless stars get finite rungs. Reuses the SAME
            // cache just rebuilt (validation guarantees `cache_gravity_tree` here), so
            // |a_grav| (walked over ALL particles at block-start positions ⇒ fresh) is
            // θ/ε-consistent with the fine-tick force by construction.
            if config.subcycle_gravity {
                let mut ag = vec![DVec3::ZERO; state.len()];
                let all: Vec<usize> = (0..state.len()).collect();
                solver.gravity_active_cached(state, &all, &mut ag);
                let ag_mag: Vec<f64> = ag.iter().map(|a| a.length()).collect();
                dt_pp = individual::combined_particle_dt(
                    &dt_pp,
                    &ag_mag,
                    config.softening,
                    config.grav_eta,
                );
            }
            if let Some(msg) = diagnose_dt_bounds(&dt_pp, &format!("mid-run (t = {t})")) {
                return Err(SimError::Config(msg));
            }
            // Base dt = courant·(coarsest finite CFL), capped; then clamp to `remaining`
            // so the block lands exactly on the output time (D3 — the only place all
            // rungs are synchronized). Clamping `dt_base` down re-derives the rungs for
            // the shortened block, which is correct: a shorter base step only pushes
            // particles to coarser rungs, never past their CFL limit.
            let remaining = t_target - t;
            let dt_base =
                individual::base_dt(&dt_pp, config.courant, config.dt_base_cap).min(remaining);
            let mut rungs = individual::assign_rungs(&dt_pp, dt_base, config.courant, config.r_max);
            // Saitoh–Makino limiter (I4b): refine any gas particle more than `n_limit`
            // rungs coarser than a force-coupled neighbour, so a slow particle struck
            // by a shock from a fast neighbour wakes before mis-integrating it. Skipped
            // when non-binding (`n_limit >= r_max` — the constraint is unreachable),
            // which keeps the coupled-pairs gather off the hot path AND leaves the
            // rungs byte-identical to the pure CFL assignment (I4a / fixed-dt disguise).
            if config.n_limit < config.r_max {
                let pairs = solver.coupled_pairs(state);
                individual::limit_rungs(&mut rungs, &pairs, config.n_limit);
            }
            for &r in &rungs {
                seen_rungs |= 1u64 << r;
            }
            stepper.step_block(state, solver, bg, dt_base, &rungs);
            t += dt_base;
            total_blocks += 1;
        }
        // Land exactly on the output time (kill accumulated FP wander before emit).
        t = t_target;
        state.time = t_target;
        // SF fires once, at the synced output time (all rungs consistent, state.time ==
        // t_target set), so any formed star stamps `formation_time = t_target`.
        apply_star_formation(
            state,
            solver,
            config.sf.as_ref(),
            &mut sf_epoch,
            &mut last_sf_time,
        );
        emit_individual(state, k, config, sink)?;
        emitted += 1;
    }

    let max_rung = if seen_rungs == 0 {
        0
    } else {
        63 - seen_rungs.leading_zeros()
    };
    Ok(IndividualSummary {
        run: RunSummary {
            steps: total_blocks,
            final_time: config.n_outputs as f64 * config.output_dt,
            snapshots_emitted: emitted,
        },
        max_rung,
        distinct_rungs: seen_rungs.count_ones() as usize,
        // The dispatched stepper's accumulated positive-`u` floor leak (0 isothermal).
        u_floor_energy: stepper.u_floor_energy(),
    })
}

/// Stamp a header for an individual-run snapshot (output index `k`, time already set
/// on `state`) and hand it to the sink.
fn emit_individual(
    state: &State,
    k: u64,
    config: &IndividualConfig,
    sink: &mut dyn SnapshotSink,
) -> Result<(), SimError> {
    let header = Header::for_state(
        state,
        k,
        config.softening,
        config.rng_seed,
        config.config_hash,
        config.units.as_str(),
    );
    sink.emit(&header, state)
}
