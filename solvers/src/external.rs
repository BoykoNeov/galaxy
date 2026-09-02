//! `ExternalField<S, P>`: a `ForceSolver` decorator adding a rigid analytic
//! [`ExternalPotential`] on top of a wrapped solver (or on its own, for test
//! particles). See the trait doc in `galaxy_core::traits` for what it is for.
//!
//! Composition is one addition per particle, `acc[i] += field.acceleration(x_i)`,
//! after the inner solver has filled `acc` — so the inner solver's own
//! determinism / bit-exactness discipline carries straight through (the field
//! is a pure function of position, and `+` of the same two values is the same
//! value). The energy diagnostic adds `Σ mᵢ Φ(xᵢ)`, keeping `a = −∇Φ` consistent
//! with the force (gated per model in `galaxy-ic`). The non-force trait methods
//! (coupled pairs, SF fields, the cached-gravity hooks) forward to the inner
//! solver, so an SPH composite wrapped in a rigid halo keeps its individual-
//! timestep and star-formation plumbing intact. The two timestep bounds do NOT
//! simply forward: they take the tighter of the inner solver's limit and the
//! field's own, because a rigid field is a restoring force that can destabilize
//! leapfrog by itself — and in test-particle mode it is the only thing that can
//! constrain `dt` at all.

use galaxy_core::{DVec3, ExternalPotential, ForceSolver, SfFields, State};

/// The tighter of two timestep limits. NOT `f64::min`, which returns the non-NaN
/// operand: a NaN limit means a solver or field could not state its own bound, and
/// swallowing it would hand the run loop a plausible-looking number for a state
/// that has no valid step. It propagates so the driver rejects it loudly.
fn tighter(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.min(b)
    }
}

/// Wrapped solver `S` (self-gravity of the live particles) plus the rigid field
/// `P`. `inner: None` is the **test-particle** mode: no self-gravity at all, every
/// particle moves in `P` alone.
pub struct ExternalField<S: ForceSolver, P: ExternalPotential> {
    /// The live-particle solver, or `None` for test particles.
    pub inner: Option<S>,
    /// The rigid external potential.
    pub field: P,
}

impl<S: ForceSolver, P: ExternalPotential> ExternalField<S, P> {
    /// Self-gravity via `inner` plus the rigid `field`.
    pub fn new(inner: S, field: P) -> Self {
        ExternalField {
            inner: Some(inner),
            field,
        }
    }

    /// Test-particle mode: `field` only, no self-gravity.
    pub fn test_particles(field: P) -> Self {
        ExternalField { inner: None, field }
    }

    /// `acc[i] += field(x_i)` over all rows. Serial by choice: one closed-form
    /// evaluation per particle is negligible next to the force solve, and staying
    /// serial keeps `ExternalField` free of `Sync` bounds on `S`/`P`.
    fn add_field_all(&self, state: &State, acc: &mut [DVec3]) {
        assert_eq!(
            acc.len(),
            state.len(),
            "acc length must match particle count"
        );
        for (a, &x) in acc.iter_mut().zip(&state.pos) {
            *a += self.field.acceleration(x);
        }
    }

    /// `acc[i] += field(x_i)` on the `active` rows only — inactive rows are left
    /// exactly as the inner solver left them (unspecified by the trait contract).
    fn add_field_active(&self, state: &State, active: &[usize], acc: &mut [DVec3]) {
        assert_eq!(
            acc.len(),
            state.len(),
            "acc length must match particle count"
        );
        for &i in active {
            acc[i] += self.field.acceleration(state.pos[i]);
        }
    }
}

impl<S: ForceSolver, P: ExternalPotential> ForceSolver for ExternalField<S, P> {
    fn accelerations(&mut self, state: &State, acc: &mut [DVec3]) {
        match self.inner.as_mut() {
            Some(inner) => inner.accelerations(state, acc),
            None => acc.fill(DVec3::ZERO),
        }
        self.add_field_all(state, acc);
    }

    fn accel_and_dudt(&mut self, state: &State, acc: &mut [DVec3], dudt: &mut [f64]) {
        match self.inner.as_mut() {
            Some(inner) => inner.accel_and_dudt(state, acc, dudt),
            None => {
                acc.fill(DVec3::ZERO);
                dudt.fill(0.0);
            }
        }
        self.add_field_all(state, acc);
    }

    fn accelerations_active(&mut self, state: &State, active: &[usize], acc: &mut [DVec3]) {
        match self.inner.as_mut() {
            Some(inner) => inner.accelerations_active(state, active, acc),
            None => {
                for &i in active {
                    acc[i] = DVec3::ZERO;
                }
            }
        }
        self.add_field_active(state, active, acc);
    }

    fn accel_and_dudt_active(
        &mut self,
        state: &State,
        active: &[usize],
        acc: &mut [DVec3],
        dudt: &mut [f64],
    ) {
        match self.inner.as_mut() {
            Some(inner) => inner.accel_and_dudt_active(state, active, acc, dudt),
            None => {
                for &i in active {
                    acc[i] = DVec3::ZERO;
                    dudt[i] = 0.0;
                }
            }
        }
        self.add_field_active(state, active, acc);
    }

    fn rebuild_gravity_cache(&mut self, state: &State) {
        if let Some(inner) = self.inner.as_mut() {
            inner.rebuild_gravity_cache(state);
        }
    }

    fn gravity_active_cached(&mut self, state: &State, active: &[usize], acc: &mut [DVec3]) {
        match self.inner.as_mut() {
            Some(inner) => inner.gravity_active_cached(state, active, acc),
            None => {
                for &i in active {
                    acc[i] = DVec3::ZERO;
                }
            }
        }
        self.add_field_active(state, active, acc);
    }

    /// Inner potential energy plus `Σ mᵢ Φ_ext(xᵢ)` — the external field's energy
    /// is a one-body term (the rigid mass does no work on itself), summed serially
    /// in index order for reproducibility.
    fn potential_energy(&self, state: &State) -> f64 {
        let inner = self
            .inner
            .as_ref()
            .map_or(0.0, |s| s.potential_energy(state));
        let ext: f64 = state
            .pos
            .iter()
            .zip(&state.mass)
            .map(|(&x, &m)| m * self.field.potential(x))
            .sum();
        inner + ext
    }

    /// The tighter of the inner solver's limit and the field's own. A rigid field
    /// is a restoring force like any other: it can constrain the step, and in
    /// test-particle mode it is the ONLY thing that can. Forwarding blindly to the
    /// inner solver left `dt` unconstrained there.
    fn max_stable_dt(&self, state: &State) -> f64 {
        let inner = self
            .inner
            .as_ref()
            .map_or(f64::INFINITY, |s| s.max_stable_dt(state));
        state
            .pos
            .iter()
            .fold(inner, |acc, &x| tighter(acc, self.field.max_stable_dt(x)))
    }

    /// Row-wise `min` of the inner solver's per-particle limit and the field's at
    /// that row's position — the vector whose `min` is
    /// [`max_stable_dt`](Self::max_stable_dt), as the trait requires.
    fn max_stable_dt_per_particle(&self, state: &State) -> Vec<f64> {
        let mut dt = match self.inner.as_ref() {
            Some(s) => s.max_stable_dt_per_particle(state),
            None => vec![f64::INFINITY; state.len()],
        };
        assert_eq!(
            dt.len(),
            state.len(),
            "per-particle dt length must match particle count"
        );
        for (d, &x) in dt.iter_mut().zip(&state.pos) {
            *d = tighter(*d, self.field.max_stable_dt(x));
        }
        dt
    }

    fn coupled_pairs(&self, state: &State) -> Vec<(usize, usize)> {
        self.inner
            .as_ref()
            .map_or_else(Vec::new, |s| s.coupled_pairs(state))
    }

    fn sf_fields(&self, state: &State) -> SfFields {
        match self.inner.as_ref() {
            Some(s) => s.sf_fields(state),
            None => SfFields {
                rho: vec![0.0; state.len()],
                div_v: vec![0.0; state.len()],
            },
        }
    }
}
