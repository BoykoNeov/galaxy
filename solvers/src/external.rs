//! `ExternalField<S, P>`: a `ForceSolver` decorator adding a rigid analytic
//! [`ExternalPotential`] on top of a wrapped solver (or on its own, for test
//! particles). See the trait doc in `galaxy_core::traits` for what it is for.
//!
//! Composition is one addition per particle, `acc[i] += field.acceleration(x_i)`,
//! after the inner solver has filled `acc` — so the inner solver's own
//! determinism / bit-exactness discipline carries straight through (the field
//! is a pure function of position, and `+` of the same two values is the same
//! value). The energy diagnostic adds `Σ mᵢ Φ(xᵢ)`, keeping `a = −∇Φ` consistent
//! with the force (gated per model in `galaxy-ic`). Every non-force trait method
//! (CFL bounds, coupled pairs, SF fields, the cached-gravity hooks) forwards to
//! the inner solver, so an SPH composite wrapped in a rigid halo keeps its
//! individual-timestep and star-formation plumbing intact.

use galaxy_core::{DVec3, ExternalPotential, ForceSolver, SfFields, State};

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

    fn max_stable_dt(&self, state: &State) -> f64 {
        self.inner
            .as_ref()
            .map_or(f64::INFINITY, |s| s.max_stable_dt(state))
    }

    fn max_stable_dt_per_particle(&self, state: &State) -> Vec<f64> {
        match self.inner.as_ref() {
            Some(s) => s.max_stable_dt_per_particle(state),
            None => vec![f64::INFINITY; state.len()],
        }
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
