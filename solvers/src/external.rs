//! `ExternalField<S, P>`: a `ForceSolver` decorator adding a rigid analytic
//! [`ExternalPotential`] on top of a wrapped solver (or on its own, for test
//! particles). See the trait doc in `galaxy_core::traits` for what it is for.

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
        let _ = (inner, field);
        todo!("ExternalField::new")
    }

    /// Test-particle mode: `field` only, no self-gravity.
    pub fn test_particles(field: P) -> Self {
        let _ = field;
        todo!("ExternalField::test_particles")
    }
}

impl<S: ForceSolver, P: ExternalPotential> ForceSolver for ExternalField<S, P> {
    fn accelerations(&mut self, state: &State, acc: &mut [DVec3]) {
        let _ = (state, acc);
        todo!()
    }
    fn potential_energy(&self, state: &State) -> f64 {
        let _ = state;
        todo!()
    }
    fn sf_fields(&self, state: &State) -> SfFields {
        let _ = state;
        todo!()
    }
}
