//! `RigidHalo<H>`: any [`SphericalHalo`] model as a rigid analytic
//! [`ExternalPotential`] — the halo's smooth `g(r) = −G M(<r)/r² r̂` and `Φ(r)`
//! without sampling a single halo particle.

use galaxy_core::{DVec3, ExternalPotential};

use crate::SphericalHalo;

/// A spherical mass model used as a fixed external potential centred on the origin.
#[derive(Clone, Copy, Debug)]
pub struct RigidHalo<H: SphericalHalo>(pub H);

impl<H: SphericalHalo> ExternalPotential for RigidHalo<H> {
    fn acceleration(&self, pos: DVec3) -> DVec3 {
        let _ = pos;
        todo!("RigidHalo acceleration")
    }
    fn potential(&self, pos: DVec3) -> f64 {
        let _ = pos;
        todo!("RigidHalo potential")
    }
}
