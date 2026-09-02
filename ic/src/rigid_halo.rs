//! `RigidHalo<H>`: any [`SphericalHalo`] model as a rigid analytic
//! [`ExternalPotential`] — the halo's smooth `g(r) = −G M(<r)/r² r̂` and `Φ(r)`
//! without sampling a single halo particle.
//!
//! This is the same `G·M(<r)/r²` the disk IC's rotation curve is built on
//! (`ExponentialDisk::circular_velocity`), so a disk sampled with `n_halo = 0`
//! and evolved in `ExternalField::new(solver, RigidHalo(halo))` sits in EXACTLY
//! the potential it was placed in — no cusp-resolution budget (M5f), no halo
//! shot-noise heating (S0), and 2/3 fewer particles for the same disk.

use galaxy_core::{DVec3, ExternalPotential};

use crate::SphericalHalo;

/// A spherical mass model used as a fixed external potential centred on the origin.
#[derive(Clone, Copy, Debug)]
pub struct RigidHalo<H: SphericalHalo>(pub H);

impl<H: SphericalHalo> ExternalPotential for RigidHalo<H> {
    /// `−G M(<r)/r³ · x`; exactly zero at the origin (the enclosed mass vanishes
    /// faster than r² for every model here, and the symmetric limit is 0).
    fn acceleration(&self, pos: DVec3) -> DVec3 {
        let r2 = pos.length_squared();
        if r2 == 0.0 {
            return DVec3::ZERO;
        }
        let r = r2.sqrt();
        pos * (-self.0.g() * self.0.enclosed_mass(r) / (r2 * r))
    }

    fn potential(&self, pos: DVec3) -> f64 {
        self.0.potential(pos.length())
    }

    fn max_stable_dt(&self, _pos: DVec3) -> f64 {
        todo!("tidal-tensor leapfrog bound for a spherical rigid halo")
    }
}
