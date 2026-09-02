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

    /// `2/ω_max` from the tidal tensor. For a spherical model the eigenvectors are
    /// radial and tangential (the latter doubly degenerate), so the eigenvalues are
    /// closed forms of the SAME `M(<r)` and `ρ(r)` the force is built from:
    ///
    /// ```text
    /// λ_t = Φ'(r)/r  = G M(<r)/r³            (tangential, the circular Ω²)
    /// λ_r = Φ''(r)   = 4πGρ(r) − 2G M(<r)/r³ (radial)
    /// ```
    ///
    /// `λ_r` goes negative outside a core (tidal stretching — no oscillation, hence
    /// no bound), so only positive eigenvalues count. At `r = 0` both collapse to the
    /// cored limit `4πGρ(0)/3`, which is finite for Plummer and `+∞` for a `1/r`
    /// cusp — so a cusp centre returns `dt = 0` on its own, no special case.
    fn max_stable_dt(&self, pos: DVec3) -> f64 {
        let g = self.0.g();
        let r = pos.length();
        let omega2 = if r == 0.0 {
            // Cored limit: a uniform-density centre is an isotropic harmonic
            // oscillator with λ = 4πGρ(0)/3 in every direction. `M(<r)/r³` is 0/0
            // here, so the density form is the only one that survives.
            4.0 * std::f64::consts::PI * g * self.0.density(0.0) / 3.0
        } else {
            let lambda_t = g * self.0.enclosed_mass(r) / (r * r * r);
            let lambda_r = 4.0 * std::f64::consts::PI * g * self.0.density(r) - 2.0 * lambda_t;
            // NOT `f64::max`, which returns the non-NaN operand: a NaN eigenvalue
            // must not be hidden behind its healthy neighbour.
            if lambda_r.is_nan() {
                f64::NAN
            } else {
                lambda_r.max(lambda_t)
            }
        };
        if omega2 > 0.0 {
            2.0 / omega2.sqrt() // `+∞` curvature (a cusp centre) ⇒ exactly 0
        } else if omega2.is_nan() {
            // A model that cannot state its own curvature must not claim a bound;
            // NaN propagates so the run loop rejects it loudly.
            f64::NAN
        } else {
            // No positive eigenvalue: nothing oscillates, so nothing destabilizes.
            f64::INFINITY
        }
    }
}
