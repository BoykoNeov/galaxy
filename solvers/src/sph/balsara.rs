//! Balsara (1995) shear switch for the Monaghan artificial viscosity.
//!
//! Plain Monaghan viscosity fires on any approaching pair, and in a shearing or
//! differentially-rotating flow half of every particle's neighbours ARE
//! approaching — so a rotating gas disk with no compression at all feels a
//! spurious viscous stress that transports angular momentum inward and heats the
//! gas. Balsara's fix weights the viscosity by how much of the local velocity
//! gradient is compression rather than rotation:
//!
//! ```text
//!   f_i = |∇·v|_i / ( |∇·v|_i + |∇×v|_i + 10⁻⁴ c_s,i / h_i ),   Π_ij → Π_ij · ½(f_i + f_j)
//! ```
//!
//! `f → 1` in a pure compression (shocks keep their full viscosity), `f → 0` in
//! pure shear / rigid rotation. The `10⁻⁴ c/h` floor (GADGET's value) keeps `f`
//! finite where both gradients vanish. The symmetric `½(f_i + f_j)` keeps the
//! pairwise force antisymmetric and central, so momentum and angular momentum
//! stay conserved to roundoff exactly as without the switch.

use galaxy_core::DVec3;

/// Per-particle SPH velocity curl over a gas subset (all slices length
/// `pos.len()`): `∇×v_i = (1/ρ_i) Σ_{j≠i} m_j ∇_i W(r_ij, h_i) × (v_j − v_i)`, the
/// per-target-`h_i` gather twin of [`velocity_divergence`](super::velocity_divergence)
/// (same fixed ascending-index order ⇒ parallel ≡ serial bit-exact).
pub fn velocity_curl(
    pos: &[DVec3],
    vel: &[DVec3],
    mass: &[f64],
    rho: &[f64],
    h: &[f64],
) -> Vec<DVec3> {
    let _ = (pos, vel, mass, rho, h);
    todo!("SPH velocity curl")
}

/// Per-particle Balsara factors `f_i ∈ [0, 1]` (module doc). `cs` is the
/// per-particle sound speed (constant on the isothermal path).
pub fn balsara_factors(
    pos: &[DVec3],
    vel: &[DVec3],
    mass: &[f64],
    rho: &[f64],
    h: &[f64],
    cs: &[f64],
) -> Vec<f64> {
    let _ = (pos, vel, mass, rho, h, cs);
    todo!("Balsara factors")
}
