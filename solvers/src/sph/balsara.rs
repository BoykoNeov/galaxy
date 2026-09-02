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
//!
//! Both gradient estimates are per-target-`h_i` gathers in ascending neighbour
//! index (the [`velocity_divergence`](super::velocity_divergence) discipline), so
//! the factors — and therefore the force — are parallel ≡ serial bit-exact.

use galaxy_core::DVec3;
use rayon::prelude::*;

use super::divergence::velocity_divergence;
use super::grid::HashGrid;
use super::kernel::{grad_w, SUPPORT};

/// Per-particle SPH velocity curl over a gas subset (all slices length
/// `pos.len()`): `∇×v_i = (1/ρ_i) Σ_{j≠i} m_j ∇_i W(r_ij, h_i) × (v_j − v_i)` —
/// the SPH gradient rule `∇A_i ≈ Σ_j (m_j/ρ_i)(A_j − A_i) ∇_i W_ij` applied
/// component-wise to the curl, the per-target-`h_i` twin of
/// [`velocity_divergence`](super::velocity_divergence). Rigid rotation `Ω × x`
/// returns `+2Ω` (gated), a radial flow returns exactly zero (every pair's cross
/// product is of parallel vectors).
pub fn velocity_curl(
    pos: &[DVec3],
    vel: &[DVec3],
    mass: &[f64],
    rho: &[f64],
    h: &[f64],
) -> Vec<DVec3> {
    if pos.is_empty() {
        return Vec::new();
    }
    let h_max = h.iter().fold(0.0_f64, |a, &b| a.max(b));
    assert!(
        h_max.is_finite() && h_max > 0.0,
        "velocity_curl needs positive finite smoothing lengths"
    );
    let grid = HashGrid::build(pos, SUPPORT * h_max);
    (0..pos.len())
        .into_par_iter()
        .map(|i| {
            let ngb = grid.neighbours_within(pos, pos[i], SUPPORT * h[i]);
            let mut sum = DVec3::ZERO;
            for &j in &ngb {
                if j == i {
                    continue;
                }
                let gw = grad_w(pos[i] - pos[j], h[i]);
                sum += gw.cross(vel[j] - vel[i]) * mass[j];
            }
            sum / rho[i]
        })
        .collect()
}

/// Per-particle Balsara factors `f_i ∈ [0, 1]` (module doc). `cs` is the
/// per-particle sound speed (constant on the isothermal path). A particle with
/// no velocity gradients at all gets exactly `0` (the floor keeps `0/floor`
/// finite); one in pure compression tends to `1`.
pub fn balsara_factors(
    pos: &[DVec3],
    vel: &[DVec3],
    mass: &[f64],
    rho: &[f64],
    h: &[f64],
    cs: &[f64],
) -> Vec<f64> {
    if pos.is_empty() {
        return Vec::new();
    }
    let div = velocity_divergence(pos, vel, mass, rho, h);
    let curl = velocity_curl(pos, vel, mass, rho, h);
    (0..pos.len())
        .map(|i| {
            let d = div[i].abs();
            let floor = 1e-4 * cs[i] / h[i];
            d / (d + curl[i].length() + floor)
        })
        .collect()
}
