//! Isothermal SPH hydrodynamic forces (DESIGN.md M7b).
//!
//! The momentum equation in the symmetric `P/ρ²` form, isothermal EOS
//! `P = c_s²ρ`:
//!
//! ```text
//! a_i = −Σ_j m_j (P_i/ρ_i² + P_j/ρ_j² + Π_ij) ∇_i W̄_ij
//! ```
//!
//! with the **kernel average** symmetrization (D2) `W̄_ij = ½(W(r,h_i)+W(r,h_j))`,
//! so `∇_i W̄_ij = ½(∇W(r_ij,h_i)+∇W(r_ij,h_j))`. This gradient is exactly the
//! negation of `∇_j W̄_ji` and is parallel to `r_ij`, so the pairwise force is
//! antisymmetric (linear momentum) and central (angular momentum) — both
//! conserved to roundoff. `Π_ij` is the Monaghan (1992) artificial viscosity,
//! active only on approach.
//!
//! Like the density path, forces GATHER per target over neighbors in ascending
//! index so the sum associates in a fixed order — the rayon path is bit-exact
//! against the serial one. The grid is built at `SUPPORT·h_max` (global) so no
//! averaged-kernel neighbor (`r < 2·max(h_i,h_j)`) is ever missed.

use galaxy_core::DVec3;
use rayon::prelude::*;

use super::balsara::balsara_factors;
use super::grid::HashGrid;
use super::kernel::{grad_w, SUPPORT};

/// Equation of state selecting the SPH pressure/sound-speed closure (E1b).
/// `Isothermal` is the M7b default; `Adiabatic` evolves the per-particle
/// internal energy `u` (see `State.u`, E1a) via `P=(γ−1)ρu`.
#[derive(Clone, Copy, Debug)]
pub enum Eos {
    /// `P = c_s²ρ`, constant sound speed.
    Isothermal {
        /// Isothermal sound speed `c_s`.
        c_s: f64,
    },
    /// Ideal-gas adiabatic EOS: `P=(γ−1)ρu`, `c_s=√(γ(γ−1)u)`.
    Adiabatic {
        /// Adiabatic index γ (e.g. 5/3 monatomic, 1.4 diatomic).
        gamma: f64,
    },
}

impl Eos {
    /// Per-particle sound speed for internal energy `u`. Isothermal ignores `u`
    /// (constant `c_s`); adiabatic is `√(γ(γ−1)u)`. Single source of the
    /// adiabatic `c_s` formula shared by the force loop (`forces.rs`) and the
    /// CFL path (`cfl.rs`) so the two cannot drift.
    #[inline]
    pub fn sound_speed_of(&self, u: f64) -> f64 {
        match *self {
            Eos::Isothermal { c_s } => c_s,
            Eos::Adiabatic { gamma } => (gamma * (gamma - 1.0) * u).sqrt(),
        }
    }
}

/// SPH force parameters.
#[derive(Clone, Copy, Debug)]
pub struct HydroParams {
    /// Equation of state.
    pub eos: Eos,
    /// Monaghan viscosity linear coefficient α (default 1.0).
    pub alpha: f64,
    /// Monaghan viscosity quadratic coefficient β (default 2.0).
    pub beta: f64,
    /// Regularization ε² in the `μ` denominator (`r² + ε²·h̄²`); default 0.01
    /// keeps `μ` finite for near-coincident approaching pairs.
    pub visc_eps2: f64,
    /// Balsara (1995) shear switch: multiply `Π_ij` by `½(f_i + f_j)` with
    /// `f_i = |∇·v|_i / (|∇·v|_i + |∇×v|_i + 10⁻⁴ c_i/h_i)` (see
    /// [`balsara_factors`](super::balsara_factors)). Off by default — bit-identical
    /// to the pre-switch force. ON is what a differentially-rotating gas disk needs:
    /// plain Monaghan viscosity reads shear as approach and drives a spurious
    /// angular-momentum transport (gas inflow, artificial heating) that the switch
    /// removes while leaving genuine compressions (shocks, `f → 1`) untouched.
    /// CPU-only in v1 — the GPU SPH kernels reject it loud.
    pub balsara: bool,
}

impl Default for HydroParams {
    fn default() -> Self {
        HydroParams {
            eos: Eos::Isothermal { c_s: 1.0 },
            alpha: 1.0,
            beta: 2.0,
            visc_eps2: 0.01,
            balsara: false,
        }
    }
}

impl HydroParams {
    /// The isothermal sound speed. Isothermal-only consumers (`cfl.rs`, GPU
    /// src); per-particle adiabatic `c_s` in the CFL path lands in E4.
    pub fn sound_speed(&self) -> f64 {
        match self.eos {
            Eos::Isothermal { c_s } => c_s,
            Eos::Adiabatic { .. } => {
                panic!(
                    "HydroParams::sound_speed() called on Adiabatic EOS — per-particle c_s is E4"
                )
            }
        }
    }
}

/// Hydro acceleration per particle, rayon over targets. `rho`/`h` are supplied
/// (the density pass ran first); `u` is the per-particle internal energy
/// (ignored on the isothermal path); every slice has length `pos.len()`.
/// Thin wrapper over [`hydro_accel_and_dudt`] dropping `dudt` (E2a) — same
/// code path, so this output stays bit-identical to the pre-E2a function.
pub fn hydro_accelerations(
    pos: &[DVec3],
    vel: &[DVec3],
    mass: &[f64],
    rho: &[f64],
    h: &[f64],
    u: &[f64],
    params: &HydroParams,
) -> Vec<DVec3> {
    hydro_accel_and_dudt_impl(pos, vel, mass, rho, h, u, params, true).0
}

/// Serial twin of [`hydro_accelerations`] for the parallel ≡ serial gate.
pub fn hydro_accelerations_serial(
    pos: &[DVec3],
    vel: &[DVec3],
    mass: &[f64],
    rho: &[f64],
    h: &[f64],
    u: &[f64],
    params: &HydroParams,
) -> Vec<DVec3> {
    hydro_accel_and_dudt_impl(pos, vel, mass, rho, h, u, params, false).0
}

/// Fused acceleration + `du/dt` pass (E2a plumbing, E3 heating): the
/// thermodynamic partner of [`hydro_accelerations`], computed in the SAME
/// neighbor loop as the force.
/// `du_i/dt = Σ_j m_j (term_i + ½·Π_ij)(v_ij·∇_i W̄_ij)` — the PdV work
/// (`term_i` ALONE, the exact energy-conserving partner of the symmetric
/// `P/ρ²` momentum term) plus the Monaghan viscous-heating term `½·Π_ij` (E3),
/// the energy-conserving mate of the momentum viscosity and the entropy source.
/// Returns `(acc, dudt)`; `hydro_accelerations` wraps this and drops `dudt`, so
/// its acceleration output stays bit-identical.
#[allow(clippy::too_many_arguments)]
pub fn hydro_accel_and_dudt(
    pos: &[DVec3],
    vel: &[DVec3],
    mass: &[f64],
    rho: &[f64],
    h: &[f64],
    u: &[f64],
    params: &HydroParams,
) -> (Vec<DVec3>, Vec<f64>) {
    hydro_accel_and_dudt_impl(pos, vel, mass, rho, h, u, params, true)
}

/// Serial twin of [`hydro_accel_and_dudt`] for the parallel ≡ serial gate.
#[allow(clippy::too_many_arguments)]
pub fn hydro_accel_and_dudt_serial(
    pos: &[DVec3],
    vel: &[DVec3],
    mass: &[f64],
    rho: &[f64],
    h: &[f64],
    u: &[f64],
    params: &HydroParams,
) -> (Vec<DVec3>, Vec<f64>) {
    hydro_accel_and_dudt_impl(pos, vel, mass, rho, h, u, params, false)
}

/// Active-subset fused hydro pass (I7 — the individual-timestep efficiency path):
/// compute `(acc, du/dt)` for the `active` targets ONLY, returning a vector
/// aligned to `active` (`result[k]` is the hydro contribution on target
/// `active[k]`). The neighbour grid is built at the GLOBAL `SUPPORT·h_max` over the
/// FULL `h` slice (all gas) exactly as the full pass does, and each active
/// target's gather is the SAME per-target computation as [`hydro_accel_and_dudt`]
/// — so with `active = 0..n` the result is **bit-identical** to the full pass,
/// element for element. Neighbour `rho[j]`/`h[j]` are read from the caller's
/// persistent scratch (the inactive ones are stale — the sole bounded I7
/// approximation; positions `pos` are always exact because the stepper drifts
/// all particles). Every slice has length `pos.len()`.
#[allow(clippy::too_many_arguments)]
pub fn hydro_accel_and_dudt_active(
    pos: &[DVec3],
    vel: &[DVec3],
    mass: &[f64],
    rho: &[f64],
    h: &[f64],
    u: &[f64],
    params: &HydroParams,
    active: &[usize],
) -> Vec<(DVec3, f64)> {
    if pos.is_empty() {
        return Vec::new();
    }
    let ctx = HydroCtx::new(pos, vel, mass, rho, h, u, params);
    // `force_one` is a pure per-target function (no cross-target coupling), so the
    // ordered rayon collect is bit-identical to the full pass at each active index.
    active.par_iter().map(|&i| ctx.force_one(i)).collect()
}

/// Per-EOS pressure closure, precomputed once in [`HydroCtx::new`] (never per
/// neighbour). Isothermal stores `cs2 = c_s²` and `c_s`; adiabatic stores γ and
/// the per-particle sound speeds `c_s,i = √(γ(γ−1)uᵢ)`.
enum HydroEos {
    Isothermal { cs2: f64, c_s: f64 },
    Adiabatic { gamma: f64, cs: Vec<f64> },
}

/// Shared setup for the SPH force / du-dt gather: the neighbour grid (built at the
/// global `SUPPORT·h_max`) and per-EOS pressure data, plus the borrowed inputs. A
/// per-target [`force_one`](Self::force_one) restricted to any subset produces
/// **bit-identical** `(acc, du/dt)` to the full pass — the grid and EOS data are
/// independent of the active set, and the gather reads only positions, velocities,
/// and the (persistent) ρ/h scratch. Both the full impl (over `0..n`) and
/// [`hydro_accel_and_dudt_active`] (over the active subset) run through it, so the
/// two paths cannot drift.
///
/// NOTE (E1b scope guard): the isothermal arm is kept textually EQUIVALENT to the
/// pre-E1b implementation (same `cs2`, same per-pair op order; the shared `c_bar`
/// is `c_s` exactly on the isothermal branch) so byte-identity is structural — see
/// the frozen-bits regression test.
struct HydroCtx<'a> {
    pos: &'a [DVec3],
    vel: &'a [DVec3],
    mass: &'a [f64],
    rho: &'a [f64],
    h: &'a [f64],
    u: &'a [f64],
    params: &'a HydroParams,
    h_max: f64,
    grid: HashGrid,
    eos: HydroEos,
    /// Balsara factors `f_i` when `params.balsara` is on (one extra div/curl
    /// gather over ALL gas per call — also on the active path, where it is the
    /// correct-but-unreduced choice; a persistent per-particle `f` scratch is the
    /// named I7 refinement). `None` = the pre-switch force, textually untouched.
    balsara: Option<Vec<f64>>,
}

impl<'a> HydroCtx<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        pos: &'a [DVec3],
        vel: &'a [DVec3],
        mass: &'a [f64],
        rho: &'a [f64],
        h: &'a [f64],
        u: &'a [f64],
        params: &'a HydroParams,
    ) -> Self {
        let n = pos.len();
        let h_max = h.iter().fold(0.0_f64, |a, &b| a.max(b));
        assert!(
            h_max.is_finite() && h_max > 0.0,
            "hydro_accelerations needs positive finite smoothing lengths"
        );
        // Gather at the GLOBAL max support (not per-target 2·h_i): the averaged
        // kernel W̄ = ½(W(h_i)+W(h_j)) is nonzero for r < 2·max(h_i,h_j), so a pair
        // with 2h_i < r < 2h_j contributes force to BOTH i and j. Querying only
        // 2·h_i would give i's force to j but not j's to i — Newton's third law and
        // momentum conservation would break. So this radius is load-bearing, not
        // just a "don't miss a neighbor" convenience.
        //
        // PERF (flagged for M7c): under a wide adaptive-h range (a
        // centrally-concentrated gas disk/merger) h_max is a far-outskirts value, so
        // this global-radius gather goes quadratic — the same trap the M7d density
        // deposition hit. The bit-exactness-preserving fix is the M7d scatter-by-
        // plane template: gather at 2·h_i, then SCATTER each pair's contribution to
        // both i and j over the h_j-reach in ascending index. Deferred: the M7b
        // shock tube has near-uniform h (h_max ≈ h_typical), so it stays cheap here.
        let grid = HashGrid::build(pos, SUPPORT * h_max);

        let eos = match params.eos {
            Eos::Isothermal { c_s } => HydroEos::Isothermal {
                cs2: c_s * c_s,
                c_s,
            },
            Eos::Adiabatic { gamma } => HydroEos::Adiabatic {
                gamma,
                // `sound_speed_of` is the shared adiabatic c_s formula (also used by
                // cfl.rs) — bit-identical to the inlined `√(γ(γ−1)u)` it replaced.
                cs: (0..n).map(|k| params.eos.sound_speed_of(u[k])).collect(),
            },
        };

        let balsara = params.balsara.then(|| {
            let cs: Vec<f64> = match &eos {
                HydroEos::Isothermal { c_s, .. } => vec![*c_s; n],
                HydroEos::Adiabatic { cs, .. } => cs.clone(),
            };
            balsara_factors(pos, vel, mass, rho, h, &cs)
        });

        HydroCtx {
            pos,
            vel,
            mass,
            rho,
            h,
            u,
            params,
            h_max,
            grid,
            eos,
            balsara,
        }
    }

    /// `term_k = P_k/ρ_k²`: `cs2/ρ_k` (isothermal) or `(γ−1)u_k/ρ_k` (adiabatic).
    #[inline]
    fn term(&self, k: usize) -> f64 {
        match &self.eos {
            HydroEos::Isothermal { cs2, .. } => cs2 / self.rho[k],
            HydroEos::Adiabatic { gamma, .. } => (gamma - 1.0) * self.u[k] / self.rho[k],
        }
    }

    /// Viscosity mean sound speed `c̄`: the constant `c_s` (isothermal) or the
    /// pair average `½(c_s,i+c_s,j)` (adiabatic).
    #[inline]
    fn c_bar(&self, i: usize, j: usize) -> f64 {
        match &self.eos {
            HydroEos::Isothermal { c_s, .. } => *c_s,
            HydroEos::Adiabatic { cs, .. } => 0.5 * (cs[i] + cs[j]),
        }
    }

    /// Acceleration + du/dt on target `i`: gather neighbours in ascending index
    /// (fixed order ⇒ parallel ≡ serial bit-exact), sum the symmetric pressure
    /// term and Monaghan viscosity against the exactly-negated grad-average.
    /// `dudt_i` accumulates the PdV work ALONE (`term_i`, not `term_i+term_j+visc`)
    /// — the exact energy-conserving partner of the symmetric momentum term — plus
    /// the ½·Π viscous-heating partner (E3); it reuses `v_ij`/`grad_avg` already
    /// computed for the accel sum, so accel's ops/order are untouched.
    fn force_one(&self, i: usize) -> (DVec3, f64) {
        let (pos, vel, mass, rho, h, params) =
            (self.pos, self.vel, self.mass, self.rho, self.h, self.params);
        let xi = pos[i];
        let term_i = self.term(i);
        let ngb = self.grid.neighbours_within(pos, xi, SUPPORT * self.h_max);
        let mut a = DVec3::ZERO;
        let mut dudt_i = 0.0;
        for &j in &ngb {
            if j == i {
                continue;
            }
            let r_ij = xi - pos[j];
            let r = r_ij.length();
            // W̄ = ½(W(h_i)+W(h_j)); ∇_j W̄_ji is the exact negation of this.
            let grad_avg = (grad_w(r_ij, h[i]) + grad_w(r_ij, h[j])) * 0.5;
            let term_j = self.term(j);
            // Monaghan artificial viscosity, active only on approach.
            let v_ij = vel[i] - vel[j];
            let vr = v_ij.dot(r_ij);
            let visc = if vr < 0.0 {
                let h_bar = 0.5 * (h[i] + h[j]);
                let rho_bar = 0.5 * (rho[i] + rho[j]);
                let mu = h_bar * vr / (r * r + params.visc_eps2 * h_bar * h_bar);
                let c_bar = self.c_bar(i, j);
                let pi_ij = (-params.alpha * c_bar * mu + params.beta * mu * mu) / rho_bar;
                // Balsara switch: the symmetric ½(f_i+f_j) keeps Π_ij = Π_ji, so the
                // pair force stays antisymmetric and central (momentum gates hold).
                match &self.balsara {
                    Some(f) => pi_ij * (0.5 * (f[i] + f[j])),
                    None => pi_ij,
                }
            } else {
                0.0
            };
            let coeff = term_i + term_j + visc;
            // a_i += −m_j·coeff·∇_i W̄. Structured so the equal-mass pair term is the
            // exact negation of particle j's (coeff bit-identical by commutativity,
            // grad_avg exactly negated).
            a += grad_avg * (-mass[j] * coeff);
            // du_i/dt = Σ_j m_j (term_i + ½·Π_ij)(v_ij·∇W̄): PdV work + the
            // viscous-heating partner (E3), ≥ 0 on approach (the entropy source).
            dudt_i += mass[j] * (term_i + 0.5 * visc) * v_ij.dot(grad_avg);
        }
        (a, dudt_i)
    }
}

#[allow(clippy::too_many_arguments)]
fn hydro_accel_and_dudt_impl(
    pos: &[DVec3],
    vel: &[DVec3],
    mass: &[f64],
    rho: &[f64],
    h: &[f64],
    u: &[f64],
    params: &HydroParams,
    parallel: bool,
) -> (Vec<DVec3>, Vec<f64>) {
    let n = pos.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let ctx = HydroCtx::new(pos, vel, mass, rho, h, u, params);
    if parallel {
        (0..n).into_par_iter().map(|i| ctx.force_one(i)).unzip()
    } else {
        (0..n).map(|i| ctx.force_one(i)).unzip()
    }
}
