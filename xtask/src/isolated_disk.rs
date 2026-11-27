//! The `isolated-disk` runner's **force-solver seam**, extracted from the binary
//! so the backend choice is unit-testable — the same move `simulate` made for the
//! movie pipeline's gas-gated solver choice (M7c, D6).
//!
//! S0 (`docs/plans/unfurling-argent-arms.md`) measured its whole particle ladder
//! through `isolated-disk`, so the H2 experiment (`docs/HURDLES.md`) has to run
//! through the *same* loop: `galaxy_sim::run` + `LeapfrogKdk` + `DirectorySink`
//! over a Barnes-Hut force field. The only thing H2 changes is what supplies the
//! halo's gravity — 80k live particles, or the analytic field they sample.
//!
//! [`DiskBackend::Rigid`] is that change: `ExternalField::new(BarnesHut, RigidHalo)`
//! over a disk sampled with `n_halo = 0`. The disk realization is untouched by the
//! halo count (`ExponentialDisk::sample` draws disk positions from a seed stream one
//! mix step off the halo's), so the live and rigid arms differ *only* in how the halo
//! pulls — which is exactly the question H2 asks.

use std::path::Path;

use std::str::FromStr;

use galaxy_core::{DVec3, LeapfrogKdk, State, StaticBackground};
use galaxy_ic::{Plummer, RigidHalo};
use galaxy_sim::{run, DirectorySink, RunSummary, SimConfig};
use galaxy_solvers::{BarnesHut, ExternalField};

use crate::{G, THETA};

/// The live halo's density profile (`--halo`). S0b (`unfurling-argent-arms.md`):
/// the cored Plummer halo leaves the inner disk self-gravity-dominated, which is
/// what goes bar-unstable; a cuspy Hernquist halo of the same mass inside 2R_d
/// makes the centre halo-dominated while leaving the outer disk unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HaloProfile {
    /// Cored ρ ∝ (1 + r²/a²)^(−5/2) — S0's baseline.
    Plummer,
    /// Cuspy ρ ∝ 1/(r (r + a)³) — the S0b denser centre.
    Hernquist,
}

impl FromStr for HaloProfile {
    type Err = String;

    /// `plummer` or `hernquist`; anything else is an error naming both.
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "plummer" => Ok(Self::Plummer),
            "hernquist" => Ok(Self::Hernquist),
            other => Err(format!(
                "unknown halo profile `{other}` (expected plummer|hernquist)"
            )),
        }
    }
}

/// One spherical-radius bin of [`radial_force_ratio`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForceRatioBin {
    /// Bin centre radius.
    pub r: f64,
    /// Targets that fell in the bin.
    pub count: usize,
    /// Mean of (inward radial acceleration) / (G M(<r) / r²) over the bin's targets;
    /// `NaN` when the bin is empty.
    pub ratio: f64,
}

/// How much of the analytic spherical pull a force field actually delivers, per
/// spherical-radius bin about the origin.
///
/// For each target `i` with `0 < |pos[i]| < r_max`, the inward radial component
/// `−acc[i]·r̂` is divided by `g_m_enc(r) / r²` (`g_m_enc` returns G·M(<r)); the bins
/// are `n_bins` equal widths over `[0, r_max)`. Tangential acceleration is ignored —
/// a spherical field has none, and the question is only "is the cusp's pull there".
pub fn radial_force_ratio(
    pos: &[DVec3],
    acc: &[DVec3],
    g_m_enc: impl Fn(f64) -> f64,
    n_bins: usize,
    r_max: f64,
) -> Vec<ForceRatioBin> {
    assert_eq!(pos.len(), acc.len(), "one acceleration per target");
    let width = r_max / n_bins as f64;
    let mut sum = vec![0.0_f64; n_bins];
    let mut count = vec![0_usize; n_bins];
    for (&x, &a) in pos.iter().zip(acc) {
        let r = x.length();
        if !(r > 0.0 && r < r_max) {
            continue;
        }
        let k = ((r / width) as usize).min(n_bins - 1);
        let inward = -a.dot(x / r);
        sum[k] += inward / (g_m_enc(r) / (r * r));
        count[k] += 1;
    }
    (0..n_bins)
        .map(|k| ForceRatioBin {
            r: (k as f64 + 0.5) * width,
            count: count[k],
            ratio: if count[k] == 0 {
                f64::NAN
            } else {
                sum[k] / count[k] as f64
            },
        })
        .collect()
}

/// Barnes-Hut accelerations on EVERY particle of `state` as if only the
/// spheroid — halo (`Progenitor(0)`) and bulge (`Progenitor(2)`, S0c) — had mass:
/// the disk particles become massless test points that feel the spheroid and pull
/// on nothing. This isolates the spherical pull the disk IC's rotation curve is
/// built on (whose disk part is a separate, shared spherical-approximation bias)
/// at the disk and bulge positions — the S0b/S0c centre-resolution probe.
/// `state` is not modified.
pub fn spheroid_accelerations(state: &State, eps: f64) -> Vec<DVec3> {
    use galaxy_core::Progenitor;
    accelerations_from(state, eps, |p| p == Progenitor(0) || p == Progenitor(2))
}

/// Barnes-Hut accelerations on EVERY particle as if only the halo
/// (`Progenitor(0)`) had mass. See [`spheroid_accelerations`] for the S0c
/// generalisation that also keeps the bulge massive.
pub fn halo_only_accelerations(state: &State, eps: f64) -> Vec<DVec3> {
    accelerations_from(state, eps, |p| p == galaxy_core::Progenitor(0))
}

/// Barnes-Hut accelerations on every particle with only the particles whose tag
/// passes `massive` keeping their mass.
fn accelerations_from(
    state: &State,
    eps: f64,
    massive: impl Fn(galaxy_core::Progenitor) -> bool,
) -> Vec<DVec3> {
    use galaxy_core::ForceSolver;
    let mut probe = state.clone();
    for (m, p) in probe.mass.iter_mut().zip(&probe.progenitor) {
        if !massive(*p) {
            *m = 0.0;
        }
    }
    let mut acc = vec![DVec3::ZERO; probe.len()];
    BarnesHut::new(G, eps, THETA).accelerations(&probe, &mut acc);
    acc
}

/// Which force field the isolated-disk run integrates under.
///
/// Not a bool pair: `--gpu` and `--rigid-halo` are mutually exclusive (the GPU LBVH
/// solver has no external-field hook), and a rigid halo is meaningless alongside live
/// halo particles. Making the combinations unrepresentable puts the rejection in one
/// place — [`backend_from_flags`] — instead of scattering it through the run loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DiskBackend {
    /// CPU Barnes-Hut over every particle — S0's baseline, the shipped path.
    Cpu,
    /// GPU LBVH (`galaxy_gpu::GpuLbvhFused`) — S2's f32 accuracy probe.
    Gpu,
    /// CPU Barnes-Hut over the live particles **plus** the given Plummer halo as a
    /// rigid analytic external field (H2). Expects `n_halo = 0`.
    Rigid(Plummer),
}

/// Resolve the CLI flags into a backend, rejecting the combinations that would
/// silently do the wrong thing.
///
/// * `--gpu` with `--rigid-halo`: the GPU solver has no external-field hook, so the
///   run would be a bare disk with no halo gravity at all — a spectacular null result
///   that looks like physics.
/// * `--rigid-halo` with live halo particles: the halo mass would be counted twice,
///   once as particles and once as the field.
pub fn backend_from_flags(
    gpu: bool,
    rigid: Option<Plummer>,
    n_halo: usize,
) -> Result<DiskBackend, String> {
    match (gpu, rigid) {
        (true, Some(_)) => Err("--rigid-halo cannot run on the GPU: the LBVH solver \
                                has no external-field hook, so the run would integrate \
                                a bare disk with NO halo gravity at all"
            .to_string()),
        (_, Some(_)) if n_halo != 0 => Err(format!(
            "--rigid-halo replaces the halo particles, so it needs --n-halo 0 \
             (got {n_halo}); keeping both counts the halo mass twice — once as \
             particles, once as the field"
        )),
        (_, Some(h)) => Ok(DiskBackend::Rigid(h)),
        (true, None) => Ok(DiskBackend::Gpu),
        (false, None) => Ok(DiskBackend::Cpu),
    }
}

/// Integrate `state` under `backend` for `cfg`, writing snapshots into `out`.
///
/// `cfg.softening` is the single source of ε: it is both the integrator's softening
/// and the Barnes-Hut solver's, so the two cannot drift apart. `state` is left at its
/// final time.
pub fn run_isolated_disk(
    state: &mut State,
    cfg: &SimConfig,
    backend: DiskBackend,
    out: &Path,
) -> Result<RunSummary, Box<dyn std::error::Error>> {
    std::fs::create_dir_all(out)?;
    let mut integ = LeapfrogKdk::new();
    let bg = StaticBackground;
    let mut sink = DirectorySink::new(out)?;
    let eps = cfg.softening;
    match backend {
        DiskBackend::Cpu => {
            let mut solver = BarnesHut::new(G, eps, THETA);
            Ok(run(state, &mut solver, &mut integ, &bg, cfg, &mut sink)?)
        }
        // S2's accuracy probe: the SAME `run` loop with the GPU LBVH force field
        // swapped in. It pays an upload + readback per force evaluation — residency
        // is exactly what this wrapper lacks — so it answers "does f32 grow the same
        // arms?", never "is the GPU faster?".
        DiskBackend::Gpu => {
            let mut gpu = galaxy_gpu::GpuLbvhFused::new(G, eps, THETA)?;
            Ok(run(state, &mut gpu, &mut integ, &bg, cfg, &mut sink)?)
        }
        // H2's arm: self-gravity of the live (disk-only) particles plus the halo as a
        // rigid analytic field. NOTE that `run` is the FIXED-dt driver — it never
        // consults `ForceSolver::max_stable_dt`, so `RigidHalo`'s `2/ω_max` bound does
        // not protect this path. It does not need to: a Plummer field is finite at its
        // centre, and at the S0 parameters (G = M = a = 1) the central bound is
        // `2/√(4πGρ(0)/3)` = 2.0 against a `dt` of 0.02. `dt` safety here rests where
        // it always has for this runner — S0's 16× refinement convergence study. A
        // cuspy rigid halo would be a different story (`ρ → ∞` ⇒ a bound of zero),
        // which is why this backend takes a `Plummer` and not a `SphericalHalo`.
        DiskBackend::Rigid(halo) => {
            let mut solver = ExternalField::new(BarnesHut::new(G, eps, THETA), RigidHalo(halo));
            Ok(run(state, &mut solver, &mut integ, &bg, cfg, &mut sink)?)
        }
    }
}
