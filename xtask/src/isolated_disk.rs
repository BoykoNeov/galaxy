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

use galaxy_core::State;
use galaxy_ic::Plummer;
use galaxy_sim::{RunSummary, SimConfig};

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
    let _ = (gpu, rigid, n_halo);
    todo!("backend_from_flags")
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
    let _ = (state, cfg, backend, out);
    todo!("run_isolated_disk")
}
