//! [`GpuLbvhParallel`]: the **parallel** GPU LBVH build stages (plan
//! `resumed-silicon-torrent.md`, G1a) — the scale refinement the M4d/M4e/M4f
//! single-invocation kernels named and deferred.
//!
//! Stub (red): API surface only.

use galaxy_core::DVec3;

use crate::{GpuError, GpuLbvhFlat, GpuLbvhTree, GpuSort};

/// Parallel GPU sort / Karras build + aggregate / DFS flatten, each gated against the CPU
/// references.
pub struct GpuLbvhParallel {
    _private: (),
}

impl GpuLbvhParallel {
    /// Bring up the shared compute device and the parallel pipelines.
    pub fn new() -> Result<Self, GpuError> {
        todo!("G1a: parallel LBVH build stages")
    }

    /// Stable parallel radix sort of `codes` by `(code, index)`.
    pub fn sort(&mut self, codes: &[u32]) -> GpuSort {
        let _ = codes;
        todo!("G1a: parallel radix sort")
    }

    /// Karras topology + level-synchronous bottom-up aggregate over sorted inputs.
    pub fn build(
        &mut self,
        sorted_codes: &[u32],
        sorted_pos: &[DVec3],
        sorted_mass: &[f64],
    ) -> GpuLbvhTree {
        let _ = (sorted_codes, sorted_pos, sorted_mass);
        todo!("G1a: parallel Karras build + aggregate")
    }

    /// [`build`](Self::build) then the level-synchronous DFS flatten + geometry.
    pub fn build_flat(
        &mut self,
        sorted_codes: &[u32],
        sorted_pos: &[DVec3],
        sorted_mass: &[f64],
        order: &[u32],
    ) -> GpuLbvhFlat {
        let _ = (sorted_codes, sorted_pos, sorted_mass, order);
        todo!("G1a: parallel DFS flatten")
    }
}
