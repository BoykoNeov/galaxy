//! [`GpuResidentLeapfrog`]: GPU-**resident** leapfrog stepping (DESIGN M4i) — keeping particle
//! *state* on the GPU across integrator steps, the payoff M4h's single-device fuse unlocked.
//!
//! ## What residency buys, and what it costs
//! [`crate::GpuLbvhFused`] (M4h) fused the whole LBVH build+traverse onto one device in one
//! submit, but still **uploads state and reads back accel every `accelerations` call** — one
//! CPU↔GPU round-trip per force evaluation. `GpuResidentLeapfrog` closes that loop: `pos`, `vel`,
//! `mass`, and `acc` live in GPU storage buffers *across* steps, the kick/drift arithmetic runs
//! on the device, and nothing crosses the bus until an explicit [`snapshot`](Self::snapshot).
//! `bodies` (xyz=pos, w=mass) — already the traversal's input — doubles as the resident position
//! buffer, so the force pipeline reads state in place.
//!
//! Residency is *not* a throughput speedup (the M4h serial stages — sort, aggregate, flatten — are
//! unchanged and still dominate); it removes the per-step sync points, the point of residency.
//! **Batching** then drops the per-*submit* overhead on top (M4k): [`step`](Self::step) is the
//! one-submit minimum-latency path, while [`step_many`](Self::step_many) coalesces up to
//! [`MAX_BATCH`](Self::MAX_BATCH) steps into a single encoder/submit — regrouping encoders without
//! touching the arithmetic, so the trajectory is bit-identical to stepping one at a time.
//!
//! ## Position precision: double-single accumulation (M4j)
//! The host-driven path ([`galaxy_core::LeapfrogKdk`] + a solver) keeps **authoritative
//! positions in f64** and re-narrows to f32 only to feed the GPU force kernel each step. WGSL has
//! no portable `f64`, so the resident path instead carries positions as a **double-single**
//! (`hi + lo`, an unevaluated pair of f32s ≈ 46-bit mantissa): the [drift kernel](DRIFT_SHADER)
//! accumulates `pos += vel*dt` with a compensated two-sum, so the small per-step increment is no
//! longer lost into the growing coordinate's f32 ulp. `hi` is `bodies.xyz` — the force pipeline
//! still reads only that f32, so build/traverse and their gates are untouched; the force *itself*
//! stays f32 (mirroring the existing f32-force / f64-energy note). `upload` splits the f64 input
//! into `hi + lo` and `snapshot` sums them back, so the full f64 precision reaches the host. This
//! is the M4i precision follow-up DESIGN deferred; velocity remains plain f32 (DS is
//! position-only). The remaining M4i throughput follow-up — **batching K steps into one submit** —
//! landed as M4k (see [`step_many`](Self::step_many)).
//!
//! ## Not a `ForceSolver`
//! The [`galaxy_core::ForceSolver`] interface is host-state-in / accel-out — fundamentally
//! incompatible with keeping state resident. So this is its own type with an
//! `upload → step* → snapshot` lifecycle, exactly as DESIGN "Remaining M4+" anticipated.

use bytemuck::{Pod, Zeroable};

use galaxy_core::{DVec3, Species, State};
use galaxy_solvers::sph::{DensityConfig, HydroParams};

use crate::fused_core::{bg_entry, storage_entry, uniform_entry, FusedCore};
use crate::GpuError;

/// Workgroup width for the per-particle kick/drift/reset kernels.
const WG: u32 = 256;

/// `NO_PARENT` = `u32::MAX`, the root sentinel the aggregate walk stops on. The reset kernel
/// re-writes every `parent` slot to this each force evaluation (see [`galaxy_solvers::NO_PARENT`]).
const NO_PARENT_LIT: &str = "4294967295u";

/// Re-seed `idx_a` (iota) and `parent` (`NO_PARENT`) on the GPU each force evaluation — the
/// on-device equivalent of the fused solver's per-call host `write_buffer`s, so no state leaves
/// the device between steps. `parent` needs the `NO_PARENT` pre-fill because the Karras build only
/// writes children's parent slots (never the root's), and the aggregate walk stops on it.
fn reset_shader() -> String {
    format!(
        r#"
struct Params {{ n: u32, dt: f32, half_dt: f32, pad: u32 }};
@group(0) @binding(0) var<uniform>             params: Params;
@group(0) @binding(1) var<storage, read_write> idx_a:  array<u32>;
@group(0) @binding(2) var<storage, read_write> parent: array<u32>;

@compute @workgroup_size(256)
fn reset(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let k = gid.x;
    let total = 2u * params.n - 1u;
    if (k >= total) {{ return; }}
    if (k < params.n) {{ idx_a[k] = k; }}
    parent[k] = {NO_PARENT_LIT};
}}
"#
    )
}

/// Leapfrog half-kick: `vel.xyz += accel.xyz * half_dt`, preserving `vel.w`.
const KICK_SHADER: &str = r#"
struct Params { n: u32, dt: f32, half_dt: f32, pad: u32 };
@group(0) @binding(0) var<uniform>             params: Params;
@group(0) @binding(1) var<storage, read_write> vel:    array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       accel:  array<vec4<f32>>;

@compute @workgroup_size(256)
fn kick(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n) { return; }
    let v = vel[i];
    vel[i] = vec4<f32>(v.xyz + accel[i].xyz * params.half_dt, v.w);
}
"#;

/// Leapfrog drift with **double-single** (float-float) position accumulation: `pos += vel*dt`
/// carried as an unevaluated `hi + lo` f32 pair, so the small per-step increment is not lost into
/// the growing coordinate's ulp (the f32-accumulation precision cost DESIGN M4i deferred). `hi`
/// lives in `bodies.xyz` (also the force pipeline's input — forces read only the f32 `hi`, so
/// build/traverse are untouched); `lo` lives in the resident `pos_lo.xyz`. `bodies.w` (= mass) is
/// preserved.
///
/// Each step folds the single-f32 increment `d = vel*dt` into `(hi, lo)` with a compensated add:
/// Knuth `two_sum(hi, d) → (s, err)` recovers the rounding error `hi + d` loses, `err += lo` folds
/// in the carried low part, then `quick_two_sum(s, err) → (hi', lo')` renormalizes so `|lo'| ≤
/// ½ulp(hi')`. That normalization is load-bearing: it makes the f64 snapshot↔upload round-trip a
/// bit-exact identity, which is what keeps the M4i faithful/residency gate exact.
///
/// ## Defeating f32 reassociation (the `ax`/bitcast barriers)
/// Both error-free transforms rely on IEEE non-associativity, and consumer-GPU f32 compilers
/// reassociate by default — which collapses the compensation to *exactly zero* (measured on the
/// Vulkan test adapter: without barriers the DS result is bit-identical to a plain-f32 running
/// sum). Two folds do the damage: `two_sum`'s `s - hi → d` (value-dependent) and `s - (s - hi) →
/// hi` **and** `quick_two_sum`'s `(s + e) - s → e` (both value-*independent* identities that hold
/// for any operand). `ax(x) = bitcast<f32>(bitcast<u32>(x))` is a value-preserving round-trip that
/// is opaque to the FP optimizer, forcing the true IEEE-rounded intermediate. `s`, `bb` and
/// `hi_new` must **all** be laundered — laundering only `s` leaves the value-independent folds
/// intact and the error term still vanishes. `d` is also isolated in its own `let` so no `a*b+c`
/// remains to contract into an fma. **Caveat:** GPU emulated-double is driver-dependent; the M4j
/// gate proves this on the test adapter, not universally.
const DRIFT_SHADER: &str = r#"
struct Params { n: u32, dt: f32, half_dt: f32, barrier: u32 };
@group(0) @binding(0) var<uniform>             params: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<vec4<f32>>; // xyz=pos hi, w=mass
@group(0) @binding(2) var<storage, read>       vel:    array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> pos_lo: array<vec4<f32>>; // xyz=pos lo

// Value-preserving optimization barrier: XOR the bits with `params.barrier`, a uniform the host
// pins to 0. Because it is a runtime uniform (not a compile-time constant), the compiler cannot
// prove the XOR is identity, so it cannot fold `bitcast(bitcast(x) ^ barrier)` back to `x` — this
// forces the real IEEE-rounded value and blocks the additive reassociation that would otherwise
// collapse the two-sum. (A plain `bitcast<f32>(bitcast<u32>(x))` round-trip was *not* enough:
// naga folds it away, and the DS result stayed bit-identical to a plain-f32 sum on the Vulkan
// adapter.) `barrier` occupies the params slot the kick/drift/reset uniform already carried as pad.
fn ax(v: vec3<f32>, barrier: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(bitcast<vec3<u32>>(v) ^ vec3<u32>(barrier));
}

@compute @workgroup_size(256)
fn drift(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n) { return; }
    let m = params.barrier;
    let b = bodies[i];
    let hi = b.xyz;
    let lo = pos_lo[i].xyz;
    let d = vel[i].xyz * params.dt;            // isolated f32 increment (no fma to contract)
    // Knuth two_sum(hi, d) -> (s, err): err is the exact rounding error of hi + d. s and bb are
    // laundered so neither `s - hi` nor `s - bb` reassociates to a closed form.
    let s = ax(hi + d, m);
    let bb = ax(s - hi, m);
    let err = (hi - (s - bb)) + (d - bb);
    // Fold the carried low part, then renormalize via quick_two_sum(s, e) (|s| >= |e|). hi_new is
    // laundered so `hi_new - s` does not reassociate to `e`.
    let e = err + lo;
    let hi_new = ax(s + e, m);
    let lo_new = e - (hi_new - s);
    bodies[i] = vec4<f32>(hi_new, b.w);
    pos_lo[i] = vec4<f32>(lo_new, 0.0);
}
"#;

/// Uniform for the kick/drift/reset kernels: particle count + this step's `dt` / `half_dt`.
/// `reset` reads only `.n`; `kick` reads `.half_dt`; `drift` reads `.dt` and `.barrier`. `barrier`
/// is pinned to 0 and used only by drift's double-single `ax` optimization barrier (an XOR mask
/// the compiler can't fold because it's a runtime uniform); it reuses the old padding slot.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StepParams {
    n: u32,
    dt: f32,
    half_dt: f32,
    barrier: u32,
}

/// Resident-owned resources (the resident velocity + double-single position low-part buffers, the
/// readback buffers, and the kick/drift/reset bind groups). Rebuilt when [`FusedCore`] grows. The
/// position *high* part is [`FusedCore`]'s `bodies` (shared with the force pipeline); `pos_lo` is
/// resident-only and holds the low half of each coordinate's `hi + lo` double-single.
struct ResidentResources {
    vel: wgpu::Buffer,
    pos_lo: wgpu::Buffer,
    pos_readback: wgpu::Buffer,
    pos_lo_readback: wgpu::Buffer,
    vel_readback: wgpu::Buffer,
    reset_bg: wgpu::BindGroup,
    kick_bg: wgpu::BindGroup,
    drift_bg: wgpu::BindGroup,
    capacity: usize,
}

/// Gather the gas subset off the resident `bodies`/`vel` buffers into the compact,
/// interleaved-f32 layout the SPH density/hydro kernels expect. `bodies.xyz` is the
/// double-single *hi* limb (the same f32 position the gravity force reads — D1: SPH is
/// f32 anyway); `bodies.w` is mass; `vel.xyz` is the resident velocity. One invocation
/// per gas particle; unique gas indices ⇒ no scatter race. This is the resident analogue
/// of the CPU composite's `gas.iter().map(|&i| state.pos[i])` compaction. Velocity feeds
/// the hydro viscosity term (G5b); density (G5a) reads only `gas_pos`/`gas_mass`.
const GATHER_GAS_SHADER: &str = r#"
struct GParams { n_gas: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform>             gp:       GParams;
@group(0) @binding(1) var<storage, read>       bodies:   array<vec4<f32>>; // xyz=pos hi, w=mass
@group(0) @binding(2) var<storage, read>       vel:      array<vec4<f32>>; // xyz=velocity
@group(0) @binding(3) var<storage, read>       gas_idx:  array<u32>;
@group(0) @binding(4) var<storage, read_write> gas_pos:  array<f32>;       // 3*n_gas interleaved
@group(0) @binding(5) var<storage, read_write> gas_vel:  array<f32>;       // 3*n_gas interleaved
@group(0) @binding(6) var<storage, read_write> gas_mass: array<f32>;       // n_gas

@compute @workgroup_size(256)
fn gather_gas(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= gp.n_gas) { return; }
    let g = gas_idx[k];
    let b = bodies[g];
    gas_pos[3u * k]      = b.x;
    gas_pos[3u * k + 1u] = b.y;
    gas_pos[3u * k + 2u] = b.z;
    gas_mass[k]          = b.w;
    let v = vel[g];
    gas_vel[3u * k]      = v.x;
    gas_vel[3u * k + 1u] = v.y;
    gas_vel[3u * k + 2u] = v.z;
}
"#;

/// Pack the three per-gas scalars `[mass, ρ, h]` interleaved into the single `scalars`
/// buffer the reused G3 hydro WGSL expects (its 8-storage-buffer packing). `gas_mass` is
/// the gather output; `ρ`/`h` are the resident density outputs. One invocation per gas
/// particle. Must match `sph_hydro`'s `mass_of`/`rho_of`/`h_of` accessors.
const PACK_SCALARS_SHADER: &str = r#"
struct PParams { n_gas: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform>             pp:       PParams;
@group(0) @binding(1) var<storage, read>       gas_mass: array<f32>;   // n_gas
@group(0) @binding(2) var<storage, read>       rho:      array<f32>;   // n_gas
@group(0) @binding(3) var<storage, read>       h:        array<f32>;   // n_gas
@group(0) @binding(4) var<storage, read_write> scalars:  array<f32>;   // 3*n_gas [mass, ρ, h]

@compute @workgroup_size(256)
fn pack_scalars(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= pp.n_gas) { return; }
    scalars[3u * k]      = gas_mass[k];
    scalars[3u * k + 1u] = rho[k];
    scalars[3u * k + 2u] = h[k];
}
"#;

/// Scatter-add the resident hydro force `gas_acc` (compact gas order) into the GAS rows
/// of the full-N `accel` buffer, AFTER the gravity traverse has written it. Each gas
/// particle owns a unique global index, so the read-modify-write on `accel[gas_idx[k]]`
/// is race-free (no two invocations touch the same row). `accel.w` (unused) is preserved.
/// This is the resident analogue of the CPU composite's `acc[i] += a_hydro[k]`.
const SCATTER_GAS_SHADER: &str = r#"
struct SParams { n_gas: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform>             sp:       SParams;
@group(0) @binding(1) var<storage, read>       gas_idx:  array<u32>;         // n_gas
@group(0) @binding(2) var<storage, read>       gas_acc:  array<f32>;         // 3*n_gas interleaved
@group(0) @binding(3) var<storage, read_write> accel:    array<vec4<f32>>;   // N

@compute @workgroup_size(256)
fn scatter_gas(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= sp.n_gas) { return; }
    let g = gas_idx[k];
    let a = accel[g];
    accel[g] = vec4<f32>(
        a.x + gas_acc[3u * k],
        a.y + gas_acc[3u * k + 1u],
        a.z + gas_acc[3u * k + 2u],
        a.w,
    );
}
"#;

/// On-device min-reduction over the per-gas CFL `dt_out` → the single `min_dt[0]` (GPU-SPH
/// G5c). ONE workgroup: each of the 256 threads grid-strides over `dt_out` folding into a
/// per-thread min, then a shared-memory tree reduce leaves `min_i dt_i` in `min_dt[0]`. No
/// double-single barrier is needed — unlike the M4j drift two-sum (which the f32 optimizer
/// collapsed to zero), `min` merely SELECTS one input, so `min(min(a,b),c) == min(a,min(b,c))`
/// bit-for-bit for any tree order, and `dt_i > 0` finite ⇒ no NaN to make it order-dependent.
/// This is the "no-readback" min: only `min_dt[0]` crosses the bus, never the N-vector the
/// CPU G4 path folded host-side. Lanes past `n_gas` keep the `F32_MAX` seed, which `min`
/// ignores; `n_gas == 0` never dispatches (the host returns `+∞`).
const REDUCE_MIN_SHADER: &str = r#"
struct RParams { n: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform>             rp:      RParams;
@group(0) @binding(1) var<storage, read>       dt_in:   array<f32>;   // n
@group(0) @binding(2) var<storage, read_write> min_out: array<f32>;   // 1

const WG_RED: u32 = 256u;
const F32_MAX: f32 = 3.40282347e38;  // seed: any real dt_i (finite, > 0) is smaller
var<workgroup> scratch: array<f32, 256>;

@compute @workgroup_size(256)
fn reduce_min(@builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    var local = F32_MAX;
    var i = t;
    loop {
        if (i >= rp.n) { break; }
        local = min(local, dt_in[i]);
        i = i + WG_RED;
    }
    scratch[t] = local;
    workgroupBarrier();
    // Tree reduce; `stride` is uniform so every thread hits each barrier the same number of
    // times (the `t < stride` guard is INSIDE the loop, the barrier OUTSIDE it).
    var stride = WG_RED / 2u;
    loop {
        if (stride == 0u) { break; }
        if (t < stride) {
            scratch[t] = min(scratch[t], scratch[t + stride]);
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (t == 0u) { min_out[0] = scratch[0]; }
}
"#;

/// Uniform carrying just the gas count (padded to 16 bytes) — shared by the gather, pack,
/// scatter, AND reduce-min kernels (all one-invocation-per-gas passes, or the reduction,
/// that need only `n_gas`; its `{n_gas, _pad[3]}` layout matches the reduce `RParams`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GatherParams {
    n_gas: u32,
    _pad: [u32; 3],
}

/// Resident SPH per-upload resources. Only the buffers a later pass re-touches (or a
/// snapshot copies out) are kept as fields: `rho`/`h` (density outputs, copied out by
/// [`Sph::snapshot`]), `gas_acc` (the hydro force, copied out by
/// [`Sph::snapshot_gas_accel`] and read by the scatter), their readbacks, and the six
/// bind groups. The gather/grid/scalar intermediates (`gas_idx`/`gas_pos`/`gas_vel`/
/// `gas_mass`/`scalars` + both grids' `slot_count`/`cursor`/`cell_start`/`sorted_idx`)
/// are **not** stored — each is bound into a bind group, and a wgpu bind group retains
/// its resources for its own lifetime, so they live exactly as long as these bind groups
/// (the same idiom as [`crate::fused_core`]'s `FusedResources`).
struct SphResources {
    rho: wgpu::Buffer,
    h: wgpu::Buffer,
    gas_acc: wgpu::Buffer,
    rho_readback: wgpu::Buffer,
    h_readback: wgpu::Buffer,
    gas_acc_readback: wgpu::Buffer,
    // CFL (G5c): the per-gas `dt_out` and the single on-device-reduced `min_dt`, plus their
    // readbacks. `min_dt_readback` is 1 element — the "no-readback" min transfers only it.
    dt_out: wgpu::Buffer,
    min_dt: wgpu::Buffer,
    dt_readback: wgpu::Buffer,
    min_dt_readback: wgpu::Buffer,
    gather_bg: wgpu::BindGroup,
    density_bg: wgpu::BindGroup,
    pack_bg: wgpu::BindGroup,
    // Build and force share one bind group (identical bindings + hydro grid), as G3 does.
    hydro_bg: wgpu::BindGroup,
    scatter_bg: wgpu::BindGroup,
    // CFL build + per-target pass share one bind group (its own grid, cell = SUPPORT·h_max);
    // reduce_bg folds `dt_out` → `min_dt`.
    cfl_bg: wgpu::BindGroup,
    reduce_bg: wgpu::BindGroup,
}

/// Resident isothermal-SPH state carried by a stepper in **gas mode** (via
/// [`GpuResidentLeapfrog::new_with_sph`]). Holds the config, the full pipeline set built
/// on [`FusedCore`]'s device (gather → density build/root-find → pack scalars → hydro
/// build/force → scatter), the fixed-size uniform buffers, and the lazily-sized
/// [`SphResources`]. The resident analogue of the CPU composite
/// [`galaxy_solvers::sph::GravitySph`] — minus the `h_hint` warm-start, which the
/// seed-independent GPU root-find does not need (G2). The density stages reuse the G2
/// WGSL and the hydro stages the G3 WGSL, both verbatim (one source of truth).
struct Sph {
    hydro: HydroParams,
    density: DensityConfig,
    gather_pl: wgpu::ComputePipeline,
    build_pl: wgpu::ComputePipeline,
    density_pl: wgpu::ComputePipeline,
    pack_pl: wgpu::ComputePipeline,
    hydro_build_pl: wgpu::ComputePipeline,
    hydro_force_pl: wgpu::ComputePipeline,
    scatter_pl: wgpu::ComputePipeline,
    // CFL (G5c): build (shared grid `build`) + per-target `cfl_main`, both the G4 `sph_cfl`
    // WGSL verbatim, plus the resident-only `reduce_min` for the on-device no-readback min.
    cfl_build_pl: wgpu::ComputePipeline,
    cfl_main_pl: wgpu::ComputePipeline,
    reduce_pl: wgpu::ComputePipeline,
    gather_bgl: wgpu::BindGroupLayout,
    density_bgl: wgpu::BindGroupLayout,
    pack_bgl: wgpu::BindGroupLayout,
    hydro_bgl: wgpu::BindGroupLayout,
    scatter_bgl: wgpu::BindGroupLayout,
    cfl_bgl: wgpu::BindGroupLayout,
    reduce_bgl: wgpu::BindGroupLayout,
    gather_params_buf: wgpu::Buffer,
    density_params_buf: wgpu::Buffer,
    hydro_params_buf: wgpu::Buffer,
    cfl_params_buf: wgpu::Buffer,
    // Global gather radius = SUPPORT·h_max frozen at upload (from the density calibration).
    // The CFL pass reuses it as its grid `cell`/`radius`, exactly as the hydro force does —
    // so the same frozen-h_max G6 precondition applies (contraction over-covers = safe).
    frozen_radius: f64,
    res: Option<SphResources>,
}

/// Map a resident f32 readback buffer, block, and copy out the first `count` scalars.
fn map_read_f32(device: &wgpu::Device, readback: &wgpu::Buffer, count: usize) -> Vec<f32> {
    let bytes = (count * std::mem::size_of::<f32>()) as u64;
    let slice = readback.slice(..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("gpu poll failed");
    rx.recv()
        .expect("map channel closed")
        .expect("gpu buffer map failed");
    let data = slice.get_mapped_range();
    let out = bytemuck::cast_slice::<u8, f32>(&data)[..count].to_vec();
    drop(data);
    readback.unmap();
    out
}

impl Sph {
    /// Build the gather + density (build / adaptive-h) pipelines on the resident
    /// [`FusedCore`] device. Reuses the G2 density WGSL verbatim
    /// (`DENSITY_DECLS + GRID_HELPERS_WGSL + DENSITY_KERNELS`) so the root-find is one
    /// source of truth with the standalone [`crate::GpuDensity`].
    fn new(device: &wgpu::Device, hydro: HydroParams, density: DensityConfig) -> Self {
        let module = |label: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let gather_mod = module("resident-sph-gather", GATHER_GAS_SHADER);
        let density_src = format!(
            "{}{}{}",
            crate::sph_density::DENSITY_DECLS,
            crate::sph_grid::GRID_HELPERS_WGSL,
            crate::sph_density::DENSITY_KERNELS,
        );
        let density_mod = module("resident-sph-density", &density_src);
        let pack_mod = module("resident-sph-pack", PACK_SCALARS_SHADER);
        // Hydro: the G3 `sph_hydro` WGSL VERBATIM (DECLS + shared grid helpers + kernels),
        // so the resident force is one source of truth with the standalone `GpuHydro`.
        let hydro_src = format!(
            "{}{}{}",
            crate::sph_hydro::HYDRO_DECLS,
            crate::sph_grid::GRID_HELPERS_WGSL,
            crate::sph_hydro::HYDRO_KERNELS,
        );
        let hydro_mod = module("resident-sph-hydro", &hydro_src);
        let scatter_mod = module("resident-sph-scatter", SCATTER_GAS_SHADER);
        // CFL: the G4 `sph_cfl` WGSL VERBATIM (DECLS + shared grid helpers + kernels), so the
        // resident stable-dt is one source of truth with the standalone `GpuCfl`.
        let cfl_src = format!(
            "{}{}{}",
            crate::sph_cfl::CFL_DECLS,
            crate::sph_grid::GRID_HELPERS_WGSL,
            crate::sph_cfl::CFL_KERNELS,
        );
        let cfl_mod = module("resident-sph-cfl", &cfl_src);
        let reduce_mod = module("resident-sph-reduce-min", REDUCE_MIN_SHADER);

        let bgl = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        // gather: 0 uniform, 1 bodies(r), 2 vel(r), 3 gas_idx(r), 4 gas_pos(rw),
        // 5 gas_vel(rw), 6 gas_mass(rw)
        let gather_bgl = bgl(
            "resident-sph-gather-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        );
        // density (build + root-find share it): 0 uniform, 1 pos(r), 2 mass(r),
        // 3 slot_count(rw), 4 cursor(rw), 5 cell_start(rw), 6 sorted_idx(rw), 7 h_io(rw),
        // 8 rho_out(rw) — matches DENSITY_DECLS.
        let density_bgl = bgl(
            "resident-sph-density-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        );
        // pack: 0 uniform, 1 gas_mass(r), 2 rho(r), 3 h(r), 4 scalars(rw)
        let pack_bgl = bgl(
            "resident-sph-pack-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        );
        // hydro (build + force share it): 0 uniform, 1 pos(r), 2 vel(r), 3 scalars(r),
        // 4 slot_count(rw), 5 cursor(rw), 6 cell_start(rw), 7 sorted_idx(rw), 8 acc_out(rw)
        // — matches HYDRO_DECLS (its 8-storage packing).
        let hydro_bgl = bgl(
            "resident-sph-hydro-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        );
        // scatter: 0 uniform, 1 gas_idx(r), 2 gas_acc(r), 3 accel(rw)
        let scatter_bgl = bgl(
            "resident-sph-scatter-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        );
        // cfl (build + per-target share it): matches CFL_DECLS — 0 uniform, 1 pos(r), 2 vel(r),
        // 3 h(r), 4 slot_count(rw), 5 cursor(rw), 6 cell_start(rw), 7 sorted_idx(rw), 8 dt_out(rw).
        let cfl_bgl = bgl(
            "resident-sph-cfl-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        );
        // reduce-min: 0 uniform (n_gas), 1 dt_in(r), 2 min_out(rw)
        let reduce_bgl = bgl(
            "resident-sph-reduce-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        );

        let pipeline = |label: &str,
                        layout: &wgpu::BindGroupLayout,
                        module: &wgpu::ShaderModule,
                        entry: &str| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let gather_pl = pipeline(
            "resident-sph-gather",
            &gather_bgl,
            &gather_mod,
            "gather_gas",
        );
        let build_pl = pipeline("resident-sph-build", &density_bgl, &density_mod, "build");
        let density_pl = pipeline(
            "resident-sph-density",
            &density_bgl,
            &density_mod,
            "density_adaptive",
        );
        let pack_pl = pipeline("resident-sph-pack", &pack_bgl, &pack_mod, "pack_scalars");
        // Hydro build reuses the shared grid `build` entry (from GRID_HELPERS_WGSL); force
        // is the G3 `hydro_main`. Both bound against the hydro layout / hydro grid.
        let hydro_build_pl = pipeline("resident-sph-hydro-build", &hydro_bgl, &hydro_mod, "build");
        let hydro_force_pl = pipeline(
            "resident-sph-hydro-force",
            &hydro_bgl,
            &hydro_mod,
            "hydro_main",
        );
        let scatter_pl = pipeline(
            "resident-sph-scatter",
            &scatter_bgl,
            &scatter_mod,
            "scatter_gas",
        );
        // CFL build reuses the shared grid `build`; per-target is the G4 `cfl_main`. Both bound
        // against the cfl layout / cfl grid (its own, cell = SUPPORT·h_max).
        let cfl_build_pl = pipeline("resident-sph-cfl-build", &cfl_bgl, &cfl_mod, "build");
        let cfl_main_pl = pipeline("resident-sph-cfl-main", &cfl_bgl, &cfl_mod, "cfl_main");
        let reduce_pl = pipeline(
            "resident-sph-reduce-min",
            &reduce_bgl,
            &reduce_mod,
            "reduce_min",
        );

        let uniform_buf = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let gather_params_buf = uniform_buf(
            "resident-sph-gather-params",
            std::mem::size_of::<GatherParams>() as u64,
        );
        let density_params_buf = uniform_buf(
            "resident-sph-density-params",
            std::mem::size_of::<crate::sph_density::Params>() as u64,
        );
        let hydro_params_buf = uniform_buf(
            "resident-sph-hydro-params",
            std::mem::size_of::<crate::sph_hydro::Params>() as u64,
        );
        let cfl_params_buf = uniform_buf(
            "resident-sph-cfl-params",
            std::mem::size_of::<crate::sph_cfl::Params>() as u64,
        );

        Sph {
            hydro,
            density,
            gather_pl,
            build_pl,
            density_pl,
            pack_pl,
            hydro_build_pl,
            hydro_force_pl,
            scatter_pl,
            cfl_build_pl,
            cfl_main_pl,
            reduce_pl,
            gather_bgl,
            density_bgl,
            pack_bgl,
            hydro_bgl,
            scatter_bgl,
            cfl_bgl,
            reduce_bgl,
            gather_params_buf,
            density_params_buf,
            hydro_params_buf,
            cfl_params_buf,
            frozen_radius: 0.0,
            res: None,
        }
    }

    /// (Re)allocate the SPH buffers, write both uniforms + the gas map, and rebuild the
    /// gather/density bind groups referencing the current `bodies`. Called from
    /// [`GpuResidentLeapfrog::upload`] in gas mode with `gas_idx` non-empty.
    ///
    /// Allocated fresh every upload (not lazily grown): the gather bind group references
    /// `bodies`, which can be reallocated independently of the gas count when the total N
    /// grows, so a cached bind group could point at a stale buffer. Upload is rare (once
    /// per run / per re-IC), so a per-upload realloc of ~10 small buffers is negligible —
    /// the per-*step* SPH path touches none of this.
    // Args are the three resident core buffers the SPH bind groups reference (bodies/vel/
    // accel) plus the gas map + host positions; bundling them into a struct would only move
    // the plumbing without clarifying it.
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bodies: &wgpu::Buffer,
        vel: &wgpu::Buffer,
        accel: &wgpu::Buffer,
        gas_idx: &[usize],
        gas_pos_host: &[DVec3],
    ) {
        let n_gas = gas_idx.len();
        let table_size = crate::sph_density::table_size_for(n_gas);

        queue.write_buffer(
            &self.gather_params_buf,
            0,
            bytemuck::bytes_of(&GatherParams {
                n_gas: n_gas as u32,
                _pad: [0; 3],
            }),
        );
        // Density seed params (h_seed / h_cap / grid cell) fixed at upload from the initial
        // gas positions. Two distinct staleness stories, only the first fully settled:
        //   • h_seed / h_cap staleness is BENIGN — the bracket expands 64 doublings / 60
        //     halvings, so a stale seed only costs iterations, never the root (seed-
        //     independence, G2). Validated here at/near the primed config.
        //   • The grid `cell` is a residency-specific artifact: the standalone GpuDensity
        //     recomputes it each call to keep the median walk span ~2–3, so freezing it lets
        //     the span drift as the global gas scale evolves. Merger CONTRACTION (the dominant
        //     direction) makes the frozen cell stale-large ⇒ smaller span ⇒ the safe direction;
        //     uniform EXPANSION grows the span toward MAX_SPAN and then clips (undercount). The
        //     wide-h tail clips in BOTH paths (that part is shared D4, not this artifact).
        // Correct at/near the primed config (gated in G5a); per-step behavior over a stepped
        // run is gated in G5b — if drift shows, an on-GPU gas-bbox reduction recomputes `cell`
        // (the same reduction G5c's no-readback CFL min needs).
        let dparams = crate::sph_density::density_params(
            gas_pos_host,
            self.density.n_ngb,
            self.density.h_tol_rel,
        );
        queue.write_buffer(&self.density_params_buf, 0, bytemuck::bytes_of(&dparams));
        // Placeholder hydro params — the load-bearing `radius`/`cell` (= SUPPORT·h_max) is
        // only known after the density calibration submit, so [`set_hydro_radius`] rewrites
        // this uniform before the prime. The placeholder uses the density cell (SUPPORT·
        // h_seed); it is never consumed (calibration runs density only, not the hydro build).
        queue.write_buffer(
            &self.hydro_params_buf,
            0,
            bytemuck::bytes_of(&self.hydro_params(n_gas, dparams.cell as f64)),
        );

        let store = wgpu::BufferUsages::STORAGE;
        let cdst = wgpu::BufferUsages::COPY_DST;
        let csrc = wgpu::BufferUsages::COPY_SRC;
        let mapread = wgpu::BufferUsages::MAP_READ;
        let mk = |label: &str, count: usize, elem: usize, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (count * elem) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let f32sz = std::mem::size_of::<f32>();
        let u32sz = std::mem::size_of::<u32>();
        let ts = table_size as usize;
        let gas_idx_buf = mk("resident-sph-gas-idx", n_gas, u32sz, store | cdst);
        let gas_pos = mk("resident-sph-gas-pos", 3 * n_gas, f32sz, store);
        let gas_vel = mk("resident-sph-gas-vel", 3 * n_gas, f32sz, store);
        let gas_mass = mk("resident-sph-gas-mass", n_gas, f32sz, store);
        // Density grid (cell = SUPPORT·h_seed) — G5a-verbatim.
        let slot_count = mk("resident-sph-slot-count", ts, u32sz, store);
        let cursor = mk("resident-sph-cursor", ts, u32sz, store);
        let cell_start = mk("resident-sph-cell-start", ts + 1, u32sz, store);
        let sorted_idx = mk("resident-sph-sorted-idx", n_gas, u32sz, store);
        let rho = mk("resident-sph-rho", n_gas, f32sz, store | csrc);
        let h = mk("resident-sph-h", n_gas, f32sz, store | csrc);
        // Hydro inputs/grid (cell = SUPPORT·h_max) + force output. Separate grid from
        // density's (different cell) — see the module doc / the D4 gather-radius note.
        let scalars = mk("resident-sph-scalars", 3 * n_gas, f32sz, store);
        let h_slot_count = mk("resident-sph-h-slot-count", ts, u32sz, store);
        let h_cursor = mk("resident-sph-h-cursor", ts, u32sz, store);
        let h_cell_start = mk("resident-sph-h-cell-start", ts + 1, u32sz, store);
        let h_sorted_idx = mk("resident-sph-h-sorted-idx", n_gas, u32sz, store);
        let gas_acc = mk("resident-sph-gas-acc", 3 * n_gas, f32sz, store | csrc);
        // CFL grid (own, cell = SUPPORT·h_max — same as hydro's but separate, per G5c) + the
        // per-target `dt_out` and the single reduced `min_dt`.
        let cfl_slot_count = mk("resident-sph-cfl-slot-count", ts, u32sz, store);
        let cfl_cursor = mk("resident-sph-cfl-cursor", ts, u32sz, store);
        let cfl_cell_start = mk("resident-sph-cfl-cell-start", ts + 1, u32sz, store);
        let cfl_sorted_idx = mk("resident-sph-cfl-sorted-idx", n_gas, u32sz, store);
        let dt_out = mk("resident-sph-dt-out", n_gas, f32sz, store | csrc);
        let min_dt = mk("resident-sph-min-dt", 1, f32sz, store | csrc);
        let rho_readback = mk("resident-sph-rho-readback", n_gas, f32sz, cdst | mapread);
        let h_readback = mk("resident-sph-h-readback", n_gas, f32sz, cdst | mapread);
        let gas_acc_readback = mk(
            "resident-sph-gas-acc-readback",
            3 * n_gas,
            f32sz,
            cdst | mapread,
        );
        let dt_readback = mk("resident-sph-dt-readback", n_gas, f32sz, cdst | mapread);
        let min_dt_readback = mk("resident-sph-min-dt-readback", 1, f32sz, cdst | mapread);

        let gi: Vec<u32> = gas_idx.iter().map(|&i| i as u32).collect();
        queue.write_buffer(&gas_idx_buf, 0, bytemuck::cast_slice(&gi));

        let gather_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resident-sph-gather-bg"),
            layout: &self.gather_bgl,
            entries: &[
                bg_entry(0, &self.gather_params_buf),
                bg_entry(1, bodies),
                bg_entry(2, vel),
                bg_entry(3, &gas_idx_buf),
                bg_entry(4, &gas_pos),
                bg_entry(5, &gas_vel),
                bg_entry(6, &gas_mass),
            ],
        });
        let density_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resident-sph-density-bg"),
            layout: &self.density_bgl,
            entries: &[
                bg_entry(0, &self.density_params_buf),
                bg_entry(1, &gas_pos),
                bg_entry(2, &gas_mass),
                bg_entry(3, &slot_count),
                bg_entry(4, &cursor),
                bg_entry(5, &cell_start),
                bg_entry(6, &sorted_idx),
                bg_entry(7, &h),
                bg_entry(8, &rho),
            ],
        });
        let pack_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resident-sph-pack-bg"),
            layout: &self.pack_bgl,
            entries: &[
                bg_entry(0, &self.gather_params_buf), // n_gas
                bg_entry(1, &gas_mass),
                bg_entry(2, &rho),
                bg_entry(3, &h),
                bg_entry(4, &scalars),
            ],
        });
        // Build + force share this bind group (identical bindings; the hydro grid).
        let hydro_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resident-sph-hydro-bg"),
            layout: &self.hydro_bgl,
            entries: &[
                bg_entry(0, &self.hydro_params_buf),
                bg_entry(1, &gas_pos),
                bg_entry(2, &gas_vel),
                bg_entry(3, &scalars),
                bg_entry(4, &h_slot_count),
                bg_entry(5, &h_cursor),
                bg_entry(6, &h_cell_start),
                bg_entry(7, &h_sorted_idx),
                bg_entry(8, &gas_acc),
            ],
        });
        let scatter_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resident-sph-scatter-bg"),
            layout: &self.scatter_bgl,
            entries: &[
                bg_entry(0, &self.gather_params_buf), // n_gas
                bg_entry(1, &gas_idx_buf),
                bg_entry(2, &gas_acc),
                bg_entry(3, accel),
            ],
        });
        // CFL build + per-target share this bind group (its own grid). pos/vel/h are the
        // resident gather + density outputs; `dt_out` is the per-target result.
        let cfl_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resident-sph-cfl-bg"),
            layout: &self.cfl_bgl,
            entries: &[
                bg_entry(0, &self.cfl_params_buf),
                bg_entry(1, &gas_pos),
                bg_entry(2, &gas_vel),
                bg_entry(3, &h),
                bg_entry(4, &cfl_slot_count),
                bg_entry(5, &cfl_cursor),
                bg_entry(6, &cfl_cell_start),
                bg_entry(7, &cfl_sorted_idx),
                bg_entry(8, &dt_out),
            ],
        });
        let reduce_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resident-sph-reduce-bg"),
            layout: &self.reduce_bgl,
            entries: &[
                bg_entry(0, &self.gather_params_buf), // n_gas (== RParams.n)
                bg_entry(1, &dt_out),
                bg_entry(2, &min_dt),
            ],
        });

        self.res = Some(SphResources {
            rho,
            h,
            gas_acc,
            rho_readback,
            h_readback,
            gas_acc_readback,
            dt_out,
            min_dt,
            dt_readback,
            min_dt_readback,
            gather_bg,
            density_bg,
            pack_bg,
            hydro_bg,
            scatter_bg,
            cfl_bg,
            reduce_bg,
        });
    }

    /// Build the hydro [`Params`](crate::sph_hydro::Params) uniform for `n_gas` gas
    /// particles at a global gather `radius` (= `SUPPORT·h_max`). The grid `cell` equals
    /// the radius so the centered hydro walk spans ≈2 cells (G3's invariant). `n`/
    /// `table_mask` mirror the density grid's sizing (same `table_size_for`); the physics
    /// fields come from [`self.hydro`](HydroParams).
    fn hydro_params(&self, n_gas: usize, radius: f64) -> crate::sph_hydro::Params {
        let table_size = crate::sph_density::table_size_for(n_gas);
        let cell = radius.max(1e-12);
        crate::sph_hydro::Params {
            n: n_gas as u32,
            table_mask: table_size - 1,
            cell: cell as f32,
            radius: radius as f32,
            sound_speed: self.hydro.sound_speed() as f32,
            alpha: self.hydro.alpha as f32,
            beta: self.hydro.beta as f32,
            visc_eps2: self.hydro.visc_eps2 as f32,
        }
    }

    /// Rewrite the hydro-params uniform with the calibrated global gather radius
    /// `SUPPORT·h_max` (from the density prime's `h`), fixing the frozen hydro grid at
    /// upload. No realloc / no bind-group rebuild — the bind groups reference the stable
    /// `hydro_params_buf`. See the frozen-`cell` caveat in [`prepare`](Self::prepare)
    /// (contraction over-covers = safe; expansion under-covers, gated in G5b).
    fn set_hydro_radius(&mut self, queue: &wgpu::Queue, n_gas: usize, h_max: f64) {
        let radius = crate::sph_hydro::SUPPORT * h_max;
        queue.write_buffer(
            &self.hydro_params_buf,
            0,
            bytemuck::bytes_of(&self.hydro_params(n_gas, radius)),
        );
        // Freeze the CFL grid radius too — same global gather radius the hydro force uses, so
        // the CFL pass sees every force-coupled neighbor (the G5c global-`SUPPORT·h_max` note).
        self.frozen_radius = radius;
    }

    /// A one-invocation-per-item compute pass over the given pipeline + bind group.
    fn dispatch(
        enc: &mut wgpu::CommandEncoder,
        label: &str,
        pipeline: &wgpu::ComputePipeline,
        bg: &wgpu::BindGroup,
        groups: u32,
    ) {
        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        p.set_pipeline(pipeline);
        p.set_bind_group(0, bg, &[]);
        p.dispatch_workgroups(groups, 1, 1);
    }

    /// Append the resident SPH **density** stages onto `enc`: gather gas (pos/vel/mass) off
    /// `bodies`/`vel`, build the gas grid (cell = SUPPORT·h_seed), root-find (ρ, h). Left
    /// resident for the hydro force. Each stage is its own compute pass, so wgpu inserts the
    /// read-after-write barriers between them. This is the whole force evaluation during the
    /// upload calibration submit (which only needs `h` to fix the hydro radius).
    fn encode_density(&self, enc: &mut wgpu::CommandEncoder, n_gas: usize) {
        let res = self
            .res
            .as_ref()
            .expect("sph resources prepared before encode");
        let wide = (n_gas as u32).div_ceil(WG);
        Self::dispatch(
            enc,
            "resident-sph-gather",
            &self.gather_pl,
            &res.gather_bg,
            wide,
        );
        Self::dispatch(
            enc,
            "resident-sph-build",
            &self.build_pl,
            &res.density_bg,
            1,
        );
        Self::dispatch(
            enc,
            "resident-sph-density",
            &self.density_pl,
            &res.density_bg,
            wide,
        );
    }

    /// Append the resident SPH **hydro** stages onto `enc` (after [`encode_density`] has left
    /// (ρ, h) resident): pack `[mass, ρ, h]` into `scalars`, build the gas grid at the frozen
    /// SUPPORT·h_max cell, compute the symmetric-P/ρ² + Monaghan force per target → `gas_acc`
    /// (left resident, NOT yet scattered). The force WGSL is the G3 `sph_hydro` text verbatim.
    fn encode_hydro(&self, enc: &mut wgpu::CommandEncoder, n_gas: usize) {
        let res = self
            .res
            .as_ref()
            .expect("sph resources prepared before encode");
        let wide = (n_gas as u32).div_ceil(WG);
        Self::dispatch(enc, "resident-sph-pack", &self.pack_pl, &res.pack_bg, wide);
        Self::dispatch(
            enc,
            "resident-sph-hydro-build",
            &self.hydro_build_pl,
            &res.hydro_bg,
            1,
        );
        Self::dispatch(
            enc,
            "resident-sph-hydro-force",
            &self.hydro_force_pl,
            &res.hydro_bg,
            wide,
        );
    }

    /// Append the resident **scatter-add** onto `enc`: fold `gas_acc` into the gas rows of
    /// `accel` (bound in the scatter group). MUST be encoded after the gravity traverse has
    /// written `accel` (wgpu honors encode order) and after [`encode_hydro`]. Unique gas
    /// indices ⇒ the read-modify-write is race-free.
    fn encode_scatter(&self, enc: &mut wgpu::CommandEncoder, n_gas: usize) {
        let res = self
            .res
            .as_ref()
            .expect("sph resources prepared before encode");
        let wide = (n_gas as u32).div_ceil(WG);
        Self::dispatch(
            enc,
            "resident-sph-scatter",
            &self.scatter_pl,
            &res.scatter_bg,
            wide,
        );
    }

    /// Copy resident gas (ρ, h) to the host. Caller submits nothing else in between; the
    /// last force evaluation left them resident.
    fn snapshot(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        n_gas: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let res = self
            .res
            .as_ref()
            .expect("sph resources prepared before snapshot");
        let bytes = (n_gas * std::mem::size_of::<f32>()) as u64;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("resident-sph-density-readback"),
        });
        enc.copy_buffer_to_buffer(&res.rho, 0, &res.rho_readback, 0, bytes);
        enc.copy_buffer_to_buffer(&res.h, 0, &res.h_readback, 0, bytes);
        queue.submit([enc.finish()]);
        let rho = map_read_f32(device, &res.rho_readback, n_gas);
        let h = map_read_f32(device, &res.h_readback, n_gas);
        (rho, h)
    }

    /// Copy the resident **pre-scatter** hydro force `gas_acc` (3·n_gas interleaved) to the
    /// host as `DVec3`s in gas order. The last force evaluation left it resident; the scatter
    /// reads but does not overwrite it, so this is the pure hydro force even after a full step.
    fn snapshot_gas_accel(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        n_gas: usize,
    ) -> Vec<DVec3> {
        let res = self
            .res
            .as_ref()
            .expect("sph resources prepared before snapshot");
        let bytes = (3 * n_gas * std::mem::size_of::<f32>()) as u64;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("resident-sph-gas-accel-readback"),
        });
        enc.copy_buffer_to_buffer(&res.gas_acc, 0, &res.gas_acc_readback, 0, bytes);
        queue.submit([enc.finish()]);
        let flat = map_read_f32(device, &res.gas_acc_readback, 3 * n_gas);
        flat.as_chunks::<3>()
            .0
            .iter()
            .map(|c| DVec3::new(c[0] as f64, c[1] as f64, c[2] as f64))
            .collect()
    }

    /// Write the CFL uniform (G4 [`sph_cfl::Params`](crate::sph_cfl::Params) layout): grid
    /// `cell`/`radius` = the frozen `SUPPORT·h_max`, isothermal `sound_speed`, and the runtime
    /// `c_cfl`. `n`/`table_mask` mirror the density grid's sizing (same `table_size_for`).
    fn write_cfl_params(&self, queue: &wgpu::Queue, n_gas: usize, c_cfl: f64) {
        let table_size = crate::sph_density::table_size_for(n_gas);
        let cell = self.frozen_radius.max(1e-12);
        let p = crate::sph_cfl::Params {
            n: n_gas as u32,
            table_mask: table_size - 1,
            cell: cell as f32,
            radius: self.frozen_radius as f32,
            sound_speed: self.hydro.sound_speed() as f32,
            c_cfl: c_cfl as f32,
            _pad0: 0.0,
            _pad1: 0.0,
        };
        queue.write_buffer(&self.cfl_params_buf, 0, bytemuck::bytes_of(&p));
    }

    /// Append the CFL per-target pass onto `enc`: build the CFL grid (own, cell = SUPPORT·
    /// h_max) over the resident `gas_pos`, then `cfl_main` computes `dt_i = C_cfl·h_i/v_sig,i`
    /// into `dt_out`. Reads the (pos, vel, h) the last force evaluation left resident.
    fn encode_cfl(&self, enc: &mut wgpu::CommandEncoder, n_gas: usize) {
        let res = self
            .res
            .as_ref()
            .expect("sph resources prepared before encode");
        let wide = (n_gas as u32).div_ceil(WG);
        Self::dispatch(
            enc,
            "resident-sph-cfl-build",
            &self.cfl_build_pl,
            &res.cfl_bg,
            1,
        );
        Self::dispatch(
            enc,
            "resident-sph-cfl-main",
            &self.cfl_main_pl,
            &res.cfl_bg,
            wide,
        );
    }

    /// Append the on-device min-reduction onto `enc`: fold `dt_out` → `min_dt[0]` in ONE
    /// workgroup (no readback of the N-vector). Encoded after [`encode_cfl`](Self::encode_cfl).
    fn encode_reduce_min(&self, enc: &mut wgpu::CommandEncoder) {
        let res = self
            .res
            .as_ref()
            .expect("sph resources prepared before encode");
        Self::dispatch(
            enc,
            "resident-sph-reduce-min",
            &self.reduce_pl,
            &res.reduce_bg,
            1,
        );
    }

    /// Run CFL + the on-device min reduction, then copy back ONLY the single `min_dt`. The
    /// per-gas `dt_out` never crosses the bus — this is the no-readback stable-dt bound.
    fn snapshot_min_dt(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        n_gas: usize,
        c_cfl: f64,
    ) -> f64 {
        self.write_cfl_params(queue, n_gas, c_cfl);
        let res = self
            .res
            .as_ref()
            .expect("sph resources prepared before snapshot");
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("resident-sph-cfl-min-readback"),
        });
        self.encode_cfl(&mut enc, n_gas);
        self.encode_reduce_min(&mut enc);
        enc.copy_buffer_to_buffer(
            &res.min_dt,
            0,
            &res.min_dt_readback,
            0,
            std::mem::size_of::<f32>() as u64,
        );
        queue.submit([enc.finish()]);
        map_read_f32(device, &res.min_dt_readback, 1)[0] as f64
    }

    /// Run CFL and copy back the per-gas `dt_out` vector (the G5c per-target gate surface).
    fn snapshot_dt_vec(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        n_gas: usize,
        c_cfl: f64,
    ) -> Vec<f64> {
        self.write_cfl_params(queue, n_gas, c_cfl);
        let res = self
            .res
            .as_ref()
            .expect("sph resources prepared before snapshot");
        let bytes = (n_gas * std::mem::size_of::<f32>()) as u64;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("resident-sph-cfl-dt-readback"),
        });
        self.encode_cfl(&mut enc, n_gas);
        enc.copy_buffer_to_buffer(&res.dt_out, 0, &res.dt_readback, 0, bytes);
        queue.submit([enc.finish()]);
        map_read_f32(device, &res.dt_readback, n_gas)
            .into_iter()
            .map(|x| x as f64)
            .collect()
    }
}

/// Gas-subset density readback (the G5a gate surface). The resident stepper leaves gas
/// (ρ, h) on the device across steps; [`GpuResidentLeapfrog::snapshot_gas_density`]
/// copies them back paired with the gas map for oracle comparison. `f32` because the
/// device computes in f32 (D1 — the gate is an f32-tolerance comparison, never bit-exact).
pub struct GasDensity {
    /// Global particle indices of the gas rows, ascending — the resident gas map
    /// (`kind == Species::Gas`, matching the CPU composite's gas order).
    pub gas_idx: Vec<usize>,
    /// Per-gas density `ρ_i`.
    pub rho: Vec<f32>,
    /// Per-gas adaptive smoothing length `h_i`.
    pub h: Vec<f32>,
}

/// Per-gas CFL stable steps (the G5c gate surface). The resident stepper computes, over the
/// gas subset, `dt_i = C_cfl · h_i / v_sig,i` — the Gadget-style stable step whose minimum
/// [`GpuResidentLeapfrog::min_stable_dt`] reduces ON the device. This vector-returning
/// snapshot exists for the per-target gate; the scalar `min_stable_dt` is the actual
/// block-adaptive-dt substrate (it never transfers the vector). `f32`-computed (D1).
pub struct GasCfl {
    /// Global particle indices of the gas rows, ascending — the resident gas map.
    pub gas_idx: Vec<usize>,
    /// Per-gas stable step `dt_i = C_cfl · h_i / v_sig,i`.
    pub dt: Vec<f64>,
}

/// GPU-resident kick-drift-kick leapfrog over the M4h fused LBVH force pipeline. State stays in
/// GPU buffers across [`step`](Self::step)s; only [`snapshot`](Self::snapshot) reads it back.
///
/// With [`new_with_sph`](Self::new_with_sph) the stepper additionally runs isothermal SPH on
/// the **gas subset** (`kind == Species::Gas`) each force evaluation — gravity over all
/// particles, hydro added to the gas rows — the resident analogue of
/// [`galaxy_solvers::sph::GravitySph`] (GPU-SPH G5).
pub struct GpuResidentLeapfrog {
    core: FusedCore,
    // kick/drift/reset pipelines + layouts (built once).
    reset_pl: wgpu::ComputePipeline,
    kick_pl: wgpu::ComputePipeline,
    drift_pl: wgpu::ComputePipeline,
    reset_bgl: wgpu::BindGroupLayout,
    kick_bgl: wgpu::BindGroupLayout,
    drift_bgl: wgpu::BindGroupLayout,
    step_params_buf: wgpu::Buffer,
    res: Option<ResidentResources>,
    // SPH gas mode (None = gravity-only). `gas_idx` is the ascending-index gas map, rebuilt
    // from `state.kind` on each [`upload`](Self::upload); empty in gravity-only mode.
    sph: Option<Sph>,
    gas_idx: Vec<usize>,
    // Host-tracked bookkeeping.
    n: usize,
    time: f64,
    mass: Vec<f64>,
    // Count of `queue.submit`s issued over this stepper's life (prime + steps + snapshots). The
    // batching gate reads this as a before/after delta to prove `step_many` coalesces submits.
    submits: u64,
    // Polite ("give way") mode: `None` = full-speed batching (the default). See [`PoliteConfig`].
    polite: Option<PoliteConfig>,
    // Current time-adapted chunk size (steps per submit) for polite mode without `fixed_chunk`.
    polite_chunk: u64,
    polite_stats: PoliteStats,
}

/// Polite ("give way") stepping for [`GpuResidentLeapfrog::step_many`] — for long runs on a
/// machine someone is also using (video, desktop).
///
/// **Why it exists.** Windows gives no supported per-process GPU priority that wgpu exposes, and
/// `start /belownormal` only lowers the CPU side. Full-speed `step_many` queues every
/// `MAX_BATCH`-step submit back to back, so the GPU never goes idle and the compositor / browser
/// video waits behind it (visible stutter). Polite mode keeps **one small submit in flight**:
/// submit a chunk, wait for it to finish, sleep [`pause`](Self::pause), repeat — leaving regular
/// gaps other programs' GPU work can use. Only submit grouping and timing change, never the
/// arithmetic, so the trajectory is bit-identical to full-speed stepping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoliteConfig {
    /// Target GPU-busy time per submit. The chunk size adapts toward it from the measured time
    /// of the previous chunk (≥1 step, ≤ [`GpuResidentLeapfrog::MAX_BATCH`]).
    pub busy_budget: std::time::Duration,
    /// Host sleep after each chunk completes, before the next submit — the gap others get.
    pub pause: std::time::Duration,
    /// Use this fixed steps-per-submit instead of the time-adapted size (deterministic; tests).
    pub fixed_chunk: Option<u64>,
}

impl Default for PoliteConfig {
    /// 4 ms busy chunks (well under one 60 Hz frame) with 2 ms gaps.
    fn default() -> Self {
        PoliteConfig {
            busy_budget: std::time::Duration::from_millis(4),
            pause: std::time::Duration::from_millis(2),
            fixed_chunk: None,
        }
    }
}

impl PoliteConfig {
    /// Chunking for the long-run commands: keeps every submit well under the Windows GPU
    /// watchdog (TDR, ~2 s), at close to full speed. **Not a give-way mode** — that is
    /// [`Default`], which stays opt-in.
    ///
    /// Why these numbers (G1e, 2026-12-02): full-speed [`step_many`](GpuResidentLeapfrog::step_many)
    /// puts up to [`MAX_BATCH`](GpuResidentLeapfrog::MAX_BATCH) steps in one submit, which on the
    /// S3c galaxy with gas (~104 ms/step) is ~6.6 s — past the TDR. Here each chunk is sized from
    /// the previous chunk's measured GPU time, so a per-step cost jump of ×J between chunks
    /// overshoots the budget by ×J; a 250 ms budget still clears 2 s for an 8× jump. No pause:
    /// the wait for each chunk to finish already ends the back-to-back queue, and at small N the
    /// chunk grows back to `MAX_BATCH`, so small runs keep today's batching. The hard limit no
    /// chunking can fix: a single step that itself takes ≳ 2 s.
    pub fn watchdog_safe() -> Self {
        PoliteConfig {
            busy_budget: std::time::Duration::from_millis(250),
            pause: std::time::Duration::ZERO,
            fixed_chunk: None,
        }
    }

    /// The adaptive chunk-size rule: after a chunk of `chunk` steps took `busy` (submit → GPU
    /// completion), the next chunk's steps-per-submit — as many steps as fit in
    /// [`busy_budget`](Self::busy_budget) at the measured per-step cost, within
    /// `1..=`[`MAX_BATCH`](GpuResidentLeapfrog::MAX_BATCH).
    pub fn adapted_chunk(&self, busy: std::time::Duration, chunk: u64) -> u64 {
        let per_step = busy.as_secs_f64() / chunk.max(1) as f64;
        if per_step <= 0.0 {
            // Too fast to measure: nothing argues for a smaller submit than full batching.
            return GpuResidentLeapfrog::MAX_BATCH;
        }
        let fit = (self.busy_budget.as_secs_f64() / per_step).floor() as u64;
        fit.clamp(1, GpuResidentLeapfrog::MAX_BATCH)
    }
}

/// What polite stepping did, accumulated since the last
/// [`reset_polite_stats`](GpuResidentLeapfrog::reset_polite_stats).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PoliteStats {
    /// Steps advanced in polite mode.
    pub steps: u64,
    /// Submits (chunks) issued in polite mode.
    pub chunks: u64,
    /// Sum over chunks of submit → GPU-completion wall time. Excludes the pauses, so
    /// `busy / steps` is the per-step GPU cost comparable to full-speed timing.
    pub busy: std::time::Duration,
    /// Sum of the pauses slept.
    pub paused: std::time::Duration,
    /// Largest single chunk's busy time (what a frame could have to wait behind).
    pub max_chunk_busy: std::time::Duration,
}

impl GpuResidentLeapfrog {
    /// Max resident KDK steps [`step_many`](Self::step_many) encodes into a **single submit**
    /// before flushing. Batching drops per-submit overhead (the named M4i throughput follow-up —
    /// M4i removed the per-step *latency*, this removes the per-step *submit*), but a submit that
    /// runs too long trips the OS GPU watchdog (Windows TDR / the Vulkan device-loss timeout the
    /// M4j path is verified on), so the batch is capped rather than unbounded. 64 already collapses
    /// the K=10⁴ drift gate from 10⁴ submits to ~157 (a 64× overhead drop); returns diminish past
    /// that, so it stays conservative.
    ///
    /// **Fixed, not per-N — and NOT watchdog-safe at large N (corrected G1b, 2026-12-02).** M4l
    /// concluded a fixed 64 was safe to ≥1M particles, but its bench timed *submission*, not GPU
    /// execution. Timed honestly (after the G1a parallel build), a 64-step submit exceeds a 0.5 s
    /// budget above ~100k particles on a diffuse cluster (≈ 0.6 s at 131k, 5.6 s at 1M) and far
    /// sooner on a concentrated one (≈ 2.6 s at 65k) — past the ~2 s TDR. Until full-speed batching
    /// is time-capped, long large-N runs should use [`set_polite`](Self::set_polite), whose
    /// chunks are sized from measured GPU time — the xtask GPU gas run commands do, with
    /// [`PoliteConfig::watchdog_safe`] (G1e).
    pub const MAX_BATCH: u64 = 64;

    /// Bring up the resident compute device + every pipeline (the shared [`FusedCore`] build/
    /// traverse plus the new kick/drift/reset kernels). Returns a typed [`GpuError`] on adapter/
    /// device failure.
    pub fn new(g: f64, softening: f64, theta: f64) -> Result<Self, GpuError> {
        let core = FusedCore::new(g, softening, theta)?;
        let dev = &core.device;

        let module = |label: &str, src: &str| {
            dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let reset_mod = module("resident-reset", &reset_shader());
        let kick_mod = module("resident-kick", KICK_SHADER);
        let drift_mod = module("resident-drift", DRIFT_SHADER);

        let bgl = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        // reset: 0 uniform, 1 idx_a(rw), 2 parent(rw)
        let reset_bgl = bgl(
            "resident-reset-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
            ],
        );
        // kick: 0 uniform, 1 vel(rw), 2 accel(r)
        let kick_bgl = bgl(
            "resident-kick-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, true),
            ],
        );
        // drift: 0 uniform, 1 bodies/pos-hi(rw), 2 vel(r), 3 pos_lo(rw)
        let drift_bgl = bgl(
            "resident-drift-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        );

        let pipeline = |label: &str,
                        layout: &wgpu::BindGroupLayout,
                        module: &wgpu::ShaderModule,
                        entry: &str| {
            let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let reset_pl = pipeline("resident-reset", &reset_bgl, &reset_mod, "reset");
        let kick_pl = pipeline("resident-kick", &kick_bgl, &kick_mod, "kick");
        let drift_pl = pipeline("resident-drift", &drift_bgl, &drift_mod, "drift");

        let step_params_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resident-step-params"),
            size: std::mem::size_of::<StepParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(GpuResidentLeapfrog {
            core,
            reset_pl,
            kick_pl,
            drift_pl,
            reset_bgl,
            kick_bgl,
            drift_bgl,
            step_params_buf,
            res: None,
            sph: None,
            gas_idx: Vec::new(),
            n: 0,
            time: 0.0,
            mass: Vec::new(),
            submits: 0,
            polite: None,
            polite_chunk: 1,
            polite_stats: PoliteStats::default(),
        })
    }

    /// Turn polite ("give way") stepping on (`Some`) or off (`None`, full-speed batching, the
    /// default) for subsequent [`step_many`](Self::step_many) calls. See [`PoliteConfig`].
    pub fn set_polite(&mut self, cfg: Option<PoliteConfig>) {
        self.polite = cfg;
        self.polite_chunk = 1;
    }

    /// Polite-mode accounting since the last [`reset_polite_stats`](Self::reset_polite_stats).
    pub fn polite_stats(&self) -> PoliteStats {
        self.polite_stats
    }

    /// Zero the polite-mode accounting.
    pub fn reset_polite_stats(&mut self) {
        self.polite_stats = PoliteStats::default();
    }

    /// Polite `step_many` body: one chunk in flight at a time — encode, submit, **wait for the
    /// GPU to finish it**, pause, repeat. The wait is what makes it polite: without it the chunks
    /// would queue back to back and the GPU would never idle. Chunk size is `fixed_chunk`, or
    /// adapts so a chunk's measured busy time approaches `busy_budget` (starting from 1 step, so
    /// the first measurement can only under-, never over-shoot).
    fn step_many_polite(&mut self, dt: f64, steps: u64, cfg: PoliteConfig) {
        let mut remaining = steps;
        while remaining > 0 {
            let want = cfg
                .fixed_chunk
                .unwrap_or(self.polite_chunk)
                .clamp(1, Self::MAX_BATCH);
            let chunk = remaining.min(want);
            let mut enc =
                self.core
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("resident-polite-encoder"),
                    });
            for _ in 0..chunk {
                self.encode_one_step(&mut enc);
            }
            let t0 = std::time::Instant::now();
            self.core.queue.submit([enc.finish()]);
            self.core
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("gpu poll failed");
            let busy = t0.elapsed();
            self.submits += 1;
            self.time += chunk as f64 * dt;
            remaining -= chunk;

            let st = &mut self.polite_stats;
            st.steps += chunk;
            st.chunks += 1;
            st.busy += busy;
            st.max_chunk_busy = st.max_chunk_busy.max(busy);
            if cfg.fixed_chunk.is_none() {
                self.polite_chunk = cfg.adapted_chunk(busy, chunk);
            }

            let p0 = std::time::Instant::now();
            std::thread::sleep(cfg.pause);
            self.polite_stats.paused += p0.elapsed();
        }
    }

    /// Bring up a resident stepper in **gas mode** (GPU-SPH G5): the shared LBVH gravity
    /// pipeline plus resident isothermal SPH on the gas subset. `hydro`/`density` mirror
    /// the CPU composite [`galaxy_solvers::sph::GravitySph`]'s parameters. Gravity acts on
    /// ALL particles; hydro (and its density prerequisite) on `kind == Species::Gas` only.
    pub fn new_with_sph(
        g: f64,
        softening: f64,
        theta: f64,
        hydro: HydroParams,
        density: DensityConfig,
    ) -> Result<Self, GpuError> {
        assert!(
            !hydro.balsara,
            "the Balsara shear switch is CPU-only in v1 (the resident SPH kernel has no \
             div/curl pass) — running it here would silently apply plain viscosity"
        );
        let mut s = Self::new(g, softening, theta)?;
        s.sph = Some(Sph::new(&s.core.device, hydro, density));
        Ok(s)
    }

    /// (Re)allocate the resident velocity + readback buffers and rebuild the kick/drift/reset bind
    /// groups (which reference [`FusedCore`]'s `bodies`/`accel`/`idx_a`/`parent`). Called after
    /// `core.ensure_capacity`, so it sees the current core buffers. `cap >= 2` — allocated even for
    /// a single particle so no intermediate buffer is zero-sized.
    fn ensure_capacity(&mut self, cap: usize) {
        if let Some(res) = &self.res {
            if cap <= res.capacity {
                return;
            }
        }
        let dev = &self.core.device;
        let f4 = |count: usize| (count * std::mem::size_of::<[f32; 4]>()) as u64;
        let store = wgpu::BufferUsages::STORAGE;
        let cdst = wgpu::BufferUsages::COPY_DST;
        let csrc = wgpu::BufferUsages::COPY_SRC;
        let mapread = wgpu::BufferUsages::MAP_READ;

        let make_store = |label: &str| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: f4(cap),
                usage: store | cdst | csrc,
                mapped_at_creation: false,
            })
        };
        let vel = make_store("resident-vel");
        // Double-single low part: seeded on upload, mutated by drift, read back on snapshot.
        let pos_lo = make_store("resident-pos-lo");
        let make_rb = |label: &str| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: f4(cap),
                usage: cdst | mapread,
                mapped_at_creation: false,
            })
        };
        let pos_readback = make_rb("resident-pos-readback");
        let pos_lo_readback = make_rb("resident-pos-lo-readback");
        let vel_readback = make_rb("resident-vel-readback");

        let core_res = self.core.res.as_ref().expect("core capacity ensured first");
        let bind =
            |label: &str, layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]| {
                dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries,
                })
            };
        let reset_bg = bind(
            "resident-reset-bg",
            &self.reset_bgl,
            &[
                bg_entry(0, &self.step_params_buf),
                bg_entry(1, &core_res.idx_a),
                bg_entry(2, &core_res.parent),
            ],
        );
        let kick_bg = bind(
            "resident-kick-bg",
            &self.kick_bgl,
            &[
                bg_entry(0, &self.step_params_buf),
                bg_entry(1, &vel),
                bg_entry(2, &core_res.accel),
            ],
        );
        let drift_bg = bind(
            "resident-drift-bg",
            &self.drift_bgl,
            &[
                bg_entry(0, &self.step_params_buf),
                bg_entry(1, &core_res.bodies),
                bg_entry(2, &vel),
                bg_entry(3, &pos_lo),
            ],
        );

        self.res = Some(ResidentResources {
            vel,
            pos_lo,
            pos_readback,
            pos_lo_readback,
            vel_readback,
            reset_bg,
            kick_bg,
            drift_bg,
            capacity: cap,
        });
    }

    /// Write the per-step uniform (`n`, `dt`, `half_dt`). `dt = 0` for the initial prime (only
    /// `.n` is read there).
    fn write_step_params(&self, dt: f64) {
        self.core.queue.write_buffer(
            &self.step_params_buf,
            0,
            bytemuck::bytes_of(&StepParams {
                n: self.n as u32,
                dt: dt as f32,
                half_dt: (0.5 * dt) as f32,
                barrier: 0, // pinned; the drift barrier XORs by this, so it must stay 0
            }),
        );
    }

    /// A one-invocation-per-particle compute pass over the given pipeline + bind group.
    fn per_particle_pass(
        &self,
        enc: &mut wgpu::CommandEncoder,
        label: &str,
        pipeline: &wgpu::ComputePipeline,
        bg: &wgpu::BindGroup,
    ) {
        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        p.set_pipeline(pipeline);
        p.set_bind_group(0, bg, &[]);
        p.dispatch_workgroups((self.n as u32).div_ceil(WG), 1, 1);
    }

    /// Append the force evaluation into `accel`: for `n >= 2` the reset (re-seed idx_a/parent)
    /// followed by the shared build+traverse; for `n == 1` just zero `accel` (a lone particle
    /// feels no force). Assumes `bodies` holds the current positions.
    fn encode_force(&self, enc: &mut wgpu::CommandEncoder) {
        let res = self.res.as_ref().expect("resident resources ensured");
        if self.n >= 2 {
            self.per_particle_pass(enc, "resident-reset", &self.reset_pl, &res.reset_bg);
            self.core.encode_build_traverse(enc, self.n);
        } else {
            // n == 1: no tree; the single particle's acceleration is exactly zero.
            let core_res = self.core.res.as_ref().expect("core resources ensured");
            enc.clear_buffer(&core_res.accel, 0, None);
        }
        // Gas mode: add the resident SPH force onto the gas rows of `accel` (density
        // root-find → hydro → scatter-add). Encoded AFTER gravity-traverse so the RMW on
        // `accel` sees the gravity contribution (wgpu barriers honor encode order).
        if self.sph.is_some() && !self.gas_idx.is_empty() {
            self.encode_sph_force(enc);
        }
    }

    /// Append the resident SPH stages onto `enc`: gather gas (pos/vel/mass) off `bodies`/
    /// `vel`, root-find (ρ, h), the symmetric-P/ρ² + Monaghan hydro force → `gas_acc`, then
    /// scatter-add `gas_acc` into `accel`'s gas rows. The scatter runs LAST so it folds onto
    /// the gravity contribution already written to `accel`. Requires gas mode + a non-empty
    /// gas map.
    fn encode_sph_force(&self, enc: &mut wgpu::CommandEncoder) {
        if let Some(sph) = &self.sph {
            let n_gas = self.gas_idx.len();
            sph.encode_density(enc, n_gas);
            sph.encode_hydro(enc, n_gas);
            sph.encode_scatter(enc, n_gas);
        }
    }

    /// Copy the resident gas (ρ, h) back to the host paired with the gas map (the G5a gate
    /// surface). Runs after an [`upload`](Self::upload) (its prime evaluates density) or any
    /// [`step`](Self::step). Requires gas mode.
    pub fn snapshot_gas_density(&mut self) -> GasDensity {
        let n_gas = self.gas_idx.len();
        let sph = self
            .sph
            .as_ref()
            .expect("snapshot_gas_density requires gas mode (new_with_sph)");
        if n_gas == 0 {
            return GasDensity {
                gas_idx: Vec::new(),
                rho: Vec::new(),
                h: Vec::new(),
            };
        }
        let (rho, h) = sph.snapshot(&self.core.device, &self.core.queue, n_gas);
        self.submits += 1;
        GasDensity {
            gas_idx: self.gas_idx.clone(),
            rho,
            h,
        }
    }

    /// Read the resident gas hydro acceleration back to the host, in ascending gas-index
    /// order (the G5b gate surface). This is the PURE hydro force `gas_acc` — the value the
    /// hydro pass leaves resident BEFORE the scatter-add folds it into `accel`'s gas rows —
    /// so the isolated momentum-antisymmetry and hydro-accuracy gates see it uncontaminated
    /// by the (non-antisymmetric) gravity contribution. Requires gas mode.
    pub fn snapshot_gas_accel(&mut self) -> Vec<DVec3> {
        let n_gas = self.gas_idx.len();
        let sph = self
            .sph
            .as_ref()
            .expect("snapshot_gas_accel requires gas mode (new_with_sph)");
        if n_gas == 0 {
            return Vec::new();
        }
        let acc = sph.snapshot_gas_accel(&self.core.device, &self.core.queue, n_gas);
        self.submits += 1;
        acc
    }

    /// The resident SPH stable-dt bound `min_i dt_i` (`dt_i = C_cfl · h_i / v_sig,i`), or
    /// `f64::INFINITY` when there is no gas (no hydro CFL constraint — a `0` would falsely
    /// report every dt too large). **The min is reduced ON the device (GPU-SPH G5c): only
    /// the single reduced scalar crosses the bus, never the per-gas vector** — the
    /// no-readback substrate a future block-adaptive stepper writes straight into a dt
    /// uniform. Runs on the resident gas (pos/vel/h) the last force evaluation left in place
    /// (the [`upload`](Self::upload) prime or any [`step`](Self::step)). Requires gas mode.
    pub fn min_stable_dt(&mut self, c_cfl: f64) -> f64 {
        let n_gas = self.gas_idx.len();
        let sph = self
            .sph
            .as_ref()
            .expect("min_stable_dt requires gas mode (new_with_sph)");
        if n_gas == 0 {
            return f64::INFINITY;
        }
        let min = sph.snapshot_min_dt(&self.core.device, &self.core.queue, n_gas, c_cfl);
        self.submits += 1;
        min
    }

    /// The per-gas CFL vector `dt_i = C_cfl · h_i / v_sig,i` in ascending gas-index order
    /// (the G5c per-target gate surface). Unlike [`min_stable_dt`](Self::min_stable_dt) this
    /// transfers the whole vector, so a per-target radius bug on ANY particle is observable
    /// (the scalar min only moves if the minimizer is hit). Requires gas mode.
    pub fn snapshot_gas_dt(&mut self, c_cfl: f64) -> GasCfl {
        let n_gas = self.gas_idx.len();
        let sph = self
            .sph
            .as_ref()
            .expect("snapshot_gas_dt requires gas mode (new_with_sph)");
        if n_gas == 0 {
            return GasCfl {
                gas_idx: Vec::new(),
                dt: Vec::new(),
            };
        }
        let dt = sph.snapshot_dt_vec(&self.core.device, &self.core.queue, n_gas, c_cfl);
        self.submits += 1;
        GasCfl {
            gas_idx: self.gas_idx.clone(),
            dt,
        }
    }

    /// Read the full resident acceleration buffer (`accel`, all particles) back to the
    /// host. The G5b scatter gate uses this to check the hydro force landed in the gas rows
    /// and left the star rows untouched (gravity-only vs gas-mode stepper).
    pub fn snapshot_accel(&mut self) -> Vec<DVec3> {
        let n = self.n;
        if n == 0 {
            return Vec::new();
        }
        let bytes = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        let readback = self.core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resident-accel-readback"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        {
            let core_res = self.core.res.as_ref().expect("core resources ensured");
            let mut enc =
                self.core
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("resident-accel-readback-encoder"),
                    });
            enc.copy_buffer_to_buffer(&core_res.accel, 0, &readback, 0, bytes);
            self.core.queue.submit([enc.finish()]);
        }
        self.submits += 1;
        self.read_vec3(&readback, bytes)
    }

    /// Upload `state` (f64→f32 narrowed) into the resident GPU buffers, (re)allocating as `N`
    /// changes, and **prime** the acceleration (one force evaluation, no readback) so the first
    /// [`step`](Self::step)'s opening half-kick uses `a(x₀)`, not a stale value. Resets the clock.
    pub fn upload(&mut self, state: &State) {
        let n = state.len();
        self.n = n;
        self.time = 0.0;
        self.mass = state.mass.clone();
        // Rebuild the gas map from `state.kind` every upload (a re-upload with a different
        // gas/star split must not carry a stale map). Empty in gravity-only mode.
        self.gas_idx = if self.sph.is_some() {
            (0..n).filter(|&i| state.kind[i] == Species::Gas).collect()
        } else {
            Vec::new()
        };
        if n == 0 {
            return;
        }

        let cap = n.max(2); // never size intermediate buffers to zero
        self.core.ensure_capacity(cap);
        self.ensure_capacity(cap);
        self.core.write_uniforms(n);
        self.write_step_params(0.0);

        // Split each f64 position into a double-single `hi + lo` pair: `hi` (bodies.xyz, the force
        // pipeline's f32 input) is the narrowed coordinate, `lo` (pos_lo.xyz) the f64 residual
        // it dropped. Seeding the residual (not zero) captures ~46 bits of the f64 input and makes
        // snapshot↔upload a lossless round-trip — the M4i faithful gate stays exact. `lo` is
        // normalized by construction (|residual| ≤ ½ulp(hi)).
        let split = |x: f64| {
            let hi = x as f32;
            (hi, (x - hi as f64) as f32)
        };
        let mut bodies = Vec::with_capacity(n);
        let mut pos_los = Vec::with_capacity(n);
        for i in 0..n {
            let p = state.pos[i];
            let (hx, lx) = split(p.x);
            let (hy, ly) = split(p.y);
            let (hz, lz) = split(p.z);
            bodies.push([hx, hy, hz, state.mass[i] as f32]);
            pos_los.push([lx, ly, lz, 0.0]);
        }
        let vels: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let v = state.vel[i];
                [v.x as f32, v.y as f32, v.z as f32, 0.0]
            })
            .collect();
        {
            let core_res = self.core.res.as_ref().expect("core resources ensured");
            let res = self.res.as_ref().expect("resident resources ensured");
            self.core
                .queue
                .write_buffer(&core_res.bodies, 0, bytemuck::cast_slice(&bodies));
            self.core
                .queue
                .write_buffer(&res.pos_lo, 0, bytemuck::cast_slice(&pos_los));
            self.core
                .queue
                .write_buffer(&res.vel, 0, bytemuck::cast_slice(&vels));
        }

        // Gas mode: (re)allocate the SPH buffers, write the seed params + gas map, and rebuild
        // the SPH bind groups against the just-written `bodies`/`vel`/`accel`. Must precede the
        // prime so `a(x₀)` already includes the gas density + hydro force.
        if !self.gas_idx.is_empty() {
            let gas_pos: Vec<DVec3> = self.gas_idx.iter().map(|&i| state.pos[i]).collect();
            {
                let core_res = self.core.res.as_ref().expect("core resources ensured");
                let res = self.res.as_ref().expect("resident resources ensured");
                let sph = self.sph.as_mut().expect("gas map non-empty ⇒ gas mode");
                sph.prepare(
                    &self.core.device,
                    &self.core.queue,
                    &core_res.bodies,
                    &res.vel,
                    &core_res.accel,
                    &self.gas_idx,
                    &gas_pos,
                );
            }
            // Calibration submit: run the density stages ONLY (gather + build + root-find),
            // read back `h`, and freeze the hydro gather radius at SUPPORT·h_max before any
            // hydro/prime runs. `h_max` is GPU-resident (unknown host-side), so this one extra
            // submit at upload — rare — reads it once. Per-step then stays a single submit with
            // the frozen radius (the residency artifact gated by the stepped G5b run).
            let n_gas = self.gas_idx.len();
            let sph = self.sph.as_mut().expect("gas mode");
            let mut cal =
                self.core
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("resident-sph-calibrate-encoder"),
                    });
            sph.encode_density(&mut cal, n_gas);
            self.core.queue.submit([cal.finish()]);
            self.submits += 1;
            let (_rho, h) = sph.snapshot(&self.core.device, &self.core.queue, n_gas);
            self.submits += 1;
            let h_max = h.iter().copied().fold(0.0_f32, f32::max) as f64;
            sph.set_hydro_radius(&self.core.queue, n_gas, h_max);
        }

        // Prime accel = a(x₀). No readback.
        let mut enc = self
            .core
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident-prime-encoder"),
            });
        self.encode_force(&mut enc);
        self.core.queue.submit([enc.finish()]);
        self.submits += 1;
    }

    /// Append one resident KDK step to `enc` (no submit): kick½ · drift · (reset+build+traverse
    /// into `acc`) · kick½. Requires `write_step_params(dt)` already written and `n >= 1`. Chaining
    /// several of these into one encoder is exactly [`step_many`](Self::step_many)'s batch — because
    /// each pass is its own compute pass, wgpu's usage tracking inserts the read-after-write
    /// barriers *between steps* too (drift writes `bodies` → the next step's force reads it; the
    /// closing kick writes `vel` → the next drift reads it), so batching regroups encoders without
    /// touching the arithmetic. The two half-kicks are **kept separate** across the step boundary:
    /// `kick½(a)·kick½(a)` is *not* f32-identical to a fused `kick(a·dt)`, so fusing them would
    /// silently change the trajectory and break the faithful gate.
    fn encode_one_step(&self, enc: &mut wgpu::CommandEncoder) {
        let res = self.res.as_ref().expect("resident resources ensured");
        // Kick½ with a(xₙ) [carried from the previous step's closing kick, or the prime].
        self.per_particle_pass(enc, "resident-kick-open", &self.kick_pl, &res.kick_bg);
        // Drift: xₙ → xₙ₊₁.
        self.per_particle_pass(enc, "resident-drift", &self.drift_pl, &res.drift_bg);
        // Recompute a(xₙ₊₁) in place (accel), left resident for the next step's opening kick.
        self.encode_force(enc);
        // Kick½ with a(xₙ₊₁).
        self.per_particle_pass(enc, "resident-kick-close", &self.kick_pl, &res.kick_bg);
    }

    /// Advance one resident KDK step by `dt` in one submit, no readback. Requires a prior
    /// [`upload`](Self::upload). This is the minimum-latency path; [`step_many`](Self::step_many)
    /// batches several steps per submit for throughput.
    pub fn step(&mut self, dt: f64) {
        if self.n == 0 {
            self.time += dt;
            return;
        }
        self.write_step_params(dt);
        let mut enc = self
            .core
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident-step-encoder"),
            });
        self.encode_one_step(&mut enc);
        self.core.queue.submit([enc.finish()]);
        self.submits += 1;

        self.time += dt;
    }

    /// Advance `steps` resident KDK steps of `dt`, batching up to [`MAX_BATCH`](Self::MAX_BATCH)
    /// steps into a **single encoder/submit** — `⌈steps/MAX_BATCH⌉` submits total, dropping the
    /// per-step submit overhead (the named M4i throughput follow-up) while keeping each submit
    /// bounded under the OS GPU watchdog. `dt` is constant across the run, so the per-step uniform
    /// is written **once**; the trajectory is identical to `steps` individual [`step`](Self::step)s
    /// (only the submit grouping changes — see [`encode_one_step`](Self::encode_one_step)).
    /// With [`set_polite`](Self::set_polite) on, it instead runs small paced chunks, one in flight
    /// at a time (same trajectory, fewer steps per submit, GPU left idle between chunks).
    pub fn step_many(&mut self, dt: f64, steps: u64) {
        if self.n == 0 {
            self.time += steps as f64 * dt;
            return;
        }
        if steps == 0 {
            return;
        }
        self.write_step_params(dt);
        if let Some(cfg) = self.polite {
            self.step_many_polite(dt, steps, cfg);
            return;
        }
        let mut remaining = steps;
        while remaining > 0 {
            let chunk = remaining.min(Self::MAX_BATCH);
            let mut enc =
                self.core
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("resident-batch-encoder"),
                    });
            for _ in 0..chunk {
                self.encode_one_step(&mut enc);
            }
            self.core.queue.submit([enc.finish()]);
            self.submits += 1;
            self.time += chunk as f64 * dt;
            remaining -= chunk;
        }
    }

    /// Read the resident state back to the host as a fresh [`State`] (pos/vel widened f32→f64,
    /// mass/time host-tracked). The only device→host transfer.
    pub fn snapshot(&mut self) -> State {
        let n = self.n;
        if n == 0 {
            let mut s = State::from_phase_space(vec![], vec![], vec![]);
            s.time = self.time;
            return s;
        }

        let bytes = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        let (pos, vel) = {
            let core_res = self.core.res.as_ref().expect("core resources ensured");
            let res = self.res.as_ref().expect("resident resources ensured");

            let mut enc =
                self.core
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("resident-snapshot-encoder"),
                    });
            enc.copy_buffer_to_buffer(&core_res.bodies, 0, &res.pos_readback, 0, bytes);
            enc.copy_buffer_to_buffer(&res.pos_lo, 0, &res.pos_lo_readback, 0, bytes);
            enc.copy_buffer_to_buffer(&res.vel, 0, &res.vel_readback, 0, bytes);
            self.core.queue.submit([enc.finish()]);
            self.submits += 1;

            // Recombine the double-single: pos = (f64)hi + (f64)lo. Both are f32, so the sum is
            // exact in f64 — this is where the accumulated sub-f32 precision reaches the host.
            let hi = self.read_vec3(&res.pos_readback, bytes);
            let lo = self.read_vec3(&res.pos_lo_readback, bytes);
            let pos = hi.iter().zip(&lo).map(|(&h, &l)| h + l).collect();
            let vel = self.read_vec3(&res.vel_readback, bytes);
            (pos, vel)
        };

        let mut s = State::from_phase_space(pos, vel, self.mass.clone());
        s.time = self.time;
        s
    }

    /// Map a f32 `vec4` buffer, block once, and widen the xyz lanes of the first `n` entries to
    /// f64. A map failure is an exceptional GPU loss and panics rather than return corrupt state.
    fn read_vec3(&self, readback: &wgpu::Buffer, bytes: u64) -> Vec<DVec3> {
        let slice = readback.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.core
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("gpu poll failed");
        rx.recv()
            .expect("map channel closed")
            .expect("gpu buffer map failed");

        let data = slice.get_mapped_range();
        let floats: &[f32] = bytemuck::cast_slice(&data);
        let out = (0..self.n)
            .map(|i| {
                let b = i * 4;
                DVec3::new(floats[b] as f64, floats[b + 1] as f64, floats[b + 2] as f64)
            })
            .collect();
        drop(data);
        readback.unmap();
        out
    }

    /// Simulation time after the steps taken so far.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Total `queue.submit`s issued over this stepper's life (the prime in [`upload`](Self::upload),
    /// every [`step`](Self::step)/[`step_many`](Self::step_many) flush, and each
    /// [`snapshot`](Self::snapshot)). Exposed so the batching gate can assert `step_many` coalesces
    /// its steps into `⌈steps/MAX_BATCH⌉` submits rather than one-per-step.
    pub fn submits(&self) -> u64 {
        self.submits
    }

    /// Number of resident particles (0 before the first [`upload`](Self::upload)).
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether no particles are resident.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}
