//! [`GpuLbvhParallel`]: the **parallel** GPU LBVH build stages (plan
//! `resumed-silicon-torrent.md`, G1a) — the scale refinement the M4d/M4e/M4f
//! single-invocation kernels named and deferred.
//!
//! ## Why
//! The M4d sort, M4e aggregate and M4f flatten structure each run on **one GPU thread**
//! (`@workgroup_size(1)`, dispatched `(1,1,1)`) — chosen for unarguable correctness, and
//! measured (G1, 2026-12-02) at ~250 ms per gravity evaluation at 137k particles on an
//! RTX 5090, whatever the particle layout. These kernels compute the **same** tree in
//! parallel, without float atomics or cross-workgroup memory ordering (WGSL 1.0 has no
//! device-scope fence), so every result is still deterministic on a given device.
//!
//! ## Sort: multi-workgroup stable LSD radix
//! Eight 8-bit passes over the 64-bit key ([`galaxy_solvers::morton_key`], carried as
//! `vec2<u32>(low, high)`), ping-ponging `(key, index)` buffers. Each pass is three dispatches:
//! 1. `rs_hist` — one workgroup per 256-element block counts its digits (integer
//!    workgroup atomics: a count is order-independent) into `block_hist[block·256 + digit]`.
//! 2. `rs_scan` — one workgroup: thread `d` scans digit `d`'s column over the blocks
//!    (exclusive, in block order, coalesced across threads), then thread 0 scans the 256
//!    digit totals into `digit_base`.
//! 3. `rs_scatter` — each element goes to `digit_base[d] + block_hist[block·256 + d] +
//!    rank`, where `rank` counts the **earlier** elements of its own block with the same
//!    digit. Blocks are laid down in block order and ranks in element order, so the
//!    scatter is **stable** — ties keep their input order, which (index payload starting
//!    as `0..n`) reproduces `reference_sort`'s `(code, index)` order exactly.
//!
//! ## Aggregate and flatten: level-synchronous on the Karras prefix length δ
//! Each internal node's range `[lo, hi]` has a common key prefix of length δ (the
//! `delta_node` the Karras search already computes), and a child's prefix is **strictly
//! longer** than its parent's (the split is the first bit past the parent's prefix). With
//! 64-bit keys plus the index tie-break (`64 + clz`), δ ∈ `[0, 96)`. So:
//! * **aggregate** = one dispatch per level, δ high → low: a node folds its two children
//!   only when its δ matches, by which time both children (higher δ) are final. Each node
//!   folds exactly once, from its stored `(left, right)` in fixed order — the same fold as
//!   the serial kernel.
//! * **flatten** = one dispatch per level, δ low → high: a node reads its DFS slot (written
//!   by its parent at a lower level; the root is slot 0) and writes its children's. No
//!   subtree-size pass is needed: an internal node over leaves `[lo, hi]` spans
//!   `2(hi−lo+1)−1` slots, and pre-order visits leaves in sorted order, so leaf `k`'s body
//!   slot is simply `k`.
//!
//! Dependent dispatches are separate compute passes (the [`crate::fused_core`] pattern), so
//! wgpu's usage tracking puts a barrier between every level.
//!
//! ## Precision
//! Sort / topology / flatten structure are pure integer ⇒ bit-exact vs the CPU references.
//! AABB min/max are exact; com/mass are the same f32 fold as the serial kernel, but a
//! different shader module may contract it differently, so they are gated on the existing
//! tolerance (gate: `gpu/tests/lbvh_parallel.rs`).

use bytemuck::{Pod, Zeroable};
use galaxy_core::DVec3;
use galaxy_solvers::NO_PARENT;
use wgpu::util::DeviceExt;

use crate::fused_core::{bg_entry, storage_entry, uniform_entry};
use crate::{GpuError, GpuLbvhFlat, GpuLbvhTree, GpuSort};

/// Elements per radix block = workgroup width of the per-element kernels.
pub(crate) const WG: u32 = 256;
/// Radix passes for the 64-bit key (8 × 8 bits; even, so the result lands back in buffer A).
pub(crate) const SORT_PASSES: usize = 8;
/// Distinct Karras prefix lengths δ for 64-bit keys + the 32-bit index tie-break.
pub(crate) const MAX_LEVELS: u32 = 96;

/// Stable multi-workgroup LSD radix pass (three entry points, one bind group).
pub(crate) const SORT_SHADER: &str = r#"
struct SortParams { n: u32, shift: u32, nb: u32, pad: u32 };

@group(0) @binding(0) var<uniform>             params:     SortParams;
@group(0) @binding(1) var<storage, read>       src_keys:   array<vec2<u32>>; // (low, high)
@group(0) @binding(2) var<storage, read>       src_idx:    array<u32>;
@group(0) @binding(3) var<storage, read_write> dst_keys:   array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> dst_idx:    array<u32>;
@group(0) @binding(5) var<storage, read_write> block_hist: array<u32>; // [block*256 + digit]
@group(0) @binding(6) var<storage, read_write> digit_base: array<u32>; // [digit]

const WG: u32 = 256u;

var<workgroup> cnt:  array<atomic<u32>, 256>;
var<workgroup> sdig: array<u32, 256>;
var<workgroup> ssum: array<u32, 256>;

// Byte `shift / 8` of the 64-bit key (shift < 32 → low word, else high word).
fn digit_of(k: vec2<u32>) -> u32 {
    var w = k.x;
    if (params.shift >= 32u) { w = k.y; }
    return (w >> (params.shift & 31u)) & 0xffu;
}

@compute @workgroup_size(256)
fn rs_hist(@builtin(local_invocation_id) lid: vec3<u32>,
           @builtin(workgroup_id) wid: vec3<u32>) {
    atomicStore(&cnt[lid.x], 0u);
    workgroupBarrier();
    let i = wid.x * WG + lid.x;
    if (i < params.n) {
        let d = digit_of(src_keys[i]);
        atomicAdd(&cnt[d], 1u);
    }
    workgroupBarrier();
    block_hist[wid.x * WG + lid.x] = atomicLoad(&cnt[lid.x]);
}

@compute @workgroup_size(256)
fn rs_scan(@builtin(local_invocation_id) lid: vec3<u32>) {
    let d = lid.x;
    var run = 0u;
    for (var b = 0u; b < params.nb; b = b + 1u) {
        let k = b * WG + d;
        let c = block_hist[k];
        block_hist[k] = run;
        run = run + c;
    }
    ssum[d] = run;
    workgroupBarrier();
    if (d == 0u) {
        var acc = 0u;
        for (var k = 0u; k < WG; k = k + 1u) {
            let t = ssum[k];
            ssum[k] = acc;
            acc = acc + t;
        }
    }
    workgroupBarrier();
    digit_base[d] = ssum[d];
}

@compute @workgroup_size(256)
fn rs_scatter(@builtin(local_invocation_id) lid: vec3<u32>,
              @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x * WG + lid.x;
    let live = i < params.n;
    var key = vec2<u32>(0u, 0u);
    var idx = 0u;
    var d = 0xffffffffu;                       // sentinel: matches no real digit
    if (live) {
        key = src_keys[i];
        idx = src_idx[i];
        d = digit_of(key);
    }
    sdig[lid.x] = d;
    workgroupBarrier();
    if (live) {
        var rank = 0u;
        for (var j = 0u; j < lid.x; j = j + 1u) {
            if (sdig[j] == d) { rank = rank + 1u; }
        }
        let p = digit_base[d] + block_hist[wid.x * WG + d] + rank;
        dst_keys[p] = key;
        dst_idx[p]  = idx;
    }
}
"#;

/// Karras build (one invocation per internal node) that also records each node's leaf
/// range and prefix length δ for the level-synchronous passes. The search is the M4e
/// `build_tree` verbatim (signed `i32` δ — a `u32` port wins every boundary comparison);
/// δ is the 64-bit common-prefix length of `galaxy_solvers::lbvh::delta`.
pub(crate) const TREE_SHADER: &str = r#"
const NO_PARENT: u32 = 0xffffffffu;
struct Params { n: u32, pad0: u32, pad1: u32, pad2: u32 };

@group(0) @binding(0) var<uniform>             params:    Params;
@group(0) @binding(1) var<storage, read>       codes:     array<vec2<u32>>;  // (low, high)
@group(0) @binding(2) var<storage, read_write> children:  array<u32>;        // L at 2i, R at 2i+1
@group(0) @binding(3) var<storage, read_write> parent:    array<u32>;        // per unified node
@group(0) @binding(4) var<storage, read_write> node_info: array<vec4<u32>>;  // lo, hi, delta, 0

fn delta(a: i32, b: i32) -> i32 {
    let n = i32(params.n);
    if (b < 0 || b >= n) { return -1; }
    let ca = codes[a];
    let cb = codes[b];
    if (ca.y != cb.y) {
        return i32(countLeadingZeros(ca.y ^ cb.y));
    }
    if (ca.x != cb.x) {
        return 32 + i32(countLeadingZeros(ca.x ^ cb.x));
    }
    return 64 + i32(countLeadingZeros(u32(a) ^ u32(b)));
}

@compute @workgroup_size(256)
fn build_tree(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.n;
    let ii = gid.x;
    if (ii >= n - 1u) { return; }
    let i = i32(ii);

    var dir: i32 = -1;
    if (delta(i, i + 1) > delta(i, i - 1)) { dir = 1; }
    let delta_min = delta(i, i - dir);

    var l_max: i32 = 2;
    while (delta(i, i + l_max * dir) > delta_min) { l_max = l_max * 2; }
    var l: i32 = 0;
    var t: i32 = l_max / 2;
    while (t > 0) {
        if (delta(i, i + (l + t) * dir) > delta_min) { l = l + t; }
        t = t / 2;
    }
    let j = i + l * dir;

    let delta_node = delta(i, j);
    var s: i32 = 0;
    var ts: i32 = l;
    loop {
        ts = (ts + 1) / 2;
        if (delta(i, i + (s + ts) * dir) > delta_node) { s = s + ts; }
        if (ts <= 1) { break; }
    }
    var gamma = i + s * dir;
    if (dir < 0) { gamma = gamma - 1; }

    let lo = min(i, j);
    let hi = max(i, j);
    var left_u: u32;
    if (lo == gamma)     { left_u  = u32(gamma); }     else { left_u  = n + u32(gamma); }
    var right_u: u32;
    if (hi == gamma + 1) { right_u = u32(gamma + 1); } else { right_u = n + u32(gamma + 1); }

    children[2u * ii]      = left_u;
    children[2u * ii + 1u] = right_u;
    let me = n + ii;
    parent[left_u]  = me;
    parent[right_u] = me;
    node_info[ii] = vec4<u32>(u32(lo), u32(hi), u32(delta_node), 0u);
    if (ii == 0u) { parent[n] = NO_PARENT; }   // internal 0 is the root
}
"#;

/// Leaf seeding + level-synchronous bottom-up fold (δ high → low).
pub(crate) const AGG_SHADER: &str = r#"
struct Params { n: u32, pad0: u32, pad1: u32, pad2: u32 };
struct Level  { level: u32, pad0: u32, pad1: u32, pad2: u32 };

@group(0) @binding(0) var<uniform>             params:    Params;
@group(0) @binding(1) var<uniform>             lvl:       Level;   // dynamic offset per level
@group(0) @binding(2) var<storage, read>       leaf:      array<vec4<f32>>; // xyz=pos, w=mass
@group(0) @binding(3) var<storage, read>       children:  array<u32>;
@group(0) @binding(4) var<storage, read>       node_info: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> node_min:  array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> node_max:  array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> node_com:  array<vec4<f32>>; // xyz=com, w=mass

@compute @workgroup_size(256)
fn seed_leaves(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= params.n) { return; }
    let lp = leaf[k];
    node_min[k] = vec4<f32>(lp.xyz, 0.0);
    node_max[k] = vec4<f32>(lp.xyz, 0.0);
    node_com[k] = vec4<f32>(lp.xyz, lp.w);
}

// The M4e fold, verbatim: mass sum, mass-weighted com (geometric-midpoint fallback when both
// children are massless), AABB union — in fixed (left, right) order.
fn fold(node: u32, l: u32, r: u32) {
    let lmin = node_min[l].xyz;
    let lmax = node_max[l].xyz;
    let rmin = node_min[r].xyz;
    let rmax = node_max[r].xyz;
    let lc = node_com[l];
    let rc = node_com[r];
    let m = lc.w + rc.w;
    var com: vec3<f32>;
    if (m > 0.0) {
        com = (lc.xyz * lc.w + rc.xyz * rc.w) / m;
    } else {
        com = (lmin + lmax + rmin + rmax) * 0.25;
    }
    node_min[node] = vec4<f32>(min(lmin, rmin), 0.0);
    node_max[node] = vec4<f32>(max(lmax, rmax), 0.0);
    node_com[node] = vec4<f32>(com, m);
}

@compute @workgroup_size(256)
fn aggregate_level(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.n;
    let ci = gid.x;
    if (ci >= n - 1u) { return; }
    if (node_info[ci].z != lvl.level) { return; }
    fold(n + ci, children[2u * ci], children[2u * ci + 1u]);
}
"#;

/// Level-synchronous top-down DFS pre-order slot assignment (δ low → high). Emits the M4f
/// `slot_meta = [next, body_start, body_count, unified]` per slot and `leaf_bodies`.
pub(crate) const FLAT_SHADER: &str = r#"
struct Params { n: u32, pad0: u32, pad1: u32, pad2: u32 };
struct Level  { level: u32, pad0: u32, pad1: u32, pad2: u32 };

@group(0) @binding(0) var<uniform>             params:      Params;
@group(0) @binding(1) var<uniform>             lvl:         Level;
@group(0) @binding(2) var<storage, read>       children:    array<u32>;
@group(0) @binding(3) var<storage, read>       node_info:   array<vec4<u32>>;
@group(0) @binding(4) var<storage, read>       order:       array<u32>;   // sorted leaf -> orig
@group(0) @binding(5) var<storage, read_write> slot:        array<u32>;   // per unified node
@group(0) @binding(6) var<storage, read_write> slot_meta:   array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> leaf_bodies: array<u32>;

fn subtree_size(u: u32) -> u32 {
    let n = params.n;
    if (u < n) { return 1u; }
    let r = node_info[u - n];
    return 2u * (r.y - r.x + 1u) - 1u;
}

fn place(c: u32, d: u32) {
    if (c < params.n) {
        // Leaf k: pre-order visits leaves in sorted order, so its body slot is k.
        slot_meta[d] = vec4<u32>(d + 1u, c, 1u, c);
        leaf_bodies[c] = order[c];
    } else {
        slot[c] = d;
    }
}

@compute @workgroup_size(256)
fn flatten_level(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.n;
    let ci = gid.x;
    if (ci >= n - 1u) { return; }
    let info = node_info[ci];
    if (info.z != lvl.level) { return; }
    let u = n + ci;
    var d = 0u;                                   // internal 0 is the root: slot 0
    if (ci != 0u) { d = slot[u]; }
    slot_meta[d] = vec4<u32>(d + 2u * (info.y - info.x + 1u) - 1u, 0u, 0u, u);
    let l = children[2u * ci];
    let r = children[2u * ci + 1u];
    place(l, d + 1u);
    place(r, d + 1u + subtree_size(l));
}
"#;

/// Uniform `n` (mirrors every kernel's `Params { n, pad×3 }`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct NParams {
    pub(crate) n: u32,
    pub(crate) _pad: [u32; 3],
}

/// Uniform for one radix pass.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SortParams {
    pub(crate) n: u32,
    pub(crate) shift: u32,
    pub(crate) nb: u32,
    pub(crate) _pad: u32,
}

/// Number of 256-element radix blocks for `n` elements.
pub(crate) fn sort_blocks(n: usize) -> u32 {
    (n as u32).div_ceil(WG)
}

/// The radix-pass uniforms for `n` (pass `p` sorts on key bits `8p..8p+8`).
pub(crate) fn sort_params(n: usize) -> [SortParams; SORT_PASSES] {
    std::array::from_fn(|p| SortParams {
        n: n as u32,
        shift: 8 * p as u32,
        nb: sort_blocks(n),
        _pad: 0,
    })
}

/// The parallel pipelines + layouts + the per-level dynamic uniform, shared by
/// [`GpuLbvhParallel`] and [`crate::fused_core::FusedCore`] (one source of truth).
pub(crate) struct ParallelKernels {
    hist_pl: wgpu::ComputePipeline,
    scan_pl: wgpu::ComputePipeline,
    scatter_pl: wgpu::ComputePipeline,
    tree_pl: wgpu::ComputePipeline,
    seed_pl: wgpu::ComputePipeline,
    agg_pl: wgpu::ComputePipeline,
    flat_pl: wgpu::ComputePipeline,
    pub(crate) sort_bgl: wgpu::BindGroupLayout,
    pub(crate) tree_bgl: wgpu::BindGroupLayout,
    pub(crate) agg_bgl: wgpu::BindGroupLayout,
    pub(crate) flat_bgl: wgpu::BindGroupLayout,
    /// `MAX_LEVELS` `Level` uniforms at `level_stride` apart (bound with a dynamic offset).
    pub(crate) level_buf: wgpu::Buffer,
    level_stride: u32,
}

/// Size of one `Level` uniform.
const LEVEL_BYTES: u64 = 16;

impl ParallelKernels {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = |label: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let sort_mod = module("par-sort", SORT_SHADER);
        let tree_mod = module("par-tree", TREE_SHADER);
        let agg_mod = module("par-agg", AGG_SHADER);
        let flat_mod = module("par-flat", FLAT_SHADER);

        let level_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(LEVEL_BYTES),
            },
            count: None,
        };
        let bgl = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        // sort: 0 params, 1 src_keys(r), 2 src_idx(r), 3 dst_keys, 4 dst_idx, 5 block_hist,
        // 6 digit_base
        let sort_bgl = bgl(
            "par-sort-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        );
        // tree: 0 params, 1 codes(r), 2 children, 3 parent, 4 node_info
        let tree_bgl = bgl(
            "par-tree-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        );
        // agg: 0 params, 1 level(dyn), 2 leaf(r), 3 children(r), 4 node_info(r),
        // 5 node_min, 6 node_max, 7 node_com
        let agg_bgl = bgl(
            "par-agg-bgl",
            &[
                uniform_entry(0),
                level_entry,
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
            ],
        );
        // flat: 0 params, 1 level(dyn), 2 children(r), 3 node_info(r), 4 order(r), 5 slot,
        // 6 slot_meta, 7 leaf_bodies
        let flat_bgl = bgl(
            "par-flat-bgl",
            &[
                uniform_entry(0),
                level_entry,
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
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
        let hist_pl = pipeline("par-rs-hist", &sort_bgl, &sort_mod, "rs_hist");
        let scan_pl = pipeline("par-rs-scan", &sort_bgl, &sort_mod, "rs_scan");
        let scatter_pl = pipeline("par-rs-scatter", &sort_bgl, &sort_mod, "rs_scatter");
        let tree_pl = pipeline("par-build-tree", &tree_bgl, &tree_mod, "build_tree");
        let seed_pl = pipeline("par-seed-leaves", &agg_bgl, &agg_mod, "seed_leaves");
        let agg_pl = pipeline("par-aggregate-level", &agg_bgl, &agg_mod, "aggregate_level");
        let flat_pl = pipeline("par-flatten-level", &flat_bgl, &flat_mod, "flatten_level");

        // One `Level { level }` per δ, at the device's uniform-offset alignment.
        let level_stride = device.limits().min_uniform_buffer_offset_alignment.max(16);
        let mut bytes = vec![0u8; (level_stride * MAX_LEVELS) as usize];
        for l in 0..MAX_LEVELS {
            let at = (l * level_stride) as usize;
            bytes[at..at + 4].copy_from_slice(&l.to_le_bytes());
        }
        let level_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("par-levels"),
            contents: &bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        ParallelKernels {
            hist_pl,
            scan_pl,
            scatter_pl,
            tree_pl,
            seed_pl,
            agg_pl,
            flat_pl,
            sort_bgl,
            tree_bgl,
            agg_bgl,
            flat_bgl,
            level_buf,
            level_stride,
        }
    }

    /// The bind-group entry for the dynamic-offset level uniform (binding 1).
    pub(crate) fn level_entry(&self) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding: 1,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.level_buf,
                offset: 0,
                size: wgpu::BufferSize::new(LEVEL_BYTES),
            }),
        }
    }

    fn pass(
        enc: &mut wgpu::CommandEncoder,
        label: &str,
        pl: &wgpu::ComputePipeline,
        bg: &wgpu::BindGroup,
        offsets: &[u32],
        groups: u32,
    ) {
        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        p.set_pipeline(pl);
        p.set_bind_group(0, bg, offsets);
        p.dispatch_workgroups(groups, 1, 1);
    }

    /// Encode the four radix passes (`bgs[p]` binds pass `p`'s src → dst; even passes A→B,
    /// odd B→A, so the result lands back in A). `n >= 1`.
    pub(crate) fn encode_sort(
        &self,
        enc: &mut wgpu::CommandEncoder,
        bgs: &[wgpu::BindGroup; SORT_PASSES],
        n: usize,
    ) {
        let nb = sort_blocks(n);
        assert!(nb <= 65_535, "radix sort supports up to 65535·256 elements");
        for bg in bgs {
            Self::pass(enc, "par-rs-hist", &self.hist_pl, bg, &[], nb);
            Self::pass(enc, "par-rs-scan", &self.scan_pl, bg, &[], 1);
            Self::pass(enc, "par-rs-scatter", &self.scatter_pl, bg, &[], nb);
        }
    }

    /// Encode the Karras build (`n >= 2`).
    pub(crate) fn encode_tree(
        &self,
        enc: &mut wgpu::CommandEncoder,
        bg: &wgpu::BindGroup,
        n: usize,
    ) {
        let groups = (n as u32 - 1).div_ceil(WG);
        Self::pass(enc, "par-build-tree", &self.tree_pl, bg, &[], groups);
    }

    /// Encode leaf seeding + the bottom-up fold, one pass per δ level, high → low (`n >= 2`).
    pub(crate) fn encode_aggregate(
        &self,
        enc: &mut wgpu::CommandEncoder,
        bg: &wgpu::BindGroup,
        n: usize,
    ) {
        Self::pass(
            enc,
            "par-seed-leaves",
            &self.seed_pl,
            bg,
            &[0],
            (n as u32).div_ceil(WG),
        );
        let groups = (n as u32 - 1).div_ceil(WG);
        for l in (0..MAX_LEVELS).rev() {
            let off = [l * self.level_stride];
            Self::pass(enc, "par-aggregate-level", &self.agg_pl, bg, &off, groups);
        }
    }

    /// Encode the DFS slot assignment, one pass per δ level, low → high (`n >= 2`).
    pub(crate) fn encode_flatten(
        &self,
        enc: &mut wgpu::CommandEncoder,
        bg: &wgpu::BindGroup,
        n: usize,
    ) {
        let groups = (n as u32 - 1).div_ceil(WG);
        for l in 0..MAX_LEVELS {
            let off = [l * self.level_stride];
            Self::pass(enc, "par-flatten-level", &self.flat_pl, bg, &off, groups);
        }
    }
}

/// Parallel GPU sort / Karras build + aggregate / DFS flatten — the standalone, readback form
/// of the kernels [`crate::fused_core::FusedCore`] runs, gated against the CPU references.
/// Allocates per call (a gate/bench tool, not the per-step path).
pub struct GpuLbvhParallel {
    device: wgpu::Device,
    queue: wgpu::Queue,
    k: ParallelKernels,
    geom_pl: wgpu::ComputePipeline,
    geom_bgl: wgpu::BindGroupLayout,
}

impl GpuLbvhParallel {
    /// Bring up the shared compute device and the parallel pipelines. Returns a typed
    /// [`GpuError`] (never panics) when no adapter is available.
    pub fn new() -> Result<Self, GpuError> {
        let crate::context::GpuContext { device, queue } = crate::context::gpu_context()?;
        let k = ParallelKernels::new(&device);
        let geom_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("par-geometry"),
            source: wgpu::ShaderSource::Wgsl(crate::lbvh_flatten::GEOMETRY_SHADER.into()),
        });
        // geometry (M4f packing): 0 params, 1 slot_meta(r), 2-4 node_min/max/com(r), 5-7 geo0..2
        let geom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("par-geom-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("par-geom-pl"),
            bind_group_layouts: &[Some(&geom_bgl)],
            immediate_size: 0,
        });
        let geom_pl = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("par-geometry"),
            layout: Some(&pl),
            module: &geom_mod,
            entry_point: Some("flatten_geometry"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(GpuLbvhParallel {
            device,
            queue,
            k,
            geom_pl,
            geom_bgl,
        })
    }

    fn storage(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn init(&self, label: &str, data: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: data,
                usage: usage | wgpu::BufferUsages::COPY_SRC,
            })
    }

    fn n_params(&self, n: usize) -> wgpu::Buffer {
        self.init(
            "par-n-params",
            bytemuck::bytes_of(&NParams {
                n: n as u32,
                _pad: [0; 3],
            }),
            wgpu::BufferUsages::UNIFORM,
        )
    }

    /// Submit `enc` plus copies of `bufs` into mappable staging, wait, and return their bytes.
    fn submit_and_read(
        &self,
        mut enc: wgpu::CommandEncoder,
        bufs: &[&wgpu::Buffer],
    ) -> Vec<Vec<u8>> {
        let staging: Vec<wgpu::Buffer> = bufs
            .iter()
            .map(|b| {
                let s = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("par-readback"),
                    size: b.size(),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                enc.copy_buffer_to_buffer(b, 0, &s, 0, b.size());
                s
            })
            .collect();
        self.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        for s in &staging {
            let tx = tx.clone();
            s.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        }
        // A poll/map failure here is a genuine GPU loss (new() validated the device).
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("gpu poll failed");
        for _ in &staging {
            rx.recv()
                .expect("map channel closed")
                .expect("gpu buffer map failed");
        }
        staging
            .iter()
            .map(|s| {
                let v = s.slice(..).get_mapped_range().to_vec();
                s.unmap();
                v
            })
            .collect()
    }

    /// Stable parallel radix sort of `codes` by `(code, original index)` — the
    /// [`galaxy_solvers::reference_sort`] order, bit-for-bit.
    pub fn sort(&mut self, codes: &[u64]) -> GpuSort {
        let n = codes.len();
        if n == 0 {
            return GpuSort {
                order: Vec::new(),
                sorted_codes: Vec::new(),
            };
        }
        let st = wgpu::BufferUsages::STORAGE;
        let iota: Vec<u32> = (0..n as u32).collect();
        let key_a = self.init("par-key-a", bytemuck::cast_slice(codes), st);
        let idx_a = self.init("par-idx-a", bytemuck::cast_slice(&iota), st);
        let key_b = self.storage("par-key-b", 8 * n as u64);
        let idx_b = self.storage("par-idx-b", 4 * n as u64);
        let hist = self.storage("par-hist", 4 * (WG * sort_blocks(n)) as u64);
        let base = self.storage("par-digit-base", 4 * WG as u64);
        let params = sort_params(n);
        let bgs: [wgpu::BindGroup; SORT_PASSES] = std::array::from_fn(|p| {
            let ub = self.init(
                "par-sort-params",
                bytemuck::bytes_of(&params[p]),
                wgpu::BufferUsages::UNIFORM,
            );
            let (sk, si, dk, di) = if p % 2 == 0 {
                (&key_a, &idx_a, &key_b, &idx_b)
            } else {
                (&key_b, &idx_b, &key_a, &idx_a)
            };
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("par-sort-bg"),
                layout: &self.k.sort_bgl,
                entries: &[
                    bg_entry(0, &ub),
                    bg_entry(1, sk),
                    bg_entry(2, si),
                    bg_entry(3, dk),
                    bg_entry(4, di),
                    bg_entry(5, &hist),
                    bg_entry(6, &base),
                ],
            })
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        self.k.encode_sort(&mut enc, &bgs, n);
        let out = self.submit_and_read(enc, &[&key_a, &idx_a]);
        GpuSort {
            sorted_codes: bytemuck::pod_collect_to_vec(&out[0][..8 * n]),
            order: bytemuck::cast_slice::<u8, u32>(&out[1])[..n].to_vec(),
        }
    }

    /// The tree + aggregate buffers for `n >= 2`, encoded into `enc`.
    fn encode_build(
        &self,
        enc: &mut wgpu::CommandEncoder,
        sorted_codes: &[u64],
        sorted_pos: &[DVec3],
        sorted_mass: &[f64],
    ) -> BuildBufs {
        let n = sorted_codes.len();
        let total = 2 * n - 1;
        let st = wgpu::BufferUsages::STORAGE;
        let leaf: Vec<[f32; 4]> = sorted_pos
            .iter()
            .zip(sorted_mass)
            .map(|(p, &m)| [p.x as f32, p.y as f32, p.z as f32, m as f32])
            .collect();
        let params = self.n_params(n);
        let codes = self.init("par-codes", bytemuck::cast_slice(sorted_codes), st);
        let leaf = self.init("par-leaf", bytemuck::cast_slice(&leaf), st);
        let children = self.storage("par-children", 8 * (n - 1) as u64);
        let parent = self.storage("par-parent", 4 * total as u64);
        let node_info = self.storage("par-node-info", 16 * (n - 1) as u64);
        let node_min = self.storage("par-node-min", 16 * total as u64);
        let node_max = self.storage("par-node-max", 16 * total as u64);
        let node_com = self.storage("par-node-com", 16 * total as u64);

        let tree_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("par-tree-bg"),
            layout: &self.k.tree_bgl,
            entries: &[
                bg_entry(0, &params),
                bg_entry(1, &codes),
                bg_entry(2, &children),
                bg_entry(3, &parent),
                bg_entry(4, &node_info),
            ],
        });
        let agg_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("par-agg-bg"),
            layout: &self.k.agg_bgl,
            entries: &[
                bg_entry(0, &params),
                self.k.level_entry(),
                bg_entry(2, &leaf),
                bg_entry(3, &children),
                bg_entry(4, &node_info),
                bg_entry(5, &node_min),
                bg_entry(6, &node_max),
                bg_entry(7, &node_com),
            ],
        });
        self.k.encode_tree(enc, &tree_bg, n);
        self.k.encode_aggregate(enc, &agg_bg, n);
        BuildBufs {
            params,
            children,
            parent,
            node_info,
            node_min,
            node_max,
            node_com,
        }
    }

    /// Karras topology + level-synchronous bottom-up aggregate over the **sorted** inputs
    /// (leaf `k` → `sorted_pos[k]`). Same contract and edge cases as
    /// [`crate::GpuLbvhBuilder::build`]. Panics if the input lengths disagree.
    pub fn build(
        &mut self,
        sorted_codes: &[u64],
        sorted_pos: &[DVec3],
        sorted_mass: &[f64],
    ) -> GpuLbvhTree {
        let n = sorted_codes.len();
        assert_eq!(sorted_pos.len(), n, "sorted_pos length must equal N");
        assert_eq!(sorted_mass.len(), n, "sorted_mass length must equal N");
        if n <= 1 {
            let p: Vec<[f32; 3]> = sorted_pos
                .iter()
                .map(|p| [p.x as f32, p.y as f32, p.z as f32])
                .collect();
            return GpuLbvhTree {
                n,
                left: Vec::new(),
                right: Vec::new(),
                parent: vec![NO_PARENT; n],
                aabb_min: p.clone(),
                aabb_max: p.clone(),
                com: p,
                mass: sorted_mass.iter().map(|&m| m as f32).collect(),
            };
        }
        let total = 2 * n - 1;
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let b = self.encode_build(&mut enc, sorted_codes, sorted_pos, sorted_mass);
        let out = self.submit_and_read(
            enc,
            &[
                &b.children,
                &b.parent,
                &b.node_min,
                &b.node_max,
                &b.node_com,
            ],
        );
        let ch: &[u32] = bytemuck::cast_slice(&out[0]);
        let mn: &[f32] = bytemuck::cast_slice(&out[2]);
        let mx: &[f32] = bytemuck::cast_slice(&out[3]);
        let cm: &[f32] = bytemuck::cast_slice(&out[4]);
        let xyz = |f: &[f32], u: usize| [f[4 * u], f[4 * u + 1], f[4 * u + 2]];
        GpuLbvhTree {
            n,
            left: (0..n - 1).map(|i| ch[2 * i]).collect(),
            right: (0..n - 1).map(|i| ch[2 * i + 1]).collect(),
            parent: bytemuck::cast_slice::<u8, u32>(&out[1])[..total].to_vec(),
            aabb_min: (0..total).map(|u| xyz(mn, u)).collect(),
            aabb_max: (0..total).map(|u| xyz(mx, u)).collect(),
            com: (0..total).map(|u| xyz(cm, u)).collect(),
            mass: (0..total).map(|u| cm[4 * u + 3]).collect(),
        }
    }

    /// [`build`](Self::build), then the level-synchronous DFS flatten and the M4f geometry
    /// gather. Same contract and edge cases as [`crate::GpuLbvhFlattener::build_flat`].
    pub fn build_flat(
        &mut self,
        sorted_codes: &[u64],
        sorted_pos: &[DVec3],
        sorted_mass: &[f64],
        order: &[u32],
    ) -> GpuLbvhFlat {
        let n = sorted_codes.len();
        assert_eq!(sorted_pos.len(), n, "sorted_pos length must equal N");
        assert_eq!(sorted_mass.len(), n, "sorted_mass length must equal N");
        assert_eq!(order.len(), n, "order length must equal N");
        if n == 0 {
            return GpuLbvhFlat::empty();
        }
        if n == 1 {
            let p = [
                sorted_pos[0].x as f32,
                sorted_pos[0].y as f32,
                sorted_pos[0].z as f32,
            ];
            return GpuLbvhFlat {
                n: 1,
                center: vec![p],
                half_extents: vec![[0.0; 3]],
                com: vec![p],
                mass: vec![sorted_mass[0] as f32],
                delta: vec![0.0],
                next: vec![1],
                body_start: vec![0],
                body_count: vec![1],
                leaf_bodies: vec![order[0]],
            };
        }
        let total = 2 * n - 1;
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let b = self.encode_build(&mut enc, sorted_codes, sorted_pos, sorted_mass);

        let order_buf = self.init(
            "par-order",
            bytemuck::cast_slice(order),
            wgpu::BufferUsages::STORAGE,
        );
        let slot = self.storage("par-slot", 4 * total as u64);
        let slot_meta = self.storage("par-slot-meta", 16 * total as u64);
        let leaf_bodies = self.storage("par-leaf-bodies", 4 * n as u64);
        let geo: [wgpu::Buffer; 3] =
            std::array::from_fn(|_| self.storage("par-geo", 16 * total as u64));
        let flat_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("par-flat-bg"),
            layout: &self.k.flat_bgl,
            entries: &[
                bg_entry(0, &b.params),
                self.k.level_entry(),
                bg_entry(2, &b.children),
                bg_entry(3, &b.node_info),
                bg_entry(4, &order_buf),
                bg_entry(5, &slot),
                bg_entry(6, &slot_meta),
                bg_entry(7, &leaf_bodies),
            ],
        });
        let geom_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("par-geom-bg"),
            layout: &self.geom_bgl,
            entries: &[
                bg_entry(0, &b.params),
                bg_entry(1, &slot_meta),
                bg_entry(2, &b.node_min),
                bg_entry(3, &b.node_max),
                bg_entry(4, &b.node_com),
                bg_entry(5, &geo[0]),
                bg_entry(6, &geo[1]),
                bg_entry(7, &geo[2]),
            ],
        });
        self.k.encode_flatten(&mut enc, &flat_bg, n);
        ParallelKernels::pass(
            &mut enc,
            "par-geometry",
            &self.geom_pl,
            &geom_bg,
            &[],
            (total as u32).div_ceil(WG),
        );
        let out = self.submit_and_read(enc, &[&slot_meta, &leaf_bodies, &geo[0], &geo[1], &geo[2]]);
        let meta: &[u32] = bytemuck::cast_slice(&out[0]);
        let g0: &[f32] = bytemuck::cast_slice(&out[2]);
        let g1: &[f32] = bytemuck::cast_slice(&out[3]);
        let g2: &[f32] = bytemuck::cast_slice(&out[4]);
        let xyz = |f: &[f32], d: usize| [f[4 * d], f[4 * d + 1], f[4 * d + 2]];
        GpuLbvhFlat {
            n,
            center: (0..total).map(|d| xyz(g0, d)).collect(),
            delta: (0..total).map(|d| g0[4 * d + 3]).collect(),
            half_extents: (0..total).map(|d| xyz(g1, d)).collect(),
            mass: (0..total).map(|d| g1[4 * d + 3]).collect(),
            com: (0..total).map(|d| xyz(g2, d)).collect(),
            next: (0..total).map(|d| meta[4 * d]).collect(),
            body_start: (0..total).map(|d| meta[4 * d + 1]).collect(),
            body_count: (0..total).map(|d| meta[4 * d + 2]).collect(),
            leaf_bodies: bytemuck::cast_slice::<u8, u32>(&out[1])[..n].to_vec(),
        }
    }
}

/// The per-call build buffers handed from [`GpuLbvhParallel::encode_build`] to readback /
/// the flatten.
struct BuildBufs {
    params: wgpu::Buffer,
    children: wgpu::Buffer,
    parent: wgpu::Buffer,
    node_info: wgpu::Buffer,
    node_min: wgpu::Buffer,
    node_max: wgpu::Buffer,
    node_com: wgpu::Buffer,
}
