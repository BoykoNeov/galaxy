//! [`Lbvh`]: a Barnes-Hut force solver built on a Morton-code **Linear BVH**
//! (Karras 2012 binary radix tree) instead of the octree — the CPU f64 reference
//! for the future **GPU-resident** Morton/LBVH build.
//!
//! ## Why this exists
//! [`crate::BarnesHut`] / [`crate::FlatTree`] build an *octree* on the CPU; the GPU
//! [`galaxy_gpu::GpuTree`](../../galaxy_gpu/index.html) only *traverses* it. The next
//! scaling step (DESIGN M4) is a build that runs entirely on the GPU. The GPU-shaped
//! build algorithm is the LBVH pipeline: bounding box → Morton codes → sort → Karras
//! binary radix tree → bottom-up aggregation. This module implements that pipeline in
//! **CPU f64**, exactly mirroring how [`crate::FlatTree`]'s CPU f64 walk is the oracle
//! for the GPU traversal: it is the algorithmic + numerical reference each future GPU
//! stage (Morton kernel, GPU sort, tree-build kernel, aggregation) is gated against.
//!
//! ## The tree is a *binary* radix tree, not an octree
//! Karras gives exactly `N` leaves (one per particle, in Morton-sorted order) and
//! `N-1` internal nodes = `2N-1` nodes total, each internal node with exactly two
//! children. A node is a leaf iff `body_count > 0` (always 1 here). Opening uses the
//! same Barnes (1994) form as the octree walk, but the cell size is the node's AABB
//! longest side `s = max(2·half_extents)` rather than an octree cube's `2·half`.
//!
//! ## Determinism
//! Morton ties (particles in the same 2²⁰-per-axis cell, or coincident) are broken by
//! original index in the sort *and* in the Karras `δ` prefix test, so the tree
//! topology — and therefore the forces — are a deterministic function of the input.
//!
//! ## Key resolution: 20 bits per axis (G1c)
//! Keys were 30-bit (10 bits per axis) until G1c. On a galaxy whose box is stretched by a
//! few far particles (S3c: one at r = 442, half the mass inside r = 0.74) a 1024³ grid has
//! cells 0.47 wide, so 95 % of particles shared a code, the tie-break split them by array
//! index instead of space, and the GPU traversal ran ~20× its uniform-cloud cost (plan
//! `resumed-silicon-torrent.md`, G1). The key is now the 60-bit Morton interleave of 20-bit
//! lanes, carried in a `u64` as two 30-bit words — see [`morton_key`].

use galaxy_core::{DVec3, ForceSolver, State};

/// Morton grid resolution per axis: 20 bits ⇒ 2²⁰ cells per axis ⇒ a 60-bit key
/// ([`morton_key`]).
const MORTON_BITS: u32 = 20;

/// Spread the low 10 bits of `v` so consecutive bits sit 3 apart (`b9…b0` →
/// `b9 0 0 b8 0 0 … b0`), the per-axis step of a 3D Morton interleave. Bits above
/// bit 9 are discarded by the initial mask.
fn expand10(v: u32) -> u32 {
    let mut x = v & 0x3ff;
    x = (x | (x << 16)) & 0x030000ff;
    x = (x | (x << 8)) & 0x0300f00f;
    x = (x | (x << 4)) & 0x030c30c3;
    x = (x | (x << 2)) & 0x09249249;
    x
}

/// Interleave three 10-bit lane coordinates into one 30-bit Morton code:
/// `expand10(x) | expand10(y)<<1 | expand10(z)<<2`.
fn morton3(x: u32, y: u32, z: u32) -> u32 {
    expand10(x) | (expand10(y) << 1) | (expand10(z) << 2)
}

/// The Morton sort key of three 20-bit lanes: the 60-bit interleave (bit `3k + a` = bit `k`
/// of lane `a`), stored in a `u64` as two 30-bit words — the interleave of the lanes' **high**
/// 10 bits in bits 32..62 and of their **low** 10 bits in bits 0..30 (bits 30, 31 and 63 are
/// zero). Interleaving high and low halves separately is exactly the 60-bit interleave split at
/// bit 30, so the key orders identically to the true 60-bit code, and its common-prefix lengths
/// are a strictly increasing function of the true ones (+2 within the high word, +4 within the
/// low) — all the Karras build ever compares. The GPU carries it as `vec2<u32>(low, high)`,
/// which is this `u64`'s little-endian byte layout.
pub fn morton_key(lanes: [u32; 3]) -> u64 {
    let hi = morton3(lanes[0] >> 10, lanes[1] >> 10, lanes[2] >> 10);
    let lo = morton3(lanes[0] & 0x3ff, lanes[1] & 0x3ff, lanes[2] & 0x3ff);
    ((hi as u64) << 32) | lo as u64
}

/// Quantize a position into its three 20-bit Morton lanes. `bmin` is the cube's low
/// corner and `scale = cells / size` maps a coordinate into `[0, cells)`; each lane is
/// floored and clamped to `[0, cells-1]` (the `(1+1e-9)` bbox pad keeps interior points
/// off the upper edge, but degenerate/2D inputs can still land there — clamp guards it).
fn morton_lanes(p: DVec3, bmin: DVec3, scale: f64) -> [u32; 3] {
    let cells = 1u32 << MORTON_BITS;
    let q = |v: f64| -> u32 { (v.floor().max(0.0) as u32).min(cells - 1) };
    [
        q((p.x - bmin.x) * scale),
        q((p.y - bmin.y) * scale),
        q((p.z - bmin.z) * scale),
    ]
}

/// The root bounding-cube convention shared by the CPU build and the GPU-build gate:
/// a cube (`bmin` low corner, `size` edge) with `scale = cells / size` mapping a
/// coordinate into `[0, cells)`. The single source of truth for the pad/floor constants
/// so the GPU port (which reconstructs these in f32) has one thing to match.
#[derive(Clone, Copy, Debug)]
pub struct MortonBounds {
    /// Low corner of the bounding cube.
    pub bmin: DVec3,
    /// Cube edge length (`2·half`).
    pub size: f64,
    /// Quantization scale `cells / size` (`cells = 2²⁰`).
    pub scale: f64,
}

/// Reference (f64) Morton quantization: the exact prologue of [`LbvhFlat::build`],
/// exposed so the deferred GPU-resident build stage can be gated against it. Holds the
/// bounding cube, the per-particle quantized lanes `[x, y, z]` (each in `[0, 2²⁰)`),
/// and the 60-bit [`morton_key`]s. The GPU stage runs this same pipeline in f32; the
/// gate compares **lanes** (±1 tolerance), since a 1-bit lane change jumps the code by a
/// large power of two.
#[derive(Clone, Debug)]
pub struct MortonReference {
    /// The bounding cube + quantization scale.
    pub bounds: MortonBounds,
    /// Per-particle quantized lanes `[x, y, z]`, each in `[0, 2²⁰)`.
    pub lanes: Vec<[u32; 3]>,
    /// Per-particle 60-bit Morton keys ([`morton_key`] of the lanes).
    pub codes: Vec<u64>,
}

/// Compute the reference bounding cube and Morton codes for `pos` (f64). This is the
/// exact bbox + quantization prologue [`LbvhFlat::build`] uses — extracted so it is the
/// single source of truth for the pad/floor/scale convention and can serve as the oracle
/// for the GPU Morton+bbox build stage. `pos` must be non-empty.
///
/// Convention (must be preserved by any GPU port): cube center `0.5·(lo+hi)`, half
/// `(0.5·(hi−lo).max_element()).max(1e-12)·(1+1e-9)`, `bmin = center − half`,
/// `size = 2·half`, `scale = 2²⁰ / size`, lane `= floor((p−bmin)·scale)` clamped to
/// `[0, 2²⁰ − 1]`.
pub fn reference_morton(pos: &[DVec3]) -> MortonReference {
    assert!(
        !pos.is_empty(),
        "reference_morton requires a non-empty system"
    );
    let mut lo = pos[0];
    let mut hi = pos[0];
    for &p in pos {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let center = (lo + hi) * 0.5;
    let half = (0.5 * (hi - lo).max_element()).max(1e-12) * (1.0 + 1e-9);
    let bmin = center - DVec3::splat(half);
    let size = 2.0 * half;
    let scale = (1u32 << MORTON_BITS) as f64 / size;

    let lanes: Vec<[u32; 3]> = pos.iter().map(|&p| morton_lanes(p, bmin, scale)).collect();
    let codes: Vec<u64> = lanes.iter().map(|&l| morton_key(l)).collect();
    MortonReference {
        bounds: MortonBounds { bmin, size, scale },
        lanes,
        codes,
    }
}

/// Deterministic Morton sort: the permutation `order` of `0..codes.len()` that sorts the
/// bodies by `(code, original index)` ascending. Extracted from [`LbvhFlat::build`] so it is
/// the single source of truth for the tie-break convention and can serve as the oracle for
/// the GPU sort stage (exactly as [`reference_morton`] is the oracle for the GPU Morton+bbox
/// stage).
///
/// The key is the **pair** `(code, index)`: equal codes (same Morton cell, or coincident
/// particles) break ties by ascending original index. Because `index` is unique, the
/// resulting permutation is a *total* order — a deterministic function of `codes` alone —
/// and any correct stable sort keyed on `code` over the input order `0..n` reproduces it.
/// That is the exact ordering a GPU radix sort must match (bit-for-bit; the sort is pure
/// integer, so there is no precision caveat here, unlike the f32 Morton stage).
pub fn reference_sort(codes: &[u64]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..codes.len() as u32).collect();
    order.sort_by_key(|&i| (codes[i as usize], i));
    order
}

/// Augmented-key common-prefix length δ(a, b) over the **sorted** array (Karras 2012).
/// The augmented key is `(code, sorted_position)`: when two codes are equal the prefix
/// extends into the position bits (`64 + clz(a ^ b)`), so all keys are distinct and the
/// tree topology is well-defined even for coincident particles. Out-of-range ⇒ −1.
/// Range: `[0, 96)` — which bounds the number of distinct prefix lengths (tree levels)
/// the GPU's level-synchronous passes walk.
fn delta(codes: &[u64], a: i64, b: i64) -> i64 {
    let n = codes.len() as i64;
    if b < 0 || b >= n {
        return -1;
    }
    let (ca, cb) = (codes[a as usize], codes[b as usize]);
    if ca == cb {
        // Codes tie: extend into the (distinct) sorted positions.
        64 + (a as u32 ^ b as u32).leading_zeros() as i64
    } else {
        (ca ^ cb).leading_zeros() as i64
    }
}

/// A reference to a child in the Karras tree: a leaf (index into the sorted order) or
/// an internal node (index into the `internal` array).
#[derive(Clone, Copy)]
struct ChildRef {
    leaf: bool,
    idx: usize,
}

/// One Karras internal node: its two children, resolved by [`karras_node`].
#[derive(Clone, Copy)]
struct Internal {
    left: ChildRef,
    right: ChildRef,
}

/// Build one Karras internal node `ii` (of the `N-1` nodes) from the sorted `codes`
/// (Karras 2012, *Maximizing Parallelism in the Construction of BVHs*, Algorithms 3–4).
/// Internal node `ii` owns a contiguous range of leaves; `determineRange` finds its far
/// end via the δ direction + exponential/binary search, and the split (via δ over the
/// range's own prefix) partitions it into two children. Duplicate codes are handled by
/// δ's position extension, so every node splits deterministically.
///
/// The single Karras node builder, shared by [`reference_karras`] (which assembles all
/// `N-1` nodes into the unified-index [`KarrasTree`]) so the CPU build and the GPU
/// tree-build oracle agree on the tie-break **bit-for-bit** — a second Karras that
/// disagreed would be silent topology drift. The GPU port replicates this
/// exact search; note the indices are **signed** (`delta` returns −1 for out-of-range
/// probes) — a `u32` port breaks at the range boundaries.
fn karras_node(codes: &[u64], ii: usize) -> Internal {
    let d0 = |a: i64, b: i64| delta(codes, a, b);
    let i = ii as i64;
    // Direction of the range: toward the neighbour sharing the longer prefix.
    let dir: i64 = if d0(i, i + 1) > d0(i, i - 1) { 1 } else { -1 };
    let delta_min = d0(i, i - dir);
    // Exponential search for an upper bound on the range length.
    let mut l_max: i64 = 2;
    while d0(i, i + l_max * dir) > delta_min {
        l_max *= 2;
    }
    // Binary search for the exact far end.
    let mut l: i64 = 0;
    let mut t = l_max / 2;
    while t > 0 {
        if d0(i, i + (l + t) * dir) > delta_min {
            l += t;
        }
        t /= 2;
    }
    let j = i + l * dir; // other end of the leaf range
                         // Binary search for the split position within [i, j] (by the range prefix).
    let delta_node = d0(i, j);
    let mut s: i64 = 0;
    let mut t = l;
    loop {
        t = (t + 1) / 2; // ceil-halve
        if d0(i, i + (s + t) * dir) > delta_node {
            s += t;
        }
        if t <= 1 {
            break;
        }
    }
    let gamma = i + s * dir + dir.min(0); // split: last leaf of the left child
    let (lo, hi) = (i.min(j), i.max(j));
    let left = ChildRef {
        leaf: lo == gamma, // left child is a leaf iff it is a single leaf
        idx: gamma as usize,
    };
    let right = ChildRef {
        leaf: hi == gamma + 1,
        idx: (gamma + 1) as usize,
    };
    Internal { left, right }
}

/// Sentinel parent index for the root of a [`KarrasTree`] (it has no parent). Also the
/// value a GPU atomic-flag bottom-up walk stops at.
pub const NO_PARENT: u32 = u32::MAX;

/// The Karras binary radix tree in the **canonical unified node index space** the
/// GPU-resident build targets — the topology oracle for the deferred GPU Karras
/// tree-build kernel (exactly as [`reference_sort`] is the oracle for the GPU sort).
///
/// Unified index convention: the `N` leaves occupy `[0, N)` (in Morton-sorted order) and
/// the `N-1` internal nodes occupy `[N, 2N-1)` (internal node `i` at `N+i`; the root is
/// internal 0 ⇒ unified index `N`). A unified index `u` is a **leaf iff `u < N`**, so no
/// tag bit is needed. `parent[root] == NO_PARENT`.
///
/// Because the topology is a pure-integer function of the sorted codes (δ over `u64`), a
/// GPU port must reproduce this **bit-for-bit** given the same `sorted_codes` — there is
/// no f32 divergence in this step (that lives upstream, in the Morton codes).
#[derive(Clone, Debug)]
pub struct KarrasTree {
    /// Number of leaves `N`.
    pub n: usize,
    /// Left child (unified index) of each of the `N-1` internal nodes.
    pub left: Vec<u32>,
    /// Right child (unified index) of each of the `N-1` internal nodes.
    pub right: Vec<u32>,
    /// Parent (unified index) of every node, indexed by unified index (`len 2N-1`).
    /// The root's entry is [`NO_PARENT`].
    pub parent: Vec<u32>,
}

/// Build the reference Karras tree over the **sorted** `sorted_codes` (as produced by
/// [`reference_sort`] / the GPU sort). Emits the canonical unified layout with parent
/// pointers — the parents the recursion-based CPU [`flatten`] never needs but a GPU
/// atomic-flag bottom-up walk does. Shares [`karras_node`] with the CPU build so the
/// topology is identical. `sorted_codes` must be non-empty.
pub fn reference_karras(sorted_codes: &[u64]) -> KarrasTree {
    let n = sorted_codes.len();
    assert!(n > 0, "reference_karras requires a non-empty system");
    let n_internal = n - 1;
    let mut left = vec![0u32; n_internal];
    let mut right = vec![0u32; n_internal];
    let mut parent = vec![NO_PARENT; 2 * n - 1];
    // Leaf child → its own index; internal child `idx` → unified index `N + idx`.
    let unify = |c: ChildRef| -> u32 {
        if c.leaf {
            c.idx as u32
        } else {
            (n + c.idx) as u32
        }
    };
    for i in 0..n_internal {
        let node = karras_node(sorted_codes, i);
        let (lu, ru) = (unify(node.left), unify(node.right));
        left[i] = lu;
        right[i] = ru;
        let me = (n + i) as u32;
        parent[lu as usize] = me;
        parent[ru as usize] = me;
    }
    KarrasTree {
        n,
        left,
        right,
        parent,
    }
}

/// Bottom-up aggregate (f64) of a [`KarrasTree`], indexed by unified node index
/// (`len 2N-1` each) — the reference the GPU atomic-flag aggregation is gated against.
/// `sorted_pos`/`sorted_mass` are the leaf payload in the tree's leaf order (leaf `k` →
/// `sorted_pos[k]`), i.e. gathered by the Morton sort's permutation.
#[derive(Clone, Debug)]
pub struct KarrasAgg {
    /// AABB low corner per unified node.
    pub aabb_min: Vec<DVec3>,
    /// AABB high corner per unified node.
    pub aabb_max: Vec<DVec3>,
    /// Aggregate centre of mass per unified node.
    pub com: Vec<DVec3>,
    /// Aggregate mass per unified node.
    pub mass: Vec<f64>,
}

/// Fold `tree` bottom-up into per-node AABB / centre-of-mass / mass, using the same
/// fixed-order [`fold_agg`] combine as [`flatten`]. The oracle for the GPU atomic-flag
/// aggregation stage: min/max folds are exact and order-independent (bit-exact vs an
/// f32 GPU fold), while com/mass are the f64 values the GPU f32 result is toleranced
/// against.
pub fn reference_aggregate(
    tree: &KarrasTree,
    sorted_pos: &[DVec3],
    sorted_mass: &[f64],
) -> KarrasAgg {
    let n = tree.n;
    assert_eq!(sorted_pos.len(), n, "sorted_pos length must equal N");
    assert_eq!(sorted_mass.len(), n, "sorted_mass length must equal N");
    let total = 2 * n - 1;
    let mut agg = KarrasAgg {
        aabb_min: vec![DVec3::ZERO; total],
        aabb_max: vec![DVec3::ZERO; total],
        com: vec![DVec3::ZERO; total],
        mass: vec![0.0; total],
    };
    // Root is internal 0 (unified index N) for N > 1, else the single leaf 0.
    let root = if n == 1 { 0 } else { n as u32 };
    agg_node(root, tree, sorted_pos, sorted_mass, &mut agg);
    agg
}

/// Recursively fold the subtree rooted at unified index `u`, writing each node's
/// aggregate into `out` and returning it for the parent fold.
fn agg_node(
    u: u32,
    tree: &KarrasTree,
    sorted_pos: &[DVec3],
    sorted_mass: &[f64],
    out: &mut KarrasAgg,
) -> Agg {
    let ui = u as usize;
    let a = if ui < tree.n {
        // Leaf: its own position/mass is the whole aggregate.
        Agg {
            mass: sorted_mass[ui],
            com: sorted_pos[ui],
            min: sorted_pos[ui],
            max: sorted_pos[ui],
        }
    } else {
        let i = ui - tree.n;
        let la = agg_node(tree.left[i], tree, sorted_pos, sorted_mass, out);
        let ra = agg_node(tree.right[i], tree, sorted_pos, sorted_mass, out);
        fold_agg(la, ra)
    };
    out.aabb_min[ui] = a.min;
    out.aabb_max[ui] = a.max;
    out.com[ui] = a.com;
    out.mass[ui] = a.mass;
    a
}

/// Aggregate accumulated bottom-up for one subtree.
#[derive(Clone, Copy)]
struct Agg {
    mass: f64,
    com: DVec3,
    min: DVec3,
    max: DVec3,
}

/// One node of an [`LbvhFlat`] — the Karras binary tree linearized into a DFS
/// pre-order array with skip pointers, the same stackless form as [`crate::FlatNode`]
/// so a future GPU kernel is a direct mirror of the existing traversal.
#[derive(Clone, Copy, Debug)]
pub struct LbvhNode {
    /// AABB geometric center.
    pub center: DVec3,
    /// AABB half-extents (per axis). `2·half_extents` is the box size; the opening
    /// criterion uses its longest component as the cell size `s`.
    pub half_extents: DVec3,
    /// Aggregate center of mass.
    pub com: DVec3,
    /// Aggregate mass.
    pub mass: f64,
    /// |com − center| (Barnes 1994 opening-criterion correction).
    pub delta: f64,
    /// Skip pointer: one past this node's whole subtree in DFS pre-order. A node's
    /// first child is `self+1`; not opening jumps to `next`. `next > self` always,
    /// so the stackless walk strictly increases and terminates.
    pub next: u32,
    /// Leaf: start offset into [`LbvhFlat::leaf_bodies`]. Unused (0) for internal nodes.
    pub body_start: u32,
    /// Leaf body count — **`body_count > 0` iff leaf** (always 1 for an LBVH leaf).
    pub body_count: u32,
}

/// The Karras binary radix tree flattened into DFS pre-order with skip pointers —
/// the stackless representation a GPU kernel walks with a single index. f64 geometry
/// (a GPU consumer narrows to f32). The build is the CPU reference for the deferred
/// GPU-resident Morton/LBVH build; the walk is the exact f64 analogue of the GPU kernel.
pub struct LbvhFlat {
    /// DFS pre-order nodes; the root is index 0.
    pub nodes: Vec<LbvhNode>,
    /// Concatenated leaf body indices (original particle indices), sliced per leaf by
    /// `body_start` / `body_count`. For an LBVH this is a permutation of `0..N`.
    pub leaf_bodies: Vec<u32>,
}

impl LbvhFlat {
    /// Build the LBVH and linearize it to DFS pre-order with skip pointers, driving the
    /// **staged reference chain** that mirrors the GPU-resident pipeline stage-for-stage:
    /// [`reference_morton`] → [`reference_sort`] → gather → [`reference_karras`] →
    /// [`reference_aggregate`] → [`reference_flatten`]. `pos` must be non-empty (the caller
    /// handles N=0 before building).
    ///
    /// Routing the build through the same oracles each GPU stage is gated against (rather
    /// than a fused recursive build) is what makes the CPU path a *stage-for-stage* mirror
    /// of the GPU: the flatten in particular is now [`reference_flatten`], the M4f oracle.
    /// The flatten is still recursive, so this is **reference-scale** (tree depth bounds
    /// the stack); the deferred GPU-resident build is where scale is addressed.
    pub fn build(pos: &[DVec3], mass: &[f64]) -> LbvhFlat {
        let n = pos.len();
        assert!(n > 0, "LbvhFlat::build requires a non-empty system");

        // Root bounding cube + Morton codes — the single-source-of-truth reference
        // prologue (same convention as `barnes_hut::Octree::build_serial`: pad + floor,
        // so quantization never lands an interior point on the top edge). This is the
        // exact pipeline the GPU Morton+bbox build stage is gated against.
        let codes = reference_morton(pos).codes;

        // Deterministic sort by (code, original index) — the GPU-sort oracle. Gather the
        // codes and leaf payload into that sorted order (the pre-gather the GPU build/
        // aggregate/flatten stages all consume; leaf `k` → `sorted_pos[k]`).
        let order = reference_sort(&codes);
        let sorted_codes: Vec<u64> = order.iter().map(|&i| codes[i as usize]).collect();
        let sorted_pos: Vec<DVec3> = order.iter().map(|&i| pos[i as usize]).collect();
        let sorted_mass: Vec<f64> = order.iter().map(|&i| mass[i as usize]).collect();

        // Karras topology (unified-index pointer tree) → bottom-up aggregate → flatten to
        // DFS pre-order with skip pointers. Each is the CPU oracle for its GPU stage.
        let tree = reference_karras(&sorted_codes);
        let agg = reference_aggregate(&tree, &sorted_pos, &sorted_mass);
        reference_flatten(&tree, &agg, &order)
    }

    /// f64 reference traversal: acceleration on `target` from a stackless walk of the
    /// flat tree, Barnes (1994) opening criterion with opening angle `theta` and
    /// softening `eps2 = ε²`. Excludes the self term. Returns a value needing `× g`,
    /// matching the [`crate::FlatTree::accel`] convention.
    pub fn accel(
        &self,
        target: usize,
        pos: &[DVec3],
        mass: &[f64],
        theta: f64,
        eps2: f64,
    ) -> DVec3 {
        let xp = pos[target];
        let mut a = DVec3::ZERO;
        let mut node = 0u32;
        let n_nodes = self.nodes.len() as u32;
        // Stackless walk: `node` strictly increases (open → node+1, else → next > node),
        // so this terminates in ≤ n_nodes steps with no stack.
        while node < n_nodes {
            let nd = &self.nodes[node as usize];
            if nd.mass <= 0.0 {
                node = nd.next;
                continue;
            }
            if nd.body_count > 0 {
                // Leaf: exact direct sum over its bodies, excluding the self term.
                let end = nd.body_start + nd.body_count;
                for k in nd.body_start..end {
                    let b = self.leaf_bodies[k as usize] as usize;
                    if b == target {
                        continue;
                    }
                    let dx = pos[b] - xp;
                    let r2 = dx.length_squared() + eps2;
                    a += dx * (mass[b] / (r2 * r2.sqrt()));
                }
                node = nd.next;
            } else {
                // Internal: never approximate a cell that contains the target. The cell
                // size is the AABB's longest side (a binary node may be non-cubic).
                let he = nd.half_extents;
                let inside = (xp.x - nd.center.x).abs() <= he.x
                    && (xp.y - nd.center.y).abs() <= he.y
                    && (xp.z - nd.center.z).abs() <= he.z;
                let dx = nd.com - xp;
                let d2 = dx.length_squared();
                let s = 2.0 * he.max_element();
                let d = d2.sqrt();
                // Barnes (1994): accept the monopole when s ≤ θ·(d − delta).
                if !inside && theta * (d - nd.delta) >= s {
                    let r2 = d2 + eps2;
                    a += dx * (nd.mass / (r2 * r2.sqrt()));
                    node = nd.next;
                } else {
                    node += 1; // open: descend to the first child
                }
            }
        }
        a
    }
}

/// Flatten a [`KarrasTree`] + its [`KarrasAgg`] into the DFS pre-order skip-pointer
/// [`LbvhFlat`] form — the CPU f64 **oracle for the deferred GPU DFS-flatten stage**
/// (DESIGN M4f), completing the `reference_morton`/`reference_sort`/`reference_karras`/
/// `reference_aggregate` set. It consumes the *aggregated pointer tree* rather than
/// re-deriving geometry, so the CPU build ([`LbvhFlat::build`]) is now a stage-for-stage
/// mirror of the GPU pipeline (build → aggregate → flatten).
///
/// `order` maps a sorted leaf back to its **original** particle index: leaf at unified
/// index `k` (`k < N`) emits `leaf_bodies[…] = order[k]`, so the flat form's leaves carry
/// original indices (the traversal excludes the self term by original index). `order` must
/// have length `N` (the same permutation [`reference_sort`] produced).
///
/// The layout is the strict-binary DFS pre-order the stackless walk relies on: children
/// emitted left-then-right, so a node's first child is `self+1`, its `next` skip pointer is
/// one past its whole subtree, and `next > self` always. Geometry (`center`/`half_extents`/
/// `delta`) is derived from the node's aggregate AABB/com exactly as [`LbvhFlat::accel`]
/// consumes it; a GPU port derives the same in f32 (min/max exact, `delta = |com − center|`
/// an f32-lossy sqrt → tolerance).
pub fn reference_flatten(tree: &KarrasTree, agg: &KarrasAgg, order: &[u32]) -> LbvhFlat {
    let n = tree.n;
    assert_eq!(order.len(), n, "order length must equal N");
    let mut nodes: Vec<LbvhNode> = Vec::with_capacity(2 * n - 1);
    let mut leaf_bodies: Vec<u32> = Vec::with_capacity(n);
    // Root is internal 0 (unified index N) for N > 1, else the single leaf 0.
    let root = if n == 1 { 0 } else { n as u32 };
    flatten_unified(root, tree, agg, order, &mut nodes, &mut leaf_bodies);
    LbvhFlat { nodes, leaf_bodies }
}

/// Recursively emit the subtree rooted at unified index `u` into DFS pre-order, patching
/// each node's `next` skip pointer once its subtree is laid down. Reads geometry from the
/// precomputed `agg` (no re-folding), so the emitted values are bit-identical to the
/// aggregate the GPU stage produced. Children are emitted left-then-right.
fn flatten_unified(
    u: u32,
    tree: &KarrasTree,
    agg: &KarrasAgg,
    order: &[u32],
    nodes: &mut Vec<LbvhNode>,
    leaf_bodies: &mut Vec<u32>,
) {
    let ui = u as usize;
    let me = nodes.len();
    if ui < tree.n {
        // Leaf: its aggregate is just its own position/mass (min == max == com == pos).
        let body_start = leaf_bodies.len() as u32;
        leaf_bodies.push(order[ui]);
        nodes.push(LbvhNode {
            center: agg.com[ui],
            half_extents: DVec3::ZERO,
            com: agg.com[ui],
            mass: agg.mass[ui],
            delta: 0.0,
            next: me as u32 + 1,
            body_start,
            body_count: 1,
        });
        return;
    }

    // Internal: reserve this node's slot, emit both children, then fill from `agg[u]`.
    nodes.push(LbvhNode {
        center: DVec3::ZERO,
        half_extents: DVec3::ZERO,
        com: DVec3::ZERO,
        mass: 0.0,
        delta: 0.0,
        next: 0, // patched below
        body_start: 0,
        body_count: 0,
    });
    let i = ui - tree.n;
    flatten_unified(tree.left[i], tree, agg, order, nodes, leaf_bodies);
    flatten_unified(tree.right[i], tree, agg, order, nodes, leaf_bodies);

    let (mn, mx) = (agg.aabb_min[ui], agg.aabb_max[ui]);
    let center = (mn + mx) * 0.5;
    nodes[me] = LbvhNode {
        center,
        half_extents: (mx - mn) * 0.5,
        com: agg.com[ui],
        mass: agg.mass[ui],
        delta: (agg.com[ui] - center).length(),
        next: nodes.len() as u32,
        body_start: 0,
        body_count: 0,
    };
}

/// Fold two child aggregates into their parent in fixed `(left, right)` order — the
/// deterministic combine at the heart of the bottom-up aggregation (mass sum,
/// mass-weighted centre of mass with a geometric-midpoint fallback when both children
/// are massless, and the AABB union). Used by [`reference_aggregate`] (the CPU build's
/// aggregate stage and the GPU-aggregation oracle) so the fold is identical
/// bit-for-bit. This is the CPU analogue of the Karras atomic-**flag** combine: a fixed
/// child order, **not** a float `atomicAdd`, so the result is order-independent.
fn fold_agg(la: Agg, ra: Agg) -> Agg {
    let mass = la.mass + ra.mass;
    let com = if mass > 0.0 {
        (la.com * la.mass + ra.com * ra.mass) / mass
    } else {
        (la.min + la.max + ra.min + ra.max) * 0.25
    };
    Agg {
        mass,
        com,
        min: la.min.min(ra.min),
        max: la.max.max(ra.max),
    }
}

/// Barnes-Hut force solver over a Morton-code Linear BVH. Same `(g, softening, theta)`
/// semantics and Plummer-softened kernel as [`crate::BarnesHut`], so it is directly
/// comparable — an O(N log N) monopole approximation that reproduces direct summation
/// as `theta → 0`. Pure CPU f64; the reference for the deferred GPU-resident build.
#[derive(Clone, Copy, Debug)]
pub struct Lbvh {
    /// Gravitational constant.
    pub g: f64,
    /// Plummer softening length ε.
    pub softening: f64,
    /// Opening angle θ. Smaller = more accurate, more work.
    pub theta: f64,
}

impl Lbvh {
    pub fn new(g: f64, softening: f64, theta: f64) -> Self {
        Self {
            g,
            softening,
            theta,
        }
    }
}

impl ForceSolver for Lbvh {
    fn accelerations(&mut self, state: &State, acc: &mut [DVec3]) {
        let n = state.len();
        assert_eq!(acc.len(), n, "acc length must match particle count");
        if n == 0 {
            return;
        }
        let flat = LbvhFlat::build(&state.pos, &state.mass);
        let eps2 = self.softening * self.softening;
        // Per-target gather in a fixed skip-pointer order — deterministic (each acc[i]
        // is one independent accumulation; no cross-target reassociation).
        for (i, a) in acc.iter_mut().enumerate() {
            *a = flat.accel(i, &state.pos, &state.mass, self.theta, eps2) * self.g;
        }
    }

    /// Softened potential energy — delegated to the shared f64 reduction, identical to
    /// [`crate::BarnesHut`] (still O(N²); a periodic diagnostic, not the per-step path).
    fn potential_energy(&self, state: &State) -> f64 {
        crate::potential::potential_energy_parallel(state, self.g, self.softening)
    }
}

#[cfg(test)]
mod morton_tests {
    //! Unit tests for the Morton primitives (private; the physics/structural gates
    //! live in `solvers/tests/lbvh.rs`). Hand-checkable bit spreading + monotonicity.
    use super::{expand10, morton3, morton_key, reference_morton, MORTON_BITS};
    use galaxy_core::DVec3;

    #[test]
    fn expand10_spreads_bits_by_three() {
        // Each set input bit lands 3 positions apart in the output.
        assert_eq!(expand10(0b0), 0b0);
        assert_eq!(expand10(0b1), 0b1);
        assert_eq!(expand10(0b11), 0b1001);
        assert_eq!(expand10(0b111), 0b1001001);
        // Top bit of the 10-bit lane → bit 27 of the 30-bit code.
        assert_eq!(expand10(1 << 9), 1 << 27);
        // Only the low 10 bits participate.
        assert_eq!(expand10(0xFFFF_FC00), 0);
    }

    #[test]
    fn morton3_places_lanes_on_interleaved_bits() {
        assert_eq!(morton3(0, 0, 0), 0);
        assert_eq!(morton3(1, 0, 0), 0b001); // x → bit 0
        assert_eq!(morton3(0, 1, 0), 0b010); // y → bit 1
        assert_eq!(morton3(0, 0, 1), 0b100); // z → bit 2
        assert_eq!(morton3(1, 1, 1), 0b111);
    }

    #[test]
    fn morton3_is_monotone_along_a_single_axis() {
        // With the other two lanes fixed at 0, increasing one lane must not decrease
        // the code (the space-filling curve is order-preserving along an axis).
        let mut prev = 0;
        for x in 0..1024u32 {
            let c = morton3(x, 0, 0);
            if x > 0 {
                assert!(c > prev, "morton3 not monotone in x at {x}");
            }
            prev = c;
        }
    }

    /// Brute-force 60-bit interleave: bit `3k + a` of the result is bit `k` of lane `a`.
    fn interleave60(l: [u32; 3]) -> u64 {
        let mut c = 0u64;
        for k in 0..20 {
            for (a, &lane) in l.iter().enumerate() {
                c |= (((lane >> k) & 1) as u64) << (3 * k + a);
            }
        }
        c
    }

    /// LCG in [0, 1).
    fn lcg(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed | 1;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    #[test]
    fn morton_key_is_the_60bit_interleave_split_into_two_30bit_words() {
        let mut next = lcg(0x60B17);
        let lane = |x: f64| ((x * (1u64 << MORTON_BITS) as f64) as u32).min((1 << MORTON_BITS) - 1);
        let mut pairs = Vec::new();
        for _ in 0..20_000 {
            let l = [lane(next()), lane(next()), lane(next())];
            let true60 = interleave60(l);
            let key = morton_key(l);
            assert_eq!(key >> 32, true60 >> 30, "high word = bits 30..60 of {l:?}");
            assert_eq!(
                key & 0xFFFF_FFFF,
                true60 & 0x3FFF_FFFF,
                "low word = bits 0..30"
            );
            pairs.push((key, true60));
        }
        // Same order as the true 60-bit code.
        pairs.sort_unstable();
        assert!(
            pairs.windows(2).all(|w| w[0].1 <= w[1].1),
            "key order == 60-bit order"
        );
        // Corners.
        assert_eq!(morton_key([0, 0, 0]), 0);
        let top = (1 << MORTON_BITS) - 1;
        assert_eq!(
            morton_key([top, top, top]),
            (0x3FFF_FFFFu64 << 32) | 0x3FFF_FFFF
        );
    }

    /// The G1c motivation as a gate: a Hernquist cusp (scale 0.5) plus ONE particle at
    /// r ≈ 440 — the S3c snapshot shape, where 30-bit keys left 95 % of particles sharing a
    /// code. With 20-bit lanes almost every particle has its own cell.
    #[test]
    fn reference_morton_resolves_a_cusp_with_a_far_outlier() {
        let mut next = lcg(0xC05B);
        let n = 50_000;
        let mut pos: Vec<DVec3> = (0..n - 1)
            .map(|_| {
                let s = (next() * 0.95).sqrt();
                let r = 0.5 * s / (1.0 - s);
                let ct = 2.0 * next() - 1.0;
                let st = (1.0 - ct * ct).sqrt();
                let ph = std::f64::consts::TAU * next();
                DVec3::new(r * st * ph.cos(), r * st * ph.sin(), r * ct)
            })
            .collect();
        pos.push(DVec3::new(440.0, -12.0, 3.0));
        let m = reference_morton(&pos);
        assert!(m.lanes.iter().flatten().all(|&l| l < 1 << MORTON_BITS));
        let mut c = m.codes.clone();
        c.sort_unstable();
        c.dedup();
        let shared = 1.0 - c.len() as f64 / n as f64;
        assert!(
            shared < 0.01,
            "{:.2} % of particles share a Morton key",
            100.0 * shared
        );
    }
}
