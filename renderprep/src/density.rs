//! Local **number-density** estimation via the k-th nearest neighbour, and the
//! non-dimming brightness boost it drives (DESIGN.md M3: density-aware coloring,
//! the deferred pass beyond the pure progenitor map).
//!
//! The estimator is the standard k-NN density: a particle sitting in a region
//! where its k-th nearest neighbour is close is in a dense neighbourhood. In 3-D,
//!
//! ```text
//!   ρ_i = k / ( (4/3) π d_{k,i}³ )
//! ```
//!
//! where `d_{k,i}` is the distance from particle `i` to its k-th nearest neighbour
//! (**self excluded**). This is a *number* density (particles per unit volume); for
//! the equal-mass disk it is proportional to mass density, and mass-weighting is a
//! documented later refinement. The k-th NN distance is floored at a `softening`
//! length **before** cubing, so coincident / near-coincident particles (collision
//! cores, the Plummer centre) yield a finite large density rather than `+∞ → NaN`
//! that would poison the whole frame.
//!
//! `knn_density` / `knn_neighbourhood` are the production estimators: an exact
//! **kd-tree** k-nearest search (O(N log N) build, ~O(log N + k) per query,
//! rayon over targets). `reference_knn_density` / `reference_knn_neighbourhood`
//! are the brute-force **O(N²)** oracles they are gated against **bit-for-bit**
//! (`tests/knn_fast.rs`), exactly as the GPU solvers are gated against their CPU
//! references. The brute pass was the measured ceiling of the whole movie
//! pipeline at 100k–200k particles (unfurling-argent-arms S2: ~3 h of frame prep
//! per 120k run against 27 min of physics, growing as N^2.6) — this is its fix.
//!
//! Why the tree reproduces the oracle to the bit: the k-th nearest-neighbour
//! distance is an order statistic of squared distances both paths compute with
//! the same `distance_squared` expression, and the tree prunes a subtree only
//! when a valid lower bound on its distances is ≥ the current k-th candidate —
//! so no point that could lower the k-th value is ever skipped, and the value is
//! unique whatever order finds it. Ties are skipped (`<`, not `≤`) so the kept
//! set stays a valid k-set; the *index set* is unique only when no tie straddles
//! `d_k`, which is why the neighbourhood gate asserts set validity, not equality.
//!
//! The brightness mapping ([`density_boost`]) is deliberately **non-dimming**: it
//! only ever *brightens* overdense regions (cores, tidal bridges) and leaves
//! underdense regions (the diffuse tidal tails — the feature of interest) at full
//! brightness. A naive "denser → brighter, sparser → dimmer" power law would darken
//! the very streams the render is meant to reveal, because the halo dominates the
//! density field.

use galaxy_core::DVec3;
use rayon::prelude::*;

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f64::consts::PI;

/// Density-aware brightness modulation for [`crate::prepare`]. Denser regions are
/// brightened by up to a factor `1 + strength`; underdense regions are left exactly
/// at full brightness (the boost never dims). Off by default
/// (`PrepConfig.density == None`), in which case `prepare` is a bit-for-bit pure map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityColoring {
    /// Neighbour count for the k-th-NN density estimate (a typical choice is 8–32:
    /// small enough to resolve local structure, large enough to smooth shot noise).
    pub k: usize,
    /// Floor on the k-th-NN distance (length units) applied **before** cubing. Guards
    /// coincident particles against an infinite density; must be `> 0` for that guard
    /// to bite. Pick it a touch below the smallest resolved separation.
    pub softening: f64,
    /// Boost saturation: the densest regions are brightened by up to `1 + strength`.
    /// `0.0` is the identity (the frame is unchanged — equivalent to `density: None`).
    pub strength: f32,
}

/// Density-driven splat sizing for [`crate::prepare`] (M6e "size-by-density"):
/// dense regions get tight small splats, diffuse regions soft large ones, via
/// `size = base · clamp((ρ_ref/ρ)^{1/3}, min_frac, max_frac)` — the inverse
/// cube-root is the natural inter-particle-spacing law (an SPH-style adaptive
/// smoothing length). Carries its own kNN parameterization so `prepare` can share
/// one O(N²) pass between all consumers that agree on `(k, softening)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SizeByDensity {
    /// Neighbour count for the k-th-NN density estimate (see [`DensityColoring::k`]).
    pub k: usize,
    /// kNN distance floor (see [`DensityColoring::softening`]).
    pub softening: f64,
    /// Lower clamp on the size fraction (densest splats), `0 < min_frac ≤ 1`.
    pub min_frac: f32,
    /// Upper clamp on the size fraction (sparsest splats), `max_frac ≥ 1`.
    pub max_frac: f32,
}

/// Brute-force **O(N²)** reference for [`knn_density`] — the oracle the fast
/// (tree) estimator is gated against bit-for-bit, per the `reference_*` house
/// pattern (`reference_morton`/`reference_sort`/`reference_density`). Same
/// semantics, same sentinels; never the production path.
pub fn reference_knn_density(positions: &[DVec3], k: usize, softening: f64) -> Vec<f64> {
    let n = positions.len();
    // A k-th neighbour needs k *other* particles; with N ≤ k (or k == 0) there is
    // none, so the density is the defined 0.0 sentinel (the boost reads it as "no
    // neighbourhood" → no brightening).
    if k == 0 || n <= k {
        return vec![0.0; n];
    }
    // ρ = k / ((4/3)π d³) = k · (3 / 4π) / d³ — fold the constant once.
    let coeff = k as f64 * 3.0 / (4.0 * PI);
    (0..n)
        .map(|i| {
            let pi = positions[i];
            // Squared distances to every *other* particle (self excluded).
            let mut d2: Vec<f64> = (0..n)
                .filter(|&j| j != i)
                .map(|j| pi.distance_squared(positions[j]))
                .collect();
            // Only the k-th order statistic is needed — partial select, not a full
            // sort. `d2` has n-1 ≥ k entries, so index k-1 is in range. `total_cmp`
            // gives a total order (distances are finite non-negative, no NaN).
            let (_, kth, _) = d2.select_nth_unstable_by(k - 1, |a, b| a.total_cmp(b));
            let d_k = kth.sqrt().max(softening); // floor before cubing
            coeff / (d_k * d_k * d_k)
        })
        .collect()
}

/// Brute-force **O(N²)** reference for [`knn_neighbourhood`] (densities bit-for-bit
/// [`reference_knn_density`], plus any valid k-nearest index set on exact ties).
pub fn reference_knn_neighbourhood(
    positions: &[DVec3],
    k: usize,
    softening: f64,
) -> (Vec<f64>, Vec<Vec<usize>>) {
    let n = positions.len();
    if k == 0 || n <= k {
        return (vec![0.0; n], vec![Vec::new(); n]);
    }
    let coeff = k as f64 * 3.0 / (4.0 * PI);
    let mut density = Vec::with_capacity(n);
    let mut neighbours = Vec::with_capacity(n);
    for i in 0..n {
        let pi = positions[i];
        // Squared distance + index, self excluded — the same candidates as
        // reference_knn_density, just carrying identity alongside.
        let mut d2: Vec<(f64, usize)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| (pi.distance_squared(positions[j]), j))
            .collect();
        // Partial select on the k-th order statistic: the left partition plus the
        // pivot are exactly the k nearest (unordered; any valid set on ties). The
        // pivot's distance is the same d_k value the density computes, and the
        // density arithmetic below is kept operation-for-operation identical so
        // the two estimators agree bit-for-bit (gated).
        let (left, kth, _) = d2.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
        let d_k = kth.0.sqrt().max(softening); // floor before cubing
        let mut nbrs: Vec<usize> = left.iter().map(|&(_, j)| j).collect();
        nbrs.push(kth.1);
        density.push(coeff / (d_k * d_k * d_k));
        neighbours.push(nbrs);
    }
    (density, neighbours)
}

/// k-th nearest-neighbour local **number density** for every particle:
/// `ρ_i = k / ((4/3)π d_{k,i}³)`, with `d_{k,i}` the distance from `i` to its k-th
/// nearest neighbour (self excluded) floored at `softening` before cubing.
///
/// Exact kd-tree search, rayon over targets — **bit-for-bit** the brute
/// [`reference_knn_density`] (gated; see the module doc for why the equality is
/// exact and not a tolerance). Degenerate inputs are defined, not panics: with
/// `N ≤ k` (or `k == 0`) there is no k-th neighbour, so every density is `0.0` —
/// a sentinel the boost maps to "no brightening".
pub fn knn_density(positions: &[DVec3], k: usize, softening: f64) -> Vec<f64> {
    let n = positions.len();
    if k == 0 || n <= k {
        return vec![0.0; n];
    }
    let coeff = k as f64 * 3.0 / (4.0 * PI);
    let tree = KdTree::build(positions);
    (0..n)
        .into_par_iter()
        .map_init(KnnScratch::new, |scratch, i| {
            let d2_k = tree.knn(positions, i, k, scratch);
            let d_k = d2_k.sqrt().max(softening); // floor before cubing
            coeff / (d_k * d_k * d_k)
        })
        .collect()
}

/// k-NN **neighbourhood**: the densities of [`knn_density`] (bit-for-bit — gated)
/// *plus* the k nearest-neighbour **indices** per particle (self excluded,
/// unordered; any valid set on exact distance ties). The indices feed the
/// velocity-dispersion coloring (M6e), which needs the neighbour *members*, not
/// just the k-th distance.
///
/// Same kd-tree search as [`knn_density`]; the density arithmetic is kept
/// operation-for-operation identical so the two agree bit-for-bit. Degenerate
/// inputs mirror [`knn_density`]: with `N ≤ k` (or `k == 0`) every density is the
/// `0.0` sentinel and every neighbour list is empty.
pub fn knn_neighbourhood(
    positions: &[DVec3],
    k: usize,
    softening: f64,
) -> (Vec<f64>, Vec<Vec<usize>>) {
    let n = positions.len();
    if k == 0 || n <= k {
        return (vec![0.0; n], vec![Vec::new(); n]);
    }
    let coeff = k as f64 * 3.0 / (4.0 * PI);
    let tree = KdTree::build(positions);
    (0..n)
        .into_par_iter()
        .map_init(KnnScratch::new, |scratch, i| {
            let d2_k = tree.knn(positions, i, k, scratch);
            let d_k = d2_k.sqrt().max(softening); // floor before cubing
                                                  // The heap holds exactly the k kept candidates (self excluded).
            let nbrs: Vec<usize> = scratch.heap.iter().map(|c| c.j as usize).collect();
            (coeff / (d_k * d_k * d_k), nbrs)
        })
        .unzip()
}

// --------------------------------------------------------------------------
// kd-tree k-nearest search (the fast path behind knn_density / knn_neighbourhood)
// --------------------------------------------------------------------------

/// Leaf bucket size: below this a node is scanned linearly. Small enough that a
/// query touches few non-neighbours, large enough that the tree is shallow.
const KD_LEAF: usize = 12;

/// A candidate neighbour in the bounded max-heap: ordered by squared distance
/// (`total_cmp` — distances are finite non-negative, so this is a total order).
#[derive(Clone, Copy)]
struct Cand {
    d2: f64,
    j: u32,
}

impl PartialEq for Cand {
    fn eq(&self, o: &Self) -> bool {
        self.d2.total_cmp(&o.d2) == Ordering::Equal
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> Ordering {
        self.d2.total_cmp(&o.d2)
    }
}

/// Per-thread query scratch (rayon `map_init` hands one to each worker): the
/// bounded max-heap of the k best candidates and the explicit DFS stack.
struct KnnScratch {
    heap: BinaryHeap<Cand>,
    stack: Vec<(u32, f64)>,
}

impl KnnScratch {
    fn new() -> Self {
        KnnScratch {
            heap: BinaryHeap::new(),
            stack: Vec::new(),
        }
    }
}

/// One kd-tree node. Internal nodes split the range `[start, end)` of `idx` on
/// axis `dim` at coordinate `split` (left: `≤ split`, right: `≥ split` — the
/// median element itself starts the right half); leaves have `dim == LEAF`.
struct KdNode {
    start: u32,
    end: u32,
    dim: u8,
    split: f64,
    left: u32,
    right: u32,
}

const LEAF: u8 = 3;

/// Static kd-tree over a particle cloud. `idx` is a permutation of `0..n` and
/// every node owns a contiguous slice of it. The build is deterministic (the
/// median selection breaks coordinate ties by particle index), so the traversal
/// order — and therefore the neighbour *set* chosen on ties — is a pure function
/// of the input.
struct KdTree {
    idx: Vec<u32>,
    nodes: Vec<KdNode>,
}

impl KdTree {
    fn build(pos: &[DVec3]) -> Self {
        let n = pos.len();
        let mut tree = KdTree {
            idx: (0..n as u32).collect(),
            nodes: Vec::with_capacity(2 * (n / KD_LEAF + 1)),
        };
        if n > 0 {
            tree.build_node(pos, 0, n);
        }
        tree
    }

    /// Recursively build the node for `idx[start..end]`; returns its slot.
    fn build_node(&mut self, pos: &[DVec3], start: usize, end: usize) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(KdNode {
            start: start as u32,
            end: end as u32,
            dim: LEAF,
            split: 0.0,
            left: u32::MAX,
            right: u32::MAX,
        });
        let len = end - start;
        if len <= KD_LEAF {
            return id;
        }
        // Split the axis of largest extent at the median (index tie-break ⇒
        // deterministic partition). A zero-extent range is fully coincident: leave
        // it a leaf — no plane separates anything, and a linear scan is exact.
        let range = &self.idx[start..end];
        let (mut lo, mut hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
        for &j in range {
            lo = lo.min(pos[j as usize]);
            hi = hi.max(pos[j as usize]);
        }
        let ext = hi - lo;
        let dim = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        if ext[dim] <= 0.0 {
            return id;
        }
        let mid = start + len / 2;
        self.idx[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            pos[a as usize][dim]
                .total_cmp(&pos[b as usize][dim])
                .then(a.cmp(&b))
        });
        let split = pos[self.idx[mid] as usize][dim];
        let left = self.build_node(pos, start, mid);
        let right = self.build_node(pos, mid, end);
        let node = &mut self.nodes[id as usize];
        node.dim = dim as u8;
        node.split = split;
        node.left = left;
        node.right = right;
        id
    }

    /// Exact k-nearest search for particle `i` (self excluded), `k ≤ n − 1`.
    /// Returns the k-th smallest squared distance; `scratch.heap` holds exactly
    /// the k kept candidates on return (a valid k-nearest set).
    ///
    /// Prune rule: a subtree on the far side of a split plane is skipped iff the
    /// heap is full and `(q[dim] − split)²` — a valid lower bound on every
    /// distance in it — is `≥` the current k-th candidate. Skipped points thus
    /// never lie strictly inside the current k-th radius, so the final k-th value
    /// equals the brute order statistic exactly (module doc).
    fn knn(&self, pos: &[DVec3], i: usize, k: usize, scratch: &mut KnnScratch) -> f64 {
        let q = pos[i];
        let heap = &mut scratch.heap;
        let stack = &mut scratch.stack;
        heap.clear();
        stack.clear();
        stack.push((0, 0.0));
        while let Some((node_id, bound)) = stack.pop() {
            if heap.len() == k && bound >= heap.peek().map_or(f64::INFINITY, |c| c.d2) {
                continue;
            }
            let node = &self.nodes[node_id as usize];
            if node.dim == LEAF {
                for &j in &self.idx[node.start as usize..node.end as usize] {
                    let j = j as usize;
                    if j == i {
                        continue;
                    }
                    let d2 = q.distance_squared(pos[j]);
                    if heap.len() < k {
                        heap.push(Cand { d2, j: j as u32 });
                    } else if d2 < heap.peek().map_or(f64::INFINITY, |c| c.d2) {
                        heap.pop();
                        heap.push(Cand { d2, j: j as u32 });
                    }
                }
                continue;
            }
            let dim = node.dim as usize;
            let diff = q[dim] - node.split;
            let (near, far) = if diff < 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            // Far child last-in-first-out AFTER near: push far first so near pops
            // first and tightens the k-th radius before the far bound is tested.
            stack.push((far, diff * diff));
            stack.push((near, bound));
        }
        heap.peek().map_or(0.0, |c| c.d2)
    }
}

/// Local velocity dispersion `σ_v` per particle over its neighbourhood set
/// `{self} ∪ neighbours[i]`: the root-mean-square deviation from the
/// neighbourhood's mean velocity,
///
/// ```text
///   σ_i = sqrt( (1/m) Σ_{j ∈ members} |v_j − v̄|² ),   v̄ = (1/m) Σ v_j
/// ```
///
/// An empty neighbour list (the degenerate-kNN sentinel) yields `σ = 0.0` —
/// "no neighbourhood", which the color ramp maps to the cold end.
pub fn velocity_dispersion(vel: &[DVec3], neighbours: &[Vec<usize>]) -> Vec<f64> {
    neighbours
        .iter()
        .enumerate()
        .map(|(i, nbrs)| {
            if nbrs.is_empty() {
                return 0.0; // degenerate kNN — "no neighbourhood"
            }
            let m = (nbrs.len() + 1) as f64; // members: self + the k neighbours
            let sum = nbrs.iter().fold(vel[i], |s, &j| s + vel[j]);
            let mean = sum / m;
            let var = nbrs.iter().fold(vel[i].distance_squared(mean), |s, &j| {
                s + vel[j].distance_squared(mean)
            }) / m;
            var.sqrt()
        })
        .collect()
}

/// Per-particle splat sizes from local density — the [`SizeByDensity`] map:
/// `base · clamp((ρ_ref/ρ_i)^{1/3}, min_frac, max_frac)`, with `ρ_ref` the mean
/// over the *positive* densities (the same reference discipline as
/// [`density_boost`]). `ρ_i = ρ_ref` gives exactly `base`; the `0.0` sentinel
/// ("no neighbourhood") gets exactly `base` too — sizing only acts where the
/// estimate is real. Returns all-`base` when no density is positive.
///
/// Panics if the clamp band is invalid (`min_frac`/`max_frac` non-finite,
/// `min_frac ≤ 0`, or `min_frac > max_frac`) — a config bug, not a data condition.
pub fn density_sizes(density: &[f64], base: f32, min_frac: f32, max_frac: f32) -> Vec<f32> {
    assert!(
        min_frac.is_finite() && max_frac.is_finite() && min_frac > 0.0 && min_frac <= max_frac,
        "invalid size clamp band [{min_frac}, {max_frac}]"
    );
    // Reference density: the mean over the positive estimates, exactly as in
    // density_boost — a 0.0 is the "no neighbourhood" sentinel and gets base size.
    let (sum, count) = density
        .iter()
        .filter(|&&d| d > 0.0)
        .fold((0.0, 0usize), |(s, c), &d| (s + d, c + 1));
    if count == 0 {
        return vec![base; density.len()];
    }
    let rho_ref = sum / count as f64;
    density
        .iter()
        .map(|&d| {
            if d > 0.0 {
                // (ρ_ref/ρ)^⅓ is the inter-particle-spacing ratio: exactly 1 at the
                // reference (cbrt(1) = 1, so ρ = ρ_ref sizes exactly `base`).
                let frac = ((rho_ref / d).cbrt() as f32).clamp(min_frac, max_frac);
                base * frac
            } else {
                base // sentinel: no estimate, no resizing
            }
        })
        .collect()
}

/// Per-particle brightness multiplier from local density — **mean-referenced and
/// non-dimming**:
///
/// ```text
///   boost_i = 1 + strength · ( 1 − ρ_ref / max(ρ_i, ρ_ref) )
/// ```
///
/// where `ρ_ref` is the mean over the *positive* densities (a `0.0` estimate means
/// "no neighbourhood", not a real void, so it is excluded from the reference and
/// receives boost `1`). The result is bounded in `[1, 1 + strength]`, monotone
/// non-decreasing in `ρ_i`, and exactly `1` wherever `ρ_i ≤ ρ_ref` — so the tidal
/// tails keep full brightness while cores and bridges glow. Returns all-`1.0`
/// (identity) when `strength == 0` or no density is positive.
pub fn density_boost(density: &[f64], strength: f32) -> Vec<f32> {
    if strength == 0.0 {
        return vec![1.0; density.len()];
    }
    // Reference density: the mean over the *positive* estimates. A 0.0 is a "no
    // neighbourhood" sentinel (degenerate / boundary), not a real void, so it is
    // excluded from the reference and receives boost 1 below.
    let (sum, count) = density
        .iter()
        .filter(|&&d| d > 0.0)
        .fold((0.0, 0usize), |(s, c), &d| (s + d, c + 1));
    if count == 0 {
        return vec![1.0; density.len()];
    }
    let rho_ref = sum / count as f64;
    density
        .iter()
        .map(|&d| {
            // 1 + strength·(1 − ρ_ref / max(d, ρ_ref)): exactly 1 for d ≤ ρ_ref
            // (including the d = 0 sentinel), rising monotonically toward 1+strength
            // as d → ∞. Bounded, and never below 1 — the boost never dims.
            let frac = 1.0 - rho_ref / d.max(rho_ref);
            1.0 + strength * frac as f32
        })
        .collect()
}
