//! G1a gates: the **parallel** GPU LBVH build stages ([`GpuLbvhParallel`]) — the scale
//! refinement the M4d/M4e/M4f single-invocation kernels named and deferred.
//!
//! Why these exist: at the S3c galaxy scale (137k particles) the three single-thread stages
//! (sort, bottom-up aggregate, flatten structure) cost ~250 ms per gravity evaluation on an
//! RTX 5090 (plan `resumed-silicon-torrent.md`, G1 diagnosis). The parallel replacements must
//! compute the **same** tree:
//!
//! * **sort / topology / flatten structure are pure integer ⇒ bit-exact** vs the CPU
//!   references (`reference_sort`, `reference_karras`, `reference_flatten`) — any correct
//!   implementation reproduces them, so there is no tolerance to hide behind.
//! * **AABB min/max are exact** under f32 widening (min/max pick a leaf coordinate).
//! * **com / mass / delta are f32 folds ⇒ the existing tolerance** (a different shader may
//!   contract/round differently from the serial one, so not bit-exact vs it).
//!
//! The cases are the ones a *parallel* sort/scatter/flatten breaks on and a serial one
//! cannot: N not a multiple of the 256-wide workgroup, N spanning many workgroups (≥ 2¹⁷),
//! all codes equal (ordering then rests entirely on the index tie-break **across workgroup
//! boundaries** — the stability trap), a monotone chain, heavy synthetic duplicates (the
//! S3c-snapshot regime under the old 30-bit keys, where 95 % of particles shared a code), and a
//! galaxy-like cloud (dense cusp + one far outlier) that the 60-bit keys (G1c) resolve.
//!
//! GPU-gated: without a wgpu adapter `GpuLbvhParallel::new` returns `NoAdapter` and the
//! tests fail loudly (the M4c–M4f convention).

#![allow(clippy::needless_range_loop)]

use galaxy_core::DVec3;
use galaxy_gpu::{GpuLbvhFlat, GpuLbvhFlattener, GpuLbvhParallel, GpuLbvhTree, GpuSorter};
use galaxy_solvers::{
    reference_aggregate, reference_flatten, reference_karras, reference_morton, reference_sort,
    LbvhFlat, NO_PARENT,
};

fn par() -> GpuLbvhParallel {
    GpuLbvhParallel::new().expect("wgpu adapter required for GPU parallel-build tests")
}

/// LCG in [0, 1) (same generator as the other GPU-LBVH tests).
fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed | 1;
    move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

/// Uniform cube of half-width `r`.
fn cloud(seed: u64, n: usize, r: f64) -> Vec<DVec3> {
    let mut next = lcg(seed);
    (0..n)
        .map(|_| DVec3::new(next() - 0.5, next() - 0.5, next() - 0.5) * (2.0 * r))
        .collect()
}

/// Galaxy-like: a Hernquist-profile cusp (scale 0.5, truncated at r ≈ 19) plus ONE far
/// outlier at r ≈ 440 that stretches the Morton box ~20× — the S3c-snapshot shape where
/// most particles shared a 30-bit code before G1c.
fn galaxy(seed: u64, n: usize) -> Vec<DVec3> {
    let mut next = lcg(seed);
    let mut pos: Vec<DVec3> = (0..n - 1)
        .map(|_| {
            // Hernquist M(<r)/M = (r/(r+a))² ⇒ r = a·√u/(1−√u); cap u so r ≤ 20.
            let u = next() * 0.95;
            let s = u.sqrt();
            let r = 0.5 * s / (1.0 - s);
            let ct = 2.0 * next() - 1.0;
            let st = (1.0 - ct * ct).sqrt();
            let ph = std::f64::consts::TAU * next();
            DVec3::new(r * st * ph.cos(), r * st * ph.sin(), r * ct)
        })
        .collect();
    pos.push(DVec3::new(440.0, -12.0, 3.0));
    pos
}

/// Positive masses in [0.5, 1.5).
fn masses(seed: u64, n: usize) -> Vec<f64> {
    let mut next = lcg(seed);
    (0..n).map(|_| 0.5 + next()).collect()
}

/// Arbitrary keys in the two-word 60-bit Morton key space (`galaxy_solvers::morton_key`).
fn random_codes(seed: u64, n: usize) -> Vec<u64> {
    let mut next = lcg(seed);
    let mut word = move || (next() * (1u64 << 30) as f64) as u64;
    (0..n).map(|_| (word() << 32) | word()).collect()
}

/// `reference_morton` → `reference_sort` → gather: the inputs the build/flatten stages see.
fn sorted_inputs(pos: &[DVec3], mass: &[f64]) -> (Vec<u64>, Vec<DVec3>, Vec<f64>, Vec<u32>) {
    let codes = reference_morton(pos).codes;
    let order = reference_sort(&codes);
    let sc = order.iter().map(|&i| codes[i as usize]).collect();
    let sp = order.iter().map(|&i| pos[i as usize]).collect();
    let sm = order.iter().map(|&i| mass[i as usize]).collect();
    (sc, sp, sm, order)
}

fn narrow(pos: &[DVec3]) -> Vec<DVec3> {
    pos.iter()
        .map(|p| DVec3::new(p.x as f32 as f64, p.y as f32 as f64, p.z as f32 as f64))
        .collect()
}

// ---------------------------------------------------------------------------
// sort — bit-exact vs reference_sort
// ---------------------------------------------------------------------------

fn assert_sort(p: &mut GpuLbvhParallel, codes: &[u64], what: &str) {
    let got = p.sort(codes);
    let want = reference_sort(codes);
    assert_eq!(got.order.len(), codes.len(), "{what}: order length");
    assert!(
        got.order == want,
        "{what}: parallel sort order must equal reference_sort bit-for-bit (first diff at {:?})",
        got.order.iter().zip(&want).position(|(a, b)| a != b)
    );
    let want_codes: Vec<u64> = want.iter().map(|&i| codes[i as usize]).collect();
    assert_eq!(got.sorted_codes, want_codes, "{what}: sorted codes");
}

/// Random codes at sizes straddling the 256-wide workgroup and spanning many workgroups.
#[test]
fn parallel_sort_matches_reference_across_sizes() {
    let mut p = par();
    for &n in &[1usize, 2, 3, 255, 256, 257, 511, 4000, 65_537, 131_075] {
        assert_sort(
            &mut p,
            &random_codes(n as u64 ^ 0x5157, n),
            &format!("random n={n}"),
        );
    }
}

/// All codes equal across ~274 workgroups: the result is ordered purely by the index
/// tie-break, so any unstable scatter (in-block or across blocks) shows up as a
/// non-identity permutation.
#[test]
fn parallel_sort_all_equal_is_identity_across_workgroups() {
    let n = 70_001;
    let codes = vec![0x2AAA_AAAA_2AAA_AAAAu64 & 0x3FFF_FFFF_3FFF_FFFF; n];
    let got = par().sort(&codes);
    assert_eq!(
        got.order,
        (0..n as u32).collect::<Vec<_>>(),
        "stable ⇒ identity"
    );
}

/// Few distinct values (≈ the S3c 95 %-shared regime) — long equal runs crossing blocks.
#[test]
fn parallel_sort_heavy_duplicates() {
    let mut next = lcg(0xD0D0);
    let n = 100_003;
    let codes: Vec<u64> = (0..n).map(|_| ((next() * 300.0) as u64) << 29).collect();
    assert_sort(&mut par(), &codes, "300 distinct values");
}

/// Each byte position alone carries the order — localises a broken pass.
#[test]
fn parallel_sort_each_byte_pass() {
    let mut p = par();
    for shift in [0u32, 8, 16, 24, 32, 40, 48, 56] {
        let mut next = lcg(0xB17E ^ shift as u64);
        let codes: Vec<u64> = (0..5000)
            .map(|_| (((next() * 256.0) as u64) << shift) & 0x3FFF_FFFF_3FFF_FFFF)
            .collect();
        assert_sort(&mut p, &codes, &format!("byte at shift {shift}"));
    }
}

/// Reverse-sorted and already-sorted inputs.
#[test]
fn parallel_sort_reverse_and_sorted() {
    let mut p = par();
    let n = 20_000u64;
    let rev: Vec<u64> = (0..n).rev().map(|i| i * 37 * 0x1_0000_0003).collect();
    assert_sort(&mut p, &rev, "reverse");
    let fwd: Vec<u64> = (0..n).map(|i| i * 37 * 0x1_0000_0003).collect();
    assert_sort(&mut p, &fwd, "sorted");
}

/// Agrees with the serial reference-grade GPU sort too (same device).
#[test]
fn parallel_sort_matches_serial_gpu_sort() {
    let codes = reference_morton(&galaxy(0x6A1, 20_000)).codes;
    let serial = GpuSorter::new().expect("wgpu adapter").sort(&codes);
    let parallel = par().sort(&codes);
    assert_eq!(parallel.order, serial.order);
    assert_eq!(parallel.sorted_codes, serial.sorted_codes);
}

#[test]
fn parallel_sort_empty() {
    let got = par().sort(&[]);
    assert!(got.order.is_empty() && got.sorted_codes.is_empty());
}

// ---------------------------------------------------------------------------
// build — topology bit-exact, AABB exact, com/mass tolerance
// ---------------------------------------------------------------------------

fn assert_structural(t: &GpuLbvhTree) {
    let n = t.n;
    let total = 2 * n - 1;
    let root = if n == 1 { 0 } else { n };
    let mut cc = vec![0u32; total];
    for i in 0..n.saturating_sub(1) {
        cc[t.left[i] as usize] += 1;
        cc[t.right[i] as usize] += 1;
    }
    for u in 0..total {
        if u == root {
            assert_eq!(cc[u], 0, "root is nobody's child");
            assert_eq!(t.parent[u], NO_PARENT, "root parent is NO_PARENT");
        } else {
            assert_eq!(cc[u], 1, "every non-root node has one parent (@{u})");
        }
    }
}

fn assert_build(p: &mut GpuLbvhParallel, sc: &[u64], sp: &[DVec3], sm: &[f64], r: f64) {
    let n = sc.len();
    let gpu = p.build(sc, sp, sm);
    let refr = reference_karras(sc);
    assert_eq!(gpu.n, n);
    assert!(
        gpu.left == refr.left,
        "left children bit-exact vs reference_karras"
    );
    assert!(
        gpu.right == refr.right,
        "right children bit-exact vs reference_karras"
    );
    assert!(
        gpu.parent == refr.parent,
        "parents bit-exact vs reference_karras"
    );
    assert_structural(&gpu);

    let pos_f = narrow(sp);
    let mass_f: Vec<f64> = sm.iter().map(|&m| m as f32 as f64).collect();
    let agg = reference_aggregate(&refr, &pos_f, &mass_f);
    let com_tol = 1e-3 * r + 1e-5;
    for u in 0..2 * n - 1 {
        for a in 0..3 {
            assert_eq!(
                gpu.aabb_min[u][a] as f64,
                agg.aabb_min[u].to_array()[a],
                "aabb_min exact @{u}"
            );
            assert_eq!(
                gpu.aabb_max[u][a] as f64,
                agg.aabb_max[u].to_array()[a],
                "aabb_max exact @{u}"
            );
            assert!(
                (gpu.com[u][a] as f64 - agg.com[u].to_array()[a]).abs() <= com_tol,
                "com within f32 tol @{u} axis {a}: {} vs {}",
                gpu.com[u][a],
                agg.com[u].to_array()[a]
            );
        }
        assert!(
            (gpu.mass[u] as f64 - agg.mass[u]).abs() <= 1e-4 * agg.mass[u].max(1.0),
            "mass within f32 tol @{u}: {} vs {}",
            gpu.mass[u],
            agg.mass[u]
        );
    }
}

#[test]
fn parallel_build_matches_reference_on_clouds() {
    let mut p = par();
    for (seed, n) in [(3u64, 4000usize), (17, 257), (271, 131_075)] {
        let pos = cloud(seed, n, 3.0);
        let (sc, sp, sm, _) = sorted_inputs(&pos, &masses(seed ^ 0xABCD, n));
        assert_build(&mut p, &sc, &sp, &sm, 3.0);
    }
}

#[test]
fn parallel_build_galaxy_like() {
    let pos = galaxy(0x6A1A, 60_000);
    let (sc, sp, sm, _) = sorted_inputs(&pos, &masses(0x6A1B, pos.len()));
    // G1c: 20-bit lanes give almost every particle its own key even with the box stretched
    // ~20× by the outlier (30-bit keys left most of them sharing one).
    let mut uniq = sc.clone();
    uniq.dedup();
    assert!(
        uniq.len() as f64 > 0.99 * sc.len() as f64,
        "keys must resolve the cusp ({} distinct of {})",
        uniq.len(),
        sc.len()
    );
    assert_build(&mut par(), &sc, &sp, &sm, 440.0);
}

#[test]
fn parallel_build_all_equal_codes() {
    let n = 9_000;
    let sc = vec![42u64; n];
    let sp = cloud(0x5A, n, 2.0);
    assert_build(&mut par(), &sc, &sp, &masses(0x5B, n), 2.0);
}

#[test]
fn parallel_build_monotone_chain() {
    let n = 4096;
    let sc: Vec<u64> = (0..n as u64).collect();
    let sp = cloud(0xC0FFEE, n, 4.0);
    assert_build(&mut par(), &sc, &sp, &masses(0xBEE, n), 4.0);
}

#[test]
fn parallel_build_single_and_two() {
    let mut p = par();
    let one = p.build(&[7], &[DVec3::new(1.0, 2.0, 3.0)], &[2.5]);
    assert_eq!(one.n, 1);
    assert!(one.left.is_empty());
    assert_eq!(one.parent, vec![NO_PARENT]);
    assert_eq!(one.aabb_min[0], [1.0, 2.0, 3.0]);
    assert_eq!(one.mass[0], 2.5);
    let pos = vec![DVec3::new(-1.0, 0.0, 0.0), DVec3::new(1.0, 0.0, 0.0)];
    let (sc, sp, sm, _) = sorted_inputs(&pos, &[1.0, 3.0]);
    assert_build(&mut p, &sc, &sp, &sm, 1.0);
}

// ---------------------------------------------------------------------------
// build_flat — structure bit-exact, geometry tolerance, full-open walk
// ---------------------------------------------------------------------------

fn reference_flat(sc: &[u64], sp: &[DVec3], sm: &[f64], order: &[u32]) -> LbvhFlat {
    let tree = reference_karras(sc);
    let mass_f: Vec<f64> = sm.iter().map(|&m| m as f32 as f64).collect();
    let agg = reference_aggregate(&tree, &narrow(sp), &mass_f);
    reference_flatten(&tree, &agg, order)
}

fn walk_leaves(flat: &GpuLbvhFlat) -> Vec<u32> {
    let total = flat.next.len() as u32;
    let (mut out, mut node, mut steps) = (Vec::new(), 0u32, 0u32);
    while node < total {
        assert!(
            steps <= 2 * total + 2,
            "walk did not terminate (bad skip pointers)"
        );
        steps += 1;
        let ni = node as usize;
        if flat.body_count[ni] > 0 {
            let s = flat.body_start[ni] as usize;
            out.extend_from_slice(&flat.leaf_bodies[s..s + flat.body_count[ni] as usize]);
            node = flat.next[ni];
        } else {
            node += 1;
        }
    }
    out
}

fn assert_flat(
    p: &mut GpuLbvhParallel,
    sc: &[u64],
    sp: &[DVec3],
    sm: &[f64],
    order: &[u32],
    r: f64,
) {
    let n = sc.len();
    let total = 2 * n - 1;
    let gpu = p.build_flat(sc, sp, sm, order);
    let refr = reference_flat(sc, sp, sm, order);
    assert_eq!(gpu.n, n);
    assert_eq!(gpu.next.len(), total);
    for d in 0..total {
        assert_eq!(gpu.next[d], refr.nodes[d].next, "next bit-exact @slot {d}");
        assert_eq!(
            gpu.body_start[d], refr.nodes[d].body_start,
            "body_start bit-exact @slot {d}"
        );
        assert_eq!(
            gpu.body_count[d], refr.nodes[d].body_count,
            "body_count bit-exact @slot {d}"
        );
    }
    assert!(gpu.leaf_bodies == refr.leaf_bodies, "leaf_bodies bit-exact");

    let tol = 1e-3 * r + 1e-5;
    for d in 0..total {
        let nd = &refr.nodes[d];
        for a in 0..3 {
            assert!(
                (gpu.center[d][a] as f64 - nd.center.to_array()[a]).abs() <= tol,
                "center @slot {d}"
            );
            assert!(
                (gpu.half_extents[d][a] as f64 - nd.half_extents.to_array()[a]).abs() <= tol,
                "half_extents @slot {d}"
            );
            assert!(
                (gpu.com[d][a] as f64 - nd.com.to_array()[a]).abs() <= tol,
                "com @slot {d}"
            );
        }
        assert!(
            (gpu.mass[d] as f64 - nd.mass).abs() <= 1e-4 * nd.mass.max(1.0),
            "mass @slot {d}"
        );
        assert!(
            (gpu.delta[d] as f64 - nd.delta).abs() <= tol,
            "delta @slot {d}"
        );
    }

    let mut visited = walk_leaves(&gpu);
    assert_eq!(visited, gpu.leaf_bodies, "walk order == leaf_bodies");
    visited.sort_unstable();
    assert_eq!(
        visited,
        (0..n as u32).collect::<Vec<_>>(),
        "each body exactly once"
    );
}

#[test]
fn parallel_flatten_matches_reference_on_clouds() {
    let mut p = par();
    for (seed, n) in [(3u64, 4000usize), (19, 257), (0xBEEF, 131_075)] {
        let pos = cloud(seed, n, 5.0);
        let (sc, sp, sm, order) = sorted_inputs(&pos, &masses(seed ^ 0xF00D, n));
        assert_flat(&mut p, &sc, &sp, &sm, &order, 5.0);
    }
}

#[test]
fn parallel_flatten_galaxy_like() {
    let pos = galaxy(0x6A1C, 60_000);
    let (sc, sp, sm, order) = sorted_inputs(&pos, &masses(0x6A1D, pos.len()));
    assert_flat(&mut par(), &sc, &sp, &sm, &order, 440.0);
}

#[test]
fn parallel_flatten_degenerate_topologies() {
    let mut p = par();
    // Monotone chain (distinct sorted codes), identity order.
    let n = 4096;
    let sc: Vec<u64> = (0..n as u64).collect();
    let id: Vec<u32> = (0..n as u32).collect();
    assert_flat(
        &mut p,
        &sc,
        &cloud(0xC0, n, 4.0),
        &masses(0xC1, n),
        &id,
        4.0,
    );
    // All-equal codes: the whole tree is the position tie-break.
    let n = 9_000;
    let sc = vec![42u64; n];
    let id: Vec<u32> = (0..n as u32).collect();
    assert_flat(
        &mut p,
        &sc,
        &cloud(0x5A, n, 2.0),
        &masses(0x5B, n),
        &id,
        2.0,
    );
    // Coincident leaves: zero-extent boxes everywhere.
    let pos = vec![DVec3::new(1.5, -2.0, 0.25); 600];
    let (sc, sp, sm, order) = sorted_inputs(&pos, &masses(99, pos.len()));
    assert_flat(&mut p, &sc, &sp, &sm, &order, 2.0);
}

/// Same structure as the serial reference-grade GPU flatten, bit for bit (same device).
#[test]
fn parallel_flatten_matches_serial_gpu_flatten() {
    let pos = galaxy(0x5E7, 20_000);
    let (sc, sp, sm, order) = sorted_inputs(&pos, &masses(0x5E8, pos.len()));
    let serial = GpuLbvhFlattener::new()
        .expect("wgpu adapter")
        .build_flat(&sc, &sp, &sm, &order);
    let parallel = par().build_flat(&sc, &sp, &sm, &order);
    assert_eq!(parallel.next, serial.next);
    assert_eq!(parallel.body_start, serial.body_start);
    assert_eq!(parallel.body_count, serial.body_count);
    assert_eq!(parallel.leaf_bodies, serial.leaf_bodies);
}

#[test]
fn parallel_flatten_is_bit_deterministic() {
    let pos = galaxy(0x50, 30_000);
    let (sc, sp, sm, order) = sorted_inputs(&pos, &masses(0x51, pos.len()));
    let mut p = par();
    let a = p.build_flat(&sc, &sp, &sm, &order);
    let b = p.build_flat(&sc, &sp, &sm, &order);
    assert_eq!(a.next, b.next);
    assert_eq!(a.leaf_bodies, b.leaf_bodies);
    assert_eq!(a.center, b.center);
    assert_eq!(a.half_extents, b.half_extents);
    assert_eq!(a.com, b.com);
    assert_eq!(a.mass, b.mass);
    assert_eq!(a.delta, b.delta);
}

#[test]
fn parallel_flatten_single_two_empty() {
    let mut p = par();
    let one = p.build_flat(&[5], &[DVec3::new(2.0, -1.0, 0.5)], &[1.25], &[0]);
    assert_eq!(one.next, vec![1]);
    assert_eq!(one.body_count, vec![1]);
    assert_eq!(one.leaf_bodies, vec![0]);
    assert_eq!(one.com[0], [2.0, -1.0, 0.5]);
    let pos = vec![DVec3::new(-1.0, 0.0, 0.0), DVec3::new(1.0, 0.0, 0.0)];
    let (sc, sp, sm, order) = sorted_inputs(&pos, &[1.0, 3.0]);
    assert_flat(&mut p, &sc, &sp, &sm, &order, 1.0);
    let empty = p.build_flat(&[], &[], &[], &[]);
    assert_eq!(empty.n, 0);
    assert!(empty.next.is_empty() && empty.leaf_bodies.is_empty());
}
