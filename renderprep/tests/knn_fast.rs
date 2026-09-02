//! The fast (tree) k-NN estimator vs the brute-force **reference** oracle
//! (`reference_knn_density` / `reference_knn_neighbourhood`), per the house
//! `reference_*` pattern: the production `knn_density` / `knn_neighbourhood` must
//! reproduce the oracle **bit-for-bit** on every cloud — uniform, clustered with a
//! large density contrast, heavily tied lattices, coincident particles — plus the
//! sentinel rules on degenerate inputs.
//!
//! Why bit-for-bit and not a tolerance: the k-th nearest-neighbour distance is an
//! order statistic of squared distances the two estimators compute with the same
//! `distance_squared` expression, so the *value* is unique whatever search order
//! finds it (ties agree on the value by definition). Any difference at all is a
//! dropped / double-counted candidate or a wrong prune, never rounding. The
//! neighbour *index set* is only unique when no exact tie straddles the k-th
//! distance, so the set gate asserts validity (k distinct others, all within
//! `d_k`, the farthest exactly at `d_k`) rather than equality.
//!
//! Motivation (unfurling-argent-arms S2 RESULT): the brute pass was the measured
//! ceiling of the whole pipeline at 100k–200k particles — ~3 h of frame prep per
//! 120k run against 27 min of physics, growing as N^2.6.

use galaxy_core::DVec3;
use galaxy_renderprep::{
    knn_density, knn_neighbourhood, reference_knn_density, reference_knn_neighbourhood,
};
use proptest::prelude::*;

// ---------- clouds ----------

/// Deterministic LCG uniform in [0, 1).
fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed | 1;
    move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

/// Uniform random cloud in a cube of edge `scale`.
fn uniform(seed: u64, n: usize, scale: f64) -> Vec<DVec3> {
    let mut next = lcg(seed);
    (0..n)
        .map(|_| DVec3::new(next() - 0.5, next() - 0.5, next() - 0.5) * scale)
        .collect()
}

/// A dense Gaussian core of `n_core` particles (σ = `core_sigma`) inside a diffuse
/// uniform halo of `n_halo` particles spanning `halo_scale` — the cusp-in-a-halo
/// density contrast the real snapshots have, which is where a grid with one global
/// cell size degrades and where a tree must not.
fn clustered(
    seed: u64,
    n_core: usize,
    core_sigma: f64,
    n_halo: usize,
    halo_scale: f64,
) -> Vec<DVec3> {
    let mut next = lcg(seed);
    let mut pts = Vec::with_capacity(n_core + n_halo);
    for _ in 0..n_core {
        // Box–Muller pairs → three Gaussian coordinates.
        let (u1, u2, u3, u4) = (next().max(1e-300), next(), next().max(1e-300), next());
        let r1 = (-2.0 * u1.ln()).sqrt();
        let r2 = (-2.0 * u3.ln()).sqrt();
        let (s1, c1) = (std::f64::consts::TAU * u2).sin_cos();
        let (s2, _) = (std::f64::consts::TAU * u4).sin_cos();
        pts.push(DVec3::new(r1 * c1, r1 * s1, r2 * s2) * core_sigma);
    }
    for _ in 0..n_halo {
        pts.push(DVec3::new(next() - 0.5, next() - 0.5, next() - 0.5) * halo_scale);
    }
    pts
}

/// A cubic lattice — every particle has 6 neighbours at distance 1, 12 at √2, 8 at
/// √3: exact ties at every shell, the adversarial case for a k-th order statistic.
fn lattice(side: usize) -> Vec<DVec3> {
    let mut pts = Vec::with_capacity(side * side * side);
    for x in 0..side {
        for y in 0..side {
            for z in 0..side {
                pts.push(DVec3::new(x as f64, y as f64, z as f64));
            }
        }
    }
    pts
}

// ---------- the set-validity oracle ----------

/// Assert `neighbours[i]` is a valid k-nearest set for particle `i`: exactly `k`
/// distinct indices, none equal to `i`, every member within the reference `d_k`
/// and the farthest member exactly at `d_k` (squared distances compared exactly).
fn assert_valid_k_set(pos: &[DVec3], i: usize, nbrs: &[usize], k: usize, dk2_ref: f64) {
    assert_eq!(nbrs.len(), k, "particle {i}: wrong neighbour count");
    assert!(!nbrs.contains(&i), "particle {i}: self in neighbours");
    let mut dedup = nbrs.to_vec();
    dedup.sort_unstable();
    dedup.dedup();
    assert_eq!(dedup.len(), k, "particle {i}: duplicate neighbours");
    let mut far = 0.0_f64;
    for &j in nbrs {
        let d2 = pos[i].distance_squared(pos[j]);
        assert!(d2 <= dk2_ref, "particle {i}: member {j} beyond d_k");
        far = far.max(d2);
    }
    assert_eq!(far, dk2_ref, "particle {i}: farthest member is not at d_k");
}

/// The reference k-th squared distance per particle, derived from the reference
/// neighbourhood (self-consistent by the density.rs gates).
fn reference_dk2(pos: &[DVec3], k: usize) -> Vec<f64> {
    let (_, nbrs) = reference_knn_neighbourhood(pos, k, 0.0);
    (0..pos.len())
        .map(|i| {
            nbrs[i]
                .iter()
                .map(|&j| pos[i].distance_squared(pos[j]))
                .fold(0.0_f64, f64::max)
        })
        .collect()
}

// ---------- bit-for-bit density gates ----------

#[test]
fn uniform_cloud_density_matches_reference_bit_for_bit() {
    let pos = uniform(0xA11CE, 1500, 4.0);
    for k in [1, 8, 32] {
        for softening in [0.0, 0.05] {
            assert_eq!(
                knn_density(&pos, k, softening),
                reference_knn_density(&pos, k, softening),
                "k={k} softening={softening}"
            );
        }
    }
}

#[test]
fn clustered_cloud_density_matches_reference_bit_for_bit() {
    // 1000:1 density contrast — a 0.02-σ core inside a 20-unit halo.
    let pos = clustered(0xC0DE, 800, 0.02, 800, 20.0);
    for k in [4, 16, 32] {
        assert_eq!(
            knn_density(&pos, k, 1e-3),
            reference_knn_density(&pos, k, 1e-3),
            "k={k}"
        );
    }
}

#[test]
fn lattice_ties_match_reference_bit_for_bit() {
    // k straddling every tied shell: 6 at d=1, 18 at √2, 26 at √3.
    let pos = lattice(7);
    for k in [1, 5, 6, 7, 17, 18, 19, 26, 27] {
        assert_eq!(
            knn_density(&pos, k, 0.0),
            reference_knn_density(&pos, k, 0.0),
            "k={k}"
        );
    }
}

#[test]
fn coincident_particles_match_reference_bit_for_bit() {
    // Stacks of exactly coincident particles (a collision core at the softening
    // floor) mixed with a spread population; k both below and above the stack size.
    let mut pos = uniform(0xDEAD, 200, 2.0);
    for _ in 0..10 {
        pos.push(DVec3::new(0.3, -0.2, 0.1));
    }
    for _ in 0..5 {
        pos.push(DVec3::ZERO);
    }
    for k in [1, 4, 9, 10, 11, 20] {
        for softening in [0.0, 0.1] {
            let fast = knn_density(&pos, k, softening);
            let reference = reference_knn_density(&pos, k, softening);
            assert_eq!(fast, reference, "k={k} softening={softening}");
            if softening > 0.0 {
                assert!(fast.iter().all(|d| d.is_finite()));
            }
        }
    }
}

#[test]
fn k_equals_n_minus_one_makes_everyone_a_neighbour() {
    // The widest legal k: every other particle is in the set, d_k = the farthest.
    let pos = uniform(0xBEEF, 40, 3.0);
    let k = pos.len() - 1;
    assert_eq!(
        knn_density(&pos, k, 0.0),
        reference_knn_density(&pos, k, 0.0)
    );
    let (_, nbrs) = knn_neighbourhood(&pos, k, 0.0);
    for (i, n) in nbrs.iter().enumerate() {
        let mut s = n.clone();
        s.sort_unstable();
        let want: Vec<usize> = (0..pos.len()).filter(|&j| j != i).collect();
        assert_eq!(s, want, "particle {i}");
    }
}

#[test]
fn degenerate_inputs_keep_the_sentinel_rules() {
    let pos = uniform(0x5EED, 6, 1.0);
    // N ≤ k or k = 0 ⇒ all-zero densities and empty neighbour lists, exactly as the
    // reference (and as prepare's boost/size maps expect).
    for k in [0, 6, 7, 100] {
        assert_eq!(knn_density(&pos, k, 0.0), vec![0.0; 6]);
        assert_eq!(
            knn_density(&pos, k, 0.0),
            reference_knn_density(&pos, k, 0.0)
        );
        let (d, n) = knn_neighbourhood(&pos, k, 0.0);
        assert_eq!(d, vec![0.0; 6]);
        assert!(n.iter().all(Vec::is_empty));
    }
    assert!(knn_density(&[], 3, 0.0).is_empty());
    assert!(knn_neighbourhood(&[], 3, 0.0).0.is_empty());
    assert_eq!(knn_density(&[DVec3::ZERO], 1, 0.0), vec![0.0]);
}

// ---------- neighbourhood gates ----------

#[test]
fn neighbourhood_densities_match_reference_bit_for_bit() {
    let pos = clustered(0xFACE, 300, 0.05, 300, 10.0);
    for k in [1, 8, 32] {
        for softening in [0.0, 0.02] {
            let (fast, _) = knn_neighbourhood(&pos, k, softening);
            let (reference, _) = reference_knn_neighbourhood(&pos, k, softening);
            assert_eq!(fast, reference, "k={k} softening={softening}");
            // And the two fast outputs agree with each other, as the brute pair does.
            assert_eq!(fast, knn_density(&pos, k, softening), "k={k}");
        }
    }
}

#[test]
fn neighbourhood_sets_are_valid_on_clustered_and_tied_clouds() {
    for (pos, ks) in [
        (clustered(0xF00D, 400, 0.03, 400, 15.0), vec![1usize, 8, 32]),
        (lattice(6), vec![6, 7, 18, 19]),
    ] {
        for k in ks {
            let dk2 = reference_dk2(&pos, k);
            let (_, nbrs) = knn_neighbourhood(&pos, k, 0.0);
            for i in 0..pos.len() {
                assert_valid_k_set(&pos, i, &nbrs[i], k, dk2[i]);
            }
        }
    }
}

#[test]
fn neighbourhood_sets_equal_reference_when_no_ties() {
    // An irregular cloud (no exact ties) has a UNIQUE k-nearest set, so the fast
    // and reference index sets must coincide exactly.
    let pos = uniform(0x1DEA, 500, 5.0);
    for k in [1, 5, 16] {
        let (_, fast) = knn_neighbourhood(&pos, k, 0.0);
        let (_, reference) = reference_knn_neighbourhood(&pos, k, 0.0);
        for i in 0..pos.len() {
            let mut a = fast[i].clone();
            let mut b = reference[i].clone();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "particle {i}, k={k}");
        }
    }
}

#[test]
fn fast_estimator_is_deterministic_and_permutation_equivariant() {
    let pos = clustered(0xABBA, 200, 0.1, 200, 6.0);
    let k = 12;
    let a = knn_density(&pos, k, 0.0);
    let b = knn_density(&pos, k, 0.0);
    assert_eq!(a, b);
    // Reverse the particle order: each particle's density rides along with it.
    let rev: Vec<DVec3> = pos.iter().rev().copied().collect();
    let c = knn_density(&rev, k, 0.0);
    let c_back: Vec<f64> = c.iter().rev().copied().collect();
    assert_eq!(a, c_back);
}

// ---------- randomized sweep ----------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn random_clouds_match_reference_bit_for_bit(
        seed in 1u64..1_000_000,
        n in 2usize..80,
        k_frac in 0.0f64..1.0,
        dup_frac in 0.0f64..0.5,
        scale in 0.01f64..100.0,
    ) {
        let mut pos = uniform(seed, n, scale);
        // Duplicate a fraction of the points onto earlier ones to seed exact ties
        // and coincidences.
        let n_dup = ((n as f64) * dup_frac) as usize;
        for i in 0..n_dup {
            let src = (i * 7919) % n;
            pos.push(pos[src]);
        }
        let n_tot = pos.len();
        let k = 1 + ((k_frac * (n_tot - 1) as f64) as usize).min(n_tot - 2);
        prop_assert_eq!(knn_density(&pos, k, 1e-3), reference_knn_density(&pos, k, 1e-3));
        let (fast_d, fast_n) = knn_neighbourhood(&pos, k, 0.0);
        let (ref_d, _) = reference_knn_neighbourhood(&pos, k, 0.0);
        prop_assert_eq!(&fast_d, &ref_d);
        let dk2 = reference_dk2(&pos, k);
        for i in 0..n_tot {
            assert_valid_k_set(&pos, i, &fast_n[i], k, dk2[i]);
        }
    }
}

// ---------- the scale evidence (ignored; run --release --ignored) ----------

#[test]
#[ignore = "timing evidence: brute vs tree at N=40k (tens of seconds brute)"]
fn bench_tree_vs_brute() {
    let pos = clustered(0x5CA1E, 20_000, 0.3, 20_000, 20.0);
    let k = 32;
    let t0 = std::time::Instant::now();
    let fast = knn_density(&pos, k, 1e-3);
    let t_fast = t0.elapsed();
    let t1 = std::time::Instant::now();
    let reference = reference_knn_density(&pos, k, 1e-3);
    let t_ref = t1.elapsed();
    assert_eq!(fast, reference);
    eprintln!(
        "N={} k={k}: tree {:?}  brute {:?}  speedup {:.1}x",
        pos.len(),
        t_fast,
        t_ref,
        t_ref.as_secs_f64() / t_fast.as_secs_f64()
    );
}
