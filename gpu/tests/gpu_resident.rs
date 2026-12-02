//! M4i/M4j/M4k gates for [`GpuResidentLeapfrog`]: GPU-resident leapfrog stepping with double-single
//! position accumulation and batched multi-step submits.
//!
//! ## The two load-bearing gates
//! 1. **Faithful / residency.** The *same* stepper type run two ways must agree: `resident`
//!    (upload → K steps → snapshot) vs `roundtrip` (loop: upload → 1 step → snapshot), so a stale
//!    intermediate, a missing cross-step barrier, or an un-re-primed acc shows up as divergence.
//!    M4i asserted this *bit-for-bit* (snapshot/upload was a lossless f32 identity); M4j's
//!    double-single positions retire that premise (the `lo` limb diverges at f64-eps scale through
//!    the tie non-uniqueness of the single-f64 channel), so it now bounds position drift far below
//!    an f32 ulp — see the gate for the mechanism and sizing.
//! 2. **Physics — f32 tolerance.** Vs the host-driven reference `LeapfrogKdk + GpuLbvhFused`,
//!    which holds the *force kernel identical* so the only variable is f32-GPU-KDK vs f64-host-KDK
//!    (the tightest discriminator). Momentum conservation + bounded energy ride on top.
//!
//! **M4k throughput gate** (gate 10) pins that `step_many` coalesces its steps into
//! `⌈K/MAX_BATCH⌉` submits rather than one-per-step; because batching only regroups encoders,
//! gates 1–9 re-validate the trajectory under it for free.
//!
//! GPU-gated: every test needs a wgpu adapter; without one the constructors return `NoAdapter`
//! and the tests fail loudly (they are not silently skipped).

use galaxy_core::{DVec3, ForceSolver, Integrator, LeapfrogKdk, State, StaticBackground};
use galaxy_gpu::{GpuLbvhFused, GpuResidentLeapfrog, PoliteConfig};

const G: f64 = 1.0;
const EPS: f64 = 0.05;
const THETA: f64 = 0.5;
const DT: f64 = 1e-3;

/// Deterministic pseudo-random cluster with small velocities (same LCG as the other GPU-LBVH
/// tests). Nonzero velocities give momentum/energy diagnostics a real scale to normalize by.
fn cluster(seed: u64, n: usize) -> State {
    let mut state = seed | 1;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut pos = Vec::with_capacity(n);
    let mut vel = Vec::with_capacity(n);
    let mut mass = Vec::with_capacity(n);
    for _ in 0..n {
        pos.push(DVec3::new(next() - 0.5, next() - 0.5, next() - 0.5) * 3.0);
        vel.push(DVec3::new(next() - 0.5, next() - 0.5, next() - 0.5) * 0.1);
        mass.push(0.1 + 0.9 * next());
    }
    State::from_phase_space(pos, vel, mass)
}

/// f32-narrow a coordinate the way the GPU does (the identity a faithful snapshot preserves).
fn narrow(v: DVec3) -> DVec3 {
    DVec3::new(v.x as f32 as f64, v.y as f32 as f64, v.z as f32 as f64)
}

/// Max per-component absolute difference between two vector fields.
fn max_abs_diff(a: &[DVec3], b: &[DVec3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(u, v)| {
            (u.x - v.x)
                .abs()
                .max((u.y - v.y).abs())
                .max((u.z - v.z).abs())
        })
        .fold(0.0_f64, f64::max)
}

/// Total (linear) momentum Σ mᵢ vᵢ.
fn momentum(s: &State) -> DVec3 {
    s.vel
        .iter()
        .zip(&s.mass)
        .fold(DVec3::ZERO, |acc, (v, &m)| acc + *v * m)
}

/// Total energy = Σ ½ mᵢ vᵢ² + softened potential (via the fused solver's f64 potential).
fn total_energy(s: &State, solver: &GpuLbvhFused) -> f64 {
    let ke: f64 = s
        .vel
        .iter()
        .zip(&s.mass)
        .map(|(v, &m)| 0.5 * m * v.length_squared())
        .sum();
    ke + solver.potential_energy(s)
}

fn resident() -> GpuResidentLeapfrog {
    GpuResidentLeapfrog::new(G, EPS, THETA).expect("wgpu adapter required for GPU resident tests")
}

// ---------------------------------------------------------------------------------------------
// Gate 1 — faithful / residency: matches a per-step host round-trip.
// ---------------------------------------------------------------------------------------------

/// Keeping state GPU-resident across K steps must reproduce the trajectory of round-tripping it
/// through the host between every step — the residency correctness gate (a stale buffer, missing
/// barrier, or un-re-primed acc perturbs `hi` by ≥1 f32-ulp ≈ 1e-7, freezes/garbles state, or
/// breaks determinism, all far above the tolerance below).
///
/// **Why not bit-for-bit any more (M4j).** M4i could assert *exact* equality because snapshot↔
/// upload was a lossless f32 identity. Double-single positions retire that premise: at a tie
/// (`|lo| = ½ulp(hi)`) the single-f64 snapshot channel can't preserve *which* `(hi, lo)` split
/// produced the value, so the resident path (carrying `lo` through K two-sums) and the round-trip
/// path (recombine→resplit each step) take different arithmetic routes in the **`lo` limb** and
/// diverge at f64-epsilon scale. Measured here: dp ≈ 1.8e-15, dv = 0. The tolerance is sized from
/// the mechanism — worst case ≈ `K·ulp(lo)` ≈ 20·7e-15 ≈ 1.4e-13 at this coordinate scale — with
/// ~7× headroom (project precedent) and still ~5 orders below an f32 ulp, so it discriminates
/// every real residency bug. Velocity round-trips exactly (`hi` never diverges when forces agree);
/// it is *theoretically* subject to the same tie effect, so a future N/K/seed change that nudges
/// it off exact equality is expected, not a bug.
#[test]
fn resident_matches_roundtrip_bit_for_bit() {
    const N: usize = 512;
    const K: u64 = 20;
    const TOL: f64 = 1e-12;
    let s0 = cluster(7, N);

    // Resident: one upload, K steps on device, one snapshot.
    let mut res = resident();
    res.upload(&s0);
    res.step_many(DT, K);
    let out_res = res.snapshot();

    // Round-trip: the SAME stepper, but re-upload + re-prime + snapshot every single step.
    let mut rt = resident();
    let mut s = s0.clone();
    for _ in 0..K {
        rt.upload(&s);
        rt.step(DT);
        s = rt.snapshot();
    }

    let dp = max_abs_diff(&out_res.pos, &s.pos);
    assert!(
        dp < TOL,
        "resident vs round-trip positions diverged by {dp:e} (> {TOL:e}) — residency bug"
    );
    assert_eq!(
        out_res.vel, s.vel,
        "resident vs round-trip velocities must be bit-for-bit"
    );
}

// ---------------------------------------------------------------------------------------------
// Gate 2 — physics: tracks the host-driven f64 leapfrog to an f32 tolerance.
// ---------------------------------------------------------------------------------------------

/// The resident stepper must track the host-driven reference `LeapfrogKdk + GpuLbvhFused` (same
/// f32 force kernel; only the KDK precision differs) within an f32-appropriate tolerance over a
/// short run. Tolerance is measurement-calibrated (project precedent), sized for f32 position
/// accumulation over K steps.
#[test]
fn resident_tracks_host_driven_leapfrog_within_f32_tol() {
    const N: usize = 512;
    const K: u64 = 30;
    // Measured f32-GPU-KDK vs f64-host-KDK over 30 steps: dp≈5e-7, dv≈1.5e-5 (velocity is the
    // larger, as the kick accumulates the f32 force each half-step). 1e-4 keeps ~7× headroom yet
    // still discriminates — a real KDK divergence would blow past it.
    const TOL: f64 = 1e-4;
    let s0 = cluster(3, N);

    // Reference: authoritative f64 KDK driving the fused f32 force solver.
    let mut fused = GpuLbvhFused::new(G, EPS, THETA).expect("wgpu adapter required");
    let mut leap = LeapfrogKdk::new();
    let bg = StaticBackground;
    let mut s_ref = s0.clone();
    for _ in 0..K {
        leap.step(&mut s_ref, &mut fused, &bg, DT);
    }

    // Resident.
    let mut res = resident();
    res.upload(&s0);
    res.step_many(DT, K);
    let s_res = res.snapshot();

    let dp = max_abs_diff(&s_ref.pos, &s_res.pos);
    let dv = max_abs_diff(&s_ref.vel, &s_res.vel);
    assert!(
        dp < TOL,
        "position drift vs host leapfrog {dp:e} exceeds {TOL:e}"
    );
    assert!(
        dv < TOL,
        "velocity drift vs host leapfrog {dv:e} exceeds {TOL:e}"
    );
}

// ---------------------------------------------------------------------------------------------
// Gate 3 — invariant: total momentum is conserved (gravity is internal).
// ---------------------------------------------------------------------------------------------

/// Internal gravitational forces conserve total linear momentum. Tested at **θ→0**: only there
/// are the tree forces exact direct sums, so Fᵢⱼ = −Fⱼᵢ to the f32 floor and Σ mᵢ vᵢ stays put.
/// (At finite θ the monopole acceptance breaks Newton's third law at O(θ²) — the same reason the
/// M4h momentum gate uses θ→0 — so a finite-θ momentum test would measure BH error, not a bug.)
#[test]
fn resident_conserves_total_momentum() {
    const N: usize = 512;
    const K: u64 = 40;
    let s0 = cluster(11, N);
    let p0 = momentum(&s0);

    let mut res = GpuResidentLeapfrog::new(G, EPS, 1e-6).expect("wgpu adapter required");
    res.upload(&s0);
    res.step_many(DT, K);
    let s = res.snapshot();
    let p1 = momentum(&s);

    let scale: f64 = s
        .vel
        .iter()
        .zip(&s.mass)
        .map(|(v, &m)| v.length() * m)
        .sum::<f64>()
        .max(1e-300);
    let rel = (p1 - p0).length() / scale;
    assert!(
        rel < 1e-4,
        "total momentum drifted by {rel:e} (should be ~0)"
    );
}

// ---------------------------------------------------------------------------------------------
// Gate 4 — invariant: energy stays bounded (leapfrog does not secularly heat).
// ---------------------------------------------------------------------------------------------

/// Leapfrog energy oscillates within a bound rather than drifting. The bound here is looser than
/// the f64 leapfrog's because f32 position accumulation adds noise — but energy must not run away.
#[test]
fn resident_energy_stays_bounded() {
    const N: usize = 256;
    const K: u64 = 200;
    let s0 = cluster(5, N);
    let probe = GpuLbvhFused::new(G, EPS, THETA).expect("wgpu adapter required");
    let e0 = total_energy(&s0, &probe);

    let mut res = resident();
    res.upload(&s0);
    res.step_many(DT, K);
    let s = res.snapshot();
    let e1 = total_energy(&s, &probe);

    let rel = ((e1 - e0) / e0.abs().max(1e-300)).abs();
    assert!(
        rel < 5e-2,
        "energy drifted by {rel:e} over {K} steps — not bounded"
    );
}

// ---------------------------------------------------------------------------------------------
// Gate 5 — upload/snapshot is a clean round-trip identity at zero steps.
// ---------------------------------------------------------------------------------------------

/// With no steps taken, snapshot must return the uploaded state with no hidden mutation. Because
/// positions are now carried as a **double-single** (hi+lo f32 pair) — upload splits the f64 input
/// into `hi + lo`, snapshot sums them back — the position round-trip recovers the input to ~f64
/// precision (a *tighter* identity than the old f32 narrowing, not a looser one). Velocity is
/// still a plain-f32 narrowing (DS is position-only), so it round-trips exactly to `narrow(v)`.
#[test]
fn zero_steps_round_trips_input() {
    let s0 = cluster(2, 300);
    let mut res = resident();
    res.upload(&s0);
    let out = res.snapshot();

    for (i, (&p, &v)) in s0.pos.iter().zip(&s0.vel).enumerate() {
        let dp = (out.pos[i] - p).length();
        assert!(
            dp < 1e-9,
            "pos[{i}] round-trip error {dp:e} exceeds f64-DS tol"
        );
        assert_eq!(out.vel[i], narrow(v), "vel[{i}] not a clean f32 narrowing");
    }
    assert_eq!(out.mass.len(), s0.mass.len());
    assert_eq!(res.time(), 0.0, "no steps => time unchanged");
}

// ---------------------------------------------------------------------------------------------
// Gate 6 — degenerate sizes: empty and single-particle are trivial, not panics.
// ---------------------------------------------------------------------------------------------

/// An empty system steps to nothing; a lone particle feels no force and drifts at constant
/// velocity (x = x₀ + v₀·dt·K), so it exercises drift-without-force.
#[test]
fn resident_handles_empty_and_single() {
    let empty = State::from_phase_space(vec![], vec![], vec![]);
    let mut r0 = resident();
    r0.upload(&empty);
    r0.step_many(DT, 5);
    let out = r0.snapshot();
    assert!(out.is_empty());

    let x0 = DVec3::new(1.0, -2.0, 0.5);
    let v0 = DVec3::new(0.05, 0.0, -0.02);
    let single = State::from_phase_space(vec![x0], vec![v0], vec![1.0]);
    const K: u64 = 10;
    let mut r1 = resident();
    r1.upload(&single);
    r1.step_many(DT, K);
    let s = r1.snapshot();
    let expect = narrow(x0) + narrow(v0) * (DT * K as f64);
    assert!(
        max_abs_diff(&s.pos, &[expect]) < 1e-5,
        "free particle should drift ballistically, got {:?}",
        s.pos[0]
    );
    assert!(
        max_abs_diff(&s.vel, &[narrow(v0)]) < 1e-6,
        "free particle velocity must not change"
    );
}

// ---------------------------------------------------------------------------------------------
// Gate 7 — same-device determinism: two independent runs agree bit-for-bit.
// ---------------------------------------------------------------------------------------------

/// Two independent resident sims on the same adapter, same input and steps, must produce
/// bit-identical snapshots (no order-dependent reduction leaks in the kick/drift/reset kernels).
#[test]
fn resident_stepping_is_deterministic() {
    const N: usize = 400;
    const K: u64 = 25;
    let s0 = cluster(9, N);

    let mut a = resident();
    a.upload(&s0);
    a.step_many(DT, K);
    let sa = a.snapshot();

    let mut b = resident();
    b.upload(&s0);
    b.step_many(DT, K);
    let sb = b.snapshot();

    assert_eq!(
        sa.pos, sb.pos,
        "resident stepping must be bit-deterministic (pos)"
    );
    assert_eq!(
        sa.vel, sb.vel,
        "resident stepping must be bit-deterministic (vel)"
    );
}

// ---------------------------------------------------------------------------------------------
// Gate 8 — time advances by exactly K·dt.
// ---------------------------------------------------------------------------------------------

/// Bookkeeping: time is host-tracked and advances by exactly `steps · dt`.
#[test]
fn resident_time_advances() {
    let s0 = cluster(1, 64);
    let mut res = resident();
    res.upload(&s0);
    res.step_many(DT, 17);
    assert!(
        (res.time() - 17.0 * DT).abs() < 1e-12,
        "time should be 17·dt, got {}",
        res.time()
    );
}

// ---------------------------------------------------------------------------------------------
// Gate 9 — double-single position accumulation tracks the exact drift (M4j).
// ---------------------------------------------------------------------------------------------

/// The precision payoff: carrying `pos += vel·dt` as a **double-single** (hi+lo f32 pair, with a
/// compensated two-sum every step) tracks the exact real drift far tighter than a plain-f32
/// running sum — which loses the small per-step increment into a growing coordinate's ulp (DESIGN
/// M4i's "updates below ~1e-6 of a coordinate's magnitude are lost"). Isolated with a single
/// force-free particle: accel ≡ 0 (the n==1 branch clears it), velocity is constant, so this
/// measures the position accumulator *alone* — no tree, no f32-force noise, fully deterministic.
///
/// Large f32-exact coordinates (`x₀ = ±1024/512`) put the per-step increment near a single ulp,
/// so the f32 loss shows in only K=10⁴ steps (keeping the test's per-step submits cheap) instead
/// of the ~10⁶ a cluster-scale coordinate would need. Reference is the exact f64 sum
/// `x₀ + K·fl32(v·dt)` (the device increment, matched bit-for-bit). **Measured:** DS lands at
/// ~1e-8; a plain-f32 running sum drifts to ~3.5e-1 here — TOL 1e-5 sits deep in the gap,
/// discriminating both ways (green passes with ~1000× headroom; the old f32 path blows past it).
#[test]
fn resident_double_single_position_tracks_exact_drift() {
    // f32-exact coordinates ⇒ recovered x₀ == x₀ and the reference sum is unambiguous.
    let x0 = DVec3::new(1024.0, -1024.0, 512.0);
    let v0 = DVec3::new(1.0, -1.0, 0.5);
    const K: u64 = 10_000;
    const TOL: f64 = 1e-5;

    let single = State::from_phase_space(vec![x0], vec![v0], vec![1.0]);
    let mut res = resident();
    res.upload(&single);
    res.step_many(DT, K);
    let s = res.snapshot();

    // Per-step device increment: fl32(v·dt) in f32, exactly the shader's `vel·dt`.
    let d = DVec3::new(
        ((v0.x as f32) * (DT as f32)) as f64,
        ((v0.y as f32) * (DT as f32)) as f64,
        ((v0.z as f32) * (DT as f32)) as f64,
    );
    let expect = x0 + d * (K as f64);
    let err = (s.pos[0] - expect).length();
    assert!(
        err < TOL,
        "double-single drift error {err:e} exceeds {TOL:e} (a plain-f32 running sum would)"
    );
}

// ---------------------------------------------------------------------------------------------
// Gate 10 — throughput: step_many coalesces steps into ⌈K/MAX_BATCH⌉ submits (M4k).
// ---------------------------------------------------------------------------------------------

/// `step_many` must batch its steps into **one encoder/submit per `MAX_BATCH`-step chunk** —
/// dropping per-submit overhead (the named M4i throughput follow-up: M4i removed the per-step
/// *latency*, this removes the per-step *submit*) — rather than one submit per step. The submit
/// count is the *only* thing batching changes that is observable: the trajectory is bit-identical
/// (batching regroups encoders, it does not reorder the kick·drift·force·kick arithmetic), so
/// every other gate re-validates correctness under batching for free — this gate pins the count.
///
/// Read as a **before/after delta** so it is robust to the prime submit (`upload`) and the
/// snapshot submit surrounding the measured `step_many`. The cap is bounded to keep any single
/// submit under the OS GPU watchdog (see [`GpuResidentLeapfrog::MAX_BATCH`]).
#[test]
fn step_many_coalesces_into_bounded_submits() {
    const N: usize = 256;
    let s0 = cluster(13, N);
    let mut res = resident();
    res.upload(&s0);

    // K == MAX_BATCH: the whole run is a single submit.
    let before = res.submits();
    res.step_many(DT, GpuResidentLeapfrog::MAX_BATCH);
    let one_chunk = res.submits() - before;
    assert_eq!(
        one_chunk, 1,
        "MAX_BATCH steps must coalesce into ONE submit, got {one_chunk}"
    );

    // K > MAX_BATCH: chunked into ⌈K/MAX_BATCH⌉ submits (2·MAX_BATCH + 1 ⇒ 3 chunks).
    let k = 2 * GpuResidentLeapfrog::MAX_BATCH + 1;
    let before = res.submits();
    res.step_many(DT, k);
    let got = res.submits() - before;
    let want = k.div_ceil(GpuResidentLeapfrog::MAX_BATCH);
    assert_eq!(
        got,
        want,
        "expected ⌈{k}/{}⌉ = {want} submits, got {got}",
        GpuResidentLeapfrog::MAX_BATCH
    );
}

// ---------------------------------------------------------------------------------------------
// Gate 11 — polite ("give way") mode: same trajectory, small one-at-a-time submits.
// ---------------------------------------------------------------------------------------------

/// Polite mode only regroups and paces submits (one small chunk in flight, wait, pause), so the
/// snapshot must be **bit-identical** to full-speed `step_many` on the same input — for both the
/// fixed-chunk and the time-adapted chunking. K = 37 is deliberately not a multiple of the fixed
/// chunk, so the short tail chunk is exercised too.
#[test]
fn polite_step_many_is_bit_identical_to_full_speed() {
    const N: usize = 256;
    const K: u64 = 37;
    let s0 = cluster(29, N);

    let mut fast = resident();
    fast.upload(&s0);
    fast.step_many(DT, K);
    let want = fast.snapshot();

    for cfg in [
        PoliteConfig {
            fixed_chunk: Some(5),
            pause: std::time::Duration::from_micros(200),
            ..PoliteConfig::default()
        },
        PoliteConfig::default(),
    ] {
        let mut polite = resident();
        polite.set_polite(Some(cfg));
        polite.upload(&s0);
        polite.step_many(DT, K);
        let got = polite.snapshot();
        assert_eq!(got.pos, want.pos, "polite {cfg:?} changed positions");
        assert_eq!(got.vel, want.vel, "polite {cfg:?} changed velocities");
        assert!((got.time - want.time).abs() < 1e-12, "polite {cfg:?} time");
    }
}

/// With a fixed chunk the polite submit count is exactly ⌈K/chunk⌉, the stats account every
/// step, chunk and pause, and busy time (submit → completion) excludes the pauses. Turning polite
/// off again restores full-speed ⌈K/MAX_BATCH⌉ batching.
#[test]
fn polite_fixed_chunk_submits_and_stats() {
    const N: usize = 256;
    const K: u64 = 23;
    const CHUNK: u64 = 4;
    let pause = std::time::Duration::from_millis(1);
    let mut res = resident();
    res.set_polite(Some(PoliteConfig {
        fixed_chunk: Some(CHUNK),
        pause,
        ..PoliteConfig::default()
    }));
    res.upload(&cluster(31, N));
    res.reset_polite_stats();

    let before = res.submits();
    res.step_many(DT, K);
    let got = res.submits() - before;
    let want = K.div_ceil(CHUNK);
    assert_eq!(
        got, want,
        "polite: expected ⌈{K}/{CHUNK}⌉ = {want} submits, got {got}"
    );

    let st = res.polite_stats();
    assert_eq!(st.steps, K);
    assert_eq!(st.chunks, want);
    assert!(
        st.paused >= pause * want as u32,
        "paused {:?} < {want}×{pause:?}",
        st.paused
    );
    assert!(
        st.busy > std::time::Duration::ZERO,
        "busy time not recorded"
    );
    assert!(st.max_chunk_busy <= st.busy && st.max_chunk_busy > std::time::Duration::ZERO);

    res.set_polite(None);
    let k = GpuResidentLeapfrog::MAX_BATCH + 1;
    let before = res.submits();
    res.step_many(DT, k);
    assert_eq!(
        res.submits() - before,
        2,
        "polite off must restore full-speed batching"
    );
    assert_eq!(
        res.polite_stats().steps,
        K,
        "full-speed steps must not count as polite"
    );
}

// ---------------------------------------------------------------------------------------------
// Gate 12 — watchdog-safe chunking for the run commands (G1e).
// ---------------------------------------------------------------------------------------------

/// The Windows GPU watchdog (TDR) resets the driver when one submit runs past ~2 s.
const TDR: std::time::Duration = std::time::Duration::from_secs(2);

/// The run commands' chunking exists to keep every submit under the TDR, not to give way: so the
/// time-adapted chunk must stay on (a fixed chunk can't follow a growing per-step cost), the
/// budget must leave room for the per-step cost to jump between chunks (a chunk is sized from the
/// PREVIOUS chunk's time, so a cost jump of ×J overshoots the budget by ×J — budget ≤ TDR/8 still
/// survives an 8× jump), and the pause must cost small runs next to nothing (≤ 1 % of a chunk).
#[test]
fn watchdog_safe_chunking_bounds() {
    let cfg = PoliteConfig::watchdog_safe();
    assert_eq!(
        cfg.fixed_chunk, None,
        "chunk size must adapt to measured GPU time"
    );
    assert!(
        cfg.busy_budget > std::time::Duration::ZERO && cfg.busy_budget <= TDR / 8,
        "budget {:?} must be in (0, TDR/8 = {:?}] to survive an 8× per-step cost jump",
        cfg.busy_budget,
        TDR / 8
    );
    assert!(
        cfg.pause.as_secs_f64() <= 0.01 * cfg.busy_budget.as_secs_f64(),
        "pause {:?} must be ≤ 1 % of the budget {:?}",
        cfg.pause,
        cfg.busy_budget
    );
}

/// The chunk-size rule, fed fixed timings (no live GPU: a live submit count picks up wall-clock
/// noise — on the shared test device the wait for a chunk also covers other tests' GPU work, so a
/// live version of this check failed in the full suite). With the watchdog-safe budget:
/// - 1 ms/step (a small run) → full `MAX_BATCH` submits, so small runs keep today's batching;
/// - 104 ms/step (the S3c galaxy with gas, G1 measurement) → 2 steps ≈ 208 ms per submit;
/// - 300 ms/step → 1 step (the floor: a step is never split);
/// - an unmeasurably fast chunk (0 busy time) → `MAX_BATCH`, no divide-by-zero;
/// - and whenever more than one step is packed, the predicted submit time stays within budget.
#[test]
fn watchdog_safe_chunk_size_rule() {
    use std::time::Duration;
    let cfg = PoliteConfig::watchdog_safe();
    let max = GpuResidentLeapfrog::MAX_BATCH;
    let ms = Duration::from_millis;

    assert_eq!(cfg.adapted_chunk(ms(64), 64), max, "1 ms/step → full batch");
    assert_eq!(
        cfg.adapted_chunk(ms(1), 1),
        max,
        "1 ms/step from a 1-step start"
    );
    assert_eq!(cfg.adapted_chunk(ms(104), 1), 2, "104 ms/step → 2 steps");
    assert_eq!(cfg.adapted_chunk(ms(208), 2), 2, "104 ms/step steady state");
    assert_eq!(cfg.adapted_chunk(ms(300), 1), 1, "300 ms/step → 1 step");
    assert_eq!(
        cfg.adapted_chunk(ms(600), 2),
        1,
        "300 ms/step from 2 → 1 step"
    );
    assert_eq!(cfg.adapted_chunk(Duration::ZERO, 7), max, "zero busy time");

    for per_step_us in [10u64, 900, 3_900, 4_000, 20_000, 104_000, 125_000, 249_000] {
        let per_step = Duration::from_micros(per_step_us);
        let next = cfg.adapted_chunk(per_step * 3, 3);
        assert!(
            (1..=max).contains(&next),
            "{per_step:?}: chunk {next} out of range"
        );
        if next > 1 {
            assert!(
                per_step * next as u32 <= cfg.busy_budget,
                "{per_step:?}/step × {next} exceeds the budget {:?}",
                cfg.busy_budget
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Timing bench (M4l, corrected in G1b): per-step cost across N, and what a full MAX_BATCH costs.
// ---------------------------------------------------------------------------------------------

/// A concentrated "galaxy-like" IC: a Hernquist cusp (scale 0.5, truncated at r ≈ 19) plus ONE far
/// outlier at r ≈ 440 that stretches the Morton box ~20× — the S3c-snapshot shape that makes most
/// particles share a 30-bit Morton code (plan `resumed-silicon-torrent.md`, G1 diagnosis).
fn concentrated(seed: u64, n: usize) -> State {
    let mut state = seed | 1;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut pos = Vec::with_capacity(n);
    for _ in 0..n - 1 {
        let s = (next() * 0.95).sqrt();
        let r = 0.5 * s / (1.0 - s);
        let ct = 2.0 * next() - 1.0;
        let st = (1.0 - ct * ct).sqrt();
        let ph = std::f64::consts::TAU * next();
        pos.push(DVec3::new(r * st * ph.cos(), r * st * ph.sin(), r * ct));
    }
    pos.push(DVec3::new(440.0, -12.0, 3.0));
    State::from_phase_space(pos, vec![DVec3::ZERO; n], vec![1.0 / n as f64; n])
}

/// Measures per-step resident-KDK GPU time across a sweep of particle counts, for a diffuse
/// [`cluster`] and a [`concentrated`] (cusp + far outlier) IC, and reports what a full
/// [`MAX_BATCH`](GpuResidentLeapfrog::MAX_BATCH)-step submit would cost against a watchdog-safe
/// budget (a conservative fraction of the ~2 s Windows TDR / Vulkan device-loss timeout).
///
/// **Honest timing (G1b).** `step_many` only *queues* work, so the timed region ends with a
/// `snapshot()` (which waits for the GPU), and a snapshot-only time is subtracted. The M4l
/// version of this bench omitted the wait and so measured submission, not execution — its
/// "~0.1–0.4 ms/step, flat to 1M" and "MAX_BATCH = 64 safe to ≥1M" were wrong (measured honestly
/// at 137k: 251 ms/step before G1a). To stay clear of the watchdog itself, each size times a
/// *small* batch (sized to ~200 ms from a one-step probe), never a full `MAX_BATCH`, and a
/// distribution's sweep stops once a step exceeds 250 ms.
///
/// Ignored (timing, machine-dependent; the GPU is busy for its duration — video may stutter).
/// Run with
/// `cargo test -p galaxy-gpu --release --test gpu_resident -- --ignored --nocapture bench_step_cost`.
#[test]
#[ignore = "timing benchmark; run explicitly with --release --ignored --nocapture"]
fn bench_step_cost() {
    use std::time::Instant;

    const TDR_SECS: f64 = 2.0;
    const SAFETY: f64 = 4.0; // 4× margin ⇒ ~0.5 s target per submit
    const STOP_SECS: f64 = 0.25; // a single step this slow ends the sweep for that IC
    let budget_secs = TDR_SECS / SAFETY;

    let mut res = resident();
    // Wall time of `f` followed by a completion wait, minus a bare wait (snapshot readback).
    let timed = |res: &mut GpuResidentLeapfrog, f: &dyn Fn(&mut GpuResidentLeapfrog)| -> f64 {
        let t = Instant::now();
        let _ = res.snapshot();
        let wait = t.elapsed().as_secs_f64();
        let t = Instant::now();
        f(res);
        let _ = res.snapshot();
        (t.elapsed().as_secs_f64() - wait).max(0.0)
    };

    println!(
        "watchdog budget/submit = {budget_secs:.3} s ({TDR_SECS} s TDR / {SAFETY}× safety), \
         MAX_BATCH = {}",
        GpuResidentLeapfrog::MAX_BATCH
    );
    type Ic = fn(u64, usize) -> State;
    let ics: [(&str, Ic); 2] = [
        ("diffuse cluster", cluster),
        ("cusp + far outlier", concentrated),
    ];
    for (name, ic) in ics {
        println!("--- {name}");
        for &n in &[
            4_096usize, 16_384, 65_536, 131_072, 262_144, 524_288, 1_048_576,
        ] {
            res.upload(&ic(0xB0A7, n));
            let _ = timed(&mut res, &|r| r.step(DT)); // warmup (pipelines, first-touch)
            let probe = timed(&mut res, &|r| r.step(DT));
            let k = ((0.2 / probe.max(1e-6)) as u64).clamp(1, 16);
            let mut best = f64::INFINITY;
            for _ in 0..3 {
                best = best.min(timed(&mut res, &|r| r.step_many(DT, k)) / k as f64);
            }
            let full = GpuResidentLeapfrog::MAX_BATCH as f64 * best;
            println!(
                "N={n:>8}  per-step {:9.3} ms   full MAX_BATCH submit {:9.1} ms   {}",
                best * 1e3,
                full * 1e3,
                if full <= budget_secs { "OK" } else { "OVER" },
            );
            if best > STOP_SECS {
                println!("  (stopping this IC: one step exceeds {STOP_SECS} s)");
                break;
            }
        }
    }
}
