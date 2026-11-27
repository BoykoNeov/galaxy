//! Movie orchestrator: builds a two-galaxy collision, steps it to snapshots, then
//! renderprep → render → grade → ffmpeg into a movie. Scenarios are **data**
//! (M6f): checked-in `scenario.toml` presets under `xtask/scenarios/` — the
//! originals (`disk`, `dm`, `cuspy`, gated to reproduce the pre-M6f hardcoded
//! constructors bit-for-bit) plus the Toomre encounter zoo (`retro`, `inclined`,
//! `bullseye`, `minor`) — or any user toml on the same schema (see `spec`).
//!
//! Usage: `cargo run -p galaxy-xtask --release [<preset>|<scenario.toml>] [out_dir]
//! [--color progenitor|initial-radius|dispersion]
//! [--dispersion-palette blue-arms|blackbody] [--dispersion-reference full|luminous]
//! [--reuse-snapshots] [--gpu]`
//! (`--gpu` runs the gas-rich sim on the GPU-resident SPH stepper, G6. The two
//! `--dispersion-*` dials apply only to `--color dispersion`.)
//!   * A bare first arg that is no preset name (and not a `.toml` path) is taken as
//!     `out_dir` with the `disk` scenario (back-compat with the original CLI).
//!   * `regrade <exr_dir> <png_dir> [--exposure E] [--tonemap aces|reinhard|asinh]
//!     [--beta B] [--bloom S] [--bloom-levels N] [--bloom-radius R]
//!     [--local S] [--local-radius R] [--local-floor F]
//!     [--black-point B] [--white-point W] [--gamma G]` re-grades
//!     retained linear EXRs into fresh PNGs (+ movie if ffmpeg is present) in seconds
//!     — no re-simulation, no re-render (the M6a look loop; bloom added in M6b).
//!   * `sph-demo <snapshot.snap> [--k N] [--n-ngb X]` runs the M7a SPH density
//!     estimator over a retained snapshot and prints the O(N) win (grid gather
//!     vs the O(N²) brute reference, swept over prefixes), the bit-exact match
//!     between them, and the Spearman agreement of the SPH field with the M6
//!     k-NN coloring — no sim, no GPU (the M7a density demo).
//!   * `gas-demo [out_dir] [--n N] [--res R] [--seed S] [--incline DEG]` (M7d)
//!     voxelizes a static synthetic sech² gas disk onto the renderprep density
//!     grid, round-trips frame-data v2 (gas block) through disk, and grades a
//!     3-panel column-density contact sheet — the dust-lane preview without a
//!     raymarcher; no sim, no GPU.
//!   * `volume-demo [out_dir] [--n N] [--stars N] [--res R] [--seed S]
//!     [--incline DEG] [--kappa K] [--emissivity J] [--exposure E]` (M7e)
//!     renders the volumetric composite on static synthetic data: raymarched
//!     gas (emission + absorption) over a star field with per-star
//!     transmittance, plus the attenuation-off A/B twin and a stars-only
//!     reference — no sim.
//!   * `temp-demo [out_dir] [--n N] [--stars N] [--res R] [--seed S]
//!     [--incline DEG] [--kappa K] [--emissivity J] [--exposure E]
//!     [--u-cold U] [--u-hot U] [--r-core R] [--u-lo U] [--u-hi U]
//!     [--cold R,G,B] [--hot R,G,B]` (H5-B) paints a synthetic hot-core /
//!     cold-outskirts internal-energy field on the volume-demo gas and renders
//!     it through the temperature colormap (ū = N/ρ → cold→hot lerp over a fixed
//!     `[u_lo, u_hi]` band), plus a flat-tint A/B control and a stars-only
//!     reference — the offline colormap look-dev before the adiabatic sim; no sim.
//!   * Set `GALAXY_MOVIE_QUICK=1` for a fast low-N, low-res preview (same physical
//!     time and dt, so the trajectory is faithful — only particle count, frame size,
//!     and frame cadence are reduced). Use it to sanity-check a scenario before a
//!     full-resolution render.
//!
//! Layout under `out_dir`: `snapshots/` `.snap`, `exr/` linear HDR, `frames/` PNGs,
//! `movie.mp4` (if ffmpeg is on PATH). The EXR layer is kept so the frames can be
//! regraded (different exposure/tonemap) without re-simulating or re-rendering.
//!
//! Motion (M6c): frames are Hermite-upsampled between snapshots — full renderprep
//! (incl. kNN density) on the snapshot cadence, 8 physically-informed in-betweens
//! per interval, 60 fps — so ~61 snapshots become a ~8 s continuous movie.
//!
//! Camera (M6d): each scenario picks a `Rig` — `Static` (the pre-M6d face-on
//! framing, bit-exact) or `OrbitTilt` (eased azimuth/tilt sweep with the zoom
//! breathing along a smoothed per-snapshot framing envelope).
//!
//! Coloring (M6e): `--color` picks what the colors *mean* — the progenitor palette
//! (default), a frozen initial-radius ramp (per-progenitor provenance gradient,
//! computed once from snapshot 0), or a per-frame σ_v ramp. Independently, every
//! scenario keys a hue shift toward blue-white on density *compression* vs each
//! particle's t=0 neighbourhood (the star-formation proxy — a visualization
//! stand-in, the sim is collisionless) and drives splat size off the same density
//! estimate (tight cores, soft diffuse splats). `--reuse-snapshots` re-preps and
//! re-renders retained snapshots without re-simulating (color modes iterate in
//! render time, not sim time).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use galaxy_core::{DVec3, ForceSolver, Species, State};
use galaxy_grade::{grade_file, grade_to_png, BloomConfig, GradeConfig, ToneMap};
use galaxy_ic::{ExponentialDisk, Hernquist, Plummer, SphericalHalo};
use galaxy_render::camera::DEFAULT_MARGIN;
use galaxy_render::{
    smooth_envelope, write_exr, Camera, CameraPath, HdrImage, RenderConfig, Renderer,
};
use galaxy_renderprep::{
    initial_radius_colors, knn_density, prepare, subframe, ColorMode, CompressionHue,
    DispersionColoring, FrameData, HermiteSpan, PrepConfig, RadialRamp, SigmaReference,
};
use galaxy_solvers::sph::{
    density_adaptive, density_fixed, max_stable_dt, reference_density, DensityConfig, Eos,
    HashGrid, HydroParams, SUPPORT,
};
use galaxy_solvers::BarnesHut;
use galaxy_xtask::frame_sink::FrameSink;
use galaxy_xtask::isolated_disk::{
    backend_from_flags, radial_force_ratio, run_isolated_disk, spheroid_accelerations, DiskBackend,
    HaloProfile,
};
use galaxy_xtask::simulate::simulate_snapshots;
use galaxy_xtask::spec::{
    build_scenario, parse_scenario_toml, preset, Rig, Scenario, ScenarioSpec,
};
use galaxy_xtask::{
    accel_max_rel_vs_direct, framing_radius, parse_movie_args, parse_regrade_args, per_frame_radii,
    per_particle_grav_dt, rung_spread, ColorModeArg, DispersionPalette, ScenarioArg,
    AMDAHL_GASRICH_PERICENTER, DEFAULT_BLOOM_LEVELS, DEFAULT_BLOOM_RADIUS, DENSITY_K,
    DENSITY_STRENGTH, FRAME_H, FRAME_W, G, PEAK_BRIGHTNESS, SIZE_MAX_FRAC, SIZE_MIN_FRAC,
    SUBFRAMES, THETA, W_HYDRO_DROP_FINEST,
};
use glam::Vec3;

// --- Shared render / grade look (all scenarios) --------------------------------
// The shared physics/look constants (G, kNN density tuning, splat-size clamps,
// frame sizes, subframe count) live in the lib (`galaxy_xtask`) so the M6f
// spec-driven builder shares them; the grade-side and mode-color knobs below are
// consumed only by this binary. Tuning provenance: DESIGN.md M3.6/M6a–M6e.
const FALLOFF: f32 = 6.0;
// M6e coloring. All kNN consumers reuse (DENSITY_K, scenario ε) so the O(N²)
// estimate runs once per snapshot no matter how many passes are on.
//   * Star-formation proxy (ON in every scenario): hue shift toward a young-
//     population blue-white, keyed on density compression ρ(t)/ρ(0) — only
//     tidally-compressed material lights up; undisturbed cores keep their color.
//     (A proxy: the sim is collisionless — see DESIGN M6e.)
//   * Size-by-density (ON): splat radius follows the local spacing (ρ_ref/ρ)^⅓,
//     clamped — tight cores, soft diffuse splats.
//   * σ_v ramp (--color dispersion): two independent dials pick the look.
//     `--dispersion-palette` chooses the hues (blue-arms, the default, vs the
//     blackbody scale — see the palette consts below) and `--dispersion-reference`
//     chooses the σ_ref scale population (full vs luminous — see `SigmaReference`).
//     Either way the ramp is masked to the scenario's luminous progenitors
//     (`sf_progenitors`); the dark-matter halo keeps its dim palette color —
//     otherwise the ~5×-heavier halo particles, which are dynamically HOT, take
//     the bright hot end with no compensation and swamp the frame center (the
//     first disk-scene A/B blew out white). So on a disk+halo scene the halo
//     renders exactly as in progenitor mode and only the disk stars carry the ramp.
const SF_YOUNG: [f32; 3] = [0.7, 0.8, 1.0];
const SF_STRENGTH: f32 = 0.8;
// σ_v → color endpoints for `--color dispersion`, selected by `--dispersion-palette`.
// The two share the same tuned hues, swapped across the σ_v axis:
//   * BLUE_ARMS (default): dynamically COLD stars (low σ_v — coherent tidal streams
//     and outer disk) read young→blue, HOT stars (the bulge) read old→red. The
//     REVERSE of the gas blackbody convention, so stars and gas no longer share a
//     scale. Aesthetic (loosely the age–σ relation), not more physically faithful.
//   * BLACKBODY: cold → red, hot → blue-white, matching the temperature-colored gas
//     (`[look.gas.temperature]`) so stars and gas share ONE scale.
const BLUE_ARMS_COLD: [f32; 3] = [0.4, 0.65, 1.0];
const BLUE_ARMS_HOT: [f32; 3] = [0.72, 0.32, 0.06];
const BLACKBODY_COLD: [f32; 3] = [0.75, 0.13, 0.05];
const BLACKBODY_HOT: [f32; 3] = [0.75, 0.82, 1.0];
const EXPOSURE: f32 = 1.0;
const TONEMAP: ToneMap = ToneMap::AcesApprox;
// Bloom (M6b), ON by default in all three scenarios. Strength tuned by A/B regrades
// of retained QUICK EXRs (0 / 0.3 / 0.45 / 0.6 / 1.2, cuspy under asinh exposure 4 +
// disk/dm under the ACES movie default): 0.3 is timid, 0.6 starts to haze the dense
// cuspy halo field, 1.2 washes out structure; 0.45 makes nuclei and knots glow while
// tails and halo dots stay resolved. Levels/radius are the documented CLI defaults.
const BLOOM_STRENGTH: f32 = 0.45;
const FPS: u32 = 60;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();

    // `regrade` is a pure grade-stage pass over retained EXRs — no sim, no GPU.
    if args.first().map(String::as_str) == Some("regrade") {
        return regrade(&args[1..]);
    }

    // `sph-demo` is the M7a demo: run the grid-accelerated SPH density estimator
    // over a retained snapshot and prove the O(N) win against the O(N²) brute
    // reference — no sim, no GPU, no movie pipeline.
    if args.first().map(String::as_str) == Some("sph-demo") {
        return sph_demo(&args[1..]);
    }

    // `gas-demo` is the M7d demo: voxelize a static synthetic gas disk, round-
    // trip frame-data v2, and grade a column-density contact sheet — no sim.
    if args.first().map(String::as_str) == Some("gas-demo") {
        return gas_demo(&args[1..]);
    }

    // `volume-demo` is the M7e demo: the volumetric composite (raymarched gas +
    // per-star attenuation) on static synthetic data — no sim.
    if args.first().map(String::as_str) == Some("volume-demo") {
        return volume_demo(&args[1..]);
    }

    // `temp-demo` (H5-B) is the temperature-color look-dev demo: a synthetic
    // hot-core/cold-outskirts internal-energy field over the volume-demo scene,
    // rendered through the H1-H4 temperature colormap plus a flat-tint A/B twin —
    // proves the moment→ū→color path end-to-end and tunes the band offline; no sim.
    if args.first().map(String::as_str) == Some("temp-demo") {
        return temp_demo(&args[1..]);
    }

    // `rung-spread` is the I0 go/no-go measurement (docs/plans/laddered-ember-
    // cadence.md): histogram the per-instant per-particle gas CFL timesteps and
    // report the ideal-ceiling individual-timestep speedup — no sim, no render.
    if args.first().map(String::as_str) == Some("rung-spread") {
        return rung_spread_cmd(&args[1..]);
    }

    // `grav-rung-spread` is I0b (docs/plans/laddered-ember-cadence.md): the
    // GRAVITATIONAL analogue of rung-spread — histogram the per-instant per-particle
    // gravitational timesteps dt = eta·√(eps/|a|) and report the STAR-subset walk
    // factor lever (b)'s ~2.24× hangs on (I0 measured only gas CFL). No sim, no render.
    if args.first().map(String::as_str) == Some("grav-rung-spread") {
        return grav_rung_spread_cmd(&args[1..]);
    }

    // `isolated-disk` is S0's runner (docs/plans/unfurling-argent-arms.md): evolve
    // ONE exponential disk in its live Plummer halo — no companion, no gas — and
    // write snapshots. Deliberately NOT a scenario preset: S0 has to answer whether
    // arms grow at all before the spec grows a single-galaxy model kind (S1).
    if args.first().map(String::as_str) == Some("isolated-disk") {
        return isolated_disk_cmd(&args[1..]);
    }

    // `arm-strength` is S0's measurement: the m-fold Fourier amplitude per radial
    // bin per snapshot, against its shot-noise floor, plus the σ_R/σ_z/Q heating
    // readout that explains a null result. No sim, no render.
    if args.first().map(String::as_str) == Some("arm-strength") {
        return arm_strength_cmd(&args[1..]);
    }

    // `disk-scaling` is S2's timing pass (docs/plans/unfurling-argent-arms.md): the
    // per-step cost of the S0 disk per rung of the particle ladder, on CPU
    // Barnes-Hut and (with --gpu) the GPU-resident LBVH path, with the f32 accuracy
    // check that has to clear before a GPU timing number means anything. No render;
    // the shipped force path is untouched.
    if args.first().map(String::as_str) == Some("disk-scaling") {
        return disk_scaling_cmd(&args[1..]);
    }

    let quick = std::env::var_os("GALAXY_MOVIE_QUICK").is_some();

    let movie = parse_movie_args(&args).map_err(|e| {
        format!(
            "{e}\nusage: [<preset>|<scenario.toml>] [out_dir] \
             [--color progenitor|initial-radius|dispersion] \
             [--dispersion-palette blue-arms|blackbody] \
             [--dispersion-reference full|luminous] [--reuse-snapshots] [--gpu]"
        )
    })?;
    let spec: ScenarioSpec = match &movie.scenario {
        ScenarioArg::Preset(name) => {
            let text = preset(name).ok_or_else(|| format!("preset `{name}` missing"))?;
            parse_scenario_toml(text).map_err(|e| format!("preset `{name}`: {e}"))?
        }
        ScenarioArg::Path(path) => {
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            parse_scenario_toml(&text).map_err(|e| format!("{}: {e}", path.display()))?
        }
    };
    let out: PathBuf = movie.out_dir.clone().unwrap_or_else(|| {
        // The three original scenarios keep their pre-M6f default dirs (retained
        // snapshot/EXR workflows point at them); new ones derive from the name.
        std::env::temp_dir().join(match spec.name.as_str() {
            "dm" => "galaxy_dm_merger".to_string(),
            "cuspy" => "galaxy_cuspy_disk".to_string(),
            "disk" => "galaxy_movie".to_string(),
            other => format!("galaxy_{other}"),
        })
    });

    println!(
        "scenario = {} (color: {:?}){}",
        spec.name,
        movie.color,
        if quick { " (quick preview)" } else { "" }
    );
    println!("output → {}", out.display());

    let scenario = build_scenario(&spec, quick);
    println!("{}", scenario.info);
    run_movie(
        &scenario,
        &out,
        movie.color,
        movie.dispersion_palette,
        movie.dispersion_reference,
        movie.reuse_snapshots,
        movie.backend,
    )
}

/// The M6a look loop: re-grade a directory of retained linear-HDR EXRs into PNGs
/// under a new exposure/tone curve, then (optionally) ffmpeg them into a movie next
/// to the frames. Seconds instead of a re-render, because the EXR is the pristine
/// linear artifact. The movie step assumes the pipeline's `frame_%05d` stems; other
/// stems still regrade fine, ffmpeg just skips them with its usual message.
fn regrade(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str = "usage: regrade <exr_dir> <png_dir> \
         [--exposure E] [--tonemap aces|reinhard|asinh] [--beta B] \
         [--bloom S] [--bloom-levels N] [--bloom-radius R] \
         [--local S] [--local-radius R] [--local-floor F] \
         [--black-point B] [--white-point W] [--gamma G]";
    let cfg = parse_regrade_args(args).map_err(|e| format!("regrade: {e}\n{USAGE}"))?;

    let mut exrs: Vec<PathBuf> = std::fs::read_dir(&cfg.exr_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "exr"))
        .collect();
    exrs.sort(); // frame_<i:05>.exr → lexicographic == frame order
    if exrs.is_empty() {
        return Err(format!("no .exr frames in {}", cfg.exr_dir.display()).into());
    }

    std::fs::create_dir_all(&cfg.png_dir)?;
    // Frames are independent: grade them on a worker pool (`frame_sink`), one
    // frame per job, byte-identical to the serial loop this replaces.
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    let sink = {
        let (png_dir, grade) = (cfg.png_dir.clone(), cfg.grade);
        FrameSink::new(workers, workers * 2, move |exr: PathBuf| {
            // The extension filter above guarantees a stem exists.
            let Some(stem) = exr.file_stem() else {
                return Ok(());
            };
            let png = png_dir.join(stem).with_extension("png");
            grade_file(&exr, &png, &grade)?;
            Ok(())
        })
    };
    for exr in &exrs {
        sink.submit(exr.clone())
            .map_err(|e| -> Box<dyn std::error::Error> { e })?;
    }
    sink.finish()
        .map_err(|e| -> Box<dyn std::error::Error> { e })?;
    println!(
        "regraded {} frames ({:?}) → {}",
        exrs.len(),
        cfg.grade,
        cfg.png_dir.display()
    );
    encode_movie(&cfg.png_dir, &cfg.png_dir.join("movie.mp4"));
    Ok(())
}

/// The M7a demo (density side, per docs/plans/deep-orbiting-sunbeam.md): run the
/// SPH adaptive-h density estimator over a retained snapshot and prove the
/// grid-accelerated path is bit-identical to — but O(N) faster than — the O(N²)
/// brute reference. Three numbers carry the demo:
///
///   1. **The O(N) win.** With a fixed smoothing length (the one the adaptive
///      pass converged to), the grid gather [`density_fixed`] and the brute sum
///      [`reference_density`] compute the *same thing* two ways. Timing them
///      side by side isolates the data-structure speedup — no algorithm
///      difference to muddy the ratio.
///   2. **Provably correct, not just fast.** Those two paths gather in ascending
///      index and add exact `+0.0` for out-of-support terms, so they agree to
///      the bit — the max relative difference is the M7a bit-exact gate re-run
///      at snapshot scale, and it must print `0`.
///   3. **The SPH field vs the existing coloring.** The M6 star coloring keys on
///      an O(N²) k-NN density; the SPH field is a different estimator, so we
///      report the Spearman rank correlation between the two (log space) — how
///      closely a density *coloring* off the SPH field would track today's.
///
/// Usage: `sph-demo <snapshot.snap> [--k N] [--n-ngb X]`.
fn sph_demo(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;

    const USAGE: &str = "usage: sph-demo <snapshot.snap> [--k N] [--n-ngb X]";
    let mut path: Option<PathBuf> = None;
    let mut k = DENSITY_K;
    let mut n_ngb = DensityConfig::default().n_ngb;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--k" => {
                k = it
                    .next()
                    .ok_or("--k needs a value")?
                    .parse()
                    .map_err(|_| "--k must be a positive integer")?;
            }
            "--n-ngb" => {
                n_ngb = it
                    .next()
                    .ok_or("--n-ngb needs a value")?
                    .parse()
                    .map_err(|_| "--n-ngb must be a number")?;
            }
            other if path.is_none() => path = Some(PathBuf::from(other)),
            other => return Err(format!("unexpected argument `{other}`\n{USAGE}").into()),
        }
    }
    let path = path.ok_or_else(|| format!("no snapshot given\n{USAGE}"))?;

    let (header, state) = galaxy_io::read_file(&path)?;
    let n = state.len();
    let n_gas = state
        .kind
        .iter()
        .filter(|k| matches!(k, galaxy_core::Species::Gas))
        .count();
    println!(
        "snapshot   {} (written by {})",
        path.display(),
        header.code_version
    );
    println!(
        "N          {n} particles ({n_gas} gas, {} collisionless)",
        n - n_gas
    );
    println!(
        "estimator  SPH cubic-spline, adaptive h @ N_ngb = {n_ngb} (mass density of the point set)"
    );
    if n < 2 {
        return Err("need at least two particles for a density demo".into());
    }

    // (1) Full adaptive-h SPH density via the grid path — the real per-snapshot
    //     cost renderprep will pay, including the per-particle h bisection.
    let cfg = DensityConfig {
        n_ngb,
        ..DensityConfig::default()
    };
    let t0 = Instant::now();
    let sph = density_adaptive(&state.pos, &state.mass, &cfg, None);
    let t_adaptive = t0.elapsed();

    // (2) Same fixed h, two data structures — isolates the O(N) win, exact match.
    //     Swept over prefixes of the snapshot so the *scaling* is visible: the
    //     brute column ~quadruples per doubling of N, the grid column ~doubles.
    let mut sweep: Vec<DensityTiming> = Vec::new();
    for frac in [4usize, 2, 1] {
        let m = n / frac;
        if m >= 2 {
            sweep.push(time_density(&state.pos[..m], &state.mass[..m], &cfg));
        }
    }
    let max_rel = sweep.last().expect("full set has ≥2 particles").max_rel;

    // (3) Agreement with the existing O(N²) k-NN coloring (a different estimator):
    //     rank correlation in log space — a density coloring off the SPH field
    //     would order particles this closely to today's.
    let t0 = Instant::now();
    let knn = knn_density(&state.pos, k, header.softening.max(1e-6));
    let t_knn = t0.elapsed();
    let rho_sph = &sph.rho;
    let rank_corr = spearman_log(rho_sph, &knn);

    let (lo, med, hi) = min_median_max(rho_sph);
    println!();
    println!("SPH density field   min {lo:.3e}  median {med:.3e}  max {hi:.3e}");
    println!();
    println!("--- the O(N) win (fixed h, identical output, different structure) ---");
    println!("        N     grid O(N)     brute O(N²)    speedup   max rel diff");
    for t in &sweep {
        println!(
            "  {:>7}   {:>8.1} ms    {:>9.1} ms    {:>5.1}×    {:.1e}",
            t.n,
            ms(t.t_grid),
            ms(t.t_brute),
            t.t_brute.as_secs_f64() / t.t_grid.as_secs_f64().max(f64::MIN_POSITIVE),
            t.max_rel,
        );
    }
    println!(
        "  (brute ~quadruples per doubling of N; grid ~doubles — the O(N) win. \
         max rel diff is the bit-exact gate: must be ~0.)"
    );
    println!();
    println!("--- full SPH pass and the k-NN coloring reference ---");
    println!(
        "  adaptive-h SPH density (grid, incl. h bisection)  {:>8.1} ms",
        ms(t_adaptive)
    );
    println!(
        "  k-NN density (k={k}, the M6 O(N²) color oracle)   {:>8.1} ms",
        ms(t_knn)
    );
    println!("  Spearman(log ρ_sph, log ρ_knn) = {rank_corr:.4}   (coloring agreement)");

    if max_rel > 1e-12 {
        return Err(format!(
            "grid and brute SPH density disagree (max rel {max_rel:.2e}) — the M7a \
             bit-exact invariant is broken"
        )
        .into());
    }
    Ok(())
}

/// The M7d demo (per the view-first amendment in docs/plans/deep-orbiting-
/// sunbeam.md): voxelize a STATIC synthetic gas disk — no gas dynamics exists
/// yet (M7b/M7c follow) — and show the dust-lane preview without a raymarcher:
///
///   1. Hand-roll an inclined sech²-thickness exponential gas disk
///      (`Species::Gas`, progenitor 4) from a deterministic seed.
///   2. `deposit_gas`: shared adaptive-h + kernel deposition onto the default
///      grid, timed; report the grid-mass capture (the conservation gate at
///      demo scale) and the chosen bounds.
///   3. Round-trip frame-data v2 with the gas block through disk, bit-exact.
///   4. Render the ρ-integral along each axis (column density) into a 3-panel
///      contact sheet, EXR → PNG via the existing grade path.
///
/// Usage: `gas-demo [out_dir] [--n N] [--res R] [--seed S] [--incline DEG]`.
fn gas_demo(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use galaxy_renderprep::{deposit_gas, frame, GasGridConfig};
    use std::time::Instant;

    const USAGE: &str = "usage: gas-demo [out_dir] [--n N] [--res R] [--seed S] [--incline DEG]";
    let mut out: Option<PathBuf> = None;
    let mut n: usize = 40_000;
    let mut res: u32 = 128;
    let mut seed: u64 = 42;
    let mut incline_deg: f64 = 60.0;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut num = |flag: &str| -> Result<String, String> {
            it.next().cloned().ok_or(format!("{flag} needs a value"))
        };
        match a.as_str() {
            "--n" => n = num("--n")?.parse().map_err(|_| "--n must be an integer")?,
            "--res" => {
                res = num("--res")?
                    .parse()
                    .map_err(|_| "--res must be an integer")?
            }
            "--seed" => {
                seed = num("--seed")?
                    .parse()
                    .map_err(|_| "--seed must be an integer")?
            }
            "--incline" => {
                incline_deg = num("--incline")?
                    .parse()
                    .map_err(|_| "--incline must be a number")?
            }
            other if out.is_none() => out = Some(PathBuf::from(other)),
            other => return Err(format!("unexpected argument `{other}`\n{USAGE}").into()),
        }
    }
    let out = out.unwrap_or_else(|| std::env::temp_dir().join("galaxy_gas_demo"));
    std::fs::create_dir_all(&out)?;

    // 1. Static synthetic gas: inclined exponential disk with sech² thickness.
    let state = synthetic_gas_disk(n, seed, incline_deg.to_radians());
    let m_gas: f64 = state.mass.iter().sum();
    println!(
        "synthetic gas disk: {n} particles, incline {incline_deg}°, seed {seed} (total mass {m_gas})"
    );

    // 2. Voxelize (the real per-snapshot cost run_movie will pay in M7e).
    let cfg = GasGridConfig {
        dims: [res; 3],
        ..Default::default()
    };
    let t0 = Instant::now();
    let grid = deposit_gas(&state, &cfg).expect("all particles are gas");
    let t_dep = t0.elapsed();
    let cell = grid.cell_size();
    let vol = cell.x * cell.y * cell.z;
    let total: f64 = grid.data.iter().map(|&d| d as f64 * vol).sum();
    let peak = grid.data.iter().fold(0.0_f32, |a, &b| a.max(b));
    println!(
        "deposited {res}³ grid in {:.1} ms  (bounds {:.2}..{:.2}, cell {:.3})",
        ms(t_dep),
        grid.bounds_min.x,
        grid.bounds_max.x,
        cell.x,
    );
    println!(
        "grid mass ∫ρ dV = {total:.4} of {m_gas} deposited ({:.2}% captured); peak ρ {peak:.3}",
        100.0 * total / m_gas
    );

    // 3. Frame-data v2 round-trip on disk: the default prepare routes gas out
    //    of the splat list (empty stars), the grid rides the gas block.
    let prep_default = PrepConfig::default();
    let stars = prepare(&state, &prep_default);
    let header = galaxy_renderprep::FrameHeader::for_data(&stars, state.time);
    let frame_path = out.join("gas_frame.bin");
    frame::write_file(&frame_path, &header, &stars, Some(&grid))?;
    let (_, back_stars, back_gas) = frame::read_file(&frame_path)?;
    if back_stars != stars || back_gas.as_ref() != Some(&grid) {
        return Err("frame-data v2 round-trip is not bit-exact".into());
    }
    println!(
        "frame v2 round-trip OK: {} ({} splats + {res}³ gas block, {:.1} MB)",
        frame_path.display(),
        stars.len(),
        std::fs::metadata(&frame_path)?.len() as f64 / (1024.0 * 1024.0),
    );

    // 4. Contact sheet of axis-aligned column densities (∫ρ ds per pixel).
    let img = column_density_sheet(&grid);
    let exr = out.join("gas_slices.exr");
    let png = out.join("gas_slices.png");
    write_exr(&exr, &img)?;
    grade_file(
        &exr,
        &png,
        &GradeConfig {
            exposure: 1.0,
            tonemap: ToneMap::AcesApprox,
            bloom: None,
            ..GradeConfig::default()
        },
    )?;
    println!("contact sheet (∫ρ dz | ∫ρ dy | ∫ρ dx) → {}", png.display());
    Ok(())
}

/// A splitmix64 → uniform-[0,1) stream (the synthetic-demo PRNG).
fn splitmix_stream(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || -> f64 {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z = z ^ (z >> 31);
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Positions of an inclined exponential disk (scale radius 1, truncated at 5)
/// with sech² vertical structure of scale height `z0`: radii by inverse-CDF
/// bisection of Σ ∝ e^(−R), z by the exact sech² inverse CDF z₀·atanh(2u−1),
/// the whole disk rotated about x by `incline`. Deterministic in `seed`; the
/// draw order (radius, azimuth, height) is fixed — the gas-demo look rides on
/// it. Shared by the M7d gas disk and the M7e star field.
fn synthetic_disk_positions(n: usize, seed: u64, incline: f64, z0: f64) -> Vec<galaxy_core::DVec3> {
    let mut rand = splitmix_stream(seed);
    let rmax = 5.0;
    // Exponential-disk enclosed-mass CDF, normalized to the truncation radius.
    let cdf = |x: f64| 1.0 - (1.0 + x) * (-x).exp();
    let norm = cdf(rmax);
    let (sin_i, cos_i) = incline.sin_cos();

    let mut pos = Vec::with_capacity(n);
    for _ in 0..n {
        // Invert the radial CDF by bisection (monotone, deterministic).
        let target = rand() * norm;
        let (mut lo, mut hi) = (0.0, rmax);
        while hi - lo > 1e-12 * rmax {
            let mid = 0.5 * (lo + hi);
            if cdf(mid) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let r = 0.5 * (lo + hi);
        let phi = rand() * std::f64::consts::TAU;
        let u = rand().clamp(1e-9, 1.0 - 1e-9);
        let z = z0 * (2.0 * u - 1.0).atanh();
        let (x, y) = (r * phi.cos(), r * phi.sin());
        // Incline about the x axis.
        pos.push(galaxy_core::DVec3::new(
            x,
            y * cos_i - z * sin_i,
            y * sin_i + z * cos_i,
        ));
    }
    pos
}

/// An inclined exponential gas disk with sech² vertical structure — STATIC
/// synthetic positions only (no dynamics: M7b/M7c land the physics).
/// Deterministic in `seed` (splitmix64, one stream).
fn synthetic_gas_disk(n: usize, seed: u64, incline: f64) -> State {
    let pos = synthetic_disk_positions(n, seed, incline, 0.12);
    State {
        vel: vec![galaxy_core::DVec3::ZERO; n],
        mass: vec![1.0 / n as f64; n],
        id: (0..n as u64).map(galaxy_core::ParticleId).collect(),
        progenitor: vec![galaxy_core::Progenitor(4); n], // gas1 tag (plan D1)
        kind: vec![galaxy_core::Species::Gas; n],
        u: vec![0.0; n],
        formation_time: vec![galaxy_core::State::PRIMORDIAL; n],
        time: 0.0,
        a: 1.0,
        pos,
    }
}

/// A synthetic stellar scene sharing the gas disk's geometry (M7e demo): a
/// stellar disk 2.5× thicker than the gas (the lane cuts through the bright
/// body, the classic edge-on look) colored warm-core → blue-outskirts by
/// radius, plus a warm Plummer bulge for the dust lane to silhouette against.
/// Deterministic in `seed`; look values are demo-only (eyeballed, not gated).
fn synthetic_star_frame(n: usize, seed: u64, incline: f64) -> FrameData {
    let n_disk = n * 3 / 4;
    let n_bulge = n - n_disk;

    let mut pos: Vec<Vec3> = synthetic_disk_positions(n_disk, seed ^ 0x5354_4152, incline, 0.30)
        .into_iter()
        .map(|p| p.as_vec3())
        .collect();
    let mut color = Vec::with_capacity(n);
    let mut size = vec![0.02_f32; n_disk];
    let mut brightness = vec![1.0_f32; n_disk];
    for p in &pos {
        // Warm inner disk → blue outskirts (a young-population gradient).
        let t = (p.length() / 4.0).clamp(0.0, 1.0);
        let lerp = |a: f32, b: f32| (1.0 - t) * a + t * b;
        color.push([lerp(1.0, 0.62), lerp(0.88, 0.74), lerp(0.70, 1.0)]);
    }

    // Plummer bulge (a = 0.35, truncated at 5a): M(<r)/M = r³/(r²+a²)^{3/2},
    // inverted in closed form r = a/√(m^{-2/3} − 1).
    let mut rand = splitmix_stream(seed ^ 0x4255_4C47);
    let a = 0.35_f64;
    let m_trunc = 125.0 / 26.0_f64.powf(1.5); // enclosed mass fraction at 5a
    for _ in 0..n_bulge {
        let m = (rand() * m_trunc).clamp(1e-9, 1.0 - 1e-9);
        let r = a / (m.powf(-2.0 / 3.0) - 1.0).sqrt();
        let z = 2.0 * rand() - 1.0;
        let phi = rand() * std::f64::consts::TAU;
        let s = (1.0 - z * z).sqrt();
        pos.push(galaxy_core::DVec3::new(r * s * phi.cos(), r * s * phi.sin(), r * z).as_vec3());
        color.push([1.0, 0.86, 0.64]);
        size.push(0.022);
        brightness.push(1.3);
    }

    FrameData {
        pos,
        color,
        size,
        brightness,
    }
}

/// The M7e demo (per the view-first amendment in docs/plans/deep-orbiting-
/// sunbeam.md): the volumetric composite on STATIC synthetic data — no gas
/// dynamics exists yet (M7b/M7c follow), so the dust-lane geometry is the
/// inclined sech² disk from `gas-demo` over a synthetic star field:
///
///   1. Synthetic gas disk → `deposit_gas` (timed — the per-snapshot prep cost).
///   2. Synthetic stellar disk + bulge in the same geometry ([`synthetic_star_frame`]).
///   3. Three renders through the volumetric path (timed): the full composite
///      (gas emission + absorption + per-star attenuation), the same with
///      κ = 0 (attenuation OFF — the A/B pair for DESIGN), and stars-only.
///   4. EXR → PNG via the existing grade path (bloom applies to the composite
///      for free — the D9 selling point).
///
/// Usage: `volume-demo [out_dir] [--n N] [--stars N] [--res R] [--seed S]
///         [--incline DEG] [--kappa K] [--emissivity J] [--exposure E]`.
fn volume_demo(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use galaxy_render::{GasFrame, GasLook};
    use galaxy_renderprep::{deposit_gas, GasGridConfig};
    use std::time::Instant;

    const USAGE: &str = "usage: volume-demo [out_dir] [--n N] [--stars N] [--res R] [--seed S] \
                         [--incline DEG] [--kappa K] [--emissivity J] [--exposure E]";
    let mut out: Option<PathBuf> = None;
    let mut n: usize = 60_000;
    let mut n_stars: usize = 90_000;
    let mut res: u32 = 128;
    let mut seed: u64 = 42;
    let mut incline_deg: f64 = 78.0;
    let mut kappa: f32 = 6.0;
    let mut emissivity: f32 = 0.05;
    let mut exposure: f32 = 1.0;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut num = |flag: &str| -> Result<String, String> {
            it.next().cloned().ok_or(format!("{flag} needs a value"))
        };
        let bad = |flag: &str| format!("{flag} must be a number");
        match arg.as_str() {
            "--n" => n = num("--n")?.parse().map_err(|_| bad("--n"))?,
            "--stars" => n_stars = num("--stars")?.parse().map_err(|_| bad("--stars"))?,
            "--res" => res = num("--res")?.parse().map_err(|_| bad("--res"))?,
            "--seed" => seed = num("--seed")?.parse().map_err(|_| bad("--seed"))?,
            "--incline" => incline_deg = num("--incline")?.parse().map_err(|_| bad("--incline"))?,
            "--kappa" => kappa = num("--kappa")?.parse().map_err(|_| bad("--kappa"))?,
            "--emissivity" => {
                emissivity = num("--emissivity")?
                    .parse()
                    .map_err(|_| bad("--emissivity"))?
            }
            "--exposure" => exposure = num("--exposure")?.parse().map_err(|_| bad("--exposure"))?,
            other if out.is_none() => out = Some(PathBuf::from(other)),
            other => return Err(format!("unexpected argument `{other}`\n{USAGE}").into()),
        }
    }
    let out = out.unwrap_or_else(|| std::env::temp_dir().join("galaxy_volume_demo"));
    std::fs::create_dir_all(&out)?;

    // 1. Gas: the M7d synthetic disk, voxelized.
    let state = synthetic_gas_disk(n, seed, incline_deg.to_radians());
    let t0 = Instant::now();
    let grid = deposit_gas(
        &state,
        &GasGridConfig {
            dims: [res; 3],
            ..Default::default()
        },
    )
    .expect("all particles are gas");
    println!(
        "gas: {n} particles, incline {incline_deg}° → {res}³ grid in {:.1} ms",
        ms(t0.elapsed())
    );

    // 2. Stars: disk + bulge in the same geometry.
    let stars = synthetic_star_frame(n_stars, seed, incline_deg.to_radians());
    println!("stars: {} splats (disk + bulge)", stars.len());

    // 3. Render the A/B(/reference) set.
    let rcfg = RenderConfig {
        width: 1920,
        height: 1080,
        falloff: FALLOFF,
        ..RenderConfig::default()
    };
    let (bmin, bmax) = stars.bounds();
    let camera = Camera::frame_bounds(
        bmin,
        bmax,
        Vec3::NEG_Z,
        Vec3::Y,
        DEFAULT_MARGIN,
        rcfg.aspect(),
    );
    let renderer = Renderer::new()?;
    let gcfg = GradeConfig {
        exposure,
        tonemap: TONEMAP,
        bloom: Some(BloomConfig {
            strength: BLOOM_STRENGTH,
            levels: DEFAULT_BLOOM_LEVELS,
            radius: DEFAULT_BLOOM_RADIUS,
        }),
        ..GradeConfig::default()
    };
    let gas_color = [0.55_f32, 0.62, 0.95];
    let emit = |name: &str, gas: Option<&GasFrame>| -> Result<(), Box<dyn std::error::Error>> {
        let t0 = Instant::now();
        let img = renderer.render_frame_with_gas(&stars, gas, &camera, &rcfg)?;
        let dt = t0.elapsed();
        let exr = out.join(format!("{name}.exr"));
        let png = out.join(format!("{name}.png"));
        write_exr(&exr, &img)?;
        grade_file(&exr, &png, &gcfg)?;
        let flux = img.total_flux();
        println!(
            "{name}: {:.1} ms render, flux [{:.0}, {:.0}, {:.0}] → {}",
            ms(dt),
            flux[0],
            flux[1],
            flux[2],
            png.display()
        );
        Ok(())
    };

    emit(
        "composite",
        Some(&GasFrame {
            grid0: &grid,
            grid1: &grid,
            temperature: None,
            mix: 0.0,
            lights: &[],
            look: GasLook {
                color: gas_color,
                emissivity,
                opacity: kappa,
                scatter: None,
            },
        }),
    )?;
    emit(
        "no_absorption",
        Some(&GasFrame {
            grid0: &grid,
            grid1: &grid,
            temperature: None,
            mix: 0.0,
            lights: &[],
            look: GasLook {
                color: gas_color,
                emissivity,
                opacity: 0.0,
                scatter: None,
            },
        }),
    )?;
    emit("stars_only", None)?;
    println!("A/B pair: composite.png (attenuation ON) vs no_absorption.png (κ = 0)");
    Ok(())
}

/// Temperature-color look-dev demo (H5 phase B). Takes the `volume-demo` scene
/// (synthetic sech² gas disk + star field) and paints a synthetic internal-energy
/// field on the gas — a hot Gaussian core fading to cold outskirts,
/// `u(r) = u_cold + (u_hot − u_cold)·exp(−(r/r_core)²)` — then renders it through
/// the H1-H4 temperature colormap (deposit the ρ + energy-moment pair, map ū = N/ρ
/// across a fixed `[u_lo, u_hi]` band to a cold→hot lerp). Emits three PNGs into
/// `out`: `temperature` (the colored gas), `flat` (the same geometry with a flat
/// tint — the A/B control proving the colormap is what changes the look), and
/// `stars_only` (reference). No sim: the field is synthetic, so the whole cold/hot/
/// band/color surface is tunable from the CLI at render cost (~seconds), which is
/// the point of doing this before wiring the adiabatic front-end (phase C).
///
/// Usage: `temp-demo [out_dir] [--n N] [--stars N] [--res R] [--seed S]
///         [--incline DEG] [--kappa K] [--emissivity J] [--exposure E]
///         [--u-cold U] [--u-hot U] [--r-core R] [--u-lo U] [--u-hi U]
///         [--cold R,G,B] [--hot R,G,B]`. The band defaults to `[u_cold, u_hot]`.
fn temp_demo(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use galaxy_render::{GasFrame, GasLook, TempColor};
    use galaxy_renderprep::{deposit_gas_with_temperature, GasGridConfig};
    use std::time::Instant;

    const USAGE: &str = "usage: temp-demo [out_dir] [--n N] [--stars N] [--res R] [--seed S] \
                         [--incline DEG] [--kappa K] [--emissivity J] [--exposure E] \
                         [--u-cold U] [--u-hot U] [--r-core R] [--u-lo U] [--u-hi U] \
                         [--cold R,G,B] [--hot R,G,B]";
    let mut out: Option<PathBuf> = None;
    let mut n: usize = 60_000;
    let mut n_stars: usize = 90_000;
    let mut res: u32 = 128;
    let mut seed: u64 = 42;
    let mut incline_deg: f64 = 78.0;
    let mut kappa: f32 = 6.0;
    let mut emissivity: f32 = 0.05;
    let mut exposure: f32 = 1.0;
    let mut u_cold: f64 = 0.02;
    let mut u_hot: f64 = 1.0;
    let mut r_core: f64 = 1.0;
    let mut u_lo: Option<f32> = None;
    let mut u_hi: Option<f32> = None;
    // Cold = deep blue (cool diffuse gas), hot = warm white-orange (shocked core).
    let mut cold: [f32; 3] = [0.25, 0.45, 1.0];
    let mut hot: [f32; 3] = [1.0, 0.72, 0.32];
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut val = |flag: &str| -> Result<String, String> {
            it.next().cloned().ok_or(format!("{flag} needs a value"))
        };
        let bad = |flag: &str| format!("{flag} must be a number");
        let rgb = |flag: &str, s: &str| -> Result<[f32; 3], String> {
            let v: Vec<f32> = s.split(',').filter_map(|c| c.trim().parse().ok()).collect();
            match v.as_slice() {
                [r, g, b] => Ok([*r, *g, *b]),
                _ => Err(format!(
                    "{flag} must be R,G,B (three comma-separated numbers)"
                )),
            }
        };
        match arg.as_str() {
            "--n" => n = val("--n")?.parse().map_err(|_| bad("--n"))?,
            "--stars" => n_stars = val("--stars")?.parse().map_err(|_| bad("--stars"))?,
            "--res" => res = val("--res")?.parse().map_err(|_| bad("--res"))?,
            "--seed" => seed = val("--seed")?.parse().map_err(|_| bad("--seed"))?,
            "--incline" => incline_deg = val("--incline")?.parse().map_err(|_| bad("--incline"))?,
            "--kappa" => kappa = val("--kappa")?.parse().map_err(|_| bad("--kappa"))?,
            "--emissivity" => {
                emissivity = val("--emissivity")?
                    .parse()
                    .map_err(|_| bad("--emissivity"))?
            }
            "--exposure" => exposure = val("--exposure")?.parse().map_err(|_| bad("--exposure"))?,
            "--u-cold" => u_cold = val("--u-cold")?.parse().map_err(|_| bad("--u-cold"))?,
            "--u-hot" => u_hot = val("--u-hot")?.parse().map_err(|_| bad("--u-hot"))?,
            "--r-core" => r_core = val("--r-core")?.parse().map_err(|_| bad("--r-core"))?,
            "--u-lo" => u_lo = Some(val("--u-lo")?.parse().map_err(|_| bad("--u-lo"))?),
            "--u-hi" => u_hi = Some(val("--u-hi")?.parse().map_err(|_| bad("--u-hi"))?),
            "--cold" => cold = rgb("--cold", &val("--cold")?)?,
            "--hot" => hot = rgb("--hot", &val("--hot")?)?,
            other if out.is_none() => out = Some(PathBuf::from(other)),
            other => return Err(format!("unexpected argument `{other}`\n{USAGE}").into()),
        }
    }
    if r_core <= 0.0 {
        return Err("--r-core must be positive".into());
    }
    let out = out.unwrap_or_else(|| std::env::temp_dir().join("galaxy_temp_demo"));
    std::fs::create_dir_all(&out)?;
    let u_lo = u_lo.unwrap_or(u_cold as f32);
    let u_hi = u_hi.unwrap_or(u_hot as f32);

    // 1. Gas: the synthetic disk, then paint the synthetic hot-core energy field.
    let mut state = synthetic_gas_disk(n, seed, incline_deg.to_radians());
    for (u, &p) in state.u.iter_mut().zip(state.pos.iter()) {
        let r = p.length();
        *u = u_cold + (u_hot - u_cold) * (-(r / r_core).powi(2)).exp();
    }
    let t0 = Instant::now();
    let (rho, moment) = deposit_gas_with_temperature(
        &state,
        &GasGridConfig {
            dims: [res; 3],
            ..Default::default()
        },
    )
    .expect("all particles are gas");
    println!(
        "gas: {n} particles, incline {incline_deg}° → {res}³ ρ+moment grids in {:.1} ms \
         (u ∈ [{u_cold}, {u_hot}], r_core {r_core})",
        ms(t0.elapsed())
    );

    // 2. Stars: disk + bulge in the same geometry (context for the dust lane).
    let stars = synthetic_star_frame(n_stars, seed, incline_deg.to_radians());
    println!("stars: {} splats (disk + bulge)", stars.len());

    // 3. Render: temperature-colored, flat-tint control, stars-only reference.
    let rcfg = RenderConfig {
        width: 1920,
        height: 1080,
        falloff: FALLOFF,
        ..RenderConfig::default()
    };
    let (bmin, bmax) = stars.bounds();
    let camera = Camera::frame_bounds(
        bmin,
        bmax,
        Vec3::NEG_Z,
        Vec3::Y,
        DEFAULT_MARGIN,
        rcfg.aspect(),
    );
    let renderer = Renderer::new()?;
    let gcfg = GradeConfig {
        exposure,
        tonemap: TONEMAP,
        bloom: Some(BloomConfig {
            strength: BLOOM_STRENGTH,
            levels: DEFAULT_BLOOM_LEVELS,
            radius: DEFAULT_BLOOM_RADIUS,
        }),
        ..GradeConfig::default()
    };
    // Flat control uses the band midpoint color so the A/B isolates the *colormap*,
    // not overall brightness — same emissivity/κ, one tint vs the ū-driven ramp.
    let flat_color = [
        0.5 * (cold[0] + hot[0]),
        0.5 * (cold[1] + hot[1]),
        0.5 * (cold[2] + hot[2]),
    ];
    let look = |color: [f32; 3]| GasLook {
        color,
        emissivity,
        opacity: kappa,
        scatter: None,
    };
    let emit = |name: &str, gas: Option<&GasFrame>| -> Result<(), Box<dyn std::error::Error>> {
        let t0 = Instant::now();
        let img = renderer.render_frame_with_gas(&stars, gas, &camera, &rcfg)?;
        let dt = t0.elapsed();
        let exr = out.join(format!("{name}.exr"));
        let png = out.join(format!("{name}.png"));
        write_exr(&exr, &img)?;
        grade_file(&exr, &png, &gcfg)?;
        let flux = img.total_flux();
        println!(
            "{name}: {:.1} ms render, flux [{:.0}, {:.0}, {:.0}] → {}",
            ms(dt),
            flux[0],
            flux[1],
            flux[2],
            png.display()
        );
        Ok(())
    };

    emit(
        "temperature",
        Some(&GasFrame {
            grid0: &rho,
            grid1: &rho,
            temperature: Some(TempColor {
                moment0: &moment,
                moment1: &moment,
                cold,
                hot,
                u_lo,
                u_hi,
            }),
            mix: 0.0,
            lights: &[],
            look: look(flat_color),
        }),
    )?;
    emit(
        "flat",
        Some(&GasFrame {
            grid0: &rho,
            grid1: &rho,
            temperature: None,
            mix: 0.0,
            lights: &[],
            look: look(flat_color),
        }),
    )?;
    emit("stars_only", None)?;
    println!(
        "A/B pair: temperature.png (ū→color, band [{u_lo}, {u_hi}]) vs flat.png (single tint)"
    );
    Ok(())
}

/// One gas particle's CFL data (I0): its stable step `dt = c_cfl·h/v_sig` and the
/// two quantities that set it. `h`/`v_sig` are surfaced so the finest rung can be
/// eyeballed — a "win" driven by one particle with an artifact-tiny `h` is measuring
/// numerical noise, not a physical dense knot (the advisor's #7 sanity check).
#[derive(Clone, Copy)]
struct GasDt {
    dt: f64,
    h: f64,
    v_sig: f64,
}

/// A faithful copy of the **isothermal arm** of [`galaxy_solvers::sph::max_stable_dt`]
/// with the `min` fold removed — the per-particle `dt_i = c_cfl · h_i / v_sig,i` over
/// the gas subset, in gas (ascending-index) order. Byte-for-byte the same arithmetic
/// and gather order as the shipped scalar bound, so `min_i dt_i` equals
/// `max_stable_dt(...)` exactly (asserted at runtime by the caller — the I1 invariant
/// used here as a self-check).
///
/// Kept in the xtask, NOT the solver: I0 is a go/no-go measurement, so the shipped CFL
/// path stays textually untouched (the E-series verbatim pin) and I0 stays reversible
/// if the verdict is "stop". If it is "go", I1 lands the gated per-particle vector in
/// `cfl.rs` and this copy retires.
fn per_particle_gas_dt(state: &State, c_s: f64, cfg: &DensityConfig, c_cfl: f64) -> Vec<GasDt> {
    let gas: Vec<usize> = (0..state.len())
        .filter(|&i| state.kind[i] == Species::Gas)
        .collect();
    if gas.is_empty() {
        return Vec::new();
    }
    let gpos: Vec<DVec3> = gas.iter().map(|&i| state.pos[i]).collect();
    let gvel: Vec<DVec3> = gas.iter().map(|&i| state.vel[i]).collect();
    let gmass: Vec<f64> = gas.iter().map(|&i| state.mass[i]).collect();
    let dens = density_adaptive(&gpos, &gmass, cfg, None);
    let h = &dens.h;

    let h_max = h.iter().fold(0.0_f64, |a, &b| a.max(b));
    let grid = HashGrid::build(&gpos, SUPPORT * h_max);
    let two_cs = 2.0 * c_s;

    let mut out = Vec::with_capacity(gpos.len());
    for i in 0..gpos.len() {
        let ngb = grid.neighbours_within(&gpos, gpos[i], SUPPORT * h_max);
        let mut v_sig = two_cs;
        for &j in &ngb {
            if j == i {
                continue;
            }
            let r_ij = gpos[i] - gpos[j];
            let r = r_ij.length();
            if r == 0.0 || r >= SUPPORT * h[i].max(h[j]) {
                continue;
            }
            let w = (gvel[i] - gvel[j]).dot(r_ij) / r;
            if w < 0.0 {
                v_sig = v_sig.max(two_cs - 3.0 * w);
            }
        }
        out.push(GasDt {
            dt: c_cfl * h[i] / v_sig,
            h: h[i],
            v_sig,
        });
    }
    out
}

/// The I0 go/no-go measurement (docs/plans/laddered-ember-cadence.md). Loads a
/// `gasrich` snapshot (or a directory of them), computes the per-instant gas CFL
/// timestep of every gas particle, and histograms the power-of-two rung
/// distribution at the **pericenter** snapshot (the tightest global CFL bound,
/// where individual timesteps help most) and, for contrast, the first (early
/// diffuse) snapshot. Reports the ideal-ceiling individual-timestep speedup and
/// the go/no-go verdict against the plan's ≥3× / <2× thresholds.
///
/// The number this produces is the SPATIAL spread of `h_i/v_sig,i` across particles
/// at one instant — NOT the A5 headline 34× (that is the *temporal* range of the
/// global bound, already banked by global block-adaptive). See the plan's opening.
///
/// Usage: `rung-spread <snapshots_dir | snapshot.snap> [--c-s C] [--c-cfl C]`.
fn rung_spread_cmd(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str = "usage: rung-spread <snapshots_dir | snapshot.snap> [--c-s C] [--c-cfl C]";
    let mut path: Option<PathBuf> = None;
    // gasrich isothermal sound speed; the pipeline's C_CFL cancels in the rung
    // ratios, so c_cfl only scales the printed dt — default 1.0 so the global-min-dt
    // curve reconciles directly with the A5 run log (min 3.42e-3 @ c_cfl=1).
    let mut c_s = 0.1_f64;
    let mut c_cfl = 1.0_f64;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut num = |flag: &str| -> Result<f64, String> {
            it.next()
                .ok_or(format!("{flag} needs a value"))?
                .parse()
                .map_err(|_| format!("{flag} must be a number"))
        };
        match a.as_str() {
            "--c-s" => c_s = num("--c-s")?,
            "--c-cfl" => c_cfl = num("--c-cfl")?,
            other if path.is_none() => path = Some(PathBuf::from(other)),
            other => return Err(format!("unexpected argument `{other}`\n{USAGE}").into()),
        }
    }
    let path = path.ok_or_else(|| format!("no snapshot given\n{USAGE}"))?;
    if !(c_s.is_finite() && c_s > 0.0 && c_cfl.is_finite() && c_cfl > 0.0) {
        return Err(
            format!("--c-s and --c-cfl must be positive (got c_s={c_s}, c_cfl={c_cfl})").into(),
        );
    }

    // A directory ⇒ the full run (scan for the pericenter); a single file ⇒ just it.
    let files: Vec<PathBuf> = if path.is_dir() {
        let mut v: Vec<PathBuf> = std::fs::read_dir(&path)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "snap"))
            .collect();
        v.sort(); // snapshot_<step:08>.snap → lexicographic == time order
        if v.is_empty() {
            return Err(format!("no .snap files under {}", path.display()).into());
        }
        v
    } else {
        vec![path.clone()]
    };

    let cfg = DensityConfig::default();
    println!(
        "I0 rung-spread — the go/no-go for individual (per-particle) timesteps\n\
         source     {}\n\
         params     isothermal c_s = {c_s}, c_cfl = {c_cfl}, N_ngb = {}\n\
         measuring  the per-instant SPATIAL spread of gas dt_i = c_cfl·h_i/v_sig,i\n\
         (NOT the A5 34× — that is the TEMPORAL range, already banked by global adaptive)\n",
        path.display(),
        cfg.n_ngb,
    );

    // Pass 1: the global-min-dt curve over every snapshot (the pericenter dip). Uses
    // the copy's own min (self-checked against the shipped scalar on the reported
    // snapshots below), so the whole curve rides one verified code path.
    struct Row {
        file: PathBuf,
        time: f64,
        scalar: f64,
        n_gas: usize,
    }
    let mut rows: Vec<Row> = Vec::with_capacity(files.len());
    for f in &files {
        let (_hdr, state) = galaxy_io::read_file(f)?;
        let v = per_particle_gas_dt(&state, c_s, &cfg, c_cfl);
        if v.is_empty() {
            return Err(format!("{}: snapshot has no gas particles", f.display()).into());
        }
        let scalar = v.iter().map(|g| g.dt).fold(f64::INFINITY, f64::min);
        rows.push(Row {
            file: f.clone(),
            time: state.time,
            scalar,
            n_gas: v.len(),
        });
    }

    // Pericenter = tightest global bound; early-diffuse = first snapshot.
    let peri = rows
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.scalar.total_cmp(&b.scalar))
        .map(|(i, _)| i)
        .expect("rows non-empty");
    let loosest = rows.iter().map(|r| r.scalar).fold(0.0_f64, f64::max);

    if files.len() > 1 {
        println!("--- global min dt over the run (the pericenter dip) ---");
        println!("     snapshot                 t        min_i dt_i   N_gas");
        for (i, r) in rows.iter().enumerate() {
            let name = r.file.file_name().and_then(|s| s.to_str()).unwrap_or("?");
            let mark = if i == peri { "  <- PERICENTER" } else { "" };
            println!(
                "  {name:<28} {:>6.2}   {:>10.4e}   {:>5}{mark}",
                r.time, r.scalar, r.n_gas
            );
        }
        println!(
            "  span: tightest {:.4e} (pericenter) .. loosest {:.4e}  (temporal range {:.1}×)\n",
            rows[peri].scalar,
            loosest,
            loosest / rows[peri].scalar,
        );
    }

    // Report the two snapshots. Pericenter carries the decision; the first snapshot
    // is within-run contrast (early, diffuse — before the encounter compresses the gas).
    let hydro = HydroParams {
        eos: Eos::Isothermal { c_s },
        ..HydroParams::default()
    };
    if files.len() > 1 {
        report_snapshot(
            "EARLY DIFFUSE (first snapshot — contrast only)",
            &rows[0].file,
            c_s,
            c_cfl,
            &cfg,
            &hydro,
            false,
        )?;
    }
    let peri_label = if files.len() > 1 {
        "PERICENTER (tightest global bound — the decision snapshot)"
    } else {
        "SNAPSHOT"
    };
    report_snapshot(peri_label, &rows[peri].file, c_s, c_cfl, &cfg, &hydro, true)?;

    println!(
        "\nNote: the speedup is an IDEAL CEILING — particle-updates per base block only.\n\
         It EXCLUDES the I7 grid-rebuild / neighbour-prediction overhead (I6's net number)\n\
         and is over GAS particles only (collisionless rows carry no hydro CFL, dt = +∞).\n\
         Formula: speedup = N_gas·2^r_max / Σ_i 2^r_i (the plan's printed 2^(r_max−r)\n\
         exponent is inverted; this matches its gloss ≈ N / effective short-rung count)."
    );
    Ok(())
}

/// Compute + print one snapshot's rung histogram and (if `decide`) the go/no-go
/// verdict. Asserts the copied per-particle vector's `min` equals the shipped
/// scalar `max_stable_dt` bit-for-bit — the correctness anchor that lets a parallel
/// copy stand in for the shipped bound without refactoring it.
fn report_snapshot(
    label: &str,
    file: &Path,
    c_s: f64,
    c_cfl: f64,
    cfg: &DensityConfig,
    hydro: &HydroParams,
    decide: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let (_hdr, state) = galaxy_io::read_file(file)?;
    let gas = per_particle_gas_dt(&state, c_s, cfg, c_cfl);
    let dts: Vec<f64> = gas.iter().map(|g| g.dt).collect();
    let vec_min = dts.iter().copied().fold(f64::INFINITY, f64::min);

    // The I1 invariant as a runtime self-check: the copy must reproduce the shipped
    // bound to the bit, else the whole measurement is measuring the wrong physics.
    let scalar = max_stable_dt(&state, hydro, cfg, c_cfl);
    if vec_min.to_bits() != scalar.to_bits() {
        return Err(format!(
            "I0 self-check FAILED on {}: copied vector min {vec_min:.17e} != shipped \
             max_stable_dt {scalar:.17e} — the CFL copy diverged from the solver",
            file.display()
        )
        .into());
    }

    let spread = rung_spread(&dts).ok_or("no finite gas dt in snapshot")?;
    let (dt_lo, dt_med, dt_hi) = min_median_max(&dts);
    let name = file.file_name().and_then(|s| s.to_str()).unwrap_or("?");

    let n_collisionless = state.len() - spread.n;
    println!("=== {label} ===");
    println!("  {name}  (t = {:.2})", state.time);
    println!(
        "  N_gas {} of {} total ({n_collisionless} collisionless — no hydro CFL, \
         dt = +∞, excluded from N)",
        spread.n,
        state.len(),
    );
    println!(
        "  dt: min {dt_lo:.4e}  median {dt_med:.4e}  max {dt_hi:.4e}  \
         (spatial dynamic range {:.1}×)",
        spread.dynamic_range(),
    );
    println!("  self-check: min_i dt_i == max_stable_dt = {scalar:.6e}  [bit-exact OK]");

    // The rung histogram: rung 0 is the coarsest (step dt_base), r_max the finest.
    let dt_base = spread.dt_base;
    let r_max = spread.r_max();
    let n = spread.n as f64;
    println!("  rung   step (dt_base/2^r)   count    frac   |");
    for (r, &cnt) in spread.counts.iter().enumerate() {
        let frac = cnt as f64 / n;
        let bar = "#".repeat((frac * 40.0).round() as usize);
        let tag = if r == r_max { " (finest)" } else { "" };
        println!(
            "  {r:>3}    {:>16.4e}   {cnt:>6}   {:>5.1}%  | {bar}{tag}",
            dt_base / 2f64.powi(r as i32),
            frac * 100.0,
        );
    }

    // Eyeball the finest rung (advisor #7): is it a physical knot (many particles)
    // or 1–2 outliers with an anomalous h? Compare their h to the overall gas h.
    let all_h: Vec<f64> = gas.iter().map(|g| g.h).collect();
    let (_, h_med, _) = min_median_max(&all_h);
    let finest: Vec<&GasDt> = gas
        .iter()
        .filter(|g| ((dt_base / g.dt).log2().ceil().max(0.0) as usize) == r_max)
        .collect();
    let finest_h: Vec<f64> = finest.iter().map(|g| g.h).collect();
    let finest_vsig: Vec<f64> = finest.iter().map(|g| g.v_sig).collect();
    let (fh_lo, _, fh_hi) = min_median_max(&finest_h);
    let (fv_lo, _, fv_hi) = min_median_max(&finest_vsig);
    println!(
        "  finest rung r={r_max}: {} particle(s) ({:.1}% of gas); h ∈ [{fh_lo:.3e}, {fh_hi:.3e}] \
         (overall median h {h_med:.3e}); v_sig ∈ [{fv_lo:.3e}, {fv_hi:.3e}]",
        finest.len(),
        spread.finest_fraction() * 100.0,
    );
    if finest.len() <= 2 && fh_hi < 0.25 * h_med {
        println!(
            "  ⚠ finest rung is 1–2 particles with h well below the median — likely a \
             numerical-h outlier, not a physical knot; discount its contribution."
        );
    }

    // Sensitivity to the resolved-tail depth (advisor): the speedup is invariant to
    // dt_base (the diffuse end) and governed by the finest rungs, so show how the
    // ceiling collapses if the tail is only resolved to rung c. A DIAGNOSTIC — a real
    // cap needs the I5 timestep limiter — not a second verdict.
    if r_max >= 1 {
        let caps: Vec<usize> = (r_max.saturating_sub(3)..=r_max)
            .filter(|&c| c >= 1)
            .collect();
        let cells: Vec<String> = caps
            .iter()
            .map(|&c| {
                let tag = if c == r_max { " (full tail)" } else { "" };
                format!("cap r={c} → {:.2}×{tag}", spread.speedup_at_cap(c))
            })
            .collect();
        println!(
            "  tail sensitivity (resolve fine rungs only to c):  {}",
            cells.join("   ")
        );
    }
    println!(
        "  IDEAL-CEILING SPEEDUP (individual vs global-adaptive): {:.2}×",
        spread.speedup
    );
    if decide {
        // Tail-fragility test: if dropping the single finest rung collapses the
        // ceiling below the STOP line, the "win" rides an under-resolved tail (a
        // small-number statistic at this resolution) and the number cannot settle
        // the go/no-go on its own — it needs the higher-resolution regime.
        let robust = spread.speedup_at_cap(r_max.saturating_sub(1));
        let fragile = spread.speedup >= 3.0 && robust < 2.0;
        let verdict = if fragile {
            format!(
                "INCONCLUSIVE — {:.2}× clears ≥3× but is TAIL-FRAGILE: resolving the \
                 finest rung one step coarser drops it to {robust:.2}× (<2×). The win \
                 rides a {}-particle ({:.1}%) tail — verify at full resolution before \
                 committing (do NOT start I1 on this number).",
                spread.speedup,
                spread.counts.last().copied().unwrap_or(0),
                spread.finest_fraction() * 100.0,
            )
        } else if spread.speedup >= 3.0 {
            format!(
                "GO — {:.2}× ideal ceiling and robust to the finest rung ({robust:.2}× \
                 without it); build individual timesteps.",
                spread.speedup
            )
        } else if spread.speedup < 2.0 {
            format!(
                "STOP — {:.2}× (<2× ideal ceiling). Global block-adaptive is enough; \
                 record the finding, the integrator rewrite is not worth it.",
                spread.speedup
            )
        } else {
            format!(
                "MARGINAL — {:.2}× (2–3× ideal ceiling); the I7 grid-rebuild/prediction \
                 overhead likely eats it. Distribution + user decide.",
                spread.speedup
            )
        };
        println!("  VERDICT: {verdict}");
    }
    println!();
    Ok(())
}

/// I0b (docs/plans/laddered-ember-cadence.md): the GRAVITATIONAL rung-spread — the
/// precondition for the individual-timestep plan's `hydro+gravity` mode. Where
/// `rung-spread` (I0) measured the *gas CFL* rung spread that lever (a) / hydro-only
/// exploits, this measures the **star gravitational-rung** spread that lever (b) —
/// subcycling the O(N·logN) gravity WALK on a stale tree — hangs on. It loads a
/// snapshot (or a run), computes every particle's gravitational step
/// `dt = eta·√(eps/|a|)` from the pipeline Barnes-Hut field, finds the pericenter
/// (the tightest STAR bound), histograms the star rungs there, and reprojects the
/// measured star drop-finest walk factor onto the plan's 2026-07-09 Amdahl split so
/// the ~2.24× `hydro+gravity` estimate rests on data, not a borrowed hydro factor.
///
/// The star (`Collisionless`) subset carries the verdict — under `hydro+gravity` the
/// gas walks on its *hydro* rung (it is active for hydro anyway), so only the stars
/// get a *gravitational* rung, and the star spread is the isolated lever-(b) number.
/// The all-N and gas one-liners are context only.
///
/// Usage: `grav-rung-spread <snapshots_dir | snapshot.snap> [--eps E] [--eta H] [--theta T]`.
fn grav_rung_spread_cmd(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str =
        "usage: grav-rung-spread <snapshots_dir | snapshot.snap> [--eps E] [--eta H] [--theta T]";
    let mut path: Option<PathBuf> = None;
    // eps = gasrich softening (feeds |a| itself, so it IS a knob on the force — but
    // the ε inside √(ε/|a|) cancels in the rung ratios). eta is purely cosmetic
    // (cancels entirely — scales every dt equally). theta = the pipeline opening
    // angle, so the rungs match what the real hydro+gravity walk would assign.
    let mut eps = 0.05_f64;
    let mut eta = 1.0_f64;
    let mut theta = THETA;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut num = |flag: &str| -> Result<f64, String> {
            it.next()
                .ok_or(format!("{flag} needs a value"))?
                .parse()
                .map_err(|_| format!("{flag} must be a number"))
        };
        match a.as_str() {
            "--eps" => eps = num("--eps")?,
            "--eta" => eta = num("--eta")?,
            "--theta" => theta = num("--theta")?,
            other if path.is_none() => path = Some(PathBuf::from(other)),
            other => return Err(format!("unexpected argument `{other}`\n{USAGE}").into()),
        }
    }
    let path = path.ok_or_else(|| format!("no snapshot given\n{USAGE}"))?;
    if !(eps.is_finite()
        && eps > 0.0
        && eta.is_finite()
        && eta > 0.0
        && theta.is_finite()
        && theta >= 0.0)
    {
        return Err(format!("--eps/--eta must be positive and --theta ≥ 0 (got eps={eps}, eta={eta}, theta={theta})").into());
    }

    // A directory ⇒ the full run (scan for the pericenter); a single file ⇒ just it.
    let files: Vec<PathBuf> = if path.is_dir() {
        let mut v: Vec<PathBuf> = std::fs::read_dir(&path)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "snap"))
            .collect();
        v.sort(); // snapshot_<step:08>.snap → lexicographic == time order
        if v.is_empty() {
            return Err(format!("no .snap files under {}", path.display()).into());
        }
        v
    } else {
        vec![path.clone()]
    };

    println!(
        "I0b grav-rung-spread — the go/no-go PRECONDITION for the `hydro+gravity` mode\n\
         source     {}\n\
         params     Plummer softening ε = {eps}, η = {eta} (cancels), θ = {theta} (pipeline)\n\
         measuring  the per-instant SPATIAL spread of gravitational dt_i = η·√(ε/|a_i|)\n\
         verdict    the STAR subset (walk lever b); dt ∝ |a|^(−½) ⇒ spread NARROWER than hydro\n",
        path.display(),
    );

    // Pass 1: the STAR-subset min-dt curve over the run (the gravitational pericenter
    // = the tightest star bound = the max star |a|). Stars carry lever (b), so the
    // pericenter is chosen on their bound, not all-N.
    struct Row {
        file: PathBuf,
        time: f64,
        star_min_dt: f64,
        n_star: usize,
    }
    let mut rows: Vec<Row> = Vec::with_capacity(files.len());
    for f in &files {
        let (_hdr, state) = galaxy_io::read_file(f)?;
        let g = per_particle_grav_dt(&state, eps, eta, theta);
        let star_min = g
            .iter()
            .filter(|gd| gd.kind == Species::Collisionless)
            .map(|gd| gd.dt)
            .fold(f64::INFINITY, f64::min);
        let n_star = g
            .iter()
            .filter(|gd| gd.kind == Species::Collisionless)
            .count();
        if n_star == 0 {
            return Err(format!(
                "{}: snapshot has no collisionless (star) particles",
                f.display()
            )
            .into());
        }
        rows.push(Row {
            file: f.clone(),
            time: state.time,
            star_min_dt: star_min,
            n_star,
        });
    }

    let peri = rows
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.star_min_dt.total_cmp(&b.star_min_dt))
        .map(|(i, _)| i)
        .expect("rows non-empty");
    let loosest = rows.iter().map(|r| r.star_min_dt).fold(0.0_f64, f64::max);

    if files.len() > 1 {
        println!("--- STAR min dt over the run (the gravitational pericenter dip) ---");
        println!("     snapshot                 t        min_i dt_i   N_star");
        for (i, r) in rows.iter().enumerate() {
            let name = r.file.file_name().and_then(|s| s.to_str()).unwrap_or("?");
            let mark = if i == peri { "  <- PERICENTER" } else { "" };
            println!(
                "  {name:<28} {:>6.2}   {:>10.4e}   {:>6}{mark}",
                r.time, r.star_min_dt, r.n_star
            );
        }
        println!(
            "  span: tightest {:.4e} (pericenter) .. loosest {:.4e}  (temporal range {:.1}×)\n",
            rows[peri].star_min_dt,
            loosest,
            loosest / rows[peri].star_min_dt,
        );
        // Contrast: the first (early diffuse) snapshot, verdict off.
        report_grav_snapshot(
            "EARLY DIFFUSE (first snapshot — contrast only)",
            &rows[0].file,
            eps,
            eta,
            theta,
            false,
        )?;
    }
    let peri_label = if files.len() > 1 {
        "PERICENTER (tightest star bound — the decision snapshot)"
    } else {
        "SNAPSHOT"
    };
    report_grav_snapshot(peri_label, &rows[peri].file, eps, eta, theta, true)?;

    Ok(())
}

/// Report one snapshot's gravitational rung spread. The STAR subset carries the
/// verdict (histogram + drop-finest walk factor + the Amdahl reprojection when
/// `decide`); all-N and gas are one-line context. Asserts nothing is dropped (the
/// inverted +∞ semantics vs the hydro tool: a zero-accel star is the coarsest rung,
/// not an exclusion) and cross-checks the θ Barnes-Hut field against exact direct sum.
fn report_grav_snapshot(
    label: &str,
    file: &Path,
    eps: f64,
    eta: f64,
    theta: f64,
    decide: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let (_hdr, state) = galaxy_io::read_file(file)?;
    let g = per_particle_grav_dt(&state, eps, eta, theta);
    let name = file.file_name().and_then(|s| s.to_str()).unwrap_or("?");

    let star_dts: Vec<f64> = g
        .iter()
        .filter(|gd| gd.kind == Species::Collisionless)
        .map(|gd| gd.dt)
        .collect();
    let gas_dts: Vec<f64> = g
        .iter()
        .filter(|gd| gd.kind == Species::Gas)
        .map(|gd| gd.dt)
        .collect();
    let all_dts: Vec<f64> = g.iter().map(|gd| gd.dt).collect();

    // Inverted +∞ semantics (advisor): unlike the hydro tool, a zero-accel particle
    // is the BEST-case coarsest rung, not a non-participant — so nothing must drop.
    let star_finite = star_dts
        .iter()
        .filter(|d| d.is_finite() && **d > 0.0)
        .count();
    if star_finite != star_dts.len() {
        return Err(format!(
            "{name}: {} of {} stars have |a| == 0 (dt = +∞) — a zero-accel star is a \
             coarse rung, not an exclusion; padding is inverted here. Investigate the \
             snapshot before trusting the walk factor.",
            star_dts.len() - star_finite,
            star_dts.len(),
        )
        .into());
    }

    let spread = rung_spread(&star_dts).ok_or("no finite star gravitational dt in snapshot")?;
    let (dt_lo, dt_med, dt_hi) = min_median_max(&star_dts);
    let r_max = spread.r_max();
    let drop_finest = spread.speedup_at_cap(r_max.saturating_sub(1));

    println!("=== {label} ===");
    println!("  {name}  (t = {:.2})", state.time);
    println!(
        "  N_star {} (Collisionless), N_gas {}, N_total {}",
        spread.n,
        gas_dts.len(),
        state.len(),
    );
    println!(
        "  STAR dt: min {dt_lo:.4e}  median {dt_med:.4e}  max {dt_hi:.4e}  \
         (spatial dynamic range {:.1}×)",
        spread.dynamic_range(),
    );

    // The star rung histogram — the decision distribution.
    let dt_base = spread.dt_base;
    let n = spread.n as f64;
    println!("  rung   step (dt_base/2^r)   count    frac   |");
    for (r, &cnt) in spread.counts.iter().enumerate() {
        let frac = cnt as f64 / n;
        let bar = "#".repeat((frac * 40.0).round() as usize);
        let tag = if r == r_max { " (finest)" } else { "" };
        println!(
            "  {r:>3}    {:>16.4e}   {cnt:>6}   {:>5.1}%  | {bar}{tag}",
            dt_base / 2f64.powi(r as i32),
            frac * 100.0,
        );
    }
    println!(
        "  finest rung r={r_max}: {} star(s) ({:.1}% of stars)",
        spread.counts.last().copied().unwrap_or(0),
        spread.finest_fraction() * 100.0,
    );

    // The θ cross-check: is the |a| field the rungs are built on trustworthy? (I0b's
    // stand-in for rung-spread's runtime self-check — there is no shipped grav bound.)
    let max_rel = accel_max_rel_vs_direct(&state, eps, theta);
    // A few-% |a| error is Barnes-Hut's DESIGNED θ=0.5 tolerance, not a defect — and
    // because dt ∝ |a|^(−½) it halves to ~sub-rung, so the rung assignment is robust
    // (run --theta 0 to confirm the distribution is θ-invariant). Only a gross error
    // (>10%) would actually move rungs.
    println!(
        "  θ cross-check: max |a_BH − a_exact| / |a_exact| = {max_rel:.3e}  \
         (θ={theta} vs exact direct sum — {})",
        if max_rel < 0.1 {
            "within BH tolerance; dt∝|a|^(−½) ⇒ rungs robust"
        } else {
            "LARGE — rungs may be θ-artefacts; tighten θ"
        },
    );

    // Context one-liners — all-N and gas drop-finest (NOT the verdict; gas walks on
    // its hydro rung under hydro+gravity, all-N mis-assigns that third).
    for (tag, dts) in [("all-N", &all_dts), ("gas", &gas_dts)] {
        if let Some(s) = rung_spread(dts) {
            let df = s.speedup_at_cap(s.r_max().saturating_sub(1));
            println!(
                "  [context] {tag:<5} full-tail {:.2}× / drop-finest {df:.2}×  (N={})",
                s.speedup, s.n,
            );
        }
    }

    println!(
        "  STAR WALK FACTOR (lever b): full-tail {:.2}× / DROP-FINEST {drop_finest:.2}×",
        spread.speedup,
    );

    if decide {
        // Reproject the measured star drop-finest onto the plan's Amdahl split. The
        // borrowed estimate used w_grav = W_HYDRO_DROP_FINEST (2.9×) → 2.24×; I0b
        // replaces it with the measured star factor.
        let b = AMDAHL_GASRICH_PERICENTER;
        let hydro_only = b.hydro_only_speedup(W_HYDRO_DROP_FINEST);
        let borrowed = b.hydro_plus_gravity_speedup(W_HYDRO_DROP_FINEST, W_HYDRO_DROP_FINEST);
        let measured = b.hydro_plus_gravity_speedup(W_HYDRO_DROP_FINEST, drop_finest);
        let delta_pct = (measured / hydro_only - 1.0) * 100.0;
        println!("\n  --- AMDAHL REPROJECTION (whole-sim, 2026-07-09 block split) ---");
        println!(
            "  hydro-only (lever a, ships regardless):        {hydro_only:.2}×  (clears the 30% bar)"
        );
        println!(
            "  hydro+gravity, plan's BORROWED w_grav=2.9×:     {borrowed:.2}×  (the ~2.24× estimate)"
        );
        println!(
            "  hydro+gravity, I0b MEASURED w_grav={drop_finest:.2}×:      {measured:.2}×  \
             (+{delta_pct:.0}% over hydro-only)"
        );

        // Verdict: does lever (b) add enough over hydro-only to justify the I-grav
        // design surface (gravity prediction + stale-tree gather + a gravitational-dt
        // floor)? hydro-only already clears the user's bar, so this is purely "is the
        // gravity scope expansion worth building".
        let verdict = if drop_finest < 1.3 {
            format!(
                "STARS BUNCH FINE — star drop-finest {drop_finest:.2}× is near 1×, so lever (b) \
                 adds only +{delta_pct:.0}% over hydro-only. Ship `hydro-only` and STOP; the \
                 I-grav design surface is not worth ~{measured:.2}× vs {hydro_only:.2}×."
            )
        } else if measured >= 2.0 {
            format!(
                "GO for `hydro+gravity` — measured star walk factor {drop_finest:.2}× lifts the \
                 whole-sim speedup to {measured:.2}× (+{delta_pct:.0}% over hydro-only's \
                 {hydro_only:.2}×); the gravity subcycling scope expansion pays. Build I-grav."
            )
        } else {
            format!(
                "MARGINAL — {measured:.2}× vs hydro-only {hydro_only:.2}× (+{delta_pct:.0}%). \
                 Lever (b) helps but the I-grav overhead (stale-tree gather + prediction) may \
                 eat the margin; a scope call, not a clear go."
            )
        };
        println!("  VERDICT: {verdict}");
        println!(
            "\n  Note: the walk factor is an IDEAL CEILING (walk-updates per base block only);\n\
             it EXCLUDES the I-grav stale-tree rebuild / gravity-prediction overhead. The\n\
             reprojection charges the WHOLE walk at the star factor — conservative, since the\n\
             ~⅓ gas share of the walk actually rides the (larger) hydro factor."
        );
    }
    println!();
    Ok(())
}

// --- S0: the isolated-disk arm experiment (unfurling-argent-arms) --------------

/// S0's runner: evolve ONE warm exponential disk in its live Plummer halo and
/// write snapshots. No companion, no gas, no render.
///
/// This drives the `ExponentialDisk` IC directly rather than going through a
/// scenario preset, and that is deliberate: S0 has to establish whether a
/// self-gravitating disk grows arms *at all* before `spec.rs` grows a
/// single-galaxy model kind (S1). Building the preset first would sink the
/// plumbing cost into a question that might come back "no".
///
/// The defaults invert the shipped `disk`/`gasrich` presets on exactly the two
/// knobs that suppress spiral structure there: the disk is **near-maximal**
/// (`--disk-mass 0.4` against a unit halo, vs the presets' deliberately
/// submaximal 0.15) and **cool** (`--q 1.2`, vs 1.5). Everything else is a
/// straight lift.
///
/// Usage: `isolated-disk <out_dir> [--n-disk N] [--n-halo N] [--disk-mass M]
/// [--halo-mass M] [--halo-scale A] [--scale-length RD] [--q Q] [--rotations R]
/// [--steps-per-rotation S] [--snapshots K] [--eps E] [--seed S] [--gpu]
/// [--rigid-halo] [--halo plummer|hernquist] [--balance]`.
fn isolated_disk_cmd(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str = "usage: isolated-disk <out_dir> [--n-disk N] [--n-halo N] \
         [--disk-mass M] [--halo-mass M] [--halo-scale A] [--scale-length RD] [--q Q] \
         [--rotations R] [--steps-per-rotation S] [--snapshots K] [--eps E] [--seed S] \
         [--gpu] [--rigid-halo] [--halo plummer|hernquist] [--balance] \
         [--bulge-mass M --bulge-scale A]";
    let mut out: Option<PathBuf> = None;
    let (mut n_disk, mut n_halo) = (20_000_usize, 40_000_usize);
    // A near-maximal disk: the arms' energy source. The shipped presets' 0.15 is
    // chosen to make the disk a passive tracer of a dominant halo — the opposite
    // of what S0 is asking.
    let (mut disk_mass, mut halo_mass, mut halo_scale) = (0.4_f64, 1.0_f64, 1.0_f64);
    let (mut scale_length, mut q) = (0.5_f64, 1.2_f64);
    let (mut rotations, mut steps_per_rotation, mut snapshots) = (8.0_f64, 400.0_f64, 40_u64);
    // Softening scales with resolution, not with the old 17k-particle presets:
    // ε = 0.05 there would smear the very structure being looked for.
    let mut eps = 0.02_f64;
    let mut seed = 0x00C0_FFEE_u64;
    // S2: run the same loop on the GPU LBVH solver instead of Barnes-Hut. The point
    // is the f32 accuracy verdict (does it grow the same arms?), which only a whole
    // run measured by `arm-strength` can give.
    let mut use_gpu = false;
    // H2 (docs/HURDLES.md): supply the halo's gravity as the rigid analytic field the
    // halo particles sample, instead of sampling them. Requires `--n-halo 0`. The disk
    // realization is untouched (its seed stream is independent of the halo count), so
    // a rigid run and the retained live run differ ONLY in how the halo pulls — which
    // is exactly what separates numerical heating from self-heating by the arms.
    let mut rigid_halo = false;
    // S0b (unfurling-argent-arms.md): the halo's density profile. `--halo-scale` is
    // the profile's own scale radius, taken literally (the S0b run passes the
    // Hernquist b = 0.6818 that matches the Plummer a = 1 mass inside R = 1).
    let mut profile = HaloProfile::Plummer;
    // S0b's cusp-resolution probe: print the live halo's pull at the disk particles
    // against the analytic G M(<r)/r², then exit without running.
    let mut balance = false;
    // S0c (unfurling-argent-arms.md): a hot Hernquist stellar bulge, mass M and
    // scale radius A (`ExponentialDisk::with_bulge`). Both or neither.
    let (mut bulge_mass, mut bulge_scale): (Option<f64>, Option<f64>) = (None, None);

    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = |flag: &str| -> Result<String, String> {
            it.next()
                .cloned()
                .ok_or(format!("{flag} needs a value\n{USAGE}"))
        };
        macro_rules! num {
            ($flag:expr, $slot:expr) => {{
                $slot = val($flag)?
                    .parse()
                    .map_err(|_| format!("{} must be a number", $flag))?
            }};
        }
        match a.as_str() {
            "--n-disk" => num!("--n-disk", n_disk),
            "--n-halo" => num!("--n-halo", n_halo),
            "--disk-mass" => num!("--disk-mass", disk_mass),
            "--halo-mass" => num!("--halo-mass", halo_mass),
            "--halo-scale" => num!("--halo-scale", halo_scale),
            "--scale-length" => num!("--scale-length", scale_length),
            "--q" => num!("--q", q),
            "--rotations" => num!("--rotations", rotations),
            "--steps-per-rotation" => num!("--steps-per-rotation", steps_per_rotation),
            "--snapshots" => num!("--snapshots", snapshots),
            "--eps" => num!("--eps", eps),
            "--seed" => num!("--seed", seed),
            "--gpu" => use_gpu = true,
            "--rigid-halo" => rigid_halo = true,
            "--halo" => profile = val("--halo")?.parse::<HaloProfile>()?,
            "--balance" => balance = true,
            "--bulge-mass" => {
                bulge_mass = Some(
                    val("--bulge-mass")?
                        .parse()
                        .map_err(|_| "--bulge-mass must be a number")?,
                )
            }
            "--bulge-scale" => {
                bulge_scale = Some(
                    val("--bulge-scale")?
                        .parse()
                        .map_err(|_| "--bulge-scale must be a number")?,
                )
            }
            other if out.is_none() => out = Some(PathBuf::from(other)),
            other => return Err(format!("unexpected argument `{other}`\n{USAGE}").into()),
        }
    }
    let out = out.ok_or_else(|| format!("no output directory given\n{USAGE}"))?;
    for (name, v) in [
        ("--disk-mass", disk_mass),
        ("--halo-mass", halo_mass),
        ("--halo-scale", halo_scale),
        ("--scale-length", scale_length),
        ("--q", q),
        ("--rotations", rotations),
        ("--steps-per-rotation", steps_per_rotation),
        ("--eps", eps),
    ] {
        if !(v.is_finite() && v > 0.0) {
            return Err(format!("{name} must be positive and finite (got {v})").into());
        }
    }
    if n_disk == 0 || snapshots == 0 {
        return Err("--n-disk and --snapshots must be non-zero".into());
    }

    if rigid_halo && profile != HaloProfile::Plummer {
        // The rigid backend is Plummer-only on purpose: `run` is the fixed-dt driver,
        // and a cuspy rigid field has ρ → ∞ at the centre, so nothing would bound dt
        // there (see `run_isolated_disk`).
        return Err(format!("--rigid-halo supports only --halo plummer\n{USAGE}").into());
    }
    if balance && (rigid_halo || n_halo == 0) {
        return Err(format!(
            "--balance probes the LIVE halo's pull, so it needs halo particles \
             (--n-halo > 0, no --rigid-halo)\n{USAGE}"
        )
        .into());
    }
    let bulge = match (bulge_mass, bulge_scale) {
        (None, None) => None,
        (Some(m), Some(a)) if m.is_finite() && m > 0.0 && a.is_finite() && a > 0.0 => {
            Some(Hernquist::new(G, m, a))
        }
        (Some(_), Some(_)) => {
            return Err("--bulge-mass and --bulge-scale must be positive and finite".into())
        }
        _ => return Err(format!("--bulge-mass and --bulge-scale go together\n{USAGE}").into()),
    };
    let r_max = 4.0 * scale_length;
    let p = IsolatedDiskRun {
        out,
        n_disk,
        n_halo,
        disk_mass,
        halo_mass,
        halo_scale,
        scale_length,
        q,
        rotations,
        steps_per_rotation,
        snapshots,
        eps,
        seed,
        rigid_halo,
        balance,
        bulge,
    };
    match profile {
        HaloProfile::Plummer => {
            let halo = Plummer::new(G, halo_mass, halo_scale);
            // Resolve the force backend BEFORE sampling: `--rigid-halo --gpu` and
            // `--rigid-halo` alongside live halo particles are both rejected here, so
            // a misconfigured run costs nothing instead of an hour of wrong snapshots.
            let backend = backend_from_flags(use_gpu, rigid_halo.then_some(halo), n_halo)
                .map_err(|e| format!("{e}\n{USAGE}"))?;
            let disk =
                ExponentialDisk::new(disk_mass, scale_length, 0.1 * scale_length, r_max, halo)
                    .with_toomre_q(q);
            let disk = match bulge {
                Some(b) => disk.with_bulge(b),
                None => disk,
            };
            isolated_disk_go(&p, disk, halo, "Plummer", backend)
        }
        HaloProfile::Hernquist => {
            let halo = Hernquist::new(G, halo_mass, halo_scale);
            let backend =
                backend_from_flags(use_gpu, None, n_halo).map_err(|e| format!("{e}\n{USAGE}"))?;
            let disk =
                ExponentialDisk::new(disk_mass, scale_length, 0.1 * scale_length, r_max, halo)
                    .with_toomre_q(q);
            let disk = match bulge {
                Some(b) => disk.with_bulge(b),
                None => disk,
            };
            isolated_disk_go(&p, disk, halo, "Hernquist", backend)
        }
    }
}

/// The parsed, validated `isolated-disk` knobs, shared by every halo profile.
struct IsolatedDiskRun {
    out: PathBuf,
    n_disk: usize,
    n_halo: usize,
    disk_mass: f64,
    halo_mass: f64,
    halo_scale: f64,
    scale_length: f64,
    q: f64,
    rotations: f64,
    steps_per_rotation: f64,
    snapshots: u64,
    eps: f64,
    seed: u64,
    rigid_halo: bool,
    balance: bool,
    bulge: Option<Hernquist>,
}

/// Sample, report and run (or `--balance`-probe) one isolated disk in `halo`.
fn isolated_disk_go<H: SphericalHalo>(
    p: &IsolatedDiskRun,
    disk: ExponentialDisk<H>,
    halo: H,
    halo_name: &str,
    backend: DiskBackend,
) -> Result<(), Box<dyn std::error::Error>> {
    let IsolatedDiskRun {
        ref out,
        n_disk,
        n_halo,
        disk_mass,
        halo_mass,
        halo_scale,
        scale_length,
        q,
        rotations,
        steps_per_rotation,
        snapshots,
        eps,
        seed,
        rigid_halo,
        balance,
        bulge,
    } = *p;
    let r_max = 4.0 * scale_length;

    // Time the run in ROTATIONS at 2 scale lengths — the disk body, where arms
    // live. Quoting wall-clock in orbits (not sim-time) is what makes "do the arms
    // PERSIST?" answerable across different masses and scale lengths.
    let r_ref = 2.0 * scale_length;
    let v_ref = disk.circular_velocity(r_ref);
    let t_orbit = std::f64::consts::TAU * r_ref / v_ref;
    let n_steps = (rotations * steps_per_rotation).round().max(1.0) as u64;
    let dt = t_orbit / steps_per_rotation;
    let snapshot_every = (n_steps / snapshots).max(1);

    let mut state = disk.sample(n_halo, n_disk, seed);
    let n = state.len();
    let n_bulge = disk.bulge_particle_count(n_disk);
    let bulge_line = match bulge {
        Some(b) => format!(
            "Hernquist M = {}, a = {} ({n_bulge} stars inside 50a, M_bulge(<{r_ref}) = {:.4})",
            b.total_mass,
            b.scale_radius,
            b.enclosed_mass(r_ref)
        ),
        None => "none".to_string(),
    };
    println!(
        "S0 isolated-disk (docs/plans/unfurling-argent-arms.md)\n\
         out            {}\n\
         particles      {n} total ({n_disk} disk + {n_halo} halo + {n_bulge} bulge)\n\
         bulge          {bulge_line}\n\
         disk           M = {disk_mass}, R_d = {scale_length}, r_max = {r_max}, Q_0 = {q}\n\
         halo           {} {halo_name} M = {halo_mass}, a = {halo_scale}  (disk/halo = {:.2}, \
             M_halo(<{r_ref}) = {:.4})\n\
         timing         {rotations} rotations at R = {r_ref} (v_c = {v_ref:.4}, \
             T_orb = {t_orbit:.4})\n\
                        dt = {dt:.5} ({steps_per_rotation} steps/rotation), \
             {n_steps} steps, snapshot every {snapshot_every}\n\
         softening      eps = {eps}\n",
        out.display(),
        if rigid_halo {
            "RIGID (0 particles, analytic field)"
        } else {
            "live"
        },
        disk_mass / halo_mass,
        halo.enclosed_mass(r_ref),
    );

    if balance {
        // S0b/S0c's centre-resolution probe: the live spheroid's (halo + bulge) pull
        // at the disk and bulge particles over the analytic one. Two binnings: the
        // `arm-strength --rmax 1.746` grid (rows line up with the arm readout) and a
        // fine inner grid (10 bins over r < 0.5) that resolves a bulge cusp. Pass
        // lines are in the plan, fixed before the run.
        let acc = spheroid_accelerations(&state, eps);
        let (pos, acc): (Vec<_>, Vec<_>) = state
            .pos
            .iter()
            .zip(&acc)
            .zip(&state.progenitor)
            .filter(|(_, p)| **p != galaxy_core::Progenitor(0))
            .map(|((x, a), _)| (*x, *a))
            .unzip();
        let g = halo.g();
        let g_m = |r: f64| g * (halo.enclosed_mass(r) + bulge.map_or(0.0, |b| b.enclosed_mass(r)));
        println!(
            "SPHEROID PULL (halo + bulge) at the disk + bulge particles / analytic \
             G M(<r)/r^2 (eps = {eps})"
        );
        for (n_bins, r_hi) in [(12, 1.746), (10, 0.5)] {
            println!("        r   count    ratio     (r < {r_hi})");
            for b in radial_force_ratio(&pos, &acc, g_m, n_bins, r_hi) {
                println!("  {:7.3} {:7} {:8.4}", b.r, b.count, b.ratio);
            }
        }
        return Ok(());
    }

    let cfg = galaxy_sim::SimConfig {
        dt,
        n_steps,
        snapshot_every,
        softening: eps,
        rng_seed: seed,
        config_hash: 0,
        units: "nbody-G1".to_string(),
        sf: None,
    };
    let t0 = std::time::Instant::now();
    // The force backend lives in the lib (`galaxy_xtask::isolated_disk`) so the solver
    // choice is unit-testable — the same extraction `simulate` made for the movie
    // pipeline's gas-gated choice. All three arms run the SAME `galaxy_sim::run` loop:
    //
    //   * `--gpu` (S2) swaps the GPU LBVH force field in, which is what makes its f32
    //     accuracy ANSWERABLE — an f32 force field is judged by whether it grows the
    //     same arms, which needs a whole run through `arm-strength`, not a one-shot
    //     force comparison.
    //   * `--rigid-halo` (H2) adds the analytic halo on top of Barnes-Hut over a
    //     disk-only particle set.
    //
    // The shipped movie pipeline is untouched: it still hardcodes CPU for gas-free.
    let summary = run_isolated_disk(&mut state, &cfg, backend, out)?;
    println!(
        "ran {} steps to t = {:.3} ({} snapshots) in {:.1} s\n\
         next: galaxy-xtask arm-strength {}",
        summary.steps,
        summary.final_time,
        summary.snapshots_emitted,
        t0.elapsed().as_secs_f64(),
        out.display(),
    );
    Ok(())
}

// --- S2: the scaling ladder (unfurling-argent-arms) ----------------------------

/// S2's measurement: what one step of the S0 disk COSTS, per rung of the particle
/// ladder, on both force backends — plus the accuracy check that has to clear
/// before a GPU timing number means anything.
///
/// S0 already produced one cost data point (120k, 6 rotations, 28 min CPU) and it
/// carried the "100k–200k is producible" verdict. S2 turns that point into a curve,
/// because a single point cannot say where the path tops out, cannot price a rung
/// the plan has not run, and cannot compare backends at all.
///
/// **Per-step bursts, not whole runs.** A rung is timed by warming up and then
/// timing a short burst, best-of-N to damp scheduler noise. Full 6-rotation runs per
/// rung would cost hours to measure something a warmed-up burst answers in seconds,
/// and per-step cost is the unit that stays comparable across rungs that ran
/// different step counts.
///
/// **Time t = 0 AND a late-time state (`--from`).** Barnes-Hut cost is
/// clustering-sensitive: the S0 disk forms a bar, the tree deepens, and the walk
/// gets longer. A t=0-only ladder therefore *under*-reports the production cost. The
/// retained S0 snapshots are the free late-time input — pass the last one.
///
/// **The GPU comparison is NOT G6's.** G6 measured the *SPH* path losing to the CPU
/// at QUICK (2500 gas particles, grid + frozen-h_max over-gather). This scenario is
/// gas-free: the comparison here is LBVH gravity against rayon Barnes-Hut, a
/// different kernel mix, and the old verdict does not transfer in either direction.
///
/// **Accuracy gates the timing, not the other way round.** The GPU path is f32
/// (`galaxy_gpu` docs: no portable f64 compute in wgpu), so a timing win is
/// worthless unless the forces are good enough to grow the same arms. Every rung
/// reports `max |a_gpu − a_cpu| / |a_cpu|`, and rungs at or below `--direct-cap` also
/// report both backends against the exact O(N²) direct sum — which is the number
/// that matters, because it puts the f32 error next to the θ = 0.5 tree error the
/// pipeline already accepts.
///
/// This is a measurement, so — like `rung-spread` (I0), `grav-rung-spread` (I0b) and
/// `arm-strength` (S0) — it leaves the shipped force path textually untouched. In
/// particular it does NOT wire a gas-free GPU branch into `simulate_snapshots`: that
/// path is deliberately hardcoded CPU (byte-identity), and wiring is a follow-up only
/// if the number justifies it.
///
/// Usage: `disk-scaling [--rungs N,N,…] [--steps K] [--repeats R] [--run-steps K]
/// [--snapshots K] [--eps E] [--eps-scaled] [--gpu] [--direct-cap N]
/// [--from <snapshot.snap>] [--io-probe <dir>] [--disk-mass M] [--halo-mass M]
/// [--halo-scale A] [--scale-length RD] [--q Q] [--seed S]`.
fn disk_scaling_cmd(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str = "usage: disk-scaling [--rungs N,N,...] [--steps K] [--repeats R] \
         [--run-steps K] [--snapshots K] [--eps E] [--eps-scaled] [--gpu] [--direct-cap N] \
         [--from <snapshot.snap>] [--io-probe <dir>] [--disk-mass M] [--halo-mass M] \
         [--halo-scale A] [--scale-length RD] [--q Q] [--seed S]";
    // S0's four rungs plus the two the plan has never run — the whole point is to
    // price the band the user's scope call asked for (100k–200k) and one past it.
    let mut rungs: Vec<usize> = vec![15_000, 60_000, 120_000, 240_000];
    // 40 steps = the shipped `spiral` snapshot interval. That is not cosmetic on the
    // GPU side: a burst ends in one readback (to force the queue to drain), so a burst
    // of 40 amortizes exactly the one readback per interval a production GPU run would
    // pay. A short burst would charge that readback 10× too often.
    let (mut steps, mut repeats) = (40_u64, 2_u32);
    // The shipped `spiral` cadence: 2400 steps = 6 rotations, 61 snapshots.
    let (mut run_steps, mut snapshots) = (2_400_u64, 61_usize);
    let mut eps = 0.02_f64;
    let mut eps_scaled = false;
    let mut gpu = false;
    let mut render_probe = false;
    // The O(N²) oracle is affordable only at the low rungs; 20k ⇒ 4×10⁸ pairs.
    let mut direct_cap = 20_000_usize;
    let mut from: Option<PathBuf> = None;
    let mut io_probe: Option<PathBuf> = None;
    let (mut disk_mass, mut halo_mass, mut halo_scale) = (0.4_f64, 1.0_f64, 1.0_f64);
    let (mut scale_length, mut q) = (0.5_f64, 1.2_f64);
    let mut seed = 0x00C0_FFEE_u64;

    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = |flag: &str| -> Result<String, String> {
            it.next()
                .cloned()
                .ok_or(format!("{flag} needs a value\n{USAGE}"))
        };
        macro_rules! num {
            ($flag:expr, $slot:expr) => {{
                $slot = val($flag)?
                    .parse()
                    .map_err(|_| format!("{} must be a number", $flag))?
            }};
        }
        match a.as_str() {
            "--rungs" => {
                rungs = val("--rungs")?
                    .split(',')
                    .map(|s| s.trim().parse::<usize>())
                    .collect::<Result<_, _>>()
                    .map_err(|_| "--rungs must be a comma-separated list of integers")?;
            }
            "--steps" => num!("--steps", steps),
            "--repeats" => num!("--repeats", repeats),
            "--run-steps" => num!("--run-steps", run_steps),
            "--snapshots" => num!("--snapshots", snapshots),
            "--eps" => num!("--eps", eps),
            "--eps-scaled" => eps_scaled = true,
            "--gpu" => gpu = true,
            "--render-probe" => render_probe = true,
            "--direct-cap" => num!("--direct-cap", direct_cap),
            "--from" => from = Some(PathBuf::from(val("--from")?)),
            "--io-probe" => io_probe = Some(PathBuf::from(val("--io-probe")?)),
            "--disk-mass" => num!("--disk-mass", disk_mass),
            "--halo-mass" => num!("--halo-mass", halo_mass),
            "--halo-scale" => num!("--halo-scale", halo_scale),
            "--scale-length" => num!("--scale-length", scale_length),
            "--q" => num!("--q", q),
            "--seed" => num!("--seed", seed),
            other => return Err(format!("unexpected argument `{other}`\n{USAGE}").into()),
        }
    }
    if steps == 0 || repeats == 0 {
        return Err("--steps and --repeats must be non-zero".into());
    }
    for (name, v) in [
        ("--disk-mass", disk_mass),
        ("--halo-mass", halo_mass),
        ("--halo-scale", halo_scale),
        ("--scale-length", scale_length),
        ("--q", q),
        ("--eps", eps),
    ] {
        if !(v.is_finite() && v > 0.0) {
            return Err(format!("{name} must be positive and finite (got {v})").into());
        }
    }

    // The IC family S0 measured (and `spiral` ships): a near-maximal cool disk in a
    // live Plummer halo. dt is irrelevant to per-step COST but is taken from S0's
    // measured-converged cadence anyway, so a burst is a burst of the real run.
    let halo = Plummer::new(G, halo_mass, halo_scale);
    let r_max = 4.0 * scale_length;
    let disk = ExponentialDisk::new(disk_mass, scale_length, 0.1 * scale_length, r_max, halo)
        .with_toomre_q(q);
    let r_ref = 2.0 * scale_length;
    let t_orbit = std::f64::consts::TAU * r_ref / disk.circular_velocity(r_ref);
    let dt = t_orbit / 400.0;

    println!(
        "S2 disk-scaling — what does one step COST, and where does it top out?\n\
         (docs/plans/unfurling-argent-arms.md)\n\
         ladder     {rungs:?} (2:1 halo:disk, S0's split)\n\
         timing     {steps} steps/burst, best of {repeats}, after a warmup burst\n\
         softening  {}\n\
         backends   CPU Barnes-Hut (theta = {THETA}){}\n\
         projection {run_steps} steps (the shipped `spiral` cadence), \
             {snapshots} snapshots\n",
        if eps_scaled {
            format!("--eps-scaled: eps ∝ N^(-1/3) anchored at S0's (120k, {eps})")
        } else {
            format!("eps = {eps} (fixed, S0's value at every rung)")
        },
        if gpu {
            " + GPU-resident LBVH (f32)"
        } else {
            " only (pass --gpu to add the GPU-resident LBVH path)"
        },
    );

    // One resident stepper for the whole ascending ladder: creating a device per rung
    // provokes the documented wgpu device-churn flake, and reuse measures steady state
    // (the same discipline `bench_step_cost` uses).
    let mut resident: Option<(f64, galaxy_gpu::GpuResidentLeapfrog)> = None;

    println!(
        "  {:>9} {:>8} {:>10} {:>10} {:>10} {:>9} {:>10} {:>9} {:>8} {:>9}",
        "N",
        "eps",
        "CPU ms/st",
        "ns/part",
        "GPU ms/st",
        "GPU x",
        "run (CPU)",
        "run (GPU)",
        "state MB",
        "snaps GB",
    );

    let mut cpu_costs: Vec<galaxy_xtask::StepCost> = Vec::new();
    let mut gpu_costs: Vec<galaxy_xtask::StepCost> = Vec::new();
    let mut accuracy: Vec<GpuAccuracy> = Vec::new();

    for &n_total in &rungs {
        let (n_halo, n_disk) = galaxy_xtask::rung_split(n_total);
        let eps_n = if eps_scaled {
            galaxy_xtask::eps_for_n(eps, 120_000, n_total)
        } else {
            eps
        };
        let state = disk.sample(n_halo, n_disk, seed);

        let cpu = time_cpu_step(&state, eps_n, dt, steps, repeats);
        let gpu_cost = if gpu {
            Some(time_gpu_step(
                &mut resident,
                &state,
                eps_n,
                dt,
                steps,
                repeats,
            )?)
        } else {
            None
        };

        // Accuracy: the f32 GPU force field against the CPU tree it would replace,
        // and (where the O(N²) oracle is affordable) both against the exact sum.
        if gpu {
            let acc_gpu = gpu_accelerations(&state, eps_n)?;
            let mut acc_cpu = vec![DVec3::ZERO; state.len()];
            BarnesHut::new(G, eps_n, THETA).accelerations(&state, &mut acc_cpu);
            let vs_cpu = galaxy_xtask::accel_max_rel(&acc_gpu, &acc_cpu);
            let spread = rel_quantiles(&acc_gpu, &acc_cpu);
            let vs_exact = if n_total <= direct_cap {
                let mut exact = vec![DVec3::ZERO; state.len()];
                galaxy_solvers::DirectSum::new(G, eps_n).accelerations(&state, &mut exact);
                Some((
                    galaxy_xtask::accel_max_rel(&acc_gpu, &exact),
                    galaxy_xtask::accel_max_rel(&acc_cpu, &exact),
                ))
            } else {
                None
            };
            accuracy.push(GpuAccuracy {
                n: n_total,
                vs_cpu,
                spread,
                vs_exact,
            });
        }

        // Memory floor and I/O budget. `state MB` is the STATE columns only (the
        // tree, the acc buffer and the renderprep frame are on top) — a floor, not a
        // peak RSS.
        let state_mb = n_total as f64 * STATE_BYTES_PER_PARTICLE as f64 / (1 << 20) as f64;
        let snaps_gb = snapshots as f64
            * galaxy_xtask::snapshot_file_bytes(n_total, "nbody-G1", env!("CARGO_PKG_VERSION"))
                as f64
            / (1u64 << 30) as f64;

        println!(
            "  {:>9} {:>8.5} {:>10.2} {:>10.1} {:>10} {:>9} {:>10} {:>9} {:>8.1} {:>9.2}",
            n_total,
            eps_n,
            cpu.per_step_secs * 1e3,
            cpu.ns_per_particle_step(),
            gpu_cost
                .map(|g| format!("{:.2}", g.per_step_secs * 1e3))
                .unwrap_or_else(|| "-".into()),
            gpu_cost
                .map(|g| format!("{:.1}x", cpu.per_step_secs / g.per_step_secs))
                .unwrap_or_else(|| "-".into()),
            hms(cpu.run_secs(run_steps)),
            gpu_cost
                .map(|g| hms(g.run_secs(run_steps)))
                .unwrap_or_else(|| "-".into()),
            state_mb,
            snaps_gb,
        );

        if let Some(dir) = &io_probe {
            std::fs::create_dir_all(dir)?;
            let path = dir.join(format!("probe_{n_total}.snap"));
            let header = galaxy_io::Header::for_state(&state, 0, eps_n, seed, 0, "nbody-G1");
            let t = std::time::Instant::now();
            galaxy_io::write_file(&path, &header, &state)?;
            let secs = t.elapsed().as_secs_f64();
            let bytes = std::fs::metadata(&path)?.len();
            let estimated =
                galaxy_xtask::snapshot_file_bytes(n_total, "nbody-G1", env!("CARGO_PKG_VERSION"));
            println!(
                "      io-probe: {:.1} MB in {:.2} s ({:.0} MB/s), estimator {} \
                 → whole run {:.1} min",
                bytes as f64 / (1 << 20) as f64,
                secs,
                bytes as f64 / (1 << 20) as f64 / secs,
                if bytes == estimated {
                    "exact"
                } else {
                    "MISMATCH"
                },
                secs * snapshots as f64 / 60.0,
            );
            std::fs::remove_file(&path)?;
        }

        if render_probe {
            let (prep_secs, frame_secs, splats) = probe_render_cost(&state, eps_n)?;
            // The movie is `subframes` interpolated frames per snapshot interval
            // (M6c), so prep runs per SNAPSHOT and render runs per FRAME.
            let frames = galaxy_xtask::movie_frame_count(snapshots, SUBFRAMES);
            println!(
                "      render-probe: prep {:.1} s/snapshot × {snapshots} = {}   \
                 render {:.0} ms/frame × {frames} = {}   ({splats} splats)",
                prep_secs,
                hms(prep_secs * snapshots as f64),
                frame_secs * 1e3,
                hms(frame_secs * frames as f64),
            );
        }

        cpu_costs.push(cpu);
        if let Some(g) = gpu_cost {
            gpu_costs.push(g);
        }
    }

    // The regime readout: p in t ∝ N^p between consecutive rungs.
    println!("\n  scaling exponent p (t ∝ N^p; Barnes-Hut theory ≈ 1.05–1.1 over a 2× step):");
    for w in cpu_costs.windows(2) {
        println!(
            "    CPU {:>7} → {:<7}  p = {:.2}",
            w[0].n,
            w[1].n,
            galaxy_xtask::scaling_exponent(w[0], w[1])
        );
    }
    for w in gpu_costs.windows(2) {
        println!(
            "    GPU {:>7} → {:<7}  p = {:.2}",
            w[0].n,
            w[1].n,
            galaxy_xtask::scaling_exponent(w[0], w[1])
        );
    }

    if !accuracy.is_empty() {
        println!(
            "\n  GPU accuracy (f32 LBVH). The gate is NOT `is it small` but `is it small\n\
             \x20 NEXT TO the theta = {THETA} tree error the pipeline already accepts`:"
        );
        for GpuAccuracy {
            n,
            vs_cpu,
            spread,
            vs_exact,
        } in &accuracy
        {
            match vs_exact {
                Some((gpu_ex, cpu_ex)) => println!(
                    "    N = {n:>7}  vs CPU tree: max {vs_cpu:.2e} p99 {:.2e} p50 {:.2e}   \
                     vs EXACT max: GPU {gpu_ex:.2e}, CPU tree {cpu_ex:.2e}",
                    spread.0, spread.1,
                ),
                None => println!(
                    "    N = {n:>7}  vs CPU tree: max {vs_cpu:.2e} p99 {:.2e} p50 {:.2e}   \
                     (vs exact skipped: N > --direct-cap)",
                    spread.0, spread.1,
                ),
            }
        }
        println!(
            "    (max is a ONE-particle statistic and lands on whichever particle sits\n\
             \x20    nearest a force cancellation — |a| in the denominator. p50/p99 are what\n\
             \x20    say whether the field as a whole agrees; the decisive test is the\n\
             \x20    STATISTICAL one: run both backends and compare `arm-strength`.)"
        );
    }

    // The late-time arm: the same measurement on a real evolved state. Barnes-Hut
    // cost tracks clustering, so this is the factor a t=0 ladder is missing.
    if let Some(path) = &from {
        let (header, state) = galaxy_io::read_file(path)?;
        let n = state.len();
        let cpu = time_cpu_step(&state, eps_n_of(&header, eps), dt, steps, repeats);
        let ic = disk.sample(
            galaxy_xtask::rung_split(n).0,
            galaxy_xtask::rung_split(n).1,
            seed,
        );
        let cpu_t0 = time_cpu_step(&ic, eps_n_of(&header, eps), dt, steps, repeats);
        println!(
            "\n  late-time cost ({}, t = {:.2}, N = {n}):\n\
             \x20   CPU {:.2} ms/step vs {:.2} ms/step at t = 0  ⇒  clustering factor {:.2}x\n\
             \x20   projected {run_steps}-step run at the LATE-TIME cost: {}",
            path.display(),
            state.time,
            cpu.per_step_secs * 1e3,
            cpu_t0.per_step_secs * 1e3,
            cpu.per_step_secs / cpu_t0.per_step_secs,
            hms(cpu.run_secs(run_steps)),
        );
        if gpu {
            let g = time_gpu_step(
                &mut resident,
                &state,
                eps_n_of(&header, eps),
                dt,
                steps,
                repeats,
            )?;
            let g0 = time_gpu_step(
                &mut resident,
                &ic,
                eps_n_of(&header, eps),
                dt,
                steps,
                repeats,
            )?;
            println!(
                "\x20   GPU {:.2} ms/step vs {:.2} ms/step at t = 0  ⇒  clustering factor {:.2}x",
                g.per_step_secs * 1e3,
                g0.per_step_secs * 1e3,
                g.per_step_secs / g0.per_step_secs,
            );
        }
    }
    println!();
    Ok(())
}

/// One rung's GPU force-accuracy readout: the f32 LBVH field against the CPU tree it
/// would replace, and — where the O(N²) oracle is affordable — both against the exact
/// direct sum, so the f32 error can be read next to the θ tree error rather than
/// against an absolute threshold nobody has justified.
struct GpuAccuracy {
    n: usize,
    vs_cpu: f64,
    /// `(p99, p50)` of the same per-particle relative difference — the distribution
    /// behind the one-particle max.
    spread: (f64, f64),
    /// `(GPU vs exact, CPU tree vs exact)`, or `None` past `--direct-cap`.
    vs_exact: Option<(f64, f64)>,
}

/// `(p99, p50)` of the per-particle relative difference `|a_i − b_i| / |b_i|` — the
/// context that keeps [`galaxy_xtask::accel_max_rel`]'s one-particle maximum
/// interpretable. Reporting only: the gated headline stays the max.
fn rel_quantiles(a: &[DVec3], b: &[DVec3]) -> (f64, f64) {
    let mut rel: Vec<f64> = a
        .iter()
        .zip(b)
        .map(|(x, r)| (*x - *r).length() / r.length().max(f64::MIN_POSITIVE))
        .collect();
    if rel.is_empty() {
        return (0.0, 0.0);
    }
    rel.sort_by(f64::total_cmp);
    let at = |f: f64| rel[((f * rel.len() as f64) as usize).min(rel.len() - 1)];
    (at(0.99), at(0.50))
}

/// In-memory bytes per particle of a `State`: `pos`/`vel` 3×f64 each, `mass` f64,
/// `id` u64, `progenitor` u16, `kind` u8, `u` f64, `formation_time` f64. Larger than
/// the on-disk [`galaxy_xtask::SNAPSHOT_BYTES_PER_PARTICLE`] because `mass` is f64 in
/// core and f32 on disk.
const STATE_BYTES_PER_PARTICLE: usize = 24 + 24 + 8 + 8 + 2 + 1 + 8 + 8;

/// The softening a `--from` snapshot was run at, so the late-time timing walks the
/// tree the run actually built. Falls back to the CLI value if the header carries a
/// non-positive one.
fn eps_n_of(header: &galaxy_io::Header, fallback: f64) -> f64 {
    if header.softening > 0.0 {
        header.softening
    } else {
        fallback
    }
}

/// Wall-clock of one CPU Barnes-Hut leapfrog step at this state, as best-of-`repeats`
/// bursts of `steps` after one warmup burst. Best-of (not mean) because the noise is
/// one-sided — another process stealing a core can only make a burst slower.
fn time_cpu_step(
    state: &State,
    eps: f64,
    dt: f64,
    steps: u64,
    repeats: u32,
) -> galaxy_xtask::StepCost {
    use galaxy_core::{Integrator, LeapfrogKdk, StaticBackground};
    let bg = StaticBackground;
    let burst = |s: &State| -> f64 {
        let mut w = s.clone();
        let mut solver = BarnesHut::new(G, eps, THETA);
        let mut integ = LeapfrogKdk::new();
        integ.prime(&w, &mut solver); // exclude the first-step priming force eval
        let t = std::time::Instant::now();
        for _ in 0..steps {
            integ.step(&mut w, &mut solver, &bg, dt);
        }
        t.elapsed().as_secs_f64() / steps as f64
    };
    burst(state); // warmup: allocator, thread pool, caches
    let mut best = f64::INFINITY;
    for _ in 0..repeats {
        best = best.min(burst(state));
    }
    galaxy_xtask::StepCost {
        n: state.len(),
        per_step_secs: best,
    }
}

/// Wall-clock of one GPU-resident LBVH leapfrog step, same burst discipline. The
/// stepper is created once and reused across rungs (`resident`): per-rung device
/// creation provokes the documented wgpu device-churn flake, and reuse measures
/// steady state. Softening is baked into the stepper at construction, so a ladder
/// with `--eps-scaled` rebuilds it when ε changes.
fn time_gpu_step(
    resident: &mut Option<(f64, galaxy_gpu::GpuResidentLeapfrog)>,
    state: &State,
    eps: f64,
    dt: f64,
    steps: u64,
    repeats: u32,
) -> Result<galaxy_xtask::StepCost, Box<dyn std::error::Error>> {
    // `GpuResidentLeapfrog` owns (g, softening, theta) from construction, and exposes
    // no accessor for them — so the ε it was built with is tracked alongside it here
    // rather than by adding a getter to the shipped GPU crate. A changed ε means a new
    // stepper, otherwise the timing would silently be at the old force law.
    let rebuild = resident.as_ref().is_none_or(|(e, _)| *e != eps);
    if rebuild {
        *resident = Some((eps, galaxy_gpu::GpuResidentLeapfrog::new(G, eps, THETA)?));
    }
    let (_, r) = resident.as_mut().expect("built above");
    r.upload(state);
    r.step_many(dt, steps); // warmup: pipeline/shader warmup, buffer first-touch
    let mut best = f64::INFINITY;
    for _ in 0..repeats {
        let t = std::time::Instant::now();
        r.step_many(dt, steps);
        // `step_many` batches submits; a readback forces the queue to drain, so the
        // measured time is work COMPLETED, not work merely enqueued.
        let _ = r.snapshot();
        best = best.min(t.elapsed().as_secs_f64() / steps as f64);
    }
    Ok(galaxy_xtask::StepCost {
        n: state.len(),
        per_step_secs: best,
    })
}

/// The OTHER half of a showpiece's cost, which S0's sim-only 28 min does not
/// contain: `(renderprep seconds per snapshot, render seconds per frame, splats)`.
///
/// The prep number is the one that scales badly. `renderprep::knn_density` is a
/// brute O(N²) k-th-nearest-neighbour pass — deliberately, as the reference oracle —
/// and the movie pipeline runs it once per snapshot (shared between the density
/// boost, size-by-density and the SF compression proxy, which is why it is timed
/// with all three ON: they cost one pass, not three). Quadrupling N therefore
/// multiplies prep by ~16 while the sim only doubles.
///
/// The render number is per FRAME, not per snapshot: M6c Hermite-upsamples
/// [`SUBFRAMES`] in-betweens per interval, so a 61-snapshot movie draws 481 frames.
/// Splatting is O(N × splat area), so it scales close to linearly in N.
///
/// The look knobs here are the pipeline's cost-relevant ones, not a scenario's
/// aesthetic ones: what sets the price is *which passes run*, not what colors they
/// produce. Frames are rendered at the full [`FRAME_W`]×[`FRAME_H`], since a probe
/// at QUICK's 640×360 would under-report the fill cost 4×.
fn probe_render_cost(
    state: &State,
    eps: f64,
) -> Result<(f64, f64, usize), Box<dyn std::error::Error>> {
    let prep = PrepConfig {
        palette: vec![[0.05, 0.035, 0.025], [1.0, 0.72, 0.45]],
        brightness_per_mass: PEAK_BRIGHTNESS,
        size: 0.12,
        density: Some(galaxy_renderprep::DensityColoring {
            k: DENSITY_K,
            softening: eps,
            strength: DENSITY_STRENGTH,
        }),
        size_by_density: Some(galaxy_renderprep::SizeByDensity {
            k: DENSITY_K,
            softening: eps,
            min_frac: SIZE_MIN_FRAC,
            max_frac: SIZE_MAX_FRAC,
        }),
        ..PrepConfig::default()
    };
    let t = std::time::Instant::now();
    let frame = prepare(state, &prep);
    let prep_secs = t.elapsed().as_secs_f64();

    let rcfg = RenderConfig {
        width: FRAME_W,
        height: FRAME_H,
        falloff: FALLOFF,
        ..RenderConfig::default()
    };
    let (bmin, bmax) = frame.bounds();
    let camera = Camera::frame_bounds(
        bmin,
        bmax,
        Vec3::NEG_Z,
        Vec3::Y,
        DEFAULT_MARGIN,
        rcfg.aspect(),
    );
    let renderer = Renderer::new()?;
    renderer.render_frame(&frame, &camera, &rcfg)?; // warmup: device, pipelines
    let t = std::time::Instant::now();
    renderer.render_frame(&frame, &camera, &rcfg)?;
    Ok((prep_secs, t.elapsed().as_secs_f64(), frame.len()))
}

/// The GPU force field for the accuracy check, via [`galaxy_gpu::GpuLbvhFused`] — the
/// `ForceSolver` wrapper over the SAME `FusedCore` build+traverse pipeline (same f32
/// WGSL) the resident stepper runs, so this measures the resident path's force error
/// without hand-rolling a readback into it.
fn gpu_accelerations(state: &State, eps: f64) -> Result<Vec<DVec3>, Box<dyn std::error::Error>> {
    let mut solver = galaxy_gpu::GpuLbvhFused::new(G, eps, THETA)?;
    let mut acc = vec![DVec3::ZERO; state.len()];
    solver.accelerations(state, &mut acc);
    Ok(acc)
}

/// `1h 23m 45s`-style duration, so a projected run time reads at a glance.
fn hms(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    if s >= 3600 {
        format!("{}h{:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

/// S0's measurement: the `m`-fold spiral amplitude per radial bin per snapshot,
/// always reported against its shot-noise floor, plus the σ_R / σ_z / Q heating
/// readout that tells a null result apart from a heated one.
///
/// The disk population is selected by `Progenitor(1)` (the tag `ic/src/disk.rs`
/// gives disk particles; halo particles are `Progenitor(0)`). Measuring the halo
/// too would bury the signal: it is a hot, thick, axisymmetric background whose
/// only contribution is to drive every amplitude toward zero.
///
/// # `--energy`: the control on the whole measurement
///
/// σ_R rising is the headline heating readout, but on its own it is ambiguous:
/// an under-resolved timestep heats a disk exactly like live-halo shot noise
/// does, and S0 would then write down "heating erases the arms" when the honest
/// answer is "the timestep did." Total energy `E = KE + PE` (with the SOFTENED
/// potential, matching the force — DESIGN/CLAUDE gotcha) is the standard control:
/// it is conserved *through* physical heating, which only moves energy from
/// ordered rotation into random motion, so drift in `E` indicts the INTEGRATOR
/// specifically. Off by default because it is O(N²) per snapshot — affordable at
/// the low rungs of the N-ladder, where the timestep is calibrated, and pointless
/// to repeat at the top once `dt` is fixed.
///
/// Usage: `arm-strength <snapshots_dir | snapshot.snap> [--m M] [--bins B]
/// [--rmax R] [--detail K] [--energy] [--eps E]`.
fn arm_strength_cmd(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str =
        "usage: arm-strength <snapshots_dir | snapshot.snap> [--m M] [--bins B] [--rmax R] \
         [--detail K] [--energy] [--eps E]";
    let mut path: Option<PathBuf> = None;
    let (mut m, mut bins, mut detail) = (2_u32, 12_usize, 3_usize);
    let mut r_max: Option<f64> = None;
    let mut energy = false;
    // Must MATCH the run's softening or the potential no longer pairs with the
    // force that produced the trajectory, and the "drift" is just a mismatch.
    let mut eps = 0.02_f64;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = |flag: &str| -> Result<String, String> {
            it.next()
                .cloned()
                .ok_or(format!("{flag} needs a value\n{USAGE}"))
        };
        match a.as_str() {
            "--m" => m = val("--m")?.parse().map_err(|_| "--m must be an integer")?,
            "--bins" => {
                bins = val("--bins")?
                    .parse()
                    .map_err(|_| "--bins must be an integer")?
            }
            "--detail" => {
                detail = val("--detail")?
                    .parse()
                    .map_err(|_| "--detail must be an integer")?
            }
            "--rmax" => {
                r_max = Some(
                    val("--rmax")?
                        .parse()
                        .map_err(|_| "--rmax must be a number")?,
                )
            }
            "--energy" => energy = true,
            "--eps" => {
                eps = val("--eps")?
                    .parse()
                    .map_err(|_| "--eps must be a number")?
            }
            other if path.is_none() => path = Some(PathBuf::from(other)),
            other => return Err(format!("unexpected argument `{other}`\n{USAGE}").into()),
        }
    }
    let path = path.ok_or_else(|| format!("no snapshot given\n{USAGE}"))?;
    if bins == 0 || m == 0 {
        return Err("--bins and --m must be non-zero".into());
    }

    let files: Vec<PathBuf> = if path.is_dir() {
        let mut v: Vec<PathBuf> = std::fs::read_dir(&path)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "snap"))
            .collect();
        v.sort(); // snapshot_<step:08>.snap → lexicographic == time order
        if v.is_empty() {
            return Err(format!("no .snap files under {}", path.display()).into());
        }
        v
    } else {
        vec![path.clone()]
    };

    // The disk population, and the measurement radius. Default r_max is the disk's
    // 95th-percentile radius AT t = 0 — fixed once, so a later expansion of the
    // disk cannot silently move the goalposts between snapshots.
    let disk_of = |s: &State| -> Vec<bool> { s.progenitor.iter().map(|p| p.0 == 1).collect() };
    let (_, first) = galaxy_io::read_file(&files[0])?;
    let sel0 = disk_of(&first);
    let mut radii: Vec<f64> = first
        .pos
        .iter()
        .zip(&sel0)
        .filter(|(_, &k)| k)
        .map(|(p, _)| p.x.hypot(p.y))
        .collect();
    if radii.is_empty() {
        return Err("no disk particles (Progenitor(1)) in the first snapshot".into());
    }
    radii.sort_by(f64::total_cmp);
    let r_max = r_max.unwrap_or_else(|| radii[(0.95 * radii.len() as f64) as usize]);
    if r_max.is_nan() || r_max <= 0.0 {
        return Err(format!("--rmax must be positive (got {r_max})").into());
    }

    println!(
        "S0 arm-strength — do spiral arms grow, and do they SURVIVE?\n\
         (docs/plans/unfurling-argent-arms.md)\n\
         source     {}\n\
         snapshots  {}\n\
         population {} disk particles (Progenitor(1)); halo excluded\n\
         binning    m = {m}, {bins} bins over R = 0 .. {r_max:.3} (disk P95 at t=0)\n",
        path.display(),
        files.len(),
        radii.len(),
    );

    // The time series: one row per snapshot. `A/floor` is the verdict column — an
    // amplitude is a detection only relative to the axisymmetric noise it sits on.
    if energy {
        println!(
            "  (--energy: O(N^2) total energy per snapshot at eps = {eps}, the INTEGRATOR\n\
             \x20  control — drift here means the timestep, not the physics, is heating the disk)"
        );
    }
    println!(
        "  {:<24} {:>7} {:>9} {:>8} {:>9} {:>9} {:>9} {:>9}{}",
        "snapshot",
        "t",
        "peak A_m",
        "at R",
        "A/floor",
        "mean sig_R",
        "sig_z",
        "min Q",
        if energy {
            format!("{:>13}{:>10}", "E_tot", "dE/|E0|")
        } else {
            String::new()
        }
    );
    struct Row {
        time: f64,
        peak: f64,
        peak_ratio: f64,
        file: PathBuf,
    }
    let mut rows = Vec::new();
    let mut e0: Option<f64> = None;
    for f in &files {
        let (_, s) = galaxy_io::read_file(f)?;
        let sel = disk_of(&s);
        let profile = galaxy_xtask::arm_profile(&s, &sel, m, bins, r_max);
        let q = galaxy_xtask::toomre_q_profile(&profile, G);

        // Peak over bins of the amplitude-to-floor RATIO, not of the raw
        // amplitude: a sparse outer bin can post a large amplitude that is pure
        // noise, and the ratio is what disqualifies it.
        let mut peak = (0.0_f64, 0.0_f64, 0.0_f64); // (ratio, amplitude, radius)
        for b in &profile {
            if b.count == 0 || b.noise_floor <= 0.0 {
                continue;
            }
            let ratio = b.amplitude / b.noise_floor;
            if ratio > peak.0 {
                peak = (ratio, b.amplitude, 0.5 * (b.r_lo + b.r_hi));
            }
        }
        let occupied: Vec<&galaxy_xtask::ArmBin> = profile.iter().filter(|b| b.count > 0).collect();
        let mean_of = |f: &dyn Fn(&galaxy_xtask::ArmBin) -> f64| -> f64 {
            if occupied.is_empty() {
                return f64::NAN;
            }
            occupied.iter().map(|b| f(b)).sum::<f64>() / occupied.len() as f64
        };
        let min_q = q
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f64::INFINITY, f64::min);
        // Energy over EVERY particle (halo included): the integrator control is a
        // property of the whole system, not of the population being measured.
        let e_col = if energy {
            let ke: f64 = s
                .vel
                .iter()
                .zip(&s.mass)
                .map(|(v, &m)| 0.5 * m * v.length_squared())
                .sum();
            let e = ke + galaxy_solvers::potential::potential_energy_parallel(&s, G, eps);
            let base = *e0.get_or_insert(e);
            format!("{e:>13.6e}{:>10.2e}", (e - base) / base.abs())
        } else {
            String::new()
        };
        let name = f.file_name().and_then(|s| s.to_str()).unwrap_or("?");
        println!(
            "  {name:<24} {:>7.2} {:>9.4} {:>8.3} {:>9.1} {:>9.4} {:>9.4} {:>9.2}{e_col}",
            s.time,
            peak.1,
            peak.2,
            peak.0,
            mean_of(&|b| b.sigma_r),
            mean_of(&|b| b.sigma_z),
            min_q,
        );
        rows.push(Row {
            time: s.time,
            peak: peak.1,
            peak_ratio: peak.0,
            file: f.clone(),
        });
    }

    // Radial detail for a few snapshots, evenly spaced across the run. This is
    // where a BAR is told from a SPIRAL: same amplitude, but a bar's phase is flat
    // in radius while a spiral's winds.
    // Evenly spaced across the run, endpoints included: `--detail 3` over 40
    // snapshots gives first / middle / last.
    let picks: Vec<usize> = match detail {
        0 => Vec::new(),
        _ if rows.len() <= detail => (0..rows.len()).collect(),
        1 => vec![rows.len() - 1],
        d => (0..d).map(|i| i * (rows.len() - 1) / (d - 1)).collect(),
    };
    for i in picks {
        let (_, s) = galaxy_io::read_file(&rows[i].file)?;
        let sel = disk_of(&s);
        let profile = galaxy_xtask::arm_profile(&s, &sel, m, bins, r_max);
        let q = galaxy_xtask::toomre_q_profile(&profile, G);
        println!(
            "\n  --- t = {:.2} ({}) ---\n  {:>7} {:>7} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7}",
            s.time,
            rows[i]
                .file
                .file_name()
                .and_then(|x| x.to_str())
                .unwrap_or("?"),
            "R",
            "count",
            "A_m",
            "floor",
            "A/floor",
            "phase",
            "d_phi",
            "sig_R",
            "Sigma",
            "Q"
        );
        let mut prev: Option<&galaxy_xtask::ArmBin> = None;
        for (b, qq) in profile.iter().zip(&q) {
            let ratio = if b.noise_floor > 0.0 {
                b.amplitude / b.noise_floor
            } else {
                f64::NAN
            };
            // Fold-aware winding from the previous bin: ~0 at every radius is a
            // BAR, a consistent single sign is a spiral. Reading the folded
            // `phase` column by eye instead would let either call be made.
            let d_phi = match prev {
                Some(p) if p.count > 0 && b.count > 0 => {
                    galaxy_xtask::phase_delta(p.phase, b.phase, m)
                }
                _ => f64::NAN,
            };
            println!(
                "  {:>7.3} {:>7} {:>8.4} {:>8.4} {:>8.1} {:>8.3} {:>8.3} {:>8.4} {:>8.4} {:>7.2}",
                0.5 * (b.r_lo + b.r_hi),
                b.count,
                b.amplitude,
                b.noise_floor,
                ratio,
                b.phase,
                d_phi,
                b.sigma_r,
                b.surface_density,
                qq,
            );
            prev = Some(b);
        }
    }

    // Temporal coherence: the discriminator between a PATTERN and mere structure
    // above the floor. A real spiral/bar rotates at a roughly steady pattern
    // speed, so at fixed radius the phase advances smoothly snapshot to snapshot;
    // uncorrelated noise re-randomizes it. Reported per bin as the mean advance
    // and its scatter, restricted to snapshots where the bin is actually a
    // detection — an advance measured on a noise bin is itself noise.
    if rows.len() > 3 {
        const DETECT: f64 = 2.0; // the plan's non-detection threshold
        let mut phases: Vec<Vec<Option<f64>>> = Vec::new();
        let mut times: Vec<f64> = Vec::new();
        for f in &files {
            let (_, s) = galaxy_io::read_file(f)?;
            let sel = disk_of(&s);
            times.push(s.time);
            phases.push(
                galaxy_xtask::arm_profile(&s, &sel, m, bins, r_max)
                    .iter()
                    .map(|b| {
                        (b.count > 0
                            && b.noise_floor > 0.0
                            && b.amplitude / b.noise_floor >= DETECT)
                            .then_some(b.phase)
                    })
                    .collect(),
            );
        }
        println!(
            "\n  PATTERN COHERENCE (m = {m}): phase advance per snapshot at FIXED radius,\n\
             \x20 over consecutive pairs where BOTH snapshots detect (A/floor >= {DETECT:.0}).\n\
             \x20 A pattern rotates steadily => |mean| large vs its scatter. Noise => mean ~ 0,\n\
             \x20 scatter ~ the full +-pi/m range ({:.2}).\n\
             \x20 {:>7} {:>7} {:>10} {:>10} {:>10}",
            std::f64::consts::PI / m as f64,
            "R",
            "pairs",
            "mean dphi",
            "scatter",
            "|mean|/sc"
        );
        for k in 0..bins {
            let deltas: Vec<f64> = (1..phases.len())
                .filter_map(|t| match (phases[t - 1][k], phases[t][k]) {
                    (Some(a), Some(b)) => Some(galaxy_xtask::phase_delta(a, b, m)),
                    _ => None,
                })
                .collect();
            let detections = phases.iter().filter(|p| p[k].is_some()).count();
            if deltas.len() < 3 {
                // Printed, not skipped: "this bin was rarely a detection" is
                // itself the finding, and a silently omitted row reads as if the
                // bin were never measured.
                println!(
                    "  {:>7.3} {:>7} {:>10} {:>10} {:>10}   ({detections}/{} snapshots detect)",
                    (k as f64 + 0.5) * r_max / bins as f64,
                    deltas.len(),
                    "-",
                    "-",
                    "-",
                    phases.len(),
                );
                continue;
            }
            let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
            let scatter = (deltas.iter().map(|d| (d - mean).powi(2)).sum::<f64>()
                / deltas.len() as f64)
                .sqrt();
            println!(
                "  {:>7.3} {:>7} {:>10.4} {:>10.4} {:>10.2}",
                (k as f64 + 0.5) * r_max / bins as f64,
                deltas.len(),
                mean,
                scatter,
                mean.abs() / scatter.max(f64::MIN_POSITIVE),
            );
        }
    }

    if rows.len() > 2 {
        // The S0 success criterion, stated in the plan BEFORE the run: the
        // amplitude must rise well clear of the floor AND still be there at the
        // end. Growth that decays back into the noise is the numerical-heating
        // failure this whole experiment exists to detect.
        let peak_ratio = rows.iter().map(|r| r.peak_ratio).fold(0.0, f64::max);
        let late = &rows[rows.len().saturating_sub(rows.len() / 3).max(1)..];
        let late_mean = late.iter().map(|r| r.peak_ratio).sum::<f64>() / late.len() as f64;
        let peak_at = rows
            .iter()
            .max_by(|a, b| a.peak_ratio.total_cmp(&b.peak_ratio))
            .map(|r| r.time)
            .unwrap_or(f64::NAN);
        println!(
            "\nVERDICT INPUTS (the criterion is in the plan, fixed before the run)\n\
             peak A/floor        {peak_ratio:.1}× at t = {peak_at:.2} (peak amplitude {:.4})\n\
             late-run A/floor    {late_mean:.1}× (mean over the last third, t >= {:.2})\n\
             retention           {:.0}% of peak\n\n\
             Read it as: amplitudes within ~2x of the floor are NON-detections (the\n\
             measured value is the vector sum of pattern and noise, so it is biased UP\n\
             near the floor). A large peak that decays back toward the floor is arms\n\
             being erased -- cross-check the sig_R column: rising sig_R with falling A\n\
             is numerical heating, flat sig_R with no A is a too-stable disk (which is\n\
             dial-fixable, unlike heating).",
            rows.iter().map(|r| r.peak).fold(0.0, f64::max),
            late.first().map(|r| r.time).unwrap_or(f64::NAN),
            100.0 * late_mean / peak_ratio.max(f64::MIN_POSITIVE),
        );
    }
    Ok(())
}

/// Integrate the grid along each axis into three column-density panels
/// (z | y | x views), normalized to a shared robust peak so the panels are
/// comparable, side by side in one linear HDR image (rows flipped so +vertical
/// is up, the render convention).
fn column_density_sheet(grid: &galaxy_renderprep::GasGrid) -> galaxy_render::HdrImage {
    let [nx, ny, nz] = grid.dims;
    let cell = grid.cell_size();
    let res = nx.max(ny).max(nz) as usize; // panels are dims-sized; cubic in practice
    let gap = 8usize;
    let width = 3 * res + 2 * gap;
    let mut panels = vec![vec![0.0f64; res * res]; 3];

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let rho = grid.data[grid.index(ix, iy, iz)] as f64;
                // ∫ρ dz → (x, y); ∫ρ dy → (x, z); ∫ρ dx → (y, z).
                panels[0][(iy as usize) * res + ix as usize] += rho * cell.z;
                panels[1][(iz as usize) * res + ix as usize] += rho * cell.y;
                panels[2][(iz as usize) * res + iy as usize] += rho * cell.x;
            }
        }
    }

    // Shared normalization: the 99.5th percentile of nonzero column densities,
    // so a lone peak cannot crush the lanes to black.
    let mut all: Vec<f64> = panels
        .iter()
        .flatten()
        .copied()
        .filter(|&v| v > 0.0)
        .collect();
    all.sort_by(|a, b| a.total_cmp(b));
    let scale = if all.is_empty() {
        1.0
    } else {
        1.0 / all[(all.len() - 1) * 995 / 1000].max(f64::MIN_POSITIVE)
    };

    let mut pixels = vec![[0.0f32, 0.0, 0.0, 1.0]; width * res];
    for (p, panel) in panels.iter().enumerate() {
        let x_off = p * (res + gap);
        for row in 0..res {
            for col in 0..res {
                let v = (panel[(res - 1 - row) * res + col] * scale) as f32;
                pixels[row * width + x_off + col] = [v, v, v, 1.0];
            }
        }
    }
    galaxy_render::HdrImage {
        width: width as u32,
        height: res as u32,
        pixels,
    }
}

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// One row of the O(N)-win table: grid vs brute density at a fixed h, on `n`
/// particles, and the (must-be-zero) relative difference between them.
#[derive(Clone, Copy)]
struct DensityTiming {
    n: usize,
    t_grid: std::time::Duration,
    t_brute: std::time::Duration,
    max_rel: f64,
}

/// Time the grid gather and the brute O(N²) sum at the *same* smoothing lengths
/// (the ones the adaptive pass converges to for this exact point set), so the
/// two compute the identical quantity and the timing ratio is a pure
/// data-structure comparison. Returns both wall-clocks and their max relative
/// difference (the bit-exact invariant, expected 0).
fn time_density(pos: &[glam::DVec3], mass: &[f64], cfg: &DensityConfig) -> DensityTiming {
    use std::time::Instant;
    let h = density_adaptive(pos, mass, cfg, None).h;
    let t0 = Instant::now();
    let rho_grid = density_fixed(pos, mass, &h);
    let t_grid = t0.elapsed();
    let t0 = Instant::now();
    let rho_brute = reference_density(pos, mass, &h);
    let t_brute = t0.elapsed();
    let max_rel = rho_grid
        .iter()
        .zip(&rho_brute)
        .map(|(&a, &b)| (a - b).abs() / b.abs().max(f64::MIN_POSITIVE))
        .fold(0.0_f64, f64::max);
    DensityTiming {
        n: pos.len(),
        t_grid,
        t_brute,
        max_rel,
    }
}

fn min_median_max(v: &[f64]) -> (f64, f64, f64) {
    let mut s: Vec<f64> = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    (s[0], s[s.len() / 2], s[s.len() - 1])
}

/// Spearman rank correlation of two positive fields (compared in log space, which
/// is monotone so it does not change ranks — it just makes ties from the `0.0`
/// k-NN sentinel explicit). Returns Pearson correlation of the fractional ranks;
/// `NaN`-safe via `total_cmp`.
fn spearman_log(a: &[f64], b: &[f64]) -> f64 {
    let ra = fractional_ranks(a);
    let rb = fractional_ranks(b);
    let n = ra.len() as f64;
    let (ma, mb) = (ra.iter().sum::<f64>() / n, rb.iter().sum::<f64>() / n);
    let mut cov = 0.0;
    let mut va = 0.0;
    let mut vb = 0.0;
    for (x, y) in ra.iter().zip(&rb) {
        cov += (x - ma) * (y - mb);
        va += (x - ma).powi(2);
        vb += (y - mb).powi(2);
    }
    let denom = (va * vb).sqrt();
    if denom > 0.0 {
        cov / denom
    } else {
        0.0 // a constant field has no rank spread — correlation undefined → 0
    }
}

/// Average ("fractional") ranks, so tied values share the mean of the ranks they
/// span — the standard Spearman tie handling.
fn fractional_ranks(v: &[f64]) -> Vec<f64> {
    let n = v.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| v[i].total_cmp(&v[j]));
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && v[idx[j]].total_cmp(&v[idx[i]]) == std::cmp::Ordering::Equal {
            j += 1;
        }
        // ranks i..j (0-based) are tied → share their average (1-based mean).
        let avg = ((i + j - 1) as f64) / 2.0 + 1.0;
        for &k in &idx[i..j] {
            ranks[k] = avg;
        }
        i = j;
    }
    ranks
}

/// The scenario-independent pipeline: simulate the IC to snapshots (or reuse
/// retained ones), renderprep every snapshot to frame-data under the requested
/// coloring mode, build the scenario's camera path (static framing or the M6d
/// orbit/tilt rig), then render + grade each frame and (optionally) ffmpeg them
/// into a movie.
#[allow(clippy::too_many_arguments)]
fn run_movie(
    s: &Scenario,
    out: &Path,
    color: ColorModeArg,
    dispersion_palette: DispersionPalette,
    dispersion_reference: SigmaReference,
    reuse_snapshots: bool,
    backend: galaxy_xtask::simulate::Backend,
) -> Result<(), Box<dyn std::error::Error>> {
    let snap_dir = out.join("snapshots");
    let exr_dir = out.join("exr");
    let frame_dir = out.join("frames");
    for d in [&snap_dir, &exr_dir, &frame_dir] {
        std::fs::create_dir_all(d)?;
    }

    // 1. Simulate → snapshots — unless the caller asked to reuse retained ones
    //    (M6e: coloring modes iterate in render time, not sim time).
    if !reuse_snapshots {
        // The gas-gated simulate step (M7c): Barnes-Hut for a gas-free scenario
        // (byte-identical to the pre-M7c pipeline), or GravitySph + CflGuard when
        // the scenario carries gas — with the fixed dt validated against the hydro
        // CFL bound at t=0 before the first snapshot.
        let t_sim = std::time::Instant::now();
        let summary = simulate_snapshots(s, &snap_dir, backend)?;
        println!(
            "simulated {} steps → {} snapshots (t_final = {:.2}) in {:.1} s",
            summary.steps,
            summary.snapshots_emitted,
            summary.final_time,
            t_sim.elapsed().as_secs_f64()
        );
    }

    // 2. Renderprep on the SNAPSHOT cadence: the full prepare (including the O(N²)
    //    kNN density pass) runs only on snapshot states; the Hermite subframes below
    //    lerp these endpoint attributes (M6c decision — density evolves on the
    //    snapshot timescale, so per-subframe kNN would cost minutes for no gain).
    let mut snaps: Vec<PathBuf> = std::fs::read_dir(&snap_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "snap"))
        .collect();
    snaps.sort(); // snapshot_<step:08>.snap → lexicographic == step order
    if reuse_snapshots && snaps.is_empty() {
        return Err(format!(
            "--reuse-snapshots: no .snap files in {} (run the scenario once without it)",
            snap_dir.display()
        )
        .into());
    }
    let states: Vec<State> = snaps
        .iter()
        .map(|p| galaxy_io::read_file(p).map(|(_, st)| st))
        .collect::<Result<Vec<_>, _>>()?;
    if states.is_empty() {
        return Err(format!("no snapshots under {}", snap_dir.display()).into());
    }
    if reuse_snapshots {
        // Brightness/palette weighting and QUICK sizing are derived from the
        // scenario's own particle counts — retained snapshots from a different
        // N (a QUICK/full mix-up) would silently mis-weight every frame.
        let (found, expect) = (states[0].len(), s.state.len());
        if found != expect {
            return Err(format!(
                "--reuse-snapshots: snapshots hold {found} particles but the scenario \
                 builds {expect} — QUICK/full mismatch? (GALAXY_MOVIE_QUICK)"
            )
            .into());
        }
        println!("reusing {} retained snapshots (no re-sim)", states.len());
    }

    // The effective prep config (M6e): the scenario's base look + the requested
    // coloring mode + the star-formation compression proxy, both anchored to THIS
    // run's snapshot 0 (frozen ramp colors; reference densities ρ0).
    let t_prep = std::time::Instant::now();
    let mut prep = effective_prep(
        s,
        color,
        dispersion_palette,
        dispersion_reference,
        &states[0],
    );
    // Star formation grows the collisionless set in place between snapshots. Prep
    // every frame full-N with gas kept at zero brightness (`GasSplats::Hidden`) so
    // the splat set is a fixed length N across the movie and the Hermite subframe
    // interp pairs rows by index — a converting particle's splat then fades in as
    // its gas glow fades out. Non-SF stays routed (gas out of the splat list).
    if s.sf.is_some() {
        prep.gas_splats = galaxy_renderprep::GasSplats::Hidden;
    }
    let frames: Vec<_> = states.iter().map(|st| prepare(st, &prep)).collect();
    println!(
        "prepared {} endpoint frames in {:.1} s",
        frames.len(),
        t_prep.elapsed().as_secs_f64()
    );

    // 2b. Gas voxelization (M7e, plan D8): one density grid per SNAPSHOT
    //     endpoint — `None` for gas-free states, i.e. every pre-M7c scenario,
    //     which keeps this a no-op today. Subframes bind BOTH endpoint grids
    //     and mix in-shader (the M6c endpoint argument; nothing gas-related is
    //     lerped on the CPU). Look values are placeholders until `[look.gas]`
    //     lands in M7f.
    let quick = std::env::var_os("GALAXY_MOVIE_QUICK").is_some();
    let gas_cfg = galaxy_renderprep::GasGridConfig {
        dims: [if quick { 64 } else { 128 }; 3],
        ..Default::default()
    };
    // Temperature colormap (incandescent-nebular-veil): when the scenario asks
    // for it, deposit the internal-energy moment N alongside ρ (one shared
    // h-solve), so the raymarcher can color by ū = N/ρ. Off ⇒ ρ only, moments
    // all `None` (the bit-compat flat-tint path).
    let temp_params = s.gas_look.as_ref().and_then(|gl| gl.temperature);
    let t_gas = std::time::Instant::now();
    let (gas_grids, gas_moments): (
        Vec<Option<galaxy_renderprep::GasGrid>>,
        Vec<Option<galaxy_renderprep::GasGrid>>,
    ) = states
        .iter()
        .map(|st| match temp_params {
            Some(_) => match galaxy_renderprep::deposit_gas_with_temperature(st, &gas_cfg) {
                Some((rho, mom)) => (Some(rho), Some(mom)),
                None => (None, None),
            },
            None => (galaxy_renderprep::deposit_gas(st, &gas_cfg), None),
        })
        .unzip();
    // The volumetric gas look is scenario data ([look.gas], M7f): `Some` iff the
    // scenario is gas-rich, else the neutral default (inert — a gas-free run has no
    // grids for it to touch).
    let gas_look = match &s.gas_look {
        Some(gl) => galaxy_render::GasLook {
            color: gl.color,
            emissivity: gl.emissivity,
            opacity: gl.opacity,
            // The single-scatter option (scattered-starlit-veil): `scattering
            // = 0` (or omitted) maps to `None` — the bit-compat off path.
            scatter: (gl.scattering > 0.0).then_some(galaxy_render::ScatterLook {
                strength: gl.scattering,
                anisotropy: gl.anisotropy,
                shadows: gl.shadows,
                tint: gl.scatter_tint,
                softening: gl.scatter_softening,
            }),
        },
        None => galaxy_render::GasLook::default(),
    };
    if gas_grids.iter().any(Option::is_some) {
        println!(
            "voxelized gas ({}³) for {} snapshots in {:.1} s",
            gas_cfg.dims[0],
            gas_grids.len(),
            t_gas.elapsed().as_secs_f64()
        );
    }

    // 3. The camera path (M6d). Static: one face-on framing over the whole run
    //    (centered on the zero-COM barycenter, sized to a robust percentile radius
    //    so a few escapers don't shrink the galaxies to dots) — bit-exact with the
    //    pre-M6d pipeline. OrbitTilt: eased azimuth/tilt sweep, with the zoom
    //    breathing along the smoothed per-snapshot envelope of the same percentile
    //    radius (3-D, since an orbiting camera has no preferred plane).
    let rcfg = RenderConfig {
        width: s.width,
        height: s.height,
        falloff: FALLOFF,
        // Screen-space splat cap (pinprick-starfield), per-scenario; absent =
        // INFINITY = off, bit-identical to the uncapped M6g render.
        max_splat_px: s.max_splat_px.unwrap_or(f32::INFINITY),
        // Per-light shadow bake strategy (DDA/hierarchical deferral); bit-identical
        // to the brute default, faster on sparse frames.
        shadow_bake: s.shadow_bake,
        ..RenderConfig::default()
    };
    let path = match s.rig {
        Rig::Static => {
            let radius = framing_radius(&frames, s.frame_percentile).max(1e-3);
            println!(
                "framing radius (p{:.0}) = {radius:.2}",
                s.frame_percentile * 100.0
            );
            CameraPath::fixed(Camera::face_on(
                Vec3::splat(-radius),
                Vec3::splat(radius),
                rcfg.aspect(),
            ))
        }
        Rig::OrbitTilt {
            azimuth_deg,
            tilt_deg,
            window,
        } => {
            let raw = per_frame_radii(&frames, s.frame_percentile);
            let envelope: Vec<f32> = smooth_envelope(&raw, window)
                .into_iter()
                .map(|r| r.max(1e-3))
                .collect();
            println!(
                "framing envelope (p{:.0}, ±{window} snapshots) = {:.2}..{:.2}",
                s.frame_percentile * 100.0,
                envelope.iter().copied().fold(f32::INFINITY, f32::min),
                envelope.iter().copied().fold(0.0f32, f32::max),
            );
            CameraPath::orbit_tilt(
                Vec3::ZERO,
                (azimuth_deg.0.to_radians(), azimuth_deg.1.to_radians()),
                (tilt_deg.0.to_radians(), tilt_deg.1.to_radians()),
                envelope,
                DEFAULT_MARGIN,
                rcfg.aspect(),
            )?
        }
        Rig::Dolly {
            direction_deg,
            distance_frac,
            fov_deg,
            near_frac,
        } => {
            // Anchor the scene-scale-free fractions to the FINAL snapshot's
            // framing radius: the dolly targets the end state (the remnant), so
            // "outside the scene" and "inside the remnant" mean that frame.
            let raw = per_frame_radii(&frames, s.frame_percentile);
            let anchor = raw.last().copied().unwrap_or(1.0).max(1e-3);
            println!(
                "dolly anchor radius (p{:.0}, final snapshot) = {anchor:.2}; \
                 eye {:.2} -> {:.2}, near {:.3}",
                s.frame_percentile * 100.0,
                distance_frac.0 * anchor,
                distance_frac.1 * anchor,
                near_frac * anchor,
            );
            CameraPath::dolly(
                Vec3::ZERO,
                direction_deg.0.to_radians(),
                direction_deg.1.to_radians(),
                (distance_frac.0 * anchor, distance_frac.1 * anchor),
                fov_deg.to_radians(),
                near_frac * anchor,
                rcfg.aspect(),
            )?
        }
    };
    let gcfg = GradeConfig {
        // `[look] exposure` (braided-frame-relay): the one whole-frame
        // brightness knob; absent = the pipeline's 1.0, bit-identical.
        exposure: s.exposure.unwrap_or(EXPOSURE),
        tonemap: TONEMAP,
        bloom: Some(BloomConfig {
            strength: BLOOM_STRENGTH,
            levels: DEFAULT_BLOOM_LEVELS,
            radius: DEFAULT_BLOOM_RADIUS,
        }),
        // Baked local tonemap ([look.local_tone]): the same spatial blob-relief the
        // `regrade --local` A/B settled on, now part of the movie grade instead of a
        // separate regrade pass. `None` (any scenario without the section) is
        // bit-identical to the pre-tonemap grade.
        local: s.local_tone,
        ..GradeConfig::default()
    };
    let renderer = Renderer::new()?;

    // The CPU tail of every frame — EXR write, bloom, local tone, 16-bit PNG —
    // runs on a bounded worker pool (`frame_sink`) so it overlaps the GPU render
    // of the next frame and spreads across cores. Measured 2026-09-05 at 120k
    // FULL: ~10 ms of GPU render against ~1.5 s of single-threaded grade per
    // 720p frame, so the old serial loop was 99% CPU tail. Byte-identical output
    // (same function on the same frame; only the thread changes). One core
    // stays with the render thread; the queue bound (2× workers) caps the frames
    // held in memory while the CPU catches up (~15 MB each at 720p).
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .saturating_sub(1)
        .max(1);
    // Per-phase timing of the tail (braided-frame-relay P3): nanoseconds summed
    // over all workers, so the printed figures are worker-seconds — the share of
    // the tail each phase costs, not wall time.
    let tail_exr_ns = Arc::new(AtomicU64::new(0));
    let tail_grade_ns = Arc::new(AtomicU64::new(0));
    let sink = {
        let (exr_dir, frame_dir) = (exr_dir.clone(), frame_dir.clone());
        let (exr_ns, grade_ns) = (Arc::clone(&tail_exr_ns), Arc::clone(&tail_grade_ns));
        FrameSink::new(workers, workers * 2, move |(i, img): (usize, HdrImage)| {
            let exr = exr_dir.join(format!("frame_{i:05}.exr"));
            let png = frame_dir.join(format!("frame_{i:05}.png"));
            let t = std::time::Instant::now();
            write_exr(&exr, &img)?;
            exr_ns.fetch_add(elapsed_ns(t), Ordering::Relaxed);
            // The grade is opaque (alpha dropped), exactly as `grade_file` reads
            // the EXR back; EXR stores f32 losslessly, so this is the same frame.
            let t = std::time::Instant::now();
            let rgb: Vec<[f32; 3]> = img.pixels.iter().map(|p| [p[0], p[1], p[2]]).collect();
            grade_to_png(&rgb, img.width as usize, img.height as usize, &gcfg, &png)?;
            grade_ns.fetch_add(elapsed_ns(t), Ordering::Relaxed);
            Ok(())
        })
    };

    // 4. Hermite temporal upsampling (M6c): `subframes` in-betweens per snapshot
    //    interval, plus the final snapshot itself → (n-1)·subframes + 1 frames.
    //    Star formation rides this same path (natal-ember-forge smooth-interp
    //    follow-up): the `GasSplats::Hidden` prep above keeps every SF frame at a
    //    fixed length N (gas at zero brightness), so the subframe interp pairs
    //    rows by index unchanged and a newly-formed star's splat fades in over the
    //    span as its gas glow fades out of the mixed grid — no snapshot-cadence
    //    special-case.
    let total = galaxy_xtask::movie_frame_count(states.len(), s.subframes);
    let emit = |i: usize,
                frame: &FrameData,
                gas: Option<galaxy_render::GasFrame>|
     -> Result<(), Box<dyn std::error::Error>> {
        // The movie's unit timeline: frame i of `total` (a single-frame movie
        // sits at u = 0, the path start).
        let u = i as f32 / total.saturating_sub(1).max(1) as f32;
        let img = renderer.render_frame_with_gas(frame, gas.as_ref(), &path.camera_at(u), &rcfg)?;
        if i == total / 2 {
            let flux = img.total_flux();
            let peak = img
                .pixels
                .iter()
                .flat_map(|p| &p[..3])
                .fold(0.0f32, |m, &c| m.max(c));
            println!("mid-frame sanity: total_flux {flux:?}, peak pixel {peak:.3}");
        }
        sink.submit((i, img))
            .map_err(|e| -> Box<dyn std::error::Error> { e })?;
        Ok(())
    };
    let t_render = std::time::Instant::now();
    let mut i = 0;
    // Per-frame scatter light counts (tinted-octree-lanterns AB): the octree
    // clusterer's output size K drives the per-sample light loop + shadow bake
    // (both O(K)); the A/B freezes REFINE_TOL against this distribution + the
    // wall-clock below. Empty on the no-scatter path.
    let mut light_counts: Vec<usize> = Vec::new();
    for w in 0..states.len().saturating_sub(1) {
        // The span validates the id/time gates once per snapshot pair (a silent
        // id mismatch would scramble the movie — fail loudly instead). Under star
        // formation the ids still match: conversion is in place, so index and id
        // are preserved across the snapshot boundary.
        let span = HermiteSpan::new(&states[w], &states[w + 1])?;
        for j in 0..s.subframes {
            let u = f64::from(j) / f64::from(s.subframes);
            let fd = subframe(&span, &frames[w], &frames[w + 1], u);
            // Scatter lights are per-frame data clustered from the SAME
            // interpolated splats the frame draws (camera-independent, so
            // prep-time camera decoupling — D9 — is untouched). Zero-brightness
            // gas rows (SF `GasSplats::Hidden` frames) are ignored by the
            // clusterer, so the light set matches the routed star-only frame.
            let lights = match (gas_look.scatter, &gas_grids[w]) {
                (Some(_), Some(_)) => galaxy_render::cluster_lights(&fd),
                _ => Vec::new(),
            };
            if gas_look.scatter.is_some() {
                light_counts.push(lights.len());
            }
            // Gas rides as the two endpoint grids + the subframe mix u.
            let gas = match (&gas_grids[w], &gas_grids[w + 1]) {
                (Some(g0), Some(g1)) => Some(galaxy_render::GasFrame {
                    grid0: g0,
                    grid1: g1,
                    // Temperature colormap: the co-registered moment endpoints
                    // (present iff the scenario asked for it and both endpoints
                    // carry gas), else the flat-tint march.
                    temperature: match (temp_params, &gas_moments[w], &gas_moments[w + 1]) {
                        (Some(t), Some(m0), Some(m1)) => Some(galaxy_render::TempColor {
                            moment0: m0,
                            moment1: m1,
                            cold: t.cold,
                            hot: t.hot,
                            u_lo: t.u_lo,
                            u_hi: t.u_hi,
                        }),
                        _ => None,
                    },
                    mix: u as f32,
                    lights: &lights,
                    look: gas_look,
                }),
                _ => None,
            };
            emit(i, &fd, gas)?;
            i += 1;
        }
    }
    if let Some(last) = frames.last() {
        let lights = match (gas_look.scatter, gas_grids.last()) {
            (Some(_), Some(Some(_))) => galaxy_render::cluster_lights(last),
            _ => Vec::new(),
        };
        if gas_look.scatter.is_some() {
            light_counts.push(lights.len());
        }
        let gas = gas_grids
            .last()
            .and_then(Option::as_ref)
            .map(|g| galaxy_render::GasFrame {
                grid0: g,
                grid1: g,
                // Static last frame: one moment grid, mixed with itself (mix 0).
                temperature: match (temp_params, gas_moments.last().and_then(Option::as_ref)) {
                    (Some(t), Some(m)) => Some(galaxy_render::TempColor {
                        moment0: m,
                        moment1: m,
                        cold: t.cold,
                        hot: t.hot,
                        u_lo: t.u_lo,
                        u_hi: t.u_hi,
                    }),
                    _ => None,
                },
                mix: 0.0,
                lights: &lights,
                look: gas_look,
            });
        emit(i, last, gas)?;
        i += 1;
    }
    let t_render_thread = t_render.elapsed().as_secs_f64();
    // Drain the queue: every submitted frame is on disk (or the first failure
    // surfaces here) before the movie is encoded.
    sink.finish()
        .map_err(|e| -> Box<dyn std::error::Error> { e })?;
    println!(
        "rendered + graded {i} frames → {} in {:.1} s          (render thread {:.1} s; grade tail on {workers} workers)",
        frame_dir.display(),
        t_render.elapsed().as_secs_f64(),
        t_render_thread,
    );
    let secs = |ns: &AtomicU64| ns.load(Ordering::Relaxed) as f64 * 1e-9;
    println!(
        "grade tail: exr {:.1} s, grade+png {:.1} s over {i} frames (worker-seconds, {workers} workers)",
        secs(&tail_exr_ns),
        secs(&tail_grade_ns),
    );
    if !light_counts.is_empty() {
        let mut sorted = light_counts.clone();
        sorted.sort_unstable();
        let n = sorted.len();
        let sum: usize = sorted.iter().sum();
        println!(
            "scatter light clusters (octree K): min {} / median {} / mean {:.1} / max {} over {n} frames",
            sorted[0],
            sorted[n / 2],
            sum as f64 / n as f64,
            sorted[n - 1],
        );
    }

    // 4. ffmpeg → movie (optional; leaves PNGs if ffmpeg is absent).
    encode_movie(&frame_dir, &out.join("movie.mp4"));
    Ok(())
}

/// The effective prep config for one movie run (M6e): the scenario's base look,
/// the `--color` mode mapped onto a concrete `ColorMode`, and the star-formation
/// compression proxy — the last two anchored to this run's own snapshot 0 (frozen
/// initial-radius colors; reference densities ρ0). Everything reuses
/// `(DENSITY_K, s.eps)`, so `prepare`'s shared cache runs ONE O(N²) pass per
/// snapshot however many features are on.
fn effective_prep(
    s: &Scenario,
    color: ColorModeArg,
    palette: DispersionPalette,
    reference: SigmaReference,
    snap0: &State,
) -> PrepConfig {
    let mut prep = s.prep.clone();
    prep.color = match color {
        ColorModeArg::Progenitor => ColorMode::Progenitor,
        ColorModeArg::InitialRadius => ColorMode::Frozen(initial_radius_colors(
            snap0,
            &RadialRamp {
                ramps: s.ramp.clone(),
            },
        )),
        ColorModeArg::Dispersion => {
            let (cold, hot) = match palette {
                DispersionPalette::BlueArms => (BLUE_ARMS_COLD, BLUE_ARMS_HOT),
                DispersionPalette::Blackbody => (BLACKBODY_COLD, BLACKBODY_HOT),
            };
            ColorMode::Dispersion(DispersionColoring {
                k: DENSITY_K,
                softening: s.eps,
                cold,
                hot,
                // Ramp only the luminous disks by σ_v; the dark-matter halo keeps its
                // dim palette color (its large mass would otherwise swamp the frame —
                // the same set the SF proxy treats as luminous).
                luminous: s
                    .sf_progenitors
                    .iter()
                    .filter(|&&p| p < 64)
                    .fold(0u64, |m, &p| m | (1u64 << p)),
                reference,
            })
        }
    };
    // Star-formation proxy, masked to the scenario's luminous progenitors: a 0.0
    // reference density is the gated "no estimate" sentinel, so masked particles
    // keep their base color bit-exactly whatever their compression.
    let mut rho0 = knn_density(&snap0.pos, DENSITY_K, s.eps);
    for (r0, p) in rho0.iter_mut().zip(&snap0.progenitor) {
        if !s.sf_progenitors.contains(&p.0) {
            *r0 = 0.0;
        }
    }
    prep.compression = Some(CompressionHue {
        k: DENSITY_K,
        softening: s.eps,
        rho0,
        young: SF_YOUNG,
        strength: SF_STRENGTH,
    });
    prep
}

/// Invoke ffmpeg to mux the PNG sequence into an H.264 movie. ffmpeg is an external
/// tool, not a build dependency — if it is missing, print the command and leave the
/// frames on disk (they are the durable artifact).
/// Nanoseconds since `t`, saturating (a u64 of ns is ~584 years).
fn elapsed_ns(t: std::time::Instant) -> u64 {
    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn encode_movie(frame_dir: &Path, movie: &Path) {
    let pattern = frame_dir.join("frame_%05d.png");
    let args = [
        "-y",
        "-framerate",
        &FPS.to_string(),
        "-i",
        &pattern.to_string_lossy(),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        &movie.to_string_lossy(),
    ]
    .map(|s| s.to_string());

    match Command::new("ffmpeg").args(&args).status() {
        Ok(s) if s.success() => println!("movie → {}", movie.display()),
        Ok(s) => eprintln!(
            "ffmpeg exited with {s}; PNG frames remain in {}",
            frame_dir.display()
        ),
        Err(_) => {
            eprintln!(
                "ffmpeg not found on PATH — PNG frames are in {}",
                frame_dir.display()
            );
            eprintln!("to encode manually:\n  ffmpeg {}", args.join(" "));
        }
    }
}
