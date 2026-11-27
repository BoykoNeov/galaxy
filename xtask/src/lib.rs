//! `galaxy-xtask`: the pipeline orchestrator (scenario → sim → renderprep → render
//! → grade → ffmpeg). The binary is the glue; this lib holds the pure, testable bits.

pub mod cfl_guard;
pub mod frame_sink;
pub mod isolated_disk;
pub mod simulate;
pub mod spec;

use std::f64::consts::{PI, TAU};
use std::path::PathBuf;

use crate::simulate::Backend;
use galaxy_core::{DVec3, ForceSolver, Species, State};
use galaxy_grade::{BloomConfig, GradeConfig, LocalToneConfig, ToneMap};
use galaxy_renderprep::{FrameData, SigmaReference};
use galaxy_solvers::{BarnesHut, DirectSum};
use glam::Vec3;

// --- Shared physics / look constants (every scenario) --------------------------
// Scenario-independent pipeline constants; the per-scenario knobs live in the
// `scenario.toml` presets (see `spec`). Tuning provenance: DESIGN.md M3.6/M6a–M6e.

/// Gravitational constant of the N-body unit system (G = 1).
pub const G: f64 = 1.0;
/// Barnes-Hut opening angle θ for the movie pipeline's gravity solver.
pub const THETA: f64 = 0.5;
/// Per-particle peak brightness, so dense cores additively saturate.
pub const PEAK_BRIGHTNESS: f32 = 0.3;
/// Toomre's stability coefficient for a COLLISIONLESS (stellar) disk, `Q = σ_R κ
/// / (3.36 G Σ)` — π is the gas value. Mirrors `ic/src/disk.rs`'s private
/// `TOOMRE_FACTOR` so a measured Q is directly comparable to the `toomre_q` a
/// scenario's IC was built with.
pub const TOOMRE_FACTOR: f64 = 3.36;
/// kNN neighbour count for every density-driven feature (M3.6/M6a tuning).
pub const DENSITY_K: usize = 32;
/// Density brightness-boost strength (M6a tuning).
pub const DENSITY_STRENGTH: f32 = 3.0;
/// Size-by-density clamp: smallest splat as a fraction of the base size (M6e).
pub const SIZE_MIN_FRAC: f32 = 0.6;
/// Size-by-density clamp: largest splat as a fraction of the base size (M6e).
pub const SIZE_MAX_FRAC: f32 = 1.6;
/// Hermite in-between frames per snapshot interval (M6c).
pub const SUBFRAMES: u32 = 8;
/// Full-resolution frame size.
pub const FRAME_W: u32 = 1280;
/// Full-resolution frame size.
pub const FRAME_H: u32 = 720;
/// `GALAXY_MOVIE_QUICK=1` preview frame size.
pub const QUICK_W: u32 = 640;
/// `GALAXY_MOVIE_QUICK=1` preview frame size.
pub const QUICK_H: u32 = 360;

/// Default asinh softening knob β for `regrade --tonemap asinh` when `--beta` is not
/// given. A tuning constant, eyeballed against the rendered collision frames (M6a).
pub const DEFAULT_ASINH_BETA: f32 = 0.2;

/// Default bloom mip-pyramid depth for `regrade --bloom S` when `--bloom-levels` is
/// not given: 5 octaves span halo scales from ~2 px up to ~the frame at 720p (M6b).
pub const DEFAULT_BLOOM_LEVELS: u32 = 5;

/// Default per-level Gaussian σ (pixels) for `regrade --bloom S` when
/// `--bloom-radius` is not given (M6b).
pub const DEFAULT_BLOOM_RADIUS: f32 = 2.0;

/// Default surround σ (pixels) for `regrade --local S` when `--local-radius` is
/// not given: a broad low-pass that reads the additive-splat blob as one
/// surround without collapsing to the whole-frame mean. Starting value —
/// settled by the white-blob A/B.
pub const DEFAULT_LOCAL_RADIUS: f32 = 32.0;

/// Default gain floor for `regrade --local S` when `--local-floor` is not given:
/// caps the darkening at 5× (bounds the dark-halo ring). Starting value —
/// settled by the white-blob A/B.
pub const DEFAULT_LOCAL_FLOOR: f32 = 0.2;

/// The factor a scenario's pixel-sized look knobs (`[look] max_splat_px`,
/// `[look.local_tone] radius`) are multiplied by for a frame `height` pixels tall
/// (braided-frame-relay P5): those knobs are written as *pixels at the QUICK
/// 360p reference*, so the same TOML gives the same look at QUICK and FULL.
/// Exactly `1.0` at [`QUICK_H`] (QUICK output is bit-identical to the literal
/// reading) and exactly `2.0` at [`FRAME_H`].
pub fn resolution_scale(height: u32) -> f32 {
    let _ = height;
    todo!("braided-frame-relay P5: height / QUICK_H")
}

/// Which M6e coloring mode a movie invocation asked for (`--color`). This is the
/// CLI-level selector; the scenario maps it onto a concrete `renderprep::ColorMode`
/// (frozen ramp colors need snapshot 0, which only the pipeline has).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum ColorModeArg {
    /// The flat progenitor palette — the pre-M6e look (default).
    #[default]
    Progenitor,
    /// Frozen initial-radius ramp, computed from snapshot 0.
    InitialRadius,
    /// Per-frame velocity-dispersion (σ_v) ramp.
    Dispersion,
}

/// Which σ_v → color endpoints the `--color dispersion` ramp uses
/// (`--dispersion-palette`). Independent of [`SigmaReference`] (the scale
/// population) — one dial picks the hues, the other picks the scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DispersionPalette {
    /// Blue tidal-tail arms (the default): dynamically COLD stars (low σ_v — the
    /// coherent streams and outer disk) read young→blue, HOT stars (the bulge)
    /// read old→red. The REVERSE of the gas blackbody scale, so stars and gas no
    /// longer share one convention. Aesthetic (loosely the age–σ relation).
    #[default]
    BlueArms,
    /// Blackbody direction, matching the temperature-colored gas so stars and gas
    /// share ONE scale: cold → red, hot → blue-white.
    Blackbody,
}

/// Which scenario a movie invocation selected: a checked-in preset by canonical
/// name, or a user-supplied `scenario.toml` path (M6f front-end).
#[derive(Clone, Debug, PartialEq)]
pub enum ScenarioArg {
    /// A named preset from [`spec::PRESETS`] (aliases resolved to canonical).
    Preset(String),
    /// A path to a custom `scenario.toml` (any first positional ending `.toml`).
    Path(PathBuf),
}

/// A parsed movie invocation: scenario selector, optional output dir, coloring
/// mode, and whether to reuse retained snapshots instead of re-simulating.
#[derive(Clone, Debug, PartialEq)]
pub struct MovieArgs {
    /// The selected scenario (preset name or custom toml path).
    pub scenario: ScenarioArg,
    /// Output directory; `None` means the scenario's default temp location.
    pub out_dir: Option<PathBuf>,
    /// The M6e coloring mode (default: progenitor palette).
    pub color: ColorModeArg,
    /// σ_v ramp endpoints for `--color dispersion` (`--dispersion-palette`,
    /// default [`DispersionPalette::BlueArms`]). Ignored by the other color modes.
    pub dispersion_palette: DispersionPalette,
    /// Which population fixes the σ_v scale for `--color dispersion`
    /// (`--dispersion-reference`, default [`SigmaReference::Full`]). Ignored by the
    /// other color modes.
    pub dispersion_reference: SigmaReference,
    /// Skip the simulation and read existing `snapshots/*.snap` under the out dir
    /// (errors downstream if none exist — reuse is an explicit promise).
    pub reuse_snapshots: bool,
    /// Which force backend runs the gas-rich simulate step (`--gpu` ⇒ the GPU-resident
    /// SPH stepper, G6). Ignored for a gas-free scenario (always CPU Barnes-Hut).
    pub backend: Backend,
}

/// Map movie CLI arguments (everything except a leading `regrade`) to a
/// [`MovieArgs`]: `[<preset>|<path/to/scenario.toml>] [out_dir]
/// [--color progenitor|initial-radius|dispersion]
/// [--dispersion-palette blue-arms|blackbody]
/// [--dispersion-reference full|luminous] [--reuse-snapshots]`,
/// where `<preset>` is any [`spec::PRESETS`] name. The two `--dispersion-*` dials
/// are independent and apply only to `--color dispersion`.
///
/// Back-compat rules preserved from the original positional CLI: `nfw` and
/// `disk-nfw` are aliases for `dm` / `cuspy`; a bare first positional that is no
/// scenario name (and not a `.toml` path) is taken as the out dir with the `disk`
/// scenario. Flags may come in any order. Errors (human-readable) on a third
/// positional, unknown flags, unknown color/palette/reference names, or a flag
/// without its value.
pub fn parse_movie_args(args: &[String]) -> Result<MovieArgs, String> {
    let mut positionals: Vec<&str> = Vec::new();
    let mut color = ColorModeArg::default();
    let mut dispersion_palette = DispersionPalette::default();
    let mut dispersion_reference = SigmaReference::default();
    let mut reuse_snapshots = false;
    let mut backend = Backend::default();

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--color" => {
                let name = it
                    .next()
                    .ok_or("--color needs a value: progenitor|initial-radius|dispersion")?;
                color = match name.as_str() {
                    "progenitor" => ColorModeArg::Progenitor,
                    "initial-radius" => ColorModeArg::InitialRadius,
                    "dispersion" => ColorModeArg::Dispersion,
                    other => {
                        return Err(format!(
                            "unknown color mode `{other}` (progenitor|initial-radius|dispersion)"
                        ))
                    }
                };
            }
            "--dispersion-palette" => {
                let name = it
                    .next()
                    .ok_or("--dispersion-palette needs a value: blue-arms|blackbody")?;
                dispersion_palette = match name.as_str() {
                    "blue-arms" => DispersionPalette::BlueArms,
                    "blackbody" => DispersionPalette::Blackbody,
                    other => {
                        return Err(format!(
                            "unknown dispersion palette `{other}` (blue-arms|blackbody)"
                        ))
                    }
                };
            }
            "--dispersion-reference" => {
                let name = it
                    .next()
                    .ok_or("--dispersion-reference needs a value: full|luminous")?;
                dispersion_reference = match name.as_str() {
                    "full" => SigmaReference::Full,
                    "luminous" => SigmaReference::Luminous,
                    other => {
                        return Err(format!(
                            "unknown dispersion reference `{other}` (full|luminous)"
                        ))
                    }
                };
            }
            "--reuse-snapshots" => reuse_snapshots = true,
            "--gpu" => backend = Backend::Gpu,
            flag if flag.starts_with("--") => {
                return Err(format!(
                    "unknown flag `{flag}` (expected --color, --dispersion-palette, \
                     --dispersion-reference, --reuse-snapshots, --gpu)"
                ));
            }
            positional => positionals.push(positional),
        }
    }

    // First positional: a preset name/alias or a scenario.toml path, else the out
    // dir under the original single-scenario CLI (`xtask <out_dir>` defaulted to
    // the disk movie).
    let disk = || ScenarioArg::Preset("disk".to_string());
    let (scenario, out_dir) = match positionals.as_slice() {
        [] => (disk(), None),
        [one] => match resolve_scenario(one) {
            Some(s) => (s, None),
            None => (disk(), Some(*one)),
        },
        [scenario, out] => (
            resolve_scenario(scenario).ok_or_else(|| unknown_scenario(scenario))?,
            Some(*out),
        ),
        more => {
            return Err(format!(
                "at most two positionals [scenario] [out_dir], got {more:?}"
            ))
        }
    };

    Ok(MovieArgs {
        scenario,
        out_dir: out_dir.map(PathBuf::from),
        color,
        dispersion_palette,
        dispersion_reference,
        reuse_snapshots,
        backend,
    })
}

/// Resolve a scenario positional: a `.toml` path is a custom scenario, otherwise
/// an alias-canonicalized name is looked up in the preset registry. `None` means
/// "not a scenario" (the caller decides whether that makes it an out dir or an
/// error).
fn resolve_scenario(raw: &str) -> Option<ScenarioArg> {
    if raw.ends_with(".toml") {
        return Some(ScenarioArg::Path(PathBuf::from(raw)));
    }
    let canonical = match raw {
        "nfw" => "dm",
        "disk-nfw" => "cuspy",
        other => other,
    };
    spec::PRESETS
        .iter()
        .any(|(name, _)| *name == canonical)
        .then(|| ScenarioArg::Preset(canonical.to_string()))
}

fn unknown_scenario(raw: &str) -> String {
    let names: Vec<&str> = spec::PRESETS.iter().map(|(name, _)| *name).collect();
    format!(
        "unknown scenario `{raw}` (presets: {}; or a path to a scenario.toml)",
        names.join("|")
    )
}

/// A parsed `regrade` invocation: which EXR frames to read, where the PNGs go, and
/// the grade to apply.
#[derive(Clone, Debug, PartialEq)]
pub struct RegradeArgs {
    /// Directory holding the retained linear-HDR `.exr` frames.
    pub exr_dir: PathBuf,
    /// Output directory for the graded 16-bit `.png` frames.
    pub png_dir: PathBuf,
    /// The grade (exposure + tone curve) to apply to every frame.
    pub grade: GradeConfig,
}

/// Map `regrade` CLI arguments (everything after the `regrade` selector) to a
/// [`RegradeArgs`]: `<exr_dir> <png_dir> [--exposure E] [--tonemap
/// aces|reinhard|asinh] [--beta B] [--bloom S] [--bloom-levels N]
/// [--bloom-radius R] [--local S] [--local-radius R] [--local-floor F]`. Flags
/// may come in any order. Errors (as a human-readable message) on missing/extra
/// positionals, unknown flags or tonemap names, malformed or non-positive
/// numbers, `--beta` without `asinh`, and `--bloom-*`/`--local-*` sub-knobs
/// without their parent `--bloom`/`--local` (sub-knobs of a feature that is off
/// are a typo worth failing fast on, exactly like β).
pub fn parse_regrade_args(args: &[String]) -> Result<RegradeArgs, String> {
    let mut positionals: Vec<&str> = Vec::new();
    let mut exposure = 1.0f32;
    let mut tonemap_name: Option<&str> = None;
    let mut beta: Option<f32> = None;
    let mut bloom_strength: Option<f32> = None;
    let mut bloom_levels: Option<u32> = None;
    let mut bloom_radius: Option<f32> = None;
    let mut local_strength: Option<f32> = None;
    let mut local_radius: Option<f32> = None;
    let mut local_floor: Option<f32> = None;
    // Levels (galaxy-render controls): neutral until a flag moves them.
    let mut black_point = 0.0f32;
    let mut white_point = 1.0f32;
    let mut gamma = 1.0f32;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--exposure" => exposure = positive_flag_value("--exposure", it.next())?,
            "--beta" => beta = Some(positive_flag_value("--beta", it.next())?),
            // Levels window is any-sign finite (the window/gamma validity is
            // enforced together by GradeConfig::validate below); gamma is > 0.
            "--black-point" => black_point = finite_flag_value("--black-point", it.next())?,
            "--white-point" => white_point = finite_flag_value("--white-point", it.next())?,
            "--gamma" => gamma = positive_flag_value("--gamma", it.next())?,
            "--tonemap" => {
                tonemap_name = Some(
                    it.next()
                        .ok_or("--tonemap needs a value: aces|reinhard|asinh")?,
                )
            }
            "--bloom" => bloom_strength = Some(positive_flag_value("--bloom", it.next())?),
            "--bloom-levels" => {
                bloom_levels = Some(positive_int_flag_value("--bloom-levels", it.next())?)
            }
            "--bloom-radius" => {
                bloom_radius = Some(positive_flag_value("--bloom-radius", it.next())?)
            }
            "--local" => local_strength = Some(positive_flag_value("--local", it.next())?),
            "--local-radius" => {
                local_radius = Some(positive_flag_value("--local-radius", it.next())?)
            }
            // Floor is any-sign finite here; the [0, 1] bound is enforced together
            // with the rest of the local config by GradeConfig::validate below.
            "--local-floor" => local_floor = Some(finite_flag_value("--local-floor", it.next())?),
            flag if flag.starts_with("--") => {
                return Err(format!(
                    "unknown flag `{flag}` (expected --exposure, --tonemap, --beta, \
                     --bloom, --bloom-levels, --bloom-radius, --local, \
                     --local-radius, --local-floor, --black-point, \
                     --white-point, --gamma)"
                ));
            }
            positional => positionals.push(positional),
        }
    }

    let [exr_dir, png_dir] = positionals.as_slice() else {
        return Err(format!(
            "regrade needs exactly two positionals <exr_dir> <png_dir>, got {positionals:?}"
        ));
    };

    let tonemap = match tonemap_name.unwrap_or("aces") {
        "aces" => ToneMap::AcesApprox,
        "reinhard" => ToneMap::Reinhard,
        "asinh" => ToneMap::Asinh {
            beta: beta.take().unwrap_or(DEFAULT_ASINH_BETA),
        },
        other => return Err(format!("unknown tonemap `{other}` (aces|reinhard|asinh)")),
    };
    // A leftover --beta means the tonemap isn't asinh — β does not exist on the
    // other curves, so this is a mis-typed invocation, not a value to ignore.
    if beta.is_some() {
        return Err("--beta only applies to `--tonemap asinh`".to_string());
    }

    let bloom = match bloom_strength {
        Some(strength) => Some(BloomConfig {
            strength,
            levels: bloom_levels.take().unwrap_or(DEFAULT_BLOOM_LEVELS),
            radius: bloom_radius.take().unwrap_or(DEFAULT_BLOOM_RADIUS),
        }),
        None => {
            // Bloom sub-knobs without --bloom: same fail-fast stance as --beta.
            if bloom_levels.is_some() || bloom_radius.is_some() {
                return Err(
                    "--bloom-levels/--bloom-radius only apply together with --bloom".to_string(),
                );
            }
            None
        }
    };

    let local = match local_strength {
        Some(strength) => Some(LocalToneConfig {
            strength,
            radius: local_radius.take().unwrap_or(DEFAULT_LOCAL_RADIUS),
            floor: local_floor.take().unwrap_or(DEFAULT_LOCAL_FLOOR),
        }),
        None => {
            // Local sub-knobs without --local: same fail-fast stance as --beta.
            if local_radius.is_some() || local_floor.is_some() {
                return Err(
                    "--local-radius/--local-floor only apply together with --local".to_string(),
                );
            }
            None
        }
    };

    let grade = GradeConfig {
        exposure,
        tonemap,
        bloom,
        black_point,
        white_point,
        gamma,
        local,
    };
    // Fail fast on a degenerate levels window / gamma (black ≥ white, gamma ≤ 0,
    // non-finite) at parse time rather than deep in grade_file.
    grade.validate().map_err(|e| e.to_string())?;

    Ok(RegradeArgs {
        exr_dir: PathBuf::from(exr_dir),
        png_dir: PathBuf::from(png_dir),
        grade,
    })
}

/// Parse a flag's value as a strictly positive integer, with the flag name in
/// every failure message.
fn positive_int_flag_value(flag: &str, value: Option<&String>) -> Result<u32, String> {
    let raw = value.ok_or_else(|| format!("{flag} needs a value"))?;
    let parsed: u32 = raw
        .parse()
        .map_err(|_| format!("{flag} expects a positive integer, got `{raw}`"))?;
    if parsed == 0 {
        return Err(format!("{flag} must be positive, got `{raw}`"));
    }
    Ok(parsed)
}

/// Parse a flag's value as a strictly positive finite `f32`, with the flag name in
/// every failure message.
fn positive_flag_value(flag: &str, value: Option<&String>) -> Result<f32, String> {
    let raw = value.ok_or_else(|| format!("{flag} needs a value"))?;
    let parsed: f32 = raw
        .parse()
        .map_err(|_| format!("{flag} expects a number, got `{raw}`"))?;
    if !(parsed.is_finite() && parsed > 0.0) {
        return Err(format!("{flag} must be positive, got `{raw}`"));
    }
    Ok(parsed)
}

/// Parse a flag's value as a finite `f32` of any sign — the caller's own
/// validation constrains the range (used for the levels black/white points,
/// whose validity is the paired window `black < white`, not a per-value bound).
fn finite_flag_value(flag: &str, value: Option<&String>) -> Result<f32, String> {
    let raw = value.ok_or_else(|| format!("{flag} needs a value"))?;
    let parsed: f32 = raw
        .parse()
        .map_err(|_| format!("{flag} expects a number, got `{raw}`"))?;
    if !parsed.is_finite() {
        return Err(format!("{flag} must be finite, got `{raw}`"));
    }
    Ok(parsed)
}

/// The union of the axis-aligned bounding boxes of every frame — the scene extent
/// over the *whole* run. The renderer frames one camera from this so the view is
/// **stable across all frames** (per-frame auto-framing would make the galaxies
/// zoom/jitter as the tidal tails grow). Empty frames are ignored; an all-empty
/// input yields `(ZERO, ZERO)`.
pub fn union_bounds(frames: &[FrameData]) -> (Vec3, Vec3) {
    frames
        .iter()
        .filter(|f| !f.is_empty())
        .map(|f| f.bounds())
        .reduce(|(amin, amax), (bmin, bmax)| (amin.min(bmin), amax.max(bmax)))
        .unwrap_or((Vec3::ZERO, Vec3::ZERO))
}

/// The in-plane (x, y) radius enclosing `percentile` of all particles across every
/// frame — a **robust** scene extent for face-on framing. The union AABB is fragile:
/// a handful of far-escaping particles blow it up until the galaxies are dots and
/// off-center. Framing on the origin (the zero-COM barycenter) with a high-percentile
/// radius crops those few escapers while keeping the tidal tails. `percentile` is
/// clamped to `[0, 1]`; returns 0 when there are no particles.
pub fn framing_radius(frames: &[FrameData], percentile: f32) -> f32 {
    let mut radii: Vec<f32> = frames
        .iter()
        .flat_map(|f| f.pos.iter().map(|p| p.truncate().length()))
        .collect();
    if radii.is_empty() {
        return 0.0;
    }
    radii.sort_by(|a, b| a.total_cmp(b));
    let idx = (((radii.len() - 1) as f32) * percentile.clamp(0.0, 1.0)).round() as usize;
    radii[idx]
}

/// Per-frame `percentile` of the **3-D** radius about the origin (the zero-COM
/// barycenter) — the raw framing requirement the M6d envelope smooths, one entry
/// per frame. 3-D rather than in-plane because an orbiting/tilted camera must
/// enclose the scene from *any* view axis, and a sphere of radius `r` projects to
/// `r` in every orthographic view. Same percentile-index convention as
/// [`framing_radius`]; an empty frame contributes `0.0`.
pub fn per_frame_radii(frames: &[FrameData], percentile: f32) -> Vec<f32> {
    frames
        .iter()
        .map(|f| {
            let mut radii: Vec<f32> = f.pos.iter().map(|p| p.length()).collect();
            if radii.is_empty() {
                return 0.0;
            }
            radii.sort_by(|a, b| a.total_cmp(b));
            let idx = (((radii.len() - 1) as f32) * percentile.clamp(0.0, 1.0)).round() as usize;
            radii[idx]
        })
        .collect()
}

/// Movie frame count — the number of PNG frames the render loop emits.
///
/// Every run Hermite-upsamples (M6c): `(n − 1)·subframes + 1` frames from the
/// snapshot pairing. A star-formation run upsamples too (natal-ember-forge
/// smooth-interp follow-up): SF flips a gas particle to collisionless *in place*,
/// which would grow the *species-routed* splat set between snapshots, but the
/// render path preps SF frames as `GasSplats::Hidden` — full-N, gas kept at zero
/// brightness — so the splat set stays a FIXED length N per span and the Hermite
/// subframe interp (`renderprep::subframe`, which pairs endpoint splat rows by
/// index) applies unchanged. `n ≤ 1` emits `n` (a single-frame / empty movie has
/// nothing to upsample).
pub fn movie_frame_count(n_snapshots: usize, subframes: u32) -> usize {
    match n_snapshots {
        0 | 1 => n_snapshots,
        n => (n - 1) * subframes as usize + 1,
    }
}

/// The per-instant power-of-two rung distribution of a set of gas CFL timesteps
/// — the I0 go/no-go measurement (docs/plans/laddered-ember-cadence.md). Each gas
/// particle is binned onto a rung `r = ⌈log2(dt_base / dt_i)⌉` below the coarsest
/// particle's step `dt_base = max_i dt_i`, so its individual step would be
/// `dt_base / 2^r` (≤ its own CFL requirement — the `⌈⌉` rounds toward the finer,
/// more-work side, so it *under*-states the win; the safe direction for a go/no-go).
///
/// [`RungSpread::speedup`] is the **ideal-ceiling** speedup of individual-timestep
/// SPH stepping over the global-adaptive path, which steps *every* gas particle at
/// the finest requirement. It counts particle-updates per base block only — it
/// EXCLUDES the I7 grid-rebuild / neighbour-prediction overhead (that is I6's net
/// number), and it is over GAS particles only (collisionless rows carry no hydro
/// CFL constraint — `dt = +∞`, the coarsest rung — and must not pad `N`).
#[derive(Clone, Debug, PartialEq)]
pub struct RungSpread {
    /// Gas particles binned — the speedup numerator `N` (NOT the whole-sim `N`).
    pub n: usize,
    /// Coarsest per-particle step `dt_base = max_i dt_i` (rung 0's step).
    pub dt_base: f64,
    /// Tightest per-particle step `min_i dt_i` (pins the finest rung `r_max`).
    pub dt_min: f64,
    /// Per-rung occupancy: `counts[r]` particles on rung `r` (step `dt_base/2^r`),
    /// for `r = 0..=r_max` where `r_max = counts.len() - 1`.
    pub counts: Vec<usize>,
    /// Ideal-ceiling speedup `N·2^r_max / Σ_i 2^r_i` (= `N / Σ_i 2^(r_i − r_max)`),
    /// individual vs global-adaptive. Excludes I7 overhead — an upper bound.
    pub speedup: f64,
}

impl RungSpread {
    /// The finest occupied rung `r_max` (steps `2^r_max` times per base block).
    pub fn r_max(&self) -> usize {
        self.counts.len().saturating_sub(1)
    }

    /// Fraction of gas particles on the finest rung — the minority that pins the
    /// global bound. A large fraction ⇒ most of the box needs the tiny step ⇒ a
    /// small win (the plan's "shocked region is a big fraction" stop case).
    pub fn finest_fraction(&self) -> f64 {
        match self.counts.last() {
            Some(&c) if self.n > 0 => c as f64 / self.n as f64,
            _ => 0.0,
        }
    }

    /// The raw per-instant spatial dynamic range `dt_base / dt_min` — the spread
    /// the rung scheme discretizes (the quantity individual timesteps exploit;
    /// distinct from A5's *temporal* 34× already banked by global adaptive).
    pub fn dynamic_range(&self) -> f64 {
        if self.dt_min > 0.0 {
            self.dt_base / self.dt_min
        } else {
            f64::INFINITY
        }
    }

    /// Ideal-ceiling speedup if the fine tail were resolved only down to rung `cap`
    /// — particles needing finer are clamped there (a real scheme needs the I5
    /// limiter to do this safely), and the global baseline steps everyone at `2^cap`.
    /// A **sensitivity diagnostic**, not a second verdict: it exposes how much of the
    /// win rides on the deepest (often smallest, least-resolved) rungs. `cap ≥ r_max`
    /// reproduces [`speedup`](Self::speedup); `cap = 0` gives 1× (no subdivision).
    pub fn speedup_at_cap(&self, cap: usize) -> f64 {
        let work: f64 = self
            .counts
            .iter()
            .enumerate()
            .map(|(r, &c)| c as f64 * (r.min(cap) as f64 - cap as f64).exp2())
            .sum();
        self.n as f64 / work
    }
}

/// Bin a slice of per-particle gas CFL timesteps into power-of-two rungs and
/// compute the ideal-ceiling individual-timestep speedup (see [`RungSpread`]).
/// Non-finite / non-positive entries are dropped (defensive — the caller passes
/// finite gas `dt`s). Returns `None` if nothing finite-positive remains.
pub fn rung_spread(dt: &[f64]) -> Option<RungSpread> {
    let finite: Vec<f64> = dt
        .iter()
        .copied()
        .filter(|d| d.is_finite() && *d > 0.0)
        .collect();
    if finite.is_empty() {
        return None;
    }
    let dt_base = finite.iter().copied().fold(f64::MIN_POSITIVE, f64::max);
    let dt_min = finite.iter().copied().fold(f64::INFINITY, f64::min);

    // r_i = ⌈log2(dt_base / dt_i)⌉, clamped ≥ 0 (dt_i ≤ dt_base ⇒ ratio ≥ 1 ⇒ r ≥ 0;
    // the clamp only guards fp noise at the coarsest particle where the ratio is 1).
    let rungs: Vec<usize> = finite
        .iter()
        .map(|&d| (dt_base / d).log2().ceil().max(0.0) as usize)
        .collect();
    let r_max = rungs.iter().copied().max().unwrap_or(0);

    let mut counts = vec![0usize; r_max + 1];
    for &r in &rungs {
        counts[r] += 1;
    }

    // speedup = N / Σ_i 2^(r_i − r_max): the finest rung contributes 1 per particle,
    // each coarser rung half as much. Formed this way (exponent ≤ 0) it needs no
    // large 2^r_max intermediate, so it cannot overflow for any r_max.
    let work: f64 = rungs
        .iter()
        .map(|&r| (r as f64 - r_max as f64).exp2())
        .sum();
    let speedup = finite.len() as f64 / work;

    Some(RungSpread {
        n: finite.len(),
        dt_base,
        dt_min,
        counts,
        speedup,
    })
}

// --- I0b: the GRAVITATIONAL rung-spread (precondition for `hydro+gravity`) ------
// docs/plans/laddered-ember-cadence.md, milestone I0b. I0/rung-spread measured the
// *gas CFL* rung spread (`h_i/v_sig,i`) — lever (a), the hydro-only win. Lever (b)
// — subcycling the gravity WALK on a stale tree — reduces the O(N·logN) walk to its
// active subset, and its payoff rests on a DIFFERENT distribution: the *star
// gravitational-rung* spread `dt_i = η·√(ε/|a_i|)`. That number is unmeasured; this
// is the tool that measures it, so the ~2.24× `hydro+gravity` claim rests on data,
// not a borrowed hydro factor. Like I0, it lives in the xtask (a go/no-go
// measurement), leaving the shipped force path textually untouched.

/// One particle's GRAVITATIONAL timestep datum (I0b): its stable step
/// `dt = η·√(ε/|a|)` (the standard Plummer-softened gravitational criterion), the
/// acceleration magnitude `|a|` that sets it, and its species.
///
/// Two facts about this `dt` govern how the histogram reads (both flagged by the
/// advisor):
/// - **η and the ε *prefactor* cancel in the rung ratios** — `dt_base/dt_i =
///   √(|a_i|/|a_min|)`, so the rung binning and speedup are invariant to `η` and to
///   the ε in `√(ε/·)`. `η` is purely cosmetic (scales every printed `dt` equally).
///   ε is NOT cosmetic where it enters `|a|` itself (BarnesHut softening), so it is a
///   real knob on the *force*, just not on the *spread*.
/// - **`dt ∝ |a|^(−½)` compresses the spread**: a given acceleration dynamic range
///   yields only ~half as many log₂ rungs as the same range in a `dt ∝ 1/v` (hydro)
///   criterion. So the gravitational spread tends to be NARROWER than hydro's — a
///   modest drop-finest here is the expected "stars bunch fine" regime, not a bug.
#[derive(Clone, Copy, Debug)]
pub struct GravDt {
    /// The gravitational stable step `η·√(ε/|a|)` (`+∞` when `|a| == 0`).
    pub dt: f64,
    /// Acceleration magnitude `|a_i|` (the quantity that actually sets the rung).
    pub a_mag: f64,
    /// Species — the star (`Collisionless`) subset carries the lever-(b) verdict;
    /// gas walks on its hydro rung under `hydro+gravity`, not on this one.
    pub kind: Species,
}

/// The pure gravitational-timestep map: `dt = η·√(ε/|a|)`, with `|a| == 0 ⇒ +∞`
/// (a particle feeling no net force needs no gravitational step — the coarsest,
/// best-case rung, NOT a non-participant; contrast the hydro `+∞` = collisionless).
pub fn grav_timestep(a_mag: f64, eps: f64, eta: f64) -> f64 {
    if a_mag > 0.0 {
        eta * (eps / a_mag).sqrt()
    } else {
        f64::INFINITY
    }
}

/// Per-particle gravitational timestep over EVERY particle in `state` (stars + gas),
/// in particle-index order, one [`GravDt`] each. The acceleration field is the
/// pipeline's own Barnes-Hut force (`G` = [`G`], softening `eps`, opening angle
/// `theta` — pass the pipeline [`THETA`] so the rungs match what the real sim would
/// assign), so this measures the rungs the actual `hydro+gravity` walk would use.
///
/// Returns one entry per particle (never drops any) so the caller can slice by
/// species and assert nothing is lost — the `+∞` here is a coarse-rung particle, not
/// an excluded one (the inverted semantics vs [`RungSpread`]/hydro). Non-hydro to the
/// core: this is gravity, which acts on all mass.
pub fn per_particle_grav_dt(state: &State, eps: f64, eta: f64, theta: f64) -> Vec<GravDt> {
    let mut acc = vec![DVec3::ZERO; state.len()];
    BarnesHut::new(G, eps, theta).accelerations(state, &mut acc);
    acc.iter()
        .zip(&state.kind)
        .map(|(a, &kind)| {
            let a_mag = a.length();
            GravDt {
                dt: grav_timestep(a_mag, eps, eta),
                a_mag,
                kind,
            }
        })
        .collect()
}

/// The θ cross-check (I0b's nearest analogue to rung-spread's runtime self-check
/// against the shipped scalar bound — there is no shipped gravitational bound, so
/// this validates the Barnes-Hut acceleration field the rungs are built from). Max
/// over particles of the relative difference `|a_BH − a_exact| / |a_exact|` between
/// the θ-approximated tree walk and the exact O(N²) Plummer direct sum at the SAME
/// softening. A small value confirms the θ=0.5 rungs are not tree-approximation
/// artefacts; it doubles as the tail's θ-sensitivity (cheap at ~7500 particles).
pub fn accel_max_rel_vs_direct(state: &State, eps: f64, theta: f64) -> f64 {
    let n = state.len();
    let mut a_bh = vec![DVec3::ZERO; n];
    let mut a_exact = vec![DVec3::ZERO; n];
    BarnesHut::new(G, eps, theta).accelerations(state, &mut a_bh);
    DirectSum::new(G, eps).accelerations(state, &mut a_exact);
    a_bh.iter()
        .zip(&a_exact)
        .map(|(bh, ex)| (*bh - *ex).length() / ex.length().max(f64::MIN_POSITIVE))
        .fold(0.0_f64, f64::max)
}

/// The per-force-block cost split that turns a measured rung factor into a
/// whole-sim speedup (the Amdahl reprojection). Costs in ms/block, measured
/// 2026-07-09 on the shipped-seed gasrich pericenter (`laddered-ember-cadence.md`,
/// "AMDAHL SPLIT"). They are structural (set by N, gas fraction, tree depth) but the
/// build:walk ratio specifically is clustering-sensitive — read the reprojection
/// with a ± and re-measure at a tighter pericenter if the scope call proceeds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmdahlBlock {
    /// Gravity tree build (Barnes-Hut, O(N)) — the fixed floor NO lever can cut.
    pub build_ms: f64,
    /// Gravity walk (O(active·logN)) — reducible ONLY by lever (b) (stale-tree
    /// subcycle); this is the term I0b's star factor multiplies.
    pub walk_ms: f64,
    /// Density + hydro on the gas subset — reducible by lever (a) (the core rung
    /// win), factor = the gas hydro drop-finest ([`W_HYDRO_DROP_FINEST`]).
    pub hydro_ms: f64,
    /// Per-particle `dt` (CFL) — reducible by lever (a): free with hydro-only rungs
    /// (a rung IS the per-particle dt), fuses with the active-subset hydro solve.
    pub cfl_ms: f64,
}

/// The 2026-07-09 measured gasrich-pericenter block split (`build:walk = 0.68`).
pub const AMDAHL_GASRICH_PERICENTER: AmdahlBlock = AmdahlBlock {
    build_ms: 120.0,
    walk_ms: 176.0,
    hydro_ms: 347.0,
    cfl_ms: 134.0,
};

/// The robust lever-(a) hydro factor: the seed-sweep DROP-FINEST median (~2.9×), the
/// conservative gas-CFL rung speedup (I0 RESULT). Paired here with I0b's measured
/// star drop-finest so both Amdahl terms use the same robust (drop-the-finest-rung)
/// convention rather than the fragile full-tail ceiling.
pub const W_HYDRO_DROP_FINEST: f64 = 2.9;

impl AmdahlBlock {
    /// Total block cost with no rungs — the Amdahl denominator's `1×` baseline.
    pub fn total_ms(&self) -> f64 {
        self.build_ms + self.walk_ms + self.hydro_ms + self.cfl_ms
    }

    /// Whole-sim speedup of **`hydro-only`** rungs (lever a): gravity build+walk stay
    /// fixed (all-N walk, once per base block), the hydro+CFL terms reduce by
    /// `w_hydro`. With `w_hydro = W_HYDRO_DROP_FINEST` this reproduces the plan's
    /// ~1.68×.
    pub fn hydro_only_speedup(&self, w_hydro: f64) -> f64 {
        self.total_ms() / (self.build_ms + self.walk_ms + (self.hydro_ms + self.cfl_ms) / w_hydro)
    }

    /// Whole-sim speedup of **`hydro+gravity`** rungs (levers a+b): the O(N) build
    /// stays fixed, the walk reduces by `w_grav` (I0b's measured star drop-finest),
    /// the hydro+CFL terms by `w_hydro`. With `w_hydro = w_grav = W_HYDRO_DROP_FINEST`
    /// this reproduces the plan's ~2.24× (the borrowed-2.9× estimate I0b replaces).
    ///
    /// Conservative: it charges the WHOLE walk at the star factor, but under
    /// `hydro+gravity` the ~⅓ gas share of the walk actually rides the (typically
    /// larger) hydro factor, so the true speedup is ≥ this when `w_grav < w_hydro`.
    pub fn hydro_plus_gravity_speedup(&self, w_hydro: f64, w_grav: f64) -> f64 {
        self.total_ms()
            / (self.build_ms + self.walk_ms / w_grav + (self.hydro_ms + self.cfl_ms) / w_hydro)
    }
}

// --- S0: spiral-arm strength (the isolated-disk go/no-go) ----------------------
// docs/plans/unfurling-argent-arms.md, milestone S0. Whether a massive, cool,
// isolated disk grows spiral arms — and whether they SURVIVE the numerical heating
// of a live halo — is the precondition for the whole plan, and it fails silently
// (a smooth disk renders fine and reds no gate). These are the measurements that
// turn "do I see arms?" into a number. Like `rung-spread` (I0) and
// `grav-rung-spread` (I0b), this lives in the xtask and leaves the shipped force
// path textually untouched.

/// The mass-weighted Fourier decomposition of a set of azimuthal positions:
/// `C_m = Σ_j m_j e^{i m φ_j} / Σ_j m_j`, returned as `(amplitude, phase)`.
///
/// - **amplitude** `|C_m|` ∈ [0, 1] is the fractional power in the `m`-fold
///   pattern: `0` for a perfectly axisymmetric ring, `1` for `m` equal point
///   masses at equal spacing (a pure `m`-fold pattern). `m = 0` is `1` by
///   construction (total mass over total mass).
/// - **phase** `arg(C_m) / m` ∈ [0, 2π/m) is the azimuth of the pattern's density
///   maximum, folded into one period. It is what separates a coherent rotating
///   pattern from uncorrelated noise across snapshots, and what a pattern speed
///   would later be differenced from. `m = 0` has no phase; it returns `0`.
///
/// The mass weighting is not decoration: SF converts gas to stars in place, so an
/// arm-correlated newborn population has a different mass per particle than the
/// primordial disk, and a count-weighted amplitude would misreport it.
///
/// # The shot-noise floor
///
/// This is the one number that makes the amplitude interpretable. `N` particles at
/// *random* phases give `E|Σ e^{imφ}|² = N`, so a perfectly axisymmetric disk still
/// measures `|C_m| ≈ 1/√N` — see [`shot_noise_floor`]. An amplitude is a detection
/// only relative to that floor, never on its own.
///
/// Panics if `pos` and `mass` differ in length. An empty input returns `(0, 0)`.
pub fn fourier_mode(pos: &[DVec3], mass: &[f64], m: u32) -> (f64, f64) {
    assert_eq!(
        pos.len(),
        mass.len(),
        "fourier_mode: {} positions vs {} masses",
        pos.len(),
        mass.len()
    );
    let total: f64 = mass.iter().sum();
    if total <= 0.0 {
        return (0.0, 0.0);
    }
    let (mut re, mut im) = (0.0_f64, 0.0_f64);
    for (p, &w) in pos.iter().zip(mass) {
        // Azimuth in the disk plane; z is projected out (the disk is the z = 0
        // plane by construction — see `arm_profile`).
        let arg = m as f64 * p.y.atan2(p.x);
        re += w * arg.cos();
        im += w * arg.sin();
    }
    let amplitude = re.hypot(im) / total;
    if m == 0 {
        // C_0 = Σm/Σm = 1, and a monopole has no orientation.
        return (amplitude, 0.0);
    }
    let period = TAU / m as f64;
    (amplitude, (im.atan2(re) / m as f64).rem_euclid(period))
}

/// The amplitude a perfectly axisymmetric disk of `n` equal-mass particles still
/// measures, `1/√n` (`0` for `n == 0`) — the floor every [`fourier_mode`]
/// amplitude must be read against.
///
/// This is the reason S0 is a measurement and not a render: at 1000 particles in a
/// radial bin the floor is 0.032, so a "detection" of `A_2 = 0.03` is exactly
/// nothing. The reported amplitude is the vector sum of the true pattern and this
/// noise, so it is biased UP near the floor — treat amplitudes within ~2× of the
/// floor as non-detections, not as weak arms.
pub fn shot_noise_floor(n: usize) -> f64 {
    if n == 0 {
        0.0
    } else {
        1.0 / (n as f64).sqrt()
    }
}

/// The signed difference `b − a` between two `m`-fold pattern phases, folded into
/// `[−π/m, +π/m)` — the smallest rotation carrying `a` onto `b`. (Exactly a half
/// period is the one ambiguous input; it resolves to the negative endpoint, so
/// antisymmetry holds everywhere except there.)
///
/// Phases from [`fourier_mode`] live in `[0, 2π/m)`, so a raw subtraction is
/// meaningless across the wrap: at `m = 2`, `0.05 − 3.10` reads as `−3.05` when
/// the true motion is `+0.09`. Every phase comparison in S0 goes through here,
/// and that is not a convenience — it is the correctness of the two claims the
/// morphology verdict rests on:
///
/// - **Radial winding** (bar vs spiral). Bin-to-bin Δφ: a bar's is ~0 at every
///   radius, a trailing spiral's is consistently one sign. Reading the folded
///   values by eye instead lets the same profile be called either way depending
///   on which wraps the reader silently allows — which is exactly the trap this
///   function exists to close.
/// - **Temporal coherence** (pattern vs noise). Δφ at FIXED radius between
///   consecutive snapshots: a real pattern rotates, so this is smooth and
///   same-signed; uncorrelated noise re-randomizes it every snapshot. This is the
///   discriminator that separates "a pattern" from "structure above the floor."
pub fn phase_delta(a: f64, b: f64, m: u32) -> f64 {
    let period = TAU / m.max(1) as f64;
    let half = 0.5 * period;
    // rem_euclid lands in [0, period); shifting in by a half period and back out
    // re-centres that window on zero, yielding the smallest representative.
    (b - a + half).rem_euclid(period) - half
}

/// One radial bin's spiral + kinematic diagnostics (S0). The spiral verdict reads
/// `amplitude` against `noise_floor`; the dispersions explain a null result rather
/// than merely recording it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmBin {
    /// Inner edge of the cylindrical-radius bin.
    pub r_lo: f64,
    /// Outer edge of the cylindrical-radius bin.
    pub r_hi: f64,
    /// Particles falling in this bin.
    pub count: usize,
    /// Total mass in this bin.
    pub mass: f64,
    /// `|C_m|` — the `m`-fold pattern amplitude ([`fourier_mode`]).
    pub amplitude: f64,
    /// `arg(C_m)/m` — the pattern's azimuth, folded into `[0, 2π/m)`. A phase that
    /// WINDS with radius is a spiral; a phase near-constant in radius is a bar.
    /// This is the discriminator the plan's bar-dominance risk turns on.
    pub phase: f64,
    /// `1/√count` — the axisymmetric floor for THIS bin ([`shot_noise_floor`]).
    pub noise_floor: f64,
    /// Surface density `Σ = mass / (π(r_hi² − r_lo²))` — the annulus is a flat
    /// projection onto the disk plane, so this is the true Σ the Toomre criterion
    /// wants, not a volume density.
    pub surface_density: f64,
    /// Radial (cylindrical R̂) velocity dispersion σ_R — the heating readout. Arms
    /// that grow and then vanish while this climbs are being erased by numerical
    /// heating; arms that never grow while it stays flat mean a too-stable disk
    /// (a dial-fixable outcome, not a precondition failure).
    pub sigma_r: f64,
    /// Vertical velocity dispersion σ_z. In the report because `ExponentialDisk`'s
    /// sech² layer is GEOMETRIC with `v_z = 0` and is documented to phase-mix
    /// thinner: a collapsing layer makes the disk more unstable and would flatter
    /// the S0 verdict for the wrong reason.
    pub sigma_z: f64,
    /// Mean azimuthal streaming ⟨v_φ⟩ — the measured rotation curve, from which
    /// [`toomre_q_profile`] derives the epicyclic frequency κ.
    pub v_phi: f64,
}

/// Bin the selected particles by cylindrical radius `R = √(x²+y²)` into `bins`
/// equal-width bins over `[0, r_max]` and compute each bin's [`ArmBin`] for mode
/// `m`. Particles with `R > r_max` are dropped (the report says how many).
///
/// `select` picks the population by index — S0 wants the DISK stars alone: halo
/// particles are a hot, thick, axisymmetric background that dilutes the amplitude
/// toward zero, and gas is a separate component with its own structure. Bins with
/// no particles come back zeroed (`count = 0`), never `NaN`.
///
/// The disk plane is the z = 0 plane by construction — every IC here spins the
/// disk along +Z (`ic/src/disk.rs`) and an isolated galaxy has no encounter to
/// tilt it, so no inertia-tensor fit is needed. That assumption is the reason this
/// is an isolated-disk tool and not a general one.
pub fn arm_profile(state: &State, select: &[bool], m: u32, bins: usize, r_max: f64) -> Vec<ArmBin> {
    assert_eq!(
        select.len(),
        state.len(),
        "arm_profile: selection mask is {} long, state is {}",
        select.len(),
        state.len()
    );
    assert!(bins > 0, "arm_profile needs at least one bin");
    assert!(r_max > 0.0, "arm_profile needs a positive r_max");

    let width = r_max / bins as f64;
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); bins];
    for (i, &keep) in select.iter().enumerate() {
        if !keep {
            continue;
        }
        let p = state.pos[i];
        let r = p.x.hypot(p.y);
        if r > r_max {
            continue; // dropped, never clamped into the outermost bin
        }
        // `r == r_max` lands one past the last bin by the division; clamp only
        // that boundary case.
        members[((r / width) as usize).min(bins - 1)].push(i);
    }

    members
        .into_iter()
        .enumerate()
        .map(|(k, idx)| {
            let (r_lo, r_hi) = (k as f64 * width, (k + 1) as f64 * width);
            let mut bin = ArmBin {
                r_lo,
                r_hi,
                count: idx.len(),
                mass: 0.0,
                amplitude: 0.0,
                phase: 0.0,
                noise_floor: shot_noise_floor(idx.len()),
                surface_density: 0.0,
                sigma_r: 0.0,
                sigma_z: 0.0,
                v_phi: 0.0,
            };
            if idx.is_empty() {
                bin.noise_floor = 0.0;
                return bin;
            }

            let pos: Vec<DVec3> = idx.iter().map(|&i| state.pos[i]).collect();
            let mass: Vec<f64> = idx.iter().map(|&i| state.mass[i]).collect();
            let total: f64 = mass.iter().sum();
            bin.mass = total;
            (bin.amplitude, bin.phase) = fourier_mode(&pos, &mass, m);
            // FLAT annulus area — this is a surface density in the disk plane,
            // which is what the Toomre criterion is defined against.
            bin.surface_density = total / (PI * (r_hi * r_hi - r_lo * r_lo));
            if total <= 0.0 {
                return bin;
            }

            // Cylindrical decomposition about each particle's own azimuth: a
            // Cartesian spread would mix the (large) streaming velocity into the
            // (small) radial dispersion and read as spurious heating.
            let cyl: Vec<(f64, f64, f64)> = idx
                .iter()
                .map(|&i| {
                    let (p, v) = (state.pos[i], state.vel[i]);
                    let phi = p.y.atan2(p.x);
                    let (c, s) = (phi.cos(), phi.sin());
                    (v.x * c + v.y * s, -v.x * s + v.y * c, v.z)
                })
                .collect();
            // Mass-weighted moments throughout, matching `fourier_mode`: star
            // formation converts gas in place, so a population can carry more
            // than one particle mass and a plain mean would misweight it.
            let mean = |f: &dyn Fn(&(f64, f64, f64)) -> f64| -> f64 {
                cyl.iter().zip(&mass).map(|(c, &w)| w * f(c)).sum::<f64>() / total
            };
            let dispersion = |f: &dyn Fn(&(f64, f64, f64)) -> f64| -> f64 {
                let mu = mean(f);
                cyl.iter()
                    .zip(&mass)
                    .map(|(c, &w)| w * (f(c) - mu).powi(2))
                    .sum::<f64>()
                    .max(0.0)
                    .sqrt()
                    / total.sqrt()
            };
            bin.v_phi = mean(&|c: &(f64, f64, f64)| c.1);
            bin.sigma_r = dispersion(&|c: &(f64, f64, f64)| c.0);
            bin.sigma_z = dispersion(&|c: &(f64, f64, f64)| c.2);
            bin
        })
        .collect()
}

/// Toomre's stability parameter per bin, `Q = σ_R κ / (3.36 G Σ)` — the single
/// quantity that says "the disk heated out of the amplifying regime."
///
/// κ is the epicyclic frequency, `κ² = 4Ω²(1 + (R/2Ω)·dΩ/dR)` with `Ω = ⟨v_φ⟩/R`
/// taken from the MEASURED rotation curve in `bins` and `dΩ/dR` by central
/// difference across neighbouring bin centres. That derivative is the noisy term:
/// read Q as a trend across the disk body and across time, not as a per-bin
/// precision value. Bins where κ² ≤ 0, Σ = 0, or a neighbour is empty yield `NaN`
/// — an honest gap, not a silently-clamped number.
///
/// The 3.36 is the collisionless (stellar) coefficient, matching
/// `ic/src/disk.rs`'s `TOOMRE_FACTOR`, so a measured Q at t = 0 is directly
/// comparable to the `with_toomre_q` value the IC was built with — which is
/// itself a check on this estimator.
pub fn toomre_q_profile(bins: &[ArmBin], g: f64) -> Vec<f64> {
    let centre = |b: &ArmBin| 0.5 * (b.r_lo + b.r_hi);
    let omega = |b: &ArmBin| {
        let r = centre(b);
        if r > 0.0 {
            b.v_phi / r
        } else {
            f64::NAN
        }
    };
    (0..bins.len())
        .map(|k| {
            // The two edges have no central difference, and an empty bin has
            // neither a Σ of its own nor a usable Ω for its neighbours' slope.
            if k == 0 || k + 1 == bins.len() {
                return f64::NAN;
            }
            let (lo, b, hi) = (&bins[k - 1], &bins[k], &bins[k + 1]);
            if lo.count == 0 || b.count == 0 || hi.count == 0 || b.surface_density <= 0.0 {
                return f64::NAN;
            }
            let dr = centre(hi) - centre(lo);
            if dr <= 0.0 {
                return f64::NAN;
            }
            let om = omega(b);
            let d_om = (omega(hi) - omega(lo)) / dr;
            // κ² = 4Ω² + 2ΩR·dΩ/dR — the form WITHOUT a 1/Ω, so a non-rotating
            // bin falls out as κ² ≤ 0 (⇒ NaN) instead of dividing by zero.
            let kappa_sq = 4.0 * om * om + 2.0 * om * centre(b) * d_om;
            // NaN-safe: a NaN κ² (from a NaN Ω) must stay NaN, not slip through.
            if kappa_sq.is_nan() || kappa_sq <= 0.0 {
                return f64::NAN;
            }
            b.sigma_r * kappa_sq.sqrt() / (TOOMRE_FACTOR * g * b.surface_density)
        })
        .collect()
}

// --- S2: scaling the isolated disk (unfurling-argent-arms) ---------------------
// docs/plans/unfurling-argent-arms.md, milestone S2. S0 established that 120k runs
// 6 rotations in 28 min on CPU Barnes-Hut; S2 asks the four questions that turn
// that one data point into a production configuration: where the CPU tops out, what
// the GPU path costs at this N (gas-free — a DIFFERENT comparison from G6's SPH
// crossover), what ε should be once N moves, and what the run costs in bytes.
//
// Like `rung-spread` (I0), `grav-rung-spread` (I0b) and `arm-strength` (S0), the
// measurement leaves the shipped force path textually untouched: the pure arithmetic
// lives here, the wall-clock reporting in the `disk-scaling` CLI.

/// Bytes one particle occupies in the v4 snapshot column set: `pos` 3×f64 + `vel`
/// 3×f64 + `mass` f32 + `id` u64 + `progenitor` u16 + `kind` u8 + `u` f64 +
/// `formation_time` f64 = 24 + 24 + 4 + 8 + 2 + 1 + 8 + 8.
///
/// This is the I/O budget's whole slope — the header is a fixed ~89 bytes, so at any
/// interesting N the file size *is* this number times N. Gated against a real
/// `galaxy_io` stream rather than re-derived by hand, so a column added to the format
/// reds the test instead of silently under-reporting the disk cost of a run.
pub const SNAPSHOT_BYTES_PER_PARTICLE: u64 = 79;

/// Exact on-disk size of one `.snap` file holding `n` particles, including the
/// versioned header (whose two length-prefixed strings make it configuration- rather
/// than constant-sized). Mirrors the v4 layout documented in `galaxy_io::snapshot`.
pub fn snapshot_file_bytes(n: usize, units: &str, code_version: &str) -> u64 {
    // magic (8) + version (4) + time/step/scale_factor/softening/n_particles/
    // rng_seed/config_hash (7 × 8) + two length-prefixed strings (4 + len each).
    let header = 8 + 4 + 7 * 8 + (4 + units.len() as u64) + (4 + code_version.len() as u64);
    header + n as u64 * SNAPSHOT_BYTES_PER_PARTICLE
}

/// The halo/disk particle split of a scaling rung, as `(n_halo, n_disk)`. S0's
/// ladder held a fixed **2:1 halo:disk** ratio at every rung (6k = 4k + 2k, 15k =
/// 10k + 5k, 60k = 40k + 20k, 120k = 80k + 40k), and the `spiral` preset ships that
/// same split — so a rung is expressible as one total-N number, and the S0 ladder is
/// reproducible from it. The disk takes `n/3` (rounded down); the halo takes the
/// remainder, so the total is preserved exactly for any `n`.
pub fn rung_split(n_total: usize) -> (usize, usize) {
    let disk = n_total / 3;
    (n_total - disk, disk)
}

/// Gravitational softening at particle count `n`, scaled from a reference rung so the
/// **mean interparticle spacing** stays a constant number of softening lengths:
/// `ε ∝ n^(−1/3)` (spacing ∝ (V/n)^(1/3) at fixed volume).
///
/// This is the rule behind the plan's "softening must come down with N or the extra
/// particles buy nothing": ε is the force resolution, and holding it fixed while N
/// rises spends particles on sampling a potential that is already smoothed at the
/// old scale. `n` is the TOTAL count — with [`rung_split`]'s fixed 2:1 ratio, scaling
/// on total and on disk-only N are the same function.
///
/// It is a scaling rule, not a verdict: it says how far ε *should* move, and the
/// arm-amplitude measurement says whether the move bought anything. Note it also
/// reopens S0's timestep calibration — the converged 400 steps/rotation was measured
/// AT ε = 0.02, and a smaller ε admits larger `|a|`.
pub fn eps_for_n(eps_ref: f64, n_ref: usize, n: usize) -> f64 {
    if n == 0 || n_ref == 0 {
        return f64::NAN;
    }
    // cbrt of the ratio, not `powf(-1/3)`: exact at the anchor (ratio 1) and at
    // perfect cubes, which is what the fixed-point and 8× gates assert.
    eps_ref / (n as f64 / n_ref as f64).cbrt()
}

/// One rung of the timing ladder: a particle count and the measured wall-clock of a
/// single force+integrate step at that count.
///
/// Per-step (not whole-run) is the unit that makes rungs comparable — S0's rungs ran
/// different step counts, and a full 6-rotation run per rung would cost hours to
/// measure something a warmed-up 20-step burst answers in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepCost {
    /// Total particle count of the rung.
    pub n: usize,
    /// Measured wall-clock of one step, in seconds.
    pub per_step_secs: f64,
}

impl StepCost {
    /// Per-step cost normalized by particle count, in nanoseconds. The number that
    /// exposes the algorithmic regime: flat across rungs ⇒ linear scaling, climbing
    /// ⇒ the `log N` term (or a memory wall) is biting.
    pub fn ns_per_particle_step(&self) -> f64 {
        if self.n == 0 {
            return f64::NAN;
        }
        self.per_step_secs * 1e9 / self.n as f64
    }

    /// Projected wall-clock of an `n_steps` run at this rung, in seconds. The
    /// producibility number — S0's 2400 steps is the shipped `spiral` cadence.
    pub fn run_secs(&self, n_steps: u64) -> f64 {
        self.per_step_secs * n_steps as f64
    }
}

/// The empirical cost exponent `p` in `t ∝ n^p` between two rungs:
/// `log(t_b/t_a) / log(n_b/n_a)`.
///
/// Read against the theory: Barnes-Hut is `O(N log N)`, which over a 2× rung step
/// looks like `p ≈ 1.06–1.1` — so `p ≈ 1` is "as designed", `p ≈ 2` means something
/// has fallen back to all-pairs, and `p > 2` means the machine (cache/RAM), not the
/// algorithm, is setting the cost. Returns `NaN` when the two rungs share a particle
/// count (no baseline to difference against).
pub fn scaling_exponent(a: StepCost, b: StepCost) -> f64 {
    if a.n == b.n || a.n == 0 || b.n == 0 {
        return f64::NAN;
    }
    (b.per_step_secs / a.per_step_secs).ln() / (b.n as f64 / a.n as f64).ln()
}

/// Max over particles of the relative difference between two acceleration fields,
/// `|a_i − b_i| / |b_i|`, with `b` the reference (denominator). The GPU-vs-CPU
/// analogue of [`accel_max_rel_vs_direct`], which pins BH against the exact direct
/// sum — same convention, so the two numbers are directly comparable and the f32 GPU
/// error can be read against the θ tree error it has to be judged next to.
///
/// Panics if the fields differ in length (a mismatched pair is a caller bug, not a
/// number to report). An empty pair is `0.0` — no particle disagrees.
pub fn accel_max_rel(a: &[DVec3], b: &[DVec3]) -> f64 {
    assert_eq!(
        a.len(),
        b.len(),
        "accel_max_rel: {} vs {} accelerations",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b)
        .map(|(x, r)| (*x - *r).length() / r.length().max(f64::MIN_POSITIVE))
        .fold(0.0_f64, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_at(points: &[[f32; 3]]) -> FrameData {
        let pos: Vec<Vec3> = points.iter().map(|&[x, y, z]| Vec3::new(x, y, z)).collect();
        let n = pos.len();
        FrameData {
            pos,
            color: vec![[1.0; 3]; n],
            size: vec![1.0; n],
            brightness: vec![1.0; n],
        }
    }

    /// Pixel knobs are written at the QUICK 360p reference: the scale is the
    /// frame height over 360, EXACTLY (no rounding) at the heights we ship, so
    /// QUICK multiplies by 1.0 (bit-identical) and FULL 720p by 2.0.
    #[test]
    fn resolution_scale_is_height_over_quick_height() {
        assert_eq!(resolution_scale(QUICK_H).to_bits(), 1.0f32.to_bits());
        assert_eq!(resolution_scale(FRAME_H).to_bits(), 2.0f32.to_bits());
        assert_eq!(resolution_scale(1080).to_bits(), 3.0f32.to_bits());
        assert_eq!(resolution_scale(180), 0.5);
    }

    #[test]
    fn union_covers_every_frame() {
        let a = frame_at(&[[-2.0, 0.0, 0.0], [1.0, 1.0, 1.0]]);
        let b = frame_at(&[[0.0, -3.0, 0.0], [3.0, 0.0, 2.0]]);
        let (min, max) = union_bounds(&[a, b]);
        assert_eq!(min, Vec3::new(-2.0, -3.0, 0.0));
        assert_eq!(max, Vec3::new(3.0, 1.0, 2.0));
    }

    #[test]
    fn union_ignores_empty_frames() {
        let empty = FrameData::default();
        let a = frame_at(&[[1.0, 2.0, 3.0]]);
        let (min, max) = union_bounds(&[empty, a]);
        assert_eq!(min, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(max, Vec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn union_of_nothing_is_zero() {
        assert_eq!(union_bounds(&[]), (Vec3::ZERO, Vec3::ZERO));
    }

    #[test]
    fn framing_radius_is_the_in_plane_percentile() {
        // In-plane radii 1,2,3,4 (z ignored); one far escaper at 100.
        let f = frame_at(&[
            [1.0, 0.0, 9.0],
            [0.0, 2.0, -9.0],
            [3.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [100.0, 0.0, 0.0],
        ]);
        // 100th percentile = the escaper; a high-but-not-max percentile ignores it.
        assert!((framing_radius(std::slice::from_ref(&f), 1.0) - 100.0).abs() < 1e-4);
        assert!((framing_radius(std::slice::from_ref(&f), 0.5) - 3.0).abs() < 1e-4);
    }

    #[test]
    fn framing_radius_of_nothing_is_zero() {
        assert_eq!(framing_radius(&[], 0.98), 0.0);
    }

    // --- movie frame count / render cadence (S6, natal-ember-forge) ------------

    /// Every run Hermite-upsamples: `(n − 1)·subframes + 1` frames. A
    /// star-formation run is no exception now (natal-ember-forge smooth-interp
    /// follow-up): `GasSplats::Hidden` keeps the splat set at a fixed length N
    /// across snapshots, so the subframe interp applies and SF upsamples like any
    /// other run — it no longer forces snapshot cadence.
    #[test]
    fn frame_count_hermite_upsamples() {
        assert_eq!(movie_frame_count(61, 8), 60 * 8 + 1);
        assert_eq!(movie_frame_count(2, 8), 9);
    }

    /// A single-frame / empty movie has nothing to upsample.
    #[test]
    fn frame_count_degenerate_is_the_snapshot_count() {
        assert_eq!(movie_frame_count(0, 8), 0);
        assert_eq!(movie_frame_count(1, 8), 1);
    }

    // --- per-frame 3-D framing radii (M6d) -------------------------------------

    #[test]
    fn per_frame_radii_takes_the_3d_percentile_of_each_frame() {
        // Frame a: 3-D radii {1, 5, 2} — the [0,3,4] point has in-plane radius 3
        // but 3-D radius 5, so percentile 1.0 → 5 pins the THREE-dimensional
        // metric. Frame b: a single pure-z point (in-plane radius 0) → 10.
        let a = frame_at(&[[1.0, 0.0, 0.0], [0.0, 3.0, 4.0], [0.0, 0.0, 2.0]]);
        let b = frame_at(&[[0.0, 0.0, 10.0]]);
        let r = per_frame_radii(&[a.clone(), b], 1.0);
        assert_eq!(r.len(), 2);
        assert!((r[0] - 5.0).abs() < 1e-5, "{:?}", r);
        assert!((r[1] - 10.0).abs() < 1e-5, "{:?}", r);
        // Median convention matches framing_radius: sorted {1,2,5}, idx round(1.0) → 2.
        let m = per_frame_radii(std::slice::from_ref(&a), 0.5);
        assert!((m[0] - 2.0).abs() < 1e-5, "{:?}", m);
    }

    #[test]
    fn per_frame_radii_of_empty_frames_are_zero() {
        let r = per_frame_radii(&[FrameData::default(), frame_at(&[[3.0, 0.0, 0.0]])], 0.9);
        assert_eq!(r, vec![0.0, 3.0]);
        assert!(per_frame_radii(&[], 0.9).is_empty());
    }

    // --- rung spread / ideal-ceiling speedup (I0 go/no-go) ---------------------

    #[test]
    fn rung_spread_of_a_uniform_field_is_one_rung_no_win() {
        // Every particle needs the same dt ⇒ one rung, speedup exactly 1 (nothing
        // to gain — the global step already fits everyone).
        let s = rung_spread(&[0.01; 5]).unwrap();
        assert_eq!(s.n, 5);
        assert_eq!(s.counts, vec![5]);
        assert_eq!(s.r_max(), 0);
        assert_eq!(s.finest_fraction(), 1.0);
        assert!((s.speedup - 1.0).abs() < 1e-12, "{}", s.speedup);
        assert!((s.dynamic_range() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rung_spread_half_coarse_half_16x_finer_hits_the_hand_derived_ceiling() {
        // Half at dt_base, half needing 1/16 of it → rungs 0 and 4. Work per base
        // block = (n/2)·1 + (n/2)·16 = (n/2)·17 fine-steps vs the global N·16, so
        // speedup = 16N / ((N/2)·17) = 32/17 ≈ 1.882. Hand-derived, not self-checked.
        let mut dt = vec![1.0; 4];
        dt.extend([1.0 / 16.0; 4]);
        let s = rung_spread(&dt).unwrap();
        assert_eq!(s.n, 8);
        assert_eq!(s.counts, vec![4, 0, 0, 0, 4]);
        assert_eq!(s.r_max(), 4);
        assert!((s.finest_fraction() - 0.5).abs() < 1e-12);
        assert!((s.dynamic_range() - 16.0).abs() < 1e-9);
        assert!((s.speedup - 32.0 / 17.0).abs() < 1e-12, "{}", s.speedup);
    }

    #[test]
    fn rung_binning_rounds_toward_the_finer_rung() {
        // A 10× spread is not a power of two: ⌈log2 10⌉ = 4 (step dt_base/16 ≤
        // dt_i), NOT 3 — the conservative side that under-states the win.
        let s = rung_spread(&[1.0, 0.1]).unwrap();
        assert_eq!(s.counts.len(), 5); // rungs 0..=4
        assert_eq!(s.counts[0], 1);
        assert_eq!(s.counts[4], 1);
    }

    #[test]
    fn speedup_at_cap_brackets_the_full_tail() {
        // Same half/half field: capping at r_max reproduces the full speedup; capping
        // at rung 0 forbids all subdivision (1×); intermediate caps trade win for
        // stability, monotone in the cap.
        let mut dt = vec![1.0; 4];
        dt.extend([1.0 / 16.0; 4]);
        let s = rung_spread(&dt).unwrap();
        assert!((s.speedup_at_cap(s.r_max()) - s.speedup).abs() < 1e-12);
        assert!((s.speedup_at_cap(0) - 1.0).abs() < 1e-12);
        // cap 3: fine half clamped to rung 3 → work (4·2^-3 + 4·1) = 4.5 → 8/4.5.
        assert!(
            (s.speedup_at_cap(3) - 8.0 / 4.5).abs() < 1e-12,
            "{}",
            s.speedup_at_cap(3)
        );
        // Monotone non-decreasing in the cap (more resolved tail ⇒ ≥ win).
        assert!(s.speedup_at_cap(2) <= s.speedup_at_cap(3) + 1e-12);
        assert!(s.speedup_at_cap(3) <= s.speedup_at_cap(4) + 1e-12);
    }

    #[test]
    fn rung_spread_drops_infinite_and_empty_inputs() {
        // Collisionless +∞ rows must not survive to pad N (the verdict-flipping trap).
        let s = rung_spread(&[f64::INFINITY, 0.02, f64::INFINITY]).unwrap();
        assert_eq!(s.n, 1);
        assert_eq!(s.counts, vec![1]);
        assert!(rung_spread(&[]).is_none());
        assert!(rung_spread(&[f64::INFINITY, -1.0, 0.0]).is_none());
    }

    // --- I0b: gravitational rung spread (go/no-go precondition for hydro+gravity) --

    use galaxy_core::{DVec3, Species, State};

    #[test]
    fn grav_timestep_is_the_softened_criterion_and_infinite_at_zero_accel() {
        // dt = η·√(ε/|a|); a force-free particle (|a| = 0) sits on the coarsest rung
        // (dt = +∞ — the BEST case, not an exclusion; inverted vs the hydro +∞).
        let dt = grav_timestep(0.25, 0.5, 0.7);
        assert!((dt - 0.7 * (0.5f64 / 0.25).sqrt()).abs() < 1e-15, "{dt}");
        assert_eq!(grav_timestep(0.0, 0.5, 0.7), f64::INFINITY);
    }

    #[test]
    fn per_particle_grav_dt_matches_the_two_body_hand_derivation() {
        // Two equal unit masses at separation d along x. Each feels the other's
        // softened pull |a| = G·m·d / (d² + ε²)^{3/2} (G = 1), so
        // dt = η·√(ε/|a|). Hand-derived, independent of the function's own output —
        // and it exercises the full BarnesHut-wiring + dt-map end to end. (Barnes-Hut
        // on two bodies is exact for any θ: the sibling is a single-particle leaf.)
        let d = 2.0;
        let m = 1.0;
        let eps = 0.5;
        let eta = 0.7;
        let state = State::from_phase_space(
            vec![DVec3::ZERO, DVec3::new(d, 0.0, 0.0)],
            vec![DVec3::ZERO; 2],
            vec![m; 2],
        );
        let a_expected = G * m * d / (d * d + eps * eps).powf(1.5);
        let dt_expected = eta * (eps / a_expected).sqrt();

        let g = per_particle_grav_dt(&state, eps, eta, 0.5);
        assert_eq!(g.len(), 2, "one datum per particle, never dropped");
        for gd in &g {
            assert!((gd.a_mag - a_expected).abs() < 1e-12, "|a| {}", gd.a_mag);
            assert!((gd.dt - dt_expected).abs() < 1e-12, "dt {}", gd.dt);
            assert_eq!(gd.kind, Species::Collisionless);
        }
    }

    #[test]
    fn per_particle_grav_dt_preserves_species_and_returns_every_particle() {
        // The star subset (Collisionless) carries the lever-(b) verdict, so the
        // per-particle data must keep species and length so the caller can slice —
        // and a lone particle feels no force (|a| = 0 ⇒ dt = +∞), kept not dropped.
        let mut state = State::from_phase_space(
            vec![DVec3::new(3.0, 0.0, 0.0), DVec3::new(-3.0, 0.0, 0.0)],
            vec![DVec3::ZERO; 2],
            vec![1.0; 2],
        );
        state.kind = vec![Species::Collisionless, Species::Gas];
        let g = per_particle_grav_dt(&state, 0.05, 1.0, 0.5);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].kind, Species::Collisionless);
        assert_eq!(g[1].kind, Species::Gas);

        // A single isolated particle: no force, coarsest rung, still returned.
        let solo = State::from_phase_space(vec![DVec3::ZERO], vec![DVec3::ZERO], vec![1.0]);
        let gs = per_particle_grav_dt(&solo, 0.05, 1.0, 0.5);
        assert_eq!(gs.len(), 1);
        assert_eq!(gs[0].a_mag, 0.0);
        assert_eq!(gs[0].dt, f64::INFINITY);
    }

    #[test]
    fn accel_cross_check_is_near_zero_for_a_well_separated_pair() {
        // θ can't approximate a two-body pair (each sees the other as a single leaf),
        // so the BH field equals the exact direct sum to roundoff — the self-check's
        // clean-field baseline.
        let state = State::from_phase_space(
            vec![DVec3::ZERO, DVec3::new(4.0, 0.0, 0.0)],
            vec![DVec3::ZERO; 2],
            vec![1.0; 2],
        );
        assert!(accel_max_rel_vs_direct(&state, 0.05, 0.5) < 1e-12);
    }

    #[test]
    fn amdahl_reprojects_the_plan_speedups() {
        let b = AMDAHL_GASRICH_PERICENTER;
        assert_eq!(b.total_ms(), 777.0);

        // hydro-only (lever a) at the robust drop-finest hydro factor → the plan's 1.68×.
        let hydro_only = b.hydro_only_speedup(W_HYDRO_DROP_FINEST);
        assert!((hydro_only - 1.68).abs() < 0.01, "hydro-only {hydro_only}");

        // hydro+gravity (levers a+b) with the plan's BORROWED 2.9× walk factor → 2.24×.
        let both = b.hydro_plus_gravity_speedup(W_HYDRO_DROP_FINEST, W_HYDRO_DROP_FINEST);
        assert!((both - 2.24).abs() < 0.01, "hydro+gravity {both}");
    }

    #[test]
    fn amdahl_gravity_subcycling_is_monotone_and_bracketed() {
        let b = AMDAHL_GASRICH_PERICENTER;
        let w_h = W_HYDRO_DROP_FINEST;
        // w_grav = 1 (walk not reduced) ≡ hydro-only exactly (lever b contributes nothing).
        assert!((b.hydro_plus_gravity_speedup(w_h, 1.0) - b.hydro_only_speedup(w_h)).abs() < 1e-12);
        // Strictly increasing in the walk factor: more star subcycling ⇒ more speedup.
        assert!(b.hydro_plus_gravity_speedup(w_h, 2.0) > b.hydro_plus_gravity_speedup(w_h, 1.5));
        // Upper bracket: a perfectly-subcycled walk (w_grav → ∞) removes the whole
        // walk term — the ceiling lever (b) can approach but never exceed.
        let ceil = b.total_ms() / (b.build_ms + (b.hydro_ms + b.cfl_ms) / w_h);
        assert!(b.hydro_plus_gravity_speedup(w_h, 1e12) <= ceil + 1e-9);
        assert!(b.hydro_plus_gravity_speedup(w_h, 1e12) > ceil - 1e-3);
    }

    // --- regrade arg parsing (M6a) -------------------------------------------

    use galaxy_grade::{LocalToneConfig, ToneMap};

    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn regrade_defaults_to_unit_exposure_aces() {
        let r = parse_regrade_args(&args(&["in_exr", "out_png"])).unwrap();
        assert_eq!(r.exr_dir, PathBuf::from("in_exr"));
        assert_eq!(r.png_dir, PathBuf::from("out_png"));
        assert_eq!(
            r.grade,
            GradeConfig {
                exposure: 1.0,
                tonemap: ToneMap::AcesApprox,
                bloom: None,
                ..GradeConfig::default()
            }
        );
    }

    #[test]
    fn regrade_parses_levels_flags() {
        // Photoshop-style levels for contrast (galaxy-render controls): the
        // black/white window + midtone gamma reach GradeConfig from the CLI.
        let r = parse_regrade_args(&args(&[
            "e",
            "p",
            "--black-point",
            "0.05",
            "--white-point",
            "0.9",
            "--gamma",
            "1.4",
        ]))
        .unwrap();
        assert_eq!(r.grade.black_point, 0.05);
        assert_eq!(r.grade.white_point, 0.9);
        assert_eq!(r.grade.gamma, 1.4);
    }

    #[test]
    fn regrade_levels_default_to_neutral() {
        // Omitted levels flags leave the neutral (0, 1, 1) grade — the shipped
        // regrade stays bit-identical.
        let r = parse_regrade_args(&args(&["e", "p"])).unwrap();
        assert_eq!(r.grade.black_point, 0.0);
        assert_eq!(r.grade.white_point, 1.0);
        assert_eq!(r.grade.gamma, 1.0);
    }

    #[test]
    fn regrade_rejects_invalid_levels() {
        for bad in [
            // Inverted window (black ≥ white).
            &["e", "p", "--black-point", "0.8", "--white-point", "0.2"][..],
            // Non-positive gamma.
            &["e", "p", "--gamma", "0"][..],
            &["e", "p", "--gamma", "-1"][..],
            // Non-finite level.
            &["e", "p", "--black-point", "nan"][..],
        ] {
            assert!(
                parse_regrade_args(&args(bad)).is_err(),
                "should reject invalid levels: {bad:?}"
            );
        }
    }

    #[test]
    fn regrade_parses_full_asinh_invocation() {
        let r = parse_regrade_args(&args(&[
            "e",
            "p",
            "--exposure",
            "2.5",
            "--tonemap",
            "asinh",
            "--beta",
            "0.05",
        ]))
        .unwrap();
        assert_eq!(
            r.grade,
            GradeConfig {
                exposure: 2.5,
                tonemap: ToneMap::Asinh { beta: 0.05 },
                bloom: None,
                ..GradeConfig::default()
            }
        );
    }

    #[test]
    fn regrade_flags_are_order_independent() {
        // --beta before --tonemap must still land on the asinh curve.
        let a =
            parse_regrade_args(&args(&["e", "p", "--beta", "0.05", "--tonemap", "asinh"])).unwrap();
        let b =
            parse_regrade_args(&args(&["e", "p", "--tonemap", "asinh", "--beta", "0.05"])).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn regrade_selects_reinhard_by_name() {
        let r = parse_regrade_args(&args(&["e", "p", "--tonemap", "reinhard"])).unwrap();
        assert_eq!(r.grade.tonemap, ToneMap::Reinhard);
    }

    #[test]
    fn regrade_asinh_without_beta_uses_the_documented_default() {
        let r = parse_regrade_args(&args(&["e", "p", "--tonemap", "asinh"])).unwrap();
        assert_eq!(
            r.grade.tonemap,
            ToneMap::Asinh {
                beta: DEFAULT_ASINH_BETA
            }
        );
        const { assert!(DEFAULT_ASINH_BETA > 0.0) };
    }

    // --- regrade bloom flags (M6b) --------------------------------------------

    use galaxy_grade::BloomConfig;

    #[test]
    fn regrade_parses_full_bloom_invocation() {
        let r = parse_regrade_args(&args(&[
            "e",
            "p",
            "--bloom",
            "0.4",
            "--bloom-levels",
            "3",
            "--bloom-radius",
            "1.5",
        ]))
        .unwrap();
        assert_eq!(
            r.grade.bloom,
            Some(BloomConfig {
                strength: 0.4,
                levels: 3,
                radius: 1.5,
            })
        );
        // Bloom composes with the tone-curve flags untouched.
        assert_eq!(r.grade.exposure, 1.0);
        assert_eq!(r.grade.tonemap, ToneMap::AcesApprox);
    }

    #[test]
    fn regrade_bloom_defaults_levels_and_radius() {
        let r = parse_regrade_args(&args(&["e", "p", "--bloom", "0.4"])).unwrap();
        assert_eq!(
            r.grade.bloom,
            Some(BloomConfig {
                strength: 0.4,
                levels: DEFAULT_BLOOM_LEVELS,
                radius: DEFAULT_BLOOM_RADIUS,
            })
        );
        const { assert!(DEFAULT_BLOOM_LEVELS > 0) };
        const { assert!(DEFAULT_BLOOM_RADIUS > 0.0) };
    }

    #[test]
    fn regrade_bloom_flags_are_order_independent() {
        // Sub-flags before --bloom must still land on the same config.
        let a = parse_regrade_args(&args(&[
            "e",
            "p",
            "--bloom-radius",
            "1.5",
            "--bloom",
            "0.4",
        ]))
        .unwrap();
        let b = parse_regrade_args(&args(&[
            "e",
            "p",
            "--bloom",
            "0.4",
            "--bloom-radius",
            "1.5",
        ]))
        .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn regrade_rejects_bad_bloom_invocations() {
        for (bad, why) in [
            (&["e", "p", "--bloom"][..], "flag missing its value"),
            (&["e", "p", "--bloom", "abc"][..], "non-numeric strength"),
            (
                &["e", "p", "--bloom", "0"][..],
                "non-positive strength (omit the flag for off)",
            ),
            (&["e", "p", "--bloom", "-0.5"][..], "negative strength"),
            (
                &["e", "p", "--bloom-levels", "3"][..],
                "levels without --bloom",
            ),
            (
                &["e", "p", "--bloom-radius", "2"][..],
                "radius without --bloom",
            ),
            (
                &["e", "p", "--bloom", "0.4", "--bloom-levels", "0"][..],
                "zero levels",
            ),
            (
                &["e", "p", "--bloom", "0.4", "--bloom-levels", "2.5"][..],
                "non-integer levels",
            ),
            (
                &["e", "p", "--bloom", "0.4", "--bloom-radius", "-1"][..],
                "non-positive radius",
            ),
        ] {
            assert!(
                parse_regrade_args(&args(bad)).is_err(),
                "should reject: {why} ({bad:?})"
            );
        }
    }

    // --- regrade local-tonemap flags (white-blob lever) -----------------------

    #[test]
    fn regrade_parses_full_local_invocation() {
        let r = parse_regrade_args(&args(&[
            "e",
            "p",
            "--local",
            "2.0",
            "--local-radius",
            "24",
            "--local-floor",
            "0.15",
        ]))
        .unwrap();
        assert_eq!(
            r.grade.local,
            Some(LocalToneConfig {
                strength: 2.0,
                radius: 24.0,
                floor: 0.15,
            })
        );
    }

    #[test]
    fn regrade_local_defaults_radius_and_floor() {
        let r = parse_regrade_args(&args(&["e", "p", "--local", "2.0"])).unwrap();
        assert_eq!(
            r.grade.local,
            Some(LocalToneConfig {
                strength: 2.0,
                radius: DEFAULT_LOCAL_RADIUS,
                floor: DEFAULT_LOCAL_FLOOR,
            })
        );
    }

    #[test]
    fn regrade_local_defaults_to_none() {
        // No --local ⇒ local stays off, and the regrade is bit-identical.
        let r = parse_regrade_args(&args(&["e", "p"])).unwrap();
        assert_eq!(r.grade.local, None);
    }

    #[test]
    fn regrade_local_flags_are_order_independent() {
        // Sub-flags before --local must still land on the same config.
        let a = parse_regrade_args(&args(&[
            "e",
            "p",
            "--local-floor",
            "0.1",
            "--local-radius",
            "16",
            "--local",
            "3.0",
        ]))
        .unwrap();
        let b = parse_regrade_args(&args(&[
            "e",
            "p",
            "--local",
            "3.0",
            "--local-radius",
            "16",
            "--local-floor",
            "0.1",
        ]))
        .unwrap();
        assert_eq!(a.grade.local, b.grade.local);
        assert_eq!(
            a.grade.local,
            Some(LocalToneConfig {
                strength: 3.0,
                radius: 16.0,
                floor: 0.1,
            })
        );
    }

    #[test]
    fn regrade_rejects_bad_local_invocations() {
        for (bad, why) in [
            (&["e", "p", "--local"][..], "flag missing its value"),
            (&["e", "p", "--local", "abc"][..], "non-numeric strength"),
            (
                &["e", "p", "--local", "0"][..],
                "zero strength (a no-op typo)",
            ),
            (&["e", "p", "--local", "-1"][..], "negative strength"),
            (
                &["e", "p", "--local-radius", "16"][..],
                "radius without --local",
            ),
            (
                &["e", "p", "--local-floor", "0.2"][..],
                "floor without --local",
            ),
            (
                &["e", "p", "--local", "2.0", "--local-floor", "1.5"][..],
                "floor above 1",
            ),
            (
                &["e", "p", "--local", "2.0", "--local-floor", "-0.1"][..],
                "floor below 0",
            ),
            (
                &["e", "p", "--local", "2.0", "--local-radius", "0"][..],
                "non-positive radius",
            ),
        ] {
            assert!(
                parse_regrade_args(&args(bad)).is_err(),
                "should reject: {why} ({bad:?})"
            );
        }
    }

    // --- movie arg parsing (M6e) -----------------------------------------------

    fn preset_arg(name: &str) -> ScenarioArg {
        ScenarioArg::Preset(name.to_string())
    }

    #[test]
    fn movie_defaults_to_disk_progenitor_fresh_sim() {
        let m = parse_movie_args(&args(&[])).unwrap();
        assert_eq!(
            m,
            MovieArgs {
                scenario: preset_arg("disk"),
                out_dir: None,
                color: ColorModeArg::Progenitor,
                dispersion_palette: DispersionPalette::BlueArms,
                dispersion_reference: SigmaReference::Full,
                reuse_snapshots: false,
                backend: Backend::Cpu,
            }
        );
    }

    #[test]
    fn movie_scenario_names_and_aliases_canonicalize() {
        for (raw, canonical) in [
            ("disk", "disk"),
            ("dm", "dm"),
            ("nfw", "dm"),
            ("cuspy", "cuspy"),
            ("disk-nfw", "cuspy"),
        ] {
            let m = parse_movie_args(&args(&[raw])).unwrap();
            assert_eq!(m.scenario, preset_arg(canonical), "{raw}");
            assert_eq!(m.out_dir, None);
        }
    }

    // --- scenario.toml front-end + zoo selectors (M6f) --------------------------

    #[test]
    fn movie_accepts_every_checked_in_preset_name() {
        // The CLI selector set IS the preset registry — a new preset toml must be
        // reachable without touching the parser.
        for (name, _) in spec::PRESETS {
            let m = parse_movie_args(&args(&[name])).unwrap();
            assert_eq!(m.scenario, preset_arg(name), "{name}");
            assert_eq!(m.out_dir, None);
        }
    }

    #[test]
    fn movie_first_positional_toml_path_is_a_custom_scenario() {
        let m = parse_movie_args(&args(&["zoo/mine.toml"])).unwrap();
        assert_eq!(
            m.scenario,
            ScenarioArg::Path(PathBuf::from("zoo/mine.toml"))
        );
        assert_eq!(m.out_dir, None);
    }

    #[test]
    fn movie_toml_path_composes_with_out_dir_and_flags() {
        let m = parse_movie_args(&args(&[
            "zoo/mine.toml",
            "out",
            "--color",
            "initial-radius",
            "--reuse-snapshots",
        ]))
        .unwrap();
        assert_eq!(
            m.scenario,
            ScenarioArg::Path(PathBuf::from("zoo/mine.toml"))
        );
        assert_eq!(m.out_dir, Some(PathBuf::from("out")));
        assert_eq!(m.color, ColorModeArg::InitialRadius);
        assert!(m.reuse_snapshots);
    }

    #[test]
    fn movie_second_positional_is_the_out_dir() {
        let m = parse_movie_args(&args(&["cuspy", "some/out"])).unwrap();
        assert_eq!(m.scenario, preset_arg("cuspy"));
        assert_eq!(m.out_dir, Some(PathBuf::from("some/out")));
    }

    #[test]
    fn movie_bare_first_positional_is_out_dir_with_disk_scenario() {
        // The original single-scenario CLI: `xtask <out_dir>` — must keep working
        // (a non-preset, non-`.toml` positional is an out dir).
        let m = parse_movie_args(&args(&["renders/mine"])).unwrap();
        assert_eq!(m.scenario, preset_arg("disk"));
        assert_eq!(m.out_dir, Some(PathBuf::from("renders/mine")));
    }

    #[test]
    fn movie_parses_color_modes() {
        for (name, mode) in [
            ("progenitor", ColorModeArg::Progenitor),
            ("initial-radius", ColorModeArg::InitialRadius),
            ("dispersion", ColorModeArg::Dispersion),
        ] {
            let m = parse_movie_args(&args(&["cuspy", "--color", name])).unwrap();
            assert_eq!(m.color, mode, "{name}");
        }
    }

    #[test]
    fn movie_parses_dispersion_dials() {
        // Both dials are independent and default to the "keep them" look (blue
        // tidal arms + full-population σ_ref); each is overridable on its own.
        let def = parse_movie_args(&args(&["cuspy", "--color", "dispersion"])).unwrap();
        assert_eq!(def.dispersion_palette, DispersionPalette::BlueArms);
        assert_eq!(def.dispersion_reference, SigmaReference::Full);

        for (name, pal) in [
            ("blue-arms", DispersionPalette::BlueArms),
            ("blackbody", DispersionPalette::Blackbody),
        ] {
            let m = parse_movie_args(&args(&["cuspy", "--dispersion-palette", name])).unwrap();
            assert_eq!(m.dispersion_palette, pal, "{name}");
        }
        for (name, refr) in [
            ("full", SigmaReference::Full),
            ("luminous", SigmaReference::Luminous),
        ] {
            let m = parse_movie_args(&args(&["cuspy", "--dispersion-reference", name])).unwrap();
            assert_eq!(m.dispersion_reference, refr, "{name}");
        }
    }

    #[test]
    fn movie_flags_are_order_independent_and_compose() {
        let a = parse_movie_args(&args(&[
            "--reuse-snapshots",
            "cuspy",
            "--color",
            "initial-radius",
            "out",
        ]))
        .unwrap();
        let b = parse_movie_args(&args(&[
            "cuspy",
            "out",
            "--color",
            "initial-radius",
            "--reuse-snapshots",
        ]))
        .unwrap();
        assert_eq!(a, b);
        assert!(a.reuse_snapshots);
        assert_eq!(a.color, ColorModeArg::InitialRadius);
        assert_eq!(a.out_dir, Some(PathBuf::from("out")));
    }

    #[test]
    fn movie_rejects_malformed_invocations() {
        for (bad, why) in [
            (&["disk", "out", "extra"][..], "third positional"),
            (&["--color"][..], "flag missing its value"),
            (&["--color", "rainbow"][..], "unknown color mode"),
            (&["--colour", "progenitor"][..], "unknown flag"),
            (&["--reuse"][..], "unknown flag (not the full name)"),
            (
                &["--dispersion-palette"][..],
                "palette flag missing its value",
            ),
            (&["--dispersion-palette", "amber"][..], "unknown palette"),
            (
                &["--dispersion-reference"][..],
                "reference flag missing its value",
            ),
            (&["--dispersion-reference", "halo"][..], "unknown reference"),
        ] {
            assert!(
                parse_movie_args(&args(bad)).is_err(),
                "should reject: {why} ({bad:?})"
            );
        }
    }

    #[test]
    fn regrade_rejects_malformed_invocations() {
        for (bad, why) in [
            (&["only_one"][..], "missing png_dir"),
            (&["a", "b", "c"][..], "extra positional"),
            (&["e", "p", "--frobnicate", "2.2"][..], "unknown flag"),
            (&["e", "p", "--exposure"][..], "flag missing its value"),
            (&["e", "p", "--exposure", "abc"][..], "non-numeric exposure"),
            (&["e", "p", "--exposure", "-1"][..], "non-positive exposure"),
            (&["e", "p", "--tonemap", "filmic"][..], "unknown tonemap"),
            (
                &["e", "p", "--tonemap", "asinh", "--beta", "0"][..],
                "non-positive beta",
            ),
            (
                &["e", "p", "--beta", "0.1"][..],
                "beta without the asinh tonemap",
            ),
            (
                &["e", "p", "--tonemap", "reinhard", "--beta", "0.1"][..],
                "beta with a non-asinh tonemap",
            ),
        ] {
            assert!(
                parse_regrade_args(&args(bad)).is_err(),
                "should reject: {why} ({bad:?})"
            );
        }
    }

    // --- S0: spiral-arm strength (unfurling-argent-arms) -----------------------
    // Every oracle below is hand-derived from the definition
    // `C_m = Σ m_j e^{imφ_j} / Σ m_j`, never from the implementation's own output.

    use std::f64::consts::{PI, TAU};

    /// Deterministic uniform-[0,1) stream (SplitMix64) — the shot-noise oracle
    /// needs *reproducible* randomness, so it cannot use a real RNG.
    fn splitmix_stream(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// A ring of `n` particles at radius `r`, azimuths `φ(k)`, masses `w(k)`, all
    /// in the z = 0 plane and at rest — the substrate for the pure-geometry
    /// amplitude oracles.
    fn ring(
        r: f64,
        n: usize,
        mut phi: impl FnMut(usize) -> f64,
        w: impl Fn(usize) -> f64,
    ) -> State {
        let pos = (0..n)
            .map(|k| {
                let a = phi(k);
                DVec3::new(r * a.cos(), r * a.sin(), 0.0)
            })
            .collect::<Vec<_>>();
        let vel = vec![DVec3::ZERO; n];
        let mass = (0..n).map(w).collect::<Vec<_>>();
        State::from_phase_space(pos, vel, mass)
    }

    /// Equal-mass ring at `n` equally spaced azimuths, offset by `phi0`.
    fn even_ring(r: f64, n: usize, phi0: f64) -> State {
        ring(r, n, |k| phi0 + TAU * k as f64 / n as f64, |_| 1.0)
    }

    #[test]
    fn two_opposed_masses_are_a_pure_bisymmetric_pattern() {
        // φ = 0, π: Σe^{2iφ} = 1 + 1 = 2 over mass 2 ⇒ A_2 = 1 exactly. The same
        // pair is INVISIBLE to m = 1 (1 + (−1) = 0) — opposed points have no
        // lopsided power. Both are exact, not approximate.
        let s = even_ring(1.0, 2, 0.0);
        let (a2, _) = fourier_mode(&s.pos, &s.mass, 2);
        let (a1, _) = fourier_mode(&s.pos, &s.mass, 1);
        assert!((a2 - 1.0).abs() < 1e-12, "A_2 = {a2}, want 1");
        assert!(a1 < 1e-12, "A_1 = {a1}, want 0");
    }

    #[test]
    fn an_even_ring_has_power_only_at_multiples_of_its_fold() {
        // K equally spaced equal masses: Σe^{imφ} = 0 unless m ≡ 0 (mod K), where
        // every term is 1 and A_m = 1. A four-point ring therefore reads A_4 = 1
        // but A_2 = A_1 = A_3 = 0 — the classic aliasing oracle.
        let s = even_ring(2.5, 4, 0.0);
        for m in [1, 2, 3] {
            let (a, _) = fourier_mode(&s.pos, &s.mass, m);
            assert!(a < 1e-12, "A_{m} = {a}, want 0 for a 4-fold ring");
        }
        let (a4, _) = fourier_mode(&s.pos, &s.mass, 4);
        assert!((a4 - 1.0).abs() < 1e-12, "A_4 = {a4}, want 1");
    }

    #[test]
    fn mode_zero_is_total_mass_over_total_mass() {
        let s = ring(1.0, 7, |k| 0.31 * k as f64, |k| 1.0 + k as f64);
        let (a0, p0) = fourier_mode(&s.pos, &s.mass, 0);
        assert!((a0 - 1.0).abs() < 1e-12, "A_0 = {a0}, want 1");
        assert_eq!(p0, 0.0, "m = 0 has no phase");
    }

    #[test]
    fn amplitude_is_mass_weighted_not_particle_counted() {
        // Masses 3 at φ=0 and 1 at φ=π. m = 1: |3·1 + 1·(−1)| / 4 = 1/2 — a
        // COUNT-weighted estimator would report 0 here, so this pins the weighting.
        let s = ring(
            1.0,
            2,
            |k| PI * k as f64,
            |k| if k == 0 { 3.0 } else { 1.0 },
        );
        let (a1, phase) = fourier_mode(&s.pos, &s.mass, 1);
        assert!((a1 - 0.5).abs() < 1e-12, "A_1 = {a1}, want 0.5");
        // The surplus mass sits at φ = 0, so that is where the m=1 maximum points.
        assert!(phase.abs() < 1e-12, "phase = {phase}, want 0");
    }

    #[test]
    fn a_smooth_bisymmetric_disk_reports_half_its_contrast() {
        // The continuum oracle: Σ(φ) ∝ 1 + ε·cos 2(φ − φ0) has |C_2| = ε/2 exactly.
        // Sampling it on K > 4 equally spaced azimuths is exact (the cross terms
        // are complete geometric sums), so this is a hand-derived equality, not a
        // convergence check — and it is the shape a real two-arm disk approximates.
        let (eps, phi0) = (0.4, 0.7);
        let k = 16;
        let s = ring(
            3.0,
            k,
            |j| TAU * j as f64 / k as f64,
            |j| {
                let phi = TAU * j as f64 / k as f64;
                1.0 + eps * (2.0 * (phi - phi0)).cos()
            },
        );
        let (a2, phase) = fourier_mode(&s.pos, &s.mass, 2);
        assert!(
            (a2 - eps / 2.0).abs() < 1e-12,
            "A_2 = {a2}, want {}",
            eps / 2.0
        );
        assert!((phase - phi0).abs() < 1e-12, "phase = {phase}, want {phi0}");
    }

    #[test]
    fn rotating_the_disk_moves_the_phase_but_not_the_amplitude() {
        // Amplitude is a rotational invariant; the phase co-rotates. This is what
        // makes the phase usable as a pattern tracker across snapshots — and the
        // fold into [0, 2π/m) is why a δ = 0.9 shift on m = 2 wraps by π.
        let delta = 0.9;
        let base = ring(1.5, 9, |k| 0.4 * k as f64, |k| 1.0 + 0.2 * k as f64);
        let spun = ring(1.5, 9, |k| 0.4 * k as f64 + delta, |k| 1.0 + 0.2 * k as f64);
        let (a_b, p_b) = fourier_mode(&base.pos, &base.mass, 2);
        let (a_s, p_s) = fourier_mode(&spun.pos, &spun.mass, 2);
        assert!(
            (a_b - a_s).abs() < 1e-12,
            "amplitude must be rotation-invariant"
        );
        let period = PI; // 2π/m for m = 2
        let moved = (p_s - p_b).rem_euclid(period);
        assert!(
            (moved - delta.rem_euclid(period)).abs() < 1e-12,
            "phase moved {moved}, want {}",
            delta.rem_euclid(period)
        );
        assert!(
            (0.0..period).contains(&p_s),
            "phase {p_s} must fold into [0, 2π/m)"
        );
    }

    #[test]
    fn axisymmetric_noise_lands_at_the_shot_noise_floor() {
        // The floor is the whole reason S0 is a measurement: N particles at random
        // phases still report A_m ≈ 1/√N. A deterministic stream keeps this a
        // fixed oracle. 10k particles ⇒ floor 0.01; |C_2| is Rayleigh-distributed
        // about it, so 4× the floor is a ~3e-4 tail — tight but not flaky.
        let n = 10_000;
        let mut next = splitmix_stream(0xA12_3456);
        let s = ring(1.0, n, |_| TAU * next(), |_| 1.0);
        let (a2, _) = fourier_mode(&s.pos, &s.mass, 2);
        let floor = shot_noise_floor(n);
        assert!(
            (floor - 0.01).abs() < 1e-12,
            "floor = {floor}, want 1/√10000"
        );
        assert!(
            a2 > 0.0 && a2 < 4.0 * floor,
            "random-phase A_2 = {a2} should sit at the {floor} floor, not above it"
        );
        assert_eq!(shot_noise_floor(0), 0.0, "an empty bin has no floor");
    }

    /// Disk-plane state from explicit `(R, φ, v_R, v_φ, v_z)` cylindrical rows —
    /// the substrate for the binning and dispersion oracles.
    fn cyl_state(rows: &[(f64, f64, f64, f64, f64)]) -> State {
        let (mut pos, mut vel) = (Vec::new(), Vec::new());
        for &(r, phi, vr, vphi, vz) in rows {
            let (c, s) = (phi.cos(), phi.sin());
            pos.push(DVec3::new(r * c, r * s, 0.0));
            vel.push(DVec3::new(vr * c - vphi * s, vr * s + vphi * c, vz));
        }
        let n = rows.len();
        State::from_phase_space(pos, vel, vec![1.0; n])
    }

    #[test]
    fn bins_partition_by_cylindrical_radius_and_drop_the_outskirts() {
        // Radii 0.5 / 1.5 / 2.5 into 3 bins over [0, 3]: one each. The r = 9
        // particle is beyond r_max and must be dropped, not folded into the last
        // bin (a clamping estimator would silently contaminate the outer disk,
        // which is exactly where the arms are).
        let s = cyl_state(&[
            (0.5, 0.0, 0.0, 0.0, 0.0),
            (1.5, 0.0, 0.0, 0.0, 0.0),
            (2.5, 0.0, 0.0, 0.0, 0.0),
            (9.0, 0.0, 0.0, 0.0, 0.0),
        ]);
        let bins = arm_profile(&s, &[true; 4], 2, 3, 3.0);
        assert_eq!(bins.len(), 3);
        for (k, b) in bins.iter().enumerate() {
            assert_eq!(b.count, 1, "bin {k} should hold exactly one particle");
            assert!((b.r_lo - k as f64).abs() < 1e-12);
            assert!((b.r_hi - (k + 1) as f64).abs() < 1e-12);
        }
    }

    #[test]
    fn only_the_selected_population_is_measured() {
        // A bisymmetric disk pair plus a DESELECTED pair rotated 45° (which would
        // cancel the m=2 signal to zero if it leaked in). Selection is what keeps
        // the hot axisymmetric halo from diluting the disk's amplitude.
        let s = cyl_state(&[
            (2.0, 0.0, 0.0, 0.0, 0.0),
            (2.0, PI, 0.0, 0.0, 0.0),
            (2.0, PI / 4.0, 0.0, 0.0, 0.0),
            (2.0, 5.0 * PI / 4.0, 0.0, 0.0, 0.0),
        ]);
        let sel = [true, true, false, false];
        let bins = arm_profile(&s, &sel, 2, 1, 3.0);
        assert_eq!(bins[0].count, 2, "deselected rows must not be counted");
        assert!(
            (bins[0].amplitude - 1.0).abs() < 1e-12,
            "A_2 = {} — the deselected pair leaked in",
            bins[0].amplitude
        );
        assert!((bins[0].mass - 2.0).abs() < 1e-12);
    }

    #[test]
    fn empty_bins_are_zero_never_nan() {
        // A gap in the disk must not poison the report with NaN: an empty bin is a
        // measured absence of mass, and every downstream min/max/mean over the
        // profile has to survive it.
        let s = cyl_state(&[(0.5, 0.0, 1.0, 2.0, 0.0)]);
        let bins = arm_profile(&s, &[true], 2, 4, 4.0);
        for b in &bins[1..] {
            assert_eq!(b.count, 0);
            for v in [
                b.mass,
                b.amplitude,
                b.phase,
                b.noise_floor,
                b.surface_density,
                b.sigma_r,
                b.sigma_z,
                b.v_phi,
            ] {
                assert!(v.is_finite(), "empty bin produced {v}");
                assert_eq!(v, 0.0, "empty bin should be zeroed, got {v}");
            }
        }
    }

    #[test]
    fn surface_density_divides_by_the_annulus_area() {
        // Σ = M / (π(r_hi² − r_lo²)): the FLAT annulus area, not a spherical shell
        // or a bin-width proxy. Two unit masses in the [1,2] annulus ⇒ 2/(3π).
        let s = cyl_state(&[(1.5, 0.0, 0.0, 0.0, 0.0), (1.9, PI, 0.0, 0.0, 0.0)]);
        let bins = arm_profile(&s, &[true; 2], 2, 2, 2.0);
        let want = 2.0 / (PI * (4.0 - 1.0));
        assert!(
            (bins[1].surface_density - want).abs() < 1e-12,
            "Σ = {}, want {want}",
            bins[1].surface_density
        );
    }

    #[test]
    fn dispersions_and_streaming_come_from_the_cylindrical_frame() {
        // Two particles at DIFFERENT azimuths with identical cylindrical
        // velocities: v_R = ±3 (about a zero mean), v_φ = 10, v_z = ±2. A
        // Cartesian estimator would report the x/y spread instead and fail here —
        // the azimuths are chosen so the two frames disagree.
        let s = cyl_state(&[
            (2.0, 0.0, 3.0, 10.0, 2.0),
            (2.0, PI / 3.0, -3.0, 10.0, -2.0),
        ]);
        let b = arm_profile(&s, &[true; 2], 2, 1, 3.0)[0];
        assert!((b.v_phi - 10.0).abs() < 1e-12, "v_φ = {}", b.v_phi);
        assert!((b.sigma_r - 3.0).abs() < 1e-12, "σ_R = {}", b.sigma_r);
        assert!((b.sigma_z - 2.0).abs() < 1e-12, "σ_z = {}", b.sigma_z);
    }

    #[test]
    fn a_cold_circular_ring_has_no_dispersion() {
        // The t = 0 sanity floor: perfectly circular orbits ⇒ σ_R = σ_z = 0 and
        // ⟨v_φ⟩ = v_c. If this drifts up during the S0 run, that IS the heating.
        let rows: Vec<_> = (0..12)
            .map(|k| (2.0, TAU * k as f64 / 12.0, 0.0, 7.0, 0.0))
            .collect();
        let s = cyl_state(&rows);
        let b = arm_profile(&s, &[true; 12], 2, 1, 3.0)[0];
        assert!(b.sigma_r.abs() < 1e-12 && b.sigma_z.abs() < 1e-12);
        assert!((b.v_phi - 7.0).abs() < 1e-12);
    }

    #[test]
    fn amplitude_is_per_bin_so_a_smooth_core_cannot_hide_outer_arms() {
        // Inner annulus axisymmetric (8-fold ⇒ A_2 = 0), outer annulus a clean
        // bisymmetric pair (A_2 = 1). A globally-averaged estimator would smear
        // these into one middling number; arms live in the OUTER disk, so the
        // per-bin split is the point of the tool.
        let mut rows: Vec<(f64, f64, f64, f64, f64)> = (0..8)
            .map(|k| (0.5, TAU * k as f64 / 8.0, 0.0, 0.0, 0.0))
            .collect();
        rows.push((2.5, 0.0, 0.0, 0.0, 0.0));
        rows.push((2.5, PI, 0.0, 0.0, 0.0));
        let s = cyl_state(&rows);
        let sel = vec![true; rows.len()];
        let bins = arm_profile(&s, &sel, 2, 3, 3.0);
        assert!(bins[0].amplitude < 1e-12, "core should read axisymmetric");
        assert!(
            (bins[2].amplitude - 1.0).abs() < 1e-12,
            "outer ring is bisymmetric"
        );
    }

    #[test]
    fn a_winding_phase_separates_a_spiral_from_a_bar() {
        // The bar-dominance discriminator from the plan. Same A_2 in every bin;
        // only the PHASE distinguishes them — constant with radius = a bar,
        // winding with radius = a spiral. Built as a logarithmic spiral
        // φ = φ0 + tan(pitch)⁻¹·ln R, sampled as an opposed pair per annulus.
        let wind = 1.3;
        let radii: [f64; 3] = [0.5, 1.5, 2.5];
        let mut rows = Vec::new();
        for r in radii {
            let phi = wind * r.ln();
            rows.push((r, phi, 0.0, 0.0, 0.0));
            rows.push((r, phi + PI, 0.0, 0.0, 0.0));
        }
        let s = cyl_state(&rows);
        let sel = vec![true; rows.len()];
        let bins = arm_profile(&s, &sel, 2, 3, 3.0);
        for (b, r) in bins.iter().zip(radii) {
            assert!((b.amplitude - 1.0).abs() < 1e-12);
            let want = (wind * r.ln()).rem_euclid(PI);
            assert!(
                (b.phase - want).abs() < 1e-12,
                "bin at r={r}: phase {} want {want}",
                b.phase
            );
        }
        // ... and the bar case: identical amplitude, phase flat across radius.
        let bar: Vec<_> = radii
            .iter()
            .flat_map(|&r| [(r, 0.4, 0.0, 0.0, 0.0), (r, 0.4 + PI, 0.0, 0.0, 0.0)])
            .collect();
        let s = cyl_state(&bar);
        let sel = vec![true; bar.len()];
        for b in arm_profile(&s, &sel, 2, 3, 3.0) {
            assert!((b.phase - 0.4).abs() < 1e-12, "a bar's phase must not wind");
        }
    }

    /// A synthetic profile with a prescribed rotation curve `v(R)`, uniform Σ and
    /// σ_R — everything `toomre_q_profile` reads, and nothing it does not.
    fn curve_bins(
        n: usize,
        dr: f64,
        v: impl Fn(f64) -> f64,
        sigma_r: f64,
        sigma: f64,
    ) -> Vec<ArmBin> {
        (0..n)
            .map(|k| {
                let (r_lo, r_hi) = (k as f64 * dr, (k + 1) as f64 * dr);
                let rc = 0.5 * (r_lo + r_hi);
                ArmBin {
                    r_lo,
                    r_hi,
                    count: 100,
                    mass: sigma * PI * (r_hi * r_hi - r_lo * r_lo),
                    amplitude: 0.0,
                    phase: 0.0,
                    noise_floor: 0.1,
                    surface_density: sigma,
                    sigma_r,
                    sigma_z: 0.0,
                    v_phi: v(rc),
                }
            })
            .collect()
    }

    #[test]
    fn phase_delta_takes_the_short_way_around_the_fold() {
        // The trap this closes: at m = 2 the phase period is π, so a pattern that
        // moved +0.09 from 3.10 lands at 0.05 and a raw subtraction reports −3.05
        // — wrong sign AND wrong magnitude. Every S0 phase comparison (radial
        // winding, temporal coherence) is a difference of folded values, so
        // reading them raw would let the same profile be called bar or spiral.
        let d = phase_delta(3.10, 0.05, 2);
        let want = 0.05 - 3.10 + PI;
        assert!((d - want).abs() < 1e-12, "delta = {d}, want {want}");
        assert!(d > 0.0, "the short way round is FORWARD here, not backward");
    }

    #[test]
    fn phase_delta_is_plain_subtraction_away_from_the_fold() {
        assert!((phase_delta(0.10, 0.20, 2) - 0.10).abs() < 1e-12);
        assert!((phase_delta(0.20, 0.10, 2) + 0.10).abs() < 1e-12);
        // m sets the period: the same numbers fold differently at m = 1 (period
        // 2π), where 3.10 → 0.05 really is a large BACKWARD move, not a small
        // forward one — the m = 2 case above.
        let d1 = phase_delta(3.10, 0.05, 1);
        assert!((d1 - (0.05 - 3.10)).abs() < 1e-12, "m=1 delta = {d1}");
        assert!(d1 < 0.0, "at m = 1 the short way round is BACKWARD");
    }

    #[test]
    fn phase_delta_is_bounded_and_antisymmetric() {
        // |Δ| ≤ π/m always — the defining property that makes bin-to-bin winding
        // comparable across radii, and snapshot-to-snapshot advance comparable
        // across time. Antisymmetry pins the sign convention (Δ(a,b) = −Δ(b,a)),
        // without which "consistently one sign = a trailing spiral" is meaningless.
        let mut next = splitmix_stream(0x5EED_1234);
        for m in [1_u32, 2, 4] {
            let period = TAU / m as f64;
            for _ in 0..200 {
                let (a, b) = (period * next(), period * next());
                let d = phase_delta(a, b, m);
                assert!(
                    d >= -0.5 * period && d < 0.5 * period,
                    "m={m}: delta {d} outside [-pi/m, pi/m)"
                );
                assert!(
                    (d + phase_delta(b, a, m)).abs() < 1e-12,
                    "m={m}: not antisymmetric for ({a}, {b})"
                );
                // Δ must be a genuine representative of b − a, i.e. differ from it
                // only by whole periods.
                let residue = (d - (b - a)).rem_euclid(period);
                assert!(
                    residue < 1e-9 || (period - residue) < 1e-9,
                    "m={m}: delta {d} is not congruent to {} mod {period}",
                    b - a
                );
            }
        }
    }

    #[test]
    fn a_flat_rotation_curve_gives_kappa_root_two_omega() {
        // The MW-like case (a flat curve is what "Milky-Way-like" means):
        // v = const ⇒ Ω = v/R, dΩ/dR = −v/R² ⇒ κ² = 4Ω²(1 − ½) = 2Ω², i.e. κ = √2 Ω.
        //
        // But the estimator reads dΩ/dR from a CENTRAL DIFFERENCE over the bin
        // centres, and that is not exact for a 1/R curve. It is exactly biased,
        // which makes a sharper oracle available than a loose tolerance:
        //   D = (Ω(R+h) − Ω(R−h))/2h = −v/(R²−h²) = Ω' / (1 − h²/R²)
        //   ⇒ κ²_h = 4Ω² + 2ΩR·D = 2Ω²·(R² − 2h²)/(R² − h²)
        // So the discretized κ² is pinned to 1e-12, and the O(h²) truncation is
        // asserted separately by convergence — halving h must quarter the error.
        let (sigma_r, sigma, g, v) = (0.3, 0.25, 1.0, 2.0);
        let kappa_h = |h: f64, rc: f64| {
            let omega = v / rc;
            (2.0 * omega * omega * (rc * rc - 2.0 * h * h) / (rc * rc - h * h)).sqrt()
        };
        let q = toomre_q_profile(&curve_bins(5, 1.0, |_| v, sigma_r, sigma), g);
        let rc = 2.5; // centre of bin 2, with neighbouring centres at ±h = ±1
        let want = sigma_r * kappa_h(1.0, rc) / (3.36 * g * sigma);
        assert!((q[2] - want).abs() < 1e-12, "Q = {}, want {want}", q[2]);

        // And the continuum limit, with a tolerance justified by that same
        // formula rather than picked: the relative κ error is ½·h²/(R²−h²), so at
        // dr = 0.1 near R = 2.5 it is ~8e-4 — where the dr = 1 binning above is
        // ~10% off. Refining the bins is what buys a trustworthy Q profile.
        let dr = 0.1;
        let fine = toomre_q_profile(&curve_bins(50, dr, |_| v, sigma_r, sigma), g);
        let k = 24; // centre 2.45, comfortably interior
        let rc_k = (k as f64 + 0.5) * dr;
        let exact = sigma_r * (2.0_f64).sqrt() * (v / rc_k) / (3.36 * g * sigma);
        let rel = (fine[k] - exact).abs() / exact;
        assert!(
            rel < 1e-3,
            "refined Q is {rel} off the continuum κ = √2 Ω; expected ~8e-4 at dr = {dr}"
        );
    }

    #[test]
    fn solid_body_rotation_gives_kappa_two_omega() {
        // v ∝ R ⇒ Ω constant ⇒ dΩ/dR = 0 ⇒ κ = 2Ω, the other closed-form limit.
        // Together with the flat-curve case this pins both the 4Ω² prefactor and
        // the derivative term, which no single curve can do alone.
        let (sigma_r, sigma, g, omega) = (0.4, 0.5, 1.0, 1.7);
        let bins = curve_bins(5, 0.5, |r| omega * r, sigma_r, sigma);
        let q = toomre_q_profile(&bins, g);
        let want = sigma_r * 2.0 * omega / (3.36 * g * sigma);
        assert!(
            (q[2] - want).abs() < 1e-9,
            "Q = {}, want {want} (κ = 2Ω)",
            q[2]
        );
    }

    #[test]
    fn q_is_nan_where_the_estimator_has_no_answer() {
        // Honest gaps, not clamped numbers: the two edge bins have no central
        // difference, and an empty bin has no Σ. A silently-substituted 0 or ∞
        // here would read as "wildly unstable"/"perfectly stable" in the report.
        let mut bins = curve_bins(5, 1.0, |_| 2.0, 0.3, 0.25);
        bins[3] = ArmBin {
            count: 0,
            mass: 0.0,
            surface_density: 0.0,
            v_phi: 0.0,
            ..bins[3]
        };
        let q = toomre_q_profile(&bins, 1.0);
        assert_eq!(q.len(), bins.len());
        assert!(q[0].is_nan(), "first bin has no left neighbour");
        assert!(q[4].is_nan(), "last bin has no right neighbour");
        assert!(q[3].is_nan(), "an empty bin has no Σ");
        assert!(
            q[2].is_nan(),
            "a bin neighbouring an empty one has no dΩ/dR"
        );
        assert!(q[1].is_finite(), "an interior bin with neighbours resolves");
    }

    // --- S2: scaling the isolated disk ---------------------------------------

    /// The I/O budget's oracle is the format itself, not a hand count: write a real
    /// stream through `galaxy_io` and compare. If a column is ever appended to the
    /// snapshot layout, this reds — instead of the estimator silently under-reporting
    /// the disk cost of a 200k-particle run by tens of gigabytes.
    #[test]
    fn snapshot_bytes_match_a_real_galaxy_io_stream() {
        let n = 7usize;
        let state = State::from_phase_space(
            vec![DVec3::new(1.0, 2.0, 3.0); n],
            vec![DVec3::ZERO; n],
            vec![0.5; n],
        );
        let header = galaxy_io::Header::for_state(&state, 3, 0.02, 0x00C0_FFEE, 0, "nbody-G1");
        let mut buf: Vec<u8> = Vec::new();
        galaxy_io::to_writer(&mut buf, &header, &state).expect("write to a Vec cannot fail");
        assert_eq!(
            snapshot_file_bytes(n, &header.units, &header.code_version),
            buf.len() as u64,
            "estimated size must equal the real v4 stream"
        );
    }

    /// The header is fixed-size for a given (units, code_version); everything else is
    /// per-particle. Differencing two counts isolates the slope from the intercept, so
    /// this pins [`SNAPSHOT_BYTES_PER_PARTICLE`] independently of the header maths.
    #[test]
    fn snapshot_bytes_slope_is_the_per_particle_constant() {
        let (u, v) = ("nbody-G1", "0.1.0");
        let one = snapshot_file_bytes(1, u, v);
        let thousand = snapshot_file_bytes(1001, u, v);
        assert_eq!(
            thousand - one,
            1000 * SNAPSHOT_BYTES_PER_PARTICLE,
            "1000 extra particles cost 1000 × the per-particle constant"
        );
        // 24 (pos) + 24 (vel) + 4 (mass) + 8 (id) + 2 (progenitor) + 1 (kind)
        // + 8 (u) + 8 (formation_time) — hand-derived from the v4 layout.
        assert_eq!(SNAPSHOT_BYTES_PER_PARTICLE, 79);
        // A zero-particle snapshot is header-only, and the header is non-empty.
        assert!(snapshot_file_bytes(0, u, v) > 0);
    }

    /// The ladder must reproduce S0's rungs from a single total-N number, or the S2
    /// timing is measuring a different configuration than the one that returned GO.
    #[test]
    fn rung_split_reproduces_the_s0_ladder() {
        for (total, want) in [
            (6_000usize, (4_000usize, 2_000usize)),
            (15_000, (10_000, 5_000)),
            (60_000, (40_000, 20_000)),
            (120_000, (80_000, 40_000)),
        ] {
            assert_eq!(rung_split(total), want, "S0 rung N = {total}");
        }
    }

    /// Any N is expressible — the split never loses or invents a particle, so a rung
    /// that is not a multiple of 3 still times exactly the N it claims.
    #[test]
    fn rung_split_preserves_the_total() {
        for total in [0usize, 1, 2, 5, 100, 100_001, 250_000] {
            let (halo, disk) = rung_split(total);
            assert_eq!(halo + disk, total, "N = {total}");
            assert!(halo >= disk, "the halo is the majority population (2:1)");
        }
    }

    /// ε ∝ n^(−1/3), pinned at three points a hand calculation can check: the anchor
    /// itself (exactly unchanged — a scaling rule that moves ε at the reference N
    /// would silently invalidate S0's own run), an 8× rung (a clean factor of 2), and
    /// a 2× rung (the cube root, to the digit).
    #[test]
    fn eps_scales_as_the_inverse_cube_root_of_n() {
        let (eps0, n0) = (0.02, 120_000usize);
        assert_eq!(eps_for_n(eps0, n0, n0), eps0, "the anchor is a fixed point");
        assert!(
            (eps_for_n(eps0, n0, 8 * n0) - eps0 / 2.0).abs() < 1e-15,
            "8× the particles ⇒ half the softening"
        );
        assert!(
            (eps_for_n(eps0, n0, n0 / 8) - eps0 * 2.0).abs() < 1e-15,
            "the rule is symmetric — ⅛ the particles ⇒ twice the softening"
        );
        // 2^(−1/3) = 0.7937005259840998 ⇒ 0.015874010519681997.
        assert!(
            (eps_for_n(eps0, n0, 2 * n0) - 0.015_874_010_519_681_997).abs() < 1e-15,
            "the 2× rung is the cube root, not a linear interpolation"
        );
        // Strictly decreasing in n — the whole point of the rule.
        let ladder = [60_000, 120_000, 240_000, 480_000];
        for w in ladder.windows(2) {
            assert!(
                eps_for_n(eps0, n0, w[1]) < eps_for_n(eps0, n0, w[0]),
                "ε must fall as N rises ({} → {})",
                w[0],
                w[1]
            );
        }
    }

    /// The two projections a timing rung has to support: normalize for comparison
    /// across rungs, and multiply out to the producibility verdict. Hand-derived from
    /// round numbers so the arithmetic is checkable by eye.
    #[test]
    fn step_cost_projects_per_particle_and_whole_run() {
        let c = StepCost {
            n: 120_000,
            per_step_secs: 0.6,
        };
        // 0.6 s / 120000 particles = 5 µs = 5000 ns per particle per step.
        assert!((c.ns_per_particle_step() - 5_000.0).abs() < 1e-9);
        // The shipped `spiral` cadence: 2400 steps ⇒ 1440 s = 24 min.
        assert!((c.run_secs(2_400) - 1_440.0).abs() < 1e-9);
        assert_eq!(c.run_secs(0), 0.0);
    }

    /// The exponent that says which regime a ladder is in. Synthetic costs built from
    /// exact power laws, so the recovered `p` is the one that was put in.
    #[test]
    fn scaling_exponent_recovers_the_power_law() {
        let cost = |n: usize, p: f64| StepCost {
            n,
            per_step_secs: (n as f64).powf(p) * 1e-9,
        };
        for p in [1.0, 1.08, 2.0] {
            let got = scaling_exponent(cost(60_000, p), cost(240_000, p));
            assert!((got - p).abs() < 1e-9, "want p = {p}, got {got}");
        }
        // No baseline to difference against ⇒ an honest NaN, not a divide-by-zero ∞.
        let same = StepCost {
            n: 1000,
            per_step_secs: 1.0,
        };
        assert!(scaling_exponent(same, same).is_nan());
    }

    /// The GPU-vs-CPU accuracy readout, on hand-built fields: it must report the
    /// WORST particle (not a mean, which a single catastrophic row would hide) and
    /// normalize by the reference magnitude.
    #[test]
    fn accel_max_rel_reports_the_worst_particle() {
        let reference = vec![
            DVec3::new(10.0, 0.0, 0.0),
            DVec3::new(0.0, 100.0, 0.0),
            DVec3::new(0.0, 0.0, 1.0),
        ];
        // Absolute errors 0.1, 1.0, 0.01 ⇒ relative 1e-2, 1e-2, 1e-2 … make one worse.
        let candidate = vec![
            DVec3::new(10.1, 0.0, 0.0),
            DVec3::new(0.0, 101.0, 0.0),
            DVec3::new(0.0, 0.0, 1.05),
        ];
        let got = accel_max_rel(&candidate, &reference);
        assert!(
            (got - 0.05).abs() < 1e-12,
            "expected the 5% particle to carry the number, got {got}"
        );
        assert_eq!(accel_max_rel(&reference, &reference), 0.0);
        assert_eq!(accel_max_rel(&[], &[]), 0.0);
    }
}
