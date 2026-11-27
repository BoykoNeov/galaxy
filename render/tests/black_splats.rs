//! Zero-emission splats are skipped at upload (braided-frame-relay P6). The
//! spiral preset hides its 80k dark-halo particles with a black palette entry,
//! and star-forming frames carry their gas rows at zero brightness
//! (`GasSplats::Hidden`); the renderer drops those rows before building the
//! instance buffer.
//!
//! The gate is the reason it is safe: a black splat adds exactly `+0.0` under
//! additive `Rgba32Float` blending, and the lit splats keep their order, so a
//! frame rendered with its black rows must be **bit-identical** to the same
//! frame with those rows deleted — stars only, under both projections, and with
//! gas (the per-star transmittance prepass indexes the same instance buffer).
//!
//! GPU tests need a wgpu adapter and fail loudly without one (the
//! `invariants.rs` convention).

use galaxy_render::camera::{Camera, Projection};
use galaxy_render::render::{RenderConfig, Renderer};
use galaxy_render::volume::{GasFrame, GasLook, Light, ScatterLook};
use galaxy_renderprep::{FrameData, GasGrid};
use glam::{Vec2, Vec3};

fn renderer() -> Renderer {
    Renderer::new().expect("wgpu adapter required for black-splat gates")
}

/// The deterministic trig-varied scene of `tests/vertex_path.rs`, with every
/// row `i` for which `black(i)` holds made zero-emission — half of them by
/// brightness 0, half by a black colour, so both ways a row goes dark are
/// covered.
fn scene(n: usize, black: impl Fn(usize) -> bool) -> FrameData {
    let mut f = FrameData::default();
    for i in 0..n {
        let t = i as f32;
        f.pos.push(Vec3::new(
            0.8 * (t * 1.3).cos(),
            0.8 * (t * 0.7).sin(),
            0.3 * (t * 0.9).sin(),
        ));
        let mut color = [
            0.5 + 0.5 * t.sin(),
            0.5 + 0.5 * (t * 1.1).cos(),
            0.5 + 0.5 * (t * 0.3).sin(),
        ];
        let mut brightness = 1.0 + (i % 5) as f32;
        if black(i) {
            if i % 4 < 2 {
                brightness = 0.0;
            } else {
                color = [0.0; 3];
            }
        }
        f.color.push(color);
        f.size.push(0.05 + 0.03 * (i % 3) as f32);
        f.brightness.push(brightness);
    }
    f
}

/// `full` with its zero-emission rows deleted (the order of the rest kept).
fn lit_only(full: &FrameData) -> FrameData {
    let mut f = FrameData::default();
    for i in 0..full.pos.len() {
        let c = full.color[i];
        let b = full.brightness[i];
        if [c[0] * b, c[1] * b, c[2] * b] != [0.0; 3] {
            f.pos.push(full.pos[i]);
            f.color.push(c);
            f.size.push(full.size[i]);
            f.brightness.push(b);
        }
    }
    f
}

/// First differing (pixel, channel, left, right) and the count per channel.
fn diff(a: &[[f32; 4]], b: &[[f32; 4]]) -> String {
    let mut per = [0usize; 4];
    let mut first = None;
    for (i, (p, q)) in a.iter().zip(b).enumerate() {
        for c in 0..4 {
            if p[c].to_bits() != q[c].to_bits() {
                per[c] += 1;
                first.get_or_insert((i, c, p[c], q[c]));
            }
        }
    }
    format!("differing per channel {per:?}, first {first:?}")
}

fn ortho() -> Camera {
    Camera::orthographic(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y, Vec2::new(1.0, 1.0))
}

fn perspective() -> Camera {
    let c = Camera::perspective(
        Vec3::ZERO,
        Vec3::NEG_Z,
        Vec3::Y,
        Vec2::new(1.0, 1.0),
        3.0,
        0.05,
    );
    assert!(matches!(c.projection, Projection::Perspective { .. }));
    c
}

fn cfg() -> RenderConfig {
    RenderConfig {
        width: 96,
        height: 80,
        falloff: 6.0,
        ..RenderConfig::default()
    }
}

#[test]
fn black_rows_do_not_change_a_stars_only_frame() {
    let r = renderer();
    let full = scene(60, |i| i % 2 == 1);
    let lit = lit_only(&full);
    assert_eq!(lit.pos.len(), 30, "fixture: half the rows are black");
    for (name, cam) in [("ortho", ortho()), ("perspective", perspective())] {
        let a = r.render_frame(&full, &cam, &cfg()).unwrap();
        let b = r.render_frame(&lit, &cam, &cfg()).unwrap();
        assert!(a.total_flux()[0] > 0.0, "{name}: fixture renders something");
        assert!(
            a.pixels == b.pixels,
            "{name}: black rows changed pixels: {}",
            diff(&a.pixels, &b.pixels)
        );
    }
}

#[test]
fn an_all_black_frame_renders_like_an_empty_one() {
    let r = renderer();
    let full = scene(25, |_| true);
    let a = r.render_frame(&full, &ortho(), &cfg()).unwrap();
    let b = r
        .render_frame(&FrameData::default(), &ortho(), &cfg())
        .unwrap();
    assert!(a.pixels == b.pixels, "{}", diff(&a.pixels, &b.pixels));
}

#[test]
fn black_rows_do_not_change_a_frame_with_gas_and_scatter() {
    let r = renderer();
    let dims = [12, 12, 12];
    let data = (0..dims.iter().product::<u32>())
        .map(|k| 0.3 + 0.2 * (0.37 * k as f32).sin())
        .collect();
    let grid = GasGrid {
        dims,
        bounds_min: Vec3::splat(-1.0),
        bounds_max: Vec3::splat(1.0),
        data,
    };
    let lights = [Light {
        pos: Vec3::new(0.2, 0.1, 0.4),
        radius: 0.1,
        rgb: [5.0, 4.0, 3.0],
    }];
    let gas = GasFrame {
        grid0: &grid,
        grid1: &grid,
        temperature: None,
        mix: 0.0,
        lights: &lights,
        look: GasLook {
            color: [0.6, 0.7, 1.0],
            emissivity: 0.8,
            opacity: 0.6,
            scatter: Some(ScatterLook {
                strength: 1.5,
                anisotropy: 0.5,
                shadows: true,
                tint: [1.0; 3],
                softening: None,
            }),
        },
    };
    let full = scene(60, |i| i % 3 != 0);
    let lit = lit_only(&full);
    for (name, cam) in [("ortho", ortho()), ("perspective", perspective())] {
        let a = r
            .render_frame_with_gas(&full, Some(&gas), &cam, &cfg())
            .unwrap();
        let b = r
            .render_frame_with_gas(&lit, Some(&gas), &cam, &cfg())
            .unwrap();
        assert!(
            a.pixels == b.pixels,
            "{name}: black rows changed pixels: {}",
            diff(&a.pixels, &b.pixels)
        );
    }
}
