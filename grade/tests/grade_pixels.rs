//! `grade_pixels` / `grade_to_png`: the in-memory grade entry points that the
//! movie pipeline's parallel frame sink uses so a rendered frame is graded
//! straight from the `HdrImage` it was read back into — no EXR round trip on
//! the hot path. The contract is **byte-identical PNG output** to the
//! file-decoupled [`grade_file`] on the same frame: the EXR layer stores
//! 32-bit float losslessly, so the two paths see the same pixels and must run
//! the same arithmetic. Pins that, plus the size-mismatch rejection.

use exr::prelude::write_rgba_file;
use galaxy_grade::{
    grade_file, grade_pixels, grade_to_png, BloomConfig, GradeConfig, GradeError, LocalToneConfig,
    ToneMap,
};

fn scratch(name: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("galaxy_grade_pixels_{name}"));
    p
}

/// A deterministic HDR test frame: an LCG field with a bright over-range core so
/// bloom, the local operator and the tone curve all have something to bite on.
fn lcg_image(w: usize, h: usize, seed: u64) -> Vec<[f32; 3]> {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32) / ((1u64 << 24) as f32)
    };
    let mut px: Vec<[f32; 3]> = (0..w * h)
        .map(|_| [next() * 0.4, next() * 0.4, next() * 0.4])
        .collect();
    let (cx, cy) = (w / 2, h / 2);
    for y in cy.saturating_sub(2)..(cy + 3).min(h) {
        for x in cx.saturating_sub(2)..(cx + 3).min(w) {
            px[y * w + x] = [12.0, 9.0, 6.0];
        }
    }
    px
}

/// The movie grade with every image-space stage on (bloom + local tone) so the
/// equivalence covers the whole pipeline, not just the per-pixel curve.
fn full_grade() -> GradeConfig {
    GradeConfig {
        exposure: 0.8,
        tonemap: ToneMap::AcesApprox,
        bloom: Some(BloomConfig {
            strength: 0.45,
            levels: 3,
            radius: 2.0,
        }),
        local: Some(LocalToneConfig {
            strength: 2.0,
            radius: 4.0,
            floor: 0.2,
        }),
        ..GradeConfig::default()
    }
}

#[test]
fn grade_to_png_matches_grade_file_byte_for_byte() {
    let (w, h) = (37usize, 23usize);
    let px = lcg_image(w, h, 0xC0FFEE);
    let exr_path = scratch("in.exr");
    let png_file = scratch("via_file.png");
    let png_mem = scratch("via_pixels.png");

    write_rgba_file(&exr_path, w, h, |x, y| {
        let p = px[y * w + x];
        (p[0], p[1], p[2], 1.0)
    })
    .unwrap();

    let cfg = full_grade();
    grade_file(&exr_path, &png_file, &cfg).unwrap();
    grade_to_png(&px, w, h, &cfg, &png_mem).unwrap();

    let a = std::fs::read(&png_file).unwrap();
    let b = std::fs::read(&png_mem).unwrap();
    let _ = std::fs::remove_file(&exr_path);
    let _ = std::fs::remove_file(&png_file);
    let _ = std::fs::remove_file(&png_mem);
    assert!(!a.is_empty(), "grade_file wrote an empty PNG");
    assert_eq!(
        a, b,
        "grade_to_png must produce the same PNG bytes as grade_file on the same frame"
    );
}

#[test]
fn grade_pixels_returns_the_encoded_png_bytes() {
    let (w, h) = (9usize, 5usize);
    let px = lcg_image(w, h, 7);
    let cfg = full_grade();
    let bytes = grade_pixels(&px, w, h, &cfg).unwrap();
    let path = scratch("bytes.png");
    grade_to_png(&px, w, h, &cfg, &path).unwrap();
    let on_disk = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "not a PNG signature");
    assert_eq!(
        bytes, on_disk,
        "grade_to_png must write exactly grade_pixels' bytes"
    );
}

#[test]
fn grade_pixels_rejects_a_size_mismatch() {
    let px = lcg_image(4, 4, 1);
    let err = grade_pixels(&px, 5, 4, &GradeConfig::default()).unwrap_err();
    assert!(
        matches!(err, GradeError::Config(_)),
        "a pixel buffer that does not match width×height must be a Config error, got {err:?}"
    );
}

#[test]
fn grade_pixels_validates_the_config_first() {
    let px = lcg_image(4, 4, 1);
    let cfg = GradeConfig {
        gamma: 0.0,
        ..GradeConfig::default()
    };
    let err = grade_pixels(&px, 4, 4, &cfg).unwrap_err();
    assert!(matches!(err, GradeError::Config(_)), "got {err:?}");
}
