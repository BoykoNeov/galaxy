//! The serial oracle for the in-frame-parallel grade (braided-frame-relay P1).
//!
//! The grade's image-space stages (bloom's pyramid and blur, the local-tone
//! surround blur, the flux renormalizer, and the per-pixel tonemap/pack loop) are
//! split across cores *inside one frame*. The promise is **bit-identical** output:
//! every retained movie and every PNG golden must regrade to the same bytes. This
//! module keeps a verbatim copy of each stage as it was when it ran on one thread
//! and asserts the live code matches it bit for bit (`f32::to_bits`, not a
//! tolerance) on awkward shapes: odd sizes, single rows and columns, a kernel
//! wider than the image, the δ kernel, a heavy-tailed star-like field with exact
//! zeros. The same "brute reference stays as the oracle" pattern H1 used.
//!
//! The copies are frozen on purpose. Do not "fix" or refactor them alongside the
//! live code: their only job is to be the old arithmetic.

use crate::bloom::{gaussian_kernel, reflect};
use crate::{tonemap, BloomConfig, GradeConfig, LocalToneConfig, ToneMap};

// ---------- frozen serial copies ----------

fn ref_blur_scalar(field: &[f32], w: usize, h: usize, kernel: &[f32]) -> Vec<f32> {
    let r = (kernel.len() / 2) as i64;
    let mut rows = vec![0.0f32; w * h];
    for y in 0..h {
        let src = &field[y * w..(y + 1) * w];
        for (x, d) in rows[y * w..(y + 1) * w].iter_mut().enumerate() {
            for (j, &k) in kernel.iter().enumerate() {
                *d += k * src[reflect(x as i64 + j as i64 - r, w)];
            }
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for (j, &k) in kernel.iter().enumerate() {
            let s = reflect(y as i64 + j as i64 - r, h);
            for x in 0..w {
                out[y * w + x] += k * rows[s * w + x];
            }
        }
    }
    out
}

fn ref_blur(img: &[[f32; 3]], w: usize, h: usize, kernel: &[f32]) -> Vec<[f32; 3]> {
    let r = (kernel.len() / 2) as i64;
    let mut rows = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        let src = &img[y * w..(y + 1) * w];
        for (x, d) in rows[y * w..(y + 1) * w].iter_mut().enumerate() {
            for (j, &k) in kernel.iter().enumerate() {
                let s = &src[reflect(x as i64 + j as i64 - r, w)];
                for ch in 0..3 {
                    d[ch] += k * s[ch];
                }
            }
        }
    }
    let mut out = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        for (j, &k) in kernel.iter().enumerate() {
            let s = reflect(y as i64 + j as i64 - r, h);
            for x in 0..w {
                for ch in 0..3 {
                    out[y * w + x][ch] += k * rows[s * w + x][ch];
                }
            }
        }
    }
    out
}

fn ref_reduce(img: &[[f32; 3]], w: usize, h: usize) -> (Vec<[f32; 3]>, usize, usize) {
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let mut rows = vec![[0.0f32; 3]; cw * h];
    for y in 0..h {
        let src = &img[y * w..(y + 1) * w];
        for (x, d) in rows[y * cw..(y + 1) * cw].iter_mut().enumerate() {
            let c = 2 * x as i64;
            let (l, m, r) = (
                &src[reflect(c - 1, w)],
                &src[c as usize],
                &src[reflect(c + 1, w)],
            );
            for ch in 0..3 {
                d[ch] = 0.25 * l[ch] + 0.5 * m[ch] + 0.25 * r[ch];
            }
        }
    }
    let mut out = vec![[0.0f32; 3]; cw * ch];
    for y in 0..ch {
        let c = 2 * y as i64;
        let (t, m, b) = (reflect(c - 1, h), c as usize, reflect(c + 1, h));
        for x in 0..cw {
            let (tv, mv, bv) = (&rows[t * cw + x], &rows[m * cw + x], &rows[b * cw + x]);
            for ch in 0..3 {
                out[y * cw + x][ch] = 0.25 * tv[ch] + 0.5 * mv[ch] + 0.25 * bv[ch];
            }
        }
    }
    (out, cw, ch)
}

fn ref_expand(img: &[[f32; 3]], cw: usize, ch: usize, tw: usize, th: usize) -> Vec<[f32; 3]> {
    let mut rows = vec![[0.0f32; 3]; tw * ch];
    for y in 0..ch {
        let src = &img[y * cw..(y + 1) * cw];
        for (x, d) in rows[y * tw..(y + 1) * tw].iter_mut().enumerate() {
            if x % 2 == 0 {
                *d = src[x / 2];
            } else {
                let (l, r) = (&src[(x - 1) / 2], &src[reflect(x.div_ceil(2) as i64, cw)]);
                for ch in 0..3 {
                    d[ch] = 0.5 * (l[ch] + r[ch]);
                }
            }
        }
    }
    let mut out = vec![[0.0f32; 3]; tw * th];
    for y in 0..th {
        if y % 2 == 0 {
            out[y * tw..(y + 1) * tw].copy_from_slice(&rows[(y / 2) * tw..(y / 2 + 1) * tw]);
        } else {
            let (t, b) = ((y - 1) / 2, reflect(y.div_ceil(2) as i64, ch));
            for x in 0..tw {
                for ch in 0..3 {
                    out[y * tw + x][ch] = 0.5 * (rows[t * tw + x][ch] + rows[b * tw + x][ch]);
                }
            }
        }
    }
    out
}

fn ref_sorted_flux(px: &[[f32; 3]]) -> f64 {
    let mut v: Vec<f32> = px.iter().flat_map(|p| p.iter().copied()).collect();
    v.sort_unstable_by(f32::total_cmp);
    v.iter().map(|&c| c as f64).sum()
}

fn ref_bloom(pixels: &[[f32; 3]], width: usize, height: usize, cfg: &BloomConfig) -> Vec<[f32; 3]> {
    if pixels.is_empty() || cfg.strength == 0.0 || cfg.levels == 0 {
        return pixels.to_vec();
    }
    let mut chain: Vec<(Vec<[f32; 3]>, usize, usize)> = Vec::new();
    {
        let (mut src, mut w, mut h) = (pixels, width, height);
        for _ in 0..cfg.levels {
            if w == 1 && h == 1 {
                break;
            }
            chain.push(ref_reduce(src, w, h));
            let last = chain.last().expect("just pushed");
            (src, w, h) = (&last.0, last.1, last.2);
        }
    }
    if chain.is_empty() {
        return pixels.to_vec();
    }
    let kernel = gaussian_kernel(cfg.radius);
    let (coarsest, cw, ch) = chain.last().expect("chain is non-empty");
    let mut acc = ref_blur(coarsest, *cw, *ch, &kernel);
    let (mut aw, mut ah) = (*cw, *ch);
    for (img_l, lw, lh) in chain.iter().rev().skip(1) {
        let mut up = ref_expand(&acc, aw, ah, *lw, *lh);
        for (u, b) in up.iter_mut().zip(ref_blur(img_l, *lw, *lh, &kernel)) {
            for c in 0..3 {
                u[c] += b[c];
            }
        }
        (acc, aw, ah) = (up, *lw, *lh);
    }
    let halo = ref_expand(&acc, aw, ah, width, height);
    let halo_flux = ref_sorted_flux(&halo);
    if !(halo_flux > 0.0 && halo_flux.is_finite()) {
        return pixels.to_vec();
    }
    let coeff = (cfg.strength as f64 * ref_sorted_flux(pixels) / halo_flux) as f32;
    pixels
        .iter()
        .zip(&halo)
        .map(|(p, h)| {
            [
                p[0] + coeff * h[0],
                p[1] + coeff * h[1],
                p[2] + coeff * h[2],
            ]
        })
        .collect()
}

fn ref_apply_local_tonemap(
    pixels: &[[f32; 3]],
    width: usize,
    height: usize,
    exposure: f32,
    cfg: &LocalToneConfig,
) -> Vec<[f32; 3]> {
    if pixels.is_empty() || cfg.strength == 0.0 {
        return pixels.to_vec();
    }
    let lum: Vec<f32> = pixels
        .iter()
        .map(|p| exposure * (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]))
        .collect();
    let kernel = gaussian_kernel(cfg.radius);
    let surround = ref_blur_scalar(&lum, width, height, &kernel);
    pixels
        .iter()
        .zip(&surround)
        .map(|(p, &v)| {
            let g = crate::local_gain(v, cfg);
            [p[0] * g, p[1] * g, p[2] * g]
        })
        .collect()
}

/// The per-pixel tonemap → big-endian 16-bit pack that fed the PNG encoder.
fn ref_pack(px: &[[f32; 3]], cfg: &GradeConfig) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(px.len() * 6);
    for p in px {
        for sample in tonemap(*p, cfg) {
            bytes.extend_from_slice(&sample.to_be_bytes());
        }
    }
    bytes
}

// ---------- inputs ----------

/// A heavy-tailed, star-like field: mostly faint sky, exact zeros, and rare
/// bright cores up to ~10³ — the dynamic range a real HDR frame carries, so an
/// accumulation-order change would show up in the low bits.
fn star_field(w: usize, h: usize, seed: u64) -> Vec<[f32; 3]> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32) / ((1u64 << 24) as f32) // [0, 1)
    };
    (0..w * h)
        .map(|_| {
            let r = next();
            let base = if r < 0.2 {
                0.0
            } else if r > 0.995 {
                1e3 * next()
            } else {
                0.05 * next()
            };
            [base, base * (0.5 + next()), base * next()]
        })
        .collect()
}

/// Shapes that stress the edge handling: odd sizes, single rows/columns, 1×1, an
/// image smaller than the kernel radius, and a 720p-wide strip.
const SHAPES: &[(usize, usize)] = &[
    (97, 61),
    (1, 1),
    (1, 37),
    (41, 1),
    (5, 3),
    (2, 2),
    (1280, 9),
];
const SIGMAS: &[f32] = &[0.0, 0.7, 2.0, 7.0, 32.0];

fn bits3(v: &[[f32; 3]]) -> Vec<[u32; 3]> {
    v.iter().map(|p| p.map(f32::to_bits)).collect()
}

fn bits1(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// ---------- gates ----------

#[test]
fn blur_scalar_is_bit_identical_to_serial_reference() {
    for (i, &(w, h)) in SHAPES.iter().enumerate() {
        let lum: Vec<f32> = star_field(w, h, i as u64).iter().map(|p| p[0]).collect();
        for &sigma in SIGMAS {
            let k = gaussian_kernel(sigma);
            assert_eq!(
                bits1(&crate::local::blur_scalar(&lum, w, h, &k)),
                bits1(&ref_blur_scalar(&lum, w, h, &k)),
                "blur_scalar {w}x{h} sigma {sigma}"
            );
        }
    }
}

#[test]
fn rgb_blur_is_bit_identical_to_serial_reference() {
    for (i, &(w, h)) in SHAPES.iter().enumerate() {
        let img = star_field(w, h, 100 + i as u64);
        for &sigma in SIGMAS {
            let k = gaussian_kernel(sigma);
            assert_eq!(
                bits3(&crate::bloom::blur(&img, w, h, &k)),
                bits3(&ref_blur(&img, w, h, &k)),
                "blur {w}x{h} sigma {sigma}"
            );
        }
    }
}

#[test]
fn reduce_and_expand_are_bit_identical_to_serial_reference() {
    for (i, &(w, h)) in SHAPES.iter().enumerate() {
        let img = star_field(w, h, 200 + i as u64);
        let live = crate::bloom::reduce(&img, w, h);
        let oracle = ref_reduce(&img, w, h);
        assert_eq!(
            (live.1, live.2),
            (oracle.1, oracle.2),
            "reduce dims {w}x{h}"
        );
        assert_eq!(bits3(&live.0), bits3(&oracle.0), "reduce {w}x{h}");

        // Expand back up to the original (odd or even) target size.
        let (c, cw, ch) = oracle;
        assert_eq!(
            bits3(&crate::bloom::expand(&c, cw, ch, w, h)),
            bits3(&ref_expand(&c, cw, ch, w, h)),
            "expand {cw}x{ch} -> {w}x{h}"
        );
    }
}

#[test]
fn sorted_flux_is_bit_identical_to_serial_reference() {
    for (i, &(w, h)) in SHAPES.iter().enumerate() {
        let img = star_field(w, h, 300 + i as u64);
        assert_eq!(
            crate::bloom::sorted_flux(&img).to_bits(),
            ref_sorted_flux(&img).to_bits(),
            "sorted_flux {w}x{h}"
        );
    }
}

#[test]
fn bloom_is_bit_identical_to_serial_reference() {
    for (i, &(w, h)) in SHAPES.iter().enumerate() {
        let img = star_field(w, h, 400 + i as u64);
        for &(strength, levels, radius) in &[(0.45, 5, 2.0), (1.0, 3, 7.0), (0.2, 9, 0.0)] {
            let cfg = BloomConfig {
                strength,
                levels,
                radius,
            };
            assert_eq!(
                bits3(&crate::bloom(&img, w, h, &cfg)),
                bits3(&ref_bloom(&img, w, h, &cfg)),
                "bloom {w}x{h} {cfg:?}"
            );
        }
    }
}

#[test]
fn local_tonemap_is_bit_identical_to_serial_reference() {
    for (i, &(w, h)) in SHAPES.iter().enumerate() {
        let img = star_field(w, h, 500 + i as u64);
        for &radius in SIGMAS {
            let cfg = LocalToneConfig {
                strength: 2.0,
                radius,
                floor: 0.2,
            };
            for &exposure in &[1.0f32, 0.03] {
                assert_eq!(
                    bits3(&crate::apply_local_tonemap(&img, w, h, exposure, &cfg)),
                    bits3(&ref_apply_local_tonemap(&img, w, h, exposure, &cfg)),
                    "local {w}x{h} radius {radius} exposure {exposure}"
                );
            }
        }
    }
}

#[test]
fn tonemap_pack_is_bit_identical_to_serial_reference() {
    let cfgs = [
        GradeConfig::default(),
        GradeConfig {
            exposure: 0.03,
            tonemap: ToneMap::Asinh { beta: 0.2 },
            black_point: 0.01,
            white_point: 0.9,
            gamma: 1.3,
            ..GradeConfig::default()
        },
        GradeConfig {
            tonemap: ToneMap::Reinhard,
            ..GradeConfig::default()
        },
    ];
    for (i, &(w, h)) in SHAPES.iter().enumerate() {
        let img = star_field(w, h, 600 + i as u64);
        for cfg in &cfgs {
            assert_eq!(
                crate::pack_be16(&img, w, cfg),
                ref_pack(&img, cfg),
                "pack {w}x{h} {cfg:?}"
            );
        }
    }
}
