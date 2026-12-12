//! Holds [`seiza_compose::OUTPUT_VERSION`] to the output it promises.
//!
//! Each case records a summary of a composition on fixed inputs. When a
//! change alters one on purpose, set `OUTPUT_VERSION` in
//! `seiza-compose/src/lib.rs` to the release that ships the change, and
//! record the new output the failure prints. Never re-record without moving
//! the version, and never loosen `TOLERANCE`.

use seiza_compose::{
    ColorComposition, ColorCrop, ColorNormalization, ColorOptions, ColorTransfer, ForaxxOptions,
    NarrowbandMatrix, NarrowbandMix, NarrowbandPalette, combine_lrgb, combine_narrowband,
    combine_narrowband_matrix, combine_rgb, combine_super_lrgb, combine_super_rgb,
};
use seiza_stacking::LinearImage;

const TOLERANCE: f64 = 1e-5;

fn check(case: &str, actual: &[f64], expected: &[f64]) {
    let same = actual.len() == expected.len()
        && actual.iter().zip(expected).all(|(actual, expected)| {
            (actual - expected).abs() <= TOLERANCE * expected.abs().max(1.0)
        });
    let recorded = actual
        .iter()
        .map(|value| format!("{value:.7e}"))
        .collect::<Vec<_>>()
        .join(", ");
    assert!(
        same,
        "{case}: the output changed. If that is intended, set OUTPUT_VERSION in \
         seiza-compose/src/lib.rs to the release that will ship this change, \
         and record the new output:\nconst {case}: &[f64] = &[{recorded}];"
    );
}

#[test]
fn the_output_version_is_a_release() {
    let parts: Vec<u32> = seiza_compose::OUTPUT_VERSION
        .split('.')
        .map(|part| part.parse().expect("a number"))
        .collect();
    assert_eq!(parts.len(), 3, "{}", seiza_compose::OUTPUT_VERSION);
}

/// A narrowband and a broadband field of 32 stars on a flat sky, as the
/// continuum fits in `seiza-stacking` measure them.
fn star_fields() -> (LinearImage, LinearImage) {
    let (width, height) = (400, 240);
    let mut n = vec![10.0_f32; width * height];
    let mut b = n.clone();
    for i in 0..32 {
        let p = [30.0 + (i % 8) as f64 * 45.0, 30.0 + (i / 8) as f64 * 50.0];
        for y in (p[1] as usize - 12)..=(p[1] as usize + 12) {
            for x in (p[0] as usize - 12)..=(p[0] as usize + 12) {
                let r2 = (x as f64 - p[0]).powi(2) + (y as f64 - p[1]).powi(2);
                let flux = 1500.0 + 50.0 * i as f64;
                n[y * width + x] += (flux / (2.0 * std::f64::consts::PI * 1.6_f64.powi(2))
                    * (-r2 / (2.0 * 1.6_f64.powi(2))).exp())
                    as f32;
                b[y * width + x] += (flux / (0.35 * 2.0 * std::f64::consts::PI * 1.4_f64.powi(2))
                    * (-r2 / (2.0 * 1.4_f64.powi(2))).exp())
                    as f32;
            }
        }
    }
    (
        LinearImage::new(width, height, 1, n).unwrap(),
        LinearImage::new(width, height, 1, b).unwrap(),
    )
}

/// A mono channel of a faint sky with structure and a few bright stars, the
/// same for every run. `gap` leaves one pixel uncovered.
fn channel(seed: u32, level: f32, gap: bool) -> LinearImage {
    let (width, height) = (24, 18);
    let mut data: Vec<f32> = (0..width * height)
        .map(|index| {
            let (x, y) = ((index % width) as f32, (index / width) as f32);
            let mixed = (index as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed);
            let noise = (mixed % 1000) as f32 / 1000.0 - 0.5;
            // Each channel's nebula sits and spreads differently, so a
            // blend of them shows which weights it used.
            let (cx, cy) = (6.0 + (seed % 5) as f32 * 3.0, 4.0 + (seed % 3) as f32 * 4.0);
            let spread = 20.0 + (seed % 4) as f32 * 15.0;
            let nebula = (-((x - cx).powi(2) + (y - cy).powi(2)) / spread).exp();
            let ridge = (0.5 + 0.5 * (x * 0.4 + seed as f32).sin()) * 0.15;
            level * (0.05 + 0.4 * nebula + ridge + 0.01 * noise)
        })
        .collect();
    for star in [(4, 3), (19, 14), (11, 9)] {
        data[star.1 * width + star.0] = level * 0.95;
    }
    if gap {
        data[width + 1] = f32::NAN;
    }
    LinearImage::new(width, height, 1, data).unwrap()
}

/// A composition's channel sums over covered pixels, its uncovered pixels,
/// its size, and three of its pixels.
fn summary(composition: &ColorComposition) -> Vec<f64> {
    let image = &composition.image;
    let mut sums = [0.0_f64; 3];
    let mut uncovered = 0.0;
    for pixel in image.data.chunks(3) {
        if pixel.iter().any(|value| !value.is_finite()) {
            uncovered += 1.0;
            continue;
        }
        for (sum, value) in sums.iter_mut().zip(pixel) {
            *sum += f64::from(*value);
        }
    }
    let mut out = vec![
        sums[0],
        sums[1],
        sums[2],
        uncovered,
        image.width as f64,
        image.height as f64,
    ];
    for (x, y) in [(12, 9), (4, 3), (20, 2)] {
        if x < image.width && y < image.height {
            let at = (y * image.width + x) * 3;
            out.extend(image.data[at..at + 3].iter().map(|value| f64::from(*value)));
        }
    }
    out
}

const COMBINE_RGB: &[f64] = &[
    8.2225182e1,
    9.4104822e1,
    9.5219168e1,
    1.0000000e0,
    2.4000000e1,
    1.8000000e1,
    3.6044863e-1,
    4.9007085e-1,
    4.2288914e-1,
    1.0000000e0,
    1.0000000e0,
    1.0000000e0,
    1.0187767e-1,
    5.1039554e-2,
    2.7958962e-1,
];
const COMBINE_RGB_UNNORMALIZED: &[f64] = &[
    1.0211423e2,
    8.5419818e1,
    6.5073843e1,
    1.0000000e0,
    2.4000000e1,
    1.8000000e1,
    3.8643578e-1,
    3.9349329e-1,
    2.5960705e-1,
    9.4999999e-1,
    7.5999999e-1,
    5.6999999e-1,
    1.5858643e-1,
    7.7943780e-2,
    1.8253492e-1,
];
const COMBINE_RGB_INSCRIBED: &[f64] = &[
    7.6109627e1,
    8.8235906e1,
    9.2210770e1,
    0.0000000e0,
    2.2000000e1,
    1.8000000e1,
    3.1190151e-1,
    5.0025308e-1,
    4.3464661e-1,
    2.0988511e-1,
    4.1301601e-2,
    1.3750444e-1,
    3.4356676e-2,
    8.4832283e-3,
    2.1956989e-1,
];
const COMBINE_LRGB: &[f64] = &[
    6.1778548e1,
    6.9698174e1,
    1.0530075e2,
    1.0000000e0,
    2.4000000e1,
    1.8000000e1,
    2.1889748e-1,
    2.9761598e-1,
    2.5681710e-1,
    1.0000000e0,
    1.0000000e0,
    1.0000000e0,
    1.2243648e-1,
    6.1339285e-2,
    3.3601055e-1,
];
const COMBINE_SUPER_RGB: &[f64] = &[
    2.5757073e2,
    2.6767649e2,
    3.5107214e2,
    1.0000000e0,
    2.4000000e1,
    1.8000000e1,
    1.0029187e0,
    1.3635819e0,
    1.1766542e0,
    3.0000000e0,
    3.0000000e0,
    3.0000000e0,
    5.6239092e-1,
    2.8175145e-1,
    1.5434066e0,
];
const COMBINE_SHO: &[f64] = &[
    1.0127385e2,
    8.1200960e1,
    9.5930370e1,
    1.0000000e0,
    2.4000000e1,
    1.8000000e1,
    4.2318171e-1,
    1.7048647e-1,
    2.1263912e-1,
    1.0000000e0,
    9.9999994e-1,
    1.0000000e0,
    1.8086252e-1,
    1.1599398e-1,
    1.9074835e-1,
];
const COMBINE_HOO: &[f64] = &[
    8.1227248e1,
    9.6117965e1,
    9.6117965e1,
    0.0000000e0,
    2.4000000e1,
    1.8000000e1,
    1.7048647e-1,
    2.1263912e-1,
    2.1263912e-1,
    9.9999994e-1,
    1.0000000e0,
    1.0000000e0,
    1.1599398e-1,
    1.9074835e-1,
    1.9074835e-1,
];
const COMBINE_FORAXX_SHO: &[f64] = &[
    9.9562471e1,
    1.0299738e2,
    1.0164553e2,
    1.0000000e0,
    2.4000000e1,
    1.8000000e1,
    2.9154080e-1,
    2.2722107e-1,
    2.2716345e-1,
    1.0000000e0,
    1.0000000e0,
    1.0000000e0,
    1.6079244e-1,
    2.0267820e-1,
    2.0416515e-1,
];
const COMBINE_RGB_BOUNDS: &[f64] = &[
    8.2225182e1,
    9.4104822e1,
    9.5219168e1,
    1.0000000e0,
    2.4000000e1,
    1.8000000e1,
    3.6044863e-1,
    4.9007085e-1,
    4.2288914e-1,
    1.0000000e0,
    1.0000000e0,
    1.0000000e0,
    1.0187767e-1,
    5.1039554e-2,
    2.7958962e-1,
];
const COMBINE_RGB_DISPLAY: &[f64] = &[
    1.0211423e2,
    8.5419818e1,
    6.5073843e1,
    1.0000000e0,
    2.4000000e1,
    1.8000000e1,
    3.8643578e-1,
    3.9349329e-1,
    2.5960705e-1,
    9.4999999e-1,
    7.5999999e-1,
    5.6999999e-1,
    1.5858643e-1,
    7.7943780e-2,
    1.8253492e-1,
];
const COMBINE_SUPER_LRGB: &[f64] = &[
    3.1058643e2,
    3.2691467e2,
    4.6069357e2,
    1.0000000e0,
    2.4000000e1,
    1.8000000e1,
    1.1611513e0,
    1.5787170e0,
    1.3622975e0,
    4.0000000e0,
    4.0000000e0,
    4.0000000e0,
    6.9363832e-1,
    3.4750491e-1,
    1.9035975e0,
];
const COMBINE_MATRIX: &[f64] = &[
    8.9230120e1,
    9.1511547e1,
    9.6464717e1,
    1.0000000e0,
    2.4000000e1,
    1.8000000e1,
    2.7156457e-1,
    1.9999333e-1,
    2.3369338e-1,
    1.0000000e0,
    1.0000000e0,
    1.0000000e0,
    1.4194140e-1,
    1.6832203e-1,
    1.8975976e-1,
];
const COMBINE_FORAXX_SHO_DISPLAY: &[f64] = &[
    8.6211399e1,
    4.7538344e1,
    4.4591856e1,
    1.0000000e0,
    2.4000000e1,
    1.8000000e1,
    1.9564444e-1,
    1.0221745e-1,
    9.9926628e-2,
    5.8500451e-1,
    6.7725003e-1,
    3.8000000e-1,
    1.4591879e-1,
    9.3089581e-2,
    9.2139825e-2,
];
const COMBINE_FORAXX_HOO: &[f64] = &[
    1.0246217e2,
    1.0357173e2,
    1.0184638e2,
    0.0000000e0,
    2.4000000e1,
    1.8000000e1,
    2.2762674e-1,
    2.2719137e-1,
    2.2716345e-1,
    9.9999994e-1,
    9.9999994e-1,
    1.0000000e0,
    1.5835716e-1,
    2.0251034e-1,
    2.0416515e-1,
];

#[test]
fn rgb_compositions_keep_their_output() {
    let (r, g, b) = (
        channel(1, 1.0, true),
        channel(2, 0.8, false),
        channel(3, 0.6, false),
    );
    let options = ColorOptions::default();
    check(
        "COMBINE_RGB",
        &summary(&combine_rgb(&r, &g, &b, &options).unwrap()),
        COMBINE_RGB,
    );
    let none = ColorOptions {
        normalization: ColorNormalization::None,
        ..ColorOptions::default()
    };
    check(
        "COMBINE_RGB_UNNORMALIZED",
        &summary(&combine_rgb(&r, &g, &b, &none).unwrap()),
        COMBINE_RGB_UNNORMALIZED,
    );
    let inscribed = ColorOptions {
        crop: ColorCrop::Inscribed,
        ..ColorOptions::default()
    };
    check(
        "COMBINE_RGB_INSCRIBED",
        &summary(&combine_rgb(&r, &g, &b, &inscribed).unwrap()),
        COMBINE_RGB_INSCRIBED,
    );
    let l = channel(4, 1.2, false);
    check(
        "COMBINE_LRGB",
        &summary(&combine_lrgb(&l, &r, &g, &b, 0.7, &options).unwrap()),
        COMBINE_LRGB,
    );
    check(
        "COMBINE_SUPER_RGB",
        &summary(&combine_super_rgb(&r, &g, &b, &options).unwrap()),
        COMBINE_SUPER_RGB,
    );
    check(
        "COMBINE_SUPER_LRGB",
        &summary(&combine_super_lrgb(&l, &r, &g, &b, &options).unwrap()),
        COMBINE_SUPER_LRGB,
    );
    let bounds = ColorOptions {
        crop: ColorCrop::Bounds,
        ..ColorOptions::default()
    };
    check(
        "COMBINE_RGB_BOUNDS",
        &summary(&combine_rgb(&r, &g, &b, &bounds).unwrap()),
        COMBINE_RGB_BOUNDS,
    );
    let display = ColorOptions {
        normalization: ColorNormalization::None,
        input_transfer: ColorTransfer::DisplayReferred,
        ..ColorOptions::default()
    };
    check(
        "COMBINE_RGB_DISPLAY",
        &summary(&combine_rgb(&r, &g, &b, &display).unwrap()),
        COMBINE_RGB_DISPLAY,
    );
}

#[test]
fn custom_and_display_narrowband_compositions_keep_their_output() {
    let (ha, oiii, sii) = (
        channel(5, 1.0, false),
        channel(6, 0.4, false),
        channel(7, 0.3, true),
    );
    let mix = |ha: f32, oiii: f32, sii: f32| NarrowbandMix { ha, oiii, sii };
    let matrix = NarrowbandMatrix {
        red: mix(0.6, 0.0, 0.4),
        green: mix(0.3, 0.7, 0.0),
        blue: mix(0.0, 0.9, 0.1),
    };
    check(
        "COMBINE_MATRIX",
        &summary(
            &combine_narrowband_matrix(&ha, &oiii, Some(&sii), matrix, &ColorOptions::default())
                .unwrap(),
        ),
        COMBINE_MATRIX,
    );
    let display = ColorOptions {
        normalization: ColorNormalization::None,
        input_transfer: ColorTransfer::DisplayReferred,
        ..ColorOptions::default()
    };
    check(
        "COMBINE_FORAXX_SHO_DISPLAY",
        &summary(
            &combine_narrowband(
                &ha,
                &oiii,
                Some(&sii),
                NarrowbandPalette::ForaxxSho,
                &display,
                &ForaxxOptions::default(),
            )
            .unwrap(),
        ),
        COMBINE_FORAXX_SHO_DISPLAY,
    );
}

#[test]
fn narrowband_compositions_keep_their_output() {
    let (ha, oiii, sii) = (
        channel(5, 1.0, false),
        channel(6, 0.4, false),
        channel(7, 0.3, true),
    );
    let options = ColorOptions::default();
    let plain = ForaxxOptions::default();
    let smoothed = ForaxxOptions {
        mask_smoothing: 1.5,
        ..ForaxxOptions::default()
    };
    let run = |sii: Option<&LinearImage>, palette, foraxx: &ForaxxOptions| {
        summary(&combine_narrowband(&ha, &oiii, sii, palette, &options, foraxx).unwrap())
    };
    check(
        "COMBINE_SHO",
        &run(Some(&sii), NarrowbandPalette::Sho, &plain),
        COMBINE_SHO,
    );
    check(
        "COMBINE_HOO",
        &run(None, NarrowbandPalette::Hoo, &plain),
        COMBINE_HOO,
    );
    check(
        "COMBINE_FORAXX_SHO",
        &run(Some(&sii), NarrowbandPalette::ForaxxSho, &smoothed),
        COMBINE_FORAXX_SHO,
    );
    check(
        "COMBINE_FORAXX_HOO",
        &run(None, NarrowbandPalette::ForaxxHoo, &plain),
        COMBINE_FORAXX_HOO,
    );
}

#[test]
fn narrowband_display_modes_keep_their_output() {
    let mut physical = LinearImage::new(
        1,
        4,
        3,
        vec![
            0.1, 0.05, 0.025, 0.1, 0.05, 0.025, 0.2, 0.1, 0.05, 0.5, 0.2, 0.1,
        ],
    )
    .unwrap();
    seiza_compose::balance_narrowband(&mut physical, &Default::default()).unwrap();
    let ha = LinearImage::new(1, 4, 1, physical.data.iter().step_by(3).copied().collect()).unwrap();
    let oiii = LinearImage::new(
        1,
        4,
        1,
        physical.data.iter().skip(1).step_by(3).copied().collect(),
    )
    .unwrap();
    let sii = LinearImage::new(
        1,
        4,
        1,
        physical.data.iter().skip(2).step_by(3).copied().collect(),
    )
    .unwrap();
    let sums: Vec<f64> = [&ha, &oiii, &sii]
        .iter()
        .map(|image| image.data.iter().map(|value| f64::from(*value)).sum())
        .collect();
    check(
        "NARROWBAND_BALANCE",
        &sums,
        &[9.0000001e-1, 6.5793314e-1, 5.4459879e-1],
    );
    let mut nebula = LinearImage::new(1, 1, 3, vec![0.1, 0.2, 0.3]).unwrap();
    let original = LinearImage::new(1, 1, 3, vec![0.4, 0.5, 0.6]).unwrap();
    let starless = nebula.clone();
    seiza_compose::screen_rgb_stars(&mut nebula, &original, &starless).unwrap();
    check(
        "RGB_STARS",
        &nebula
            .data
            .iter()
            .map(|v| f64::from(*v))
            .collect::<Vec<_>>(),
        &[4.0000004e-1, 5.0000000e-1, 6.0000002e-1],
    );
}

#[test]
fn star_excluded_balance_statistics_keep_their_output() {
    use seiza_compose::{NarrowbandBalanceOptions, balance_narrowband};
    let (n, b) = star_fields();
    let mut data = Vec::new();
    for (n, b) in n.data.iter().zip(&b.data) {
        data.extend_from_slice(&[*n / 1000.0, *b / 2500.0, *n / 2000.0]);
    }
    let mut image = LinearImage::new(n.width, n.height, 3, data).unwrap();
    let report = balance_narrowband(
        &mut image,
        &NarrowbandBalanceOptions {
            star_mask_radius: Some(8.0),
            ..Default::default()
        },
    )
    .unwrap();
    check(
        "STAR_EXCLUDED_BALANCE",
        &[
            report.masked_pixels as f64,
            report.detected_stars as f64,
            report.channels[0].samples as f64,
            report.channels[1].positive_deviation.unwrap(),
        ],
        &[6.3040000e3, 9.6000000e1, 8.9696000e4, 6.5510077e-9],
    );
}

fn rgb_star_reduction_fixture(center_gain: f32) -> (LinearImage, LinearImage, LinearImage) {
    let nebula = LinearImage::new(3, 3, 3, [0.1, 0.2, 0.3].repeat(9)).unwrap();
    let starless = LinearImage::new(3, 3, 3, vec![0.2; 27]).unwrap();
    let mut original = Vec::new();
    for (i, level) in [0.05, 0.2, 0.05, 0.2, 0.8, 0.2, 0.05, 0.2, 0.05]
        .iter()
        .enumerate()
    {
        let level = level * if i == 4 { center_gain } else { 1.0 };
        for color in [1.0, 0.5, 0.25] {
            original.push(1.0 - (1.0 - 0.2) * (1.0 - level * color));
        }
    }
    (
        nebula,
        LinearImage::new(3, 3, 3, original).unwrap(),
        starless,
    )
}

#[test]
fn reduced_rgb_stars_keep_their_output() {
    // The centre of a three by three star at half reduction: its own
    // sample, dimmed by half the core cut of its peak.
    let (mut nebula, original, starless) = rgb_star_reduction_fixture(1.0);
    seiza_compose::screen_rgb_stars_reduced(&mut nebula, &original, &starless, 0.5).unwrap();
    check(
        "RGB_STAR_REDUCTION",
        &nebula.data[12..15]
            .iter()
            .map(|v| f64::from(*v))
            .collect::<Vec<_>>(),
        &[4.6000004e-1, 3.5999995e-1, 3.7000000e-1],
    );
}

#[test]
fn reduced_star_fields_keep_their_output() {
    // Four round stars of different sizes, levels and colors on a flat
    // display sky, reduced by half and in full: the sums of each channel
    // over the field, and how many samples are brighter than the sky by
    // more than 0.05 in red.
    let (width, height) = (64, 64);
    let sky = [0.1_f32, 0.12, 0.15];
    let stars = [
        (16.0_f32, 16.0_f32, 1.5_f32, 0.9_f32, [1.0_f32, 0.7, 0.4]),
        (46.0, 18.0, 3.0, 0.95, [0.8, 0.9, 1.0]),
        (20.0, 46.0, 4.5, 1.0, [1.0, 1.0, 1.0]),
        (48.0, 48.0, 2.0, 0.3, [1.0, 0.5, 0.2]),
    ];
    let mut original = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let mut star = [0.0_f32; 3];
            for (cx, cy, sigma, peak, color) in stars {
                let r2 = (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2);
                let level = peak * (-r2 / (2.0 * sigma * sigma)).exp();
                for c in 0..3 {
                    star[c] = (star[c] + level * color[c]).min(1.0);
                }
            }
            for c in 0..3 {
                original.push(1.0 - (1.0 - sky[c]) * (1.0 - star[c]));
            }
        }
    }
    let starless = LinearImage::new(width, height, 3, sky.repeat(width * height)).unwrap();
    let original = LinearImage::new(width, height, 3, original).unwrap();
    let mut summary = Vec::new();
    for reduction in [0.5, 1.0] {
        let mut nebula = starless.clone();
        seiza_compose::screen_rgb_stars_reduced(&mut nebula, &original, &starless, reduction)
            .unwrap();
        for c in 0..3 {
            summary.push(
                nebula
                    .data
                    .iter()
                    .skip(c)
                    .step_by(3)
                    .map(|v| f64::from(*v))
                    .sum::<f64>(),
            );
        }
        summary.push(
            nebula
                .data
                .iter()
                .step_by(3)
                .filter(|v| **v > sky[0] + 0.05)
                .count() as f64,
        );
    }
    check(
        "RGB_STAR_REDUCTION_FIELD",
        &summary,
        &[
            4.7623171e2,
            5.5559205e2,
            6.7584878e2,
            2.5200000e2,
            4.3981733e2,
            5.2051080e2,
            6.4216880e2,
            1.3600000e2,
        ],
    );
}

#[test]
fn independently_stretched_rgb_stars_keep_their_output() {
    // Baseline recorded on the unchanged MTF implementation at m=1/28;
    // a planted identity curve made this case fail before adding this API.
    let original = LinearImage::new(2, 1, 3, vec![0.001, 0.002, 0.004, 0.01, 0.02, 0.04]).unwrap();
    let zero = LinearImage::new(2, 1, 3, vec![0.0; 6]).unwrap();
    let stars = seiza_compose::stretch_rgb_stars(&original, &zero, 3.0).unwrap();
    let mut nebula = LinearImage::new(2, 1, 3, vec![0.2; 6]).unwrap();
    seiza_compose::screen_rgb_star_layer(&mut nebula, &stars, 0.0).unwrap();
    check(
        "INDEPENDENT_RGB_STAR_STRETCH",
        &nebula
            .data
            .iter()
            .map(|x| f64::from(*x))
            .collect::<Vec<_>>(),
        &[
            0.22105263, 0.24106464, 0.27826087, 0.37142857, 0.48421053, 0.62352941,
        ],
    );
}

/// A star with a clipped core in an orange halo, calibrated and stretched
/// with its clipped map and no plate solution: nothing is calibrated, and
/// the core takes its halo's colour before the stretch.
#[test]
fn a_clipped_core_keeps_its_output_through_calibrate_and_stretch() {
    let (width, height) = (33, 33);
    let mut data = Vec::with_capacity(width * height * 3);
    let mut marks = vec![0.0_f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let distance = (x as f32 - 16.0).hypot(y as f32 - 16.0);
            let jitter = ((x * 31 + y * 17) % 13) as f32 * 1e-4;
            data.extend(if distance <= 3.0 {
                marks[y * width + x] = 1.0;
                [0.90, 1.00, 0.98]
            } else if distance <= 10.0 {
                [0.60 + jitter, 0.45 + jitter, 0.30 + jitter]
            } else {
                [0.010 + jitter, 0.012 + jitter, 0.011 + jitter]
            });
        }
    }
    let image = LinearImage::new(width, height, 3, data).unwrap();
    let map = LinearImage::new(width, height, 1, marks).unwrap();
    let stretch = seiza_stretch::StretchStack::single(seiza_stretch::StretchConfig {
        model: seiza_stretch::StretchModel::AutoMtf(seiza_stretch::StretchParams::default()),
        color_strategy: seiza_stretch::ColorStrategy::Linked,
        max_analysis_samples: 200_000,
    });
    let result = seiza_compose::calibrate_and_stretch(
        image,
        None,
        seiza_compose::GaiaColors::Sources {
            sources: &[],
            epoch: None,
        },
        &seiza_compose::ColorCalibrationOptions::default(),
        &stretch,
        Some(&map),
    )
    .unwrap();
    assert!(result.calibration.calibration().is_none());
    let at = |x: usize, y: usize| {
        let at = (y * width + x) * 3;
        result.image.data[at..at + 3]
            .iter()
            .map(|value| f64::from(*value))
            .collect::<Vec<_>>()
    };
    let actual = [at(16, 16), at(18, 16), at(22, 16), at(2, 2)].concat();
    check("CLIPPED_CORE", &actual, CLIPPED_CORE);
}

const CLIPPED_CORE: &[f64] = &[
    9.9985439e-1,
    9.9312413e-1,
    9.7985303e-1,
    9.9985439e-1,
    9.9312192e-1,
    9.7984320e-1,
    9.8645735e-1,
    9.7546643e-1,
    9.5396519e-1,
    1.4119159e-1,
    2.0957087e-1,
    1.7676449e-1,
];

/// A one-shot-color stack of two lines as an IMX571 records them, over a
/// sky per plane, with a jitter that stands for noise.
fn dual_band_stack() -> LinearImage {
    let (width, height) = (24, 18);
    let ha = seiza_compose::LineResponse::IMX571_HA;
    let oiii = seiza_compose::LineResponse::IMX571_OIII;
    let mut data = Vec::new();
    for index in 0..width * height {
        let (x, y) = ((index % width) as f64, (index / width) as f64);
        let (h, o) = (40.0 * x, 30.0 * y);
        let jitter = |seed: u32| {
            let mut mixed = (index as u32 * 3 + seed).wrapping_mul(2_654_435_761);
            mixed ^= mixed >> 15;
            mixed = mixed.wrapping_mul(2_246_822_519);
            mixed ^= mixed >> 13;
            f64::from(mixed % 1000) / 100.0
        };
        data.push((500.0 + h * ha.red + o * oiii.red + jitter(1)) as f32);
        data.push((700.0 + h * ha.green + o * oiii.green + 0.6 * jitter(2)) as f32);
        data.push((400.0 + h * ha.blue + o * oiii.blue + 1.4 * jitter(3)) as f32);
    }
    data[3 * (width + 1) + 2] = f32::NAN;
    LinearImage::new(width, height, 3, data).unwrap()
}

/// A mono image's sum over covered pixels, its uncovered pixels and two of
/// its pixels.
fn mono_summary(image: &LinearImage) -> Vec<f64> {
    let covered = image.data.iter().filter(|value| value.is_finite());
    vec![
        covered.clone().map(|value| f64::from(*value)).sum(),
        (image.data.len() - covered.count()) as f64,
        f64::from(image.data[9 * image.width + 12]),
        f64::from(image.data[3 * image.width + 4]),
    ]
}

#[test]
fn one_shot_color_channel_stacks_keep_their_output() {
    // A planted change to the noise weighting, every plane weighted alike,
    // made the UNMIX_LINES case fail.
    let stack = dual_band_stack();
    let planes = seiza_compose::split_rgb(&stack).unwrap();
    let split: Vec<f64> = planes.iter().flat_map(mono_summary).collect();
    check("SPLIT_RGB", &split, SPLIT_RGB);
    let unmix = seiza_compose::unmix_lines(
        &stack,
        &[
            seiza_compose::LineResponse::IMX571_HA,
            seiza_compose::LineResponse::IMX571_OIII,
        ],
        &seiza_compose::LineUnmixOptions::default(),
    )
    .unwrap();
    let mut lines: Vec<f64> = unmix.lines.iter().flat_map(mono_summary).collect();
    lines.extend(unmix.report.weights.iter().flatten());
    lines.extend(unmix.report.noise);
    lines.extend(unmix.report.line_sky.iter());
    check("UNMIX_LINES", &lines, UNMIX_LINES);
}

const SPLIT_RGB: &[f64] = &[
    4.2184417e5,
    0.0000000e0,
    9.9295001e2,
    6.6506000e2,
    4.3571550e5,
    0.0000000e0,
    1.0264600e3,
    8.1229199e2,
    2.5855848e5,
    1.0000000e0,
    6.1198798e2,
    4.7116199e2,
];
const UNMIX_LINES: &[f64] = &[
    4.2128323e5,
    1.0000000e0,
    9.9221375e2,
    6.7239813e2,
    4.3528238e5,
    1.0000000e0,
    1.0256523e3,
    8.4617767e2,
    1.0049771e0,
    -4.3004526e-2,
    -3.5229268e-3,
    -1.1060776e-1,
    9.5075337e-1,
    8.6069814e-2,
    3.4176525e0,
    1.7863780e0,
    4.7112695e0,
    9.8396002e2,
    1.0092820e3,
];

#[test]
fn a_comet_composite_keeps_its_output() {
    // A coma over a sloping sky, a starless image a little below it, and a
    // star layer that climbs along x.
    let (width, height) = (48, 32);
    let pixels = || (0..width * height).map(|at| ((at % width) as f32, (at / width) as f32));
    let image = |data: Vec<f32>| LinearImage::new(width, height, 1, data).unwrap();
    let comet = image(
        pixels()
            .map(|(x, y)| 100.0 + 0.5 * x + 400.0 / (1.0 + (x - 34.0).hypot(y - 16.0)))
            .collect(),
    );
    let starless = image(comet.data.iter().map(|value| 0.9 * value).collect());
    let stars = image(pixels().map(|(x, y)| 2.0 * x + y).collect());
    let layers = seiza_compose::CometLayers {
        nucleus: (34.0, 16.0),
        path: vec![(8.0, 10.0), (14.0, 20.0)],
        head_radius: 6.0,
        path_radius: 4.0,
    };
    let picture = seiza_compose::compose_comet(&comet, &starless, &stars, &layers).unwrap();
    let summary: Vec<f64> = [16, 12]
        .into_iter()
        .flat_map(|y| (0..width).step_by(4).map(move |x| y * width + x))
        .map(|at| f64::from(picture.data[at]))
        .collect();
    check(
        "COMET_COMPOSITE",
        &summary,
        &[
            1.1628571e2,
            1.2741290e2,
            1.0693333e2,
            1.1105217e2,
            1.1614736e2,
            1.7900000e2,
            1.9752727e2,
            2.4314285e2,
            3.2933331e2,
            3.3933331e2,
            2.7314285e2,
            2.4652727e2,
            1.1221726e2,
            1.0613174e2,
            1.0678396e2,
            1.1081051e2,
            1.5882948e2,
            1.7413591e2,
            1.9138539e2,
            2.2490015e2,
            2.6509760e2,
            2.7509760e2,
            2.5468573e2,
            2.4038539e2,
        ],
    );
}

/// A field of 90 stars on a tinted sky whose colours follow the Chroma RGB
/// filters on an IMX571, through a camera that scales red by 0.55 and blue
/// by 1.7.
fn spectral_star_field() -> (LinearImage, Vec<seiza_compose::ColorReferenceStar>) {
    let model = seiza_compose::spectral::SpectralModel::chroma_rgb_imx571();
    let scale = [0.55, 1.0, 1.7];
    let (width, height) = (1000, 800);
    let sky = [120.0_f32, 100.0, 90.0];
    let mut data: Vec<f32> = (0..width * height * 3)
        .map(|index| sky[index % 3] + ((index * 7919) % 13) as f32 * 0.3)
        .collect();
    let mut stars = Vec::new();
    for index in 0..90 {
        let x = 25.0 + ((index * 7919) % 950) as f64 + (index % 7) as f64 * 0.13;
        let y = 25.0 + ((index * 6271) % 750) as f64 + (index % 5) as f64 * 0.17;
        let bp_rp = 0.1 + 2.2 * ((index * 37) % 90) as f32 / 90.0;
        let g = 9.0 + ((index * 13) % 40) as f32 / 10.0;
        let flux = 2.0e5 * 10f64.powf(-0.4 * f64::from(g - 9.0));
        let colors = model.star_colors(f64::from(bp_rp));
        let ratios = [
            scale[0] * 10f64.powf(-0.4 * colors[0]),
            scale[1],
            scale[2] * 10f64.powf(-0.4 * colors[1]),
        ];
        let sigma = 1.5_f64;
        for py in (y as usize).saturating_sub(10)..(y as usize + 11).min(height) {
            for px in (x as usize).saturating_sub(10)..(x as usize + 11).min(width) {
                let r2 = (px as f64 - x).powi(2) + (py as f64 - y).powi(2);
                let profile = (-r2 / (2.0 * sigma * sigma)).exp()
                    / (2.0 * std::f64::consts::PI * sigma * sigma);
                for channel in 0..3 {
                    data[(py * width + px) * 3 + channel] +=
                        (flux * ratios[channel] * profile) as f32;
                }
            }
        }
        stars.push(seiza_compose::ColorReferenceStar {
            x,
            y,
            g,
            bp_rp: Some(bp_rp),
            source_id: None,
        });
    }
    (LinearImage::new(width, height, 3, data).unwrap(), stars)
}

/// A spectral calibration of [`spectral_star_field`] through `model`: its
/// gains and offsets, then the calibrated image's channel sums and the
/// pixels at the centres of three stars.
fn spectral_calibration_summary(model: seiza_compose::spectral::SpectralModel) -> Vec<f64> {
    let (mut image, stars) = spectral_star_field();
    let options = seiza_compose::ColorCalibrationOptions {
        spectral: Some(model),
        ..seiza_compose::ColorCalibrationOptions::default()
    };
    let calibration = seiza_compose::calibrate_color(&image, &stars, &options).unwrap();
    calibration.apply(&mut image).unwrap();
    let mut out: Vec<f64> = calibration
        .gains
        .iter()
        .chain(&calibration.offsets)
        .map(|value| f64::from(*value))
        .collect();
    let mut sums = [0.0_f64; 3];
    for pixel in image.data.chunks(3) {
        for (sum, value) in sums.iter_mut().zip(pixel) {
            *sum += f64::from(*value);
        }
    }
    out.extend(sums);
    for star in [&stars[0], &stars[17], &stars[44]] {
        let at = ((star.y.round() as usize) * image.width + star.x.round() as usize) * 3;
        out.extend(image.data[at..at + 3].iter().map(|value| f64::from(*value)));
    }
    out
}

#[test]
fn a_spectral_calibration_in_camera_channels_keeps_its_output() {
    let summary =
        spectral_calibration_summary(seiza_compose::spectral::SpectralModel::chroma_rgb_imx571());
    check("SPECTRAL_CALIBRATION", &summary, SPECTRAL_CALIBRATION);
}

#[test]
fn a_spectral_calibration_into_rec2020_keeps_its_output() {
    let mut model = seiza_compose::spectral::SpectralModel::chroma_rgb_imx571();
    model.space = Some(seiza_compose::space::WorkingSpace::Rec2020);
    let summary = spectral_calibration_summary(model);
    // The gains and offsets are the camera's, as without a space.
    check(
        "SPECTRAL_CALIBRATION_GAINS",
        &summary[..6],
        &SPECTRAL_CALIBRATION[..6],
    );
    check(
        "SPECTRAL_CALIBRATION_REC2020",
        &summary,
        SPECTRAL_CALIBRATION_REC2020,
    );
}

const SPECTRAL_CALIBRATION_REC2020: &[f64] = &[
    2.1331728e0,
    1.0000000e0,
    6.4490378e-1,
    -1.5768048e2,
    0.0000000e0,
    4.2491302e1,
    8.7502135e7,
    8.6463748e7,
    8.5542919e7,
    1.1424486e4,
    1.3798067e4,
    2.0065084e4,
    3.5199426e3,
    2.1788860e3,
    9.2495648e2,
    3.9217310e3,
    4.5069209e3,
    5.9260195e3,
];

const SPECTRAL_CALIBRATION: &[f64] = &[
    2.1331728e0,
    1.0000000e0,
    6.4490378e-1,
    -1.5768048e2,
    0.0000000e0,
    4.2491302e1,
    8.7904004e7,
    8.6349402e7,
    8.5618098e7,
    1.0623574e4,
    1.4247706e4,
    1.9526844e4,
    4.0371228e3,
    2.0282783e3,
    1.0277440e3,
    3.7207090e3,
    4.6120776e3,
    5.8044111e3,
];

#[test]
fn dr4_catalog_selection_uses_the_observation_epoch() {
    use seiza::catalog::gaia_dr4::GaiaDr4Catalog;
    use seiza_compose::{
        ColorCalibrationOptions, ColorCalibrationOutcome, ColorCalibrationSkipReason, GaiaColors,
        calibrate_color_image, gaia_dr4_cells,
    };

    let (width, height) = (144, 112);
    let wcs = seiza::Wcs {
        crval: (0.0, 0.075),
        crpix: (71.5, 55.5),
        cd: [[-1.0 / 3600.0, 0.0], [0.0, 1.0 / 3600.0]],
        sip: None,
    };
    let nominal = gaia_dr4_cells(&wcs, width, height, None);
    let [cell] = nominal.as_slice() else {
        panic!("expected one sky cell, found {nominal:?}");
    };
    let padded = gaia_dr4_cells(&wcs, width, height, Some(2026.0));
    assert!(padded.len() > 1 && padded.contains(cell), "{padded:?}");
    assert!(gaia_dr4_cells(&wcs, width, height, Some(f64::NAN)).is_empty());

    let mut file = tempfile::NamedTempFile::new().unwrap();
    GaiaDr4Catalog::write_cell(file.as_file_mut(), *cell, 20.0, Vec::new()).unwrap();
    let catalog = GaiaDr4Catalog::open(file.path()).unwrap();
    let mut image = LinearImage::new(width, height, 3, vec![0.0; width * height * 3]).unwrap();
    for (observation_epoch, reason) in [
        (None, ColorCalibrationSkipReason::NoStars),
        (Some(2026.0), ColorCalibrationSkipReason::NoCatalog),
    ] {
        let options = ColorCalibrationOptions {
            observation_epoch,
            ..Default::default()
        };
        let outcome = calibrate_color_image(
            &mut image,
            Some(&wcs),
            GaiaColors::Dr4Catalog(&catalog),
            &options,
        );
        let ColorCalibrationOutcome::Skipped(skip) = outcome else {
            panic!("{outcome:?}");
        };
        assert_eq!(skip.reason, reason, "{}", skip.detail);
    }
}

#[test]
fn faint_stars_keep_their_spectral_color_calibration() {
    use seiza::catalog::gaia_dr4::{GaiaDr4Catalog, GaiaDr4Cone, GaiaDr4Spectrum, GaiaDr4Star};
    use seiza_compose::spectral::{SampledSpectrum, SpectralModel};
    use seiza_compose::{
        ColorCalibrationOptions, GaiaColorSource, GaiaColorUse, GaiaColors, calibrate_color_image,
    };

    let (width, height) = (144, 112);
    let wcs = seiza::Wcs {
        crval: (30.0, 10.0),
        crpix: (72.0, 56.0),
        cd: [[-1.0 / 3600.0, 0.0], [0.0, 1.0 / 3600.0]],
        sip: None,
    };
    // The image lies inside one published sky cell, and the same image at
    // that cell's southern vertex, (0, 0), touches several.
    let cells = seiza_compose::gaia_dr4_cells(&wcs, width, height, None);
    assert_eq!(cells.len(), 1, "{cells:?}");
    assert_eq!(cells[0].order, 3);
    let at_a_vertex = seiza::Wcs {
        crval: (0.0, 0.0),
        ..wcs.clone()
    };
    let touched = seiza_compose::gaia_dr4_cells(&at_a_vertex, width, height, None);
    assert!(touched.len() > 1, "{touched:?}");
    let model = SpectralModel::chroma_rgb_imx571();
    let wavelengths = (0..73).map(|i| 330.0 + i as f32 * 10.0).collect::<Vec<_>>();
    let mut pixels = [11.0_f32, 14.0, 16.0].repeat(width * height);
    let mut sources = Vec::new();
    let mut spectra = Vec::new();
    for i in 0..16 {
        let x = 20 + (i % 4) * 32;
        let y = 18 + (i / 4) * 24;
        let color = 0.35 + i as f32 * 0.08;
        let flux = wavelengths
            .iter()
            .map(|nm| 0.9 + color * (nm - 550.0) / 1_000.0)
            .collect::<Vec<_>>();
        let spectrum = SampledSpectrum::new(&wavelengths, &flux).unwrap();
        let [red, blue] = model.spectrum_colors(&spectrum, f64::from(color));
        let intensity = 800.0 * 10.0_f64.powf(-0.4 * i as f64 / 30.0);
        let heights = [
            intensity * 0.7 * 10.0_f64.powf(-0.4 * red),
            intensity,
            intensity * 1.4 * 10.0_f64.powf(-0.4 * blue),
        ];
        for py in y - 7..=y + 7 {
            for px in x - 7..=x + 7 {
                let r2 = (px as f64 - x as f64).powi(2) + (py as f64 - y as f64).powi(2);
                for (k, peak) in heights.iter().enumerate() {
                    pixels[(py * width + px) * 3 + k] += (peak * (-r2 / 4.5).exp()) as f32;
                }
            }
        }
        let (ra, dec) = wcs.pixel_to_world(x as f64, y as f64);
        let source_id = i as i64 + 1;
        sources.push(GaiaColorSource {
            ra,
            dec,
            pmra: None,
            pmdec: None,
            g: 19.5 + i as f32 / 30.0,
            bp_rp: Some(color),
            ruwe: Some(1.0),
            source_id: Some(source_id),
        });
        spectra.push((source_id, None, spectrum));
    }
    let image = LinearImage::new(width, height, 3, pixels).unwrap();
    let dry_rows: Vec<_> = sources
        .iter()
        .zip(&spectra)
        .map(|(source, (_, _, spectrum))| GaiaDr4Star {
            source_id: source.source_id.unwrap() as u64,
            ra: source.ra,
            dec: source.dec,
            g: source.g,
            bp: source.bp_rp,
            rp: Some(0.0),
            ruwe: source.ruwe,
            pmra: None,
            pmdec: None,
            parallax_mas: None,
            parallax_error_mas: None,
            g_flux_over_error: None,
            bp_flux_over_error: None,
            rp_flux_over_error: None,
            gsp_phot_distance: None,
            xp: Some(GaiaDr4Spectrum {
                flux: spectrum
                    .points()
                    .iter()
                    .map(|(_, flux)| Some(*flux))
                    .collect(),
                flux_error: vec![Some(0.001); wavelengths.len()],
            }),
        })
        .collect();
    // The uncertainty-weighted case has a red-channel error on two clean
    // stars whose catalog colors also have much larger errors.
    let mut noisy_rows: Vec<GaiaDr4Star> = dry_rows.clone();
    let mut noisy_image = image.clone();
    for (i, row) in noisy_rows.iter_mut().enumerate() {
        row.bp_flux_over_error = Some(if i == 10 || i == 12 { 4.0 } else { 400.0 });
        row.rp_flux_over_error = Some(300.0);
        let (x, y) = (20 + i % 4 * 32, 18 + i / 4 * 24);
        let factor = if i == 10 || i == 12 {
            1.12
        } else {
            1.0 + (i % 5) as f32 * 0.012
        };
        for py in y - 6..=y + 6 {
            for px in x - 6..=x + 6 {
                let sample = &mut noisy_image.data[(py * width + px) * 3];
                *sample = 11.0 + (*sample - 11.0) * factor;
            }
        }
    }
    // Measured spectra distinguish two stars with the same catalog color.
    // The second spectrum is too noisy for these filters, and a third star
    // moves onto its patch ten years after the DR4 reference epoch.
    let mut tint_rows = dry_rows[..3].to_vec();
    tint_rows[1].bp = tint_rows[0].bp;
    tint_rows[1]
        .xp
        .as_mut()
        .unwrap()
        .flux_error
        .fill(Some(100.0));
    tint_rows[2].pmra = Some(1000.0);
    tint_rows[2].xp = None;
    let mut tint_file = tempfile::NamedTempFile::new().unwrap();
    let scope = GaiaDr4Cone {
        ra: 30.0,
        dec: 10.0,
        radius_deg: 0.1,
        max_mag: 20.0,
    };
    GaiaDr4Catalog::write_regional(tint_file.as_file_mut(), scope, tint_rows).unwrap();
    let tint_catalog = GaiaDr4Catalog::open(tint_file.path()).unwrap();
    let mut plane = vec![0.0; width * height];
    for x in [20, 52, 74] {
        for dx in 0..3 {
            plane[18 * width + x + dx] = 1.0;
        }
    }
    let patches = seiza_compose::StarPatches::find_linear(&plane, width, height);
    let (tints, counts) = seiza_compose::StarTints::from_dr4(
        &patches,
        &tint_catalog,
        &wcs,
        &model,
        0.82,
        Some(2027.5),
    )
    .unwrap();
    assert_eq!(counts, [1, 2]);
    let rendered = tints
        .color(
            &patches,
            &plane,
            1.0,
            seiza_compose::TintChange::HueAndBrightness,
        )
        .unwrap();
    let at = |x: usize| &rendered.data[(18 * width + x) * 3..(18 * width + x + 1) * 3];
    let expected = model
        .star_rgb(f64::from(sources[0].bp_rp.unwrap()), 0.82)
        .unwrap();
    for (actual, expected) in at(52).iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-5);
    }
    assert!(at(20).iter().zip(at(52)).any(|(a, b)| (a - b).abs() > 0.01));
    let space = seiza_compose::space::WorkingSpace::Rec2020;
    let wide_model = SpectralModel {
        space: Some(space),
        ..model.clone()
    };
    let wide_matrix = model.camera_matrix(0.82).unwrap().to_space(space);
    let (wide_tints, wide_counts) = seiza_compose::StarTints::from_dr4(
        &patches,
        &tint_catalog,
        &wcs,
        &wide_model,
        0.82,
        Some(2027.5),
    )
    .unwrap();
    assert_eq!(wide_counts, counts);
    let wide_rendered = wide_tints
        .color(
            &patches,
            &plane,
            1.0,
            seiza_compose::TintChange::HueAndBrightness,
        )
        .unwrap();
    for x in [20, 52] {
        let mut expected = <[f32; 3]>::try_from(at(x)).unwrap();
        seiza_compose::apply_color_matrix(&mut expected, wide_matrix, space).unwrap();
        let peak = expected.into_iter().fold(0.0_f32, f32::max);
        let start = (18 * width + x) * 3;
        for (actual, expected) in wide_rendered.data[start..start + 3].iter().zip(expected) {
            assert!((actual - expected / peak).abs() < 1e-5, "star at x={x}");
        }
    }
    assert_eq!(
        seiza_compose::StarTints::from_dr4(&patches, &tint_catalog, &wcs, &model, 0.82, None)
            .unwrap()
            .1,
        [1, 1]
    );
    // Give the stars motion large enough to move their positions outside the
    // match radius between the DR3 and DR4 reference epochs.
    const PM_DEC: f64 = 1_500.0;
    let bare_rows: Vec<GaiaDr4Star> = dry_rows
        .iter()
        .cloned()
        .map(|mut row| {
            row.pmdec = Some(PM_DEC);
            row.xp = None;
            row
        })
        .collect();
    let positioned: seiza_compose::GaiaSpectra = spectra
        .iter()
        .zip(&bare_rows)
        .map(|((id, _, spectrum), row)| {
            let dr3_dec = row.dec - (GaiaDr4Star::EPOCH - 2016.0) * PM_DEC / 3.6e6;
            (id + 1000, Some((row.ra, dr3_dec)), spectrum.clone())
        })
        .collect();
    let mut file = tempfile::NamedTempFile::new().unwrap();
    GaiaDr4Catalog::write_regional(
        file.as_file_mut(),
        GaiaDr4Cone {
            ra: 30.0,
            dec: 10.0,
            radius_deg: 0.1,
            max_mag: 20.0,
        },
        dry_rows,
    )
    .unwrap();
    let catalog = GaiaDr4Catalog::open(file.path()).unwrap();
    let placed_from_sources = GaiaColors::Sources {
        sources: &sources,
        epoch: None,
    };
    for colors in [GaiaColorUse::Show, GaiaColorUse::Calibrate] {
        let mut expected = placed_from_sources
            .stars_on(&wcs, width, height, colors)
            .unwrap();
        let mut placed = GaiaColors::CatalogPath(Some(file.path()))
            .stars_on(&wcs, width, height, colors)
            .unwrap();
        expected.sort_by_key(|star| star.source_id);
        placed.sort_by_key(|star| star.source_id);
        assert_eq!(placed, expected);
    }
    let options = ColorCalibrationOptions {
        calibrator_max_g: Some(20.0),
        aperture_radius: Some(4.0),
        minimum_stars: 8,
        spectral: Some(model),
        star_spectra: std::sync::Arc::new(spectra.into_iter().collect()),
        ..ColorCalibrationOptions::default()
    };
    let wide_options = ColorCalibrationOptions {
        spectral: Some(wide_model),
        ..options.clone()
    };
    let mut wide_image = image.clone();
    let result = calibrate_color_image(
        &mut wide_image,
        Some(&wcs),
        GaiaColors::Dr4Catalog(&catalog),
        &wide_options,
    );
    let wide_fit = result.calibration().unwrap_or_else(|| panic!("{result:?}"));
    assert_eq!(wide_fit.space, Some(space));
    let wide_matrix = wide_options
        .spectral
        .as_ref()
        .unwrap()
        .camera_matrix(f64::from(wide_options.white_bp_rp))
        .unwrap()
        .to_space(space);
    assert_eq!(wide_fit.matrix, Some(wide_matrix));
    let mut noisy_file = tempfile::NamedTempFile::new().unwrap();
    GaiaDr4Catalog::write_regional(noisy_file.as_file_mut(), catalog.coverage(), noisy_rows)
        .unwrap();
    let noisy_options = ColorCalibrationOptions {
        minimum_stars: 4,
        rejection_sigma: 8.0,
        ..options.clone()
    };
    let result = calibrate_color_image(
        &mut noisy_image,
        Some(&wcs),
        GaiaColors::CatalogPath(Some(noisy_file.path())),
        &noisy_options,
    );
    let fit = result.calibration().unwrap_or_else(|| panic!("{result:?}"));
    check(
        "DR4_NOISY_COLOR",
        &[f64::from(fit.gains[0]), f64::from(fit.gains[2])],
        DR4_NOISY_COLOR,
    );
    for gaia in [
        GaiaColors::Sources {
            sources: &sources,
            epoch: None,
        },
        GaiaColors::Dr4Catalog(&catalog),
        GaiaColors::CatalogPath(Some(file.path())),
    ] {
        let mut image = image.clone();
        let result = calibrate_color_image(&mut image, Some(&wcs), gaia, &options);
        let fit = result.calibration().unwrap_or_else(|| panic!("{result:?}"));
        let output = [
            f64::from(fit.gains[0]),
            f64::from(fit.gains[2]),
            fit.stars_with_spectra as f64,
            f64::from(image.data[0]),
            f64::from(image.data[1]),
            f64::from(image.data[2]),
        ];
        check("FAINT_SPECTRAL_COLOR", &output, FAINT_SPECTRAL_COLOR);
        assert_eq!(wide_fit.stars_with_spectra, fit.stars_with_spectra);
        seiza_compose::apply_color_matrix(&mut image.data, wide_matrix, space).unwrap();
        assert!(
            image
                .data
                .iter()
                .zip(&wide_image.data)
                .all(|(a, b)| (a - b).abs() < 1e-3)
        );
    }
    // A catalog with no spectra takes the spectra given with the options,
    // by source ID or by position, and fits as it does from its own.
    let mut bare_file = tempfile::NamedTempFile::new().unwrap();
    GaiaDr4Catalog::write_regional(bare_file.as_file_mut(), catalog.coverage(), bare_rows).unwrap();
    let bare = GaiaDr4Catalog::open(bare_file.path()).unwrap();
    for given in [
        std::sync::Arc::clone(&options.star_spectra),
        std::sync::Arc::new(positioned),
    ] {
        let mut image = image.clone();
        let options = ColorCalibrationOptions {
            star_spectra: given,
            ..options.clone()
        };
        let result = calibrate_color_image(
            &mut image,
            Some(&wcs),
            GaiaColors::Dr4Catalog(&bare),
            &options,
        );
        let fit = result.calibration().unwrap_or_else(|| panic!("{result:?}"));
        check(
            "FAINT_SPECTRAL_COLOR",
            &[
                f64::from(fit.gains[0]),
                f64::from(fit.gains[2]),
                fit.stars_with_spectra as f64,
            ],
            &FAINT_SPECTRAL_COLOR[..3],
        );
    }
    // With none given, every star is predicted from its color alone.
    let mut image = image.clone();
    let alone = ColorCalibrationOptions {
        star_spectra: Default::default(),
        ..options.clone()
    };
    let result = calibrate_color_image(
        &mut image,
        Some(&wcs),
        GaiaColors::Dr4Catalog(&bare),
        &alone,
    );
    let fit = result.calibration().unwrap_or_else(|| panic!("{result:?}"));
    assert_eq!(fit.stars_with_spectra, 0);
}

const FAINT_SPECTRAL_COLOR: &[f64] = &[
    1.6761497e0,
    7.8317040e-1,
    8.0000000e0,
    1.4000000e1,
    1.4000000e1,
    1.4000000e1,
];

const DR4_NOISY_COLOR: &[f64] = &[1.6371460e0, 7.8317040e-1];
