//! The bright-star guard. A stacked-star PSF is least true in a bright
//! star's halo, where its core was clipped and filled and its wings were
//! cut off, and target-PSF fusion, which divides by the PSF at each
//! frequency, turns that error into rings. Around the brightest stars the
//! output falls back to the weighted mean, which has no gain at any
//! frequency and is nearly as sharp, so the switch does not show in their
//! size.

use super::support::{median_in_place, ramp};
use rayon::prelude::*;

/// How much of a fused image the guard gives to the weighted mean, from 0
/// (none) to 1 (all), per pixel; and the stars it guarded.
pub(crate) struct Guard {
    pub(crate) mask: Vec<f32>,
    pub(crate) stars: usize,
}

/// A guard around the brightest `fraction` of the stars found in
/// `luminance` (the weighted mean's, channels averaged; non-finite where no
/// input has data), at least ten. A star `a` times as bright at its peak as
/// the faintest guarded one is guarded within `fwhm · (4 + 15 log10 a)`
/// pixels, and the guard falls off as a raised cosine to twice that.
pub(crate) fn guard(
    luminance: &[f32],
    width: usize,
    height: usize,
    fwhm: f64,
    fraction: f64,
) -> Guard {
    let mut plane = luminance.to_vec();
    let fill = {
        let mut sample: Vec<f32> = plane.iter().step_by(7).copied().collect();
        median_in_place(&mut sample)
    };
    for value in &mut plane {
        if !value.is_finite() {
            *value = if fill.is_finite() { fill } else { 0.0 };
        }
    }
    let config = seiza::DetectConfig {
        sigma: 10.0,
        // Every star: the guarded share is of all of them, so a capped
        // count would guard fewer of a large frame's stars than of a crop's.
        max_stars: usize::MAX,
        // Bright stars merged with a neighbour, and the largest halos, are
        // the ones that ring most: guard them whatever their shape.
        max_elongation: f32::INFINITY,
        max_area: u32::MAX,
        ignore_border: 0,
        ..seiza::DetectConfig::default()
    };
    let mut stars = seiza::detect_stars_luma_f32(&plane, width as u32, height as u32, &config);
    stars.retain(|s| s.peak.is_finite() && s.peak > 0.0);
    if stars.is_empty() {
        return Guard {
            mask: vec![0.0; width * height],
            stars: 0,
        };
    }
    stars.sort_by(|a, b| b.peak.total_cmp(&a.peak));
    let count = ((stars.len() as f64 * fraction).ceil() as usize)
        .max(10)
        .min(stars.len());
    let bright = &stars[..count];
    let threshold = f64::from(bright[count - 1].peak);
    let mut mask = vec![0.0_f32; width * height];
    let disks: Vec<(f64, f64, f64)> = bright
        .iter()
        .map(|s| {
            let ratio = (f64::from(s.peak) / threshold).max(1.0);
            (s.x, s.y, fwhm * (4.0 + 15.0 * ratio.log10()))
        })
        .collect();
    mask.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        for &(cx, cy, radius) in &disks {
            let reach = 2.0 * radius;
            if (y as f64 - cy).abs() > reach {
                continue;
            }
            let x0 = (cx - reach).floor().max(0.0) as usize;
            let x1 = ((cx + reach).ceil() as usize + 1).min(width);
            for (x, value) in row.iter_mut().enumerate().take(x1).skip(x0) {
                let d = (x as f64 - cx).hypot(y as f64 - cy);
                let m = ramp(((reach - d) / radius) as f32);
                *value = value.max(m);
            }
        }
    });
    Guard { mask, stars: count }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_share_is_of_every_star_however_many() {
        // 2240 × 2240 pixels, a star every 14: 25 600 stars, of peaks
        // spread over two decades.
        let (width, height, step) = (2240, 2240, 14);
        let mut plane = vec![10.0_f32; width * height];
        let mut count = 0;
        for cy in (step / 2..height).step_by(step) {
            for cx in (step / 2..width).step_by(step) {
                let peak = 100.0 * 100.0_f32.powf(((count * 7919) % 1000) as f32 / 1000.0);
                for y in cy - 3..=cy + 3 {
                    for x in cx - 3..=cx + 3 {
                        let r2 =
                            ((x as f32 - cx as f32).powi(2) + (y as f32 - cy as f32).powi(2)) / 2.0;
                        plane[y * width + x] += peak * (-r2).exp();
                    }
                }
                count += 1;
            }
        }
        let guarded = guard(&plane, width, height, 2.5, 0.02);
        assert!(count > 20_000);
        let expected = (count as f64 * 0.02).ceil() as usize;
        assert!(
            guarded.stars.abs_diff(expected) <= expected / 20,
            "{} of {count} stars guarded, not {expected}",
            guarded.stars
        );
    }
}
