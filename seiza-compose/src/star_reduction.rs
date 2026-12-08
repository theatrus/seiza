//! Display star reduction: each star drawn again smaller about its center.
//!
//! A star is a connected patch of the brightest star channel above a floor
//! set from the layer's own background. Reduction redraws each patch from
//! its own samples, scaled toward its center, so a star keeps its profile
//! and the colors of its core and glow while it shrinks and its outer glow
//! goes. Each star then dims by its peak, so bright cores come down more
//! than faint stars. Samples below the floor fade out, which removes the
//! faintest stars at full reduction.
//!
//! This changes how stars look on a display layer. It is not a linear or
//! photometric operation.

use rayon::prelude::*;

/// The lowest floor a sample must pass to be part of a star.
const LEAST_FLOOR: f32 = 0.02;
/// How many background deviations above the background median the floor is
/// at least.
const FLOOR_SIGMAS: f32 = 5.0;
/// How far below a linear star plane's brightest sample a sample can be and
/// still be part of a star: [`StarPatches::find_linear`].
const LINEAR_RANGE: f32 = 4096.0;
/// How many times smaller a star is drawn at full reduction.
const FULL_SHRINK: f32 = 2.0;
/// The share of a full-brightness star's level taken off at full
/// reduction; fainter stars lose less, by the square of their peak.
const FULL_CORE_CUT: f32 = 0.3;
/// The most samples a patch can cover and still be redrawn. A larger patch
/// is more likely nebulosity left in the star layer than one star, and is
/// left as it is.
const LARGEST_STAR: usize = 40_000;

/// One star found by [`StarPatches::find`].
#[derive(Clone, Debug)]
struct Patch {
    /// The center, weighted by the square of the level.
    center: [f32; 2],
    /// The brightest level.
    peak: f32,
    /// How many samples the patch covers.
    area: usize,
}

/// The stars of a display star layer, found once from its brightest
/// channel so that every channel is reduced with the same patches and
/// keeps its color.
#[derive(Clone, Debug)]
pub struct StarPatches {
    width: usize,
    height: usize,
    /// The patch of each sample, counted from 1; 0 for none.
    labels: Vec<u32>,
    patches: Vec<Patch>,
}

impl StarPatches {
    /// Find the stars of `brightest`, the largest star channel at each
    /// sample, a plane `width` by `height`, row by row, in [0, 1]. A
    /// non-finite sample belongs to no star.
    pub fn find(brightest: &[f32], width: usize, height: usize) -> Self {
        Self::find_above(brightest, width, height, star_floor(brightest))
    }

    /// Find the stars of a linear star plane, such as the stars a star
    /// removal took out of a stack, in any unit. A sample is part of a star
    /// when it is [`FLOOR_SIGMAS`] background deviations above the
    /// background median, and at least 1/[`LINEAR_RANGE`] of the plane's
    /// brightest sample: a plane with a background of exact zeros has no
    /// deviation to measure. A non-finite sample belongs to no star.
    pub fn find_linear(stars: &[f32], width: usize, height: usize) -> Self {
        let peak = stars
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .fold(0.0_f32, f32::max);
        let floor = background_floor(stars).max(peak / LINEAR_RANGE);
        Self::find_above(stars, width, height, floor)
    }

    /// The connected patches of `brightest` above `floor`.
    fn find_above(brightest: &[f32], width: usize, height: usize, floor: f32) -> Self {
        assert_eq!(
            brightest.len(),
            width * height,
            "a plane of width by height"
        );
        let lit = |at: usize| brightest[at].is_finite() && brightest[at] > floor;
        let mut labels = vec![0_u32; brightest.len()];
        let mut patches = Vec::new();
        let mut queue = Vec::new();
        for start in 0..brightest.len() {
            if labels[start] != 0 || !lit(start) {
                continue;
            }
            let label = patches.len() as u32 + 1;
            labels[start] = label;
            queue.push(start);
            let (mut sum_x, mut sum_y, mut total) = (0.0_f64, 0.0_f64, 0.0_f64);
            let (mut peak, mut area) = (0.0_f32, 0_usize);
            while let Some(at) = queue.pop() {
                let (x, y) = (at % width, at / width);
                let level = brightest[at];
                let weight = f64::from(level).powi(2);
                sum_x += weight * x as f64;
                sum_y += weight * y as f64;
                total += weight;
                peak = peak.max(level);
                area += 1;
                for ny in y.saturating_sub(1)..(y + 2).min(height) {
                    for nx in x.saturating_sub(1)..(x + 2).min(width) {
                        let next = ny * width + nx;
                        if labels[next] == 0 && lit(next) {
                            labels[next] = label;
                            queue.push(next);
                        }
                    }
                }
            }
            patches.push(Patch {
                center: [(sum_x / total) as f32, (sum_y / total) as f32],
                peak,
                area,
            });
        }
        Self {
            width,
            height,
            labels,
            patches,
        }
    }

    /// Which star the sample at `at` belongs to, counted from 0 up to
    /// [`Self::len`], or `None` for a sample of no star or past the plane.
    /// A host reads it to treat a star as one thing, as when it gives a
    /// star one colour.
    pub fn star_at(&self, at: usize) -> Option<usize> {
        match self.labels.get(at) {
            Some(0) | None => None,
            Some(label) => Some(*label as usize - 1),
        }
    }

    /// How many stars were found.
    pub fn len(&self) -> usize {
        self.patches.len()
    }

    /// Whether no star was found.
    pub fn is_empty(&self) -> bool {
        self.patches.is_empty()
    }

    /// The width and height of the plane the stars were found on.
    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Whether star `star` covers more samples than one star does: such a
    /// patch is more likely nebulosity left in the star layer.
    pub(crate) fn is_oversized(&self, star: usize) -> bool {
        self.patches
            .get(star)
            .is_some_and(|patch| patch.area > LARGEST_STAR)
    }

    /// One channel of the star layer, `band`, reduced by `amount` in
    /// [0, 1]. Each star is drawn again up to [`FULL_SHRINK`] times
    /// smaller about its center, from its own samples, and dimmed by up to
    /// [`FULL_CORE_CUT`] of its peak's square. Samples in no star fade by
    /// `amount`. A non-finite sample stays as it is. Zero returns `band`
    /// unchanged.
    pub fn reduce(&self, band: &[f32], amount: f32) -> Vec<f32> {
        assert_eq!(band.len(), self.labels.len(), "a plane of the stars' size");
        let amount = if amount.is_finite() {
            amount.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if amount == 0.0 {
            return band.to_vec();
        }
        let shrink = 1.0 + (FULL_SHRINK - 1.0) * amount;
        let cut = FULL_CORE_CUT * amount;
        let width = self.width;
        (0..band.len())
            .into_par_iter()
            .map(|at| {
                let value = band[at];
                if !value.is_finite() {
                    return value;
                }
                let label = self.labels[at];
                if label == 0 {
                    return value * (1.0 - amount);
                }
                let patch = &self.patches[label as usize - 1];
                if patch.area > LARGEST_STAR {
                    return value;
                }
                let (x, y) = ((at % width) as f32, (at / width) as f32);
                let from = [
                    patch.center[0] + (x - patch.center[0]) * shrink,
                    patch.center[1] + (y - patch.center[1]) * shrink,
                ];
                let level = patch.peak.min(1.0);
                self.read(band, label, from) * (1.0 - cut * level * level)
            })
            .collect()
    }

    /// `band` at `at`, bilinear from the samples of patch `label` only; 0
    /// where the patch has none nearby.
    fn read(&self, band: &[f32], label: u32, at: [f32; 2]) -> f32 {
        let (x0, y0) = (at[0].floor(), at[1].floor());
        let (fx, fy) = (at[0] - x0, at[1] - y0);
        let (mut sum, mut weight) = (0.0_f32, 0.0_f32);
        for (dx, dy, share) in [
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ] {
            let (sx, sy) = (x0 as isize + dx, y0 as isize + dy);
            if share <= 0.0
                || sx < 0
                || sy < 0
                || sx as usize >= self.width
                || sy as usize >= self.height
            {
                continue;
            }
            let from = sy as usize * self.width + sx as usize;
            if self.labels[from] == label && band[from].is_finite() {
                sum += share * band[from];
                weight += share;
            }
        }
        if weight > 0.0 { sum / weight } else { 0.0 }
    }
}

/// The level a sample must pass to be part of a star: [`LEAST_FLOOR`], or
/// [`FLOOR_SIGMAS`] background deviations above the background median,
/// whichever is higher. The background is estimated from a sample of the
/// plane.
fn star_floor(brightest: &[f32]) -> f32 {
    background_floor(brightest).max(LEAST_FLOOR)
}

/// [`FLOOR_SIGMAS`] background deviations above the background median of
/// `plane`, both estimated from a sample of it; 0 for a plane with no
/// finite sample.
fn background_floor(plane: &[f32]) -> f32 {
    let step = (plane.len() / 200_000).max(1);
    let mut sampled: Vec<f32> = plane
        .iter()
        .step_by(step)
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    if sampled.is_empty() {
        return 0.0;
    }
    let middle = sampled.len() / 2;
    let median = *sampled.select_nth_unstable_by(middle, f32::total_cmp).1;
    let mut deviations: Vec<f32> = sampled.iter().map(|value| (value - median).abs()).collect();
    let deviation = *deviations.select_nth_unstable_by(middle, f32::total_cmp).1;
    median + FLOOR_SIGMAS * 1.4826 * deviation
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn star_at_names_the_star_of_each_sample() {
        // Two stars on a dark plane, three samples apart.
        let (width, height) = (9, 3);
        let mut plane = vec![0.0_f32; width * height];
        plane[width + 1] = 0.9;
        plane[width + 2] = 0.5;
        plane[width + 6] = 0.8;
        let patches = StarPatches::find(&plane, width, height);
        assert_eq!(patches.len(), 2);
        let (first, second) = (patches.star_at(width + 1), patches.star_at(width + 6));
        assert!(first.is_some() && second.is_some() && first != second);
        assert_eq!(patches.star_at(width + 2), first);
        assert_eq!(patches.star_at(0), None);
        assert_eq!(patches.star_at(width * height), None);
    }

    /// A round star of `peak` at (`cx`, `cy`) with a Gaussian profile of
    /// `sigma` pixels, added into `plane`.
    fn add_star(plane: &mut [f32], width: usize, cx: f32, cy: f32, sigma: f32, peak: f32) {
        for (at, value) in plane.iter_mut().enumerate() {
            let (x, y) = ((at % width) as f32 - cx, (at / width) as f32 - cy);
            *value += peak * (-(x * x + y * y) / (2.0 * sigma * sigma)).exp();
        }
    }

    /// How many samples of `plane` are above `level`.
    fn footprint(plane: &[f32], level: f32) -> usize {
        plane.iter().filter(|value| **value > level).count()
    }

    #[test]
    fn a_reduced_star_is_smaller_and_keeps_its_color() {
        let (width, height) = (41, 41);
        let mut red = vec![0.0_f32; width * height];
        add_star(&mut red, width, 20.0, 20.0, 4.0, 0.9);
        let green: Vec<f32> = red.iter().map(|value| value * 0.6).collect();
        let stars = StarPatches::find(&red, width, height);
        assert_eq!(stars.len(), 1);
        let reduced_red = stars.reduce(&red, 1.0);
        let reduced_green = stars.reduce(&green, 1.0);
        // Half the width, so about a quarter of the samples above a level.
        let (before, after) = (footprint(&red, 0.1), footprint(&reduced_red, 0.1));
        assert!(
            after * 3 < before && after * 6 > before,
            "{before} → {after}"
        );
        // The peak stays where it was and comes down by the core cut.
        let center = 20 * width + 20;
        let expected = 0.9 * (1.0 - FULL_CORE_CUT * 0.81);
        assert!((reduced_red[center] - expected).abs() < 1e-3);
        // Green keeps its share of red wherever the star is lit.
        for (red, green) in reduced_red.iter().zip(&reduced_green) {
            if *red > 1e-3 {
                assert!((green / red - 0.6).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn half_reduction_shrinks_less_than_full() {
        let (width, height) = (41, 41);
        let mut plane = vec![0.0_f32; width * height];
        add_star(&mut plane, width, 20.0, 20.0, 4.0, 0.9);
        let stars = StarPatches::find(&plane, width, height);
        let half = footprint(&stars.reduce(&plane, 0.5), 0.1);
        let full = footprint(&stars.reduce(&plane, 1.0), 0.1);
        assert!(full < half && half < footprint(&plane, 0.1));
        assert_eq!(stars.reduce(&plane, 0.0), plane);
    }

    #[test]
    fn each_star_shrinks_about_its_own_center() {
        let (width, height) = (60, 30);
        let mut plane = vec![0.0_f32; width * height];
        add_star(&mut plane, width, 12.0, 15.0, 2.0, 0.8);
        add_star(&mut plane, width, 45.0, 15.0, 3.0, 0.5);
        let stars = StarPatches::find(&plane, width, height);
        assert_eq!(stars.len(), 2);
        let reduced = stars.reduce(&plane, 1.0);
        let brightest_near = |cx: usize| {
            (cx - 4..cx + 5)
                .map(|x| (reduced[15 * width + x], x))
                .fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a })
                .1
        };
        assert_eq!(brightest_near(12), 12);
        assert_eq!(brightest_near(45), 45);
        // The fainter star loses less of its peak.
        let kept = |cx: usize, peak: f32| reduced[15 * width + cx] / peak;
        assert!(kept(45, 0.5) > kept(12, 0.8));
    }

    #[test]
    fn missing_samples_stay_missing_and_belong_to_no_star() {
        let (width, height) = (21, 21);
        let mut plane = vec![0.0_f32; width * height];
        add_star(&mut plane, width, 10.0, 10.0, 2.0, 0.9);
        plane[10 * width + 10] = f32::NAN;
        let stars = StarPatches::find(&plane, width, height);
        let reduced = stars.reduce(&plane, 1.0);
        assert!(reduced[10 * width + 10].is_nan());
        assert!(
            reduced
                .iter()
                .filter(|value| value.is_finite())
                .all(|value| *value >= 0.0)
        );
    }
}
