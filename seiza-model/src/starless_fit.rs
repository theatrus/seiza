//! The stars a star-removal run takes out, and the catalogue fit a fit-first
//! model reads, made from one channel of the image as the model's training
//! made them. Every constant comes from the card's
//! [`StarlessFitCard`](crate::StarlessFitCard).
//!
//! 1. **The field.** The level the image's stars clip at is read from its
//!    brightest objects' peaks, as a sharpening run reads it, and the PSF
//!    field is measured with stars saturating there: one PSF for the whole
//!    image where too few stars give one that varies.
//! 2. **The stars** ([`shown_stars`]). A first fit at the catalogue's places
//!    says which stars the image shows: those it measures at the card's
//!    signal-to-noise ratio or more, or finds saturated. A source within a
//!    galaxy's ellipse that fits poorly as a star, or lies near its middle,
//!    is the galaxy's, and stays. The detector's stars the catalogue lacks
//!    are added, with magnitudes on the catalogue's scale; with no catalogue
//!    star on the image at all, the detector's stars alone are listed, by
//!    their instrumental magnitudes. A star's place is refined when its flux
//!    reaches the card's `refine_snr` times the noise over a Gaussian's
//!    effective area for the field's FWHM.
//! 3. **The fit** ([`fitted_sky`]). The refined stars are fitted first, then
//!    the rest at their places on what the first leave. What bright,
//!    unclipped, isolated stars leave, each moved to its own centre and over
//!    its flux, is the field's systematic miss, taken out of every unclipped
//!    star by its flux ([`psf_miss`], [`without_miss`]). Each bright star is
//!    then carried past its stamp by a smooth wing ([`winged`]), and the
//!    brightest have their halos measured past the wing and taken out where
//!    they are strong over the sky past them and round ([`haloed`]), but
//!    for stars within a catalogue galaxy.
//! 4. **The reach plane** ([`reach_plane`]), for a model that reads it: the
//!    fit's starlight, spread far, over the whole image.

// Each test is the trainer's `not (a > b)`, which a NaN passes: the port
// keeps its form, so a value nothing measured is turned away as there.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use crate::bundle::{HaloReading, PsfMissReading, ReachReading, StarlessFitCard, WingReading};
use crate::error::ModelError;
use crate::psf::{Point, clipped_detections};
use crate::stats::{median_f32, median_f64};
use rayon::prelude::*;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use seiza_stars::{
    CatalogueStar, FittedStar, PsfField, PsfFieldError, SparseFieldPolicy, StarFit, StarFitError,
    StarFitOptions, StarPositions,
};

/// A Gaussian's FWHM over its σ, as the trainer rounds it.
const FWHM_PER_SIGMA: f64 = 2.3548;
/// The FWHM taken where the field gives none at the image's middle.
const FALLBACK_FWHM: f64 = 3.0;
/// The local noise is the median of the noise map within this many pixels.
const LOCAL_NOISE_REACH: isize = 8;

/// A galaxy of an object catalogue, as an ellipse on the image. Sources
/// within it may be its own rather than stars
/// ([`GalaxySources`](crate::GalaxySources)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GalaxyEllipse {
    /// Its middle's column, in pixels from 0.
    pub x: f64,
    /// Its middle's row, in pixels from 0.
    pub y: f64,
    /// Its semi-major axis, in pixels.
    pub semi_major: f64,
    /// Its semi-minor axis, in pixels.
    pub semi_minor: f64,
    /// The major axis's angle in the image, in degrees from the +x axis
    /// towards +y; 0 where the catalogue gives none.
    pub angle_deg: f64,
}

impl GalaxyEllipse {
    /// How far out `(x, y)` lies in it: 0 at its middle, 1 on its edge, with
    /// each semi-axis taken as `least` pixels at least.
    pub(crate) fn radius(&self, x: f64, y: f64, least: f64) -> f64 {
        let theta = self.angle_deg.to_radians();
        let (a, b) = (self.semi_major.max(least), self.semi_minor.max(least));
        let u = (x - self.x) * theta.cos() + (y - self.y) * theta.sin();
        let v = -(x - self.x) * theta.sin() + (y - self.y) * theta.cos();
        ((u / a).powi(2) + (v / b).powi(2)).sqrt()
    }
}

/// How far out `(x, y)` lies in the galaxy it lies deepest in, or infinity
/// outside them all.
fn within_galaxies(galaxies: &[GalaxyEllipse], x: f64, y: f64, least: f64) -> f64 {
    let deepest = galaxies
        .iter()
        .map(|galaxy| galaxy.radius(x, y, least))
        .fold(f64::INFINITY, f64::min);
    if deepest > 1.0 {
        f64::INFINITY
    } else {
        deepest
    }
}

fn fit_error(error: StarFitError) -> ModelError {
    ModelError::InvalidImage(error.to_string())
}

/// Python's `int(round(value))`: half to even.
fn nearest(value: f64) -> isize {
    value.round_ties_even() as isize
}

/// What is measured on a channel before its stars are listed: its PSF field,
/// the level its stars clip at, and the detector's stars.
pub(crate) struct Measured {
    pub(crate) field: PsfField,
    pub(crate) clip: Option<f32>,
    pub(crate) points: Vec<Point>,
    /// The field's FWHM at the image's middle, NaN where it has none.
    pub(crate) fwhm: f64,
}

impl Measured {
    /// Measure `plane`, NaN where it is not finite.
    pub(crate) fn of(
        plane: &[f32],
        width: usize,
        height: usize,
        card: &StarlessFitCard,
    ) -> Result<Self, ModelError> {
        let (points, clip) = clipped_detections(plane, width, height, &card.points);
        let clip = clip.map(|level| level as f32);
        let measure =
            |sparse| PsfField::measure(plane, width, height, 1, &card.field.options(clip, sparse));
        let field = match measure(SparseFieldPolicy::Refuse) {
            Err(PsfFieldError::TooFewStars { .. }) => measure(SparseFieldPolicy::Global)?,
            other => other?,
        };
        let middle = ((width as f64 - 1.0) / 2.0, (height as f64 - 1.0) / 2.0);
        let fwhm = field
            .shape_at(0, middle.0, middle.1)
            .map_or(f64::NAN, |shape| shape.fwhm);
        Ok(Self {
            field,
            clip,
            points,
            fwhm,
        })
    }

    fn fit_options(&self, positions: StarPositions, card: &StarlessFitCard) -> StarFitOptions {
        StarFitOptions {
            fit_radius: None,
            saturation: self.clip,
            positions,
            max_shift: card.max_shift_px,
        }
    }
}

/// The stars a run takes out of one channel, in the order they are listed:
/// the catalogue's it shows, then the detector's. `refine` marks those whose
/// places the fit refines.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ShownStars {
    pub(crate) stars: Vec<CatalogueStar>,
    pub(crate) refine: Vec<bool>,
    /// The catalogue's stars on the image.
    pub(crate) listed: usize,
    /// Of them, those taken out.
    pub(crate) shown: usize,
    /// Of them, those left as a galaxy's own.
    pub(crate) galaxy_sources: usize,
    /// The detector's stars added.
    pub(crate) detected: usize,
}

/// The instrumental magnitude, −2.5 log10 of the flux, as `slope` × the
/// catalogue's magnitude + `zero`, from the stars measured well; None where
/// too few are.
fn magnitude_scale(fitted: &[FittedStar], card: &StarlessFitCard) -> Option<(f64, f64)> {
    let good: Vec<(f64, f64)> = fitted
        .iter()
        .filter(|star| {
            let flux = star.flux[0];
            flux.is_finite()
                && flux > 0.0
                && !star.saturated
                && flux > card.scale_snr * star.flux_error[0]
        })
        .map(|star| (star.magnitude, -2.5 * star.flux[0].log10()))
        .collect();
    if good.len() < card.scale_stars || good.len() < 2 {
        return None;
    }
    let count = good.len() as f64;
    let (mean_x, mean_y) = good
        .iter()
        .fold((0.0, 0.0), |(x, y), &(gx, gy)| (x + gx, y + gy));
    let (mean_x, mean_y) = (mean_x / count, mean_y / count);
    let (mut across, mut spread) = (0.0, 0.0);
    for &(x, y) in &good {
        across += (x - mean_x) * (y - mean_y);
        spread += (x - mean_x) * (x - mean_x);
    }
    if !(spread > 0.0) {
        return None;
    }
    let slope = across / spread;
    Some((slope, mean_y - slope * mean_x))
}

/// Whether any of `known` lies within `reach` pixels of `(x, y)`, through a
/// grid of cells `reach` pixels across.
struct Near {
    cell: f64,
    cells: std::collections::HashMap<(i64, i64), Vec<(f64, f64)>>,
}

impl Near {
    fn new(known: &[(f64, f64)], reach: f64) -> Self {
        let cell = reach.max(1.0);
        let mut cells: std::collections::HashMap<(i64, i64), Vec<(f64, f64)>> =
            std::collections::HashMap::new();
        for &(x, y) in known {
            cells
                .entry(((x / cell).floor() as i64, (y / cell).floor() as i64))
                .or_default()
                .push((x, y));
        }
        Self { cell, cells }
    }

    fn any_within(&self, x: f64, y: f64, reach: f64) -> bool {
        let (column, row) = (
            (x / self.cell).floor() as i64,
            (y / self.cell).floor() as i64,
        );
        (row - 1..=row + 1).any(|r| {
            (column - 1..=column + 1).any(|c| {
                self.cells.get(&(c, r)).is_some_and(|stars| {
                    stars.iter().any(|&(sx, sy)| (sx - x).hypot(sy - y) < reach)
                })
            })
        })
    }
}

/// The stars a run takes out of `plane`: those of `catalogue` (at their
/// places in its pixels) a first fit shows, less `galaxies`' own sources, and
/// the detector's stars the catalogue lacks, each marked for refining or not
/// (the module's step 2). `noise` is the plane's noise map.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shown_stars(
    plane: &[f32],
    width: usize,
    height: usize,
    catalogue: &[CatalogueStar],
    galaxies: &[GalaxyEllipse],
    noise: &[f32],
    measured: &Measured,
    card: &StarlessFitCard,
) -> Result<ShownStars, ModelError> {
    let least = card.galaxies.least_px;
    let listed: Vec<CatalogueStar> = catalogue
        .iter()
        .filter(|star| {
            star.magnitude.is_finite()
                && star.x >= 0.0
                && star.y >= 0.0
                && star.x < width as f64
                && star.y < height as f64
        })
        .copied()
        .collect();
    let first = if listed.is_empty() {
        Vec::new()
    } else {
        StarFit::fit(
            plane,
            &measured.field,
            &listed,
            Some(noise),
            &measured.fit_options(StarPositions::Fixed, card),
        )
        .map_err(fit_error)?
        .stars()
        .to_vec()
    };
    // Each star's signal to noise in the first fit: a saturated one's is
    // unbounded, and one the fit could not measure has none.
    let snr: Vec<Option<f64>> = first
        .iter()
        .map(|star| {
            if star.saturated {
                Some(f64::INFINITY)
            } else if star.flux[0].is_finite() && star.flux_error[0] > 0.0 {
                Some(star.flux[0] / star.flux_error[0])
            } else {
                None
            }
        })
        .collect();
    let theirs: Vec<bool> = first
        .iter()
        .zip(&listed)
        .map(|(fit, star)| {
            let out = within_galaxies(galaxies, star.x, star.y, least);
            let poor = !(fit.reduced_chi_squared <= card.galaxies.point_chi2);
            out <= 1.0 && (poor || out < card.galaxies.middle)
        })
        .collect();
    let mut found = ShownStars {
        listed: listed.len(),
        galaxy_sources: theirs.iter().filter(|&&theirs| theirs).count(),
        ..ShownStars::default()
    };
    let mut fluxes = Vec::new();
    for (index, star) in listed.iter().enumerate() {
        if !theirs[index] && snr[index].unwrap_or(0.0) >= card.shown_snr {
            found.stars.push(*star);
            fluxes.push(first[index].flux[0]);
        }
    }
    found.shown = found.stars.len();

    // The detector's stars that no catalogue star is within reach of, off
    // the galaxies, on the catalogue's scale.
    let scale = if listed.is_empty() {
        Some((1.0, 0.0))
    } else {
        magnitude_scale(&first, card)
    };
    if let Some((slope, zero)) = scale {
        let places: Vec<(f64, f64)> = listed.iter().map(|star| (star.x, star.y)).collect();
        let near = Near::new(&places, card.same_star_px);
        for point in &measured.points {
            let (x, y, flux) = (
                f64::from(point.x),
                f64::from(point.y),
                f64::from(point.flux),
            );
            if !(flux.is_finite() && flux > 0.0)
                || near.any_within(x, y, card.same_star_px)
                || within_galaxies(galaxies, x, y, least) <= 1.0
            {
                continue;
            }
            found.stars.push(CatalogueStar {
                x,
                y,
                magnitude: (-2.5 * flux.log10() - zero) / slope,
            });
            fluxes.push(flux);
            found.detected += 1;
        }
    }

    // Refined where a star's flux reaches the card's ratio times the noise
    // over a Gaussian's effective area for the field's FWHM, rounded as the
    // clean-sky pass records it.
    let fwhm = (measured.fwhm * 1000.0).round() / 1000.0;
    let fwhm = if fwhm.is_finite() && fwhm > 0.0 {
        fwhm
    } else {
        FALLBACK_FWHM
    };
    let mut finite: Vec<f32> = noise.iter().copied().filter(|v| !v.is_nan()).collect();
    let typical = median_f32(&mut finite).map_or(f64::NAN, f64::from);
    let footprint = typical * (4.0 * std::f64::consts::PI).sqrt() * fwhm / FWHM_PER_SIGMA;
    found.refine = fluxes
        .iter()
        .map(|&flux| flux >= card.refine_snr * footprint)
        .collect();
    Ok(found)
}

/// What a fit did, for a run's report.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FitSummary {
    /// The stars whose places were refined.
    pub(crate) refined: usize,
    /// The stars carried past their stamps by a wing.
    pub(crate) winged: usize,
    /// The stars whose halos were measured past their wings and taken out.
    pub(crate) haloed: usize,
    /// Whether the field's systematic miss was taken out.
    pub(crate) psf_miss: bool,
}

/// `plane` with `stars` fitted and taken out, and the stars' model (the
/// module's step 3); the estimate is NaN where `plane` is. No halo is taken
/// about a star within one of `galaxies`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fitted_sky(
    plane: &[f32],
    width: usize,
    height: usize,
    stars: &ShownStars,
    galaxies: &[GalaxyEllipse],
    noise: &[f32],
    measured: &Measured,
    card: &StarlessFitCard,
) -> Result<(Vec<f32>, Vec<f32>, FitSummary), ModelError> {
    let mut sky = plane.to_vec();
    let mut model = vec![0.0_f32; plane.len()];
    let mut all = Vec::with_capacity(stars.stars.len());
    let mut summary = FitSummary::default();
    for (refined, positions) in [
        (true, StarPositions::Refined),
        (false, StarPositions::Fixed),
    ] {
        let group: Vec<CatalogueStar> = stars
            .stars
            .iter()
            .zip(&stars.refine)
            .filter(|&(_, &refine)| refine == refined)
            .map(|(star, _)| *star)
            .collect();
        if group.is_empty() {
            continue;
        }
        if refined {
            summary.refined = group.len();
        }
        let fit = StarFit::fit(
            &sky,
            &measured.field,
            &group,
            Some(noise),
            &measured.fit_options(positions, card),
        )
        .map_err(fit_error)?;
        let light = fit.model();
        sky.par_iter_mut()
            .zip(model.par_iter_mut())
            .zip(light.par_iter())
            .for_each(|((sky, model), &light)| {
                *sky -= light;
                *model += light;
            });
        all.extend_from_slice(fit.stars());
    }
    let fitted: Vec<FittedStar> = all
        .into_iter()
        .filter(|star| star.flux[0].is_finite() && star.flux[0] > 0.0)
        .collect();
    let fwhm = measured.fwhm;
    if fwhm.is_finite()
        && let Some(miss) = psf_miss(&sky, width, height, &fitted, noise, fwhm, &card.psf_miss)
    {
        without_miss(&mut sky, width, height, &fitted, &miss);
        summary.psf_miss = true;
    }
    summary.winged = winged(
        &mut sky,
        &mut model,
        width,
        height,
        &fitted,
        &measured.field,
        noise,
        &card.wings,
    );
    summary.haloed = haloed(
        &mut sky,
        &mut model,
        width,
        height,
        &fitted,
        measured.field.stamp_size(),
        noise,
        galaxies,
        card.galaxies.least_px,
        &card.wings,
        &card.halos,
    );
    sky.par_iter_mut()
        .zip(plane.par_iter())
        .for_each(|(sky, &value)| {
            if !value.is_finite() {
                *sky = f32::NAN;
            }
        });
    Ok((sky, model, summary))
}

/// The median of `noise`'s values that are not NaN within `reach` pixels of
/// `(x, y)` ([`LOCAL_NOISE_REACH`] for a star's own noise), NaN where there
/// are none.
fn local_noise(noise: &[f32], width: usize, height: usize, x: f64, y: f64, reach: isize) -> f64 {
    let (column, row) = (nearest(x), nearest(y));
    let top = (row - reach).max(0) as usize;
    let left = (column - reach).max(0) as usize;
    let bottom = (row + reach + 1).clamp(0, height as isize) as usize;
    let right = (column + reach + 1).clamp(0, width as isize) as usize;
    let mut values = Vec::with_capacity(((2 * reach + 1) * (2 * reach + 1)) as usize);
    for line in top..bottom {
        for &value in &noise[line * width + left.min(right)..line * width + right] {
            if !value.is_nan() {
                values.push(value);
            }
        }
    }
    median_f32(&mut values).map_or(f64::NAN, f64::from)
}

/// The weights that move a signal of odd length `size` by `shift` of a pixel
/// as a Fourier shift does: `moved[m] = Σ signal[n] · kernel[(m − n) mod
/// size]` is the signal at `m + shift`. The shift's phase is Hermitian for an
/// odd length, so the kernel is real.
fn fourier_kernel(size: usize, shift: f64) -> Vec<f64> {
    let frequencies: Vec<f64> = (0..size)
        .map(|index| {
            let index = index as f64;
            if index <= (size as f64 - 1.0) / 2.0 {
                index / size as f64
            } else {
                (index - size as f64) / size as f64
            }
        })
        .collect();
    (0..size)
        .map(|n| {
            frequencies
                .iter()
                .map(|f| (2.0 * std::f64::consts::PI * f * (n as f64 + shift)).cos())
                .sum::<f64>()
                / size as f64
        })
        .collect()
}

/// `square`, `size` × `size` with `size` odd, moved by a Fourier shift so
/// that what lay at `(dx, dy)` from each pixel lands on it, circularly.
fn fourier_moved(square: &[f64], size: usize, dx: f64, dy: f64) -> Vec<f64> {
    let (across, down) = (fourier_kernel(size, dx), fourier_kernel(size, dy));
    let mut rows = vec![0.0; size * size];
    for y in 0..size {
        for m in 0..size {
            rows[y * size + m] = (0..size)
                .map(|n| square[y * size + n] * across[(m + size - n) % size])
                .sum();
        }
    }
    let mut out = vec![0.0; size * size];
    for m in 0..size {
        for x in 0..size {
            out[m * size + x] = (0..size)
                .map(|n| rows[n * size + x] * down[(m + size - n) % size])
                .sum();
        }
    }
    out
}

/// The (2 `half` + 1)-pixel square of `plane` about `(x, y)`, NaN read as 0,
/// moved by a Fourier shift so that `(x, y)` is its middle; None where it
/// would leave the plane.
fn centred(
    plane: &[f32],
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    half: usize,
) -> Option<Vec<f64>> {
    let (column, row) = (nearest(x), nearest(y));
    let pad = (half + 2) as isize;
    if !(pad <= column
        && column < width as isize - pad
        && pad <= row
        && row < height as isize - pad)
    {
        return None;
    }
    let size = 2 * pad as usize + 1;
    let mut part = Vec::with_capacity(size * size);
    for line in row - pad..=row + pad {
        let start = line as usize * width + (column - pad) as usize;
        part.extend(plane[start..start + size].iter().map(|&value| {
            if value.is_nan() {
                0.0
            } else {
                f64::from(value)
            }
        }));
    }
    let moved = fourier_moved(&part, size, x - column as f64, y - row as f64);
    let side = 2 * half + 1;
    Some(
        (0..side * side)
            .map(|index| moved[(index / side + 2) * size + index % side + 2])
            .collect(),
    )
}

/// `cut`, `side` × `side` and centred at its middle, moved so its middle is
/// at `(x, y)` within the pixel `(x, y)` rounds to: [`centred`]'s inverse.
fn placed(cut: &[f64], side: usize, x: f64, y: f64) -> Vec<f64> {
    let size = side + 4;
    let mut part = vec![0.0; size * size];
    for line in 0..side {
        part[(line + 2) * size + 2..(line + 2) * size + 2 + side]
            .copy_from_slice(&cut[line * side..(line + 1) * side]);
    }
    let moved = fourier_moved(
        &part,
        size,
        -(x - x.round_ties_even()),
        -(y - y.round_ties_even()),
    );
    (0..side * side)
        .map(|index| moved[(index / side + 2) * size + index % side + 2])
        .collect()
}

/// What the field's PSF misses of a star, a pixel's worth of its flux, as a
/// cut `cut_fwhm` FWHM across, centred: the median of what bright,
/// unclipped, isolated stars leave in `sky`, each moved to its own centre,
/// less its cut's edge, over its flux. None where too few stars give it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn psf_miss(
    sky: &[f32],
    width: usize,
    height: usize,
    fitted: &[FittedStar],
    noise: &[f32],
    fwhm: f64,
    reading: &PsfMissReading,
) -> Option<(Vec<f64>, usize)> {
    let half = ((reading.cut_fwhm * fwhm).ceil() as usize) / 2;
    let side = 2 * half + 1;
    let isolation = reading.isolation_fwhm * fwhm;
    let cuts: Vec<Vec<f64>> = fitted
        .par_iter()
        .filter_map(|star| {
            let flux = star.flux[0];
            if star.saturated
                || !(flux > 0.0)
                || !(flux
                    >= reading.flux
                        * local_noise(noise, width, height, star.x, star.y, LOCAL_NOISE_REACH))
            {
                return None;
            }
            let near = fitted
                .iter()
                .filter(|other| (other.x - star.x).hypot(other.y - star.y) < isolation)
                .count();
            if near > 1 {
                return None;
            }
            let cut = centred(sky, width, height, star.x, star.y, half)?;
            let mut edge: Vec<f64> = (0..side)
                .map(|x| cut[x])
                .chain((0..side).map(|x| cut[(side - 1) * side + x]))
                .chain((0..side).map(|y| cut[y * side]))
                .chain((0..side).map(|y| cut[y * side + side - 1]))
                .collect();
            let level = median_f64(&mut edge)?;
            Some(cut.iter().map(|value| (value - level) / flux).collect())
        })
        .collect();
    if cuts.len() < reading.stars {
        return None;
    }
    let miss = (0..side * side)
        .map(|index| {
            let mut values: Vec<f64> = cuts.iter().map(|cut| cut[index]).collect();
            median_f64(&mut values).unwrap_or(0.0)
        })
        .collect();
    Some((miss, side))
}

/// `sky` with `miss` taken out of every unclipped star of `fitted` by its
/// flux.
pub(crate) fn without_miss(
    sky: &mut [f32],
    width: usize,
    height: usize,
    fitted: &[FittedStar],
    (miss, side): &(Vec<f64>, usize),
) {
    let side = *side;
    let half = (side / 2) as isize;
    let changes: Vec<(isize, isize, f64, Vec<f64>)> = fitted
        .par_iter()
        .filter_map(|star| {
            let flux = star.flux[0];
            if star.saturated || !(flux > 0.0) {
                return None;
            }
            let (column, row) = (nearest(star.x), nearest(star.y));
            if !(half <= column
                && column < width as isize - half
                && half <= row
                && row < height as isize - half)
            {
                return None;
            }
            Some((column, row, flux, placed(miss, side, star.x, star.y)))
        })
        .collect();
    for (column, row, flux, change) in changes {
        for line in 0..side {
            let start = (row - half + line as isize) as usize * width + (column - half) as usize;
            for (value, change) in sky[start..start + side]
                .iter_mut()
                .zip(&change[line * side..(line + 1) * side])
            {
                *value = (f64::from(*value) - flux * change) as f32;
            }
        }
    }
}

/// The weights Lanczos-3 moves a sample by `t` with, over six taps.
fn lanczos_taps(t: f64) -> [f64; 6] {
    let sinc = |x: f64| {
        if x == 0.0 {
            1.0
        } else {
            let x = std::f64::consts::PI * x;
            x.sin() / x
        }
    };
    let mut found = [0.0; 6];
    for (k, weight) in found.iter_mut().enumerate() {
        let tap = t - (k as f64 - 2.0);
        *weight = if tap.abs() < 3.0 {
            sinc(tap) * sinc(tap / 3.0)
        } else {
            0.0
        };
    }
    let total: f64 = found.iter().sum();
    found.map(|weight| weight / total)
}

/// `stamp` (`size` × `size`, odd, centred) moved by `(dx, dy)` of a pixel,
/// each within half a pixel, by Lanczos-3, zero past its edge: as the star
/// fit draws a star, an output sample u being the stamp at u − dx.
fn lanczos_shifted(stamp: &[f64], size: usize, dx: f64, dy: f64) -> Vec<f64> {
    let (offset_x, tx) = if dx > 0.0 { (-1, 1.0 - dx) } else { (0, -dx) };
    let (offset_y, ty) = if dy > 0.0 { (-1, 1.0 - dy) } else { (0, -dy) };
    let (wx, wy) = (lanczos_taps(tx), lanczos_taps(ty));
    let at = |x: isize, y: isize| -> f64 {
        if x < 0 || y < 0 || x >= size as isize || y >= size as isize {
            0.0
        } else {
            stamp[y as usize * size + x as usize]
        }
    };
    let span = size + 6;
    let mut rows = vec![0.0; span * size];
    for (index, y) in (-3..size as isize + 3).enumerate() {
        for u in 0..size as isize {
            rows[index * size + u as usize] = (0..6)
                .map(|k| wx[k] * at(u + offset_x + k as isize - 2, y))
                .sum();
        }
    }
    let mut out = vec![0.0; size * size];
    for v in 0..size as isize {
        for u in 0..size {
            out[v as usize * size + u] = (0..6)
                .map(|k| {
                    let y = v + offset_y + k as isize - 2;
                    wy[k] * rows[(y + 3) as usize * size + u]
                })
                .sum();
        }
    }
    out
}

/// A Moffat profile's α for its FWHM and β.
fn moffat_alpha(fwhm: f64, beta: f64) -> f64 {
    fwhm / (2.0 * (2.0_f64.powf(1.0 / beta) - 1.0).sqrt())
}

/// One bright star's wing, as [`winged`] lays it down.
struct Wing {
    x: f64,
    y: f64,
    column: isize,
    row: isize,
    flux: f64,
    /// The star's stamp, of unit flux, moved to its place.
    stamp: Vec<f64>,
    level: f64,
    alpha: f64,
    beta: f64,
    reach: f64,
}

/// `sky` with each bright star of `fitted` drawn with a smooth wing from its
/// stamp's trusted ring out in place of the stamp's outer part, and taken
/// out to where that wing fades; `model` with the change put in. How many
/// stars were.
#[allow(clippy::too_many_arguments)]
pub(crate) fn winged(
    sky: &mut [f32],
    model: &mut [f32],
    width: usize,
    height: usize,
    fitted: &[FittedStar],
    field: &PsfField,
    noise: &[f32],
    reading: &WingReading,
) -> usize {
    let size = field.stamp_size();
    let half = size / 2;
    let (start, end) = (reading.trusted * half as f64, reading.blended * half as f64);
    let offset = |index: usize| index as f64 - half as f64;
    // Stars too faint for their stamp's outer part to show anywhere are
    // passed over before their own stamps are read.
    let centre = field
        .stamp_at((width as f64 - 1.0) / 2.0, (height as f64 - 1.0) / 2.0)
        .plane(0);
    let typical = (0..size * size)
        .filter(|&index| (offset(index % size).hypot(offset(index / size)) - start).abs() <= 1.0)
        .map(|index| f64::from(centre[index]).abs())
        .fold(f64::NEG_INFINITY, f64::max)
        .max(1e-12);
    // A wing reaches past the trusted ring only where the star's light on it
    // times the Moffat's value at the ring's middle over the Moffat's mean on
    // it tops the floor. That ratio is at most ((start + 1) / start)^(2β),
    // the ring holding no pixel past start + 1, so a star short of the floor
    // by more is passed over before its shape is read.
    let margin = ((start + 1.0) / start).powf(2.0 * reading.beta[1]);
    let wings: Vec<Wing> = fitted
        .par_iter()
        .filter_map(|star| {
            let flux = star.flux[0];
            let floor =
                reading.fade * local_noise(noise, width, height, star.x, star.y, LOCAL_NOISE_REACH);
            if !(flux > 0.0) || !(flux * 4.0 * typical > floor) {
                return None;
            }
            let (column, row) = (nearest(star.x), nearest(star.y));
            let drawn: Vec<f64> = field
                .stamp_at(star.x, star.y)
                .plane(0)
                .into_iter()
                .map(f64::from)
                .collect();
            let stamp = lanczos_shifted(&drawn, size, star.x - column as f64, star.y - row as f64);
            let local: Vec<f64> = (0..size * size)
                .map(|index| {
                    (offset(index % size) + column as f64 - star.x)
                        .hypot(offset(index / size) + row as f64 - star.y)
                })
                .collect();
            let ring: Vec<usize> = (0..size * size)
                .filter(|&index| (local[index] - start).abs() <= 1.0)
                .collect();
            let mean = |values: &dyn Fn(usize) -> f64| {
                ring.iter().map(|&index| values(index)).sum::<f64>() / ring.len() as f64
            };
            let light = mean(&|index| stamp[index]);
            let light = if light > 0.0 { light } else { 0.0 };
            if !(flux * light * margin > floor) {
                return None;
            }
            let shape = field.shape_at(0, star.x, star.y)?;
            if !(shape.fwhm.is_finite() && shape.beta.is_finite()) {
                return None;
            }
            let beta = shape.beta.clamp(reading.beta[0], reading.beta[1]);
            let alpha = moffat_alpha(shape.fwhm, beta);
            let level =
                light / mean(&|index| (1.0 + local[index].powi(2) / alpha.powi(2)).powf(-beta));
            if !(level > 0.0) {
                return None;
            }
            let over = flux * level / floor;
            if over <= 1.0 {
                return None;
            }
            let reach = (alpha * (over.powf(1.0 / beta) - 1.0).sqrt()).min(reading.reach_px);
            if reach <= start {
                return None;
            }
            Some(Wing {
                x: star.x,
                y: star.y,
                column,
                row,
                flux,
                stamp,
                level,
                alpha,
                beta,
                reach,
            })
        })
        .collect();
    let half = half as isize;
    // Each wing's rows and columns on the image, top, bottom, left and
    // right, the bottom and right past the last.
    let boxes: Vec<Option<(isize, isize, isize, isize)>> = wings
        .iter()
        .map(|wing| {
            let span = (wing.reach.ceil() as isize).max(half);
            let top = (wing.row - span).max(0);
            let bottom = (wing.row + span + 1).min(height as isize);
            let left = (wing.column - span).max(0);
            let right = (wing.column + span + 1).min(width as isize);
            (top < bottom && left < right).then_some((top, bottom, left, right))
        })
        .collect();
    // Bands of rows take their wings in parallel, each wing in the order the
    // wings were found, which is the order every pixel takes them in.
    const BAND: usize = 32;
    let mut in_band: Vec<Vec<usize>> = vec![Vec::new(); height.div_ceil(BAND)];
    for (index, place) in boxes.iter().enumerate() {
        if let Some((top, bottom, _, _)) = *place {
            for listed in &mut in_band[top as usize / BAND..=(bottom as usize - 1) / BAND] {
                listed.push(index);
            }
        }
    }
    sky.par_chunks_mut(BAND * width)
        .zip(model.par_chunks_mut(BAND * width))
        .zip(&in_band)
        .enumerate()
        .for_each(|(band, ((sky_band, model_band), listed))| {
            let band_top = (band * BAND) as isize;
            let band_bottom = band_top + (sky_band.len() / width) as isize;
            for &index in listed {
                let (wing, Some((top, bottom, left, right))) = (&wings[index], boxes[index]) else {
                    continue;
                };
                for y in top.max(band_top)..bottom.min(band_bottom) {
                    let line = (y - band_top) as usize * width;
                    let sky_line = &mut sky_band[line..line + width];
                    let model_line = &mut model_band[line..line + width];
                    for x in left..right {
                        let distance = (x as f64 - wing.x).hypot(y as f64 - wing.y);
                        let fade = ((wing.reach - distance) / (0.25 * wing.reach)).clamp(0.0, 1.0);
                        let light = wing.level
                            * (1.0 + distance.powi(2) / wing.alpha.powi(2)).powf(-wing.beta)
                            * (0.5 - 0.5 * (std::f64::consts::PI * fade).cos());
                        let blend = ((distance - start) / (end - start)).clamp(0.0, 1.0);
                        let keep = 0.5 * (1.0 + (std::f64::consts::PI * blend).cos());
                        let (u, v) = (x - wing.column + half, y - wing.row + half);
                        let drawn = if (0..=2 * half).contains(&u) && (0..=2 * half).contains(&v) {
                            wing.stamp[v as usize * size + u as usize]
                        } else {
                            0.0
                        };
                        let change = wing.flux * ((keep * drawn + (1.0 - keep) * light) - drawn);
                        let at = x as usize;
                        sky_line[at] = (f64::from(sky_line[at]) - change) as f32;
                        model_line[at] = (f64::from(model_line[at]) + change) as f32;
                    }
                }
            }
        });
    wings.len()
}

/// One sector of one ring about a star, as [`halo_rings`] reads it: its
/// ring, the median of what is left on it, its mean offset from the star,
/// how many values it holds and how many pixels each stands for.
struct Cell {
    ring: usize,
    median: f64,
    along: f64,
    down: f64,
    count: f64,
    pixels: f64,
}

/// The cells of `values`, each with its offset from the star, on the rings
/// between `edges` (numbered from `first`), each cut into `sectors` about
/// the star, in order of ring and sector; a cell holding no finite value is
/// left out.
fn sector_cells(
    values: impl Iterator<Item = (f64, f64, f64)>,
    edges: &[f64],
    sectors: usize,
    first: usize,
    pixels: f64,
) -> Vec<Cell> {
    let rings = edges.len() - 1;
    let mut held: Vec<(Vec<f64>, f64, f64)> = vec![(Vec::new(), 0.0, 0.0); rings * sectors];
    for (value, dx, dy) in values {
        if !value.is_finite() {
            continue;
        }
        // Which ring, as numpy's `digitize` counts the edges at or inside.
        let ring = edges.partition_point(|&edge| edge <= dx.hypot(dy));
        if ring == 0 || ring > rings {
            continue;
        }
        let turn = (dy.atan2(dx) + std::f64::consts::PI) / (2.0 * std::f64::consts::PI);
        let sector = ((turn * sectors as f64) as usize) % sectors;
        let cell = &mut held[(ring - 1) * sectors + sector];
        cell.0.push(value);
        cell.1 += dx;
        cell.2 += dy;
    }
    held.into_iter()
        .enumerate()
        .filter_map(|(key, (mut values, along, down))| {
            let count = values.len() as f64;
            Some(Cell {
                ring: first + key / sectors,
                median: median_f64(&mut values)?,
                along: along / count,
                down: down / count,
                count,
                pixels,
            })
        })
        .collect()
}

/// What [`halo_rings`] reads about a star, ring by ring.
struct HaloRings {
    /// Each ring's light over the plane fitted to the sky about the star,
    /// NaN where no sector of it is kept.
    light: Vec<f64>,
    /// Each lopsided (not round) ring's fitted light, 0 for a round one.
    uneven: Vec<f64>,
    /// Each ring's sectors' light over the plane, the reading's `sectors` to
    /// a ring, NaN where none is read.
    sectors: Vec<f64>,
}

/// What is left about `(x, y)` in `sky` on the halo rings between `edges`:
/// each ring's light over a plane fitted to the sky about it, whether each
/// is lopsided, and each sector's light over the plane; None where the sky
/// about it cannot be read.
#[allow(clippy::too_many_arguments)]
fn halo_rings(
    sky: &[f32],
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    start: f64,
    edges: &[f64],
    reading: &HaloReading,
) -> Option<HaloRings> {
    if !(0.0 < start && start < reading.reach_px) {
        return None;
    }
    let (column, row) = (nearest(x), nearest(y));
    let (width_i, height_i) = (width as isize, height as isize);
    let rings = edges.len() - 1;
    let sectors = reading.sectors;
    let fine = edges[..rings]
        .iter()
        .filter(|&&edge| edge < reading.fine_px)
        .count();
    let mut cells = Vec::new();
    if fine > 0 {
        let span = edges[fine].ceil() as isize;
        let (top, bottom) = ((row - span).max(0), (row + span + 1).min(height_i));
        let (left, right) = ((column - span).max(0), (column + span + 1).min(width_i));
        let values = (top.max(0)..bottom.max(top)).flat_map(|line| {
            (left.max(0)..right.max(left)).map(move |at| {
                (
                    f64::from(sky[line as usize * width + at as usize]),
                    at as f64 - x,
                    line as f64 - y,
                )
            })
        });
        cells.extend(sector_cells(values, &edges[..=fine], sectors, 0, 1.0));
    }
    // The rest, and the sky, from blocks' means.
    let block = reading.block_px as isize;
    let span = reading.sky_px[2].ceil() as isize;
    let (top, left) = ((row - span).max(0), (column - span).max(0));
    let bottom = top + ((row + span + 1).min(height_i) - top) / block * block;
    let right = left + ((column + span + 1).min(width_i) - left) / block * block;
    if bottom <= top || right <= left {
        return None;
    }
    let middle = (block as f64 - 1.0) / 2.0;
    let (down_blocks, across_blocks) = ((bottom - top) / block, (right - left) / block);
    let means: Vec<(f64, f64, f64)> = (0..down_blocks * across_blocks)
        .into_par_iter()
        .map(|index| {
            let (by, bx) = (index / across_blocks, index % across_blocks);
            let (mut total, mut count) = (0.0, 0);
            for line in 0..block {
                let at = (top + by * block + line) as usize * width + (left + bx * block) as usize;
                for &value in &sky[at..at + block as usize] {
                    if value.is_finite() {
                        total += f64::from(value);
                        count += 1;
                    }
                }
            }
            let mean = if count > 0 {
                total / count as f64
            } else {
                f64::NAN
            };
            (
                mean,
                left as f64 + middle + (block * bx) as f64 - x,
                top as f64 + middle + (block * by) as f64 - y,
            )
        })
        .collect();
    let outer: Vec<f64> = edges[fine..]
        .iter()
        .chain(&reading.sky_px[1..])
        .copied()
        .collect();
    cells.extend(sector_cells(
        means.into_iter(),
        &outer,
        sectors,
        fine,
        (block * block) as f64,
    ));
    let on_sky = |cell: &Cell| cell.ring >= rings;
    if cells.iter().filter(|cell| on_sky(cell)).count() < sectors / 2 {
        return None;
    }
    // A light for each halo ring, over a sky that slopes.
    let unknowns = rings + 3;
    let outermost = reading.sky_px[2];
    let row_of = |cell: &Cell| -> Vec<f64> {
        let mut design = vec![0.0; unknowns];
        if cell.ring < rings {
            design[cell.ring] = 1.0;
        }
        design[rings] = 1.0;
        design[rings + 1] = cell.along / outermost;
        design[rings + 2] = cell.down / outermost;
        design
    };
    let design: Vec<Vec<f64>> = cells.iter().map(row_of).collect();
    let weight: Vec<f64> = cells
        .iter()
        .map(|cell| (cell.count * cell.pixels).sqrt())
        .collect();
    let mut kept = vec![true; cells.len()];
    let mut solved = vec![0.0; unknowns];
    for _ in 0..reading.rounds {
        solved = least_squares(&design, &cells, &weight, &kept, unknowns);
        let miss: Vec<f64> = cells
            .iter()
            .zip(&design)
            .zip(&weight)
            .map(|((cell, design), weight)| {
                let fitted: f64 = design.iter().zip(&solved).map(|(a, b)| a * b).sum();
                (cell.median - fitted).abs() * weight
            })
            .collect();
        let mut held: Vec<f64> = miss
            .iter()
            .zip(&kept)
            .filter(|&(_, &kept)| kept)
            .map(|(miss, _)| *miss)
            .collect();
        let spread = median_f64(&mut held).unwrap_or(f64::NAN);
        if !(spread > 0.0) {
            break;
        }
        let now: Vec<bool> = miss
            .iter()
            .map(|&miss| miss <= reading.clip * spread)
            .collect();
        let sky_kept = now
            .iter()
            .zip(&cells)
            .filter(|&(&now, cell)| now && on_sky(cell))
            .count();
        if now == kept || sky_kept < sectors / 2 {
            break;
        }
        kept = now;
    }
    let mut held = vec![false; rings];
    for (cell, _) in cells
        .iter()
        .zip(&kept)
        .filter(|&(cell, &kept)| kept && cell.ring < rings)
    {
        held[cell.ring] = true;
    }
    let light: Vec<f64> = (0..rings)
        .map(|ring| if held[ring] { solved[ring] } else { f64::NAN })
        .collect();
    // Each cell's light over the plane, every cell's, kept or not.
    let over_plane: Vec<f64> = design
        .iter()
        .zip(&cells)
        .map(|(design, cell)| {
            let plane: f64 = design[rings..]
                .iter()
                .zip(&solved[rings..])
                .map(|(a, b)| a * b)
                .sum();
            cell.median - plane
        })
        .collect();
    // Whether each ring is lopsided: of all its sectors, over the plane, the
    // faintest but `round_miss` under `round` of the brightest but as many
    // (a halo's sectors all hold about the same light; a galaxy's along its
    // axis far more than across it).
    let miss = reading.round_miss;
    let mut uneven = vec![0.0; rings];
    for (ring, uneven) in uneven.iter_mut().enumerate() {
        let mut values: Vec<f64> = cells
            .iter()
            .zip(&over_plane)
            .filter(|(cell, _)| cell.ring == ring)
            .map(|(_, &value)| value)
            .collect();
        if held[ring] && values.len() + miss >= sectors {
            values.sort_by(f64::total_cmp);
            let high = values[values.len() - 1 - miss];
            if high > 0.0 && values[miss] < reading.round * high {
                *uneven = light[ring];
            }
        }
    }
    // Each sector's light over the plane, ring by ring, the sector found from
    // the cell's mean offset as the trainer finds it.
    let mut by_sector = vec![f64::NAN; rings * sectors];
    for (cell, &value) in cells.iter().zip(&over_plane) {
        if cell.ring < rings {
            let turn =
                (cell.down.atan2(cell.along) + std::f64::consts::PI) / (2.0 * std::f64::consts::PI);
            let sector = ((turn * sectors as f64) as usize) % sectors;
            by_sector[cell.ring * sectors + sector] = value;
        }
    }
    Some(HaloRings {
        light,
        uneven,
        sectors: by_sector,
    })
}

/// The least-squares solution of the `kept` rows of `design`, each weighed by
/// `weight`, for the cells' medians, of least norm where the rows leave some
/// unknowns free (a ring with no sector kept), as numpy's `lstsq` gives it.
fn least_squares(
    design: &[Vec<f64>],
    cells: &[Cell],
    weight: &[f64],
    kept: &[bool],
    unknowns: usize,
) -> Vec<f64> {
    let rows: Vec<usize> = (0..cells.len()).filter(|&index| kept[index]).collect();
    let matrix = nalgebra::DMatrix::from_fn(rows.len(), unknowns, |row, column| {
        design[rows[row]][column] * weight[rows[row]]
    });
    let target = nalgebra::DVector::from_fn(rows.len(), |row, _| {
        cells[rows[row]].median * weight[rows[row]]
    });
    let svd = matrix.svd(true, true);
    let largest = svd.singular_values.iter().copied().fold(0.0, f64::max);
    let cutoff = f64::EPSILON * rows.len().max(unknowns) as f64 * largest;
    svd.solve(&target, cutoff)
        .map(|solution| solution.iter().copied().collect())
        .unwrap_or_else(|_| vec![0.0; unknowns])
}

/// [`halo_rings`]' reading with its light made a profile: a ring nothing
/// was kept on takes its neighbours' light, and the light is NaN past the
/// last ring read; None where nothing is read.
#[allow(clippy::too_many_arguments)]
fn halo_profile(
    sky: &[f32],
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    start: f64,
    edges: &[f64],
    reading: &HaloReading,
) -> Option<HaloRings> {
    let rings = halo_rings(sky, width, height, x, y, start, edges, reading)?;
    let light = &rings.light;
    let read: Vec<usize> = (0..light.len())
        .filter(|&ring| light[ring].is_finite())
        .collect();
    let (&first, &last) = (read.first()?, read.last()?);
    let profile = (0..light.len())
        .map(|ring| {
            if ring > last {
                f64::NAN
            } else if ring <= first {
                light[first]
            } else if light[ring].is_finite() {
                light[ring]
            } else {
                let after = read.partition_point(|&held| held < ring);
                let (low, high) = (read[after - 1], read[after]);
                let slope = (light[high] - light[low]) / (high - low) as f64;
                slope * (ring - low) as f64 + light[low]
            }
        })
        .collect();
    Some(HaloRings {
        light: profile,
        ..rings
    })
}

/// A halo's light ring by ring: `raw` over the sky past the halo (the median
/// of the rings `around`), and no more than the faintest sector but
/// `round_miss` over that sector's own sky past the halo, with `low_slack`
/// of `floor` and `low_share` of its light to spare, where `low_sectors`
/// sectors are read. A halo is round, so what the other sectors hold over it
/// is the sky's, and a sky that bends lowers a sector past the halo as much
/// as in it. `sectors` is [`HaloRings::sectors`]; with no ring `around`,
/// `raw` as it is.
fn halo_bounded(
    raw: &[f64],
    sectors: &[f64],
    around: Option<&[bool]>,
    floor: f64,
    reading: &HaloReading,
) -> Vec<f64> {
    let Some(around) = around.filter(|around| around.contains(&true)) else {
        return raw.to_vec();
    };
    let count = reading.sectors;
    let mut past: Vec<f64> = raw
        .iter()
        .zip(around)
        .filter(|&(_, &around)| around)
        .map(|(&value, _)| value)
        .collect();
    let level = median_f64(&mut past).unwrap_or(f64::NAN);
    let sector_level: Vec<f64> = (0..count)
        .map(|sector| {
            let mut past: Vec<f64> = around
                .iter()
                .enumerate()
                .filter(|&(_, &around)| around)
                .map(|(ring, _)| sectors[ring * count + sector])
                .filter(|value| value.is_finite())
                .collect();
            median_f64(&mut past).unwrap_or(level)
        })
        .collect();
    raw.iter()
        .enumerate()
        .map(|(ring, &value)| {
            let mut over: Vec<f64> = sectors[ring * count..(ring + 1) * count]
                .iter()
                .zip(&sector_level)
                .filter(|(value, _)| value.is_finite())
                .map(|(value, level)| value - level)
                .collect();
            let low = if over.len() >= reading.low_sectors {
                over.sort_by(f64::total_cmp);
                let faint = over[reading.round_miss];
                faint + reading.low_slack * floor + reading.low_share * faint.abs()
            } else {
                f64::INFINITY
            };
            // numpy's `minimum`, which keeps a NaN.
            let less = value - level;
            if less.is_nan() || low.is_nan() {
                f64::NAN
            } else {
                less.min(low)
            }
        })
        .collect()
}

/// A halo's profile made to fall outward only, cut where it stops falling as
/// a halo does (at least as `r^−fall` from each ring from `strong_at_px` out
/// to the first `fall_ratio` times as far), and how many rings of it stay
/// over `fade` of `floor`.
fn halo_reach(
    light: &[f64],
    middles: &[f64],
    floor: f64,
    reading: &HaloReading,
) -> (Vec<f64>, usize) {
    let mut fallen = Vec::with_capacity(light.len());
    let mut least = f64::INFINITY;
    for &value in light {
        let value = if value.is_nan() { 0.0 } else { value.max(0.0) };
        least = least.min(value);
        fallen.push(least);
    }
    for index in 0..middles.len() {
        let far = middles.partition_point(|&middle| middle < reading.fall_ratio * middles[index]);
        if far >= middles.len() {
            break;
        }
        if middles[index] < reading.strong_at_px {
            continue;
        }
        if fallen[far] > fallen[index] * (middles[far] / middles[index]).powf(-reading.fall) {
            fallen[index + 1..].fill(0.0);
            break;
        }
    }
    let over = fallen
        .iter()
        .filter(|&&light| light > reading.fade * floor)
        .count();
    (fallen, over)
}

/// `values` at `at` by numpy's `interp` over the increasing `points`: the
/// first value before them and `right` past them.
fn interpolated(at: f64, points: &[f64], values: &[f64], right: f64) -> f64 {
    let last = points.len() - 1;
    if at < points[0] {
        return values[0];
    }
    if at > points[last] {
        return right;
    }
    if at == points[last] {
        return values[last];
    }
    let index = points.partition_point(|&point| point <= at) - 1;
    let slope = (values[index + 1] - values[index]) / (points[index + 1] - points[index]);
    slope * (at - points[index]) + values[index]
}

/// Whether the pixel nearest `(x, y)` lies within one of `galaxies` (each
/// semi-axis taken as `least` pixels at least): the trainer's
/// `galaxy_mask` of the catalogue's galaxies, read at that pixel.
fn within_known_galaxy(
    galaxies: &[GalaxyEllipse],
    least: f64,
    width: usize,
    height: usize,
    x: f64,
    y: f64,
) -> bool {
    let (column, row) = (nearest(x), nearest(y));
    (0..height as isize).contains(&row)
        && (0..width as isize).contains(&column)
        && within_galaxies(galaxies, column as f64, row as f64, least) <= 1.0
}

/// `sky` with each bright star's halo, as far as its wing leaves it,
/// measured on the image and taken out where it is strong and round; `model`
/// with it put in. No halo is taken about a star within one of `galaxies`
/// (each semi-axis `least` pixels at least). Stars are taken brightest
/// first, each on what those before it leave. How many stars had one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn haloed(
    sky: &mut [f32],
    model: &mut [f32],
    width: usize,
    height: usize,
    fitted: &[FittedStar],
    stamp_size: usize,
    noise: &[f32],
    galaxies: &[GalaxyEllipse],
    least: f64,
    wings: &WingReading,
    reading: &HaloReading,
) -> usize {
    let start = wings.blended * (stamp_size / 2) as f64;
    if !(0.0 < start && start < reading.reach_px.min(reading.strong_at_px)) {
        return 0;
    }
    let bins = reading.bins;
    let edges: Vec<f64> = (0..=bins)
        .map(|index| start * (reading.reach_px / start).powf(index as f64 / bins as f64))
        .collect();
    let middles: Vec<f64> = edges
        .windows(2)
        .map(|pair| (pair[0] * pair[1]).sqrt())
        .collect();
    let logs: Vec<f64> = middles.iter().map(|middle| middle.ln()).collect();
    let strong_ring = edges.partition_point(|&edge| edge < reading.strong_at_px) - 1;
    let mut bright: Vec<&FittedStar> = fitted
        .iter()
        .filter(|star| {
            let flux = star.flux[0];
            flux > 0.0
                && flux
                    >= reading.flux
                        * local_noise(noise, width, height, star.x, star.y, LOCAL_NOISE_REACH)
        })
        .collect();
    bright.sort_by(|a, b| b.flux[0].total_cmp(&a.flux[0]));
    // No halo is taken about a star within a galaxy: a galaxy seen face-on
    // is as round as a halo.
    let free: Vec<bool> = bright
        .iter()
        .map(|star| within_known_galaxy(galaxies, least, width, height, star.x, star.y))
        .collect();
    // Every star's halo is read at once on the sky as it is. Where a halo is
    // taken, the stars after it whose reading it changed are read again,
    // all together, when the first of them comes: so each is read on the
    // sky every star before it left, as when they are read one at a time.
    let read = |sky: &[f32], at: usize| {
        let star = bright[at];
        if free[at] {
            None
        } else {
            halo_profile(sky, width, height, star.x, star.y, start, &edges, reading)
        }
    };
    let mut profiles: Vec<Option<HaloRings>> = (0..bright.len())
        .into_par_iter()
        .map(|at| read(sky, at))
        .collect();
    let mut stale = vec![false; bright.len()];
    let reads = reading.sky_px[2].ceil() as isize;
    let mut count = 0;
    for index in 0..bright.len() {
        if stale[index] {
            let again: Vec<usize> = (index..bright.len()).filter(|&at| stale[at]).collect();
            let sky: &[f32] = sky;
            let made: Vec<Option<HaloRings>> = again.par_iter().map(|&at| read(sky, at)).collect();
            for (at, profile) in again.into_iter().zip(made) {
                profiles[at] = profile;
                stale[at] = false;
            }
        }
        let star = bright[index];
        let Some(HaloRings {
            light: raw,
            uneven,
            sectors,
        }) = profiles[index].take()
        else {
            continue;
        };
        // The noise about the star, not on it, where its own light raises it.
        let floor = local_noise(
            noise,
            width,
            height,
            star.x,
            star.y,
            reading.strong_at_px as isize,
        );
        if !(raw[strong_ring] >= reading.strong * floor) {
            continue;
        }
        // Not round: a strong ring whose sectors differ too much.
        if uneven
            .iter()
            .any(|&light| light > reading.round_strong * floor)
        {
            continue;
        }
        // The sky under the halo: the light just past where it ends, found in
        // turn with where it ends.
        let mut around: Option<Vec<bool>> = None;
        for _ in 0..reading.rounds {
            let bounded = halo_bounded(&raw, &sectors, around.as_deref(), floor, reading);
            let (_, over) = halo_reach(&bounded, &middles, floor, reading);
            let now: Vec<bool> = (0..middles.len())
                .map(|ring| {
                    middles[ring] >= edges[over]
                        && middles[ring] < reading.around * edges[over]
                        && raw[ring].is_finite()
                })
                .collect();
            if !now.contains(&true) {
                break;
            }
            around = Some(now);
        }
        let bounded = halo_bounded(&raw, &sectors, around.as_deref(), floor, reading);
        // Strong over that sky, not only over the plane: a star on a nebula
        // brighter than the sky far off is not a halo.
        if !(bounded[strong_ring] >= reading.strong * floor) {
            continue;
        }
        let (light, over) = halo_reach(&bounded, &middles, floor, reading);
        if over == 0 {
            continue;
        }
        let reach = edges[over];
        let (column, row) = (nearest(star.x), nearest(star.y));
        let span = reach.ceil() as isize;
        let top = (row - span).max(0);
        let bottom = (row + span + 1).min(height as isize);
        let left = (column - span).max(0);
        let right = (column + span + 1).min(width as isize);
        if top >= bottom || left >= right {
            continue;
        }
        let (points, values) = (&logs[..over], &light[..over]);
        let rows = (bottom - top) as usize;
        let at = top as usize * width;
        sky[at..at + rows * width]
            .par_chunks_mut(width)
            .zip(model[at..at + rows * width].par_chunks_mut(width))
            .enumerate()
            .for_each(|(line, (sky_line, model_line))| {
                let y = (top + line as isize) as f64;
                for x in left..right {
                    let distance = (x as f64 - star.x).hypot(y - star.y);
                    let drawn = interpolated(distance.max(1e-6).ln(), points, values, 0.0);
                    let rise = ((distance - start) / (edges[1] - start)).clamp(0.0, 1.0);
                    let fade = ((reach - distance) / (0.25 * reach)).clamp(0.0, 1.0);
                    let halo = drawn
                        * (0.5 - 0.5 * (std::f64::consts::PI * rise).cos())
                        * (0.5 - 0.5 * (std::f64::consts::PI * fade).cos());
                    let at = x as usize;
                    sky_line[at] = (f64::from(sky_line[at]) - halo) as f32;
                    model_line[at] = (f64::from(model_line[at]) + halo) as f32;
                }
            });
        for (later, stale) in bright.iter().zip(stale.iter_mut()).skip(index + 1) {
            let (column, row) = (nearest(later.x), nearest(later.y));
            *stale |= top <= row + reads
                && row - reads < bottom
                && left <= column + reads
                && column - reads < right;
        }
        count += 1;
    }
    count
}

/// The fit's starlight about each pixel, from near and far, in the model's
/// units, over the whole of `model` (`width` × `height`): its positive light
/// summed in cells, spread by `(1 + (r / core)²)⁻¹` out to the reading's
/// radius with nothing beyond the edges, and brought back to the pixels
/// bilinearly, each cell's sum at its centre (the module's step 4).
pub(crate) fn reach_plane(
    model: &[f32],
    width: usize,
    height: usize,
    reading: &ReachReading,
) -> Vec<f32> {
    let cell = reading.cell_px;
    let (rows, columns) = (height.div_ceil(cell), width.div_ceil(cell));
    let sums: Vec<f64> = (0..rows * columns)
        .into_par_iter()
        .map(|index| {
            let (row, column) = (index / columns, index % columns);
            let mut total = 0.0;
            for y in row * cell..((row + 1) * cell).min(height) {
                for &value in
                    &model[y * width + column * cell..y * width + ((column + 1) * cell).min(width)]
                {
                    if value.is_finite() && value > 0.0 {
                        total += f64::from(value);
                    }
                }
            }
            total
        })
        .collect();
    let radius = reading.radius_px / cell;
    let span = 2 * radius + 1;
    let core = reading.core_px * reading.core_px;
    let (tall, wide) = (rows + 2 * radius, columns + 2 * radius);
    let mut light = vec![Complex::new(0.0, 0.0); tall * wide];
    let mut kernel = vec![Complex::new(0.0, 0.0); tall * wide];
    for row in 0..rows {
        for column in 0..columns {
            light[row * wide + column].re = sums[row * columns + column];
        }
    }
    for dy in 0..span {
        for dx in 0..span {
            let (oy, ox) = (
                (dy as f64 - radius as f64) * cell as f64,
                (dx as f64 - radius as f64) * cell as f64,
            );
            kernel[dy * wide + dx].re = 1.0 / (1.0 + (oy * oy + ox * ox) / core);
        }
    }
    let mut planner = FftPlanner::<f64>::new();
    transform_2d(&mut planner, &mut light, tall, wide, false);
    transform_2d(&mut planner, &mut kernel, tall, wide, false);
    light
        .par_iter_mut()
        .zip(kernel.par_iter())
        .for_each(|(light, kernel)| *light *= kernel);
    transform_2d(&mut planner, &mut light, tall, wide, true);
    let scale = 1.0 / (tall * wide) as f64;
    let spread: Vec<f64> = (0..rows * columns)
        .map(|index| {
            let (row, column) = (index / columns, index % columns);
            (light[(row + radius) * wide + column + radius].re * scale).max(0.0)
        })
        .collect();
    // Bilinear, as PyTorch brings a plane up by a whole factor with its
    // corners not aligned: the source of output pixel i is (i + ½) / cell −
    // ½, held at 0 below.
    let source = |index: usize, length: usize| -> (usize, usize, f64) {
        let at = ((index as f64 + 0.5) / cell as f64 - 0.5).max(0.0);
        let low = at as usize;
        let high = if low + 1 < length { low + 1 } else { low };
        (low, high, (at - low as f64).clamp(0.0, 1.0))
    };
    let across: Vec<(usize, usize, f64)> = (0..width).map(|x| source(x, columns)).collect();
    let mut out = vec![0.0_f32; width * height];
    out.par_chunks_mut(width).enumerate().for_each(|(y, line)| {
        let (top, bottom, down) = source(y, rows);
        for (out, &(left, right, share)) in line.iter_mut().zip(&across) {
            let at = |row: usize, column: usize| spread[row * columns + column];
            *out = ((1.0 - down) * ((1.0 - share) * at(top, left) + share * at(top, right))
                + down * ((1.0 - share) * at(bottom, left) + share * at(bottom, right)))
                as f32;
        }
    });
    out
}

/// A two-dimensional Fourier transform of `data`, `rows` × `columns`, in
/// place: forward, or inverse unscaled.
fn transform_2d(
    planner: &mut FftPlanner<f64>,
    data: &mut [Complex<f64>],
    rows: usize,
    columns: usize,
    inverse: bool,
) {
    let along = if inverse {
        planner.plan_fft_inverse(columns)
    } else {
        planner.plan_fft_forward(columns)
    };
    data.par_chunks_mut(columns)
        .for_each(|line| along.process(line));
    let down = if inverse {
        planner.plan_fft_inverse(rows)
    } else {
        planner.plan_fft_forward(rows)
    };
    let mut transposed = vec![Complex::new(0.0, 0.0); rows * columns];
    for row in 0..rows {
        for column in 0..columns {
            transposed[column * rows + row] = data[row * columns + column];
        }
    }
    transposed
        .par_chunks_mut(rows)
        .for_each(|line| down.process(line));
    for column in 0..columns {
        for row in 0..rows {
            data[row * columns + column] = transposed[column * rows + row];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fourier_shift_moves_by_whole_pixels_exactly_and_back() {
        let size = 9;
        let square: Vec<f64> = (0..size * size)
            .map(|index| (index * 37 % 11) as f64)
            .collect();
        let moved = fourier_moved(&square, size, 1.0, -2.0);
        for y in 0..size {
            for x in 0..size {
                let from = ((y + size - 2) % size) * size + (x + 1) % size;
                assert!((moved[y * size + x] - square[from]).abs() < 1e-9);
            }
        }
        let there = fourier_moved(&square, size, 0.3, -0.4);
        let back = fourier_moved(&there, size, -0.3, 0.4);
        for (a, b) in back.iter().zip(&square) {
            assert!((a - b).abs() < 1e-9);
        }
    }

    #[test]
    fn lanczos_weights_sum_to_one_and_a_zero_shift_leaves_a_stamp() {
        for t in [0.0, 0.25, 0.5, 0.9] {
            assert!((lanczos_taps(t).iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        let stamp: Vec<f64> = (0..25).map(|index| index as f64).collect();
        let same = lanczos_shifted(&stamp, 5, 0.0, 0.0);
        for (a, b) in same.iter().zip(&stamp) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn a_galaxy_holds_its_sources_within_its_ellipse() {
        let galaxy = GalaxyEllipse {
            x: 50.0,
            y: 50.0,
            semi_major: 10.0,
            semi_minor: 1.0,
            angle_deg: 90.0,
        };
        assert_eq!(within_galaxies(&[galaxy], 50.0, 50.0, 2.0), 0.0);
        assert!((within_galaxies(&[galaxy], 50.0, 58.0, 2.0) - 0.8).abs() < 1e-9);
        // The minor axis is held at the least.
        assert!((within_galaxies(&[galaxy], 51.0, 50.0, 2.0) - 0.5).abs() < 1e-9);
        assert_eq!(within_galaxies(&[galaxy], 60.0, 50.0, 2.0), f64::INFINITY);
        assert_eq!(within_galaxies(&[], 0.0, 0.0, 2.0), f64::INFINITY);
    }

    #[test]
    fn the_reach_plane_spreads_a_cell_s_light_and_keeps_none_past_its_radius() {
        let (width, height) = (200, 120);
        let mut model = vec![0.0_f32; width * height];
        model[60 * width + 100] = 640.0;
        model[10 * width + 10] = -5.0;
        let reading = ReachReading {
            cell_px: 8,
            core_px: 16.0,
            radius_px: 64,
            soft: 1000.0,
        };
        let plane = reach_plane(&model, width, height, &reading);
        // The light's cell, (12, 7), has its centre at (99.5, 59.5).
        let peak = plane[60 * width + 100];
        assert!(peak > 600.0 && peak <= 640.0, "{peak}");
        let at = |x: usize, y: usize| plane[y * width + x];
        assert!(at(100, 76) < peak && at(100, 76) > 0.3 * peak);
        assert!(at(199, 60) < 1e-6, "past the radius: {}", at(199, 60));
        assert!(plane.iter().all(|value| *value >= 0.0));
    }
}
