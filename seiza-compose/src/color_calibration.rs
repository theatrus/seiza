//! Photometric colour calibration of a linear RGB image against Gaia.
//!
//! Each catalogue star with a measured BP − RP colour is measured in the
//! image's three channels by aperture photometry. Its instrumental colours,
//! `−2.5 log10(R / G)` and `−2.5 log10(B / G)`, follow the catalogue colour
//! nearly linearly across ordinary stars, so a robust straight-line fit of
//! each against BP − RP says what the camera records for a star of any
//! colour. Evaluated at the white reference's colour — the Sun's by default —
//! the fits give the channel gains that render such a star neutral.
//!
//! This needs no filter or sensor curves: the stars themselves measure the
//! camera's response. Background neutralization then offsets each channel so
//! the sky's median is the same grey in all three.
//!
//! With the channels' filter and sensor curves
//! ([`ColorCalibrationOptions::spectral`]) the calibration is
//! spectrophotometric instead: each star's colours are predicted from its
//! spectrum through the curves ([`crate::spectral`]), and the fits find
//! only each channel's scale, the median offset of the measured colours
//! from the predicted ones. A narrow or lopsided spread of star colours
//! then still calibrates, and the white reference may be emission lines
//! rather than a star.

use crate::space::WorkingSpace;
use crate::{AffineTransform, Error, LinearImage, Result};
use rayon::prelude::*;
use seiza::catalog::gaia_dr4::{
    GaiaDr4Catalog, GaiaDr4Cell, GaiaDr4Cone, GaiaDr4QueryError, GaiaDr4Spectrum, GaiaDr4Star,
};
use seiza_stats::{median_in_place, robust_sigma_in_place};
use seiza_stretch::{ImageShape, StretchPlan, StretchStack};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// The Gaia BP − RP colour of the Sun, a G2V star (Casagrande &
/// VandenBerg 2018): the default white reference.
pub const SOLAR_BP_RP: f32 = 0.82;

const GAIA_DR3_EPOCH: f64 = 2016.0;

/// A catalogue star placed on the image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorReferenceStar {
    /// Zero-based pixel position, from the image's astrometric solution.
    pub x: f64,
    pub y: f64,
    /// Gaia G magnitude.
    pub g: f32,
    /// Gaia BP − RP colour, or `None` for a star that only counts as a
    /// neighbour: one without a colour, or whose colour is unreliable.
    pub bp_rp: Option<f32>,
    /// Gaia DR3 `source_id`, which finds the star's XP spectrum in
    /// [`ColorCalibrationOptions::star_spectra`].
    pub source_id: Option<i64>,
}

impl ColorReferenceStar {
    /// Place a Gaia star, given at epoch J2016.0, on an image observed at
    /// `epoch` (a Julian year such as 2024.9) through its solution `wcs`.
    /// Proper motions are in mas/yr, with `pmra` already multiplied by
    /// cos(dec). `None` when the star projects behind the tangent plane.
    #[allow(clippy::too_many_arguments)]
    pub fn from_gaia(
        wcs: &seiza::Wcs,
        ra: f64,
        dec: f64,
        pmra: Option<f64>,
        pmdec: Option<f64>,
        epoch: Option<f64>,
        g: f32,
        bp_rp: Option<f32>,
    ) -> Option<Self> {
        let years = epoch.map_or(0.0, |epoch| epoch - GAIA_DR3_EPOCH);
        let (ra, dec) = seiza::catalog::propagate_proper_motion(
            ra,
            dec,
            pmra.unwrap_or(0.0),
            pmdec.unwrap_or(0.0),
            years,
        );
        let (x, y) = wcs.world_to_pixel(ra, dec)?;
        Some(Self {
            x,
            y,
            g,
            bp_rp,
            source_id: None,
        })
    }
}

impl ColorReferenceStar {
    /// Whether this star can calibrate colour rather than only crowd others.
    fn colour(&self) -> Option<f32> {
        self.bp_rp
    }
}

/// A Gaia DR3 source as colour calibration uses it: ICRS position at
/// J2016.0, proper motion in mas/yr (`pmra` times cos(dec)), G magnitude,
/// BP − RP colour, RUWE, and Gaia DR3 `source_id`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaiaColorSource {
    pub ra: f64,
    pub dec: f64,
    pub pmra: Option<f64>,
    pub pmdec: Option<f64>,
    pub g: f32,
    pub bp_rp: Option<f32>,
    pub ruwe: Option<f32>,
    pub source_id: Option<i64>,
}

/// Every source on a `width` × `height` image observed at `epoch` (a Julian
/// year; `None` keeps J2016.0), placed through its solution `wcs`. Sources
/// without a BP − RP colour, or with a RUWE of 1.4 or more (likely binaries
/// or blends, whose colours mislead), keep no colour: they cannot calibrate,
/// but still disqualify the calibrators they crowd.
pub fn place_gaia_sources(
    wcs: &seiza::Wcs,
    width: usize,
    height: usize,
    epoch: Option<f64>,
    sources: &[GaiaColorSource],
) -> Vec<ColorReferenceStar> {
    sources
        .iter()
        .filter_map(|source| {
            ColorReferenceStar::from_gaia(
                wcs,
                source.ra,
                source.dec,
                source.pmra,
                source.pmdec,
                epoch,
                source.g,
                source
                    .bp_rp
                    .filter(|colour| colour.is_finite())
                    .filter(|_| source.ruwe.is_none_or(|ruwe| ruwe < 1.4)),
            )
            .map(|star| ColorReferenceStar {
                source_id: source.source_id,
                ..star
            })
        })
        .filter(|star| {
            star.x >= 0.0 && star.y >= 0.0 && star.x < width as f64 && star.y < height as f64
        })
        .collect()
}

/// How close, in arcseconds, a source without a `source_id` must lie to a
/// spectrum's star for [`GaiaSpectra::identify`] to take it as that star.
pub const SPECTRUM_MATCH_ARCSEC: f64 = 1.0;

/// A star's `source_id`, its J2016.0 `(ra, dec)` when known, and its
/// spectrum: one of [`GaiaSpectra::entries`].
type SpectrumEntry<'a> = (
    i64,
    Option<(f64, f64)>,
    &'a crate::spectral::SampledSpectrum,
);

/// Gaia XP spectra for a spectral calibration, by Gaia DR3 `source_id`.
/// A spectrum given with its star's J2016.0 position also finds a source
/// that has no `source_id`, such as the offline catalog's, by position.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GaiaSpectra {
    spectra: std::collections::HashMap<i64, crate::spectral::SampledSpectrum>,
    /// Declination, right ascension and `source_id`, by declination.
    positions: Vec<(f64, f64, i64)>,
}

impl FromIterator<(i64, Option<(f64, f64)>, crate::spectral::SampledSpectrum)> for GaiaSpectra {
    /// Spectra from `(source_id, Some((ra, dec)) or None, spectrum)`.
    fn from_iter<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = (i64, Option<(f64, f64)>, crate::spectral::SampledSpectrum)>,
    {
        let mut table = Self::default();
        for (source_id, position, spectrum) in iter {
            if let Some((ra, dec)) = position.filter(|(ra, dec)| ra.is_finite() && dec.is_finite())
            {
                table.positions.push((dec, ra, source_id));
            }
            table.spectra.insert(source_id, spectrum);
        }
        table
            .positions
            .sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        table
    }
}

impl GaiaSpectra {
    /// How many stars have a spectrum.
    pub fn len(&self) -> usize {
        self.spectra.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spectra.is_empty()
    }

    /// The spectrum of the star `source_id`.
    pub fn get(&self, source_id: i64) -> Option<&crate::spectral::SampledSpectrum> {
        self.spectra.get(&source_id)
    }

    /// Every spectrum as `(source_id, Some((ra, dec)) or None, spectrum)`,
    /// in `source_id` order: what [`GaiaSpectra::from_iter`] takes.
    pub fn entries(&self) -> Vec<SpectrumEntry<'_>> {
        let positions: std::collections::HashMap<i64, (f64, f64)> = self
            .positions
            .iter()
            .map(|&(dec, ra, source_id)| (source_id, (ra, dec)))
            .collect();
        let mut entries: Vec<_> = self
            .spectra
            .iter()
            .map(|(&source_id, spectrum)| (source_id, positions.get(&source_id).copied(), spectrum))
            .collect();
        entries.sort_by_key(|(source_id, _, _)| *source_id);
        entries
    }

    /// The `source_id` of the spectrum whose star lies within
    /// [`SPECTRUM_MATCH_ARCSEC`] of `(ra, dec)`, J2016.0 degrees: the
    /// nearest, when two do.
    pub fn identify(&self, ra: f64, dec: f64) -> Option<i64> {
        let reach = SPECTRUM_MATCH_ARCSEC / 3600.0;
        let first = self.positions.partition_point(|(d, _, _)| *d < dec - reach);
        self.positions[first..]
            .iter()
            .take_while(|(d, _, _)| *d <= dec + reach)
            .map(|(d, r, id)| (seiza::catalog::angular_separation_deg(ra, dec, *r, *d), *id))
            .filter(|(separation, _)| *separation <= reach)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, id)| id)
    }
}

/// Give each source without a `source_id`, such as the offline catalog's,
/// the id of the spectrum whose star lies at its position: a caller that
/// places sources itself for [`calibrate_color`] does this first, as
/// [`calibrate_color_image`] does.
pub fn identify_sources(sources: &mut [GaiaColorSource], spectra: &GaiaSpectra) {
    if spectra.is_empty() {
        return;
    }
    for source in sources {
        if source.source_id.is_none() {
            source.source_id = spectra.identify(source.ra, source.dec);
        }
    }
}

/// Settings for [`calibrate_color`].
#[derive(Clone, Debug, PartialEq)]
pub struct ColorCalibrationOptions {
    /// Julian year of the image for file-backed DR4 astrometry. None keeps J2017.5.
    pub observation_epoch: Option<f64>,
    /// The BP − RP colour rendered neutral: [`SOLAR_BP_RP`] by default.
    pub white_bp_rp: f32,
    /// Stars bluer or redder than this BP − RP range are left out of the
    /// fits: hot stars are few, and cool dwarfs bend away from a straight
    /// line.
    pub fit_bp_rp_range: (f32, f32),
    /// Aperture radius in pixels; `None` makes it twice the measured FWHM,
    /// enough to hold each channel's whole star even where colour changes
    /// the PSF.
    pub aperture_radius: Option<f64>,
    /// Robust sigma beyond which a star is rejected from a fit.
    pub rejection_sigma: f64,
    /// The fewest stars either fit may rest on.
    pub minimum_stars: usize,
    /// Offset each channel so the sky's median is the same in all three.
    pub neutralize_background: bool,
    /// The faintest G magnitude a calibrator may have. `None` makes it two
    /// magnitudes brighter than the faintest star supplied, so that every
    /// neighbour bright enough to disturb a calibrator's photometry is in
    /// the catalogue and can disqualify it.
    pub calibrator_max_g: Option<f32>,
    /// The channels' filter and sensor curves, for a spectrophotometric
    /// calibration; `None` fits lines against BP − RP with no curves.
    pub spectral: Option<crate::spectral::SpectralModel>,
    /// Gaia DR3 XP spectra, for a spectral calibration: a star with one is
    /// predicted from it rather than from a black body. A Gaia DR4 catalog
    /// has spectra of its own, and a star takes its spectrum from here only
    /// when the catalog has no usable one for it.
    pub star_spectra: std::sync::Arc<GaiaSpectra>,
}

impl Default for ColorCalibrationOptions {
    fn default() -> Self {
        Self {
            observation_epoch: None,
            white_bp_rp: SOLAR_BP_RP,
            fit_bp_rp_range: (0.0, 1.8),
            aperture_radius: None,
            rejection_sigma: 3.0,
            minimum_stars: 20,
            neutralize_background: true,
            calibrator_max_g: None,
            spectral: None,
            star_spectra: Default::default(),
        }
    }
}

/// How a calibration found its gains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum ColorCalibrationModel {
    /// Lines of instrumental colour against BP − RP, with no curves.
    #[default]
    Photometric,
    /// Offsets from the colours the filter and sensor curves predict.
    Spectral,
}

/// A straight-line fit of an instrumental colour against BP − RP.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColorFit {
    /// The instrumental colour, in magnitudes, at BP − RP = 0.
    pub intercept: f64,
    /// Magnitudes of instrumental colour per magnitude of BP − RP.
    pub slope: f64,
    /// Robust scatter of the stars about the line, in magnitudes.
    pub scatter: f64,
    /// Stars the fit kept after rejection.
    pub stars: usize,
}

impl ColorFit {
    /// The fitted instrumental colour of a star of colour `bp_rp`.
    pub fn at(&self, bp_rp: f64) -> f64 {
        self.intercept + self.slope * bp_rp
    }
}

/// One star's measurement, for diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColorStarMeasurement {
    pub x: f64,
    pub y: f64,
    pub g: f32,
    pub bp_rp: f32,
    /// Background-subtracted fluxes in R, G, B, aperture-corrected.
    pub flux: [f64; 3],
    /// Whether each fit (red, blue) kept the star.
    pub used: [bool; 2],
    /// Whether the star's Gaia XP spectrum predicted its colours, rather
    /// than a black body.
    #[serde(default)]
    pub xp_spectrum: bool,
}

/// The result of [`calibrate_color`]: per-channel gains and offsets, and
/// the evidence for them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColorCalibration {
    /// Multipliers for R, G, B; green's is 1.
    pub gains: [f32; 3],
    /// Offsets added after the gains, for background neutralization; zero
    /// without it.
    pub offsets: [f32; 3],
    /// Each channel's sky median before calibration.
    pub background: [f32; 3],
    /// How the gains were found, which says what the fits hold.
    #[serde(default)]
    pub model: ColorCalibrationModel,
    /// `−2.5 log10(R / G)` against BP − RP. In a spectral calibration, the
    /// measured colour less the predicted one: its intercept is the
    /// channel's scale in magnitudes and its slope is 0.
    pub red_fit: ColorFit,
    /// `−2.5 log10(B / G)`, as `red_fit` is.
    pub blue_fit: ColorFit,
    /// The white reference's BP − RP.
    pub white_bp_rp: f32,
    /// The aperture radius used, in pixels.
    pub aperture_radius: f64,
    /// Per-channel factors that carried aperture fluxes to total fluxes,
    /// relative to green.
    pub aperture_correction: [f64; 3],
    /// Catalogue stars offered, and those measured cleanly in all channels.
    pub stars_offered: usize,
    pub stars_measured: usize,
    /// Measured stars whose colours a Gaia XP spectrum predicted.
    #[serde(default)]
    pub stars_with_spectra: usize,
    /// Every cleanly measured star.
    pub measurements: Vec<ColorStarMeasurement>,
    /// The space the calibrated image is in: the spectral model's
    /// [`crate::spectral::SpectralModel::space`]. `None` leaves the image in
    /// the camera's channels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub space: Option<WorkingSpace>,
    /// From the camera's channels, after the gains and offsets, to linear
    /// light in [`ColorCalibration::space`], by rows: the model's
    /// [`crate::spectral::CameraMatrix::to_space`]. Each row sums to 1.
    /// Present exactly when `space` is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matrix: Option<[[f32; 3]; 3]>,
}

impl ColorCalibration {
    /// Counts for the red/green and blue/green fits, each as [XP, BP−RP model].
    /// Clipped stars do not contribute to that channel's counts.
    pub fn prediction_counts(&self) -> [[usize; 2]; 2] {
        [0, 1].map(|channel| {
            let mut counts = [0, 0];
            for star in self.measurements.iter().filter(|s| s.used[channel]) {
                counts[usize::from(!star.xp_spectrum)] += 1;
            }
            counts
        })
    }
    /// Scale and offset each channel of a linear RGB image in place, then,
    /// with a [`ColorCalibration::space`], carry it into that space as
    /// [`apply_color_matrix`] does. Non-finite samples are left as they
    /// are.
    pub fn apply(&self, image: &mut LinearImage) -> Result<()> {
        if image.channels != 3 {
            return Err(Error::Color(
                "colour calibration needs a three-channel image".into(),
            ));
        }
        apply_color_gains(&mut image.data, self.gains, self.offsets)?;
        match (self.matrix, self.space) {
            (Some(matrix), Some(space)) => apply_color_matrix(&mut image.data, matrix, space),
            (None, None) => Ok(()),
            _ => Err(Error::Color(
                "a colour calibration has a matrix exactly when it has a space".into(),
            )),
        }
    }
}

/// Carry interleaved linear RGB samples through `matrix`, by rows, into
/// `space`'s primaries, in place: what [`ColorCalibration::apply`] does
/// after the gains and offsets. A colour the camera saw outside the space
/// comes out with a negative channel; it is brought inside as
/// [`crate::space::within_gamut`] does, toward the gray of its luminance,
/// so it keeps its brightness and hue and loses saturation. Non-finite
/// samples are left as they are.
///
/// A pixel no brighter than the image's own noise is left as the matrix
/// gives it, negative channels and all. In a sky levelled to zero, noise
/// alone puts a channel below zero in most pixels, and bringing in only
/// those above zero would tint the sky and flatten its noise. The noise is
/// measured from the samples, so pass a whole image rather than its parts.
///
/// Fails when `samples` is empty or not a multiple of three, or when the
/// matrix is not finite.
pub fn apply_color_matrix(
    samples: &mut [f32],
    matrix: [[f32; 3]; 3],
    space: WorkingSpace,
) -> Result<()> {
    if samples.is_empty() || !samples.len().is_multiple_of(3) {
        return Err(Error::Color(
            "an RGB image has a nonzero multiple of three samples".into(),
        ));
    }
    if matrix.iter().flatten().any(|value| !value.is_finite()) {
        return Err(Error::Color("a colour matrix must be finite".into()));
    }
    let weights = space.luma_weights();
    let luminance_of = |light: [f32; 3]| {
        weights[0].mul_add(
            light[0],
            weights[1].mul_add(light[1], weights[2] * light[2]),
        )
    };
    let noise = luminance_noise(samples, |pixel| {
        luminance_of(crate::space::apply(matrix, pixel))
    });
    let (from, to) = (GAMUT_NOISE.0 * noise, GAMUT_NOISE.1 * noise);
    samples.par_chunks_mut(3 * 4096).for_each(|pixels| {
        for pixel in pixels.as_chunks_mut::<3>().0.iter_mut() {
            if pixel.iter().any(|value| !value.is_finite()) {
                continue;
            }
            let light = crate::space::apply(matrix, *pixel);
            let luminance = luminance_of(light);
            *pixel = if luminance <= from {
                light
            } else if luminance >= to {
                crate::space::within_gamut(light, weights)
            } else {
                let share = (luminance - from) / (to - from);
                let inside = crate::space::within_gamut(light, weights);
                std::array::from_fn(|channel| {
                    share.mul_add(inside[channel] - light[channel], light[channel])
                })
            };
        }
    });
    Ok(())
}

/// The luminance, in multiples of the image's noise, up to which
/// [`apply_color_matrix`] leaves a color outside the space alone, and from
/// which it brings the color all the way inside.
const GAMUT_NOISE: (f32, f32) = (3.0, 6.0);

/// The noise of an image of interleaved RGB samples, as the standard
/// deviation of what `luminance` gives a pixel: from the differences between
/// neighboring pixels, which a nebula hardly changes. 0 for an image too
/// small to measure.
fn luminance_noise(samples: &[f32], luminance: impl Fn([f32; 3]) -> f32) -> f32 {
    const FEWEST: usize = 1024;
    const PAIRS: usize = 65_536;
    let pixels = samples.as_chunks::<3>().0;
    if pixels.len() < FEWEST {
        return 0.0;
    }
    let step = (pixels.len() / PAIRS).max(1);
    let mut differences: Vec<f32> = pixels
        .windows(2)
        .step_by(step)
        .map(|pair| luminance(pair[1]) - luminance(pair[0]))
        .filter(|difference| difference.is_finite())
        .map(f32::abs)
        .collect();
    if differences.len() < FEWEST / 2 {
        return 0.0;
    }
    // The median absolute difference of two samples, as a standard
    // deviation of one.
    median_in_place(&mut differences).unwrap_or(0.0) * 1.4826 / std::f32::consts::SQRT_2
}

/// Scale and offset each channel of interleaved linear RGB samples in place:
/// each finite sample becomes `sample * gain + offset` for its channel, and
/// non-finite samples are left as they are. This is what
/// [`ColorCalibration::apply`] does, for a caller that holds only the gains
/// and offsets, or the samples in its own buffer.
///
/// Fails when `samples` is empty or not a multiple of three, or when a gain
/// or offset is not finite.
pub fn apply_color_gains(samples: &mut [f32], gains: [f32; 3], offsets: [f32; 3]) -> Result<()> {
    if samples.is_empty() || !samples.len().is_multiple_of(3) {
        return Err(Error::Color(
            "an RGB image has a nonzero multiple of three samples".into(),
        ));
    }
    if gains.iter().chain(&offsets).any(|value| !value.is_finite()) {
        return Err(Error::Color("gains and offsets must be finite".into()));
    }
    samples.par_chunks_mut(3 * 4096).for_each(|pixels| {
        for pixel in pixels.as_chunks_mut::<3>().0.iter_mut() {
            for (channel, value) in pixel.iter_mut().enumerate() {
                if value.is_finite() {
                    *value = value.mul_add(gains[channel], offsets[channel]);
                }
            }
        }
    });
    Ok(())
}

/// Render neutral the pixels a stack's clipped raw samples reached, as
/// [`seiza_stacking::LiveStacker::clipped_fraction`] gives them: each pixel's
/// channels rise toward its brightest channel by a smooth step of its
/// clipped fraction, from none at [`CLIPPED_FADE`]'s first fraction to all
/// the way at its second. A clipped sample records only that the sky was at
/// least that bright, and a stack leaves a clipped star core at a different
/// level in each channel, which colour calibration's gains would tint. Run
/// it after calibration, on the calibrated image.
///
/// A star clipped in every frame has a core whose fraction steps from one
/// to nothing within a pixel or two, and a neutral core set hard against
/// its coloured halo reads as a disc pasted on. So the map is feathered
/// first: each pixel takes the larger of its own fraction and the
/// fraction blurred over [`CLIPPED_FEATHER`], which leaves a fully clipped
/// core fully neutral and fades the neutral into the halo over a few
/// pixels.
///
/// `clipped` is a mono map of the image's grid, or of a grid it is a whole
/// multiple of, such as a drizzled stack's: each pixel reads the map's pixel
/// it lies in. Channels only rise; pixels with a non-finite sample, and
/// those the map does not reach, are left as they are. Fails unless the
/// image is RGB and the map mono, with each of its sides dividing the
/// image's.
pub fn neutralize_clipped(image: &mut LinearImage, clipped: &LinearImage) -> Result<()> {
    if image.channels != 3 {
        return Err(Error::Color(
            "only an RGB image's clipped pixels can be rendered neutral".into(),
        ));
    }
    if clipped.channels != 1
        || clipped.width == 0
        || clipped.height == 0
        || !image.width.is_multiple_of(clipped.width)
        || !image.height.is_multiple_of(clipped.height)
    {
        return Err(Error::Color(format!(
            "a {}x{} clipped map does not fit a {}x{} image",
            clipped.width, clipped.height, image.width, image.height
        )));
    }
    let (x_scale, y_scale) = (image.width / clipped.width, image.height / clipped.height);
    let (start, end) = CLIPPED_FADE;
    let width = image.width;
    let feathered = feathered(clipped);
    image
        .data
        .par_chunks_mut(width * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let start_of_row = (y / y_scale) * clipped.width;
            let map_row = &clipped.data[start_of_row..][..clipped.width];
            let feathered_row = &feathered[start_of_row..][..clipped.width];
            for (x, pixel) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                if !map_row[x / x_scale].is_finite() || pixel.iter().any(|value| !value.is_finite())
                {
                    continue;
                }
                let fraction = feathered_row[x / x_scale];
                let t = ((fraction - start) / (end - start)).clamp(0.0, 1.0);
                let weight = t * t * (3.0 - 2.0 * t);
                if weight <= 0.0 {
                    continue;
                }
                let top = pixel.iter().copied().fold(f32::MIN, f32::max);
                for value in pixel.iter_mut() {
                    *value += weight * (top - *value);
                }
            }
        });
    Ok(())
}

/// Give the pixels a stack's clipped raw samples reached the colour of the
/// unclipped light around them, where [`neutralize_clipped`] renders them
/// neutral. Run it after calibration, on the calibrated image.
///
/// A clipped sample records only that the sky was at least that bright, so
/// a clipped core has no colour of its own: the stack leaves it at a
/// different level in each channel, which colour calibration's gains tint.
/// Rendered neutral, every star bright enough to clip is white in the
/// middle, whatever its colour. The star's own light just outside the core
/// did not clip, and has the star's colour. So each clipped pixel looks
/// outward in eight directions for the first pixel the map does not mark,
/// up to [`CLIPPED_REACH`] map pixels away, and takes the mean of what it
/// finds: each one's channels over its brightest. The pixel keeps its
/// brightest channel's level and takes that colour, by the same smooth step
/// of its feathered clipped fraction as [`neutralize_clipped`] uses.
///
/// A pixel that finds no unclipped light in any direction, as in the
/// middle of a clipped area wider than the reach, is rendered neutral. So
/// is one whose surroundings are not brighter than nothing. `clipped`, the
/// pixels left alone and the errors are as for [`neutralize_clipped`].
pub fn recolor_clipped(image: &mut LinearImage, clipped: &LinearImage) -> Result<()> {
    if image.channels != 3 {
        return Err(Error::Color(
            "only an RGB image's clipped pixels can be given a colour".into(),
        ));
    }
    if clipped.channels != 1
        || clipped.width == 0
        || clipped.height == 0
        || !image.width.is_multiple_of(clipped.width)
        || !image.height.is_multiple_of(clipped.height)
    {
        return Err(Error::Color(format!(
            "a {}x{} clipped map does not fit a {}x{} image",
            clipped.width, clipped.height, image.width, image.height
        )));
    }
    let (x_scale, y_scale) = (image.width / clipped.width, image.height / clipped.height);
    let (map_width, map_height) = (clipped.width, clipped.height);
    let (start, end) = CLIPPED_FADE;
    let feathered = feathered(clipped);
    let weight_at = |at: usize| {
        let t = ((feathered[at] - start) / (end - start)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    // The image pixel in the middle of a map pixel, with every sample
    // finite, or none.
    let width = image.width;
    let source = &image.data;
    let sample = |map_x: usize, map_y: usize| -> Option<[f32; 3]> {
        let (x, y) = (map_x * x_scale + x_scale / 2, map_y * y_scale + y_scale / 2);
        let at = (y * width + x) * 3;
        let pixel = [source[at], source[at + 1], source[at + 2]];
        pixel.iter().all(|value| value.is_finite()).then_some(pixel)
    };
    // Each marked map pixel's colour: its channels as shares of its
    // brightest, from the unclipped light around it. `None` is neutral.
    const DIRECTIONS: [(isize, isize); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ];
    // Few map pixels are marked, so their colours are worked out first,
    // from the image as it was, and the image is changed afterwards.
    let marked: Vec<(usize, f32, [f32; 3])> = (0..map_width * map_height)
        .into_par_iter()
        .filter_map(|at| {
            let weight = weight_at(at);
            if weight <= 0.0 || !clipped.data[at].is_finite() {
                return None;
            }
            let (x, y) = ((at % map_width) as isize, (at / map_width) as isize);
            let (mut sum, mut found) = ([0.0_f64; 3], 0_u32);
            for (dx, dy) in DIRECTIONS {
                for step in 1..=CLIPPED_REACH as isize {
                    let (px, py) = (x + dx * step, y + dy * step);
                    if px < 0 || py < 0 || px >= map_width as isize || py >= map_height as isize {
                        break;
                    }
                    let other = py as usize * map_width + px as usize;
                    if weight_at(other) > 0.0 {
                        continue;
                    }
                    if let Some(pixel) = sample(px as usize, py as usize) {
                        let top = pixel.iter().copied().fold(f32::MIN, f32::max);
                        if top > 0.0 {
                            for (sum, value) in sum.iter_mut().zip(pixel) {
                                *sum += f64::from(value.max(0.0) / top);
                            }
                            found += 1;
                        }
                    }
                    break;
                }
            }
            let top = sum.iter().copied().fold(0.0_f64, f64::max);
            let colour = if found > 0 && top > 0.0 {
                sum.map(|share| (share / top) as f32)
            } else {
                [1.0; 3]
            };
            Some((at, weight, colour))
        })
        .collect();
    for (at, weight, colour) in marked {
        let (map_x, map_y) = (at % map_width, at / map_width);
        for y in map_y * y_scale..(map_y + 1) * y_scale {
            for x in map_x * x_scale..(map_x + 1) * x_scale {
                let pixel = &mut image.data[(y * width + x) * 3..][..3];
                if pixel.iter().any(|value| !value.is_finite()) {
                    continue;
                }
                let top = pixel.iter().copied().fold(f32::MIN, f32::max);
                for (value, share) in pixel.iter_mut().zip(colour) {
                    *value += weight * (top * share - *value);
                }
            }
        }
    }
    Ok(())
}

/// How far, in map pixels, [`recolor_clipped`] looks from a clipped pixel
/// for unclipped light: wider than the clipped core of any but the
/// brightest stars of a field.
const CLIPPED_REACH: usize = 48;

/// The clipped fractions over which [`neutralize_clipped`] fades a pixel to
/// neutral: none at or below the first, all the way from the second. A
/// clipped core reaches every frame; a pixel a few frames clipped in, at a
/// star's edge, keeps most of its colour.
const CLIPPED_FADE: (f32, f32) = (0.05, 0.5);

/// The radius, in map pixels, of the box [`neutralize_clipped`] blurs its
/// map with, twice: about a Gaussian of two pixels' sigma, reaching four.
const CLIPPED_FEATHER: usize = 2;

/// `map` with each fraction raised to its blur over [`CLIPPED_FEATHER`]
/// where that is larger, reading a non-finite fraction as none.
fn feathered(map: &LinearImage) -> Vec<f32> {
    let (width, height) = (map.width, map.height);
    let base = map
        .data
        .iter()
        .map(|&value| {
            if value.is_finite() {
                value.clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect::<Vec<_>>();
    let mut blurred = base.clone();
    for _ in 0..2 {
        blurred = box_blur(&blurred, width, height, CLIPPED_FEATHER);
    }
    base.iter()
        .zip(&blurred)
        .map(|(&value, &blur)| value.max(blur))
        .collect()
}

/// The mean of each value's `(2 radius + 1)`-square box, the box cut short
/// at the edges, rows then columns.
fn box_blur(values: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    let line = |input: &[f32], output: &mut [f32]| {
        let length = input.len();
        let mut sum = input[..radius.min(length)].iter().sum::<f32>();
        for (index, value) in output.iter_mut().enumerate() {
            if index + radius < length {
                sum += input[index + radius];
            }
            if index > radius {
                sum -= input[index - radius - 1];
            }
            let count = (index + radius + 1).min(length) - index.saturating_sub(radius);
            *value = sum / count as f32;
        }
    };
    let mut rows = vec![0.0_f32; values.len()];
    rows.par_chunks_mut(width)
        .zip(values.par_chunks(width))
        .for_each(|(output, input)| line(input, output));
    let mut transposed = vec![0.0_f32; values.len()];
    for (y, row) in rows.chunks(width).enumerate() {
        for (x, &value) in row.iter().enumerate() {
            transposed[x * height + y] = value;
        }
    }
    let mut columns = vec![0.0_f32; values.len()];
    columns
        .par_chunks_mut(height)
        .zip(transposed.par_chunks(height))
        .for_each(|(output, input)| line(input, output));
    let mut blurred = vec![0.0_f32; values.len()];
    for (x, column) in columns.chunks(height).enumerate() {
        for (y, &value) in column.iter().enumerate() {
            blurred[y * width + x] = value;
        }
    }
    blurred
}

/// Fit channel gains (and background offsets) that render a star of the
/// white reference's colour neutral, from catalogue stars on the image.
///
/// `image` is linear RGB, background not yet removed. Stars too close to an
/// edge, saturated in any channel, blended with a catalogue neighbour, or
/// too faint to measure in every channel are left out. Fails when fewer than
/// [`ColorCalibrationOptions::minimum_stars`] stars remain for either fit.
pub fn calibrate_color(
    image: &LinearImage,
    stars: &[ColorReferenceStar],
    options: &ColorCalibrationOptions,
) -> Result<ColorCalibration> {
    fit_color(image, stars, options, &Default::default()).map_err(|skip| Error::Color(skip.detail))
}

/// [`calibrate_color`], saying why it could not calibrate.
fn fit_color(
    image: &LinearImage,
    stars: &[ColorReferenceStar],
    options: &ColorCalibrationOptions,
    uncertainties: &CatalogErrors,
) -> std::result::Result<ColorCalibration, ColorCalibrationSkip> {
    if image.channels != 3 {
        return Err(ColorCalibrationSkip::new(
            ColorCalibrationSkipReason::NotRgb,
            "colour calibration needs a three-channel image",
        ));
    }
    if !options.white_bp_rp.is_finite()
        || !(options.rejection_sigma.is_finite() && options.rejection_sigma > 0.0)
        || options.fit_bp_rp_range.0 >= options.fit_bp_rp_range.1
        || options
            .aperture_radius
            .is_some_and(|radius| !(radius.is_finite() && radius >= 1.0))
        || options.minimum_stars < 3
    {
        return Err(ColorCalibrationSkip::new(
            ColorCalibrationSkipReason::InvalidOptions,
            "invalid colour calibration options",
        ));
    }
    let white = f64::from(options.white_bp_rp);
    // The spectral model's prediction for the white reference, found
    // before any star is measured so a model that cannot run says so.
    let invalid = |error: Error| {
        ColorCalibrationSkip::new(
            ColorCalibrationSkipReason::InvalidOptions,
            error.to_string(),
        )
    };
    let spectral_white = match &options.spectral {
        Some(model) => Some(
            model
                .validate()
                .and_then(|()| model.white_colors(white))
                .map_err(invalid)?,
        ),
        None => None,
    };
    // With a space, the matrix from the calibrated channels into it.
    let space_matrix = match &options.spectral {
        Some(model) => match model.space {
            Some(space) => Some((
                space,
                model.camera_matrix(white).map_err(invalid)?.to_space(space),
            )),
            None => None,
        },
        None => None,
    };
    let ceilings = channel_ceilings(image);
    let fwhm = measure_fwhm(image, stars, &ceilings);
    let aperture_radius = match options.aperture_radius {
        Some(radius) => radius,
        None => {
            2.0 * fwhm.ok_or_else(|| {
                ColorCalibrationSkip::new(
                    ColorCalibrationSkipReason::TooFewStars,
                    "too few clean catalogue stars to measure the image's FWHM",
                )
            })?
        }
    }
    .max(2.0);
    // A star's profile width, for telling a saturated flat top from a peak.
    let sigma = fwhm.unwrap_or(aperture_radius / 2.0) / 2.3548;
    let geometry = ApertureGeometry::new(aperture_radius, sigma);
    let faintest = stars.iter().map(|star| star.g).fold(f32::MIN, f32::max);
    let calibrator_max_g = options.calibrator_max_g.unwrap_or(faintest - 2.0);
    // Every supplied star, coloured or not, counts as a neighbour when its
    // light reaches into the aperture: within the aperture radius plus
    // three of its sigmas. The sky annulus takes a median, which a
    // neighbour or two there does not move.
    let isolated = isolated_stars(stars, geometry.reach());
    // Each measured star, with its XP spectrum when a spectral calibration
    // has one for it.
    let (mut measurements, catalog_noise): (Vec<_>, Vec<_>) = isolated
        .par_iter()
        .filter(|star| star.g <= calibrator_max_g)
        .filter_map(|star| {
            let bp_rp = star.colour()?;
            let (x, y) = refine_centroid(image, star.x, star.y, aperture_radius)?;
            let (flux, relative_noise) = measure(image, x, y, &geometry, &ceilings)?;
            let spectrum = options
                .spectral
                .as_ref()
                .and(star.source_id)
                .and_then(|id| options.star_spectra.get(id));
            Some((
                ColorStarMeasurement {
                    x,
                    y,
                    g: star.g,
                    bp_rp,
                    flux,
                    used: [false; 2],
                    xp_spectrum: spectrum.is_some(),
                },
                (
                    spectrum,
                    relative_noise,
                    star.source_id.and_then(|id| uncertainties.get(&id)),
                ),
            ))
        })
        .unzip();
    let spectra: Vec<_> = catalog_noise.iter().map(|entry| entry.0).collect();
    // Colour changes a star's profile: optics, seeing and demosaicing all
    // spread red light further than green, so a fixed aperture misses a
    // different share of each channel. Bright, isolated stars measured in
    // an aperture twice as large say how much each channel misses.
    let aperture_correction =
        aperture_correction(image, stars, &measurements, &geometry, &ceilings);
    for measurement in &mut measurements {
        for (flux, correction) in measurement.flux.iter_mut().zip(aperture_correction) {
            *flux *= correction;
        }
    }
    let in_range =
        |bp_rp: f32| (options.fit_bp_rp_range.0..=options.fit_bp_rp_range.1).contains(&bp_rp);
    // Each star's predicted colours, for a spectral calibration: the fits
    // then take what the measurement adds to them.
    let predicted: Vec<[f64; 2]> = match &options.spectral {
        Some(model) => measurements
            .par_iter()
            .zip(&spectra)
            .map(|(star, spectrum)| match spectrum {
                Some(spectrum) => model.spectrum_colors(spectrum, f64::from(star.bp_rp)),
                None => model.star_colors(f64::from(star.bp_rp)),
            })
            .collect(),
        None => vec![[0.0; 2]; measurements.len()],
    };
    let mut fit_channel = |channel: usize, slot: usize| {
        let points = measurements
            .iter()
            .enumerate()
            .filter(|(_, star)| in_range(star.bp_rp))
            .map(|(index, star)| {
                (
                    index,
                    f64::from(star.bp_rp),
                    -2.5 * (star.flux[channel] / star.flux[1]).log10() - predicted[index][slot],
                )
            })
            .collect::<Vec<_>>();
        let fitted = if options.spectral.is_some() {
            robust_offset(&points, options.rejection_sigma)
        } else {
            robust_line(&points, options.rejection_sigma)
        };
        let (mut fit, kept) = fitted.ok_or_else(|| {
            ColorCalibrationSkip::new(
                ColorCalibrationSkipReason::TooFewStars,
                format!(
                    "only {} catalogue stars measured cleanly; a colour fit needs more",
                    points.len()
                ),
            )
        })?;
        if fit.stars < options.minimum_stars {
            return Err(ColorCalibrationSkip::new(
                ColorCalibrationSkipReason::TooFewStars,
                format!(
                    "only {} stars survived the {} colour fit; at least {} are needed",
                    fit.stars,
                    if channel == 0 { "red" } else { "blue" },
                    options.minimum_stars
                ),
            ));
        }
        if !uncertainties.is_empty() {
            let samples = kept
                .iter()
                .map(|&i| {
                    let star = &measurements[i];
                    let x = f64::from(star.bp_rp);
                    let y = -2.5 * (star.flux[channel] / star.flux[1]).log10() - predicted[i][slot];
                    let (_, noise, errors) = catalog_noise[i];
                    let sky = MAG_FACTOR.powi(2) * (noise[channel].powi(2) + noise[1].powi(2));
                    let variance = errors
                        .and_then(|e| e.variance(options.spectral.as_ref(), x, slot, fit.slope));
                    (x, y, sky, variance)
                })
                .collect::<Vec<_>>();
            refine_color_fit(&mut fit, &samples, options.spectral.is_none());
        }
        for index in kept {
            measurements[index].used[slot] = true;
        }
        Ok::<_, ColorCalibrationSkip>(fit)
    };
    let red_fit = fit_channel(0, 0)?;
    let blue_fit = fit_channel(2, 1)?;
    // A white-reference star records R/G = 10^(−0.4 r): the gain undoes it.
    // Spectrally, r is the channel's offset plus the white's predicted
    // colour.
    let white_colors = match spectral_white {
        Some(colors) => [
            red_fit.intercept + colors[0],
            blue_fit.intercept + colors[1],
        ],
        None => [red_fit.at(white), blue_fit.at(white)],
    };
    let gains = [
        10f64.powf(0.4 * white_colors[0]) as f32,
        1.0,
        10f64.powf(0.4 * white_colors[1]) as f32,
    ];
    if gains.iter().any(|gain| !(gain.is_finite() && *gain > 0.0)) {
        return Err(ColorCalibrationSkip::new(
            ColorCalibrationSkipReason::FitFailed,
            format!("the colour fits gave unusable gains {gains:?}"),
        ));
    }
    let background = sky_medians(image);
    let offsets = if options.neutralize_background {
        let target = gains[1] * background[1];
        [
            target - gains[0] * background[0],
            0.0,
            target - gains[2] * background[2],
        ]
    } else {
        [0.0; 3]
    };
    Ok(ColorCalibration {
        gains,
        offsets,
        background,
        model: if options.spectral.is_some() {
            ColorCalibrationModel::Spectral
        } else {
            ColorCalibrationModel::Photometric
        },
        red_fit,
        blue_fit,
        white_bp_rp: options.white_bp_rp,
        aperture_radius,
        aperture_correction,
        stars_offered: stars.len(),
        stars_measured: measurements.len(),
        stars_with_spectra: spectra.iter().filter(|spectrum| spectrum.is_some()).count(),
        measurements,
        space: space_matrix.map(|(space, _)| space),
        matrix: space_matrix.map(|(_, matrix)| matrix),
    })
}

/// The faintest Gaia G the offline photometry catalog holds.
const GAIA_PHOTOMETRY_MAX_G: f32 = 15.0;

/// Why an image was not colour calibrated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorCalibrationSkipReason {
    /// The image has no astrometric solution.
    NoSolution,
    /// No Gaia photometry catalog is installed, or it could not be read.
    NoCatalog,
    /// No Gaia star with a colour falls on the image.
    NoStars,
    /// Too few stars measured cleanly for the colour fits.
    TooFewStars,
    /// The image is not three-channel RGB.
    NotRgb,
    /// The calibration options are out of range.
    InvalidOptions,
    /// The colour fits ran but gave no usable gains.
    FitFailed,
}

/// Why an image was not colour calibrated, with the details.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColorCalibrationSkip {
    pub reason: ColorCalibrationSkipReason,
    pub detail: String,
}

impl ColorCalibrationSkip {
    fn new(reason: ColorCalibrationSkipReason, detail: impl Into<String>) -> Self {
        Self {
            reason,
            detail: detail.into(),
        }
    }
}

/// What [`calibrate_color_image`] did: the calibration it applied, or why
/// it left the image as it was.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ColorCalibrationOutcome {
    Calibrated(ColorCalibration),
    Skipped(ColorCalibrationSkip),
}

impl ColorCalibrationOutcome {
    /// The calibration applied, if any.
    pub fn calibration(&self) -> Option<&ColorCalibration> {
        match self {
            Self::Calibrated(calibration) => Some(calibration),
            Self::Skipped(_) => None,
        }
    }
}

/// Where colour calibration finds Gaia colours.
#[derive(Clone, Copy)]
pub enum GaiaColors<'a> {
    /// The offline Gaia photometry catalog (`stars-gaia-photometry.bin`),
    /// already open. Its positions are at its own epoch.
    Catalog(&'a seiza::catalog::PhotometryCatalog),
    /// Regional Gaia DR4 catalog containing the photometry and any XP
    /// spectra at J2017.5.
    Dr4Catalog(&'a seiza::catalog::gaia_dr4::GaiaDr4Catalog),
    /// An offline catalog at this path, or with `None` wherever Seiza's
    /// catalogs are installed. A Gaia DR4 catalog can be supplied as a file.
    CatalogPath(Option<&'a Path>),
    /// Sources the caller has, such as an archive query, at J2016.0 with
    /// proper motions; `epoch` is the observation's Julian year.
    Sources {
        sources: &'a [GaiaColorSource],
        epoch: Option<f64>,
    },
}

/// Which Gaia colours [`GaiaColors::stars_on`] gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaiaColorUse {
    /// The colours a calibration fits against: a star whose colour is
    /// unreliable (a RUWE of 1.4 or more, likely a binary or a blend) is
    /// listed with none.
    Calibrate,
    /// Every colour the catalogue has, for drawing a star in it: an
    /// unreliable colour is still near the star's, and near enough to
    /// show.
    Show,
}

impl GaiaColors<'_> {
    /// The Gaia stars on a `width` × `height` image solved by `wcs`, each
    /// at its pixel, with the colours `colors` asks for: what
    /// [`calibrate_color_image`] fits against, or what
    /// [`crate::StarTints::from_catalog`] draws stars in.
    pub fn stars_on(
        &self,
        wcs: &seiza::Wcs,
        width: usize,
        height: usize,
        colors: GaiaColorUse,
    ) -> Result<Vec<ColorReferenceStar>> {
        let (sources, epoch) = match *self {
            GaiaColors::Catalog(catalog) => {
                (catalog_sources(catalog, wcs, width, height, colors), None)
            }
            GaiaColors::CatalogPath(path) => {
                let path = seiza::data_paths::gaia_photometry(path)
                    .map_err(|error| Error::Color(error.to_string()))?
                    .ok_or_else(|| {
                        Error::Color("no Gaia photometry catalog is installed".into())
                    })?;
                let opened = OpenGaiaCatalog::open(&path).map_err(|error| {
                    Error::Color(format!("could not open {}: {error}", path.display()))
                })?;
                return match opened {
                    OpenGaiaCatalog::Dr3(catalog) => {
                        GaiaColors::Catalog(&catalog).stars_on(wcs, width, height, colors)
                    }
                    OpenGaiaCatalog::Dr4(catalog) => {
                        GaiaColors::Dr4Catalog(&catalog).stars_on(wcs, width, height, colors)
                    }
                };
            }
            GaiaColors::Dr4Catalog(catalog) => {
                let rows = dr4_image_rows(
                    catalog,
                    wcs,
                    width,
                    height,
                    catalog.coverage().max_mag,
                    None,
                )
                .map_err(|error| Error::Color(error.to_string()))?;
                (
                    rows.iter()
                        .map(|row| dr4_source(row, colors, None))
                        .collect(),
                    None,
                )
            }
            GaiaColors::Sources { sources, epoch } => {
                let mut sources = sources.to_vec();
                if colors == GaiaColorUse::Show {
                    // Placing a source drops the colour of one with a high
                    // RUWE.
                    for source in &mut sources {
                        source.ruwe = None;
                    }
                }
                (sources, epoch)
            }
        };
        Ok(place_gaia_sources(wcs, width, height, epoch, &sources))
    }
}

/// The solution of an image made from a solved one by a pixel mapping, such
/// as registration, a turn or a crop. `source_to_image` takes the solved
/// image's pixels to the new image's, both counted from 0 with pixel
/// centres on whole numbers (as `crpix` is here; a FITS header's is 1
/// more). A crop at `(x, y)` is a translation by `(-x, -y)`; a half turn of
/// a `w` × `h` image takes `x` to `w − 1 − x` and `y` to `h − 1 − y`; a
/// change of grid, such as drizzle or binning, is
/// [`AffineTransform::scale_about_pixel_centres`]. Mappings chain with
/// [`AffineTransform::then`].
///
/// Fails when the mapping cannot be inverted, or when the solution carries
/// SIP distortion and the mapping is more than a translation: the
/// distortion terms are not re-expanded for a turn or a change of scale.
pub fn transform_wcs(wcs: &seiza::Wcs, source_to_image: AffineTransform) -> Result<seiza::Wcs> {
    source_to_image.validate()?;
    let [[a, b], [c, d]] = source_to_image.matrix;
    // A fitted mapping that is a translation in all but rounding still is one.
    let near = |value: f64, target: f64| (value - target).abs() <= 1e-9;
    let translation_only = near(a, 1.0) && near(b, 0.0) && near(c, 0.0) && near(d, 1.0);
    if wcs.sip.is_some() && !translation_only {
        return Err(Error::Registration(
            "SIP distortion does not carry through a turn or a change of scale".into(),
        ));
    }
    // world(p') = world_source(A⁻¹ (p' − t)), so CD' = CD · A⁻¹ and
    // CRPIX' = A · CRPIX + t.
    let determinant = a.mul_add(d, -b * c);
    let inverse = [
        [d / determinant, -b / determinant],
        [-c / determinant, a / determinant],
    ];
    let cd = wcs.cd;
    let product = |row: usize, column: usize| {
        cd[row][0].mul_add(inverse[0][column], cd[row][1] * inverse[1][column])
    };
    let crpix = source_to_image.apply(wcs.crpix.0, wcs.crpix.1);
    Ok(seiza::Wcs {
        crval: wcs.crval,
        crpix,
        cd: [
            [product(0, 0), product(0, 1)],
            [product(1, 0), product(1, 1)],
        ],
        sip: wcs.sip.clone(),
    })
}

/// The sky circle that holds a `width` × `height` image: its centre and
/// radius in degrees.
fn image_field(wcs: &seiza::Wcs, width: usize, height: usize) -> ((f64, f64), f64) {
    let middle = seiza::image_center(width as u32, height as u32);
    let center = wcs.pixel_to_world(middle.0, middle.1);
    let (right, bottom) = (width as f64 - 0.5, height as f64 - 0.5);
    let radius = [(-0.5, -0.5), (right, -0.5), (-0.5, bottom), (right, bottom)]
        .into_iter()
        .map(|(x, y)| {
            let corner = wcs.pixel_to_world(x, y);
            seiza::catalog::angular_separation_deg(center.0, center.1, corner.0, corner.1)
        })
        .fold(0.0_f64, f64::max);
    (center, radius * 1.02)
}

fn dr4_image_cone(
    (ra, dec): (f64, f64),
    radius_deg: f64,
    max_mag: f32,
    epoch: Option<f64>,
) -> GaiaDr4Cone {
    // Include stars that moved into the image. Twelve arcseconds per Julian
    // year covers the fastest known stellar proper motions.
    let margin = epoch.map_or(0.0, |year| {
        (year - GaiaDr4Star::EPOCH).abs() * (12.0 / 3600.0)
    });
    GaiaDr4Cone {
        ra,
        dec,
        radius_deg: (radius_deg + margin).min(180.0).max(radius_deg),
        max_mag,
    }
}

/// The published Gaia DR4 sky cells needed to calibrate an image solved by
/// `wcs`. Pass the same Julian year as
/// [`ColorCalibrationOptions::observation_epoch`] to include the proper-motion
/// margin. One cell means that cell's catalog serves the query. Several
/// cells require a catalog covering the entire query. An invalid field or
/// observation epoch returns no cells.
pub fn gaia_dr4_cells(
    wcs: &seiza::Wcs,
    width: usize,
    height: usize,
    observation_epoch: Option<f64>,
) -> Vec<GaiaDr4Cell> {
    if observation_epoch.is_some_and(|epoch| !epoch.is_finite()) {
        return Vec::new();
    }
    let (center, radius_deg) = image_field(wcs, width, height);
    GaiaDr4Cell::touching(
        GaiaDr4Cell::PUBLISHED_ORDER,
        dr4_image_cone(center, radius_deg, 0.0, observation_epoch),
    )
}

/// The spectra a Gaia XP spectra catalog (`stars-gaia-spectra.bin`) holds
/// for the stars on a `width` × `height` image solved by `wcs`, for
/// [`ColorCalibrationOptions::star_spectra`]. Positions are at the
/// catalog's epoch, which the photometry catalog's stars share when both
/// were built for the same year, so they find their spectra by position.
pub fn spectra_from_catalog(
    catalog: &seiza::catalog::GaiaSpectraCatalog,
    wcs: &seiza::Wcs,
    width: usize,
    height: usize,
) -> GaiaSpectra {
    let ((ra, dec), radius) = image_field(wcs, width, height);
    let wavelengths = catalog.wavelengths();
    catalog
        .cone_search(ra, dec, radius, GAIA_PHOTOMETRY_MAX_G)
        .into_iter()
        .filter_map(|star| {
            let spectrum = crate::spectral::SampledSpectrum::new(wavelengths, &star.flux).ok()?;
            Some((star.source_id, Some((star.ra, star.dec)), spectrum))
        })
        .collect()
}

/// The catalog's stars over a `width` × `height` image.
fn catalog_sources(
    catalog: &seiza::catalog::PhotometryCatalog,
    wcs: &seiza::Wcs,
    width: usize,
    height: usize,
    colors: GaiaColorUse,
) -> Vec<GaiaColorSource> {
    let ((ra, dec), radius) = image_field(wcs, width, height);
    catalog
        .cone_search(ra, dec, radius, GAIA_PHOTOMETRY_MAX_G)
        .into_iter()
        .map(|star| GaiaColorSource {
            ra: star.ra,
            dec: star.dec,
            pmra: None,
            pmdec: None,
            g: star.g,
            // For a calibration, an unreliable colour still marks a
            // neighbour.
            bp_rp: match colors {
                GaiaColorUse::Calibrate => star.calibration_bp_rp(),
                GaiaColorUse::Show => star.bp_rp,
            },
            ruwe: None,
            // The offline catalog keeps no source_id: its stars are
            // predicted from black bodies.
            source_id: None,
        })
        .collect()
}

enum OpenGaiaCatalog {
    Dr3(seiza::catalog::PhotometryCatalog),
    Dr4(GaiaDr4Catalog),
}

impl OpenGaiaCatalog {
    fn open(path: &Path) -> std::io::Result<Self> {
        match seiza::catalog::PhotometryCatalog::open(path) {
            Ok(catalog) => Ok(Self::Dr3(catalog)),
            Err(error) => GaiaDr4Catalog::open(path).map(Self::Dr4).map_err(|_| error),
        }
    }
}

pub(crate) fn dr4_image_rows(
    catalog: &GaiaDr4Catalog,
    wcs: &seiza::Wcs,
    width: usize,
    height: usize,
    max_mag: f32,
    epoch: Option<f64>,
) -> std::result::Result<Vec<GaiaDr4Star>, GaiaDr4QueryError> {
    let (center, radius_deg) = image_field(wcs, width, height);
    let mut cone = dr4_image_cone(center, radius_deg, max_mag, epoch);
    let scope = catalog.coverage();
    // A custom cone catalog can only offer the proper-motion margin its
    // coverage contains. The image itself must still fit.
    if catalog.cell().is_none() && scope.radius_deg < 180.0 {
        let available = scope.radius_deg
            - seiza::catalog::angular_separation_deg(cone.ra, cone.dec, scope.ra, scope.dec);
        cone.radius_deg = cone.radius_deg.min(available).max(radius_deg);
    }
    catalog.cone_search(cone)
}

fn dr4_position(row: &GaiaDr4Star, epoch: Option<f64>) -> (f64, f64) {
    match epoch {
        Some(epoch) if row.pmra.is_some() || row.pmdec.is_some() => {
            seiza::catalog::propagate_proper_motion(
                row.ra,
                row.dec,
                row.pmra.unwrap_or_default(),
                row.pmdec.unwrap_or_default(),
                epoch - GaiaDr4Star::EPOCH,
            )
        }
        _ => (row.ra, row.dec),
    }
}

pub(crate) fn dr4_source(
    row: &GaiaDr4Star,
    colors: GaiaColorUse,
    epoch: Option<f64>,
) -> GaiaColorSource {
    let (ra, dec) = dr4_position(row, epoch);
    GaiaColorSource {
        ra,
        dec,
        pmra: None,
        pmdec: None,
        g: row.g,
        bp_rp: row.bp.zip(row.rp).map(|(bp, rp)| bp - rp),
        ruwe: match colors {
            GaiaColorUse::Calibrate => row.ruwe,
            GaiaColorUse::Show => None,
        },
        source_id: i64::try_from(row.source_id).ok(),
    }
}

const MAG_FACTOR: f64 = 2.5 / std::f64::consts::LN_10;
#[derive(Default)]
struct ColorError {
    bp_rp: Option<f64>,
    xp: Option<[f64; 2]>,
}
impl ColorError {
    fn variance(
        &self,
        model: Option<&crate::spectral::SpectralModel>,
        color: f64,
        slot: usize,
        slope: f64,
    ) -> Option<f64> {
        if let (Some(_), Some(xp)) = (model, self.xp) {
            return Some(xp[slot]);
        }
        let slope = model.map_or(slope, |m| {
            (m.star_colors(color + 0.01)[slot] - m.star_colors(color - 0.01)[slot]) / 0.02
        });
        Some(slope.powi(2) * self.bp_rp?)
    }
}

/// Refit the survivors of robust rejection. Missing catalog uncertainties use
/// the median catalog variance; each aperture retains its own sky uncertainty.
fn refine_color_fit(fit: &mut ColorFit, samples: &[(f64, f64, f64, Option<f64>)], fit_slope: bool) {
    let mut known: Vec<_> = samples
        .iter()
        .filter_map(|s| s.3.filter(|v| v.is_finite()))
        .collect();
    if known.is_empty() {
        return;
    }
    known.sort_by(f64::total_cmp);
    let fallback = known[known.len() / 2];
    let floor = fit.scatter.max(0.001).powi(2);
    let weight = |sky: f64, catalog: Option<f64>| {
        1.0 / (floor + sky + catalog.filter(|v| v.is_finite()).unwrap_or(fallback))
    };
    let mut sum = 0.0;
    let (mut mean_x, mut mean_y) = (0.0, 0.0);
    let (mut xx, mut xy) = (0.0, 0.0);
    for &(x, y, sky, catalog) in samples {
        let w = weight(sky, catalog);
        sum += w;
        let dx = x - mean_x;
        mean_x += w / sum * dx;
        mean_y += w / sum * (y - mean_y);
        xx += w * dx * (x - mean_x);
        xy += w * dx * (y - mean_y);
    }
    fit.slope = if fit_slope && xx > 0.0 { xy / xx } else { 0.0 };
    fit.intercept = mean_y - fit.slope * mean_x;
    let mut residuals = samples
        .iter()
        .map(|&(x, y, _, _)| (y - fit.at(x)) as f32)
        .collect::<Vec<_>>();
    if let Some(center) = median_in_place(&mut residuals) {
        fit.scatter = f64::from(robust_sigma_in_place(&mut residuals, center).unwrap_or_default());
    }
}
type CatalogErrors = std::collections::HashMap<i64, ColorError>;

/// Photon-count integrals as weights on the tabulated XP flux densities.
/// Integrate the actual filter and sensor curves even for a narrow filter
/// that falls between adjacent XP samples.
pub(crate) struct XpBands([[f64; 73]; 3]);
impl XpBands {
    pub(crate) fn new(model: &crate::spectral::SpectralModel) -> Self {
        Self(model.passbands.each_ref().map(|band| {
            let mut weights = [0.0; 73];
            let mut outside = 0.0;
            for step in 0..3200 {
                let nm = 300.0 + (step as f64 + 0.5) * 0.25;
                let w = nm * band.response(nm);
                if !(330.0..1050.0).contains(&nm) {
                    outside += w;
                    continue;
                }
                let t = (nm - 330.0) / 10.0;
                let i = t.floor() as usize;
                weights[i] += (1.0 - t.fract()) * w;
                weights[i + 1] += t.fract() * w;
            }
            if outside > weights.iter().sum::<f64>() / 19.0 {
                weights.fill(0.0);
            }
            weights
        }))
    }

    pub(crate) fn spectrum(
        &self,
        xp: &GaiaDr4Spectrum,
    ) -> Option<(crate::spectral::SampledSpectrum, [f64; 2])> {
        // Do not interpolate across a missing interior sample. Missing
        // ends may lie outside every instrument channel.
        let start = xp.flux.iter().position(Option::is_some)?;
        let end = xp.flux.iter().rposition(Option::is_some)?;
        let flux = xp.flux[start..=end]
            .iter()
            .copied()
            .collect::<Option<Vec<_>>>()?;
        let mut errors = [0.0; 3];
        for (weights, error) in self.0.iter().zip(&mut errors) {
            let mut light = 0.0;
            let mut noise = 0.0;
            for (i, &w) in weights.iter().enumerate().filter(|(_, w)| **w > 0.0) {
                let f = f64::from(xp.flux[i]?);
                let e = f64::from(xp.flux_error[i]?);
                if !(e.is_finite() && e >= 0.0) {
                    return None;
                }
                light += w * f;
                // XP samples are correlated. Summing standard errors is a
                // conservative bound when the covariance is unavailable.
                noise += w * e;
            }
            if !light.is_finite() || light <= 0.0 || noise * 5.0 > light {
                return None;
            }
            *error = MAG_FACTOR * noise / light;
        }
        let spectrum = crate::spectral::SampledSpectrum::new(
            &GaiaDr4Spectrum::WAVELENGTHS_NM[start..=end],
            &flux,
        )
        .ok()?;
        Some((
            spectrum,
            [
                (errors[0] + errors[1]).powi(2),
                (errors[2] + errors[1]).powi(2),
            ],
        ))
    }
}

fn dr4_color_input(
    catalog: &GaiaDr4Catalog,
    wcs: &seiza::Wcs,
    width: usize,
    height: usize,
    options: &ColorCalibrationOptions,
) -> std::result::Result<
    (Vec<GaiaColorSource>, ColorCalibrationOptions, CatalogErrors),
    ColorCalibrationSkip,
> {
    let catalog_limit = catalog.coverage().max_mag;
    let mut options = options.clone();
    // The native blend test considers neighbours up to three magnitudes
    // fainter. The catalog depth and fit depth are independent.
    let fit_limit = options
        .calibrator_max_g
        .unwrap_or((catalog_limit - 3.0).min(20.0));
    if options
        .observation_epoch
        .is_some_and(|epoch| !epoch.is_finite())
    {
        return Err(ColorCalibrationSkip::new(
            ColorCalibrationSkipReason::InvalidOptions,
            "invalid observation epoch",
        ));
    }
    if !fit_limit.is_finite() || fit_limit > catalog_limit {
        return Err(ColorCalibrationSkip::new(
            ColorCalibrationSkipReason::InvalidOptions,
            format!("Gaia DR4 catalog goes to G {catalog_limit}; the fit asks for G {fit_limit}"),
        ));
    }
    options.calibrator_max_g = Some(fit_limit);
    let rows = dr4_image_rows(
        catalog,
        wcs,
        width,
        height,
        (fit_limit + 3.0).min(catalog_limit),
        options.observation_epoch,
    )
    .map_err(|error| {
        ColorCalibrationSkip::new(ColorCalibrationSkipReason::NoCatalog, error.to_string())
    })?;
    let bands = options.spectral.as_ref().map(XpBands::new);
    let given = std::sync::Arc::clone(&options.star_spectra);
    let mut uncertainties = CatalogErrors::new();
    let mut spectra = Vec::new();
    let mut sources = Vec::with_capacity(rows.len());
    for row in rows {
        let source = dr4_source(&row, GaiaColorUse::Calibrate, options.observation_epoch);
        sources.push(source);
        if row.g > fit_limit {
            continue;
        }
        let Some(id) = source.source_id else {
            continue;
        };
        let variance = |snr: f32| {
            (snr.is_finite() && snr > 0.0).then(|| (MAG_FACTOR / f64::from(snr)).powi(2))
        };
        let bp_rp = row
            .bp_flux_over_error
            .and_then(variance)
            .zip(row.rp_flux_over_error.and_then(variance))
            .map(|(b, r)| b + r);
        let xp = bands
            .as_ref()
            .zip(row.xp.as_ref())
            .and_then(|(b, x)| b.spectrum(x))
            .map(|(spectrum, error)| {
                spectra.push((id, None, spectrum));
                error
            });
        // A star the catalog has no usable spectrum for keeps the one the
        // caller gave for it, such as its DR3 spectrum. That spectrum has
        // no errors here, so the star is weighted by its BP − RP error.
        if xp.is_none()
            && bands.is_some()
            && let Some(spectrum) = given_spectrum(&given, &row, id)
        {
            spectra.push((id, None, spectrum.clone()));
        }
        if bp_rp.is_some() || xp.is_some() {
            uncertainties.insert(id, ColorError { bp_rp, xp });
        }
    }
    options.star_spectra = std::sync::Arc::new(spectra.into_iter().collect());
    Ok((sources, options, uncertainties))
}

/// The spectrum `given` holds for the DR4 star `row`: that of the star at
/// its position, when the spectra have positions, else that of the same
/// `source_id`. Most stars keep their `source_id` from DR3 to DR4, but not
/// all, so a position is tried first.
fn given_spectrum<'a>(
    given: &'a GaiaSpectra,
    row: &GaiaDr4Star,
    id: i64,
) -> Option<&'a crate::spectral::SampledSpectrum> {
    if given.positions.is_empty() {
        return given.get(id);
    }
    // GaiaSpectra indexes the supplied positions at the DR3 reference epoch.
    let (ra, dec) = dr4_position(row, Some(GAIA_DR3_EPOCH));
    given.get(given.identify(ra, dec).unwrap_or(id))
}

/// Colour calibrate a linear RGB image in place against Gaia: place the
/// Gaia stars through `wcs`, the image's own solution, fit the gains with
/// [`calibrate_color`], and apply them. When calibration cannot run (no
/// solution, no catalog, too few stars) the image is left as it was and the
/// outcome says why; this never fails.
pub fn calibrate_color_image(
    image: &mut LinearImage,
    wcs: Option<&seiza::Wcs>,
    gaia: GaiaColors<'_>,
    options: &ColorCalibrationOptions,
) -> ColorCalibrationOutcome {
    let skip = |reason, detail: String| {
        ColorCalibrationOutcome::Skipped(ColorCalibrationSkip::new(reason, detail))
    };
    if image.channels != 3 {
        return skip(
            ColorCalibrationSkipReason::NotRgb,
            format!(
                "colour calibration needs a three-channel image, not {}",
                image.channels
            ),
        );
    }
    let Some(wcs) = wcs else {
        return skip(
            ColorCalibrationSkipReason::NoSolution,
            "the image has no astrometric solution".into(),
        );
    };
    let (width, height) = (image.width, image.height);
    let dr4_options;
    let mut errors = CatalogErrors::new();
    let mut options = options;
    let (sources, epoch) = match gaia {
        GaiaColors::Catalog(catalog) => (
            catalog_sources(catalog, wcs, width, height, GaiaColorUse::Calibrate),
            None,
        ),
        GaiaColors::CatalogPath(path) => {
            let path = match seiza::data_paths::gaia_photometry(path) {
                Ok(Some(path)) => path,
                Ok(None) => {
                    return skip(
                        ColorCalibrationSkipReason::NoCatalog,
                        "no Gaia photometry catalog is installed".into(),
                    );
                }
                Err(error) => {
                    return skip(ColorCalibrationSkipReason::NoCatalog, error.to_string());
                }
            };
            match OpenGaiaCatalog::open(&path) {
                Ok(OpenGaiaCatalog::Dr3(catalog)) => (
                    catalog_sources(&catalog, wcs, width, height, GaiaColorUse::Calibrate),
                    None,
                ),
                Ok(OpenGaiaCatalog::Dr4(catalog)) => {
                    return calibrate_color_image(
                        image,
                        Some(wcs),
                        GaiaColors::Dr4Catalog(&catalog),
                        options,
                    );
                }
                Err(error) => {
                    return skip(
                        ColorCalibrationSkipReason::NoCatalog,
                        format!("could not open {}: {error}", path.display()),
                    );
                }
            }
        }
        GaiaColors::Dr4Catalog(catalog) => {
            let (sources, resolved_options, catalog_errors) =
                match dr4_color_input(catalog, wcs, width, height, options) {
                    Ok(input) => input,
                    Err(skip) => return ColorCalibrationOutcome::Skipped(skip),
                };
            errors = catalog_errors;
            dr4_options = resolved_options;
            options = &dr4_options;
            (sources, None)
        }
        GaiaColors::Sources { sources, epoch } => (sources.to_vec(), epoch),
    };
    let mut sources = sources;
    identify_sources(&mut sources, &options.star_spectra);
    let stars = place_gaia_sources(wcs, width, height, epoch, &sources);
    if !stars.iter().any(|star| star.bp_rp.is_some()) {
        return skip(
            ColorCalibrationSkipReason::NoStars,
            "no Gaia star with a colour falls on the image".into(),
        );
    }
    match fit_color(image, &stars, options, &errors) {
        Ok(calibration) => match calibration.apply(image) {
            Ok(()) => ColorCalibrationOutcome::Calibrated(calibration),
            Err(error) => skip(ColorCalibrationSkipReason::FitFailed, error.to_string()),
        },
        Err(reason) => ColorCalibrationOutcome::Skipped(reason),
    }
}

/// A colour-calibrated, stretched image: what [`calibrate_and_stretch`]
/// returns.
#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedStretch {
    /// The display-referred result.
    pub image: LinearImage,
    /// The calibration applied before the stretch, or why there was none.
    pub calibration: ColorCalibrationOutcome,
    /// Each stretch stage's resolved plan.
    pub stretch_plans: Vec<StretchPlan>,
    /// The stages, counted from 0, that asked to stretch each channel on
    /// its own and were linked instead, because calibration ran.
    pub linked_stages: Vec<usize>,
}

/// Colour calibrate a linear RGB image against Gaia, as
/// [`calibrate_color_image`] does, then display-stretch it with `stretch`.
/// A stretch resolved from the image's own statistics, such as Auto-MTF,
/// sees the calibrated colours.
///
/// A calibrated image keeps its balance only through a stretch that treats
/// the channels alike. Once calibration has run, every stage that asks to
/// stretch each channel on its own ([`ColorStrategy::Unlinked`]) is linked
/// instead, and [`CalibratedStretch::linked_stages`] lists those stages.
/// Linked and luminance-preserving stages run as asked. When calibration
/// cannot run, every stage runs as asked, so a host that stretches unlinked
/// keeps its uncalibrated look; the outcome says why calibration did not
/// run. Fails only when the stretch does.
///
/// [`ColorStrategy::Unlinked`]: seiza_stretch::ColorStrategy::Unlinked
pub fn calibrate_and_stretch(
    mut image: LinearImage,
    wcs: Option<&seiza::Wcs>,
    gaia: GaiaColors<'_>,
    options: &ColorCalibrationOptions,
    stretch: &StretchStack,
    clipped: Option<&LinearImage>,
) -> Result<CalibratedStretch> {
    let calibration = calibrate_color_image(&mut image, wcs, gaia, options);
    if let Some(clipped) = clipped {
        recolor_clipped(&mut image, clipped)?;
    }
    let mut linked_stages = Vec::new();
    let relinked;
    let stretch = if calibration.calibration().is_some() {
        let stages = stretch
            .stages()
            .iter()
            .enumerate()
            .map(|(index, stage)| {
                let mut stage = stage.clone();
                if stage.color_strategy == seiza_stretch::ColorStrategy::Unlinked {
                    stage.color_strategy = seiza_stretch::ColorStrategy::Linked;
                    linked_stages.push(index);
                }
                stage
            })
            .collect();
        relinked = StretchStack::new(stages)
            .map_err(|error| Error::Color(format!("stretch failed: {error}")))?;
        &relinked
    } else {
        stretch
    };
    let shape = ImageShape::new(image.width, image.height, image.channels);
    let output = stretch
        .apply_f32_image(&image.data, shape)
        .map_err(|error| Error::Color(format!("stretch failed: {error}")))?;
    Ok(CalibratedStretch {
        image: LinearImage::new(image.width, image.height, image.channels, output.data)?,
        calibration,
        stretch_plans: output.plans,
        linked_stages,
    })
}

/// Per-channel factors that scale fluxes in `geometry`'s aperture to the
/// total, from up to 100 of the brightest measured stars with no catalogue
/// neighbour reaching a twice-as-large aperture. Normalized to
/// green, since only the channels' ratios matter; all ones when too few
/// stars qualify.
fn aperture_correction(
    image: &LinearImage,
    stars: &[ColorReferenceStar],
    measurements: &[ColorStarMeasurement],
    geometry: &ApertureGeometry,
    ceilings: &[f32; 3],
) -> [f64; 3] {
    let large = ApertureGeometry::new(geometry.radius * 2.0, geometry.sigma);
    let isolated = isolated_stars(stars, large.reach())
        .into_iter()
        .map(|star| ((star.x.round() as i64, star.y.round() as i64), star.g))
        .collect::<std::collections::HashMap<_, _>>();
    let mut candidates = measurements
        .iter()
        .filter(|measurement| {
            // The measured centroid sits within a pixel of the catalogue
            // position the isolation check used.
            let (x, y) = (measurement.x.round() as i64, measurement.y.round() as i64);
            (-1..=1).any(|dx| (-1..=1).any(|dy| isolated.contains_key(&(x + dx, y + dy))))
        })
        .collect::<Vec<_>>();
    candidates.sort_by(|left, right| left.g.total_cmp(&right.g));
    let ratios = candidates
        .par_iter()
        .take(100)
        .filter_map(|measurement| {
            let (total, _) = measure(image, measurement.x, measurement.y, &large, ceilings)?;
            let (small, _) = measure(image, measurement.x, measurement.y, geometry, ceilings)?;
            Some([
                total[0] / small[0],
                total[1] / small[1],
                total[2] / small[2],
            ])
        })
        .collect::<Vec<_>>();
    if ratios.len() < 10 {
        return [1.0; 3];
    }
    let median = |channel: usize| {
        let mut values = ratios
            .iter()
            .map(|ratio| ratio[channel])
            .collect::<Vec<_>>();
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    let green = median(1);
    [median(0) / green, 1.0, median(2) / green]
}

/// Each channel's largest finite sample: an aperture reaching 85% of it is
/// treated as saturated.
fn channel_ceilings(image: &LinearImage) -> [f32; 3] {
    let mut ceilings = [f32::MIN; 3];
    for (channel, ceiling) in ceilings.iter_mut().enumerate() {
        *ceiling = image
            .data
            .par_iter()
            .skip(channel)
            .step_by(3)
            .copied()
            .filter(|value| value.is_finite())
            .reduce(|| f32::MIN, f32::max);
    }
    ceilings
}

/// The pixels of an aperture and its sky annulus, as offsets from the
/// nearest pixel to the star's centre.
struct ApertureGeometry {
    radius: f64,
    inner: f64,
    outer: f64,
    /// The stars' Gaussian sigma in pixels.
    sigma: f64,
}

impl ApertureGeometry {
    /// How near a neighbour's centre may come before its light, out to three
    /// sigmas, falls inside the aperture.
    fn reach(&self) -> f64 {
        self.radius + 3.0 * self.sigma
    }

    fn new(radius: f64, sigma: f64) -> Self {
        let inner = radius + 3.0;
        Self {
            radius,
            inner,
            outer: inner + radius.max(5.0),
            sigma,
        }
    }
}

/// The catalogue stars with no neighbour within `radius` pixels bright
/// enough to disturb their photometry: one less than 3 magnitudes fainter.
fn isolated_stars(stars: &[ColorReferenceStar], radius: f64) -> Vec<ColorReferenceStar> {
    // Bin by cell so each star checks only nearby ones.
    let cell = radius.max(1.0);
    let key = |star: &ColorReferenceStar| {
        (
            (star.x / cell).floor() as i64,
            (star.y / cell).floor() as i64,
        )
    };
    let mut cells = std::collections::HashMap::<(i64, i64), Vec<usize>>::new();
    for (index, star) in stars.iter().enumerate() {
        cells.entry(key(star)).or_default().push(index);
    }
    stars
        .par_iter()
        .enumerate()
        .filter(|&(index, star)| {
            let (cx, cy) = key(star);
            !(cx - 1..=cx + 1).any(|x| {
                (cy - 1..=cy + 1).any(|y| {
                    cells.get(&(x, y)).is_some_and(|members| {
                        members.iter().any(|&other| {
                            let neighbour = &stars[other];
                            other != index
                                && neighbour.g < star.g + 3.0
                                && (neighbour.x - star.x).hypot(neighbour.y - star.y) < radius
                        })
                    })
                })
            })
        })
        .map(|(_, star)| *star)
        .collect()
}

/// The luminance centroid near `(x, y)`, refined twice; `None` when it
/// wanders more than a radius from the catalogue position, which means the
/// star was not found there.
fn refine_centroid(image: &LinearImage, x: f64, y: f64, radius: f64) -> Option<(f64, f64)> {
    let (mut cx, mut cy) = (x, y);
    for _ in 0..2 {
        let (x0, y0, x1, y1) = window(image, cx, cy, radius + 4.0)?;
        let mut sky = Vec::new();
        for py in y0..y1 {
            for px in x0..x1 {
                let distance = (px as f64 - cx).hypot(py as f64 - cy);
                if distance > radius {
                    sky.push(luminance(image, px, py)?);
                }
            }
        }
        let sky = median_in_place(&mut sky)?;
        let (mut sum, mut sx, mut sy) = (0.0, 0.0, 0.0);
        for py in y0..y1 {
            for px in x0..x1 {
                if (px as f64 - cx).hypot(py as f64 - cy) <= radius {
                    let value = f64::from((luminance(image, px, py)? - sky).max(0.0));
                    sum += value;
                    sx += value * px as f64;
                    sy += value * py as f64;
                }
            }
        }
        if sum <= 0.0 {
            return None;
        }
        (cx, cy) = (sx / sum, sy / sum);
    }
    ((cx - x).hypot(cy - y) <= radius).then_some((cx, cy))
}

/// The pixel bounds `[x0, x1) × [y0, y1)` of a square of half-side `reach`
/// about `(x, y)`, or `None` when it leaves the image.
fn window(image: &LinearImage, x: f64, y: f64, reach: f64) -> Option<(usize, usize, usize, usize)> {
    let x0 = (x - reach).floor();
    let y0 = (y - reach).floor();
    let x1 = (x + reach).ceil() + 1.0;
    let y1 = (y + reach).ceil() + 1.0;
    (x0 >= 0.0 && y0 >= 0.0 && x1 <= image.width as f64 && y1 <= image.height as f64).then_some((
        x0 as usize,
        y0 as usize,
        x1 as usize,
        y1 as usize,
    ))
}

fn luminance(image: &LinearImage, x: usize, y: usize) -> Option<f32> {
    let index = (y * image.width + x) * 3;
    let sum = image.data[index] + image.data[index + 1] + image.data[index + 2];
    sum.is_finite().then_some(sum / 3.0)
}

/// Background-subtracted aperture flux in each channel, or `None` when any
/// sample is missing, the star is saturated in a channel, or it is too
/// faint to measure in one.
///
/// A saturated star is recognized by its flat top: more aperture pixels
/// within 3% of its peak than a star of this width can have. A cut at a
/// fraction of the image's maximum misses one after flat-fielding, which
/// lifts the stars in a vignetted corner above clipped stars in the centre.
fn measure(
    image: &LinearImage,
    x: f64,
    y: f64,
    geometry: &ApertureGeometry,
    ceilings: &[f32; 3],
) -> Option<([f64; 3], [f64; 3])> {
    let (x0, y0, x1, y1) = window(image, x, y, geometry.outer)?;
    let mut aperture = [Vec::new(), Vec::new(), Vec::new()];
    let mut annulus = [Vec::new(), Vec::new(), Vec::new()];
    for py in y0..y1 {
        for px in x0..x1 {
            let distance = (px as f64 - x).hypot(py as f64 - y);
            let index = (py * image.width + px) * 3;
            let pixel = &image.data[index..index + 3];
            if distance <= geometry.radius {
                for channel in 0..3 {
                    let value = pixel[channel];
                    if !value.is_finite() || value >= 0.85 * ceilings[channel] {
                        return None;
                    }
                    aperture[channel].push(value);
                }
            } else if (geometry.inner..=geometry.outer).contains(&distance) {
                for channel in 0..3 {
                    if pixel[channel].is_finite() {
                        annulus[channel].push(pixel[channel]);
                    }
                }
            }
        }
    }
    // A Gaussian peak stays within 3% of its top out to 0.247 sigma: about
    // 0.19 sigma² pixels. Three times that, and at least four, is a plateau.
    let plateau_limit = (0.57 * geometry.sigma * geometry.sigma).max(4.0);
    let mut flux = [0.0_f64; 3];
    let mut relative_noise = [0.0; 3];
    for channel in 0..3 {
        let samples = &mut annulus[channel];
        if samples.len() < 20 {
            return None;
        }
        let sky = median_in_place(samples)?;
        let sigma = robust_sigma_in_place(samples, sky)?;
        let values = &aperture[channel];
        let peak = values.iter().copied().fold(f32::MIN, f32::max) - sky;
        let near_peak = values
            .iter()
            .filter(|&&value| value - sky >= 0.97 * peak)
            .count();
        if near_peak as f64 > plateau_limit {
            return None;
        }
        flux[channel] = values
            .iter()
            .map(|&value| f64::from(value - sky))
            .sum::<f64>();
        // Ask for a signal-to-noise ratio of at least 20 from the sky noise
        // alone, which keeps each colour's error near 0.05 magnitudes. NaN
        // noise fails this too.
        let noise = f64::from(sigma) * (values.len() as f64).sqrt();
        relative_noise[channel] = noise / flux[channel]
            * (1.0 + std::f64::consts::FRAC_PI_2 * values.len() as f64 / samples.len() as f64)
                .sqrt();
        if flux[channel].partial_cmp(&(20.0 * noise)) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
    }
    Some((flux, relative_noise))
}

/// The median FWHM, from luminance second moments, of up to 200 of the
/// brightest catalogue stars that look clean. A first pass inside a 7 px
/// radius is refined inside three times its result, so wide stars — an
/// oversampled or drizzled stack's — are not truncated.
fn measure_fwhm(
    image: &LinearImage,
    stars: &[ColorReferenceStar],
    ceilings: &[f32; 3],
) -> Option<f64> {
    let mut ordered = stars.to_vec();
    ordered.sort_by(|left, right| left.g.total_cmp(&right.g));
    let ceiling = ceilings.iter().copied().fold(f32::MAX, f32::min);
    let mut radius = 7.0_f64;
    let mut fwhm = None;
    for _ in 0..3 {
        let isolated = isolated_stars(&ordered, radius * 1.5);
        let mut widths = isolated
            .par_iter()
            .take(1000)
            .filter_map(|star| second_moment_fwhm(image, star.x, star.y, radius, ceiling))
            .filter(|width| width.is_finite() && *width > 0.5)
            .collect::<Vec<_>>();
        widths.truncate(200);
        if widths.len() < 10 {
            return fwhm;
        }
        widths.sort_by(f64::total_cmp);
        let width = widths[widths.len() / 2];
        fwhm = Some(width);
        let next = (3.0 * width).max(7.0);
        if (next - radius).abs() < 1.0 {
            break;
        }
        radius = next;
    }
    fwhm
}

/// One star's FWHM from luminance second moments inside `radius`, with the
/// sky from the ring out to 1.4 times it.
fn second_moment_fwhm(
    image: &LinearImage,
    x: f64,
    y: f64,
    radius: f64,
    ceiling: f32,
) -> Option<f64> {
    let (x, y) = refine_centroid(image, x, y, (radius * 0.8).max(4.0))?;
    let reach = radius * 1.4;
    let (x0, y0, x1, y1) = window(image, x, y, reach)?;
    let mut sky = Vec::new();
    for py in y0..y1 {
        for px in x0..x1 {
            let distance = (px as f64 - x).hypot(py as f64 - y);
            if distance > radius && distance <= reach {
                sky.push(luminance(image, px, py)?);
            }
        }
    }
    let sky = median_in_place(&mut sky)?;
    let (mut sum, mut second) = (0.0, 0.0);
    for py in y0..y1 {
        for px in x0..x1 {
            let distance = (px as f64 - x).hypot(py as f64 - y);
            if distance <= radius {
                let value = luminance(image, px, py)?;
                if value >= 0.85 * ceiling {
                    return None;
                }
                let value = f64::from((value - sky).max(0.0));
                sum += value;
                second += value * distance * distance;
            }
        }
    }
    // For a Gaussian, the mean squared radius is 2σ².
    (sum > 0.0).then(|| 2.3548 * (second / sum / 2.0).sqrt())
}

/// Each channel's sky level: the median of the pixels whose luminance lies
/// below the image's median plus one robust sigma, which leaves out stars
/// and most nebulosity.
fn sky_medians(image: &LinearImage) -> [f32; 3] {
    let stride = (image.width * image.height / 2_000_000).max(1);
    let pixels = (0..image.width * image.height)
        .step_by(stride)
        .filter_map(|pixel| {
            let sample = &image.data[pixel * 3..pixel * 3 + 3];
            sample
                .iter()
                .all(|value| value.is_finite())
                .then(|| [sample[0], sample[1], sample[2]])
        })
        .collect::<Vec<_>>();
    let mut luminances = pixels
        .iter()
        .map(|pixel| (pixel[0] + pixel[1] + pixel[2]) / 3.0)
        .collect::<Vec<_>>();
    let Some(median) = median_in_place(&mut luminances) else {
        return [0.0; 3];
    };
    let sigma = robust_sigma_in_place(&mut luminances, median).unwrap_or(0.0);
    let limit = median + sigma;
    let mut channels = [Vec::new(), Vec::new(), Vec::new()];
    for pixel in &pixels {
        if (pixel[0] + pixel[1] + pixel[2]) / 3.0 <= limit {
            for channel in 0..3 {
                channels[channel].push(pixel[channel]);
            }
        }
    }
    channels.map(|mut values| median_in_place(&mut values).unwrap_or(0.0))
}

/// The robust level of `(index, x, y)` points' `y`, a line of slope 0: the
/// median, taken again after rejecting points more than `sigma` robust
/// deviations from it until none are. Returns the fit and the indices it
/// kept.
fn robust_offset(points: &[(usize, f64, f64)], sigma: f64) -> Option<(ColorFit, Vec<usize>)> {
    let mut kept = points
        .iter()
        .filter(|(_, x, y)| x.is_finite() && y.is_finite())
        .copied()
        .collect::<Vec<_>>();
    let mut last = None;
    for _ in 0..10 {
        if kept.len() < 3 {
            return last;
        }
        let mut values = kept.iter().map(|(_, _, y)| *y as f32).collect::<Vec<_>>();
        let level = f64::from(median_in_place(&mut values.clone())?);
        let scatter = f64::from(robust_sigma_in_place(&mut values, level as f32)?);
        let fit = ColorFit {
            intercept: level,
            slope: 0.0,
            scatter,
            stars: kept.len(),
        };
        let before = kept.len();
        let fitted = kept.iter().map(|(index, _, _)| *index).collect::<Vec<_>>();
        kept.retain(|(_, _, y)| (y - level).abs() <= sigma * scatter.max(1e-4));
        last = Some((fit, fitted));
        if kept.len() == before {
            break;
        }
    }
    last
}

/// A least-squares line through `(index, x, y)` points, refitted after
/// rejecting points more than `sigma` robust deviations off it until none
/// are. Returns the fit and the indices it kept.
fn robust_line(points: &[(usize, f64, f64)], sigma: f64) -> Option<(ColorFit, Vec<usize>)> {
    let mut kept = points
        .iter()
        .filter(|(_, x, y)| x.is_finite() && y.is_finite())
        .copied()
        .collect::<Vec<_>>();
    let mut last = None;
    for _ in 0..10 {
        if kept.len() < 3 {
            return last;
        }
        let n = kept.len() as f64;
        let (mean_x, mean_y) = kept
            .iter()
            .fold((0.0, 0.0), |(sx, sy), (_, x, y)| (sx + x / n, sy + y / n));
        let (sxx, sxy) = kept.iter().fold((0.0, 0.0), |(sxx, sxy), (_, x, y)| {
            (
                sxx + (x - mean_x).powi(2),
                sxy + (x - mean_x) * (y - mean_y),
            )
        });
        let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
        let intercept = mean_y - slope * mean_x;
        let mut residuals = kept
            .iter()
            .map(|(_, x, y)| (y - intercept - slope * x) as f32)
            .collect::<Vec<_>>();
        let center = median_in_place(&mut residuals.clone())?;
        let scatter = f64::from(robust_sigma_in_place(&mut residuals, center)?);
        let fit = ColorFit {
            intercept,
            slope,
            scatter,
            stars: kept.len(),
        };
        let before = kept.len();
        let fitted = kept.iter().map(|(index, _, _)| *index).collect::<Vec<_>>();
        kept.retain(|(_, x, y)| (y - intercept - slope * x).abs() <= sigma * scatter.max(1e-4));
        // Rejection that keeps trimming a star or two a round has still
        // converged in all that matters: keep the last fit.
        last = Some((fit, fitted));
        if kept.len() == before {
            break;
        }
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic RGB star field whose camera records red at 0.6 and blue at
    /// 1.4 times a neutral response for a solar-coloured star, with redder
    /// stars brighter in red: instrumental R/G falls by 0.5 magnitudes per
    /// magnitude of BP − RP, B/G rises by 0.8.
    fn field() -> (LinearImage, Vec<ColorReferenceStar>) {
        field_with(0.1, 1.6, |bp_rp| {
            let delta = f64::from(bp_rp - SOLAR_BP_RP);
            // R/G = 0.6 × 10^(0.4 × 0.5 × delta); B/G = 1.4 × 10^(−0.4 × 0.8 × delta).
            [
                0.6 * 10f64.powf(0.4 * 0.5 * delta),
                1.0,
                1.4 * 10f64.powf(-0.4 * 0.8 * delta),
            ]
        })
    }

    /// A synthetic star field of stars with BP − RP from `bluest` to
    /// `bluest + span`, each recording `ratios(bp_rp)` of its flux in R, G
    /// and B.
    fn field_with(
        bluest: f32,
        span: f32,
        ratios: impl Fn(f32) -> [f64; 3],
    ) -> (LinearImage, Vec<ColorReferenceStar>) {
        let (width, height) = (1200, 1000);
        let sky = [120.0_f32, 100.0, 90.0];
        let mut data = vec![0.0_f32; width * height * 3];
        for (index, value) in data.iter_mut().enumerate() {
            let noise = ((index * 7919) % 13) as f32 * 0.3;
            *value = sky[index % 3] + noise;
        }
        let mut stars = Vec::new();
        for index in 0..140 {
            let x = 30.0 + ((index * 7919) % 1140) as f64 + ((index % 7) as f64) * 0.13;
            let y = 30.0 + ((index * 6271) % 940) as f64 + ((index % 5) as f64) * 0.17;
            let bp_rp = bluest + span * ((index * 37) % 160) as f32 / 160.0;
            let g = 9.0 + ((index * 13) % 40) as f32 / 10.0;
            let flux = 2.0e5 * 10f64.powf(-0.4 * f64::from(g - 9.0));
            let ratios = ratios(bp_rp);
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
            stars.push(ColorReferenceStar {
                x,
                y,
                g,
                bp_rp: Some(bp_rp),
                source_id: None,
            });
        }
        (LinearImage::new(width, height, 3, data).unwrap(), stars)
    }

    #[test]
    fn uncertain_color_or_noisy_aperture_has_less_leverage() {
        let fit = ColorFit {
            intercept: 0.0,
            slope: 1.0,
            scatter: 0.005,
            stars: 5,
        };
        let mut points = [
            (0.0, 0.0, 0.0001, Some(0.0001)),
            (0.5, 0.5, 0.0001, Some(0.0001)),
            (1.0, 1.0, 0.0001, Some(0.0001)),
            (1.5, 1.5, 0.0001, None),
            (2.0, 2.5, 0.0001, Some(0.0001)),
        ];
        let mut uniform = fit;
        refine_color_fit(&mut uniform, &points, true);
        assert!(uniform.slope > 1.1);
        points[4].3 = Some(0.25);
        let mut weighted = fit;
        refine_color_fit(&mut weighted, &points, true);
        assert!((weighted.slope - 1.0).abs() < 0.002);
        points[4].3 = None;
        points[4].2 = 0.25;
        refine_color_fit(&mut weighted, &points, true);
        assert!((weighted.slope - 1.0).abs() < 0.002);
    }

    #[test]
    fn calibration_recovers_the_camera_response_and_neutralizes_the_sky() {
        let (mut image, stars) = field();
        let calibration =
            calibrate_color(&image, &stars, &ColorCalibrationOptions::default()).unwrap();
        assert!(
            calibration.stars_measured >= 40,
            "{}",
            calibration.stars_measured
        );
        assert!(
            (calibration.red_fit.slope + 0.5).abs() < 0.03,
            "{:?}",
            calibration.red_fit
        );
        assert!(
            (calibration.blue_fit.slope - 0.8).abs() < 0.03,
            "{:?}",
            calibration.blue_fit
        );
        assert!(
            (calibration.gains[0] - 1.0 / 0.6).abs() < 0.02,
            "{:?}",
            calibration.gains
        );
        assert!(
            (calibration.gains[2] - 1.0 / 1.4).abs() < 0.02,
            "{:?}",
            calibration.gains
        );

        calibration.apply(&mut image).unwrap();
        let sky = sky_medians(&image);
        assert!(
            (sky[0] - sky[1]).abs() < 0.5 && (sky[2] - sky[1]).abs() < 0.5,
            "{sky:?}"
        );
        // After calibration a solar-coloured star measures neutral.
        let geometry = ApertureGeometry::new(calibration.aperture_radius, 1.5);
        let (solar, _) = stars
            .iter()
            .filter(|star| (star.bp_rp.unwrap() - SOLAR_BP_RP).abs() < 0.05)
            .find_map(|star| measure(&image, star.x, star.y, &geometry, &[f32::MAX; 3]))
            .unwrap();
        assert!((solar[0] / solar[1] - 1.0).abs() < 0.03, "{solar:?}");
        assert!((solar[2] / solar[1] - 1.0).abs() < 0.03, "{solar:?}");
    }

    /// Stars whose colours follow the Chroma RGB filters on an IMX571, seen
    /// through a camera that scales red by `scale[0]` and blue by
    /// `scale[2]`.
    fn spectral_field(
        bluest: f32,
        span: f32,
        scale: [f64; 3],
    ) -> (LinearImage, Vec<ColorReferenceStar>) {
        let model = crate::spectral::SpectralModel::chroma_rgb_imx571();
        field_with(bluest, span, move |bp_rp| {
            let colors = model.star_colors(f64::from(bp_rp));
            [
                scale[0] * 10f64.powf(-0.4 * colors[0]),
                scale[1],
                scale[2] * 10f64.powf(-0.4 * colors[1]),
            ]
        })
    }

    #[test]
    fn a_spectral_calibration_renders_the_white_star_neutral_from_a_narrow_spread_of_colours() {
        // Only G and K stars: a line through them reaches the white
        // reference, but the spectral fit needs no line at all.
        let scale = [0.55, 1.0, 1.7];
        let (mut image, stars) = spectral_field(0.75, 0.45, scale);
        let model = crate::spectral::SpectralModel::chroma_rgb_imx571();
        let options = ColorCalibrationOptions {
            spectral: Some(model.clone()),
            ..ColorCalibrationOptions::default()
        };
        let calibration = calibrate_color(&image, &stars, &options).unwrap();
        assert_eq!(calibration.model, ColorCalibrationModel::Spectral);
        assert_eq!(calibration.red_fit.slope, 0.0);
        // The red offset is the camera's red scale in magnitudes.
        assert!(
            (calibration.red_fit.intercept + 2.5 * scale[0].log10()).abs() < 0.02,
            "{:?}",
            calibration.red_fit
        );
        // After calibration a star of the white reference's colour records
        // equal red, green and blue.
        let white = model.white_colors(f64::from(SOLAR_BP_RP)).unwrap();
        let red = f64::from(calibration.gains[0]) * scale[0] * 10f64.powf(-0.4 * white[0]);
        let blue = f64::from(calibration.gains[2]) * scale[2] * 10f64.powf(-0.4 * white[1]);
        assert!((red - 1.0).abs() < 0.02, "{red} {:?}", calibration.gains);
        assert!((blue - 1.0).abs() < 0.02, "{blue} {:?}", calibration.gains);
        calibration.apply(&mut image).unwrap();
    }

    /// The XP spectrum of a star of `bp_rp` that is no black body: a
    /// dwarf's black body with a band taken out of its red, deeper the
    /// redder the star, as molecular bands are.
    fn banded_spectrum(bp_rp: f32) -> crate::spectral::SampledSpectrum {
        let kelvin = crate::spectral::star_temperature(f64::from(bp_rp));
        let depth = 0.25 * f64::from(bp_rp.clamp(0.0, 2.0)) / 2.0;
        let wavelengths = (0..41)
            .map(|index| 400.0 + 10.0 * index as f32)
            .collect::<Vec<_>>();
        let flux = wavelengths
            .iter()
            .map(|nm| {
                let nm = f64::from(*nm);
                let microns = nm / 1000.0;
                let planck = 1.0 / (microns.powi(5) * (1.438_776_877e7 / (nm * kelvin)).exp_m1());
                let band = 1.0 - depth * (-((nm - 640.0) / 30.0).powi(2)).exp();
                (planck * band) as f32
            })
            .collect::<Vec<_>>();
        crate::spectral::SampledSpectrum::new(&wavelengths, &flux).unwrap()
    }

    #[test]
    fn stars_with_xp_spectra_are_predicted_from_them() {
        let model = crate::spectral::SpectralModel::chroma_rgb_imx571();
        let scale = [0.55, 1.0, 1.7];
        let predict = model.clone();
        let (image, mut stars) = field_with(0.1, 1.6, move |bp_rp| {
            let colors = predict.spectrum_colors(&banded_spectrum(bp_rp), f64::from(bp_rp));
            [
                scale[0] * 10f64.powf(-0.4 * colors[0]),
                scale[1],
                scale[2] * 10f64.powf(-0.4 * colors[1]),
            ]
        });
        let mut spectra = Vec::new();
        for (index, star) in stars.iter_mut().enumerate() {
            star.source_id = Some(index as i64);
            spectra.push((index as i64, None, banded_spectrum(star.bp_rp.unwrap())));
        }
        let with_spectra = ColorCalibrationOptions {
            spectral: Some(model.clone()),
            star_spectra: std::sync::Arc::new(spectra.into_iter().collect()),
            ..ColorCalibrationOptions::default()
        };
        let calibration = calibrate_color(&image, &stars, &with_spectra).unwrap();
        assert_eq!(calibration.stars_with_spectra, calibration.stars_measured);
        assert!(calibration.measurements.iter().all(|star| star.xp_spectrum));
        assert!(
            (calibration.red_fit.intercept + 2.5 * scale[0].log10()).abs() < 0.01,
            "{:?}",
            calibration.red_fit
        );
        assert!(
            calibration.red_fit.scatter < 0.01,
            "{:?}",
            calibration.red_fit
        );
        // Without the spectra the band is unexplained: the red offsets
        // spread with the stars' colours.
        let black_bodies = ColorCalibrationOptions {
            spectral: Some(model),
            ..ColorCalibrationOptions::default()
        };
        let calibration = calibrate_color(&image, &stars, &black_bodies).unwrap();
        assert_eq!(calibration.stars_with_spectra, 0);
        assert!(
            calibration.red_fit.scatter > 0.01,
            "{:?}",
            calibration.red_fit
        );
    }

    #[test]
    fn a_spectra_catalog_gives_the_spectra_of_the_stars_on_an_image() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("stars-gaia-spectra.bin");
        let mut builder = seiza::catalog::GaiaSpectraCatalogBuilder::new(
            90,
            2026.0,
            vec![400.0, 600.0, 800.0],
            "test",
        );
        let wcs = seiza::Wcs {
            crval: (83.8, -5.4),
            crpix: (500.0, 400.0),
            cd: [[-1.0 / 3600.0, 0.0], [0.0, 1.0 / 3600.0]],
            sip: None,
        };
        let on_image = wcs.pixel_to_world(100.0, 100.0);
        let off_image = (83.8, -3.0);
        for (source_id, (ra, dec)) in [(1, on_image), (2, off_image)] {
            builder
                .add(&seiza::catalog::SpectrumStar {
                    ra,
                    dec,
                    g: 10.0,
                    source_id,
                    flux: vec![1.0, 2.0, 1.5],
                })
                .unwrap();
        }
        builder.write_to(&path).unwrap();
        let catalog = seiza::catalog::GaiaSpectraCatalog::open(&path).unwrap();
        let spectra = spectra_from_catalog(&catalog, &wcs, 1000, 800);
        assert_eq!(spectra.len(), 1);
        assert_eq!(spectra.identify(on_image.0, on_image.1), Some(1));
        let spectrum = spectra.get(1).unwrap();
        assert!((spectrum.at(600.0).unwrap() - 2.0).abs() < 1e-3);
    }

    #[test]
    fn a_source_without_an_id_finds_its_spectrum_by_position() {
        let spectrum = banded_spectrum(0.8);
        let spectra: GaiaSpectra = [
            (1, Some((83.8, -5.39)), spectrum.clone()),
            (2, Some((83.8, -5.3906)), spectrum.clone()),
            (3, None, spectrum),
        ]
        .into_iter()
        .collect();
        assert_eq!(spectra.len(), 3);
        let entries = spectra.entries();
        let listed: Vec<_> = entries
            .iter()
            .map(|(source_id, position, _)| (*source_id, *position))
            .collect();
        assert_eq!(
            listed,
            [
                (1, Some((83.8, -5.39))),
                (2, Some((83.8, -5.3906))),
                (3, None)
            ]
        );
        // Half an arcsecond from star 1, and 0.9 arcseconds past star 2,
        // which is 2.2 arcseconds south of star 1.
        assert_eq!(spectra.identify(83.8, -5.39 - 0.5 / 3600.0), Some(1));
        assert_eq!(spectra.identify(83.8, -5.3906 - 0.9 / 3600.0), Some(2));
        assert_eq!(spectra.identify(83.81, -5.39), None);
        assert!(spectra.get(3).is_some());
    }

    #[test]
    fn a_spectral_model_that_cannot_run_is_refused_before_measuring() {
        let (image, stars) = field();
        let mut model = crate::spectral::SpectralModel::chroma_rgb_imx571();
        model.white = crate::spectral::SpectralWhite::EqualLineFlux;
        let options = ColorCalibrationOptions {
            spectral: Some(model),
            ..ColorCalibrationOptions::default()
        };
        let skip = fit_color(&image, &stars, &options, &Default::default()).unwrap_err();
        assert_eq!(skip.reason, ColorCalibrationSkipReason::InvalidOptions);
        assert!(skip.detail.contains("line wavelength"), "{}", skip.detail);
    }

    #[test]
    fn a_flat_topped_star_is_saturated_even_below_the_image_maximum() {
        let (mut image, stars) = field();
        let geometry = ApertureGeometry::new(7.0, 1.5);
        let ceilings = [f32::MAX; 3];
        let star = stars[0];
        assert!(measure(&image, star.x, star.y, &geometry, &ceilings).is_some());
        // Clip the star flat, as a sensor's full well does, well below the
        // brightest sample elsewhere in the image.
        let (cx, cy) = (star.x.round() as usize, star.y.round() as usize);
        let (width, _) = (image.width, image.height);
        for py in cy - 10..=cy + 10 {
            for px in cx - 10..=cx + 10 {
                for channel in 0..3 {
                    let value = &mut image.data[(py * width + px) * 3 + channel];
                    *value = value.min(400.0);
                }
            }
        }
        assert!(measure(&image, star.x, star.y, &geometry, &ceilings).is_none());
    }

    #[test]
    fn a_colourless_neighbour_still_disqualifies_a_calibrator() {
        let calibrator = ColorReferenceStar {
            x: 100.0,
            y: 100.0,
            g: 12.0,
            bp_rp: Some(0.8),
            source_id: None,
        };
        let binary = ColorReferenceStar {
            x: 108.0,
            y: 100.0,
            g: 11.0,
            bp_rp: None,
            source_id: None,
        };
        assert!(isolated_stars(&[calibrator, binary], 17.0).is_empty());
        assert_eq!(isolated_stars(&[calibrator], 17.0).len(), 1);
    }

    #[test]
    fn too_few_stars_or_a_mono_image_are_refused() {
        let (image, stars) = field();
        assert!(calibrate_color(&image, &stars[..5], &ColorCalibrationOptions::default()).is_err());
        let mono = LinearImage::new(10, 10, 1, vec![1.0; 100]).unwrap();
        assert!(calibrate_color(&mono, &stars, &ColorCalibrationOptions::default()).is_err());
    }

    #[test]
    fn gains_and_offsets_scale_each_channel_and_skip_non_finite_samples() {
        let mut samples = [1.0, 2.0, 3.0, f32::NAN, 4.0, 5.0];
        apply_color_gains(&mut samples, [2.0, 1.0, 0.5], [0.1, 0.0, -0.1]).unwrap();
        assert_eq!(samples[..3], [2.1, 2.0, 1.4]);
        assert!(samples[3].is_nan());
        assert_eq!(samples[4..], [4.0, 2.4]);
        assert!(apply_color_gains(&mut [1.0, 2.0], [1.0; 3], [0.0; 3]).is_err());
        assert!(apply_color_gains(&mut [], [1.0; 3], [0.0; 3]).is_err());
        assert!(apply_color_gains(&mut [1.0; 3], [f32::INFINITY, 1.0, 1.0], [0.0; 3]).is_err());
    }

    #[test]
    fn a_colour_matrix_keeps_gray_and_brings_colours_into_the_space() {
        let space = WorkingSpace::Srgb;
        let matrix = [[1.3, -0.2, -0.1], [-0.1, 1.2, -0.1], [0.0, -0.3, 1.3]];
        let mut samples = [
            0.5,
            0.5,
            0.5,
            1.0,
            0.0,
            0.0,
            f32::NAN,
            1.0,
            1.0,
            -0.02,
            -0.01,
            -0.03,
        ];
        apply_color_matrix(&mut samples, matrix, space).unwrap();
        // Gray stays gray.
        for value in &samples[..3] {
            assert!((value - 0.5).abs() < 1e-6, "{samples:?}");
        }
        // Pure camera red is outside sRGB; it comes in at its luminance,
        // still red.
        let red = &samples[3..6];
        assert!(red.iter().all(|value| *value >= 0.0), "{red:?}");
        assert!(red[0] > red[1] && red[0] > red[2], "{red:?}");
        let luminance = |color: [f32; 3]| {
            let weights = space.luma_weights();
            (0..3).map(|at| weights[at] * color[at]).sum::<f32>()
        };
        let light = crate::space::apply(matrix, [1.0, 0.0, 0.0]);
        assert!(
            (luminance([red[0], red[1], red[2]]) - luminance(light)).abs() < 1e-6,
            "{red:?} {light:?}"
        );
        // Non-finite pixels and noise below zero are not brought in.
        assert!(samples[6].is_nan() && samples[7] == 1.0 && samples[8] == 1.0);
        let noise = crate::space::apply(matrix, [-0.02, -0.01, -0.03]);
        assert_eq!(samples[9..], noise);
        assert!(apply_color_matrix(&mut [1.0, 2.0], matrix, space).is_err());
        let mut broken = matrix;
        broken[1][1] = f32::NAN;
        assert!(apply_color_matrix(&mut [1.0; 3], broken, space).is_err());
    }

    /// A sky levelled to zero keeps its mean and its noise: only light above
    /// the noise is brought inside the space.
    #[test]
    fn a_color_matrix_leaves_a_sky_at_zero_neutral() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let mut gauss = || {
            let (a, b) = (uniform(), uniform());
            (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
        };
        let space = WorkingSpace::Rec2020;
        let matrix = crate::spectral::SpectralModel::chroma_rgb_imx571()
            .camera_matrix(f64::from(SOLAR_BP_RP))
            .unwrap()
            .to_space(space);
        let pixels = 60_000;
        let mut sky: Vec<f32> = (0..pixels * 3).map(|_| gauss() as f32).collect();
        // A star the camera sees as pure red, far above the noise.
        sky.extend([500.0, 0.0, 0.0]);
        let plain: Vec<f32> = sky
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|pixel| crate::space::apply(matrix, *pixel))
            .collect();
        apply_color_matrix(&mut sky, matrix, space).unwrap();
        let star = &sky[pixels * 3..];
        assert!(plain[pixels * 3..].iter().any(|value| *value < 0.0));
        assert!(star.iter().all(|value| *value >= 0.0), "{star:?}");
        let moments = |data: &[f32], channel: usize| {
            let values = || {
                data[..pixels * 3]
                    .iter()
                    .skip(channel)
                    .step_by(3)
                    .map(|value| f64::from(*value))
            };
            let mean = values().sum::<f64>() / pixels as f64;
            let variance = values().map(|value| (value - mean).powi(2)).sum::<f64>();
            (mean, (variance / pixels as f64).sqrt())
        };
        for channel in 0..3 {
            let ((mean, deviation), (plain_mean, plain_deviation)) =
                (moments(&sky, channel), moments(&plain, channel));
            assert!(
                (mean - plain_mean).abs() < 0.005 * plain_deviation,
                "channel {channel}: {mean} and {plain_mean}"
            );
            assert!(
                (deviation / plain_deviation - 1.0).abs() < 0.01,
                "channel {channel}: {deviation} and {plain_deviation}"
            );
        }
    }

    #[test]
    fn a_spectral_calibration_with_a_space_carries_the_camera_into_it() {
        let scale = [0.55, 1.0, 1.7];
        let (image, stars) = spectral_field(0.2, 2.0, scale);
        let mut model = crate::spectral::SpectralModel::chroma_rgb_imx571();
        let camera = ColorCalibrationOptions {
            spectral: Some(model.clone()),
            ..ColorCalibrationOptions::default()
        };
        model.space = Some(WorkingSpace::DisplayP3);
        let wide = ColorCalibrationOptions {
            spectral: Some(model.clone()),
            ..ColorCalibrationOptions::default()
        };
        let in_camera = calibrate_color(&image, &stars, &camera).unwrap();
        let in_p3 = calibrate_color(&image, &stars, &wide).unwrap();
        assert_eq!((in_camera.space, in_camera.matrix), (None, None));
        assert_eq!(in_p3.space, Some(WorkingSpace::DisplayP3));
        let expected = model
            .camera_matrix(f64::from(SOLAR_BP_RP))
            .unwrap()
            .to_space(WorkingSpace::DisplayP3);
        assert_eq!(in_p3.matrix, Some(expected));
        // The gains are the camera's either way; the space changes only what
        // follows them.
        assert_eq!(in_p3.gains, in_camera.gains);
        let (mut first, mut second) = (image.clone(), image);
        in_camera.apply(&mut first).unwrap();
        in_p3.apply(&mut second).unwrap();
        let mut through = first.data.clone();
        apply_color_matrix(&mut through, expected, WorkingSpace::DisplayP3).unwrap();
        assert_eq!(second.data, through);
        // A calibration whose matrix and space disagree refuses to apply.
        let mut broken = in_p3.clone();
        broken.space = None;
        assert!(broken.apply(&mut first).is_err());
        // And the fields round-trip, absent when there is no space.
        let json = serde_json::to_string(&in_camera).unwrap();
        assert!(!json.contains("matrix"), "{json}");
        let back: ColorCalibration =
            serde_json::from_str(&serde_json::to_string(&in_p3).unwrap()).unwrap();
        assert_eq!(back.matrix, in_p3.matrix);
    }

    /// A clipped core comes out neutral, untouched sky keeps its colour, a
    /// partly clipped pixel rises part way and never falls, and a map at a
    /// whole fraction of the image's size is read at its own scale.
    #[test]
    fn neutralize_clipped_fades_clipped_pixels_to_their_brightest_channel() {
        // A row of nine: a tinted clipped core and halo, then sky.
        let tinted = [700.0_f32, 800.0, 780.0];
        let sky = [10.0_f32, 20.0, 15.0];
        let mut row = tinted.repeat(2);
        row.extend(sky.repeat(7));
        let mut image = LinearImage::new(9, 1, 3, row).unwrap();
        let mut marks = vec![0.0_f32; 9];
        marks[0] = 1.0;
        let map = LinearImage::new(9, 1, 1, marks).unwrap();
        neutralize_clipped(&mut image, &map).unwrap();
        assert_eq!(image.data[..3], [800.0; 3]);
        // The feather reaches the core's neighbour part way.
        assert!(
            image.data[3] > 700.0 && image.data[3] < 800.0,
            "{:?}",
            &image.data[3..6]
        );
        // Beyond the feather's reach, the sky keeps its colour.
        assert_eq!(image.data[8 * 3..], sky);

        // Partly clipped: raised toward the brightest channel, not all the way.
        let mut image = LinearImage::new(1, 1, 3, tinted.to_vec()).unwrap();
        let map = LinearImage::new(1, 1, 1, vec![0.25]).unwrap();
        neutralize_clipped(&mut image, &map).unwrap();
        for (channel, (&value, &before)) in image.data.iter().zip(&tinted).enumerate() {
            assert!(value >= before && value <= 800.0, "{channel}: {value}");
        }
        assert!(image.data[0] > 700.0 && image.data[0] < 800.0);

        // A 2x2 image read from a 1x1 map, as a drizzled stack is.
        let mut image = LinearImage::new(2, 2, 3, tinted.repeat(4)).unwrap();
        let map = LinearImage::new(1, 1, 1, vec![1.0]).unwrap();
        neutralize_clipped(&mut image, &map).unwrap();
        assert!(image.data.iter().all(|&value| value == 800.0));

        // A map that does not divide the image, or an image not RGB.
        let mut image = LinearImage::new(3, 1, 3, vec![1.0; 9]).unwrap();
        assert!(
            neutralize_clipped(
                &mut image,
                &LinearImage::new(2, 1, 1, vec![0.0; 2]).unwrap()
            )
            .is_err()
        );
        let mut mono = LinearImage::new(1, 1, 1, vec![1.0]).unwrap();
        assert!(
            neutralize_clipped(&mut mono, &LinearImage::new(1, 1, 1, vec![1.0]).unwrap()).is_err()
        );
    }

    /// A clipped core takes the colour of the unclipped light around it and
    /// keeps its brightest channel's level; the light around it is left as
    /// it was. A clipped area with nothing unclipped in reach is neutral.
    #[test]
    fn recolor_clipped_gives_a_core_the_colour_of_its_halo() {
        let (width, height) = (41, 41);
        // An orange star: a core clipped flat, tinted by gains, in a halo
        // twice as red as it is blue.
        let halo = [600.0_f32, 450.0, 300.0];
        let core = [900.0_f32, 1000.0, 980.0];
        let sky = [10.0_f32, 12.0, 11.0];
        let mut data = Vec::with_capacity(width * height * 3);
        let mut marks = vec![0.0_f32; width * height];
        for y in 0..height {
            for x in 0..width {
                let distance = (x as f32 - 20.0).hypot(y as f32 - 20.0);
                data.extend(if distance <= 3.0 {
                    marks[y * width + x] = 1.0;
                    core
                } else if distance <= 12.0 {
                    halo
                } else {
                    sky
                });
            }
        }
        let mut image = LinearImage::new(width, height, 3, data.clone()).unwrap();
        let map = LinearImage::new(width, height, 1, marks).unwrap();
        recolor_clipped(&mut image, &map).unwrap();
        let at = |image: &LinearImage, x: usize, y: usize| {
            let at = (y * width + x) * 3;
            [image.data[at], image.data[at + 1], image.data[at + 2]]
        };
        // The core's middle: as bright as it was, in the halo's colour.
        let middle = at(&image, 20, 20);
        assert!((middle[0] - 1000.0).abs() < 1e-2, "{middle:?}");
        assert!((middle[1] - 750.0).abs() < 1e-2, "{middle:?}");
        assert!((middle[2] - 500.0).abs() < 1e-2, "{middle:?}");
        // The halo beyond the feather and the sky are as they were.
        assert_eq!(at(&image, 30, 20), halo);
        assert_eq!(at(&image, 2, 2), sky);
        // Neutral, the same core is white.
        let mut neutral = LinearImage::new(width, height, 3, data).unwrap();
        neutralize_clipped(&mut neutral, &map).unwrap();
        assert_eq!(at(&neutral, 20, 20), [1000.0; 3]);

        // Clipped from edge to edge: nothing unclipped to read, so neutral.
        let mut image = LinearImage::new(4, 4, 3, core.repeat(16)).unwrap();
        let map = LinearImage::new(4, 4, 1, vec![1.0; 16]).unwrap();
        recolor_clipped(&mut image, &map).unwrap();
        assert!(image.data.iter().all(|&value| value == 1000.0));

        // The map must fit, and the image be RGB, as for the neutral one.
        let mut image = LinearImage::new(3, 1, 3, vec![1.0; 9]).unwrap();
        assert!(
            recolor_clipped(
                &mut image,
                &LinearImage::new(2, 1, 1, vec![0.0; 2]).unwrap()
            )
            .is_err()
        );
        let mut mono = LinearImage::new(1, 1, 1, vec![1.0]).unwrap();
        assert!(
            recolor_clipped(&mut mono, &LinearImage::new(1, 1, 1, vec![1.0]).unwrap()).is_err()
        );
    }

    #[test]
    fn proper_motion_moves_the_star_to_the_observation_epoch() {
        let wcs =
            seiza::Wcs::from_center_scale_rotation((56.75, 24.1), (500.0, 500.0), 1.0, 0.0, false);
        let at_2016 = ColorReferenceStar::from_gaia(
            &wcs,
            56.75,
            24.1,
            Some(0.0),
            Some(1000.0),
            None,
            9.0,
            Some(0.8),
        )
        .unwrap();
        let at_2026 = ColorReferenceStar::from_gaia(
            &wcs,
            56.75,
            24.1,
            Some(0.0),
            Some(1000.0),
            Some(2026.0),
            9.0,
            Some(0.8),
        )
        .unwrap();
        // 1"/yr north for ten years is ten 1" pixels.
        assert!(((at_2016.y - at_2026.y).abs() - 10.0).abs() < 0.01);
        assert!((at_2016.x - at_2026.x).abs() < 0.01);
    }

    /// The solved frame the test field was made from: one-arcsecond pixels
    /// around (56.75, 24.1), 1100 × 900.
    fn source_wcs() -> seiza::Wcs {
        seiza::Wcs::from_center_scale_rotation((56.75, 24.1), (549.5, 449.5), 1.0, 12.0, false)
    }

    /// How the test field was made from that frame: turned half round,
    /// drizzled onto a grid twice as fine, then cropped at (300, 150).
    fn source_to_field() -> AffineTransform {
        AffineTransform {
            matrix: [[-1.0, 0.0], [0.0, -1.0]],
            translation_x: 1099.0,
            translation_y: 899.0,
        }
        .then(AffineTransform::scale_about_pixel_centres(2.0))
        .then(AffineTransform {
            translation_x: -300.0,
            translation_y: -150.0,
            ..AffineTransform::IDENTITY
        })
    }

    /// The test field's stars as Gaia sources, placed through the source
    /// frame's solution.
    fn field_sources(stars: &[ColorReferenceStar]) -> Vec<GaiaColorSource> {
        let wcs = source_wcs();
        let to_field = source_to_field();
        stars
            .iter()
            .map(|star| {
                let (x, y) = to_field.inverse_apply(star.x, star.y);
                let (ra, dec) = wcs.pixel_to_world(x, y);
                GaiaColorSource {
                    ra,
                    dec,
                    pmra: None,
                    pmdec: None,
                    g: star.g,
                    bp_rp: star.bp_rp,
                    ruwe: None,
                    source_id: star.source_id,
                }
            })
            .collect()
    }

    fn auto_stretch() -> StretchStack {
        StretchStack::single(seiza_stretch::StretchConfig::auto_mtf(
            seiza_stretch::StretchParams::default(),
            200_000,
        ))
    }

    #[test]
    fn a_solution_carries_through_registration_turns_and_crops() {
        let wcs = source_wcs();
        let field = transform_wcs(&wcs, source_to_field()).unwrap();
        // A star at source pixel (100, 200) turns to (999, 699). Drizzled
        // 2×, that pixel's centre is at 2 × 999 + 0.5, 2 × 699 + 0.5, as
        // drizzle lays its output out; cropped, at 1698.5, 1248.5.
        let (ra, dec) = wcs.pixel_to_world(100.0, 200.0);
        let (x, y) = field.world_to_pixel(ra, dec).unwrap();
        assert!(
            (x - 1698.5).abs() < 1e-6 && (y - 1248.5).abs() < 1e-6,
            "{x} {y}"
        );
        // Binning is the same mapping the other way: pixels 0 and 1 make
        // binned pixel 0, so their shared edge, 0.5, is its centre.
        let bin = AffineTransform::scale_about_pixel_centres(0.5);
        assert_eq!(bin.apply(0.5, 0.5), (0.0, 0.0));
        assert_eq!(
            AffineTransform::scale_about_pixel_centres(2.0).apply(0.0, 0.0),
            (0.5, 0.5)
        );
        assert!((field.scale_arcsec_per_px() - 0.5).abs() < 1e-9);

        // Distortion carries through a crop, but not through a turn.
        let mut distorted = wcs.clone();
        distorted.sip = Some(seiza::Sip {
            order: 2,
            a: vec![1e-6, 0.0, 0.0],
            b: vec![0.0, 0.0, 1e-6],
            ap: Vec::new(),
            bp: Vec::new(),
        });
        let crop = AffineTransform {
            translation_x: -300.0,
            translation_y: -150.0,
            ..AffineTransform::IDENTITY
        };
        let cropped = transform_wcs(&distorted, crop).unwrap();
        // A fitted mapping that is a translation in all but rounding still
        // carries SIP.
        let fitted = AffineTransform {
            matrix: [[1.0 + 1e-12, -1e-13], [1e-13, 1.0 - 1e-12]],
            ..crop
        };
        assert!(transform_wcs(&distorted, fitted).is_ok());
        let (ra, dec) = distorted.pixel_to_world(900.0, 700.0);
        let (back_ra, back_dec) = cropped.pixel_to_world(600.0, 550.0);
        assert!((ra - back_ra).abs() < 1e-9 && (dec - back_dec).abs() < 1e-9);
        assert!(transform_wcs(&distorted, source_to_field()).is_err());
        let singular = AffineTransform {
            matrix: [[0.0, 0.0], [0.0, 0.0]],
            ..AffineTransform::IDENTITY
        };
        assert!(transform_wcs(&wcs, singular).is_err());
    }

    #[test]
    fn calibrate_and_stretch_recovers_the_gains_through_a_derived_solution() {
        let (image, stars) = field();
        let wcs = transform_wcs(&source_wcs(), source_to_field()).unwrap();
        let sources = field_sources(&stars);

        // From a photometry catalog on disk, as hosts with Seiza's catalogs
        // installed use it.
        let directory = tempfile::tempdir().unwrap();
        let mut builder = seiza::catalog::PhotometryCatalogBuilder::new(90, 2016.0, "test");
        for source in &sources {
            builder.add(seiza::catalog::PhotometricStar {
                ra: source.ra,
                dec: source.dec,
                g: source.g,
                bp_rp: source.bp_rp,
                reliable: true,
            });
        }
        builder
            .write_to(&directory.path().join("stars-gaia-photometry.bin"))
            .unwrap();
        let result = calibrate_and_stretch(
            image.clone(),
            Some(&wcs),
            GaiaColors::CatalogPath(Some(directory.path())),
            &ColorCalibrationOptions::default(),
            &auto_stretch(),
            None,
        )
        .unwrap();
        let calibration = result.calibration.calibration().expect("calibrated");
        assert!(
            (calibration.gains[0] - 1.0 / 0.6).abs() < 0.03,
            "{:?}",
            calibration.gains
        );
        assert!(
            (calibration.gains[2] - 1.0 / 1.4).abs() < 0.03,
            "{:?}",
            calibration.gains
        );
        assert_eq!(result.stretch_plans.len(), 1);
        assert_eq!(result.image.data.len(), image.data.len());
        assert!(
            result
                .image
                .data
                .iter()
                .all(|value| (0.0..=1.0).contains(value))
        );
        // Calibrated, the sky is one grey after the linked stretch too.
        let sky = sky_medians(&result.image);
        assert!(
            (sky[0] - sky[1]).abs() < 0.01 && (sky[2] - sky[1]).abs() < 0.01,
            "{sky:?}"
        );

        // From sources the caller has: the same answer, and the outcome
        // serializes for hosts that keep it.
        let mut calibrated = image.clone();
        let outcome = calibrate_color_image(
            &mut calibrated,
            Some(&wcs),
            GaiaColors::Sources {
                sources: &sources,
                epoch: None,
            },
            &ColorCalibrationOptions::default(),
        );
        let gains = outcome.calibration().unwrap().gains;
        assert!((gains[0] - calibration.gains[0]).abs() < 0.01);
        assert_ne!(calibrated, image);
        let json = serde_json::to_value(&outcome).unwrap();
        assert_eq!(json["status"], "calibrated");
        let back: ColorCalibrationOutcome = serde_json::from_value(json).unwrap();
        assert_eq!(back, outcome);
    }

    #[test]
    fn calibration_links_a_per_channel_stretch_and_a_skip_keeps_it() {
        let (image, stars) = field();
        let wcs = transform_wcs(&source_wcs(), source_to_field()).unwrap();
        let sources = field_sources(&stars);
        let mut unlinked = seiza_stretch::StretchConfig::auto_mtf(
            seiza_stretch::StretchParams::default(),
            200_000,
        );
        unlinked.color_strategy = seiza_stretch::ColorStrategy::Unlinked;
        let stack = StretchStack::new(vec![
            unlinked,
            seiza_stretch::StretchConfig::auto_mtf(
                seiza_stretch::StretchParams::default(),
                200_000,
            ),
        ])
        .unwrap();
        let gaia = GaiaColors::Sources {
            sources: &sources,
            epoch: None,
        };
        let options = ColorCalibrationOptions::default();

        let calibrated =
            calibrate_and_stretch(image.clone(), Some(&wcs), gaia, &options, &stack, None).unwrap();
        assert!(calibrated.calibration.calibration().is_some());
        assert_eq!(calibrated.linked_stages, vec![0]);
        // Linked, the calibrated sky stays one grey.
        let sky = sky_medians(&calibrated.image);
        assert!(
            (sky[0] - sky[1]).abs() < 0.01 && (sky[2] - sky[1]).abs() < 0.01,
            "{sky:?}"
        );

        // Without a solution nothing is calibrated, and the stage runs per
        // channel as asked.
        let skipped =
            calibrate_and_stretch(image.clone(), None, gaia, &options, &stack, None).unwrap();
        assert!(skipped.linked_stages.is_empty());
        let as_asked = stack
            .apply_f32_image(&image.data, ImageShape::new(image.width, image.height, 3))
            .unwrap()
            .data;
        assert_eq!(skipped.image.data, as_asked);
    }

    #[test]
    fn a_calibration_that_cannot_run_still_stretches_and_says_why() {
        let (image, stars) = field();
        let wcs = transform_wcs(&source_wcs(), source_to_field()).unwrap();
        let sources = field_sources(&stars);
        let options = ColorCalibrationOptions::default();
        let uncalibrated = auto_stretch()
            .apply_f32_image(&image.data, ImageShape::new(image.width, image.height, 3))
            .unwrap()
            .data;
        let reason = |wcs: Option<&seiza::Wcs>, gaia: GaiaColors<'_>| {
            let result =
                calibrate_and_stretch(image.clone(), wcs, gaia, &options, &auto_stretch(), None)
                    .unwrap();
            assert_eq!(result.image.data, uncalibrated);
            match result.calibration {
                ColorCalibrationOutcome::Skipped(skip) => skip.reason,
                calibrated => panic!("{calibrated:?}"),
            }
        };
        let all = GaiaColors::Sources {
            sources: &sources,
            epoch: None,
        };
        assert_eq!(reason(None, all), ColorCalibrationSkipReason::NoSolution);
        let empty = tempfile::tempdir().unwrap();
        assert_eq!(
            reason(Some(&wcs), GaiaColors::CatalogPath(Some(empty.path()))),
            ColorCalibrationSkipReason::NoCatalog
        );
        assert_eq!(
            reason(
                Some(&wcs),
                GaiaColors::Sources {
                    sources: &[],
                    epoch: None
                }
            ),
            ColorCalibrationSkipReason::NoStars
        );
        assert_eq!(
            reason(
                Some(&wcs),
                GaiaColors::Sources {
                    sources: &sources[..6],
                    epoch: None
                }
            ),
            ColorCalibrationSkipReason::TooFewStars
        );
        // A solution for another field places no star on this one.
        let elsewhere =
            seiza::Wcs::from_center_scale_rotation((200.0, -40.0), (600.0, 500.0), 1.0, 0.0, false);
        assert_eq!(
            reason(Some(&elsewhere), all),
            ColorCalibrationSkipReason::NoStars
        );

        let mut mono = LinearImage::new(10, 10, 1, vec![1.0; 100]).unwrap();
        let outcome = calibrate_color_image(&mut mono, Some(&wcs), all, &options);
        assert!(matches!(
            outcome,
            ColorCalibrationOutcome::Skipped(ColorCalibrationSkip {
                reason: ColorCalibrationSkipReason::NotRgb,
                ..
            })
        ));
        assert_eq!(
            serde_json::to_value(&outcome).unwrap(),
            serde_json::json!({
                "status": "skipped",
                "reason": "not_rgb",
                "detail": "colour calibration needs a three-channel image, not 1",
            })
        );
    }
}
