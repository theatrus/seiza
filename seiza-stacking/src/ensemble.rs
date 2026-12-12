//! Absolute and differential magnitudes from forced apertures on one solved frame.
use crate::ApertureMeasurement;
use crate::photometry::median;
use serde::{Deserialize, Serialize};

/// Why a catalog association, ensemble fit or throughput comparison could not run.
#[derive(Debug, thiserror::Error)]
pub enum PhotometryError {
    /// The records, passband or exposure time do not define one measurement per star.
    #[error("provide one catalog entry per aperture, a passband and positive exposure seconds")]
    InvalidExposure,
    /// The two frames have different sets of measurements.
    #[error("differential apertures must identify the same stars in both frames")]
    DifferentStars,
    /// Flagging or clipping left too few comparisons.
    #[error("at least {minimum} clean comparison stars are required")]
    TooFewComparisons {
        /// Minimum required by this estimator.
        minimum: usize,
    },
    /// The surviving standards have insufficient color spread.
    #[error("comparison colors do not constrain a color term")]
    ColorSpread,
    /// The measurements could not produce a finite calibration.
    #[error("non-finite photometric fit")]
    InvalidFit,
    /// The two calibrations use different reference systems.
    #[error("throughput needs the same catalog passband")]
    PassbandMismatch,
    /// A supplied zero point or its uncertainty is invalid.
    #[error("invalid photometric zero point")]
    InvalidZeroPoint,
    /// A reference band was not recognized.
    #[error("band must be standard, g, bp or rp")]
    UnknownBand,
    /// A comparison, check, target or excluded role was expected.
    #[error("unknown photometric role")]
    UnknownRole,
    /// A match status was not recognized.
    #[error("unknown aperture match status")]
    UnknownMatch,
    /// A supplied angular radius or epoch is invalid.
    #[error("invalid aperture match radius, blend radius or observation epoch")]
    InvalidMatchOptions,
    /// The installed catalog could not cover or decode the required sky region.
    #[error(transparent)]
    Catalog(#[from] seiza::catalog::gaia_dr4::GaiaDr4QueryError),
}
type Result<T> = std::result::Result<T, PhotometryError>;

/// Only curated, isolated comparison stars determine the calibration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PhotometricRole {
    /// An isolated, nonvariable star with a reference magnitude in the chosen system.
    Comparison,
    /// An independent standard whose residual is reported without entering the fit.
    Check,
    /// A science target, including a variable.
    Target,
    /// A known blend, suspect measurement or unreliable comparison.
    Excluded,
}

impl std::fmt::Display for PhotometricRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Comparison => "comparison",
            Self::Check => "check",
            Self::Target => "target",
            Self::Excluded => "excluded",
        })
    }
}
impl std::str::FromStr for PhotometricRole {
    type Err = PhotometryError;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "comparison" => Ok(Self::Comparison),
            "check" => Ok(Self::Check),
            "target" => Ok(Self::Target),
            "excluded" => Ok(Self::Excluded),
            _ => Err(PhotometryError::UnknownRole),
        }
    }
}

/// One reference entry in aperture order. All standard magnitudes must be in one passband.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EnsembleStar {
    /// Whether to fit or only measure this object.
    pub role: PhotometricRole,
    /// Gaia BP minus RP, in magnitudes.
    pub color: Option<f64>,
    /// Reference magnitude for a comparison or check.
    pub magnitude: Option<f64>,
    /// Catalog magnitude standard error for a comparison.
    pub error: Option<f64>,
}

/// Calibration for instrumental magnitudes measured from counts per second.
/// The zero point refers to a star with BP−RP = 1.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PhotometricZeroPoint {
    /// Catalog magnitude system and passband.
    pub passband: String,
    /// Magnitudes added at BP−RP = 1.
    pub magnitude: f64,
    /// Standard error at BP−RP = 1, in magnitudes.
    pub error: f64,
    /// Magnitudes added per magnitude redder than BP−RP = 1.
    #[serde(alias = "color_term")]
    pub color_term: f64,
}

/// The independently calibrated brightness of one target or check star.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EnsembleMagnitude {
    /// Calibrated magnitude in the chosen passband.
    pub magnitude: f64,
    /// Propagated one-sigma measurement and fit uncertainty, in magnitudes.
    pub error: f64,
    /// Measured minus catalog magnitude for a standard.
    pub residual: Option<f64>,
}

/// Catalog fit and its per-aperture diagnostics.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EnsembleCalibration {
    /// Transform from this image's counts per second to the catalog.
    pub calibration: PhotometricZeroPoint,
    /// Input indices of the comparisons retained by clipping.
    pub comparisons: Vec<usize>,
    /// Robust dispersion of the retained standards in magnitudes.
    pub scatter: f64,
    /// One result per input. Flagged apertures and unknown colors have no result.
    pub stars: Vec<Option<EnsembleMagnitude>>,
}

impl PhotometricZeroPoint {
    /// Count-rate ratio of this frame to a reference for a star of BP−RP = 1.
    /// Use identical instrument, units, gain and catalog passband. Its reciprocal
    /// scales this frame to the reference. Includes independent fit uncertainties.
    pub fn relative_throughput(&self, reference: &Self) -> Result<(f64, f64)> {
        if self.passband.trim().is_empty() || self.passband != reference.passband {
            return Err(PhotometryError::PassbandMismatch);
        }
        let ratio = 10.0_f64.powf(0.4 * (self.magnitude - reference.magnitude));
        let error = ratio * 0.4 * std::f64::consts::LN_10 * self.error.hypot(reference.error);
        if !ratio.is_finite()
            || ratio <= 0.0
            || self.error < 0.0
            || reference.error < 0.0
            || !error.is_finite()
        {
            return Err(PhotometryError::InvalidZeroPoint);
        }
        Ok((ratio, error))
    }
}

struct Standard {
    index: usize,
    x: f64,
    y: f64,
    variance: f64,
}
struct Line {
    x: f64,
    y: f64,
    slope: f64,
    weight: f64,
    xx: f64,
}
impl Line {
    fn at(&self, x: f64) -> f64 {
        self.y + self.slope * (x - self.x)
    }
    fn variance(&self, x: f64) -> f64 {
        1.0 / self.weight + (x - self.x).powi(2) / self.xx
    }
}

fn fit(rows: &[Standard]) -> Result<Line> {
    if rows.len() < 4 {
        return Err(PhotometryError::TooFewComparisons { minimum: 4 });
    }
    let weight: f64 = rows.iter().map(|s| 1.0 / s.variance).sum();
    let x = rows.iter().map(|s| s.x / s.variance).sum::<f64>() / weight;
    let y = rows.iter().map(|s| s.y / s.variance).sum::<f64>() / weight;
    let xx: f64 = rows.iter().map(|s| (s.x - x).powi(2) / s.variance).sum();
    if xx / weight < 1e-8 || !xx.is_finite() {
        return Err(PhotometryError::ColorSpread);
    }
    let slope = rows
        .iter()
        .map(|s| (s.x - x) * (s.y - y) / s.variance)
        .sum::<f64>()
        / xx;
    if !slope.is_finite() || !x.is_finite() || !y.is_finite() || !weight.is_finite() {
        return Err(PhotometryError::InvalidFit);
    }
    Ok(Line {
        x,
        y,
        slope,
        weight,
        xx,
    })
}

// A known neighbor can contaminate a standard even when it has no useful
// magnitude of its own. Sweep in x to avoid scanning every pair in a field.
fn overlapping_apertures(measurements: &[ApertureMeasurement]) -> Vec<bool> {
    let mut circles: Vec<_> = measurements
        .iter()
        .enumerate()
        .filter_map(|(i, m)| {
            let r = (m.aperture_area / std::f64::consts::PI).sqrt();
            (r.is_finite() && m.x.is_finite() && m.y.is_finite()).then_some((
                m.x - r,
                m.x,
                m.y,
                r,
                i,
            ))
        })
        .collect();
    circles.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut overlap = vec![false; measurements.len()];
    for (j, &(_, x, y, r, i)) in circles.iter().enumerate() {
        for &(left, other_x, other_y, other_r, other) in &circles[j + 1..] {
            if left > x + r {
                break;
            }
            if (other_x - x).hypot(other_y - y) <= r + other_r {
                overlap[i] = true;
                overlap[other] = true;
            }
        }
    }
    overlap
}

/// Fit an exposure-normalized zero point and color term against stable standards.
/// Supply apertures in the same order as the catalog records. Saturated, incomplete
/// and unusable apertures and all non-comparison roles are excluded from the fit.
/// Known blends and variables must be identified by the caller. Missing errors
/// cannot carry statistical weight. Four clean comparisons with color spread are required.
pub fn calibrate_apertures(
    measurements: &[ApertureMeasurement],
    catalog: &[EnsembleStar],
    passband: &str,
    exposure_seconds: f64,
) -> Result<EnsembleCalibration> {
    if measurements.len() != catalog.len()
        || !exposure_seconds.is_finite()
        || exposure_seconds <= 0.0
        || passband.trim().is_empty()
    {
        return Err(PhotometryError::InvalidExposure);
    }
    let exposure_mag = 2.5 * exposure_seconds.log10();
    let overlaps = overlapping_apertures(measurements);
    let observed = |i: usize| {
        let m = &measurements[i];
        let star = catalog[i];
        if overlaps[i]
            || m.flags.saturated
            || m.flags.missing_coverage
            || m.flags.unusable
            || star.role == PhotometricRole::Excluded
        {
            return None;
        }
        let x = star.color.filter(|v| v.is_finite())? - 1.0;
        let value = m.magnitude.filter(|v| v.is_finite())? + exposure_mag;
        let noise = m.magnitude_error.filter(|v| v.is_finite() && *v >= 0.0)?;
        Some((x, value, noise))
    };
    let mut rows: Vec<_> = catalog
        .iter()
        .enumerate()
        .filter(|(_, s)| s.role == PhotometricRole::Comparison)
        .filter_map(|(index, s)| {
            let (x, mag, noise) = observed(index)?;
            let y = s.magnitude.filter(|v| v.is_finite())? - mag;
            let err = s.error.filter(|v| v.is_finite() && *v >= 0.0)?;
            Some(Standard {
                index,
                x,
                y,
                variance: (noise * noise + err * err).max(1e-6),
            })
        })
        .collect();
    // Seed clipping with medians in two color groups, so a single variable
    // carrying a tiny formal error cannot set its own rejection threshold.
    if rows.len() < 4 {
        return Err(PhotometryError::TooFewComparisons { minimum: 4 });
    }
    rows.sort_by(|a, b| a.x.total_cmp(&b.x));
    let (blue, red) = rows.split_at(rows.len() / 2);
    let centers = |group: &[Standard]| {
        (
            median(&group.iter().map(|s| s.x).collect::<Vec<_>>()),
            median(&group.iter().map(|s| s.y).collect::<Vec<_>>()),
        )
    };
    let ((x0, y0), (x1, y1)) = (centers(blue), centers(red));
    let mut slope = if x1 > x0 { (y1 - y0) / (x1 - x0) } else { 0.0 };
    let mut intercept = median(&rows.iter().map(|s| s.y - slope * s.x).collect::<Vec<_>>());
    let mut seeded = false;
    loop {
        let residuals: Vec<_> = rows.iter().map(|s| s.y - intercept - slope * s.x).collect();
        let center = median(&residuals);
        let scatter = 1.4826
            * median(
                &residuals
                    .iter()
                    .map(|r| (r - center).abs())
                    .collect::<Vec<_>>(),
            );
        let before = rows.len();
        rows.retain(|s| {
            (s.y - intercept - slope * s.x - center).abs() <= 4.0 * scatter.hypot(s.variance.sqrt())
        });
        let line = fit(&rows)?;
        let converged = seeded && before == rows.len();
        seeded = true;
        slope = line.slope;
        intercept = line.at(0.0);
        if converged {
            let reduced = rows
                .iter()
                .map(|s| (s.y - line.at(s.x)).powi(2) / s.variance)
                .sum::<f64>()
                / (rows.len() - 2) as f64;
            let variance_scale = reduced.max(1.0);
            let calibration = PhotometricZeroPoint {
                passband: passband.to_owned(),
                magnitude: intercept,
                error: (variance_scale * line.variance(0.0)).sqrt(),
                color_term: slope,
            };
            let stars = (0..catalog.len())
                .map(|i| {
                    let (x, mag, noise) = observed(i)?;
                    let magnitude = mag + line.at(x);
                    Some(EnsembleMagnitude {
                        magnitude,
                        error: (noise * noise + variance_scale * line.variance(x)).sqrt(),
                        residual: catalog[i]
                            .magnitude
                            .filter(|v| v.is_finite())
                            .map(|v| magnitude - v),
                    })
                })
                .collect();
            let mut comparisons: Vec<_> = rows.iter().map(|s| s.index).collect();
            comparisons.sort_unstable();
            return Ok(EnsembleCalibration {
                calibration,
                comparisons,
                scatter,
                stars,
            });
        }
    }
}

/// A change in magnitude between two frames after removing the ensemble change.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct MagnitudeChange {
    /// Current minus reference magnitude. Positive means fainter.
    pub change: f64,
    /// Propagated one-sigma uncertainty, in magnitudes.
    pub error: f64,
}

/// Differential light curve samples, relative to the same comparison stars.
#[derive(Clone, Debug, Serialize)]
pub struct DifferentialPhotometry {
    /// Common instrumental magnitude change, including exposure time and throughput.
    pub offset: MagnitudeChange,
    /// Input indices of stable comparisons retained by clipping.
    pub comparisons: Vec<usize>,
    /// Changes in input order. A flagged aperture in either frame has no result.
    pub stars: Vec<Option<MagnitudeChange>>,
}

/// Compare matching apertures on two frames through the same instrument passband.
/// Inputs must identify the same stars in the same order, even when their pixels
/// differ. This differential measurement requires no catalog magnitudes or colors.
/// At least three distinct comparisons must survive in both frames.
pub fn differential_apertures(
    current: &[ApertureMeasurement],
    reference: &[ApertureMeasurement],
    roles: &[PhotometricRole],
) -> Result<DifferentialPhotometry> {
    if current.len() != reference.len() || current.len() != roles.len() {
        return Err(PhotometryError::DifferentStars);
    }
    let overlaps = overlapping_apertures(current);
    let prior_overlaps = overlapping_apertures(reference);
    let clean = |m: &ApertureMeasurement| {
        if m.flags.saturated || m.flags.missing_coverage || m.flags.unusable {
            return None;
        }
        Some((
            m.magnitude.filter(|v| v.is_finite())?,
            m.magnitude_error.filter(|v| v.is_finite() && *v >= 0.0)?,
        ))
    };
    let changes: Vec<_> = current
        .iter()
        .zip(reference)
        .enumerate()
        .map(|(i, (a, b))| {
            if overlaps[i] || prior_overlaps[i] || roles[i] == PhotometricRole::Excluded {
                return None;
            }
            let (a, ea) = clean(a)?;
            let (b, eb) = clean(b)?;
            Some((a - b, ea.hypot(eb).max(0.001)))
        })
        .collect();
    let mut comparisons: Vec<_> = changes
        .iter()
        .enumerate()
        .filter_map(|(i, c)| (roles[i] == PhotometricRole::Comparison && c.is_some()).then_some(i))
        .collect();
    let mut center = None;
    loop {
        if comparisons.len() < 3 {
            return Err(PhotometryError::TooFewComparisons { minimum: 3 });
        }
        let values: Vec<_> = comparisons.iter().map(|&i| changes[i].unwrap().0).collect();
        let location = center.unwrap_or_else(|| median(&values));
        let middle = median(&values);
        let scatter = 1.4826
            * median(
                &values
                    .iter()
                    .map(|v| (v - middle).abs())
                    .collect::<Vec<_>>(),
            );
        let before = comparisons.len();
        comparisons.retain(|&i| {
            let (change, error) = changes[i].unwrap();
            (change - location).abs() <= 4.0 * scatter.hypot(error)
        });
        if comparisons.len() < 3 {
            continue;
        }
        let mut sum = 0.0;
        let mut weights = 0.0;
        for &i in &comparisons {
            let (value, noise) = changes[i].unwrap();
            let w = 1.0 / noise.powi(2);
            sum += w * value;
            weights += w;
        }
        let offset = sum / weights;
        if !offset.is_finite() || !weights.is_finite() {
            return Err(PhotometryError::InvalidFit);
        }
        if center.is_some() && before == comparisons.len() {
            let reduced = comparisons
                .iter()
                .map(|&i| {
                    let (v, e) = changes[i].unwrap();
                    ((v - offset) / e).powi(2)
                })
                .sum::<f64>()
                / (comparisons.len() - 1) as f64;
            let extra_variance = (reduced - 1.0).max(0.0) / weights;
            let stars = changes
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let (value, noise) = (*c)?;
                    // A fitted comparison's measurement also contributes to the
                    // offset; independent checks and science targets do not.
                    let covariance = if comparisons.binary_search(&i).is_ok() {
                        -1.0 / weights
                    } else {
                        1.0 / weights
                    };
                    Some(MagnitudeChange {
                        change: value - offset,
                        error: (noise.powi(2) + covariance + extra_variance)
                            .max(0.0)
                            .sqrt(),
                    })
                })
                .collect();
            return Ok(DifferentialPhotometry {
                offset: MagnitudeChange {
                    change: offset,
                    error: (1.0 / weights + extra_variance).sqrt(),
                },
                comparisons,
                stars,
            });
        }
        center = Some(offset);
    }
}

/// A catalog standard's sky position at the observation epoch. For a transformed
/// standard system, supply its published magnitude and error (e.g. Gaia synthetic V).
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ApertureStandard {
    /// ICRS right ascension and declination in degrees.
    pub ra: f64,
    /// ICRS declination in degrees.
    pub dec: f64,
    /// Intended use of this source.
    pub role: PhotometricRole,
    /// Standard magnitude. Leave absent for a target or a Gaia-band measurement.
    pub magnitude: Option<f64>,
    /// Standard magnitude error, in magnitudes.
    pub error: Option<f64>,
}

/// Reference magnitudes to use when placing standards on a solved frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ApertureBand {
    /// Use the supplied reference magnitudes in the user's standard passband.
    Standard,
    /// Gaia G mean magnitude and flux error.
    G,
    /// Gaia BP mean magnitude and flux error.
    Bp,
    /// Gaia RP mean magnitude and flux error.
    Rp,
}
impl std::fmt::Display for ApertureBand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Standard => "standard",
            Self::G => "g",
            Self::Bp => "bp",
            Self::Rp => "rp",
        })
    }
}
impl std::str::FromStr for ApertureBand {
    type Err = PhotometryError;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "standard" => Ok(Self::Standard),
            "g" => Ok(Self::G),
            "bp" => Ok(Self::Bp),
            "rp" => Ok(Self::Rp),
            _ => Err(PhotometryError::UnknownBand),
        }
    }
}

/// Distances for catalog matching and blend screening, both in arcseconds.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ApertureMatchOptions {
    /// Match only a single DR4 source within this distance of the supplied sky position.
    pub match_arcsec: f64,
    /// Reject another catalog source within this distance and three magnitudes of the matched source.
    pub blend_arcsec: f64,
    /// Julian year of the exposure. None uses J2017.5.
    pub epoch: Option<f64>,
    /// Reference passband for the catalog magnitudes.
    pub band: ApertureBand,
}

/// Result of matching a proposed standard against DR4.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ApertureMatch {
    /// Unique match with usable BP−RP.
    Matched,
    /// No catalog counterpart at this position.
    Missing,
    /// Multiple sources satisfy the match radius.
    Ambiguous,
    /// An aperture contains light from another known source.
    Blended,
    /// The catalog color is absent or its astrometric solution has high RUWE.
    Unreliable,
}

impl std::fmt::Display for ApertureMatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Matched => "matched",
            Self::Missing => "missing",
            Self::Ambiguous => "ambiguous",
            Self::Blended => "blended",
            Self::Unreliable => "unreliable",
        })
    }
}
impl std::str::FromStr for ApertureMatch {
    type Err = PhotometryError;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "matched" => Ok(Self::Matched),
            "missing" => Ok(Self::Missing),
            "ambiguous" => Ok(Self::Ambiguous),
            "blended" => Ok(Self::Blended),
            "unreliable" => Ok(Self::Unreliable),
            _ => Err(PhotometryError::UnknownMatch),
        }
    }
}

/// Position and photometric record for a forced aperture. A failed association
/// stays in input order as an excluded record. A position behind the WCS has no pixel.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlacedAperture {
    /// Zero-based pixel centers.
    pub position: Option<[f64; 2]>,
    /// DR4 identifier for a unique match.
    pub source_id: Option<u64>,
    /// Match quality, including detected blends.
    pub quality: ApertureMatch,
    /// Entry for calibrate_apertures, in the same order as the positions.
    pub standard: EnsembleStar,
}

/// Place external standards or targets on a solved image using DR4 astrometry and
/// BP−RP. For Gaia bands, obtain the magnitude and uncertainty from the same row.
/// Neighbor screening is limited to the installed catalog's magnitude depth.
/// Comparison roles require the caller's variability vetting.
pub fn place_dr4_apertures(
    catalog: &seiza::catalog::gaia_dr4::GaiaDr4Catalog,
    wcs: &seiza::Wcs,
    stars: &[ApertureStandard],
    options: &ApertureMatchOptions,
) -> Result<Vec<PlacedAperture>> {
    use seiza::catalog::{
        angular_separation_deg,
        gaia_dr4::{GaiaDr4Cone, GaiaDr4Star},
        propagate_proper_motion,
    };
    let years = options.epoch.unwrap_or(GaiaDr4Star::EPOCH) - GaiaDr4Star::EPOCH;
    if !years.is_finite()
        || !(options.match_arcsec.is_finite()
            && options.match_arcsec > 0.0
            && options.blend_arcsec.is_finite()
            && options.blend_arcsec >= 0.0)
    {
        return Err(PhotometryError::InvalidMatchOptions);
    }
    stars
        .iter()
        .map(|s| {
            let rows = catalog.cone_search(GaiaDr4Cone {
                ra: s.ra,
                dec: s.dec,
                max_mag: catalog.coverage().max_mag,
                radius_deg: (options.match_arcsec + options.blend_arcsec + 12.0 * years.abs())
                    / 3600.0,
            })?;
            let field: Vec<_> = rows
                .iter()
                .map(|row| {
                    let (ra, dec) = propagate_proper_motion(
                        row.ra,
                        row.dec,
                        row.pmra.unwrap_or_default(),
                        row.pmdec.unwrap_or_default(),
                        years,
                    );
                    (row, ra, dec)
                })
                .collect();
            let mut matches = field.iter().filter(|(_, ra, dec)| {
                angular_separation_deg(s.ra, s.dec, *ra, *dec) * 3600.0 <= options.match_arcsec
            });
            let mut result = PlacedAperture {
                position: wcs.world_to_pixel(s.ra, s.dec).map(|(x, y)| [x, y]),
                source_id: None,
                quality: ApertureMatch::Missing,
                standard: EnsembleStar {
                    role: PhotometricRole::Excluded,
                    color: None,
                    magnitude: s.magnitude,
                    error: s.error,
                },
            };
            if let Some(&(row, ra, dec)) = matches.next() {
                if matches.next().is_some() {
                    result.quality = ApertureMatch::Ambiguous;
                    return Ok(result);
                }
                result.source_id = Some(row.source_id);
                result.position = wcs.world_to_pixel(ra, dec).map(|(x, y)| [x, y]);
                result.standard.color = row
                    .bp
                    .zip(row.rp)
                    .map(|(b, r)| f64::from(b - r))
                    .filter(|c| c.is_finite());
                let blended = field.iter().any(|(n, r, d)| {
                    n.source_id != row.source_id
                        && n.g <= row.g + 3.0
                        && angular_separation_deg(ra, dec, *r, *d) * 3600.0 <= options.blend_arcsec
                });
                result.quality = if blended {
                    ApertureMatch::Blended
                } else if result.standard.color.is_none()
                    || row.ruwe.is_some_and(|v| !v.is_finite() || v >= 1.4)
                {
                    ApertureMatch::Unreliable
                } else {
                    ApertureMatch::Matched
                };
                if result.quality == ApertureMatch::Matched {
                    result.standard.role = s.role;
                }
                if options.band != ApertureBand::Standard {
                    let (mag, snr) = match options.band {
                        ApertureBand::G => (Some(row.g), row.g_flux_over_error),
                        ApertureBand::Bp => (row.bp, row.bp_flux_over_error),
                        ApertureBand::Rp => (row.rp, row.rp_flux_over_error),
                        ApertureBand::Standard => unreachable!(),
                    };
                    result.standard.magnitude = mag.map(f64::from);
                    result.standard.error = snr
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .map(|v| 2.5 / (std::f64::consts::LN_10 * f64::from(v)));
                }
            }
            Ok(result)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ApertureGeometry, ApertureMaps, AperturePhotometryOptions, LinearImage, aperture_photometry,
    };
    use seiza::catalog::gaia_dr4::{GaiaDr4Catalog, GaiaDr4Cone, GaiaDr4Star};

    #[test]
    fn ensemble_measures_targets_and_relative_throughput_on_disjoint_panels() {
        let positions: Vec<_> = (0..12)
            .map(|i| [20.0 + 24.0 * (i % 4) as f64, 20.0 + 24.0 * (i / 4) as f64])
            .collect();
        let catalog: Vec<_> = (0..12)
            .map(|i| EnsembleStar {
                role: match i {
                    8 => PhotometricRole::Check,
                    9 => PhotometricRole::Target,
                    10 => PhotometricRole::Excluded,
                    _ => PhotometricRole::Comparison,
                },
                color: Some(0.2 + 0.13 * i as f64),
                magnitude: Some(12.0 + 0.09 * i as f64),
                error: Some(0.01),
            })
            .collect();
        let panel = |seconds: f64, transmission: f64, offset: f64| {
            let mut image = vec![100.0; 120 * 100];
            let mut rows = catalog.clone();
            for (i, (p, s)) in positions.iter().zip(&mut rows).enumerate() {
                let mag = s.magnitude.unwrap() + offset;
                s.magnitude = Some(mag);
                let counts = seconds
                    * transmission
                    * 10.0_f64.powf(-0.4 * (mag - 21.0 - 0.2 * (s.color.unwrap() - 1.0)));
                image[p[1] as usize * 120 + p[0] as usize] +=
                    (if i == 11 { 8.0 * counts } else { counts }) as f32;
            }
            let mut apertures = aperture_photometry(
                &LinearImage::new(120, 100, 1, image).unwrap(),
                &positions,
                &AperturePhotometryOptions::new(ApertureGeometry::new(3.0, 6.0, 9.0)),
                &ApertureMaps::default(),
            )
            .unwrap();
            apertures[1].flags.saturated = true;
            // A second catalog position in this aperture would count its flux twice.
            apertures[3].x = apertures[2].x + 1.0;
            let fit = calibrate_apertures(&apertures, &rows, "Johnson V", seconds).unwrap();
            assert_eq!(fit.comparisons, vec![0, 4, 5, 6, 7]);
            assert!(fit.stars[1].is_none() && fit.stars[2].is_none() && fit.stars[10].is_none());
            assert!(fit.stars[8].as_ref().unwrap().residual.unwrap().abs() < 1e-5);
            assert!(
                (fit.stars[9].as_ref().unwrap().magnitude - rows[9].magnitude.unwrap()).abs()
                    < 1e-5
            );
            assert!((fit.calibration.color_term - 0.2).abs() < 1e-5);
            fit.calibration
        };
        let clear = panel(30.0, 1.0, 0.0);
        let cloudy = panel(60.0, 0.6, 1.0);
        let (ratio, error) = cloudy.relative_throughput(&clear).unwrap();
        assert!((ratio - 0.6).abs() < 1e-5 && error > 0.0);
        assert!(
            cloudy
                .relative_throughput(&PhotometricZeroPoint {
                    passband: "Gaia BP".into(),
                    ..clear
                })
                .is_err()
        );
    }

    #[test]
    fn standards_use_the_observation_epoch_catalog_band_and_neighbors() {
        let wcs = seiza::Wcs {
            crval: (25.0, 0.0),
            crpix: (30.0, 30.0),
            cd: [[-1.0 / 3600.0, 0.0], [0.0, 1.0 / 3600.0]],
            sip: None,
        };
        let star = GaiaDr4Star {
            source_id: 1,
            ra: 25.0,
            dec: 0.0,
            g: 10.0,
            bp: Some(10.5),
            rp: Some(9.7),
            g_flux_over_error: Some(200.0),
            bp_flux_over_error: Some(100.0),
            rp_flux_over_error: None,
            ruwe: Some(1.0),
            pmra: Some(1000.0),
            pmdec: None,
            parallax_mas: None,
            parallax_error_mas: None,
            gsp_phot_distance: None,
            xp: None,
        };
        let neighbor = GaiaDr4Star {
            source_id: 2,
            ra: 25.0 + 14.0 / 3600.0,
            pmra: None,
            ..star.clone()
        };
        let mut file = tempfile::NamedTempFile::new().unwrap();
        GaiaDr4Catalog::write_regional(
            file.as_file_mut(),
            GaiaDr4Cone {
                ra: 25.0,
                dec: 0.0,
                radius_deg: 1.0,
                max_mag: 13.0,
            },
            vec![star, neighbor],
        )
        .unwrap();
        let catalog = GaiaDr4Catalog::open(file.path()).unwrap();
        let standards = [ApertureStandard {
            ra: 25.0 + 10.0 / 3600.0,
            dec: 0.0,
            role: PhotometricRole::Check,
            magnitude: Some(12.3),
            error: Some(0.03),
        }];
        let options = ApertureMatchOptions {
            epoch: Some(2027.5),
            match_arcsec: 1.0,
            blend_arcsec: 2.0,
            band: ApertureBand::Bp,
        };
        let place = |op: &ApertureMatchOptions| {
            place_dr4_apertures(&catalog, &wcs, &standards, op)
                .unwrap()
                .remove(0)
        };
        let p = place(&options);
        assert_eq!(p.quality, ApertureMatch::Matched);
        assert_eq!(p.standard.role, PhotometricRole::Check);
        assert_eq!(p.standard.magnitude, Some(10.5));
        assert!((p.standard.error.unwrap() - 0.01085736).abs() < 1e-7);
        assert!((p.position.unwrap()[0] - 20.0).abs() < 1e-4);
        assert_eq!(
            place(&ApertureMatchOptions {
                band: ApertureBand::Standard,
                ..options
            })
            .standard
            .magnitude,
            Some(12.3)
        );
        assert_eq!(
            place(&ApertureMatchOptions {
                epoch: None,
                ..options
            })
            .quality,
            ApertureMatch::Missing
        );
        let blend = place(&ApertureMatchOptions {
            blend_arcsec: 5.0,
            ..options
        });
        assert_eq!(
            (blend.quality, blend.standard.role),
            (ApertureMatch::Blended, PhotometricRole::Excluded)
        );
        assert_eq!(
            place(&ApertureMatchOptions {
                match_arcsec: 5.0,
                ..options
            })
            .quality,
            ApertureMatch::Ambiguous
        );
    }
}
