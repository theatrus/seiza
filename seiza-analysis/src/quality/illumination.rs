//! Repeat-visit checks. Detector coordinates need tightly aligned exposures.
//! Calibrated sky comparisons instead register the small summaries by WCS.
use super::{Grid, LightMeasurement, median, sample};
use crate::Error;
use seiza_calibration::{LightRotation, MatchTolerances};
use seiza_core::Wcs;
use seiza_fits::{FitsImage, HeaderValue};
use seiza_stacking::{CalibrationMasters, FitsFrame};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

// A candidate needs at least five independent comparison samples. A pair of
// discordant exposures can't establish which visit has a bad background.
const MIN_VISITS: usize = 6;

pub(super) fn center_fraction(m: &LightMeasurement) -> Option<f64> {
    let value = m.metrics.center_drop? / m.sky;
    (m.sky > 0. && value.is_finite()).then_some(value)
}

pub(super) fn abnormal_center(m: &LightMeasurement, grid: &Grid) -> Option<&'static str> {
    let value = center_fraction(m)?;
    if m.dark_center || m.metrics.stars < 8. || grid.center_changes.len() < MIN_VISITS {
        return None;
    }
    // Leave out the candidate. A run of bad exposures should not raise its
    // own threshold. The floor is in fractional detector sky units.
    let mut others = grid.center_changes.clone();
    others.swap_remove(others.iter().position(|&x| x == value)?);
    let (reference, scatter) = location_scatter(&others)?;
    let excess = reference - value;
    if excess.abs() <= 0.004_f64.max(4.5 * scatter) {
        return None;
    }
    // Require a second spatial signature of the same sign in two neighboring
    // center cells. This rejects isolated bright stars and one-cell defects.
    let residual = std::array::from_fn::<_, 16, _>(|i| m.background[i] - grid.backgrounds[i]);
    let level = median(&residual)?;
    let supports = |i: usize| (residual[i] - level) * excess.signum() > 0.002;
    if !((supports(5) || supports(10)) && (supports(6) || supports(9))) {
        return None;
    }
    Some(if excess > 0. {
        "Unusually bright center compared with aligned exposures"
    } else {
        "Unusually dark center compared with aligned exposures"
    })
}

fn location_scatter(values: &[f64]) -> Option<(f64, f64)> {
    let mid = median(values)?;
    let deviations: Vec<_> = values.iter().map(|v| (v - mid).abs()).collect();
    Some((mid, median(&deviations)?))
}

/// Matched master paths used only for the background comparison. Other
/// quality measurements still use the original detector pixels.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackgroundCalibration {
    /// Master bias for this detector.
    pub bias: PathBuf,
    /// Master flat for this filter. Calibrated flats must declare that state.
    pub flat: PathBuf,
    /// Ignore the sky angle when the camera stayed fixed to the telescope.
    #[serde(default)]
    pub fixed_camera: bool,
}

const SIDE: usize = 12;
type Map = [[f64; SIDE]; SIDE];

/// Cell medians on the undistorted TAN plane. Only the small grid and its
/// astrometry survive measurement. No image paths or detector pixels do.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct SkyGrid {
    crval: (f64, f64),
    crpix: (f64, f64),
    cd: [[f64; 2]; 2],
    cells: Map,
    floor: f64,
}

impl BackgroundCalibration {
    pub(super) fn measure(
        &self,
        image: &FitsImage,
        wcs: &Wcs,
        channel: Option<&str>,
    ) -> Result<Option<SkyGrid>, Error> {
        if image.bayer_pattern().is_some() || image.width.min(image.height) < SIDE * 8 {
            return Ok(None);
        }
        // Use the same master preparation, compatibility checks and flat
        // normalization as integration, before any sky-coordinate resampling.
        let invalid =
            |e: seiza_stacking::Error| Error::Invalid(format!("background calibration: {e}"));
        let masters =
            CalibrationMasters::from_fits_paths(Some(&self.bias), None, Some(&self.flat), None)
                .map_err(invalid)?;
        let mut frame = FitsFrame::from_fits(image.clone(), None).map_err(invalid)?;
        // The host can correct a stale FILTER, or an XISF property can supply
        // a missing one. Match the flat to the same band we will compare.
        if let Some(filter) = channel {
            frame.headers.retain(|(key, _)| key != "FILTER");
            frame
                .headers
                .push(("FILTER".into(), HeaderValue::String(filter.into())));
        }
        let mut tolerances = MatchTolerances::default();
        if self.fixed_camera {
            tolerances.light_rotation = LightRotation::Unknown;
        }
        masters
            .validate_light_frame_with(&frame, &tolerances)
            .map_err(invalid)?;
        masters
            .apply(&mut frame.image, frame.exposure_seconds, None)
            .map_err(invalid)?;
        let (values, width, height) = sample(&frame.image.data, image.width, image.height, false);
        Ok(SkyGrid::measure(
            &values,
            width,
            height,
            image.width,
            image.height,
            wcs,
        ))
    }
}

impl SkyGrid {
    fn wcs(&self) -> Wcs {
        Wcs {
            crval: self.crval,
            crpix: self.crpix,
            cd: self.cd,
            sip: None,
        }
    }

    pub(super) fn measure(
        values: &[f64],
        w: usize,
        h: usize,
        width: usize,
        height: usize,
        wcs: &Wcs,
    ) -> Option<Self> {
        let sx = width as f64 / SIDE as f64;
        let sy = height as f64 / SIDE as f64;
        // Cell zero is centered half a cell from the detector boundary.
        let mut grid = Self {
            crval: wcs.crval,
            crpix: (
                (wcs.crpix.0 + 0.5) / sx - 0.5,
                (wcs.crpix.1 + 0.5) / sy - 0.5,
            ),
            cd: wcs.cd.map(|[x, y]| [x * sx, y * sy]),
            cells: [[0.; SIDE]; SIDE],
            floor: 0.,
        };
        let tan = grid.wcs();
        let mut bins = vec![Vec::new(); SIDE * SIDE];
        for (n, &value) in values.iter().enumerate() {
            if !value.is_finite() {
                continue;
            }
            let u = (n % w) as f64 + 0.5;
            let v = (n / w) as f64 + 0.5;
            let (x, y) = if wcs.sip.is_some() {
                let (ra, dec) = wcs.pixel_to_world(
                    u * width as f64 / w as f64 - 0.5,
                    v * height as f64 / h as f64 - 0.5,
                );
                tan.world_to_pixel(ra, dec)?
            } else {
                (
                    u * SIDE as f64 / w as f64 - 0.5,
                    v * SIDE as f64 / h as f64 - 0.5,
                )
            };
            let (i, j) = (x.round() as isize, y.round() as isize);
            if (0..SIDE as isize).contains(&i) && (0..SIDE as isize).contains(&j) {
                bins[j as usize * SIDE + i as usize].push(value);
            }
        }
        let mut noise = Vec::with_capacity(SIDE * SIDE);
        for (dest, bin) in grid.cells.iter_mut().flatten().zip(&bins) {
            if bin.len() < w * h / (SIDE * SIDE * 2) {
                return None;
            }
            let (sky, spread) = location_scatter(bin)?;
            *dest = sky;
            noise.push(spread / (bin.len() as f64).sqrt());
        }
        let zero = median(grid.cells.as_flattened())?;
        // Per-visit allowance for a small change in flat response or
        // sampling noise. Unlike a temporal MAD this need not vanish when
        // several consecutive exposures have almost identical skies.
        grid.floor = (0.01 * zero.abs()).max(8. * median(&noise)?);
        for cell in grid.cells.iter_mut().flatten() {
            *cell -= zero;
        }
        Some(grid)
    }

    // Bilinear interpolation within the shared sky only. Unobserved edges
    // cannot vote for a brightening or deficit.
    fn at(&self, x: f64, y: f64) -> Option<f64> {
        let inside = |p: f64| (0.0..=(SIDE - 1) as f64).contains(&p);
        if !inside(x) || !inside(y) {
            return None;
        }
        let i = (x as usize).min(SIDE - 2);
        let j = (y as usize).min(SIDE - 2);
        let dx = x - i as f64;
        let dy = y - j as f64;
        let row = |r: usize| self.cells[r][i] * (1. - dx) + self.cells[r][i + 1] * dx;
        Some(row(j) * (1. - dy) + row(j + 1) * dy)
    }
}

pub(super) fn compare_sky(
    group: &[usize],
    lights: &[LightMeasurement],
    reasons: &mut [Option<&'static str>],
) {
    let grids: Vec<_> = group
        .iter()
        .filter_map(|&id| {
            let m = &lights[id];
            let grid = m.calibrated_grid.as_ref()?;
            (m.metrics.stars >= 8.
                && m.channel.is_some()
                && grid.floor.is_finite()
                && grid.floor >= 0.)
                .then_some((id, grid, grid.wcs()))
        })
        .collect();
    if grids.len() < MIN_VISITS {
        return;
    }
    let mut votes = vec![[[0_i8; SIDE]; SIDE]; grids.len()];
    let mut matched = Vec::with_capacity(grids.len());
    let mut values = Vec::with_capacity(grids.len());
    let interior = 1..SIDE - 1;
    for (y, x) in interior
        .clone()
        .flat_map(|y| interior.clone().map(move |x| (y, x)))
    {
        // All visits use the same sky positions, even across a pier flip.
        let (ra, dec) = grids[0].2.pixel_to_world(x as f64, y as f64);
        matched.clear();
        values.clear();
        for (k, (_, grid, wcs)) in grids.iter().enumerate() {
            if let Some((u, v)) = wcs.world_to_pixel(ra, dec)
                && let Some(sky) = grid.at(u, v)
                && sky.is_finite()
            {
                matched.push(k);
                values.push(sky);
            }
        }
        if values.len() < MIN_VISITS {
            continue;
        }
        let Some((sky, mad)) = location_scatter(&values) else {
            continue;
        };
        for (&k, &value) in matched.iter().zip(&values) {
            let diff = value - sky;
            // Reserve an allowance for both the exposure and the reference.
            // A coherent shift below 2% of this sky level is too small to
            // distinguish reliably from changing illumination of the flat.
            if diff.abs() > (4.5 * mad).max(2. * grids[k].1.floor) {
                votes[k][y][x] = if diff > 0. { 1 } else { -1 };
            }
        }
    }
    for ((id, _, _), mask) in grids.into_iter().zip(votes) {
        // A coherent 2x2 patch is large enough to exclude single-cell hits
        // and narrow residuals along stars or filaments.
        for y in 1..SIDE - 2 {
            for x in 1..SIDE - 2 {
                let v = mask[y][x];
                if v != 0 && mask[y + 1][x] == v && mask[y][x + 1] == v && mask[y + 1][x + 1] == v {
                    reasons[id] = Some(if v > 0 {
                        "Bright patch compared with other calibrated exposures of the same sky"
                    } else {
                        "Dark patch compared with other calibrated exposures of the same sky"
                    });
                }
            }
        }
    }
}
