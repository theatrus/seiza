//! Reference-guided correction. Use the flux in shared structure to
//! measure throughput, then the sky left in paired pixel differences to
//! measure additive light. A pedestal in either image is arbitrary.

use crate::{
    BackgroundConfig, BackgroundFit, BackgroundSample, CorrectionMode, Error, FitDiagnostics,
    FittedModel, ModelConfig, ReferenceDiagnostics, Result, SampleStatus, multiscale::cell_bounds,
    region_contains_with_padding,
};
use rayon::prelude::*;
use seiza_stats::{median_f64 as median, robust_sigma_f64};

mod photometry;
mod starlet;

pub(super) const REQUIRED_CELLS: usize = 16;
const MAX_SIDE: usize = 128;
const MIN_PITCH: usize = 12;
const B3: [f64; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];

/// The same pixel must be usable in both images, in every channel. In
/// particular, never subtract a full cell's median from half a cell's.
struct Pair<'a> {
    target: &'a [f32],
    reference: &'a [f32],
    channels: usize,
    mask: Option<&'a [bool]>,
    width: usize,
    height: usize,
}

#[derive(Clone, Copy)]
struct Grid {
    columns: usize,
    rows: usize,
}

impl Grid {
    fn new(width: usize, height: usize) -> Self {
        let count = |length: usize| {
            ((length as f64 * MAX_SIDE as f64 / width.max(height) as f64).round() as usize)
                .min(length / MIN_PITCH)
                .max(1)
        };
        Self {
            columns: count(width),
            rows: count(height),
        }
    }

    fn len(self) -> usize {
        self.columns * self.rows
    }

    /// Grid units relative to the middle, keeping fourth moments small.
    fn center(self, index: usize) -> [f64; 2] {
        let [u, v] = self.fraction(index);
        [
            (u - 0.5) * self.columns as f64,
            (v - 0.5) * self.rows as f64,
        ]
    }

    /// The same coordinates as the Catmull-Rom grid.
    fn fraction(self, index: usize) -> [f64; 2] {
        [
            ((index % self.columns) as f64 + 0.5) / self.columns as f64,
            ((index / self.columns) as f64 + 0.5) / self.rows as f64,
        ]
    }

    fn check_coverage(self, valid: impl Fn(usize) -> bool) -> Result<usize> {
        let mut usable = 0;
        let mut left = self.columns;
        let mut right = 0;
        let mut top = self.rows;
        let mut bottom = 0;
        let mut quadrants = [false; 4];
        for i in (0..self.len()).filter(|&i| valid(i)) {
            let (x, y) = (i % self.columns, i / self.columns);
            usable += 1;
            quadrants[usize::from(x >= self.columns / 2) + 2 * usize::from(y >= self.rows / 2)] =
                true;
            left = left.min(x);
            right = right.max(x + 1);
            top = top.min(y);
            bottom = bottom.max(y + 1);
        }
        // A reference confined to one side cannot constrain the gradient
        // on the other side, even when half of the cells are excellent.
        if usable < REQUIRED_CELLS.max(self.len().div_ceil(4))
            || !quadrants.into_iter().all(|covered| covered)
            || left.max(self.columns - right) * 4 > self.columns
            || top.max(self.rows - bottom) * 4 > self.rows
        {
            return Err(Error::ReferenceCoverage {
                usable,
                total: self.len(),
            });
        }
        Ok(usable)
    }
}

struct Window {
    x: std::ops::Range<usize>,
    y: std::ops::Range<usize>,
}

impl Pair<'_> {
    fn windows(&self, grid: Grid, config: &BackgroundConfig) -> Vec<Option<Window>> {
        let bounds = |extent, count| {
            let border = (extent as f64 * config.border_fraction).round() as usize;
            cell_bounds(extent, count)
                .into_iter()
                .map(|edge| edge.clamp(border, extent - border))
                .collect::<Vec<_>>()
        };
        let x = bounds(self.width, grid.columns);
        let y = bounds(self.height, grid.rows);
        let padding = 0.5 * (1.0 / grid.columns as f64).hypot(1.0 / grid.rows as f64);
        (0..grid.len())
            .map(|i| {
                let (col, row) = (i % grid.columns, i / grid.columns);
                let protected = config
                    .protected_regions
                    .iter()
                    .any(|region| region_contains_with_padding(region, grid.fraction(i), padding));
                (!protected && x[col] < x[col + 1] && y[row] < y[row + 1]).then(|| Window {
                    x: x[col]..x[col + 1],
                    y: y[row]..y[row + 1],
                })
            })
            .collect()
    }

    fn pixels(
        &self,
        window: &Window,
        stride: usize,
        mut visit: impl FnMut(usize, usize, &[f32], &[f32]),
    ) -> usize {
        let mut count = 0;
        for y in window.y.clone().step_by(stride) {
            for x in window.x.clone().step_by(stride) {
                let index = y * self.width + x;
                if self.mask.is_some_and(|mask| mask[index]) {
                    continue;
                }
                let start = index * self.channels;
                let target = &self.target[start..][..self.channels];
                let reference = &self.reference[start..][..self.channels];
                if target.iter().chain(reference).all(|v| v.is_finite()) {
                    visit(x, y, target, reference);
                    count += 1;
                }
            }
        }
        count
    }
}

/// Location in pixels and clipped paired residuals, in target units.
struct Cell {
    x: f64,
    y: f64,
    values: Vec<f64>,
    // Typical reference level, on the target's brightness scale.
    reference: Vec<f64>,
    scatter: Vec<f64>,
    count: usize,
}

/// Clip after subtraction. This removes a star with a different PSF or
/// a bad pixel without clipping the diffuse sky the two images share.
fn differences(pair: &Pair<'_>, windows: &[Option<Window>], scales: &[f64]) -> Vec<Option<Cell>> {
    windows
        .par_iter()
        .map_init(
            || {
                (
                    vec![Vec::new(); pair.channels],
                    vec![Vec::new(); pair.channels],
                )
            },
            |(values, sky), window| {
                let window = window.as_ref()?;
                let area = window.x.len() * window.y.len();
                let stride = ((area as f64 / 4096.0).sqrt().ceil() as usize).max(1);
                let read = window.x.len().div_ceil(stride) * window.y.len().div_ceil(stride);
                let (mut sx, mut sy) = (0.0, 0.0);
                for (difference, reference) in values.iter_mut().zip(sky.iter_mut()) {
                    difference.clear();
                    reference.clear();
                }
                let count = pair.pixels(window, stride, |x, y, target, reference| {
                    sx += x as f64;
                    sy += y as f64;
                    for ch in 0..pair.channels {
                        sky[ch].push(reference[ch]);
                        values[ch]
                            .push(f64::from(target[ch]) - scales[ch] * f64::from(reference[ch]));
                    }
                });
                if count < read.div_ceil(2).max(9) {
                    return None;
                }
                let reference = sky
                    .iter_mut()
                    .zip(scales)
                    .map(|(samples, scale)| {
                        f64::from(seiza_stats::median_in_place(samples).unwrap()) * scale
                    })
                    .collect();
                let mut levels = Vec::with_capacity(pair.channels);
                let mut scatter = Vec::with_capacity(pair.channels);
                for channel in values {
                    let center = median(channel)?;
                    let sigma = robust_sigma_f64(channel, center)?;
                    channel.retain(|v| (v - center).abs() <= 2.5 * sigma);
                    if channel.is_empty() {
                        return None;
                    }
                    levels.push(channel.iter().sum::<f64>() / channel.len() as f64);
                    scatter.push(sigma);
                }
                Some(Cell {
                    x: sx / count as f64,
                    y: sy / count as f64,
                    values: levels,
                    reference,
                    scatter,
                    count,
                })
            },
        )
        .collect()
}

pub(super) fn fit(
    target: &[f32],
    reference: &[f32],
    width: usize,
    height: usize,
    channels: usize,
    mask: Option<&[bool]>,
    config: &BackgroundConfig,
) -> Result<BackgroundFit> {
    let pair = Pair {
        target,
        reference,
        width,
        height,
        channels,
        mask,
    };
    let grid = Grid::new(width, height);
    if grid.columns < 4 || grid.rows < 4 {
        return Err(Error::InvalidImage(format!(
            "a reference fit needs at least 4 cells on each side ({} pixels per cell, up to {MAX_SIDE} cells along the longest side)",
            MIN_PITCH
        )));
    }
    let windows = pair.windows(grid, config);
    let calibration = match &config.model {
        ModelConfig::Wavelet {
            reference_scale: Some(scales),
            ..
        } => {
            if scales.len() != channels {
                return Err(Error::InvalidConfig(format!(
                    "reference scale has {} multipliers, expected {channels}",
                    scales.len()
                )));
            }
            photometry::Match::supplied(scales)
        }
        _ => photometry::measure(
            &pair,
            &windows,
            grid,
            matches!(config.model, ModelConfig::Illumination),
        )?,
    };
    let (mode, model, reference, levels, samples, usable) = match config.model {
        ModelConfig::Wavelet {
            scale, smoothness, ..
        } => {
            let cells = differences(&pair, &windows, &calibration.scales);
            let usable = grid.check_coverage(|i| cells[i].is_some())?;
            let mut samples: Vec<BackgroundSample> = cells
                .iter()
                .flatten()
                .map(|cell| BackgroundSample {
                    x: cell.x.round() as usize,
                    y: cell.y.round() as usize,
                    values: cell.values.iter().map(|&v| v as f32).collect(),
                    dispersion: (cell.scatter.iter().sum::<f64>() / channels as f64) as f32,
                    weight: 1.0,
                    status: SampleStatus::Accepted,
                })
                .collect();

            let surface = starlet::fit(
                &pair,
                grid,
                &cells,
                &mut samples,
                scale,
                smoothness,
                config.border_fraction,
            )?;
            let model = FittedModel::Grid {
                columns: grid.columns,
                rows: grid.rows,
                values: surface.values,
            };
            (
                CorrectionMode::Subtract,
                model,
                surface.pedestals,
                surface.levels,
                samples,
                usable,
            )
        }
        ModelConfig::Illumination => {
            let model = FittedModel::Polynomial {
                degree: 2,
                coefficients: calibration.coefficients,
            };
            (
                CorrectionMode::Divide,
                model,
                calibration.scales.clone(),
                0,
                calibration.samples,
                calibration.usable,
            )
        }
        _ => unreachable!("validated reference model"),
    };
    if samples.iter().any(|sample| {
        !sample.dispersion.is_finite() || sample.values.iter().any(|v| !v.is_finite())
    }) {
        return Err(Error::InvalidFit(
            "reference measurements exceed the float range".into(),
        ));
    }
    let accepted = samples
        .iter()
        .filter(|s| s.status == SampleStatus::Accepted)
        .count();
    let candidates = samples.len();
    let rejected_noise = samples
        .iter()
        .filter(|s| s.status == SampleStatus::RejectedNoise)
        .count();
    let fit = BackgroundFit {
        width,
        height,
        channels,
        model,
        reference,
        samples,
        diagnostics: FitDiagnostics {
            candidate_samples: candidates,
            accepted_samples: accepted,
            rejected_noise,
            rejected_residual: candidates - accepted - rejected_noise,
            rejection_iterations: if mode == CorrectionMode::Divide {
                4
            } else {
                usize::from(accepted < candidates)
            },
            sample_radius: (width / grid.columns).min(height / grid.rows) / 2,
            protected_regions: config.protected_regions.len(),
            model_selection: None,
            reference_scale: Some(calibration.scales),
            matching: Some(ReferenceDiagnostics {
                mode,
                coverage: usable as f64 / grid.len() as f64,
                matches: calibration.matches,
                correlation: calibration.correlation,
                diffuse: calibration.diffuse,
                levels,
            }),
        },
    };
    fit.validate()?;
    Ok(fit)
}
