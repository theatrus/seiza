//! Exposure and residual illumination from matching spatial contrasts.
//! Compare cell *means* here, so the star's integrated flux survives a
//! change in seeing. The background estimator clips stars separately.

use super::{B3, Grid, Pair, Window};
use crate::{
    BackgroundSample, Error, RawSample, Result, SampleStatus, evaluate_coefficients,
    fit_polynomial_channel, normalized_coordinate, solve_linear_system,
};
use rayon::prelude::*;
use seiza_stats::{median_f64 as median, robust_sigma_f64};

pub(super) struct Match {
    pub scales: Vec<f64>,
    pub matches: Vec<usize>,
    pub correlation: Option<Vec<f64>>,
    pub coefficients: Vec<Vec<f64>>,
    pub diffuse: Vec<bool>,
    pub usable: usize,
    pub samples: Vec<BackgroundSample>,
}

impl Match {
    pub fn supplied(scales: &[f64]) -> Self {
        Self {
            scales: scales.to_vec(),
            matches: vec![0; scales.len()],
            correlation: None,
            coefficients: Vec::new(),
            diffuse: vec![false; scales.len()],
            usable: 0,
            samples: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Flux {
    target: f64,
    reference: f64,
    variance: f64,
    basis: [f64; 6],
}

impl Flux {
    fn add(&mut self, target: f64, reference: f64, [x, y]: [f64; 2]) {
        self.target += target;
        self.reference += reference;
        for (sum, v) in self.basis.iter_mut().zip([1.0, x, y, x * x, x * y, y * y]) {
            *sum += v;
        }
    }

    fn mean(mut self, variance: f64) -> Self {
        let n = self.basis[0];
        self.target /= n;
        self.reference /= n;
        self.variance = variance / n;
        self.basis.iter_mut().for_each(|v| *v /= n);
        self
    }

    fn accumulate(&mut self, value: Self, weight: f64) {
        self.target += weight * value.target;
        self.reference += weight * value.reference;
        self.variance += weight * weight * value.variance;
    }
}

struct Measurement {
    flux: Flux,
    diffuse: Option<Flux>,
}

#[derive(Default)]
struct Aperture {
    target: Vec<f64>,
    reference: Vec<f64>,
    positions: Vec<[f64; 2]>,
    differences: Vec<f64>,
}

impl Aperture {
    fn clear(&mut self) {
        self.target.clear();
        self.reference.clear();
        self.positions.clear();
        self.differences.clear();
    }

    // At survey resolutions stellar colour terms can differ substantially
    // from those of the diffuse sky. Exclude the union of both images'
    // outliers so the two clipped means still refer to identical pixels.
    fn diffuse(&self, variance: f64) -> Option<Flux> {
        let bounds = |samples: &[f64]| {
            let center = median(samples)?;
            let span = 3.0 * robust_sigma_f64(samples, center)?;
            Some(center - span..=center + span)
        };
        let a = bounds(&self.target)?;
        let b = bounds(&self.reference)?;
        let mut sum = Flux::default();
        for ((t, r), pos) in self.target.iter().zip(&self.reference).zip(&self.positions) {
            if a.contains(t) && b.contains(r) {
                sum.add(*t, *r, *pos);
            }
        }
        (sum.basis[0] >= self.target.len().div_ceil(2) as f64).then(|| sum.mean(variance))
    }
}

fn fluxes(
    pair: &Pair<'_>,
    windows: &[Option<Window>],
    diffuse: bool,
) -> Vec<Option<Vec<Measurement>>> {
    windows
        .par_iter()
        .map_init(
            || {
                (0..pair.channels)
                    .map(|_| Aperture::default())
                    .collect::<Vec<_>>()
            },
            |apertures, window| {
                let window = window.as_ref()?;
                let mut sums = vec![Flux::default(); pair.channels];
                let stride = (window.x.len().max(window.y.len())).div_ceil(64);
                for aperture in apertures.iter_mut() {
                    aperture.clear();
                }
                let mut last: Option<(usize, usize)> = None;
                let count = pair.pixels(window, 1, |x, y, target, reference| {
                    let sample = diffuse && x.is_multiple_of(stride) && y.is_multiple_of(stride);
                    let pos = [
                        normalized_coordinate(x, pair.width),
                        normalized_coordinate(y, pair.height),
                    ];
                    for ch in 0..pair.channels {
                        let t = f64::from(target[ch]);
                        let r = f64::from(reference[ch]);
                        sums[ch].add(t, r, pos);
                        let aperture = &mut apertures[ch];
                        if sample {
                            aperture.positions.push(pos);
                            aperture.target.push(t);
                            aperture.reference.push(r);
                        }
                        // Adjacent differences give a noise estimate even on a slope.
                        if let Some((px, py)) = last
                            && py == y
                            && aperture.differences.len() < 1024
                        {
                            let previous =
                                pair.reference[(y * pair.width + px) * pair.channels + ch];
                            aperture.differences.push(r - f64::from(previous));
                        }
                    }
                    last = Some((x, y));
                });
                if count < (window.x.len() * window.y.len()).div_ceil(2).max(9) {
                    return None;
                }
                sums.into_iter()
                    .zip(apertures)
                    .map(|(flux, aperture)| {
                        let diffs = &aperture.differences;
                        let noise = robust_sigma_f64(diffs, median(diffs)?)?;
                        let variance = noise * noise / 2.0;
                        Some(Measurement {
                            flux: flux.mean(variance),
                            diffuse: aperture.diffuse(variance),
                        })
                    })
                    .collect()
            },
        )
        .collect()
}

/// Remove each frame's own quadratic before comparing structure. Even
/// pure planes can correlate in a fourth difference when the cells have
/// different pixel counts. Use the mean of each basis term over exactly
/// the pixels that were measured, including holes and clipped stars.
fn detrend(fluxes: &mut [Option<Flux>]) -> Result<(f64, f64)> {
    let mut normal = vec![vec![0.0; 6]; 6];
    let mut target = vec![0.0; 6];
    let mut reference = vec![0.0; 6];
    let (mut t2, mut r2) = (0.0, 0.0);
    for flux in fluxes.iter().flatten() {
        t2 += flux.target.powi(2);
        r2 += flux.reference.powi(2);
        for (i, u) in flux.basis.iter().enumerate() {
            target[i] += u * flux.target;
            reference[i] += u * flux.reference;
            for (j, v) in flux.basis.iter().enumerate() {
                normal[i][j] += u * v;
            }
        }
    }
    let floor = |sum: f64| 16.0 * f64::from(f32::EPSILON) * (sum / normal[0][0]).sqrt();
    let thresholds = (floor(t2), floor(r2));
    let t = solve_linear_system(normal.clone(), target)?;
    let r = solve_linear_system(normal, reference)?;
    for flux in fluxes.iter_mut().flatten() {
        for (i, u) in flux.basis.iter().enumerate() {
            flux.target -= t[i] * u;
            flux.reference -= r[i] * u;
        }
    }
    Ok(thresholds)
}

/// Integrate over a smooth aperture before differencing. A seeing change
/// moves flux across the hard boundary of a small cell. Means from wider,
/// overlapping apertures are much less sensitive to that displacement.
fn integrate(grid: Grid, fluxes: &mut Vec<Option<Flux>>, kernel: &[f64]) {
    let mut scratch = vec![None; grid.len()];
    for (stride, extent) in [(1, grid.columns), (grid.columns, grid.rows)] {
        let radius = kernel.len() / 2;
        for (i, out) in scratch.iter_mut().enumerate() {
            let pos = i / stride % extent;
            *out = if pos >= radius && pos + radius < extent {
                kernel
                    .iter()
                    .enumerate()
                    .try_fold(Flux::default(), |mut sum, (j, &weight)| {
                        sum.accumulate(fluxes[i - radius * stride + j * stride]?, weight);
                        Some(sum)
                    })
            } else {
                None
            };
        }
        std::mem::swap(&mut scratch, fluxes);
    }
}

/// The aperture and stencil used to measure the shared signal.
#[derive(Clone, Copy, PartialEq)]
enum Sampling {
    Integrated,
    Wide,
    Diffuse,
    Illumination,
    Fine,
}

struct Contrast {
    index: usize,
    x: usize,
    y: usize,
    target: f64,
    reference: f64,
}

/// Fourth differences cancel a cubic or gentler gradient, including a
/// tilt and a radial falloff. Only use complete symmetric stencils. A
/// missing row or column need not preclude measuring the other axis.
fn contrasts(
    measurements: &[Option<Vec<Measurement>>],
    grid: Grid,
    pair: &Pair<'_>,
    channel: usize,
    sampling: Sampling,
) -> Vec<Contrast> {
    let mut fluxes: Vec<_> = measurements
        .iter()
        .map(|cell| {
            let m = &cell.as_ref()?[channel];
            if sampling == Sampling::Diffuse {
                m.diffuse
            } else {
                Some(m.flux)
            }
        })
        .collect();
    let Ok((t_floor, r_floor)) = detrend(&mut fluxes) else {
        return Vec::new();
    };
    let shortest = grid.columns.min(grid.rows);
    let pitch = pair.width / grid.columns;
    let spacing = if sampling == Sampling::Fine {
        1
    } else if sampling == Sampling::Illumination {
        // Always use a different aperture from Fine. With fewer than
        // 14 cells a square field cannot supply 32 contrasts at spacing
        // two after the two-cell margins of the smoothing kernel.
        integrate(grid, &mut fluxes, &B3);
        if shortest >= 14 { 2 } else { 1 }
    } else if sampling == Sampling::Wide {
        // B3 at spacings one and two, convolved first so that each
        // independent measurement enters the variance only once.
        let wide = [1., 4., 10., 20., 31., 40., 44., 40., 31., 20., 10., 4., 1.].map(|v| v / 256.);
        integrate(grid, &mut fluxes, &wide);
        6
    } else if shortest >= 30 && pitch < 32 {
        // Two B3 passes at unit spacing, convolved first for variance propagation.
        let broad = [1., 8., 28., 56., 70., 56., 28., 8., 1.].map(|v| v / 256.);
        integrate(grid, &mut fluxes, &broad);
        4
    } else if shortest >= 18 {
        integrate(grid, &mut fluxes, &B3);
        3
    } else {
        (shortest / 7).max(1)
    };
    let mut output = Vec::new();
    for i in 0..grid.len() {
        let Some(center) = fluxes[i] else { continue };
        // A horizontal band of stray light can dominate the vertical
        // difference of the target even when that direction contains no
        // sky signal. Select one significant direction by the reference
        // alone. The target cannot influence which comparison is made.
        let mut best = Flux::default();
        for (pos, length, step) in [
            (i % grid.columns, grid.columns, spacing),
            (i / grid.columns, grid.rows, grid.columns * spacing),
        ] {
            if pos < 2 * spacing || pos + 2 * spacing >= length {
                continue;
            }
            let neighbours = [i - 2 * step, i - step, i + step, i + 2 * step].map(|j| fluxes[j]);
            let [Some(a), Some(b), Some(c), Some(d)] = neighbours else {
                continue;
            };
            let mut contrast = Flux::default();
            for (value, weight) in [(a, 1.0), (b, -4.0), (center, 6.0), (c, -4.0), (d, 1.0)] {
                contrast.accumulate(value, weight);
            }
            if contrast.reference.abs() > best.reference.abs()
                && contrast.reference.abs() > 3.5 * contrast.variance.sqrt()
            {
                best = contrast;
            }
        }
        if best.reference.abs() <= 6.0 * r_floor {
            continue;
        }
        let [x, y] = grid.fraction(i);
        output.push(Contrast {
            index: i,
            x: (x * (pair.width - 1) as f64).round() as usize,
            y: (y * (pair.height - 1) as f64).round() as usize,
            target: if best.target.abs() <= 6.0 * t_floor {
                0.0
            } else {
                best.target
            },
            reference: best.reference,
        });
    }
    output
}

fn limit(data: &[Contrast], select: impl Fn(&Contrast) -> f64) -> f64 {
    let mut values: Vec<f64> = data.iter().map(|p| select(p).abs()).collect();
    let index = values.len() * 3 / 4;
    *values.select_nth_unstable_by(index, f64::total_cmp).1
}

/// Check alignment *before* choosing inliers. Checking the correlation
/// after throwing away disagreements can make unrelated images pass.
/// Limit leverage so one bright star cannot establish a match.
fn correlation(data: &[Contrast], reference_limit: f64) -> f64 {
    let target_limit = limit(data, |p| p.target);
    let (mut rr, mut tt, mut rt) = (0.0, 0.0, 0.0);
    for p in data {
        let r = p.reference.clamp(-reference_limit, reference_limit);
        let t = p.target.clamp(-target_limit, target_limit);
        rr += r * r;
        tt += t * t;
        rt += r * t;
    }
    if rr * tt <= 0.0 {
        return 0.0;
    }
    (rt / (rr * tt).sqrt()).clamp(-1.0, 1.0)
}

struct Channel {
    scale: f64,
    coefficients: Vec<f64>,
    matches: usize,
    correlation: f64,
    samples: Vec<RawSample>,
}

fn fit_contrasts(
    data: &[Contrast],
    pair: &Pair<'_>,
    channel: usize,
    illumination: bool,
) -> Result<Channel> {
    let mismatch = |matches, correlation| Error::ReferenceMismatch {
        channel,
        matches,
        correlation,
    };
    let required = if illumination { 32 } else { 12 };
    if data.len() < required {
        return Err(mismatch(data.len(), 0.0));
    }
    let cap = limit(data, |p| p.reference);
    let correlation = correlation(data, cap);
    if correlation < 0.65 {
        return Err(mismatch(data.len(), correlation));
    }
    let degree = if illumination { 2 } else { 0 };
    let mut samples: Vec<RawSample> = data
        .iter()
        .map(|p| RawSample {
            x: p.x,
            y: p.y,
            values: vec![p.target / p.reference],
            dispersion: 0.0,
            weight: (p.reference / cap).clamp(-1.0, 1.0).powi(2),
            status: SampleStatus::Accepted,
        })
        .collect();
    let ratios: Vec<f64> = samples.iter().map(|s| s.values[0]).collect();
    let initial = median(&ratios).unwrap();
    if initial <= 0.0 {
        return Err(mismatch(data.len(), correlation));
    }
    let mut coefficients = vec![initial; 1];
    let (width, height) = (pair.width, pair.height);
    let evaluate = |coefficients: &[f64], x, y| {
        let degree = if coefficients.len() == 1 { 0 } else { degree };
        evaluate_coefficients(
            coefficients,
            degree,
            normalized_coordinate(x, width),
            normalized_coordinate(y, height),
        )
    };
    let mut matches = 0;
    for _ in 0..4 {
        let errors: Vec<f64> = samples
            .iter()
            .map(|s| s.values[0] - evaluate(&coefficients, s.x, s.y))
            .collect();
        let center = median(&errors).unwrap();
        let clip = (4.0 * robust_sigma_f64(&errors, center).unwrap()).max(initial * 0.01);
        matches = 0;
        let mut quadrants = [0; 4];
        for (s, error) in samples.iter_mut().zip(errors) {
            s.status = if s.values[0] > 0.0 && (error - center).abs() <= clip {
                matches += 1;
                quadrants[usize::from(s.x >= width / 2) + 2 * usize::from(s.y >= height / 2)] += 1;
                SampleStatus::Accepted
            } else {
                SampleStatus::RejectedResidual
            };
        }
        if matches < required
            || matches * 2 < data.len()
            || (illumination && quadrants.iter().any(|&count| count < 3))
        {
            return Err(mismatch(matches, correlation));
        }
        coefficients = fit_polynomial_channel(&samples, width, height, 0, degree, 0.0)?;
    }
    // Anchor the response to the median over the whole frame. A cluster
    // of bright stars in one corner must not set the image's exposure.
    let scale = if illumination {
        let mut response = Vec::new();
        for y in 0..=32 {
            for x in 0..=32 {
                let gain = evaluate_coefficients(
                    &coefficients,
                    2,
                    x as f64 / 16.0 - 1.0,
                    y as f64 / 16.0 - 1.0,
                );
                if !(0.25..=4.0).contains(&(gain / initial)) {
                    return Err(mismatch(matches, correlation));
                }
                response.push(gain);
            }
        }
        median(&response).unwrap()
    } else {
        coefficients[0]
    };
    Ok(Channel {
        scale,
        coefficients,
        matches,
        correlation,
        samples,
    })
}

// The scalar ratio can change with seeing. The *shape* of a response
// must be consistent between the small and large apertures. A mixture
// of different line and continuum throughputs is a common counterexample.
fn check_response(response: &Channel, fine: &Channel, channel: usize) -> Result<()> {
    let mut error = 0.0;
    for y in 0..=32 {
        for x in 0..=32 {
            let value = |c: &Channel| {
                evaluate_coefficients(
                    &c.coefficients,
                    2,
                    x as f64 / 16.0 - 1.0,
                    y as f64 / 16.0 - 1.0,
                ) / c.scale
            };
            error += (value(response) - value(fine)).powi(2);
        }
    }
    let rms = (error / (33.0 * 33.0)).sqrt();
    if rms > 0.03 {
        return Err(Error::InconsistentIllumination { channel, rms });
    }
    Ok(())
}

pub(super) fn measure(
    pair: &Pair<'_>,
    windows: &[Option<Window>],
    grid: Grid,
    illumination: bool,
) -> Result<Match> {
    // Only larger cells can exclude stellar wings without biasing the sky.
    let use_diffuse = !illumination && pair.width / grid.columns >= 32;
    let measurements = fluxes(pair, windows, use_diffuse);
    let usable = grid.check_coverage(|i| measurements[i].is_some())?;
    let sampling = if illumination {
        Sampling::Illumination
    } else if !use_diffuse && grid.columns.min(grid.rows) >= 48 {
        Sampling::Wide
    } else {
        Sampling::Integrated
    };
    let mut data: Vec<_> = (0..pair.channels)
        .map(|ch| {
            let points = contrasts(&measurements, grid, pair, ch, sampling);
            if sampling == Sampling::Wide && points.len() < 32 {
                // Small gaps can break all of the wider stencils. Narrow
                // the aperture only on insufficient support, before
                // testing for agreement between the images.
                contrasts(&measurements, grid, pair, ch, Sampling::Integrated)
            } else {
                points
            }
        })
        .collect();
    if illumination && pair.channels > 1 {
        // Keep common locations for the multi-channel response overlay.
        let mut counts = vec![0; grid.len()];
        for p in data.iter().flatten() {
            counts[p.index] += 1;
        }
        for list in &mut data {
            list.retain(|p| counts[p.index] == pair.channels);
        }
    }
    let mut diffuse = vec![false; pair.channels];
    let channels: Vec<Channel> = data
        .iter()
        .enumerate()
        .map(|(ch, data)| {
            if use_diffuse {
                let sky = contrasts(&measurements, grid, pair, ch, Sampling::Diffuse);
                if let Ok(measured) = fit_contrasts(&sky, pair, ch, false)
                    && measured.correlation >= 0.93
                    && measured.matches >= 32
                {
                    diffuse[ch] = true;
                    return Ok(measured);
                }
            }
            let result = fit_contrasts(data, pair, ch, illumination)?;
            if illumination {
                let fine = contrasts(&measurements, grid, pair, ch, Sampling::Fine);
                let check = fit_contrasts(&fine, pair, ch, true)?;
                check_response(&result, &check, ch)?;
            }
            Ok(result)
        })
        .collect::<Result<_>>()?;
    let mut samples = Vec::new();
    if illumination {
        for (i, location) in channels[0].samples.iter().enumerate() {
            let mut values = Vec::new();
            let mut weight = 1.0_f64;
            for channel in &channels {
                let sample = &channel.samples[i];
                values.push(sample.values[0] as f32);
                weight = if sample.status == SampleStatus::Accepted {
                    weight.min(sample.weight)
                } else {
                    0.0
                };
            }
            samples.push(BackgroundSample {
                x: location.x,
                y: location.y,
                values,
                dispersion: 0.0,
                weight: weight as f32,
                status: if weight > 0.0 {
                    SampleStatus::Accepted
                } else {
                    SampleStatus::RejectedResidual
                },
            });
        }
    }
    Ok(Match {
        scales: channels.iter().map(|ch| ch.scale).collect(),
        matches: channels.iter().map(|ch| ch.matches).collect(),
        correlation: Some(channels.iter().map(|ch| ch.correlation).collect()),
        coefficients: channels.into_iter().map(|ch| ch.coefficients).collect(),
        diffuse,
        usable,
        samples,
    })
}
