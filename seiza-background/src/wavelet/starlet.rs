//! Signed, undecimated B3-spline wavelets on the bounded grid of paired
//! measurements. A star detector's positive-only structure map would lose
//! the negative half of a gradient. The smoothing also has to know which
//! parts of the grid are missing.

use super::{B3, Cell, Grid, Pair};
use crate::{
    BackgroundSample, RawSample, Result, SampleStatus, evaluate_coefficients,
    fit_polynomial_channels,
};
use seiza_stats::{median_f64 as median, robust_sigma_f64};

// The three plane terms are also the first three terms of the quadratic.
const PLANE: usize = 3;
const QUADRATIC: usize = 6;

/// Distinct entries in the normal matrix and right hand side of a
/// weighted local quadratic. Filtering these 21 sums with the same à
/// trous kernel works through gaps, including a cropped border. Near an
/// edge a weighted average alone would flatten the slope, and a plane
/// extrapolated to a corner can miss the curvature of a glow.
#[derive(Default, Clone, Copy)]
struct Moments([f64; 21]);

impl Moments {
    fn sample(x: f64, y: f64, z: f64, weight: f64) -> Self {
        let (xx, xy, yy) = (x * x, x * y, y * y);
        #[rustfmt::skip]
        let sums = [
            1.0, x, y, xx, xy, yy,
            xx * x, xx * y, xy * y, yy * y,
            xx * xx, xx * xy, xx * yy, xy * yy, yy * yy,
            z, x * z, y * z, xx * z, xy * z, yy * z,
        ];
        Self(sums.map(|v| v * weight))
    }

    /// Predict at a grid node and return inverse leverage as a measure
    /// of support. The penalty is on curvature alone. A bend over two
    /// cells costs as much as a residual of the same height, so the
    /// finest scales approach a plane. At wider scales it costs little.
    fn at<const TERMS: usize>(self, [x, y]: [f64; 2]) -> Option<(f64, f64)> {
        #[rustfmt::skip]
        let [w, sx, sy, xx, xy, yy, xxx, xxy, xyy, yyy,
             xxxx, xxxy, xxyy, xyyy, yyyy, sz, xz, yz, xxz, xyz, yyz] = self.0;
        if w < 1.0e-6 {
            return None;
        }
        let penalty = w * 2.0_f64.powi(4);
        // Squared norm of the Hessian gives the mixed term half the
        // penalty of the pure quadratic terms, independent of rotation.
        #[rustfmt::skip]
        let mut rows = [
            [w,  sx,  sy,  xx,             xy,                   yy,             sz,  1.0],
            [sx, xx,  xy,  xxx,            xxy,                  xyy,            xz,  x],
            [sy, xy,  yy,  xxy,            xyy,                  yyy,            yz,  y],
            [xx, xxx, xxy, xxxx + penalty, xxxy,                 xxyy,           xxz, x * x],
            [xy, xxy, xyy, xxxy,           xxyy + 0.5 * penalty, xyyy,           xyz, x * y],
            [yy, xyy, yyy, xxyy,           xyyy,                 yyyy + penalty, yyz, y * y],
        ];
        // For normal matrix A, data b and prediction basis p, we only
        // need p' A^-1 b and p' A^-1 p. Apply symmetric elimination to
        // both right hand sides and accumulate the two products directly.
        let (mut value, mut leverage) = (0.0, 0.0);
        for i in 0..TERMS {
            let pivot = rows[i];
            if pivot[i] <= w * 1.0e-9 {
                return None;
            }
            value += pivot[6] * pivot[7] / pivot[i];
            leverage += pivot[7].powi(2) / pivot[i];
            for row in &mut rows[i + 1..TERMS] {
                let factor = row[i] / pivot[i];
                for j in i + 1..8 {
                    row[j] -= factor * pivot[j];
                }
            }
        }
        Some((value, leverage.recip()))
    }
}

/// The two separable passes operate on the previous smooth plane, with
/// the tap spacing doubling each time. Off-image samples have zero weight.
fn smooth(grid: Grid, input: &mut [Moments], scratch: &mut [Moments], step: usize) {
    let pass = |source: &[Moments], dest: &mut [Moments], stride: usize, extent: usize| {
        for (i, out) in dest.iter_mut().enumerate() {
            let pos = i / stride % extent;
            let mut sum = [0.0; 21];
            for (tap, weight) in B3.iter().enumerate() {
                let Some(p) = (pos + tap * step).checked_sub(2 * step) else {
                    continue;
                };
                if p < extent {
                    let pixel = &source[i - pos * stride + p * stride];
                    for (acc, value) in sum.iter_mut().zip(pixel.0) {
                        *acc += value * weight;
                    }
                }
            }
            *out = Moments(sum);
        }
    };
    pass(input, scratch, 1, grid.columns);
    pass(scratch, input, grid.columns, grid.rows);
}

pub(super) struct Surface {
    pub values: Vec<Vec<f64>>,
    pub pedestals: Vec<f64>,
    pub levels: usize,
}

/// A steep but smooth gradient can give a whole patch of cells high
/// scatter. Compare to nearby cells as well as the field-wide estimate.
fn nearby(grid: Grid, i: usize, read: impl Fn(usize) -> Option<f64>) -> Option<f64> {
    let (x, y) = (i % grid.columns, i / grid.columns);
    let mut values = [0.0; 24];
    let mut n = 0;
    for row in y.saturating_sub(2)..=(y + 2).min(grid.rows - 1) {
        for col in x.saturating_sub(2)..=(x + 2).min(grid.columns - 1) {
            let j = row * grid.columns + col;
            if j != i
                && let Some(v) = read(j)
            {
                values[n] = v;
                n += 1;
            }
        }
    }
    if n < 3 { None } else { median(&values[..n]) }
}

/// A saturated or poorly resolved core can disagree over a *group* of
/// cells. Its neighbours then fail to flag it as an isolated outlier.
/// Seed an exclusion only where the reference has an extreme level AND
/// the paired measurements have unusually high scatter. Follow the wings
/// in either image, including where a clipped reference loses the peak.
/// A glow in the target alone cannot start an exclusion.
fn discrepant_sources(grid: Grid, cells: &[Option<Cell>], channels: usize) -> Vec<bool> {
    let mut rejected = vec![false; grid.len()];
    let location_scale = |measure: &dyn Fn(&Cell) -> f64| {
        let data: Vec<_> = cells.iter().flatten().map(measure).collect();
        let center = median(&data).unwrap();
        (center, robust_sigma_f64(&data, center).unwrap())
    };
    for ch in 0..channels {
        let (noise, spread) = location_scale(&|c| c.scatter[ch]);
        let noisy = (noise + 8.0 * spread).max(4.0 * noise);
        if !cells.iter().flatten().any(|c| c.scatter[ch] > noisy) {
            continue;
        }
        let reference = |c: &Cell| c.reference[ch];
        let target = |c: &Cell| c.reference[ch] + c.values[ch];
        let (sky, sky_sigma) = location_scale(&reference);
        // Require a patch of four cells. A single bright, defocused
        // star has its own detail and scatter tests below. Letting it
        // seed a flood could exclude a whole corner with a real glow.
        let peak = |i: usize| {
            cells[i].as_ref().is_some_and(|c| {
                c.scatter[ch] > noisy && (reference(c) - sky).abs() > 6.0 * sky_sigma
            })
        };
        let mut pending: Vec<usize> = (0..grid.len() - grid.columns)
            .filter(|&i| {
                !(i + 1).is_multiple_of(grid.columns)
                    && peak(i)
                    && peak(i + 1)
                    && peak(i + grid.columns)
                    && peak(i + grid.columns + 1)
            })
            .collect();
        if pending.is_empty() {
            continue;
        }
        let (level, level_sigma) = location_scale(&target);
        let mut visited = vec![false; grid.len()];
        while let Some(i) = pending.pop() {
            if std::mem::replace(&mut visited[i], true) {
                continue;
            }
            let Some(c) = &cells[i] else { continue };
            if (reference(c) - sky).abs() <= 3.0 * sky_sigma
                && (target(c) - level).abs() <= 6.0 * level_sigma
            {
                continue;
            }
            rejected[i] = true;
            let (x, y) = (i % grid.columns, i / grid.columns);
            for row in y.saturating_sub(1)..=(y + 1).min(grid.rows - 1) {
                for col in x.saturating_sub(1)..=(x + 1).min(grid.columns - 1) {
                    pending.push(row * grid.columns + col);
                }
            }
        }
    }
    rejected
}

/// Find isolated discrepant cells in the finest signed detail. Both the
/// field-wide and local tests must fail, so a curved corner glow survives.
fn reject(grid: Grid, cells: &[Option<Cell>], channels: usize, weights: &mut [f64]) -> Vec<bool> {
    let mut detail_weights = vec![1.0_f64; grid.len()];
    let mut rejected = discrepant_sources(grid, cells, channels);
    for (w, &skip) in weights.iter_mut().zip(&rejected) {
        if skip {
            *w = 0.0;
        }
    }
    let mut scratch = vec![Moments::default(); grid.len()];
    for ch in 0..channels {
        let mut moments: Vec<Moments> = cells
            .iter()
            .enumerate()
            .map(|(i, cell)| {
                let [x, y] = grid.center(i);
                cell.as_ref().map_or(Moments::default(), |cell| {
                    Moments::sample(x, y, cell.values[ch], weights[i])
                })
            })
            .collect();
        smooth(grid, &mut moments, &mut scratch, 1);
        let details: Vec<Option<f64>> = cells
            .iter()
            .enumerate()
            .map(|(i, cell)| {
                if weights[i] == 0.0 {
                    return None;
                }
                Some(cell.as_ref()?.values[ch] - moments[i].at::<PLANE>(grid.center(i))?.0)
            })
            .collect();
        let finite: Vec<f64> = details.iter().flatten().copied().collect();
        let center = median(&finite).unwrap_or_default();
        let sigma = robust_sigma_f64(&finite, center).unwrap_or_default();
        for (i, detail) in details.iter().enumerate() {
            let Some(detail) = detail else { continue };
            let error = (detail - center).abs();
            if error <= sigma {
                continue;
            }
            let Some(local) = nearby(grid, i, |j| Some((details[j]? - center).abs())) else {
                continue;
            };
            let limit = (2.5 * sigma).max(2.0 * local);
            if limit > 0.0 {
                let deviation = error / limit;
                detail_weights[i] = detail_weights[i].min(1.0 / (1.0 + deviation.powi(4)));
            }
            if error > 6.0 * sigma && error > 4.0 * local {
                rejected[i] = true;
            }
        }
    }
    for (weight, detail) in weights.iter_mut().zip(detail_weights) {
        *weight *= detail.max(0.05);
    }
    rejected
}

/// A broad stellar wing can occupy most of a cell after a change in
/// seeing. Its residuals have high scatter even when the clipped mean
/// looks plausible. Reduce such cells' influence on both the trend and
/// the wavelet transform, using the noisiest relative channel.
fn weights(grid: Grid, cells: &[Option<Cell>], channels: usize) -> Vec<f64> {
    let mut weights = vec![1.0_f64; cells.len()];
    for ch in 0..channels {
        let scatter: Vec<_> = cells.iter().flatten().map(|c| c.scatter[ch]).collect();
        let typical = median(&scatter).unwrap();
        let spread = robust_sigma_f64(&scatter, typical).unwrap();
        for (i, w) in weights.iter_mut().enumerate() {
            let Some(cell) = &cells[i] else {
                continue;
            };
            if cell.scatter[ch] <= typical {
                continue;
            }
            let local =
                nearby(grid, i, |j| Some(cells[j].as_ref()?.scatter[ch])).unwrap_or(typical);
            let level = typical.max(local);
            let limit = (2.0 * spread).max(level * 0.18);
            if limit > 0.0 {
                let excess = (cell.scatter[ch] - level).max(0.0);
                *w = w.min(1.0 / (1.0 + (excess / limit).powi(4)));
            }
        }
    }
    weights
}

pub(super) fn fit(
    pair: &Pair<'_>,
    grid: Grid,
    cells: &[Option<Cell>],
    samples: &mut [BackgroundSample],
    scale: f64,
    smoothness: f64,
    border_fraction: f64,
) -> Result<Surface> {
    let mut weights = weights(grid, cells, pair.channels);
    let rejected = reject(grid, cells, pair.channels, &mut weights);
    let accepted = |i: usize| cells[i].is_some() && !rejected[i] && weights[i] >= 0.001;
    grid.check_coverage(accepted)?;
    let mut kept = Vec::new();
    for ((i, cell), sample) in cells
        .iter()
        .enumerate()
        .filter_map(|(i, cell)| Some((i, cell.as_ref()?)))
        .zip(samples)
    {
        if !accepted(i) {
            sample.status = if rejected[i] {
                SampleStatus::RejectedResidual
            } else {
                SampleStatus::RejectedNoise
            };
            sample.weight = 0.0;
            continue;
        }
        sample.weight = weights[i] as f32;
        kept.push(RawSample {
            x: sample.x,
            y: sample.y,
            values: cell.values.clone(),
            dispersion: sample.dispersion as f64,
            weight: weights[i],
            status: SampleStatus::Accepted,
        });
    }
    // Remove the global curvature first. In a large hole where even the
    // coarsest band has no support, this trend is the entire correction.
    let trends = fit_polynomial_channels(&kept, pair.width, pair.height, pair.channels, 2, 0.0)?;
    let longest = grid.columns.max(grid.rows);
    let levels = longest.ilog2() as usize - 1;
    // On a complete, uniformly weighted grid the quadratic B3 smoother
    // at spacing d transmits half a sinusoid's amplitude at a wavelength
    // of about 3.8d cells (d >= 4). Interpolate neighbouring bands in
    // log wavelength. Never include the unfiltered cell measurements.
    let cutoff = (scale * longest as f64 / 3.8).log2().max(0.0);
    // At an excluded border, centre the kernel in the nearest sampled
    // row/column. Still predict at the actual node. Moving the centre
    // farther out would lose the observations needed to continue a bend.
    let inset = |n: usize| ((n as f64 * border_fraction).round() as usize).min((n - 1) / 2);
    let (dx, dy) = (inset(grid.columns), inset(grid.rows));
    let anchors: Vec<_> = (0..grid.len())
        .map(|i| {
            let x = (i % grid.columns).clamp(dx, grid.columns - 1 - dx);
            let y = (i / grid.columns).clamp(dy, grid.rows - 1 - dy);
            y * grid.columns + x
        })
        .collect();
    let mut values = Vec::new();
    let mut pedestals = Vec::new();
    let mut scratch = vec![Moments::default(); grid.len()];
    for (ch, trend) in trends.iter().enumerate() {
        let baseline =
            |u: f64, v: f64| evaluate_coefficients(trend, 2, 2.0 * u - 1.0, 2.0 * v - 1.0);
        let mut moments = vec![Moments::default(); grid.len()];
        let mut scatter = Vec::new();
        for i in (0..grid.len()).filter(|&i| accepted(i)) {
            let cell = cells[i].as_ref().unwrap();
            let x = cell.x / (pair.width - 1) as f64;
            let y = cell.y / (pair.height - 1) as f64;
            moments[i] = Moments::sample(
                (x - 0.5) * grid.columns as f64,
                (y - 0.5) * grid.rows as f64,
                cell.values[ch] - baseline(x, y),
                weights[i],
            );
            scatter.push(cell.scatter[ch] / (cell.count as f64).sqrt());
        }
        let noise = median(&scatter).unwrap();
        let mut surface: Vec<f64> = (0..grid.len())
            .map(|i| {
                let [u, v] = grid.fraction(i);
                baseline(u, v)
            })
            .collect();
        let mut pyramid = Vec::with_capacity(levels);
        for level in 0..levels {
            let step = 1 << level;
            smooth(grid, &mut moments, &mut scratch, step);
            // A normalized two-dimensional B3 kernel covers about
            // (4 * step)^2 independent cells. Fade an extrapolation when
            // its variance would exceed that of one cell.
            let area = (4 * step).pow(2) as f64;
            pyramid.push(
                anchors
                    .iter()
                    .enumerate()
                    .map(|(i, &anchor)| {
                        let (prediction, support) = moments[anchor]
                            .at::<QUADRATIC>(grid.center(i))
                            .unwrap_or_default();
                        (prediction, (support * area).min(1.0))
                    })
                    .collect::<Vec<_>>(),
            );
        }
        // Reconstruct from coarse to fine. Where support runs out,
        // continue the coarser prediction. Fade a band in as support
        // increases to avoid forming a step along a mask boundary.
        for (i, pixel) in surface.iter_mut().enumerate() {
            let (mut coarse, support) = pyramid[levels - 1][i];
            coarse *= support;
            *pixel += coarse;
            for level in (0..levels - 1).rev() {
                let (fine, support) = pyramid[level][i];
                let detail = (fine - coarse) * support;
                coarse += detail;
                if detail == 0.0 {
                    continue;
                }
                let keep = (level as f64 + 1.0 - cutoff).clamp(0.0, 1.0);
                let threshold = smoothness * noise / (1 << level) as f64;
                // Shrink noise symmetrically around zero.
                let shrink = 1.0 / (1.0 + (threshold / detail).powi(2));
                *pixel += keep * shrink * detail;
            }
        }
        let covered: Vec<f64> = (0..grid.len())
            .filter(|&i| accepted(i))
            .map(|i| surface[i])
            .collect();
        pedestals.push(median(&covered).unwrap());
        values.push(surface);
    }
    Ok(Surface {
        values,
        pedestals,
        levels,
    })
}
