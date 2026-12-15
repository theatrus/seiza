//! Match panel backgrounds without fitting away their shared sky.
//!
//! Panel means first share an additive plane, fitted simultaneously through
//! their overlaps. Only dim cells constrain the planes. The remaining smooth
//! differences taper across overlaps using distance to each panel's footprint;
//! the correction is additive, so full-resolution star detail and noise stay
//! in the rejection pass. No sky is inferred in uncovered pixels.
//!
//! The separation of overlap matching and background blending follows the
//! approach described by Mega Merge Mosaic (Apache-2.0),
//! <https://github.com/theatrus/mega-merge-mosaic/blob/9beb27a710aef1e53b93a0a737764b0d93649d2f/crates/mmm-core/src/blend.rs#L795-L906>.
//! This implementation uses Seiza's registered samples and integration paths.
mod feather;
mod gradient;

pub(crate) use feather::{BlendRun, Feather};

use super::{BandSource, BatchStackOptions, check_cancelled};
use crate::{Error, LinearImage, Result};
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use std::collections::{BTreeMap, VecDeque};

const TERMS: usize = 3;
const SIDE: usize = 8;
const POINTS: usize = SIDE * SIDE;
// A 5 x 5 aperture samples nine sites of the probe's parity. In cells at
// least 32 pixels wide it fits between successive pairs of probes.
const APERTURE_RADIUS: usize = 2;
const APERTURE_MIN_CELL: usize = 32;
const SAMPLE_BYTES: usize = 128 * 1024 * 1024;
/// The fewest matching samples a cell's residual is measured from: half its
/// sample positions.
const RESIDUAL_SAMPLES: usize = POINTS / 2;
/// The weight of a correction's mean over its panel's footprint, against an
/// overlap's whole weight of one. Compact groups need only a weak anchor.
const LEVEL_PENALTY: f64 = 1.0e-3;
/// For long chains, an offset of one costs a tenth of a unit overlap error.
const WIDE_LEVEL_PENALTY: f64 = 0.1;

/// Brightness cuts can change which overlap cells participate when a
/// faint cloud is added. Compare priors using identical paired positions
/// without those cuts, keeping the normal background fit for integration.
#[derive(Clone, Copy)]
enum Fit {
    Background,
    Reference,
    Alternate,
}

impl Fit {
    fn level_penalty(self, normal: f64) -> f64 {
        match self {
            Self::Background | Self::Reference => normal,
            // Compare weak and strong level constraints in either direction.
            Self::Alternate if normal > LEVEL_PENALTY => LEVEL_PENALTY,
            Self::Alternate => WIDE_LEVEL_PENALTY,
        }
    }
}

/// The weight of how far a correction varies over its panel's footprint,
/// about that mean. An overlap a tenth of a panel wide measures a slope
/// across itself over a tenth of the panel, so the slope costs a hundred
/// times more over the footprint than it gains in the overlap: at this weight
/// a quarter of such a slope is kept, and all but a thirtieth of one measured
/// along an overlap as long as the panel. This bounds extrapolation of a
/// slope measured only across a narrow strip of overlap.
const SLOPE_PENALTY: f64 = 0.03;

#[derive(Clone, Copy, Default)]
struct Sample {
    sum: f64,
    // NaN when any contributing exposure lacks part of this aperture.
    aperture_sum: f64,
    weight: f64,
}
impl Sample {
    fn mean(self) -> Option<f64> {
        (self.weight > 0.0).then(|| self.sum / self.weight)
    }
}

pub(super) struct Samples {
    shape: (usize, usize, usize),
    cell: usize,
    columns: usize,
    rows: usize,
    frame_panels: Vec<usize>,
    samples: Vec<Vec<Sample>>,
}

impl Samples {
    /// Room for the panels' samples of `width`, `height`, `channels` frames.
    pub(super) fn new(shape: (usize, usize, usize), panels: &[u32]) -> Self {
        let (width, height, channels) = shape;
        let mut ids = panels.to_vec();
        ids.sort_unstable();
        ids.dedup();
        let ids: BTreeMap<_, _> = ids.into_iter().enumerate().map(|(i, id)| (id, i)).collect();
        // Keep corresponding sample positions until panels can be compared.
        // Increase spacing with panel/channel count to bound aggregate storage,
        // rather than retaining a decoded image for every panel.
        let cells = SAMPLE_BYTES / (ids.len() * channels * POINTS * size_of::<Sample>());
        let axis = (cells as f64).sqrt().floor().clamp(1.0, 128.0) as usize;
        let cell = 16.max(width.max(height).div_ceil(axis));
        let (columns, rows) = (width.div_ceil(cell), height.div_ceil(cell));
        Self {
            shape,
            cell,
            columns,
            rows,
            frame_panels: panels.iter().map(|id| ids[id]).collect(),
            samples: vec![vec![Sample::default(); columns * rows * POINTS * channels]; ids.len()],
        }
    }

    fn position(&self, tile: usize, point: usize) -> (usize, usize) {
        position(self.shape, self.cell, self.columns, tile, point)
    }

    fn check_weights(&self, index: usize, options: &BatchStackOptions) -> Result<()> {
        if let Some(weights) = &options.frame_weights
            && weights[index].len() != self.shape.2
        {
            return Err(Error::Stack(
                "mosaic frame weights do not match its channels".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn add(
        &mut self,
        index: usize,
        image: &LinearImage,
        options: &BatchStackOptions,
    ) -> Result<()> {
        super::validate_image(image, Some(self.shape))?;
        self.check_weights(index, options)?;
        self.add_rows(index, 0, self.rows, 0, &image.data, options);
        Ok(())
    }

    /// [`Self::add`], reading frame `index` from `source` a row of cells at
    /// a time rather than holding it whole. Rows of cells beyond the
    /// frame's region are not read. The samples, and the order they are
    /// summed in, are those `add` takes from the whole frame.
    pub(super) fn add_bands(
        &mut self,
        index: usize,
        source: &impl BandSource,
        options: &BatchStackOptions,
    ) -> Result<()> {
        self.check_weights(index, options)?;
        let (width, height, channels) = self.shape;
        let region = source.region(index);
        let mut band = Vec::new();
        for row in 0..self.rows {
            let top = row * self.cell;
            let rows = self.cell.min(height - top);
            if !super::bands::reaches_rows(region, top, rows) {
                continue;
            }
            check_cancelled(options)?;
            let margin = self.aperture_radius();
            let first = top.saturating_sub(margin);
            let end = (top + rows + margin).min(height);
            band.resize((end - first) * width * channels, 0.0);
            source.read(index, first, &mut band)?;
            self.add_rows(index, row, row + 1, first, &band, options);
        }
        Ok(())
    }

    fn aperture_radius(&self) -> usize {
        if self.cell >= APERTURE_MIN_CELL {
            APERTURE_RADIUS
        } else {
            0
        }
    }

    /// Add frame `index`'s samples in rows of cells `first..last`, from
    /// `data`: whole rows of the frame from image row `top` on.
    fn add_rows(
        &mut self,
        index: usize,
        first: usize,
        last: usize,
        top: usize,
        data: &[f32],
        options: &BatchStackOptions,
    ) {
        let channels = self.shape.2;
        let panel = self.frame_panels[index];
        let (shape, cell, columns) = (self.shape, self.cell, self.columns);
        let radius = self.aperture_radius();
        let cells = columns * POINTS * channels;
        self.samples[panel][first * cells..last * cells]
            .par_chunks_mut(POINTS * channels)
            .enumerate()
            .for_each(|(tile, samples)| {
                let tile = first * columns + tile;
                for point in 0..POINTS {
                    let (x, y) = position(shape, cell, columns, tile, point);
                    for channel in 0..channels {
                        let at = ((y - top) * shape.0 + x) * channels + channel;
                        let value = data[at];
                        if !value.is_finite() {
                            continue;
                        }
                        let weight = options
                            .frame_weights
                            .as_ref()
                            .map_or(1.0, |w| f64::from(w[index][channel]));
                        let sample = &mut samples[point * channels + channel];
                        sample.sum += f64::from(value) * weight;
                        if radius != 0 {
                            let average = if x >= radius
                                && x + radius < shape.0
                                && y >= radius
                                && y + radius < shape.1
                            {
                                aperture_mean(data, at, channels, shape.0)
                            } else {
                                f64::from(value)
                            };
                            sample.aperture_sum += average * weight;
                        }
                        sample.weight += weight;
                    }
                }
            });
    }

    fn at(&self, panel: usize, tile: usize, point: usize, channel: usize) -> Sample {
        self.samples[panel][(tile * POINTS + point) * self.shape.2 + channel]
    }

    // Compare the same positions before taking any median. Shared stars
    // and emission then cancel even at partially covered panel edges.
    fn pair(&self, a: usize, b: usize, tile: usize, channel: usize) -> Option<([f64; TERMS], f64)> {
        let mut pairs = Vec::with_capacity(POINTS);
        for point in 0..POINTS {
            if let (Some(va), Some(vb)) = (
                self.at(a, tile, point, channel).mean(),
                self.at(b, tile, point, channel).mean(),
            ) {
                pairs.push((point, vb - va));
            }
        }
        if pairs.is_empty() {
            return None;
        }
        // The cell's difference is the median of its samples'. A mean, even
        // one clipped about the median, takes in the share of every shared
        // star that a few percent between the panels' gains leaves in the
        // differences, all of one sign: a dense field tilted the planes of
        // skies that agreed.
        let mut phi = [0.0; TERMS];
        for &(point, _) in &pairs {
            let (x, y) = self.position(tile, point);
            let basis = [
                1.0,
                x as f64 / self.shape.0 as f64 - 0.5,
                y as f64 / self.shape.1 as f64 - 0.5,
            ];
            for term in 0..TERMS {
                phi[term] += basis[term];
            }
        }
        for value in &mut phi {
            *value /= pairs.len() as f64;
        }
        let mut differences = pairs.iter().map(|p| p.1).collect::<Vec<_>>();
        Some((phi, median_f64(&mut differences)))
    }

    /// Use patch means only where every contributing exposure and panel
    /// measured the complete patch. At a dither boundary or a channel hole,
    /// compare all panels at the original centre pixel instead.
    fn select_apertures(&mut self) {
        if self.aperture_radius() == 0 {
            return;
        }
        let mut complete = vec![true; self.samples[0].len()];
        for samples in &self.samples {
            for (full, sample) in complete.iter_mut().zip(samples) {
                *full &= sample.aperture_sum.is_finite();
            }
        }
        for samples in &mut self.samples {
            for (sample, &full) in samples.iter_mut().zip(&complete) {
                if full {
                    sample.sum = sample.aperture_sum;
                }
            }
        }
    }

    pub(super) fn finish(mut self, options: &BatchStackOptions) -> Result<Corrections> {
        check_cancelled(options)?;
        self.select_apertures();
        let channels = self.shape.2;
        let means = self
            .samples
            .iter()
            .map(|samples| {
                samples
                    .chunks(POINTS * channels)
                    .flat_map(|cell| {
                        (0..channels)
                            .map(|c| {
                                let (sum, count) = cell
                                    .iter()
                                    .skip(c)
                                    .step_by(channels)
                                    .filter_map(|s| s.mean())
                                    .fold((0.0, 0), |(sum, n), v| (sum + v, n + 1));
                                if count == 0 {
                                    f32::NAN
                                } else {
                                    (sum / f64::from(count)) as f32
                                }
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut eligible = Vec::with_capacity(channels);
        let mut planes = vec![vec![[0.0; TERMS]; channels]; means.len()];
        for channel in 0..channels {
            check_cancelled(options)?;
            let connected = self.fit(&means, channel, &mut planes, Fit::Background, options)?;
            eligible.push(connected);
        }
        let feather = Feather::from_samples(&self);
        let distances = means
            .iter()
            .map(|mean| {
                (0..channels)
                    .map(|c| distances(mean, self.columns, self.rows, channels, c))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut residuals =
            vec![vec![CellResidual::missing(); self.columns * self.rows * channels]; means.len()];
        for tile in 0..self.columns * self.rows {
            if tile % self.columns == 0 {
                check_cancelled(options)?;
            }
            for channel in 0..channels {
                let mut differences = (0..means.len())
                    .map(|_| Vec::with_capacity(POINTS))
                    .collect::<Vec<_>>();
                for point in 0..POINTS {
                    let (x, y) = self.position(tile, point);
                    let phi = [
                        1.0,
                        x as f64 / self.shape.0 as f64 - 0.5,
                        y as f64 / self.shape.1 as f64 - 0.5,
                    ];
                    let mut contributors = 0;
                    let mut total = 0.0;
                    let mut weight = 0.0;
                    for (panel, distance) in distances.iter().enumerate() {
                        let sample = self.at(panel, tile, point, channel);
                        if let Some(value) = sample.mean() {
                            let taper = feather.as_ref().map_or_else(
                                || (distance[channel][tile] / 8.0).min(1.0).powi(2),
                                |grid| f64::from(grid.at_cell(panel, tile, channel)),
                            );
                            let w = taper * sample.weight;
                            contributors += 1;
                            total += w * (value + dot(&planes[panel][channel], &phi));
                            weight += w;
                        }
                    }
                    if contributors < 2 {
                        continue;
                    }
                    for panel in 0..means.len() {
                        if let Some(value) = self.at(panel, tile, point, channel).mean() {
                            differences[panel]
                                .push(total / weight - value - dot(&planes[panel][channel], &phi));
                        }
                    }
                }
                for panel in 0..means.len() {
                    let at = tile * channels + channel;
                    let paired = &mut differences[panel];
                    // A singly covered cell anchors the correction at zero. A
                    // partly shared cell needs enough *paired* samples, or the
                    // rim inherits a better measured correction in extend().
                    residuals[panel][at] = if paired.len() >= RESIDUAL_SAMPLES {
                        CellResidual::measure(paired)
                    } else if paired.is_empty() && means[panel][at].is_finite() {
                        CellResidual::default()
                    } else {
                        CellResidual::missing()
                    };
                }
            }
        }
        let mut maps = Vec::with_capacity(residuals.len());
        for panel in residuals {
            check_cancelled(options)?;
            let mut values = residual_map(&panel, self.columns, self.rows, channels);
            extend(&mut values, self.columns, self.rows, channels);
            maps.push(values);
        }
        if options.correct_mosaic_gradient && means.len() >= 4 {
            let mut reference = vec![vec![[0.0; TERMS]; channels]; means.len()];
            let mut alternate = reference.clone();
            for (channel, connected) in eligible.into_iter().enumerate() {
                if connected
                    && self.fit(&means, channel, &mut reference, Fit::Reference, options)?
                    && self.fit(&means, channel, &mut alternate, Fit::Alternate, options)?
                {
                    self.correct_gradient(channel, &planes, &reference, &alternate, &mut maps);
                }
            }
        }
        Ok(Corrections {
            feather,
            shape: self.shape,
            cell: self.cell,
            columns: self.columns,
            rows: self.rows,
            frame_panels: self.frame_panels,
            planes,
            residuals: maps,
        })
    }

    fn fit(
        &self,
        means: &[Vec<f32>],
        channel: usize,
        planes: &mut [Vec<[f64; TERMS]>],
        fit: Fit,
        options: &BatchStackOptions,
    ) -> Result<bool> {
        let channels = self.shape.2;
        let thresholds = means
            .iter()
            .map(|mean| {
                if !matches!(fit, Fit::Background) {
                    return f32::INFINITY;
                }
                let mut values = mean
                    .iter()
                    .skip(channel)
                    .step_by(channels)
                    .copied()
                    .filter(|v| v.is_finite())
                    .collect::<Vec<_>>();
                if values.is_empty() {
                    return f32::NEG_INFINITY;
                }
                let center = median(&mut values);
                for value in &mut values {
                    *value = (*value - center).abs();
                }
                center + 3.0 * median(&mut values)
            })
            .collect::<Vec<_>>();
        let mut edges = vec![];
        for a in 0..means.len() {
            check_cancelled(options)?;
            for b in a + 1..means.len() {
                let mut cells = vec![];
                for tile in 0..self.columns * self.rows {
                    let (va, vb) = (
                        means[a][tile * channels + channel],
                        means[b][tile * channels + channel],
                    );
                    if va.is_finite()
                        && vb.is_finite()
                        && va <= thresholds[a]
                        && vb <= thresholds[b]
                        && let Some((phi, diff)) = self.pair(a, b, tile, channel)
                    {
                        cells.push((phi, diff, true));
                    }
                }
                if cells.len() >= 12 {
                    edges.push((a, b, cells));
                }
            }
        }
        // Shifted quadratic bowls differ by a plane. No overlap count
        // distinguishes vignetting from real panel gradients, so solve only
        // the additive corrections callers explicitly requested.
        let level_cost = level_penalties(means.len(), edges.iter().map(|&(a, b, _)| (a, b)));
        let n = means.len() * TERMS;
        let iterations = if edges.is_empty() { 0 } else { 4 };
        for _ in 0..iterations {
            check_cancelled(options)?;
            let mut matrix = DMatrix::<f64>::zeros(n, n);
            let mut right = DVector::<f64>::zeros(n);
            for (a, b, cells) in &edges {
                let weight = 1.0 / cells.iter().filter(|c| c.2).count().max(1) as f64;
                for &(phi, diff, keep) in cells {
                    if keep {
                        for (p, sign_p) in [(*a, 1.0), (*b, -1.0)] {
                            for i in 0..TERMS {
                                right[p * TERMS + i] += weight * sign_p * phi[i] * diff;
                                for (q, sign_q) in [(*a, 1.0), (*b, -1.0)] {
                                    for j in 0..TERMS {
                                        matrix[(p * TERMS + i, q * TERMS + j)] +=
                                            weight * sign_p * sign_q * phi[i] * phi[j];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Penalize correction energy over each panel's actual footprint.
            // This fixes the common-plane gauge and bounds extrapolation from
            // thin overlaps without assuming the sky itself is flat.
            for (panel, mean) in means.iter().enumerate() {
                let count = mean
                    .iter()
                    .skip(channel)
                    .step_by(channels)
                    .filter(|v| v.is_finite())
                    .count()
                    .max(1);
                // The correction's energy is its mean's square plus its
                // variance about the mean; each takes its own weight.
                let mut centre = [0.0; TERMS];
                for tile in 0..self.columns * self.rows {
                    if mean[tile * channels + channel].is_finite() {
                        let phi = basis(self.shape, self.cell, self.columns, tile);
                        for i in 0..TERMS {
                            centre[i] += phi[i] / count as f64;
                            for j in 0..TERMS {
                                matrix[(panel * TERMS + i, panel * TERMS + j)] +=
                                    SLOPE_PENALTY * phi[i] * phi[j] / count as f64;
                            }
                        }
                    }
                }
                for i in 0..TERMS {
                    for j in 0..TERMS {
                        matrix[(panel * TERMS + i, panel * TERMS + j)] +=
                            (fit.level_penalty(level_cost[panel]) - SLOPE_PENALTY)
                                * centre[i]
                                * centre[j];
                    }
                }
            }
            for i in 0..n {
                matrix[(i, i)] += 1.0e-10;
            }
            let solution = matrix
                .cholesky()
                .ok_or_else(|| Error::Stack("mosaic background fit is singular".into()))?
                .solve(&right);
            for panel in 0..means.len() {
                for term in 0..TERMS {
                    planes[panel][channel][term] = solution[panel * TERMS + term];
                }
            }
            for (a, b, cells) in &mut edges {
                let mut residuals = cells
                    .iter()
                    .map(|&(phi, diff, _)| {
                        (dot(&planes[*a][channel], &phi) - dot(&planes[*b][channel], &phi) - diff)
                            as f32
                    })
                    .collect::<Vec<_>>();
                let center = median(&mut residuals);
                for v in &mut residuals {
                    *v = (*v - center).abs();
                }
                let limit = (3.0 * 1.4826 * median(&mut residuals)).max(1.0e-4);
                for (phi, diff, keep) in cells {
                    let residual =
                        dot(&planes[*a][channel], phi) - dot(&planes[*b][channel], phi) - *diff;
                    *keep = (residual - f64::from(center)).abs() <= f64::from(limit);
                }
            }
        }
        // Do not let a signal-only overlap contradict gradients already
        // measured through a chain of dim overlaps. Match only disconnected
        // background groups, by a constant after their planes are fitted.
        let groups = overlap_groups(
            means.len(),
            edges
                .iter()
                .filter(|(_, _, cells)| cells.iter().any(|c| c.2))
                .map(|&(a, b, _)| (a, b)),
        );
        self.match_levels(means, channel, planes, &groups, options)?;
        Ok(groups.iter().all(|g| *g == groups[0]))
    }

    fn match_levels(
        &self,
        means: &[Vec<f32>],
        channel: usize,
        planes: &mut [Vec<[f64; TERMS]>],
        groups: &[usize],
        options: &BatchStackOptions,
    ) -> Result<()> {
        let mut ids = groups.to_vec();
        ids.sort_unstable();
        ids.dedup();
        if ids.len() < 2 {
            return Ok(());
        }
        let groups = groups
            .iter()
            .map(|g| ids.binary_search(g).unwrap())
            .collect::<Vec<_>>();
        let n = ids.len();
        let mut matrix = DMatrix::<f64>::zeros(n, n);
        let mut right = DVector::<f64>::zeros(n);
        for a in 0..means.len() {
            check_cancelled(options)?;
            for b in a + 1..means.len() {
                let (ga, gb) = (groups[a], groups[b]);
                if ga == gb {
                    continue;
                }
                let mut residuals = vec![];
                for tile in 0..self.columns * self.rows {
                    if let Some((phi, diff)) = self.pair(a, b, tile, channel) {
                        residuals.push(
                            (diff + dot(&planes[b][channel], &phi) - dot(&planes[a][channel], &phi))
                                as f32,
                        );
                    }
                }
                if residuals.is_empty() {
                    continue;
                }
                // Shared celestial structure cancels in paired residuals.
                // There is no spatial fit to bright emission.
                let delta = f64::from(median(&mut residuals));
                matrix[(ga, ga)] += 1.0;
                matrix[(gb, gb)] += 1.0;
                matrix[(ga, gb)] -= 1.0;
                matrix[(gb, ga)] -= 1.0;
                right[ga] += delta;
                right[gb] -= delta;
            }
        }
        for &group in &groups {
            matrix[(group, group)] += 1.0e-6;
        }
        let levels = matrix
            .cholesky()
            .ok_or_else(|| Error::Stack("mosaic background levels are singular".into()))?
            .solve(&right);
        for (panel, &group) in groups.iter().enumerate() {
            planes[panel][channel][0] += levels[group];
        }
        Ok(())
    }
}

fn overlap_groups(panels: usize, links: impl Iterator<Item = (usize, usize)>) -> Vec<usize> {
    let mut groups: Vec<_> = (0..panels).collect();
    for (a, b) in links {
        let (from, to) = (groups[b], groups[a]);
        for group in &mut groups {
            if *group == from {
                *group = to;
            }
        }
    }
    groups
}

// A detector ramp repeated in every pointing can be matched almost
// perfectly by accumulating offsets from one panel to the next. Once
// panels are separated by three or more overlaps, no single pointing
// ties both ends together. Favor correcting the ramp within each panel
// in that case, without changing the fit in unrelated compact groups.
fn level_penalties(panels: usize, links: impl Iterator<Item = (usize, usize)> + Clone) -> Vec<f64> {
    let groups = overlap_groups(panels, links.clone());
    let mut neighbors = vec![vec![false; panels]; panels];
    for (a, b) in links {
        neighbors[a][b] = true;
        neighbors[b][a] = true;
    }
    let mut costs = vec![LEVEL_PENALTY; panels];
    for a in 0..panels {
        for b in a + 1..panels {
            if groups[a] == groups[b]
                && !neighbors[a][b]
                && !(0..panels).any(|c| neighbors[a][c] && neighbors[b][c])
            {
                costs[groups[a]] = WIDE_LEVEL_PENALTY;
                break;
            }
        }
    }
    groups.into_iter().map(|g| costs[g]).collect()
}

fn median(values: &mut [f32]) -> f32 {
    let index = values.len() / 2;
    *values.select_nth_unstable_by(index, f32::total_cmp).1
}

fn median_f64(values: &mut [f64]) -> f64 {
    let index = values.len() / 2;
    *values.select_nth_unstable_by(index, f64::total_cmp).1
}

/// How many of its own standard errors a cell's residual must reach to be
/// applied nearly whole.
const RESIDUAL_SIGMAS: f32 = 3.0;

/// A paired cell median and its standard error in the panel's sample units.
#[derive(Clone, Copy, Default)]
struct CellResidual {
    value: f32,
    error: f32,
}

impl CellResidual {
    fn missing() -> Self {
        Self {
            value: f32::NAN,
            error: f32::NAN,
        }
    }

    fn measure(differences: &mut [f64]) -> Self {
        let center = median_f64(differences);
        for value in differences.iter_mut() {
            *value = (*value - center).abs();
        }
        let error = 1.2533 * 1.4826 * median_f64(differences) / (differences.len() as f64).sqrt();
        Self {
            value: center as f32,
            error: error as f32,
        }
    }

    /// Shrink the residual toward a locally supported level. Noise below
    /// three standard errors contributes no fine structure to the map.
    fn shrink(self, level: f32) -> f32 {
        let delta = self.value - level;
        let threshold = RESIDUAL_SIGMAS * self.error;
        if delta.abs() <= threshold {
            level
        } else {
            level + delta * (1.0 - (threshold / delta).powi(2))
        }
    }
}

/// A weak offset repeated across an overlap can be measured even when an
/// individual cell cannot distinguish it from noise. Estimate a local level
/// from adjacent measured cells, then retain significant detail about it.
/// Missing cells are extended only after every measured cell has been fitted.
fn residual_map(cells: &[CellResidual], columns: usize, rows: usize, channels: usize) -> Vec<f32> {
    cells
        .iter()
        .enumerate()
        .map(|(at, cell)| {
            if !cell.value.is_finite() || cell.error == 0.0 {
                return cell.value;
            }
            let (tile, channel) = (at / channels, at % channels);
            let (x, y) = (tile % columns, tile / columns);
            let mut values = [0.0; 9];
            let mut errors = [0.0; 9];
            let mut count = 0;
            for yy in y.saturating_sub(1)..=(y + 1).min(rows - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(columns - 1) {
                    let neighbor = cells[(yy * columns + xx) * channels + channel];
                    if neighbor.error > 0.0 {
                        values[count] = neighbor.value;
                        errors[count] = neighbor.error;
                        count += 1;
                    }
                }
            }
            let level = neighborhood_level(&mut values[..count], &mut errors[..count]);
            cell.shrink(level)
        })
        .collect()
}

/// Keep a common residual only when it exceeds both the cells' measurement
/// noise and their observed scatter. Four cells supply support at a corner.
fn neighborhood_level(values: &mut [f32], errors: &mut [f32]) -> f32 {
    if values.len() < 4 {
        return 0.0;
    }
    let center = median(values);
    for value in values.iter_mut() {
        *value = (*value - center).abs();
    }
    let scatter = 1.4826 * median(values);
    let noise = median(errors);
    let error = 1.2533 * noise.max(scatter) / (values.len() as f32).sqrt();
    CellResidual {
        value: center,
        error,
    }
    .shrink(0.0)
}

/// Mean over the nine like-parity sites. A nonfinite neighbour marks the
/// aperture unusable, while the centre sample remains available separately.
fn aperture_mean(data: &[f32], at: usize, channels: usize, width: usize) -> f64 {
    let dx = APERTURE_RADIUS * channels;
    let dy = dx * width;
    let mut sum = 0.0;
    for row in [at - dy, at, at + dy] {
        for site in [row - dx, row, row + dx] {
            sum += f64::from(data[site]);
        }
    }
    sum / 9.0
}

fn position(
    shape: (usize, usize, usize),
    cell: usize,
    columns: usize,
    tile: usize,
    point: usize,
) -> (usize, usize) {
    let (x, y) = ((tile % columns) * cell, (tile / columns) * cell);
    let (width, height) = (cell.min(shape.0 - x), cell.min(shape.1 - y));
    // Adjacent pairs avoid sampling only one parity of an alternating
    // channel mask near an edge. Pair centres still span the complete cell.
    let offset = |index: usize, length: usize| {
        if length == 1 {
            0
        } else {
            (index / 2 * (length - 2) + 1) / (SIDE / 2 - 1) + index % 2
        }
    };
    (
        x + offset(point % SIDE, width),
        y + offset(point / SIDE, height),
    )
}

fn basis(shape: (usize, usize, usize), cell: usize, columns: usize, tile: usize) -> [f64; TERMS] {
    [
        1.0,
        (((tile % columns) as f64 + 0.5) * cell as f64 - 0.5) / shape.0 as f64 - 0.5,
        (((tile / columns) as f64 + 0.5) * cell as f64 - 0.5) / shape.1 as f64 - 0.5,
    ]
}
fn dot(a: &[f64; TERMS], b: &[f64; TERMS]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn distances(
    values: &[f32],
    columns: usize,
    rows: usize,
    channels: usize,
    channel: usize,
) -> Vec<f64> {
    let mut d = (0..columns * rows)
        .map(|i| {
            if values[i * channels + channel].is_finite() {
                1.0e9_f64
            } else {
                0.0
            }
        })
        .collect::<Vec<_>>();
    distance_transform(&mut d, columns, rows, 1.0);
    d
}

fn distance_transform(d: &mut [f64], columns: usize, rows: usize, border: f64) {
    for y in 0..rows {
        for x in 0..columns {
            let i = y * columns + x;
            d[i] = d[i]
                .min(if x == 0 { border } else { d[i - 1] + 1.0 })
                .min(if y == 0 { border } else { d[i - columns] + 1.0 });
        }
    }
    for y in (0..rows).rev() {
        for x in (0..columns).rev() {
            let i = y * columns + x;
            d[i] = d[i]
                .min(if x + 1 == columns {
                    border
                } else {
                    d[i + 1] + 1.0
                })
                .min(if y + 1 == rows {
                    border
                } else {
                    d[i + columns] + 1.0
                });
        }
    }
}

// Extend residuals through uncovered cells for interpolation at the footprint's
// rim. Only the correction extends; missing image samples remain missing.
fn extend(values: &mut [f32], columns: usize, rows: usize, channels: usize) {
    for channel in 0..channels {
        let mut queue = VecDeque::new();
        for tile in 0..columns * rows {
            if values[tile * channels + channel].is_finite() {
                queue.push_back(tile);
            }
        }
        if queue.is_empty() {
            for value in values.iter_mut().skip(channel).step_by(channels) {
                *value = 0.0;
            }
            continue;
        }
        while let Some(tile) = queue.pop_front() {
            let (x, y) = (tile % columns, tile / columns);
            for next in [
                x.checked_sub(1).map(|_| tile - 1),
                (x + 1 < columns).then_some(tile + 1),
                y.checked_sub(1).map(|_| tile - columns),
                (y + 1 < rows).then_some(tile + columns),
            ]
            .into_iter()
            .flatten()
            {
                if !values[next * channels + channel].is_finite() {
                    values[next * channels + channel] = values[tile * channels + channel];
                    queue.push_back(next);
                }
            }
        }
    }
}

/// The background matching and seam blending a mosaic's integration gave
/// each frame's registered samples.
pub(crate) struct Corrections {
    pub(super) feather: Option<Feather>,
    shape: (usize, usize, usize),
    cell: usize,
    columns: usize,
    rows: usize,
    frame_panels: Vec<usize>,
    planes: Vec<Vec<[f64; TERMS]>>,
    residuals: Vec<Vec<f32>>,
}
impl Corrections {
    pub(super) fn apply(&self, index: usize, top: usize, data: &mut [f32]) {
        self.apply_at(index, top * self.shape.0 * self.shape.2, data);
    }

    fn apply_at(&self, index: usize, first: usize, data: &mut [f32]) {
        let (width, _, channels) = self.shape;
        let panel = self.frame_panels[index];
        const RUN: usize = 4096;
        data.par_chunks_mut(RUN)
            .enumerate()
            .for_each(|(run, values)| {
                for (sample, value) in values.iter_mut().enumerate() {
                    if !value.is_finite() {
                        continue;
                    }
                    let sample = first + run * RUN + sample;
                    let (pixel, c) = (sample / channels, sample % channels);
                    *value = self.corrected(panel, pixel % width, pixel / width, c, *value);
                }
            });
    }

    /// `value`, a sample of `panel` at registered pixel `(x, y)` in
    /// `channel`, with the panel's background plane and residual there
    /// added.
    #[inline]
    fn corrected(&self, panel: usize, x: usize, y: usize, channel: usize, value: f32) -> f32 {
        let (width, height, channels) = self.shape;
        let phi = [
            1.0,
            x as f64 / width as f64 - 0.5,
            y as f64 / height as f64 - 0.5,
        ];
        let gx = ((x as f64 + 0.5) / self.cell as f64 - 0.5).clamp(0.0, (self.columns - 1) as f64);
        let gy = ((y as f64 + 0.5) / self.cell as f64 - 0.5).clamp(0.0, (self.rows - 1) as f64);
        let (xx, yy) = (gx as usize, gy as usize);
        let (fx, fy) = (gx - xx as f64, gy - yy as f64);
        let at = |x: usize, y: usize| {
            f64::from(self.residuals[panel][(y * self.columns + x) * channels + channel])
        };
        let a = at(xx, yy) * (1.0 - fx) + at((xx + 1).min(self.columns - 1), yy) * fx;
        let b = at(xx, (yy + 1).min(self.rows - 1)) * (1.0 - fx)
            + at((xx + 1).min(self.columns - 1), (yy + 1).min(self.rows - 1)) * fx;
        (f64::from(value) + dot(&self.planes[panel][channel], &phi) + a * (1.0 - fy) + b * fy)
            as f32
    }

    /// What the integration did to frame `index`'s registered samples, for
    /// a drizzle that places the frame's source pixels on them.
    pub(crate) fn frame(&self, index: usize) -> FrameCorrection<'_> {
        FrameCorrection {
            corrections: self,
            index,
        }
    }
}

/// One frame's share of a mosaic's [`Corrections`].
#[derive(Clone, Copy)]
pub(crate) struct FrameCorrection<'a> {
    corrections: &'a Corrections,
    index: usize,
}
impl FrameCorrection<'_> {
    /// `value`, a normalized sample at the frame's registered pixel
    /// `(x, y)` in `channel`, with its panel's background matched as the
    /// integration matched the registered sample there.
    #[inline]
    pub(crate) fn background(&self, x: usize, y: usize, channel: usize, value: f32) -> f32 {
        let panel = self.corrections.frame_panels[self.index];
        self.corrections.corrected(panel, x, y, channel, value)
    }

    /// The factor the integration scaled the weight of the frame's
    /// registered sample at `(x, y)` in `channel` by, where its panel hands
    /// over to a deeper one; 1 away from such a seam.
    #[inline]
    pub(crate) fn blend(&self, x: usize, y: usize, channel: usize) -> f32 {
        let (width, _, channels) = self.corrections.shape;
        self.corrections.feather.as_ref().map_or(1.0, |feather| {
            feather.factor(self.index, (y * width + x) * channels + channel)
        })
    }
}

pub(super) struct Corrected<'a, T> {
    pub(super) source: &'a T,
    pub(super) corrections: Option<&'a Corrections>,
}
impl<T: BandSource> BandSource for Corrected<'_, T> {
    fn read(&self, index: usize, top: usize, band: &mut [f32]) -> Result<()> {
        self.source.read(index, top, band)?;
        if let Some(maps) = self.corrections {
            maps.apply(index, top, band);
        }
        Ok(())
    }

    #[cfg(feature = "gpu")]
    fn read_into(
        &self,
        index: usize,
        top: usize,
        samples: usize,
        write: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<()> {
        let Some(maps) = self.corrections else {
            return self.source.read_into(index, top, samples, write);
        };
        // Preserve the source's bounded decoded runs, including those that
        // start partway through a colour pixel or row. No extra input band.
        let mut corrected = Vec::new();
        self.source
            .read_into(index, top, samples, &mut |offset, values| {
                corrected.clear();
                corrected.extend_from_slice(values);
                maps.apply_at(
                    index,
                    top * maps.shape.0 * maps.shape.2 + offset,
                    &mut corrected,
                );
                write(offset, &corrected);
            })
    }

    fn feather(&self) -> Option<&Feather> {
        self.corrections.and_then(|maps| maps.feather.as_ref())
    }

    fn region(&self, index: usize) -> Option<crate::ReferenceRegion> {
        self.source.region(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BatchStackOptions, GpuOptions, integrate_registered_frames,
        integrate_registered_frames_banded,
    };

    #[test]
    fn only_long_overlap_chains_get_a_stronger_level_anchor() {
        let links = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7), (7, 4)];
        let costs = level_penalties(9, links.into_iter());
        assert_eq!(costs[..4], [WIDE_LEVEL_PENALTY; 4]);
        assert_eq!(costs[4..], [LEVEL_PENALTY; 5]);
    }

    fn sky(x: usize, y: usize, channel: usize) -> f32 {
        let (xx, yy) = (x as f32 / 240.0, y as f32 / 224.0);
        50.0 * (channel + 1) as f32
            + 180.0 * (-((xx - 0.47).powi(2) + (yy - 0.51).powi(2)) / 0.019).exp()
            + if (x, y) == (130, 110) { 3000.0 } else { 0.0 }
    }

    fn panels(channels: usize, gradients: bool) -> Vec<LinearImage> {
        (0..8)
            .map(|frame| {
                let panel = frame / 2;
                let (left, top) = ((panel % 2) * 80, (panel / 2) * 80);
                let data = (0..240 * 224 * channels)
                    .map(|sample| {
                        let (pixel, c) = (sample / channels, sample % channels);
                        let (x, y) = (pixel % 240, pixel / 240);
                        if x < left
                            || x >= left + 160
                            || y < top
                            || y >= top + 144
                            || (x, y) == (117, 107)
                        {
                            return f32::NAN;
                        }
                        let background = if gradients {
                            [0.0, 27.0, -13.0, 6.0][panel]
                                + [0.0, -17.0, 12.0, 8.0][panel] * x as f32 / 240.0
                                + [0.0, 22.0, -14.0, 31.0][panel] * y as f32 / 224.0
                        } else {
                            0.0
                        };
                        sky(x, y, c) + background * (c + 1) as f32
                    })
                    .collect();
                LinearImage::new(240, 224, channels, data).unwrap()
            })
            .collect()
    }

    // A global additive plane is unobservable through overlap differences.
    // Remove only that gauge when measuring recovery of the known sky.
    fn error_after_common_plane(image: &LinearImage, channel: usize) -> f64 {
        let mut matrix = nalgebra::Matrix3::<f64>::zeros();
        let mut right = nalgebra::Vector3::<f64>::zeros();
        let mut samples = vec![];
        for y in 0..image.height {
            for x in 0..image.width {
                let value = image.data[(y * image.width + x) * image.channels + channel];
                if !value.is_finite() {
                    continue;
                }
                let phi = nalgebra::Vector3::new(
                    1.0,
                    x as f64 / image.width as f64,
                    y as f64 / image.height as f64,
                );
                let diff = f64::from(value - sky(x, y, channel));
                matrix += phi * phi.transpose();
                right += phi * diff;
                samples.push((phi, diff));
            }
        }
        let fit = matrix.cholesky().unwrap().solve(&right);
        (samples
            .iter()
            .map(|(phi, diff)| (diff - phi.dot(&fit)).powi(2))
            .sum::<f64>()
            / samples.len() as f64)
            .sqrt()
    }

    #[test]
    fn mismatched_panel_skies_recover_shared_nebula_and_star_contrast() {
        let frames = panels(3, true);
        let options = BatchStackOptions {
            mosaic_panels: Some((0..8).map(|i| i / 2).collect()),
            frame_weights: Some((0..8).map(|i| vec![1.0 + i as f32, 2.0, 0.5]).collect()),
            gpu: GpuOptions {
                enabled: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let whole = integrate_registered_frames(8, &options, |_, i| Ok(frames[i].clone())).unwrap();
        let uncorrected = integrate_registered_frames(
            8,
            &BatchStackOptions {
                mosaic_panels: None,
                ..options.clone()
            },
            |_, i| Ok(frames[i].clone()),
        )
        .unwrap();
        for c in 0..3 {
            let corrected = error_after_common_plane(&whole.snapshot.image, c);
            let original = error_after_common_plane(&uncorrected.snapshot.image, c);
            assert!(
                // The weight on slopes leaves 3% of these skies'
                // differences, which are as steep as their levels.
                corrected < original * 0.04,
                "channel {c}: {original} -> {corrected}"
            );
            let star = whole.snapshot.image.data[(110 * 240 + 130) * 3 + c];
            let adjacent = whole.snapshot.image.data[(110 * 240 + 129) * 3 + c];
            assert!(
                (star - adjacent - sky(130, 110, c) + sky(129, 110, c)).abs() < 1.0,
                "channel {c}: the 3000 ADU star lost contrast"
            );
        }
        let hole = (107 * 240 + 117) * 3;
        assert!(
            whole.snapshot.image.data[hole..hole + 3]
                .iter()
                .all(|v| v.is_nan())
        );
        assert_eq!(&whole.snapshot.coverage[hole..hole + 3], &[0, 0, 0]);
        let scratch = tempfile::tempdir().unwrap();
        let options = BatchStackOptions {
            scratch_directory: Some(scratch.path().to_path_buf()),
            band_memory_bytes: 32 * 1024,
            ..options
        };
        let banded = integrate_registered_frames_banded(
            8,
            &options,
            |i| Ok(frames[i].clone()),
            |_, _, _| {},
        )
        .unwrap();
        assert_eq!(whole.snapshot.coverage, banded.snapshot.coverage);
        assert!(
            whole
                .snapshot
                .image
                .data
                .iter()
                .zip(&banded.snapshot.image.data)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
    }

    #[test]
    fn an_agreed_sky_keeps_its_diffuse_structure_and_missing_samples() {
        let frames = panels(1, false);
        let options = BatchStackOptions {
            mosaic_panels: Some((0..8).map(|i| i / 2).collect()),
            gpu: GpuOptions {
                enabled: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let result =
            integrate_registered_frames(8, &options, |_, i| Ok(frames[i].clone())).unwrap();
        for y in 0..224 {
            for x in 0..240 {
                let value = result.snapshot.image.data[y * 240 + x];
                if (x, y) == (117, 107) {
                    assert!(value.is_nan());
                } else {
                    assert!((value - sky(x, y, 0)).abs() < 0.001, "({x},{y}): {value}");
                }
            }
        }
    }

    #[test]
    fn a_cell_s_residual_must_stand_above_its_own_noise() {
        let mut seed = 7_u64;
        let mut noise = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 100.0
        };
        // 64 samples scattering by 29 ADU measure their cell to 4.5 ADU: a
        // residual of 5 is noise, and one of 60 is not.
        let mut quiet = (0..POINTS).map(|_| 5.0 + noise()).collect::<Vec<_>>();
        assert_eq!(CellResidual::measure(&mut quiet).shrink(0.0), 0.0);
        let mut offset = (0..POINTS).map(|_| 60.0 + noise()).collect::<Vec<_>>();
        let kept = CellResidual::measure(&mut offset).shrink(0.0);
        assert!((45.0..70.0).contains(&kept), "kept {kept}");
        // Samples that agree keep their residual whole.
        assert_eq!(CellResidual::measure(&mut [2.5; POINTS]).shrink(0.0), 2.5);
    }

    #[test]
    fn adjacent_cells_support_a_weak_offset_only_when_their_levels_agree() {
        let mut cells = [CellResidual {
            value: 0.0,
            error: 1.0,
        }; 9];
        cells[4].value = 2.0;
        assert_eq!(residual_map(&cells, 3, 3, 1)[4], 0.0);
        for cell in &mut cells {
            cell.value = 2.0;
        }
        let supported = residual_map(&cells, 3, 3, 1)[4];
        assert!((1.0..2.0).contains(&supported));
        // A scatter larger than the cells' individual errors sets the threshold.
        for (cell, offset) in cells
            .iter_mut()
            .zip([-8., -7., -6., -5., 2., 8., 9., 10., 11.])
        {
            cell.value = offset;
        }
        assert_eq!(residual_map(&cells, 3, 3, 1)[4], 0.0);
    }

    #[test]
    fn native_apertures_share_channel_support_across_band_boundaries() {
        struct ImageBand<'a>(&'a LinearImage);
        impl BandSource for ImageBand<'_> {
            fn read(&self, _: usize, top: usize, band: &mut [f32]) -> Result<()> {
                let start = top * self.0.width * self.0.channels;
                band.copy_from_slice(&self.0.data[start..start + band.len()]);
                Ok(())
            }
        }
        let (width, height, channels) = (4352, 80, 3);
        let ids = [0, 0, 1];
        let mut whole = Samples::new((width, height, channels), &ids);
        let mut banded = Samples::new(whole.shape, &ids);
        let tile = whole.columns + 2;
        let (x, y) = whole.position(tile, 0);
        assert_eq!(y, whole.cell);
        let mut frame = LinearImage::new(
            width,
            height,
            channels,
            vec![10.0; width * height * channels],
        )
        .unwrap();
        let neighbor = ((y - 2) * width + x + 2) * channels;
        frame.data[neighbor..neighbor + channels].fill(910.0);
        let options = BatchStackOptions::default();
        for i in 0..ids.len() {
            if i == 1 {
                frame.data[neighbor] = f32::NAN;
            } else {
                frame.data[neighbor] = 910.0;
            }
            whole.add(i, &frame, &options).unwrap();
            banded.add_bands(i, &ImageBand(&frame), &options).unwrap();
        }
        for samples in [&mut whole, &mut banded] {
            samples.select_apertures();
            for panel in 0..2 {
                assert_eq!(samples.at(panel, tile, 0, 0).mean(), Some(10.0));
                assert_eq!(samples.at(panel, tile, 0, 1).mean(), Some(110.0));
            }
        }
    }

    // These backgrounds are planes, even though their differences also
    // admit an explanation as shifted bowls. Overlaps cannot distinguish
    // those explanations, regardless of the number of panels.
    fn planar_panels(disconnected: bool) -> Vec<LinearImage> {
        let height = if disconnected { 384 } else { 224 };
        (0..4)
            .map(|panel| {
                let (left, top) = (
                    (panel % 2) * 80,
                    (panel / 2) * if disconnected { 240 } else { 80 },
                );
                let (cx, cy) = (left as f32 + 79.5, top as f32 + 71.5);
                let data = (0..240 * height)
                    .map(|i| {
                        let (x, y) = (i % 240, i / 240);
                        if x < left || x >= left + 160 || y < top || y >= top + 144 {
                            return f32::NAN;
                        }
                        let (x, y) = (x as f32, y as f32);
                        let slope = if disconnected && panel >= 2 {
                            0.0
                        } else {
                            30.0 / 11_600.0
                        };
                        100.0
                            - slope
                                * (-2.0 * x * (cx - 119.5) - 2.0 * y * (cy - 111.5)
                                    + cx * cx
                                    + cy * cy
                                    - 119.5 * 119.5
                                    - 111.5 * 111.5)
                    })
                    .collect();
                LinearImage::new(240, height, 1, data).unwrap()
            })
            .collect()
    }

    fn match_planar_panels(frames: &[LinearImage]) -> LinearImage {
        let options = BatchStackOptions {
            mosaic_panels: Some((0..frames.len() as u32).collect()),
            gpu: GpuOptions {
                enabled: false,
                ..Default::default()
            },
            ..Default::default()
        };
        integrate_registered_frames(frames.len(), &options, |_, i| Ok(frames[i].clone()))
            .unwrap()
            .snapshot
            .image
    }

    #[test]
    fn four_planar_backgrounds_are_not_mistaken_for_vignetting() {
        let image = match_planar_panels(&planar_panels(false));
        for y in [40, 100] {
            for x in [80, 160] {
                let seam = image.data[y * 240 + x] - image.data[y * 240 + x - 1];
                assert!(seam.abs() < 0.5, "({x}, {y}): {seam} ADU seam");
            }
        }
    }

    #[test]
    fn disconnected_panels_do_not_change_each_others_corrections() {
        let frames = planar_panels(true);
        let pair = match_planar_panels(&frames[..2]);
        let both = match_planar_panels(&frames);
        for (a, b) in pair.data.iter().zip(&both.data).take(240 * 144) {
            assert!((a - b).abs() < 1.0e-4, "disconnected pair moved {a} to {b}");
        }
    }

    #[test]
    fn zero_and_negative_samples_are_data_and_sources_cannot_change() {
        let frames = (0..4)
            .map(|i| {
                let mut image =
                    LinearImage::new(64, 64, 1, vec![-5.0 + 18.0 * (i / 2) as f32; 64 * 64])
                        .unwrap();
                image.data[20 * 64 + 20] = 18.0 * (i / 2) as f32;
                image.data[10 * 64 + 10] = f32::NAN;
                image
            })
            .collect::<Vec<_>>();
        let options = BatchStackOptions {
            mosaic_panels: Some(vec![0, 0, 1, 1]),
            gpu: GpuOptions {
                enabled: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let result =
            integrate_registered_frames(4, &options, |_, i| Ok(frames[i].clone())).unwrap();
        assert_eq!(result.snapshot.coverage[20 * 64 + 20], 4);
        assert_eq!(result.snapshot.coverage[10 * 64 + 10], 0);
        assert!(
            (result.snapshot.image.data[20 * 64 + 20]
                - result.snapshot.image.data[20 * 64 + 19]
                - 5.0)
                .abs()
                < 0.001
        );
        let mut calls = 0;
        let error = integrate_registered_frames(4, &options, |_, i| {
            calls += 1;
            let mut image = frames[i].clone();
            if calls > 4 {
                image.data[0] += 1.0;
            }
            Ok(image)
        })
        .unwrap_err();
        assert!(error.to_string().contains("changed between batch passes"));
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn streamed_colour_corrections_match_bands_at_arbitrary_sample_offsets() {
        struct Source {
            image: LinearImage,
        }
        impl BandSource for Source {
            fn read(&self, _: usize, top: usize, band: &mut [f32]) -> Result<()> {
                let first = top * self.image.width * self.image.channels;
                band.copy_from_slice(&self.image.data[first..first + band.len()]);
                Ok(())
            }
            fn read_into(
                &self,
                _: usize,
                top: usize,
                samples: usize,
                write: &mut dyn FnMut(usize, &[f32]),
            ) -> Result<()> {
                let first = top * self.image.width * self.image.channels;
                for (run, values) in self.image.data[first..first + samples]
                    .chunks(1001)
                    .enumerate()
                {
                    write(run * 1001, values);
                }
                Ok(())
            }
        }
        let images = panels(3, true);
        let options = BatchStackOptions::default();
        let mut samples = Samples::new((240, 224, 3), &[0, 0, 1, 1, 2, 2, 3, 3]);
        for (i, image) in images.iter().enumerate() {
            samples.add(i, image, &options).unwrap();
        }
        let maps = samples.finish(&options).unwrap();
        let source = Source {
            image: images[2].clone(),
        };
        let corrected = Corrected {
            source: &source,
            corrections: Some(&maps),
        };
        let top = 67;
        let mut band = vec![0.0; 240 * 3 * 59];
        corrected.read(2, top, &mut band).unwrap();
        let mut streamed = vec![0.0; band.len()];
        corrected
            .read_into(2, top, band.len(), &mut |offset, values| {
                streamed[offset..offset + values.len()].copy_from_slice(values)
            })
            .unwrap();
        assert!(
            band.iter()
                .zip(streamed)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn paired_differences_cancel_structure_with_partial_cells_and_channel_holes() {
        let images = (0..2)
            .map(|panel| {
                let data = (0..25 * 19 * 3)
                    .map(|sample| {
                        let (pixel, c) = (sample / 3, sample % 3);
                        let (x, y) = (pixel % 25, pixel / 25);
                        if (c == 0 && x % 2 == panel) || (c == 1 && (x + y) % 3 == panel) {
                            return f32::NAN;
                        }
                        100.0 + (x * x + y * 7) as f32 + 18.0 * panel as f32
                    })
                    .collect();
                LinearImage::new(25, 19, 3, data).unwrap()
            })
            .collect::<Vec<_>>();
        let mut samples = Samples::new((25, 19, 3), &[0, 1]);
        for (i, image) in images.iter().enumerate() {
            samples
                .add(i, image, &BatchStackOptions::default())
                .unwrap();
        }
        for tile in 0..samples.columns * samples.rows {
            // R has disjoint support between panels: never compare different
            // skies simply because their values occupy the same coarse cell.
            assert!(samples.pair(0, 1, tile, 0).is_none());
            for c in 1..3 {
                let (_, difference) = samples.pair(0, 1, tile, c).unwrap();
                assert!((difference - 18.0).abs() < 1.0e-9);
            }
        }
    }

    #[test]
    fn paired_clipping_keeps_fractional_weighted_offsets_at_large_levels() {
        let images = [100.0, 101.0, 1_000_100.0, 1_000_100.0]
            .map(|value| LinearImage::new(16, 16, 1, vec![value; 256]).unwrap());
        let options = BatchStackOptions {
            frame_weights: Some(vec![vec![1.0], vec![2.0], vec![1.0], vec![2.0]]),
            ..Default::default()
        };
        let mut samples = Samples::new((16, 16, 1), &[0, 0, 1, 1]);
        for (i, image) in images.iter().enumerate() {
            samples.add(i, image, &options).unwrap();
        }
        let (phi, difference) = samples.pair(0, 1, 0, 0).unwrap();
        assert!(phi.iter().all(|v| v.is_finite()));
        assert!((difference - (1_000_100.0 - 302.0 / 3.0)).abs() < 1.0e-8);
    }

    #[test]
    fn panel_ids_are_validated_before_loading() {
        for ids in [vec![0], (0..257).collect()] {
            let options = BatchStackOptions {
                mosaic_panels: Some(ids),
                ..Default::default()
            };
            let result = integrate_registered_frames(257, &options, |_, _| {
                panic!("invalid panel IDs must not load frames")
            });
            assert!(result.is_err());
        }
    }
}
