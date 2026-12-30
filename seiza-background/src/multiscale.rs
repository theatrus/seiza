//! The multiscale background model, and the fit against a reference image.
//!
//! Both measure the image in cells, each cell's level a clipped median so
//! stars leave it alone, and build a model from the whole frame down to the
//! chosen scale: a plane, then grids of 2, 4, 8, ... cells along the longest
//! side. Each grid takes the median of what the scales above left in each of
//! its cells, so an object smaller than half a cell moves nothing, and each
//! cell is then held to what the cells either side of it give, so an object
//! the size of a cell moves little: the model passes under it. What a
//! person calls an object and what a gradient is a matter of size, which
//! the scale decides; a region to keep whatever its size is a protected
//! region or a mask.
//!
//! A fit against a reference models the difference between the image and the
//! reference scaled to the image's brightness. An object both show is in
//! neither's difference, so the model can follow much smaller scales without
//! holding any of it.

use rayon::prelude::*;
use seiza_stats::{median_f64 as median, median_in_place, robust_sigma_f64, robust_sigma_in_place};

use crate::{
    BackgroundConfig, BackgroundFit, BackgroundSample, Error, FitDiagnostics, FittedModel,
    ModelConfig, PaddedGrid, ProtectedRegion, Result, SampleStatus, region_contains_with_padding,
    solve_linear_system, validate_config, validate_image,
};

/// The fewest usable cells a model is made from.
pub(crate) const REQUIRED_CELLS: usize = 4;

/// Measured cells per model node along each axis, when the image has the
/// pixels for it. A node's level is then a median of four cell levels, which
/// an object in one of them does not move.
const CELLS_PER_NODE: usize = 2;
/// The shortest side of a measured cell, in pixels: enough that a bright
/// star covers a small part of the cell, and the cell's median ignores it.
/// A scale that asks for smaller cells gets these.
const MIN_CELL_SIDE: usize = 32;
/// The most pixels read from one cell. A larger cell is read on a regular
/// stride, so a fit costs about the same at any image size.
const MAX_CELL_SAMPLES: usize = 4_096;
/// Clipping of a cell's pixels around its median: stars and hot pixels.
const CLIP_SIGMA: f32 = 2.5;
const CLIP_PASSES: usize = 3;

#[derive(Clone, Copy)]
struct Settings {
    scale: f64,
    smoothness: f64,
    protection: f64,
}

impl Settings {
    fn of(config: &BackgroundConfig) -> Result<Self> {
        match config.model {
            ModelConfig::Multiscale {
                scale,
                smoothness,
                protection,
            } => Ok(Self {
                scale,
                smoothness,
                protection,
            }),
            _ => Err(Error::InvalidConfig(
                "a fit against a reference needs the multiscale, wavelet or illumination model"
                    .into(),
            )),
        }
    }
}

/// How an image divides into model nodes and measured cells.
#[derive(Clone, Copy)]
struct Layout {
    width: usize,
    height: usize,
    node_columns: usize,
    node_rows: usize,
    cell_columns: usize,
    cell_rows: usize,
}

impl Layout {
    fn new(width: usize, height: usize, scale: f64) -> Self {
        let longest = width.max(height);
        let nodes_long = ((1.0 / scale).round() as usize)
            .clamp(2, 64)
            .min(longest / MIN_CELL_SIDE)
            .max(1);
        let nodes = |extent: usize| {
            ((nodes_long as f64 * extent as f64 / longest as f64).round() as usize)
                .clamp(1, nodes_long)
                .min((extent / MIN_CELL_SIDE).max(1))
        };
        let (node_columns, node_rows) = (nodes(width), nodes(height));
        let cells = |nodes: usize, extent: usize| {
            if extent / (nodes * CELLS_PER_NODE) >= MIN_CELL_SIDE {
                nodes * CELLS_PER_NODE
            } else {
                nodes
            }
        };
        Self {
            width,
            height,
            node_columns,
            node_rows,
            cell_columns: cells(node_columns, width),
            cell_rows: cells(node_rows, height),
        }
    }

    /// The grids a model is built from after its plane, coarsest first and
    /// ending at the nodes.
    fn levels(&self) -> Vec<(usize, usize)> {
        let longest = self.node_columns.max(self.node_rows);
        let mut levels = Vec::new();
        let mut size = 2;
        while size < longest {
            let along = |nodes: usize| {
                ((size as f64 * nodes as f64 / longest as f64).round() as usize).clamp(1, nodes)
            };
            levels.push((along(self.node_columns), along(self.node_rows)));
            size *= 2;
        }
        levels.push((self.node_columns, self.node_rows));
        levels.dedup();
        levels
    }

    fn cell_count(&self) -> usize {
        self.cell_columns * self.cell_rows
    }

    /// The middle of a cell, as fractions of the image's width and height.
    fn cell_center(&self, cell: usize) -> [f64; 2] {
        [
            ((cell % self.cell_columns) as f64 + 0.5) / self.cell_columns as f64,
            ((cell / self.cell_columns) as f64 + 0.5) / self.cell_rows as f64,
        ]
    }
}

/// The first pixel of each of `count` cells along `extent` pixels, and one
/// past the last. A pixel's place is its index over the last index, the
/// coordinate a fitted model is evaluated in, so a cell holds the pixels
/// nearest its node.
pub(super) fn cell_bounds(extent: usize, count: usize) -> Vec<usize> {
    let mut bounds: Vec<usize> = (0..count)
        .map(|cell| (cell * extent.saturating_sub(1)).div_ceil(count))
        .collect();
    bounds.push(extent);
    bounds
}

/// One cell as measured: each channel's level, mean and variance of the
/// mean, and the scatter of the cell's pixels.
type Measured = (Vec<f64>, Vec<f64>, Vec<f64>, f64);

/// An image measured in cells.
struct Cells {
    /// Each channel's level per cell.
    levels: Vec<Vec<f64>>,
    /// Each channel's mean per cell over every pixel read, stars included.
    means: Vec<Vec<f64>>,
    /// Each channel's variance of that mean, from the scatter of the cell's
    /// background.
    mean_variances: Vec<Vec<f64>>,
    /// The scatter of a cell's pixels, averaged over the channels.
    dispersion: Vec<f64>,
    /// Whether a cell had the pixels to be measured and is not protected.
    usable: Vec<bool>,
}

fn measure(
    data: &[f32],
    channels: usize,
    mask: Option<&[bool]>,
    regions: &[ProtectedRegion],
    border_fraction: f64,
    layout: &Layout,
) -> Cells {
    let (width, height) = (layout.width, layout.height);
    let columns = cell_bounds(width, layout.cell_columns);
    let rows = cell_bounds(height, layout.cell_rows);
    let border_x = (width as f64 * border_fraction).round() as usize;
    let border_y = (height as f64 * border_fraction).round() as usize;
    // A region is padded by half a cell, so a cell whose middle is just
    // outside it holds little of what it protects.
    let padding = 0.5 * (1.0 / layout.cell_columns as f64).max(1.0 / layout.cell_rows as f64);
    let measured: Vec<Option<Measured>> = (0..layout.cell_count())
        .into_par_iter()
        .map_init(
            || (vec![Vec::new(); channels], Vec::new()),
            |(values, scratch), cell| {
                let center = layout.cell_center(cell);
                if regions
                    .iter()
                    .any(|region| region_contains_with_padding(region, center, padding))
                {
                    return None;
                }
                let (column, row) = (cell % layout.cell_columns, cell / layout.cell_columns);
                let x0 = columns[column].max(border_x);
                let x1 = columns[column + 1].min(width - border_x.min(width));
                let y0 = rows[row].max(border_y);
                let y1 = rows[row + 1].min(height - border_y.min(height));
                if x0 >= x1 || y0 >= y1 {
                    return None;
                }
                let area = (x1 - x0) * (y1 - y0);
                let stride =
                    ((area as f64 / MAX_CELL_SAMPLES as f64).sqrt().ceil() as usize).max(1);
                for channel in values.iter_mut() {
                    channel.clear();
                }
                let mut read = 0_usize;
                for y in (y0..y1).step_by(stride) {
                    for x in (x0..x1).step_by(stride) {
                        read += 1;
                        let pixel = y * width + x;
                        if mask.is_some_and(|mask| mask[pixel]) {
                            continue;
                        }
                        let samples = &data[pixel * channels..][..channels];
                        if samples.iter().any(|value| !value.is_finite()) {
                            continue;
                        }
                        for (channel, &sample) in values.iter_mut().zip(samples) {
                            channel.push(sample);
                        }
                    }
                }
                if values[0].len() < read.div_ceil(4).max(9) {
                    return None;
                }
                let mut levels = Vec::with_capacity(channels);
                let mut means = Vec::with_capacity(channels);
                let mut variances = Vec::with_capacity(channels);
                let mut dispersion = 0.0;
                for channel in values.iter_mut() {
                    let count = channel.len() as f64;
                    means.push(channel.iter().map(|value| f64::from(*value)).sum::<f64>() / count);
                    let (level, sigma) = clipped_level(channel, scratch)?;
                    levels.push(level);
                    variances.push(sigma * sigma / count);
                    dispersion += sigma / channels as f64;
                }
                Some((levels, means, variances, dispersion))
            },
        )
        .collect();

    let mut cells = Cells {
        levels: vec![vec![f64::NAN; measured.len()]; channels],
        means: vec![vec![f64::NAN; measured.len()]; channels],
        mean_variances: vec![vec![0.0; measured.len()]; channels],
        dispersion: vec![0.0; measured.len()],
        usable: vec![false; measured.len()],
    };
    for (cell, measured) in measured.into_iter().enumerate() {
        let Some((levels, means, variances, dispersion)) = measured else {
            continue;
        };
        for channel in 0..channels {
            cells.levels[channel][cell] = levels[channel];
            cells.means[channel][cell] = means[channel];
            cells.mean_variances[channel][cell] = variances[channel];
        }
        cells.dispersion[cell] = dispersion;
        cells.usable[cell] = true;
    }
    cells
}

/// The median of a cell's pixels after those far from it are dropped, and
/// the scatter of the rest.
fn clipped_level(values: &mut Vec<f32>, scratch: &mut Vec<f32>) -> Option<(f64, f64)> {
    let mut level = median_in_place(values)?;
    let mut sigma = 0.0;
    for _ in 0..CLIP_PASSES {
        scratch.clear();
        scratch.extend_from_slice(values);
        sigma = robust_sigma_in_place(scratch, level)?;
        if sigma <= 0.0 {
            break;
        }
        let before = values.len();
        let limit = CLIP_SIGMA * sigma;
        values.retain(|value| (value - level).abs() <= limit);
        if values.len() == before {
            break;
        }
        level = median_in_place(values)?;
    }
    Some((f64::from(level), f64::from(sigma)))
}

/// One scale of a model: a grid of values over the image, read between its
/// cells' middles as a fitted [`FittedModel::Grid`] is, so what a coarse
/// scale leaves for the next is small wherever the background is smooth.
struct Level {
    grid: PaddedGrid,
}

impl Level {
    fn new(columns: usize, rows: usize, values: &[f64]) -> Self {
        Self {
            grid: PaddedGrid::new(columns, rows, values),
        }
    }

    fn at(&self, [u, v]: [f64; 2]) -> f64 {
        self.grid.at(2.0 * u - 1.0, 2.0 * v - 1.0)
    }
}

/// One channel's model: a plane, and each scale's addition to it.
struct Pyramid {
    plane: [f64; 3],
    levels: Vec<Level>,
}

impl Pyramid {
    fn at(&self, place: [f64; 2]) -> f64 {
        plane_at(&self.plane, place) + self.levels.iter().map(|level| level.at(place)).sum::<f64>()
    }
}

fn plane_at(plane: &[f64; 3], [u, v]: [f64; 2]) -> f64 {
    plane[0] + plane[1] * (2.0 * u - 1.0) + plane[2] * (2.0 * v - 1.0)
}

/// A least-squares plane through the chosen cells, or their median when they
/// do not span one.
fn fit_plane(values: &[f64], chosen: &[bool], layout: &Layout) -> [f64; 3] {
    let mut normal = vec![vec![0.0; 3]; 3];
    let mut rhs = vec![0.0; 3];
    for (cell, &value) in values.iter().enumerate() {
        if !chosen[cell] {
            continue;
        }
        let [u, v] = layout.cell_center(cell);
        let basis = [1.0, 2.0 * u - 1.0, 2.0 * v - 1.0];
        for row in 0..3 {
            rhs[row] += basis[row] * value;
            for column in 0..3 {
                normal[row][column] += basis[row] * basis[column];
            }
        }
    }
    match solve_linear_system(normal, rhs) {
        Ok(plane) if plane.iter().all(|value| value.is_finite()) => [plane[0], plane[1], plane[2]],
        _ => {
            let chosen: Vec<f64> = values
                .iter()
                .zip(chosen)
                .filter_map(|(value, chosen)| chosen.then_some(*value))
                .collect();
            [median(&chosen).unwrap_or(0.0), 0.0, 0.0]
        }
    }
}

/// Each channel's model of `values` over the cells in `chosen`.
fn build(
    values: &[Vec<f64>],
    chosen: &[bool],
    layout: &Layout,
    settings: Settings,
) -> Vec<Pyramid> {
    let centers: Vec<[f64; 2]> = (0..layout.cell_count())
        .map(|cell| layout.cell_center(cell))
        .collect();
    values
        .iter()
        .map(|values| {
            let plane = fit_plane(values, chosen, layout);
            // What the model gives at every cell so far.
            let mut modelled: Vec<f64> = centers
                .iter()
                .map(|&center| plane_at(&plane, center))
                .collect();
            let mut levels = Vec::new();
            for (columns, rows) in layout.levels() {
                let mut left: Vec<Vec<f64>> = vec![Vec::new(); columns * rows];
                for (cell, center) in centers.iter().enumerate() {
                    if chosen[cell] {
                        let column = ((center[0] * columns as f64) as usize).min(columns - 1);
                        let row = ((center[1] * rows as f64) as usize).min(rows - 1);
                        left[row * columns + column].push(values[cell] - modelled[cell]);
                    }
                }
                let medians: Vec<Option<f64>> = left.iter().map(|left| median(left)).collect();
                let filled = fill_from_neighbours(medians, columns, rows);
                let protected = without_objects(&filled, columns, rows, settings.protection);
                let level = Level::new(
                    columns,
                    rows,
                    &smooth(&protected, columns, rows, settings.smoothness),
                );
                for (modelled, &center) in modelled.iter_mut().zip(&centers) {
                    *modelled += level.at(center);
                }
                levels.push(level);
            }
            Pyramid { plane, levels }
        })
        .collect()
}

/// Each pair of opposite neighbours of a cell. The mean of a pair is what a
/// straight slope through the cell gives at the cell itself.
const OPPOSITE: [[(isize, isize); 2]; 4] = [
    [(-1, 0), (1, 0)],
    [(0, -1), (0, 1)],
    [(-1, -1), (1, 1)],
    [(-1, 1), (1, -1)],
];

/// One scale's grid with each cell moved by `protection` toward the median
/// of itself and what the cells around it give for it.
///
/// A background changes smoothly from cell to cell, so on a slope, however
/// steep, the mean of the two cells either side of a cell is the cell's own
/// value and nothing moves. An object the size of a cell stands above all
/// four such means, and the median is what its surroundings give: the model
/// passes under it. Where the background itself curves at this scale the
/// median takes a little of the curve, which the next finer scale, with
/// cells half the size, gives back all but a quarter of.
///
/// A cell at an edge has one such pair, along the edge. The line through
/// the two cells straight inward stands in for the rest: it also gives the
/// cell's own value on a slope. A cell in a corner keeps its value, since a
/// gradient is often steepest there and nothing surrounds it; so does every
/// cell of a grid under three cells either way, where a cell's median
/// already ignores an object smaller than half the cell.
fn without_objects(values: &[f64], columns: usize, rows: usize, protection: f64) -> Vec<f64> {
    if protection <= 0.0 || columns < 3 || rows < 3 {
        return values.to_vec();
    }
    (0..values.len())
        .map(|cell| {
            let neighbour = |(dx, dy): (isize, isize)| -> Option<f64> {
                let column = (cell % columns).checked_add_signed(dx)?;
                let row = (cell / columns).checked_add_signed(dy)?;
                (column < columns && row < rows).then(|| values[row * columns + column])
            };
            let mut around: Vec<f64> = OPPOSITE
                .iter()
                .filter_map(|pair| Some(0.5 * (neighbour(pair[0])? + neighbour(pair[1])?)))
                .collect();
            if around.is_empty() {
                return values[cell];
            }
            if around.len() < OPPOSITE.len() {
                around.extend(OPPOSITE[..2].iter().flatten().filter_map(|&(dx, dy)| {
                    // Only where the cell has no neighbour the other way.
                    neighbour((-dx, -dy)).is_none().then_some(())?;
                    Some(2.0 * neighbour((dx, dy))? - neighbour((2 * dx, 2 * dy))?)
                }));
            }
            around.push(values[cell]);
            let surroundings = median(&around).unwrap_or(values[cell]);
            values[cell] + protection * (surroundings - values[cell])
        })
        .collect()
}

/// Gives each cell without a value the mean of its neighbours that have
/// one, ring by ring until none is left. A grid with no value at all is
/// zero: the scale adds nothing.
fn fill_from_neighbours(mut values: Vec<Option<f64>>, columns: usize, rows: usize) -> Vec<f64> {
    while values.iter().any(Option::is_none) && values.iter().any(Option::is_some) {
        let before = values.clone();
        for row in 0..rows {
            for column in 0..columns {
                if before[row * columns + column].is_some() {
                    continue;
                }
                let (mut sum, mut count) = (0.0, 0_usize);
                for y in row.saturating_sub(1)..=(row + 1).min(rows - 1) {
                    for x in column.saturating_sub(1)..=(column + 1).min(columns - 1) {
                        if let Some(value) = before[y * columns + x] {
                            sum += value;
                            count += 1;
                        }
                    }
                }
                if count > 0 {
                    values[row * columns + column] = Some(sum / count as f64);
                }
            }
        }
    }
    values
        .into_iter()
        .map(|value| value.unwrap_or(0.0))
        .collect()
}

/// A grid blended with its 3-by-3 binomial average by `amount`. Past an
/// edge the grid continues in a straight line, so a slope keeps its value
/// there.
fn smooth(values: &[f64], columns: usize, rows: usize, amount: f64) -> Vec<f64> {
    if amount <= 0.0 {
        return values.to_vec();
    }
    let read = |column: isize, row: isize| -> f64 {
        let along = |index: isize, count: usize| -> (usize, usize, f64) {
            // The cell read, the next one inward, and how far outside.
            if index < 0 {
                (0, 1.min(count - 1), -index as f64)
            } else if index as usize >= count {
                (
                    count - 1,
                    count.saturating_sub(2),
                    (index as usize - (count - 1)) as f64,
                )
            } else {
                (index as usize, index as usize, 0.0)
            }
        };
        let (x, x_in, x_out) = along(column, columns);
        let (y, y_in, y_out) = along(row, rows);
        let value = values[y * columns + x];
        value
            + x_out * (value - values[y * columns + x_in])
            + y_out * (value - values[y_in * columns + x])
    };
    const WEIGHTS: [f64; 3] = [0.25, 0.5, 0.25];
    (0..rows * columns)
        .map(|cell| {
            let (column, row) = ((cell % columns) as isize, (cell / columns) as isize);
            let mut average = 0.0;
            for (dy, wy) in WEIGHTS.iter().enumerate() {
                for (dx, wx) in WEIGHTS.iter().enumerate() {
                    average += wx * wy * read(column + dx as isize - 1, row + dy as isize - 1);
                }
            }
            values[cell] * (1.0 - amount) + average * amount
        })
        .collect()
}

/// The model of `values` as a fit, made in one pass from every usable cell.
/// No cell is rejected: at each scale the model moves a cell that stands
/// apart from its surroundings toward them (see [`without_objects`]).
fn fit_cells(
    values: &[Vec<f64>],
    cells: &Cells,
    layout: &Layout,
    settings: Settings,
    protected_regions: usize,
) -> Result<BackgroundFit> {
    let usable = cells.usable.iter().filter(|usable| **usable).count();
    if usable < REQUIRED_CELLS {
        return Err(Error::NotEnoughSamples {
            found: usable,
            required: REQUIRED_CELLS,
        });
    }
    let pyramids = build(values, &cells.usable, layout, settings);
    let kept = &cells.usable;

    let node_values: Vec<Vec<f64>> = pyramids
        .iter()
        .map(|pyramid| {
            (0..layout.node_columns * layout.node_rows)
                .map(|node| {
                    pyramid.at([
                        ((node % layout.node_columns) as f64 + 0.5) / layout.node_columns as f64,
                        ((node / layout.node_columns) as f64 + 0.5) / layout.node_rows as f64,
                    ])
                })
                .collect()
        })
        .collect();
    let reference = pyramids
        .iter()
        .map(|pyramid| {
            let modelled: Vec<f64> = (0..layout.cell_count())
                .filter(|&cell| kept[cell])
                .map(|cell| pyramid.at(layout.cell_center(cell)))
                .collect();
            median(&modelled).ok_or(Error::NotEnoughSamples {
                found: 0,
                required: 1,
            })
        })
        .collect::<Result<Vec<f64>>>()?;
    let samples: Vec<BackgroundSample> = (0..layout.cell_count())
        .filter(|&cell| cells.usable[cell])
        .map(|cell| {
            let [u, v] = layout.cell_center(cell);
            BackgroundSample {
                x: (u * (layout.width - 1) as f64).round() as usize,
                y: (v * (layout.height - 1) as f64).round() as usize,
                values: values.iter().map(|values| values[cell] as f32).collect(),
                dispersion: cells.dispersion[cell] as f32,
                weight: 1.0,
                status: SampleStatus::Accepted,
            }
        })
        .collect();
    let accepted_samples = kept.iter().filter(|kept| **kept).count();
    Ok(BackgroundFit {
        width: layout.width,
        height: layout.height,
        channels: values.len(),
        model: FittedModel::Grid {
            columns: layout.node_columns,
            rows: layout.node_rows,
            values: node_values,
        },
        reference,
        samples,
        diagnostics: FitDiagnostics {
            candidate_samples: usable,
            accepted_samples,
            rejected_noise: 0,
            rejected_residual: usable - accepted_samples,
            rejection_iterations: 0,
            sample_radius: (layout.width / layout.cell_columns)
                .min(layout.height / layout.cell_rows)
                / 2,
            protected_regions,
            model_selection: None,
            reference_scale: None,
            matching: None,
        },
    })
}

/// The multiscale fit of an image's own background. The caller has checked
/// the image and the configuration.
pub(crate) fn fit(
    data: &[f32],
    width: usize,
    height: usize,
    channels: usize,
    exclusion_mask: Option<&[bool]>,
    config: &BackgroundConfig,
) -> Result<BackgroundFit> {
    let settings = Settings::of(config)?;
    let layout = Layout::new(width, height, settings.scale);
    let cells = measure(
        data,
        channels,
        exclusion_mask,
        &config.protected_regions,
        config.border_fraction,
        &layout,
    );
    fit_cells(
        &cells.levels,
        &cells,
        &layout,
        settings,
        config.protected_regions.len(),
    )
}

/// Fit the gradient an image has and a reference image of the same sky has
/// not.
///
/// `reference` is the reference on the image's own pixel grid, with the same
/// channels: the caller registers it, by both images' plate solutions or
/// otherwise, and leaves pixels it does not cover non-finite. It need not
/// share the image's brightness scale or pedestal. It should be free of
/// gradients itself, as a survey image or a wider field taken under a dark
/// sky is, because whatever gradient it has is added to the image.
///
/// [`ModelConfig::Wavelet`] fits an additive gradient to paired pixel
/// differences. It requires a reliable brightness match or explicit
/// reference scales. [`ModelConfig::Illumination`] measures the variation
/// in the brightness match across the field for multiplicative correction.
/// Apply that fit by division first if both corrections are needed.
///
/// # Multiscale mesh
///
/// Both are measured in cells. The factor that brings the reference's
/// brightness to the image's comes from what the two share below the
/// model's scale, where a smooth gradient cancels: each cell's mean, stars
/// and all, against its neighbours'. A cell's mean holds a star's whole
/// flux whatever either image's resolution. Each cell's background level,
/// with the stars clipped out, in the image less the scaled reference is
/// then the gradient plus a constant, modelled with [`ModelConfig::Multiscale`].
/// An object both images show leaves nothing in the
/// difference, so `scale` can be much smaller here than in a fit of the
/// image alone; the scale is the size above which the reference is trusted.
/// Where the two disagree, as on a star only one resolves, the cell stays
/// in the fit, and the model's protection moves it toward what the cells
/// around it give, as it does a cell that holds an object.
///
/// When the reference shows no structure of its own to compare, the factor
/// is zero and the fit is that of the image alone;
/// `diagnostics.reference_scale` holds the factor of each channel.
///
/// Correct the image with the returned fit as with any other.
pub fn fit_background_against_reference(
    data: &[f32],
    reference: &[f32],
    width: usize,
    height: usize,
    channels: usize,
    exclusion_mask: Option<&[bool]>,
    config: &BackgroundConfig,
) -> Result<BackgroundFit> {
    validate_image(data, width, height, channels, exclusion_mask)?;
    if reference.len() != data.len() {
        return Err(Error::InvalidImage(format!(
            "reference has {} samples; expected the image's {}",
            reference.len(),
            data.len()
        )));
    }
    validate_config(config)?;
    if matches!(
        config.model,
        ModelConfig::Wavelet { .. } | ModelConfig::Illumination
    ) {
        return crate::wavelet::fit(
            data,
            reference,
            width,
            height,
            channels,
            exclusion_mask,
            config,
        );
    }
    let settings = Settings::of(config)?;
    let layout = Layout::new(width, height, settings.scale);
    let measure = |data: &[f32]| {
        measure(
            data,
            channels,
            exclusion_mask,
            &config.protected_regions,
            config.border_fraction,
            &layout,
        )
    };
    let mut cells = measure(data);
    let of_reference = measure(reference);
    for (usable, reference) in cells.usable.iter_mut().zip(&of_reference.usable) {
        *usable &= *reference;
    }
    let scales: Vec<f64> = (0..channels)
        .map(|channel| {
            brightness_scale(
                &cells.means[channel],
                &of_reference.means[channel],
                &of_reference.mean_variances[channel],
                &cells.usable,
                &layout,
            )
        })
        .collect();
    let difference: Vec<Vec<f64>> = (0..channels)
        .map(|channel| {
            cells.levels[channel]
                .iter()
                .zip(&of_reference.levels[channel])
                .map(|(image, reference)| image - scales[channel] * reference)
                .collect()
        })
        .collect();
    let mut fit = fit_cells(
        &difference,
        &cells,
        &layout,
        settings,
        config.protected_regions.len(),
    )?;
    fit.diagnostics.reference_scale = Some(scales);
    Ok(fit)
}

/// The factor that brings the reference's cell means to the image's.
///
/// Each cell is compared with the mean of its opposite neighbours, which
/// takes any straight gradient out of both. Only cells where the reference
/// differs from its neighbours by three times the noise of that difference,
/// from each cell's own scatter, are compared: the structure the two images
/// share lives in few cells, and the rest would add only noise. The image's
/// differences are regressed on the reference's there, with the noise's
/// expected share taken out of the reference's sum of squares, since noise
/// in it would pull a plain regression toward zero. Cells far from the
/// line, such as a star only one image resolves, are dropped once and the
/// line fitted again. A reference with fewer than five such cells has no
/// structure to compare, and gives zero.
fn brightness_scale(
    image: &[f64],
    reference: &[f64],
    reference_variance: &[f64],
    usable: &[bool],
    layout: &Layout,
) -> f64 {
    const SIGNIFICANT: f64 = 3.0;
    const FEWEST: usize = 5;
    let (columns, rows) = (layout.cell_columns, layout.cell_rows);
    let neighbour = |cell: usize, (dx, dy): (isize, isize)| -> Option<usize> {
        let column = (cell % columns).checked_add_signed(dx)?;
        let row = (cell / columns).checked_add_signed(dy)?;
        let other = row * columns + column;
        (column < columns && row < rows && usable[other]).then_some(other)
    };
    // The image's difference, the reference's, and the variance of the
    // noise expected in the reference's.
    let mut pairs: Vec<(f64, f64, f64)> = Vec::new();
    for cell in (0..usable.len()).filter(|&cell| usable[cell]) {
        let around: Vec<usize> = OPPOSITE
            .iter()
            .filter_map(|pair| Some([neighbour(cell, pair[0])?, neighbour(cell, pair[1])?]))
            .flatten()
            .collect();
        if around.len() < 4 {
            continue;
        }
        let mean = |values: &[f64]| {
            around.iter().map(|&other| values[other]).sum::<f64>() / around.len() as f64
        };
        let noise = reference_variance[cell]
            + around
                .iter()
                .map(|&other| reference_variance[other])
                .sum::<f64>()
                / (around.len() * around.len()) as f64;
        let of_reference = reference[cell] - mean(reference);
        if of_reference * of_reference > SIGNIFICANT * SIGNIFICANT * noise {
            pairs.push((image[cell] - mean(image), of_reference, noise));
        }
    }
    let fitted = |pairs: &[(f64, f64, f64)]| -> f64 {
        let (mut cross, mut structure) = (0.0, 0.0);
        for (image, reference, noise) in pairs {
            cross += image * reference;
            structure += reference * reference - noise;
        }
        if pairs.len() < FEWEST || structure <= 0.0 {
            0.0
        } else {
            (cross / structure).max(0.0)
        }
    };
    let scale = fitted(&pairs);
    let left: Vec<f64> = pairs
        .iter()
        .map(|(image, reference, _)| image - scale * reference)
        .collect();
    let center = median(&left).unwrap_or(0.0);
    let sigma = robust_sigma_f64(&left, center).unwrap_or(0.0);
    if scale <= 0.0 || sigma <= 0.0 {
        return scale;
    }
    let near: Vec<(f64, f64, f64)> = pairs
        .iter()
        .zip(&left)
        .filter(|(_, left)| (**left - center).abs() <= 4.0 * sigma)
        .map(|(pair, _)| *pair)
        .collect();
    if near.len() < FEWEST {
        scale
    } else {
        fitted(&near)
    }
}
