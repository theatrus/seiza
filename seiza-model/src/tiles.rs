//! Overlapping tiles: where they start, and how their outputs blend.
//!
//! Every run cuts an image into tiles, so memory stays fixed whatever its
//! size. Within `margin` of a tile's edge an output saw past the edge, into
//! the convolutions' zero padding, so it takes no weight there unless that
//! edge is the image's own. Past the margin, a tile's weight rises as a raised
//! cosine across the rest of the overlap.
//!
//! A network that halves the image samples it on a grid, so what it makes of a
//! pixel depends on where the tile holding it starts, unless every tile starts
//! on that grid. So the stride is cut to a multiple of it, and the image is
//! padded by reflection at its far edges until the last tile starts on it too.

use crate::error::ModelError;
use rayon::prelude::*;

/// How a model runs over an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiling {
    /// A tile's side in pixels.
    pub tile: usize,
    /// How far neighbouring tiles overlap, before the stride is cut to the
    /// grid.
    pub overlap: usize,
    /// How far in from an inner edge a tile takes no weight.
    pub margin: usize,
    /// Every tile starts on a multiple of this.
    pub multiple: usize,
}

/// Runs a network over one tile. Tests drive the tile loop through a closure,
/// so it needs no ONNX Runtime.
pub(crate) trait TileRunner {
    /// Fill `residual`, `side` × `side`, from `planes`, each of the same size,
    /// one after the other.
    fn run(&mut self, planes: &[f32], side: usize, residual: &mut [f32]) -> Result<(), ModelError>;
}

impl<F> TileRunner for F
where
    F: FnMut(&[f32], usize, &mut [f32]) -> Result<(), ModelError>,
{
    fn run(&mut self, planes: &[f32], side: usize, residual: &mut [f32]) -> Result<(), ModelError> {
        self(planes, side, residual)
    }
}

/// Tile starts along one axis: a stride of `tile - overlap`, with the last tile
/// flush with the far edge.
pub(crate) fn origins(length: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if length <= tile {
        return vec![0];
    }
    let mut starts: Vec<usize> = (0..length - tile).step_by(tile - overlap).collect();
    starts.push(length - tile);
    starts
}

/// A tile's blending weight along one axis: zero within `margin` of an inner
/// edge, a raised cosine across the rest of the overlap, flat between. `first`
/// and `last` mark edges that are the image's own.
pub(crate) fn window(
    tile: usize,
    overlap: usize,
    margin: usize,
    first: bool,
    last: bool,
) -> Vec<f32> {
    let ramp_length = overlap - 2 * margin;
    let mut rising = vec![0.0_f32; margin];
    rising.extend((0..ramp_length).map(|index| {
        0.5 - 0.5 * (std::f32::consts::PI * (index as f32 + 0.5) / ramp_length as f32).cos()
    }));
    let mut weight = vec![1.0_f32; tile];
    if !first {
        weight[..rising.len()].copy_from_slice(&rising);
    }
    if !last {
        for (value, ramp) in weight[tile - rising.len()..]
            .iter_mut()
            .zip(rising.iter().rev())
        {
            *value = value.min(*ramp);
        }
    }
    weight
}

/// Where an index past the end of an axis of `length` falls, by reflection.
fn reflected(index: usize, length: usize) -> usize {
    if length == 1 {
        return 0;
    }
    let period = 2 * (length - 1);
    let folded = index % period;
    if folded < length {
        folded
    } else {
        period - folded
    }
}

/// An axis padded to a whole tile, or until its last tile starts on the grid.
fn padded_length(length: usize, tile: usize, multiple: usize) -> Result<usize, ModelError> {
    if length == 0 {
        return Err(ModelError::InvalidImage(
            "an image axis holds no pixels".to_string(),
        ));
    }
    // `tile` is already on the grid, so rounding the whole axis is the same
    // as rounding its excess past one tile, without an unchecked final sum.
    length
        .max(tile)
        .checked_next_multiple_of(multiple)
        .ok_or_else(|| {
            ModelError::InvalidImage(format!(
                "an axis of {length} overflows when padded to {multiple}"
            ))
        })
}

impl Tiling {
    /// The overlap left once the stride is cut to the grid, which widens it,
    /// never narrows it.
    fn grid_overlap(&self) -> Result<usize, ModelError> {
        let Tiling {
            tile,
            overlap,
            margin,
            multiple,
        } = *self;
        if multiple == 0 || tile % multiple != 0 {
            return Err(ModelError::InvalidOption(format!(
                "a tile of {tile} is not a multiple of {multiple}"
            )));
        }
        let stride = tile.saturating_sub(overlap) / multiple * multiple;
        if stride < 1 {
            return Err(ModelError::InvalidOption(format!(
                "an overlap of {overlap} leaves no stride of {multiple} in a tile of {tile}"
            )));
        }
        let overlap = tile - stride;
        if margin
            .checked_mul(2)
            .is_none_or(|margins| overlap <= margins)
        {
            return Err(ModelError::InvalidOption(format!(
                "an overlap of {overlap} leaves no ramp past two margins of {margin}"
            )));
        }
        Ok(overlap)
    }

    /// How many tiles an image of this size takes, without allocating tile
    /// positions. Refuses invalid tiling, empty axes, and dimensions whose
    /// padding or total tile count cannot fit in `usize`.
    pub fn tiles(&self, width: usize, height: usize) -> Result<usize, ModelError> {
        let overlap = self.grid_overlap()?;
        let count = |length| -> Result<usize, ModelError> {
            let full = padded_length(length, self.tile, self.multiple)?;
            Ok((full - self.tile).div_ceil(self.tile - overlap) + 1)
        };
        count(width)?.checked_mul(count(height)?).ok_or_else(|| {
            ModelError::InvalidImage(format!("the tile count for {width} × {height} overflows"))
        })
    }
}

/// Run `runner` over overlapping tiles of `planes`, `channels` planes of
/// `width` × `height` one after the other, and blend the results, each scaled
/// by `scale`, into one plane. `stop` is asked before each tile, and `report`
/// told after it.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn infer(
    runner: &mut dyn TileRunner,
    planes: &[f32],
    channels: usize,
    width: usize,
    height: usize,
    tiling: &Tiling,
    scale: f32,
    stop: &dyn Fn() -> bool,
    report: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f32>, ModelError> {
    let tile = tiling.tile;
    infer_at(
        Runs::One(&mut |planes, _, residual| runner.run(planes, tile, residual)),
        planes,
        channels,
        width,
        height,
        tiling,
        scale,
        stop,
        report,
    )
}

/// Fills a tile's residual from its planes and its corner, (left, top).
pub(crate) type RunAt<'a> =
    dyn FnMut(&[f32], (usize, usize), &mut [f32]) -> Result<(), ModelError> + 'a;

/// [`RunAt`], for one of two engines that run their tiles at once, each on a
/// thread of its own.
pub(crate) type SharedRunAt<'a> =
    dyn FnMut(&[f32], (usize, usize), &mut [f32]) -> Result<(), ModelError> + Send + 'a;

/// What runs a run's tiles: one runner, or two at once that each take the
/// tiles `split` gives them.
pub(crate) enum Runs<'r, 'a> {
    /// One runner takes every tile, one after the other.
    One(&'r mut RunAt<'a>),
    /// Two runners take their own tiles at once.
    Two([&'r mut SharedRunAt<'a>; 2], Split),
}

/// Which of two engines takes each tile: the first takes `sixteenths` of
/// every sixteen, spread evenly through the run. The tiles each engine takes
/// depend on nothing else, so a run with the same split gives the same
/// output to the bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Split {
    sixteenths: usize,
}

impl Split {
    /// A split where the first engine takes `sixteenths` of the tiles, from 1
    /// to 15, so that each takes some.
    pub(crate) fn new(sixteenths: usize) -> Result<Self, ModelError> {
        if !(1..16).contains(&sixteenths) {
            return Err(ModelError::InvalidOption(format!(
                "two engines share tiles from 1 to 15 in 16, not {sixteenths}"
            )));
        }
        Ok(Self { sixteenths })
    }

    /// The split that finishes two engines together, when the first takes
    /// `first` seconds a tile and the second `second`, both running at once.
    pub(crate) fn balancing(first: f64, second: f64) -> Result<Self, ModelError> {
        if !(first > 0.0 && second > 0.0 && first.is_finite() && second.is_finite()) {
            return Err(ModelError::Runtime(format!(
                "two engines measured {first} s and {second} s a tile"
            )));
        }
        let share = second / (first + second);
        Self::new(((share * 16.0).round() as usize).clamp(1, 15))
    }

    /// The engine, 0 or 1, that takes tile `index` of a run.
    pub(crate) fn owner(self, index: usize) -> usize {
        let taken = |count: usize| count * self.sixteenths / 16;
        usize::from(taken(index + 1) == taken(index))
    }
}

/// [`infer`], for a runner that reads what belongs to a tile alone: `run` is
/// also given the tile's corner, (left, top), in the image's pixels.
#[allow(clippy::too_many_arguments)]
pub(crate) fn infer_at(
    runs: Runs<'_, '_>,
    planes: &[f32],
    channels: usize,
    width: usize,
    height: usize,
    tiling: &Tiling,
    scale: f32,
    stop: &dyn Fn() -> bool,
    report: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f32>, ModelError> {
    let planes = StackedPlanes {
        data: planes,
        count: channels,
        width,
        height,
    };
    infer_planes(runs, &planes, 1, width, height, tiling, scale, stop, report)
}

/// A model's sessions: one, or one on each of two engines with the tiles
/// each takes.
pub(crate) enum Sessions<T> {
    /// One session runs every tile.
    One(T),
    /// Two sessions run their own tiles at once.
    Two([T; 2], Split),
}

/// A tile of a session: `run` fills a tile's residual from its planes and
/// corner.
pub(crate) type SessionRun<'a, T> =
    dyn Fn(&mut T, &[f32], (usize, usize), &mut [f32]) -> Result<(), ModelError> + Sync + 'a;

impl<T: Send> Sessions<T> {
    /// The one session opened, or the two, split as `tile`, which runs one
    /// tile of nothing on a session, shows each engine's speed when both run
    /// at once.
    pub(crate) fn of(
        opened: Vec<T>,
        tile: &(dyn Fn(&mut T) -> Result<(), ModelError> + Sync),
    ) -> Result<Self, ModelError> {
        Self::timed_by(opened, tile, monotonic)
    }

    /// [`Sessions::of`], timing each engine by `clock`, which an engine
    /// reads on the thread it runs on.
    fn timed_by(
        mut opened: Vec<T>,
        tile: &(dyn Fn(&mut T) -> Result<(), ModelError> + Sync),
        clock: Clock,
    ) -> Result<Self, ModelError> {
        match opened.len() {
            1 => Ok(Self::One(opened.remove(0))),
            2 => {
                let second = opened.remove(1);
                let first = opened.remove(0);
                let mut pair = [first, second];
                let [one, two] = &mut pair;
                let split = measured_split([&mut || tile(one), &mut || tile(two)], clock)?;
                Ok(Self::Two(pair, split))
            }
            count => Err(ModelError::ModelContract(format!(
                "a model runs on one engine or two, not {count}"
            ))),
        }
    }

    /// Call `with` on runs of these sessions, each tile run by `run`.
    pub(crate) fn runs<R>(
        &mut self,
        run: &SessionRun<'_, T>,
        with: impl FnOnce(Runs<'_, '_>) -> R,
    ) -> R {
        match self {
            Self::One(session) => with(Runs::One(&mut |planes, corner, residual| {
                run(session, planes, corner, residual)
            })),
            Self::Two([first, second], split) => with(Runs::Two(
                [
                    &mut |planes, corner, residual| run(first, planes, corner, residual),
                    &mut |planes, corner, residual| run(second, planes, corner, residual),
                ],
                *split,
            )),
        }
    }
}

/// How many tiles each engine runs, untimed, before it is timed: the first
/// run of a session is slower than the rest.
const WARMING: u32 = 1;

/// How many tiles each engine is timed over.
const TIMED: u32 = 2;

/// A clock an engine is timed by: the time since some fixed moment.
type Clock = fn() -> std::time::Duration;

/// The time since the first reading, by the system's monotonic clock.
fn monotonic() -> std::time::Duration {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed()
}

/// The split that finishes two engines together, from how long each takes a
/// tile while the other runs too, by `clock`.
fn measured_split(
    runs: [&mut (dyn FnMut() -> Result<(), ModelError> + Send); 2],
    clock: Clock,
) -> Result<Split, ModelError> {
    let time = |run: &mut (dyn FnMut() -> Result<(), ModelError> + Send)| {
        for _ in 0..WARMING {
            run()?;
        }
        let start = clock();
        for _ in 0..TIMED {
            run()?;
        }
        Ok::<f64, ModelError>((clock() - start).as_secs_f64() / f64::from(TIMED))
    };
    let [first, second] = runs;
    let (first, second) = std::thread::scope(|scope| {
        let first = scope.spawn(|| time(first));
        let second = time(second);
        (first.join(), second)
    });
    let first =
        first.map_err(|_| ModelError::Runtime("an engine failed as it was timed".into()))?;
    Split::balancing(first?, second?)
}

/// Where a run's tiles read the planes the network takes, a row of one plane
/// at a time, so that a plane need not be held whole when it is cheap to
/// make.
pub(crate) trait TilePlanes: Sync {
    /// How many planes a tile reads.
    fn count(&self) -> usize;
    /// Fill `out` with plane `plane`'s row `row` of the image, at its
    /// columns `columns`.
    fn fill(&self, plane: usize, row: usize, columns: &[usize], out: &mut [f32]);
}

/// Planes of an image's size held one after the other.
pub(crate) struct StackedPlanes<'a> {
    pub(crate) data: &'a [f32],
    pub(crate) count: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

impl TilePlanes for StackedPlanes<'_> {
    fn count(&self) -> usize {
        self.count
    }

    fn fill(&self, plane: usize, row: usize, columns: &[usize], out: &mut [f32]) {
        let source = &self.data[(plane * self.height + row) * self.width..][..self.width];
        for (value, &x) in out.iter_mut().zip(columns) {
            *value = source[x];
        }
    }
}

/// [`infer_at`], for a network that gives `outputs` planes from the planes
/// `planes` makes: `run` fills them one after the other, each `tile` ×
/// `tile`, and they come back blended one after the other, each `width` ×
/// `height`. Every output plane of a tile takes the same weights.
#[allow(clippy::too_many_arguments)]
pub(crate) fn infer_planes(
    runs: Runs<'_, '_>,
    planes: &dyn TilePlanes,
    outputs: usize,
    width: usize,
    height: usize,
    tiling: &Tiling,
    scale: f32,
    stop: &dyn Fn() -> bool,
    report: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f32>, ModelError> {
    if outputs == 0 {
        return Err(ModelError::InvalidOption(
            "a network gives at least one plane".to_string(),
        ));
    }
    let grid = Grid::new(width, height, tiling)?;
    infer_grid(runs, planes, outputs, &grid, scale, stop, report)
}

pub(crate) fn infer_grid(
    runs: Runs<'_, '_>,
    planes: &dyn TilePlanes,
    outputs: usize,
    grid: &Grid,
    scale: f32,
    stop: &dyn Fn() -> bool,
    report: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f32>, ModelError> {
    match runs {
        Runs::One(run) => {
            let mut input = vec![0.0_f32; planes.count() * grid.tile * grid.tile];
            grid.blend(outputs, scale, stop, report, &mut |corner, residual| {
                grid.fill(planes, corner, &mut input);
                run(&input, corner, residual)
            })
        }
        Runs::Two(runs, split) => {
            infer_shared(runs, split, grid, planes, outputs, scale, stop, report)
        }
    }
}

/// How many tiles an engine may finish before the blend reaches them.
const AHEAD: usize = 8;

/// [`infer_planes`] for two runners at once, each on a thread of its own
/// taking the tiles `split` gives it. The tiles are blended in the order one
/// runner would have run them, so the sums are the same as its, to the bit.
#[allow(clippy::too_many_arguments)]
fn infer_shared(
    runs: [&mut SharedRunAt<'_>; 2],
    split: Split,
    grid: &Grid,
    planes: &dyn TilePlanes,
    outputs: usize,
    scale: f32,
    stop: &dyn Fn() -> bool,
    report: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f32>, ModelError> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::sync_channel;

    let corners = grid.corners();
    let quit = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let mut made = Vec::with_capacity(runs.len());
        for (engine, run) in runs.into_iter().enumerate() {
            let (send, receive) = sync_channel::<Result<Vec<f32>, ModelError>>(AHEAD);
            made.push(receive);
            let (corners, quit) = (&corners, &quit);
            scope.spawn(move || {
                let mut input = vec![0.0_f32; planes.count() * grid.tile * grid.tile];
                let own = corners
                    .iter()
                    .enumerate()
                    .filter(|&(index, _)| split.owner(index) == engine);
                for (_, &corner) in own {
                    if quit.load(Ordering::Relaxed) {
                        return;
                    }
                    grid.fill(planes, corner, &mut input);
                    let mut residual = vec![0.0_f32; outputs * grid.tile * grid.tile];
                    let result = run(&input, corner, &mut residual).map(|()| residual);
                    let failed = result.is_err();
                    // A closed channel means the blend has stopped.
                    if send.send(result).is_err() || failed {
                        return;
                    }
                }
            });
        }
        let mut next = 0;
        let blended = grid.blend(outputs, scale, stop, report, &mut |_, residual| {
            let engine = split.owner(next);
            next += 1;
            let tile = made[engine].recv().map_err(|_| {
                ModelError::Runtime(format!(
                    "engine {engine} stopped before its tiles were done"
                ))
            })??;
            residual.copy_from_slice(&tile);
            Ok(())
        });
        // The engines stop at their next tile, or as they find the blend gone.
        quit.store(true, Ordering::Relaxed);
        drop(made);
        blended
    })
}

/// Fills the residual of the tile at a corner, (left, top), as a blend asks
/// for it.
type NextTile<'a> = dyn FnMut((usize, usize), &mut [f32]) -> Result<(), ModelError> + 'a;

/// The tiles of a run over an image, and the weights they blend with.
pub(crate) struct Grid {
    tile: usize,
    width: usize,
    height: usize,
    full_width: usize,
    count: usize,
    rows: Vec<usize>,
    columns: Vec<usize>,
    row_windows: Vec<Vec<f32>>,
    column_windows: Vec<Vec<f32>>,
    row_weight: Vec<f64>,
    column_weight: Vec<f64>,
    source_x: Vec<usize>,
    source_y: Vec<usize>,
}

impl Grid {
    pub(crate) fn new(width: usize, height: usize, tiling: &Tiling) -> Result<Self, ModelError> {
        let tile = tiling.tile;
        let overlap = tiling.grid_overlap()?;
        let count = tiling.tiles(width, height)?;
        let full_width = padded_length(width, tile, tiling.multiple)?;
        let full_height = padded_length(height, tile, tiling.multiple)?;
        let rows = origins(full_height, tile, overlap);
        let columns = origins(full_width, tile, overlap);
        let row_windows = windows(&rows, tile, overlap, tiling.margin);
        let column_windows = windows(&columns, tile, overlap, tiling.margin);
        // Tiles lie on a product grid, so the weights they lay down are the
        // product of each axis's sum, and no plane of them need be kept.
        let row_weight = weight_sums(&rows, &row_windows, tile, full_height);
        let column_weight = weight_sums(&columns, &column_windows, tile, full_width);
        Ok(Self {
            tile,
            width,
            height,
            full_width,
            count,
            source_x: (0..full_width).map(|x| reflected(x, width)).collect(),
            source_y: (0..full_height).map(|y| reflected(y, height)).collect(),
            rows,
            columns,
            row_windows,
            column_windows,
            row_weight,
            column_weight,
        })
    }

    /// Keep every contributing tile with its original origin, ramp and weight.
    /// Outside the requested rectangle the residual is unspecified.
    pub(crate) fn restrict(&mut self, [x, y]: [std::ops::Range<usize>; 2]) {
        let tile = self.tile;
        let trim = |starts: &mut Vec<usize>,
                    weights: &mut Vec<Vec<f32>>,
                    range: std::ops::Range<usize>| {
            let first = starts.partition_point(|&start| start + tile <= range.start);
            let end = starts.partition_point(|&start| start < range.end);
            starts.truncate(end);
            weights.truncate(end);
            starts.drain(..first);
            weights.drain(..first);
        };
        trim(&mut self.columns, &mut self.column_windows, x);
        trim(&mut self.rows, &mut self.row_windows, y);
        self.count = self.rows.len() * self.columns.len();
    }

    pub(crate) fn count(&self) -> usize {
        self.count
    }

    pub(crate) fn infer(
        &self,
        runs: Runs<'_, '_>,
        planes: &[f32],
        channels: usize,
        stop: &dyn Fn() -> bool,
        report: &mut dyn FnMut(usize, usize),
    ) -> Result<Vec<f32>, ModelError> {
        let input = StackedPlanes {
            data: planes,
            count: channels,
            width: self.width,
            height: self.height,
        };
        infer_grid(runs, &input, 1, self, 1.0, stop, report)
    }

    /// Every tile's corner, (left, top), in the order the tiles run.
    fn corners(&self) -> Vec<(usize, usize)> {
        self.rows
            .iter()
            .flat_map(|&top| self.columns.iter().map(move |&left| (left, top)))
            .collect()
    }

    /// Fill `input` with the tile at `corner` of each of `planes`.
    fn fill(&self, planes: &dyn TilePlanes, (left, top): (usize, usize), input: &mut [f32]) {
        let tile = self.tile;
        input
            .par_chunks_mut(tile)
            .enumerate()
            .for_each(|(line, out)| {
                let (plane, y) = (line / tile, line % tile);
                planes.fill(
                    plane,
                    self.source_y[top + y],
                    &self.source_x[left..left + tile],
                    out,
                );
            });
    }

    /// Blend the tiles `next` gives, each asked for by its corner in the
    /// order they run, into `outputs` planes of the image's size.
    fn blend(
        &self,
        outputs: usize,
        scale: f32,
        stop: &dyn Fn() -> bool,
        report: &mut dyn FnMut(usize, usize),
        next: &mut NextTile<'_>,
    ) -> Result<Vec<f32>, ModelError> {
        let Self {
            tile,
            width,
            height,
            full_width,
            count,
            ..
        } = *self;
        let (row_weight, column_weight) = (&self.row_weight, &self.column_weight);
        // The sums are kept for one band of rows, a tile tall, from the top
        // of the row of tiles being run: the rows above it take nothing more,
        // so they are blended and let go before the band moves down.
        let band = tile * full_width;
        let mut total = vec![0.0_f64; outputs * band];
        let mut band_top = self.rows[0];
        let mut blended = vec![0.0_f32; outputs * width * height];
        let finish = |total: &[f64], band_top: usize, until: usize, blended: &mut [f32]| {
            let until = until.min(height);
            if until <= band_top {
                return;
            }
            for (output, plane) in blended.chunks_mut(width * height).enumerate() {
                let sums = &total[output * band..(output + 1) * band];
                plane[band_top * width..until * width]
                    .par_chunks_mut(width)
                    .enumerate()
                    .for_each(|(line, out)| {
                        let y = band_top + line;
                        let sums = &sums[line * full_width..(line + 1) * full_width];
                        for (x, out) in out.iter_mut().enumerate() {
                            let weight = (row_weight[y] * column_weight[x]).max(1e-12);
                            *out = (sums[x] / weight) as f32;
                        }
                    });
            }
        };

        let mut residual = vec![0.0_f32; outputs * tile * tile];
        let mut done = 0;
        for (row, &top) in self.rows.iter().enumerate() {
            if top > band_top {
                finish(&total, band_top, top, &mut blended);
                // The rows from `top` on move to the band's head.
                let moved = (top - band_top).min(tile) * full_width;
                for sums in total.chunks_mut(band) {
                    sums.copy_within(moved.., 0);
                    sums[band - moved..].fill(0.0);
                }
                band_top = top;
            }
            for (column, &left) in self.columns.iter().enumerate() {
                if stop() {
                    return Err(ModelError::Cancelled);
                }
                next((left, top), &mut residual)?;
                if residual.iter().any(|value| !value.is_finite()) {
                    return Err(ModelError::NonFiniteOutput { x: left, y: top });
                }
                let (down, across) = (&self.row_windows[row], &self.column_windows[column]);
                for (sums, made) in total.chunks_mut(band).zip(residual.chunks(tile * tile)) {
                    sums.par_chunks_mut(full_width)
                        .enumerate()
                        .for_each(|(y, line)| {
                            if down[y] == 0.0 {
                                return;
                            }
                            let out = &mut line[left..left + tile];
                            let result = &made[y * tile..(y + 1) * tile];
                            for ((sum, &value), &weight) in out.iter_mut().zip(result).zip(across) {
                                *sum += f64::from(value * scale * (down[y] * weight));
                            }
                        });
                }
                done += 1;
                report(done, count);
            }
        }

        finish(&total, band_top, band_top + tile, &mut blended);
        Ok(blended)
    }
}

fn windows(starts: &[usize], tile: usize, overlap: usize, margin: usize) -> Vec<Vec<f32>> {
    let last = starts.len() - 1;
    (0..starts.len())
        .map(|index| window(tile, overlap, margin, index == 0, index == last))
        .collect()
}

fn weight_sums(starts: &[usize], windows: &[Vec<f32>], tile: usize, length: usize) -> Vec<f64> {
    let mut sums = vec![0.0_f64; length];
    for (&start, window) in starts.iter().zip(windows) {
        for (sum, &weight) in sums[start..start + tile].iter_mut().zip(window) {
            *sum += f64::from(weight);
        }
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;

    const TILING: Tiling = Tiling {
        tile: 64,
        overlap: 36,
        margin: 8,
        multiple: 16,
    };

    fn run(
        runner: &mut dyn TileRunner,
        planes: &[f32],
        width: usize,
        height: usize,
        tiling: &Tiling,
    ) -> Vec<f32> {
        infer(
            runner,
            planes,
            1,
            width,
            height,
            tiling,
            1.0,
            &|| false,
            &mut |_, _| {},
        )
        .unwrap()
    }

    #[test]
    fn an_unrepresentable_margin_is_refused() {
        for margin in [usize::MAX, usize::MAX / 2 + 1] {
            let bad = Tiling { margin, ..TILING };
            assert!(matches!(
                bad.tiles(200, 130),
                Err(ModelError::InvalidOption(_))
            ));
        }
    }

    #[test]
    fn counting_tiles_refuses_empty_axes_and_overflow() {
        for (width, height) in [(0, 64), (64, 0), (usize::MAX, 64), (64, usize::MAX)] {
            assert!(matches!(
                TILING.tiles(width, height),
                Err(ModelError::InvalidImage(_))
            ));
        }
        let dense = Tiling {
            tile: 2,
            overlap: 1,
            margin: 0,
            multiple: 1,
        };
        assert!(matches!(
            dense.tiles(usize::MAX, usize::MAX),
            Err(ModelError::InvalidImage(_))
        ));
        assert_eq!(dense.tiles(usize::MAX, 2).unwrap(), usize::MAX - 1);
    }

    #[test]
    fn counted_tiles_match_materialized_origins_across_grids_and_partial_strides() {
        for tile in [16, 32, 64] {
            for multiple in [1, 2, 4, 8] {
                for overlap in 1..tile {
                    let tiling = Tiling {
                        tile,
                        overlap,
                        margin: 0,
                        multiple,
                    };
                    let Ok(overlap) = tiling.grid_overlap() else {
                        continue;
                    };
                    for width in 1..3 * tile {
                        let height = 3 * tile + 1 - width;
                        let full = |length: usize| {
                            if length <= tile {
                                tile
                            } else {
                                tile + (length - tile).next_multiple_of(multiple)
                            }
                        };
                        assert_eq!(padded_length(width, tile, multiple).unwrap(), full(width));
                        assert_eq!(padded_length(height, tile, multiple).unwrap(), full(height));
                        let columns = origins(full(width), tile, overlap);
                        let rows = origins(full(height), tile, overlap);
                        assert_eq!(
                            tiling.tiles(width, height).unwrap(),
                            rows.len() * columns.len(),
                            "{tiling:?} {width} × {height}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tiles_cover_an_axis_and_end_flush_with_it() {
        assert_eq!(origins(100, 200, 10), vec![0]);
        assert_eq!(origins(160, 64, 16), vec![0, 48, 96]);
    }

    #[test]
    fn a_window_is_zero_in_the_margin_and_flat_at_the_image_s_own_edge() {
        let inner = window(64, 36, 8, false, false);
        assert!(inner[..8].iter().all(|&weight| weight == 0.0));
        assert!(inner[56..].iter().all(|&weight| weight == 0.0));
        assert_eq!(inner[32], 1.0);
        let first = window(64, 36, 8, true, false);
        assert_eq!(first[0], 1.0);
        assert_eq!(first[63], 0.0);
    }

    #[test]
    fn crossing_windows_sum_to_one_past_the_margins() {
        // The raised cosine's halves add to one, so a neighbour's weight fills
        // what this tile's gives up.
        let ramp = window(64, 36, 8, false, true);
        for offset in 0..20 {
            let sum = ramp[8 + offset] + ramp[8 + 19 - offset];
            assert!((sum - 1.0).abs() < 1e-5, "{offset}: {sum}");
        }
    }

    #[test]
    fn reflection_folds_an_index_back_without_repeating_the_edge() {
        let folded: Vec<usize> = (0..8).map(|index| reflected(index, 4)).collect();
        assert_eq!(folded, vec![0, 1, 2, 3, 2, 1, 0, 1]);
        assert_eq!(reflected(5, 1), 0);
    }

    #[test]
    fn a_stride_cut_to_the_grid_widens_the_overlap() {
        assert_eq!(TILING.grid_overlap().unwrap(), 48);
        let odd = Tiling { tile: 60, ..TILING };
        assert!(odd.grid_overlap().is_err(), "a tile off the grid");
        let tight = Tiling {
            tile: 48,
            overlap: 48,
            ..TILING
        };
        assert!(tight.grid_overlap().is_err(), "no stride left");
    }

    #[test]
    fn a_pixelwise_runner_blends_back_to_the_same_image() {
        let (width, height) = (200, 130);
        let image: Vec<f32> = (0..width * height)
            .map(|index| (index % 977) as f32)
            .collect();
        let mut double = |planes: &[f32], _: usize, residual: &mut [f32]| {
            for (out, value) in residual.iter_mut().zip(planes) {
                *out = 2.0 * value;
            }
            Ok(())
        };
        let blended = run(&mut double, &image, width, height, &TILING);
        for (index, (value, source)) in blended.iter().zip(&image).enumerate() {
            assert!(
                (value - 2.0 * source).abs() < 2e-3,
                "{index}: {value} against {source}"
            );
        }
    }

    #[test]
    fn an_image_smaller_than_a_tile_is_padded_and_cut_back() {
        let (width, height) = (40, 20);
        let image: Vec<f32> = (0..width * height).map(|index| index as f32).collect();
        let mut seen = 0;
        let mut copy = |planes: &[f32], side: usize, residual: &mut [f32]| {
            seen = side;
            residual.copy_from_slice(&planes[..side * side]);
            Ok(())
        };
        let blended = run(&mut copy, &image, width, height, &TILING);
        assert_eq!(seen, 64);
        assert_eq!(blended, image);
    }

    #[test]
    fn a_second_plane_reaches_the_runner_after_the_first() {
        let (width, height) = (64, 64);
        let mut planes = vec![1.0_f32; width * height];
        planes.extend(vec![3.0_f32; width * height]);
        let mut subtract = |planes: &[f32], side: usize, residual: &mut [f32]| {
            let (first, second) = planes.split_at(side * side);
            for ((out, a), b) in residual.iter_mut().zip(first).zip(second) {
                *out = b - a;
            }
            Ok(())
        };
        let blended = infer(
            &mut subtract,
            &planes,
            2,
            width,
            height,
            &TILING,
            0.5,
            &|| false,
            &mut |_, _| {},
        )
        .unwrap();
        assert!(blended.iter().all(|&value| value == 1.0), "scaled by 0.5");
    }

    #[test]
    fn a_stop_ends_the_run_and_a_bad_tile_is_refused() {
        let image = vec![0.0_f32; 200 * 200];
        let mut zero = |_: &[f32], _: usize, residual: &mut [f32]| {
            residual.fill(0.0);
            Ok(())
        };
        let stopped = infer(
            &mut zero,
            &image,
            1,
            200,
            200,
            &TILING,
            1.0,
            &|| true,
            &mut |_, _| {},
        );
        assert!(matches!(stopped, Err(ModelError::Cancelled)));
        let mut bad = |_: &[f32], _: usize, residual: &mut [f32]| {
            residual.fill(f32::NAN);
            Ok(())
        };
        let refused = infer(
            &mut bad,
            &image,
            1,
            200,
            200,
            &TILING,
            1.0,
            &|| false,
            &mut |_, _| {},
        );
        assert!(matches!(
            refused,
            Err(ModelError::NonFiniteOutput { x: 0, y: 0 })
        ));
    }

    #[test]
    fn several_output_planes_blend_each_as_one_plane_alone_would() {
        let (width, height) = (200, 130);
        let image: Vec<f32> = (0..width * height)
            .map(|index| (index % 977) as f32)
            .collect();
        let mut three = |planes: &[f32], _: (usize, usize), out: &mut [f32]| {
            let side = TILING.tile * TILING.tile;
            for (index, &value) in planes.iter().enumerate() {
                out[index] = value;
                out[side + index] = -value;
                out[2 * side + index] = 0.5 * value + 1.0;
            }
            Ok(())
        };
        let blended = infer_planes(
            Runs::One(&mut three),
            &StackedPlanes {
                data: &image,
                count: 1,
                width,
                height,
            },
            3,
            width,
            height,
            &TILING,
            1.0,
            &|| false,
            &mut |_, _| {},
        )
        .unwrap();
        assert_eq!(blended.len(), 3 * width * height);
        let (first, rest) = blended.split_at(width * height);
        let (second, third) = rest.split_at(width * height);
        for (index, &source) in image.iter().enumerate() {
            assert!((first[index] - source).abs() < 2e-3, "{index}");
            assert!((second[index] + source).abs() < 2e-3, "{index}");
            assert!(
                (third[index] - (0.5 * source + 1.0)).abs() < 2e-3,
                "{index}"
            );
        }
    }

    #[test]
    fn the_tile_count_matches_what_a_run_visits() {
        let image = vec![0.0_f32; 200 * 130];
        let mut visits = 0;
        let mut zero = |_: &[f32], _: usize, residual: &mut [f32]| {
            residual.fill(0.0);
            visits += 1;
            Ok(())
        };
        run(&mut zero, &image, 200, 130, &TILING);
        assert_eq!(TILING.tiles(200, 130).unwrap(), visits);
    }

    #[test]
    fn a_split_gives_the_first_engine_its_share_of_every_sixteen_tiles() {
        for sixteenths in 1..16 {
            let split = Split::new(sixteenths).unwrap();
            for start in 0..40 {
                let first = (start..start + 16)
                    .filter(|&index| split.owner(index) == 0)
                    .count();
                assert_eq!(first, sixteenths, "{sixteenths} from {start}");
            }
        }
        assert!(Split::new(0).is_err());
        assert!(Split::new(16).is_err());
    }

    #[test]
    fn a_balancing_split_gives_the_faster_engine_more_tiles() {
        assert_eq!(Split::balancing(1.0, 1.0).unwrap(), Split::new(8).unwrap());
        // The GPU's and the Neural Engine's times for a noise tile, at once.
        assert_eq!(
            Split::balancing(0.338, 0.385).unwrap(),
            Split::new(9).unwrap()
        );
        assert_eq!(
            Split::balancing(0.606, 1.026).unwrap(),
            Split::new(10).unwrap()
        );
        assert_eq!(Split::balancing(1.0, 1e-6).unwrap(), Split::new(1).unwrap());
        assert_eq!(
            Split::balancing(1e-6, 1.0).unwrap(),
            Split::new(15).unwrap()
        );
        for (first, second) in [
            (0.0, 1.0),
            (1.0, f64::NAN),
            (-1.0, 1.0),
            (f64::INFINITY, 1.0),
        ] {
            assert!(Split::balancing(first, second).is_err());
        }
    }

    /// Two runs of `outputs` planes over `image`: by two engines, the second
    /// adding `offset` to what the first gives, and by one that does what
    /// the split's owner of each tile would.
    fn shared_and_alone(
        image: &[f32],
        width: usize,
        height: usize,
        split: Split,
        offset: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let planes = StackedPlanes {
            data: image,
            count: 1,
            width,
            height,
        };
        let engine = |offset: f32| {
            move |planes: &[f32], (left, top): (usize, usize), out: &mut [f32]| {
                let side = TILING.tile * TILING.tile;
                for (index, &value) in planes.iter().enumerate() {
                    out[index] = value + offset;
                    out[side + index] = (left + 2 * top) as f32 - value;
                }
                Ok(())
            }
        };
        let (mut first, mut second) = (engine(0.0), engine(offset));
        let shared = infer_planes(
            Runs::Two([&mut first, &mut second], split),
            &planes,
            2,
            width,
            height,
            &TILING,
            0.5,
            &|| false,
            &mut |_, _| {},
        )
        .unwrap();
        let mut index = 0;
        let mut alone = |planes: &[f32], corner: (usize, usize), out: &mut [f32]| {
            let owner = split.owner(index);
            index += 1;
            engine(if owner == 0 { 0.0 } else { offset })(planes, corner, out)
        };
        let alone = infer_planes(
            Runs::One(&mut alone),
            &planes,
            2,
            width,
            height,
            &TILING,
            0.5,
            &|| false,
            &mut |_, _| {},
        )
        .unwrap();
        (shared, alone)
    }

    #[test]
    fn two_engines_blend_to_the_bit_what_one_running_each_tile_as_its_owner_would() {
        let (width, height) = (300, 190);
        let image: Vec<f32> = (0..width * height)
            .map(|index| ((index * 7919) % 977) as f32 * 0.37)
            .collect();
        for sixteenths in [1, 5, 8, 15] {
            let split = Split::new(sixteenths).unwrap();
            let (shared, alone) = shared_and_alone(&image, width, height, split, 0.25);
            assert_eq!(shared.len(), 2 * width * height);
            assert!(
                shared
                    .iter()
                    .zip(&alone)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{sixteenths} in 16"
            );
            // The second engine's tiles did reach the blend.
            let (unmoved, _) = shared_and_alone(&image, width, height, split, 0.0);
            assert_ne!(shared, unmoved, "{sixteenths} in 16");
        }
    }

    /// Run two engines over a 300 × 190 image, `first` and `second` each
    /// filling tiles with zeros unless they say otherwise.
    fn shared_run(
        first: &mut SharedRunAt<'_>,
        second: &mut SharedRunAt<'_>,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>, ModelError> {
        let (width, height) = (300, 190);
        let image = vec![1.0_f32; width * height];
        infer_planes(
            Runs::Two([first, second], Split::new(8).unwrap()),
            &StackedPlanes {
                data: &image,
                count: 1,
                width,
                height,
            },
            1,
            width,
            height,
            &TILING,
            1.0,
            stop,
            &mut |_, _| {},
        )
    }

    #[test]
    fn an_engine_s_failure_ends_a_shared_run_with_its_error() {
        let mut first = |_: &[f32], _: (usize, usize), out: &mut [f32]| {
            out.fill(0.0);
            Ok(())
        };
        let mut runs = 0;
        let mut second = |_: &[f32], _: (usize, usize), out: &mut [f32]| {
            runs += 1;
            if runs == 3 {
                return Err(ModelError::Runtime("the engine went away".to_string()));
            }
            out.fill(0.0);
            Ok(())
        };
        let result = shared_run(&mut first, &mut second, &|| false);
        assert!(
            matches!(&result, Err(ModelError::Runtime(message)) if message == "the engine went away"),
            "{result:?}"
        );
        let mut broken = |_: &[f32], _: (usize, usize), out: &mut [f32]| {
            out.fill(f32::NAN);
            Ok(())
        };
        let result = shared_run(&mut first, &mut broken, &|| false);
        assert!(
            matches!(result, Err(ModelError::NonFiniteOutput { .. })),
            "{result:?}"
        );
    }

    #[test]
    fn a_cancel_stops_a_shared_run_and_both_engines() {
        let asked = std::sync::atomic::AtomicUsize::new(0);
        let stop = || asked.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 5;
        let tiles = std::sync::atomic::AtomicUsize::new(0);
        let engine = || {
            |_: &[f32], _: (usize, usize), out: &mut [f32]| {
                tiles.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                out.fill(0.0);
                Ok(())
            }
        };
        let (mut first, mut second) = (engine(), engine());
        let result = shared_run(&mut first, &mut second, &stop);
        assert!(matches!(result, Err(ModelError::Cancelled)), "{result:?}");
        // Each engine may have run up to its queue's length past the blend.
        let run = tiles.load(std::sync::atomic::Ordering::Relaxed);
        assert!(run < TILING.tiles(300, 190).unwrap(), "{run} tiles ran");
    }

    std::thread_local! {
        /// The time on this thread by [`thread_clock`], which a test's tiles
        /// move on by what they cost.
        static THREAD_TIME: std::cell::Cell<std::time::Duration> =
            const { std::cell::Cell::new(std::time::Duration::ZERO) };
    }

    fn thread_clock() -> std::time::Duration {
        THREAD_TIME.with(std::cell::Cell::get)
    }

    #[test]
    fn sessions_of_two_engines_measure_a_split_and_run_both() {
        // Each engine's tile costs its session's seconds on the clock of the
        // thread it runs on, so the split it measures is exact.
        let mut sessions = Sessions::timed_by(
            vec![0.1_f64, 0.3],
            &|seconds: &mut f64| {
                THREAD_TIME.with(|time| {
                    time.set(time.get() + std::time::Duration::from_secs_f64(*seconds))
                });
                Ok(())
            },
            thread_clock,
        )
        .unwrap();
        let Sessions::Two(_, split) = &sessions else {
            panic!("two sessions open as two");
        };
        // The first is three times as fast, so takes three tiles in four.
        assert_eq!(*split, Split::new(12).unwrap());
        let (width, height) = (300, 190);
        let image = vec![1.0_f32; width * height];
        let blended = sessions.runs(
            &|seconds, planes, _, out| {
                out.copy_from_slice(planes);
                out.iter_mut().for_each(|value| *value += *seconds as f32);
                Ok(())
            },
            |runs| {
                infer_at(
                    runs,
                    &image,
                    1,
                    width,
                    height,
                    &TILING,
                    1.0,
                    &|| false,
                    &mut |_, _| {},
                )
            },
        );
        assert!(blended.unwrap().iter().all(|&value| value > 1.0));
        assert!(Sessions::of(vec![1.0_f64; 3], &|_: &mut f64| Ok(())).is_err());
        assert!(matches!(
            Sessions::of(vec![1.0_f64], &|_: &mut f64| Ok(())),
            Ok(Sessions::One(_))
        ));
    }
}
