//! The galaxies moved out of a starless image, for a caller that keeps less
//! than all of them there.
//!
//! The network gives them as a layer, and sees no further than its reach,
//! about 100 px. A galaxy it can see whole it gives whole; of one far larger
//! it gives the nucleus and some knots, and leaves the arms as it would a
//! nebula's. So a galaxy whose outline is larger than the reach is not taken
//! from the layer: all that stands over the sky about it is moved, as one
//! piece ([`moved_galaxies`]). Where its sky cannot be seen, because it fills
//! the image, it stays in the starless image whole. And a piece of the layer
//! far longer than the reach, which no outline explains, stays there too,
//! with the pieces near it.
//!
//! The layer may hold more light than the starless image does, most often
//! where it takes a star that the network also takes as one. Moving it all
//! would dig a hole under the sky, so what is moved stops at the sky
//! ([`leave_sky`]).
//!
//! Nothing here runs when every galaxy is kept.

use crate::starless_fit::GalaxyEllipse;
use crate::stats::median_f32;
use rayon::prelude::*;

/// The side, in pixels, of the cells the sky and the layer's pieces are read
/// in.
const CELL: usize = 16;
/// A large galaxy is moved whole out to this many times its outline, which a
/// catalogue draws where the galaxy is as faint as an old plate showed it,
/// and by less and less out to [`EDGE`] times.
const WHOLE: f64 = 1.1;
const EDGE: f64 = 1.4;
/// The sky about it is read from [`EDGE`] times its outline to this many.
const SKY: f64 = 1.75;
/// An outline's shorter axis counts as at least this share of the longer:
/// a galaxy seen edge-on is thicker than its outline in a deep image.
const THINNEST: f64 = 1.0 / 3.0;
/// The share of that sky, and the cells of it, the image must show.
const SKY_SEEN: f64 = 0.5;
const SKY_CELLS: usize = 16;
/// Another galaxy's light is left out of the sky this far out of its outline.
const OTHERS: f64 = 1.5;
/// A cell of sky is the median of the cells this far about it.
const SKY_SMOOTH: usize = 3;
/// Half the sides of the boxes that part an image's fine detail from its
/// smooth light (three in turn), and that read the fine detail's strength.
const FINE: usize = 4;
const LOCAL: usize = 8;
/// The sky's coarse noise is read from places this far apart, in pixels, and
/// counts as at most this many times what its fine noise alone would leave.
const APART: usize = 16;
const COARSEST: f32 = 2.0;
/// The layer holds a galaxy in a cell it fills to this much of the noise.
const HELD: f32 = 0.5;
/// A piece of the layer longer than this many times the network's reach is
/// not a galaxy it saw whole.
const LONGEST: usize = 3;
/// Moving a galaxy digs a hole where it leaves less than the sky by more
/// than this many times the noise, and the hole reaches this many pixels on
/// about it, where it leaves less by [`DUG_ABOUT`] times.
const DUG: f32 = 4.0;
const DUG_REACH: usize = 3;
const DUG_ABOUT: f32 = 1.5;
/// A median of absolute deviations as a standard deviation.
const DEVIATION: f32 = 1.4826;

/// One channel's starless image and the galaxies' layer within it, each
/// `width` × `height` and NaN where nothing covers a pixel.
#[derive(Clone, Copy)]
pub(crate) struct Galaxies<'a> {
    pub(crate) starless: &'a [f32],
    pub(crate) layer: &'a [f32],
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// The channel's noise: its noise map's median.
    pub(crate) noise: f32,
    /// How far the network sees, in pixels.
    pub(crate) reach: usize,
    /// Which channel it is, so each draws noise of its own.
    pub(crate) channel: usize,
}

/// The galaxies' light to move out of the starless image: the network's
/// layer, with the galaxies of `outlines` larger than its reach whole.
pub(crate) fn moved_galaxies(image: &Galaxies<'_>, outlines: &[GalaxyEllipse]) -> Vec<f32> {
    let mut out = image.layer.to_vec();
    let finite = |galaxy: &GalaxyEllipse| {
        [
            galaxy.x,
            galaxy.y,
            galaxy.semi_major,
            galaxy.semi_minor,
            galaxy.angle_deg,
        ]
        .iter()
        .all(|value| value.is_finite())
    };
    let (large, others): (Vec<GalaxyEllipse>, Vec<GalaxyEllipse>) = outlines
        .iter()
        .copied()
        .filter(finite)
        .partition(|galaxy| galaxy.semi_major > image.reach as f64);
    leave_pieces(image, &large, &mut out);
    for group in grouped(&large) {
        take_whole(image, &group, &others, &mut out);
    }
    leave_sky(image, &mut out);
    out
}

/// How far out `(x, y)` lies in the galaxy of `group` it lies deepest in.
fn radius(group: &[GalaxyEllipse], x: f64, y: f64) -> f64 {
    group
        .iter()
        .map(|galaxy| galaxy.radius(x, y, THINNEST * galaxy.semi_major))
        .fold(f64::INFINITY, f64::min)
}

/// How much of what stands over the sky at `radius` is moved: all of it out
/// to [`WHOLE`], none past [`EDGE`].
fn moved_share(radius: f64) -> f32 {
    if radius <= WHOLE {
        1.0
    } else if radius < EDGE {
        let along = (radius - WHOLE) / (EDGE - WHOLE);
        (0.5 * (1.0 + (std::f64::consts::PI * along).cos())) as f32
    } else {
        0.0
    }
}

/// `galaxies` in groups whose skies meet, each to be moved as one.
fn grouped(galaxies: &[GalaxyEllipse]) -> Vec<Vec<GalaxyEllipse>> {
    let mut groups: Vec<Vec<GalaxyEllipse>> = Vec::new();
    for &galaxy in galaxies {
        let meets = |other: &GalaxyEllipse| {
            (galaxy.x - other.x).hypot(galaxy.y - other.y)
                < SKY * (galaxy.semi_major + other.semi_major)
        };
        let (met, apart): (Vec<_>, Vec<_>) = groups
            .into_iter()
            .partition(|group| group.iter().any(meets));
        groups = apart;
        let mut joined: Vec<GalaxyEllipse> = met.into_iter().flatten().collect();
        joined.push(galaxy);
        groups.push(joined);
    }
    groups
}

/// The pixels `times` out of the outlines of `group`, as the first and past
/// the last along x and along y, off the image or on it.
fn bounds(group: &[GalaxyEllipse], times: f64) -> [(isize, isize); 2] {
    let along = |middle: fn(&GalaxyEllipse) -> f64| {
        let (low, high) =
            group
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), galaxy| {
                    let reach = times * galaxy.semi_major;
                    (
                        low.min(middle(galaxy) - reach),
                        high.max(middle(galaxy) + reach),
                    )
                });
        (low.floor() as isize, high.ceil() as isize + 1)
    };
    [along(|galaxy| galaxy.x), along(|galaxy| galaxy.y)]
}

/// `(first, past)` held to an image of `length` pixels.
fn clipped((first, past): (isize, isize), length: usize) -> std::ops::Range<usize> {
    let held = |at: isize| at.clamp(0, length as isize) as usize;
    held(first)..held(past)
}

/// The finite pixels of `plane` in the cell of column `column` and row `row`,
/// when they are more than half of the cell's on the image.
fn cell_pixels(
    plane: &[f32],
    width: usize,
    height: usize,
    column: usize,
    row: usize,
) -> Option<Vec<f32>> {
    let (xs, ys) = (
        column * CELL..((column + 1) * CELL).min(width),
        row * CELL..((row + 1) * CELL).min(height),
    );
    let held = xs.len() * ys.len();
    let pixels: Vec<f32> = ys
        .flat_map(|y| {
            plane[y * width + xs.start..y * width + xs.end]
                .iter()
                .copied()
        })
        .filter(|value| value.is_finite())
        .collect();
    (2 * pixels.len() > held).then_some(pixels)
}

/// The sky over a block of an image's cells, whose first is `column`, `row`.
struct CellSky {
    column: usize,
    row: usize,
    columns: usize,
    rows: usize,
    values: Vec<f32>,
}

impl CellSky {
    /// The sky at the pixel `x`, `y`, between the middles of the four cells
    /// about it.
    fn at(&self, x: usize, y: usize) -> f32 {
        interpolated(
            &self.values,
            self.columns,
            self.rows,
            (x as f32 + 0.5) / CELL as f32 - 0.5 - self.column as f32,
            (y as f32 + 0.5) / CELL as f32 - 0.5 - self.row as f32,
        )
    }
}

/// `cells`, `columns` × `rows`, read at `x`, `y` in cells from the first's
/// middle, the outermost reaching on past the edge.
fn interpolated(cells: &[f32], columns: usize, rows: usize, x: f32, y: f32) -> f32 {
    let (x, y) = (
        x.clamp(0.0, (columns - 1) as f32),
        y.clamp(0.0, (rows - 1) as f32),
    );
    let (left, top) = (x as usize, y as usize);
    let (right, bottom) = ((left + 1).min(columns - 1), (top + 1).min(rows - 1));
    let (across, down) = (x - left as f32, y - top as f32);
    let line = |row: usize| {
        cells[row * columns + left] * (1.0 - across) + cells[row * columns + right] * across
    };
    line(top) * (1.0 - down) + line(bottom) * down
}

/// The sky under a large galaxy of `group`: what the ring about it shows,
/// carried across it as a stretched skin would be, so it meets the sky on
/// every side. None where too little of the ring is on the image to know it.
fn sky_under(
    image: &Galaxies<'_>,
    group: &[GalaxyEllipse],
    others: &[GalaxyEllipse],
) -> Option<CellSky> {
    let &Galaxies {
        starless,
        width,
        height,
        noise,
        ..
    } = image;
    let cell = CELL as isize;
    let [across, down] = bounds(group, SKY)
        .map(|(first, past)| (first.div_euclid(cell), (past - 1).div_euclid(cell) + 1));
    let (columns, rows) = (
        clipped(across, width.div_ceil(CELL)),
        clipped(down, height.div_ceil(CELL)),
    );
    if columns.is_empty() || rows.is_empty() {
        return None;
    }
    let middle = |index: isize| (index as f64 + 0.5) * CELL as f64 - 0.5;
    let in_ring = |column: isize, row: isize| {
        let radius = radius(group, middle(column), middle(row));
        radius > EDGE && radius <= SKY
    };
    let ring: usize = (down.0..down.1)
        .into_par_iter()
        .map(|row| {
            (across.0..across.1)
                .filter(|&column| in_ring(column, row))
                .count()
        })
        .sum();

    // Cells another galaxy lights tell nothing of the sky.
    let mut lit = vec![false; columns.len() * rows.len()];
    for other in others {
        let [xs, ys] = bounds(&[*other], OTHERS);
        let (xs, ys) = (clipped(xs, width), clipped(ys, height));
        for row in rows.start.max(ys.start / CELL)..rows.end.min(ys.end.div_ceil(CELL)) {
            for column in columns.start.max(xs.start / CELL)..columns.end.min(xs.end.div_ceil(CELL))
            {
                lit[(row - rows.start) * columns.len() + column - columns.start] = true;
            }
        }
    }
    let read: Vec<Option<f32>> = (0..lit.len())
        .into_par_iter()
        .map(|index| {
            let (column, row) = (
                columns.start + index % columns.len(),
                rows.start + index / columns.len(),
            );
            if lit[index] || !in_ring(column as isize, row as isize) {
                return None;
            }
            median_f32(&mut cell_pixels(starless, width, height, column, row)?)
        })
        .collect();
    let seen = read.iter().flatten().count();
    if seen < SKY_CELLS || (seen as f64) < SKY_SEEN * ring as f64 {
        return None;
    }
    let known = middled(&read, columns.len(), rows.len());
    let values = stretched(&known, columns.len(), rows.len(), 1e-3 * noise);
    Some(CellSky {
        column: columns.start,
        row: rows.start,
        columns: columns.len(),
        rows: rows.len(),
        values,
    })
}

/// `read` cells, `columns` × `rows`, each the median of those about it: a
/// star's remains or a faint galaxy in one cell is not the sky's.
fn middled(read: &[Option<f32>], columns: usize, rows: usize) -> Vec<Option<f32>> {
    (0..read.len())
        .into_par_iter()
        .map(|index| {
            read[index]?;
            let (column, row) = (index % columns, index / columns);
            let mut about: Vec<f32> = (row.saturating_sub(SKY_SMOOTH)
                ..(row + SKY_SMOOTH + 1).min(rows))
                .flat_map(|y| {
                    (column.saturating_sub(SKY_SMOOTH)..(column + SKY_SMOOTH + 1).min(columns))
                        .map(move |x| (x, y))
                })
                .filter_map(|(x, y)| read[y * columns + x])
                .collect();
            median_f32(&mut about)
        })
        .collect()
}

/// `known` cells, `columns` × `rows`, with the rest each the mean of those
/// beside it, as a skin stretched over the known ones and free at the edges
/// lies; worked out until nothing moves by `still`.
fn stretched(known: &[Option<f32>], columns: usize, rows: usize, still: f32) -> Vec<f32> {
    let count = known.iter().flatten().count().max(1);
    let mean = known
        .iter()
        .flatten()
        .map(|&value| f64::from(value))
        .sum::<f64>()
        / count as f64;
    let mut values: Vec<f64> = known
        .iter()
        .map(|value| value.map_or(mean, f64::from))
        .collect();
    let pull = 2.0 / (1.0 + std::f64::consts::PI / columns.max(rows) as f64);
    for _ in 0..5000 {
        let mut most = 0.0_f64;
        for row in 0..rows {
            for column in 0..columns {
                let index = row * columns + column;
                if known[index].is_some() {
                    continue;
                }
                let (mut sum, mut beside) = (0.0, 0.0);
                if column > 0 {
                    sum += values[index - 1];
                    beside += 1.0;
                }
                if column + 1 < columns {
                    sum += values[index + 1];
                    beside += 1.0;
                }
                if row > 0 {
                    sum += values[index - columns];
                    beside += 1.0;
                }
                if row + 1 < rows {
                    sum += values[index + columns];
                    beside += 1.0;
                }
                if beside == 0.0 {
                    continue;
                }
                let change = pull * (sum / beside - values[index]);
                values[index] += change;
                most = most.max(change.abs());
            }
        }
        if most < f64::from(still) {
            break;
        }
    }
    values.into_iter().map(|value| value as f32).collect()
}

/// Put all of `group`'s light in `out`, in place of what the network's layer
/// holds of it: what the starless image holds over the sky about it, less
/// noise like the sky's, which stays. None of it where that sky cannot be
/// seen, and the galaxies then stay in the starless image.
fn take_whole(
    image: &Galaxies<'_>,
    group: &[GalaxyEllipse],
    others: &[GalaxyEllipse],
    out: &mut [f32],
) {
    let &Galaxies {
        starless,
        width,
        height,
        noise,
        channel,
        ..
    } = image;
    let [xs, ys] = bounds(group, EDGE);
    let (xs, ys) = (clipped(xs, width), clipped(ys, height));
    if xs.is_empty() || ys.is_empty() {
        return;
    }
    let (across, down) = (xs.len(), ys.len());
    let sky = sky_under(image, group, others);
    let radii: Vec<f32> = (0..across * down)
        .into_par_iter()
        .map(|index| {
            let (x, y) = (xs.start + index % across, ys.start + index / across);
            radius(group, x as f64, y as f64) as f32
        })
        .collect();
    let share = |index: usize| moved_share(f64::from(radii[index]));
    let Some(sky) = sky else {
        out[ys.start * width..ys.end * width]
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(row, line)| {
                for (column, value) in line[xs.clone()].iter_mut().enumerate() {
                    *value *= 1.0 - share(row * across + column);
                }
            });
        return;
    };

    let over: Vec<f32> = (0..across * down)
        .into_par_iter()
        .map(|index| {
            let (x, y) = (xs.start + index % across, ys.start + index / across);
            let value = starless[y * width + x] - sky.at(x, y);
            if value.is_finite() { value } else { 0.0 }
        })
        .collect();
    let parted = |plane: &[f32]| {
        let mut smooth = box_mean(plane, across, down, FINE);
        for _ in 0..2 {
            smooth = box_mean(&smooth, across, down, FINE);
        }
        let fine: Vec<f32> = plane
            .par_iter()
            .zip(smooth.par_iter())
            .map(|(value, smooth)| value - smooth)
            .collect();
        (smooth, fine)
    };
    let (smooth, fine) = parted(&over);
    let is_sky = |index: usize| {
        let (x, y) = (xs.start + index % across, ys.start + index / across);
        (EDGE..=SKY).contains(&f64::from(radii[index])) && starless[y * width + x].is_finite()
    };
    let (level, beside) = sky_noise(&fine, across, &is_sky).unwrap_or((noise, 0.0));
    // Noise made as strong as the sky's, its fine part and its coarse.
    let (made_coarse, made_fine) =
        parted(&made_noise(xs.clone(), ys.clone(), width, channel, beside));
    let (of_coarse, of_fine) = (root_mean_square(&made_coarse), root_mean_square(&made_fine));
    let fine_unit = level / of_fine.max(f32::MIN_POSITIVE);
    let alike = fine_unit * of_coarse;
    let coarse =
        coarse_noise(&smooth, across, &is_sky).map_or(alike, |coarse| coarse.min(COARSEST * alike));
    let coarse_unit = coarse / of_coarse.max(f32::MIN_POSITIVE);
    let strength = {
        let squares: Vec<f32> = fine.par_iter().map(|value| value * value).collect();
        box_mean(&squares, across, down, LOCAL)
    };
    out[ys.start * width..ys.end * width]
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(row, line)| {
            for (column, value) in line[xs.clone()].iter_mut().enumerate() {
                let index = row * across + column;
                let share = share(index);
                if share == 0.0 || value.is_nan() {
                    continue;
                }
                // The image's own fine noise where it is the sky's, and noise
                // made like it where the galaxy's detail or its light hides
                // it. The coarse noise goes with the galaxy's light, which it
                // cannot be told from, so that is made all over.
                let detail = (1.2 * level / strength[index].sqrt().max(f32::MIN_POSITIVE))
                    .min(1.0)
                    .powi(4);
                let bright = ((smooth[index].abs() / level.max(f32::MIN_POSITIVE) - 0.5) / 1.5)
                    .clamp(0.0, 1.0);
                let own = detail.min(1.0 - bright);
                let left = own * fine[index]
                    + (1.0 - own * own).sqrt() * fine_unit * made_fine[index]
                    + coarse_unit * made_coarse[index];
                *value = share * (over[index] - left) + (1.0 - share) * *value;
            }
        });
}

/// The sky's fine noise and how alike it is in pixels side by side, from the
/// places `is_sky` names; None where they are too few to tell.
fn sky_noise(
    fine: &[f32],
    width: usize,
    is_sky: &(dyn Fn(usize) -> bool + Sync),
) -> Option<(f32, f32)> {
    let mut sizes: Vec<f32> = fine
        .par_iter()
        .enumerate()
        .filter(|&(index, _)| is_sky(index))
        .map(|(_, value)| value.abs())
        .collect();
    if sizes.len() < 1000 {
        return None;
    }
    let level = DEVIATION * median_f32(&mut sizes)?;
    if !(level.is_finite() && level > 0.0) {
        return None;
    }
    let quiet = |index: usize| is_sky(index) && fine[index].abs() < 4.0 * level;
    let (shared, own) = (0..fine.len())
        .into_par_iter()
        .filter(|&index| (index + 1) % width != 0 && quiet(index) && quiet(index + 1))
        .map(|index| {
            let (here, next) = (f64::from(fine[index]), f64::from(fine[index + 1]));
            (here * next, here * here)
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    let alike = if own > 0.0 { shared / own } else { 0.0 };
    Some((level, alike as f32))
}

/// The sky's coarse noise, from how far `smooth` is at places `is_sky` names
/// from the middle of those [`APART`] pixels to each side, which a slope in
/// the sky does not change; None where they are too few to tell.
fn coarse_noise(
    smooth: &[f32],
    width: usize,
    is_sky: &(dyn Fn(usize) -> bool + Sync),
) -> Option<f32> {
    let mut sizes: Vec<f32> = (0..smooth.len())
        .into_par_iter()
        .filter(|&index| {
            index % width + 2 * APART < width && (0..3).all(|step| is_sky(index + step * APART))
        })
        .map(|index| {
            let [first, middle, last] = [0, 1, 2].map(|step| smooth[index + step * APART]);
            (first - 2.0 * middle + last).abs()
        })
        .collect();
    if sizes.len() < 1000 {
        return None;
    }
    let coarse = DEVIATION * median_f32(&mut sizes)? / 6.0_f32.sqrt();
    coarse.is_finite().then_some(coarse)
}

fn root_mean_square(plane: &[f32]) -> f32 {
    let sum: f64 = plane
        .par_iter()
        .map(|&value| f64::from(value).powi(2))
        .sum();
    (sum / plane.len().max(1) as f64).sqrt() as f32
}

/// Normal noise of unit strength over a block of an image `width` pixels
/// wide, as alike in pixels side by side as `beside`, the same each time.
fn made_noise(
    xs: std::ops::Range<usize>,
    ys: std::ops::Range<usize>,
    width: usize,
    channel: usize,
    beside: f32,
) -> Vec<f32> {
    let (across, down) = (xs.len(), ys.len());
    let drawn: Vec<f32> = (0..across * down)
        .into_par_iter()
        .map(|index| {
            let at = (ys.start + index / across) * width + xs.start + index % across;
            normal(at as u64, channel as u64)
        })
        .collect();
    // Each pixel mixed with `c` of those beside it, along x and then y, makes
    // neighbours alike by 2c / (1 + 2c²).
    let alike = f64::from(beside).clamp(0.0, 0.7);
    if alike < 0.01 {
        return drawn;
    }
    let mix = ((1.0 - (1.0 - 2.0 * alike * alike).sqrt()) / (2.0 * alike)) as f32;
    let unit = 1.0 / (1.0 + 2.0 * mix * mix).sqrt();
    let mixed = |plane: &[f32],
                 step: usize,
                 first: &(dyn Fn(usize) -> bool + Sync),
                 last: &(dyn Fn(usize) -> bool + Sync)| {
        (0..plane.len())
            .into_par_iter()
            .map(|index| {
                let before = plane[if first(index) { index } else { index - step }];
                let after = plane[if last(index) { index } else { index + step }];
                unit * (plane[index] + mix * (before + after))
            })
            .collect::<Vec<f32>>()
    };
    let along = mixed(&drawn, 1, &|index| index % across == 0, &|index| {
        (index + 1) % across == 0
    });
    mixed(&along, across, &|index| index < across, &|index| {
        index + across >= across * down
    })
}

/// A normal draw that depends on `at` and `stream` alone.
fn normal(at: u64, stream: u64) -> f32 {
    let mixed = |value: u64| {
        let mut z = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let even = |value: u64| ((value >> 11) as f64 + 0.5) / (1_u64 << 53) as f64;
    let first = mixed(at ^ (stream << 56));
    let (radius, turn) = (even(first), even(mixed(first)));
    ((-2.0 * radius.ln()).sqrt() * (std::f64::consts::TAU * turn).cos()) as f32
}

/// The mean of `plane`, `width` × `height`, over a square `half` pixels to
/// each side of every pixel, the plane's edges carried on.
fn box_mean(plane: &[f32], width: usize, height: usize, half: usize) -> Vec<f32> {
    let side = (2 * half + 1) as f64;
    let mut along = vec![0.0_f32; plane.len()];
    along
        .par_chunks_mut(width)
        .zip(plane.par_chunks(width))
        .for_each(|(out, line)| {
            let at = |x: isize| f64::from(line[x.clamp(0, width as isize - 1) as usize]);
            let half = half as isize;
            let mut sum: f64 = (-half..=half).map(at).sum();
            for (x, value) in out.iter_mut().enumerate() {
                *value = (sum / side) as f32;
                let x = x as isize;
                sum += at(x + half + 1) - at(x - half);
            }
        });
    let line = |y: isize| {
        let y = y.clamp(0, height as isize - 1) as usize;
        &along[y * width..(y + 1) * width]
    };
    let mut out = vec![0.0_f32; plane.len()];
    // In bands, so that columns are summed side by side.
    let band = height.div_ceil(rayon::current_num_threads()).max(1);
    out.par_chunks_mut(band * width)
        .enumerate()
        .for_each(|(index, out)| {
            let (first, half) = ((index * band) as isize, half as isize);
            let mut sums = vec![0.0_f64; width];
            for y in first - half..=first + half {
                for (sum, &value) in sums.iter_mut().zip(line(y)) {
                    *sum += f64::from(value);
                }
            }
            for (row, out) in out.chunks_mut(width).enumerate() {
                let y = first + row as isize;
                let (next, last) = (line(y + half + 1), line(y - half));
                for x in 0..width {
                    out[x] = (sums[x] / side) as f32;
                    sums[x] += f64::from(next[x]) - f64::from(last[x]);
                }
            }
        });
    out
}

/// Take out of `out` each piece of the network's layer too long for it to
/// have seen whole, and the pieces as near it as it is wide, the same
/// galaxy's knots and arms, so that the galaxy stays in the starless image
/// undivided. The pieces about `large` galaxies are theirs, and are left to
/// [`take_whole`].
fn leave_pieces(image: &Galaxies<'_>, large: &[GalaxyEllipse], out: &mut [f32]) {
    let &Galaxies {
        layer,
        width,
        height,
        noise,
        reach,
        ..
    } = image;
    let (columns, rows) = (width.div_ceil(CELL), height.div_ceil(CELL));
    let middle = |index: usize| (index as f64 + 0.5) * CELL as f64 - 0.5;
    let theirs = |column: usize, row: usize| {
        !large.is_empty() && radius(large, middle(column), middle(row)) < EDGE
    };
    let held: Vec<bool> = (0..columns * rows)
        .into_par_iter()
        .map(|index| {
            let (column, row) = (index % columns, index / columns);
            cell_pixels(layer, width, height, column, row).is_some_and(|pixels| {
                pixels.iter().sum::<f32>() > HELD * noise * pixels.len() as f32
            }) && !theirs(column, row)
        })
        .collect();
    let pieces = pieces(&held, columns, rows);
    let mut boxes = Vec::new();
    for piece in &pieces {
        let extent = |of: fn(usize, usize) -> usize| {
            piece
                .iter()
                .map(|&index| of(index, columns))
                .fold((usize::MAX, 0), |(low, high), at| {
                    (low.min(at), high.max(at))
                })
        };
        let (across, down) = (
            extent(|index, columns| index % columns),
            extent(|index, columns| index / columns),
        );
        let (wide, tall) = (across.1 - across.0 + 1, down.1 - down.0 + 1);
        if wide.max(tall) * CELL > LONGEST * reach {
            let near = wide.min(tall);
            let about = |(low, high): (usize, usize)| low.saturating_sub(near)..high + near + 1;
            boxes.push((about(across), about(down)));
        }
    }
    if boxes.is_empty() {
        return;
    }
    let mut stays = vec![false; columns * rows];
    for piece in pieces {
        let near = piece.iter().any(|&index| {
            boxes.iter().any(|(across, down)| {
                across.contains(&(index % columns)) && down.contains(&(index / columns))
            })
        });
        if near {
            for index in piece {
                stays[index] = true;
            }
        }
    }
    // Whole over every cell that stays, and gone a cell past it.
    let shares: Vec<f32> = (0..columns * rows)
        .map(|index| {
            let near = beside(index, columns, rows).any(|other| stays[other]);
            f32::from(u8::from(stays[index] || near))
        })
        .collect();
    out.par_chunks_mut(width).enumerate().for_each(|(y, line)| {
        for (x, value) in line.iter_mut().enumerate() {
            let at = |pixel: usize| (pixel as f32 + 0.5) / CELL as f32 - 0.5;
            *value *= 1.0 - interpolated(&shares, columns, rows, at(x), at(y));
        }
    });
}

/// Hold `out`, the galaxies' light to move, to what leaves the sky: where
/// moving it would dig a hole in the starless image, it is cut back to leave
/// the sky there, with noise as strong as the image's. A place where the
/// starless image is as dark before anything is moved is not a hole.
fn leave_sky(image: &Galaxies<'_>, out: &mut [f32]) {
    let &Galaxies {
        starless,
        width,
        height,
        noise,
        channel,
        ..
    } = image;
    let left: Vec<f32> = starless
        .par_iter()
        .zip(out.par_iter())
        .map(|(value, moved)| value - moved)
        .collect();
    let (columns, rows) = (width.div_ceil(CELL), height.div_ceil(CELL));
    let read: Vec<Option<f32>> = (0..columns * rows)
        .into_par_iter()
        .map(|index| {
            let (column, row) = (index % columns, index / columns);
            median_f32(&mut cell_pixels(&left, width, height, column, row)?)
        })
        .collect();
    let sky = CellSky {
        column: 0,
        row: 0,
        columns,
        rows,
        // A pixel by cells that show no sky is compared with none.
        values: middled(&read, columns, rows)
            .into_iter()
            .map(|value| value.unwrap_or(f32::NAN))
            .collect(),
    };
    let dug: Vec<f32> = (0..left.len())
        .into_par_iter()
        .map(|index| {
            // Most of an image holds no galaxy.
            if !(out[index] > 0.0 && left[index].is_finite()) {
                return 0.0;
            }
            let floor = sky.at(index % width, index / width) - DUG * noise;
            f32::from(u8::from(left[index] < floor && starless[index] >= floor))
        })
        .collect();
    if dug.par_iter().all(|&value| value == 0.0) {
        return;
    }
    // Over 0 in reach of a hole's pixel, and far over a sum's rounding.
    let about = box_mean(&dug, width, height, DUG_REACH);
    out.par_iter_mut().enumerate().for_each(|(index, moved)| {
        if !(about[index] > 1e-3 && *moved > 0.0) {
            return;
        }
        let sky = sky.at(index % width, index / width);
        if left[index] < sky - DUG_ABOUT * noise {
            let kept = sky + noise * normal(index as u64, channel as u64);
            *moved = (starless[index] - kept).clamp(0.0, *moved);
        }
    });
}

/// The cells beside `index`, corners too.
fn beside(index: usize, columns: usize, rows: usize) -> impl Iterator<Item = usize> {
    let (column, row) = (index % columns, index / columns);
    (row.saturating_sub(1)..(row + 2).min(rows))
        .flat_map(move |y| {
            (column.saturating_sub(1)..(column + 2).min(columns)).map(move |x| y * columns + x)
        })
        .filter(move |&other| other != index)
}

/// The cells set in `cells`, in pieces that touch.
fn pieces(cells: &[bool], columns: usize, rows: usize) -> Vec<Vec<usize>> {
    let mut met = vec![false; cells.len()];
    let mut found = Vec::new();
    for first in 0..cells.len() {
        if !cells[first] || met[first] {
            continue;
        }
        met[first] = true;
        let (mut piece, mut next) = (vec![first], 0);
        while next < piece.len() {
            for other in beside(piece[next], columns, rows) {
                if cells[other] && !met[other] {
                    met[other] = true;
                    piece.push(other);
                }
            }
            next += 1;
        }
        found.push(piece);
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 900;
    const HEIGHT: usize = 800;
    const NOISE: f32 = 1.0;
    const REACH: usize = 40;
    const LARGE: GalaxyEllipse = GalaxyEllipse {
        x: 430.0,
        y: 390.0,
        semi_major: 200.0,
        semi_minor: 150.0,
        angle_deg: 25.0,
    };
    const SMALL: (usize, usize) = (820, 60);

    fn sky(x: usize, y: usize) -> f32 {
        100.0 + 0.01 * x as f32 - 0.02 * y as f32
    }

    /// The large galaxy's light at a pixel: a disc with a knotted pattern.
    fn light(x: usize, y: usize) -> f32 {
        let out = LARGE.radius(x as f64, y as f64, 1.0) as f32;
        let knots = 1.0 + 0.4 * (x as f32 * 0.4).sin() * (y as f32 * 0.3).cos();
        120.0 * (-6.0 * out).exp() * knots
    }

    fn small(x: usize, y: usize) -> f32 {
        let (dx, dy) = (x as f32 - SMALL.0 as f32, y as f32 - SMALL.1 as f32);
        30.0 * (-(dx * dx + dy * dy) / 50.0).exp()
    }

    fn filled(value: impl Fn(usize, usize) -> f32) -> Vec<f32> {
        (0..WIDTH * HEIGHT)
            .map(|index| value(index % WIDTH, index / WIDTH))
            .collect()
    }

    /// A starless image of the two galaxies, with a corner nothing covers,
    /// and the layer a network gives of them: the small one whole, and of
    /// the large one its middle and an arm.
    fn scene() -> (Vec<f32>, Vec<f32>) {
        let covered = |x: usize, y: usize| x > 4 || y > 4;
        let starless = filled(|x, y| {
            if !covered(x, y) {
                return f32::NAN;
            }
            let noise = NOISE * normal((y * WIDTH + x) as u64, 7);
            sky(x, y) + light(x, y) + small(x, y) + noise
        });
        let layer = filled(|x, y| {
            if !covered(x, y) {
                return f32::NAN;
            }
            let out = LARGE.radius(x as f64, y as f64, 1.0);
            let arm = (380..392).contains(&y) && (300..620).contains(&x);
            let part = if out < 0.25 || arm { light(x, y) } else { 0.0 };
            part + small(x, y)
        });
        (starless, layer)
    }

    fn image<'a>(starless: &'a [f32], layer: &'a [f32]) -> Galaxies<'a> {
        Galaxies {
            starless,
            layer,
            width: WIDTH,
            height: HEIGHT,
            noise: NOISE,
            reach: REACH,
            channel: 0,
        }
    }

    /// The root mean square of `value` over the pixels `within` names.
    fn rms(value: impl Fn(usize) -> f32, within: impl Fn(usize, usize) -> bool) -> f32 {
        let (mut sum, mut count) = (0.0_f64, 0.0_f64);
        for index in 0..WIDTH * HEIGHT {
            if within(index % WIDTH, index / WIDTH) {
                sum += f64::from(value(index)).powi(2);
                count += 1.0;
            }
        }
        (sum / count).sqrt() as f32
    }

    fn inside(x: usize, y: usize) -> bool {
        LARGE.radius(x as f64, y as f64, 1.0) <= 1.0
    }

    fn about_small(x: usize, y: usize) -> bool {
        x.abs_diff(SMALL.0) < 30 && y.abs_diff(SMALL.1) < 30
    }

    #[test]
    fn a_galaxy_larger_than_the_networks_reach_is_moved_whole() {
        let (starless, layer) = scene();
        let moved = moved_galaxies(&image(&starless, &layer), &[LARGE]);
        // What is left under it is the sky, with noise like the sky's.
        let left =
            |index: usize| starless[index] - moved[index] - sky(index % WIDTH, index / WIDTH);
        let under = rms(left, inside);
        assert!((0.8..1.2).contains(&under), "{under}");
        // No smooth trace of the galaxy, its middle least of all.
        let trace = {
            let plane: Vec<f32> = (0..starless.len())
                .map(|index| {
                    if left(index).is_finite() {
                        left(index)
                    } else {
                        0.0
                    }
                })
                .collect();
            box_mean(&plane, WIDTH, HEIGHT, 8)
        };
        let worst = (0..trace.len())
            .filter(|index| inside(index % WIDTH, index / WIDTH))
            .map(|index| trace[index].abs())
            .fold(0.0, f32::max);
        assert!(worst < 0.6 * NOISE, "{worst}");
        // Its sky is as rough as the sky past it at that scale too, both
        // where the image's own noise is left and where it is made.
        let out = |x: usize, y: usize| LARGE.radius(x as f64, y as f64, 1.0);
        let across =
            |index: usize| (trace[(index + 17) % trace.len()] - trace[index]) / 2.0_f32.sqrt();
        let rough = |from: f64, past: f64| rms(across, |x, y| (from..past).contains(&out(x, y)));
        let beyond = rms(across, |x, y| {
            out(x, y) > 1.8 && (30..760).contains(&x) && (30..HEIGHT - 30).contains(&y)
        });
        for ring in [rough(0.2, 0.6), rough(0.9, 1.2)] {
            assert!((0.7..1.4).contains(&(ring / beyond)), "{ring} {beyond}");
        }
        // It is the galaxy that was moved.
        let off = rms(
            |index| moved[index] - light(index % WIDTH, index / WIDTH),
            inside,
        );
        assert!(off < 1.6 * NOISE, "{off}");
        // The small one far from it is as the network gave it.
        for index in 0..moved.len() {
            if about_small(index % WIDTH, index / WIDTH) {
                assert_eq!(moved[index], layer[index]);
            }
        }
        assert!(moved[0].is_nan());
        // The same image gives the same answer.
        let again = moved_galaxies(&image(&starless, &layer), &[LARGE]);
        assert!(
            moved
                .iter()
                .zip(&again)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn a_galaxy_within_the_networks_reach_is_the_networks() {
        let (starless, layer) = scene();
        let outline = GalaxyEllipse {
            x: SMALL.0 as f64,
            y: SMALL.1 as f64,
            semi_major: REACH as f64,
            semi_minor: 20.0,
            angle_deg: 0.0,
        };
        let moved = moved_galaxies(&image(&starless, &layer), &[LARGE, outline]);
        for index in 0..moved.len() {
            if about_small(index % WIDTH, index / WIDTH) {
                assert_eq!(moved[index], layer[index]);
            }
        }
    }

    #[test]
    fn a_galaxy_that_fills_the_image_stays_in_it_whole() {
        let (starless, layer) = scene();
        let filling = GalaxyEllipse {
            semi_major: 900.0,
            semi_minor: 700.0,
            ..LARGE
        };
        let moved = moved_galaxies(&image(&starless, &layer), &[filling]);
        assert!(
            moved.iter().all(|&value| value == 0.0 || value.is_nan()),
            "none of it is moved"
        );
    }

    #[test]
    fn a_large_galaxy_no_outline_names_stays_whole_and_small_ones_are_moved() {
        // Over a sky far brighter on one side than the other, with a knot of
        // the galaxy's apart from the rest of it and a strip along an edge.
        let (starless, layer) = scene();
        let knot = |x: usize, y: usize| x.abs_diff(470) < 12 && y.abs_diff(330) < 12;
        let strip = |x: usize, y: usize| x < 16 && (200..700).contains(&y);
        let starless: Vec<f32> = starless
            .iter()
            .enumerate()
            .map(|(index, value)| value + 0.2 * (index % WIDTH) as f32)
            .collect();
        let layer: Vec<f32> = layer
            .iter()
            .enumerate()
            .map(|(index, value)| {
                let (x, y) = (index % WIDTH, index / WIDTH);
                value + if knot(x, y) || strip(x, y) { 5.0 } else { 0.0 }
            })
            .collect();
        let moved = moved_galaxies(&image(&starless, &layer), &[]);
        let taken = rms(
            |index| moved[index],
            |x, y| (inside(x, y) && light(x, y) > 5.0) || knot(x, y) || strip(x, y),
        );
        assert!(taken < 0.05 * NOISE, "{taken}");
        for index in 0..moved.len() {
            if about_small(index % WIDTH, index / WIDTH) {
                assert_eq!(moved[index], layer[index]);
            }
        }
    }

    #[test]
    fn galaxies_moved_dig_no_hole_under_the_sky() {
        // A layer with more of the small galaxy's light than the image
        // holds, and a dark spot of the image's own which it claims too.
        let (starless, layer) = scene();
        let dark = |x: usize, y: usize| x.abs_diff(60) < 4 && y.abs_diff(700) < 4;
        let with = |plane: Vec<f32>, value: f32, more: f32| -> Vec<f32> {
            plane
                .into_iter()
                .enumerate()
                .map(|(index, pixel)| {
                    let (x, y) = (index % WIDTH, index / WIDTH);
                    let spot = if dark(x, y) { value } else { 0.0 };
                    pixel + spot + more * small(x, y)
                })
                .collect()
        };
        let starless = with(starless, -20.0, 0.0);
        let dug = with(layer.clone(), 1.0, 0.8);
        let moved = moved_galaxies(&image(&starless, &dug), &[LARGE]);
        let left =
            |index: usize| starless[index] - moved[index] - sky(index % WIDTH, index / WIDTH);
        let deepest = (0..moved.len())
            .filter(|index| about_small(index % WIDTH, index / WIDTH))
            .map(left)
            .fold(f32::INFINITY, f32::min);
        assert!(deepest > -(DUG + 1.0) * NOISE, "{deepest}");
        let under = rms(left, |x, y| small(x, y) > 5.0);
        assert!((0.6..1.4).contains(&under), "{under}");
        for index in 0..moved.len() {
            let (x, y) = (index % WIDTH, index / WIDTH);
            // No more is moved than the layer holds, nor less than none.
            if about_small(x, y) {
                assert!((0.0..=dug[index].max(0.0)).contains(&moved[index]));
            }
            // The image's own dark spot is not filled.
            if dark(x, y) {
                assert_eq!(moved[index], dug[index]);
            }
        }
        // A layer that takes no more than the image holds is as it was.
        let moved = moved_galaxies(&image(&starless, &layer), &[LARGE]);
        for index in 0..moved.len() {
            if about_small(index % WIDTH, index / WIDTH) {
                assert_eq!(moved[index], layer[index]);
            }
        }
    }

    #[test]
    fn a_box_mean_is_the_mean_of_the_square_about_each_pixel() {
        let (width, height) = (13, 9);
        let plane: Vec<f32> = (0..width * height)
            .map(|index| normal(index as u64, 3))
            .collect();
        let got = box_mean(&plane, width, height, 2);
        for y in 0..height as isize {
            for x in 0..width as isize {
                let mut sum = 0.0;
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        let at = (
                            (x + dx).clamp(0, width as isize - 1) as usize,
                            (y + dy).clamp(0, height as isize - 1) as usize,
                        );
                        sum += plane[at.1 * width + at.0];
                    }
                }
                let got = got[y as usize * width + x as usize];
                assert!((got - sum / 25.0).abs() < 1e-5, "{x} {y}: {got}");
            }
        }
    }

    #[test]
    fn made_noise_is_as_strong_and_as_alike_as_asked() {
        for beside in [0.0, 0.3, 0.6] {
            let made = made_noise(0..600, 0..500, 600, 0, beside);
            let count = made.len() as f32;
            let power = made.iter().map(|value| value * value).sum::<f32>() / count;
            let shared = made
                .chunks(600)
                .flat_map(|line| line.windows(2).map(|pair| pair[0] * pair[1]))
                .sum::<f32>()
                / count;
            assert!((power - 1.0).abs() < 0.03, "{beside}: {power}");
            assert!((shared / power - beside).abs() < 0.03, "{beside}: {shared}");
        }
    }
}
