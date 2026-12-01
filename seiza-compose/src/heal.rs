//! Heals: matching a copy to the place it heals, and choosing where to
//! copy from.
//!
//! A heal replaces the pixels under a stroke with the pixels `offset` away.
//! Copied as they are, they show as a patch wherever the source is brighter
//! or darker than the place healed. [`fit_match`] measures the difference
//! between the picture just outside the stroke and the same ring around the
//! source, and fits a smooth surface to it: a [`HealMatch`], which the
//! compositor adds to what it copies. The copy keeps the source's grain and
//! takes the brightness and color of the place it heals, all along the
//! stroke, as the healing brush of a photo editor does with a membrane
//! through the differences on the stroke's edge.
//!
//! The surface is a ribbon along the stroke's long direction: at each of
//! [`KNOTS`] places along it, one value for each side of the stroke, joined
//! linearly along and across. It is fitted by least squares with a penalty
//! on bending, and pixels far from the fit, such as a star in either ring,
//! are left out of it.
//!
//! [`find_source`] chooses where to copy from when a person has not: among
//! places near the stroke that it does not overlap, the one whose
//! surroundings differ least from the stroke's and whose own area holds
//! nothing its surroundings lack, such as a star.

use crate::ReferenceRegion;

/// How many places along a stroke a [`HealMatch`] holds a value for. One
/// less divides 4095, so a GPU's table of 4096 entries holds the same
/// piecewise linear values.
pub const KNOTS: usize = 64;

/// The ring a heal is matched on reaches from the stroke's edge out by
/// this share of its radius and [`RING_LEAST`] pixels more.
const RING_RADII: f32 = 0.5;
const RING_LEAST: f32 = 4.0;
/// The most ring pixels a fit or a search reads; more are sampled evenly.
const MOST_RING: usize = 120_000;
const MOST_SEARCHED: usize = 6_000;
/// How many deviations from the fit a ring pixel may be and still count.
const OUTLIER: f64 = 3.0;
/// How far a source [`find_source`] chooses may be from the stroke, in
/// radii of the stroke, and at least [`SEARCH_LEAST`] pixels.
const SEARCH_RADII: f32 = 8.0;
const SEARCH_LEAST: f32 = 48.0;
/// The directions and the distances [`find_source`] tries: each distance is
/// the stroke's own extent in the direction and this many radii more.
const DIRECTIONS: usize = 16;
const DISTANCES: [f32; 5] = [2.5, 3.25, 4.25, 5.5, 7.0];

/// What a heal adds to the pixels it copies so they meet the place healed:
/// a surface over the stroke, in the picture's pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct HealMatch {
    /// Where the surface's long axis starts.
    pub origin: [f32; 2],
    /// The axis's direction, of length 1.
    pub axis: [f32; 2],
    /// The axis's length, in pixels.
    pub length: f32,
    /// How far each side is from the axis, in pixels.
    pub half_width: f32,
    /// For the side to the axis's left, then its right, the red, green and
    /// blue added at each of [`KNOTS`] places evenly along the axis. A heal
    /// of one layer reads the first of the three.
    pub sides: Box<[[[f32; 3]; KNOTS]; 2]>,
}

impl HealMatch {
    /// A surface that adds `shift` everywhere, over any stroke.
    pub fn level(shift: [f32; 3]) -> Self {
        Self {
            origin: [0.0; 2],
            axis: [1.0, 0.0],
            length: 1.0,
            half_width: 1.0,
            sides: Box::new([[shift; KNOTS]; 2]),
        }
    }

    /// The red, green and blue added at `point`, a place in the picture's
    /// pixels. Beyond the surface's ends and sides it stays as at the edge.
    pub fn at(&self, point: [f32; 2]) -> [f32; 3] {
        let from = [point[0] - self.origin[0], point[1] - self.origin[1]];
        let along = (from[0] * self.axis[0] + from[1] * self.axis[1]) / self.length.max(1e-6);
        let across = (from[1] * self.axis[0] - from[0] * self.axis[1])
            / (2.0 * self.half_width.max(1e-6))
            + 0.5;
        let place = along.clamp(0.0, 1.0) * (KNOTS - 1) as f32;
        let knot = (place.floor() as usize).min(KNOTS - 2);
        let part = place - knot as f32;
        let across = across.clamp(0.0, 1.0);
        std::array::from_fn(|channel| {
            let side = |side: usize| {
                let values = &self.sides[side];
                values[knot][channel] + (values[knot + 1][channel] - values[knot][channel]) * part
            };
            side(0) + (side(1) - side(0)) * across
        })
    }

    /// One side's values of one channel, as the 4096 entries of a GPU's
    /// table row read with linear filtering: entry `i` is the value
    /// `i / 4095` of the way along the axis.
    pub fn table_row(&self, side: usize, channel: usize, width: usize) -> Vec<f32> {
        let last = (width.max(2) - 1) as f32;
        (0..width)
            .map(|entry| {
                let place = entry as f32 / last * (KNOTS - 1) as f32;
                let knot = (place.floor() as usize).min(KNOTS - 2);
                let part = place - knot as f32;
                let values = &self.sides[side.min(1)];
                values[knot][channel] + (values[knot + 1][channel] - values[knot][channel]) * part
            })
            .collect()
    }
}

/// How far beyond a stroke's edge its ring reaches.
fn ring_width(radius: f32) -> f32 {
    radius.max(0.0) * RING_RADII + RING_LEAST
}

/// How far from a stroke [`find_source`] looks for a source, in pixels.
fn search_reach(radius: f32) -> f32 {
    (radius.max(0.0) * SEARCH_RADII).max(SEARCH_LEAST)
}

/// The box around `path`, each point `reach` pixels wider, and the same box
/// `offset` away, kept inside a picture of `size`.
fn region_around(
    path: &[[f32; 2]],
    reach: f32,
    offsets: &[[f32; 2]],
    size: (u32, u32),
) -> Option<ReferenceRegion> {
    let (mut low, mut high) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    for point in path {
        for offset in offsets {
            for axis in 0..2 {
                low[axis] = low[axis].min(point[axis] + offset[axis] - reach);
                high[axis] = high[axis].max(point[axis] + offset[axis] + reach);
            }
        }
    }
    if !low.iter().chain(&high).all(|value| value.is_finite()) {
        return None;
    }
    let x = low[0].max(0.0).floor() as usize;
    let y = low[1].max(0.0).floor() as usize;
    let right = (high[0].ceil().max(0.0) as usize).min(size.0 as usize);
    let bottom = (high[1].ceil().max(0.0) as usize).min(size.1 as usize);
    (right > x && bottom > y).then_some(ReferenceRegion {
        x,
        y,
        width: right - x,
        height: bottom - y,
    })
}

/// The part of a picture of `size` that [`fit_match`] reads for a stroke
/// along `path` with `radius`, copying from `offset` away: the stroke and
/// its source, each with the ring around it.
pub fn match_region(
    path: &[[f32; 2]],
    radius: f32,
    offset: [i64; 2],
    size: (u32, u32),
) -> Option<ReferenceRegion> {
    let reach = radius.max(0.0) + ring_width(radius) + 2.0;
    region_around(
        path,
        reach,
        &[[0.0, 0.0], [offset[0] as f32, offset[1] as f32]],
        size,
    )
}

/// The part of a picture of `size` that [`find_source`] reads for a stroke
/// along `path` with `radius`: the stroke and everywhere a source may be.
pub fn search_region(path: &[[f32; 2]], radius: f32, size: (u32, u32)) -> Option<ReferenceRegion> {
    let reach = radius.max(0.0) + ring_width(radius) + 2.0 + search_reach(radius);
    region_around(path, reach, &[[0.0, 0.0]], size)
}

/// As [`search_region`], for a host that can read only so much of the
/// picture for one stroke: the region that holds the places
/// [`find_source`] tries out to the farthest of its distances whose region
/// has no more than `most_pixels` pixels. [`find_source`] given that region
/// tries the places inside it. `None` when even the nearest places need
/// more, as a very wide brush's do.
pub fn search_region_within(
    path: &[[f32; 2]],
    radius: f32,
    size: (u32, u32),
    most_pixels: usize,
) -> Option<ReferenceRegion> {
    let around = radius.max(0.0) + ring_width(radius) + 2.0;
    let unit = radius.max(3.0);
    let farthest = search_reach(radius);
    std::iter::once(farthest)
        .chain(DISTANCES.iter().rev().map(|radii| radii * unit))
        .filter(|reach| *reach <= farthest)
        .filter_map(|reach| region_around(path, around + reach, &[[0.0, 0.0]], size))
        .find(|region| region.width * region.height <= most_pixels)
}

/// How far each pixel of an area is from a stroke's path.
struct Distances {
    x: i64,
    y: i64,
    width: usize,
    height: usize,
    values: Vec<f32>,
}

impl Distances {
    /// The distances over the box around `path` reaching `reach` pixels
    /// beyond it, inside `region`; farther than `reach` reads as infinity.
    fn new(path: &[[f32; 2]], reach: f32, region: ReferenceRegion) -> Option<Self> {
        let around = region_around(
            path,
            reach + 1.0,
            &[[0.0, 0.0]],
            (
                (region.x + region.width) as u32,
                (region.y + region.height) as u32,
            ),
        )?;
        let x = around.x.max(region.x);
        let y = around.y.max(region.y);
        let right = around.x + around.width;
        let bottom = around.y + around.height;
        if right <= x || bottom <= y {
            return None;
        }
        let (width, height) = (right - x, bottom - y);
        let mut values = vec![f32::INFINITY; width * height];
        let pairs: Vec<([f32; 2], [f32; 2])> = match path {
            [] => return None,
            [only] => vec![(*only, *only)],
            points => points.windows(2).map(|pair| (pair[0], pair[1])).collect(),
        };
        for (from, to) in pairs {
            let delta = [to[0] - from[0], to[1] - from[1]];
            let length = delta[0] * delta[0] + delta[1] * delta[1];
            let clip = |value: f32, origin: usize, size: usize| {
                (value.floor() as i64 - origin as i64).clamp(0, size as i64) as usize
            };
            let x0 = clip(from[0].min(to[0]) - reach, x, width);
            let x1 = clip(from[0].max(to[0]) + reach + 2.0, x, width);
            let y0 = clip(from[1].min(to[1]) - reach, y, height);
            let y1 = clip(from[1].max(to[1]) + reach + 2.0, y, height);
            for row in y0..y1 {
                for column in x0..x1 {
                    let point = [(x + column) as f32 + 0.5, (y + row) as f32 + 0.5];
                    let along = if length > 1e-6 {
                        (((point[0] - from[0]) * delta[0] + (point[1] - from[1]) * delta[1])
                            / length)
                            .clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let nearest = [from[0] + delta[0] * along, from[1] + delta[1] * along];
                    let distance =
                        ((point[0] - nearest[0]).powi(2) + (point[1] - nearest[1]).powi(2)).sqrt();
                    let at = row * width + column;
                    if distance <= reach && distance < values[at] {
                        values[at] = distance;
                    }
                }
            }
        }
        Some(Self {
            x: x as i64,
            y: y as i64,
            width,
            height,
            values,
        })
    }

    /// The distance of the picture's pixel (`x`, `y`) from the path;
    /// infinity outside the area.
    fn at(&self, x: i64, y: i64) -> f32 {
        let (column, row) = (x - self.x, y - self.y);
        if column < 0 || row < 0 || column >= self.width as i64 || row >= self.height as i64 {
            return f32::INFINITY;
        }
        self.values[row as usize * self.width + column as usize]
    }

    /// The picture's pixels the area covers, with each one's distance.
    fn pixels(&self) -> impl Iterator<Item = (i64, i64, f32)> + '_ {
        self.values.iter().enumerate().map(|(at, distance)| {
            (
                self.x + (at % self.width) as i64,
                self.y + (at / self.width) as i64,
                *distance,
            )
        })
    }
}

/// A picture over a region, with `channels` channels interleaved.
struct Samples<'a> {
    data: &'a [f32],
    channels: usize,
    region: ReferenceRegion,
}

impl Samples<'_> {
    /// The red, green and blue of the picture's pixel (`x`, `y`), a gray
    /// picture's value three times; `None` outside the region or where a
    /// channel is not finite.
    fn rgb(&self, x: i64, y: i64) -> Option<[f32; 3]> {
        let (column, row) = (x - self.region.x as i64, y - self.region.y as i64);
        if column < 0
            || row < 0
            || column >= self.region.width as i64
            || row >= self.region.height as i64
        {
            return None;
        }
        let start = (row as usize * self.region.width + column as usize) * self.channels;
        let pixel = self.data.get(start..start + self.channels)?;
        if !pixel.iter().all(|value| value.is_finite()) {
            return None;
        }
        Some(std::array::from_fn(|channel| {
            pixel[channel.min(self.channels - 1)]
        }))
    }

    /// The mean of the pixel's channels.
    fn gray(&self, x: i64, y: i64) -> Option<f32> {
        self.rgb(x, y)
            .map(|pixel| (pixel[0] + pixel[1] + pixel[2]) / 3.0)
    }
}

/// The frame of a stroke's surface: the axis along the path's longest
/// extent, from `reach` before the path's first end to `reach` after its
/// last, centered on the path across.
fn frame(path: &[[f32; 2]], reach: f32, half_ring: f32) -> ([f32; 2], [f32; 2], f32, f32) {
    let count = path.len().max(1) as f32;
    let mean = path.iter().fold([0.0_f32; 2], |sum, point| {
        [sum[0] + point[0] / count, sum[1] + point[1] / count]
    });
    let (mut xx, mut xy, mut yy) = (0.0_f32, 0.0_f32, 0.0_f32);
    for point in path {
        let (x, y) = (point[0] - mean[0], point[1] - mean[1]);
        xx += x * x;
        xy += x * y;
        yy += y * y;
    }
    // The direction of the largest spread; across the picture for a dot.
    let axis = if xx + yy < 1e-3 {
        [1.0, 0.0]
    } else {
        let angle = 0.5 * (2.0 * xy).atan2(xx - yy);
        [angle.cos(), angle.sin()]
    };
    let normal = [-axis[1], axis[0]];
    let (mut along, mut across) = (
        [f32::INFINITY, f32::NEG_INFINITY],
        [f32::INFINITY, f32::NEG_INFINITY],
    );
    for point in path {
        let from = [point[0] - mean[0], point[1] - mean[1]];
        let (a, b) = (
            from[0] * axis[0] + from[1] * axis[1],
            from[0] * normal[0] + from[1] * normal[1],
        );
        along = [along[0].min(a), along[1].max(a)];
        across = [across[0].min(b), across[1].max(b)];
    }
    let middle = (across[0] + across[1]) / 2.0;
    let start = along[0] - reach;
    let origin = [
        mean[0] + axis[0] * start + normal[0] * middle,
        mean[1] + axis[1] * start + normal[1] * middle,
    ];
    let length = (along[1] - along[0]) + 2.0 * reach;
    let half_width = (across[1] - across[0]) / 2.0 + reach - half_ring;
    (origin, axis, length.max(1.0), half_width.max(1.0))
}

/// Solves `matrix * x = right` for each right-hand side, `matrix` symmetric
/// and positive definite, `size` by `size`, row by row. `None` when it is
/// not positive definite.
fn solve(mut matrix: Vec<f64>, size: usize, rights: &mut [Vec<f64>]) -> Option<()> {
    // Cholesky: the lower triangle becomes L, with matrix = L * L'.
    for column in 0..size {
        let mut diagonal = matrix[column * size + column];
        for before in 0..column {
            diagonal -= matrix[column * size + before].powi(2);
        }
        if diagonal <= 0.0 || !diagonal.is_finite() {
            return None;
        }
        let diagonal = diagonal.sqrt();
        matrix[column * size + column] = diagonal;
        for row in column + 1..size {
            let mut value = matrix[row * size + column];
            for before in 0..column {
                value -= matrix[row * size + before] * matrix[column * size + before];
            }
            matrix[row * size + column] = value / diagonal;
        }
    }
    for right in rights {
        for row in 0..size {
            let mut value = right[row];
            for before in 0..row {
                value -= matrix[row * size + before] * right[before];
            }
            right[row] = value / matrix[row * size + row];
        }
        for row in (0..size).rev() {
            let mut value = right[row];
            for after in row + 1..size {
                value -= matrix[after * size + row] * right[after];
            }
            right[row] = value / matrix[row * size + row];
        }
    }
    Some(())
}

/// The middle of `values`, which it reorders; 0 for none.
fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let middle = values.len() / 2;
    *values.select_nth_unstable_by(middle, f64::total_cmp).1
}

/// The surface that matches a heal to the place it heals.
///
/// The stroke runs along `path` with `radius`, both in the picture's
/// pixels, and copies from `offset` pixels away. `samples` is the picture
/// the heal reads over `region`, row by row with `channels` channels
/// interleaved, one or three; [`match_region`] gives a region that holds
/// what is read. `None` when no pixel of the ring around the stroke has a
/// finite pixel at its source.
pub fn fit_match(
    path: &[[f32; 2]],
    radius: f32,
    offset: [i64; 2],
    samples: &[f32],
    channels: usize,
    region: ReferenceRegion,
) -> Option<HealMatch> {
    if channels == 0 || samples.len() < region.width * region.height * channels {
        return None;
    }
    let radius = radius.max(0.0);
    let ring = ring_width(radius);
    let reach = radius + ring;
    let picture = Samples {
        data: samples,
        channels,
        region,
    };
    let distances = Distances::new(path, reach, region)?;
    let (origin, axis, length, half_width) = frame(path, reach, ring / 2.0);
    let normal = [-axis[1], axis[0]];

    // The ring: each pixel's place on the surface and the difference
    // between it and its source.
    struct Measured {
        knot: usize,
        part: f64,
        across: f64,
        difference: [f64; 3],
    }
    let in_ring = distances
        .pixels()
        .filter(|(_, _, distance)| *distance > radius && *distance <= reach)
        .count();
    let step = in_ring.div_ceil(MOST_RING).max(1);
    let ring_pixels: Vec<Measured> = distances
        .pixels()
        .filter(|(_, _, distance)| *distance > radius && *distance <= reach)
        .step_by(step)
        .filter_map(|(x, y, _)| {
            let (sx, sy) = (x + offset[0], y + offset[1]);
            // A source pixel under the stroke itself holds the blemish.
            if distances.at(sx, sy) <= radius {
                return None;
            }
            let (here, there) = (picture.rgb(x, y)?, picture.rgb(sx, sy)?);
            let from = [x as f32 + 0.5 - origin[0], y as f32 + 0.5 - origin[1]];
            let along = ((from[0] * axis[0] + from[1] * axis[1]) / length).clamp(0.0, 1.0);
            let across = ((from[0] * normal[0] + from[1] * normal[1]) / (2.0 * half_width) + 0.5)
                .clamp(0.0, 1.0);
            let place = along * (KNOTS - 1) as f32;
            let knot = (place.floor() as usize).min(KNOTS - 2);
            Some(Measured {
                knot,
                part: f64::from(place - knot as f32),
                across: f64::from(across),
                difference: std::array::from_fn(|channel| {
                    f64::from(here[channel] - there[channel])
                }),
            })
        })
        .collect();
    if ring_pixels.is_empty() {
        return None;
    }

    // Least squares for the two sides' values at each knot, with a penalty
    // on bending along the axis that smooths over about the stroke's width,
    // so the ring's noise is averaged and knots with no pixels are joined
    // through. Fitted four times, the pixels far from the last fit left
    // out of the next.
    let size = 2 * KNOTS;
    let spacing = f64::from(length) / (KNOTS - 1) as f64;
    let smoothed = f64::from(2.0 * radius + RING_LEAST);
    let stiffness = (smoothed / spacing).max(0.25).powi(4);
    let mut kept = vec![true; ring_pixels.len()];
    let mut fitted: Option<Vec<Vec<f64>>> = None;
    for _ in 0..4 {
        let mut matrix = vec![0.0_f64; size * size];
        let mut rights = vec![vec![0.0_f64; size]; 3];
        let mut total = 0.0_f64;
        for (pixel, _) in ring_pixels.iter().zip(&kept).filter(|(_, kept)| **kept) {
            let terms = [
                (pixel.knot, (1.0 - pixel.across) * (1.0 - pixel.part)),
                (pixel.knot + 1, (1.0 - pixel.across) * pixel.part),
                (KNOTS + pixel.knot, pixel.across * (1.0 - pixel.part)),
                (KNOTS + pixel.knot + 1, pixel.across * pixel.part),
            ];
            for (row, weight) in terms {
                for (column, other) in terms {
                    matrix[row * size + column] += weight * other;
                }
                for (right, difference) in rights.iter_mut().zip(pixel.difference) {
                    right[row] += weight * difference;
                }
            }
            total += 1.0;
        }
        if total == 0.0 {
            break;
        }
        let per_knot = total / KNOTS as f64;
        let bend = per_knot * stiffness;
        for side in 0..2 {
            for knot in 1..KNOTS - 1 {
                let at = side * KNOTS + knot;
                let terms = [(at - 1, 1.0), (at, -2.0), (at + 1, 1.0)];
                for (row, weight) in terms {
                    for (column, other) in terms {
                        matrix[row * size + column] += bend * weight * other;
                    }
                }
            }
        }
        // Where the ring says nothing of one side, the sides agree.
        let agree = per_knot * 1e-3;
        for knot in 0..KNOTS {
            let (left, right) = (knot, KNOTS + knot);
            matrix[left * size + left] += agree;
            matrix[right * size + right] += agree;
            matrix[left * size + right] -= agree;
            matrix[right * size + left] -= agree;
        }
        for at in 0..size {
            matrix[at * size + at] += per_knot * 1e-9;
        }
        if solve(matrix, size, &mut rights).is_none() {
            break;
        }
        // How far each pixel is from the fit, in its worst channel.
        let off: Vec<f64> = ring_pixels
            .iter()
            .map(|pixel| {
                (0..3)
                    .map(|channel| {
                        let values = &rights[channel];
                        let side = |first: usize| {
                            values[first + pixel.knot]
                                + (values[first + pixel.knot + 1] - values[first + pixel.knot])
                                    * pixel.part
                        };
                        let fit = side(0) + (side(KNOTS) - side(0)) * pixel.across;
                        (pixel.difference[channel] - fit).abs()
                    })
                    .fold(0.0, f64::max)
            })
            .collect();
        fitted = Some(rights);
        let deviation = 1.4826 * median(&mut off.clone());
        if deviation <= 0.0 {
            break;
        }
        for (kept, off) in kept.iter_mut().zip(&off) {
            *kept = *off <= OUTLIER * deviation;
        }
    }
    let fitted = fitted?;
    let mut sides = Box::new([[[0.0_f32; 3]; KNOTS]; 2]);
    for (side, values) in sides.iter_mut().enumerate() {
        for (knot, value) in values.iter_mut().enumerate() {
            *value = std::array::from_fn(|channel| fitted[channel][side * KNOTS + knot] as f32);
        }
    }
    sides
        .iter()
        .flatten()
        .flatten()
        .all(|value| value.is_finite())
        .then_some(HealMatch {
            origin,
            axis,
            length,
            half_width,
            sides,
        })
}

/// Where a heal of a stroke should copy from, as an offset from each
/// healed pixel, when a person has not chosen.
///
/// The stroke runs along `path` with `radius`, in the picture's pixels.
/// `samples` is the picture the heal reads over `region`, row by row with
/// `channels` channels interleaved; [`search_region`] gives a region that
/// holds every place tried. `size` is the whole picture's.
///
/// Places are tried in 16 directions at several distances, up to eight
/// radii of the stroke and at least 48 pixels away. A place counts when the stroke moved there lies inside
/// the picture and clear of the stroke itself. The one chosen has the ring
/// around it most like the ring around the stroke, and the least in its own
/// area that stands out from its ring, as a star does; nearer places are
/// preferred a little. `None` when no place counts.
pub fn find_source(
    path: &[[f32; 2]],
    radius: f32,
    samples: &[f32],
    channels: usize,
    region: ReferenceRegion,
    size: (u32, u32),
) -> Option<[i64; 2]> {
    if channels == 0 || samples.len() < region.width * region.height * channels {
        return None;
    }
    let radius = radius.max(0.0);
    let reach = radius + ring_width(radius);
    let picture = Samples {
        data: samples,
        channels,
        region,
    };
    let distances = Distances::new(path, reach, region)?;
    let sampled = |low: f32, high: f32| -> Vec<(i64, i64)> {
        let inside = |distance: f32| distance > low && distance <= high;
        let count = distances
            .pixels()
            .filter(|(_, _, distance)| inside(*distance))
            .count();
        distances
            .pixels()
            .filter(|(_, _, distance)| inside(*distance))
            .step_by(count.div_ceil(MOST_SEARCHED).max(1))
            .map(|(x, y, _)| (x, y))
            .collect()
    };
    let area = sampled(-1.0, radius);
    let ring = sampled(radius, reach);
    if area.is_empty() || ring.is_empty() {
        return None;
    }
    let ring_here: Vec<Option<f32>> = ring.iter().map(|(x, y)| picture.gray(*x, *y)).collect();
    let farthest = search_reach(radius);
    let unit = radius.max(3.0);
    let mut best: Option<(f64, [i64; 2])> = None;
    for direction in 0..DIRECTIONS {
        let angle = direction as f32 / DIRECTIONS as f32 * std::f32::consts::TAU;
        let toward = [angle.cos(), angle.sin()];
        // The stroke's own extent this way: a source is clear of it.
        let (low, high) = path
            .iter()
            .map(|point| point[0] * toward[0] + point[1] * toward[1])
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), value| {
                (low.min(value), high.max(value))
            });
        for radii in DISTANCES {
            let away = (high - low) + radii * unit;
            if away > farthest {
                break;
            }
            let offset = [
                (toward[0] * away).round() as i64,
                (toward[1] * away).round() as i64,
            ];
            let inside =
                |x: i64, y: i64| x >= 0 && y >= 0 && x < i64::from(size.0) && y < i64::from(size.1);
            // The source's area: all of it in the picture, clear of the
            // stroke, and nearly all of it with pixels to copy.
            let mut copied = Vec::with_capacity(area.len());
            let clear = area.iter().all(|(x, y)| {
                let (sx, sy) = (x + offset[0], y + offset[1]);
                if !inside(sx, sy) || distances.at(sx, sy) <= radius {
                    return false;
                }
                copied.extend(picture.gray(sx, sy));
                true
            });
            if !clear || copied.len() * 10 < area.len() * 9 {
                continue;
            }
            // The ring around the source, beside the ring around the stroke.
            let mut differences = Vec::with_capacity(ring.len());
            let mut around = Vec::with_capacity(ring.len());
            for ((x, y), here) in ring.iter().zip(&ring_here) {
                let (sx, sy) = (x + offset[0], y + offset[1]);
                if distances.at(sx, sy) <= radius {
                    continue;
                }
                if let (Some(here), Some(there)) = (here, picture.gray(sx, sy)) {
                    differences.push(f64::from(here - there));
                    around.push(f64::from(there));
                }
            }
            if differences.len() * 10 < ring.len() * 6 {
                continue;
            }
            let middle = median(&mut differences.clone());
            let unlike = differences
                .iter()
                .map(|difference| (difference - middle).abs())
                .sum::<f64>()
                / differences.len() as f64;
            let level = median(&mut around.clone());
            let mut spread: Vec<f64> = around.iter().map(|value| (value - level).abs()).collect();
            let deviation = 1.4826 * median(&mut spread);
            let stands_out = copied
                .iter()
                .map(|value| ((f64::from(*value) - level).abs() - 3.0 * deviation).max(0.0))
                .sum::<f64>()
                / copied.len() as f64;
            let far = f64::from(away / unit);
            let score = (unlike + 2.0 * stands_out) * (1.0 + 0.04 * far);
            if best.is_none_or(|(least, _)| score < least) {
                best = Some((score, offset));
            }
        }
    }
    best.map(|(_, offset)| offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 240;
    const HEIGHT: usize = 160;

    fn whole() -> ReferenceRegion {
        ReferenceRegion {
            x: 0,
            y: 0,
            width: WIDTH,
            height: HEIGHT,
        }
    }

    /// A color picture of `value` at each pixel center.
    fn picture(value: impl Fn(f32, f32) -> [f32; 3]) -> Vec<f32> {
        (0..HEIGHT)
            .flat_map(|y| (0..WIDTH).map(move |x| (x as f32 + 0.5, y as f32 + 0.5)))
            .flat_map(|(x, y)| value(x, y))
            .collect()
    }

    /// Noise in [-1, 1] that is the same for the same pixel and unrelated
    /// between pixels.
    fn noise(x: f32, y: f32) -> f32 {
        let mut hashed = (x as u64) << 32 | (y as u64);
        hashed = (hashed ^ (hashed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        hashed = (hashed ^ (hashed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        hashed ^= hashed >> 31;
        (hashed >> 40) as f32 / (1_u64 << 23) as f32 - 1.0
    }

    #[test]
    fn a_level_difference_is_matched_everywhere() {
        // Brighter by 0.25 left of x = 120, where the stroke is.
        let samples = picture(|x, _| {
            let value = if x < 120.0 { 0.5 } else { 0.25 };
            [value, value * 2.0, value]
        });
        let path = [[60.0, 80.0]];
        let fitted = fit_match(&path, 6.0, [100, 0], &samples, 3, whole()).unwrap();
        for point in [[60.0, 80.0], [55.0, 84.0], [66.0, 77.0]] {
            let added = fitted.at(point);
            for (got, wanted) in added.iter().zip([0.25, 0.5, 0.25]) {
                assert!((got - wanted).abs() < 1e-4, "{added:?} at {point:?}");
            }
        }
        // Copied from where it is as bright, nothing is added.
        let level = fit_match(&path, 6.0, [0, 40], &samples, 3, whole()).unwrap();
        assert!(
            level
                .at([60.0, 80.0])
                .iter()
                .all(|value| value.abs() < 1e-4)
        );
    }

    #[test]
    fn a_gradient_along_a_long_stroke_is_followed() {
        // The background curves along x, so the difference between a row
        // and the row 30 pixels down changes along the stroke.
        let background = |x: f32, y: f32| 0.2 + 0.3 * (x / 80.0).sin() * (y / 160.0);
        let samples = picture(|x, y| [background(x, y); 3]);
        let path = [[30.0, 60.0], [210.0, 60.0]];
        let offset = [0, 30];
        let fitted = fit_match(&path, 5.0, offset, &samples, 3, whole()).unwrap();
        let mut worst_matched = 0.0_f32;
        let mut worst_level = 0.0_f32;
        // One shift for the whole stroke: the mean difference along it.
        let mean: f32 = (30..=210)
            .map(|x| background(x as f32, 60.0) - background(x as f32, 90.0))
            .sum::<f32>()
            / 181.0;
        for x in (30..=210).step_by(6) {
            for y in [57.0, 60.0, 63.0] {
                let (x, wanted) = (x as f32, background(x as f32, y));
                let copied = background(x, y + 30.0);
                worst_matched = worst_matched.max((copied + fitted.at([x, y])[0] - wanted).abs());
                worst_level = worst_level.max((copied + mean - wanted).abs());
            }
        }
        assert!(worst_matched < 0.004, "{worst_matched}");
        assert!(
            worst_level > 5.0 * worst_matched,
            "{worst_level} {worst_matched}"
        );
    }

    #[test]
    fn a_star_in_the_ring_does_not_move_the_match() {
        let star = |x: f32, y: f32, cx: f32, cy: f32| {
            0.8 * (-((x - cx).powi(2) + (y - cy).powi(2)) / 8.0).exp()
        };
        // A star just outside the stroke, and none at its source.
        let clean = picture(|x, y| [0.3 + 0.01 * noise(x, y); 3]);
        let starred = picture(|x, y| [0.3 + 0.01 * noise(x, y) + star(x, y, 60.0, 68.0); 3]);
        let path = [[60.0, 80.0]];
        let without = fit_match(&path, 8.0, [60, 0], &clean, 3, whole()).unwrap();
        let with = fit_match(&path, 8.0, [60, 0], &starred, 3, whole()).unwrap();
        // Every pixel counted alike, the star would add its light spread
        // over the ring: several times what the fit lets through.
        let ring = std::f32::consts::PI * (16.0 * 16.0 - 8.0 * 8.0);
        let spread = 0.8 * std::f32::consts::TAU * 4.0 / ring;
        for point in [[60.0, 80.0], [60.0, 74.0], [56.0, 84.0]] {
            let moved = (with.at(point)[0] - without.at(point)[0]).abs();
            assert!(moved < spread / 3.0, "{moved} of {spread} at {point:?}");
        }
    }

    #[test]
    fn a_gray_picture_is_matched_in_every_channel() {
        let samples: Vec<f32> = (0..HEIGHT)
            .flat_map(|_| (0..WIDTH).map(|x| if x < 120 { 0.4 } else { 0.1 }))
            .collect();
        let fitted = fit_match(&[[60.0, 80.0]], 6.0, [100, 0], &samples, 1, whole()).unwrap();
        let added = fitted.at([60.0, 80.0]);
        assert!(
            added.iter().all(|value| (value - 0.3).abs() < 1e-4),
            "{added:?}"
        );
        // Nothing to read: no match.
        assert!(fit_match(&[[60.0, 80.0]], 6.0, [500, 0], &samples, 1, whole()).is_none());
    }

    #[test]
    fn a_table_row_holds_the_same_values() {
        let mut level = HealMatch::level([0.0; 3]);
        for (knot, value) in level.sides[1].iter_mut().enumerate() {
            *value = [knot as f32, 0.0, -(knot as f32)];
        }
        level.length = 63.0;
        let row = level.table_row(1, 0, 4096);
        // Entry 65 * k is knot k, and the entries between are on the line.
        assert_eq!(row[65 * 10], 10.0);
        assert!((row[65 * 10 + 13] - (10.0 + 13.0 / 65.0)).abs() < 1e-5);
        assert_eq!(row[4095], 63.0);
        // The same value the surface gives on that side.
        let on_side = level.at([10.2, 5.0])[0];
        assert!((on_side - 10.2).abs() < 1e-4, "{on_side}");
        assert!(level.at([10.2, -5.0])[0].abs() < 1e-6);
    }

    #[test]
    fn the_source_chosen_is_clear_of_stars_and_of_the_stroke() {
        let star = |x: f32, y: f32, cx: f32, cy: f32| {
            0.7 * (-((x - cx).powi(2) + (y - cy).powi(2)) / 18.0).exp()
        };
        // Stars to the right of, above and below the stroke; clear sky to
        // its left.
        let samples = picture(|x, y| {
            let stars = star(x, y, 150.0, 80.0)
                + star(x, y, 165.0, 80.0)
                + star(x, y, 120.0, 50.0)
                + star(x, y, 120.0, 110.0)
                + star(x, y, 145.0, 55.0)
                + star(x, y, 145.0, 105.0)
                + star(x, y, 95.0, 55.0)
                + star(x, y, 95.0, 105.0);
            [0.2 + 0.004 * noise(x, y) + stars; 3]
        });
        let path = [[120.0, 80.0]];
        let radius = 8.0;
        let region = search_region(&path, radius, (WIDTH as u32, HEIGHT as u32)).unwrap();
        let cut: Vec<f32> = (region.y..region.y + region.height)
            .flat_map(|y| {
                let row = (y * WIDTH + region.x) * 3;
                samples[row..row + region.width * 3].iter().copied()
            })
            .collect();
        let offset = find_source(
            &path,
            radius,
            &cut,
            3,
            region,
            (WIDTH as u32, HEIGHT as u32),
        )
        .unwrap();
        // To the left, and at least a stroke's width away.
        assert!(offset[0] < -16 && offset[1].abs() <= 12, "{offset:?}");
        // A stroke along x is not copied from along itself.
        let long = [[60.0, 80.0], [180.0, 80.0]];
        let flat = picture(|x, y| [0.2 + 0.004 * noise(x, y); 3]);
        let chosen =
            find_source(&long, 4.0, &flat, 3, whole(), (WIDTH as u32, HEIGHT as u32)).unwrap();
        assert!(chosen[1].abs() >= 8, "{chosen:?}");
    }

    #[test]
    fn a_search_within_fewer_pixels_looks_nearer() {
        let size = (4000, 3000);
        let path = [[2000.0, 1500.0]];
        let whole = search_region(&path, 40.0, size).unwrap();
        // Room for everything: the same region.
        assert_eq!(
            search_region_within(&path, 40.0, size, usize::MAX),
            Some(whole)
        );
        // Less room: a smaller region that still holds the nearest places,
        // 2.5 radii away with the stroke's ring around them.
        let nearer = search_region_within(&path, 40.0, size, 200_000).unwrap();
        assert!(nearer.width * nearer.height <= 200_000);
        assert!(nearer.width < whole.width);
        assert!(nearer.width as f32 >= 2.0 * (40.0 + 24.0 + 100.0));
        // No room for the nearest: nothing to search.
        assert_eq!(search_region_within(&path, 40.0, size, 10_000), None);
        // A source is still found in the smaller region, inside it.
        let flat: Vec<f32> = (0..nearer.width * nearer.height)
            .map(|at| 0.2 + 0.004 * noise((at % nearer.width) as f32, (at / nearer.width) as f32))
            .collect();
        let offset = find_source(&path, 40.0, &flat, 1, nearer, size).unwrap();
        let far = ((offset[0] * offset[0] + offset[1] * offset[1]) as f32).sqrt();
        assert!(
            (90.0..=nearer.width as f32 / 2.0).contains(&far),
            "{offset:?}"
        );
    }

    #[test]
    fn a_stroke_with_no_room_around_it_has_no_source() {
        let flat: Vec<f32> = vec![0.2; 20 * 20];
        let region = ReferenceRegion {
            x: 0,
            y: 0,
            width: 20,
            height: 20,
        };
        assert!(find_source(&[[10.0, 10.0]], 9.0, &flat, 1, region, (20, 20)).is_none());
    }
}
