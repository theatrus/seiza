//! Dark lanes and edges too faint for a single sky tile to show, found by
//! following them across many.
use super::sky::{MINIMUM_STARS, Star, Transform, median, nth};
use super::{Exposure, Side};

/// The dips one exposure shows on its own.
#[derive(Clone, Debug)]
pub(super) struct ShadowMap {
    pub width: usize,
    pub height: usize,
    /// The median bin of each tile.
    pub grid: Vec<f32>,
    /// One unbroken dip crosses many tiles.
    pub connected: bool,
    /// Aligned dips continue across small gaps.
    pub branch: bool,
    /// A wide, shallow dip shows once the grid is smoothed further.
    pub broad: bool,
    /// Every tile with a faint dip, as a mask and as a list.
    pub mask: Vec<bool>,
    pub points: Vec<usize>,
    /// How dark each [`Side`] is against the sky just inside it. Empty for a
    /// small grid.
    pub edges: Vec<f32>,
    pub curve: Option<Curve>,
}

/// Tiles along a curved run of dips.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Curve {
    pub path: Vec<usize>,
    /// The step between tiles lying across the curve.
    pub pitch: usize,
}

impl Curve {
    /// A tile's place across the curve, and how many such places there are.
    pub fn across(&self, tile: usize, w: usize, h: usize) -> (usize, usize) {
        if self.pitch == 1 {
            (tile % w, w)
        } else {
            (tile / w, h)
        }
    }
}

impl ShadowMap {
    /// Use every bin. The sparse sky grid can lose a low-contrast shadow in
    /// the noise of a single tile.
    pub fn measure(bins: &[f32], width: usize, height: usize) -> Option<Self> {
        let (w, h) = (width / 5, height / 5);
        if w < 9 || h < 9 || w.max(h) < 16 {
            return None;
        }
        let mut grid = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let mut samples = [0.; 25];
                for (j, row) in samples.as_chunks_mut::<5>().0.iter_mut().enumerate() {
                    row.copy_from_slice(&bins[(5 * y + j) * width + 5 * x..][..5]);
                }
                grid.push(nth(&mut samples, 12));
            }
        }
        Self::follow(grid, w, h)
    }

    /// [`Self::measure`] from the median bin of each of `w` by `h` tiles.
    pub fn follow(mut grid: Vec<f32>, w: usize, h: usize) -> Option<Self> {
        let measured = grid.clone();
        let background = median(&mut grid.clone());
        if background <= 0. {
            return None;
        }
        let mut differences = grid
            .chunks_exact(w)
            .flat_map(|row| row.windows(2).map(|pair| (pair[1] - pair[0]).abs()))
            .collect::<Vec<_>>();
        let sigma = 1.048 * median(&mut differences);
        let mut scratch = vec![0.; grid.len()];
        blur(&mut grid, &mut scratch, w, h);

        // Require brighter sky on both sides of a dip. A one-sided gradient
        // or bright star alone is insufficient.
        let mut dark = vec![false; grid.len()];
        let mut branch = vec![false; grid.len()];
        let mut mask = vec![false; grid.len()];
        let mut points = Vec::new();
        for p in 0..grid.len() {
            let center = grid[p];
            if center >= background - 0.4 * sigma {
                continue;
            }
            let side = brighter_side(&grid, p, w, h, 4);
            if center >= 0.985 * side || center >= side - 0.75 * sigma {
                continue;
            }
            mask[p] = true;
            points.push(p);
            if center >= background - 0.75 * sigma {
                continue;
            }
            branch[p] = center < 0.979 * side && center < side - 0.9 * sigma;
            dark[p] = f64::from(center) < (1. - super::THRESHOLD) * f64::from(side)
                && center < side - 1.25 * sigma;
        }
        let connected = has_long_component(&mut dark, w, h);
        let branch = !connected && has_branch(&branch, &points, w, h, 18, 12);
        let edges = measure_edges(&grid, w, h, background);
        let broad = !connected
            && !branch
            && has_broad_shadow(&mut grid, &mut scratch, w, h, background, sigma);
        let curve = if connected || branch || broad {
            None
        } else {
            Curve::fit(&mask, &points, w, h)
        };
        Some(Self {
            width: w,
            height: h,
            grid: measured,
            connected,
            branch,
            broad,
            mask,
            points,
            edges,
            curve,
        })
    }

    fn same_size(&self, other: &Self) -> bool {
        (self.width, self.height) == (other.width, other.height)
    }

    fn contains(&self, point: Star) -> bool {
        let (x, y) = (point.x.round_ties_even(), point.y.round_ties_even());
        x >= 0.
            && y >= 0.
            && x < self.width as f32
            && y < self.height as f32
            && self.mask[y as usize * self.width + x as usize]
    }
}

/// The sky `radius` tiles away on both sides of tile `p`: the darker of the
/// two, along whichever axis is brighter.
fn brighter_side(grid: &[f32], p: usize, w: usize, h: usize, radius: usize) -> f32 {
    let (x, y) = (p % w, p / w);
    let mut side = 0.;
    if x >= radius && x < w - radius {
        side = grid[p - radius].min(grid[p + radius]);
    }
    if y >= radius && y < h - radius {
        side = side.max(grid[p - radius * w].min(grid[p + radius * w]));
    }
    side
}

impl Curve {
    /// Fit a quadratic between two observed dips. Vary the midpoint
    /// displacement from the chord, scoring each longitudinal step once.
    pub fn fit(mask: &[bool], points: &[usize], w: usize, h: usize) -> Option<Self> {
        // Dense masks can match a curve by chance.
        if points.len() < 14 || points.len() > mask.len() / 10 {
            return None;
        }
        Self::fit_span(mask, points, w, h, 32).or_else(|| Self::fit_span(mask, points, w, h, 26))
    }

    fn fit_span(mask: &[bool], points: &[usize], w: usize, h: usize, span: usize) -> Option<Self> {
        let third = (span + 1) / 3;
        let mut best = 0;
        let mut result = None;
        let mut path = Vec::with_capacity(span + 1);
        for &start in points {
            for vertical in [false, true] {
                let (x, y, length, across, stride, pitch) = if vertical {
                    (start / w, start % w, h, w, w, 1)
                } else {
                    (start % w, start / w, w, h, 1, w)
                };
                if x + span >= length || y < 1 || y >= across - 1 {
                    continue;
                }
                let (y, across, reach) = (y as isize, across as isize, span as isize);
                for rise in (1 - y).max(-reach)..=(across - 2 - y).min(reach) {
                    let end = (start + span * stride).wrapping_add_signed(rise * pitch as isize);
                    if !mask[end] {
                        continue;
                    }
                    for bend in -6..=6 {
                        path.clear();
                        let (mut direct, mut section, mut gap) = (0, 0, 0);
                        for i in 0..=span {
                            let t = i as f32 / span as f32;
                            let offset = (t * rise as f32 + 4. * bend as f32 * t * (1. - t))
                                .round_ties_even()
                                as isize;
                            if y + offset < 1 || y + offset >= across - 1 {
                                break;
                            }
                            let p =
                                (start + i * stride).wrapping_add_signed(offset * pitch as isize);
                            if mask[p] || mask[p - pitch] || mask[p + pitch] {
                                path.push(p);
                                direct += usize::from(mask[p]);
                                section += 1;
                                gap = 0;
                            } else {
                                gap += 1;
                                if gap > 10 {
                                    break;
                                }
                            }
                            if (i + 1) % third != 0 {
                                continue;
                            }
                            // Each third of the curve needs dips of its own.
                            if section < 3 {
                                break;
                            }
                            section = 0;
                            let hits = path.len();
                            if i == span && hits >= 14 && direct >= 10 && hits + direct > best {
                                best = hits + direct;
                                result = Some(Self {
                                    path: path.clone(),
                                    pitch,
                                });
                            }
                        }
                    }
                }
            }
        }
        result
    }

    /// Whether nearby exposures show this curve come and go: one within a
    /// minute repeats it, and three within ten minutes are mostly clear.
    pub fn is_transient(&self, window: &[Exposure], at: usize) -> bool {
        let Some((source, session)) = window[at].shadows().zip(window[at].session.as_ref()) else {
            return false;
        };
        let (mut controls, mut supported) = (0, false);
        for (i, other) in window.iter().enumerate() {
            let Some(map) = other.shadows().filter(|m| i != at && m.same_size(source)) else {
                continue;
            };
            let Some(seconds) = session
                .seconds_to(other)
                .filter(|s| (1..=session.limit(600)).contains(s))
            else {
                continue;
            };
            // A heavily shaded neighbor overlaps unrelated paths and cannot
            // establish that this particular curve recurred.
            if map.points.len() > map.mask.len() / 10 {
                continue;
            }
            let hits = self
                .path
                .iter()
                .filter(|&&p| map.mask[p] || map.mask[p - self.pitch] || map.mask[p + self.pitch])
                .count();
            if hits <= 4 {
                controls += 1;
            }
            // Only count positions supported in both frames, not unrelated
            // dips in the gaps between branch segments.
            supported |= seconds <= session.limit(60) && hits >= 9 && hits * 2 >= self.path.len();
            if supported && controls >= 3 {
                return true;
            }
        }
        false
    }
}

/// Compare equally wide strips to cancel the noise bias of taking a minimum.
/// Ignore corners and cap each sample so a short notch cannot dominate the
/// contrast along the whole border.
fn measure_edges(grid: &[f32], w: usize, h: usize, background: f32) -> Vec<f32> {
    if w.min(h) < 32 {
        return Vec::new();
    }
    Side::ALL
        .into_iter()
        .map(|side| {
            let length = side.length(w, h);
            let mut total = 0.;
            for i in 4..length - 4 {
                let (mut edge, mut inside) = (f32::MAX, background);
                for j in 0..7 {
                    edge = edge.min(grid[side.tile(i, j, w, h)]);
                    inside = inside.min(grid[side.tile(i, j + 8, w, h)]);
                }
                total += ((inside - edge) / background).clamp(-0.02, 0.05);
            }
            total / (length - 8) as f32
        })
        .collect()
}

/// The sides of the frame darker than in nearby exposures of the session,
/// where an exposure within a minute shows the same.
pub(super) fn transient_edges(window: &[Exposure], at: usize) -> Vec<Side> {
    let exposure = &window[at];
    let Some(((field, shadows), session)) = exposure
        .field
        .as_ref()
        .and_then(|f| Some((f, f.shadows.as_ref()?)))
        .zip(exposure.session.as_ref())
    else {
        return Vec::new();
    };
    if field.stars.len() < MINIMUM_STARS || shadows.edges.is_empty() {
        return Vec::new();
    }
    let dark = |side: &Side| {
        let score = shadows.edges[*side as usize];
        // A dark side opposite a very bright side can simply be a gradient
        // across the frame.
        if score < 0.013 || shadows.edges[side.opposite() as usize] < -0.015 {
            return false;
        }
        let mut controls = Vec::new();
        let mut adjacent = 0_f32;
        for (i, other) in window.iter().enumerate() {
            let Some((neighbor, map)) = other
                .field
                .as_ref()
                .filter(|f| i != at && f.stars.len() >= MINIMUM_STARS)
                .and_then(|f| Some((f, f.shadows.as_ref()?)))
                .filter(|(_, map)| !map.edges.is_empty())
            else {
                continue;
            };
            let Some(seconds) = session
                .seconds_to(other)
                .filter(|s| (1..=session.limit(600)).contains(s))
            else {
                continue;
            };
            if seconds <= session.limit(60) && map.edges[side.opposite() as usize] >= -0.015 {
                adjacent = adjacent.max(map.edges[*side as usize]);
            }
            // A shadow in the inner reference strip can make an ordinary
            // edge look unusually dark in the next frame.
            if !neighbor.dark_patch() && !map.connected && !map.branch && !map.broad {
                controls.push(map.edges[*side as usize]);
            }
        }
        if controls.len() < 6 {
            return false;
        }
        // Use the clearer quarter of the session so several affected
        // exposures in a row can still be distinguished from vignetting.
        let quarter = controls.len() / 4;
        let baseline = nth(&mut controls, quarter).max(0.);
        score >= baseline + 0.012 && adjacent >= baseline + 0.01
    };
    Side::ALL.into_iter().filter(dark).collect()
}

/// Gaussian variances add. Starting from the fine pass, two and four total
/// passes give scales of 1.13 and 1.6 tiles. Move the comparison samples
/// outward with the blur so they clear the wider shadow.
fn has_broad_shadow(
    grid: &mut [f32],
    scratch: &mut [f32],
    w: usize,
    h: usize,
    background: f32,
    sigma: f32,
) -> bool {
    for (passes, radius, ratio, noise) in [(1, 6, 0.983, 0.64), (2, 8, 0.986, 0.5)] {
        for _ in 0..passes {
            blur(grid, scratch, w, h);
        }
        let noise = sigma * noise;
        let mut mask = vec![false; grid.len()];
        let mut points = Vec::new();
        for p in 0..grid.len() {
            let center = grid[p];
            if center >= background - 0.8 * noise {
                continue;
            }
            let side = brighter_side(grid, p, w, h, radius);
            if center >= ratio * side || center >= side - noise {
                continue;
            }
            mask[p] = true;
            points.push(p);
        }
        // Smoothing spreads isolated dips. Require longer, denser support
        // here than for the fine, interrupted-branch check.
        if has_branch(&mask, &points, w, h, 22, 17) {
            return true;
        }
    }
    false
}

/// Whether dark tiles touching each other, corners included, span 16 tiles
/// either way. Clears `dark` as it goes.
fn has_long_component(dark: &mut [bool], w: usize, h: usize) -> bool {
    const SPAN: usize = 16;
    let mut pending = Vec::new();
    for start in 0..dark.len() {
        if !std::mem::take(&mut dark[start]) {
            continue;
        }
        let (mut left, mut top) = (start % w, start / w);
        let (mut right, mut bottom) = (left, top);
        pending.push(start);
        while let Some(p) = pending.pop() {
            let (x, y) = (p % w, p / w);
            (left, right) = (left.min(x), right.max(x));
            (top, bottom) = (top.min(y), bottom.max(y));
            if right - left + 1 >= SPAN || bottom - top + 1 >= SPAN {
                return true;
            }
            for j in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for i in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    if std::mem::take(&mut dark[j * w + i]) {
                        pending.push(j * w + i);
                    }
                }
            }
        }
    }
    false
}

/// Follow a short tangent in either major axis. A tile of lateral freedom
/// allows curvature, but each longitudinal step counts once.
fn has_branch(
    mask: &[bool],
    points: &[usize],
    w: usize,
    h: usize,
    span: usize,
    minimum: usize,
) -> bool {
    let trace = |x: usize, y: usize, slope: i32, vertical: bool| {
        let (length, across, stride, pitch) = if vertical { (h, w, w, 1) } else { (w, h, 1, w) };
        if x + span > length {
            return false;
        }
        let (mut hits, mut gap) = (1, 0);
        for step in 1..span {
            let rise = ((step as i32 * slope) as f32 / 4.).round_ties_even() as isize;
            let Some(offset) = y.checked_add_signed(rise).filter(|&o| o < across) else {
                return false;
            };
            let q = (x + step) * stride + offset * pitch;
            if mask[q]
                || (offset > 0 && mask[q - pitch])
                || (offset + 1 < across && mask[q + pitch])
            {
                hits += 1;
                gap = 0;
            } else {
                gap += 1;
                if gap > 6 {
                    return false;
                }
            }
        }
        hits >= minimum && gap == 0
    };
    points.len() >= minimum
        && points.iter().filter(|&&p| mask[p]).any(|&p| {
            (-4..=4)
                .any(|slope| trace(p % w, p / w, slope, false) || trace(p / w, p % w, slope, true))
        })
}

/// Whether faint dips drift steadily across three consecutive exposures,
/// and not with the stars.
pub(super) fn has_moving_shadow(window: &[Exposure], at: usize) -> bool {
    // Try the current frame at either end as well as in the middle.
    (at.saturating_sub(2)..=at).any(|i| {
        let Some([first, middle, last]) = window.get(i..i + 3) else {
            return false;
        };
        let Some(session) = &middle.session else {
            return false;
        };
        let (Some(before), Some(after)) = (session.seconds_to(first), session.seconds_to(last))
        else {
            return false;
        };
        let ordered = first
            .session
            .as_ref()
            .is_some_and(|s| s.time < session.time)
            && last.session.as_ref().is_some_and(|s| s.time > session.time);
        ordered
            && before.max(after) <= session.limit(90).min(2 * before.min(after))
            && tracks_shadow(first, middle, last)
    })
}

fn tracks_shadow(first: &Exposure, middle: &Exposure, last: &Exposure) -> bool {
    let (Some(a), Some(b), Some(c)) = (first.shadows(), middle.shadows(), last.shadows()) else {
        return false;
    };
    let fewest = a.points.len().min(c.points.len());
    if fewest.min(b.points.len()) < 10 || !a.same_size(b) || !b.same_size(c) {
        return false;
    }
    let (w, h) = (b.width as isize, b.height as isize);
    let stationary = b.points.iter().filter(|&&p| a.mask[p] && c.mask[p]).count();
    // Require three-way overlap above both chance and fixed structure.
    let required = 10
        .max(stationary + 5)
        .max((0.2 * b.points.len() as f64).ceil() as usize);
    if required > fewest {
        return false;
    }
    let mut best = 0;
    for dy in -2..=2_isize {
        for dx in -2..=2_isize {
            if (dx, dy) == (0, 0) {
                continue;
            }
            let delta = dy * w + dx;
            let mut count = 0;
            let (mut left, mut right, mut top, mut bottom) = (w, 0, h, 0);
            for &p in &b.points {
                let (x, y) = (p as isize % w, p as isize / w);
                if x < dx.abs()
                    || x >= w - dx.abs()
                    || y < dy.abs()
                    || y >= h - dy.abs()
                    || !a.mask[p.wrapping_add_signed(-delta)]
                    || !c.mask[p.wrapping_add_signed(delta)]
                {
                    continue;
                }
                count += 1;
                (left, right) = (left.min(x), right.max(x));
                (top, bottom) = (top.min(y), bottom.max(y));
            }
            if (right - left).max(bottom - top) >= 10 {
                best = best.max(count);
            }
        }
    }

    // Compare the best track with the actual sky overlap. A long dip can
    // match several shifts along its length, even when sky-fixed.
    if best < required {
        return false;
    }
    let (Some(before), Some(after)) = (
        Transform::register(middle.stars(), first.stars()),
        Transform::register(middle.stars(), last.stars()),
    ) else {
        return false;
    };
    let registered = b
        .points
        .iter()
        .map(|&p| Star::at((p % b.width) as f32, (p / b.width) as f32))
        .filter(|&tile| a.contains(before.apply(tile)) && c.contains(after.apply(tile)))
        .count();
    best >= registered + 5
}

/// One separable Gaussian pass (sigma 0.8 tiles) over `grid`, extending the
/// edge samples so padding cannot create a false shadow.
pub(super) fn blur(grid: &mut [f32], scratch: &mut [f32], w: usize, h: usize) {
    blur_lines(grid, scratch, w, h, 1, w);
    blur_lines(scratch, grid, h, w, w, 1);
}

fn blur_lines(
    source: &[f32],
    target: &mut [f32],
    length: usize,
    lines: usize,
    stride: usize,
    pitch: usize,
) {
    const WEIGHTS: [f32; 4] = [0.498_676_45, 0.228_310_72, 0.021_910_31, 0.000_440_74];
    for line in 0..lines {
        let origin = line * pitch;
        for i in 0..length {
            let p = origin + i * stride;
            let mut sum = source[p] * WEIGHTS[0];
            for (k, weight) in WEIGHTS.iter().enumerate().skip(1) {
                sum += weight
                    * (source[origin + i.saturating_sub(k) * stride]
                        + source[origin + (i + k).min(length - 1) * stride]);
            }
            target[p] = sum;
        }
    }
}
