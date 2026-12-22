//! What one exposure keeps for screening: a coarse sky grid, its brightest
//! stars in the same grid's units, and any dips and trails found in it alone.
use super::shadows::ShadowMap;
use super::{THRESHOLD, trails};

/// The fewest stars a registration or a comparison of stars needs.
pub(super) const MINIMUM_STARS: usize = 8;
/// The most stars kept per exposure. Matching marks them in a `u128`.
const MAXIMUM_STARS: usize = 80;

/// A star's place in sky tiles, and its light above the sky around it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Star {
    pub x: f32,
    pub y: f32,
    pub signal: f32,
}

impl Star {
    pub fn at(x: f32, y: f32) -> Self {
        Self { x, y, signal: 0. }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Field {
    pub columns: usize,
    pub rows: usize,
    /// The side of one sky tile in image pixels.
    pub tile: usize,
    /// The median sky of each tile.
    pub sky: Vec<f32>,
    /// How far each tile falls below the ring around it, as a fraction, or
    /// zero where the fall is not significant.
    pub drops: Vec<f32>,
    /// The strongest fall that three tiles of a 3x3 patch share.
    pub peak: f32,
    pub stars: Vec<Star>,
    pub thin_trail: bool,
    /// An extended shadow, where no patch reaches the threshold.
    pub connected_shadow: bool,
    /// The sky over the background with stars clipped, or empty.
    pub normalized: Vec<f32>,
    pub shadows: Option<ShadowMap>,
    pub background: f32,
}

impl Field {
    /// Whether the exposure alone shows a patch dark enough to warn about.
    pub fn dark_patch(&self) -> bool {
        f64::from(self.peak) >= THRESHOLD
    }

    /// Measure `width * height` samples in camera units.
    pub fn measure(pixels: &[f32], width: usize, height: usize) -> Self {
        // The limits count tiles, so give every sensor's short side about
        // the 54 of a Seestar's. A step holds whole Bayer quads.
        let step = 2 * ((width.min(height) + 270) / 540).max(2);
        let tile = 5 * step;
        let (columns, rows) = (width / tile, height / tile);
        // The median of 25 Bayer quads suppresses isolated stars and hot pixels.
        let mut sky = Vec::with_capacity(columns * rows);
        for y in 0..rows {
            for x in 0..columns {
                let mut samples = [0.; 25];
                for (i, sample) in samples.iter_mut().enumerate() {
                    let p = (y * tile + i / 5 * step + step / 2 - 1) * width
                        + x * tile
                        + i % 5 * step
                        + step / 2
                        - 1;
                    *sample =
                        (pixels[p] + pixels[p + 1] + pixels[p + width] + pixels[p + width + 1])
                            / 4.;
                }
                sky.push(nth(&mut samples, 12));
            }
        }
        let bins = bin_pixels(pixels, width, height, step);
        Self::analyze(sky, columns, rows, tile, &bins, width / step, height / step)
    }

    /// [`Self::measure`] from a sky grid and an image binned to a fifth of a
    /// tile, `w` by `h`, whose bins hold sums.
    pub fn analyze(
        sky: Vec<f32>,
        columns: usize,
        rows: usize,
        tile: usize,
        bins: &[f32],
        w: usize,
        h: usize,
    ) -> Self {
        let (drops, peak, background) = find_drops(&sky, columns, rows);
        let shadows = ShadowMap::measure(bins, w, h);
        let mut field = Self {
            columns,
            rows,
            tile,
            sky,
            drops,
            peak,
            stars: find_stars(bins, w, h, tile / 5),
            thin_trail: trails::has_thin_trail(bins, w, h),
            connected_shadow: f64::from(peak) < THRESHOLD
                && shadows.as_ref().is_some_and(|s| s.connected),
            normalized: Vec::new(),
            shadows,
            background,
        };
        field.normalized = field.normalized_sky(bins, w, h);
        field
    }

    fn normalized_sky(&self, bins: &[f32], w: usize, h: usize) -> Vec<f32> {
        let step = self.tile / 5;
        if step == 0 || w / 5 != self.columns || h / 5 != self.rows || self.background <= 0. {
            return Vec::new();
        }
        let scale = (step * step) as f32 * self.background;
        let mut sky = vec![0.; self.columns * self.rows];
        // Bins contain sums. Clip stars before averaging each tile.
        for y in 0..self.rows * 5 {
            for x in 0..self.columns * 5 {
                sky[y / 5 * self.columns + x / 5] +=
                    (bins[y * w + x] / scale).clamp(0.78, 1.22) / 25.;
            }
        }
        sky
    }
}

/// How far each tile falls below the ring around it, the strongest fall that
/// three tiles of a 3x3 patch share, and the median sky.
pub(super) fn find_drops(sky: &[f32], columns: usize, rows: usize) -> (Vec<f32>, f32, f32) {
    let mut faint = vec![0.; sky.len()];
    // Compare against a ring five tiles away, including partial rings at
    // the frame edge.
    let mut drops = vec![0.; sky.len()];
    for y in 0..rows {
        for x in 0..columns {
            let mut ring = [0.; 8];
            let mut n = 0;
            for dy in [-5, 0, 5] {
                for dx in [-5, 0, 5] {
                    let (Some(i), Some(j)) = (x.checked_add_signed(dx), y.checked_add_signed(dy))
                    else {
                        continue;
                    };
                    if i < columns && j < rows && (dx, dy) != (0, 0) {
                        ring[n] = sky[j * columns + i];
                        n += 1;
                    }
                }
            }
            if n == 0 {
                continue;
            }
            let local = median(&mut ring[..n]);
            let p = y * columns + x;
            let drop = local - sky[p];
            if local > 0. && drop >= 64. {
                drops[p] = drop / local;
            }
            if local > 0. && f64::from(drop) >= THRESHOLD * f64::from(local) {
                faint[p] = drop;
            }
        }
    }

    // The strongest deficit shared by at least three tiles of a 3x3 patch.
    let mut peak = 0_f32;
    for y in 1..rows.saturating_sub(1) {
        for x in 1..columns.saturating_sub(1) {
            let mut patch = [0.; 9];
            for (j, row) in patch.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let start = (y + j - 1) * columns + x - 1;
                row.copy_from_slice(&drops[start..start + 3]);
            }
            peak = peak.max(nth(&mut patch, 6));
        }
    }
    let background = nth(&mut sky.to_vec(), sky.len() / 2);
    if f64::from(peak) < THRESHOLD {
        peak = peak.max(adaptive_shadow(
            sky, columns, rows, background, &mut drops, &mut faint,
        ));
    }
    (drops, peak, background)
}

/// The value that would sit at `index` if `values` were sorted.
pub(super) fn nth(values: &mut [f32], index: usize) -> f32 {
    *values.select_nth_unstable_by(index, f32::total_cmp).1
}

/// The median, the mean of the middle two of an even count.
pub(super) fn median(values: &mut [f32]) -> f32 {
    values.sort_unstable_by(f32::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.
}

/// Adjacent tile differences cancel a slowly changing background. For
/// Gaussian noise median(|a-b|) is 0.954 times the single-tile sigma.
/// Below the usual 64-count floor require an extended deficit instead of
/// trusting a few noisy tiles or a bright comparison ring.
fn adaptive_shadow(
    sky: &[f32],
    w: usize,
    h: usize,
    background: f32,
    drops: &mut [f32],
    faint: &mut [f32],
) -> f32 {
    if w < 5 || h < 5 || background <= 0. || f64::from(background) >= 64. / THRESHOLD {
        return 0.;
    }
    let mut differences = Vec::with_capacity(2 * (w - 1) * (h - 1));
    for y in 1..h {
        for x in 1..w {
            let p = y * w + x;
            differences.push((sky[p] - sky[p - 1]).abs());
            differences.push((sky[p] - sky[p - w]).abs());
        }
    }
    let middle = differences.len() / 2;
    let sigma = (nth(&mut differences, middle) * 1.048).max(1.);
    if 2.5 * sigma >= 64. {
        return 0.;
    }
    for (faint, &sky) in faint.iter_mut().zip(sky) {
        let delta = *faint;
        *faint = if delta >= 2.5 * sigma && sky <= background - 2. * sigma {
            delta / (sky + delta)
        } else {
            0.
        };
    }

    let mut peak = 0_f32;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let p = y * w + x;
            if faint[p] == 0. {
                continue;
            }
            let around = [
                p - w - 1,
                p - w,
                p - w + 1,
                p - 1,
                p,
                p + 1,
                p + w - 1,
                p + w,
                p + w + 1,
            ];
            let mut patch = [0.; 9];
            let mut count = 0;
            for q in around {
                if faint[q] > 0. {
                    patch[count] = faint[q];
                    count += 1;
                }
            }
            if count < 6 {
                continue;
            }
            peak = peak.max(nth(&mut patch[..count], count - 3));
            for q in around {
                drops[q] = drops[q].max(faint[q]);
            }
        }
    }
    peak
}

/// Sum whole `step` by `step` blocks, each made of complete Bayer quads.
fn bin_pixels(pixels: &[f32], width: usize, height: usize, step: usize) -> Vec<f32> {
    let (w, h) = (width / step, height / step);
    let mut bins = vec![0.; w * h];
    for y in 0..h * step {
        let row = &pixels[y * width..][..w * step];
        for (bin, block) in bins[y / step * w..][..w]
            .iter_mut()
            .zip(row.chunks_exact(step))
        {
            *bin += block.iter().sum::<f32>();
        }
    }
    bins
}

/// Bright peaks at a fifth of a sky tile, brightest first. A surrounding
/// ring is subtracted so diffuse light doesn't steer alignment.
fn find_stars(bins: &[f32], w: usize, h: usize, step: usize) -> Vec<Star> {
    let mut peaks = Vec::new();
    for y in 2..h.saturating_sub(2) {
        for x in 2..w.saturating_sub(2) {
            let p = y * w + x;
            let level = bins[p];
            let around = (bins[p - 2] + bins[p + 2] + bins[p - 2 * w] + bins[p + 2 * w]) / 4.;
            if level - around < ((150 * step * step) as f32).max(around * 0.12) {
                continue;
            }
            let (mut sx, mut sy, mut mass, mut maximum) = (0., 0., 0., true);
            for j in 0..3 {
                for i in 0..3 {
                    let value = bins[(y + j - 1) * w + x + i - 1];
                    maximum &= value <= level;
                    let weight = (value - around).max(0.);
                    sx += (i as f32 - 1.) * weight;
                    sy += (j as f32 - 1.) * weight;
                    mass += weight;
                }
            }
            if maximum && mass > 0. {
                peaks.push(Star {
                    x: (x as f32 + 0.5 + sx / mass) / 5. - 0.5,
                    y: (y as f32 + 0.5 + sy / mass) / 5. - 0.5,
                    signal: mass,
                });
            }
        }
    }
    peaks.sort_by(|a, b| b.signal.total_cmp(&a.signal));
    peaks.truncate(MAXIMUM_STARS);
    peaks
}

/// A rotation, a shift and a scale within a few percent of 1, in sky tiles.
#[derive(Clone, Copy, Debug)]
pub(super) struct Transform {
    a: f32,
    b: f32,
    x: f32,
    y: f32,
}

/// How far apart, in tiles, two stars may lie and still be the same one.
const MATCH_RADIUS: f32 = 0.15;

impl Transform {
    pub fn apply(self, p: Star) -> Star {
        Star::at(
            self.a * p.x - self.b * p.y + self.x,
            self.b * p.x + self.a * p.y + self.y,
        )
    }

    /// Where `source`'s stars fall on `target`. For nearby captures of one
    /// instrument: try long baselines of similar length among the brightest
    /// stars, then verify against the wider field.
    pub fn register(source: &[Star], target: &[Star]) -> Option<Self> {
        Self::search(source, target, 0.96)
    }

    /// [`Self::register`] for a camera that may have turned by any angle, as
    /// it does at a meridian flip or between nights.
    pub fn register_turned(source: &[Star], target: &[Star]) -> Option<Self> {
        Self::register(source, target).or_else(|| Self::search(source, target, f32::MIN))
    }

    /// Try rotations whose cosine is at least `least`.
    fn search(source: &[Star], target: &[Star], least: f32) -> Option<Self> {
        let bright = &source[..source.len().min(24)];
        let candidates = &target[..target.len().min(24)];
        for (i, from) in bright.iter().enumerate() {
            for to in &bright[i + 1..] {
                let (dx, dy) = (to.x - from.x, to.y - from.y);
                let squared = dx * dx + dy * dy;
                if squared < 225. {
                    continue;
                }
                for start in candidates {
                    for end in candidates {
                        let (u, v) = (end.x - start.x, end.y - start.y);
                        if (u * u + v * v - squared).abs() > squared * 0.012 {
                            continue;
                        }
                        let a = (dx * u + dy * v) / squared;
                        let b = (dx * v - dy * u) / squared;
                        if a < least {
                            continue;
                        }
                        let map = Self {
                            a,
                            b,
                            x: start.x - a * from.x + b * from.y,
                            y: start.y - b * from.x - a * from.y,
                        };
                        if map.matches(source, target).nth(MINIMUM_STARS - 1).is_some() {
                            return Some(map);
                        }
                    }
                }
            }
        }
        None
    }

    /// The stars of `source` and `target` this transform puts together, each
    /// used once.
    fn matches<'a>(
        self,
        source: &'a [Star],
        target: &'a [Star],
    ) -> impl Iterator<Item = (Star, Star)> + 'a {
        let mut used = 0_u128;
        source.iter().filter_map(move |&star| {
            let p = self.apply(star);
            let index = target.iter().enumerate().position(|(index, q)| {
                let (dx, dy) = (p.x - q.x, p.y - q.y);
                used & (1 << index) == 0 && dx * dx + dy * dy <= MATCH_RADIUS * MATCH_RADIUS
            })?;
            used |= 1 << index;
            Some((star, target[index]))
        })
    }

    /// The median ratio of `source`'s starlight to `target`'s over the stars
    /// they share, or `None` with too few.
    pub fn relative_signal(self, source: &[Star], target: &[Star]) -> Option<f32> {
        let lit = |stars: &[Star]| -> Vec<Star> {
            stars.iter().filter(|s| s.signal > 0.).copied().collect()
        };
        let mut ratios = self
            .matches(&lit(source), &lit(target))
            .map(|(star, reference)| star.signal / reference.signal)
            .collect::<Vec<_>>();
        if ratios.len() < MINIMUM_STARS {
            return None;
        }
        let middle = ratios.len() / 2;
        Some(nth(&mut ratios, middle))
    }
}
