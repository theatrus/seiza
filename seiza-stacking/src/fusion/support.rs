//! Plane arithmetic the fusion steps share: statistics, distances, masks,
//! filling, padding and noise.

use rayon::prelude::*;

/// Median of the finite values of `values`, reordering it; NaN when none.
pub(crate) fn median_in_place(values: &mut Vec<f32>) -> f32 {
    values.retain(|value| value.is_finite());
    if values.is_empty() {
        return f32::NAN;
    }
    let middle = values.len() / 2;
    let (_, &mut upper, _) = values.select_nth_unstable_by(middle, f32::total_cmp);
    if values.len() % 2 == 1 {
        upper
    } else {
        let lower = values[..middle]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        0.5 * (lower + upper)
    }
}

/// Gaussian sigma from the median absolute deviation of the finite values.
pub(crate) fn mad_sigma(values: &[f32]) -> f32 {
    let mut values = values.to_vec();
    let centre = median_in_place(&mut values);
    let mut deviations: Vec<f32> = values.iter().map(|v| (v - centre).abs()).collect();
    1.4826 * median_in_place(&mut deviations)
}

/// One channel of an interleaved image, as its own plane.
pub(crate) fn channel_plane(data: &[f32], channels: usize, channel: usize) -> Vec<f32> {
    data.iter()
        .skip(channel)
        .step_by(channels)
        .copied()
        .collect()
}

/// A coarse background: medians of `block`-pixel blocks, smoothed by a
/// 5 × 5 median of blocks, expanded bilinearly to every pixel.
pub(crate) fn block_background(
    plane: &[f32],
    width: usize,
    height: usize,
    block: usize,
) -> Vec<f32> {
    let (columns, rows) = ((width / block).max(1), (height / block).max(1));
    let mut small: Vec<f32> = (0..rows * columns)
        .into_par_iter()
        .map(|cell| {
            let (cx, cy) = (cell % columns, cell / columns);
            let mut values = Vec::with_capacity(block * block);
            for y in cy * block..((cy + 1) * block).min(height) {
                values.extend_from_slice(
                    &plane[y * width + cx * block..y * width + ((cx + 1) * block).min(width)],
                );
            }
            median_in_place(&mut values)
        })
        .collect();
    let level = {
        let mut finite = small.clone();
        median_in_place(&mut finite)
    };
    for value in &mut small {
        if !value.is_finite() {
            *value = if level.is_finite() { level } else { 0.0 };
        }
    }
    let smoothed: Vec<f32> = (0..rows * columns)
        .map(|cell| {
            let (cx, cy) = ((cell % columns) as isize, (cell / columns) as isize);
            let mut values = Vec::with_capacity(25);
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let x = (cx + dx).clamp(0, columns as isize - 1) as usize;
                    let y = (cy + dy).clamp(0, rows as isize - 1) as usize;
                    values.push(small[y * columns + x]);
                }
            }
            median_in_place(&mut values)
        })
        .collect();
    let mut out = vec![0.0_f32; width * height];
    out.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        let fy = ((y as f64 + 0.5) / block as f64 - 0.5).clamp(0.0, (rows - 1) as f64);
        let (y0, ty) = (fy.floor() as usize, fy - fy.floor());
        let y1 = (y0 + 1).min(rows - 1);
        for (x, value) in row.iter_mut().enumerate() {
            let fx = ((x as f64 + 0.5) / block as f64 - 0.5).clamp(0.0, (columns - 1) as f64);
            let (x0, tx) = (fx.floor() as usize, fx - fx.floor());
            let x1 = (x0 + 1).min(columns - 1);
            let at = |x: usize, y: usize| f64::from(smoothed[y * columns + x]);
            *value = ((at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx) * (1.0 - ty)
                + (at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx) * ty) as f32;
        }
    });
    out
}

/// A Gaussian blur of `sigma` pixels that skips non-finite samples,
/// weighing the finite ones it reaches, and leaves them non-finite. A sigma
/// of zero returns the plane as it is.
pub(crate) fn gaussian_blur(plane: &[f32], width: usize, height: usize, sigma: f64) -> Vec<f32> {
    if sigma <= 0.0 {
        return plane.to_vec();
    }
    let reach = (3.5 * sigma).ceil() as isize;
    let kernel: Vec<f32> = (-reach..=reach)
        .map(|d| (-(d * d) as f64 / (2.0 * sigma * sigma)).exp() as f32)
        .collect();
    // Rows, carrying the weight of the finite samples summed.
    let rows =
        |data: &[f32], weights: &[f32], width: usize, height: usize| -> (Vec<f32>, Vec<f32>) {
            let mut sums = vec![0.0_f32; width * height];
            let mut totals = vec![0.0_f32; width * height];
            sums.par_chunks_mut(width)
                .zip(totals.par_chunks_mut(width))
                .enumerate()
                .for_each(|(y, (sum_row, total_row))| {
                    let row = &data[y * width..(y + 1) * width];
                    let weight_row = &weights[y * width..(y + 1) * width];
                    for x in 0..width {
                        let (mut sum, mut total) = (0.0_f32, 0.0_f32);
                        for (k, &g) in kernel.iter().enumerate() {
                            let xx = x as isize + k as isize - reach;
                            if xx < 0 || xx >= width as isize {
                                continue;
                            }
                            let xx = xx as usize;
                            let w = weight_row[xx];
                            if w > 0.0 {
                                sum += g * row[xx];
                                total += g * w;
                            }
                        }
                        sum_row[x] = sum;
                        total_row[x] = total;
                    }
                });
            (sums, totals)
        };
    let weights: Vec<f32> = plane
        .iter()
        .map(|v| if v.is_finite() { 1.0 } else { 0.0 })
        .collect();
    let values: Vec<f32> = plane
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    let (sums, totals) = rows(&values, &weights, width, height);
    // Columns, as rows of the transposed sums.
    let (sums, _) = rows(
        &transpose(&sums, width, height),
        &vec![1.0; width * height],
        height,
        width,
    );
    let (totals, _) = rows(
        &transpose(&totals, width, height),
        &vec![1.0; width * height],
        height,
        width,
    );
    let (sums, totals) = (
        transpose(&sums, height, width),
        transpose(&totals, height, width),
    );
    plane
        .par_iter()
        .zip(sums.par_iter().zip(&totals))
        .map(|(&v, (&sum, &total))| {
            if v.is_finite() && total > 0.0 {
                sum / total
            } else {
                f32::NAN
            }
        })
        .collect()
}

/// Mean over a `(2 radius + 1)`-pixel square, by running sums, ignoring
/// non-finite samples; NaN where the square holds none.
pub(crate) fn box_mean(plane: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    let pass =
        |data: &[f32], counts: &[f32], width: usize, height: usize| -> (Vec<f32>, Vec<f32>) {
            let mut sums = vec![0.0_f32; width * height];
            let mut weights = vec![0.0_f32; width * height];
            sums.par_chunks_mut(width)
                .zip(weights.par_chunks_mut(width))
                .enumerate()
                .for_each(|(y, (sum_row, weight_row))| {
                    let row = &data[y * width..(y + 1) * width];
                    let count_row = &counts[y * width..(y + 1) * width];
                    let (mut sum, mut weight) = (0.0_f64, 0.0_f64);
                    for x in 0..(radius + 1).min(width) {
                        sum += f64::from(row[x]);
                        weight += f64::from(count_row[x]);
                    }
                    for x in 0..width {
                        sum_row[x] = sum as f32;
                        weight_row[x] = weight as f32;
                        if x + radius + 1 < width {
                            sum += f64::from(row[x + radius + 1]);
                            weight += f64::from(count_row[x + radius + 1]);
                        }
                        if x >= radius {
                            sum -= f64::from(row[x - radius]);
                            weight -= f64::from(count_row[x - radius]);
                        }
                    }
                });
            (sums, weights)
        };
    let values: Vec<f32> = plane
        .iter()
        .map(|v| if v.is_finite() { *v } else { 0.0 })
        .collect();
    let counts: Vec<f32> = plane
        .iter()
        .map(|v| f32::from(u8::from(v.is_finite())))
        .collect();
    let (sums, weights) = pass(&values, &counts, width, height);
    let (sums_t, weights_t) = (
        transpose(&sums, width, height),
        transpose(&weights, width, height),
    );
    let (sums2, _) = pass(&sums_t, &vec![0.0; width * height], height, width);
    let (weights2, _) = pass(&weights_t, &vec![0.0; width * height], height, width);
    let sums = transpose(&sums2, height, width);
    let weights = transpose(&weights2, height, width);
    sums.iter()
        .zip(&weights)
        .map(|(s, w)| if *w > 0.5 { s / w } else { f32::NAN })
        .collect()
}

/// `plane` (`width × height`) with rows and columns exchanged.
pub(crate) fn transpose<T: Copy + Send + Sync + Default>(
    plane: &[T],
    width: usize,
    height: usize,
) -> Vec<T> {
    let mut out = vec![T::default(); width * height];
    out.par_chunks_mut(height)
        .enumerate()
        .for_each(|(x, column)| {
            for (y, value) in column.iter_mut().enumerate() {
                *value = plane[y * width + x];
            }
        });
    out
}

/// Euclidean distance from each pixel to the nearest pixel where `set` is
/// true, exactly (Felzenszwalb and Huttenlocher's transform); `f32::MAX`
/// where no pixel is set.
pub(crate) fn distance_to(set: &[bool], width: usize, height: usize) -> Vec<f32> {
    const FAR: f64 = 1.0e20;
    let mut squared: Vec<f64> = set.iter().map(|&s| if s { 0.0 } else { FAR }).collect();
    // Columns first, then rows: each is a one-dimensional transform of the
    // squared distances so far.
    let mut columns = transpose(&squared, width, height);
    columns.par_chunks_mut(height).for_each(squared_1d);
    squared = transpose(&columns, height, width);
    squared.par_chunks_mut(width).for_each(squared_1d);
    squared
        .iter()
        .map(|&d| {
            if d >= FAR * 0.5 {
                f32::MAX
            } else {
                d.sqrt() as f32
            }
        })
        .collect()
}

/// One-dimensional squared distance transform in place (lower envelope of
/// parabolas).
fn squared_1d(f: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let source = f.to_vec();
    let mut hull = vec![0_usize; n];
    let mut bounds = vec![0.0_f64; n + 1];
    let mut k = 0;
    bounds[0] = f64::NEG_INFINITY;
    bounds[1] = f64::INFINITY;
    let parabola = |q: usize| source[q] + (q * q) as f64;
    for q in 1..n {
        // bounds[0] is -inf, so the search never passes below the first
        // parabola.
        let mut s;
        loop {
            let p = hull[k];
            s = (parabola(q) - parabola(p)) / (2.0 * (q as f64 - p as f64));
            if s <= bounds[k] {
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        hull[k] = q;
        bounds[k] = s;
        bounds[k + 1] = f64::INFINITY;
    }
    let mut k = 0;
    for (q, value) in f.iter_mut().enumerate() {
        while bounds[k + 1] < q as f64 {
            k += 1;
        }
        let p = hull[k];
        let d = q as f64 - p as f64;
        *value = d * d + source[p];
    }
}

/// `set` grown by `radius` pixels (a disk).
pub(crate) fn dilate(set: &[bool], width: usize, height: usize, radius: f32) -> Vec<bool> {
    if radius <= 0.0 || !set.iter().any(|&s| s) {
        return set.to_vec();
    }
    distance_to(set, width, height)
        .iter()
        .map(|&d| d <= radius)
        .collect()
}

/// A raised-cosine ramp: 0 at `t <= 0`, 1 at `t >= 1`.
pub(crate) fn ramp(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    0.5 - 0.5 * (std::f32::consts::PI * t).cos()
}

/// The 8-connected components of `set`, each as its pixel indices, and the
/// bounding box `(x0, y0, x1, y1)` (exclusive ends) of each.
pub(crate) fn components(
    set: &[bool],
    width: usize,
    height: usize,
) -> Vec<(Vec<usize>, [usize; 4])> {
    let mut seen = vec![false; set.len()];
    let mut found = Vec::new();
    let mut stack = Vec::new();
    for start in 0..set.len() {
        if !set[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let mut pixels = Vec::new();
        let mut bounds = [usize::MAX, usize::MAX, 0, 0];
        while let Some(index) = stack.pop() {
            pixels.push(index);
            let (x, y) = (index % width, index / width);
            bounds[0] = bounds[0].min(x);
            bounds[1] = bounds[1].min(y);
            bounds[2] = bounds[2].max(x + 1);
            bounds[3] = bounds[3].max(y + 1);
            for dy in -1_isize..=1 {
                for dx in -1_isize..=1 {
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                        continue;
                    }
                    let next = ny as usize * width + nx as usize;
                    if set[next] && !seen[next] {
                        seen[next] = true;
                        stack.push(next);
                    }
                }
            }
        }
        found.push((pixels, bounds));
    }
    found
}

/// Fill the non-finite samples of `plane` smoothly from the finite ones, by
/// averaging down a pyramid and interpolating back up (push-pull). Leaves a
/// plane with no finite sample at 0.
pub(crate) fn push_pull_fill(plane: &mut [f32], width: usize, height: usize) {
    if plane.iter().all(|v| v.is_finite()) {
        return;
    }
    if !plane.iter().any(|v| v.is_finite()) {
        plane.fill(0.0);
        return;
    }
    // Push: halve until every cell holds data.
    let mut levels: Vec<(Vec<f32>, usize, usize)> = vec![(plane.to_vec(), width, height)];
    loop {
        let (current, w, h) = levels.last().unwrap();
        if current.iter().all(|v| v.is_finite()) || (*w == 1 && *h == 1) {
            break;
        }
        let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
        let mut next = vec![f32::NAN; nw * nh];
        for y in 0..nh {
            for x in 0..nw {
                let (mut sum, mut count) = (0.0_f64, 0_u32);
                for (sx, sy) in [
                    (2 * x, 2 * y),
                    (2 * x + 1, 2 * y),
                    (2 * x, 2 * y + 1),
                    (2 * x + 1, 2 * y + 1),
                ] {
                    if sx < *w && sy < *h {
                        let v = current[sy * w + sx];
                        if v.is_finite() {
                            sum += f64::from(v);
                            count += 1;
                        }
                    }
                }
                if count > 0 {
                    next[y * nw + x] = (sum / f64::from(count)) as f32;
                }
            }
        }
        levels.push((next, nw, nh));
    }
    // Pull: fill each level's holes bilinearly from the coarser level.
    for level in (0..levels.len() - 1).rev() {
        let (coarse, cw, ch) = {
            let (data, w, h) = &levels[level + 1];
            (data.clone(), *w, *h)
        };
        let (fine, w, h) = &mut levels[level];
        let (w, h) = (*w, *h);
        for y in 0..h {
            for x in 0..w {
                let index = y * w + x;
                if fine[index].is_finite() {
                    continue;
                }
                let fx = ((x as f64 + 0.5) / 2.0 - 0.5).clamp(0.0, (cw - 1) as f64);
                let fy = ((y as f64 + 0.5) / 2.0 - 0.5).clamp(0.0, (ch - 1) as f64);
                let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
                let (x1, y1) = ((x0 + 1).min(cw - 1), (y0 + 1).min(ch - 1));
                let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
                let at = |x: usize, y: usize| f64::from(coarse[y * cw + x]);
                fine[index] = ((at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx) * (1.0 - ty)
                    + (at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx) * ty)
                    as f32;
            }
        }
    }
    plane.copy_from_slice(&levels[0].0);
}

/// Index of `i` reflected into `0..n` without repeating the edge sample
/// (`... 2 1 | 0 1 2 ... n-1 | n-2 ...`).
pub(crate) fn reflect(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let mut j = i.rem_euclid(period);
    if j >= n as isize {
        j = period - j;
    }
    j as usize
}

/// The `width × height` window of `plane` whose top left is at `(x0, y0)`
/// in `plane`, which may reach outside it: those samples reflect.
pub(crate) fn window_reflected(
    plane: &[f32],
    plane_width: usize,
    plane_height: usize,
    x0: isize,
    y0: isize,
    width: usize,
    height: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; width * height];
    out.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        let sy = reflect(y0 + y as isize, plane_height);
        for (x, value) in row.iter_mut().enumerate() {
            let sx = reflect(x0 + x as isize, plane_width);
            *value = plane[sy * plane_width + sx];
        }
    });
    out
}

/// Deterministic standard normal samples (splitmix64 and Box–Muller).
pub(crate) struct Normal {
    state: u64,
    spare: Option<f64>,
}

impl Normal {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
            spare: None,
        }
    }

    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // 53 random bits in (0, 1].
        ((z >> 11) as f64 + 1.0) / (1_u64 << 53) as f64
    }

    pub(crate) fn sample(&mut self) -> f64 {
        if let Some(spare) = self.spare.take() {
            return spare;
        }
        let (u, v) = (self.uniform(), self.uniform());
        let radius = (-2.0 * u.ln()).sqrt();
        let angle = 2.0 * std::f64::consts::PI * v;
        self.spare = Some(radius * angle.sin());
        radius * angle.cos()
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_gaussian_blur_keeps_flux_and_skips_missing_samples() {
        let (w, h) = (64, 48);
        let mut plane = vec![0.0_f32; w * h];
        plane[24 * w + 32] = 1.0;
        let blurred = gaussian_blur(&plane, w, h, 2.0);
        assert!((blurred.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        let peak = 1.0 / (2.0 * std::f32::consts::PI * 4.0);
        assert!((blurred[24 * w + 32] - peak).abs() < 0.01 * peak);
        let mut gappy = vec![5.0_f32; w * h];
        gappy[10 * w + 10] = f32::NAN;
        let blurred = gaussian_blur(&gappy, w, h, 3.0);
        assert!(blurred[10 * w + 10].is_nan());
        assert!(
            blurred
                .iter()
                .filter(|v| v.is_finite())
                .all(|v| (v - 5.0).abs() < 1e-4)
        );
        assert_eq!(gaussian_blur(&gappy[..w * h], w, h, 0.0)[5], 5.0);
    }
    use super::*;

    #[test]
    fn distances_are_euclidean() {
        let (width, height) = (9, 7);
        let mut set = vec![false; width * height];
        set[3 * width + 4] = true;
        let distances = distance_to(&set, width, height);
        for y in 0..height {
            for x in 0..width {
                let expected = (((x as f32) - 4.0).powi(2) + ((y as f32) - 3.0).powi(2)).sqrt();
                assert!((distances[y * width + x] - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn push_pull_fills_holes_between_their_neighbours() {
        let (width, height) = (8, 4);
        let mut plane: Vec<f32> = (0..width * height).map(|i| (i % width) as f32).collect();
        for y in 0..height {
            plane[y * width + 3] = f32::NAN;
            plane[y * width + 4] = f32::NAN;
        }
        push_pull_fill(&mut plane, width, height);
        for y in 0..height {
            for x in 3..5 {
                let v = plane[y * width + x];
                assert!(v > 1.5 && v < 5.5, "{v}");
            }
        }
    }

    #[test]
    fn box_mean_ignores_missing_samples() {
        let (width, height) = (5, 5);
        let mut plane = vec![2.0_f32; width * height];
        plane[12] = f32::NAN;
        let mean = box_mean(&plane, width, height, 1);
        assert!(mean.iter().all(|v| (v - 2.0).abs() < 1e-6));
    }

    #[test]
    fn reflection_mirrors_without_repeating_the_edge() {
        let got: Vec<usize> = (-3..7).map(|i| reflect(i, 4)).collect();
        assert_eq!(got, vec![3, 2, 1, 0, 1, 2, 3, 2, 1, 0]);
    }

    #[test]
    fn normal_samples_have_unit_variance() {
        let mut normal = Normal::new(7);
        let samples: Vec<f64> = (0..20_000).map(|_| normal.sample()).collect();
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let variance =
            samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / samples.len() as f64;
        assert!(mean.abs() < 0.03 && (variance - 1.0).abs() < 0.05);
    }
}
