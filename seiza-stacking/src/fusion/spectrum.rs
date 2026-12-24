//! An image's noise power spectrum: how much of its noise lies at each
//! spatial frequency.

use super::FusionError;
use super::fft::{RealFft2, frequency};
use super::support::{
    Normal, block_background, box_mean, channel_plane, mad_sigma, median_in_place,
};
use crate::LinearImage;
use rayon::prelude::*;

/// The largest segment a spectrum is measured in, in pixels a side.
const SEGMENT: usize = 256;
/// The smallest.
const MINIMUM_SEGMENT: usize = 32;
/// Below this frequency, in cycles per pixel, quiet patches of sky still
/// hold faint nebulosity and gradients: [`NoiseSpectrum::measure`] takes the
/// noise as flat there.
const FLAT_BELOW: f64 = 0.08;

/// The noise power spectrum of each channel of an image: its noise
/// variance per pixel at each spatial frequency, so that its mean over all
/// frequencies is the noise variance of one pixel.
///
/// Stacking, drizzle and resampling correlate neighbouring pixels' noise,
/// and an image resampled onto finer pixels than its own has almost no
/// noise above its own pixels' Nyquist frequency. Fusion weighs each input
/// at each frequency by its signal over this spectrum, so the spectrum must
/// be the input's on the grid it is fused on: measure it on the native
/// master ([`Self::measure`]), make a noise image of it there
/// ([`Self::realize`]), resample that as the master was resampled, and
/// measure the result ([`Self::measure_noise`]).
/// [`FusionInput::prepare`](super::FusionInput::prepare) does all of this.
#[derive(Clone, Debug, PartialEq)]
pub struct NoiseSpectrum {
    /// Segment size: each channel holds `size × (size / 2 + 1)` powers, the
    /// half spectrum of a `size`-pixel square, rows first.
    size: usize,
    channels: Vec<Vec<f32>>,
}

impl NoiseSpectrum {
    /// White noise of standard deviation `sigmas[c]` in channel `c`: the
    /// same power at every frequency. Refuses an empty list, or a sigma that
    /// is not finite and positive.
    pub fn white(sigmas: &[f64]) -> Result<Self, FusionError> {
        if sigmas.is_empty() || sigmas.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return Err(FusionError::Option(
                "white noise needs a finite, positive sigma for each channel",
            ));
        }
        let size = MINIMUM_SEGMENT;
        let bins = size * (size / 2 + 1);
        Ok(Self {
            size,
            channels: sigmas.iter().map(|s| vec![(s * s) as f32; bins]).collect(),
        })
    }

    /// Measure the noise of a master from its quietest patches of sky.
    ///
    /// The image is cut into squares of up to 256 pixels. In each, the
    /// coarse background is taken away, stars (compact excesses over a
    /// 9-pixel mean) are masked, and the squares with the least structure,
    /// the quietest fifth, are averaged into one spectrum. Below 0.08 cycles
    /// per pixel even quiet squares hold faint nebulosity, so the noise is
    /// taken as flat there, at its level just above.
    ///
    /// Use it on a master in its own pixels, before any resampling. Refuses
    /// an image too small for a 32-pixel square, or with fewer than four
    /// squares of sky.
    pub fn measure(image: &LinearImage) -> Result<Self, FusionError> {
        Self::measure_at_depth(image, None)
    }

    /// [`Self::measure`] for a master that is not equally deep everywhere:
    /// the noise it has where `depth`, one value for each pixel, is 1.
    pub(crate) fn measure_at_depth(
        image: &LinearImage,
        depth: Option<&[f32]>,
    ) -> Result<Self, FusionError> {
        let size = segment_size(image.width, image.height)?;
        let channels = (0..image.channels)
            .map(|channel| {
                let plane = channel_plane(&image.data, image.channels, channel);
                quiet_spectrum(&plane, depth, image.width, image.height, size)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { size, channels })
    }

    /// Measure the spectrum of an image that holds noise alone, such as a
    /// [`Self::realize`]d noise image after resampling, from every square
    /// of finite samples (Welch's method, half-overlapping Hann-windowed
    /// squares). Refuses an image with no 32-pixel square of finite samples.
    pub fn measure_noise(noise: &LinearImage) -> Result<Self, FusionError> {
        let size = segment_size(noise.width, noise.height)?;
        let channels = (0..noise.channels)
            .map(|channel| {
                let plane = channel_plane(&noise.data, noise.channels, channel);
                welch(&plane, noise.width, noise.height, size)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { size, channels })
    }

    /// A `width × height` image of Gaussian noise with this spectrum, the
    /// same for the same `seed`.
    pub fn realize(
        &self,
        width: usize,
        height: usize,
        seed: u64,
    ) -> Result<LinearImage, FusionError> {
        if width == 0 || height == 0 {
            return Err(FusionError::Option(
                "a noise image needs at least one pixel",
            ));
        }
        let fft = RealFft2::new(width, height);
        let half = fft.half_width();
        let mut data = vec![0.0_f32; width * height * self.channels.len()];
        for channel in 0..self.channels.len() {
            let mut normal = Normal::new(seed.wrapping_mul(31).wrapping_add(channel as u64));
            let white: Vec<f32> = (0..width * height)
                .map(|_| normal.sample() as f32)
                .collect();
            let mut spectrum = fft.forward(&white);
            spectrum
                .par_chunks_mut(half)
                .enumerate()
                .for_each(|(row, bins)| {
                    let ky = frequency(row, height);
                    for (column, bin) in bins.iter_mut().enumerate() {
                        let kx = column as f64 / width as f64;
                        *bin *= self.power(channel, ky, kx).max(0.0).sqrt() as f32;
                    }
                });
            let plane = fft.inverse(spectrum);
            for (i, value) in plane.into_iter().enumerate() {
                data[i * self.channels.len() + channel] = value;
            }
        }
        LinearImage::new(width, height, self.channels.len(), data)
            .map_err(|error| FusionError::Image(error.to_string()))
    }

    /// The spectrum of this noise multiplied by `sqrt(factor)`.
    pub(crate) fn scaled(&self, factor: f64) -> Self {
        Self {
            size: self.size,
            channels: self
                .channels
                .iter()
                .map(|powers| {
                    powers
                        .iter()
                        .map(|&p| (f64::from(p) * factor) as f32)
                        .collect()
                })
                .collect(),
        }
    }

    /// Channels the spectrum describes.
    pub fn channels(&self) -> usize {
        self.channels.len()
    }

    /// Noise variance of one pixel of `channel`: the spectrum's mean.
    pub fn variance(&self, channel: usize) -> f64 {
        let powers = &self.channels[channel];
        let half = self.size / 2 + 1;
        // Columns other than 0 and (for an even size) the last stand for
        // themselves and their mirror images.
        let mut sum = 0.0_f64;
        for row in 0..self.size {
            for column in 0..half {
                let twice = column != 0 && !(self.size.is_multiple_of(2) && column == half - 1);
                let weight = if twice { 2.0 } else { 1.0 };
                sum += weight * f64::from(powers[row * half + column]);
            }
        }
        sum / (self.size * self.size) as f64
    }

    /// Noise power of `channel` at frequency `(ky, kx)` in cycles per pixel,
    /// interpolated bilinearly between the measured bins.
    pub(crate) fn power(&self, channel: usize, ky: f64, kx: f64) -> f64 {
        let powers = &self.channels[channel];
        let size = self.size;
        let half = size / 2 + 1;
        // The spectrum is Hermitian: P(ky, kx) = P(-ky, -kx).
        let (ky, kx) = if kx < 0.0 { (-ky, -kx) } else { (ky, kx) };
        // Rows in order of frequency, -1/2 to 1/2, as fractional indices.
        let fy = ((ky + 0.5) * size as f64).clamp(0.0, (size - 1) as f64);
        let fx = (kx * size as f64).clamp(0.0, (half - 1) as f64);
        let (y0, x0) = (fy.floor() as usize, fx.floor() as usize);
        let (y1, x1) = ((y0 + 1).min(size - 1), (x0 + 1).min(half - 1));
        let (ty, tx) = (fy - y0 as f64, fx - x0 as f64);
        // Ordered row r, frequency r / size - 1/2, is FFT row
        // (r + size / 2) mod size; sizes are powers of two.
        let row = |ordered: usize| (ordered + size.div_ceil(2)) % size;
        let at = |r: usize, c: usize| f64::from(powers[row(r) * half + c]);
        (at(y0, x0) * (1.0 - tx) + at(y0, x1) * tx) * (1.0 - ty)
            + (at(y1, x0) * (1.0 - tx) + at(y1, x1) * tx) * ty
    }

    /// Mean power of `channel` over frequencies between `low` and `high`
    /// cycles per pixel.
    pub(crate) fn band_level(&self, channel: usize, low: f64, high: f64) -> f64 {
        let size = self.size;
        let half = size / 2 + 1;
        let mut values = Vec::new();
        for row in 0..size {
            let ky = frequency(row, size);
            for column in 0..half {
                let kx = column as f64 / size as f64;
                let k = ky.hypot(kx);
                if k > low && k < high {
                    values.push(self.channels[channel][row * half + column]);
                }
            }
        }
        f64::from(median_in_place(&mut values))
    }
}

/// The segment size for an image: up to 256, a power of two, at most a
/// quarter of the shorter side.
fn segment_size(width: usize, height: usize) -> Result<usize, FusionError> {
    let shorter = width.min(height);
    let mut size = SEGMENT;
    // At least four squares a side, so the quietest can be chosen and
    // several averaged.
    while size > MINIMUM_SEGMENT && size * 4 > shorter {
        size /= 2;
    }
    if size > shorter {
        return Err(FusionError::Noise(
            "the image is too small to measure its noise",
        ));
    }
    Ok(size)
}

/// Each power averaged with its eight neighbours in frequency, the
/// spectrum's symmetry giving the neighbours of the zero column. A single
/// periodogram bin scatters by its own size; a spectrum measured from a
/// few dozen squares still scatters by a fifth, and weights made from it
/// would carry that scatter into the fused image as faint patterns.
fn smooth(powers: &[f64], size: usize) -> Vec<f64> {
    let half = size / 2 + 1;
    let at = |row: isize, column: isize| -> f64 {
        let (row, column) = if column < 0 {
            (-row, -column)
        } else {
            (row, column)
        };
        let column = (column as usize).min(half - 1);
        let row = row.rem_euclid(size as isize) as usize;
        powers[row * half + column]
    };
    let mut out = vec![0.0; powers.len()];
    for row in 0..size {
        for column in 0..half {
            let mut sum = 0.0;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    sum += at(row as isize + dy, column as isize + dx);
                }
            }
            out[row * half + column] = sum / 9.0;
        }
    }
    out
}

fn hann(size: usize) -> Vec<f64> {
    (0..size)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (size - 1) as f64).cos())
        .collect()
}

/// The windowed periodogram of one square, `|FFT(values · window)|²`,
/// unnormalised.
fn periodogram(fft: &RealFft2, values: &[f32]) -> Vec<f64> {
    fft.forward(values)
        .iter()
        .map(|bin| f64::from(bin.norm_sqr()))
        .collect()
}

fn quiet_spectrum(
    plane: &[f32],
    depth: Option<&[f32]>,
    width: usize,
    height: usize,
    size: usize,
) -> Result<Vec<f32>, FusionError> {
    let background = block_background(plane, width, height, 32);
    let mut residual: Vec<f32> = plane.iter().zip(&background).map(|(v, b)| v - b).collect();
    // Stars: compact excess over a 9-pixel mean, so smooth nebulosity is
    // not masked.
    let local = box_mean(plane, width, height, 4);
    let mut high_pass: Vec<f32> = plane.iter().zip(&local).map(|(v, m)| v - m).collect();
    // The noise as it would be at a depth of 1, so that the deepest part
    // does not pass for the quietest sky.
    if let Some(depth) = depth {
        for values in [&mut residual, &mut high_pass] {
            for (value, depth) in values.iter_mut().zip(depth) {
                *value *= depth.sqrt();
            }
        }
    }
    let sigma = {
        let sample: Vec<f32> = high_pass.iter().step_by(3).copied().collect();
        mad_sigma(&sample)
    };
    if !(sigma.is_finite() && sigma > 0.0) {
        return Err(FusionError::Noise("the image holds no measurable noise"));
    }
    let bright: Vec<bool> = high_pass.iter().map(|&v| v > 4.0 * sigma).collect();
    let stars = super::support::dilate(&bright, width, height, 3.0);

    let margin = 32.min((width - size) / 2).min((height - size) / 2);
    let mut squares = Vec::new();
    let mut y = margin;
    while y + size + margin <= height {
        let mut x = margin;
        while x + size + margin <= width {
            let mut masked = 0usize;
            let mut usable = true;
            let mut unmasked_high = Vec::new();
            let mut unmasked_residual = Vec::new();
            for sy in y..y + size {
                for sx in x..x + size {
                    let i = sy * width + sx;
                    if !plane[i].is_finite() || plane[i] == 0.0 {
                        usable = false;
                        break;
                    }
                    if stars[i] {
                        masked += 1;
                    } else {
                        unmasked_high.push(high_pass[i]);
                        unmasked_residual.push(residual[i]);
                    }
                }
                if !usable {
                    break;
                }
            }
            if usable && (masked as f64) <= 0.35 * (size * size) as f64 && unmasked_high.len() > 16
            {
                let spread = {
                    let n = unmasked_residual.len() as f64;
                    let mean = unmasked_residual.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
                    (unmasked_residual
                        .iter()
                        .map(|&v| (f64::from(v) - mean).powi(2))
                        .sum::<f64>()
                        / n)
                        .sqrt()
                };
                let score = f64::from(mad_sigma(&unmasked_high)) + 0.5 * spread;
                squares.push((score, x, y));
            }
            x += size;
        }
        y += size;
    }
    if squares.len() < 4 {
        return Err(FusionError::Noise(
            "the image has too few patches of sky to measure its noise",
        ));
    }
    squares.sort_by(|a, b| a.0.total_cmp(&b.0));
    let keep = (squares.len() / 5).max(8).min(squares.len());
    let fft = RealFft2::new(size, size);
    let window = hann(size);
    let half = size / 2 + 1;
    let sums: Vec<Vec<f64>> = squares[..keep]
        .par_iter()
        .map(|&(_, x, y)| {
            let mut values: Vec<f32> = Vec::with_capacity(size * size);
            let mut unmasked = Vec::new();
            for sy in y..y + size {
                for sx in x..x + size {
                    let i = sy * width + sx;
                    if !stars[i] {
                        unmasked.push(residual[i]);
                    }
                }
            }
            let centre = median_in_place(&mut unmasked);
            let mut weight = 0.0_f64;
            for (row, sy) in (y..y + size).enumerate() {
                for (column, sx) in (x..x + size).enumerate() {
                    let i = sy * width + sx;
                    let w = window[row] * window[column];
                    if stars[i] {
                        values.push(0.0);
                    } else {
                        values.push(((f64::from(residual[i] - centre)) * w) as f32);
                        weight += w * w;
                    }
                }
            }
            periodogram(&fft, &values)
                .into_iter()
                .map(|p| p / weight)
                .collect()
        })
        .collect();
    let mut powers = vec![0.0_f64; size * half];
    for sum in &sums {
        for (total, value) in powers.iter_mut().zip(sum) {
            *total += value;
        }
    }
    for value in &mut powers {
        *value /= keep as f64;
    }
    let mut powers = smooth(&powers, size);
    // Flat below FLAT_BELOW, at the level just above it.
    let mut band = Vec::new();
    for row in 0..size {
        let ky = frequency(row, size);
        for column in 0..half {
            let k = ky.hypot(column as f64 / size as f64);
            if (FLAT_BELOW..1.5 * FLAT_BELOW).contains(&k) {
                band.push(powers[row * half + column]);
            }
        }
    }
    let level = band.iter().sum::<f64>() / band.len().max(1) as f64;
    for row in 0..size {
        let ky = frequency(row, size);
        for column in 0..half {
            if ky.hypot(column as f64 / size as f64) < FLAT_BELOW {
                powers[row * half + column] = level;
            }
        }
    }
    Ok(powers.into_iter().map(|p| p as f32).collect())
}

fn welch(plane: &[f32], width: usize, height: usize, size: usize) -> Result<Vec<f32>, FusionError> {
    let step = size / 2;
    let mut corners = Vec::new();
    let mut y = 0;
    while y + size <= height {
        let mut x = 0;
        while x + size <= width {
            let finite = (y..y + size).all(|sy| {
                plane[sy * width + x..sy * width + x + size]
                    .iter()
                    .all(|v| v.is_finite())
            });
            if finite {
                corners.push((x, y));
            }
            x += step;
        }
        y += step;
    }
    if corners.is_empty() {
        return Err(FusionError::Noise(
            "the noise image has no square of finite samples to measure",
        ));
    }
    let fft = RealFft2::new(size, size);
    let window = hann(size);
    let weight: f64 = window.iter().map(|w| w * w).sum::<f64>().powi(2);
    let half = size / 2 + 1;
    let sums: Vec<Vec<f64>> = corners
        .par_iter()
        .map(|&(x, y)| {
            let mut mean = 0.0_f64;
            for sy in y..y + size {
                for sx in x..x + size {
                    mean += f64::from(plane[sy * width + sx]);
                }
            }
            mean /= (size * size) as f64;
            let mut values = Vec::with_capacity(size * size);
            for (row, sy) in (y..y + size).enumerate() {
                for (column, sx) in (x..x + size).enumerate() {
                    values.push(
                        ((f64::from(plane[sy * width + sx]) - mean) * window[row] * window[column])
                            as f32,
                    );
                }
            }
            periodogram(&fft, &values)
                .into_iter()
                .map(|p| p / weight)
                .collect()
        })
        .collect();
    let mut powers = vec![0.0_f64; size * half];
    for sum in &sums {
        for (total, value) in powers.iter_mut().zip(sum) {
            *total += value;
        }
    }
    for value in &mut powers {
        *value /= corners.len() as f64;
    }
    // Each square's mean was taken away, so the zero-frequency bin holds no
    // noise: take its neighbours' level, the noise being flat there.
    let neighbours = [half, 1, (size - 1) * half, half + 1, (size - 1) * half + 1];
    powers[0] = neighbours.iter().map(|&i| powers[i]).sum::<f64>() / neighbours.len() as f64;
    let powers = smooth(&powers, size);
    Ok(powers.into_iter().map(|p| p as f32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_noise_measures_flat_at_its_variance() {
        let spectrum = NoiseSpectrum::white(&[2.0]).unwrap();
        let noise = spectrum.realize(1024, 1024, 3).unwrap();
        let measured = NoiseSpectrum::measure_noise(&noise).unwrap();
        assert!(
            (measured.variance(0) - 4.0).abs() < 0.2,
            "{}",
            measured.variance(0)
        );
        for (ky, kx) in [(0.0, 0.05), (0.2, 0.1), (-0.4, 0.3), (0.45, 0.45)] {
            let power = measured.power(0, ky, kx);
            assert!((power - 4.0).abs() < 0.4, "{ky},{kx}: {power}");
        }
    }

    #[test]
    fn a_realized_spectrum_measures_back() {
        // Noise smoothed by a 3-tap kernel along x: power 4 cos²(π kx) / ...
        const N: usize = 1024;
        let white = NoiseSpectrum::white(&[1.0])
            .unwrap()
            .realize(N, N, 9)
            .unwrap();
        let mut smoothed = white.clone();
        for y in 0..N {
            for x in 0..N {
                let left = white.data[y * N + (x + N - 1) % N];
                let right = white.data[y * N + (x + 1) % N];
                smoothed.data[y * N + x] = 0.25 * left + 0.5 * white.data[y * N + x] + 0.25 * right;
            }
        }
        let measured = NoiseSpectrum::measure_noise(&smoothed).unwrap();
        let again = measured.realize(N, N, 4).unwrap();
        let back = NoiseSpectrum::measure_noise(&again).unwrap();
        for kx in [0.0, 0.1, 0.25, 0.4] {
            let expected = (std::f64::consts::PI * kx).cos().powi(4);
            let got = back.power(0, 0.05, kx);
            assert!(
                (got - expected).abs() < 0.1 * expected.max(0.2),
                "{kx}: {got} vs {expected}"
            );
        }
    }

    #[test]
    fn quiet_sky_measures_its_noise_past_stars() {
        let spectrum = NoiseSpectrum::white(&[0.5]).unwrap();
        let mut image = spectrum.realize(1024, 1024, 11).unwrap();
        for star in 0..40 {
            let (cx, cy) = (30 + (star * 97) % 960, 30 + (star * 61) % 960);
            for dy in -6_isize..=6 {
                for dx in -6_isize..=6 {
                    let r2 = (dx * dx + dy * dy) as f32;
                    let i = (cy as isize + dy) as usize * 1024 + (cx as isize + dx) as usize;
                    image.data[i] += 200.0 * (-r2 / 4.5).exp();
                }
            }
        }
        for value in &mut image.data {
            *value += 100.0;
        }
        let measured = NoiseSpectrum::measure(&image).unwrap();
        assert!(
            (measured.variance(0) - 0.25).abs() < 0.04,
            "{}",
            measured.variance(0)
        );
    }
}
