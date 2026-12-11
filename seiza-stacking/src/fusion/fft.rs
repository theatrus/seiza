//! Two-dimensional real FFTs of whole frames, on `rustfft`.
//!
//! A real `height × width` plane has a Hermitian spectrum, so only its
//! `height × (width / 2 + 1)` half is kept: rows are transformed two at a
//! time as the real and imaginary parts of one complex row, and the half
//! spectrum's columns as complex columns. Frequencies are in cycles per
//! pixel: row `r` of the half spectrum is `ky = r / height` (less 1 above
//! the middle), column `c` is `kx = c / width`.

use rayon::prelude::*;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

/// The smallest length at or above `length` whose prime factors are all 2,
/// 3, 5 or 7, which `rustfft` transforms quickly.
pub(crate) fn fast_length(length: usize) -> usize {
    let mut candidate = length.max(1);
    loop {
        let mut rest = candidate;
        for factor in [2, 3, 5, 7] {
            while rest.is_multiple_of(factor) {
                rest /= factor;
            }
        }
        if rest == 1 {
            return candidate;
        }
        candidate += 1;
    }
}

/// Signed frequency, in cycles per sample, of bin `index` of an FFT of
/// `length` samples.
pub(crate) fn frequency(index: usize, length: usize) -> f64 {
    let signed = if index <= length / 2 {
        index as f64
    } else {
        index as f64 - length as f64
    };
    signed / length as f64
}

/// Plans for the transforms of one frame size.
pub(crate) struct RealFft2 {
    pub(crate) width: usize,
    pub(crate) height: usize,
    rows: Arc<dyn Fft<f32>>,
    rows_inverse: Arc<dyn Fft<f32>>,
    columns: Arc<dyn Fft<f32>>,
    columns_inverse: Arc<dyn Fft<f32>>,
}

impl RealFft2 {
    pub(crate) fn new(width: usize, height: usize) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        Self {
            width,
            height,
            rows: planner.plan_fft_forward(width),
            rows_inverse: planner.plan_fft_inverse(width),
            columns: planner.plan_fft_forward(height),
            columns_inverse: planner.plan_fft_inverse(height),
        }
    }

    /// Columns of the half spectrum.
    pub(crate) fn half_width(&self) -> usize {
        self.width / 2 + 1
    }

    /// The half spectrum of `plane`, `height` rows of
    /// [`Self::half_width`] bins.
    pub(crate) fn forward(&self, plane: &[f32]) -> Vec<Complex32> {
        let (width, height, half) = (self.width, self.height, self.half_width());
        debug_assert_eq!(plane.len(), width * height);
        let mut spectrum = vec![Complex32::new(0.0, 0.0); height * half];
        spectrum
            .par_chunks_mut(2 * half)
            .enumerate()
            .for_each(|(pair, out)| {
                let top = 2 * pair;
                let bottom = (top + 1 < height).then_some(top + 1);
                let mut row: Vec<Complex32> = (0..width)
                    .map(|x| {
                        let im = bottom.map_or(0.0, |b| plane[b * width + x]);
                        Complex32::new(plane[top * width + x], im)
                    })
                    .collect();
                self.rows.process(&mut row);
                // Z = X + iY with X, Y real: X[k] = (Z[k] + conj Z[-k]) / 2,
                // Y[k] = (Z[k] - conj Z[-k]) / 2i.
                for k in 0..half {
                    let z = row[k];
                    let mirror = row[(width - k) % width].conj();
                    out[k] = (z + mirror) * 0.5;
                    if bottom.is_some() {
                        let difference = z - mirror;
                        out[half + k] = Complex32::new(difference.im * 0.5, -difference.re * 0.5);
                    }
                }
            });
        self.columns_pass(&mut spectrum, &self.columns);
        spectrum
    }

    /// The plane whose half spectrum is `spectrum`, normalised, so that
    /// `inverse(forward(x)) == x`. Consumes `spectrum` as scratch.
    pub(crate) fn inverse(&self, mut spectrum: Vec<Complex32>) -> Vec<f32> {
        let (width, height, half) = (self.width, self.height, self.half_width());
        debug_assert_eq!(spectrum.len(), height * half);
        self.columns_pass(&mut spectrum, &self.columns_inverse);
        let scale = 1.0 / (width as f32 * height as f32);
        let mut plane = vec![0.0_f32; width * height];
        plane
            .par_chunks_mut(2 * width)
            .enumerate()
            .for_each(|(pair, out)| {
                let top = 2 * pair;
                let has_bottom = top + 1 < height;
                let x_half = &spectrum[top * half..(top + 1) * half];
                let y_half = has_bottom.then(|| &spectrum[(top + 1) * half..(top + 2) * half]);
                // Each row's full spectrum from its half: S[-k] = conj S[k].
                let full = |half_row: &[Complex32], k: usize| {
                    if k < half {
                        half_row[k]
                    } else {
                        half_row[width - k].conj()
                    }
                };
                let mut row: Vec<Complex32> = (0..width)
                    .map(|k| {
                        let x = full(x_half, k);
                        match y_half {
                            Some(y_half) => {
                                let y = full(y_half, k);
                                // X + iY
                                Complex32::new(x.re - y.im, x.im + y.re)
                            }
                            None => x,
                        }
                    })
                    .collect();
                self.rows_inverse.process(&mut row);
                for (x, value) in row.iter().enumerate() {
                    out[x] = value.re * scale;
                    if has_bottom {
                        out[width + x] = value.im * scale;
                    }
                }
            });
        plane
    }

    /// Transform every column of a half spectrum with `plan`.
    fn columns_pass(&self, spectrum: &mut [Complex32], plan: &Arc<dyn Fft<f32>>) {
        let (height, half) = (self.height, self.half_width());
        // Blocks of columns, gathered into contiguous buffers so each column
        // transforms in cache.
        const BLOCK: usize = 16;
        let blocks: Vec<usize> = (0..half).step_by(BLOCK).collect();
        let columns: Vec<(usize, Vec<Complex32>)> = blocks
            .par_iter()
            .map(|&start| {
                let count = BLOCK.min(half - start);
                let mut buffer = vec![Complex32::new(0.0, 0.0); count * height];
                for y in 0..height {
                    let row = &spectrum[y * half + start..y * half + start + count];
                    for (c, &value) in row.iter().enumerate() {
                        buffer[c * height + y] = value;
                    }
                }
                plan.process(&mut buffer);
                (start, buffer)
            })
            .collect();
        spectrum
            .par_chunks_mut(half)
            .enumerate()
            .for_each(|(y, row)| {
                for (start, buffer) in &columns {
                    let count = buffer.len() / height;
                    for c in 0..count {
                        row[start + c] = buffer[c * height + y];
                    }
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(width: usize, height: usize) -> Vec<f32> {
        (0..width * height)
            .map(|i| ((i * 7919 % 101) as f32 - 50.0) / 13.0 + (i % width) as f32 * 0.01)
            .collect()
    }

    #[test]
    fn a_round_trip_returns_the_plane_for_odd_and_even_sizes() {
        for (width, height) in [(8, 6), (9, 7), (16, 5), (63, 63), (30, 1)] {
            let fft = RealFft2::new(width, height);
            let original = plane(width, height);
            let back = fft.inverse(fft.forward(&original));
            for (a, b) in original.iter().zip(&back) {
                assert!((a - b).abs() < 1e-4, "{width}x{height}: {a} != {b}");
            }
        }
    }

    #[test]
    fn the_half_spectrum_matches_a_direct_transform() {
        let (width, height) = (6, 5);
        let data = plane(width, height);
        let spectrum = RealFft2::new(width, height).forward(&data);
        let half = width / 2 + 1;
        for ky in 0..height {
            for kx in 0..half {
                let mut sum = (0.0_f64, 0.0_f64);
                for y in 0..height {
                    for x in 0..width {
                        let phase = -2.0
                            * std::f64::consts::PI
                            * (ky as f64 * y as f64 / height as f64
                                + kx as f64 * x as f64 / width as f64);
                        let value = f64::from(data[y * width + x]);
                        sum.0 += value * phase.cos();
                        sum.1 += value * phase.sin();
                    }
                }
                let got = spectrum[ky * half + kx];
                assert!((f64::from(got.re) - sum.0).abs() < 1e-3);
                assert!((f64::from(got.im) - sum.1).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn fast_lengths_have_small_factors() {
        assert_eq!(fast_length(1), 1);
        assert_eq!(fast_length(11), 12);
        assert_eq!(fast_length(97), 98);
        assert_eq!(fast_length(7425), 7500);
    }
}
