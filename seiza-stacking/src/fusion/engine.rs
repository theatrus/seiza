//! Linear fusion as weights per spatial frequency.
//!
//! Every combination here is `Y(k) = Σ W_i(k) I_i(k)` on the inputs'
//! spectra. For inputs with transfers `P_i` and noise powers `N_i`, the
//! target-PSF least-squares estimate is
//!
//! ```text
//! W_i = P_t · P_i / N_i / (B + λ B(0)),   B = Σ |P_i|² / N_i
//! ```
//!
//! which gives the fused image the target transfer `P_t` wherever the
//! inputs carry information (`B ≫ λ B(0)`), from each input in proportion to
//! the information it holds at that frequency. The weights are then scaled
//! by `1 + λ`, so that at zero frequency the transfer is exactly 1 and
//! fluxes and levels are kept: unscaled, the regularisation would dim
//! everything by `λ`. A weighted mean is the case of constant weights.

use super::fft::{RealFft2, fast_length, frequency};
use super::psf::FusionPsf;
use super::spectrum::NoiseSpectrum;
use super::support::window_reflected;
use rayon::prelude::*;
use rustfft::num_complex::Complex32;

/// One input of one channel, as the weights see it.
#[derive(Clone, Copy)]
pub(crate) struct Model<'a> {
    pub(crate) psf: &'a FusionPsf,
    pub(crate) noise: &'a NoiseSpectrum,
    pub(crate) channel: usize,
    /// A floor added to the noise power: a hundredth of its low-frequency
    /// level. An input resampled onto finer pixels has almost no noise
    /// above its own Nyquist frequency, where its signal is gone too;
    /// dividing one by the other is 0 / 0, and the floor lets its weight
    /// fall smoothly to zero there instead. (A hard cut gives the kernels
    /// long ringing tails.)
    pub(crate) floor: f64,
    /// The input's own Nyquist frequency on the grid, `0.5 / native
    /// scale`, when its pixels are coarser than the grid's: its weight
    /// tapers to zero there, so an undersampled input's aliases are not
    /// read as detail.
    pub(crate) nyquist: Option<f64>,
    /// `(dx, dy)` to move the input by, pixels.
    pub(crate) shift: (f64, f64),
}

impl Model<'_> {
    pub(crate) fn new<'a>(
        psf: &'a FusionPsf,
        noise: &'a NoiseSpectrum,
        channel: usize,
        native_scale: f64,
        shift: (f64, f64),
    ) -> Model<'a> {
        let low = noise.band_level(channel, 0.01, 0.05);
        let low = if low.is_finite() && low > 0.0 {
            low
        } else {
            noise.variance(channel)
        };
        Model {
            psf,
            noise,
            channel,
            floor: 1e-2 * low,
            nyquist: (native_scale > 1.0 + 1e-6).then(|| 0.5 / native_scale),
            shift,
        }
    }

    fn transfer(&self, k: f64) -> f64 {
        self.psf.transfer(self.channel, k)
    }

    fn noise(&self, ky: f64, kx: f64) -> f64 {
        self.noise.power(self.channel, ky, kx) + self.floor
    }

    /// 1 below 0.8 of the Nyquist frequency, falling as a raised cosine to
    /// 0 at it.
    fn band(&self, k: f64) -> f64 {
        match self.nyquist {
            None => 1.0,
            Some(nyquist) => {
                let t = ((k - 0.8 * nyquist) / (0.2 * nyquist)).clamp(0.0, 1.0);
                0.5 + 0.5 * (std::f64::consts::PI * t).cos()
            }
        }
    }

    /// Information per frequency: `band · P² / N`.
    pub(crate) fn information(&self, ky: f64, kx: f64) -> f64 {
        let k = ky.hypot(kx);
        let p = self.transfer(k);
        self.band(k) * p * p / self.noise(ky, kx)
    }
}

/// The transfer a target-PSF combination gives its output.
#[derive(Clone, Copy)]
pub(crate) enum Target<'a> {
    /// A circular Gaussian of this FWHM, pixels.
    #[cfg(test)]
    Gaussian(f64),
    /// One input's own transfer.
    Psf(&'a FusionPsf, usize),
    /// One input's own transfer, widened by a Gaussian of this FWHM: never
    /// sharper than that input at any frequency, whatever its PSF's shape,
    /// so it asks for no detail the input does not hold.
    Widened(&'a FusionPsf, usize, f64),
}

fn gaussian_transfer(fwhm: f64, k: f64) -> f64 {
    let sigma = fwhm / (8.0 * 2.0_f64.ln()).sqrt();
    (-2.0 * (std::f64::consts::PI * sigma * k).powi(2)).exp()
}

impl Target<'_> {
    fn transfer(&self, k: f64) -> f64 {
        match self {
            #[cfg(test)]
            Target::Gaussian(fwhm) => gaussian_transfer(*fwhm, k),
            Target::Psf(psf, channel) => psf.transfer(*channel, k),
            Target::Widened(psf, channel, fwhm) => {
                psf.transfer(*channel, k) * gaussian_transfer(*fwhm, k)
            }
        }
    }
}

/// How one output combines the inputs.
#[derive(Clone)]
pub(crate) enum Combination<'a> {
    /// Least squares for a target transfer, regularised by `lambda · B(0)`.
    TargetPsf { target: Target<'a>, lambda: f64 },
    /// A constant weight per input, summing to 1.
    Weighted(Vec<f64>),
}

/// `(dx, dy)` to move every output by, pixels: back into one input's own
/// frame, for a prediction of that input.
pub(crate) type OutputShift = (f64, f64);

/// Fuse `planes` (complete `width × height` planes, one per model) by each
/// of `combinations`, each output moved by its shift. Frames are padded by
/// reflection by `pad` pixels or more to a quick FFT size, so the
/// transforms' wrap-around does not reach the output.
pub(crate) fn fuse_planes(
    planes: &[&[f32]],
    models: &[Model<'_>],
    width: usize,
    height: usize,
    pad: usize,
    combinations: &[(Combination<'_>, OutputShift)],
) -> Vec<Vec<f32>> {
    // An input's band discounts it only against inputs that reach higher.
    // The input that reaches highest keeps everything it holds: past its
    // Nyquist frequency no input holds more, and cutting it there cuts
    // the output, which rings around every star.
    let widest = models
        .iter()
        .map(|m| m.nyquist.unwrap_or(f64::INFINITY))
        .fold(0.0, f64::max);
    let models: Vec<Model<'_>> = models
        .iter()
        .map(|&m| Model {
            nyquist: m.nyquist.filter(|&n| n < widest),
            ..m
        })
        .collect();
    let models = models.as_slice();
    let padded_width = fast_length(width + 2 * pad);
    let padded_height = fast_length(height + 2 * pad);
    let fft = RealFft2::new(padded_width, padded_height);
    let columns = fft.half_width();
    let frequencies = |row: usize, column: usize| {
        (
            frequency(row, padded_height),
            column as f64 / padded_width as f64,
        )
    };

    // Per target combination, P_t / (B + λ B(0)) at every frequency.
    let scales: Vec<Option<Vec<f32>>> = combinations
        .iter()
        .map(|(combination, _)| match combination {
            Combination::Weighted(_) => None,
            Combination::TargetPsf { target, lambda } => {
                let b0: f64 = models.iter().map(|m| m.information(0.0, 0.0)).sum();
                let mut scale = vec![0.0_f32; padded_height * columns];
                scale
                    .par_chunks_mut(columns)
                    .enumerate()
                    .for_each(|(row, out)| {
                        for (column, value) in out.iter_mut().enumerate() {
                            let (ky, kx) = frequencies(row, column);
                            let b: f64 = models.iter().map(|m| m.information(ky, kx)).sum();
                            *value = (target.transfer(ky.hypot(kx)) * (1.0 + lambda)
                                / (b + lambda * b0)) as f32;
                        }
                    });
                Some(scale)
            }
        })
        .collect();

    let mut sums: Vec<Vec<Complex32>> =
        vec![vec![Complex32::new(0.0, 0.0); padded_height * columns]; combinations.len()];
    for (index, (plane, model)) in planes.iter().zip(models).enumerate() {
        let padded = window_reflected(
            plane,
            width,
            height,
            -(pad as isize),
            -(pad as isize),
            padded_width,
            padded_height,
        );
        let spectrum = fft.forward(&padded);
        drop(padded);
        for (((combination, _), scale), sum) in combinations.iter().zip(&scales).zip(&mut sums) {
            sum.par_chunks_mut(columns)
                .zip(spectrum.par_chunks(columns))
                .enumerate()
                .for_each(|(row, (out, input))| {
                    for column in 0..columns {
                        let (ky, kx) = frequencies(row, column);
                        let phase =
                            -2.0 * std::f64::consts::PI * (kx * model.shift.0 + ky * model.shift.1);
                        let weight = match combination {
                            Combination::Weighted(weights) => weights[index],
                            Combination::TargetPsf { .. } => {
                                let k = ky.hypot(kx);
                                let scale =
                                    f64::from(scale.as_ref().unwrap()[row * columns + column]);
                                scale * model.band(k) * model.transfer(k) / model.noise(ky, kx)
                            }
                        };
                        let w = Complex32::new(
                            (weight * phase.cos()) as f32,
                            (weight * phase.sin()) as f32,
                        );
                        out[column] += w * input[column];
                    }
                });
        }
    }
    drop(scales);

    sums.into_iter()
        .zip(combinations)
        .map(|(mut sum, (_, shift))| {
            if shift.0 != 0.0 || shift.1 != 0.0 {
                sum.par_chunks_mut(columns)
                    .enumerate()
                    .for_each(|(row, out)| {
                        for (column, value) in out.iter_mut().enumerate() {
                            let (ky, kx) = frequencies(row, column);
                            let phase = -2.0 * std::f64::consts::PI * (kx * shift.0 + ky * shift.1);
                            *value *= Complex32::new(phase.cos() as f32, phase.sin() as f32);
                        }
                    });
            }
            let padded = fft.inverse(sum);
            let mut out = vec![0.0_f32; width * height];
            out.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
                let source = (y + pad) * padded_width + pad;
                row.copy_from_slice(&padded[source..source + width]);
            });
            out
        })
        .collect()
}

/// Padding, in pixels, that keeps the kernels' reach inside the frame for
/// inputs whose broadest PSF is `fwhm` pixels wide.
pub(crate) fn padding(fwhm: f64) -> usize {
    (12.0 * fwhm).ceil().clamp(64.0, 512.0) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gaussian_image(
        width: usize,
        height: usize,
        fwhm: f64,
        stars: &[(f64, f64, f64)],
    ) -> Vec<f32> {
        let sigma = fwhm / 2.354_820_045;
        let mut out = vec![0.0_f32; width * height];
        for &(x0, y0, flux) in stars {
            for y in 0..height {
                for x in 0..width {
                    let r2 = (x as f64 - x0).powi(2) + (y as f64 - y0).powi(2);
                    out[y * width + x] += (flux * (-r2 / (2.0 * sigma * sigma)).exp()
                        / (2.0 * std::f64::consts::PI * sigma * sigma))
                        as f32;
                }
            }
        }
        out
    }

    #[test]
    fn equal_weights_of_one_input_return_it() {
        let (width, height) = (96, 80);
        let plane = gaussian_image(width, height, 3.0, &[(40.0, 30.0, 100.0)]);
        let psf = FusionPsf::gaussian(3.0, 1).unwrap();
        let noise = NoiseSpectrum::white(&[0.1]).unwrap();
        let model = Model::new(&psf, &noise, 0, 1.0, (0.0, 0.0));
        let out = fuse_planes(
            &[&plane],
            &[model],
            width,
            height,
            64,
            &[(Combination::Weighted(vec![1.0]), (0.0, 0.0))],
        );
        for (a, b) in plane.iter().zip(&out[0]) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn a_target_psf_combination_gives_the_target_width() {
        let (width, height) = (128, 128);
        let star = [(64.0, 64.0, 1000.0)];
        let sharp = gaussian_image(width, height, 3.0, &star);
        let broad = gaussian_image(width, height, 7.0, &star);
        let (p_sharp, p_broad) = (
            FusionPsf::gaussian(3.0, 1).unwrap(),
            FusionPsf::gaussian(7.0, 1).unwrap(),
        );
        let (n_sharp, n_broad) = (
            NoiseSpectrum::white(&[1.0]).unwrap(),
            NoiseSpectrum::white(&[0.3]).unwrap(),
        );
        let models = [
            Model::new(&p_sharp, &n_sharp, 0, 1.0, (0.0, 0.0)),
            Model::new(&p_broad, &n_broad, 0, 1.0, (0.0, 0.0)),
        ];
        let out = fuse_planes(
            &[&sharp, &broad],
            &models,
            width,
            height,
            64,
            // Little regularisation, so the target is reached at every
            // frequency the inputs carry.
            &[(
                Combination::TargetPsf {
                    target: Target::Gaussian(3.75),
                    lambda: 1e-7,
                },
                (0.0, 0.0),
            )],
        );
        let expected = gaussian_image(width, height, 3.75, &star);
        let peak = expected.iter().copied().fold(0.0_f32, f32::max);
        let worst = out[0]
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(worst < 0.01 * peak, "{worst} of {peak}");
        let flux: f32 = out[0].iter().sum();
        assert!((flux - 1000.0).abs() < 1.0, "{flux}");
    }

    #[test]
    fn shifts_move_inputs_and_outputs() {
        let (width, height) = (96, 96);
        let plane = gaussian_image(width, height, 4.0, &[(48.0, 48.0, 100.0)]);
        let psf = FusionPsf::gaussian(4.0, 1).unwrap();
        let noise = NoiseSpectrum::white(&[0.1]).unwrap();
        let model = Model::new(&psf, &noise, 0, 1.0, (1.5, -0.5));
        let out = fuse_planes(
            &[&plane],
            &[model],
            width,
            height,
            64,
            &[(Combination::Weighted(vec![1.0]), (0.0, 0.0))],
        );
        let expected = gaussian_image(width, height, 4.0, &[(49.5, 47.5, 100.0)]);
        for (a, b) in out[0].iter().zip(&expected) {
            assert!((a - b).abs() < 1e-3);
        }
        let back = fuse_planes(
            &[&plane],
            &[model],
            width,
            height,
            64,
            &[(Combination::Weighted(vec![1.0]), (-1.5, 0.5))],
        );
        for (a, b) in back[0].iter().zip(&plane) {
            assert!((a - b).abs() < 1e-3);
        }
    }
}
