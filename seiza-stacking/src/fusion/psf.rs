//! Point spread functions as fusion uses them, measured from stars all the
//! inputs share, or each from its own where they share too few, and the
//! residual registration the stars show.

use super::FusionError;
use super::fft::RealFft2;
use super::support::{distance_to, median_in_place};
use rayon::prelude::*;
use rustfft::num_complex::Complex32;
use std::borrow::Cow;

/// Nodes of a radial transfer table, from 0 to [`K_MAX`] cycles per pixel.
const NODES: usize = 512;
/// The highest frequency on a grid, at its corners: `√2 / 2`.
const K_MAX: f64 = 0.7072;
/// Side of the stamps stars are stacked in.
const STAMP: usize = 63;
/// Side of the zero-padded square a stamp's transfer is read from.
const OTF_PAD: usize = 256;

/// A point spread function, per channel, as fusion uses it: its modulation
/// transfer function averaged around each frequency (a stacked star's
/// two-dimensional transfer is noisy far from the axes, and weights made
/// from noise give speckled kernels), and its full width at half maximum.
#[derive(Clone, Debug, PartialEq)]
pub struct FusionPsf {
    channels: Vec<RadialPsf>,
}

#[derive(Clone, Debug, PartialEq)]
struct RadialPsf {
    /// Transfer at `i · K_MAX / (NODES - 1)` cycles per pixel; 1 at 0.
    transfer: Vec<f32>,
    /// Full width at half maximum, pixels.
    fwhm: f64,
}

impl FusionPsf {
    /// A circular Gaussian of `fwhm` pixels in each of `channels` channels.
    /// Refuses a width that is not finite and positive, or no channels.
    pub fn gaussian(fwhm: f64, channels: usize) -> Result<Self, FusionError> {
        if !(fwhm.is_finite() && fwhm > 0.0) || channels == 0 {
            return Err(FusionError::Option(
                "a Gaussian PSF needs a finite, positive width and at least one channel",
            ));
        }
        let sigma = fwhm / (8.0 * 2.0_f64.ln()).sqrt();
        let transfer = (0..NODES)
            .map(|i| {
                let k = i as f64 * K_MAX / (NODES - 1) as f64;
                (-2.0 * (std::f64::consts::PI * sigma * k).powi(2)).exp() as f32
            })
            .collect();
        Ok(Self {
            channels: vec![RadialPsf { transfer, fwhm }; channels],
        })
    }

    /// A PSF from a stamp: `size × size` samples per channel, interleaved
    /// (as [`LinearImage`](crate::LinearImage) holds them), centred on the
    /// middle pixel, `size` odd. Its background should be zero; its scale
    /// does not matter. A [`PsfField`] stamp from `seiza-stars` serves.
    ///
    /// Refuses an even or zero `size`, a buffer of the wrong length, or a
    /// stamp whose samples do not sum to a positive value.
    ///
    /// [`PsfField`]: https://docs.rs/seiza-stars
    pub fn from_stamp(stamp: &[f32], size: usize, channels: usize) -> Result<Self, FusionError> {
        if size == 0
            || size.is_multiple_of(2)
            || channels == 0
            || stamp.len() != size * size * channels
        {
            return Err(FusionError::Option(
                "a PSF stamp is an odd-sized square with one sample per pixel and channel",
            ));
        }
        let channels = (0..channels)
            .map(|channel| {
                let plane: Vec<f32> = stamp
                    .iter()
                    .skip(channel)
                    .step_by(channels)
                    .copied()
                    .collect();
                radial_psf(&plane, size)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { channels })
    }

    /// Channels the PSF describes.
    pub fn channels(&self) -> usize {
        self.channels.len()
    }

    /// Full width at half maximum of `channel`, in pixels: the diameter of
    /// the circle with the area of the region above half the peak, on a
    /// finely interpolated stamp (exact for a round star, the geometric mean
    /// of the widths of an elongated one).
    pub fn fwhm(&self, channel: usize) -> f64 {
        self.channels[channel].fwhm
    }

    /// Modulation transfer of `channel` at `k` cycles per pixel.
    pub(crate) fn transfer(&self, channel: usize, k: f64) -> f64 {
        let table = &self.channels[channel].transfer;
        let position = (k / K_MAX * (NODES - 1) as f64).clamp(0.0, (NODES - 1) as f64);
        let i = (position.floor() as usize).min(NODES - 2);
        let t = position - i as f64;
        f64::from(table[i]) * (1.0 - t) + f64::from(table[i + 1]) * t
    }

    fn mean_fwhm(&self) -> f64 {
        self.channels.iter().map(|c| c.fwhm).sum::<f64>() / self.channels.len() as f64
    }
}

/// A radial PSF from one channel's odd-sized stamp.
fn radial_psf(plane: &[f32], size: usize) -> Result<RadialPsf, FusionError> {
    let total: f64 = plane.iter().map(|&v| f64::from(v)).sum();
    if !(total.is_finite() && total > 0.0) {
        return Err(FusionError::Option(
            "a PSF stamp must sum to a positive value",
        ));
    }
    let pad = OTF_PAD.max(2 * size);
    let mut padded = vec![0.0_f32; pad * pad];
    let half = size / 2;
    for y in 0..size {
        for x in 0..size {
            // The stamp's middle at the origin, wrapping round.
            let (py, px) = ((y + pad - half) % pad, (x + pad - half) % pad);
            padded[py * pad + px] = (f64::from(plane[y * size + x]) / total) as f32;
        }
    }
    let fft = RealFft2::new(pad, pad);
    let spectrum = fft.forward(&padded);
    let columns = fft.half_width();
    let magnitude = |ky: f64, kx: f64| -> f64 {
        let (ky, kx) = if kx < 0.0 { (-ky, -kx) } else { (ky, kx) };
        let fy = ky * pad as f64;
        let fx = (kx * pad as f64).min((columns - 1) as f64);
        let (y0, x0) = (fy.floor(), fx.floor());
        let (ty, tx) = (fy - y0, fx - x0);
        let at = |y: f64, x: f64| {
            let row = (y as isize).rem_euclid(pad as isize) as usize;
            let column = (x as usize).min(columns - 1);
            f64::from(spectrum[row * columns + column].norm())
        };
        (at(y0, x0) * (1.0 - tx) + at(y0, x0 + 1.0) * tx) * (1.0 - ty)
            + (at(y0 + 1.0, x0) * (1.0 - tx) + at(y0 + 1.0, x0 + 1.0) * tx) * ty
    };
    const ANGLES: usize = 48;
    let transfer: Vec<f32> = (0..NODES)
        .map(|i| {
            let k = i as f64 * K_MAX / (NODES - 1) as f64;
            if i == 0 {
                return 1.0;
            }
            let mut sum = 0.0;
            for a in 0..ANGLES {
                // Half a turn: the transfer is symmetric through the origin.
                let theta = std::f64::consts::PI * (a as f64 + 0.5) / ANGLES as f64;
                let (ky, kx) = (k * theta.sin(), k * theta.cos());
                // Beyond the grid's Nyquist square the bins wrap: clamp.
                sum += magnitude(ky.clamp(-0.5, 0.5), kx.clamp(-0.5, 0.5));
            }
            (sum / ANGLES as f64) as f32
        })
        .collect();
    Ok(RadialPsf {
        transfer,
        fwhm: half_maximum_width(plane, size),
    })
}

/// FWHM of an odd-sized stamp: the circle with the area above half the
/// peak, measured on the stamp's middle 41 pixels interpolated eight times
/// finer by zero-padding its spectrum.
fn half_maximum_width(plane: &[f32], size: usize) -> f64 {
    const UP: usize = 8;
    let n = size.min(41) | 1;
    let offset = (size - n) / 2;
    let mut core = vec![0.0_f32; n * n];
    for y in 0..n {
        for x in 0..n {
            core[y * n + x] = plane[(y + offset) * size + x + offset];
        }
    }
    let small = RealFft2::new(n, n);
    let spectrum = small.forward(&core);
    let m = n * UP;
    let big = RealFft2::new(m, m);
    let (small_half, big_half) = (small.half_width(), big.half_width());
    let mut padded = vec![Complex32::new(0.0, 0.0); m * big_half];
    let positive = n / 2;
    for row in 0..n {
        // Rows above the middle hold negative frequencies: move them to the
        // bottom of the larger spectrum. An odd size has no Nyquist row.
        let target = if row <= positive { row } else { m - (n - row) };
        for column in 0..small_half {
            padded[target * big_half + column] = spectrum[row * small_half + column];
        }
    }
    let fine: Vec<f32> = big
        .inverse(padded)
        .into_iter()
        .map(|v| v * (UP * UP) as f32)
        .collect();
    let mut peak_index = 0;
    let mut peak = f32::NEG_INFINITY;
    for (i, &v) in fine.iter().enumerate() {
        if v > peak {
            (peak_index, peak) = (i, v);
        }
    }
    if peak.is_nan() || peak <= 0.0 {
        return f64::NAN;
    }
    // Pixels above half the peak connected (4-way) to the peak.
    let mut seen = vec![false; m * m];
    let mut stack = vec![peak_index];
    seen[peak_index] = true;
    let mut area = 0usize;
    while let Some(i) = stack.pop() {
        area += 1;
        let (x, y) = (i % m, i / m);
        let neighbours = [
            (x > 0).then(|| i - 1),
            (x + 1 < m).then(|| i + 1),
            (y > 0).then(|| i - m),
            (y + 1 < m).then(|| i + m),
        ];
        for next in neighbours.into_iter().flatten() {
            if !seen[next] && fine[next] > 0.5 * peak {
                seen[next] = true;
                stack.push(next);
            }
        }
    }
    let area = area as f64 / (UP * UP) as f64;
    2.0 * (area / std::f64::consts::PI).sqrt()
}

/// What the inputs' stars show: each input's PSF where it was not given, and
/// the shift that registers it to the sharpest input.
pub(crate) struct StarMeasurement {
    pub(crate) psfs: Vec<FusionPsf>,
    /// `(dx, dy)` to move each input by, in pixels.
    pub(crate) shifts: Vec<(f64, f64)>,
    /// Robust scatter, per axis, of each input's star offsets about its
    /// shift, pixels; NaN where unmeasured.
    pub(crate) scatter: Vec<f64>,
    /// Per input, the stars its PSF and shift were measured from; the fewer
    /// of the two where they differ. 0 when neither was measured.
    pub(crate) stars: Vec<usize>,
    /// Whether every input was measured from the same stars.
    pub(crate) shared: bool,
}

/// One input's planes, as star measurement reads them.
pub(crate) struct StarInput<'a> {
    /// Per channel, `width × height`, level-matched; non-finite where
    /// missing.
    pub(crate) planes: &'a [Vec<f32>],
    /// Pixels to avoid: missing or clipped.
    pub(crate) missing: &'a [bool],
    pub(crate) psf: Option<&'a FusionPsf>,
    pub(crate) native_scale: f64,
}

/// The fewest stars a PSF may be stacked from.
pub(crate) const MINIMUM_STARS: usize = 5;
/// Stars below which a measurement is reported as resting on few.
pub(crate) const FEW_STARS: usize = 30;

pub(crate) fn measure(
    inputs: &[StarInput<'_>],
    width: usize,
    height: usize,
    align: bool,
) -> Result<StarMeasurement, FusionError> {
    let n = inputs.len();
    let channels = inputs[0].planes.len();
    let needs_psf = inputs.iter().any(|input| input.psf.is_none());
    let mut psfs: Vec<Option<FusionPsf>> = inputs.iter().map(|input| input.psf.cloned()).collect();
    let mut shifts = vec![(0.0, 0.0); n];
    let mut scatter = vec![f64::NAN; n];
    if !needs_psf && (!align || n < 2) {
        return Ok(StarMeasurement {
            psfs: psfs.into_iter().map(Option::unwrap).collect(),
            shifts,
            scatter,
            stars: vec![0; n],
            shared: true,
        });
    }
    // Stars near any input's missing or clipped pixels are left out.
    let union_missing: Vec<bool> = (0..width * height)
        .into_par_iter()
        .map(|i| inputs.iter().any(|input| input.missing[i]))
        .collect();
    let clear = distance_to(&union_missing, width, height);

    // First pick stars on the input with the finest native pixels; once the
    // PSFs are known, on the sharpest.
    let finest = (0..n)
        .min_by(|&a, &b| inputs[a].native_scale.total_cmp(&inputs[b].native_scale))
        .unwrap_or(0);
    let mut reference = finest;
    let mut stars = select_stars(&inputs[reference], &clear, width, height);
    if n > 1 && stars.len() < MINIMUM_STARS {
        return measure_apart(inputs, width, height, align);
    }
    // Twice at most: stars picked on the sharpest input give PSFs whose
    // order of sharpness stands.
    for pass in 0..2 {
        for (i, input) in inputs.iter().enumerate() {
            if input.psf.is_some() {
                continue;
            }
            if stars.len() < MINIMUM_STARS {
                return Err(FusionError::PsfStars {
                    input: i,
                    stars: stars.len(),
                });
            }
            let measured = (0..channels)
                .map(|channel| stack_psf(&input.planes[channel], width, height, &stars))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| FusionError::PsfStars {
                    input: i,
                    stars: stars.len(),
                })?;
            psfs[i] = Some(FusionPsf { channels: measured });
        }
        let sharpest = (0..n)
            .min_by(|&a, &b| {
                let fwhm = |i: usize| psfs[i].as_ref().map_or(f64::INFINITY, FusionPsf::mean_fwhm);
                fwhm(a).total_cmp(&fwhm(b))
            })
            .unwrap_or(0);
        if sharpest == reference || pass == 1 {
            break;
        }
        reference = sharpest;
        stars = select_stars(&inputs[reference], &clear, width, height);
        if !needs_psf {
            break;
        }
    }
    let psfs: Vec<FusionPsf> = psfs.into_iter().map(Option::unwrap).collect();

    if align && n > 1 && stars.len() >= MINIMUM_STARS {
        let radius = |i: usize| (0.9 * psfs[i].mean_fwhm()).round().clamp(4.0, 12.0) as isize;
        let reference_plane = luminance(&inputs[reference], width, height);
        let positions = places(&stars);
        let anchors = centroids(
            &reference_plane,
            width,
            height,
            &positions,
            radius(reference),
        );
        for i in 0..n {
            if i == reference {
                scatter[i] = 0.0;
                continue;
            }
            let plane = luminance(&inputs[i], width, height);
            let found = centroids(&plane, width, height, &anchors, radius(i));
            if let Some(offset) = median_offset(&found, &anchors) {
                // Move the input back onto the reference's stars.
                shifts[i] = (-offset.x, -offset.y);
                scatter[i] = offset.scatter;
            }
        }
    }
    Ok(StarMeasurement {
        psfs,
        shifts,
        scatter,
        stars: vec![stars.len(); n],
        shared: true,
    })
}

/// Measure inputs that share too few stars all together, as fields that
/// only partly overlap do. Each input's PSF comes from the stars in its own
/// data. Each is registered to the sharpest input on the stars those two
/// share or, where they share few, through another input that shares more
/// with it. An input that shares no stars with any of them keeps its place.
fn measure_apart(
    inputs: &[StarInput<'_>],
    width: usize,
    height: usize,
    align: bool,
) -> Result<StarMeasurement, FusionError> {
    let n = inputs.len();
    let channels = inputs[0].planes.len();
    // Every input's stars, whatever is missing near them, and how far each
    // lies from what each input misses.
    let detected: Vec<Vec<Star>> = inputs
        .iter()
        .map(|input| detect_stars(input, width, height))
        .collect();
    let mut clear: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(n); n];
    for input in inputs {
        let distance = distance_to(input.missing, width, height);
        for (stars, clear) in detected.iter().zip(&mut clear) {
            clear.push(stars.iter().map(|s| distance[s.pixel(width)]).collect());
        }
    }
    // The stars of `a` that are good in `a` and in `b`.
    let common =
        |a: usize, b: usize| choose_stars(&detected[a], |k| clear[a][a][k].min(clear[a][b][k]));

    let mut stars = vec![usize::MAX; n];
    let mut psfs: Vec<FusionPsf> = Vec::with_capacity(n);
    for (i, input) in inputs.iter().enumerate() {
        if let Some(psf) = input.psf {
            psfs.push(psf.clone());
            continue;
        }
        // Its own detections or, where it is too shallow to show many,
        // those of the input that shows the most in its field.
        let mut own = common(i, i);
        if own.len() < FEW_STARS {
            for other in (0..n).filter(|&other| other != i) {
                let found = common(other, i);
                if found.len() > own.len() {
                    own = found;
                }
            }
        }
        let refused = FusionError::PsfStars {
            input: i,
            stars: own.len(),
        };
        if own.len() < MINIMUM_STARS {
            return Err(refused);
        }
        let measured = (0..channels)
            .map(|channel| stack_psf(&input.planes[channel], width, height, &own))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| refused)?;
        psfs.push(FusionPsf { channels: measured });
        stars[i] = own.len();
    }

    let mut shifts = vec![(0.0, 0.0); n];
    let mut scatter = vec![f64::NAN; n];
    if align {
        let reference = (0..n)
            .min_by(|&a, &b| psfs[a].mean_fwhm().total_cmp(&psfs[b].mean_fwhm()))
            .unwrap_or(0);
        scatter[reference] = 0.0;
        let radius = |i: usize| (0.9 * psfs[i].mean_fwhm()).round().clamp(4.0, 12.0) as isize;
        let mut placed = vec![reference];
        let mut waiting: Vec<usize> = (0..n).filter(|&i| i != reference).collect();
        // Per input still waiting, the placed input it is best measured
        // against: the first placed that shares enough stars, else the one
        // that shares the most.
        let mut best: Vec<(usize, Vec<Star>)> = vec![(reference, Vec::new()); n];
        let mut latest = reference;
        while !waiting.is_empty() {
            for &i in &waiting {
                if best[i].1.len() < FEW_STARS {
                    let found = common(latest, i);
                    if found.len() > best[i].1.len() {
                        best[i] = (latest, found);
                    }
                }
            }
            // The input with the most to go by, counted no further than
            // enough; the earliest given among equals.
            let (at, &i) = waiting
                .iter()
                .enumerate()
                .max_by_key(|&(at, &i)| (best[i].1.len().min(FEW_STARS), std::cmp::Reverse(at)))
                .expect("an input is waiting");
            let (through, shared) = std::mem::take(&mut best[i]);
            if shared.len() < MINIMUM_STARS {
                break; // the rest share no stars with any placed input
            }
            waiting.remove(at);
            let onto = luminance(&inputs[through], width, height);
            let anchors = centroids(&onto, width, height, &places(&shared), radius(through));
            drop(onto);
            let plane = luminance(&inputs[i], width, height);
            let found = centroids(&plane, width, height, &anchors, radius(i));
            if let Some(offset) = median_offset(&found, &anchors) {
                // Onto the input it was measured against, then with it.
                shifts[i] = (shifts[through].0 - offset.x, shifts[through].1 - offset.y);
                scatter[i] = offset.scatter;
                stars[i] = stars[i].min(shared.len());
                placed.push(i);
                latest = i;
            }
        }
        for i in waiting {
            stars[i] = 0;
        }
    }
    for count in &mut stars {
        if *count == usize::MAX {
            *count = 0;
        }
    }
    Ok(StarMeasurement {
        psfs,
        shifts,
        scatter,
        stars,
        shared: false,
    })
}

/// An input's channels' mean.
fn luminance<'a>(input: &StarInput<'a>, width: usize, height: usize) -> Cow<'a, [f32]> {
    if input.planes.len() == 1 {
        return Cow::Borrowed(&input.planes[0]);
    }
    let channels = input.planes.len() as f32;
    (0..width * height)
        .map(|p| input.planes.iter().map(|plane| plane[p]).sum::<f32>() / channels)
        .collect()
}

fn places(stars: &[Star]) -> Vec<(f64, f64)> {
    stars.iter().map(|s| (s.x, s.y)).collect()
}

/// How an input's stars lie from another's.
struct Offset {
    x: f64,
    y: f64,
    /// Robust scatter about it, per axis, pixels.
    scatter: f64,
}

/// The median offset of `found` from `anchors`, or `None` where too few
/// stars were centred in both.
fn median_offset(found: &[(f64, f64)], anchors: &[(f64, f64)]) -> Option<Offset> {
    let (mut dx, mut dy): (Vec<f32>, Vec<f32>) = found
        .iter()
        .zip(anchors)
        .filter(|(f, a)| f.0.is_finite() && f.1.is_finite() && a.0.is_finite() && a.1.is_finite())
        .map(|(f, a)| ((f.0 - a.0) as f32, (f.1 - a.1) as f32))
        .unzip();
    if dx.len() < MINIMUM_STARS {
        return None;
    }
    let (mx, my) = (median_in_place(&mut dx), median_in_place(&mut dy));
    let spread = |values: &[f32], centre: f32| {
        let mut deviations: Vec<f32> = values.iter().map(|v| (v - centre).abs()).collect();
        1.4826 * f64::from(median_in_place(&mut deviations))
    };
    let (sx, sy) = (spread(&dx, mx), spread(&dy, my));
    Some(Offset {
        x: f64::from(mx),
        y: f64::from(my),
        scatter: ((sx * sx + sy * sy) / 2.0).sqrt(),
    })
}

/// A detected star.
#[derive(Clone, Copy)]
struct Star {
    x: f64,
    y: f64,
    flux: f64,
}

impl Star {
    fn pixel(&self, width: usize) -> usize {
        self.y.round() as usize * width + self.x.round() as usize
    }
}

/// Bright, isolated, unclipped stars of an input for stacking.
/// `clear` holds each pixel's distance to the nearest missing or clipped
/// pixel of any input.
fn select_stars(input: &StarInput<'_>, clear: &[f32], width: usize, height: usize) -> Vec<Star> {
    let stars = detect_stars(input, width, height);
    choose_stars(&stars, |k| clear[stars[k].pixel(width)])
}

/// The stars that lie 20 pixels or more from any missing or clipped pixel,
/// as `clear` gives for each: the brightest 400 after the ten brightest,
/// which may not be linear.
fn choose_stars(stars: &[Star], clear: impl Fn(usize) -> f32) -> Vec<Star> {
    let mut chosen: Vec<Star> = (0..stars.len())
        .filter(|&k| clear(k) >= 20.0)
        .map(|k| stars[k])
        .collect();
    chosen.sort_by(|a, b| b.flux.total_cmp(&a.flux));
    let skip = if chosen.len() > 40 { 10 } else { 0 };
    chosen.into_iter().skip(skip).take(400).collect()
}

/// An input's stars, detected on its channels' mean, that have no
/// neighbour within 28 pixels brighter than 2% of them.
fn detect_stars(input: &StarInput<'_>, width: usize, height: usize) -> Vec<Star> {
    let mut plane = luminance(input, width, height).into_owned();
    let fill = {
        let mut sample: Vec<f32> = plane.iter().step_by(7).copied().collect();
        median_in_place(&mut sample)
    };
    for value in &mut plane {
        if !value.is_finite() {
            *value = if fill.is_finite() { fill } else { 0.0 };
        }
    }
    let config = seiza::DetectConfig {
        sigma: 12.0,
        max_stars: 5000,
        ignore_border: (STAMP / 2 + 8) as u32,
        ..seiza::DetectConfig::default()
    };
    let detected = seiza::detect_stars_luma_f32(&plane, width as u32, height as u32, &config);
    let inside = |v: f64, size: usize| v.round() >= 0.0 && v.round() < size as f64;
    detected
        .iter()
        .enumerate()
        .filter(|(i, star)| {
            star.flux.is_finite()
                && star.flux > 0.0
                && inside(star.x, width)
                && inside(star.y, height)
                && !detected.iter().enumerate().any(|(j, other)| {
                    j != *i
                        && other.flux > 0.02 * star.flux
                        && (other.x - star.x).hypot(other.y - star.y) < 28.0
                })
        })
        .map(|(_, star)| Star {
            x: star.x,
            y: star.y,
            flux: star.flux,
        })
        .collect()
}

/// The median of flux-normalised, sub-pixel-centred star stamps, its
/// background taken from a ring at its edge, tapered to zero there.
fn stack_psf(
    plane: &[f32],
    width: usize,
    height: usize,
    stars: &[Star],
) -> Result<RadialPsf, FusionError> {
    let half = STAMP / 2;
    let fft = RealFft2::new(STAMP, STAMP);
    let radius = |x: usize, y: usize| {
        ((x as f64 - half as f64).powi(2) + (y as f64 - half as f64).powi(2)).sqrt()
    };
    let ring: Vec<usize> = (0..STAMP * STAMP)
        .filter(|&i| {
            let r = radius(i % STAMP, i / STAMP);
            r > (half - 5) as f64 && r <= half as f64
        })
        .collect();
    let aperture = (half - 6) as f64;
    let stamps: Vec<Vec<f32>> = stars
        .par_iter()
        .filter_map(|&Star { x, y, .. }| {
            let (ix, iy) = (x.round() as isize, y.round() as isize);
            if ix < half as isize
                || iy < half as isize
                || ix + half as isize >= width as isize
                || iy + half as isize >= height as isize
            {
                return None;
            }
            let mut stamp = vec![0.0_f32; STAMP * STAMP];
            for sy in 0..STAMP {
                for sx in 0..STAMP {
                    let v = plane[(iy as usize + sy - half) * width + ix as usize + sx - half];
                    if !v.is_finite() {
                        return None;
                    }
                    stamp[sy * STAMP + sx] = v;
                }
            }
            let mut edge: Vec<f32> = ring.iter().map(|&i| stamp[i]).collect();
            let level = median_in_place(&mut edge);
            for v in &mut stamp {
                *v -= level;
            }
            for core in [6.0, 4.0] {
                let (cx, cy) = centroid_of(&stamp, core)?;
                stamp = shift_stamp(&fft, &stamp, -cx, -cy);
            }
            let flux: f64 = (0..STAMP * STAMP)
                .filter(|&i| radius(i % STAMP, i / STAMP) <= aperture)
                .map(|i| f64::from(stamp[i]))
                .sum();
            if flux.is_nan() || flux <= 0.0 {
                return None;
            }
            Some(
                stamp
                    .iter()
                    .map(|&v| (f64::from(v) / flux) as f32)
                    .collect(),
            )
        })
        .collect();
    if stamps.len() < MINIMUM_STARS {
        return Err(FusionError::Noise("too few stars"));
    }
    let mut psf: Vec<f32> = (0..STAMP * STAMP)
        .into_par_iter()
        .map(|i| {
            let mut values: Vec<f32> = stamps.iter().map(|s| s[i]).collect();
            median_in_place(&mut values)
        })
        .collect();
    let mut edge: Vec<f32> = ring.iter().map(|&i| psf[i]).collect();
    let level = median_in_place(&mut edge);
    for (i, v) in psf.iter_mut().enumerate() {
        let taper = ((aperture + 4.0 - radius(i % STAMP, i / STAMP)) / 4.0).clamp(0.0, 1.0);
        *v = (*v - level) * taper as f32;
    }
    radial_psf(&psf, STAMP)
}

/// Centroid, relative to the stamp's middle, of its positive samples within
/// `core` pixels of the middle.
fn centroid_of(stamp: &[f32], core: f64) -> Option<(f64, f64)> {
    let half = (STAMP / 2) as f64;
    let (mut sum, mut sx, mut sy) = (0.0_f64, 0.0_f64, 0.0_f64);
    for y in 0..STAMP {
        for x in 0..STAMP {
            let (dx, dy) = (x as f64 - half, y as f64 - half);
            if dx.hypot(dy) <= core {
                let v = f64::from(stamp[y * STAMP + x]).max(0.0);
                sum += v;
                sx += v * dx;
                sy += v * dy;
            }
        }
    }
    (sum > 0.0).then(|| (sx / sum, sy / sum))
}

/// A stamp moved by `(dx, dy)` pixels through its spectrum.
fn shift_stamp(fft: &RealFft2, stamp: &[f32], dx: f64, dy: f64) -> Vec<f32> {
    let mut spectrum = fft.forward(stamp);
    let columns = fft.half_width();
    for (row, bins) in spectrum.chunks_mut(columns).enumerate() {
        let ky = super::fft::frequency(row, fft.height);
        for (column, bin) in bins.iter_mut().enumerate() {
            let kx = column as f64 / fft.width as f64;
            let phase = -2.0 * std::f64::consts::PI * (kx * dx + ky * dy);
            *bin *= Complex32::new(phase.cos() as f32, phase.sin() as f32);
        }
    }
    fft.inverse(spectrum)
}

/// Centroids near `positions`: the background (median of a 25-pixel
/// square) taken away, positive samples within `radius` of the current
/// estimate, twice. NaN where a star is too near the edge or has no
/// positive samples.
fn centroids(
    plane: &[f32],
    width: usize,
    height: usize,
    positions: &[(f64, f64)],
    radius: isize,
) -> Vec<(f64, f64)> {
    positions
        .par_iter()
        .map(|&(x, y)| {
            if !(x.is_finite() && y.is_finite()) {
                return (f64::NAN, f64::NAN);
            }
            let (mut cx, mut cy) = (x, y);
            let reach = radius.max(12) + 1;
            for _ in 0..2 {
                let (ix, iy) = (cx.round() as isize, cy.round() as isize);
                if ix < reach
                    || iy < reach
                    || ix + reach >= width as isize
                    || iy + reach >= height as isize
                {
                    return (f64::NAN, f64::NAN);
                }
                let mut square = Vec::with_capacity(625);
                for sy in iy - 12..=iy + 12 {
                    for sx in ix - 12..=ix + 12 {
                        square.push(plane[sy as usize * width + sx as usize]);
                    }
                }
                let level = median_in_place(&mut square);
                let (mut sum, mut mx, mut my) = (0.0_f64, 0.0_f64, 0.0_f64);
                for sy in iy - radius..=iy + radius {
                    for sx in ix - radius..=ix + radius {
                        let v = f64::from(plane[sy as usize * width + sx as usize] - level);
                        if v.is_finite() && v > 0.0 {
                            sum += v;
                            mx += v * sx as f64;
                            my += v * sy as f64;
                        }
                    }
                }
                if sum <= 0.0 {
                    return (f64::NAN, f64::NAN);
                }
                (cx, cy) = (mx / sum, my / sum);
            }
            (cx, cy)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gaussian_stamp(size: usize, fwhm: f64, dx: f64, dy: f64) -> Vec<f32> {
        let sigma = fwhm / 2.354_820_045;
        let half = (size / 2) as f64;
        (0..size * size)
            .map(|i| {
                let (x, y) = ((i % size) as f64 - half - dx, (i / size) as f64 - half - dy);
                (-(x * x + y * y) / (2.0 * sigma * sigma)).exp() as f32
            })
            .collect()
    }

    #[test]
    fn a_gaussian_stamp_gives_its_width_and_transfer() {
        for fwhm in [2.5, 4.0, 8.0] {
            let psf = FusionPsf::from_stamp(&gaussian_stamp(63, fwhm, 0.0, 0.0), 63, 1).unwrap();
            assert!(
                (psf.fwhm(0) - fwhm).abs() < 0.05 * fwhm,
                "{fwhm}: {}",
                psf.fwhm(0)
            );
            let model = FusionPsf::gaussian(fwhm, 1).unwrap();
            for k in [0.02, 0.05, 0.1, 0.2] {
                let (a, b) = (psf.transfer(0, k), model.transfer(0, k));
                assert!((a - b).abs() < 0.01, "{fwhm} at {k}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn a_stamp_moves_by_its_shift() {
        let fft = RealFft2::new(STAMP, STAMP);
        let moved = shift_stamp(&fft, &gaussian_stamp(STAMP, 4.0, 0.0, 0.0), 0.4, -0.3);
        let (cx, cy) = centroid_of(&moved, 8.0).unwrap();
        assert!(
            (cx - 0.4).abs() < 0.02 && (cy + 0.3).abs() < 0.02,
            "{cx} {cy}"
        );
    }

    #[test]
    fn refusals() {
        assert!(FusionPsf::from_stamp(&[1.0; 4], 2, 1).is_err());
        assert!(FusionPsf::from_stamp(&[0.0; 9], 3, 1).is_err());
        assert!(FusionPsf::gaussian(-1.0, 1).is_err());
    }
}
