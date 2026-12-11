//! Combining by coverage: at each pixel, only the inputs whose own data
//! count there.
//!
//! An input's plane is complete, but where it has no data it holds a
//! prediction made from the inputs that do, at their resolution: counted as
//! the input's own, it would give the others' detail and noise that input's
//! weight. So each set of inputs that counts somewhere (a coverage pattern)
//! is averaged on its own, from those inputs alone, with their weights
//! scaled to sum to 1, and the patterns are blended by how far each holds
//! at each pixel. An input's share `k` (1 inside its data, falling to 0
//! over a taper at its gaps) gives a pattern `p` the weight
//! `Π_{i∈p} k_i · Π_{i∉p} (1 − k_i)`, and the weights at a pixel sum to 1
//! over the patterns, so the output changes smoothly across every edge.

use super::engine::{Combination, Model, fuse_planes};
use super::support::components;
use rayon::prelude::*;
use std::collections::BTreeMap;

/// A pattern weight below this is taken as none.
const NEGLIGIBLE: f32 = 1e-4;
/// A pattern whose windows would cover this share of the frame is averaged
/// over the whole frame instead.
const WHOLE_FRAME: f64 = 0.25;

/// One channel's inputs, complete, with how far each counts at each pixel.
pub(crate) struct Coverage<'a> {
    pub(crate) planes: &'a [&'a [f32]],
    /// Per input, its model: the shift that registers it is taken out as
    /// it is averaged.
    pub(crate) models: &'a [Model<'a>],
    /// Per input, its share at each pixel, 0 to 1.
    pub(crate) keep: &'a [Vec<f32>],
    /// Per input, its point-source signal to noise, `1 / (σ² FWHM²)`.
    pub(crate) snr: &'a [f64],
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) pad: usize,
}

fn alpha(keep: &[Vec<f32>], pattern: u64, pixel: usize) -> f32 {
    let mut a = 1.0_f32;
    for (i, k) in keep.iter().enumerate() {
        let k = k[pixel];
        a *= if pattern & (1 << i) != 0 { k } else { 1.0 - k };
        if a < NEGLIGIBLE {
            return 0.0;
        }
    }
    a
}

/// The patterns that hold somewhere, with the pixels where they do.
fn patterns(keep: &[Vec<f32>], pixels: usize) -> Vec<u64> {
    let found = (0..pixels)
        .into_par_iter()
        .fold(BTreeMap::<u64, ()>::new, |mut found, p| {
            let (mut full, mut partial) = (0_u64, Vec::new());
            for (i, k) in keep.iter().enumerate() {
                if k[p] >= 1.0 {
                    full |= 1 << i;
                } else if k[p] > 0.0 {
                    partial.push(i);
                }
            }
            for subset in 0..(1_u64 << partial.len()) {
                let mut pattern = full;
                for (bit, &i) in partial.iter().enumerate() {
                    if subset & (1 << bit) != 0 {
                        pattern |= 1 << i;
                    }
                }
                if pattern != 0 && alpha(keep, pattern, p) > 0.0 {
                    found.insert(pattern, ());
                }
            }
            found
        })
        .reduce(BTreeMap::new, |mut a, b| {
            a.extend(b);
            a
        });
    found.into_keys().collect()
}

/// The weighted mean by coverage.
pub(crate) fn combine(coverage: &Coverage<'_>) -> Vec<f32> {
    let (width, height) = (coverage.width, coverage.height);
    let pixels = width * height;
    let n = coverage.planes.len();
    let mut mean = vec![0.0_f32; pixels];
    let mut norm = vec![0.0_f32; pixels];
    for pattern in patterns(coverage.keep, pixels) {
        let members: Vec<usize> = (0..n).filter(|&i| pattern & (1 << i) != 0).collect();
        let total: f64 = members.iter().map(|&i| coverage.snr[i]).sum();
        let weights: Vec<f64> = members.iter().map(|&i| coverage.snr[i] / total).collect();
        let models: Vec<Model<'_>> = members.iter().map(|&i| coverage.models[i]).collect();
        let combinations = [(Combination::Weighted(weights), (0.0, 0.0))];
        let weight: Vec<f32> = (0..pixels)
            .into_par_iter()
            .map(|p| alpha(coverage.keep, pattern, p))
            .collect();
        let support: Vec<bool> = weight.par_iter().map(|&a| a > 0.0).collect();
        let pad = coverage.pad;
        let found = components(&support, width, height);
        let windowed: usize = found
            .iter()
            .map(|(_, b)| {
                let w = (b[2] + pad).min(width) - b[0].saturating_sub(pad);
                let h = (b[3] + pad).min(height) - b[1].saturating_sub(pad);
                w * h
            })
            .sum();
        let mut accumulate =
            |outputs: &[Vec<f32>], x0: usize, y0: usize, w: usize, at: &[usize]| {
                for &i in at {
                    let (x, y) = (i % width, i / width);
                    let local = (y - y0) * w + (x - x0);
                    let a = weight[i];
                    mean[i] += a * outputs[0][local];
                    norm[i] += a;
                }
            };
        if windowed as f64 >= WHOLE_FRAME * pixels as f64 {
            let outputs = fuse_planes(
                &members
                    .iter()
                    .map(|&i| coverage.planes[i])
                    .collect::<Vec<_>>(),
                &models,
                width,
                height,
                pad,
                &combinations,
            );
            let all: Vec<usize> = (0..pixels).filter(|&p| support[p]).collect();
            accumulate(&outputs, 0, 0, width, &all);
        } else {
            for (pixels_of, bounds) in found {
                let x0 = bounds[0].saturating_sub(pad);
                let y0 = bounds[1].saturating_sub(pad);
                let x1 = (bounds[2] + pad).min(width);
                let y1 = (bounds[3] + pad).min(height);
                let w = x1 - x0;
                let windows: Vec<Vec<f32>> = members
                    .iter()
                    .map(|&i| {
                        let mut window = Vec::with_capacity(w * (y1 - y0));
                        for y in y0..y1 {
                            window.extend_from_slice(
                                &coverage.planes[i][y * width + x0..y * width + x1],
                            );
                        }
                        window
                    })
                    .collect();
                let sources: Vec<&[f32]> = windows.iter().map(Vec::as_slice).collect();
                let outputs = fuse_planes(&sources, &models, w, y1 - y0, pad, &combinations);
                accumulate(&outputs, x0, y0, w, &pixels_of);
            }
        }
    }
    mean.par_iter_mut()
        .zip(&norm)
        .for_each(|(v, &a)| *v = if a > 0.0 { *v / a } else { f32::NAN });
    mean
}
