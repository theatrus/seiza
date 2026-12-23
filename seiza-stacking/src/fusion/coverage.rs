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
//!
//! The mean's weights are constant over the frame, so only the shift that
//! registers an input needs its transform. Each input is shifted once and
//! the patterns are averaged pixel by pixel: many staggered fields make
//! hundreds of patterns, and cost no more than a few.

use super::engine::{Combination, Model, fuse_planes};
use rayon::prelude::*;

/// A pattern weight below this is taken as none.
const NEGLIGIBLE: f64 = 1e-4;

/// One channel's inputs, complete, with how far each counts at each pixel.
pub(crate) struct Coverage<'a> {
    pub(crate) planes: Vec<Vec<f32>>,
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

/// One input at one pixel.
#[derive(Clone, Copy)]
struct Sample {
    value: f64,
    snr: f64,
    share: f64,
}

/// Add to `sums` (values, weights) the mean of every pattern that takes or
/// leaves each of `partial`, given what the inputs taken so far sum to.
fn blend(partial: &[Sample], alpha: f64, value: f64, snr: f64, sums: &mut (f64, f64)) {
    if alpha < NEGLIGIBLE {
        return;
    }
    let Some((next, rest)) = partial.split_first() else {
        if snr > 0.0 {
            sums.0 += alpha * value / snr;
            sums.1 += alpha;
        }
        return;
    };
    blend(
        rest,
        alpha * next.share,
        value + next.snr * next.value,
        snr + next.snr,
        sums,
    );
    blend(rest, alpha * (1.0 - next.share), value, snr, sums);
}

/// The weighted mean by coverage.
pub(crate) fn combine(coverage: Coverage<'_>) -> Vec<f32> {
    let (width, height) = (coverage.width, coverage.height);
    let planes: Vec<Vec<f32>> = coverage
        .planes
        .into_iter()
        .zip(coverage.models)
        .map(|(plane, model)| {
            if model.shift == (0.0, 0.0) {
                return plane;
            }
            fuse_planes(
                &[&plane],
                &[*model],
                width,
                height,
                coverage.pad,
                &[(Combination::Weighted(vec![1.0]), (0.0, 0.0))],
            )
            .pop()
            .unwrap_or(plane)
        })
        .collect();
    let mut mean = vec![f32::NAN; width * height];
    mean.par_iter_mut().enumerate().for_each_init(
        Vec::new,
        |partial: &mut Vec<Sample>, (p, out)| {
            partial.clear();
            let (mut value, mut snr) = (0.0, 0.0);
            for ((plane, keep), &weight) in planes.iter().zip(coverage.keep).zip(coverage.snr) {
                let sample = Sample {
                    value: f64::from(plane[p]),
                    snr: weight,
                    share: f64::from(keep[p]),
                };
                if sample.share >= 1.0 {
                    value += sample.snr * sample.value;
                    snr += sample.snr;
                } else if sample.share > 0.0 {
                    partial.push(sample);
                }
            }
            let mut sums = (0.0, 0.0);
            blend(partial, 1.0, value, snr, &mut sums);
            if sums.1 <= 0.0 {
                // So many edges meet here that no one pattern holds to any
                // extent, or only the faint end of one input's taper is left.
                for sample in partial.iter() {
                    sums.0 += sample.share * sample.snr * sample.value;
                    sums.1 += sample.share * sample.snr;
                }
            }
            if sums.1 > 0.0 {
                *out = (sums.0 / sums.1) as f32;
            }
        },
    );
    mean
}
