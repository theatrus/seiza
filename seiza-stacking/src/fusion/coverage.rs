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
//! The mean's weights are the same at every spatial frequency, so only the
//! shift that registers an input needs its transform. Each input is shifted
//! once and the patterns are averaged pixel by pixel: many staggered fields
//! make hundreds of patterns, and cost no more than a few.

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
    /// Per input, its point-source signal to noise, `1 / (σ² FWHM²)`,
    /// where its depth is 1.
    pub(crate) snr: &'a [f64],
    /// Per input, its depth at each pixel; empty where it is 1 everywhere.
    pub(crate) depth: &'a [Vec<f32>],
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

/// `snr` at pixel `p` of an input of this `depth`.
fn snr_at(snr: f64, depth: &[f32], p: usize) -> f64 {
    match depth.get(p) {
        Some(&depth) => snr * f64::from(depth),
        None => snr,
    }
}

/// Each input's share of the image: its weight at a pixel over that of all
/// inputs, averaged over the pixels where `has_data`. In the taper at a
/// gap, an input counts in proportion to how far it holds there.
pub(crate) fn shares(
    keep: &[Vec<f32>],
    snr: &[f64],
    depth: &[Vec<f32>],
    has_data: &[bool],
    width: usize,
) -> Vec<f64> {
    let n = snr.len();
    // Summed by rows, then in order, so that the sums do not depend on how
    // the work was divided.
    let rows: Vec<Vec<f64>> = has_data
        .par_chunks(width)
        .enumerate()
        .map(|(y, row)| {
            let mut sums = vec![0.0; n];
            for (x, _) in row.iter().enumerate().filter(|(_, has)| **has) {
                let p = y * width + x;
                let weight = |i: usize| f64::from(keep[i][p]) * snr_at(snr[i], &depth[i], p);
                let total: f64 = (0..n).map(weight).sum();
                if total > 0.0 {
                    for (i, sum) in sums.iter_mut().enumerate() {
                        *sum += weight(i) / total;
                    }
                }
            }
            sums
        })
        .collect();
    let sums: Vec<f64> = (0..n)
        .map(|i| rows.iter().map(|row| row[i]).sum())
        .collect();
    let total: f64 = sums.iter().sum();
    sums.iter()
        .map(|sum| if total > 0.0 { sum / total } else { 0.0 })
        .collect()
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
            for (((plane, keep), &weight), depth) in planes
                .iter()
                .zip(coverage.keep)
                .zip(coverage.snr)
                .zip(coverage.depth)
            {
                let sample = Sample {
                    value: f64::from(plane[p]),
                    snr: snr_at(weight, depth, p),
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
