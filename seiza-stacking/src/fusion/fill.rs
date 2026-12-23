//! Missing samples: outside an input's footprint, and in its clipped star
//! cores, it recorded nothing. Each such sample is predicted from the inputs
//! that do have data there, at the input's own resolution (or the sharpest
//! of theirs, if that is broader), and blended with the input's own samples
//! over a taper, so that every plane is complete and can be transformed
//! without a step. A prediction never stands for the input's own data:
//! alongside the planes, filling gives how far each input's own data
//! counts at each pixel, falling to 0 over the same taper, and the fusion
//! combines at each pixel only the inputs that count there.

use super::engine::{Combination, Model, Target, fuse_planes, padding};
use super::support::{components, distance_to, push_pull_fill, ramp};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// Taper, in pixels, from a clipped core's grown mask to the input's own
/// samples.
const CLIPPED_TAPER: f32 = 6.0;
/// A window that would cover this share of the frame is predicted over the
/// whole frame instead.
const WHOLE_FRAME: f64 = 0.25;
/// How far past an input's own data it is predicted, pixels. Farther out
/// its plane never counts, and only has to be complete: the first guess
/// serves. The tails of the shift that registers it do not reach back.
const PREDICTION_REACH: f32 = 64.0;
/// Side of the squares, in pixels, whose missing samples are predicted
/// together: the strip along a field's edge is short of the frame it
/// encloses.
const TILE: usize = 512;

/// One input of one channel, as filling sees it.
pub(crate) struct FillInput<'a> {
    /// Level-matched samples; non-finite outside the footprint.
    pub(crate) plane: &'a [f32],
    /// Clipped samples, grown by the PSF's reach: finite but untrue.
    pub(crate) clipped: &'a [bool],
    pub(crate) model: Model<'a>,
    /// Weight in a plain weighted mean, for first guesses.
    pub(crate) weight: f64,
}

/// What filling made of each input: a complete plane, how far its own data
/// counts at each pixel (1 inside its footprint, away from gaps and
/// clipped cores, 0 in them), and the share of the frame's data pixels
/// where it counts less than fully.
pub(crate) struct Filled {
    pub(crate) planes: Vec<Vec<f32>>,
    pub(crate) keep: Vec<Vec<f32>>,
    pub(crate) replaced: Vec<f64>,
}

/// A gap's taper, at most this many times its half-width: a sliver of
/// missing data, such as the rim a reprojection leaves, cannot make a step
/// as wide as a missing half of the frame can, and should not cost the
/// input its own data far from it.
const TAPER_PER_HALF_WIDTH: f32 = 8.0;

/// How much of an input's own sample each pixel keeps near its gaps: a
/// raised cosine from 0 at a gap to 1 at `edge_taper` from it, or nearer
/// for a thin gap. Gaps are grouped by taper, rounded down to a power of two,
/// so that a frame of many small gaps takes a few distance transforms.
fn gap_keep(gap: &[bool], width: usize, height: usize, edge_taper: f32) -> Vec<f32> {
    let pixels = width * height;
    let present: Vec<bool> = gap.iter().map(|&g| !g).collect();
    let inside = distance_to(&present, width, height);
    let mut groups: BTreeMap<u32, Vec<bool>> = BTreeMap::new();
    for (members, _) in components(gap, width, height) {
        let half_width = members.iter().map(|&i| inside[i]).fold(0.0_f32, f32::max);
        let taper = (TAPER_PER_HALF_WIDTH * half_width).clamp(2.0, edge_taper.max(2.0));
        let rounded = if taper >= edge_taper {
            edge_taper
        } else {
            taper.log2().floor().exp2().max(2.0)
        };
        let group = groups
            .entry(rounded.to_bits())
            .or_insert_with(|| vec![false; pixels]);
        for i in members {
            group[i] = true;
        }
    }
    let mut keep = vec![1.0_f32; pixels];
    for (bits, members) in groups {
        let taper = f32::from_bits(bits);
        let distance = distance_to(&members, width, height);
        keep.par_iter_mut()
            .zip(&distance)
            .for_each(|(k, &d)| *k = k.min(ramp(d / taper)));
    }
    keep
}

pub(crate) fn fill(
    inputs: &[FillInput<'_>],
    width: usize,
    height: usize,
    edge_taper: f32,
    lambda: f64,
) -> Filled {
    let n = inputs.len();
    let pixels = width * height;
    let missing: Vec<Vec<bool>> = inputs
        .iter()
        .map(|input| {
            input
                .plane
                .par_iter()
                .zip(input.clipped)
                .map(|(v, &c)| !v.is_finite() || c)
                .collect()
        })
        .collect();
    let any_data: Vec<bool> = (0..pixels)
        .into_par_iter()
        .map(|i| inputs.iter().any(|input| input.plane[i].is_finite()))
        .collect();
    let data_pixels = any_data.iter().filter(|&&d| d).count().max(1);

    // First guesses, so every plane is complete before it is transformed:
    // the weighted mean of the other inputs with data at a pixel, else its
    // own (clipped) sample, else a smooth extension.
    let provisional: Vec<Vec<f32>> = (0..n)
        .map(|j| {
            let mut plane: Vec<f32> = (0..pixels)
                .into_par_iter()
                .map(|i| {
                    if !missing[j][i] {
                        return inputs[j].plane[i];
                    }
                    let (mut sum, mut weight) = (0.0_f64, 0.0_f64);
                    for (u, input) in inputs.iter().enumerate() {
                        if u != j && !missing[u][i] {
                            sum += input.weight * f64::from(input.plane[i]);
                            weight += input.weight;
                        }
                    }
                    if weight > 0.0 {
                        (sum / weight) as f32
                    } else {
                        inputs[j].plane[i]
                    }
                })
                .collect();
            push_pull_fill(&mut plane, width, height);
            plane
        })
        .collect();

    let mut planes = provisional.clone();
    let mut keeps = vec![vec![1.0_f32; pixels]; n];
    let mut replaced = vec![0.0; n];
    for j in 0..n {
        let missing_own: Vec<bool> = inputs[j].plane.iter().map(|v| !v.is_finite()).collect();
        // A gap is where this input has no data and another has: an edge
        // that no input crosses, such as the grid's own border, is not one,
        // and the input is kept whole up to it.
        let gap: Vec<bool> = missing_own
            .iter()
            .zip(&any_data)
            .map(|(&m, &d)| m && d)
            .collect();
        let clipped: Vec<bool> = inputs[j]
            .clipped
            .iter()
            .zip(&missing_own)
            .map(|(&c, &m)| c && !m)
            .collect();
        let has_gap = gap.iter().any(|&g| g);
        let has_clipped = clipped.iter().any(|&c| c);
        if !has_gap && !has_clipped {
            continue;
        }
        let gap_keep = has_gap.then(|| gap_keep(&gap, width, height, edge_taper));
        let clipped_distance = has_clipped.then(|| distance_to(&clipped, width, height));
        // How much of the input's own sample each pixel keeps.
        let keep: Vec<f32> = (0..pixels)
            .into_par_iter()
            .map(|i| {
                let from_gap = gap_keep.as_ref().map_or(1.0, |k| k[i]);
                let from_clip = clipped_distance
                    .as_ref()
                    .map_or(1.0, |d| ramp(d[i] / CLIPPED_TAPER));
                from_gap.min(from_clip)
            })
            .collect();
        let own_data: Vec<bool> = missing_own.iter().map(|&m| !m).collect();
        let from_own = distance_to(&own_data, width, height);
        // Pixels to predict, by which other inputs have data there, and by
        // tile.
        let mut patterns: BTreeMap<u64, BTreeMap<usize, Vec<usize>>> = BTreeMap::new();
        let mut count = 0usize;
        for i in 0..pixels {
            if !any_data[i] {
                continue;
            }
            if keep[i] >= 1.0 {
                continue;
            }
            count += 1;
            if from_own[i] > PREDICTION_REACH {
                continue;
            }
            let mut pattern = 0_u64;
            for (u, mask) in missing.iter().enumerate() {
                if u != j && mask[i] {
                    pattern |= 1 << u;
                }
            }
            let tile = (i / width / TILE) * width.div_ceil(TILE) + i % width / TILE;
            patterns
                .entry(pattern)
                .or_default()
                .entry(tile)
                .or_default()
                .push(i);
        }
        replaced[j] = count as f64 / data_pixels as f64;
        keeps[j] = keep.clone();
        for (pattern, tiles) in patterns {
            let present: Vec<usize> = (0..n)
                .filter(|&u| u != j && pattern & (1 << u) == 0)
                .collect();
            if present.is_empty() {
                // Nothing else saw these pixels: keep the input's own.
                continue;
            }
            let models: Vec<Model<'_>> = present.iter().map(|&u| inputs[u].model).collect();
            let own = &inputs[j].model;
            let sharpest = present
                .iter()
                .min_by(|&&a, &&b| {
                    let fwhm = |u: usize| inputs[u].model.psf.fwhm(inputs[u].model.channel);
                    fwhm(a).total_cmp(&fwhm(b))
                })
                .copied()
                .unwrap();
            // Never sharper than the data that fills it.
            let target_model = if own.psf.fwhm(own.channel)
                >= inputs[sharpest]
                    .model
                    .psf
                    .fwhm(inputs[sharpest].model.channel)
            {
                own
            } else {
                &inputs[sharpest].model
            };
            let combination = Combination::TargetPsf {
                target: Target::Psf(target_model.psf, target_model.channel),
                lambda,
            };
            let back = (-own.shift.0, -own.shift.1);
            let broadest = present
                .iter()
                .map(|&u| inputs[u].model.psf.fwhm(inputs[u].model.channel))
                .fold(own.psf.fwhm(own.channel), f64::max);
            let margin = padding(broadest);
            let mut whole: Option<Vec<f32>> = None;
            for pixels_of in tiles.into_values() {
                let mut bounds = [usize::MAX, usize::MAX, 0, 0];
                for &i in &pixels_of {
                    let (x, y) = (i % width, i / width);
                    bounds[0] = bounds[0].min(x);
                    bounds[1] = bounds[1].min(y);
                    bounds[2] = bounds[2].max(x + 1);
                    bounds[3] = bounds[3].max(y + 1);
                }
                let x0 = bounds[0].saturating_sub(margin);
                let y0 = bounds[1].saturating_sub(margin);
                let x1 = (bounds[2] + margin).min(width);
                let y1 = (bounds[3] + margin).min(height);
                let (w, h) = (x1 - x0, y1 - y0);
                let prediction_at: Box<dyn Fn(usize) -> f32 + '_> =
                    if (w * h) as f64 >= WHOLE_FRAME * pixels as f64 {
                        if whole.is_none() {
                            let sources: Vec<&[f32]> =
                                present.iter().map(|&u| provisional[u].as_slice()).collect();
                            whole = fuse_planes(
                                &sources,
                                &models,
                                width,
                                height,
                                margin,
                                &[(combination.clone(), back)],
                            )
                            .pop();
                        }
                        let whole = whole.as_ref().unwrap();
                        Box::new(move |i| whole[i])
                    } else {
                        let windows: Vec<Vec<f32>> = present
                            .iter()
                            .map(|&u| {
                                let mut window = Vec::with_capacity(w * h);
                                for y in y0..y1 {
                                    window.extend_from_slice(
                                        &provisional[u][y * width + x0..y * width + x1],
                                    );
                                }
                                window
                            })
                            .collect();
                        let sources: Vec<&[f32]> = windows.iter().map(Vec::as_slice).collect();
                        let predicted = fuse_planes(
                            &sources,
                            &models,
                            w,
                            h,
                            margin,
                            &[(combination.clone(), back)],
                        )
                        .pop()
                        .unwrap();
                        Box::new(move |i| {
                            let (x, y) = (i % width, i / width);
                            predicted[(y - y0) * w + (x - x0)]
                        })
                    };
                // Blended over the taper, so that the plane has no step
                // where its own data meet the prediction: transformed, a
                // step rings even where the input's share is whole.
                for &i in &pixels_of {
                    let a = keep[i];
                    let prediction = prediction_at(i);
                    planes[j][i] = if a > 0.0 && !missing[j][i] {
                        a * inputs[j].plane[i] + (1.0 - a) * prediction
                    } else {
                        prediction
                    };
                }
            }
        }
    }
    Filled {
        planes,
        keep: keeps,
        replaced,
    }
}
