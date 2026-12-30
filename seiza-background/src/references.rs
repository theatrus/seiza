//! Join photometrically calibrated fields without fitting a plane to
//! their overlaps. Trading a panel's offset for part of a common tilt
//! would give the reference a new gradient.

use crate::{Error, Result, solve_linear_system, validate_image};
use rayon::prelude::*;
use seiza_stats::median_f64;

/// A reference on the common grid, with the zero points used to build it.
#[derive(Clone, Debug)]
pub struct BackgroundReference {
    /// Row-major, interleaved pixels. Uncovered pixels are NaN.
    pub data: Vec<f32>,
    /// Constants added to each panel, in input order, then channel order.
    /// Each channel's offsets sum to zero.
    pub offsets: Vec<Vec<f64>>,
}

/// Combine registered reference fields on the same pixel grid.
///
/// Supply linear images in the same passband and photometric units, at
/// the same gain. Use NaN for missing samples. A pixel participates only
/// where all its channels are finite. The panels must connect through
/// overlaps with at least 16 common measurements. An overlap can connect
/// two panels through a third. Up to 256 panels are supported.
///
/// The fit adjusts one constant per panel and channel, leaving spatial
/// structure alone. A smooth taper blends pixels near footprint edges.
/// Use the returned data in [`crate::fit_background_against_reference`].
pub fn combine_background_references(
    references: &[&[f32]],
    width: usize,
    height: usize,
    channels: usize,
) -> Result<BackgroundReference> {
    if !(1..=crate::MAX_REFERENCE_PANELS).contains(&references.len()) {
        return Err(Error::InvalidImage(
            "supply 1 to 256 reference panels".into(),
        ));
    }
    for reference in references {
        validate_image(reference, width, height, channels, None)?;
    }
    let offsets = offsets(references, channels)?;
    let mut data = vec![f32::NAN; references[0].len()];
    let mut weights = vec![0.0_f32; width * height];
    let radius = (width.min(height) / 16).clamp(4, 255) as u8;
    let mut distances = vec![0_u8; width * height];
    for (input, offset) in references.iter().zip(&offsets) {
        distances_to_gap(input, width, channels, radius, &mut distances);
        data.par_chunks_mut(channels)
            .zip(weights.par_iter_mut())
            .enumerate()
            .try_for_each(|(i, (out, sum))| -> Result<()> {
                if distances[i] == 0 {
                    return Ok(());
                }
                let t = f32::from(distances[i]) / f32::from(radius);
                let weight = t * t * (3.0 - 2.0 * t);
                for ch in 0..channels {
                    let value = f64::from(input[i * channels + ch]) + offset[ch];
                    let previous = if *sum == 0.0 { 0.0 } else { f64::from(out[ch]) };
                    let share = f64::from(weight) / (f64::from(*sum) + f64::from(weight));
                    out[ch] = (previous + share * (value - previous)) as f32;
                    if !out[ch].is_finite() {
                        return Err(Error::InvalidImage(
                            "reference levels exceed the float range".into(),
                        ));
                    }
                }
                *sum += weight;
                Ok(())
            })?;
    }
    Ok(BackgroundReference { data, offsets })
}

/// Capped Manhattan distance inside the valid footprint. A panel that
/// extends to the target's border has no known gap there. Treating that
/// border as a gap would undo the taper where a seam meets the border.
fn distances_to_gap(
    input: &[f32],
    width: usize,
    channels: usize,
    radius: u8,
    distances: &mut [u8],
) {
    for (i, pixel) in input.chunks_exact(channels).enumerate() {
        let mut d = if pixel.iter().all(|x| x.is_finite()) {
            radius
        } else {
            0
        };
        if i >= width {
            d = d.min(distances[i - width].saturating_add(1));
        }
        if !i.is_multiple_of(width) {
            d = d.min(distances[i - 1].saturating_add(1));
        }
        distances[i] = d;
    }
    for i in (0..distances.len()).rev() {
        if i + width < distances.len() {
            distances[i] = distances[i].min(distances[i + width].saturating_add(1));
        }
        if !(i + 1).is_multiple_of(width) {
            distances[i] = distances[i].min(distances[i + 1].saturating_add(1));
        }
    }
}

/// One bit per complete pixel, shared by all overlaps of a panel. This
/// lets us count even very narrow or sparse overlaps exactly. A regular
/// subsample of the full image can miss an entire seam between two fields.
fn footprint(image: &[f32], channels: usize) -> Vec<u64> {
    image
        .par_chunks(64 * channels)
        .map(|block| {
            let mut word = 0;
            for (bit, pixel) in block.chunks_exact(channels).enumerate() {
                word |= u64::from(pixel.iter().all(|v| v.is_finite())) << bit;
            }
            word
        })
        .collect()
}

/// Bound the median scratch space by sampling in order of common pixels.
/// Weight each pair by its full overlap area in the subsequent graph fit.
fn overlap(a: &[u64], b: &[u64], mut measure: impl FnMut(usize)) -> usize {
    let common = a.iter().zip(b).map(|(a, b)| a & b);
    let count: usize = common.clone().map(|word| word.count_ones() as usize).sum();
    if count < 16 {
        return 0;
    }
    let stride = count.div_ceil(262_144);
    let mut skip = stride / 2;
    for (i, mut word) in common.enumerate() {
        let valid = word.count_ones() as usize;
        if skip >= valid {
            skip -= valid;
            continue;
        }
        while word != 0 {
            if skip == 0 {
                measure(64 * i + word.trailing_zeros() as usize);
                skip = stride - 1;
            } else {
                skip -= 1;
            }
            word &= word - 1;
        }
    }
    count
}

/// Fit all pair differences together. For each overlap use the median
/// of co-located differences so stars, holes and real sky structure do
/// not set the zero point. The graph Laplacian is shared by channels.
fn offsets(images: &[&[f32]], channels: usize) -> Result<Vec<Vec<f64>>> {
    let n = images.len();
    if n == 1 {
        return Ok(vec![vec![0.0; channels]]);
    }
    let footprints: Vec<_> = images
        .iter()
        .map(|image| footprint(image, channels))
        .collect();
    let mut normal = vec![vec![0.0; n]; n];
    let mut rhs = vec![vec![0.0; n]; channels];
    let mut samples = vec![Vec::new(); channels];
    for b in 1..n {
        for a in 0..b {
            for channel in &mut samples {
                channel.clear();
            }
            let count = overlap(&footprints[a], &footprints[b], |i| {
                for (ch, values) in samples.iter_mut().enumerate() {
                    let p = i * channels + ch;
                    values.push(f64::from(images[b][p]) - f64::from(images[a][p]));
                }
            });
            if count == 0 {
                continue;
            }
            let weight = count as f64;
            normal[a][a] += weight;
            normal[b][b] += weight;
            normal[a][b] -= weight;
            normal[b][a] -= weight;
            for (sums, sample) in rhs.iter_mut().zip(&samples) {
                let diff = weight * median_f64(sample).unwrap();
                sums[a] += diff;
                sums[b] -= diff;
            }
        }
    }
    let mut reached = vec![false; n];
    let mut pending = vec![0];
    reached[0] = true;
    while let Some(i) = pending.pop() {
        for (j, v) in normal[i].iter().enumerate() {
            if *v < 0.0 && !reached[j] {
                reached[j] = true;
                pending.push(j);
            }
        }
    }
    if let Some(index) = reached.iter().position(|v| !*v) {
        return Err(Error::DisconnectedReference { index });
    }
    // Add the constraint sum(offsets) = 0 to fix the arbitrary pedestal.
    for row in &mut normal {
        for entry in row {
            *entry += 1.0;
        }
    }
    let mut offsets = vec![Vec::with_capacity(channels); n];
    for sums in rhs {
        let solution = solve_linear_system(normal.clone(), sums)?;
        for (panel, offset) in offsets.iter_mut().zip(solution) {
            panel.push(offset);
        }
    }
    Ok(offsets)
}
