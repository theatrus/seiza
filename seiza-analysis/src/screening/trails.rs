//! Long, narrow bright streaks.
use super::sky::{Field, nth};

/// A narrow bright track can raise the comparison ring on either side of a
/// tile and read as a shadow. Find a thin vertical track, or a wider one at
/// any angle, in the sky grid.
pub(super) fn has_severe_trail(field: &Field) -> bool {
    let background = field.background;
    if background <= 0. {
        return false;
    }
    let (w, sky) = (field.columns, &field.sky);
    let level = 1.5 * f64::from(background);
    for x in 1..w.saturating_sub(1) {
        let mut run = 0;
        for p in (x..sky.len()).step_by(w) {
            let here = f64::from(sky[p]);
            if here >= level && here > 1.2 * f64::from(sky[p - 1].max(sky[p + 1])) {
                run += 1;
                if run >= 10 {
                    return true;
                }
            } else {
                run = 0;
            }
        }
    }
    has_linear_ridge(field, false) || has_linear_ridge(field, true)
}

/// Step along the longer projection of the line. Endpoints define slopes
/// from -1 to +1. Require a bright ridge with dark flanks along its full
/// length so broad gradients and isolated stars cannot qualify.
fn has_linear_ridge(field: &Field, transpose: bool) -> bool {
    const LENGTH: usize = 16;
    const FLANK: usize = 3;
    let (width, height, across, along) = if transpose {
        (field.rows, field.columns, field.columns, 1)
    } else {
        (field.columns, field.rows, 1, field.columns)
    };
    let sky = &field.sky;
    let ridge = |x: usize, y: usize| {
        let p = x * across + y * along;
        sky[p] >= 1.5 * field.background
            && sky[p] > 1.3 * sky[p - FLANK * across].max(sky[p + FLANK * across])
    };
    let inside = FLANK as isize..width as isize - FLANK as isize;
    for y in 0..(height + 1).saturating_sub(LENGTH) {
        for x in inside.clone() {
            if !ridge(x as usize, y) {
                continue;
            }
            for dx in 1 - LENGTH as isize..LENGTH as isize {
                let step = |i: usize| {
                    let offset = (dx as f64 * i as f64 / (LENGTH - 1) as f64).round_ties_even();
                    (x + offset as isize) as usize
                };
                if inside.contains(&(x + dx))
                    && ridge((x + dx) as usize, y + LENGTH - 1)
                    && (1..LENGTH - 1).all(|i| ridge(step(i), y + i))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Thin tracks can disappear in a median sky tile. Vote for lines in the
/// finer binned image, then check continuity along the strongest line.
pub(super) fn has_thin_trail(bins: &[f32], w: usize, h: usize) -> bool {
    if w.min(h) < 60 {
        return false;
    }
    // Light above the 9x9 mean around each bin.
    let mut signal = vec![0_f32; bins.len()];
    let mut columns = vec![0_f32; w];
    for y in 0..h {
        let mut sum = 0.;
        for x in 0..w {
            columns[x] += bins[y * w + x];
            if y >= 9 {
                columns[x] -= bins[(y - 9) * w + x];
            }
            sum += columns[x];
            if x >= 9 {
                sum -= columns[x - 9];
            }
            if x < 8 || y < 8 {
                continue;
            }
            let p = (y - 4) * w + x - 4;
            let smooth = 9. * bins[p]
                + 3. * (bins[p - 1] + bins[p + 1] + bins[p - w] + bins[p + w])
                + bins[p - w - 1]
                + bins[p - w + 1]
                + bins[p + w - 1]
                + bins[p + w + 1];
            signal[p] = smooth / 25. - sum / 81.;
        }
    }

    // Estimate the noise and bright tail from a subsample. Cap the number of
    // voters for unusually large sensors and flat images.
    let mut sample = (0..signal.len() / 7)
        .map(|i| signal[i * 7])
        .collect::<Vec<_>>();
    sample.sort_unstable_by(f32::total_cmp);
    let count = sample.len();
    let median = sample[count / 2];
    let cutoff = sample[count - 257.min(count / 50)];
    if cutoff <= 0. {
        return false;
    }
    for value in &mut sample {
        *value = (*value - median).abs();
    }
    let sigma = nth(&mut sample, count / 2) * 1.483;
    let mut points = Vec::with_capacity(2000);
    for (p, &value) in signal.iter().enumerate() {
        if value >= cutoff {
            points.push(((p % w) as f32, (p / w) as f32));
            if points.len() > 3500 {
                return false;
            }
        }
    }
    if points.len() < 75 {
        return false;
    }

    let offset = w as i32 + 1;
    let mut votes = vec![0_u32; 2 * w + h + 4];
    let (mut best, mut cos, mut sin, mut distance) = (0, 0., 0., 0.);
    for angle in 0..546 {
        let (s, c) = (angle as f32 * std::f32::consts::PI / 546.).sin_cos();
        votes.fill(0);
        for (x, y) in &points {
            votes[((x * c + y * s).round_ties_even() as i32 + offset) as usize] += 1;
        }
        for (i, pair) in votes.windows(2).enumerate() {
            let count = pair[0] + pair[1];
            if count > best {
                best = count;
                (cos, sin) = (c, s);
                distance = (i as i32 - offset) as f32 + 0.5;
            }
        }
    }
    if best < 75 {
        return false;
    }

    // Dense star clusters can win the vote but have gaps between stars.
    // Require a sustained run of locally bright samples.
    const LENGTH: usize = 60;
    let mut recent = [(0_i32, 0_f32, 0_f32); LENGTH];
    let (mut occupied, mut left, mut right) = (0, 0., 0.);
    let flank =
        (6. * sin).round_ties_even() as isize * w as isize + (6. * cos).round_ties_even() as isize;
    let limit = 6. * sigma;
    for i in 0..=2 * (w + h) {
        let t = i as f32 - (w + h) as f32;
        let (mut hit, mut a, mut b) = (0, 0., 0.);
        for j in [-1., 0., 1.] {
            let r = distance + j * 0.75;
            let x = (r * cos - t * sin).round_ties_even();
            let y = (r * sin + t * cos).round_ties_even();
            if x < 0. || x >= w as f32 || y < 0. || y >= h as f32 {
                continue;
            }
            let (x, y) = (x as usize, y as usize);
            let p = y * w + x;
            if signal[p] > median + 2. * sigma {
                hit = 1;
            }
            // A shadow edge also produces a positive high-pass response. A
            // real bright line rises above the sky on both sides.
            if x >= 6 && x < w - 6 && y >= 6 && y < h - 6 {
                let rise = |side: isize| {
                    (bins[p] - bins[p.wrapping_add_signed(side)])
                        .max(-limit)
                        .min(limit)
                        / 3.
                };
                a += rise(-flank);
                b += rise(flank);
            }
        }
        let old = std::mem::replace(&mut recent[i % LENGTH], (hit, a, b));
        occupied += hit - old.0;
        left += a - old.1;
        right += b - old.2;
        if occupied >= 47 && left.min(right) > LENGTH as f32 * 1.2 * sigma {
            return true;
        }
    }
    false
}
