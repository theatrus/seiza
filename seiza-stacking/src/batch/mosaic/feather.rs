//! Final-pass weights for a panel losing exposure depth in an overlap.
//! Mega Merge Mosaic feathers from fully covered cells in its Feather blend.
//! For a monolithic stack, the relevant coverage is the accumulated exposure
//! weight, even where every pixel still has at least one finite observation.
use super::{POINTS, Samples, distance_transform, extend};

pub(crate) struct Feather {
    pub(crate) width: usize,
    pub(crate) channels: usize,
    pub(crate) columns: usize,
    pub(crate) rows: usize,
    pub(crate) cell: usize,
    pub(crate) panels: Vec<usize>,
    pub(crate) maps: Vec<f32>,
}

/// A panel can be shallow but have steady exposure weight throughout the
/// overlap. Prefer it when a change of depth in its partner coincides
/// with a clear step in their difference at the same sky positions.
fn handoffs(
    samples: &Samples,
    channel: usize,
    depth: &[Vec<f64>],
    full: &[f64],
    overrides: &mut Vec<(usize, usize, usize)>,
) {
    let (cols, rows) = (samples.columns, samples.rows);
    let pair = |i: usize| {
        let mut seen = (0..depth.len()).filter(|&p| depth[p][i] > 0.0);
        let two = (seen.next()?, seen.next()?);
        seen.next().is_none().then_some(two)
    };
    let constant = |p: usize, i: usize, weight: f64| {
        (0..POINTS).all(|q| samples.at(p, i, q, channel).weight == weight)
    };
    let overlaps = (0..cols * rows).filter_map(|i| pair(i).map(|pair| (i, pair)));
    for (i, (a, b)) in overlaps {
        for (stable, incoming) in [(a, b), (b, a)] {
            let total = depth[stable][i];
            let weight = samples.at(stable, i, 0, channel).weight;
            if total < full[stable] / 2.0 || total >= full[stable] || !constant(stable, i, weight) {
                continue;
            }
            let mut partial = Vec::new();
            let mut complete = Vec::new();
            for q in 0..POINTS {
                let s = samples.at(incoming, i, q, channel);
                let Some(value) = s.mean() else { continue };
                let delta = value - samples.at(stable, i, q, channel).sum / weight;
                if s.weight * POINTS as f64 >= full[incoming] {
                    complete.push(delta);
                } else {
                    partial.push(delta);
                }
            }
            if partial.len().min(complete.len()) < POINTS / 8 {
                continue;
            }
            // Require a separation greater than three median absolute
            // deviations of the noisier group. A shared sky gradient
            // cancels before this test, and isolated stars carry little weight.
            let level = |v: &mut [f64]| {
                let median = super::median_f64(v);
                v.iter_mut().for_each(|d| *d = (*d - median).abs());
                (median, super::median_f64(v))
            };
            let (p, pm) = level(&mut partial);
            let (f, fm) = level(&mut complete);
            if (p - f).abs() <= 3.0 * pm.max(fm) {
                continue;
            }
            // Bilinear interpolation also uses adjacent cell centres.
            // Stop at a third panel or a change of the steady depth.
            let (x, y) = (i % cols, i / cols);
            for row in y.saturating_sub(1)..=(y + 1).min(rows - 1) {
                for col in x.saturating_sub(1)..=(x + 1).min(cols - 1) {
                    let j = row * cols + col;
                    if pair(j) == Some((a, b)) && constant(stable, j, weight) {
                        overrides.push((j * samples.shape.2 + channel, stable, incoming));
                    }
                }
            }
        }
    }
}

impl Feather {
    pub(super) fn from_samples(samples: &Samples) -> Option<Self> {
        if samples.samples.len() < 2 {
            return None;
        }
        let (width, _, channels) = samples.shape;
        let (columns, rows) = (samples.columns, samples.rows);
        let tiles = columns * rows;
        let stride = tiles * channels;
        let mut maps = vec![1.0; samples.samples.len() * stride];
        let mut has_rim = false;
        let mut overrides = Vec::new();
        for c in 0..channels {
            // The upper decile of covered cells represents the interior even
            // with sparse CFA sampling or unequal frame weights.
            let depth: Vec<Vec<f64>> = samples
                .samples
                .iter()
                .map(|panel| {
                    panel
                        .chunks_exact(POINTS * channels)
                        .map(|tile| {
                            tile.iter()
                                .skip(c)
                                .step_by(channels)
                                .map(|s| s.weight)
                                .sum()
                        })
                        .collect()
                })
                .collect();
            let full: Vec<f64> = depth
                .iter()
                .map(|panel| {
                    let mut covered: Vec<_> = panel.iter().copied().filter(|&w| w > 0.0).collect();
                    if covered.is_empty() {
                        return f64::INFINITY;
                    }
                    let at = (covered.len() - 1) * 9 / 10;
                    0.9 * *covered.select_nth_unstable_by(at, f64::total_cmp).1
                })
                .collect();
            let supported: Vec<_> = (0..tiles)
                .map(|i| depth.iter().zip(&full).any(|(d, &f)| d[i] >= f))
                .collect();
            if !(0..tiles).any(|i| depth.iter().filter(|d| d[i] > 0.0).count() > 1) {
                continue;
            }
            handoffs(samples, c, &depth, &full, &mut overrides);
            for (panel, (d, &f)) in depth.iter().zip(&full).enumerate() {
                // Only a handoff to a well-exposed partner starts a ramp.
                // A canvas edge shared by both panels is not a seam.
                let mut distance: Vec<_> = (0..tiles)
                    .map(|i| {
                        if supported[i] && d[i] < f {
                            0.0
                        } else {
                            f64::INFINITY
                        }
                    })
                    .collect();
                distance_transform(&mut distance, columns, rows, f64::INFINITY);
                for (i, &dist) in distance.iter().enumerate() {
                    let a = (dist / 4.0).clamp(0.0, 1.0) as f32;
                    maps[panel * stride + i * channels + c] = if supported[i] {
                        // Keep even a rim eligible if rejection removes its partner.
                        (a * a * (3.0 - 2.0 * a)).max(0.001)
                    } else {
                        f32::NAN
                    };
                }
            }
            for i in 0..tiles {
                let at = i * channels + c;
                if !supported[i] {
                    continue;
                }
                let strongest = maps[at..]
                    .iter()
                    .step_by(stride)
                    .copied()
                    .fold(0.0_f32, f32::max);
                for (map, d) in maps[at..].iter_mut().step_by(stride).zip(&depth) {
                    *map /= strongest;
                    has_rim |= *map < 1.0 && d[i] > 0.0;
                }
            }
        }
        if !has_rim && overrides.is_empty() {
            return None;
        }
        for panel in maps.chunks_mut(stride) {
            extend(panel, columns, rows, channels);
        }
        // Apply these locally after extension so that the preference
        // cannot propagate into unrelated, poorly covered cells.
        for (at, stable, incoming) in overrides {
            maps[stable * stride + at] = 1.0;
            maps[incoming * stride + at] = 0.001;
        }
        Some(Self {
            width,
            channels,
            columns,
            rows,
            cell: samples.cell,
            panels: samples.frame_panels.clone(),
            maps,
        })
    }

    pub(super) fn at_cell(&self, panel: usize, tile: usize, channel: usize) -> f32 {
        self.maps[(panel * self.rows * self.columns + tile) * self.channels + channel]
    }

    pub(crate) fn run(&self, frame: usize, start: usize) -> BlendRun<'_> {
        BlendRun {
            grid: self,
            frame,
            start,
        }
    }

    pub(super) fn factor(&self, frame: usize, sample: usize) -> f32 {
        let p = sample / self.channels;
        let grid = |v: usize, n: usize| {
            ((v as f32 + 0.5) / self.cell as f32 - 0.5).clamp(0.0, (n - 1) as f32)
        };
        let (gx, gy) = (
            grid(p % self.width, self.columns),
            grid(p / self.width, self.rows),
        );
        let (x, y) = (gx as usize, gy as usize);
        let (x1, y1) = ((x + 1).min(self.columns - 1), (y + 1).min(self.rows - 1));
        let base =
            self.panels[frame] * self.rows * self.columns * self.channels + sample % self.channels;
        let at = |x, y| self.maps[base + (y * self.columns + x) * self.channels];
        let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
        mix(
            mix(at(x, y), at(x1, y), gx - x as f32),
            mix(at(x, y1), at(x1, y1), gx - x as f32),
            gy - y as f32,
        )
    }
}

/// Spatial weights for one contiguous run of a registered observation.
#[derive(Clone, Copy)]
pub(crate) struct BlendRun<'a> {
    grid: &'a Feather,
    frame: usize,
    start: usize,
}
impl BlendRun<'_> {
    pub(crate) fn factor(&self, at: usize) -> f64 {
        f64::from(self.grid.factor(self.frame, self.start + at))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_depth_change_needs_a_step_between_panels() {
        let mut samples = Samples::new((16, 16, 1), &[0, 1, 2]);
        let full = [2.7 * POINTS as f64; 3];
        let detect = |s: &Samples| {
            let depth: Vec<_> = s
                .samples
                .iter()
                .map(|p| vec![p.iter().map(|s| s.weight).sum()])
                .collect();
            let mut found = Vec::new();
            handoffs(s, 0, &depth, &full, &mut found);
            found
        };
        for q in 0..POINTS {
            // A real sky feature coincides exactly with the depth change.
            let sky = if q < POINTS / 2 { 150.0 } else { 100.0 };
            let w = if q < POINTS / 2 { 2.0 } else { 3.0 };
            samples.samples[0][q].weight = 2.0;
            samples.samples[0][q].sum = 2.0 * sky;
            samples.samples[1][q].weight = w;
            samples.samples[1][q].sum = w * (sky + 5.0);
        }
        assert!(detect(&samples).is_empty());

        // A single outlier cannot move the paired median.
        samples.samples[1][0].sum += 5000.0;
        assert!(detect(&samples).is_empty());
        for s in &mut samples.samples[1][..POINTS / 2] {
            s.sum += s.weight * 10.0;
        }
        assert_eq!(detect(&samples), [(0, 0, 1)]);
        samples.samples[2][0].weight = 1.0;
        assert!(detect(&samples).is_empty());
    }
}
