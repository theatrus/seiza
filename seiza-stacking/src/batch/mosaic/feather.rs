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
        if !has_rim {
            return None;
        }
        for panel in maps.chunks_mut(stride) {
            extend(panel, columns, rows, channels);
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

    fn factor(&self, frame: usize, sample: usize) -> f32 {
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

/// Kept separately from the ordinary sample variance, which describes
/// observations under their statistical frame weights.
#[derive(Clone, Copy, Default)]
pub(crate) struct BlendMean {
    mean: f32,
    mass: f32,
}

pub(crate) struct BlendRun<'a> {
    pub(crate) grid: &'a Feather,
    pub(crate) frame: usize,
    pub(crate) start: usize,
    pub(crate) pixels: &'a mut [BlendMean],
}
impl BlendRun<'_> {
    pub(crate) fn take(&mut self, at: usize, sample: f32, weight: f64) {
        let w = weight * f64::from(self.grid.factor(self.frame, self.start + at));
        let pixel = &mut self.pixels[at];
        let mass = f64::from(pixel.mass) + w;
        pixel.mean =
            (f64::from(pixel.mean) + (f64::from(sample) - f64::from(pixel.mean)) * w / mass) as f32;
        pixel.mass = mass as f32;
    }
}
impl BlendMean {
    pub(crate) fn store(pixels: &[Self], means: &mut [f32], weights: &mut [f32]) {
        for ((p, m), w) in pixels.iter().zip(means).zip(weights) {
            *m = p.mean;
            *w = p.mass;
        }
    }
}
