//! The overlap equations cannot identify a plane shared by all panels.
//! Test sensitivity to the level prior. The measured sky may veto a
//! correction, but never supplies its amplitude.

use super::{Samples, TERMS, basis, dot, median_f64};

#[derive(Clone, Copy, Debug)]
struct Edge {
    vertical: bool,
    end: f64,
}

impl Edge {
    fn coordinates(self, [_, x, y]: [f64; TERMS]) -> (f64, f64) {
        let (along, across) = if self.vertical { (y, x) } else { (x, y) };
        (2. * along, 2. * across * self.end)
    }

    fn offset(self, phi: [f64; TERMS], slope: f64) -> f64 {
        let (x, y) = self.coordinates(phi);
        // Keep the brighter end fixed. Fade from the centre to the
        // outer third with zero derivative at both ends.
        let t = (1.5 * y).clamp(0., 1.);
        slope * (slope.signum() - x.clamp(-1., 1.)) * t * t * (3. - 2. * t)
    }
}

#[derive(Clone, Copy)]
struct Cell {
    sky: f64,
    difference: f64,
}

impl Samples {
    pub(super) fn correct_gradient(
        &self,
        channel: usize,
        planes: &[Vec<[f64; TERMS]>],
        reference: &[Vec<[f64; TERMS]>],
        alternate: &[Vec<[f64; TERMS]>],
        maps: &mut [Vec<f32>],
    ) {
        let phi = |tile| basis(self.shape, self.cell, self.columns, tile);
        let channels = self.shape.2;
        let cells = (0..self.columns * self.rows)
            .map(|tile| {
                let mut sky = Vec::new();
                let mut difference = Vec::new();
                for panel in 0..planes.len() {
                    let mut values = (0..super::POINTS)
                        .filter_map(|point| self.at(panel, tile, point, channel).mean())
                        .collect::<Vec<_>>();
                    if values.len() < super::POINTS / 2 {
                        continue;
                    }
                    let level = dot(&planes[panel][channel], &phi(tile));
                    sky.push(
                        median_f64(&mut values)
                            + level
                            + f64::from(maps[panel][tile * channels + channel]),
                    );
                    difference.push(
                        dot(&reference[panel][channel], &phi(tile))
                            - dot(&alternate[panel][channel], &phi(tile)),
                    );
                }
                (!sky.is_empty()).then(|| Cell {
                    sky: median_f64(&mut sky),
                    difference: median_f64(&mut difference),
                })
            })
            .collect::<Vec<_>>();
        // Each edge gets the outer third of the mosaic. In normalized
        // coordinates the centre is zero and each edge lies at +/-1.
        let mut best = None;
        for vertical in [false, true] {
            for end in [-1., 1.] {
                let edge = Edge { vertical, end };
                let (width, height) = if vertical {
                    (self.rows, self.columns)
                } else {
                    (self.columns, self.rows)
                };
                let mut strips = Vec::new();
                for row in 0..height {
                    let tile = |col| {
                        if vertical {
                            col * self.columns + row
                        } else {
                            row * self.columns + col
                        }
                    };
                    if edge.coordinates(phi(tile(0))).1 < 1. / 3. {
                        continue;
                    }
                    let line = (0..width)
                        .filter_map(|col| {
                            let i = tile(col);
                            Some((edge.coordinates(phi(i)).0, cells[i]?))
                        })
                        .collect::<Vec<_>>();
                    if let Some(strip) = trend(&line) {
                        strips.push(strip);
                    }
                }
                // Prefer the edge supported over the largest area.
                if let Some((votes, slope)) = supported(&strips)
                    && best.is_none_or(|(n, _, s): (usize, Edge, f64)| {
                        (votes, slope.abs()) > (n, s.abs())
                    })
                {
                    best = Some((votes, edge, slope));
                }
            }
        }
        if let Some((_, edge, slope)) = best {
            // The same interpolated field on every panel leaves all
            // pairwise differences and feather weights intact.
            for tile in 0..cells.len() {
                let delta = edge.offset(phi(tile), slope) as f32;
                for map in &mut *maps {
                    map[tile * channels + channel] += delta;
                }
            }
        }
    }
}

// Median long-baseline slopes limit the leverage of isolated bright knots.
fn trend(line: &[(f64, Cell)]) -> Option<Cell> {
    if line.len() < 6 || line.last()?.0 - line[0].0 < 1. {
        return None;
    }
    let mut sky = Vec::new();
    let mut difference = Vec::new();
    for (i, (x, a)) in line.iter().enumerate() {
        for (y, b) in &line[i + 1..] {
            let dx = y - x;
            if dx >= 0.5 {
                sky.push((b.sky - a.sky) / dx);
                difference.push((b.difference - a.difference) / dx);
            }
        }
    }
    Some(Cell {
        sky: median_f64(&mut sky),
        difference: median_f64(&mut difference),
    })
}

fn supported(strips: &[Cell]) -> Option<(usize, f64)> {
    if strips.len() < 5 {
        return None;
    }
    let slope = median_f64(&mut strips.iter().map(|s| s.difference).collect::<Vec<_>>());
    // Require two thirds of well-covered strips to agree on the
    // differential and predict at least a halving of the observed tilt.
    let votes = strips
        .iter()
        .filter(|s| {
            (s.difference - slope).abs() <= 0.5 * slope.abs()
                && (s.sky - slope).abs() < 0.5 * s.sky.abs()
        })
        .count();
    (votes * 3 >= 2 * strips.len()).then_some((votes, slope))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_probe_ignores_a_shared_filament() {
        use super::super::{BatchStackOptions, POINTS};
        let run = |amplitude: f64, enabled| {
            let mut samples = Samples::new((720, 592, 1), &(0..20).collect::<Vec<_>>());
            for panel in 0..20 {
                let (left, top) = (panel % 5 * 128, panel / 5 * 128);
                for i in 0..samples.samples[panel].len() {
                    let (x, y) = samples.position(i / POINTS, i % POINTS);
                    if !(left..left + 208).contains(&x) || !(top..top + 208).contains(&y) {
                        continue;
                    }
                    let strength = ((y as f64 - 210.) / 280.).clamp(0., 1.);
                    let ramp = (x as f64 - left as f64 - 103.5) * strength / 16.;
                    let dy = y as f64 - 480. + 30. * (x as f64 / 50.).sin();
                    let sample = &mut samples.samples[panel][i];
                    sample.weight = 1.;
                    sample.sum = 100. + ramp + amplitude * (-0.5 * (dy / 20.).powi(2)).exp();
                    sample.aperture_sum = sample.sum;
                }
            }
            samples
                .finish(&BatchStackOptions {
                    correct_mosaic_gradient: enabled,
                    ..Default::default()
                })
                .unwrap()
        };
        let delta = |amplitude| {
            let on = run(amplitude, true);
            let off = run(amplitude, false);
            on.residuals
                .iter()
                .flatten()
                .zip(off.residuals.iter().flatten())
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>()
        };
        let base = delta(0.);
        assert!(base.iter().any(|d| *d > 1.));
        assert!(
            base.iter()
                .zip(delta(0.5))
                .all(|(a, b)| (a - b).abs() < 1e-4)
        );
        // All panels receive the same correction everywhere, including
        // interpolated pixels on the boundary between two footprints.
        assert!(
            base.chunks_exact(base.len() / 20)
                .all(|map| map.iter().zip(&base).all(|(a, b)| (a - b).abs() < 1e-4))
        );
    }

    #[test]
    fn common_emission_alone_cannot_drive_a_correction() {
        let sky = Cell {
            sky: 12.,
            difference: 0.,
        };
        assert_eq!(supported(&[sky; 10]), None);
        let drift = Cell {
            sky: 12.,
            difference: 10.,
        };
        assert_eq!(supported(&[drift; 4]), None);
        assert_eq!(supported(&[drift; 8]), Some((8, 10.)));
        assert_eq!(supported(&[Cell { sky: -12., ..drift }; 8]), None);
        let mut mixed = [drift; 9];
        mixed[..4].fill(sky);
        assert_eq!(supported(&mixed), None);
    }

    #[test]
    fn isolated_emission_does_not_set_the_slope() {
        let mut line = (-8..=8)
            .map(|i| {
                let x = f64::from(i) / 8.;
                (
                    x,
                    Cell {
                        sky: 30. + 4. * x,
                        difference: 2. + 3. * x,
                    },
                )
            })
            .collect::<Vec<_>>();
        line[2].1.sky += 500.;
        line[12].1.sky += 20.;
        let strip = trend(&line).unwrap();
        assert_eq!(strip.sky, 4.);
        assert_eq!(strip.difference, 3.);
        assert!(trend(&line[..7]).is_none());
    }

    #[test]
    fn correction_rotates_and_leaves_the_opposite_half_untouched() {
        for vertical in [true, false] {
            for end in [-1., 1.] {
                let edge = Edge { vertical, end };
                for slope in [-3_f64, 3.] {
                    let point = |x, y| if vertical { [1., y, x] } else { [1., x, y] };
                    let bright = slope.signum() / 2.;
                    assert_eq!(edge.offset(point(bright, end / 2.), slope), 0.);
                    assert_eq!(edge.offset(point(-bright, end / 2.), slope), 6.);
                    assert_eq!(edge.offset(point(-bright, -end / 2.), slope), 0.);
                    assert_eq!(edge.offset(point(-bright, end / 6.), slope), 3.);
                }
            }
        }
    }
}
