//! Dips that remain once the shared sky, aligned by its stars, is taken out.
//! Residuals stay in the subject's camera tiles, where foreground moves.
use super::shadows::{Curve, blur};
use super::sky::{MINIMUM_STARS, Star, Transform, median};
use super::{Exposure, RADIUS, Session, Side};

#[derive(Clone, Debug)]
pub(super) struct RegisteredFrame {
    pub index: usize,
    pub session: Session,
    pub width: usize,
    pub height: usize,
    /// How much darker each tile is than the aligned sky, in noise scales.
    /// NaN where too few exposures cover it.
    pub residual: Vec<f32>,
    pub curve: Option<Curve>,
    /// Too few exposures share nearly the same pointing, so the reference
    /// is a mosaic's partial overlaps.
    pub local: bool,
}

impl RegisteredFrame {
    pub fn measure(window: &[Exposure], at: usize, candidate: bool) -> Option<Self> {
        let exposure = &window[at];
        let field = exposure.field.as_ref()?;
        let session = exposure.session.as_ref()?;
        let usable = |e: &&Exposure| {
            e.stars().len() >= MINIMUM_STARS
                && e.field.as_ref().is_some_and(|f| !f.normalized.is_empty())
        };
        if !usable(&exposure) {
            return None;
        }
        let mut neighbors = window
            .iter()
            .filter(usable)
            .filter_map(|e| Some((session.seconds_to(e)?, e.field.as_ref()?)))
            .filter(|(delay, _)| (1..=session.limit(600)).contains(delay))
            .collect::<Vec<_>>();
        if neighbors.len() < 3 {
            return None;
        }
        neighbors.sort_by_key(|(delay, _)| *delay);
        let (w, h) = (field.columns, field.rows);
        let middle = Star::at(w as f32 / 2., h as f32 / 2.);
        let mut references = Vec::new();
        let mut close = Vec::new();
        for (_, other) in neighbors.into_iter().take(RADIUS) {
            let Some(map) = Transform::register(&field.stars, &other.stars) else {
                continue;
            };
            // On a mosaic a single shadow may affect most of the few
            // references covering one tile. Omit obvious obstructions.
            let shaded = other
                .shadows
                .as_ref()
                .is_some_and(|s| s.connected || s.branch);
            if !other.dark_patch() && !shaded {
                references.push((other.normalized.as_slice(), map));
            }
            let center = map.apply(middle);
            if (center.x - middle.x).abs() <= 6. && (center.y - middle.y).abs() <= 10. {
                close.push((other.normalized.as_slice(), map));
            }
            if close.len() == 10 {
                break;
            }
        }
        let local = close.len() < 6;
        if !local {
            references = close;
        } else if references.len() < 3 || field.dark_patch() || field.connected_shadow {
            return None;
        }
        references.truncate(10);

        let residual = sky_difference(&field.normalized, &references, w, h, local)?;
        let curve = candidate
            .then(|| residual_curve(&field.normalized, &residual, w, h))
            .flatten();
        Some(Self {
            index: exposure.index,
            session: session.clone(),
            width: w,
            height: h,
            residual,
            curve,
            local,
        })
    }

    /// The curve this frame shows, if at least three of the four frames
    /// nearest in time support it, all within a minute, or two long exposures.
    pub fn confirmed(&self, frames: &[Self]) -> bool {
        let Some(curve) = &self.curve else {
            return false;
        };
        let mut peers = frames
            .iter()
            .filter(|p| p.session.key == self.session.key && p.session.time != self.session.time)
            .map(|p| (self.session.time.abs_diff(p.session.time), p))
            .collect::<Vec<_>>();
        peers.sort_by_key(|(delay, _)| *delay);
        let (mut strong, mut supporting) = (0, 0);
        for (_, peer) in peers
            .iter()
            .take(4)
            .filter(|(delay, _)| *delay <= self.session.limit(60))
        {
            let mut best = 0_f32;
            for shift in -2..=2_isize {
                let (mut sum, mut covered) = (0., 0);
                for &p in &curve.path {
                    let (across, count) = curve.across(p, self.width, self.height);
                    if across
                        .checked_add_signed(shift)
                        .is_none_or(|across| across >= count)
                    {
                        continue;
                    }
                    let value = peer.residual[p.wrapping_add_signed(shift * curve.pitch as isize)];
                    if value.is_finite() {
                        sum += value.clamp(-2., 3.);
                        covered += 1;
                    }
                }
                if covered * 4 >= curve.path.len() * 3 {
                    best = best.max(sum / curve.path.len() as f32);
                }
            }
            strong += usize::from(best >= 1.);
            supporting += usize::from(best >= 0.5);
        }
        strong >= 2 && supporting >= 3
    }

    /// Whether `side` is still dark once the sky is aligned. A mosaic can put
    /// a different part of a nebula on the same sensor edge.
    pub fn edge_remains(&self, side: Side) -> bool {
        edge_remains(&self.residual, self.width, self.height, side)
    }
}

/// The median aligned sky less this one, over its noise.
fn sky_difference(
    sky: &[f32],
    references: &[(&[f32], Transform)],
    w: usize,
    h: usize,
    local: bool,
) -> Option<Vec<f32>> {
    let mut difference = vec![f32::NAN; sky.len()];
    let mut values = Vec::with_capacity(references.len());
    for (p, difference) in difference.iter_mut().enumerate() {
        values.clear();
        for (grid, map) in references {
            let u = map.apply(Star::at((p % w) as f32, (p / w) as f32));
            if !(u.x >= 0. && u.y >= 0. && u.x < (w - 1) as f32 && u.y < (h - 1) as f32) {
                continue;
            }
            let q = u.y as usize * w + u.x as usize;
            let (dx, dy) = (u.x.fract(), u.y.fract());
            values.push(
                (1. - dy) * ((1. - dx) * grid[q] + dx * grid[q + 1])
                    + dy * ((1. - dx) * grid[q + w] + dx * grid[q + w + 1]),
            );
        }
        if values.len() >= 3 {
            *difference = median(&mut values) - sky[p];
        }
    }
    let covered = difference.iter().map(|d| d.is_finite()).collect::<Vec<_>>();
    let finite = |values: &[f32]| -> Vec<f32> {
        values
            .iter()
            .zip(&covered)
            .filter_map(|(&value, &covered)| covered.then_some(value))
            .collect()
    };
    let mut known = finite(&difference);
    let needed = if local { 128. } else { sky.len() as f64 * 0.9 };
    if known.is_empty() || (known.len() as f64) < needed {
        return None;
    }
    let baseline = median(&mut known);
    for value in &mut difference {
        *value = if value.is_finite() {
            (*value - baseline).clamp(-0.07, 0.07)
        } else {
            0.
        };
    }
    blur(&mut difference, &mut vec![0.; sky.len()], w, h);
    let mut spread = finite(&difference);
    spread.iter_mut().for_each(|value| *value = value.abs());
    let noise = (1.4826 * median(&mut spread)).max(0.007);
    for (value, &covered) in difference.iter_mut().zip(&covered) {
        *value = if covered { *value / noise } else { f32::NAN };
    }
    Some(difference)
}

fn residual_curve(sky: &[f32], residual: &[f32], w: usize, h: usize) -> Option<Curve> {
    let mask = residual.iter().map(|&r| r > 1.7).collect::<Vec<_>>();
    let points = (0..mask.len()).filter(|&p| mask[p]).collect::<Vec<_>>();
    let curve = Curve::fit(&mask, &points, w, h)?;

    // Require an independent dip in the subject itself. Shadows or bright
    // stars in the reference alone must not reject a clear frame.
    let mut smooth = sky.to_vec();
    blur(&mut smooth, &mut vec![0.; sky.len()], w, h);
    let mut dip = 0.;
    let pitch = curve.pitch;
    for &p in &curve.path {
        if !residual[p].is_finite() {
            return None;
        }
        let (across, count) = curve.across(p, w, h);
        if across < 4 || across >= count - 4 {
            continue;
        }
        let center = smooth[p].min(smooth[p - pitch]).min(smooth[p + pitch]);
        let side = smooth[p - 4 * pitch].min(smooth[p + 4 * pitch]);
        dip += (side - center).clamp(-0.04, 0.04);
    }
    (dip >= 0.012 * curve.path.len() as f32).then_some(curve)
}

/// Compare the strongest residual in the strip along `side` with the strip
/// inside it. Missing overlap is not evidence against an edge shadow.
pub(super) fn edge_remains(residual: &[f32], w: usize, h: usize, side: Side) -> bool {
    let length = side.length(w, h);
    let (mut total, mut covered) = (0., 0);
    for i in 4..length - 4 {
        let (mut edge, mut inside) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for j in 0..7 {
            let a = residual[side.tile(i, j, w, h)];
            let b = residual[side.tile(i, j + 8, w, h)];
            if a.is_finite() && b.is_finite() {
                edge = edge.max(a);
                inside = inside.max(b);
            }
        }
        if edge.is_finite() {
            total += (edge - inside).clamp(-3., 3.);
            covered += 1;
        }
    }
    // Require half a noise scale of extra dimming across the strip.
    covered * 2 < length - 8 || total >= 0.5 * covered as f32
}
