//! Joining a stack made on a comet with the star field of a stack made on
//! the stars.
use crate::{Error, LinearImage, Result};
use rayon::prelude::*;

/// Where the comet lies in the two stacks [`compose_comet`] joins, and how
/// much of each to keep around it. Positions are in pixels of the stacks'
/// shared grid.
#[derive(Clone, Debug, PartialEq)]
pub struct CometLayers {
    /// The nucleus in the stack made on the comet.
    pub nucleus: (f64, f64),
    /// Where the nucleus lay among the stars while the frames were taken: the
    /// line it drew across the stack made on the stars, as its ends or as
    /// more points along it. Empty when that stack's star layer holds nothing
    /// of the comet.
    pub path: Vec<(f64, f64)>,
    /// The comet stack's own pixels are kept within this distance of the
    /// nucleus, where a star removal tool takes parts of the coma for stars,
    /// and give way to the starless ones by half as far again.
    pub head_radius: f64,
    /// The star layer is left out within this distance of the path, where it
    /// holds pieces of the smeared comet, and comes in by half as far again.
    pub path_radius: f64,
}

impl CometLayers {
    /// Layers for a `width` by `height` picture with radii that suit a comet
    /// whose head spans a few hundredths of it: 4% of the longer side about
    /// the nucleus and 3% about the path.
    pub fn new(nucleus: (f64, f64), path: Vec<(f64, f64)>, width: usize, height: usize) -> Self {
        let side = width.max(height) as f64;
        Self {
            nucleus,
            path,
            head_radius: 0.04 * side,
            path_radius: 0.03 * side,
        }
    }

    fn validate(&self) -> Result<()> {
        let finite = |(x, y): (f64, f64)| x.is_finite() && y.is_finite();
        if !finite(self.nucleus) || !self.path.iter().copied().all(finite) {
            return Err(invalid("a comet composite's positions must be finite"));
        }
        for radius in [self.head_radius, self.path_radius] {
            if !radius.is_finite() || radius < 0.0 {
                return Err(invalid(
                    "a comet composite's radii must be finite and not negative",
                ));
            }
        }
        Ok(())
    }
}

fn invalid(message: &str) -> Error {
    Error::Color(message.into())
}

/// How much is kept `distance` pixels from a place kept whole within
/// `radius`: 1 inside, easing to 0 at one and a half times the radius.
fn kept(distance: f64, radius: f64) -> f32 {
    if distance <= radius {
        return 1.0;
    }
    let t = ((distance - radius) / (0.5 * radius)).min(1.0);
    (1.0 - t * t * (3.0 - 2.0 * t)) as f32
}

/// The distance from `point` to the line through `path`'s points in turn.
fn distance_to_path(point: (f64, f64), path: &[(f64, f64)]) -> f64 {
    let to = |(x, y): (f64, f64)| (point.0 - x).hypot(point.1 - y);
    let Some((&first, rest)) = path.split_first() else {
        return f64::INFINITY;
    };
    let mut nearest = to(first);
    let mut from = first;
    for &end in rest {
        let (dx, dy) = (end.0 - from.0, end.1 - from.1);
        let length = dx * dx + dy * dy;
        let along = if length > 0.0 {
            (((point.0 - from.0) * dx + (point.1 - from.1) * dy) / length).clamp(0.0, 1.0)
        } else {
            0.0
        };
        nearest = nearest.min(to((from.0 + along * dx, from.1 + along * dy)));
        from = end;
    }
    nearest
}

/// A comet over its star field, from linear images on one grid:
///
/// - `comet`, a stack made on the comet, in which the stars trail;
/// - `comet_starless`, the same with what is left of the stars removed;
/// - `star_layer`, the stars of a stack made on the stars and nothing else:
///   that stack less its starless image, which is what StarXTerminator
///   writes as its stars image for a linear input.
///
/// The picture is the starless comet plus the star layer. About the nucleus
/// the comet stack's own pixels stand in for the starless ones, and along
/// the comet's path across the star stack the star layer is left out; see
/// [`CometLayers`]. The stars lie where the reference frame has them, and so
/// does the comet, so the picture shows the sky at that frame's time.
///
/// The images are mono or interleaved RGB, all alike, and stay linear:
/// stretch the result as any stack. A pixel the comet stack does not cover
/// is not covered in the result; the star layer adds nothing where it is
/// not finite or below zero.
pub fn compose_comet(
    comet: &LinearImage,
    comet_starless: &LinearImage,
    star_layer: &LinearImage,
    layers: &CometLayers,
) -> Result<LinearImage> {
    layers.validate()?;
    let shape = |image: &LinearImage| (image.width, image.height, image.channels);
    if comet.width == 0 || comet.height == 0 || !matches!(comet.channels, 1 | 3) {
        return Err(invalid(
            "a comet composite needs a nonempty mono or RGB comet stack",
        ));
    }
    if shape(comet_starless) != shape(comet) || shape(star_layer) != shape(comet) {
        return Err(invalid(
            "a comet composite's images must share one grid and channel count",
        ));
    }
    let (width, channels) = (comet.width, comet.channels);
    let mut result = comet.clone();
    result
        .data
        .par_chunks_mut(width * channels)
        .enumerate()
        .for_each(|(y, row)| {
            let from = y * width * channels;
            for x in 0..width {
                let at = (x as f64, y as f64);
                let head = kept(
                    (at.0 - layers.nucleus.0).hypot(at.1 - layers.nucleus.1),
                    layers.head_radius,
                );
                let field = 1.0 - kept(distance_to_path(at, &layers.path), layers.path_radius);
                for channel in 0..channels {
                    let index = x * channels + channel;
                    let own = row[index];
                    let starless = comet_starless.data[from + index];
                    let body = if starless.is_finite() {
                        starless + head * (own - starless)
                    } else {
                        own
                    };
                    let stars = star_layer.data[from + index];
                    let stars = if stars.is_finite() {
                        stars.max(0.0)
                    } else {
                        0.0
                    };
                    row[index] = body + field * stars;
                }
            }
        });
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(width: usize, height: usize, value: f32) -> LinearImage {
        LinearImage::new(width, height, 1, vec![value; width * height]).unwrap()
    }

    #[test]
    fn the_head_keeps_the_comet_stack_and_the_path_leaves_out_stars() {
        let (width, height) = (200, 100);
        let comet = flat(width, height, 10.0);
        let starless = flat(width, height, 4.0);
        let stars = flat(width, height, 1.0);
        let layers = CometLayers {
            nucleus: (150.0, 50.0),
            path: vec![(40.0, 50.0), (60.0, 50.0)],
            head_radius: 10.0,
            path_radius: 8.0,
        };
        let picture = compose_comet(&comet, &starless, &stars, &layers).unwrap();
        let at = |x: usize, y: usize| picture.data[y * width + x];
        // Far from both: the starless comet plus the stars.
        assert_eq!(at(100, 10), 5.0);
        // At the nucleus and within the head: the comet stack, plus stars.
        assert_eq!(at(150, 50), 11.0);
        assert_eq!(at(158, 50), 11.0);
        // Part way through the head's edge, part of each.
        assert!((at(162, 50) - 8.888).abs() < 1e-3, "{}", at(162, 50));
        assert_eq!(at(166, 50), 5.0);
        // Along the path, between and beside its ends: no stars.
        assert_eq!(at(50, 50), 4.0);
        assert_eq!(at(50, 57), 4.0);
        assert_eq!(at(33, 50), 4.0);
        assert_eq!(at(50, 63), 5.0);
    }

    #[test]
    fn uncovered_and_negative_samples_add_nothing() {
        let mut comet = flat(4, 1, 2.0);
        comet.data[0] = f32::NAN;
        let mut starless = flat(4, 1, 1.0);
        starless.data[1] = f32::NAN;
        let mut stars = flat(4, 1, 0.5);
        stars.data[2] = f32::NAN;
        stars.data[3] = -3.0;
        let layers = CometLayers {
            nucleus: (-100.0, 0.0),
            path: Vec::new(),
            head_radius: 1.0,
            path_radius: 1.0,
        };
        let picture = compose_comet(&comet, &starless, &stars, &layers).unwrap();
        assert!(picture.data[0].is_nan());
        assert_eq!(&picture.data[1..], &[2.5, 1.0, 1.0]);
    }

    #[test]
    fn mismatched_images_and_bad_radii_are_refused() {
        let comet = flat(4, 4, 1.0);
        let layers = CometLayers::new((1.0, 1.0), Vec::new(), 4, 4);
        assert!(compose_comet(&comet, &flat(4, 3, 1.0), &comet, &layers).is_err());
        let negative = CometLayers {
            head_radius: -1.0,
            ..layers.clone()
        };
        assert!(compose_comet(&comet, &comet, &comet, &negative).is_err());
        let nowhere = CometLayers {
            nucleus: (f64::NAN, 0.0),
            ..layers
        };
        assert!(compose_comet(&comet, &comet, &comet, &nowhere).is_err());
    }
}
