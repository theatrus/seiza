//! Catalogue colours for the stars of a monochrome star layer.
//!
//! A star layer taken from one channel, such as the stars a star removal
//! took out of an H-alpha stack, has no colour of its own. [`StarTints`]
//! gives each of its stars the colour Gaia measured: the stars are found
//! once as patches ([`StarPatches`]), each Gaia star on the image is
//! matched to the patch it falls on, and the patch takes the colour a
//! calibrated camera records of a star of that BP − RP
//! ([`SpectralModel::star_rgb`]). A patch that holds several Gaia stars
//! takes their colours weighted by their G fluxes. A patch with no Gaia
//! star of a reliable colour keeps the layer's own colour.
//!
//! The tints are relative: the brightest channel of each is 1, so a tinted
//! star is never brighter than it was. They say nothing of how bright a
//! star is in any broadband channel, which a narrowband layer does not
//! record.

use crate::spectral::SpectralModel;
use crate::{ColorReferenceStar, Error, LinearImage, Result, StarPatches};
use rayon::prelude::*;

/// How far from a patch, in pixels, a Gaia star can be placed and still be
/// matched to it: a plate solve and a star's centre each differ by a
/// fraction of a pixel, and a faint star's patch is a few pixels wide.
const MATCH_REACH: isize = 2;
/// How many pixels beyond its patch a star's tint reaches, so the faint
/// edge of the star below the patch's floor takes the star's colour too.
const SPREAD: usize = 2;
/// The largest [`StarTints::planes`] amount.
const MOST_AMOUNT: f32 = 4.0;

/// One colour for each star of a [`StarPatches`], from a catalogue.
#[derive(Clone, Debug, PartialEq)]
pub struct StarTints {
    /// Each star's tint, its brightest channel 1; `None` for a star the
    /// catalogue gives no colour.
    tints: Vec<Option<[f32; 3]>>,
}

impl StarTints {
    /// The tint of each star of `patches` from the Gaia stars placed on
    /// the same image, `stars` ([`crate::GaiaColors::stars_on`] or
    /// [`crate::place_gaia_sources`]).
    ///
    /// `model` gives the channels the colours are rendered through and
    /// `white_bp_rp` the star it renders white, such as
    /// [`crate::SOLAR_BP_RP`]. A star takes the colours of the Gaia stars
    /// within [`MATCH_REACH`] pixels of its patch, weighted by their G
    /// fluxes. A patch too large to be one star takes none.
    pub fn from_catalog(
        patches: &StarPatches,
        stars: &[ColorReferenceStar],
        model: &SpectralModel,
        white_bp_rp: f64,
    ) -> Result<Self> {
        let (width, height) = patches.size();
        let mut sums = vec![([0.0_f64; 3], 0.0_f64); patches.len()];
        for star in stars {
            let Some(bp_rp) = star.bp_rp else {
                continue;
            };
            if !(star.x.is_finite() && star.y.is_finite() && star.g.is_finite()) {
                continue;
            }
            let Some(patch) = nearest_patch(patches, width, height, star.x, star.y) else {
                continue;
            };
            if patches.is_oversized(patch) {
                continue;
            }
            let rgb = model.star_rgb(f64::from(bp_rp), white_bp_rp)?;
            let flux = 10.0_f64.powf(-0.4 * f64::from(star.g));
            let (sum, weight) = &mut sums[patch];
            for (total, value) in sum.iter_mut().zip(rgb) {
                *total += flux * f64::from(value);
            }
            *weight += flux;
        }
        let tints = sums
            .into_iter()
            .map(|(sum, weight)| {
                let brightest = sum.into_iter().fold(0.0_f64, f64::max);
                (weight > 0.0 && brightest > 0.0)
                    .then(|| sum.map(|value| (value / brightest) as f32))
            })
            .collect();
        Ok(Self { tints })
    }

    /// How many stars the tints are of: [`StarPatches::len`].
    pub fn len(&self) -> usize {
        self.tints.len()
    }

    /// Whether the patches had no star.
    pub fn is_empty(&self) -> bool {
        self.tints.is_empty()
    }

    /// How many stars the catalogue gave a colour.
    pub fn matched(&self) -> usize {
        self.tints.iter().flatten().count()
    }

    /// The tint of star `star`, counted as [`StarPatches::star_at`] counts
    /// them: red, green and blue with the brightest at 1, or `None` for a
    /// star the catalogue gave no colour.
    pub fn tint(&self, star: usize) -> Option<[f32; 3]> {
        self.tints.get(star).copied().flatten()
    }

    /// The tints as three planes the size of the stars' plane, red, green
    /// and blue: each sample of a star holds the star's tint, and every
    /// other sample 1. A star layer multiplied by them, channel by
    /// channel, takes the catalogue's colours and is unchanged elsewhere.
    ///
    /// `amount` is how strongly the colours show: 1 gives the colours as
    /// the catalogue has them, 0 none, and up to 4 saturates them, as the
    /// power each tint is raised to. A tint reaches [`SPREAD`] pixels
    /// beyond its patch.
    pub fn planes(&self, patches: &StarPatches, amount: f32) -> [Vec<f32>; 3] {
        assert_eq!(patches.len(), self.tints.len(), "the tints of these stars");
        let amount = if amount.is_finite() {
            amount.clamp(0.0, MOST_AMOUNT)
        } else {
            0.0
        };
        let (width, height) = patches.size();
        let mut owners: Vec<u32> = (0..width * height)
            .into_par_iter()
            .map(|at| patches.star_at(at).map_or(0, |star| star as u32 + 1))
            .collect();
        for _ in 0..SPREAD {
            owners = spread_once(&owners, width, height);
        }
        let shown: Vec<[f32; 3]> = self
            .tints
            .iter()
            .map(|tint| tint.map_or([1.0; 3], |tint| tint.map(|value| value.powf(amount))))
            .collect();
        [0, 1, 2].map(|channel| {
            owners
                .par_iter()
                .map(|owner| match owner {
                    0 => 1.0,
                    owner => shown[*owner as usize - 1][channel],
                })
                .collect()
        })
    }

    /// The monochrome star plane `stars`, the plane `patches` were found
    /// on or one registered to it, as an RGB image with each star in its
    /// catalogue colour at `amount` ([`StarTints::planes`]). A star with no
    /// catalogue colour, and every sample outside a star, is the same in
    /// all three channels. A non-finite sample stays non-finite.
    pub fn color(&self, patches: &StarPatches, stars: &[f32], amount: f32) -> Result<LinearImage> {
        let (width, height) = patches.size();
        if stars.len() != width * height {
            return Err(Error::Color(
                "the star plane is not the size its stars were found on".into(),
            ));
        }
        let [red, green, blue] = self.planes(patches, amount);
        let mut data = vec![0.0_f32; stars.len() * 3];
        data.par_chunks_mut(3).enumerate().for_each(|(at, pixel)| {
            pixel[0] = stars[at] * red[at];
            pixel[1] = stars[at] * green[at];
            pixel[2] = stars[at] * blue[at];
        });
        Ok(LinearImage {
            width,
            height,
            channels: 3,
            data,
        })
    }
}

/// The star whose patch is nearest the pixel position (`x`, `y`), within
/// [`MATCH_REACH`] pixels of it.
fn nearest_patch(
    patches: &StarPatches,
    width: usize,
    height: usize,
    x: f64,
    y: f64,
) -> Option<usize> {
    let (cx, cy) = (x.round() as isize, y.round() as isize);
    let mut nearest: Option<(f64, usize)> = None;
    for py in cy - MATCH_REACH..=cy + MATCH_REACH {
        for px in cx - MATCH_REACH..=cx + MATCH_REACH {
            if px < 0 || py < 0 || px as usize >= width || py as usize >= height {
                continue;
            }
            let Some(star) = patches.star_at(py as usize * width + px as usize) else {
                continue;
            };
            let distance = (px as f64 - x).powi(2) + (py as f64 - y).powi(2);
            if nearest.is_none_or(|(least, _)| distance < least) {
                nearest = Some((distance, star));
            }
        }
    }
    nearest.map(|(_, star)| star)
}

/// `owners` with each sample of no star given the star of a neighbour, the
/// first in row order, when it has one.
fn spread_once(owners: &[u32], width: usize, height: usize) -> Vec<u32> {
    (0..owners.len())
        .into_par_iter()
        .map(|at| {
            if owners[at] != 0 {
                return owners[at];
            }
            let (x, y) = (at % width, at / width);
            for ny in y.saturating_sub(1)..(y + 2).min(height) {
                for nx in x.saturating_sub(1)..(x + 2).min(width) {
                    let owner = owners[ny * width + nx];
                    if owner != 0 {
                        return owner;
                    }
                }
            }
            0
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SOLAR_BP_RP;

    /// A round star of `peak` at (`cx`, `cy`), added into `plane`.
    fn add_star(plane: &mut [f32], width: usize, cx: f32, cy: f32, peak: f32) {
        for (at, value) in plane.iter_mut().enumerate() {
            let (x, y) = ((at % width) as f32 - cx, (at / width) as f32 - cy);
            *value += peak * (-(x * x + y * y) / 8.0).exp();
        }
    }

    fn gaia(x: f64, y: f64, g: f32, bp_rp: Option<f32>) -> ColorReferenceStar {
        ColorReferenceStar {
            x,
            y,
            g,
            bp_rp,
            source_id: None,
        }
    }

    fn white() -> f64 {
        f64::from(SOLAR_BP_RP)
    }

    #[test]
    fn a_star_of_the_white_reference_is_white_and_others_lean_red_or_blue() {
        let model = SpectralModel::chroma_rgb_imx571();
        let sun = model.star_rgb(white(), white()).unwrap();
        assert!(
            sun.iter().all(|value| (value - 1.0).abs() < 1e-6),
            "{sun:?}"
        );
        let red = model.star_rgb(2.2, white()).unwrap();
        assert_eq!(red[0], 1.0);
        assert!(red[0] > red[1] && red[1] > red[2], "{red:?}");
        let blue = model.star_rgb(0.0, white()).unwrap();
        assert_eq!(blue[2], 1.0);
        assert!(blue[2] > blue[1] && blue[1] > blue[0], "{blue:?}");
    }

    #[test]
    fn each_star_takes_the_colour_of_the_gaia_star_on_it() {
        let (width, height) = (90, 30);
        let mut plane = vec![0.0_f32; width * height];
        add_star(&mut plane, width, 15.0, 15.0, 400.0);
        add_star(&mut plane, width, 45.0, 15.0, 90.0);
        add_star(&mut plane, width, 75.0, 15.0, 250.0);
        let patches = StarPatches::find_linear(&plane, width, height);
        assert_eq!(patches.len(), 3);
        let model = SpectralModel::chroma_rgb_imx571();
        let tints = StarTints::from_catalog(
            &patches,
            &[
                gaia(15.2, 14.9, 9.0, Some(2.2)),
                gaia(45.0, 15.0, 11.0, Some(0.0)),
                // No reliable colour: the third star keeps the layer's.
                gaia(75.0, 15.0, 10.0, None),
                // On no star.
                gaia(60.0, 3.0, 8.0, Some(3.0)),
            ],
            &model,
            white(),
        )
        .unwrap();
        assert_eq!((tints.len(), tints.matched()), (3, 2));
        let star = |x: usize| patches.star_at(15 * width + x).unwrap();
        let same = |tint: Option<[f32; 3]>, bp_rp: f64| {
            let expected = model.star_rgb(bp_rp, white()).unwrap();
            tint.is_some_and(|tint| tint.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6))
        };
        assert!(same(tints.tint(star(15)), 2.2));
        assert!(same(tints.tint(star(45)), 0.0));
        assert_eq!(tints.tint(star(75)), None);

        let colored = tints.color(&patches, &plane, 1.0).unwrap();
        let pixel = |x: usize| {
            let at = (15 * width + x) * 3;
            [colored.data[at], colored.data[at + 1], colored.data[at + 2]]
        };
        // The red star keeps its red and loses blue; the blue star the
        // other way; neither is brighter than it was.
        let (red, blue) = (pixel(15), pixel(45));
        assert!((red[0] - plane[15 * width + 15]).abs() < 1e-3);
        assert!(red[2] < red[1] && red[1] < red[0]);
        assert!((blue[2] - plane[15 * width + 45]).abs() < 1e-3);
        assert!(blue[0] < blue[1] && blue[1] < blue[2]);
        // A star with no colour, and the sky, are gray.
        for x in [75, 60] {
            let gray = pixel(x);
            assert!(gray[0] == gray[1] && gray[1] == gray[2]);
        }
    }

    #[test]
    fn the_amount_sets_how_strongly_the_colour_shows() {
        let (width, height) = (30, 30);
        let mut plane = vec![0.0_f32; width * height];
        add_star(&mut plane, width, 15.0, 15.0, 100.0);
        let patches = StarPatches::find_linear(&plane, width, height);
        let model = SpectralModel::chroma_rgb_imx571();
        let tints = StarTints::from_catalog(
            &patches,
            &[gaia(15.0, 15.0, 9.0, Some(2.0))],
            &model,
            white(),
        )
        .unwrap();
        let center = 15 * width + 15;
        let blue_at = |amount: f32| tints.planes(&patches, amount)[2][center];
        assert_eq!(blue_at(0.0), 1.0);
        let physical = model.star_rgb(2.0, white()).unwrap()[2];
        assert!((blue_at(1.0) - physical).abs() < 1e-6);
        assert!((blue_at(2.0) - physical * physical).abs() < 1e-6);
        // Outside the star and its edge, nothing changes.
        assert_eq!(tints.planes(&patches, 2.0)[2][0], 1.0);
    }

    #[test]
    fn two_gaia_stars_on_one_patch_blend_by_their_fluxes() {
        let (width, height) = (40, 30);
        let mut plane = vec![0.0_f32; width * height];
        add_star(&mut plane, width, 18.0, 15.0, 100.0);
        add_star(&mut plane, width, 22.0, 15.0, 100.0);
        let patches = StarPatches::find_linear(&plane, width, height);
        assert_eq!(patches.len(), 1);
        let model = SpectralModel::chroma_rgb_imx571();
        let tint = |faint_g: f32| {
            StarTints::from_catalog(
                &patches,
                &[
                    gaia(18.0, 15.0, 8.0, Some(2.2)),
                    gaia(22.0, 15.0, faint_g, Some(0.0)),
                ],
                &model,
                white(),
            )
            .unwrap()
            .tint(0)
            .unwrap()
        };
        let red = model.star_rgb(2.2, white()).unwrap();
        // A much fainter blue companion barely moves the red star's tint;
        // an equal one moves it toward blue.
        let (with_faint, with_equal) = (tint(14.0), tint(8.0));
        assert!((with_faint[2] - red[2]).abs() < 0.01, "{with_faint:?}");
        assert!(with_equal[2] > with_faint[2] + 0.1, "{with_equal:?}");
    }

    #[test]
    fn a_tint_reaches_the_faint_edge_of_its_star() {
        let (width, height) = (30, 30);
        let mut plane = vec![0.0_f32; width * height];
        add_star(&mut plane, width, 15.0, 15.0, 100.0);
        let patches = StarPatches::find_linear(&plane, width, height);
        let model = SpectralModel::chroma_rgb_imx571();
        let tints = StarTints::from_catalog(
            &patches,
            &[gaia(15.0, 15.0, 9.0, Some(2.0))],
            &model,
            white(),
        )
        .unwrap();
        let blue = &tints.planes(&patches, 1.0)[2];
        // The first sample of the row outside the patch, and the one after.
        let edge = (15..width)
            .find(|x| patches.star_at(15 * width + x).is_none())
            .unwrap();
        assert!(blue[15 * width + edge] < 1.0);
        assert!(blue[15 * width + edge + 1] < 1.0);
        assert_eq!(blue[15 * width + edge + 2], 1.0);
    }

    #[test]
    fn linear_stars_are_found_whatever_their_unit() {
        let (width, height) = (60, 30);
        for unit in [1.0e-4_f32, 1.0, 6.0e4] {
            let mut plane = vec![0.0_f32; width * height];
            add_star(&mut plane, width, 15.0, 15.0, unit);
            add_star(&mut plane, width, 45.0, 15.0, unit * 0.01);
            assert_eq!(StarPatches::find_linear(&plane, width, height).len(), 2);
        }
    }
}
