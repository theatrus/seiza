//! Catalogue colours for the stars of a monochrome star layer.
//!
//! A star layer taken from one channel, such as the stars a star removal
//! took out of an H-alpha stack, has no colour of its own. [`StarTints`]
//! gives each of its stars the colour Gaia measured: the stars are found
//! once as patches ([`StarPatches`]), each Gaia star on the image is
//! matched to the patch it falls on, and the patch takes the colour a
//! calibrated camera records of a star of that BP − RP
//! ([`SpectralModel::star_rgb`]). Where a patch holds several Gaia stars,
//! as blended stars and crowded fields do, each of its samples takes the
//! colour of the Gaia star nearest to it.
//!
//! A catalogue lists stars down to a limit, and a star layer holds fainter
//! ones. A star with no Gaia star on it keeps the layer's own colour, or
//! with [`StarTints::color_unlisted`] takes the typical colour of the
//! listed stars, so the faint stars of a reddened field are not left white
//! beside coloured bright ones.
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
/// How far, in pixels, a Gaia star's colour reaches in a patch too large to
/// be one star: nebulosity left in the star layer, or a crowd of stars
/// whose glows touch. Beyond it a sample of such a patch is an unlisted
/// star's.
const CROWD_REACH: f32 = 12.0;

/// One Gaia star matched to a patch: its place and its tint.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Listed {
    at: [f32; 2],
    tint: [f32; 3],
}

/// Colours for the stars of a [`StarPatches`], from a catalogue.
#[derive(Clone, Debug, PartialEq)]
pub struct StarTints {
    /// The Gaia stars matched to each patch.
    listed: Vec<Vec<Listed>>,
    /// The tint of a star no Gaia star was matched to; `None` leaves it as
    /// it is.
    unlisted: Option<[f32; 3]>,
}

impl StarTints {
    /// The tints of the stars of `patches` from the Gaia stars placed on
    /// the same image, `stars` ([`crate::GaiaColors::stars_on`] or
    /// [`crate::place_gaia_sources`]).
    ///
    /// `model` gives the channels the colours are rendered through and
    /// `white_bp_rp` the star it renders white, such as
    /// [`crate::SOLAR_BP_RP`]. A Gaia star with a colour is matched to the
    /// patch within [`MATCH_REACH`] pixels of it. A star no Gaia star is
    /// matched to is left as it is, unless
    /// [`StarTints::color_unlisted`] says otherwise.
    pub fn from_catalog(
        patches: &StarPatches,
        stars: &[ColorReferenceStar],
        model: &SpectralModel,
        white_bp_rp: f64,
    ) -> Result<Self> {
        let (width, height) = patches.size();
        let mut listed = vec![Vec::new(); patches.len()];
        for star in stars {
            let Some(bp_rp) = star.bp_rp else {
                continue;
            };
            if !(star.x.is_finite() && star.y.is_finite()) {
                continue;
            }
            let Some(patch) = nearest_patch(patches, width, height, star.x, star.y) else {
                continue;
            };
            listed[patch].push(Listed {
                at: [star.x as f32, star.y as f32],
                tint: model.star_rgb(f64::from(bp_rp), white_bp_rp)?,
            });
        }
        Ok(Self {
            listed,
            unlisted: None,
        })
    }

    /// These tints with every star no Gaia star was matched to given the
    /// typical colour of the matched ones ([`StarTints::typical`]): the
    /// stars fainter than the catalogue's limit, which are otherwise left
    /// in the layer's colour beside coloured brighter stars. With no
    /// matched star there is no typical colour, and nothing changes.
    pub fn color_unlisted(mut self) -> Self {
        self.unlisted = self.typical();
        self
    }

    /// How many stars the tints are of: [`StarPatches::len`].
    pub fn len(&self) -> usize {
        self.listed.len()
    }

    /// Whether the patches had no star.
    pub fn is_empty(&self) -> bool {
        self.listed.is_empty()
    }

    /// How many stars a Gaia star with a colour was matched to.
    pub fn matched(&self) -> usize {
        self.listed.iter().filter(|stars| !stars.is_empty()).count()
    }

    /// The typical tint of the Gaia stars matched to a star: the median of
    /// each channel, scaled so the brightest is 1. `None` when none was
    /// matched.
    pub fn typical(&self) -> Option<[f32; 3]> {
        let tints: Vec<[f32; 3]> = self.listed.iter().flatten().map(|star| star.tint).collect();
        if tints.is_empty() {
            return None;
        }
        let median = [0, 1, 2].map(|channel| {
            let mut values: Vec<f32> = tints.iter().map(|tint| tint[channel]).collect();
            let middle = values.len() / 2;
            *values.select_nth_unstable_by(middle, f32::total_cmp).1
        });
        let brightest = median.into_iter().fold(f32::MIN_POSITIVE, f32::max);
        Some(median.map(|value| value / brightest))
    }

    /// The tint of the sample at (`x`, `y`) of star `star`, counted as
    /// [`StarPatches::star_at`] counts them: red, green and blue with the
    /// brightest at 1. It is the tint of the Gaia star matched to the star
    /// that is nearest the sample, the unlisted stars' tint for a star with
    /// none, and `None` for a sample that keeps the layer's colour.
    pub fn tint_at(
        &self,
        patches: &StarPatches,
        star: usize,
        x: usize,
        y: usize,
    ) -> Option<[f32; 3]> {
        let listed = self.listed.get(star)?;
        let crowd = patches.is_oversized(star);
        let (x, y) = (x as f32, y as f32);
        let nearest = listed
            .iter()
            .map(|star| {
                (
                    (star.at[0] - x).powi(2) + (star.at[1] - y).powi(2),
                    star.tint,
                )
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        match nearest {
            Some((distance, tint)) if !crowd || distance <= CROWD_REACH * CROWD_REACH => Some(tint),
            _ => self.unlisted,
        }
    }

    /// The tints as three planes the size of the stars' plane, red, green
    /// and blue: each sample of a star holds its tint
    /// ([`StarTints::tint_at`]), and every other sample 1. A star layer
    /// multiplied by them, channel by channel, takes the catalogue's
    /// colours and is unchanged elsewhere.
    ///
    /// `amount` is how strongly the colours show: 1 gives the colours as
    /// the catalogue has them, 0 none, and up to 4 saturates them, as the
    /// power each tint is raised to. A tint reaches [`SPREAD`] pixels
    /// beyond its patch.
    pub fn planes(&self, patches: &StarPatches, amount: f32) -> [Vec<f32>; 3] {
        assert_eq!(patches.len(), self.listed.len(), "the tints of these stars");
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
        let pixels: Vec<[f32; 3]> = owners
            .par_iter()
            .enumerate()
            .map(|(at, owner)| {
                let tint = match owner {
                    0 => None,
                    owner => self.tint_at(patches, *owner as usize - 1, at % width, at / width),
                };
                tint.map_or([1.0; 3], |tint| tint.map(|value| value.powf(amount)))
            })
            .collect();
        [0, 1, 2].map(|channel| pixels.par_iter().map(|pixel| pixel[channel]).collect())
    }

    /// The monochrome star plane `stars`, the plane `patches` were found
    /// on or one registered to it, as an RGB image with each star in its
    /// catalogue colour at `amount` ([`StarTints::planes`]). A star with no
    /// tint, and every sample outside a star, is the same in all three
    /// channels. A non-finite sample stays non-finite.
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

    fn gaia(x: f64, y: f64, bp_rp: Option<f32>) -> ColorReferenceStar {
        ColorReferenceStar {
            x,
            y,
            g: 10.0,
            bp_rp,
            source_id: None,
        }
    }

    fn white() -> f64 {
        f64::from(SOLAR_BP_RP)
    }

    fn model() -> SpectralModel {
        SpectralModel::chroma_rgb_imx571()
    }

    /// Whether `tint` is the tint of a star of `bp_rp`.
    fn is_tint_of(tint: Option<[f32; 3]>, bp_rp: f64) -> bool {
        let expected = model().star_rgb(bp_rp, white()).unwrap();
        tint.is_some_and(|tint| tint.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6))
    }

    #[test]
    fn a_star_of_the_white_reference_is_white_and_others_lean_red_or_blue() {
        let sun = model().star_rgb(white(), white()).unwrap();
        assert!(
            sun.iter().all(|value| (value - 1.0).abs() < 1e-6),
            "{sun:?}"
        );
        let red = model().star_rgb(2.2, white()).unwrap();
        assert_eq!(red[0], 1.0);
        assert!(red[0] > red[1] && red[1] > red[2], "{red:?}");
        let blue = model().star_rgb(0.0, white()).unwrap();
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
        let tints = StarTints::from_catalog(
            &patches,
            &[
                gaia(15.2, 14.9, Some(2.2)),
                gaia(45.0, 15.0, Some(0.0)),
                // No reliable colour: the third star keeps the layer's.
                gaia(75.0, 15.0, None),
                // On no star.
                gaia(60.0, 3.0, Some(3.0)),
            ],
            &model(),
            white(),
        )
        .unwrap();
        assert_eq!((tints.len(), tints.matched()), (3, 2));
        let tint = |x: usize| {
            let star = patches.star_at(15 * width + x).unwrap();
            tints.tint_at(&patches, star, x, 15)
        };
        assert!(is_tint_of(tint(15), 2.2));
        assert!(is_tint_of(tint(45), 0.0));
        assert_eq!(tint(75), None);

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
    fn an_unlisted_star_takes_the_typical_colour_when_asked() {
        let (width, height) = (120, 30);
        let mut plane = vec![0.0_f32; width * height];
        for x in [15.0, 45.0, 75.0, 105.0] {
            add_star(&mut plane, width, x, 15.0, 100.0);
        }
        let patches = StarPatches::find_linear(&plane, width, height);
        let tints = StarTints::from_catalog(
            &patches,
            &[
                gaia(15.0, 15.0, Some(1.0)),
                gaia(45.0, 15.0, Some(1.6)),
                gaia(75.0, 15.0, Some(2.4)),
            ],
            &model(),
            white(),
        )
        .unwrap();
        let unlisted = patches.star_at(15 * width + 105).unwrap();
        assert_eq!(tints.tint_at(&patches, unlisted, 105, 15), None);
        // The median of the three listed stars is the middle one's tint.
        assert!(is_tint_of(tints.typical(), 1.6));
        let tints = tints.color_unlisted();
        assert!(is_tint_of(tints.tint_at(&patches, unlisted, 105, 15), 1.6));
        // A listed star keeps its own.
        let listed = patches.star_at(15 * width + 15).unwrap();
        assert!(is_tint_of(tints.tint_at(&patches, listed, 15, 15), 1.0));
        // With no listed star there is no typical colour to give.
        let none = StarTints::from_catalog(&patches, &[], &model(), white())
            .unwrap()
            .color_unlisted();
        assert_eq!(none.tint_at(&patches, unlisted, 105, 15), None);
    }

    #[test]
    fn the_amount_sets_how_strongly_the_colour_shows() {
        let (width, height) = (30, 30);
        let mut plane = vec![0.0_f32; width * height];
        add_star(&mut plane, width, 15.0, 15.0, 100.0);
        let patches = StarPatches::find_linear(&plane, width, height);
        let tints =
            StarTints::from_catalog(&patches, &[gaia(15.0, 15.0, Some(2.0))], &model(), white())
                .unwrap();
        let center = 15 * width + 15;
        let blue_at = |amount: f32| tints.planes(&patches, amount)[2][center];
        assert_eq!(blue_at(0.0), 1.0);
        let physical = model().star_rgb(2.0, white()).unwrap()[2];
        assert!((blue_at(1.0) - physical).abs() < 1e-6);
        assert!((blue_at(2.0) - physical * physical).abs() < 1e-6);
        // Outside the star and its edge, nothing changes.
        assert_eq!(tints.planes(&patches, 2.0)[2][0], 1.0);
    }

    #[test]
    fn two_gaia_stars_on_one_patch_each_colour_the_samples_nearest_them() {
        let (width, height) = (40, 30);
        let mut plane = vec![0.0_f32; width * height];
        add_star(&mut plane, width, 17.0, 15.0, 100.0);
        add_star(&mut plane, width, 23.0, 15.0, 100.0);
        let patches = StarPatches::find_linear(&plane, width, height);
        assert_eq!(patches.len(), 1);
        let tints = StarTints::from_catalog(
            &patches,
            &[gaia(17.0, 15.0, Some(2.2)), gaia(23.0, 15.0, Some(0.0))],
            &model(),
            white(),
        )
        .unwrap();
        assert_eq!(tints.matched(), 1);
        assert!(is_tint_of(tints.tint_at(&patches, 0, 16, 15), 2.2));
        assert!(is_tint_of(tints.tint_at(&patches, 0, 24, 15), 0.0));
    }

    #[test]
    fn in_a_patch_too_large_for_one_star_a_colour_reaches_only_near_its_star() {
        // A lit block larger than any one star, with a Gaia star in it.
        // The block is under half the image, so the background is the
        // dark part.
        let (width, height) = (400, 300);
        let mut plane = vec![0.0_f32; width * height];
        for y in 10..190 {
            for x in 10..250 {
                plane[y * width + x] = 50.0;
            }
        }
        let patches = StarPatches::find_linear(&plane, width, height);
        assert_eq!(patches.len(), 1);
        assert!(patches.is_oversized(0));
        let tints =
            StarTints::from_catalog(&patches, &[gaia(60.0, 60.0, Some(2.2))], &model(), white())
                .unwrap();
        assert!(is_tint_of(tints.tint_at(&patches, 0, 64, 60), 2.2));
        assert_eq!(tints.tint_at(&patches, 0, 120, 60), None);
    }

    #[test]
    fn a_tint_reaches_the_faint_edge_of_its_star() {
        let (width, height) = (30, 30);
        let mut plane = vec![0.0_f32; width * height];
        add_star(&mut plane, width, 15.0, 15.0, 100.0);
        let patches = StarPatches::find_linear(&plane, width, height);
        let tints =
            StarTints::from_catalog(&patches, &[gaia(15.0, 15.0, Some(2.0))], &model(), white())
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
