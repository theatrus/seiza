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
//! colour of the star whose light most likely reaches it: the Gaia star
//! with the greatest flux beside the square of its distance. A faint star
//! in the halo of a bright one leaves the halo the bright star's colour.
//!
//! A catalogue lists stars down to a limit, and a star layer holds fainter
//! ones. A star with no Gaia star on it keeps the layer's own colour, or
//! with [`StarTints::color_unlisted`] takes the typical colour of the
//! listed stars, so the faint stars of a reddened field are not left white
//! beside coloured bright ones.
//!
//! The tints are relative: the brightest channel of each is 1. They say
//! nothing of how bright a star is in any broadband channel, which a
//! narrowband layer does not record. [`TintChange`] chooses whether a tint
//! changes a star's hue alone, keeping its luma, or its hue and its
//! brightness, which leaves a coloured star darker than it was.

use crate::space::WorkingSpace;
use crate::spectral::SpectralModel;
use crate::{ColorReferenceStar, Error, LinearImage, Result, StarPatches};
use rayon::prelude::*;
use std::collections::HashMap;
use std::collections::hash_map::Entry;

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
/// star's: on real frames such a patch is mostly faint stars joined by
/// their glows.
const CROWD_REACH: f32 = 12.0;
/// The square of a distance in pixels, added to a sample's squared distance
/// from a Gaia star when weighing whose light reaches it: even at its
/// centre, a star's light is spread over about a pixel.
const CORE: f32 = 1.0;
/// The G magnitude taken for a Gaia star listed without one: fainter than
/// the catalogue's limit, so it never outweighs a measured star.
const FAINTEST_G: f32 = 21.0;

/// One Gaia star matched to a patch: its place, its tint and its flux in
/// G, beside a star of magnitude 0.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Listed {
    at: [f32; 2],
    tint: [f32; 3],
    flux: f32,
}

impl Listed {
    /// How strongly this star's light reaches (`x`, `y`): its flux beside
    /// the square of its distance.
    fn weight_at(&self, x: f32, y: f32) -> f32 {
        self.flux / (self.distance_squared(x, y) + CORE)
    }

    fn distance_squared(&self, x: f32, y: f32) -> f32 {
        (self.at[0] - x).powi(2) + (self.at[1] - y).powi(2)
    }
}

/// A grid cell [`CROWD_REACH`] pixels wide, counted from 0.
type Cell = (i32, i32);

fn cell_of(x: f32, y: f32) -> Cell {
    (
        (x / CROWD_REACH).floor() as i32,
        (y / CROWD_REACH).floor() as i32,
    )
}

/// What a star's catalogue colour changes: see [`StarTints::planes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TintChange {
    /// The hue alone: each tint is scaled so its luma in the space the
    /// star layer's red, green and blue are in is 1. A white star keeps
    /// its luma, and its brightest channel rises above its value: a red
    /// star's red by about half again.
    Hue(WorkingSpace),
    /// The hue and the brightness: each tint is as the catalogue gives it,
    /// with its brightest channel at 1. A star keeps its brightest
    /// channel and loses some of the others' light, so a red or blue star
    /// is darker than a white one.
    HueAndBrightness,
}

/// Colours for the stars of a [`StarPatches`], from a catalogue.
#[derive(Clone, Debug, PartialEq)]
pub struct StarTints {
    /// The size of the plane the patches were found on.
    width: usize,
    height: usize,
    /// The Gaia stars matched to each patch.
    listed: Vec<Vec<Listed>>,
    /// For each patch too large to be one star that has Gaia stars, those
    /// stars filed by [`Cell`], as indices into its `listed`: a sample
    /// looks at the 3 × 3 cells around it, not at every star of the patch.
    crowds: HashMap<usize, HashMap<Cell, Vec<usize>>>,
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
        Self::with_spectra(patches, stars, model, white_bp_rp, &Default::default())
            .map(|(tints, _)| tints)
    }

    /// Place DR4 stars at the observation's Julian year and render their measured
    /// XP through the chosen passbands. Returns the tints and the numbers of
    /// matched catalog sources rendered with XP and with BP−RP, respectively.
    pub fn from_dr4(
        patches: &StarPatches,
        catalog: &seiza::catalog::gaia_dr4::GaiaDr4Catalog,
        wcs: &seiza::Wcs,
        model: &SpectralModel,
        white_bp_rp: f64,
        epoch: Option<f64>,
    ) -> Result<(Self, [usize; 2])> {
        use crate::color_calibration::{XpBands, dr4_image_rows, dr4_source};
        if epoch.is_some_and(|year| !year.is_finite()) {
            return Err(Error::Color("invalid observation epoch".into()));
        }
        model.validate()?;
        let (width, height) = patches.size();
        let rows = dr4_image_rows(
            catalog,
            wcs,
            width,
            height,
            catalog.coverage().max_mag,
            epoch,
        )
        .map_err(|err| Error::Color(err.to_string()))?;
        let bands = XpBands::new(model);
        let mut spectra = Vec::new();
        let mut sources = Vec::with_capacity(rows.len());
        for row in rows {
            let source = dr4_source(&row, crate::GaiaColorUse::Show, epoch);
            if let Some((spectrum, _)) = row.xp.as_ref().and_then(|xp| bands.spectrum(xp))
                && let Some(id) = source.source_id
            {
                spectra.push((id, None, spectrum));
            }
            sources.push(source);
        }
        let stars = crate::place_gaia_sources(wcs, width, height, None, &sources);
        Self::with_spectra(
            patches,
            &stars,
            model,
            white_bp_rp,
            &spectra.into_iter().collect(),
        )
    }

    fn with_spectra(
        patches: &StarPatches,
        stars: &[ColorReferenceStar],
        model: &SpectralModel,
        white_bp_rp: f64,
        spectra: &crate::GaiaSpectra,
    ) -> Result<(Self, [usize; 2])> {
        let mut counts = [0, 0];
        let (width, height) = patches.size();
        let rendering = model.star_rendering(white_bp_rp)?;
        // Catalogues repeat colours, and each one costs the passband
        // integrals of a black body.
        let mut tints: HashMap<u32, [f32; 3]> = HashMap::new();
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
            let tint = if let Some(spectrum) = star.source_id.and_then(|id| spectra.get(id)) {
                counts[0] += 1;
                let color = f64::from(bp_rp);
                rendering.rgb(model.spectrum_colors(spectrum, color), color)?
            } else {
                counts[1] += 1;
                match tints.entry(bp_rp.to_bits()) {
                    Entry::Occupied(known) => *known.get(),
                    Entry::Vacant(new) => {
                        let bp_rp = f64::from(bp_rp);
                        *new.insert(rendering.rgb(model.star_colors(bp_rp), bp_rp)?)
                    }
                }
            };
            let g = if star.g.is_finite() {
                star.g
            } else {
                FAINTEST_G
            };
            listed[patch].push(Listed {
                at: [star.x as f32, star.y as f32],
                tint,
                flux: 10.0_f32.powf(-0.4 * g.clamp(-2.0, 30.0)),
            });
        }
        let crowds = listed
            .iter()
            .enumerate()
            .filter(|(patch, stars)| patches.is_oversized(*patch) && !stars.is_empty())
            .map(|(patch, stars)| {
                let mut cells: HashMap<Cell, Vec<usize>> = HashMap::new();
                for (index, star) in stars.iter().enumerate() {
                    cells
                        .entry(cell_of(star.at[0], star.at[1]))
                        .or_default()
                        .push(index);
                }
                (patch, cells)
            })
            .collect();
        Ok((
            Self {
                width,
                height,
                listed,
                crowds,
                unlisted: None,
            },
            counts,
        ))
    }

    /// These tints with every star no Gaia star was matched to given the
    /// typical colour of the matched ones ([`StarTints::typical`]): the
    /// stars fainter than the catalogue's limit, which are otherwise left
    /// in the layer's colour beside coloured brighter stars. With no
    /// matched star there is no typical colour, and nothing changes. In a
    /// patch too large to be one star, the samples beyond
    /// [`CROWD_REACH`] of its Gaia stars take it too.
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
    /// whose light most likely reaches the sample, the unlisted stars'
    /// tint for a star with none, and `None` for a sample that keeps the
    /// layer's colour. `patches` are the patches these tints were made
    /// from.
    pub fn tint_at(
        &self,
        patches: &StarPatches,
        star: usize,
        x: usize,
        y: usize,
    ) -> Option<[f32; 3]> {
        let listed = self.listed.get(star)?;
        let (x, y) = (x as f32, y as f32);
        // Of equal weights the first listed wins, whichever order the stars
        // are looked at in.
        let strongest = |indices: &mut dyn Iterator<Item = usize>| {
            indices
                .map(|index| (listed[index].weight_at(x, y), index))
                .max_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)))
                .map(|(_, index)| listed[index].tint)
        };
        if !patches.is_oversized(star) {
            return strongest(&mut (0..listed.len())).or(self.unlisted);
        }
        let within =
            |index: &usize| listed[*index].distance_squared(x, y) <= CROWD_REACH * CROWD_REACH;
        let near = match self.crowds.get(&star) {
            Some(cells) => {
                let (cx, cy) = cell_of(x, y);
                strongest(
                    &mut (cy - 1..=cy + 1)
                        .flat_map(|ny| (cx - 1..=cx + 1).map(move |nx| (nx, ny)))
                        .filter_map(|cell| cells.get(&cell))
                        .flatten()
                        .copied()
                        .filter(within),
                )
            }
            None => strongest(&mut (0..listed.len()).filter(within)),
        };
        near.or(self.unlisted)
    }

    /// The tints as three planes the size of the stars' plane, red, green
    /// and blue: each sample of a star holds its tint
    /// ([`StarTints::tint_at`]), and every other sample 1. A star layer
    /// multiplied by them, channel by channel, takes the catalogue's
    /// colours and is unchanged elsewhere.
    ///
    /// `amount` is how strongly the colours show: 1 gives the colours as
    /// the catalogue has them, 0 none, and up to 4 saturates them, as the
    /// power each tint is raised to. `change` says whether a tint then
    /// keeps the star's luma ([`TintChange::Hue`]), with multipliers above
    /// 1, or not. A tint reaches [`SPREAD`] pixels beyond its patch.
    /// `patches` must be the patches these tints were made from.
    pub fn planes(
        &self,
        patches: &StarPatches,
        amount: f32,
        change: TintChange,
    ) -> Result<[Vec<f32>; 3]> {
        self.check(patches)?;
        let amount = clamp_amount(amount);
        let samples = self.width * self.height;
        let (mut red, mut green, mut blue) =
            (vec![1.0; samples], vec![1.0; samples], vec![1.0; samples]);
        red.par_iter_mut()
            .zip(green.par_iter_mut())
            .zip(blue.par_iter_mut())
            .enumerate()
            .for_each(|(at, ((red, green), blue))| {
                if let Some(tint) = self.multiplier(patches, at, amount, change) {
                    (*red, *green, *blue) = (tint[0], tint[1], tint[2]);
                }
            });
        Ok([red, green, blue])
    }

    /// The monochrome star plane `stars`, the plane `patches` were found
    /// on or one registered to it, as an RGB image with each star in its
    /// catalogue colour at `amount`, changed as `change` says
    /// ([`StarTints::planes`]). A star with no tint, and every sample
    /// outside a star, is the same in all three channels. A non-finite
    /// sample stays non-finite.
    pub fn color(
        &self,
        patches: &StarPatches,
        stars: &[f32],
        amount: f32,
        change: TintChange,
    ) -> Result<LinearImage> {
        self.check(patches)?;
        if stars.len() != self.width * self.height {
            return Err(Error::Color(
                "the star plane is not the size its stars were found on".into(),
            ));
        }
        let amount = clamp_amount(amount);
        let mut data = vec![0.0_f32; stars.len() * 3];
        data.par_chunks_mut(3).enumerate().for_each(|(at, pixel)| {
            let tint = self
                .multiplier(patches, at, amount, change)
                .unwrap_or([1.0; 3]);
            for (value, tint) in pixel.iter_mut().zip(tint) {
                *value = stars[at] * tint;
            }
        });
        Ok(LinearImage {
            width: self.width,
            height: self.height,
            channels: 3,
            data,
        })
    }

    /// Refuses `patches` other than the ones these tints were made from.
    fn check(&self, patches: &StarPatches) -> Result<()> {
        if patches.size() != (self.width, self.height) || patches.len() != self.listed.len() {
            return Err(Error::Color(
                "these star colours were made from other stars".into(),
            ));
        }
        Ok(())
    }

    /// What the sample at `at` is multiplied by at `amount`, changed as
    /// `change` says, or `None` to leave it as it is.
    fn multiplier(
        &self,
        patches: &StarPatches,
        at: usize,
        amount: f32,
        change: TintChange,
    ) -> Option<[f32; 3]> {
        let star = owner(patches, self.width, self.height, at)?;
        let tint = self
            .tint_at(patches, star, at % self.width, at / self.width)?
            .map(|value| value.powf(amount));
        Some(match change {
            TintChange::HueAndBrightness => tint,
            TintChange::Hue(space) => {
                // Every tint's channels are above 0, so its luma is too.
                let luma = space.luma(tint);
                tint.map(|value| value / luma)
            }
        })
    }
}

/// `amount` within 0 and [`MOST_AMOUNT`]; 0 when it is not a number.
fn clamp_amount(amount: f32) -> f32 {
    if amount.is_finite() {
        amount.clamp(0.0, MOST_AMOUNT)
    } else {
        0.0
    }
}

/// The star the sample at `at` takes its tint from: its own, or for a
/// sample of no star, the first in row order of the stars within 1 pixel,
/// then within [`SPREAD`] pixels.
fn owner(patches: &StarPatches, width: usize, height: usize, at: usize) -> Option<usize> {
    if let Some(star) = patches.star_at(at) {
        return Some(star);
    }
    let (x, y) = (at % width, at / width);
    for reach in 1..=SPREAD {
        for ny in y.saturating_sub(reach)..(y + reach + 1).min(height) {
            for nx in x.saturating_sub(reach)..(x + reach + 1).min(width) {
                if let Some(star) = patches.star_at(ny * width + nx) {
                    return Some(star);
                }
            }
        }
    }
    None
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
        gaia_of(x, y, 10.0, bp_rp)
    }

    fn gaia_of(x: f64, y: f64, g: f32, bp_rp: Option<f32>) -> ColorReferenceStar {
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

        let colored = tints
            .color(&patches, &plane, 1.0, TintChange::HueAndBrightness)
            .unwrap();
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
        let blue_at = |amount: f32| {
            tints
                .planes(&patches, amount, TintChange::HueAndBrightness)
                .unwrap()[2][center]
        };
        assert_eq!(blue_at(0.0), 1.0);
        let physical = model().star_rgb(2.0, white()).unwrap()[2];
        assert!((blue_at(1.0) - physical).abs() < 1e-6);
        assert!((blue_at(2.0) - physical * physical).abs() < 1e-6);
        // Outside the star and its edge, nothing changes.
        assert_eq!(
            tints
                .planes(&patches, 2.0, TintChange::HueAndBrightness)
                .unwrap()[2][0],
            1.0
        );
    }

    #[test]
    fn a_change_of_hue_alone_keeps_each_stars_luma() {
        let (width, height) = (60, 30);
        let mut plane = vec![0.0_f32; width * height];
        add_star(&mut plane, width, 15.0, 15.0, 100.0);
        add_star(&mut plane, width, 45.0, 15.0, 100.0);
        let patches = StarPatches::find_linear(&plane, width, height);
        let tints = StarTints::from_catalog(
            &patches,
            &[gaia(15.0, 15.0, Some(2.2)), gaia(45.0, 15.0, Some(0.0))],
            &model(),
            white(),
        )
        .unwrap();
        let space = WorkingSpace::Rec2020;
        for amount in [1.0, 2.0] {
            let hue = tints
                .planes(&patches, amount, TintChange::Hue(space))
                .unwrap();
            let both = tints
                .planes(&patches, amount, TintChange::HueAndBrightness)
                .unwrap();
            let at = |planes: &[Vec<f32>; 3], x: usize| {
                let at = 15 * width + x;
                [planes[0][at], planes[1][at], planes[2][at]]
            };
            for x in [15, 45] {
                let (kept, darker) = (at(&hue, x), at(&both, x));
                assert!((space.luma(kept) - 1.0).abs() < 1e-5, "{kept:?}");
                assert!(space.luma(darker) < 0.95, "{darker:?}");
                // The same hue: the two differ by one factor.
                let ratio = kept[0] / darker[0];
                assert!(
                    kept.iter()
                        .zip(darker)
                        .all(|(a, b)| (a / b - ratio).abs() < 1e-4),
                    "{kept:?} {darker:?}"
                );
            }
            // The red star's red rises above its value.
            assert!(at(&hue, 15)[0] > 1.0);
            // Outside the stars, nothing changes.
            assert_eq!(at(&hue, 30), [1.0; 3]);
        }
        let colored = tints
            .color(&patches, &plane, 1.0, TintChange::Hue(space))
            .unwrap();
        let center = 15 * width + 15;
        let pixel = [0, 1, 2].map(|channel| colored.data[center * 3 + channel]);
        assert!(
            (space.luma(pixel) - plane[center]).abs() < 1e-2,
            "{pixel:?}"
        );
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
        // Far from its Gaia stars, the patch is faint stars the catalogue
        // does not list, which take the typical colour when asked.
        let tints = tints.color_unlisted();
        assert!(is_tint_of(tints.tint_at(&patches, 0, 120, 60), 2.2));
    }

    #[test]
    fn a_faint_gaia_star_in_a_bright_stars_halo_leaves_it_the_bright_stars_colour() {
        let (width, height) = (60, 60);
        let mut plane = vec![0.0_f32; width * height];
        for (at, value) in plane.iter_mut().enumerate() {
            let (x, y) = ((at % width) as f32 - 30.0, (at / width) as f32 - 30.0);
            *value = 1000.0 * (-(x * x + y * y) / 200.0).exp();
        }
        let patches = StarPatches::find_linear(&plane, width, height);
        assert_eq!(patches.len(), 1);
        let tints = StarTints::from_catalog(
            &patches,
            &[
                gaia_of(30.0, 30.0, 5.0, Some(0.0)),
                gaia_of(38.0, 30.0, 16.0, Some(2.5)),
            ],
            &model(),
            white(),
        )
        .unwrap();
        // Beside the faint star, the bright star's light still wins.
        assert!(is_tint_of(tints.tint_at(&patches, 0, 38, 30), 0.0));
        assert!(is_tint_of(tints.tint_at(&patches, 0, 40, 30), 0.0));
    }

    #[test]
    fn a_crowded_patch_finds_the_same_star_through_its_grid_as_by_looking_at_all() {
        let (width, height) = (400, 300);
        let mut plane = vec![0.0_f32; width * height];
        for y in 10..190 {
            for x in 10..250 {
                plane[y * width + x] = 50.0;
            }
        }
        let patches = StarPatches::find_linear(&plane, width, height);
        assert!(patches.is_oversized(0));
        let mut stars = Vec::new();
        for index in 0..300 {
            let (x, y) = (
                12.0 + (index * 37 % 236) as f64,
                12.0 + (index * 53 % 176) as f64,
            );
            let g = 8.0 + (index % 9) as f32;
            stars.push(gaia_of(x, y, g, Some(0.2 * (index % 12) as f32)));
        }
        let tints = StarTints::from_catalog(&patches, &stars, &model(), white()).unwrap();
        let mut brute = tints.clone();
        brute.crowds.clear();
        for y in (10..190).step_by(7) {
            for x in (10..250).step_by(5) {
                assert_eq!(
                    tints.tint_at(&patches, 0, x, y),
                    brute.tint_at(&patches, 0, x, y),
                    "({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn tints_refuse_patches_they_were_not_made_from() {
        let (width, height) = (60, 30);
        let mut plane = vec![0.0_f32; width * height];
        add_star(&mut plane, width, 15.0, 15.0, 100.0);
        let patches = StarPatches::find_linear(&plane, width, height);
        let tints =
            StarTints::from_catalog(&patches, &[gaia(15.0, 15.0, Some(2.0))], &model(), white())
                .unwrap();
        add_star(&mut plane, width, 45.0, 15.0, 100.0);
        let other = StarPatches::find_linear(&plane, width, height);
        assert!(
            tints
                .planes(&other, 1.0, TintChange::HueAndBrightness)
                .is_err()
        );
        assert!(
            tints
                .color(&other, &plane, 1.0, TintChange::HueAndBrightness)
                .is_err()
        );
    }

    #[test]
    fn a_colour_with_no_light_in_a_channel_is_refused() {
        assert!(crate::spectral::rgb_beside([f64::NAN, 0.0], [0.0, 0.0], 1.0).is_err());
        assert!(crate::spectral::rgb_beside([0.0, f64::INFINITY], [0.0, 0.0], 1.0).is_err());
        assert!(crate::spectral::rgb_beside([0.0, 0.0], [0.0, 0.0], 1.0).is_ok());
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
        let blue = &tints
            .planes(&patches, 1.0, TintChange::HueAndBrightness)
            .unwrap()[2];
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
