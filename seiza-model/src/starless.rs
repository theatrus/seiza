//! A star-removal model's run: an image's stars taken out, and given back as
//! layers that add up to the image again.
//!
//! The network reads the image, the noise map made from it, and the places of
//! its stars. A caller lists the catalogue's stars over the image (from its
//! astrometric solution), or none; the run takes out those a first fit shows
//! and the detector's stars the catalogue lacks, as the model's training did
//! (`starless_fit`). A model that heals a catalogue fit reads that fit's
//! starless estimate and stars' model too ([`StarlessFit`]), which the run
//! makes from the image, and a model that reads the reach plane the fit's
//! starlight spread far over the whole image.
//!
//! The whole image is read about one level and one scale, its median and its
//! noise map's median, each with a pixel nothing covers read as 0, as the
//! trainer reads its windows; so every tile reads a pixel as every other
//! does and nothing changes where tiles meet. Each tile's planes are
//! compressed as
//! `asinh((x − level) / (scale · asinh))` ([`StarlessCard`]); the network
//! gives the starless image as a residual on its baseline in that space, and
//! each of its layers about zero, and both are taken back through `sinh`.
//!
//! What it gives adds back to the image ([`Starless::kept`]): the starless
//! image, the stars (their cores and wings, with their photon noise, and the
//! halos' share that leaves with them), the diffraction spikes, and the
//! galaxies moved out of the starless image, where a caller moves them: the
//! network's layer, but a galaxy larger than the network sees is moved as one
//! piece or left whole (`starless_galaxies`).
//!
//! Stars only add light, so the starless image is never brighter than the
//! image by more than `ADDED_NOISE` (4) times the noise map at a pixel: what a
//! network gives over that is taken off its galaxies first, then off the
//! rest of the starless image. A model that keeps a star's light as a
//! galaxy's, or makes more, then leaves the star where it was instead of
//! drawing a brighter blob there.

use crate::backend::{Backend, BackendOptions, Precision, runtime};
use crate::bundle::{
    InputPlane, KeptShares, ModelBundle, ModelCard, NoisePlane, StarlessCard, StarlessLayer, Task,
};
use crate::error::ModelError;
use crate::model::{ImageView, Progress, compile_cache, engine_graph};
use crate::noise::{image_map, noise_input};
use crate::session::{OrtGraph, TensorShape};
use crate::starless_fit::{GalaxyEllipse, Measured, fitted_sky, reach_plane, shown_stars};
use crate::starless_galaxies::{Galaxies, moved_galaxies};
use crate::stats::median_f32;
use crate::tiles::{Grid, Runs, Sessions, TilePlanes, Tiling, infer_grid};
use rayon::prelude::*;
use seiza_stars::CatalogueStar;
use std::ops::Range;
use std::sync::OnceLock;

/// A catalogue fit of one channel's stars: the image with the fitted stars
/// taken out, and the stars' model. Each plane is the channel's `width` ×
/// `height`, row-major, NaN where the image is.
///
/// A model that heals the fit reads both, exactly as its training's fit made
/// them: the stars listed at their places, fitted with the PSF field measured
/// on the image itself, bright stars' places refined, the field's systematic
/// miss taken out of every star, and bright stars carried past their stamps
/// by a smooth wing. A run makes it from the image; a caller that has one,
/// with the stars it took out, may give it instead
/// ([`StarlessOptions::fit`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StarlessFit {
    /// The image less the fitted stars.
    pub starless: Vec<f32>,
    /// The fitted stars' light.
    pub model: Vec<f32>,
}

impl StarlessFit {
    fn check(&self, pixels: usize) -> Result<(), ModelError> {
        for (plane, what) in [
            (&self.starless, "starless estimate"),
            (&self.model, "model"),
        ] {
            if plane.len() != pixels {
                return Err(ModelError::InvalidImage(format!(
                    "the fit's {what} holds {} samples, not the channel's {pixels}",
                    plane.len()
                )));
            }
        }
        Ok(())
    }
}

/// What a caller gives a star removal besides the image and its stars, and
/// what it may watch and stop.
#[derive(Clone, Copy, Default)]
pub struct StarlessOptions<'a> {
    /// The object catalogue's galaxies over the image. A catalogue star
    /// within one that is the galaxy's own source, poorly fitted as a star or
    /// near its middle, is left in the starless image with it, and so is a
    /// detected star within one. The run's own fit takes no halo about a
    /// star within one. Where [`Starless::kept`] moves the galaxies out of
    /// the starless image, one whose semi-major axis is over the card's
    /// `reach_px` is moved as one piece.
    pub galaxies: &'a [GalaxyEllipse],
    /// The catalogue fit of each channel, in order, made by the caller: the
    /// stars given are then the ones it took out, and are marked as they are
    /// given, with no first fit to choose them. None, the run's own: it
    /// lists the stars the image shows and fits them. A model that does not
    /// read the fit takes no notice of one.
    pub fit: Option<&'a [StarlessFit]>,
    /// The track each star drew across a stack that held a comet still. Each
    /// of `stars` is then marked along its track, as the model's training
    /// marked a comet stack's, and nothing is fitted: no PSF field is
    /// measured, which trailed stars do not give, no first fit chooses the
    /// stars, the fit's starless estimate is the image itself and its stars'
    /// model is empty. Give the catalogue's every star whose track crosses
    /// the image, on it or off it. A caller's `fit` is still read in place
    /// of the empty one. None for a stack held on the stars.
    pub track: Option<StarTrack>,
    /// Told after each tile.
    pub progress: Option<&'a (dyn Fn(Progress) + Sync)>,
    /// Asked before each tile: true stops the run.
    pub cancel: Option<&'a (dyn Fn() -> bool + Sync)>,
}

/// The line every star drew across a comet stack, whose frames were moved
/// to hold the comet still: a star at `s` in the stack's reference frame
/// shows from `s − ends[0]` to `s − ends[1]`, in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarTrack {
    /// How far the stack's first and last moments moved the comet from its
    /// place in the reference frame, x then y.
    pub ends: [(f64, f64); 2],
}

impl StarTrack {
    /// The track of a comet stack whose nucleus lies at `nucleus` and drew
    /// the line from `path[0]` to `path[1]` across a stack of the same frames
    /// made on the stars: the cards `seiza stack --comet` writes (`CMTNUCX`,
    /// `CMTNUCY` and `CMTPTHX1` to `CMTPTHY2`).
    pub fn of_comet(nucleus: (f64, f64), path: [(f64, f64); 2]) -> Self {
        Self {
            ends: path.map(|(x, y)| (x - nucleus.0, y - nucleus.1)),
        }
    }

    /// The track's length in pixels.
    pub fn length(&self) -> f64 {
        let [(x0, y0), (x1, y1)] = self.ends;
        (x1 - x0).hypot(y1 - y0)
    }

    /// How far a star's track reaches from its place, in pixels, along x
    /// or y: a star this far off the image may still cross it.
    pub fn reach(&self) -> f64 {
        self.ends
            .iter()
            .flat_map(|&(x, y)| [x.abs(), y.abs()])
            .fold(0.0, f64::max)
    }
}

/// The one level and scale a whole channel is read about: its median, and its
/// noise map's, and the card's compression.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reading {
    /// The channel's median.
    level: f32,
    /// The noise map's median.
    scale: f32,
    /// The card's compression, in units of the scale.
    asinh: f32,
    /// `scale · asinh`, rounded once, as the trainer divides by it.
    unit: f32,
}

impl Reading {
    /// The reading of a channel's `plane` and its noise map `sigma`, each
    /// pixel that is not finite read as 0, as the trainer's windows hold
    /// them. A noise map whose median is 0 reads in units of 1, as the
    /// trainer's does. None when the plane has no finite pixel.
    pub(crate) fn of(plane: &[f32], sigma: &[f32], asinh: f64) -> Option<Self> {
        if !plane.par_iter().any(|value| value.is_finite()) {
            return None;
        }
        let zeroed = |values: &[f32]| -> Vec<f32> {
            values
                .par_iter()
                .map(|&value| if value.is_finite() { value } else { 0.0 })
                .collect()
        };
        let level = median_f32(&mut zeroed(plane))?;
        let scale = median_f32(&mut zeroed(sigma))?;
        let scale = if scale == 0.0 { 1.0 } else { scale };
        Some(Self::new(level, scale, asinh))
    }

    pub(crate) fn new(level: f32, scale: f32, asinh: f64) -> Self {
        Self {
            level,
            scale,
            asinh: asinh as f32,
            unit: (f64::from(scale) * asinh) as f32,
        }
    }

    /// `value` read about `about`: `asinh((value − about) / (scale · asinh))`.
    pub(crate) fn compressed(&self, value: f32, about: f32) -> f32 {
        ((value - about) / self.unit).asinh()
    }

    /// [`Reading::compressed`]'s inverse.
    pub(crate) fn released(&self, value: f32, about: f32) -> f32 {
        value.sinh() * self.scale * self.asinh + about
    }
}

/// A plane marking each of `stars` at the pixel its place rounds to, half to
/// even, with its light's share of the brightest's, `10^(−0.4 (m − m₀))`,
/// the larger where two fall on one pixel. The brightest is the brightest of
/// all listed, on the image or off it; a star with no finite place or
/// magnitude is passed over.
pub(crate) fn star_places(stars: &[CatalogueStar], width: usize, height: usize) -> Vec<f32> {
    let mut plane = vec![0.0_f32; width * height];
    let listed = || {
        stars
            .iter()
            .filter(|star| star.x.is_finite() && star.y.is_finite() && star.magnitude.is_finite())
    };
    let Some(brightest) = listed().map(|star| star.magnitude).reduce(f64::min) else {
        return plane;
    };
    for star in listed() {
        let (column, row) = (star.x.round_ties_even(), star.y.round_ties_even());
        if !(column >= 0.0 && row >= 0.0 && column < width as f64 && row < height as f64) {
            continue;
        }
        let at = &mut plane[row as usize * width + column as usize];
        let share = 10.0_f64.powf(-0.4 * (star.magnitude - brightest)) as f32;
        *at = at.max(share);
    }
    plane
}

/// [`star_places`] for a comet stack: each of `stars` marked with its light's
/// share at every pixel its track crosses, the track stepped from
/// `s − ends[0]` to `s − ends[1]` at `⌈2 · length⌉ + 1` places, two at
/// least, each rounded half to even, as the trainer's `segments_plane`
/// marks them. With how many stars' tracks cross the image.
pub(crate) fn track_places(
    stars: &[CatalogueStar],
    track: &StarTrack,
    width: usize,
    height: usize,
) -> (Vec<f32>, usize) {
    let mut plane = vec![0.0_f32; width * height];
    let listed = || {
        stars
            .iter()
            .filter(|star| star.x.is_finite() && star.y.is_finite() && star.magnitude.is_finite())
    };
    let Some(brightest) = listed().map(|star| star.magnitude).reduce(f64::min) else {
        return (plane, 0);
    };
    let [(x0, y0), (x1, y1)] = track.ends;
    let steps = ((2.0 * track.length()).ceil() as usize).max(2) + 1;
    // As numpy's `linspace(0, 1, steps)` places them, its last exactly 1.
    let step = 1.0 / (steps - 1) as f64;
    let path: Vec<(f64, f64)> = (0..steps)
        .map(|index| {
            let along = if index + 1 == steps {
                1.0
            } else {
                index as f64 * step
            };
            (x0 + along * (x1 - x0), y0 + along * (y1 - y0))
        })
        .collect();
    let mut crossing = 0;
    for star in listed() {
        let share = 10.0_f64.powf(-0.4 * (star.magnitude - brightest)) as f32;
        let mut crosses = false;
        for &(dx, dy) in &path {
            let (column, row) = (
                (star.x - dx).round_ties_even(),
                (star.y - dy).round_ties_even(),
            );
            if !(column >= 0.0 && row >= 0.0 && column < width as f64 && row < height as f64) {
                continue;
            }
            let at = &mut plane[row as usize * width + column as usize];
            *at = at.max(share);
            crosses = true;
        }
        crossing += usize::from(crosses);
    }
    (plane, crossing)
}

/// How many of `stars` fall on an image of `width` × `height`.
fn stars_on(stars: &[CatalogueStar], width: usize, height: usize) -> usize {
    stars
        .iter()
        .filter(|star| {
            let (x, y) = (star.x.round_ties_even(), star.y.round_ties_even());
            x >= 0.0 && y >= 0.0 && x < width as f64 && y < height as f64
        })
        .count()
}

/// NaN read as 0, as the trainer's banks hold every plane.
fn zeroed(value: f32) -> f32 {
    if value.is_nan() { 0.0 } else { value }
}

/// The reach plane as the network reads it: its spread over `soft` times
/// the noise, through asinh.
#[derive(Clone, Copy)]
pub(crate) struct Reach<'a> {
    /// The fit's starlight about each pixel ([`reach_plane`]).
    pub(crate) spread: &'a [f32],
    /// The card's softening.
    pub(crate) soft: f64,
}

/// The planes the network reads for one channel, in the card's order, made
/// a row at a time as the tiles read them, so none is held whole.
pub(crate) struct NetworkPlanes<'a> {
    plane: &'a [f32],
    sigma: &'a [f32],
    places: &'a [f32],
    fit: Option<&'a StarlessFit>,
    /// The reach plane's spread, and the divisor it is read over.
    reach: Option<(&'a [f32], f32)>,
    reading: Reading,
    noise_plane: NoisePlane,
    order: Vec<InputPlane>,
    width: usize,
}

impl<'a> NetworkPlanes<'a> {
    /// The planes `order` names of one channel of `width` pixels a row:
    /// `plane` is NaN wherever it is not finite, `sigma` its noise map and
    /// `places` its stars' places, each read as the trainer reads them.
    /// Refused where a plane needs the fit or the reach plane and has none,
    /// or is not a star-removal model's.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        plane: &'a [f32],
        sigma: &'a [f32],
        places: &'a [f32],
        fit: Option<&'a StarlessFit>,
        reach: Option<Reach<'a>>,
        reading: &Reading,
        noise_plane: NoisePlane,
        order: &[InputPlane],
        width: usize,
    ) -> Result<Self, ModelError> {
        for &which in order {
            match which {
                InputPlane::FitStarless | InputPlane::FitModel if fit.is_none() => {
                    return Err(ModelError::InvalidOption(format!(
                        "the {which} plane needs the catalogue fit"
                    )));
                }
                InputPlane::Reach if reach.is_none() => {
                    return Err(ModelError::InvalidOption(
                        "the reach plane needs the catalogue fit".to_string(),
                    ));
                }
                // The card's check refuses these for a star-removal model.
                InputPlane::Ratio | InputPlane::NonstellarRatio | InputPlane::Points => {
                    return Err(ModelError::ModelContract(format!(
                        "a star-removal run does not make the {which} plane"
                    )));
                }
                _ => {}
            }
        }
        Ok(Self {
            plane,
            sigma,
            places,
            fit,
            // As the trainer divides a single-precision plane by a double:
            // the divisor rounded once.
            reach: reach
                .map(|reach| (reach.spread, (f64::from(reading.scale) * reach.soft) as f32)),
            reading: *reading,
            noise_plane,
            order: order.to_vec(),
            width,
        })
    }

    /// Plane `which` at pixel `index`.
    fn value(&self, which: InputPlane, index: usize) -> f32 {
        let reading = &self.reading;
        let fit = || self.fit.expect("checked when made");
        match which {
            InputPlane::Image => reading.compressed(zeroed(self.plane[index]), reading.level),
            InputPlane::FitStarless => {
                reading.compressed(zeroed(fit().starless[index]), reading.level)
            }
            InputPlane::FitModel => reading.compressed(zeroed(fit().model[index]), 0.0),
            InputPlane::Noise => {
                let ratio = zeroed(self.sigma[index]) / reading.scale;
                match self.noise_plane {
                    NoisePlane::Asinh => ratio.asinh(),
                    NoisePlane::Linear => ratio,
                }
            }
            InputPlane::StarPlaces => self.places[index],
            InputPlane::StarMarks => {
                if self.places[index] > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            InputPlane::Reach => {
                let (spread, unit) = self.reach.expect("checked when made");
                (spread[index] / unit).asinh()
            }
            InputPlane::Ratio | InputPlane::NonstellarRatio | InputPlane::Points => {
                unreachable!("refused when made")
            }
        }
    }

    /// Every plane whole, one after the other.
    #[cfg(test)]
    pub(crate) fn whole(&self) -> Vec<f32> {
        let pixels = self.plane.len();
        let columns: Vec<usize> = (0..self.width).collect();
        let mut out = vec![0.0; pixels * self.order.len()];
        for (index, line) in out.chunks_mut(self.width).enumerate() {
            let (plane, row) = (index / (pixels / self.width), index % (pixels / self.width));
            self.fill(plane, row, &columns, line);
        }
        out
    }
}

impl TilePlanes for NetworkPlanes<'_> {
    fn count(&self) -> usize {
        self.order.len()
    }

    fn fill(&self, plane: usize, row: usize, columns: &[usize], out: &mut [f32]) {
        let which = self.order[plane];
        let start = row * self.width;
        for (value, &x) in out.iter_mut().zip(columns) {
            *value = self.value(which, start + x);
        }
    }
}

/// The most the starless image may hold over the image at a pixel, in units
/// of the noise map there: a starless image keeps the image's own noise where
/// no star is, and differs from it by about the noise where a star was taken
/// out, so only light a network added reaches this far.
pub(crate) const ADDED_NOISE: f32 = 4.0;

/// One channel's layers as the network gives them, each `width` × `height`:
/// the starless image, then each layer the model gives, in the card's order,
/// in one buffer; and the stars' cores and wings, what is left. A layer the
/// model does not give is zero.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Layers {
    pixels: usize,
    released: Vec<f32>,
    order: Vec<StarlessLayer>,
    stars: Vec<f32>,
}

impl Layers {
    /// The starless image.
    pub(crate) fn starless(&self) -> &[f32] {
        &self.released[..self.pixels]
    }

    /// One of the model's layers, None where it gives none.
    pub(crate) fn layer(&self, which: StarlessLayer) -> Option<&[f32]> {
        let index = self.order.iter().position(|&each| each == which)?;
        Some(&self.released[(1 + index) * self.pixels..(2 + index) * self.pixels])
    }

    /// The stars' cores and wings.
    pub(crate) fn stars(&self) -> &[f32] {
        &self.stars
    }
}

/// The network's blended output for one channel, `outputs` planes one after
/// the other, taken back to the image's units in place: the starless image
/// released from its compressed `baseline`, each of `layers` released about
/// zero, the starless image held to the image and [`ADDED_NOISE`] times its
/// noise map `sigma` (`held_to_image`), and the stars what the image holds
/// beyond the starless image, the halos and the spikes. Every layer is NaN
/// where the image is not finite.
pub(crate) fn released_layers(
    plane: &[f32],
    sigma: &[f32],
    baseline: &[f32],
    mut output: Vec<f32>,
    layers: &[StarlessLayer],
    reading: &Reading,
) -> Layers {
    let pixels = plane.len();
    let (starless, rest) = output.split_at_mut(pixels);
    starless
        .par_iter_mut()
        .zip(baseline.par_iter())
        .for_each(|(value, &base)| {
            let base = reading.compressed(zeroed(base), reading.level);
            *value = reading.released(base + *value, reading.level);
        });
    rest.par_iter_mut()
        .for_each(|value| *value = reading.released(*value, 0.0));
    let galaxies = layers
        .iter()
        .position(|&each| each == StarlessLayer::Galaxies)
        .map(|index| &mut rest[index * pixels..(index + 1) * pixels]);
    held_to_image(plane, sigma, reading.scale, starless, galaxies);
    let found = Layers {
        pixels,
        released: output,
        order: layers.to_vec(),
        stars: Vec::new(),
    };
    let (halos, spikes) = (
        found.layer(StarlessLayer::Halos),
        found.layer(StarlessLayer::Spikes),
    );
    let stars: Vec<f32> = (0..pixels)
        .into_par_iter()
        .map(|index| {
            if !plane[index].is_finite() {
                return f32::NAN;
            }
            let (halo, spike) = (
                halos.map_or(0.0, |plane| plane[index]),
                spikes.map_or(0.0, |plane| plane[index]),
            );
            (plane[index] - found.starless()[index]) - (halo + spike)
        })
        .collect();
    let mut found = Layers { stars, ..found };
    for each in found.released.chunks_mut(pixels) {
        each.par_iter_mut()
            .zip(plane.par_iter())
            .for_each(|(out, value)| {
                if !value.is_finite() {
                    *out = f32::NAN;
                }
            });
    }
    found
}

/// Hold `starless` to `plane` and [`ADDED_NOISE`] times its noise map
/// `sigma` (`scale` where the map has no positive value), in place. What it
/// holds over that is taken off the positive part of `galaxies`, the
/// starless image's galaxies, first, and the rest off the starless image
/// alone; a pixel the image does not cover is left as it is.
pub(crate) fn held_to_image(
    plane: &[f32],
    sigma: &[f32],
    scale: f32,
    starless: &mut [f32],
    galaxies: Option<&mut [f32]>,
) {
    let over = |index: usize, value: f32| {
        let noise = match sigma[index] {
            noise if noise.is_finite() && noise > 0.0 => noise,
            _ => scale,
        };
        let most = plane[index] + ADDED_NOISE * noise;
        if plane[index].is_finite() && value > most {
            value - most
        } else {
            0.0
        }
    };
    match galaxies {
        Some(galaxies) => starless
            .par_iter_mut()
            .zip(galaxies.par_iter_mut())
            .enumerate()
            .for_each(|(index, (value, galaxy))| {
                let excess = over(index, *value);
                *value -= excess;
                *galaxy -= excess.min(galaxy.max(0.0));
            }),
        None => starless
            .par_iter_mut()
            .enumerate()
            .for_each(|(index, value)| *value -= over(index, *value)),
    }
}

/// What one channel was read by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarlessChannel {
    /// The level the whole channel was read about: its median, a pixel
    /// nothing covers read as 0.
    pub level: f32,
    /// The scale it was read in: its noise map's median, read the same way.
    pub scale: f32,
    /// How many stars were marked on the image and taken out: those the run
    /// listed, or those of the stars given with a caller's fit that fall on
    /// the image.
    pub stars: usize,
    /// How the run listed and fitted the stars; None where the caller gave
    /// the fit and its stars.
    pub fit: Option<StarlessFitReport>,
}

/// How a run listed one channel's stars and fitted them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarlessFitReport {
    /// The catalogue's stars on the image.
    pub listed: usize,
    /// Of them, those a first fit showed, taken out.
    pub shown: usize,
    /// Of them, those left in the starless image as a galaxy's own.
    pub galaxy_sources: usize,
    /// The detector's stars the catalogue lacks, taken out.
    pub detected: usize,
    /// The stars whose places the fit refined; 0 for a model that reads no
    /// fit, which is not made.
    pub refined: usize,
    /// The bright stars carried past their stamps by a wing.
    pub winged: usize,
    /// The brightest stars whose halos were measured on the image past
    /// their wings and taken out.
    pub haloed: usize,
    /// Whether the PSF field's systematic miss was taken out of the stars.
    pub psf_miss: bool,
    /// The PSF field's FWHM at the image's middle, in pixels; NaN where it
    /// has none.
    pub fwhm_px: f64,
    /// The level the image's stars clip at, None where none was found.
    pub clip_level: Option<f32>,
    /// Whether too few stars gave a field that varies, so one PSF was fitted
    /// for the whole image.
    pub global_field: bool,
}

/// What ran, for a file's provenance and a host's cache key: a host keys
/// cached results on `card_sha256`, `backend`, `precision`, the stars given,
/// the fit given (if any), and [`OUTPUT_VERSION`](crate::OUTPUT_VERSION).
#[derive(Clone, Debug, PartialEq)]
pub struct StarlessReport {
    /// The model's name.
    pub model: String,
    /// The hash of the graph that ran.
    pub sha256: String,
    /// The hash of the model's card ([`ModelBundle::card_sha256`]).
    pub card_sha256: String,
    /// The backend asked for.
    pub backend: Backend,
    /// The graph's precision.
    pub precision: Precision,
    /// A tile's side.
    pub tile: usize,
    /// The layers the model gives beside the starless image.
    pub layers: Vec<StarlessLayer>,
    /// Whether the model read the catalogue fit's planes.
    pub reads_fit: bool,
    /// What each channel was read by.
    pub channels: Vec<StarlessChannel>,
}

/// The layers of a star removal, laid out as the image given was, which add
/// back to it: `starless + stars + spikes + galaxies` is the image, to float
/// precision. A pixel that was not finite is NaN in each.
#[derive(Clone, Debug, PartialEq)]
pub struct StarlessLayers {
    /// The image without its stars: its sky, nebulae and noise, the share
    /// of the halos kept, and the share of the galaxies kept.
    pub starless: Vec<f32>,
    /// The stars' cores and wings, with their photon noise, and the share of
    /// the halos not kept.
    pub stars: Vec<f32>,
    /// The stars' diffraction spikes; zero from a model that gives none.
    pub spikes: Vec<f32>,
    /// The share of the galaxies not kept; zero from a model that gives
    /// none. A galaxy larger than the model sees is here whole, where its
    /// outline was given and the sky about it shows, or not at all.
    pub galaxies: Vec<f32>,
}

/// An image with its stars taken out: the network's layers for each channel,
/// from which [`Starless::kept`] makes the outputs at any shares without
/// running the network again.
#[derive(Clone, Debug)]
pub struct Starless {
    preview: Option<StarPreview>,
    channels: Vec<Layers>,
    width: usize,
    height: usize,
    shares: KeptShares,
    /// The galaxies' outlines, and how far the model sees.
    outlines: Vec<GalaxyEllipse>,
    reach_px: usize,
    /// Each channel's galaxies to move, worked out when first asked for.
    moved: OnceLock<Vec<Vec<f32>>>,
    /// What ran.
    pub report: StarlessReport,
}

// The view outside a preview is the original exposure in every layer.
#[derive(Clone, Debug)]
struct StarPreview {
    axes: [Range<usize>; 2],
    source: Vec<f32>,
    local_only: bool,
}

impl Starless {
    /// Each channel's galaxies' light, to move out of the starless image;
    /// empty from a model that gives none.
    fn galaxies(&self) -> &[Vec<f32>] {
        self.moved.get_or_init(|| {
            self.channels
                .iter()
                .zip(&self.report.channels)
                .enumerate()
                .map(|(channel, (layers, read))| {
                    let Some(layer) = layers.layer(StarlessLayer::Galaxies) else {
                        return Vec::new();
                    };
                    let image = Galaxies {
                        starless: layers.starless(),
                        layer,
                        width: self.width,
                        height: self.height,
                        noise: read.scale,
                        reach: self.reach_px,
                        channel,
                    };
                    moved_galaxies(&image, &self.outlines)
                })
                .collect()
        })
    }

    /// The image's width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The image's height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// The image's channels.
    pub fn channels(&self) -> usize {
        self.channels.len()
    }

    /// The shares the model's card keeps when a caller names none.
    pub fn default_shares(&self) -> KeptShares {
        self.shares
    }

    /// The outputs with `shares` of the halos and the galaxies kept in the
    /// starless image. It costs no inference. The first call to keep less
    /// than all of the galaxies works out which light is theirs; one that
    /// keeps them all does not. A preview that skipped remote tiles while
    /// keeping all galaxies cannot subsequently separate them.
    pub fn kept(&self, shares: &KeptShares) -> Result<StarlessLayers, ModelError> {
        shares.validate()?;
        if shares.galaxies < 1.0 && self.preview.as_ref().is_some_and(|p| p.local_only) {
            return Err(ModelError::InvalidOption(
                "rerun the preview to separate galaxies".into(),
            ));
        }
        let (halos_kept, galaxies_moved) =
            (shares.halos, (1.0 - f64::from(shares.galaxies)) as f32);
        let halos_left = (1.0 - f64::from(shares.halos)) as f32;
        let count = self.channels.len();
        let samples = self.width * self.height * count;
        let mut out = StarlessLayers {
            starless: vec![0.0; samples],
            stars: vec![0.0; samples],
            spikes: vec![0.0; samples],
            galaxies: vec![0.0; samples],
        };
        let width = self.width;
        for (channel, layers) in self.channels.iter().enumerate() {
            let (starless, stars) = (layers.starless(), layers.stars());
            let halos = layers.layer(StarlessLayer::Halos);
            let spikes = layers.layer(StarlessLayer::Spikes);
            let galaxies = layers.layer(StarlessLayer::Galaxies).map(|layer| {
                if galaxies_moved > 0.0 {
                    self.galaxies().get(channel).map_or(layer, Vec::as_slice)
                } else {
                    layer
                }
            });
            // A layer the model does not give is zero, and NaN where the
            // image is.
            let value = |plane: Option<&[f32]>, index: usize| {
                plane.map_or(
                    if starless[index].is_nan() {
                        f32::NAN
                    } else {
                        0.0
                    },
                    |plane| plane[index],
                )
            };
            out.starless
                .par_chunks_mut(width * count)
                .zip(out.stars.par_chunks_mut(width * count))
                .zip(out.spikes.par_chunks_mut(width * count))
                .zip(out.galaxies.par_chunks_mut(width * count))
                .enumerate()
                .for_each(
                    |(row, (((starless_out, stars_out), spikes_out), galaxies_out))| {
                        for x in 0..width {
                            let (index, at) = (row * width + x, x * count + channel);
                            if let Some(preview) = &self.preview
                                && !(preview.axes[0].contains(&x) && preview.axes[1].contains(&row))
                            {
                                let original = preview.source[index * count + channel];
                                starless_out[at] = original;
                                stars_out[at] = original;
                                spikes_out[at] = original;
                                galaxies_out[at] = original;
                                continue;
                            }
                            let (halo, galaxy) = (value(halos, index), value(galaxies, index));
                            starless_out[at] =
                                (starless[index] + halos_kept * halo) - galaxies_moved * galaxy;
                            stars_out[at] = stars[index] + halos_left * halo;
                            spikes_out[at] = value(spikes, index);
                            galaxies_out[at] = galaxies_moved * galaxy;
                        }
                    },
                );
        }
        Ok(out)
    }
}

/// A star-removal model, open on a backend.
pub struct StarlessModel {
    card: ModelCard,
    starless: StarlessCard,
    card_sha256: String,
    sha256: String,
    backend: Backend,
    precision: Precision,
    tiling: Tiling,
    graph: Sessions<OrtGraph>,
}

impl StarlessModel {
    /// Open `bundle` on `backend`, once the graph that backend runs matches
    /// its card. The first open on Core ML or TensorRT compiles the graph,
    /// which can take minutes.
    pub fn open(
        bundle: &ModelBundle,
        backend: Backend,
        options: &BackendOptions,
    ) -> Result<Self, ModelError> {
        let card = bundle.card().clone();
        let Some(starless) = card
            .starless
            .clone()
            .filter(|_| card.task == Task::Starless)
        else {
            return Err(ModelError::ModelContract(format!(
                "{} is a {} model, not a starless model",
                card.name, card.task
            )));
        };
        let runtime = runtime(options)?;
        if let Some(status) = Backend::available(options)
            .into_iter()
            .find(|s| s.backend == backend)
            && let Some(reason) = status.unavailable
        {
            return Err(ModelError::BackendUnavailable { backend, reason });
        }
        let precision = options.precision.unwrap_or(backend.default_precision());
        if backend.needs_f16() && precision != Precision::F16 {
            return Err(ModelError::ModelContract(
                "the Neural Engine runs only an f16 graph: an f32 one would run on the CPU \
                 without saying so"
                    .to_string(),
            ));
        }
        let graph = bundle.graph(precision).ok_or_else(|| {
            ModelError::ModelContract(format!("{} has no {precision} graph", card.name))
        })?;
        bundle.verify_graph(graph)?;

        let tiling = card.tiling.tiling(options.tile.or(backend.default_tile()));
        tiling.tiles(tiling.tile, tiling.tile)?;
        let tile = tiling.tile;
        let dimensions: Vec<(&str, usize)> = card
            .dimensions
            .iter()
            .map(|dimension| (dimension.as_str(), tile))
            .collect();
        let input = TensorShape {
            name: card.inputs[0].tensor.clone(),
            planes: card.inputs[0].planes.len(),
            height: tile,
            width: tile,
        };
        let output = TensorShape {
            name: card.output.clone(),
            planes: starless.outputs(),
            height: tile,
            width: tile,
        };
        let mut opened = Vec::new();
        for (engine, own) in backend.engines(precision) {
            let graph = engine_graph(bundle, graph, precision, own)?;
            let cache = compile_cache(
                options,
                &graph.sha256,
                tile,
                own,
                engine,
                &runtime.info.version,
            );
            if let Some(cache) = &cache {
                std::fs::create_dir_all(cache).map_err(ModelError::io(cache))?;
            }
            opened.push(OrtGraph::open(
                runtime,
                &bundle.path_of(graph),
                &card.name,
                engine,
                &dimensions,
                std::slice::from_ref(&input),
                &output,
                cache.as_deref(),
                options.device_id,
            )?);
        }
        let (planes, outputs) = (input.planes, output.planes);
        let opened = Sessions::of(opened, &|graph: &mut OrtGraph| {
            let mut residual = vec![0.0; outputs * tile * tile];
            graph.run(&[&vec![0.0; planes * tile * tile]], &mut residual)
        })?;
        Ok(Self {
            sha256: graph.sha256.clone(),
            card_sha256: bundle.card_sha256().to_string(),
            card,
            starless,
            backend,
            precision,
            tiling,
            graph: opened,
        })
    }

    /// The backend this model runs on.
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// The tiling this model runs with.
    pub fn tiling(&self) -> Tiling {
        self.tiling
    }

    /// Take the stars out of `image`, whose catalogue `stars` are listed at
    /// their places in its pixels (with any magnitude scale: only
    /// differences count), or none. The run measures the image's PSF field,
    /// takes out the catalogue stars a first fit shows (less
    /// `options.galaxies`' own sources) and the detector's stars the
    /// catalogue lacks, and, for a model that reads it, fits them to make
    /// the catalogue fit; with no catalogue star on the image, the
    /// detector's stars alone. `stars` is the catalogue's whole list, not
    /// stars already chosen: the first fit chooses again, and with fewer
    /// faint stars beside them it drops more. Each channel of a colour image
    /// runs alone, with a level, scale, noise map, stars and fit of its own.
    /// A caller's `options.fit` takes the place of the run's, with `stars` as
    /// the stars it took out. A comet stack's `options.track` marks every
    /// one of `stars` along it and fits nothing.
    ///
    /// An image whose PSF cannot be measured, with too few stars, is refused
    /// with [`ModelError::PsfField`].
    pub fn remove_stars(
        &mut self,
        image: ImageView<'_>,
        stars: &[CatalogueStar],
        options: &StarlessOptions<'_>,
    ) -> Result<Starless, ModelError> {
        let grid = Grid::new(image.width, image.height, &self.tiling)?;
        self.remove_stars_in(image, stars, options, &grid)
    }

    #[cfg(feature = "files")]
    pub(crate) fn preview_stars(
        &mut self,
        image: seiza_stacking::LinearImage,
        stars: &[CatalogueStar],
        options: &StarlessOptions<'_>,
        axes: [Range<usize>; 2],
        galaxies_kept: Option<f32>,
    ) -> Result<Starless, ModelError> {
        let shares = KeptShares {
            galaxies: galaxies_kept.unwrap_or(self.starless.kept.galaxies),
            ..self.starless.kept
        };
        shares.validate()?;
        let view = ImageView::new(&image.data, image.width, image.height, image.channels)?;
        let mut grid = Grid::new(image.width, image.height, &self.tiling)?;
        let total = grid.count();
        // Galaxy separation groups connected light and estimates the surrounding
        // sky across the field. Distant tiles can affect the selected pixels.
        let separates = self.starless.layers.contains(&StarlessLayer::Galaxies);
        if !separates || shares.galaxies == 1.0 {
            grid.restrict(axes.clone());
        }
        let mut result = self.remove_stars_in(view, stars, options, &grid)?;
        result.preview = Some(StarPreview {
            axes,
            source: image.data,
            local_only: separates && grid.count() < total,
        });
        Ok(result)
    }

    fn remove_stars_in(
        &mut self,
        image: ImageView<'_>,
        stars: &[CatalogueStar],
        options: &StarlessOptions<'_>,
        grid: &Grid,
    ) -> Result<Starless, ModelError> {
        let reads_fit = self.card.planes().contains(&InputPlane::FitStarless);
        let pixels = image.width * image.height;
        if let Some(fit) = options.fit {
            if fit.len() != image.channels {
                return Err(ModelError::InvalidImage(format!(
                    "{} fits were given for {} channels",
                    fit.len(),
                    image.channels
                )));
            }
            fit.iter().try_for_each(|fit| fit.check(pixels))?;
        }
        let mut channels = Vec::with_capacity(image.channels);
        let mut read = Vec::with_capacity(image.channels);
        for channel in 0..image.channels {
            let plane = image.plane(channel);
            let report = |tile: usize, tiles: usize| {
                if let Some(progress) = options.progress {
                    progress(Progress {
                        channel,
                        channels: image.channels,
                        tile,
                        tiles,
                    });
                }
            };
            let (card, starless) = (&self.card, &self.starless);
            let (layers, channel_read) =
                self.graph
                    .runs(&|graph, planes, _, out| graph.run(&[planes], out), |runs| {
                        starless_plane(
                            runs,
                            &plane,
                            image.width,
                            image.height,
                            card,
                            starless,
                            grid,
                            stars,
                            options.galaxies,
                            options.fit.map(|fit| &fit[channel]),
                            options.track.as_ref(),
                            &|| options.cancel.is_some_and(|cancel| cancel()),
                            &report,
                        )
                    })?;
            channels.push(layers);
            read.push(channel_read);
        }
        Ok(Starless {
            preview: None,
            channels,
            width: image.width,
            height: image.height,
            shares: self.starless.kept,
            outlines: options.galaxies.to_vec(),
            reach_px: self.starless.reach_px,
            moved: OnceLock::new(),
            report: StarlessReport {
                model: self.card.name.clone(),
                sha256: self.sha256.clone(),
                card_sha256: self.card_sha256.clone(),
                backend: self.backend,
                precision: self.precision,
                tile: self.tiling.tile,
                layers: self.starless.layers.clone(),
                reads_fit,
                channels: read,
            },
        })
    }
}

/// One channel's stars taken out: its noise map and reading, the network's
/// planes, the tiles run by `run` and blended, and the layers taken back to
/// the image's units.
#[allow(clippy::too_many_arguments)]
pub(crate) fn starless_plane(
    runs: Runs<'_, '_>,
    plane: &[f32],
    width: usize,
    height: usize,
    card: &ModelCard,
    starless: &StarlessCard,
    grid: &Grid,
    stars: &[CatalogueStar],
    galaxies: &[GalaxyEllipse],
    fit: Option<&StarlessFit>,
    track: Option<&StarTrack>,
    stop: &dyn Fn() -> bool,
    report: &dyn Fn(usize, usize),
) -> Result<(Layers, StarlessChannel), ModelError> {
    // A pixel that is not finite is one nothing covers.
    let plane: Vec<f32> = plane
        .par_iter()
        .map(|&value| if value.is_finite() { value } else { f32::NAN })
        .collect();
    let reading_card = &card.reading;
    let sigma = noise_input(image_map(&plane, width, height, reading_card), reading_card);
    let reading = Reading::of(&plane, &sigma, starless.asinh)
        .ok_or_else(|| ModelError::InvalidImage("the image holds no finite pixel".to_string()))?;
    let planes = card.planes();
    let ChannelStars {
        places,
        fit: made,
        report: fit_report,
        stars: marked,
    } = match (fit, track) {
        (_, Some(track)) => {
            let (places, crossing) = track_places(stars, track, width, height);
            // Nothing fitted, as the trainer's comet stack windows hold it.
            let reads_fit = planes.iter().any(|plane| {
                matches!(
                    plane,
                    InputPlane::FitStarless | InputPlane::FitModel | InputPlane::Reach
                )
            });
            ChannelStars {
                places,
                fit: (fit.is_none() && reads_fit).then(|| StarlessFit {
                    starless: plane.clone(),
                    model: vec![0.0; plane.len()],
                }),
                report: None,
                stars: crossing,
            }
        }
        (Some(_), None) => ChannelStars {
            places: star_places(stars, width, height),
            fit: None,
            report: None,
            stars: stars_on(stars, width, height),
        },
        (None, None) => channel_stars(
            &plane, width, height, &sigma, stars, galaxies, starless, &planes,
        )?,
    };
    let fit = fit.or(made.as_ref());
    let reach = match (&starless.reach, fit) {
        (Some(reading), Some(fit)) if planes.contains(&InputPlane::Reach) => Some((
            reach_plane(&fit.model, width, height, reading),
            reading.soft,
        )),
        _ => None,
    };
    let blended = {
        let input = NetworkPlanes::new(
            &plane,
            &sigma,
            &places,
            fit,
            reach.as_ref().map(|(spread, soft)| Reach {
                spread,
                soft: *soft,
            }),
            &reading,
            reading_card.noise_plane,
            &planes,
            width,
        )?;
        infer_grid(
            runs,
            &input,
            starless.outputs(),
            grid,
            1.0,
            stop,
            &mut |done, tiles| report(done, tiles),
        )?
    };
    drop((places, reach));
    let baseline: &[f32] = match (starless.baseline, fit) {
        (InputPlane::FitStarless, Some(fit)) => &fit.starless,
        _ => &plane,
    };
    let layers = released_layers(
        &plane,
        &sigma,
        baseline,
        blended,
        &starless.layers,
        &reading,
    );
    Ok((
        layers,
        StarlessChannel {
            level: reading.level,
            scale: reading.scale,
            stars: marked,
            fit: fit_report,
        },
    ))
}

/// What a run makes of one channel's stars: the places plane, the fit when
/// the model reads it, and how they were listed and fitted.
struct ChannelStars {
    places: Vec<f32>,
    fit: Option<StarlessFit>,
    report: Option<StarlessFitReport>,
    stars: usize,
}

/// One channel's stars listed from the catalogue's `stars` and the detector,
/// marked, and fitted where the model reads the fit.
#[allow(clippy::too_many_arguments)]
fn channel_stars(
    plane: &[f32],
    width: usize,
    height: usize,
    sigma: &[f32],
    stars: &[CatalogueStar],
    galaxies: &[GalaxyEllipse],
    starless: &StarlessCard,
    planes: &[InputPlane],
) -> Result<ChannelStars, ModelError> {
    let measured = Measured::of(plane, width, height, &starless.fit)?;
    let shown = shown_stars(
        plane,
        width,
        height,
        stars,
        galaxies,
        sigma,
        &measured,
        &starless.fit,
    )?;
    let (fit, summary) = if planes.contains(&InputPlane::FitStarless) {
        let (sky, model, summary) = fitted_sky(
            plane,
            width,
            height,
            &shown,
            galaxies,
            sigma,
            &measured,
            &starless.fit,
        )?;
        (
            Some(StarlessFit {
                starless: sky,
                model,
            }),
            summary,
        )
    } else {
        (None, Default::default())
    };
    Ok(ChannelStars {
        places: star_places(&shown.stars, width, height),
        fit,
        stars: shown.stars.len(),
        report: Some(StarlessFitReport {
            listed: shown.listed,
            shown: shown.shown,
            galaxy_sources: shown.galaxy_sources,
            detected: shown.detected,
            refined: summary.refined,
            winged: summary.winged,
            haloed: summary.haloed,
            psf_miss: summary.psf_miss,
            fwhm_px: measured.fwhm,
            clip_level: measured.clip,
            global_field: measured.field.is_global(),
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::{GraphInput, NoiseInput, SkyInput, TilingCard};

    const LAYERS: [StarlessLayer; 3] = [
        StarlessLayer::Halos,
        StarlessLayer::Spikes,
        StarlessLayer::Galaxies,
    ];

    fn star(x: f64, y: f64, magnitude: f64) -> CatalogueStar {
        CatalogueStar { x, y, magnitude }
    }

    /// A card for a small tiling, reading `planes` on `baseline`.
    fn card(planes: &[InputPlane], baseline: InputPlane, layers: &[StarlessLayer]) -> ModelCard {
        ModelCard {
            format: 1,
            name: "starless-test".to_string(),
            task: Task::Starless,
            graphs: vec![],
            inputs: vec![GraphInput {
                tensor: "planes".to_string(),
                planes: planes.to_vec(),
            }],
            output: "output".to_string(),
            dimensions: vec!["height".to_string(), "width".to_string()],
            reading: crate::bundle::Reading {
                noise_map: NoiseInput::Image,
                noise_plane: NoisePlane::Asinh,
                sky: SkyInput::Global,
                sky_block: 32,
                flat_block: 256,
                image_map_scale: 1.13,
                noise_correlation: Some(1.24),
                holes: None,
            },
            tiling: TilingCard {
                tile: 64,
                margin: 8,
                ramp: 20,
                multiple: 16,
            },
            parity: vec![],
            sharpen: None,
            starless: Some(StarlessCard {
                baseline,
                layers: layers.to_vec(),
                asinh: 5.0,
                reach_px: 8,
                kept: KeptShares {
                    halos: 0.0,
                    galaxies: 1.0,
                },
                fit: crate::bundle::tests::starless_fit(),
                reach: None,
            }),
        }
    }

    /// A fit of `plane` that took out nothing, for a test that gives its
    /// stars as they are.
    fn nothing_fitted(plane: &[f32]) -> StarlessFit {
        StarlessFit {
            starless: plane.to_vec(),
            model: vec![0.0; plane.len()],
        }
    }

    const IMAGE_WAY: [InputPlane; 4] = [
        InputPlane::Image,
        InputPlane::Noise,
        InputPlane::StarPlaces,
        InputPlane::StarMarks,
    ];
    const FIT_WAY: [InputPlane; 5] = [
        InputPlane::Image,
        InputPlane::FitStarless,
        InputPlane::FitModel,
        InputPlane::Noise,
        InputPlane::StarPlaces,
    ];

    /// A noisy sky on a gradient, with a bright patch and a hole of NaN.
    fn sky(width: usize, height: usize) -> Vec<f32> {
        let mut state = 0x2545_f491_u32;
        (0..width * height)
            .map(|index| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let (x, y) = (index % width, index / width);
                let noise = (state as f32 / u32::MAX as f32 - 0.5) * 0.02;
                let patch = if (40..60).contains(&x) && (30..50).contains(&y) {
                    0.4
                } else {
                    0.0
                };
                if x < 3 && y < 3 {
                    f32::NAN
                } else {
                    0.1 + 0.0004 * x as f32 + patch + noise
                }
            })
            .collect()
    }

    fn tiling(card: &ModelCard) -> Tiling {
        card.tiling.tiling(None)
    }

    #[allow(clippy::type_complexity)]
    fn run_with(
        card: &ModelCard,
        plane: &[f32],
        width: usize,
        height: usize,
        stars: &[CatalogueStar],
        fit: Option<&StarlessFit>,
        network: &mut dyn FnMut(&[f32], &mut [f32]),
    ) -> Result<(Layers, StarlessChannel), ModelError> {
        starless_plane(
            Runs::One(&mut |planes, _, out| {
                network(planes, out);
                Ok(())
            }),
            plane,
            width,
            height,
            card,
            card.starless.as_ref().unwrap(),
            &Grid::new(width, height, &tiling(card)).unwrap(),
            stars,
            &[],
            fit,
            None,
            &|| false,
            &|_, _| {},
        )
    }

    #[test]
    fn compression_reads_in_units_of_the_noise_and_is_taken_back() {
        let reading = Reading::new(0.25, 0.01, 5.0);
        let one = 0.25 + 0.01 * 5.0 * 1.0_f32.sinh();
        assert!((reading.compressed(one, 0.25) - 1.0).abs() < 1e-6);
        for value in [-3.0_f32, 0.0, 0.25, 0.3, 10.0, 6.0e4] {
            let back = reading.released(reading.compressed(value, 0.25), 0.25);
            assert!(
                (back - value).abs() <= 1e-5 * value.abs().max(1.0),
                "{value}: {back}"
            );
        }
        // About zero, a plane without sky.
        assert_eq!(reading.compressed(0.0, 0.0), 0.0);
        assert_eq!(reading.released(0.0, 0.0), 0.0);
    }

    #[test]
    fn a_reading_is_the_medians_with_nan_as_zero_and_a_zero_noise_reads_in_units_of_one() {
        // As the trainer's windows hold a pixel nothing covers: as 0.
        let plane = [f32::NAN, 1.0, 2.0, 3.0, 10.0];
        let sigma = [f32::NAN, 0.5, 0.5, 0.25, 1.0];
        let reading = Reading::of(&plane, &sigma, 5.0).unwrap();
        assert_eq!((reading.level, reading.scale), (2.0, 0.5));
        let flat = Reading::of(&[1.0, 2.0, 3.0], &[0.0, 0.0, 0.0], 5.0).unwrap();
        assert_eq!(flat.scale, 1.0);
        assert!(Reading::of(&[f32::NAN], &[1.0], 5.0).is_none());
    }

    #[test]
    fn stars_are_marked_by_their_light_s_share_of_the_brightest() {
        let stars = [
            star(1.0, 1.0, 10.0),
            star(3.4, 2.6, 12.5),
            // Half rounds to even, as the trainer's places do.
            star(2.5, 0.5, 15.0),
            // On the same pixel as a brighter one: the brighter's mark stays.
            star(1.2, 0.9, 11.0),
            // Off the image, yet the brightest of all.
            star(-5.0, 2.0, 5.0),
            star(f64::NAN, 1.0, 1.0),
        ];
        let plane = star_places(&stars, 5, 4);
        let share = |magnitude: f64| 10.0_f64.powf(-0.4 * (magnitude - 5.0)) as f32;
        assert_eq!(plane[5 + 1], share(10.0));
        assert_eq!(plane[3 * 5 + 3], share(12.5));
        assert_eq!(plane[2], share(15.0));
        assert_eq!(plane.iter().filter(|&&value| value > 0.0).count(), 3);
        assert_eq!(stars_on(&stars, 5, 4), 4);
        assert!(star_places(&[], 3, 3).iter().all(|&value| value == 0.0));
    }

    #[test]
    fn the_starless_image_is_held_to_the_image_and_its_noise_off_its_galaxies_first() {
        let plane = [1.0, 1.0, f32::NAN, 1.0, 1.0];
        // The noise map, read as the median `scale` where it has no positive
        // value.
        let sigma = [0.1, 0.1, 0.1, f32::NAN, 0.1];
        let mut starless = [1.2, 2.0, 5.0, 2.0, 1.6];
        let mut galaxies = [0.0, 0.5, 1.0, 2.0, -0.3];
        held_to_image(&plane, &sigma, 0.2, &mut starless, Some(&mut galaxies));
        // Within four times the noise, and where the image is not finite,
        // nothing moves; over it, the excess leaves the galaxies' positive
        // part first.
        let close = |found: &[f32], expected: &[f32]| {
            for (index, (&found, &expected)) in found.iter().zip(expected).enumerate() {
                assert!(
                    (found - expected).abs() < 1e-6,
                    "{index}: {found} against {expected}"
                );
            }
        };
        close(&starless, &[1.2, 1.4, 5.0, 1.8, 1.4]);
        close(&galaxies, &[0.0, 0.0, 1.0, 1.8, -0.3]);
        let mut alone = [1.2, 2.0, 5.0, 2.0, 1.6];
        held_to_image(&plane, &sigma, 0.2, &mut alone, None);
        close(&alone, &[1.2, 1.4, 5.0, 1.8, 1.4]);
    }

    #[test]
    fn a_network_that_changes_nothing_leaves_the_image_starless_and_no_stars() {
        let (width, height) = (150, 90);
        let plane = sky(width, height);
        let card = card(&IMAGE_WAY, InputPlane::Image, &LAYERS);
        let fit = nothing_fitted(&plane);
        let (layers, read) = run_with(
            &card,
            &plane,
            width,
            height,
            &[],
            Some(&fit),
            &mut |_, out| out.fill(0.0),
        )
        .unwrap();
        let halos = layers.layer(StarlessLayer::Halos).unwrap();
        for (index, &value) in plane.iter().enumerate() {
            if value.is_nan() {
                assert!(layers.starless()[index].is_nan() && layers.stars()[index].is_nan());
                continue;
            }
            assert!((layers.starless()[index] - value).abs() < 1e-5, "{index}");
            assert!(layers.stars()[index].abs() < 1e-5, "{index}");
            assert_eq!(halos[index], 0.0);
        }
        assert!(read.level > 0.1 && read.scale > 0.0);
        assert_eq!(read.fit, None, "a fit given is not reported as made");
    }

    #[test]
    fn a_run_on_an_image_with_too_few_stars_for_a_psf_is_refused() {
        let (width, height) = (100, 70);
        let plane = sky(width, height);
        let card = card(&FIT_WAY, InputPlane::FitStarless, &LAYERS[..2]);
        let missing = run_with(&card, &plane, width, height, &[], None, &mut |_, out| {
            out.fill(0.0)
        });
        assert!(
            matches!(missing, Err(ModelError::PsfField(_))),
            "{:?}",
            missing.err()
        );
    }

    #[test]
    fn a_comet_stack_s_stars_are_marked_along_their_tracks_as_the_trainer_marks_them() {
        let stars = [
            star(2.0, 3.0, 10.0),
            star(8.3, 1.6, 12.0),
            // Off the image, its track reaching onto it.
            star(13.0, 5.0, 11.0),
            star(5.5, 7.5, 14.0),
            // Off the image and its track too, yet the brightest of all.
            star(-6.0, 4.0, 9.5),
        ];
        let track = StarTrack {
            ends: [(-1.25, -0.5), (2.0, 1.25)],
        };
        let (plane, crossing) = track_places(&stars, &track, 12, 9);
        // The trainer's `segments_plane` of these stars and ends: row,
        // column, and the magnitude of the star whose share marks it (the
        // trainer's marks are these shares, as single precision).
        let expected: [(usize, usize, f64); 17] = [
            (0, 6, 12.0),
            (1, 7, 12.0),
            (1, 8, 12.0),
            (2, 0, 10.0),
            (2, 1, 10.0),
            (2, 9, 12.0),
            (2, 10, 12.0),
            (3, 2, 10.0),
            (3, 3, 10.0),
            (4, 3, 10.0),
            (4, 11, 11.0),
            (6, 4, 14.0),
            (7, 4, 14.0),
            (7, 5, 14.0),
            (7, 6, 14.0),
            (8, 6, 14.0),
            (8, 7, 14.0),
        ];
        let mut want = vec![0.0_f32; 12 * 9];
        for (row, column, magnitude) in expected {
            want[row * 12 + column] = 10.0_f64.powf(-0.4 * (magnitude - 9.5)) as f32;
        }
        assert_eq!(plane, want);
        assert_eq!(crossing, 4);
        assert_eq!(
            StarTrack::of_comet((10.0, 20.0), [(8.75, 19.5), (12.0, 21.25)]),
            track
        );
        assert_eq!(track.reach(), 2.0);
    }

    #[test]
    fn a_comet_stack_is_run_with_nothing_fitted_and_its_stars_trailed() {
        // No PSF can be measured on this sky, yet a comet stack's run needs
        // none: the network reads the image as the fit's starless estimate,
        // an empty model, and the tracks' marks.
        let (width, height) = (100, 70);
        let plane = sky(width, height);
        let card = card(&FIT_WAY, InputPlane::FitStarless, &LAYERS[..2]);
        let stars = [star(30.0, 30.0, 8.0), star(60.0, 40.0, 10.0)];
        let track = StarTrack {
            ends: [(0.0, 0.0), (12.0, 0.0)],
        };
        let side = 64 * 64;
        let mut seen = Vec::new();
        let (layers, read) = starless_plane(
            Runs::One(&mut |planes, _, out| {
                seen.push(planes.to_vec());
                out.fill(0.0);
                Ok(())
            }),
            &plane,
            width,
            height,
            &card,
            card.starless.as_ref().unwrap(),
            &Grid::new(width, height, &tiling(&card)).unwrap(),
            &stars,
            &[],
            None,
            Some(&track),
            &|| false,
            &|_, _| {},
        )
        .unwrap();
        assert_eq!(read.fit, None);
        assert_eq!(read.stars, 2);
        // The first tile, at the top left: the fit's planes as the image's,
        // its model zero, and each star marked from its place back along x.
        let first = &seen[0];
        for index in 0..side {
            assert_eq!(first[side + index], first[index], "{index}");
            assert_eq!(first[2 * side + index], 0.0, "{index}");
        }
        let places = &first[4 * side..5 * side];
        assert_eq!(places[30 * 64 + 30], 1.0);
        assert_eq!(places[30 * 64 + 18], 1.0);
        assert_eq!(places[30 * 64 + 17], 0.0);
        assert_eq!(places[30 * 64 + 31], 0.0);
        for index in (0..width * height).filter(|&index| plane[index].is_finite()) {
            assert!((layers.starless()[index] - plane[index]).abs() < 1e-5);
        }
    }

    #[test]
    fn a_fit_first_model_starts_from_the_fit_given() {
        let (width, height) = (100, 70);
        let plane = sky(width, height);
        let card = card(&FIT_WAY, InputPlane::FitStarless, &LAYERS[..2]);
        let fit = StarlessFit {
            starless: plane.iter().map(|value| value - 0.05).collect(),
            model: vec![0.05; width * height],
        };
        let (layers, _) = run_with(
            &card,
            &plane,
            width,
            height,
            &[],
            Some(&fit),
            &mut |_, out| out.fill(0.0),
        )
        .unwrap();
        for index in (0..width * height).filter(|&index| plane[index].is_finite()) {
            assert!((layers.starless()[index] - fit.starless[index]).abs() < 1e-5);
            assert!((layers.stars()[index] - 0.05).abs() < 1e-5);
        }
    }

    #[test]
    fn every_tile_reads_the_whole_image_about_one_level() {
        // The halos layer gives back the image plane as the network read it:
        // released about zero, it is the image less one level everywhere,
        // however the tiles fall.
        let (width, height) = (170, 120);
        let plane = sky(width, height);
        let card = card(&IMAGE_WAY, InputPlane::Image, &LAYERS[..2]);
        let side = 64 * 64;
        let fit = nothing_fitted(&plane);
        let (layers, read) = run_with(
            &card,
            &plane,
            width,
            height,
            &[],
            Some(&fit),
            &mut |planes, out| {
                out.fill(0.0);
                out[side..2 * side].copy_from_slice(&planes[..side]);
            },
        )
        .unwrap();
        let halos = layers.layer(StarlessLayer::Halos).unwrap();
        for index in (0..width * height).filter(|&index| plane[index].is_finite()) {
            let expected = plane[index] - read.level;
            assert!(
                (halos[index] - expected).abs() < 1e-5,
                "{index}: {} against {expected}",
                halos[index]
            );
        }
    }

    #[test]
    fn the_planes_are_read_as_the_trainer_reads_them() {
        let plane = [0.5_f32, f32::NAN, 1.5, 0.5];
        let sigma = [0.1_f32, f32::NAN, 0.2, 0.1];
        let places = [1.0_f32, 0.0, 0.25, 0.0];
        let fit = StarlessFit {
            starless: vec![0.4, f32::NAN, 0.6, 0.5],
            model: vec![0.1, 0.0, 0.9, 0.0],
        };
        let reading = Reading::new(0.5, 0.1, 5.0);
        let planes = [
            InputPlane::Image,
            InputPlane::FitStarless,
            InputPlane::FitModel,
            InputPlane::Noise,
            InputPlane::StarPlaces,
            InputPlane::StarMarks,
        ];
        let spread = [0.0_f32, 0.0, 300.0, 2.0];
        let planes = [&planes[..], &[InputPlane::Reach]].concat();
        // Two rows of two.
        let read = NetworkPlanes::new(
            &plane,
            &sigma,
            &places,
            Some(&fit),
            Some(Reach {
                spread: &spread,
                soft: 1000.0,
            }),
            &reading,
            NoisePlane::Asinh,
            &planes,
            2,
        )
        .unwrap()
        .whole();
        assert_eq!(read[6 * 4 + 2], (300.0_f32 / 100.0).asinh());
        let at = |plane: usize, pixel: usize| read[plane * 4 + pixel];
        let unit = (0.1_f64 * 5.0) as f32;
        assert_eq!(at(0, 2), ((1.5_f32 - 0.5) / unit).asinh());
        assert_eq!(at(0, 1), ((0.0_f32 - 0.5) / unit).asinh(), "NaN reads as 0");
        assert_eq!(at(1, 0), ((0.4_f32 - 0.5) / unit).asinh());
        assert_eq!(at(2, 2), (0.9_f32 / unit).asinh(), "the model about zero");
        assert_eq!(at(3, 2), (0.2_f32 / 0.1).asinh());
        assert_eq!(at(3, 1), 0.0);
        assert_eq!(at(4, 2), 0.25);
        assert_eq!(
            [at(5, 0), at(5, 1), at(5, 2), at(5, 3)],
            [1.0, 0.0, 1.0, 0.0]
        );
        let linear = NetworkPlanes::new(
            &plane,
            &sigma,
            &places,
            None,
            None,
            &reading,
            NoisePlane::Linear,
            &[InputPlane::Noise],
            2,
        )
        .unwrap()
        .whole();
        assert_eq!(linear[2], 0.2_f32 / 0.1);
        assert!(
            NetworkPlanes::new(
                &plane,
                &sigma,
                &places,
                None,
                None,
                &reading,
                NoisePlane::Linear,
                &[InputPlane::FitModel],
                2,
            )
            .is_err(),
            "the fit's model with no fit"
        );
    }

    fn starless_of(
        layers: Layers,
        read: StarlessChannel,
        outlines: &[GalaxyEllipse],
        width: usize,
        height: usize,
    ) -> Starless {
        Starless {
            preview: None,
            channels: vec![layers],
            width,
            height,
            shares: KeptShares {
                halos: 0.0,
                galaxies: 1.0,
            },
            outlines: outlines.to_vec(),
            reach_px: 16,
            moved: OnceLock::new(),
            report: StarlessReport {
                model: "starless-test".to_string(),
                sha256: String::new(),
                card_sha256: String::new(),
                backend: Backend::Cpu,
                precision: Precision::F32,
                tile: 64,
                layers: LAYERS.to_vec(),
                reads_fit: false,
                channels: vec![read],
            },
        }
    }

    #[test]
    fn the_outputs_add_back_to_the_image_at_every_share() {
        let (width, height) = (130, 80);
        let plane = sky(width, height);
        let card = card(&IMAGE_WAY, InputPlane::Image, &LAYERS);
        let side = 64 * 64;
        let fit = nothing_fitted(&plane);
        let (layers, read) = run_with(
            &card,
            &plane,
            width,
            height,
            &[],
            Some(&fit),
            &mut |planes, out| {
                for (index, value) in out.iter_mut().enumerate() {
                    let image = planes[index % side];
                    *value = match index / side {
                        0 => -0.3 * image,
                        1 => 0.2 * image,
                        2 => -0.05 * image,
                        _ => 0.1 * image,
                    };
                }
            },
        )
        .unwrap();
        // A galaxy larger than the model sees, over the bright patch, with
        // too little sky about it here to be moved.
        let outline = GalaxyEllipse {
            x: 50.0,
            y: 40.0,
            semi_major: 20.0,
            semi_minor: 15.0,
            angle_deg: 0.0,
        };
        let bare = starless_of(layers.clone(), read, &[], width, height);
        let result = starless_of(layers, read, &[outline], width, height);
        for shares in [
            result.default_shares(),
            KeptShares {
                halos: 1.0,
                galaxies: 0.0,
            },
            KeptShares {
                halos: 0.4,
                galaxies: 0.7,
            },
        ] {
            let out = result.kept(&shares).unwrap();
            for (index, &value) in plane.iter().enumerate() {
                let sum = out.starless[index]
                    + out.stars[index]
                    + out.spikes[index]
                    + out.galaxies[index];
                if value.is_nan() {
                    assert!(sum.is_nan());
                } else {
                    assert!(
                        (sum - value).abs() < 1e-5,
                        "{shares:?} {index}: {sum} {value}"
                    );
                }
            }
        }
        // Galaxies are moved only when asked: with all of them kept, the
        // outlines change nothing and no work is done for them.
        let kept = |starless: &Starless| starless.kept(&starless.default_shares()).unwrap();
        let fresh = starless_of(result.channels[0].clone(), read, &[outline], width, height);
        let (with, without) = (kept(&fresh), kept(&bare));
        for (with, without) in [
            (&with.starless, &without.starless),
            (&with.stars, &without.stars),
            (&with.spikes, &without.spikes),
            (&with.galaxies, &without.galaxies),
        ] {
            assert!(
                with.iter()
                    .zip(without)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        assert!(fresh.moved.get().is_none());
        // Asked, the outline's galaxy stays whole, where the network alone
        // would take part of it.
        let shares = KeptShares {
            halos: 0.0,
            galaxies: 0.0,
        };
        let (whole, network) = (result.kept(&shares).unwrap(), bare.kept(&shares).unwrap());
        let middle = 40 * width + 50;
        assert_eq!(whole.galaxies[middle], 0.0);
        assert!(network.galaxies[middle] > 0.0);
        // The shares move the halos and galaxies, and nothing else.
        let none = result
            .kept(&KeptShares {
                halos: 0.0,
                galaxies: 1.0,
            })
            .unwrap();
        assert!(
            none.galaxies
                .iter()
                .all(|&value| value == 0.0 || value.is_nan())
        );
        assert!(matches!(
            result.kept(&KeptShares {
                halos: 1.5,
                galaxies: 1.0
            }),
            Err(ModelError::InvalidOption(_))
        ));
    }
}
