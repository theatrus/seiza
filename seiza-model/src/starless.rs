//! A star-removal model's run: an image's stars taken out, and given back as
//! layers that add up to the image again.
//!
//! The network reads the image, the noise map made from it, and the places of
//! its stars, as a list the caller gives (a catalogue's, over a solved image,
//! or a detector's). A model that heals a catalogue fit reads that fit's
//! starless estimate and stars' model too ([`StarlessFit`]).
//!
//! The whole image is read about one level and one scale, its median and its
//! noise map's median, so every tile reads a pixel as every other does and
//! nothing changes where tiles meet. Each tile's planes are compressed as
//! `asinh((x − level) / (scale · asinh))` ([`StarlessCard`]); the network
//! gives the starless image as a residual on its baseline in that space, and
//! each of its layers about zero, and both are taken back through `sinh`.
//!
//! What it gives adds back to the image ([`Starless::kept`]): the starless
//! image, the stars (their cores and wings, with their photon noise, and the
//! halos' share that leaves with them), the diffraction spikes, and the
//! galaxies moved out of the starless image.

use crate::backend::{Backend, BackendOptions, CoreMlUnits, Precision, runtime};
use crate::bundle::{
    InputPlane, KeptShares, ModelBundle, ModelCard, NoisePlane, StarlessCard, StarlessLayer, Task,
};
use crate::error::ModelError;
use crate::model::{ImageView, Progress, compile_cache};
use crate::noise::{image_map, noise_input};
use crate::session::{OrtGraph, TensorShape};
use crate::stats::median_f32;
use crate::tiles::{RunAt, Tiling, infer_planes};
use rayon::prelude::*;
use seiza_stars::CatalogueStar;

/// A catalogue fit of one channel's stars: the image with the fitted stars
/// taken out, and the stars' model. Each plane is the channel's `width` ×
/// `height`, row-major, NaN where the image is.
///
/// A model that heals the fit reads both, exactly as its training's fit made
/// them: the stars listed at their places, fitted with the PSF field measured
/// on the image itself, bright stars' places refined, the field's systematic
/// miss taken out of every star, and bright stars carried past their stamps
/// by a smooth wing. This build does not make the fit itself yet, so a caller
/// gives it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StarlessFit {
    /// The image less the fitted stars.
    pub starless: Vec<f32>,
    /// The fitted stars' light.
    pub model: Vec<f32>,
}

impl StarlessFit {
    /// The fit of `stars` in one channel's `plane`, judged by its `noise`
    /// map.
    ///
    /// Not yet ported from the trainer: it refuses with
    /// [`ModelError::StarlessFitNeeded`], so a model that reads the fit runs
    /// only with one a caller gives. `docs/design/ml-star-removal.md` lists
    /// what the port takes.
    pub(crate) fn measure(
        model: &str,
        _plane: &[f32],
        _width: usize,
        _height: usize,
        _stars: &[CatalogueStar],
        _noise: &[f32],
    ) -> Result<Self, ModelError> {
        Err(ModelError::StarlessFitNeeded {
            model: model.to_string(),
        })
    }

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
    /// The catalogue fit of each channel, in order, for a model that reads
    /// it. None, for such a model, refuses the run with
    /// [`ModelError::StarlessFitNeeded`]; a model that does not read the fit
    /// takes no notice of it.
    pub fit: Option<&'a [StarlessFit]>,
    /// Told after each tile.
    pub progress: Option<&'a (dyn Fn(Progress) + Sync)>,
    /// Asked before each tile: true stops the run.
    pub cancel: Option<&'a (dyn Fn() -> bool + Sync)>,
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
    /// The reading of a channel's `plane` and its noise map `sigma`, from
    /// their finite pixels. A noise map whose median is 0 reads in units of
    /// 1, as the trainer's does. None when either has no finite pixel.
    pub(crate) fn of(plane: &[f32], sigma: &[f32], asinh: f64) -> Option<Self> {
        let finite = |values: &[f32]| -> Vec<f32> {
            values.iter().copied().filter(|v| v.is_finite()).collect()
        };
        let level = median_f32(&mut finite(plane))?;
        let scale = median_f32(&mut finite(sigma))?;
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

/// The planes the network reads for one channel, one after the other in the
/// card's order. `plane` is NaN wherever it is not finite.
#[allow(clippy::too_many_arguments)]
pub(crate) fn network_planes(
    plane: &[f32],
    sigma: &[f32],
    places: &[f32],
    fit: Option<&StarlessFit>,
    reading: &Reading,
    noise_plane: NoisePlane,
    planes: &[InputPlane],
) -> Result<Vec<f32>, ModelError> {
    let pixels = plane.len();
    let mut input = vec![0.0_f32; pixels * planes.len()];
    let fit_plane = |which: InputPlane| -> Result<&[f32], ModelError> {
        let fit = fit.ok_or_else(|| {
            ModelError::InvalidOption(format!("the {which} plane needs the catalogue fit"))
        })?;
        Ok(match which {
            InputPlane::FitStarless => &fit.starless,
            _ => &fit.model,
        })
    };
    for (out, &which) in input.chunks_mut(pixels).zip(planes) {
        match which {
            InputPlane::Image => out
                .par_iter_mut()
                .zip(plane.par_iter())
                .for_each(|(out, &value)| *out = reading.compressed(zeroed(value), reading.level)),
            InputPlane::FitStarless => out
                .par_iter_mut()
                .zip(fit_plane(which)?.par_iter())
                .for_each(|(out, &value)| *out = reading.compressed(zeroed(value), reading.level)),
            InputPlane::FitModel => out
                .par_iter_mut()
                .zip(fit_plane(which)?.par_iter())
                .for_each(|(out, &value)| *out = reading.compressed(zeroed(value), 0.0)),
            InputPlane::Noise => {
                out.par_iter_mut()
                    .zip(sigma.par_iter())
                    .for_each(|(out, &value)| {
                        let ratio = zeroed(value) / reading.scale;
                        *out = match noise_plane {
                            NoisePlane::Asinh => ratio.asinh(),
                            NoisePlane::Linear => ratio,
                        };
                    })
            }
            InputPlane::StarPlaces => out.copy_from_slice(places),
            InputPlane::StarMarks => out
                .par_iter_mut()
                .zip(places.par_iter())
                .for_each(|(out, &value)| *out = if value > 0.0 { 1.0 } else { 0.0 }),
            // The card's check refuses these for a star-removal model.
            InputPlane::Reach
            | InputPlane::Ratio
            | InputPlane::NonstellarRatio
            | InputPlane::Points => {
                return Err(ModelError::ModelContract(format!(
                    "a star-removal run does not make the {which} plane"
                )));
            }
        }
    }
    Ok(input)
}

/// One channel's layers as the network gives them, each `width` × `height`:
/// the starless image, the halos, the spikes and the galaxies (each zero
/// where the model gives none), and the stars' cores and wings, what is left.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Layers {
    starless: Vec<f32>,
    halos: Vec<f32>,
    spikes: Vec<f32>,
    galaxies: Vec<f32>,
    stars: Vec<f32>,
}

/// The network's blended output for one channel, `outputs` planes one after
/// the other, taken back to the image's units: the starless image released
/// from its compressed `baseline`, each of `layers` released about zero, and
/// the stars what the image holds beyond the starless image, the halos and
/// the spikes. Every layer is NaN where the image is not finite.
pub(crate) fn released_layers(
    plane: &[f32],
    baseline: &[f32],
    output: &[f32],
    layers: &[StarlessLayer],
    reading: &Reading,
) -> Layers {
    let pixels = plane.len();
    let residual = &output[..pixels];
    let starless: Vec<f32> = residual
        .par_iter()
        .zip(baseline.par_iter())
        .map(|(&residual, &base)| {
            let base = reading.compressed(zeroed(base), reading.level);
            reading.released(base + residual, reading.level)
        })
        .collect();
    let layer = |which: StarlessLayer| -> Vec<f32> {
        match layers.iter().position(|&each| each == which) {
            Some(index) => output[(1 + index) * pixels..(2 + index) * pixels]
                .par_iter()
                .map(|&value| reading.released(value, 0.0))
                .collect(),
            None => vec![0.0; pixels],
        }
    };
    let (halos, spikes, galaxies) = (
        layer(StarlessLayer::Halos),
        layer(StarlessLayer::Spikes),
        layer(StarlessLayer::Galaxies),
    );
    let stars: Vec<f32> = (0..pixels)
        .into_par_iter()
        .map(|index| (zeroed(plane[index]) - starless[index]) - (halos[index] + spikes[index]))
        .collect();
    let mut found = Layers {
        starless,
        halos,
        spikes,
        galaxies,
        stars,
    };
    for each in [
        &mut found.starless,
        &mut found.halos,
        &mut found.spikes,
        &mut found.galaxies,
        &mut found.stars,
    ] {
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

/// What one channel was read by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarlessChannel {
    /// The level the whole channel was read about: its median.
    pub level: f32,
    /// The scale it was read in: its noise map's median.
    pub scale: f32,
    /// How many of the stars given fall on the image.
    pub stars: usize,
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
    /// none.
    pub galaxies: Vec<f32>,
}

/// An image with its stars taken out: the network's layers for each channel,
/// from which [`Starless::kept`] makes the outputs at any shares without
/// running the network again.
#[derive(Clone, Debug)]
pub struct Starless {
    channels: Vec<Layers>,
    width: usize,
    height: usize,
    shares: KeptShares,
    /// What ran.
    pub report: StarlessReport,
}

impl Starless {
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
    /// starless image. It costs no inference.
    pub fn kept(&self, shares: &KeptShares) -> Result<StarlessLayers, ModelError> {
        shares.validate()?;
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
        for (channel, layers) in self.channels.iter().enumerate() {
            let at = |index: usize| index * count + channel;
            for index in 0..self.width * self.height {
                let (halos, galaxies) = (layers.halos[index], layers.galaxies[index]);
                out.starless[at(index)] =
                    (layers.starless[index] + halos_kept * halos) - galaxies_moved * galaxies;
                out.stars[at(index)] = layers.stars[index] + halos_left * halos;
                out.spikes[at(index)] = layers.spikes[index];
                out.galaxies[at(index)] = galaxies_moved * galaxies;
            }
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
    graph: OrtGraph,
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
        if backend == Backend::CoreMl(CoreMlUnits::NeuralEngine) && precision != Precision::F16 {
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
        let cache = compile_cache(
            options,
            &graph.sha256,
            tile,
            precision,
            backend,
            &runtime.info.version,
        );
        if let Some(cache) = &cache {
            std::fs::create_dir_all(cache).map_err(ModelError::io(cache))?;
        }
        let dimensions: Vec<(&str, usize)> = card
            .dimensions
            .iter()
            .map(|dimension| (dimension.as_str(), tile))
            .collect();
        let opened = OrtGraph::open(
            runtime,
            &bundle.path_of(graph),
            &card.name,
            backend,
            &dimensions,
            &[TensorShape {
                name: card.inputs[0].tensor.clone(),
                planes: card.inputs[0].planes.len(),
                height: tile,
                width: tile,
            }],
            &TensorShape {
                name: card.output.clone(),
                planes: starless.outputs(),
                height: tile,
                width: tile,
            },
            cache.as_deref(),
            options.device_id,
        )?;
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

    /// What the model reads and gives, as its card says.
    pub fn starless_card(&self) -> &StarlessCard {
        &self.starless
    }

    /// Take the stars out of `image`, whose `stars` are listed at their
    /// places in its pixels. Each channel of a colour image runs alone, with
    /// the same stars and a level, scale and noise map of its own. A model
    /// that reads the catalogue fit takes each channel's from
    /// `options.fit`, and refuses the run with
    /// [`ModelError::StarlessFitNeeded`] without one.
    pub fn remove_stars(
        &mut self,
        image: ImageView<'_>,
        stars: &[CatalogueStar],
        options: &StarlessOptions<'_>,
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
            let graph = &mut self.graph;
            let (layers, channel_read) = starless_plane(
                &mut |planes, _, out| graph.run(&[planes], out),
                &plane,
                image.width,
                image.height,
                &self.card,
                &self.starless,
                &self.tiling,
                stars,
                options.fit.map(|fit| &fit[channel]),
                &|| options.cancel.is_some_and(|cancel| cancel()),
                &report,
            )?;
            channels.push(layers);
            read.push(channel_read);
        }
        Ok(Starless {
            channels,
            width: image.width,
            height: image.height,
            shares: self.starless.kept,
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
    run: &mut RunAt<'_>,
    plane: &[f32],
    width: usize,
    height: usize,
    card: &ModelCard,
    starless: &StarlessCard,
    tiling: &Tiling,
    stars: &[CatalogueStar],
    fit: Option<&StarlessFit>,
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
    let made;
    let fit = if planes.contains(&InputPlane::FitStarless) {
        match fit {
            Some(fit) => Some(fit),
            None => {
                made = StarlessFit::measure(&card.name, &plane, width, height, stars, &sigma)?;
                Some(&made)
            }
        }
    } else {
        None
    };
    let places = star_places(stars, width, height);
    let input = network_planes(
        &plane,
        &sigma,
        &places,
        fit,
        &reading,
        reading_card.noise_plane,
        &planes,
    )?;
    let outputs = starless.outputs();
    let blended = infer_planes(
        run,
        &input,
        planes.len(),
        outputs,
        width,
        height,
        tiling,
        1.0,
        stop,
        &mut |done, tiles| report(done, tiles),
    )?;
    let baseline: &[f32] = match (starless.baseline, fit) {
        (InputPlane::FitStarless, Some(fit)) => &fit.starless,
        _ => &plane,
    };
    let layers = released_layers(&plane, baseline, &blended, &starless.layers, &reading);
    Ok((
        layers,
        StarlessChannel {
            level: reading.level,
            scale: reading.scale,
            stars: stars_on(stars, width, height),
        },
    ))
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
            }),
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
            &mut |planes, _, out| {
                network(planes, out);
                Ok(())
            },
            plane,
            width,
            height,
            card,
            card.starless.as_ref().unwrap(),
            &tiling(card),
            stars,
            fit,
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
    fn a_reading_is_the_finite_medians_and_a_zero_noise_reads_in_units_of_one() {
        let plane = [f32::NAN, 1.0, 2.0, 3.0, 10.0];
        let sigma = [f32::NAN, 0.5, 0.5, 0.25, 1.0];
        let reading = Reading::of(&plane, &sigma, 5.0).unwrap();
        assert_eq!((reading.level, reading.scale), (2.5, 0.5));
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
    fn a_network_that_changes_nothing_leaves_the_image_starless_and_no_stars() {
        let (width, height) = (150, 90);
        let plane = sky(width, height);
        let card = card(&IMAGE_WAY, InputPlane::Image, &LAYERS);
        let (layers, read) = run_with(&card, &plane, width, height, &[], None, &mut |_, out| {
            out.fill(0.0)
        })
        .unwrap();
        for (index, &value) in plane.iter().enumerate() {
            if value.is_nan() {
                assert!(layers.starless[index].is_nan() && layers.stars[index].is_nan());
                continue;
            }
            assert!((layers.starless[index] - value).abs() < 1e-5, "{index}");
            assert!(layers.stars[index].abs() < 1e-5, "{index}");
            assert_eq!(layers.halos[index], 0.0);
        }
        assert!(read.level > 0.1 && read.scale > 0.0);
    }

    #[test]
    fn a_fit_first_model_starts_from_the_fit_and_refuses_to_run_without_one() {
        let (width, height) = (100, 70);
        let plane = sky(width, height);
        let card = card(&FIT_WAY, InputPlane::FitStarless, &LAYERS[..2]);
        let missing = run_with(&card, &plane, width, height, &[], None, &mut |_, out| {
            out.fill(0.0)
        });
        assert!(matches!(missing, Err(ModelError::StarlessFitNeeded { .. })));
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
            assert!((layers.starless[index] - fit.starless[index]).abs() < 1e-5);
            assert!((layers.stars[index] - 0.05).abs() < 1e-5);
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
        let (layers, read) = run_with(
            &card,
            &plane,
            width,
            height,
            &[],
            None,
            &mut |planes, out| {
                out.fill(0.0);
                out[side..2 * side].copy_from_slice(&planes[..side]);
            },
        )
        .unwrap();
        for index in (0..width * height).filter(|&index| plane[index].is_finite()) {
            let expected = plane[index] - read.level;
            assert!(
                (layers.halos[index] - expected).abs() < 1e-5,
                "{index}: {} against {expected}",
                layers.halos[index]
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
        let read = network_planes(
            &plane,
            &sigma,
            &places,
            Some(&fit),
            &reading,
            NoisePlane::Asinh,
            &planes,
        )
        .unwrap();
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
        let linear = network_planes(
            &plane,
            &sigma,
            &places,
            None,
            &reading,
            NoisePlane::Linear,
            &[InputPlane::Noise],
        )
        .unwrap();
        assert_eq!(linear[2], 0.2_f32 / 0.1);
    }

    fn starless_of(layers: Layers, width: usize, height: usize) -> Starless {
        Starless {
            channels: vec![layers],
            width,
            height,
            shares: KeptShares {
                halos: 0.0,
                galaxies: 1.0,
            },
            report: StarlessReport {
                model: "starless-test".to_string(),
                sha256: String::new(),
                card_sha256: String::new(),
                backend: Backend::Cpu,
                precision: Precision::F32,
                tile: 64,
                layers: LAYERS.to_vec(),
                reads_fit: false,
                channels: vec![],
            },
        }
    }

    #[test]
    fn the_outputs_add_back_to_the_image_at_every_share() {
        let (width, height) = (130, 80);
        let plane = sky(width, height);
        let card = card(&IMAGE_WAY, InputPlane::Image, &LAYERS);
        let side = 64 * 64;
        let (layers, _) = run_with(
            &card,
            &plane,
            width,
            height,
            &[],
            None,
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
        let result = starless_of(layers, width, height);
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
