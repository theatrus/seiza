//! Learned models (`seiza-model`), as Python's `NoiseModel` runs them.
//!
//! [`seiza_noise_model_open`] opens a model on a backend, and
//! [`seiza_noise_model_denoise`] runs it over an image, which is all it needs.
//! The [`SeizaDenoised`] that returns keeps what the model found, so
//! [`seiza_denoised_blend`] chooses how much noise to keep with no second
//! inference. [`seiza_model_backends_json`] says which backends run here and
//! why the others do not, and [`seiza_model_download_json`] installs a model
//! Seiza publishes.

use super::{
    SeizaCancelSignal, clear_error, ffi_result, optional_path, owned_json, required_f32_slice,
    required_f32_slice_mut, required_path, required_str,
};
use crate::psf::SeizaPsfCatalogueStar;
use seiza::downloads::{CachePolicy, DownloadEvent, ModelManager, OnnxRuntimeInstaller};
use seiza_model::{
    Backend, BackendOptions, DenoiseOptions, DenoiseReport, Denoised, FileRestoration,
    GalaxyEllipse, HoleGuard, ImageView, KeptShares, ModelBundle, ModelStore, NoiseBands,
    NoiseModel, Precision, Progress, Published, RestorationArea, RestorationImage, SharpenModel,
    SharpenOptions, SharpenReport, StarTrack, Starless, StarlessFiles, StarlessFit,
    StarlessFitReport, StarlessInputs, StarlessModel, StarlessOptions, StarlessReport,
    StarlessSources, Task, runtime_info,
};
use seiza_stars::CatalogueStar;
use serde::{Deserialize, Serialize};
use std::ffi::{CString, c_char, c_void};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::Ordering;

/// An opaque noise model, open on a backend. Release it with
/// [`seiza_noise_model_free`]. One thread may run it at a time.
pub struct SeizaNoiseModel {
    model: NoiseModel,
}

/// A run's result. Release it with [`seiza_denoised_free`]. It is read-only,
/// and what it lends stays valid until it is freed.
pub struct SeizaDenoised {
    result: Denoised,
    report_json: CString,
}

/// An opaque sharpening model, open on a backend. Release it with
/// [`seiza_sharpen_model_free`]. One thread may run it at a time.
pub struct SeizaSharpenModel {
    model: SharpenModel,
}

/// An opaque star-removal model, open on a backend. Release it with
/// [`seiza_starless_model_free`]. One thread may run it at a time.
pub struct SeizaStarlessModel {
    model: StarlessModel,
}

/// A galaxy of an object catalogue over the image, as an ellipse in its
/// pixels (from 0): a catalogue star within one that is the galaxy's own
/// source stays in the starless image with it, and the run's own fit takes
/// no halo about a star within one.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SeizaGalaxyEllipse {
    pub x: f64,
    pub y: f64,
    /// The semi-axes, in pixels.
    pub semi_major: f64,
    pub semi_minor: f64,
    /// The major axis's angle, in degrees from `+x` towards `+y`.
    pub angle_deg: f64,
}

impl From<SeizaGalaxyEllipse> for GalaxyEllipse {
    fn from(galaxy: SeizaGalaxyEllipse) -> Self {
        Self {
            x: galaxy.x,
            y: galaxy.y,
            semi_major: galaxy.semi_major,
            semi_minor: galaxy.semi_minor,
            angle_deg: galaxy.angle_deg,
        }
    }
}

/// The track each star drew across a stack that held a comet still, in
/// pixels: a star at `s` shows from `s − (x1, y1)` to `s − (x2, y2)`, the
/// comet's moves from its place in the reference frame at the stack's first
/// and last moments. From `seiza stack --comet`'s cards, they are `CMTPTHX1`
/// less `CMTNUCX`, `CMTPTHY1` less `CMTNUCY`, and the same for the path's
/// second end.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SeizaStarTrack {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
}

impl From<SeizaStarTrack> for StarTrack {
    fn from(track: SeizaStarTrack) -> Self {
        Self {
            ends: [(track.x1, track.y1), (track.x2, track.y2)],
        }
    }
}

/// A star removal's result: the network's layers, from which
/// [`seiza_starless_kept`] makes the outputs. Release it with
/// [`seiza_starless_free`]. It is read-only, and what it lends stays valid
/// until it is freed.
pub struct SeizaStarless {
    result: Starless,
    report_json: CString,
}

/// Told after each tile, on the thread running the model: the channel from 0,
/// the channels, the tiles done in this channel, and its tiles.
pub type SeizaModelProgressCallback =
    Option<unsafe extern "C" fn(usize, usize, usize, usize, *mut c_void)>;

/// How a model is found and run. Every field may be left out: `model` then
/// means the one installed noise model and `backend` the best one here.
#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields, default)]
struct ModelOpenRequest {
    backend: Option<String>,
    store: Option<PathBuf>,
    library: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    tile: Option<usize>,
    precision: Option<String>,
    device_id: Option<i32>,
}

impl ModelOpenRequest {
    fn parse(json: *const c_char) -> Result<Self, String> {
        if json.is_null() {
            return Ok(Self::default());
        }
        let json = required_str(json, "model options")?;
        if json.is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_str(&json).map_err(|error| format!("invalid model options: {error}"))
    }

    fn options(&self) -> Result<BackendOptions, String> {
        let precision = self
            .precision
            .as_deref()
            .map(str::parse::<Precision>)
            .transpose()
            .map_err(|error| error.to_string())?;
        Ok(BackendOptions {
            library: self.library.clone(),
            cache_dir: self.cache_dir.clone(),
            tile: self.tile,
            precision,
            device_id: self.device_id,
        })
    }
}

/// What a sharpening is asked for. Every field may be left out: `stars`,
/// `rest` and `binnedRest` are then the model's own shares, nothing is
/// rolled off or held, and an image whose stars are far wider than the
/// model's is also sharpened binned where its card says so.
#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields, default)]
struct SharpenRequest {
    region: Option<seiza_stacking::ReferenceRegion>,
    stars: Option<f32>,
    rest: Option<f32>,
    rolloff: f32,
    hold_noise: f32,
    binned_rest: Option<f32>,
    full_size_only: bool,
}

impl SharpenRequest {
    fn parse(json: *const c_char) -> Result<Self, String> {
        if json.is_null() {
            return Ok(Self::default());
        }
        let json = required_str(json, "sharpening options")?;
        if json.is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_str(&json).map_err(|error| format!("invalid sharpening options: {error}"))
    }
}

fn store_at(store: Option<PathBuf>) -> Result<ModelStore, String> {
    match store {
        Some(root) => Ok(ModelStore::new(root)),
        None => ModelStore::default_store().map_err(|error| error.to_string()),
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelRuntimeResponse {
    path: PathBuf,
    version: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelBackendResponse {
    backend: String,
    unavailable: Option<String>,
    automatic: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelBackendsResponse {
    runtime: Option<ModelRuntimeResponse>,
    backends: Vec<ModelBackendResponse>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ChannelScalesResponse {
    background: f32,
    noise: f32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct HoleGuardResponse {
    depth: f64,
    margin: usize,
    fill_radius: usize,
    restore: f64,
}

impl From<&HoleGuard> for HoleGuardResponse {
    fn from(guard: &HoleGuard) -> Self {
        Self {
            depth: guard.depth,
            margin: guard.margin,
            fill_radius: guard.fill_radius,
            restore: guard.restore,
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DenoiseReportResponse {
    model: String,
    sha256: String,
    card_sha256: String,
    backend: String,
    precision: String,
    tile: usize,
    noise_map: String,
    holes: Option<HoleGuardResponse>,
    channels: Vec<ChannelScalesResponse>,
}

impl From<&DenoiseReport> for DenoiseReportResponse {
    fn from(report: &DenoiseReport) -> Self {
        Self {
            model: report.model.clone(),
            sha256: report.sha256.clone(),
            card_sha256: report.card_sha256.clone(),
            backend: report.backend.to_string(),
            precision: report.precision.to_string(),
            tile: report.tile,
            noise_map: report.noise_map.to_string(),
            holes: report.holes.as_ref().map(Into::into),
            channels: report
                .channels
                .iter()
                .map(|scales| ChannelScalesResponse {
                    background: scales.background,
                    noise: scales.noise,
                })
                .collect(),
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SharpenedChannelResponse {
    background: f32,
    noise: f32,
    psf_rows: usize,
    psf_columns: usize,
    psf_stars: usize,
    psf_global: bool,
    psf_width_px: f32,
    points: usize,
    binned: usize,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SharpenReportResponse {
    model: String,
    sha256: String,
    card_sha256: String,
    backend: String,
    precision: String,
    tile: usize,
    stars: f32,
    rest: f32,
    rolloff: f32,
    hold_noise: f32,
    binned_rest: Option<f32>,
    full_size_only: bool,
    channels: Vec<SharpenedChannelResponse>,
}

impl From<&SharpenReport> for SharpenReportResponse {
    fn from(report: &SharpenReport) -> Self {
        Self {
            model: report.model.clone(),
            sha256: report.sha256.clone(),
            card_sha256: report.card_sha256.clone(),
            backend: report.backend.to_string(),
            precision: report.precision.to_string(),
            tile: report.tile,
            stars: report.stars,
            rest: report.rest,
            rolloff: report.rolloff,
            hold_noise: report.hold_noise,
            binned_rest: report.binned_rest,
            full_size_only: report.full_size_only,
            channels: report
                .channels
                .iter()
                .map(|read| SharpenedChannelResponse {
                    background: read.background,
                    noise: read.noise,
                    psf_rows: read.psf_nodes.0,
                    psf_columns: read.psf_nodes.1,
                    psf_stars: read.psf_stars,
                    psf_global: read.psf_global,
                    psf_width_px: read.psf_width_px,
                    points: read.points,
                    binned: read.binned,
                })
                .collect(),
        }
    }
}

/// What a sharpening model asks for unless told, and may be asked for.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SharpenStrengthsResponse {
    stars: f64,
    rest: f64,
    floor_px: f64,
    sharpest: f64,
    scaled_px: Option<f64>,
    binned_rest: Option<f64>,
}

/// What a star-removal model reads its stars on and gives, and the shares it
/// keeps unless told.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct StarlessDefaultsResponse {
    baseline: String,
    layers: Vec<String>,
    halos_kept: f32,
    galaxies_kept: f32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct InstalledModelResponse {
    name: String,
    path: PathBuf,
    task: String,
    card_sha256: String,
    noise_map: String,
    holes: Option<HoleGuardResponse>,
    sharpen: Option<SharpenStrengthsResponse>,
    starless: Option<StarlessDefaultsResponse>,
    precisions: Vec<String>,
}

/// One channel of a star removal, as it was read.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct StarlessChannelResponse {
    level: f32,
    scale: f32,
    stars: usize,
    fit: Option<StarlessFitResponse>,
}

/// How a run listed one channel's stars and fitted them.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct StarlessFitResponse {
    listed: usize,
    shown: usize,
    galaxy_sources: usize,
    detected: usize,
    refined: usize,
    winged: usize,
    haloed: usize,
    psf_miss: bool,
    /// None where the field has no FWHM at the image's middle.
    fwhm_px: Option<f64>,
    clip_level: Option<f32>,
    global_field: bool,
}

impl From<&StarlessFitReport> for StarlessFitResponse {
    fn from(fit: &StarlessFitReport) -> Self {
        Self {
            listed: fit.listed,
            shown: fit.shown,
            galaxy_sources: fit.galaxy_sources,
            detected: fit.detected,
            refined: fit.refined,
            winged: fit.winged,
            haloed: fit.haloed,
            psf_miss: fit.psf_miss,
            fwhm_px: fit.fwhm_px.is_finite().then_some(fit.fwhm_px),
            clip_level: fit.clip_level,
            global_field: fit.global_field,
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct StarlessReportResponse {
    model: String,
    sha256: String,
    card_sha256: String,
    backend: String,
    precision: String,
    tile: usize,
    layers: Vec<String>,
    reads_fit: bool,
    channels: Vec<StarlessChannelResponse>,
}

impl From<&StarlessReport> for StarlessReportResponse {
    fn from(report: &StarlessReport) -> Self {
        Self {
            model: report.model.clone(),
            sha256: report.sha256.clone(),
            card_sha256: report.card_sha256.clone(),
            backend: report.backend.to_string(),
            precision: report.precision.to_string(),
            tile: report.tile,
            layers: report.layers.iter().map(ToString::to_string).collect(),
            reads_fit: report.reads_fit,
            channels: report
                .channels
                .iter()
                .map(|read| StarlessChannelResponse {
                    level: read.level,
                    scale: read.scale,
                    stars: read.stars,
                    fit: read.fit.as_ref().map(StarlessFitResponse::from),
                })
                .collect(),
        }
    }
}

/// Where a star removal finds what it takes out of a file, besides the image.
/// Every field may be left out.
#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields, default)]
struct StarlessSourcesRequest {
    /// The stars as `[x, y, magnitude]`, in the image's pixels, in place of
    /// the star catalogue's.
    stars: Option<Vec<[f64; 3]>>,
    star_data: Option<PathBuf>,
    objects: Option<PathBuf>,
    nucleus: Option<[f64; 2]>,
    /// The path's ends, `[x1, y1, x2, y2]`.
    comet_path: Option<[f64; 4]>,
}

impl StarlessSourcesRequest {
    fn parse(json: *const c_char) -> Result<Self, String> {
        if json.is_null() {
            return Ok(Self::default());
        }
        let json = required_str(json, "star removal sources")?;
        if json.is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_str(&json)
            .map_err(|error| format!("invalid star removal sources: {error}"))
    }

    /// The inputs `image` gives with these sources.
    fn inputs(&self, image: &RestorationImage) -> Result<StarlessInputs, String> {
        let stars: Option<Vec<CatalogueStar>> = self.stars.as_ref().map(|stars| {
            stars
                .iter()
                .map(|&[x, y, magnitude]| CatalogueStar { x, y, magnitude })
                .collect()
        });
        image
            .starless_inputs(&StarlessSources {
                stars: stars.as_deref(),
                star_data: self.star_data.as_deref(),
                objects: self.objects.as_deref(),
                nucleus: self.nucleus.map(|[x, y]| (x, y)),
                comet_path: self.comet_path.map(|[x1, y1, x2, y2]| [(x1, y1), (x2, y2)]),
            })
            .map_err(|error| error.to_string())
    }
}

/// A star removal's outputs from a file: `starless` is required, and each
/// other left out is not written.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct StarlessOutputsRequest {
    starless: PathBuf,
    stars: Option<PathBuf>,
    spikes: Option<PathBuf>,
    galaxies: Option<PathBuf>,
}

/// A star removal of a file: where its outputs go, the shares they keep and
/// where it finds what it takes out.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct StarlessFileRequest {
    region: Option<seiza_stacking::ReferenceRegion>,
    outputs: StarlessOutputsRequest,
    #[serde(default)]
    kept: StarlessKeptRequest,
    #[serde(default)]
    sources: StarlessSourcesRequest,
}

/// A galaxy whose own sources stay with it, in the image's pixels.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GalaxyEllipseResponse {
    x: f64,
    y: f64,
    semi_major: f64,
    semi_minor: f64,
    angle_deg: f64,
}

/// A comet stack's star track, as [`SeizaStarTrack`] lays it out.
#[derive(Serialize)]
struct StarTrackResponse {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
}

/// What a star removal of a file takes out, for
/// [`seiza_starless_model_remove_stars`].
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct StarlessInputsResponse {
    stars: Vec<[f64; 3]>,
    galaxies: Vec<GalaxyEllipseResponse>,
    track: Option<StarTrackResponse>,
    notes: Vec<String>,
}

impl From<&StarlessInputs> for StarlessInputsResponse {
    fn from(inputs: &StarlessInputs) -> Self {
        Self {
            stars: inputs
                .stars
                .iter()
                .map(|star| [star.x, star.y, star.magnitude])
                .collect(),
            galaxies: inputs
                .galaxies
                .iter()
                .map(|galaxy| GalaxyEllipseResponse {
                    x: galaxy.x,
                    y: galaxy.y,
                    semi_major: galaxy.semi_major,
                    semi_minor: galaxy.semi_minor,
                    angle_deg: galaxy.angle_deg,
                })
                .collect(),
            track: inputs.track.map(|track| {
                let [(x1, y1), (x2, y2)] = track.ends;
                StarTrackResponse { x1, y1, x2, y2 }
            }),
            notes: inputs.notes.iter().map(ToString::to_string).collect(),
        }
    }
}

/// What a star removal of a file ran, with the notes on its inputs.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct StarlessFileResponse {
    report: StarlessReportResponse,
    halos_kept: f32,
    galaxies_kept: f32,
    notes: Vec<String>,
}

/// The shares of the halos and galaxies a star removal's outputs keep in the
/// starless image. Either may be left out: it is then the model's own.
#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields, default)]
struct StarlessKeptRequest {
    halos: Option<f32>,
    galaxies: Option<f32>,
}

impl StarlessKeptRequest {
    fn parse(json: *const c_char) -> Result<Self, String> {
        if json.is_null() {
            return Ok(Self::default());
        }
        let json = required_str(json, "kept shares")?;
        if json.is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_str(&json).map_err(|error| format!("invalid kept shares: {error}"))
    }
}

impl From<&ModelBundle> for InstalledModelResponse {
    fn from(bundle: &ModelBundle) -> Self {
        let card = bundle.card();
        Self {
            name: card.name.clone(),
            path: bundle.root().to_path_buf(),
            task: card.task.to_string(),
            card_sha256: bundle.card_sha256().to_string(),
            noise_map: card.reading.noise_map.to_string(),
            holes: card.reading.holes.as_ref().map(Into::into),
            sharpen: card
                .sharpen
                .as_ref()
                .map(|sharpen| SharpenStrengthsResponse {
                    stars: sharpen.strengths.stars,
                    rest: sharpen.strengths.rest,
                    floor_px: sharpen.floor_px,
                    sharpest: sharpen.sharpest,
                    scaled_px: sharpen.scaled.map(|scaled| scaled.stars_px),
                    binned_rest: sharpen.scaled.map(|scaled| scaled.rest),
                }),
            starless: card
                .starless
                .as_ref()
                .map(|starless| StarlessDefaultsResponse {
                    baseline: starless.baseline.to_string(),
                    layers: starless.layers.iter().map(ToString::to_string).collect(),
                    halos_kept: starless.kept.halos,
                    galaxies_kept: starless.kept.galaxies,
                }),
            precisions: card
                .graphs
                .iter()
                .map(|graph| graph.precision.to_string())
                .collect(),
        }
    }
}

#[unsafe(no_mangle)]
/// Open a noise model.
///
/// `model` names an installed model or a bundle's directory; null means the one
/// installed noise model. `options_json` may be null, or hold `backend`,
/// `store`, `library`, `cacheDir`, `tile`, `precision` and DirectML `deviceId`. With no `backend`,
/// the best one this machine can run and the model's card allows is chosen.
/// The first open on Core ML compiles the model, which can take some time.
/// Release the result with [`seiza_noise_model_free`].
///
/// # Safety
/// `model` and `options_json` must be null or NUL-terminated strings. When
/// non-null, `error_out` must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_noise_model_open(
    model: *const c_char,
    options_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut SeizaNoiseModel {
    clear_error(error_out);
    ffi_result(error_out, || {
        let chosen = if model.is_null() {
            None
        } else {
            Some(required_str(model, "model")?)
        };
        let request = ModelOpenRequest::parse(options_json)?;
        let options = request.options()?;
        let bundle = store_at(request.store.clone())?
            .resolve(chosen.as_deref(), Task::Denoise)
            .map_err(|error| error.to_string())?;
        let backend = match request.backend.as_deref() {
            Some(word) => word.parse::<Backend>().map_err(|error| error.to_string())?,
            None => Backend::detect(&bundle, &options).map_err(|error| error.to_string())?,
        };
        let model =
            NoiseModel::open(&bundle, backend, &options).map_err(|error| error.to_string())?;
        Ok(Box::into_raw(Box::new(SeizaNoiseModel { model })))
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// The backend an open model runs on, as a string the caller frees with
/// `seiza_string_free`.
///
/// # Safety
/// `model` must be a live [`SeizaNoiseModel`]. When non-null, `error_out` must
/// point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_noise_model_backend(
    model: *const SeizaNoiseModel,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let model = unsafe { model.as_ref() }.ok_or("model is required")?;
        CString::new(model.model.backend().to_string())
            .map(CString::into_raw)
            .map_err(|error| error.to_string())
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// The side of the tiles an open model runs.
///
/// # Safety
/// `model` must be null or a live [`SeizaNoiseModel`].
pub unsafe extern "C" fn seiza_noise_model_tile(model: *const SeizaNoiseModel) -> usize {
    unsafe { model.as_ref() }.map_or(0, |model| model.model.tiling().tile)
}

fn with_inference_options<T>(
    progress: SeizaModelProgressCallback,
    cancel: *const SeizaCancelSignal,
    context: *mut c_void,
    run: impl FnOnce(&DenoiseOptions<'_>) -> T,
) -> T {
    // Held as integers so that the closures are `Sync`: the core calls
    // them only on this thread.
    let context = context as usize;
    let signal = cancel as usize;
    let report = |step: Progress| {
        if let Some(callback) = progress {
            let Progress {
                channel,
                channels,
                tile,
                tiles,
            } = step;
            unsafe { callback(channel, channels, tile, tiles, context as *mut c_void) };
        }
    };
    let stop = || {
        unsafe { (signal as *const SeizaCancelSignal).as_ref() }
            .is_some_and(|signal| signal.cancelled.load(Ordering::Relaxed))
    };
    let options = DenoiseOptions {
        progress: Some(&report),
        cancel: Some(&stop),
    };
    run(&options)
}

#[unsafe(no_mangle)]
/// Run a model over an image, which is all it needs: a linear stack from any
/// stacker, NaN where nothing covers a pixel. Samples are row-major with
/// channels interleaved, and each channel runs alone. Release the result with
/// [`seiza_denoised_free`].
///
/// # Safety
/// `model` must be a live [`SeizaNoiseModel`] no other thread is using, and
/// `data` must point to `data_length` floats. `progress` may be null, and is
/// passed `context`. `cancel` must be null or a live [`SeizaCancelSignal`]
/// retained until this call returns. When non-null, `error_out` must point to
/// writable storage for one pointer.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn seiza_noise_model_denoise(
    model: *mut SeizaNoiseModel,
    data: *const f32,
    data_length: usize,
    width: usize,
    height: usize,
    channels: usize,
    progress: SeizaModelProgressCallback,
    cancel: *const SeizaCancelSignal,
    context: *mut c_void,
    error_out: *mut *mut c_char,
) -> *mut SeizaDenoised {
    clear_error(error_out);
    ffi_result(error_out, || {
        let model = unsafe { model.as_mut() }.ok_or("model is required")?;
        let data = unsafe { required_f32_slice(data, data_length, "image")? };
        let view =
            ImageView::new(data, width, height, channels).map_err(|error| error.to_string())?;
        let result = with_inference_options(progress, cancel, context, |options| {
            model.model.denoise(view, options)
        })
        .map_err(|error| error.to_string())?;
        let report_json = serde_json::to_string(&DenoiseReportResponse::from(&result.report))
            .map_err(|error| error.to_string())?;
        let report_json = CString::new(report_json).map_err(|error| error.to_string())?;
        Ok(Box::into_raw(Box::new(SeizaDenoised {
            result,
            report_json,
        })))
    })
    .unwrap_or(ptr::null_mut())
}

/// An owned file restoration. Release it with seiza_file_restoration_free.
pub struct SeizaFileRestoration(FileRestoration);

/// Run a model on a full linear file or on its center when center is true.
///
/// # Safety
/// The model is live and exclusively borrowed, input is a NUL-terminated path,
/// and the signal, context and error pointer follow seiza_noise_model_denoise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_noise_model_denoise_file(
    model: *mut SeizaNoiseModel,
    input: *const c_char,
    center: bool,
    progress: SeizaModelProgressCallback,
    cancel: *const SeizaCancelSignal,
    context: *mut c_void,
    error_out: *mut *mut c_char,
) -> *mut SeizaFileRestoration {
    clear_error(error_out);
    ffi_result(error_out, || {
        let model = unsafe { model.as_mut() }.ok_or("model is required")?;
        let input = required_path(input, "input path")?;
        let area = if center {
            RestorationArea::Center
        } else {
            RestorationArea::Full
        };
        let image = RestorationImage::open(&input, area).map_err(|error| error.to_string())?;
        let result = with_inference_options(progress, cancel, context, |options| {
            image.denoise(&mut model.model, options)
        })
        .map_err(|error| error.to_string())?;
        Ok(Box::into_raw(Box::new(SeizaFileRestoration(result))))
    })
    .unwrap_or(ptr::null_mut())
}

/// Run a model on a bounded rectangle in source pixels; only that crop is inferred.
///
/// # Safety
/// The pointers and callback obey seiza_noise_model_denoise_file.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_noise_model_denoise_file_region(
    model: *mut SeizaNoiseModel,
    input: *const c_char,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    progress: SeizaModelProgressCallback,
    cancel: *const SeizaCancelSignal,
    context: *mut c_void,
    error_out: *mut *mut c_char,
) -> *mut SeizaFileRestoration {
    clear_error(error_out);
    ffi_result(error_out, || {
        let model = unsafe { model.as_mut() }.ok_or("model is required")?;
        let input = required_path(input, "input path")?;
        let image = RestorationImage::open(
            &input,
            RestorationArea::Region {
                x,
                y,
                width,
                height,
            },
        )
        .map_err(|error| error.to_string())?;
        let result = with_inference_options(progress, cancel, context, |options| {
            image.denoise(&mut model.model, options)
        })
        .map_err(|error| error.to_string())?;
        Ok(Box::into_raw(Box::new(SeizaFileRestoration(result))))
    })
    .unwrap_or(ptr::null_mut())
}

/// Write a preview result as linear FITS for further processing, without full-frame WCS.
///
/// # Safety
/// The result is live, output is NUL-terminated, and error_out is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_file_restoration_write_preview_linear(
    result: *const SeizaFileRestoration,
    output: *const c_char,
    high: f32,
    low: f32,
    scale_px: f32,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let result = unsafe { result.as_ref() }.ok_or("a restoration result is required")?;
        let output = required_path(output, "output path")?;
        result
            .0
            .write_preview_linear(
                &output,
                &NoiseBands {
                    high,
                    low,
                    scale_px,
                },
            )
            .map_err(|error| error.to_string())?;
        owned_json(&DenoiseReportResponse::from(result.0.report()))
    })
    .unwrap_or(ptr::null_mut())
}

/// Write a full-sized preview by restoring only the selected source rectangle.
/// The source must be the unchanged file used for inference.
///
/// # Safety
/// The result is live, paths are NUL-terminated, error_out is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_file_restoration_write_preview_in_context(
    result: *const SeizaFileRestoration,
    source: *const c_char,
    output: *const c_char,
    high: f32,
    low: f32,
    scale_px: f32,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let result = unsafe { result.as_ref() }.ok_or("a restoration result is required")?;
        let source = required_path(source, "source path")?;
        let output = required_path(output, "output path")?;
        result
            .0
            .write_preview_in_context(
                &source,
                &output,
                &NoiseBands {
                    high,
                    low,
                    scale_px,
                },
            )
            .map_err(|error| error.to_string())?;
        owned_json(&DenoiseReportResponse::from(result.0.report()))
    })
    .unwrap_or(ptr::null_mut())
}

/// Write the blended linear file, or two display images for a center run.
/// On success returns a model report owned by the caller; free with seiza_string_free.
///
/// # Safety
/// The result is live, paths are NUL-terminated, original may be null, and
/// error_out is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_file_restoration_write(
    result: *const SeizaFileRestoration,
    output: *const c_char,
    original: *const c_char,
    high: f32,
    low: f32,
    scale_px: f32,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let result = unsafe { result.as_ref() }.ok_or("a restoration result is required")?;
        let output = required_path(output, "output path")?;
        let bands = NoiseBands {
            high,
            low,
            scale_px,
        };
        match optional_path(original)? {
            Some(original) => result.0.write_comparison(&original, &output, &bands),
            None => result.0.write_linear(&output, &bands),
        }
        .map_err(|error| error.to_string())?;
        owned_json(&DenoiseReportResponse::from(result.0.report()))
    })
    .unwrap_or(ptr::null_mut())
}

/// Release a file restoration.
///
/// # Safety
/// The result is null or an unreleased handle from seiza_noise_model_denoise_file.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_file_restoration_free(result: *mut SeizaFileRestoration) {
    if !result.is_null() {
        unsafe { drop(Box::from_raw(result)) };
    }
}

#[unsafe(no_mangle)]
/// Write the image with `high` of the grain and `low` of the mottle the model
/// found taken out, split at a Gaussian of `scale_px`. It costs no inference.
///
/// # Safety
/// `denoised` must be a live [`SeizaDenoised`], and `out` must point to
/// `out_length` writable floats, as many as the image given. When non-null,
/// `error_out` must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_denoised_blend(
    denoised: *const SeizaDenoised,
    high: f32,
    low: f32,
    scale_px: f32,
    out: *mut f32,
    out_length: usize,
    error_out: *mut *mut c_char,
) -> bool {
    clear_error(error_out);
    ffi_result(error_out, || {
        let denoised = unsafe { denoised.as_ref() }.ok_or("denoised is required")?;
        let bands = NoiseBands {
            high,
            low,
            scale_px,
        };
        let blended = denoised
            .result
            .blend(&bands)
            .map_err(|error| error.to_string())?;
        if blended.len() != out_length {
            return Err(format!(
                "output has {out_length} floats; expected {}",
                blended.len()
            ));
        }
        let out = unsafe { required_f32_slice_mut(out, out_length, "output")? };
        out.copy_from_slice(&blended);
        Ok(true)
    })
    .unwrap_or(false)
}

#[unsafe(no_mangle)]
/// What the model found in one channel, `f(x) − x` in the image's units, lent
/// until the result is freed. Null when there is no such channel; `length_out`
/// then holds 0.
///
/// # Safety
/// `denoised` must be null or a live [`SeizaDenoised`]. When non-null,
/// `length_out` must point to writable storage for one `size_t`.
pub unsafe extern "C" fn seiza_denoised_residual(
    denoised: *const SeizaDenoised,
    channel: usize,
    length_out: *mut usize,
) -> *const f32 {
    let found = unsafe { denoised.as_ref() }.and_then(|denoised| denoised.result.residual(channel));
    if !length_out.is_null() {
        unsafe { *length_out = found.map_or(0, <[f32]>::len) };
    }
    found.map_or(ptr::null(), <[f32]>::as_ptr)
}

#[unsafe(no_mangle)]
/// What ran, as JSON lent until the result is freed: `model`, `sha256` (the
/// graph's), `cardSha256` (the model card's), `backend`, `precision`, `tile`,
/// `noiseMap`, `holes`, and `channels`, each with its `background` and
/// `noise`. `holes` is null, or how the image's holes were kept from the
/// network, as the model's card asks: `depth`, `margin`, `fillRadius` and
/// `restore`. The card names its graphs by their hashes and everything the
/// image is read by, so a host keys cached results on `cardSha256`, `backend`,
/// `precision` and [`seiza_model_output_version`].
///
/// # Safety
/// `denoised` must be null or a live [`SeizaDenoised`].
pub unsafe extern "C" fn seiza_denoised_report_json(
    denoised: *const SeizaDenoised,
) -> *const c_char {
    unsafe { denoised.as_ref() }.map_or(ptr::null(), |denoised| denoised.report_json.as_ptr())
}

#[unsafe(no_mangle)]
/// Release a run's result.
///
/// # Safety
/// `denoised` must be null or a pointer from [`seiza_noise_model_denoise`] that
/// has not already been freed.
pub unsafe extern "C" fn seiza_denoised_free(denoised: *mut SeizaDenoised) {
    if !denoised.is_null() {
        unsafe { drop(Box::from_raw(denoised)) };
    }
}

#[unsafe(no_mangle)]
/// Release an open model.
///
/// # Safety
/// `model` must be null or a pointer from [`seiza_noise_model_open`] that has
/// not already been freed.
pub unsafe extern "C" fn seiza_noise_model_free(model: *mut SeizaNoiseModel) {
    if !model.is_null() {
        unsafe { drop(Box::from_raw(model)) };
    }
}

#[unsafe(no_mangle)]
/// Open a sharpening model.
///
/// `model` names an installed model or a bundle's directory; null means the one
/// installed sharpening model. `options_json` is as [`seiza_noise_model_open`]
/// takes it. Release the result with [`seiza_sharpen_model_free`].
///
/// # Safety
/// `model` and `options_json` must be null or NUL-terminated strings. When
/// non-null, `error_out` must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_sharpen_model_open(
    model: *const c_char,
    options_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut SeizaSharpenModel {
    clear_error(error_out);
    ffi_result(error_out, || {
        let chosen = if model.is_null() {
            None
        } else {
            Some(required_str(model, "model")?)
        };
        let request = ModelOpenRequest::parse(options_json)?;
        let options = request.options()?;
        let bundle = store_at(request.store.clone())?
            .resolve(chosen.as_deref(), Task::Sharpen)
            .map_err(|error| error.to_string())?;
        let backend = match request.backend.as_deref() {
            Some(word) => word.parse::<Backend>().map_err(|error| error.to_string())?,
            None => Backend::detect(&bundle, &options).map_err(|error| error.to_string())?,
        };
        let model =
            SharpenModel::open(&bundle, backend, &options).map_err(|error| error.to_string())?;
        Ok(Box::into_raw(Box::new(SeizaSharpenModel { model })))
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// The backend an open sharpening model's body runs on, as a string the caller
/// frees with `seiza_string_free`.
///
/// # Safety
/// `model` must be a live [`SeizaSharpenModel`]. When non-null, `error_out`
/// must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_sharpen_model_backend(
    model: *const SeizaSharpenModel,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let model = unsafe { model.as_ref() }.ok_or("model is required")?;
        CString::new(model.model.backend().to_string())
            .map(CString::into_raw)
            .map_err(|error| error.to_string())
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// The side of the tiles an open sharpening model runs.
///
/// # Safety
/// `model` must be null or a live [`SeizaSharpenModel`].
pub unsafe extern "C" fn seiza_sharpen_model_tile(model: *const SeizaSharpenModel) -> usize {
    unsafe { model.as_ref() }.map_or(0, |model| model.model.tiling().tile)
}

#[unsafe(no_mangle)]
/// Sharpen an image, which is all the model needs: a linear stack from any
/// stacker, NaN where nothing covers a pixel. Its PSF and how that changes over
/// the field, its point sources and its noise are measured from it. Samples are
/// row-major with channels interleaved, and each channel is measured and run
/// alone. The sharpened image is written to `out`, laid out as `data` is.
///
/// `options_json` may be null, or hold `stars`, the share of its width every
/// star is brought to, `rest`, the share asked of everything that is not a
/// star, `rolloff`, how hard the finest part of the change is held back
/// where it lies under the noise, and `holdNoise`, how hard its broad part,
/// between 4 and 16 px, is held back where it lies under that band's share of
/// the noise. A share is above 0 and at most 1, which
/// leaves things as they are; left out, it is the model's own. No star is asked
/// to be narrower than the model's floor. Where the model's card has a scaled
/// pass, an image whose stars are far wider than the model was trained on is
/// also sharpened binned, toward the width the card names, and the two runs
/// are put together by scale: `binnedRest` is the share asked of everything
/// that is not a star there (left out, the card's), and `fullSizeOnly`, true,
/// keeps a run at full size.
///
/// Returns what ran, as JSON the caller frees with `seiza_string_free`:
/// `model`, `sha256` (the body graph's), `cardSha256`, `backend`, `precision`,
/// `tile`, `stars`, `rest`, `rolloff`, `holdNoise`, `binnedRest` (null where the card has
/// no scaled pass or the run was held to full size), `fullSizeOnly`, and
/// `channels`, each with its `background`, `noise`, `psfRows` and
/// `psfColumns` (the nodes its PSF field was sampled at), `psfStars`,
/// `psfGlobal` (too few stars left one PSF for the whole image), `psfWidthPx`,
/// `points` and `binned`, how many pixels a side it was also sharpened binned
/// by (1: not at all). A host keys cached results on `cardSha256`, `backend`,
/// `precision`, `stars`, `rest`, `rolloff`, `holdNoise`, `binnedRest`, `fullSizeOnly` and
/// [`seiza_model_output_version`]. An image with too few stars to measure a
/// PSF from is refused, and so is an `out` that overlaps `data`. Where only
/// the binned image has too few, the channel is sharpened at full size alone.
///
/// # Safety
/// `model` must be a live [`SeizaSharpenModel`] no other thread is using,
/// `data` must point to `data_length` floats and `out` to `out_length` writable
/// floats, and the two must not overlap. `options_json` must be null or a
/// NUL-terminated string. `progress` may be null, and is passed `context`.
/// `cancel` must be null or a live [`SeizaCancelSignal`] retained until this
/// call returns. When non-null, `error_out` must point to writable storage for
/// one pointer.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn seiza_sharpen_model_sharpen(
    model: *mut SeizaSharpenModel,
    data: *const f32,
    data_length: usize,
    width: usize,
    height: usize,
    channels: usize,
    options_json: *const c_char,
    out: *mut f32,
    out_length: usize,
    progress: SeizaModelProgressCallback,
    cancel: *const SeizaCancelSignal,
    context: *mut c_void,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let model = unsafe { model.as_mut() }.ok_or("model is required")?;
        if out_length != data_length {
            return Err(format!(
                "output has {out_length} floats; expected {data_length}"
            ));
        }
        // The image is read while the output is written, so the two may not
        // share memory: refused before either slice is made.
        if overlapping(data, out, data_length) {
            return Err("the output overlaps the image; give it a buffer of its own".to_string());
        }
        let data = unsafe { required_f32_slice(data, data_length, "image")? };
        let view =
            ImageView::new(data, width, height, channels).map_err(|error| error.to_string())?;
        let out = unsafe { required_f32_slice_mut(out, out_length, "output")? };
        let request = SharpenRequest::parse(options_json)?;
        if request.region.is_some() {
            return Err("region is only available for file sharpening".to_owned());
        }
        let result = with_sharpen_options(&request, progress, cancel, context, |options| {
            model.model.sharpen(view, options)
        })
        .map_err(|error| error.to_string())?;
        let report_json = serde_json::to_string(&SharpenReportResponse::from(&result.report))
            .map_err(|error| error.to_string())?;
        out.copy_from_slice(result.image());
        CString::new(report_json)
            .map(CString::into_raw)
            .map_err(|error| error.to_string())
    })
    .unwrap_or(ptr::null_mut())
}

/// Whether `length` floats at `first` and `length` at `second` share any
/// memory, from their addresses alone. A null pointer shares none, and is
/// refused as missing instead.
fn overlapping(first: *const f32, second: *const f32, length: usize) -> bool {
    if first.is_null() || second.is_null() {
        return false;
    }
    let bytes = length.saturating_mul(size_of::<f32>());
    let (first, second) = (first as usize, second as usize);
    bytes > 0 && first < second.saturating_add(bytes) && second < first.saturating_add(bytes)
}

/// Run `run` with what a sharpening is asked for, and the caller's progress
/// callback and cancel signal.
fn with_sharpen_options<T>(
    request: &SharpenRequest,
    progress: SeizaModelProgressCallback,
    cancel: *const SeizaCancelSignal,
    context: *mut c_void,
    run: impl FnOnce(&SharpenOptions<'_>) -> T,
) -> T {
    // Held as integers so that the closures are `Sync`: the core calls them
    // only on this thread.
    let context = context as usize;
    let signal = cancel as usize;
    let report = |step: Progress| {
        if let Some(callback) = progress {
            let Progress {
                channel,
                channels,
                tile,
                tiles,
            } = step;
            unsafe { callback(channel, channels, tile, tiles, context as *mut c_void) };
        }
    };
    let stop = || {
        unsafe { (signal as *const SeizaCancelSignal).as_ref() }
            .is_some_and(|signal| signal.cancelled.load(Ordering::Relaxed))
    };
    run(&SharpenOptions {
        stars: request.stars,
        rest: request.rest,
        rolloff: request.rolloff,
        hold_noise: request.hold_noise,
        binned_rest: request.binned_rest,
        full_size_only: request.full_size_only,
        progress: Some(&report),
        cancel: Some(&stop),
    })
}

#[unsafe(no_mangle)]
/// Sharpen a full linear FITS or XISF file and write the result as linear
/// 32-bit FITS, with the input's geometry and cards that say what ran.
/// `options_json` and the report returned, which the caller frees with
/// `seiza_string_free`, are as [`seiza_sharpen_model_sharpen`] takes and gives
/// them. The file call also accepts `region`, an object with zero-based
/// `x`, `y`, `width` and `height`. The model measures the whole field and
/// runs the tiles needed for the rectangle. Other pixels stay unchanged
/// in the full-size preview, marked `MDPREV` in the output header.
///
/// # Safety
/// `model` must be a live [`SeizaSharpenModel`] no other thread is using.
/// `input` and `output` must be NUL-terminated paths, and `options_json` null
/// or a NUL-terminated string. `progress`, `cancel`, `context` and `error_out`
/// follow [`seiza_sharpen_model_sharpen`].
pub unsafe extern "C" fn seiza_sharpen_model_sharpen_file(
    model: *mut SeizaSharpenModel,
    input: *const c_char,
    output: *const c_char,
    options_json: *const c_char,
    progress: SeizaModelProgressCallback,
    cancel: *const SeizaCancelSignal,
    context: *mut c_void,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let model = unsafe { model.as_mut() }.ok_or("model is required")?;
        let input = required_path(input, "input path")?;
        let output = required_path(output, "output path")?;
        let request = SharpenRequest::parse(options_json)?;
        let image = RestorationImage::open(&input, RestorationArea::Full)
            .map_err(|error| error.to_string())?;
        let result =
            with_sharpen_options(
                &request,
                progress,
                cancel,
                context,
                |options| match request.region {
                    Some(region) => image.sharpen_region(&mut model.model, options, region),
                    None => image.sharpen(&mut model.model, options),
                },
            )
            .map_err(|error| error.to_string())?;
        result
            .write_linear(&output)
            .map_err(|error| error.to_string())?;
        owned_json(&SharpenReportResponse::from(result.report()))
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// Release an open sharpening model.
///
/// # Safety
/// `model` must be null or a pointer from [`seiza_sharpen_model_open`] that has
/// not already been freed.
pub unsafe extern "C" fn seiza_sharpen_model_free(model: *mut SeizaSharpenModel) {
    if !model.is_null() {
        unsafe { drop(Box::from_raw(model)) };
    }
}

#[unsafe(no_mangle)]
/// Open a star-removal model.
///
/// `model` names an installed model or a bundle's directory; null means the one
/// installed starless model. `options_json` is as [`seiza_noise_model_open`]
/// takes it. Release the result with [`seiza_starless_model_free`].
///
/// # Safety
/// `model` and `options_json` must be null or NUL-terminated strings. When
/// non-null, `error_out` must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_starless_model_open(
    model: *const c_char,
    options_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut SeizaStarlessModel {
    clear_error(error_out);
    ffi_result(error_out, || {
        let chosen = if model.is_null() {
            None
        } else {
            Some(required_str(model, "model")?)
        };
        let request = ModelOpenRequest::parse(options_json)?;
        let options = request.options()?;
        let bundle = store_at(request.store.clone())?
            .resolve(chosen.as_deref(), Task::Starless)
            .map_err(|error| error.to_string())?;
        let backend = match request.backend.as_deref() {
            Some(word) => word.parse::<Backend>().map_err(|error| error.to_string())?,
            None => Backend::detect(&bundle, &options).map_err(|error| error.to_string())?,
        };
        let model =
            StarlessModel::open(&bundle, backend, &options).map_err(|error| error.to_string())?;
        Ok(Box::into_raw(Box::new(SeizaStarlessModel { model })))
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// The backend an open star-removal model runs on, as a string the caller
/// frees with `seiza_string_free`.
///
/// # Safety
/// `model` must be a live [`SeizaStarlessModel`]. When non-null, `error_out`
/// must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_starless_model_backend(
    model: *const SeizaStarlessModel,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let model = unsafe { model.as_ref() }.ok_or("model is required")?;
        CString::new(model.model.backend().to_string())
            .map(CString::into_raw)
            .map_err(|error| error.to_string())
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// The side of the tiles an open star-removal model runs.
///
/// # Safety
/// `model` must be null or a live [`SeizaStarlessModel`].
pub unsafe extern "C" fn seiza_starless_model_tile(model: *const SeizaStarlessModel) -> usize {
    unsafe { model.as_ref() }.map_or(0, |model| model.model.tiling().tile)
}

/// `length` floats at `data`, read as one catalogue fit's plane for each
/// channel of an interleaved image.
fn channel_planes(data: &[f32], channels: usize) -> Vec<Vec<f32>> {
    (0..channels)
        .map(|channel| {
            data.iter()
                .skip(channel)
                .step_by(channels)
                .copied()
                .collect()
        })
        .collect()
}

#[unsafe(no_mangle)]
/// Take the stars out of an image: a linear stack from any stacker, NaN where
/// nothing covers a pixel, with the catalogue's `stars` over it listed at
/// their places in its pixels (`magnitude` in any one band: only differences
/// count), or none. Samples are row-major with channels interleaved. Each
/// channel runs alone: its PSF field is measured, the catalogue stars a first
/// fit shows are taken out with the detector's stars the catalogue lacks (the
/// detector's alone where no catalogue star falls on the image), less the
/// sources of `galaxies` that are their own, and a model that heals a
/// catalogue fit reads one the run makes of them (no halo taken about a star
/// within one of `galaxies`). Where [`seiza_starless_kept`] moves the galaxies
/// out, one larger than the model sees is moved as one piece by its outline
/// among `galaxies`. The whole image is read
/// about one level and scale, its median and its noise map's, so tiles do
/// not show where they meet. An image with too few stars to measure a PSF is
/// refused.
///
/// A caller that made the fit itself gives it as `fit_starless` (the image
/// less the fitted stars) and `fit_model` (the fitted stars), each laid out
/// as `data` is, with `stars` the stars it took out, which are then marked as
/// they are given. A comet stack's `track`, when non-null, marks each of
/// `stars` along it and fits nothing: give the catalogue's every star whose
/// track crosses the image, on it or off it, and no PSF is measured. Release
/// the result with [`seiza_starless_free`]; its
/// outputs are made at any shares by [`seiza_starless_kept`], with no second
/// inference.
///
/// # Safety
/// `model` must be a live [`SeizaStarlessModel`] no other thread is using;
/// `data`, and `fit_starless` and `fit_model` when non-null, must each point to
/// `data_length` floats; `stars` must point to `star_count` stars, or be null
/// when it is 0, and `galaxies` to `galaxy_count` ellipses, or be null when it
/// is 0. `track` must be null or point to one track. `progress` may be null,
/// and is passed `context`. `cancel` must be null
/// or a live [`SeizaCancelSignal`] retained until this call returns. When
/// non-null, `error_out` must point to writable storage for one pointer.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn seiza_starless_model_remove_stars(
    model: *mut SeizaStarlessModel,
    data: *const f32,
    data_length: usize,
    width: usize,
    height: usize,
    channels: usize,
    stars: *const SeizaPsfCatalogueStar,
    star_count: usize,
    galaxies: *const SeizaGalaxyEllipse,
    galaxy_count: usize,
    fit_starless: *const f32,
    fit_model: *const f32,
    track: *const SeizaStarTrack,
    progress: SeizaModelProgressCallback,
    cancel: *const SeizaCancelSignal,
    context: *mut c_void,
    error_out: *mut *mut c_char,
) -> *mut SeizaStarless {
    clear_error(error_out);
    ffi_result(error_out, || {
        let model = unsafe { model.as_mut() }.ok_or("model is required")?;
        let data = unsafe { required_f32_slice(data, data_length, "image")? };
        let view =
            ImageView::new(data, width, height, channels).map_err(|error| error.to_string())?;
        let stars: Vec<CatalogueStar> = if star_count == 0 {
            Vec::new()
        } else if stars.is_null() {
            return Err("stars is required when star_count is not 0".to_string());
        } else {
            unsafe { std::slice::from_raw_parts(stars, star_count) }
                .iter()
                .map(|star| CatalogueStar {
                    x: star.x,
                    y: star.y,
                    magnitude: star.magnitude,
                })
                .collect()
        };
        let galaxies: Vec<GalaxyEllipse> = if galaxy_count == 0 {
            Vec::new()
        } else if galaxies.is_null() {
            return Err("galaxies is required when galaxy_count is not 0".to_string());
        } else {
            unsafe { std::slice::from_raw_parts(galaxies, galaxy_count) }
                .iter()
                .map(|&galaxy| galaxy.into())
                .collect()
        };
        let fit = match (fit_starless.is_null(), fit_model.is_null()) {
            (true, true) => None,
            (false, false) => {
                let starless =
                    unsafe { required_f32_slice(fit_starless, data_length, "fit starless")? };
                let fitted = unsafe { required_f32_slice(fit_model, data_length, "fit model")? };
                Some(
                    channel_planes(starless, channels)
                        .into_iter()
                        .zip(channel_planes(fitted, channels))
                        .map(|(starless, model)| StarlessFit { starless, model })
                        .collect::<Vec<_>>(),
                )
            }
            _ => return Err("give the fit's starless estimate and its model together".to_string()),
        };
        let track = unsafe { track.as_ref() }.map(|&track| StarTrack::from(track));
        let result = with_starless_options(
            &galaxies,
            fit.as_deref(),
            track,
            progress,
            cancel,
            context,
            |options| model.model.remove_stars(view, &stars, options),
        )
        .map_err(|error| error.to_string())?;
        let report_json = serde_json::to_string(&StarlessReportResponse::from(&result.report))
            .map_err(|error| error.to_string())?;
        let report_json = CString::new(report_json).map_err(|error| error.to_string())?;
        Ok(Box::into_raw(Box::new(SeizaStarless {
            result,
            report_json,
        })))
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// What a star removal of the linear FITS or XISF file `input` takes out, as
/// the models were trained with, for [`seiza_starless_model_remove_stars`]:
/// `stars`, each `[x, y, magnitude]` in its pixels; `galaxies`, each with
/// `x`, `y`, `semiMajor`, `semiMinor` and `angleDeg`, as
/// [`SeizaGalaxyEllipse`] lays them out; `track`, null or as
/// [`SeizaStarTrack`] lays it out; and `notes`, sentences on where the inputs
/// fall short, for the host to show its user.
///
/// The stars are the catalogue's over the TAN plate solution in the file's
/// headers: every star within the field's half diagonal, and a twentieth
/// more, that falls on the image or within a comet track's reach of it. The
/// galaxies are the object catalogue's. A comet stack's track comes from the
/// cards `seiza stack --comet` writes. `sources_json` is null or may give
/// `stars` (`[x, y, magnitude]` each, in place of the catalogue's),
/// `starData` (the star catalogue) and `objects` (the object catalogue's
/// directory), each the installed one when left out, and a comet's
/// `nucleus` (`[x, y]`) and `cometPath` (`[x1, y1, x2, y2]`), in place of its
/// cards. An image with no solution and no `stars` gives none, with a note:
/// the run then takes out its detector's. The file is read whole, as
/// [`seiza_starless_model_remove_stars_file`] reads it. Free the result with
/// `seiza_string_free`.
///
/// # Safety
/// `input` must be a NUL-terminated path, and `sources_json` null or a
/// NUL-terminated string. When non-null, `error_out` must point to writable
/// storage for one pointer.
pub unsafe extern "C" fn seiza_starless_inputs_json(
    input: *const c_char,
    sources_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let input = required_path(input, "input path")?;
        let sources = StarlessSourcesRequest::parse(sources_json)?;
        let image = RestorationImage::open(&input, RestorationArea::Full)
            .map_err(|error| error.to_string())?;
        let inputs = sources.inputs(&image)?;
        owned_json(&StarlessInputsResponse::from(&inputs))
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// Take the stars out of a whole linear FITS or XISF file and write the
/// outputs as linear 32-bit FITS, with the input's geometry and cards that
/// say what ran and which output each is. `request_json` gives `outputs`:
/// `starless` (required), and `stars`, `spikes` and `galaxies`, each written
/// only when given; `kept`, the shares of the `halos` and `galaxies` kept in
/// the starless image, as [`seiza_starless_kept`] takes them; and `sources`,
/// as [`seiza_starless_inputs_json`] takes them. The run takes out what
/// [`seiza_starless_inputs_json`] finds.
///
/// An optional `region` with zero-based `x`, `y`, `width` and `height` previews
/// the rectangle in place. Each full-size FITS is marked `MDPREV` and shows
/// the input outside the rectangle. Only the rectangle is a layer split.
/// Measurements use the whole field. Separating galaxies also needs all tiles.
///
/// Returns `report`, what ran, as [`seiza_starless_report_json`] gives it;
/// `halosKept` and `galaxiesKept`, the shares written; and `notes`, as
/// [`seiza_starless_inputs_json`] gives them. Free it with
/// `seiza_string_free`.
///
/// # Safety
/// `model` must be a live [`SeizaStarlessModel`] no other thread is using.
/// `input` must be a NUL-terminated path and `request_json` a NUL-terminated
/// string. `progress`, `cancel`, `context` and `error_out` follow
/// [`seiza_starless_model_remove_stars`].
pub unsafe extern "C" fn seiza_starless_model_remove_stars_file(
    model: *mut SeizaStarlessModel,
    input: *const c_char,
    request_json: *const c_char,
    progress: SeizaModelProgressCallback,
    cancel: *const SeizaCancelSignal,
    context: *mut c_void,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let model = unsafe { model.as_mut() }.ok_or("model is required")?;
        let input = required_path(input, "input path")?;
        let request = required_str(request_json, "star removal request")?;
        let request: StarlessFileRequest = serde_json::from_str(&request)
            .map_err(|error| format!("invalid star removal request: {error}"))?;
        let image = RestorationImage::open(&input, RestorationArea::Full)
            .map_err(|error| error.to_string())?;
        let inputs = request.sources.inputs(&image)?;
        let result = with_starless_options(
            &inputs.galaxies,
            None,
            inputs.track,
            progress,
            cancel,
            context,
            |options| match request.region {
                Some(region) => image.remove_stars_region(
                    &mut model.model,
                    &inputs.stars,
                    options,
                    region,
                    request.kept.galaxies,
                ),
                None => image.remove_stars(&mut model.model, &inputs.stars, options),
            },
        )
        .map_err(|error| error.to_string())?;
        let own = result.starless().default_shares();
        let shares = KeptShares {
            halos: request.kept.halos.unwrap_or(own.halos),
            galaxies: request.kept.galaxies.unwrap_or(own.galaxies),
        };
        let outputs = &request.outputs;
        result
            .write_linear(
                &StarlessFiles {
                    starless: &outputs.starless,
                    stars: outputs.stars.as_deref(),
                    spikes: outputs.spikes.as_deref(),
                    galaxies: outputs.galaxies.as_deref(),
                },
                &shares,
            )
            .map_err(|error| error.to_string())?;
        owned_json(&StarlessFileResponse {
            report: StarlessReportResponse::from(result.report()),
            halos_kept: shares.halos,
            galaxies_kept: shares.galaxies,
            notes: inputs.notes.iter().map(ToString::to_string).collect(),
        })
    })
    .unwrap_or(ptr::null_mut())
}

/// Run `run` with the galaxies, fit and track given, and the caller's
/// progress callback and cancel signal.
fn with_starless_options<T>(
    galaxies: &[GalaxyEllipse],
    fit: Option<&[StarlessFit]>,
    track: Option<StarTrack>,
    progress: SeizaModelProgressCallback,
    cancel: *const SeizaCancelSignal,
    context: *mut c_void,
    run: impl FnOnce(&StarlessOptions<'_>) -> T,
) -> T {
    with_inference_options(progress, cancel, context, |options| {
        run(&StarlessOptions {
            galaxies,
            fit,
            track,
            progress: options.progress,
            cancel: options.cancel,
        })
    })
}

#[unsafe(no_mangle)]
/// Write a star removal's outputs, laid out as the image given was, with the
/// shares of the halos and galaxies `options_json` names kept in the starless
/// image: null, or `halos` and `galaxies`, each 0 to 1 and the model's own
/// when left out. `starless_out` takes the image without its stars,
/// `stars_out` the stars' cores and wings and the share of the halos not kept,
/// `spikes_out` the diffraction spikes, and `galaxies_out` the share of the
/// galaxies not kept; the four add back to the image. Any may be null, and is
/// then not written. It costs no inference. A galaxy larger than the model
/// sees is moved as one piece, where its outline was given to
/// [`seiza_starless_model_remove_stars`] and the sky about it shows, or stays
/// in the starless image whole; keeping every galaxy costs nothing.
///
/// # Safety
/// `starless` must be a live [`SeizaStarless`]; `options_json` null or a
/// NUL-terminated string; each non-null output must point to `out_length`
/// writable floats, as many as the image given, none overlapping another. When
/// non-null, `error_out` must point to writable storage for one pointer.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn seiza_starless_kept(
    starless: *const SeizaStarless,
    options_json: *const c_char,
    starless_out: *mut f32,
    stars_out: *mut f32,
    spikes_out: *mut f32,
    galaxies_out: *mut f32,
    out_length: usize,
    error_out: *mut *mut c_char,
) -> bool {
    clear_error(error_out);
    ffi_result(error_out, || {
        let starless = unsafe { starless.as_ref() }.ok_or("starless is required")?;
        let result = &starless.result;
        let expected = result.width() * result.height() * result.channels();
        if out_length != expected {
            return Err(format!(
                "outputs have {out_length} floats; expected {expected}"
            ));
        }
        let request = StarlessKeptRequest::parse(options_json)?;
        let own = result.default_shares();
        let shares = KeptShares {
            halos: request.halos.unwrap_or(own.halos),
            galaxies: request.galaxies.unwrap_or(own.galaxies),
        };
        let layers = result.kept(&shares).map_err(|error| error.to_string())?;
        for (out, made, what) in [
            (starless_out, &layers.starless, "starless output"),
            (stars_out, &layers.stars, "stars output"),
            (spikes_out, &layers.spikes, "spikes output"),
            (galaxies_out, &layers.galaxies, "galaxies output"),
        ] {
            if out.is_null() {
                continue;
            }
            let out = unsafe { required_f32_slice_mut(out, out_length, what)? };
            out.copy_from_slice(made);
        }
        Ok(true)
    })
    .unwrap_or(false)
}

#[unsafe(no_mangle)]
/// What ran, as JSON lent until the result is freed: `model`, `sha256` (the
/// graph's), `cardSha256`, `backend`, `precision`, `tile`, `layers` (what the
/// model gives beside the starless image: `halos`, `spikes`, `galaxies`),
/// `readsFit` (whether it read the catalogue fit), and `channels`, each with
/// the `level` and `scale` it was read about, how many `stars` were taken
/// out, and `fit`: null where the caller gave the fit, or how the run listed
/// and fitted the stars, `listed` (the catalogue's stars on the image),
/// `shown` (of them, those taken out), `galaxySources` (those left as a
/// galaxy's own), `detected` (the detector's stars added), `refined` (the
/// places refined), `winged` (the stars carried past their stamps),
/// `haloed` (the stars whose halos were measured past their wings),
/// `psfMiss` (whether the field's miss was taken out), `fwhmPx` (the PSF's
/// FWHM at the middle, or null), `clipLevel` (or null) and `globalField`
/// (whether one PSF stood for the whole image). A host keys cached results
/// on `cardSha256`, `backend`, `precision`, the stars, galaxies and fit
/// given, and [`seiza_model_output_version`].
///
/// # Safety
/// `starless` must be null or a live [`SeizaStarless`].
pub unsafe extern "C" fn seiza_starless_report_json(
    starless: *const SeizaStarless,
) -> *const c_char {
    unsafe { starless.as_ref() }.map_or(ptr::null(), |starless| starless.report_json.as_ptr())
}

#[unsafe(no_mangle)]
/// Release a star removal's result.
///
/// # Safety
/// `starless` must be null or a pointer from
/// [`seiza_starless_model_remove_stars`] that has not already been freed.
pub unsafe extern "C" fn seiza_starless_free(starless: *mut SeizaStarless) {
    if !starless.is_null() {
        unsafe { drop(Box::from_raw(starless)) };
    }
}

#[unsafe(no_mangle)]
/// Release an open star-removal model.
///
/// # Safety
/// `model` must be null or a pointer from [`seiza_starless_model_open`] that
/// has not already been freed.
pub unsafe extern "C" fn seiza_starless_model_free(model: *mut SeizaStarlessModel) {
    if !model.is_null() {
        unsafe { drop(Box::from_raw(model)) };
    }
}

#[unsafe(no_mangle)]
/// Which ONNX Runtime this process loaded and which backends run here, as JSON
/// the caller frees with `seiza_string_free`: `runtime`, with its `path` and
/// `version`, or null when no library was found; and `backends`, each with
/// `backend`, `unavailable`, the reason it cannot run or null, and `automatic`,
/// whether a model picks it unasked. `options_json` may be null, or hold
/// `library`.
///
/// # Safety
/// `options_json` must be null or a NUL-terminated string. When non-null,
/// `error_out` must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_model_backends_json(
    options_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let options = ModelOpenRequest::parse(options_json)?.options()?;
        let runtime = runtime_info(&options)
            .ok()
            .map(|info| ModelRuntimeResponse {
                path: info.path,
                version: info.version,
            });
        let backends = Backend::available(&options)
            .into_iter()
            .map(|status| ModelBackendResponse {
                backend: status.backend.to_string(),
                unavailable: status.unavailable,
                automatic: status.automatic,
            })
            .collect();
        owned_json(&ModelBackendsResponse { runtime, backends })
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// The installed models, as a JSON array the caller frees with
/// `seiza_string_free`, each with `name`, `path`, `task` (`denoise` or
/// `sharpen`), `cardSha256`, `noiseMap`, `holes` (as
/// [`seiza_denoised_report_json`] gives them), `sharpen` and `precisions`.
/// `sharpen` is null for a noise model; for a sharpening model it holds
/// `stars` and `rest`, the shares a run takes when told none, `floorPx`, the
/// narrowest in pixels a star is asked to be, `sharpest`, the sharpest share
/// the model was trained to be asked for, and, for a card with a scaled pass,
/// `scaledPx`, the stars' width an image is binned toward, and `binnedRest`,
/// the share asked of the rest there when told none (both null without one).
/// `store` may be null for the default store.
///
/// # Safety
/// `store` must be null or a NUL-terminated string. When non-null, `error_out`
/// must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_model_list_json(
    store: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let models = store_at(optional_path(store)?)?
            .list()
            .map_err(|error| error.to_string())?;
        let models: Vec<InstalledModelResponse> = models.iter().map(Into::into).collect();
        owned_json(&models)
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// Install the bundle at `source`, once its graphs match its card, replacing
/// any model of its name. Returns the model as [`seiza_model_list_json`]
/// describes it, as JSON the caller frees with `seiza_string_free`.
///
/// # Safety
/// `source` must be a NUL-terminated string and `store` null or one. When
/// non-null, `error_out` must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_model_install_json(
    source: *const c_char,
    store: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let source = required_path(source, "source")?;
        let bundle = store_at(optional_path(store)?)?
            .install(source)
            .map_err(|error| error.to_string())?;
        owned_json(&InstalledModelResponse::from(&bundle))
    })
    .unwrap_or(ptr::null_mut())
}

/// Where a hosted model is fetched from. Both fields may be left out.
#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields, default)]
struct ModelDownloadRequest {
    base_url: Option<String>,
    cache_dir: Option<PathBuf>,
}

impl ModelDownloadRequest {
    fn parse(json: *const c_char) -> Result<Self, String> {
        if json.is_null() {
            return Ok(Self::default());
        }
        let json = required_str(json, "download options")?;
        if json.is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_str(&json).map_err(|error| format!("invalid download options: {error}"))
    }

    fn manager(self) -> Result<ModelManager, String> {
        let mut builder = ModelManager::builder().policy(CachePolicy::ForceRefresh);
        if let Some(base_url) = self.base_url {
            builder = builder.base_url(base_url);
        }
        if let Some(cache_dir) = self.cache_dir {
            builder = builder.cache_dir(cache_dir);
        }
        builder.build().map_err(|error| error.to_string())
    }
}

/// Fetch and validate the hosted model catalog without downloading any graph.
/// The result is JSON owned by the caller. Release it with seiza_string_free.
///
/// # Safety
/// The options are null or a NUL-terminated string; error_out is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_model_catalog_json(
    options_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let manager = ModelDownloadRequest::parse(options_json)?.manager()?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| error.to_string())?;
        let catalog = runtime
            .block_on(manager.manifest())
            .map_err(|error| error.to_string())?;
        owned_json(&catalog)
    })
    .unwrap_or(ptr::null_mut())
}

/// Told of each step of a model download, on the downloading thread: one
/// event as JSON, valid only for the duration of the call, and the caller's
/// context. The event's kind is under `event` (`fetching-manifest`,
/// `using-cached-manifest`, `cache-hit`, `download-started`,
/// `download-progress`, `download-complete`, `installing`, `verifying`,
/// `install-complete`), beside its fields: a transfer's `name`, `downloaded`
/// and `total` bytes on the wire, and `written` bytes once decompressed.
pub type SeizaModelDownloadProgressCallback =
    Option<unsafe extern "C" fn(*const c_char, *mut c_void)>;

/// Return the verified installed CPU runtime as `{version, library}`, or JSON
/// null when missing or damaged. Does not download or load a library. The
/// returned JSON is released with `seiza_string_free`.
///
/// # Safety
/// `directory` is a NUL-terminated path; `error_out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_onnxruntime_installed_json(
    directory: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let installer = OnnxRuntimeInstaller::new(required_path(directory, "runtime directory")?)
            .map_err(|error| error.to_string())?;
        owned_json(&installer.installed().map_err(|error| error.to_string())?)
    })
    .unwrap_or(ptr::null_mut())
}

/// Download and install the pinned CPU runtime, including the Windows CRT.
/// Uses verified mirrors and atomic installation, and returns `{version,
/// library}`. Never loads the library or changes the selected backend.
/// Existing valid files work offline. Run off the UI thread, outside Tokio.
/// `progress` receives the same events as model downloads; `cancel` can stop
/// transfer and extraction before publication. Free JSON with seiza_string_free.
///
/// # Safety
/// `directory` is a NUL-terminated path. `cancel` is null or a live signal held
/// until return. `context` is passed to `progress`; `error_out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_onnxruntime_install_json(
    directory: *const c_char,
    progress: SeizaModelDownloadProgressCallback,
    cancel: *const SeizaCancelSignal,
    context: *mut c_void,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let installer = OnnxRuntimeInstaller::new(required_path(directory, "runtime directory")?)
            .map_err(|error| error.to_string())?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| error.to_string())?;
        let report = |event: DownloadEvent| {
            let Some(callback) = progress else { return };
            let Ok(json) = serde_json::to_string(&event) else {
                return;
            };
            let Ok(json) = CString::new(json) else { return };
            unsafe { callback(json.as_ptr(), context) };
        };
        let stop = || {
            unsafe { cancel.as_ref() }
                .is_some_and(|signal| signal.cancelled.load(Ordering::Relaxed))
        };
        let installed = runtime
            .block_on(installer.install(report, stop))
            .map_err(|error| error.to_string())?;
        owned_json(&installed)
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// Download the model `name` that Seiza's hosted manifest offers, or with
/// `name` null the latest noise model it names, and install it, replacing any
/// model of its name, once its card matches the manifest and its graphs match
/// its card. Returns the model as [`seiza_model_list_json`] describes it, as
/// JSON the caller frees with `seiza_string_free`. `store` may be null for the
/// default store. `options_json` may be null, or hold `baseUrl`, another copy
/// of the hosted models, and `cacheDir`, where downloads are kept. `progress`,
/// when non-null, hears each step as [`SeizaModelDownloadProgressCallback`]
/// describes.
///
/// The call is synchronous and must run off the UI thread. It builds its own
/// Tokio runtime, so it must not be called from a thread already inside one;
/// doing so panics, which this call catches and returns through `error_out`.
///
/// # Safety
/// `name`, `store` and `options_json` must be null or NUL-terminated strings.
/// `context` is passed through untouched to `progress`. When non-null,
/// `error_out` must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_model_download_json(
    name: *const c_char,
    store: *const c_char,
    options_json: *const c_char,
    progress: SeizaModelDownloadProgressCallback,
    context: *mut c_void,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let name = if name.is_null() {
            None
        } else {
            Some(required_str(name, "name")?)
        };
        let model = match &name {
            Some(name) => Published::Named(name),
            None => Published::Latest(Task::Denoise),
        };
        let store = store_at(optional_path(store)?)?;
        let manager = ModelDownloadRequest::parse(options_json)?.manager()?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| format!("failed to start the model download runtime: {error}"))?;
        let context = context as usize;
        let report = move |event: DownloadEvent| {
            let Some(callback) = progress else { return };
            let Ok(json) = serde_json::to_string(&event) else {
                return;
            };
            let Ok(json) = CString::new(json) else { return };
            unsafe { callback(json.as_ptr(), context as *mut c_void) };
        };
        let bundle = runtime
            .block_on(store.download(&manager, model, report))
            .map_err(|error| error.to_string())?;
        owned_json(&InstalledModelResponse::from(&bundle))
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// Check models' graphs, and a sharpening model's encoder, against their
/// cards. `model` names an installed model or a bundle's directory; null
/// checks every installed model, noise and sharpening alike, and is true when
/// none is installed. The first that does not match is the error. `store` may
/// be null for the default store.
///
/// # Safety
/// `model` and `store` must be null or NUL-terminated strings. When non-null,
/// `error_out` must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_model_verify(
    model: *const c_char,
    store: *const c_char,
    error_out: *mut *mut c_char,
) -> bool {
    clear_error(error_out);
    ffi_result(error_out, || {
        let chosen = if model.is_null() {
            None
        } else {
            Some(required_str(model, "model")?)
        };
        store_at(optional_path(store)?)?
            .verify(chosen.as_deref())
            .map_err(|error| error.to_string())?;
        Ok(true)
    })
    .unwrap_or(false)
}

#[unsafe(no_mangle)]
/// Delete the installed model named `name`. `store` may be null for the default
/// store.
///
/// # Safety
/// `name` must be a NUL-terminated string and `store` null or one. When
/// non-null, `error_out` must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_model_remove(
    name: *const c_char,
    store: *const c_char,
    error_out: *mut *mut c_char,
) -> bool {
    clear_error(error_out);
    ffi_result(error_out, || {
        let name = required_str(name, "name")?;
        store_at(optional_path(store)?)?
            .remove(&name)
            .map_err(|error| error.to_string())?;
        Ok(true)
    })
    .unwrap_or(false)
}

#[unsafe(no_mangle)]
/// The version of `seiza-model` whose output this build reproduces, a static
/// string a host keys cached results on.
pub extern "C" fn seiza_model_output_version() -> *const c_char {
    static VERSION: std::sync::OnceLock<CString> = std::sync::OnceLock::new();
    VERSION
        .get_or_init(|| CString::new(seiza_model::OUTPUT_VERSION).unwrap_or_default())
        .as_ptr()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::ffi::CStr;
    use std::path::Path;

    /// Read and free a string the C ABI handed over.
    fn taken(value: *mut c_char) -> String {
        let text = unsafe { CStr::from_ptr(value) }
            .to_str()
            .unwrap()
            .to_string();
        unsafe { crate::seiza_string_free(value) };
        text
    }

    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../seiza-model/tests/fixtures")
    }

    #[test]
    fn runtime_install_status_and_cancellation_do_not_download() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("runtime");
        let path = text(&target);
        let mut error = ptr::null_mut();
        unsafe {
            let status = seiza_onnxruntime_installed_json(path.as_ptr(), &mut error);
            assert!(error.is_null());
            assert!(!status.is_null());
            assert_eq!(taken(status), "null");
            let signal = crate::seiza_cancel_signal_create();
            crate::seiza_cancel_signal_cancel(signal);
            let result = seiza_onnxruntime_install_json(
                path.as_ptr(),
                None,
                signal,
                ptr::null_mut(),
                &mut error,
            );
            assert!(result.is_null());
            assert!(taken(error).contains("cancelled"));
            crate::seiza_cancel_signal_free(signal);
        }
        assert!(!target.exists());
    }

    fn text(path: &Path) -> CString {
        CString::new(path.to_str().unwrap()).unwrap()
    }

    fn image() -> Vec<f32> {
        let bytes = std::fs::read(fixtures().join("image.f32")).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    }

    #[test]
    fn the_output_version_is_the_crate_s_own() {
        let version = unsafe { CStr::from_ptr(seiza_model_output_version()) };
        assert_eq!(version.to_str().unwrap(), seiza_model::OUTPUT_VERSION);
    }

    #[test]
    fn a_model_installs_verifies_lists_and_goes() {
        let temp = tempfile::tempdir().unwrap();
        let store = text(&temp.path().join("store"));
        let source = text(&fixtures().join("tiny"));
        let name = CString::new("noise-tiny").unwrap();
        let mut error = ptr::null_mut();
        unsafe {
            let installed = seiza_model_install_json(source.as_ptr(), store.as_ptr(), &mut error);
            assert!(error.is_null());
            let installed: Value = serde_json::from_str(&taken(installed)).unwrap();
            assert_eq!(installed["name"], "noise-tiny");
            assert_eq!(installed["noiseMap"], "constant");
            assert_eq!(installed["cardSha256"].as_str().unwrap().len(), 64);
            assert!(
                installed["holes"].is_null(),
                "the tiny model's card has no guard"
            );

            let listed = seiza_model_list_json(store.as_ptr(), &mut error);
            let listed: Value = serde_json::from_str(&taken(listed)).unwrap();
            assert_eq!(listed.as_array().unwrap().len(), 1);
            assert_eq!(listed[0]["precisions"], serde_json::json!(["f32", "f16"]));

            assert!(seiza_model_verify(
                name.as_ptr(),
                store.as_ptr(),
                &mut error
            ));
            assert!(seiza_model_verify(ptr::null(), store.as_ptr(), &mut error));
            assert!(seiza_model_remove(
                name.as_ptr(),
                store.as_ptr(),
                &mut error
            ));
            assert!(!seiza_model_remove(
                name.as_ptr(),
                store.as_ptr(),
                &mut error
            ));
            assert!(!error.is_null(), "a second removal is an error");
            assert!(taken(error).contains("noise-tiny"));
        }
    }

    #[test]
    fn verifying_with_no_name_checks_every_installed_model() {
        let temp = tempfile::tempdir().unwrap();
        let store = text(&temp.path().join("store"));
        let mut error = ptr::null_mut();
        unsafe {
            assert!(
                seiza_model_verify(ptr::null(), store.as_ptr(), &mut error),
                "an empty store has nothing to check"
            );
            assert!(error.is_null());

            // A sharpening model alone, then one of each.
            for source in [fixtures().join("sharpen/tiny"), fixtures().join("tiny")] {
                let source = text(&source);
                let installed =
                    seiza_model_install_json(source.as_ptr(), store.as_ptr(), &mut error);
                assert!(!installed.is_null() && error.is_null());
                taken(installed);
                assert!(seiza_model_verify(ptr::null(), store.as_ptr(), &mut error));
                assert!(error.is_null());
            }
            let listed = seiza_model_list_json(store.as_ptr(), &mut error);
            let listed: Value = serde_json::from_str(&taken(listed)).unwrap();
            let sharpen = listed
                .as_array()
                .unwrap()
                .iter()
                .find(|model| model["task"] == "sharpen")
                .unwrap();
            assert_eq!(sharpen["sharpen"]["floorPx"], 1.5);
            assert!(
                sharpen["sharpen"]["scaledPx"].is_null()
                    && sharpen["sharpen"]["binnedRest"].is_null(),
                "the tiny card has no scaled pass"
            );

            // The sharpening model is checked too, with no name given.
            let encoder = temp.path().join("store/sharpen-tiny/encoder-f32.onnx");
            std::fs::write(encoder, b"other").unwrap();
            assert!(!seiza_model_verify(ptr::null(), store.as_ptr(), &mut error));
            assert!(taken(error).contains("encoder-f32.onnx"));
            let name = CString::new("noise-tiny").unwrap();
            let mut error = ptr::null_mut();
            assert!(seiza_model_verify(
                name.as_ptr(),
                store.as_ptr(),
                &mut error
            ));
            assert!(error.is_null());
        }
    }

    /// Serve a model manifest offering the tiny fixture model, and its files,
    /// for `requests` requests.
    fn serve_tiny(requests: usize) -> (String, std::thread::JoinHandle<()>) {
        use seiza::downloads::bundle::sha256_hex;
        use seiza::downloads::{HostedModel, ManifestFile, ModelManifest};
        use std::io::{Read, Write};

        let mut routes = Vec::new();
        let mut files = Vec::new();
        for file in ["card.json", "model-f32.onnx", "model-f16.onnx"] {
            let bytes = std::fs::read(fixtures().join("tiny").join(file)).unwrap();
            let sha256 = sha256_hex(&bytes);
            let key = format!("artifacts/{sha256}/{file}");
            files.push(ManifestFile {
                name: file.to_string(),
                key: Some(key.clone()),
                bytes: bytes.len() as u64,
                sha256,
            });
            routes.push((key, bytes));
        }
        let manifest = ModelManifest {
            version: "model-bundle-v1-test".to_string(),
            latest: [("denoise".to_string(), "noise-tiny".to_string())].into(),
            models: vec![HostedModel {
                name: "noise-tiny".to_string(),
                files,
                extras: Vec::new(),
                transports: Vec::new(),
            }],
        };
        routes.push((
            "manifest.json".to_string(),
            serde_json::to_vec(&manifest).unwrap(),
        ));
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..requests {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = [0u8; 4096];
                let read = stream.read(&mut request).unwrap();
                let request = String::from_utf8_lossy(&request[..read]);
                let (_, body) = routes
                    .iter()
                    .find(|(path, _)| request.starts_with(&format!("GET /{path} ")))
                    .unwrap_or_else(|| panic!("unexpected request: {request}"));
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                stream.write_all(body).unwrap();
            }
        });
        (format!("http://{address}"), server)
    }

    #[test]
    fn a_hosted_model_downloads_and_installs() {
        unsafe extern "C" fn record(json: *const c_char, context: *mut c_void) {
            let events = unsafe { &*(context as *const std::sync::Mutex<Vec<Value>>) };
            let json = unsafe { CStr::from_ptr(json) }.to_str().unwrap();
            events
                .lock()
                .unwrap()
                .push(serde_json::from_str(json).unwrap());
        }

        let temp = tempfile::tempdir().unwrap();
        // The manifest and three files, then the manifest again, twice.
        let (url, server) = serve_tiny(6);
        let store = text(&temp.path().join("store"));
        let options = CString::new(
            serde_json::json!({
                "baseUrl": url,
                "cacheDir": temp.path().join("cache"),
            })
            .to_string(),
        )
        .unwrap();
        let name = CString::new("noise-tiny").unwrap();
        let other = CString::new("noise-other").unwrap();
        let events = std::sync::Mutex::new(Vec::<Value>::new());
        let mut error = ptr::null_mut();
        unsafe {
            // No name: the latest noise model the manifest names.
            let installed = seiza_model_download_json(
                ptr::null(),
                store.as_ptr(),
                options.as_ptr(),
                Some(record),
                &events as *const _ as *mut c_void,
                &mut error,
            );
            assert!(error.is_null(), "{}", taken(error));
            let installed: Value = serde_json::from_str(&taken(installed)).unwrap();
            assert_eq!(installed["name"], "noise-tiny");
            assert_eq!(installed["precisions"], serde_json::json!(["f32", "f16"]));
            assert!(seiza_model_verify(
                name.as_ptr(),
                store.as_ptr(),
                &mut error
            ));
            let events = events.into_inner().unwrap();
            let kinds: Vec<&str> = events
                .iter()
                .map(|event| event["event"].as_str().unwrap())
                .collect();
            assert_eq!(kinds.first(), Some(&"fetching-manifest"));
            assert_eq!(kinds.last(), Some(&"install-complete"));
            assert!(
                events
                    .iter()
                    .any(|event| event["event"] == "download-started"
                        && event["name"] == "model-f32.onnx"
                        && event["bytes"].as_u64().is_some()),
                "{events:?}"
            );

            // By name, with no callback.
            let again = seiza_model_download_json(
                name.as_ptr(),
                store.as_ptr(),
                options.as_ptr(),
                None,
                ptr::null_mut(),
                &mut error,
            );
            assert!(error.is_null(), "{}", taken(error));
            taken(again);

            let missing = seiza_model_download_json(
                other.as_ptr(),
                store.as_ptr(),
                options.as_ptr(),
                None,
                ptr::null_mut(),
                &mut error,
            );
            assert!(missing.is_null());
            let message = taken(error);
            assert!(
                message.contains("noise-other") && message.contains("noise-tiny"),
                "the error names the model asked for and those offered: {message}"
            );
        }
        server.join().unwrap();
    }

    #[test]
    fn a_card_s_hole_guard_is_listed_with_its_settings() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        std::fs::create_dir(&source).unwrap();
        for entry in std::fs::read_dir(fixtures().join("tiny")).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), source.join(entry.file_name())).unwrap();
        }
        let path = source.join("card.json");
        let mut card: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        card["reading"]["holes"] =
            serde_json::json!({"depth": 30.0, "margin": 3, "fill_radius": 12, "restore": 5.0});
        std::fs::write(&path, serde_json::to_vec(&card).unwrap()).unwrap();
        let (source, store) = (text(&source), text(&temp.path().join("store")));
        let mut error = ptr::null_mut();
        let installed =
            unsafe { seiza_model_install_json(source.as_ptr(), store.as_ptr(), &mut error) };
        assert!(error.is_null());
        let installed: Value = serde_json::from_str(&taken(installed)).unwrap();
        assert_eq!(
            installed["holes"],
            serde_json::json!({"depth": 30.0, "margin": 3, "fillRadius": 12, "restore": 5.0})
        );
    }

    #[test]
    fn invalid_tiling_cannot_replace_an_installed_model() {
        let temp = tempfile::tempdir().unwrap();
        let store = text(&temp.path().join("store"));
        let source = temp.path().join("source");
        std::fs::create_dir(&source).unwrap();
        for entry in std::fs::read_dir(fixtures().join("tiny")).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), source.join(entry.file_name())).unwrap();
        }
        let source_text = text(&source);
        let path = source.join("card.json");
        let good: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let mut error = ptr::null_mut();
        let installed =
            unsafe { seiza_model_install_json(source_text.as_ptr(), store.as_ptr(), &mut error) };
        assert!(error.is_null());
        taken(installed);
        for (field, value) in [
            ("margin", usize::MAX / 2 + 1),
            ("ramp", usize::MAX),
            ("tile", 0),
            ("tile", 63),
            ("tile", 16),
            ("multiple", 0),
        ] {
            let mut bad = good.clone();
            bad["tiling"][field] = serde_json::json!(value);
            std::fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
            let installed = unsafe {
                seiza_model_install_json(source_text.as_ptr(), store.as_ptr(), &mut error)
            };
            assert!(installed.is_null(), "{field}={value}");
            assert!(!error.is_null());
            assert!(taken(error).contains("tiling"));
            error = ptr::null_mut();
            let name = CString::new("noise-tiny").unwrap();
            assert!(unsafe { seiza_model_verify(name.as_ptr(), store.as_ptr(), &mut error) });
            assert!(error.is_null());
        }
    }

    #[test]
    fn bad_options_are_refused_before_anything_loads() {
        let unknown = CString::new(r#"{"backend": "cpu", "speed": 9}"#).unwrap();
        let mut error = ptr::null_mut();
        let source = text(&fixtures().join("tiny"));
        let model =
            unsafe { seiza_noise_model_open(source.as_ptr(), unknown.as_ptr(), &mut error) };
        assert!(model.is_null());
        assert!(taken(error).contains("speed"));

        let backend = CString::new(r#"{"backend": "metal"}"#).unwrap();
        let mut error = ptr::null_mut();
        let model =
            unsafe { seiza_noise_model_open(source.as_ptr(), backend.as_ptr(), &mut error) };
        assert!(model.is_null());
        assert!(taken(error).contains("metal"));
    }

    #[test]
    fn a_starless_open_refuses_another_task_s_model_and_null_handles_are_harmless() {
        // The tiny noise model is not a starless model.
        let mut error = ptr::null_mut();
        let source = text(&fixtures().join("tiny"));
        let options = CString::new(r#"{"backend": "cpu"}"#).unwrap();
        let model =
            unsafe { seiza_starless_model_open(source.as_ptr(), options.as_ptr(), &mut error) };
        assert!(model.is_null());
        let message = taken(error);
        assert!(message.contains("starless"), "{message}");

        unsafe {
            assert_eq!(seiza_starless_model_tile(ptr::null()), 0);
            assert!(seiza_starless_report_json(ptr::null()).is_null());
            seiza_starless_free(ptr::null_mut());
            seiza_starless_model_free(ptr::null_mut());
            let mut error = ptr::null_mut();
            let kept = seiza_starless_kept(
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                &mut error,
            );
            assert!(!kept);
            assert!(taken(error).contains("starless is required"));
        }
    }

    #[test]
    fn a_tiny_starless_model_runs_from_c_and_its_outputs_add_back() {
        if std::env::var_os("SEIZA_ONNXRUNTIME").is_none() {
            eprintln!("skipped: SEIZA_ONNXRUNTIME names no ONNX Runtime library");
            return;
        }
        let (width, height) = (160, 120);
        let light: Vec<f32> = (0..width * height)
            .map(|index| {
                let (x, y) = ((index % width) as f32, (index / width) as f32);
                2.0 * (-((x - 50.0).powi(2) + (y - 60.0).powi(2)) / 4.5).exp()
            })
            .collect();
        let image: Vec<f32> = light
            .iter()
            .enumerate()
            .map(|(index, light)| 0.05 + light + 0.003 * ((index * 7919 % 101) as f32 / 101.0))
            .collect();
        let fit: Vec<f32> = image.iter().zip(&light).map(|(i, l)| i - l).collect();
        let stars = [
            SeizaPsfCatalogueStar {
                x: 50.0,
                y: 60.0,
                magnitude: 9.0,
            },
            SeizaPsfCatalogueStar {
                x: 120.0,
                y: 30.0,
                magnitude: 12.0,
            },
        ];
        let source = text(&fixtures().join("starless/tiny"));
        let options = CString::new(r#"{"backend": "cpu"}"#).unwrap();
        let shares = CString::new(r#"{"halos": 0.3, "galaxies": 0.6}"#).unwrap();
        let mut error = ptr::null_mut();
        let length = image.len();
        let (mut starless, mut stars_out, mut spikes, mut galaxies) = (
            vec![0.0_f32; length],
            vec![0.0_f32; length],
            vec![0.0_f32; length],
            vec![0.0_f32; length],
        );
        unsafe {
            let model = seiza_starless_model_open(source.as_ptr(), options.as_ptr(), &mut error);
            assert!(!model.is_null());
            assert_eq!(seiza_starless_model_tile(model), 64);
            assert_eq!(
                taken(seiza_starless_model_backend(model, &mut error)),
                "cpu"
            );
            let refused = seiza_starless_model_remove_stars(
                model,
                image.as_ptr(),
                length,
                width,
                height,
                1,
                stars.as_ptr(),
                stars.len(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                None,
                ptr::null(),
                ptr::null_mut(),
                &mut error,
            );
            // One star is too few to measure a PSF from, so the run cannot fit
            // the stars itself.
            assert!(refused.is_null());
            let message = taken(error);
            assert!(message.contains("PSF"), "{message}");
            // A comet stack's run measures no PSF: its stars are marked
            // along the track and nothing is fitted.
            let track = SeizaStarTrack {
                x1: -3.0,
                y1: 0.0,
                x2: 3.0,
                y2: 0.5,
            };
            let trailed = seiza_starless_model_remove_stars(
                model,
                image.as_ptr(),
                length,
                width,
                height,
                1,
                stars.as_ptr(),
                stars.len(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &track,
                None,
                ptr::null(),
                ptr::null_mut(),
                &mut error,
            );
            assert!(!trailed.is_null(), "{}", taken(error));
            let report: Value = serde_json::from_str(
                CStr::from_ptr(seiza_starless_report_json(trailed))
                    .to_str()
                    .unwrap(),
            )
            .unwrap();
            assert!(report["channels"][0]["fit"].is_null());
            assert_eq!(report["channels"][0]["stars"], 2);
            seiza_starless_free(trailed);
            let result = seiza_starless_model_remove_stars(
                model,
                image.as_ptr(),
                length,
                width,
                height,
                1,
                stars.as_ptr(),
                stars.len(),
                ptr::null(),
                0,
                fit.as_ptr(),
                light.as_ptr(),
                ptr::null(),
                None,
                ptr::null(),
                ptr::null_mut(),
                &mut error,
            );
            assert!(!result.is_null(), "{}", taken(error));
            let report: Value = serde_json::from_str(
                CStr::from_ptr(seiza_starless_report_json(result))
                    .to_str()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(report["readsFit"], true);
            assert_eq!(report["channels"][0]["stars"], 2);
            assert!(report["channels"][0]["fit"].is_null());
            assert!(seiza_starless_kept(
                result,
                shares.as_ptr(),
                starless.as_mut_ptr(),
                stars_out.as_mut_ptr(),
                spikes.as_mut_ptr(),
                galaxies.as_mut_ptr(),
                length,
                &mut error,
            ));
            seiza_starless_free(result);
            seiza_starless_model_free(model);
        }
        for index in 0..length {
            let sum = starless[index] + stars_out[index] + spikes[index] + galaxies[index];
            assert!((sum - image[index]).abs() < 1e-5, "{index}");
        }
    }

    #[test]
    fn a_starless_run_from_c_lists_and_fits_the_stars_itself() {
        if std::env::var_os("SEIZA_ONNXRUNTIME").is_none() {
            eprintln!("skipped: SEIZA_ONNXRUNTIME names no ONNX Runtime library");
            return;
        }
        // The star field the trainer's fit was recorded on.
        let directory = fixtures().join("starless/fit");
        let expected: Value = serde_json::from_str(
            &std::fs::read_to_string(directory.join("expected.json")).unwrap(),
        )
        .unwrap();
        let image: Vec<f32> = std::fs::read(directory.join("image.f32"))
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        let row = |value: &Value| -> Vec<f64> {
            value
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        };
        let stars: Vec<SeizaPsfCatalogueStar> = expected["catalogue"]
            .as_array()
            .unwrap()
            .iter()
            .map(|star| {
                let star = row(star);
                SeizaPsfCatalogueStar {
                    x: star[0],
                    y: star[1],
                    magnitude: star[2],
                }
            })
            .collect();
        let galaxies: Vec<SeizaGalaxyEllipse> = expected["galaxies"]
            .as_array()
            .unwrap()
            .iter()
            .map(|galaxy| {
                let galaxy = row(galaxy);
                SeizaGalaxyEllipse {
                    x: galaxy[0],
                    y: galaxy[1],
                    semi_major: galaxy[2],
                    semi_minor: galaxy[3],
                    angle_deg: galaxy[4],
                }
            })
            .collect();
        let (width, height) = (
            expected["width"].as_u64().unwrap() as usize,
            expected["height"].as_u64().unwrap() as usize,
        );
        let source = text(&fixtures().join("starless/tiny"));
        let options = CString::new(r#"{"backend": "cpu"}"#).unwrap();
        let mut error = ptr::null_mut();
        unsafe {
            let model = seiza_starless_model_open(source.as_ptr(), options.as_ptr(), &mut error);
            assert!(!model.is_null(), "{}", taken(error));
            let result = seiza_starless_model_remove_stars(
                model,
                image.as_ptr(),
                image.len(),
                width,
                height,
                1,
                stars.as_ptr(),
                stars.len(),
                galaxies.as_ptr(),
                galaxies.len(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                None,
                ptr::null(),
                ptr::null_mut(),
                &mut error,
            );
            assert!(!result.is_null(), "{}", taken(error));
            let report: Value = serde_json::from_str(
                CStr::from_ptr(seiza_starless_report_json(result))
                    .to_str()
                    .unwrap(),
            )
            .unwrap();
            let fit = &report["channels"][0]["fit"];
            for (key, recorded) in [
                ("listed", "listed"),
                ("shown", "shown"),
                ("galaxySources", "galaxy_sources"),
                ("detected", "detected"),
                ("winged", "winged"),
                ("haloed", "haloed"),
            ] {
                assert_eq!(fit[key], expected[recorded], "{key}");
            }
            assert_eq!(fit["psfMiss"], true);
            assert_eq!(fit["globalField"], expected["global"]);
            assert_eq!(
                report["channels"][0]["stars"].as_u64().unwrap() as usize,
                expected["stars"].as_array().unwrap().len()
            );
            seiza_starless_free(result);
            seiza_starless_model_free(model);
        }
    }

    #[test]
    fn kept_shares_read_either_or_neither_and_refuse_others() {
        let parsed = |json: &str| {
            let json = CString::new(json).unwrap();
            StarlessKeptRequest::parse(json.as_ptr())
        };
        let request = parsed(r#"{"halos": 0.25}"#).unwrap();
        assert_eq!((request.halos, request.galaxies), (Some(0.25), None));
        let none = StarlessKeptRequest::parse(ptr::null()).unwrap();
        assert_eq!((none.halos, none.galaxies), (None, None));
        assert!(parsed(r#"{"spikes": 1.0}"#).is_err());
        let planes = channel_planes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3);
        assert_eq!(planes, vec![vec![1.0, 4.0], vec![2.0, 5.0], vec![3.0, 6.0]]);
    }

    #[test]
    fn the_backends_call_answers_with_or_without_a_library() {
        let mut error = ptr::null_mut();
        let answer = unsafe { seiza_model_backends_json(ptr::null(), &mut error) };
        assert!(error.is_null());
        let answer: Value = serde_json::from_str(&taken(answer)).unwrap();
        let backends = answer["backends"].as_array().unwrap();
        assert!(backends.iter().any(|status| status["backend"] == "cpu"));
    }

    #[test]
    fn buffers_that_share_memory_overlap_and_neighbours_do_not() {
        let buffer = [0.0_f32; 16];
        let at = |index: usize| buffer[index..].as_ptr();
        assert!(overlapping(at(0), at(0), 8), "the same buffer");
        assert!(overlapping(at(0), at(7), 8), "one float shared");
        assert!(overlapping(at(7), at(0), 8), "either way round");
        assert!(!overlapping(at(0), at(8), 8), "side by side");
        assert!(!overlapping(at(8), at(0), 8));
        assert!(!overlapping(at(0), at(0), 0), "nothing to share");
        assert!(
            !overlapping(ptr::null(), at(0), 8),
            "null is refused as missing"
        );
    }

    unsafe extern "C" fn count_tile(_: usize, _: usize, _: usize, _: usize, context: *mut c_void) {
        unsafe { *(context as *mut usize) += 1 };
    }

    /// Needs ONNX Runtime, so it runs only where `SEIZA_ONNXRUNTIME` names it.
    #[test]
    fn a_tiny_model_runs_and_blends_from_c() {
        if std::env::var_os("SEIZA_ONNXRUNTIME").is_none() {
            eprintln!("skipped: SEIZA_ONNXRUNTIME names no ONNX Runtime library");
            return;
        }
        let (width, height) = (300, 230);
        let pixels = image();
        let source = text(&fixtures().join("tiny"));
        let options = CString::new(r#"{"backend": "cpu"}"#).unwrap();
        let mut error = ptr::null_mut();
        let mut tiles = 0_usize;
        unsafe {
            let model = seiza_noise_model_open(source.as_ptr(), options.as_ptr(), &mut error);
            assert!(!model.is_null());
            assert_eq!(taken(seiza_noise_model_backend(model, &mut error)), "cpu");
            assert_eq!(seiza_noise_model_tile(model), 64);
            let denoised = seiza_noise_model_denoise(
                model,
                pixels.as_ptr(),
                pixels.len(),
                width,
                height,
                1,
                Some(count_tile),
                ptr::null(),
                (&raw mut tiles).cast(),
                &mut error,
            );
            assert!(!denoised.is_null());
            assert!(tiles > 1);

            let report = CStr::from_ptr(seiza_denoised_report_json(denoised));
            let report: Value = serde_json::from_str(report.to_str().unwrap()).unwrap();
            assert_eq!(report["model"], "noise-tiny");
            assert_eq!(report["precision"], "f32");
            assert_eq!(report["noiseMap"], "constant");
            assert_eq!(report["cardSha256"].as_str().unwrap().len(), 64);
            assert!(report["holes"].is_null());

            let mut length = 0;
            let residual = seiza_denoised_residual(denoised, 0, &mut length);
            assert_eq!(length, width * height);
            let residual = std::slice::from_raw_parts(residual, length);
            assert!(seiza_denoised_residual(denoised, 1, &mut length).is_null());
            assert_eq!(length, 0);

            let mut out = vec![0.0_f32; pixels.len()];
            let blended = seiza_denoised_blend(
                denoised,
                1.0,
                1.0,
                5.0,
                out.as_mut_ptr(),
                out.len(),
                &mut error,
            );
            assert!(blended);
            let index = 150 * width + 150;
            assert_eq!(out[index], pixels[index] + residual[index]);
            assert!(out[0].is_nan());
            assert!(!seiza_denoised_blend(
                denoised,
                2.0,
                1.0,
                5.0,
                out.as_mut_ptr(),
                out.len(),
                &mut error
            ));
            assert!(taken(error).contains("amounts"));

            seiza_denoised_free(denoised);
            seiza_noise_model_free(model);
        }
    }

    #[test]
    fn a_tiny_sharpening_model_runs_from_c() {
        if std::env::var_os("SEIZA_ONNXRUNTIME").is_none() {
            eprintln!("skipped: SEIZA_ONNXRUNTIME names no ONNX Runtime library");
            return;
        }
        let (width, height) = (330, 250);
        let bytes = std::fs::read(fixtures().join("sharpen/image.f32")).unwrap();
        let pixels: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        let source = text(&fixtures().join("sharpen/tiny"));
        let options = CString::new(r#"{"backend": "cpu"}"#).unwrap();
        let asked = CString::new(r#"{"stars": 0.6, "rolloff": 0.5, "holdNoise": 0.5}"#).unwrap();
        let mut error = ptr::null_mut();
        let mut tiles = 0_usize;
        let mut out = vec![0.0_f32; pixels.len()];
        unsafe {
            assert!(
                seiza_noise_model_open(source.as_ptr(), options.as_ptr(), &mut error).is_null(),
                "a sharpening model is no noise model"
            );
            assert!(taken(error).contains("sharpen"));
            let model = seiza_sharpen_model_open(source.as_ptr(), options.as_ptr(), &mut error);
            assert!(!model.is_null());
            assert_eq!(taken(seiza_sharpen_model_backend(model, &mut error)), "cpu");
            assert_eq!(seiza_sharpen_model_tile(model), 128);
            let report = seiza_sharpen_model_sharpen(
                model,
                pixels.as_ptr(),
                pixels.len(),
                width,
                height,
                1,
                asked.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                Some(count_tile),
                ptr::null(),
                (&raw mut tiles).cast(),
                &mut error,
            );
            assert!(!report.is_null());
            assert!(tiles > 1);
            let report: Value = serde_json::from_str(&taken(report)).unwrap();
            assert_eq!(report["model"], "sharpen-tiny");
            assert_eq!(report["precision"], "f32");
            assert_eq!(report["cardSha256"].as_str().unwrap().len(), 64);
            assert!((report["stars"].as_f64().unwrap() - 0.6).abs() < 1e-6);
            assert_eq!(report["rest"], 0.5, "the model's own, left out");
            assert_eq!(report["rolloff"], 0.5);
            assert_eq!(report["holdNoise"], 0.5);
            let read = &report["channels"][0];
            assert_eq!(
                (read["psfRows"].as_u64(), read["psfColumns"].as_u64()),
                (Some(4), Some(5))
            );
            assert_eq!(read["psfGlobal"], false);
            assert!(read["points"].as_u64().unwrap() > 10);
            assert!(read["psfWidthPx"].as_f64().unwrap() > 2.0);
            assert_eq!(read["binned"], 1, "the tiny card has no scaled pass");
            assert!(report["binnedRest"].is_null());
            assert_eq!(report["fullSizeOnly"], false);

            let index = 100 * width + 150;
            assert!(out[index].is_finite() && out[index] != pixels[index]);
            assert!(
                out[249 * width].is_nan(),
                "a pixel with no data stays without"
            );

            // The same from a file to a file.
            let folder = tempfile::tempdir().unwrap();
            let (input, output) = (
                folder.path().join("in.fits"),
                folder.path().join("out.fits"),
            );
            let cards = [
                "SIMPLE  =                    T".to_string(),
                "BITPIX  =                  -32".to_string(),
                "NAXIS   =                    2".to_string(),
                format!("NAXIS1  = {width:>20}"),
                format!("NAXIS2  = {height:>20}"),
                "END".to_string(),
            ];
            let mut bytes: Vec<u8> = cards
                .iter()
                .flat_map(|card| format!("{card:<80}").into_bytes())
                .collect();
            bytes.resize(2880, b' ');
            bytes.extend(pixels.iter().flat_map(|value| value.to_be_bytes()));
            bytes.resize(bytes.len().next_multiple_of(2880), 0);
            std::fs::write(&input, bytes).unwrap();
            let report = seiza_sharpen_model_sharpen_file(
                model,
                text(&input).as_ptr(),
                text(&output).as_ptr(),
                asked.as_ptr(),
                None,
                ptr::null(),
                ptr::null_mut(),
                &mut error,
            );
            assert!(!report.is_null());
            let report: Value = serde_json::from_str(&taken(report)).unwrap();
            assert_eq!(report["model"], "sharpen-tiny");
            let written = seiza_stacking::FitsFrame::open(&output).unwrap();
            assert_eq!(written.image.data[index], out[index]);
            assert!(written.headers.iter().any(|(key, _)| key == "MDSTARS"));

            let preview = CString::new(r#"{"stars":0.6,"rolloff":0.5,"holdNoise":0.5,"region":{"x":3,"y":5,"width":37,"height":21}}"#).unwrap();
            let path = input.with_file_name("preview.fits");
            let report = seiza_sharpen_model_sharpen_file(
                model,
                text(&input).as_ptr(),
                text(&path).as_ptr(),
                preview.as_ptr(),
                None,
                ptr::null(),
                ptr::null_mut(),
                &mut error,
            );
            assert!(!report.is_null());
            drop(taken(report));
            let patch = seiza_stacking::FitsFrame::open(&path).unwrap();
            assert!(patch.headers.iter().any(|(key, _)| key == "MDPREV"));
            for (i, &value) in patch.image.data.iter().enumerate() {
                let inside = (3..40).contains(&(i % width)) && (5..26).contains(&(i / width));
                let expected = if inside { out[i] } else { pixels[i] };
                assert!(value == expected || (value.is_nan() && expected.is_nan()));
            }

            // Held to full size, and asked a binned share, a run says so.
            let held = CString::new(r#"{"fullSizeOnly": true, "binnedRest": 0.4}"#).unwrap();
            let report = seiza_sharpen_model_sharpen(
                model,
                pixels.as_ptr(),
                pixels.len(),
                width,
                height,
                1,
                held.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                None,
                ptr::null(),
                ptr::null_mut(),
                &mut error,
            );
            assert!(!report.is_null());
            let report: Value = serde_json::from_str(&taken(report)).unwrap();
            assert_eq!(report["fullSizeOnly"], true);
            assert!(report["binnedRest"].is_null(), "nothing binned to ask of");

            let bad = CString::new(r#"{"stars": 1.5}"#).unwrap();
            let refused = seiza_sharpen_model_sharpen(
                model,
                pixels.as_ptr(),
                pixels.len(),
                width,
                height,
                1,
                bad.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                None,
                ptr::null(),
                ptr::null_mut(),
                &mut error,
            );
            assert!(refused.is_null());
            assert!(taken(error).contains("share"));

            // An output that overlaps the image is refused before either is
            // read, and the image is left as it was.
            let mut error = ptr::null_mut();
            let mut both = pixels.clone();
            both.extend_from_slice(&pixels[..width]);
            let base = both.as_mut_ptr();
            let refused = seiza_sharpen_model_sharpen(
                model,
                base,
                pixels.len(),
                width,
                height,
                1,
                ptr::null(),
                base.add(width),
                pixels.len(),
                None,
                ptr::null(),
                ptr::null_mut(),
                &mut error,
            );
            assert!(refused.is_null());
            assert!(taken(error).contains("overlaps"));
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&both[..pixels.len()]), bits(&pixels));
            seiza_sharpen_model_free(model);
        }
    }

    /// A single-precision FITS image with `extra` numeric cards.
    fn write_fits(path: &Path, width: usize, height: usize, pixels: &[f32], extra: &[(&str, f64)]) {
        let mut cards = vec![
            "SIMPLE  =                    T".to_string(),
            "BITPIX  =                  -32".to_string(),
            "NAXIS   =                    2".to_string(),
            format!("NAXIS1  = {width:>20}"),
            format!("NAXIS2  = {height:>20}"),
        ];
        cards.extend(
            extra
                .iter()
                .map(|(name, value)| format!("{name:<8}= {value:>20}")),
        );
        cards.push("END".to_string());
        let mut bytes: Vec<u8> = cards
            .iter()
            .flat_map(|card| format!("{card:<80}").into_bytes())
            .collect();
        bytes.resize(bytes.len().next_multiple_of(2880), b' ');
        bytes.extend(pixels.iter().flat_map(|value| value.to_be_bytes()));
        bytes.resize(bytes.len().next_multiple_of(2880), 0);
        std::fs::write(path, bytes).unwrap();
    }

    const COMET: [(&str, f64); 6] = [
        ("CMTNUCX", 40.0),
        ("CMTNUCY", 40.0),
        ("CMTPTHX1", 25.0),
        ("CMTPTHY1", 40.0),
        ("CMTPTHX2", 55.0),
        ("CMTPTHY2", 40.0),
    ];

    #[test]
    fn starless_inputs_come_from_the_file_and_what_c_gives() {
        let folder = tempfile::tempdir().unwrap();
        let (plain, comet) = (
            folder.path().join("plain.fits"),
            folder.path().join("comet.fits"),
        );
        let pixels = vec![0.0_f32; 100 * 80];
        write_fits(&plain, 100, 80, &pixels, &[]);
        write_fits(&comet, 100, 80, &pixels, &COMET);
        let inputs = |path: &Path, sources: Option<&str>| {
            let sources = sources.map(|json| CString::new(json).unwrap());
            let mut error = ptr::null_mut();
            let found = unsafe {
                seiza_starless_inputs_json(
                    text(path).as_ptr(),
                    sources.as_ref().map_or(ptr::null(), |json| json.as_ptr()),
                    &mut error,
                )
            };
            if found.is_null() {
                Err(taken(error))
            } else {
                Ok(serde_json::from_str::<Value>(&taken(found)).unwrap())
            }
        };

        let unsolved = inputs(&plain, None).unwrap();
        assert_eq!(unsolved["stars"], serde_json::json!([]));
        assert_eq!(unsolved["galaxies"], serde_json::json!([]));
        assert!(unsolved["track"].is_null());
        let notes = unsolved["notes"].as_array().unwrap();
        assert_eq!(notes.len(), 1);
        assert!(notes[0].as_str().unwrap().contains("plate solution"));

        let found = inputs(&comet, Some(r#"{"stars": [[10.0, 12.0, 8.0]]}"#)).unwrap();
        assert_eq!(found["stars"], serde_json::json!([[10.0, 12.0, 8.0]]));
        assert_eq!(
            found["track"],
            serde_json::json!({"x1": -15.0, "y1": 0.0, "x2": 15.0, "y2": 0.0})
        );
        assert_eq!(found["notes"], serde_json::json!([]));
        let moved = inputs(
            &comet,
            Some(r#"{"stars": [[10.0, 12.0, 8.0]], "nucleus": [45.0, 40.0]}"#),
        )
        .unwrap();
        assert_eq!(moved["track"]["x1"], -20.0);

        assert!(inputs(&comet, None).unwrap_err().contains("comet stack"));
        assert!(
            inputs(&plain, Some(r#"{"stars": [], "nucleus": [1.0, 2.0]}"#))
                .unwrap_err()
                .contains("CMTPTH")
        );
        assert!(
            inputs(&plain, Some(r#"{"star": []}"#))
                .unwrap_err()
                .contains("invalid")
        );
    }

    #[test]
    fn a_file_s_stars_are_taken_out_from_c_to_files() {
        if std::env::var_os("SEIZA_ONNXRUNTIME").is_none() {
            eprintln!("skipped: SEIZA_ONNXRUNTIME names no ONNX Runtime library");
            return;
        }
        let directory = fixtures().join("starless/fit");
        let expected: Value = serde_json::from_str(
            &std::fs::read_to_string(directory.join("expected.json")).unwrap(),
        )
        .unwrap();
        let image: Vec<f32> = std::fs::read(directory.join("image.f32"))
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        let (width, height) = (
            expected["width"].as_u64().unwrap() as usize,
            expected["height"].as_u64().unwrap() as usize,
        );
        let stars: Vec<SeizaPsfCatalogueStar> = expected["catalogue"]
            .as_array()
            .unwrap()
            .iter()
            .map(|star| SeizaPsfCatalogueStar {
                x: star[0].as_f64().unwrap(),
                y: star[1].as_f64().unwrap(),
                magnitude: star[2].as_f64().unwrap(),
            })
            .collect();
        let folder = tempfile::tempdir().unwrap();
        let input = folder.path().join("field.fits");
        write_fits(&input, width, height, &image, &[]);
        let paths: Vec<PathBuf> = ["starless", "stars", "spikes", "galaxies"]
            .iter()
            .map(|name| folder.path().join(format!("{name}.fits")))
            .collect();
        let request = serde_json::json!({
            "outputs": {
                "starless": paths[0], "stars": paths[1], "spikes": paths[2], "galaxies": paths[3],
            },
            "kept": {"halos": 0.25},
            "sources": {"stars": expected["catalogue"]},
        });
        let request = CString::new(request.to_string()).unwrap();
        let source = text(&fixtures().join("starless/tiny"));
        let options = CString::new(r#"{"backend": "cpu"}"#).unwrap();
        let shares = CString::new(r#"{"halos": 0.25}"#).unwrap();
        let mut error = ptr::null_mut();
        unsafe {
            let model = seiza_starless_model_open(source.as_ptr(), options.as_ptr(), &mut error);
            assert!(!model.is_null());
            let report = seiza_starless_model_remove_stars_file(
                model,
                text(&input).as_ptr(),
                request.as_ptr(),
                None,
                ptr::null(),
                ptr::null_mut(),
                &mut error,
            );
            assert!(!report.is_null(), "{}", taken(error));
            let report: Value = serde_json::from_str(&taken(report)).unwrap();
            assert_eq!(report["report"]["model"], "starless-tiny");
            assert_eq!(report["halosKept"], 0.25);
            assert_eq!(report["notes"], serde_json::json!([]));

            // The files hold what a run on the array gives.
            let direct = seiza_starless_model_remove_stars(
                model,
                image.as_ptr(),
                image.len(),
                width,
                height,
                1,
                stars.as_ptr(),
                stars.len(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                None,
                ptr::null(),
                ptr::null_mut(),
                &mut error,
            );
            assert!(!direct.is_null());
            let mut outs = vec![vec![0.0_f32; image.len()]; 4];
            let [a, b, c, d] = &mut outs[..] else {
                unreachable!()
            };
            assert!(seiza_starless_kept(
                direct,
                shares.as_ptr(),
                a.as_mut_ptr(),
                b.as_mut_ptr(),
                c.as_mut_ptr(),
                d.as_mut_ptr(),
                image.len(),
                &mut error,
            ));
            for (path, out) in paths.iter().zip(&outs) {
                let written = seiza_stacking::FitsFrame::open(path).unwrap();
                let differ: Vec<_> = written
                    .image
                    .data
                    .iter()
                    .zip(out)
                    // The FITS writer stores the zeros of an empty layer as
                    // +0, where the array may hold -0.
                    .filter(|(w, o)| w != o && !(w.is_nan() && o.is_nan()))
                    .map(|(w, o)| (*w, *o))
                    .take(5)
                    .collect();
                assert!(differ.is_empty(), "{}: {differ:?}", path.display());
            }

            let mut preview: Value = serde_json::from_str(request.to_str().unwrap()).unwrap();
            preview["region"] = serde_json::json!({"x": 43, "y": 27, "width": 37, "height": 51});
            let layers = ["starless", "stars", "spikes", "galaxies"];
            for name in layers {
                preview["outputs"][name] =
                    serde_json::json!(folder.path().join(format!("{name}-preview.fits")));
            }
            let request = CString::new(preview.to_string()).unwrap();
            let report = seiza_starless_model_remove_stars_file(
                model,
                text(&input).as_ptr(),
                request.as_ptr(),
                None,
                ptr::null(),
                ptr::null_mut(),
                &mut error,
            );
            assert!(!report.is_null(), "{}", taken(error));
            drop(taken(report));
            for (name, out) in layers.iter().zip(&outs) {
                let written = seiza_stacking::FitsFrame::open(
                    folder.path().join(format!("{name}-preview.fits")),
                )
                .unwrap();
                assert!(written.headers.iter().any(|(key, _)| key == "MDPREV"));
                assert_eq!(written.image.data.len(), image.len());
                for (i, &value) in written.image.data.iter().enumerate() {
                    let inside = (43..80).contains(&(i % width)) && (27..78).contains(&(i / width));
                    let expected = if inside { out[i] } else { image[i] };
                    assert!(
                        value == expected || (value.is_nan() && expected.is_nan()),
                        "{name} at {i}: {value} vs {expected}"
                    );
                }
            }

            let missing = CString::new(r#"{"outputs": {}}"#).unwrap();
            let refused = seiza_starless_model_remove_stars_file(
                model,
                text(&input).as_ptr(),
                missing.as_ptr(),
                None,
                ptr::null(),
                ptr::null_mut(),
                &mut error,
            );
            assert!(refused.is_null());
            assert!(taken(error).contains("starless"));
            seiza_starless_free(direct);
            seiza_starless_model_free(model);
        }
    }
}
