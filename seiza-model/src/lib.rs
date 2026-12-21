//! Learned restoration of linear astrophotography images.
//!
//! A model is a graph and a card. Everything around the graph is here, in
//! Rust, and is the same on every backend: the sky, the noise input, tiling,
//! blending and the bands of noise kept. A backend only runs tiles, through
//! ONNX Runtime, which [`Backend`] finds and opens at run time, so a build of
//! this crate links nothing native.
//!
//! A shipped model takes an image and nothing else, from any stacker. Whatever
//! else it reads is made from that image, as its [`ModelCard`] says: a noise
//! model ([`NoiseModel`]) its noise map, and a sharpening model
//! ([`SharpenModel`]) its PSF field and point sources besides. A star-removal
//! model ([`StarlessModel`]) reads the noise map, the places of the stars the
//! image shows (from a catalogue a caller lists over it, and its own
//! detector) and a fit of them with its PSF field, and gives the image back
//! as layers that add up to it.
//!
//! ```no_run
//! use seiza_model::{
//!     Backend, BackendOptions, DenoiseOptions, ImageView, ModelBundle, NoiseBands, NoiseModel,
//! };
//!
//! # fn run(pixels: &[f32], width: usize, height: usize) -> Result<(), seiza_model::ModelError> {
//! let bundle = ModelBundle::open("models/noise-v1")?;
//! let options = BackendOptions::default();
//! let backend = Backend::detect(&bundle, &options)?;
//! let mut model = NoiseModel::open(&bundle, backend, &options)?;
//! let image = ImageView::new(pixels, width, height, 1)?;
//! let result = model.denoise(image, &DenoiseOptions::default())?;
//! // A second blend costs no inference.
//! let kept = result.blend(&NoiseBands { high: 0.7, low: 0.9, scale_px: 5.0 })?;
//! # Ok(())
//! # }
//! ```

mod backend;
mod bands;
mod bundle;
mod error;
#[cfg(feature = "files")]
mod file;
mod holes;
mod model;
mod noise;
#[cfg(test)]
mod parity;
mod psf;
mod session;
mod sharpen;
#[cfg(test)]
mod sharpen_parity;
mod sky;
mod starless;
mod starless_fit;
mod starless_galaxies;
#[cfg(feature = "files")]
mod starless_inputs;
#[cfg(test)]
mod starless_parity;
mod stats;
mod store;
mod tiles;

pub use backend::{
    Backend, BackendOptions, BackendStatus, CoreMlUnits, Precision, RuntimeInfo, UnknownBackend,
    UnknownPrecision, runtime_info,
};
pub use bands::NoiseBands;
pub use bundle::{
    FieldReading, GalaxySources, GraphFile, GraphInput, HaloReading, HoleGuard, InputPlane,
    KeptShares, ModelBundle, ModelCard, NoiseInput, NoisePlane, PointsReading, PsfMissReading,
    PsfReading, ReachReading, Reading, ResidualMode, ScaledCard, SharpenCard, SkyInput,
    StampEncoder, StampPlane, StarlessCard, StarlessFitCard, StarlessLayer, Strengths,
    StructureRemoval, Task, TilingCard, VectorInput, WingReading,
};
pub use error::ModelError;
#[cfg(feature = "files")]
pub use file::{
    FileError, FileRestoration, FileSharpening, FileStarless, RestorationArea, RestorationImage,
    StarlessFiles,
};
pub use model::{
    ChannelScales, DenoiseOptions, DenoiseReport, Denoised, ImageView, NoiseModel, Progress,
};
pub use sharpen::{SharpenModel, SharpenOptions, SharpenReport, Sharpened, SharpenedChannel};
pub use starless::{
    StarTrack, Starless, StarlessChannel, StarlessFit, StarlessFitReport, StarlessLayers,
    StarlessModel, StarlessOptions, StarlessReport,
};
pub use starless_fit::GalaxyEllipse;
#[cfg(feature = "files")]
pub use starless_inputs::{COMET_CARDS, StarlessInputs, StarlessNote, StarlessSources};
pub use store::ModelStore;
#[cfg(feature = "download")]
pub use store::Published;
pub use tiles::Tiling;

/// The version of this crate whose output a build reproduces. A host keys
/// cached results on it, with the model's hash, the backend and the precision.
pub const OUTPUT_VERSION: &str = "0.1.0";
