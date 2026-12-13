//! Color composition for astrophotography: mono stacks combined into a
//! color picture.
//!
//! - [`combine_rgb`], [`combine_lrgb`], [`combine_narrowband`] and their
//!   relatives compose registered channels, with the palettes, LRGB
//!   luminance and Foraxx blends in [`NarrowbandPalette`]; [`ColorCrop`]
//!   trims the result to the area every channel covers.
//! - [`calibrate_color`] and its relatives balance RGB against Gaia
//!   photometry.
//! - [`balance_narrowband`] balances narrowband lines, and
//!   [`stretch_rgb_stars`] and [`screen_rgb_stars`] put stars back over a
//!   starless picture.
//! - [`split_rgb`] and [`unmix_lines`] turn a one-shot-color stack into
//!   channel stacks: red, green and blue, or the emission lines a dual-band
//!   filter passes.
//! - [`write_color_fits_f32`] writes a composition as FITS.
//! - [`picture::Picture`] describes any color picture as layers, masks and
//!   finishing steps, and [`render::render`] renders one in tiles: the one
//!   compositor every composition and every host draws through.
//! - [`tone::Tone`], [`curve::ToneCurve`], [`grade::ColorMixer`] and
//!   [`grade::ColorGrading`] are finishing steps modeled on Camera Raw's
//!   and Lightroom's panels.
//! - [`multiscale::Multiscale`] is a finishing step that moves a picture's
//!   large-scale brightness and keeps its detail: Multiscale HDR, of bright
//!   areas or of dark structure, and HDR to SDR.
//! - [`white_balance::WhiteBalance`] and [`sharpen::UnsharpMask`] are
//!   finishing steps too: Temperature and Tint, and a sharpening of the
//!   luminance.
//! - [`glow::Glow`] is a finishing step that blurs the picture's bright
//!   parts and adds them back as light.
//! - [`color_noise::ColorNoise`] is a finishing step that smooths a
//!   picture's colored speckle and keeps its grain, and
//!   [`equalize::LocalEqualization`] is one that raises contrast within a
//!   window, up to a limit.
//! - [`roll_off::RollOff`] is a finishing step that brings values above a
//!   knee under the picture's peak with each pixel's color kept, where a
//!   host would clip them.
//! - [`picture::LinearGradient`] and [`picture::RadialGradient`] are parts
//!   of a painted mask, beside brush strokes.
//!
//! The channels are [`seiza_stacking::LinearImage`]s, as stacking makes
//! them, and calls return [`seiza_stacking::Error`].
//!
//! # Output version
//!
//! [`OUTPUT_VERSION`] names the release of this crate whose output a build
//! reproduces. A host that caches compositions keys them on it.

mod color;
mod color_calibration;
pub mod color_noise;
mod comet;
mod crop;
pub mod curve;
pub mod equalize;
mod fits;
pub mod glow;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod grade;
pub mod grow;
pub mod heal;
pub mod multiscale;
mod narrowband_balance;
mod osc;
pub mod picture;
pub mod pixel_math;
pub mod render;
pub mod roll_off;
pub mod sharpen;
pub mod space;
pub mod spectral;
mod star_color;
mod star_reduction;
mod star_stretch;
pub mod tone;
pub mod white_balance;

pub(crate) use seiza_stacking::{AffineTransform, Result};
/// The types this crate's functions take and give, so a caller needs no
/// other crate to name them.
pub use seiza_stacking::{Error, LinearImage, ReferenceRegion};

/// The release of this crate whose composition output a build reproduces.
/// It moves to the next minor version when a change alters any output, and
/// `tests/output_version.rs` holds it to recorded results.
pub const OUTPUT_VERSION: &str = "0.14.0";

pub use color::{
    ColorComposition, ColorNormalization, ColorOptions, ColorTransfer, ForaxxOptions,
    LrgbLuminance, NarrowbandMatrix, NarrowbandMix, NarrowbandPalette, RgbLuminance, combine_lrgb,
    combine_narrowband, combine_narrowband_matrix, combine_rgb, combine_super_lrgb,
    combine_super_rgb,
};
pub use color_calibration::{
    CalibratedStretch, ColorCalibration, ColorCalibrationModel, ColorCalibrationOptions,
    ColorCalibrationOutcome, ColorCalibrationSkip, ColorCalibrationSkipReason, ColorFit,
    ColorReferenceStar, ColorStarMeasurement, GaiaColorSource, GaiaColorUse, GaiaColors,
    GaiaSpectra, SOLAR_BP_RP, SPECTRUM_MATCH_ARCSEC, apply_color_gains, apply_color_matrix,
    calibrate_and_stretch, calibrate_color, calibrate_color_image, gaia_dr4_cells,
    identify_sources, neutralize_clipped, place_gaia_sources, recolor_clipped,
    spectra_from_catalog, transform_wcs,
};
pub use comet::{CometLayers, compose_comet};
pub use crop::{
    ChannelCoverage, ChannelSamples, ColorCrop, CropReport, covered_region, crop_report,
};
pub use fits::write_color_fits_f32;
pub use narrowband_balance::{
    NarrowbandBalanceOptions, NarrowbandBalanceReport, NarrowbandChannelBalance,
    balance_narrowband, cross_erosion, screen_rgb_stars, screen_rgb_stars_reduced,
};
pub use osc::{LineResponse, LineUnmix, LineUnmixOptions, LineUnmixReport, split_rgb, unmix_lines};
pub use star_color::{StarTints, TintChange};
pub use star_reduction::StarPatches;
pub use star_stretch::{screen_rgb_star_layer, stretch_rgb_stars};
