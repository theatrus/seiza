use anyhow::{Context, Result};
use clap::{Args, Subcommand, ValueEnum};
use seiza_stretch::{
    ColorStrategy, GhsParams, ImageShape, LayeredParams, MaskedParams, MedianAnchorParams,
    SampleDomain, SampleNormalization, StretchConfig, StretchModel, StretchParams,
};
use std::path::PathBuf;

#[derive(Args)]
pub(crate) struct StretchArgs {
    /// Linear mono or RGB FITS or XISF input
    input: PathBuf,
    /// Display-referred PNG, JPEG, or TIFF output
    #[arg(short, long)]
    output: PathBuf,
    /// How RGB channels share statistics and transfer curves
    #[arg(long, value_enum, default_value = "linked")]
    color_strategy: ColorStrategyArg,
    /// What the samples measure: the stretch curves work between 0 and 1
    #[arg(long, value_enum, default_value = "auto")]
    sample_domain: SampleDomainArg,
    /// Maximum pooled scalar samples retained by data-driven models
    #[arg(long, default_value_t = crate::preview::MAXIMUM_SAMPLES)]
    max_analysis_samples: usize,
    #[command(subcommand)]
    model: StretchModelArgs,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ColorStrategyArg {
    /// One distribution and curve shared by all channels
    Linked,
    /// Independent distribution and curve for each channel
    Unlinked,
    /// Stretch Rec.709 luminance and preserve RGB chromaticity
    LuminancePreserving,
}

impl From<ColorStrategyArg> for ColorStrategy {
    fn from(value: ColorStrategyArg) -> Self {
        match value {
            ColorStrategyArg::Linked => Self::Linked,
            ColorStrategyArg::Unlinked => Self::Unlinked,
            ColorStrategyArg::LuminancePreserving => Self::LuminancePreserving,
        }
    }
}

/// What an image's samples measure, relative to the 0 to 1 range the
/// stretch curves work in.
#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum SampleDomainArg {
    /// Physical when every model takes its levels from the data and a
    /// sample lies beyond -1 to 2, as in a stack in ADU; unit otherwise
    Auto,
    /// The samples already lie between 0 and 1
    Unit,
    /// Physical values: their finite range is mapped to 0 to 1 first
    Physical,
}

/// How far past 0 to 1 a sample may lie before `auto` reads the image as
/// physical; background subtraction and calibration leave unit images
/// a little outside it.
const UNIT_DOMAIN_SLACK: f32 = 1.0;

impl SampleDomainArg {
    /// Map `data`'s finite range onto 0 to 1 in place when this domain,
    /// for these models, calls for it, keeping NaN coverage masks. Returns
    /// whether it did.
    pub(crate) fn prepare(
        self,
        data: &mut [f32],
        channels: usize,
        models: &[&StretchModel],
    ) -> Result<bool> {
        let physical = match self {
            Self::Unit => false,
            Self::Physical => true,
            Self::Auto => {
                models.iter().all(|model| reads_levels_from_data(model))
                    && data.iter().any(|value| {
                        value.is_finite()
                            && !(-UNIT_DOMAIN_SLACK..=1.0 + UNIT_DOMAIN_SLACK).contains(value)
                    })
            }
        };
        if !physical {
            return Ok(false);
        }
        let (black, white) = data
            .iter()
            .filter(|value| value.is_finite())
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), &value| {
                (low.min(value), high.max(value))
            });
        SampleDomain::PhysicalLinear {
            normalization: SampleNormalization::ExplicitRange { black, white },
        }
        .resolve(data, channels)
        .and_then(|domain| domain.apply_in_place(data, channels))
        .context("could not map the samples to the unit range")?;
        Ok(true)
    }

    fn summary(self, mapped: bool) -> &'static str {
        match (self, mapped) {
            (_, true) => ", physical samples mapped to 0-1",
            (Self::Auto, false) => "",
            (_, false) => ", unit samples",
        }
    }
}

/// Whether a model places its black point, midtones and highlights from
/// the image's statistics, rather than from levels the caller gave in the
/// samples' own units.
fn reads_levels_from_data(model: &StretchModel) -> bool {
    matches!(
        model,
        StretchModel::PercentileAsinh { .. }
            | StretchModel::AutoMtf(_)
            | StretchModel::MedianAnchor(_)
            | StretchModel::Masked(_)
            | StretchModel::Layered(_)
    )
}

impl ColorStrategyArg {
    fn summary(self) -> &'static str {
        match self {
            Self::Linked => "linked channels",
            Self::Unlinked => "unlinked channels",
            Self::LuminancePreserving => "luminance-preserving",
        }
    }
}

#[derive(Subcommand)]
enum StretchModelArgs {
    /// Clamp already display-referred samples to [0, 1]
    Identity,
    /// Affinely map an explicit black and white point
    Linear {
        #[arg(long)]
        black: f64,
        #[arg(long)]
        white: f64,
    },
    /// Apply asinh after an explicit black/white mapping
    Asinh {
        #[arg(long)]
        black: f64,
        #[arg(long)]
        white: f64,
        #[arg(long, default_value_t = 10.0)]
        strength: f64,
    },
    /// Resolve black/white percentiles and apply asinh
    PercentileAsinh {
        #[arg(long, default_value_t = 0.01)]
        black_percentile: f64,
        #[arg(long, default_value_t = 0.995)]
        white_percentile: f64,
        #[arg(long, default_value_t = 10.0)]
        strength: f64,
    },
    /// Apply an explicit MTF as N.I.N.A. does: the clipping points shift the
    /// samples and do not rescale them
    Mtf {
        #[arg(long)]
        shadows: f64,
        #[arg(long)]
        midtone: f64,
        #[arg(long)]
        highlights: f64,
    },
    /// Apply PixInsight's HistogramTransformation: clip, rescale to 0-1, then
    /// apply the MTF
    Ht {
        /// Input level that maps to 0
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        shadows: f64,
        /// Midtones balance, at least 0 and below 1; 0.5 is linear
        #[arg(long, default_value_t = 0.5)]
        midtone: f64,
        /// Input level that maps to 1
        #[arg(long, default_value_t = 1.0, allow_negative_numbers = true)]
        highlights: f64,
    },
    /// Apply a manual Generalized Hyperbolic Stretch
    Ghs {
        /// Logarithmic stretch factor S, from 0 through 20
        #[arg(long, default_value_t = 1.0)]
        stretch_factor: f64,
        /// Local intensity b, from -5 through 15
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        local_intensity: f64,
        /// Symmetry point SP, from 0 through 1
        #[arg(long, default_value_t = 0.0)]
        symmetry_point: f64,
        /// Shadow-protection boundary LP, no greater than SP
        #[arg(long, default_value_t = 0.0)]
        protect_shadows: f64,
        /// Highlight-protection boundary HP, no less than SP
        #[arg(long, default_value_t = 1.0)]
        protect_highlights: f64,
        /// Explicit input black point
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        black: f64,
        /// Explicit input white point
        #[arg(long, default_value_t = 1.0, allow_negative_numbers = true)]
        white: f64,
        /// Input between black (0) and white (1) where the curve leaves
        /// its SDR shape for an HDR picture's headroom. This command
        /// writes an SDR image, which is the same with or without it
        #[arg(long)]
        headroom_start: Option<f64>,
        /// Share of an HDR picture's headroom the brightest sample
        /// reaches, from 0 through 1. This command writes an SDR image,
        /// which is the same with or without it
        #[arg(long, default_value_t = 1.0)]
        headroom_strength: f64,
    },
    /// Resolve the existing median/MAD Auto-MTF model
    AutoMtf {
        #[arg(long, default_value_t = 0.2)]
        target_median: f64,
        #[arg(long, default_value_t = -2.8, allow_negative_numbers = true)]
        shadows_clip: f64,
    },
    /// Place the median exactly on a target with a closed-form curve from a
    /// robust black point
    MedianAnchor {
        /// Where the background median lands, between 0 and 1
        #[arg(long, default_value_t = 0.25)]
        target_median: f64,
        /// Black point in robust sigmas below the median
        #[arg(long, default_value_t = 2.7)]
        black_point_sigma: f64,
        /// Use the image minimum as the black point and clip no black
        #[arg(long)]
        no_black_clip: bool,
        /// Lift the tones above the target, from 0 through 0.9
        #[arg(long, default_value_t = 0.0)]
        curves_boost: f64,
        /// Compress highlights above the knee, from 0 through 1
        #[arg(long, default_value_t = 0.0)]
        hdr_amount: f64,
        /// Where highlight compression starts, between 0 and 1
        #[arg(long, default_value_t = 0.75)]
        hdr_knee: f64,
        /// Rescale so the brightest sample reaches 1
        #[arg(long)]
        normalize: bool,
    },
    /// Brighten in many small midtones passes, each held back by the
    /// sample's own brightness
    Masked {
        /// The level the background is brought to, between 0 and 1
        #[arg(long, default_value_t = 0.125)]
        target_background: f64,
        /// Least number of passes, from 1 through 1000; more run when the
        /// background is too dark for the curve to rise everywhere
        #[arg(long, default_value_t = 100)]
        iterations: u32,
        /// Share of the samples that the black point clips, counted past
        /// those at or below zero; from 0 to below 1
        #[arg(long, default_value_t = 0.0005)]
        clipping_fraction: f64,
        /// The background is the median of the samples above this level
        /// and below --background-high, once the black point is taken off
        #[arg(long, default_value_t = 0.0)]
        background_low: f64,
        /// Upper limit of the samples read as background, at most 1
        #[arg(long, default_value_t = 0.05)]
        background_high: f64,
    },
    /// Stretch luminance with a median anchor curve, treating large and fine
    /// structure apart
    Layered {
        /// Where the background median lands, between 0 and 1
        #[arg(long, default_value_t = 0.15)]
        target_background: f64,
        /// How close the black point sits to the median, from 0 through 1
        #[arg(long, default_value_t = 0.5)]
        aggressiveness: f64,
        /// How far star cores are compressed, from 0 through 1
        #[arg(long, default_value_t = 0.0)]
        dynamic_range_compression: f64,
        /// Size in pixels that splits large structure from detail, 8 through 1024
        #[arg(long, default_value_t = 256)]
        scale_separation: u32,
        /// How much of the background's slope detail on bright structure
        /// keeps, from 0 through 1
        #[arg(long, default_value_t = 0.0)]
        contrast_recovery: f64,
        /// The stretched level that becomes black, from 0 through 0.5, with
        /// the range above stretched to fill again
        #[arg(long, default_value_t = 0.0)]
        sky_floor: f64,
        /// How far the background is read from the image's darkest areas
        /// instead of its median, from 0 through 1. Raises faint light in an
        /// image that nebulosity fills
        #[arg(long, default_value_t = 0.0)]
        faint_light: f64,
        /// Saturation lift, from 0 through 1
        #[arg(long, default_value_t = 0.0)]
        saturation_amount: f64,
        /// How much the lift favors weakly colored pixels, from 0 through 1
        #[arg(long, default_value_t = 0.5)]
        saturation_boost: f64,
        /// Lift saturation evenly instead of scaling it by each pixel's value
        #[arg(long)]
        no_lightness_mask: bool,
    },
}

impl StretchModelArgs {
    fn model(&self) -> StretchModel {
        match *self {
            Self::Identity => StretchModel::Identity,
            Self::Linear { black, white } => StretchModel::Linear { black, white },
            Self::Asinh {
                black,
                white,
                strength,
            } => StretchModel::Asinh {
                black,
                white,
                strength,
            },
            Self::PercentileAsinh {
                black_percentile,
                white_percentile,
                strength,
            } => StretchModel::PercentileAsinh {
                black_percentile,
                white_percentile,
                strength,
            },
            Self::Mtf {
                shadows,
                midtone,
                highlights,
            } => StretchModel::Mtf {
                shadows,
                midtone,
                highlights,
            },
            Self::Ht {
                shadows,
                midtone,
                highlights,
            } => StretchModel::Ht {
                shadows,
                midtone,
                highlights,
            },
            Self::Ghs {
                stretch_factor,
                local_intensity,
                symmetry_point,
                protect_shadows,
                protect_highlights,
                black,
                white,
                headroom_start,
                headroom_strength,
            } => StretchModel::Ghs(GhsParams {
                stretch_factor,
                local_intensity,
                symmetry_point,
                protect_shadows,
                protect_highlights,
                black,
                white,
                headroom_start,
                headroom_strength,
            }),
            Self::AutoMtf {
                target_median,
                shadows_clip,
            } => StretchModel::AutoMtf(StretchParams {
                target_median,
                shadows_clip,
            }),
            Self::MedianAnchor {
                target_median,
                black_point_sigma,
                no_black_clip,
                curves_boost,
                hdr_amount,
                hdr_knee,
                normalize,
            } => StretchModel::MedianAnchor(MedianAnchorParams {
                target_median,
                black_point_sigma: (!no_black_clip).then_some(black_point_sigma),
                curves_boost,
                hdr_amount,
                hdr_knee,
                normalize,
            }),
            Self::Masked {
                target_background,
                iterations,
                clipping_fraction,
                background_low,
                background_high,
            } => StretchModel::Masked(MaskedParams {
                target_background,
                iterations,
                clipping_fraction,
                background_low,
                background_high,
            }),
            Self::Layered {
                target_background,
                aggressiveness,
                dynamic_range_compression,
                scale_separation,
                contrast_recovery,
                sky_floor,
                faint_light,
                saturation_amount,
                saturation_boost,
                no_lightness_mask,
            } => StretchModel::Layered(LayeredParams {
                target_background,
                aggressiveness,
                dynamic_range_compression,
                scale_separation,
                contrast_recovery,
                sky_floor,
                faint_light,
                saturation_amount,
                saturation_boost,
                lightness_mask: !no_lightness_mask,
            }),
        }
    }

    fn summary(&self) -> String {
        match *self {
            Self::Identity => "identity clamp to [0, 1]".to_string(),
            Self::Linear { black, white } => format!("linear black {black}, white {white}"),
            Self::Asinh {
                black,
                white,
                strength,
            } => format!("asinh black {black}, white {white}, strength {strength}"),
            Self::PercentileAsinh {
                black_percentile,
                white_percentile,
                strength,
            } => format!(
                "percentile asinh black {black_percentile}, white {white_percentile}, strength {strength}"
            ),
            Self::Mtf {
                shadows,
                midtone,
                highlights,
            } => format!("MTF shadows {shadows}, midtone {midtone}, highlights {highlights}"),
            Self::Ht {
                shadows,
                midtone,
                highlights,
            } => format!(
                "histogram transformation shadows {shadows}, midtone {midtone}, highlights {highlights}"
            ),
            Self::Ghs {
                stretch_factor,
                local_intensity,
                symmetry_point,
                protect_shadows,
                protect_highlights,
                black,
                white,
                ..
            } => format!(
                "generalized hyperbolic stretch factor {stretch_factor}, local intensity {local_intensity}, symmetry {symmetry_point}, shadow protection {protect_shadows}, highlight protection {protect_highlights}, black {black}, white {white}"
            ),
            Self::AutoMtf {
                target_median,
                shadows_clip,
            } => format!("auto MTF target median {target_median}, shadows clip {shadows_clip}"),
            Self::MedianAnchor {
                target_median,
                black_point_sigma,
                no_black_clip,
                curves_boost,
                hdr_amount,
                hdr_knee,
                normalize,
            } => format!(
                "median anchor target median {target_median}, black point {}, curves boost {curves_boost}, highlight compression {hdr_amount} above {hdr_knee}{}",
                if no_black_clip {
                    "at the minimum".to_string()
                } else {
                    format!("{black_point_sigma} sigma below the median")
                },
                if normalize { ", normalized" } else { "" }
            ),
            Self::Masked {
                target_background,
                iterations,
                clipping_fraction,
                background_low,
                background_high,
            } => format!(
                "masked target background {target_background}, {iterations} iterations, clipping fraction {clipping_fraction}, background between {background_low} and {background_high}"
            ),
            Self::Layered {
                target_background,
                aggressiveness,
                dynamic_range_compression,
                scale_separation,
                contrast_recovery,
                sky_floor,
                faint_light,
                saturation_amount,
                saturation_boost,
                no_lightness_mask,
            } => format!(
                "layered target background {target_background}, aggressiveness {aggressiveness}, dynamic range compression {dynamic_range_compression}, scale separation {scale_separation} px, contrast recovery {contrast_recovery}, sky floor {sky_floor}, faint light {faint_light}, saturation {saturation_amount} (boost {saturation_boost}{})",
                if no_lightness_mask {
                    ", no lightness mask"
                } else {
                    ""
                }
            ),
        }
    }
}

pub(crate) fn run(args: StretchArgs) -> Result<()> {
    crate::provenance::validate_path_roles([
        ("stretch input".into(), args.input.as_path()),
        ("stretch output".into(), args.output.as_path()),
    ])?;
    let mut frame = crate::common::open_frame(&args.input, "stretch input")?;
    let config = StretchConfig {
        model: args.model.model(),
        color_strategy: args.color_strategy.into(),
        max_analysis_samples: args.max_analysis_samples,
    };
    let mapped = args.sample_domain.prepare(
        &mut frame.image.data,
        frame.image.channels,
        &[&config.model],
    )?;
    let plan = config
        .resolve_for(&frame.image.data, frame.image.channels)
        .context("could not resolve stretch model")?;
    let shape = ImageShape::new(frame.image.width, frame.image.height, frame.image.channels);
    let pixels = plan
        .apply_u8_image(&frame.image.data, shape)
        .context("could not apply stretch model")?;
    crate::preview::write_display_image(
        &args.output,
        frame.image.width,
        frame.image.height,
        frame.image.channels,
        pixels,
    )?;
    crate::common::wrote(
        &args.output,
        format_args!(
            "{}, {}{}, display-referred",
            args.model.summary(),
            args.color_strategy.summary(),
            args.sample_domain.summary(mapped),
        ),
    );
    Ok(())
}
