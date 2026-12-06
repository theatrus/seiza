use crate::preview::{PreviewTransfer, write_preview};
use crate::provenance::validate_path_roles;
use anyhow::{Context, Result};
use clap::{Args, Subcommand, ValueEnum};
use seiza_compose::{
    ColorComposition, ColorCrop, ColorNormalization, ColorOptions, ColorTransfer, ForaxxOptions,
    LrgbLuminance, NarrowbandPalette, RgbLuminance, combine_lrgb, combine_narrowband, combine_rgb,
    combine_super_lrgb, combine_super_rgb, write_color_fits_f32,
};
use seiza_stacking::{
    FitsFrame, LinearImage, Registrar, RegistrationOptions, resample_to_reference_with_gpu,
};
use std::path::{Path, PathBuf};

#[derive(Args)]
pub(crate) struct ColorArgs {
    #[command(subcommand)]
    command: ColorCommand,
}

#[derive(Subcommand)]
enum ColorCommand {
    /// Project signed residuals or blend prepared starless display structures
    Blend(crate::emission::BlendArgs),
    /// Fit and subtract continuum on aligned linear mono images
    Continuum(crate::continuum::ContinuumArgs),
    /// Balance prepared display planes ordered H-alpha/OIII/SII
    Balance(DisplayBalanceArgs),
    /// Reduce display green excess before independently restoring stars
    ReduceGreen(ReduceGreenArgs),
    /// Screen display RGB stars onto a starless display nebula
    ScreenStars(ScreenStarsArgs),
    /// Extract linear RGB stars and apply an independent rational star stretch
    StarStretch(StarStretchArgs),
    /// Screen an already stretched RGB stars-only layer over a display nebula
    ScreenStarLayer(ScreenStarLayerArgs),
    /// Put a comet stack over the star field of a stack made on the stars
    Comet(crate::comet::CompositeArgs),
    /// Split a one-shot-color stack into red, green and blue channel stacks,
    /// or into the emission lines a dual-band filter passes
    Bands(crate::osc_bands::BandsArgs),
    /// Combine red, green, and blue mono stacks
    Rgb(RgbArgs),
    /// Combine luminance, red, green, and blue mono stacks
    Lrgb(LrgbArgs),
    /// Map H-alpha, OIII, and optional SII stacks into a false-color palette
    Narrowband(NarrowbandArgs),
}

#[derive(Args)]
struct DisplayBalanceArgs {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    report: Option<PathBuf>,
    /// Third plane duplicates OIII, rather than supplying SII
    #[arg(long)]
    hoo: bool,
    #[arg(long, default_value_t = 1.0)]
    shadow_protection: f64,
    #[arg(long, default_value_t = 1.0)]
    oiii_boost: f64,
    #[arg(long, default_value_t = 1.0)]
    sii_boost: f64,
    /// Exclude detected stars from balance statistics within this radius
    #[arg(long)]
    star_mask_radius: Option<f64>,
}

#[derive(Args)]
struct ReduceGreenArgs {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 0.5)]
    amount: f64,
}
fn run_reduce_green(args: ReduceGreenArgs) -> Result<()> {
    validate_path_roles([
        ("input".into(), args.input.as_path()),
        ("output".into(), args.output.as_path()),
    ])?;
    let mut frame = FitsFrame::open(&args.input)?;
    if !frame.headers.iter().any(|(k,v)| k.eq_ignore_ascii_case("SEIZATRF") && matches!(v, seiza_fits::HeaderValue::String(tag) if tag.trim().eq_ignore_ascii_case("DISPLAY"))) { anyhow::bail!("Green reduction needs SEIZATRF=DISPLAY"); }
    seiza_stacking::reduce_green_excess(&mut frame.image, args.amount)?;
    write_display(&args.output, &frame)
}

#[derive(Args)]
struct ScreenStarsArgs {
    /// RGB star-layer reduction (0 keeps stars; 1 draws each star at half its size)
    #[arg(long, default_value_t = 0.0)]
    reduction: f64,
    #[arg(long)]
    nebula: PathBuf,
    #[arg(long)]
    original_rgb: PathBuf,
    #[arg(long)]
    starless_rgb: PathBuf,
    #[arg(long)]
    output: PathBuf,
}

#[derive(Args)]
struct StarStretchArgs {
    #[arg(long)]
    original_rgb: PathBuf,
    #[arg(long)]
    starless_rgb: PathBuf,
    #[arg(long)]
    output: PathBuf,
    /// Rational tone amount [0,8]. Lower values make stars fainter
    #[arg(long, default_value_t = 5.0)]
    amount: f64,
}
#[derive(Args)]
struct ScreenStarLayerArgs {
    #[arg(long)]
    nebula: PathBuf,
    #[arg(long)]
    stars: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 0.0)]
    reduction: f64,
}
fn run_star_stretch(args: StarStretchArgs) -> Result<()> {
    validate_path_roles([
        ("original RGB".into(), args.original_rgb.as_path()),
        ("starless RGB".into(), args.starless_rgb.as_path()),
        ("output".into(), args.output.as_path()),
    ])?;
    let mut original = FitsFrame::open(&args.original_rgb)?;
    let starless = FitsFrame::open(&args.starless_rgb)?;
    for frame in [&original, &starless] {
        if frame.headers.iter().any(|(k,v)| k.eq_ignore_ascii_case("SEIZATRF") && matches!(v,seiza_fits::HeaderValue::String(tag) if tag.trim().eq_ignore_ascii_case("DISPLAY"))) { anyhow::bail!("Star stretching requires linear RGB before any display stretch"); }
    }
    original.image =
        seiza_compose::stretch_rgb_stars(&original.image, &starless.image, args.amount)?;
    write_display(&args.output, &original)
}
fn run_screen_star_layer(args: ScreenStarLayerArgs) -> Result<()> {
    validate_path_roles([
        ("nebula".into(), args.nebula.as_path()),
        ("stars".into(), args.stars.as_path()),
        ("output".into(), args.output.as_path()),
    ])?;
    let mut nebula = FitsFrame::open(&args.nebula)?;
    let stars = FitsFrame::open(&args.stars)?;
    for frame in [&nebula, &stars] {
        if !frame.headers.iter().any(|(k,v)| k.eq_ignore_ascii_case("SEIZATRF") && matches!(v,seiza_fits::HeaderValue::String(tag) if tag.trim().eq_ignore_ascii_case("DISPLAY"))) { anyhow::bail!("Star screening requires SEIZATRF=DISPLAY on both inputs"); }
    }
    seiza_compose::screen_rgb_star_layer(&mut nebula.image, &stars.image, args.reduction)?;
    write_display(&args.output, &nebula)
}

fn run_balance(args: DisplayBalanceArgs) -> Result<()> {
    let mut paths = vec![
        ("input".into(), args.input.as_path()),
        ("output".into(), args.output.as_path()),
    ];
    if let Some(report) = &args.report {
        paths.push(("report".into(), report.as_path()));
    }
    validate_path_roles(paths)?;
    let mut frame = FitsFrame::open(&args.input)?;
    let options = seiza_compose::NarrowbandBalanceOptions {
        has_sii: !args.hoo,
        shadow_protection: args.shadow_protection,
        oiii_boost: args.oiii_boost,
        sii_boost: args.sii_boost,
        star_mask_radius: args.star_mask_radius,
        ..Default::default()
    };
    let report = seiza_compose::balance_narrowband(&mut frame.image, &options)?;
    write_display(&args.output, &frame)?;
    if let Some(path) = args.report {
        crate::provenance::write_json_atomic(&path, &report)?;
    }
    Ok(())
}

fn run_screen_stars(args: ScreenStarsArgs) -> Result<()> {
    validate_path_roles([
        ("nebula".into(), args.nebula.as_path()),
        ("original RGB".into(), args.original_rgb.as_path()),
        ("starless RGB".into(), args.starless_rgb.as_path()),
        ("output".into(), args.output.as_path()),
    ])?;
    let mut nebula = FitsFrame::open(&args.nebula)?;
    let original = FitsFrame::open(&args.original_rgb)?;
    let starless = FitsFrame::open(&args.starless_rgb)?;
    seiza_compose::screen_rgb_stars_reduced(
        &mut nebula.image,
        &original.image,
        &starless.image,
        args.reduction,
    )?;
    write_display(&args.output, &nebula)
}

fn write_display(path: &Path, frame: &FitsFrame) -> Result<()> {
    seiza_stacking::write_processed_image_fits_f32(
        path,
        &frame.image,
        &frame.headers,
        &[seiza_fits::WriteHeaderCard::new(
            "SEIZATRF",
            seiza_fits::HeaderValue::String("DISPLAY".into()),
        )
        .with_comment("nonlinear display samples")],
    )?;
    Ok(())
}

#[derive(Args)]
struct RgbArgs {
    #[command(flatten)]
    common: CommonArgs,
    #[arg(long)]
    red: PathBuf,
    #[arg(long)]
    green: PathBuf,
    #[arg(long)]
    blue: PathBuf,
    /// How the target luminance is formed
    #[arg(long, value_enum, default_value = "native")]
    luminance_mode: RgbLuminanceModeArg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum RgbLuminanceModeArg {
    /// Keep the composed channels as they are
    Native,
    /// Scale the triplet to a synthetic luminance of R + G + B
    Super,
}

#[derive(Args)]
struct LrgbArgs {
    #[command(flatten)]
    common: CommonArgs,
    #[arg(long)]
    luminance: PathBuf,
    #[arg(long)]
    red: PathBuf,
    #[arg(long)]
    green: PathBuf,
    #[arg(long)]
    blue: PathBuf,
    /// How the target luminance is formed
    #[arg(long, value_enum, default_value = "replace")]
    luminance_mode: LuminanceModeArg,
    /// Fraction of output luminance supplied by L in replace mode
    #[arg(long, default_value_t = 1.0)]
    luminance_weight: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum LuminanceModeArg {
    /// Replace RGB luminance with a weighted L channel
    Replace,
    /// Set target luminance to L + R + G + B
    Super,
}

#[derive(Args)]
struct NarrowbandArgs {
    #[command(flatten)]
    common: CommonArgs,
    #[arg(long)]
    ha: PathBuf,
    #[arg(long)]
    oiii: PathBuf,
    /// Required by three-filter palettes; unnecessary for HOO/Foraxx-HOO
    #[arg(long)]
    sii: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "sho")]
    palette: PaletteArg,
    /// Display level assigned to each channel median before Foraxx composition
    #[arg(long, default_value_t = 0.2)]
    foraxx_target_median: f32,
    /// Normal-equivalent MADs below the median used as the Foraxx black point
    #[arg(long, default_value_t = -2.8, allow_negative_numbers = true)]
    foraxx_shadows_clip: f32,
    /// Standard deviation, in pixels, of the Gaussian blur applied to the
    /// Foraxx blend factors; 0 applies none
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    foraxx_mask_smoothing: f32,
}

#[derive(Args)]
struct CommonArgs {
    /// RGB 32-bit floating-point FITS output
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Quick-look PNG output
    #[arg(long)]
    preview: Option<PathBuf>,
    /// Per-channel scaling before composition
    #[arg(long, value_enum, default_value = "percentile")]
    normalization: ColorNormalizationArg,
    /// Robust black point in the range 0..1
    #[arg(long, default_value_t = 0.001)]
    black_percentile: f32,
    /// Robust white point in the range 0..1
    #[arg(long, default_value_t = 0.995)]
    white_percentile: f32,
    /// Maximum samples per channel used to estimate percentile levels
    #[arg(long, default_value_t = 1_000_000)]
    normalization_samples: usize,
    /// Trim the output to the area every channel covers
    #[arg(long, value_enum, default_value = "none")]
    crop: CropArg,
    /// Trust that input channel stacks already share an identical pixel grid
    #[arg(long)]
    no_register: bool,
    /// Maximum RMS residual for cross-filter registration
    #[arg(long, default_value_t = 2.0)]
    max_registration_rms: f64,
    /// Pixel floor for maximum cross-filter drift
    #[arg(
        long,
        default_value_t = RegistrationOptions::DEFAULT_MAXIMUM_DRIFT_PIXELS
    )]
    max_registration_drift: f64,
    /// Fraction of the larger reference dimension allowed for cross-filter drift
    #[arg(
        long,
        default_value_t = RegistrationOptions::DEFAULT_MAXIMUM_DRIFT_FRACTION
    )]
    max_registration_drift_fraction: f64,
    #[command(flatten)]
    gpu: crate::common::GpuArgs,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ColorNormalizationArg {
    None,
    Percentile,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CropArg {
    /// Keep the whole reference grid; uncovered pixels stay blank
    None,
    /// Keep the bounding box of the covered pixels
    Bounds,
    /// Keep the largest rectangle every channel covers in full
    Inscribed,
}

impl From<CropArg> for ColorCrop {
    fn from(value: CropArg) -> Self {
        match value {
            CropArg::None => Self::None,
            CropArg::Bounds => Self::Bounds,
            CropArg::Inscribed => Self::Inscribed,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum PaletteArg {
    Sho,
    Soh,
    Hso,
    Hos,
    Osh,
    Ohs,
    Hoo,
    ForaxxSho,
    ForaxxHoo,
}

impl From<PaletteArg> for NarrowbandPalette {
    fn from(value: PaletteArg) -> Self {
        match value {
            PaletteArg::Sho => Self::Sho,
            PaletteArg::Soh => Self::Soh,
            PaletteArg::Hso => Self::Hso,
            PaletteArg::Hos => Self::Hos,
            PaletteArg::Osh => Self::Osh,
            PaletteArg::Ohs => Self::Ohs,
            PaletteArg::Hoo => Self::Hoo,
            PaletteArg::ForaxxSho => Self::ForaxxSho,
            PaletteArg::ForaxxHoo => Self::ForaxxHoo,
        }
    }
}

pub(crate) fn run(args: ColorArgs) -> Result<()> {
    match args.command {
        ColorCommand::Blend(args) => crate::emission::run(args),
        ColorCommand::Continuum(args) => crate::continuum::run(args),
        ColorCommand::Balance(args) => run_balance(args),
        ColorCommand::ReduceGreen(args) => run_reduce_green(args),
        ColorCommand::ScreenStars(args) => run_screen_stars(args),
        ColorCommand::StarStretch(args) => run_star_stretch(args),
        ColorCommand::ScreenStarLayer(args) => run_screen_star_layer(args),
        ColorCommand::Comet(args) => crate::comet::composite(args),
        ColorCommand::Bands(args) => crate::osc_bands::run(args),
        ColorCommand::Rgb(args) => run_rgb(args),
        ColorCommand::Lrgb(args) => run_lrgb(args),
        ColorCommand::Narrowband(args) => run_narrowband(args),
    }
}

fn run_rgb(args: RgbArgs) -> Result<()> {
    validate_paths(
        &args.common,
        &[
            ("red", &args.red),
            ("green", &args.green),
            ("blue", &args.blue),
        ],
    )?;
    let red = open(&args.red, "red")?;
    let green = open(&args.green, "green")?;
    let blue = open(&args.blue, "blue")?;
    let registrar = args.common.registrar(&red.image)?;
    // Comet stacks on one grid, left as they are, make a comet picture.
    let comet = args
        .common
        .no_register
        .then(|| {
            crate::comet::StackedComet::joined(
                &[&red.headers, &green.headers, &blue.headers]
                    .map(|headers| crate::comet::StackedComet::from_headers(headers)),
            )
        })
        .flatten();
    let green = args
        .common
        .align(registrar.as_ref(), green.image, &red.image, "green")?;
    let blue = args
        .common
        .align(registrar.as_ref(), blue.image, &red.image, "blue")?;
    let options = args.common.options();
    let mode = match args.luminance_mode {
        RgbLuminanceModeArg::Native => RgbLuminance::Native,
        RgbLuminanceModeArg::Super => RgbLuminance::Super,
    };
    let composition = match mode {
        RgbLuminance::Native => combine_rgb(&red.image, &green, &blue, &options)?,
        RgbLuminance::Super => combine_super_rgb(&red.image, &green, &blue, &options)?,
    };
    report_crop(&composition);
    write_outputs(&args.common, &composition, &red.headers, mode.label())?;
    let uncropped =
        (composition.image.width, composition.image.height) == (red.image.width, red.image.height);
    if let (Some(comet), Some(output), true) = (comet, args.common.output.as_deref(), uncropped) {
        comet.write_into(output)?;
    }
    Ok(())
}

fn run_lrgb(args: LrgbArgs) -> Result<()> {
    let mode = LrgbLuminance::new(
        args.luminance_mode == LuminanceModeArg::Super,
        Some(args.luminance_weight),
    )?;
    validate_paths(
        &args.common,
        &[
            ("luminance", &args.luminance),
            ("red", &args.red),
            ("green", &args.green),
            ("blue", &args.blue),
        ],
    )?;
    let luminance = open(&args.luminance, "luminance")?;
    let red = open(&args.red, "red")?;
    let green = open(&args.green, "green")?;
    let blue = open(&args.blue, "blue")?;
    let registrar = args.common.registrar(&luminance.image)?;
    let red = args
        .common
        .align(registrar.as_ref(), red.image, &luminance.image, "red")?;
    let green = args
        .common
        .align(registrar.as_ref(), green.image, &luminance.image, "green")?;
    let blue = args
        .common
        .align(registrar.as_ref(), blue.image, &luminance.image, "blue")?;
    let options = args.common.options();
    let composition = match mode {
        LrgbLuminance::Replace { luminance_weight } => combine_lrgb(
            &luminance.image,
            &red,
            &green,
            &blue,
            luminance_weight,
            &options,
        )?,
        LrgbLuminance::Super => {
            combine_super_lrgb(&luminance.image, &red, &green, &blue, &options)?
        }
    };
    report_crop(&composition);
    write_outputs(&args.common, &composition, &luminance.headers, mode.label())
}

fn run_narrowband(args: NarrowbandArgs) -> Result<()> {
    let palette = NarrowbandPalette::from(args.palette);
    palette
        .check_sii(args.sii.is_some())
        .context("--palette and --sii disagree")?;
    let sii_path = if palette.requires_sii() {
        args.sii.as_ref()
    } else {
        None
    };
    let mut inputs = vec![("H-alpha", &args.ha), ("OIII", &args.oiii)];
    if let Some(sii) = sii_path {
        inputs.push(("SII", sii));
    }
    validate_paths(&args.common, &inputs)?;
    let ha = open(&args.ha, "H-alpha")?;
    let oiii = open(&args.oiii, "OIII")?;
    let sii = sii_path
        .map(PathBuf::as_path)
        .map(|path| open(path, "SII"))
        .transpose()?;
    let registrar = args.common.registrar(&ha.image)?;
    let oiii = args
        .common
        .align(registrar.as_ref(), oiii.image, &ha.image, "OIII")?;
    let sii = sii
        .map(|frame| {
            args.common
                .align(registrar.as_ref(), frame.image, &ha.image, "SII")
        })
        .transpose()?;
    let composition = combine_narrowband(
        &ha.image,
        &oiii,
        sii.as_ref(),
        palette,
        &args.common.options(),
        &ForaxxOptions {
            target_median: args.foraxx_target_median,
            shadows_clip: args.foraxx_shadows_clip,
            mask_smoothing: args.foraxx_mask_smoothing,
        },
    )?;
    report_crop(&composition);
    write_outputs(&args.common, &composition, &ha.headers, palette.name())
}

impl CommonArgs {
    fn options(&self) -> ColorOptions {
        let normalization = match self.normalization {
            ColorNormalizationArg::None => ColorNormalization::None,
            ColorNormalizationArg::Percentile => ColorNormalization::Percentile {
                black_percentile: self.black_percentile,
                white_percentile: self.white_percentile,
                max_samples: self.normalization_samples,
            },
        };
        ColorOptions {
            normalization,
            crop: self.crop.into(),
            ..ColorOptions::default()
        }
    }

    fn registrar(&self, reference: &LinearImage) -> Result<Option<Registrar>> {
        if self.no_register {
            return Ok(None);
        }
        crate::common::validate_registration_flags(
            self.max_registration_rms,
            self.max_registration_drift,
            self.max_registration_drift_fraction,
        )?;
        let options = RegistrationOptions {
            maximum_drift_pixels: self.max_registration_drift,
            maximum_drift_fraction: self.max_registration_drift_fraction,
            // The channels are resampled through the similarity alone, so
            // the match it reports must be the similarity's.
            model: seiza_stacking::RegistrationModel::Similarity,
            ..RegistrationOptions::default()
        };
        Ok(Some(Registrar::new_with_gpu(
            reference,
            options,
            &self.gpu.options(),
        )?))
    }

    fn align(
        &self,
        registrar: Option<&Registrar>,
        source: LinearImage,
        reference: &LinearImage,
        role: &str,
    ) -> Result<LinearImage> {
        let Some(registrar) = registrar else {
            return Ok(source);
        };
        let registration = registrar
            .register(&source)
            .with_context(|| format!("failed to register {role} to the reference channel"))?;
        if registration.rms_error_pixels > self.max_registration_rms {
            anyhow::bail!(
                "{role} registration RMS {:.3}px exceeds {:.3}px",
                registration.rms_error_pixels,
                self.max_registration_rms
            );
        }
        println!(
            "registered {role}: {:.3}px RMS, {:.1}px drift, {:.3}deg rotation, {} stars",
            registration.rms_error_pixels,
            registration.drift_pixels,
            registration.transform.rotation_radians.to_degrees(),
            registration.matched_stars,
        );
        Ok(resample_to_reference_with_gpu(
            &source,
            reference.width,
            reference.height,
            registration.transform,
            &self.gpu.options(),
        )?)
    }
}

fn report_crop(composition: &ColorComposition) {
    let Some(report) = composition.crop.as_ref() else {
        return;
    };
    let region = report.region;
    println!(
        "cropped to {}x{} at ({}, {}) of {}x{}: {:.1}% kept",
        region.width,
        region.height,
        region.x,
        region.y,
        report.grid_width,
        report.grid_height,
        report.retained_fraction() * 100.0,
    );
    for channel in report.off_center() {
        eprintln!(
            "warning: {} sits {:.0}px ({:+.0}, {:+.0}) off center from the other \
             channels and bounds the crop",
            channel.name,
            channel.center_offset_pixels(),
            channel.center_offset_x,
            channel.center_offset_y,
        );
    }
}

fn open(path: &Path, role: &str) -> Result<FitsFrame> {
    crate::common::open_frame(path, &format!("{role} stack"))
}

fn validate_paths(common: &CommonArgs, inputs: &[(&str, &PathBuf)]) -> Result<()> {
    if common.output.is_none() && common.preview.is_none() {
        anyhow::bail!("pass --output, --preview, or both");
    }
    let mut roles = inputs
        .iter()
        .map(|(role, path)| ((*role).to_owned(), path.as_path()))
        .collect::<Vec<_>>();
    if let Some(output) = common.output.as_deref() {
        roles.push(("color FITS output".into(), output));
    }
    if let Some(preview) = common.preview.as_deref() {
        roles.push(("color preview output".into(), preview));
    }
    validate_path_roles(roles)
}

fn write_outputs(
    common: &CommonArgs,
    composition: &ColorComposition,
    reference_headers: &[(String, seiza_fits::HeaderValue)],
    label: &str,
) -> Result<()> {
    if let Some(output) = common.output.as_deref() {
        write_color_fits_f32(output, composition, reference_headers, label)?;
        crate::common::wrote(
            output,
            format_args!(
                "{label} RGB f32 ({})",
                composition.transfer.fits_name().to_ascii_lowercase()
            ),
        );
    }
    if let Some(preview) = common.preview.as_deref() {
        let transfer = match composition.transfer {
            ColorTransfer::LinearLight => PreviewTransfer::LinearLight,
            ColorTransfer::DisplayReferred => PreviewTransfer::DisplayReferred,
        };
        write_preview(&composition.image, preview, transfer)?;
        crate::common::wrote(preview, format_args!("{label} quick-look PNG"));
    }
    Ok(())
}
