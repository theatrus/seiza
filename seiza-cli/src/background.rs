use anyhow::{Context, Result};
use clap::{Args, ValueEnum};
use seiza_background::{
    BackgroundConfig, CorrectionMode, ModelConfig, fit_background_against_reference,
    fit_background_masked,
};
use seiza_fits::{HeaderValue, WriteHeaderCard};
use seiza_stacking::{LinearImage, write_linear_image_fits_f32, write_processed_image_fits_f32};
use std::path::PathBuf;

mod protection;
mod reference;
pub(crate) mod survey;

#[derive(Args)]
pub(crate) struct BackgroundArgs {
    /// Linear mono or RGB FITS or XISF input
    input: PathBuf,
    /// Corrected linear 32-bit floating-point FITS or XISF output
    #[arg(short, long)]
    output: PathBuf,
    /// Optional linear 32-bit floating-point FITS or XISF background model
    #[arg(long)]
    model_output: Option<PathBuf>,
    /// Optional JSON fit, sample, and rejection diagnostics
    #[arg(long)]
    diagnostics: Option<PathBuf>,
    /// Mono exclusion mask on the input grid. Nonzero or non-finite
    /// pixels are excluded from the fit and still receive the correction
    #[arg(long)]
    mask: Option<PathBuf>,
    #[command(flatten)]
    catalog: protection::CatalogArgs,
    /// Save the combined catalog and manual exclusion mask (1 = excluded)
    #[arg(long)]
    mask_output: Option<PathBuf>,
    /// Subtract an additive gradient or divide by a multiplicative field.
    /// Illumination uses divide by default
    #[arg(
        long,
        value_enum,
        default_value = "subtract",
        default_value_if("model", "illumination", "divide")
    )]
    mode: CorrectionModeArg,
    /// Background surface or automatic held-out model selection
    #[arg(
        long,
        value_enum,
        default_value = "automatic",
        default_value_if("survey", clap::builder::ArgPredicate::IsPresent, "wavelet")
    )]
    model: BackgroundModelArg,
    /// Correction strength from 0 (unchanged) to 1 (full correction)
    #[arg(long, default_value_t = 1.0)]
    strength: f64,
    /// Polynomial degree, or highest degree considered in automatic mode
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u8).range(0..=4))]
    degree: u8,
    /// Scale-independent regularization of non-constant coefficients
    #[arg(long, default_value_t = 1.0e-8)]
    ridge: f64,
    /// Thin-plate radial-basis smoothing; larger values give a stiffer surface
    #[arg(long, default_value_t = 0.01)]
    rbf_smoothing: f64,
    /// Maximum radial-basis control points
    #[arg(long, default_value_t = 192)]
    max_control_points: usize,
    /// Let automatic mode consider the flexible radial-basis model
    #[arg(long)]
    auto_rbf: bool,
    /// Validation-error gain needed to select a more flexible automatic model
    #[arg(long, default_value_t = 0.12)]
    minimum_improvement: f64,
    /// Smallest multiscale or wavelet gradient scale as a fraction of the
    /// image's longest side, from 1/64 to 1/2
    #[arg(long, default_value_t = 0.125)]
    scale: f64,
    /// Multiscale smoothing or wavelet noise suppression, 0 to 1
    #[arg(long, default_value_t = 0.5)]
    smoothness: f64,
    /// Multiscale model: how far a region one cell across is held to its
    /// surroundings, so the model passes under an object that size, 0 to 1
    #[arg(long, default_value_t = 1.0)]
    protection: f64,
    /// Linear image of the same sky and passband, free of gradients.
    /// Repeat to blend overlapping panels at a common photometric gain.
    /// Supply on the input grid or use --reproject-reference
    #[arg(long, group = "reference_source")]
    reference: Vec<PathBuf>,
    /// Fetch and align a mono reference from mdw or shassa (H-alpha),
    /// nsns-halpha, nsns-oiii or nsns-sii. Selects wavelet by default.
    /// NSNS is CC BY-NC-SA. SHASSA commercial use requires permission
    #[arg(long, group = "reference_source", conflicts_with = "reference")]
    survey: Option<seiza_background::survey::Survey>,
    #[command(flatten)]
    cache: survey::CacheArgs,
    /// Save the reference on the input grid, including any panel blending
    #[arg(long, requires = "reference_source")]
    reference_output: Option<PathBuf>,
    /// Align each reference using TAN or TAN-SIP plate solutions
    #[arg(long, requires = "reference_source")]
    reproject_reference: bool,
    /// Use this local star catalog to solve any missing WCS
    #[arg(long, value_name = "CATALOG")]
    solve_with: Option<PathBuf>,
    /// Known wavelet reference multipliers, one per channel separated by
    /// commas. By default shared structure sets each multiplier
    #[arg(long, requires = "reference_source", value_delimiter = ',')]
    reference_scale: Option<Vec<f64>>,
    /// Deterministic sample seeds along the longest image axis
    #[arg(long, default_value_t = 12)]
    samples_per_axis: usize,
    /// Sample-window radius in pixels (default: image-size dependent)
    #[arg(long)]
    sample_radius: Option<usize>,
    /// Local low-background search moves per seed
    #[arg(long, default_value_t = 4)]
    search_steps: usize,
    /// Robust sigma threshold for rejecting locally noisy windows
    #[arg(long, default_value_t = 3.5)]
    sample_rejection_sigma: f64,
    /// Robust sigma threshold for rejecting fit residuals
    #[arg(long, default_value_t = 3.0)]
    fit_rejection_sigma: f64,
    /// Maximum residual rejection and refit passes
    #[arg(long, default_value_t = 3)]
    fit_rejection_iterations: usize,
    /// Fractional image border excluded from sampling
    #[arg(long, default_value_t = 0.03)]
    border_fraction: f64,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BackgroundModelArg {
    Automatic,
    Polynomial,
    RadialBasis,
    Multiscale,
    /// Subtract the large-scale difference from a matched reference
    Wavelet,
    /// Divide out residual vignetting measured from a matched reference
    Illumination,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CorrectionModeArg {
    Subtract,
    Divide,
}

impl From<CorrectionModeArg> for CorrectionMode {
    fn from(value: CorrectionModeArg) -> Self {
        match value {
            CorrectionModeArg::Subtract => Self::Subtract,
            CorrectionModeArg::Divide => Self::Divide,
        }
    }
}

impl CorrectionModeArg {
    fn fits_name(self) -> &'static str {
        match self {
            Self::Subtract => "SUBTRACT",
            Self::Divide => "DIVIDE",
        }
    }
}

pub(crate) fn run(mut args: BackgroundArgs) -> Result<()> {
    if !args.strength.is_finite() || !(0.0..=1.0).contains(&args.strength) {
        anyhow::bail!("background correction strength must be finite and in [0, 1]");
    }
    if args.reference.len() > seiza_background::MAX_REFERENCE_PANELS {
        anyhow::bail!(
            "at most {} reference panels can be combined",
            seiza_background::MAX_REFERENCE_PANELS
        );
    }
    if args.reference_scale.is_some() && !matches!(args.model, BackgroundModelArg::Wavelet) {
        anyhow::bail!("--reference-scale requires --model wavelet");
    }
    if matches!(
        (args.model, args.mode),
        (BackgroundModelArg::Wavelet, CorrectionModeArg::Divide)
            | (
                BackgroundModelArg::Illumination,
                CorrectionModeArg::Subtract
            )
    ) {
        anyhow::bail!("use subtract for a wavelet gradient and divide for an illumination fit");
    }
    let objects = args.catalog.path()?;
    if args.mask_output.is_some() && objects.is_none() && args.mask.is_none() {
        anyhow::bail!("--mask-output requires a mask or catalog protection");
    }
    let align_reference = args.reproject_reference || args.survey.is_some();
    if args.solve_with.is_some() && !align_reference && objects.is_none() {
        anyhow::bail!(
            "--solve-with requires --reproject-reference, --survey or catalog protection"
        );
    }
    if (!args.reference.is_empty() || args.survey.is_some())
        && !matches!(
            args.model,
            BackgroundModelArg::Multiscale
                | BackgroundModelArg::Wavelet
                | BackgroundModelArg::Illumination
        )
    {
        anyhow::bail!("--reference or --survey needs --model multiscale, wavelet or illumination");
    }
    let mut inputs = vec![("background input", args.input.as_path())];
    if let Some(path) = &args.mask {
        inputs.push(("background mask", path.as_path()));
    }
    if let Some(path) = &objects {
        inputs.push(("object catalog", path.as_path()));
    }
    if let Some(index) = &args.cache.mdw_index {
        inputs.push(("MDW index", index.as_path()));
    }
    if let Some(path) = &args.solve_with {
        inputs.push(("star catalog", path.as_path()));
    }
    let mut outputs = vec![("background output", args.output.as_path())];
    if let Some(path) = &args.model_output {
        outputs.push(("background model output", path.as_path()));
    }
    if let Some(path) = &args.diagnostics {
        outputs.push(("background diagnostics", path.as_path()));
    }
    if let Some(path) = &args.reference_output {
        outputs.push(("aligned reference output", path.as_path()));
    }
    if let Some(path) = &args.mask_output {
        outputs.push(("background mask output", path.as_path()));
    }
    let validate = |paths: &[PathBuf]| -> Result<()> {
        let mut sources = inputs.clone();
        sources.extend(paths.iter().map(|p| ("background reference", p.as_path())));
        // A duplicate reference would give one panel twice the weight.
        crate::provenance::validate_path_roles(
            sources.iter().map(|(role, path)| ((*role).into(), *path)),
        )?;
        crate::provenance::validate_output_paths(&sources, &outputs)
    };
    validate(&args.reference)?;

    let mut frame = crate::common::open_frame(&args.input, "background input")?;
    if frame.bayer.is_some() {
        anyhow::bail!(
            "background extraction does not mix raw Bayer subchannels; debayer or stack {} first",
            args.input.display()
        );
    }
    let model = match args.model {
        BackgroundModelArg::Automatic => ModelConfig::Automatic {
            max_degree: args.degree,
            ridge: args.ridge,
            rbf_smoothing: args.rbf_smoothing,
            max_control_points: args.max_control_points,
            allow_radial_basis: args.auto_rbf,
            minimum_improvement: args.minimum_improvement,
        },
        BackgroundModelArg::Polynomial => ModelConfig::Polynomial {
            degree: args.degree,
            ridge: args.ridge,
        },
        BackgroundModelArg::RadialBasis => ModelConfig::RadialBasis {
            smoothing: args.rbf_smoothing,
            max_control_points: args.max_control_points,
        },
        BackgroundModelArg::Multiscale => ModelConfig::Multiscale {
            scale: args.scale,
            smoothness: args.smoothness,
            protection: args.protection,
        },
        BackgroundModelArg::Wavelet => ModelConfig::Wavelet {
            scale: args.scale,
            smoothness: args.smoothness,
            reference_scale: args.reference_scale,
        },
        BackgroundModelArg::Illumination => ModelConfig::Illumination,
    };
    let config = BackgroundConfig {
        model,
        samples_per_axis: args.samples_per_axis,
        sample_radius: args.sample_radius,
        search_steps: args.search_steps,
        sample_rejection_sigma: args.sample_rejection_sigma,
        fit_rejection_sigma: args.fit_rejection_sigma,
        fit_rejection_iterations: args.fit_rejection_iterations,
        border_fraction: args.border_fraction,
        protected_regions: Vec::new(),
    };
    config.validate()?;
    let mut mask = if let Some(path) = &args.mask {
        let mask = crate::common::open_frame(path, "background mask")?;
        if mask.bayer.is_some()
            || mask.image.channels != 1
            || mask.image.width != frame.image.width
            || mask.image.height != frame.image.height
        {
            anyhow::bail!("a background mask must be mono on the input pixel grid");
        }
        Some(
            mask.image
                .data
                .into_iter()
                .map(|v| v != 0.0)
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };
    let mut source_cards = Vec::new();
    if args.survey.is_some() && frame.image.channels != 1 {
        anyhow::bail!("--survey requires a mono narrowband target");
    }
    let solution = if align_reference || objects.is_some() {
        let (solution, cards) = reference::target_solution(&frame, args.solve_with.as_deref())?;
        source_cards.extend(cards);
        Some(solution)
    } else {
        None
    };
    let catalog = if let (Some(path), Some(wcs)) = (objects.as_deref(), solution.as_ref()) {
        let (combined, report) = args.catalog.protect(path, wcs, &frame.image, mask)?;
        source_cards.extend(report.cards());
        mask = Some(combined);
        Some(report)
    } else {
        None
    };
    if let (Some(survey), Some(wcs)) = (args.survey, solution.as_ref()) {
        let fields = survey::fetch(
            survey,
            wcs,
            frame.image.width,
            frame.image.height,
            &args.cache,
        )?;
        let paths = survey::cache_paths(&fields, survey, &args.cache);
        validate(&paths)?;
        source_cards.extend(survey::provenance(survey, &fields));
        args.reference = fields.into_iter().map(|field| field.path).collect();
    }
    let fit = if args.reference.is_empty() {
        fit_background_masked(
            &frame.image.data,
            frame.image.width,
            frame.image.height,
            frame.image.channels,
            mask.as_deref(),
            &config,
        )
        .context("could not fit background model")?
    } else {
        let reference = reference::prepare(
            &args.reference,
            &frame,
            solution.as_ref().filter(|_| align_reference),
            args.solve_with.as_deref(),
        )?;
        let fit = fit_background_against_reference(
            &frame.image.data,
            &reference.image.data,
            frame.image.width,
            frame.image.height,
            frame.image.channels,
            mask.as_deref(),
            &config,
        )
        .context("could not fit background model")?;
        source_cards.extend(reference.source_cards);
        if let Some(path) = &args.reference_output {
            let mut cards = source_cards.clone();
            cards.extend(reference.metadata);
            write_linear_image_fits_f32(path, &reference.image, &frame.headers, &cards)
                .with_context(|| format!("could not write {}", path.display()))?;
        }
        fit
    };

    if let (Some(path), Some(mask)) = (&args.mask_output, mask) {
        let image = LinearImage::new(
            frame.image.width,
            frame.image.height,
            1,
            mask.into_iter().map(|v| f32::from(u8::from(v))).collect(),
        )?;
        let mut headers = source_cards.clone();
        headers.push(
            WriteHeaderCard::new("SEIZABG", HeaderValue::String("MASK".into()))
                .with_comment("1 excludes this pixel from background estimation"),
        );
        write_linear_image_fits_f32(path, &image, &frame.headers, &headers)
            .with_context(|| format!("could not write {}", path.display()))?;
    }
    let cards = |operation| {
        let mut cards = operation_cards(operation, args.strength, &fit);
        cards.extend_from_slice(&source_cards);
        cards
    };
    if let Some(path) = &args.model_output {
        let image = LinearImage::new(
            frame.image.width,
            frame.image.height,
            frame.image.channels,
            fit.render_model()
                .context("could not render background model")?,
        )?;
        let cards = cards("MODEL");
        write_processed_image_fits_f32(path, &image, &frame.headers, &cards)
            .with_context(|| format!("could not write {}", path.display()))?;
    }
    fit.correct_in_place_with_strength(&mut frame.image.data, args.mode.into(), args.strength)
        .context("could not apply background correction")?;
    let cards = cards(args.mode.fits_name());
    write_processed_image_fits_f32(&args.output, &frame.image, &frame.headers, &cards)
        .with_context(|| format!("could not write {}", args.output.display()))?;
    if let Some(path) = &args.diagnostics {
        #[derive(serde::Serialize)]
        struct Diagnostics<'a> {
            #[serde(flatten)]
            fit: &'a seiza_background::BackgroundFit,
            #[serde(skip_serializing_if = "Option::is_none")]
            catalog: Option<protection::Report>,
        }
        crate::provenance::write_json_atomic(path, &Diagnostics { fit: &fit, catalog })
            .with_context(|| format!("could not write {}", path.display()))?;
    }

    crate::common::wrote(
        &args.output,
        format_args!(
            "{} model, {} of {} samples accepted, {} correction at {:.0}%",
            fit.model.family_name(),
            fit.diagnostics.accepted_samples,
            fit.diagnostics.candidate_samples,
            args.mode.fits_name().to_ascii_lowercase(),
            args.strength * 100.0,
        ),
    );
    Ok(())
}

fn operation_cards(
    operation: &str,
    strength: f64,
    fit: &seiza_background::BackgroundFit,
) -> Vec<WriteHeaderCard> {
    let mut cards = vec![
        WriteHeaderCard::new("SEIZABG", HeaderValue::String(operation.into()))
            .with_comment("Seiza background operation"),
        WriteHeaderCard::new("SEIZATRF", HeaderValue::String("LINEAR".into()))
            .with_comment("linear sample transfer"),
        WriteHeaderCard::new(
            "BGMODEL",
            HeaderValue::String(fit.model.family_name().to_ascii_uppercase()),
        )
        .with_comment("background surface family"),
        WriteHeaderCard::new("BGSTR", HeaderValue::Float(strength))
            .with_comment("background correction strength"),
        WriteHeaderCard::new(
            "BGSAMP",
            HeaderValue::Integer(
                i64::try_from(fit.diagnostics.accepted_samples).unwrap_or(i64::MAX),
            ),
        )
        .with_comment("accepted background samples"),
    ];
    if let seiza_background::FittedModel::Polynomial { degree, .. } = &fit.model {
        cards.push(
            WriteHeaderCard::new("BGDEG", HeaderValue::Integer(i64::from(*degree)))
                .with_comment("background polynomial degree"),
        );
    }
    if let Some(matching) = &fit.diagnostics.matching {
        let method = match matching.mode {
            CorrectionMode::Subtract => "WAVELET",
            CorrectionMode::Divide => "ILLUMINATION",
        };
        cards.push(
            WriteHeaderCard::new("BGREF", HeaderValue::String(method.into()))
                .with_comment("reference correction method"),
        );
        cards.push(
            WriteHeaderCard::new("BGCOVER", HeaderValue::Float(matching.coverage))
                .with_comment("fraction of usable reference cells"),
        );
    }
    cards
}
