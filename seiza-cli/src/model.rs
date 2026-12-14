//! `seiza model`: run and manage learned models.

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use seiza_model::{
    Backend, BackendOptions, DenoiseOptions, FileError, GalaxyEllipse, KeptShares, ModelBundle,
    ModelError, ModelStore, NoiseBands, NoiseModel, Precision, Progress, Published,
    RestorationArea, RestorationImage, SharpenModel, SharpenOptions, StarTrack, StarlessFiles,
    StarlessLayer, StarlessModel, StarlessOptions, Task, runtime_info,
};
use seiza_stars::CatalogueStar;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Args)]
pub(crate) struct ModelArgs {
    #[command(subcommand)]
    command: ModelCommand,
}

#[derive(Subcommand)]
enum ModelCommand {
    /// Take the noise out of a linear FITS image, keeping a share of it
    Denoise(Box<DenoiseArgs>),
    /// Sharpen a linear FITS image: bring its stars, and everything else, to
    /// a share of their width
    Sharpen(Box<SharpenArgs>),
    /// Take the stars out of a linear FITS image: the starless image, and
    /// its stars, diffraction spikes and galaxies as layers that add back to
    /// it
    Starless(Box<StarlessArgs>),
    /// Show which backends run here, and why the others do not
    Backends(RuntimeArgs),
    /// List the installed models
    List,
    /// Install a published model, or a bundle from a directory, once its
    /// hashes match
    Install {
        /// A published model's name, such as noise-v1-d33, which is
        /// downloaded from downloads.seiza.fyi; or a directory holding a
        /// bundle's card.json and graphs (default: the latest published noise
        /// model)
        #[arg(value_name = "NAME|PATH")]
        model: Option<String>,
    },
    /// Check installed models against their cards
    Verify {
        /// Only this model, installed or a bundle's directory (default: every
        /// installed model)
        name: Option<String>,
    },
    /// Remove an installed model
    Remove {
        /// The model's name
        name: String,
    },
}

#[derive(Args)]
struct RuntimeArgs {
    /// ONNX Runtime's library, in place of searching for it
    #[arg(long, value_name = "PATH")]
    onnxruntime: Option<PathBuf>,
}

#[derive(Args)]
struct DenoiseArgs {
    /// Calibrated, stacked linear mono or RGB FITS or XISF input, from any
    /// stacker
    input: PathBuf,
    /// Denoised linear 32-bit floating-point FITS output
    #[arg(short, long)]
    output: PathBuf,
    /// An installed model's name, or a bundle's directory (default: the one
    /// installed noise model, or, with none installed, the latest published
    /// one, which is fetched first)
    #[arg(long, value_name = "NAME|PATH")]
    model: Option<String>,
    /// What runs the model (default: the best this machine has)
    #[arg(long)]
    backend: Option<Backend>,
    /// A tile's side in pixels (default: the backend's); it does not change
    /// the result
    #[arg(long)]
    tile: Option<usize>,
    /// The graph's precision (default: the backend's)
    #[arg(long)]
    precision: Option<Precision>,
    /// DXGI adapter index for DirectML.
    #[arg(long, value_name = "INDEX")]
    device_id: Option<i32>,
    /// The share of the pixel-scale grain the model finds that is taken out
    #[arg(long, default_value_t = 0.7)]
    high_amount: f32,
    /// The share of the wider mottle the model finds that is taken out
    #[arg(long, default_value_t = 0.9)]
    low_amount: f32,
    /// The Gaussian scale in pixels dividing the grain from the mottle
    #[arg(long, default_value_t = 5.0)]
    band_scale: f32,
    #[command(flatten)]
    runtime: RuntimeArgs,
}

#[derive(Args)]
struct SharpenArgs {
    /// Calibrated, stacked linear mono or RGB FITS or XISF input, from any
    /// stacker
    input: PathBuf,
    /// Sharpened linear 32-bit floating-point FITS output
    #[arg(short, long)]
    output: PathBuf,
    /// An installed model's name, or a bundle's directory (default: the one
    /// installed sharpening model)
    #[arg(long, value_name = "NAME|PATH")]
    model: Option<String>,
    /// What runs the model (default: the best this machine has)
    #[arg(long)]
    backend: Option<Backend>,
    /// A tile's side in pixels (default: the backend's); it does not change
    /// the result
    #[arg(long)]
    tile: Option<usize>,
    /// The graph's precision (default: the backend's)
    #[arg(long)]
    precision: Option<Precision>,
    /// DXGI adapter index for DirectML.
    #[arg(long, value_name = "INDEX")]
    device_id: Option<i32>,
    /// The share of its width every star is brought to, above 0 and at most
    /// 1, never below the model's floor in pixels (default: the model's)
    #[arg(long)]
    stars: Option<f32>,
    /// The share asked of everything that is not a star (default: the
    /// model's)
    #[arg(long)]
    rest: Option<f32>,
    /// How hard the finest part of the change is held back where it lies
    /// under the noise, in multiples of the image's noise; 0 keeps all of it
    #[arg(long, default_value_t = 0.0)]
    rolloff: f32,
    /// How hard the broad part of the change, between 4 and 16 px, is held
    /// back where it lies under the noise, in multiples of the noise the
    /// image's noise has in that band; 0 keeps all of it
    #[arg(long, default_value_t = 0.0, value_name = "AMOUNT")]
    hold_noise: f32,
    /// The share asked of everything that is not a star on the binned image,
    /// where the model's card has a scaled pass and the image's stars are far
    /// wider than the model was trained on (default: the card's)
    #[arg(long, value_name = "SHARE")]
    binned_rest: Option<f32>,
    /// Sharpen at full size alone, never binned, whatever the card says
    #[arg(long)]
    full_size_only: bool,
    #[command(flatten)]
    runtime: RuntimeArgs,
}

#[derive(Args)]
struct StarlessArgs {
    /// Calibrated, stacked linear mono or RGB FITS or XISF input, from any
    /// stacker
    input: PathBuf,
    /// The starless image, as linear 32-bit floating-point FITS
    #[arg(short, long)]
    output: PathBuf,
    /// Also write the stars: their cores and wings, and the share of their
    /// halos not kept in the starless image
    #[arg(long, value_name = "PATH")]
    stars_output: Option<PathBuf>,
    /// Also write the stars' diffraction spikes
    #[arg(long, value_name = "PATH")]
    spikes_output: Option<PathBuf>,
    /// Also write the share of the galaxies not kept in the starless image
    #[arg(long, value_name = "PATH")]
    galaxies_output: Option<PathBuf>,
    /// The share of the stars' halos kept in the starless image, 0 to 1
    /// (default: the model's)
    #[arg(long, value_name = "SHARE")]
    halos_kept: Option<f32>,
    /// The share of the galaxies kept in the starless image, 0 to 1; the
    /// rest goes to --galaxies-output (default: the model's). A galaxy far
    /// larger than the model sees is moved as one piece when the object
    /// catalogue outlines it and the sky about it shows, or stays whole
    #[arg(long, value_name = "SHARE")]
    galaxies_kept: Option<f32>,
    /// A star catalogue's stars over the image, as CSV rows of x, y and
    /// magnitude in pixels from 0 (default: the installed catalogue's, over
    /// the astrometric solution in the image's headers; with neither, the
    /// stars the image's own detector finds). The stars the image shows are
    /// taken out of them, so give the catalogue's whole list down to its
    /// faint end, not stars already chosen: a first fit chooses again, and
    /// with fewer faint stars beside them it drops more.
    #[arg(long, value_name = "CSV")]
    star_list: Option<PathBuf>,
    /// The star catalogue listed over the image's solution (default: the
    /// installed one)
    #[arg(long, value_name = "PATH")]
    data: Option<PathBuf>,
    /// The comet's nucleus in a comet stack, whose stars trailed (default:
    /// its CMTNUCX and CMTNUCY cards, which `seiza stack --comet` writes)
    #[arg(long, value_name = "X,Y", value_delimiter = ',', num_args = 2)]
    nucleus: Option<Vec<f64>>,
    /// The ends of the line the nucleus drew across a stack of the same
    /// frames made on the stars (default: a comet stack's CMTPTH cards).
    /// Each star is then marked along its track, and nothing is fitted
    #[arg(
        long,
        value_name = "X1,Y1,X2,Y2",
        value_delimiter = ',',
        num_args = 4,
        allow_hyphen_values = true
    )]
    comet_path: Option<Vec<f64>>,
    /// The object catalogue whose galaxies keep their own sources in the
    /// starless image, and outlines the large ones --galaxies-kept moves
    /// (default: the installed one, over the image's solution)
    #[arg(long, value_name = "PATH")]
    objects: Option<PathBuf>,
    /// An installed model's name, or a bundle's directory (default: the one
    /// installed starless model)
    #[arg(long, value_name = "NAME|PATH")]
    model: Option<String>,
    /// What runs the model (default: the best this machine has)
    #[arg(long)]
    backend: Option<Backend>,
    /// A tile's side in pixels (default: the backend's); it does not change
    /// the result
    #[arg(long)]
    tile: Option<usize>,
    /// The graph's precision (default: the backend's)
    #[arg(long)]
    precision: Option<Precision>,
    /// DXGI adapter index for DirectML.
    #[arg(long, value_name = "INDEX")]
    device_id: Option<i32>,
    #[command(flatten)]
    runtime: RuntimeArgs,
}

pub(crate) fn run(args: ModelArgs) -> Result<()> {
    match args.command {
        ModelCommand::Denoise(args) => denoise(*args),
        ModelCommand::Sharpen(args) => sharpen(*args),
        ModelCommand::Starless(args) => starless(*args),
        ModelCommand::Backends(args) => backends(&args),
        ModelCommand::List => list(),
        ModelCommand::Install { model } => install(model.as_deref()),
        ModelCommand::Verify { name } => verify(name.as_deref()),
        ModelCommand::Remove { name } => remove(&name),
    }
}

fn denoise(args: DenoiseArgs) -> Result<()> {
    crate::provenance::validate_path_roles([
        ("model input".into(), args.input.as_path()),
        ("model output".into(), args.output.as_path()),
    ])?;
    let bands = NoiseBands {
        high: args.high_amount,
        low: args.low_amount,
        scale_px: args.band_scale,
    };
    bands.validate()?;
    let options = BackendOptions {
        library: args.runtime.onnxruntime,
        tile: args.tile,
        precision: args.precision,
        device_id: args.device_id,
        ..Default::default()
    };

    // The input is read first, so a run that cannot start never waits on a
    // model's download.
    let input = RestorationImage::open(&args.input, RestorationArea::Full)?;
    let bundle = denoise_model(args.model.as_deref(), &options)?;
    let backend = match args.backend {
        Some(backend) => backend,
        None => Backend::detect(&bundle, &options)?,
    };

    let opening = Instant::now();
    eprintln!("opening {} on {backend}", bundle.card().name);
    let mut model = NoiseModel::open(&bundle, backend, &options)
        .with_context(|| format!("could not open {} on {backend}", bundle.card().name))?;
    eprintln!("opened in {:.1} s", opening.elapsed().as_secs_f64());

    crate::interrupt::install();
    let running = Instant::now();
    let progress = |step: Progress| {
        eprint!(
            "\rchannel {}/{}: tile {}/{}",
            step.channel + 1,
            step.channels,
            step.tile,
            step.tiles
        );
        let _ = std::io::stderr().flush();
    };
    let result = input.denoise(
        &mut model,
        &DenoiseOptions {
            progress: Some(&progress),
            cancel: Some(&crate::interrupt::interrupted),
        },
    );
    eprintln!();
    if matches!(
        result,
        Err(FileError::Model(seiza_model::ModelError::Cancelled))
    ) {
        std::process::exit(crate::interrupt::INTERRUPTED_EXIT_CODE);
    }
    let result = result.context("could not run the model")?;
    let seconds = running.elapsed().as_secs_f64();

    result
        .write_linear(&args.output, &bands)
        .with_context(|| format!("could not write {}", args.output.display()))?;
    let report = result.report();
    crate::common::wrote(
        &args.output,
        format_args!(
            "{} on {backend}, {}, tile {}, in {seconds:.1} s, taking out {:.0}% of the grain and {:.0}% of the mottle",
            report.model,
            report.precision,
            report.tile,
            bands.high * 100.0,
            bands.low * 100.0,
        ),
    );
    for (channel, scales) in report.channels.iter().enumerate() {
        println!(
            "channel {}: noise {:.6}, background {:.6}",
            channel + 1,
            scales.noise,
            scales.background
        );
    }
    Ok(())
}

fn sharpen(args: SharpenArgs) -> Result<()> {
    crate::provenance::validate_path_roles([
        ("model input".into(), args.input.as_path()),
        ("model output".into(), args.output.as_path()),
    ])?;
    let options = BackendOptions {
        library: args.runtime.onnxruntime,
        tile: args.tile,
        precision: args.precision,
        device_id: args.device_id,
        ..Default::default()
    };

    let input = RestorationImage::open(&args.input, RestorationArea::Full)?;
    // No sharpening model is published, so none is fetched: one is named, or
    // installed from a bundle's directory.
    let bundle = ModelStore::default_store()?
        .resolve(args.model.as_deref(), Task::Sharpen)
        .context("give --model, or install a sharpening bundle with `seiza model install DIR`")?;
    let backend = match args.backend {
        Some(backend) => backend,
        None => Backend::detect(&bundle, &options)?,
    };

    let opening = Instant::now();
    eprintln!("opening {} on {backend}", bundle.card().name);
    let mut model = SharpenModel::open(&bundle, backend, &options)
        .with_context(|| format!("could not open {} on {backend}", bundle.card().name))?;
    eprintln!("opened in {:.1} s", opening.elapsed().as_secs_f64());

    crate::interrupt::install();
    let running = Instant::now();
    let progress = |step: Progress| {
        eprint!(
            "\rchannel {}/{}: tile {}/{}",
            step.channel + 1,
            step.channels,
            step.tile,
            step.tiles
        );
        let _ = std::io::stderr().flush();
    };
    let result = input.sharpen(
        &mut model,
        &SharpenOptions {
            stars: args.stars,
            rest: args.rest,
            rolloff: args.rolloff,
            hold_noise: args.hold_noise,
            binned_rest: args.binned_rest,
            full_size_only: args.full_size_only,
            progress: Some(&progress),
            cancel: Some(&crate::interrupt::interrupted),
        },
    );
    eprintln!();
    if matches!(
        result,
        Err(FileError::Model(seiza_model::ModelError::Cancelled))
    ) {
        std::process::exit(crate::interrupt::INTERRUPTED_EXIT_CODE);
    }
    let result = result.context("could not run the model")?;
    let seconds = running.elapsed().as_secs_f64();

    result
        .write_linear(&args.output)
        .with_context(|| format!("could not write {}", args.output.display()))?;
    let report = result.report();
    crate::common::wrote(
        &args.output,
        format_args!(
            "{} on {backend}, {}, tile {}, in {seconds:.1} s, stars to {:.0}% of their width and the rest to {:.0}%",
            report.model,
            report.precision,
            report.tile,
            report.stars * 100.0,
            report.rest * 100.0,
        ),
    );
    for (channel, read) in report.channels.iter().enumerate() {
        println!(
            "channel {}: stars {:.2} px wide, from {} stars at {} × {} nodes{}, {} point sources, noise {:.6}, background {:.6}{}",
            channel + 1,
            read.psf_width_px,
            read.psf_stars,
            read.psf_nodes.1,
            read.psf_nodes.0,
            if read.psf_global {
                " (one PSF for the whole image)"
            } else {
                ""
            },
            read.points,
            read.noise,
            read.background,
            match (read.binned, report.binned_rest) {
                (1, _) | (_, None) => String::new(),
                (binned, Some(rest)) => format!(
                    ", also sharpened binned {binned} × {binned} with the rest to {:.0}%",
                    rest * 100.0
                ),
            }
        );
    }
    Ok(())
}

fn starless(args: StarlessArgs) -> Result<()> {
    let mut roles = vec![
        ("model input".to_string(), args.input.as_path()),
        ("starless output".to_string(), args.output.as_path()),
    ];
    for (role, path) in [
        ("stars output", &args.stars_output),
        ("spikes output", &args.spikes_output),
        ("galaxies output", &args.galaxies_output),
    ] {
        if let Some(path) = path {
            roles.push((role.to_string(), path.as_path()));
        }
    }
    crate::provenance::validate_path_roles(roles)?;
    let options = BackendOptions {
        library: args.runtime.onnxruntime.clone(),
        tile: args.tile,
        precision: args.precision,
        device_id: args.device_id,
        ..Default::default()
    };

    let input = RestorationImage::open(&args.input, RestorationArea::Full)?;
    let (width, height) = (input.width(), input.height());
    let wcs = headers_wcs(&input);
    let track = comet_track(&args, &input)?;
    let stars = match (&args.star_list, &wcs) {
        (Some(path), _) => read_star_list(path)?,
        (None, Some(wcs)) => catalogue_stars(
            wcs,
            width,
            height,
            track.map_or(0.0, |track| track.reach()),
            args.data.as_deref(),
        )?,
        (None, None) if track.is_some() => anyhow::bail!(
            "the input is a comet stack, whose trailed stars the detector cannot list, and has \
             no TAN astrometric solution in its headers; plate-solve it, or give --star-list"
        ),
        (None, None) => {
            eprintln!(
                "the input has no TAN astrometric solution in its headers, so its stars are the \
                 ones its detector finds; plate-solve it, or give --star-list, for the catalogue's"
            );
            Vec::new()
        }
    };
    let galaxies = match &wcs {
        Some(wcs) => galaxies_over(wcs, width, height, args.objects.as_deref()),
        None => Vec::new(),
    };
    // A starless model is not fetched here: one is named, or installed once
    // by its published name or from a bundle's directory.
    let bundle = ModelStore::default_store()?
        .resolve(args.model.as_deref(), Task::Starless)
        .context(
            "give --model, or install a starless model with `seiza model install NAME` \
             (the published one is starless-v1-x74) or `seiza model install DIR`",
        )?;
    let card = bundle
        .card()
        .starless
        .clone()
        .context("not a starless model")?;
    let shares = KeptShares {
        halos: args.halos_kept.unwrap_or(card.kept.halos),
        galaxies: args.galaxies_kept.unwrap_or(card.kept.galaxies),
    };
    shares.validate()?;
    for (path, layer, name) in [
        (
            &args.spikes_output,
            StarlessLayer::Spikes,
            "--spikes-output",
        ),
        (
            &args.galaxies_output,
            StarlessLayer::Galaxies,
            "--galaxies-output",
        ),
    ] {
        if path.is_some() && !card.layers.contains(&layer) {
            eprintln!(
                "{} gives no {layer} layer, so {name} is all zero",
                bundle.card().name
            );
        }
    }
    let backend = match args.backend {
        Some(backend) => backend,
        None => Backend::detect(&bundle, &options)?,
    };

    if let Some(track) = &track {
        eprintln!(
            "a comet stack: each star marked along its {:.1} px track, nothing fitted",
            track.length()
        );
    }
    let opening = Instant::now();
    eprintln!("opening {} on {backend}", bundle.card().name);
    let mut model = StarlessModel::open(&bundle, backend, &options)
        .with_context(|| format!("could not open {} on {backend}", bundle.card().name))?;
    eprintln!("opened in {:.1} s", opening.elapsed().as_secs_f64());

    crate::interrupt::install();
    let running = Instant::now();
    let progress = |step: Progress| {
        eprint!(
            "\rchannel {}/{}: tile {}/{}",
            step.channel + 1,
            step.channels,
            step.tile,
            step.tiles
        );
        let _ = std::io::stderr().flush();
    };
    let result = input.remove_stars(
        &mut model,
        &stars,
        &StarlessOptions {
            galaxies: &galaxies,
            fit: None,
            track,
            progress: Some(&progress),
            cancel: Some(&crate::interrupt::interrupted),
        },
    );
    eprintln!();
    if matches!(
        result,
        Err(FileError::Model(seiza_model::ModelError::Cancelled))
    ) {
        std::process::exit(crate::interrupt::INTERRUPTED_EXIT_CODE);
    }
    let result = result.context("could not run the model")?;
    let seconds = running.elapsed().as_secs_f64();

    result
        .write_linear(
            &StarlessFiles {
                starless: &args.output,
                stars: args.stars_output.as_deref(),
                spikes: args.spikes_output.as_deref(),
                galaxies: args.galaxies_output.as_deref(),
            },
            &shares,
        )
        .context("could not write the outputs")?;
    let report = result.report();
    crate::common::wrote(
        &args.output,
        format_args!(
            "{} on {backend}, {}, tile {}, in {seconds:.1} s, keeping {:.0}% of the halos and {:.0}% of the galaxies",
            report.model,
            report.precision,
            report.tile,
            shares.halos * 100.0,
            shares.galaxies * 100.0,
        ),
    );
    for (channel, read) in report.channels.iter().enumerate() {
        println!(
            "channel {}: {} stars taken out, read about {:.6} in units of {:.6}",
            channel + 1,
            read.stars,
            read.level,
            read.scale
        );
        if let Some(fit) = &read.fit {
            println!(
                "  {} of {} catalogue stars shown, {} left as galaxies' own, {} found by the \
                 detector; PSF {:.2} px{}{}; {} places refined, {} stars winged, {} haloed{}",
                fit.shown,
                fit.listed,
                fit.galaxy_sources,
                fit.detected,
                fit.fwhm_px,
                if fit.global_field {
                    " (one for the whole image)"
                } else {
                    ""
                },
                match fit.clip_level {
                    Some(level) => format!(", clipping at {level}"),
                    None => String::new(),
                },
                fit.refined,
                fit.winged,
                fit.haloed,
                if fit.psf_miss {
                    ", the field's miss taken out"
                } else {
                    ""
                },
            );
        }
    }
    Ok(())
}

/// Stars as CSV rows of x, y and magnitude, in pixels from 0. A first row
/// that is not three numbers is a header; blank lines and lines starting
/// with `#` are passed over.
fn read_star_list(path: &Path) -> Result<Vec<CatalogueStar>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("could not read {}", path.display()))?;
    parse_star_list(&text).with_context(|| format!("{} is not a star list", path.display()))
}

fn parse_star_list(text: &str) -> Result<Vec<CatalogueStar>> {
    let mut stars = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let values: Vec<Option<f64>> = line
            .split(',')
            .map(|value| value.trim().parse::<f64>().ok())
            .collect();
        match values.as_slice() {
            [Some(x), Some(y), Some(magnitude)] => stars.push(CatalogueStar {
                x: *x,
                y: *y,
                magnitude: *magnitude,
            }),
            _ if stars.is_empty() && number == 0 => {}
            _ => anyhow::bail!("line {} is not x, y and magnitude", number + 1),
        }
    }
    Ok(stars)
}

/// The TAN astrometric solution in the image's headers, if it has one.
fn headers_wcs(input: &RestorationImage) -> Option<seiza::Wcs> {
    let headers = input.headers().unwrap_or_default();
    let header = |key: &str| {
        headers
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    };
    seiza::Wcs::from_fits_values(
        |key| header(key).and_then(seiza_fits::HeaderValue::as_f64),
        |key| header(key).and_then(|value| value.as_str().map(str::to_owned)),
    )
}

/// The object catalogue's galaxies over an image of `width` × `height` that
/// `wcs` solves, as ellipses in its pixels; none, with a note, where no
/// object catalogue is found.
fn galaxies_over(
    wcs: &seiza::Wcs,
    width: usize,
    height: usize,
    objects: Option<&Path>,
) -> Vec<GalaxyEllipse> {
    let dimensions = (
        u32::try_from(width).unwrap_or(u32::MAX),
        u32::try_from(height).unwrap_or(u32::MAX),
    );
    let found = seiza::field_objects::field_objects(objects, wcs, dimensions, None);
    if let Some(error) = &found.object_catalog_error {
        eprintln!("no galaxies are kept apart from the stars: {error}");
    }
    found
        .objects
        .iter()
        .filter(|object| object.kind == "galaxy")
        .map(|object| GalaxyEllipse {
            x: object.x,
            y: object.y,
            semi_major: object.semi_major_px,
            semi_minor: object.semi_minor_px,
            angle_deg: object.angle_deg.unwrap_or(0.0),
        })
        .collect()
}

/// The track a comet stack's stars drew: from `--nucleus` and
/// `--comet-path`, or the cards `seiza stack --comet` wrote. None for a
/// stack with neither, held on the stars.
fn comet_track(args: &StarlessArgs, input: &RestorationImage) -> Result<Option<StarTrack>> {
    let stacked = input
        .headers()
        .and_then(crate::comet::StackedComet::from_headers);
    let nucleus = match (&args.nucleus, stacked) {
        (Some(at), _) => Some((at[0], at[1])),
        (None, Some(stacked)) => Some(stacked.nucleus),
        (None, None) => None,
    };
    let path = match (&args.comet_path, stacked) {
        (Some(ends), _) => Some([(ends[0], ends[1]), (ends[2], ends[3])]),
        (None, Some(stacked)) => Some(stacked.path),
        (None, None) => None,
    };
    match (nucleus, path) {
        (Some(nucleus), Some(path)) => Ok(Some(StarTrack::of_comet(nucleus, path))),
        (None, None) => Ok(None),
        (None, Some(_)) => anyhow::bail!(
            "{} has no CMTNUCX and CMTNUCY cards; give --nucleus with --comet-path",
            args.input.display()
        ),
        (Some(_), None) => anyhow::bail!(
            "{} has no CMTPTH cards; give --comet-path with --nucleus",
            args.input.display()
        ),
    }
}

/// The star catalogue's stars over an image of `width` × `height` that
/// `wcs` solves, at their places in its pixels: every star within the
/// field's half diagonal, and a twentieth more, that falls on it or within
/// `margin` pixels of it, as the models were trained with. The run takes
/// out those the image shows; a comet stack's, whose stars trailed as far
/// as `margin`, marks them all.
fn catalogue_stars(
    wcs: &seiza::Wcs,
    width: usize,
    height: usize,
    margin: f64,
    data: Option<&Path>,
) -> Result<Vec<CatalogueStar>> {
    use seiza::catalog::{StarCatalog, TileCatalog};

    let data = seiza::data_paths::star_data(data)
        .context("no star catalogue is installed; give --data or --star-list")?;
    let catalog =
        TileCatalog::open(&data).with_context(|| format!("failed to open {}", data.display()))?;
    let middle = ((width as f64 - 1.0) / 2.0, (height as f64 - 1.0) / 2.0);
    let (ra, dec) = wcs.pixel_to_world(middle.0, middle.1);
    let radius = (0.5 * (width as f64).hypot(height as f64) * 1.05 + margin * 2.0_f64.sqrt())
        * wcs.scale_arcsec_per_px()
        / 3600.0;
    Ok(catalog
        .cone_search(ra, dec, radius, 5_000_000)
        .into_iter()
        .filter_map(|star| {
            let (x, y) = wcs.world_to_pixel(star.ra, star.dec)?;
            (x >= -margin
                && y >= -margin
                && x < width as f64 + margin
                && y < height as f64 + margin)
                .then_some(CatalogueStar {
                    x,
                    y,
                    magnitude: f64::from(star.mag),
                })
        })
        .collect())
}

/// The model `denoise` runs. A model named with `--model` always wins, and is
/// never fetched. Without one, the one installed noise model runs, with no
/// network at all; with none installed, the latest published noise model is
/// fetched and installed first. Several installed is an error naming them.
fn denoise_model(chosen: Option<&str>, options: &BackendOptions) -> Result<ModelBundle> {
    let store = ModelStore::default_store()?;
    if let Some(chosen) = chosen {
        return store.resolve(Some(chosen), Task::Denoise).with_context(|| {
            format!("install it with `seiza model install {chosen}`, or give a bundle's directory")
        });
    }
    match store.resolve(None, Task::Denoise) {
        Err(ModelError::NoModelInstalled { .. }) => {
            // Without ONNX Runtime the model could not run: say so before
            // fetching hundreds of megabytes.
            runtime_info(options)?;
            println!("No noise model is installed; fetching the latest published one.");
            download(&store, Published::Latest(Task::Denoise)).context(
                "could not fetch the latest noise model; install it with `seiza model install` \
                 once the network is reachable, or give --model",
            )
        }
        resolved => resolved.context("give --model, or remove the models you do not want"),
    }
}

/// Fetch `model` from the published models into `store`, with the manifest
/// fresh from the server and progress shown as catalog downloads show it.
pub(crate) fn download(store: &ModelStore, model: Published<'_>) -> Result<ModelBundle> {
    let manager = seiza_download::ModelManager::builder()
        .policy(seiza_download::CachePolicy::ForceRefresh)
        .build()?;
    let bundle = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("failed to start the download runtime")?
        .block_on(store.download(&manager, model, crate::report_download_event))?;
    Ok(bundle)
}

fn backends(args: &RuntimeArgs) -> Result<()> {
    let options = BackendOptions {
        library: args.onnxruntime.clone(),
        ..Default::default()
    };
    let info = runtime_info(&options)?;
    println!("ONNX Runtime {} at {}", info.version, info.path.display());
    for status in Backend::available(&options) {
        let word = status.backend.to_string();
        match status.unavailable {
            None if status.automatic => println!("  {word:<14} available"),
            None => {
                println!("  {word:<14} available when asked for: not measured on this hardware")
            }
            Some(reason) => println!("  {word:<14} {reason}"),
        }
    }
    Ok(())
}

fn list() -> Result<()> {
    let store = ModelStore::default_store()?;
    let models = store.list()?;
    if models.is_empty() {
        println!("no models are installed in {}", store.root().display());
    }
    for bundle in models {
        let card = bundle.card();
        let graphs: Vec<String> = card
            .graphs
            .iter()
            .map(|graph| graph.precision.to_string())
            .collect();
        let reads = match (&card.sharpen, &card.starless) {
            (_, Some(starless)) => format!(
                "starless on {}, gives {}, keeps {:.0}% of the halos and {:.0}% of the galaxies \
                 unless told",
                starless.baseline,
                if starless.layers.is_empty() {
                    "no layers".to_string()
                } else {
                    starless
                        .layers
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                },
                starless.kept.halos * 100.0,
                starless.kept.galaxies * 100.0,
            ),
            (Some(sharpen), None) => format!(
                "stars to {:.0}% of their width and the rest to {:.0}% unless told, no star under {} px{}",
                sharpen.strengths.stars * 100.0,
                sharpen.strengths.rest * 100.0,
                sharpen.floor_px,
                match sharpen.scaled {
                    Some(scaled) => format!(
                        ", wider stars also binned toward {} px with the rest to {:.0}%",
                        scaled.stars_px,
                        scaled.rest * 100.0
                    ),
                    None => String::new(),
                }
            ),
            (None, None) => format!(
                "reads {} noise{}",
                card.reading.noise_map,
                if card.reading.holes.is_some() {
                    ", keeps holes from the network"
                } else {
                    ""
                }
            ),
        };
        println!(
            "{}: {}, {reads}, {}",
            card.name,
            card.task,
            graphs.join(" and ")
        );
    }
    Ok(())
}

fn install(model: Option<&str>) -> Result<()> {
    let store = ModelStore::default_store()?;
    let bundle = match model {
        Some(path) if names_a_path(path) => store
            .install(path)
            .with_context(|| format!("could not install {path}"))?,
        Some(name) => download(&store, Published::Named(name))
            .with_context(|| format!("could not install {name}"))?,
        None => download(&store, Published::Latest(Task::Denoise))
            .context("could not install the latest noise model")?,
    };
    installed(&store, &bundle)
}

/// Say where `bundle` went, and which other models of its task remain, since
/// `seiza model denoise` then needs `--model` to choose.
pub(crate) fn installed(store: &ModelStore, bundle: &ModelBundle) -> Result<()> {
    println!(
        "installed {} in {}",
        bundle.card().name,
        bundle.root().display()
    );
    let others: Vec<String> = store
        .list()?
        .into_iter()
        .filter(|other| {
            other.card().task == bundle.card().task && other.card().name != bundle.card().name
        })
        .map(|other| other.card().name.clone())
        .collect();
    if !others.is_empty() {
        println!(
            "also installed: {}; `seiza model denoise` takes --model while more than one is \
             installed, or remove the others with `seiza model remove NAME`",
            others.join(", ")
        );
    }
    Ok(())
}

/// Whether `install`'s argument is a bundle's directory rather than a
/// published model's name, which is never a path.
fn names_a_path(model: &str) -> bool {
    model.contains(['/', '\\']) || Path::new(model).exists()
}

fn verify(name: Option<&str>) -> Result<()> {
    let store = ModelStore::default_store()?;
    let models = store.verify(name)?;
    if models.is_empty() {
        println!("no models are installed in {}", store.root().display());
    }
    for bundle in models {
        println!("{}: matches its card", bundle.card().name);
    }
    Ok(())
}

fn remove(name: &str) -> Result<()> {
    ModelStore::default_store()?.remove(name)?;
    println!("removed {name}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Harness {
        #[command(subcommand)]
        command: ModelCommand,
    }

    #[test]
    fn denoise_takes_its_amounts_and_a_backend_by_name() {
        let parsed = Harness::try_parse_from([
            "model",
            "denoise",
            "in.fits",
            "-o",
            "out.fits",
            "--backend",
            "neural-engine",
            "--high-amount",
            "0.5",
            "--tile",
            "768",
            "--precision",
            "f16",
        ])
        .unwrap();
        let ModelCommand::Denoise(args) = parsed.command else {
            panic!("not denoise")
        };
        assert_eq!(args.backend.unwrap().to_string(), "neural-engine");
        assert_eq!(args.high_amount, 0.5);
        assert_eq!(args.low_amount, 0.9);
        assert_eq!(args.tile, Some(768));
    }

    #[test]
    fn install_takes_a_published_name_or_a_bundle_s_directory() {
        let parsed = Harness::try_parse_from(["model", "install", "noise-v1-d33"]).unwrap();
        let ModelCommand::Install { model: Some(model) } = parsed.command else {
            panic!("not install with a name")
        };
        assert!(!names_a_path(&model), "a name is downloaded");
        let parsed = Harness::try_parse_from(["model", "install"]).unwrap();
        assert!(
            matches!(parsed.command, ModelCommand::Install { model: None }),
            "with nothing named, the latest published noise model"
        );
        assert!(names_a_path("bundles/noise-v1-d33"));
        assert!(names_a_path("bundles\\noise-v1-d33"));
        let temp = tempfile::tempdir().unwrap();
        assert!(
            names_a_path(temp.path().to_str().unwrap()),
            "a directory is installed from"
        );
    }

    #[test]
    fn sharpen_takes_its_two_shares_and_leaves_them_to_the_model_unasked() {
        let parsed = Harness::try_parse_from([
            "model",
            "sharpen",
            "in.fits",
            "-o",
            "out.fits",
            "--stars",
            "0.46",
            "--rolloff",
            "1",
            "--hold-noise",
            "0.5",
            "--backend",
            "coreml-gpu",
        ])
        .unwrap();
        let ModelCommand::Sharpen(args) = parsed.command else {
            panic!("not sharpen")
        };
        assert_eq!(args.stars, Some(0.46));
        assert_eq!(args.rest, None, "the model's own share, unless told");
        assert_eq!(args.rolloff, 1.0);
        assert_eq!(args.hold_noise, 0.5);
        assert_eq!(args.backend.unwrap().to_string(), "coreml-gpu");
        assert_eq!(
            args.binned_rest, None,
            "the card's own binned share, unless told"
        );
        assert!(
            !args.full_size_only,
            "binned where the card says so, unless told"
        );

        let parsed = Harness::try_parse_from([
            "model",
            "sharpen",
            "in.fits",
            "-o",
            "out.fits",
            "--binned-rest",
            "0.4",
            "--full-size-only",
        ])
        .unwrap();
        let ModelCommand::Sharpen(args) = parsed.command else {
            panic!("not sharpen")
        };
        assert_eq!(args.binned_rest, Some(0.4));
        assert!(args.full_size_only);
    }

    #[test]
    fn starless_takes_its_outputs_and_shares_and_no_fit() {
        let parsed = Harness::try_parse_from([
            "model",
            "starless",
            "in.fits",
            "-o",
            "starless.fits",
            "--stars-output",
            "stars.fits",
            "--halos-kept",
            "0.25",
            "--star-list",
            "stars.csv",
        ])
        .unwrap();
        let ModelCommand::Starless(args) = parsed.command else {
            panic!("not starless")
        };
        assert_eq!(args.stars_output.as_deref(), Some(Path::new("stars.fits")));
        assert_eq!(args.spikes_output, None);
        assert_eq!(args.halos_kept, Some(0.25));
        assert_eq!(args.galaxies_kept, None, "the model's own, unless told");
        assert_eq!(args.objects, None);
        assert!(
            Harness::try_parse_from([
                "model",
                "starless",
                "in.fits",
                "-o",
                "out.fits",
                "--fit-starless",
                "fit.fits",
            ])
            .is_err(),
            "the run fits the stars itself"
        );
    }

    #[test]
    fn a_star_list_reads_rows_of_place_and_magnitude_past_a_header() {
        let stars =
            parse_star_list("x,y,magnitude\n# a comment\n10.5, 3, 12.1\n\n0,0,9\n").unwrap();
        assert_eq!(stars.len(), 2);
        assert_eq!(
            (stars[0].x, stars[0].y, stars[0].magnitude),
            (10.5, 3.0, 12.1)
        );
        assert!(parse_star_list("1,2,3\n1,2\n").is_err());
        assert!(parse_star_list("").unwrap().is_empty());
    }

    #[test]
    fn an_unknown_backend_is_refused_at_the_command_line() {
        let parsed = Harness::try_parse_from([
            "model",
            "denoise",
            "in.fits",
            "-o",
            "out.fits",
            "--backend",
            "metal",
        ]);
        assert!(parsed.is_err());
    }
}
