use anyhow::{Context, Result};
use clap::Args;
use seiza_compose::{
    ColorCalibration, ColorCalibrationOptions, ColorCalibrationOutcome, ColorCalibrationSkip,
    ColorCalibrationSkipReason, GaiaColorSource, GaiaColors, SOLAR_BP_RP, calibrate_and_stretch,
    calibrate_color_image, neutralize_clipped,
};
use seiza_fits::{HeaderValue, WriteHeaderCard};
use seiza_stacking::write_processed_image_fits_f32;
use seiza_stretch::{ImageShape, StretchConfig, StretchParams, StretchStack};
use std::path::{Path, PathBuf};

#[derive(Args)]
pub(crate) struct ColorCalibrateArgs {
    /// Linear RGB FITS or XISF input with an astrometric solution in its
    /// headers
    input: PathBuf,
    /// Calibrated linear 32-bit floating-point FITS output
    #[arg(short, long)]
    output: PathBuf,
    /// JSON report: gains, offsets, color fits, and every measured star
    #[arg(long)]
    report: Option<PathBuf>,
    /// Also write a display-referred PNG, JPEG, or TIFF, stretched after
    /// calibration. When calibration cannot run (no solution in the
    /// headers, no Gaia colors available, or too few stars), both images are
    /// written uncalibrated, the reason is printed and written to --report,
    /// and the command succeeds
    #[arg(long)]
    display: Option<PathBuf>,
    /// The display stretch: a stretch configuration as JSON, or a file of
    /// it, with one stage or an array of stages applied in order (default:
    /// linked Auto-MTF)
    #[arg(long, requires = "display")]
    stretch: Option<String>,
    /// What the samples measure, for the display stretch, whose curves
    /// work between 0 and 1. The calibrated FITS keeps the input's units
    #[arg(long, value_enum, default_value = "auto", requires = "display")]
    sample_domain: crate::stretch_command::SampleDomainArg,
    /// The clipped map `seiza stack --clipped` wrote for this image's stack:
    /// the pixels it marks, where the sensor saturated, come out neutral in
    /// the calibrated FITS and the display instead of tinted by the gains
    #[arg(long)]
    clipped: Option<PathBuf>,
    /// Gaia BP-RP color to render neutral; the default is the Sun's (G2V)
    #[arg(long, default_value_t = SOLAR_BP_RP)]
    white_bp_rp: f32,
    /// Faintest Gaia G magnitude to fetch from the archive or read from a CSV.
    #[arg(long, default_value_t = 15.0)]
    gaia_max_mag: f32,
    /// Faintest Gaia G magnitude eligible for the color fit.
    #[arg(long, allow_negative_numbers = true)]
    calibrator_max_g: Option<f32>,
    /// Aperture radius in pixels (default: twice the measured FWHM)
    #[arg(long)]
    aperture: Option<f64>,
    /// Leave each channel's background level as it is
    #[arg(long)]
    no_background_neutralization: bool,
    /// Where fetched Gaia fields are kept for reuse (default: Seiza's data
    /// directory)
    #[arg(long, conflicts_with = "gaia_csv")]
    gaia_cache: Option<PathBuf>,
    /// Read Gaia DR3 photometry from this CSV instead of the ESA archive:
    /// columns ra, dec, pmra, pmdec, phot_g_mean_mag, phot_bp_mean_mag,
    /// phot_rp_mean_mag and ruwe, as the archive returns them
    #[arg(long, conflicts_with = "gaia_catalog")]
    gaia_csv: Option<PathBuf>,
    /// Gaia DR4 science catalog, Gaia DR3 photometry catalog, or a directory
    /// holding one. Seiza's catalog directories are searched when omitted,
    /// and the ESA archive is queried when none is found.
    #[arg(long)]
    gaia_catalog: Option<PathBuf>,
    /// Calibrate spectrophotometrically through these three filters, in
    /// the image's channel order: curve names Seiza ships, such as
    /// chroma-27041-red,chroma-27042-green,chroma-27043-blue
    #[arg(long, value_delimiter = ',', requires = "sensor")]
    filters: Option<Vec<String>>,
    /// The sensor behind --filters: a curve name Seiza ships, such as
    /// sony-imx571
    #[arg(long, requires = "filters")]
    sensor: Option<String>,
    /// Emission-line wavelengths in nanometers, one per --filters channel:
    /// scale lines of equal flux equally rather than matching a star of
    /// --white-bp-rp, for narrowband channels
    #[arg(long, value_delimiter = ',', requires = "filters")]
    lines: Option<Vec<f64>>,
    /// Carry the calibrated image from the camera's channels into this
    /// space: srgb, display_p3 or rec2020, through a matrix fitted from the
    /// --filters and --sensor curves. The FITS records the space in
    /// COLORSPC; --display is written in sRGB. Without it the image keeps
    /// the camera's channels
    #[arg(long, requires = "filters", conflicts_with = "lines")]
    space: Option<seiza_compose::space::WorkingSpace>,
    /// Offline Gaia XP spectra catalog, or a directory containing
    /// stars-gaia-spectra.bin (built by `seiza build-data gaia-spectra`).
    /// With --filters, stars in it are predicted from their own spectra.
    /// Seiza's catalog directories are searched when omitted; without a
    /// catalog, each star is modeled as a black body from its Gaia color
    #[arg(long, requires = "filters")]
    gaia_spectra: Option<PathBuf>,
}

/// The Gaia XP spectra of the stars on the image, for a spectral
/// calibration: empty for a photometric one, or when no spectra catalog is
/// installed and none was asked for.
fn star_spectra(
    args: &ColorCalibrateArgs,
    wcs: Option<&seiza::Wcs>,
    width: usize,
    height: usize,
) -> Result<seiza_compose::GaiaSpectra> {
    let Some(wcs) = wcs.filter(|_| args.filters.is_some()) else {
        return Ok(Default::default());
    };
    let Some(path) = seiza::data_paths::gaia_spectra(args.gaia_spectra.as_deref())? else {
        return Ok(Default::default());
    };
    let catalog = seiza::catalog::GaiaSpectraCatalog::open(&path)
        .with_context(|| format!("failed to open {}", path.display()))?;
    Ok(seiza_compose::spectra_from_catalog(
        &catalog, wcs, width, height,
    ))
}

/// The spectral model --filters, --sensor and --lines ask for.
fn spectral_model(
    args: &ColorCalibrateArgs,
) -> Result<Option<seiza_compose::spectral::SpectralModel>> {
    use seiza_compose::spectral::{CURVE_NAMES, Curve, Passband, SpectralModel, SpectralWhite};
    let (Some(filters), Some(sensor)) = (&args.filters, &args.sensor) else {
        return Ok(None);
    };
    if filters.len() != 3 {
        anyhow::bail!(
            "--filters takes three curve names, one per channel, not {}",
            filters.len()
        );
    }
    if let Some(lines) = args.lines.as_ref().filter(|lines| lines.len() != 3) {
        anyhow::bail!(
            "--lines takes three wavelengths, one per --filters channel, not {}",
            lines.len()
        );
    }
    let curve = |name: &str| {
        Curve::named(name).with_context(|| {
            format!(
                "no curve is named {name:?}; Seiza ships {}",
                CURVE_NAMES.join(", ")
            )
        })
    };
    let band = |index: usize| -> Result<Passband> {
        Ok(Passband {
            filter: curve(&filters[index])?,
            sensor: curve(sensor)?,
            line_nm: args.lines.as_ref().map(|lines| lines[index]),
        })
    };
    let model = SpectralModel {
        passbands: [band(0)?, band(1)?, band(2)?],
        white: if args.lines.is_some() {
            SpectralWhite::EqualLineFlux
        } else {
            SpectralWhite::Star
        },
        stars: Default::default(),
        space: args.space,
    };
    model.validate()?;
    Ok(Some(model))
}

pub(crate) fn run(args: ColorCalibrateArgs) -> Result<()> {
    let mut frame = crate::common::open_frame(&args.input, "color calibration input")?;
    if frame.image.channels != 3 {
        anyhow::bail!(
            "{} has {} channel(s); color calibration needs a debayered RGB image",
            args.input.display(),
            frame.image.channels
        );
    }
    let header = |key: &str| {
        frame
            .headers
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    };
    let wcs = seiza::Wcs::from_fits_values(
        |key| header(key).and_then(HeaderValue::as_f64),
        |key| header(key).and_then(|value| value.as_str().map(str::to_owned)),
    );
    if wcs.is_none() && args.display.is_none() {
        anyhow::bail!(
            "{} has no TAN astrometric solution in its headers; plate-solve it first",
            args.input.display()
        );
    }
    // Observed at DATE-OBS when the headers say; Gaia positions are J2016.0.
    let epoch = ["DATE-AVG", "DATE-OBS", "DATE-BEG"]
        .iter()
        .find_map(|key| header(key).and_then(|value| value.as_str()))
        .and_then(crate::parse_iso_jd)
        .map(|jd| 2000.0 + (jd - 2_451_545.0) / 365.25);
    let (width, height) = (frame.image.width, frame.image.height);

    // Where the Gaia colours come from. With --display, colours that cannot
    // be had are reported and the image is still stretched.
    let gaia = match &wcs {
        Some(wcs) => match gaia_input(&args, wcs, width, height, epoch) {
            Ok(gaia) => Ok(gaia),
            Err(error) if args.display.is_some() => Err(ColorCalibrationSkip {
                reason: ColorCalibrationSkipReason::NoCatalog,
                detail: format!("{error:#}"),
            }),
            Err(error) => return Err(error),
        },
        None => Err(ColorCalibrationSkip {
            reason: ColorCalibrationSkipReason::NoSolution,
            detail: "the image has no TAN astrometric solution in its headers".into(),
        }),
    };
    let dr4 = matches!(&gaia, Ok(GaiaInput::Dr4Catalog(_)));
    anyhow::ensure!(
        !dr4 || args.gaia_spectra.is_none(),
        "the DR4 catalog supplies its own XP spectra; omit --gaia-spectra"
    );
    let options = ColorCalibrationOptions {
        observation_epoch: epoch,
        white_bp_rp: args.white_bp_rp,
        aperture_radius: args.aperture,
        calibrator_max_g: args.calibrator_max_g,
        neutralize_background: !args.no_background_neutralization,
        spectral: spectral_model(&args)?,
        star_spectra: if dr4 {
            Default::default()
        } else {
            std::sync::Arc::new(star_spectra(&args, wcs.as_ref(), width, height)?)
        },
        ..ColorCalibrationOptions::default()
    };

    let clipped = args
        .clipped
        .as_deref()
        .map(|path| crate::common::open_frame(path, "clipped map").map(|frame| frame.image))
        .transpose()?;
    if let Some(map) = &clipped {
        // Refuse a map of another image before any output is written.
        if map.channels != 1
            || map.width == 0
            || map.height == 0
            || !width.is_multiple_of(map.width)
            || !height.is_multiple_of(map.height)
        {
            anyhow::bail!(
                "the {}x{} clipped map does not fit this {width}x{height} image",
                map.width,
                map.height
            );
        }
    }
    let outcome = match &args.display {
        None => {
            let gaia = gaia.expect("only --display goes on without Gaia colours");
            let mut image = frame.image.clone();
            let outcome = calibrate_color_image(&mut image, wcs.as_ref(), gaia.colors(), &options);
            if let ColorCalibrationOutcome::Skipped(skip) = &outcome {
                anyhow::bail!("color calibration failed: {}", skip.detail);
            }
            outcome
        }
        Some(display) => {
            let stretch = display_stretch(args.stretch.as_deref())?;
            let mut shown = frame.image.clone();
            let models = stretch
                .stages()
                .iter()
                .map(|stage| &stage.model)
                .collect::<Vec<_>>();
            let mapped = args
                .sample_domain
                .prepare(&mut shown.data, shown.channels, &models)?;
            let (pixels, outcome) = match &gaia {
                Ok(gaia) => {
                    let result = calibrate_and_stretch(
                        shown,
                        wcs.as_ref(),
                        gaia.colors(),
                        &options,
                        &stretch,
                        clipped.as_ref(),
                    )
                    .context("display stretch failed")?;
                    // The display's offsets are in mapped units; the FITS
                    // keeps the input's, so it takes a calibration of its own.
                    let outcome = match result.calibration {
                        ColorCalibrationOutcome::Calibrated(_) if mapped => calibrate_color_image(
                            &mut frame.image.clone(),
                            wcs.as_ref(),
                            gaia.colors(),
                            &options,
                        ),
                        outcome => outcome,
                    };
                    (result.image.data, outcome)
                }
                Err(skip) => {
                    if let Some(map) = &clipped {
                        neutralize_clipped(&mut shown, map)?;
                    }
                    let shape = ImageShape::new(width, height, 3);
                    let output = stretch
                        .apply_f32_image(&shown.data, shape)
                        .context("display stretch failed")?;
                    (output.data, ColorCalibrationOutcome::Skipped(skip.clone()))
                }
            };
            // The display file carries no colour profile, so it is sRGB: a
            // calibration into a wider space is converted to it.
            let space = match &outcome {
                ColorCalibrationOutcome::Calibrated(calibration) => calibration.space,
                ColorCalibrationOutcome::Skipped(_) => None,
            };
            let mut pixels = pixels;
            if let Some(space) = space {
                for pixel in pixels.as_chunks_mut::<3>().0 {
                    *pixel = space.map_to(*pixel, seiza_compose::space::OutputSpace::Srgb);
                }
            }
            let pixels = pixels
                .iter()
                .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect();
            crate::preview::write_display_image(display, width, height, 3, pixels)?;
            let summary = match &outcome {
                ColorCalibrationOutcome::Calibrated(_) => "color-calibrated, stretched",
                ColorCalibrationOutcome::Skipped(_) => "uncalibrated, stretched",
            };
            crate::common::wrote(display, format_args!("{summary}"));
            outcome
        }
    };
    match outcome {
        ColorCalibrationOutcome::Calibrated(calibration) => {
            report_calibration(&calibration);
            calibration.apply(&mut frame.image)?;
            if let Some(map) = &clipped {
                neutralize_clipped(&mut frame.image, map)?;
            }
            let catalog = if dr4 {
                "Gaia DR4 BP-RP"
            } else {
                "Gaia DR3 BP-RP"
            };
            write_calibrated(&args, &frame, &calibration, catalog)
        }
        ColorCalibrationOutcome::Skipped(skip) => {
            println!("not color calibrated: {}", skip.detail);
            if let Some(map) = &clipped {
                neutralize_clipped(&mut frame.image, map)?;
            }
            write_processed_image_fits_f32(&args.output, &frame.image, &frame.headers, &[])
                .with_context(|| format!("could not write {}", args.output.display()))?;
            if let Some(path) = &args.report {
                crate::provenance::write_json_atomic(
                    path,
                    &ColorCalibrationOutcome::Skipped(skip.clone()),
                )
                .with_context(|| format!("could not write {}", path.display()))?;
            }
            crate::common::wrote(&args.output, format_args!("uncalibrated, linear f32"));
            Ok(())
        }
    }
}

/// Gaia colours for an image: a CSV, the offline catalog, or ESA's archive.
enum GaiaInput {
    Catalog(seiza::catalog::PhotometryCatalog),
    Dr4Catalog(seiza::catalog::gaia_dr4::GaiaDr4Catalog),
    Sources {
        sources: Vec<GaiaColorSource>,
        epoch: Option<f64>,
    },
}

impl GaiaInput {
    fn colors(&self) -> GaiaColors<'_> {
        match self {
            Self::Catalog(catalog) => GaiaColors::Catalog(catalog),
            Self::Dr4Catalog(catalog) => GaiaColors::Dr4Catalog(catalog),
            Self::Sources { sources, epoch } => GaiaColors::Sources {
                sources,
                epoch: *epoch,
            },
        }
    }
}

fn gaia_input(
    args: &ColorCalibrateArgs,
    wcs: &seiza::Wcs,
    width: usize,
    height: usize,
    epoch: Option<f64>,
) -> Result<GaiaInput> {
    let from_rows = |rows: Vec<seiza_sources::GaiaPhotometry>| GaiaInput::Sources {
        sources: rows
            .iter()
            .filter(|star| star.g <= args.gaia_max_mag)
            .map(|star| GaiaColorSource {
                ra: star.ra,
                dec: star.dec,
                pmra: star.pmra,
                pmdec: star.pmdec,
                g: star.g,
                bp_rp: star.bp_rp(),
                ruwe: star.ruwe,
                source_id: None,
            })
            .collect(),
        epoch,
    };
    if let Some(path) = &args.gaia_csv {
        let csv = std::fs::read_to_string(path)
            .with_context(|| format!("could not read {}", path.display()))?;
        let rows = seiza_sources::parse_gaia_photometry(&csv)
            .with_context(|| format!("{} is not a Gaia photometry CSV", path.display()))?;
        return Ok(from_rows(rows));
    }
    if let Some(path) = seiza::data_paths::gaia_photometry(args.gaia_catalog.as_deref())? {
        let catalog = match seiza::catalog::PhotometryCatalog::open(&path) {
            Ok(catalog) => catalog,
            Err(error) => {
                let catalog = seiza::catalog::gaia_dr4::GaiaDr4Catalog::open(&path)
                    .map_err(|_| error)
                    .with_context(|| format!("could not open {}", path.display()))?;
                println!(
                    "Gaia DR4 photometry from {} (epoch J2017.5)",
                    path.display()
                );
                return Ok(GaiaInput::Dr4Catalog(catalog));
            }
        };
        println!(
            "Gaia photometry from {} (epoch {})",
            path.display(),
            catalog.epoch()
        );
        return Ok(GaiaInput::Catalog(catalog));
    }
    // Image sides fit u32: decoders and detection use u32 dimensions.
    let middle = seiza::image_center(width as u32, height as u32);
    let center = wcs.pixel_to_world(middle.0, middle.1);
    let (right, bottom) = (width as f64 - 0.5, height as f64 - 0.5);
    let radius = [(-0.5, -0.5), (right, -0.5), (-0.5, bottom), (right, bottom)]
        .iter()
        .map(|&(x, y)| angular_separation(center, wcs.pixel_to_world(x, y)))
        .fold(0.0_f64, f64::max)
        * 1.02;
    let cache = args.gaia_cache.clone().unwrap_or_else(default_gaia_cache);
    Ok(from_rows(gaia_field(
        &cache,
        center,
        radius,
        args.gaia_max_mag,
    )?))
}

/// The stretch `--stretch` gives, as JSON or a JSON file, or linked
/// Auto-MTF.
fn display_stretch(stretch: Option<&str>) -> Result<StretchStack> {
    let Some(stretch) = stretch else {
        return Ok(StretchStack::single(StretchConfig::auto_mtf(
            StretchParams::default(),
            crate::preview::MAXIMUM_SAMPLES,
        )));
    };
    let text = if stretch.trim_start().starts_with(['{', '[']) {
        stretch.to_owned()
    } else {
        std::fs::read_to_string(stretch).with_context(|| format!("could not read {stretch}"))?
    };
    let value: serde_json::Value =
        serde_json::from_str(&text).context("the stretch is not JSON")?;
    if value.is_array() {
        serde_json::from_value(value).context("invalid stretch stages")
    } else {
        serde_json::from_value(value)
            .map(StretchStack::single)
            .context("invalid stretch")
    }
}

fn report_calibration(calibration: &ColorCalibration) {
    for (name, fit) in [
        ("R/G", &calibration.red_fit),
        ("B/G", &calibration.blue_fit),
    ] {
        println!(
            "{name}: {:+.3} {:+.3} x (BP-RP) mag, scatter {:.3} mag over {} stars",
            fit.intercept, fit.slope, fit.scatter, fit.stars
        );
    }
    println!(
        "gains R {:.4} G {:.4} B {:.4}, offsets R {:+.3} G {:+.3} B {:+.3} (white BP-RP {:.2}, aperture {:.1} px, {} of {} stars measured)",
        calibration.gains[0],
        calibration.gains[1],
        calibration.gains[2],
        calibration.offsets[0],
        calibration.offsets[1],
        calibration.offsets[2],
        calibration.white_bp_rp,
        calibration.aperture_radius,
        calibration.stars_measured,
        calibration.stars_offered,
    );
    if calibration.model == seiza_compose::ColorCalibrationModel::Spectral {
        let [red, blue] = calibration.prediction_counts();
        eprintln!(
            "Fitted XP / color-model predictions: red {} / {}, blue {} / {}",
            red[0], red[1], blue[0], blue[1]
        );
    }
    if calibration.stars_with_spectra > 0 {
        println!(
            "{} stars predicted from their Gaia XP spectra",
            calibration.stars_with_spectra
        );
    }
    if let Some(space) = calibration.space {
        println!("carried from the camera's channels into {space}");
    }
}

/// Write the calibrated linear image and the report.
fn write_calibrated(
    args: &ColorCalibrateArgs,
    frame: &seiza_stacking::FitsFrame,
    calibration: &ColorCalibration,
    catalog: &str,
) -> Result<()> {
    let space = calibration.space.map(|space| {
        WriteHeaderCard::new("COLORSPC", HeaderValue::String(space.to_string()))
            .with_comment("primaries of the linear RGB channels")
    });
    let cards = [
        WriteHeaderCard::new("COLORCAL", HeaderValue::String(catalog.into()))
            .with_comment("photometric color calibration"),
        WriteHeaderCard::new(
            "CCWHITE",
            HeaderValue::Float(f64::from(calibration.white_bp_rp)),
        )
        .with_comment("white reference Gaia BP-RP"),
        WriteHeaderCard::new(
            "CCGAINR",
            HeaderValue::Float(f64::from(calibration.gains[0])),
        )
        .with_comment("red gain"),
        WriteHeaderCard::new(
            "CCGAING",
            HeaderValue::Float(f64::from(calibration.gains[1])),
        )
        .with_comment("green gain"),
        WriteHeaderCard::new(
            "CCGAINB",
            HeaderValue::Float(f64::from(calibration.gains[2])),
        )
        .with_comment("blue gain"),
        WriteHeaderCard::new(
            "CCSTARS",
            HeaderValue::Integer(calibration.red_fit.stars as i64),
        )
        .with_comment("stars in the red color fit"),
    ];
    let cards: Vec<WriteHeaderCard> = cards.into_iter().chain(space).collect();
    write_processed_image_fits_f32(&args.output, &frame.image, &frame.headers, &cards)
        .with_context(|| format!("could not write {}", args.output.display()))?;
    if let Some(path) = &args.report {
        crate::provenance::write_json_atomic(path, calibration)
            .with_context(|| format!("could not write {}", path.display()))?;
    }
    crate::common::wrote(
        &args.output,
        format_args!(
            "color-calibrated against {} Gaia stars, linear f32",
            calibration.red_fit.stars.min(calibration.blue_fit.stars)
        ),
    );
    Ok(())
}

fn default_gaia_cache() -> PathBuf {
    let catalogs = seiza::data_paths::default_catalog_dir();
    catalogs
        .parent()
        .map_or_else(|| catalogs.clone(), Path::to_path_buf)
        .join("gaia-fields")
}

/// Gaia DR3 photometry for a field, from the cache when this field was
/// fetched before and from the ESA archive otherwise.
fn gaia_field(
    cache: &Path,
    center: (f64, f64),
    radius: f64,
    max_mag: f32,
) -> Result<Vec<seiza_sources::GaiaPhotometry>> {
    // A re-solved field moves its centre slightly: round the centre to
    // 0.01 degrees and widen the radius past the rounding, so it finds the
    // same cached field. The magnitude limit is kept exactly.
    let center = (
        (center.0 * 100.0).round() / 100.0,
        (center.1 * 100.0).round() / 100.0,
    );
    let radius = ((radius + 0.01) / 0.05).ceil() * 0.05;
    let name = format!(
        "gaia-dr3-{:.2}{:+.2}-r{:.2}-g{}.csv",
        center.0, center.1, radius, max_mag
    );
    let path = cache.join(name);
    if let Ok(csv) = std::fs::read_to_string(&path)
        && let Ok(stars) = seiza_sources::parse_gaia_photometry(&csv)
    {
        println!("Gaia field from {}", path.display());
        return Ok(stars);
    }
    println!(
        "fetching Gaia DR3 within {radius:.2} deg of ({:.4}, {:+.4}) from the ESA archive",
        center.0, center.1
    );
    let downloader = seiza_sources::SourceDownloader::new()?;
    let csv = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(downloader.gaia_photometry_cone_csv(center.0, center.1, radius, max_mag))
        .context("Gaia archive query failed")?;
    let stars = seiza_sources::parse_gaia_photometry(&csv)?;
    if std::fs::create_dir_all(cache).is_ok() {
        let partial = path.with_extension("csv.partial");
        if std::fs::write(&partial, &csv).is_ok() {
            let _ = std::fs::rename(&partial, &path);
        }
    }
    Ok(stars)
}

fn angular_separation(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (ra1, dec1) = (a.0.to_radians(), a.1.to_radians());
    let (ra2, dec2) = (b.0.to_radians(), b.1.to_radians());
    let cos = dec1.sin() * dec2.sin() + dec1.cos() * dec2.cos() * (ra1 - ra2).cos();
    cos.clamp(-1.0, 1.0).acos().to_degrees()
}
