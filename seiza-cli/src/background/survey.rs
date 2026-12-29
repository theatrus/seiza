//! Survey acquisition for both `background` and `download-data survey`.

use super::reference;
use anyhow::{Context, Result};
use clap::Args;
use seiza::Wcs;
use seiza_background::survey::{
    Error, MDW_INDEX, SHASSA_INDEX, Survey, SurveyField, SurveyOptions, survey_references,
};
use seiza_fits::{HeaderValue, WriteHeaderCard};
use std::path::{Path, PathBuf};

#[derive(Args)]
pub(super) struct CacheArgs {
    /// Cache directory for survey files (default is the platform Seiza cache)
    #[arg(long, alias = "cache", requires = "survey", value_name = "DIR")]
    survey_cache: Option<PathBuf>,
    /// Only use local files, including field indexes
    #[arg(long, requires = "survey")]
    offline: bool,
    /// Limit survey images per target before fetching (default 16, max 256)
    #[arg(long, requires = "survey")]
    max_fields: Option<usize>,
    /// Use a local MDW DR1 CSV field index
    #[arg(long, requires = "survey", value_name = "CSV")]
    pub(super) mdw_index: Option<PathBuf>,
}

impl CacheArgs {
    fn options(&self, plan_only: bool) -> SurveyOptions {
        SurveyOptions {
            cache_dir: self.survey_cache.clone(),
            offline: self.offline,
            mdw_index: self.mdw_index.clone(),
            max_fields: self
                .max_fields
                .unwrap_or(SurveyOptions::default().max_fields),
            plan_only,
        }
    }
}

#[derive(Args)]
pub(crate) struct DownloadArgs {
    /// FITS or XISF targets. Only missing survey files are fetched
    #[arg(required = true)]
    images: Vec<PathBuf>,
    /// mdw or shassa (H-alpha), nsns-halpha, nsns-oiii or nsns-sii
    #[arg(long)]
    survey: Survey,
    /// Show selected URLs and paths. Downloads only a field index if needed
    #[arg(long)]
    plan: bool,
    /// Local star catalog for a target without a TAN or TAN-SIP WCS
    #[arg(long, value_name = "CATALOG")]
    solve_with: Option<PathBuf>,
    #[command(flatten)]
    cache: CacheArgs,
}

fn notice(survey: Survey) {
    match survey {
        Survey::Mdw => eprintln!("MDW DR1 calibrated H-alpha fields from Columbia"),
        Survey::Shassa => eprintln!(
            "SHASSA is for broad H-alpha structure at 48 arcsec per pixel. Credit required for science and education. Commercial use requires permission."
        ),
        _ => eprintln!("NSNS DR0.2 via CDS, CC BY-NC-SA 4.0"),
    }
}

fn footprint(path: &Path, catalog: Option<&Path>) -> Result<(Wcs, usize, usize)> {
    let header = seiza_image_io::read_header(path)?;
    if let Some(wcs) = reference::header_solution(&header.cards) {
        let dimension = |key: &str| {
            header
                .cards
                .iter()
                .find(|(name, _)| name == key)
                .and_then(|(_, value)| value.as_f64())
                .map(|x| x as usize)
                .with_context(|| format!("missing {key} in {}", path.display()))
        };
        return Ok((wcs, dimension("NAXIS1")?, dimension("NAXIS2")?));
    }
    let frame = crate::common::open_frame(path, "survey target")?;
    let (wcs, _) = reference::target_solution(&frame, catalog)?;
    Ok((wcs, frame.image.width, frame.image.height))
}

pub(crate) async fn download(args: DownloadArgs) -> Result<()> {
    notice(args.survey);
    let options = args.cache.options(args.plan);
    let mut completed = 0;
    for path in &args.images {
        let (wcs, width, height) = match footprint(path, args.solve_with.as_deref()) {
            Ok(target) => target,
            Err(error) => {
                eprintln!("{}: {error:#}", path.display());
                continue;
            }
        };
        // Finish independent targets, but stop on service, configuration
        // or integrity errors instead of repeating a broken request.
        let fields = match survey_references(args.survey, &wcs, width, height, &options).await {
            Ok(fields) => fields,
            Err(
                error
                @ (Error::NoCoverage(_) | Error::TooManyFields { .. } | Error::OfflineMiss(_)),
            ) => {
                eprintln!("{}: {error}", path.display());
                continue;
            }
            Err(error) => {
                return Err(error).with_context(|| format!("survey lookup for {}", path.display()));
            }
        };
        println!(
            "{}",
            serde_json::json!({"image":path, "survey":args.survey, "fields": fields})
        );
        completed += 1;
    }
    anyhow::ensure!(
        completed == args.images.len(),
        "completed {completed} of {} survey targets",
        args.images.len()
    );
    Ok(())
}

pub(super) fn fetch(
    survey: Survey,
    wcs: &Wcs,
    width: usize,
    height: usize,
    cache: &CacheArgs,
) -> Result<Vec<SurveyField>> {
    notice(survey);
    let fields = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(survey_references(
            survey,
            wcs,
            width,
            height,
            &cache.options(false),
        ))?;
    eprintln!("{}  {}", fields[0].credit, fields[0].terms);
    for field in &fields {
        eprintln!(
            "{} {}",
            if field.cached { "cached" } else { "downloaded" },
            field.path.display()
        );
    }
    Ok(fields)
}

/// Include all of the auxiliary cache files when checking for output collisions.
pub(super) fn cache_paths(
    fields: &[SurveyField],
    survey: Survey,
    cache: &CacheArgs,
) -> Vec<PathBuf> {
    let mut paths: Vec<_> = fields.iter().map(|field| field.path.clone()).collect();
    if survey == Survey::Mdw && cache.mdw_index.is_none() {
        paths.push(fields[0].path.with_file_name(MDW_INDEX));
    } else if survey == Survey::Shassa {
        paths.push(fields[0].path.with_file_name(SHASSA_INDEX));
    }
    // The caller already protects an explicit --mdw-index itself. The
    // cache verifies its sidecar too, even when running offline.
    let mut sources = Vec::with_capacity(2 * paths.len() + 1);
    for path in paths.iter().chain(&cache.mdw_index) {
        let mut name = path.as_os_str().to_owned();
        name.push(".sha256");
        sources.push(name.into());
    }
    sources.extend(paths);
    sources
}

pub(super) fn provenance(survey: Survey, fields: &[SurveyField]) -> Vec<WriteHeaderCard> {
    let mut cards = vec![
        WriteHeaderCard::new("BGSURVEY", HeaderValue::String(survey.to_string()))
            .with_comment("source of background reference"),
    ];
    cards.push(WriteHeaderCard::new(
        "BGCREDIT",
        HeaderValue::String(fields[0].credit.into()),
    ));
    cards.push(WriteHeaderCard::new(
        "BGTERMS",
        HeaderValue::String(fields[0].terms.into()),
    ));
    for (i, field) in fields.iter().enumerate() {
        for (prefix, value) in [
            ("BGID", Some(&field.field)),
            ("BGURL", Some(&field.url)),
            ("BGSHA", field.sha256.as_ref()),
        ] {
            if let Some(value) = value {
                cards.push(WriteHeaderCard::new(
                    format!("{prefix}{:03}", i + 1),
                    HeaderValue::String(value.clone()),
                ));
            }
        }
    }
    cards
}
