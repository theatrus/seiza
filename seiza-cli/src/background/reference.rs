//! How `seiza background` prepares one or more local reference panels.

use anyhow::{Context, Result};
use seiza::{
    SolveLimits, Wcs,
    image_solve::{ImageSolveOptions, solve_image},
};
use seiza_background::combine_background_references;
use seiza_fits::{HeaderValue, WriteHeaderCard};
use seiza_stacking::{FitsFrame, LinearImage, ReprojectOptions, reproject};
use std::path::{Path, PathBuf};

pub(super) fn header_solution(headers: &[(String, HeaderValue)]) -> Option<Wcs> {
    let header = |key: &str| {
        headers
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    };
    Wcs::from_fits_values(
        |key| header(key).and_then(HeaderValue::as_f64),
        |key| header(key).and_then(|value| value.as_str().map(str::to_owned)),
    )
}

fn solve(frame: &FitsFrame, catalog: Option<&Path>) -> Result<Wcs> {
    let path = frame.source.as_deref().context("missing source path")?;
    let catalog = catalog.with_context(|| format!(
        "plate-solve {} before using a sky reference or catalog protection, or give --solve-with a local star catalog",
        path.display()
    ))?;
    let solved = solve_image(
        path,
        &ImageSolveOptions {
            catalog_directory: Some(catalog),
            min_scale_arcsec_px: 0.1,
            max_scale_arcsec_px: 20.0,
            sip_order: 3,
        },
        &SolveLimits::default(),
    )
    .with_context(|| format!("could not plate-solve {}", path.display()))?;
    anyhow::ensure!(
        (solved.width as usize, solved.height as usize) == (frame.image.width, frame.image.height),
        "image dimensions changed during plate solving"
    );
    Ok(solved.solution.wcs)
}

fn on_input_grid(
    reference: FitsFrame,
    input: &FitsFrame,
    to: Option<&Wcs>,
    catalog: Option<&Path>,
) -> Result<LinearImage> {
    if reference.bayer.is_some() {
        anyhow::bail!("debayer or stack the raw Bayer reference before fitting");
    }
    if reference.image.channels != input.image.channels {
        anyhow::bail!("the reference must have the same channels as the input");
    }
    let (width, height) = (input.image.width, input.image.height);
    if let Some(to) = to {
        let from = match header_solution(&reference.headers) {
            Some(wcs) => wcs,
            None => solve(&reference, catalog)?,
        };
        return Ok(reproject(
            &reference.image,
            &from,
            to,
            width,
            height,
            &ReprojectOptions::default(),
        )?
        .image);
    }
    if (reference.image.width, reference.image.height) != (width, height) {
        anyhow::bail!(
            "the reference is not on the input's pixel grid. Register it first or use --reproject-reference"
        );
    }
    Ok(reference.image)
}

pub(super) struct Prepared {
    pub image: LinearImage,
    pub source_cards: Vec<WriteHeaderCard>,
    pub metadata: Vec<WriteHeaderCard>,
}

fn text_card<'a>(frame: &'a FitsFrame, key: &str) -> Option<&'a str> {
    frame
        .headers
        .iter()
        .find(|(name, _)| name == key)
        .and_then(|(_, v)| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// CDS cutouts name the survey in HISTORY and can omit both FILTER and
/// BUNIT. The identifier distinguishes e.g. H-alpha and [O III] fields.
fn hips_id(frame: &FitsFrame, path: &Path) -> Result<Option<String>> {
    if let Some(id) = text_card(frame, "BGHIPS") {
        return Ok(Some(id.to_owned()));
    }
    let header = seiza_image_io::read_header(path)?;
    Ok(header.history.iter().find_map(|line| {
        line.strip_prefix("From HiPS ")?
            .split_ascii_whitespace()
            .next()
            .map(str::to_owned)
    }))
}

pub(super) fn target_solution(
    frame: &FitsFrame,
    catalog: Option<&Path>,
) -> Result<(Wcs, Vec<WriteHeaderCard>)> {
    if let Some(wcs) = header_solution(&frame.headers) {
        return Ok((wcs, Vec::new()));
    }
    let solution = solve(frame, catalog)?;
    // Keep the same solution on the corrected image, model and reference.
    let cards = crate::comet::wcs_cards(&solution)
        .into_iter()
        .map(|(key, value)| WriteHeaderCard::new(key, value))
        .collect();
    Ok((solution, cards))
}

/// Register first and fit one common reference over the target footprint.
pub(super) fn prepare(
    paths: &[PathBuf],
    input: &FitsFrame,
    to: Option<&Wcs>,
    catalog: Option<&Path>,
) -> Result<Prepared> {
    let source_cards = reference_cards(paths.len(), to.is_some());
    let mut metadata = [
        ("FILTER", None::<String>),
        ("BUNIT", None),
        ("BGHIPS", None),
    ];
    let mut credits = [
        ("CPYRIGHT", Vec::new()),
        ("CREDIT", Vec::new()),
        ("LICENSE", Vec::new()),
    ];
    let mut load = |index: usize| -> Result<LinearImage> {
        let path = &paths[index];
        let frame = crate::common::open_frame(path, "background reference")?;
        let hips = hips_id(&frame, path)?;
        for (key, expected) in &mut metadata {
            let value = if *key == "BGHIPS" {
                if index > 0 && expected.is_some() != hips.is_some() {
                    anyhow::bail!(
                        "combine a HiPS cutout only with panels of the same survey product"
                    );
                }
                hips.as_deref()
            } else {
                text_card(&frame, key)
            };
            if let Some(value) = value {
                let first = expected.get_or_insert_with(|| value.to_owned());
                if value != first && !(*key == "FILTER" && value.eq_ignore_ascii_case(first)) {
                    anyhow::bail!(
                        "references must share a passband and photometric units ({} has {key} {value}, expected {first})",
                        path.display()
                    );
                }
            }
        }
        for (key, notices) in &mut credits {
            if let Some(value) = text_card(&frame, key)
                && !notices.iter().any(|s| s == value)
            {
                notices.push(value.to_owned());
            }
        }
        let image = on_input_grid(frame, input, to, catalog)
            .with_context(|| format!("could not align {}", path.display()))?;
        if !image.data.iter().any(|x| x.is_finite()) {
            anyhow::bail!(
                "no usable reference pixels on the input grid in {}",
                path.display()
            );
        }
        Ok(image)
    };
    let mut cards = Vec::new();
    let image = if paths.len() == 1 {
        load(0)?
    } else {
        let aligned = (0..paths.len()).map(load).collect::<Result<Vec<_>>>()?;
        let inputs: Vec<_> = aligned.iter().map(|frame| frame.data.as_slice()).collect();
        let (w, h, c) = (input.image.width, input.image.height, input.image.channels);
        let reference = combine_background_references(&inputs, w, h, c)
            .context("could not combine the background references")?;
        for (panel, offsets) in reference.offsets.iter().enumerate() {
            for (ch, &value) in offsets.iter().enumerate() {
                cards.push(
                    WriteHeaderCard::new(
                        format!("BGO{:03}{}", panel + 1, ch + 1),
                        HeaderValue::Float(value),
                    )
                    .with_comment(format!(
                        "offset added to panel {} channel {}",
                        panel + 1,
                        ch + 1
                    )),
                );
            }
        }
        LinearImage::new(w, h, c, reference.data)?
    };
    for (key, value) in metadata {
        if let Some(value) = value {
            cards.push(WriteHeaderCard::new(key, HeaderValue::String(value)));
        }
    }
    for (key, notices) in credits {
        if !notices.is_empty() {
            cards.push(WriteHeaderCard::new(
                key,
                HeaderValue::String(notices.join(" | ")),
            ));
        }
    }
    Ok(Prepared {
        image,
        source_cards,
        metadata: cards,
    })
}

fn reference_cards(count: usize, project: bool) -> Vec<WriteHeaderCard> {
    vec![
        WriteHeaderCard::new("BGNREF", HeaderValue::Integer(count as i64))
            .with_comment("number of background reference panels"),
        WriteHeaderCard::new("BGREPROJ", HeaderValue::Logical(project))
            .with_comment("reference reprojected using WCS"),
    ]
}
