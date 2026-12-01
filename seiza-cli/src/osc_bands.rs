//! Files around the channel stacks of a one-shot-color stack.
use crate::provenance::validate_path_roles;
use anyhow::{Result, bail};
use clap::{Args, ValueEnum};
use seiza_compose::{LineResponse, LineUnmixOptions};
use seiza_fits::{HeaderValue, WriteHeaderCard};
use seiza_stacking::{FitsFrame, LinearImage};
use std::path::PathBuf;

/// An emission line a dual-band filter passes.
#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
enum LineArg {
    /// H-alpha, 656.3 nm
    Ha,
    /// OIII, 500.7 nm
    Oiii,
    /// SII, 671.6 nm
    Sii,
}

impl LineArg {
    fn filter(self) -> &'static str {
        match self {
            LineArg::Ha => "Ha",
            LineArg::Oiii => "OIII",
            LineArg::Sii => "SII",
        }
    }

    /// The line's response on a Sony IMX571 color sensor.
    fn response(self) -> LineResponse {
        match self {
            LineArg::Ha => LineResponse::IMX571_HA,
            LineArg::Oiii => LineResponse::IMX571_OIII,
            LineArg::Sii => LineResponse::IMX571_SII,
        }
    }
}

#[derive(Args)]
pub(crate) struct BandsArgs {
    /// A linear one-shot-color stack: three planes, red, green and blue
    #[arg(long)]
    input: PathBuf,
    /// The emission lines to separate, comma-separated, for a stack taken
    /// through a dual-band filter. Without it the stack is split into red,
    /// green and blue
    #[arg(long, value_enum, value_delimiter = ',', num_args = 1..=3)]
    lines: Vec<LineArg>,
    /// One mono output per line in the order of --lines, or three for red,
    /// green and blue
    #[arg(long, num_args = 1..=3, required = true)]
    output: Vec<PathBuf>,
    /// The red,green,blue response of the sensor to a line, once per line in
    /// the order of --lines. Without it each line takes the response of a
    /// Sony IMX571 color sensor
    #[arg(long, value_parser = triple)]
    response: Vec<Triple>,
    /// The noise of the red, green and blue planes, to weight them by.
    /// Without it each is measured from the stack
    #[arg(long, value_parser = triple)]
    noise: Option<Triple>,
    /// The sky level of the red, green and blue planes. Without it each is
    /// the plane's median
    #[arg(long, value_parser = triple)]
    sky: Option<Triple>,
    /// Write the weights, noise and sky levels of a line separation as JSON
    #[arg(long)]
    report: Option<PathBuf>,
}

/// Three numbers for red, green and blue, as one argument.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Triple([f64; 3]);

fn triple(text: &str) -> std::result::Result<Triple, String> {
    let values = text
        .split(',')
        .map(|value| value.trim().parse::<f64>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|error| error.to_string())?;
    <[f64; 3]>::try_from(values)
        .map(Triple)
        .map_err(|_| "give three numbers: red,green,blue".to_string())
}

fn is_display(frame: &FitsFrame) -> bool {
    frame.headers.iter().any(|(key, value)| {
        key.eq_ignore_ascii_case("SEIZATRF")
            && matches!(value, HeaderValue::String(tag) if tag.trim().eq_ignore_ascii_case("DISPLAY"))
    })
}

pub(crate) fn run(args: BandsArgs) -> Result<()> {
    let mut roles = vec![("input".to_string(), args.input.as_path())];
    roles.extend(
        args.output
            .iter()
            .enumerate()
            .map(|(at, path)| (format!("output {at}"), path.as_path())),
    );
    if let Some(report) = &args.report {
        roles.push(("report".into(), report.as_path()));
    }
    validate_path_roles(roles)?;
    // Checked before any work, so a refused command writes no report.
    let wanted = if args.lines.is_empty() {
        3
    } else {
        args.lines.len()
    };
    if args.output.len() != wanted {
        bail!(
            "Supply {wanted} outputs: one per {}",
            if args.lines.is_empty() {
                "plane"
            } else {
                "line"
            }
        );
    }
    let frame = crate::common::open_frame(&args.input, "one-shot-color stack")?;
    if is_display(&frame) {
        bail!("Channel stacks are taken from a linear stack, before any display stretch");
    }
    let (filters, images): (Vec<&str>, Vec<LinearImage>) = if args.lines.is_empty() {
        if !args.response.is_empty() || args.noise.is_some() || args.sky.is_some() {
            bail!("--response, --noise and --sky apply to a line separation; pass --lines");
        }
        if args.report.is_some() {
            bail!("--report describes a line separation; pass --lines");
        }
        (
            vec!["R", "G", "B"],
            seiza_compose::split_rgb(&frame.image)?.into(),
        )
    } else {
        if !args.response.is_empty() && args.response.len() != args.lines.len() {
            bail!("Give --response once per line, in the order of --lines");
        }
        let responses: Vec<LineResponse> = args
            .lines
            .iter()
            .enumerate()
            .map(|(at, line)| match args.response.get(at) {
                Some(Triple([red, green, blue])) => LineResponse {
                    red: *red,
                    green: *green,
                    blue: *blue,
                },
                None => line.response(),
            })
            .collect();
        let unmix = seiza_compose::unmix_lines(
            &frame.image,
            &responses,
            &LineUnmixOptions {
                noise: args.noise.map(|Triple(noise)| noise),
                sky: args.sky.map(|Triple(sky)| sky),
            },
        )?;
        if let Some(report) = &args.report {
            crate::provenance::write_json_atomic(report, &serde_json::to_value(&unmix.report)?)?;
        }
        (
            args.lines.iter().map(|line| line.filter()).collect(),
            unmix.lines,
        )
    };
    // A channel stack is not a mosaic of color photosites, whatever the
    // stack's frames were.
    let headers: Vec<_> = frame
        .headers
        .iter()
        .filter(|(key, _)| !matches!(key.as_str(), "BAYERPAT" | "XBAYROFF" | "YBAYROFF"))
        .cloned()
        .collect();
    for ((image, filter), path) in images.iter().zip(filters).zip(&args.output) {
        seiza_stacking::write_processed_image_fits_f32(
            path,
            image,
            &headers,
            &[
                WriteHeaderCard::new("FILTER", HeaderValue::String(filter.into())),
                WriteHeaderCard::new("SEIZATRF", HeaderValue::String("LINEAR".into())),
            ],
        )?;
    }
    Ok(())
}
