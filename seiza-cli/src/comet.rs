//! `seiza stack --comet`: where the comet's track comes from, and how well
//! the frames followed it.

use anyhow::{Context, Result, bail};
use clap::Args;
use seiza::minor_bodies::{MinorBody, MinorBodyCatalog, MinorBodyKind};
use seiza_stacking::{CometFrame, CometPosition, CometTrack, FitsFrame, ObservingSite};
use std::path::{Path, PathBuf};

/// Half the span of an ephemeris track around the reference, in days. The
/// track keeps its end rates beyond it.
const EPHEMERIS_HALF_SPAN_DAYS: f64 = 0.5;

#[derive(Args)]
pub(crate) struct CometArgs {
    /// Stack on a comet: hold it still and let the stars trail, which
    /// --reintegrate then rejects. Give its name or designation as the
    /// minor-body catalog has it, such as "C/2025 A6" or "Lemmon". The
    /// reference is plate-solved to place the comet's path on it, and each
    /// frame is moved by the comet's motion since the reference
    #[arg(long, value_name = "NAME", conflicts_with = "comet_rate")]
    comet: Option<String>,
    /// Stack on a comet moving this many reference pixels an hour along x
    /// and y, with no catalog and no plate solution
    #[arg(
        long,
        value_name = "X,Y",
        value_delimiter = ',',
        num_args = 2,
        allow_hyphen_values = true
    )]
    comet_rate: Option<Vec<f64>>,
    /// Where the nucleus lies in the reference, in its pixels: with
    /// --comet-rate, to measure how each frame's nucleus follows the track;
    /// with --comet, to use in place of the plate solution's position
    #[arg(long, value_name = "X,Y", value_delimiter = ',', num_args = 2)]
    comet_position: Option<Vec<f64>>,
    /// Minor-body catalog for --comet [default: minor-bodies.bin in the
    /// catalog directory]
    #[arg(long, value_name = "FILE", requires = "comet")]
    minor_bodies: Option<PathBuf>,
    /// Star catalog directory for the reference's plate solution [default:
    /// the installed catalogs]
    #[arg(long, value_name = "DIR", requires = "comet")]
    comet_catalogs: Option<PathBuf>,
    /// Place the comet as seen from Earth's center, ignoring the site in
    /// the reference's headers
    #[arg(long, requires = "comet")]
    comet_geocentric: bool,
}

impl CometArgs {
    /// Whether the stack is on a comet.
    pub(crate) fn is_set(&self) -> bool {
        self.comet.is_some() || self.comet_rate.is_some()
    }

    /// The comet's track on the grid of `reference`, read from
    /// `reference_path`, and the plate solution that placed it, when there
    /// was one; `None` when the stack is not on a comet.
    pub(crate) fn track(
        &self,
        reference: &FitsFrame,
        reference_path: &Path,
    ) -> Result<Option<(CometTrack, Option<seiza::Wcs>)>> {
        if !self.is_set() {
            return Ok(None);
        }
        let julian_date = reference.mid_exposure_julian_date().with_context(|| {
            format!(
                "{} has no DATE-OBS or DATE-AVG header; a comet stack places each frame by its time",
                reference_path.display()
            )
        })?;
        let marked = self.comet_position.as_ref().map(|at| (at[0], at[1]));
        if let Some(rate) = &self.comet_rate {
            let (x, y) = marked.unwrap_or((
                (reference.image.width as f64 - 1.0) / 2.0,
                (reference.image.height as f64 - 1.0) / 2.0,
            ));
            println!(
                "comet      {:+.2}, {:+.2} px/hour from {x:.1}, {y:.1}",
                rate[0], rate[1]
            );
            return Ok(Some((
                CometTrack::from_rate(CometPosition { julian_date, x, y }, rate[0], rate[1])?,
                None,
            )));
        }
        let name = self.comet.as_deref().expect("a name or a rate is set");
        let catalog_path = crate::with_data_flag_hint(seiza::data_paths::minor_bodies(
            self.minor_bodies.as_deref(),
        ))?;
        let catalog = MinorBodyCatalog::open(&catalog_path)
            .with_context(|| format!("could not open {}", catalog_path.display()))?;
        let body = find_body(&catalog, name)?;
        let solved = seiza::image_solve::solve_image(
            reference_path,
            &seiza::image_solve::ImageSolveOptions {
                catalog_directory: self.comet_catalogs.as_deref(),
                min_scale_arcsec_px: 0.1,
                max_scale_arcsec_px: 1000.0,
                sip_order: 2,
            },
            &seiza::SolveLimits::default(),
        )
        .with_context(|| {
            format!(
                "could not plate-solve {} to place the comet; give --comet-rate instead",
                reference_path.display()
            )
        })?;
        let site = (!self.comet_geocentric)
            .then(|| ObservingSite::from_headers(&reference.headers))
            .flatten();
        let track = CometTrack::from_ephemeris(
            body,
            &solved.solution.wcs,
            site,
            julian_date - EPHEMERIS_HALF_SPAN_DAYS,
            julian_date + EPHEMERIS_HALF_SPAN_DAYS,
        )?;
        let (x, y) = track.position_at(julian_date);
        let hour = track.shift(julian_date + 1.0 / 24.0, julian_date);
        println!(
            "comet      {} at {x:.1}, {y:.1}, moving {:+.2}, {:+.2} px/hour, seen from {}",
            body.name,
            hour.0,
            hour.1,
            match site {
                Some(site) => format!(
                    "{:.3}, {:.3}",
                    site.latitude_degrees, site.longitude_degrees
                ),
                None => "Earth's center".into(),
            }
        );
        let track = match marked {
            Some(nucleus) => track.anchored_at(julian_date, nucleus),
            None => track,
        };
        Ok(Some((track, Some(solved.solution.wcs))))
    }
}

/// The one body of `catalog` whose name holds `name`, letter case and
/// spaces aside.
fn find_body<'a>(catalog: &'a MinorBodyCatalog, name: &str) -> Result<&'a MinorBody> {
    let fold = |text: &str| {
        text.chars()
            .filter(|c| !c.is_whitespace())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    let wanted = fold(name);
    let matches: Vec<&MinorBody> = catalog
        .bodies()
        .iter()
        .filter(|body| fold(&body.name).contains(&wanted))
        .collect();
    let comets: Vec<&MinorBody> = matches
        .iter()
        .copied()
        .filter(|body| body.kind == MinorBodyKind::Comet)
        .collect();
    let exact = matches.iter().find(|body| fold(&body.name) == wanted);
    match (exact, comets.as_slice(), matches.as_slice()) {
        (Some(body), _, _) => Ok(body),
        (None, [body], _) | (None, [], [body]) => Ok(body),
        (None, _, []) => bail!("no minor body is named like {name:?}"),
        (None, _, several) => bail!(
            "{name:?} matches {} bodies: {}{}",
            several.len(),
            several
                .iter()
                .take(8)
                .map(|body| body.name.as_str())
                .collect::<Vec<_>>()
                .join("; "),
            if several.len() > 8 { "; ..." } else { "" }
        ),
    }
}

/// What one admitted frame's placement adds to its `accepted` line.
pub(crate) fn describe(frame: &CometFrame) -> String {
    match frame.nucleus_offset {
        Some((x, y)) => format!(
            ", comet {:+.1}, {:+.1}px, nucleus off {:+.2}, {:+.2}px",
            frame.shift.0, frame.shift.1, x, y
        ),
        None => format!(
            ", comet {:+.1}, {:+.1}px, nucleus not measured",
            frame.shift.0, frame.shift.1
        ),
    }
}

/// Print how well the admitted frames' nuclei followed the track.
/// Where a comet stack holds its comet and where the nucleus lay among the
/// stars across its frames, in the stack's pixels. `seiza stack --comet`
/// writes it into the stack's headers and `seiza color comet` reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StackedComet {
    /// The nucleus in the comet stack, and in the reference frame.
    pub nucleus: (f64, f64),
    /// The ends of the line the nucleus drew across a stack of the same
    /// frames made on the stars.
    pub path: [(f64, f64); 2],
}

/// The cards of a [`StackedComet`]: the nucleus, then the path's two ends.
/// Pixels count from 0, as everywhere in Seiza but a FITS WCS.
const STACKED_COMET_CARDS: [&str; 6] = [
    "CMTNUCX", "CMTNUCY", "CMTPTHX1", "CMTPTHY1", "CMTPTHX2", "CMTPTHY2",
];

impl StackedComet {
    /// The comet of a stack whose reference has the nucleus at `nucleus`
    /// and whose frames were placed as `frames` say. A frame moved by a
    /// shift had the nucleus that far back from the reference's.
    pub(crate) fn of(nucleus: (f64, f64), frames: &[CometFrame]) -> Self {
        let mut points = vec![nucleus];
        points.extend(
            frames
                .iter()
                .map(|frame| (nucleus.0 - frame.shift.0, nucleus.1 - frame.shift.1)),
        );
        Self {
            nucleus,
            path: farthest_pair(&points),
        }
    }

    /// The same comet in a stack drawn `scale` times as fine.
    pub(crate) fn scaled(self, scale: f64) -> Self {
        let scaled = |(x, y): (f64, f64)| ((x + 0.5) * scale - 0.5, (y + 0.5) * scale - 0.5);
        Self {
            nucleus: scaled(self.nucleus),
            path: self.path.map(scaled),
        }
    }

    pub(crate) fn cards(&self) -> Vec<(String, seiza_fits::HeaderValue)> {
        let values = [
            self.nucleus.0,
            self.nucleus.1,
            self.path[0].0,
            self.path[0].1,
            self.path[1].0,
            self.path[1].1,
        ];
        STACKED_COMET_CARDS
            .iter()
            .zip(values)
            .map(|(card, value)| (card.to_string(), seiza_fits::HeaderValue::Float(value)))
            .collect()
    }

    /// Write the cards into the FITS file at `path`, which a stack or a
    /// color picture was just written to. Another format keeps no such
    /// cards, and `seiza color comet` then needs --nucleus and --path.
    pub(crate) fn write_into(&self, path: &Path) -> Result<()> {
        let fits = path.extension().is_some_and(|extension| {
            ["fits", "fit", "fts"]
                .iter()
                .any(|known| extension.eq_ignore_ascii_case(known))
        });
        if !fits {
            return Ok(());
        }
        let comments = [
            "comet nucleus x, 0-based pixels",
            "comet nucleus y, 0-based pixels",
            "nucleus among the stars, first end x",
            "nucleus among the stars, first end y",
            "nucleus among the stars, other end x",
            "nucleus among the stars, other end y",
        ];
        for ((card, value), comment) in self.cards().iter().zip(comments) {
            seiza_fits::update_header_in_place(path, card, value, Some(comment))
                .with_context(|| format!("could not write {card} into {}", path.display()))?;
        }
        Ok(())
    }

    /// One comet for a picture made of several stacks on one grid: the
    /// first's nucleus, and a path through all of theirs. `None` unless
    /// every stack is a comet stack.
    pub(crate) fn joined(stacks: &[Option<Self>]) -> Option<Self> {
        let stacks: Vec<Self> = stacks.iter().copied().collect::<Option<_>>()?;
        let ends: Vec<_> = stacks.iter().flat_map(|stack| stack.path).collect();
        Some(Self {
            nucleus: stacks.first()?.nucleus,
            path: farthest_pair(&ends),
        })
    }

    pub(crate) fn from_headers(headers: &[(String, seiza_fits::HeaderValue)]) -> Option<Self> {
        let mut values = [0.0; 6];
        for (value, card) in values.iter_mut().zip(STACKED_COMET_CARDS) {
            *value = headers
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(card))?
                .1
                .as_f64()?;
        }
        Some(Self {
            nucleus: (values[0], values[1]),
            path: [(values[2], values[3]), (values[4], values[5])],
        })
    }
}

/// The header cards of `wcs`, for a stack whose reference frame came with
/// no plate solution: `seiza color-calibrate` needs one.
pub(crate) fn wcs_cards(wcs: &seiza::Wcs) -> Vec<(String, seiza_fits::HeaderValue)> {
    use seiza::wcs::FitsCardValue;
    wcs.fits_header_cards()
        .into_iter()
        .map(|(key, value)| {
            let value = match value {
                FitsCardValue::Text(text) => seiza_fits::HeaderValue::String(text.into()),
                FitsCardValue::Integer(integer) => seiza_fits::HeaderValue::Integer(integer.into()),
                FitsCardValue::Number(number) => seiza_fits::HeaderValue::Float(number),
            };
            (key, value)
        })
        .collect()
}

/// The two of `points` that lie farthest apart; twice the one when there
/// is only one.
pub(crate) fn farthest_pair(points: &[(f64, f64)]) -> [(f64, f64); 2] {
    let mut best = ([points[0]; 2], 0.0);
    for (index, &a) in points.iter().enumerate() {
        for &b in &points[index + 1..] {
            let apart = (a.0 - b.0).hypot(a.1 - b.1);
            if apart > best.1 {
                best = ([a, b], apart);
            }
        }
    }
    best.0
}

/// `seiza color comet`.
#[derive(Args)]
pub(crate) struct CompositeArgs {
    /// Linear stack made on the comet (seiza stack --comet), mono or RGB
    #[arg(long, value_name = "FITS")]
    comet: PathBuf,
    /// Linear stack of the same frames made on the stars, on the same grid
    #[arg(long, value_name = "FITS", required_unless_present = "star_layer")]
    stars: Option<PathBuf>,
    /// Linear picture: the starless comet plus the stars
    #[arg(short, long, value_name = "FITS")]
    output: PathBuf,
    /// The comet stack with its star trails already removed. Without it
    /// StarXTerminator removes them (rc-astro on PATH, or SEIZA_RC_ASTRO)
    #[arg(long, value_name = "FITS")]
    comet_starless: Option<PathBuf>,
    /// The stars of the star stack and nothing else: that stack less its
    /// starless image. Without it StarXTerminator splits --stars
    #[arg(long, value_name = "FITS")]
    star_layer: Option<PathBuf>,
    /// Keep the starless comet stack StarXTerminator made
    #[arg(long, value_name = "FITS", conflicts_with = "comet_starless")]
    save_comet_starless: Option<PathBuf>,
    /// Keep the star layer StarXTerminator made
    #[arg(long, value_name = "FITS", conflicts_with = "star_layer")]
    save_star_layer: Option<PathBuf>,
    /// The nucleus in the comet stack [default: the stack's CMTNUCX and
    /// CMTNUCY cards, which seiza stack --comet writes]
    #[arg(long, value_name = "X,Y", value_delimiter = ',', num_args = 2)]
    nucleus: Option<Vec<f64>>,
    /// The ends of the line the nucleus drew across the star stack
    /// [default: the comet stack's CMTPTH cards]
    #[arg(long, value_name = "X1,Y1,X2,Y2", value_delimiter = ',', num_args = 4)]
    path: Option<Vec<f64>>,
    /// More comet stacks whose paths the star layer also leaves out: the
    /// other filters' stacks, when --comet is a color picture made of several
    #[arg(long, value_name = "FITS", num_args = 1..)]
    path_from: Vec<PathBuf>,
    /// Keep the comet stack's own pixels within this many pixels of the
    /// nucleus [default: 4% of the longer side]
    #[arg(long, value_name = "PIXELS")]
    head_radius: Option<f64>,
    /// Leave the star layer out within this many pixels of the path
    /// [default: 3% of the longer side]
    #[arg(long, value_name = "PIXELS")]
    path_radius: Option<f64>,
}

pub(crate) fn composite(args: CompositeArgs) -> Result<()> {
    let mut roles = vec![
        ("comet stack".to_string(), args.comet.as_path()),
        ("output".to_string(), args.output.as_path()),
    ];
    for (role, path) in [
        ("star stack", &args.stars),
        ("starless comet stack", &args.comet_starless),
        ("star layer", &args.star_layer),
        ("saved starless comet stack", &args.save_comet_starless),
        ("saved star layer", &args.save_star_layer),
    ] {
        if let Some(path) = path {
            roles.push((role.to_string(), path.as_path()));
        }
    }
    crate::provenance::validate_path_roles(roles)?;

    let comet = open_linear(&args.comet, "comet stack")?;
    let stacked = StackedComet::from_headers(&comet.headers);
    let nucleus = match (&args.nucleus, stacked) {
        (Some(at), _) => (at[0], at[1]),
        (None, Some(stacked)) => stacked.nucleus,
        (None, None) => anyhow::bail!(
            "{} has no CMTNUCX and CMTNUCY cards; give --nucleus",
            args.comet.display()
        ),
    };
    let mut path = match (&args.path, stacked) {
        (Some(ends), _) => vec![(ends[0], ends[1]), (ends[2], ends[3])],
        (None, Some(stacked)) => stacked.path.to_vec(),
        (None, None) => anyhow::bail!("{} has no CMTPTH cards; give --path", args.comet.display()),
    };
    for other in &args.path_from {
        let headers = seiza_stacking::FitsFrame::open(other)
            .with_context(|| format!("could not open {}", other.display()))?
            .headers;
        let stacked = StackedComet::from_headers(&headers)
            .with_context(|| format!("{} has no CMTPTH cards", other.display()))?;
        path.extend(stacked.path);
    }
    // One line through every stack's ends: the same comet on the same track.
    let path = farthest_pair(&path).to_vec();

    let mut cli = None;
    let mut split = |image: &seiza_stacking::LinearImage, what: &str| {
        if cli.is_none() {
            cli = Some(star_x_terminator()?);
        }
        let (cli, schema) = cli.as_ref().expect("just set");
        let request = seiza_stacking::ExternalToolRequest {
            tool: "sxt".into(),
            parameters: vec![(
                "stars".into(),
                seiza_stacking::ExternalParameterValue::Bool(true),
            )],
            device: None,
        };
        let cancel = crate::interrupt::cancel_signal();
        let mut last = -1;
        let processed = cli
            .process_image(
                schema,
                &request,
                image,
                &[],
                Some(&cancel),
                &mut |fraction| {
                    let tenth = (fraction * 10.0) as i32;
                    if tenth != last {
                        println!("StarXTerminator {what} {}%", tenth * 10);
                        last = tenth;
                    }
                },
            )
            .with_context(|| format!("StarXTerminator could not split the {what}"))?;
        let stars = processed
            .stars
            .context("StarXTerminator wrote no stars image")?;
        anyhow::Ok((processed.image, stars))
    };

    let comet_starless = match &args.comet_starless {
        Some(path) => open_linear(path, "starless comet stack")?.image,
        None => {
            let (starless, _) = split(&comet.image, "comet stack")?;
            if let Some(path) = &args.save_comet_starless {
                seiza_stacking::write_processed_image_fits_f32(
                    path,
                    &starless,
                    &comet.headers,
                    &[],
                )?;
                crate::common::wrote(path, format_args!("starless comet stack, linear f32"));
            }
            starless
        }
    };
    let star_layer = match &args.star_layer {
        Some(path) => open_linear(path, "star layer")?.image,
        None => {
            let stars_path = args.stars.as_ref().expect("required without a star layer");
            let stars = open_linear(stars_path, "star stack")?;
            let (_, layer) = split(&stars.image, "star stack")?;
            if let Some(path) = &args.save_star_layer {
                seiza_stacking::write_processed_image_fits_f32(path, &layer, &stars.headers, &[])?;
                crate::common::wrote(path, format_args!("star layer, linear f32"));
            }
            layer
        }
    };

    let mut layers =
        seiza_compose::CometLayers::new(nucleus, path, comet.image.width, comet.image.height);
    if let Some(radius) = args.head_radius {
        layers.head_radius = radius;
    }
    if let Some(radius) = args.path_radius {
        layers.path_radius = radius;
    }
    let picture =
        seiza_compose::compose_comet(&comet.image, &comet_starless, &star_layer, &layers)?;
    seiza_stacking::write_processed_image_fits_f32(&args.output, &picture, &comet.headers, &[])?;
    crate::common::wrote(
        &args.output,
        format_args!(
            "comet at {:.1}, {:.1} over stars, left out along {:.1}, {:.1} to {:.1}, {:.1}; linear f32",
            layers.nucleus.0,
            layers.nucleus.1,
            layers.path[0].0,
            layers.path[0].1,
            layers.path[1].0,
            layers.path[1].1,
        ),
    );
    Ok(())
}

/// A linear image for a composite: a display-stretched one is refused.
fn open_linear(path: &Path, role: &str) -> Result<FitsFrame> {
    let frame = crate::common::open_frame(path, role)?;
    let display = frame.headers.iter().any(|(key, value)| {
        key.eq_ignore_ascii_case("SEIZATRF")
            && matches!(value, seiza_fits::HeaderValue::String(tag) if tag.trim().eq_ignore_ascii_case("DISPLAY"))
    });
    if display {
        anyhow::bail!(
            "{} is display-stretched; a comet composite joins linear images",
            path.display()
        );
    }
    Ok(frame)
}

/// The licensed StarXTerminator and its schema.
fn star_x_terminator() -> Result<(
    seiza_stacking::RcAstroCli,
    seiza_stacking::ExternalToolSchema,
)> {
    let cli = match std::env::var_os("SEIZA_RC_ASTRO") {
        Some(path) if !path.is_empty() => {
            seiza_stacking::RcAstroCli::with_executable(PathBuf::from(path))
        }
        _ => seiza_stacking::RcAstroCli::locate().context(
            "StarXTerminator's rc-astro CLI was not found on PATH (or set SEIZA_RC_ASTRO); \
             pass --comet-starless and --star-layer instead",
        )?,
    };
    let schema = cli.tool_schema("sxt")?;
    Ok((cli, schema))
}

pub(crate) fn summarize(frames: &[CometFrame]) {
    let frames: Vec<_> = frames
        .iter()
        .map(|frame| (frame.nucleus_offset, frame.shift))
        .collect();
    println!("{}", fit_summary(&frames));
}

/// A frame's nucleus offset, when one was measured, and its shift.
type Placed = (Option<(f64, f64)>, (f64, f64));

/// The line [`summarize`] prints.
fn fit_summary(frames: &[Placed]) -> String {
    let measured: Vec<((f64, f64), (f64, f64))> = frames
        .iter()
        .filter_map(|&(offset, shift)| Some((offset?, shift)))
        .collect();
    if measured.is_empty() {
        return "comet fit  no frame's nucleus could be measured".into();
    }
    let count = measured.len() as f64;
    let median = |values: &mut Vec<f64>, fraction: f64| {
        values.sort_by(f64::total_cmp);
        values[((values.len() - 1) as f64 * fraction).round() as usize]
    };
    let mut misses: Vec<f64> = measured.iter().map(|((x, y), _)| x.hypot(*y)).collect();
    // The steady part: a nucleus that lies elsewhere in this filter than in
    // the reference's, which no track would change.
    let steady = (
        median(
            &mut measured.iter().map(|(offset, _)| offset.0).collect(),
            0.5,
        ),
        median(
            &mut measured.iter().map(|(offset, _)| offset.1).collect(),
            0.5,
        ),
    );
    let mut scatter: Vec<f64> = measured
        .iter()
        .map(|((x, y), _)| (x - steady.0).hypot(y - steady.1))
        .collect();
    // How the rest grows with the distance moved: a track that runs fast or
    // slow, or off to one side.
    let mean = |values: &dyn Fn(usize) -> f64| (0..measured.len()).map(values).sum::<f64>() / count;
    let (ox, oy) = (mean(&|at| measured[at].0.0), mean(&|at| measured[at].0.1));
    let (mx, my) = (mean(&|at| measured[at].1.0), mean(&|at| measured[at].1.1));
    let (mut along, mut across, mut moved) = (0.0, 0.0, 0.0);
    for &((x, y), (sx, sy)) in &measured {
        let ((x, y), (sx, sy)) = ((x - ox, y - oy), (sx - mx, sy - my));
        along += x * sx + y * sy;
        across += y * sx - x * sy;
        moved += sx * sx + sy * sy;
    }
    let drift = if moved > 0.0 {
        format!(
            "; per 100px moved, {:+.2}px along the track and {:+.2}px across",
            100.0 * along / moved,
            100.0 * across / moved
        )
    } else {
        String::new()
    };
    format!(
        "comet fit  {} of {} nuclei measured: median {:.2}px from the reference's, largest {:.2}px; steady part {:+.2}, {:+.2}px, 90% within {:.2}px of it{drift}",
        measured.len(),
        frames.len(),
        median(&mut misses, 0.5),
        median(&mut misses, 1.0),
        steady.0,
        steady.1,
        median(&mut scatter, 0.9),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(name: &str, kind: MinorBodyKind) -> MinorBody {
        MinorBody {
            kind,
            name: name.into(),
            epoch_jd: 2_460_000.0,
            q_or_a: 1.0,
            eccentricity: 1.0,
            inclination_deg: 0.0,
            node_deg: 0.0,
            arg_perihelion_deg: 0.0,
            mean_anomaly_deg: 0.0,
            h_mag: 10.0,
            slope: 4.0,
        }
    }

    #[test]
    fn a_stacked_comet_goes_through_headers_and_scales() {
        let comet = StackedComet {
            nucleus: (100.0, 50.0),
            path: farthest_pair(&[(100.0, 50.0), (130.0, 46.0), (190.0, 38.0), (160.0, 42.0)]),
        };
        assert_eq!(comet.path, [(100.0, 50.0), (190.0, 38.0)]);
        let mut headers = vec![(
            "OBJECT".to_string(),
            seiza_fits::HeaderValue::String("x".into()),
        )];
        assert_eq!(StackedComet::from_headers(&headers), None);
        headers.extend(comet.cards());
        assert_eq!(StackedComet::from_headers(&headers), Some(comet));
        // Twice as fine: a pixel's centre at 0 lies at 0.5 of the finer grid.
        assert_eq!(comet.scaled(2.0).nucleus, (200.5, 100.5));
    }

    #[test]
    fn a_steady_offset_is_not_read_as_drift() {
        let frame = |moved: f64, offset: (f64, f64)| (Some(offset), (-moved, 0.0));
        // The nucleus lies 0.8px up in every frame, however far it moved.
        let steady: Vec<_> = (1..=10)
            .map(|n| frame(10.0 * n as f64, (0.0, -0.8)))
            .collect();
        let line = fit_summary(&steady);
        assert!(line.contains("steady part +0.00, -0.80px"), "{line}");
        assert!(
            line.contains("+0.00px along the track and +0.00px across"),
            "{line}"
        );
        // A track 1% slow leaves the nucleus further on with each frame.
        let slow: Vec<_> = (1..=10)
            .map(|n| frame(10.0 * n as f64, (-0.1 * n as f64, 0.0)))
            .collect();
        let line = fit_summary(&slow);
        assert!(line.contains("+1.00px along the track"), "{line}");
    }

    #[test]
    fn a_comet_is_found_by_part_of_its_name() {
        let catalog = MinorBodyCatalog::new(vec![
            body("C/2025 A6 (Lemmon)", MinorBodyKind::Comet),
            body("C/2023 A3 (Tsuchinshan-ATLAS)", MinorBodyKind::Comet),
            body("(3) Juno", MinorBodyKind::Asteroid),
        ]);
        assert_eq!(
            find_body(&catalog, "c/2025 a6").unwrap().name,
            "C/2025 A6 (Lemmon)"
        );
        assert_eq!(
            find_body(&catalog, "lemmon").unwrap().name,
            "C/2025 A6 (Lemmon)"
        );
        assert_eq!(find_body(&catalog, "juno").unwrap().name, "(3) Juno");
        assert!(find_body(&catalog, "C/20").is_err());
        assert!(find_body(&catalog, "halley").is_err());
    }
}
