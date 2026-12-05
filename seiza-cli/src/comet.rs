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
    /// Place the comet as seen from Earth's centre, ignoring the site in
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
    /// `reference_path`; `None` when the stack is not on a comet.
    pub(crate) fn track(
        &self,
        reference: &FitsFrame,
        reference_path: &Path,
    ) -> Result<Option<CometTrack>> {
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
            return Ok(Some(CometTrack::from_rate(
                CometPosition { julian_date, x, y },
                rate[0],
                rate[1],
            )?));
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
                None => "Earth's centre".into(),
            }
        );
        Ok(Some(match marked {
            Some(nucleus) => track.anchored_at(julian_date, nucleus),
            None => track,
        }))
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
