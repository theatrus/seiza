//! Advisory, per-light quality checks for mono and raw Bayer data.
//! Measurement reads one exposure at a time. Classification retains no pixels.
use seiza_fits::FitsImage;
use seiza_image_io::{header_focal_length_mm, header_pixel_size_um};
use seiza_stars::MeasurementOptions;
use seiza_stats::median_f64 as median;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Optional host metadata. Group separates projects, contributors and rigs.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LightOptions {
    /// Host-defined comparison group, in addition to detector and field metadata.
    pub group: String,
    /// Explicit panel identifier when the host has one.
    pub panel: Option<String>,
    /// Filter override for missing or unreliable headers.
    pub filter: Option<String>,
    /// Exposure override in seconds.
    pub exposure_s: Option<f64>,
}

/// Summary values shared by an exposure and its comparison group.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LightMetrics {
    /// Unsaturated usable stars.
    pub stars: f64,
    /// Median stellar signal to noise.
    pub snr: Option<f64>,
    /// Median stellar width in pixels.
    pub fwhm: Option<f64>,
    /// Median fitted eccentricity.
    pub eccentricity: Option<f64>,
    /// Upper 99.95th percentile minus the background in detector units.
    pub contrast: f64,
    /// Outer field minus central median, positive for a dark center.
    pub center_drop: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct Setup {
    group: String,
    panel: Option<String>,
    camera: String,
    object: String,
    gain: Option<f64>,
    width: usize,
    height: usize,
    focal_length: Option<f64>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Field {
    ra: f64,
    dec: f64,
    radius: f64,
}

impl Field {
    fn matches(self, other: Self) -> bool {
        let sep = ((self.dec - other.dec).to_radians() / 2.).sin().powi(2)
            + self.dec.to_radians().cos()
                * other.dec.to_radians().cos()
                * ((self.ra - other.ra).to_radians() / 2.).sin().powi(2);
        (self.radius - other.radius).abs() <= 0.02 * self.radius.max(other.radius)
            && sep
                <= (self.radius.min(other.radius).to_radians() / 2.)
                    .sin()
                    .powi(2)
    }
}

fn field(image: &FitsImage) -> Option<Field> {
    let prior = seiza_image_io::solve_prior_from_headers(&image.headers);
    let (ra, dec) = if let Some(wcs) = prior.wcs {
        let (x, y) = seiza_core::image_center(image.width as u32, image.height as u32);
        wcs.pixel_to_world(x, y)
    } else {
        prior.center?
    };
    if !ra.is_finite() || !(-90.0..=90.0).contains(&dec) {
        return None;
    }

    // The match radius allows dithers up to 12% of the shorter image side.
    // Without a usable scale keep the pointing, but allow no angular offset.
    let radius = prior
        .scale_arcsec_px
        .filter(|&scale| scale < 120.)
        .map_or(0., |scale| {
            0.12 * image.width.min(image.height) as f64 * scale / 3600.
        });
    Some(Field {
        ra: ra.rem_euclid(360.),
        dec,
        radius,
    })
}

/// Reusable measurements. Keep the complete value for classification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightMeasurement {
    /// Per-light measurements.
    pub metrics: LightMetrics,
    /// Assigned filter, if known.
    pub channel: Option<String>,
    /// Exposure length in seconds.
    pub seconds: Option<f64>,
    /// Detector median in physical units.
    pub sky: f64,
    /// Coherence of stellar major axes from zero to one.
    pub alignment: Option<f64>,
    /// A native pixel near a well-measured star for UI previews.
    pub preview_star: Option<(f64, f64)>,
    /// Strong deficit across most directions around the center.
    pub dark_center: bool,
    setup: Setup,
    field: Option<Field>,
    occupancy: [usize; 16],
    background: [f64; 16],
}

/// Why a light deserves inspection. Multiple issues may occur together.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LightFlag {
    /// Few usable stars.
    Stars,
    /// Low transparency or contrast.
    Haze,
    /// Adjacent dark areas with few stars.
    Obstruction,
    /// Unusual background compared with other visits.
    Background,
    /// The center is significantly dimmer than its surroundings.
    DarkCenter,
    /// Elongated or aligned stars.
    Trailing,
    /// Unusually wide stars.
    Focus,
}

/// Result of the advisory review. No files are modified or rejected.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum LightStatus {
    /// At least one issue merits inspection.
    Review,
    /// Insufficient comparable evidence.
    Unscored,
    /// No issues found with adequate evidence.
    #[serde(rename = "OK")]
    Ok,
}

/// Per-exposure assessment returned in the same order as the input.
#[derive(Debug, Clone, Serialize)]
pub struct LightAssessment {
    /// Disposition for review.
    pub status: LightStatus,
    /// Stable machine-readable issue identifiers.
    pub flags: Vec<LightFlag>,
    /// Human-readable description of the findings.
    pub reason: String,
    /// Group size including this exposure.
    pub peers: usize,
    /// Medians for comparable exposures with enough stars.
    pub typical: Option<LightMetrics>,
}

// Bound the statistics grid, averaging complete source pixel areas. Physical
// units are important here: the camera offset can dwarf the missing signal.
fn sample(pixels: &[f32], width: usize, height: usize) -> (Vec<f64>, usize, usize) {
    let factor = (width as f64 / 480.).max(height as f64 / 360.).max(1.);
    let w = (width as f64 / factor).round().max(1.) as usize;
    let h = (height as f64 / factor).round().max(1.) as usize;
    let mut out = Vec::with_capacity(w * h);
    for j in 0..h {
        let mut sums = vec![0.; w];
        let mut counts = vec![0usize; w];
        for y in j * height / h..(j + 1) * height / h {
            let row = &pixels[y * width..(y + 1) * width];
            for i in 0..w {
                for &v in &row[i * width / w..(i + 1) * width / w] {
                    if v.is_finite() {
                        sums[i] += f64::from(v);
                        counts[i] += 1;
                    }
                }
            }
        }
        out.extend(sums.iter().zip(counts).map(|(sum, n)| sum / n as f64));
    }
    (out, w, h)
}

fn center(values: &[f64], w: usize, h: usize) -> (Option<f64>, bool) {
    if w.min(h) < 64 || values.iter().filter(|v| v.is_finite()).count() * 20 < 19 * w * h {
        return (None, false);
    }
    let (mut core, mut ring, mut dx, mut dy) = (vec![], vec![], vec![], vec![]);
    let mut sectors: [Vec<f64>; 8] = Default::default();
    let (mut nc, mut nr) = (0, 0);
    for (i, &v) in values.iter().enumerate() {
        let x = i % w;
        let y = i / w;
        if x > 0 && v.is_finite() && values[i - 1].is_finite() {
            dx.push((v - values[i - 1]).abs())
        }
        if y > 0 && v.is_finite() && values[i - w].is_finite() {
            dy.push((v - values[i - w]).abs())
        }
        let x = 2. * x as f64 / (w - 1) as f64 - 1.;
        let y = 2. * y as f64 / (h - 1) as f64 - 1.;
        let r = x * x + y * y;
        if r < 0.38 * 0.38 {
            nc += 1;
            if v.is_finite() {
                core.push(v)
            }
        } else if r > 0.76 * 0.76 && r < 0.95 * 0.95 {
            nr += 1;
            if v.is_finite() {
                ring.push(v);
                let sector = ((y.atan2(x) / std::f64::consts::PI + 1.) * 4.) as usize % 8;
                sectors[sector].push(v);
            }
        }
    }
    if core.len() * 10 < 9 * nc || ring.len() * 10 < 9 * nr {
        return (None, false);
    }
    let c = median(&core).unwrap_or_default();
    let drop = median(&ring).unwrap_or_default() - c;
    let noise = 1.048
        * median(&dx)
            .unwrap_or_default()
            .max(median(&dy).unwrap_or_default());
    let dark = drop > (2.5 * noise).max(0.005 * c.abs())
        && sectors
            .iter()
            .filter(|s| s.len() * 80 >= 9 * nr && median(s).is_some_and(|m| m > c + noise))
            .count()
            >= 6;
    (Some(drop), dark)
}

/// Read one raw mono or Bayer FITS/XISF light. Unreadable images return an
/// individual error so the caller can continue and mark that light unscored.
pub fn measure_light_quality(
    path: &Path,
    options: &LightOptions,
) -> Result<LightMeasurement, super::Error> {
    let (image, _) =
        seiza_image_io::open_astronomy(path).map_err(|e| super::Error::Invalid(e.to_string()))?;
    let (width, height) = (image.width, image.height);
    if image.planes != 1 || width == 0 || height == 0 {
        return Err(super::Error::Invalid(
            "requires a raw single-plane light".into(),
        ));
    }
    let focal = header_focal_length_mm(&image.headers).filter(|v| v.is_finite());
    let pitch = header_pixel_size_um(&image.headers);
    let field = field(&image);
    let text = |key: &str| image.header_str(key).unwrap_or_default().trim().to_owned();
    let setup = Setup {
        group: options.group.clone(),
        panel: options.panel.clone(),
        camera: text("INSTRUME"),
        object: text("OBJECT"),
        gain: image.header_f64("GAIN").filter(|v| v.is_finite()),
        width,
        height,
        // Keep optics separate when no field size is available for comparison.
        focal_length: if field.is_some_and(|f| f.radius > 0.) {
            None
        } else {
            focal
        },
    };
    let channel = options
        .filter
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| Some(text("FILTER")))
        .filter(|s| !s.is_empty());
    let seconds = options
        .exposure_s
        .or_else(|| image.header_f64("EXPTIME"))
        .or_else(|| image.header_f64("EXPOSURE"))
        .filter(|v| v.is_finite() && *v > 0.);
    let detection = MeasurementOptions {
        target_star_count: Some(500),
        ..Default::default()
    }
    .with_frame_optics(focal, pitch)
    .detect(&seiza_image_io::luma_u16(&image), width, height);
    let (values, w, h) = sample(&image.into_physical_f32(), width, height);
    let mut finite = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect::<Vec<_>>();
    let sky = median(&finite).ok_or_else(|| super::Error::Invalid("No finite pixels".into()))?;
    let k = ((finite.len() - 1) as f64 * 0.9995).round() as usize;
    let contrast = *finite.select_nth_unstable_by(k, f64::total_cmp).1 - sky;
    let (center_drop, dark_center) = center(&values, w, h);
    let mut cells: [Vec<f64>; 16] = Default::default();
    for (i, &v) in values.iter().enumerate() {
        if v.is_finite() {
            cells[(i / w * 4 / h) * 4 + i % w * 4 / w].push(v)
        }
    }
    let background = cells.map(|c| (median(&c).unwrap_or(sky) - sky) / sky.abs().max(1.));
    let stars = detection
        .stars
        .iter()
        .filter(|s| {
            !s.saturated && s.snr.is_finite() && s.snr > 0. && s.fwhm.is_finite() && s.fwhm > 0.
        })
        .collect::<Vec<_>>();
    let mut occupancy = [0; 16];
    for s in &stars {
        let (x, y) = s.position;
        occupancy[((y * 4. / height as f64) as usize).min(3) * 4
            + ((x * 4. / width as f64) as usize).min(3)] += 1;
    }
    let snr = median(&stars.iter().map(|s| s.snr).collect::<Vec<_>>());
    let fwhm = median(&stars.iter().map(|s| s.fwhm).collect::<Vec<_>>());
    let preview_star = stars
        .iter()
        .filter(|s| s.snr >= snr.unwrap_or_default())
        .map(|s| s.position)
        .min_by(|&(x, y), &(a, b)| {
            let d = |u: f64, v: f64| (u - width as f64 / 2.).hypot(v - height as f64 / 2.);
            d(x, y).total_cmp(&d(a, b))
        });
    let ellipses = stars
        .iter()
        .filter_map(|s| s.psf_model.as_ref())
        .filter(|psf| psf.eccentricity.is_finite())
        .collect::<Vec<_>>();
    let eccentricity = median(&ellipses.iter().map(|p| p.eccentricity).collect::<Vec<_>>());
    let angles = ellipses
        .iter()
        .map(|p| 2. * p.major_axis_theta())
        .filter(|v| v.is_finite())
        .collect::<Vec<_>>();
    let alignment = (angles.len() >= 8).then(|| {
        angles
            .iter()
            .map(|a| a.sin())
            .sum::<f64>()
            .hypot(angles.iter().map(|a| a.cos()).sum::<f64>())
            / angles.len() as f64
    });
    Ok(LightMeasurement {
        setup,
        field,
        channel,
        seconds,
        sky,
        alignment,
        preview_star,
        dark_center,
        background,
        occupancy,
        metrics: LightMetrics {
            stars: stars.len() as f64,
            snr,
            fwhm,
            eccentricity,
            contrast,
            center_drop,
        },
    })
}

fn adjacent(mask: [bool; 16]) -> bool {
    mask.iter()
        .enumerate()
        .any(|(i, &on)| on && ((i % 4 > 0 && mask[i - 1]) || (i >= 4 && mask[i - 4])))
}

struct Baseline {
    typical: LightMetrics,
    counts: [f64; 16],
    backgrounds: [f64; 16],
}

fn baseline(group: &[usize], lights: &[LightMeasurement]) -> Option<Baseline> {
    if group.len() < 3 || lights[group[0]].channel.is_none() {
        return None;
    }
    let good = group
        .iter()
        .map(|&i| &lights[i])
        .filter(|m| m.metrics.stars >= 8.)
        .collect::<Vec<_>>();
    if good.len() < 2 {
        return None;
    }
    let mid = |f: fn(&LightMetrics) -> Option<f64>| {
        let values = good
            .iter()
            .filter_map(|m| f(&m.metrics))
            .collect::<Vec<_>>();
        if values.len() < 2 {
            None
        } else {
            median(&values)
        }
    };
    let typical = LightMetrics {
        stars: mid(|m| Some(m.stars))?,
        contrast: mid(|m| Some(m.contrast))?,
        snr: mid(|m| m.snr),
        fwhm: mid(|m| m.fwhm),
        eccentricity: mid(|m| m.eccentricity),
        center_drop: mid(|m| m.center_drop),
    };
    let counts = std::array::from_fn(|i| {
        median(
            &good
                .iter()
                .map(|m| m.occupancy[i] as f64)
                .collect::<Vec<_>>(),
        )
        .unwrap_or_default()
    });
    let backgrounds = std::array::from_fn(|i| {
        median(&good.iter().map(|m| m.background[i]).collect::<Vec<_>>()).unwrap_or_default()
    });
    Some(Baseline {
        typical,
        counts,
        backgrounds,
    })
}

fn assess(m: &LightMeasurement, peers: usize, base: Option<&Baseline>) -> LightAssessment {
    use LightFlag::*;
    let v = &m.metrics;
    let mut issues = Vec::new();
    if m.dark_center {
        issues.push((DarkCenter,"Dark center relative to the outer field. Check for dew, uneven illumination or real sky structure."));
    }
    let darker = |i: usize| base.is_some_and(|b| m.background[i] < b.backgrounds[i] - 0.08);
    let blocked = adjacent(std::array::from_fn(|i| {
        let n = m.occupancy[i] as f64;
        let sparse = n <= (v.stars / 80.).max(1.)
            || base.is_some_and(|b| b.counts[i] >= 5. && n < b.counts[i] * 0.25);
        sparse && (m.background[i] < -0.35 || darker(i))
    }));
    if blocked {
        issues.push((
            Obstruction,
            "Possible obstruction (adjacent dark regions with few stars)",
        ));
    } else if adjacent(std::array::from_fn(darker)) {
        issues.push((
            Background,
            "Uneven background (darker than comparable frames)",
        ));
    }
    if v.stars < 8. {
        issues.push((Stars, "Low star count (fewer than eight usable stars)"));
    } else {
        let ecc = v.eccentricity.unwrap_or_default();
        let alignment = m.alignment.unwrap_or_default();
        let trailing = (ecc > 0.85 && alignment > 0.75)
            || (ecc > 0.7 && alignment > 0.9 && v.stars >= 20.)
            || base
                .and_then(|b| b.typical.eccentricity)
                .is_some_and(|e| ecc > 0.58_f64.max(e + 0.12));
        if trailing {
            issues.push((Trailing, "Possible trailing (elongated stars)"))
        }
        if let Some(b) = base {
            let t = &b.typical;
            let low = v.stars < 0.45 * t.stars;
            let weak = v.snr.zip(t.snr).is_some_and(|(s, r)| s < 0.55 * r);
            let wide = v.fwhm.zip(t.fwhm).is_some_and(|(s, r)| s > 1.45 * r);
            if low {
                issues.push((Stars, "Low star count compared with this field"))
            }
            if !blocked && (low || v.contrast < 0.55 * t.contrast || (weak && !wide && !trailing)) {
                issues.push((
                    Haze,
                    "Possible dew or cloud (weak stars or reduced contrast)",
                ));
            }
            if wide && (!trailing || alignment < 0.75) {
                issues.push((Focus, "Soft or out of focus (wide stars)"))
            }
        }
    }
    let status = if !issues.is_empty() {
        LightStatus::Review
    } else if base.is_some() {
        LightStatus::Ok
    } else {
        LightStatus::Unscored
    };
    let reason = if status == LightStatus::Unscored {
        "Need three comparable lights with a known filter and two with usable stars".into()
    } else {
        issues
            .iter()
            .map(|(_, reason)| *reason)
            .collect::<Vec<_>>()
            .join(" · ")
    };
    LightAssessment {
        status,
        reason,
        peers,
        typical: base.map(|b| b.typical.clone()),
        flags: issues.into_iter().map(|(flag, _)| flag).collect(),
    }
}

/// Compare like exposures by setup, filter, sky field and exposure. A near
/// dither can join the seed field, but cannot extend it to another pointing.
/// A pointing without a usable scale only matches the same unscaled center.
/// The output order always matches the input, including unscored lights.
pub fn classify_light_quality(lights: &[LightMeasurement]) -> Vec<LightAssessment> {
    let mut groups: Vec<Vec<usize>> = vec![];
    let mut assignments = Vec::with_capacity(lights.len());
    for (i, light) in lights.iter().enumerate() {
        let group = groups
            .iter()
            .position(|g| {
                let seed = &lights[g[0]];
                seed.setup == light.setup
                    && seed.channel == light.channel
                    && seed.seconds == light.seconds
                    && match (seed.field, light.field) {
                        (Some(a), Some(b)) => a.matches(b),
                        (None, None) => true,
                        _ => false,
                    }
            })
            .unwrap_or_else(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
        groups[group].push(i);
        assignments.push(group);
    }
    let bases = groups
        .iter()
        .map(|g| baseline(g, lights))
        .collect::<Vec<_>>();
    lights
        .iter()
        .zip(assignments)
        .map(|(m, g)| assess(m, groups[g].len(), bases[g].as_ref()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn light() -> LightMeasurement {
        LightMeasurement {
            setup: Setup {
                group: "a".into(),
                camera: "cam".into(),
                panel: None,
                object: "".into(),
                gain: Some(100.),
                focal_length: None,
                width: 400,
                height: 300,
            },
            field: Some(Field {
                ra: 359.99,
                dec: 30.,
                radius: 0.1,
            }),
            channel: Some("Ha".into()),
            seconds: Some(300.),
            metrics: LightMetrics {
                stars: 100.,
                snr: Some(40.),
                fwhm: Some(3.),
                eccentricity: Some(0.3),
                contrast: 150.,
                center_drop: Some(0.),
            },
            sky: 600.,
            alignment: None,
            preview_star: None,
            dark_center: false,
            occupancy: [6; 16],
            background: [0.; 16],
        }
    }
    #[test]
    fn missing_scale_keeps_the_pointing_and_requires_an_exact_match() {
        use seiza_fits::{HeaderValue::Float, Pixels};
        let mut image = FitsImage {
            width: 400,
            height: 300,
            planes: 1,
            pixels: Pixels::U16(vec![0; 400 * 300]),
            headers: vec![("RA".into(), Float(80.)), ("DEC".into(), Float(30.))],
        };
        let mut a = light();
        a.field = field(&image);
        let mut sparse = a.clone();
        image.headers[0].1 = Float(96.);
        sparse.field = field(&image);
        sparse.metrics.stars = 25.;
        let results = classify_light_quality(&[a.clone(), a.clone(), sparse]);
        assert_eq!(
            results.iter().map(|r| r.peers).collect::<Vec<_>>(),
            [2, 2, 1]
        );
        assert!(
            results
                .iter()
                .all(|r| r.status == LightStatus::Unscored && r.flags.is_empty())
        );

        let seed = a.field.unwrap();
        image.headers[0].1 = Float(80.001);
        assert!(!seed.matches(field(&image).unwrap()));
        image.headers[0].1 = Float(80.);
        image.headers.push(("PIXSCALE".into(), Float(0.)));
        assert!(seed.matches(field(&image).unwrap()));
        image.headers.last_mut().unwrap().1 = Float(2.);
        let scaled = field(&image).unwrap();
        assert!(!seed.matches(scaled));
        image.headers[0].1 = Float(80.001);
        assert!(scaled.matches(field(&image).unwrap()));
        let repeated = classify_light_quality(&[a.clone(), a.clone(), a]);
        assert!(
            repeated
                .iter()
                .all(|r| r.status == LightStatus::Ok && r.peers == 3)
        );
    }

    #[test]
    fn separate_fields_and_setups() {
        let mut a = light();
        a.field.as_mut().unwrap().ra = 0.01;
        a.metrics.stars = 20.;
        a.metrics.fwhm = Some(6.);
        a.metrics.eccentricity = Some(0.8);
        let mut other = light();
        other.field.as_mut().unwrap().ra = 3.;
        let mut rig = light();
        rig.setup.group = "other".into();
        let mut unknown = light();
        unknown.channel = None;
        let r = classify_light_quality(&[light(), other, a, light(), rig, unknown]);
        assert_eq!(r[0].status, LightStatus::Ok);
        assert_eq!(r[1].status, LightStatus::Unscored);
        assert_eq!(r[2].peers, 3);
        assert_eq!(r[2].typical.as_ref().unwrap().stars, 100.);
        for flag in [
            LightFlag::Stars,
            LightFlag::Trailing,
            LightFlag::Haze,
            LightFlag::Focus,
        ] {
            assert!(r[2].flags.contains(&flag))
        }
        assert_eq!(r[4].peers, 1);
        assert_eq!(r[5].peers, 1);
    }
    #[test]
    fn distinguish_blockage_background_and_haze() {
        let mut shaded = light();
        shaded.background[5..7].fill(-0.25);
        let mut blocked = shaded.clone();
        blocked.occupancy[5..7].fill(0);
        let mut faint = light();
        faint.metrics.contrast = 20.;
        let r = classify_light_quality(&[light(), light(), shaded, blocked, faint]);
        assert_eq!(r[2].flags, [LightFlag::Background]);
        assert_eq!(r[3].flags, [LightFlag::Obstruction]);
        assert_eq!(r[4].flags, [LightFlag::Haze]);
    }
    #[test]
    fn independent_checks_when_peers_are_missing_or_all_affected() {
        let mut a = light();
        a.metrics.stars = 0.;
        assert_eq!(classify_light_quality(&[a])[0].flags, [LightFlag::Stars]);
        let mut a = light();
        a.alignment = Some(0.91);
        a.metrics.eccentricity = Some(0.88);
        assert_eq!(classify_light_quality(&[a])[0].flags, [LightFlag::Trailing]);
        let grid = |f: fn(f64, f64) -> f64| {
            (0..240 * 360)
                .map(|i| f((i % 360) as f64 / 179.5 - 1., (i / 360) as f64 / 119.5 - 1.))
                .collect::<Vec<_>>()
        };
        for image in [
            grid(|x, _| 600. + 40. * x),
            grid(|x, y| 600. - 15. * (x * x + y * y)),
            grid(|x, _| if x > 0.3 { 680. } else { 600. }),
        ] {
            assert!(!center(&image, 360, 240).1)
        }
        let mut a = light();
        (a.metrics.center_drop, a.dark_center) = center(
            &grid(|x, y| 600. - 18. * (-3. * (x * x + y * y)).exp()),
            360,
            240,
        );
        assert!(a.metrics.center_drop.unwrap() > 10.);
        assert!(
            classify_light_quality(&[a.clone(), a.clone(), a])
                .iter()
                .all(|r| r.flags == [LightFlag::DarkCenter])
        );
        assert!(classify_light_quality(&[]).is_empty());
    }
}
