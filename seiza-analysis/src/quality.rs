//! Advisory, per-light quality checks for mono and raw Bayer data.
//! Measurement reads one exposure at a time. Classification retains no pixels.
use seiza_core::prior::SolvePrior;
use seiza_fits::{FitsImage, HeaderValue, Pixels, RowOrder};
use seiza_image_io::{Format, header_focal_length_mm};
use seiza_stacking::{SaturationSource, saturation_level};
use seiza_stars::{MeasurementOptions, classify_pixel_scale, detect_stars_hocus_focus};
use seiza_stats::median_f64 as median;
use serde::{Deserialize, Serialize};
use std::path::Path;

mod illumination;
pub use illumination::BackgroundCalibration;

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
    /// Camera ADU represented by 1.0 in a normalized light. Used only to
    /// convert an ADU-valued SATURATE or SATLEVEL into normalized units.
    pub normalized_full_scale: Option<f64>,
    /// Optional masters for an independent, sky-registered background check.
    pub background_calibration: Option<BackgroundCalibration>,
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
    /// Upper 99.95th percentile minus the background in camera units.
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    panel_scale_arcsec_px: Option<f64>,
    #[serde(default)]
    preset: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Field {
    ra: f64,
    dec: f64,
    radius: f64,
}

impl Field {
    fn matches(self, other: Self) -> bool {
        self.within(other, self.radius.min(other.radius))
    }

    fn within(self, other: Self, degrees: f64) -> bool {
        if !self.radius.is_finite() || !other.radius.is_finite() || degrees < 0. {
            return false;
        }
        let sep = ((self.dec - other.dec).to_radians() / 2.).sin().powi(2)
            + self.dec.to_radians().cos()
                * other.dec.to_radians().cos()
                * ((self.ra - other.ra).to_radians() / 2.).sin().powi(2);
        (self.radius - other.radius).abs() <= 0.02 * self.radius.max(other.radius)
            && sep <= (degrees.to_radians() / 2.).sin().powi(2)
    }
}

fn field(image: &FitsImage, prior: &SolvePrior) -> Option<Field> {
    let (ra, dec) = if let Some(wcs) = &prior.wcs {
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

// The solved detector axes take precedence. A mechanical rotator angle alone
// cannot tell us which side of the pier the camera was on.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Orientation {
    angle: f64,
    mirrored: Option<bool>,
    east: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bottom_up: Option<bool>,
}

impl Orientation {
    fn from_image(image: &FitsImage, prior: &SolvePrior) -> Option<Self> {
        if let Some(wcs) = &prior.wcs {
            let [[a, b], [c, d]] = wcs.cd;
            return Some(Self {
                angle: wcs.rotation_degrees(),
                mirrored: Some(a * d - b * c < 0.),
                east: None,
                bottom_up: None,
            });
        }
        let east = match image
            .header_str("PIERSIDE")?
            .trim()
            .to_ascii_uppercase()
            .as_str()
        {
            "E" | "EAST" => true,
            "W" | "WEST" => false,
            _ => return None,
        };
        Some(Self {
            // Pier side cannot establish a camera angle on its own.
            angle: ["ROTATANG", "ROTATOR", "ROTPOS"]
                .into_iter()
                .find_map(|key| image.header_f64(key).filter(|a| a.is_finite()))?,
            mirrored: None,
            east: Some(east),
            bottom_up: image.row_order().map(|order| order == RowOrder::BottomUp),
        })
    }

    fn aligned(self, other: Self) -> bool {
        // Five degrees moves even a corner by less than a third of a grid cell.
        self.mirrored == other.mirrored
            && self.east == other.east
            && self.bottom_up == other.bottom_up
            && ((self.angle - other.angle + 180.).rem_euclid(360.) - 180.).abs() <= 5.
    }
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
    /// Detector median in camera units (unit-range data scaled to 0–65535).
    pub sky: f64,
    /// Coherence of stellar major axes from zero to one.
    pub alignment: Option<f64>,
    /// A native pixel near a well-measured star for UI previews.
    pub preview_star: Option<(f64, f64)>,
    /// Strong deficit across most directions around the center.
    pub dark_center: bool,
    setup: Setup,
    field: Option<Field>,
    #[serde(default)]
    orientation: Option<Orientation>,
    occupancy: [usize; 16],
    background: [f64; 16],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    calibrated_grid: Option<illumination::SkyGrid>,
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
    /// A broad change in central illumination compared with repeat exposures.
    Illumination,
    /// The center is significantly dimmer than its surroundings.
    DarkCenter,
    /// Elongated or aligned stars.
    Trailing,
    /// Unusually wide stars.
    Focus,
    /// A long, narrow bright streak, which
    /// [`screen_lights`](crate::screening::screen_lights) looks for.
    Streak,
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

impl LightFlag {
    /// Every flag, in the order `Display` lists them.
    pub const ALL: [Self; 9] = [
        Self::Stars,
        Self::Haze,
        Self::Obstruction,
        Self::Background,
        Self::Illumination,
        Self::DarkCenter,
        Self::Trailing,
        Self::Focus,
        Self::Streak,
    ];
}

/// The word serde also uses: `dark_center`, `focus`, ...
impl std::fmt::Display for LightFlag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Stars => "stars",
            Self::Haze => "haze",
            Self::Obstruction => "obstruction",
            Self::Background => "background",
            Self::Illumination => "illumination",
            Self::DarkCenter => "dark_center",
            Self::Trailing => "trailing",
            Self::Focus => "focus",
            Self::Streak => "streak",
        })
    }
}

impl std::str::FromStr for LightFlag {
    type Err = super::Error;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|flag| flag.to_string() == text)
            .ok_or_else(|| {
                super::Error::Invalid(format!(
                    "a light flag is stars, haze, obstruction, background, illumination, dark_center, \
                     trailing, focus or streak, not {text:?}"
                ))
            })
    }
}

impl LightStatus {
    /// Every status.
    pub const ALL: [Self; 3] = [Self::Review, Self::Unscored, Self::Ok];
}

/// The word serde also uses: `Review`, `Unscored` or `OK`.
impl std::fmt::Display for LightStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Review => "Review",
            Self::Unscored => "Unscored",
            Self::Ok => "OK",
        })
    }
}

impl std::str::FromStr for LightStatus {
    type Err = super::Error;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|status| status.to_string() == text)
            .ok_or_else(|| {
                super::Error::Invalid(format!(
                    "a light status is Review, Unscored or OK, not {text:?}"
                ))
            })
    }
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
fn sample(pixels: &[f32], stride: usize, rows: usize, bayer: bool) -> (Vec<f64>, usize, usize) {
    // A whole 2x2 Bayer cell always has the same color mix. Drop odd borders
    // and incomplete cells so a color imbalance cannot masquerade as noise.
    let step = if bayer { 2 } else { 1 };
    let (width, height) = (stride / step, rows / step);
    let factor = (width as f64 / 480.).max(height as f64 / 360.).max(1.);
    let w = (width as f64 / factor).round().max(1.) as usize;
    let h = (height as f64 / factor).round().max(1.) as usize;
    let mut out = Vec::with_capacity(w * h);
    for j in 0..h {
        let mut sums = vec![0.; w];
        let mut counts = vec![0usize; w];
        for y in j * height / h..(j + 1) * height / h {
            let row = &pixels[y * step * stride..];
            for i in 0..w {
                for x in i * width / w..(i + 1) * width / w {
                    let p = x * step;
                    let v = if bayer {
                        (row[p] + row[p + 1] + row[p + stride] + row[p + stride + 1]) * 0.25
                    } else {
                        row[p]
                    };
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

// FITS integers above eight bits are signed with a physical scale and offset.
// XISF writes unsigned integers and synthesizes BITPIX without a FITS offset.
// SATURATE and SATLEVEL describe clipping, not the units of the samples.
fn encoding_ceiling(image: &FitsImage, format: Format) -> Option<f64> {
    let bits = image.header("BITPIX")?.as_i64()?;
    if !matches!(bits, 8 | 16 | 32 | 64) {
        return None;
    }
    if format == Format::Xisf {
        return Some(2_f64.powi(bits as i32) - 1.);
    }
    let scale = image.header_f64("BSCALE").unwrap_or(1.);
    let offset = image.header_f64("BZERO").unwrap_or(0.);
    let half = 2_f64.powi(bits as i32 - 1);
    let (low, high) = if bits == 8 {
        (0., 255.)
    } else {
        (-half, half - 1.)
    };
    let ceiling = offset + scale * if scale > 0. { high } else { low };
    (ceiling.is_finite() && ceiling > 0. && scale != 0.).then_some(ceiling)
}

// Allow a few hot pixels when recognizing an encoding. Never stretch an
// individual frame to its brightest star.
fn consistent_samples(pixels: &[f32], matches: impl Fn(f32) -> bool) -> bool {
    let mut outside = 0usize;
    let mut valid = 0usize;
    for &p in pixels.iter().filter(|v| v.is_finite()) {
        valid += 1;
        outside += usize::from(!matches(p));
    }
    valid > 0 && outside * 1000 <= valid
}

// A wide container can hold ADUs verbatim or 16-bit counts expanded by
// either full-range multiplication or a bit shift. Test whether the samples
// round-trip to whole counts. A partial clipping level alone cannot tell us
// the multiplier.
fn wide_sample_scale(ceiling: f64, saturation: Option<f64>, pixels: &[f32]) -> f64 {
    if saturation.is_some_and(|level| level <= 65535.)
        || consistent_samples(pixels, |v| v.abs() <= 65535.)
    {
        return 1.;
    }
    let full = 65535. / ceiling;
    let shifted = 65536. / (ceiling + 1.);
    for scale in [full, shifted] {
        if consistent_samples(pixels, |v| {
            let adu = f64::from(v) * scale;
            (adu - adu.round()).abs() <= adu.abs() * f64::from(f32::EPSILON)
        }) {
            return scale;
        }
    }
    // Native high-bit-depth data retains its physical units when the camera
    // supplies a limit. Otherwise the integer encoding is the only range.
    if saturation.is_some() { 1. } else { full }
}

fn byte_limit(saturation: Option<f64>) -> bool {
    saturation.is_some_and(|v| v > 1. && v <= 255.)
}

struct CameraSamples {
    detector: FitsImage,
    pixels: Vec<f32>,
    // Clipping level in the same units as pixels, before detector conversion.
    limit: f64,
}

// Normalized samples use 16-bit comparison units. A retained camera limit
// needs the divisor used to normalize the original counts, not BITPIX of
// the floating-point file. A partial limit need not equal that divisor.
fn normalized_limit(
    adu: f64,
    full_scale: Option<f64>,
    integer_step: Option<f64>,
    pixels: &[f32],
) -> Result<f64, super::Error> {
    let source = if let Some(source) = full_scale {
        source
    } else if let Some(step) = integer_step {
        // Normalized integer FITS encodes one source count per BSCALE.
        step.recip().round()
    } else if adu >= 255.
        && adu.fract() == 0.
        && (adu as u64)
            .checked_add(1)
            .is_some_and(u64::is_power_of_two)
    {
        // Conventional full-range camera limits (255, 4095, 65535, ...).
        adu
    } else if adu > 255.
        && adu < 65535.
        && consistent_samples(pixels, |v| (v - v.round()).abs() <= v.abs() * f32::EPSILON)
    {
        // Preserve partial limits on normalized 16-bit images when the
        // comparison samples round-trip to whole 16-bit counts.
        65535.
    } else {
        return Err(super::Error::AmbiguousSaturation { saturation: adu });
    };
    if adu > source {
        return Err(super::Error::SaturationExceedsFullScale {
            saturation: adu,
            normalized_full_scale: source,
        });
    }
    Ok(65535. * (adu / source))
}

fn camera_samples(
    image: FitsImage,
    bounds: Option<(f64, f64)>,
    ceiling: Option<f64>,
    saturation: Option<f64>,
    normalized_full_scale: Option<f64>,
) -> Result<CameraSamples, super::Error> {
    let float = image.header_f64("BITPIX").is_some_and(|b| b < 0.);
    let step = image.header_f64("BSCALE").unwrap_or(1.).abs();
    let byte = matches!(image.pixels, Pixels::U8(_))
        && image.header_f64("BSCALE").unwrap_or(1.) == 1.
        && image.header_f64("BZERO").unwrap_or(0.) == 0.;
    let mut detector = FitsImage {
        width: image.width,
        height: image.height,
        planes: 1,
        headers: image.headers.clone(),
        pixels: Pixels::U16(Vec::new()),
    };
    let mut pixels = image.into_physical_f32();
    let unit = if float {
        match bounds {
            Some(range) => range == (0., 1.),
            None => consistent_samples(&pixels, |v| v.abs() <= 1.),
        }
    } else {
        // Both inclusive and half-open unit encodings occur in FITS.
        ceiling.is_some_and(|max| (max - 1.).abs() < 1e-6 || (max + step - 1.).abs() < 1e-6)
    };
    let scale = if unit {
        65535.
    } else if byte || byte_limit(saturation) {
        257.
    } else if let Some(max) = ceiling.filter(|&v| v > 65535.) {
        wide_sample_scale(max, saturation, &pixels)
    } else {
        1.
    };
    if scale != 1. {
        for v in &mut pixels {
            *v *= scale as f32;
        }
    }

    // Normalized files can retain an ADU-valued camera limit. A wider
    // container alone does not make a 16-bit camera's pixels high-range.
    let limit = match saturation {
        Some(adu) if unit && adu > 1. => normalized_limit(
            adu,
            normalized_full_scale,
            (!float).then_some(step),
            &pixels,
        )?,
        Some(value) => value * scale,
        None if float => {
            // A float has no implicit ADU ceiling. Clamping a high sky to
            // u16 would turn real stars into a low-star-count warning.
            let upper = bounds
                .map(|(_, max)| max)
                .filter(|max| max.is_finite() && *max > 65535.);
            if !unit
                && upper.is_none()
                && let Some(&sample) = pixels.iter().find(|&&v| v.is_finite() && v > 65535.)
            {
                return Err(super::Error::MissingSaturationLevel { sample });
            }
            upper.unwrap_or(65535.)
        }
        None => (ceiling.unwrap_or(65535.) * scale).min(65535.),
    };
    // Only the star detector needs u16. Preserve physical sky, contrast,
    // and raw cores even when the camera has more than 16 bits of range.
    let detector_scale = (65535. / limit).min(1.) as f32;
    let samples: Vec<u16> = pixels
        .iter()
        .map(|&v| (v * detector_scale).round() as u16)
        .collect();
    if (scale < 1. || detector_scale < 1.)
        && samples.iter().all(|&v| v == samples[0])
        && pixels.iter().any(|&v| v.is_finite() && v != pixels[0])
    {
        return Err(super::Error::Invalid(
            "No contrast at the declared detector range. Check the sample encoding.".into(),
        ));
    }
    detector.pixels = Pixels::U16(samples);
    Ok(CameraSamples {
        detector,
        pixels,
        limit,
    })
}

// Hot-pixel filtering and Bayer interpolation can both hide a clipped core.
// Inspect the original samples within one FWHM, covering at least a Bayer cell.
fn clipped_core(pixels: &[f32], width: usize, (x, y): (f64, f64), fwhm: f64, limit: f64) -> bool {
    let r = fwhm.max(2.);
    let left = (x - r).ceil() as usize;
    let right = ((x + r).floor() as usize).min(width - 1);
    let top = (y - r).ceil() as usize;
    let bottom = ((y + r).floor() as usize).min(pixels.len() / width - 1);
    (top..=bottom).any(|j| {
        (left..=right).any(|i| {
            f64::from(pixels[j * width + i]) >= limit
                && (i as f64 - x).powi(2) + (j as f64 - y).powi(2) <= r * r
        })
    })
}

fn nonempty(s: &str) -> Option<&str> {
    let text = s.trim();
    (!text.is_empty()).then_some(text)
}

/// Read one raw mono or Bayer FITS/XISF light. Unreadable images return an
/// individual error so the caller can continue and mark that light unscored.
pub fn measure_light_quality(
    path: &Path,
    options: &LightOptions,
) -> Result<LightMeasurement, super::Error> {
    if let Some(normalized_full_scale) = options.normalized_full_scale
        && (!normalized_full_scale.is_finite() || normalized_full_scale <= 0.)
    {
        return Err(super::Error::InvalidNormalizedFullScale {
            normalized_full_scale,
        });
    }
    let mut read =
        seiza_image_io::read_astronomy(path).map_err(|e| super::Error::Invalid(e.to_string()))?;
    // XISF can preserve mixed-case FITS keywords. Normalize once, including
    // keys used by the WCS, Bayer and physical-sample readers.
    for (key, value) in &mut read.image.headers {
        key.make_ascii_uppercase();
        // XISF also permits text without FITS string quotes.
        if read.format == Format::Xisf
            && let HeaderValue::Raw(text) = value
        {
            *value = HeaderValue::String(std::mem::take(text));
        }
    }
    let prior = read.solve_prior();
    let image = read.image;
    let (width, height) = (image.width, image.height);
    if image.planes != 1 || width == 0 || height == 0 {
        return Err(super::Error::Invalid(
            "requires a raw single-plane light".into(),
        ));
    }
    let focal = header_focal_length_mm(&image.headers).filter(|v| v.is_finite());
    let field = field(&image, &prior);
    let has_radius = field.is_some_and(|f| f.radius > 0.);
    let orientation = Orientation::from_image(&image, &prior);
    let preset = classify_pixel_scale(prior.scale_arcsec_px.unwrap_or_default());
    let text = |key: &str| image.header_str(key).unwrap_or_default().trim().to_owned();
    let setup = Setup {
        group: options.group.clone(),
        panel: options
            .panel
            .as_deref()
            .and_then(nonempty)
            .map(str::to_owned),
        preset: preset.as_str().to_owned(),
        // Panel-only fields and very coarse scales have no matching radius.
        // Keep the actual scale so equal centers cannot pool different fields.
        panel_scale_arcsec_px: if has_radius {
            None
        } else {
            prior.scale_arcsec_px
        },
        camera: text("INSTRUME"),
        object: text("OBJECT"),
        gain: image.header_f64("GAIN").filter(|v| v.is_finite()),
        width,
        height,
        // Keep optics separate when no field size is available for comparison.
        focal_length: if has_radius { None } else { focal },
    };
    let channel = options
        .filter
        .as_deref()
        .and_then(nonempty)
        .or_else(|| image.header_str("FILTER").and_then(nonempty))
        .or_else(|| {
            let property = read
                .xisf_metadata
                .as_ref()?
                .property("Instrument:Filter:Name")?;
            nonempty(property.attribute("value").unwrap_or(&property.text))
        })
        .map(str::to_owned);
    let seconds = [
        options.exposure_s,
        image.header_f64("EXPTIME"),
        image.header_f64("EXPOSURE"),
        image.header_f64("XPOSURE"),
    ]
    .into_iter()
    .flatten()
    .find(|v| v.is_finite() && *v > 0.);
    // One pass per preset. Retrying sparse fields with a different blur would
    // make both counts and SNR depend on how many stars the first pass found.
    let mut params = MeasurementOptions {
        preset: Some(preset),
        // Blurring erases small, well-focused stars in sparse fields.
        noise_reduction_radius: Some(0),
        ..Default::default()
    }
    .params();
    let bayer = image.bayer_pattern().is_some();
    let calibrated_grid = match (&options.background_calibration, &prior.wcs) {
        (Some(calibration), Some(wcs)) => calibration.measure(&image, wcs, channel.as_deref())?,
        _ => None,
    };
    let ceiling = encoding_ceiling(&image, read.format);
    // Keep stacking's keyword precedence, but read the selected value in
    // f64. Its f32 representation rounds a full 32-bit limit up by one.
    let saturation = saturation_level(&image.headers).and_then(|s| match s.source {
        SaturationSource::Saturate => image.header_f64("SATURATE"),
        SaturationSource::Satlevel => image.header_f64("SATLEVEL"),
        SaturationSource::Encoding => None,
    });
    let mut detect = |image: &FitsImage, limit: f64| {
        params.saturation_threshold = 0.99 * limit.min(65535.);
        detect_stars_hocus_focus(&seiza_image_io::luma_u16(image), width, height, &params)
    };
    let (detection, pixels, limit) =
        if matches!(image.pixels, Pixels::U16(_)) && !byte_limit(saturation) {
            let limit = saturation.or(ceiling).unwrap_or(65535.).min(65535.);
            let detection = detect(&image, limit);
            (detection, image.into_physical_f32(), limit)
        } else {
            let CameraSamples {
                detector,
                pixels,
                limit,
            } = camera_samples(
                image,
                read.xisf_info.and_then(|info| info.bounds),
                ceiling,
                saturation,
                options.normalized_full_scale,
            )?;
            (detect(&detector, limit), pixels, limit)
        };
    let (values, w, h) = sample(&pixels, width, height, bayer);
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
    let background = cells.map(|c| {
        if sky == 0. {
            0.
        } else {
            (median(&c).unwrap_or(sky) - sky) / sky.abs()
        }
    });
    let stars = detection
        .stars
        .iter()
        .filter(|s| {
            !s.saturated
                && s.snr.is_finite()
                && s.snr > 0.
                && s.fwhm.is_finite()
                && s.fwhm > 0.
                && !clipped_core(&pixels, width, s.position, s.fwhm, 0.99 * limit)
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
        orientation,
        channel,
        seconds,
        sky,
        alignment,
        preview_star,
        dark_center,
        calibrated_grid,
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
    grids: Vec<Grid>,
}

#[derive(Clone, Copy)]
struct GridPosition {
    field: Field,
    orientation: Orientation,
}

impl GridPosition {
    fn aligned(self, other: Self) -> bool {
        // A 4x4 cell spans at least 25% of the short side. Allow only 0.5%
        // to the seed (1% between visits) instead of the whole-field 12%.
        let limit = self.field.radius.min(other.field.radius) / 24.;
        self.orientation.aligned(other.orientation) && self.field.within(other.field, limit)
    }
}

struct Grid {
    position: GridPosition,
    counts: [f64; 16],
    backgrounds: [f64; 16],
    center_changes: Vec<f64>,
    visits: usize,
}

// The same sky must fall on each detector cell. A dither or meridian flip
// can still share the whole-field baseline.
fn spatial_baselines(good: &[&LightMeasurement]) -> Vec<Grid> {
    let mut groups: Vec<(GridPosition, Vec<&LightMeasurement>)> = vec![];
    for &m in good {
        let Some(position) = m.grid_position() else {
            continue;
        };
        if let Some((_, group)) = groups.iter_mut().find(|(p, _)| p.aligned(position)) {
            group.push(m);
        } else {
            groups.push((position, vec![m]));
        }
    }
    groups
        .into_iter()
        .filter(|(_, g)| g.len() >= 2)
        .map(|(position, g)| Grid {
            position,
            center_changes: g
                .iter()
                .filter_map(|m| illumination::center_fraction(m))
                .collect(),
            visits: g.len(),
            counts: std::array::from_fn(|i| {
                median(&g.iter().map(|m| m.occupancy[i] as f64).collect::<Vec<_>>())
                    .unwrap_or_default()
            }),
            backgrounds: std::array::from_fn(|i| {
                median(&g.iter().map(|m| m.background[i]).collect::<Vec<_>>()).unwrap_or_default()
            }),
        })
        .collect()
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
    Some(Baseline {
        typical,
        grids: spatial_baselines(&good),
    })
}

fn assess(
    m: &LightMeasurement,
    peers: usize,
    base: Option<&Baseline>,
    residual: Option<&'static str>,
) -> LightAssessment {
    use LightFlag::*;
    let v = &m.metrics;
    let mut issues = Vec::new();
    if m.dark_center {
        issues.push((
            DarkCenter,
            "Dark center relative to the outer field. Check for dew, uneven illumination or real sky structure.",
        ));
    }
    let grid = m
        .grid_position()
        .and_then(|p| base?.grids.iter().find(|g| g.position.aligned(p)));
    let darker = |i: usize| grid.is_some_and(|b| m.background[i] < b.backgrounds[i] - 0.08);
    let blocked = adjacent(std::array::from_fn(|i| {
        let n = m.occupancy[i] as f64;
        let sparse = n <= (v.stars / 80.).max(1.)
            || grid.is_some_and(|b| b.counts[i] >= 5. && n < b.counts[i] * 0.25);
        sparse && (m.background[i] < -0.35 || darker(i))
    }));
    if blocked {
        issues.push((
            Obstruction,
            "Possible obstruction (adjacent dark regions with few stars)",
        ));
    } else if let Some(reason) = residual {
        issues.push((Background, reason));
    } else if adjacent(std::array::from_fn(darker)) {
        issues.push((
            Background,
            "Uneven background (darker than comparable frames)",
        ));
    } else if grid.is_some_and(|b| {
        b.visits >= 3
            && adjacent(std::array::from_fn(|i| {
                m.background[i] > b.backgrounds[i] + 0.08
            }))
    }) {
        issues.push((
            Background,
            "Uneven background (brighter than comparable frames)",
        ));
    }
    if let Some(reason) = grid.and_then(|g| illumination::abnormal_center(m, g)) {
        issues.push((Illumination, reason));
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
        "Need three lights with matching field or panel, setup, filter and exposure, including two with usable stars".into()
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

impl LightMeasurement {
    fn grid_position(&self) -> Option<GridPosition> {
        Some(GridPosition {
            field: self.field?,
            orientation: self.orientation?,
        })
    }

    fn comparable(&self, other: &Self) -> bool {
        self.setup == other.setup
            && self.seconds.is_some_and(|s| s.is_finite() && s > 0.)
            && self.seconds == other.seconds
            && self
                .channel
                .as_deref()
                .and_then(nonempty)
                .zip(other.channel.as_deref().and_then(nonempty))
                .is_some_and(|(a, b)| a.eq_ignore_ascii_case(b))
            && match (self.field, other.field) {
                (Some(a), Some(b)) => a.matches(b),
                (None, None) => self.setup.panel.as_deref().and_then(nonempty).is_some(),
                _ => false,
            }
    }

    // Only pointings and angles have tolerance-based comparisons. Exact
    // setup, band and duration ties therefore need no further tie breaker.
    fn seed_order(&self, other: &Self) -> std::cmp::Ordering {
        let coords = |m: &Self| m.field.map_or([0.; 3], |f| [f.ra, f.dec, f.radius]);
        let angle = |m: &Self| m.orientation.map_or(0., |o| o.angle);
        let [ra, dec, radius] = coords(self);
        let [other_ra, other_dec, other_radius] = coords(other);
        ra.total_cmp(&other_ra)
            .then_with(|| dec.total_cmp(&other_dec))
            .then_with(|| radius.total_cmp(&other_radius))
            .then_with(|| angle(self).total_cmp(&angle(other)))
    }
}

/// Compare like exposures by setup, filter, sky field and exposure. A near
/// dither can join the seed field, but cannot extend it to another pointing.
/// A pointing without a usable scale only matches the same unscaled center.
/// With no pointing, a shared explicit panel is required. Without a valid
/// filter or exposure length only independent checks can flag a light.
/// The output order always matches the input, including unscored lights.
pub fn classify_light_quality(lights: &[LightMeasurement]) -> Vec<LightAssessment> {
    let mut groups: Vec<Vec<usize>> = vec![];
    let mut assignments = vec![0; lights.len()];
    let mut order = (0..lights.len()).collect::<Vec<_>>();
    order.sort_unstable_by(|&i, &j| lights[i].seed_order(&lights[j]));
    for i in order {
        let light = &lights[i];
        let group = groups
            .iter()
            .position(|g| lights[g[0]].comparable(light))
            .unwrap_or_else(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
        groups[group].push(i);
        assignments[i] = group;
    }
    let bases = groups
        .iter()
        .map(|g| baseline(g, lights))
        .collect::<Vec<_>>();
    let mut residuals = vec![None; lights.len()];
    for group in &groups {
        illumination::compare_sky(group, lights, &mut residuals);
    }
    lights
        .iter()
        .zip(assignments)
        .zip(residuals)
        .map(|((m, g), residual)| assess(m, groups[g].len(), bases[g].as_ref(), residual))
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
                panel_scale_arcsec_px: None,
                preset: "standard".into(),
                width: 400,
                height: 300,
            },
            orientation: Some(Orientation {
                angle: 0.,
                mirrored: Some(false),
                east: None,
                bottom_up: None,
            }),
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
            calibrated_grid: None,
            occupancy: [6; 16],
            background: [0.; 16],
        }
    }
    #[test]
    fn illumination_needs_aligned_peers_and_consistent_spatial_support() {
        let stable = light();
        for sign in [1., -1.] {
            let mut outlier = stable.clone();
            outlier.metrics.center_drop = Some(-6. * sign);
            outlier.background[5] = 0.006 * sign;
            outlier.background[6] = 0.005 * sign;
            let mut batch = vec![stable.clone(); 5];
            batch.push(outlier.clone());
            let scores = classify_light_quality(&batch);
            assert!(scores[..5].iter().all(|s| s.status == LightStatus::Ok));
            assert_eq!(scores[5].flags, [LightFlag::Illumination]);
            assert!(classify_light_quality(&batch[1..])[4].flags.is_empty());
            batch[5].background[6] = 0.;
            assert!(classify_light_quality(&batch)[5].flags.is_empty());
            batch[5] = outlier;
            batch[5].orientation.as_mut().unwrap().angle = 180.;
            assert!(classify_light_quality(&batch)[5].flags.is_empty());
            batch[5].orientation = None;
            assert!(classify_light_quality(&batch)[5].flags.is_empty());
        }
    }

    #[test]
    fn stable_bright_center_and_variable_sky_are_not_anomalies() {
        let mut batch = vec![light(); 9];
        for (i, m) in batch.iter_mut().enumerate() {
            m.sky += i as f64 * 10.;
            m.metrics.center_drop = Some(-15.);
            m.background[5..7].fill(10. / m.sky);
        }
        assert!(
            classify_light_quality(&batch)
                .iter()
                .all(|s| s.status == LightStatus::Ok)
        );
        batch[8].background[..2].fill(0.15);
        assert_eq!(
            classify_light_quality(&batch)[8].flags,
            [LightFlag::Background]
        );
    }

    #[test]
    fn calibrated_comparison_registers_repeated_sky_across_a_flip() {
        use seiza_core::Wcs;
        let make = |flip, offset: f64, defect: f64| {
            let mut m = light();
            let side = 240;
            let mut pixels = vec![0.; side * side];
            for (i, p) in pixels.iter_mut().enumerate() {
                let k = if flip { side * side - 1 - i } else { i };
                let (x, y) = (k % side, k / side);
                *p = 150. + offset;
                // A compact bright nebula stays fixed on the sky.
                if (40..100).contains(&x) && (40..100).contains(&y) {
                    *p += 40.;
                }
                if (120..180).contains(&x) && (80..140).contains(&y) {
                    *p += defect;
                }
            }
            let wcs = Wcs::from_center_scale_rotation(
                (359.99, 30.),
                (119.5, 119.5),
                2.,
                if flip { 180. } else { 0. },
                false,
            );
            m.calibrated_grid =
                illumination::SkyGrid::measure(&pixels, side, side, side, side, &wcs);
            assert!(m.calibrated_grid.is_some());
            m
        };
        let mut batch = vec![make(false, 0., 0.); 5];
        // A weak change in a small part of the field is below the
        // two-visit illumination allowance.
        batch.push(make(true, 20., 2.5));
        batch.push(make(false, 5., -9.));
        batch.push(make(true, 30., 12.));
        let result = classify_light_quality(&batch);
        assert!(result[..6].iter().all(|s| s.status == LightStatus::Ok));
        assert!(result[6].reason.contains("Dark patch"));
        assert!(result[7].reason.contains("Bright patch"));
        batch.reverse();
        let reversed = classify_light_quality(&batch);
        for (a, b) in result.iter().zip(reversed.iter().rev()) {
            assert_eq!(a.reason, b.reason);
        }
        for m in &mut batch[2..] {
            m.calibrated_grid = None;
        }
        assert!(
            classify_light_quality(&batch)
                .iter()
                .all(|s| s.status == LightStatus::Ok)
        );
    }

    #[test]
    fn a_fading_patch_is_not_part_of_the_reference_sky() {
        // Rounded center drop, median sky and four central cell levels (per
        // thousand) from two visits to an H-alpha panel. The last two exposures
        // recover. Neither a change of night nor a sky level alone is bad.
        let visits = [
            (-6.27, 662.77, [5.23, 7.67, 3.37, 6.27]),
            (-5.21, 652.67, [5.32, 6.16, 2.86, 3.83]),
            (-4.92, 649.31, [5.00, 5.70, 2.74, 3.67]),
            (-4.75, 645.51, [4.96, 5.61, 2.57, 3.57]),
            (-18.46, 695.88, [15.64, 22.96, 7.39, 18.76]),
            (-13.38, 688.64, [11.61, 16.64, 5.15, 13.17]),
            (-8.88, 683.01, [7.22, 10.99, 3.37, 8.86]),
            (-5.96, 678.83, [4.55, 7.30, 2.25, 5.89]),
            (-5.06, 672.30, [4.37, 6.06, 2.11, 4.44]),
        ];
        let batch = visits.map(|(drop, sky, levels)| {
            let mut m = light();
            m.sky = sky;
            m.metrics.center_drop = Some(drop);
            for (i, level) in [5, 6, 9, 10].into_iter().zip(levels) {
                m.background[i] = level / 1000.;
            }
            m
        });
        for (i, result) in classify_light_quality(&batch).iter().enumerate() {
            assert_eq!(
                result.flags.contains(&LightFlag::Illumination),
                (4..7).contains(&i)
            );
            assert_eq!(result.status == LightStatus::Review, (4..7).contains(&i));
        }
    }

    #[test]
    fn flags_and_statuses_read_back_the_words_serde_writes() {
        // A new variant stops these matches compiling: add it to `ALL` too.
        for flag in LightFlag::ALL {
            match flag {
                LightFlag::Stars
                | LightFlag::Haze
                | LightFlag::Obstruction
                | LightFlag::Background
                | LightFlag::Illumination
                | LightFlag::DarkCenter
                | LightFlag::Trailing
                | LightFlag::Focus
                | LightFlag::Streak => {}
            }
            let word = flag.to_string();
            assert_eq!(serde_json::to_string(&flag).unwrap(), format!("{word:?}"));
            assert_eq!(word.parse::<LightFlag>().unwrap(), flag);
        }
        for status in LightStatus::ALL {
            match status {
                LightStatus::Review | LightStatus::Unscored | LightStatus::Ok => {}
            }
            let word = status.to_string();
            assert_eq!(serde_json::to_string(&status).unwrap(), format!("{word:?}"));
            assert_eq!(word.parse::<LightStatus>().unwrap(), status);
        }
        assert!("DarkCenter".parse::<LightFlag>().is_err());
        assert!("ok".parse::<LightStatus>().is_err());
    }

    #[test]
    fn missing_scale_keeps_the_pointing_and_requires_an_exact_match() {
        let field = |image: &FitsImage| {
            super::field(
                image,
                &seiza_image_io::solve_prior_from_headers(&image.headers),
            )
        };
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
    fn unknown_exposure_or_field_needs_more_evidence() {
        let check = |m: &LightMeasurement, expected| {
            let results = classify_light_quality(&[m.clone(), m.clone(), m.clone()]);
            assert!(results.iter().all(|r| r.status == expected));
        };
        let mut a = light();
        a.seconds = None;
        check(&a, LightStatus::Unscored);
        a.seconds = Some(300.);
        a.field = None;
        check(&a, LightStatus::Unscored);
        a.setup.panel = Some("  ".into());
        check(&a, LightStatus::Unscored);
        a.setup.panel = Some("R1C2".into());
        check(&a, LightStatus::Ok);
        let mut b = a.clone();
        b.channel = Some("  HA ".into());
        let mut c = a.clone();
        c.channel = Some("ha".into());
        let mut other = a.clone();
        other.setup.panel = Some("R1C3".into());
        let r = classify_light_quality(&[a, other, b, c]);
        assert_eq!(r.iter().map(|r| r.peers).collect::<Vec<_>>(), [3, 1, 3, 3]);
    }

    #[test]
    fn dither_groups_and_output_order_survive_permutations() {
        let at = |ra| {
            let mut m = light();
            m.field = Some(Field {
                ra,
                dec: 0.,
                radius: 0.1,
            });
            m
        };
        let lights = [at(0.), at(0.09), at(0.18)];
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 2, 0],
            [1, 0, 2],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let results = classify_light_quality(&order.map(|i| lights[i].clone()));
            for (r, i) in results.iter().zip(order) {
                assert_eq!(r.peers, [2, 2, 1][i]);
                assert_eq!(r.status, LightStatus::Unscored);
            }
        }
    }

    #[test]
    fn spatial_comparisons_need_aligned_grids() {
        let mut flipped = light();
        flipped.background[0..2].fill(-0.25);
        flipped.occupancy[0..2].fill(0);
        let mut original = flipped.clone();
        original.background.reverse();
        original.occupancy.reverse();
        let compare = |m| {
            let mut r = classify_light_quality(&[original.clone(), original.clone(), m]);
            r.pop().unwrap()
        };
        for angle in [180., -90.] {
            flipped.orientation.as_mut().unwrap().angle = angle;
            let r = compare(flipped.clone());
            assert_eq!(r.status, LightStatus::Ok);
            assert_eq!(r.peers, 3);
        }
        flipped.orientation.as_mut().unwrap().angle = 359.;
        assert_eq!(compare(flipped.clone()).flags, [LightFlag::Obstruction]);
        flipped.orientation.as_mut().unwrap().mirrored = Some(true);
        assert!(compare(flipped.clone()).flags.is_empty());
        flipped.orientation = None;
        assert!(compare(flipped).flags.is_empty());
    }

    #[test]
    fn grid_checks_are_stricter_than_whole_field_comparisons() {
        let mut shifted = light();
        shifted.background[5..7].fill(-0.25);
        shifted.occupancy[5..7].fill(0);
        // A stationary nebula can move between cells at the dither limit.
        shifted.field.as_mut().unwrap().dec += 0.09;
        let compare = |m| {
            classify_light_quality(&[light(), light(), m])
                .pop()
                .unwrap()
        };
        let result = compare(shifted.clone());
        assert_eq!((result.peers, result.status), (3, LightStatus::Ok));
        shifted.metrics.stars = 25.;
        let result = compare(shifted.clone());
        assert_eq!(result.flags, [LightFlag::Stars, LightFlag::Haze]);
        shifted.field.as_mut().unwrap().dec = 30.001;
        assert!(compare(shifted).flags.contains(&LightFlag::Obstruction));
    }

    #[test]
    fn nonfinite_coordinates_do_not_disturb_seed_order() {
        let mut invalid = light();
        invalid.field.as_mut().unwrap().ra = f64::NAN;
        let a = light();
        let mut b = a.clone();
        b.field.as_mut().unwrap().ra = 0.01;
        assert!(b.seed_order(&a).is_lt());
        assert!(a.seed_order(&invalid).is_lt());
        assert!(invalid.seed_order(&b).is_gt());
        let lights = [a.clone(), invalid, b, a];
        for order in [[0, 1, 2, 3], [1, 3, 0, 2], [3, 2, 1, 0]] {
            let rows = classify_light_quality(&order.map(|i| lights[i].clone()));
            for (r, i) in rows.iter().zip(order) {
                assert_eq!(r.peers, if i == 1 { 1 } else { 3 });
            }
        }
    }

    #[test]
    fn pier_side_needs_a_known_camera_angle() {
        use seiza_fits::HeaderValue::{Float, String as Text};
        let mut image = FitsImage {
            width: 2,
            height: 2,
            planes: 1,
            pixels: Pixels::U16(vec![0; 4]),
            headers: vec![("PIERSIDE".into(), Text("east".into()))],
        };
        let orientation =
            |image: &FitsImage| Orientation::from_image(image, &SolvePrior::default());
        assert!(orientation(&image).is_none());
        image.headers.push(("ROTATOR".into(), Float(0.)));
        let zero = orientation(&image).unwrap();
        for key in ["ROTATOR", "ROTATANG", "ROTPOS"] {
            image.headers[1] = (key.into(), Float(90.));
            assert!(!zero.aligned(orientation(&image).unwrap()));
        }
        image.headers.push(("ROTATANG".into(), Float(f64::NAN)));
        assert_eq!(orientation(&image).unwrap().angle, 90.);
        let unknown = orientation(&image).unwrap();
        image
            .headers
            .push(("ROWORDER".into(), Text("TOP-DOWN".into())));
        let top_down = orientation(&image).unwrap();
        assert!(!top_down.aligned(unknown));
        assert!(top_down.aligned(orientation(&image).unwrap()));
        image.headers.last_mut().unwrap().1 = Text("BOTTOM-UP".into());
        assert!(!top_down.aligned(orientation(&image).unwrap()));
    }

    #[test]
    fn normalized_clipping_uses_the_source_range() {
        for full in [255., 4095., 65535., 262143., f64::from(u32::MAX)] {
            assert_eq!(normalized_limit(full, None, None, &[]).unwrap(), 65535.);
        }
        assert_eq!(
            normalized_limit(255., Some(65535.), None, &[]).unwrap(),
            255.
        );
        assert_eq!(
            normalized_limit(128., None, Some(1. / 256.), &[]).unwrap(),
            32767.5
        );
        assert_eq!(
            normalized_limit(131072., Some(262144.), None, &[]).unwrap(),
            32767.5
        );
    }

    #[test]
    fn camera_range_errors_carry_the_values_needed_to_retry() {
        use crate::Error;
        use seiza_fits::{F32ImageData, WriteHeaderCard};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("normalized.fits");
        let headers = [
            WriteHeaderCard::new("SATURATE", HeaderValue::Integer(0)),
            WriteHeaderCard::new("SATLEVEL", HeaderValue::Integer(4294967294)),
        ];
        seiza_image_io::save_f32(
            &path,
            80,
            80,
            F32ImageData::Mono(&vec![0.25; 6400]),
            &seiza_image_io::SaveOptions {
                headers: &headers,
                ..Default::default()
            },
        )
        .unwrap();
        let measure = |normalized_full_scale| {
            measure_light_quality(
                &path,
                &LightOptions {
                    normalized_full_scale,
                    ..Default::default()
                },
            )
        };
        assert!(matches!(
            measure(None),
            Err(Error::AmbiguousSaturation {
                saturation: 4294967294.
            })
        ));
        assert!(matches!(
            measure(Some(65535.)),
            Err(Error::SaturationExceedsFullScale {
                saturation: 4294967294.,
                normalized_full_scale: 65535.,
            })
        ));
        assert!(matches!(
            measure(Some(0.)),
            Err(Error::InvalidNormalizedFullScale {
                normalized_full_scale: 0.
            })
        ));
        assert!(measure(Some(f64::from(u32::MAX))).is_ok());
    }

    #[test]
    fn wide_containers_preserve_camera_units_and_expanded_clipping_levels() {
        let adu = [600., 6300.];
        for max in [f64::from(i32::MAX), f64::from(u32::MAX), u64::MAX as f64] {
            assert_eq!(wide_sample_scale(max, None, &adu), 1.);
            for limit in [16000., 65535., 65537., 262143.] {
                assert_eq!(wide_sample_scale(max, Some(limit), &adu), 1.);
            }
            assert_eq!(wide_sample_scale(max, Some(262144.), &[80000., 81000.]), 1.);
            let multiplier = max / 65535.;
            let expanded = adu.map(|x| x * multiplier as f32);
            let partial = f64::from((16000. * multiplier) as f32);
            for limit in [None, Some(partial)] {
                assert_eq!(wide_sample_scale(max, limit, &expanded), 65535. / max);
            }
            let shift = (max + 1.) / 65536.;
            let shifted = adu.map(|x| x * shift as f32);
            assert_eq!(
                wide_sample_scale(max, Some(16000. * shift), &shifted),
                1. / shift
            );
        }
    }

    #[test]
    fn float_camera_range_requires_metadata_only_above_u16() {
        let measure = |peak, bounds| {
            let image = FitsImage {
                width: 2,
                height: 1,
                planes: 1,
                pixels: Pixels::F32(vec![600., peak]),
                headers: vec![("BITPIX".into(), seiza_fits::HeaderValue::Integer(-32))],
            };
            camera_samples(image, bounds, None, None, None)
        };
        assert_eq!(measure(65535., None).unwrap().limit, 65535.);
        assert!(matches!(
            measure(65536., None),
            Err(crate::Error::MissingSaturationLevel { sample: 65536. })
        ));
        let wide = measure(80000., Some((0., 262143.))).unwrap();
        assert_eq!(wide.limit, 262143.);
        assert_eq!(wide.pixels, [600., 80000.]);
    }

    #[test]
    fn encoding_ceiling_uses_the_bright_end_of_the_stored_range() {
        use seiza_fits::HeaderValue::{Float, Integer};
        let mut image = FitsImage {
            width: 1,
            height: 1,
            planes: 1,
            pixels: Pixels::F32(vec![0.]),
            headers: vec![
                ("SATURATE".into(), Float(3500.)),
                ("BITPIX".into(), Integer(16)),
                ("BZERO".into(), Float(32767.)),
                ("BSCALE".into(), Float(-1.)),
            ],
        };
        assert_eq!(encoding_ceiling(&image, Format::Fits), Some(65535.));
        image.headers[1].1 = Integer(8);
        assert_eq!(encoding_ceiling(&image, Format::Fits), Some(32767.));
        image.headers[1].1 = Integer(-32);
        assert_eq!(encoding_ceiling(&image, Format::Fits), None);
    }

    #[test]
    fn clipped_core_is_local_and_respects_image_edges() {
        let mut pixels = vec![600.; 100];
        pixels[9] = 30000.;
        assert!(clipped_core(&pixels, 10, (8.6, 0.4), 2.5, 30000.));
        assert!(!clipped_core(&pixels, 10, (0., 1.), 3., 30000.));
        assert!(!clipped_core(&pixels, 10, (7., 2.), 2.5, 30000.));
        assert!(!clipped_core(&pixels, 10, (9., 0.), 2.5, 65535.));
    }

    #[test]
    fn bayer_sampling_preserves_a_small_central_deficit() {
        // Odd dimensions, large channel offsets, and a partially missing cell.
        let (w, h) = (723, 483);
        let mut mosaic = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let r2 = (x as f32 / 361. - 1.).powi(2) + (y as f32 / 241. - 1.).powi(2);
                let offset = [350., 0., 0., -350.][(y % 2) * 2 + x % 2];
                mosaic.push(600. + offset - 18. * (-3. * r2).exp());
            }
        }
        mosaic[0] = f32::NAN;
        let (values, w, h) = sample(&mosaic, w, h, true);
        assert!(values[0].is_nan());
        let (drop, dark) = center(&values, w, h);
        assert!(drop.unwrap() > 10. && dark);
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
