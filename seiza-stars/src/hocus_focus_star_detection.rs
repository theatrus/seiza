use crate::psf_fitting::{PSFModel, PSFType};
/// HocusFocus star detection algorithm
/// Based on the HocusFocus plugin for N.I.N.A. by George Hilios
/// Original: https://github.com/ghilios/joko.nina.plugins
///
/// This implementation uses more sophisticated detection than standard NINA:
/// - Wavelet decomposition to remove large structures (nebulae)
/// - Kappa-Sigma noise estimation for adaptive thresholding
/// - Hot pixel filtering
/// - Multi-criteria star validation
use seiza_imgproc::morphology::{KernelShape, MorphBorder, StructuringElement};
use seiza_imgproc::wavelets::StructureRemover;

/// How large-scale structure (nebulosity, gradients) is removed before
/// candidate detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StructureRemovalMethod {
    /// Gaussian + domain-transform layer subtraction — PSF Guard's
    /// historical pipeline, kept as the compatibility default.
    Filtered,
    /// À trous B3-spline wavelet residual, matching HocusFocus
    /// StarDetectorVersion 2: iterated sparse 5-tap smoothing, one
    /// subtraction, reflect borders.
    Atrous,
}

/// How a frame's HFR and FWHM summarize its stars, after HocusFocus's
/// `MeasurementAverage` option.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MeasurementAverage {
    /// The median of the stars' values: HocusFocus's default, and what it
    /// records into an imaging catalog unless set otherwise.
    #[default]
    Median,
    /// The mean, after dropping stars whose HFR lies more than 3 MADs from
    /// the median.
    MeanOutliers,
}

/// The HocusFocus release whose detector to reproduce.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HocusFocusVersion {
    /// HocusFocus 3 measurement (centroid, clipped box HFR) on PSF Guard's
    /// own structure detection.
    #[default]
    V3,
    /// HocusFocus 4 (from July 2026) throughout: its à trous structure map
    /// with adaptive binarization, 8-connected candidates, a local
    /// background plane, the contamination gate, and HFR over a circular
    /// aperture. Build its defaults with [`HocusFocusParams::v4`].
    V4,
}

impl std::fmt::Display for HocusFocusVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::V3 => "3",
            Self::V4 => "4",
        })
    }
}

impl std::str::FromStr for HocusFocusVersion {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().trim_start_matches(['v', 'V']) {
            "3" => Ok(Self::V3),
            "4" => Ok(Self::V4),
            other => Err(format!(
                "unknown HocusFocus version {other:?}: expected 3 or 4"
            )),
        }
    }
}

/// Coarse rig class for detection presets, after HocusFocus's Simple-mode
/// pixel-scale axis. Star apparent size in PIXELS is what the detector's
/// pixel-space knobs care about, and it follows the pixel scale: wide
/// fields render stars in few pixels, long focal lengths in many.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelescopeClass {
    /// ≥ ~1.2"/px: stars span few pixels, so the minimum box shrinks and
    /// one structure layer goes — matching upstream's WideField preset.
    WideField,
    /// The regime the defaults were calibrated in.
    Standard,
    /// ≤ ~0.6"/px: stars span many pixels — one more structure layer, a
    /// larger minimum box, and (measured on the corpus, diverging from
    /// upstream's preset) no noise-reduction blur: radius 4 suppressed 75%
    /// of long-focal-length stars while long-FL frames are oversampled
    /// enough that detection does not need the blur.
    LongFocalLength,
}

impl TelescopeClass {
    /// The preset name hosts use: `widefield`, `standard` or `longfocal`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WideField => "widefield",
            Self::Standard => "standard",
            Self::LongFocalLength => "longfocal",
        }
    }

    /// The class a preset name stands for ([`Self::as_str`]), or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "widefield" => Some(Self::WideField),
            "standard" => Some(Self::Standard),
            "longfocal" => Some(Self::LongFocalLength),
            _ => None,
        }
    }
}

/// Classify a rig from its pixel scale in arcseconds per pixel.
pub fn classify_pixel_scale(arcsec_per_px: f64) -> TelescopeClass {
    if !arcsec_per_px.is_finite() || arcsec_per_px <= 0.0 {
        return TelescopeClass::Standard;
    }
    if arcsec_per_px >= 1.2 {
        TelescopeClass::WideField
    } else if arcsec_per_px <= 0.6 {
        TelescopeClass::LongFocalLength
    } else {
        TelescopeClass::Standard
    }
}

/// Pixel scale in arcseconds per pixel from the FITS headers a capture
/// writes: focal length in mm (FOCALLEN) and pixel size in µm (XPIXSZ).
pub fn pixel_scale_arcsec(focal_length_mm: f64, pixel_size_um: f64) -> Option<f64> {
    if !(focal_length_mm.is_finite() && pixel_size_um.is_finite())
        || focal_length_mm <= 0.0
        || pixel_size_um <= 0.0
    {
        return None;
    }
    Some(206.265 * pixel_size_um / focal_length_mm)
}

/// How [`HocusFocusVersion::V4`] finds stars far out of focus: wide disks,
/// and the rings ("donuts") a telescope with a central obstruction makes of
/// them. These are HocusFocus's defocus-aware donut detection and its
/// defaults, which HocusFocus itself leaves off, and `peak_response`, which
/// it does not have.
///
/// A star near focus is found and measured as without them, since all but
/// the first two act on large candidates only. The first two change which
/// structures become candidates. Sizes are in the pixels detection runs on,
/// so after `detection_binning`.
///
/// Where a wide ring is much brighter on one side, as in a telescope out of
/// collimation, the faint side may be missed, and the HFR then reads low.
#[derive(Debug, Clone, PartialEq)]
pub struct DefocusOptions {
    /// Wavelet layers on top of `structure_layers`, so that structure
    /// removal leaves large stars. Each doubles the size that survives.
    pub extra_structure_layers: usize,
    /// Diameter, in pixels, of the ellipse the structure map is closed
    /// with, which joins the pieces of a broken ring. Below 2 is off.
    pub close_size: usize,
    /// A dark centre enclosed by at least this fraction of a candidate's
    /// box counts as filled when its shape is judged. 0 is off.
    pub min_hole_fraction: f64,
    /// The longer side, in pixels, from which a candidate is large. The
    /// fields below apply to those.
    pub size_reference: f64,
    /// `max_distortion` falls in proportion to a large candidate's size, to
    /// this fraction of itself at most.
    pub min_distortion_factor: f64,
    /// `star_center_tolerance` rises in proportion to a large candidate's
    /// size, to this multiple of itself at most.
    pub center_tolerance_factor: f64,
    /// The most `star_clipping_multiplier` may be for a large candidate: a
    /// higher one leaves only a thin ring's brightest part.
    pub max_star_clip: f64,
    /// What `peak_response` is for a large candidate. 1 accepts any: a wide
    /// disk or ring is lit evenly, so its median comes close to its peak,
    /// and the brighter it is the closer. HocusFocus has no such allowance
    /// and rejects its brightest defocused stars as too flat.
    pub peak_response: f64,
}

impl Default for DefocusOptions {
    fn default() -> Self {
        Self {
            extra_structure_layers: 2,
            close_size: 5,
            min_hole_fraction: 0.15,
            size_reference: 30.0,
            min_distortion_factor: 0.25,
            center_tolerance_factor: 2.0,
            max_star_clip: 2.0,
            peak_response: 1.0,
        }
    }
}

/// Star detection parameters for HocusFocus algorithm
#[derive(Debug, Clone)]
pub struct HocusFocusParams {
    // Preprocessing
    pub hotpixel_filtering: bool,
    pub hotpixel_threshold: f64, // Percent of max ADU for hot pixel threshold
    pub noise_reduction_radius: usize, // Half-size of Gaussian kernel

    /// Integer software-binning factor applied for detection only (1 = off).
    /// Positions, HFR, and PSF sigma are reported in captured pixels
    /// regardless. Hot-pixel filtering runs at native resolution first.
    pub detection_binning: usize,

    // Image processing runs on seiza-imgproc (pure Rust, OpenCV-verified)

    // Structure detection
    pub structure_removal: StructureRemovalMethod,
    pub structure_layers: usize, // Number of wavelet layers for large structure removal
    pub noise_clipping_multiplier: f64, // Sigma multiplier for noise threshold
    pub star_clipping_multiplier: f64, // Sigma multiplier for star pixel filtering

    // Star validation criteria
    pub min_star_size: usize,
    pub max_star_size: usize,
    pub sensitivity: f64,    // Minimum (signal - background)/noise ratio
    pub peak_response: f64,  // Reject if median >= peak_response * peak
    pub max_distortion: f64, // Min pixel density (pixels/area)
    pub background_box_expansion: usize, // Pixels to expand for background estimation
    pub star_center_tolerance: f64, // Fraction of box size for center tolerance
    pub saturation_threshold: f64, // ADU value for saturation
    pub min_hfr: f64,        // Minimum HFR threshold
    /// Spacing, in pixels, of the bilinear samples HFR is measured on:
    /// HocusFocus's `PixelSampleSize`, 1 by default and 0.5 for wide fields.
    pub pixel_sample_size: f64,
    /// How the frame's HFR and FWHM summarize its stars.
    pub measurement_average: MeasurementAverage,
    /// Which HocusFocus release to reproduce. The fields below apply to
    /// [`HocusFocusVersion::V4`] only.
    pub version: HocusFocusVersion,
    /// Threshold structures against a local surface (block median plus
    /// `noise_clipping_multiplier` block noise) rather than one global level.
    pub adaptive_binarization: bool,
    /// Side, in pixels, of the blocks the adaptive surface is sampled on.
    pub adaptive_block_size: usize,
    /// Drop stars whose background ring has an eighth more than this many
    /// standard errors above the fitted plane, as a neighbour would make it;
    /// 0 turns the gate off.
    pub contamination_sensitivity: f64,
    /// Measure stars on the noise-reduced image too, as HocusFocus does for
    /// its High noise level, rather than on the hot-pixel-filtered one.
    pub measurement_noise_reduction: bool,
    /// N.I.N.A.'s autofocus inner crop ratio. N.I.N.A. passes its autofocus
    /// crop to every star detection, not only autofocus, and HocusFocus
    /// honours it (its "Use AutoFocus Crop", on by default): below 1, stars
    /// are found only in the centred region this fraction of the frame's
    /// width and height covers, and the frame's HFR and star count describe
    /// that region alone.
    pub autofocus_inner_crop_ratio: f64,
    /// N.I.N.A.'s autofocus outer crop ratio. With an inner ratio below 1
    /// and this below 1 too, stars are found in the centred region this
    /// fraction covers, outside the inner region. [`HocusFocusVersion::V3`]
    /// crops to the outer region but does not leave the inner one out.
    pub autofocus_outer_crop_ratio: f64,
    /// N.I.N.A.'s "use brightest n stars" for autofocus, which N.I.N.A.
    /// also passes to every star detection: above 0, the frame's HFR and
    /// FWHM come from the `n` stars HocusFocus ranks first by
    /// `0.3 × HFR + 0.7 × mean brightness` (brightness on its 0..1 scale, so
    /// in practice the largest), while every star still counts as
    /// detected. 0 uses them all.
    pub autofocus_brightest_stars: usize,
    /// Take candidates as 8-connected regions (HocusFocus 4.0.0.16 on)
    /// rather than with the older box-growing walk.
    pub connected_components: bool,
    /// Also find stars far out of focus, as an autofocus run needs; `None`
    /// for HocusFocus's default behaviour.
    pub defocus: Option<DefocusOptions>,

    /// Keep saturated stars detected (flagged) instead of rejecting them,
    /// and exclude them from the average HFR/FWHM while at least three
    /// unsaturated stars remain — HocusFocus's ExcludeSaturatedStarsFromHFR.
    pub keep_saturated_stars: bool,

    // PSF fitting
    pub psf_type: PSFType, // PSF model type to fit (None, Gaussian, Moffat4)
}

impl HocusFocusParams {
    /// Detection parameters adjusted for a rig class. `Standard` returns
    /// the plain defaults; the other classes shift the pixel-space knobs
    /// the way HocusFocus's Simple-mode presets do, with one corpus-driven
    /// divergence documented on [`TelescopeClass::LongFocalLength`].
    /// HocusFocus 4's Simple-mode defaults for a typical rig: noise
    /// reduction radius 4, MinHFR 1.2, saturated stars kept but left out of
    /// the frame's HFR, adaptive binarization and the contamination gate on.
    pub fn v4() -> Self {
        Self {
            version: HocusFocusVersion::V4,
            noise_reduction_radius: 4,
            min_hfr: 1.2,
            keep_saturated_stars: true,
            ..Self::default()
        }
    }

    /// HocusFocus 4's Simple-mode preset for a rig class: wide fields drop a
    /// structure layer, shrink the smallest star box and sample HFR every
    /// half pixel; long focal lengths add a layer, grow the box and raise
    /// the sensitivity threshold to 12.
    pub fn v4_for_telescope_class(class: TelescopeClass) -> Self {
        let mut params = Self::v4();
        match class {
            TelescopeClass::WideField => {
                params.structure_layers = 3;
                params.min_star_size = 4;
                params.pixel_sample_size = 0.5;
            }
            TelescopeClass::Standard => {}
            TelescopeClass::LongFocalLength => {
                params.structure_layers = 5;
                params.min_star_size = 6;
                params.sensitivity = 12.0;
            }
        }
        params
    }

    pub fn for_telescope_class(class: TelescopeClass) -> Self {
        let mut params = Self::default();
        match class {
            TelescopeClass::WideField => {
                params.structure_layers = 3;
                params.min_star_size = 4;
                params.pixel_sample_size = 0.5;
            }
            TelescopeClass::Standard => {}
            TelescopeClass::LongFocalLength => {
                params.structure_layers = 5;
                params.min_star_size = 6;
                params.noise_reduction_radius = 0;
            }
        }
        params
    }

    /// [`Self::for_telescope_class`] from whatever a frame's headers give:
    /// classify from pixel scale when both FOCALLEN and XPIXSZ are present,
    /// otherwise fall back to the standard defaults.
    pub fn for_frame_headers(
        focal_length_mm: Option<f64>,
        pixel_size_um: Option<f64>,
    ) -> (Self, TelescopeClass) {
        let class = focal_length_mm
            .zip(pixel_size_um)
            .and_then(|(focal, pixel)| pixel_scale_arcsec(focal, pixel))
            .map(classify_pixel_scale)
            .unwrap_or(TelescopeClass::Standard);
        (Self::for_telescope_class(class), class)
    }
}

/// What a host asks of a measurement detection, as the C ABI and Python
/// take it: a rig class, or the optics to classify one from, and the knobs
/// that override the class's settings.
#[derive(Debug, Clone, PartialEq)]
pub struct MeasurementOptions {
    /// The rig class. When set, it is the whole classification, and the
    /// optics below are not consulted.
    pub preset: Option<TelescopeClass>,
    /// Focal length in millimetres, for classifying the rig with
    /// `pixel_size_um` when no preset is given.
    pub focal_length_mm: Option<f64>,
    /// Pixel size in micrometres, binning included.
    pub pixel_size_um: Option<f64>,
    /// The PSF model each star is fitted with; Moffat by default.
    pub psf_type: PSFType,
    pub structure_removal: Option<StructureRemovalMethod>,
    /// At least 1; a 0 counts as 1.
    pub detection_binning: Option<usize>,
    pub keep_saturated: Option<bool>,
    pub noise_reduction_radius: Option<usize>,
    pub sensitivity: Option<f64>,
    /// When present and positive, detection retries with looser settings
    /// until it measures at least this many stars
    /// ([`detect_stars_hocus_focus_adaptive`]); otherwise one pass runs.
    pub target_star_count: Option<usize>,
}

impl Default for MeasurementOptions {
    fn default() -> Self {
        Self {
            preset: None,
            focal_length_mm: None,
            pixel_size_um: None,
            psf_type: PSFType::Moffat4,
            structure_removal: None,
            detection_binning: None,
            keep_saturated: None,
            noise_reduction_radius: None,
            sensitivity: None,
            target_star_count: None,
        }
    }
}

impl MeasurementOptions {
    /// Fill in the optics a frame's headers give, where the caller gave
    /// none: a value the caller set wins, each on its own, and an explicit
    /// preset leaves both alone.
    pub fn with_frame_optics(
        mut self,
        focal_length_mm: Option<f64>,
        pixel_size_um: Option<f64>,
    ) -> Self {
        if self.preset.is_none() {
            self.focal_length_mm = self.focal_length_mm.or(focal_length_mm);
            self.pixel_size_um = self.pixel_size_um.or(pixel_size_um);
        }
        self
    }

    /// The detector parameters: the preset's, else those of the class the
    /// optics give ([`HocusFocusParams::for_frame_headers`]), with every
    /// knob the caller set laid over them.
    pub fn params(&self) -> HocusFocusParams {
        let mut params = match self.preset {
            Some(class) => HocusFocusParams::for_telescope_class(class),
            None => HocusFocusParams::for_frame_headers(self.focal_length_mm, self.pixel_size_um).0,
        };
        params.psf_type = self.psf_type;
        if let Some(method) = self.structure_removal {
            params.structure_removal = method;
        }
        if let Some(binning) = self.detection_binning {
            params.detection_binning = binning.max(1);
        }
        if let Some(keep) = self.keep_saturated {
            params.keep_saturated_stars = keep;
        }
        if let Some(radius) = self.noise_reduction_radius {
            params.noise_reduction_radius = radius;
        }
        if let Some(value) = self.sensitivity {
            params.sensitivity = value;
        }
        params
    }

    /// Detect and measure the stars in a mono 16-bit frame: one pass, or
    /// the retry ladder when `target_star_count` is positive.
    pub fn detect(&self, data: &[u16], width: usize, height: usize) -> HocusFocusDetectionResult {
        let params = self.params();
        match self.target_star_count {
            Some(target) if target > 0 => {
                detect_stars_hocus_focus_adaptive(data, width, height, &params, target)
            }
            _ => detect_stars_hocus_focus(data, width, height, &params),
        }
    }
}

impl Default for HocusFocusParams {
    fn default() -> Self {
        Self {
            hotpixel_filtering: true,
            hotpixel_threshold: 0.001, // 0.1% of max ADU
            noise_reduction_radius: 4, // Actual default from user
            detection_binning: 1,

            // seiza-imgproc structure removal and morphology
            structure_removal: StructureRemovalMethod::Filtered,
            structure_layers: 4,
            noise_clipping_multiplier: 4.0,
            star_clipping_multiplier: 2.0,
            min_star_size: 5, // Minimum bounding box size - actual default
            max_star_size: 150,
            sensitivity: 10.0,                    // Brightness sensitivity
            peak_response: 0.75,                  // 75% - actual default
            max_distortion: 0.5,                  // Actual default
            background_box_expansion: 3,          // Actual default
            star_center_tolerance: 0.3,           // 30% - actual default
            saturation_threshold: 65535.0 * 0.99, // 99% of max
            min_hfr: 1.5,                         // Actual default
            pixel_sample_size: 1.0,
            measurement_average: MeasurementAverage::Median,
            version: HocusFocusVersion::V3,
            adaptive_binarization: true,
            adaptive_block_size: 128,
            contamination_sensitivity: 5.0,
            connected_components: true,
            defocus: None,
            measurement_noise_reduction: false,
            autofocus_inner_crop_ratio: 1.0,
            autofocus_outer_crop_ratio: 1.0,
            autofocus_brightest_stars: 0,
            keep_saturated_stars: false,
            psf_type: PSFType::None, // No PSF fitting by default
        }
    }
}

/// Detected star information
#[derive(Debug, Clone)]
pub struct HocusFocusStar {
    pub position: (f64, f64),
    pub hfr: f64,
    pub fwhm: f64,
    pub brightness: f64,
    pub background: f64,
    pub snr: f64, // Signal-to-noise ratio
    pub flux: f64,
    pub pixel_count: usize,
    /// Peak sits at the sensor's saturation level, so the measured HFR is
    /// inflated by clipping. Only set when `keep_saturated_stars` is on;
    /// with it off such candidates are rejected instead.
    pub saturated: bool,
    pub psf_model: Option<PSFModel>, // PSF fitting results
}

/// Star detection result
#[derive(Debug, Clone)]
pub struct HocusFocusDetectionResult {
    pub stars: Vec<HocusFocusStar>,
    pub average_hfr: f64,
    pub average_fwhm: f64,
    pub noise_sigma: f64,
    pub background_mean: f64,
}

/// Kappa-Sigma noise estimation result
#[derive(Debug, Clone)]
struct KappaSigmaResult {
    pub sigma: f64,
    pub background_mean: f64,
}

/// Main star detection function using HocusFocus algorithm
pub fn detect_stars_hocus_focus(
    data: &[u16],
    width: usize,
    height: usize,
    params: &HocusFocusParams,
) -> HocusFocusDetectionResult {
    let mut result = detect_in_autofocus_region(data, width, height, params);
    let n = params.autofocus_brightest_stars;
    if n > 0 && result.stars.len() > n {
        let mut ranked = result.stars.iter().collect::<Vec<_>>();
        // HocusFocus's MeanBrightness: total flux over the region's pixels,
        // on its 0..1 scale.
        let score = |s: &&HocusFocusStar| {
            s.hfr * 0.3 + s.flux / 65536.0 / s.pixel_count.max(1) as f64 * 0.7
        };
        ranked.sort_by(|a, b| score(b).total_cmp(&score(a)));
        ranked.truncate(n);
        let (hfr, fwhm) = match params.version {
            HocusFocusVersion::V4 => {
                let top = ranked.into_iter().cloned().collect::<Vec<_>>();
                crate::hocus_focus_v4::summarize(&top, params)
            }
            HocusFocusVersion::V3 => {
                let unsaturated = ranked
                    .iter()
                    .copied()
                    .filter(|s| !s.saturated)
                    .collect::<Vec<_>>();
                let pool = if unsaturated.len() >= 3 {
                    unsaturated
                } else {
                    ranked
                };
                summarize(&pool, params.measurement_average)
            }
        };
        result.average_hfr = hfr;
        result.average_fwhm = fwhm;
    }
    result
}

/// [`detect_stars_hocus_focus`] within N.I.N.A.'s autofocus crop.
fn detect_in_autofocus_region(
    data: &[u16],
    width: usize,
    height: usize,
    params: &HocusFocusParams,
) -> HocusFocusDetectionResult {
    let Some(region) = AutofocusRegion::new(params) else {
        return detect_whole_frame(data, width, height, params, None);
    };
    // HocusFocus crops at native resolution, before anything else, and
    // reports positions in the full frame.
    let (x0, y0, w, h) = region.outer.pixels_floor(width, height);
    if w < 16 || h < 16 {
        return detect_whole_frame(data, width, height, params, None);
    }
    let cropped = (y0..y0 + h)
        .flat_map(|y| data[y * width + x0..y * width + x0 + w].iter().copied())
        .collect::<Vec<_>>();
    // The inner region stays out of the search: in the cropped frame's
    // pixels for clearing structures (HocusFocus scales the full-frame
    // ratios by the cropped size), and as the full frame's rectangle for
    // dropping stars whose box touches it.
    let inner = region.inner.map(|inner| crate::hocus_focus_v4::InnerCrop {
        ratios: inner,
        excluded: {
            let (ix, iy, iw, ih) = inner.pixels_round(width, height);
            (
                ix as f64 - x0 as f64,
                iy as f64 - y0 as f64,
                iw as f64,
                ih as f64,
            )
        },
    });
    let mut result = detect_whole_frame(&cropped, w, h, params, inner);
    for star in &mut result.stars {
        star.position = (star.position.0 + x0 as f64, star.position.1 + y0 as f64);
        if let Some(psf) = &mut star.psf_model {
            psf.x0 += x0 as f64;
            psf.y0 += y0 as f64;
        }
    }
    result
}

/// A centred rectangle as fractions of the frame: start and size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CentredRatio {
    start: f64,
    size: f64,
}

impl CentredRatio {
    fn new(ratio: f64) -> Self {
        Self {
            start: (1.0 - ratio) / 2.0,
            size: ratio,
        }
    }

    /// HocusFocus's ROI rectangle: floored start, truncated size.
    pub(crate) fn pixels_floor(&self, width: usize, height: usize) -> (usize, usize, usize, usize) {
        (
            (width as f64 * self.start).floor() as usize,
            (height as f64 * self.start).floor() as usize,
            (width as f64 * self.size) as usize,
            (height as f64 * self.size) as usize,
        )
    }

    /// HocusFocus's `RatioRect.ToRectangle`: every edge rounded.
    fn pixels_round(&self, width: usize, height: usize) -> (usize, usize, usize, usize) {
        (
            (self.start * width as f64).round() as usize,
            (self.start * height as f64).round() as usize,
            (self.size * width as f64).round() as usize,
            (self.size * height as f64).round() as usize,
        )
    }
}

/// HocusFocus's `StarDetectionRegion.FromStarDetectionParams` for the
/// crop ratios N.I.N.A. passes.
struct AutofocusRegion {
    outer: CentredRatio,
    inner: Option<CentredRatio>,
}

impl AutofocusRegion {
    fn new(params: &HocusFocusParams) -> Option<Self> {
        let (inner, outer) = (
            params.autofocus_inner_crop_ratio,
            params.autofocus_outer_crop_ratio,
        );
        if !(inner < 1.0 && outer > 0.0) {
            return None;
        }
        Some(Self {
            outer: CentredRatio::new(if outer >= 1.0 { inner } else { outer }),
            inner: (outer < 1.0).then(|| CentredRatio::new(inner)),
        })
    }
}

/// [`detect_stars_hocus_focus`] on the frame or crop it is given.
fn detect_whole_frame(
    data: &[u16],
    width: usize,
    height: usize,
    params: &HocusFocusParams,
    inner: Option<crate::hocus_focus_v4::InnerCrop>,
) -> HocusFocusDetectionResult {
    // Step 1: Apply hot pixel filtering if enabled. Always at native
    // resolution — a binned average would smear hot pixels into their
    // neighbours instead of removing them.
    let working_data = if params.hotpixel_filtering {
        apply_hotpixel_filter(data, width, height, params.hotpixel_threshold)
    } else {
        data.to_vec()
    };

    // Step 1b: Software binning for detection only. Every pixel-space
    // output is scaled back to captured pixels afterwards, so callers see
    // native coordinates and HFR whatever the factor.
    let bin = params.detection_binning.max(1);
    if bin > 1 && width / bin >= 16 && height / bin >= 16 {
        let binned_width = width / bin;
        let binned_height = height / bin;
        let binned = bin_average(&working_data, width, binned_width, binned_height, bin);
        let inner = inner.map(|crop| crop.binned(bin));
        let mut result = detect_on_prepared(&binned, binned_width, binned_height, params, inner);
        rescale_result_to_native(&mut result, bin);
        return result;
    }

    detect_on_prepared(&working_data, width, height, params, inner)
}

/// The sensitivity floor the adaptive ladder relaxes to: the calibrated
/// HocusFocus default, and the SNR gate ASTAP itself uses when solving.
const ADAPTIVE_SENSITIVITY_FLOOR: f64 = 10.0;

/// [`detect_stars_hocus_focus`] with an ASTAP-style retry ladder: when a
/// pass measures fewer than `target_star_count` stars, the detector retries
/// with progressively more permissive settings and returns the first pass
/// that reaches the target, or the best pass otherwise.
///
/// The ladder relaxes exactly two things, in order:
///
/// 1. the SNR gate, down to the calibrated default of 10 when the caller
///    asked for a stricter one; then
/// 2. the detection scale — native resolution with no noise-reduction blur.
///    Rigs whose stars span only a few pixels lose most of their stars to
///    software binning plus the detection blur: the blur alone divides a
///    faint star's peak several-fold before the threshold ever sees it.
///
/// Structure removal, the shape gates, and every measurement stay exactly
/// as configured, so a returned star means the same thing on every rung.
/// A pass that finds fewer stars than a previous one is discarded rather
/// than merged: mixing rungs would mix measurement scales.
pub fn detect_stars_hocus_focus_adaptive(
    data: &[u16],
    width: usize,
    height: usize,
    params: &HocusFocusParams,
    target_star_count: usize,
) -> HocusFocusDetectionResult {
    let mut best = detect_stars_hocus_focus(data, width, height, params);
    if best.stars.len() >= target_star_count {
        return best;
    }
    for rung in adaptive_ladder(params) {
        let result = detect_stars_hocus_focus(data, width, height, &rung);
        if result.stars.len() >= target_star_count {
            return result;
        }
        if result.stars.len() > best.stars.len() {
            best = result;
        }
    }
    best
}

/// The retry rungs for [`detect_stars_hocus_focus_adaptive`], skipping any
/// rung whose settings would repeat the pass before it.
fn adaptive_ladder(params: &HocusFocusParams) -> Vec<HocusFocusParams> {
    let mut rungs = Vec::new();
    if params.sensitivity > ADAPTIVE_SENSITIVITY_FLOOR {
        let mut relaxed = params.clone();
        relaxed.sensitivity = ADAPTIVE_SENSITIVITY_FLOOR;
        rungs.push(relaxed);
    }
    if params.detection_binning > 1 || params.noise_reduction_radius > 0 {
        let mut native = params.clone();
        native.detection_binning = 1;
        native.noise_reduction_radius = 0;
        native.sensitivity = params.sensitivity.min(ADAPTIVE_SENSITIVITY_FLOOR);
        rungs.push(native);
    }
    rungs
}

/// Recommend a detection binning factor from a measured in-focus HFR in
/// captured pixels, following HocusFocus's DetectionBinningResolver: the
/// integer factor that brings the HFR closest to the detector's calibrated
/// ~3 px target, clamped to 1..=4. Recommends from a measurement only —
/// pixel-scale estimates span wider than the 1×-vs-2× decision margin.
/// Frames already at or below the calibrated band recommend 1: binning only
/// divides, so no factor can make a small star larger.
pub fn recommend_detection_binning(measured_hfr_px: f64) -> usize {
    const TARGET_HFR_PIXELS: f64 = 3.0;
    if !measured_hfr_px.is_finite() || measured_hfr_px <= 0.0 {
        return 1;
    }
    // f64::round rounds half away from zero, matching the reference.
    ((measured_hfr_px / TARGET_HFR_PIXELS).round() as usize).clamp(1, 4)
}

/// Box-average `factor`×`factor` blocks of a native-resolution frame. Right
/// and bottom remainders that do not fill a block are dropped, matching an
/// integer resample.
fn bin_average(
    data: &[u16],
    native_width: usize,
    binned_width: usize,
    binned_height: usize,
    factor: usize,
) -> Vec<u16> {
    use rayon::prelude::*;
    let mut binned = vec![0u16; binned_width * binned_height];
    let samples = (factor * factor) as u32;
    binned
        .par_chunks_mut(binned_width)
        .enumerate()
        .for_each(|(by, out_row)| {
            for (bx, out) in out_row.iter_mut().enumerate() {
                let mut sum = 0u32;
                for dy in 0..factor {
                    let row = (by * factor + dy) * native_width + bx * factor;
                    for dx in 0..factor {
                        sum += data[row + dx] as u32;
                    }
                }
                // Round-to-nearest keeps the binned background at the same
                // ADU level as the native mean.
                *out = ((sum + samples / 2) / samples) as u16;
            }
        });
    binned
}

/// Scale a binned-detection result back to captured pixels: positions land
/// on the centre of the block they were measured in, linear measures (HFR,
/// FWHM, PSF sigma) scale by the factor, areas by its square. Flux scales by
/// the block area because a binned pixel holds the block MEAN — the sum a
/// native aperture would see is `factor²` larger. Peak brightness, SNR, and
/// background stay as measured on the binned frame: averaging genuinely
/// lowers a star's peak and raises its SNR, and no rescale can undo that.
fn rescale_result_to_native(result: &mut HocusFocusDetectionResult, factor: usize) {
    let f = factor as f64;
    let center_offset = (factor - 1) as f64 / 2.0;
    for star in &mut result.stars {
        star.position = (
            star.position.0 * f + center_offset,
            star.position.1 * f + center_offset,
        );
        star.hfr *= f;
        star.fwhm *= f;
        star.pixel_count *= factor * factor;
        star.flux *= f * f;
        if let Some(psf) = &mut star.psf_model {
            psf.sigma_x *= f;
            psf.sigma_y *= f;
            psf.fwhm *= f;
            psf.x0 *= f;
            psf.y0 *= f;
        }
    }
    result.average_hfr *= f;
    result.average_fwhm *= f;
}

/// The detection pipeline from noise reduction onward, on data whose hot
/// pixels are already filtered and which may be software-binned.
fn detect_on_prepared(
    data: &[u16],
    width: usize,
    height: usize,
    params: &HocusFocusParams,
    inner: Option<crate::hocus_focus_v4::InnerCrop>,
) -> HocusFocusDetectionResult {
    if params.version == HocusFocusVersion::V4 {
        let found = crate::hocus_focus_v4::detect(data, width, height, params, inner);
        return HocusFocusDetectionResult {
            stars: found.stars,
            average_hfr: found.average_hfr,
            average_fwhm: found.average_fwhm,
            noise_sigma: found.noise_sigma,
            background_mean: found.background_mean,
        };
    }
    let mut working_data = data.to_vec();

    // Step 2: Apply noise reduction if configured
    if params.noise_reduction_radius > 0 {
        // HocusFocus uses kernel_size = radius * 2 + 1
        let kernel_size = params.noise_reduction_radius * 2 + 1;
        working_data = apply_gaussian_blur(&working_data, width, height, kernel_size);
    }

    // Step 3: Create structure map by removing large structures
    let structure_map = match create_structure_map(&working_data, width, height, params) {
        Ok(map) => map,
        Err(e) => {
            eprintln!("Error creating structure map: {}", e);
            return HocusFocusDetectionResult {
                stars: vec![],
                average_hfr: 0.0,
                average_fwhm: 0.0,
                noise_sigma: 0.0,
                background_mean: 0.0,
            };
        }
    };

    // Step 4: Estimate noise using Kappa-Sigma method.
    //
    // Filtered: measured on the structure map, the historical (validated)
    // behavior — that map is close to the smoothed image, so its sigma is
    // image-like. Atrous: the map is band-pass detail whose sigma is tiny
    // and unrelated to camera noise; HocusFocus measures the noise on the
    // noise-reduced IMAGE and thresholds the map with it, so do the same.
    //
    // Stars are measured on the hot-pixel-filtered image, not the blurred
    // one structures were found on, and clipped with the noise of the
    // blurred image: for Filtered that is a second estimate, made beside the
    // map's, which it does not depend on.
    let image_noise = || {
        use rayon::prelude::*;
        let image_f64: Vec<f64> = working_data.par_iter().map(|&v| v as f64).collect();
        kappa_sigma_noise_estimate(&image_f64, width, height, params.noise_clipping_multiplier)
    };
    let (noise_estimate, measurement_sigma) = match params.structure_removal {
        StructureRemovalMethod::Filtered => {
            let (map, image) = rayon::join(
                || {
                    kappa_sigma_noise_estimate(
                        &structure_map,
                        width,
                        height,
                        params.noise_clipping_multiplier,
                    )
                },
                image_noise,
            );
            (map, image.sigma)
        }
        StructureRemovalMethod::Atrous => {
            let image = image_noise();
            let sigma = image.sigma;
            (image, sigma)
        }
    };

    // Debug output
    crate::debug_detection!(
        "Debug HocusFocus: noise_sigma: {:.3}, background_mean: {:.3}",
        noise_estimate.sigma,
        noise_estimate.background_mean
    );

    // Step 5: Binarize structure map using noise threshold
    let median = calculate_median(&structure_map);
    let threshold = median + params.noise_clipping_multiplier * noise_estimate.sigma;

    crate::debug_detection!(
        "Debug HocusFocus: median: {:.3}, threshold: {:.3}",
        median,
        threshold
    );
    let mut binary_map = binarize(&structure_map, threshold);

    // Debug: Count non-zero pixels in binary map
    let non_zero = binary_map.iter().filter(|&&x| x).count();
    crate::debug_detection!(
        "Debug HocusFocus: Binary map has {} non-zero pixels ({:.2}%)",
        non_zero,
        non_zero as f64 / binary_map.len() as f64 * 100.0
    );

    // Apply erosion to break up connected components
    if non_zero > structure_map.len() / 100 {
        // If more than 1% of pixels are set
        binary_map = match apply_erosion(&binary_map, width, height) {
            Ok(map) => map,
            Err(e) => {
                eprintln!("Error applying erosion: {}", e);
                return HocusFocusDetectionResult {
                    stars: vec![],
                    average_hfr: 0.0,
                    average_fwhm: 0.0,
                    noise_sigma: 0.0,
                    background_mean: 0.0,
                };
            }
        };
        if crate::debug::is_debug_enabled() {
            let eroded_count = binary_map.iter().filter(|&&x| x).count();
            crate::debug_detection!(
                "Debug HocusFocus: After erosion: {} non-zero pixels ({:.2}%)",
                eroded_count,
                eroded_count as f64 / binary_map.len() as f64 * 100.0
            );
        }
    }

    // Step 6: Find star candidates
    let candidates = find_star_candidates(&binary_map, width, height, params);
    crate::debug_detection!(
        "Debug HocusFocus: Found {} star candidates",
        candidates.len()
    );

    // Step 7: Measure and validate stars, with the noise found in step 4.
    let stars = measure_stars(data, width, height, candidates, params, measurement_sigma);
    crate::debug_detection!("Debug HocusFocus: {} stars passed validation", stars.len());

    // Calculate statistics. A saturated star's HFR is inflated by peak
    // clipping, so it is excluded from the averages while at least three
    // unsaturated stars remain (HocusFocus ExcludeSaturatedStarsFromHFR);
    // it still counts as a detected star.
    let unsaturated: Vec<&HocusFocusStar> = stars.iter().filter(|s| !s.saturated).collect();
    let hfr_pool: Vec<&HocusFocusStar> = if unsaturated.len() >= 3 {
        unsaturated
    } else {
        stars.iter().collect()
    };

    let (average_hfr, average_fwhm) = summarize(&hfr_pool, params.measurement_average);

    HocusFocusDetectionResult {
        stars,
        average_hfr,
        average_fwhm,
        noise_sigma: noise_estimate.sigma,
        background_mean: noise_estimate.background_mean,
    }
}

/// The frame's HFR and FWHM from its stars, as HocusFocus summarizes them;
/// 0 for no stars.
fn summarize(stars: &[&HocusFocusStar], average: MeasurementAverage) -> (f64, f64) {
    if stars.is_empty() {
        return (0.0, 0.0);
    }
    let hfrs = stars.iter().map(|s| s.hfr).collect::<Vec<_>>();
    match average {
        MeasurementAverage::Median => {
            let fwhms = stars.iter().map(|s| s.fwhm).collect::<Vec<_>>();
            (median_mad(&hfrs).0, median_mad(&fwhms).0)
        }
        MeasurementAverage::MeanOutliers => {
            let (median, mad) = median_mad(&hfrs);
            let kept = stars
                .iter()
                .filter(|s| s.hfr <= median + 3.0 * mad && s.hfr >= median - 3.0 * mad)
                .collect::<Vec<_>>();
            let kept = if kept.is_empty() {
                stars.iter().collect()
            } else {
                kept
            };
            let n = kept.len() as f64;
            (
                kept.iter().map(|s| s.hfr).sum::<f64>() / n,
                kept.iter().map(|s| s.fwhm).sum::<f64>() / n,
            )
        }
    }
}

/// HocusFocus's `MedianMAD`: the median (mean of the middle two for an even
/// count) and 1.483 times the median absolute deviation.
fn median_mad(values: &[f64]) -> (f64, f64) {
    fn middle(sorted: &[f64]) -> f64 {
        let n = sorted.len();
        if n.is_multiple_of(2) {
            (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
        } else {
            sorted[n / 2]
        }
    }
    if values.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = middle(&sorted);
    let mut deviations = sorted
        .iter()
        .map(|v| (v - median).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(f64::total_cmp);
    (median, 1.483 * middle(&deviations))
}

/// Apply hot pixel filtering using 3x3 median filter
fn apply_hotpixel_filter(
    data: &[u16],
    width: usize,
    height: usize,
    threshold_percent: f64,
) -> Vec<u16> {
    let mut result = data.to_vec();
    let max_adu = 65535.0;
    let threshold = threshold_percent * max_adu;
    if width < 3 || height < 3 {
        return result;
    }

    // Median of each interior 3x3 neighborhood via Devillard's 19-op
    // sorting network, applied elementwise over shifted row slices so the
    // whole row's min/max ops vectorize. Same median values as sorting each
    // neighborhood, without a per-pixel allocation and sort.
    let ilen = width - 2;
    const NET: [(usize, usize); 19] = [
        (1, 2),
        (4, 5),
        (7, 8),
        (0, 1),
        (3, 4),
        (6, 7),
        (1, 2),
        (4, 5),
        (7, 8),
        (0, 3),
        (5, 8),
        (4, 7),
        (3, 6),
        (1, 4),
        (2, 5),
        (4, 7),
        (4, 2),
        (6, 4),
        (4, 2),
    ];
    // Interior rows are independent: split them across threads, with one
    // 9-row network scratch per thread. Per-pixel arithmetic is unchanged.
    use rayon::prelude::*;
    result[width..(height - 1) * width]
        .par_chunks_exact_mut(width)
        .enumerate()
        .for_each_init(
            || vec![vec![0u16; ilen]; 9],
            |p, (i, out_row)| {
                let y = i + 1;
                for (r, sy) in [y - 1, y, y + 1].into_iter().enumerate() {
                    let srow = &data[sy * width..(sy + 1) * width];
                    p[r * 3].copy_from_slice(&srow[..ilen]);
                    p[r * 3 + 1].copy_from_slice(&srow[1..1 + ilen]);
                    p[r * 3 + 2].copy_from_slice(&srow[2..2 + ilen]);
                }
                for &(a, b) in NET.iter() {
                    let (lo, hi) = (a.min(b), a.max(b));
                    let (head, tail) = p.split_at_mut(hi);
                    let (pa, pb) = (&mut head[lo], &mut tail[0]);
                    if a < b {
                        for (x, y) in pa.iter_mut().zip(pb.iter_mut()) {
                            let (mn, mx) = ((*x).min(*y), (*x).max(*y));
                            *x = mn;
                            *y = mx;
                        }
                    } else {
                        for (y, x) in pa.iter_mut().zip(pb.iter_mut()) {
                            let (mn, mx) = ((*x).min(*y), (*x).max(*y));
                            *x = mn;
                            *y = mx;
                        }
                    }
                }
                let out = &mut out_row[1..1 + ilen];
                let center = &data[y * width + 1..y * width + 1 + ilen];
                for ((o, &c), &m) in out.iter_mut().zip(center.iter()).zip(p[4].iter()) {
                    if (c as f64 - m as f64).abs() > threshold {
                        *o = m;
                    }
                }
            },
        );

    result
}

/// Apply Gaussian blur for noise reduction
fn apply_gaussian_blur(data: &[u16], width: usize, height: usize, kernel_size: usize) -> Vec<u16> {
    // Generate Gaussian kernel
    let radius = kernel_size / 2;
    let mut kernel = vec![0.0; kernel_size * kernel_size];
    let sigma = radius as f64 / 2.0;
    let two_sigma_sq = 2.0 * sigma * sigma;
    let mut sum = 0.0;

    for y in 0..kernel_size {
        for x in 0..kernel_size {
            let dx = x as f64 - radius as f64;
            let dy = y as f64 - radius as f64;
            let value = (-((dx * dx + dy * dy) / two_sigma_sq)).exp();
            kernel[y * kernel_size + x] = value;
            sum += value;
        }
    }

    // Normalize kernel
    for k in kernel.iter_mut() {
        *k /= sum;
    }

    // Apply convolution. HocusFocus uses the full 2D kernel (not a
    // separable pair), so keep it — but accumulate axis-swapped: for each
    // tap, add tap * shifted-row elementwise into a row accumulator. Every
    // output pixel still receives its terms in the same (ky, kx) order as
    // the naive per-pixel loop, so the result is bit-identical, and the
    // inner loop vectorizes instead of doing k*k scalar ops per pixel.
    let mut result = vec![0u16; width * height];
    if width < kernel_size || height < kernel_size {
        return result;
    }
    // Output rows are independent: split them across threads with one row
    // accumulator per thread. Tap order per output pixel is unchanged.
    use rayon::prelude::*;
    let ilen = width - 2 * radius;
    result[radius * width..(height - radius) * width]
        .par_chunks_exact_mut(width)
        .enumerate()
        .for_each_init(
            || vec![0f64; ilen],
            |acc, (i, out_row)| {
                let y = i + radius;
                acc.fill(0.0);
                for ky in 0..kernel_size {
                    let srow = &data[(y + ky - radius) * width..(y + ky - radius + 1) * width];
                    for kx in 0..kernel_size {
                        let kv = kernel[ky * kernel_size + kx];
                        let s = &srow[kx..kx + ilen];
                        for (a, &v) in acc.iter_mut().zip(s.iter()) {
                            *a += v as f64 * kv;
                        }
                    }
                }
                let orow = &mut out_row[radius..radius + ilen];
                for (o, &a) in orow.iter_mut().zip(acc.iter()) {
                    *o = a as u16;
                }
            },
        );

    result
}

/// Create structure map by subtracting wavelet residual layer
fn create_structure_map(
    data: &[u16],
    width: usize,
    height: usize,
    params: &HocusFocusParams,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    use rayon::prelude::*;
    let float_data: Vec<f32> = data.par_iter().map(|&v| v as f32).collect();
    let wavelet_remover = StructureRemover::new(params.structure_layers);

    let mut structure_map = vec![0f64; data.len()];
    match params.structure_removal {
        StructureRemovalMethod::Filtered => {
            // Multi-scale structure removal (Gaussian + domain-transform
            // layers, reproducing the former OpenCV filter pipeline
            // bit-for-bit in intent). The pipeline is f32 internally and u16
            // camera values are exact in f32, so the f32 entry point skips
            // two full-image f64 conversions while producing bit-identical
            // residuals; the subtraction below is done in f64 exactly as
            // before (each operand widens exactly).
            let residual =
                wavelet_remover.remove_structures_filtered_f32(&float_data, width, height);

            // Subtract residual from original to remove large structures
            structure_map
                .par_chunks_mut(4096)
                .zip(data.par_chunks(4096).zip(residual.par_chunks(4096)))
                .for_each(|(out, (d, r))| {
                    for ((o, &dv), &rv) in out.iter_mut().zip(d.iter()).zip(r.iter()) {
                        *o = (dv as f64 - rv as f64).max(0.0);
                    }
                });
        }
        StructureRemovalMethod::Atrous => {
            // HocusFocus StarDetectorVersion 2: the à trous B3-spline chain
            // residual subtracted once, clamped at zero. Removes nebulosity
            // and gradients as band-limited structure rather than relying on
            // the binarize threshold to reject them.
            let map = wavelet_remover.structure_map_atrous_chain(&float_data, width, height);
            structure_map
                .par_chunks_mut(4096)
                .zip(map.par_chunks(4096))
                .for_each(|(out, m)| {
                    for (o, &mv) in out.iter_mut().zip(m.iter()) {
                        *o = mv as f64;
                    }
                });
        }
    }

    // Debug statistics cost six full passes over the map — only compute
    // them when debug output is actually enabled.
    if crate::debug::is_debug_enabled() {
        let min = structure_map.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let max = structure_map
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        let non_zero = structure_map.iter().filter(|&&v| v > 0.0).count();
        let above_10 = structure_map.iter().filter(|&&v| v > 10.0).count();
        let above_50 = structure_map.iter().filter(|&&v| v > 50.0).count();
        let above_100 = structure_map.iter().filter(|&&v| v > 100.0).count();

        crate::debug_detection!(
            "Debug structure_map: min={:.1}, max={:.1}, non_zero={} ({:.1}%)",
            min,
            max,
            non_zero,
            non_zero as f64 / structure_map.len() as f64 * 100.0
        );
        crate::debug_detection!(
            "  Above 10: {} ({:.1}%), Above 50: {} ({:.1}%), Above 100: {} ({:.1}%)",
            above_10,
            above_10 as f64 / structure_map.len() as f64 * 100.0,
            above_50,
            above_50 as f64 / structure_map.len() as f64 * 100.0,
            above_100,
            above_100 as f64 / structure_map.len() as f64 * 100.0
        );
    }

    // Apply smoothing to blend edges
    let kernel_size = params.structure_layers * 2 + 1;
    smooth_gaussian(&mut structure_map, width, height, kernel_size);

    Ok(structure_map)
}

/// Smooth with Gaussian kernel
fn smooth_gaussian(data: &mut [f64], width: usize, height: usize, kernel_size: usize) {
    let sigma = kernel_size as f64 / 3.0;
    let radius = kernel_size / 2;

    // Generate kernel
    let mut kernel = vec![0.0; kernel_size * kernel_size];
    let mut sum = 0.0;
    for y in 0..kernel_size {
        for x in 0..kernel_size {
            let dx = x as f64 - radius as f64;
            let dy = y as f64 - radius as f64;
            let value = (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
            kernel[y * kernel_size + x] = value;
            sum += value;
        }
    }
    for k in kernel.iter_mut() {
        *k /= sum;
    }

    // Apply convolution, axis-swapped like apply_gaussian_blur: per tap,
    // add tap * shifted-row into a row accumulator. Each output pixel
    // receives its terms in the same (ky, kx) order as the naive loop, so
    // the sums are bit-identical, and the inner loop vectorizes.
    if width < kernel_size || height < kernel_size {
        return;
    }
    // Output rows are independent: split them across threads with one row
    // accumulator per thread. Tap order per output pixel is unchanged.
    use rayon::prelude::*;
    let original = data.to_vec();
    let ilen = width - 2 * radius;
    data[radius * width..(height - radius) * width]
        .par_chunks_exact_mut(width)
        .enumerate()
        .for_each_init(
            || vec![0f64; ilen],
            |acc, (i, out_row)| {
                let y = i + radius;
                acc.fill(0.0);
                for ky in 0..kernel_size {
                    let srow = &original[(y + ky - radius) * width..(y + ky - radius + 1) * width];
                    for kx in 0..kernel_size {
                        let kv = kernel[ky * kernel_size + kx];
                        let sr = &srow[kx..kx + ilen];
                        for (a, &v) in acc.iter_mut().zip(sr.iter()) {
                            *a += v * kv;
                        }
                    }
                }
                out_row[radius..radius + ilen].copy_from_slice(acc);
            },
        );
}

/// Kappa-Sigma noise estimation matching HocusFocus implementation
fn kappa_sigma_noise_estimate(
    data: &[f64],
    _width: usize,
    _height: usize,
    clipping_multiplier: f64,
) -> KappaSigmaResult {
    let allowed_error = 0.00001;
    let max_iterations = 5;
    let mut threshold = f64::MAX;
    let mut last_sigma = 1.0;
    let mut last_mean = 1.0;
    let mut num_iterations = 0;

    while num_iterations < max_iterations {
        // Stream the clipped subset instead of collecting it: the filter
        // preserves element order, and the mean and variance passes visit
        // the same values in the same order as they did over the collected
        // mask, so the sums are bit-identical — without allocating up to
        // the full map size on every iteration.
        let keep = |x: &&f64| -> bool {
            num_iterations == 0 || (**x > f64::EPSILON && **x < threshold - f64::EPSILON)
        };

        let mut count = 0usize;
        let mut sum = 0.0f64;
        for x in data.iter().filter(keep) {
            sum += *x;
            count += 1;
        }
        if count == 0 {
            break;
        }

        // Calculate mean and standard deviation
        let mean = sum / count as f64;
        let variance = data
            .iter()
            .filter(keep)
            .map(|&x| (x - mean).powi(2))
            .sum::<f64>()
            / count as f64;
        let sigma = variance.sqrt();

        num_iterations += 1;

        // Check convergence (absolute difference, not relative)
        if num_iterations > 1 {
            let sigma_convergence_error = (sigma - last_sigma).abs();
            if sigma_convergence_error <= allowed_error {
                last_sigma = sigma;
                last_mean = mean;
                break;
            }
        }

        threshold = mean + clipping_multiplier * sigma;
        last_sigma = sigma;
        last_mean = mean;
    }

    KappaSigmaResult {
        sigma: last_sigma,
        background_mean: last_mean,
    }
}

/// Calculate median of data
fn calculate_median(data: &[f64]) -> f64 {
    // Selection instead of a full sort: same median value, O(n) not
    // O(n log n) — this runs over the entire structure map.
    let mut values: Vec<f64> = data.to_vec();
    let len = values.len();
    let (lower, upper, _) =
        values.select_nth_unstable_by(len / 2, |a, b| a.partial_cmp(b).unwrap());
    if len.is_multiple_of(2) {
        let below = lower.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (below + *upper) / 2.0
    } else {
        *upper
    }
}

/// Binarize data using threshold
fn binarize(data: &[f64], threshold: f64) -> Vec<bool> {
    data.iter().map(|&v| v > threshold).collect()
}

/// Convert bool vector to u8 vector for image processing
fn bool_to_u8(binary_map: &[bool]) -> Vec<u8> {
    binary_map
        .iter()
        .map(|&b| if b { 255u8 } else { 0u8 })
        .collect()
}

/// Convert u8 vector back to bool vector
fn u8_to_bool(data: &[u8]) -> Vec<bool> {
    data.iter().map(|&v| v > 127).collect()
}

/// Apply morphological erosion to break up connected components
fn apply_erosion(
    binary_map: &[bool],
    width: usize,
    height: usize,
) -> Result<Vec<bool>, Box<dyn std::error::Error>> {
    let u8_data = bool_to_u8(binary_map);
    // Ellipse is better for breaking up components; reflected border like
    // the former OpenCV call.
    let se = StructuringElement::new(KernelShape::Ellipse, 3);
    let eroded =
        seiza_imgproc::morphology::erode(&u8_data, width, height, &se, MorphBorder::Reflect);
    Ok(u8_to_bool(&eroded))
}

/// Find star candidates from binary map using HocusFocus-style scanning
fn find_star_candidates(
    binary_map: &[bool],
    width: usize,
    height: usize,
    params: &HocusFocusParams,
) -> Vec<StarCandidate> {
    let mut candidates = Vec::new();
    let mut structure_map = binary_map.to_vec();

    let mut total_structures = 0;
    let mut too_small = 0;
    let mut too_large = 0;

    // Scan the image from top-left, expanding rightward and downward
    for y_top in 0..(height - 1) {
        for x_left in 0..(width - 1) {
            let idx = y_top * width + x_left;

            // Skip background pixels and already processed pixels
            if !structure_map[idx] {
                continue;
            }

            total_structures += 1;

            let mut star_pixels = Vec::new();
            let mut star_bounds = (x_left, y_top, 1, 1); // x, y, width, height

            // Grow the star bounding box downward and rightward
            let mut y = y_top;
            loop {
                let mut row_points_added = 0;
                let row_start = y * width;

                // Check if starting pixel is part of star
                let x = x_left;
                if x < width && structure_map[row_start + x] {
                    star_pixels.push((x, y));
                    row_points_added += 1;
                }

                // Expand leftward from starting position
                let mut row_start_x = x;
                if row_points_added > 0 {
                    while row_start_x > 0 && structure_map[row_start + row_start_x - 1] {
                        row_start_x -= 1;
                        star_pixels.push((row_start_x, y));
                        row_points_added += 1;
                    }
                }

                // Expand rightward from starting position
                let mut row_end_x = x;
                while row_end_x < width - 1 {
                    if !structure_map[row_start + row_end_x + 1] {
                        if row_points_added > 0 || row_end_x >= star_bounds.0 + star_bounds.2 {
                            break;
                        }
                        row_end_x += 1;
                    } else {
                        row_end_x += 1;
                        star_pixels.push((row_end_x, y));
                        row_points_added += 1;
                    }
                }

                // Update bounding box
                if row_start_x < star_bounds.0 {
                    star_bounds.2 += star_bounds.0 - row_start_x;
                    star_bounds.0 = row_start_x;
                }
                if row_end_x >= star_bounds.0 + star_bounds.2 {
                    star_bounds.2 = row_end_x - star_bounds.0 + 1;
                }

                // No points added on this row, we're done
                if row_points_added == 0 {
                    star_bounds.3 = y - y_top;
                    break;
                }

                // Reached bottom of image
                if y >= height - 1 {
                    star_bounds.3 = y - y_top + 1;
                    break;
                }

                y += 1;
            }

            // Check size constraints BEFORE clearing the map
            if star_bounds.2 < params.min_star_size || star_bounds.3 < params.min_star_size {
                too_small += 1;
                crate::debug_detection!(
                    "  Structure too small: {}x{} at ({},{})",
                    star_bounds.2,
                    star_bounds.3,
                    star_bounds.0,
                    star_bounds.1
                );
                // Still need to clear to avoid re-processing
                for sy in star_bounds.1..(star_bounds.1 + star_bounds.3).min(height) {
                    for sx in star_bounds.0..(star_bounds.0 + star_bounds.2).min(width) {
                        structure_map[sy * width + sx] = false;
                    }
                }
                continue;
            }

            if star_bounds.2 > params.max_star_size || star_bounds.3 > params.max_star_size {
                too_large += 1;
                crate::debug_detection!(
                    "  Structure too large: {}x{} at ({},{})",
                    star_bounds.2,
                    star_bounds.3,
                    star_bounds.0,
                    star_bounds.1
                );
                // Still need to clear to avoid re-processing
                for sy in star_bounds.1..(star_bounds.1 + star_bounds.3).min(height) {
                    for sx in star_bounds.0..(star_bounds.0 + star_bounds.2).min(width) {
                        structure_map[sy * width + sx] = false;
                    }
                }
                continue;
            }

            // Clear pixels now that we know it's a valid size
            for sy in star_bounds.1..(star_bounds.1 + star_bounds.3).min(height) {
                for sx in star_bounds.0..(star_bounds.0 + star_bounds.2).min(width) {
                    structure_map[sy * width + sx] = false;
                }
            }

            candidates.push(StarCandidate {
                pixels: star_pixels,
                bounding_box: star_bounds,
            });
        }
    }

    crate::debug_detection!(
        "Debug star scanning: total_structures={}, too_small={}, too_large={}, candidates={}",
        total_structures,
        too_small,
        too_large,
        candidates.len()
    );

    candidates
}

#[derive(Debug, Clone)]
struct StarCandidate {
    pixels: Vec<(usize, usize)>,
    bounding_box: (usize, usize, usize, usize), // x, y, width, height
}

/// Measure and validate star candidates as HocusFocus's
/// `EvaluateStarCandidate` does, in its order of gates. `data` is the image
/// stars are measured on and `sigma` the noise that clips them. Each
/// candidate is measured alone, so they are measured in parallel and kept in
/// their order.
fn measure_stars(
    data: &[u16],
    width: usize,
    height: usize,
    candidates: Vec<StarCandidate>,
    params: &HocusFocusParams,
    sigma: f64,
) -> Vec<HocusFocusStar> {
    use rayon::prelude::*;
    let measured: Vec<Result<HocusFocusStar, RejectReason>> = candidates
        .par_iter()
        .map(|candidate| measure_star(data, width, height, candidate, params, sigma))
        .collect();
    let mut stars = Vec::with_capacity(measured.len());
    let mut rejected_by_gate = [0usize; GATE_NAMES.len()];
    for outcome in measured {
        match outcome {
            Ok(star) => stars.push(star),
            Err(reason) => rejected_by_gate[reason as usize] += 1,
        }
    }

    if crate::debug::is_debug_enabled() {
        let census: Vec<String> = GATE_NAMES
            .iter()
            .zip(rejected_by_gate.iter())
            .filter(|(_, count)| **count > 0)
            .map(|(name, count)| format!("{name}={count}"))
            .collect();
        crate::debug_detection!(
            "Debug gate census: accepted={} rejected: {}",
            stars.len(),
            census.join(" ")
        );
    }

    stars
}

/// One candidate measured and validated, or the gate that turns it away.
fn measure_star(
    data: &[u16],
    width: usize,
    height: usize,
    candidate: &StarCandidate,
    params: &HocusFocusParams,
    sigma: f64,
) -> Result<HocusFocusStar, RejectReason> {
    let (bx, by, bw, bh) = candidate.bounding_box;
    if bw < params.min_star_size || bh < params.min_star_size {
        return Err(RejectReason::TooSmallBox);
    }
    if bx == 0 || by == 0 || bx + bw >= width || by + bh >= height {
        return Err(RejectReason::OnBorder);
    }
    let d = bw.max(bh) as f64;
    if (candidate.pixels.len() as f64 / d / d) < params.max_distortion {
        return Err(RejectReason::TooDistorted);
    }
    let Some(measured) = star_parameters(data, width, height, candidate, params, sigma) else {
        return Err(RejectReason::Degenerate);
    };

    // A clipped peak means the measured HFR is unreliable. With
    // keep_saturated_stars the star survives, flagged, and is excluded
    // from the average HFR below; without it the gate rejects it.
    let saturated = (measured.background + measured.peak) >= params.saturation_threshold;
    if saturated && !params.keep_saturated_stars {
        return Err(RejectReason::Saturated);
    }
    if measured.normalized_brightness / sigma.max(f64::MIN_POSITIVE) <= params.sensitivity {
        return Err(RejectReason::LowSensitivity);
    }
    let tolerance_x = bw as f64 * params.star_center_tolerance;
    let tolerance_y = bh as f64 * params.star_center_tolerance;
    let min_x = bx as f64 + (bw as f64 - tolerance_x) / 2.0;
    let min_y = by as f64 + (bh as f64 - tolerance_y) / 2.0;
    let (cx, cy) = measured.center;
    if cx < min_x || cx > min_x + tolerance_x || cy < min_y || cy > min_y + tolerance_y {
        return Err(RejectReason::OffCenter);
    }
    if measured.star_median >= params.peak_response * measured.peak {
        return Err(RejectReason::TooFlat);
    }
    let Some(hfr) = sampled_hfr(
        data,
        width,
        height,
        measured.center,
        candidate.bounding_box,
        measured.background,
        params.star_clipping_multiplier * sigma,
        params.pixel_sample_size,
    ) else {
        return Err(RejectReason::Degenerate);
    };
    if hfr <= params.min_hfr {
        return Err(RejectReason::HfrTooSmall);
    }

    let psf_model = if params.psf_type != PSFType::None {
        use crate::psf_fitting::PSFFitter;
        let fitter = PSFFitter::new(params.psf_type);
        fitter.fit_star(
            data,
            width,
            height,
            cx,
            cy,
            bw as f64,
            bh as f64,
            measured.background,
            measured.background + measured.peak,
        )
    } else {
        None
    };
    // Without a PSF fit, the FWHM of a Gaussian with this HFR.
    let fwhm = psf_model.as_ref().map_or(hfr * 2.0 * 1.177, |psf| psf.fwhm);

    Ok(HocusFocusStar {
        position: measured.center,
        hfr,
        fwhm,
        brightness: measured.background + measured.peak,
        background: measured.background,
        snr: measured.peak / sigma.max(0.001),
        flux: measured.total_flux,
        pixel_count: candidate.pixels.len(),
        saturated,
        psf_model,
    })
}

/// A candidate's measurements from HocusFocus's `ComputeStarParameters`.
/// Brightnesses are above the background.
struct CandidateMeasure {
    center: (f64, f64),
    background: f64,
    total_flux: f64,
    peak: f64,
    /// The peak less `1 − peak_response` of the mean brightness, which the
    /// sensitivity gate compares with the noise.
    normalized_brightness: f64,
    star_median: f64,
}

/// HocusFocus's `ComputeStarParameters`: the background is the median of a
/// ring `background_box_expansion` pixels wide around the bounding box, and
/// the centre is the centroid of the candidate's pixels more than
/// `star_clipping_multiplier` σ above it, weighted by their brightness above
/// the background. `None` when fewer than two pixels clear the clip or
/// they are all equal.
fn star_parameters(
    data: &[u16],
    width: usize,
    height: usize,
    candidate: &StarCandidate,
    params: &HocusFocusParams,
    sigma: f64,
) -> Option<CandidateMeasure> {
    let (bx, by, bw, bh) = candidate.bounding_box;
    let expansion = params.background_box_expansion;
    let (x0, y0) = (bx.saturating_sub(expansion), by.saturating_sub(expansion));
    let (x1, y1) = (
        (bx + bw + expansion).min(width),
        (by + bh + expansion).min(height),
    );
    let mut ring = Vec::with_capacity((x1 - x0) * (y1 - y0));
    for y in y0..y1 {
        for x in x0..x1 {
            if x < bx || x >= bx + bw || y < by || y >= by + bh {
                ring.push(data[y * width + x] as f64);
            }
        }
    }
    if ring.is_empty() {
        return None;
    }
    ring.sort_by(f64::total_cmp);
    // The upper middle for an even count, as HocusFocus indexes it.
    let background = ring[ring.len() >> 1];
    let threshold = background + params.star_clipping_multiplier * sigma;

    let above = candidate
        .pixels
        .iter()
        .filter_map(|&(x, y)| {
            let value = data[y * width + x] as f64;
            (value > threshold).then_some((x, y, value - background))
        })
        .collect::<Vec<_>>();
    let (lowest, highest) = above
        .iter()
        .fold((f64::MAX, f64::MIN), |(lo, hi), &(_, _, v)| {
            (lo.min(v), hi.max(v))
        });
    if above.len() < 2 || highest <= lowest {
        return None;
    }
    let (mut sx, mut sy, mut total, mut peak) = (0.0, 0.0, 0.0, 0.0f64);
    for &(x, y, v) in &above {
        sx += v * x as f64;
        sy += v * y as f64;
        total += v;
        peak = peak.max(v);
    }
    let mut values = above.iter().map(|&(_, _, v)| v).collect::<Vec<_>>();
    values.sort_by(f64::total_cmp);
    let n = values.len();
    // HocusFocus writes `values[n >> 1 + 1]`, and `>>` binds after `+`, so
    // the lower of the two it averages is the value a quarter of the way up.
    let star_median = if n % 2 == 1 {
        values[n >> 1]
    } else {
        (values[n >> 2] + values[n >> 1]) / 2.0
    };
    let mean_flux = total / candidate.pixels.len() as f64;
    Some(CandidateMeasure {
        center: (sx / total, sy / total),
        background,
        total_flux: total,
        peak,
        normalized_brightness: peak - (1.0 - params.peak_response) * mean_flux,
        star_median,
    })
}

/// HocusFocus's `MeasureStar`: the brightness-weighted mean distance from
/// the centre of bilinear samples, `step` pixels apart and aligned so the
/// centre is one of them, over the bounding box and one pixel past its right
/// and bottom edges. Each sample counts only by how far it rises above the
/// background plus `clip`. `None` when nothing does.
#[allow(clippy::too_many_arguments)]
fn sampled_hfr(
    data: &[u16],
    width: usize,
    height: usize,
    center: (f64, f64),
    bounding_box: (usize, usize, usize, usize),
    background: f64,
    clip: f64,
    step: f64,
) -> Option<f64> {
    let (bx, by, bw, bh) = bounding_box;
    let (cx, cy) = center;
    let step = if step > 0.0 { step } else { 1.0 };
    let start_x = cx - step * ((cx - bx as f64) / step).floor();
    let start_y = cy - step * ((cy - by as f64) / step).floor();
    let (end_x, end_y) = ((bx + bw) as f64, (by + bh) as f64);
    let sample = |x: f64, y: f64| {
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(width - 1), (y0 + 1).min(height - 1));
        let (fx, fy) = (x - x0 as f64, y - y0 as f64);
        let at = |x: usize, y: usize| data[y * width + x] as f64;
        let top = at(x0, y0) + fx * (at(x1, y0) - at(x0, y0));
        let bottom = at(x0, y1) + fx * (at(x1, y1) - at(x0, y1));
        top + fy * (bottom - top)
    };
    let (mut weighted, mut total) = (0.0, 0.0);
    let mut y = start_y;
    while y <= end_y {
        let mut x = start_x;
        while x <= end_x {
            let value = sample(x, y) - background - clip;
            if value > 0.0 {
                weighted += value * ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
                total += value;
            }
            x += step;
        }
        y += step;
    }
    (total > 0.0).then(|| weighted / total)
}

/// Why a measured candidate was not accepted as a star. Indexes
/// [`GATE_NAMES`]; used for the debug rejection census.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RejectReason {
    TooSmallBox = 0,
    OnBorder = 1,
    TooDistorted = 2,
    LowSensitivity = 3,
    OffCenter = 4,
    TooFlat = 5,
    HfrTooSmall = 6,
    Saturated = 7,
    /// Fewer than two pixels clear the star clip, or nothing rises above it
    /// for the HFR.
    Degenerate = 8,
}

const GATE_NAMES: [&str; 9] = [
    "small_box",
    "border",
    "distorted",
    "low_sensitivity",
    "off_center",
    "too_flat",
    "hfr_too_small",
    "saturated",
    "degenerate",
];

#[cfg(test)]
mod tests {
    use super::*;

    /// A Gaussian star of `sigma` at (`cx`, `cy`) on a flat sky of 1000 in
    /// a `size` × `size` image.
    fn gaussian_image(size: usize, cx: f64, cy: f64, sigma: f64, peak: f64) -> Vec<u16> {
        (0..size * size)
            .map(|i| {
                let (x, y) = ((i % size) as f64, (i / size) as f64);
                let d2 = (x - cx).powi(2) + (y - cy).powi(2);
                (1000.0 + peak * (-d2 / (2.0 * sigma * sigma)).exp()).round() as u16
            })
            .collect()
    }

    #[test]
    fn hfr_is_sampled_over_the_box_above_the_clip() {
        // Unclipped, the brightness-weighted mean distance of a Gaussian is
        // σ·sqrt(π/2) ≈ 1.2533σ; the box reaches 4σ, which trims it a little.
        let sigma = 2.0;
        let data = gaussian_image(41, 20.3, 19.6, sigma, 20000.0);
        let bounds = (12, 12, 17, 17);
        let hfr = sampled_hfr(&data, 41, 41, (20.3, 19.6), bounds, 1000.0, 0.0, 1.0).unwrap();
        assert!((hfr - 1.2533 * sigma).abs() < 0.08, "{hfr}");
        // Clipping 2% of the peak drops the faint wings HocusFocus drops.
        let clipped = sampled_hfr(&data, 41, 41, (20.3, 19.6), bounds, 1000.0, 400.0, 1.0).unwrap();
        assert!(clipped < hfr - 0.1, "{clipped} vs {hfr}");
        // Half-pixel sampling measures the same profile, on the bilinear
        // surface between pixels.
        let fine = sampled_hfr(&data, 41, 41, (20.3, 19.6), bounds, 1000.0, 0.0, 0.5).unwrap();
        assert!((fine - hfr).abs() / hfr < 0.1, "{fine} vs {hfr}");
        assert!(sampled_hfr(&data, 41, 41, (20.3, 19.6), bounds, 1000.0, 1e9, 1.0).is_none());
    }

    #[test]
    fn candidate_centre_is_brightness_weighted_above_the_clip() {
        let data = gaussian_image(41, 20.3, 19.6, 2.0, 20000.0);
        // The structure blob is lopsided towards the right; an unweighted
        // mean of its pixels would sit right of the star.
        let pixels = (14..=29)
            .flat_map(|x| (14..=26).map(move |y| (x, y)))
            .collect::<Vec<_>>();
        let candidate = StarCandidate {
            pixels,
            bounding_box: (14, 14, 16, 13),
        };
        let params = HocusFocusParams::default();
        let measured = star_parameters(&data, 41, 41, &candidate, &params, 5.0).unwrap();
        assert!(
            (measured.center.0 - 20.3).abs() < 0.02,
            "{:?}",
            measured.center
        );
        assert!(
            (measured.center.1 - 19.6).abs() < 0.02,
            "{:?}",
            measured.center
        );
        assert_eq!(measured.background, 1000.0);
        assert!(measured.peak > 19000.0);
    }

    #[test]
    fn frame_hfr_is_the_median_unless_asked_for_the_mean() {
        let star = |hfr: f64| HocusFocusStar {
            position: (0.0, 0.0),
            hfr,
            fwhm: 2.0 * hfr,
            brightness: 0.0,
            background: 0.0,
            snr: 0.0,
            flux: 0.0,
            pixel_count: 0,
            saturated: false,
            psf_model: None,
        };
        let stars = [2.0, 2.1, 2.2, 2.3, 9.0].map(star);
        let pool = stars.iter().collect::<Vec<_>>();
        assert_eq!(summarize(&pool, MeasurementAverage::Median), (2.2, 4.4));
        // The 9 px outlier lies beyond 3 MADs and is dropped from the mean.
        let (mean, _) = summarize(&pool, MeasurementAverage::MeanOutliers);
        assert!((mean - 2.15).abs() < 1e-9, "{mean}");
        assert_eq!(summarize(&[], MeasurementAverage::Median), (0.0, 0.0));
    }

    fn lcg_u16(len: usize, mut state: u64) -> Vec<u16> {
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                (state >> 48) as u16
            })
            .collect()
    }

    /// The retired per-pixel implementation, kept as the reference the
    /// vectorized network must match exactly.
    fn hotpixel_reference(
        data: &[u16],
        width: usize,
        height: usize,
        threshold_percent: f64,
    ) -> Vec<u16> {
        let mut result = data.to_vec();
        let threshold = threshold_percent * 65535.0;
        for y in 1..(height - 1) {
            for x in 1..(width - 1) {
                let idx = y * width + x;
                let center = data[idx] as f64;
                let mut neighbors = Vec::with_capacity(9);
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let ny = (y as i32 + dy) as usize;
                        let nx = (x as i32 + dx) as usize;
                        neighbors.push(data[ny * width + nx] as f64);
                    }
                }
                neighbors.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let median = neighbors[4];
                if (center - median).abs() > threshold {
                    result[idx] = median as u16;
                }
            }
        }
        result
    }

    #[test]
    fn hotpixel_network_matches_per_pixel_sort() {
        for (w, h, seed) in [(17usize, 11usize, 3u64), (32, 8, 99), (5, 5, 7)] {
            let data = lcg_u16(w * h, seed);
            for threshold in [0.0, 0.001, 0.1, 0.5] {
                assert_eq!(
                    apply_hotpixel_filter(&data, w, h, threshold),
                    hotpixel_reference(&data, w, h, threshold),
                    "w={w} h={h} threshold={threshold}"
                );
            }
        }
    }

    /// The retired per-pixel convolution, kept as the reference the
    /// axis-swapped accumulation must match bit for bit.
    fn blur_reference(data: &[u16], width: usize, height: usize, kernel_size: usize) -> Vec<u16> {
        let radius = kernel_size / 2;
        let mut kernel = vec![0.0; kernel_size * kernel_size];
        let sigma = radius as f64 / 2.0;
        let two_sigma_sq = 2.0 * sigma * sigma;
        let mut sum = 0.0;
        for y in 0..kernel_size {
            for x in 0..kernel_size {
                let dx = x as f64 - radius as f64;
                let dy = y as f64 - radius as f64;
                let value = (-((dx * dx + dy * dy) / two_sigma_sq)).exp();
                kernel[y * kernel_size + x] = value;
                sum += value;
            }
        }
        for k in kernel.iter_mut() {
            *k /= sum;
        }
        let mut result = vec![0u16; width * height];
        for y in radius..(height - radius) {
            for x in radius..(width - radius) {
                let mut sum = 0.0;
                for ky in 0..kernel_size {
                    for kx in 0..kernel_size {
                        let sy = y + ky - radius;
                        let sx = x + kx - radius;
                        sum += data[sy * width + sx] as f64 * kernel[ky * kernel_size + kx];
                    }
                }
                result[y * width + x] = sum as u16;
            }
        }
        result
    }

    #[test]
    fn axis_swapped_blur_is_bit_identical() {
        for (w, h, k, seed) in [
            (24usize, 13usize, 9usize, 5u64),
            (16, 16, 3, 11),
            (31, 9, 5, 42),
        ] {
            let data = lcg_u16(w * h, seed);
            assert_eq!(
                apply_gaussian_blur(&data, w, h, k),
                blur_reference(&data, w, h, k),
                "w={w} h={h} k={k}"
            );
        }
    }

    /// Synthetic star field: flat background with Gaussian stars at given
    /// positions, plus optional saturated stars (clipped at 65535).
    fn star_field(
        width: usize,
        height: usize,
        stars: &[(f64, f64, f64, f64)], // (x, y, amplitude, sigma)
    ) -> Vec<u16> {
        let mut data = vec![1000u16; width * height];
        for &(cx, cy, amplitude, sigma) in stars {
            let radius = (sigma * 5.0).ceil() as isize;
            for dy in -radius..=radius {
                for dx in -radius..=radius {
                    let x = cx as isize + dx;
                    let y = cy as isize + dy;
                    if x < 0 || y < 0 || x >= width as isize || y >= height as isize {
                        continue;
                    }
                    let d2 = (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2);
                    let value = amplitude * (-d2 / (2.0 * sigma * sigma)).exp();
                    let index = y as usize * width + x as usize;
                    data[index] = (data[index] as f64 + value).min(65535.0) as u16;
                }
            }
        }
        data
    }

    #[test]
    fn atrous_structure_removal_detects_synthetic_stars() {
        let stars = [
            (60.0, 60.0, 20000.0, 1.8),
            (180.0, 90.0, 30000.0, 2.0),
            (100.0, 200.0, 15000.0, 1.6),
        ];
        let data = star_field(256, 256, &stars);
        let params = HocusFocusParams {
            structure_removal: StructureRemovalMethod::Atrous,
            noise_reduction_radius: 0,
            ..Default::default()
        };
        let result = detect_stars_hocus_focus(&data, 256, 256, &params);
        assert_eq!(result.stars.len(), 3, "all three stars detected");
        for &(cx, cy, _, _) in &stars {
            assert!(
                result
                    .stars
                    .iter()
                    .any(|s| (s.position.0 - cx).abs() < 1.0 && (s.position.1 - cy).abs() < 1.0),
                "star near ({cx},{cy}) missing"
            );
        }
    }

    #[test]
    fn binned_detection_reports_native_coordinates_and_hfr() {
        let stars = [
            (100.0, 100.0, 25000.0, 3.5),
            (300.0, 150.0, 30000.0, 3.8),
            (200.0, 320.0, 20000.0, 3.6),
        ];
        let data = star_field(400, 400, &stars);
        let native = HocusFocusParams {
            noise_reduction_radius: 0,
            ..Default::default()
        };
        let binned = HocusFocusParams {
            detection_binning: 2,
            noise_reduction_radius: 0,
            ..Default::default()
        };
        let native_result = detect_stars_hocus_focus(&data, 400, 400, &native);
        let binned_result = detect_stars_hocus_focus(&data, 400, 400, &binned);
        assert_eq!(native_result.stars.len(), 3);
        assert_eq!(binned_result.stars.len(), 3, "binning must not lose stars");

        for star in &binned_result.stars {
            let nearest = native_result
                .stars
                .iter()
                .min_by(|a, b| {
                    let da = (a.position.0 - star.position.0).abs();
                    let db = (b.position.0 - star.position.0).abs();
                    da.total_cmp(&db)
                })
                .unwrap();
            // Positions come back in captured pixels, within a pixel of the
            // native measurement; HFR within 20%.
            assert!(
                (star.position.0 - nearest.position.0).abs() < 1.5
                    && (star.position.1 - nearest.position.1).abs() < 1.5,
                "binned position {:?} vs native {:?}",
                star.position,
                nearest.position
            );
            assert!(
                (star.hfr - nearest.hfr).abs() / nearest.hfr < 0.2,
                "binned HFR {} vs native {}",
                star.hfr,
                nearest.hfr
            );
        }
    }

    #[test]
    fn saturated_stars_stay_counted_but_out_of_the_average() {
        // Three sharp unsaturated stars and one hugely saturated one whose
        // clipped plateau inflates its HFR.
        let stars = [
            (60.0, 60.0, 20000.0, 1.6),
            (180.0, 60.0, 20000.0, 1.6),
            (60.0, 180.0, 20000.0, 1.6),
            (180.0, 180.0, 500000.0, 3.0),
        ];
        let data = star_field(256, 256, &stars);

        let reject = HocusFocusParams {
            noise_reduction_radius: 0,
            ..Default::default()
        };
        let keep = HocusFocusParams {
            keep_saturated_stars: true,
            noise_reduction_radius: 0,
            ..Default::default()
        };

        let rejected = detect_stars_hocus_focus(&data, 256, 256, &reject);
        assert_eq!(
            rejected.stars.len(),
            3,
            "saturated star rejected by default"
        );

        let kept = detect_stars_hocus_focus(&data, 256, 256, &keep);
        assert_eq!(kept.stars.len(), 4, "saturated star stays counted");
        let saturated: Vec<_> = kept.stars.iter().filter(|s| s.saturated).collect();
        assert_eq!(saturated.len(), 1);
        assert!(saturated[0].hfr > rejected.average_hfr * 1.5);
        // The average excludes the saturated star, so it matches the
        // reject-mode average of the same three clean stars.
        assert!(
            (kept.average_hfr - rejected.average_hfr).abs() < 1e-9,
            "average must exclude the saturated star: {} vs {}",
            kept.average_hfr,
            rejected.average_hfr
        );
    }

    #[test]
    fn telescope_class_follows_pixel_scale() {
        // Corpus rigs: C925 0.36"/px, Askar107PHQ ~1.0, Ultracat 1.5.
        assert_eq!(classify_pixel_scale(0.36), TelescopeClass::LongFocalLength);
        assert_eq!(classify_pixel_scale(1.03), TelescopeClass::Standard);
        assert_eq!(classify_pixel_scale(1.5), TelescopeClass::WideField);
        // Unusable input falls back to the calibrated defaults.
        assert_eq!(classify_pixel_scale(f64::NAN), TelescopeClass::Standard);
        assert_eq!(classify_pixel_scale(0.0), TelescopeClass::Standard);

        // Header arithmetic: 3.76µm at 518mm ≈ 1.497"/px (Ultracat).
        let scale = pixel_scale_arcsec(518.0, 3.76).unwrap();
        assert!((scale - 1.497).abs() < 0.01, "got {scale}");
        assert_eq!(pixel_scale_arcsec(0.0, 3.76), None);
    }

    #[test]
    fn presets_adjust_only_their_pixel_space_knobs() {
        let standard = HocusFocusParams::default();

        let wide = HocusFocusParams::for_telescope_class(TelescopeClass::WideField);
        assert_eq!(wide.structure_layers, 3);
        assert_eq!(wide.min_star_size, 4);
        assert_eq!(wide.noise_reduction_radius, standard.noise_reduction_radius);

        let long = HocusFocusParams::for_telescope_class(TelescopeClass::LongFocalLength);
        assert_eq!(long.structure_layers, 5);
        assert_eq!(long.min_star_size, 6);
        assert_eq!(long.noise_reduction_radius, 0);
        assert_eq!(long.sensitivity, standard.sensitivity);

        // Headers → preset: C925 (2.9µm, 1645mm → 0.36"/px).
        let (params, class) = HocusFocusParams::for_frame_headers(Some(1645.0), Some(2.9));
        assert_eq!(class, TelescopeClass::LongFocalLength);
        assert_eq!(params.noise_reduction_radius, 0);
        // Missing headers → standard defaults.
        let (params, class) = HocusFocusParams::for_frame_headers(None, Some(3.76));
        assert_eq!(class, TelescopeClass::Standard);
        assert_eq!(params.min_star_size, standard.min_star_size);
    }

    #[test]
    fn preset_names_go_both_ways() {
        for class in [
            TelescopeClass::WideField,
            TelescopeClass::Standard,
            TelescopeClass::LongFocalLength,
        ] {
            assert_eq!(TelescopeClass::from_name(class.as_str()), Some(class));
        }
        assert_eq!(TelescopeClass::from_name("wide"), None);
    }

    #[test]
    fn measurement_options_take_frame_optics_only_where_the_caller_gave_none() {
        // 3.76 µm at 2000 mm is 0.39"/px: long focal length.
        let from_frame = MeasurementOptions::default().with_frame_optics(Some(2000.0), Some(3.76));
        assert_eq!(from_frame.params().structure_layers, 5);
        assert_eq!(from_frame.params().psf_type, PSFType::Moffat4);

        // The caller's pixel size wins; 12 µm at 2000 mm is wide field.
        let caller_pixel = MeasurementOptions {
            pixel_size_um: Some(12.0),
            ..MeasurementOptions::default()
        }
        .with_frame_optics(Some(2000.0), Some(3.76));
        assert_eq!(caller_pixel.params().structure_layers, 3);

        // A preset is the whole classification; the knobs still land on it.
        let preset = MeasurementOptions {
            preset: Some(TelescopeClass::Standard),
            detection_binning: Some(0),
            sensitivity: Some(7.5),
            structure_removal: Some(StructureRemovalMethod::Atrous),
            ..MeasurementOptions::default()
        }
        .with_frame_optics(Some(2000.0), Some(3.76));
        assert_eq!(preset.focal_length_mm, None);
        let params = preset.params();
        assert_eq!(params.structure_layers, 4);
        assert_eq!(params.detection_binning, 1);
        assert_eq!(params.sensitivity, 7.5);
        assert_eq!(params.structure_removal, StructureRemovalMethod::Atrous);
    }

    /// A field of small stars in the regime the ladder exists for: after
    /// 2x software binning plus the 9x9 detection blur their peaks fall
    /// under the candidate threshold, while native-resolution detection
    /// with no blur measures every one.
    fn small_star_field() -> Vec<u16> {
        let mut stars = Vec::new();
        for row in 0..5 {
            for col in 0..5 {
                stars.push((
                    40.0 + col as f64 * 44.0,
                    40.0 + row as f64 * 44.0,
                    3000.0,
                    1.3,
                ));
            }
        }
        star_field(256, 256, &stars)
    }

    #[test]
    fn adaptive_ladder_recovers_small_stars_the_first_pass_misses() {
        let data = small_star_field();
        let strict = HocusFocusParams {
            detection_binning: 2,
            sensitivity: 30.0,
            ..Default::default()
        };

        let single = detect_stars_hocus_focus(&data, 256, 256, &strict);
        assert!(
            single.stars.len() < 25,
            "premise: the strict pass must miss stars, found {}",
            single.stars.len()
        );

        let adaptive = detect_stars_hocus_focus_adaptive(&data, 256, 256, &strict, 25);
        assert_eq!(
            adaptive.stars.len(),
            25,
            "the native-resolution rung measures the full field"
        );
        // The returned measurements come from one rung, not a mix: every
        // HFR is the native-scale value for a sigma-1.3 Gaussian.
        for star in &adaptive.stars {
            assert!(
                star.hfr > 0.8 && star.hfr < 2.5,
                "native-scale HFR expected, got {}",
                star.hfr
            );
        }
    }

    #[test]
    fn adaptive_returns_the_first_pass_when_it_meets_the_target() {
        let data = small_star_field();
        let native = HocusFocusParams {
            detection_binning: 1,
            noise_reduction_radius: 0,
            sensitivity: 10.0,
            ..Default::default()
        };
        let single = detect_stars_hocus_focus(&data, 256, 256, &native);
        let adaptive = detect_stars_hocus_focus_adaptive(&data, 256, 256, &native, 1);
        assert_eq!(adaptive.stars.len(), single.stars.len());
        assert_eq!(adaptive.average_hfr, single.average_hfr);
    }

    #[test]
    fn adaptive_ladder_skips_rungs_that_repeat_the_caller_settings() {
        // Caller already at the floor on every axis: no rungs at all.
        let floor = HocusFocusParams {
            detection_binning: 1,
            noise_reduction_radius: 0,
            sensitivity: 10.0,
            ..Default::default()
        };
        assert!(adaptive_ladder(&floor).is_empty());

        // Stricter sensitivity alone adds the relaxed rung, then the
        // native rung is skipped because geometry already matches it.
        let strict_only = HocusFocusParams {
            detection_binning: 1,
            noise_reduction_radius: 0,
            sensitivity: 30.0,
            ..Default::default()
        };
        let rungs = adaptive_ladder(&strict_only);
        assert_eq!(rungs.len(), 1);
        assert_eq!(rungs[0].sensitivity, 10.0);

        // Binned caller gets both rungs, and a caller sensitivity below
        // the floor is never raised.
        let binned_sensitive = HocusFocusParams {
            detection_binning: 2,
            sensitivity: 5.0,
            ..Default::default()
        };
        let rungs = adaptive_ladder(&binned_sensitive);
        assert_eq!(rungs.len(), 1, "sensitivity rung skipped below the floor");
        assert_eq!(rungs[0].detection_binning, 1);
        assert_eq!(rungs[0].noise_reduction_radius, 0);
        assert_eq!(rungs[0].sensitivity, 5.0);
    }

    #[test]
    fn binning_recommendation_follows_the_reference_rule() {
        // Below or inside the calibrated band: no factor helps.
        assert_eq!(recommend_detection_binning(f64::NAN), 1);
        assert_eq!(recommend_detection_binning(0.0), 1);
        assert_eq!(recommend_detection_binning(1.8), 1);
        assert_eq!(recommend_detection_binning(3.6), 1);
        // 4.5 rounds away from zero: 4.5/3 = 1.5 -> 2.
        assert_eq!(recommend_detection_binning(4.5), 2);
        assert_eq!(recommend_detection_binning(6.5), 2);
        assert_eq!(recommend_detection_binning(9.0), 3);
        // Clamped at 4 however soft the star.
        assert_eq!(recommend_detection_binning(30.0), 4);
    }

    #[test]
    fn bin_average_averages_blocks_and_drops_remainders() {
        // 5x3 image, factor 2: one 2x2 block per output pixel, remainders
        // (last column, last row) dropped.
        let data: Vec<u16> = (0..15).collect();
        let binned = bin_average(&data, 5, 2, 1, 2);
        // Block (0,0): 0,1,5,6 -> mean 3; block (1,0): 2,3,7,8 -> mean 5.
        assert_eq!(binned, vec![3, 5]);
    }

    #[test]
    fn median_selection_matches_full_sort() {
        let mut state = 12345u64;
        for len in [1usize, 2, 3, 100, 101, 10_000] {
            let data: Vec<f64> = (0..len)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((state >> 40) as f64) / 256.0
                })
                .collect();
            let mut sorted = data.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let expected = if len.is_multiple_of(2) {
                (sorted[len / 2 - 1] + sorted[len / 2]) / 2.0
            } else {
                sorted[len / 2]
            };
            assert_eq!(calculate_median(&data), expected, "len={len}");
        }
    }
}
