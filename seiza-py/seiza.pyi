"""Type stubs for the seiza extension module."""

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, NotRequired, Required, Sequence, TypedDict, Union

import numpy as np
import numpy.typing as npt

def installed_onnxruntime(directory: str | Path) -> dict[str, str] | None:
    """Verify a shared CPU-runtime install without downloading or loading it."""
    ...

def install_onnxruntime(
    directory: str | Path, *,
    progress: Callable[[dict[str, Any]], Any] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> dict[str, str]:
    """Install the pinned CPU runtime atomically; return version and library path."""
    ...

__version__: str
STACKING_OUTPUT_VERSION: str
"""The ``seiza-stacking`` crate version, not the Seiza release, whose stacking,
master building and registration output this build reproduces. Key cached stacks and masters on it rather than on
``__version__``: it moves only when that output changes."""
COMPOSE_OUTPUT_VERSION: str
"""The ``seiza-compose`` crate version, not the Seiza release, whose color
composition, color calibration, narrowband balance and star layer output this
build reproduces. Key cached color pictures on it as well as on
``STACKING_OUTPUT_VERSION``: it moves only when that output changes."""
STRETCH_OUTPUT_VERSION: str
"""The ``seiza-stretch`` crate version, not the Seiza release, whose stretch
output this build reproduces. Key cached stretched images on it; it moves only
when that output changes."""
DRIZZLE_MAX_SCALE: int
"""The largest drizzle ``scale`` the drizzle calls accept."""
DRIZZLE_MONOCHROME_DROP_SHRINK: float
"""The drop size a drizzle gives a monochrome frame without ``drop_shrink``."""
DRIZZLE_BAYER_DROP_SHRINK: float
"""The drop size a drizzle gives a Bayer frame without ``drop_shrink``."""
EXTERNAL_EXCHANGE_VERSION: int
"""The version of the map that puts an image on the 0 to 1 external tools work
on and takes their result back (``rc_astro_process_image``,
``rc_astro_split_stars``, ``pixinsight_ml_denoise_*``). Key cached results of
those calls on it besides the tools' versions and parameters."""

StarInput = Union["Star", tuple[float, float, float]]

def calibration_diagnostics(
    path: str | Path, *,
    bias: str | Path | None = None,
    dark: str | Path | None = None,
    flat: str | Path | None = None,
    dark_exposure_seconds: float | None = None,
) -> dict[str, Any]:
    """Sample raw_median, corrected_median and negative_fraction before flat
    correction. Also returns sample_count, dark_scale, units and indeterminate.
    Supply masters in the light's sample units. Incompatible masters raise ValueError.
    """
    ...
def measure_light_quality(
    path: str | Path, *, group: str | None = None, panel: str | None = None,
    filter: str | None = None, exposure_s: float | None = None,
    normalized_full_scale: float | None = None,
    background_calibration: Mapping[str, str | bool] | None = None,
) -> dict[str, Any]:
    """Measure one raw light. Keep the complete measurement for classification."""
    ...
def classify_light_quality(measurements: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one advisory assessment per light, in input order."""
    ...
def screen_lights(
    paths: Sequence[str | Path], *,
    groups: Sequence[str] | None = None,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[int, int], Any] | None = None,
) -> list[dict[str, Any]]:
    """Screen raw lights for foreground shadows, lost stars, cloud and streaks.

    One dict per path, in order: problem (why it could not be measured),
    shadow_contrast, finding and cleared. finding is
    None or a dict with a flag: "obstruction" (with shadow), "streak",
    "stars" (candidates, typical) or "haze" (transmission). Lights are
    compared within their folder and filter. To replace folders, supply one
    case-sensitive group name per path. Repeated paths must agree on the group.
    progress takes (completed, total). Cancelling raises ValueError.
    """
    ...
def analyze_project(
    inputs: Sequence[str | Path], *, samples: int = 262144,
    filter: str | None = None, max_frames: int | None = None,
    metrics_only: bool = False,
) -> dict[str, Any]:
    """Analyze mono/CFA/RGB FITS/XISF inputs; return schema-3 component diagnostics.

    Keys: schema_version, algorithm_version, options, frames, groups, timings, warnings.
    Each frame is one source/component record. sampling includes image_kind,
    component, source_width/height, spacing_pixels, offset_pixels, bayer_pattern,
    storage_bayer_pattern, bayer_offsets and row_order. CFA has R/G_red/G_blue/B;
    RGB has R/G/B. HFR/FWHM and registration RMS use original-image pixels.
    Groups separate filter, image_kind and component. Do not sum exposures
    across components; max_frames limits source paths, samples is per component.
    metrics_only skips registration, normalization and depth analysis.
    measurement_status and depth_status describe processing, not quality.
    Frames include median_star_snr (dimensionless stellar peak SNR). Groups
    include measured-frame metric medians; median_noise is native noise and
    median_normalized_noise is noise * gain in reference units.
    Individual file errors stay in frames; invalid requests raise ValueError.
    """
    ...

def stack_report_html(report: Mapping[str, Any]) -> str:
    """Render a portable completed-stack report with embedded JSON."""
    ...

def analysis_html(report: Mapping[str, Any]) -> str:
    """Render an analyze_project result as portable, self-contained HTML."""
    ...

class EngineError(RuntimeError):
    """Stretching, color composition, background fitting, or deconvolution failed."""

class TooFewStarsError(EngineError):
    """Too few isolated, unsaturated stars for a varying PSF field."""

class SolveError(RuntimeError):
    """The field could not be solved."""

class StackError(RuntimeError):
    """Calibration, registration, or stacking failed."""

class DrizzleMemoryBudgetError(StackError):
    """A drizzle evaluation would hold more than its memory_budget_bytes; args
    holds the message, the estimated peak and the budget, in bytes."""

class DrizzleUnsupportedError(StackError):
    """A kernel or mapping Seiza's drizzle evaluation does not take."""

class Star:
    x: float
    y: float
    flux: float
    peak: float
    area: int
    def __init__(
        self,
        x: float,
        y: float,
        flux: float,
        peak: float | None = None,
        area: int = 1,
    ) -> None: ...

class MeasuredStar:
    x: float
    y: float
    hfr: float
    fwhm: float
    brightness: float
    background: float
    snr: float
    flux: float
    pixel_count: int
    saturated: bool
    eccentricity: float | None
    # Ellipse major-axis orientation in radians over [0, pi).
    theta: float | None
    r_squared: float | None

class StarDetectionResult:
    stars: list[MeasuredStar]
    average_hfr: float
    average_fwhm: float
    noise_sigma: float
    background_mean: float
    width: int
    height: int

class TiltCell:
    row: int
    col: int
    star_count: int
    median_hfr: float | None
    median_eccentricity: float | None
    mean_theta: float | None
    theta_coherence: float

class TiltSummary:
    center_hfr: float | None
    corners: list[tuple[str, float | None]]
    mean_hfr: float | None
    tilt_percent: float | None
    curvature_percent: float | None
    worst_corner: str | None
    best_corner: str | None

class TriangleTiltCenter:
    star_count: int
    median_hfr: float | None

class TriangleTiltSector:
    # Stable 1-based adjustment-screw identifier.
    sector: int
    # Image-coordinate degrees: 0 points up, positive turns clockwise.
    axis_angle_degrees: float
    star_count: int
    median_hfr: float | None

class TriangleTiltSummary:
    angle_degrees: float
    inner_radius_pixels: float
    outer_radius_pixels: float
    minimum_stars_per_region: int
    ready: bool
    center: TriangleTiltCenter
    sectors: list[TriangleTiltSector]
    # Median HFR of every usable annular star, not the sector medians.
    overall_median_hfr: float | None
    tilt_percent: float | None
    best_sector: int | None
    worst_sector: int | None

class FrameSpread:
    # Over the frames that measured the value.
    median: float
    lower_quartile: float
    upper_quartile: float
    frame_count: int

class FrameTilt:
    star_count: int
    summary: TiltSummary
    triangle: TriangleTiltSummary | None

class MultiFrameTiltCell:
    row: int
    col: int
    # Stars in the cell over every frame.
    star_count: int
    # The cell's HFR over its frame's median HFR, across frames.
    relative_hfr: FrameSpread | None
    # relative_hfr.median * MultiFrameTilt.median_frame_hfr, in pixels.
    median_hfr: float | None
    median_eccentricity: float | None
    mean_theta: float | None
    theta_coherence: float
    # 0 when stars stretch toward the sensor's middle, 90 when around it.
    elongation_from_radial_degrees: float | None

class FocalPlaneFit:
    # constant + tilt_x*u + tilt_y*v + radial*(u**2 + v**2); (u, v) is a pixel's
    # offset from the sensor's middle over the middle-to-corner distance.
    constant: float
    tilt_x: float
    tilt_y: float
    radial: float
    # Across the whole diagonal; the angle it softens toward is 0 up, clockwise.
    tilt_percent: float
    tilt_angle_degrees: float
    # The bowl at a corner: an upper bound on a backfocus error.
    radial_percent: float
    tilt_r_squared: float
    radial_r_squared: float
    r_squared: float

class MultiFrameTriangleTilt:
    summary: TriangleTiltSummary
    ready_frame_count: int
    # Each sector's HFR over its frame's annulus median, over ready frames.
    sector_relative_hfr: list[FrameSpread | None]
    frame_tilt_percent: FrameSpread | None
    worst_sector_frame_count: int

class MultiFrameTilt:
    width: int
    height: int
    frames: list[FrameTilt]
    median_frame_hfr: float | None
    cells: list[MultiFrameTiltCell]
    summary: TiltSummary
    frame_tilt_percent: FrameSpread | None
    frame_curvature_percent: FrameSpread | None
    # Frames whose own worst corner is summary.worst_corner.
    worst_corner_frame_count: int
    triangle: MultiFrameTriangleTilt | None
    focal_plane: FocalPlaneFit | None

class StarCatalog:
    @staticmethod
    def open(
        path: str | Path | None = None,
        *,
        proper_motions: str | Path | None = None,
    ) -> StarCatalog: ...
    @staticmethod
    def from_stars(stars: Sequence[tuple[float, float, float]]) -> StarCatalog: ...
    def star_count(self) -> int: ...
    @property
    def has_proper_motions(self) -> bool: ...
    def cone_search(
        self, ra: float, dec: float, radius_deg: float, limit: int = 100
    ) -> list[tuple[float, float, float]]: ...

class BlindIndex:
    @staticmethod
    def open(path: str | Path | None = None) -> BlindIndex: ...
    def pattern_count(self) -> int: ...

class Wcs:
    @staticmethod
    def from_header(header: Mapping[str, Any]) -> Wcs | None: ...
    @staticmethod
    def from_center_scale_rotation(
        center: tuple[float, float],
        crpix: tuple[float, float],
        scale_arcsec_px: float,
        rotation_deg: float = 0.0,
        flipped: bool = False,
    ) -> Wcs: ...
    @property
    def crval(self) -> tuple[float, float]: ...
    @property
    def crpix(self) -> tuple[float, float]: ...
    @property
    def cd(self) -> tuple[tuple[float, float], tuple[float, float]]: ...
    @property
    def scale_arcsec_px(self) -> float: ...
    @property
    def rotation_deg(self) -> float:
        """Linear CD rotation in [-180, 180] degrees, matching the constructor."""
        ...
    @property
    def flipped(self) -> bool: ...
    @property
    def sip_order(self) -> int | None: ...
    def sip_coefficients(
        self,
    ) -> dict[str, dict[tuple[int, int], float]] | None: ...
    def pixel_to_world(self, x: float, y: float) -> tuple[float, float]: ...
    def world_to_pixel(self, ra: float, dec: float) -> tuple[float, float] | None: ...
    def pixel_to_world_array(
        self, x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    def world_to_pixel_array(
        self, ra: npt.NDArray[np.float64], dec: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    def footprint(self, width: int, height: int) -> list[tuple[float, float]]: ...
    def transformed(
        self,
        matrix: tuple[tuple[float, float], tuple[float, float]],
        translation_x: float = 0.0,
        translation_y: float = 0.0,
    ) -> Wcs: ...
    def fits_header_cards(self) -> dict[str, float | int | str]: ...

class Solution:
    @property
    def wcs(self) -> Wcs: ...
    @property
    def matched_stars(self) -> int: ...
    @property
    def rms_arcsec(self) -> float: ...
    @property
    def false_match_probability(self) -> float: ...
    @property
    def sip_rejected(self) -> str | None: ...
    @property
    def source(self) -> str | None: ...
    @property
    def center(self) -> tuple[float, float]: ...
    @property
    def ra(self) -> float: ...
    @property
    def dec(self) -> float: ...
    @property
    def scale_arcsec_px(self) -> float: ...
    @property
    def rotation_deg(self) -> float: ...
    @property
    def flipped(self) -> bool: ...
    def fits_header_cards(self) -> dict[str, float | int | str]: ...
    def fits_header_text(self) -> str: ...

class ObjectContour:
    closed: bool
    points: list[tuple[float, float]]

class ObjectOutline:
    geometry_id: str
    source_record_id: str
    role: str
    quality: str
    method: str
    evidence: str
    level: str | None
    contours: list[ObjectContour]

class FieldObject:
    stable_id: str | None
    name: str
    common_name: str
    kind: str
    source: str
    catalog_source: str | None
    x: float
    y: float
    semi_major_pixels: float
    semi_minor_pixels: float
    angle_deg: float | None
    prominence: float | None
    ra_deg: float
    dec_deg: float
    discovered: str | None
    near_capture: bool | None
    distance_au: float | None
    motion_arcsec_per_hour: float | None
    direction_position_angle_deg: float | None
    direction_image_angle_deg: float | None
    outlines: list[ObjectOutline]
    @property
    def layer(self) -> str: ...

class FieldObjects:
    objects: list[FieldObject]
    object_catalog_error: str | None
    transient_catalog_error: str | None
    minor_body_error: str | None

class TrackSample:
    time_unix: float
    ra_deg: float
    dec_deg: float
    pixel: tuple[float, float] | None
    elevation_deg: float
    range_km: float
    sunlight_fraction: float

class SatelliteTrack:
    norad_id: int | None
    cospar_id: str | None
    name: str
    label: str
    element_epoch_unix: float
    element_age_s: float
    source: str
    sample_interval_s: float
    samples: list[TrackSample]
    clipped_segments: list[tuple[tuple[float, float], tuple[float, float]]]
    max_elevation_deg: float
    max_sunlight_fraction: float
    max_apparent_rate_arcsec_per_s: float | None
    max_pixel_rate_px_per_s: float | None
    clipped_length_px: float

class TrackSearchResult:
    tracks: list[SatelliteTrack]
    elements_considered: int
    propagation_failures: int
    stale_elements: int

class SatelliteCatalog:
    @staticmethod
    def open(path: str | Path) -> SatelliteCatalog: ...
    @staticmethod
    def from_omm_json(text: str, source: str = "inline") -> SatelliteCatalog: ...
    @staticmethod
    def from_tle_text(text: str, source: str = "inline") -> SatelliteCatalog: ...
    @staticmethod
    def fetch_celestrak(cache_dir: str | Path | None = None) -> SatelliteCatalog: ...
    @staticmethod
    def resolve(
        time: float | str | datetime, cache_dir: str | Path | None = None
    ) -> SatelliteCatalog: ...
    def __len__(self) -> int: ...
    @property
    def source(self) -> str: ...
    @property
    def retrieved_at_unix(self) -> float | None: ...
    @property
    def provider(self) -> str | None: ...
    @property
    def cache_state(self) -> str | None: ...
    @property
    def cache_path(self) -> Path | None: ...
    @property
    def warning(self) -> str | None: ...
    def tracks_in_footprint(
        self,
        wcs: Wcs,
        width: int,
        height: int,
        *,
        start: float | str | datetime,
        duration_s: float | None = None,
        end: float | str | datetime | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        altitude_m: float = 0.0,
        observer_itrf: tuple[float, float, float] | None = None,
        sample_interval_s: float = 1.0,
        coarse_interval_s: float = 10.0,
        min_elevation_deg: float = 0.0,
        max_element_age_s: float | None = 604_800.0,
    ) -> TrackSearchResult: ...

class FrameSignature:
    camera: str | None
    telescope: str | None
    width: int | None
    height: int | None
    channels: int | None
    binning_x: int | None
    binning_y: int | None
    gain: int | None
    offset: int | None
    readout_mode: int | None
    bayer_pattern: str | None
    filter: str | None
    focal_length_mm: float | None
    rotation_deg: float | None
    exposure_seconds: float | None
    camera_temp_c: float | None
    captured_at_unix: int | None
    def __init__(
        self,
        camera: str | None = None,
        telescope: str | None = None,
        width: int | None = None,
        height: int | None = None,
        channels: int | None = None,
        binning_x: int | None = None,
        binning_y: int | None = None,
        gain: int | None = None,
        offset: int | None = None,
        readout_mode: int | None = None,
        bayer_pattern: str | None = None,
        filter: str | None = None,
        focal_length_mm: float | None = None,
        rotation_deg: float | None = None,
        exposure_seconds: float | None = None,
        camera_temp_c: float | None = None,
        captured_at_unix: int | None = None,
    ) -> None: ...

class MatchTolerances:
    allow_flat_gain_offset_mismatch: bool
    allow_flat_telescope_mismatch: bool
    exposure_seconds: float
    exposure_fraction: float
    dark_temperature_c: float
    master_temperature_c: float
    rotation_deg: float
    focal_length_mm: float
    flat_session_seconds: int
    light_rotation: float | str
    def __init__(
        self,
        exposure_seconds: float | None = None,
        exposure_fraction: float | None = None,
        dark_temperature_c: float | None = None,
        master_temperature_c: float | None = None,
        rotation_deg: float | None = None,
        focal_length_mm: float | None = None,
        flat_session_seconds: int | None = None,
        light_rotation: float | str | None = None,
        allow_flat_gain_offset_mismatch: bool = False,
        allow_flat_telescope_mismatch: bool = False,
    ) -> None: ...

class FrameCalibrationState:
    bias_subtracted: bool
    dark_subtracted: bool
    flat_normalized: bool

class FrameMetadata:
    role: str
    is_master: bool
    signature: FrameSignature
    calibration_state: FrameCalibrationState

class FrameProbe:
    path: Path
    format: str
    raw_image_type: str | None
    role: str
    is_master: bool
    signature: FrameSignature
    calibration_state: FrameCalibrationState

class CalibrationRecord:
    path: Path
    role: str
    signature: FrameSignature
    def __init__(
        self,
        path: str | Path,
        signature: FrameSignature,
        *,
        role: str = "unknown",
    ) -> None: ...

class DarkMeasurement:
    algorithm_version: int
    width: int
    height: int
    level: float
    mean_level: float | None
    sample_step: float | None
    sigma: float
    noise: float
    row_banding: float
    column_banding: float
    hot_pixels: int
    hot_threshold: float
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(text: str) -> DarkMeasurement: ...

class IlluminationProfile:
    columns: int
    rows: int
    response: npt.NDArray[np.float32]

class FlatFeature:
    x: float
    y: float
    left: int
    top: int
    right: int
    bottom: int
    pixels: int
    depth: float
    shape: str
    radius: float
    hole: float | None
    distance_mm: float | None
    seen_in: tuple[int, int] | None

class FlatMeasurement:
    algorithm_version: int
    width: int
    height: int
    full_scale: float
    level: float
    channel_levels: list[float]
    clipped_fraction: float
    noise: float
    detection_depth: float
    illumination: IlluminationProfile
    feature_count: int
    features: list[FlatFeature]
    vignetting: list[dict[str, str | float]]
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(text: str) -> FlatMeasurement: ...

class Finding:
    code: str
    grade: str
    value: float
    limit: float
    reference: float | None

class FrameVerdict:
    grade: str
    findings: list[Finding]

class FlatSetReport:
    frames: list[FrameVerdict]
    master: FrameVerdict
    steady_features: int
    changing_features: int
    carried_features: int

class ResidualFlatDiagnostics:
    algorithm_version: int
    sample_count: int
    corrected_samples: int
    total_samples: int
    largest_connected_pixels: int
    minimum_response: float
    maximum_applied_gain: float

class IntegratedFrame:
    path: Path
    finite_samples: int
    integrated_samples: int

class CalibrationPlan:
    kind: str
    minimum: int
    ready: bool
    matched_paths: list[Path]
    selected_paths: list[Path]
    excluded: list[tuple[Path, str]]

class DefectMap:
    width: int
    height: int
    frames: int
    pixels: list[int]
    excess: list[float]
    exposure_seconds: float | None
    def __init__(self, width: int, height: int, pixels: Sequence[int]) -> None: ...
    def __len__(self) -> int: ...

class GpuOptions:
    enabled: bool
    defects: bool
    debayer: bool
    detection: bool
    resampling: bool
    accumulator: bool
    integration: bool
    concurrency: int
    memory_bytes: int | None
    trace: bool
    def __init__(
        self,
        *,
        enabled: bool = True,
        defects: bool = True,
        debayer: bool = True,
        detection: bool = True,
        resampling: bool = True,
        accumulator: bool = True,
        integration: bool = True,
        concurrency: int = 3,
        memory_bytes: int | None = None,
        trace: bool = False,
    ) -> None: ...

class StackOptions:
    track_clipping: bool
    match_mosaic_backgrounds: bool
    correct_mosaic_gradient: bool
    normalization: str
    local_tile_size: int | None
    demosaic: str
    interpolation: str
    registration_model: str
    weighting: str
    rejection: str
    maximum_drift_pixels: float
    maximum_drift_fraction: float
    defects: DefectMap | None
    match_tolerances: MatchTolerances
    bin_factor: int
    gpu: GpuOptions
    def __init__(
        self,
        *,
        normalization: str = "global",
        local_tile_size: int = 256,
        rejection: str = "delta-sigma",
        sigma_low: float = 3.0,
        sigma_high: float = 3.0,
        rejection_warmup: int = 5,
        rejection_minimum_sigma: float = 1.0e-6,
        detection_sigma: float = 4.0,
        maximum_stars: int = 200,
        triangle_stars: int = 24,
        descriptor_tolerance: float = 0.015,
        scale_tolerance: float = 0.08,
        match_tolerance_pixels: float = 2.5,
        maximum_drift_pixels: float = 256.0,
        maximum_drift_fraction: float = 0.15,
        minimum_matches: int = 6,
        maximum_candidates: int = 384,
        maximum_registration_rms: float = 2.0,
        maximum_scale_deviation: float = 0.04,
        maximum_rotation_degrees: float = 10.0,
        minimum_overlap: float | None = None,
        minimum_normalization_gain: float = 0.25,
        maximum_normalization_gain: float = 4.0,
        minimum_integrated_fraction: float = 0.50,
        demosaic: str = "vng",
        match_tolerances: MatchTolerances | None = None,
        registration_model: str = "quadratic",
        weighting: str = "equal",
        defects: DefectMap | None = None,
        bin_factor: int = 1,
        gpu: GpuOptions | None = None,
        interpolation: str = "bilinear",
        track_clipping: bool = True,
        match_mosaic_backgrounds: bool = False,
        correct_mosaic_gradient: bool = False,
        comet: CometTrack | None = None,
    ) -> None: ...
    @property
    def comet(self) -> CometTrack | None: ...

class FrameDisposition:
    source: Path | None
    accepted: bool
    reason: str | None
    matched_stars: int | None
    registration_rms_pixels: float | None
    registration_drift_pixels: float | None
    scale: float | None
    rotation_degrees: float | None
    translation_x: float | None
    translation_y: float | None
    normalization_mean_gain: float | None
    normalization_mean_offset: float | None
    overlap_fraction: float | None
    integrated_fraction: float | None
    accepted_samples: int | None
    rejected_samples: int | None
    noise: list[float] | None
    weight: list[float] | None
    comet_shift: tuple[float, float] | None
    comet_nucleus_offset: tuple[float, float] | None
    @property
    def mapping(self) -> dict[str, Any] | None: ...
    def resample(
        self,
        image: npt.NDArray[np.float32],
        *,
        interpolation: Literal["bilinear", "lanczos3"] = "lanczos3",
    ) -> npt.NDArray[np.float32]: ...
    def __bool__(self) -> bool: ...

class StackResult:
    output: Path
    accepted_frames: int
    rejected_frames: int
    width: int
    height: int
    channels: int
    reference_light: Path
    frames: list[FrameDisposition]
    # Which lights select=True kept, or None without it.
    selection: FrameSelection | None

class ReferenceScore:
    stars: int
    median_star_area: float
    background: float
    background_variation: float
    score: float
    # Median flux over peak of the scored stars, in half-resolution pixels.
    psf_area: float
    # Of the scored stars' mean shape: the stretch they share.
    eccentricity: float | None

class FrameSelectionVerdict:
    kept: bool
    psf_area: float | None
    # Against FrameSelection.reference, for a kept light.
    weight_factor: float | None
    # "unscored", "low-signal", "few-stars", "elongated" or "soft".
    reason: str | None
    value: float | None
    limit: float | None

class FrameSelection:
    reference: int | None
    frames: list[FrameSelectionVerdict]
    median_score: float
    median_stars: float
    median_psf_area: float
    median_eccentricity: float | None
    score_limit: float
    stars_limit: float
    psf_area_limit: float
    eccentricity_limit: float | None
    expected_snr_gain: float

class ReferenceChoice:
    reference_index: int
    reference_path: Path
    ranking: list[int]
    scores: list[ReferenceScore | None]

class ChannelReferenceSelection:
    index: int
    path: Path
    skipped: list[tuple[int, Path, str]]

class SnrSample:
    """One reading of a stack's depth, in the stack's own units."""
    @property
    def frames(self) -> int: ...
    @property
    def noise(self) -> float: ...
    @property
    def background(self) -> float: ...
    @property
    def signal(self) -> float: ...
    @property
    def channel_noise(self) -> list[float]: ...
    @property
    def bin_factor(self) -> int: ...
    @property
    def snr(self) -> float: ...

class ChannelMatch:
    """One channel's fit by ``match_linear``: ``reference = gain * image + offset``."""
    @property
    def gain(self) -> float: ...
    @property
    def offset(self) -> float: ...
    @property
    def gain_error(self) -> float: ...
    @property
    def blocks(self) -> int: ...
    @property
    def rejected(self) -> int: ...

class StackSnapshot:
    def report(self, context: Mapping[str, Any] | None = None) -> dict[str, Any]: ...
    width: int
    height: int
    channels: int
    accepted_frames: int
    rejected_frames: int
    total_exposure_seconds: float | None
    filter: str | None
    image: npt.NDArray[np.float32]
    variance: npt.NDArray[np.float32]
    coverage: npt.NDArray[np.uint32]
    weight_sum: npt.NDArray[np.float32] | None
    rejected_samples: npt.NDArray[np.uint32]
    def crop(self, x: int, y: int, width: int, height: int) -> StackSnapshot: ...
    def write_fits(self, path: str | Path) -> None: ...

class DrizzleResult:
    def report(self, context: Mapping[str, Any] | None = None) -> dict[str, Any]: ...
    width: int
    height: int
    channels: int
    scale: int
    accepted_frames: int
    rejected_frames: int
    total_exposure_seconds: float | None
    filter: str | None
    image: npt.NDArray[np.float32]
    weight: npt.NDArray[np.float32]
    def write_fits(self, path: str | Path) -> None: ...

class DrizzleBayerLayout(TypedDict, total=False):
    """A Bayer source's colour filter array, as its file gives it."""
    pattern: Required[str]
    x_offset: int
    y_offset: int

class DrizzleSourceFrame(TypedDict, total=False):
    """One frame of a drizzle, without its pixels."""
    mapping: Required[Mapping[str, Any]]
    width: Required[int]
    height: Required[int]
    layout: DrizzleBayerLayout | None

class DrizzleRegion(TypedDict):
    x: int
    y: int
    width: int
    height: int

class DrizzleOptionsRecord(TypedDict):
    scale: int
    drop_shrink: float | None

class DrizzleCandidateRecord(TypedDict):
    options: DrizzleOptionsRecord
    monochrome_drop_shrink: float | None
    bayer_drop_shrink: float | None

class DrizzleEvaluationReport(TypedDict):
    registered_loads: int
    source_loads: int
    integration_bands: int | None
    integration_seconds: float
    registered_load_seconds: float
    source_load_seconds: float
    drizzle_seconds: float
    map_seconds: float

class DrizzleEvaluationMemory(TypedDict):
    baseline_bytes: int
    fate_bytes: int
    integration_bytes: int
    source_bytes: int
    map_bytes: int
    accumulator_bytes: int
    peak_bytes: int
    retained_bytes: int
    scratch_disk_bytes: int
    whole_frame_fallback: bool

class DrizzleFrameMeasure(TypedDict):
    frames: int
    minimum: float
    median: float
    maximum: float

class DrizzleChannelPhases(TypedDict):
    period_pixels: int
    bins_per_pixel: int
    histogram: list[float]
    total_weight: float
    contributing_frames: int
    distinct_phases: list[int]
    distinct_phases_minimum: int

class DrizzleChannelCoverage(TypedDict):
    pixels: int
    zero_weight_fraction: float
    zero_weight_fraction_error: float
    interior_hole_fraction: float
    interior_hole_fraction_error: float
    boundary_hole_fraction: float
    boundary_hole_fraction_error: float
    weight_median: float | None
    weight_lower_decile: float | None

class DrizzleCandidateCoverage(TypedDict):
    options: DrizzleOptionsRecord
    monochrome_drop_shrink: float | None
    bayer_drop_shrink: float | None
    total_tiles: int
    evaluated_tiles: int
    fwhm_output_pixels: float | None
    registration_rms_output_pixels: float | None
    channels: list[DrizzleChannelCoverage]

class DrizzleRegionGeometry(TypedDict):
    region: DrizzleRegion
    reaching_frames: int
    phases: list[DrizzleChannelPhases]
    fwhm_pixels: DrizzleFrameMeasure | None
    registration_rms_pixels: DrizzleFrameMeasure | None
    coverage: list[DrizzleCandidateCoverage]

class DrizzleGeometry(TypedDict):
    reference_width: int
    reference_height: int
    channels: int
    regions: list[DrizzleRegionGeometry]

class DrizzleEvaluation:
    """Several drizzle settings over several regions, from one integration."""
    baseline: StackSnapshot
    frames: list[IntegratedFrame]
    regions: list[DrizzleRegion]
    candidates: list[DrizzleCandidateRecord]
    report: DrizzleEvaluationReport
    memory: DrizzleEvaluationMemory
    def result(self, candidate: int, region: int = 0) -> DrizzleResult: ...

class LiveStackState:
    configuration_fingerprint: str
    width: int
    height: int
    channels: int
    accepted_frames: int
    rejected_frames: int
    input_mode: str
    input_paths: list[Path]
    reference_frame: FrameMetadata
    reference_integrated: bool
    reference_image_path: Path | None
    reintegration_unavailable: str | None

class CanvasChannel:
    def __init__(
        self, paths: Sequence[str | Path], *, bias: str | Path | None = None,
        dark: str | Path | None = None, flat: str | Path | None = None,
        dark_exposure_seconds: float | None = None,
    ) -> None: ...
    @property
    def paths(self) -> list[Path]: ...
    @property
    def bias(self) -> Path | None: ...
    @property
    def dark(self) -> Path | None: ...
    @property
    def flat(self) -> Path | None: ...
    @property
    def dark_exposure_seconds(self) -> float | None: ...

class LiveStacker:
    def report_context(self) -> dict[str, Any]: ...
    def __init__(
        self,
        reference: str | Path,
        *,
        options: StackOptions | None = None,
        bias: str | Path | None = None,
        dark: str | Path | None = None,
        flat: str | Path | None = None,
        dark_exposure_seconds: float | None = None,
    ) -> None: ...
    @staticmethod
    def from_array(
        reference: npt.NDArray[np.float32],
        *,
        options: StackOptions | None = None,
    ) -> LiveStacker: ...
    @staticmethod
    def open_prepared_fits(
        path: str | Path,
        *,
        options: StackOptions | None = None,
    ) -> LiveStacker: ...
    @staticmethod
    def open_fits_with_reference_image(
        reference_image: str | Path,
        channel_reference: str | Path,
        *,
        options: StackOptions | None = None,
        bias: str | Path | None = None,
        dark: str | Path | None = None,
        flat: str | Path | None = None,
        dark_exposure_seconds: float | None = None,
    ) -> LiveStacker: ...
    @staticmethod
    def open_fits_with_reference_image_candidates(
        reference_image: str | Path,
        channel_references: Sequence[str | Path],
        *,
        options: StackOptions | None = None,
        bias: str | Path | None = None,
        dark: str | Path | None = None,
        flat: str | Path | None = None,
        dark_exposure_seconds: float | None = None,
    ) -> tuple[LiveStacker, ChannelReferenceSelection]: ...
    @staticmethod
    def open_fits_expanding(
        paths: Sequence[str | Path],
        *,
        options: StackOptions | None = None,
        bias: str | Path | None = None,
        dark: str | Path | None = None,
        flat: str | Path | None = None,
        dark_exposure_seconds: float | None = None,
        max_canvas_megasamples: int = 256,
        cancel: Callable[[], bool] | None = None,
    ) -> LiveStacker: ...
    @staticmethod
    def open_fits_joint_canvas(
        channels: Sequence[CanvasChannel], channel: int = 0, *,
        options: StackOptions | None = None, max_canvas_megasamples: int = 256,
        cancel: Callable[[], bool] | None = None,
    ) -> LiveStacker: ...
    def open_fits_on_canvas(
        self,
        paths: Sequence[str | Path],
        *,
        options: StackOptions | None = None,
        bias: str | Path | None = None,
        dark: str | Path | None = None,
        flat: str | Path | None = None,
        dark_exposure_seconds: float | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> LiveStacker: ...
    @staticmethod
    def open_fits_sessions(
        paths: Sequence[str | Path], sessions: Sequence[FileCalibrationSession],
        assignments: Sequence[int], *, options: StackOptions | None = None,
    ) -> LiveStacker: ...
    @staticmethod
    def open_fits_expanding_sessions(
        paths: Sequence[str | Path],
        sessions: Sequence[FileCalibrationSession],
        assignments: Sequence[int],
        *,
        options: StackOptions | None = None,
        max_canvas_megasamples: int = 256,
        cancel: Callable[[], bool] | None = None,
    ) -> LiveStacker: ...
    @staticmethod
    def open_fits_sessions_with_reference_image(
        reference_image: str | Path,
        paths: Sequence[str | Path],
        sessions: Sequence[FileCalibrationSession],
        assignments: Sequence[int],
        channel_reference: int,
        *,
        options: StackOptions | None = None,
    ) -> LiveStacker: ...
    @staticmethod
    def open_context(path: str | Path, *, gpu: GpuOptions | None = None) -> LiveStacker: ...
    @property
    def accepted_frames(self) -> int: ...
    @property
    def rejected_frames(self) -> int: ...
    @property
    def bin_factor(self) -> int: ...
    @property
    def reference_integrated(self) -> bool: ...
    @property
    def reference_noise(self) -> list[float]: ...
    @property
    def reference_mapping(self) -> dict[str, Any]:
        """Processing provenance; superpixel maps include RGB channel_sites offsets."""
        ...
    def compatible_calibration(
        self,
        light: FrameSignature,
        tolerances: MatchTolerances | None = None,
    ) -> tuple[list[str], list[str]]: ...
    def validate_calibration(
        self,
        light: FrameSignature,
        tolerances: MatchTolerances | None = None,
    ) -> None: ...
    def match_tolerances(self) -> MatchTolerances: ...
    def set_frame_weight_factors(self, factors: Sequence[tuple[str | Path, float]]) -> None: ...
    def set_match_tolerances(self, tolerances: MatchTolerances | None = None) -> None: ...
    def set_calibration_fits(
        self,
        *,
        bias: str | Path | None = None,
        dark: str | Path | None = None,
        flat: str | Path | None = None,
        dark_exposure_seconds: float | None = None,
    ) -> None: ...
    def state(self) -> LiveStackState: ...
    def push_fits(self, path: str | Path) -> FrameDisposition: ...
    def push_fits_pipelined(
        self,
        paths: Sequence[str | Path],
        workers: int | None = None,
        max_in_flight_bytes: int | None = None,
        normalized_full_scale: float | None = None,
    ) -> tuple[list[FrameDisposition], PipelineReport]: ...
    def push(self, image: npt.NDArray[np.float32]) -> FrameDisposition: ...
    def add_session_lights(self, paths: Sequence[str | Path], session: int) -> None: ...
    def save_context(self, path: str | Path) -> None: ...
    @property
    def expanded_lens(self) -> dict[str, float | list[dict[str, float | int] | None] | None] | None: ...
    @property
    def expansion_planning_notes(self) -> list[str]: ...
    @property
    def pipeline_memory(self) -> dict[str, int]: ...
    def measure_depth(self) -> SnrSample | None: ...
    def snapshot(self) -> StackSnapshot: ...
    def clipped_fraction(self) -> npt.NDArray[np.float32] | None: ...
    def write_fits(self, path: str | Path) -> None: ...
    def retain_frames_for_reintegration(
        self,
        *,
        scratch_directory: str | Path | None = None,
    ) -> None: ...
    def reintegrate(
        self,
        *,
        sigma_low: float = 3.0,
        sigma_high: float = 3.0,
        scratch_directory: str | Path | None = None,
        frames: Sequence[str | Path] | None = None,
    ) -> StackSnapshot: ...
    def reintegrate_drizzled(
        self,
        *,
        scale: int = 1,
        drop_shrink: float | None = None,
        sigma_low: float = 3.0,
        sigma_high: float = 3.0,
        scratch_directory: str | Path | None = None,
    ) -> tuple[StackSnapshot, DrizzleResult]: ...
    def reintegrate_full_resolution(
        self,
        *,
        refine: bool = True,
        sigma_low: float = 3.0,
        sigma_high: float = 3.0,
        scratch_directory: str | Path | None = None,
    ) -> tuple[StackSnapshot, int, float | None]: ...
    def finish_reintegration(
        self, *, sigma_low: float = 3.0, sigma_high: float = 3.0,
        scratch_directory: str | Path | None = None,
    ) -> StackSnapshot: ...
    def finish(self, output: str | Path | None = None) -> StackSnapshot: ...

class PipelineReport:
    integrated: int
    rejected: int
    failed: int

class MasterResult:
    output: Path
    kind: str
    width: int
    height: int
    channels: int
    input_frames: int
    accepted_samples: int
    rejected_samples: int
    fallback_pixels: int
    defect_pixels_replaced: int
    experimental_flat_samples_replaced: int
    bias_subtracted: bool
    dark_subtracted: bool
    normalized: bool
    exposure_seconds: float | None
    input_statistics: list[tuple[int, int]]
    masked_samples: int
    input_masked_samples: list[int]
    rejection_method: str
    flat_star_masking: dict[str, Any] | None
    skipped_inputs: list[tuple[Path, str]]
    input_paths: list[Path]

class FlatStarMasking:
    detection_sigma: float
    halo_radius_factor: float
    minimum_radius_pixels: float
    saturation_level: float | None
    minimum_clean_samples: int
    def __init__(
        self,
        *,
        detection_sigma: float | None = None,
        halo_radius_factor: float | None = None,
        minimum_radius_pixels: float | None = None,
        saturation_level: float | None = None,
        minimum_clean_samples: int | None = None,
    ) -> None: ...

class BackgroundModel:
    width: int
    height: int
    channels: int
    reference: list[float]
    model_kind: str
    diagnostics: dict[str, object]
    def samples(
        self,
    ) -> list[tuple[int, int, list[float], float, float, str]]: ...
    def render(self) -> npt.NDArray[np.float32]: ...
    def correct(
        self,
        image: npt.NDArray[np.float32],
        *,
        mode: str = "subtract",
        strength: float = 1.0,
    ) -> npt.NDArray[np.float32]: ...
    def correct_region(
        self,
        image: npt.NDArray[np.float32],
        x: int,
        y: int,
        *,
        mode: str = "subtract",
        strength: float = 1.0,
    ) -> npt.NDArray[np.float32]: ...

class PsfShape:
    """A PSF's shape at one point, from an elliptical Moffat with free beta.

    Widths are pixels; ``angle`` is the major axis in radians over [0, pi)
    from +x towards +y; ``e1``/``e2`` are chi*cos(2 angle) and
    chi*sin(2 angle), chi = (a^2 - b^2)/(a^2 + b^2)."""

    fwhm: float
    fwhm_major: float
    fwhm_minor: float
    e1: float
    e2: float
    angle: float
    beta: float
    @property
    def ellipticity(self) -> float: ...

class PsfStar:
    x: float
    y: float
    flux: float
    snr: float
    fwhm: float
    # "core" for an unsaturated star, "wing" for a saturated one.
    role: str

class PsfChannelFit:
    reduced_chi_squared: float
    relative_residual: float
    # Degree of the coefficients' polynomials: 0 for a global PSF, else 1-3.
    degree: int
    wing_stars: int
    wing_overlap: tuple[float, float] | None

class PsfField:
    """An empirical PSF that varies across an image, measured from its stars."""

    width: int
    height: int
    channels: int
    stamp_size: int
    component_count: int
    star_count: int
    is_global: bool
    warnings: list[str]
    stars: list[PsfStar]
    channel_fits: list[PsfChannelFit]
    @staticmethod
    def measure(
        image: npt.NDArray[np.float32],
        *,
        catalogue: Sequence[tuple[float, float, float]] | None = None,
        stamp_size: int | None = None,
        components: int = 3,
        minimum_stars: int = 30,
        maximum_stars: int = 400,
        minimum_snr: float = 30.0,
        detection_sigma: float = 5.0,
        saturation: float | None = None,
        isolation_magnitudes: float = 5.0,
        sparse: Literal["refuse", "global"] = "refuse",
        degree: int | None = None,
    ) -> PsfField:
        """Measure a linear (H, W) or (H, W, 3) float32 image's PSF field.

        Raises TooFewStarsError when fewer than ``minimum_stars`` stars are
        usable, unless ``sparse="global"`` accepts one PSF for the image."""
        ...
    def stamp_at(self, x: float, y: float) -> npt.NDArray[np.float32]:
        """The local PSF, (size, size) or (size, size, 3), each channel summing to one."""
        ...
    def shape_at(self, x: float, y: float, channel: int = 0) -> PsfShape | None: ...

class FittedStar:
    x: float
    y: float
    magnitude: float
    # Per channel; NaN where no sample constrained it.
    flux: list[float]
    flux_error: list[float]
    background: list[float]
    reduced_chi_squared: float
    saturated: bool

class StarFit:
    """Catalogue stars fitted with a PSF field, ready to remove and render."""

    width: int
    height: int
    channels: int
    stars: list[FittedStar]
    @staticmethod
    def fit(
        image: npt.NDArray[np.float32],
        field: PsfField,
        stars: Sequence[tuple[float, float, float]],
        *,
        noise: npt.NDArray[np.float32] | None = None,
        fit_radius: float | None = None,
        saturation: float | None = None,
        positions: Literal["fixed", "refined"] = "fixed",
        max_shift: float = 1.0,
    ) -> StarFit:
        """Fit each (x, y, magnitude) star's flux with the field's local PSF."""
        ...
    def model(self) -> npt.NDArray[np.float32]: ...
    def subtract(self, image: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]: ...
    def render(self, target_fwhm: float) -> npt.NDArray[np.float32]: ...
    def sharpen(
        self, image: npt.NDArray[np.float32], target_fwhm: float
    ) -> npt.NDArray[np.float32]:
        """The classical star sharpener: remove the stars, render them at the target."""
        ...

def detect(
    image: npt.NDArray[np.float32] | npt.NDArray[np.uint8],
    *,
    sigma: float = 4.0,
    max_stars: int = 500,
    tile_size: int = 64,
    min_area: int = 3,
    max_area: int = 20_000,
    max_elongation: float = 2.5,
    ignore_border: int = 0,
) -> list[Star]: ...
def refine_centroids(
    stars: Sequence[StarInput],
    image: npt.NDArray[np.float32] | npt.NDArray[np.uint16],
    *,
    binning: int = 1,
) -> list[Star]: ...
def detect_measured_stars(
    image: npt.NDArray[np.uint16],
    *,
    preset: str | None = None,
    focal_length_mm: float | None = None,
    pixel_size_um: float | None = None,
    psf_type: str = "moffat4",
    structure_removal: str | None = None,
    detection_binning: int | None = None,
    keep_saturated: bool | None = None,
    noise_reduction_radius: int | None = None,
    sensitivity: float | None = None,
    target_star_count: int | None = None,
) -> StarDetectionResult: ...
def detect_measured_stars_file(
    path: str | Path,
    *,
    preset: str | None = None,
    focal_length_mm: float | None = None,
    pixel_size_um: float | None = None,
    psf_type: str = "moffat4",
    structure_removal: str | None = None,
    detection_binning: int | None = None,
    keep_saturated: bool | None = None,
    noise_reduction_radius: int | None = None,
    sensitivity: float | None = None,
    target_star_count: int | None = None,
) -> StarDetectionResult: ...
def pixel_scale_arcsec(focal_length_mm: float, pixel_size_um: float) -> float | None: ...
def classify_pixel_scale(scale_arcsec_px: float) -> str: ...
def recommend_detection_binning(measured_hfr_px: float) -> int: ...
def tilt_analysis(
    result: StarDetectionResult,
) -> tuple[list[TiltCell], TiltSummary]: ...
def triangle_tilt_analysis(
    result: StarDetectionResult,
    *,
    angle_degrees: float = 0.0,
) -> TriangleTiltSummary: ...
def multi_frame_tilt_analysis(
    results: Sequence[StarDetectionResult],
    *,
    triangle_angle_degrees: float | None = None,
) -> MultiFrameTilt: ...

class RcAstroParameter:
    name: str
    flag: str | None
    label: str
    description: str
    type: str
    default: float | bool | int
    min: float | None
    max: float | None

class RcAstroSchema:
    contract_version: int
    cli_version: str
    key: str
    name: str
    ml_version: int | None
    licensed: bool
    license_message: str | None
    parameters: list[RcAstroParameter]

class RcAstroRun:
    primary: Path
    sidecars: list[Path]
    device: str | None
    warnings: list[str]
    cli_version: str
    ml_version: int | None

def rc_astro_locate() -> str | None: ...
def rc_astro_tool_schema(
    tool: str,
    *,
    executable: str | Path | None = None,
) -> RcAstroSchema: ...
def rc_astro_process_file(
    tool: str,
    input: str | Path,
    output: str | Path,
    *,
    parameters: dict[str, float | bool | int] | None = None,
    device: str | None = None,
    executable: str | Path | None = None,
    host: str | None = None,
    progress: Callable[[float], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> RcAstroRun: ...
class RcAstroProcessed:
    """An image a tool processed in memory, in the input's units and shape."""
    image: npt.NDArray[np.float32]
    stars: npt.NDArray[np.float32] | None
    device: str | None
    warnings: list[str]
    cli_version: str
    ml_version: int | None

def rc_astro_process_image(
    tool: str,
    image: npt.NDArray[np.float32],
    *,
    parameters: dict[str, float | bool | int] | None = None,
    device: str | None = None,
    executable: str | Path | None = None,
    host: str | None = None,
    progress: Callable[[float], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> RcAstroProcessed: ...
def rc_astro_split_stars(
    image: npt.NDArray[np.float32],
    *,
    executable: str | Path | None = None,
    host: str | None = None,
    progress: Callable[[float], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]: ...
def rc_astro_process_files(
    tool: str,
    inputs: Sequence[str | Path],
    output_directory: str | Path,
    *,
    parameters: dict[str, float | bool | int] | None = None,
    device: str | None = None,
    executable: str | Path | None = None,
    host: str | None = None,
    progress: Callable[[float], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> list[RcAstroRun]: ...
def rc_astro_process_images(
    tool: str,
    images: Sequence[npt.NDArray[np.float32]],
    *,
    parameters: dict[str, float | bool | int] | None = None,
    device: str | None = None,
    executable: str | Path | None = None,
    host: str | None = None,
    progress: Callable[[float], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> list[RcAstroProcessed]: ...
def rc_astro_split_stars_batch(
    images: Sequence[npt.NDArray[np.float32]],
    *,
    executable: str | Path | None = None,
    host: str | None = None,
    progress: Callable[[float], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> list[tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]]: ...

class MlDenoiseLocalSupport:
    """MLDenoise's brightness mask, which protects bright structures."""
    clip_low: float
    background: float
    smoothness: int
    def __init__(
        self, *, clip_low: float = 0.0, background: float = 0.25, smoothness: int = 2
    ) -> None: ...

class MlDenoiseModel:
    """What an MLDenoise model file (.xmlm) declares in its header."""
    process: str
    format_version: str
    created: str | None
    mono: bool
    rgb: bool
    weights_sha256: str | None
    header_sha256: str

class MlDenoiseRun:
    """A file PixInsight's MLDenoise processed."""
    output: Path
    pixinsight_version: str
    model: MlDenoiseModel
    seconds: float

class MlDenoised:
    """An image PixInsight's MLDenoise processed in memory, in the input's units and shape."""
    image: npt.NDArray[np.float32]
    pixinsight_version: str
    model: MlDenoiseModel
    seconds: float

def pixinsight_locate() -> str | None: ...
def pixinsight_ml_denoise_model(path: str | Path) -> MlDenoiseModel: ...
def pixinsight_ml_denoise_file(
    input: str | Path,
    output: str | Path,
    model: str | Path,
    *,
    amount: float = 0.9,
    overlap_percent: int = 25,
    precision: Literal["fast", "high"] = "fast",
    local_support: MlDenoiseLocalSupport | None = None,
    timeout_seconds: float | None = None,
    executable: str | Path | None = None,
    cancel: Callable[[], bool] | None = None,
) -> MlDenoiseRun: ...
def pixinsight_ml_denoise_image(
    image: npt.NDArray[np.float32],
    model: str | Path,
    *,
    amount: float = 0.9,
    overlap_percent: int = 25,
    precision: Literal["fast", "high"] = "fast",
    local_support: MlDenoiseLocalSupport | None = None,
    timeout_seconds: float | None = None,
    executable: str | Path | None = None,
    cancel: Callable[[], bool] | None = None,
) -> MlDenoised: ...

def plan_parallax_tour(
    width: int,
    height: int,
    wcs: Wcs,
    *,
    objects: str | Path | None = None,
    size: str | tuple[int, int] | None = None,
    targets: int | None = None,
    hold: float = 1.5,
    motion: float = 1.0,
    crop: tuple[int, int, int, int] | None = None,
    framing: str = "fill",
) -> dict[str, Any]: ...

ParallaxImage = Union[str, Path, npt.NDArray[np.float32], npt.NDArray[np.uint8]]

class ParallaxFrames:
    def __iter__(self) -> ParallaxFrames: ...
    def __next__(self) -> npt.NDArray[np.uint8]: ...

class ParallaxVideo:
    def __init__(
        self,
        starless: ParallaxImage,
        stars: ParallaxImage,
        wcs: Wcs,
        *,
        progress: Callable[[dict[str, Any]], None] | None = None,
        cancel: Callable[[], bool] | None = None,
        focus: tuple[float, float] | None = None,
        distance_pc: float | None = None,
        distance_focus: tuple[float, float] | None = None,
        unmatched_distance_pc: float | None = None,
        objects: str | Path | None = None,
        object_distances: str | Path | None = None,
        star_distances: str | Path | None = None,
        gaia_max_mag: float = 16.0,
        gaia_cache: str | Path | None = None,
        online: bool = True,
        max_stars: int | None = None,
        small_stars: str = "drop",
        keep_galaxies: bool = False,
        dust: bool = True,
        dust_opacity: float = 3.0,
        dust_map: str | Path | npt.NDArray[np.float32] | npt.NDArray[np.uint8] | None = None,
        planes: Sequence[
            tuple[str | Path | npt.NDArray[np.float32] | npt.NDArray[np.uint8], float]
            | tuple[str | Path | npt.NDArray[np.float32] | npt.NDArray[np.uint8], float, str]
        ] = (),
        auto_planes: bool = False,
        distance_overrides: Mapping[str, float] | Sequence[tuple[str, float]] = (),
        crop: tuple[int, int, int, int] | None = None,
        start: str = "focus",
        framing: str = "fill",
        dolly: float = 0.4,
        truck: float = 0.0,
        truck_angle_deg: float = 0.0,
        pan: float = 0.0,
        zoom: float = 1.0,
        zoom_end: float = 1.0,
        rotate_deg: tuple[float, float] = (0.0, 0.0),
        easing: str = "in_out",
        quality: str = "standard",
        growth_limit: float = 4.0,
        fade_from: float = 6.0,
        tour: Sequence[str | Mapping[str, Any]] = (),
        auto_tour: bool | int | Mapping[str, Any] | None = None,
        tour_glide: float = 0.2,
        tour_titles: bool = False,
        tour_loop: bool = False,
        size: str | tuple[int, int] = "1080p",
        seconds: float = 8.0,
        fps: int = 30,
        overlay: bool = False,
        overlay_density: float = 0.6,
        labels: Sequence[tuple[float, float, str] | tuple[float, float, float, str]] = (),
        label_color: str = "#f0f4f8",
        watermark: bool | str | Mapping[str, Any] = False,
        intro_card: str | Path | None = None,
        outro_card: str | Path | None = None,
        card_seconds: float = 3.0,
    ) -> None: ...
    @property
    def frame_count(self) -> int: ...
    @property
    def fps(self) -> int: ...
    @property
    def size(self) -> tuple[int, int]: ...
    @property
    def summary(self) -> dict[str, Any]: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> ParallaxFrames: ...
    def frame(self, index: int, format: str = "rgb") -> npt.NDArray[np.uint8]: ...
    def reconfigure(
        self,
        *,
        progress: Callable[[dict[str, Any]], None] | None = None,
        cancel: Callable[[], bool] | None = None,
        **options: Any,
    ) -> ParallaxVideo: ...
    def plan_tour(
        self,
        auto_tour: bool | int | Mapping[str, Any] | None = None,
        *,
        size: str | tuple[int, int] | None = None,
        framing: str | None = None,
    ) -> dict[str, Any]: ...
    def with_dust_map(
        self,
        dust_map: str | Path | npt.NDArray[np.float32] | npt.NDArray[np.uint8] | None,
        *,
        progress: Callable[[dict[str, Any]], None] | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> ParallaxVideo: ...
    def dust_map(
        self, *, counted: bool = False, size: tuple[int, int] | None = None
    ) -> npt.NDArray[np.float32] | None: ...
    def write_dust_map(self, path: str | Path, *, counted: bool = False) -> bool: ...
    def render(
        self,
        on_frame: Callable[[npt.NDArray[np.uint8], int], bool | None],
        *,
        format: str = "rgb",
        progress: Callable[[dict[str, Any]], None] | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> bool: ...
    def write(
        self,
        output: str | Path,
        *,
        encoder: str = "auto",
        codec: str = "h264",
        ffmpeg: str | Path | None = None,
        progress: Callable[[dict[str, Any]], None] | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> bool: ...

def solve(
    stars: Sequence[StarInput],
    catalog: StarCatalog,
    width: int,
    height: int,
    *,
    ra: float,
    dec: float,
    scale_arcsec_px: float,
    radius_deg: float = 2.0,
    scale_tolerance: float = 0.2,
    sip_order: int = 0,
    time_limit: float | None = None,
    cancel: Callable[[], bool] | None = None,
    epoch: float | None = None,
) -> Solution: ...
def solve_blind(
    stars: Sequence[StarInput],
    catalog: StarCatalog,
    index: BlindIndex,
    width: int,
    height: int,
    *,
    min_scale_arcsec_px: float = 0.1,
    max_scale_arcsec_px: float = 20.0,
    sip_order: int = 0,
    time_limit: float | None = None,
    cancel: Callable[[], bool] | None = None,
    epoch: float | None = None,
) -> Solution: ...
def read_solve_prior(path: str | Path) -> dict[str, Any]: ...
def read_capture_time(path: str | Path) -> str | None: ...
def read_image_header(path: str | Path) -> dict[str, Any]: ...
def read_image(
    path: str | Path,
    *,
    plane: int | None = None,
    normalized_full_scale: float | None = None,
) -> tuple[npt.NDArray[np.float32], dict[str, Any]]: ...

class RecordedValue:
    """A value a file records, and where."""
    value: Any
    source: str

class MasterInfo:
    """What a stacked image records of its integration."""
    total_exposure_seconds: RecordedValue | None
    frames: RecordedValue | None
    sub_exposure_seconds: RecordedValue | None
    filter: RecordedValue | None
    integrator: RecordedValue | None
    drizzle_scale: RecordedValue | None
    notes: list[str]

def read_master_info(path: str | Path) -> MasterInfo: ...

class ImageWindow:
    values: npt.NDArray[np.float32]
    image_width: int
    image_height: int
    planes: int
    x: int
    y: int
    width: int
    height: int

def read_image_window(
    path: str | Path,
    x: int,
    y: int,
    width: int,
    height: int,
    *,
    normalized_full_scale: float | None = None,
) -> ImageWindow: ...
def field_objects(
    wcs: Wcs,
    width: int,
    height: int,
    *,
    catalog_dir: str | Path | None = None,
    capture_time: str | None = None,
) -> FieldObjects: ...
def solve_image(
    path: str | Path,
    *,
    catalog_dir: str | Path | None = None,
    min_scale_arcsec_px: float = 0.1,
    max_scale_arcsec_px: float = 20.0,
    sip_order: int = 0,
    time_limit: float | None = None,
    cancel: Callable[[], bool] | None = None,
) -> Solution: ...
def solve_with_prior(
    stars: Sequence[StarInput],
    catalog: StarCatalog,
    width: int,
    height: int,
    prior: Mapping[str, Any],
    *,
    index: BlindIndex | None = None,
    min_scale_arcsec_px: float = 0.1,
    max_scale_arcsec_px: float = 20.0,
    sip_order: int = 0,
    time_limit: float | None = None,
    cancel: Callable[[], bool] | None = None,
    epoch: float | None = None,
) -> Solution: ...
def fetch_catalogs(
    datasets: str | Sequence[str] | None = None,
    *,
    cache_dir: str | Path | None = None,
    gaia_release: Literal["dr4", "dr3", "dr4-g17"] | None = None,
) -> dict[str, Path]:
    """Use "gaia-dr4-solver" or "gaia-dr4-solver-g20" for DR4 solving, or a manifest filename for a regional product."""
    ...
def background_catalog_mask(
    wcs: Wcs,
    width: int,
    height: int,
    *,
    catalog_path: str | Path | None = None,
    names: Sequence[str] | None = None,
    padding: int = 0,
) -> tuple[npt.NDArray[np.bool_], dict[str, Any]]: ...
def survey_references(
    survey: Literal["mdw", "shassa", "nsns-halpha", "nsns-oiii", "nsns-sii"],
    wcs: Wcs,
    width: int,
    height: int,
    *,
    cache_dir: str | Path | None = None,
    mdw_index: str | Path | None = None,
    offline: bool = False,
    plan_only: bool = False,
    max_fields: int = 16,
) -> list[dict[str, Any]]: ...
def combine_background_references(
    references: Sequence[npt.NDArray[np.float32]],
) -> tuple[npt.NDArray[np.float32], list[list[float]]]: ...
def fit_background(
    image: npt.NDArray[np.float32],
    *,
    mask: npt.NDArray[np.bool_] | None = None,
    protected_regions: Sequence[Mapping[str, Any]] | None = None,
    reference: npt.NDArray[np.float32] | None = None,
    reference_scale: Sequence[float] | None = None,
    model: str = "polynomial",
    degree: int = 2,
    ridge: float = 1.0e-8,
    rbf_smoothing: float = 0.01,
    max_control_points: int = 192,
    allow_radial_basis: bool = False,
    minimum_improvement: float = 0.12,
    scale: float = 0.125,
    smoothness: float = 0.5,
    protection: float = 1.0,
    samples_per_axis: int = 12,
    sample_radius: int | None = None,
    search_steps: int = 4,
    sample_rejection_sigma: float = 3.5,
    fit_rejection_sigma: float = 3.0,
    fit_rejection_iterations: int = 3,
    border_fraction: float = 0.03,
) -> BackgroundModel: ...
def select_shared_model(
    models: Sequence[BackgroundModel],
    *,
    degree: int = 2,
    ridge: float = 1.0e-8,
    rbf_smoothing: float = 0.01,
    max_control_points: int = 192,
    allow_radial_basis: bool = False,
    minimum_improvement: float = 0.12,
) -> dict[str, Any] | None: ...
def deconvolve(
    image: npt.NDArray[np.float32],
    *,
    psf_fwhm: float,
    iterations: int = 4,
    amount: float = 0.35,
    noise_fraction: float = 0.001,
    max_correction: float = 2.0,
    masked: bool = False,
) -> npt.NDArray[np.float32]: ...

class ChannelScales:
    """The scales one channel was read in: its noise is σ̄ in a model's output."""

    background: float
    noise: float

class HoleGuard:
    """How a model's card has the image's holes kept from the network and put back after."""

    depth: float
    margin: int
    fill_radius: int
    restore: float

class DenoiseReport:
    """What ran. A cache keys on card_sha256, backend, precision and MODEL_OUTPUT_VERSION."""

    model: str
    sha256: str
    card_sha256: str
    backend: str
    precision: str
    tile: int
    noise_map: str
    holes: HoleGuard | None
    channels: list[ChannelScales]

class Denoised:
    """A run's result, which keeps what the model found, so blend costs no inference."""

    report: DenoiseReport
    def blend(
        self, high: float = 1.0, low: float = 1.0, scale_px: float = 5.0
    ) -> npt.NDArray[np.float32]: ...
    def residual(self, channel: int = 0) -> npt.NDArray[np.float32]: ...

class FileRestoration:
    """A restored file or center crop and its cached residual."""

    def write_linear(
        self, path: str | Path, *, high: float = 1.0, low: float = 1.0, scale_px: float = 5.0
    ) -> DenoiseReport: ...
    def write_preview_linear(
        self, path: str | Path, *, high: float = 1.0, low: float = 1.0, scale_px: float = 5.0
    ) -> DenoiseReport: ...
    def write_preview_in_context(
        self, source: str | Path, output: str | Path, *,
        high: float = 1.0, low: float = 1.0, scale_px: float = 5.0
    ) -> DenoiseReport: ...
    def write_comparison(
        self, original: str | Path, restored: str | Path, *,
        high: float = 1.0, low: float = 1.0, scale_px: float = 5.0
    ) -> DenoiseReport: ...

class NoiseModel:
    """A noise model, open on a backend. It needs only the image."""

    backend: str
    tile: int
    def __init__(
        self,
        model: str | None = None,
        backend: str | None = None,
        *,
        store: str | Path | None = None,
        library: str | Path | None = None,
        cache_dir: str | Path | None = None,
        tile: int | None = None,
        precision: str | None = None,
        device_id: int | None = None,
    ) -> None: ...
    def denoise(
        self,
        image: npt.NDArray[np.float32],
        progress: Callable[[int, int, int, int], object] | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> Denoised: ...
    def denoise_file(
        self, path: str | Path, *, center: bool = False,
        region: tuple[int, int, int, int] | None = None,
        progress: Callable[[int, int, int, int], object] | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> FileRestoration: ...

class ModelRuntime:
    """Which ONNX Runtime this process loaded."""

    path: Path
    version: str

class ModelBackend:
    """Whether a backend runs here, and whether a model picks it unasked."""

    backend: str
    unavailable: str | None
    automatic: bool

class InstalledModel:
    """An installed model."""

    name: str
    path: Path
    task: str
    card_sha256: str
    noise_map: str
    holes: HoleGuard | None
    sharpen: SharpenStrengths | None
    starless: StarlessDefaults | None
    precisions: list[str]

class StarlessDefaults:
    """What an installed star-removal model reads its stars on and gives,
    and the shares it keeps unless told."""

    baseline: str
    layers: list[str]
    halos_kept: float
    galaxies_kept: float

class SharpenStrengths:
    """What an installed sharpening model asks for unless told."""

    stars: float
    rest: float
    floor_px: float
    sharpest: float
    scaled_px: float | None
    binned_rest: float | None

class SharpenedChannel:
    """What one channel of a sharpened image was read by."""

    background: float
    noise: float
    psf_rows: int
    psf_columns: int
    psf_stars: int
    psf_global: bool
    psf_width_px: float
    points: int
    binned: int

class SharpenReport:
    """What ran in a sharpening."""

    model: str
    sha256: str
    card_sha256: str
    backend: str
    precision: str
    tile: int
    stars: float
    rest: float
    rolloff: float
    hold_noise: float
    binned_rest: float | None
    full_size_only: bool
    channels: list[SharpenedChannel]

class Sharpened:
    """A sharpened image and what ran."""

    image: npt.NDArray[np.float32]
    report: SharpenReport

class SharpenModel:
    """A sharpening model, open on a backend. It needs only the image."""

    backend: str
    tile: int
    def __init__(
        self,
        model: str | None = None,
        backend: str | None = None,
        *,
        store: str | Path | None = None,
        library: str | Path | None = None,
        cache_dir: str | Path | None = None,
        tile: int | None = None,
        precision: str | None = None,
        device_id: int | None = None,
    ) -> None: ...
    def sharpen(
        self,
        image: npt.NDArray[np.float32],
        stars: float | None = None,
        rest: float | None = None,
        *,
        rolloff: float = 0.0,
        hold_noise: float = 0.0,
        binned_rest: float | None = None,
        full_size_only: bool = False,
        progress: Callable[[int, int, int, int], object] | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> Sharpened: ...
    def sharpen_file(
        self,
        path: str | Path,
        output: str | Path,
        stars: float | None = None,
        rest: float | None = None,
        *,
        rolloff: float = 0.0,
        hold_noise: float = 0.0,
        binned_rest: float | None = None,
        full_size_only: bool = False,
        region: tuple[int, int, int, int] | None = None,
        progress: Callable[[int, int, int, int], object] | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> SharpenReport: ...

class StarlessFitReport:
    """How a star removal listed one channel's stars and fitted them."""

    listed: int
    shown: int
    galaxy_sources: int
    detected: int
    refined: int
    winged: int
    haloed: int
    psf_miss: bool
    fwhm_px: float | None
    clip_level: float | None
    global_field: bool

class StarlessChannel:
    """One channel of a star removal, as it was read, and how its stars were
    listed and fitted (None where the caller gave the fit)."""

    level: float
    scale: float
    stars: int
    fit: StarlessFitReport | None

class StarlessReport:
    """What ran in a star removal."""

    model: str
    sha256: str
    card_sha256: str
    backend: str
    precision: str
    tile: int
    layers: list[str]
    reads_fit: bool
    channels: list[StarlessChannel]

class StarlessLayers:
    """A star removal's outputs, which add back to the image."""

    starless: npt.NDArray[np.float32]
    stars: npt.NDArray[np.float32]
    spikes: npt.NDArray[np.float32]
    galaxies: npt.NDArray[np.float32]

class Starless:
    """An image with its stars taken out, and what ran."""

    report: StarlessReport
    def kept(
        self, halos: float | None = None, galaxies: float | None = None
    ) -> StarlessLayers:
        """The outputs with these shares of the halos and galaxies kept in
        the starless image. A galaxy larger than the model sees is moved as
        one piece, or stays whole."""

class StarlessModel:
    """A star-removal model, open on a backend. It reads the image, and the
    stars it lists and fits from the catalogue given and its own detector."""

    backend: str
    tile: int
    def __init__(
        self,
        model: str | None = None,
        backend: str | None = None,
        *,
        store: str | Path | None = None,
        library: str | Path | None = None,
        cache_dir: str | Path | None = None,
        tile: int | None = None,
        precision: str | None = None,
        device_id: int | None = None,
    ) -> None: ...
    def remove_stars(
        self,
        image: npt.NDArray[np.float32],
        stars: Sequence[tuple[float, float, float]],
        *,
        galaxies: Sequence[tuple[float, float, float, float, float]] | None = None,
        fit_starless: npt.NDArray[np.float32] | None = None,
        fit_model: npt.NDArray[np.float32] | None = None,
        track: tuple[tuple[float, float], tuple[float, float]] | None = None,
        progress: Callable[[int, int, int, int], object] | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> Starless: ...
    def remove_stars_file(
        self,
        path: str | Path,
        output: str | Path,
        *,
        stars_output: str | Path | None = None,
        spikes_output: str | Path | None = None,
        galaxies_output: str | Path | None = None,
        halos_kept: float | None = None,
        galaxies_kept: float | None = None,
        stars: Sequence[tuple[float, float, float]] | None = None,
        star_data: str | Path | None = None,
        objects: str | Path | None = None,
        nucleus: tuple[float, float] | None = None,
        comet_path: tuple[tuple[float, float], tuple[float, float]] | None = None,
        region: tuple[int, int, int, int] | None = None,
        progress: Callable[[int, int, int, int], object] | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> StarlessFileReport:
        """Take the stars out of a whole linear FITS or XISF file and write
        the outputs as linear 32-bit FITS. The run takes out what
        `starless_inputs` finds. A zero-based `region=(x, y, width, height)`
        previews each layer over the original image."""

class StarlessInputs:
    """What a star removal of a file takes out, for
    `StarlessModel.remove_stars`, with notes on where it falls short."""

    stars: list[tuple[float, float, float]]
    galaxies: list[tuple[float, float, float, float, float]]
    track: tuple[tuple[float, float], tuple[float, float]] | None
    notes: list[str]

class StarlessFileReport:
    """What a star removal of a file ran, the shares it wrote and the notes
    on its inputs."""

    report: StarlessReport
    halos_kept: float
    galaxies_kept: float
    notes: list[str]

def starless_inputs(
    path: str | Path,
    *,
    stars: Sequence[tuple[float, float, float]] | None = None,
    star_data: str | Path | None = None,
    objects: str | Path | None = None,
    nucleus: tuple[float, float] | None = None,
    comet_path: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> StarlessInputs:
    """The stars over a file's plate solution, its galaxies and a comet
    stack's track, found as the star removal models were trained with."""

MODEL_OUTPUT_VERSION: str

def model_backends(library: str | Path | None = None) -> list[ModelBackend]: ...
def model_catalog(
    *, base_url: str | None = None, cache_dir: str | Path | None = None,
) -> dict[str, Any]: ...
def model_runtime(library: str | Path | None = None) -> ModelRuntime | None: ...
def installed_models(store: str | Path | None = None) -> list[InstalledModel]: ...
def install_model(
    source: str | Path, store: str | Path | None = None
) -> InstalledModel: ...
def download_model(
    name: str | None = None,
    store: str | Path | None = None,
    *,
    base_url: str | None = None,
    cache_dir: str | Path | None = None,
    progress: Callable[[dict[str, Any]], Any] | None = None,
) -> InstalledModel: ...
def verify_model(
    model: str | None = None, store: str | Path | None = None
) -> None:
    """Check models' graphs, and a sharpening model's encoder, against their
    cards, raising at the first that differs. ``model`` names an installed
    model or a bundle's directory; ``None`` checks every installed model,
    noise and sharpening alike, and passes when none is installed."""
    ...
def remove_model(name: str, store: str | Path | None = None) -> None: ...

class RemainingKernel:
    """The kernel R, with P = T * R, between a PSF field and a round target T.

    Give ``target_fwhm`` (pixels, at least 1.5) or ``target_ratio`` (a
    fraction of the local FWHM), or neither for the field's best round PSF."""

    width: int
    height: int
    channels: int
    kernel_size: int
    node_spacing: int
    node_count: int
    def __init__(
        self,
        field: PsfField,
        *,
        target_fwhm: float | None = None,
        target_ratio: float | None = None,
        node_spacing: int = 256,
    ) -> None: ...
    def psf_fwhm_range(self, channel: int = 0) -> tuple[float, float]: ...
    def target_fwhm_range(self, channel: int = 0) -> tuple[float, float]: ...
    def kernel_at(self, x: float, y: float, channel: int = 0) -> npt.NDArray[np.float32]: ...
    def blur(self, image: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """The image blurred by R, each source pixel by its own kernel."""
        ...

class ChannelConsistency:
    reduced_chi_squared: float
    samples: int
    # Residual power in eight radial frequency bands, lowest first, relative to their mean.
    band_power: list[float]
    spectral_flatness: float | None

class ReblurConsistency:
    channels: list[ChannelConsistency]

def deconvolve_field(
    image: npt.NDArray[np.float32],
    kernel: RemainingKernel,
    *,
    iterations: int = 4,
    amount: float = 0.35,
    noise_fraction: float = 0.001,
    max_correction: float = 2.0,
    masked: bool = False,
) -> npt.NDArray[np.float32]: ...
def reblur_consistency(
    output: npt.NDArray[np.float32],
    input: npt.NDArray[np.float32],
    noise: npt.NDArray[np.float32],
    kernel: RemainingKernel,
) -> ReblurConsistency: ...

class ApertureFlags:
    """What is wrong with a measurement; falsy when nothing is."""
    # A pixel of the aperture is saturated: the flux is a lower bound.
    saturated: bool
    # Part of the aperture is off the image, masked or not finite.
    missing_coverage: bool
    # No flux could be measured: flux, flux_error and magnitude are None.
    unusable: bool
    def __bool__(self) -> bool: ...

class ApertureMeasurement:
    """One position's forced aperture measurement, in the image's units."""
    # The requested position, unchanged.
    x: float
    y: float
    # Background-subtracted aperture sum; signed.
    flux: float | None
    # 1-sigma error of flux under the documented noise model.
    flux_error: float | None
    # -2.5 log10(flux), no zero point; None unless flux is positive.
    magnitude: float | None
    magnitude_error: float | None
    # Local sky per pixel at the position, and its robust per-pixel scatter.
    background: float | None
    background_noise: float | None
    # Aperture sum before the sky is taken off, and the area summed.
    aperture_sum: float | None
    aperture_area: float
    # Annulus pixels the sky was fitted from, after clipping.
    annulus_pixels: int
    # Largest sample in the aperture, sky included.
    peak: float | None
    flags: ApertureFlags

def place_dr4_apertures(catalog: str | Path, wcs: Wcs, standards: Sequence[Mapping[str, Any]], *, match_arcsec: float, blend_arcsec: float, epoch: float | None = None, band: Literal["standard", "g", "bp", "rp"] = "standard") -> list[dict[str, Any]]: ...
def calibrate_apertures(measurements: Sequence[ApertureMeasurement], catalog: Sequence[Mapping[str, Any]], passband: str, exposure_seconds: float) -> dict[str, Any]: ...
def differential_apertures(current: Sequence[ApertureMeasurement], reference: Sequence[ApertureMeasurement], roles: Sequence[Literal["comparison", "check", "target", "excluded"]]) -> dict[str, Any]: ...
def relative_throughput(frame: Mapping[str, Any], reference: Mapping[str, Any]) -> tuple[float, float]: ...
def aperture_photometry(
    image: npt.NDArray[np.float32],
    positions: Sequence[tuple[float, float]] | npt.NDArray[np.float64],
    *,
    aperture_radius: float,
    annulus_inner: float,
    annulus_outer: float,
    saturation: float | None = None,
    gain: float | None = None,
    mask: npt.NDArray[np.bool_] | npt.NDArray[np.uint8] | None = None,
    saturation_mask: npt.NDArray[np.bool_] | npt.NDArray[np.uint8] | None = None,
    uncertainty: npt.NDArray[np.float32] | None = None,
) -> list[ApertureMeasurement]:
    """Forced aperture photometry at (x, y) positions on one linear mono plane.

    One measurement per position, in order; nothing is detected or moved.
    """
    ...

def fit_continuum(
    stars: Sequence[Mapping[str, Any]],
    sources: Mapping[str, Any],
    *,
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit isolated stellar fluxes; return tagged fitted/skipped core JSON."""
    ...

def measure_and_fit_continuum(
    narrowband: npt.NDArray[np.float32],
    references: Sequence[npt.NDArray[np.float32]],
    sources: Mapping[str, Any],
    *,
    positions: Sequence[tuple[float, float]] | None = None,
    fit_options: Mapping[str, Any] | None = None,
    photometry_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure aligned linear planes; empty positions requests star detection."""
    ...

def measure_and_fit_continuum_masked(
    narrowband: npt.NDArray[np.float32], references: Sequence[npt.NDArray[np.float32]],
    sources: Mapping[str, Any], clipping_masks: Sequence[npt.NDArray[np.uint8] | None], *,
    positions: Sequence[tuple[float, float]] | None = None,
    fit_options: Mapping[str, Any] | None = None,
    photometry_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit with clipping masks, None for an input without one; a masked input needs no scalar ceiling."""
    ...

def saturation_level(header: Mapping[str, Any]) -> dict[str, Any] | None:
    """The raw saturation level a FITS header declares and its source, or None."""
    ...

def subtract_continuum(
    narrowband: npt.NDArray[np.float32],
    references: Sequence[npt.NDArray[np.float32]],
    sources: Mapping[str, Any],
    plan: Mapping[str, Any],
) -> npt.NDArray[np.float32]:
    """Apply an exact-source plan; preserve signed residuals and NaN coverage."""
    ...


def balance_narrowband(
    image: npt.NDArray[np.float32], *, shadow_protection: float = 1.0,
    oiii_boost: float = 1.0, sii_boost: float = 1.0, max_samples: int = 1_000_000, has_sii: bool = True,
    star_mask_radius: float | None = None,
) -> tuple[npt.NDArray[np.float32], dict[str, Any]]: ...
def screen_rgb_stars(
    nebula: npt.NDArray[np.float32], original: npt.NDArray[np.float32],
    starless: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]: ...
def combine_rgb(
    red: npt.NDArray[np.float32],
    green: npt.NDArray[np.float32],
    blue: npt.NDArray[np.float32],
    *,
    luminance_mode: str = "native",
    normalization: str = "percentile",
    black_percentile: float = 0.001,
    white_percentile: float = 0.995,
    normalization_samples: int = 1_000_000,
    crop: str = "none",
    output: str | Path | None = None,
    header: Mapping[str, Any] | None = None,
) -> npt.NDArray[np.float32]: ...
def combine_lrgb(
    luminance: npt.NDArray[np.float32],
    red: npt.NDArray[np.float32],
    green: npt.NDArray[np.float32],
    blue: npt.NDArray[np.float32],
    *,
    luminance_weight: float = 1.0,
    luminance_mode: str = "replace",
    normalization: str = "percentile",
    black_percentile: float = 0.001,
    white_percentile: float = 0.995,
    normalization_samples: int = 1_000_000,
    crop: str = "none",
    output: str | Path | None = None,
    header: Mapping[str, Any] | None = None,
) -> npt.NDArray[np.float32]: ...
def combine_narrowband(
    ha: npt.NDArray[np.float32],
    oiii: npt.NDArray[np.float32],
    sii: npt.NDArray[np.float32] | None = None,
    *,
    palette: str = "sho",
    normalization: str = "percentile",
    black_percentile: float = 0.001,
    white_percentile: float = 0.995,
    normalization_samples: int = 1_000_000,
    foraxx_target_median: float = 0.2,
    foraxx_shadows_clip: float = -2.8,
    foraxx_mask_smoothing: float = 0.0,
    crop: str = "none",
    output: str | Path | None = None,
    header: Mapping[str, Any] | None = None,
) -> npt.NDArray[np.float32]: ...
def combine_narrowband_matrix(
    ha: npt.NDArray[np.float32],
    oiii: npt.NDArray[np.float32],
    sii: npt.NDArray[np.float32] | None = None,
    *,
    matrix: Mapping[str, Mapping[str, float]],
    normalization: str = "percentile",
    black_percentile: float = 0.001,
    white_percentile: float = 0.995,
    normalization_samples: int = 1_000_000,
    crop: str = "none",
    output: str | Path | None = None,
    header: Mapping[str, Any] | None = None,
) -> npt.NDArray[np.float32]: ...
def crop_report(
    channels: dict[str, npt.NDArray[np.float32]],
    *,
    crop: str = "inscribed",
) -> dict[str, object]: ...
def stretch(
    image: npt.NDArray[np.float32],
    *,
    model: str = "percentile-asinh",
    color_strategy: str = "linked",
    max_analysis_samples: int = 200_000,
    black: float = 0.0,
    white: float = 1.0,
    strength: float = 10.0,
    black_percentile: float = 0.01,
    white_percentile: float = 0.995,
    shadows: float = 0.0,
    midtone: float = 0.5,
    highlights: float = 1.0,
    stretch_factor: float = 1.0,
    local_intensity: float = 0.0,
    symmetry_point: float = 0.0,
    protect_shadows: float = 0.0,
    protect_highlights: float = 1.0,
    headroom_start: float | None = None,
    headroom_strength: float = 1.0,
    target_median: float | None = None,
    shadows_clip: float = -2.8,
    black_point_sigma: float | None = 2.7,
    curves_boost: float = 0.0,
    hdr_amount: float = 0.0,
    hdr_knee: float = 0.75,
    normalize: bool = False,
    target_background: float | None = None,
    aggressiveness: float = 0.5,
    dynamic_range_compression: float = 0.0,
    scale_separation: int = 256,
    contrast_recovery: float = 0.0,
    saturation_amount: float = 0.0,
    saturation_boost: float = 0.5,
    lightness_mask: bool = True,
    iterations: int = 100,
    clipping_fraction: float = 0.0005,
    background_low: float = 0.0,
    background_high: float = 0.05,
) -> npt.NDArray[np.float32]: ...
def resolve_stretch(
    image: npt.NDArray[np.float32],
    *,
    model: str = "percentile-asinh",
    color_strategy: str = "linked",
    max_analysis_samples: int = 200_000,
    black: float = 0.0,
    white: float = 1.0,
    strength: float = 10.0,
    black_percentile: float = 0.01,
    white_percentile: float = 0.995,
    shadows: float = 0.0,
    midtone: float = 0.5,
    highlights: float = 1.0,
    stretch_factor: float = 1.0,
    local_intensity: float = 0.0,
    symmetry_point: float = 0.0,
    protect_shadows: float = 0.0,
    protect_highlights: float = 1.0,
    headroom_start: float | None = None,
    headroom_strength: float = 1.0,
    target_median: float | None = None,
    shadows_clip: float = -2.8,
    black_point_sigma: float | None = 2.7,
    curves_boost: float = 0.0,
    hdr_amount: float = 0.0,
    hdr_knee: float = 0.75,
    normalize: bool = False,
    target_background: float | None = None,
    aggressiveness: float = 0.5,
    dynamic_range_compression: float = 0.0,
    scale_separation: int = 256,
    contrast_recovery: float = 0.0,
    saturation_amount: float = 0.0,
    saturation_boost: float = 0.5,
    lightness_mask: bool = True,
    iterations: int = 100,
    clipping_fraction: float = 0.0005,
    background_low: float = 0.0,
    background_high: float = 0.05,
) -> ResolvedStretch: ...

class ResolvedStretch:
    """A stretch with its curves resolved by ``resolve_stretch``."""
    @staticmethod
    def from_dict(plan: Mapping[str, Any]) -> ResolvedStretch: ...
    def to_dict(self) -> dict[str, Any]: ...
    @property
    def channels(self) -> int: ...
    def apply(self, image: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]: ...

def checkpoint_depths(total: int) -> list[int]: ...

class PartialStack:
    @staticmethod
    def open(path: str | Path) -> PartialStack: ...
    @staticmethod
    def read_identity(path: str | Path) -> dict[str, Any]: ...
    @staticmethod
    def combine(stacks: Sequence[PartialStack]) -> PartialStack: ...
    @staticmethod
    def combine_files(paths: Sequence[str | Path]) -> PartialStack: ...
    def write(self, path: str | Path) -> None: ...
    @property
    def identity(self) -> dict[str, Any]: ...
    @property
    def mean(self) -> npt.NDArray[np.float32]: ...
    @property
    def weight(self) -> npt.NDArray[np.float32]: ...
    @property
    def coverage(self) -> npt.NDArray[np.uint32]: ...
    @property
    def rejected(self) -> npt.NDArray[np.uint32] | None: ...
    @property
    def variance(self) -> npt.NDArray[np.float32] | None: ...

class SessionStep:
    @staticmethod
    def plan(
        reference: Mapping[str, Any],
        session: Mapping[str, Any],
        options: Mapping[str, Any] | None = None,
    ) -> SessionStep: ...
    @property
    def key(self) -> str: ...
    @property
    def inputs(self) -> str: ...
    @property
    def frames(self) -> list[str]: ...
    @property
    def calibration(self) -> str: ...
    @property
    def stack_options(self) -> str: ...
    @property
    def grid(self) -> str: ...
    @property
    def lights(self) -> list[Path]: ...
    def run(self) -> tuple[PartialStack, list[tuple[Path, str]]]: ...
    def run_into(self, store: str | Path) -> dict[str, Any]: ...

def run_channel(plan: Mapping[str, Any], store: str | Path) -> dict[str, Any]: ...
def stack_fits(
    images: Sequence[str | Path],
    output: str | Path,
    *,
    options: StackOptions | None = None,
    bias: str | Path | None = None,
    dark: str | Path | None = None,
    flat: str | Path | None = None,
    dark_exposure_seconds: float | None = None,
    reference_image: str | Path | None = None,
    reference: str = "first",
    defects: str = "auto",
    select: bool = False,
) -> StackResult: ...
def detect_defects(
    images: Sequence[str | Path],
    *,
    bias: str | Path | None = None,
    dark: str | Path | None = None,
    flat: str | Path | None = None,
    dark_exposure_seconds: float | None = None,
    sigma: float = 5.0,
    persistence: float = 0.6,
    maximum_frames: int = 16,
    gpu: GpuOptions | None = None,
    sessions: Sequence[FileCalibrationSession] | None = None,
    assignments: Sequence[int] | None = None,
) -> DefectMap: ...
def select_frames(
    scores: Sequence[ReferenceScore | None],
    *,
    minimum_relative_score: float = 0.5,
    minimum_relative_stars: float = 0.5,
    eccentricity_sigma: float = 3.0,
    minimum_eccentricity_margin: float = 0.03,
    maximum_eccentricity: float | None = None,
    psf_area_sigma: float = 3.0,
    minimum_psf_area_margin: float = 0.1,
    minimum_weight_factor: float = 0.25,
    maximum_weight_factor: float = 4.0,
) -> FrameSelection: ...
def mosaic_order(images: Sequence[str | Path]) -> list[int]: ...
def choose_reference(
    images: Sequence[str | Path],
    *,
    concurrency: int = 8,
) -> ReferenceChoice: ...
def build_bias(
    images: Sequence[str | Path],
    output: str | Path,
    *,
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
    cancel: Callable[[], bool] | None = None,
    overscan: Overscan | None = None,
) -> MasterResult: ...
def build_dark(
    images: Sequence[str | Path],
    output: str | Path,
    *,
    bias: str | Path | None = None,
    exposure_seconds: float | None = None,
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
    cancel: Callable[[], bool] | None = None,
    dark_level_screening: float | None = None,
    overscan: Overscan | None = None,
) -> MasterResult:
    """Build a dark with temporal median/MAD clipping, caching frames when memory permits."""
    ...
def build_flat(
    images: Sequence[str | Path],
    output: str | Path,
    *,
    bias: str | Path | None = None,
    dark_flat: str | Path | None = None,
    dark_flat_exposure_seconds: float | None = None,
    exposure_seconds: float | None = None,
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
    cancel: Callable[[], bool] | None = None,
    flat_star_masking: FlatStarMasking | None = None,
    scratch_directory: str | Path | None = None,
    defect_suppression: bool = False,
    defect_sigma_low: float | None = None,
    defect_sigma_high: float | None = None,
    experimental_flat_preprocessing: bool = False,
    spatial_sigma: float | None = None,
    spatial_minimum_relative_excess: float | None = None,
    spatial_noise_floor_adu: float | None = None,
    overscan: Overscan | None = None,
) -> MasterResult: ...
def integrate_registered_frames(
    images: Sequence[str | Path],
    *,
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
    minimum_sigma: float | None = None,
    frame_weights: Sequence[Sequence[float]] | None = None,
    mosaic_panels: Sequence[int] | None = None,
    correct_mosaic_gradient: bool = False,
    scratch_directory: str | Path | None = None,
    cancel: Callable[[], bool] | None = None,
    gpu: GpuOptions | None = None,
) -> tuple[StackSnapshot, list[IntegratedFrame]]: ...
def integrate_and_drizzle_registered_frames(
    images: Sequence[str | Path],
    sources: Sequence[str | Path],
    mappings: Sequence[dict[str, Any]],
    *,
    scale: int = 1,
    drop_shrink: float | None = None,
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
    minimum_sigma: float | None = None,
    frame_weights: Sequence[Sequence[float]] | None = None,
    mosaic_panels: Sequence[int] | None = None,
    correct_mosaic_gradient: bool = False,
    scratch_directory: str | Path | None = None,
    cancel: Callable[[], bool] | None = None,
    gpu: GpuOptions | None = None,
) -> tuple[StackSnapshot, DrizzleResult, list[IntegratedFrame]]: ...
def analyze_drizzle_geometry(
    frames: Sequence[DrizzleSourceFrame],
    candidates: Sequence[tuple[int, float | None]] = (),
    *,
    regions: Sequence[tuple[int, int, int, int]] = (),
    memory_budget_bytes: int | None = None,
    frame_weights: Sequence[Sequence[float]] | None = None,
    fwhm_pixels: Sequence[float | None] | None = None,
    registration_rms_pixels: Sequence[float | None] | None = None,
    sampled_tiles: int | None = None,
    kernel: str = "square",
    cancel: Callable[[], bool] | None = None,
) -> DrizzleGeometry: ...
def estimate_drizzle_evaluation_memory(
    frames: Sequence[DrizzleSourceFrame],
    candidates: Sequence[tuple[int, float | None]],
    *,
    regions: Sequence[tuple[int, int, int, int]] = (),
    frame_weights: Sequence[Sequence[float]] | None = None,
    mosaic_panels: Sequence[int] | None = None,
    scratch_directory: str | Path | None = None,
    kernel: str = "square",
) -> DrizzleEvaluationMemory: ...
def evaluate_drizzle_candidates(
    images: Sequence[str | Path],
    sources: Sequence[str | Path],
    frames: Sequence[DrizzleSourceFrame],
    candidates: Sequence[tuple[int, float | None]],
    *,
    regions: Sequence[tuple[int, int, int, int]] = (),
    memory_budget_bytes: int | None = None,
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
    minimum_sigma: float | None = None,
    frame_weights: Sequence[Sequence[float]] | None = None,
    mosaic_panels: Sequence[int] | None = None,
    correct_mosaic_gradient: bool = False,
    scratch_directory: str | Path | None = None,
    kernel: str = "square",
    cancel: Callable[[], bool] | None = None,
    gpu: GpuOptions | None = None,
) -> DrizzleEvaluation: ...
def frame_noise(image: npt.NDArray[np.float32]) -> list[float] | None: ...
def noise_at_scale(
    image: npt.NDArray[np.float32], block: int
) -> list[float] | None: ...
def locate_nucleus(
    image: npt.NDArray[np.float32], x: float, y: float, radius: float
) -> tuple[float, float] | None: ...
def match_linear(
    image: npt.NDArray[np.float32],
    reference: npt.NDArray[np.float32],
    *,
    mask: npt.NDArray[np.bool_] | None = None,
    bin: int | None = None,
    clip_sigma: float = 3.0,
) -> list[ChannelMatch]: ...
class FusionInput:
    """A master on the common grid, ready to fuse."""
    def __init__(
        self,
        image: npt.NDArray[np.float32],
        *,
        noise: npt.NDArray[np.float32] | None = None,
        noise_sigma: Sequence[float] | None = None,
        clipped: npt.NDArray[np.bool_] | None = None,
        native_scale: float = 1.0,
        psf_fwhm: float | None = None,
        psf_stamp: npt.NDArray[np.float32] | None = None,
        depth: npt.NDArray[np.float32] | None = None,
    ) -> None: ...
    @staticmethod
    def prepare(
        image: npt.NDArray[np.float32],
        from_wcs: Wcs,
        to_wcs: Wcs,
        width: int,
        height: int,
        *,
        interpolation: Literal["bilinear", "lanczos3"] = "lanczos3",
        saturation: float | None = None,
        seed: int = 0,
        psf_fwhm: float | None = None,
        psf_stamp: npt.NDArray[np.float32] | None = None,
        depth: npt.NDArray[np.float32] | None = None,
    ) -> FusionInput: ...
    @property
    def image(self) -> npt.NDArray[np.float32]: ...
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def channels(self) -> int: ...
    @property
    def native_scale(self) -> float: ...
    @property
    def clipped_pixels(self) -> int: ...
    @property
    def noise_variance(self) -> list[float]: ...
    @property
    def psf_fwhm(self) -> list[float] | None: ...

class FusionWarning:
    """Something to know about a fusion."""
    @property
    def kind(self) -> Literal["undersampled", "misregistered", "few_stars"]: ...
    @property
    def input(self) -> int | None: ...
    @property
    def value(self) -> float: ...
    @property
    def message(self) -> str: ...

class FusionInputReport:
    """What ``fuse`` made of one input."""
    @property
    def gain(self) -> list[float]: ...
    @property
    def offset(self) -> list[float]: ...
    @property
    def fwhm(self) -> list[float]: ...
    @property
    def shift_x(self) -> float: ...
    @property
    def shift_y(self) -> float: ...
    @property
    def alignment_scatter(self) -> float | None: ...
    @property
    def weight(self) -> list[float]: ...
    @property
    def share(self) -> list[float]: ...
    @property
    def clipped(self) -> float: ...
    @property
    def filled(self) -> float: ...

class FusionReport:
    """How ``fuse`` made its image."""
    @property
    def stars(self) -> int: ...
    @property
    def inputs(self) -> list[FusionInputReport]: ...
    @property
    def warnings(self) -> list[FusionWarning]: ...

class Fusion:
    """A fused image and its report."""
    @property
    def image(self) -> npt.NDArray[np.float32]: ...
    @property
    def report(self) -> FusionReport: ...

def fuse(
    inputs: Sequence[FusionInput],
    *,
    align: bool = True,
    match_levels: bool = True,
    reference: int = 0,
    edge_taper: float = 32.0,
) -> Fusion: ...
def reproject(
    image: npt.NDArray[np.float32],
    from_wcs: Wcs,
    to_wcs: Wcs,
    width: int,
    height: int,
    *,
    interpolation: Literal["bilinear", "lanczos3"] = "bilinear",
    antialias: bool = True,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]: ...
def resample_affine(
    image: npt.NDArray[np.float32],
    matrix: tuple[tuple[float, float], tuple[float, float]],
    width: int,
    height: int,
    *,
    translation_x: float = 0.0,
    translation_y: float = 0.0,
    interpolation: Literal["bilinear", "lanczos3"] = "lanczos3",
    fill: float = ...,
) -> npt.NDArray[np.float32]: ...
def probe_frame(path: str | Path) -> FrameProbe: ...
def plan_calibration(
    kind: str,
    reference: FrameProbe | CalibrationRecord,
    candidates: Sequence[FrameProbe | CalibrationRecord],
    *,
    references: Sequence[FrameProbe | CalibrationRecord] | None = None,
    minimum: int = 2,
    tolerances: MatchTolerances | None = None,
    bias_available: bool = False,
) -> CalibrationPlan: ...
def sensor_matches(reference: FrameSignature, candidate: FrameSignature) -> bool: ...
def optics_match(
    reference: FrameSignature,
    candidate: FrameSignature,
    tolerances: MatchTolerances | None = None,
) -> bool: ...
def describe_sensor_mismatch(reference: FrameSignature, candidate: FrameSignature) -> str: ...
def describe_optics_mismatch(
    reference: FrameSignature,
    candidate: FrameSignature,
    tolerances: MatchTolerances | None = None,
) -> str: ...
def rotation_matches(
    reference: float | None,
    candidate: float | None,
    tolerance_deg: float | None = None,
) -> bool: ...
def exposure_matches(
    reference: FrameSignature,
    candidate: FrameSignature,
    tolerances: MatchTolerances | None = None,
) -> bool: ...
def temperature_matches(
    reference: FrameSignature,
    candidate: FrameSignature,
    tolerances: MatchTolerances | None = None,
) -> bool: ...
def coherent_subset_indices(
    candidates: Sequence[FrameSignature],
    flats: bool = False,
    minimum: int = 2,
    tolerances: MatchTolerances | None = None,
) -> list[int]: ...
def coherent_subset(
    candidates: Sequence[FrameSignature],
    flats: bool = False,
    minimum: int = 2,
    tolerances: MatchTolerances | None = None,
) -> list[FrameSignature]: ...
def sort_by_proximity(
    frames: Sequence[FrameSignature],
    reference_unix: int | None = None,
) -> list[FrameSignature]: ...
def fit_flat_pedestal(
    light: npt.NDArray[np.float32],
    flat: npt.NDArray[np.float32],
) -> float | None: ...
def measure_dark(path: str | Path, *, hot_sigma: float | None = None) -> DarkMeasurement: ...
def measure_flat(
    path: str | Path,
    *,
    cfa: bool | None = None,
    full_scale: float | None = None,
    feature_depth: float | None = None,
    feature_sigma: float | None = None,
    large_features: bool | None = None,
    focal_ratio: float | None = None,
    pixel_size_um: float | None = None,
    obstruction: float | None = None,
) -> FlatMeasurement: ...
def screen_bias(
    measurements: Sequence[DarkMeasurement],
    *,
    level: tuple[float, float] | None = None,
    noise: tuple[float, float] | None = None,
    banding: tuple[float, float] | None = None,
) -> list[FrameVerdict]: ...
def screen_darks(
    measurements: Sequence[DarkMeasurement],
    *,
    level_excess: tuple[float, float] | None = None,
    min_level_rise: float | None = None,
    noise: tuple[float, float] | None = None,
    min_added_noise: float | None = None,
    hot_pixels: tuple[float, float] | None = None,
    banding: tuple[float, float] | None = None,
) -> list[FrameVerdict]: ...
def screen_flats(
    measurements: Sequence[FlatMeasurement],
    *,
    clipped: tuple[float, float] | None = None,
    bright: tuple[float, float] | None = None,
    dim: tuple[float, float] | None = None,
    illumination: tuple[float, float] | None = None,
    features: tuple[float, float] | None = None,
    changing_features: tuple[float, float] | None = None,
    carried_features: tuple[float, float] | None = None,
    steady_presence: float | None = None,
    steady_depth_range: float | None = None,
    match_distance: int | None = None,
) -> FlatSetReport: ...
def build_residual_flat(
    samples: Sequence[npt.NDArray[np.float32]],
    *,
    minimum_samples: int | None = None,
    minimum_depth: float | None = None,
    minimum_consensus: float | None = None,
    maximum_gain: float | None = None,
    background_edge_fraction: float | None = None,
    smoothing_sigma: float | None = None,
    edge_feather_fraction: float | None = None,
    minimum_corrected_samples: int | None = None,
    minimum_connected_pixels: int | None = None,
) -> tuple[npt.NDArray[np.float32], ResidualFlatDiagnostics]: ...
def validate_residual_flat_response(response: npt.NDArray[np.float32]) -> None: ...
def apply_residual_flat_response(
    response: npt.NDArray[np.float32],
    image: npt.NDArray[np.float32],
    x: int,
    y: int,
) -> npt.NDArray[np.float32]: ...
def gaussian_blur(
    image: npt.NDArray[np.uint8] | npt.NDArray[np.float32],
    sigma: float,
    *,
    ksize: int = 0,
    border: str = "reflect101",
) -> npt.NDArray[np.uint8] | npt.NDArray[np.float32]: ...
def median_blur3(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]: ...
def canny(
    image: npt.NDArray[np.uint8],
    low: int,
    high: int,
) -> npt.NDArray[np.uint8]: ...
def otsu_threshold(image: npt.NDArray[np.uint8]) -> int: ...
def otsu_binary(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]: ...
def erode(
    image: npt.NDArray[np.uint8],
    *,
    shape: str = "ellipse",
    ksize: int = 3,
    border: str = "ignore",
) -> npt.NDArray[np.uint8]: ...
def dilate(
    image: npt.NDArray[np.uint8],
    *,
    shape: str = "ellipse",
    ksize: int = 3,
    border: str = "ignore",
) -> npt.NDArray[np.uint8]: ...
def find_contours(image: npt.NDArray[np.uint8]) -> list[npt.NDArray[np.int32]]: ...
def contour_area(contour: npt.NDArray[np.int32]) -> float: ...
def dt_filter(
    guide: npt.NDArray[np.float32],
    src: npt.NDArray[np.float32],
    sigma_spatial: float,
    sigma_color: float,
    *,
    num_iters: int = 3,
) -> npt.NDArray[np.float32]: ...
def remove_structures(
    image: npt.NDArray[np.float64],
    *,
    layers: int = 4,
    method: str = "filtered",
) -> npt.NDArray[np.float64]: ...

SOLAR_BP_RP: float
SPECTRAL_CURVE_NAMES: list[str]

def spectral_star_temperature(bp_rp: float) -> float: ...
class GaiaXpColor(TypedDict):
    xyz: list[float]
    xyz_error_upper_bound: list[float] | None
def gaia_dr4_xp_color(
    flux: Sequence[float | None],
    flux_error: Sequence[float | None],
) -> GaiaXpColor: ...

class SensorRegion(TypedDict):
    # A rectangle of a raw frame's photosites, zero-based, rows as stored.
    x: int
    y: int
    width: int
    height: int

class Overscan(TypedDict):
    # One sensor readout's overscan. A raw frame of exactly this size is
    # trimmed to "image" and has the level of the "bias" regions subtracted
    # before calibration; any other frame is left as it is.
    sensor_width: int
    sensor_height: int
    image: SensorRegion
    bias: NotRequired[list[SensorRegion]]
    level: NotRequired[Literal["frame", "row", "column"]]

class CometPosition(TypedDict):
    # Where a comet's nucleus lies on the reference's grid at one moment:
    # a Julian date in UTC, and the sensor's pixels.
    julian_date: float
    x: float
    y: float

class CometTrack(TypedDict):
    # A comet's path across the reference: two positions or more.
    positions: list[CometPosition]

class SpectralPassband(TypedDict):
    # A curve name from SPECTRAL_CURVE_NAMES, or [nanometres, value] points.
    filter: str | Sequence[tuple[float, float]]
    sensor: str | Sequence[tuple[float, float]]
    line_nm: NotRequired[float]

class XpSpectrum(TypedDict):
    source_id: int
    # The star's J2016.0 position, which finds a gaia row without a
    # "source_id", such as the offline catalog's.
    ra: NotRequired[float]
    dec: NotRequired[float]
    # Nanometres, increasing, and the flux per nanometre at each.
    wavelengths: Sequence[float]
    flux: Sequence[float]

class SpectralModel(TypedDict):
    # One passband per channel, in the image's channel order.
    passbands: Sequence[SpectralPassband]
    # "star" (the default) or "equal_line_flux".
    white: NotRequired[Literal["star", "equal_line_flux"]]
    # The spectrum of a star without an XP spectrum: "gaia_black_body"
    # (the default) or "dwarf_sequence".
    stars: NotRequired[Literal["gaia_black_body", "dwarf_sequence"]]
    # The space the calibrated colours are in, through the camera matrix
    # fitted from the curves; absent or None keeps the camera's channels.
    space: NotRequired[Literal["srgb", "display_p3", "rec2020"] | None]
    # Gaia XP spectra, matched to the gaia rows by their "source_id".
    xp_spectra: NotRequired[Sequence[XpSpectrum]]

class ColorCalibration:
    gains: tuple[float, float, float]
    offsets: tuple[float, float, float]
    background: tuple[float, float, float]
    model: str
    red_fit: dict[str, float]
    blue_fit: dict[str, float]
    white_bp_rp: float
    aperture_radius: float
    aperture_correction: tuple[float, float, float]
    stars_offered: int
    stars_measured: int
    stars_with_spectra: int
    prediction_counts: list[list[int]]
    measurements: list[dict[str, Any]]
    space: str | None
    matrix: list[list[float]] | None
    def apply(self, image: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]: ...

def gaia_photometry_cone(
    ra: float, dec: float, radius_deg: float, max_mag: float = 15.0
) -> list[dict[str, float | None]]: ...
def tint_dr4_stars(image: npt.NDArray[np.float32], wcs: Wcs, catalog: str | Path, *, spectral: SpectralModel | None = None, white_bp_rp: float = 0.82, epoch: float | None = None, amount: float = 1.0) -> tuple[npt.NDArray[np.float32], int, int]: ...
def gaia_dr4_xp_live(source_ids: Sequence[int]) -> dict[str, Any]:
    """Return the wavelength grid and spectra from local data, Seiza packs, or ESA."""
    ...

def gaia_dr4_catalog_cone(
    path: str | Path, ra: float, dec: float, radius_deg: float, max_mag: float = 20.0, *, fetch_xp: bool = False
) -> dict[str, Any]:
    """Return the cone and its stars, optionally filling XP from Seiza packs and ESA."""
    ...
def gaia_photometry_catalog_cone(
    path: str | Path,
    ra: float,
    dec: float,
    radius_deg: float,
    max_mag: float = 15.0,
) -> list[dict[str, float | None]]: ...
def gaia_spectra_catalog(
    path: str | Path, wcs: Wcs, width: int, height: int
) -> list[XpSpectrum]: ...
def gaia_black_body_temperature(bp_rp: float) -> float: ...
def read_photo_metadata(
    path: str | Path, width: int | None = None, height: int | None = None
) -> dict[str, Any]: ...
def calibrate_color(
    image: npt.NDArray[np.float32],
    wcs: Wcs,
    gaia: Sequence[Mapping[str, float | None]],
    *,
    epoch: float | None = None,
    white_bp_rp: float = ...,
    fit_bp_rp_range: tuple[float, float] = (0.0, 1.8),
    aperture_radius: float | None = None,
    rejection_sigma: float = 3.0,
    minimum_stars: int = 20,
    neutralize_background: bool = True,
    calibrator_max_g: float | None = None,
    spectral: SpectralModel | None = None,
) -> ColorCalibration: ...

class ColorCalibrationOutcome:
    status: str
    reason: str | None
    detail: str | None
    calibration: ColorCalibration | None

class CalibratedStretch:
    image: npt.NDArray[np.float32]
    calibration: ColorCalibrationOutcome
    stretch_plans: list[dict[str, Any]]
    linked_stages: list[int]

def calibrate_color_image(
    image: npt.NDArray[np.float32],
    wcs: Wcs | None = None,
    *,
    gaia: Sequence[Mapping[str, float | None]] | None = None,
    catalog: str | Path | None = None,
    epoch: float | None = None,
    white_bp_rp: float = ...,
    fit_bp_rp_range: tuple[float, float] = (0.0, 1.8),
    aperture_radius: float | None = None,
    rejection_sigma: float = 3.0,
    minimum_stars: int = 20,
    neutralize_background: bool = True,
    calibrator_max_g: float | None = None,
    spectral: SpectralModel | None = None,
) -> tuple[npt.NDArray[np.float32], ColorCalibrationOutcome]: ...
def calibrate_and_stretch(
    image: npt.NDArray[np.float32],
    wcs: Wcs | None = None,
    *,
    stretch: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    clipped: npt.NDArray[np.float32] | None = None,
    gaia: Sequence[Mapping[str, float | None]] | None = None,
    catalog: str | Path | None = None,
    epoch: float | None = None,
    white_bp_rp: float = ...,
    fit_bp_rp_range: tuple[float, float] = (0.0, 1.8),
    aperture_radius: float | None = None,
    rejection_sigma: float = 3.0,
    minimum_stars: int = 20,
    neutralize_background: bool = True,
    calibrator_max_g: float | None = None,
    spectral: SpectralModel | None = None,
) -> CalibratedStretch: ...
def neutralize_clipped(
    image: npt.NDArray[np.float32], clipped: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]: ...

# JPEG files of finished pictures. A picture is a (height, width, 3) float32
# array; `profile` is the bytes of an ICC profile to embed.
def save_jpeg(
    path: str | Path,
    image: npt.NDArray[np.float32],
    quality: int = 95,
    profile: bytes | None = None,
) -> None: ...
def save_gain_map_jpeg(
    path: str | Path,
    image: npt.NDArray[np.float32],
    quality: int = 95,
    map_quality: int = 90,
    profile: bytes | None = None,
) -> float: ...
def srgb_encode(linear: float) -> float: ...
def srgb_decode(signal: float) -> float: ...

# Flat sessions and their dust. Planes are 2-D float32 arrays; results are
# dicts of the core's own JSON, as the C ABI's seiza_flat_* and seiza_dust_*
# calls return it; options are a dict of DustOptions fields.
def flat_bin_factor(width: int, height: int, cfa: bool = False) -> int: ...
def flat_bin_frame(image: npt.NDArray[np.float32], factor: int) -> npt.NDArray[np.float32]: ...
def flat_build_response(
    planes: Sequence[npt.NDArray[np.float32]], bin: int
) -> dict[str, Any] | None: ...
def flat_compare(
    earlier: npt.NDArray[np.float32],
    later: npt.NDArray[np.float32],
    bin: int,
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None: ...
def flat_change_map(
    before: npt.NDArray[np.float32], after: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32] | None: ...
def flat_response_without_pedestal(
    plane: npt.NDArray[np.float32], level: float, pedestal: float,
) -> npt.NDArray[np.float32]: ...
def flat_evidence_change_map(
    before: npt.NDArray[np.float32], after: npt.NDArray[np.float32],
    changes: Sequence[Mapping[str, Any]] | None = None, bin: int = 1,
) -> npt.NDArray[np.float32] | None: ...
def flat_apply_change_map(
    image: npt.NDArray[np.float32], map: npt.NDArray[np.float32], bin: int, divide: bool
) -> None: ...
def flat_lights_background(
    planes: Sequence[npt.NDArray[np.float32]], pedestal: float, bin: int
) -> npt.NDArray[np.float32] | None: ...
def flat_fit_change(
    background: npt.NDArray[np.float32],
    reference: npt.NDArray[np.float32],
    map: npt.NDArray[np.float32],
    reference_side: str,
) -> dict[str, Any]: ...
def flat_combine_verdicts(verdicts: Sequence[str]) -> str: ...
def flat_choose_response(
    background: npt.NDArray[np.float32],
    candidates: Sequence[npt.NDArray[np.float32]],
    alike: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]: ...
def flat_encode_plane(plane: npt.NDArray[np.float32]) -> bytes: ...
def flat_decode_plane(data: bytes) -> npt.NDArray[np.float32] | None: ...
def dust_find(
    plane: npt.NDArray[np.float32], bin: int, options: Mapping[str, Any] | None = None
) -> dict[str, Any] | None: ...
def dust_find_session(
    planes: Sequence[npt.NDArray[np.float32]],
    bin: int,
    pedestal: float,
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None: ...
def dust_frame(
    frame: npt.NDArray[np.float32],
    pedestal: float,
    session: Mapping[str, Any],
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None: ...
def dust_find_changes(
    earlier: npt.NDArray[np.float32],
    later: npt.NDArray[np.float32],
    bin: int,
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None: ...
def dust_match_features(
    earlier: Sequence[Mapping[str, Any]],
    later: Sequence[Mapping[str, Any]],
    options: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]: ...

# Constellation stick figures (Constellation Lines, Marc van der Sluys, CC BY
# 4.0): anything that shows them must carry the returned "attribution".
def constellation_figures() -> dict[str, Any]: ...
def project_constellations(wcs: Wcs, width: int, height: int) -> dict[str, Any]: ...

def blend_emission_rgb(
    broadband: npt.NDArray[np.float32], residuals: Sequence[npt.NDArray[np.float32]],
    lines: Sequence[Mapping[str, Any]], *, negative: str = "preserve",
) -> npt.NDArray[np.float32]:
    """Add line residuals in empirical reference units; preserve signed data."""
    ...

def blend_display_structure(
    narrowband: npt.NDArray[np.float32], broadband: npt.NDArray[np.float32], amount: float,
) -> npt.NDArray[np.float32]:
    """Blend matching starless display structures before restoring stars."""
    ...

def add_rgb_contribution(base: npt.NDArray[np.float32], contribution: npt.NDArray[np.float32], *, gains: tuple[float, float, float] = ...) -> npt.NDArray[np.float32]: ...


def reduce_green_excess(image: npt.NDArray[np.float32], amount: float) -> npt.NDArray[np.float32]:
    """Return bounded display RGB with excess green reduced before star restoration."""
    ...


def solve_emission_flux(
    residuals: Sequence[npt.NDArray[np.float32]], plans: Sequence[Mapping[str, Any]],
    calibration: Mapping[str, Any],
) -> tuple[list[npt.NDArray[np.float32]], dict[str, Any]]:
    """Solve exact calibrated NB-minus-reference responses; signed flux and covariance report."""
    ...


def screen_rgb_stars_reduced(
    nebula: npt.NDArray[np.float32], original: npt.NDArray[np.float32],
    starless: npt.NDArray[np.float32], reduction: float,
) -> npt.NDArray[np.float32]:
    """Screen an RGB star layer with each star drawn smaller; inputs unchanged."""
    ...


def split_rgb(
    image: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """The red, green and blue planes of a linear one-shot-color stack, each a mono array."""
    ...


def unmix_lines(
    image: npt.NDArray[np.float32],
    responses: Sequence[Mapping[str, float]],
    *,
    noise: tuple[float, float, float] | None = None,
    sky: tuple[float, float, float] | None = None,
) -> tuple[list[npt.NDArray[np.float32]], dict[str, Any]]:
    """Separate the emission lines a dual-band filter passes from a linear one-shot-color stack."""
    ...


def stretch_rgb_stars(original: npt.NDArray[np.float32], starless: npt.NDArray[np.float32], amount: float = 5.0) -> npt.NDArray[np.float32]:
    """Extract a LINEAR RGB residual, normalize once, and apply a rational star tone [0,8]."""
    ...


def compose_comet(
    comet: npt.NDArray[np.float32],
    comet_starless: npt.NDArray[np.float32],
    star_layer: npt.NDArray[np.float32],
    *,
    nucleus: tuple[float, float],
    path: Sequence[tuple[float, float]] = ...,
    head_radius: float | None = None,
    path_radius: float | None = None,
) -> npt.NDArray[np.float32]:
    """Put a linear starless comet stack under the linear stars of a star stack."""
    ...


def screen_rgb_star_layer(nebula: npt.NDArray[np.float32], stars: npt.NDArray[np.float32], reduction: float = 0.0) -> npt.NDArray[np.float32]:
    """Screen display stars over a display nebula, optionally reducing stars [0,1]."""
    ...

# The calibration library's native API (seiza_calibration::library), as
# Rust hosts hold it. Records are dicts of the types below.
class CalibrationRules:
    """The settings in force: the server's layer and each rig's, checked
    the way a settings panel saves them."""
    def __init__(
        self,
        global_settings: Mapping[str, Any] | None = None,
        rigs: Mapping[str, CalibrationRigLayer] | None = None,
    ) -> None: ...
    def for_rig(self, rig_uuid: str) -> CalibrationRigRules: ...
    def for_light(self, light: CalibrationLight) -> CalibrationRigRules: ...
    def global_rules(self) -> CalibrationRigRules: ...
    def rig_sets(self, rig_uuid: str, key: str) -> bool: ...
    def grades_differ(self, other: CalibrationRules) -> bool: ...
    @property
    def digest(self) -> str | None: ...
    @property
    def global_values(self) -> dict[str, Any]: ...
    @property
    def rigs(self) -> dict[str, CalibrationRigLayer]: ...

class CalibrationRigRules:
    """Every setting resolved for one rig: its own, else the server's, else the default."""
    @property
    def rig(self) -> dict[str, str] | None: ...
    def value(self, key: str) -> Any: ...
    def source(self, key: str) -> Literal["default", "global", "rig"]: ...
    def set_by(self, key: str) -> Literal["global", "rig"] | None: ...
    def mode(self, key: str) -> Literal["flag", "advisory", "off"]: ...
    def notes(self) -> list[dict[str, Any]]: ...
    def tolerances(self) -> CalibrationTolerances: ...
    def admits_sensor(self, light: CalibrationLight, frame: CalibrationFrame) -> bool: ...
    def coherence_tolerances(self) -> CalibrationTolerances: ...
    def grouping_limits(self) -> dict[str, Any]: ...
    @property
    def matching_digest(self) -> str | None: ...

def calibration_settings_schema() -> list[dict[str, Any]]: ...
def calibration_setting_check(key: str, value: Any) -> CalibrationSettingCheck: ...

class CalibrationNights:
    """Where each frame's night begins; with frames and rules, each rig's
    night_zone setting in force over its frames."""
    def __init__(
        self,
        boundaries: Sequence[CalibrationNightBoundary] | None = None, *,
        frames: Sequence[CalibrationFrame] | None = None,
        rules: CalibrationRules | None = None,
    ) -> None: ...
    def boundary(self, rig_uuid: str, frame_uuid: str) -> int: ...
    def night_of_frame(self, rig_uuid: str, frame_uuid: str, at: int) -> str: ...
    def boundaries(self) -> list[CalibrationNightBoundary]: ...

class CalibrationGrades:
    """Fresh grades by frame UUID, from CalibrationQuality.regrade."""
    def __len__(self) -> int: ...
    def get(self, frame_uuid: str) -> CalibrationJudged | None: ...
    def to_dict(self) -> dict[str, CalibrationJudged]: ...

class CalibrationQuality:
    """The stored quality of a library's frames, by frame."""
    def __init__(self, records: Sequence[CalibrationQualityRecord] | None = None) -> None: ...
    def get(self, frame_uuid: str) -> CalibrationQualityRecord | None: ...
    def regrade(self, frames: Sequence[CalibrationFrame], rules: CalibrationRules, nights: CalibrationNights) -> CalibrationGrades: ...
    def kept_out(self, frame: CalibrationFrame, judged: CalibrationGrades | None = None) -> str | None: ...
    def keep_out(self, frames: Sequence[CalibrationFrame], judged: CalibrationGrades | None = None) -> list[CalibrationFrame]: ...
    def measurement_state(self, frame: CalibrationFrame) -> Literal["external", "unmeasured", "stale", "current", "failed"]: ...
    def judged(self, frame: CalibrationFrame) -> bool: ...

class FlatGroups:
    """A measured flat grouping book, built from stored rows (docs/flat-groups.md)."""
    def __init__(self, request: Mapping[str, Any]) -> None: ...
    @property
    def imaging(self) -> list[dict[str, Any]]: ...
    @property
    def sessions(self) -> list[dict[str, Any]]: ...
    @property
    def families(self) -> list[dict[str, Any]]: ...
    @property
    def boundaries(self) -> list[dict[str, Any]]: ...
    @property
    def events(self) -> list[dict[str, Any]]: ...
    def limits(self, rig_uuid: str) -> dict[str, Any] | None: ...
    def sessions_in_windows(self) -> list[tuple[int, int, str]]: ...
    def sessions_needing_evidence(self) -> list[tuple[int, int]]: ...
    @property
    def overrides(self) -> list[dict[str, Any]]: ...
    @property
    def outliers(self) -> list[int]: ...
    @property
    def spanning(self) -> list[int]: ...
    @property
    def angle_terms(self) -> dict[str, dict[str, Any]]: ...
    @property
    def epochs(self) -> dict[str, list[dict[str, Any]]]: ...
    def pairs_to_compare(self) -> list[tuple[int, int]]: ...
    def place_light(self, light: Mapping[str, Any]) -> dict[str, Any]: ...

class CalibrationLibrary:
    """Every frame of a library, held once so many lights select against it."""
    def __init__(
        self,
        frames: Sequence[CalibrationFrame], *,
        groups: FlatGroups | None = None,
        available_responses: Sequence[str] = (),
        rules: CalibrationRules | None = None,
    ) -> None: ...
    def check_limits(self, rules: CalibrationRules) -> None: ...
    @property
    def frames(self) -> list[CalibrationFrame]: ...
    @property
    def groups(self) -> FlatGroups: ...
    def select(
        self, light: CalibrationLight, rules: CalibrationRigRules, *,
        flat_association: CalibrationAssociation = "automatic",
        dark_association: CalibrationAssociation = "automatic",
    ) -> CalibrationSelection: ...
    def check_associations(
        self, rules: CalibrationRules, *,
        flat_association: CalibrationAssociation = "automatic",
        dark_association: CalibrationAssociation = "automatic",
    ) -> None: ...
    def flat_family_compatible(self, light: CalibrationLight, rules: CalibrationRigRules) -> list[int]: ...
    def light_choices(self, light: CalibrationLight, rules: CalibrationRigRules) -> dict[str, Any]: ...

class CalibrationSelection:
    """The frames one light matched, per kind, nearest first, and why."""
    def __init__(
        self, frames: Sequence[CalibrationFrame], rules: CalibrationRigRules, *,
        flat_association: CalibrationAssociation = "automatic",
        dark_association: CalibrationAssociation = "automatic",
        flat_basis: Mapping[str, Any] | None = None,
        flat_family: Mapping[str, Any] | None = None,
        flat_held_back: Sequence[str] = (),
    ) -> None: ...
    @property
    def bias(self) -> list[CalibrationFrame]: ...
    @property
    def dark(self) -> list[CalibrationFrame]: ...
    @property
    def dark_flat(self) -> list[CalibrationFrame]: ...
    @property
    def flat(self) -> list[CalibrationFrame]: ...
    @property
    def kept_out(self) -> list[CalibrationFrame]: ...
    @property
    def library(self) -> dict[str, bool]: ...
    @property
    def rules(self) -> CalibrationRigRules: ...
    @property
    def flat_basis(self) -> dict[str, Any]: ...
    @property
    def flat_held_back(self) -> list[str]: ...
    @property
    def flat_family(self) -> dict[str, Any] | None: ...
    @property
    def flat_choices(self) -> list[dict[str, Any]]: ...
    @property
    def one_set(self) -> list[CalibrationKind]: ...
    def match_tolerances(self) -> CalibrationTolerances: ...
    def is_empty(self) -> bool: ...
    def of_kind(self, kind: CalibrationKind) -> list[CalibrationFrame]: ...
    def frames(self) -> list[CalibrationFrame]: ...

class CalibrationSession:
    """The masters one light's selection builds, and how its flat applies."""
    @property
    def key(self) -> str: ...
    @property
    def tolerances(self) -> CalibrationTolerances: ...
    @property
    def recipes(self) -> list[CalibrationMasterRecipe]: ...
    @property
    def application(self) -> CalibrationApplication: ...
    @property
    def flat_stability(self) -> FlatRetryPolicy: ...
    @property
    def flat_held_back(self) -> list[str]: ...
    def recipe(self, kind: CalibrationKind) -> CalibrationMasterRecipe | None: ...
    def record_failure(self, kind: CalibrationKind, reason: str) -> None: ...
    def plan_flat_use(self, lights: Sequence[CalibrationLight], *, without_masters: Literal["fit_pedestal", "force"] = "fit_pedestal") -> None: ...
    def accept_pedestal(self, estimates: Sequence[float], pinned: float | None = None) -> None: ...
    def to_dict(self) -> CalibrationSessionRecord: ...

def calibration_resolve_session(
    selection: CalibrationSelection, quality: CalibrationQuality, *,
    flat_star_masking: bool = False,
    flat_stability: FlatRetryPolicy | None = None,
) -> CalibrationSession: ...

def calibration_coherent_cohort(kind: CalibrationKind, frames: Sequence[CalibrationFrame], rules: CalibrationRigRules) -> CalibrationCohort: ...
def calibration_adopted_master(kind: CalibrationKind, frames: Sequence[CalibrationFrame], rules: CalibrationRigRules, *, held_back: Sequence[str] = ()) -> CalibrationFrame | None: ...
def calibration_dark_level_screening(kind: CalibrationKind, inputs: Sequence[CalibrationFrame], quality: CalibrationQuality) -> bool: ...
def calibration_pedestal_from_fits(estimates: Sequence[float], hint: float | None = None) -> float: ...
def calibration_pedestal_hint(light: CalibrationLight) -> float | None: ...
def calibration_pedestal_sample_lights(paths: Sequence[str | Path]) -> list[str]: ...
def calibration_flat_set_label(frames: Sequence[CalibrationFrame]) -> str: ...
def calibration_describe_finding(finding: Mapping[str, Any], kind: CalibrationKind) -> str: ...
def calibration_family_key(frame: CalibrationFrame, focal: float | None = None) -> str: ...
def calibration_pedestal_moved(kept: float | None, now: float | None) -> bool: ...

class FlatRetry:
    """A flat master's retries, one step at a time."""
    def __init__(
        self, first: FlatAttempt, candidates: Sequence[CalibrationFrame], rules: CalibrationRigRules, *,
        held_back: Sequence[str] = (),
        policy: FlatRetryPolicy | None = None,
        session: CalibrationSession | None = None,
    ) -> None: ...
    def trimmed(self, attempt: FlatAttempt | None = None) -> None: ...
    def alternate(self, attempt: FlatAttempt | None = None) -> None: ...
    def next(self) -> CalibrationFlatRetryDecision: ...

class FlatSessionPlan:
    """One flat session about to be measured: one night of one family."""
    @property
    def session_key(self) -> str: ...
    @property
    def family_key(self) -> str: ...
    @property
    def rig_uuid(self) -> str: ...
    @property
    def night(self) -> str: ...
    @property
    def filter(self) -> str | None: ...
    @property
    def rotation(self) -> float | None: ...
    @property
    def frames(self) -> list[CalibrationFrame]: ...
    def combined(self) -> list[CalibrationFrame]: ...
    def response_key(self) -> str: ...
    def measurable(self) -> bool: ...
    def pending_row(self, pedestal: float | None = None) -> dict[str, Any]: ...
    def measured_row(
        self, pedestal: float | None, read: int, bin: int,
        response: Mapping[str, Any] | None = None,
        unread: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]: ...

def calibration_flat_sessions(frames: Sequence[CalibrationFrame], nights: CalibrationNights, rules: CalibrationRules) -> list[FlatSessionPlan]: ...

class PedestalTable:
    """Bias and dark-flat levels by rig, gain and offset."""
    def __init__(self, frames: Sequence[CalibrationFrame] | None = None, quality: CalibrationQuality | None = None) -> None: ...
    def insert(self, level: CalibrationPedestalLevel) -> None: ...
    def light_pedestal(self, rig_uuid: str, gain: int | None = None, offset: int | None = None) -> float | None: ...
    def flat_pedestal(self, rig_uuid: str, gain: int | None = None, offset: int | None = None, exposure_s: float | None = None) -> float | None: ...
    def for_session(self, plan: FlatSessionPlan) -> float | None: ...

class FamilyRepresentatives:
    @property
    def sessions(self) -> list[int]: ...

class FamilyQuestion:
    """A group of an imaging session's lights the family stage asks."""
    @property
    def session(self) -> int: ...
    @property
    def rig(self) -> str: ...
    @property
    def filter(self) -> str: ...
    @property
    def target(self) -> str: ...
    @property
    def lights(self) -> list[CalibrationEvidenceLight]: ...
    @property
    def candidates(self) -> list[int]: ...
    @property
    def angle(self) -> float: ...
    @property
    def low(self) -> float: ...
    @property
    def high(self) -> float: ...
    @property
    def start(self) -> int: ...
    @property
    def end(self) -> int: ...
    @property
    def key(self) -> str: ...
    @property
    def answered(self) -> bool: ...
    def retention_key(self) -> dict[str, str]: ...
    def representatives(self) -> FamilyRepresentatives | None: ...
    def sample(self) -> list[CalibrationEvidenceLight]: ...
    def decide(
        self, representatives: FamilyRepresentatives,
        binned: Sequence[npt.NDArray[np.float32]],
        planes: Sequence[npt.NDArray[np.float32] | None],
        pedestal: float | None = None,
    ) -> dict[str, Any]: ...
    def row(self, choice: Mapping[str, Any], lights: int) -> dict[str, Any]: ...

def calibration_family_questions(
    library: CalibrationLibrary, rules: CalibrationRules, rig: str,
    lights_of: Callable[[dict[str, Any]], Sequence[CalibrationEvidenceLight]],
    header: Callable[[str], CalibrationLight | None],
) -> list[FamilyQuestion]: ...

class ChangeFilter:
    @property
    def filter(self) -> str: ...
    @property
    def lights(self) -> list[CalibrationEvidenceLight]: ...
    @property
    def reference(self) -> int: ...
    @property
    def reference_side(self) -> Literal["before", "after"]: ...
    @property
    def map(self) -> int: ...
    def map_responses(self) -> tuple[dict[str, Any], dict[str, Any]]: ...
    def change_map(self, before: npt.NDArray[np.float32], after: npt.NDArray[np.float32]) -> npt.NDArray[np.float32] | None: ...
    def fit(
        self, binned: Sequence[npt.NDArray[np.float32]],
        reference: npt.NDArray[np.float32], map: npt.NDArray[np.float32],
        pedestal: float | None = None,
    ) -> dict[str, Any] | None: ...

class ChangeQuestion:
    @property
    def event(self) -> int: ...
    @property
    def session(self) -> int: ...
    @property
    def filters(self) -> list[ChangeFilter]: ...
    def row(self, fits: Sequence[Mapping[str, Any]]) -> dict[str, Any]: ...

def calibration_change_question(groups: FlatGroups, event: int, session: int, lights: Sequence[CalibrationEvidenceLight]) -> ChangeQuestion | None: ...

def master_flat_stability(
    *, master: str,
    inputs: Sequence[FlatStabilityInput],
    bias: str | None = None,
    dark: str | None = None,
    dark_exposure_seconds: float | None = None,
    normalized_full_scale: float | None = None,
    overscan: Overscan | None = None,
) -> FlatSetStability: ...

def master_flat_stability_images(
    master: npt.NDArray[np.float32], inputs: Sequence[npt.NDArray[np.float32]], *,
    bias: npt.NDArray[np.float32] | None = None,
    dark: npt.NDArray[np.float32] | None = None,
    input_metadata: Sequence[FlatStabilityImageMetadata] | None = None,
    bayer: FlatStabilityBayer | None = None,
    dark_exposure_seconds: float | None = None,
    dark_bias_subtracted: bool = False,
) -> FlatSetStability: ...

# Shared calibration types; kept identical to src/library_types.py.
CalibrationAssociation = Literal["automatic", "one_set"]
CalibrationKind = Literal["bias", "dark", "dark_flat", "flat"]
CalibrationRecipeAction = Literal["external", "integrate", "unavailable", "failed", "blocked"]
FlatRetryAction = Literal["publish_first", "try_trimmed", "publish_trimmed", "try_alternate", "publish_alternate", "withhold"]

class CalibrationFrame(TypedDict, total=False):
    id: int
    frame_uuid: Required[str]
    rig_uuid: str
    kind: CalibrationKind
    source_path: str
    source_fingerprint: str
    captured_at: int | None
    telescope: str | None
    camera: str | None
    width: int | None
    height: int | None
    channels: int | None
    binning_x: int | None
    binning_y: int | None
    gain: int | None
    offset: int | None
    readout_mode: int | None
    readout_mode_name: str | None
    is_master: bool
    dark_subtracted: bool
    bayer_pattern: str | None
    exposure_s: float | None
    camera_temp: float | None
    filter: str | None
    focal_length_mm: float | None
    rotation: float | None
    valid_direction: Literal["forward", "backward"] | None
    kept_out: str | None
    source_verified: bool

class CalibrationLight(TypedDict, total=False):
    path: str
    rig_uuid: str
    camera: str | None
    telescope: str | None
    bayer_pattern: str | None
    filter: str | None
    width: int | None
    height: int | None
    channels: int | None
    binning_x: int | None
    binning_y: int | None
    gain: int | None
    offset: int | None
    readout_mode: int | None
    readout_mode_name: str | None
    focal_length_mm: float | None
    rotator_position: float | None
    exposure_s: float | None
    camera_temp: float | None
    timestamp: int | None

class CalibrationRigLayer(TypedDict, total=False):
    name: str | None
    values: Mapping[str, Any]

class CalibrationNightBoundary(TypedDict):
    rig_uuid: str
    frame_uuid: str
    seconds: int

class CalibrationSettingCheck(TypedDict):
    key: str
    valid: bool
    error: str | None
    text: str | None
    default: bool

class CalibrationQualityRecord(TypedDict, total=False):
    frame_uuid: str
    source_fingerprint: str | None
    algorithm_version: int | None
    measurement: Mapping[str, Any] | None
    measure_error: str | None
    grade: Literal["ok", "suspect", "poor"] | None
    reason: str | None
    stray_light: str | None
    override_choice: Literal["use", "exclude"] | None

class CalibrationJudged(TypedDict):
    grade: Literal["ok", "suspect", "poor"]
    code: str | None
    reason: str | None
    findings: list[dict[str, Any]]
    stray_light: str | None

class CalibrationCohort(TypedDict):
    kept: list[CalibrationFrame]
    dropped: list[CalibrationFrame]

class CalibrationEvidenceLight(TypedDict):
    path: str
    at: int
    angle: NotRequired[float | None]
    filter: NotRequired[str]
    target: NotRequired[str]

class CalibrationPedestalLevel(TypedDict):
    rig_uuid: str
    gain: NotRequired[int | None]
    offset: NotRequired[int | None]
    kind: CalibrationKind
    exposure_s: NotRequired[float | None]
    level: float

class FlatRetryPolicy(TypedDict, total=False):
    """All flags default true. enabled controls retry decisions, not measurement."""
    enabled: bool
    trim_unstable: bool
    try_next_session: bool
    retain_unstable: bool

class CalibrationLightRotation(TypedDict):
    basis: Literal["recorded", "measured", "unknown"]
    degrees: NotRequired[float]

class CalibrationTolerances(TypedDict):
    exposure_seconds: float
    exposure_fraction: float
    dark_temperature_c: float
    master_temperature_c: float
    rotation_deg: float
    focal_length_mm: float
    flat_session_seconds: int
    allow_flat_gain_offset_mismatch: NotRequired[bool]
    allow_flat_telescope_mismatch: NotRequired[bool]
    light_rotation: NotRequired[CalibrationLightRotation]

class CalibrationMasterRecipe(TypedDict):
    kind: CalibrationKind
    action: CalibrationRecipeAction
    inputs: list[str]
    dependencies: list[CalibrationKind]
    dropped: list[str]
    coherent_inputs: list[str]
    input_limit: int
    requires_source_verification: bool
    failure: str | None
    exposure_seconds: float | None
    defect_suppression: bool
    flat_star_masking: bool
    dark_level_screening: bool

class CalibrationApplication(TypedDict):
    flat_use: Literal["unavailable", "with_masters", "needs_pedestal_fit", "fitted_pedestal", "forced_without_pedestal", "withheld"]
    pedestal: float | None
    sample_lights: list[str]
    pedestal_hint: float | None

class FileCalibrationSession(TypedDict, total=False):
    bias: str | Path | None
    dark: str | Path | None
    flat: str | Path | None
    dark_exposure_seconds: float | None
    pedestal: float | None
    sky_flat_pedestal_adu: float | None
    normalized_full_scale: float | None
    tolerances: Mapping[str, Any]

class CalibrationSessionRecord(TypedDict):
    key: str
    tolerances: CalibrationTolerances
    recipes: list[CalibrationMasterRecipe]
    application: CalibrationApplication
    flat_stability: FlatRetryPolicy
    flat_held_back: list[str]

class FlatAttempt(TypedDict, total=False):
    used: Required[Sequence[str]]
    disagreement: Sequence[int]
    drift_threshold: int
    feature_pixels: int
    memo: bool
    label: str | None

class CalibrationFlatRetryDecision(TypedDict):
    action: FlatRetryAction
    inputs: list[str]
    rebuild_first: bool
    note: str | None

class FlatStabilityInput(TypedDict):
    path: str
    exposure_seconds: NotRequired[float | None]
    skipped: NotRequired[bool]

class FlatStabilityRequest(TypedDict):
    master: str
    inputs: Sequence[FlatStabilityInput]
    bias: NotRequired[str | None]
    dark: NotRequired[str | None]
    dark_exposure_seconds: NotRequired[float | None]
    normalized_full_scale: NotRequired[float | None]

class FlatSetStability(TypedDict):
    algorithm_version: int
    errors: list[list[int | str]]
    feature_pixels: int
    drift_threshold: int
    disagreement: list[int]

class FlatStabilityBayer(TypedDict):
    pattern: Literal["RGGB", "BGGR", "GRBG", "GBRG"]
    x_offset: NotRequired[int]
    y_offset: NotRequired[int]

class FlatStabilityImageMetadata(TypedDict, total=False):
    exposure_seconds: float | None
    bayer: FlatStabilityBayer | None
    skipped: bool


def stack_collection_html(report: Mapping[str, Any]) -> str: ...


def prepare_stack_report(report: Mapping[str, Any] | None = None, *, level: str = "cheap", inputs: Sequence[Union[str, Path]] = ()) -> dict[str, Any] | None:
    """none skips reporting; cheap uses retained data; rich rereads sources for analysis."""
    ...


class CalibrationFiles:
    """File-backed graded calibration, shared by desktop and CLI hosts.

    Native report records use snake_case. Analyze makes no masters; prepare
    revalidates review_key before publishing dependencies and corrected flats.
    Call verify immediately before stacking. File grants/cache lifecycle remain
    the host's responsibility. Database clients may use CalibrationLibrary's
    individual native stages and their own caches instead.
    """
    def __init__(
        self, lights: Sequence[str | Path], cache: str | Path, *,
        library: str | Path | None = None,
        provided: Sequence[str | Path] | None = None,
        rules: CalibrationRules | None = None,
        incomplete: Literal["stop", "keep", "exclude"] = "stop",
        flat_association: Literal["automatic", "one_set"] = "automatic",
        dark_association: Literal["automatic", "one_set"] = "automatic",
        flat_star_masking: bool = False,
        flat_stability: Mapping[str, Any] | None = None,
        choices: Sequence[Mapping[str, Any]] | None = None,
        group_overrides: Sequence[Mapping[str, Any]] | None = None,
        light_choices: Sequence[Mapping[str, Any]] | None = None,
    ) -> None: ...
    def analyze(
        self, *, cancel: Callable[[], bool] | None = None,
        progress: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]: ...
    def prepare(
        self, review_key: str, *, cancel: Callable[[], bool] | None = None,
        progress: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]: ...
    @staticmethod
    def verify(sources: Sequence[Mapping[str, Any]]) -> None: ...

def detect_frame(
    image: npt.NDArray[np.float32], wcs: Wcs, jd: float, *, sigma: float = 4.0
) -> dict[str, Any]: ...
def flag_transients(
    frames: Sequence[Mapping[str, Any]], *,
    reference: Sequence[Sequence[float]] | None = None,
    catalog_path: str | Path | None = None,
    radius_arcsec: float = 1.5, min_frames: int = 4,
    max_speed: float = 600.0, catalog_radius_arcsec: float = 10.0,
) -> list[dict[str, Any]]: ...
