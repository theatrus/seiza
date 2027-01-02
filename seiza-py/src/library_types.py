"""Typed calibration records: the values the native classes take and give.

These are ordinary dictionaries at runtime; validation remains in Seiza core.
Optional fields use the core's documented defaults.
"""
from pathlib import Path
from typing import Any, Literal, Mapping, NotRequired, Required, Sequence, TypedDict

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

class GaiaXpColor(TypedDict):
    xyz: list[float]
    xyz_error_upper_bound: list[float] | None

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

_calibration_exports = [
    "GaiaXpColor",
    'SensorRegion',
    'Overscan',
    'CometPosition',
    'CometTrack',
    'SpectralPassband',
    'XpSpectrum',
    'SpectralModel',
    'CalibrationAssociation',
    'CalibrationKind',
    'CalibrationRecipeAction',
    'FlatRetryAction',
    'CalibrationFrame',
    'CalibrationLight',
    'CalibrationRigLayer',
    'CalibrationNightBoundary',
    'CalibrationSettingCheck',
    'CalibrationQualityRecord',
    'CalibrationJudged',
    'CalibrationCohort',
    'CalibrationEvidenceLight',
    'CalibrationPedestalLevel',
    'FlatRetryPolicy',
    'CalibrationLightRotation',
    'CalibrationTolerances',
    'CalibrationMasterRecipe',
    'CalibrationApplication',
    'FileCalibrationSession',
    'CalibrationSessionRecord',
    'FlatAttempt',
    'CalibrationFlatRetryDecision',
    'FlatStabilityInput',
    'FlatStabilityRequest',
    'FlatSetStability',
    'FlatStabilityBayer',
    'FlatStabilityImageMetadata',
    'DrizzleBayerLayout',
    'DrizzleSourceFrame',
    'DrizzleRegion',
    'DrizzleOptionsRecord',
    'DrizzleCandidateRecord',
    'DrizzleEvaluationReport',
    'DrizzleEvaluationMemory',
    'DrizzleFrameMeasure',
    'DrizzleChannelPhases',
    'DrizzleChannelCoverage',
    'DrizzleCandidateCoverage',
    'DrizzleRegionGeometry',
    'DrizzleGeometry',
]
