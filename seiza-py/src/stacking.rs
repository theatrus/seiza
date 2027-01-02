use crate::arrays::{image_array, linear_image, u32_array};
use numpy::{PyArrayDyn, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use seiza_stacking::{
    BatchStackOptions, CalibrationMasters, CancelSignal, DarkLevelScreening,
    DefectDetectionOptions, DefectMap, DeltaSigmaOptions, Demosaic, DrizzleOptions, DrizzleResult,
    FitsFrame, FlatStarMaskingOptions, FlatStarMaskingStatistics, FrameAcceptanceCriteria,
    FrameDisposition, FrameWeighting, GpuOptions, ImpulseFilterOptions, LinearImage,
    LinearMatchError, LinearMatchOptions, LiveStacker, MasterBuildOptions, MasterDark,
    MasterFrameKind, MasterRejectionOptions, NormalizationMode, PipelineOptions, PipelineReport,
    RegistrationModel, RejectionMode, SnrSample, StackOptions, StackSnapshot,
    build_master_from_fits, build_master_from_fits_with_scratch, checkpoint_depths, path_identity,
    paths_refer_to_same_file, write_drizzle_fits_f32, write_fits_f32, write_master_fits_f32,
    write_stack_export_fits_f32,
};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pyo3::create_exception!(
    seiza,
    StackError,
    PyRuntimeError,
    "Calibration, registration, or stacking failed."
);

pub(crate) fn stack_error(error: seiza_stacking::Error) -> PyErr {
    StackError::new_err(error.to_string())
}

/// Lights and calibration masters for one filter in a joint mosaic plan.
#[pyclass(skip_from_py_object, frozen, name = "CanvasChannel", module = "seiza")]
struct PyCanvasChannel {
    inner: seiza_stacking::CanvasChannel,
}

#[pymethods]
impl PyCanvasChannel {
    #[new]
    #[pyo3(signature = (paths, *, bias=None, dark=None, flat=None, dark_exposure_seconds=None))]
    fn new(
        paths: Vec<PathBuf>,
        bias: Option<PathBuf>,
        dark: Option<PathBuf>,
        flat: Option<PathBuf>,
        dark_exposure_seconds: Option<f64>,
    ) -> Self {
        Self {
            inner: seiza_stacking::CanvasChannel {
                paths,
                bias,
                dark,
                flat,
                dark_exposure_seconds,
            },
        }
    }
    #[getter]
    fn paths(&self) -> Vec<PathBuf> {
        self.inner.paths.clone()
    }
    #[getter]
    fn bias(&self) -> Option<PathBuf> {
        self.inner.bias.clone()
    }
    #[getter]
    fn dark(&self) -> Option<PathBuf> {
        self.inner.dark.clone()
    }
    #[getter]
    fn flat(&self) -> Option<PathBuf> {
        self.inner.flat.clone()
    }
    #[getter]
    fn dark_exposure_seconds(&self) -> Option<f64> {
        self.inner.dark_exposure_seconds
    }
}

/// What one pipelined run did.
#[pyclass(skip_from_py_object, frozen, name = "PipelineReport", module = "seiza")]
#[derive(Clone, Copy)]
pub(crate) struct PyPipelineReport {
    /// Frames the accumulator took.
    #[pyo3(get)]
    integrated: usize,
    /// Frames an admission gate turned away.
    #[pyo3(get)]
    rejected: usize,
    /// Paths that could not be read, or repeated one already stacked.
    #[pyo3(get)]
    failed: usize,
}

#[pymethods]
impl PyPipelineReport {
    fn __repr__(&self) -> String {
        format!(
            "PipelineReport(integrated={}, rejected={}, failed={})",
            self.integrated, self.rejected, self.failed
        )
    }
}

impl PyPipelineReport {
    fn from_rust(report: PipelineReport) -> Self {
        Self {
            integrated: report.integrated,
            rejected: report.rejected,
            failed: report.failed,
        }
    }
}

/// A sensor's defective pixels, repaired in every light from their
/// same-colour neighbours after calibration and before debayering when
/// given to :class:`StackOptions`. Pixels are raw-frame indices
/// ``y * width + x``, ascending; a frame of another size is left as it is.
#[pyclass(skip_from_py_object, frozen, name = "DefectMap", module = "seiza")]
#[derive(Clone)]
pub(crate) struct PyDefectMap {
    inner: DefectMap,
}

#[pymethods]
impl PyDefectMap {
    /// A map of the given pixels, in any order, for a sensor whose defects
    /// are known another way.
    #[new]
    fn new(width: usize, height: usize, pixels: Vec<u32>) -> PyResult<Self> {
        DefectMap::new(width, height, pixels)
            .map(|inner| Self { inner })
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Raw frame width the map describes.
    #[getter]
    fn width(&self) -> usize {
        self.inner.width()
    }

    /// Raw frame height the map describes.
    #[getter]
    fn height(&self) -> usize {
        self.inner.height()
    }

    /// Lights the map was learned from; zero for a map given directly.
    #[getter]
    fn frames(&self) -> u32 {
        self.inner.frames()
    }

    /// Defective pixels, as ascending raw-frame indices ``y * width + x``.
    #[getter]
    fn pixels(&self) -> Vec<u32> {
        self.inner.pixels().to_vec()
    }

    /// Each pixel's steady excess over its neighbours, subtracted from every
    /// light (scaled to its exposure) as a dark would subtract it, or zero
    /// where the neighbours' median replaces the pixel; empty when every
    /// pixel takes the median.
    #[getter]
    fn excess(&self) -> Vec<f32> {
        self.inner.excess().to_vec()
    }

    /// The exposure, in seconds, the excess was learned at, or None.
    #[getter]
    fn exposure_seconds(&self) -> Option<f64> {
        self.inner.exposure_seconds()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "DefectMap(width={}, height={}, frames={}, pixels={})",
            self.inner.width(),
            self.inner.height(),
            self.inner.frames(),
            self.inner.len()
        )
    }
}

/// Which of stacking's passes may run on the GPU, in a build with one, and
/// how: give it as ``gpu`` to :class:`StackOptions`, :func:`detect_defects`
/// or :func:`integrate_registered_frames`. Every pass may by default;
/// ``enabled=False`` keeps them all on the CPU. The GPU works in single
/// precision, so its results differ from the CPU's by rounding.
#[pyclass(from_py_object, frozen, eq, name = "GpuOptions", module = "seiza")]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct PyGpuOptions {
    inner: GpuOptions,
}

impl PyGpuOptions {
    pub(crate) fn or_default(options: Option<Self>) -> GpuOptions {
        options.map_or_else(GpuOptions::default, |options| options.inner)
    }
}

#[pymethods]
impl PyGpuOptions {
    #[new]
    #[pyo3(signature = (
        *,
        enabled=true,
        defects=true,
        debayer=true,
        detection=true,
        resampling=true,
        accumulator=true,
        integration=true,
        concurrency=3,
        memory_bytes=None,
        trace=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        enabled: bool,
        defects: bool,
        debayer: bool,
        detection: bool,
        resampling: bool,
        accumulator: bool,
        integration: bool,
        concurrency: usize,
        memory_bytes: Option<u64>,
        trace: bool,
    ) -> PyResult<Self> {
        if concurrency == 0 {
            return Err(PyValueError::new_err("concurrency must be at least 1"));
        }
        if memory_bytes == Some(0) {
            return Err(PyValueError::new_err("memory_bytes must be more than zero"));
        }
        Ok(Self {
            inner: GpuOptions {
                enabled,
                defects,
                debayer,
                detection,
                resampling,
                accumulator,
                integration,
                concurrency,
                memory_bytes,
                trace,
            },
        })
    }

    /// Whether to use the GPU at all.
    #[getter]
    fn enabled(&self) -> bool {
        self.inner.enabled
    }

    /// Screen each light for the samples defect learning examines.
    #[getter]
    fn defects(&self) -> bool {
        self.inner.defects
    }

    /// Debayer a Bayer frame's interior by VNG.
    #[getter]
    fn debayer(&self) -> bool {
        self.inner.debayer
    }

    /// Detect each frame's stars.
    #[getter]
    fn detection(&self) -> bool {
        self.inner.detection
    }

    /// Resample each frame, and its clip mask, onto the reference grid.
    #[getter]
    fn resampling(&self) -> bool {
        self.inner.resampling
    }

    /// Hold a live stack's accumulator, and admit each frame there.
    #[getter]
    fn accumulator(&self) -> bool {
        self.inner.accumulator
    }

    /// Run the rejection passes of reintegration and of
    /// :func:`integrate_registered_frames`.
    #[getter]
    fn integration(&self) -> bool {
        self.inner.integration
    }

    /// Frame calls the GPU takes at once; the rest wait without holding its
    /// memory.
    #[getter]
    fn concurrency(&self) -> usize {
        self.inner.concurrency
    }

    /// Bytes of device memory to plan the GPU's work in, or ``None`` for
    /// what the device has.
    #[getter]
    fn memory_bytes(&self) -> Option<u64> {
        self.inner.memory_bytes
    }

    /// Print each GPU call's stages and their times to stderr.
    #[getter]
    fn trace(&self) -> bool {
        self.inner.trace
    }

    fn __repr__(&self) -> String {
        let GpuOptions {
            enabled,
            defects,
            debayer,
            detection,
            resampling,
            accumulator,
            integration,
            concurrency,
            memory_bytes,
            trace,
        } = self.inner;
        let python = |value: bool| if value { "True" } else { "False" };
        format!(
            "GpuOptions(enabled={}, defects={}, debayer={}, detection={}, resampling={}, \
             accumulator={}, integration={}, concurrency={concurrency}, memory_bytes={}, \
             trace={})",
            python(enabled),
            python(defects),
            python(debayer),
            python(detection),
            python(resampling),
            python(accumulator),
            python(integration),
            memory_bytes.map_or("None".into(), |bytes| bytes.to_string()),
            python(trace),
        )
    }
}

#[pyclass(skip_from_py_object, frozen, name = "StackOptions", module = "seiza")]
#[derive(Clone, Default)]
pub(crate) struct PyStackOptions {
    inner: StackOptions,
    /// The ``minimum_overlap`` the caller set, if any.
    minimum_overlap: Option<f32>,
}

impl PyStackOptions {
    /// These options for an expanded canvas: unless the caller set a
    /// ``minimum_overlap``, a frame joins sharing
    /// [`FrameAcceptanceCriteria::EXPANDED_MINIMUM_OVERLAP_FRACTION`] of its
    /// footprint with the canvas, as with the CLI's `--reference expand`.
    fn expanding(&self) -> StackOptions {
        let mut options = self.inner.clone();
        if self.minimum_overlap.is_none() {
            options.acceptance.minimum_overlap_fraction =
                FrameAcceptanceCriteria::EXPANDED_MINIMUM_OVERLAP_FRACTION;
        }
        options
    }
}

#[pymethods]
impl PyStackOptions {
    #[new]
    #[pyo3(signature = (
        *,
        normalization="global",
        local_tile_size=256,
        rejection="delta-sigma",
        sigma_low=3.0,
        sigma_high=3.0,
        rejection_warmup=5,
        rejection_minimum_sigma=1.0e-6,
        detection_sigma=4.0,
        maximum_stars=200,
        triangle_stars=24,
        descriptor_tolerance=0.015,
        scale_tolerance=0.08,
        match_tolerance_pixels=2.5,
        maximum_drift_pixels=256.0,
        maximum_drift_fraction=0.15,
        minimum_matches=6,
        maximum_candidates=384,
        maximum_registration_rms=2.0,
        maximum_scale_deviation=0.04,
        maximum_rotation_degrees=10.0,
        minimum_overlap=None,
        minimum_normalization_gain=0.25,
        maximum_normalization_gain=4.0,
        minimum_integrated_fraction=0.50,
        demosaic="vng",
        match_tolerances=None,
        registration_model="quadratic",
        weighting="equal",
        defects=None,
        bin_factor=1,
        gpu=None,
        interpolation="bilinear",
        track_clipping=true,
        match_mosaic_backgrounds=false,
        correct_mosaic_gradient=false,
        comet=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        normalization: &str,
        local_tile_size: usize,
        rejection: &str,
        sigma_low: f32,
        sigma_high: f32,
        rejection_warmup: u32,
        rejection_minimum_sigma: f32,
        detection_sigma: f32,
        maximum_stars: usize,
        triangle_stars: usize,
        descriptor_tolerance: f64,
        scale_tolerance: f64,
        match_tolerance_pixels: f64,
        maximum_drift_pixels: f64,
        maximum_drift_fraction: f64,
        minimum_matches: usize,
        maximum_candidates: usize,
        maximum_registration_rms: f64,
        maximum_scale_deviation: f64,
        maximum_rotation_degrees: f64,
        minimum_overlap: Option<f32>,
        minimum_normalization_gain: f32,
        maximum_normalization_gain: f32,
        minimum_integrated_fraction: f32,
        demosaic: &str,
        match_tolerances: Option<crate::calibration::PyMatchTolerances>,
        registration_model: &str,
        weighting: &str,
        defects: Option<PyRef<'_, PyDefectMap>>,
        bin_factor: u32,
        gpu: Option<PyGpuOptions>,
        interpolation: &str,
        track_clipping: bool,
        match_mosaic_backgrounds: bool,
        correct_mosaic_gradient: bool,
        comet: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let interpolation = match interpolation {
            "bilinear" => seiza_stacking::Interpolation::Bilinear,
            "lanczos3" => seiza_stacking::Interpolation::Lanczos3,
            value => {
                return Err(PyValueError::new_err(format!(
                    "interpolation must be 'bilinear' or 'lanczos3', not {value:?}"
                )));
            }
        };
        let weighting = match weighting {
            "equal" => FrameWeighting::Equal,
            "inverse-noise-variance" | "inverse_noise_variance" => {
                FrameWeighting::inverse_noise_variance()
            }
            value => {
                return Err(PyValueError::new_err(format!(
                    "weighting must be 'equal' or 'inverse-noise-variance', not {value:?}"
                )));
            }
        };
        let registration_model = match registration_model {
            "similarity" => RegistrationModel::Similarity,
            "affine" => RegistrationModel::Affine,
            "quadratic" => RegistrationModel::Quadratic,
            value => {
                return Err(PyValueError::new_err(format!(
                    "registration_model must be 'similarity', 'affine', or 'quadratic', \
                     not {value:?}"
                )));
            }
        };
        let demosaic = match demosaic {
            "vng" => Demosaic::Vng,
            "mhc" => Demosaic::Mhc,
            "bilinear" => Demosaic::Bilinear,
            "superpixel" => Demosaic::Superpixel,
            value => {
                return Err(PyValueError::new_err(format!(
                    "demosaic must be 'vng', 'mhc', 'bilinear', or 'superpixel', not {value:?}"
                )));
            }
        };
        let normalization = match normalization {
            "none" => NormalizationMode::None,
            "global" => NormalizationMode::Global,
            "local" => NormalizationMode::Local {
                tile_size: local_tile_size,
            },
            "local-background" | "local_background" => NormalizationMode::LocalBackground {
                tile_size: local_tile_size,
            },
            value => {
                return Err(PyValueError::new_err(format!(
                    "normalization must be 'none', 'global', 'local', or 'local-background', \
                     not {value:?}"
                )));
            }
        };
        let rejection = match rejection {
            "none" => RejectionMode::None,
            "delta-sigma" | "delta_sigma" => RejectionMode::DeltaSigma(DeltaSigmaOptions {
                low_sigma: sigma_low,
                high_sigma: sigma_high,
                warmup_samples: rejection_warmup,
                minimum_sigma: rejection_minimum_sigma,
            }),
            value => {
                return Err(PyValueError::new_err(format!(
                    "rejection must be 'none' or 'delta-sigma', not {value:?}"
                )));
            }
        };
        let mut inner = StackOptions {
            normalization,
            rejection,
            weighting,
            interpolation,
            defects: defects.map(|defects| defects.inner.clone()),
            track_clipping,
            match_mosaic_backgrounds,
            correct_mosaic_gradient,
            comet: comet
                .as_ref()
                .filter(|value| !value.is_none())
                .map(|value| crate::convert::from_python(value, "comet"))
                .transpose()?,
            ..StackOptions::default()
        };
        inner.registration.detection_sigma = detection_sigma;
        inner.registration.maximum_stars = maximum_stars;
        inner.registration.triangle_stars = triangle_stars;
        inner.registration.descriptor_tolerance = descriptor_tolerance;
        inner.registration.scale_tolerance = scale_tolerance;
        inner.registration.match_tolerance_pixels = match_tolerance_pixels;
        inner.registration.maximum_drift_pixels = maximum_drift_pixels;
        inner.registration.maximum_drift_fraction = maximum_drift_fraction;
        inner.registration.minimum_matches = minimum_matches;
        inner.registration.maximum_candidates = maximum_candidates;
        inner.registration.model = registration_model;
        inner.acceptance.maximum_registration_rms_pixels = maximum_registration_rms;
        inner.acceptance.maximum_scale_deviation = maximum_scale_deviation;
        inner.acceptance.maximum_rotation_degrees = maximum_rotation_degrees;
        if let Some(minimum_overlap) = minimum_overlap {
            inner.acceptance.minimum_overlap_fraction = minimum_overlap;
        }
        inner.acceptance.minimum_normalization_gain = minimum_normalization_gain;
        inner.acceptance.maximum_normalization_gain = maximum_normalization_gain;
        inner.acceptance.minimum_integrated_fraction = minimum_integrated_fraction;
        inner.demosaic = demosaic;
        inner.match_tolerances = crate::calibration::tolerances_or_default(match_tolerances);
        inner.bin_factor = bin_factor;
        inner.gpu = PyGpuOptions::or_default(gpu);
        inner
            .validate()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self {
            inner,
            minimum_overlap,
        })
    }

    /// Whether raw saturation fractions are tracked. Disabling this saves
    /// mask work and makes ``clipped_fraction()`` return ``None``; stack
    /// image samples are unchanged.
    #[getter]
    fn track_clipping(&self) -> bool {
        self.inner.track_clipping
    }

    /// The comet track the stack follows, as a mapping with ``positions``
    /// (each a ``julian_date``, ``x`` and ``y`` on the reference's grid), or
    /// ``None`` for a stack on the stars.
    #[getter]
    fn comet<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.inner
            .comet
            .as_ref()
            .map(|comet| crate::convert::to_python(py, comet))
            .transpose()
    }

    /// Whether expanded-canvas replays match panel backgrounds. Disabled
    /// by default; this needs calibrated panels with matching photometric gains.
    #[getter]
    fn match_mosaic_backgrounds(&self) -> bool {
        self.inner.match_mosaic_backgrounds
    }

    /// Whether panel matching checks for a broad edge gradient.
    #[getter]
    fn correct_mosaic_gradient(&self) -> bool {
        self.inner.correct_mosaic_gradient
    }

    #[getter]
    fn normalization(&self) -> &'static str {
        match self.inner.normalization {
            NormalizationMode::None => "none",
            NormalizationMode::Global => "global",
            NormalizationMode::Local { .. } => "local",
            NormalizationMode::LocalBackground { .. } => "local-background",
        }
    }

    /// How Bayer frames are demosaiced: "vng", "mhc", "bilinear", or
    /// "superpixel", which bins each 2x2 cell into one pixel and needs an
    /// even ``bin_factor``.
    #[getter]
    fn demosaic(&self) -> &'static str {
        match self.inner.demosaic {
            Demosaic::Vng => "vng",
            Demosaic::Mhc => "mhc",
            Demosaic::Bilinear => "bilinear",
            Demosaic::Superpixel => "superpixel",
        }
    }

    /// How registration resamples each frame onto the reference grid:
    /// "bilinear", or "lanczos3", which is sharper and clamps its negative
    /// lobes at high-contrast edges.
    #[getter]
    fn interpolation(&self) -> &'static str {
        match self.inner.interpolation {
            seiza_stacking::Interpolation::Bilinear => "bilinear",
            seiza_stacking::Interpolation::Lanczos3 => "lanczos3",
        }
    }

    /// Geometry fitted after the similarity match: "similarity", "affine",
    /// or "quadratic" (the default), which follows lens distortion and
    /// differential atmospheric refraction.
    #[getter]
    fn registration_model(&self) -> &'static str {
        match self.inner.registration.model {
            RegistrationModel::Similarity => "similarity",
            RegistrationModel::Affine => "affine",
            RegistrationModel::Quadratic => "quadratic",
        }
    }

    #[getter]
    fn local_tile_size(&self) -> Option<usize> {
        match self.inner.normalization {
            NormalizationMode::Local { tile_size }
            | NormalizationMode::LocalBackground { tile_size } => Some(tile_size),
            _ => None,
        }
    }

    /// How frames are weighted in the mean: "equal", or
    /// "inverse-noise-variance", which weights each frame by the reference
    /// frame's noise over its own, squared.
    #[getter]
    fn weighting(&self) -> &'static str {
        if self.inner.weighting.is_equal() {
            "equal"
        } else {
            "inverse-noise-variance"
        }
    }

    #[getter]
    fn rejection(&self) -> &'static str {
        match self.inner.rejection {
            RejectionMode::None => "none",
            RejectionMode::DeltaSigma(_) => "delta-sigma",
        }
    }

    #[getter]
    fn maximum_drift_pixels(&self) -> f64 {
        self.inner.registration.maximum_drift_pixels
    }

    #[getter]
    fn maximum_drift_fraction(&self) -> f64 {
        self.inner.registration.maximum_drift_fraction
    }

    /// The factor, 1 to 4, each light is area-mean binned by after
    /// calibration and before registration. Pixel options keep their
    /// meaning in the sensor's pixels.
    #[getter]
    fn bin_factor(&self) -> u32 {
        self.inner.bin_factor
    }

    /// Which passes of the stack, and of its reintegration, may run on the
    /// GPU.
    #[getter]
    fn gpu(&self) -> PyGpuOptions {
        PyGpuOptions {
            inner: self.inner.gpu,
        }
    }

    /// The sensor defects repaired in every light before debayering, as
    /// :func:`detect_defects` learns them, or None.
    #[getter]
    fn defects(&self) -> Option<PyDefectMap> {
        self.inner
            .defects
            .clone()
            .map(|inner| PyDefectMap { inner })
    }

    /// How close a light's readings must be to its masters' for them to
    /// calibrate it: the gate a stack opened with these options judges its
    /// reference and every pushed light under.
    #[getter]
    fn match_tolerances(&self) -> crate::calibration::PyMatchTolerances {
        crate::calibration::PyMatchTolerances {
            inner: self.inner.match_tolerances,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "StackOptions(normalization={:?}, rejection={:?}, maximum_drift_pixels={:.1}, maximum_drift_fraction={:.3})",
            self.normalization(),
            self.rejection(),
            self.maximum_drift_pixels(),
            self.maximum_drift_fraction(),
        )
    }
}

#[pyclass(
    skip_from_py_object,
    frozen,
    name = "FrameDisposition",
    module = "seiza"
)]
#[derive(Clone)]
pub(crate) struct PyFrameDisposition {
    #[pyo3(get)]
    source: Option<PathBuf>,
    #[pyo3(get)]
    accepted: bool,
    #[pyo3(get)]
    reason: Option<String>,
    #[pyo3(get)]
    matched_stars: Option<usize>,
    #[pyo3(get)]
    registration_rms_pixels: Option<f64>,
    #[pyo3(get)]
    registration_drift_pixels: Option<f64>,
    #[pyo3(get)]
    scale: Option<f64>,
    #[pyo3(get)]
    rotation_degrees: Option<f64>,
    #[pyo3(get)]
    translation_x: Option<f64>,
    #[pyo3(get)]
    translation_y: Option<f64>,
    #[pyo3(get)]
    normalization_mean_gain: Option<f32>,
    #[pyo3(get)]
    normalization_mean_offset: Option<f32>,
    #[pyo3(get)]
    overlap_fraction: Option<f32>,
    #[pyo3(get)]
    integrated_fraction: Option<f32>,
    #[pyo3(get)]
    accepted_samples: Option<usize>,
    #[pyo3(get)]
    rejected_samples: Option<usize>,
    /// Each channel's measured noise; empty under equal weighting.
    #[pyo3(get)]
    noise: Option<Vec<f32>>,
    /// Each channel's weight in the stack mean; empty under equal weighting.
    #[pyo3(get)]
    weight: Option<Vec<f32>>,
    /// How far a comet stack moved the frame after registering its stars,
    /// in the sensor's pixels; ``None`` unless the stack is on a comet.
    #[pyo3(get)]
    comet_shift: Option<(f64, f64)>,
    /// Where the frame's nucleus then lay, less where the reference's does;
    /// ``None`` when either could not be measured.
    #[pyo3(get)]
    comet_nucleus_offset: Option<(f64, f64)>,
    /// The frame's mapping onto the reference grid, for the `mapping` getter
    /// and `resample`.
    frame_mapping: Option<seiza_stacking::RegisteredFrameMapping>,
}

impl PyFrameDisposition {
    fn from_rust(source: Option<PathBuf>, disposition: FrameDisposition) -> Self {
        match disposition {
            FrameDisposition::Accepted(diagnostics) => Self {
                source,
                accepted: true,
                reason: None,
                matched_stars: Some(diagnostics.matched_stars),
                registration_rms_pixels: Some(diagnostics.registration_rms_pixels),
                registration_drift_pixels: Some(diagnostics.registration_drift_pixels),
                scale: Some(diagnostics.transform.scale),
                rotation_degrees: Some(diagnostics.transform.rotation_radians.to_degrees()),
                translation_x: Some(diagnostics.transform.translation_x),
                translation_y: Some(diagnostics.transform.translation_y),
                normalization_mean_gain: Some(diagnostics.normalization_mean_gain),
                normalization_mean_offset: Some(diagnostics.normalization_mean_offset),
                overlap_fraction: Some(diagnostics.overlap_fraction),
                integrated_fraction: Some(diagnostics.integrated_fraction),
                accepted_samples: Some(diagnostics.accepted_samples),
                rejected_samples: Some(diagnostics.rejected_samples),
                frame_mapping: Some(*diagnostics.mapping),
                noise: Some(diagnostics.noise),
                weight: Some(diagnostics.weight),
                comet_shift: diagnostics.comet.map(|comet| comet.shift),
                comet_nucleus_offset: diagnostics.comet.and_then(|comet| comet.nucleus_offset),
            },
            FrameDisposition::Rejected(reason) => Self {
                source,
                accepted: false,
                reason: Some(reason.to_string()),
                matched_stars: None,
                registration_rms_pixels: None,
                registration_drift_pixels: None,
                scale: None,
                rotation_degrees: None,
                translation_x: None,
                translation_y: None,
                normalization_mean_gain: None,
                normalization_mean_offset: None,
                overlap_fraction: None,
                integrated_fraction: None,
                accepted_samples: None,
                rejected_samples: None,
                noise: None,
                weight: None,
                comet_shift: None,
                comet_nucleus_offset: None,
                frame_mapping: None,
            },
        }
    }

    /// A path the pipeline could not use at all — unreadable, or a repeat of
    /// one already stacked. Reported in place rather than raising, so one bad
    /// path in a night's listing does not lose the rest.
    fn failed(source: PathBuf, reason: String) -> Self {
        Self {
            source: Some(source),
            accepted: false,
            reason: Some(reason),
            matched_stars: None,
            registration_rms_pixels: None,
            registration_drift_pixels: None,
            scale: None,
            rotation_degrees: None,
            translation_x: None,
            translation_y: None,
            normalization_mean_gain: None,
            normalization_mean_offset: None,
            overlap_fraction: None,
            integrated_fraction: None,
            accepted_samples: None,
            rejected_samples: None,
            noise: None,
            weight: None,
            comet_shift: None,
            comet_nucleus_offset: None,
            frame_mapping: None,
        }
    }
}

/// Turn JSON the core wrote into Python objects.
fn json_object(py: Python<'_>, json: &str) -> PyResult<Py<PyAny>> {
    Ok(py.import("json")?.call_method1("loads", (json,))?.unbind())
}

#[pymethods]
impl PyFrameDisposition {
    fn __bool__(&self) -> bool {
        self.accepted
    }

    /// How an accepted frame maps onto the reference grid, its
    /// registration and normalization, as a dict in the core's versioned
    /// form; `None` for a rejected frame. Superpixel mappings include
    /// ``channel_sites``: three [x, y] offsets in source pixels, in RGB order.
    #[getter]
    fn mapping(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.frame_mapping
            .as_ref()
            .map(|mapping| {
                let json = serde_json::to_string(mapping)
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                json_object(py, &json)
            })
            .transpose()
    }

    /// Resample `image` onto the stack's reference grid by this frame's
    /// registration alone, without its normalization: for an image that
    /// shares the frame's geometry but not its light, such as its dark, a
    /// mask or a defect map. It resamples as the stack resampled the frame,
    /// with `interpolation` (``"bilinear"`` or ``"lanczos3"``), its warp
    /// and its channel sites. `image` is the frame's size, ``(height,
    /// width)`` or ``(height, width, 3)`` float32; the result is the
    /// reference grid's, NaN where the image does not reach. A rejected
    /// frame has no mapping and raises ``ValueError``.
    #[pyo3(signature = (image, *, interpolation = "lanczos3"))]
    fn resample<'py>(
        &self,
        py: Python<'py>,
        image: PyReadonlyArrayDyn<'_, f32>,
        interpolation: &str,
    ) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let mapping = self.frame_mapping.clone().ok_or_else(|| {
            PyValueError::new_err("a rejected frame has no mapping to resample by")
        })?;
        let interpolation: seiza_stacking::Interpolation = interpolation
            .parse()
            .map_err(|error: seiza_stacking::Error| PyValueError::new_err(error.to_string()))?;
        let image = linear_image(image)?;
        let region = seiza_stacking::ReferenceRegion {
            x: 0,
            y: 0,
            width: mapping.reference_width(),
            height: mapping.reference_height(),
        };
        let resampled = py
            .detach(move || mapping.resample_geometry(&image, region, interpolation))
            .map_err(stack_error)?;
        crate::arrays::into_image_array(py, resampled)
    }

    fn __repr__(&self) -> String {
        if self.accepted {
            format!(
                "FrameDisposition(accepted=True, matched_stars={}, rms_pixels={:.3})",
                self.matched_stars.unwrap_or_default(),
                self.registration_rms_pixels.unwrap_or_default(),
            )
        } else {
            format!(
                "FrameDisposition(accepted=False, reason={:?})",
                self.reason.as_deref().unwrap_or("unknown rejection")
            )
        }
    }
}

#[pyclass(frozen, name = "StackResult", module = "seiza")]
pub(crate) struct PyStackResult {
    #[pyo3(get)]
    output: PathBuf,
    #[pyo3(get)]
    accepted_frames: u32,
    #[pyo3(get)]
    rejected_frames: u32,
    #[pyo3(get)]
    width: usize,
    #[pyo3(get)]
    height: usize,
    #[pyo3(get)]
    channels: usize,
    /// The light that set normalization: the stack's reference frame, or
    /// with a reference image, the channel reference.
    #[pyo3(get)]
    reference_light: PathBuf,
    frames: Vec<PyFrameDisposition>,
    /// Which lights ``select=True`` kept, or ``None`` without it.
    #[pyo3(get)]
    selection: Option<PyFrameSelection>,
}

#[pymethods]
impl PyStackResult {
    #[getter]
    fn frames(&self, py: Python<'_>) -> PyResult<Vec<Py<PyFrameDisposition>>> {
        self.frames
            .iter()
            .cloned()
            .map(|frame| Py::new(py, frame))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "StackResult(output={:?}, accepted_frames={}, rejected_frames={}, shape={}x{}x{})",
            self.output,
            self.accepted_frames,
            self.rejected_frames,
            self.width,
            self.height,
            self.channels,
        )
    }
}

/// How good a frame would be as the stack's reference; see
/// :func:`choose_reference`.
#[pyclass(skip_from_py_object, frozen, name = "ReferenceScore", module = "seiza")]
#[derive(Clone)]
pub(crate) struct PyReferenceScore {
    /// Stars detected at five sigma on the half-resolution luminance.
    #[pyo3(get)]
    stars: usize,
    /// Median star area in half-resolution pixels; smaller is sharper.
    #[pyo3(get)]
    median_star_area: f32,
    /// Median sky level of the half-resolution luminance.
    #[pyo3(get)]
    background: f32,
    /// How far the sky departs from flat; cloud and twilight raise it.
    #[pyo3(get)]
    background_variation: f32,
    /// The bright stars' signal over the sky noise; higher is better.
    #[pyo3(get)]
    score: f32,
    /// Median flux over peak of the same stars, in half-resolution pixels:
    /// how far their light spreads. Seeing, focus and trails raise it.
    #[pyo3(get)]
    psf_area: f32,
    /// Eccentricity of the same stars' mean shape, 0 for round: the stretch
    /// they share, as guiding, wind and trailing give; ``None`` when too few
    /// could be shaped.
    #[pyo3(get)]
    eccentricity: Option<f32>,
}

impl From<seiza_stacking::ReferenceScore> for PyReferenceScore {
    fn from(score: seiza_stacking::ReferenceScore) -> Self {
        Self {
            stars: score.stars,
            median_star_area: score.median_star_area,
            background: score.background,
            background_variation: score.background_variation,
            score: score.score,
            psf_area: score.psf_area,
            eccentricity: score.eccentricity,
        }
    }
}

impl From<&PyReferenceScore> for seiza_stacking::ReferenceScore {
    fn from(score: &PyReferenceScore) -> Self {
        Self {
            stars: score.stars,
            median_star_area: score.median_star_area,
            background: score.background,
            background_variation: score.background_variation,
            score: score.score,
            psf_area: score.psf_area,
            eccentricity: score.eccentricity,
        }
    }
}

/// One light's verdict in a :class:`FrameSelection`.
#[pyclass(
    skip_from_py_object,
    frozen,
    name = "FrameSelectionVerdict",
    module = "seiza"
)]
#[derive(Clone)]
pub(crate) struct PyFrameVerdict {
    #[pyo3(get)]
    kept: bool,
    /// Its stars' PSF area, for a kept light.
    #[pyo3(get)]
    psf_area: Option<f32>,
    /// Its weight factor against the selection's reference, for a kept light.
    #[pyo3(get)]
    weight_factor: Option<f32>,
    /// ``"unscored"``, ``"low-signal"``, ``"few-stars"``, ``"elongated"`` or
    /// ``"soft"`` for a light turned away.
    #[pyo3(get)]
    reason: Option<String>,
    /// The value that failed, and its limit, for a scored rejected light.
    #[pyo3(get)]
    value: Option<f32>,
    #[pyo3(get)]
    limit: Option<f32>,
}

#[pymethods]
impl PyFrameVerdict {
    fn __repr__(&self) -> String {
        match &self.reason {
            None => format!(
                "FrameSelectionVerdict(kept=True, weight_factor={:.3})",
                self.weight_factor.unwrap_or(f32::NAN)
            ),
            Some(reason) => format!("FrameSelectionVerdict(kept=False, reason={reason:?})"),
        }
    }
}

/// Which lights :func:`select_frames` kept, against what limits.
#[pyclass(skip_from_py_object, frozen, name = "FrameSelection", module = "seiza")]
#[derive(Clone)]
pub(crate) struct PyFrameSelection {
    /// The best kept light to stack against, which weight factors are
    /// relative to; ``None`` when no light is kept.
    #[pyo3(get)]
    reference: Option<usize>,
    frames: Vec<PyFrameVerdict>,
    #[pyo3(get)]
    median_score: f32,
    #[pyo3(get)]
    median_stars: f32,
    #[pyo3(get)]
    median_psf_area: f32,
    #[pyo3(get)]
    median_eccentricity: Option<f32>,
    #[pyo3(get)]
    score_limit: f32,
    #[pyo3(get)]
    stars_limit: f32,
    #[pyo3(get)]
    psf_area_limit: f32,
    #[pyo3(get)]
    eccentricity_limit: Option<f32>,
    /// Point-source signal to noise of the kept lights, weighted, over that
    /// of every light at equal weight.
    #[pyo3(get)]
    expected_snr_gain: f64,
}

#[pymethods]
impl PyFrameSelection {
    /// One verdict per light, in the order the scores were given.
    #[getter]
    fn frames(&self, py: Python<'_>) -> PyResult<Vec<Py<PyFrameVerdict>>> {
        self.frames
            .iter()
            .cloned()
            .map(|frame| Py::new(py, frame))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "FrameSelection(kept={} of {}, reference={:?}, expected_snr_gain={:.3})",
            self.frames.iter().filter(|frame| frame.kept).count(),
            self.frames.len(),
            self.reference,
            self.expected_snr_gain,
        )
    }
}

impl PyFrameSelection {
    fn from_rust(selection: &seiza_stacking::FrameSelection, reference: Option<usize>) -> Self {
        let frames = selection
            .verdicts
            .iter()
            .enumerate()
            .map(|(index, verdict)| match verdict {
                Ok(psf_area) => PyFrameVerdict {
                    kept: true,
                    psf_area: Some(*psf_area),
                    weight_factor: reference
                        .and_then(|reference| selection.weight_factor(index, reference)),
                    reason: None,
                    value: None,
                    limit: None,
                },
                Err(rejection) => PyFrameVerdict {
                    kept: false,
                    psf_area: None,
                    weight_factor: None,
                    reason: Some(rejection.kind().to_string()),
                    value: rejection.value(),
                    limit: rejection.limit(),
                },
            })
            .collect();
        Self {
            reference,
            frames,
            median_score: selection.median_score,
            median_stars: selection.median_stars,
            median_psf_area: selection.median_psf_area,
            median_eccentricity: selection.median_eccentricity,
            score_limit: selection.score_limit,
            stars_limit: selection.stars_limit,
            psf_area_limit: selection.psf_area_limit,
            eccentricity_limit: selection.eccentricity_limit,
            expected_snr_gain: selection.expected_snr_gain,
        }
    }
}

/// Choose which lights a stack keeps, and how much each counts, from the
/// scores :func:`choose_reference` gave them (``None`` for an unscored
/// light). A light is turned away only as an outlier against the batch's
/// scored lights: too little starlight (cloud, haze), too few stars,
/// stars too elongated (wind, guiding) or too spread out (focus, seeing).
/// Each kept light's ``weight_factor`` is the reference's PSF area over its
/// own: stack the kept lights against ``reference`` with inverse-noise
/// weighting and pass the factors to
/// :meth:`LiveStacker.set_frame_weight_factors`, or let
/// :func:`stack_fits` do it with ``select=True``.
#[pyfunction]
#[pyo3(signature = (
    scores,
    *,
    minimum_relative_score=0.5,
    minimum_relative_stars=0.5,
    eccentricity_sigma=3.0,
    minimum_eccentricity_margin=0.03,
    maximum_eccentricity=None,
    psf_area_sigma=3.0,
    minimum_psf_area_margin=0.1,
    minimum_weight_factor=0.25,
    maximum_weight_factor=4.0,
))]
#[allow(clippy::too_many_arguments)]
fn select_frames(
    scores: Vec<Option<PyRef<'_, PyReferenceScore>>>,
    minimum_relative_score: f32,
    minimum_relative_stars: f32,
    eccentricity_sigma: f32,
    minimum_eccentricity_margin: f32,
    maximum_eccentricity: Option<f32>,
    psf_area_sigma: f32,
    minimum_psf_area_margin: f32,
    minimum_weight_factor: f32,
    maximum_weight_factor: f32,
) -> PyResult<PyFrameSelection> {
    let scores = scores
        .iter()
        .map(|score| score.as_deref().map(seiza_stacking::ReferenceScore::from))
        .collect::<Vec<_>>();
    let options = seiza_stacking::FrameSelectionOptions {
        minimum_relative_score,
        minimum_relative_stars,
        eccentricity_sigma,
        minimum_eccentricity_margin,
        maximum_eccentricity,
        psf_area_sigma,
        minimum_psf_area_margin,
        minimum_weight_factor,
        maximum_weight_factor,
    };
    let selection = seiza_stacking::select_frames(&scores, &options).map_err(stack_error)?;
    let reference = selection.reference(&scores);
    Ok(PyFrameSelection::from_rust(&selection, reference))
}

#[pymethods]
impl PyReferenceScore {
    fn __repr__(&self) -> String {
        format!(
            "ReferenceScore(score={:.3}, stars={}, median_star_area={:.1}, background_variation={:.4})",
            self.score, self.stars, self.median_star_area, self.background_variation,
        )
    }
}

/// The reference :func:`choose_reference` chose, with every frame's score.
#[pyclass(frozen, name = "ReferenceChoice", module = "seiza")]
pub(crate) struct PyReferenceChoice {
    /// The chosen frame's index in the list given.
    #[pyo3(get)]
    reference_index: usize,
    /// The chosen frame's path.
    #[pyo3(get)]
    reference_path: PathBuf,
    /// Every scored frame's index, best reference first.
    #[pyo3(get)]
    ranking: Vec<usize>,
    scores: Vec<Option<PyReferenceScore>>,
}

#[pymethods]
impl PyReferenceChoice {
    /// One score per frame, in the order given; ``None`` for a frame that
    /// could not be read or scored.
    #[getter]
    fn scores(&self, py: Python<'_>) -> PyResult<Vec<Option<Py<PyReferenceScore>>>> {
        self.scores
            .iter()
            .map(|score| score.clone().map(|score| Py::new(py, score)).transpose())
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "ReferenceChoice(reference_index={}, reference_path={:?}, ranking={:?})",
            self.reference_index, self.reference_path, self.ranking,
        )
    }
}

/// The channel reference
/// :meth:`LiveStacker.open_fits_with_reference_image_candidates` used.
#[pyclass(frozen, name = "ChannelReferenceSelection", module = "seiza")]
pub(crate) struct PyChannelReferenceSelection {
    /// Its index in the list given.
    #[pyo3(get)]
    index: usize,
    /// Its path.
    #[pyo3(get)]
    path: PathBuf,
    /// ``(index, path, reason)`` for each earlier light that did not align.
    #[pyo3(get)]
    skipped: Vec<(usize, PathBuf, String)>,
}

#[pymethods]
impl PyChannelReferenceSelection {
    fn __repr__(&self) -> String {
        format!(
            "ChannelReferenceSelection(index={}, path={:?}, skipped={})",
            self.index,
            self.path,
            self.skipped.len(),
        )
    }
}

/// With ``reference="auto"`` and a reference image, how many of the best
/// lights :func:`stack_fits` tries in turn, as the CLI does.
const CHANNEL_REFERENCE_ATTEMPTS: usize = 5;

#[pyclass(frozen, name = "StackSnapshot", module = "seiza")]
pub(crate) struct PyStackSnapshot {
    pub(crate) final_samples: Option<Vec<seiza_stacking::BatchFrameDiagnostics>>,
    pub(crate) inner: StackSnapshot,
    pub(crate) reference_headers: Vec<(String, seiza_fits::HeaderValue)>,
    pub(crate) input_paths: Vec<PathBuf>,
}

impl PyStackSnapshot {
    /// A snapshot that writes with `stacker`'s reference headers and keeps
    /// clear of its inputs.
    fn of(stacker: &LiveStacker, inner: StackSnapshot) -> Self {
        Self {
            inner,
            final_samples: None,
            reference_headers: stacker.reference_headers().to_vec(),
            input_paths: stacker.protected_paths(),
        }
    }
}

/// An error unless `path` is clear of every input and master of a stack.
fn check_output_path(inputs: &[PathBuf], path: &Path) -> PyResult<()> {
    if inputs
        .iter()
        .any(|input| paths_refer_to_same_file(input, path))
    {
        return Err(PyValueError::new_err(
            "output path must not refer to a stack input or calibration master",
        ));
    }
    Ok(())
}

#[pymethods]
impl PyStackSnapshot {
    /// Summarize this output; capture context at the same point as this result.
    #[pyo3(signature = (context=None))]
    fn report<'py>(
        &self,
        py: Python<'py>,
        context: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let context: Option<seiza_stacking::StackReportContext> = context
            .map(|value| crate::convert::from_python(value, "report context"))
            .transpose()?;
        let report = seiza_stacking::stack_report(
            &self.inner,
            context.as_ref(),
            self.final_samples.as_deref(),
        )
        .map_err(stack_error)?;
        crate::convert::to_python(py, &report)
    }

    #[getter]
    fn width(&self) -> usize {
        self.inner.image.width
    }

    #[getter]
    fn height(&self) -> usize {
        self.inner.image.height
    }

    #[getter]
    fn channels(&self) -> usize {
        self.inner.image.channels
    }

    #[getter]
    fn accepted_frames(&self) -> u32 {
        self.inner.accepted_frames
    }

    #[getter]
    fn rejected_frames(&self) -> u32 {
        self.inner.rejected_frames
    }

    /// The stack over one rectangle of its grid: the image and every plane
    /// beside it cropped alike, the frame counts kept, and the reference WCS
    /// moved with the corner. It is what stands beside a region of a
    /// :class:`DrizzleEvaluation`. Raises :class:`StackError` when the
    /// rectangle is empty or not inside the image.
    fn crop(&self, x: usize, y: usize, width: usize, height: usize) -> PyResult<Self> {
        let region = seiza_stacking::ReferenceRegion {
            x,
            y,
            width,
            height,
        };
        let inner = self.inner.crop(region).map_err(stack_error)?;
        // The frames' counts are of the whole grid: kept for that alone.
        let same = inner.image.dimensions_match(&self.inner.image);
        Ok(Self {
            final_samples: self.final_samples.clone().filter(|_| same),
            inner,
            reference_headers: seiza_stacking::cropped_reference_headers(
                &self.reference_headers,
                region,
            ),
            input_paths: self.input_paths.clone(),
        })
    }

    /// The sum of the accepted frames' exposures in seconds, which
    /// ``write_fits`` writes as ``LIVETIME``; None unless every frame's is
    /// known.
    #[getter]
    fn total_exposure_seconds(&self) -> Option<f64> {
        self.inner.acquisition.total_exposure_seconds
    }

    /// The filter every accepted frame was taken through, which
    /// ``write_fits`` writes as ``FILTER``; None when the frames differ or
    /// any does not say.
    #[getter]
    fn filter(&self) -> Option<&str> {
        self.inner.acquisition.filter.as_deref()
    }

    /// Return a copy of the current linear mean as a 2D mono or HWC RGB array.
    #[getter]
    fn image<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        image_array(py, &self.inner.image)
    }

    /// Return a copy of the per-sample variance.
    #[getter]
    fn variance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        image_array(py, &self.inner.variance)
    }

    /// Return a copy of the accepted-sample count map.
    #[getter]
    fn coverage<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<u32>>> {
        u32_array(
            py,
            &self.inner.coverage,
            self.inner.image.width,
            self.inner.image.height,
            self.inner.image.channels,
        )
    }

    /// Sum of accepted frame weights per sample, or None for an unweighted stack.
    /// The returned copy has the same shape as coverage.
    #[getter]
    fn weight_sum<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArrayDyn<f32>>>> {
        let Some(weights) = &self.inner.weight_sum else {
            return Ok(None);
        };
        let image = &self.inner.image;
        crate::arrays::float_array(
            py,
            image.width,
            image.height,
            image.channels,
            weights.clone(),
        )
        .map(Some)
    }

    /// Return a copy of the rejected-sample count map.
    #[getter]
    fn rejected_samples<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<u32>>> {
        u32_array(
            py,
            &self.inner.rejected_samples,
            self.inner.image.width,
            self.inner.image.height,
            self.inner.image.channels,
        )
    }

    /// Write the stack as linear 32-bit FITS (or XISF for a ``.xisf``
    /// path), with the reference frame's headers. The path may not be one
    /// of the stack's inputs or masters, including hard-link aliases.
    fn write_fits(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        check_output_path(&self.input_paths, &path)?;
        py.detach(|| write_fits_f32(path, &self.inner, &self.reference_headers))
            .map_err(stack_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "StackSnapshot(shape={}x{}x{}, accepted_frames={}, rejected_frames={})",
            self.width(),
            self.height(),
            self.channels(),
            self.accepted_frames(),
            self.rejected_frames(),
        )
    }
}

/// A drizzled stack from :meth:`LiveStacker.reintegrate_drizzled`.
#[pyclass(frozen, name = "DrizzleResult", module = "seiza")]
pub(crate) struct PyDrizzleResult {
    pub(crate) final_samples: Option<Vec<seiza_stacking::BatchFrameDiagnostics>>,
    pub(crate) inner: DrizzleResult,
    pub(crate) accepted_frames: u32,
    pub(crate) rejected_frames: u32,
    pub(crate) reference_headers: Vec<(String, seiza_fits::HeaderValue)>,
    pub(crate) input_paths: Vec<PathBuf>,
}

#[pymethods]
impl PyDrizzleResult {
    /// Summarize this output; capture context at the same point as this result.
    #[pyo3(signature = (context=None))]
    fn report<'py>(
        &self,
        py: Python<'py>,
        context: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let context: Option<seiza_stacking::StackReportContext> = context
            .map(|value| crate::convert::from_python(value, "report context"))
            .transpose()?;
        let report = seiza_stacking::drizzle_report(
            &self.inner,
            self.accepted_frames,
            self.rejected_frames,
            context.as_ref(),
            self.final_samples.as_deref(),
        )
        .map_err(stack_error)?;
        crate::convert::to_python(py, &report)
    }

    #[getter]
    fn width(&self) -> usize {
        self.inner.image.width
    }

    #[getter]
    fn height(&self) -> usize {
        self.inner.image.height
    }

    #[getter]
    fn channels(&self) -> usize {
        self.inner.image.channels
    }

    /// Output pixels per reference pixel along each axis.
    #[getter]
    fn scale(&self) -> u32 {
        self.inner.scale
    }

    #[getter]
    fn accepted_frames(&self) -> u32 {
        self.accepted_frames
    }

    #[getter]
    fn rejected_frames(&self) -> u32 {
        self.rejected_frames
    }

    /// The sum of the accepted frames' exposures in seconds, which
    /// ``write_fits`` writes as ``LIVETIME``; None unless every frame's is
    /// known.
    #[getter]
    fn total_exposure_seconds(&self) -> Option<f64> {
        self.inner.acquisition.total_exposure_seconds
    }

    /// The filter every accepted frame was taken through, which
    /// ``write_fits`` writes as ``FILTER``; None when the frames differ or
    /// any does not say.
    #[getter]
    fn filter(&self) -> Option<&str> {
        self.inner.acquisition.filter.as_deref()
    }

    /// Return a copy of the drizzled linear mean as a 2D mono or HWC RGB
    /// array; samples no drop reached are NaN.
    #[getter]
    fn image<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        image_array(py, &self.inner.image)
    }

    /// Return a copy of the total weight behind each output sample: drop
    /// area in output pixels times frame weight.
    #[getter]
    fn weight<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        image_array(py, &self.inner.weight)
    }

    /// Write the drizzled image as linear FITS (or XISF for a ``.xisf``
    /// path), with the reference WCS scaled to the drizzle grid.
    fn write_fits(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        check_output_path(&self.input_paths, &path)?;
        py.detach(|| {
            write_drizzle_fits_f32(
                path,
                &self.inner,
                self.accepted_frames,
                self.rejected_frames,
                &self.reference_headers,
            )
        })
        .map_err(stack_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "DrizzleResult(shape={}x{}x{}, scale={}, accepted_frames={})",
            self.width(),
            self.height(),
            self.channels(),
            self.scale(),
            self.accepted_frames,
        )
    }
}

pub(crate) fn batch_options(
    sigma_low: f32,
    sigma_high: f32,
    scratch_directory: Option<PathBuf>,
) -> PyResult<BatchStackOptions> {
    for sigma in [sigma_low, sigma_high] {
        if !(sigma.is_finite() && sigma > 0.0) {
            return Err(PyValueError::new_err("rejection sigmas must be positive"));
        }
    }
    Ok(BatchStackOptions {
        rejection: MasterRejectionOptions {
            low_sigma: sigma_low,
            high_sigma: sigma_high,
        },
        scratch_directory,
        ..BatchStackOptions::default()
    })
}

/// What a live stack is, from :meth:`LiveStacker.state`.
#[pyclass(frozen, name = "LiveStackState", module = "seiza")]
pub(crate) struct PyLiveStackState {
    /// A SHA-256 of the stack's options, masters and input mode, in
    /// lowercase hex. It leaves out counts and paths, changes when the
    /// masters change, and survives saving and reopening the context.
    #[pyo3(get)]
    configuration_fingerprint: String,
    #[pyo3(get)]
    width: usize,
    #[pyo3(get)]
    height: usize,
    #[pyo3(get)]
    channels: usize,
    #[pyo3(get)]
    accepted_frames: u32,
    #[pyo3(get)]
    rejected_frames: u32,
    /// ``"calibrate-and-prepare"`` for a stack of files, or
    /// ``"prepared-only"`` for one started from arrays.
    #[pyo3(get)]
    input_mode: &'static str,
    /// The frames and masters the stack has used, in order.
    #[pyo3(get)]
    input_paths: Vec<PathBuf>,
    reference_frame: crate::calibration::PyFrameMetadata,
    #[pyo3(get)]
    reference_integrated: bool,
    /// The separate image the stack is aligned to, if any.
    #[pyo3(get)]
    reference_image_path: Option<PathBuf>,
    /// Why :meth:`LiveStacker.reintegrate` cannot replay the stack, or
    /// ``None`` when it can.
    #[pyo3(get)]
    reintegration_unavailable: Option<String>,
}

#[pymethods]
impl PyLiveStackState {
    /// The reference frame's role, master flag, signature and calibration
    /// state.
    #[getter]
    fn reference_frame(&self) -> crate::calibration::PyFrameMetadata {
        self.reference_frame.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "LiveStackState(shape={}x{}x{}, accepted_frames={}, input_mode={:?})",
            self.width, self.height, self.channels, self.accepted_frames, self.input_mode,
        )
    }
}

#[pyclass(name = "LiveStacker", module = "seiza")]
pub(crate) struct PyLiveStacker {
    inner: Option<LiveStacker>,
}

#[pymethods]
impl PyLiveStacker {
    /// Capture recorded admitted inputs and settings without rereading images.
    fn report_context<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::convert::to_python(py, &self.active()?.report_context())
    }

    #[new]
    #[pyo3(signature = (
        reference,
        *,
        options=None,
        bias=None,
        dark=None,
        flat=None,
        dark_exposure_seconds=None
    ))]
    fn new(
        py: Python<'_>,
        reference: PathBuf,
        options: Option<PyRef<'_, PyStackOptions>>,
        bias: Option<PathBuf>,
        dark: Option<PathBuf>,
        flat: Option<PathBuf>,
        dark_exposure_seconds: Option<f64>,
    ) -> PyResult<Self> {
        validate_exposure_override(dark.as_ref(), dark_exposure_seconds, "dark")?;
        let input_paths = [
            Some(reference.clone()),
            bias.clone(),
            dark.clone(),
            flat.clone(),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
        validate_distinct_paths(&input_paths)?;
        let options = options
            .as_ref()
            .map_or_else(StackOptions::default, |options| options.inner.clone());
        let inner = py
            .detach(move || {
                LiveStacker::open_fits(
                    reference,
                    bias.as_deref(),
                    dark.as_deref(),
                    flat.as_deref(),
                    dark_exposure_seconds,
                    options,
                )
            })
            .map_err(stack_error)?;
        Ok(Self { inner: Some(inner) })
    }

    #[staticmethod]
    #[pyo3(signature = (reference, *, options=None))]
    fn from_array(
        py: Python<'_>,
        reference: PyReadonlyArrayDyn<'_, f32>,
        options: Option<PyRef<'_, PyStackOptions>>,
    ) -> PyResult<Self> {
        let reference = linear_image(reference)?;
        let options = options
            .as_ref()
            .map_or_else(StackOptions::default, |options| options.inner.clone());
        let inner = py
            .detach(move || LiveStacker::from_linear(reference, options))
            .map_err(stack_error)?;
        Ok(Self { inner: Some(inner) })
    }

    /// Open a stack from a FITS or XISF frame already calibrated and
    /// debayered, keeping its header cards for the outputs, so a caller can
    /// correct a frame between calibration and registration. A raw CFA frame
    /// is refused. Later frames go in as arrays, through :meth:`push`.
    #[staticmethod]
    #[pyo3(signature = (path, *, options=None))]
    fn open_prepared_fits(
        py: Python<'_>,
        path: PathBuf,
        options: Option<PyRef<'_, PyStackOptions>>,
    ) -> PyResult<Self> {
        let options = options
            .as_ref()
            .map_or_else(StackOptions::default, |options| options.inner.clone());
        let inner = py
            .detach(move || LiveStacker::from_prepared_frame(FitsFrame::open(path)?, options))
            .map_err(stack_error)?;
        Ok(Self { inner: Some(inner) })
    }

    /// Open a stack aligned to ``reference_image``, an image shared by the
    /// stacks of several filters so their outputs share one pixel grid and
    /// WCS. ``channel_reference``, one of this filter's lights, sets
    /// normalization and noise weighting. The stack starts empty: push the
    /// channel reference like every other light. The reference image adds no
    /// pixels unless it is pushed as well, and outputs may not replace it.
    #[staticmethod]
    #[pyo3(signature = (
        reference_image,
        channel_reference,
        *,
        options=None,
        bias=None,
        dark=None,
        flat=None,
        dark_exposure_seconds=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn open_fits_with_reference_image(
        py: Python<'_>,
        reference_image: PathBuf,
        channel_reference: PathBuf,
        options: Option<PyRef<'_, PyStackOptions>>,
        bias: Option<PathBuf>,
        dark: Option<PathBuf>,
        flat: Option<PathBuf>,
        dark_exposure_seconds: Option<f64>,
    ) -> PyResult<Self> {
        validate_exposure_override(dark.as_ref(), dark_exposure_seconds, "dark")?;
        for image in [&reference_image, &channel_reference] {
            let paths = std::iter::once(image.clone())
                .chain(
                    [bias.clone(), dark.clone(), flat.clone()]
                        .into_iter()
                        .flatten(),
                )
                .collect::<Vec<_>>();
            validate_distinct_paths(&paths)?;
        }
        let options = options
            .as_ref()
            .map_or_else(StackOptions::default, |options| options.inner.clone());
        let inner = py
            .detach(move || {
                LiveStacker::open_fits_with_reference_image(
                    reference_image,
                    channel_reference,
                    bias.as_deref(),
                    dark.as_deref(),
                    flat.as_deref(),
                    dark_exposure_seconds,
                    options,
                )
            })
            .map_err(stack_error)?;
        Ok(Self { inner: Some(inner) })
    }

    /// :meth:`open_fits_with_reference_image` with ``channel_references``,
    /// this filter's lights best first, tried in turn until one aligns to
    /// the reference image, which is read and prepared once. For an
    /// automatic choice, pass the first few paths of
    /// :func:`choose_reference`'s ``ranking``. A light that cannot be read or
    /// calibrated, or whose channel count differs from the reference
    /// image's, raises at once, since the next light would fail the same way.
    ///
    /// Returns the stack and a :class:`ChannelReferenceSelection` naming the
    /// light it used and why each earlier one was skipped. Push every light,
    /// the channel reference included.
    #[staticmethod]
    #[pyo3(signature = (
        reference_image,
        channel_references,
        *,
        options=None,
        bias=None,
        dark=None,
        flat=None,
        dark_exposure_seconds=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn open_fits_with_reference_image_candidates(
        py: Python<'_>,
        reference_image: PathBuf,
        channel_references: Vec<PathBuf>,
        options: Option<PyRef<'_, PyStackOptions>>,
        bias: Option<PathBuf>,
        dark: Option<PathBuf>,
        flat: Option<PathBuf>,
        dark_exposure_seconds: Option<f64>,
    ) -> PyResult<(Self, PyChannelReferenceSelection)> {
        if channel_references.is_empty() {
            return Err(PyValueError::new_err(
                "at least one channel reference is required",
            ));
        }
        validate_exposure_override(dark.as_ref(), dark_exposure_seconds, "dark")?;
        for image in std::iter::once(&reference_image).chain(&channel_references) {
            let paths = std::iter::once(image.clone())
                .chain(
                    [bias.clone(), dark.clone(), flat.clone()]
                        .into_iter()
                        .flatten(),
                )
                .collect::<Vec<_>>();
            validate_distinct_paths(&paths)?;
        }
        let options = options
            .as_ref()
            .map_or_else(StackOptions::default, |options| options.inner.clone());
        let (inner, used, skipped) = py
            .detach(|| {
                let mut skipped = Vec::new();
                LiveStacker::open_fits_with_reference_image_candidates(
                    &reference_image,
                    &channel_references,
                    bias.as_deref(),
                    dark.as_deref(),
                    flat.as_deref(),
                    dark_exposure_seconds,
                    options,
                    |index, reason| skipped.push((index, reason.to_string())),
                )
                .map(|(inner, used)| (inner, used, skipped))
            })
            .map_err(stack_error)?;
        let selection = PyChannelReferenceSelection {
            index: used,
            path: channel_references[used].clone(),
            skipped: skipped
                .into_iter()
                .map(|(index, reason)| (index, channel_references[index].clone(), reason))
                .collect(),
        };
        Ok((Self { inner: Some(inner) }, selection))
    }

    /// Plan a canvas that holds a connected set of overlapping lights, such
    /// as mosaic panels or a dithered stack whose edges should be kept, and
    /// start an empty stack on it. The first path anchors the WCS and
    /// photometric scale; put :func:`choose_reference`'s choice first to
    /// anchor on the clearest light. Panels may connect through other
    /// panels, and frames may differ in rotation by any amount. A frame that
    /// cannot join is rejected, with the reason, when pushed; this raises only
    /// when nothing joins the anchor, or the canvas would exceed
    /// ``max_canvas_megasamples`` million samples (pixels times channels; a
    /// run peaks at about 40 bytes per sample).
    ///
    /// With ``registration_model="quadratic"`` in ``options``, a frame lying
    /// mostly within one panel is warped onto it, which follows lens
    /// distortion across a meridian flip; each panel's first frame keeps
    /// its similarity. Unless ``options`` set ``minimum_overlap``, a frame
    /// joins sharing 0.05 of its footprint with the canvas, as with the
    /// CLI's ``--reference expand``, rather than the 0.60 a fixed reference
    /// needs: panels planned for 10% overlap land nearer 9%.
    /// ``expansion_planning_notes`` counts the lights left off the canvas.
    ///
    /// ``cancel``, a callable, is asked before each frame is read; Ctrl-C
    /// also stops planning. The stack starts empty: push every light, the
    /// anchor included.
    #[staticmethod]
    #[pyo3(signature = (
        paths,
        *,
        options=None,
        bias=None,
        dark=None,
        flat=None,
        dark_exposure_seconds=None,
        max_canvas_megasamples=256,
        cancel=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn open_fits_expanding(
        py: Python<'_>,
        paths: Vec<PathBuf>,
        options: Option<PyRef<'_, PyStackOptions>>,
        bias: Option<PathBuf>,
        dark: Option<PathBuf>,
        flat: Option<PathBuf>,
        dark_exposure_seconds: Option<f64>,
        max_canvas_megasamples: usize,
        cancel: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        if paths.is_empty() {
            return Err(PyValueError::new_err("at least one light is required"));
        }
        validate_exposure_override(dark.as_ref(), dark_exposure_seconds, "dark")?;
        for light in &paths {
            let inputs = std::iter::once(light.clone())
                .chain(
                    [bias.clone(), dark.clone(), flat.clone()]
                        .into_iter()
                        .flatten(),
                )
                .collect::<Vec<_>>();
            validate_distinct_paths(&inputs)?;
        }
        let maximum_samples = max_canvas_megasamples
            .checked_mul(1_000_000)
            .filter(|samples| *samples > 0)
            .ok_or_else(|| PyValueError::new_err("max_canvas_megasamples must be positive"))?;
        let options = options.as_deref().map_or_else(
            || PyStackOptions::default().expanding(),
            PyStackOptions::expanding,
        );
        // Planning reads every light with the GIL released, taking it back
        // before each one to ask whether to stop.
        let raised: Mutex<Option<PyErr>> = Mutex::new(None);
        let planned = py.detach(|| {
            LiveStacker::open_fits_expanding(
                &paths,
                bias.as_deref(),
                dark.as_deref(),
                flat.as_deref(),
                dark_exposure_seconds,
                options,
                maximum_samples,
                |_, _, _, _| {
                    let stop = Python::attach(|py| {
                        let asked = py.check_signals().and_then(|()| match &cancel {
                            Some(cancel) => cancel
                                .call0(py)
                                .and_then(|value| value.bind(py).is_truthy()),
                            None => Ok(false),
                        });
                        asked.unwrap_or_else(|error| {
                            // Re-raised once planning unwinds, so the caller
                            // sees KeyboardInterrupt or their own exception.
                            *raised.lock().unwrap() = Some(error);
                            true
                        })
                    });
                    if stop {
                        seiza_stacking::Continue::No
                    } else {
                        seiza_stacking::Continue::Yes
                    }
                },
            )
        });
        if let Some(error) = raised.lock().unwrap().take() {
            return Err(error);
        }
        Ok(Self {
            inner: Some(planned.map_err(stack_error)?),
        })
    }

    /// Plan the union of all channels, then start only the selected channel.
    /// Other channels supply geometry, never normalization or integrated pixels.
    #[staticmethod]
    #[pyo3(signature = (channels, channel=0, *, options=None, max_canvas_megasamples=256, cancel=None))]
    fn open_fits_joint_canvas(
        py: Python<'_>,
        channels: Vec<PyRef<'_, PyCanvasChannel>>,
        channel: usize,
        options: Option<PyRef<'_, PyStackOptions>>,
        max_canvas_megasamples: usize,
        cancel: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let channels: Vec<_> = channels.iter().map(|group| group.inner.clone()).collect();
        let maximum_samples = max_canvas_megasamples
            .checked_mul(1_000_000)
            .filter(|n| *n > 0)
            .ok_or_else(|| PyValueError::new_err("max_canvas_megasamples must be positive"))?;
        let options = options.as_deref().map_or_else(
            || PyStackOptions::default().expanding(),
            PyStackOptions::expanding,
        );
        let raised: Mutex<Option<PyErr>> = Mutex::new(None);
        let planned = py.detach(|| {
            LiveStacker::open_fits_joint_canvas(
                &channels,
                channel,
                options,
                maximum_samples,
                |_, _, _, _| {
                    let stop = Python::attach(|py| {
                        let asked = py.check_signals().and_then(|()| match &cancel {
                            Some(cancel) => cancel
                                .call0(py)
                                .and_then(|value| value.bind(py).is_truthy()),
                            None => Ok(false),
                        });
                        asked.unwrap_or_else(|error| {
                            // Re-raised once planning unwinds, so the caller
                            // sees KeyboardInterrupt or their own exception.
                            *raised.lock().unwrap() = Some(error);
                            true
                        })
                    });
                    if stop {
                        seiza_stacking::Continue::No
                    } else {
                        seiza_stacking::Continue::Yes
                    }
                },
            )
        });
        if let Some(error) = raised.lock().unwrap().take() {
            return Err(error);
        }
        Ok(Self {
            inner: Some(planned.map_err(stack_error)?),
        })
    }

    /// Start a separate filter stack on this expanded canvas, with its own
    /// calibration and normalization. The grid is fixed; push every light.
    #[pyo3(signature = (
        paths,
        *,
        options=None,
        bias=None,
        dark=None,
        flat=None,
        dark_exposure_seconds=None,
        cancel=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn open_fits_on_canvas(
        &self,
        py: Python<'_>,
        paths: Vec<PathBuf>,
        options: Option<PyRef<'_, PyStackOptions>>,
        bias: Option<PathBuf>,
        dark: Option<PathBuf>,
        flat: Option<PathBuf>,
        dark_exposure_seconds: Option<f64>,
        cancel: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        if paths.is_empty() {
            return Err(PyValueError::new_err("at least one light is required"));
        }
        validate_exposure_override(dark.as_ref(), dark_exposure_seconds, "dark")?;
        for light in &paths {
            let inputs = std::iter::once(light.clone())
                .chain(
                    [bias.clone(), dark.clone(), flat.clone()]
                        .into_iter()
                        .flatten(),
                )
                .collect::<Vec<_>>();
            validate_distinct_paths(&inputs)?;
        }
        let options = options.as_deref().map_or_else(
            || PyStackOptions::default().expanding(),
            PyStackOptions::expanding,
        );
        // Planning reads every light with the GIL released, taking it back
        // before each one to ask whether to stop.
        let source = self.active()?;
        let raised: Mutex<Option<PyErr>> = Mutex::new(None);
        let planned = py.detach(|| {
            source.open_fits_on_canvas(
                &paths,
                bias.as_deref(),
                dark.as_deref(),
                flat.as_deref(),
                dark_exposure_seconds,
                options,
                |_, _, _, _| {
                    let stop = Python::attach(|py| {
                        let asked = py.check_signals().and_then(|()| match &cancel {
                            Some(cancel) => cancel
                                .call0(py)
                                .and_then(|value| value.bind(py).is_truthy()),
                            None => Ok(false),
                        });
                        asked.unwrap_or_else(|error| {
                            // Re-raised once planning unwinds, so the caller
                            // sees KeyboardInterrupt or their own exception.
                            *raised.lock().unwrap() = Some(error);
                            true
                        })
                    });
                    if stop {
                        seiza_stacking::Continue::No
                    } else {
                        seiza_stacking::Continue::Yes
                    }
                },
            )
        });
        if let Some(error) = raised.lock().unwrap().take() {
            return Err(error);
        }
        Ok(Self {
            inner: Some(planned.map_err(stack_error)?),
        })
    }

    /// Open a fixed-size stack from files with per-light calibration.
    /// The first light sets the grid and is integrated. Push the remaining
    /// lights. Session records and assignments follow open_fits_expanding_sessions.
    #[staticmethod]
    #[pyo3(signature = (paths, sessions, assignments, *, options=None))]
    fn open_fits_sessions(
        py: Python<'_>,
        paths: Vec<PathBuf>,
        sessions: &Bound<'_, PyAny>,
        assignments: Vec<usize>,
        options: Option<PyRef<'_, PyStackOptions>>,
    ) -> PyResult<Self> {
        let sessions: Vec<seiza_stacking::FileCalibrationSession> = crate::convert::from_python(
            &crate::convert::with_fspaths(sessions)?,
            "calibration sessions",
        )?;
        let options = options
            .as_ref()
            .map_or_else(StackOptions::default, |o| o.inner.clone());
        let inner = py
            .detach(|| LiveStacker::open_fits_sessions(&paths, &sessions, &assignments, options))
            .map_err(stack_error)?;
        Ok(Self { inner: Some(inner) })
    }

    /// Plan and integrate original files under immutable per-light calibration
    /// sessions. Records use snake_case with the complete native tolerances,
    /// including light_rotation. Set sky_flat_pedestal_adu alongside flat for
    /// additive monochrome sky correction. Push all lights; assignments survive resume.
    /// Pipelines use one active set in input order. Manual master/gate changes
    /// and anonymous pixels are refused. Source changes invalidate the plan.
    #[staticmethod]
    #[pyo3(signature = (
        paths,
        sessions,
        assignments,
        *,
        options=None,
        max_canvas_megasamples=256,
        cancel=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn open_fits_expanding_sessions(
        py: Python<'_>,
        paths: Vec<PathBuf>,
        sessions: &Bound<'_, PyAny>,
        assignments: Vec<usize>,
        options: Option<PyRef<'_, PyStackOptions>>,
        max_canvas_megasamples: usize,
        cancel: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        if paths.is_empty() {
            return Err(PyValueError::new_err("at least one light is required"));
        }
        let sessions: Vec<seiza_stacking::FileCalibrationSession> = crate::convert::from_python(
            &crate::convert::with_fspaths(sessions)?,
            "calibration sessions",
        )?;
        let maximum_samples = max_canvas_megasamples
            .checked_mul(1_000_000)
            .filter(|samples| *samples > 0)
            .ok_or_else(|| PyValueError::new_err("max_canvas_megasamples must be positive"))?;
        let options = options.as_deref().map_or_else(
            || PyStackOptions::default().expanding(),
            PyStackOptions::expanding,
        );
        // Planning reads every light with the GIL released, taking it back
        // before each one to ask whether to stop.
        let raised: Mutex<Option<PyErr>> = Mutex::new(None);
        let planned = py.detach(|| {
            LiveStacker::open_fits_expanding_sessions(
                &paths,
                &sessions,
                &assignments,
                options,
                maximum_samples,
                |_, _, _, _| {
                    let stop = Python::attach(|py| {
                        let asked = py.check_signals().and_then(|()| match &cancel {
                            Some(cancel) => cancel
                                .call0(py)
                                .and_then(|value| value.bind(py).is_truthy()),
                            None => Ok(false),
                        });
                        asked.unwrap_or_else(|error| {
                            // Re-raised once planning unwinds, so the caller
                            // sees KeyboardInterrupt or their own exception.
                            *raised.lock().unwrap() = Some(error);
                            true
                        })
                    });
                    if stop {
                        seiza_stacking::Continue::No
                    } else {
                        seiza_stacking::Continue::Yes
                    }
                },
            )
        });
        if let Some(error) = raised.lock().unwrap().take() {
            return Err(error);
        }
        Ok(Self {
            inner: Some(planned.map_err(stack_error)?),
        })
    }

    /// :meth:`open_fits_with_reference_image` with per-light calibration
    /// sessions, given as :meth:`open_fits_expanding_sessions` takes them.
    /// ``channel_reference`` is the index, among ``paths``, of the light
    /// calibrated by its own session that sets normalization and noise
    /// weighting. The stack starts empty: push the lights, the channel
    /// reference among them when it belongs here. Stacks sharing the
    /// reference image, channel reference and its session put their lights on
    /// one grid, scale and weight, so one session each can be stacked apart
    /// and combined.
    #[staticmethod]
    #[pyo3(signature = (
        reference_image,
        paths,
        sessions,
        assignments,
        channel_reference,
        *,
        options=None
    ))]
    fn open_fits_sessions_with_reference_image(
        py: Python<'_>,
        reference_image: PathBuf,
        paths: Vec<PathBuf>,
        sessions: &Bound<'_, PyAny>,
        assignments: Vec<usize>,
        channel_reference: usize,
        options: Option<PyRef<'_, PyStackOptions>>,
    ) -> PyResult<Self> {
        let sessions: Vec<seiza_stacking::FileCalibrationSession> = crate::convert::from_python(
            &crate::convert::with_fspaths(sessions)?,
            "calibration sessions",
        )?;
        let options = options
            .as_ref()
            .map_or_else(StackOptions::default, |options| options.inner.clone());
        let inner = py
            .detach(move || {
                LiveStacker::open_fits_sessions_with_reference_image(
                    reference_image,
                    &paths,
                    &sessions,
                    &assignments,
                    channel_reference,
                    options,
                )
            })
            .map_err(stack_error)?;
        Ok(Self { inner: Some(inner) })
    }

    /// Reopen a versioned on-disk context and continue adding frames.
    ///
    /// The stack runs under the :class:`GpuOptions` it was saved with, or
    /// under ``gpu`` when given: ``gpu=GpuOptions(enabled=False)`` keeps
    /// every pass on the CPU. The configuration fingerprint leaves GPU
    /// options out, so it stays the same, and a context saved afterwards
    /// records ``gpu``.
    #[staticmethod]
    #[pyo3(signature = (path, *, gpu = None))]
    fn open_context(py: Python<'_>, path: PathBuf, gpu: Option<PyGpuOptions>) -> PyResult<Self> {
        let inner = py
            .detach(|| match gpu {
                Some(gpu) => LiveStacker::open_context_with_gpu(path, gpu.inner),
                None => LiveStacker::open_context(path),
            })
            .map_err(stack_error)?;
        Ok(Self { inner: Some(inner) })
    }

    /// Which of the active masters a prospective light could accept, and why
    /// each refused master was set aside. The question to ask before pushing
    /// a frame in a mode that must warn rather than fail.
    ///
    /// Returns ``(kept, dropped)``: ``kept`` names the master kinds that are
    /// loaded and acceptable (``"bias"``, ``"dark"``, ``"flat"``); ``dropped``
    /// carries one human-readable reason per refused master, each naming the
    /// differing fields and both readings.
    ///
    /// ``tolerances=None`` asks under the stack's own; see
    /// :meth:`match_tolerances`. Given tolerances replace the stack's whole:
    /// a field left unset takes the built-in default, not the stack's value.
    /// Raises :class:`StackError` for a tolerance that is NaN, infinite,
    /// negative, or a rotation above 180 degrees.
    #[pyo3(signature = (light, tolerances=None))]
    fn compatible_calibration(
        &self,
        light: &crate::calibration::PyFrameSignature,
        tolerances: Option<crate::calibration::PyMatchTolerances>,
    ) -> PyResult<(Vec<&'static str>, Vec<String>)> {
        let stacker = self.active()?;
        let tolerances = crate::calibration::tolerances_or(tolerances, stacker.match_tolerances());
        let (kept, dropped) = stacker
            .calibration()
            .compatible_for_light_with(&light.inner, &tolerances)
            .map_err(stack_error)?;
        let mut kinds = Vec::new();
        if kept.has_bias() {
            kinds.push("bias");
        }
        if kept.has_dark() {
            kinds.push("dark");
        }
        if kept.has_flat() {
            kinds.push("flat");
        }
        Ok((kinds, dropped))
    }

    /// Whether every active master accepts a prospective light: the
    /// yes-or-no form of :meth:`compatible_calibration`, asking the same
    /// questions, so it passes exactly when that drops nothing.
    ///
    /// Returns ``None`` when the light is acceptable, and always with no
    /// masters loaded. Raises :class:`StackError` naming why a master
    /// refuses it — the reading and, for a measured gap, the tolerance in
    /// force. A host that widened a gate to choose its masters asks with the
    /// same ``tolerances`` here; ``None`` means the stack's own, and given
    /// tolerances replace them as in :meth:`compatible_calibration`.
    /// Unusable tolerances raise :class:`StackError` too.
    #[pyo3(signature = (light, tolerances=None))]
    fn validate_calibration(
        &self,
        light: &crate::calibration::PyFrameSignature,
        tolerances: Option<crate::calibration::PyMatchTolerances>,
    ) -> PyResult<()> {
        let stacker = self.active()?;
        let tolerances = crate::calibration::tolerances_or(tolerances, stacker.match_tolerances());
        stacker
            .calibration()
            .validate_light_signature_with(&light.inner, &tolerances)
            .map_err(stack_error)
    }

    /// The tolerances lights are judged under now: those the stack opened
    /// with (:attr:`StackOptions.match_tolerances`) or was last given.
    fn match_tolerances(&self) -> PyResult<crate::calibration::PyMatchTolerances> {
        Ok(crate::calibration::PyMatchTolerances {
            inner: self.active()?.match_tolerances(),
        })
    }

    /// Judge the lights pushed from now on under ``tolerances``, or the
    /// defaults when ``None``.
    ///
    /// A host that widened a gate to choose its masters — a rotator that
    /// scatters more than two degrees, or a flat taken from the nearest
    /// other angle on purpose — sets the same gate here, or the light is
    /// refused when it is pushed. Frames already admitted keep the gate they
    /// were admitted under, and :meth:`reintegrate` judges each by its own,
    /// so the gate can be widened for one light and narrowed after it. A
    /// saved context keeps every gate. Raises :class:`StackError` for
    /// tolerances that are negative or not finite, and for a stack started
    /// from prepared pixels.
    /// Multiply the weight of every frame later pushed from one of these
    /// paths by its factor: the ``weight_factor`` :func:`select_frames`
    /// gives each kept light, so the stack weights each frame by its noise
    /// and its stars' spread together. Replaces any factors set before.
    /// Raises :class:`StackError` unless the stack weights by inverse noise
    /// variance, or for a factor that is not a finite positive number.
    fn set_frame_weight_factors(&mut self, factors: Vec<(PathBuf, f32)>) -> PyResult<()> {
        self.active_mut()
            .and_then(|stacker| {
                stacker.set_frame_weight_factors(
                    factors
                        .iter()
                        .map(|(path, factor)| (path.as_path(), *factor)),
                )
            })
            .map_err(stack_error)
    }

    #[pyo3(signature = (tolerances=None))]
    fn set_match_tolerances(
        &mut self,
        tolerances: Option<crate::calibration::PyMatchTolerances>,
    ) -> PyResult<()> {
        let tolerances = crate::calibration::tolerances_or_default(tolerances);
        self.active_mut()
            .and_then(|stacker| stacker.set_match_tolerances(tolerances))
            .map_err(stack_error)
    }

    /// Assign ``paths`` to session ``session`` (an index into the stack's
    /// sessions) of a stack opened with calibration sessions, as a session
    /// still being shot gains frames, so they can be pushed. A light assigned
    /// to another session, or that is a master's file, is refused, and
    /// nothing is assigned. Works on a stack reopened from its context.
    fn add_session_lights(&mut self, paths: Vec<PathBuf>, session: usize) -> PyResult<()> {
        self.active_mut()
            .and_then(|stacker| stacker.add_session_lights(&paths, session))
            .map_err(stack_error)
    }

    /// Atomically checkpoint this live stack without consuming it.
    fn save_context(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        let stacker = self.active()?;
        py.detach(|| stacker.save_context(path))
            .map_err(stack_error)
    }

    #[getter]
    fn accepted_frames(&self) -> PyResult<u32> {
        Ok(self.active()?.view().accepted_frames)
    }

    #[getter]
    fn rejected_frames(&self) -> PyResult<u32> {
        Ok(self.active()?.view().rejected_frames)
    }

    /// The factor every light is binned by after calibration, as
    /// :attr:`StackOptions.bin_factor` set it: the live view, snapshots and
    /// each frame's mapping are on the binned grid.
    #[getter]
    fn bin_factor(&self) -> PyResult<u32> {
        Ok(self.active()?.bin_factor())
    }

    /// False for a stack aligned to a separate reference image, which starts
    /// with no accepted frames.
    #[getter]
    fn reference_integrated(&self) -> PyResult<bool> {
        Ok(self.active()?.reference_is_integrated())
    }

    /// The reference frame's noise in each channel, measured as each pushed
    /// frame's is: the unit of frame weights. Empty under equal weighting.
    #[getter]
    fn reference_noise(&self) -> PyResult<Vec<f32>> {
        Ok(self.active()?.reference_noise().to_vec())
    }

    /// The reference frame's mapping onto the stack grid, the identity, in
    /// the same form as :attr:`FrameDisposition.mapping`.
    #[getter]
    fn reference_mapping(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let json = serde_json::to_string(&self.active()?.reference_mapping())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        json_object(py, &json)
    }

    fn push_fits(&mut self, py: Python<'_>, path: PathBuf) -> PyResult<PyFrameDisposition> {
        if self
            .active()?
            .input_paths()
            .iter()
            .any(|input| paths_refer_to_same_file(input, &path))
        {
            return Err(PyValueError::new_err(format!(
                "FITS frame {} has already been used by this stack",
                path.display()
            )));
        }
        let disposition = py
            .detach(|| self.active_mut()?.push_fits(&path))
            .map_err(stack_error)?;
        Ok(PyFrameDisposition::from_rust(Some(path), disposition))
    }

    /// Stack many paths at once, preparing several frames in parallel.
    ///
    /// Reads, calibration, registration and normalization overlap across
    /// frames while integration stays in the order given, so the result is
    /// identical to pushing the same paths one at a time — measured 2.0x
    /// faster on local storage and 3.0x with a 300ms read latency.
    ///
    /// Returns the per-frame dispositions in order and a summary. A path that
    /// cannot be read, or that repeats one already stacked, is reported in
    /// place with `accepted` false and a reason, and the run carries on; check
    /// the summary's `failed` count rather than assuming success.
    ///
    /// `workers` is the read concurrency as well as the compute concurrency.
    /// Leave it unset for local frames; raise it when the frames are remote,
    /// since this library cannot tell a network mount from a local disk.
    ///
    /// `normalized_full_scale` puts a frame the file declares as normalized —
    /// `bounds="0:1"`, as PixInsight writes — onto that scale as it is read.
    /// Pass 65535.0 when the other frames are 16-bit camera data, or leave it
    /// unset to keep every sample exactly as stored.
    #[pyo3(signature = (paths, workers=None, max_in_flight_bytes=None, normalized_full_scale=None))]
    fn push_fits_pipelined(
        &mut self,
        py: Python<'_>,
        paths: Vec<PathBuf>,
        workers: Option<usize>,
        max_in_flight_bytes: Option<usize>,
        normalized_full_scale: Option<f32>,
    ) -> PyResult<(Vec<PyFrameDisposition>, PyPipelineReport)> {
        let mut options = PipelineOptions {
            workers,
            normalized_full_scale,
            ..PipelineOptions::default()
        };
        if let Some(bytes) = max_in_flight_bytes {
            options.max_in_flight_bytes = bytes;
        }

        // The callback runs on the calling thread, so collecting here and
        // building the Python objects afterwards keeps the GIL out of the
        // stacking loop entirely.
        let mut outcomes: Vec<(PathBuf, Result<FrameDisposition, String>)> = Vec::new();
        let report = py
            .detach(|| {
                let stacker = self.active_mut()?;
                stacker.push_fits_pipelined(&paths, &options, |path, outcome| {
                    outcomes.push((
                        path.to_path_buf(),
                        outcome.map_err(|error| error.to_string()),
                    ));
                    seiza_stacking::Continue::Yes
                })
            })
            .map_err(stack_error)?;

        let dispositions = outcomes
            .into_iter()
            .map(|(path, outcome)| match outcome {
                Ok(disposition) => PyFrameDisposition::from_rust(Some(path), disposition),
                Err(message) => PyFrameDisposition::failed(path, message),
            })
            .collect();
        Ok((dispositions, PyPipelineReport::from_rust(report)))
    }

    /// Push an already linear, calibrated, and channel-compatible NumPy frame.
    fn push(
        &mut self,
        py: Python<'_>,
        image: PyReadonlyArrayDyn<'_, f32>,
    ) -> PyResult<PyFrameDisposition> {
        let image = linear_image(image)?;
        let disposition = py
            .detach(|| self.active_mut()?.push_linear(image))
            .map_err(stack_error)?;
        Ok(PyFrameDisposition::from_rust(None, disposition))
    }

    /// Copy the current accumulator into an immutable Python snapshot.
    /// Read how deep this stack is, without copying the accumulator.
    ///
    /// Returns ``None`` when the frame is too small or too little of it is
    /// covered to measure — an ordinary answer early in a build, not an error.
    /// Call it at the depths :func:`checkpoint_depths` names.
    fn measure_depth(&self, py: Python<'_>) -> PyResult<Option<PySnrSample>> {
        let stacker = self.active()?;
        Ok(py
            .detach(|| stacker.measure_depth())
            .map(|sample| PySnrSample { inner: sample }))
    }

    /// The lens distortion an expanded canvas was planned through, as a
    /// dict, or ``None`` when planning measured none.
    #[getter]
    fn expanded_lens<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, pyo3::types::PyDict>>> {
        let Some(lens) = self.active()?.expanded_lens() else {
            return Ok(None);
        };
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("center_x", lens.center_x)?;
        dict.set_item("center_y", lens.center_y)?;
        dict.set_item("decenter_pixels", lens.decenter_pixels)?;
        dict.set_item("k1", lens.k1)?;
        dict.set_item("k2", lens.k2)?;
        dict.set_item("largest_shift_pixels", lens.largest_shift_pixels)?;
        dict.set_item("overlap_rms_pixels", lens.overlap_rms_pixels)?;
        dict.set_item(
            "undistorted_overlap_rms_pixels",
            lens.undistorted_overlap_rms_pixels,
        )?;
        dict.set_item("focal_length_pixels", lens.focal_length_pixels)?;
        let regions = if let Some(cells) = lens.sensor_regions {
            let regions = pyo3::types::PyList::empty(py);
            for cell in cells {
                if let Some(cell) = cell {
                    let stats = pyo3::types::PyDict::new(py);
                    stats.set_item("panels", cell.panels)?;
                    stats.set_item("pairs", cell.pairs)?;
                    stats.set_item("rms_pixels", cell.rms_pixels)?;
                    regions.append(stats)?;
                } else {
                    regions.append(py.None())?;
                }
            }
            Some(regions)
        } else {
            None
        };
        dict.set_item("sensor_regions", regions)?;
        Ok(Some(dict))
    }

    /// What planning an expanded canvas noted: first, when lights did not
    /// join the canvas, how many, and the most that those matching a panel
    /// overlapped it against ``minimum_overlap``; then why it skipped
    /// fitting one lens to every panel (their camera or optics differ, or
    /// their headers do not say), or why it kept its first plan when the
    /// lens-corrected one failed. Empty for an ordinary stack and a reopened
    /// context.
    #[getter]
    fn expansion_planning_notes(&self) -> PyResult<Vec<String>> {
        Ok(self.active()?.expansion_planning_notes().to_vec())
    }

    /// What preparing this stack's frames needs, frame by frame, for a
    /// caller planning its memory, as a dict: ``worker_bytes`` for each
    /// worker, which prepares one frame while it holds the one it prepared
    /// before; ``integration_bytes`` for the frame being integrated; and
    /// ``sequential_bytes`` for preparing one frame at a time. A caller
    /// naming ``workers`` for :meth:`push_fits_pipelined` can plan on about
    /// ``workers`` times ``worker_bytes`` plus ``integration_bytes``, besides
    /// the stack itself and its masters; a derived count follows the same
    /// frame sizes. An ordinary stack's frames are costed at its reference's
    /// size; a frame joining an expanded canvas at the largest frame planning
    /// read, landing at any rotation and scale the acceptance admits, rather
    /// than at the canvas's size. A reopened context costs it by its largest
    /// panel.
    #[getter]
    fn pipeline_memory<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let memory = self.active()?.pipeline_memory();
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("worker_bytes", memory.worker_bytes)?;
        dict.set_item("integration_bytes", memory.integration_bytes)?;
        dict.set_item("sequential_bytes", memory.sequential_bytes)?;
        Ok(dict)
    }

    fn snapshot(&self, py: Python<'_>) -> PyResult<PyStackSnapshot> {
        let stacker = self.active()?;
        let snapshot = py.detach(|| stacker.snapshot()).map_err(stack_error)?;
        Ok(PyStackSnapshot::of(stacker, snapshot))
    }

    /// How much of each pixel's integrated observations came from clipped
    /// raw pixels, from 0 to 1, as a `(height, width)` array on the stack's
    /// grid, for `neutralize_clipped`; `None` when no integrated frame
    /// clipped, their saturation level was unknown, or ``track_clipping``
    /// was disabled in the stack options.
    fn clipped_fraction<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, numpy::PyArrayDyn<f32>>>> {
        let stacker = self.active()?;
        py.detach(|| stacker.clipped_fraction())
            .map(|map| crate::arrays::image_array(py, &map))
            .transpose()
    }

    /// Write the running stack as linear 32-bit FITS (or XISF for a
    /// ``.xisf`` path), with the reference frame's headers, and carry on
    /// stacking. Lighter than ``snapshot().write_fits(path)``: it copies only
    /// the mean. The path may not be one of the stack's inputs or masters.
    fn write_fits(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        let stacker = self.active()?;
        check_output_path(&stacker.protected_paths(), &path)?;
        py.detach(|| {
            let snapshot = stacker.export_snapshot()?;
            write_stack_export_fits_f32(path, &snapshot, stacker.reference_headers())
        })
        .map_err(stack_error)
    }

    /// What the stack is: its size and counts, the fingerprint of its
    /// options, masters and input mode, the files it has used, its
    /// reference frame, and whether it can be reintegrated.
    fn state(&self) -> PyResult<PyLiveStackState> {
        let stacker = self.active()?;
        let view = stacker.view();
        Ok(PyLiveStackState {
            configuration_fingerprint: stacker.configuration_fingerprint().to_owned(),
            width: view.width,
            height: view.height,
            channels: view.channels,
            accepted_frames: view.accepted_frames,
            rejected_frames: view.rejected_frames,
            input_mode: stacker.input_mode().as_str(),
            input_paths: stacker.input_paths().to_vec(),
            reference_frame: crate::calibration::PyFrameMetadata {
                inner: stacker.reference_metadata().clone(),
            },
            reference_integrated: stacker.reference_is_integrated(),
            reference_image_path: stacker.reference_image_path().map(Path::to_path_buf),
            reintegration_unavailable: stacker.reintegration_unavailable(),
        })
    }

    /// Replace the masters that calibrate frames pushed from now on. Each
    /// is optional; passing none clears them. ``dark_exposure_seconds``
    /// overrides the dark's own exposure. Every file is read and checked
    /// against the reference before anything changes, and frames already
    /// stacked are not calibrated again. Raises :class:`StackError` for a
    /// stack started from arrays.
    #[pyo3(signature = (*, bias=None, dark=None, flat=None, dark_exposure_seconds=None))]
    fn set_calibration_fits(
        &mut self,
        py: Python<'_>,
        bias: Option<PathBuf>,
        dark: Option<PathBuf>,
        flat: Option<PathBuf>,
        dark_exposure_seconds: Option<f64>,
    ) -> PyResult<()> {
        validate_exposure_override(dark.as_ref(), dark_exposure_seconds, "dark")?;
        py.detach(|| {
            self.active_mut()?.set_calibration_from_fits_paths(
                bias.as_deref(),
                dark.as_deref(),
                flat.as_deref(),
                dark_exposure_seconds,
            )
        })
        .map_err(stack_error)
    }

    /// Keep each frame admitted from now on in a scratch file, registered but
    /// not normalized, so :meth:`reintegrate` and :meth:`reintegrate_drizzled`
    /// read it back instead of calibrating, demosaicing and resampling the
    /// frame's source again; the result is the same either way. Call it
    /// before pushing frames. The files take about four bytes per output
    /// sample per admitted frame, a sixteenth more under local background
    /// normalization, in a new directory inside ``scratch_directory`` (the
    /// system temporary directory by default) that is removed when the
    /// stacker is finished or freed. A stack that integrates Bayer photosites
    /// keeps each frame's photosites. A stack that cannot be reintegrated
    /// keeps nothing.
    #[pyo3(signature = (*, scratch_directory=None))]
    fn retain_frames_for_reintegration(
        &mut self,
        py: Python<'_>,
        scratch_directory: Option<PathBuf>,
    ) -> PyResult<()> {
        py.detach(|| {
            self.active_mut()?
                .retain_frames_for_reintegration(scratch_directory.as_deref())
        })
        .map_err(stack_error)
    }

    /// Integrate every admitted frame again with three-pass, leave-one-out
    /// rejection, which removes trails in the reference and warm-up frames
    /// that online rejection cannot revisit. Each frame is reread from its
    /// source file, unless :meth:`retain_frames_for_reintegration` kept it;
    /// prepared frames wait in ``scratch_directory`` (the system temporary
    /// directory by default) between passes. The live stack is left as it
    /// was.
    ///
    /// ``frames`` integrates only the admitted frames read from those
    /// source files, in that order, each normalized and weighted as in a
    /// reintegration of every frame, so stacks of disjoint subsets share one
    /// grid and one normalization. A path the stack did not admit, an empty
    /// list or a frame named twice raises :class:`StackError`.
    #[pyo3(signature = (*, sigma_low=3.0, sigma_high=3.0, scratch_directory=None, frames=None))]
    fn reintegrate(
        &self,
        py: Python<'_>,
        sigma_low: f32,
        sigma_high: f32,
        scratch_directory: Option<PathBuf>,
        frames: Option<Vec<PathBuf>>,
    ) -> PyResult<PyStackSnapshot> {
        let stacker = self.active()?;
        let options = batch_options(sigma_low, sigma_high, scratch_directory)?;
        let result = py
            .detach(|| match &frames {
                Some(frames) => stacker.reintegrate_frames(frames, &options, |_, _, _| {}),
                None => stacker.reintegrate(&options, |_, _, _| {}),
            })
            .map_err(stack_error)?;
        let mut snapshot = PyStackSnapshot::of(stacker, result.snapshot);
        snapshot.final_samples = Some(result.frames);
        Ok(snapshot)
    }

    /// :meth:`reintegrate`, also drizzling every admitted frame onto a grid
    /// ``scale`` (1 to 4) times finer than the reference, as PixInsight's
    /// DrizzleIntegration does. A pixel the integration rejected is left
    /// out; Bayer frames drop each photosite into its own colour.
    /// ``drop_shrink`` is each drop's side in source pixels, by default 0.9
    /// for monochrome and 1.0 for Bayer frames. A stack binned by ``b`` (see
    /// :attr:`bin_factor`) drops its frames' sensor pixels, so ``scale=b``
    /// gives the sensor's resolution. Returns the reintegrated stack and the
    /// drizzled one.
    #[pyo3(signature = (
        *,
        scale=1,
        drop_shrink=None,
        sigma_low=3.0,
        sigma_high=3.0,
        scratch_directory=None
    ))]
    fn reintegrate_drizzled(
        &self,
        py: Python<'_>,
        scale: u32,
        drop_shrink: Option<f32>,
        sigma_low: f32,
        sigma_high: f32,
        scratch_directory: Option<PathBuf>,
    ) -> PyResult<(PyStackSnapshot, PyDrizzleResult)> {
        let stacker = self.active()?;
        let options = batch_options(sigma_low, sigma_high, scratch_directory)?;
        let drizzle = DrizzleOptions { scale, drop_shrink };
        drizzle
            .validate()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let (result, drizzled) = py
            .detach(|| stacker.reintegrate_drizzled(&options, &drizzle, |_, _, _| {}))
            .map_err(stack_error)?;
        let drizzled = PyDrizzleResult {
            final_samples: Some(result.frames.clone()),
            inner: drizzled,
            accepted_frames: result.snapshot.accepted_frames,
            rejected_frames: result.snapshot.rejected_frames,
            reference_headers: stacker.reference_headers().to_vec(),
            input_paths: stacker.protected_paths(),
        };
        let mut snapshot = PyStackSnapshot::of(stacker, result.snapshot);
        snapshot.final_samples = Some(result.frames);
        Ok((snapshot, drizzled))
    }

    /// :meth:`reintegrate` at the sensor's full resolution: every admitted
    /// frame of a binned stack read again unbinned and integrated onto a
    /// grid :attr:`bin_factor` times as fine. No transform is searched for
    /// again; each is carried exactly from the binned grid. With ``refine``,
    /// a single field detects every frame's stars at full resolution and
    /// refits each transform from that seed, and an expanded canvas refits
    /// each frame against the canvas the other frames build at full
    /// resolution. Returns the stack, whose ``write_fits`` carries the WCS
    /// to the finer grid; how many frames were refined; and the frames'
    /// median registration RMS in the sensor's pixels, None when no frame's
    /// is known.
    #[pyo3(signature = (*, refine=true, sigma_low=3.0, sigma_high=3.0, scratch_directory=None))]
    fn reintegrate_full_resolution(
        &self,
        py: Python<'_>,
        refine: bool,
        sigma_low: f32,
        sigma_high: f32,
        scratch_directory: Option<PathBuf>,
    ) -> PyResult<(PyStackSnapshot, usize, Option<f64>)> {
        let stacker = self.active()?;
        let options = batch_options(sigma_low, sigma_high, scratch_directory)?;
        let full = py
            .detach(|| stacker.reintegrate_full_resolution(&options, refine, |_, _, _| {}))
            .map_err(stack_error)?;
        Ok((
            PyStackSnapshot {
                final_samples: Some(full.result.frames),
                inner: full.result.snapshot,
                reference_headers: full.reference_headers,
                input_paths: stacker.protected_paths(),
            },
            full.refined_frames,
            full.registration_rms_pixels,
        ))
    }

    /// Consume the live stack and reintegrate its admitted frames, releasing
    /// its accumulator first. Returns the same result as ``reintegrate()``.
    /// After replay starts the stack is finished, including on failure.
    #[pyo3(signature = (*, sigma_low=3.0, sigma_high=3.0, scratch_directory=None))]
    fn finish_reintegration(
        &mut self,
        py: Python<'_>,
        sigma_low: f32,
        sigma_high: f32,
        scratch_directory: Option<PathBuf>,
    ) -> PyResult<PyStackSnapshot> {
        let options = batch_options(sigma_low, sigma_high, scratch_directory)?;
        let stacker = self.inner.take().ok_or_else(finished_error)?;
        let reference_headers = stacker.reference_headers().to_vec();
        let input_paths = stacker.protected_paths();
        let result = py
            .detach(|| stacker.finish_reintegration(&options, |_, _, _| {}))
            .map_err(stack_error)?;
        Ok(PyStackSnapshot {
            final_samples: Some(result.frames),
            inner: result.snapshot,
            reference_headers,
            input_paths,
        })
    }

    /// Consume the accumulator, optionally write a linear FITS file, and return its arrays.
    #[pyo3(signature = (output=None))]
    fn finish(&mut self, py: Python<'_>, output: Option<PathBuf>) -> PyResult<PyStackSnapshot> {
        let input_paths = self.active()?.protected_paths();
        if let Some(output) = &output {
            check_output_path(&input_paths, output)?;
        }
        let stacker = self.inner.take().ok_or_else(finished_error)?;
        let reference_headers = stacker.reference_headers().to_vec();
        let snapshot = py
            .detach(|| {
                let snapshot = stacker.into_snapshot()?;
                if let Some(output) = output {
                    write_fits_f32(output, &snapshot, &reference_headers)?;
                }
                Ok::<_, seiza_stacking::Error>(snapshot)
            })
            .map_err(stack_error)?;
        Ok(PyStackSnapshot {
            final_samples: None,
            inner: snapshot,
            reference_headers,
            input_paths,
        })
    }

    fn __repr__(&self) -> String {
        match self.inner.as_ref() {
            Some(stacker) => {
                let view = stacker.view();
                format!(
                    "LiveStacker(shape={}x{}x{}, accepted_frames={}, rejected_frames={})",
                    view.width,
                    view.height,
                    view.channels,
                    view.accepted_frames,
                    view.rejected_frames,
                )
            }
            None => "LiveStacker(finished=True)".into(),
        }
    }
}

impl PyLiveStacker {
    fn active(&self) -> PyResult<&LiveStacker> {
        self.inner.as_ref().ok_or_else(finished_error)
    }

    fn active_mut(&mut self) -> Result<&mut LiveStacker, seiza_stacking::Error> {
        self.inner.as_mut().ok_or_else(|| {
            seiza_stacking::Error::Stack("live stack has already been finished".into())
        })
    }
}

fn finished_error() -> PyErr {
    PyRuntimeError::new_err("live stack has already been finished")
}

#[pyclass(frozen, name = "MasterResult", module = "seiza")]
pub(crate) struct PyMasterResult {
    #[pyo3(get)]
    output: PathBuf,
    #[pyo3(get)]
    kind: String,
    #[pyo3(get)]
    width: usize,
    #[pyo3(get)]
    height: usize,
    #[pyo3(get)]
    channels: usize,
    #[pyo3(get)]
    input_frames: usize,
    #[pyo3(get)]
    accepted_samples: u64,
    #[pyo3(get)]
    rejected_samples: u64,
    #[pyo3(get)]
    fallback_pixels: u64,
    #[pyo3(get)]
    defect_pixels_replaced: u64,
    #[pyo3(get)]
    experimental_flat_samples_replaced: u64,
    #[pyo3(get)]
    bias_subtracted: bool,
    #[pyo3(get)]
    dark_subtracted: bool,
    #[pyo3(get)]
    normalized: bool,
    #[pyo3(get)]
    exposure_seconds: Option<f64>,
    input_statistics: Vec<(u64, u64)>,
    /// Samples star masking left out, across every input.
    #[pyo3(get)]
    masked_samples: u64,
    /// The samples star masking left out of each accepted input, in the
    /// order of `input_statistics`.
    #[pyo3(get)]
    input_masked_samples: Vec<u64>,
    /// The rejection the build used: `NONE`, `MEDIAN_MAD` or `LEAVE_ONE_OUT`.
    #[pyo3(get)]
    rejection_method: &'static str,
    flat_star_masking_statistics: Option<FlatStarMaskingStatistics>,
    /// The inputs the build set aside, each as `(path, reason)`.
    #[pyo3(get)]
    skipped_inputs: Vec<(PathBuf, String)>,
    /// The inputs the build used, in the order of `input_statistics`.
    #[pyo3(get)]
    input_paths: Vec<PathBuf>,
}

/// Star masking for sky flats: what :func:`build_flat` leaves out of each
/// flat before it normalizes and combines them.
///
/// Stars brighter than `detection_sigma` above the sky are masked out to
/// `halo_radius_factor` times their size, and at least
/// `minimum_radius_pixels`. `saturation_level`, in the inputs' raw units,
/// marks saturated patches; by default it comes from `SATURATE`, `SATLEVEL`
/// or the FITS encoding. Every pixel must keep at least
/// `minimum_clean_samples` unmasked inputs (two or more).
#[pyclass(frozen, name = "FlatStarMasking", module = "seiza")]
pub(crate) struct PyFlatStarMasking {
    #[pyo3(get)]
    detection_sigma: f32,
    #[pyo3(get)]
    halo_radius_factor: f32,
    #[pyo3(get)]
    minimum_radius_pixels: f32,
    #[pyo3(get)]
    saturation_level: Option<f32>,
    #[pyo3(get)]
    minimum_clean_samples: usize,
}

impl From<&FlatStarMaskingOptions> for PyFlatStarMasking {
    fn from(options: &FlatStarMaskingOptions) -> Self {
        Self {
            detection_sigma: options.detection_sigma,
            halo_radius_factor: options.halo_radius_factor,
            minimum_radius_pixels: options.minimum_radius_pixels,
            saturation_level: options.saturation_level,
            minimum_clean_samples: options.minimum_clean_samples,
        }
    }
}

impl From<&PyFlatStarMasking> for FlatStarMaskingOptions {
    fn from(options: &PyFlatStarMasking) -> Self {
        Self {
            detection_sigma: options.detection_sigma,
            halo_radius_factor: options.halo_radius_factor,
            minimum_radius_pixels: options.minimum_radius_pixels,
            saturation_level: options.saturation_level,
            minimum_clean_samples: options.minimum_clean_samples,
        }
    }
}

#[pymethods]
impl PyFlatStarMasking {
    #[new]
    #[pyo3(signature = (
        *,
        detection_sigma=None,
        halo_radius_factor=None,
        minimum_radius_pixels=None,
        saturation_level=None,
        minimum_clean_samples=None
    ))]
    fn new(
        detection_sigma: Option<f32>,
        halo_radius_factor: Option<f32>,
        minimum_radius_pixels: Option<f32>,
        saturation_level: Option<f32>,
        minimum_clean_samples: Option<usize>,
    ) -> Self {
        let defaults = FlatStarMaskingOptions::default();
        Self {
            detection_sigma: detection_sigma.unwrap_or(defaults.detection_sigma),
            halo_radius_factor: halo_radius_factor.unwrap_or(defaults.halo_radius_factor),
            minimum_radius_pixels: minimum_radius_pixels.unwrap_or(defaults.minimum_radius_pixels),
            saturation_level: saturation_level.or(defaults.saturation_level),
            minimum_clean_samples: minimum_clean_samples.unwrap_or(defaults.minimum_clean_samples),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "FlatStarMasking(detection_sigma={}, halo_radius_factor={}, minimum_radius_pixels={}, saturation_level={:?}, minimum_clean_samples={})",
            self.detection_sigma,
            self.halo_radius_factor,
            self.minimum_radius_pixels,
            self.saturation_level,
            self.minimum_clean_samples
        )
    }
}

#[pymethods]
impl PyMasterResult {
    #[getter]
    fn input_statistics(&self) -> Vec<(u64, u64)> {
        self.input_statistics.clone()
    }

    /// What flat star masking did, or `None` when it did not run: a dict
    /// with the `options` used (a :class:`FlatStarMasking`),
    /// `masked_samples`, `masked_pixels`, the `minimum_clean_samples` and
    /// `maximum_clean_samples` any pixel kept, `low_coverage_samples`,
    /// `unmasked_saturation_samples` and `unknown_saturation_inputs`.
    #[getter]
    fn flat_star_masking<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, pyo3::types::PyDict>>> {
        let Some(statistics) = &self.flat_star_masking_statistics else {
            return Ok(None);
        };
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("options", PyFlatStarMasking::from(&statistics.options))?;
        dict.set_item("masked_samples", statistics.masked_samples)?;
        dict.set_item("masked_pixels", statistics.masked_pixels)?;
        dict.set_item("minimum_clean_samples", statistics.minimum_clean_samples)?;
        dict.set_item("maximum_clean_samples", statistics.maximum_clean_samples)?;
        dict.set_item("low_coverage_samples", statistics.low_coverage_samples)?;
        dict.set_item(
            "unmasked_saturation_samples",
            statistics.unmasked_saturation_samples,
        )?;
        dict.set_item(
            "unknown_saturation_inputs",
            statistics.unknown_saturation_inputs,
        )?;
        Ok(Some(dict))
    }

    fn __repr__(&self) -> String {
        format!(
            "MasterResult(kind={:?}, output={:?}, input_frames={}, rejected_samples={})",
            self.kind, self.output, self.input_frames, self.rejected_samples,
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    images,
    output,
    *,
    options=None,
    bias=None,
    dark=None,
    flat=None,
    dark_exposure_seconds=None,
    reference_image=None,
    reference="first",
    defects="auto",
    select=false
))]
#[allow(clippy::too_many_arguments)]
fn stack_fits(
    py: Python<'_>,
    images: Vec<PathBuf>,
    output: PathBuf,
    options: Option<PyRef<'_, PyStackOptions>>,
    bias: Option<PathBuf>,
    dark: Option<PathBuf>,
    flat: Option<PathBuf>,
    dark_exposure_seconds: Option<f64>,
    reference_image: Option<PathBuf>,
    reference: &str,
    defects: &str,
    select: bool,
) -> PyResult<PyStackResult> {
    if images.len() < 2 {
        return Err(PyValueError::new_err(
            "stack_fits requires at least two light frames",
        ));
    }
    let automatic = match reference {
        "first" => false,
        "auto" => true,
        other => {
            return Err(PyValueError::new_err(format!(
                "reference must be \"first\" or \"auto\", not {other:?}"
            )));
        }
    };
    let learn_defects = match defects {
        "auto" => dark.is_none(),
        "on" => true,
        "off" => false,
        other => {
            return Err(PyValueError::new_err(format!(
                "defects must be \"auto\", \"on\" or \"off\", not {other:?}"
            )));
        }
    };
    validate_exposure_override(dark.as_ref(), dark_exposure_seconds, "dark")?;
    validate_output_path(
        &images,
        &output,
        [bias.as_ref(), dark.as_ref(), flat.as_ref()],
    )?;
    if let Some(reference_image) = &reference_image {
        // The reference image may be one of the lights, but not a master or
        // the output.
        if paths_refer_to_same_file(reference_image, &output) {
            return Err(PyValueError::new_err(
                "output path must not refer to the reference image",
            ));
        }
        let paths = std::iter::once(reference_image.clone())
            .chain(
                [bias.clone(), dark.clone(), flat.clone()]
                    .into_iter()
                    .flatten(),
            )
            .collect::<Vec<_>>();
        validate_distinct_paths(&paths)?;
    }
    let mut options = options
        .as_ref()
        .map_or_else(StackOptions::default, |options| options.inner.clone());
    py.detach(move || {
        let calibration = load_calibration(bias, dark, flat, dark_exposure_seconds)?;
        let images = images;
        // The lights that may become the reference light, best first. With
        // a reference image, the next ones stand in when the best does not
        // align to it.
        let mut candidates = vec![0];
        let mut selection = None;
        if select {
            // Keep only the lights that are not outliers, the best of them
            // first, and weight each by its noise and its stars' spread.
            let (_, scores) = seiza_stacking::choose_reference(&images, 8)?;
            let chosen = seiza_stacking::select_frames(
                &scores,
                &seiza_stacking::FrameSelectionOptions::default(),
            )?;
            let kept = scores
                .iter()
                .enumerate()
                .map(|(index, score)| score.clone().filter(|_| chosen.verdicts[index].is_ok()))
                .collect::<Vec<_>>();
            candidates = seiza_stacking::rank_references(&kept);
            if candidates.is_empty() {
                return Err(seiza_stacking::Error::Stack(
                    "frame selection kept no light".into(),
                ));
            }
            candidates.truncate(CHANNEL_REFERENCE_ATTEMPTS);
            if options.weighting.is_equal() {
                options.weighting = seiza_stacking::FrameWeighting::inverse_noise_variance();
            }
            selection = Some((chosen, scores));
        } else if automatic {
            let (_, scores) = seiza_stacking::choose_reference(&images, 8)?;
            candidates = seiza_stacking::rank_references(&scores);
            candidates.truncate(CHANNEL_REFERENCE_ATTEMPTS);
        }
        // Without a master dark the lights keep their hot pixels: learn
        // them from the lights, best reference first, as the CLI does,
        // unless the options already carry a map.
        if learn_defects && options.defects.is_none() {
            let mut ordered = images.clone();
            let best = ordered.remove(candidates[0]);
            ordered.insert(0, best);
            let map = seiza_stacking::detect_defects(
                &ordered,
                &calibration,
                &DefectDetectionOptions {
                    gpu: options.gpu,
                    ..DefectDetectionOptions::default()
                },
            )?;
            options.defects = (!map.is_empty()).then_some(map);
        }
        // The reference light goes first. Without a reference image it is
        // the stack's reference; with one, it sets only normalization and
        // noise weighting and is stacked like the rest.
        let (mut stacker, chosen) = match &reference_image {
            Some(reference_image) => {
                let (stacker, used) = LiveStacker::with_reference_image_candidates(
                    FitsFrame::open(reference_image)?,
                    candidates
                        .iter()
                        .map(|&index| FitsFrame::open(&images[index])),
                    calibration,
                    options,
                    |_, _| {},
                )?;
                (stacker, candidates[used])
            }
            None => (
                LiveStacker::new(
                    FitsFrame::open(&images[candidates[0]])?,
                    calibration,
                    options,
                )?,
                candidates[0],
            ),
        };
        let mut selected = None;
        if let Some((chosen_lights, _)) = &selection {
            let factors = chosen_lights
                .kept()
                .filter_map(|index| {
                    chosen_lights
                        .weight_factor(index, chosen)
                        .map(|factor| (images[index].as_path(), factor))
                })
                .collect::<Vec<_>>();
            stacker.set_frame_weight_factors(factors)?;
            selected = Some(PyFrameSelection::from_rust(chosen_lights, Some(chosen)));
        }
        let kept = selection
            .as_ref()
            .map(|(chosen_lights, _)| {
                chosen_lights
                    .verdicts
                    .iter()
                    .map(Result::is_ok)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_else(|| vec![true; images.len()]);
        let mut images = images
            .into_iter()
            .zip(kept)
            .enumerate()
            .filter(|(index, (_, kept))| *kept || *index == chosen)
            .map(|(index, (path, _))| (index, path))
            .collect::<Vec<_>>();
        let position = images
            .iter()
            .position(|(index, _)| *index == chosen)
            .expect("the reference light is kept");
        let (_, reference_light) = images.remove(position);
        let mut images = images.into_iter().map(|(_, path)| path).collect::<Vec<_>>();
        images.insert(0, reference_light.clone());
        let lights = &images[usize::from(reference_image.is_none())..];
        let mut frames = Vec::new();
        for path in lights {
            let frame = FitsFrame::open(path)?;
            frames.push(PyFrameDisposition::from_rust(
                Some(path.clone()),
                stacker.push(frame)?,
            ));
        }
        if stacker.view().accepted_frames == 0 {
            return Err(seiza_stacking::Error::Stack(
                "no light frames were accepted against the reference image".into(),
            ));
        }
        let headers = stacker.reference_headers().to_vec();
        let snapshot = stacker.into_snapshot()?;
        write_fits_f32(&output, &snapshot, &headers)?;
        Ok(PyStackResult {
            output,
            accepted_frames: snapshot.accepted_frames,
            rejected_frames: snapshot.rejected_frames,
            width: snapshot.image.width,
            height: snapshot.image.height,
            channels: snapshot.image.channels,
            reference_light,
            frames,
            selection: selected,
        })
    })
    .map_err(stack_error)
}

/// Learn a sensor's hot and dead pixels from its lights, as the CLI's
/// ``--defects`` does, for lights with no master dark to subtract them.
/// Up to ``maximum_frames`` of the images, evenly spaced, are read and
/// calibrated with the optional masters. A pixel is a defect when it stands
/// ``sigma`` from its same-colour neighbours, the same way, in
/// ``persistence`` of those lights, and its neighbours do not rise as a
/// star's do; the lights must have moved on the sensor, by dithering or
/// drift, for a star to be told from a defect. Shared-master detection skips
/// lights it cannot read or calibrate. With ``sessions`` and ``assignments``,
/// a read or calibration failure for an assigned sample raises StackError.
/// Both skip lights of a different size and return an empty map for fewer
/// than three examined lights. Give the map to
/// :class:`StackOptions` to have it repaired in every light. ``gpu``, a
/// :class:`GpuOptions`, says whether each light is screened on the GPU.
#[pyfunction]
#[pyo3(signature = (
    images,
    *,
    bias=None,
    dark=None,
    flat=None,
    dark_exposure_seconds=None,
    sigma=5.0,
    persistence=0.6,
    maximum_frames=16,
    gpu=None,
    sessions=None,
    assignments=None
))]
#[allow(clippy::too_many_arguments)]
fn detect_defects(
    py: Python<'_>,
    images: Vec<PathBuf>,
    bias: Option<PathBuf>,
    dark: Option<PathBuf>,
    flat: Option<PathBuf>,
    dark_exposure_seconds: Option<f64>,
    sigma: f32,
    persistence: f32,
    maximum_frames: usize,
    gpu: Option<PyGpuOptions>,
    sessions: Option<&Bound<'_, PyAny>>,
    assignments: Option<Vec<usize>>,
) -> PyResult<PyDefectMap> {
    validate_exposure_override(dark.as_ref(), dark_exposure_seconds, "dark")?;
    let options = DefectDetectionOptions {
        sigma,
        persistence,
        maximum_frames,
        gpu: PyGpuOptions::or_default(gpu),
    };
    let plan = match (sessions, assignments) {
        (None, None) => None,
        (Some(sessions), Some(indices)) if bias.is_none() && dark.is_none() && flat.is_none() => {
            let recipes: Vec<seiza_stacking::FileCalibrationSession> = crate::convert::from_python(
                &crate::convert::with_fspaths(sessions)?,
                "calibration sessions",
            )?;
            Some((recipes, indices))
        }
        _ => {
            return Err(PyValueError::new_err(
                "provide both sessions and assignments and omit shared masters for session defect detection",
            ));
        }
    };
    py.detach(move || {
        if let Some((sessions, assignments)) = plan {
            return seiza_stacking::detect_session_defects(
                &images,
                &sessions,
                &assignments,
                &options,
            );
        }
        let calibration = load_calibration(bias, dark, flat, dark_exposure_seconds)?;
        seiza_stacking::detect_defects(&images, &calibration, &options)
    })
    .map(|inner| PyDefectMap { inner })
    .map_err(stack_error)
}

/// Return indices for planning and pushing a mosaic in newest-first order.
#[pyfunction(name = "mosaic_order")]
fn py_mosaic_order(py: Python<'_>, images: Vec<PathBuf>) -> PyResult<Vec<usize>> {
    py.detach(|| seiza_stacking::mosaic_order(&images))
        .map_err(stack_error)
}

/// Score every image as a possible stack reference and choose one, as the
/// CLI's ``--reference auto`` does: among the frames that hold the batch's
/// stars, and of those the ones with nearly the best stars, the one with
/// the flattest sky. Only reads the images, at most ``concurrency`` at once.
#[pyfunction(name = "choose_reference")]
#[pyo3(signature = (images, *, concurrency=8))]
fn py_choose_reference(
    py: Python<'_>,
    images: Vec<PathBuf>,
    concurrency: usize,
) -> PyResult<PyReferenceChoice> {
    if images.is_empty() {
        return Err(PyValueError::new_err(
            "choose_reference requires at least one image",
        ));
    }
    let (reference_index, scores) = py
        .detach(|| seiza_stacking::choose_reference(&images, concurrency))
        .map_err(stack_error)?;
    Ok(PyReferenceChoice {
        reference_index,
        reference_path: images[reference_index].clone(),
        ranking: seiza_stacking::rank_references(&scores),
        scores: scores
            .into_iter()
            .map(|score| score.map(PyReferenceScore::from))
            .collect(),
    })
}

#[pyfunction]
#[pyo3(signature = (images, output, *, sigma_low=3.0, sigma_high=3.0, cancel=None, overscan=None))]
#[allow(clippy::too_many_arguments)]
fn build_bias(
    py: Python<'_>,
    images: Vec<PathBuf>,
    output: PathBuf,
    sigma_low: f32,
    sigma_high: f32,
    cancel: Option<Py<PyAny>>,
    overscan: Option<Bound<'_, PyAny>>,
) -> PyResult<PyMasterResult> {
    build_master(
        py,
        images,
        output,
        MasterFrameKind::Bias,
        None,
        None,
        None,
        None,
        sigma_low,
        sigma_high,
        cancel,
        MasterExtras {
            overscan: overscan_option(overscan.as_ref())?,
            ..MasterExtras::default()
        },
    )
}

/// An `overscan` mapping as Seiza's `Overscan`: `sensor_width`,
/// `sensor_height`, `image` and `bias` regions as `{x, y, width, height}`,
/// and `level` (`"frame"`, `"row"` or `"column"`).
fn overscan_option(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<seiza_stacking::Overscan>> {
    value
        .filter(|value| !value.is_none())
        .map(|value| crate::convert::from_python(value, "overscan"))
        .transpose()
}

/// Build a dark using temporal median/MAD rejection for three or more inputs.
/// Steady hot pixels remain; minority high/low states are clipped per pixel.
/// Validated frames stay in memory when the whole set fits in half the available
/// physical memory, otherwise source tiles bound memory without scratch. Two inputs are
/// averaged without rejection. Cancellation is checked between tile reads.
#[pyfunction]
#[pyo3(signature = (
    images,
    output,
    *,
    bias=None,
    exposure_seconds=None,
    sigma_low=3.0,
    sigma_high=3.0,
    cancel=None,
    dark_level_screening=None,
    overscan=None
))]
#[allow(clippy::too_many_arguments)]
fn build_dark(
    py: Python<'_>,
    images: Vec<PathBuf>,
    output: PathBuf,
    bias: Option<PathBuf>,
    exposure_seconds: Option<f64>,
    sigma_low: f32,
    sigma_high: f32,
    cancel: Option<Py<PyAny>>,
    dark_level_screening: Option<f32>,
    overscan: Option<Bound<'_, PyAny>>,
) -> PyResult<PyMasterResult> {
    build_master(
        py,
        images,
        output,
        MasterFrameKind::Dark,
        bias,
        None,
        None,
        exposure_seconds,
        sigma_low,
        sigma_high,
        cancel,
        MasterExtras {
            dark_level_screening: dark_level_screening
                .map(|max_excess_sigma| DarkLevelScreening { max_excess_sigma }),
            overscan: overscan_option(overscan.as_ref())?,
            ..MasterExtras::default()
        },
    )
}

#[pyfunction]
#[pyo3(signature = (
    images,
    output,
    *,
    bias=None,
    dark_flat=None,
    dark_flat_exposure_seconds=None,
    exposure_seconds=None,
    sigma_low=3.0,
    sigma_high=3.0,
    cancel=None,
    flat_star_masking=None,
    scratch_directory=None,
    defect_suppression=false,
    defect_sigma_low=None,
    defect_sigma_high=None,
    experimental_flat_preprocessing=false,
    spatial_sigma=None,
    spatial_minimum_relative_excess=None,
    spatial_noise_floor_adu=None,
    overscan=None
))]
#[allow(clippy::too_many_arguments)]
fn build_flat(
    py: Python<'_>,
    images: Vec<PathBuf>,
    output: PathBuf,
    bias: Option<PathBuf>,
    dark_flat: Option<PathBuf>,
    dark_flat_exposure_seconds: Option<f64>,
    exposure_seconds: Option<f64>,
    sigma_low: f32,
    sigma_high: f32,
    cancel: Option<Py<PyAny>>,
    flat_star_masking: Option<PyRef<'_, PyFlatStarMasking>>,
    scratch_directory: Option<PathBuf>,
    defect_suppression: bool,
    defect_sigma_low: Option<f32>,
    defect_sigma_high: Option<f32>,
    experimental_flat_preprocessing: bool,
    spatial_sigma: Option<f32>,
    spatial_minimum_relative_excess: Option<f32>,
    spatial_noise_floor_adu: Option<f32>,
    overscan: Option<Bound<'_, PyAny>>,
) -> PyResult<PyMasterResult> {
    if !experimental_flat_preprocessing
        && (spatial_sigma.is_some()
            || spatial_minimum_relative_excess.is_some()
            || spatial_noise_floor_adu.is_some())
    {
        return Err(PyValueError::new_err(
            "spatial thresholds require experimental_flat_preprocessing=True",
        ));
    }
    let experimental_flat_preprocessing = experimental_flat_preprocessing.then(|| {
        let defaults = seiza_stacking::ExperimentalFlatPreprocessingOptions::default();
        seiza_stacking::ExperimentalFlatPreprocessingOptions {
            sigma: spatial_sigma.unwrap_or(defaults.sigma),
            minimum_relative_excess: spatial_minimum_relative_excess
                .unwrap_or(defaults.minimum_relative_excess),
            noise_floor_adu: spatial_noise_floor_adu.unwrap_or(defaults.noise_floor_adu),
        }
    });
    validate_exposure_override(dark_flat.as_ref(), dark_flat_exposure_seconds, "dark_flat")?;
    let defect_suppression =
        defect_filter(defect_suppression, defect_sigma_low, defect_sigma_high)?;
    build_master(
        py,
        images,
        output,
        MasterFrameKind::Flat,
        bias,
        dark_flat,
        dark_flat_exposure_seconds,
        exposure_seconds,
        sigma_low,
        sigma_high,
        cancel,
        MasterExtras {
            flat_star_masking: flat_star_masking
                .as_deref()
                .map(FlatStarMaskingOptions::from),
            scratch_directory,
            defect_suppression,
            experimental_flat_preprocessing,
            overscan: overscan_option(overscan.as_ref())?,
            ..MasterExtras::default()
        },
    )
}

/// The defect filter `build_flat` was asked for: the core's defaults, with
/// any sigma given in place of its default.
fn defect_filter(
    enabled: bool,
    sigma_low: Option<f32>,
    sigma_high: Option<f32>,
) -> PyResult<Option<ImpulseFilterOptions>> {
    if !enabled {
        if sigma_low.is_some() || sigma_high.is_some() {
            return Err(PyValueError::new_err(
                "defect_sigma_low and defect_sigma_high require defect_suppression=True",
            ));
        }
        return Ok(None);
    }
    let defaults = ImpulseFilterOptions::default();
    let filter = ImpulseFilterOptions {
        low_sigma: sigma_low.unwrap_or(defaults.low_sigma),
        high_sigma: sigma_high.unwrap_or(defaults.high_sigma),
    };
    for sigma in [filter.low_sigma, filter.high_sigma] {
        if !(sigma.is_finite() && sigma > 0.0) {
            return Err(PyValueError::new_err(
                "defect-suppression sigmas must be positive finite numbers",
            ));
        }
    }
    Ok(Some(filter))
}

/// Master build options only some kinds take.
#[derive(Default)]
struct MasterExtras {
    overscan: Option<seiza_stacking::Overscan>,
    flat_star_masking: Option<FlatStarMaskingOptions>,
    dark_level_screening: Option<DarkLevelScreening>,
    scratch_directory: Option<PathBuf>,
    defect_suppression: Option<ImpulseFilterOptions>,
    experimental_flat_preprocessing: Option<seiza_stacking::ExperimentalFlatPreprocessingOptions>,
}

/// A cancel signal for work that runs for minutes with the GIL released: it
/// takes the GIL back each time it is asked whether to stop, which covers
/// Ctrl-C as well as an explicit `cancel` predicate. An error either raises
/// is kept in the second value, to raise once the work unwinds, so the
/// caller sees KeyboardInterrupt or their own exception rather than a
/// generic StackError. A caller's other callbacks may keep their errors
/// there too: the signal then stops the work, and the first error stays.
pub(crate) fn python_cancel_signal(
    cancel: Option<Py<PyAny>>,
) -> (CancelSignal, Arc<Mutex<Option<PyErr>>>) {
    let raised: Arc<Mutex<Option<PyErr>>> = Arc::new(Mutex::new(None));
    let signal = {
        let raised = Arc::clone(&raised);
        CancelSignal::new(move || {
            if raised.lock().is_ok_and(|slot| slot.is_some()) {
                return true;
            }
            Python::attach(|py| {
                let asked = py.check_signals().and_then(|()| match &cancel {
                    Some(cancel) => cancel
                        .call0(py)
                        .and_then(|value| value.bind(py).is_truthy()),
                    None => Ok(false),
                });
                match asked {
                    Ok(stop) => stop,
                    Err(error) => {
                        keep_first(&raised, error);
                        true
                    }
                }
            })
        })
    };
    (signal, raised)
}

/// Keep `error` to raise later, unless an earlier one is kept already.
pub(crate) fn keep_first(raised: &Mutex<Option<PyErr>>, error: PyErr) {
    if let Ok(mut slot) = raised.lock()
        && slot.is_none()
    {
        *slot = Some(error);
    }
}

/// What :func:`integrate_registered_frames` did with one input.
#[pyclass(
    skip_from_py_object,
    frozen,
    name = "IntegratedFrame",
    module = "seiza"
)]
pub(crate) struct PyIntegratedFrame {
    #[pyo3(get)]
    pub(crate) path: PathBuf,
    /// Samples the frame covers.
    #[pyo3(get)]
    pub(crate) finite_samples: usize,
    /// Of those, the samples rejection kept.
    #[pyo3(get)]
    pub(crate) integrated_samples: usize,
}

#[pymethods]
impl PyIntegratedFrame {
    fn __repr__(&self) -> String {
        format!(
            "IntegratedFrame(path={:?}, finite_samples={}, integrated_samples={})",
            self.path.display().to_string(),
            self.finite_samples,
            self.integrated_samples
        )
    }
}

/// Integrate FITS or XISF frames that were calibrated, registered and
/// normalized elsewhere, with the three-pass leave-one-out rejection
/// :meth:`LiveStacker.reintegrate` uses.
///
/// Every input must be one size on one pixel grid, with samples it does not
/// cover stored as NaN. Each is read once and kept in a scratch file, four
/// bytes per sample, in a new directory inside ``scratch_directory``, an
/// existing writable directory, or the system temporary directory; the three
/// passes read the files back in bands of rows, and the directory is removed
/// before this returns. When the system temporary directory cannot take every
/// input, each is read once per pass instead, and must read the same each
/// time. ``mosaic_panels`` optionally gives one unsigned panel ID per input,
/// repeated for observations of the same panel (at most 256 distinct IDs).
/// It matches additive background planes through their overlaps and tapers
/// remaining smooth differences at panel edges, preserving missing pixels
/// and star detail. Gains must already match; it does not flatten the sky.
/// ``frame_weights`` gives one list per input with one positive
/// weight per channel; left out, every frame weighs the same.
/// ``minimum_sigma`` is a noise floor in the frames' units. ``gpu``, a
/// :class:`GpuOptions`, says whether the rejection passes may run on the
/// GPU. Returns the
/// stack, which writes with the first input's WCS, and what
/// rejection did with each input. Raises :class:`StackError` when the
/// inputs differ in shape or change between passes, or a chosen
/// ``scratch_directory`` cannot take them.
#[pyfunction]
#[pyo3(signature = (
    images,
    *,
    sigma_low=3.0,
    sigma_high=3.0,
    minimum_sigma=None,
    frame_weights=None,
    mosaic_panels=None,
    correct_mosaic_gradient=false,
    scratch_directory=None,
    cancel=None,
    gpu=None
))]
#[allow(clippy::too_many_arguments)]
fn integrate_registered_frames(
    py: Python<'_>,
    images: Vec<PathBuf>,
    sigma_low: f32,
    sigma_high: f32,
    minimum_sigma: Option<f32>,
    frame_weights: Option<Vec<Vec<f32>>>,
    mosaic_panels: Option<Vec<u32>>,
    correct_mosaic_gradient: bool,
    scratch_directory: Option<PathBuf>,
    cancel: Option<Py<PyAny>>,
    gpu: Option<PyGpuOptions>,
) -> PyResult<(PyStackSnapshot, Vec<PyIntegratedFrame>)> {
    let (signal, raised) = python_cancel_signal(cancel);
    let mut options = batch_options(sigma_low, sigma_high, scratch_directory)?;
    options.cancel = Some(signal);
    options.frame_weights = frame_weights;
    options.mosaic_panels = mosaic_panels;
    options.correct_mosaic_gradient = correct_mosaic_gradient;
    options.gpu = PyGpuOptions::or_default(gpu);
    if let Some(minimum_sigma) = minimum_sigma {
        options.minimum_sigma = minimum_sigma;
    }
    let paths = images.clone();
    let integrated = py.detach(move || {
        let mut reference_headers = None;
        let mut acquisitions = vec![seiza_stacking::Acquisition::default(); paths.len()];
        let mut result = seiza_stacking::integrate_registered_frames_banded(
            paths.len(),
            &options,
            |index| {
                let frame = FitsFrame::open(&paths[index])?;
                acquisitions[index] = frame.acquisition();
                if reference_headers.is_none() && index == 0 {
                    reference_headers = Some(frame.headers);
                }
                Ok(frame.image)
            },
            |_, _, _| {},
        )?;
        result.snapshot.acquisition = seiza_stacking::Acquisition::combined(&acquisitions);
        Ok::<_, seiza_stacking::Error>((result, reference_headers.unwrap_or_default()))
    });
    if let Some(error) = raised.lock().unwrap().take() {
        return Err(error);
    }
    let (result, reference_headers) = integrated.map_err(stack_error)?;
    let frames = images
        .iter()
        .zip(&result.frames)
        .map(|(path, frame)| PyIntegratedFrame {
            path: path.clone(),
            finite_samples: frame.finite_samples,
            integrated_samples: frame.integrated_samples,
        })
        .collect();
    Ok((
        PyStackSnapshot {
            final_samples: Some(result.frames),
            inner: result.snapshot,
            reference_headers,
            input_paths: images,
        },
        frames,
    ))
}

/// :func:`integrate_registered_frames`, also drizzling every input onto a
/// grid ``scale`` (1 to 4) times finer than the inputs', as
/// :meth:`LiveStacker.reintegrate_drizzled` does for a live stack: for a
/// host that registers and calibrates frames itself.
///
/// ``sources`` gives, for each input in turn, the path of the same frame
/// calibrated but neither debayered nor resampled, and ``mappings`` its
/// mapping onto the inputs' grid with the normalization the input was
/// given, as a dict in the core's versioned form (a pushed frame's
/// :attr:`FrameDisposition.mapping`). After the integration each source is
/// read once more and its pixels, shrunk to drops of ``drop_shrink`` source
/// pixels on a side (by default 0.9 for monochrome and 1.0 for Bayer
/// sources), are carried through its mapping and spread over the output
/// pixels they overlap. A pixel the integration rejected is left out, and
/// each is normalized and weighted as its registered sample was; a Bayer
/// source drops each photosite into its own colour. With ``mosaic_panels``
/// each pixel also takes the background correction and seam blending its
/// registered sample took. The other arguments work as for
/// :func:`integrate_registered_frames`. Returns the integration, the
/// drizzled stack and what rejection did with each input.
#[pyfunction]
#[pyo3(signature = (
    images,
    sources,
    mappings,
    *,
    scale=1,
    drop_shrink=None,
    sigma_low=3.0,
    sigma_high=3.0,
    minimum_sigma=None,
    frame_weights=None,
    mosaic_panels=None,
    correct_mosaic_gradient=false,
    scratch_directory=None,
    cancel=None,
    gpu=None
))]
#[allow(clippy::too_many_arguments)]
fn integrate_and_drizzle_registered_frames(
    py: Python<'_>,
    images: Vec<PathBuf>,
    sources: Vec<PathBuf>,
    mappings: Vec<Bound<'_, PyAny>>,
    scale: u32,
    drop_shrink: Option<f32>,
    sigma_low: f32,
    sigma_high: f32,
    minimum_sigma: Option<f32>,
    frame_weights: Option<Vec<Vec<f32>>>,
    mosaic_panels: Option<Vec<u32>>,
    correct_mosaic_gradient: bool,
    scratch_directory: Option<PathBuf>,
    cancel: Option<Py<PyAny>>,
    gpu: Option<PyGpuOptions>,
) -> PyResult<(PyStackSnapshot, PyDrizzleResult, Vec<PyIntegratedFrame>)> {
    if sources.len() != images.len() || mappings.len() != images.len() {
        return Err(PyValueError::new_err(format!(
            "{} images need as many sources and mappings, not {} and {}",
            images.len(),
            sources.len(),
            mappings.len()
        )));
    }
    let mappings = mappings
        .iter()
        .map(|mapping| {
            crate::convert::from_python::<seiza_stacking::RegisteredFrameMapping>(
                mapping, "mapping",
            )
        })
        .collect::<PyResult<Vec<_>>>()?;
    let drizzle = DrizzleOptions { scale, drop_shrink };
    drizzle
        .validate()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let (signal, raised) = python_cancel_signal(cancel);
    let mut options = batch_options(sigma_low, sigma_high, scratch_directory)?;
    options.cancel = Some(signal);
    options.frame_weights = frame_weights;
    options.mosaic_panels = mosaic_panels;
    options.correct_mosaic_gradient = correct_mosaic_gradient;
    options.gpu = PyGpuOptions::or_default(gpu);
    if let Some(minimum_sigma) = minimum_sigma {
        options.minimum_sigma = minimum_sigma;
    }
    let (paths, source_paths) = (images.clone(), sources.clone());
    let integrated = py.detach(move || {
        let mut reference_headers = None;
        let mut acquisitions = vec![seiza_stacking::Acquisition::default(); paths.len()];
        let (mut result, mut drizzled) =
            seiza_stacking::integrate_and_drizzle_registered_frames_banded(
                paths.len(),
                &options,
                &drizzle,
                |index| {
                    let frame = FitsFrame::open(&paths[index])?;
                    acquisitions[index] = frame.acquisition();
                    if reference_headers.is_none() && index == 0 {
                        reference_headers = Some(frame.headers);
                    }
                    Ok(frame.image)
                },
                |index| {
                    let frame = FitsFrame::open(&source_paths[index])?;
                    Ok(seiza_stacking::DrizzleSource {
                        image: frame.image,
                        layout: frame.bayer,
                        mapping: mappings[index].clone(),
                    })
                },
                |_, _, _| {},
            )?;
        result.snapshot.acquisition = seiza_stacking::Acquisition::combined(&acquisitions);
        drizzled.acquisition = result.snapshot.acquisition.clone();
        Ok::<_, seiza_stacking::Error>((result, drizzled, reference_headers.unwrap_or_default()))
    });
    if let Some(error) = raised.lock().unwrap().take() {
        return Err(error);
    }
    let (result, drizzled, reference_headers) = integrated.map_err(stack_error)?;
    let frames = images
        .iter()
        .zip(&result.frames)
        .map(|(path, frame)| PyIntegratedFrame {
            path: path.clone(),
            finite_samples: frame.finite_samples,
            integrated_samples: frame.integrated_samples,
        })
        .collect();
    let mut protected = images;
    protected.extend(sources);
    let drizzled = PyDrizzleResult {
        final_samples: Some(result.frames.clone()),
        inner: drizzled,
        accepted_frames: result.snapshot.accepted_frames,
        rejected_frames: result.snapshot.rejected_frames,
        reference_headers: reference_headers.clone(),
        input_paths: protected.clone(),
    };
    Ok((
        PyStackSnapshot {
            final_samples: Some(result.frames),
            inner: result.snapshot,
            reference_headers,
            input_paths: protected,
        },
        drizzled,
        frames,
    ))
}

#[allow(clippy::too_many_arguments)]
fn build_master(
    py: Python<'_>,
    images: Vec<PathBuf>,
    output: PathBuf,
    kind: MasterFrameKind,
    bias: Option<PathBuf>,
    dark: Option<PathBuf>,
    dark_exposure_seconds: Option<f64>,
    exposure_seconds: Option<f64>,
    sigma_low: f32,
    sigma_high: f32,
    cancel: Option<Py<PyAny>>,
    extras: MasterExtras,
) -> PyResult<PyMasterResult> {
    validate_output_path(&images, &output, [bias.as_ref(), dark.as_ref()])?;
    let (signal, raised) = python_cancel_signal(cancel);
    let built = py.detach(move || {
        let bias = bias.map(load_bias).transpose()?;
        let dark = dark
            .map(|path| {
                let frame = FitsFrame::open(path)?;
                MasterDark::from_fits_frame(frame, dark_exposure_seconds)
            })
            .transpose()?;
        let options = MasterBuildOptions {
            rejection: MasterRejectionOptions {
                low_sigma: sigma_low,
                high_sigma: sigma_high,
            },
            exposure_seconds,
            bias,
            dark,
            cancel: Some(signal),
            progress: None,
            defect_suppression: extras.defect_suppression,
            experimental_flat_preprocessing: extras.experimental_flat_preprocessing,
            flat_star_masking: extras.flat_star_masking,
            dark_level_screening: extras.dark_level_screening,
            overscan: extras.overscan.clone(),
        };
        let master = match &extras.scratch_directory {
            Some(directory) => {
                build_master_from_fits_with_scratch(&images, kind, &options, directory)?
            }
            None => build_master_from_fits(&images, kind, &options)?,
        };
        // Check the build's accounting before publishing the master, as the
        // C ABI does: a caller must not be left with a master whose inputs
        // cannot be told.
        let inputs = master.accepted_inputs(&images)?;
        write_master_fits_f32(&output, &master)?;
        Ok(PyMasterResult {
            output,
            kind: master.kind.as_str().into(),
            width: master.image.width,
            height: master.image.height,
            channels: master.image.channels,
            input_frames: master.input_frames,
            accepted_samples: master.accepted_samples,
            rejected_samples: master.rejected_samples,
            fallback_pixels: master.fallback_pixels,
            defect_pixels_replaced: master.defect_pixels_replaced,
            experimental_flat_samples_replaced: master.experimental_flat_samples_replaced,
            bias_subtracted: master.bias_subtracted,
            dark_subtracted: master.dark_subtracted,
            normalized: master.normalized,
            exposure_seconds: master.exposure_seconds,
            input_statistics: inputs
                .iter()
                .map(|(_, stats)| (stats.accepted_samples, stats.rejected_samples))
                .collect(),
            masked_samples: master.masked_samples,
            input_masked_samples: inputs
                .iter()
                .map(|(_, stats)| stats.masked_samples)
                .collect(),
            input_paths: inputs.into_iter().map(|(path, _)| path).collect(),
            rejection_method: master.rejection_method.as_str(),
            flat_star_masking_statistics: master.flat_star_masking,
            skipped_inputs: master
                .skipped_inputs
                .iter()
                .map(|skipped| (skipped.path.clone(), skipped.reason.clone()))
                .collect(),
        })
    });
    if let Some(error) = raised.lock().unwrap().take() {
        return Err(error);
    }
    built.map_err(stack_error)
}

fn load_calibration(
    bias: Option<PathBuf>,
    dark: Option<PathBuf>,
    flat: Option<PathBuf>,
    dark_exposure_seconds: Option<f64>,
) -> seiza_stacking::Result<CalibrationMasters> {
    CalibrationMasters::from_fits_paths(
        bias.as_deref(),
        dark.as_deref(),
        flat.as_deref(),
        dark_exposure_seconds,
    )
}

fn load_bias(path: PathBuf) -> seiza_stacking::Result<LinearImage> {
    let frame = FitsFrame::open(path)?;
    frame.validate_master_kind("BIAS")?;
    Ok(frame.image)
}

fn validate_output_path<const N: usize>(
    inputs: &[PathBuf],
    output: &Path,
    other_inputs: [Option<&PathBuf>; N],
) -> PyResult<()> {
    let mut all_inputs = inputs.iter().map(PathBuf::as_path).collect::<Vec<_>>();
    all_inputs.extend(other_inputs.into_iter().flatten().map(PathBuf::as_path));
    let output_identity = path_identity(output);
    let mut seen = std::collections::HashSet::new();
    for input in all_inputs {
        let identity = path_identity(input);
        if identity == output_identity {
            return Err(PyValueError::new_err(
                "output path must not refer to an input frame",
            ));
        }
        if !seen.insert(identity) {
            return Err(PyValueError::new_err(format!(
                "duplicate input path {}",
                input.display()
            )));
        }
    }
    Ok(())
}

fn validate_distinct_paths(paths: &[PathBuf]) -> PyResult<()> {
    let mut seen = std::collections::HashSet::new();
    for path in paths {
        if !seen.insert(path_identity(path)) {
            return Err(PyValueError::new_err(format!(
                "duplicate input path {}",
                path.display()
            )));
        }
    }
    Ok(())
}

fn validate_exposure_override(
    master: Option<&PathBuf>,
    exposure_seconds: Option<f64>,
    argument: &str,
) -> PyResult<()> {
    if exposure_seconds.is_some() && master.is_none() {
        return Err(PyValueError::new_err(format!(
            "{argument}_exposure_seconds requires {argument}"
        )));
    }
    Ok(())
}

/// One reading of an accumulator, in the stack's own units. Only ratios
/// between readings of the same stack mean anything.
#[pyclass(skip_from_py_object, frozen, name = "SnrSample", module = "seiza")]
#[derive(Clone)]
pub(crate) struct PySnrSample {
    inner: SnrSample,
}

#[pymethods]
impl PySnrSample {
    /// Frames the accumulator had taken when this was measured.
    #[getter]
    fn frames(&self) -> u32 {
        self.inner.frames
    }

    /// Pixel-scale noise of the integration, averaged across channels.
    #[getter]
    fn noise(&self) -> f64 {
        self.inner.noise
    }

    /// Median sample, averaged across channels.
    #[getter]
    fn background(&self) -> f64 {
        self.inner.background
    }

    /// How far the brightest one percent sits above the background.
    #[getter]
    fn signal(&self) -> f64 {
        self.inner.signal
    }

    /// Per-channel noise: one entry for mono, three for a debayered stack.
    #[getter]
    fn channel_noise(&self) -> Vec<f64> {
        self.inner.channel_noise.clone()
    }

    /// The factor the stack's lights were binned by, which lowers each
    /// pixel's noise about as much: compare noise and SNR only between
    /// readings of one bin factor.
    #[getter]
    fn bin_factor(&self) -> u32 {
        self.inner.bin_factor
    }

    /// This reading's signal against its own noise.
    ///
    /// Correct for one depth. To compare depths, divide one signal — normally
    /// the deepest measured one — by each depth's noise instead. The
    /// brightest-percent statistic is itself lifted by noise where a stack is
    /// shallow, so reading each depth against its own signal flatters the
    /// early frames.
    #[getter]
    fn snr(&self) -> f64 {
        self.inner.snr()
    }

    fn __repr__(&self) -> String {
        format!(
            "SnrSample(frames={}, noise={:.4}, signal={:.4}, snr={:.2})",
            self.inner.frames,
            self.inner.noise,
            self.inner.signal,
            self.inner.snr()
        )
    }
}

/// The depths a build of ``total`` frames should measure at: the doubling
/// ladder, and the full set.
///
/// Doubling keeps the count of measurements logarithmic, so a five-hundred
/// frame stack is interrupted nine times rather than five hundred, and the
/// points still spread evenly on a log axis.
#[pyfunction]
#[pyo3(name = "checkpoint_depths")]
pub(crate) fn py_checkpoint_depths(total: usize) -> Vec<usize> {
    checkpoint_depths(total)
}

/// Measure a linear image's noise in each channel, the estimator behind
/// frame weights: the median absolute deviation of second differences along
/// each axis, as a Gaussian standard deviation in the image's own units,
/// keeping the noisier axis. Returns ``None`` when the image is too small or
/// has too few finite samples to measure.
#[pyfunction]
fn frame_noise(py: Python<'_>, image: PyReadonlyArrayDyn<'_, f32>) -> PyResult<Option<Vec<f32>>> {
    let image = linear_image(image)?;
    Ok(py.detach(|| seiza_stacking::frame_noise(&image)))
}

/// Measure a linear image's noise in each channel at the scale of ``block``
/// by ``block`` pixels: the standard deviation of those blocks' means in the
/// image's own units.
///
/// :func:`frame_noise` reads neighbouring pixels, so it under-reads the noise
/// they share after drizzle or resampling. Blocks several times the
/// resampling's reach take it in, and blocks of one size on the sky compare
/// images of different pixel scales. For independent noise it is
/// ``frame_noise(image) / block``, and ``frame_noise`` itself at 1. Stars
/// pass, but structure that covers much of the image and curves within four
/// blocks reads as noise. Returns ``None`` when the image has too few whole
/// blocks of finite samples, about 36 by 36.
#[pyfunction]
fn noise_at_scale(
    py: Python<'_>,
    image: PyReadonlyArrayDyn<'_, f32>,
    block: NonZeroUsize,
) -> PyResult<Option<Vec<f32>>> {
    let image = linear_image(image)?;
    Ok(py.detach(|| seiza_stacking::noise_at_scale(&image, block)))
}

/// One channel's fit by :func:`match_linear`:
/// ``reference = gain * image + offset``.
#[pyclass(skip_from_py_object, frozen, name = "ChannelMatch", module = "seiza")]
struct PyChannelMatch {
    inner: seiza_stacking::ChannelMatch,
}

#[pymethods]
impl PyChannelMatch {
    /// What to multiply the image by.
    #[getter]
    fn gain(&self) -> f64 {
        self.inner.gain
    }

    /// What to add after that.
    #[getter]
    fn offset(&self) -> f64 {
        self.inner.offset
    }

    /// Standard error of ``gain`` from the two images' noise, taken as
    /// independent from block to block.
    #[getter]
    fn gain_error(&self) -> f64 {
        self.inner.gain_error
    }

    /// Blocks the fit used.
    #[getter]
    fn blocks(&self) -> usize {
        self.inner.blocks
    }

    /// Blocks the clipping left out.
    #[getter]
    fn rejected(&self) -> usize {
        self.inner.rejected
    }

    fn __repr__(&self) -> String {
        format!(
            "ChannelMatch(gain={:.6}, offset={:.6}, gain_error={:.2e}, blocks={}, rejected={})",
            self.inner.gain,
            self.inner.offset,
            self.inner.gain_error,
            self.inner.blocks,
            self.inner.rejected
        )
    }
}

/// Fit the gain and offset that put a linear image on a reference's scale,
/// ``reference = gain * image + offset``, one :class:`ChannelMatch` per
/// channel. It is for comparing finished masters registered to one grid.
///
/// The fit weighs the noise it measures in both images, so it depends on
/// neither's depth. It reads means of ``bin`` by ``bin`` blocks and leaves
/// out any that holds a non-finite sample, a pixel ``mask``, a boolean
/// ``(height, width)`` array, excludes, or one value in both images. Blocks
/// more than ``clip_sigma`` robust sigmas from the line are clipped. Raises
/// ``StackError`` when a channel has too few blocks after masking and
/// clipping, or too little signal in common.
/// A reprojected image and its coverage, as NumPy arrays.
type ImageAndCoverage<'py> = (
    Bound<'py, numpy::PyArrayDyn<f32>>,
    Bound<'py, numpy::PyArrayDyn<f32>>,
);

/// Resample ``image``, solved by ``from_wcs``, onto a ``width`` ×
/// ``height`` grid solved by ``to_wcs``: each output pixel's sky position
/// comes from ``to_wcs`` and its source pixel from ``from_wcs``, SIP
/// included on both sides, so the two may differ in scale, rotation,
/// parity and distortion. For a north-up grid, build ``to_wcs`` with
/// :meth:`Wcs.from_center_scale_rotation` at rotation 0.
///
/// ``image`` is ``float32``, shaped ``(height, width)`` or
/// ``(height, width, 3)``; a non-finite sample counts as missing.
/// ``interpolation`` is ``"bilinear"`` or ``"lanczos3"``, as stacking uses
/// them. With ``antialias``, an output coarser than the source averages
/// ``ceil(output scale / source scale)`` samples a side per pixel, up to
/// 16, rather than aliasing.
///
/// Returns ``(image, coverage)``: the image on the output grid, NaN where
/// nothing of the source lands, and a ``(height, width)`` array of the
/// share of each pixel's samples that landed on finite source samples.
/// The GIL is released while it resamples.
#[pyfunction]
#[pyo3(signature = (image, from_wcs, to_wcs, width, height, *, interpolation="bilinear", antialias=true))]
#[allow(clippy::too_many_arguments)]
fn reproject<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, f32>,
    from_wcs: PyRef<'py, crate::PyWcs>,
    to_wcs: PyRef<'py, crate::PyWcs>,
    width: usize,
    height: usize,
    interpolation: &str,
    antialias: bool,
) -> PyResult<ImageAndCoverage<'py>> {
    let interpolation: seiza_stacking::Interpolation = interpolation
        .parse()
        .map_err(|error: seiza_stacking::Error| PyValueError::new_err(error.to_string()))?;
    let source = linear_image(image)?;
    let options = seiza_stacking::ReprojectOptions {
        interpolation,
        antialias,
    };
    let (from, to) = (&from_wcs.wcs, &to_wcs.wcs);
    let result = py
        .detach(|| seiza_stacking::reproject(&source, from, to, width, height, &options))
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let coverage = crate::arrays::float_array(py, width, height, 1, result.coverage)?;
    Ok((crate::arrays::into_image_array(py, result.image)?, coverage))
}

/// Resample ``image`` onto a ``width`` × ``height`` grid through an affine
/// transform: a turn, a flip, a shift, a scale or any mix of them. A source
/// pixel ``(x, y)`` lands at ``(a x + b y + translation_x, c x + d y +
/// translation_y)``, with ``matrix`` ``((a, b), (c, d))``, as
/// :meth:`Wcs.transformed` takes it. Pixels count from 0 with centres on
/// whole numbers.
///
/// It suits a picture that has been stretched, in 0 to 1 or with highlights
/// above 1, as well as linear data: it measures no noise and compares no
/// sample with zero. ``image`` is ``float32``, shaped ``(height, width)``
/// or ``(height, width, 3)``.
///
/// ``interpolation`` is ``"lanczos3"`` or ``"bilinear"``. Lanczos-3 reads
/// the 6 × 6 nearest samples and limits the result to their range, so it
/// leaves no dark ring beside a bright star; where one of them is not
/// finite it reads the four nearest bilinearly. An output pixel whose
/// centre lands on a source pixel's centre takes that sample unchanged, so
/// a quarter turn or a flip keeps every sample.
///
/// ``fill`` is the value of an output pixel whose centre lies outside the
/// source. A sample whose source samples are not finite is NaN whatever
/// ``fill`` is. Raises ``ValueError`` for an empty output or a transform
/// that cannot be inverted. It runs on the CPU, with the GIL released.
#[pyfunction]
#[pyo3(signature = (image, matrix, width, height, *, translation_x=0.0, translation_y=0.0, interpolation="lanczos3", fill=f32::NAN))]
#[allow(clippy::too_many_arguments)]
fn resample_affine<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, f32>,
    matrix: ((f64, f64), (f64, f64)),
    width: usize,
    height: usize,
    translation_x: f64,
    translation_y: f64,
    interpolation: &str,
    fill: f32,
) -> PyResult<Bound<'py, numpy::PyArrayDyn<f32>>> {
    let interpolation: seiza_stacking::Interpolation = interpolation
        .parse()
        .map_err(|error: seiza_stacking::Error| PyValueError::new_err(error.to_string()))?;
    let source = linear_image(image)?;
    let ((a, b), (c, d)) = matrix;
    let transform = seiza_stacking::AffineTransform {
        matrix: [[a, b], [c, d]],
        translation_x,
        translation_y,
    };
    let resampling = seiza_stacking::AffineResampling {
        interpolation,
        fill,
    };
    let resampled = py
        .detach(|| seiza_stacking::resample_affine(&source, width, height, transform, &resampling))
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    crate::arrays::into_image_array(py, resampled)
}

/// The centre of a comet's coma in ``image`` within ``radius`` pixels of
/// ``(x, y)``, as ``(x, y)`` in pixels: its nucleus, as nearly as an image
/// shows one. ``None`` when no peak stands above the sky there.
#[pyfunction]
#[pyo3(signature = (image, x, y, radius))]
fn locate_nucleus(
    py: Python<'_>,
    image: PyReadonlyArrayDyn<'_, f32>,
    x: f64,
    y: f64,
    radius: f64,
) -> PyResult<Option<(f64, f64)>> {
    let image = linear_image(image)?;
    Ok(py.detach(|| seiza_stacking::locate_nucleus(&image, (x, y), radius)))
}

#[pyfunction]
#[pyo3(signature = (image, reference, *, mask=None, bin=None, clip_sigma=3.0))]
fn match_linear(
    py: Python<'_>,
    image: PyReadonlyArrayDyn<'_, f32>,
    reference: PyReadonlyArrayDyn<'_, f32>,
    mask: Option<PyReadonlyArrayDyn<'_, bool>>,
    bin: Option<NonZeroUsize>,
    clip_sigma: f64,
) -> PyResult<Vec<PyChannelMatch>> {
    let image = linear_image(image)?;
    let reference = linear_image(reference)?;
    let mask = match &mask {
        Some(mask) => {
            if mask.shape() != [image.height, image.width] {
                return Err(PyValueError::new_err(
                    "match mask must have shape (height, width)",
                ));
            }
            // `as_slice` also takes a Fortran-ordered array, whose pixels are
            // not in row order.
            if !mask.is_c_contiguous() {
                return Err(PyValueError::new_err("match mask must be C-contiguous"));
            }
            Some(mask.as_slice()?)
        }
        None => None,
    };
    let options = LinearMatchOptions {
        bin: bin.unwrap_or(LinearMatchOptions::default().bin),
        clip_sigma,
    };
    let channels = py
        .detach(|| seiza_stacking::match_linear(&image, &reference, mask, &options))
        .map_err(|error| match error {
            LinearMatchError::TooFewBlocks { .. } | LinearMatchError::NoCommonSignal { .. } => {
                StackError::new_err(error.to_string())
            }
            LinearMatchError::Shape
            | LinearMatchError::Mask { .. }
            | LinearMatchError::ClipSigma => PyValueError::new_err(error.to_string()),
        })?;
    Ok(channels
        .into_iter()
        .map(|inner| PyChannelMatch { inner })
        .collect())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCanvasChannel>()?;
    module.add_class::<PyStackOptions>()?;
    module.add_class::<PyGpuOptions>()?;
    module.add_class::<PyDefectMap>()?;
    module.add_function(wrap_pyfunction!(detect_defects, module)?)?;
    module.add_class::<PyFrameDisposition>()?;
    module.add_class::<PyPipelineReport>()?;
    module.add_class::<PyStackResult>()?;
    module.add_class::<PyReferenceScore>()?;
    module.add_class::<PyFrameVerdict>()?;
    module.add_class::<PyFrameSelection>()?;
    module.add_class::<PyReferenceChoice>()?;
    module.add_class::<PyChannelReferenceSelection>()?;
    module.add_class::<PyStackSnapshot>()?;
    module.add_class::<PySnrSample>()?;
    module.add_function(wrap_pyfunction!(py_checkpoint_depths, module)?)?;
    module.add_class::<PyLiveStacker>()?;
    module.add_class::<PyLiveStackState>()?;
    module.add_class::<PyDrizzleResult>()?;
    module.add_class::<PyMasterResult>()?;
    module.add_class::<PyFlatStarMasking>()?;
    module.add_function(wrap_pyfunction!(frame_noise, module)?)?;
    module.add_function(wrap_pyfunction!(noise_at_scale, module)?)?;
    module.add_class::<PyChannelMatch>()?;
    module.add_function(wrap_pyfunction!(match_linear, module)?)?;
    module.add_function(wrap_pyfunction!(locate_nucleus, module)?)?;
    module.add_function(wrap_pyfunction!(reproject, module)?)?;
    module.add_function(wrap_pyfunction!(resample_affine, module)?)?;
    module.add_function(wrap_pyfunction!(stack_fits, module)?)?;
    module.add_function(wrap_pyfunction!(py_mosaic_order, module)?)?;
    module.add_function(wrap_pyfunction!(py_choose_reference, module)?)?;
    module.add_function(wrap_pyfunction!(select_frames, module)?)?;
    module.add_function(wrap_pyfunction!(build_bias, module)?)?;
    module.add_function(wrap_pyfunction!(build_dark, module)?)?;
    module.add_function(wrap_pyfunction!(build_flat, module)?)?;
    module.add_class::<PyIntegratedFrame>()?;
    module.add_function(wrap_pyfunction!(integrate_registered_frames, module)?)?;
    module.add_function(wrap_pyfunction!(
        integrate_and_drizzle_registered_frames,
        module
    )?)?;
    module.add("StackError", module.py().get_type::<StackError>())?;
    Ok(())
}
