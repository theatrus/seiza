//! Multi-resolution fusion — `seiza-stacking`'s `fuse`: masters of one
//! target from different telescopes made into one image as sharp as the
//! sharpest and as deep as all of them.

use crate::arrays::{float_image_view, image_array, into_image_array, linear_image};
use crate::stacking::StackError;
use numpy::{PyArrayDyn, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use seiza_stacking::{
    FusionError, FusionInput, FusionInputReport, FusionMethod, FusionOptions, FusionPrepareOptions,
    FusionPsf, FusionReport, FusionWarning, Interpolation, NoiseSpectrum,
};

fn fusion_error(error: FusionError) -> PyErr {
    match error {
        FusionError::PsfStars { .. }
        | FusionError::LevelMatch { .. }
        | FusionError::UncertainLevels { .. }
        | FusionError::Noise(_) => StackError::new_err(error.to_string()),
        FusionError::NoInputs
        | FusionError::Shape { .. }
        | FusionError::Channels { .. }
        | FusionError::NativeScale { .. }
        | FusionError::Option(_)
        | FusionError::Image(_) => PyValueError::new_err(error.to_string()),
    }
}

/// A PSF from a Gaussian FWHM or a stamp array, not both.
fn psf_of(
    fwhm: Option<f64>,
    stamp: Option<PyReadonlyArrayDyn<'_, f32>>,
    channels: usize,
) -> PyResult<Option<FusionPsf>> {
    match (fwhm, stamp) {
        (Some(_), Some(_)) => Err(PyValueError::new_err(
            "give psf_fwhm or psf_stamp, not both",
        )),
        (Some(fwhm), None) => FusionPsf::gaussian(fwhm, channels)
            .map(Some)
            .map_err(fusion_error),
        (None, Some(stamp)) => {
            let view = float_image_view(&stamp)?;
            if view.width != view.height || view.channels != channels {
                return Err(PyValueError::new_err(
                    "psf_stamp must be square, with the image's channels",
                ));
            }
            FusionPsf::from_stamp(view.data, view.width, channels)
                .map(Some)
                .map_err(fusion_error)
        }
        (None, None) => Ok(None),
    }
}

/// A master on the common grid, ready to fuse: its samples, noise spectrum,
/// clipped cores, native scale and, when known, PSF.
///
/// Make one with :meth:`FusionInput.prepare` from a master and its plate
/// solution, which measures the noise spectrum in the master's own pixels
/// and carries it to the grid; or directly from an image already on the
/// grid, with its ``noise`` (an image of its noise alone, of the same shape)
/// or ``noise_sigma`` (white noise, one sigma per channel). ``clipped`` is a
/// boolean ``(height, width)`` array marking saturated samples;
/// ``native_scale`` is the master's pixel size in grid pixels. Give
/// ``psf_fwhm`` (a Gaussian, grid pixels) or ``psf_stamp`` (an odd-sized
/// square array, centred) to use that PSF instead of measuring it from
/// stars.
#[pyclass(skip_from_py_object, frozen, name = "FusionInput", module = "seiza")]
pub(crate) struct PyFusionInput {
    inner: FusionInput,
}

#[pymethods]
impl PyFusionInput {
    #[new]
    #[pyo3(signature = (image, *, noise=None, noise_sigma=None, clipped=None, native_scale=1.0, psf_fwhm=None, psf_stamp=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        image: PyReadonlyArrayDyn<'_, f32>,
        noise: Option<PyReadonlyArrayDyn<'_, f32>>,
        noise_sigma: Option<Vec<f64>>,
        clipped: Option<PyReadonlyArrayDyn<'_, bool>>,
        native_scale: f64,
        psf_fwhm: Option<f64>,
        psf_stamp: Option<PyReadonlyArrayDyn<'_, f32>>,
    ) -> PyResult<Self> {
        let image = linear_image(image)?;
        let spectrum = match (noise, noise_sigma) {
            (Some(noise), None) => {
                let noise = linear_image(noise)?;
                if (noise.width, noise.height, noise.channels)
                    != (image.width, image.height, image.channels)
                {
                    return Err(PyValueError::new_err("noise must have the image's shape"));
                }
                py.detach(|| NoiseSpectrum::measure_noise(&noise))
            }
            (None, Some(sigmas)) => NoiseSpectrum::white(&sigmas),
            _ => {
                return Err(PyValueError::new_err(
                    "give noise or noise_sigma, one of the two",
                ));
            }
        }
        .map_err(fusion_error)?;
        let channels = image.channels;
        let (width, height) = (image.width, image.height);
        let mut inner = FusionInput::new(image, spectrum);
        if let Some(clipped) = clipped {
            if clipped.shape() != [height, width] {
                return Err(PyValueError::new_err(
                    "clipped must have shape (height, width)",
                ));
            }
            if !clipped.is_c_contiguous() {
                return Err(PyValueError::new_err("clipped must be C-contiguous"));
            }
            inner.clipped = clipped.as_slice()?.to_vec();
        }
        inner.native_scale = native_scale;
        inner.psf = psf_of(psf_fwhm, psf_stamp, channels)?;
        Ok(Self { inner })
    }

    /// Put ``image``, a master solved by ``from_wcs``, on a ``width`` ×
    /// ``height`` grid solved by ``to_wcs``, with the noise spectrum and
    /// clipped cores fusion needs. ``interpolation`` is ``"lanczos3"`` or
    /// ``"bilinear"``. ``saturation`` is the master's clipping level in its
    /// own units; ``None`` takes its largest sample when nine or more lie
    /// within 2% of it, else nothing clipped. ``seed`` seeds the noise image
    /// the spectrum is carried with. The GIL is released while it works.
    #[staticmethod]
    #[pyo3(signature = (image, from_wcs, to_wcs, width, height, *, interpolation="lanczos3", saturation=None, seed=0, psf_fwhm=None, psf_stamp=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        py: Python<'_>,
        image: PyReadonlyArrayDyn<'_, f32>,
        from_wcs: PyRef<'_, crate::PyWcs>,
        to_wcs: PyRef<'_, crate::PyWcs>,
        width: usize,
        height: usize,
        interpolation: &str,
        saturation: Option<f32>,
        seed: u64,
        psf_fwhm: Option<f64>,
        psf_stamp: Option<PyReadonlyArrayDyn<'_, f32>>,
    ) -> PyResult<Self> {
        let interpolation: Interpolation = interpolation
            .parse()
            .map_err(|error: seiza_stacking::Error| PyValueError::new_err(error.to_string()))?;
        let native = linear_image(image)?;
        let options = FusionPrepareOptions {
            interpolation,
            saturation,
            seed,
        };
        let psf = psf_of(psf_fwhm, psf_stamp, native.channels)?;
        let (from, to) = (&from_wcs.wcs, &to_wcs.wcs);
        let mut inner = py
            .detach(|| FusionInput::prepare(&native, from, to, width, height, &options))
            .map_err(fusion_error)?;
        inner.psf = psf;
        Ok(Self { inner })
    }

    /// The master on the grid, NaN where it has no data.
    #[getter]
    fn image<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        image_array(py, &self.inner.image)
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

    /// The master's pixel size in grid pixels.
    #[getter]
    fn native_scale(&self) -> f64 {
        self.inner.native_scale
    }

    /// Samples marked clipped.
    #[getter]
    fn clipped_pixels(&self) -> usize {
        self.inner.clipped.iter().filter(|&&c| c).count()
    }

    /// Per channel, the noise variance of one grid pixel.
    #[getter]
    fn noise_variance(&self) -> Vec<f64> {
        (0..self.inner.image.channels)
            .map(|c| self.inner.noise.variance(c))
            .collect()
    }

    /// Per channel, the given PSF's FWHM in grid pixels, or ``None`` when
    /// it is to be measured.
    #[getter]
    fn psf_fwhm(&self) -> Option<Vec<f64>> {
        self.inner
            .psf
            .as_ref()
            .map(|psf| (0..psf.channels()).map(|c| psf.fwhm(c)).collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "FusionInput(width={}, height={}, channels={}, native_scale={:.3})",
            self.inner.image.width,
            self.inner.image.height,
            self.inner.image.channels,
            self.inner.native_scale
        )
    }
}

/// Something to know about a fusion: ``kind`` is ``"undersampled"``,
/// ``"misregistered"``, ``"few_stars"`` or ``"no_guard_stars"``; ``input``
/// the input it concerns, if one; ``value`` the measurement behind it.
#[pyclass(skip_from_py_object, frozen, name = "FusionWarning", module = "seiza")]
struct PyFusionWarning {
    #[pyo3(get)]
    kind: String,
    #[pyo3(get)]
    input: Option<usize>,
    #[pyo3(get)]
    value: f64,
    #[pyo3(get)]
    message: String,
}

impl From<&FusionWarning> for PyFusionWarning {
    fn from(warning: &FusionWarning) -> Self {
        Self {
            kind: warning.kind.to_string(),
            input: warning.input,
            value: warning.value,
            message: warning.to_string(),
        }
    }
}

#[pymethods]
impl PyFusionWarning {
    fn __repr__(&self) -> String {
        format!("FusionWarning({:?})", self.message)
    }
}

/// What :func:`fuse` made of one input: per channel the ``gain`` and
/// ``offset`` that put it on the reference's levels, its PSF's ``fwhm`` and
/// its ``weight`` in the weighted mean; the shift that registered it
/// (``shift_x``, ``shift_y``) and its stars' ``alignment_scatter`` about it
/// (``None`` unmeasured); and the shares of the image where it ``clipped``
/// and where its own samples were ``filled`` from the others.
#[pyclass(
    skip_from_py_object,
    frozen,
    name = "FusionInputReport",
    module = "seiza"
)]
struct PyFusionInputReport {
    #[pyo3(get)]
    gain: Vec<f64>,
    #[pyo3(get)]
    offset: Vec<f64>,
    #[pyo3(get)]
    fwhm: Vec<f64>,
    #[pyo3(get)]
    shift_x: f64,
    #[pyo3(get)]
    shift_y: f64,
    #[pyo3(get)]
    alignment_scatter: Option<f64>,
    #[pyo3(get)]
    weight: Vec<f64>,
    #[pyo3(get)]
    clipped: f64,
    #[pyo3(get)]
    filled: f64,
}

impl From<&FusionInputReport> for PyFusionInputReport {
    fn from(report: &FusionInputReport) -> Self {
        Self {
            gain: report.gain.clone(),
            offset: report.offset.clone(),
            fwhm: report.fwhm.clone(),
            shift_x: report.shift_x,
            shift_y: report.shift_y,
            alignment_scatter: report.alignment_scatter,
            weight: report.weight.clone(),
            clipped: report.clipped,
            filled: report.filled,
        }
    }
}

/// How :func:`fuse` made its image: the ``method``, the target PSF's FWHM
/// per channel (``target_fwhm``, empty for ``"weighted"``), the ``stars``
/// PSFs and shifts were measured from, the stars and share of the image the
/// bright-star guard gave to the weighted mean (``guarded_stars``,
/// ``guarded_area``), a :class:`FusionInputReport` per input and the
/// :class:`FusionWarning` list.
#[pyclass(skip_from_py_object, frozen, name = "FusionReport", module = "seiza")]
struct PyFusionReport {
    #[pyo3(get)]
    method: String,
    #[pyo3(get)]
    target_fwhm: Vec<f64>,
    #[pyo3(get)]
    stars: usize,
    #[pyo3(get)]
    guarded_stars: usize,
    #[pyo3(get)]
    guarded_area: f64,
    #[pyo3(get)]
    inputs: Vec<Py<PyFusionInputReport>>,
    #[pyo3(get)]
    warnings: Vec<Py<PyFusionWarning>>,
}

impl PyFusionReport {
    fn new(py: Python<'_>, report: &FusionReport) -> PyResult<Self> {
        Ok(Self {
            method: report.method.to_string(),
            target_fwhm: report.target_fwhm.clone(),
            stars: report.stars,
            guarded_stars: report.guarded_stars,
            guarded_area: report.guarded_area,
            inputs: report
                .inputs
                .iter()
                .map(|r| Py::new(py, PyFusionInputReport::from(r)))
                .collect::<PyResult<_>>()?,
            warnings: report
                .warnings
                .iter()
                .map(|w| Py::new(py, PyFusionWarning::from(w)))
                .collect::<PyResult<_>>()?,
        })
    }
}

/// A fused ``image`` (NaN where no input has data) and its ``report``.
#[pyclass(skip_from_py_object, frozen, name = "Fusion", module = "seiza")]
struct PyFusion {
    #[pyo3(get)]
    image: Py<PyArrayDyn<f32>>,
    #[pyo3(get)]
    report: Py<PyFusionReport>,
}

/// Fuse ``inputs``, :class:`FusionInput` masters of one target on one
/// grid, into one image as sharp as the sharpest and as deep as all of
/// them.
///
/// ``method`` is ``"target_psf"``, the least-squares estimate of the sky
/// through the sharpest input's PSF widened to ``target_fwhm_factor`` times
/// its width, regularised by ``regularization``, which falls back to the
/// weighted mean around the brightest ``guard`` share of stars (0 for
/// none); or ``"weighted"``, a mean weighted by point-source signal to
/// noise, ``1 / (σ² FWHM²)``, which never rings but is softer. With
/// ``align`` the shift left between the inputs is measured on shared stars
/// and taken out; with ``match_levels`` each input is put on input
/// ``reference``'s levels. ``edge_taper`` is the taper inside each
/// footprint's edge, in multiples of the broadest FWHM. Raises
/// ``ValueError`` for mismatched inputs or options and :class:`StackError`
/// when a PSF, levels or noise cannot be measured. The GIL is released
/// while it works.
#[pyfunction]
#[pyo3(signature = (inputs, *, method="target_psf", target_fwhm_factor=1.25, regularization=1e-3, guard=0.02, align=true, match_levels=true, reference=0, edge_taper=32.0))]
#[allow(clippy::too_many_arguments)]
fn fuse(
    py: Python<'_>,
    inputs: Vec<PyRef<'_, PyFusionInput>>,
    method: &str,
    target_fwhm_factor: f64,
    regularization: f64,
    guard: f64,
    align: bool,
    match_levels: bool,
    reference: usize,
    edge_taper: f64,
) -> PyResult<PyFusion> {
    let method: FusionMethod = method.parse().map_err(fusion_error)?;
    let options = FusionOptions {
        method,
        target_fwhm_factor,
        regularization,
        guard,
        align,
        match_levels,
        reference,
        edge_taper,
    };
    // The inputs are frozen, so they can be read without the GIL.
    let borrowed: Vec<&FusionInput> = inputs.iter().map(|input| &input.inner).collect();
    let fusion = py
        .detach(|| seiza_stacking::fuse(&borrowed, &options))
        .map_err(fusion_error)?;
    drop(borrowed);
    drop(inputs);
    let report = Py::new(py, PyFusionReport::new(py, &fusion.report)?)?;
    let image = into_image_array(py, fusion.image)?.unbind();
    Ok(PyFusion { image, report })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFusionInput>()?;
    module.add_class::<PyFusionWarning>()?;
    module.add_class::<PyFusionInputReport>()?;
    module.add_class::<PyFusionReport>()?;
    module.add_class::<PyFusion>()?;
    module.add_function(wrap_pyfunction!(fuse, module)?)?;
    Ok(())
}
