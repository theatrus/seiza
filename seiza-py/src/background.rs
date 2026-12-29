use crate::arrays::{float_array, float_image_view};
use numpy::{IntoPyArray, PyArray2, PyArrayDyn, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seiza_background::{
    BackgroundConfig, BackgroundFit, CorrectionMode, ModelConfig, SampleStatus,
    fit_background_against_reference, fit_background_masked,
};

type PyBackgroundSample = (usize, usize, Vec<f32>, f32, f32, &'static str);

#[pyclass(frozen, name = "BackgroundModel", module = "seiza")]
struct PyBackgroundModel {
    fit: BackgroundFit,
}

#[pymethods]
impl PyBackgroundModel {
    #[getter]
    fn width(&self) -> usize {
        self.fit.width
    }

    #[getter]
    fn height(&self) -> usize {
        self.fit.height
    }

    #[getter]
    fn channels(&self) -> usize {
        self.fit.channels
    }

    #[getter]
    fn reference(&self) -> Vec<f64> {
        self.fit.reference.clone()
    }

    #[getter]
    fn model_kind(&self) -> &'static str {
        self.fit.model.family_name()
    }

    #[getter]
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        Ok(crate::convert::to_python(py, &self.fit.diagnostics)?.cast_into()?)
    }

    /// `(x, y, values, dispersion, weight, status)` for model diagnostics.
    fn samples(&self) -> Vec<PyBackgroundSample> {
        self.fit
            .samples
            .iter()
            .map(|sample| {
                (
                    sample.x,
                    sample.y,
                    sample.values.clone(),
                    sample.dispersion,
                    sample.weight,
                    match sample.status {
                        SampleStatus::Accepted => "accepted",
                        SampleStatus::RejectedNoise => "rejected_noise",
                        SampleStatus::RejectedResidual => "rejected_residual",
                    },
                )
            })
            .collect()
    }

    /// Render the fitted background. This is the only operation that allocates
    /// a full-size model image.
    fn render<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let values = py
            .detach(|| self.fit.render_model())
            .map_err(|error| crate::EngineError::new_err(error.to_string()))?;
        float_array(
            py,
            self.fit.width,
            self.fit.height,
            self.fit.channels,
            values,
        )
    }

    /// Correct an image with the fitted model while preserving NaNs.
    ///
    /// The input array is read in place while the GIL is released; do not
    /// mutate it from another thread until the call returns.
    #[pyo3(signature = (image, *, mode="subtract", strength=1.0))]
    fn correct<'py>(
        &self,
        py: Python<'py>,
        image: PyReadonlyArrayDyn<'_, f32>,
        mode: &str,
        strength: f64,
    ) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let image = float_image_view(&image)?;
        if (image.width, image.height, image.channels)
            != (self.fit.width, self.fit.height, self.fit.channels)
        {
            return Err(PyValueError::new_err(
                "image shape differs from the fitted background model",
            ));
        }
        let mode = correction_mode(mode)?;
        let corrected = py
            .detach(|| self.fit.correct_with_strength(image.data, mode, strength))
            .map_err(|error| crate::EngineError::new_err(error.to_string()))?;
        float_array(py, image.width, image.height, image.channels, corrected)
    }

    /// Correct one rectangle of the fitted image and return it.
    ///
    /// `image` holds the rectangle whose top-left pixel is (`x`, `y`) in the
    /// fitted image; its shape gives the rectangle's width and height. Each
    /// sample gets the value `correct` gives it in the whole image. NaNs are
    /// preserved.
    ///
    /// The input array is read in place while the GIL is released; do not
    /// mutate it from another thread until the call returns.
    #[pyo3(signature = (image, x, y, *, mode="subtract", strength=1.0))]
    fn correct_region<'py>(
        &self,
        py: Python<'py>,
        image: PyReadonlyArrayDyn<'_, f32>,
        x: usize,
        y: usize,
        mode: &str,
        strength: f64,
    ) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let image = float_image_view(&image)?;
        if image.channels != self.fit.channels {
            return Err(PyValueError::new_err(
                "image channel count differs from the fitted background model",
            ));
        }
        let mode = correction_mode(mode)?;
        let corrected = py
            .detach(|| {
                let mut corrected = image.data.to_vec();
                self.fit
                    .correct_region_in_place_with_strength(
                        &mut corrected,
                        x,
                        y,
                        image.width,
                        image.height,
                        mode,
                        strength,
                    )
                    .map(|()| corrected)
            })
            .map_err(|error| crate::EngineError::new_err(error.to_string()))?;
        float_array(py, image.width, image.height, image.channels, corrected)
    }

    fn __repr__(&self) -> String {
        format!(
            "BackgroundModel(width={}, height={}, channels={}, model={}, accepted_samples={})",
            self.fit.width,
            self.fit.height,
            self.fit.channels,
            self.fit.model.family_name(),
            self.fit.diagnostics.accepted_samples,
        )
    }
}

type PyReference<'py> = (Bound<'py, PyArrayDyn<f32>>, Vec<Vec<f64>>);

/// Return (mask, info) for the solved target grid. True pixels are excluded
/// from estimation by fit_background. Pass a local objects.bin or directory,
/// or use the standard locations. Empty names select extended objects in the
/// field. A nonempty list restricts protection to those names or IDs.
/// Padding adds a square margin of that many pixels around the mask.
#[pyfunction]
#[pyo3(signature = (wcs, width, height, *, catalog_path=None, names=None, padding=0))]
fn background_catalog_mask<'py>(
    py: Python<'py>,
    wcs: &crate::PyWcs,
    width: usize,
    height: usize,
    catalog_path: Option<std::path::PathBuf>,
    names: Option<Vec<String>>,
    padding: u32,
) -> PyResult<(Bound<'py, PyArray2<bool>>, Bound<'py, PyAny>)> {
    use seiza_background::catalog::{self, CatalogMaskOptions};
    let options = CatalogMaskOptions {
        names: names.unwrap_or_default(),
        padding,
    };
    let result = py.detach(|| {
        let file = seiza::data_paths::objects(catalog_path.as_deref())
            .map_err(|e| crate::EngineError::new_err(e.to_string()))?;
        let objects = seiza::objects::ObjectCatalog::open(&file)?;
        catalog::background_catalog_mask(&objects, &wcs.wcs, width, height, &options)
            .map_err(|e| crate::EngineError::new_err(e.to_string()))
    })?;
    let mask = numpy::ndarray::Array2::from_shape_vec((height, width), result.mask)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        mask.into_pyarray(py),
        crate::convert::to_python(py, &result.info)?,
    ))
}

/// Find and cache the original narrowband FITS for a plate solution.
/// A plan skips FITS downloads. Use offline=True to forbid network access,
/// including field indexes. Sends field IDs to Columbia or Swarthmore,
/// or coordinates and extent to CDS. NSNS is CC BY-NC-SA 4.0.
/// Commercial use of SHASSA requires permission.
#[pyfunction]
#[pyo3(signature = (survey, wcs, width, height, *, cache_dir=None, mdw_index=None, offline=false, plan_only=false, max_fields=16))]
#[allow(clippy::too_many_arguments)]
fn survey_references<'py>(
    py: Python<'py>,
    survey: &str,
    wcs: &crate::PyWcs,
    width: usize,
    height: usize,
    cache_dir: Option<std::path::PathBuf>,
    mdw_index: Option<std::path::PathBuf>,
    offline: bool,
    plan_only: bool,
    max_fields: usize,
) -> PyResult<Bound<'py, PyAny>> {
    use seiza_background::survey::{self, Survey, SurveyOptions};
    let survey = survey
        .parse::<Survey>()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let options = SurveyOptions {
        cache_dir,
        mdw_index,
        offline,
        plan_only,
        max_fields,
    };
    let fields = py.detach(|| {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(survey::survey_references(
                survey, &wcs.wcs, width, height, &options,
            ))
            .map_err(|error| crate::EngineError::new_err(error.to_string()))
    })?;
    crate::convert::to_python(py, &fields)
}

/// Combine registered panels with the same passband and photometric gain.
/// Return (image, offsets). The per-panel, per-channel offsets are the
/// constants added to align zero points. A non-finite channel marks a gap.
/// The inputs are borrowed while the GIL is released. Keep them unchanged.
#[pyfunction]
fn combine_background_references<'py>(
    py: Python<'py>,
    references: Vec<PyReadonlyArrayDyn<'py, f32>>,
) -> PyResult<PyReference<'py>> {
    let views = references
        .iter()
        .map(float_image_view)
        .collect::<PyResult<Vec<_>>>()?;
    let first = views
        .first()
        .ok_or_else(|| PyValueError::new_err("at least one reference is required"))?;
    let (w, h, c) = (first.width, first.height, first.channels);
    if views
        .iter()
        .any(|v| (v.width, v.height, v.channels) != (w, h, c))
    {
        return Err(PyValueError::new_err(
            "all reference images must have the same shape",
        ));
    }
    let inputs = views.iter().map(|v| v.data).collect::<Vec<_>>();
    let combined = py
        .detach(|| seiza_background::combine_background_references(&inputs, w, h, c))
        .map_err(|e| crate::EngineError::new_err(e.to_string()))?;
    Ok((float_array(py, w, h, c, combined.data)?, combined.offsets))
}

/// Fit a deterministic robust background or gradient model to a linear image.
///
/// ``model="multiscale"`` models the background from the whole image down
/// to ``scale``, a fraction of the longest side, with ``smoothness`` and
/// ``protection`` from 0 to 1. With ``reference``, an image of the same sky
/// on the same pixel grid that has no gradient of its own, the multiscale
/// model is fitted to what the image has and the reference has not;
/// ``diagnostics["reference_scale"]`` then holds the factor per channel
/// that brings the reference's brightness to the image's.
///
/// With the same registered reference, ``model="wavelet"`` uses signed
/// wavelet bands of paired pixel differences. Pass ``reference_scale``
/// as one positive multiplier per channel to override automatic matching.
/// For residual vignetting, fit ``model="illumination"`` and apply it
/// with ``mode="divide"`` before fitting the additive gradient.
///
/// Exclude pixels with a true mask entry or supply normalized ellipses
/// and polygons in ``protected_regions``. These exclude measurements
/// from the fit. The correction applies over the whole image.
///
/// The input arrays are read in place while the GIL is released; do not
/// mutate them from another thread until the call returns.
#[pyfunction]
#[pyo3(signature = (image, *, mask=None, protected_regions=None, reference=None, reference_scale=None, model="polynomial", degree=2, ridge=1.0e-8, rbf_smoothing=0.01, max_control_points=192, allow_radial_basis=false, minimum_improvement=0.12, scale=0.125, smoothness=0.5, protection=1.0, samples_per_axis=12, sample_radius=None, search_steps=4, sample_rejection_sigma=3.5, fit_rejection_sigma=3.0, fit_rejection_iterations=3, border_fraction=0.03))]
#[allow(clippy::too_many_arguments)]
fn fit_background(
    py: Python<'_>,
    image: PyReadonlyArrayDyn<'_, f32>,
    mask: Option<PyReadonlyArrayDyn<'_, bool>>,
    protected_regions: Option<&Bound<'_, PyAny>>,
    reference: Option<PyReadonlyArrayDyn<'_, f32>>,
    reference_scale: Option<Vec<f64>>,
    model: &str,
    degree: u8,
    ridge: f64,
    rbf_smoothing: f64,
    max_control_points: usize,
    allow_radial_basis: bool,
    minimum_improvement: f64,
    scale: f64,
    smoothness: f64,
    protection: f64,
    samples_per_axis: usize,
    sample_radius: Option<usize>,
    search_steps: usize,
    sample_rejection_sigma: f64,
    fit_rejection_sigma: f64,
    fit_rejection_iterations: usize,
    border_fraction: f64,
) -> PyResult<PyBackgroundModel> {
    let image = float_image_view(&image)?;
    let mask = match &mask {
        Some(mask) => {
            if mask.shape() != [image.height, image.width] {
                return Err(PyValueError::new_err(
                    "background mask must have shape (height, width)",
                ));
            }
            Some(
                mask.as_slice()
                    .map_err(|_| PyValueError::new_err("background mask must be C-contiguous"))?,
            )
        }
        None => None,
    };
    if reference_scale.is_some() && !model.eq_ignore_ascii_case("wavelet") {
        return Err(PyValueError::new_err(
            "reference_scale requires the wavelet model",
        ));
    }
    let model = if model.eq_ignore_ascii_case("wavelet") {
        ModelConfig::Wavelet {
            scale,
            smoothness,
            reference_scale,
        }
    } else if model.eq_ignore_ascii_case("illumination") {
        ModelConfig::Illumination
    } else if model.eq_ignore_ascii_case("multiscale") {
        ModelConfig::Multiscale {
            scale,
            smoothness,
            protection,
        }
    } else {
        background_model(
            model,
            degree,
            ridge,
            rbf_smoothing,
            max_control_points,
            allow_radial_basis,
            minimum_improvement,
        )?
    };
    let reference = match &reference {
        Some(reference) => {
            let view = float_image_view(reference)?;
            if (view.width, view.height, view.channels)
                != (image.width, image.height, image.channels)
            {
                return Err(PyValueError::new_err(
                    "background reference must have the image's shape",
                ));
            }
            Some(view.data)
        }
        None => None,
    };
    let config = BackgroundConfig {
        model,
        samples_per_axis,
        sample_radius,
        search_steps,
        sample_rejection_sigma,
        fit_rejection_sigma,
        fit_rejection_iterations,
        border_fraction,
        protected_regions: match protected_regions {
            Some(regions) => crate::convert::from_python(regions, "protected_regions")?,
            None => Vec::new(),
        },
    };
    let fit = py
        .detach(|| match reference {
            Some(reference) => fit_background_against_reference(
                image.data,
                reference,
                image.width,
                image.height,
                image.channels,
                mask,
                &config,
            ),
            None => fit_background_masked(
                image.data,
                image.width,
                image.height,
                image.channels,
                mask,
                &config,
            ),
        })
        .map_err(|error| crate::EngineError::new_err(error.to_string()))?;
    Ok(PyBackgroundModel { fit })
}

fn background_model(
    model: &str,
    degree: u8,
    ridge: f64,
    rbf_smoothing: f64,
    max_control_points: usize,
    allow_radial_basis: bool,
    minimum_improvement: f64,
) -> PyResult<ModelConfig> {
    match model.to_ascii_lowercase().replace('-', "_").as_str() {
        "automatic" | "auto" => Ok(ModelConfig::Automatic {
            max_degree: degree,
            ridge,
            rbf_smoothing,
            max_control_points,
            allow_radial_basis,
            minimum_improvement,
        }),
        "polynomial" | "poly" => Ok(ModelConfig::Polynomial { degree, ridge }),
        "radial_basis" | "rbf" => Ok(ModelConfig::RadialBasis {
            smoothing: rbf_smoothing,
            max_control_points,
        }),
        _ => Err(PyValueError::new_err(
            "background model must be automatic, polynomial, radial_basis, multiscale, wavelet, or illumination",
        )),
    }
}

/// Choose one background surface for the channels of one image that were
/// fitted one at a time with ``model="automatic"``.
///
/// Automatic selection runs per fit, so channels fitted apart can each land
/// on a different surface, and correcting them with different shapes leaves
/// a colour cast that grows toward the edges. This averages each candidate's
/// held-out error over every fit and chooses as one fit would. Pass the
/// automatic settings the fits used. Returns the :func:`fit_background`
/// keyword arguments of the chosen surface, to fit every channel again
/// with, or ``None`` when the fits share no choice.
#[pyfunction]
#[pyo3(signature = (models, *, degree=2, ridge=1.0e-8, rbf_smoothing=0.01, max_control_points=192, allow_radial_basis=false, minimum_improvement=0.12))]
#[allow(clippy::too_many_arguments)]
fn select_shared_model<'py>(
    py: Python<'py>,
    models: Vec<PyRef<'py, PyBackgroundModel>>,
    degree: u8,
    ridge: f64,
    rbf_smoothing: f64,
    max_control_points: usize,
    allow_radial_basis: bool,
    minimum_improvement: f64,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let automatic = background_model(
        "automatic",
        degree,
        ridge,
        rbf_smoothing,
        max_control_points,
        allow_radial_basis,
        minimum_improvement,
    )?;
    let fits: Vec<&BackgroundFit> = models.iter().map(|model| &model.fit).collect();
    let Some(shared) = seiza_background::select_shared_model(&automatic, &fits) else {
        return Ok(None);
    };
    let keywords = PyDict::new(py);
    match shared {
        ModelConfig::Polynomial { degree, ridge } => {
            keywords.set_item("model", "polynomial")?;
            keywords.set_item("degree", degree)?;
            keywords.set_item("ridge", ridge)?;
        }
        ModelConfig::RadialBasis {
            smoothing,
            max_control_points,
        } => {
            keywords.set_item("model", "radial_basis")?;
            keywords.set_item("rbf_smoothing", smoothing)?;
            keywords.set_item("max_control_points", max_control_points)?;
        }
        _ => return Ok(None),
    }
    Ok(Some(keywords))
}

fn correction_mode(mode: &str) -> PyResult<CorrectionMode> {
    match mode.to_ascii_lowercase().as_str() {
        "subtract" => Ok(CorrectionMode::Subtract),
        "divide" => Ok(CorrectionMode::Divide),
        _ => Err(PyValueError::new_err(
            "background correction mode must be subtract or divide",
        )),
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(background_catalog_mask, module)?)?;
    module.add_class::<PyBackgroundModel>()?;
    module.add_function(wrap_pyfunction!(survey_references, module)?)?;
    module.add_function(wrap_pyfunction!(combine_background_references, module)?)?;
    module.add_function(wrap_pyfunction!(fit_background, module)?)?;
    module.add_function(wrap_pyfunction!(select_shared_model, module)?)?;
    Ok(())
}
