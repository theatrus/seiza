use crate::stacking::{keep_first, python_cancel_signal};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::path::PathBuf;

/// Calibration masters loaded once for repeated raw light diagnostics.
#[pyclass(frozen, name = "CalibrationMasters", module = "seiza")]
struct PyCalibrationMasters {
    inner: seiza_stacking::CalibrationMasters,
}

#[pymethods]
impl PyCalibrationMasters {
    #[new]
    #[pyo3(signature = (*, bias=None, dark=None, flat=None, dark_exposure_seconds=None))]
    fn new(
        py: Python<'_>,
        bias: Option<PathBuf>,
        dark: Option<PathBuf>,
        flat: Option<PathBuf>,
        dark_exposure_seconds: Option<f64>,
    ) -> PyResult<Self> {
        let inner = py
            .detach(|| crate::stacking::load_calibration(bias, dark, flat, dark_exposure_seconds))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Read one light and check it against the loaded masters. An exposure
    /// override applies only to this call.
    #[pyo3(signature = (path, *, exposure_seconds=None))]
    fn diagnostics<'py>(
        &self,
        py: Python<'py>,
        path: PathBuf,
        exposure_seconds: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let report = py
            .detach(|| {
                let mut light = seiza_stacking::FitsFrame::open(path)?;
                if let Some(seconds) = exposure_seconds {
                    light.override_exposure(seconds)?;
                }
                self.inner.calibration_diagnostics(&light)
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        crate::convert::to_python(py, &report)
    }
}

/// Measure signed background levels before flat correction in the light's units.
#[pyfunction]
#[pyo3(signature = (path, *, bias=None, dark=None, flat=None, dark_exposure_seconds=None, exposure_seconds=None))]
fn calibration_diagnostics<'py>(
    py: Python<'py>,
    path: PathBuf,
    bias: Option<PathBuf>,
    dark: Option<PathBuf>,
    flat: Option<PathBuf>,
    dark_exposure_seconds: Option<f64>,
    exposure_seconds: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    PyCalibrationMasters::new(py, bias, dark, flat, dark_exposure_seconds)?.diagnostics(
        py,
        path,
        exposure_seconds,
    )
}

/// Measure a single raw light. Pass the complete result to classify_light_quality.
/// normalized_full_scale gives the camera ADU at 1.0 for normalized clipping limits.
#[pyfunction]
#[pyo3(signature = (path, *, group=None, panel=None, filter=None, exposure_s=None, normalized_full_scale=None, background_calibration=None))]
#[allow(clippy::too_many_arguments)]
fn measure_light_quality<'py>(
    py: Python<'py>,
    path: PathBuf,
    group: Option<String>,
    panel: Option<String>,
    filter: Option<String>,
    exposure_s: Option<f64>,
    normalized_full_scale: Option<f64>,
    background_calibration: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let options = seiza_analysis::quality::LightOptions {
        group: group.unwrap_or_default(),
        panel,
        filter,
        exposure_s,
        normalized_full_scale,
        background_calibration: background_calibration
            .map(|v| crate::convert::from_python(v, "background_calibration"))
            .transpose()?,
    };
    let measurement = py
        .detach(|| seiza_analysis::quality::measure_light_quality(&path, &options))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    crate::convert::to_python(py, &measurement)
}

/// Group comparable exposures and return advisory assessments in input order.
#[pyfunction]
fn classify_light_quality<'py>(
    py: Python<'py>,
    measurements: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let items: Vec<seiza_analysis::quality::LightMeasurement> =
        crate::convert::from_python(measurements, "measurements")?;
    let report = py.detach(|| seiza_analysis::quality::classify_light_quality(&items));
    crate::convert::to_python(py, &report)
}

/// Screen raw lights for foreground shadows, lost stars, cloud and streaks.
#[pyfunction]
#[pyo3(signature = (paths, *, groups=None, cancel=None, progress=None))]
fn screen_lights<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    groups: Option<Vec<String>>,
    cancel: Option<Py<PyAny>>,
    progress: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (signal, raised) = python_cancel_signal(cancel);
    let result = py.detach(|| {
        seiza_analysis::screening::screen_lights_with_groups(
            &paths,
            groups.as_deref(),
            &signal,
            |completed, total| {
                let Some(callback) = &progress else {
                    return;
                };
                // The signal stops the work after a callback raises.
                if raised.lock().is_ok_and(|slot| slot.is_none())
                    && let Err(error) = Python::attach(|py| callback.call1(py, (completed, total)))
                {
                    keep_first(&raised, error);
                }
            },
        )
    });
    if let Some(error) = raised.lock().ok().and_then(|mut slot| slot.take()) {
        return Err(error);
    }
    let result = result.map_err(|e| PyValueError::new_err(e.to_string()))?;
    crate::convert::to_python(py, &result)
}

/// Return schema-3 mono/CFA/RGB component measurements and filter/component baselines.
/// Sampling geometry maps CFA sizes to original-image pixels without debayering.
#[pyfunction]
#[pyo3(signature = (inputs, *, samples=262_144, filter=None, max_frames=None, metrics_only=false))]
fn analyze_project(
    py: Python<'_>,
    inputs: Vec<PathBuf>,
    samples: usize,
    filter: Option<String>,
    max_frames: Option<usize>,
    metrics_only: bool,
) -> PyResult<Bound<'_, PyAny>> {
    let report = py
        .detach(|| {
            seiza_analysis::analyze(
                &inputs,
                &seiza_analysis::AnalysisOptions {
                    samples,
                    filter,
                    max_frames,
                    metrics_only,
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    crate::convert::to_python(py, &report)
}
#[pyfunction]
fn analysis_html(report: &Bound<'_, PyAny>) -> PyResult<String> {
    let report = crate::convert::from_python(report, "report")?;
    seiza_analysis::render_html(&report).map_err(|e| PyValueError::new_err(e.to_string()))
}
#[pyfunction]
fn stack_report_html(report: &Bound<'_, PyAny>) -> PyResult<String> {
    let report = crate::convert::from_python(report, "report")?;
    seiza_analysis::render_stack_html(&report).map_err(|e| PyValueError::new_err(e.to_string()))
}
/// Render a schema-1 collection of labeled completed-stack reports.
#[pyfunction]
fn stack_collection_html(report: &Bound<'_, PyAny>) -> PyResult<String> {
    let report = crate::convert::from_python(report, "report")?;
    seiza_analysis::render_stack_collection_html(&report)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}
/// Select cheap retained diagnostics or rich source analysis, independently of stacking.
#[pyfunction]
#[pyo3(signature = (report=None, *, level="cheap", inputs=Vec::new()))]
fn prepare_stack_report<'py>(
    py: Python<'py>,
    report: Option<&Bound<'py, PyAny>>,
    level: &str,
    inputs: Vec<PathBuf>,
) -> PyResult<Bound<'py, PyAny>> {
    let report = report
        .map(|r| crate::convert::from_python(r, "report"))
        .transpose()?;
    let result = py
        .detach(|| seiza_analysis::prepare_stack_report(report, level, &inputs))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    crate::convert::to_python(py, &result)
}
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCalibrationMasters>()?;
    m.add_function(wrap_pyfunction!(calibration_diagnostics, m)?)?;
    m.add_function(wrap_pyfunction!(measure_light_quality, m)?)?;
    m.add_function(wrap_pyfunction!(classify_light_quality, m)?)?;
    m.add_function(wrap_pyfunction!(screen_lights, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_project, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_stack_report, m)?)?;
    m.add_function(wrap_pyfunction!(analysis_html, m)?)?;
    m.add_function(wrap_pyfunction!(stack_report_html, m)?)?;
    m.add_function(wrap_pyfunction!(stack_collection_html, m)?)?;
    Ok(())
}
