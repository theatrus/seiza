use crate::{
    PyWcs,
    arrays::float_image_view,
    convert::{from_python, to_python},
};
use numpy::PyReadonlyArrayDyn;
use pyo3::{exceptions::PyValueError, prelude::*};
use seiza::minor_bodies::MinorBodyCatalog;
use seiza_science::transients::{self, Frame, Options};
use std::path::PathBuf;

/// Detect compact sources in a solved mono exposure. jd is the midpoint in TT.
/// Keep the image unchanged until the call returns.
#[pyfunction]
#[pyo3(signature=(image,wcs,jd,*,sigma=4.0))]
fn detect_frame<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, f32>,
    wcs: &PyWcs,
    jd: f64,
    sigma: f32,
) -> PyResult<Bound<'py, PyAny>> {
    let v = float_image_view(&image)?;
    if v.channels != 1 {
        return Err(PyValueError::new_err("expected a mono exposure"));
    }
    let dims = (u32::try_from(v.width)?, u32::try_from(v.height)?);
    let frame = py
        .detach(|| transients::detect_frame(v.data, dims, &wcs.wcs, jd, sigma))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    to_python(py, &frame)
}

/// Link sky detections across a night. A reference enables stationary flags.
/// catalog_path points to a local minor-bodies.bin. Rates are arcseconds per hour.
#[pyfunction]
#[pyo3(signature=(frames,*,reference=None,catalog_path=None,radius_arcsec=1.5,min_frames=4,max_speed=600.0,catalog_radius_arcsec=10.0))]
#[allow(clippy::too_many_arguments)]
fn flag_transients<'py>(
    py: Python<'py>,
    frames: &Bound<'py, PyAny>,
    reference: Option<&Bound<'py, PyAny>>,
    catalog_path: Option<PathBuf>,
    radius_arcsec: f64,
    min_frames: usize,
    max_speed: f64,
    catalog_radius_arcsec: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let frames: Vec<Frame> = from_python(frames, "frames")?;
    let reference: Option<Vec<(f64, f64)>> =
        reference.map(|v| from_python(v, "reference")).transpose()?;
    let options = Options {
        radius_arcsec,
        min_frames,
        max_speed,
        catalog_radius_arcsec,
    };
    let flags = py.detach(|| {
        let catalog = catalog_path
            .as_deref()
            .map(MinorBodyCatalog::open)
            .transpose()?;
        transients::flag_transients(&frames, reference.as_deref(), catalog.as_ref(), &options)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    })?;
    to_python(py, &flags)
}
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(detect_frame, m)?)?;
    m.add_function(wrap_pyfunction!(flag_transients, m)?)?;
    Ok(())
}
