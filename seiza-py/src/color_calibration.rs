use crate::PyWcs;
use crate::arrays::{image_array, linear_image};
use numpy::{PyArrayDyn, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seiza::catalog::gaia_dr4::{
    GaiaDr4Catalog, GaiaDr4Cone, GaiaDr4Spectrum, GaiaDr4Star, GaiaDr4XpClient, GaiaDr4XpError,
};
use seiza_compose::{
    ColorCalibration, ColorCalibrationOptions, ColorCalibrationOutcome, ColorFit, GaiaColorSource,
    GaiaColors, SOLAR_BP_RP, calibrate_and_stretch as rust_calibrate_and_stretch,
    calibrate_color as rust_calibrate_color, calibrate_color_image as rust_calibrate_color_image,
    place_gaia_sources,
};
use seiza_stretch::{StretchConfig, StretchStack};

/// Read Gaia DR4 astrometry, photometry, and sampled XP from a local catalog.
/// The result includes the epoch, wavelength grid, and sources in the cone.
/// With fetch_xp=True, fill missing spectra from the local cache, Seiza packs,
/// and then ESA.
#[pyfunction]
#[pyo3(signature = (path, ra, dec, radius_deg, max_mag=20.0, *, fetch_xp=false))]
fn gaia_dr4_catalog_cone(
    py: Python<'_>,
    path: std::path::PathBuf,
    ra: f64,
    dec: f64,
    radius_deg: f64,
    max_mag: f32,
    fetch_xp: bool,
) -> PyResult<Py<PyDict>> {
    let (coverage, cell, stars) = py
        .detach(|| {
            let catalog = GaiaDr4Catalog::open(&path)?;
            let cone = GaiaDr4Cone {
                ra,
                dec,
                radius_deg,
                max_mag,
            };
            let stars = if fetch_xp {
                let manager = seiza::downloads::CatalogManager::builder()
                    .build()
                    .map_err(std::io::Error::other)?;
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?
                    .block_on(catalog.cone_search_with_xp(cone, &manager))
            } else {
                catalog.cone_search(cone)
            }
            .map_err(std::io::Error::other)?;
            Ok::<_, std::io::Error>((catalog.coverage(), catalog.cell(), stars))
        })
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let rows = stars
        .into_iter()
        .map(|star| -> PyResult<_> {
            let row = PyDict::new(py);
            row.set_item("source_id", star.source_id)?;
            row.set_item("ra", star.ra)?;
            row.set_item("dec", star.dec)?;
            row.set_item("g", star.g)?;
            row.set_item("bp", star.bp)?;
            row.set_item("rp", star.rp)?;
            row.set_item("g_flux_over_error", star.g_flux_over_error)?;
            row.set_item("bp_flux_over_error", star.bp_flux_over_error)?;
            row.set_item("rp_flux_over_error", star.rp_flux_over_error)?;
            row.set_item("ruwe", star.ruwe)?;
            row.set_item("pmra", star.pmra)?;
            row.set_item("pmdec", star.pmdec)?;
            row.set_item("parallax_mas", star.parallax_mas)?;
            row.set_item("parallax_error_mas", star.parallax_error_mas)?;
            let distance = star
                .gsp_phot_distance
                .map(|values| -> PyResult<_> {
                    let distance = PyDict::new(py);
                    distance.set_item("distance_pc", values.distance_parsecs)?;
                    distance.set_item("lower_pc", values.lower_parsecs)?;
                    distance.set_item("upper_pc", values.upper_parsecs)?;
                    Ok(distance.unbind())
                })
                .transpose()?;
            row.set_item("gsp_phot_distance", distance)?;
            let xp = star.xp.map(|values| xp_spectrum(py, values)).transpose()?;
            row.set_item("xp", xp)?;
            Ok(row.unbind())
        })
        .collect::<PyResult<Vec<_>>>()?;
    let result = PyDict::new(py);
    let scope = PyDict::new(py);
    scope.set_item("ra", coverage.ra)?;
    scope.set_item("dec", coverage.dec)?;
    scope.set_item("radius_deg", coverage.radius_deg)?;
    scope.set_item("max_mag", coverage.max_mag)?;
    let cell = cell
        .map(|cell| -> PyResult<_> {
            let result = PyDict::new(py);
            result.set_item("order", cell.order)?;
            result.set_item("pixel", cell.pixel)?;
            Ok(result)
        })
        .transpose()?;
    result.set_item("healpix_cell", cell)?;
    result.set_item("coverage", scope)?;
    result.set_item("epoch", GaiaDr4Star::EPOCH)?;
    result.set_item("wavelengths_nm", GaiaDr4Spectrum::WAVELENGTHS_NM.to_vec())?;
    result.set_item("stars", rows)?;
    Ok(result.unbind())
}

fn xp_spectrum(py: Python<'_>, spectrum: GaiaDr4Spectrum) -> PyResult<Py<PyDict>> {
    let result = PyDict::new(py);
    result.set_item("flux", spectrum.flux)?;
    result.set_item("flux_error", spectrum.flux_error)?;
    Ok(result.unbind())
}

/// Read mean XP by Gaia DR4 source ID from local data, Seiza packs, or ESA.
/// The result contains the wavelength grid and spectra keyed by integer source ID.
/// Sources without published XP are omitted.
#[pyfunction]
fn gaia_dr4_xp_live(py: Python<'_>, source_ids: Vec<u64>) -> PyResult<Py<PyDict>> {
    let spectra = py
        .detach(|| {
            let client = GaiaDr4XpClient::new()?;
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?
                .block_on(client.spectra(&source_ids))
        })
        .map_err(|error| match error {
            GaiaDr4XpError::InvalidSource(_) => PyValueError::new_err(error.to_string()),
            _ => PyRuntimeError::new_err(error.to_string()),
        })?;
    let rows = PyDict::new(py);
    for (source_id, spectrum) in spectra {
        rows.set_item(source_id, xp_spectrum(py, spectrum)?)?;
    }
    let result = PyDict::new(py);
    result.set_item("wavelengths_nm", GaiaDr4Spectrum::WAVELENGTHS_NM.to_vec())?;
    result.set_item("spectra", rows)?;
    Ok(result.unbind())
}

/// Fetch Gaia DR3 photometry within `radius_deg` of `(ra, dec)` (degrees)
/// down to G `max_mag` from the ESA Gaia archive.
///
/// Returns a list of dicts with `ra`, `dec` (J2016.0), `pmra`, `pmdec`
/// (mas/yr), `g`, `bp`, `rp` and `ruwe`; absent values are None. A wide
/// field can take several minutes; keep the result for reuse.
#[pyfunction]
#[pyo3(signature = (ra, dec, radius_deg, max_mag=15.0))]
fn gaia_photometry_cone(
    py: Python<'_>,
    ra: f64,
    dec: f64,
    radius_deg: f64,
    max_mag: f32,
) -> PyResult<Vec<Py<PyDict>>> {
    let stars = py
        .detach(|| {
            let downloader = seiza_sources::SourceDownloader::new()?;
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|error| seiza_sources::Error::GaiaJobFailed(error.to_string()))?;
            runtime.block_on(downloader.gaia_photometry_cone(ra, dec, radius_deg, max_mag))
        })
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    stars
        .into_iter()
        .map(|star| {
            let row = PyDict::new(py);
            row.set_item("ra", star.ra)?;
            row.set_item("dec", star.dec)?;
            row.set_item("pmra", star.pmra)?;
            row.set_item("pmdec", star.pmdec)?;
            row.set_item("g", star.g)?;
            row.set_item("bp", star.bp)?;
            row.set_item("rp", star.rp)?;
            row.set_item("ruwe", star.ruwe)?;
            Ok(row.unbind())
        })
        .collect()
}

/// Read Gaia DR3 photometry within `radius_deg` of `(ra, dec)` (degrees)
/// down to G `max_mag` from an offline catalog (`stars-gaia-photometry.bin`,
/// from :func:`fetch_catalogs`). `path` is the catalog file or the
/// directory that holds it.
///
/// Returns dicts like :func:`gaia_photometry_cone`'s, but with positions
/// already at the catalog's epoch, so `pmra` and `pmdec` are None, and the
/// colour as `bp_rp` (None when Gaia's is missing or its astrometry is
/// unreliable).
#[pyfunction]
#[pyo3(signature = (path, ra, dec, radius_deg, max_mag=15.0))]
fn gaia_photometry_catalog_cone(
    py: Python<'_>,
    path: std::path::PathBuf,
    ra: f64,
    dec: f64,
    radius_deg: f64,
    max_mag: f32,
) -> PyResult<Vec<Py<PyDict>>> {
    let stars = py
        .detach(|| {
            let path = seiza::data_paths::gaia_photometry(Some(&path))
                .map_err(|error| error.to_string())?
                .ok_or("no Gaia photometry catalog is installed")?;
            let catalog = seiza::catalog::PhotometryCatalog::open(&path)
                .map_err(|error| format!("failed to open {}: {error}", path.display()))?;
            Ok::<_, String>(catalog.cone_search(ra, dec, radius_deg, max_mag))
        })
        .map_err(PyValueError::new_err)?;
    stars
        .into_iter()
        .map(|star| {
            let row = PyDict::new(py);
            row.set_item("ra", star.ra)?;
            row.set_item("dec", star.dec)?;
            row.set_item("pmra", py.None())?;
            row.set_item("pmdec", py.None())?;
            row.set_item("g", star.g)?;
            row.set_item("bp_rp", star.calibration_bp_rp())?;
            Ok(row.unbind())
        })
        .collect()
}

/// Read the Gaia DR3 XP spectra of the stars on a `width` × `height` image
/// solved by `wcs` from an offline catalog (`stars-gaia-spectra.bin`, which
/// ``seiza build-data gaia-spectra`` builds). `path` is the catalog file or
/// the directory that holds it.
///
/// Returns dicts with `source_id`, `ra` and `dec` (J2016.0 degrees),
/// `wavelengths` (nanometres) and `flux`: what ``spectral["xp_spectra"]``
/// takes, so that a spectral calibration predicts these stars from their
/// spectra.
#[pyfunction]
fn gaia_spectra_catalog(
    py: Python<'_>,
    path: std::path::PathBuf,
    wcs: PyRef<'_, PyWcs>,
    width: usize,
    height: usize,
) -> PyResult<Vec<Py<PyDict>>> {
    let wcs = wcs.wcs.clone();
    let spectra = py
        .detach(|| {
            let path = seiza::data_paths::gaia_spectra(Some(&path))
                .map_err(|error| error.to_string())?
                .ok_or("no Gaia spectra catalog is installed")?;
            let catalog = seiza::catalog::GaiaSpectraCatalog::open(&path)
                .map_err(|error| format!("failed to open {}: {error}", path.display()))?;
            Ok::<_, String>(seiza_compose::spectra_from_catalog(
                &catalog, &wcs, width, height,
            ))
        })
        .map_err(PyValueError::new_err)?;
    spectra
        .entries()
        .into_iter()
        .map(|(source_id, position, spectrum)| {
            let row = PyDict::new(py);
            row.set_item("source_id", source_id)?;
            row.set_item("ra", position.map(|(ra, _)| ra))?;
            row.set_item("dec", position.map(|(_, dec)| dec))?;
            let (wavelengths, flux): (Vec<f32>, Vec<f32>) =
                spectrum.points().iter().copied().unzip();
            row.set_item("wavelengths", wavelengths)?;
            row.set_item("flux", flux)?;
            Ok(row.unbind())
        })
        .collect()
}

/// The temperature in kelvins of the black body whose Gaia BP − RP colour
/// is `bp_rp`: what a spectral calibration takes a star without an XP
/// spectrum to be. Held at the ends of the table, 25 561 K at BP − RP −0.35
/// and 1 982 K at 3.5.
#[pyfunction]
fn gaia_black_body_temperature(bp_rp: f64) -> f64 {
    seiza_compose::spectral::gaia_black_body_temperature(bp_rp)
}

/// Photometric colour calibration fitted by :func:`calibrate_color`.
#[pyclass(frozen, name = "ColorCalibration", module = "seiza")]
pub(crate) struct PyColorCalibration {
    inner: ColorCalibration,
}

fn fit_dict<'py>(py: Python<'py>, fit: &ColorFit) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("intercept", fit.intercept)?;
    dict.set_item("slope", fit.slope)?;
    dict.set_item("scatter", fit.scatter)?;
    dict.set_item("stars", fit.stars)?;
    Ok(dict)
}

#[pymethods]
impl PyColorCalibration {
    /// Multipliers for R, G, B; green's is 1.
    #[getter]
    fn gains(&self) -> (f32, f32, f32) {
        let [r, g, b] = self.inner.gains;
        (r, g, b)
    }

    /// Offsets added after the gains, neutralizing the background.
    #[getter]
    fn offsets(&self) -> (f32, f32, f32) {
        let [r, g, b] = self.inner.offsets;
        (r, g, b)
    }

    /// Each channel's sky median before calibration.
    #[getter]
    fn background(&self) -> (f32, f32, f32) {
        let [r, g, b] = self.inner.background;
        (r, g, b)
    }

    /// ``"photometric"`` or ``"spectral"``: how the gains were found. In a
    /// spectral calibration the fits hold the measured colours less the
    /// predicted ones, with slope 0.
    #[getter]
    fn model(&self) -> &'static str {
        match self.inner.model {
            seiza_compose::ColorCalibrationModel::Photometric => "photometric",
            seiza_compose::ColorCalibrationModel::Spectral => "spectral",
        }
    }

    /// The line of `-2.5 log10(R / G)` against Gaia BP - RP.
    #[getter]
    fn red_fit<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        fit_dict(py, &self.inner.red_fit)
    }

    /// The line of `-2.5 log10(B / G)` against Gaia BP - RP.
    #[getter]
    fn blue_fit<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        fit_dict(py, &self.inner.blue_fit)
    }

    #[getter]
    fn white_bp_rp(&self) -> f32 {
        self.inner.white_bp_rp
    }

    #[getter]
    fn aperture_radius(&self) -> f64 {
        self.inner.aperture_radius
    }

    #[getter]
    fn aperture_correction(&self) -> (f64, f64, f64) {
        let [r, g, b] = self.inner.aperture_correction;
        (r, g, b)
    }

    #[getter]
    fn stars_offered(&self) -> usize {
        self.inner.stars_offered
    }

    #[getter]
    fn stars_measured(&self) -> usize {
        self.inner.stars_measured
    }

    /// How many measured stars a spectral calibration predicted from their
    /// own Gaia XP spectra; 0 in a photometric one.
    #[getter]
    fn stars_with_spectra(&self) -> usize {
        self.inner.stars_with_spectra
    }

    /// Numbers of fitted XP and BP−RP predictions, by red and blue fit.
    #[getter]
    fn prediction_counts(&self) -> [[usize; 2]; 2] {
        self.inner.prediction_counts()
    }

    /// Every cleanly measured star: a dict with `x`, `y`, `g`, `bp_rp`,
    /// `flux` (background-subtracted, aperture-corrected R, G, B), `used`
    /// (whether the red and the blue fit kept it) and `xp_spectrum` (whether
    /// its colours were predicted from its own XP spectrum).
    #[getter]
    fn measurements<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .measurements
            .iter()
            .map(|star| {
                let row = PyDict::new(py);
                row.set_item("x", star.x)?;
                row.set_item("y", star.y)?;
                row.set_item("g", star.g)?;
                row.set_item("bp_rp", star.bp_rp)?;
                let [r, g, b] = star.flux;
                row.set_item("flux", (r, g, b))?;
                let [red, blue] = star.used;
                row.set_item("used", (red, blue))?;
                row.set_item("xp_spectrum", star.xp_spectrum)?;
                Ok(row)
            })
            .collect()
    }

    /// The space the calibrated image is in, ``"srgb"``, ``"display_p3"``
    /// or ``"rec2020"``, as ``spectral["space"]`` asked; ``None`` leaves it
    /// in the camera's channels.
    #[getter]
    fn space(&self) -> Option<&'static str> {
        self.inner.space.map(|space| space.as_word())
    }

    /// From the camera's channels, after the gains and offsets, to linear
    /// light in :attr:`space`, by rows; ``None`` without a space. Each row
    /// sums to 1.
    #[getter]
    fn matrix(&self) -> Option<[[f32; 3]; 3]> {
        self.inner.matrix
    }

    /// Return a calibrated copy of a linear `(height, width, 3)` image:
    /// scaled by the gains and offsets, then, with a :attr:`space`, carried
    /// into it through :attr:`matrix`, a colour outside the space brought
    /// inside toward the gray of its luminance.
    fn apply<'py>(
        &self,
        py: Python<'py>,
        image: PyReadonlyArrayDyn<'_, f32>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let mut image = linear_image(image)?;
        py.detach(|| self.inner.apply(&mut image))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        image_array(py, &image)
    }

    fn __repr__(&self) -> String {
        let [r, g, b] = self.inner.gains;
        format!(
            "ColorCalibration(gains=({r:.4}, {g:.4}, {b:.4}), stars={}, white_bp_rp={})",
            self.inner.red_fit.stars.min(self.inner.blue_fit.stars),
            self.inner.white_bp_rp
        )
    }
}

/// Gaia rows as :func:`gaia_photometry_cone` or
/// :func:`gaia_photometry_catalog_cone` returns them; a `bp_rp` value is
/// used in place of `bp` and `rp`.
fn gaia_sources(gaia: &[Bound<'_, PyDict>]) -> PyResult<Vec<GaiaColorSource>> {
    let number = |row: &Bound<'_, PyDict>, key: &str| -> PyResult<Option<f64>> {
        match row.get_item(key)? {
            Some(value) if !value.is_none() => Ok(Some(value.extract::<f64>()?)),
            _ => Ok(None),
        }
    };
    gaia.iter()
        .map(|row| {
            let required = |key: &str| {
                number(row, key)?.ok_or_else(|| {
                    PyValueError::new_err(format!("every Gaia row needs a {key} value"))
                })
            };
            let bp_rp = match row.get_item("bp_rp")? {
                Some(value) => (!value.is_none())
                    .then(|| value.extract::<f64>())
                    .transpose()?,
                None => {
                    let (bp, rp) = (number(row, "bp")?, number(row, "rp")?);
                    bp.zip(rp).map(|(bp, rp)| bp - rp)
                }
            };
            Ok(GaiaColorSource {
                ra: required("ra")?,
                dec: required("dec")?,
                pmra: number(row, "pmra")?,
                pmdec: number(row, "pmdec")?,
                g: required("g")? as f32,
                bp_rp: bp_rp.map(|value| value as f32),
                ruwe: number(row, "ruwe")?.map(|ruwe| ruwe as f32),
                source_id: match row.get_item("source_id")? {
                    Some(value) if !value.is_none() => Some(value.extract::<i64>()?),
                    _ => None,
                },
            })
        })
        .collect()
}

/// What :func:`calibrate_color_image` or :func:`calibrate_and_stretch` did:
/// `status` is ``"calibrated"``, with the :class:`ColorCalibration` applied,
/// or ``"skipped"``, with the `reason` (``"no_solution"``, ``"no_catalog"``,
/// ``"no_stars"``, ``"too_few_stars"``, ``"not_rgb"``, ``"invalid_options"``
/// or ``"fit_failed"``) and its `detail`.
#[pyclass(frozen, name = "ColorCalibrationOutcome", module = "seiza")]
pub(crate) struct PyColorCalibrationOutcome {
    inner: ColorCalibrationOutcome,
}

#[pymethods]
impl PyColorCalibrationOutcome {
    #[getter]
    fn status(&self) -> &'static str {
        match self.inner {
            ColorCalibrationOutcome::Calibrated(_) => "calibrated",
            ColorCalibrationOutcome::Skipped(_) => "skipped",
        }
    }

    /// Why the image was not calibrated, or None.
    #[getter]
    fn reason(&self) -> Option<String> {
        match &self.inner {
            ColorCalibrationOutcome::Skipped(skip) => serde_json::to_value(skip.reason)
                .ok()
                .and_then(|value| value.as_str().map(str::to_owned)),
            ColorCalibrationOutcome::Calibrated(_) => None,
        }
    }

    /// The reason in words, or None.
    #[getter]
    fn detail(&self) -> Option<String> {
        match &self.inner {
            ColorCalibrationOutcome::Skipped(skip) => Some(skip.detail.clone()),
            ColorCalibrationOutcome::Calibrated(_) => None,
        }
    }

    /// The calibration applied, or None.
    #[getter]
    fn calibration(&self) -> Option<PyColorCalibration> {
        self.inner
            .calibration()
            .map(|calibration| PyColorCalibration {
                inner: calibration.clone(),
            })
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            ColorCalibrationOutcome::Calibrated(calibration) => {
                let [r, g, b] = calibration.gains;
                format!("ColorCalibrationOutcome(calibrated, gains=({r:.4}, {g:.4}, {b:.4}))")
            }
            ColorCalibrationOutcome::Skipped(skip) => {
                format!("ColorCalibrationOutcome(skipped, {:?})", skip.detail)
            }
        }
    }
}

/// A colour-calibrated, stretched image, from :func:`calibrate_and_stretch`.
#[pyclass(frozen, name = "CalibratedStretch", module = "seiza")]
pub(crate) struct PyCalibratedStretch {
    image: Py<PyArrayDyn<f32>>,
    calibration: Py<PyColorCalibrationOutcome>,
    stretch_plans: Py<PyAny>,
    linked_stages: Vec<usize>,
}

#[pymethods]
impl PyCalibratedStretch {
    /// The display-referred `(height, width, 3)` result.
    #[getter]
    fn image(&self, py: Python<'_>) -> Py<PyArrayDyn<f32>> {
        self.image.clone_ref(py)
    }

    /// The calibration applied before the stretch, or why there was none.
    #[getter]
    fn calibration(&self, py: Python<'_>) -> Py<PyColorCalibrationOutcome> {
        self.calibration.clone_ref(py)
    }

    /// Each stretch stage's resolved plan, as dicts.
    #[getter]
    fn stretch_plans(&self, py: Python<'_>) -> Py<PyAny> {
        self.stretch_plans.clone_ref(py)
    }

    /// The stages, counted from 0, that asked to stretch each channel on
    /// its own and were linked because calibration ran.
    #[getter]
    fn linked_stages(&self) -> Vec<usize> {
        self.linked_stages.clone()
    }
}

/// Where the Gaia colours come from: the rows given, or else the offline
/// catalog at `catalog` (the file or the directory that holds it; None
/// looks wherever Seiza's catalogs are installed).
struct GaiaInput {
    sources: Option<Vec<GaiaColorSource>>,
    catalog: Option<std::path::PathBuf>,
    epoch: Option<f64>,
}

impl GaiaInput {
    fn colors(&self) -> GaiaColors<'_> {
        match &self.sources {
            Some(sources) => GaiaColors::Sources {
                sources,
                epoch: self.epoch,
            },
            None => GaiaColors::CatalogPath(self.catalog.as_deref()),
        }
    }
}

/// A curve by name or as `[nanometres, value]` points.
#[derive(serde::Deserialize)]
#[serde(untagged)]
enum CurveSpec {
    Named(String),
    Points(Vec<[f32; 2]>),
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PassbandSpec {
    filter: CurveSpec,
    sensor: CurveSpec,
    #[serde(default)]
    line_nm: Option<f64>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SpectralSpec {
    passbands: [PassbandSpec; 3],
    #[serde(default)]
    white: seiza_compose::spectral::SpectralWhite,
    #[serde(default)]
    stars: seiza_compose::spectral::StarSpectra,
    #[serde(default)]
    space: Option<seiza_compose::space::WorkingSpace>,
    #[serde(default)]
    xp_spectra: Vec<XpSpectrumSpec>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct XpSpectrumSpec {
    source_id: i64,
    #[serde(default)]
    ra: Option<f64>,
    #[serde(default)]
    dec: Option<f64>,
    wavelengths: Vec<f32>,
    flux: Vec<f32>,
}

/// XP spectra by Gaia `source_id`, and by position.
type StarSpectra = std::sync::Arc<seiza_compose::GaiaSpectra>;

/// The `spectral=` dict as Seiza's model, with its XP spectra by Gaia
/// `source_id`.
fn spectral_model(
    value: Option<Bound<'_, PyAny>>,
) -> PyResult<(Option<seiza_compose::spectral::SpectralModel>, StarSpectra)> {
    use seiza_compose::spectral::{Curve, Passband, SampledSpectrum, SpectralModel};
    let Some(value) = value.filter(|value| !value.is_none()) else {
        return Ok((None, StarSpectra::default()));
    };
    let spec: SpectralSpec = crate::convert::from_python(&value, "spectral")?;
    let curve = |spec: &CurveSpec| -> PyResult<Curve> {
        match spec {
            CurveSpec::Named(name) => Curve::named(name)
                .ok_or_else(|| PyValueError::new_err(format!("no curve is named {name:?}"))),
            CurveSpec::Points(points) => {
                Curve::new(points.iter().map(|[nm, value]| (*nm, *value)).collect())
                    .map_err(|error| PyValueError::new_err(error.to_string()))
            }
        }
    };
    let band = |spec: &PassbandSpec| -> PyResult<Passband> {
        Ok(Passband {
            filter: curve(&spec.filter)?,
            sensor: curve(&spec.sensor)?,
            line_nm: spec.line_nm,
        })
    };
    let spectra = spec
        .xp_spectra
        .iter()
        .map(|spectrum| {
            SampledSpectrum::new(&spectrum.wavelengths, &spectrum.flux)
                .map(|sampled| (spectrum.source_id, spectrum.ra.zip(spectrum.dec), sampled))
                .map_err(|error| {
                    PyValueError::new_err(format!("source {}: {error}", spectrum.source_id))
                })
        })
        .collect::<PyResult<seiza_compose::GaiaSpectra>>()?;
    Ok((
        Some(SpectralModel {
            passbands: [
                band(&spec.passbands[0])?,
                band(&spec.passbands[1])?,
                band(&spec.passbands[2])?,
            ],
            white: spec.white,
            stars: spec.stars,
            space: spec.space,
        }),
        std::sync::Arc::new(spectra),
    ))
}

/// The effective temperature in kelvins of a main sequence star of Gaia
/// colour `bp_rp`: the black body a spectral colour calibration takes a
/// star without an XP spectrum to be when ``spectral["stars"]`` is
/// ``"dwarf_sequence"``. Held at 10 700 K and 3 060 K beyond the sequence.
/// The default, ``"gaia_black_body"``, uses
/// :func:`gaia_black_body_temperature`.
#[pyfunction]
fn spectral_star_temperature(bp_rp: f64) -> f64 {
    seiza_compose::spectral::star_temperature(bp_rp)
}

/// Integrate a Gaia DR4 XP spectrum to CIE XYZ with an upper bound on the standard error.
#[pyfunction]
fn gaia_dr4_xp_color<'py>(
    py: Python<'py>,
    flux: Vec<Option<f32>>,
    flux_error: Vec<Option<f32>>,
) -> PyResult<Bound<'py, PyDict>> {
    let spectrum = seiza::catalog::gaia_dr4::GaiaDr4Spectrum { flux, flux_error };
    let color = seiza_compose::spectral::gaia_dr4_xp_color(&spectrum)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let value = PyDict::new(py);
    value.set_item("xyz", color.xyz)?;
    value.set_item("xyz_error_upper_bound", color.xyz_error_upper_bound)?;
    Ok(value)
}

/// Fit photometric colour calibration for a linear `(height, width, 3)`
/// image against Gaia DR3 star colours.
///
/// `wcs` is the image's astrometric solution, and `gaia` a list of dicts as
/// :func:`gaia_photometry_cone` or :func:`gaia_photometry_catalog_cone`
/// returns; a `bp_rp` value is used in place of `bp` and `rp`. `epoch` is the observation's Julian
/// year, for proper motion. The fit renders a star of Gaia BP - RP
/// `white_bp_rp` (the Sun's by default) neutral; use the result's
/// :meth:`ColorCalibration.apply` to calibrate the image.
///
/// The fits use stars whose BP - RP lies in `fit_bp_rp_range`, reject stars
/// more than `rejection_sigma` robust sigmas off the line, and fail with
/// fewer than `minimum_stars` left. `calibrator_max_g` is the faintest G
/// magnitude a calibrator may have; by default, two magnitudes brighter than
/// the faintest source given.
///
/// `spectral` makes the calibration spectrophotometric: a dict with
/// `passbands`, one dict per channel in the image's order with `filter` and
/// `sensor` (a curve name from :data:`SPECTRAL_CURVE_NAMES`, or a list of
/// `[nanometres, value]` points) and an optional `line_nm`, and `white`,
/// ``"star"`` (the default: a star of `white_bp_rp`) or
/// ``"equal_line_flux"`` (lines of equal flux at each `line_nm`, for
/// narrowband channels). Each star's colours are then predicted through the
/// curves, and the fits find only each channel's scale.
#[pyfunction]
#[pyo3(signature = (
    image,
    wcs,
    gaia,
    *,
    epoch=None,
    white_bp_rp=SOLAR_BP_RP,
    fit_bp_rp_range=(0.0, 1.8),
    aperture_radius=None,
    rejection_sigma=3.0,
    minimum_stars=20,
    neutralize_background=true,
    calibrator_max_g=None,
    spectral=None
))]
#[allow(clippy::too_many_arguments)]
fn calibrate_color(
    py: Python<'_>,
    image: PyReadonlyArrayDyn<'_, f32>,
    wcs: PyRef<'_, PyWcs>,
    gaia: Vec<Bound<'_, PyDict>>,
    epoch: Option<f64>,
    white_bp_rp: f32,
    fit_bp_rp_range: (f32, f32),
    aperture_radius: Option<f64>,
    rejection_sigma: f64,
    minimum_stars: usize,
    neutralize_background: bool,
    calibrator_max_g: Option<f32>,
    spectral: Option<Bound<'_, PyAny>>,
) -> PyResult<PyColorCalibration> {
    let image = linear_image(image)?;
    let mut sources = gaia_sources(&gaia)?;
    let wcs = wcs.wcs.clone();
    let (model, star_spectra) = spectral_model(spectral)?;
    let options = ColorCalibrationOptions {
        observation_epoch: epoch,
        white_bp_rp,
        fit_bp_rp_range,
        aperture_radius,
        rejection_sigma,
        minimum_stars,
        neutralize_background,
        calibrator_max_g,
        spectral: model,
        star_spectra,
    };
    let inner = py
        .detach(|| {
            seiza_compose::identify_sources(&mut sources, &options.star_spectra);
            let stars = place_gaia_sources(&wcs, image.width, image.height, epoch, &sources);
            rust_calibrate_color(&image, &stars, &options)
        })
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(PyColorCalibration { inner })
}

/// Colour calibrate a linear `(height, width, 3)` image against Gaia
/// star colours and return the calibrated copy with the outcome.
///
/// `wcs` is the image's own solution (for an image made from a solved
/// frame, see :meth:`Wcs.transformed`); None means there is none. `gaia` is
/// a list of rows as :func:`gaia_photometry_cone` returns, with `epoch` the
/// observation's Julian year for proper motion; without it the colours come
/// from the offline catalog at `catalog`, or wherever Seiza's catalogs are
/// installed. The fit's options are :func:`calibrate_color`'s.
///
/// When calibration cannot run, the copy is the image unchanged and the
/// outcome says why; this raises only for a malformed argument.
#[pyfunction]
#[pyo3(signature = (
    image,
    wcs=None,
    *,
    gaia=None,
    catalog=None,
    epoch=None,
    white_bp_rp=SOLAR_BP_RP,
    fit_bp_rp_range=(0.0, 1.8),
    aperture_radius=None,
    rejection_sigma=3.0,
    minimum_stars=20,
    neutralize_background=true,
    calibrator_max_g=None,
    spectral=None
))]
#[allow(clippy::too_many_arguments)]
fn calibrate_color_image<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'_, f32>,
    wcs: Option<PyRef<'_, PyWcs>>,
    gaia: Option<Vec<Bound<'_, PyDict>>>,
    catalog: Option<std::path::PathBuf>,
    epoch: Option<f64>,
    white_bp_rp: f32,
    fit_bp_rp_range: (f32, f32),
    aperture_radius: Option<f64>,
    rejection_sigma: f64,
    minimum_stars: usize,
    neutralize_background: bool,
    calibrator_max_g: Option<f32>,
    spectral: Option<Bound<'_, PyAny>>,
) -> PyResult<(Bound<'py, PyArrayDyn<f32>>, PyColorCalibrationOutcome)> {
    let mut image = linear_image(image)?;
    let input = GaiaInput {
        sources: gaia.as_deref().map(gaia_sources).transpose()?,
        catalog,
        epoch,
    };
    let wcs = wcs.map(|wcs| wcs.wcs.clone());
    let (model, star_spectra) = spectral_model(spectral)?;
    let options = ColorCalibrationOptions {
        observation_epoch: epoch,
        white_bp_rp,
        fit_bp_rp_range,
        aperture_radius,
        rejection_sigma,
        minimum_stars,
        neutralize_background,
        calibrator_max_g,
        spectral: model,
        star_spectra,
    };
    let inner = py
        .detach(|| rust_calibrate_color_image(&mut image, wcs.as_ref(), input.colors(), &options));
    Ok((
        image_array(py, &image)?,
        PyColorCalibrationOutcome { inner },
    ))
}

/// Colour calibrate a linear `(height, width, 3)` image against Gaia, as
/// :func:`calibrate_color_image` does, then display-stretch it.
///
/// `stretch` is one stretch configuration or a list of them applied in
/// order, as dicts in the form the C ABI takes: for example
/// ``{"model": {"type": "auto-mtf", "target_median": 0.25, "shadows_clip":
/// -2.8}, "color_strategy": "linked", "max_analysis_samples": 200000}``. A
/// statistics-driven stretch sees the calibrated colours, so a linked one
/// keeps them. Once calibration has run, a stage with ``"color_strategy":
/// "unlinked"`` is linked instead and listed in `linked_stages`. When
/// calibration cannot run, every stage runs as given, the image is still
/// stretched, and the result's outcome says why. With `clipped`, the map
/// `LiveStacker.clipped_fraction()` gives, the pixels a stack's clipped raw
/// samples reached take the colour of the unclipped light around them
/// before the stretch, so a clipped star core keeps its star's colour. A
/// clipped pixel with no unclipped light within reach comes out neutral,
/// as `neutralize_clipped` renders it.
#[pyfunction]
#[pyo3(signature = (
    image,
    wcs=None,
    *,
    stretch,
    clipped=None,
    gaia=None,
    catalog=None,
    epoch=None,
    white_bp_rp=SOLAR_BP_RP,
    fit_bp_rp_range=(0.0, 1.8),
    aperture_radius=None,
    rejection_sigma=3.0,
    minimum_stars=20,
    neutralize_background=true,
    calibrator_max_g=None,
    spectral=None
))]
#[allow(clippy::too_many_arguments)]
fn calibrate_and_stretch(
    py: Python<'_>,
    image: PyReadonlyArrayDyn<'_, f32>,
    wcs: Option<PyRef<'_, PyWcs>>,
    stretch: Bound<'_, PyAny>,
    clipped: Option<PyReadonlyArrayDyn<'_, f32>>,
    gaia: Option<Vec<Bound<'_, PyDict>>>,
    catalog: Option<std::path::PathBuf>,
    epoch: Option<f64>,
    white_bp_rp: f32,
    fit_bp_rp_range: (f32, f32),
    aperture_radius: Option<f64>,
    rejection_sigma: f64,
    minimum_stars: usize,
    neutralize_background: bool,
    calibrator_max_g: Option<f32>,
    spectral: Option<Bound<'_, PyAny>>,
) -> PyResult<PyCalibratedStretch> {
    let image = linear_image(image)?;
    let clipped = clipped.map(linear_image).transpose()?;
    // A list of stages, or one stage on its own.
    let stack = if stretch.is_instance_of::<pyo3::types::PyList>()
        || stretch.is_instance_of::<pyo3::types::PyTuple>()
    {
        crate::convert::from_python::<StretchStack>(&stretch, "stretch")?
    } else {
        StretchStack::single(crate::convert::from_python::<StretchConfig>(
            &stretch, "stretch",
        )?)
    };
    let input = GaiaInput {
        sources: gaia.as_deref().map(gaia_sources).transpose()?,
        catalog,
        epoch,
    };
    let wcs = wcs.map(|wcs| wcs.wcs.clone());
    let (model, star_spectra) = spectral_model(spectral)?;
    let options = ColorCalibrationOptions {
        observation_epoch: epoch,
        white_bp_rp,
        fit_bp_rp_range,
        aperture_radius,
        rejection_sigma,
        minimum_stars,
        neutralize_background,
        calibrator_max_g,
        spectral: model,
        star_spectra,
    };
    let result = py
        .detach(|| {
            rust_calibrate_and_stretch(
                image,
                wcs.as_ref(),
                input.colors(),
                &options,
                &stack,
                clipped.as_ref(),
            )
        })
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    let plans = crate::convert::to_python(py, &result.stretch_plans)?;
    Ok(PyCalibratedStretch {
        image: image_array(py, &result.image)?.unbind(),
        calibration: Py::new(
            py,
            PyColorCalibrationOutcome {
                inner: result.calibration,
            },
        )?,
        stretch_plans: plans.unbind(),
        linked_stages: result.linked_stages,
    })
}

/// Render neutral the pixels of a linear `(height, width, 3)` image a
/// stack's clipped raw samples reached, and return the result: each pixel's
/// channels rise toward its brightest channel by a smooth step of its
/// clipped fraction, none at 5% and all the way from 50%, the map feathered
/// over a few pixels so a neutral core fades into its halo. Run it after
/// colour calibration. `clipped` is the `(height, width)` map
/// `LiveStacker.clipped_fraction()` gives, on the image's grid or one it is
/// a whole multiple of, such as a drizzled stack's.
#[pyfunction]
fn neutralize_clipped<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'_, f32>,
    clipped: PyReadonlyArrayDyn<'_, f32>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let mut image = linear_image(image)?;
    let clipped = linear_image(clipped)?;
    py.detach(|| seiza_compose::neutralize_clipped(&mut image, &clipped))
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    image_array(py, &image)
}

/// Render a solved, linear monochrome star layer with DR4 XP and BP−RP colors.
#[pyfunction]
#[pyo3(signature=(image,wcs,catalog,*,spectral=None,white_bp_rp=0.82,epoch=None,amount=1.0))]
#[allow(clippy::too_many_arguments)]
fn tint_dr4_stars<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, f32>,
    wcs: PyRef<'_, PyWcs>,
    catalog: std::path::PathBuf,
    spectral: Option<Bound<'_, PyAny>>,
    white_bp_rp: f64,
    epoch: Option<f64>,
    amount: f32,
) -> PyResult<(Bound<'py, PyArrayDyn<f32>>, usize, usize)> {
    let image = linear_image(image)?;
    if image.channels != 1 {
        return Err(PyValueError::new_err("star layer must be mono"));
    }
    let wcs = wcs.wcs.clone();
    let (model, _) = spectral_model(spectral)?;
    let model = model.unwrap_or_else(seiza_compose::spectral::SpectralModel::chroma_rgb_imx571);
    let (image, [xp, bp_rp]) = py
        .detach(|| {
            let catalog = GaiaDr4Catalog::open(&catalog).map_err(|err| err.to_string())?;
            let patches =
                seiza_compose::StarPatches::find_linear(&image.data, image.width, image.height);
            let (tints, counts) = seiza_compose::StarTints::from_dr4(
                &patches,
                &catalog,
                &wcs,
                &model,
                white_bp_rp,
                epoch,
            )
            .map_err(|err| err.to_string())?;
            let rgb = tints
                .color(
                    &patches,
                    &image.data,
                    amount,
                    seiza_compose::TintChange::HueAndBrightness,
                )
                .map_err(|err| err.to_string())?;
            Ok::<_, String>((rgb, counts))
        })
        .map_err(PyValueError::new_err)?;
    Ok((crate::arrays::into_image_array(py, image)?, xp, bp_rp))
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(tint_dr4_stars, module)?)?;
    module.add_class::<PyColorCalibration>()?;
    module.add_function(wrap_pyfunction!(gaia_photometry_cone, module)?)?;
    module.add_function(wrap_pyfunction!(gaia_dr4_catalog_cone, module)?)?;
    module.add_function(wrap_pyfunction!(gaia_dr4_xp_live, module)?)?;
    module.add_function(wrap_pyfunction!(gaia_photometry_catalog_cone, module)?)?;
    module.add_function(wrap_pyfunction!(gaia_spectra_catalog, module)?)?;
    module.add_function(wrap_pyfunction!(gaia_black_body_temperature, module)?)?;
    module.add_function(wrap_pyfunction!(calibrate_color, module)?)?;
    module.add_class::<PyColorCalibrationOutcome>()?;
    module.add_class::<PyCalibratedStretch>()?;
    module.add_function(wrap_pyfunction!(calibrate_color_image, module)?)?;
    module.add_function(wrap_pyfunction!(calibrate_and_stretch, module)?)?;
    module.add_function(wrap_pyfunction!(neutralize_clipped, module)?)?;
    module.add_function(wrap_pyfunction!(spectral_star_temperature, module)?)?;
    module.add_function(wrap_pyfunction!(gaia_dr4_xp_color, module)?)?;
    module.add("SOLAR_BP_RP", SOLAR_BP_RP)?;
    module.add(
        "SPECTRAL_CURVE_NAMES",
        seiza_compose::spectral::CURVE_NAMES.to_vec(),
    )?;
    Ok(())
}
