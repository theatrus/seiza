use crate::arrays::{into_image_array, linear_image};
use numpy::{PyArrayDyn, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};
use seiza_compose::{
    ChannelSamples, ColorComposition, ColorCrop, ColorNormalization, ColorOptions, CropReport,
    ForaxxOptions, LrgbLuminance, NarrowbandMatrix, NarrowbandMix, NarrowbandPalette, RgbLuminance,
    combine_lrgb as compose_lrgb, combine_narrowband as compose_narrowband,
    combine_narrowband_matrix as compose_narrowband_matrix, combine_rgb as compose_rgb,
    combine_super_lrgb as compose_super_lrgb, combine_super_rgb as compose_super_rgb,
    crop_report as report_crop, write_color_fits_f32,
};
use seiza_fits::HeaderValue;
use seiza_stacking::ReferenceRegion;
use std::path::PathBuf;

fn color_error(error: seiza_stacking::Error) -> PyErr {
    crate::EngineError::new_err(error.to_string())
}

/// A request the core refused before any work, as a `ValueError` in the
/// core's own words.
fn invalid(error: seiza_stacking::Error) -> PyErr {
    match error {
        seiza_stacking::Error::Color(message) => PyValueError::new_err(message),
        other => color_error(other),
    }
}

fn parse_crop(crop: &str) -> PyResult<ColorCrop> {
    crop.parse()
        .map_err(|_| PyValueError::new_err("crop must be 'none', 'bounds', or 'inscribed'"))
}

fn options(
    normalization: &str,
    black_percentile: f32,
    white_percentile: f32,
    normalization_samples: usize,
    crop: &str,
) -> PyResult<ColorOptions> {
    let normalization = match normalization.to_ascii_lowercase().as_str() {
        "none" => ColorNormalization::None,
        "percentile" => ColorNormalization::Percentile {
            black_percentile,
            white_percentile,
            max_samples: normalization_samples,
        },
        _ => {
            return Err(PyValueError::new_err(
                "normalization must be 'none' or 'percentile'",
            ));
        }
    };
    Ok(ColorOptions {
        normalization,
        crop: parse_crop(crop)?,
        ..ColorOptions::default()
    })
}

/// Where to write a composition, and the FITS cards of the reference
/// header whose WCS the output keeps.
struct ColorOutput {
    path: PathBuf,
    header: Vec<(String, HeaderValue)>,
}

impl ColorOutput {
    fn new(output: Option<PathBuf>, header: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Self>> {
        match (output, header) {
            (None, Some(_)) => Err(PyValueError::new_err("header only applies with output")),
            (None, None) => Ok(None),
            (Some(path), header) => Ok(Some(Self {
                path,
                header: header.map(header_cards).transpose()?.unwrap_or_default(),
            })),
        }
    }
}

/// A FITS header (an astropy `Header` or a dict) as cards. Values that are
/// not a bool, int, float or string are left out.
pub(crate) fn header_cards(header: &Bound<'_, PyAny>) -> PyResult<Vec<(String, HeaderValue)>> {
    let mut cards = Vec::new();
    for item in header.call_method0("items")?.try_iter()? {
        let (key, value): (String, Bound<'_, PyAny>) = item?.extract()?;
        let value = if let Ok(value) = value.cast::<PyBool>() {
            HeaderValue::Logical(value.is_true())
        } else if let Ok(value) = value.extract::<i64>() {
            HeaderValue::Integer(value)
        } else if let Ok(value) = value.extract::<f64>() {
            HeaderValue::Float(value)
        } else if let Ok(value) = value.extract::<String>() {
            HeaderValue::String(value)
        } else {
            continue;
        };
        cards.push((key.to_ascii_uppercase(), value));
    }
    Ok(cards)
}

/// Compose with the GIL released, write the result when asked, and return
/// its image as an array.
fn finish_composition<'py>(
    py: Python<'py>,
    output: Option<ColorOutput>,
    label: &str,
    compose: impl FnOnce() -> seiza_stacking::Result<ColorComposition> + Send,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let result = py
        .detach(move || {
            let composition = compose()?;
            if let Some(output) = &output {
                write_color_fits_f32(&output.path, &composition, &output.header, label)?;
            }
            Ok(composition)
        })
        .map_err(color_error)?;
    into_image_array(py, result.image)
}

/// Combine mono red, green, and blue stacks into one RGB image.
///
/// `luminance_mode="native"` keeps the composed channels as they are;
/// `"super"` scales the triplet to a synthetic luminance of `R + G + B`,
/// which may exceed one. With `output`, the result is also written there
/// (XISF for a `.xisf` name, FITS otherwise), keeping the WCS of `header`,
/// the red stack's FITS header.
#[pyfunction]
#[pyo3(signature = (red, green, blue, *, luminance_mode="native", normalization="percentile", black_percentile=0.001, white_percentile=0.995, normalization_samples=1_000_000, crop="none", output=None, header=None))]
#[allow(clippy::too_many_arguments)]
fn combine_rgb<'py>(
    py: Python<'py>,
    red: PyReadonlyArrayDyn<'_, f32>,
    green: PyReadonlyArrayDyn<'_, f32>,
    blue: PyReadonlyArrayDyn<'_, f32>,
    luminance_mode: &str,
    normalization: &str,
    black_percentile: f32,
    white_percentile: f32,
    normalization_samples: usize,
    crop: &str,
    output: Option<PathBuf>,
    header: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let output = ColorOutput::new(output, header)?;
    let mode = match luminance_mode.to_ascii_lowercase().as_str() {
        "native" => RgbLuminance::Native,
        "super" => RgbLuminance::Super,
        _ => {
            return Err(PyValueError::new_err(
                "luminance_mode must be 'native' or 'super'",
            ));
        }
    };
    let red = linear_image(red)?;
    let green = linear_image(green)?;
    let blue = linear_image(blue)?;
    let options = options(
        normalization,
        black_percentile,
        white_percentile,
        normalization_samples,
        crop,
    )?;
    finish_composition(py, output, mode.label(), move || match mode {
        RgbLuminance::Native => compose_rgb(&red, &green, &blue, &options),
        RgbLuminance::Super => compose_super_rgb(&red, &green, &blue, &options),
    })
}

/// Combine a luminance stack with RGB channels into an LRGB image.
///
/// `luminance_mode="replace"` swaps in a weighted L as the output luminance;
/// `"super"` targets the additive `L + R + G + B`, which may exceed one.
/// `output` and `header` (the luminance stack's) are those of `combine_rgb`.
#[pyfunction]
#[pyo3(signature = (luminance, red, green, blue, *, luminance_weight=1.0, luminance_mode="replace", normalization="percentile", black_percentile=0.001, white_percentile=0.995, normalization_samples=1_000_000, crop="none", output=None, header=None))]
#[allow(clippy::too_many_arguments)]
fn combine_lrgb<'py>(
    py: Python<'py>,
    luminance: PyReadonlyArrayDyn<'_, f32>,
    red: PyReadonlyArrayDyn<'_, f32>,
    green: PyReadonlyArrayDyn<'_, f32>,
    blue: PyReadonlyArrayDyn<'_, f32>,
    luminance_weight: f32,
    luminance_mode: &str,
    normalization: &str,
    black_percentile: f32,
    white_percentile: f32,
    normalization_samples: usize,
    crop: &str,
    output: Option<PathBuf>,
    header: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let output = ColorOutput::new(output, header)?;
    let super_luminance = match luminance_mode.to_ascii_lowercase().as_str() {
        "replace" => false,
        "super" => true,
        _ => {
            return Err(PyValueError::new_err(
                "luminance_mode must be 'replace' or 'super'",
            ));
        }
    };
    let mode = LrgbLuminance::new(super_luminance, Some(luminance_weight)).map_err(invalid)?;
    let luminance = linear_image(luminance)?;
    let red = linear_image(red)?;
    let green = linear_image(green)?;
    let blue = linear_image(blue)?;
    let options = options(
        normalization,
        black_percentile,
        white_percentile,
        normalization_samples,
        crop,
    )?;
    finish_composition(py, output, mode.label(), move || match mode {
        LrgbLuminance::Replace { luminance_weight } => {
            compose_lrgb(&luminance, &red, &green, &blue, luminance_weight, &options)
        }
        LrgbLuminance::Super => compose_super_lrgb(&luminance, &red, &green, &blue, &options),
    })
}

/// Map narrowband stacks (Ha/OIII, optionally SII) onto an RGB palette.
///
/// `output` and `header` (the H-alpha stack's) are those of `combine_rgb`.
/// `foraxx_mask_smoothing` is the standard deviation, in pixels and at most
/// 64, of a Gaussian blur applied to the Foraxx blend factors before they
/// mix the channels; 0 applies none.
#[pyfunction]
#[pyo3(signature = (ha, oiii, sii=None, *, palette="sho", normalization="percentile", black_percentile=0.001, white_percentile=0.995, normalization_samples=1_000_000, foraxx_target_median=0.2, foraxx_shadows_clip=-2.8, foraxx_mask_smoothing=0.0, crop="none", output=None, header=None))]
#[allow(clippy::too_many_arguments)]
fn combine_narrowband<'py>(
    py: Python<'py>,
    ha: PyReadonlyArrayDyn<'_, f32>,
    oiii: PyReadonlyArrayDyn<'_, f32>,
    sii: Option<PyReadonlyArrayDyn<'_, f32>>,
    palette: &str,
    normalization: &str,
    black_percentile: f32,
    white_percentile: f32,
    normalization_samples: usize,
    foraxx_target_median: f32,
    foraxx_shadows_clip: f32,
    foraxx_mask_smoothing: f32,
    crop: &str,
    output: Option<PathBuf>,
    header: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let output = ColorOutput::new(output, header)?;
    let palette = parse_palette(palette)?;
    palette.check_sii(sii.is_some()).map_err(invalid)?;
    let options = options(
        normalization,
        black_percentile,
        white_percentile,
        normalization_samples,
        crop,
    )?;
    let foraxx = ForaxxOptions {
        target_median: foraxx_target_median,
        shadows_clip: foraxx_shadows_clip,
        mask_smoothing: foraxx_mask_smoothing,
    };
    let ha = linear_image(ha)?;
    let oiii = linear_image(oiii)?;
    let sii = sii.map(linear_image).transpose()?;
    finish_composition(py, output, palette.name(), move || {
        compose_narrowband(&ha, &oiii, sii.as_ref(), palette, &options, &foraxx)
    })
}

/// Mix narrowband stacks (Ha/OIII, optionally SII) into RGB through your
/// own linear matrix.
///
/// `matrix` maps each output channel (`"red"`, `"green"`, `"blue"`) to its
/// filter weights (`"sii"`, `"ha"`, `"oiii"`); a weight left out is zero.
/// A matrix that weights SII needs `sii`. The result is linear light.
/// `output` and `header` (the H-alpha stack's) are those of `combine_rgb`.
#[pyfunction]
#[pyo3(signature = (ha, oiii, sii=None, *, matrix, normalization="percentile", black_percentile=0.001, white_percentile=0.995, normalization_samples=1_000_000, crop="none", output=None, header=None))]
#[allow(clippy::too_many_arguments)]
fn combine_narrowband_matrix<'py>(
    py: Python<'py>,
    ha: PyReadonlyArrayDyn<'_, f32>,
    oiii: PyReadonlyArrayDyn<'_, f32>,
    sii: Option<PyReadonlyArrayDyn<'_, f32>>,
    matrix: &Bound<'_, PyDict>,
    normalization: &str,
    black_percentile: f32,
    white_percentile: f32,
    normalization_samples: usize,
    crop: &str,
    output: Option<PathBuf>,
    header: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let output = ColorOutput::new(output, header)?;
    let matrix = parse_matrix(matrix)?;
    let options = options(
        normalization,
        black_percentile,
        white_percentile,
        normalization_samples,
        crop,
    )?;
    let ha = linear_image(ha)?;
    let oiii = linear_image(oiii)?;
    let sii = sii.map(linear_image).transpose()?;
    finish_composition(py, output, NarrowbandMatrix::LABEL, move || {
        compose_narrowband_matrix(&ha, &oiii, sii.as_ref(), matrix, &options)
    })
}

fn parse_matrix(matrix: &Bound<'_, PyDict>) -> PyResult<NarrowbandMatrix> {
    let mut mixes = [NarrowbandMix::default(); 3];
    for (channel, weights) in matrix.iter() {
        let channel = channel.extract::<String>()?;
        let mix = match channel.as_str() {
            "red" => &mut mixes[0],
            "green" => &mut mixes[1],
            "blue" => &mut mixes[2],
            _ => {
                return Err(PyValueError::new_err(format!(
                    "matrix channels are 'red', 'green' and 'blue', not {channel:?}"
                )));
            }
        };
        let weights = weights.cast::<PyDict>().map_err(|_| {
            PyValueError::new_err(format!(
                "matrix[{channel:?}] must be a dict of filter weights"
            ))
        })?;
        for (filter, weight) in weights.iter() {
            let filter = filter.extract::<String>()?;
            let weight = weight.extract::<f32>()?;
            match filter.as_str() {
                "sii" => mix.sii = weight,
                "ha" => mix.ha = weight,
                "oiii" => mix.oiii = weight,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "matrix filters are 'sii', 'ha' and 'oiii', not {filter:?}"
                    )));
                }
            }
        }
    }
    let [red, green, blue] = mixes;
    Ok(NarrowbandMatrix { red, green, blue })
}

/// Measure what each aligned mono channel covers, and the region a crop keeps.
///
/// `channels` maps a name to a `float32` array; every array must share one
/// grid. The returned dict carries the kept `region` as `(x, y, width,
/// height)` on that grid, the fraction of it retained, the
/// `off_center_limit_pixels` past which a channel counts as off centre, and
/// one entry per channel including whether the channel sits that far from
/// the others, which looks like a pointing error.
#[pyfunction]
#[pyo3(signature = (channels, *, crop="inscribed"))]
fn crop_report<'py>(
    py: Python<'py>,
    channels: &Bound<'_, PyDict>,
    crop: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let crop = parse_crop(crop)?;
    let mut names = Vec::with_capacity(channels.len());
    let mut images = Vec::with_capacity(channels.len());
    for (name, array) in channels.iter() {
        names.push(name.extract::<String>()?);
        images.push(linear_image(
            array.extract::<PyReadonlyArrayDyn<'_, f32>>()?,
        )?);
    }
    let named = names
        .iter()
        .zip(&images)
        .map(|(name, image)| ChannelSamples::new(name, image))
        .collect::<Vec<_>>();
    let report = py
        .detach(|| report_crop(&named, crop))
        .map_err(color_error)?;
    report_dict(py, &report)
}

fn report_dict<'py>(py: Python<'py>, report: &CropReport) -> PyResult<Bound<'py, PyDict>> {
    let channels = PyList::empty(py);
    for channel in &report.channels {
        let entry = PyDict::new(py);
        entry.set_item("name", &channel.name)?;
        entry.set_item("region", region_tuple(channel.region))?;
        entry.set_item("covered_pixels", channel.covered_pixels)?;
        entry.set_item(
            "center_offset",
            (channel.center_offset_x, channel.center_offset_y),
        )?;
        entry.set_item("center_offset_pixels", channel.center_offset_pixels())?;
        entry.set_item("off_center", channel.off_center)?;
        channels.append(entry)?;
    }
    let dict = PyDict::new(py);
    dict.set_item("grid", (report.grid_width, report.grid_height))?;
    dict.set_item("region", region_tuple(report.region))?;
    dict.set_item("retained_fraction", report.retained_fraction())?;
    dict.set_item(
        "off_center_limit_pixels",
        CropReport::off_center_limit_pixels(report.grid_width, report.grid_height),
    )?;
    dict.set_item("channels", channels)?;
    Ok(dict)
}

fn region_tuple(region: ReferenceRegion) -> (usize, usize, usize, usize) {
    (region.x, region.y, region.width, region.height)
}

fn parse_palette(value: &str) -> PyResult<NarrowbandPalette> {
    value.parse().map_err(|_| {
        PyValueError::new_err(
            "palette must be SHO, SOH, HSO, HOS, OSH, OHS, HOO, Foraxx-SHO, or Foraxx-HOO",
        )
    })
}

/// Balance display planes ordered H-alpha/OIII[/SII], returning a copy and report.
#[pyfunction]
#[pyo3(signature = (image, *, shadow_protection=1.0, oiii_boost=1.0, sii_boost=1.0, max_samples=1_000_000, has_sii=true, star_mask_radius=None))]
#[allow(clippy::too_many_arguments)]
fn balance_narrowband<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'_, f32>,
    shadow_protection: f64,
    oiii_boost: f64,
    sii_boost: f64,
    max_samples: usize,
    has_sii: bool,
    star_mask_radius: Option<f64>,
) -> PyResult<(Bound<'py, PyArrayDyn<f32>>, Bound<'py, PyDict>)> {
    let mut image = linear_image(image)?;
    let options = seiza_compose::NarrowbandBalanceOptions {
        shadow_protection,
        oiii_boost,
        sii_boost,
        max_samples,
        has_sii,
        star_mask_radius,
    };
    let report = py
        .detach(|| seiza_compose::balance_narrowband(&mut image, &options))
        .map_err(invalid)?;
    let report = crate::convert::to_python(py, &report)?.cast_into::<PyDict>()?;
    Ok((into_image_array(py, image)?, report))
}

/// Recombine RGB stars onto a starless display nebula without mutating inputs.
#[pyfunction]
fn screen_rgb_stars<'py>(
    py: Python<'py>,
    nebula: PyReadonlyArrayDyn<'_, f32>,
    original: PyReadonlyArrayDyn<'_, f32>,
    starless: PyReadonlyArrayDyn<'_, f32>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let mut nebula = linear_image(nebula)?;
    let original = linear_image(original)?;
    let starless = linear_image(starless)?;
    py.detach(|| seiza_compose::screen_rgb_stars(&mut nebula, &original, &starless))
        .map_err(invalid)?;
    into_image_array(py, nebula)
}

/// Recombine RGB stars onto a starless display nebula without mutating inputs.
#[pyfunction]
fn screen_rgb_stars_reduced<'py>(
    py: Python<'py>,
    nebula: PyReadonlyArrayDyn<'_, f32>,
    original: PyReadonlyArrayDyn<'_, f32>,
    starless: PyReadonlyArrayDyn<'_, f32>,
    reduction: f64,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let mut nebula = linear_image(nebula)?;
    let original = linear_image(original)?;
    let starless = linear_image(starless)?;
    py.detach(|| {
        seiza_compose::screen_rgb_stars_reduced(&mut nebula, &original, &starless, reduction)
    })
    .map_err(invalid)?;
    into_image_array(py, nebula)
}

/// Extract and independently stretch stars from aligned linear RGB; inputs unchanged.
#[pyfunction]
#[pyo3(signature = (original, starless, amount=5.0))]
fn stretch_rgb_stars<'py>(
    py: Python<'py>,
    original: PyReadonlyArrayDyn<'_, f32>,
    starless: PyReadonlyArrayDyn<'_, f32>,
    amount: f64,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let original = linear_image(original)?;
    let starless = linear_image(starless)?;
    let image = py
        .detach(|| seiza_compose::stretch_rgb_stars(&original, &starless, amount))
        .map_err(invalid)?;
    into_image_array(py, image)
}

/// A comet over its star field, from linear images on one grid: a stack made
/// on the comet, its starless image, and the stars alone of a stack made on
/// the stars. ``nucleus`` is the comet in the comet stack and ``path`` the
/// points its nucleus drew across the star stack. Radii default to 4% and 3%
/// of the picture's longer side.
#[pyfunction]
#[pyo3(signature = (comet, comet_starless, star_layer, *, nucleus, path=Vec::new(), head_radius=None, path_radius=None))]
#[allow(clippy::too_many_arguments)]
fn compose_comet<'py>(
    py: Python<'py>,
    comet: PyReadonlyArrayDyn<'_, f32>,
    comet_starless: PyReadonlyArrayDyn<'_, f32>,
    star_layer: PyReadonlyArrayDyn<'_, f32>,
    nucleus: (f64, f64),
    path: Vec<(f64, f64)>,
    head_radius: Option<f64>,
    path_radius: Option<f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let comet = linear_image(comet)?;
    let comet_starless = linear_image(comet_starless)?;
    let star_layer = linear_image(star_layer)?;
    let mut layers = seiza_compose::CometLayers::new(nucleus, path, comet.width, comet.height);
    if let Some(radius) = head_radius {
        layers.head_radius = radius;
    }
    if let Some(radius) = path_radius {
        layers.path_radius = radius;
    }
    let picture = py
        .detach(|| seiza_compose::compose_comet(&comet, &comet_starless, &star_layer, &layers))
        .map_err(invalid)?;
    into_image_array(py, picture)
}

/// Screen a prepared display RGB stars-only layer; inputs unchanged.
#[pyfunction]
#[pyo3(signature = (nebula, stars, reduction=0.0))]
fn screen_rgb_star_layer<'py>(
    py: Python<'py>,
    nebula: PyReadonlyArrayDyn<'_, f32>,
    stars: PyReadonlyArrayDyn<'_, f32>,
    reduction: f64,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let mut nebula = linear_image(nebula)?;
    let stars = linear_image(stars)?;
    py.detach(|| seiza_compose::screen_rgb_star_layer(&mut nebula, &stars, reduction))
        .map_err(invalid)?;
    into_image_array(py, nebula)
}

/// Three mono arrays: red, green and blue.
type RgbPlanes<'py> = (
    Bound<'py, PyArrayDyn<f32>>,
    Bound<'py, PyArrayDyn<f32>>,
    Bound<'py, PyArrayDyn<f32>>,
);

/// The red, green and blue planes of a linear one-shot-color stack, each as
/// a mono array; the input is unchanged.
#[pyfunction]
fn split_rgb<'py>(py: Python<'py>, image: PyReadonlyArrayDyn<'_, f32>) -> PyResult<RgbPlanes<'py>> {
    let image = linear_image(image)?;
    let [red, green, blue] = py
        .detach(|| seiza_compose::split_rgb(&image))
        .map_err(invalid)?;
    Ok((
        into_image_array(py, red)?,
        into_image_array(py, green)?,
        into_image_array(py, blue)?,
    ))
}

/// Separate the emission lines a dual-band filter passes from a linear
/// one-shot-color stack: one mono array per response, and the report.
#[pyfunction]
#[pyo3(signature = (image, responses, *, noise=None, sky=None))]
fn unmix_lines<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'_, f32>,
    responses: &Bound<'py, PyAny>,
    noise: Option<[f64; 3]>,
    sky: Option<[f64; 3]>,
) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyDict>)> {
    let image = linear_image(image)?;
    let responses: Vec<seiza_compose::LineResponse> =
        crate::convert::from_python(responses, "line responses")?;
    let options = seiza_compose::LineUnmixOptions { noise, sky };
    let unmix = py
        .detach(|| seiza_compose::unmix_lines(&image, &responses, &options))
        .map_err(invalid)?;
    let report = crate::convert::to_python(py, &unmix.report)?.cast_into::<PyDict>()?;
    let lines = PyList::empty(py);
    for line in unmix.lines {
        lines.append(into_image_array(py, line)?)?;
    }
    Ok((lines, report))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(stretch_rgb_stars, module)?)?;
    module.add_function(wrap_pyfunction!(split_rgb, module)?)?;
    module.add_function(wrap_pyfunction!(unmix_lines, module)?)?;
    module.add_function(wrap_pyfunction!(screen_rgb_star_layer, module)?)?;
    module.add_function(wrap_pyfunction!(compose_comet, module)?)?;
    module.add_function(wrap_pyfunction!(balance_narrowband, module)?)?;
    module.add_function(wrap_pyfunction!(screen_rgb_stars, module)?)?;
    module.add_function(wrap_pyfunction!(screen_rgb_stars_reduced, module)?)?;
    module.add_function(wrap_pyfunction!(combine_rgb, module)?)?;
    module.add_function(wrap_pyfunction!(combine_lrgb, module)?)?;
    module.add_function(wrap_pyfunction!(combine_narrowband, module)?)?;
    module.add_function(wrap_pyfunction!(combine_narrowband_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(crop_report, module)?)?;
    Ok(())
}
