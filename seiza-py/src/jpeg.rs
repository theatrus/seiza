//! JPEG files of finished pictures: an SDR JPEG, and a JPEG with a gain map
//! for an HDR picture, as `seiza_image_io::jpeg` writes them.
use crate::arrays::linear_image;
use numpy::PyReadonlyArrayDyn;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use seiza_image_io::{GainMapJpegOptions, JpegOptions};
use std::path::PathBuf;

/// The `(height, width, 3)` picture an array holds.
fn picture(array: PyReadonlyArrayDyn<'_, f32>) -> PyResult<seiza_stacking::LinearImage> {
    let image = linear_image(array)?;
    if image.channels != 3 {
        return Err(PyValueError::new_err(
            "the picture must be a (height, width, 3) array of red, green and blue",
        ));
    }
    Ok(image)
}

/// Write a `(height, width, 3)` picture of red, green and blue on their
/// display curve, from 0 to 1, as an 8-bit JPEG at `path`. `quality` is
/// from 1 (smallest file) to 100. `profile`, the bytes of an ICC profile of
/// the samples' space, is embedded; with none, a reader takes the file to
/// be sRGB. A sample outside 0 to 1 is held to it. The file is written
/// atomically.
#[pyfunction]
#[pyo3(signature = (path, image, quality=95, profile=None))]
fn save_jpeg(
    py: Python<'_>,
    path: PathBuf,
    image: PyReadonlyArrayDyn<'_, f32>,
    quality: u8,
    profile: Option<Vec<u8>>,
) -> PyResult<()> {
    let image = picture(image)?;
    py.detach(|| {
        seiza_image_io::save_jpeg(
            &path,
            image.width,
            image.height,
            &image.data,
            &JpegOptions {
                quality,
                profile: profile.as_deref(),
            },
        )
    })
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Write an HDR picture as a JPEG with a gain map at `path`: a
/// `(height, width, 3)` array of linear red, green and blue, where 1 is
/// SDR white. The file holds an SDR rendition, which every reader shows,
/// and a gray gain map, with which an HDR reader shows the picture's
/// highlights above SDR white. `quality` and `map_quality`, each from 1 to
/// 100, encode the rendition and the map. `profile` is the ICC profile of
/// the samples' primaries on the sRGB curve; with none the file is sRGB.
/// Returns the headroom, in stops above SDR white, a display needs to show
/// the picture in full. The file is written atomically.
#[pyfunction]
#[pyo3(signature = (path, image, quality=95, map_quality=90, profile=None))]
fn save_gain_map_jpeg(
    py: Python<'_>,
    path: PathBuf,
    image: PyReadonlyArrayDyn<'_, f32>,
    quality: u8,
    map_quality: u8,
    profile: Option<Vec<u8>>,
) -> PyResult<f32> {
    let image = picture(image)?;
    py.detach(|| {
        seiza_image_io::save_gain_map_jpeg(
            &path,
            image.width,
            image.height,
            &image.data,
            &GainMapJpegOptions {
                base: JpegOptions {
                    quality,
                    profile: profile.as_deref(),
                },
                map_quality,
            },
        )
    })
    .map(|written| written.headroom_stops)
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// The sRGB curve's signal for linear light. Light outside 0 to 1 is held
/// to it.
#[pyfunction]
fn srgb_encode(linear: f32) -> f32 {
    seiza_image_io::jpeg::srgb_encode(linear)
}

/// The linear light of an sRGB signal. A signal outside 0 to 1 is held to
/// it.
#[pyfunction]
fn srgb_decode(signal: f32) -> f32 {
    seiza_image_io::jpeg::srgb_decode(signal)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(save_jpeg, module)?)?;
    module.add_function(wrap_pyfunction!(save_gain_map_jpeg, module)?)?;
    module.add_function(wrap_pyfunction!(srgb_encode, module)?)?;
    module.add_function(wrap_pyfunction!(srgb_decode, module)?)?;
    Ok(())
}
