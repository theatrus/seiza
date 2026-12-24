//! Multi-resolution fusion (`seiza_stacking::fuse`): masters of one target
//! from different telescopes made into one image: their mean, each weighted
//! by its point-source signal to noise.
//!
//! A host puts each master on the common grid with
//! [`seiza_fusion_input_prepare`] (or hands over one already there with
//! [`seiza_fusion_input_new`]), then fuses the inputs with [`seiza_fuse`],
//! which writes the image and returns a report.

use super::parallax::WcsRequest;
use super::{
    clear_error, ffi_result, linear_image_from_ffi, optional_mask, owned_json,
    required_f32_slice_mut, required_str,
};
use seiza_stacking::{
    FusionInput, FusionInputReport, FusionOptions, FusionPrepareOptions, FusionPsf, FusionReport,
    FusionWarning, FusionWarningKind, Interpolation, LinearImage, NoiseSpectrum,
};
use serde::{Deserialize, Serialize};
use std::ffi::{CStr, c_char};
use std::ptr;

/// An opaque fusion input: a master on the common grid with its noise
/// spectrum, clipped cores, native scale and PSF. Release it with
/// [`seiza_fusion_input_free`]. [`seiza_fuse`] only reads it, so one input
/// may serve several fusions.
pub struct SeizaFusionInput {
    pub(crate) input: FusionInput,
}

/// A PSF stamp as JSON: `size × size` samples per channel, interleaved,
/// centred on the middle pixel, `size` odd.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PsfStampJson {
    size: usize,
    samples: Vec<f32>,
}

/// How deep a master is from place to place as JSON: `width × height`
/// values, row by row, spread over the whole master.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DepthMapJson {
    width: usize,
    height: usize,
    values: Vec<f32>,
}

impl DepthMapJson {
    fn image(self) -> Result<LinearImage, String> {
        LinearImage::new(self.width, self.height, 1, self.values)
            .map_err(|error| format!("depth map: {error}"))
    }
}

/// Optional camelCase settings of [`seiza_fusion_input_prepare`]: the
/// core's `FusionPrepareOptions`, and the input's PSF if the host knows it.
#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
struct FusionPrepareOptionsJson {
    /// `"lanczos3"` (the default) or `"bilinear"`.
    interpolation: Option<Interpolation>,
    /// Saturation level in the master's units; absent to find a clipped
    /// plateau.
    saturation: Option<f32>,
    seed: Option<u64>,
    /// How deep the master is from place to place; absent when it is
    /// equally deep everywhere.
    depth: Option<DepthMapJson>,
    /// A Gaussian PSF of this FWHM on the grid, pixels.
    psf_fwhm: Option<f64>,
    psf_stamp: Option<PsfStampJson>,
}

/// Settings of [`seiza_fusion_input_new`].
#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
struct FusionInputOptionsJson {
    /// The master's pixel size in grid pixels; 1 when absent.
    native_scale: Option<f64>,
    /// White noise of this sigma per channel, when no noise image is given.
    noise_sigma: Option<Vec<f64>>,
    /// How deep the master is from place to place; absent when it is
    /// equally deep everywhere.
    depth: Option<DepthMapJson>,
    psf_fwhm: Option<f64>,
    psf_stamp: Option<PsfStampJson>,
}

/// Optional camelCase settings of [`seiza_fuse`]: the core's
/// `FusionOptions`.
#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
struct FusionOptionsJson {
    align: Option<bool>,
    match_levels: Option<bool>,
    reference: Option<usize>,
    edge_taper: Option<f64>,
}

impl FusionOptionsJson {
    fn options(self) -> FusionOptions {
        let defaults = FusionOptions::default();
        FusionOptions {
            align: self.align.unwrap_or(defaults.align),
            match_levels: self.match_levels.unwrap_or(defaults.match_levels),
            reference: self.reference.unwrap_or(defaults.reference),
            edge_taper: self.edge_taper.unwrap_or(defaults.edge_taper),
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct FusionInputInfoJson {
    width: usize,
    height: usize,
    channels: usize,
    native_scale: f64,
    clipped_pixels: usize,
    noise_variance: Vec<f64>,
    psf_fwhm: Option<Vec<f64>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct FusionReportJson {
    stars: usize,
    inputs: Vec<FusionInputReportJson>,
    warnings: Vec<FusionWarningJson>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct FusionInputReportJson {
    gain: Vec<f64>,
    offset: Vec<f64>,
    fwhm: Vec<f64>,
    shift_x: f64,
    shift_y: f64,
    alignment_scatter: Option<f64>,
    weight: Vec<f64>,
    share: Vec<f64>,
    clipped: f64,
    filled: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct FusionWarningJson {
    kind: FusionWarningKind,
    input: Option<usize>,
    value: f64,
    message: String,
}

impl From<&FusionReport> for FusionReportJson {
    fn from(report: &FusionReport) -> Self {
        Self {
            stars: report.stars,
            inputs: report
                .inputs
                .iter()
                .map(FusionInputReportJson::from)
                .collect(),
            warnings: report
                .warnings
                .iter()
                .map(FusionWarningJson::from)
                .collect(),
        }
    }
}

impl From<&FusionInputReport> for FusionInputReportJson {
    fn from(report: &FusionInputReport) -> Self {
        Self {
            gain: report.gain.clone(),
            offset: report.offset.clone(),
            fwhm: report.fwhm.clone(),
            shift_x: report.shift_x,
            shift_y: report.shift_y,
            alignment_scatter: report.alignment_scatter,
            weight: report.weight.clone(),
            share: report.share.clone(),
            clipped: report.clipped,
            filled: report.filled,
        }
    }
}

impl From<&FusionWarning> for FusionWarningJson {
    fn from(warning: &FusionWarning) -> Self {
        Self {
            kind: warning.kind,
            input: warning.input,
            value: warning.value,
            message: warning.to_string(),
        }
    }
}

fn optional_request<T: Default + serde::de::DeserializeOwned>(
    json: *const c_char,
    name: &str,
) -> Result<T, String> {
    if json.is_null() {
        return Ok(T::default());
    }
    let text = unsafe { CStr::from_ptr(json) }
        .to_str()
        .map_err(|_| format!("{name} are not valid UTF-8"))?;
    if text.trim().is_empty() {
        return Ok(T::default());
    }
    serde_json::from_str(text).map_err(|error| format!("invalid {name}: {error}"))
}

fn psf_of(
    fwhm: Option<f64>,
    stamp: Option<PsfStampJson>,
    channels: usize,
) -> Result<Option<FusionPsf>, String> {
    match (fwhm, stamp) {
        (Some(_), Some(_)) => Err("give psfFwhm or psfStamp, not both".into()),
        (Some(fwhm), None) => FusionPsf::gaussian(fwhm, channels)
            .map(Some)
            .map_err(|e| e.to_string()),
        (None, Some(stamp)) => FusionPsf::from_stamp(&stamp.samples, stamp.size, channels)
            .map(Some)
            .map_err(|e| e.to_string()),
        (None, None) => Ok(None),
    }
}

fn wcs(json: *const c_char, name: &str) -> Result<seiza::Wcs, String> {
    let request: WcsRequest = serde_json::from_str(&required_str(json, name)?)
        .map_err(|error| format!("invalid {name}: {error}"))?;
    request.wcs()
}

#[unsafe(no_mangle)]
/// Puts a master on the common grid for fusion, as
/// `seiza_stacking::FusionInput::prepare` does: resampled from
/// `from_wcs_json` onto an `output_width` × `output_height` grid solved by
/// `to_wcs_json` (both as [`super::seiza_reproject`] takes them), with its
/// noise spectrum measured in its own pixels and carried to the grid, and
/// its clipped cores marked.
///
/// `samples` holds `width * height * channels` interleaved floats (1 or 3
/// channels); a non-finite sample counts as missing. `options_json`, when
/// non-null, is `{"interpolation": "lanczos3" | "bilinear", "saturation":
/// number, "seed": integer, "depth": {"width": integer, "height": integer,
/// "values": [...]}, "psfFwhm": number, "psfStamp": {"size": odd,
/// "samples": [...]}}`, every field optional: `saturation` is the master's
/// clipping level in its own units (absent: the largest sample when nine or
/// more lie within 2% of it, else none clipped), and a PSF (FWHM on the
/// grid for a Gaussian, or a stamp on the grid) replaces measuring it from
/// stars. `depth` is how deep the master is from place to place, such as
/// how many frames reached each part of a mosaic: a map of any size, spread
/// over the whole master, in which only the ratios matter.
///
/// Returns a handle to free with [`seiza_fusion_input_free`], or null with
/// `error_out` set; free that string with [`super::seiza_string_free`].
///
/// # Safety
/// `samples` must point to `length` readable floats. Both WCS arguments,
/// and a non-null `options_json`, must be valid NUL-terminated UTF-8
/// strings. When non-null, `error_out` must point to writable storage for
/// one pointer.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn seiza_fusion_input_prepare(
    samples: *const f32,
    length: usize,
    width: usize,
    height: usize,
    channels: usize,
    from_wcs_json: *const c_char,
    to_wcs_json: *const c_char,
    output_width: usize,
    output_height: usize,
    options_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut SeizaFusionInput {
    clear_error(error_out);
    ffi_result(error_out, || {
        let native =
            unsafe { linear_image_from_ffi(samples, length, width, height, channels, "master")? };
        let from = wcs(from_wcs_json, "source WCS")?;
        let to = wcs(to_wcs_json, "output WCS")?;
        let request: FusionPrepareOptionsJson =
            optional_request(options_json, "fusion prepare options")?;
        let depth = request.depth.map(DepthMapJson::image).transpose()?;
        let defaults = FusionPrepareOptions::default();
        let options = FusionPrepareOptions {
            interpolation: request.interpolation.unwrap_or(defaults.interpolation),
            saturation: request.saturation,
            seed: request.seed.unwrap_or(defaults.seed),
            depth: depth.as_ref(),
        };
        let psf = psf_of(request.psf_fwhm, request.psf_stamp, channels)?;
        let mut input =
            FusionInput::prepare(&native, &from, &to, output_width, output_height, &options)
                .map_err(|error| error.to_string())?;
        input.psf = psf;
        Ok(SeizaFusionInput { input })
    })
    .map_or(ptr::null_mut(), |input| Box::into_raw(Box::new(input)))
}

#[unsafe(no_mangle)]
/// Makes a fusion input of a master already on the common grid, as
/// `seiza_stacking::FusionInput` holds one.
///
/// `samples` holds `width * height * channels` interleaved floats (1 or 3
/// channels), non-finite where the master has no data. Its noise is either
/// `noise_samples`, an image of the same size holding its noise alone (such
/// as a noise image of the native master resampled as the master was),
/// whose spectrum is measured, or, with null `noise_samples` and zero
/// `noise_length`, white noise of `noiseSigma` (one per channel) in
/// `options_json`. `clipped` is null with zero `clipped_length`, or `width *
/// height` bytes where `1` marks a clipped sample. `options_json` is
/// `{"nativeScale": number, "noiseSigma": [...], "depth": {"width":
/// integer, "height": integer, "values": [...]}, "psfFwhm": number,
/// "psfStamp": {"size": odd, "samples": [...]}}`, every field optional but
/// one of the two noises required. With `depth`, as
/// [`seiza_fusion_input_prepare`] takes it, the noise is that at the
/// master's median depth.
///
/// Returns a handle to free with [`seiza_fusion_input_free`], or null with
/// `error_out` set.
///
/// # Safety
/// `samples` must point to `length` readable floats, a non-null
/// `noise_samples` to `noise_length`, and a non-null `clipped` to
/// `clipped_length` readable bytes, each zero or one. A non-null
/// `options_json` must be a valid NUL-terminated UTF-8 string. When
/// non-null, `error_out` must point to writable storage for one pointer.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn seiza_fusion_input_new(
    samples: *const f32,
    length: usize,
    width: usize,
    height: usize,
    channels: usize,
    noise_samples: *const f32,
    noise_length: usize,
    clipped: *const u8,
    clipped_length: usize,
    options_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut SeizaFusionInput {
    clear_error(error_out);
    ffi_result(error_out, || {
        let image =
            unsafe { linear_image_from_ffi(samples, length, width, height, channels, "master")? };
        let request: FusionInputOptionsJson =
            optional_request(options_json, "fusion input options")?;
        let noise = match (noise_samples.is_null(), request.noise_sigma) {
            (false, None) => {
                let noise: LinearImage = unsafe {
                    linear_image_from_ffi(
                        noise_samples,
                        noise_length,
                        width,
                        height,
                        channels,
                        "noise image",
                    )?
                };
                NoiseSpectrum::measure_noise(&noise)
            }
            (true, Some(sigmas)) if noise_length == 0 => NoiseSpectrum::white(&sigmas),
            _ => return Err("give a noise image or noiseSigma, one of the two".into()),
        }
        .map_err(|error| error.to_string())?;
        let mut input = FusionInput::new(image, noise);
        if let Some(mask) = unsafe { optional_mask(clipped, clipped_length, "clipped")? } {
            if mask.len() != width * height {
                return Err(format!(
                    "clipped has {} entries; expected {}",
                    mask.len(),
                    width * height
                ));
            }
            input.clipped = mask;
        }
        if let Some(depth) = request.depth {
            input = input
                .with_depth(&depth.image()?)
                .map_err(|error| error.to_string())?;
        }
        if let Some(scale) = request.native_scale {
            input.native_scale = scale;
        }
        input.psf = psf_of(request.psf_fwhm, request.psf_stamp, channels)?;
        Ok(SeizaFusionInput { input })
    })
    .map_or(ptr::null_mut(), |input| Box::into_raw(Box::new(input)))
}

#[unsafe(no_mangle)]
/// Describes a fusion input as owned JSON: `width`, `height`, `channels`,
/// `nativeScale`, `clippedPixels`, `noiseVariance` (one per channel: the
/// noise variance of one grid pixel) and `psfFwhm` (one per channel, or null
/// when the PSF is to be measured). Free it, or an `error_out` string, with
/// [`super::seiza_string_free`].
///
/// # Safety
/// `input` must be a live pointer from [`seiza_fusion_input_prepare`] or
/// [`seiza_fusion_input_new`]. When non-null, `error_out` must point to
/// writable storage for one pointer.
pub unsafe extern "C" fn seiza_fusion_input_info_json(
    input: *const SeizaFusionInput,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let input = &unsafe { input.as_ref() }
            .ok_or("fusion input is required")?
            .input;
        let channels = input.image.channels;
        owned_json(&FusionInputInfoJson {
            width: input.image.width,
            height: input.image.height,
            channels,
            native_scale: input.native_scale,
            clipped_pixels: input.clipped.iter().filter(|&&c| c).count(),
            noise_variance: (0..channels).map(|c| input.noise.variance(c)).collect(),
            psf_fwhm: input
                .psf
                .as_ref()
                .map(|psf| (0..channels).map(|c| psf.fwhm(c)).collect()),
        })
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// Releases a fusion input. Null is ignored.
///
/// # Safety
/// `input` must be null or a live pointer from
/// [`seiza_fusion_input_prepare`] or [`seiza_fusion_input_new`], not used
/// again.
pub unsafe extern "C" fn seiza_fusion_input_free(input: *mut SeizaFusionInput) {
    if !input.is_null() {
        drop(unsafe { Box::from_raw(input) });
    }
}

#[unsafe(no_mangle)]
/// Fuses `count` inputs, masters of one target on one grid, into one image,
/// as `seiza_stacking::fuse` does.
///
/// `options_json`, when non-null, is `{"align": true, "matchLevels": true,
/// "reference": 0, "edgeTaper": 32}`, every field optional: whether to take
/// out residual shifts measured on shared stars, whether to put
/// each input on the reference input's levels, which input that is, and
/// the taper inside each footprint's edge in multiples of the broadest
/// FWHM.
///
/// `image_out` receives the fused image, `width * height * channels` floats
/// of the inputs' size, NaN where no input has data. Returns the report as
/// owned JSON: `stars` (the fewest any input was measured from, where none
/// are common to all), `inputs` (each with `gain`, `offset`,
/// `fwhm`, per channel, `shiftX`, `shiftY`, `alignmentScatter`, `weight`
/// and `share` per channel, `clipped` and `filled`) and `warnings` (each with `kind`,
/// `"undersampled"`, `"misregistered"` or `"few_stars"`, `input`, `value`
/// and `message`). Returns null with
/// `error_out` set on an error; free either string with
/// [`super::seiza_string_free`].
///
/// # Safety
/// `inputs` must point to `count` live fusion input pointers. `image_out`
/// must point to `image_length` writable floats. A non-null `options_json`
/// must be a valid NUL-terminated UTF-8 string. When non-null, `error_out`
/// must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_fuse(
    inputs: *const *const SeizaFusionInput,
    count: usize,
    options_json: *const c_char,
    image_out: *mut f32,
    image_length: usize,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        if inputs.is_null() || count == 0 {
            return Err("fusion needs at least one input".into());
        }
        let handles = unsafe { std::slice::from_raw_parts(inputs, count) };
        let mut owned = Vec::with_capacity(count);
        for (i, &handle) in handles.iter().enumerate() {
            let input =
                unsafe { handle.as_ref() }.ok_or_else(|| format!("fusion input {i} is null"))?;
            owned.push(&input.input);
        }
        let request: FusionOptionsJson = optional_request(options_json, "fusion options")?;
        let fusion =
            seiza_stacking::fuse(&owned, &request.options()).map_err(|error| error.to_string())?;
        let out = unsafe { required_f32_slice_mut(image_out, image_length, "image_out")? };
        if out.len() != fusion.image.data.len() {
            return Err(format!(
                "image_out has {image_length} floats; expected {}",
                fusion.image.data.len()
            ));
        }
        out.copy_from_slice(&fusion.image.data);
        owned_json(&FusionReportJson::from(&fusion.report))
    })
    .unwrap_or(ptr::null_mut())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: usize = 160;

    /// A sky of 100 with a grid of Gaussian stars of `fwhm`, and noise.
    fn master(fwhm: f64, sigma: f64, seed: u64) -> Vec<f32> {
        let s = fwhm / 2.354_820_045;
        let noise = NoiseSpectrum::white(&[sigma])
            .unwrap()
            .realize(SIZE, SIZE, seed)
            .unwrap();
        let mut out: Vec<f32> = noise.data.iter().map(|v| v + 100.0).collect();
        for gy in 0..5 {
            for gx in 0..5 {
                let (cx, cy) = (16.3 + 32.0 * gx as f64, 15.8 + 32.0 * gy as f64);
                let flux = 2e4 * (1.0 + (gx + 5 * gy) as f64);
                for y in 0..SIZE {
                    for x in 0..SIZE {
                        let r2 = (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2);
                        out[y * SIZE + x] += (flux / (2.0 * std::f64::consts::PI * s * s)
                            * (-r2 / (2.0 * s * s)).exp())
                            as f32;
                    }
                }
            }
        }
        out
    }

    fn input(fwhm: f64, sigma: f64, seed: u64) -> *mut SeizaFusionInput {
        input_with(fwhm, sigma, seed, "").unwrap()
    }

    /// An input with `more` options, or the error it is refused with.
    fn input_with(
        fwhm: f64,
        sigma: f64,
        seed: u64,
        more: &str,
    ) -> Result<*mut SeizaFusionInput, String> {
        let samples = master(fwhm, sigma, seed);
        let options = std::ffi::CString::new(format!(
            "{{\"noiseSigma\": [{sigma}], \"psfFwhm\": {fwhm}{more}}}"
        ))
        .unwrap();
        let mut error = ptr::null_mut();
        let handle = unsafe {
            seiza_fusion_input_new(
                samples.as_ptr(),
                samples.len(),
                SIZE,
                SIZE,
                1,
                ptr::null(),
                0,
                ptr::null(),
                0,
                options.as_ptr(),
                &mut error,
            )
        };
        if handle.is_null() {
            let text = unsafe { CStr::from_ptr(error) }
                .to_str()
                .unwrap()
                .to_owned();
            unsafe { super::super::seiza_string_free(error) };
            return Err(text);
        }
        assert!(error.is_null());
        Ok(handle)
    }

    #[test]
    fn fuses_inputs_through_handles() {
        let handles = [input(3.0, 4.0, 1), input(6.0, 1.5, 2)];
        let mut error = ptr::null_mut();
        let text = unsafe { seiza_fusion_input_info_json(handles[1], &mut error) };
        let info: serde_json::Value =
            serde_json::from_str(unsafe { CStr::from_ptr(text) }.to_str().unwrap()).unwrap();
        unsafe { super::super::seiza_string_free(text) };
        assert_eq!(info["width"], SIZE);
        assert!((info["noiseVariance"][0].as_f64().unwrap() - 2.25).abs() < 1e-6);
        assert!((info["psfFwhm"][0].as_f64().unwrap() - 6.0).abs() < 0.05);

        let pointers: Vec<*const SeizaFusionInput> =
            handles.iter().map(|&h| h.cast_const()).collect();
        let mut image = vec![0.0_f32; SIZE * SIZE];
        let options = c"{\"align\": false, \"matchLevels\": false}";
        let report = unsafe {
            seiza_fuse(
                pointers.as_ptr(),
                pointers.len(),
                options.as_ptr(),
                image.as_mut_ptr(),
                image.len(),
                &mut error,
            )
        };
        assert!(error.is_null() && !report.is_null());
        let text = report;
        let report: serde_json::Value =
            serde_json::from_str(unsafe { CStr::from_ptr(text) }.to_str().unwrap()).unwrap();
        unsafe { super::super::seiza_string_free(text) };
        assert!(report.get("method").is_none());
        let weights: f64 = report["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["weight"][0].as_f64().unwrap())
            .sum();
        assert!((weights - 1.0).abs() < 1e-9, "{weights}");
        let share = |report: &serde_json::Value, i: usize| {
            report["inputs"][i]["share"][0].as_f64().unwrap()
        };
        assert!((share(&report, 0) + share(&report, 1) - 1.0).abs() < 1e-9);
        assert_eq!(report["inputs"].as_array().unwrap().len(), 2);
        let mean = image.iter().map(|&v| f64::from(v)).sum::<f64>() / image.len() as f64;
        assert!(
            image.iter().all(|v| v.is_finite()) && mean > 100.0,
            "{mean}"
        );

        // An input with a depth map counts by it: with the right half nine
        // times as deep, the second input's share is no longer its weight.
        let uneven = input_with(
            6.0,
            1.5,
            2,
            r#", "depth": {"width": 2, "height": 1, "values": [1, 9]}"#,
        )
        .unwrap();
        let pair = [handles[0].cast_const(), uneven.cast_const()];
        let text = unsafe {
            seiza_fuse(
                pair.as_ptr(),
                pair.len(),
                options.as_ptr(),
                image.as_mut_ptr(),
                image.len(),
                &mut error,
            )
        };
        assert!(error.is_null() && !text.is_null());
        let mapped: serde_json::Value =
            serde_json::from_str(unsafe { CStr::from_ptr(text) }.to_str().unwrap()).unwrap();
        unsafe { super::super::seiza_string_free(text) };
        assert!((share(&report, 1) - share(&mapped, 1)).abs() > 0.01);
        unsafe { seiza_fusion_input_free(uneven) };
        for depth in [
            r#", "depth": {"width": 2, "height": 1, "values": [1]}"#,
            r#", "depth": {"width": 2, "height": 1, "values": [1, -1]}"#,
        ] {
            assert!(
                input_with(6.0, 1.5, 2, depth)
                    .unwrap_err()
                    .contains("depth map")
            );
        }

        // A wrong-sized output buffer is refused with a message.
        let mut short = vec![0.0_f32; 10];
        let refused = unsafe {
            seiza_fuse(
                pointers.as_ptr(),
                pointers.len(),
                ptr::null(),
                short.as_mut_ptr(),
                short.len(),
                &mut error,
            )
        };
        assert!(refused.is_null() && !error.is_null());
        unsafe { super::super::seiza_string_free(error) };
        for handle in handles {
            unsafe { seiza_fusion_input_free(handle) };
        }
    }
}
