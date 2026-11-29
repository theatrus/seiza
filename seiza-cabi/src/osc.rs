//! Buffer and JSON translations for the channel stacks of a one-shot-color
//! stack.
use super::*;
use seiza_compose::{LineResponse, LineUnmixOptions};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LineUnmixRequest {
    responses: Vec<LineResponse>,
    #[serde(default)]
    noise: Option<[f64; 3]>,
    #[serde(default)]
    sky: Option<[f64; 3]>,
}

fn stack(rgb: *const f32, width: usize, height: usize) -> Result<LinearImage, String> {
    let length = display_length(width, height, 3)?;
    LinearImage::new(
        width,
        height,
        3,
        unsafe { required_f32_slice(rgb, length, "one-shot-color stack")? }.to_vec(),
    )
    .map_err(color_request_error)
}

/// Split a linear one-shot-color stack, interleaved RGB, into its red, green
/// and blue planes as three mono images. An uncovered sample stays uncovered
/// in its own plane. Errors leave the outputs unchanged.
///
/// # Safety
/// rgb addresses width*height*3 readable floats; red, green and blue each
/// address width*height writable floats. error_out, if non-null, is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_color_split_rgb(
    rgb: *const f32,
    width: usize,
    height: usize,
    red: *mut f32,
    green: *mut f32,
    blue: *mut f32,
    error_out: *mut *mut c_char,
) -> bool {
    clear_error(error_out);
    ffi_result(error_out, || {
        let planes =
            seiza_compose::split_rgb(&stack(rgb, width, height)?).map_err(color_request_error)?;
        let length = width * height;
        // Every output is checked before any is written.
        let outputs = [
            unsafe { required_f32_slice_mut(red, length, "red output")? },
            unsafe { required_f32_slice_mut(green, length, "green output")? },
            unsafe { required_f32_slice_mut(blue, length, "blue output")? },
        ];
        for (output, plane) in outputs.into_iter().zip(&planes) {
            output.copy_from_slice(&plane.data);
        }
        Ok(())
    })
    .is_some()
}

/// Separate the emission lines a dual-band filter passes from a linear
/// one-shot-color stack, interleaved RGB. Request JSON contains `responses`,
/// one to three objects with `red`, `green` and `blue` shares, and optionally
/// `noise` and `sky`, each three numbers for the red, green and blue planes;
/// without them each is measured from the stack. `lines` receives one mono
/// image per response, plane after plane in the order of `responses`. Returns
/// a JSON report with weights, noise, sky, lineSky and lineNoise; free it with
/// seiza_string_free. Errors return null and leave `lines` unchanged.
///
/// # Safety
/// rgb addresses width*height*3 readable floats; lines addresses
/// width*height*response-count writable floats. request_json is
/// NUL-terminated UTF-8 and error_out, if non-null, is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_color_unmix_lines_json(
    rgb: *const f32,
    width: usize,
    height: usize,
    request_json: *const c_char,
    lines: *mut f32,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let request: LineUnmixRequest = parse_request(request_json, "line separation")?;
        let unmix = seiza_compose::unmix_lines(
            &stack(rgb, width, height)?,
            &request.responses,
            &LineUnmixOptions {
                noise: request.noise,
                sky: request.sky,
            },
        )
        .map_err(color_request_error)?;
        let length = display_length(width, height, unmix.lines.len())?;
        let output = unsafe { required_f32_slice_mut(lines, length, "line outputs")? };
        let report = owned_json(&unmix.report)?;
        for (plane, line) in output.chunks_exact_mut(width * height).zip(&unmix.lines) {
            plane.copy_from_slice(&line.data);
        }
        Ok(report)
    })
    .unwrap_or(ptr::null_mut())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{CStr, CString};

    /// Two pixels of H-alpha 100 and 300 with OIII 50 and 20, as these
    /// responses record them over a sky of 10 in each plane.
    fn recorded() -> ([f32; 6], CString) {
        let (ha, oiii) = ([1.0, 0.1, 0.05], [0.05, 1.0, 0.6]);
        let mut rgb = [0.0_f32; 6];
        for (pixel, (h, o)) in [(100.0, 50.0), (300.0, 20.0)].into_iter().enumerate() {
            for plane in 0..3 {
                rgb[pixel * 3 + plane] = (10.0 + h * ha[plane] + o * oiii[plane]) as f32;
            }
        }
        let request = serde_json::json!({
            "responses": [
                {"red": ha[0], "green": ha[1], "blue": ha[2]},
                {"red": oiii[0], "green": oiii[1], "blue": oiii[2]},
            ],
            "noise": [1.0, 1.0, 1.0],
            "sky": [10.0, 10.0, 10.0],
        });
        (rgb, CString::new(request.to_string()).unwrap())
    }

    #[test]
    fn planes_and_lines_come_apart_and_errors_leave_outputs_unchanged() {
        let (rgb, request) = recorded();
        let mut error = ptr::null_mut();
        let (mut red, mut green, mut blue) = ([0.0_f32; 2], [0.0_f32; 2], [0.0_f32; 2]);
        assert!(unsafe {
            seiza_color_split_rgb(
                rgb.as_ptr(),
                2,
                1,
                red.as_mut_ptr(),
                green.as_mut_ptr(),
                blue.as_mut_ptr(),
                &mut error,
            )
        });
        assert_eq!(red, [rgb[0], rgb[3]]);
        assert_eq!(green, [rgb[1], rgb[4]]);
        assert_eq!(blue, [rgb[2], rgb[5]]);

        let mut lines = [0.0_f32; 4];
        let report = unsafe {
            seiza_color_unmix_lines_json(
                rgb.as_ptr(),
                2,
                1,
                request.as_ptr(),
                lines.as_mut_ptr(),
                &mut error,
            )
        };
        assert!(error.is_null());
        let text = unsafe { CStr::from_ptr(report) }
            .to_str()
            .unwrap()
            .to_owned();
        unsafe { seiza_string_free(report) };
        let report: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(report["weights"].as_array().unwrap().len(), 2);
        assert_eq!(report["lineSky"], serde_json::json!([10.0, 10.0]));
        // H-alpha, then OIII, each over the sky of its best plane.
        for (actual, expected) in lines.iter().zip([110.0, 310.0, 60.0, 30.0]) {
            assert!((actual - expected).abs() < 1e-3, "{actual} for {expected}");
        }

        let before = lines;
        let bad = CString::new(r#"{"responses":[]}"#).unwrap();
        let report = unsafe {
            seiza_color_unmix_lines_json(
                rgb.as_ptr(),
                2,
                1,
                bad.as_ptr(),
                lines.as_mut_ptr(),
                &mut error,
            )
        };
        assert!(report.is_null());
        assert!(!error.is_null());
        unsafe { seiza_string_free(error) };
        assert_eq!(lines, before);
        let mut error = ptr::null_mut();
        assert!(!unsafe {
            seiza_color_split_rgb(
                rgb.as_ptr(),
                2,
                1,
                red.as_mut_ptr(),
                ptr::null_mut(),
                blue.as_mut_ptr(),
                &mut error,
            )
        });
        unsafe { seiza_string_free(error) };
    }
}
