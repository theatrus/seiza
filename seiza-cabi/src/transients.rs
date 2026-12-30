use super::{
    clear_error, ffi_result, optional_path, owned_json, required_str, wcs_from_keyword_json,
};
use seiza::minor_bodies::MinorBodyCatalog;
use seiza_science::transients::{Frame, Options, detect_frame, flag_transients};
use std::{ffi::c_char, ptr};

/// Detect sources in a solved linear mono frame. Supply FITS WCS keywords,
/// mid-exposure JD TT and a positive sigma threshold. Returns {jd,sources}
/// with J2000 [RA, Dec] pairs in degrees. Free strings with seiza_string_free.
/// # Safety
/// pixels must hold length readable floats. wcs_json must be NUL-terminated
/// UTF-8. A non-null error_out must point to writable pointer storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_detect_frame_json(
    pixels: *const f32,
    length: usize,
    width: u32,
    height: u32,
    wcs_json: *const c_char,
    jd: f64,
    sigma: f32,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        if pixels.is_null()
            || !pixels.is_aligned()
            || length > isize::MAX as usize / size_of::<f32>()
            || width.checked_mul(height).map(|n| n as usize) != Some(length)
        {
            return Err("invalid mono pixel buffer".into());
        }
        let wcs = wcs_from_keyword_json(wcs_json)?;
        let data = unsafe { std::slice::from_raw_parts(pixels, length) };
        owned_json(
            &detect_frame(data, (width, height), &wcs, jd, sigma).map_err(|e| e.to_string())?,
        )
    })
    .unwrap_or(ptr::null_mut())
}

/// Flag transients in a time-ordered JSON array of {jd,sources} frames.
/// Optional reference_json is an array of sky pairs, catalog_path names
/// minor-bodies.bin, options_json accepts radiusArcsec, minFrames, maxSpeed
/// and catalogRadiusArcsec. Returns an array of candidates. Free result
/// or error with seiza_string_free.
/// # Safety
/// Non-null strings must be NUL-terminated UTF-8. A non-null error_out
/// must point to writable pointer storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_flag_transients_json(
    frames_json: *const c_char,
    reference_json: *const c_char,
    catalog_path: *const c_char,
    options_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let frames: Vec<Frame> = serde_json::from_str(&required_str(frames_json, "frames")?)
            .map_err(|e| e.to_string())?;
        let reference: Option<Vec<(f64, f64)>> = if reference_json.is_null() {
            None
        } else {
            Some(
                serde_json::from_str(&required_str(reference_json, "reference")?)
                    .map_err(|e| e.to_string())?,
            )
        };
        let options: Options = if options_json.is_null() {
            Options::default()
        } else {
            serde_json::from_str(&required_str(options_json, "options")?)
                .map_err(|e| e.to_string())?
        };
        let catalog = optional_path(catalog_path)?
            .as_deref()
            .map(MinorBodyCatalog::open)
            .transpose()
            .map_err(|e| e.to_string())?;
        owned_json(
            &flag_transients(&frames, reference.as_deref(), catalog.as_ref(), &options)
                .map_err(|e| e.to_string())?,
        )
    })
    .unwrap_or(ptr::null_mut())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{CStr, CString};
    #[test]
    fn identifies_moving_sources_and_checks_buffer_lengths() {
        let mut error = ptr::null_mut();
        assert!(
            unsafe {
                seiza_detect_frame_json(ptr::null(), 0, 1, 1, ptr::null(), 2460100., 4., &mut error)
            }
            .is_null()
        );
        assert!(!error.is_null());
        unsafe { crate::seiza_string_free(error) };
        let frames=CString::new(r#"[{"jd":2460100,"sources":[[30,0]]},{"jd":2460100.1,"sources":[[30.01,0]]},{"jd":2460100.2,"sources":[[30.02,0]]}]"#).unwrap();
        let result = unsafe {
            seiza_flag_transients_json(
                frames.as_ptr(),
                ptr::null(),
                ptr::null(),
                c"{\"minFrames\":3}".as_ptr(),
                &mut error,
            )
        };
        assert!(!result.is_null());
        let value: serde_json::Value =
            serde_json::from_slice(unsafe { CStr::from_ptr(result) }.to_bytes()).unwrap();
        unsafe { crate::seiza_string_free(result) };
        assert_eq!(value[0]["kind"], "moving");
        assert_eq!(value[0]["hits"][2], serde_json::json!([2, 0]));
    }
}
