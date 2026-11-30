//! JPEG files of finished pictures: an SDR JPEG, and a JPEG with a gain map
//! for an HDR picture, as `seiza_image_io::jpeg` writes them.
use super::*;
use seiza_image_io::{GainMapJpegOptions, JpegOptions};

/// The ICC profile a caller gave, or none for a null pointer or no bytes.
unsafe fn profile<'a>(bytes: *const u8, length: usize) -> Option<&'a [u8]> {
    if bytes.is_null() || length == 0 {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(bytes, length) })
    }
}

#[unsafe(no_mangle)]
/// Write `width` by `height` pixels of red, green and blue interleaved, on
/// their display curve from 0 to 1, as an 8-bit JPEG at `path`. `quality`
/// is from 1 (smallest file) to 100. `profile`, `profile_length` bytes of
/// an ICC profile of the samples' space, is embedded; pass null for none,
/// and a reader takes the file to be sRGB. A sample outside 0 to 1 is held
/// to it. The file is written atomically.
///
/// # Safety
/// `path` must be a NUL-terminated UTF-8 string, and `rgb` must point to
/// `width * height * 3` readable floats. When non-null, `profile` must
/// point to `profile_length` readable bytes, and `error_out` to writable
/// storage for one pointer.
pub unsafe extern "C" fn seiza_save_jpeg(
    path: *const c_char,
    width: usize,
    height: usize,
    rgb: *const f32,
    quality: u8,
    profile_bytes: *const u8,
    profile_length: usize,
    error_out: *mut *mut c_char,
) -> bool {
    clear_error(error_out);
    ffi_result(error_out, || {
        let path = required_path(path, "path")?;
        let length = display_length(width, height, 3)?;
        let rgb = unsafe { required_f32_slice(rgb, length, "picture")? };
        seiza_image_io::save_jpeg(
            &path,
            width,
            height,
            rgb,
            &JpegOptions {
                quality,
                profile: unsafe { profile(profile_bytes, profile_length) },
            },
        )
        .map_err(|error| error.to_string())
    })
    .is_some()
}

#[unsafe(no_mangle)]
/// Write an HDR picture as a JPEG with a gain map at `path`: `width` by
/// `height` pixels of linear red, green and blue interleaved, where 1 is
/// SDR white. The file holds an SDR rendition, which every reader shows,
/// and a gray gain map, with which an HDR reader shows the picture's
/// highlights above SDR white. `quality` and `map_quality`, each from 1 to
/// 100, encode the rendition and the map. `profile` is the ICC profile of
/// the samples' primaries on the sRGB curve, or null for sRGB. On success
/// `headroom_stops_out`, when non-null, receives the headroom in stops a
/// display needs to show the picture in full. The file is written
/// atomically.
///
/// # Safety
/// `path` must be a NUL-terminated UTF-8 string, and `hdr` must point to
/// `width * height * 3` readable floats. When non-null, `profile` must
/// point to `profile_length` readable bytes, `headroom_stops_out` to one
/// writable float, and `error_out` to writable storage for one pointer.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn seiza_save_gain_map_jpeg(
    path: *const c_char,
    width: usize,
    height: usize,
    hdr: *const f32,
    quality: u8,
    map_quality: u8,
    profile_bytes: *const u8,
    profile_length: usize,
    headroom_stops_out: *mut f32,
    error_out: *mut *mut c_char,
) -> bool {
    clear_error(error_out);
    ffi_result(error_out, || {
        let path = required_path(path, "path")?;
        let length = display_length(width, height, 3)?;
        let hdr = unsafe { required_f32_slice(hdr, length, "picture")? };
        let written = seiza_image_io::save_gain_map_jpeg(
            &path,
            width,
            height,
            hdr,
            &GainMapJpegOptions {
                base: JpegOptions {
                    quality,
                    profile: unsafe { profile(profile_bytes, profile_length) },
                },
                map_quality,
            },
        )
        .map_err(|error| error.to_string())?;
        if !headroom_stops_out.is_null() {
            unsafe { *headroom_stops_out = written.headroom_stops };
        }
        Ok(())
    })
    .is_some()
}

#[unsafe(no_mangle)]
/// The sRGB curve's signal for linear light. Light outside 0 to 1 is held
/// to it.
pub extern "C" fn seiza_srgb_encode(linear: f32) -> f32 {
    seiza_image_io::jpeg::srgb_encode(linear)
}

#[unsafe(no_mangle)]
/// The linear light of an sRGB signal. A signal outside 0 to 1 is held to
/// it.
pub extern "C" fn seiza_srgb_decode(signal: f32) -> f32 {
    seiza_image_io::jpeg::srgb_decode(signal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn jpeg_cabi_writes_an_sdr_jpeg_and_one_with_a_gain_map() {
        let directory = tempfile::tempdir().unwrap();
        let (width, height) = (32usize, 16usize);
        let hdr: Vec<f32> = (0..width * height * 3)
            .map(|at| 4.0 * ((at / 3) % width) as f32 / (width - 1) as f32)
            .collect();
        let shown: Vec<f32> = hdr
            .iter()
            .map(|value| seiza_srgb_encode(value / 4.0))
            .collect();
        let mut error = ptr::null_mut();
        let path =
            |name: &str| CString::new(directory.path().join(name).to_str().unwrap()).unwrap();
        let sdr = path("sdr.jpg");
        assert!(unsafe {
            seiza_save_jpeg(
                sdr.as_ptr(),
                width,
                height,
                shown.as_ptr(),
                90,
                ptr::null(),
                0,
                &mut error,
            )
        });
        assert!(error.is_null());
        let read = seiza_image_io::open(Path::new(sdr.to_str().unwrap())).unwrap();
        assert_eq!((read.width, read.height), (width, height));

        let with_map = path("hdr.jpg");
        let mut stops = 0.0_f32;
        assert!(unsafe {
            seiza_save_gain_map_jpeg(
                with_map.as_ptr(),
                width,
                height,
                hdr.as_ptr(),
                90,
                90,
                ptr::null(),
                0,
                &mut stops,
                &mut error,
            )
        });
        assert!(stops > 1.9 && stops < 2.1, "{stops}");
        let bytes = std::fs::read(with_map.to_str().unwrap()).unwrap();
        assert!(
            bytes
                .windows(4)
                .any(|window| window == [0xFF, 0xD9, 0xFF, 0xD8])
        );

        // A picture that does not fill its size is refused, with a reason.
        assert!(!unsafe {
            seiza_save_jpeg(
                sdr.as_ptr(),
                0,
                height,
                shown.as_ptr(),
                90,
                ptr::null(),
                0,
                &mut error,
            )
        });
        assert!(!error.is_null());
        unsafe { seiza_string_free(error) };
        assert!((seiza_srgb_decode(seiza_srgb_encode(0.2)) - 0.2).abs() < 1e-5);
    }
}
