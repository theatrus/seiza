//! Thin JSON and planar-buffer translation of forced aperture photometry.
use super::*;
use seiza_stacking::{
    ApertureMeasurement, AperturePhotometry, AperturePhotometryOptions, AperturePixel,
};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AperturePhotometryRequest {
    /// Zero-based [x, y] positions, pixel centres on whole numbers.
    positions: Vec<[f64; 2]>,
    options: AperturePhotometryOptions,
}

#[derive(Serialize)]
struct AperturePhotometryResponse {
    /// One per requested position, in request order.
    measurements: Vec<ApertureMeasurement>,
}

fn photometry_error(error: seiza_stacking::Error) -> String {
    match error {
        seiza_stacking::Error::Photometry(message) => message,
        other => other.to_string(),
    }
}

/// Measure a circular aperture at each supplied position on one linear mono
/// plane. Request JSON is {"positions": [[x, y], ...], "options": {"geometry":
/// {"apertureRadius", "annulusInner", "annulusOuter"}, "saturation"?, "gain"?}}.
/// Positions are zero-based with pixel centres on whole numbers and are
/// measured where given; nothing is detected or moved. mask, saturation_mask
/// and uncertainty are nullable width*height planes: mask is nonzero where a
/// pixel must not be used, saturation_mask nonzero where it clipped, and
/// uncertainty each pixel's total 1-sigma noise in the image's units.
///
/// Returns {"measurements": [...]}, one per position in order, each with x, y,
/// flux, fluxError, magnitude, magnitudeError, background, backgroundNoise,
/// apertureSum, apertureArea, annulusPixels, peak and flags {saturated,
/// missingCoverage, unusable}. Flux is signed; values that could not be
/// measured are null. The noise model is the one
/// seiza_stacking::aperture_photometry documents. Free the result with
/// seiza_string_free. No input buffer is modified.
///
/// # Safety
/// data points to width*height readable floats. mask and saturation_mask, if
/// non-null, point to width*height readable bytes, and uncertainty, if
/// non-null, to width*height readable floats. request_json is NUL-terminated
/// UTF-8. error_out, if non-null, points to writable pointer storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_aperture_photometry_json(
    data: *const f32,
    width: usize,
    height: usize,
    mask: *const u8,
    saturation_mask: *const u8,
    uncertainty: *const f32,
    request_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let request: AperturePhotometryRequest =
            parse_request(request_json, "aperture photometry")?;
        let length = display_length(width, height, 1)?;
        let samples = unsafe { required_f32_slice(data, length, "aperture photometry image")? };
        let bytes = |plane: *const u8| {
            (!plane.is_null()).then(|| unsafe { std::slice::from_raw_parts(plane, length) })
        };
        let mask = bytes(mask);
        let saturation = bytes(saturation_mask);
        let uncertainty = if uncertainty.is_null() {
            None
        } else {
            Some(unsafe { required_f32_slice(uncertainty, length, "uncertainty map")? })
        };
        let read = |x: usize, y: usize| {
            let index = y * width + x;
            AperturePixel {
                value: samples[index],
                masked: mask.is_some_and(|map| map[index] != 0),
                saturated: saturation.is_some_and(|map| map[index] != 0),
                uncertainty: uncertainty.map(|map| map[index]),
            }
        };
        AperturePhotometry::sample(width, height, &[], &request.options, read)
            .map_err(photometry_error)?;
        let mut measurements = Vec::with_capacity(request.positions.len());
        for positions in request.positions.chunks(64) {
            measurements.extend(
                AperturePhotometry::sample(width, height, positions, &request.options, read)
                    .map_err(photometry_error)?
                    .measure(),
            );
        }
        owned_json(&AperturePhotometryResponse { measurements })
    })
    .unwrap_or(ptr::null_mut())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct EnsembleRequest {
    measurements: Vec<ApertureMeasurement>,
    catalog: Vec<seiza_stacking::EnsembleStar>,
    passband: String,
    exposure_seconds: f64,
}

/// Fit calibrated magnitudes for aperture measurements in input order.
/// Request fields are measurements, catalog, passband and exposureSeconds.
/// Each catalog entry carries role, color (BP−RP), magnitude and error.
/// Returns calibration, comparisons, scatter and stars. Release with seiza_string_free.
/// # Safety
/// request_json must be NUL-terminated UTF-8. error_out must be writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_calibrate_apertures_json(
    request_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let req: EnsembleRequest = parse_request(request_json, "aperture ensemble")?;
        let fit = seiza_stacking::calibrate_apertures(
            &req.measurements,
            &req.catalog,
            &req.passband,
            req.exposure_seconds,
        )
        .map_err(|error| error.to_string())?;
        owned_json(&fit)
    })
    .unwrap_or(ptr::null_mut())
}

/// Compare two exposure-normalized catalog zero points. Returns [countRateRatio, standardError].
/// # Safety
/// Each JSON string must contain a calibration object returned by seiza_calibrate_apertures_json.
/// The strings must be NUL-terminated UTF-8. error_out must be writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_relative_throughput_json(
    frame_json: *const c_char,
    reference_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let frame: seiza_stacking::PhotometricZeroPoint =
            parse_request(frame_json, "frame calibration")?;
        let reference = parse_request(reference_json, "reference calibration")?;
        owned_json(
            &frame
                .relative_throughput(&reference)
                .map_err(|error| error.to_string())?,
        )
    })
    .unwrap_or(ptr::null_mut())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ApertureFieldRequest {
    standards: Vec<seiza_stacking::ApertureStandard>,
    options: seiza_stacking::ApertureMatchOptions,
}

/// Place catalog standards on a solved field. Returns positions, DR4 IDs, quality
/// and records for seiza_calibrate_apertures_json. Uses FITS keyword WCS JSON.
/// # Safety
/// Strings must be NUL-terminated UTF-8. error_out must be writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_place_dr4_apertures_json(
    catalog_path: *const c_char,
    wcs_json: *const c_char,
    request_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let req: ApertureFieldRequest = parse_request(request_json, "DR4 aperture standards")?;
        let catalog = seiza::catalog::gaia_dr4::GaiaDr4Catalog::open(Path::new(&required_str(
            catalog_path,
            "DR4 catalog",
        )?))
        .map_err(|e| e.to_string())?;
        let wcs = wcs_from_keyword_json(wcs_json)?;
        owned_json(
            &seiza_stacking::place_dr4_apertures(&catalog, &wcs, &req.standards, &req.options)
                .map_err(|error| error.to_string())?,
        )
    })
    .unwrap_or(ptr::null_mut())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DifferentialRequest {
    current: Vec<ApertureMeasurement>,
    reference: Vec<ApertureMeasurement>,
    roles: Vec<seiza_stacking::PhotometricRole>,
}
/// Compare the same aperture stars on two images through the same passband.
/// Supply current and reference measurement arrays and their shared roles.
/// Returns offset, comparisons and per-star changes. Free with seiza_string_free.
/// # Safety
/// request_json must be NUL-terminated UTF-8. error_out must be writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_differential_apertures_json(
    request_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let req: DifferentialRequest = parse_request(request_json, "differential apertures")?;
        owned_json(
            &seiza_stacking::differential_apertures(&req.current, &req.reference, &req.roles)
                .map_err(|error| error.to_string())?,
        )
    })
    .unwrap_or(ptr::null_mut())
}

#[cfg(test)]
mod tests {
    use super::*;
    use seiza_stacking::{ApertureGeometry, ApertureMaps};

    #[test]
    fn json_measurements_match_the_core_with_and_without_maps() {
        let (width, height) = (64_usize, 48_usize);
        let data: Vec<f32> = (0..width * height)
            .map(|i| {
                let (x, y) = ((i % width) as f64, (i / width) as f64);
                let r2 = (x - 30.4).powi(2) + (y - 22.7).powi(2);
                (100.0 + 0.2 * x + 900.0 * (-r2 / 5.0).exp()) as f32
            })
            .collect();
        let mut mask = vec![0_u8; width * height];
        mask[23 * width + 31] = 1;
        let mut clipped = vec![0_u8; width * height];
        clipped[22 * width + 30] = 1;
        let uncertainty = vec![2.0_f32; width * height];
        let positions: Vec<_> = [[30.4, 22.7], [10.0, 40.0], [-50.0, 3.0]]
            .into_iter()
            .cycle()
            .take(70)
            .collect();
        let mut options = AperturePhotometryOptions::new(ApertureGeometry::new(5.0, 8.0, 12.0));
        options.gain = Some(1.5);
        let image = LinearImage::new(width, height, 1, data.clone()).unwrap();
        let request = CString::new(
            serde_json::json!({"positions": positions, "options": options}).to_string(),
        )
        .unwrap();
        let call = |mask: *const u8, clipped: *const u8, uncertainty: *const f32| {
            let mut error = ptr::null_mut();
            let output = unsafe {
                seiza_aperture_photometry_json(
                    data.as_ptr(),
                    width,
                    height,
                    mask,
                    clipped,
                    uncertainty,
                    request.as_ptr(),
                    &mut error,
                )
            };
            assert!(error.is_null());
            let value: serde_json::Value =
                unsafe { serde_json::from_str(CStr::from_ptr(output).to_str().unwrap()).unwrap() };
            unsafe { seiza_string_free(output) };
            value
        };
        let expected = |maps: &ApertureMaps<'_>| {
            let measurements =
                seiza_stacking::aperture_photometry(&image, &positions, &options, maps).unwrap();
            serde_json::json!({ "measurements": measurements })
        };
        let plain = call(ptr::null(), ptr::null(), ptr::null());
        assert_eq!(plain, expected(&ApertureMaps::default()));
        assert_eq!(plain["measurements"][2]["flags"]["unusable"], true);
        assert!(plain["measurements"][2]["flux"].is_null());
        assert!(plain["measurements"][0]["fluxError"].as_f64().unwrap() > 0.0);
        let mapped = call(mask.as_ptr(), clipped.as_ptr(), uncertainty.as_ptr());
        assert_eq!(
            mapped,
            expected(&ApertureMaps {
                mask: Some(&mask),
                saturation: Some(&clipped),
                uncertainty: Some(&uncertainty),
            })
        );
        assert_eq!(mapped["measurements"][0]["flags"]["saturated"], true);
        assert_eq!(mapped["measurements"][0]["flags"]["missingCoverage"], true);
        assert_ne!(mapped, plain);
    }

    #[test]
    fn catalog_measurements_and_throughput_cross_the_c_boundary() {
        let coords = (0..6)
            .map(|i| [12.0 + 16.0 * i as f64, 12.0])
            .collect::<Vec<_>>();
        let mut pixels = vec![1.0; 112 * 25];
        for (i, pos) in coords.iter().enumerate() {
            pixels[pos[1] as usize * 112 + pos[0] as usize] += 1000.0 + i as f32 * 100.0;
        }
        let image = LinearImage::new(112, 25, 1, pixels).unwrap();
        let ms = seiza_stacking::aperture_photometry(
            &image,
            &coords,
            &AperturePhotometryOptions::new(ApertureGeometry::new(2.0, 4.0, 7.0)),
            &ApertureMaps::default(),
        )
        .unwrap();
        let stars = ms
            .iter()
            .enumerate()
            .map(|(i, m)| {
                serde_json::json!({"role":if i==5 {"check"} else {"comparison"},
            "color":i as f64*0.2,"magnitude":m.magnitude.unwrap()+20.0,"error":0.01})
            })
            .collect::<Vec<_>>();
        let req=CString::new(serde_json::json!({"measurements":ms,"catalog":stars,"passband":"Gaia G","exposureSeconds":1.0}).to_string()).unwrap();
        let decode = |p: *mut c_char| {
            assert!(!p.is_null());
            let v: serde_json::Value =
                unsafe { serde_json::from_str(CStr::from_ptr(p).to_str().unwrap()).unwrap() };
            unsafe { seiza_string_free(p) };
            v
        };
        let mut err = ptr::null_mut();
        let fit = decode(unsafe { seiza_calibrate_apertures_json(req.as_ptr(), &mut err) });
        assert!(err.is_null());
        assert_eq!(fit["comparisons"], serde_json::json!([0, 1, 2, 3, 4]));
        assert!(fit["stars"][5]["residual"].as_f64().unwrap().abs() < 1e-8);
        let zp = CString::new(fit["calibration"].to_string()).unwrap();
        let ratio =
            decode(unsafe { seiza_relative_throughput_json(zp.as_ptr(), zp.as_ptr(), &mut err) });
        assert!(err.is_null());
        assert_eq!(ratio[0], 1.0);
    }

    #[test]
    fn bad_requests_report_an_error_and_return_null() {
        let data = [1.0_f32; 16];
        for request in [
            r#"{"positions":[[2,2]],"options":{"geometry":{"apertureRadius":3,"annulusInner":2,"annulusOuter":4}}}"#,
            r#"{"positions":[[2,2]]}"#,
            r#"{"positions":[[2,2]],"options":{"geometry":{"apertureRadius":1,"annulusInner":2,"annulusOuter":4},"detect":true}}"#,
        ] {
            let request = CString::new(request).unwrap();
            let mut error = ptr::null_mut();
            let output = unsafe {
                seiza_aperture_photometry_json(
                    data.as_ptr(),
                    4,
                    4,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    request.as_ptr(),
                    &mut error,
                )
            };
            assert!(output.is_null());
            assert!(!error.is_null());
            unsafe { seiza_string_free(error) };
        }
    }
}
