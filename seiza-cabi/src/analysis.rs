use super::*;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AnalysisRequest {
    inputs: Vec<PathBuf>,
    #[serde(default = "default_samples")]
    samples: usize,
    #[serde(default)]
    metrics_only: bool,
    #[serde(default)]
    filter: Option<String>,
    #[serde(default)]
    max_frames: Option<usize>,
}
fn default_samples() -> usize {
    262_144
}

// Translate only JSON member names. Paths, filter values, warnings, and other
// strings are untouched. The scientific result is serialized by the core.
fn keys(value: serde_json::Value, camel: bool) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => serde_json::Value::Object(
            map.into_iter()
                .map(|(key, value)| {
                    let mut translated = String::new();
                    let mut upper = false;
                    for c in key.chars() {
                        if camel && c == '_' {
                            upper = true;
                        } else if camel && upper {
                            translated.extend(c.to_uppercase());
                            upper = false;
                        } else if !camel && c.is_ascii_uppercase() {
                            translated.push('_');
                            translated.push(c.to_ascii_lowercase());
                        } else {
                            translated.push(c);
                        }
                    }
                    (translated, keys(value, camel))
                })
                .collect(),
        ),
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(|v| keys(v, camel)).collect())
        }
        other => other,
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LightRequest {
    path: PathBuf,
    #[serde(default)]
    options: seiza_analysis::quality::LightOptions,
}

/// Measure one raw light. Options include group, panel, filter, exposureS and
/// normalizedFullScale (camera ADU at 1.0 for a normalized light's clipping limit),
/// and backgroundCalibration (bias and flat paths, optional fixedCamera).
/// The latter adds a calibrated grid for solved mono exposures.
/// Free the returned JSON string with seiza_string_free.
///
/// # Safety
/// request_json must be NUL-terminated UTF-8. error_out must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_measure_light_quality_json(
    request_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let value: serde_json::Value = parse_request(request_json, "light quality")?;
        let request: LightRequest =
            serde_json::from_value(keys(value, false)).map_err(|e| e.to_string())?;
        let result =
            seiza_analysis::quality::measure_light_quality(&request.path, &request.options)
                .map_err(|e| e.to_string())?;
        owned_json(&keys(
            serde_json::to_value(result).map_err(|e| e.to_string())?,
            true,
        ))
    })
    .unwrap_or(ptr::null_mut())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DiagnosticsRequest {
    path: PathBuf,
    bias: Option<PathBuf>,
    dark: Option<PathBuf>,
    flat: Option<PathBuf>,
    dark_exposure_seconds: Option<f64>,
    exposure_seconds: Option<f64>,
}

/// Prepared calibration images shared by repeated light diagnostics.
pub struct SeizaCalibrationMasters {
    inner: seiza_stacking::CalibrationMasters,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MasterPaths {
    bias: Option<PathBuf>,
    dark: Option<PathBuf>,
    flat: Option<PathBuf>,
    dark_exposure_seconds: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DiagnosticLight {
    path: PathBuf,
    exposure_seconds: Option<f64>,
}

impl MasterPaths {
    fn load(self) -> Result<SeizaCalibrationMasters, String> {
        let inner = seiza_stacking::CalibrationMasters::from_fits_paths(
            self.bias.as_deref(),
            self.dark.as_deref(),
            self.flat.as_deref(),
            self.dark_exposure_seconds,
        )
        .map_err(|e| e.to_string())?;
        Ok(SeizaCalibrationMasters { inner })
    }
}

impl SeizaCalibrationMasters {
    fn diagnostics(&self, input: DiagnosticLight) -> Result<*mut c_char, String> {
        let mut light = seiza_stacking::FitsFrame::open(input.path).map_err(|e| e.to_string())?;
        if let Some(seconds) = input.exposure_seconds {
            light
                .override_exposure(seconds)
                .map_err(|e| e.to_string())?;
        }
        let report = self
            .inner
            .calibration_diagnostics(&light)
            .map_err(|e| e.to_string())?;
        owned_json(&keys(
            serde_json::to_value(report).map_err(|e| e.to_string())?,
            true,
        ))
    }
}

/// Load optional bias, dark and flat paths and darkExposureSeconds once.
/// Free the handle with seiza_calibration_masters_free. Returns null on
/// error. Free any error string with seiza_string_free.
///
/// # Safety
/// request_json must be NUL-terminated UTF-8. error_out must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_calibration_masters_open_json(
    request_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut SeizaCalibrationMasters {
    clear_error(error_out);
    ffi_result(error_out, || {
        let paths: MasterPaths = parse_request(request_json, "calibration masters")?;
        Ok(Box::into_raw(Box::new(paths.load()?)))
    })
    .unwrap_or(ptr::null_mut())
}

/// Check one light (path and optional exposureSeconds) against loaded masters.
/// Returns the same JSON as seiza_calibration_diagnostics_json, or null on
/// error. Free the result or error with seiza_string_free.
///
/// # Safety
/// masters must be a live handle for the duration of this call.
/// request_json must be NUL-terminated UTF-8. error_out must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_calibration_masters_diagnostics_json(
    masters: *const SeizaCalibrationMasters,
    request_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let masters = unsafe { masters.as_ref() }.ok_or("null calibration masters")?;
        masters.diagnostics(parse_request(request_json, "diagnostic light")?)
    })
    .unwrap_or(ptr::null_mut())
}

/// Release the loaded images. Null is allowed.
///
/// # Safety
/// Free a live handle exactly once, after all calls borrowing it have returned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_calibration_masters_free(masters: *mut SeizaCalibrationMasters) {
    if !masters.is_null() {
        drop(unsafe { Box::from_raw(masters) });
    }
}

/// Sample a raw light before flat correction, without modifying files.
/// Request fields are path and optional bias, dark and flat paths and
/// darkExposureSeconds. Optional exposureSeconds replaces the light exposure
/// in memory. Supply masters in the same units as the light.
/// Returns sampleCount, rawMedian, correctedMedian, darkScale, negativeFraction,
/// units and indeterminate (null, missing_exposure or no_valid_samples).
/// Incompatible masters fail the call. Free result or error with seiza_string_free.
///
/// # Safety
/// request_json must be NUL-terminated UTF-8. error_out must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_calibration_diagnostics_json(
    request_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let request: DiagnosticsRequest = parse_request(request_json, "calibration diagnostics")?;
        MasterPaths {
            bias: request.bias,
            dark: request.dark,
            flat: request.flat,
            dark_exposure_seconds: request.dark_exposure_seconds,
        }
        .load()?
        .diagnostics(DiagnosticLight {
            path: request.path,
            exposure_seconds: request.exposure_seconds,
        })
    })
    .unwrap_or(ptr::null_mut())
}

/// Classify an array of complete light measurements, returning advisory flags in input order.
/// Free the returned JSON string with seiza_string_free.
///
/// # Safety
/// request_json must be NUL-terminated UTF-8. error_out must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_classify_light_quality_json(
    request_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let value: serde_json::Value = parse_request(request_json, "light quality")?;
        let request: Vec<seiza_analysis::quality::LightMeasurement> =
            serde_json::from_value(keys(value, false)).map_err(|e| e.to_string())?;
        let result = seiza_analysis::quality::classify_light_quality(&request);
        owned_json(&keys(
            serde_json::to_value(result).map_err(|e| e.to_string())?,
            true,
        ))
    })
    .unwrap_or(ptr::null_mut())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ScreenLightsRequest {
    paths: Vec<PathBuf>,
    groups: Option<Vec<String>>,
}

/// How many lights are read so far, how many there are, and the caller's
/// context. Called on the thread that made the call.
pub type SeizaScreenLightsProgressCallback =
    Option<unsafe extern "C" fn(completed: usize, total: usize, context: *mut c_void)>;

/// Screen raw lights for foreground shadows, lost stars, cloud and bright
/// streaks before a stack picks its reference. Advice only: no file changes.
///
/// Request: `paths` and optional `groups` (one case-sensitive string per path).
/// Groups replace parent folders. Repeat paths must have the same group.
/// Screen each complete group together. File name order and filter checks apply.
///
/// Returns an array in the order of `paths`: `problem` (why a light could not
/// be measured, or null), `shadowContrast` (the strongest local fall in sky
/// level, as a fraction, or null), `finding` and `cleared`. `finding` is null
/// or has a `flag`: `obstruction` with `shadow` (`dark_patch`, `extended`,
/// `branch`, `moving`, `broad`, `edge`, `curved` or `registered`), `streak`,
/// `stars` with `candidates` and `typical`, or `haze` with `transmission`.
/// `cleared` says why a shadow is no obstruction: `repeated_sky`,
/// `matched_brightness`, `persistent_edge`, `lasting_sky` or null. A light that cannot be
/// read does not fail the call; cancelling does. Run off the UI thread, and
/// free the result or error with seiza_string_free.
///
/// # Safety
/// request_json must be NUL-terminated UTF-8. cancel must be null or a live
/// cancel signal until return. progress may be null; it and context must stay
/// valid until return. error_out must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_screen_lights_json(
    request_json: *const c_char,
    cancel: *const SeizaCancelSignal,
    progress: SeizaScreenLightsProgressCallback,
    context: *mut c_void,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let request: ScreenLightsRequest = parse_request(request_json, "light screening")?;
        let cancel = unsafe { cancel.as_ref() }
            .map(|signal| seiza_stacking::CancelSignal::from(Arc::clone(&signal.cancelled)))
            .unwrap_or_else(|| seiza_stacking::CancelSignal::new(|| false));
        let result = seiza_analysis::screening::screen_lights_with_groups(
            &request.paths,
            request.groups.as_deref(),
            &cancel,
            |completed, total| {
                if let Some(progress) = progress {
                    unsafe { progress(completed, total, context) };
                }
            },
        )
        .map_err(|e| e.to_string())?;
        owned_json(&keys(
            serde_json::to_value(result).map_err(|e| e.to_string())?,
            true,
        ))
    })
    .unwrap_or(ptr::null_mut())
}

/// Analyze mono, raw Bayer or RGB FITS/XISF inputs without stacking. Request: inputs (paths,
/// directories or text lists), samples (8192..2097152, default 262144), filter
/// (optional), maxFrames (optional), metricsOnly (default false). Returns the core report with camelCase
/// keys (schema 3). Frames are source/component records with sampling geometry;
/// groups separate filter, imageKind and component. Individual frame failures remain in the report. Free with seiza_string_free.
///
/// # Safety
/// request_json must be NUL-terminated UTF-8. error_out must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_analyze_project_json(
    request_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let request: AnalysisRequest = parse_request(request_json, "project analysis")?;
        let report = seiza_analysis::analyze(
            &request.inputs,
            &seiza_analysis::AnalysisOptions {
                samples: request.samples,
                metrics_only: request.metrics_only,
                filter: request.filter,
                max_frames: request.max_frames,
            },
        )
        .map_err(|e| e.to_string())?;
        owned_json(&keys(
            serde_json::to_value(report).map_err(|e| e.to_string())?,
            true,
        ))
    })
    .unwrap_or(ptr::null_mut())
}

/// Render the camelCase JSON report returned by seiza_analyze_project_json as
/// self-contained HTML. Returns owned UTF-8; free with seiza_string_free.
///
/// # Safety
/// report_json must be NUL-terminated UTF-8. error_out must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_analysis_html(
    report_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let value: serde_json::Value = parse_request(report_json, "analysis report")?;
        let report = serde_json::from_value(keys(value, false)).map_err(|e| e.to_string())?;
        let html = seiza_analysis::render_html(&report).map_err(|e| e.to_string())?;
        CString::new(html)
            .map(CString::into_raw)
            .map_err(|e| e.to_string())
    })
    .unwrap_or(ptr::null_mut())
}

/// Capture admitted-input history and actual stack settings as camelCase JSON.
/// Free the returned string with seiza_string_free.
/// # Safety
/// stacker must be a live handle; error_out must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_live_stacker_report_context_json(
    stacker: *const SeizaLiveStacker,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let stacker = unsafe { required_live_stacker(stacker)? };
        owned_json(&keys(
            serde_json::to_value(stacker.stacker.report_context()).map_err(|e| e.to_string())?,
            true,
        ))
    })
    .unwrap_or(ptr::null_mut())
}
fn report_context_json(
    context: *const c_char,
) -> Result<Option<seiza_stacking::StackReportContext>, String> {
    if context.is_null() {
        return Ok(None);
    }
    let value: serde_json::Value = parse_request(context, "stack report context")?;
    serde_json::from_value(keys(value, false))
        .map(Some)
        .map_err(|e| e.to_string())
}
/// Summarize this immutable snapshot as camelCase JSON. Optional context must
/// have been captured with this result. Free with seiza_string_free.
/// # Safety
/// snapshot must be live; context must be null or NUL-terminated UTF-8 JSON;
/// error_out must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_stack_snapshot_report_json(
    snapshot: *const SeizaStackSnapshot,
    context: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let snapshot = unsafe { snapshot.as_ref() }.ok_or("snapshot is null")?;
        let context = report_context_json(context)?;
        let report = seiza_stacking::stack_report(
            &snapshot.snapshot,
            context.as_ref(),
            snapshot.final_samples.as_deref(),
        )
        .map_err(|e| e.to_string())?;
        owned_json(&keys(
            serde_json::to_value(report).map_err(|e| e.to_string())?,
            true,
        ))
    })
    .unwrap_or(ptr::null_mut())
}
/// Summarize drizzle support as drop area times weight, never frame count.
/// Optional context must be captured with this result. Free with seiza_string_free.
/// # Safety
/// result must be live; context must be null or NUL-terminated UTF-8 JSON;
/// error_out must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_drizzle_result_report_json(
    result: *const SeizaDrizzleResult,
    context: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let result = unsafe { result.as_ref() }.ok_or("drizzle result is null")?;
        let context = report_context_json(context)?;
        let report = seiza_stacking::drizzle_report(
            &result.result,
            result.accepted_frames,
            result.rejected_frames,
            context.as_ref(),
            result.final_samples.as_deref(),
        )
        .map_err(|e| e.to_string())?;
        owned_json(&keys(
            serde_json::to_value(report).map_err(|e| e.to_string())?,
            true,
        ))
    })
    .unwrap_or(ptr::null_mut())
}
/// Render camelCase post-stack JSON as self-contained HTML. Free with seiza_string_free.
/// # Safety
/// report_json must be NUL-terminated UTF-8; error_out must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_stack_report_html(
    report_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let value: serde_json::Value = parse_request(report_json, "post-stack report")?;
        let report = serde_json::from_value(keys(value, false)).map_err(|e| e.to_string())?;
        let html = seiza_analysis::render_stack_html(&report).map_err(|e| e.to_string())?;
        CString::new(html)
            .map(CString::into_raw)
            .map_err(|e| e.to_string())
    })
    .unwrap_or(ptr::null_mut())
}

/// Render a camelCase schema-1 collection with title and stacks [{label, report}].
/// Every nested report is validated. Free the result with seiza_string_free.
/// # Safety
/// report_json must be NUL-terminated UTF-8; error_out must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_stack_collection_html(
    report_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let value: serde_json::Value = parse_request(report_json, "stack collection")?;
        let report = serde_json::from_value(keys(value, false)).map_err(|e| e.to_string())?;
        let html =
            seiza_analysis::render_stack_collection_html(&report).map_err(|e| e.to_string())?;
        CString::new(html)
            .map(CString::into_raw)
            .map_err(|e| e.to_string())
    })
    .unwrap_or(ptr::null_mut())
}

#[cfg(test)]
mod stack_report_tests {
    use super::*;
    #[test]
    fn completed_report_camel_case_roundtrip_and_null_errors() {
        unsafe {
            let mut error = ptr::null_mut();
            assert!(
                seiza_stack_snapshot_report_json(ptr::null(), ptr::null(), &mut error).is_null()
            );
            assert!(!error.is_null());
            seiza_string_free(error);
            let image = seiza_stacking::LinearImage {
                width: 2,
                height: 1,
                channels: 1,
                data: vec![1.0; 2],
            };
            let snapshot = SeizaStackSnapshot {
                snapshot: RustStackSnapshot {
                    image: image.clone(),
                    variance: image,
                    coverage: vec![2, 1],
                    weight_sum: None,
                    rejected_samples: vec![0, 1],
                    accepted_frames: 2,
                    rejected_frames: 0,
                    acquisition: Default::default(),
                },
                final_samples: Some(vec![
                    seiza_stacking::BatchFrameDiagnostics {
                        finite_samples: 2,
                        integrated_samples: 1
                    };
                    2
                ]),
                reference_headers: vec![],
                input_paths: vec![],
            };
            let json = seiza_stack_snapshot_report_json(&snapshot, ptr::null(), &mut error);
            assert!(error.is_null());
            assert!(!json.is_null());
            let report: serde_json::Value =
                serde_json::from_str(CStr::from_ptr(json).to_str().unwrap()).unwrap();
            assert_eq!(report["supportMap"]["quantity"], "accepted_observations");
            assert_eq!(report["finalSamples"][0]["integratedSamples"], 1);
            for level in ["none", "cheap", "rich"] {
                let request = CString::new(
                    serde_json::json!({"report":report,"level":level,"inputs":["missing.fits"]})
                        .to_string(),
                )
                .unwrap();
                let prepared = seiza_prepare_stack_report_json(request.as_ptr(), &mut error);
                assert!(error.is_null());
                assert!(!prepared.is_null());
                let value: serde_json::Value =
                    serde_json::from_str(CStr::from_ptr(prepared).to_str().unwrap()).unwrap();
                if level == "none" {
                    assert!(value.is_null());
                } else {
                    assert_eq!(value["supportMap"], report["supportMap"]);
                    assert_eq!(value["provenance"]["reporting"]["level"], level);
                    if level == "rich" {
                        assert_eq!(
                            value["provenance"]["reporting"]["analysis"]["frames"][0]["measurementStatus"],
                            "failed"
                        );
                    }
                }
                seiza_string_free(prepared);
            }

            let html = seiza_stack_report_html(json, &mut error);
            assert!(error.is_null());
            assert!(!html.is_null());
            assert!(
                CStr::from_ptr(html)
                    .to_str()
                    .unwrap()
                    .contains("Completed stack")
            );
            seiza_string_free(html);
            let collection = CString::new(serde_json::json!({"schemaVersion":1,"title":"SHO", "stacks":[{"label":"S","report":report}]}).to_string()).unwrap();
            let html = seiza_stack_collection_html(collection.as_ptr(), &mut error);
            assert!(error.is_null());
            assert!(!html.is_null());
            assert!(CStr::from_ptr(html).to_str().unwrap().contains("SHO"));
            seiza_string_free(html);
            assert!(seiza_stack_collection_html(ptr::null(), &mut error).is_null());
            assert!(!error.is_null());
            seiza_string_free(error);
            seiza_string_free(json);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn diagnostics_return_signed_residuals() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("light.fit");
        let bias = dir.path().join("bias.fit");
        let dark = dir.path().join("dark.fit");
        for (file, value) in [(&path, 6.), (&bias, 5.), (&dark, 9.)] {
            seiza_image_io::save_f32(
                file,
                8,
                8,
                seiza_fits::F32ImageData::Mono(&[value; 64]),
                &Default::default(),
            )
            .unwrap();
        }
        let request = CString::new(
            serde_json::json!({"path":path,"bias":bias,"dark":dark,
                "exposureSeconds":10.,"darkExposureSeconds":20.})
            .to_string(),
        )
        .unwrap();
        unsafe {
            let mut error = ptr::null_mut();
            let result = seiza_calibration_diagnostics_json(request.as_ptr(), &mut error);
            assert!(error.is_null() && !result.is_null());
            let report: serde_json::Value =
                serde_json::from_slice(CStr::from_ptr(result).to_bytes()).unwrap();
            seiza_string_free(result);
            assert_eq!(report["sampleCount"], 64);
            assert_eq!(report["correctedMedian"], -1.);
            assert_eq!(report["darkScale"], 0.5);
            assert_eq!(report["negativeFraction"], 1.);
        }
    }

    #[test]
    fn reusable_diagnostics_do_not_reopen_masters() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("light.fit");
        let bias = dir.path().join("bias.fit");
        for (file, value) in [(&path, 4.), (&bias, 5.)] {
            seiza_image_io::save_f32(
                file,
                8,
                8,
                seiza_fits::F32ImageData::Mono(&[value; 64]),
                &Default::default(),
            )
            .unwrap();
        }
        let paths = CString::new(serde_json::json!({"bias":bias}).to_string()).unwrap();
        let light = CString::new(serde_json::json!({"path":path,"exposureSeconds":15}).to_string())
            .unwrap();
        unsafe {
            let mut error = ptr::null_mut();
            let masters = seiza_calibration_masters_open_json(paths.as_ptr(), &mut error);
            assert!(!masters.is_null() && error.is_null());
            std::fs::remove_file(bias).unwrap();
            for handle in [ptr::null(), masters.cast_const()] {
                let result =
                    seiza_calibration_masters_diagnostics_json(handle, c"{}".as_ptr(), &mut error);
                assert!(result.is_null() && !error.is_null());
                seiza_string_free(error);
            }
            for _ in 0..2 {
                let result =
                    seiza_calibration_masters_diagnostics_json(masters, light.as_ptr(), &mut error);
                assert!(!result.is_null() && error.is_null());
                let report: serde_json::Value =
                    serde_json::from_slice(CStr::from_ptr(result).to_bytes()).unwrap();
                seiza_string_free(result);
                assert_eq!(report["correctedMedian"], -1.);
            }
            seiza_calibration_masters_free(masters);
            seiza_calibration_masters_free(ptr::null_mut());
        }
    }

    #[test]
    fn light_quality_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dark_field.fits");
        let headers = [
            seiza_fits::WriteHeaderCard::new("RA", seiza_fits::HeaderValue::Float(80.)),
            seiza_fits::WriteHeaderCard::new("DEC", seiza_fits::HeaderValue::Float(30.)),
        ];
        seiza_image_io::save_f32(
            &path,
            80,
            80,
            seiza_fits::F32ImageData::Mono(&vec![600.; 6400]),
            &seiza_image_io::SaveOptions {
                headers: &headers,
                ..Default::default()
            },
        )
        .unwrap();
        unsafe {
            let mut error = ptr::null_mut();
            let request = CString::new(
                serde_json::json!({"path":path,"options":{"filter":"H_a","exposureS":300.0,"normalizedFullScale":65535.0,
                    "backgroundCalibration":{"bias":"bias.fit","flat":"flat.fit","fixedCamera":true}}})
                    .to_string(),
            )
            .unwrap();
            let json = seiza_measure_light_quality_json(request.as_ptr(), &mut error);
            assert!(error.is_null() && !json.is_null());
            let m: serde_json::Value =
                serde_json::from_str(CStr::from_ptr(json).to_str().unwrap()).unwrap();
            seiza_string_free(json);
            assert_eq!(m["channel"], "H_a");
            assert_eq!(m["seconds"], 300.);
            assert!(m["metrics"]["centerDrop"].is_number());
            // A pointing without a WCS cannot supply a registered grid.
            assert!(m.get("calibratedGrid").is_none());
            assert_eq!(m["field"]["ra"], 80.);
            let mut other = m.clone();
            other["field"]["ra"] = serde_json::json!(96.);
            let batch = CString::new(serde_json::json!([m, other]).to_string()).unwrap();
            let json = seiza_classify_light_quality_json(batch.as_ptr(), &mut error);
            assert!(error.is_null() && !json.is_null());
            let report: serde_json::Value =
                serde_json::from_str(CStr::from_ptr(json).to_str().unwrap()).unwrap();
            seiza_string_free(json);
            assert_eq!(report[0]["status"], "Review");
            assert_eq!(report[0]["flags"][0], "stars");
            assert_eq!(report[0]["peers"], 1);
            assert_eq!(report[1]["peers"], 1);
            let invalid = seiza_classify_light_quality_json(request.as_ptr(), &mut error);
            assert!(invalid.is_null() && !error.is_null());
            seiza_string_free(error);
        }
    }
    #[test]
    fn screening_reports_each_light_and_hears_progress_and_cancel() {
        unsafe extern "C" fn count(completed: usize, total: usize, context: *mut c_void) {
            unsafe { (*context.cast::<Vec<(usize, usize)>>()).push((completed, total)) };
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("light.fits");
        seiza_image_io::save_f32(
            &path,
            80,
            80,
            seiza_fits::F32ImageData::Mono(&vec![600.; 6400]),
            &Default::default(),
        )
        .unwrap();
        let missing = dir.path().join("missing.fits");
        let request = CString::new(
            serde_json::json!({"paths": [path, missing], "groups": ["a", "b"]}).to_string(),
        )
        .unwrap();
        let mut heard: Vec<(usize, usize)> = Vec::new();
        let context = ptr::from_mut(&mut heard).cast::<c_void>();
        unsafe {
            let mut error = ptr::null_mut();
            let invalid = cr#"{"paths":["a.fit"],"groups":[]}"#;
            let json = seiza_screen_lights_json(
                invalid.as_ptr(),
                ptr::null(),
                None,
                ptr::null_mut(),
                &mut error,
            );
            assert!(json.is_null());
            assert!(
                CStr::from_ptr(error)
                    .to_str()
                    .unwrap()
                    .contains("one group per path")
            );
            seiza_string_free(error);

            let json = seiza_screen_lights_json(
                request.as_ptr(),
                ptr::null(),
                Some(count),
                context,
                &mut error,
            );
            assert!(error.is_null() && !json.is_null());
            let report: serde_json::Value =
                serde_json::from_str(CStr::from_ptr(json).to_str().unwrap()).unwrap();
            seiza_string_free(json);
            assert!(report[0]["problem"].as_str().unwrap().contains("16-bit"));
            assert!(report[0]["shadowContrast"].is_null());
            assert!(report[1]["problem"].is_string());
            assert_eq!(heard, [(1, 2), (2, 2)]);

            let cancel = seiza_cancel_signal_create();
            seiza_cancel_signal_cancel(cancel);
            let json = seiza_screen_lights_json(
                request.as_ptr(),
                cancel,
                None,
                ptr::null_mut(),
                &mut error,
            );
            assert!(json.is_null());
            assert_eq!(CStr::from_ptr(error).to_str().unwrap(), "cancelled");
            seiza_string_free(error);
            seiza_cancel_signal_free(cancel);
        }
    }
    #[test]
    fn key_translation_roundtrips_without_touching_values() {
        let v = serde_json::json!({"schema_version":1,"frames":[{"capture_time":"A_B", "path":"my_file.FITS", "median_star_snr":12.0}]});
        assert_eq!(keys(v.clone(), true)["frames"][0]["medianStarSnr"], 12.0);
        assert_eq!(keys(keys(v.clone(), true), false), v);
    }
    #[test]
    fn osc_entry_point_preserves_component_geometry_and_camel_case() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("osc.fits");
        let headers = [seiza_fits::WriteHeaderCard::new(
            "BAYERPAT",
            seiza_fits::HeaderValue::String("RGGB".into()),
        )];
        seiza_image_io::save_f32(
            &path,
            80,
            80,
            seiza_fits::F32ImageData::Mono(&vec![1000.; 6400]),
            &seiza_image_io::SaveOptions {
                headers: &headers,
                ..Default::default()
            },
        )
        .unwrap();
        unsafe {
            let mut error = ptr::null_mut();
            let request =
                CString::new(serde_json::json!({"inputs":[path],"metricsOnly":true}).to_string())
                    .unwrap();
            let json = seiza_analyze_project_json(request.as_ptr(), &mut error);
            assert!(error.is_null());
            assert!(!json.is_null());
            let value: serde_json::Value =
                serde_json::from_str(CStr::from_ptr(json).to_str().unwrap()).unwrap();
            assert_eq!(value["schemaVersion"], 3);
            assert_eq!(value["frames"].as_array().unwrap().len(), 4);
            assert_eq!(value["frames"][0]["sampling"]["component"], "R");
            assert_eq!(value["frames"][0]["sampling"]["spacingPixels"], 2);
            assert_eq!(
                value["frames"][0]["sampling"]["storageBayerPattern"],
                "RGGB"
            );
            assert_eq!(value["groups"][0]["imageKind"], "cfa");
            let html = seiza_analysis_html(json, &mut error);
            assert!(error.is_null());
            assert!(!html.is_null());
            seiza_string_free(html);
            seiza_string_free(json);
        }
    }
    #[test]
    fn entry_point_reports_invalid_options_and_missing_frame() {
        unsafe {
            let mut error = ptr::null_mut();
            let bad = CString::new(r#"{"inputs":[],"samples":0}"#).unwrap();
            assert!(seiza_analyze_project_json(bad.as_ptr(), &mut error).is_null());
            assert!(!error.is_null());
            seiza_string_free(error);
            let request =
                CString::new(r#"{"inputs":["does-not-exist.fits"],"metricsOnly":true}"#).unwrap();
            let json = seiza_analyze_project_json(request.as_ptr(), &mut error);
            assert!(error.is_null());
            assert!(!json.is_null());
            let value: serde_json::Value =
                serde_json::from_str(CStr::from_ptr(json).to_str().unwrap()).unwrap();
            assert_eq!(value["schemaVersion"], 3);
            assert_eq!(value["frames"][0]["measurementStatus"], "failed");
            assert_eq!(value["frames"][0]["depthStatus"], "not_requested");
            assert_eq!(value["timings"]["registrationSeconds"], 0.0);
            let html = seiza_analysis_html(json, &mut error);
            assert!(!html.is_null());
            assert!(error.is_null());
            seiza_string_free(html);
            seiza_string_free(json);
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct StackReportRequest {
    #[serde(default)]
    report: Option<serde_json::Value>,
    level: String,
    #[serde(default)]
    inputs: Vec<PathBuf>,
}
/// Select none, cheap retained diagnostics, or rich source analysis. Request:
/// {report: optional camelCase stack report, level: string, inputs: source paths}.
/// Returns owned camelCase JSON (JSON null for none), freed with seiza_string_free.
/// Rich reads inputs again; it never changes the completed stack.
/// # Safety
/// request_json must be NUL-terminated UTF-8; error_out null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_prepare_stack_report_json(
    request_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let request: StackReportRequest = parse_request(request_json, "stack report options")?;
        let report = request
            .report
            .map(|r| serde_json::from_value(keys(r, false)))
            .transpose()
            .map_err(|e| e.to_string())?;
        let result = seiza_analysis::prepare_stack_report(report, &request.level, &request.inputs)
            .map_err(|e| e.to_string())?;
        owned_json(&keys(
            serde_json::to_value(result).map_err(|e| e.to_string())?,
            true,
        ))
    })
    .unwrap_or(ptr::null_mut())
}
