//! Session-aware file planning; numerical preparation stays in the stacker.
use super::*;

type SessionInputs = (
    Vec<PathBuf>,
    Vec<seiza_stacking::FileCalibrationSession>,
    Vec<usize>,
);

fn read_sessions(
    paths_json: *const c_char,
    sessions_json: *const c_char,
    assignments_json: *const c_char,
) -> Result<SessionInputs, String> {
    let paths: Vec<PathBuf> = serde_json::from_str(&required_str(paths_json, "light paths")?)
        .map_err(|e| format!("invalid light paths: {e}"))?;
    let value: serde_json::Value =
        serde_json::from_str(&required_str(sessions_json, "calibration sessions")?)
            .map_err(|e| format!("invalid calibration sessions: {e}"))?;
    let sessions: Vec<seiza_stacking::FileCalibrationSession> =
        serde_json::from_value(crate::flat_groups::field_names(value, false))
            .map_err(|e| format!("invalid calibration sessions: {e}"))?;
    let assignments: Vec<usize> =
        serde_json::from_str(&required_str(assignments_json, "calibration assignments")?)
            .map_err(|e| format!("invalid calibration assignments: {e}"))?;
    Ok((paths, sessions, assignments))
}

/// Each session may set lightExposureSeconds to replace the exposure of
/// its assigned lights during planning, stacking and replay.
/// Open an ordinary fixed-size stack. The first light is integrated using its
/// assigned calibration. Push the remaining lights. Paths, sessions and
/// assignment arrays have the same format as the expanded session opener.
///
/// # Safety
/// The three required JSON pointers must name NUL-terminated UTF-8 strings.
/// `options_json` may be null. A non-null `error_out` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_live_stacker_open_fits_sessions(
    paths_json: *const c_char,
    sessions_json: *const c_char,
    assignments_json: *const c_char,
    options_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut SeizaLiveStacker {
    clear_error(error_out);
    ffi_result(error_out, || {
        let (paths, sessions, assignments) =
            read_sessions(paths_json, sessions_json, assignments_json)?;
        let stacker = LiveStacker::open_fits_sessions(
            &paths,
            &sessions,
            &assignments,
            stack_options(options_json)?,
        )
        .map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(SeizaLiveStacker { stacker })))
    })
    .unwrap_or(ptr::null_mut())
}

/// Plan an empty expanded stack with per-light calibration sessions.
/// `paths_json` is an array of original file paths, `assignments_json` an
/// equally long array of session indices, and `sessions_json` an array of
/// `{bias, dark, flat, darkExposureSeconds, pedestal, skyFlatPedestalAdu, normalizedFullScale,
/// tolerances}` records (paths may
/// be omitted/null). Tolerances use camelCase and include the lightRotation
/// basis. Omitted tolerances use the native defaults. Set skyFlatPedestalAdu with a calibrated mono flat to subtract
/// detector sky illumination. It is the residual pedestal, zero after bias
/// or dark subtraction. Omit it for normal flat division.
///
/// Assignments apply automatically when pushing these files, including after
/// context restore. Manual master/gate changes and anonymous pixel pushes
/// are refused. Pipelines process assigned inputs in order with one active
/// master set. Sources and historical masters remain protected from output
/// overwrite and are checked for changes before use/replay. The canvas limit,
/// cancellation, ownership and options follow the ordinary expanded opener.
///
/// # Safety
/// The three required JSON pointers must name NUL-terminated UTF-8 strings.
/// `options_json` may be null. `cancel` must be null or a live cancel signal.
/// When non-null, `error_out` must point to writable storage for one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_live_stacker_open_fits_expanding_sessions(
    paths_json: *const c_char,
    sessions_json: *const c_char,
    assignments_json: *const c_char,
    options_json: *const c_char,
    max_canvas_megasamples: usize,
    cancel: *const SeizaCancelSignal,
    error_out: *mut *mut c_char,
) -> *mut SeizaLiveStacker {
    clear_error(error_out);
    ffi_result(error_out, || {
        let (paths, sessions, assignments) =
            read_sessions(paths_json, sessions_json, assignments_json)?;
        let samples = (if max_canvas_megasamples == 0 {
            256
        } else {
            max_canvas_megasamples
        })
        .checked_mul(1_000_000)
        .ok_or("canvas limit is too large")?;
        let options = expanding_stack_options(options_json)?;
        let cancel = unsafe { cancel.as_ref() };
        let stacker = LiveStacker::open_fits_expanding_sessions(
            &paths,
            &sessions,
            &assignments,
            options,
            samples,
            |_, _, _, _| {
                if cancel.is_some_and(|s| s.cancelled.load(Ordering::Relaxed)) {
                    seiza_stacking::Continue::No
                } else {
                    seiza_stacking::Continue::Yes
                }
            },
        )
        .map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(SeizaLiveStacker { stacker })))
    })
    .unwrap_or(ptr::null_mut())
}

/// Open an empty stack aligned to `reference_image_path`, with per-light
/// calibration sessions, as
/// [`seiza_live_stacker_open_fits_with_reference_image`] opens one with a
/// single set of masters. `paths_json`, `sessions_json` and
/// `assignments_json` are those of
/// [`seiza_live_stacker_open_fits_expanding_sessions`];
/// `channel_reference` is the zero-based index of the light, among
/// `paths_json`, that is calibrated by its own session and sets
/// normalization and noise weighting. `options_json` is that of
/// [`seiza_live_stacker_open_fits`].
///
/// Push the lights, the channel reference among them when it belongs to
/// this stack. Stacks that share the reference image, the channel reference
/// and its session put their lights on one grid, scale and weight, however
/// the other lights are divided among them: distributed stacking stacks one
/// session each this way.
///
/// # Safety
/// The four required pointers must name NUL-terminated UTF-8 strings.
/// `options_json` may be null. When non-null, `error_out` must point to
/// writable storage for one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_live_stacker_open_fits_sessions_with_reference_image(
    reference_image_path: *const c_char,
    paths_json: *const c_char,
    sessions_json: *const c_char,
    assignments_json: *const c_char,
    channel_reference: usize,
    options_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut SeizaLiveStacker {
    clear_error(error_out);
    ffi_result(error_out, || {
        let reference_image_path =
            required_path(reference_image_path, "stack reference image path")?;
        let (paths, sessions, assignments) =
            read_sessions(paths_json, sessions_json, assignments_json)?;
        let stacker = LiveStacker::open_fits_sessions_with_reference_image(
            &reference_image_path,
            &paths,
            &sessions,
            &assignments,
            channel_reference,
            stack_options(options_json)?,
        )
        .map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(SeizaLiveStacker { stacker })))
    })
    .unwrap_or(ptr::null_mut())
}

/// Assign the lights `paths_json` names, a JSON array of paths, to session
/// `session` (a zero-based index into the stack's sessions) of a stack
/// opened with calibration sessions, as a session still being shot gains
/// frames, so they can be pushed. A light already assigned to that session
/// is kept; one assigned to another session, or that is a master's file, is
/// refused, and nothing is assigned. Works on a stack reopened from its
/// context. The configuration fingerprint changes with the plan.
///
/// # Safety
/// `stacker` must be a live `SeizaLiveStacker` pointer and `paths_json` a
/// NUL-terminated UTF-8 string. When non-null, `error_out` must point to
/// writable storage for one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seiza_live_stacker_add_session_lights(
    stacker: *mut SeizaLiveStacker,
    paths_json: *const c_char,
    session: usize,
    error_out: *mut *mut c_char,
) -> bool {
    clear_error(error_out);
    ffi_result(error_out, || {
        let stacker = unsafe { required_live_stacker_mut(stacker)? };
        let paths: Vec<PathBuf> = serde_json::from_str(&required_str(paths_json, "light paths")?)
            .map_err(|e| format!("invalid light paths: {e}"))?;
        stacker
            .stacker
            .add_session_lights(&paths, session)
            .map_err(|e| e.to_string())
    })
    .is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use seiza_fits::HeaderValue;

    #[test]
    fn assigned_calibration_and_gate_survive_the_c_api_and_context() {
        assigned_recipe(false);
        assigned_recipe(true);
    }

    /// Two sessions for `paths`, alternating, each with a bias of its own,
    /// at 500 and 1500, added to its lights, or, `fitted`, a flat and that
    /// pedestal. The second session measures its light rotation.
    fn recipes(root: &std::path::Path, paths: &[String], fitted: bool) -> Vec<serde_json::Value> {
        let mut sessions = Vec::new();
        for index in 0..2 {
            let level = if index == 0 { 500.0 } else { 1500.0 };
            let master = root.join(format!("bias-{index}.fits"));
            let shape = seiza_stacking::FitsFrame::open(&paths[0]).unwrap().image;
            let bias = LinearImage::new(
                shape.width,
                shape.height,
                1,
                vec![level; shape.width * shape.height],
            )
            .unwrap();
            let headers = vec![("GAIN".into(), HeaderValue::Integer(100 + index * 100))];
            seiza_stacking::write_processed_image_fits_f32(&master, &bias, &headers, &[]).unwrap();
            for path in paths
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 2 == index as usize)
                .map(|(_, p)| p)
            {
                let mut raw = seiza_stacking::FitsFrame::open(path).unwrap();
                for sample in &mut raw.image.data {
                    *sample += level;
                }
                seiza_stacking::write_processed_image_fits_f32(path, &raw.image, &headers, &[])
                    .unwrap();
            }
            let rotation = if index == 1 {
                serde_json::json!({"basis":"measured","degrees":90.0})
            } else {
                serde_json::json!({"basis":"recorded"})
            };
            let mut recipe = if fitted {
                let flat = root.join(format!("flat-{index}.fits"));
                let mut normalized = bias.clone();
                normalized.data.fill(1.0);
                seiza_stacking::write_processed_image_fits_f32(
                    &flat,
                    &normalized,
                    &headers,
                    &[seiza_fits::WriteHeaderCard::new(
                        "FLATNORM",
                        HeaderValue::Logical(true),
                    )],
                )
                .unwrap();
                serde_json::json!({"flat":flat,"pedestal":level,"normalizedFullScale":65535})
            } else {
                serde_json::json!({"bias":master})
            };
            recipe["tolerances"] = serde_json::json!({"lightRotation":rotation});
            sessions.push(recipe);
        }
        sessions
    }

    fn assigned_recipe(fitted: bool) {
        let root = tempfile::tempdir().unwrap();
        let paths = crate::tests::overlapping_panels(root.path());
        let mut sessions = recipes(root.path(), &paths, fitted);
        sessions[0]["lightExposureSeconds"] = serde_json::json!(30.);
        sessions[1]["lightExposureSeconds"] = serde_json::json!(10.);
        let paths_json = CString::new(serde_json::to_string(&paths).unwrap()).unwrap();
        let sessions_json = CString::new(serde_json::to_string(&sessions).unwrap()).unwrap();
        let options=c"{\"normalization\":{\"mode\":\"none\"},\"rejection\":{\"mode\":\"none\"},\"acceptance\":{\"minimum_overlap_fraction\":0.1}}";
        let mut error = ptr::null_mut();
        let mut handle = unsafe {
            seiza_live_stacker_open_fits_expanding_sessions(
                paths_json.as_ptr(),
                sessions_json.as_ptr(),
                c"[0,1,0]".as_ptr(),
                options.as_ptr(),
                256,
                ptr::null(),
                &mut error,
            )
        };
        assert!(
            !handle.is_null(),
            "{:?}",
            if error.is_null() {
                None
            } else {
                Some(unsafe { CStr::from_ptr(error) })
            }
        );
        assert!(error.is_null());
        assert_eq!(unsafe { seiza_live_stacker_accepted_frames(handle) }, 0);
        for (index, path) in paths.iter().enumerate() {
            let path = CString::new(path.as_str()).unwrap();
            let output =
                unsafe { seiza_live_stacker_push_fits_json(handle, path.as_ptr(), &mut error) };
            assert!(error.is_null());
            let result: serde_json::Value =
                serde_json::from_str(unsafe { CStr::from_ptr(output) }.to_str().unwrap()).unwrap();
            unsafe {
                seiza_string_free(output);
            }
            assert_eq!(result["accepted"], true, "{result}");
            let gate = unsafe { &*handle }.stacker.match_tolerances();
            assert_eq!(
                gate.light_rotation,
                if index == 1 {
                    seiza_calibration::LightRotation::Measured { degrees: 90.0 }
                } else {
                    seiza_calibration::LightRotation::Recorded
                }
            );
            if index == 1 {
                let context =
                    CString::new(root.path().join("resume.stack").to_str().unwrap()).unwrap();
                assert!(unsafe {
                    seiza_live_stacker_save_context(handle, context.as_ptr(), &mut error)
                });
                unsafe {
                    seiza_live_stacker_free(handle);
                }
                handle = unsafe { seiza_live_stacker_open_context(context.as_ptr(), &mut error) };
                assert!(!handle.is_null());
                assert!(error.is_null());
            }
        }
        assert_eq!(unsafe { seiza_live_stacker_accepted_frames(handle) }, 3);
        let snapshot = unsafe { &*handle }.stacker.snapshot().unwrap();
        assert_eq!(snapshot.acquisition.total_exposure_seconds, Some(70.));
        unsafe {
            seiza_live_stacker_free(handle);
        }
    }

    /// A stack of one session's lights, on a reference calibrated by
    /// another's, takes its lights under their own recipe.
    #[test]
    fn a_session_stack_on_a_shared_reference_opens_through_the_c_api() {
        let root = tempfile::tempdir().unwrap();
        let paths = crate::tests::overlapping_panels(root.path());
        let mut sessions = recipes(root.path(), &paths, false);
        // The second panel has a bias and an independently supplied sky flat.
        let donor = root.path().join("donor.fits");
        let mut response = seiza_stacking::FitsFrame::open(&paths[1]).unwrap().image;
        for row in response.data.chunks_exact_mut(response.width) {
            for (x, sample) in row.iter_mut().enumerate() {
                *sample = 0.8 + 0.4 * x as f32 / response.width as f32;
            }
        }
        seiza_stacking::write_processed_image_fits_f32(
            &donor,
            &response,
            &[],
            &[seiza_fits::WriteHeaderCard::new(
                "FLATNORM",
                HeaderValue::Logical(true),
            )],
        )
        .unwrap();
        sessions[1]["flat"] = serde_json::json!(donor);
        sessions[1]["skyFlatPedestalAdu"] = serde_json::json!(0.0);
        let reference = CString::new(paths[0].as_str()).unwrap();
        let paths_json = CString::new(serde_json::to_string(&paths).unwrap()).unwrap();
        let sessions_json = CString::new(serde_json::to_string(&sessions).unwrap()).unwrap();
        // The panels overlap the reference's grid only in part.
        let options = c"{\"normalization\":{\"mode\":\"none\"},\"rejection\":{\"mode\":\"none\"},\"acceptance\":{\"minimum_overlap_fraction\":0.1,\"minimum_integrated_fraction\":0.1}}";
        // The ordinary opener integrates its first file immediately using
        // the assigned sky recipe, and accepts the next session on its grid.
        let ordered = [&paths[1], &paths[0]];
        let ordinary_paths = CString::new(serde_json::to_string(&ordered).unwrap()).unwrap();
        let mut error = ptr::null_mut();
        let ordinary = unsafe {
            seiza_live_stacker_open_fits_sessions(
                ordinary_paths.as_ptr(),
                sessions_json.as_ptr(),
                c"[1,0]".as_ptr(),
                options.as_ptr(),
                &mut error,
            )
        };
        assert!(!ordinary.is_null() && error.is_null());
        assert_eq!(unsafe { seiza_live_stacker_accepted_frames(ordinary) }, 1);
        let ctx = unsafe { &*ordinary }.stacker.report_context();
        assert_eq!(
            ctx.calibrations[ctx.frames[0].calibration_index as usize]["sky_flat_pedestal_adu"],
            0.0
        );
        let result =
            unsafe { seiza_live_stacker_push_fits_json(ordinary, reference.as_ptr(), &mut error) };
        assert!(!result.is_null() && error.is_null());
        assert_eq!(unsafe { seiza_live_stacker_accepted_frames(ordinary) }, 2);
        unsafe {
            seiza_string_free(result);
            seiza_live_stacker_free(ordinary);
        }
        let open = |channel_reference, error: &mut *mut c_char| unsafe {
            seiza_live_stacker_open_fits_sessions_with_reference_image(
                reference.as_ptr(),
                paths_json.as_ptr(),
                sessions_json.as_ptr(),
                c"[0,1,0]".as_ptr(),
                channel_reference,
                options.as_ptr(),
                error,
            )
        };
        let mut error = ptr::null_mut();
        let handle = open(0, &mut error);
        assert!(!handle.is_null() && error.is_null());
        assert_eq!(unsafe { seiza_live_stacker_accepted_frames(handle) }, 0);
        let light = CString::new(paths[1].as_str()).unwrap();
        let output =
            unsafe { seiza_live_stacker_push_fits_json(handle, light.as_ptr(), &mut error) };
        assert!(error.is_null());
        let result: serde_json::Value =
            serde_json::from_str(unsafe { CStr::from_ptr(output) }.to_str().unwrap()).unwrap();
        unsafe {
            seiza_string_free(output);
        }
        assert_eq!(result["accepted"], true, "{result}");
        assert_eq!(
            unsafe { &*handle }
                .stacker
                .match_tolerances()
                .light_rotation,
            seiza_calibration::LightRotation::Measured { degrees: 90.0 }
        );
        // Its bias of 1500 came off: the panel's sky is near zero.
        let snapshot = unsafe { &*handle }.stacker.snapshot().unwrap();
        let covered = snapshot
            .image
            .data
            .iter()
            .filter(|value| value.is_finite())
            .map(|&value| f64::from(value))
            .collect::<Vec<_>>();
        let mean = covered.iter().sum::<f64>() / covered.len() as f64;
        assert!(mean.abs() < 500.0, "{mean}");

        // The second session gains a light: once assigned, it is taken;
        // assigned to the first session too, it is refused.
        let gained = root.path().join("gained.fits");
        std::fs::copy(&paths[1], &gained).unwrap();
        let gained_json = CString::new(serde_json::to_string(&[&gained]).unwrap()).unwrap();
        let light = CString::new(gained.to_str().unwrap()).unwrap();
        let refused =
            unsafe { seiza_live_stacker_push_fits_json(handle, light.as_ptr(), &mut error) };
        assert!(refused.is_null() && !error.is_null());
        unsafe {
            seiza_string_free(error);
        }
        assert!(unsafe {
            seiza_live_stacker_add_session_lights(handle, gained_json.as_ptr(), 1, &mut error)
        });
        assert!(error.is_null());
        assert!(!unsafe {
            seiza_live_stacker_add_session_lights(handle, gained_json.as_ptr(), 0, &mut error)
        });
        assert!(!error.is_null());
        unsafe {
            seiza_string_free(error);
        }
        error = ptr::null_mut();
        let output =
            unsafe { seiza_live_stacker_push_fits_json(handle, light.as_ptr(), &mut error) };
        assert!(error.is_null() && !output.is_null());
        unsafe {
            seiza_string_free(output);
            seiza_live_stacker_free(handle);
        }

        let missing = open(paths.len(), &mut error);
        assert!(missing.is_null() && !error.is_null());
        unsafe {
            seiza_string_free(error);
        }
    }
}
