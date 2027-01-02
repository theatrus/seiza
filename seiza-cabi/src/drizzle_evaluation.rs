//! The C calls over `seiza_stacking`'s drizzle evaluation: where a stack's
//! frames sample the reference grid, what an evaluation would hold, and
//! several drizzle settings over several regions from one integration.

use super::*;
use seiza_stacking::{
    BatchStackOptions, BatchStackPass, BayerLayout, DrizzleEvaluationPlan, DrizzleGeometryOptions,
    DrizzleKernel, DrizzleOptions, DrizzleSource, DrizzleSourceFrame,
};

/// One frame of a drizzle, without its pixels.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DrizzleFrameRequest {
    mapping: RegisteredFrameMapping,
    width: usize,
    height: usize,
    #[serde(default)]
    layout: Option<DrizzleBayerRequest>,
}

/// A source's colour filter array, as its file gives it.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DrizzleBayerRequest {
    pattern: String,
    #[serde(default)]
    x_offset: usize,
    #[serde(default)]
    y_offset: usize,
}

/// One drizzle setting to try.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DrizzleCandidateRequest {
    #[serde(default = "one")]
    scale: u32,
    #[serde(default)]
    drop_shrink: Option<f32>,
}

/// What [`seiza_stack_evaluate_drizzle_candidates_json`] and
/// [`seiza_stack_estimate_drizzle_evaluation_memory_json`] take.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DrizzleEvaluationRequest {
    #[serde(default)]
    inputs: Vec<String>,
    #[serde(default)]
    sources: Vec<String>,
    frames: Vec<DrizzleFrameRequest>,
    candidates: Vec<DrizzleCandidateRequest>,
    #[serde(default)]
    regions: Vec<ReferenceRegion>,
    #[serde(default)]
    memory_budget_bytes: Option<u64>,
    #[serde(default)]
    kernel: Option<String>,
    #[serde(default)]
    rejection: MasterRejectionRequest,
    #[serde(default)]
    minimum_sigma: Option<f32>,
    #[serde(default)]
    frame_weights: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    mosaic_panels: Option<Vec<u32>>,
    #[serde(default)]
    correct_mosaic_gradient: bool,
    #[serde(default)]
    scratch_directory: Option<String>,
    #[serde(default)]
    gpu: seiza_stacking::GpuOptions,
}

/// What [`seiza_stack_analyze_drizzle_geometry_json`] takes.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DrizzleGeometryRequest {
    frames: Vec<DrizzleFrameRequest>,
    #[serde(default)]
    candidates: Vec<DrizzleCandidateRequest>,
    #[serde(default)]
    regions: Vec<ReferenceRegion>,
    #[serde(default)]
    memory_budget_bytes: Option<u64>,
    #[serde(default)]
    kernel: Option<String>,
    #[serde(default)]
    frame_weights: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    fwhm_pixels: Option<Vec<Option<f64>>>,
    #[serde(default)]
    registration_rms_pixels: Option<Vec<Option<f64>>>,
    #[serde(default)]
    sampled_tiles: Option<usize>,
}

/// Results of one evaluation, each held until it is taken. Release it with
/// [`seiza_drizzle_evaluation_free`].
pub struct SeizaDrizzleEvaluation {
    /// How many regions each candidate has a result for.
    regions: usize,
    /// Candidates in request order, each one's regions in request order.
    results: Vec<Option<SeizaDrizzleResult>>,
}

/// Refuse a kernel the core does not drizzle; none named is square.
fn check_kernel(kernel: Option<&str>) -> Result<(), String> {
    kernel
        .map_or(Ok(DrizzleKernel::default()), str::parse)
        .map(|_| ())
        .map_err(stacking_message)
}

/// The frames as a plan describes them.
fn source_frames(frames: &[DrizzleFrameRequest]) -> Result<Vec<DrizzleSourceFrame<'_>>, String> {
    frames
        .iter()
        .enumerate()
        .map(|(index, frame)| {
            let layout = frame
                .layout
                .as_ref()
                .map(|layout| {
                    Ok::<_, String>(BayerLayout {
                        pattern: layout
                            .pattern
                            .parse()
                            .map_err(|error| format!("frame {index}: {error}"))?,
                        x_offset: layout.x_offset,
                        y_offset: layout.y_offset,
                    })
                })
                .transpose()?;
            Ok(DrizzleSourceFrame {
                mapping: &frame.mapping,
                width: frame.width,
                height: frame.height,
                layout,
            })
        })
        .collect()
}

/// The candidates as a plan takes them.
fn drizzle_options(candidates: &[DrizzleCandidateRequest]) -> Vec<DrizzleOptions> {
    candidates
        .iter()
        .map(|candidate| DrizzleOptions {
            scale: candidate.scale,
            drop_shrink: candidate.drop_shrink,
        })
        .collect()
}

/// `signal` as the core's, when one was given.
fn cancel_signal(signal: *const SeizaCancelSignal) -> Option<CancelSignal> {
    unsafe { signal.as_ref() }.map(|signal| CancelSignal::from(Arc::clone(&signal.cancelled)))
}

impl DrizzleEvaluationRequest {
    /// The integration's options, as [`RegisteredDrizzleRequest`] gives them.
    fn stack_options(&self, cancel: Option<CancelSignal>) -> BatchStackOptions {
        let defaults = BatchStackOptions::default();
        BatchStackOptions {
            rejection: MasterRejectionOptions {
                low_sigma: self.rejection.low_sigma,
                high_sigma: self.rejection.high_sigma,
            },
            minimum_sigma: self.minimum_sigma.unwrap_or(defaults.minimum_sigma),
            cancel,
            frame_weights: self.frame_weights.clone(),
            mosaic_panels: self.mosaic_panels.clone(),
            correct_mosaic_gradient: self.correct_mosaic_gradient,
            scratch_directory: self.scratch_directory.as_ref().map(PathBuf::from),
            gpu: self.gpu,
            ..defaults
        }
    }
}

/// A core answer as the C ABI's JSON: camelCase keys, and the version of
/// their layout.
fn answer(value: &impl Serialize) -> Result<Value, String> {
    let value = serde_json::to_value(value).map_err(|error| error.to_string())?;
    let mut value = library::field_names(value, true);
    value["schemaVersion"] = 1.into();
    Ok(value)
}

#[unsafe(no_mangle)]
/// Where registered frames' pixels fall on the reference grid, and the
/// weight each drizzle setting would give each output pixel, from the
/// mappings alone: no file is read and no rejection is run, so bad pixels
/// and clipped samples lower a real drizzle's weights below these.
///
/// `request_json` holds `frames`, one object per frame with its `mapping`
/// (the core's versioned form, as
/// [`seiza_stack_integrate_and_drizzle_registered_json`] takes it), the
/// calibrated source's `width` and `height` and, for a Bayer source, its
/// `layout` (`pattern`, such as `"RGGB"`, and optional `xOffset` and
/// `yOffset`). Optional: `candidates`, objects with `scale` (1 to 4, by
/// default 1) and `dropShrink` (by default 0.9 for monochrome and 1.0 for
/// Bayer sources), none giving the sampling alone; `regions`, rectangles of
/// the reference grid as `x`, `y`, `width` and `height`, none meaning the
/// whole grid; `frameWeights`, one weight per channel for each frame;
/// `fwhmPixels`, each frame's stellar FWHM in its own source pixels, and
/// `registrationRmsPixels`, its registration residual in reference pixels,
/// each null where unknown; `sampledTiles`, to weigh every 64-pixel output
/// tile the field's edge can run through and only that many of those a
/// frame's edge crosses inside it, and of the rest, which is far quicker
/// over a whole field; `memoryBudgetBytes`, over which the call
/// is refused before it allocates; and `kernel`, where only `"square"` is
/// drizzled and any other is refused.
///
/// Returns JSON: `referenceWidth`, `referenceHeight`, `channels` and
/// `regions`, in request order. Each region has `reachingFrames`, `phases`
/// per channel (`distinctPhases` at nine points, a `histogram` of where
/// pixel centres fall within a pixel), and `coverage` per candidate:
/// `totalTiles`, `evaluatedTiles` and, per channel, `zeroWeightFraction`
/// split into `interiorHoleFraction` and `boundaryHoleFraction`, each with
/// its standard error, and `weightMedian` and `weightLowerDecile`. A value
/// that was not given or cannot be had is null. Free the answer and
/// `*error_out` with [`seiza_string_free`]; on failure the answer is null
/// and `error_out` says why. `cancel` may be null.
///
/// # Safety
/// `request_json` must be a valid NUL-terminated string. `cancel` must be
/// null or a live `SeizaCancelSignal` pointer that outlives the call. When
/// non-null, `error_out` must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_stack_analyze_drizzle_geometry_json(
    request_json: *const c_char,
    cancel: *const SeizaCancelSignal,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let request: DrizzleGeometryRequest = parse_request(request_json, "drizzle geometry")?;
        check_kernel(request.kernel.as_deref())?;
        let geometry = seiza_stacking::analyze_drizzle_geometry(
            &DrizzleEvaluationPlan {
                frames: &source_frames(&request.frames)?,
                candidates: &drizzle_options(&request.candidates),
                regions: &request.regions,
                memory_budget_bytes: request.memory_budget_bytes,
            },
            &DrizzleGeometryOptions {
                frame_weights: request.frame_weights.as_deref(),
                fwhm_pixels: request.fwhm_pixels.as_deref(),
                registration_rms_pixels: request.registration_rms_pixels.as_deref(),
                sampled_tiles: request.sampled_tiles,
                cancel: cancel_signal(cancel),
            },
        )
        .map_err(stacking_message)?;
        owned_json(&answer(&geometry)?)
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// The memory [`seiza_stack_evaluate_drizzle_candidates_json`] would plan to
/// hold for the same request, without reading a file or allocating a result.
/// `inputs` and `sources` may be left out, and `memoryBudgetBytes` is not
/// applied.
///
/// Returns JSON in bytes: `baselineBytes`, `fateBytes`, `integrationBytes`,
/// `sourceBytes`, `mapBytes`, `accumulatorBytes`, `peakBytes` (the most held
/// at once, which a budget is compared with), `retainedBytes` (what the
/// results and the integration keep), `scratchDiskBytes`, and
/// `wholeFrameFallback`. Decoding the files is not counted, and takes up to
/// about one registered frame and one source more. Free it and `*error_out` with
/// [`seiza_string_free`]; on failure the answer is null and `error_out`
/// says why.
///
/// # Safety
/// `request_json` must be a valid NUL-terminated string. When non-null,
/// `error_out` must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_stack_estimate_drizzle_evaluation_memory_json(
    request_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    clear_error(error_out);
    ffi_result(error_out, || {
        let request: DrizzleEvaluationRequest = parse_request(request_json, "drizzle evaluation")?;
        check_kernel(request.kernel.as_deref())?;
        let memory = seiza_stacking::estimate_drizzle_evaluation_memory(
            &DrizzleEvaluationPlan {
                frames: &source_frames(&request.frames)?,
                candidates: &drizzle_options(&request.candidates),
                regions: &request.regions,
                memory_budget_bytes: request.memory_budget_bytes,
            },
            &request.stack_options(None),
        )
        .map_err(stacking_message)?;
        owned_json(&answer(&memory)?)
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
/// [`seiza_stack_integrate_and_drizzle_registered_json`] for several drizzle
/// settings at once, over the whole grid or parts of it: the frames are
/// integrated once and each calibrated source is read once, whatever the
/// number of candidates and regions.
///
/// `request_json` holds `inputs`, the registered frames' paths, and
/// `sources`, the same frames calibrated but neither debayered nor
/// resampled; `frames`, `candidates`, `regions`, `memoryBudgetBytes` and
/// `kernel` as for [`seiza_stack_analyze_drizzle_geometry_json`], with at
/// least one candidate; and the integration's optional `rejection`,
/// `minimumSigma`, `frameWeights`, `mosaicPanels`, `correctMosaicGradient`,
/// `scratchDirectory` and `gpu`, as for
/// [`seiza_stack_integrate_registered_json`]. Each source must have the size
/// and colour filter layout its frame gives.
///
/// A candidate over the whole grid is what the single call makes with those
/// settings, to the bit, and a region is the crop of that which starts at
/// output pixel `(scale * x, scale * y)`. Take each result from the returned
/// handle with [`seiza_drizzle_evaluation_take_result`], and free the handle
/// with [`seiza_drizzle_evaluation_free`].
///
/// When non-null, `*snapshot_out` takes the integration, on the whole grid;
/// [`seiza_stack_snapshot_crop`] gives the part beside a region. When
/// non-null, `*report_out` takes JSON: `frames` as the single call reports
/// them, `regions`, `candidates` with the drop sides each used, `report`
/// (files read and seconds spent) and `memory`, the estimate the call was
/// admitted under. Free each with its own `_free` function. `cancel`,
/// `progress` and `context` work as for the single call. A request over
/// `memoryBudgetBytes`, or for what Seiza does not drizzle, is refused
/// before a file is read. On failure the handle, snapshot and report are
/// null and `error_out` says why.
///
/// # Safety
/// As for [`seiza_stack_integrate_and_drizzle_registered_json`].
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn seiza_stack_evaluate_drizzle_candidates_json(
    request_json: *const c_char,
    cancel: *const SeizaCancelSignal,
    progress: SeizaStackReintegrateProgressCallback,
    context: *mut c_void,
    snapshot_out: *mut *mut SeizaStackSnapshot,
    report_out: *mut *mut c_char,
    error_out: *mut *mut c_char,
) -> *mut SeizaDrizzleEvaluation {
    clear_error(error_out);
    clear_error(report_out);
    if !snapshot_out.is_null() {
        unsafe { *snapshot_out = ptr::null_mut() };
    }
    // Raw pointers are not UnwindSafe; the callback runs on this thread and
    // the context's lifetime is the caller's promise.
    let context = context as usize;
    let snapshot_out = snapshot_out as usize;
    let report_out = report_out as usize;
    ffi_result(error_out, || {
        let request: DrizzleEvaluationRequest = parse_request(request_json, "drizzle evaluation")?;
        check_kernel(request.kernel.as_deref())?;
        let count = request.frames.len();
        if request.inputs.len() != count || request.sources.len() != count {
            return Err(format!(
                "{count} frames need as many inputs and sources, not {} and {}",
                request.inputs.len(),
                request.sources.len()
            ));
        }
        let paths: Vec<PathBuf> = request.inputs.iter().map(PathBuf::from).collect();
        let sources: Vec<PathBuf> = request.sources.iter().map(PathBuf::from).collect();
        let mut reference_headers = None;
        let mut acquisitions = vec![seiza_stacking::Acquisition::default(); count];
        let mut evaluation = seiza_stacking::evaluate_drizzle_candidates(
            &DrizzleEvaluationPlan {
                frames: &source_frames(&request.frames)?,
                candidates: &drizzle_options(&request.candidates),
                regions: &request.regions,
                memory_budget_bytes: request.memory_budget_bytes,
            },
            &request.stack_options(cancel_signal(cancel)),
            |index| {
                let frame = FitsFrame::open(&paths[index])?;
                acquisitions[index] = frame.acquisition();
                if reference_headers.is_none() && index == 0 {
                    reference_headers = Some(frame.headers);
                }
                Ok(frame.image)
            },
            |index| {
                let frame = FitsFrame::open(&sources[index])?;
                Ok(DrizzleSource {
                    image: frame.image,
                    layout: frame.bayer,
                    mapping: request.frames[index].mapping.clone(),
                })
            },
            |pass, index, count| {
                if let Some(callback) = progress {
                    let pass = match pass {
                        BatchStackPass::Estimate => 0,
                        BatchStackPass::Refine => 1,
                        BatchStackPass::Integrate => 2,
                    };
                    unsafe { callback(pass, index, count, context as *mut c_void) };
                }
            },
        )
        .map_err(stacking_message)?;
        evaluation.set_acquisition(seiza_stacking::Acquisition::combined(&acquisitions));

        let report_out = report_out as *mut *mut c_char;
        if !report_out.is_null() {
            let mut report = answer(&evaluation)?;
            let frames = request
                .inputs
                .iter()
                .zip(&evaluation.baseline.frames)
                .map(|(path, frame)| RegisteredFrameResponse {
                    path: path.clone(),
                    finite_samples: frame.finite_samples,
                    integrated_samples: frame.integrated_samples,
                })
                .collect::<Vec<_>>();
            report["frames"] = serde_json::to_value(frames).map_err(|error| error.to_string())?;
            let report = owned_json(&report)?;
            unsafe { *report_out = report };
        }

        let reference_headers = reference_headers.unwrap_or_default();
        let mut protected = paths;
        protected.extend(sources);
        let baseline = evaluation.baseline;
        let grid = ReferenceRegion {
            x: 0,
            y: 0,
            width: baseline.snapshot.image.width,
            height: baseline.snapshot.image.height,
        };
        let regions = evaluation.regions;
        let results = evaluation
            .candidates
            .into_iter()
            .flat_map(|candidate| candidate.results.into_iter().zip(&regions))
            .map(|(result, &region)| {
                Some(SeizaDrizzleResult {
                    // The integration counts each frame's samples over the
                    // whole grid, which is not what a part of it holds.
                    final_samples: (region == grid).then(|| baseline.frames.clone()),
                    result,
                    accepted_frames: baseline.snapshot.accepted_frames,
                    rejected_frames: baseline.snapshot.rejected_frames,
                    reference_headers: seiza_stacking::cropped_reference_headers(
                        &reference_headers,
                        region,
                    ),
                    input_paths: protected.clone(),
                })
            })
            .collect();
        let snapshot_out = snapshot_out as *mut *mut SeizaStackSnapshot;
        if !snapshot_out.is_null() {
            let snapshot = SeizaStackSnapshot {
                final_samples: Some(baseline.frames),
                snapshot: baseline.snapshot,
                reference_headers,
                input_paths: protected,
            };
            unsafe { *snapshot_out = Box::into_raw(Box::new(snapshot)) };
        }
        Ok(SeizaDrizzleEvaluation {
            regions: regions.len(),
            results,
        })
    })
    .map_or(ptr::null_mut(), |evaluation| {
        Box::into_raw(Box::new(evaluation))
    })
}

#[unsafe(no_mangle)]
/// Move candidate `candidate`'s result over region `region`, each counted
/// from 0 in request order, out of an evaluation. With no region named,
/// region 0 is the whole grid. The result is an ordinary
/// `SeizaDrizzleResult`, the caller's to free with
/// [`seiza_drizzle_result_free`]; a region's writes with its own part of the
/// reference's WCS. A result can be taken once: null, with `error_out`
/// saying why, when it was taken before or there is no such result.
///
/// # Safety
/// `evaluation` must be a live `SeizaDrizzleEvaluation` pointer that no
/// other thread is using. When non-null, `error_out` must point to writable
/// storage for one pointer.
pub unsafe extern "C" fn seiza_drizzle_evaluation_take_result(
    evaluation: *mut SeizaDrizzleEvaluation,
    candidate: usize,
    region: usize,
    error_out: *mut *mut c_char,
) -> *mut SeizaDrizzleResult {
    clear_error(error_out);
    ffi_result(error_out, || {
        let evaluation = unsafe { evaluation.as_mut() }.ok_or("drizzle evaluation is required")?;
        let (regions, candidates) = (
            evaluation.regions,
            evaluation.results.len() / evaluation.regions.max(1),
        );
        if candidate >= candidates || region >= regions {
            return Err(format!(
                "no result for candidate {candidate} over region {region}: the evaluation has \
                 {candidates} candidates and {regions} regions"
            ));
        }
        evaluation.results[candidate * regions + region]
            .take()
            .ok_or_else(|| {
                format!("the result for candidate {candidate} over region {region} was taken")
            })
    })
    .map_or(ptr::null_mut(), |result| Box::into_raw(Box::new(result)))
}

#[unsafe(no_mangle)]
/// Free an evaluation and every result not taken from it.
///
/// # Safety
/// `evaluation` must be null or a live pointer returned by
/// [`seiza_stack_evaluate_drizzle_candidates_json`] and must not already be
/// freed.
pub unsafe extern "C" fn seiza_drizzle_evaluation_free(evaluation: *mut SeizaDrizzleEvaluation) {
    if !evaluation.is_null() {
        unsafe { drop(Box::from_raw(evaluation)) };
    }
}

#[unsafe(no_mangle)]
/// A stack over one rectangle of its grid: the image and every plane beside
/// it cropped alike, the frame counts kept, and the reference WCS moved with
/// the corner, so the part writes with the sky it has in the whole. It is
/// what stands beside a region of a drizzle evaluation. The snapshot is left
/// as it is; free the new one with [`seiza_stack_snapshot_free`]. Null, with
/// `error_out` saying why, when the rectangle is empty or not inside the
/// image.
///
/// # Safety
/// `snapshot` must be a live `SeizaStackSnapshot` pointer. When non-null,
/// `error_out` must point to writable storage for one pointer.
pub unsafe extern "C" fn seiza_stack_snapshot_crop(
    snapshot: *const SeizaStackSnapshot,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    error_out: *mut *mut c_char,
) -> *mut SeizaStackSnapshot {
    clear_error(error_out);
    ffi_result(error_out, || {
        let whole = unsafe { snapshot.as_ref() }.ok_or("stack snapshot is required")?;
        let region = ReferenceRegion {
            x,
            y,
            width,
            height,
        };
        let snapshot = whole.snapshot.crop(region).map_err(stacking_message)?;
        // The frames' counts are of the whole grid: kept for that alone.
        let same = snapshot.image.dimensions_match(&whole.snapshot.image);
        Ok(SeizaStackSnapshot {
            final_samples: whole.final_samples.clone().filter(|_| same),
            snapshot,
            reference_headers: seiza_stacking::cropped_reference_headers(
                &whole.reference_headers,
                region,
            ),
            input_paths: whole.input_paths.clone(),
        })
    })
    .map_or(ptr::null_mut(), |snapshot| {
        Box::into_raw(Box::new(snapshot))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The frames, requests and answers the Rust, C and Python tests share;
    /// its `notes` say what each number is.
    const FIXTURE: &str =
        include_str!("../../seiza-stacking/tests/fixtures/drizzle_evaluation/fixture.json");

    /// Keys of the fixture's answers that the core's do not have.
    const FIXTURE_ONLY: [&str; 9] = [
        "region",
        "results",
        "interiorHoles",
        "boundaryHoles",
        "histogramBins",
        "histogramNonzero",
        "nanSamples",
        "weightSum",
        "imageSum",
    ];

    fn fixture() -> Value {
        serde_json::from_str(FIXTURE).unwrap()
    }

    /// Hold `actual` to every member of `expected` by the fixture's rule:
    /// whole numbers and fractions exactly, other numbers within its
    /// tolerance. Keys of `expected` are snake_case.
    fn hold(expected: &Value, actual: &Value, path: &str) {
        match expected {
            Value::Object(fields) => {
                let named = library::field_names(Value::Object(fields.clone()), true);
                for (key, value) in named.as_object().unwrap() {
                    if !FIXTURE_ONLY.contains(&key.as_str()) {
                        let actual = actual.get(key);
                        let path = format!("{path}.{key}");
                        hold(value, actual.unwrap_or_else(|| panic!("no {path}")), &path);
                    }
                }
            }
            Value::Array(values) => {
                let actual = actual.as_array().unwrap_or_else(|| panic!("{path}"));
                assert_eq!(values.len(), actual.len(), "{path}");
                for (index, (expected, actual)) in values.iter().zip(actual).enumerate() {
                    hold(expected, actual, &format!("{path}[{index}]"));
                }
            }
            Value::Number(number) if number.is_f64() && !path.ends_with("Fraction") => {
                near(number.as_f64().unwrap(), actual.as_f64().unwrap(), path);
            }
            Value::Number(number) => assert_eq!(number.as_f64(), actual.as_f64(), "{path}"),
            _ => assert_eq!(expected, actual, "{path}"),
        }
    }

    fn near(expected: f64, actual: f64, path: &str) {
        assert!(
            (expected - actual).abs() <= 1.0e-6 * expected.abs().max(actual.abs()),
            "{path}: {actual}, not {expected}"
        );
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    fn count(value: &Value) -> usize {
        usize::try_from(value.as_u64().unwrap()).unwrap()
    }

    fn region(value: &Value) -> ReferenceRegion {
        ReferenceRegion {
            x: count(&value["x"]),
            y: count(&value["y"]),
            width: count(&value["width"]),
            height: count(&value["height"]),
        }
    }

    /// What an image's samples must come to before a test uses them.
    fn checks(image: &LinearImage) -> Value {
        let (mut sum, mut ramp, mut nan) = (0_i64, 0_i64, 0);
        for (index, &value) in image.data.iter().enumerate() {
            if value.is_nan() {
                nan += 1;
            } else {
                let quarters = (f64::from(value) * 4.0) as i64;
                sum += quarters;
                ramp += quarters * (1 + index % 251) as i64;
            }
        }
        json!({"sum_times_4": sum, "ramp_sum_times_4": ramp, "nan_samples": nan})
    }

    /// One of the fixture's sets, written as files.
    struct Set {
        directory: tempfile::TempDir,
        name: &'static str,
        fixture: Value,
        inputs: Vec<String>,
        sources: Vec<String>,
    }

    impl Set {
        fn of(name: &'static str) -> Self {
            let fixture = fixture();
            let directory = tempfile::tempdir().unwrap();
            let (formula, set) = (&fixture["frame"], &fixture["sets"][name]);
            let (width, height) = (count(&formula["width"]), count(&formula["height"]));
            let number = |value: &Value| value.as_f64().unwrap() as f32;
            let whole = ReferenceRegion {
                x: 0,
                y: 0,
                width,
                height,
            };
            let channels = count(&set["reference_channels"]);
            let (mut inputs, mut sources) = (Vec::new(), Vec::new());
            for (frame, record) in set["frames"].as_array().unwrap().iter().enumerate() {
                let (dx, dy) = (
                    number(&formula["translations"][frame][0]),
                    number(&formula["translations"][frame][1]),
                );
                let plane = |colour: usize| {
                    let pattern = &formula["pattern"];
                    let mut data = Vec::with_capacity(width * height);
                    for y in 0..height {
                        for x in 0..width {
                            let repeat = (count(&pattern["x"]) * x
                                + count(&pattern["y"]) * y
                                + count(&pattern["frame"]) * frame)
                                % count(&pattern["modulus"]);
                            let mut value = (count(&formula["sky"])
                                + repeat
                                + count(&formula["colour_step"]) * colour)
                                as f32;
                            for star in formula["stars"].as_array().unwrap() {
                                let tent = |at: f32, centre: f32| {
                                    (number(&formula["star_half_width"]) - (at - centre).abs())
                                        .max(0.0)
                                };
                                value += number(&star["amplitude"])
                                    * tent(x as f32 + dx, number(&star["x"]))
                                    * tent(y as f32 + dy, number(&star["y"]));
                            }
                            let trail = &formula["trail"];
                            if (frame, y) == (count(&trail["frame"]), count(&trail["row"])) {
                                value += number(&trail["value"]);
                            }
                            data.push(value);
                        }
                    }
                    data
                };
                let planes = (0..channels).map(plane).collect::<Vec<_>>();
                // The registered image is the bilinear sample of each plane,
                // which the Rust runner holds the fixture's formula to.
                let transform: seiza_stacking::SimilarityTransform =
                    serde_json::from_value(record["mapping"]["transform"].clone()).unwrap();
                let mut registered = vec![0.0; width * height * channels];
                for (colour, plane) in planes.iter().enumerate() {
                    let image = LinearImage::new(width, height, 1, plane.clone()).unwrap();
                    let sampled = RegisteredFrameMapping::new(
                        width,
                        height,
                        transform,
                        seiza_stacking::NormalizationMap::identity(&image),
                    )
                    .unwrap()
                    .extract_region_with_gpu(
                        &image,
                        whole,
                        seiza_stacking::Interpolation::Bilinear,
                        &seiza_stacking::GpuOptions::cpu(),
                    )
                    .unwrap();
                    for (pixel, value) in sampled.data.into_iter().enumerate() {
                        registered[pixel * channels + colour] = value;
                    }
                }
                let mosaic = (0..width * height)
                    .map(|pixel| {
                        let colour = if channels == 3 {
                            pixel % width % 2 + pixel / width % 2
                        } else {
                            0
                        };
                        planes[colour][pixel]
                    })
                    .collect();
                let source = LinearImage::new(width, height, 1, mosaic).unwrap();
                let registered = LinearImage::new(width, height, channels, registered).unwrap();
                assert_eq!(checks(&source), record["source"], "{name} {frame}");
                assert_eq!(checks(&registered), record["registered"], "{name} {frame}");

                // The first frame carries a WCS, to follow into what is
                // written from the results.
                let headers = [
                    ("CTYPE1", HeaderValue::String("RA---TAN".into())),
                    ("CTYPE2", HeaderValue::String("DEC--TAN".into())),
                    ("CRVAL1", HeaderValue::Float(56.0)),
                    ("CRVAL2", HeaderValue::Float(24.0)),
                    ("CRPIX1", HeaderValue::Float(48.5)),
                    ("CRPIX2", HeaderValue::Float(40.5)),
                    ("CD1_1", HeaderValue::Float(-0.001)),
                    ("CD1_2", HeaderValue::Float(0.0)),
                    ("CD2_1", HeaderValue::Float(0.0)),
                    ("CD2_2", HeaderValue::Float(0.001)),
                ]
                .map(|(key, value)| (key.to_string(), value));
                let write = |kind: &str, image: &LinearImage, headers: &[(String, HeaderValue)]| {
                    let path = directory.path().join(format!("{kind}-{frame}.fits"));
                    seiza_stacking::write_processed_image_fits_f32(&path, image, headers, &[])
                        .unwrap();
                    let stored = FitsFrame::open(&path).unwrap();
                    assert_eq!(bits(&stored.image.data), bits(&image.data), "{kind}");
                    path.to_str().unwrap().to_string()
                };
                inputs.push(write("registered", &registered, &headers));
                let bayer = [("BAYERPAT".to_string(), HeaderValue::String("RGGB".into()))];
                sources.push(write(
                    "source",
                    &source,
                    if channels == 3 { &bayer } else { &[] },
                ));
            }
            Self {
                directory,
                name,
                fixture,
                inputs,
                sources,
            }
        }

        fn set(&self) -> &Value {
            &self.fixture["sets"][self.name]
        }

        /// The part of every request that describes the plan.
        fn plan(&self) -> Value {
            let layout = library::field_names(self.set()["layout"].clone(), true);
            let frames = self.set()["frames"]
                .as_array()
                .unwrap()
                .iter()
                .map(|frame| {
                    json!({
                        "mapping": frame["mapping"],
                        "width": self.fixture["frame"]["width"],
                        "height": self.fixture["frame"]["height"],
                        "layout": layout,
                    })
                })
                .collect::<Vec<_>>();
            let mut regions = self.fixture["regions"].clone();
            for region in regions.as_array_mut().unwrap() {
                region.as_object_mut().unwrap().remove("name");
            }
            json!({
                "frames": frames,
                "candidates": library::field_names(self.fixture["candidates"].clone(), true),
                "regions": regions,
                "frameWeights": self.set()["frame_weights"],
            })
        }

        fn evaluation(&self) -> Value {
            let integration = &self.fixture["integration"];
            let mut request = self.plan();
            request["inputs"] = json!(self.inputs);
            request["sources"] = json!(self.sources);
            request["rejection"] = json!({
                "lowSigma": integration["sigma_low"],
                "highSigma": integration["sigma_high"],
            });
            request
        }

        fn geometry(&self) -> Value {
            let mut request = self.plan();
            request["fwhmPixels"] = self.fixture["fwhm_pixels"].clone();
            request
        }
    }

    fn text(json: *mut c_char) -> String {
        assert!(!json.is_null());
        let text = unsafe { CStr::from_ptr(json) }.to_str().unwrap().to_owned();
        unsafe { seiza_string_free(json) };
        text
    }

    /// A call's JSON answer, or its error's text.
    fn answered(answer: *mut c_char, error: *mut c_char) -> Result<Value, String> {
        if answer.is_null() {
            return Err(text(error));
        }
        assert!(error.is_null());
        Ok(serde_json::from_str(&text(answer)).unwrap())
    }

    fn analyze(request: &Value, cancel: *const SeizaCancelSignal) -> Result<Value, String> {
        let request = CString::new(request.to_string()).unwrap();
        let mut error = ptr::null_mut();
        let answer = unsafe {
            seiza_stack_analyze_drizzle_geometry_json(request.as_ptr(), cancel, &mut error)
        };
        answered(answer, error)
    }

    fn estimate(request: &Value) -> Result<Value, String> {
        let request = CString::new(request.to_string()).unwrap();
        let mut error = ptr::null_mut();
        let answer = unsafe {
            seiza_stack_estimate_drizzle_evaluation_memory_json(request.as_ptr(), &mut error)
        };
        answered(answer, error)
    }

    type Evaluated = (*mut SeizaDrizzleEvaluation, *mut SeizaStackSnapshot, Value);

    fn evaluate(request: &Value, cancel: *const SeizaCancelSignal) -> Result<Evaluated, String> {
        let request = CString::new(request.to_string()).unwrap();
        let (mut snapshot, mut report, mut error) =
            (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
        let evaluation = unsafe {
            seiza_stack_evaluate_drizzle_candidates_json(
                request.as_ptr(),
                cancel,
                None,
                ptr::null_mut(),
                &mut snapshot,
                &mut report,
                &mut error,
            )
        };
        if evaluation.is_null() {
            assert!(snapshot.is_null() && report.is_null());
            return Err(text(error));
        }
        assert!(error.is_null() && !snapshot.is_null());
        Ok((
            evaluation,
            snapshot,
            serde_json::from_str(&text(report)).unwrap(),
        ))
    }

    /// Candidate `candidate` alone over the whole grid, by the single call.
    fn single(set: &Set, candidate: &Value) -> (*mut SeizaDrizzleResult, *mut SeizaStackSnapshot) {
        let mut request = set.evaluation();
        let fields = request.as_object_mut().unwrap();
        let frames = fields.remove("frames").unwrap();
        fields.remove("candidates");
        fields.remove("regions");
        let mappings = frames.as_array().unwrap().iter();
        fields.insert(
            "mappings".into(),
            mappings.map(|frame| frame["mapping"].clone()).collect(),
        );
        fields.insert("scale".into(), candidate["scale"].clone());
        fields.insert("dropShrink".into(), candidate["drop_shrink"].clone());
        let request = CString::new(request.to_string()).unwrap();
        let (mut snapshot, mut error) = (ptr::null_mut(), ptr::null_mut());
        let drizzled = unsafe {
            seiza_stack_integrate_and_drizzle_registered_json(
                request.as_ptr(),
                ptr::null(),
                None,
                ptr::null_mut(),
                &mut snapshot,
                ptr::null_mut(),
                &mut error,
            )
        };
        assert!(error.is_null() && !drizzled.is_null());
        (drizzled, snapshot)
    }

    fn hold_evaluation(name: &'static str) {
        let set = Set::of(name);
        let expected = &set.set()["expected"];
        let (evaluation, snapshot, report) =
            evaluate(&set.evaluation(), ptr::null()).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(report["schemaVersion"], 1);
        hold(&expected["report"], &report["report"], "report");
        hold(&expected["memory"], &report["memory"], "memory");
        hold(&expected["candidates"], &report["candidates"], "candidates");
        hold(&expected["baseline"]["frames"], &report["frames"], "frames");
        assert_eq!(report["frames"][0]["path"], set.inputs[0].as_str());
        assert_eq!(report["regions"], set.plan()["regions"]);

        let baseline = unsafe { &*snapshot };
        near(
            expected["baseline"]["image_sum"].as_f64().unwrap(),
            baseline
                .snapshot
                .image
                .data
                .iter()
                .map(|&v| f64::from(v))
                .sum(),
            "baseline",
        );

        let take = |candidate: usize, region: usize| {
            let mut error = ptr::null_mut();
            let result = unsafe {
                seiza_drizzle_evaluation_take_result(evaluation, candidate, region, &mut error)
            };
            if result.is_null() {
                Err(text(error))
            } else {
                assert!(error.is_null());
                Ok(unsafe { Box::from_raw(result) })
            }
        };
        let regions = set.fixture["regions"].as_array().unwrap();
        for (candidate, options) in set.fixture["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let (alone, integrated) = single(&set, options);
            let whole = &unsafe { &*alone }.result;
            assert_eq!(
                bits(&unsafe { &*integrated }.snapshot.image.data),
                bits(&baseline.snapshot.image.data)
            );
            for (index, named) in regions.iter().enumerate() {
                let label = format!("{name}, candidate {candidate} over {}", named["name"]);
                let taken = take(candidate, index).unwrap();
                let recorded = &expected["candidates"][candidate]["results"][index];
                let (image, weight) = (&taken.result.image, &taken.result.weight);
                assert_eq!(
                    json!([
                        taken.result.scale,
                        image.width,
                        image.height,
                        image.channels
                    ]),
                    json!([
                        recorded["scale"],
                        recorded["width"],
                        recorded["height"],
                        recorded["channels"]
                    ]),
                    "{label}"
                );
                let nan = image.data.iter().filter(|value| value.is_nan()).count();
                assert_eq!(nan, count(&recorded["nan_samples"]), "{label}");
                let sum = |values: &[f32]| {
                    let finite = values.iter().filter(|value| value.is_finite());
                    finite.map(|&value| f64::from(value)).sum::<f64>()
                };
                near(
                    recorded["weight_sum"].as_f64().unwrap(),
                    sum(&weight.data),
                    &label,
                );
                near(
                    recorded["image_sum"].as_f64().unwrap(),
                    sum(&image.data),
                    &label,
                );

                // By bits, the part of the single call's result.
                let (part, scale) = (region(named), taken.result.scale as usize);
                let part = ReferenceRegion {
                    x: part.x * scale,
                    y: part.y * scale,
                    width: part.width * scale,
                    height: part.height * scale,
                };
                assert_eq!(
                    bits(&image.data),
                    bits(&whole.image.crop(part).unwrap().data)
                );
                assert_eq!(
                    bits(&weight.data),
                    bits(&whole.weight.crop(part).unwrap().data)
                );
                // Frame counts are of the whole grid, so only it has them.
                assert_eq!(taken.final_samples.is_some(), index == 0, "{label}");
                assert!(take(candidate, index).err().unwrap().ends_with("was taken"));
            }
            unsafe {
                seiza_drizzle_result_free(alone);
                seiza_stack_snapshot_free(integrated);
            }
        }
        for (candidate, region) in [(6, 0), (0, 5), (usize::MAX, usize::MAX)] {
            assert!(
                take(candidate, region)
                    .err()
                    .unwrap()
                    .contains("6 candidates and 5 regions")
            );
        }
        unsafe {
            seiza_drizzle_evaluation_free(evaluation);
            seiza_drizzle_evaluation_free(ptr::null_mut());
            seiza_stack_snapshot_free(snapshot);
        }

        // The estimate needs no paths, and a scratch directory is heard.
        let mut request = set.evaluation();
        request.as_object_mut().unwrap().remove("inputs");
        request.as_object_mut().unwrap().remove("sources");
        hold(
            &expected["memory"],
            &estimate(&request).unwrap(),
            "estimate",
        );
        request["scratchDirectory"] = json!(set.directory.path());
        hold(
            &expected["memory_with_scratch_directory"],
            &estimate(&request).unwrap(),
            "estimate with a scratch directory",
        );
    }

    #[test]
    fn a_monochrome_drizzle_evaluation_matches_the_shared_fixture() {
        hold_evaluation("mono");
    }

    #[test]
    fn a_bayer_drizzle_evaluation_matches_the_shared_fixture() {
        hold_evaluation("bayer");
    }

    #[test]
    fn drizzle_geometry_json_matches_the_shared_fixture() {
        for name in ["mono", "bayer"] {
            let fixture = fixture();
            let set = Set::of(name);
            let expected = &fixture["sets"][name]["expected"]["geometry"];
            let geometry = analyze(&set.geometry(), ptr::null()).unwrap();
            assert_eq!(geometry["schemaVersion"], 1);
            hold(expected, &geometry, "geometry");
            let regions = geometry["regions"].as_array().unwrap();
            for (index, found) in regions.iter().enumerate() {
                assert_eq!(found["region"], set.plan()["regions"][index]);
                let recorded = expected["regions"][index]["phases"].as_array().unwrap();
                for (phases, recorded) in found["phases"].as_array().unwrap().iter().zip(recorded) {
                    let histogram = phases["histogram"].as_array().unwrap();
                    assert_eq!(histogram.len(), count(&recorded["histogram_bins"]));
                    let filled = recorded["histogram_nonzero"].as_array().unwrap();
                    let nonzero = histogram.iter().filter(|bin| **bin != 0.0).count();
                    assert_eq!(nonzero, filled.len());
                    for bin in filled {
                        let found = histogram[count(&bin[0])].as_f64().unwrap();
                        near(bin[1].as_f64().unwrap(), found, "histogram");
                    }
                }
            }

            // No FWHM is null, never absent, and no candidate no coverage.
            let mut request = set.plan();
            request["candidates"] = json!([]);
            request["registrationRmsPixels"] = json!([0.25, null, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
            let sampling = analyze(&request, ptr::null()).unwrap();
            let whole = &sampling["regions"][0];
            assert!(whole.as_object().unwrap()["fwhmPixels"].is_null());
            assert_eq!(whole["registrationRmsPixels"]["frames"], 7);
            assert_eq!(whole["coverage"], json!([]));

            // A sample says so, and carries an error.
            let mut request = set.geometry();
            request["candidates"] = json!([{"scale": 4}]);
            request["regions"] = json!([]);
            request["sampledTiles"] = json!(2);
            let sampled = analyze(&request, ptr::null()).unwrap();
            let coverage = &sampled["regions"][0]["coverage"][0];
            assert!(count(&coverage["evaluatedTiles"]) < count(&coverage["totalTiles"]));
            let error = &coverage["channels"][0]["interiorHoleFractionError"];
            assert!(error.as_f64().unwrap() > 0.0);
        }
    }

    #[test]
    fn what_a_drizzle_evaluation_refuses_reaches_c() {
        let set = Set::of("mono");
        let peak = set.set()["expected"]["memory"]["peak_bytes"]
            .as_u64()
            .unwrap();
        // None of these reads a file.
        for path in set.inputs.iter().chain(&set.sources) {
            std::fs::remove_file(path).unwrap();
        }
        let apply = |mut request: Value, change: &Value| {
            for (key, value) in change.as_object().unwrap() {
                match key.as_str() {
                    "mapping" => {
                        let field = value["field"].as_str().unwrap();
                        request["frames"][count(&value["frame"])]["mapping"][field] =
                            value["value"].clone();
                    }
                    "memory_budget_bytes_below_peak" => {
                        request["memoryBudgetBytes"] = json!(peak - value.as_u64().unwrap());
                    }
                    "memory_budget_bytes" => request["memoryBudgetBytes"] = value.clone(),
                    _ => request[key] = library::field_names(value.clone(), true),
                }
            }
            request
        };
        for refusal in set.fixture["refusals"].as_array().unwrap() {
            for call in refusal["calls"].as_array().unwrap() {
                let change = &refusal["change"];
                let error = match call.as_str().unwrap() {
                    "evaluation" => evaluate(&apply(set.evaluation(), change), ptr::null()).err(),
                    "estimate" => estimate(&apply(set.evaluation(), change)).err(),
                    "geometry" => analyze(&apply(set.geometry(), change), ptr::null()).err(),
                    other => panic!("{other}"),
                };
                assert_eq!(
                    error.as_deref(),
                    refusal["message"].as_str(),
                    "{} {call}",
                    refusal["name"]
                );
            }
        }

        // The binding's own: a path for every frame, a pattern Bayer
        // sensors have, and no field it does not know.
        let mut short = set.evaluation();
        short["sources"].as_array_mut().unwrap().pop();
        assert_eq!(
            evaluate(&short, ptr::null()).unwrap_err(),
            "8 frames need as many inputs and sources, not 8 and 7"
        );
        let mut pattern = set.geometry();
        pattern["frames"][1]["layout"] = json!({"pattern": "RGBW"});
        assert!(
            analyze(&pattern, ptr::null())
                .unwrap_err()
                .starts_with("frame 1: ")
        );
        let mut unknown = set.geometry();
        unknown["inputs"] = json!([]);
        assert!(
            analyze(&unknown, ptr::null())
                .unwrap_err()
                .contains("unknown field `inputs`")
        );

        // A signal already set stops either call.
        unsafe {
            let cancel = seiza_cancel_signal_create();
            seiza_cancel_signal_cancel(cancel);
            let cancelled = seiza_stacking::Error::Cancelled.to_string();
            assert_eq!(analyze(&set.geometry(), cancel).unwrap_err(), cancelled);
            assert_eq!(evaluate(&set.evaluation(), cancel).unwrap_err(), cancelled);
            seiza_cancel_signal_free(cancel);
        }
    }

    #[test]
    fn a_region_and_the_stack_beside_it_write_with_their_part_of_the_wcs() {
        let set = Set::of("mono");
        let mut request = set.evaluation();
        request["candidates"] = json!([{"scale": 2}]);
        request["regions"] = json!([{"x": 20, "y": 12, "width": 24, "height": 18}]);
        let (evaluation, snapshot, report) = evaluate(&request, ptr::null()).unwrap();
        // The drop side the candidate left out is said.
        near(
            f64::from(seiza_stacking::MONOCHROME_DROP_SHRINK),
            report["candidates"][0]["monochromeDropShrink"]
                .as_f64()
                .unwrap(),
            "drop side",
        );
        let header = |path: &Path, key: &str| {
            let frame = FitsFrame::open(path).unwrap();
            let value = frame.headers.iter().find(|(name, _)| name == key);
            value.and_then(|(_, value)| value.as_f64()).unwrap()
        };
        let path = |name: &str| {
            let path = set.directory.path().join(name);
            (CString::new(path.to_str().unwrap()).unwrap(), path)
        };
        unsafe {
            let mut error = ptr::null_mut();
            let result = seiza_drizzle_evaluation_take_result(evaluation, 0, 0, &mut error);
            let (name, file) = path("region.fits");
            assert!(seiza_drizzle_result_write_fits(
                result,
                name.as_ptr(),
                &mut error
            ));
            assert_eq!(header(&file, "CRPIX1"), (48.5 - 0.5 - 20.0) * 2.0 + 0.5);
            assert_eq!(header(&file, "CRPIX2"), (40.5 - 0.5 - 12.0) * 2.0 + 0.5);
            // Neither frame it came from is written over.
            for taken in [&set.inputs[0], &set.sources[3]] {
                let taken = CString::new(taken.as_str()).unwrap();
                assert!(!seiza_drizzle_result_write_fits(
                    result,
                    taken.as_ptr(),
                    &mut error
                ));
                seiza_string_free(error);
            }

            let part = seiza_stack_snapshot_crop(snapshot, 20, 12, 24, 18, &mut error);
            assert!(error.is_null());
            let (whole, cropped) = (&(*snapshot).snapshot, &(*part).snapshot);
            assert_eq!((cropped.image.width, cropped.image.height), (24, 18));
            for (row, values) in cropped
                .image
                .data
                .chunks_exact(cropped.image.width)
                .enumerate()
            {
                let start = (12 + row) * whole.image.width + 20;
                assert_eq!(bits(values), bits(&whole.image.data[start..start + 24]));
                assert_eq!(
                    cropped.coverage[row * 24..(row + 1) * 24],
                    whole.coverage[start..start + 24]
                );
            }
            assert_eq!(cropped.accepted_frames, whole.accepted_frames);
            let (name, file) = path("part.fits");
            assert!(seiza_stack_snapshot_write_fits(
                part,
                name.as_ptr(),
                &mut error
            ));
            assert_eq!(header(&file, "CRPIX1"), 28.5);
            assert_eq!(header(&file, "CRPIX2"), 28.5);

            for (x, width) in [(90, 24), (0, 0), (usize::MAX, 2)] {
                let none = seiza_stack_snapshot_crop(snapshot, x, 0, width, 8, &mut error);
                assert!(none.is_null());
                assert!(text(error).contains("crop region"));
            }
            seiza_stack_snapshot_free(part);
            seiza_drizzle_result_free(result);
            seiza_drizzle_evaluation_free(evaluation);
            seiza_stack_snapshot_free(snapshot);
        }
    }
}
