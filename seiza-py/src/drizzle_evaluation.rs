//! Comparing drizzle settings — `seiza-stacking`'s drizzle evaluation: where
//! a stack's frames sample the reference grid, what an evaluation would
//! hold, and several settings over several regions from one integration.

use crate::convert::{from_python, to_python};
use crate::stacking::{
    PyDrizzleResult, PyGpuOptions, PyIntegratedFrame, PyStackSnapshot, StackError, batch_options,
    python_cancel_signal, stack_error,
};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use seiza_stacking::{
    BatchStackOptions, BayerLayout, DrizzleCandidateResult, DrizzleEvaluationMemory,
    DrizzleEvaluationPlan, DrizzleEvaluationReport, DrizzleGeometryOptions, DrizzleKernel,
    DrizzleOptions, DrizzleSource, DrizzleSourceFrame, Error, FitsFrame, ReferenceRegion,
    RegisteredFrameMapping,
};
use std::path::PathBuf;

pyo3::create_exception!(
    seiza,
    DrizzleMemoryBudgetError,
    StackError,
    "A drizzle evaluation or geometry analysis would hold more than its \
     memory_budget_bytes. args holds the message, the estimated peak and the \
     budget, in bytes."
);

pyo3::create_exception!(
    seiza,
    DrizzleUnsupportedError,
    StackError,
    "A drizzle evaluation was asked for something Seiza does not drizzle: a \
     kernel other than \"square\", or a mapping for binned frames or for \
     channels with their own sites."
);

/// The exception for a refusal of the evaluation's calls, by its variant.
fn evaluation_error(error: Error) -> PyErr {
    match &error {
        Error::DrizzleMemoryBudget {
            estimate,
            budget_bytes,
        } => DrizzleMemoryBudgetError::new_err((
            error.to_string(),
            estimate.peak_bytes,
            *budget_bytes,
        )),
        Error::DrizzleUnsupported(_) => DrizzleUnsupportedError::new_err(error.to_string()),
        _ => stack_error(error),
    }
}

/// One frame as Python describes it.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    mapping: RegisteredFrameMapping,
    width: usize,
    height: usize,
    #[serde(default)]
    layout: Option<Layout>,
}

/// A Bayer source's colour filter array, as its file gives it.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout {
    pattern: String,
    #[serde(default)]
    x_offset: usize,
    #[serde(default)]
    y_offset: usize,
}

/// What every call takes, read from Python before the GIL is released.
struct Request {
    frames: Vec<(Frame, Option<BayerLayout>)>,
    candidates: Vec<DrizzleOptions>,
    regions: Vec<ReferenceRegion>,
    memory_budget_bytes: Option<u64>,
}

impl Request {
    fn new(
        frames: &[Bound<'_, PyAny>],
        candidates: Vec<(u32, Option<f32>)>,
        regions: Vec<(usize, usize, usize, usize)>,
        memory_budget_bytes: Option<u64>,
        kernel: &str,
    ) -> PyResult<Self> {
        kernel.parse::<DrizzleKernel>().map_err(evaluation_error)?;
        let frames = frames
            .iter()
            .enumerate()
            .map(|(index, frame)| {
                let frame: Frame = from_python(frame, &format!("frame {index}"))?;
                let layout = frame
                    .layout
                    .as_ref()
                    .map(|layout| {
                        Ok::<_, PyErr>(BayerLayout {
                            pattern: layout.pattern.parse().map_err(|error| {
                                PyValueError::new_err(format!("frame {index}: {error}"))
                            })?,
                            x_offset: layout.x_offset,
                            y_offset: layout.y_offset,
                        })
                    })
                    .transpose()?;
                Ok((frame, layout))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            frames,
            candidates: candidates
                .into_iter()
                .map(|(scale, drop_shrink)| DrizzleOptions { scale, drop_shrink })
                .collect(),
            regions: regions
                .into_iter()
                .map(|(x, y, width, height)| ReferenceRegion {
                    x,
                    y,
                    width,
                    height,
                })
                .collect(),
            memory_budget_bytes,
        })
    }

    /// The frames as a plan describes them.
    fn source_frames(&self) -> Vec<DrizzleSourceFrame<'_>> {
        self.frames
            .iter()
            .map(|(frame, layout)| DrizzleSourceFrame {
                mapping: &frame.mapping,
                width: frame.width,
                height: frame.height,
                layout: *layout,
            })
            .collect()
    }

    fn plan<'a>(&'a self, frames: &'a [DrizzleSourceFrame<'a>]) -> DrizzleEvaluationPlan<'a> {
        DrizzleEvaluationPlan {
            frames,
            candidates: &self.candidates,
            regions: &self.regions,
            memory_budget_bytes: self.memory_budget_bytes,
        }
    }
}

/// Where registered frames' pixels fall on the reference grid, and the
/// weight each drizzle setting would give each output pixel, from the
/// mappings alone.
///
/// No file is read and no rejection is run, so bad pixels and clipped
/// samples lower a real drizzle's weights below these. ``frames`` gives one
/// :class:`DrizzleSourceFrame` dict per frame: its ``mapping`` (a pushed
/// frame's :attr:`FrameDisposition.mapping`), the calibrated source's
/// ``width`` and ``height``, and a Bayer source's ``layout``.
/// ``candidates`` are ``(scale, drop_shrink)`` pairs, a scale of 1 to 4 and
/// a drop side in source pixels, None for the default; without any, only
/// the sampling is reported. ``regions`` are ``(x, y, width, height)`` in
/// reference pixels; without any, the whole grid is one region.
///
/// ``frame_weights`` gives one weight per channel for each frame,
/// ``fwhm_pixels`` each frame's stellar FWHM in its own source pixels and
/// ``registration_rms_pixels`` its registration residual in reference
/// pixels, None where unknown. ``sampled_tiles`` weighs every 64-pixel
/// output tile the field's edge can run through and only that many of those
/// a frame's edge crosses inside it, and of the rest, which is far quicker
/// over a whole field; the fractions then carry standard errors. ``cancel`` is a callable polled during the work.
///
/// Returns a :class:`DrizzleGeometry` dict, in which a value that was not
/// given or cannot be had is None. Raises :class:`DrizzleUnsupportedError`
/// for a ``kernel`` other than ``"square"`` or a mapping Seiza does not
/// evaluate, :class:`DrizzleMemoryBudgetError` when the analysis would hold
/// more than ``memory_budget_bytes``, and :class:`StackError` otherwise.
#[pyfunction]
#[pyo3(signature = (
    frames,
    candidates=Vec::new(),
    *,
    regions=Vec::new(),
    memory_budget_bytes=None,
    frame_weights=None,
    fwhm_pixels=None,
    registration_rms_pixels=None,
    sampled_tiles=None,
    kernel="square",
    cancel=None
))]
#[allow(clippy::too_many_arguments)]
fn analyze_drizzle_geometry<'py>(
    py: Python<'py>,
    frames: Vec<Bound<'py, PyAny>>,
    candidates: Vec<(u32, Option<f32>)>,
    regions: Vec<(usize, usize, usize, usize)>,
    memory_budget_bytes: Option<u64>,
    frame_weights: Option<Vec<Vec<f32>>>,
    fwhm_pixels: Option<Vec<Option<f64>>>,
    registration_rms_pixels: Option<Vec<Option<f64>>>,
    sampled_tiles: Option<usize>,
    kernel: &str,
    cancel: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let request = Request::new(&frames, candidates, regions, memory_budget_bytes, kernel)?;
    let (signal, raised) = python_cancel_signal(cancel);
    let geometry = py.detach(move || {
        seiza_stacking::analyze_drizzle_geometry(
            &request.plan(&request.source_frames()),
            &DrizzleGeometryOptions {
                frame_weights: frame_weights.as_deref(),
                fwhm_pixels: fwhm_pixels.as_deref(),
                registration_rms_pixels: registration_rms_pixels.as_deref(),
                sampled_tiles,
                cancel: Some(signal),
            },
        )
    });
    if let Some(error) = raised.lock().unwrap().take() {
        return Err(error);
    }
    to_python(py, &geometry.map_err(evaluation_error)?)
}

/// The memory :func:`evaluate_drizzle_candidates` would plan to hold for the
/// same arguments, in bytes, without reading a file or allocating a result.
///
/// Returns a :class:`DrizzleEvaluationMemory` dict: ``peak_bytes`` is the
/// most held at once, which a ``memory_budget_bytes`` is compared with, and
/// ``retained_bytes`` what the returned evaluation keeps. Not counted:
/// decoding the files, up to about one registered frame and one source more,
/// and the copies that reading ``.image`` or ``.weight`` makes.
#[pyfunction]
#[pyo3(signature = (
    frames,
    candidates,
    *,
    regions=Vec::new(),
    frame_weights=None,
    mosaic_panels=None,
    scratch_directory=None,
    kernel="square"
))]
#[allow(clippy::too_many_arguments)]
fn estimate_drizzle_evaluation_memory<'py>(
    py: Python<'py>,
    frames: Vec<Bound<'py, PyAny>>,
    candidates: Vec<(u32, Option<f32>)>,
    regions: Vec<(usize, usize, usize, usize)>,
    frame_weights: Option<Vec<Vec<f32>>>,
    mosaic_panels: Option<Vec<u32>>,
    scratch_directory: Option<PathBuf>,
    kernel: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let request = Request::new(&frames, candidates, regions, None, kernel)?;
    let memory = seiza_stacking::estimate_drizzle_evaluation_memory(
        &request.plan(&request.source_frames()),
        &BatchStackOptions {
            frame_weights,
            mosaic_panels,
            scratch_directory,
            ..Default::default()
        },
    )
    .map_err(evaluation_error)?;
    to_python(py, &memory)
}

/// What :func:`evaluate_drizzle_candidates` made.
#[pyclass(frozen, name = "DrizzleEvaluation", module = "seiza")]
struct PyDrizzleEvaluation {
    /// The integration every result followed, on the whole grid. Crop it to
    /// a region with :meth:`StackSnapshot.crop` to compare the two.
    #[pyo3(get)]
    baseline: Py<PyStackSnapshot>,
    /// What rejection did with each input, in input order.
    #[pyo3(get)]
    frames: Vec<Py<PyIntegratedFrame>>,
    regions: Vec<ReferenceRegion>,
    /// Each candidate as it ran; its results are in `results`.
    candidates: Vec<DrizzleCandidateResult>,
    report: DrizzleEvaluationReport,
    memory: DrizzleEvaluationMemory,
    /// Per candidate, one result per region.
    results: Vec<Vec<Py<PyDrizzleResult>>>,
}

#[pymethods]
impl PyDrizzleEvaluation {
    /// The regions evaluated, in request order; the whole grid when none was
    /// named.
    #[getter]
    fn regions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, &self.regions)
    }

    /// Each candidate as requested, with the drop sides it used, in request
    /// order.
    #[getter]
    fn candidates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, &self.candidates)
    }

    /// How many files were read and how long each part took.
    #[getter]
    fn report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, &self.report)
    }

    /// The estimate the evaluation was admitted under.
    #[getter]
    fn memory<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, &self.memory)
    }

    /// Candidate ``candidate``'s drizzle over region ``region``, each
    /// counted from 0 in request order. Its ``write_fits`` gives a region
    /// its own part of the reference's WCS. Raises IndexError when there is
    /// no such result.
    #[pyo3(signature = (candidate, region=0))]
    fn result(
        &self,
        py: Python<'_>,
        candidate: usize,
        region: usize,
    ) -> PyResult<Py<PyDrizzleResult>> {
        self.results
            .get(candidate)
            .and_then(|results| results.get(region))
            .map(|result| result.clone_ref(py))
            .ok_or_else(|| {
                PyIndexError::new_err(format!(
                    "no result for candidate {candidate} over region {region}: the evaluation \
                     has {} candidates and {} regions",
                    self.candidates.len(),
                    self.regions.len()
                ))
            })
    }

    fn __repr__(&self) -> String {
        format!(
            "DrizzleEvaluation(candidates={}, regions={}, frames={})",
            self.candidates.len(),
            self.regions.len(),
            self.frames.len()
        )
    }
}

/// :func:`integrate_and_drizzle_registered_frames` for several drizzle
/// settings at once, over the whole grid or parts of it: the frames are
/// integrated once and each calibrated source is read once, whatever the
/// number of candidates and regions.
///
/// ``images`` are the registered frames and ``sources`` the same frames
/// calibrated but neither debayered nor resampled. ``frames``,
/// ``candidates``, ``regions`` and ``kernel`` are those of
/// :func:`analyze_drizzle_geometry`, with at least one candidate; each
/// source must have the size and colour filter layout its frame gives. The
/// other arguments work as for :func:`integrate_registered_frames`.
///
/// A candidate over the whole grid is what the single call makes with those
/// settings, to the bit, and a region is the crop of that which starts at
/// output pixel ``(scale * x, scale * y)``. A star at ``c`` in a region's
/// image is at ``(c + 0.5) / scale - 0.5 + x`` on the reference.
///
/// Returns a :class:`DrizzleEvaluation`. Before a file is read, raises
/// :class:`DrizzleMemoryBudgetError` when the estimate of
/// :func:`estimate_drizzle_evaluation_memory` is over
/// ``memory_budget_bytes``, and :class:`DrizzleUnsupportedError` for what
/// Seiza does not drizzle.
#[pyfunction]
#[pyo3(signature = (
    images,
    sources,
    frames,
    candidates,
    *,
    regions=Vec::new(),
    memory_budget_bytes=None,
    sigma_low=3.0,
    sigma_high=3.0,
    minimum_sigma=None,
    frame_weights=None,
    mosaic_panels=None,
    correct_mosaic_gradient=false,
    scratch_directory=None,
    kernel="square",
    cancel=None,
    gpu=None
))]
#[allow(clippy::too_many_arguments)]
fn evaluate_drizzle_candidates(
    py: Python<'_>,
    images: Vec<PathBuf>,
    sources: Vec<PathBuf>,
    frames: Vec<Bound<'_, PyAny>>,
    candidates: Vec<(u32, Option<f32>)>,
    regions: Vec<(usize, usize, usize, usize)>,
    memory_budget_bytes: Option<u64>,
    sigma_low: f32,
    sigma_high: f32,
    minimum_sigma: Option<f32>,
    frame_weights: Option<Vec<Vec<f32>>>,
    mosaic_panels: Option<Vec<u32>>,
    correct_mosaic_gradient: bool,
    scratch_directory: Option<PathBuf>,
    kernel: &str,
    cancel: Option<Py<PyAny>>,
    gpu: Option<PyGpuOptions>,
) -> PyResult<PyDrizzleEvaluation> {
    let request = Request::new(&frames, candidates, regions, memory_budget_bytes, kernel)?;
    if images.len() != frames.len() || sources.len() != frames.len() {
        return Err(PyValueError::new_err(format!(
            "{} frames need as many images and sources, not {} and {}",
            frames.len(),
            images.len(),
            sources.len()
        )));
    }
    let (signal, raised) = python_cancel_signal(cancel);
    let mut options = batch_options(sigma_low, sigma_high, scratch_directory)?;
    options.cancel = Some(signal);
    options.frame_weights = frame_weights;
    options.mosaic_panels = mosaic_panels;
    options.correct_mosaic_gradient = correct_mosaic_gradient;
    options.gpu = PyGpuOptions::or_default(gpu);
    if let Some(minimum_sigma) = minimum_sigma {
        options.minimum_sigma = minimum_sigma;
    }
    let (paths, source_paths) = (&images, &sources);
    let evaluated = py.detach(move || {
        let mut reference_headers = None;
        let mut acquisitions = vec![seiza_stacking::Acquisition::default(); paths.len()];
        let mut evaluation = seiza_stacking::evaluate_drizzle_candidates(
            &request.plan(&request.source_frames()),
            &options,
            |index| {
                let frame = FitsFrame::open(&paths[index])?;
                acquisitions[index] = frame.acquisition();
                if reference_headers.is_none() && index == 0 {
                    reference_headers = Some(frame.headers);
                }
                Ok(frame.image)
            },
            |index| {
                let frame = FitsFrame::open(&source_paths[index])?;
                Ok(DrizzleSource {
                    image: frame.image,
                    layout: frame.bayer,
                    mapping: request.frames[index].0.mapping.clone(),
                })
            },
            |_, _, _| {},
        )?;
        evaluation.set_acquisition(seiza_stacking::Acquisition::combined(&acquisitions));
        Ok::<_, Error>((evaluation, reference_headers.unwrap_or_default()))
    });
    if let Some(error) = raised.lock().unwrap().take() {
        return Err(error);
    }
    let (evaluation, reference_headers) = evaluated.map_err(evaluation_error)?;

    let baseline = evaluation.baseline;
    let frames = images
        .iter()
        .zip(&baseline.frames)
        .map(|(path, frame)| {
            Py::new(
                py,
                PyIntegratedFrame {
                    path: path.clone(),
                    finite_samples: frame.finite_samples,
                    integrated_samples: frame.integrated_samples,
                },
            )
        })
        .collect::<PyResult<Vec<_>>>()?;
    let mut protected = images;
    protected.extend(sources);
    let grid = ReferenceRegion {
        x: 0,
        y: 0,
        width: baseline.snapshot.image.width,
        height: baseline.snapshot.image.height,
    };
    let regions = evaluation.regions;
    let mut candidates = evaluation.candidates;
    let results = candidates
        .iter_mut()
        .map(|candidate| {
            std::mem::take(&mut candidate.results)
                .into_iter()
                .zip(&regions)
                .map(|(result, &region)| {
                    Py::new(
                        py,
                        PyDrizzleResult {
                            // The integration counts each frame's samples
                            // over the whole grid, which is not what a part
                            // of it holds.
                            final_samples: (region == grid).then(|| baseline.frames.clone()),
                            inner: result,
                            accepted_frames: baseline.snapshot.accepted_frames,
                            rejected_frames: baseline.snapshot.rejected_frames,
                            reference_headers: seiza_stacking::cropped_reference_headers(
                                &reference_headers,
                                region,
                            ),
                            input_paths: protected.clone(),
                        },
                    )
                })
                .collect::<PyResult<Vec<_>>>()
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyDrizzleEvaluation {
        baseline: Py::new(
            py,
            PyStackSnapshot {
                final_samples: Some(baseline.frames),
                inner: baseline.snapshot,
                reference_headers,
                input_paths: protected,
            },
        )?,
        frames,
        regions,
        candidates,
        report: evaluation.report,
        memory: evaluation.memory,
        results,
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(analyze_drizzle_geometry, module)?)?;
    module.add_function(wrap_pyfunction!(
        estimate_drizzle_evaluation_memory,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(evaluate_drizzle_candidates, module)?)?;
    module.add_class::<PyDrizzleEvaluation>()?;
    module.add(
        "DrizzleMemoryBudgetError",
        module.py().get_type::<DrizzleMemoryBudgetError>(),
    )?;
    module.add(
        "DrizzleUnsupportedError",
        module.py().get_type::<DrizzleUnsupportedError>(),
    )?;
    Ok(())
}
