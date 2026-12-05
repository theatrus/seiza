//! Overlapped frame preparation for [`LiveStacker`].
//!
//! A sequential stack alternates between two very different kinds of work: a
//! single-threaded read and decode, then a mostly-parallel register and
//! normalize, then a short accumulate. While one frame is being read, the
//! cores sit idle; while it is being registered, the disk or network sits
//! idle.
//!
//! Preparation reads only stack state held constant for the batch — the
//! reference image, the registrar's star catalogue, the calibration masters
//! (swappable between batches via `LiveStacker::set_calibration`), and the
//! options — so it is a pure function of the frame. Only accumulation depends on the frames
//! before it. This module runs preparation for several frames at once and
//! hands the results back in submission order, so the accumulator sees exactly
//! the sequence it would have seen sequentially and the result is unchanged.
//!
//! The handoff is a bounded channel per worker rather than shared flags,
//! because a channel gets the failure paths right by construction: a worker
//! that panics drops its sender, so the consumer's `recv` fails instead of
//! waiting forever, and a consumer that panics drops the receivers, so the
//! workers' `send` fails and they stop. Either way the scope joins and the
//! real panic is re-raised rather than becoming a hang.

use crate::stack::{PreparedFrame, prepare_frame};
use crate::{Error, FitsFrame, FrameDisposition, LiveStacker, Result, path_identity};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::time::{Duration, Instant};

/// How much work to keep in flight while stacking a sequence of frames.
#[derive(Clone, Copy, Debug)]
pub struct PipelineOptions {
    /// Ceiling on the bytes held by frames waiting to be integrated.
    ///
    /// A prepared frame is the size of the reference image in `f32` samples,
    /// so the default worker count falls out of this budget and the
    /// reference's size rather than being counted in frames. Frame sizes vary
    /// by an order of magnitude between a small guide camera and a full-frame
    /// sensor, so a fixed frame count would mean wildly different memory on
    /// different rigs.
    ///
    /// In [`LiveStacker::push_fits_pipelined`] this bounds the derived worker
    /// count only. An explicit [`Self::workers`] is taken at its word, because
    /// a caller who names a number has usually
    /// measured something this crate cannot see — remote storage, most often.
    /// At least one frame is always prepared, however small that legacy budget.
    /// [`LiveStacker::push_fits_pipelined_with_pool`] instead budgets preparation
    /// intermediates too, caps explicit worker counts, and refuses a budget
    /// below one worker's estimated working set before reading.
    pub max_in_flight_bytes: usize,
    /// Put a frame the file declares as normalized onto this full scale as it
    /// is read, or `None` to leave every sample exactly as stored.
    ///
    /// A PixInsight XISF frame declaring `bounds="0:1"` has samples running
    /// 0..1 where a camera frame's run in the thousands, so a group mixing the
    /// two normalizes and rejects against values four orders of magnitude
    /// apart. Set this to the scale the rest of the frames use — 65535.0 for
    /// 16-bit camera data — and such a frame arrives comparable. See
    /// [`FitsFrame::rescale_declared_unit_bounds`], which this applies.
    ///
    /// Left off by default, because it changes sample values and only a
    /// caller knows what scale its other frames are on.
    pub normalized_full_scale: Option<f32>,
    /// Threads preparing frames, or `None` to derive one from the budget and
    /// the threads of the current Rayon pool.
    ///
    /// Each worker reads its own frame before registering it, so this is the
    /// read concurrency as well as the compute concurrency. The derived
    /// default suits frames on local storage, where reads are quick and
    /// preparation — itself parallel internally — is the cost.
    ///
    /// **Raise it for frames arriving over a network.** With a 300ms read
    /// latency and 12 frames, eleven workers finished in 1.58s against 1.89s
    /// for the derived six: once a worker spends most of its time waiting,
    /// more of them is what fills the link. A caller that knows its frames are
    /// remote should say so here, since this crate cannot tell a network mount
    /// from a local disk. Memory then follows the count given, roughly two
    /// prepared frames per worker, held to [`MAXIMUM_WORKERS`] threads.
    /// The explicit-pool API additionally caps this count by the memory budget.
    pub workers: Option<usize>,
}

/// Bytes of prepared frames to hold by default: enough to keep a few
/// full-frame sensors in flight without becoming a memory problem on a host
/// running other work.
const DEFAULT_IN_FLIGHT_BYTES: usize = 1024 * 1024 * 1024;

/// Ceiling on derived worker count. Preparation already uses every core
/// through Rayon, so the workers only need to cover each other's serial gaps.
/// Measured on a 16-core machine with 12MP frames from local storage, the
/// speedup climbs 1.03x, 1.41x, 1.67x, 1.86x, 1.98x for one through six
/// workers and then falls back slightly at eight, so there is nothing past
/// this to win locally. Frames read over a network do want more; that is what
/// [`PipelineOptions::workers`] is for.
pub(crate) const MAXIMUM_DERIVED_WORKERS: usize = 6;

/// Hard ceiling on threads, however many a caller asks for. Each is an OS
/// thread holding up to two prepared frames, and `scope.spawn` panics rather
/// than failing when the system runs out, so a mistyped or config-driven
/// number must not be able to reach that.
pub const MAXIMUM_WORKERS: usize = 64;

impl Default for PipelineOptions {
    fn default() -> Self {
        Self {
            max_in_flight_bytes: DEFAULT_IN_FLIGHT_BYTES,
            normalized_full_scale: None,
            workers: None,
        }
    }
}

impl PipelineOptions {
    /// Options with a stated budget and a derived worker count.
    pub fn with_budget(max_in_flight_bytes: usize) -> Self {
        Self {
            max_in_flight_bytes,
            normalized_full_scale: None,
            workers: None,
        }
    }

    /// Workers to run for a reference frame of `frame_bytes`.
    ///
    /// An explicit count is honoured as given, held only to
    /// [`MAXIMUM_WORKERS`]. A derived one is also held to what the budget
    /// affords, costing each worker the frame it holds plus the one it is
    /// building. Always at least one.
    fn resolve_workers(&self, frame_bytes: usize) -> usize {
        if let Some(workers) = self.workers {
            return workers.clamp(1, MAXIMUM_WORKERS);
        }
        let affordable = if frame_bytes == 0 {
            MAXIMUM_DERIVED_WORKERS
        } else {
            self.max_in_flight_bytes / frame_bytes.saturating_mul(2)
        };
        // Half the pool's threads, since each worker's own work is already
        // parallel and runs in that pool.
        (rayon::current_num_threads() / 2)
            .clamp(1, MAXIMUM_DERIVED_WORKERS)
            .min(affordable.max(1))
            .max(1)
    }
}

/// What the caller wants to do after seeing one frame's outcome.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Continue {
    /// Keep going.
    Yes,
    /// Stop. See [`LiveStacker::push_fits_pipelined`] for what is already in
    /// flight when this takes effect.
    No,
}

/// What a run did, so trouble is visible to a caller that only checks the
/// return value.
///
/// A failed path is reported to the callback and does not stop the run, which
/// means the call itself can succeed having integrated nothing. This is the
/// summary that says so.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[must_use]
pub struct PipelineReport {
    /// Frames the accumulator took.
    pub integrated: usize,
    /// Frames an admission gate turned away.
    pub rejected: usize,
    /// Paths that could not be read, or that repeated one already stacked.
    pub failed: usize,
}

/// How an explicit-pool batch executed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PipelineExecution {
    /// Scoped reader workers overlap preparation with ordered integration.
    #[default]
    Overlapped,
    /// A Rayon caller prepares one frame at a time to avoid blocking its pool.
    SequentialRayonFallback,
    /// The caller explicitly requested one-frame-at-a-time processing.
    SequentialRequested,
    /// File assignments change masters/gates between ordered inputs.
    SequentialCalibrationSessions,
}

/// Aggregate elapsed times, not CPU time. Worker sums may exceed batch time.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PipelineTimings {
    /// Sum of reads and container decoding, including storage waits.
    pub read_decode: Duration,
    /// Sum of preparation elapsed time, excluding waits to enter the pool.
    pub preparation: Duration,
    /// Ordered integration elapsed time, excluding waits to enter the pool.
    pub integration: Duration,
    /// Time the coordinator waited for the next ordered worker result.
    pub coordinator_wait: Duration,
    /// Whole batch elapsed time, including joining discarded in-flight work.
    pub elapsed: Duration,
}

/// Outcomes and resolved resources of an explicit-pool batch.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[must_use]
pub struct PoolPipelineReport {
    pub frames: PipelineReport,
    pub execution: PipelineExecution,
    /// Reader/preparation workers actually used, or zero for an empty batch.
    pub workers: usize,
    /// Conservative frame working-set estimate from
    /// [`LiveStacker::pipeline_memory`], not process RSS. Excludes the
    /// caller's reference, accumulator, and calibration masters.
    pub estimated_in_flight_bytes: usize,
    pub timings: PipelineTimings,
}

/// Frame estimates for host memory planning: reference-sized for an ordinary
/// stack, and sized by each frame's footprint on an expanded canvas. See
/// [`LiveStacker::pipeline_memory`].
///
/// These exclude the host's reference, accumulator and masters. Sources larger
/// than the reference, codec buffers and allocator overhead can exceed them;
/// see [`LiveStacker::push_fits_pipelined_with_pool`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PoolPipelineMemory {
    /// Preparation scratch, decoded data and one queued frame per worker.
    pub worker_bytes: usize,
    /// One frame currently being integrated.
    pub integration_bytes: usize,
    /// One-frame-at-a-time scratch, without queued or concurrently integrating frames.
    pub sequential_bytes: usize,
}

impl PoolPipelineMemory {
    /// Estimate from the prepared reference's pixel and interleaved sample counts.
    pub fn for_reference(pixels: usize, samples: usize) -> Self {
        Self {
            worker_bytes: pixels
                .saturating_mul(64)
                .saturating_add(samples.saturating_mul(16)),
            integration_bytes: samples.saturating_mul(4),
            sequential_bytes: pixels
                .saturating_mul(64)
                .saturating_add(samples.saturating_mul(8)),
        }
    }

    /// [`Self::for_reference`] for lights of `frame_pixels`, binned by
    /// `bin_factor`, each resampled onto `footprint_samples` of the binned
    /// grid: each worker decodes, calibrates and debayers a frame at the
    /// sensor's size before binning it, while integration holds a binned
    /// footprint. An ordinary stack's frames and footprints are its
    /// reference's size.
    fn for_frames(frame_pixels: usize, footprint_samples: usize, bin_factor: u32) -> Self {
        let area = (bin_factor as usize).pow(2);
        let binned = Self::for_reference(frame_pixels, footprint_samples);
        Self {
            integration_bytes: binned.integration_bytes,
            ..Self::for_reference(
                frame_pixels.saturating_mul(area),
                footprint_samples.saturating_mul(area),
            )
        }
    }

    /// Total frame estimate for a resolved worker count, or zero for no work.
    pub fn in_flight_bytes(self, workers: usize) -> usize {
        if workers == 0 {
            0
        } else {
            self.worker_bytes
                .saturating_mul(workers)
                .saturating_add(self.integration_bytes)
        }
    }
}

#[derive(Clone, Copy)]
struct ComputePool<'a>(Option<&'a rayon::ThreadPool>);

impl ComputePool<'_> {
    fn install<T: Send>(&self, work: impl FnOnce() -> T + Send) -> T {
        match self.0 {
            Some(pool) => pool.install(work),
            None => work(),
        }
    }
}

/// A frame for `pool`: its file read through on this thread, so storage is
/// read off the pool's threads, then decoded in the pool, so the decode's
/// Rayon work stays in it.
fn read_for(pool: &rayon::ThreadPool, path: &Path) -> Result<FitsFrame> {
    crate::tasks::read_through(&[path]);
    pool.install(|| FitsFrame::open(path))
}

fn timed<T>(work: impl FnOnce() -> T) -> (T, Duration) {
    let started = Instant::now();
    let result = work();
    (result, started.elapsed())
}

fn resolve_pool_workers(
    options: &PipelineOptions,
    memory: PoolPipelineMemory,
    pool: &rayon::ThreadPool,
) -> Result<usize> {
    let affordable = options
        .max_in_flight_bytes
        .saturating_sub(memory.integration_bytes)
        / memory.worker_bytes.max(1);
    if affordable == 0 {
        return Err(Error::Stack(format!(
            "pipeline memory budget of {} bytes cannot fit one worker and integration frame ({} bytes estimated)",
            options.max_in_flight_bytes,
            memory.in_flight_bytes(1)
        )));
    }
    let requested = options
        .workers
        .unwrap_or_else(|| (pool.current_num_threads() / 2).clamp(1, MAXIMUM_DERIVED_WORKERS));
    Ok(requested.clamp(1, MAXIMUM_WORKERS).min(affordable))
}

/// Whether a path can be prepared at all, decided before anything is opened.
enum Planned {
    /// Repeats a path this stack has already taken, or an earlier one in this
    /// batch. Settled up front so it costs no read, and so the concurrent and
    /// sequential paths refuse it at the same point.
    Duplicate,
    /// To be read and prepared. Carries the resolved identity so the ledger
    /// does not canonicalize the path a second time.
    Prepare(PathBuf),
}

impl LiveStacker {
    /// What preparing this stack's frames needs, frame by frame, for a host
    /// planning its memory: the estimate
    /// [`Self::push_fits_pipelined_with_pool`] fits its workers to its budget
    /// by, and [`Self::push_fits_pipelined`] its derived worker count.
    ///
    /// An ordinary stack's frames are costed at the reference's size. A
    /// frame joining an expanded canvas is resampled onto only the part of
    /// the canvas its footprint covers, so it is costed at the largest frame
    /// planning read, landing at any rotation and scaled as far as
    /// [`crate::FrameAcceptanceCriteria::maximum_scale_deviation`] admits,
    /// rather than at the canvas's size. A reopened context, which does not
    /// plan again, takes its largest panel's footprint for that frame, which
    /// costs a panel lying rotated on the canvas more than its frame. A frame
    /// larger than planning read, or warped far from its similarity, can need
    /// more.
    pub fn pipeline_memory(&self) -> PoolPipelineMemory {
        let reference = &self.reference;
        let (frame_pixels, footprint_pixels) = match &self.canvas_registrar {
            Some(canvas) if !crate::stack::resamples_whole_canvas() => {
                let frame = canvas.largest_frame();
                (
                    frame.0.saturating_mul(frame.1),
                    crate::registration::footprint_bound(
                        frame,
                        (reference.width, reference.height),
                        self.options.acceptance.maximum_scale_deviation,
                    ),
                )
            }
            _ => (reference.pixel_count(), reference.pixel_count()),
        };
        PoolPipelineMemory::for_frames(
            frame_pixels,
            footprint_pixels.saturating_mul(reference.channels),
            self.options.bin_factor,
        )
    }

    /// Stack a sequence of FITS or XISF paths, preparing several at once.
    ///
    /// Each frame is read, calibrated, registered and normalized on a worker
    /// thread, so reads overlap both with each other and with the integration
    /// of earlier frames. That matters most when the frames are remote: with a
    /// simulated 300ms read latency this ran 3.0x faster than a sequential
    /// loop, against 2.0x on warm local storage.
    ///
    /// `on_frame` is called once per path, in the order given, with the same
    /// outcome a sequential [`LiveStacker::push_fits`] loop would have
    /// produced — the accumulator is still fed strictly in order. That
    /// includes the errors: a path that cannot be opened, or that repeats one
    /// this stack has already taken, arrives as `Err` for that path alone and
    /// the run carries on, exactly as a loop that logged and skipped would.
    /// The returned [`PipelineReport`] counts those failures, so a caller that
    /// only checks the return value still sees a run that integrated nothing.
    ///
    /// # Cancelling
    ///
    /// Answering [`Continue::No`] stops the run, but does not reach back into
    /// reads already begun. Each worker may hold one prepared frame and be
    /// building another, so up to two frames per worker beyond the cancel
    /// point have already been opened and are finished and discarded. A read
    /// cannot be interrupted once started: a path on a stalled mount, a FIFO,
    /// or a device node will hold the call until that read returns. Cancel
    /// promptness is bounded by the slowest read already in flight, not by the
    /// callback.
    ///
    /// # Rayon
    ///
    /// From a thread in no pool, the workers prepare frames themselves and
    /// their Rayon work goes to the global pool, which `RAYON_NUM_THREADS`
    /// sizes; the derived worker count is half that pool's threads.
    ///
    /// From inside a pool, including under `pool.install(..)`, each frame is
    /// read and prepared as a task in that pool, as many at once as the
    /// workers would be, while a helper thread reads the file ahead; the
    /// calling thread integrates them in order and helps the pool while it
    /// waits, so the pool bounds all of it. See [`crate::tasks`].
    pub fn push_fits_pipelined(
        &mut self,
        paths: &[PathBuf],
        options: &PipelineOptions,
        on_frame: impl FnMut(&Path, Result<FrameDisposition>) -> Continue,
    ) -> Result<PipelineReport> {
        self.run_pipeline(
            paths,
            options,
            ComputePool(None),
            &|path| FitsFrame::open(path),
            &prepare_decoded,
            on_frame,
        )
        .map(|report| report.frames)
    }

    /// Overlap reads while keeping all image preparation and integration in
    /// the supplied Rayon pool. Call from a non-Rayon coordinator thread.
    ///
    /// Bounded scoped OS workers read FITS/XISF files through outside the
    /// pool, then submit decoding, calibration, cosmetic correction, CFA
    /// conversion, registration and normalization to it. The coordinator
    /// submits ordered integration to the same pool and invokes `on_frame` on
    /// its own thread. This preserves the sequential result without borrowing
    /// the global pool.
    ///
    /// A caller already on any Rayon worker gets a sequential fallback, even
    /// with a one-thread supplied pool. It still uses the supplied pool for
    /// preparation and integration; the callback stays on the calling thread.
    /// Cancellation, per-path errors, duplicate handling and panic propagation
    /// follow [`Self::push_fits_pipelined`]. Started reads cannot be interrupted.
    ///
    /// Unlike the legacy API, this caps explicit worker requests by the memory
    /// budget too. The estimate allows 64 bytes per reference pixel plus 16
    /// bytes per reference sample per worker (80 for mono, 112 for RGB), plus
    /// one reference-sized integrating frame. It includes detector scratch,
    /// decoded/calibrated/CFA buffers and a queued frame per worker, but excludes
    /// the caller's reference, accumulator and masters. A budget too small for
    /// one worker and its integration frame returns an error before any read.
    /// On an expanded canvas each frame is costed at its own footprint rather
    /// than the canvas; [`Self::pipeline_memory`] gives the estimate.
    ///
    /// This is a conservative estimate for reference-sized or smaller sources,
    /// not a hard allocation/RSS limit: larger source images, container codec
    /// buffers, unusual registration settings and allocator overhead can use
    /// more. No up-front header scan is imposed on remote storage. Hosts with
    /// larger sources should reserve that memory or reduce `workers` themselves.
    pub fn push_fits_pipelined_with_pool(
        &mut self,
        paths: &[PathBuf],
        options: &PipelineOptions,
        pool: &rayon::ThreadPool,
        on_frame: impl FnMut(&Path, Result<FrameDisposition>) -> Continue,
    ) -> Result<PoolPipelineReport> {
        self.run_pipeline(
            paths,
            options,
            ComputePool(Some(pool)),
            &|path| read_for(pool, path),
            &prepare_decoded,
            on_frame,
        )
    }

    /// Stack one FITS/XISF frame at a time using the supplied compute pool.
    ///
    /// This is a memory-saving alternative to [`Self::push_fits_pipelined_with_pool`].
    /// It creates no reader threads or preparation queue: each read, preparation,
    /// integration and callback finishes before the next path is read. Files
    /// are read through and callbacks run on the caller; decoding, preparation
    /// and integration enter `pool`.
    /// Calling from the same or another Rayon pool is supported, including a
    /// one-thread pool. The callback need not be `Send`.
    ///
    /// `normalized_full_scale` has the same meaning as
    /// [`PipelineOptions::normalized_full_scale`]. Duplicate handling, per-path
    /// errors, cancellation and panic propagation follow the pipelined API.
    /// A cancellation or callback panic never starts the next frame; an active
    /// read still cannot be interrupted.
    ///
    /// There is no queue budget to apply. The caller must check its available
    /// memory, accounting for the reference, accumulator and calibration masters
    /// as well as [`PoolPipelineMemory::sequential_bytes`]. The serial scratch
    /// estimate is 64 bytes per reference pixel plus 8 per reference sample,
    /// covering detector scratch and a source buffer plus conversion or
    /// registration output.
    /// It excludes persistent stack buffers and has the same reference-size,
    /// codec, registration-setting and allocator limitations as the pipeline
    /// estimate. It is not an allocation or RSS limit.
    pub fn push_fits_sequential_with_pool(
        &mut self,
        paths: &[PathBuf],
        normalized_full_scale: Option<f32>,
        pool: &rayon::ThreadPool,
        mut on_frame: impl FnMut(&Path, Result<FrameDisposition>) -> Continue,
    ) -> Result<PoolPipelineReport> {
        let started = Instant::now();
        self.require_fits_input_mode()?;
        if self.file_sessions.is_some() && normalized_full_scale.is_some() {
            return Err(Error::Calibration(
                "calibration sessions own their input sample scale; omit the pipeline override"
                    .into(),
            ));
        }
        // Calibration sessions report their own ordered execution.
        let execution = if self.file_sessions.is_some() {
            PipelineExecution::SequentialCalibrationSessions
        } else {
            PipelineExecution::SequentialRequested
        };
        if paths.is_empty() {
            return Ok(PoolPipelineReport {
                execution,
                ..PoolPipelineReport::default()
            });
        }
        let plan = self.plan_batch(paths);
        let mut report = self.run_sequentially(
            paths,
            &plan,
            normalized_full_scale,
            ComputePool(Some(pool)),
            &|path| read_for(pool, path),
            &prepare_decoded,
            &mut on_frame,
        );
        report.execution = execution;
        report.timings.elapsed = started.elapsed();
        Ok(report)
    }

    fn run_pipeline(
        &mut self,
        paths: &[PathBuf],
        options: &PipelineOptions,
        compute: ComputePool<'_>,
        read: &(impl Fn(&Path) -> Result<FitsFrame> + Sync),
        prepare: &(
             impl Fn(FitsFrame, &crate::stack::PreparationHalf<'_>, Option<f32>) -> Result<PreparedFrame>
             + Sync
         ),
        mut on_frame: impl FnMut(&Path, Result<FrameDisposition>) -> Continue,
    ) -> Result<PoolPipelineReport> {
        let started = Instant::now();
        // The frames' buffers go back to the allocator when the run ends.
        let _recycled = crate::recycle::Scope;
        self.require_fits_input_mode()?;
        if self.file_sessions.is_some() && options.normalized_full_scale.is_some() {
            return Err(Error::Calibration(
                "calibration sessions own their input sample scale; omit the pipeline override"
                    .into(),
            ));
        }
        if paths.is_empty() {
            return Ok(PoolPipelineReport::default());
        }

        let memory = self.pipeline_memory();
        // Each light is decoded and prepared at the sensor's size, before
        // any binning: the reference's size for an ordinary stack, and the
        // frame's footprint on an expanded canvas.
        let frame_bytes = memory
            .integration_bytes
            .saturating_mul((self.options.bin_factor as usize).pow(2));
        let workers = match compute.0 {
            Some(pool) => resolve_pool_workers(options, memory, pool)?,
            None => options.resolve_workers(frame_bytes),
        }
        .min(paths.len());
        // Resolve the budget before path metadata I/O, and settle duplicates
        // before workers start so neither path opens a frame it will discard.
        let plan = self.plan_batch(paths);
        if self.file_sessions.is_some() {
            let mut report = self.run_sequentially(
                paths,
                &plan,
                options.normalized_full_scale,
                compute,
                read,
                prepare,
                &mut on_frame,
            );
            report.timings.elapsed = started.elapsed();
            return Ok(report);
        }
        if compute.0.is_none() && rayon::current_thread_index().is_some() {
            let mut report = self.run_in_current_pool(
                paths,
                &plan,
                options.normalized_full_scale,
                workers,
                read,
                prepare,
                &mut on_frame,
            );
            report.timings.elapsed = started.elapsed();
            return Ok(report);
        }
        // Preparation submits Rayon work; blocking a pool thread while waiting
        // for it can starve the pool of the threads that would do it.
        if rayon::current_thread_index().is_some() {
            let mut report = self.run_sequentially(
                paths,
                &plan,
                options.normalized_full_scale,
                compute,
                read,
                prepare,
                &mut on_frame,
            );
            report.timings.elapsed = started.elapsed();
            return Ok(report);
        }

        let stop = AtomicBool::new(false);

        // One bounded channel per worker; worker `w` takes indices `w`,
        // `w + workers`, ... and the consumer reads them round-robin, so a
        // slow frame never lets a later one overtake it into the accumulator.
        // Capacity one holds a worker to the frame it has queued plus the one
        // it is building.
        let mut senders = Vec::with_capacity(workers);
        let mut receivers = Vec::with_capacity(workers);
        for _ in 0..workers {
            let (sender, receiver) = sync_channel::<Result<PreparedFrame>>(1);
            senders.push(sender);
            receivers.push(receiver);
        }

        let (preparation, mut integration) = self.split_for_pipeline();
        let mut report = PoolPipelineReport {
            workers,
            estimated_in_flight_bytes: memory.in_flight_bytes(workers),
            ..PoolPipelineReport::default()
        };

        let (_, elapsed) = timed(|| integration.prepare_accumulator());
        report.timings.integration += elapsed;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for (worker, sender) in senders.into_iter().enumerate() {
                let preparation = &preparation;
                let stop = &stop;
                let plan = &plan;
                handles.push(scope.spawn(move || {
                    prepare_worker(
                        WorkerShare {
                            worker,
                            workers,
                            paths,
                            plan,
                            preparation,
                            normalized_full_scale: options.normalized_full_scale,
                            stop,
                        },
                        sender,
                        compute,
                        read,
                        prepare,
                    )
                }));
            }

            // Integrate in order on this thread, so the accumulator sees the
            // sequential sequence.
            for (index, path) in paths.iter().enumerate() {
                let (received, waited) = timed(|| receivers[index % workers].recv());
                report.timings.coordinator_wait += waited;
                let Ok(prepared) = received else {
                    // The worker for this index is gone. Either it panicked —
                    // in which case the scope re-raises that panic when it
                    // joins, which is a truer report than anything invented
                    // here — or it stopped because the run is ending.
                    break;
                };

                let outcome = match prepared {
                    Err(error) => Err(error),
                    Ok(prepared) => {
                        let identity = match &plan[index] {
                            Planned::Prepare(identity) => identity.clone(),
                            Planned::Duplicate => unreachable!("a duplicate is never prepared"),
                        };
                        let (disposition, elapsed) =
                            compute.install(|| timed(|| integration.integrate(prepared)));
                        report.timings.integration += elapsed;
                        integration.record_input_identity(identity);
                        Ok(disposition)
                    }
                };
                report.frames.count(&outcome);

                if on_frame(path, outcome) == Continue::No {
                    break;
                }
            }

            // Reached on every exit from the loop, including an early stop and
            // a `recv` failure. A panic in `on_frame` skips it, but unwinding
            // drops the receivers, which fails the workers' sends and stops
            // them just the same — that is why the channel replaced a flag.
            stop.store(true, Ordering::Relaxed);
            drop(receivers);
            for handle in handles {
                match handle.join() {
                    Ok(timings) => {
                        report.timings.read_decode += timings.read_decode;
                        report.timings.preparation += timings.preparation;
                    }
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
        });

        report.timings.elapsed = started.elapsed();
        Ok(report)
    }

    /// Resolve every path's identity once and mark the repeats, before any of
    /// them is opened.
    fn plan_batch(&self, paths: &[PathBuf]) -> Vec<Planned> {
        let mut seen: HashSet<PathBuf> = self.input_identities();
        let plan = self.file_sessions.as_ref();
        paths
            .iter()
            .map(|path| {
                let identity = path_identity(path);
                // A light a session plan found to be another's file.
                if plan.is_some_and(|plan| plan.is_duplicate(&identity)) {
                    Planned::Duplicate
                } else if seen.insert(identity.clone()) {
                    Planned::Prepare(identity)
                } else {
                    Planned::Duplicate
                }
            })
            .collect()
    }

    /// [`Self::push_fits_pipelined`] on a pool thread: `workers` frames are
    /// read and prepared at once as tasks in the current pool and integrated
    /// in order on this thread, reporting through the same callback and
    /// refusing the same paths at the same point.
    #[allow(clippy::too_many_arguments)]
    fn run_in_current_pool(
        &mut self,
        paths: &[PathBuf],
        plan: &[Planned],
        normalized_full_scale: Option<f32>,
        workers: usize,
        read: &(impl Fn(&Path) -> Result<FitsFrame> + Sync),
        prepare: &(
             impl Fn(FitsFrame, &crate::stack::PreparationHalf<'_>, Option<f32>) -> Result<PreparedFrame>
             + Sync
         ),
        on_frame: &mut impl FnMut(&Path, Result<FrameDisposition>) -> Continue,
    ) -> PoolPipelineReport {
        let memory = self.pipeline_memory();
        let (preparation, mut integration) = self.split_for_pipeline();
        let preparation = &preparation;
        let mut report = PoolPipelineReport {
            workers,
            estimated_in_flight_bytes: memory.in_flight_bytes(workers),
            ..PoolPipelineReport::default()
        };
        let (_, elapsed) = timed(|| integration.prepare_accumulator());
        report.timings.integration += elapsed;
        crate::tasks::ahead(|ahead| {
            std::thread::scope(|scope| {
                let mut in_flight = std::collections::VecDeque::new();
                let mut next = 0;
                for (index, path) in paths.iter().enumerate() {
                    while next < paths.len() && in_flight.len() < workers {
                        let item = next;
                        let started = match plan[item] {
                            Planned::Duplicate => None,
                            Planned::Prepare(_) => Some(ahead.spawn(
                                scope,
                                || vec![paths[item].clone()],
                                move || {
                                    let (frame, reading) = timed(|| read(&paths[item]));
                                    let (prepared, preparing) = timed(|| {
                                        frame.and_then(|frame| {
                                            prepare(frame, preparation, normalized_full_scale)
                                        })
                                    });
                                    (prepared, reading, preparing)
                                },
                            )),
                        };
                        in_flight.push_back(started);
                        next += 1;
                    }
                    let started = in_flight
                        .pop_front()
                        .expect("every path is started before it is integrated");
                    let outcome = match (&plan[index], started) {
                        (Planned::Prepare(identity), Some(started)) => {
                            let (prepared, reading, preparing) = ahead.join(started);
                            report.timings.read_decode += reading;
                            report.timings.preparation += preparing;
                            prepared.map(|prepared| {
                                let (disposition, elapsed) =
                                    timed(|| integration.integrate(prepared));
                                report.timings.integration += elapsed;
                                integration.record_input_identity(identity.clone());
                                disposition
                            })
                        }
                        _ => Err(duplicate_error(path)),
                    };
                    report.frames.count(&outcome);
                    if on_frame(path, outcome) == Continue::No {
                        break;
                    }
                }
            })
        });
        report
    }

    /// The fallback taken on a Rayon pool thread, reporting through the same
    /// callback and refusing the same paths at the same point.
    #[allow(clippy::too_many_arguments)]
    fn run_sequentially(
        &mut self,
        paths: &[PathBuf],
        plan: &[Planned],
        normalized_full_scale: Option<f32>,
        compute: ComputePool<'_>,
        read: &(impl Fn(&Path) -> Result<FitsFrame> + Sync),
        prepare: &(
             impl Fn(FitsFrame, &crate::stack::PreparationHalf<'_>, Option<f32>) -> Result<PreparedFrame>
             + Sync
         ),
        on_frame: &mut impl FnMut(&Path, Result<FrameDisposition>) -> Continue,
    ) -> PoolPipelineReport {
        let mut report = PoolPipelineReport {
            workers: 1,
            execution: PipelineExecution::SequentialRayonFallback,
            estimated_in_flight_bytes: self.pipeline_memory().sequential_bytes,
            ..PoolPipelineReport::default()
        };
        if self.file_sessions.is_some() {
            report.execution = PipelineExecution::SequentialCalibrationSessions;
            for (index, path) in paths.iter().enumerate() {
                let outcome = match &plan[index] {
                    Planned::Duplicate => Err(duplicate_error(path)),
                    Planned::Prepare(identity) => {
                        let (frame, elapsed) = timed(|| read(path));
                        report.timings.read_decode += elapsed;
                        let (outcome, elapsed) = compute.install(|| {
                            timed(|| {
                                frame.and_then(|mut frame| {
                                    if let Some(scale) = normalized_full_scale {
                                        frame.rescale_declared_unit_bounds(scale);
                                    }
                                    self.push(frame)
                                })
                            })
                        });
                        report.timings.preparation += elapsed;
                        if outcome.is_ok() {
                            self.record_input_path(identity);
                        }
                        outcome
                    }
                };
                report.frames.count(&outcome);
                if on_frame(path, outcome) == Continue::No {
                    break;
                }
            }
            return report;
        }
        let (preparation, mut integration) = self.split_for_pipeline();
        let (_, elapsed) = timed(|| integration.prepare_accumulator());
        report.timings.integration += elapsed;
        for (index, path) in paths.iter().enumerate() {
            let outcome = match &plan[index] {
                Planned::Duplicate => Err(duplicate_error(path)),
                Planned::Prepare(identity) => {
                    let (frame, elapsed) = timed(|| read(path));
                    report.timings.read_decode += elapsed;
                    frame.and_then(|frame| {
                        let (prepared, elapsed) = compute.install(|| {
                            timed(|| prepare(frame, &preparation, normalized_full_scale))
                        });
                        report.timings.preparation += elapsed;
                        prepared.map(|prepared| {
                            let (disposition, elapsed) =
                                compute.install(|| timed(|| integration.integrate(prepared)));
                            report.timings.integration += elapsed;
                            integration.record_input_identity(identity.clone());
                            disposition
                        })
                    })
                }
            };
            report.frames.count(&outcome);
            if on_frame(path, outcome) == Continue::No {
                break;
            }
        }
        report
    }
}

impl PipelineReport {
    fn count(&mut self, outcome: &Result<FrameDisposition>) {
        match outcome {
            Ok(FrameDisposition::Accepted(_)) => self.integrated += 1,
            Ok(FrameDisposition::Rejected(_)) => self.rejected += 1,
            Err(_) => self.failed += 1,
        }
    }
}

fn duplicate_error(path: &Path) -> Error {
    Error::Stack(format!(
        "FITS frame {} has already been used by this stack",
        path.display()
    ))
}

/// Prepare this worker's share of the batch, stopping as soon as the consumer
/// has gone or the run has been cancelled.
/// One worker's share of a batch: which indices it owns and everything it
/// needs to prepare them.
struct WorkerShare<'a> {
    worker: usize,
    workers: usize,
    paths: &'a [PathBuf],
    plan: &'a [Planned],
    preparation: &'a crate::stack::PreparationHalf<'a>,
    normalized_full_scale: Option<f32>,
    stop: &'a AtomicBool,
}

fn prepare_worker(
    share: WorkerShare<'_>,
    sender: SyncSender<Result<PreparedFrame>>,
    compute: ComputePool<'_>,
    read: &(impl Fn(&Path) -> Result<FitsFrame> + Sync),
    prepare: &(
         impl Fn(FitsFrame, &crate::stack::PreparationHalf<'_>, Option<f32>) -> Result<PreparedFrame>
         + Sync
     ),
) -> PipelineTimings {
    let WorkerShare {
        worker,
        workers,
        paths,
        plan,
        preparation,
        normalized_full_scale,
        stop,
    } = share;
    let mut timings = PipelineTimings::default();
    let mut index = worker;
    while index < paths.len() {
        // Checked before the open, so a cancelled run starts no further read.
        // It cannot reach into one already begun; see `push_fits_pipelined`.
        if stop.load(Ordering::Relaxed) {
            return timings;
        }
        let outcome = match &plan[index] {
            Planned::Duplicate => Err(duplicate_error(&paths[index])),
            Planned::Prepare(_) => {
                let (frame, elapsed) = timed(|| read(&paths[index]));
                #[cfg(feature = "gpu")]
                if preparation.options.gpu.trace {
                    eprintln!(
                        "seiza-stacking gpu: read frame {index}: {:.1} ms",
                        elapsed.as_secs_f64() * 1000.0
                    );
                }
                timings.read_decode += elapsed;
                frame.and_then(|frame| {
                    let (prepared, elapsed) = compute
                        .install(|| timed(|| prepare(frame, preparation, normalized_full_scale)));
                    timings.preparation += elapsed;
                    prepared
                })
            }
        };
        // A closed channel means the consumer has stopped or unwound; there is
        // nobody left to hand this to.
        if sender.send(outcome).is_err() {
            return timings;
        }
        index += workers;
    }
    timings
}

/// Calibrate, register and normalize a decoded frame in the compute pool.
fn prepare_decoded(
    mut frame: FitsFrame,
    half: &crate::stack::PreparationHalf<'_>,
    normalized_full_scale: Option<f32>,
) -> Result<PreparedFrame> {
    #[cfg(feature = "gpu")]
    let mut trace = crate::gpu::Trace::new(half.options.gpu.trace);
    if let Some(full_scale) = normalized_full_scale {
        frame.rescale_declared_unit_bounds(full_scale);
    }
    // Before the clip mask, so the mask covers the pixels that are kept.
    half.options.trim_overscan(&mut frame)?;
    // Recorded after the rescale, which a replay repeats.
    let source = crate::replay::FrameSource::of(&frame);
    let acquisition = frame.acquisition();
    let comet = match half.comet.map(|comet| comet.place(&frame)) {
        Some(Err(reason)) => return Ok(PreparedFrame::Rejected(reason)),
        Some(Ok(shift)) => half.comet.map(|comet| comet.placement(shift)),
        None => None,
    };
    let clipped = half
        .options
        .track_clipping
        .then(|| crate::saturation::raw_clip_mask(&frame))
        .flatten();
    #[cfg(feature = "gpu")]
    trace.mark("raw clipping");
    let (frame, cfa) = match crate::stack::prepare_light(
        frame,
        half.calibration,
        &half.options.match_tolerances,
        half.options,
    ) {
        Ok(prepared) => prepared,
        Err(failure) => return Ok(PreparedFrame::Rejected(failure.rejection())),
    };
    #[cfg(feature = "gpu")]
    trace.mark("calibration");
    let prepared = prepare_frame(
        half.reference,
        crate::stack::FrameRegistration {
            registrar: half.registrar,
            canvas: half.canvas_registrar,
            known: crate::expand::registration_for(
                half.planned_registrations,
                frame.source.as_ref(),
            )?,
            comet,
            photometry: half.reference_photometry,
            #[cfg(feature = "gpu")]
            fit_tiles: half.fit_tiles,
        },
        half.options,
        half.reference_noise,
        frame.image,
        cfa,
        half.frame_cache.filter(|_| source.is_some()),
        crate::stack::developed_clip_mask(clipped, cfa, half.options),
    )?
    .with_source(source, acquisition);
    #[cfg(feature = "gpu")]
    {
        trace.mark("register and normalize");
        trace.print("prepare decoded");
    }
    Ok(prepared)
}

#[cfg(test)]
#[path = "pipeline_pool_tests.rs"]
mod pool_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CalibrationMasters, StackOptions};
    use std::io::Write;

    fn card(out: &mut Vec<u8>, text: &str) {
        let mut bytes = text.as_bytes().to_vec();
        assert!(bytes.len() <= 80, "card too long: {text}");
        bytes.resize(80, b' ');
        out.extend_from_slice(&bytes);
    }

    /// A dithered star field, big enough for registration to have real work
    /// and small enough to stay a unit test.
    fn write_frame(path: &Path, frame: usize) {
        write_frame_with(path, frame, false);
    }

    /// Row of the satellite trail [`write_frame_with`] can draw.
    const TRAIL_ROW: usize = 80;

    /// [`write_frame`], optionally with a bright satellite trail across
    /// [`TRAIL_ROW`].
    fn write_frame_with(path: &Path, frame: usize, trail: bool) {
        let (width, height) = (192usize, 160usize);
        let stars: Vec<(f32, f32, f32)> = (0..24)
            .map(|index| {
                let x = ((index * 7919) % 1000) as f32 / 1000.0 * (width as f32 - 24.0) + 12.0;
                let y = ((index * 6271) % 1000) as f32 / 1000.0 * (height as f32 - 24.0) + 12.0;
                (x, y, 6000.0 + ((index * 37) % 41) as f32 * 300.0)
            })
            .collect();
        let (dx, dy) = (
            ((frame * 13) % 5) as f32 - 2.0,
            ((frame * 7) % 3) as f32 - 1.0,
        );
        let mut header = Vec::new();
        card(&mut header, "SIMPLE  =                    T");
        card(&mut header, "BITPIX  =                   16");
        card(&mut header, "NAXIS   =                    2");
        card(&mut header, &format!("NAXIS1  = {width:>20}"));
        card(&mut header, &format!("NAXIS2  = {height:>20}"));
        card(&mut header, "BZERO   =                32768");
        card(&mut header, "IMAGETYP= 'LIGHT   '");
        card(&mut header, "EXPTIME =                 60.0");
        card(&mut header, "END");
        header.resize(header.len().div_ceil(2880) * 2880, b' ');

        let mut body = Vec::with_capacity(width * height * 2);
        for y in 0..height {
            for x in 0..width {
                let noise = ((x * 17 + y * 31 + frame * 11) % 23) as f32 * 1.5;
                let mut value = 1000.0 + noise;
                if trail && y.abs_diff(TRAIL_ROW) <= 1 && (8..184).contains(&x) {
                    value += 20000.0;
                }
                for (star_x, star_y, brightness) in &stars {
                    let ddx = x as f32 - (star_x + dx);
                    let ddy = y as f32 - (star_y + dy);
                    let r2 = ddx.mul_add(ddx, ddy * ddy);
                    if r2 < 40.0 {
                        value += brightness * (-r2 / 3.2).exp();
                    }
                }
                let stored = value.clamp(0.0, 65535.0) as u16;
                body.extend_from_slice(&((stored as i32 - 32768) as i16).to_be_bytes());
            }
        }
        body.resize(body.len().div_ceil(2880) * 2880, 0);

        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(&header).unwrap();
        file.write_all(&body).unwrap();
    }

    pub(super) fn frame_set(count: usize) -> (tempfile::TempDir, Vec<PathBuf>) {
        let directory = tempfile::tempdir().unwrap();
        let paths: Vec<PathBuf> = (0..count)
            .map(|frame| {
                let path = directory.path().join(format!("light_{frame:03}.fits"));
                write_frame(&path, frame);
                path
            })
            .collect();
        (directory, paths)
    }

    /// Compare as raw bits, so a masked `NaN` counts as equal to itself and
    /// any drift in the low bits is caught rather than tolerated.
    pub(super) fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// The median of the trail row, which stars barely touch.
    fn trail_row_median(image: &crate::LinearImage) -> f32 {
        let mut row = image.data[TRAIL_ROW * image.width + 20..TRAIL_ROW * image.width + 170]
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .collect::<Vec<_>>();
        row.sort_by(f32::total_cmp);
        row[row.len() / 2]
    }

    fn trailed_reference_set() -> (tempfile::TempDir, Vec<PathBuf>) {
        let (directory, paths) = frame_set(8);
        write_frame_with(&paths[0], 0, true);
        (directory, paths)
    }

    #[test]
    fn reintegration_rejects_a_trail_the_live_pass_admitted_in_the_reference() {
        let (_directory, paths) = trailed_reference_set();
        let mut stacker =
            LiveStacker::open_fits(&paths[0], None, None, None, None, StackOptions::default())
                .unwrap();
        let report = stacker
            .push_fits_pipelined(&paths[1..], &concurrent(3), |_, _| Continue::Yes)
            .unwrap();
        assert_eq!(report.integrated, 7);
        assert_eq!(stacker.snapshot().unwrap().accepted_frames, 8);
        assert_eq!(stacker.reintegration_unavailable(), None);

        let live = stacker.snapshot().unwrap();
        assert!(
            trail_row_median(&live.image) > 2500.0,
            "the live pass keeps the reference trail"
        );
        let mut reads = Vec::new();
        let replayed = stacker
            .reintegrate(
                &crate::BatchStackOptions::default(),
                |pass, index, count| {
                    reads.push((pass, index, count));
                },
            )
            .unwrap();
        assert!(
            trail_row_median(&replayed.snapshot.image) < 1100.0,
            "reintegration rejects the trail: {}",
            trail_row_median(&replayed.snapshot.image)
        );
        let trail_sample = TRAIL_ROW * replayed.snapshot.image.width + 100;
        assert_eq!(replayed.snapshot.rejected_samples[trail_sample], 1);
        assert_eq!(replayed.snapshot.accepted_frames, 8);
        // Each frame is read whole once, to fit its normalization and keep
        // it in the cache, then in bands, with the frame indices spread
        // over the bands.
        let expected = [
            crate::BatchStackPass::Estimate,
            crate::BatchStackPass::Integrate,
        ]
        .into_iter()
        .flat_map(|pass| (0..8).map(move |index| (pass, index, 8)))
        .collect::<Vec<_>>();
        assert_eq!(reads, expected);
        // The whole-frame passes read every frame on each of the three.
        let mut reads = Vec::new();
        let (whole_frames, _) = stacker
            .replay_with(
                &crate::BatchStackOptions::default(),
                None,
                |pass, index, count| reads.push((pass, index, count)),
                false,
            )
            .unwrap();
        assert_same_stack(&whole_frames, &replayed);
        assert_eq!(reads.len(), 24);
        assert_eq!(reads[0], (crate::BatchStackPass::Estimate, 0, 8));
        assert_eq!(reads[8], (crate::BatchStackPass::Refine, 0, 8));
        assert_eq!(reads[16], (crate::BatchStackPass::Integrate, 0, 8));
        // Reintegration leaves the live stack untouched.
        assert_eq!(
            bits(&stacker.snapshot().unwrap().image.data),
            bits(&live.image.data)
        );

        // Sequential pushes record the same ledger and replay identically.
        let mut sequential =
            LiveStacker::open_fits(&paths[0], None, None, None, None, StackOptions::default())
                .unwrap();
        for path in &paths[1..] {
            sequential.push_fits(path).unwrap();
        }
        let sequential = sequential
            .reintegrate(&crate::BatchStackOptions::default(), |_, _, _| {})
            .unwrap();
        assert_eq!(
            bits(&sequential.snapshot.image.data),
            bits(&replayed.snapshot.image.data)
        );
    }

    /// The intensity-weighted centroid of the brightest pixel's 7×7
    /// neighbourhood above `background`, scaled back to reference pixels.
    fn brightest_centroid(image: &crate::LinearImage, background: f32, scale: f64) -> (f64, f64) {
        let (mut best, mut best_index) = (f32::NEG_INFINITY, 0);
        for (index, &value) in image.data.iter().enumerate() {
            if value.is_finite() && value > best {
                (best, best_index) = (value, index);
            }
        }
        let (cx, cy) = (best_index % image.width, best_index / image.width);
        let radius = 3 * scale as usize;
        let (mut sum, mut sx, mut sy) = (0.0, 0.0, 0.0);
        for y in cy - radius..=cy + radius {
            for x in cx - radius..=cx + radius {
                let value = f64::from((image.data[y * image.width + x] - background).max(0.0));
                sum += value;
                sx += value * x as f64;
                sy += value * y as f64;
            }
        }
        // Output pixel k centres on reference coordinate (k + 0.5) / s - 0.5.
        (
            (sx / sum + 0.5) / scale - 0.5,
            (sy / sum + 0.5) / scale - 0.5,
        )
    }

    fn drizzle_stack() -> (tempfile::TempDir, LiveStacker) {
        let (directory, paths) = trailed_reference_set();
        let mut stacker =
            LiveStacker::open_fits(&paths[0], None, None, None, None, StackOptions::default())
                .unwrap();
        for path in &paths[1..] {
            stacker.push_fits(path).unwrap();
        }
        (directory, stacker)
    }

    #[test]
    fn unit_scale_drizzle_matches_the_reintegration_and_rejects_the_trail() {
        let (_directory, stacker) = drizzle_stack();
        let (integrated, drizzled) = stacker
            .reintegrate_drizzled(
                &crate::BatchStackOptions::default(),
                &crate::DrizzleOptions {
                    scale: 1,
                    drop_shrink: Some(1.0),
                },
                |_, _, _| {},
            )
            .unwrap();
        let reference = &integrated.snapshot.image;
        let image = &drizzled.image;
        assert_eq!(
            (image.width, image.height, image.channels),
            (reference.width, reference.height, reference.channels)
        );
        // The frames move by whole pixels, so each full-size drop lands on
        // one output pixel, as the registered sample does.
        let mut differences = (8..reference.height - 8)
            .flat_map(|y| (8..reference.width - 8).map(move |x| y * reference.width + x))
            .map(|index| (image.data[index] - reference.data[index]).abs())
            .collect::<Vec<_>>();
        differences.sort_by(f32::total_cmp);
        let median = differences[differences.len() / 2];
        assert!(median < 0.5, "median difference {median}");
        assert!(
            trail_row_median(image) < 1100.0,
            "the drizzle leaves out the samples the integration rejected"
        );
        let (x, y) = brightest_centroid(image, 1010.0, 1.0);
        let (expected_x, expected_y) = brightest_centroid(reference, 1010.0, 1.0);
        assert!((x - expected_x).abs() < 1.0e-3 && (y - expected_y).abs() < 1.0e-3);
    }

    #[test]
    fn double_scale_drizzle_keeps_flux_and_star_positions() {
        let (_directory, stacker) = drizzle_stack();
        let (integrated, drizzled) = stacker
            .reintegrate_drizzled(
                &crate::BatchStackOptions::default(),
                &crate::DrizzleOptions {
                    scale: 2,
                    ..crate::DrizzleOptions::default()
                },
                |_, _, _| {},
            )
            .unwrap();
        let reference = &integrated.snapshot.image;
        let image = &drizzled.image;
        assert_eq!(drizzled.scale, 2);
        assert_eq!(
            (image.width, image.height),
            (reference.width * 2, reference.height * 2)
        );
        // Surface brightness is kept: each reference pixel's four output
        // pixels average to about its value.
        let interior = |width: usize, height: usize, margin: usize| {
            (margin..height - margin)
                .flat_map(move |y| (margin..width - margin).map(move |x| (x, y)))
        };
        let mean = |values: &mut dyn Iterator<Item = f32>| {
            let (sum, count) = values.fold((0.0_f64, 0_usize), |(sum, count), value| {
                (sum + f64::from(value), count + 1)
            });
            sum / count as f64
        };
        let reference_mean = mean(
            &mut interior(reference.width, reference.height, 8)
                .map(|(x, y)| reference.data[y * reference.width + x]),
        );
        let drizzled_mean = mean(
            &mut interior(image.width, image.height, 16)
                .map(|(x, y)| image.data[y * image.width + x]),
        );
        assert!(
            (drizzled_mean / reference_mean - 1.0).abs() < 0.002,
            "{drizzled_mean} vs {reference_mean}"
        );
        let (x, y) = brightest_centroid(image, 1010.0, 2.0);
        let (expected_x, expected_y) = brightest_centroid(reference, 1010.0, 1.0);
        assert!(
            (x - expected_x).abs() < 0.05 && (y - expected_y).abs() < 0.05,
            "({x}, {y}) vs ({expected_x}, {expected_y})"
        );
        // The trail the integration rejected stays out at the finer scale.
        let mut trail = image.data
            [TRAIL_ROW * 2 * image.width + 40..TRAIL_ROW * 2 * image.width + 340]
            .to_vec();
        trail.sort_by(f32::total_cmp);
        assert!(trail[trail.len() / 2] < 1100.0);
        assert!(drizzled.weight.data.iter().all(|&weight| weight > 0.0));
    }

    #[test]
    fn reintegration_cleans_the_cache_and_refuses_invalid_scratch() {
        let (directory, paths) = trailed_reference_set();
        let mut stacker =
            LiveStacker::open_fits(&paths[0], None, None, None, None, StackOptions::default())
                .unwrap();
        for path in &paths[1..] {
            stacker.push_fits(path).unwrap();
        }
        let reintegrate = |scratch_directory: PathBuf| {
            stacker
                .reintegrate(
                    &crate::BatchStackOptions {
                        scratch_directory: Some(scratch_directory),
                        ..crate::BatchStackOptions::default()
                    },
                    |_, _, _| {},
                )
                .unwrap()
        };
        let scratch = directory.path().join("scratch");
        std::fs::create_dir(&scratch).unwrap();
        let cached = reintegrate(scratch.clone());
        // The cache cleans up after itself.
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        // An explicitly selected unusable directory must not silently
        // switch a large mosaic to the higher-memory whole-frame path.
        let error = stacker
            .reintegrate(
                &crate::BatchStackOptions {
                    scratch_directory: Some(directory.path().join("missing")),
                    ..crate::BatchStackOptions::default()
                },
                |_, _, _| {},
            )
            .unwrap_err();
        assert!(error.to_string().contains("scratch directory"), "{error}");
        assert_eq!(cached.snapshot.accepted_frames, stacker.accepted_frames);
    }

    #[test]
    fn reintegration_survives_a_saved_context_and_refuses_changed_sources() {
        let (directory, paths) = trailed_reference_set();
        let mut stacker =
            LiveStacker::open_fits(&paths[0], None, None, None, None, StackOptions::default())
                .unwrap();
        for path in &paths[1..] {
            stacker.push_fits(path).unwrap();
        }
        let before = stacker
            .reintegrate(&crate::BatchStackOptions::default(), |_, _, _| {})
            .unwrap();
        let context = directory.path().join("stack.seiza-stack");
        stacker.save_context(&context).unwrap();
        let restored = LiveStacker::open_context(&context).unwrap();
        let after = restored
            .reintegrate(&crate::BatchStackOptions::default(), |_, _, _| {})
            .unwrap();
        assert_eq!(
            bits(&after.snapshot.image.data),
            bits(&before.snapshot.image.data)
        );

        // A source rewritten after stacking is refused rather than mixed in.
        std::thread::sleep(std::time::Duration::from_millis(20));
        write_frame_with(&paths[3], 30, false);
        let error = restored
            .reintegrate(&crate::BatchStackOptions::default(), |_, _, _| {})
            .unwrap_err();
        assert!(
            error.to_string().contains("changed since it was stacked"),
            "{error}"
        );
    }

    #[test]
    fn reintegration_follows_calibration_sets_it_can_reload() {
        let (_directory, paths) = trailed_reference_set();
        let mut stacker =
            LiveStacker::open_fits(&paths[0], None, None, None, None, StackOptions::default())
                .unwrap();
        stacker.push_fits(&paths[1]).unwrap();
        stacker.push_fits(&paths[2]).unwrap();
        // A swap loaded from paths keeps earlier frames replayable.
        stacker
            .set_calibration_from_fits_paths(None, None, None, None)
            .unwrap();
        stacker.push_fits(&paths[3]).unwrap();
        stacker.push_fits(&paths[4]).unwrap();
        assert_eq!(stacker.reintegration_unavailable(), None);
        stacker
            .reintegrate(&crate::BatchStackOptions::default(), |_, _, _| {})
            .unwrap();

        // Masters supplied in memory cannot be reloaded once replaced.
        let mut in_memory = stacker_from(&paths[0]);
        in_memory.push_fits(&paths[1]).unwrap();
        in_memory.set_calibration(constant_bias(10.0)).unwrap();
        in_memory.push_fits(&paths[2]).unwrap();
        let reason = in_memory.reintegration_unavailable().unwrap();
        assert!(reason.contains("masters supplied in memory"), "{reason}");
        assert!(
            in_memory
                .reintegrate(&crate::BatchStackOptions::default(), |_, _, _| {})
                .is_err()
        );

        // A stack built from pixels has no files to replay.
        let pixels = LiveStacker::from_linear(
            FitsFrame::open(&paths[0])
                .unwrap()
                .into_prepared()
                .unwrap()
                .image,
            StackOptions::default(),
        )
        .unwrap();
        assert!(pixels.reintegration_unavailable().is_some());
    }

    /// Options like the command line's defaults, which take every path a
    /// replay can: Lanczos-3, a quadratic warp, inverse-noise weights, and
    /// backgrounds refitted against an integrated reference.
    fn command_line_options() -> StackOptions {
        let mut options = StackOptions {
            normalization: crate::NormalizationMode::LocalBackground { tile_size: 64 },
            interpolation: crate::Interpolation::Lanczos3,
            weighting: crate::FrameWeighting::inverse_noise_variance(),
            ..StackOptions::default()
        };
        options.registration.model = crate::RegistrationModel::Quadratic;
        options
    }

    /// The frame images kept in the one directory a stack retaining frames
    /// made inside `scratch`, sorted. Each file of background samples there
    /// must lie beside its frame's image.
    pub(super) fn retained_files(scratch: &Path) -> Vec<String> {
        let (samples, images) = kept_files(scratch);
        for name in &samples {
            let image = name.replace(".samples", ".f32");
            assert!(images.contains(&image), "{name} is kept without {image}");
        }
        images
    }

    /// The files of background samples kept in `scratch`'s one directory,
    /// sorted.
    pub(super) fn retained_samples(scratch: &Path) -> Vec<String> {
        kept_files(scratch).0
    }

    /// The files of background samples, and the others, in `scratch`'s one
    /// directory, each sorted.
    fn kept_files(scratch: &Path) -> (Vec<String>, Vec<String>) {
        let directories = std::fs::read_dir(scratch)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect::<Vec<_>>();
        assert_eq!(directories.len(), 1, "{directories:?}");
        let mut names = std::fs::read_dir(&directories[0])
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        names.sort();
        names
            .into_iter()
            .partition(|name| name.ends_with(".samples"))
    }

    /// The names of the files kept for these admitted frames, sorted.
    pub(super) fn frame_files(frames: impl IntoIterator<Item = usize>) -> Vec<String> {
        let mut names = frames
            .into_iter()
            .map(|index| format!("frame-{index}.f32"))
            .collect::<Vec<_>>();
        names.sort();
        names
    }

    /// Run `work` with `paths` unreadable where permissions can stop a read,
    /// so a replay that opened a source would fail. Root, and systems
    /// without Unix permissions, run it as it is.
    pub(super) fn without_reading<T>(paths: &[PathBuf], work: impl FnOnce() -> T) -> T {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let set = |mode| {
                for path in paths {
                    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
                }
            };
            set(0o000);
            let result = work();
            set(0o644);
            result
        }
        #[cfg(not(unix))]
        {
            let _ = paths;
            work()
        }
    }

    pub(super) fn assert_same_stack(
        left: &crate::BatchStackResult,
        right: &crate::BatchStackResult,
    ) {
        let (left, right) = (&left.snapshot, &right.snapshot);
        assert_eq!(bits(&left.image.data), bits(&right.image.data));
        assert_eq!(bits(&left.variance.data), bits(&right.variance.data));
        assert_eq!(left.coverage, right.coverage);
        assert_eq!(left.rejected_samples, right.rejected_samples);
    }

    #[test]
    fn retained_frames_replay_bit_identically_without_reading_sources() {
        for options in [StackOptions::default(), command_line_options()] {
            let (directory, paths) = trailed_reference_set();
            let scratch = directory.path().join("scratch");
            std::fs::create_dir(&scratch).unwrap();
            let stack = |retain: bool| {
                let mut stacker =
                    LiveStacker::open_fits(&paths[0], None, None, None, None, options.clone())
                        .unwrap();
                if retain {
                    stacker
                        .retain_frames_for_reintegration(Some(&scratch))
                        .unwrap();
                }
                let report = stacker
                    .push_fits_pipelined(&paths[1..], &concurrent(3), |_, _| Continue::Yes)
                    .unwrap();
                assert_eq!(report.integrated, 7);
                stacker
            };
            let retained = stack(true);
            let fresh = stack(false);
            // A file for every admitted frame, the reference's too, and none
            // left from frames waiting to learn whether they were admitted;
            // under local background normalization, with the samples its
            // fit reads beside each.
            assert_eq!(retained_files(&scratch), frame_files(0..8));
            let samples = match options.normalization {
                crate::NormalizationMode::LocalBackground { .. } => (0..8)
                    .map(|index| format!("frame-{index}.samples"))
                    .collect::<Vec<_>>(),
                _ => Vec::new(),
            };
            assert_eq!(retained_samples(&scratch), samples);

            let batch = crate::BatchStackOptions::default();
            let expected = fresh.reintegrate(&batch, |_, _, _| {}).unwrap();
            let replayed = without_reading(&paths, || {
                retained.reintegrate(&batch, |_, _, _| {}).unwrap()
            });
            assert_same_stack(&replayed, &expected);

            // The drizzle still reads each calibrated source in its final pass.
            let drizzle = crate::DrizzleOptions {
                scale: 2,
                ..crate::DrizzleOptions::default()
            };
            let (integrated, drizzled) = retained
                .reintegrate_drizzled(&batch, &drizzle, |_, _, _| {})
                .unwrap();
            let (expected_integrated, expected_drizzled) = fresh
                .reintegrate_drizzled(&batch, &drizzle, |_, _, _| {})
                .unwrap();
            assert_same_stack(&integrated, &expected_integrated);
            assert_same_stack(&integrated, &expected);
            assert_eq!(
                bits(&drizzled.image.data),
                bits(&expected_drizzled.image.data)
            );
            assert_eq!(
                bits(&drizzled.weight.data),
                bits(&expected_drizzled.weight.data)
            );

            // Frames pushed one at a time are kept the same way.
            let mut sequential =
                LiveStacker::open_fits(&paths[0], None, None, None, None, options.clone()).unwrap();
            sequential
                .retain_frames_for_reintegration(Some(&scratch))
                .unwrap();
            for path in &paths[1..] {
                sequential.push_fits(path).unwrap();
            }
            let replayed = without_reading(&paths, || {
                sequential.reintegrate(&batch, |_, _, _| {}).unwrap()
            });
            assert_same_stack(&replayed, &expected);

            // Dropping a stacker removes its files.
            drop(retained);
            drop(sequential);
            assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        }
    }

    /// Reading the scratch files in bands gives what reading every frame
    /// whole on each pass gives, with and without a drizzle, equally and
    /// inversely weighted, normalized as recorded or refitted, whatever the
    /// band height.
    #[test]
    fn banded_replay_matches_the_whole_frame_passes_bit_for_bit() {
        let mut command_line = command_line_options();
        command_line.normalization = crate::NormalizationMode::LocalBackground { tile_size: 32 };
        for options in [StackOptions::default(), command_line] {
            let (directory, paths) = trailed_reference_set();
            let scratch = directory.path().join("scratch");
            std::fs::create_dir(&scratch).unwrap();
            let mut stacker =
                LiveStacker::open_fits(&paths[0], None, None, None, None, options.clone()).unwrap();
            stacker
                .retain_frames_for_reintegration(Some(&scratch))
                .unwrap();
            let report = stacker
                .push_fits_pipelined(&paths[1..], &concurrent(3), |_, _| Continue::Yes)
                .unwrap();
            assert_eq!(report.integrated, 7);
            let drizzle = crate::DrizzleOptions {
                scale: 2,
                ..crate::DrizzleOptions::default()
            };
            let whole = crate::BatchStackOptions::default();
            let (expected, _) = stacker
                .replay_with(&whole, None, |_, _, _| {}, false)
                .unwrap();
            let (expected_integrated, expected_drizzled) = stacker
                .replay_with(&whole, Some(&drizzle), |_, _, _| {}, false)
                .unwrap();
            let expected_drizzled = expected_drizzled.unwrap();
            assert_same_stack(&expected_integrated, &expected);
            // Two bands of 8 frames of 192 pixels: one row, 7 rows, all; and
            // with the default memory, which also drizzles four frames at
            // once, where the others drizzle one or two.
            let default_memory = crate::BatchStackOptions::default().band_memory_bytes;
            for band_memory_bytes in [1, 7, 160]
                .map(|rows| 2 * 8 * 192 * 4 * rows)
                .into_iter()
                .chain([default_memory])
            {
                let banded = crate::BatchStackOptions {
                    band_memory_bytes,
                    ..crate::BatchStackOptions::default()
                };
                let mut passes = Vec::new();
                let replayed = without_reading(&paths, || {
                    stacker
                        .reintegrate(&banded, |pass, _, _| passes.push(pass))
                        .unwrap()
                });
                assert_same_stack(&replayed, &expected);
                // The bands ran: no frame was read for a pass of its own.
                assert!(!passes.contains(&crate::BatchStackPass::Refine));
                assert_eq!(replayed.frames.len(), expected.frames.len());
                for (left, right) in replayed.frames.iter().zip(&expected.frames) {
                    assert_eq!(left.finite_samples, right.finite_samples);
                    assert_eq!(left.integrated_samples, right.integrated_samples);
                }
                let (integrated, drizzled) = stacker
                    .reintegrate_drizzled(&banded, &drizzle, |_, _, _| {})
                    .unwrap();
                assert_same_stack(&integrated, &expected);
                assert_eq!(
                    bits(&drizzled.image.data),
                    bits(&expected_drizzled.image.data)
                );
                assert_eq!(
                    bits(&drizzled.weight.data),
                    bits(&expected_drizzled.weight.data)
                );
            }
        }
    }

    #[test]
    fn frames_turned_away_after_registration_leave_no_retained_file() {
        let (directory, paths) = frame_set(5);
        let scratch = directory.path().join("scratch");
        std::fs::create_dir(&scratch).unwrap();
        // Every frame moved against the reference leaves an empty border, so
        // none integrates all of its samples: each is turned away after its
        // registered image was written.
        let mut options = StackOptions::default();
        options.acceptance.minimum_integrated_fraction = 1.0;
        let mut stacker =
            LiveStacker::open_fits(&paths[0], None, None, None, None, options).unwrap();
        stacker
            .retain_frames_for_reintegration(Some(&scratch))
            .unwrap();
        let mut reasons = Vec::new();
        let report = stacker
            .push_fits_pipelined(&paths[1..], &concurrent(2), |_, outcome| {
                if let Ok(FrameDisposition::Rejected(reason)) = outcome {
                    reasons.push(reason);
                }
                Continue::Yes
            })
            .unwrap();
        assert_eq!(report.rejected, 4);
        assert!(
            reasons.iter().all(|reason| matches!(
                reason,
                crate::FrameRejectionReason::InsufficientIntegratedSamples { .. }
            )),
            "{reasons:?}"
        );
        assert_eq!(retained_files(&scratch), frame_files([0]));
    }

    #[test]
    fn a_resumed_stack_retains_later_frames_and_replays_the_same() {
        let (directory, paths) = trailed_reference_set();
        let scratch = directory.path().join("scratch");
        std::fs::create_dir(&scratch).unwrap();
        let open = || {
            LiveStacker::open_fits(&paths[0], None, None, None, None, command_line_options())
                .unwrap()
        };
        let mut first = open();
        for path in &paths[1..4] {
            first.push_fits(path).unwrap();
        }
        let context = directory.path().join("stack.seiza-stack");
        first.save_context(&context).unwrap();
        let mut resumed = LiveStacker::open_context(&context).unwrap();
        resumed
            .retain_frames_for_reintegration(Some(&scratch))
            .unwrap();
        let report = resumed
            .push_fits_pipelined(&paths[4..], &concurrent(2), |_, _| Continue::Yes)
            .unwrap();
        assert_eq!(report.integrated, 4);
        // The reference, prepared in the context, and the frames pushed
        // since; the three admitted before the checkpoint are not kept.
        assert_eq!(retained_files(&scratch), frame_files([0, 4, 5, 6, 7]));

        let mut whole = open();
        for path in &paths[1..] {
            whole.push_fits(path).unwrap();
        }
        let batch = crate::BatchStackOptions::default();
        let expected = whole.reintegrate(&batch, |_, _, _| {}).unwrap();
        let replayed = resumed.reintegrate(&batch, |_, _, _| {}).unwrap();
        assert_same_stack(&replayed, &expected);
        // The replay kept the frames it had to prepare, so the next one reads
        // every frame from the scratch directory.
        assert_eq!(retained_files(&scratch), frame_files(0..8));
        let again = without_reading(&paths, || {
            resumed.reintegrate(&batch, |_, _, _| {}).unwrap()
        });
        assert_same_stack(&again, &expected);
    }

    /// Options that force the channel handoff whatever the host's core count.
    /// A derived count is 1 on a 2-vCPU runner, which would send these tests
    /// down the sequential fallback and quietly stop testing the concurrency.
    pub(super) fn concurrent(workers: usize) -> PipelineOptions {
        PipelineOptions {
            workers: Some(workers),
            ..PipelineOptions::default()
        }
    }

    pub(super) fn stacker_from(reference: &Path) -> LiveStacker {
        LiveStacker::new(
            FitsFrame::open(reference).unwrap(),
            CalibrationMasters::default(),
            StackOptions::default(),
        )
        .unwrap()
    }

    pub(super) fn constant_bias(value: f32) -> CalibrationMasters {
        CalibrationMasters::new(
            Some(crate::LinearImage::new(192, 160, 1, vec![value; 192 * 160]).unwrap()),
            None,
            None,
        )
        .unwrap()
    }

    /// A multi-session stack pushes each session as a batch with its own
    /// masters. The pipelined batches must land bit-identically to the same
    /// sequence of sequential pushes and swaps.
    #[test]
    fn a_two_batch_calibration_swap_is_bit_identical_to_a_sequential_one() {
        let (_directory, paths) = frame_set(7);

        let mut sequential = stacker_from(&paths[0]);
        sequential.set_calibration(constant_bias(100.0)).unwrap();
        for path in &paths[1..4] {
            sequential.push_fits(path).unwrap();
        }
        sequential.set_calibration(constant_bias(300.0)).unwrap();
        for path in &paths[4..] {
            sequential.push_fits(path).unwrap();
        }
        let expected = sequential.snapshot().unwrap();

        let mut pipelined = stacker_from(&paths[0]);
        pipelined.set_calibration(constant_bias(100.0)).unwrap();
        let _ = pipelined
            .push_fits_pipelined(&paths[1..4], &concurrent(3), |_, disposition| {
                disposition.unwrap();
                Continue::Yes
            })
            .unwrap();
        pipelined.set_calibration(constant_bias(300.0)).unwrap();
        let _ = pipelined
            .push_fits_pipelined(&paths[4..], &concurrent(3), |_, disposition| {
                disposition.unwrap();
                Continue::Yes
            })
            .unwrap();
        let actual = pipelined.snapshot().unwrap();

        assert_eq!(actual.accepted_frames, expected.accepted_frames);
        assert_eq!(
            bits(&actual.image.data),
            bits(&expected.image.data),
            "batched session swaps must match sequential swaps bit for bit"
        );
        assert_eq!(pipelined.input_paths(), sequential.input_paths());
    }

    /// A mismatched master set must fail at the swap, not as a rejection of
    /// every frame in the following session.
    #[test]
    fn a_session_swap_is_not_judged_against_the_reference_frame() {
        // The bug this guards against: a hundred-frame stack spanning nights
        // died at its first session boundary because set_calibration checked
        // the incoming flat against the REFERENCE light's rotator angle. The
        // reference is already integrated; a session's masters calibrate only
        // the frames pushed while they are active, and each of those is
        // validated individually at push.
        let (_directory, paths) = frame_set(2);
        let mut stacker = stacker_from(&paths[0]);

        let mut swapped = constant_bias(100.0);
        // Give the incoming set a flat whose recorded angle disagrees with
        // anything the reference could carry. Bias and flat share a sensor
        // identity: the set must stay internally coherent, that check is not
        // the one under test.
        let mut sensor = seiza_calibration::FrameSignature::default();
        sensor.camera = Some("Test Camera".into());
        swapped.bias_signature = Some(sensor.clone());
        swapped.flat_signature = Some({
            let mut signature = sensor;
            signature.rotation_deg = Some(104.24);
            signature
        });
        swapped.flat_response =
            Some(crate::LinearImage::new(192, 160, 1, vec![1.0; 192 * 160]).unwrap());

        stacker
            .set_calibration(swapped)
            .expect("a session swap must not be judged against the reference frame");
    }

    #[test]
    fn set_calibration_rejects_mismatched_masters_eagerly() {
        let (_directory, paths) = frame_set(1);
        let mut stacker = stacker_from(&paths[0]);
        let wrong_size = CalibrationMasters::new(
            Some(crate::LinearImage::new(8, 8, 1, vec![1.0; 64]).unwrap()),
            None,
            None,
        )
        .unwrap();
        let error = stacker.set_calibration(wrong_size).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("dimensions do not match the registration reference"),
            "{error}"
        );

        let reference = FitsFrame::open(&paths[0]).unwrap().into_prepared().unwrap();
        let mut prepared =
            LiveStacker::from_prepared_frame(reference, StackOptions::default()).unwrap();
        assert!(
            prepared.set_calibration(constant_bias(100.0)).is_err(),
            "a prepared-pixels stack bypasses calibration and must refuse a swap"
        );
    }

    /// The whole point: overlapping preparation must not move a single bit of
    /// the result. If this ever fails, the split between what preparation
    /// reads and what integration mutates has been broken.
    #[test]
    fn a_pipelined_stack_is_bit_identical_to_a_sequential_one() {
        let (_directory, paths) = frame_set(7);

        let mut sequential = stacker_from(&paths[0]);
        let mut sequential_dispositions = Vec::new();
        for path in &paths[1..] {
            sequential_dispositions.push(format!("{:?}", sequential.push_fits(path).unwrap()));
        }
        let expected = sequential.snapshot().unwrap();

        let mut pipelined = stacker_from(&paths[0]);
        let mut pipelined_dispositions = Vec::new();
        let _ = pipelined
            .push_fits_pipelined(&paths[1..], &concurrent(3), |_, disposition| {
                pipelined_dispositions.push(format!("{:?}", disposition.unwrap()));
                Continue::Yes
            })
            .unwrap();
        let actual = pipelined.snapshot().unwrap();

        assert_eq!(pipelined_dispositions, sequential_dispositions);
        assert_eq!(actual.accepted_frames, expected.accepted_frames);
        assert_eq!(actual.rejected_frames, expected.rejected_frames);
        assert_eq!(actual.coverage, expected.coverage);
        assert_eq!(actual.rejected_samples, expected.rejected_samples);
        assert_eq!(
            bits(&actual.image.data),
            bits(&expected.image.data),
            "pipelined means must match bit for bit"
        );
        assert_eq!(
            bits(&actual.variance.data),
            bits(&expected.variance.data),
            "pipelined variances must match bit for bit"
        );
        assert_eq!(pipelined.input_paths(), sequential.input_paths());
    }

    /// The same must hold when only one worker runs, so a tight memory budget
    /// does not quietly take a different code path.
    #[test]
    fn a_single_worker_pipeline_matches_too() {
        let (_directory, paths) = frame_set(5);

        let mut sequential = stacker_from(&paths[0]);
        for path in &paths[1..] {
            sequential.push_fits(path).unwrap();
        }
        let expected = sequential.snapshot().unwrap();

        let mut pipelined = stacker_from(&paths[0]);
        // One worker, still through the channel: the one configuration where a
        // capacity-one channel could stall against itself.
        let options = concurrent(1);
        let _ = pipelined
            .push_fits_pipelined(&paths[1..], &options, |_, _| Continue::Yes)
            .unwrap();

        assert_eq!(
            bits(&pipelined.snapshot().unwrap().image.data),
            bits(&expected.image.data)
        );
    }

    #[test]
    fn stopping_early_leaves_the_remaining_paths_alone() {
        let (_directory, paths) = frame_set(6);
        let mut stacker = stacker_from(&paths[0]);
        let mut seen = Vec::new();
        let _ = stacker
            .push_fits_pipelined(&paths[1..], &concurrent(3), |path, _| {
                seen.push(path.to_path_buf());
                if seen.len() == 2 {
                    Continue::No
                } else {
                    Continue::Yes
                }
            })
            .unwrap();

        assert_eq!(seen.len(), 2);
        assert_eq!(stacker.input_paths().len(), 2);
    }

    /// A loop around `push_fits` stacked every other frame and errored only on
    /// the repeat. Aborting the batch instead would lose a whole night to one
    /// symlink alias in a directory listing.
    #[test]
    fn a_repeated_path_costs_that_path_alone() {
        let (_directory, paths) = frame_set(4);
        let mut stacker = stacker_from(&paths[0]);

        let batch = vec![paths[1].clone(), paths[1].clone(), paths[2].clone()];
        let mut outcomes = Vec::new();
        let _ = stacker
            .push_fits_pipelined(&batch, &concurrent(3), |_, outcome| {
                outcomes.push(outcome.map_err(|error| error.to_string()));
                Continue::Yes
            })
            .unwrap();

        assert!(outcomes[0].is_ok());
        assert!(
            outcomes[1]
                .as_ref()
                .unwrap_err()
                .contains("already been used"),
            "{outcomes:?}"
        );
        assert!(outcomes[2].is_ok(), "the run carries on past the repeat");
        assert_eq!(stacker.input_paths().len(), 2);
    }

    /// And a path this stack already took is refused the same way.
    #[test]
    fn a_path_already_stacked_is_refused_for_itself() {
        let (_directory, paths) = frame_set(3);
        let mut stacker = stacker_from(&paths[0]);
        stacker.push_fits(&paths[1]).unwrap();

        let mut outcomes = Vec::new();
        let batch = vec![paths[1].clone(), paths[2].clone()];
        let _ = stacker
            .push_fits_pipelined(&batch, &concurrent(3), |_, outcome| {
                outcomes.push(outcome.map_err(|error| error.to_string()));
                Continue::Yes
            })
            .unwrap();

        assert!(
            outcomes[0]
                .as_ref()
                .unwrap_err()
                .contains("already been used"),
            "{outcomes:?}"
        );
        assert!(outcomes[1].is_ok());
    }

    #[test]
    fn an_unreadable_path_is_reported_without_stopping_the_run() {
        let (directory, paths) = frame_set(4);
        let broken = directory.path().join("broken.fits");
        std::fs::write(&broken, b"not a fits file").unwrap();

        let mut stacker = stacker_from(&paths[0]);
        let batch = vec![paths[1].clone(), broken, paths[2].clone()];
        let mut outcomes = Vec::new();
        let report = stacker
            .push_fits_pipelined(&batch, &concurrent(3), |_, disposition| {
                outcomes.push(disposition.is_ok());
                Continue::Yes
            })
            .unwrap();

        assert_eq!(outcomes, vec![true, false, true]);
        assert_eq!(report.failed, 1);
    }

    #[test]
    fn a_derived_worker_count_falls_out_of_the_budget() {
        let frame = 100 * 1024 * 1024;
        // Budget for two frames in flight: one worker, since each is costed at
        // the frame it holds plus the one it is building.
        let options = PipelineOptions::with_budget(2 * frame);
        assert_eq!(options.resolve_workers(frame), 1);
        // Far too small a budget still runs, one frame at a time.
        assert_eq!(PipelineOptions::with_budget(1).resolve_workers(frame), 1);
    }

    /// The remote-storage advice is to raise `workers`; clamping that to a
    /// budget the advice never mentions would make it quietly do nothing.
    #[test]
    fn an_explicit_worker_count_is_taken_at_its_word() {
        let frame = 100 * 1024 * 1024;
        let explicit = PipelineOptions {
            max_in_flight_bytes: 2 * frame,
            workers: Some(11),
            ..PipelineOptions::default()
        };
        assert_eq!(explicit.resolve_workers(frame), 11);
        // Zero would stall the run, so it means one.
        let zero = PipelineOptions {
            max_in_flight_bytes: usize::MAX,
            workers: Some(0),
            ..PipelineOptions::default()
        };
        assert_eq!(zero.resolve_workers(frame), 1);
    }

    /// A repeat must be refused before the file is touched, so the answer does
    /// not depend on whether the file is still there — and so the concurrent
    /// and sequential paths cannot disagree about which error a caller sees.
    #[test]
    fn a_repeat_is_refused_without_reading_the_file() {
        let (_directory, paths) = frame_set(3);
        let mut stacker = stacker_from(&paths[0]);
        stacker.push_fits(&paths[1]).unwrap();
        // The frame is gone now. Opening it would fail with an I/O error; the
        // duplicate check runs first, so it must not.
        std::fs::remove_file(&paths[1]).unwrap();

        let mut messages = Vec::new();
        let report = stacker
            .push_fits_pipelined(&[paths[1].clone()], &concurrent(3), |_, outcome| {
                messages.push(outcome.map_err(|error| error.to_string()).unwrap_err());
                Continue::Yes
            })
            .unwrap();

        assert!(
            messages[0].contains("already been used"),
            "expected the duplicate error, got {messages:?}"
        );
        assert_eq!(report.failed, 1);
        assert_eq!(report.integrated, 0);
    }

    /// A run can report an error for every path and still answer `Ok`, so the
    /// summary is what a caller checking only the return value has to go on.
    #[test]
    fn the_report_counts_what_the_run_did() {
        let (directory, paths) = frame_set(4);
        let broken = directory.path().join("broken.fits");
        std::fs::write(&broken, b"not a fits file").unwrap();

        let mut stacker = stacker_from(&paths[0]);
        let batch = vec![paths[1].clone(), broken, paths[1].clone()];
        let report = stacker
            .push_fits_pipelined(&batch, &concurrent(3), |_, _| Continue::Yes)
            .unwrap();

        assert_eq!(report.integrated, 1);
        assert_eq!(report.failed, 2, "the unreadable path and the repeat");
        assert_eq!(report.rejected, 0);
    }

    /// `scope.spawn` panics rather than failing when the system runs out of
    /// threads, so a config-driven number must never reach it.
    #[test]
    fn an_explicit_worker_count_is_held_to_a_ceiling() {
        let options = PipelineOptions {
            max_in_flight_bytes: usize::MAX,
            workers: Some(100_000),
            ..PipelineOptions::default()
        };
        assert_eq!(options.resolve_workers(1024), MAXIMUM_WORKERS);
    }

    /// A normalized XISF frame must arrive on the same scale as the camera
    /// frames beside it, or the group normalizes against values four orders of
    /// magnitude apart.
    #[test]
    fn a_declared_unit_frame_is_scaled_as_it_is_read() {
        let directory = tempfile::tempdir().unwrap();
        // Samples spanning 0..1, so the writer declares bounds="0:1".
        let pixels: Vec<f32> = (0..12).map(|index| index as f32 / 11.0).collect();
        let path = directory.path().join("normalized.xisf");
        seiza_xisf::write_f32_image(&path, 4, 3, seiza_fits::F32ImageData::Mono(&pixels), &[])
            .unwrap();

        let plain = FitsFrame::open(&path).unwrap();
        assert_eq!(plain.bounds, Some((0.0, 1.0)));
        assert_eq!(plain.image.data.last().copied(), Some(1.0));

        let mut scaled = FitsFrame::open(&path).unwrap();
        assert!(scaled.rescale_declared_unit_bounds(65535.0));
        assert_eq!(scaled.image.data.last().copied(), Some(65535.0));
        assert_eq!(scaled.bounds, Some((0.0, 65535.0)));
        // Already on the new scale, so a second call changes nothing.
        assert!(!scaled.rescale_declared_unit_bounds(65535.0));

        // And a range that is not an exact 0:1 is left alone, because this
        // toolkit's own writer reports the observed minimum and maximum.
        let physical: Vec<f32> = (0..12).map(|index| 100.0 + index as f32 * 50.0).collect();
        let path = directory.path().join("physical.xisf");
        seiza_xisf::write_f32_image(&path, 4, 3, seiza_fits::F32ImageData::Mono(&physical), &[])
            .unwrap();
        let mut frame = FitsFrame::open(&path).unwrap();
        assert!(!frame.rescale_declared_unit_bounds(65535.0));
        assert_eq!(frame.image.data, physical);
    }

    /// A panic in the caller's callback used to leave workers parked on a
    /// condvar nobody would notify, so the scope joined forever. It must
    /// unwind out instead.
    #[test]
    fn a_panicking_callback_unwinds_instead_of_hanging() {
        let (_directory, paths) = frame_set(9);
        let mut stacker = stacker_from(&paths[0]);

        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            stacker
                .push_fits_pipelined(&paths[1..], &concurrent(3), |_, _| panic!("caller blew up"))
        }));
        std::panic::set_hook(previous);

        let panic = outcome.expect_err("the caller's panic must reach the caller");
        let message = panic
            .downcast_ref::<&str>()
            .copied()
            .unwrap_or_else(|| panic.downcast_ref::<String>().map_or("", |s| s.as_str()));
        assert_eq!(message, "caller blew up");
    }

    /// Cancelling must not wait on paths that were never started.
    #[test]
    fn cancelling_opens_no_further_paths() {
        let (directory, paths) = frame_set(4);
        // A path that does not exist would fail if it were ever opened; the
        // run is cancelled before reaching it, so it must never be reported.
        let missing = directory.path().join("never-opened.fits");
        let batch = vec![paths[1].clone(), paths[2].clone(), missing];

        let mut stacker = stacker_from(&paths[0]);
        let mut seen = Vec::new();
        let _ = stacker
            .push_fits_pipelined(&batch, &concurrent(3), |path, _| {
                seen.push(path.to_path_buf());
                Continue::No
            })
            .unwrap();

        assert_eq!(
            seen.len(),
            1,
            "the callback stops the run at the first frame"
        );
        assert_eq!(stacker.input_paths().len(), 1);
    }

    /// A weighted stack's reintegration uses the weights the live pass
    /// recorded, and the same weights survive a context round trip. The
    /// reference replay is an equal-weight stack over the same files, which
    /// shares every mapping, given those weights explicitly.
    #[test]
    fn weighted_reintegration_replays_the_recorded_weights() {
        let (directory, paths) = trailed_reference_set();
        let open = |weighting| {
            LiveStacker::open_fits(
                &paths[0],
                None,
                None,
                None,
                None,
                StackOptions {
                    weighting,
                    ..StackOptions::default()
                },
            )
            .unwrap()
        };
        let mut weighted = open(crate::FrameWeighting::inverse_noise_variance());
        let mut equal = open(crate::FrameWeighting::Equal);
        let mut recorded = vec![vec![1.0_f32]];
        for path in &paths[1..] {
            match weighted.push_fits(path).unwrap() {
                crate::FrameDisposition::Accepted(diagnostics) => {
                    recorded.push(diagnostics.weight);
                }
                crate::FrameDisposition::Rejected(reason) => panic!("{reason}"),
            }
            assert!(matches!(
                equal.push_fits(path).unwrap(),
                crate::FrameDisposition::Accepted(_)
            ));
        }
        assert!(
            recorded.iter().any(|weight| weight[0] != 1.0),
            "the test needs weights other than 1: {recorded:?}"
        );

        let replayed = weighted
            .reintegrate(&crate::BatchStackOptions::default(), |_, _, _| {})
            .unwrap();
        let expected = equal
            .reintegrate(
                &crate::BatchStackOptions {
                    frame_weights: Some(recorded.clone()),
                    ..crate::BatchStackOptions::default()
                },
                |_, _, _| {},
            )
            .unwrap();
        assert_eq!(
            bits(&replayed.snapshot.image.data),
            bits(&expected.snapshot.image.data)
        );
        assert_eq!(
            bits(&replayed.snapshot.variance.data),
            bits(&expected.snapshot.variance.data)
        );
        assert_eq!(
            replayed.snapshot.rejected_samples,
            expected.snapshot.rejected_samples
        );
        let trail_sample = TRAIL_ROW * replayed.snapshot.image.width + 100;
        assert_eq!(replayed.snapshot.rejected_samples[trail_sample], 1);

        // Equal reintegration still ignores weighting entirely.
        let unweighted = equal
            .reintegrate(&crate::BatchStackOptions::default(), |_, _, _| {})
            .unwrap();
        assert_ne!(
            bits(&unweighted.snapshot.image.data),
            bits(&replayed.snapshot.image.data)
        );

        // A weighted stack refuses caller weights rather than pick one set.
        assert!(
            weighted
                .reintegrate(
                    &crate::BatchStackOptions {
                        frame_weights: Some(recorded),
                        ..crate::BatchStackOptions::default()
                    },
                    |_, _, _| {}
                )
                .is_err()
        );

        let context = directory.path().join("weighted.seiza-stack");
        weighted.save_context(&context).unwrap();
        let resumed = LiveStacker::open_context(&context).unwrap();
        let resumed = resumed
            .reintegrate(&crate::BatchStackOptions::default(), |_, _, _| {})
            .unwrap();
        assert_eq!(
            bits(&resumed.snapshot.image.data),
            bits(&replayed.snapshot.image.data)
        );
    }

    /// Frame weights come from preparation, which runs out of order in a
    /// pipeline. Each frame's weight depends only on that frame and the
    /// reference, so the pipelined stack must still match a sequential one
    /// bit for bit, weights included.
    #[test]
    fn weighted_pipelined_stack_matches_sequential_weighted_stack() {
        let (_directory, paths) = frame_set(7);
        let options = StackOptions {
            weighting: crate::FrameWeighting::inverse_noise_variance(),
            ..StackOptions::default()
        };
        let build = || {
            LiveStacker::new(
                FitsFrame::open(&paths[0]).unwrap(),
                CalibrationMasters::default(),
                options.clone(),
            )
            .unwrap()
        };

        let mut sequential = build();
        let mut sequential_weights = Vec::new();
        for path in &paths[1..] {
            match sequential.push_fits(path).unwrap() {
                crate::FrameDisposition::Accepted(diagnostics) => {
                    assert_eq!(diagnostics.weight.len(), 1);
                    sequential_weights.push((diagnostics.noise, diagnostics.weight));
                }
                crate::FrameDisposition::Rejected(reason) => panic!("{reason}"),
            }
        }
        let expected = sequential.snapshot().unwrap();

        let mut pipelined = build();
        let mut pipelined_weights = Vec::new();
        let report = pipelined
            .push_fits_pipelined(&paths[1..], &concurrent(3), |_, outcome| {
                if let crate::FrameDisposition::Accepted(diagnostics) = outcome.unwrap() {
                    pipelined_weights.push((diagnostics.noise, diagnostics.weight));
                }
                Continue::Yes
            })
            .unwrap();
        assert_eq!(report.integrated, paths.len() - 1);
        let actual = pipelined.snapshot().unwrap();

        assert_eq!(pipelined_weights, sequential_weights);
        assert_eq!(pipelined.reference_noise(), sequential.reference_noise());
        assert_eq!(bits(&actual.image.data), bits(&expected.image.data));
        assert_eq!(bits(&actual.variance.data), bits(&expected.variance.data));
        assert_eq!(actual.coverage, expected.coverage);
        assert_eq!(actual.rejected_samples, expected.rejected_samples);
    }

    /// The ordered half of the design only matters when a frame is rejected
    /// against the accumulator, so the equivalence has to be checked there
    /// too, not only on a batch where everything is accepted.
    #[test]
    fn the_equivalence_holds_when_frames_are_rejected() {
        let (_directory, paths) = frame_set(7);
        // Demand that every last sample survive rejection. Once the online
        // estimator has warmed up some always do not, so frames start being
        // turned away by the order-dependent gate rather than during
        // preparation — which is the path this equivalence rests on.
        let options = StackOptions {
            acceptance: crate::FrameAcceptanceCriteria {
                minimum_integrated_fraction: 1.0,
                ..Default::default()
            },
            ..StackOptions::default()
        };
        let build = || {
            LiveStacker::new(
                FitsFrame::open(&paths[0]).unwrap(),
                CalibrationMasters::default(),
                options.clone(),
            )
            .unwrap()
        };

        let mut sequential = build();
        let mut sequential_dispositions = Vec::new();
        for path in &paths[1..] {
            sequential_dispositions.push(format!("{:?}", sequential.push_fits(path).unwrap()));
        }
        let expected = sequential.snapshot().unwrap();
        assert!(expected.rejected_frames > 0, "the gate must actually bite");

        let mut pipelined = build();
        let mut pipelined_dispositions = Vec::new();
        let report = pipelined
            .push_fits_pipelined(&paths[1..], &concurrent(3), |_, outcome| {
                pipelined_dispositions.push(format!("{:?}", outcome.unwrap()));
                Continue::Yes
            })
            .unwrap();
        assert_eq!(report.rejected, expected.rejected_frames as usize);
        let actual = pipelined.snapshot().unwrap();

        assert_eq!(pipelined_dispositions, sequential_dispositions);
        assert_eq!(actual.rejected_frames, expected.rejected_frames);
        assert_eq!(actual.accepted_frames, expected.accepted_frames);
        assert_eq!(bits(&actual.image.data), bits(&expected.image.data));
    }
}
