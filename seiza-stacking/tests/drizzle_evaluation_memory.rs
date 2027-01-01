//! What a drizzle evaluation allocates, measured: one test, so that nothing
//! else allocates beside it.
//!
//! The binary's allocator counts the bytes live on the heap, their peak and
//! the largest single allocation. Every measurement is taken around one
//! call, with the frames built beforehand and copied inside the loaders, so
//! that a loader costs the frame it returns and nothing else.

use seiza_stacking::{
    BatchStackOptions, DrizzleEvaluation, DrizzleEvaluationMemory, DrizzleEvaluationPlan,
    DrizzleOptions, DrizzleSource, DrizzleSourceFrame, Error, LinearImage, NormalizationMap,
    ReferenceRegion, RegisteredFrameMapping, SimilarityTransform,
    estimate_drizzle_evaluation_memory, evaluate_drizzle_candidates,
    integrate_and_drizzle_registered_frames_banded,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The system allocator, counting.
struct Counting;

/// Bytes allocated and not yet freed.
static LIVE: AtomicUsize = AtomicUsize::new(0);
/// The most [`LIVE`] has been since [`measure`] last reset it.
static PEAK: AtomicUsize = AtomicUsize::new(0);
/// The largest single allocation since [`measure`] last reset it.
static LARGEST: AtomicUsize = AtomicUsize::new(0);

fn allocated(bytes: usize, block: usize) {
    let live = LIVE.fetch_add(bytes, Ordering::SeqCst) + bytes;
    PEAK.fetch_max(live, Ordering::SeqCst);
    LARGEST.fetch_max(block, Ordering::SeqCst);
}

// SAFETY: every request is passed to `System` unchanged and its answer
// returned unchanged; the counters are atomics and allocate nothing.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract is `System.alloc`'s.
        let block = unsafe { System.alloc(layout) };
        if !block.is_null() {
            allocated(layout.size(), layout.size());
        }
        block
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract is `System.alloc_zeroed`'s.
        let block = unsafe { System.alloc_zeroed(layout) };
        if !block.is_null() {
            allocated(layout.size(), layout.size());
        }
        block
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract is `System.dealloc`'s.
        unsafe { System.dealloc(block, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::SeqCst);
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: the caller's contract is `System.realloc`'s.
        let moved = unsafe { System.realloc(block, layout, new_size) };
        if !moved.is_null() {
            if new_size >= layout.size() {
                allocated(new_size - layout.size(), new_size);
            } else {
                LIVE.fetch_sub(layout.size() - new_size, Ordering::SeqCst);
            }
        }
        moved
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// What a call allocated.
#[derive(Clone, Copy, Debug)]
struct Allocated {
    /// The most bytes live during the call, beyond those live before it.
    peak: u64,
    /// The largest single allocation during the call.
    largest: u64,
}

/// `call`'s result and what it allocated. The result is still held when the
/// peak is read, as a host holds it.
fn measure<T>(call: impl FnOnce() -> T) -> (T, Allocated) {
    let before = LIVE.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    LARGEST.store(0, Ordering::SeqCst);
    let result = call();
    let allocated = Allocated {
        peak: PEAK.load(Ordering::SeqCst).saturating_sub(before) as u64,
        largest: LARGEST.load(Ordering::SeqCst) as u64,
    };
    (result, allocated)
}

const MIB: u64 = 1024 * 1024;

/// The dithers of the frames, in pixels, used in turn.
const SHIFTS: [(f64, f64); 8] = [
    (0.0, 0.0),
    (2.3, -1.6),
    (-3.1, 2.7),
    (4.6, 1.2),
    (-1.8, -3.9),
    (0.7, 4.4),
    (-4.2, -0.5),
    (3.4, 3.1),
];

/// Frames a host registered itself: each calibrated source, its registered
/// image and the mapping between them.
struct Frames {
    sources: Vec<DrizzleSource>,
    registered: Vec<LinearImage>,
}

impl Frames {
    /// `count` dithered `width` by `height` frames of `channels` channels:
    /// a sloping sky with a few stars and noise.
    fn new(width: usize, height: usize, channels: usize, count: usize) -> Self {
        let canvas = LinearImage::new(
            width,
            height,
            channels,
            vec![0.0; width * height * channels],
        )
        .unwrap();
        let whole = ReferenceRegion {
            x: 0,
            y: 0,
            width,
            height,
        };
        let mut frames = Self {
            sources: Vec::new(),
            registered: Vec::new(),
        };
        for frame in 0..count {
            let (dx, dy) = SHIFTS[frame % SHIFTS.len()];
            let (dx, dy) = (dx + (frame / SHIFTS.len()) as f64 * 0.37, dy);
            let data = (0..width * height * channels)
                .map(|index| {
                    let (pixel, channel) = (index / channels, index % channels);
                    let (x, y) = ((pixel % width) as f64 + dx, (pixel / width) as f64 + dy);
                    let stars = (0..6)
                        .map(|star| {
                            let (star_x, star_y) = (
                                width as f64 * (0.1 + 0.16 * star as f64),
                                height as f64 * (0.15 + 0.13 * ((star * 5) % 6) as f64),
                            );
                            2_000.0 * (-((x - star_x).powi(2) + (y - star_y).powi(2)) / 6.0).exp()
                        })
                        .sum::<f64>();
                    let hash = (index as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add((frame as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                    let noise = ((hash >> 40) as f64 / (1_u64 << 24) as f64 - 0.5) * 6.0;
                    let sky = 200.0 + 60.0 * channel as f64 + 0.05 * x + 0.03 * y;
                    (sky + stars + noise) as f32
                })
                .collect();
            let image = LinearImage::new(width, height, channels, data).unwrap();
            let mapping = RegisteredFrameMapping::new(
                width,
                height,
                SimilarityTransform {
                    scale: 1.0,
                    rotation_radians: 0.0,
                    translation_x: dx,
                    translation_y: dy,
                },
                NormalizationMap::identity(&canvas),
            )
            .unwrap();
            frames
                .registered
                .push(mapping.extract_region(&image, whole).unwrap());
            frames.sources.push(DrizzleSource {
                image,
                layout: None,
                mapping,
            });
        }
        frames
    }

    fn descriptions(&self) -> Vec<DrizzleSourceFrame<'_>> {
        self.sources
            .iter()
            .map(|source| DrizzleSourceFrame {
                mapping: &source.mapping,
                width: source.image.width,
                height: source.image.height,
                layout: None,
            })
            .collect()
    }

    /// One evaluation, measured, with loaders that copy a frame and count
    /// their calls.
    fn evaluate(
        &self,
        plan: &DrizzleEvaluationPlan<'_>,
        stack: &BatchStackOptions,
    ) -> (Result<DrizzleEvaluation, Error>, Allocated, usize) {
        let loads = std::cell::Cell::new(0);
        let (result, allocated) = measure(|| {
            evaluate_drizzle_candidates(
                plan,
                stack,
                |index| {
                    loads.set(loads.get() + 1);
                    Ok(self.registered[index].clone())
                },
                |index| {
                    loads.set(loads.get() + 1);
                    Ok(self.sources[index].clone())
                },
                |_, _, _| {},
            )
        });
        (result, allocated, loads.get())
    }
}

fn candidate(scale: u32, drop_shrink: Option<f32>) -> DrizzleOptions {
    DrizzleOptions { scale, drop_shrink }
}

fn region(x: usize, y: usize, width: usize, height: usize) -> ReferenceRegion {
    ReferenceRegion {
        x,
        y,
        width,
        height,
    }
}

/// The heap's peak during an evaluation stays within the estimate a host is
/// given beforehand, and so within a budget set from it: over the whole
/// grid and over regions, integrating in bands from a scratch directory and
/// with no directory named.
fn the_heap_peak_stays_within_the_estimate() {
    /// What the estimate leaves uncounted by its own account: allocator
    /// overhead, thread stacks, tables under a megabyte a frame.
    const SLACK: u64 = 16 * MIB;
    let frames = Frames::new(1024, 768, 1, 12);
    let descriptions = frames.descriptions();
    let scratch = tempfile::tempdir().unwrap();
    let whole_grid = [
        candidate(2, Some(0.6)),
        candidate(3, None),
        candidate(4, None),
    ];
    let regional = [
        candidate(2, Some(0.6)),
        candidate(2, Some(1.0)),
        candidate(3, None),
        candidate(3, Some(0.7)),
        candidate(4, None),
        candidate(4, Some(0.8)),
    ];
    let regions = [
        region(17, 9, 448, 320),
        region(500, 400, 448, 320),
        region(300, 200, 448, 320),
    ];
    let requests: [(&str, &[DrizzleOptions], &[ReferenceRegion]); 2] = [
        ("the whole grid", &whole_grid, &[]),
        ("three regions", &regional, &regions),
    ];
    for (name, candidates, regions) in requests {
        for scratch_directory in [Some(scratch.path().to_path_buf()), None] {
            let stack = BatchStackOptions {
                scratch_directory,
                ..Default::default()
            };
            let plan = |memory_budget_bytes| DrizzleEvaluationPlan {
                frames: &descriptions,
                candidates,
                regions,
                memory_budget_bytes,
            };
            let estimate = estimate_drizzle_evaluation_memory(&plan(None), &stack).unwrap();
            assert!(estimate.peak_bytes > 150 * MIB, "{name}: {estimate:?}");
            // Budgeted at exactly the estimate.
            let (result, allocated, loads) =
                frames.evaluate(&plan(Some(estimate.peak_bytes)), &stack);
            let evaluation = result.unwrap();
            assert_eq!(evaluation.memory, estimate);
            assert_eq!(loads as u64, evaluation.report.registered_loads + 12);
            println!(
                "{name}, {}: peak {:.1} MiB of an estimated {:.1} MiB; {:?} bands",
                if stack.scratch_directory.is_some() {
                    "scratch directory"
                } else {
                    "no scratch directory"
                },
                allocated.peak as f64 / MIB as f64,
                estimate.peak_bytes as f64 / MIB as f64,
                evaluation.report.integration_bands,
            );
            assert!(
                allocated.peak <= estimate.peak_bytes + SLACK,
                "{name}: the heap reached {} bytes, over the estimate of {} by more than the \
                 slack: {estimate:?}",
                allocated.peak,
                estimate.peak_bytes
            );
            // The estimate is of this call, not a bound so loose that it
            // says nothing: the results alone are most of it.
            assert!(allocated.peak >= estimate.retained_bytes, "{name}");
            assert!(
                estimate.retained_bytes >= estimate.accumulator_bytes + estimate.baseline_bytes
            );
            let held = results_bytes(&evaluation);
            assert_eq!(held, estimate.accumulator_bytes, "{name}");
        }
    }
}

/// One integration in bands, measured: `count` monochrome frames of `width`
/// by `height` read `rows` rows at a time, in a pool of `threads` threads,
/// with `region` to drizzle.
struct Banded {
    name: &'static str,
    width: usize,
    height: usize,
    count: usize,
    rows: usize,
    threads: usize,
    region: ReferenceRegion,
}

/// Where the integration holds the most, the peak stays within the estimate
/// too. Two sets of bands are held while the second and later bands are
/// read, and each frame's band is read back from its scratch file through a
/// buffer of a megabyte, by as many threads at once as the pool has free.
/// The estimate counts a buffer for every frame, so each pool here has a
/// thread for every frame.
///
/// First the bands are the most of it: twenty-four frames of 1,024 by 768
/// in two bands, of 720 rows and of the 48 left.
///
/// Then the buffers are: 192 frames of 128 by 96 in six bands of 16 rows,
/// whose two sets are 3 MiB against 192 MiB of buffers. Some forty to fifty
/// of the buffers were alive at once when this was measured on 24 cores,
/// which alone is more than twice the slack: an estimate that left them out
/// would be passed by more than the slack allows.
fn the_integration_s_bands_stay_within_the_estimate() {
    const SLACK: u64 = 16 * MIB;
    let cases = [
        Banded {
            name: "the integration's bands",
            width: 1024,
            height: 768,
            count: 24,
            rows: 720,
            threads: 24,
            region: region(300, 200, 96, 64),
        },
        Banded {
            name: "the bands' read buffers",
            width: 128,
            height: 96,
            count: 192,
            rows: 16,
            threads: 192,
            region: region(40, 24, 48, 32),
        },
    ];
    for Banded {
        name,
        width,
        height,
        count,
        rows,
        threads,
        region,
    } in cases
    {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let frames = Frames::new(width, height, 1, count);
        let descriptions = frames.descriptions();
        let scratch = tempfile::tempdir().unwrap();
        let band_sets = 2 * rows * count * width * 4;
        let stack = BatchStackOptions {
            scratch_directory: Some(scratch.path().to_path_buf()),
            band_memory_bytes: band_sets,
            ..Default::default()
        };
        let band_sets = band_sets as u64;
        let candidates = [candidate(2, Some(0.6)), candidate(4, None)];
        let regions = [region];
        let plan = |memory_budget_bytes| DrizzleEvaluationPlan {
            frames: &descriptions,
            candidates: &candidates,
            regions: &regions,
            memory_budget_bytes,
        };
        let estimate = estimate_drizzle_evaluation_memory(&plan(None), &stack).unwrap();
        assert!(
            estimate.integration_bytes >= band_sets,
            "{name}: {estimate:?}"
        );
        // The drizzle is the lesser part by far.
        let drizzle = estimate.accumulator_bytes + estimate.source_bytes + estimate.map_bytes;
        assert!(
            8 * drizzle < estimate.integration_bytes,
            "{name}: {estimate:?}"
        );
        assert_eq!(
            estimate.peak_bytes,
            estimate.baseline_bytes + estimate.fate_bytes + estimate.integration_bytes,
            "{name}"
        );

        let (result, allocated, _) =
            pool.install(|| frames.evaluate(&plan(Some(estimate.peak_bytes)), &stack));
        let evaluation = result.unwrap();
        assert_eq!(
            evaluation.report.integration_bands,
            Some(height.div_ceil(rows)),
            "{name}"
        );
        assert_eq!(evaluation.report.registered_loads, count as u64, "{name}");
        println!(
            "{name}, {count} frames of {width} by {height}, {threads} threads: peak {:.1} MiB of \
             an estimated {:.1} MiB; {:?} bands",
            allocated.peak as f64 / MIB as f64,
            estimate.peak_bytes as f64 / MIB as f64,
            evaluation.report.integration_bands,
        );
        assert!(
            allocated.peak <= estimate.peak_bytes + SLACK,
            "{name}: the heap reached {} bytes, over the estimate of {} by more than the \
             slack: {estimate:?}",
            allocated.peak,
            estimate.peak_bytes
        );
        // Both sets of bands were held at once, with the integration's
        // outputs.
        assert!(
            allocated.peak >= band_sets + estimate.baseline_bytes,
            "{name}: {allocated:?} against {estimate:?}"
        );
        assert_eq!(
            std::fs::read_dir(scratch.path()).unwrap().count(),
            0,
            "{name}"
        );
    }
}

/// The bytes of every result's image and weight.
fn results_bytes(evaluation: &DrizzleEvaluation) -> u64 {
    evaluation
        .candidates
        .iter()
        .flat_map(|candidate| &candidate.results)
        .map(|result| 4 * (result.image.data.len() + result.weight.data.len()) as u64)
        .sum()
}

/// A sweep over regions allocates no buffer the size of one plane of a
/// whole drizzle, for any candidate: the accumulators are the regions'.
///
/// The candidates are at two and three times the scale. At the reference's
/// own scale a plane of the whole drizzle is the size of a registered
/// frame, which the integration allocates whatever the regions, so the
/// largest allocation could not tell a regional drizzle from a whole one.
/// The frames are colour for the same reason: the integration writes each
/// frame to its scratch file through a buffer of 4 MiB, which a monochrome
/// plane of this size at twice the scale would be smaller than.
fn a_regional_sweep_allocates_no_whole_drizzle() {
    let (width, height, channels) = (512, 384, 3);
    let frames = Frames::new(width, height, channels, 8);
    let descriptions = frames.descriptions();
    let candidates = [
        candidate(2, Some(0.6)),
        candidate(2, Some(0.85)),
        candidate(2, Some(1.0)),
        candidate(3, Some(0.6)),
        candidate(3, Some(0.85)),
        candidate(3, Some(1.0)),
    ];
    let regions = [
        region(21, 33, 96, 80),
        region(300, 200, 120, 64),
        region(400, 0, 112, 96),
    ];
    // One plane of the smallest whole drizzle asked for: image or weight,
    // at twice the scale.
    let plane = (4 * channels * (2 * width) * (2 * height)) as u64;
    let stack = BatchStackOptions::default();
    let plan = |regions| DrizzleEvaluationPlan {
        frames: &descriptions,
        candidates: &candidates,
        regions,
        memory_budget_bytes: None,
    };
    let (result, regional, _) = frames.evaluate(&plan(&regions), &stack);
    let evaluation = result.unwrap();
    assert_eq!(evaluation.candidates.len(), 6);
    assert!(
        regional.largest < plane,
        "a regional sweep allocated {} bytes at once; a plane of a whole drizzle is {plane}",
        regional.largest
    );
    println!(
        "regional sweep: largest allocation {} bytes, a whole plane {plane}",
        regional.largest
    );
    drop(evaluation);

    // The measure can tell: the same candidates over the whole grid, and
    // the single call for one of them, each allocate such a plane.
    let (result, whole, _) = frames.evaluate(&plan(&[]), &stack);
    assert!(result.is_ok());
    assert!(whole.largest >= plane, "{}", whole.largest);
    let (result, single) = measure(|| {
        integrate_and_drizzle_registered_frames_banded(
            frames.registered.len(),
            &stack,
            &candidates[0],
            |index| Ok(frames.registered[index].clone()),
            |index| Ok(frames.sources[index].clone()),
            |_, _, _| {},
        )
    });
    assert!(result.is_ok());
    assert!(single.largest >= plane, "{}", single.largest);
}

/// A request over its budget is refused before a loader is called or a
/// buffer allocated.
fn a_request_over_budget_allocates_nothing() {
    let frames = Frames::new(256, 192, 1, 8);
    let descriptions = frames.descriptions();
    let candidates = [candidate(4, None), candidate(3, None)];
    let stack = BatchStackOptions::default();
    let plan = |memory_budget_bytes| DrizzleEvaluationPlan {
        frames: &descriptions,
        candidates: &candidates,
        regions: &[],
        memory_budget_bytes,
    };
    let estimate: DrizzleEvaluationMemory =
        estimate_drizzle_evaluation_memory(&plan(None), &stack).unwrap();
    let (result, allocated, loads) = frames.evaluate(&plan(Some(estimate.peak_bytes - 1)), &stack);
    match result {
        Err(Error::DrizzleMemoryBudget {
            estimate: carried,
            budget_bytes,
        }) => {
            assert_eq!(carried, estimate);
            assert_eq!(budget_bytes, estimate.peak_bytes - 1);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(loads, 0);
    // Nothing the size of a frame, let alone of a drizzle.
    assert!(allocated.largest < 64 * 1024, "{allocated:?}");
    assert!(allocated.peak < 64 * 1024, "{allocated:?}");
    // One byte more, and it runs and allocates its results.
    let (result, allocated, loads) = frames.evaluate(&plan(Some(estimate.peak_bytes)), &stack);
    assert!(result.is_ok());
    assert!(loads >= 16);
    assert!(allocated.peak >= estimate.accumulator_bytes);
}

/// Every measurement, one after another: tests in one binary run side by
/// side, and a second test's allocations would be counted with the first's.
#[test]
fn a_drizzle_evaluation_allocates_what_it_estimates() {
    a_request_over_budget_allocates_nothing();
    a_regional_sweep_allocates_no_whole_drizzle();
    the_heap_peak_stays_within_the_estimate();
    the_integration_s_bands_stay_within_the_estimate();
}
