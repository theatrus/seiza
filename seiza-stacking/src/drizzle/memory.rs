//! What a drizzle evaluation plans to hold, worked out before anything is
//! loaded or allocated.

use super::plan::{DrizzleEvaluationPlan, Plan, buffer_bytes, frames_together, overflow};
use super::{DropShape, GRID_STEP};
use crate::batch::{BatchStackOptions, band_rows, tile_scratch_bytes};
use crate::replay::{KEEP_BYTES, band_read_bytes};
use crate::{Error, Result};

/// The memory [`crate::evaluate_drizzle_candidates`] would plan to hold for
/// `plan` under `stack`, after the same checks, in checked arithmetic,
/// without loading or allocating anything. The plan's budget is not applied:
/// the estimate is returned whether or not it is over.
pub fn estimate_drizzle_evaluation_memory(
    plan: &DrizzleEvaluationPlan<'_>,
    stack: &BatchStackOptions,
) -> Result<DrizzleEvaluationMemory> {
    estimate_for(&Plan::new(plan)?, stack)
}

/// What a drizzle evaluation plans to hold, in bytes, as upper estimates.
/// Not counted: the host's loaders, allocator overhead, thread stacks,
/// per-frame tables under a megabyte, and copies a binding makes of a result.
/// A loader that calls [`crate::FitsFrame::open`] takes up to about one
/// registered frame and one source more: the file's own samples while they
/// are decoded, and a color frame's planes, kept for the next to reuse.
///
/// The same plan has the same estimate in every pool of up to 64 threads,
/// which are allowed for whatever the pool has. In a larger one the
/// integration's working space grows with the threads, and the estimate with
/// it: work it out in the pool the evaluation will run in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct DrizzleEvaluationMemory {
    /// The integration's outputs, kept to the end: 16 bytes per reference
    /// sample, 20 with frame weights or mosaic panels.
    pub baseline_bytes: u64,
    /// Every frame's sample fates, a quarter of a byte per reference sample
    /// per frame, and one frame's again while they are packed.
    pub fate_bytes: u64,
    /// The most the integration holds beyond its outputs and the fates: two
    /// bands of every frame within
    /// [`BatchStackOptions::band_memory_bytes`], the buffers the bands are
    /// read back from the scratch files through, and the frame being loaded,
    /// and with mosaic panels 128 MiB more for the samples their backgrounds
    /// are matched from. A read buffer is a megabyte, or one row of the
    /// reference grid when that is more, and one is counted for every frame,
    /// though no more of them are alive at once than the pool has threads.
    /// The space a tile is integrated in, some hundred kilobytes, is counted
    /// for 64 threads, or for the pool's when it has more.
    /// Where the bands and their buffers come to less than the 5 MiB a frame
    /// is written to its scratch file through, those are counted in their
    /// place. When whole frames may be integrated instead
    /// ([`Self::whole_frame_fallback`]), what that holds if it is more: 36
    /// bytes per reference sample and one bit per sample per frame, or with
    /// panels a frame and two sets of their samples.
    pub integration_bytes: u64,
    /// The calibrated sources held together while they are drizzled.
    pub source_bytes: u64,
    /// The resident sources' forward maps.
    pub map_bytes: u64,
    /// Every result's sums and weights, 8 bytes per output sample, which
    /// become the results themselves.
    pub accumulator_bytes: u64,
    /// The most held at once, at any stage: what a budget is compared with.
    pub peak_bytes: u64,
    /// What the returned evaluation holds: the baseline and every result.
    pub retained_bytes: u64,
    /// Scratch files the banded integration writes, on disk.
    pub scratch_disk_bytes: u64,
    /// Whether `integration_bytes` allows for integrating whole frames,
    /// which can happen when no scratch directory is named.
    pub whole_frame_fallback: bool,
}

/// The estimate for a plan that passed [`Plan::new`], once `stack` is
/// checked for its frames as the integration checks it: what
/// [`estimate_drizzle_evaluation_memory`] returns and what
/// [`crate::evaluate_drizzle_candidates`] holds to the plan's budget.
pub(crate) fn estimate_for(
    plan: &Plan<'_>,
    stack: &BatchStackOptions,
) -> Result<DrizzleEvaluationMemory> {
    crate::batch::validate_options(plan.frames.len(), stack)?;
    // The integration refuses these as it takes each frame; here they are
    // refused before the first is loaded.
    for (index, weights) in stack.frame_weights.iter().flatten().enumerate() {
        if weights.len() != plan.channels {
            return Err(Error::Stack(format!(
                "frame {index} has {} weights for {} channel(s)",
                weights.len(),
                plan.channels
            )));
        }
    }

    let mut largest_map_nodes = 0;
    for frame in plan.frames {
        if frame.mapping.warp().is_some() {
            let along = |pixels: usize| (pixels.div_ceil(GRID_STEP) as u64).checked_add(1);
            let nodes = along(frame.width)
                .zip(along(frame.height))
                .and_then(|(columns, rows)| columns.checked_mul(rows))
                .ok_or_else(overflow)?;
            largest_map_nodes = largest_map_nodes.max(nodes);
        }
    }
    let scales = plan
        .candidates
        .iter()
        .map(|candidate| u64::from(candidate.scale))
        .collect::<Vec<_>>();
    let regions = plan
        .regions
        .iter()
        .map(|region| (region.width as u64, region.height as u64))
        .collect::<Vec<_>>();
    estimate(&Sizes {
        reference: (
            plan.reference_width as u64,
            plan.reference_height as u64,
            plan.channels as u64,
        ),
        frames: plan.frames.len() as u64,
        largest_source_bytes: plan.largest_source_bytes,
        largest_map_nodes,
        scales: &scales,
        regions: &regions,
        weighted: stack.frame_weights.is_some() || stack.mosaic_panels.is_some(),
        mosaic_panels: stack.mosaic_panels.is_some(),
        scratch_directory: stack.scratch_directory.is_some(),
        band_memory_bytes: stack.band_memory_bytes,
        threads: rayon::current_num_threads().max(THREADS_ALLOWED_FOR),
    })
}

/// The threads an estimate allows for at least, so that it does not depend
/// on the pool it is worked out in until the pool has more.
const THREADS_ALLOWED_FOR: usize = 64;

/// What a mosaic's integration gathers to match its panels' backgrounds, at
/// most: `SAMPLE_BYTES` of `batch/mosaic.rs`.
const MOSAIC_SAMPLE_BYTES: u64 = 128 * 1024 * 1024;

/// The sizes an estimate is worked out from, as plain numbers.
#[derive(Clone, Debug)]
struct Sizes<'a> {
    /// The reference grid's width, height and channels.
    reference: (u64, u64, u64),
    /// The frames.
    frames: u64,
    /// The largest source's samples, in bytes.
    largest_source_bytes: u64,
    /// The most nodes a warped frame's forward map has: 0 without a warp.
    largest_map_nodes: u64,
    /// Each candidate's scale.
    scales: &'a [u64],
    /// Each region's width and height, in reference pixels.
    regions: &'a [(u64, u64)],
    /// Whether the integration keeps a weight sum: it has frame weights or
    /// mosaic panels.
    weighted: bool,
    /// Whether the integration has mosaic panels.
    mosaic_panels: bool,
    /// Whether a scratch directory is named, so that whole frames are never
    /// integrated.
    scratch_directory: bool,
    /// [`BatchStackOptions::band_memory_bytes`].
    band_memory_bytes: usize,
    /// The threads that may integrate tiles at once.
    threads: usize,
}

/// `left` times `right`, or the refusal of sizes that overflow.
fn times(left: u64, right: u64) -> Result<u64> {
    left.checked_mul(right).ok_or_else(overflow)
}

/// `left` plus `right`, or the refusal of sizes that overflow.
fn plus(left: u64, right: u64) -> Result<u64> {
    left.checked_add(right).ok_or_else(overflow)
}

/// The estimate of `sizes`, every term an upper estimate of what the code
/// named beside it holds.
fn estimate(sizes: &Sizes<'_>) -> Result<DrizzleEvaluationMemory> {
    let (width, height, channels) = sizes.reference;
    let frames = sizes.frames;
    let sample = std::mem::size_of::<f32>() as u64;
    let samples = times(times(width, height)?, channels)?;
    // One plane of the reference grid: a registered frame, and each of the
    // integration's outputs.
    let frame_bytes = buffer_bytes(times(samples, sample)?)?;

    // `Outputs` of batch.rs: mean, variance, coverage and rejected counts,
    // and a weight sum when frames are weighted or panels feathered.
    let baseline_bytes = times(samples, if sizes.weighted { 20 } else { 16 })?;

    // `PackedFates`: two bits a sample in 64-bit words, for every frame,
    // and one frame's again while its atomic words are packed.
    let fate_words = samples.div_ceil(32);
    let fate_bytes = times(plus(frames, 1)?, times(fate_words, 8)?)?;

    // `for_each_band` of batch/bands.rs holds two sets of `rows` rows of
    // every frame, and reads a set with one task per frame, each of which
    // holds the buffer `FrameCache::read_band_target` of replay.rs reads
    // whole rows of the grid through for as long as it reads. Only one set
    // is read at a time and only the pool's threads read, so a buffer per
    // frame is the most there can be in any pool. Before the bands, each
    // frame is written through `FrameCache::write_values`' buffers while it
    // is the frame being loaded. That frame is gone before the bands, and
    // is counted with them all the same.
    let mosaic_bytes = if sizes.mosaic_panels {
        MOSAIC_SAMPLE_BYTES
    } else {
        0
    };
    let as_length = |value: u64| usize::try_from(value).map_err(|_| overflow());
    // No product inside `band_rows` can overflow once a frame's bytes fit a
    // buffer.
    let rows = band_rows(
        (as_length(width)?, as_length(height)?, as_length(channels)?),
        as_length(frames)?,
        sizes.band_memory_bytes,
    ) as u64;
    let row_samples = times(width, channels)?;
    let row_bytes = times(row_samples, sample)?;
    let band_set_bytes = times(times(rows, frames)?, row_bytes)?;
    // A row's bytes fit a buffer since a frame's do, so nothing inside
    // `band_read_bytes` can overflow.
    let read_bytes = times(frames, band_read_bytes(as_length(row_samples)?) as u64)?;
    // While the other set is read, every thread may be integrating a tile of
    // this one.
    let scratch_bytes = tile_scratch_bytes(
        as_length(frames)?,
        as_length(channels)?,
        as_length(times(rows, row_samples)?)?,
        sizes.threads,
    );
    let bands_bytes =
        plus(plus(times(band_set_bytes, 2)?, read_bytes)?, scratch_bytes)?.max(KEEP_BYTES as u64);
    let banded_bytes = plus(plus(bands_bytes, frame_bytes)?, mosaic_bytes)?;

    // `integrate_frames` of batch.rs. Its second pass holds both estimates,
    // 32 and 16 bytes a sample, the frame it reads and a bit per sample per
    // frame, before there are outputs or fates: 52 bytes a sample, of which
    // the outputs counted above cover 16. Its third pass holds less beside
    // the outputs and the fates: the second estimate and the frame it reads.
    // A mosaic's frames are first read once more for its panels' samples,
    // and the samples the banded integration gathered before it gave up are
    // held until the whole one returns: two sets and a frame at first, one
    // set through the passes.
    let keep_bytes = times(frames, times(samples.div_ceil(64), 8)?)?;
    let whole_bytes = plus(plus(times(samples, 36)?, keep_bytes)?, mosaic_bytes)?
        .max(plus(frame_bytes, times(mosaic_bytes, 2)?)?);
    let integration_bytes = if sizes.scratch_directory {
        banded_bytes
    } else {
        banded_bytes.max(whole_bytes)
    };

    // The sources drizzled together, and their forward maps: a warped
    // frame's nodes, and one drop shape per node for the candidates being
    // fed.
    let together = frames_together(sizes.largest_source_bytes, sizes.band_memory_bytes) as u64;
    let source_bytes = times(together, buffer_bytes(sizes.largest_source_bytes)?)?;
    let node_bytes = (std::mem::size_of::<(f64, f64)>() + std::mem::size_of::<DropShape>()) as u64;
    let map_bytes = times(
        together,
        buffer_bytes(times(sizes.largest_map_nodes, node_bytes)?)?,
    )?;

    // A sum and a weight per output sample of every candidate's drizzle of
    // every region, which `finish` turns into the result in place.
    let mut accumulator_bytes = 0_u64;
    for &scale in sizes.scales {
        for &(region_width, region_height) in sizes.regions {
            let pixels = times(times(region_width, scale)?, times(region_height, scale)?)?;
            let plane_bytes = buffer_bytes(times(times(pixels, channels)?, sample)?)?;
            accumulator_bytes = plus(accumulator_bytes, times(plane_bytes, 2)?)?;
        }
    }

    let drizzle_bytes = plus(plus(accumulator_bytes, source_bytes)?, map_bytes)?;
    let peak_bytes = plus(
        plus(baseline_bytes, fate_bytes)?,
        integration_bytes.max(drizzle_bytes),
    )?;
    Ok(DrizzleEvaluationMemory {
        baseline_bytes,
        fate_bytes,
        integration_bytes,
        source_bytes,
        map_bytes,
        accumulator_bytes,
        peak_bytes,
        retained_bytes: plus(baseline_bytes, accumulator_bytes)?,
        scratch_disk_bytes: times(frame_bytes, frames)?,
        whole_frame_fallback: !sizes.scratch_directory,
    })
}

/// The sizes a geometry analysis's estimate is worked out from, as plain
/// numbers.
#[derive(Clone, Debug)]
pub(crate) struct GeometrySizes<'a> {
    /// The reference grid's samples: its pixels times its channels.
    pub(crate) reference_samples: u64,
    /// The reference grid's channels.
    pub(crate) channels: u64,
    /// The samples of each distinct source shape, for which one image of
    /// ones is held.
    pub(crate) source_samples: &'a [u64],
    /// The nodes of each warped frame's forward map.
    pub(crate) map_nodes: &'a [u64],
    /// The most output pixels weighed at once: those of the largest
    /// candidate and region, or of the tiles weighed of it.
    pub(crate) weighed_pixels: u64,
    /// The most separate windows weighed at once: 1, or the tiles of a
    /// sample.
    pub(crate) weighed_tiles: u64,
    /// The bytes a sample's tiles are told from the others in: 0 without a
    /// sample.
    pub(crate) lattice_bytes: u64,
    /// The plan's frames.
    pub(crate) frames: u64,
    /// The plan's regions.
    pub(crate) regions: u64,
    /// The plan's candidates.
    pub(crate) candidates: u64,
}

/// What a separately weighed window takes beside its sums and weights: its
/// accumulator, its place among the sample and the tasks that feed it.
const WEIGHED_TILE_BYTES: u64 = 512;

/// What a frame takes beside its map: its sensor, its shares of the tables
/// the sampling is worked out from, and its description to the drizzle.
const GEOMETRY_FRAME_BYTES: u64 = 1024;

/// What a region takes in the answer beside its histograms, and what a
/// candidate takes in each region.
const GEOMETRY_ENTRY_BYTES: u64 = 1024;

/// What [`crate::analyze_drizzle_geometry`] plans to hold to predict
/// coverage, every term an upper estimate: in `accumulator_bytes` one
/// candidate's sums and weights over one region, or over the tiles weighed
/// of it, a copy of one channel's weights for the quantiles and what a
/// sample is chosen with; in
/// `source_bytes` an image of ones per distinct source shape; in
/// `fate_bytes` one set of fates; in `map_bytes` every warped frame's nodes,
/// one frame's again while they are solved, the drop shapes of the frames
/// fed together and each frame's tables; in `retained_bytes` the answer.
/// They are all held at once, so `peak_bytes` is their sum. The fields of an
/// evaluation that a geometry analysis has nothing for are 0.
pub(crate) fn estimate_geometry(sizes: &GeometrySizes<'_>) -> Result<DrizzleEvaluationMemory> {
    let sample = std::mem::size_of::<f32>() as u64;
    // `DrizzleAccumulator`'s sums and weights, and the weights above 0 of
    // one channel, which the quantiles are selected from.
    let plane_bytes = buffer_bytes(times(times(sizes.weighed_pixels, sizes.channels)?, sample)?)?;
    let accumulator_bytes = plus(
        plus(times(plane_bytes, 2)?, times(sizes.weighed_pixels, sample)?)?,
        plus(
            times(sizes.weighed_tiles, WEIGHED_TILE_BYTES)?,
            sizes.lattice_bytes,
        )?,
    )?;

    // The answer: a phase histogram per channel of each region, of the
    // larger period's bins, and its numbers.
    let bins = u64::from(2 * super::DRIZZLE_PHASE_BINS);
    let histogram_bytes = times(times(bins * bins, 8)?, sizes.channels)?;
    let entries = plus(1, sizes.candidates)?;
    let retained_bytes = times(
        sizes.regions,
        plus(histogram_bytes, times(entries, GEOMETRY_ENTRY_BYTES)?)?,
    )?;

    let mut source_bytes = 0_u64;
    for &samples in sizes.source_samples {
        source_bytes = plus(source_bytes, buffer_bytes(times(samples, sample)?)?)?;
    }

    // `PackedFates`: two bits a sample in 64-bit words.
    let fate_bytes = times(sizes.reference_samples.div_ceil(32), 8)?;

    // `ForwardNodes` of every warped frame, held for every candidate; the
    // vector one frame's are collected in before they are shared; and a
    // drop shape per node for each frame of the batch being fed.
    let (mut nodes, mut largest) = (0_u64, 0_u64);
    for &frame in sizes.map_nodes {
        nodes = plus(nodes, frame)?;
        largest = largest.max(frame);
    }
    let together = (sizes.map_nodes.len() as u64).min(super::FRAMES_TOGETHER as u64);
    let map_bytes = plus(
        buffer_bytes(times(
            plus(nodes, largest)?,
            std::mem::size_of::<(f64, f64)>() as u64,
        )?)?,
        plus(
            times(
                times(together, largest)?,
                std::mem::size_of::<DropShape>() as u64,
            )?,
            times(sizes.frames, GEOMETRY_FRAME_BYTES)?,
        )?,
    )?;

    Ok(DrizzleEvaluationMemory {
        fate_bytes,
        source_bytes,
        map_bytes,
        accumulator_bytes,
        peak_bytes: plus(
            plus(plus(accumulator_bytes, source_bytes)?, retained_bytes)?,
            plus(fate_bytes, map_bytes)?,
        )?,
        retained_bytes,
        ..DrizzleEvaluationMemory::default()
    })
}

#[cfg(test)]
mod tests {
    use super::super::plan::DrizzleSourceFrame;
    use super::super::plan::tests::{RGGB, mapping, warped};
    use super::*;
    use crate::drizzle::DrizzleOptions;
    use crate::{ReferenceRegion, RegisteredFrameMapping};

    const MEBIBYTE: u64 = 1024 * 1024;

    fn scaled(scale: u32) -> DrizzleOptions {
        DrizzleOptions {
            scale,
            drop_shrink: None,
        }
    }

    fn frames_of(mappings: &[RegisteredFrameMapping]) -> Vec<DrizzleSourceFrame<'_>> {
        mappings
            .iter()
            .map(|mapping| DrizzleSourceFrame {
                mapping,
                width: mapping.reference_width(),
                height: mapping.reference_height(),
                layout: None,
            })
            .collect()
    }

    /// Eight monochrome frames on a 200 by 100 reference.
    fn mono_mappings() -> Vec<RegisteredFrameMapping> {
        (0..8)
            .map(|frame| mapping(200, 100, 1, (0.25 * frame as f64, 0.0)))
            .collect()
    }

    /// The space the integration of `frames` frames of `channels` channels
    /// works its tiles in, allowed for 64 threads or the pool's, in bands of
    /// `band_samples` samples.
    fn scratch(frames: usize, channels: usize, band_samples: usize) -> u64 {
        let threads = rayon::current_num_threads().max(64);
        tile_scratch_bytes(frames, channels, band_samples, threads)
    }

    #[test]
    fn each_term_follows_its_formula() {
        // Monochrome: eight 200 by 100 frames, once and twice the scale over
        // the whole grid, integrated with the defaults.
        let mappings = mono_mappings();
        let frames = frames_of(&mappings);
        let candidates = [scaled(1), scaled(2)];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        };
        let estimate =
            estimate_drizzle_evaluation_memory(&plan, &BatchStackOptions::default()).unwrap();
        // 20,000 samples: four outputs of four bytes.
        assert_eq!(estimate.baseline_bytes, 320_000);
        // 625 words a frame, nine times.
        assert_eq!(estimate.fate_bytes, 9 * 8 * 625);
        // Every row fits a band: two sets of 100 rows of eight frames of 800
        // bytes, a buffer of the 1,310 rows a megabyte holds for each frame
        // to be read through, and a loaded frame. Whole frames would take
        // less: 36 bytes a sample and eight frames' 313 words of decisions,
        // 740,032.
        let reads = 8 * 1_310 * 800;
        assert_eq!(
            estimate.integration_bytes,
            2 * 100 * 8 * 800 + reads + scratch(8, 1, 20_000) + 80_000
        );
        assert!(estimate.whole_frame_fallback);
        // Four sources of 80,000 bytes, and no warp.
        assert_eq!(estimate.source_bytes, 320_000);
        assert_eq!(estimate.map_bytes, 0);
        // 200 by 100 and 400 by 200 output pixels, eight bytes each.
        assert_eq!(estimate.accumulator_bytes, 160_000 + 640_000);
        // The integration is the larger stage.
        assert_eq!(
            estimate.peak_bytes,
            320_000 + 45_000 + 1_360_000 + reads + scratch(8, 1, 20_000)
        );
        assert_eq!(estimate.retained_bytes, 320_000 + 800_000);
        assert_eq!(estimate.scratch_disk_bytes, 8 * 80_000);
        // Six drizzles at four times the scale, with the four sources, are
        // the larger stage, and the peak is theirs.
        let candidates = [scaled(4); 6];
        let larger = DrizzleEvaluationPlan {
            candidates: &candidates,
            ..plan
        };
        let larger =
            estimate_drizzle_evaluation_memory(&larger, &BatchStackOptions::default()).unwrap();
        assert_eq!(larger.integration_bytes, estimate.integration_bytes);
        assert_eq!(larger.accumulator_bytes, 6 * 2_560_000);
        assert_eq!(
            larger.peak_bytes,
            320_000 + 45_000 + 6 * 2_560_000 + 320_000
        );

        // Warped Bayer: five 70 by 50 mosaics on a 64 by 48 colour
        // reference, one of them warped, weighted, three times the scale
        // over a small region and the whole grid, with a scratch directory
        // and little band memory.
        let colour = mapping(64, 48, 3, (0.0, 0.0));
        let mappings = [
            colour.clone(),
            colour.clone(),
            warped(&colour),
            colour.clone(),
            colour,
        ];
        let frames = mappings
            .iter()
            .map(|mapping| DrizzleSourceFrame {
                mapping,
                width: 70,
                height: 50,
                layout: Some(RGGB),
            })
            .collect::<Vec<_>>();
        let candidates = [scaled(3)];
        let regions = [
            ReferenceRegion {
                x: 5,
                y: 7,
                width: 10,
                height: 8,
            },
            ReferenceRegion {
                x: 0,
                y: 0,
                width: 64,
                height: 48,
            },
        ];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &regions,
            memory_budget_bytes: None,
        };
        let stack = BatchStackOptions {
            frame_weights: Some(vec![vec![1.0, 2.0, 0.5]; 5]),
            scratch_directory: Some(std::env::temp_dir()),
            band_memory_bytes: 60_000,
            ..Default::default()
        };
        let estimate = estimate_drizzle_evaluation_memory(&plan, &stack).unwrap();
        // 9,216 samples, with a weight sum.
        assert_eq!(estimate.baseline_bytes, 9_216 * 20);
        assert_eq!(estimate.fate_bytes, 6 * 8 * 288);
        // Half the band memory holds seven rows of five frames of 768
        // bytes, each of which is read through a buffer of 1,365 rows.
        assert_eq!(
            estimate.integration_bytes,
            2 * 7 * 5 * 768 + 5 * 1_365 * 768 + scratch(5, 3, 7 * 192) + 9_216 * 4
        );
        assert!(!estimate.whole_frame_fallback);
        // Two 14,000 byte mosaics fit half the band memory.
        assert_eq!(estimate.source_bytes, 2 * 14_000);
        // Six by five nodes, each a position and a drop shape.
        let node = 16 + std::mem::size_of::<DropShape>() as u64;
        assert_eq!(estimate.map_bytes, 2 * 30 * node);
        // 30 by 24 and 192 by 144 output pixels of three channels.
        let accumulators = 8 * 3 * (30 * 24) + 8 * 3 * (192 * 144);
        assert_eq!(estimate.accumulator_bytes, accumulators);
        // The integration is the larger stage, by its read buffers: the
        // drizzle holds the results, two sources and their maps.
        assert!(accumulators + 28_000 + 60 * node < estimate.integration_bytes);
        assert_eq!(
            estimate.peak_bytes,
            9_216 * 20 + 6 * 8 * 288 + estimate.integration_bytes
        );
        assert_eq!(estimate.retained_bytes, 9_216 * 20 + accumulators);
        assert_eq!(estimate.scratch_disk_bytes, 5 * 9_216 * 4);
    }

    #[test]
    fn the_fallback_is_budgeted_without_a_scratch_directory() {
        // Eight 2,000 by 1,000 frames with band memory for one row a band:
        // whole frames hold far more.
        let mappings = vec![mapping(2_000, 1_000, 1, (0.0, 0.0)); 8];
        let frames = frames_of(&mappings);
        let candidates = [scaled(1)];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        };
        let unnamed = BatchStackOptions {
            band_memory_bytes: 2 * 8 * 8_000,
            ..Default::default()
        };
        let named = BatchStackOptions {
            scratch_directory: Some(std::env::temp_dir()),
            ..unnamed.clone()
        };
        // Two sets of one row of eight frames, a read buffer of 131 rows
        // for each, and a loaded frame.
        let banded = 2 * 8 * 8_000 + 8 * 131 * 8_000 + scratch(8, 1, 2_000) + 8_000_000;
        let whole = 36 * 2_000_000 + 8 * 8 * 31_250;
        let with_fallback = estimate_drizzle_evaluation_memory(&plan, &unnamed).unwrap();
        assert!(with_fallback.whole_frame_fallback);
        assert_eq!(with_fallback.integration_bytes, whole);
        let without = estimate_drizzle_evaluation_memory(&plan, &named).unwrap();
        assert!(!without.whole_frame_fallback);
        assert_eq!(without.integration_bytes, banded);
        // Nothing else depends on the directory but the peak: the
        // integration's with the fallback, the drizzle's of one source and
        // one result without.
        assert_eq!(
            with_fallback.peak_bytes,
            with_fallback.baseline_bytes + with_fallback.fate_bytes + whole
        );
        assert_eq!(
            DrizzleEvaluationMemory {
                integration_bytes: banded,
                whole_frame_fallback: false,
                peak_bytes: without.baseline_bytes + without.fate_bytes + 16_000_000 + 8_000_000,
                ..with_fallback
            },
            without
        );
        // Whole frames hold both estimates, a frame and the decisions before
        // there are outputs: the peak covers that, and the third pass.
        assert_eq!(std::mem::size_of::<crate::batch::FirstEstimate>(), 32);
        assert_eq!(std::mem::size_of::<crate::batch::Moments>(), 16);
        let second_pass = (32 + 16 + 4) * 2_000_000 + 8 * 8 * 31_250;
        let third_pass = with_fallback.baseline_bytes
            + with_fallback.fate_bytes
            + (16 + 4) * 2_000_000
            + 8 * 8 * 31_250;
        assert!(with_fallback.peak_bytes >= second_pass);
        assert!(with_fallback.peak_bytes >= third_pass);
    }

    #[test]
    fn a_read_buffer_is_counted_for_every_frame() {
        // As many whole rows as a megabyte holds, and one row at least.
        assert_eq!(band_read_bytes(200), 1_310 * 800);
        assert_eq!(band_read_bytes(1), 1 << 20);
        assert_eq!(band_read_bytes(1 << 18), 1 << 20);
        assert_eq!(band_read_bytes((1 << 17) + 1), (1 << 19) + 4);
        assert_eq!(band_read_bytes(300_000), 1_200_000);

        // Bands of 16 rows of 200 by 100 frames, from a scratch directory.
        let banded = |reference: (u64, u64, u64), frames: u64, rows: u64| {
            let (width, _, channels) = reference;
            estimate(&Sizes {
                reference,
                frames,
                largest_source_bytes: 80_000,
                largest_map_nodes: 0,
                scales: &[1],
                regions: &[(16, 16)],
                weighted: false,
                mosaic_panels: false,
                scratch_directory: true,
                band_memory_bytes: (2 * rows * frames * width * channels * 4) as usize,
                threads: 64,
            })
            .unwrap()
            .integration_bytes
        };
        let sets = |frames: u64| 2 * 16 * frames * 800;
        assert_eq!(
            banded((200, 100, 1), 8, 16),
            sets(8) + 8 * 1_310 * 800 + scratch(8, 1, 3_200) + 80_000
        );
        // Each frame more adds its rows of both sets and a buffer, whatever
        // the pool the estimate is asked for in.
        assert_eq!(
            banded((200, 100, 1), 300, 16),
            sets(300) + 300 * 1_310 * 800 + scratch(300, 1, 3_200) + 80_000
        );
        // A row longer than a megabyte is read whole: three channels of
        // 100,000 pixels in one-row bands.
        assert_eq!(
            banded((100_000, 10, 3), 6, 1),
            2 * 6 * 1_200_000 + 6 * 1_200_000 + scratch(6, 3, 300_000) + 12_000_000
        );
        // Two frames' bands and buffers are less than what each frame was
        // written to its scratch file through, which is counted instead.
        assert!(sets(2) + 2 * 1_310 * 800 + scratch(2, 1, 3_200) < KEEP_BYTES as u64);
        assert_eq!(KEEP_BYTES, 5 << 20);
        assert_eq!(banded((200, 100, 1), 2, 16), (5 << 20) + 80_000);
    }

    #[test]
    fn a_tile_s_space_is_counted_for_every_thread() {
        // Three colour frames in bands of every row: tiles of 3,072 samples,
        // of which a band has 313.
        let sizes = |threads: usize| Sizes {
            reference: (800, 400, 3),
            frames: 3,
            largest_source_bytes: 1_280_000,
            largest_map_nodes: 0,
            scales: &[1],
            regions: &[(16, 16)],
            weighted: false,
            mosaic_panels: false,
            scratch_directory: true,
            band_memory_bytes: 1 << 30,
            threads,
        };
        let integration = |threads: usize| estimate(&sizes(threads)).unwrap().integration_bytes;
        let each = tile_scratch_bytes(3, 3, 3072, 1);
        assert!(each > 150_000);
        assert_eq!(integration(128) - integration(64), 64 * each);
        assert_eq!(integration(313) - integration(64), 249 * each);
        // No more than the band has tiles.
        assert_eq!(integration(1000), integration(313));

        // An evaluation is estimated for 64 threads in every pool of fewer,
        // and for the pool's in a larger one.
        let colour = vec![mapping(800, 400, 3, (0.0, 0.0)); 3];
        let frames = frames_of(&colour);
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &[scaled(1)],
            regions: &[],
            memory_budget_bytes: None,
        };
        let stack = BatchStackOptions {
            scratch_directory: Some(std::env::temp_dir()),
            ..Default::default()
        };
        let pooled = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| estimate_drizzle_evaluation_memory(&plan, &stack).unwrap())
        };
        let small = pooled(1);
        assert_eq!(pooled(64), small);
        assert_eq!(pooled(65).integration_bytes, small.integration_bytes + each);
    }

    #[test]
    fn panels_weigh_the_baseline() {
        let mappings = mono_mappings();
        let frames = frames_of(&mappings);
        let candidates = [scaled(1)];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        };
        let plain = estimate_drizzle_evaluation_memory(&plan, &BatchStackOptions::default());
        let plain = plain.unwrap();
        assert_eq!(plain.baseline_bytes, 16 * 20_000);

        // Frame weights add a weight sum to the outputs and nothing else.
        let weighted = BatchStackOptions {
            frame_weights: Some(vec![vec![1.5]; 8]),
            ..Default::default()
        };
        let weighted = estimate_drizzle_evaluation_memory(&plan, &weighted).unwrap();
        assert_eq!(weighted.baseline_bytes, 20 * 20_000);
        assert_eq!(weighted.integration_bytes, plain.integration_bytes);
        assert_eq!(weighted.peak_bytes, plain.peak_bytes + 4 * 20_000);
        assert_eq!(weighted.retained_bytes, plain.retained_bytes + 4 * 20_000);

        // Panels add it too, and the samples their backgrounds are matched
        // from. With a scratch directory that is one set beside the bands.
        let panels = |scratch_directory| {
            let stack = BatchStackOptions {
                mosaic_panels: Some(vec![0, 0, 0, 0, 1, 1, 1, 1]),
                scratch_directory,
                ..Default::default()
            };
            estimate_drizzle_evaluation_memory(&plan, &stack).unwrap()
        };
        let banded = panels(Some(std::env::temp_dir()));
        assert_eq!(banded.baseline_bytes, 20 * 20_000);
        assert_eq!(
            banded.integration_bytes,
            plain.integration_bytes + 128 * MEBIBYTE
        );
        assert_eq!(
            banded.peak_bytes,
            plain.peak_bytes + 4 * 20_000 + 128 * MEBIBYTE
        );
        // Without one, whole frames may be integrated while the banded
        // integration's samples are still held: a frame and two sets, which
        // here is more than the bands or the whole frames' passes take.
        let whole = panels(None);
        assert_eq!(whole.baseline_bytes, 20 * 20_000);
        assert_eq!(whole.integration_bytes, 80_000 + 2 * 128 * MEBIBYTE);
        assert_eq!(
            whole.peak_bytes,
            whole.baseline_bytes + whole.fate_bytes + whole.integration_bytes
        );
        // Frames large enough take more through the passes: 36 bytes a
        // sample, the decisions and one set.
        let mappings = vec![mapping(4000, 3000, 1, (0.0, 0.0)); 8];
        let frames = frames_of(&mappings);
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            ..plan
        };
        let stack = BatchStackOptions {
            mosaic_panels: Some(vec![0, 0, 0, 0, 1, 1, 1, 1]),
            ..Default::default()
        };
        let large = estimate_drizzle_evaluation_memory(&plan, &stack).unwrap();
        assert_eq!(
            large.integration_bytes,
            36 * 12_000_000 + 8 * 8 * 187_500 + 128 * MEBIBYTE
        );
    }

    #[test]
    fn the_integration_s_options_are_checked_first() {
        let mappings = mono_mappings();
        let frames = frames_of(&mappings);
        let candidates = [scaled(1)];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        };
        let refusal =
            |stack: BatchStackOptions| match estimate_drizzle_evaluation_memory(&plan, &stack) {
                Err(Error::Stack(message)) => message,
                other => panic!("{other:?}"),
            };
        assert_eq!(
            refusal(BatchStackOptions {
                frame_weights: Some(vec![vec![1.0]; 7]),
                ..Default::default()
            }),
            "batch stack has 7 frame weights for 8 frames"
        );
        assert_eq!(
            refusal(BatchStackOptions {
                mosaic_panels: Some(vec![0; 3]),
                ..Default::default()
            }),
            "mosaic_panels must contain one panel ID per registered frame"
        );
        assert_eq!(
            refusal(BatchStackOptions {
                minimum_sigma: 0.0,
                ..Default::default()
            }),
            "invalid batch rejection options"
        );
        // A frame's weights are per reference channel.
        let mut weights = vec![vec![1.0]; 8];
        weights[5] = vec![1.0, 1.0, 1.0];
        assert_eq!(
            refusal(BatchStackOptions {
                frame_weights: Some(weights),
                ..Default::default()
            }),
            "frame 5 has 3 weights for 1 channel(s)"
        );
        // The plan's own refusals come before the stack's.
        let none = DrizzleEvaluationPlan {
            candidates: &[],
            ..plan
        };
        assert!(matches!(
            estimate_drizzle_evaluation_memory(&none, &BatchStackOptions {
                minimum_sigma: 0.0,
                ..Default::default()
            }),
            Err(Error::Stack(message)) if message == "a drizzle evaluation needs at least one candidate"
        ));
    }

    #[test]
    fn a_budget_does_not_change_the_estimate() {
        let mappings = mono_mappings();
        let frames = frames_of(&mappings);
        let candidates = [scaled(2)];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        };
        let stack = BatchStackOptions::default();
        let free = estimate_drizzle_evaluation_memory(&plan, &stack).unwrap();
        let tight = DrizzleEvaluationPlan {
            memory_budget_bytes: Some(1),
            ..plan
        };
        assert_eq!(
            estimate_drizzle_evaluation_memory(&tight, &stack).unwrap(),
            free
        );
    }

    #[test]
    fn sizes_that_overflow_are_refused() {
        let modest = Sizes {
            reference: (200, 100, 1),
            frames: 8,
            largest_source_bytes: 80_000,
            largest_map_nodes: 0,
            scales: &[4],
            regions: &[(200, 100)],
            weighted: false,
            mosaic_panels: false,
            scratch_directory: false,
            band_memory_bytes: 1 << 30,
            threads: 64,
        };
        assert!(estimate(&modest).is_ok());
        let half = u64::MAX / 2;
        let cases = [
            // A grid whose samples overflow, and one whose outputs do.
            Sizes {
                reference: (1 << 40, 1 << 40, 1),
                regions: &[(1 << 40, 1 << 40)],
                ..modest.clone()
            },
            Sizes {
                reference: (1 << 31, 1 << 31, 1),
                regions: &[(16, 16)],
                ..modest.clone()
            },
            Sizes {
                reference: (half, 1, 3),
                regions: &[(16, 16)],
                ..modest.clone()
            },
            // Frames without number: their fates.
            Sizes {
                frames: half,
                ..modest.clone()
            },
            // Bands of one row of every frame.
            Sizes {
                reference: (1 << 21, 1, 1),
                frames: 1 << 40,
                regions: &[(16, 1)],
                ..modest.clone()
            },
            // A source no buffer holds, and four of one that a buffer does.
            Sizes {
                largest_source_bytes: half + 1,
                ..modest.clone()
            },
            Sizes {
                largest_source_bytes: half,
                band_memory_bytes: usize::MAX,
                regions: &[(1 << 28, 1 << 28)],
                ..modest.clone()
            },
            // Maps.
            Sizes {
                largest_map_nodes: half,
                ..modest.clone()
            },
            // One result too large for a buffer, and results whose sum
            // overflows.
            Sizes {
                regions: &[(1 << 30, 1 << 30)],
                ..modest.clone()
            },
            Sizes {
                scales: &[4, 4, 4, 4],
                regions: &[(1 << 28, 1 << 28), (1 << 28, 1 << 28)],
                ..modest.clone()
            },
            // Scratch files.
            Sizes {
                reference: (1 << 15, 1 << 15, 1),
                frames: 1 << 33,
                regions: &[(16, 16)],
                scratch_directory: true,
                ..modest.clone()
            },
        ];
        for (case, sizes) in cases.iter().enumerate() {
            match estimate(sizes) {
                Err(Error::Stack(message)) => {
                    assert_eq!(message, "drizzle evaluation sizes overflow", "case {case}")
                }
                other => panic!("case {case}: {other:?}"),
            }
        }
    }
}

#[cfg(test)]
mod geometry_tests {
    use super::*;

    /// A colour grid of 100 by 80 pixels, two source shapes, three warped
    /// frames and 12,800 output pixels weighed.
    fn modest() -> GeometrySizes<'static> {
        GeometrySizes {
            reference_samples: 100 * 80 * 3,
            channels: 3,
            source_samples: &[8_000, 10_800],
            map_nodes: &[56, 56, 72],
            weighed_pixels: 12_800,
            weighed_tiles: 5,
            lattice_bytes: 77,
            frames: 7,
            regions: 2,
            candidates: 6,
        }
    }

    #[test]
    fn each_geometry_term_follows_its_formula() {
        let estimate = estimate_geometry(&modest()).unwrap();
        // Sums and weights, 4 bytes each for three channels of 12,800
        // pixels, 4 bytes a pixel for the quantiles' copy, half a kilobyte
        // a tile, and what the sample is chosen with.
        assert_eq!(
            estimate.accumulator_bytes,
            2 * 4 * 3 * 12_800 + 4 * 12_800 + 5 * 512 + 77
        );
        assert_eq!(estimate.source_bytes, 4 * (8_000 + 10_800));
        // 24,000 samples are 750 words of 32 samples.
        assert_eq!(estimate.fate_bytes, 8 * 750);
        // 184 nodes held, the largest frame's 72 once more while they are
        // solved, three frames' drop shapes at 72 nodes each, and a kilobyte
        // for each of the seven frames.
        let shape = std::mem::size_of::<DropShape>() as u64;
        assert_eq!(
            estimate.map_bytes,
            (184 + 72) * 16 + 3 * 72 * shape + 7 * 1024
        );
        // Two regions, each with a histogram of 24 by 24 bins a channel, a
        // kilobyte of its own and one for each candidate.
        assert_eq!(estimate.retained_bytes, 2 * (3 * 576 * 8 + 1024 + 6 * 1024));
        assert_eq!(
            estimate.peak_bytes,
            estimate.accumulator_bytes
                + estimate.source_bytes
                + estimate.fate_bytes
                + estimate.map_bytes
                + estimate.retained_bytes
        );
        assert_eq!(
            estimate,
            DrizzleEvaluationMemory {
                accumulator_bytes: estimate.accumulator_bytes,
                source_bytes: estimate.source_bytes,
                fate_bytes: estimate.fate_bytes,
                map_bytes: estimate.map_bytes,
                peak_bytes: estimate.peak_bytes,
                retained_bytes: estimate.retained_bytes,
                ..DrizzleEvaluationMemory::default()
            }
        );
    }

    #[test]
    fn only_the_frames_fed_together_have_drop_shapes() {
        let nodes = [40_u64; 9];
        let estimate = estimate_geometry(&GeometrySizes {
            map_nodes: &nodes,
            ..modest()
        })
        .unwrap();
        let shape = std::mem::size_of::<DropShape>() as u64;
        let together = crate::drizzle::FRAMES_TOGETHER as u64;
        assert_eq!(
            estimate.map_bytes,
            (9 * 40 + 40) * 16 + together * 40 * shape + 7 * 1024
        );
        let unwarped = estimate_geometry(&GeometrySizes {
            map_nodes: &[],
            ..modest()
        })
        .unwrap();
        assert_eq!(unwarped.map_bytes, 7 * 1024);
    }

    #[test]
    fn geometry_sizes_that_overflow_are_refused() {
        let cases = [
            // Sums too large for a buffer, and a count of pixels whose
            // bytes overflow.
            GeometrySizes {
                weighed_pixels: 1 << 60,
                ..modest()
            },
            GeometrySizes {
                weighed_pixels: u64::MAX / 2,
                ..modest()
            },
            // One source too large for a buffer, and sources whose sum
            // overflows.
            GeometrySizes {
                source_samples: &[1 << 61],
                ..modest()
            },
            GeometrySizes {
                source_samples: &[1 << 60, 1 << 60, 1 << 60, 1 << 60, 1 << 60],
                ..modest()
            },
            // Nodes too many for a buffer, and nodes whose count overflows.
            GeometrySizes {
                map_nodes: &[1 << 58],
                ..modest()
            },
            GeometrySizes {
                map_nodes: &[1 << 62, 1 << 62, 1 << 62, 1 << 62],
                ..modest()
            },
            // Tiles, frames, regions and candidates without number.
            GeometrySizes {
                weighed_tiles: u64::MAX / 2,
                ..modest()
            },
            GeometrySizes {
                frames: u64::MAX / 2,
                ..modest()
            },
            GeometrySizes {
                regions: u64::MAX / 2,
                ..modest()
            },
            GeometrySizes {
                candidates: u64::MAX,
                ..modest()
            },
            // Terms that each fit and whose sum does not.
            GeometrySizes {
                reference_samples: u64::MAX,
                source_samples: &[1 << 60, 1 << 60, 1 << 60],
                ..modest()
            },
        ];
        for (case, sizes) in cases.iter().enumerate() {
            match estimate_geometry(sizes) {
                Err(Error::Stack(message)) => {
                    assert_eq!(message, "drizzle evaluation sizes overflow", "case {case}")
                }
                other => panic!("case {case}: {other:?}"),
            }
        }
    }
}
