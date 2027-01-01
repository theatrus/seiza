//! What a drizzle evaluation covers, and the checks every call makes of it
//! before a frame is loaded.

use super::memory::DrizzleEvaluationMemory;
use super::{DrizzleOptions, FRAMES_TOGETHER};
use crate::image::BayerLayout;
use crate::{Error, ReferenceRegion, RegisteredFrameMapping, Result};

/// One frame of a drizzle, described without its pixels: what
/// [`crate::analyze_drizzle_geometry`] works from alone, and what
/// [`crate::evaluate_drizzle_candidates`] checks each loaded source against.
#[derive(Clone, Copy, Debug)]
pub struct DrizzleSourceFrame<'a> {
    /// The mapping from this calibrated source onto the reference grid, with
    /// the normalization its registered image was given: the
    /// [`crate::DrizzleSource::mapping`] its loader will return. A mapping
    /// with a warp is used as a warp; a transform from another program must
    /// already be in Seiza's convention (source to reference for the
    /// similarity, reference to source for the warp, pixels from 0 with
    /// centres on whole numbers).
    pub mapping: &'a RegisteredFrameMapping,
    /// Width of the calibrated source, in source pixels.
    pub width: usize,
    /// Height of the calibrated source, in source pixels.
    pub height: usize,
    /// The colour filter array of a one-channel Bayer source, as
    /// [`crate::FitsFrame::bayer`] reads it (row order resolved); `None` for
    /// a monochrome or three-channel source.
    pub layout: Option<BayerLayout>,
}

/// What a drizzle evaluation covers: the frames, the settings to try and the
/// parts of the reference grid to try them on. The same plan is given to
/// [`crate::analyze_drizzle_geometry`],
/// [`crate::estimate_drizzle_evaluation_memory`] and
/// [`crate::evaluate_drizzle_candidates`].
///
/// The reference grid is the one every mapping names
/// ([`RegisteredFrameMapping::reference_width`], `reference_height`), with as
/// many channels as the mappings' normalization has; the frames must agree
/// on all three. A frame with a layout has one channel and needs a
/// three-channel grid; any other frame has the grid's channel count.
#[derive(Clone, Copy, Debug)]
pub struct DrizzleEvaluationPlan<'a> {
    /// Every frame, in loader index order. At least one.
    pub frames: &'a [DrizzleSourceFrame<'a>],
    /// The settings to try, with the defaults and limits of
    /// [`DrizzleOptions`], in the order results come back. At least one,
    /// except that [`crate::analyze_drizzle_geometry`] takes none and then
    /// reports the sampling alone. Equal candidates are each evaluated.
    pub candidates: &'a [DrizzleOptions],
    /// Rectangles of the reference grid, in reference pixels from 0, with
    /// the origin at the top left and exclusive upper bounds
    /// (`x..x + width`, `y..y + height`). Empty means the whole grid, as one
    /// region. Each must hold a pixel and lie inside the grid. Regions are
    /// independent: overlapping and equal regions each get their own result,
    /// in this order, and their costs add.
    pub regions: &'a [ReferenceRegion],
    /// The most memory a call may plan to hold, in bytes; `None` checks only
    /// that the sizes do not overflow. Each call compares its own need with
    /// it and fails with [`Error::DrizzleMemoryBudget`] before it loads or
    /// allocates anything.
    pub memory_budget_bytes: Option<u64>,
}

/// How a source pixel is spread over the output. Seiza drizzles geometric
/// square drops only. No Rust call takes this type: it exists so that a
/// binding's `kernel` word is refused by name in the core, never served with
/// a square drop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum DrizzleKernel {
    /// A square drop of side `drop_shrink` source pixels.
    #[default]
    Square,
}

impl std::str::FromStr for DrizzleKernel {
    type Err = Error;

    /// `"square"`. Any other word is
    /// `Error::DrizzleUnsupported(DrizzleUnsupported::Kernel { word })`.
    fn from_str(word: &str) -> Result<Self> {
        match word {
            "square" => Ok(Self::Square),
            other => Err(Error::DrizzleUnsupported(DrizzleUnsupported::Kernel {
                word: other.to_owned(),
            })),
        }
    }
}

impl std::fmt::Display for DrizzleKernel {
    /// `"square"`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Square => "square",
        })
    }
}

/// What a drizzle evaluation or geometry analysis was asked for and does not do.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DrizzleUnsupported {
    /// A kernel other than `square`.
    Kernel {
        /// The word asked for.
        word: String,
    },
    /// A mapping for frames binned after calibration.
    BinnedMapping {
        /// The frame's index, from 0.
        frame: usize,
        /// Its [`RegisteredFrameMapping::bin_factor`]; only 1 is served.
        bin_factor: u32,
    },
    /// A mapping that places each channel's photosites separately.
    ChannelSites {
        /// The frame's index, from 0.
        frame: usize,
    },
}

impl std::fmt::Display for DrizzleUnsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Kernel { word } => {
                write!(f, "kernel `{word}`: only square drops are drizzled")
            }
            Self::BinnedMapping { frame, bin_factor } => write!(
                f,
                "frame {frame}'s mapping is for frames binned by {bin_factor}"
            ),
            Self::ChannelSites { frame } => write!(
                f,
                "frame {frame}'s mapping places each channel's photosites separately"
            ),
        }
    }
}

/// The drop sides one candidate gives the plan's frames, by kind of frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DropShrinks {
    /// The drop side, in source pixels, of frames without a layout; `None`
    /// when the plan has no such frame.
    pub(crate) monochrome: Option<f32>,
    /// The drop side of Bayer frames; `None` when the plan has none.
    pub(crate) bayer: Option<f32>,
}

/// A [`DrizzleEvaluationPlan`] that passed every check made before a frame
/// is loaded, with what the checks worked out.
#[derive(Clone, Debug)]
pub(crate) struct Plan<'a> {
    /// The frames, as the plan gives them.
    pub(crate) frames: &'a [DrizzleSourceFrame<'a>],
    /// The candidates, as the plan gives them.
    pub(crate) candidates: &'a [DrizzleOptions],
    /// The regions to evaluate, in request order: the plan's, or the whole
    /// reference grid as one region when it names none.
    pub(crate) regions: Vec<ReferenceRegion>,
    /// The plan's [`DrizzleEvaluationPlan::memory_budget_bytes`].
    pub(crate) memory_budget_bytes: Option<u64>,
    /// The reference grid's width, in pixels.
    pub(crate) reference_width: usize,
    /// The reference grid's height, in pixels.
    pub(crate) reference_height: usize,
    /// The reference grid's channels: 1 or 3.
    pub(crate) channels: usize,
    /// Each candidate's drop sides, in candidate order.
    pub(crate) drop_shrinks: Vec<DropShrinks>,
    /// The largest source's samples, in bytes.
    pub(crate) largest_source_bytes: u64,
}

/// The refusal of sizes no buffer could hold.
pub(crate) fn overflow() -> Error {
    Error::Stack("drizzle evaluation sizes overflow".into())
}

/// `bytes` when one buffer can be that long, which none can past
/// `isize::MAX`.
pub(crate) fn buffer_bytes(bytes: u64) -> Result<u64> {
    if bytes > isize::MAX as u64 {
        return Err(overflow());
    }
    Ok(bytes)
}

/// The bytes of a `width` by `height` source of `channels` channels, which
/// must fit a buffer.
fn source_bytes(width: u64, height: u64, channels: u64) -> Result<u64> {
    width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(channels))
        .and_then(|samples| samples.checked_mul(std::mem::size_of::<f32>() as u64))
        .ok_or_else(overflow)
        .and_then(buffer_bytes)
}

/// The sources drizzled together when the largest takes
/// `largest_source_bytes`: up to four, within half of `band_memory_bytes`,
/// and one at least. The results do not depend on it.
pub(crate) fn frames_together(largest_source_bytes: u64, band_memory_bytes: usize) -> usize {
    let fit = (band_memory_bytes as u64 / 2 / largest_source_bytes.max(1)).max(1);
    FRAMES_TOGETHER.min(usize::try_from(fit).unwrap_or(FRAMES_TOGETHER))
}

impl<'a> Plan<'a> {
    /// Check `plan` for [`crate::evaluate_drizzle_candidates`] and
    /// [`crate::estimate_drizzle_evaluation_memory`]: every check that needs
    /// neither the integration's options nor a loaded frame.
    pub(crate) fn new(plan: &DrizzleEvaluationPlan<'a>) -> Result<Self> {
        if plan.frames.is_empty() {
            return Err(Error::Stack(
                "a drizzle evaluation needs at least one frame".into(),
            ));
        }
        if plan.candidates.is_empty() {
            return Err(Error::Stack(
                "a drizzle evaluation needs at least one candidate".into(),
            ));
        }
        Self::checked(plan)
    }

    /// Check `plan` for [`crate::analyze_drizzle_geometry`], which alone
    /// takes a plan without candidates.
    pub(crate) fn for_geometry(plan: &DrizzleEvaluationPlan<'a>) -> Result<Self> {
        if plan.frames.is_empty() {
            return Err(Error::Stack(
                "a drizzle evaluation needs at least one frame".into(),
            ));
        }
        Self::checked(plan)
    }

    /// The checks of a plan that has a frame.
    fn checked(plan: &DrizzleEvaluationPlan<'a>) -> Result<Self> {
        for (index, candidate) in plan.candidates.iter().enumerate() {
            candidate.validate().map_err(|error| match error {
                Error::Stack(message) => Error::Stack(format!("candidate {index}: {message}")),
                other => other,
            })?;
        }

        let first = plan.frames[0].mapping;
        let (reference_width, reference_height, channels) = (
            first.reference_width(),
            first.reference_height(),
            first.normalization().channels(),
        );
        let mut largest_source_bytes = 0;
        for (index, frame) in plan.frames.iter().enumerate() {
            let mapping = frame.mapping;
            mapping.validate()?;
            if mapping.bin_factor() != 1 {
                return Err(Error::DrizzleUnsupported(
                    DrizzleUnsupported::BinnedMapping {
                        frame: index,
                        bin_factor: mapping.bin_factor(),
                    },
                ));
            }
            if mapping.channel_sites().is_some() {
                return Err(Error::DrizzleUnsupported(
                    DrizzleUnsupported::ChannelSites { frame: index },
                ));
            }
            if frame.width == 0 || frame.height == 0 {
                return Err(Error::Stack(format!("frame {index}'s source is empty")));
            }
            let grid = (
                mapping.reference_width(),
                mapping.reference_height(),
                mapping.normalization().channels(),
            );
            if grid != (reference_width, reference_height, channels) {
                return Err(Error::Stack(format!(
                    "frame {index} maps onto a {}x{} grid with {} channels; frame 0's is \
                     {reference_width}x{reference_height} with {channels}",
                    grid.0, grid.1, grid.2
                )));
            }
            // As the integration the drizzle follows requires.
            if !matches!(channels, 1 | 3) {
                return Err(Error::Stack(format!(
                    "a drizzle evaluation needs a reference of one or three channels, not \
                     {channels}"
                )));
            }
            if frame.layout.is_some() && channels != 3 {
                return Err(Error::Stack(format!(
                    "frame {index} has a Bayer layout, which needs a three-channel reference"
                )));
            }
            let source_channels = if frame.layout.is_some() { 1 } else { channels };
            largest_source_bytes = largest_source_bytes.max(source_bytes(
                frame.width as u64,
                frame.height as u64,
                source_channels as u64,
            )?);
        }

        let whole = ReferenceRegion {
            x: 0,
            y: 0,
            width: reference_width,
            height: reference_height,
        };
        let regions = if plan.regions.is_empty() {
            vec![whole]
        } else {
            plan.regions.to_vec()
        };
        for (index, region) in regions.iter().enumerate() {
            let inside = |origin: usize, size: usize, limit: usize| {
                size > 0 && origin.checked_add(size).is_some_and(|edge| edge <= limit)
            };
            if !inside(region.x, region.width, reference_width)
                || !inside(region.y, region.height, reference_height)
            {
                return Err(Error::Stack(format!(
                    "drizzle region {index} ({}x{} at ({}, {})) is empty or outside the \
                     {reference_width}x{reference_height} reference",
                    region.width, region.height, region.x, region.y
                )));
            }
        }

        // Every drizzle, of a region too, counts its samples over the whole
        // output grid, which must not overflow at the largest scale asked
        // for.
        let scale = plan
            .candidates
            .iter()
            .map(|candidate| candidate.scale as usize)
            .max()
            .unwrap_or(1);
        reference_width
            .checked_mul(scale)
            .zip(reference_height.checked_mul(scale))
            .and_then(|(width, height)| width.checked_mul(height))
            .and_then(|pixels| pixels.checked_mul(channels))
            .ok_or_else(overflow)?;

        let (mut plain, mut bayer) = (false, false);
        for frame in plan.frames {
            match frame.layout {
                Some(_) => bayer = true,
                None => plain = true,
            }
        }
        let drop_shrinks = plan
            .candidates
            .iter()
            .map(|candidate| DropShrinks {
                monochrome: plain.then(|| candidate.shrink_for(false)),
                bayer: bayer.then(|| candidate.shrink_for(true)),
            })
            .collect();

        Ok(Self {
            frames: plan.frames,
            candidates: plan.candidates,
            regions,
            memory_budget_bytes: plan.memory_budget_bytes,
            reference_width,
            reference_height,
            channels,
            drop_shrinks,
            largest_source_bytes,
        })
    }

    /// The channels of frame `index`'s calibrated source: one with a
    /// layout, otherwise the reference grid's.
    pub(crate) fn source_channels(&self, index: usize) -> usize {
        if self.frames[index].layout.is_some() {
            1
        } else {
            self.channels
        }
    }

    /// Hold `estimate` to the plan's budget:
    /// [`Error::DrizzleMemoryBudget`] when its peak is over.
    pub(crate) fn admit(&self, estimate: &DrizzleEvaluationMemory) -> Result<()> {
        match self.memory_budget_bytes {
            Some(budget_bytes) if estimate.peak_bytes > budget_bytes => {
                Err(Error::DrizzleMemoryBudget {
                    estimate: *estimate,
                    budget_bytes,
                })
            }
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{LinearImage, NormalizationMap, SimilarityTransform};

    /// A mapping onto a `width` by `height` reference of `channels`
    /// channels, moved by `(dx, dy)`.
    pub(crate) fn mapping(
        width: usize,
        height: usize,
        channels: usize,
        (dx, dy): (f64, f64),
    ) -> RegisteredFrameMapping {
        let reference = LinearImage::new(
            width,
            height,
            channels,
            vec![0.0; width * height * channels],
        )
        .unwrap();
        RegisteredFrameMapping::new(
            width,
            height,
            SimilarityTransform {
                scale: 1.0,
                rotation_radians: 0.0,
                translation_x: dx,
                translation_y: dy,
            },
            NormalizationMap::identity(&reference),
        )
        .unwrap()
    }

    /// `mapping` with a gentle quadratic warp.
    pub(crate) fn warped(mapping: &RegisteredFrameMapping) -> RegisteredFrameMapping {
        let (width, height) = (mapping.reference_width(), mapping.reference_height());
        let pairs = (0..=4)
            .flat_map(|row| (0..=4).map(move |column| (column, row)))
            .map(|(column, row)| {
                let (x, y) = (
                    column as f64 * width as f64 / 4.0,
                    row as f64 * height as f64 / 4.0,
                );
                let bend = 1.0e-4 * (x - width as f64 / 2.0).powi(2);
                ((x, y), (x + 0.5 + bend, y - 0.25))
            })
            .collect::<Vec<_>>();
        let mut mapping = mapping.clone();
        mapping
            .set_warp(Some(
                crate::registration::PolynomialWarp::fit(2, width, height, &pairs).unwrap(),
            ))
            .unwrap();
        mapping
    }

    /// A mapping onto a reference grid too large for any buffer, which no
    /// image could be built for.
    fn vast_mapping() -> RegisteredFrameMapping {
        wide_mapping(usize::MAX / 2, usize::MAX / 2)
    }

    /// An unmoved frame's mapping onto a `width` by `height` reference no
    /// image of which is made.
    fn wide_mapping(width: usize, height: usize) -> RegisteredFrameMapping {
        let normalization = serde_json::from_value(serde_json::json!({
            "schema_version": 1,
            "width": width,
            "height": height,
            "channels": 1,
            "tile_size": width.max(height),
            "columns": 1,
            "rows": 1,
            "gains": [1.0],
            "offsets": [0.0],
        }))
        .unwrap();
        RegisteredFrameMapping::new(width, height, SimilarityTransform::IDENTITY, normalization)
            .unwrap()
    }

    pub(crate) const RGGB: BayerLayout = BayerLayout {
        pattern: seiza_fits::BayerPattern::Rggb,
        x_offset: 0,
        y_offset: 0,
    };

    fn frame(mapping: &RegisteredFrameMapping) -> DrizzleSourceFrame<'_> {
        DrizzleSourceFrame {
            mapping,
            width: mapping.reference_width(),
            height: mapping.reference_height(),
            layout: None,
        }
    }

    const ONCE: DrizzleOptions = DrizzleOptions {
        scale: 1,
        drop_shrink: None,
    };

    fn plan<'a>(
        frames: &'a [DrizzleSourceFrame<'a>],
        candidates: &'a [DrizzleOptions],
        regions: &'a [ReferenceRegion],
    ) -> DrizzleEvaluationPlan<'a> {
        DrizzleEvaluationPlan {
            frames,
            candidates,
            regions,
            memory_budget_bytes: None,
        }
    }

    fn region(x: usize, y: usize, width: usize, height: usize) -> ReferenceRegion {
        ReferenceRegion {
            x,
            y,
            width,
            height,
        }
    }

    /// The message of the `Error::Stack` a plan is refused with.
    fn refusal(plan: &DrizzleEvaluationPlan<'_>) -> String {
        match Plan::new(plan) {
            Err(Error::Stack(message)) => message,
            Err(other) => panic!("refused with {other:?}"),
            Ok(_) => panic!("the plan was accepted"),
        }
    }

    #[test]
    fn a_plan_is_resolved_to_its_grid_regions_and_drop_sizes() {
        let (mono, colour) = (
            mapping(40, 30, 1, (0.5, 0.0)),
            mapping(40, 30, 3, (0.0, 0.0)),
        );
        let candidates = [
            ONCE,
            DrizzleOptions {
                scale: 2,
                drop_shrink: Some(0.6),
            },
        ];

        // Monochrome frames, no region: the whole grid, and no Bayer size.
        let frames = [frame(&mono), frame(&mono)];
        let resolved = Plan::new(&plan(&frames, &candidates, &[])).unwrap();
        assert_eq!(
            (
                resolved.reference_width,
                resolved.reference_height,
                resolved.channels
            ),
            (40, 30, 1)
        );
        assert_eq!(resolved.regions, [region(0, 0, 40, 30)]);
        assert_eq!(
            resolved.drop_shrinks,
            [
                DropShrinks {
                    monochrome: Some(crate::MONOCHROME_DROP_SHRINK),
                    bayer: None
                },
                DropShrinks {
                    monochrome: Some(0.6),
                    bayer: None
                },
            ]
        );
        assert_eq!(resolved.source_channels(0), 1);
        assert_eq!(resolved.largest_source_bytes, 40 * 30 * 4);
        assert_eq!(resolved.memory_budget_bytes, None);

        // A colour frame beside a Bayer one, which is smaller than the
        // reference: both default sizes, and regions kept as asked, in
        // order, equal ones included.
        let frames = [
            frame(&colour),
            DrizzleSourceFrame {
                mapping: &colour,
                width: 36,
                height: 28,
                layout: Some(RGGB),
            },
        ];
        let regions = [
            region(39, 29, 1, 1),
            region(0, 0, 40, 30),
            region(39, 29, 1, 1),
        ];
        let asked = DrizzleEvaluationPlan {
            memory_budget_bytes: Some(7),
            ..plan(&frames, &candidates, &regions)
        };
        let resolved = Plan::new(&asked).unwrap();
        assert_eq!(resolved.channels, 3);
        assert_eq!(resolved.regions, regions);
        assert_eq!(
            resolved.drop_shrinks,
            [
                DropShrinks {
                    monochrome: Some(crate::MONOCHROME_DROP_SHRINK),
                    bayer: Some(crate::BAYER_DROP_SHRINK)
                },
                DropShrinks {
                    monochrome: Some(0.6),
                    bayer: Some(0.6)
                },
            ]
        );
        assert_eq!(
            (resolved.source_channels(0), resolved.source_channels(1)),
            (3, 1)
        );
        assert_eq!(resolved.largest_source_bytes, 40 * 30 * 3 * 4);
        assert_eq!(resolved.memory_budget_bytes, Some(7));
        assert_eq!(resolved.frames.len(), 2);
        assert_eq!(resolved.candidates, candidates);
    }

    #[test]
    fn a_plan_without_frames_or_candidates_is_refused() {
        let mono = mapping(40, 30, 1, (0.0, 0.0));
        let frames = [frame(&mono)];
        assert_eq!(
            refusal(&plan(&[], &[ONCE], &[])),
            "a drizzle evaluation needs at least one frame"
        );
        assert_eq!(
            refusal(&plan(&frames, &[], &[])),
            "a drizzle evaluation needs at least one candidate"
        );
        // The geometry alone is analysed without candidates, never without
        // frames.
        let resolved = Plan::for_geometry(&plan(&frames, &[], &[])).unwrap();
        assert!(resolved.candidates.is_empty() && resolved.drop_shrinks.is_empty());
        assert!(matches!(
            Plan::for_geometry(&plan(&[], &[], &[])),
            Err(Error::Stack(message)) if message == "a drizzle evaluation needs at least one frame"
        ));
    }

    #[test]
    fn a_candidate_outside_the_drizzle_s_limits_is_refused_by_its_index() {
        let mono = mapping(40, 30, 1, (0.0, 0.0));
        let frames = [frame(&mono)];
        for (scale, drop_shrink, message) in [
            (0, None, "candidate 1: drizzle scale must be 1 to 4"),
            (5, None, "candidate 1: drizzle scale must be 1 to 4"),
            (
                2,
                Some(0.0),
                "candidate 1: drizzle drop shrink must be greater than 0 and at most 1",
            ),
            (
                2,
                Some(1.5),
                "candidate 1: drizzle drop shrink must be greater than 0 and at most 1",
            ),
            (
                2,
                Some(f32::NAN),
                "candidate 1: drizzle drop shrink must be greater than 0 and at most 1",
            ),
        ] {
            let candidates = [ONCE, DrizzleOptions { scale, drop_shrink }];
            assert_eq!(refusal(&plan(&frames, &candidates, &[])), message);
            // The geometry analysis holds its candidates to the same limits.
            assert!(matches!(
                Plan::for_geometry(&plan(&frames, &candidates, &[])),
                Err(Error::Stack(refused)) if refused == message
            ));
        }
    }

    #[test]
    fn frames_that_disagree_on_the_reference_grid_are_refused() {
        let (mono, wider) = (
            mapping(40, 30, 1, (0.0, 0.0)),
            mapping(41, 30, 1, (0.0, 0.0)),
        );
        let colour = mapping(40, 30, 3, (0.0, 0.0));
        assert_eq!(
            refusal(&plan(
                &[frame(&mono), frame(&mono), frame(&wider)],
                &[ONCE],
                &[]
            )),
            "frame 2 maps onto a 41x30 grid with 1 channels; frame 0's is 40x30 with 1"
        );
        assert_eq!(
            refusal(&plan(&[frame(&mono), frame(&colour)], &[ONCE], &[])),
            "frame 1 maps onto a 40x30 grid with 3 channels; frame 0's is 40x30 with 1"
        );
    }

    #[test]
    fn a_layout_needs_a_three_channel_reference() {
        let mono = mapping(40, 30, 1, (0.0, 0.0));
        let frames = [
            frame(&mono),
            DrizzleSourceFrame {
                layout: Some(RGGB),
                ..frame(&mono)
            },
        ];
        assert_eq!(
            refusal(&plan(&frames, &[ONCE], &[])),
            "frame 1 has a Bayer layout, which needs a three-channel reference"
        );
    }

    #[test]
    fn a_reference_of_two_channels_is_refused() {
        let normalization: NormalizationMap = serde_json::from_value(serde_json::json!({
            "schema_version": 1,
            "width": 40,
            "height": 30,
            "channels": 2,
            "tile_size": 40,
            "columns": 1,
            "rows": 1,
            "gains": [1.0, 1.0],
            "offsets": [0.0, 0.0],
        }))
        .unwrap();
        let pair =
            RegisteredFrameMapping::new(40, 30, SimilarityTransform::IDENTITY, normalization)
                .unwrap();
        assert_eq!(
            refusal(&plan(&[frame(&pair)], &[ONCE], &[])),
            "a drizzle evaluation needs a reference of one or three channels, not 2"
        );
    }

    #[test]
    fn an_empty_source_is_refused() {
        let mono = mapping(40, 30, 1, (0.0, 0.0));
        for (width, height) in [(0, 30), (40, 0)] {
            let frames = [
                frame(&mono),
                DrizzleSourceFrame {
                    width,
                    height,
                    ..frame(&mono)
                },
            ];
            assert_eq!(
                refusal(&plan(&frames, &[ONCE], &[])),
                "frame 1's source is empty"
            );
        }
    }

    #[test]
    fn binned_and_channel_site_mappings_are_refused_by_kind() {
        let mono = mapping(40, 30, 1, (0.0, 0.0));
        let mut binned = mono.clone();
        binned.set_bin_factor(2);
        match Plan::new(&plan(&[frame(&mono), frame(&binned)], &[ONCE], &[])) {
            Err(Error::DrizzleUnsupported(unsupported)) => {
                assert_eq!(
                    unsupported,
                    DrizzleUnsupported::BinnedMapping {
                        frame: 1,
                        bin_factor: 2
                    }
                );
                assert_eq!(
                    unsupported.to_string(),
                    "frame 1's mapping is for frames binned by 2"
                );
            }
            other => panic!("{other:?}"),
        }

        let colour = mapping(40, 30, 3, (0.0, 0.0));
        let mut sited = colour.clone();
        sited.set_channel_sites(Some(crate::registration::ChannelSites([
            (-0.25, -0.25),
            (0.0, 0.0),
            (0.25, 0.25),
        ])));
        let frames = [frame(&colour), frame(&colour), frame(&sited)];
        for resolved in [
            Plan::new(&plan(&frames, &[ONCE], &[])),
            Plan::for_geometry(&plan(&frames, &[], &[])),
        ] {
            match resolved {
                Err(error @ Error::DrizzleUnsupported(_)) => {
                    assert!(matches!(
                        error,
                        Error::DrizzleUnsupported(DrizzleUnsupported::ChannelSites { frame: 2 })
                    ));
                    assert_eq!(
                        error.to_string(),
                        "unsupported drizzle request: frame 2's mapping places each channel's \
                         photosites separately"
                    );
                }
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn a_region_that_is_empty_or_outside_the_reference_is_refused() {
        let mono = mapping(40, 30, 1, (0.0, 0.0));
        let frames = [frame(&mono)];
        for (bad, message) in [
            (
                region(4, 4, 0, 5),
                "drizzle region 1 (0x5 at (4, 4)) is empty or outside the 40x30 reference",
            ),
            (
                region(4, 4, 5, 0),
                "drizzle region 1 (5x0 at (4, 4)) is empty or outside the 40x30 reference",
            ),
            (
                region(36, 0, 5, 5),
                "drizzle region 1 (5x5 at (36, 0)) is empty or outside the 40x30 reference",
            ),
            (
                region(0, 26, 5, 5),
                "drizzle region 1 (5x5 at (0, 26)) is empty or outside the 40x30 reference",
            ),
            (
                region(40, 0, 1, 1),
                "drizzle region 1 (1x1 at (40, 0)) is empty or outside the 40x30 reference",
            ),
        ] {
            let regions = [region(0, 0, 40, 30), bad];
            assert_eq!(refusal(&plan(&frames, &[ONCE], &regions)), message);
        }
        // An edge past the largest number is outside, not a wrapped sum.
        let regions = [region(2, 0, usize::MAX, 1)];
        assert!(
            refusal(&plan(&frames, &[ONCE], &regions)).ends_with("outside the 40x30 reference")
        );
        let regions = [region(0, usize::MAX, 1, 2)];
        assert!(
            refusal(&plan(&frames, &[ONCE], &regions)).ends_with("outside the 40x30 reference")
        );
    }

    #[test]
    fn sizes_no_buffer_could_hold_are_refused() {
        // A reference grid whose samples overflow.
        let vast = vast_mapping();
        let frames = [DrizzleSourceFrame {
            mapping: &vast,
            width: 40,
            height: 30,
            layout: None,
        }];
        assert_eq!(
            refusal(&plan(&frames, &[ONCE], &[])),
            "drizzle evaluation sizes overflow"
        );
        // One that fits at the first candidate's scale and not at the
        // second's.
        let wide = wide_mapping(1 << 30, 1 << 32);
        let frames = [DrizzleSourceFrame {
            mapping: &wide,
            width: 40,
            height: 30,
            layout: None,
        }];
        let scaled = |scale| DrizzleOptions {
            scale,
            drop_shrink: None,
        };
        let small = [ReferenceRegion {
            x: 0,
            y: 0,
            width: 8,
            height: 8,
        }];
        assert!(Plan::new(&plan(&frames, &[ONCE], &small)).is_ok());
        assert_eq!(
            refusal(&plan(&frames, &[ONCE, scaled(4)], &small)),
            "drizzle evaluation sizes overflow"
        );
        // A source whose samples do.
        let mono = mapping(40, 30, 1, (0.0, 0.0));
        let frames = [DrizzleSourceFrame {
            mapping: &mono,
            width: usize::MAX / 2,
            height: 3,
            layout: None,
        }];
        assert_eq!(
            refusal(&plan(&frames, &[ONCE], &[])),
            "drizzle evaluation sizes overflow"
        );
    }

    #[test]
    fn sources_are_drizzled_together_within_half_the_band_memory() {
        let megabyte = 1 << 20;
        assert_eq!(frames_together(megabyte, 1 << 30), 4);
        assert_eq!(frames_together(megabyte, 8 * megabyte as usize), 4);
        assert_eq!(frames_together(megabyte, 6 * megabyte as usize), 3);
        assert_eq!(frames_together(megabyte, 2 * megabyte as usize), 1);
        assert_eq!(frames_together(megabyte, 0), 1);
        assert_eq!(frames_together(0, 0), 1);
        assert_eq!(frames_together(u64::MAX, usize::MAX), 1);
        // A plan's largest source is what counts.
        let mono = mapping(40, 30, 1, (0.0, 0.0));
        let frames = [
            frame(&mono),
            DrizzleSourceFrame {
                width: 80,
                height: 60,
                ..frame(&mono)
            },
        ];
        let resolved = Plan::new(&plan(&frames, &[ONCE], &[])).unwrap();
        assert_eq!(resolved.largest_source_bytes, 80 * 60 * 4);
        assert_eq!(
            frames_together(resolved.largest_source_bytes, 3 * 2 * 19_200),
            3
        );
    }

    #[test]
    fn a_budget_admits_its_own_size_and_nothing_larger() {
        let mono = mapping(40, 30, 1, (0.0, 0.0));
        let frames = [frame(&mono)];
        let estimate = DrizzleEvaluationMemory {
            peak_bytes: 1000,
            ..Default::default()
        };
        let budgeted = |memory_budget_bytes| {
            Plan::new(&DrizzleEvaluationPlan {
                memory_budget_bytes,
                ..plan(&frames, &[ONCE], &[])
            })
            .unwrap()
            .admit(&estimate)
        };
        assert!(budgeted(None).is_ok());
        assert!(budgeted(Some(1000)).is_ok());
        match budgeted(Some(999)) {
            Err(
                error @ Error::DrizzleMemoryBudget {
                    estimate: refused,
                    budget_bytes: 999,
                },
            ) => {
                assert_eq!(refused, estimate);
                assert_eq!(
                    error.to_string(),
                    "drizzle evaluation needs an estimated 1000 bytes, over its budget of 999 \
                     bytes"
                );
            }
            other => panic!("{other:?}"),
        }
    }
}
