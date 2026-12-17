//! The compositor on the GPU: a fast render of a [`Picture`] that follows
//! the CPU render in [`crate::render`].
//!
//! The CPU render is the reference. This one draws the same picture with
//! wgpu for a canvas that redraws as a person edits, and for hosts that want
//! speed over the last bits: its inputs and stretch tables are half floats,
//! a computed mask's smoothing is a 33-tap Gaussian clamped at the drawn
//! area's edge, at half the drawn size when a host asks for that
//! ([`GpuCompositor::draw_coarsely`]), a mask is grown in drawn pixels
//! with at most sixteen steps to each side of a pass
//! ([`crate::grow`]), and an uncovered pixel draws
//! as black rather than `NaN`. A host says where an input has no sample
//! with a texel below 0 ([`NO_SAMPLE`]), which a picture drawn layer by
//! layer ([`crate::picture::Cover::EachLayer`]) leaves its layers out by.
//! `tests/gpu.rs` holds the two renders together.
//!
//! A host owns the device, the input textures and where the picture goes:
//! it packs a picture once with [`GpuScene::new`], makes [`GpuTargets`] the
//! size of the area it draws, and calls [`GpuCompositor::draw`] with the
//! input tiles in view. The finished picture is left in the targets'
//! `finished` texture in the picture's working space; a host applies its own
//! display transform when it presents it. [`render_gpu`] does all of that
//! for a picture read from a [`crate::render::Source`].

mod display;
mod headless;

pub use display::{DISPLAY_SHADER, DisplayMapping};
pub use headless::{GpuContext, render_gpu};

use crate::picture::{
    Adjustment, Blend, FinishKind, GradientEasing, InputRead, Layer, LayerKind, LayeredStage,
    LuminanceCurveStage, LuminanceTarget, MaskPart, Picture, Segment, SegmentBlend, Transfer,
    TransferStage,
};
use bytemuck::{Pod, Zeroable};
use seiza_stretch::LayeredMaps;
use seiza_stretch::{ColorStrategy, ResolvedCurve};
use std::sync::{Arc, Weak};

/// The most layers one draw combines.
pub const MAX_LAYERS: usize = 24;
/// The most Finish steps one draw applies.
pub const MAX_FINISH_STEPS: usize = 8;
/// The most painted masks one draw holds, besides the overlay.
pub const MAX_MASKS: usize = 15;
/// The most heals of single layers one draw applies.
pub const MAX_HEALS: usize = 16;
/// The most layers with heals of their own one draw applies.
pub const MAX_HEALED_LAYERS: usize = 4;
/// The most computed masks one draw holds.
pub const MAX_COMPUTED_MASKS: usize = 8;
/// The most inputs one computed mask reads.
pub const MAX_COMPUTED_READS: usize = 8;
/// The floats of one computed mask: four for each read, then its shape,
/// its touch-ups and its program.
const COMPUTED_FLOATS: usize = 4 * MAX_COMPUTED_READS + 12;
/// The most steps the pixel math programs of one draw have together.
pub const MAX_PROGRAM_STEPS: usize = 256;
/// The entries in one row of the stretch table.
pub const STRETCH_TABLE_WIDTH: usize = 4096;
/// The stretch table's rows for layers: one per transfer a layer or a
/// computed mask reads through, and one per layered stretch for what
/// follows it.
pub const LAYER_ROWS: usize = MAX_LAYERS + MAX_LAYERED;
/// The rows of the stretch table: the layers', then three per Finish step
/// that maps the picture through curves, then the heals'.
const STRETCH_TABLE_ROWS: usize = HEAL_ROWS_FROM + 2 * MAX_HEALS + 6 * MAX_FINISH_STEPS;
/// The first of the table's rows that hold what heals add along their
/// strokes: two for each heal of one layer and six for each step that
/// heals, a row for each side's channel.
const HEAL_ROWS_FROM: usize = LAYER_ROWS + 3 * MAX_FINISH_STEPS;
/// The numbers of a Finish step as the shaders read it: 28, then the 24 a
/// color mixer or a color grading packs.
const FINISH_FLOATS: usize = 52;
/// The first of a Finish step's numbers that hold a color mixer or a color
/// grading.
const FINISH_COLOR: usize = 28;
/// The numbers of a heal of one layer as the shaders read it.
const HEAL_FLOATS: usize = 16;
/// The mask layer that holds the overlay.
const OVERLAY_LAYER: u32 = MAX_MASKS as u32;

const MASK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
const SMOOTHED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
const HEALED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
/// The combined picture, before the Finish steps, and what a step in the
/// stack makes of the layers beneath it. Float, so a sum is not clipped
/// before a step that brings it back into range; full floats, so the steps
/// that read it, and each stage of a stack drawn in stages, add no rounding
/// of half floats (a heal and two local Tone steps in the stack were three
/// times further from the CPU with half floats). Only loaded, never
/// filtered.
const COMBINED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
/// The local passes' measurements and means. Full floats: a window's
/// variance is the difference of two means, which half floats would lose.
const LOCAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
/// The layered stretches' maps, read by the layer passes.
const LAYERED_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;
/// The most layers with a layered stretch one draw stretches on the GPU;
/// another is drawn with its curve alone and named in `left_out`.
pub const MAX_LAYERED: usize = 12;
/// The most steps one draw measures windows for, Tone steps that read
/// neighborhoods and multiscale steps together; another is drawn with each
/// pixel alone and named in `left_out`. A Tone step whose Clarity reads a
/// window other than the one its other controls read counts as two, and so
/// does a local histogram equalization.
pub const MAX_LOCAL_TONES: usize = 4;
/// The widest a local window is drawn, in drawn pixels either side, however
/// far the view is zoomed in.
const MAX_WINDOW_RADIUS: f64 = 256.0;
/// The most input tiles one draw reads.
const MAX_TILE_INSTANCES: u64 = 4096;

const GLOBALS_SHADER: &str = include_str!("globals.wgsl");
const LAYERS_SHADER: &str = include_str!("layers.wgsl");
const FINISH_SHADER: &str = include_str!("finish.wgsl");

/// A shader's whole source: the globals every pass shares, then its body.
fn shader_source(body: &str) -> String {
    format!("{GLOBALS_SHADER}\n{body}")
}

/// What a host writes in an input texture where the input has no sample:
/// see [`GpuInput`].
pub const NO_SAMPLE: f32 = -1.0;

/// Where one of a picture's inputs is on the GPU: its layer in the input
/// textures, and the value a texel of 1 stands for. Input textures hold each
/// input's samples divided by its scale and kept within 0 to 1.
///
/// A texel below 0 is a place the input has no sample. Everything reads it
/// as 0, and a picture whose cover is [`crate::picture::Cover::EachLayer`]
/// leaves out there each layer that needs the input. A host that has no
/// such places, or draws them as black, writes 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuInput {
    pub layer: usize,
    pub scale: f32,
}

/// One part of a painted mask, as the GPU draws it: a brush segment, or a
/// gradient, which is drawn over the whole area.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuSegment {
    /// A segment's ends; a linear gradient's start and end; a radial
    /// gradient's center.
    from: [f32; 2],
    /// A radial gradient's radii.
    to: [f32; 2],
    /// A segment's radius; a radial gradient's rotation.
    radius: f32,
    /// A segment's hardness; for a radial gradient, 1 less its feather.
    hardness: f32,
    value: f32,
    /// 0 moves the mask toward the value, 1 raises it, 2 lowers it.
    blend: f32,
    /// 0 a brush segment, 1 a linear gradient, 2 a radial gradient.
    shape: f32,
    /// A gradient's easing: 0 linear, 1 smooth.
    easing: f32,
    /// 1 for a radial gradient that covers outside its ellipse.
    inverted: f32,
    unused: f32,
}

fn blend_slot(blend: SegmentBlend) -> f32 {
    match blend {
        SegmentBlend::Toward => 0.0,
        SegmentBlend::Raise => 1.0,
        SegmentBlend::Lower => 2.0,
    }
}

fn easing_slot(easing: GradientEasing) -> f32 {
    match easing {
        GradientEasing::Linear => 0.0,
        GradientEasing::Smooth => 1.0,
    }
}

impl From<&Segment> for GpuSegment {
    fn from(segment: &Segment) -> Self {
        Self {
            from: segment.from,
            to: segment.to,
            radius: segment.radius,
            hardness: segment.hardness,
            value: segment.value,
            blend: blend_slot(segment.blend),
            ..Self::default()
        }
    }
}

impl From<&MaskPart> for GpuSegment {
    fn from(part: &MaskPart) -> Self {
        match part {
            MaskPart::Stroke(segment) => Self::from(segment),
            MaskPart::Linear(gradient) => Self {
                from: gradient.start,
                to: gradient.end,
                value: gradient.value,
                blend: blend_slot(gradient.blend),
                shape: 1.0,
                easing: easing_slot(gradient.easing),
                ..Self::default()
            },
            MaskPart::Radial(gradient) => Self {
                from: gradient.center,
                to: gradient.radii.map(f32::abs),
                radius: gradient.rotation,
                hardness: 1.0 - gradient.feather.clamp(0.0, 1.0),
                value: gradient.value,
                blend: blend_slot(gradient.blend),
                shape: 2.0,
                easing: easing_slot(gradient.easing),
                inverted: f32::from(gradient.inverted),
                unused: 0.0,
            },
        }
    }
}

/// A mask's segments as runs that blend alike, in the order painted: each
/// run's blend, its first segment counted from `first`, and how many.
fn blend_runs(segments: &[GpuSegment], first: u32) -> Vec<(usize, u32, u32)> {
    let mut runs: Vec<(usize, u32, u32)> = Vec::new();
    for (at, segment) in segments.iter().enumerate() {
        let blend = (segment.blend as usize).min(2);
        match runs.last_mut() {
            Some((last, _, count)) if *last == blend => *count += 1,
            _ => runs.push((blend, first + at as u32, 1)),
        }
    }
    runs
}

/// The floats of one layer as the shaders read it: six vec4s.
const LAYER_FLOATS: usize = 32;
/// The most inputs the GPU checks for a sample before it draws a layer.
pub const MAX_LAYER_NEEDS: usize = 8;

/// A range mask as the shaders read it: low, high and feather, then 1; no
/// mask has a feather of -1.
fn range_slots(range: Option<crate::picture::RangeMask>) -> [f32; 4] {
    match range {
        Some(range) => [range.low, range.high, range.feather.max(0.0), 1.0],
        None => [0.0, 0.0, -1.0, 0.0],
    }
}

/// One computed mask as the shaders read it, with the two settings a draw
/// turns into drawn pixels.
#[derive(Clone, Copy, Debug)]
struct PackedMask {
    floats: [f32; COMPUTED_FLOATS],
    /// The blur's standard deviation in the picture's pixels: 0 for none.
    smoothing: f32,
    /// How far the mask is grown, or shrunk when below 0, in the picture's
    /// pixels: 0 for neither.
    grow: f32,
}

impl PackedMask {
    /// Whether the mask is worked out into a texture before the layers
    /// read it, as a mask that reads its neighbors is.
    fn is_drawn_first(&self) -> bool {
        self.smoothing > 0.0 || self.grow != 0.0
    }
}

/// A picture packed for the GPU: its entries as the shaders read them, the
/// rows of its stretch table, and its masks' segments.
#[derive(Clone, Debug, Default)]
pub struct GpuScene {
    layers: Vec<[f32; LAYER_FLOATS]>,
    computed: Vec<PackedMask>,
    /// The steps of the pixel math programs the computed masks and the
    /// pixel math steps run, one after another.
    programs: Vec<[f32; 2]>,
    /// For the pixel math step about to be packed: the computed slot that
    /// holds its reads, or -1 for a step with none.
    math_reads: f32,
    finish: Vec<([f32; FINISH_FLOATS], Option<[i64; 2]>)>,
    /// How many of [`Self::finish`] are the Finish stage's: the steps in
    /// the stack follow them.
    finish_count: usize,
    /// The Finish steps whose neighborhoods the local passes measure, in
    /// order: each one's layer in the local textures is its place here. A
    /// Tone step whose Clarity has a window of its own may be here twice.
    local: Vec<usize>,
    /// Each such step's two windows.
    local_windows: Vec<LocalWindows>,
    /// The steps in the stack that read neighbors, in order: the layers
    /// are drawn in stages that end at each.
    stages: Vec<StackStage>,
    healed: Vec<[f32; 4]>,
    heals: Vec<([f32; HEAL_FLOATS], [i64; 2])>,
    /// What heals add along their strokes, a row of the stretch table for
    /// each side's channel, from [`HEAL_ROWS_FROM`].
    heal_rows: Vec<Vec<f32>>,
    rows: Vec<Vec<f32>>,
    finish_rows: Vec<[Vec<f32>; 3]>,
    masks: Vec<Vec<GpuSegment>>,
    /// The weights of the picture's luminance, from its working space.
    luma: [f32; 3],
    /// The picture's working space, for the steps that work in OKLab.
    space: crate::space::WorkingSpace,
    /// The brightest value the picture shows, which screen works up to.
    peak: f32,
    /// Each layered stretch the layers read: its constants as the shader
    /// reads them, and its maps.
    layered: Vec<([f32; LAYERED_CONSTANTS], Arc<LayeredMaps>)>,
    /// What the GPU cannot draw of the picture, by name.
    pub left_out: Vec<String>,
    /// Whether something was left out for want of room, which drawing the
    /// layers in batches makes: more layers, masks, stretches or steps
    /// than one draw holds.
    overflow: bool,
    /// For a batch after the first: how many groups are open where it
    /// starts, kept and flattened. It starts from what the batch before it
    /// drew, and what was beneath each open group.
    carried: Option<(usize, usize)>,
    /// For a batch before the last: how many groups are open where it
    /// ends, kept and flattened, which the next batch carries on.
    carry_out: (usize, usize),
    /// The batches after this one, in order, when the picture needs more
    /// than one draw holds.
    more: Vec<GpuScene>,
}

/// The two windows a step's local passes measure, in picture pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
enum LocalWindows {
    /// The half-widths of two square windows whose means are taken: Tone's
    /// local and detail windows, its Clarity and detail windows, or a
    /// multiscale step's wide and fine ones.
    Boxes([usize; 2]),
    /// An unsharp mask's: a Gaussian of `sigma`, and a square window of
    /// half-width `window` whose means and range are taken.
    Unsharp { sigma: f32, window: usize },
    /// A glow's or a color noise reduction's: a Gaussian of `sigma`, of
    /// the light each pixel gives it. It has no second window.
    Gaussian { sigma: f32 },
    /// A local histogram equalization's: a square window of half-width
    /// `radius`, of one half of its eight bins, the first or the second.
    Histogram { radius: usize, second: bool },
}

/// A step in the stack that reads neighbors: a heal, a Tone step that
/// reads neighborhoods, a multiscale step, an unsharp mask, a glow, a color
/// noise reduction or a local histogram equalization. The
/// layers beneath it are drawn first, then the step on them, and the
/// layers above it start from what it made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StackStage {
    /// The step's layer.
    layer: usize,
    /// Its place in the Finish steps' table.
    step: usize,
    /// How many groups the step is inside, and how many past the deepest
    /// kept are open there: where the next stage starts.
    depth: usize,
    flattened: usize,
}

/// How many drawn pixels one pixel of a window's means covers, each way,
/// when draws work coarsely: more for a window of more drawn pixels.
fn coarse_window(drawn: f32) -> u32 {
    match drawn as u32 {
        32.. => 4,
        12.. => 2,
        _ => 1,
    }
}

/// A transfer as a stretch-table row: entry `i` is the transfer of the
/// sample `(i / (width - 1))² × scale`, so a row is indexed by the square
/// root of a texel, where a stretch is steepest.
///
/// With `before_layered`, the row stops before a layered stage: the shader
/// does the layered stretch itself, reading its maps.
fn transfer_row(read: &InputRead, scale: f32, before_layered: bool) -> Vec<f32> {
    let last = (STRETCH_TABLE_WIDTH - 1) as f32;
    let mut samples: Vec<f32> = (0..STRETCH_TABLE_WIDTH)
        .map(|index| (index as f32 / last).powi(2) * scale)
        .collect();
    if before_layered {
        let stages = read
            .transfer
            .stages
            .iter()
            .take_while(|stage| !reads_maps(stage))
            .cloned();
        Transfer::of(stages).apply(&mut samples);
    } else {
        read.transfer.apply(&mut samples);
    }
    samples
}

/// The stages after a transfer's layered stage as a stretch-table row over
/// the stage's range: entry `i` is their transfer of `i / (width - 1) ×
/// peak`. `None` when nothing follows but a clamp to that range.
fn after_layered_row(read: &InputRead, peak: f32) -> Option<Vec<f32>> {
    let after: Vec<TransferStage> = read
        .transfer
        .stages
        .iter()
        .skip_while(|stage| !reads_maps(stage))
        .skip(1)
        .cloned()
        .collect();
    let trivial = after.iter().all(
        |stage| matches!(stage, TransferStage::Clamp { low, high } if *low <= 0.0 && *high >= peak),
    );
    if trivial {
        return None;
    }
    let last = (STRETCH_TABLE_WIDTH - 1) as f32;
    let mut samples: Vec<f32> = (0..STRETCH_TABLE_WIDTH)
        .map(|index| index as f32 / last * peak)
        .collect();
    Transfer::of(after).apply(&mut samples);
    Some(samples)
}

/// Whether the shader draws a stage itself, past the row of the stages
/// before it: a layered stretch or core compression, which read maps of the
/// whole picture, or a curve of a luminance that another input holds.
fn reads_maps(stage: &TransferStage) -> bool {
    matches!(
        stage,
        TransferStage::Layered(_) | TransferStage::Core(_) | TransferStage::LuminanceCurve(_)
    )
}

/// A transfer's stage that the shader draws past the row of the stages
/// before it.
#[derive(Clone, Copy)]
enum Mapped<'a> {
    Layered(&'a LayeredStage),
    Core(&'a crate::picture::CoreStage),
    LuminanceCurve(&'a LuminanceCurveStage),
}

impl Mapped<'_> {
    fn maps(&self) -> Arc<seiza_stretch::LayeredMaps> {
        match self {
            Mapped::Layered(stage) => stage.maps.clone(),
            Mapped::Core(stage) => stage.maps.clone(),
            // A curve of a luminance reads no maps.
            Mapped::LuminanceCurve(_) => Arc::default(),
        }
    }

    /// What the stage is, in the words of `left_out`.
    fn named(&self) -> &'static str {
        match self {
            Mapped::Layered(_) | Mapped::Core(_) => "layered stretch",
            Mapped::LuminanceCurve(_) => "curve of a luminance",
        }
    }

    /// The brightest value the stage gives: what the row after it covers.
    fn peak(&self) -> f32 {
        match self {
            Mapped::Layered(stage) => stage.peak(),
            // Compression lowers values, so the range it was given remains.
            Mapped::Core(_) => 1.0,
            Mapped::LuminanceCurve(stage) => stage.peak(),
        }
    }

    /// The stage's constants, but for the layer of the maps texture its
    /// maps are in ([`MAP_LAYER`]), which each draw sets.
    fn constants(&self, inputs: &[GpuInput]) -> [f32; LAYERED_CONSTANTS] {
        match self {
            Mapped::Layered(stage) => layered_constants(stage, inputs),
            Mapped::Core(stage) => core_constants(stage),
            Mapped::LuminanceCurve(stage) => luminance_curve_constants(stage, inputs),
        }
    }
}

impl LuminanceCurveStage {
    /// The top of the range the luminance input's texels cover on the
    /// curve's range: a texel of 1 there. `None` when the picture's inputs
    /// do not hold the luminance.
    fn guide_top(&self, inputs: &[GpuInput]) -> Option<f32> {
        inputs
            .get(self.luminance)
            .map(|place| (place.scale * self.scale).max(f32::MIN_POSITIVE))
    }

    /// The stage's curve, with its tail, as a stretch-table row over 0 to
    /// `top`: entry `i` is the curve of `(i / (width - 1))² × top`, so the
    /// shader reads it by the square root of a texel, as a layer's row.
    fn curve_row(&self, top: f32) -> Vec<f32> {
        let last = (STRETCH_TABLE_WIDTH - 1) as f32;
        let curve = self.curve.prepared(STRETCH_TABLE_WIDTH);
        let peak = self.peak();
        (0..STRETCH_TABLE_WIDTH)
            .map(|index| (index as f32 / last).powi(2) * top)
            .map(|value| self.stretch(&curve, value).clamp(0.0, peak))
            .collect()
    }
}

/// A transfer's stage that reads maps, if it has one.
fn layered_stage(read: &InputRead) -> Option<Mapped<'_>> {
    read.transfer.stages.iter().find_map(|stage| match stage {
        TransferStage::Layered(stage) => Some(Mapped::Layered(stage)),
        TransferStage::Core(stage) => Some(Mapped::Core(stage)),
        TransferStage::LuminanceCurve(stage) => Some(Mapped::LuminanceCurve(stage)),
        _ => None,
    })
}

/// Core compression's constants, as `LayeredStep` holds them: the
/// background median and noise, the compression's threshold, amount and
/// knee, its map, and the flag that has the shader compress alone, leaving
/// the stretch to the row after it.
fn core_constants(stage: &crate::picture::CoreStage) -> [f32; LAYERED_CONSTANTS] {
    let core = &stage.core;
    let maps = &stage.maps;
    let mut constants = [0.0_f32; LAYERED_CONSTANTS];
    constants[3] = core.median as f32;
    constants[4] = core.noise as f32;
    constants[7] = if maps.core.is_empty() { 0.0 } else { 1.0 };
    constants[8] = (core.params.threshold + seiza_stretch::CORE_FLOOR).ln() as f32;
    constants[9] = core.params.amount as f32;
    constants[10] = seiza_stretch::CORE_FLOOR as f32;
    constants[11] = seiza_stretch::CORE_KNEE_WIDTH as f32;
    constants[19] = 1.0;
    constants[22] = maps.width as f32;
    constants[23] = maps.height as f32;
    // No guides: the sample is compressed by its own value.
    constants[24] = -1.0;
    constants[26] = -1.0;
    constants[34] = 1.0;
    constants[36] = -1.0;
    constants
}

/// The constants of a curve of a luminance, as `LayeredStep` holds them:
/// the sky's median luminance and its noise, the curve's black, the stage's
/// peak, the guides, and the flag that has the shader read the curve from a row of the
/// stretch table. The caller adds that row and the range it covers.
fn luminance_curve_constants(
    stage: &LuminanceCurveStage,
    inputs: &[GpuInput],
) -> [f32; LAYERED_CONSTANTS] {
    let mut constants = [0.0_f32; LAYERED_CONSTANTS];
    constants[3] = stage.median;
    constants[4] = stage.noise;
    constants[19] = stage.peak();
    // Without the luminance input the sample is mapped by the curve itself.
    constants[24] = inputs
        .get(stage.luminance)
        .map_or(-1.0, |place| place.layer as f32);
    constants[25] = 1.0;
    constants[26] = -1.0;
    constants[30] = stage.black();
    constants[34] = 2.0;
    // The mean of red, green and blue the channel follows in the sky, as a
    // layered stretch's.
    let average = stage
        .average
        .filter(|_| constants[24] >= 0.0)
        .and_then(|input| inputs.get(input));
    constants[36] = average.map_or(-1.0, |place| place.layer as f32);
    constants[37] = average.map_or(0.0, |place| place.scale * stage.scale);
    constants[38] = seiza_stretch::SKY_GUIDE_FROM as f32;
    constants[39] = seiza_stretch::SKY_GUIDE_TO as f32;
    constants
}

/// A layered stage's constants as the shader reads them; see `LayeredStep`
/// in `globals.wgsl`.
fn layered_constants(stage: &LayeredStage, inputs: &[GpuInput]) -> [f32; LAYERED_CONSTANTS] {
    let layered = &stage.layered;
    let curve = layered.curve;
    let maps = &stage.maps;
    let hdr = layered.hdr.unwrap_or_default();
    let mut constants = [0.0_f32; LAYERED_CONSTANTS];
    constants[0] = curve.black;
    constants[1] = curve.median as f32;
    constants[2] = curve.target as f32;
    constants[3] = layered.median as f32;
    constants[4] = layered.noise as f32;
    constants[5] = layered.params.contrast_recovery as f32;
    constants[6] = layered.slope(layered.median) as f32;
    constants[7] = if maps.core.is_empty() { 0.0 } else { 1.0 };
    constants[8] = (hdr.core_threshold + seiza_stretch::CORE_FLOOR).ln() as f32;
    constants[9] = hdr.core_compression as f32;
    constants[10] = seiza_stretch::CORE_FLOOR as f32;
    constants[11] = seiza_stretch::CORE_KNEE_WIDTH as f32;
    if let Some(tail) = stage.tail() {
        constants[12] = 1.0;
        constants[13] = tail.black as f32;
        constants[14] = tail.knee_input as f32;
        constants[15] = tail.knee_light as f32;
        constants[16] = tail.slope as f32;
        constants[17] = tail.power as f32;
        constants[18] = tail.relax as f32;
    }
    constants[19] = stage.peak();
    constants[21] = if maps.large.is_empty() { 0.0 } else { 1.0 };
    constants[22] = maps.width as f32;
    constants[23] = maps.height as f32;
    // The guides: the luminance a channel follows, and its fine blur for
    // star cores, each a layer of the input tiles and the value a texel of
    // 1 stands for.
    let guide = |input: Option<usize>| {
        input
            .and_then(|input| inputs.get(input))
            .map_or([-1.0, 0.0], |place| [place.layer as f32, place.scale])
    };
    let [luminance_layer, luminance_scale] = guide(stage.luminance);
    let [fine_layer, fine_scale] = guide(stage.fine);
    constants[24] = luminance_layer;
    constants[25] = luminance_scale;
    constants[26] = fine_layer;
    constants[27] = fine_scale;
    if layered.compresses_star_cores() && stage.fine.is_some() {
        constants[28] = layered.params.dynamic_range_compression as f32;
    }
    constants[29] = seiza_stretch::STAR_CORE_END_SLOPE as f32;
    constants[30] = curve.black;
    constants[31] = seiza_stretch::DRC_KNEE as f32;
    constants[32] = layered.params.sky_floor.clamp(0.0, 0.5) as f32;
    // The mean of red, green and blue a channel reads in the sky, and the
    // noise sigmas over which it gives way to the luminance.
    let [average_layer, average_scale] = guide(stage.average.filter(|_| stage.luminance.is_some()));
    constants[36] = average_layer;
    constants[37] = average_scale;
    constants[38] = seiza_stretch::SKY_GUIDE_FROM as f32;
    constants[39] = seiza_stretch::SKY_GUIDE_TO as f32;
    constants
}

/// The constants of one layered stretch, as `LayeredStep` in
/// `globals.wgsl` holds them: ten vectors of four.
const LAYERED_CONSTANTS: usize = 40;

/// Where a layered stretch's constants hold the layer of the maps texture
/// its maps are in.
const MAP_LAYER: usize = 20;

/// What one layer of the maps texture holds.
struct MapSlot {
    /// The maps copied into the layer. Held weakly, so maps no picture
    /// reads any more are freed. While this is held their address is not
    /// used again, so maps at the same address are the same maps.
    maps: Weak<LayeredMaps>,
    /// The number of the last placing that wanted the maps.
    used: u64,
}

/// Finds a layer of the maps texture for each of the `wanted` maps, at most
/// [`MAX_LAYERED`] of them, and records it in `slots`. `now` is a number
/// higher than at any placing before. Returns the layer of each, and the
/// places in `wanted` of the maps that are not in their layer yet and have
/// to be copied there. Maps with no pixels are in no layer and get 0.
fn place_maps(
    slots: &mut Vec<MapSlot>,
    wanted: &[&Arc<LayeredMaps>],
    now: u64,
) -> (Vec<usize>, Vec<usize>) {
    let find = |slots: &[MapSlot], maps: &Arc<LayeredMaps>| {
        slots
            .iter()
            .position(|slot| std::ptr::eq(slot.maps.as_ptr(), Arc::as_ptr(maps)))
    };
    // The layers in use are marked first, so none of them is replaced.
    for maps in wanted {
        if let Some(at) = find(slots, maps) {
            slots[at].used = now;
        }
    }
    let mut new = Vec::new();
    let layers = wanted
        .iter()
        .enumerate()
        .map(|(place, maps)| {
            if maps.width == 0 || maps.height == 0 {
                return 0;
            }
            if let Some(at) = find(slots, maps) {
                return at;
            }
            let slot = MapSlot {
                maps: Arc::downgrade(maps),
                used: now,
            };
            new.push(place);
            if let Some(gone) = slots.iter().position(|slot| slot.maps.strong_count() == 0) {
                slots[gone] = slot;
                return gone;
            }
            if slots.len() < MAX_LAYERED {
                slots.push(slot);
                return slots.len() - 1;
            }
            let oldest = (0..slots.len())
                .min_by_key(|at| slots[*at].used)
                .unwrap_or(0);
            slots[oldest] = slot;
            oldest
        })
        .collect();
    (layers, new)
}

/// A texture of `width` by `height` texels with a layer for each layered
/// stretch's maps.
fn layered_maps_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("compose layered maps"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: MAX_LAYERED as u32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: LAYERED_MAP_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// What every pass shares: the globals, the sampler, the stretch table and
/// the layered maps.
fn common_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    globals: &wgpu::Buffer,
    sampler: &wgpu::Sampler,
    stretch_view: &wgpu::TextureView,
    layered_maps: &wgpu::Texture,
) -> wgpu::BindGroup {
    let maps = layered_maps.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("compose globals and sampler"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: globals.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(stretch_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&maps),
            },
        ],
    })
}

/// A curve as a stretch-table row of a picture's values from 0 to 1.
fn curve_row(curve: ResolvedCurve) -> Vec<f32> {
    let last = (STRETCH_TABLE_WIDTH - 1) as f32;
    (0..STRETCH_TABLE_WIDTH)
        .map(|index| curve.map((index as f32 / last).powi(2)).clamp(0.0, 1.0))
        .collect()
}

/// `picture` with its Finish steps as steps on top of the stack, so batches
/// of layers hold them. This is for Finish steps past what one draw holds:
/// on the stack, a heal copies from the picture the steps before it healed,
/// and a local Tone step measures it, where a Finish step reads the picture
/// without heals.
fn stack_finish(picture: &Picture) -> Picture {
    let mut stacked = picture.clone();
    let finish = std::mem::take(&mut stacked.finish);
    stacked.layers.extend(finish.into_iter().map(|step| Layer {
        opacity: step.opacity,
        mask: step.mask,
        range: step.range,
        ..Layer::new(LayerKind::Step(step.kind))
    }));
    stacked
}

/// The layers `range` of `picture` as a picture of their own, with only
/// the masks, computed masks and heals they use, renumbered; with the
/// picture's Finish steps when `finish`. `shell` is `picture` without its
/// layers, masks, computed masks, heals and Finish steps, made once.
fn batch_picture(
    picture: &Picture,
    shell: &Picture,
    range: std::ops::Range<usize>,
    finish: bool,
) -> Picture {
    let layers = &picture.layers[range.clone()];
    let steps: &[crate::picture::FinishStep] = if finish { &picture.finish } else { &[] };
    let heals: Vec<&crate::picture::LayerHeal> = picture
        .heals
        .iter()
        .filter(|heal| range.contains(&heal.layer))
        .collect();
    // The computed masks the layers use, in order of first use.
    let mut computed: Vec<usize> = Vec::new();
    for layer in layers {
        if let Some(mask) = layer.computed.filter(|mask| *mask < picture.computed.len())
            && !computed.contains(&mask)
        {
            computed.push(mask);
        }
    }
    // The painted masks the layers, heals, computed masks and steps use.
    let mut painted: Vec<usize> = Vec::new();
    let mut note = |mask: Option<usize>| {
        if let Some(mask) = mask.filter(|mask| *mask < picture.masks.len())
            && !painted.contains(&mask)
        {
            painted.push(mask);
        }
    };
    for layer in layers {
        note(layer.mask);
        note(layer.clip);
    }
    for heal in &heals {
        note(Some(heal.mask));
    }
    for mask in &computed {
        note(picture.computed[*mask].added);
        note(picture.computed[*mask].removed);
    }
    for step in steps {
        note(step.mask);
    }
    let painted_at =
        |mask: Option<usize>| mask.and_then(|mask| painted.iter().position(|kept| *kept == mask));
    let computed_at =
        |mask: Option<usize>| mask.and_then(|mask| computed.iter().position(|kept| *kept == mask));
    Picture {
        layers: layers
            .iter()
            .map(|layer| Layer {
                mask: painted_at(layer.mask),
                clip: painted_at(layer.clip),
                computed: computed_at(layer.computed),
                ..layer.clone()
            })
            .collect(),
        computed: computed
            .iter()
            .map(|mask| {
                let mask = &picture.computed[*mask];
                crate::picture::ComputedMask {
                    added: painted_at(mask.added),
                    removed: painted_at(mask.removed),
                    ..mask.clone()
                }
            })
            .collect(),
        masks: painted
            .iter()
            .map(|mask| picture.masks[*mask].clone())
            .collect(),
        heals: heals
            .iter()
            .map(|heal| crate::picture::LayerHeal {
                layer: heal.layer - range.start,
                mask: painted_at(Some(heal.mask)).unwrap_or(usize::MAX),
                ..(*heal).clone()
            })
            .collect(),
        finish: steps
            .iter()
            .map(|step| crate::picture::FinishStep {
                mask: painted_at(step.mask),
                ..step.clone()
            })
            .collect(),
        ..shell.clone()
    }
}

/// How a batch names what it leaves out: by the place in the whole picture
/// of its layers, which start at `first` in the stacked picture, where the
/// picture's Finish steps start at `finish_from` when they are stacked.
#[derive(Clone, Copy)]
struct Naming {
    first: usize,
    finish_from: Option<usize>,
}

impl Naming {
    const WHOLE: Self = Self {
        first: 0,
        finish_from: None,
    };

    /// The batch's layer `index`, as a person finds it in the picture.
    fn layer(self, index: usize) -> String {
        let at = self.first + index;
        match self.finish_from {
            Some(from) if at >= from => format!("finishing step {}", at - from),
            _ => format!("layer {at}"),
        }
    }
}

/// How many groups are open after `layers`, kept and flattened, when
/// `start` were open before them: as the shader counts them.
fn open_groups(layers: &[Layer], start: (usize, usize)) -> (usize, usize) {
    let (mut depth, mut flattened) = start;
    for layer in layers {
        match layer.kind {
            LayerKind::GroupBegin if depth == crate::picture::MAX_GROUP_DEPTH => flattened += 1,
            LayerKind::GroupBegin => depth += 1,
            LayerKind::GroupEnd if flattened > 0 => flattened -= 1,
            LayerKind::GroupEnd => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    (depth, flattened)
}

impl GpuScene {
    /// Packs `picture` for the GPU, with each of its inputs at `inputs[i]`.
    ///
    /// A picture with more than one draw holds (layers, masks, stretches,
    /// steps or heals past the GPU's limits) is drawn in batches: its layers
    /// are split into runs that each fit, and each batch starts from what
    /// the one before it drew. Its Finish steps stay Finish steps, in the
    /// last batch, when one draw holds them; past that they are drawn as
    /// steps on top of the stack, and when that changes what a heal or a
    /// local Tone step reads, [`Self::left_out`] says so. What the GPU
    /// cannot draw at all (a computed mask of more than two inputs, say) is
    /// left out and named there too.
    pub fn new(picture: &Picture, inputs: &[GpuInput]) -> Self {
        let peaks = picture.step_peaks();
        let whole = Self::pack(picture, inputs, (0, 0), Naming::WHOLE, &peaks);
        if !whole.overflow {
            return whole;
        }
        let shell = Picture {
            layers: Vec::new(),
            computed: Vec::new(),
            masks: Vec::new(),
            heals: Vec::new(),
            finish: Vec::new(),
            ..picture.clone()
        };
        let ends = picture.layers.len();
        // The Finish steps stay Finish steps when a draw of them alone fits.
        let keep_finish = !picture.finish.is_empty()
            && !Self::pack(
                &batch_picture(picture, &shell, ends..ends, true),
                inputs,
                (0, 0),
                Naming::WHOLE,
                &peaks,
            )
            .overflow;
        let stacked = if keep_finish || picture.finish.is_empty() {
            None
        } else {
            Some(stack_finish(picture))
        };
        let layered = stacked.as_ref().unwrap_or(picture);
        // Each step's peak comes from the whole picture: a batch holds only
        // some of the steps before it.
        let peaks = layered.step_peaks();
        let finish_from = stacked.as_ref().map(|_| ends);
        let count = layered.layers.len();
        let mut batches: Vec<GpuScene> = Vec::new();
        let (mut from, mut open) = (0_usize, (0_usize, 0_usize));
        // The kept Finish steps go with the last run of layers, or in a
        // batch of their own after it when they do not fit beside it.
        let mut finish_pending = keep_finish;
        while from < count || finish_pending {
            let naming = Naming {
                first: from,
                finish_from,
            };
            let packed = |to: usize, finish: bool| {
                Self::pack(
                    &batch_picture(layered, &shell, from..to, finish),
                    inputs,
                    open,
                    naming,
                    &peaks,
                )
            };
            let (low, finish) = if from == count {
                // The Finish steps alone, after the last run.
                (count, true)
            } else {
                let with_finish = |to: usize| keep_finish && to == count;
                let fits = |to: usize| !packed(to, with_finish(to)).overflow;
                // The most layers from `from` that fit, found by halving;
                // one layer goes alone however much it needs.
                let (mut low, mut high) = (from + 1, count);
                if fits(high) {
                    low = high;
                } else {
                    while high - low > 1 {
                        let middle = low + (high - low) / 2;
                        if fits(middle) {
                            low = middle;
                        } else {
                            high = middle;
                        }
                    }
                }
                // An adjustment of the layer or group just before it
                // changes that layer in the draw that blends it, so the two
                // are never split.
                while low < count && low > from + 1 && layered.layers[low].own {
                    low -= 1;
                }
                (low, with_finish(low) && fits(low))
            };
            if finish {
                finish_pending = false;
            }
            let mut batch = packed(low, finish);
            batch.carried = (from > 0).then_some(open);
            open = open_groups(&layered.layers[from..low], open);
            batch.carry_out = open;
            // Screen works up to the whole picture's peak, in every batch.
            batch.peak = whole.peak;
            batches.push(batch);
            from = low;
        }
        let mut left_out: Vec<String> = Vec::new();
        let reads_before = picture.finish.iter().any(|step| match &step.kind {
            FinishKind::Heal { .. } => true,
            FinishKind::Tone(tone) => tone.is_local(),
            FinishKind::Multiscale(step) => step.is_local(),
            FinishKind::Unsharp(step) => step.is_local(),
            FinishKind::Glow(step) => step.is_local(),
            FinishKind::ColorNoise(step) => step.is_local(),
            FinishKind::LocalEqualization(step) => step.is_local(),
            _ => false,
        });
        if stacked.is_some() && reads_before && picture.finish.len() > 1 {
            left_out.push(format!(
                "the finishing steps, past the GPU's {MAX_FINISH_STEPS}, drawn as steps on the \
                 stack, where a heal or a local Tone step reads the steps before it"
            ));
        }
        for batch in &batches {
            for words in &batch.left_out {
                if !left_out.contains(words) {
                    left_out.push(words.clone());
                }
            }
        }
        if batches.is_empty() {
            return whole;
        }
        let mut first = batches.remove(0);
        first.left_out = left_out;
        first.more = batches;
        first
    }

    /// How many draws the picture takes: 1 unless it is drawn in batches.
    pub fn batches(&self) -> usize {
        1 + self.more.len()
    }

    /// One draw's packing of `picture`, whose first layer starts inside
    /// `start` groups, kept and flattened. `peaks` are the step peaks of
    /// the whole picture `picture` is a batch of, whose layer
    /// `naming.first` is this one's first.
    fn pack(
        picture: &Picture,
        inputs: &[GpuInput],
        start: (usize, usize),
        naming: Naming,
        peaks: &crate::picture::StepPeaks,
    ) -> Self {
        let mut scene = Self {
            luma: picture.space.luma_weights(),
            space: picture.space,
            peak: picture.peak(),
            ..Self::default()
        };
        let input = |read: &InputRead| inputs.get(read.input).copied();
        let mask_index = |mask: Option<usize>| {
            mask.filter(|mask| *mask < picture.masks.len().min(MAX_MASKS))
                .map_or(-1.0, |mask| mask as f32)
        };
        // A mask the picture has but the GPU has no room for: what it limits
        // is left out, not drawn everywhere, since the CPU still applies it.
        let painted_past = |mask: Option<usize>| {
            mask.is_some_and(|mask| mask >= MAX_MASKS && mask < picture.masks.len())
        };
        let computed_past = |mask: Option<usize>| {
            mask.is_some_and(|mask| mask >= MAX_COMPUTED_MASKS && mask < picture.computed.len())
        };
        // Each read through its transfer is a row of the stretch table. A
        // row depends only on the transfer and the input's scale, so reads
        // that share both share a row, as a layer and a mask that reads
        // its input do.
        // Each key keeps the row it made: rows a layered stretch adds after
        // itself have no key, so a key's place in this list is not its row.
        let mut row_keys: Vec<(u32, bool, Transfer, usize)> = Vec::new();
        let mut row_of =
            |scene: &mut Self, read: &InputRead, before_layered: bool| -> Option<usize> {
                let place = input(read)?;
                let scale = place.scale.to_bits();
                if let Some((.., row)) = row_keys.iter().find(|(known, before, transfer, _)| {
                    *known == scale && *before == before_layered && *transfer == read.transfer
                }) {
                    return Some(*row);
                }
                if scene.rows.len() == LAYER_ROWS {
                    return None;
                }
                if let (false, Some(stage)) = (before_layered, layered_stage(read)) {
                    scene.left_out.push(format!(
                        "a {} a mask or luminance layer reads, drawn with its curve alone",
                        stage.named()
                    ));
                }
                scene
                    .rows
                    .push(transfer_row(read, place.scale, before_layered));
                let row = scene.rows.len() - 1;
                row_keys.push((scale, before_layered, read.transfer.clone(), row));
                Some(row)
            };
        // The layered stretch of an input a computed mask or a pixel math
        // step reads, drawn by the shader past the input's row as a layer's
        // is: its place among the layered stretches, made the first time
        // the read is met. `None` for a read with no such stretch, or with
        // no room left, which is then drawn with its curve alone.
        let mut layered_reads: Vec<(InputRead, usize)> = Vec::new();
        let mut layered_of = |scene: &mut Self, read: &InputRead| -> Option<usize> {
            let stage = layered_stage(read)?;
            if let Some((_, place)) = layered_reads.iter().find(|(known, _)| known == read) {
                return Some(*place);
            }
            if scene.layered.len() >= MAX_LAYERED {
                return None;
            }
            let place = scene.layered.len();
            let mut constants = stage.constants(inputs);
            // A curve of a luminance is read from a row of its own, over
            // the range the luminance input covers; without that input,
            // over what the stages before give the sample.
            if let Mapped::LuminanceCurve(stage) = stage {
                if scene.rows.len() >= LAYER_ROWS {
                    return None;
                }
                let top = stage.guide_top(inputs).or_else(|| {
                    let before = transfer_row(read, input(read)?.scale, true);
                    Some(before.into_iter().fold(f32::MIN_POSITIVE, f32::max))
                })?;
                scene.rows.push(stage.curve_row(top));
                constants[25] = top;
                constants[35] = (scene.rows.len() - 1) as f32;
            }
            // What follows the layered stretch, from a row of its own.
            constants[33] = -1.0;
            if let Some(after) = after_layered_row(read, stage.peak())
                && scene.rows.len() < LAYER_ROWS
            {
                scene.rows.push(after);
                constants[33] = (scene.rows.len() - 1) as f32;
            }
            scene.layered.push((constants, stage.maps()));
            layered_reads.push((read.clone(), place));
            Some(place)
        };
        // A read's row, with its layered stretch's place in the 256s.
        let row_code = |row: usize, layered: Option<usize>| {
            (row + 256 * layered.map_or(0, |place| place + 1)) as f32
        };
        let band = |read: &InputRead| -> [f32; 3] {
            let layer = input(read).map_or(-1.0, |input| input.layer as f32);
            let (blended, amount) = read
                .blended
                .and_then(|(other, amount)| Some((inputs.get(other)?.layer as f32, amount)))
                .map_or((-1.0, 0.0), |(layer, amount)| {
                    (layer, amount.clamp(0.0, 1.0))
                });
            [layer, blended, amount]
        };
        for (index, layer) in picture.layers.iter().enumerate() {
            // The layer as a person finds it in the whole picture.
            let named = naming.layer(index);
            if scene.layers.len() == MAX_LAYERS {
                scene
                    .left_out
                    .push(format!("{named}, past the GPU's {MAX_LAYERS}"));
                scene.overflow = true;
                continue;
            }
            let computed = layer
                .computed
                .filter(|mask| *mask < picture.computed.len().min(MAX_COMPUTED_MASKS))
                .map_or(-1.0, |mask| mask as f32);
            let mut slot = [0.0_f32; LAYER_FLOATS];
            slot[3] = layer.opacity.clamp(0.0, 1.0);
            slot[5] = -1.0;
            slot[6] = mask_index(layer.clip);
            slot[9] = blend_index(layer.blend);
            slot[10] = -1.0;
            slot[14] = mask_index(layer.mask);
            slot[15] = if layer.own { 1.0 } else { 0.0 };
            if painted_past(layer.mask) || painted_past(layer.clip) || computed_past(layer.computed)
            {
                scene.left_out.push(format!(
                    "{named}, whose mask is past the GPU's {MAX_MASKS} painted or \
                     {MAX_COMPUTED_MASKS} computed masks"
                ));
                scene.overflow = true;
                slot[3] = 0.0;
            }
            slot[16] = computed;
            slot[17] = -1.0;
            // The bands the layer needs a sample of to be drawn.
            slot[24..32].fill(-1.0);
            let needs: Vec<f32> = picture
                .layer_needs(index)
                .iter()
                .filter_map(|input| Some(inputs.get(*input)?.layer as f32))
                .collect();
            if needs.len() > MAX_LAYER_NEEDS {
                scene.left_out.push(format!(
                    "{named}'s cover past {MAX_LAYER_NEEDS} inputs, drawn where the first                      {MAX_LAYER_NEEDS} have samples"
                ));
            }
            for (place, band) in slot[24..32].iter_mut().zip(&needs) {
                *place = *band;
            }
            // The range mask: low, high and feather; a feather of -1 is none.
            slot[20..24].copy_from_slice(&range_slots(layer.range));
            match &layer.kind {
                LayerKind::Input { read, color, curve } => {
                    // One stage that reads maps is drawn; another after it
                    // would be tabulated without them.
                    if read
                        .transfer
                        .stages
                        .iter()
                        .filter(|stage| reads_maps(stage))
                        .count()
                        > 1
                    {
                        scene.left_out.push(format!(
                            "{named}'s second stage that reads maps, drawn without them"
                        ));
                    }
                    // A layered stretch is drawn by the shader, past its
                    // row, while there is room for its constants and maps.
                    // One place among the layered stretches serves every
                    // layer, mask and step that reads the input the same way.
                    let layered = layered_of(&mut scene, read);
                    if let (Some(stage), None) = (layered_stage(read), layered) {
                        scene.left_out.push(format!(
                            "{named}'s {} past the GPU's {MAX_LAYERED}, drawn with its curve alone",
                            stage.named()
                        ));
                        scene.overflow = true;
                    }
                    let Some(row) = row_of(&mut scene, read, layered.is_some()) else {
                        // Kept in its place, hidden, so heals and masks keep
                        // their layers.
                        scene
                            .left_out
                            .push(format!("{named}, with no stretch row left"));
                        scene.overflow = true;
                        slot[3] = 0.0;
                        scene.layers.push(slot);
                        continue;
                    };
                    if let Some(place) = layered {
                        slot[17] = place as f32;
                    }
                    let [layer_band, blended, amount] = band(read);
                    slot[..3].copy_from_slice(color);
                    slot[4] = row as f32;
                    slot[7] = curve.clamp(-1.0, 1.0);
                    slot[8] = layer_band;
                    slot[10] = blended;
                    slot[11] = amount;
                }
                LayerKind::Solid { color } => {
                    slot[..3].copy_from_slice(color);
                    slot[12] = 12.0;
                }
                LayerKind::GroupBegin => slot[12] = 10.0,
                LayerKind::GroupEnd => slot[12] = 11.0,
                LayerKind::Adjustment(adjustment) => {
                    let (kind, amount) = match adjustment {
                        Adjustment::Exposure(stops) => (1.0, *stops),
                        Adjustment::Curves(amount) => (2.0, *amount),
                        Adjustment::Saturation(amount) => (3.0, *amount),
                        Adjustment::GreenReduction(amount) => (4.0, amount.clamp(0.0, 1.0)),
                        Adjustment::BlackPoint(black) => {
                            (5.0, black.clamp(0.0, crate::render::MOST_BLACK_POINT))
                        }
                    };
                    slot[12] = kind;
                    slot[13] = amount;
                }
                // Its entry in the Finish steps is set once they are packed.
                LayerKind::Step(_) => slot[12] = 15.0,
                LayerKind::Luminance { read, target } => {
                    slot[12] = match target {
                        LuminanceTarget::Replace => 13.0,
                        LuminanceTarget::Super => 14.0,
                    };
                    slot[8] = -1.0;
                    if let Some(read) = read {
                        let Some(row) = row_of(&mut scene, read, false) else {
                            scene
                                .left_out
                                .push(format!("{named}, with no stretch row left"));
                            scene.overflow = true;
                            slot[3] = 0.0;
                            scene.layers.push(slot);
                            continue;
                        };
                        let [layer_band, blended, amount] = band(read);
                        slot[4] = row as f32;
                        slot[8] = layer_band;
                        slot[10] = blended;
                        slot[11] = amount;
                    }
                }
            }
            scene.layers.push(slot);
        }
        for (index, mask) in picture.computed.iter().take(MAX_COMPUTED_MASKS).enumerate() {
            if painted_past(mask.added) || painted_past(mask.removed) {
                scene.left_out.push(format!(
                    "computed mask {index}'s touch-ups, past the GPU's {MAX_MASKS} masks"
                ));
                scene.overflow = true;
            }
            if mask.reads.len() > MAX_COMPUTED_READS {
                scene.left_out.push(format!(
                    "computed mask {index}'s inputs past {MAX_COMPUTED_READS}"
                ));
            }
            let mut slot = [0.0_f32; COMPUTED_FLOATS];
            for (place, read) in (0..MAX_COMPUTED_READS).map(|read| 4 * read).zip(
                mask.reads
                    .iter()
                    .take(MAX_COMPUTED_READS)
                    .map(Some)
                    .chain([None; MAX_COMPUTED_READS]),
            ) {
                let values = match read {
                    Some(read) => {
                        let layered = layered_of(&mut scene, read);
                        match row_of(&mut scene, read, layered.is_some()) {
                            Some(row) => {
                                let [layer_band, blended, amount] = band(read);
                                [layer_band, blended, amount, row_code(row, layered)]
                            }
                            None => {
                                scene.left_out.push(format!(
                                    "an input of computed mask {index}, with no stretch row left"
                                ));
                                scene.overflow = true;
                                [-1.0, -1.0, 0.0, 0.0]
                            }
                        }
                    }
                    None => [-1.0, -1.0, 0.0, 0.0],
                };
                slot[place..place + 4].copy_from_slice(&values);
            }
            let shape = 4 * MAX_COMPUTED_READS;
            slot[shape] = if mask.power_of_inverse { 1.0 } else { 0.0 };
            slot[shape + 1] = if mask.inverted { 1.0 } else { 0.0 };
            slot[shape + 2] = mask.reach.clamp(0.05, 20.0);
            slot[shape + 4] = mask_index(mask.added);
            slot[shape + 5] = mask_index(mask.removed);
            // The mask's pixel math: where its program starts, how many
            // steps it has, and how many named values it keeps.
            if let Some(expression) = &mask.expression {
                let steps = expression.ops();
                if scene.programs.len() + steps.len() > MAX_PROGRAM_STEPS {
                    scene.left_out.push(format!(
                        "computed mask {index}'s pixel math, past the GPU's {MAX_PROGRAM_STEPS} steps"
                    ));
                    scene.overflow = true;
                } else {
                    slot[shape + 8] = scene.programs.len() as f32;
                    slot[shape + 9] = steps.len() as f32;
                    slot[shape + 10] = expression.named() as f32;
                    scene
                        .programs
                        .extend(steps.iter().map(|step| step.packed()));
                }
            }
            scene.computed.push(PackedMask {
                floats: slot,
                smoothing: mask.smoothing.max(0.0),
                grow: if mask.grow.is_finite() {
                    mask.grow
                        .clamp(-crate::grow::MOST_GROW, crate::grow::MOST_GROW)
                } else {
                    0.0
                },
            });
        }
        let mut healed_layers: Vec<usize> = Vec::new();
        for heal in &picture.heals {
            let known = healed_layers.iter().position(|layer| *layer == heal.layer);
            let Some(LayerKind::Input { read, .. }) =
                picture.layers.get(heal.layer).map(|layer| &layer.kind)
            else {
                // The CPU heals a luminance layer too; the GPU heals only a
                // layer that shows an input.
                scene.left_out.push(format!(
                    "a heal of {}, which is not an input's",
                    naming.layer(heal.layer)
                ));
                continue;
            };
            if heal.layer >= scene.layers.len()
                || scene.heals.len() == MAX_HEALS
                || heal.mask >= picture.masks.len().min(MAX_MASKS)
                || (known.is_none() && healed_layers.len() == MAX_HEALED_LAYERS)
            {
                scene
                    .left_out
                    .push(format!("a heal of {}", naming.layer(heal.layer)));
                scene.overflow = true;
                continue;
            }
            let place = known.unwrap_or_else(|| {
                healed_layers.push(heal.layer);
                let [layer_band, blended, amount] = band(read);
                scene.healed.push([layer_band, blended, amount, 0.0]);
                healed_layers.len() - 1
            });
            scene.layers[heal.layer][5] = place as f32;
            // A heal before the transfer adds to the input's sample, which
            // the GPU holds divided by the input's scale, so what it adds
            // is divided by the scale too. After the transfer the value is
            // the picture's own.
            let unit = if heal.before_transfer {
                input(read).map_or(1.0, |input| input.scale.max(f32::MIN_POSITIVE))
            } else {
                1.0
            };
            let mut packed = [0.0_f32; HEAL_FLOATS];
            packed[..4].copy_from_slice(&[
                heal.layer as f32,
                if heal.before_transfer { 0.0 } else { 1.0 },
                heal.mask as f32,
                heal.shift / unit,
            ]);
            packed[8..].copy_from_slice(&scene.pack_match(heal.matched.as_deref(), 1, unit));
            scene.heals.push((packed, heal.offset));
        }
        for (index, step) in picture.finish_steps(peaks).iter().enumerate() {
            if scene.finish.len() == MAX_FINISH_STEPS {
                scene.left_out.push(format!(
                    "finishing step {index}, past the GPU's {MAX_FINISH_STEPS}"
                ));
                scene.overflow = true;
                continue;
            }
            let past = painted_past(step.mask);
            if past {
                scene.left_out.push(format!(
                    "finishing step {index}, whose mask is past the GPU's {MAX_MASKS}"
                ));
                scene.overflow = true;
            }
            let packed = scene.pack_step(
                &step.kind,
                mask_index(step.mask),
                if past { 0.0 } else { step.opacity },
                step.range,
                true,
                index,
            );
            scene.finish.push(packed);
        }
        scene.finish_count = scene.finish.len();
        // The steps in the stack follow the Finish steps in their table: a
        // layer points at its step there. A step that reads neighbors ends a
        // stage of the layers: the layers beneath it are drawn first, and
        // the step reads what they made, in a group what its members made.
        // The layers pass works out such a step's whole cover.
        let (mut depth, mut flattened) = start;
        for at in 0..scene.layers.len() {
            let Some(layer) = picture.layers.get(at) else {
                continue;
            };
            let kind = match &layer.kind {
                LayerKind::GroupBegin if depth == crate::picture::MAX_GROUP_DEPTH => {
                    flattened += 1;
                    continue;
                }
                LayerKind::GroupBegin => {
                    depth += 1;
                    continue;
                }
                LayerKind::GroupEnd if flattened > 0 => {
                    flattened -= 1;
                    continue;
                }
                LayerKind::GroupEnd => {
                    depth = depth.saturating_sub(1);
                    continue;
                }
                LayerKind::Step(kind) => {
                    picture.rendered_kind(kind, peaks.layers[naming.first + at])
                }
                _ => continue,
            };
            if scene.finish.len() == MAX_FINISH_STEPS {
                scene.left_out.push(format!(
                    "{}, a step past the GPU's {MAX_FINISH_STEPS}",
                    naming.layer(at)
                ));
                scene.overflow = true;
                scene.layers[at][3] = 0.0;
                continue;
            }
            let heal = matches!(kind, FinishKind::Heal { .. });
            let local = match &kind {
                FinishKind::Tone(tone) => tone.is_local(),
                FinishKind::Multiscale(step) => step.is_local(),
                FinishKind::Unsharp(step) => step.is_local(),
                FinishKind::Glow(step) => step.is_local(),
                FinishKind::ColorNoise(step) => step.is_local(),
                FinishKind::LocalEqualization(step) => step.is_local(),
                _ => false,
            };
            if heal || local {
                let packed = scene.pack_step(&kind, -2.0, 1.0, layer.range, true, at);
                scene.stages.push(StackStage {
                    layer: at,
                    step: scene.finish.len(),
                    depth,
                    flattened,
                });
                scene.finish.push(packed);
                continue;
            }
            // A pixel math step's inputs take a computed mask's place: the
            // shader reads them there, beside the picture beneath.
            scene.math_reads = -1.0;
            if let FinishKind::PixelMath(step) = &kind
                && !step.reads.is_empty()
            {
                if step.reads.len() > MAX_COMPUTED_READS
                    || scene.computed.len() >= MAX_COMPUTED_MASKS
                {
                    scene.left_out.push(format!(
                        "{}, pixel math with more inputs than the GPU reads",
                        naming.layer(at)
                    ));
                    scene.overflow = true;
                    scene.layers[at][3] = 0.0;
                    continue;
                }
                let mut slot = [0.0_f32; COMPUTED_FLOATS];
                for place in 0..MAX_COMPUTED_READS {
                    let values = match step.reads.get(place) {
                        Some(read) => {
                            let layered = layered_of(&mut scene, read);
                            match row_of(&mut scene, read, layered.is_some()) {
                                Some(row) => {
                                    let [layer_band, blended, amount] = band(read);
                                    [layer_band, blended, amount, row_code(row, layered)]
                                }
                                None => {
                                    scene.left_out.push(format!(
                                        "an input of {}, with no stretch row left",
                                        naming.layer(at)
                                    ));
                                    scene.overflow = true;
                                    [-1.0, -1.0, 0.0, 0.0]
                                }
                            }
                        }
                        None => [-1.0, -1.0, 0.0, 0.0],
                    };
                    slot[4 * place..4 * place + 4].copy_from_slice(&values);
                }
                // No strokes, and nothing to smooth.
                slot[4 * MAX_COMPUTED_READS + 4] = -1.0;
                slot[4 * MAX_COMPUTED_READS + 5] = -1.0;
                scene.math_reads = scene.computed.len() as f32;
                scene.computed.push(PackedMask {
                    floats: slot,
                    smoothing: 0.0,
                    grow: 0.0,
                });
            }
            let packed = scene.pack_step(&kind, -1.0, 1.0, layer.range, false, at);
            scene.layers[at][13] = scene.finish.len() as f32;
            scene.finish.push(packed);
        }
        scene.masks = picture
            .masks
            .iter()
            .take(MAX_MASKS)
            .map(|parts| parts.iter().map(GpuSegment::from).collect())
            .collect();
        scene
    }
    /// What a heal adds along its stroke, as the shaders read it: where the
    /// surface's axis starts and its direction, then its length, how far
    /// each side is from it, and the first of its rows of the stretch
    /// table, -1 for a heal with none. The rows are the left side's
    /// `channels` channels, then the right side's, each value divided by
    /// `unit`: 1 for a heal of the picture's own values.
    fn pack_match(
        &mut self,
        matched: Option<&crate::heal::HealMatch>,
        channels: usize,
        unit: f32,
    ) -> [f32; 8] {
        let Some(matched) = matched else {
            return [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, -1.0, 0.0];
        };
        let first = HEAL_ROWS_FROM + self.heal_rows.len();
        for side in 0..2 {
            for channel in 0..channels {
                let mut row = matched.table_row(side, channel, STRETCH_TABLE_WIDTH);
                if unit != 1.0 {
                    row.iter_mut().for_each(|value| *value /= unit);
                }
                self.heal_rows.push(row);
            }
        }
        [
            matched.origin[0],
            matched.origin[1],
            matched.axis[0],
            matched.axis[1],
            matched.length,
            matched.half_width,
            first as f32,
            0.0,
        ]
    }

    /// One step packed as the shaders read it, with a heal's offset.
    /// `local` says whether its neighborhoods can be measured: a Finish
    /// step's can, while there is room.
    #[allow(clippy::too_many_arguments)]
    fn pack_step(
        &mut self,
        kind: &FinishKind,
        mask: f32,
        opacity: f32,
        range: Option<crate::picture::RangeMask>,
        local: bool,
        index: usize,
    ) -> ([f32; FINISH_FLOATS], Option<[i64; 2]>) {
        let mut slot = [0.0_f32; FINISH_FLOATS];
        // No heal's match, unless the step is one with one.
        slot[26] = -1.0;
        let color = FINISH_COLOR..FINISH_COLOR + 24;
        slot[2] = mask;
        slot[3] = opacity.clamp(0.0, 1.0);
        // The range mask after the step's own range.x: low, high, feather.
        slot[17..20].copy_from_slice(&range_slots(range)[..3]);
        let first_row = (LAYER_ROWS + 3 * self.finish_rows.len()) as f32;
        let mut offset = None;
        match kind {
            FinishKind::Curves(amount) => {
                slot[0] = 1.0;
                slot[1] = *amount;
            }
            FinishKind::Saturation(amount) => {
                slot[0] = 2.0;
                slot[1] = *amount;
            }
            FinishKind::Heal {
                offset: by,
                shift,
                matched,
            } => {
                slot[0] = 3.0;
                slot[8..11].copy_from_slice(shift);
                slot[20..28].copy_from_slice(&self.pack_match(matched.as_deref(), 3, 1.0));
                offset = Some(*by);
            }
            // A curve that changes nothing is drawn as no step at all: the
            // CPU leaves such a pixel as it is, where the shader's curve
            // would hold a channel below 0 at 0.
            FinishKind::ToneCurve(curve) if curve.is_identity() => {
                slot[0] = 8.0;
                slot[1] = 1.0;
            }
            FinishKind::ToneCurve(curve) => {
                let curve = curve.resolved();
                slot[0] = 8.0;
                slot[6] = first_row;
                slot[7] = match curve.channels {
                    crate::curve::CurveChannels::Luminance => 1.0,
                    crate::curve::CurveChannels::Rgb => 0.0,
                };
                slot[8] = curve.white;
                slot[9] = curve.slope;
                // One row; a stretch's other two stay empty.
                self.finish_rows
                    .push([curve.row(STRETCH_TABLE_WIDTH), Vec::new(), Vec::new()]);
            }
            FinishKind::ColorMixer(mixer) => {
                slot[0] = 6.0;
                slot[color].copy_from_slice(&mixer.resolved().packed());
            }
            FinishKind::ColorGrading(grading) => {
                slot[0] = 7.0;
                slot[color].copy_from_slice(&grading.resolved().packed());
            }
            FinishKind::Stretch(plan) => {
                let curves = plan.curves();
                let rows: [Vec<f32>; 3] = match plan.color_strategy() {
                    ColorStrategy::Unlinked => std::array::from_fn(|channel| {
                        curve_row(curves[channel.min(curves.len() - 1)])
                    }),
                    _ => std::array::from_fn(|_| curve_row(curves[0])),
                };
                slot[0] = 4.0;
                slot[6] = first_row;
                slot[7] = if plan.color_strategy() == ColorStrategy::LuminancePreserving {
                    1.0
                } else {
                    0.0
                };
                self.finish_rows.push(rows);
            }
            FinishKind::Multiscale(step) => {
                slot[0] = 9.0;
                let packed = step.resolved().packed();
                slot[1] = packed[0];
                slot[4..8].copy_from_slice(&packed[1..5]);
                slot[8] = packed[5];
                // A layer of the local textures, as a Tone step that reads
                // neighborhoods takes; without one, the step is the curve
                // of each pixel alone.
                if step.is_local() {
                    if self.local.len() < MAX_LOCAL_TONES {
                        self.local.push(self.finish.len());
                        self.local_windows.push(LocalWindows::Boxes(step.windows()));
                        slot[14] = self.local.len() as f32;
                    } else {
                        self.left_out.push(format!(
                            "the surroundings of finishing step {index}, past the GPU's {MAX_LOCAL_TONES}"
                        ));
                        self.overflow = true;
                    }
                }
            }
            // A white balance that changes nothing is drawn as no step at
            // all, as the CPU leaves such a pixel as it is: decoding and
            // encoding a value again would move its last bits.
            FinishKind::WhiteBalance(balance) => {
                slot[0] = 10.0;
                slot[1] = f32::from(balance.is_identity());
                slot[8..11].copy_from_slice(&balance.gains(self.space));
            }
            FinishKind::PixelMath(step) => {
                slot[0] = 13.0;
                // The computed slot that holds the step's reads, or -1. A
                // Finish step has no tiles to read, so one with reads is
                // left out there.
                slot[4] = -1.0;
                if !step.reads.is_empty() && local {
                    self.left_out.push(format!(
                        "finishing step {index}, pixel math that reads inputs"
                    ));
                    self.overflow = true;
                    slot[3] = 0.0;
                } else {
                    slot[4] = self.math_reads;
                }
                self.math_reads = -1.0;
                // Each channel's program: where it starts, how many steps
                // it has and how many named values it keeps. A program's
                // inputs are the reads in the first `MAX_COMPUTED_READS`
                // places, then the red, green and blue beneath and their
                // luminance.
                let steps: usize = step
                    .channels
                    .iter()
                    .map(|channel| channel.ops().len())
                    .sum();
                if self.programs.len() + steps > MAX_PROGRAM_STEPS {
                    self.left_out.push(format!(
                        "step {index}'s pixel math, past the GPU's {MAX_PROGRAM_STEPS} steps"
                    ));
                    self.overflow = true;
                    slot[3] = 0.0;
                } else {
                    // What the result is taken down by and multiplied by.
                    let [offset, gain] = if step.fit.is_some() {
                        step.rescale()
                    } else {
                        [0.0, 1.0]
                    };
                    slot[FINISH_COLOR + 12] = offset;
                    slot[FINISH_COLOR + 13] = gain;
                    for (channel, (expression, sources)) in
                        step.channels.iter().zip(&step.sources).enumerate()
                    {
                        let at = FINISH_COLOR + 4 * channel;
                        slot[at] = self.programs.len() as f32;
                        slot[at + 1] = expression.ops().len() as f32;
                        slot[at + 2] = expression.named() as f32;
                        self.programs
                            .extend(expression.ops().iter().map(|op| match op {
                                crate::pixel_math::Op::Input(input) => {
                                    let place = match sources.get(*input) {
                                        Some(crate::pixel_math::PixelSource::Read(read)) => *read,
                                        Some(crate::pixel_math::PixelSource::Beneath(channel)) => {
                                            MAX_COMPUTED_READS + channel
                                        }
                                        Some(crate::pixel_math::PixelSource::Luminance) => {
                                            MAX_COMPUTED_READS + 3
                                        }
                                        // A place the shader has no input at,
                                        // which reads as 0.
                                        None => MAX_COMPUTED_READS + 4,
                                    };
                                    [1.0, place as f32]
                                }
                                other => other.packed(),
                            }));
                    }
                }
            }
            FinishKind::RollOff(step) => {
                slot[0] = 12.0;
                let [start, peak] = step.packed();
                slot[1] = start;
                slot[8] = peak;
            }
            FinishKind::Unsharp(step) => {
                slot[0] = 11.0;
                let [amount, threshold, edge] = step.resolved().packed();
                slot[1] = amount;
                slot[4] = threshold;
                slot[5] = edge;
                // A layer of the local textures, as a Tone step that reads
                // neighborhoods takes; without one, the step leaves each
                // pixel as it is.
                if step.is_local() {
                    if self.local.len() < MAX_LOCAL_TONES {
                        self.local.push(self.finish.len());
                        self.local_windows.push(LocalWindows::Unsharp {
                            sigma: step.held().radius,
                            window: step.window(),
                        });
                        slot[14] = self.local.len() as f32;
                    } else {
                        self.left_out.push(format!(
                            "the surroundings of finishing step {index}, past the GPU's {MAX_LOCAL_TONES}"
                        ));
                        self.overflow = true;
                    }
                }
            }
            FinishKind::Glow(step) => {
                slot[0] = 14.0;
                let [amount, black_point] = step.resolved().packed();
                slot[1] = amount;
                slot[4] = black_point;
                // A layer of the local textures, as an unsharp mask
                // takes; without one, the step leaves each pixel as it is.
                if step.is_local() {
                    if self.local.len() < MAX_LOCAL_TONES {
                        self.local.push(self.finish.len());
                        self.local_windows.push(LocalWindows::Gaussian {
                            sigma: step.held().radius,
                        });
                        slot[14] = self.local.len() as f32;
                    } else {
                        self.left_out.push(format!(
                            "the surroundings of finishing step {index}, past the GPU's {MAX_LOCAL_TONES}"
                        ));
                        self.overflow = true;
                    }
                }
            }
            FinishKind::ColorNoise(step) => {
                slot[0] = 15.0;
                let [amount, protect_above] = step.resolved().packed();
                slot[1] = amount;
                slot[4] = protect_above;
                // A layer of the local textures, as a glow takes; without
                // one, the step leaves each pixel as it is.
                if step.is_local() {
                    if self.local.len() < MAX_LOCAL_TONES {
                        self.local.push(self.finish.len());
                        self.local_windows.push(LocalWindows::Gaussian {
                            sigma: step.held().radius,
                        });
                        slot[14] = self.local.len() as f32;
                    } else {
                        self.left_out.push(format!(
                            "the surroundings of finishing step {index}, past the GPU's {MAX_LOCAL_TONES}"
                        ));
                        self.overflow = true;
                    }
                }
            }
            FinishKind::LocalEqualization(step) => {
                slot[0] = 16.0;
                let [amount, limit] = step.resolved().packed();
                slot[1] = amount;
                slot[4] = limit;
                // Two layers of the local textures, one after the other:
                // four bins of the window's histogram in each. Without
                // them, the step leaves each pixel as it is.
                if step.is_local() {
                    if self.local.len() + 2 <= MAX_LOCAL_TONES {
                        slot[14] = (self.local.len() + 1) as f32;
                        for second in [false, true] {
                            self.local.push(self.finish.len());
                            self.local_windows.push(LocalWindows::Histogram {
                                radius: step.window(),
                                second,
                            });
                        }
                    } else {
                        self.left_out.push(format!(
                            "the surroundings of finishing step {index}, past the GPU's {MAX_LOCAL_TONES}"
                        ));
                        self.overflow = true;
                    }
                }
            }
            FinishKind::Tone(tone) => {
                let held = tone.held();
                slot[0] = 5.0;
                slot[1] = held.exposure;
                slot[4..8].copy_from_slice(&[
                    held.contrast,
                    held.highlights,
                    held.shadows,
                    held.whites,
                ]);
                slot[8..12].copy_from_slice(&[
                    held.blacks,
                    held.texture,
                    held.clarity,
                    held.dehaze,
                ]);
                slot[12] = held.vibrance;
                slot[13] = held.saturation;
                slot[15] = tone.detail_edge();
                slot[21] = tone.texture_off_stars();
                slot[16] = tone.peak();
                // Up to MAX_LOCAL_TONES steps a draw reads
                // neighborhoods for, each with its own layer, counted
                // from 1; another is drawn with each pixel alone.
                if tone.is_local() && !local {
                    // In the stack each pixel is drawn alone, where a
                    // veil is the pixel's own darkest channel.
                    slot[11] = 0.0;
                } else if tone.is_local() {
                    let windows = tone.windows();
                    // Clarity's window takes the local one's place while
                    // nothing else reads that, and otherwise a second layer.
                    let wide = if tone.reads_local() {
                        windows.local
                    } else {
                        windows.clarity
                    };
                    let layers = if wide == windows.clarity { 1 } else { 2 };
                    if self.local.len() + layers <= MAX_LOCAL_TONES {
                        self.local.push(self.finish.len());
                        self.local_windows
                            .push(LocalWindows::Boxes([wide, windows.detail]));
                        slot[14] = self.local.len() as f32;
                        if layers == 2 {
                            self.local.push(self.finish.len());
                            self.local_windows
                                .push(LocalWindows::Boxes([windows.clarity, windows.detail]));
                        }
                        slot[20] = self.local.len() as f32;
                    } else {
                        // Drawn with each pixel alone, where a veil is the
                        // pixel's own darkest channel: Dehaze is left out.
                        slot[11] = 0.0;
                        self.left_out.push(format!(
                            "the neighborhoods of finishing step {index}, past the GPU's {MAX_LOCAL_TONES}"
                        ));
                        self.overflow = true;
                    }
                }
            }
        }
        (slot, offset)
    }
}

fn blend_index(blend: Blend) -> f32 {
    match blend {
        Blend::Normal => 0.0,
        Blend::Screen => 1.0,
        Blend::Add => 2.0,
        Blend::Multiply => 3.0,
        Blend::Lighten => 4.0,
        Blend::Darken => 5.0,
        Blend::Luminance => 6.0,
        Blend::SoftLight => 7.0,
        Blend::Overlay => 8.0,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view: [f32; 4],
    screen: [f32; 4],
    counts: [f32; 4],
    layers: [[f32; LAYER_FLOATS]; MAX_LAYERS],
    finish: [[f32; FINISH_FLOATS]; MAX_FINISH_STEPS],
    healed: [[f32; 4]; MAX_HEALED_LAYERS],
    heals: [[f32; HEAL_FLOATS]; MAX_HEALS],
    computed: [[f32; COMPUTED_FLOATS]; MAX_COMPUTED_MASKS],
    local: [f32; 4],
    reduced: [f32; 4],
    area: [f32; 4],
    luma: [f32; 4],
    layered: [[f32; LAYERED_CONSTANTS]; MAX_LAYERED],
    stage: [f32; 4],
    outputs: [f32; 4],
    to_lms: [[f32; 4]; 3],
    from_lms: [[f32; 4]; 3],
    viewport: [f32; 4],
    local_scales: [[f32; 4]; MAX_LOCAL_TONES],
    programs: [[f32; 4]; MAX_PROGRAM_STEPS],
}

/// Where the picture sits in the area drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuView {
    /// The picture's pixel at the center of the area.
    pub center: [f64; 2],
    /// Drawn pixels per picture pixel.
    pub zoom: f64,
}

/// One input tile to draw: the bind group of its input textures, made with
/// [`GpuCompositor::tile_layout`], the rectangle it covers in picture pixels,
/// and the part of its textures that rectangle takes, from 0 to 1.
pub struct TileDraw<'a> {
    pub inputs: &'a wgpu::BindGroup,
    pub rect: [f32; 4],
    pub uv_rect: [f32; 4],
}

/// The part of the targets one draw fills: where the picture is laid out
/// (x, y, width and height in pixels; the view's center is at its middle),
/// and the part it draws to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrawArea {
    pub viewport: [u32; 4],
    pub scissor: [u32; 4],
}

/// What a pipeline draws an instance of.
#[derive(Clone, Copy)]
enum Instanced {
    /// Nothing: one triangle over the whole area.
    No,
    /// Input tiles.
    Tiles,
    /// The parts of painted masks.
    Parts,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileInstance {
    rect: [f32; 4],
    uv_rect: [f32; 4],
}

/// A growable buffer of stroke segments.
struct StrokeBuffer {
    buffer: wgpu::Buffer,
    capacity: usize,
}

impl StrokeBuffer {
    fn new(device: &wgpu::Device, capacity: usize) -> Self {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stroke instances"),
            size: (capacity.max(1) * size_of::<GpuSegment>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { buffer, capacity }
    }

    fn reserve(&mut self, device: &wgpu::Device, count: usize) {
        if count > self.capacity {
            *self = Self::new(device, count.next_power_of_two());
        }
    }
}

/// The textures a draw works in, the size of the area drawn.
pub struct GpuTargets {
    width: u32,
    height: u32,
    combined: wgpu::TextureView,
    /// The texture of `combined`, which a batch copies to the next.
    combined_texture: wgpu::Texture,
    /// What a step in the stack made of the layers beneath it, or what the
    /// batch before this one drew.
    staged: wgpu::TextureView,
    staged_texture: wgpu::Texture,
    /// What is beneath each group the last layer of a stage is in, a layer
    /// per depth, as the layers passes leave it, and as the next stage
    /// reads it.
    combined_beneath: wgpu::Texture,
    combined_beneath_layers: Vec<wgpu::TextureView>,
    staged_beneath: wgpu::Texture,
    /// The cover of the step that ends a stage.
    step_cover: wgpu::TextureView,
    mask_layers: Vec<wgpu::TextureView>,
    finish_inputs: wgpu::BindGroup,
    layer_masks: wgpu::BindGroup,
    healed_layers: Vec<wgpu::TextureView>,
    smoothed: [Vec<wgpu::TextureView>; 2],
    smoothed_sources: [wgpu::BindGroup; 2],
    /// The finished picture, in the picture's working space.
    pub finished: wgpu::Texture,
    finished_view: wgpu::TextureView,
    /// The local passes' textures, made the first time a draw has a Tone
    /// step that reads neighborhoods, and again when a draw has more such
    /// steps than they have layers for.
    local: std::sync::Mutex<Option<std::sync::Arc<LocalTargets>>>,
}

/// What the local passes draw into, the size of the targets. One step's
/// passes draw its measurements, a mean across and each mean into single
/// textures, which are copied into the step's layer of three arrays: the
/// measurements, the local means and the detail means. A later step's
/// measurements and Finish read the arrays.
struct LocalTargets {
    /// The layers each array holds.
    layers: u32,
    measured: wgpu::Texture,
    local_means: wgpu::Texture,
    detail_means: wgpu::Texture,
    scratch: wgpu::Texture,
    scratch_view: wgpu::TextureView,
    across: wgpu::TextureView,
    means: wgpu::Texture,
    means_view: wgpu::TextureView,
    from_scratch: wgpu::BindGroup,
    from_across: wgpu::BindGroup,
    /// The texture one step's means are worked out in, read by a window
    /// pass over means reduced into it.
    from_means: wgpu::BindGroup,
    finish_inputs: wgpu::BindGroup,
}

impl GpuTargets {
    /// The targets' width and height.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// A view of the finished picture.
    pub fn finished_view(&self) -> &wgpu::TextureView {
        &self.finished_view
    }
}

/// The passes, pipelines and buffers that draw a [`GpuScene`].
pub struct GpuCompositor {
    device: wgpu::Device,
    queue: wgpu::Queue,
    finished_format: wgpu::TextureFormat,
    /// Drawn pixels per picture pixel in the draw under way: what a local
    /// window's half-width is multiplied by.
    zoom: f64,
    globals: wgpu::Buffer,
    common: wgpu::BindGroup,
    /// What the shared bind group is made of, to make it again when the
    /// layered maps' texture changes size.
    common_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    stretch_view: wgpu::TextureView,
    stretch_table: wgpu::Texture,
    /// The layered stretches' maps, a layer each: the core compression's
    /// base in red and the large-scale layer in green.
    layered_maps: wgpu::Texture,
    /// What each layer of `layered_maps` holds.
    map_slots: Vec<MapSlot>,
    /// How many times maps have been placed, so the layers used longest
    /// ago are replaced first.
    map_draws: u64,
    tile_layout: wgpu::BindGroupLayout,
    masks_layout: wgpu::BindGroupLayout,
    finish_layout: wgpu::BindGroupLayout,
    /// What a local window pass reads: one texture of full floats.
    window_layout: wgpu::BindGroupLayout,
    /// What Finish reads of the local passes.
    local_layout: wgpu::BindGroupLayout,
    /// Finish's local inputs when a draw has none: one texel of zeros.
    no_local: wgpu::BindGroup,
    local_measure_pipeline: wgpu::RenderPipeline,
    /// The local window across and down, then the detail window across
    /// and down; then an unsharp mask's Gaussian across and down, and its
    /// window's means and range across and down.
    window_pipelines: [wgpu::RenderPipeline; 8],
    /// The measurements at a part of the drawn size, for a window worked
    /// out there: for a step's first window, then for its second.
    reduce_pipelines: [wgpu::RenderPipeline; 2],
    tile_pipeline: wgpu::RenderPipeline,
    healed_pipeline: wgpu::RenderPipeline,
    smoothed_pipeline: wgpu::RenderPipeline,
    /// The four passes that grow or shrink a mask, in the order of
    /// [`crate::grow::PASSES`].
    grow_pipelines: [wgpu::RenderPipeline; 4],
    blur_pipelines: [wgpu::RenderPipeline; 2],
    /// One for each [`crate::picture::SegmentBlend`], in its order.
    stroke_pipelines: [wgpu::RenderPipeline; 3],
    finish_pipeline: wgpu::RenderPipeline,
    step_pipeline: wgpu::RenderPipeline,
    tile_instances: wgpu::Buffer,
    masks: StrokeBuffer,
    /// Per mask, its segments as runs that blend alike, in order: the
    /// blend, the first segment and how many.
    mask_ranges: Vec<Vec<(usize, u32, u32)>>,
    /// The overlay's segments as such runs.
    overlay_runs: Vec<(usize, u32, u32)>,
    overlay: StrokeBuffer,
    tables_version: Option<u64>,
    masks_version: Option<u64>,
    /// Whether smoothed masks may be worked out at half the drawn size:
    /// see [`GpuCompositor::draw_coarsely`].
    coarse: bool,
}

/// The narrowest blur, as its standard deviation in drawn pixels, of a
/// mask smoothed at half the drawn size. A blur this wide leaves nothing a
/// pixel of two drawn pixels cannot hold.
const COARSE_SMOOTHING_FROM: f64 = 2.0;

impl GpuCompositor {
    /// The compositor on `device`, leaving finished pictures in textures of
    /// `finished_format` (a float format, such as `Rgba16Float`, keeps the
    /// working space's range).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        finished_format: wgpu::TextureFormat,
    ) -> Self {
        let module = |label: &str, body: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(shader_source(body).into()),
            })
        };
        let layers_shader = module("compose layers", LAYERS_SHADER);
        let finish_shader = module("compose finish", FINISH_SHADER);
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compose globals"),
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let texture_entry =
            |binding: u32, view_dimension: wgpu::TextureViewDimension| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension,
                    multisampled: false,
                },
                count: None,
            };
        let common_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compose globals and sampler"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture_entry(2, wgpu::TextureViewDimension::D2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let tile_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compose input tile"),
            entries: &[texture_entry(0, wgpu::TextureViewDimension::D2Array)],
        });
        let masks_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compose layer masks"),
            entries: &[
                texture_entry(0, wgpu::TextureViewDimension::D2Array),
                texture_entry(1, wgpu::TextureViewDimension::D2Array),
                texture_entry(2, wgpu::TextureViewDimension::D2Array),
                // The staged picture and what is beneath its group, which
                // are only loaded.
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let finish_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compose finish inputs"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                texture_entry(1, wgpu::TextureViewDimension::D2Array),
                // The cover of a step in the stack, full floats, only loaded.
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        // Full floats cannot be filtered on every GPU; the local passes only
        // load them.
        let unfiltered = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let window_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compose local window source"),
            entries: &[unfiltered(0)],
        });
        let layered = |binding: u32| wgpu::BindGroupLayoutEntry {
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            ..unfiltered(binding)
        };
        let local_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compose local finish inputs"),
            entries: &[layered(1), layered(2), layered(3)],
        });
        const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 2] =
            wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4];
        const PART_ATTRIBUTES: [wgpu::VertexAttribute; 3] =
            wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4];
        let pipeline = |label: &str,
                        shader: &wgpu::ShaderModule,
                        second: Option<&wgpu::BindGroupLayout>,
                        third: Option<&wgpu::BindGroupLayout>,
                        entries: (&str, &str),
                        instanced: Instanced,
                        targets: &[Option<wgpu::ColorTargetState>]| {
            let groups = [Some(&common_layout), second, third];
            let count = if third.is_some() {
                3
            } else if second.is_some() {
                2
            } else {
                1
            };
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &groups[..count],
                ..Default::default()
            });
            let instances = [Some(wgpu::VertexBufferLayout {
                array_stride: 32,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRIBUTES,
            })];
            let parts = [Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<GpuSegment>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &PART_ATTRIBUTES,
            })];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some(entries.0),
                    buffers: match instanced {
                        Instanced::Tiles => &instances,
                        Instanced::Parts => &parts,
                        Instanced::No => &[],
                    },
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some(entries.1),
                    targets,
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let tile_pipeline = pipeline(
            "compose layers",
            &layers_shader,
            Some(&tile_layout),
            Some(&masks_layout),
            ("tile_vertex", "tile_fragment"),
            Instanced::Tiles,
            &[Some(COMBINED_FORMAT.into())],
        );
        let healed_pipeline = pipeline(
            "compose healed layers",
            &layers_shader,
            Some(&tile_layout),
            None,
            ("tile_vertex", "healed_fragment"),
            Instanced::Tiles,
            &std::array::from_fn::<_, MAX_HEALED_LAYERS, _>(|_| Some(HEALED_FORMAT.into())),
        );
        let smoothed_targets =
            std::array::from_fn::<_, MAX_COMPUTED_MASKS, _>(|_| Some(SMOOTHED_FORMAT.into()));
        let smoothed_pipeline = pipeline(
            "compose computed masks",
            &layers_shader,
            Some(&tile_layout),
            None,
            ("tile_vertex", "computed_fragment"),
            Instanced::Tiles,
            &smoothed_targets,
        );
        // A pass that grows a mask, and a blur, read the masks through the
        // tile binding: both are arrays of single-channel images.
        let grow_pipelines = [
            "grow_across_fragment",
            "grow_down_fragment",
            "grow_falling_fragment",
            "grow_rising_fragment",
        ]
        .map(|fragment| {
            pipeline(
                "compose mask grow",
                &layers_shader,
                Some(&tile_layout),
                None,
                ("whole_vertex", fragment),
                Instanced::No,
                &smoothed_targets,
            )
        });
        let blur_pipelines = ["blur_across_fragment", "blur_down_fragment"].map(|fragment| {
            pipeline(
                "compose mask blur",
                &layers_shader,
                Some(&tile_layout),
                None,
                ("whole_vertex", fragment),
                Instanced::No,
                &smoothed_targets,
            )
        });
        // A segment moves the mask toward its value, raises it or lowers
        // it: one pipeline for each, which differ in how the target blends.
        let limit = |operation| wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation,
        };
        let stroke_pipelines = [
            ("stroke_fragment", wgpu::BlendState::ALPHA_BLENDING),
            (
                "stroke_raise_fragment",
                wgpu::BlendState {
                    color: limit(wgpu::BlendOperation::Max),
                    alpha: limit(wgpu::BlendOperation::Max),
                },
            ),
            (
                "stroke_lower_fragment",
                wgpu::BlendState {
                    color: limit(wgpu::BlendOperation::Min),
                    alpha: limit(wgpu::BlendOperation::Min),
                },
            ),
        ]
        .map(|(fragment, blend)| {
            pipeline(
                "compose strokes",
                &layers_shader,
                None,
                None,
                ("stroke_vertex", fragment),
                Instanced::Parts,
                &[Some(wgpu::ColorTargetState {
                    format: MASK_FORMAT,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::RED,
                })],
            )
        });
        let finish_pipeline = pipeline(
            "compose finish",
            &finish_shader,
            Some(&finish_layout),
            Some(&local_layout),
            ("finish_vertex", "finish_fragment"),
            Instanced::No,
            &[Some(finished_format.into())],
        );
        // A step in the stack that reads neighbors, into the staged picture.
        let step_pipeline = pipeline(
            "compose step in the stack",
            &finish_shader,
            Some(&finish_layout),
            Some(&local_layout),
            ("finish_vertex", "step_fragment"),
            Instanced::No,
            &[Some(COMBINED_FORMAT.into())],
        );
        // The measurements run the Finish steps before the local one, whose
        // code can read the local inputs: they are bound, empty.
        let local_measure_pipeline = pipeline(
            "compose local measurements",
            &finish_shader,
            Some(&finish_layout),
            Some(&local_layout),
            ("finish_vertex", "local_measure_fragment"),
            Instanced::No,
            &[Some(LOCAL_FORMAT.into())],
        );
        let window_pipelines = [
            "local_across_fragment",
            "local_down_fragment",
            "detail_across_fragment",
            "detail_down_fragment",
            "gauss_across_fragment",
            "gauss_down_fragment",
            "range_across_fragment",
            "range_down_fragment",
        ]
        .map(|fragment| {
            pipeline(
                "compose local window",
                &finish_shader,
                None,
                Some(&window_layout),
                ("finish_vertex", fragment),
                Instanced::No,
                &[Some(LOCAL_FORMAT.into())],
            )
        });
        let reduce_pipelines =
            ["local_reduce_fragment", "detail_reduce_fragment"].map(|fragment| {
                pipeline(
                    "compose local measurements reduced",
                    &finish_shader,
                    None,
                    Some(&window_layout),
                    ("finish_vertex", fragment),
                    Instanced::No,
                    &[Some(LOCAL_FORMAT.into())],
                )
            });
        let no_local = {
            let zero = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("compose no local inputs"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: LOCAL_FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                });
            local_finish_inputs(device, &local_layout, [&zero, &zero, &zero])
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("compose linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let stretch_table = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("compose stretch table"),
            size: wgpu::Extent3d {
                width: STRETCH_TABLE_WIDTH as u32,
                height: STRETCH_TABLE_ROWS as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let stretch_view = stretch_table.create_view(&wgpu::TextureViewDescriptor::default());
        let layered_maps = layered_maps_texture(device, 1, 1);
        let common = common_group(
            device,
            &common_layout,
            &globals,
            &sampler,
            &stretch_view,
            &layered_maps,
        );
        let tile_instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compose tile instances"),
            size: MAX_TILE_INSTANCES * size_of::<TileInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            masks: StrokeBuffer::new(device, 4096),
            overlay: StrokeBuffer::new(device, 4096),
            device: device.clone(),
            queue: queue.clone(),
            finished_format,
            zoom: 1.0,
            globals,
            common,
            common_layout,
            sampler,
            stretch_view,
            stretch_table,
            layered_maps,
            map_slots: Vec::new(),
            map_draws: 0,
            tile_layout,
            masks_layout,
            finish_layout,
            window_layout,
            local_layout,
            no_local,
            local_measure_pipeline,
            window_pipelines,
            reduce_pipelines,
            tile_pipeline,
            healed_pipeline,
            smoothed_pipeline,
            grow_pipelines,
            blur_pipelines,
            stroke_pipelines,
            finish_pipeline,
            step_pipeline,
            tile_instances,
            mask_ranges: Vec::new(),
            overlay_runs: Vec::new(),
            tables_version: None,
            masks_version: None,
            coarse: false,
        }
    }

    /// Lets the draws that follow work out what is smooth at a part of the
    /// drawn size, for a canvas that redraws as a person edits:
    ///
    /// - smoothed masks at half the size, when every smoothed mask's blur
    ///   is at least two drawn pixels wide, for a quarter of the work on
    ///   the masks and their blur;
    /// - the means over a window of a Tone step or a multiscale step at a
    ///   half or a quarter of the size, when the window is at least 12 or
    ///   32 drawn pixels to each side, for an eighth or a sixty-fourth of
    ///   the window's work. An unsharp mask's windows stay at full size.
    ///
    ///   A glow's Gaussian is worked out at a half or a quarter of the
    ///   size when it is at least 8 or 16 drawn pixels wide.
    ///
    /// The picture differs a little from one drawn at full size, which a
    /// render for a file keeps: this is off until asked for.
    pub fn draw_coarsely(&mut self, coarsely: bool) {
        self.coarse = coarsely;
    }

    /// How many drawn pixels one pixel of a local step's means covers,
    /// each way, for each of its two `windows` at `zoom` drawn pixels per
    /// picture pixel: 1 unless the draws work coarsely and the window is
    /// wide. An unsharp mask's windows are always at full size. A glow's
    /// Gaussian is also worked out at a part of the size wherever it is
    /// wider, in drawn pixels, than the widest window a pass reads.
    fn window_scales(&self, windows: LocalWindows, zoom: f64) -> [u32; 2] {
        match windows {
            LocalWindows::Gaussian { sigma } => {
                let drawn = f64::from(sigma) * zoom;
                let fits = |scale: u32| {
                    crate::sharpen::kernel_radius(drawn / f64::from(scale)) as f64
                        <= MAX_WINDOW_RADIUS
                };
                let needed = [1, 2, 4]
                    .into_iter()
                    .find(|scale| fits(*scale))
                    .unwrap_or(8);
                let coarse = match drawn {
                    _ if !self.coarse => 1,
                    drawn if drawn >= 16.0 => 4,
                    drawn if drawn >= 8.0 => 2,
                    _ => 1,
                };
                [needed.max(coarse), 1]
            }
            LocalWindows::Boxes(windows) if self.coarse => {
                windows.map(|window| coarse_window(drawn_window(window, zoom)))
            }
            LocalWindows::Histogram { radius, .. } if self.coarse => {
                [coarse_window(drawn_window(radius, zoom)), 1]
            }
            _ => [1, 1],
        }
    }

    /// How many drawn pixels one pixel of `scene`'s smoothed masks covers,
    /// each way, at `zoom` drawn pixels per picture pixel: 2 when the masks
    /// are smoothed at half the drawn size, 1 otherwise.
    fn smoothed_scale(&self, scene: &GpuScene, zoom: f64) -> u32 {
        // A mask that is grown and not smoothed counts with a blur of 0,
        // so it is worked out at the drawn size.
        let mut smoothed = scene
            .computed
            .iter()
            .filter(|mask| mask.is_drawn_first())
            .map(|mask| f64::from(mask.smoothing) * zoom)
            .peekable();
        if self.coarse
            && smoothed.peek().is_some()
            && smoothed.all(|sigma| sigma >= COARSE_SMOOTHING_FROM)
        {
            2
        } else {
            1
        }
    }

    /// The layout of an input tile's bind group: one `texture_2d_array` of
    /// filterable floats, one layer per input, at binding 0.
    pub fn tile_layout(&self) -> &wgpu::BindGroupLayout {
        &self.tile_layout
    }

    /// Targets for drawing an area of `width` by `height` pixels.
    pub fn targets(&self, width: u32, height: u32) -> GpuTargets {
        let device = &self.device;
        let (width, height) = (width.max(1), height.max(1));
        let texture = |label: &str, format: wgpu::TextureFormat, layers: u32| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: layers,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let layers_of = |texture: &wgpu::Texture, count: u32| -> Vec<wgpu::TextureView> {
            (0..count)
                .map(|layer| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        base_array_layer: layer,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect()
        };
        let array_of = |texture: &wgpu::Texture| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };
        let combined_texture = texture("compose combined", COMBINED_FORMAT, 1);
        let combined = combined_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let staged_texture = texture("compose staged", COMBINED_FORMAT, 1);
        let staged = staged_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = crate::picture::MAX_GROUP_DEPTH as u32;
        let combined_beneath = texture("compose beneath the groups", COMBINED_FORMAT, depth);
        let combined_beneath_layers = layers_of(&combined_beneath, depth);
        let step_cover = texture("compose step cover", COMBINED_FORMAT, 1)
            .create_view(&wgpu::TextureViewDescriptor::default());
        let staged_beneath = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("compose staged beneath the groups"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: depth,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COMBINED_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let staged_beneath_view = array_of(&staged_beneath);
        let masks = texture("compose masks", MASK_FORMAT, MAX_MASKS as u32 + 1);
        let mask_layers = layers_of(&masks, MAX_MASKS as u32 + 1);
        let all_masks = array_of(&masks);
        let finish_inputs = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compose finish inputs"),
            layout: &self.finish_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&combined),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&all_masks),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&step_cover),
                },
            ],
        });
        let healed = texture(
            "compose healed layers",
            HEALED_FORMAT,
            MAX_HEALED_LAYERS as u32,
        );
        let healed_layers = layers_of(&healed, MAX_HEALED_LAYERS as u32);
        let all_healed = array_of(&healed);
        let smoothed_sets = ["compose smoothed masks", "compose masks half blurred"].map(|label| {
            let texture = texture(label, SMOOTHED_FORMAT, MAX_COMPUTED_MASKS as u32);
            (
                layers_of(&texture, MAX_COMPUTED_MASKS as u32),
                array_of(&texture),
            )
        });
        let smoothed_sources = [0, 1].map(|set: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("compose masks to blur"),
                layout: &self.tile_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&smoothed_sets[set].1),
                }],
            })
        });
        let layer_masks = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compose layer masks"),
            layout: &self.masks_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&all_masks),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&all_healed),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&smoothed_sets[0].1),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&staged),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&staged_beneath_view),
                },
            ],
        });
        let finished = texture("compose finished", self.finished_format, 1);
        let finished_view = finished.create_view(&wgpu::TextureViewDescriptor::default());
        let [(first, _), (second, _)] = smoothed_sets;
        GpuTargets {
            width,
            height,
            combined,
            combined_texture,
            staged,
            staged_texture,
            combined_beneath,
            combined_beneath_layers,
            staged_beneath,
            step_cover,
            mask_layers,
            finish_inputs,
            layer_masks,
            healed_layers,
            smoothed: [first, second],
            smoothed_sources,
            finished,
            finished_view,
            local: std::sync::Mutex::new(None),
        }
    }

    /// The local passes' textures for targets of `width` by `height`, with
    /// `layers` layers in each array.
    fn local_targets(&self, width: u32, height: u32, layers: u32) -> LocalTargets {
        let texture = |label: &str, layers: u32, usage: wgpu::TextureUsages| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: layers,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: LOCAL_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let single = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        let array = |label: &str| texture(label, layers, wgpu::TextureUsages::COPY_DST);
        let array_view = |texture: &wgpu::Texture| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };
        let measured = array("compose local measurements");
        let local_means = array("compose local means");
        let detail_means = array("compose detail means");
        let scratch = texture("compose one step's measurements", 1, single);
        let scratch_view = scratch.create_view(&wgpu::TextureViewDescriptor::default());
        let across = texture(
            "compose local means across",
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        )
        .create_view(&wgpu::TextureViewDescriptor::default());
        let means = texture("compose one step's means", 1, single);
        let means_view = means.create_view(&wgpu::TextureViewDescriptor::default());
        let source = |view: &wgpu::TextureView| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("compose local window source"),
                layout: &self.window_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                }],
            })
        };
        let from_scratch = source(&scratch_view);
        let from_across = source(&across);
        let from_means = source(&means_view);
        let finish_inputs = local_finish_inputs(
            &self.device,
            &self.local_layout,
            [
                &array_view(&measured),
                &array_view(&local_means),
                &array_view(&detail_means),
            ],
        );
        LocalTargets {
            layers,
            measured,
            local_means,
            detail_means,
            scratch,
            scratch_view,
            across,
            means,
            means_view,
            from_scratch,
            from_across,
            from_means,
            finish_inputs,
        }
    }

    /// Draws `scene` into `area` of `targets` from `tiles`, and submits the
    /// work. `version` names the scene's tables and masks: a draw of the same
    /// version uploads them only once; `None` always uploads. A scene drawn
    /// in batches ([`GpuScene::batches`]) uploads each batch's tables, masks
    /// and maps on every draw. `overlay` is a
    /// stroke shown over the finished picture at `overlay_strength`. With
    /// `first`, the draw clears the finished picture before drawing.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        scene: &GpuScene,
        version: Option<u64>,
        targets: &GpuTargets,
        view: GpuView,
        area: DrawArea,
        tiles: &[TileDraw<'_>],
        overlay: &[Segment],
        overlay_strength: f32,
        first: bool,
    ) {
        let rect = within(area.viewport, targets.size());
        let scissor = within(area.scissor, targets.size());
        let area = picture_area(tiles, view, rect, scissor);
        self.zoom = view.zoom;
        // Each batch's globals, tables and masks are written for it alone:
        // a pass reads them as they are at the next submit, and each batch
        // submits its passes before the next one writes its own.
        let batches: Vec<&GpuScene> = std::iter::once(scene).chain(&scene.more).collect();
        let single = batches.len() == 1;
        for (at, batch) in batches.iter().enumerate() {
            let last = at + 1 == batches.len();
            let maps = self.place_layered_maps(batch);
            self.write_globals(batch, targets, view, (rect, area), overlay_strength, &maps);
            // One batch's tables stay for the next draw of the same version;
            // batches replace each other's.
            let kept = if single { version } else { None };
            if kept.is_none() || self.tables_version != kept {
                self.upload_tables(batch);
                self.tables_version = kept;
            }
            if kept.is_none() || self.masks_version != kept {
                self.upload_masks(batch);
                self.masks_version = kept;
            }
            self.draw_batch(batch, targets, tiles, overlay, (rect, scissor), first, last);
        }
    }

    /// One batch's passes, after its globals, tables and masks are written.
    #[allow(clippy::too_many_arguments)]
    fn draw_batch(
        &mut self,
        scene: &GpuScene,
        targets: &GpuTargets,
        tiles: &[TileDraw<'_>],
        overlay: &[Segment],
        (rect, scissor): ([u32; 4], [u32; 4]),
        first: bool,
        last: bool,
    ) {
        let overlay: Vec<GpuSegment> = overlay.iter().map(GpuSegment::from).collect();
        self.overlay_runs = blend_runs(&overlay, 0);
        self.overlay.reserve(&self.device, overlay.len());
        self.queue
            .write_buffer(&self.overlay.buffer, 0, bytemuck::cast_slice(&overlay));
        let instances: Vec<TileInstance> = tiles
            .iter()
            .take(MAX_TILE_INSTANCES as usize)
            .map(|tile| TileInstance {
                rect: tile.rect,
                uv_rect: tile.uv_rect,
            })
            .collect();
        self.queue
            .write_buffer(&self.tile_instances, 0, bytemuck::cast_slice(&instances));
        let groups: Vec<&wgpu::BindGroup> = tiles
            .iter()
            .take(MAX_TILE_INSTANCES as usize)
            .map(|tile| tile.inputs)
            .collect();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        self.passes(
            &mut encoder,
            scene,
            targets,
            &groups,
            (rect, scissor),
            first,
            last,
        );
        self.queue.submit([encoder.finish()]);
    }

    fn write_globals(
        &self,
        scene: &GpuScene,
        targets: &GpuTargets,
        view: GpuView,
        (rect, area): ([u32; 4], [u32; 4]),
        overlay_strength: f32,
        maps: &[usize],
    ) {
        let window = |radius: usize| drawn_window(radius, view.zoom);
        let (width, height) = (f64::from(rect[2]), f64::from(rect[3]));
        let scale = [2.0 * view.zoom / width, -2.0 * view.zoom / height];
        let oklab = crate::grade::Oklab::of(scene.space);
        let mut globals = Globals {
            view: [
                scale[0] as f32,
                scale[1] as f32,
                (-view.center[0] * scale[0]) as f32,
                (-view.center[1] * scale[1]) as f32,
            ],
            // Passes read masks and the combined image by target pixel, so
            // this is the targets' size, not the area's.
            screen: [
                targets.width as f32,
                targets.height as f32,
                overlay_strength,
                OVERLAY_LAYER as f32,
            ],
            counts: [
                scene.layers.len() as f32,
                scene.finish_count as f32,
                scene.heals.len() as f32,
                0.0,
            ],
            layers: [[0.0; LAYER_FLOATS]; MAX_LAYERS],
            finish: [[0.0; FINISH_FLOATS]; MAX_FINISH_STEPS],
            healed: [[-1.0, -1.0, 0.0, 0.0]; MAX_HEALED_LAYERS],
            heals: [[0.0; HEAL_FLOATS]; MAX_HEALS],
            computed: [[0.0; COMPUTED_FLOATS]; MAX_COMPUTED_MASKS],
            programs: [[0.0; 4]; MAX_PROGRAM_STEPS],
            local: [
                scene.local.first().map_or(-1.0, |step| *step as f32),
                window(crate::tone::LOCAL_RADIUS),
                window(crate::tone::DETAIL_RADIUS),
                0.0,
            ],
            reduced: [1.0, 0.0, 0.0, 0.0],
            area: area.map(|value| value as f32),
            luma: [scene.luma[0], scene.luma[1], scene.luma[2], scene.peak],
            layered: [[0.0; LAYERED_CONSTANTS]; MAX_LAYERED],
            // Every layer, from black; a stack drawn in stages sets each.
            // A batch after the first starts from what the one before drew,
            // inside the groups open there.
            stage: [
                0.0,
                scene.layers.len() as f32,
                f32::from(scene.carried.is_some()),
                0.0,
            ],
            outputs: {
                let (depth, flattened) = scene.carried.unwrap_or_default();
                [0.0, depth as f32, flattened as f32, 0.0]
            },
            to_lms: oklab.to_lms.map(|[l, m, s]| [l, m, s, 0.0]),
            from_lms: oklab.from_lms.map(|[l, m, s]| [l, m, s, 0.0]),
            viewport: rect.map(|value| value as f32),
            local_scales: [[1.0, 0.0, 0.0, 0.0]; MAX_LOCAL_TONES],
        };
        for (slot, windows) in globals.local_scales.iter_mut().zip(&scene.local_windows) {
            let [first, second] = self.window_scales(*windows, view.zoom);
            slot[0] = first as f32;
            slot[1] = second as f32;
        }
        for ((slot, (constants, _)), layer) in
            globals.layered.iter_mut().zip(&scene.layered).zip(maps)
        {
            *slot = *constants;
            slot[MAP_LAYER] = *layer as f32;
        }
        for (slot, layer) in globals.layers.iter_mut().zip(&scene.layers) {
            *slot = *layer;
        }
        let smoothed_scale = self.smoothed_scale(scene, view.zoom);
        for (slot, mask) in globals.computed.iter_mut().zip(&scene.computed) {
            *slot = mask.floats;
            // How far the mask is grown, and the blur's reach, in drawn
            // pixels.
            slot[4 * MAX_COMPUTED_READS + 3] = (f64::from(mask.grow) * view.zoom) as f32;
            slot[4 * MAX_COMPUTED_READS + 6] = (f64::from(mask.smoothing) * view.zoom) as f32;
            slot[4 * MAX_COMPUTED_READS + 7] = smoothed_scale as f32;
        }
        for (slot, step) in globals.programs.iter_mut().zip(&scene.programs) {
            *slot = [step[0], step[1], 0.0, 0.0];
        }
        for (slot, healed) in globals.healed.iter_mut().zip(&scene.healed) {
            *slot = *healed;
        }
        let pixels = |offset: [i64; 2]| {
            [
                (offset[0] as f64 * view.zoom).round() as f32,
                (offset[1] as f64 * view.zoom).round() as f32,
            ]
        };
        for (slot, (heal, offset)) in globals.heals.iter_mut().zip(&scene.heals) {
            *slot = *heal;
            slot[4..6].copy_from_slice(&pixels(*offset));
        }
        for (slot, (step, offset)) in globals.finish.iter_mut().zip(&scene.finish) {
            *slot = *step;
            // Zoomed out, a detail window holds pixels the canvas averaged,
            // whose noise varies less by the square of the zoom: Texture's
            // edge follows, so it treats the same noise as noise.
            if slot[0] == 5.0 && view.zoom < 1.0 {
                slot[15] *= (view.zoom * view.zoom) as f32;
            }
            // An unsharp mask's Threshold and Masking tell detail from
            // noise the same way, so they follow the zoom as well: the
            // noise's size by the zoom, and its variance by the square.
            if slot[0] == 11.0 && view.zoom < 1.0 {
                slot[4] *= view.zoom as f32;
                slot[5] *= (view.zoom * view.zoom) as f32;
            }
            if let Some(offset) = offset {
                slot[4..6].copy_from_slice(&pixels(*offset));
            }
        }
        self.queue
            .write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
    }

    /// Makes sure every layered stretch's maps of `scene` are in a layer of
    /// the maps texture, and returns the layer of each stretch's maps. Maps
    /// an earlier draw put there stay: a large picture's are tens of
    /// megabytes, so they go up once and not for every draw. The texture
    /// grows to the largest maps. A layer's unused texels are never read.
    fn place_layered_maps(&mut self, scene: &GpuScene) -> Vec<usize> {
        let width = scene
            .layered
            .iter()
            .map(|(_, maps)| maps.width)
            .max()
            .unwrap_or(1)
            .max(1) as u32;
        let height = scene
            .layered
            .iter()
            .map(|(_, maps)| maps.height)
            .max()
            .unwrap_or(1)
            .max(1) as u32;
        let size = self.layered_maps.size();
        if size.width < width || size.height < height {
            self.layered_maps =
                layered_maps_texture(&self.device, width.max(size.width), height.max(size.height));
            self.map_slots.clear();
            self.common = common_group(
                &self.device,
                &self.common_layout,
                &self.globals,
                &self.sampler,
                &self.stretch_view,
                &self.layered_maps,
            );
        }
        self.map_draws += 1;
        let wanted: Vec<&Arc<LayeredMaps>> = scene.layered.iter().map(|(_, maps)| maps).collect();
        let (places, new) = place_maps(&mut self.map_slots, &wanted, self.map_draws);
        for at in new {
            let maps = wanted[at];
            let pixels = maps.width * maps.height;
            let texels: Vec<[f32; 2]> = (0..pixels)
                .map(|at| {
                    [
                        maps.core.get(at).copied().unwrap_or(0.0),
                        maps.large.get(at).copied().unwrap_or(0.0),
                    ]
                })
                .collect();
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.layered_maps,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: places[at] as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&texels),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(maps.width as u32 * 8),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: maps.width as u32,
                    height: maps.height as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
        places
    }

    fn upload_tables(&mut self, scene: &GpuScene) {
        let mut bits = vec![0u16; STRETCH_TABLE_WIDTH * STRETCH_TABLE_ROWS];
        let finish_rows = scene
            .finish_rows
            .iter()
            .take(MAX_FINISH_STEPS)
            .enumerate()
            .flat_map(|(table, curves)| {
                curves
                    .iter()
                    .enumerate()
                    .map(move |(channel, curve)| (LAYER_ROWS + 3 * table + channel, curve))
            });
        let heal_rows = scene
            .heal_rows
            .iter()
            .take(STRETCH_TABLE_ROWS - HEAL_ROWS_FROM)
            .enumerate()
            .map(|(row, values)| (HEAL_ROWS_FROM + row, values));
        let rows = scene
            .rows
            .iter()
            .take(LAYER_ROWS)
            .enumerate()
            .chain(finish_rows)
            .chain(heal_rows);
        for (row, table) in rows {
            let target = &mut bits[row * STRETCH_TABLE_WIDTH..(row + 1) * STRETCH_TABLE_WIDTH];
            for (bits, value) in target.iter_mut().zip(table) {
                *bits = half::f16::from_f32(*value).to_bits();
            }
        }
        self.queue.write_texture(
            self.stretch_table.as_image_copy(),
            bytemuck::cast_slice(&bits),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(STRETCH_TABLE_WIDTH as u32 * 2),
                rows_per_image: None,
            },
            self.stretch_table.size(),
        );
    }

    fn upload_masks(&mut self, scene: &GpuScene) {
        let all: Vec<GpuSegment> = scene.masks.iter().flatten().copied().collect();
        self.masks.reserve(&self.device, all.len());
        self.queue
            .write_buffer(&self.masks.buffer, 0, bytemuck::cast_slice(&all));
        let mut first = 0;
        self.mask_ranges = scene
            .masks
            .iter()
            .map(|mask| {
                let runs = blend_runs(mask, first);
                first += mask.len() as u32;
                runs
            })
            .collect();
    }

    /// The local passes of one Tone step that reads neighborhoods, or of a
    /// multiscale step, into its `layer` of the local textures: the
    /// measurements of the picture as the steps before `step` leave it,
    /// then their means over the step's two `windows`, each across then
    /// down.
    fn measure_local(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        targets: &GpuTargets,
        local: &LocalTargets,
        (layer, step): (usize, usize),
        windows: LocalWindows,
        (rect, scissor): ([u32; 4], [u32; 4]),
    ) {
        // The measure pass reads which step it measures before from the
        // globals. A write reaches the GPU at the next submit, so the passes
        // so far go first.
        let done = std::mem::replace(
            encoder,
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default()),
        );
        self.queue.submit([done.finish()]);
        // A window's means may be worked out at a part of the drawn size:
        // its half-width is then in those pixels.
        let scales = self.window_scales(windows, self.zoom);
        self.queue.write_buffer(
            &self.globals,
            std::mem::offset_of!(Globals, reduced) as u64,
            bytemuck::bytes_of(&[scales[0] as f32, scales[1] as f32, 0.0, 0.0]),
        );
        self.queue.write_buffer(
            &self.globals,
            std::mem::offset_of!(Globals, local) as u64,
            bytemuck::bytes_of(&match windows {
                LocalWindows::Boxes(windows) => [
                    step as f32,
                    (drawn_window(windows[0], self.zoom) / scales[0] as f32).round(),
                    (drawn_window(windows[1], self.zoom) / scales[1] as f32).round(),
                    0.0,
                ],
                // The Gaussian in drawn pixels, with the kernel's half-width
                // the CPU gives it, and a window of one drawn pixel either
                // side at the least, so its range is of more than the pixel.
                LocalWindows::Unsharp { sigma, window } => {
                    let sigma = f64::from(sigma) * self.zoom;
                    [
                        step as f32,
                        (crate::sharpen::kernel_radius(sigma) as f64).min(MAX_WINDOW_RADIUS) as f32,
                        drawn_window(window, self.zoom).max(1.0),
                        sigma as f32,
                    ]
                }
                // A window, and which half of the bins it counts.
                LocalWindows::Histogram { radius, second } => [
                    step as f32,
                    (drawn_window(radius, self.zoom) / scales[0] as f32).round(),
                    f32::from(second),
                    0.0,
                ],
                // The Gaussian in the pixels it is worked out in: drawn
                // pixels, or those a part of that size.
                LocalWindows::Gaussian { sigma } => {
                    let sigma = f64::from(sigma) * self.zoom / f64::from(scales[0]);
                    [
                        step as f32,
                        (crate::sharpen::kernel_radius(sigma) as f64).min(MAX_WINDOW_RADIUS) as f32,
                        0.0,
                        sigma as f32,
                    ]
                }
            }),
        );
        // A pass over the area drawn, or over it at one pixel to `scale`
        // drawn pixels, from the targets' corner.
        let pass_into = |encoder: &mut wgpu::CommandEncoder,
                         label: &str,
                         target: &wgpu::TextureView,
                         pipeline: &wgpu::RenderPipeline,
                         groups: &[(u32, &wgpu::BindGroup)],
                         scale: u32| {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            // The pixels that hold any part of the area: a pixel at
            // `(x, y)` covers the drawn pixels from `scale` times that.
            let low = [scissor[0] / scale, scissor[1] / scale];
            let high = [
                (scissor[0] + scissor[2]).div_ceil(scale),
                (scissor[1] + scissor[3]).div_ceil(scale),
            ];
            if scale == 1 {
                pass.set_viewport(
                    rect[0] as f32,
                    rect[1] as f32,
                    rect[2] as f32,
                    rect[3] as f32,
                    0.0,
                    1.0,
                );
            }
            pass.set_scissor_rect(low[0], low[1], high[0] - low[0], high[1] - low[1]);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.common, &[]);
            for (index, group) in groups {
                pass.set_bind_group(*index, *group, &[]);
            }
            pass.draw(0..3, 0..1);
        };
        // The measurements run the steps before this one, the local ones
        // among them reading the layers already filled.
        pass_into(
            encoder,
            "compose local measurements",
            &local.scratch_view,
            &self.local_measure_pipeline,
            &[(1, &targets.finish_inputs), (2, &local.finish_inputs)],
            1,
        );
        let [
            local_across,
            local_down,
            detail_across,
            detail_down,
            gauss_across,
            gauss_down,
            range_across,
            range_down,
        ] = &self.window_pipelines;
        let pairs = match windows {
            LocalWindows::Boxes(_) => vec![
                (local_across, local_down, &local.local_means),
                (detail_across, detail_down, &local.detail_means),
            ],
            LocalWindows::Unsharp { .. } => vec![
                (gauss_across, gauss_down, &local.local_means),
                (range_across, range_down, &local.detail_means),
            ],
            LocalWindows::Gaussian { .. } => vec![(gauss_across, gauss_down, &local.local_means)],
            LocalWindows::Histogram { .. } => {
                vec![(local_across, local_down, &local.local_means)]
            }
        };
        for (pair, (across, down, array)) in pairs.into_iter().enumerate() {
            let scale = scales[pair];
            let mut source = &local.from_scratch;
            if scale > 1 {
                pass_into(
                    encoder,
                    "compose local measurements reduced",
                    &local.means_view,
                    &self.reduce_pipelines[pair],
                    &[(2, &local.from_scratch)],
                    scale,
                );
                source = &local.from_means;
            }
            pass_into(
                encoder,
                "compose local window",
                &local.across,
                across,
                &[(2, source)],
                scale,
            );
            pass_into(
                encoder,
                "compose local window",
                &local.means_view,
                down,
                &[(2, &local.from_across)],
                scale,
            );
            copy_into_layer(encoder, &local.means, array, layer as u32);
        }
        copy_into_layer(encoder, &local.scratch, &local.measured, layer as u32);
    }

    /// Every pass of one draw: the masks, the layers, then the Finish steps
    /// into the finished picture.
    #[allow(clippy::too_many_arguments)]
    fn passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &GpuScene,
        targets: &GpuTargets,
        tiles: &[&wgpu::BindGroup],
        (rect, scissor): ([u32; 4], [u32; 4]),
        first: bool,
        last: bool,
    ) {
        let within = |pass: &mut wgpu::RenderPass| {
            pass.set_viewport(
                rect[0] as f32,
                rect[1] as f32,
                rect[2] as f32,
                rect[3] as f32,
                0.0,
                1.0,
            );
            pass.set_scissor_rect(scissor[0], scissor[1], scissor[2], scissor[3]);
        };
        // The same area in the smoothed masks, which may be at half the
        // drawn size, from the targets' corner.
        let smoothed_scale = self.smoothed_scale(scene, self.zoom);
        let within_smoothed = |pass: &mut wgpu::RenderPass| {
            let scale = smoothed_scale as f32;
            pass.set_viewport(
                rect[0] as f32 / scale,
                rect[1] as f32 / scale,
                rect[2] as f32 / scale,
                rect[3] as f32 / scale,
                0.0,
                1.0,
            );
            let (x, y) = (scissor[0] / smoothed_scale, scissor[1] / smoothed_scale);
            pass.set_scissor_rect(
                x,
                y,
                (scissor[0] + scissor[2]).div_ceil(smoothed_scale) - x,
                (scissor[1] + scissor[3]).div_ceil(smoothed_scale) - y,
            );
        };
        let clear = |view| wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        };
        // Each mask into its own layer, and the overlay into the last.
        let strokes = self
            .mask_ranges
            .iter()
            .enumerate()
            .map(|(layer, runs)| (layer, &self.masks.buffer, runs))
            .chain([(
                OVERLAY_LAYER as usize,
                &self.overlay.buffer,
                &self.overlay_runs,
            )]);
        for (layer, buffer, runs) in strokes {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("compose mask"),
                color_attachments: &[Some(clear(&targets.mask_layers[layer]))],
                ..Default::default()
            });
            within(&mut pass);
            if !runs.is_empty() {
                pass.set_bind_group(0, &self.common, &[]);
                pass.set_vertex_buffer(0, buffer.slice(..));
            }
            // In the order painted: a later stroke changes what an earlier
            // one left.
            for (blend, first_segment, count) in runs {
                pass.set_pipeline(&self.stroke_pipelines[*blend]);
                pass.draw(0..4, *first_segment..first_segment + count);
            }
        }
        let draw_tiles = |pass: &mut wgpu::RenderPass| {
            pass.set_vertex_buffer(0, self.tile_instances.slice(..));
            for (index, group) in tiles.iter().enumerate() {
                pass.set_bind_group(1, *group, &[]);
                pass.draw(0..4, index as u32..index as u32 + 1);
            }
        };
        if !scene.healed.is_empty() {
            let attachments: Vec<_> = targets
                .healed_layers
                .iter()
                .map(|view| Some(clear(view)))
                .collect();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("compose healed layers"),
                color_attachments: &attachments,
                ..Default::default()
            });
            within(&mut pass);
            pass.set_pipeline(&self.healed_pipeline);
            pass.set_bind_group(0, &self.common, &[]);
            draw_tiles(&mut pass);
        }
        if scene.computed.iter().any(PackedMask::is_drawn_first) {
            {
                let attachments: Vec<_> = targets.smoothed[0]
                    .iter()
                    .map(|view| Some(clear(view)))
                    .collect();
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("compose computed masks"),
                    color_attachments: &attachments,
                    ..Default::default()
                });
                within_smoothed(&mut pass);
                pass.set_pipeline(&self.smoothed_pipeline);
                pass.set_bind_group(0, &self.common, &[]);
                draw_tiles(&mut pass);
            }
            // Each pass reads the set the pass before it filled. Four
            // passes that grow leave the masks in the first set, where the
            // blur reads them and leaves them.
            let grown = scene.computed.iter().any(|mask| mask.grow != 0.0);
            let smoothed = scene.computed.iter().any(|mask| mask.smoothing > 0.0);
            let passes = self
                .grow_pipelines
                .iter()
                .filter(|_| grown)
                .chain(self.blur_pipelines.iter().filter(|_| smoothed));
            for (blur, pipeline) in passes.enumerate().map(|(at, pass)| (at % 2, pass)) {
                let attachments: Vec<_> = targets.smoothed[1 - blur]
                    .iter()
                    .map(|view| Some(clear(view)))
                    .collect();
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("compose mask grow or blur"),
                    color_attachments: &attachments,
                    ..Default::default()
                });
                within_smoothed(&mut pass);
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.common, &[]);
                pass.set_bind_group(1, &targets.smoothed_sources[blur], &[]);
                pass.draw(0..3, 0..1);
            }
        }
        let local = (!scene.local.is_empty()).then(|| {
            let mut kept = targets.local.lock().expect("the local targets");
            let needed = scene.local.len() as u32;
            match kept.as_ref() {
                Some(local) if local.layers >= needed => local.clone(),
                _ => {
                    let made = std::sync::Arc::new(self.local_targets(
                        targets.width,
                        targets.height,
                        needed,
                    ));
                    *kept = Some(made.clone());
                    made
                }
            }
        });
        // A pass reads the globals as they are at the next submit, so the
        // passes so far go first whenever a pass needs them changed.
        let set = |encoder: &mut wgpu::CommandEncoder, offset: usize, bytes: &[u8]| {
            let done = std::mem::replace(
                encoder,
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default()),
            );
            self.queue.submit([done.finish()]);
            self.queue.write_buffer(&self.globals, offset as u64, bytes);
        };
        let counts = |finish_end: usize, first: usize| {
            [
                scene.layers.len() as f32,
                finish_end as f32,
                scene.heals.len() as f32,
                first as f32,
            ]
        };
        // The layers, in stages that end at each step in the stack that
        // reads neighbors: the step reads what the layers beneath it made,
        // into the staged picture the next stage starts from.
        let mut first_layer = 0;
        // Where the stage starts: inside how many groups, kept and flattened.
        // A batch after the first starts where the one before it ended.
        let mut start = scene.carried.unwrap_or_default();
        let carried = scene.carried.is_some();
        // Whether the passes set which layers they draw and what they write:
        // with stages, or when batches hand their picture on.
        let staging = !scene.stages.is_empty() || carried || !last;
        for stage in scene.stages.iter().map(Some).chain([None]) {
            let end = stage.map_or(scene.layers.len(), |stage| stage.layer);
            // The layers of the stage into `target`, writing `output`: the
            // picture, what is beneath a group, or the step's cover.
            let layers_pass =
                |encoder: &mut wgpu::CommandEncoder, output: usize, target: &wgpu::TextureView| {
                    if staging {
                        let range = [
                            first_layer as f32,
                            end as f32,
                            f32::from(first_layer > 0 || carried),
                            0.0,
                        ];
                        let outputs = [output as f32, start.0 as f32, start.1 as f32, 0.0];
                        let mut bytes = Vec::with_capacity(32);
                        bytes.extend_from_slice(bytemuck::bytes_of(&range));
                        bytes.extend_from_slice(bytemuck::bytes_of(&outputs));
                        set(encoder, std::mem::offset_of!(Globals, stage), &bytes);
                    }
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("compose layers"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: target,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        ..Default::default()
                    });
                    within(&mut pass);
                    pass.set_pipeline(&self.tile_pipeline);
                    pass.set_bind_group(0, &self.common, &[]);
                    pass.set_bind_group(2, &targets.layer_masks, &[]);
                    draw_tiles(&mut pass);
                };
            layers_pass(encoder, 0, &targets.combined);
            let Some(stage) = stage else {
                if !last {
                    // The next batch starts from this one's picture, and
                    // from what is beneath each group still open.
                    let (open, _) = scene.carry_out;
                    for level in 0..open {
                        layers_pass(encoder, level + 1, &targets.combined_beneath_layers[level]);
                    }
                    if open > 0 {
                        encoder.copy_texture_to_texture(
                            targets.combined_beneath.as_image_copy(),
                            targets.staged_beneath.as_image_copy(),
                            wgpu::Extent3d {
                                depth_or_array_layers: open as u32,
                                ..targets.combined_beneath.size()
                            },
                        );
                    }
                    encoder.copy_texture_to_texture(
                        targets.combined_texture.as_image_copy(),
                        targets.staged_texture.as_image_copy(),
                        targets.combined_texture.size(),
                    );
                    return;
                }
                break;
            };
            // What is beneath each group the step is in, and its cover,
            // each by a pass of its own: one pass may write only so many
            // bytes a pixel.
            for level in 0..stage.depth {
                layers_pass(encoder, level + 1, &targets.combined_beneath_layers[level]);
            }
            layers_pass(
                encoder,
                crate::picture::MAX_GROUP_DEPTH + 1,
                &targets.step_cover,
            );
            if stage.depth > 0 {
                encoder.copy_texture_to_texture(
                    targets.combined_beneath.as_image_copy(),
                    targets.staged_beneath.as_image_copy(),
                    wgpu::Extent3d {
                        depth_or_array_layers: stage.depth as u32,
                        ..targets.combined_beneath.size()
                    },
                );
            }
            start = (stage.depth, stage.flattened);
            // The step alone: the Finish steps from it to it.
            set(
                encoder,
                std::mem::offset_of!(Globals, counts),
                bytemuck::bytes_of(&counts(stage.step + 1, stage.step)),
            );
            if let Some(local) = &local {
                for (layer, step) in scene.local.iter().enumerate() {
                    if *step == stage.step {
                        self.measure_local(
                            encoder,
                            targets,
                            local,
                            (layer, *step),
                            scene.local_windows[layer],
                            (rect, scissor),
                        );
                    }
                }
            }
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("compose step in the stack"),
                    color_attachments: &[Some(clear(&targets.staged))],
                    ..Default::default()
                });
                within(&mut pass);
                pass.set_pipeline(&self.step_pipeline);
                pass.set_bind_group(0, &self.common, &[]);
                pass.set_bind_group(1, &targets.finish_inputs, &[]);
                pass.set_bind_group(
                    2,
                    local
                        .as_ref()
                        .map_or(&self.no_local, |local| &local.finish_inputs),
                    &[],
                );
                pass.draw(0..3, 0..1);
            }
            first_layer = end + 1;
        }
        if !scene.stages.is_empty() {
            set(
                encoder,
                std::mem::offset_of!(Globals, counts),
                bytemuck::bytes_of(&counts(scene.finish_count, 0)),
            );
        }
        // The local passes of the Finish steps: the measurements of the
        // picture before the local Tone step, then their means over the
        // local window and over the detail window, each across then down.
        if let Some(local) = &local {
            for (layer, step) in scene.local.iter().enumerate() {
                if *step < scene.finish_count {
                    self.measure_local(
                        encoder,
                        targets,
                        local,
                        (layer, *step),
                        scene.local_windows[layer],
                        (rect, scissor),
                    );
                }
            }
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("compose finish"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.finished_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if first {
                        wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        within(&mut pass);
        pass.set_pipeline(&self.finish_pipeline);
        pass.set_bind_group(0, &self.common, &[]);
        pass.set_bind_group(1, &targets.finish_inputs, &[]);
        pass.set_bind_group(
            2,
            local
                .as_ref()
                .map_or(&self.no_local, |local| &local.finish_inputs),
            &[],
        );
        pass.draw(0..3, 0..1);
    }
}

/// A local window's half-width in drawn pixels, at `zoom` drawn pixels per
/// picture pixel.
fn drawn_window(radius: usize, zoom: f64) -> f32 {
    (radius as f64 * zoom).round().min(MAX_WINDOW_RADIUS) as f32
}

/// The part of the targets a local window reads: the scissor, within the
/// viewport, within the picture the tiles draw, so a window never counts
/// pixels outside the picture or pixels this draw does not fill.
fn picture_area(
    tiles: &[TileDraw<'_>],
    view: GpuView,
    rect: [u32; 4],
    scissor: [u32; 4],
) -> [u32; 4] {
    let mut low = [scissor[0].max(rect[0]), scissor[1].max(rect[1])];
    let mut high = [
        (scissor[0] + scissor[2]).min(rect[0] + rect[2]),
        (scissor[1] + scissor[3]).min(rect[1] + rect[3]),
    ];
    if let Some(drawn) = tiles.iter().map(|tile| tile.rect).reduce(|a, b| {
        [
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[2].max(b[2]),
            a[3].max(b[3]),
        ]
    }) {
        // Picture pixels to target pixels: the view's center is at the
        // viewport's middle.
        let to_target = |value: f32, axis: usize| {
            f64::from(rect[axis])
                + f64::from(rect[axis + 2]) / 2.0
                + (f64::from(value) - view.center[axis]) * view.zoom
        };
        for axis in 0..2 {
            let start = to_target(drawn[axis], axis).floor().max(0.0) as u32;
            let end = to_target(drawn[axis + 2], axis).ceil().max(0.0) as u32;
            low[axis] = low[axis].max(start);
            high[axis] = high[axis].min(end);
        }
    }
    [
        low[0],
        low[1],
        high[0].saturating_sub(low[0]).max(1),
        high[1].saturating_sub(low[1]).max(1),
    ]
}

/// Copies a single texture into one layer of an array of its size.
fn copy_into_layer(
    encoder: &mut wgpu::CommandEncoder,
    from: &wgpu::Texture,
    into: &wgpu::Texture,
    layer: u32,
) {
    encoder.copy_texture_to_texture(
        from.as_image_copy(),
        wgpu::TexelCopyTextureInfo {
            texture: into,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            aspect: wgpu::TextureAspect::All,
        },
        from.size(),
    );
}

/// Finish's bind group of the local passes' measurements and means.
fn local_finish_inputs(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    views: [&wgpu::TextureView; 3],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = views
        .iter()
        .enumerate()
        .map(|(index, view)| wgpu::BindGroupEntry {
            binding: index as u32 + 1,
            resource: wgpu::BindingResource::TextureView(view),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("compose local finish inputs"),
        layout,
        entries: &entries,
    })
}

/// A rectangle kept inside targets of `size`.
fn within(rect: [u32; 4], size: (u32, u32)) -> [u32; 4] {
    let x = rect[0].min(size.0.saturating_sub(1));
    let y = rect[1].min(size.1.saturating_sub(1));
    [
        x,
        y,
        rect[2].clamp(1, size.0 - x),
        rect[3].clamp(1, size.1 - y),
    ]
}

#[cfg(test)]
mod tests {
    use super::{FINISH_SHADER, LAYERS_SHADER, MAX_LAYERED, place_maps, shader_source};
    use seiza_stretch::LayeredMaps;
    use std::sync::Arc;

    fn maps() -> Arc<LayeredMaps> {
        Arc::new(LayeredMaps {
            width: 1,
            height: 1,
            core: vec![0.5],
            ..LayeredMaps::default()
        })
    }

    /// Maps are copied to the GPU once, however many draws read them, and
    /// two scenes drawn in turn do not displace each other's.
    #[test]
    fn maps_already_on_the_gpu_are_not_copied_again() {
        let (a, b, c) = (maps(), maps(), maps());
        let mut slots = Vec::new();
        assert_eq!(
            place_maps(&mut slots, &[&a, &b], 1),
            (vec![0, 1], vec![0, 1])
        );
        assert_eq!(place_maps(&mut slots, &[&b, &c], 2), (vec![1, 2], vec![1]));
        assert_eq!(place_maps(&mut slots, &[&a, &b], 3), (vec![0, 1], vec![]));
        assert_eq!(place_maps(&mut slots, &[&b, &c], 4), (vec![1, 2], vec![]));
        // Maps two stretches share are copied once, and maps with no
        // pixels not at all.
        let none = Arc::new(LayeredMaps::default());
        let d = maps();
        assert_eq!(
            place_maps(&mut slots, &[&d, &none, &d], 5),
            (vec![3, 0, 3], vec![0])
        );
    }

    /// Maps no picture reads any more give up their layer first, then the
    /// maps drawn longest ago. A layer the draw itself reads is kept.
    #[test]
    fn new_maps_take_the_layer_of_maps_out_of_use() {
        let kept: Vec<_> = (0..MAX_LAYERED).map(|_| maps()).collect();
        let mut slots = Vec::new();
        place_maps(&mut slots, &kept.iter().collect::<Vec<_>>(), 1);
        place_maps(&mut slots, &kept[2..].iter().collect::<Vec<_>>(), 2);
        // Layers 0 and 1 were used longest ago, and the draw reads 0.
        let new = maps();
        assert_eq!(
            place_maps(&mut slots, &[&new, &kept[0]], 3),
            (vec![1, 0], vec![0])
        );
        let mut kept = kept;
        drop(kept.remove(5));
        let newer = maps();
        assert_eq!(place_maps(&mut slots, &[&newer], 4), (vec![5], vec![0]));
    }

    /// Every shader parses and validates, so a mistake in one is found by
    /// the tests rather than when a canvas starts.
    #[test]
    fn every_shader_compiles() {
        for (label, body) in [("layers", LAYERS_SHADER), ("finish", FINISH_SHADER)] {
            let source = shader_source(body);
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("{label}: {}", error.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{label}: {error:?}"));
        }
    }
}
