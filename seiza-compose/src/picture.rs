//! The description of a color picture that [`crate::render`] renders.
//!
//! A [`Picture`] lists layers, bottom first, each showing one of the
//! picture's inputs through its own [`Transfer`], in a color, blended over
//! the layers beneath. Masks limit where a layer applies, heals copy pixels
//! from elsewhere, and [`FinishStep`]s change the combined picture. The
//! `combine_*` functions build pictures of this kind; a host with a document
//! of its own, such as PSF Studio, builds its own.
//!
//! A painted mask is a list of [`MaskPart`]s drawn in order: brush strokes
//! ([`Segment`]), [`LinearGradient`]s and [`RadialGradient`]s. Each part
//! changes the mask by its [`SegmentBlend`], so a gradient adds to, takes
//! away from or intersects what the parts before it painted.

use seiza_stretch::{
    HdrTail, LayeredMaps, ResolvedCore, ResolvedCurve, ResolvedLayered, ResolvedSampleDomain,
    StretchPlan,
};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

/// One stage of a [`Transfer`].
#[derive(Clone, Debug, PartialEq)]
pub enum TransferStage {
    /// Multiplies the sample.
    Scale(f32),
    /// Keeps the sample within `low` to `high`.
    Clamp { low: f32, high: f32 },
    /// Maps `black` to 0 and `black + 1 / reciprocal_range` to 1, and keeps
    /// the result within 0 to 1: percentile normalization, as
    /// [`crate::ColorNormalization::Percentile`] resolves it.
    Normalize { black: f32, reciprocal_range: f32 },
    /// Seiza's mapping of physical samples onto the unit range a stretch
    /// works on.
    Domain(ResolvedSampleDomain),
    /// One of Seiza's resolved stretch curves.
    Curve(ResolvedCurve),
    /// A resolved curve over 0 to 1, with values above SDR white passing as
    /// they are: a stretch after an HDR one shapes the range up to white
    /// and keeps the headroom, where [`Self::Curve`] would clip it.
    BelowWhite(ResolvedCurve),
    /// A resolved curve continued into an HDR picture's headroom above its
    /// knee: values above 1 are on the extended sRGB curve, up to the
    /// tail's peak.
    TailedCurve { curve: ResolvedCurve, tail: HdrTail },
    /// A narrowband channel matched to H-alpha, as
    /// [`crate::balance_narrowband`] resolves it: above `background`, the
    /// midtones curve of `midtone` over the range from there to 1; below,
    /// the sample as it is.
    Balance { background: f32, midtone: f32 },
    /// Seiza's layered stretch of the sample, read as luminance: its curve,
    /// with the core compression, HDR tail and contrast recovery its maps
    /// call for. It reads the maps at the sample's place in the picture.
    Layered(LayeredStage),
    /// Core compression before a stretch: the sample brought toward the
    /// background by the blurred log of the image at its place, so any
    /// stretch after it sees a bright core's broad glow lowered. A transfer
    /// has at most one stage that reads maps: this or [`Self::Layered`].
    Core(CoreStage),
    /// A resolved curve of a luminance that another input holds, with the
    /// sample scaled as that luminance was: red, green and blue stretched
    /// together, each keeping its share of the pixel's light. The shader
    /// draws it past the row of the stages before it, as it draws
    /// [`Self::Layered`]; a transfer has at most one stage of the three.
    LuminanceCurve(LuminanceCurveStage),
}

/// A plain curve as a transfer stage for color channels stretched
/// together: the curve maps the pixel's luminance, which another input
/// holds, and the channel's sample is scaled as the luminance was. A pixel
/// keeps its color through the stretch. Each channel mapped by the curve
/// itself comes out nearer the others the brighter the pixel is, which
/// draws a bright colored star nearly white.
///
/// The channel is measured from the curve's black, and its scale is held
/// as [`ResolvedLayered::colour_channel`] holds a layered stretch's: a
/// pixel whose luminance is within one `noise` of the black divides by
/// that noise, and a channel that would pass the stage's peak is held
/// there.
#[derive(Clone, Debug, PartialEq)]
pub struct LuminanceCurveStage {
    pub curve: ResolvedCurve,
    /// The HDR tail the curve continues with above its knee, if any.
    pub tail: Option<HdrTail>,
    /// The input that holds the luminance.
    pub luminance: usize,
    /// What a sample of the luminance input is multiplied by to be on the
    /// curve's range, where the stages before this one left the channel's
    /// sample.
    pub scale: f32,
    /// One sigma of the luminance's noise, on the curve's range.
    pub noise: f32,
    /// The input that holds the plain mean of red, green and blue, as the
    /// luminance is held: where it is given, a channel follows it in the
    /// sky instead of the luminance ([`seiza_stretch::sky_guide`]), so
    /// noise there stays neutral. `None` follows the luminance everywhere.
    pub average: Option<usize>,
    /// The sky's median luminance, on the curve's range, which the sky is
    /// told by.
    pub median: f32,
    black: f32,
}

impl LuminanceCurveStage {
    /// The stage of `curve` for a channel whose pixel's luminance is in
    /// input `luminance`, already on the curve's range.
    pub fn new(curve: ResolvedCurve, luminance: usize) -> Self {
        Self {
            curve,
            tail: None,
            luminance,
            scale: 1.0,
            noise: 0.0,
            average: None,
            median: 0.0,
            black: curve.black() as f32,
        }
    }

    /// The stage with `tail` continuing its curve above the tail's knee.
    pub fn with_tail(self, tail: Option<HdrTail>) -> Self {
        Self { tail, ..self }
    }

    /// The stage reading its luminance input multiplied by `scale`, with
    /// `noise` as one sigma of the luminance's noise after that.
    pub fn reading(self, scale: f32, noise: f32) -> Self {
        Self {
            scale,
            noise: noise.max(0.0),
            ..self
        }
    }

    /// The stage reading the mean of red, green and blue from input
    /// `average` in the sky, whose median luminance on the curve's range is
    /// `median`; see [`Self::average`].
    pub fn with_average(self, average: Option<usize>, median: f32) -> Self {
        Self {
            average,
            median,
            ..self
        }
    }

    /// The curve's black, which a channel and the luminance are measured
    /// from.
    pub fn black(&self) -> f32 {
        self.black
    }

    /// The brightest value the stage gives.
    pub fn peak(&self) -> f32 {
        self.tail.as_ref().map_or(1.0, HdrTail::peak)
    }

    /// The curve, with the stage's tail, of a value on the curve's range.
    pub fn stretch(&self, curve: &seiza_stretch::PreparedCurve, value: f32) -> f32 {
        match &self.tail {
            Some(tail) => tail.map_prepared(curve, value),
            None => curve.map(value),
        }
    }

    /// The stage of a channel's sample, with the values of its guide
    /// inputs at the pixel; with no luminance, of a sample alone, which is
    /// mapped by the curve itself.
    pub fn map(&self, value: f32, guides: Guides) -> f32 {
        self.map_prepared(&self.curve.prepared(1), value, guides)
    }

    /// [`Self::map`] with the stage's curve already prepared.
    pub fn map_prepared(
        &self,
        curve: &seiza_stretch::PreparedCurve,
        value: f32,
        guides: Guides,
    ) -> f32 {
        let peak = f64::from(self.peak());
        let Some(luminance) = guides.luminance else {
            return f64::from(self.stretch(curve, value)).clamp(0.0, peak) as f32;
        };
        let read = match guides.average {
            Some(average) => seiza_stretch::sky_guide(
                luminance * self.scale,
                average * self.scale,
                f64::from(self.median),
                f64::from(self.noise),
            ),
            None => luminance * self.scale,
        };
        let stretched = f64::from(self.stretch(curve, read));
        let black = f64::from(self.black);
        let range = (1.0 - black).max(f64::from(f32::EPSILON));
        let above = |value: f32| ((f64::from(value) - black) / range).max(0.0);
        let base = above(read);
        if !base.is_finite() || base <= COLOR_EPSILON {
            return stretched.clamp(0.0, peak) as f32;
        }
        let floor = f64::from(self.noise) / range;
        let ratio = 1.0 + (above(value) - base) / base.max(floor);
        (ratio.max(0.0) * stretched).clamp(0.0, peak) as f32
    }
}

/// The least luminance above the black whose color a
/// [`LuminanceCurveStage`] follows, as a layered stretch's.
const COLOR_EPSILON: f64 = 1.0e-6;

/// Core compression as a transfer stage: the resolved compression and the
/// blurred log it reads, measured from the whole picture by
/// [`ResolvedCore::measure`].
#[derive(Clone, Debug, PartialEq)]
pub struct CoreStage {
    pub core: ResolvedCore,
    pub maps: Arc<LayeredMaps>,
}

impl CoreStage {
    pub fn new(core: ResolvedCore, maps: Arc<LayeredMaps>) -> Self {
        Self { core, maps }
    }

    /// A sample at picture pixel `(x, y)` compressed; with no place, a
    /// sample alone, which reads no map and stays as it is.
    pub fn map(&self, value: f32, at: Option<(usize, usize)>) -> f32 {
        let base = at.and_then(|(x, y)| self.maps.sample(x, y).core);
        self.core.compress(value, base)
    }
}

/// A layered stretch as a transfer stage: the resolved stretch, its maps
/// measured from the whole picture, and the HDR tail they give it.
#[derive(Clone, Debug, PartialEq)]
pub struct LayeredStage {
    pub layered: ResolvedLayered,
    pub maps: Arc<LayeredMaps>,
    /// The input that holds the luminance the stretch reads, as the stretch
    /// reads it (0 to 1 over its range): for red, green and blue stretched
    /// together, so each channel follows their luminance. `None` reads the
    /// sample itself as luminance.
    pub luminance: Option<usize>,
    /// The input that holds that luminance blurred by
    /// `seiza_stretch::fine_luminance`, for star-core compression. `None`
    /// compresses no star cores.
    pub fine: Option<usize>,
    /// The input that holds the plain mean of red, green and blue, as the
    /// luminance is held: where it is given, a channel reads it in the sky
    /// instead of the luminance
    /// ([`ResolvedLayered::channel_guide`](seiza_stretch::ResolvedLayered::channel_guide)),
    /// so noise there stays neutral. `None` reads the luminance everywhere.
    pub average: Option<usize>,
    tail: Option<HdrTail>,
}

impl LayeredStage {
    /// The stage of `layered` with `maps`, measured by
    /// [`ResolvedLayered::measure`] from the whole picture.
    pub fn new(layered: ResolvedLayered, maps: Arc<LayeredMaps>) -> Self {
        let tail = layered.tail(&maps);
        Self {
            layered,
            maps,
            luminance: None,
            fine: None,
            average: None,
            tail,
        }
    }

    /// The stage reading its luminance from input `luminance`, and the
    /// star-core compression's blur of it from input `fine`.
    pub fn with_guides(self, luminance: Option<usize>, fine: Option<usize>) -> Self {
        Self {
            luminance,
            fine,
            ..self
        }
    }

    /// The stage reading the mean of red, green and blue from input
    /// `average` in the sky; see [`Self::average`].
    pub fn with_average(self, average: Option<usize>) -> Self {
        Self { average, ..self }
    }

    /// The HDR tail the stage continues its curve with, if any.
    pub fn tail(&self) -> Option<&HdrTail> {
        self.tail.as_ref()
    }

    /// The brightest value the stage gives.
    pub fn peak(&self) -> f32 {
        self.layered.peak(self.tail.as_ref())
    }

    /// The stage of a sample at picture pixel `(x, y)`, with the values of
    /// its guide inputs there; with no place, of a sample alone, which
    /// reads no maps.
    pub fn map(&self, value: f32, at: Option<(usize, usize)>, guides: Guides) -> f32 {
        let sample = at.map_or_else(Default::default, |(x, y)| self.maps.sample(x, y));
        let own = guides.luminance.unwrap_or(value);
        // A channel reads the mean of red, green and blue in the sky, and
        // their luminance above it.
        let read = match (guides.luminance, guides.average) {
            (Some(luminance), Some(average)) => self.layered.channel_guide(luminance, average),
            _ => own,
        };
        let mut stretched = self
            .layered
            .stretch_luminance(read, sample, self.tail.as_ref());
        if let Some(fine) = guides.fine {
            // A star's core stands above the fine blur of the luminance.
            stretched = self.layered.star_cores(stretched, own, fine);
        }
        let peak = f64::from(self.peak());
        let stretched = self.layered.sky_floor(stretched, peak);
        let out = match guides.luminance {
            Some(_) => self.layered.colour_channel(value, read, stretched, peak),
            None => stretched.clamp(0.0, peak),
        };
        out as f32
    }
}

/// The values of a layered stage's guide inputs, or a curve of a
/// luminance's, at one pixel; see the fields of the same names of
/// [`LayeredStage`] and [`LuminanceCurveStage`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Guides {
    pub luminance: Option<f32>,
    pub fine: Option<f32>,
    pub average: Option<f32>,
}

/// How an input's samples become a layer's values: its stages, in order. No
/// stage leaves the samples as they are.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Transfer {
    pub stages: Vec<TransferStage>,
}

impl Transfer {
    /// The transfer that leaves samples as they are.
    pub fn identity() -> Self {
        Self::default()
    }

    /// A transfer of these stages.
    pub fn of(stages: impl IntoIterator<Item = TransferStage>) -> Self {
        Self {
            stages: stages.into_iter().collect(),
        }
    }

    /// Applies the transfer to every sample of `samples`. A non-finite
    /// sample stays non-finite. A layered stage reads no maps, as for a
    /// sample alone, and a curve of a luminance maps the sample itself;
    /// [`Self::apply_at`] gives the samples their places, and
    /// [`Self::apply_guided`] the other inputs.
    pub fn apply(&self, samples: &mut [f32]) {
        self.apply_placed(samples, None, &|_| None);
    }

    /// Applies the transfer to `samples`, the rows of a rectangle `width`
    /// samples wide whose first sample is at picture pixel `origin`; a place
    /// outside the picture reads the maps at its nearest edge.
    pub fn apply_at(&self, samples: &mut [f32], origin: [i64; 2], width: usize) {
        self.apply_placed(samples, Some((origin, width)), &|_| None);
    }

    /// [`Self::apply_at`], with `planes` giving another input's samples
    /// over the same rectangle, for the guides of a layered stage or a
    /// curve of a luminance.
    pub fn apply_guided<'a>(
        &self,
        samples: &mut [f32],
        origin: [i64; 2],
        width: usize,
        planes: &dyn Fn(usize) -> Option<&'a [f32]>,
    ) {
        self.apply_placed(samples, Some((origin, width)), planes);
    }

    /// The inputs a layered stage or a curve of a luminance reads besides
    /// the sample.
    pub fn guides(&self) -> impl Iterator<Item = usize> + '_ {
        self.stages
            .iter()
            .flat_map(|stage| match stage {
                TransferStage::Layered(stage) => [stage.luminance, stage.fine, stage.average],
                TransferStage::LuminanceCurve(stage) => {
                    [Some(stage.luminance), None, stage.average]
                }
                _ => [None, None, None],
            })
            .flatten()
    }

    fn apply_placed<'a>(
        &self,
        samples: &mut [f32],
        placed: Option<([i64; 2], usize)>,
        planes: &dyn Fn(usize) -> Option<&'a [f32]>,
    ) {
        for stage in &self.stages {
            match stage {
                TransferStage::Scale(factor) => {
                    samples.iter_mut().for_each(|sample| *sample *= factor)
                }
                TransferStage::Clamp { low, high } => samples.iter_mut().for_each(|sample| {
                    if sample.is_finite() {
                        *sample = sample.clamp(*low, *high);
                    }
                }),
                TransferStage::Normalize {
                    black,
                    reciprocal_range,
                } => samples.iter_mut().for_each(|sample| {
                    if sample.is_finite() {
                        *sample = ((*sample - black) * reciprocal_range).clamp(0.0, 1.0);
                    }
                }),
                TransferStage::Domain(domain) => {
                    // A mono plane cannot be refused for its channel count.
                    let _ = domain.apply_in_place(samples, 1);
                }
                TransferStage::Curve(curve) => {
                    let curve = curve.prepared(samples.len());
                    samples.iter_mut().for_each(|sample| {
                        if sample.is_finite() {
                            *sample = curve.map(*sample);
                        }
                    })
                }
                TransferStage::BelowWhite(curve) => {
                    let curve = curve.prepared(samples.len());
                    samples.iter_mut().for_each(|sample| {
                        if sample.is_finite() && *sample <= 1.0 {
                            *sample = curve.map(*sample);
                        }
                    })
                }
                TransferStage::Balance {
                    background,
                    midtone,
                } => samples.iter_mut().for_each(|sample| {
                    if sample.is_finite() && *sample > *background {
                        let range = (1.0 - background).max(f32::MIN_POSITIVE);
                        let along = f64::from(((*sample - background) / range).min(1.0));
                        *sample = background
                            + range
                                * seiza_stretch::midtones_transfer_function(
                                    f64::from(*midtone),
                                    along,
                                ) as f32;
                    }
                }),
                TransferStage::TailedCurve { curve, tail } => {
                    let curve = curve.prepared(samples.len());
                    samples.iter_mut().for_each(|sample| {
                        if sample.is_finite() {
                            *sample = tail.map_prepared(&curve, *sample);
                        }
                    })
                }
                TransferStage::Core(stage) => {
                    for (index, sample) in samples.iter_mut().enumerate() {
                        if !sample.is_finite() {
                            continue;
                        }
                        let at = placed.map(|([x, y], width)| {
                            (
                                (x + (index % width.max(1)) as i64).max(0) as usize,
                                (y + (index / width.max(1)) as i64).max(0) as usize,
                            )
                        });
                        *sample = stage.map(*sample, at);
                    }
                }
                TransferStage::Layered(stage) => {
                    let luminance = stage.luminance.and_then(planes);
                    let fine = stage.fine.and_then(planes);
                    let average = stage.average.and_then(planes);
                    for (index, sample) in samples.iter_mut().enumerate() {
                        if !sample.is_finite() {
                            continue;
                        }
                        let at = placed.map(|([x, y], width)| {
                            (
                                (x + (index % width.max(1)) as i64).max(0) as usize,
                                (y + (index / width.max(1)) as i64).max(0) as usize,
                            )
                        });
                        let guide =
                            |plane: Option<&[f32]>| plane.and_then(|p| p.get(index).copied());
                        let guides = Guides {
                            luminance: guide(luminance),
                            fine: guide(fine),
                            average: guide(average),
                        };
                        *sample = stage.map(*sample, at, guides);
                    }
                }
                TransferStage::LuminanceCurve(stage) => {
                    let curve = stage.curve.prepared(samples.len());
                    let luminance = planes(stage.luminance);
                    let average = stage.average.and_then(planes);
                    for (index, sample) in samples.iter_mut().enumerate() {
                        if sample.is_finite() {
                            let guide =
                                |plane: Option<&[f32]>| plane.and_then(|p| p.get(index).copied());
                            let guides = Guides {
                                luminance: guide(luminance),
                                average: guide(average),
                                ..Guides::default()
                            };
                            *sample = stage.map_prepared(&curve, *sample, guides);
                        }
                    }
                }
            }
        }
    }

    /// The transfer of one sample.
    pub fn map(&self, sample: f32) -> f32 {
        let mut one = [sample];
        self.apply(&mut one);
        one[0]
    }
}

/// An input a layer or a computed mask reads: an input of the picture, with
/// a second input blended into it before the transfer, and how much of it.
#[derive(Clone, Debug, PartialEq)]
pub struct InputRead {
    pub input: usize,
    /// A second input and its share, from 0 to 1. A host uses it for a
    /// correction whose strength a person moves: the input uncorrected and
    /// corrected in full.
    pub blended: Option<(usize, f32)>,
    pub transfer: Transfer,
}

impl InputRead {
    /// `input` read through `transfer`, with nothing blended in.
    pub fn new(input: usize, transfer: Transfer) -> Self {
        Self {
            input,
            blended: None,
            transfer,
        }
    }
}

/// How a layer combines with the layers beneath it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Blend {
    #[default]
    Normal,
    /// `1 − (1 − a)(1 − b)`, over the range 0 to the picture's peak, so a
    /// layer screened over values above SDR white keeps them in order.
    Screen,
    Add,
    Multiply,
    Lighten,
    Darken,
    /// The layer's Rec. 709 luminance added to the colors beneath, less
    /// theirs: a display-space luminance swap.
    Luminance,
    /// Contrast from the layer: where the layer is above mid gray the
    /// picture brightens, and where it is below the picture darkens, each
    /// by a gentle curve (the W3C compositing formula). Mid gray changes
    /// nothing. It shapes the values up to SDR white and keeps what is
    /// above it.
    SoftLight,
    /// Multiply where the picture beneath is below mid gray and screen
    /// where it is above, which adds contrast. A mid-gray layer changes
    /// nothing, which is why a high-pass copy of a picture sharpens it
    /// under this blend. It shapes the values up to SDR white and keeps
    /// what is above it.
    Overlay,
}

/// The luminance a [`LayerKind::Luminance`] layer gives the picture beneath
/// it, keeping each pixel's chromaticity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LuminanceTarget {
    /// The input's samples, weighted by the layer's cover against the
    /// picture's own luminance: LRGB's replacement.
    Replace,
    /// The input plus `R + G + B`; with no input, `R + G + B` alone.
    Super,
}

/// What an adjustment layer does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Adjustment {
    /// Brightens or darkens by this many stops.
    Exposure(f32),
    /// A contrast curve, from -1 to 1. It shapes the values up to SDR white
    /// and keeps what is above it, so an HDR picture keeps its highlights.
    Curves(f32),
    /// Saturation; 1 leaves the color as it is.
    Saturation(f32),
    /// Takes green down toward the brighter of red and blue where it is
    /// above both, by this much from 0 to 1: the green excess a
    /// narrowband palette leaves, as `seiza_stacking::reduce_green_excess`
    /// takes it out.
    GreenReduction(f32),
    /// Raises the black point to this value, from 0 to under 1: a value
    /// at or beneath it becomes 0 and the values between it and SDR white
    /// spread over the whole range. What is above SDR white is kept. On a
    /// layer of its own it leaves only the layer's bright parts to blend.
    BlackPoint(f32),
}

/// What one entry in a picture's list of layers is.
#[derive(Clone, Debug, PartialEq)]
pub enum LayerKind {
    /// An input in a color. `curve` is the layer's own contrast curve, from
    /// -1 to 1, applied after the transfer.
    Input {
        read: InputRead,
        color: [f32; 3],
        curve: f32,
    },
    /// One color everywhere.
    Solid { color: [f32; 3] },
    /// The start of a group: the entries up to its end blend together on
    /// their own, starting from black. Groups nest up to
    /// [`MAX_GROUP_DEPTH`] deep; a group deeper than that is flattened, its
    /// members blending into the group around it.
    GroupBegin,
    /// The end of a group: the members' blend becomes one layer with this
    /// entry's opacity, blend and masks.
    GroupEnd,
    /// A change to what is beneath. With [`Layer::own`], to the layer or
    /// group just before it only, before it is blended.
    Adjustment(Adjustment),
    /// A new luminance for the picture beneath, with its chromaticity kept,
    /// as LRGB combines.
    Luminance {
        read: Option<InputRead>,
        target: LuminanceTarget,
    },
    /// What a Finish step does, here in the stack: to the group's members
    /// beneath it inside a group, and to every layer beneath it at the
    /// top. A step that reads neighboring pixels, such as a local Tone step
    /// or a heal, reads the picture beneath as the layers below it leave
    /// it. The layer's opacity and masks limit where it applies, as an
    /// adjustment's do; a heal's stroke is its mask.
    Step(FinishKind),
}

/// How deep groups nest. A group inside this many others is flattened.
///
/// A host whose documents nest one level less can draw a group of its own
/// around any layer, such as a tool's result over the layer it ran on.
pub const MAX_GROUP_DEPTH: usize = 5;

/// One layer of a picture.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub kind: LayerKind,
    /// From 0 to 1. A hidden layer has 0.
    pub opacity: f32,
    pub blend: Blend,
    /// A painted mask that limits the layer, as an index into
    /// [`Picture::masks`].
    pub mask: Option<usize>,
    /// The painted mask of the layer it is clipped to.
    pub clip: Option<usize>,
    /// A computed mask that limits the layer, as an index into
    /// [`Picture::computed`].
    pub computed: Option<usize>,
    /// For an adjustment: whether it changes only the layer or group just
    /// before it.
    pub own: bool,
    /// A mask by brightness that limits the layer: for a layer that shows an
    /// input, its own value; for an adjustment, a step in the stack or a
    /// group, the luminance of what it changes or of what the group made.
    /// A layer of one color everywhere ignores it.
    pub range: Option<RangeMask>,
}

impl Layer {
    /// A layer of this kind, fully opaque, blended normally, unmasked.
    pub fn new(kind: LayerKind) -> Self {
        Self {
            kind,
            opacity: 1.0,
            blend: Blend::Normal,
            mask: None,
            clip: None,
            computed: None,
            own: false,
            range: None,
        }
    }

    /// `read` in `color`, added to what is beneath.
    pub fn added(read: InputRead, color: [f32; 3]) -> Self {
        Self {
            blend: Blend::Add,
            ..Self::new(LayerKind::Input {
                read,
                color,
                curve: 0.0,
            })
        }
    }
}

/// A mask that selects pixels by brightness: fully between `low` and
/// `high`, fading to nothing over `feather` beyond each, linearly. With a
/// `feather` of 0 the edges are hard. `low` above `high` selects nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RangeMask {
    pub low: f32,
    pub high: f32,
    pub feather: f32,
}

impl RangeMask {
    /// The softest edge kept, so a hard edge is still a ramp and the CPU and
    /// GPU agree on it.
    pub const SHARPEST: f32 = 1.0e-6;

    /// How much of a layer or step applies to a pixel of this brightness,
    /// from 0 to 1. A value that is not a number selects nothing.
    pub fn weight(&self, value: f32) -> f32 {
        if !value.is_finite() {
            return 0.0;
        }
        let feather = self.feather.max(Self::SHARPEST);
        // Measured from the edges themselves, so a value on one is exact.
        let rise = (1.0 + (value - self.low) / feather).clamp(0.0, 1.0);
        let fall = (1.0 + (self.high - value) / feather).clamp(0.0, 1.0);
        rise * fall
    }

    /// The weight of an optional mask: 1 when there is none.
    pub fn weight_of(range: Option<RangeMask>, value: f32) -> f32 {
        range.map_or(1.0, |range| range.weight(value))
    }
}

/// A mask computed at each pixel from its inputs: the product of their
/// transferred samples, or a pixel math expression of them, kept within 0
/// to 1, shaped, grown or shrunk, smoothed, with painted strokes added or
/// taken away.
#[derive(Clone, Debug, PartialEq)]
pub struct ComputedMask {
    pub reads: Vec<InputRead>,
    /// A pixel math expression that is the mask before `reach`, in place
    /// of the product and `power_of_inverse`. Its inputs are `reads`, in
    /// the order of [`crate::pixel_math::Expression::inputs`]; a name with
    /// no read is 0. A value that is not a number is 0.
    pub expression: Option<std::sync::Arc<crate::pixel_math::Expression>>,
    /// Whether the product `p` becomes `p^(1-p)`, as Foraxx's blend factors
    /// are.
    pub power_of_inverse: bool,
    /// The power the shaped product is raised to. 1 leaves it as it is.
    pub reach: f32,
    /// How far the mask is grown before it is smoothed, in pixels: each
    /// pixel takes the greatest value within that radius. Below 0 the mask
    /// is shrunk by that much: each pixel takes the least. 0 leaves the
    /// mask as it is, and [`crate::grow::MOST_GROW`] either way is the
    /// most. See [`crate::grow`].
    pub grow: f32,
    /// The standard deviation, in pixels, of the Gaussian blur the mask is
    /// smoothed with before the strokes, weighted by where its inputs cover
    /// the picture and reflected at the picture's edge, as Foraxx's
    /// smoothing is. 0 is not smoothed.
    pub smoothing: f32,
    /// Painted strokes that set the mask to 1 under them.
    pub added: Option<usize>,
    /// Painted strokes that set the mask to 0 under them.
    pub removed: Option<usize>,
    /// Whether the mask is 1 minus all of the above.
    pub inverted: bool,
}

impl ComputedMask {
    /// The mask `expression` gives, with `reads` for its inputs in the
    /// order it names them.
    pub fn of_expression(
        expression: crate::pixel_math::Expression,
        reads: Vec<InputRead>,
        smoothing: f32,
    ) -> Self {
        Self {
            expression: Some(std::sync::Arc::new(expression)),
            power_of_inverse: false,
            ..Self::foraxx(reads, smoothing)
        }
    }

    /// The mask's value before `reach` at a pixel where its reads give
    /// `samples`. `work` is space for the expression.
    pub(crate) fn shaped(&self, samples: &[f32], work: &mut Vec<f32>) -> f32 {
        if let Some(expression) = &self.expression {
            let value = expression.value(samples, work);
            return if value.is_nan() {
                0.0
            } else {
                value.clamp(0.0, 1.0)
            };
        }
        let product = samples
            .iter()
            .fold(1.0_f32, |product, sample| product * sample)
            .clamp(0.0, 1.0);
        if self.power_of_inverse {
            product.powf(1.0 - product)
        } else {
            product
        }
    }

    /// The mask of `reads`, shaped as Foraxx shapes a blend factor.
    pub fn foraxx(reads: Vec<InputRead>, smoothing: f32) -> Self {
        Self {
            reads,
            expression: None,
            power_of_inverse: true,
            reach: 1.0,
            grow: 0.0,
            smoothing,
            added: None,
            removed: None,
            inverted: false,
        }
    }
}

/// How a segment or a gradient changes the mask it is painted on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentBlend {
    /// The mask moves toward `value` by the segment's coverage. Segments
    /// that overlap each move it again, so the segments of one stroke at
    /// less than full strength add up where they meet.
    #[default]
    Toward,
    /// The mask is raised to `value` where the segment covers in full, to
    /// `value` times the coverage at its soft edge, and lowered nowhere.
    /// Segments that overlap raise it once, so a stroke painted at half
    /// strength is half along its whole length.
    Raise,
    /// The mask is lowered to `value` where the segment covers in full,
    /// and raised nowhere: an eraser at part strength.
    Lower,
}

/// One segment of a brush stroke, in the picture's pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Segment {
    pub from: [f32; 2],
    pub to: [f32; 2],
    pub radius: f32,
    /// Where the stroke's edge starts to soften, as a share of `radius`.
    pub hardness: f32,
    /// The level the mask moves to: with [`SegmentBlend::Toward`], 1 adds
    /// to the mask and 0 takes away from it.
    pub value: f32,
    pub blend: SegmentBlend,
}

impl fmt::Display for SegmentBlend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Toward => "toward",
            Self::Raise => "raise",
            Self::Lower => "lower",
        })
    }
}

/// A word that is not one of [`SegmentBlend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownSegmentBlend(pub String);

impl fmt::Display for UnknownSegmentBlend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?} is not toward, raise or lower, the ways a part changes a mask",
            self.0
        )
    }
}

impl std::error::Error for UnknownSegmentBlend {}

impl FromStr for SegmentBlend {
    type Err = UnknownSegmentBlend;

    fn from_str(word: &str) -> Result<Self, Self::Err> {
        match word {
            "toward" => Ok(Self::Toward),
            "raise" => Ok(Self::Raise),
            "lower" => Ok(Self::Lower),
            other => Err(UnknownSegmentBlend(other.to_string())),
        }
    }
}

impl SegmentBlend {
    /// The mask's value after a part of this blend and `value`, where the
    /// part covers `coverage` of a pixel that held `mask`.
    pub fn painted(self, mask: f32, value: f32, coverage: f32) -> f32 {
        match self {
            SegmentBlend::Toward => mask * (1.0 - coverage) + value * coverage,
            SegmentBlend::Raise => mask.max(value * coverage),
            SegmentBlend::Lower => mask.min(1.0 - (1.0 - value) * coverage),
        }
    }
}

impl Segment {
    /// The mask's value after the segment, where it covers `coverage` of a
    /// pixel that held `mask`.
    pub fn painted(&self, mask: f32, coverage: f32) -> f32 {
        self.blend.painted(mask, self.value, coverage)
    }

    /// How much of the point `at` the segment covers, from 0 to 1: 1 within
    /// `radius * hardness` of the segment, falling to 0 at `radius`. A
    /// point is in the picture's pixels, with the pixel (x, y) centered on
    /// (x + 0.5, y + 0.5).
    pub fn coverage(&self, at: [f32; 2]) -> f32 {
        let radius = self.radius.max(0.0);
        if radius <= 0.0 {
            return 0.0;
        }
        let delta = [self.to[0] - self.from[0], self.to[1] - self.from[1]];
        let length_squared = (delta[0] * delta[0] + delta[1] * delta[1]).max(0.0001);
        let inner = radius * self.hardness.clamp(0.0, 1.0);
        let along = (((at[0] - self.from[0]) * delta[0] + (at[1] - self.from[1]) * delta[1])
            / length_squared)
            .clamp(0.0, 1.0);
        let nearest = [
            self.from[0] + delta[0] * along,
            self.from[1] + delta[1] * along,
        ];
        let distance = ((at[0] - nearest[0]).powi(2) + (at[1] - nearest[1]).powi(2)).sqrt();
        if distance >= radius {
            0.0
        } else if distance <= inner {
            1.0
        } else {
            1.0 - smoothstep(inner, radius, distance)
        }
    }
}

/// 0 at `edge0`, 1 at `edge1`, and a smooth S between them.
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How a gradient's coverage rises from 0 to 1 between its edges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GradientEasing {
    /// In proportion to the distance.
    #[default]
    Linear,
    /// Slowly at both edges and fastest halfway, `t² (3 − 2t)`: the shape
    /// of a brush stroke's soft edge.
    Smooth,
}

impl GradientEasing {
    /// The coverage at the share `along` of the way between the edges. A
    /// share outside 0 to 1 is held to it.
    pub fn ease(self, along: f32) -> f32 {
        let along = along.clamp(0.0, 1.0);
        match self {
            Self::Linear => along,
            Self::Smooth => along * along * (3.0 - 2.0 * along),
        }
    }
}

impl fmt::Display for GradientEasing {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Linear => "linear",
            Self::Smooth => "smooth",
        })
    }
}

/// A word that is not one of [`GradientEasing`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownGradientEasing(pub String);

impl fmt::Display for UnknownGradientEasing {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?} is neither linear nor smooth, the ways a gradient rises",
            self.0
        )
    }
}

impl std::error::Error for UnknownGradientEasing {}

impl FromStr for GradientEasing {
    type Err = UnknownGradientEasing;

    fn from_str(word: &str) -> Result<Self, Self::Err> {
        match word {
            "linear" => Ok(Self::Linear),
            "smooth" => Ok(Self::Smooth),
            other => Err(UnknownGradientEasing(other.to_string())),
        }
    }
}

/// A setting that a step or a mask part cannot be drawn with as given: it
/// is not a finite number, or it is outside its range. A render does not
/// fail on one: it holds the setting to its range, as `held` gives it. A
/// host checks settings a person or a file gives it with `checked`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SettingOutOfRange {
    /// The setting, as its control table or its field names it.
    pub setting: &'static str,
    pub value: f32,
    pub low: f32,
    pub high: f32,
}

impl SettingOutOfRange {
    /// `Ok` when `value` is a finite number from `low` to `high`.
    pub fn check(setting: &'static str, value: f32, low: f32, high: f32) -> Result<(), Self> {
        if value.is_finite() && value >= low && value <= high {
            Ok(())
        } else {
            Err(Self {
                setting,
                value,
                low,
                high,
            })
        }
    }
}

impl fmt::Display for SettingOutOfRange {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            setting,
            value,
            low,
            high,
        } = self;
        if !value.is_finite() {
            write!(
                formatter,
                "{setting} is {value}, which is not a finite number"
            )
        } else if low.is_finite() && high.is_finite() {
            write!(formatter, "{setting} is {value}, outside {low} to {high}")
        } else if low.is_finite() {
            write!(formatter, "{setting} is {value}, below {low}")
        } else {
            write!(formatter, "{setting} is {value}, above {high}")
        }
    }
}

impl std::error::Error for SettingOutOfRange {}

/// The shortest a gradient's length or radius is drawn, in pixels, so a
/// gradient whose points coincide is a hard edge and not a division by 0.
pub const SHORTEST_GRADIENT: f32 = 1.0e-3;

/// A linear gradient as a part of a painted mask: its coverage is 0 on the
/// line through `start`, 1 on the line through `end`, both at right angles
/// to the segment from `start` to `end`, and rises between them by
/// `easing`. Before the start line it is 0, and past the end line 1.
///
/// The points are in the picture's pixels, as a stroke's are, with the
/// pixel (x, y) centered on (x + 0.5, y + 0.5): a crop or a view of the
/// picture does not move them.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LinearGradient {
    pub start: [f32; 2],
    pub end: [f32; 2],
    pub easing: GradientEasing,
    /// The level the mask moves to where the gradient covers, as a
    /// segment's `value`.
    pub value: f32,
    pub blend: SegmentBlend,
}

impl Default for LinearGradient {
    /// A gradient that adds to the mask, with both points at the origin.
    fn default() -> Self {
        Self {
            start: [0.0; 2],
            end: [0.0; 2],
            easing: GradientEasing::Linear,
            value: 1.0,
            blend: SegmentBlend::Toward,
        }
    }
}

impl LinearGradient {
    /// A gradient from `start` to `end` that adds to the mask.
    pub fn new(start: [f32; 2], end: [f32; 2]) -> Self {
        Self {
            start,
            end,
            ..Self::default()
        }
    }

    /// Where `at` is between the start line and the end line: 0 on the
    /// start line, 1 on the end line, less before the first and more past
    /// the second. A host finds which line a pointer is near with it.
    pub fn along(&self, at: [f32; 2]) -> f32 {
        let delta = [self.end[0] - self.start[0], self.end[1] - self.start[1]];
        let length_squared =
            (delta[0] * delta[0] + delta[1] * delta[1]).max(SHORTEST_GRADIENT * SHORTEST_GRADIENT);
        ((at[0] - self.start[0]) * delta[0] + (at[1] - self.start[1]) * delta[1]) / length_squared
    }

    /// How much of the point `at` the gradient covers, from 0 to 1.
    pub fn coverage(&self, at: [f32; 2]) -> f32 {
        self.easing.ease(self.along(at))
    }

    /// The gradient that covers what this one does not: its points
    /// exchanged. Its coverage is 1 minus this one's.
    pub fn inverted(self) -> Self {
        Self {
            start: self.end,
            end: self.start,
            ..self
        }
    }

    /// The gradient's length in pixels.
    pub fn length(&self) -> f32 {
        (self.end[0] - self.start[0]).hypot(self.end[1] - self.start[1])
    }

    /// The two ends of the start line and of the end line, each `reach`
    /// pixels either side of its point: what a host draws as the
    /// gradient's guides. With points that coincide, the lines run along
    /// the x axis.
    pub fn lines(&self, reach: f32) -> [[[f32; 2]; 2]; 2] {
        let length = self.length();
        let across = if length > SHORTEST_GRADIENT {
            [
                -(self.end[1] - self.start[1]) / length,
                (self.end[0] - self.start[0]) / length,
            ]
        } else {
            [1.0, 0.0]
        };
        [self.start, self.end].map(|point| {
            [
                [point[0] - across[0] * reach, point[1] - across[1] * reach],
                [point[0] + across[0] * reach, point[1] + across[1] * reach],
            ]
        })
    }

    /// The part that adds the gradient to a mask `m`: with the gradient's
    /// coverage `c`, the mask becomes `1 − (1 − m)(1 − c)`.
    pub fn added(self) -> MaskPart {
        MaskPart::from(self).with(1.0, SegmentBlend::Toward)
    }

    /// The part that takes the gradient away from a mask: `m (1 − c)`.
    pub fn subtracted(self) -> MaskPart {
        MaskPart::from(self).with(0.0, SegmentBlend::Toward)
    }

    /// The part that intersects a mask with the gradient: `m c`. It is the
    /// gradient's inverse, taken away.
    pub fn intersected(self) -> MaskPart {
        self.inverted().subtracted()
    }

    /// `Ok` when the gradient's points are finite and its value is from 0
    /// to 1.
    pub fn checked(&self) -> Result<(), SettingOutOfRange> {
        let any = f32::INFINITY;
        SettingOutOfRange::check("start x", self.start[0], -any, any)?;
        SettingOutOfRange::check("start y", self.start[1], -any, any)?;
        SettingOutOfRange::check("end x", self.end[0], -any, any)?;
        SettingOutOfRange::check("end y", self.end[1], -any, any)?;
        SettingOutOfRange::check("value", self.value, 0.0, 1.0)
    }
}

/// A radial gradient as a part of a painted mask: an ellipse whose
/// coverage is 1 inside its inner edge and 0 outside its outer edge, and
/// falls between them by `easing`. With `inverted`, the coverage is 1
/// minus that: 0 inside and 1 outside.
///
/// The outer edge is the ellipse of `radii` around `center`, turned by
/// `rotation`. The inner edge is the same ellipse scaled by
/// `1 - feather` about the center. The points are in the picture's pixels,
/// as a [`LinearGradient`]'s are.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RadialGradient {
    pub center: [f32; 2],
    /// The ellipse's half-widths along its first and its second axis, in
    /// pixels.
    pub radii: [f32; 2],
    /// The angle of the first axis from the picture's x axis, in radians,
    /// turning from x toward y: clockwise as a picture is shown, with y
    /// down.
    pub rotation: f32,
    /// The share of each radius the coverage falls over, from 0 (a hard
    /// edge) to 1 (falling all the way from the center).
    pub feather: f32,
    /// Whether the gradient covers outside the ellipse, not inside it.
    pub inverted: bool,
    pub easing: GradientEasing,
    /// The level the mask moves to where the gradient covers, as a
    /// segment's `value`.
    pub value: f32,
    pub blend: SegmentBlend,
}

impl Default for RadialGradient {
    /// A gradient that adds to the mask inside a circle of one pixel at
    /// the origin, falling over half its radius as a brush stroke's edge
    /// falls.
    fn default() -> Self {
        Self {
            center: [0.0; 2],
            radii: [1.0; 2],
            rotation: 0.0,
            feather: 0.5,
            inverted: false,
            easing: GradientEasing::Smooth,
            value: 1.0,
            blend: SegmentBlend::Toward,
        }
    }
}

impl RadialGradient {
    /// A gradient that adds to the mask inside the ellipse of `radii`
    /// around `center`.
    pub fn new(center: [f32; 2], radii: [f32; 2]) -> Self {
        Self {
            center,
            radii,
            ..Self::default()
        }
    }

    /// The directions of the ellipse's first and second axes, each of
    /// length 1.
    pub fn axes(&self) -> [[f32; 2]; 2] {
        let (sine, cosine) = self.rotation.sin_cos();
        [[cosine, sine], [-sine, cosine]]
    }

    /// How far `at` is from the center, as a share of the way to the
    /// outer edge in its direction: 0 at the center, `1 - feather` on the
    /// inner edge, 1 on the outer edge. A host finds which edge a pointer
    /// is near with it.
    pub fn distance(&self, at: [f32; 2]) -> f32 {
        let [first, second] = self.axes();
        let offset = [at[0] - self.center[0], at[1] - self.center[1]];
        let u = (offset[0] * first[0] + offset[1] * first[1])
            / self.radii[0].abs().max(SHORTEST_GRADIENT);
        let v = (offset[0] * second[0] + offset[1] * second[1])
            / self.radii[1].abs().max(SHORTEST_GRADIENT);
        (u * u + v * v).sqrt()
    }

    /// How much of the point `at` the gradient covers, from 0 to 1.
    pub fn coverage(&self, at: [f32; 2]) -> f32 {
        let inner = 1.0 - self.feather.clamp(0.0, 1.0);
        let along = (self.distance(at) - inner) / (1.0 - inner).max(1.0e-6);
        let outside = self.easing.ease(along);
        if self.inverted {
            outside
        } else {
            1.0 - outside
        }
    }

    /// The gradient that covers what this one does not. Its coverage is 1
    /// minus this one's.
    pub fn inverted(self) -> Self {
        Self {
            inverted: !self.inverted,
            ..self
        }
    }

    /// The four points where the axes meet the outer edge: the first
    /// axis's two ends, then the second's. A host draws its handles there.
    pub fn handles(&self) -> [[f32; 2]; 4] {
        self.edge_points(1.0)
    }

    /// The same four points on the inner edge, where the coverage starts
    /// to fall.
    pub fn inner_handles(&self) -> [[f32; 2]; 4] {
        self.edge_points(1.0 - self.feather.clamp(0.0, 1.0))
    }

    fn edge_points(&self, share: f32) -> [[f32; 2]; 4] {
        let [first, second] = self.axes();
        let reach = [self.radii[0].abs() * share, self.radii[1].abs() * share];
        let point = |axis: [f32; 2], by: f32| {
            [self.center[0] + axis[0] * by, self.center[1] + axis[1] * by]
        };
        [
            point(first, reach[0]),
            point(first, -reach[0]),
            point(second, reach[1]),
            point(second, -reach[1]),
        ]
    }

    /// The point on the outer edge at `angle` radians around the ellipse
    /// from its first axis: what a host draws the ellipse's outline from.
    /// `share` scales the ellipse about its center; `1 - feather` gives
    /// the inner edge.
    pub fn edge_point(&self, angle: f32, share: f32) -> [f32; 2] {
        let [first, second] = self.axes();
        let u = self.radii[0].abs() * share * angle.cos();
        let v = self.radii[1].abs() * share * angle.sin();
        [
            self.center[0] + first[0] * u + second[0] * v,
            self.center[1] + first[1] * u + second[1] * v,
        ]
    }

    /// The part that adds the gradient to a mask `m`: with the gradient's
    /// coverage `c`, the mask becomes `1 − (1 − m)(1 − c)`.
    pub fn added(self) -> MaskPart {
        MaskPart::from(self).with(1.0, SegmentBlend::Toward)
    }

    /// The part that takes the gradient away from a mask: `m (1 − c)`.
    pub fn subtracted(self) -> MaskPart {
        MaskPart::from(self).with(0.0, SegmentBlend::Toward)
    }

    /// The part that intersects a mask with the gradient: `m c`. It is the
    /// gradient's inverse, taken away.
    pub fn intersected(self) -> MaskPart {
        self.inverted().subtracted()
    }

    /// `Ok` when the gradient's center and rotation are finite, its radii
    /// are above 0, and its feather and value are from 0 to 1.
    pub fn checked(&self) -> Result<(), SettingOutOfRange> {
        let any = f32::INFINITY;
        SettingOutOfRange::check("center x", self.center[0], -any, any)?;
        SettingOutOfRange::check("center y", self.center[1], -any, any)?;
        SettingOutOfRange::check("first radius", self.radii[0], SHORTEST_GRADIENT, any)?;
        SettingOutOfRange::check("second radius", self.radii[1], SHORTEST_GRADIENT, any)?;
        SettingOutOfRange::check("rotation", self.rotation, -any, any)?;
        SettingOutOfRange::check("feather", self.feather, 0.0, 1.0)?;
        SettingOutOfRange::check("value", self.value, 0.0, 1.0)
    }
}

/// One part of a painted mask: a brush segment or a gradient. A mask's
/// parts are drawn in order, each changing what the parts before it left
/// by its [`SegmentBlend`] and value.
///
/// With `m` the mask so far and `c` a part's coverage,
/// [`SegmentBlend::Toward`] with a value of 1 adds the part,
/// `1 − (1 − m)(1 − c)`, and with a value of 0 takes it away, `m (1 − c)`.
/// Taking away a gradient's inverse intersects the mask with the gradient,
/// `m c`. [`LinearGradient::added`], [`LinearGradient::subtracted`] and
/// [`LinearGradient::intersected`] build those parts, as
/// [`RadialGradient`]'s methods of the same names do.
/// [`SegmentBlend::Raise`] and [`SegmentBlend::Lower`] give the larger and
/// the smaller in place of the products, as they do for a stroke.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaskPart {
    Stroke(Segment),
    Linear(LinearGradient),
    Radial(RadialGradient),
}

impl From<Segment> for MaskPart {
    fn from(segment: Segment) -> Self {
        Self::Stroke(segment)
    }
}

impl From<LinearGradient> for MaskPart {
    fn from(gradient: LinearGradient) -> Self {
        Self::Linear(gradient)
    }
}

impl From<RadialGradient> for MaskPart {
    fn from(gradient: RadialGradient) -> Self {
        Self::Radial(gradient)
    }
}

impl MaskPart {
    /// How much of the point `at` the part covers, from 0 to 1.
    pub fn coverage(&self, at: [f32; 2]) -> f32 {
        match self {
            Self::Stroke(segment) => segment.coverage(at),
            Self::Linear(gradient) => gradient.coverage(at),
            Self::Radial(gradient) => gradient.coverage(at),
        }
    }

    /// The level the mask moves to where the part covers.
    pub fn value(&self) -> f32 {
        match self {
            Self::Stroke(segment) => segment.value,
            Self::Linear(gradient) => gradient.value,
            Self::Radial(gradient) => gradient.value,
        }
    }

    /// How the part changes the mask.
    pub fn blend(&self) -> SegmentBlend {
        match self {
            Self::Stroke(segment) => segment.blend,
            Self::Linear(gradient) => gradient.blend,
            Self::Radial(gradient) => gradient.blend,
        }
    }

    /// The mask's value after the part, where it covers `coverage` of a
    /// pixel that held `mask`.
    pub fn painted(&self, mask: f32, coverage: f32) -> f32 {
        self.blend().painted(mask, self.value(), coverage)
    }

    /// The part with this value and blend.
    pub fn with(self, value: f32, blend: SegmentBlend) -> Self {
        match self {
            Self::Stroke(segment) => Self::Stroke(Segment {
                value,
                blend,
                ..segment
            }),
            Self::Linear(gradient) => Self::Linear(LinearGradient {
                value,
                blend,
                ..gradient
            }),
            Self::Radial(gradient) => Self::Radial(RadialGradient {
                value,
                blend,
                ..gradient
            }),
        }
    }
}

/// A heal of one layer: where its mask is painted, the layer takes its own
/// samples from `offset` pixels away.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerHeal {
    /// The layer healed, as an index into [`Picture::layers`].
    pub layer: usize,
    /// Whether the heal copies the input's samples before the transfer, as
    /// a heal of an input does, or the layer's values after it.
    pub before_transfer: bool,
    pub offset: [i64; 2],
    /// The brightness added to what is copied.
    pub shift: f32,
    /// A brightness that varies over the stroke, added to what is copied
    /// with `shift`: its first channel at each pixel healed.
    pub matched: Option<std::sync::Arc<crate::heal::HealMatch>>,
    /// The heal's stroke, as an index into [`Picture::masks`].
    pub mask: usize,
}

impl LayerHeal {
    /// What the heal adds to the sample it copies to the picture's pixel
    /// (`x`, `y`).
    pub fn added(&self, x: i64, y: i64) -> f32 {
        self.shift
            + self.matched.as_ref().map_or(0.0, |matched| {
                matched.at([x as f32 + 0.5, y as f32 + 0.5])[0]
            })
    }
}

/// What a heal of the picture adds to the color it copies to the picture's
/// pixel (`x`, `y`): `shift`, and `matched` where the pixel is.
pub(crate) fn heal_added(
    shift: [f32; 3],
    matched: Option<&crate::heal::HealMatch>,
    x: i64,
    y: i64,
) -> [f32; 3] {
    match matched {
        Some(matched) => {
            let varying = matched.at([x as f32 + 0.5, y as f32 + 0.5]);
            std::array::from_fn(|channel| shift[channel] + varying[channel])
        }
        None => shift,
    }
}

/// What a step of the finished picture does.
#[derive(Clone, Debug, PartialEq)]
pub enum FinishKind {
    /// One of Seiza's stretches of the combined picture.
    Stretch(StretchPlan),
    /// Tone and color: a curve of the luminance applied with each pixel's
    /// color kept, then vibrance and saturation.
    Tone(crate::tone::Tone),
    /// A contrast curve, from -1 to 1. It shapes the values up to SDR white
    /// and keeps what is above it, so an HDR picture keeps its highlights.
    Curves(f32),
    /// Saturation; 1 leaves the color as it is.
    Saturation(f32),
    /// A tone curve: four regions and a point curve, of the luminance or
    /// of red, green and blue alike. A value above SDR white continues
    /// along a line and is not clipped.
    ToneCurve(crate::curve::ToneCurve),
    /// A color mixer: the hue, saturation and luminance of each of eight
    /// ranges of hue. Values above SDR white are changed as those beneath
    /// it and are not clipped.
    ColorMixer(crate::grade::ColorMixer),
    /// A color grading: a tint and a luminance for the shadows, the
    /// midtones, the highlights and the whole picture. Values above SDR
    /// white are highlights in full and are not clipped.
    ColorGrading(crate::grade::ColorGrading),
    /// A curve of the picture's large-scale brightness, with the detail
    /// over it kept: Multiscale HDR, which compresses a bright core beneath
    /// white or lifts it into the headroom, or HDR to SDR, which leaves
    /// nothing above SDR white. It reads each pixel's surroundings.
    Multiscale(crate::multiscale::Multiscale),
    /// A white balance: Temperature and Tint, as gains of the light of red,
    /// green and blue. Values above SDR white and below 0 are scaled as
    /// those between and are not clipped.
    WhiteBalance(crate::white_balance::WhiteBalance),
    /// An unsharp mask of the luminance, with each pixel's color kept. It
    /// reads each pixel's surroundings.
    Unsharp(crate::sharpen::UnsharpMask),
    /// A glow: the picture's bright parts, blurred and added back as
    /// light. It reads each pixel's surroundings.
    Glow(crate::glow::Glow),
    /// Color noise reduction: each pixel's color drawn toward its
    /// surroundings', with its brightness kept. It reads each pixel's
    /// surroundings.
    ColorNoise(crate::color_noise::ColorNoise),
    /// Local histogram equalization: contrast raised within a window
    /// around each pixel, up to a limit. It reads each pixel's
    /// surroundings.
    LocalEqualization(crate::equalize::LocalEqualization),
    /// Pixel math: the new red, green and blue as expressions of the
    /// picture beneath and of inputs by name.
    PixelMath(std::sync::Arc<crate::pixel_math::PixelMath>),
    /// A roll-off of the highlights: values above a knee are brought under
    /// the picture's peak, with each pixel's color kept. As a picture's
    /// last step it takes the place of the clip at the peak.
    RollOff(crate::roll_off::RollOff),
    /// Where the step's mask is painted, the picture from `offset` pixels
    /// away, with `shift` added, and with `matched`, an amount that varies
    /// over the stroke so the copy meets the place healed all along it.
    Heal {
        offset: [i64; 2],
        shift: [f32; 3],
        matched: Option<std::sync::Arc<crate::heal::HealMatch>>,
    },
}

/// One step of the finished picture.
#[derive(Clone, Debug, PartialEq)]
pub struct FinishStep {
    pub kind: FinishKind,
    /// How strongly the step applies, from 0 to 1.
    pub opacity: f32,
    /// A painted mask that limits the step. A heal's is its stroke.
    pub mask: Option<usize>,
    /// A mask by the luminance of the picture as the steps before left it.
    pub range: Option<RangeMask>,
}

/// The brightest value a picture can hold before each of its steps, as the
/// steps before leave it: 1 for an SDR picture, more after an HDR Tone step
/// or in a picture with headroom. A multiscale step works up to it.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct StepPeaks {
    /// Before each of the picture's layers, in the group the layer is in.
    pub layers: Vec<f32>,
    /// Before each Finish step.
    pub finish: Vec<f32>,
}

/// What a picture draws where some of its inputs have no sample: a sample
/// that is not a number.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Cover {
    /// A pixel is drawn only where every input the picture reads has a
    /// sample.
    #[default]
    EveryInput,
    /// A layer that shows an input, and a luminance layer that reads one,
    /// is drawn where its input has a sample and left out where it has
    /// none. A layer that adds light from a smaller frame then leaves the
    /// rest of the picture whole.
    ///
    /// Each list in `together` holds inputs that are drawn together, as the
    /// channels of one color are: a layer of one of them is drawn only where
    /// every input in the list has a sample, so a color is never drawn from
    /// only some of its channels. An input may be in several lists, and its
    /// layer then needs them all. An input in a list counts whether or not
    /// a layer shows it.
    ///
    /// Whatever else reads an input (a computed mask, pixel math, a guide)
    /// reads a missing sample as 0. Every pixel is covered: where no layer
    /// is drawn, it is what the layers that need no sample leave, black
    /// with none.
    EachLayer { together: Vec<Vec<usize>> },
}

/// A color picture: what [`crate::render`] renders.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Picture {
    /// The layers, bottom first.
    pub layers: Vec<Layer>,
    pub computed: Vec<ComputedMask>,
    /// Painted masks: each a list of brush segments and gradients, drawn in
    /// that order.
    pub masks: Vec<Vec<MaskPart>>,
    pub heals: Vec<LayerHeal>,
    pub finish: Vec<FinishStep>,
    /// The primaries of the picture's colors: its layers' colors, the
    /// combined picture and every Finish step's result. Luminance is
    /// measured with its weights. sRGB unless a host chooses a wider one.
    pub space: crate::space::WorkingSpace,
    /// How far above SDR white the picture reaches, in stops, from 0 (an SDR
    /// picture) to [`crate::tone::MAX_HEADROOM`]. With headroom the picture
    /// is HDR all the way through: every layer and step may give values up
    /// to [`Self::peak`], and every Tone step is an HDR one with this
    /// headroom.
    pub headroom: f32,
    /// What the picture draws where an input has no sample.
    pub cover: Cover,
}

impl Picture {
    /// The inputs that must all have a sample for a layer that reads `read`
    /// to be drawn, sorted, each once. None unless the picture's cover is
    /// [`Cover::EachLayer`]: with [`Cover::EveryInput`] the whole pixel
    /// needs every input.
    pub fn needed_with(&self, read: &InputRead) -> Vec<usize> {
        let Cover::EachLayer { together } = &self.cover else {
            return Vec::new();
        };
        let own: Vec<usize> = std::iter::once(read.input)
            .chain(read.blended.map(|(other, _)| other))
            .collect();
        let mut needed = own.clone();
        for list in together {
            if list.iter().any(|input| own.contains(input)) {
                needed.extend(list);
            }
        }
        needed.sort_unstable();
        needed.dedup();
        needed
    }

    /// The inputs layer `index` needs a sample of to be drawn: see
    /// [`Self::needed_with`]. None for a layer that reads no input.
    pub fn layer_needs(&self, index: usize) -> Vec<usize> {
        match self.layers.get(index).map(|layer| &layer.kind) {
            Some(LayerKind::Input { read, .. })
            | Some(LayerKind::Luminance {
                read: Some(read), ..
            }) => self.needed_with(read),
            _ => Vec::new(),
        }
    }

    /// The brightest value the picture shows. With [`Self::headroom`], the
    /// value on the extended sRGB curve of 2 to the headroom, for the
    /// combined picture and every step alike. Otherwise 1, SDR white, unless
    /// an HDR Tone step lifts it (see [`crate::tone::Tone::peak`]): then a
    /// later Curves or Stretch step over the whole picture brings it back to
    /// 1, and one limited by a mask or opacity leaves the brighter areas
    /// outside it as they were. A host presents and saves values only up to
    /// it.
    pub fn peak(&self) -> f32 {
        self.peaks().2
    }

    /// The brightest value the picture can hold before each of its steps:
    /// see [`StepPeaks`].
    pub(crate) fn step_peaks(&self) -> StepPeaks {
        let (layers, finish, _) = self.peaks();
        StepPeaks { layers, finish }
    }

    /// The brightest value the picture can hold before each layer, before
    /// each Finish step, and after the last step.
    fn peaks(&self) -> (Vec<f32>, Vec<f32>, f32) {
        if self.headroom > 0.0 {
            let stops = self.headroom.min(crate::tone::MAX_HEADROOM);
            let peak = crate::tone::extended_srgb_encode(stops.exp2());
            return (
                vec![peak; self.layers.len()],
                vec![peak; self.finish.len()],
                peak,
            );
        }
        // What a step leaves when the picture before it reaches `peak`.
        let after = |peak: f32, kind: &FinishKind, whole: bool| match kind {
            FinishKind::Tone(tone) if whole => tone.peak(),
            FinishKind::Tone(tone) => peak.max(tone.peak()),
            FinishKind::Curves(_) | FinishKind::Stretch(_) if whole => 1.0,
            FinishKind::Multiscale(step)
                if whole && step.mode == crate::multiscale::MultiscaleMode::ToSdr =>
            {
                1.0
            }
            // A roll-off with a ceiling leaves nothing above it.
            FinishKind::RollOff(step) if whole => step
                .held()
                .ceiling
                .map_or(peak, |ceiling| peak.min(ceiling).max(1.0)),
            _ => peak,
        };
        // The steps in the stack, then the Finish steps. A step in a group
        // changes only the group, which starts from its own layers: the
        // last entry is the peak inside the innermost open group, and the
        // first is the picture's.
        let mut open = vec![1.0_f32];
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let inside = open.len() - 1;
            layers.push(open[inside]);
            match &layer.kind {
                LayerKind::GroupBegin => open.push(1.0),
                LayerKind::GroupEnd if inside > 0 => {
                    open.pop();
                }
                LayerKind::Step(kind) => {
                    let whole = layer.mask.is_none()
                        && layer.clip.is_none()
                        && layer.computed.is_none()
                        && layer.range.is_none()
                        && layer.opacity >= 1.0;
                    open[inside] = after(open[inside], kind, whole);
                }
                _ => {}
            }
        }
        let mut peak = open[0];
        let mut finish = Vec::with_capacity(self.finish.len());
        for step in &self.finish {
            finish.push(peak);
            let whole = step.mask.is_none() && step.range.is_none() && step.opacity >= 1.0;
            peak = after(peak, &step.kind, whole);
        }
        (layers, finish, peak)
    }

    /// A step as the picture renders it. A multiscale step works up to
    /// `peak`, the brightest value of the picture as the steps before it
    /// leave it, from [`Self::step_peaks`]. With headroom, a Tone step is
    /// an HDR one with the picture's headroom.
    pub(crate) fn rendered_kind(&self, kind: &FinishKind, peak: f32) -> FinishKind {
        match kind {
            FinishKind::Multiscale(step) => {
                FinishKind::Multiscale(crate::multiscale::Multiscale { peak, ..*step })
            }
            FinishKind::RollOff(step) => {
                FinishKind::RollOff(crate::roll_off::RollOff { peak, ..*step })
            }
            // A step that rescales its result does so up to the peak, and
            // its luminance has the working space's weights.
            FinishKind::PixelMath(step)
                if step.luma != self.space.luma_weights()
                    || (step.fit.is_some() && step.peak != peak) =>
            {
                FinishKind::PixelMath(std::sync::Arc::new(crate::pixel_math::PixelMath {
                    peak,
                    luma: self.space.luma_weights(),
                    ..(**step).clone()
                }))
            }
            FinishKind::Tone(tone) if self.headroom > 0.0 => FinishKind::Tone(crate::tone::Tone {
                hdr: true,
                headroom: self.headroom,
                ..*tone
            }),
            other => other.clone(),
        }
    }

    /// The Finish steps as the picture renders them: each as
    /// [`Self::rendered_kind`] gives it, with its peak of `peaks`.
    pub(crate) fn finish_steps(&self, peaks: &StepPeaks) -> std::borrow::Cow<'_, [FinishStep]> {
        let changed = |kind: &FinishKind| match kind {
            FinishKind::Multiscale(_) | FinishKind::RollOff(_) => true,
            FinishKind::PixelMath(step) => {
                step.fit.is_some() || step.luma != self.space.luma_weights()
            }
            FinishKind::Tone(_) => self.headroom > 0.0,
            _ => false,
        };
        if !self.finish.iter().any(|step| changed(&step.kind)) {
            return std::borrow::Cow::Borrowed(&self.finish);
        }
        std::borrow::Cow::Owned(
            self.finish
                .iter()
                .zip(&peaks.finish)
                .map(|(step, peak)| FinishStep {
                    kind: self.rendered_kind(&step.kind, *peak),
                    ..step.clone()
                })
                .collect(),
        )
    }

    /// The inputs the picture reads, each once, sorted: what its layers,
    /// masks and steps read, and the inputs a layer needs a sample of to be
    /// drawn ([`Self::layer_needs`]).
    pub fn inputs(&self) -> Vec<usize> {
        let mut inputs: Vec<usize> = (0..self.layers.len())
            .flat_map(|index| self.layer_needs(index))
            .collect();
        let mut note = |read: &InputRead| {
            inputs.push(read.input);
            if let Some((other, _)) = read.blended {
                inputs.push(other);
            }
            inputs.extend(read.transfer.guides());
        };
        for layer in &self.layers {
            match &layer.kind {
                LayerKind::Input { read, .. } => note(read),
                LayerKind::Luminance {
                    read: Some(read), ..
                } => note(read),
                _ => {}
            }
        }
        for mask in &self.computed {
            mask.reads.iter().for_each(&mut note);
        }
        let steps = self.layers.iter().filter_map(|layer| match &layer.kind {
            LayerKind::Step(kind) => Some(kind),
            _ => None,
        });
        for kind in steps.chain(self.finish.iter().map(|step| &step.kind)) {
            if let FinishKind::PixelMath(step) = kind {
                step.reads.iter().for_each(&mut note);
            }
        }
        inputs.sort_unstable();
        inputs.dedup();
        inputs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tone::{Tone, extended_srgb_encode};

    fn step(kind: FinishKind, opacity: f32, mask: Option<usize>) -> FinishStep {
        FinishStep {
            kind,
            opacity,
            mask,
            range: None,
        }
    }

    /// A masked curve resolved from a dim sky with a few bright samples.
    fn masked_curve() -> ResolvedCurve {
        let samples: Vec<f32> = (0..4000)
            .map(|index| match index % 400 {
                0 => 0.9,
                1 => 0.4,
                other => 0.004 + 0.000_002 * other as f32,
            })
            .collect();
        let config = seiza_stretch::StretchConfig {
            model: seiza_stretch::StretchModel::Masked(Default::default()),
            color_strategy: Default::default(),
            max_analysis_samples: 100_000,
        };
        config.resolve_for(&samples, 1).unwrap().curves()[0]
    }

    /// The guides of a pixel with `luminance` and no mean of its channels.
    fn following(luminance: f32) -> Guides {
        Guides {
            luminance: Some(luminance),
            ..Guides::default()
        }
    }

    #[test]
    fn a_curve_of_a_luminance_keeps_a_pixels_color() {
        let curve = ResolvedCurve::Mtf {
            shadows: 0.002,
            midtone: 0.1,
            highlights: 1.0,
        };
        let stage = LuminanceCurveStage::new(curve, 3);
        let black = stage.black();
        assert!((black - 0.002).abs() < 1e-6, "black {black}");
        // The halo of an orange star: red twice green, green twice blue.
        let pixel = [0.2_f32, 0.1, 0.05];
        let luminance = 0.2126 * pixel[0] + 0.7152 * pixel[1] + 0.0722 * pixel[2];
        let followed = pixel.map(|channel| stage.map(channel, following(luminance)));
        let alone = pixel.map(|channel| curve.map(channel));
        // Each channel is the stretched luminance times the channel's share
        // of the luminance, both measured from the black.
        let stretched = curve.map(luminance);
        for (channel, out) in pixel.iter().zip(followed) {
            let wanted = stretched * (channel - black) / (luminance - black);
            assert!((out - wanted).abs() < 1e-5, "{out} against {wanted}");
        }
        // The pixel's luminance is the curve's of its luminance.
        let out = 0.2126 * followed[0] + 0.7152 * followed[1] + 0.0722 * followed[2];
        assert!((out - stretched).abs() < 1e-5, "{out} against {stretched}");
        // The curve on each channel by itself brings the channels together.
        let spread = |pixel: [f32; 3]| (pixel[0] - pixel[2]) / pixel[0];
        let linear = spread(pixel.map(|channel| channel - black));
        assert!((spread(followed) - linear).abs() < 1e-4, "{followed:?}");
        assert!(spread(alone) < 0.8 * linear, "{alone:?}");
        // A grey pixel is the curve of its value in every channel.
        assert!((stage.map(0.2, following(0.2)) - curve.map(0.2)).abs() < 1e-6);
        // A star's core, where red would pass white, is held there.
        assert_eq!(stage.map(0.6, following(0.35)), 1.0);
        // Without the luminance a sample is mapped by the curve itself.
        assert_eq!(stage.map(0.3, Guides::default()), curve.map(0.3));
    }

    #[test]
    fn a_curve_of_a_luminance_holds_a_channel_at_the_peak_and_the_sky_at_its_noise() {
        let curve = masked_curve();
        let stage = LuminanceCurveStage::new(curve, 0);
        // A red channel far above a bright luminance would pass white.
        assert_eq!(stage.map(1.0, following(0.5)), 1.0);
        // A channel at or under the black is black.
        assert_eq!(stage.map(0.0, following(0.5)), 0.0);
        // Just above the black, a channel twice the luminance above it is
        // twice as bright; with the luminance's noise ten times that step,
        // the channel is only a tenth further from the luminance.
        let black = stage.black();
        let step = 0.0001;
        let (luminance, channel) = (black + step, black + 2.0 * step);
        let stretched = curve.map(luminance);
        let free = stage.map(channel, following(luminance));
        assert!((free / stretched - 2.0).abs() < 1e-2, "{free} {stretched}");
        let held = stage
            .clone()
            .reading(1.0, 10.0 * step)
            .map(channel, following(luminance));
        assert!((held / stretched - 1.1).abs() < 1e-2, "{held} {stretched}");
    }

    /// A neutral sky whose channels carry noise of their own stays neutral
    /// on average under a curve of their luminance when the sky follows the
    /// mean of the three. Following the luminance, which weighs green most,
    /// green's noise moves with it, and green comes out darker than red and
    /// blue.
    #[test]
    fn a_noisy_neutral_sky_stays_neutral_under_a_curve_of_a_luminance() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let mut gauss = || {
            let (a, b) = (uniform(), uniform());
            (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
        };
        let pixels: Vec<[f32; 3]> = (0..60_000)
            .map(|_| [0; 3].map(|_| (0.02 + 0.004 * gauss()) as f32))
            .collect();
        let luminances: Vec<f32> = pixels
            .iter()
            .map(|[r, g, b]| seiza_stretch::rgb_luminance(*r, *g, *b))
            .collect();
        let curve = seiza_stretch::StretchConfig {
            model: seiza_stretch::StretchModel::Masked(Default::default()),
            color_strategy: Default::default(),
            max_analysis_samples: 100_000,
        }
        .resolve_for(&luminances, 1)
        .unwrap()
        .curves()[0];
        let mut sorted = luminances.clone();
        sorted.sort_by(f32::total_cmp);
        let median = sorted[sorted.len() / 2];
        // One sigma of the luminance's noise, from the channels' weights.
        let noise = 0.004 * (0.2126_f32.powi(2) + 0.7152_f32.powi(2) + 0.0722_f32.powi(2)).sqrt();
        let stage = LuminanceCurveStage::new(curve, 3)
            .reading(1.0, noise)
            .with_average(Some(4), median);
        let lean = |average: bool| {
            let means = [0, 1, 2].map(|channel| {
                let sum: f64 = pixels
                    .iter()
                    .zip(&luminances)
                    .map(|(pixel, luminance)| {
                        let guides = Guides {
                            luminance: Some(*luminance),
                            average: average.then(|| pixel.iter().sum::<f32>() / 3.0),
                            ..Guides::default()
                        };
                        f64::from(stage.map(pixel[channel], guides))
                    })
                    .sum();
                sum / pixels.len() as f64
            });
            // How far green is from red and blue, as a share of it.
            (means[1] - (means[0] + means[2]) / 2.0).abs() / means[1]
        };
        let (luminance_alone, neutral) = (lean(false), lean(true));
        eprintln!("lean: {luminance_alone} and {neutral}");
        // The draw of 60,000 pixels alone moves it by up to 0.4%.
        assert!(neutral < 0.005, "{neutral}");
        assert!(luminance_alone > 0.01, "{luminance_alone}");
    }

    #[test]
    fn a_curve_of_a_luminance_reads_its_input_through_a_transfer() {
        let curve = masked_curve();
        // The channel is halved in front of the stage, and the luminance
        // input by the stage's own scale.
        let stage = LuminanceCurveStage::new(curve, 2).reading(0.5, 0.0);
        let transfer = Transfer::of([
            TransferStage::Scale(0.5),
            TransferStage::LuminanceCurve(stage),
        ]);
        assert_eq!(transfer.guides().collect::<Vec<_>>(), vec![2]);
        let luminance = [0.8_f32, 0.8];
        let mut channels = [1.2_f32, f32::NAN];
        transfer.apply_guided(&mut channels, [0, 0], 2, &|input| {
            (input == 2).then_some(&luminance[..])
        });
        let black = curve.black() as f32;
        let wanted = curve.map(0.4) * (0.6 - black) / (0.4 - black);
        assert!((channels[0] - wanted.min(1.0)).abs() < 1e-5, "{channels:?}");
        assert!(channels[1].is_nan());
        // With no input to read, each sample is mapped by the curve.
        let mut alone = [1.2_f32];
        transfer.apply(&mut alone);
        assert_eq!(alone[0], curve.map(0.6));
    }

    #[test]
    fn a_range_mask_selects_between_its_edges_and_fades_over_its_feather() {
        let range = RangeMask {
            low: 0.2,
            high: 0.6,
            feather: 0.1,
        };
        assert_eq!(range.weight(0.4), 1.0);
        assert_eq!(range.weight(0.2), 1.0);
        assert!((range.weight(0.15) - 0.5).abs() < 1e-5);
        assert!((range.weight(0.65) - 0.5).abs() < 1e-5);
        assert_eq!(range.weight(0.05), 0.0);
        assert_eq!(range.weight(0.9), 0.0);
        assert_eq!(range.weight(f32::NAN), 0.0);
        // A hard edge.
        let hard = RangeMask {
            feather: 0.0,
            ..range
        };
        assert_eq!(hard.weight(0.2), 1.0);
        assert_eq!(hard.weight(0.19), 0.0);
        assert_eq!(RangeMask::weight_of(None, 0.0), 1.0);
    }

    #[test]
    fn the_peak_follows_the_last_step_that_sets_the_range() {
        let hdr = FinishKind::Tone(Tone {
            hdr: true,
            headroom: 2.0,
            ..Tone::default()
        });
        let lifted = extended_srgb_encode(4.0);
        let mut picture = Picture::default();
        assert_eq!(picture.peak(), 1.0);
        picture.finish.push(step(hdr.clone(), 1.0, None));
        assert_eq!(picture.peak(), lifted);
        // A heal or a saturation step leaves the range as it is.
        picture
            .finish
            .push(step(FinishKind::Saturation(1.2), 1.0, None));
        assert_eq!(picture.peak(), lifted);
        // Curves under a mask leaves the bright areas outside it.
        picture
            .finish
            .push(step(FinishKind::Curves(0.3), 1.0, Some(0)));
        assert_eq!(picture.peak(), lifted);
        // Curves over the whole picture clips it at SDR white.
        picture
            .finish
            .push(step(FinishKind::Curves(0.3), 1.0, None));
        assert_eq!(picture.peak(), 1.0);
        // An SDR Tone step over the whole picture does too.
        picture.finish[3] = step(FinishKind::Tone(Tone::default()), 1.0, None);
        assert_eq!(picture.peak(), 1.0);
        // An HDR step at half opacity lifts the peak.
        picture.finish.push(step(hdr, 0.5, None));
        assert_eq!(picture.peak(), lifted);
        // A picture with headroom of its own reaches it all the way through,
        // whatever its steps.
        let own = Picture {
            headroom: 2.0,
            ..Picture::default()
        };
        assert_eq!(own.peak(), lifted);
        picture.headroom = 2.0;
        picture
            .finish
            .push(step(FinishKind::Curves(0.3), 1.0, None));
        assert_eq!(picture.peak(), lifted);
    }

    #[test]
    fn each_step_has_the_peak_the_steps_before_it_leave() {
        let hdr = FinishKind::Tone(Tone {
            hdr: true,
            headroom: 2.0,
            ..Tone::default()
        });
        let lifted = extended_srgb_encode(4.0);
        let to_sdr = FinishKind::Multiscale(crate::multiscale::Multiscale::to_sdr());
        let picture = Picture {
            layers: vec![
                Layer::new(LayerKind::Step(to_sdr.clone())),
                Layer::new(LayerKind::Step(hdr.clone())),
                Layer::new(LayerKind::GroupBegin),
                // A group starts from its own layers, at SDR white.
                Layer::new(LayerKind::Step(to_sdr.clone())),
                Layer::new(LayerKind::Step(hdr.clone())),
                Layer::new(LayerKind::Step(to_sdr.clone())),
                Layer::new(LayerKind::GroupEnd),
                // After the group, the picture is as the step before it
                // left it.
                Layer::new(LayerKind::Step(to_sdr.clone())),
                Layer::new(LayerKind::Step(hdr.clone())),
            ],
            finish: vec![
                step(to_sdr.clone(), 1.0, None),
                step(hdr, 1.0, None),
                step(to_sdr.clone(), 1.0, Some(0)),
                step(to_sdr.clone(), 1.0, None),
                step(to_sdr.clone(), 1.0, None),
            ],
            ..Picture::default()
        };
        let peaks = picture.step_peaks();
        assert_eq!(
            peaks.layers,
            [1.0, 1.0, lifted, 1.0, 1.0, lifted, 1.0, lifted, 1.0]
        );
        assert_eq!(peaks.finish, [lifted, 1.0, lifted, lifted, 1.0]);
        assert_eq!(picture.peak(), 1.0);
        // The step is rendered with its peak.
        let FinishKind::Multiscale(rendered) = picture.finish_steps(&peaks)[3].kind.clone() else {
            panic!("a multiscale step stays one");
        };
        assert_eq!(rendered.peak, lifted);
        // With headroom of its own, a picture reaches its peak throughout.
        let own = Picture {
            headroom: 2.0,
            ..picture
        };
        let peaks = own.step_peaks();
        assert!(
            peaks
                .layers
                .iter()
                .chain(&peaks.finish)
                .all(|peak| *peak == lifted)
        );
    }
}
