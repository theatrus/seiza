//! The compositor: renders a [`Picture`] in tiles.
//!
//! The output is red, green and blue in 32-bit floats. Each tile reads its
//! inputs over the tile and a margin wide enough for everything that reads
//! beyond a pixel: a computed mask's blur, the heals, and a Tone step's
//! neighborhoods. Within the margin,
//! pixels outside the picture's region are its pixels reflected at its edge,
//! as Foraxx's smoothing always reflected them, so a tile gives the same
//! pixels as the whole picture would. Tiles render in parallel in the
//! caller's Rayon pool, read from a [`Source`] and go to a [`Sink`], so the
//! picture is never held whole unless the sink holds it.
//!
//! A pixel any layer's or computed mask's input does not cover (a
//! non-finite sample) is not covered in the output, and is `NaN` there.
//! A picture whose cover is [`Cover::EachLayer`] is drawn layer by layer
//! instead: each layer where its own inputs have samples, and every pixel
//! is covered.

use crate::picture::{
    Adjustment, Blend, ComputedMask, Cover, FinishKind, InputRead, LayerKind, LuminanceTarget,
    MaskPart, Picture, RangeMask, Segment,
};
use crate::space::WorkingSpace;
use crate::{Error, LinearImage, ReferenceRegion, Result};
use rayon::prelude::*;
use seiza_imgproc::BorderMode;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Where a picture's inputs come from: planes of one size, read a rectangle
/// at a time.
pub trait Source: Sync {
    /// The inputs' width and height.
    fn size(&self) -> (usize, usize);
    /// The samples of `input` over `rect`, row after row.
    fn read(&self, input: usize, rect: ReferenceRegion) -> Result<Vec<f32>>;
}

/// Where a rendered picture goes: tiles of red, green and blue, interleaved,
/// in any order and from any thread.
pub trait Sink: Sync {
    /// Takes the pixels of `rect`, given in the picture's coordinates.
    fn put(&self, rect: ReferenceRegion, rgb: &[f32]) -> Result<()>;
}

/// How [`render`] works through a picture.
pub struct RenderOptions<'a> {
    /// The side of a square tile, in pixels.
    pub tile: usize,
    /// Asked between tiles; when it gives `true`, the render ends with
    /// [`Error::Cancelled`].
    pub stop: Option<&'a (dyn Fn() -> bool + Sync)>,
    /// Given the share of tiles done, from 0 to 1, as tiles finish.
    pub progress: Option<&'a (dyn Fn(f32) + Sync)>,
}

impl Default for RenderOptions<'_> {
    fn default() -> Self {
        Self {
            tile: 512,
            stop: None,
            progress: None,
        }
    }
}

/// Renders `region` of `picture` from `source` into `sink`, in tiles.
/// `region` is where the picture lies on its inputs' grid, and the edge its
/// margins reflect at.
pub fn render(
    picture: &Picture,
    source: &dyn Source,
    region: ReferenceRegion,
    sink: &dyn Sink,
    options: &RenderOptions<'_>,
) -> Result<()> {
    let (width, height) = source.size();
    if region.width == 0
        || region.height == 0
        || region.x + region.width > width
        || region.y + region.height > height
    {
        return Err(Error::Color(format!(
            "the region {}x{} at ({}, {}) is not within the inputs' {width}x{height}",
            region.width, region.height, region.x, region.y
        )));
    }
    let plan = Plan::new(picture);
    let tile = options.tile.max(16);
    let tiles: Vec<ReferenceRegion> = (0..region.height.div_ceil(tile))
        .flat_map(|row| {
            (0..region.width.div_ceil(tile)).map(move |column| {
                let x = region.x + column * tile;
                let y = region.y + row * tile;
                ReferenceRegion {
                    x,
                    y,
                    width: tile.min(region.x + region.width - x),
                    height: tile.min(region.y + region.height - y),
                }
            })
        })
        .collect();
    let done = AtomicUsize::new(0);
    tiles.par_iter().try_for_each(|tile| {
        if options.stop.is_some_and(|stop| stop()) {
            return Err(Error::Cancelled);
        }
        let pixels = plan.render_tile(picture, source, region, *tile)?;
        sink.put(*tile, &pixels)?;
        let finished = done.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(progress) = options.progress {
            progress(finished as f32 / tiles.len() as f32);
        }
        Ok(())
    })
}

/// Renders `region` of `picture` from `source` into an image of its own.
pub fn render_image(
    picture: &Picture,
    source: &dyn Source,
    region: ReferenceRegion,
    options: &RenderOptions<'_>,
) -> Result<LinearImage> {
    let sink = ImageSink::new(region);
    render(picture, source, region, &sink, options)?;
    sink.into_image()
}

/// A painted mask over `region`, row after row, from 0 to 1: its strokes
/// and gradients drawn as the compositor draws them, each part in order. A
/// host uses it to know where a step applies, such as a histogram of a
/// masked step's area.
pub fn paint_mask(parts: &[MaskPart], region: ReferenceRegion) -> Vec<f32> {
    let padded = Padded {
        x: region.x as i64,
        y: region.y as i64,
        width: region.width,
        height: region.height,
    };
    painted_mask(parts, &padded)
}

/// A painted mask over the padded area: its parts drawn in order.
fn painted_mask(parts: &[MaskPart], padded: &Padded) -> Vec<f32> {
    let mut mask = vec![0.0_f32; padded.pixels()];
    for part in parts {
        match part {
            MaskPart::Stroke(segment) => draw_segment(&mut mask, padded, segment),
            gradient => draw_gradient(&mut mask, padded, gradient),
        }
    }
    mask
}

/// A [`Source`] over images already in memory, one per input.
pub struct ImageSource<'a> {
    images: Vec<&'a LinearImage>,
}

impl<'a> ImageSource<'a> {
    /// Inputs from these mono images, by their place in the list. They must
    /// share one size.
    pub fn new(images: Vec<&'a LinearImage>) -> Result<Self> {
        let first = images
            .first()
            .ok_or_else(|| Error::Color("a picture needs at least one input".into()))?;
        if images.iter().any(|image| {
            image.channels != 1 || image.width != first.width || image.height != first.height
        }) {
            return Err(Error::Color(
                "a picture's inputs must be mono images of one size".into(),
            ));
        }
        Ok(Self { images })
    }
}

impl Source for ImageSource<'_> {
    fn size(&self) -> (usize, usize) {
        (self.images[0].width, self.images[0].height)
    }

    fn read(&self, input: usize, rect: ReferenceRegion) -> Result<Vec<f32>> {
        let image = self
            .images
            .get(input)
            .ok_or_else(|| Error::Color(format!("the picture has no input {input}")))?;
        let mut out = Vec::with_capacity(rect.width * rect.height);
        for row in rect.y..rect.y + rect.height {
            let start = row * image.width + rect.x;
            out.extend_from_slice(&image.data[start..start + rect.width]);
        }
        Ok(out)
    }
}

/// A [`Sink`] that keeps the whole picture in memory.
pub struct ImageSink {
    region: ReferenceRegion,
    rgb: Mutex<Vec<f32>>,
}

impl ImageSink {
    /// A sink for `region`, black until tiles arrive.
    pub fn new(region: ReferenceRegion) -> Self {
        Self {
            region,
            rgb: Mutex::new(vec![0.0; region.width * region.height * 3]),
        }
    }

    /// The picture, as a three-channel image of the region's size.
    pub fn into_image(self) -> Result<LinearImage> {
        let rgb = self
            .rgb
            .into_inner()
            .map_err(|_| Error::Color("a tile's render panicked".into()))?;
        LinearImage::new(self.region.width, self.region.height, 3, rgb)
    }
}

impl Sink for ImageSink {
    fn put(&self, rect: ReferenceRegion, rgb: &[f32]) -> Result<()> {
        let mut out = self
            .rgb
            .lock()
            .map_err(|_| Error::Color("a tile's render panicked".into()))?;
        let row_length = rect.width * 3;
        for (row, line) in rgb.chunks(row_length).enumerate() {
            let y = rect.y - self.region.y + row;
            let start = (y * self.region.width + rect.x - self.region.x) * 3;
            out[start..start + row_length].copy_from_slice(line);
        }
        Ok(())
    }
}

/// A contrast curve: an S-curve for a positive amount, a flattening one
/// for a negative amount. 0 keeps `x`, held at 0 or above.
///
/// The curve shapes the values up to SDR white and keeps what is above it:
/// a positive amount passes a value above 1 as it is, and a negative amount
/// draws it toward mid gray along the same line as the values beneath, so
/// an HDR picture keeps its highlights.
pub(crate) fn contrast_curve(x: f32, amount: f32) -> f32 {
    let x = if x.is_nan() { x } else { x.max(0.0) };
    if amount >= 0.0 {
        if x >= 1.0 {
            return x;
        }
        mix(x, x * x * (3.0 - 2.0 * x), amount.min(1.0))
    } else {
        mix(x, 0.5, (-amount).min(1.0) * 0.5)
    }
}

/// The part of the inputs a tile is drawn from: the tile and its margin.
/// Its pixels outside the picture's region are reflections of pixels in it.
struct Padded {
    x: i64,
    y: i64,
    width: usize,
    height: usize,
}

impl Padded {
    fn pixels(&self) -> usize {
        self.width * self.height
    }

    /// The index of a pixel given relative to the padded area, if it is in it.
    fn at(&self, x: i64, y: i64) -> Option<usize> {
        (x >= 0 && y >= 0 && x < self.width as i64 && y < self.height as i64)
            .then(|| y as usize * self.width + x as usize)
    }
}

/// A tile's inputs with their margin: each input's plane, and the padded
/// area's left and top in the picture's pixels, its width and its height.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) struct PaddedPlanes {
    pub(crate) planes: Vec<Vec<f32>>,
    pub(crate) origin: [i64; 2],
    pub(crate) width: usize,
    pub(crate) height: usize,
}

/// What a picture needs worked out once: its inputs, and how far a tile's
/// pixels can read beyond it.
pub(crate) struct Plan {
    pub(crate) inputs: Vec<usize>,
    pub(crate) margin: usize,
    /// Whether the picture is drawn layer by layer
    /// ([`Cover::EachLayer`]).
    pub(crate) each_layer: bool,
}

impl Plan {
    pub(crate) fn new(picture: &Picture) -> Self {
        // A mask is grown, then smoothed: the blur reads the grown mask.
        let blur = picture
            .computed
            .iter()
            .map(|mask| {
                let blur = if mask.smoothing > 0.0 {
                    seiza_imgproc::blur::auto_ksize_f32(f64::from(mask.smoothing)) / 2 + 1
                } else {
                    0
                };
                blur + crate::grow::margin(mask.grow)
            })
            .max()
            .unwrap_or(0);
        let reach = |offset: [i64; 2]| offset[0].unsigned_abs().max(offset[1].unsigned_abs());
        // A layer heal reads one level: before the transfer, then after it.
        let layer_heals = [true, false]
            .into_iter()
            .map(|before| {
                picture
                    .heals
                    .iter()
                    .filter(|heal| heal.before_transfer == before)
                    .map(|heal| reach(heal.offset))
                    .max()
                    .unwrap_or(0)
            })
            .sum::<u64>();
        // The steps in the stack, then the Finish steps.
        let stacked: Vec<&FinishKind> = picture
            .layers
            .iter()
            .filter_map(|layer| match &layer.kind {
                LayerKind::Step(kind) => Some(kind),
                _ => None,
            })
            .collect();
        let steps = || {
            stacked
                .iter()
                .copied()
                .chain(picture.finish.iter().map(|step| &step.kind))
        };
        // A heal in the stack reads the picture an earlier one changed, so
        // their reaches add; the Finish steps' heals read the same picture.
        let stacked_heals: u64 = stacked
            .iter()
            .filter_map(|kind| match kind {
                FinishKind::Heal { offset, .. } => Some(reach(*offset)),
                _ => None,
            })
            .sum();
        let finish_heals = picture
            .finish
            .iter()
            .filter_map(|step| match step.kind {
                FinishKind::Heal { offset, .. } => Some(reach(offset)),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + stacked_heals;
        // A Tone step that reads neighborhoods reads that far around, in
        // a picture an earlier such step already read around; a multiscale
        // step reads its wide window, an unsharp mask its Gaussian and
        // its window, a glow or a color noise reduction its Gaussian, and
        // a local histogram equalization its window.
        let local = steps()
            .filter_map(|kind| match kind {
                FinishKind::Tone(tone) if tone.is_local() => Some(tone.windows().reach()),
                _ => None,
            })
            .sum::<usize>()
            + steps()
                .filter_map(|kind| match kind {
                    FinishKind::Multiscale(step) if step.is_local() => Some(step.windows()[0]),
                    _ => None,
                })
                .sum::<usize>()
            + steps()
                .filter_map(|kind| match kind {
                    FinishKind::Unsharp(step) if step.is_local() => Some(step.reach()),
                    FinishKind::Glow(step) if step.is_local() => Some(step.reach()),
                    FinishKind::ColorNoise(step) if step.is_local() => Some(step.reach()),
                    FinishKind::LocalEqualization(step) if step.is_local() => Some(step.window()),
                    _ => None,
                })
                .sum::<usize>();
        Self {
            inputs: picture.inputs(),
            margin: blur + (layer_heals + finish_heals) as usize + local,
            each_layer: matches!(picture.cover, Cover::EachLayer { .. }),
        }
    }

    fn render_tile(
        &self,
        picture: &Picture,
        source: &dyn Source,
        region: ReferenceRegion,
        tile: ReferenceRegion,
    ) -> Result<Vec<f32>> {
        let margin = self.margin as i64;
        let padded = Padded {
            x: tile.x as i64 - margin,
            y: tile.y as i64 - margin,
            width: tile.width + 2 * self.margin,
            height: tile.height + 2 * self.margin,
        };
        let mut planes = self.read_planes(source, region, &padded)?;
        let each_layer = self.each_layer;
        // Where each input has a sample, for a picture drawn layer by
        // layer. Its planes then read a missing sample as 0.
        let sampled: Vec<Vec<bool>> = if each_layer {
            planes
                .iter_mut()
                .map(|plane| {
                    plane
                        .iter_mut()
                        .map(|sample| {
                            let has = sample.is_finite();
                            if !has {
                                *sample = 0.0;
                            }
                            has
                        })
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        let plane = |input: usize| -> &[f32] {
            let at = self
                .inputs
                .binary_search(&input)
                .expect("every input a picture reads is read");
            &planes[at]
        };
        let masks: Vec<Vec<f32>> = picture
            .masks
            .iter()
            .map(|parts| painted_mask(parts, &padded))
            .collect();
        let read = |read: &InputRead| -> Vec<f32> {
            let mut samples: Vec<f32> = match read.blended {
                Some((other, amount)) => plane(read.input)
                    .iter()
                    .zip(plane(other))
                    .map(|(first, second)| mix(*first, *second, amount.clamp(0.0, 1.0)))
                    .collect(),
                None => plane(read.input).to_vec(),
            };
            read.transfer.apply_guided(
                &mut samples,
                [padded.x, padded.y],
                padded.width,
                &|input| Some(plane(input)),
            );
            samples
        };
        // Where the picture is covered: where every input it reads has a
        // sample, or, drawn layer by layer, everywhere. A mask of a picture
        // drawn layer by layer reads a missing sample as 0, with the weight
        // of any other.
        let covered: Vec<bool> = (0..padded.pixels())
            .map(|at| {
                each_layer
                    || self
                        .inputs
                        .iter()
                        .all(|input| plane(*input)[at].is_finite())
            })
            .collect();
        let computed: Vec<Vec<f32>> = picture
            .computed
            .iter()
            .map(|mask| computed_mask(mask, &padded, &masks, &covered, &read))
            .collect();
        let mut layers = LayerPlanes::new(picture, &padded, &masks, plane);
        // Where each layer is drawn: where every input it needs has a
        // sample.
        layers.drawn = (0..picture.layers.len())
            .map(|index| {
                let needs: Vec<&Vec<bool>> = picture
                    .layer_needs(index)
                    .iter()
                    .map(|input| {
                        let at = self
                            .inputs
                            .binary_search(input)
                            .expect("every input a layer needs is read");
                        &sampled[at]
                    })
                    .collect();
                (!needs.is_empty()).then(|| {
                    (0..padded.pixels())
                        .map(|at| needs.iter().all(|input| input[at]))
                        .collect()
                })
            })
            .collect();
        // The layers blend up to each step in the stack, which then works on
        // what they made over the whole padded area, and on from there.
        let mut state = vec![Blended::default(); padded.pixels()];
        let peaks = picture.step_peaks();
        let mut start = 0;
        let ends = picture
            .layers
            .iter()
            .enumerate()
            .filter(|(_, layer)| matches!(layer.kind, LayerKind::Step(_)))
            .map(|(index, _)| index)
            .chain([picture.layers.len()]);
        for end in ends {
            let range = start..end;
            state.par_iter_mut().enumerate().for_each(|(at, blended)| {
                *blended = combine(
                    picture,
                    &layers,
                    &masks,
                    &computed,
                    at,
                    range.clone(),
                    *blended,
                );
            });
            if let Some(layer) = picture.layers.get(end)
                && let LayerKind::Step(kind) = &layer.kind
            {
                let mut rgb: Vec<f32> = state.iter().flat_map(|blended| blended.color).collect();
                // A range mask reads the picture beneath the step.
                let cover: Vec<f32> = (0..padded.pixels())
                    .map(|at| {
                        let beneath = [rgb[at * 3], rgb[at * 3 + 1], rgb[at * 3 + 2]];
                        layer_cover(layer, &masks, &computed, at)
                            * RangeMask::weight_of(layer.range, picture.space.luma(beneath))
                    })
                    .collect();
                let rendered = picture.rendered_kind(kind, peaks.layers[end]);
                if let FinishKind::PixelMath(step) = &rendered {
                    // Pixel math reads its inputs beside the picture
                    // beneath it.
                    let planes: Vec<Vec<f32>> = step.reads.iter().map(&read).collect();
                    let worked = step.apply_planes(&rgb, &planes);
                    for (at, (pixel, new)) in rgb
                        .as_chunks_mut::<3>()
                        .0
                        .iter_mut()
                        .zip(worked.as_chunks::<3>().0)
                        .enumerate()
                    {
                        *pixel = cover_mix(*pixel, *new, cover[at]);
                    }
                } else {
                    apply_step(&rendered, &cover, &mut rgb, &padded, picture.space);
                }
                for (blended, color) in state.iter_mut().zip(rgb.as_chunks::<3>().0) {
                    blended.color = *color;
                }
            }
            start = end + 1;
        }
        let combined: Vec<f32> = state.iter().flat_map(|blended| blended.color).collect();
        let finished = finish(picture, &padded, &masks, combined, &read);
        let mut out = Vec::with_capacity(tile.width * tile.height * 3);
        for row in 0..tile.height {
            for column in 0..tile.width {
                let at = (row + self.margin) * padded.width + column + self.margin;
                if covered[at] {
                    out.extend_from_slice(&finished[at * 3..at * 3 + 3]);
                } else {
                    out.extend_from_slice(&[f32::NAN; 3]);
                }
            }
        }
        Ok(out)
    }

    /// Each input over `tile` and the margin around it, in the order of
    /// [`Self::inputs`]: the part inside the picture's region read from the
    /// source, the rest reflected from it.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn padded_planes(
        &self,
        source: &dyn Source,
        region: ReferenceRegion,
        tile: ReferenceRegion,
    ) -> Result<PaddedPlanes> {
        let margin = self.margin as i64;
        let padded = Padded {
            x: tile.x as i64 - margin,
            y: tile.y as i64 - margin,
            width: tile.width + 2 * self.margin,
            height: tile.height + 2 * self.margin,
        };
        let planes = self.read_planes(source, region, &padded)?;
        Ok(PaddedPlanes {
            planes,
            origin: [padded.x, padded.y],
            width: padded.width,
            height: padded.height,
        })
    }

    /// Each input over the padded area: the part inside the picture's region
    /// read from the source, the rest reflected from it.
    fn read_planes(
        &self,
        source: &dyn Source,
        region: ReferenceRegion,
        padded: &Padded,
    ) -> Result<Vec<Vec<f32>>> {
        let left = padded.x.max(region.x as i64) as usize;
        let top = padded.y.max(region.y as i64) as usize;
        let right = (padded.x + padded.width as i64).min((region.x + region.width) as i64) as usize;
        let bottom =
            (padded.y + padded.height as i64).min((region.y + region.height) as i64) as usize;
        let inside = ReferenceRegion {
            x: left,
            y: top,
            width: right - left,
            height: bottom - top,
        };
        let reflect = |position: i64, start: usize, length: usize| {
            BorderMode::Reflect.map((position - start as i64) as isize, length) + start
        };
        let columns: Vec<usize> = (0..padded.width as i64)
            .map(|x| reflect(padded.x + x, region.x, region.width) - inside.x)
            .collect();
        let rows: Vec<usize> = (0..padded.height as i64)
            .map(|y| reflect(padded.y + y, region.y, region.height) - inside.y)
            .collect();
        self.inputs
            .iter()
            .map(|input| {
                let samples = source.read(*input, inside)?;
                if samples.len() != inside.width * inside.height {
                    return Err(Error::Color(format!(
                        "input {input} gave {} samples for a {}x{} area",
                        samples.len(),
                        inside.width,
                        inside.height
                    )));
                }
                let mut plane = Vec::with_capacity(padded.pixels());
                for row in &rows {
                    let line = &samples[row * inside.width..(row + 1) * inside.width];
                    plane.extend(columns.iter().map(|column| line[*column]));
                }
                Ok(plane)
            })
            .collect()
    }
}

/// Each layer's values over the padded area, with its heals applied.
struct LayerPlanes {
    values: Vec<Option<Vec<f32>>>,
    /// Where each layer is drawn, for a layer that needs samples to be
    /// ([`Picture::layer_needs`]); any other layer is drawn everywhere.
    drawn: Vec<Option<Vec<bool>>>,
}

impl LayerPlanes {
    /// Whether layer `index` is drawn at a pixel of the padded area.
    fn is_drawn(&self, index: usize, at: usize) -> bool {
        self.drawn
            .get(index)
            .and_then(Option::as_ref)
            .is_none_or(|drawn| drawn[at])
    }
}

impl LayerPlanes {
    fn new<'a>(
        picture: &Picture,
        padded: &Padded,
        masks: &[Vec<f32>],
        plane: impl Fn(usize) -> &'a [f32],
    ) -> Self {
        let raw = |read: &InputRead| -> Vec<f32> {
            match read.blended {
                Some((other, amount)) => plane(read.input)
                    .iter()
                    .zip(plane(other))
                    .map(|(first, second)| mix(*first, *second, amount.clamp(0.0, 1.0)))
                    .collect(),
                None => plane(read.input).to_vec(),
            }
        };
        let values = picture
            .layers
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                let read = match &layer.kind {
                    LayerKind::Input { read, .. } => read,
                    LayerKind::Luminance {
                        read: Some(read), ..
                    } => read,
                    _ => return None,
                };
                let curve = match layer.kind {
                    LayerKind::Input { curve, .. } => curve,
                    _ => 0.0,
                };
                let heals: Vec<_> = picture
                    .heals
                    .iter()
                    .filter(|heal| heal.layer == index && heal.mask < masks.len())
                    .collect();
                let samples = raw(read);
                // Heals before the transfer copy the unhealed samples.
                let mut healed = samples.clone();
                for heal in heals.iter().filter(|heal| heal.before_transfer) {
                    copy_heal(&mut healed, &samples, padded, heal, &masks[heal.mask]);
                }
                read.transfer.apply_guided(
                    &mut healed,
                    [padded.x, padded.y],
                    padded.width,
                    &|input| Some(plane(input)),
                );
                if curve != 0.0 {
                    healed
                        .iter_mut()
                        .for_each(|value| *value = contrast_curve(*value, curve));
                }
                // Heals after it copy the transferred, healed values.
                let transferred = healed.clone();
                for heal in heals.iter().filter(|heal| !heal.before_transfer) {
                    copy_heal(&mut healed, &transferred, padded, heal, &masks[heal.mask]);
                }
                Some(healed)
            })
            .collect();
        Self {
            values,
            drawn: Vec::new(),
        }
    }
}

/// Where `mask` is painted, `values` take `from` at the heal's offset away,
/// with what the heal adds there.
fn copy_heal(
    values: &mut [f32],
    from: &[f32],
    padded: &Padded,
    heal: &crate::picture::LayerHeal,
    mask: &[f32],
) {
    for y in 0..padded.height as i64 {
        for x in 0..padded.width as i64 {
            let at = y as usize * padded.width + x as usize;
            if mask[at] <= 0.0 {
                continue;
            }
            if let Some(source) = padded.at(x + heal.offset[0], y + heal.offset[1]) {
                let added = heal.added(padded.x + x, padded.y + y);
                values[at] = mix(values[at], from[source] + added, mask[at]);
            }
        }
    }
}

/// A computed mask over the padded area.
/// A pixel the picture does not cover, or the mask's inputs do not, has no
/// weight in its smoothing, as a channel Foraxx's blur lacks has none.
fn computed_mask(
    mask: &ComputedMask,
    padded: &Padded,
    masks: &[Vec<f32>],
    covered: &[bool],
    read: &impl Fn(&InputRead) -> Vec<f32>,
) -> Vec<f32> {
    let reads: Vec<Vec<f32>> = mask.reads.iter().map(read).collect();
    let mut weights = vec![1.0_f32; padded.pixels()];
    let (mut samples, mut work) = (vec![0.0_f32; reads.len()], Vec::new());
    let mut shape: Vec<f32> = (0..padded.pixels())
        .map(|at| {
            if !covered[at] || reads.iter().any(|plane| !plane[at].is_finite()) {
                weights[at] = 0.0;
                return 0.0;
            }
            for (sample, plane) in samples.iter_mut().zip(&reads) {
                *sample = plane[at];
            }
            let shaped = mask.shaped(&samples, &mut work);
            if mask.reach == 1.0 {
                shaped
            } else {
                shaped.powf(mask.reach.clamp(0.05, 20.0))
            }
        })
        .collect();
    if mask.grow != 0.0 {
        shape = crate::grow::grown(&shape, padded.width, padded.height, mask.grow, |at| {
            weights[at] > 0.0
        });
    }
    if mask.smoothing > 0.0 {
        let sigma = f64::from(mask.smoothing);
        let blur = |plane: &[f32]| {
            seiza_imgproc::blur::gaussian_blur_f32(
                plane,
                padded.width,
                padded.height,
                seiza_imgproc::blur::auto_ksize_f32(sigma),
                sigma,
                BorderMode::Reflect,
            )
        };
        // Uncovered pixels enter the blur as 0 with no weight, so the
        // blurred values over the blurred weights are the weighted mean of
        // the covered neighbours. Dividing everywhere, not only where some
        // pixel is uncovered, keeps a tile's pixels the same whatever other
        // tiles hold.
        let blurred = blur(&shape);
        let blurred_weights = blur(&weights);
        shape = blurred
            .iter()
            .zip(&blurred_weights)
            .map(|(value, weight)| {
                if *weight > 0.0 {
                    (value / weight).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect();
    }
    let painted = |index: Option<usize>| index.and_then(|index| masks.get(index));
    if let Some(added) = painted(mask.added) {
        shape
            .iter_mut()
            .zip(added)
            .for_each(|(value, add)| *value = value.max(*add));
    }
    if let Some(removed) = painted(mask.removed) {
        shape
            .iter_mut()
            .zip(removed)
            .for_each(|(value, remove)| *value *= 1.0 - remove);
    }
    if mask.inverted {
        shape.iter_mut().for_each(|value| *value = 1.0 - *value);
    }
    shape
}

/// What the layers blended so far leave at one pixel, at a step in the
/// stack or at the top: the blend, and the picture beneath each group it is
/// in, outermost first.
#[derive(Clone, Copy, Debug, Default)]
struct Blended {
    color: [f32; 3],
    beneath: [[f32; 3]; crate::picture::MAX_GROUP_DEPTH],
    /// How many groups the layers so far are inside.
    depth: usize,
    /// How many groups past [`crate::picture::MAX_GROUP_DEPTH`] are open;
    /// their members blend into the group around them.
    flattened: usize,
}

/// How much of a layer applies at one pixel of the padded area: its
/// opacity, within its mask, the mask of the layer it is clipped to and its
/// computed mask.
fn layer_cover(
    layer: &crate::picture::Layer,
    masks: &[Vec<f32>],
    computed: &[Vec<f32>],
    at: usize,
) -> f32 {
    let painted = |mask: Option<usize>| {
        mask.and_then(|mask| masks.get(mask))
            .map_or(1.0, |mask| mask[at])
    };
    let mut cover = layer.opacity.clamp(0.0, 1.0) * painted(layer.mask) * painted(layer.clip);
    if let Some(mask) = layer.computed.and_then(|mask| computed.get(mask)) {
        cover *= mask[at];
    }
    cover
}

/// The layers in `range` blended at one pixel of the padded area, onto what
/// the layers before them left. A step ends a range, so nothing waits to be
/// blended past its end.
fn combine(
    picture: &Picture,
    layers: &LayerPlanes,
    masks: &[Vec<f32>],
    computed: &[Vec<f32>],
    at: usize,
    range: std::ops::Range<usize>,
    from: Blended,
) -> Blended {
    let space = picture.space;
    let peak = picture.peak();
    let mut color = from.color;
    let mut beneath = from.beneath;
    let mut depth = from.depth;
    let mut flattened = from.flattened;
    let mut waiting = false;
    let mut own = [0.0_f32; 3];
    let mut own_cover = 0.0_f32;
    let mut own_mode = Blend::Normal;
    // For an input layer waiting to be blended: its tint and value, so an
    // added layer is one fused multiply-add per channel, as the recipes
    // have always computed their sums.
    let mut own_parts: Option<([f32; 3], f32)> = None;
    let flush = |color: [f32; 3],
                 own: [f32; 3],
                 cover: f32,
                 mode: Blend,
                 parts: Option<([f32; 3], f32)>| {
        match (mode, parts) {
            (Blend::Add, Some((tint, value))) if cover > 0.0 => {
                if cover >= 1.0 {
                    [0, 1, 2].map(|channel| tint[channel].mul_add(value, color[channel]))
                } else {
                    [0, 1, 2].map(|channel| (tint[channel] * value).mul_add(cover, color[channel]))
                }
            }
            _ => cover_mix(color, blend(mode, color, own, space, peak), cover),
        }
    };
    for (index, layer) in picture
        .layers
        .iter()
        .enumerate()
        .take(range.end)
        .skip(range.start)
    {
        let cover = if layers.is_drawn(index, at) {
            layer_cover(layer, masks, computed, at)
        } else {
            0.0
        };
        if let LayerKind::Adjustment(adjustment) = layer.kind
            && layer.own
        {
            if waiting {
                let cover = cover * RangeMask::weight_of(layer.range, space.luma(own));
                own = cover_mix(own, adjusted(own, adjustment, space), cover);
                own_parts = None;
            }
            continue;
        }
        if waiting {
            color = flush(color, own, own_cover, own_mode, own_parts.take());
            waiting = false;
        }
        match &layer.kind {
            LayerKind::Solid { color: solid } => {
                own = *solid;
                own_cover = cover;
                own_mode = layer.blend;
                waiting = true;
            }
            // A group nested past the deepest kept is flattened: its
            // members blend into the group around it, and its end does
            // nothing.
            LayerKind::GroupEnd if flattened > 0 => flattened -= 1,
            LayerKind::GroupEnd if depth > 0 => {
                own = color;
                own_cover = cover * RangeMask::weight_of(layer.range, space.luma(color));
                own_mode = layer.blend;
                waiting = true;
                depth -= 1;
                color = beneath[depth];
            }
            // An end with no start ends nothing.
            LayerKind::GroupEnd => {}
            LayerKind::GroupBegin if depth == crate::picture::MAX_GROUP_DEPTH => flattened += 1,
            LayerKind::GroupBegin => {
                beneath[depth] = color;
                depth += 1;
                color = [0.0; 3];
            }
            LayerKind::Adjustment(adjustment) => {
                let cover = cover * RangeMask::weight_of(layer.range, space.luma(color));
                color = cover_mix(color, adjusted(color, *adjustment, space), cover);
            }
            // A step works on the whole area at the end of a range.
            LayerKind::Step(_) => {}
            LayerKind::Luminance { read, target } => {
                let value = read
                    .as_ref()
                    .and_then(|_| layers.values[index].as_ref())
                    .map(|values| values[at]);
                let cover =
                    cover * value.map_or(1.0, |value| RangeMask::weight_of(layer.range, value));
                color = luminance(color, value, *target, cover, space);
            }
            LayerKind::Input { color: tint, .. } => {
                let value = layers.values[index]
                    .as_ref()
                    .map_or(0.0, |values| values[at]);
                own = tint.map(|channel| channel * value);
                own_parts = Some((*tint, value));
                own_cover = cover * RangeMask::weight_of(layer.range, value);
                own_mode = layer.blend;
                waiting = true;
            }
        }
    }
    if waiting {
        color = flush(color, own, own_cover, own_mode, own_parts);
    }
    Blended {
        color,
        beneath,
        depth,
        flattened,
    }
}

/// A step in the stack over the padded area's picture, `rgb`, applied as
/// far as `cover` says at each pixel. A heal copies, and a local Tone step
/// measures, the picture as the layers beneath left it.
fn apply_step(
    kind: &FinishKind,
    cover: &[f32],
    rgb: &mut [f32],
    padded: &Padded,
    space: WorkingSpace,
) {
    match kind {
        FinishKind::Heal {
            offset,
            shift,
            matched,
        } => {
            let from = rgb.to_vec();
            for y in 0..padded.height as i64 {
                for x in 0..padded.width as i64 {
                    let at = y as usize * padded.width + x as usize;
                    if cover[at] <= 0.0 {
                        continue;
                    }
                    if let Some(source) = padded.at(x + offset[0], y + offset[1]) {
                        let added = crate::picture::heal_added(
                            *shift,
                            matched.as_deref(),
                            padded.x + x,
                            padded.y + y,
                        );
                        for channel in 0..3 {
                            let copied = from[source * 3 + channel] + added[channel];
                            rgb[at * 3 + channel] = mix(rgb[at * 3 + channel], copied, cover[at]);
                        }
                    }
                }
            }
        }
        FinishKind::Tone(tone) if tone.is_local() => {
            let around =
                crate::tone::neighborhoods(rgb, padded.width, padded.height, tone.windows(), space);
            let measured: Vec<f32> = rgb
                .as_chunks::<3>()
                .0
                .iter()
                .map(|pixel| {
                    if pixel.iter().all(|channel| channel.is_finite()) {
                        space.luma(*pixel)
                    } else {
                        0.0
                    }
                })
                .collect();
            rgb.as_chunks_mut::<3>()
                .0
                .par_iter_mut()
                .enumerate()
                .for_each(|(at, pixel)| {
                    let toned = tone.apply_around(*pixel, measured[at], &around[at], space);
                    *pixel = cover_mix(*pixel, toned, cover[at]);
                });
        }
        FinishKind::Multiscale(step) if step.is_local() => {
            let measured = crate::multiscale::luminances(rgb, space);
            let [radius, fine] = step.windows();
            let around = crate::multiscale::surroundings(
                &measured,
                padded.width,
                padded.height,
                radius,
                fine,
            );
            let step = step.resolved();
            rgb.as_chunks_mut::<3>()
                .0
                .par_iter_mut()
                .enumerate()
                .for_each(|(at, pixel)| {
                    let mapped = step.apply_around(*pixel, measured[at], &around[at], space);
                    *pixel = cover_mix(*pixel, mapped, cover[at]);
                });
        }
        FinishKind::Unsharp(step) if step.is_local() => {
            let measured = crate::multiscale::luminances(rgb, space);
            let around = crate::sharpen::surroundings(&measured, padded.width, padded.height, step);
            let step = step.resolved();
            rgb.as_chunks_mut::<3>()
                .0
                .par_iter_mut()
                .enumerate()
                .for_each(|(at, pixel)| {
                    let sharpened = step.apply_around(*pixel, measured[at], &around[at], space);
                    *pixel = cover_mix(*pixel, sharpened, cover[at]);
                });
        }
        FinishKind::Glow(step) if step.is_local() => {
            let around = crate::glow::surroundings(rgb, padded.width, padded.height, step);
            let step = step.resolved();
            rgb.as_chunks_mut::<3>()
                .0
                .par_iter_mut()
                .enumerate()
                .for_each(|(at, pixel)| {
                    let lit = step.apply_around(*pixel, around[at]);
                    *pixel = cover_mix(*pixel, lit, cover[at]);
                });
        }
        FinishKind::ColorNoise(step) if step.is_local() => {
            let around = crate::color_noise::surroundings(rgb, padded.width, padded.height, step);
            let step = step.resolved();
            rgb.as_chunks_mut::<3>()
                .0
                .par_iter_mut()
                .enumerate()
                .for_each(|(at, pixel)| {
                    let smoothed = step.apply_around(*pixel, around[at], space);
                    *pixel = cover_mix(*pixel, smoothed, cover[at]);
                });
        }
        FinishKind::LocalEqualization(step) if step.is_local() => {
            let measured = crate::multiscale::luminances(rgb, space);
            let around = crate::equalize::histograms(&measured, padded.width, padded.height, step);
            let step = step.resolved();
            rgb.as_chunks_mut::<3>()
                .0
                .par_iter_mut()
                .enumerate()
                .for_each(|(at, pixel)| {
                    let equalized = step.apply_around(*pixel, &around[at], space);
                    *pixel = cover_mix(*pixel, equalized, cover[at]);
                });
        }
        kind => {
            let adjusted = adjust_finish(kind, rgb, space);
            for (at, (pixel, new)) in rgb
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(adjusted.as_chunks::<3>().0)
                .enumerate()
            {
                *pixel = cover_mix(*pixel, *new, cover[at]);
            }
        }
    }
}

/// A new luminance for `color`, its chromaticity kept, as LRGB composes.
fn luminance(
    color: [f32; 3],
    value: Option<f32>,
    target: LuminanceTarget,
    cover: f32,
    space: WorkingSpace,
) -> [f32; 3] {
    let own = space.luma(color);
    let sum = color[0] + color[1] + color[2];
    let wanted = match (target, value) {
        (LuminanceTarget::Replace, Some(value)) => (1.0 - cover).mul_add(own, cover * value),
        (LuminanceTarget::Replace, None) => own,
        (LuminanceTarget::Super, Some(value)) => value + sum,
        (LuminanceTarget::Super, None) => sum,
    };
    let scaled = if own > 1.0e-8 && wanted.is_finite() {
        let scale = wanted / own;
        color.map(|channel| channel * scale)
    } else {
        [wanted; 3]
    };
    match target {
        // Replacement weighs the cover in its target already.
        LuminanceTarget::Replace => scaled,
        LuminanceTarget::Super => cover_mix(color, scaled, cover),
    }
}

/// The Finish steps over the padded area. A heal copies the picture as the
/// steps before it left it, heals left out.
fn finish(
    picture: &Picture,
    padded: &Padded,
    masks: &[Vec<f32>],
    combined: Vec<f32>,
    read: &dyn Fn(&InputRead) -> Vec<f32>,
) -> Vec<f32> {
    if picture.finish.is_empty() {
        return combined;
    }
    let mut out = combined.clone();
    let mut plain = combined;
    for step in picture.finish_steps(&picture.step_peaks()).iter() {
        // A range mask reads the picture as the steps before left it.
        let ranged: Option<Vec<f32>> = step.range.map(|range| {
            out.as_chunks::<3>()
                .0
                .iter()
                .map(|pixel| range.weight(picture.space.luma(*pixel)))
                .collect()
        });
        let cover = |at: usize| {
            step.opacity.clamp(0.0, 1.0)
                * step
                    .mask
                    .and_then(|mask| masks.get(mask))
                    .map_or(1.0, |mask| mask[at])
                * ranged.as_ref().map_or(1.0, |weights| weights[at])
        };
        match &step.kind {
            FinishKind::Heal {
                offset,
                shift,
                matched,
            } => {
                let from = plain.clone();
                for y in 0..padded.height as i64 {
                    for x in 0..padded.width as i64 {
                        let at = y as usize * padded.width + x as usize;
                        let applies = cover(at);
                        if applies <= 0.0 {
                            continue;
                        }
                        if let Some(source) = padded.at(x + offset[0], y + offset[1]) {
                            let added = crate::picture::heal_added(
                                *shift,
                                matched.as_deref(),
                                padded.x + x,
                                padded.y + y,
                            );
                            for channel in 0..3 {
                                let copied = from[source * 3 + channel] + added[channel];
                                out[at * 3 + channel] = mix(out[at * 3 + channel], copied, applies);
                            }
                        }
                    }
                }
            }
            FinishKind::Tone(tone) if tone.is_local() => {
                // The neighborhoods are of the picture as the steps before
                // left it, heals left out, as a heal's source is.
                let around = crate::tone::neighborhoods(
                    &plain,
                    padded.width,
                    padded.height,
                    tone.windows(),
                    picture.space,
                );
                let measured: Vec<f32> = plain
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|pixel| {
                        if pixel.iter().all(|channel| channel.is_finite()) {
                            picture.space.luma(*pixel)
                        } else {
                            0.0
                        }
                    })
                    .collect();
                for buffer in [&mut out, &mut plain] {
                    buffer
                        .as_chunks_mut::<3>()
                        .0
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(at, pixel)| {
                            let toned =
                                tone.apply_around(*pixel, measured[at], &around[at], picture.space);
                            *pixel = cover_mix(*pixel, toned, cover(at));
                        });
                }
            }
            FinishKind::Multiscale(step) if step.is_local() => {
                // The surroundings are of the picture as the steps before
                // left it, heals left out, as a local Tone step's are.
                let measured = crate::multiscale::luminances(&plain, picture.space);
                let [radius, fine] = step.windows();
                let around = crate::multiscale::surroundings(
                    &measured,
                    padded.width,
                    padded.height,
                    radius,
                    fine,
                );
                let step = step.resolved();
                for buffer in [&mut out, &mut plain] {
                    buffer
                        .as_chunks_mut::<3>()
                        .0
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(at, pixel)| {
                            let mapped =
                                step.apply_around(*pixel, measured[at], &around[at], picture.space);
                            *pixel = cover_mix(*pixel, mapped, cover(at));
                        });
                }
            }
            FinishKind::Unsharp(step) if step.is_local() => {
                // The surroundings are of the picture as the steps before
                // left it, heals left out, as a local Tone step's are.
                let measured = crate::multiscale::luminances(&plain, picture.space);
                let around =
                    crate::sharpen::surroundings(&measured, padded.width, padded.height, step);
                let step = step.resolved();
                for buffer in [&mut out, &mut plain] {
                    buffer
                        .as_chunks_mut::<3>()
                        .0
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(at, pixel)| {
                            let sharpened =
                                step.apply_around(*pixel, measured[at], &around[at], picture.space);
                            *pixel = cover_mix(*pixel, sharpened, cover(at));
                        });
                }
            }
            FinishKind::Glow(step) if step.is_local() => {
                // The glow is of the picture as the steps before left it,
                // heals left out, as a local Tone step's surroundings are.
                let around = crate::glow::surroundings(&plain, padded.width, padded.height, step);
                let step = step.resolved();
                for buffer in [&mut out, &mut plain] {
                    buffer
                        .as_chunks_mut::<3>()
                        .0
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(at, pixel)| {
                            let lit = step.apply_around(*pixel, around[at]);
                            *pixel = cover_mix(*pixel, lit, cover(at));
                        });
                }
            }
            FinishKind::ColorNoise(step) if step.is_local() => {
                // The surroundings are of the picture as the steps before
                // left it, heals left out, as a glow's are.
                let around =
                    crate::color_noise::surroundings(&plain, padded.width, padded.height, step);
                let step = step.resolved();
                for buffer in [&mut out, &mut plain] {
                    buffer
                        .as_chunks_mut::<3>()
                        .0
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(at, pixel)| {
                            let smoothed = step.apply_around(*pixel, around[at], picture.space);
                            *pixel = cover_mix(*pixel, smoothed, cover(at));
                        });
                }
            }
            FinishKind::LocalEqualization(step) if step.is_local() => {
                // The windows are of the picture as the steps before left
                // it, heals left out, as a glow's light is.
                let measured = crate::multiscale::luminances(&plain, picture.space);
                let around =
                    crate::equalize::histograms(&measured, padded.width, padded.height, step);
                let step = step.resolved();
                for buffer in [&mut out, &mut plain] {
                    buffer
                        .as_chunks_mut::<3>()
                        .0
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(at, pixel)| {
                            let equalized = step.apply_around(*pixel, &around[at], picture.space);
                            *pixel = cover_mix(*pixel, equalized, cover(at));
                        });
                }
            }
            kind => {
                // Pixel math reads its inputs beside the picture.
                let planes: Option<Vec<Vec<f32>>> = match kind {
                    FinishKind::PixelMath(step) => Some(step.reads.iter().map(read).collect()),
                    _ => None,
                };
                for buffer in [&mut out, &mut plain] {
                    let adjusted = match (kind, &planes) {
                        (FinishKind::PixelMath(step), Some(planes)) => {
                            step.apply_planes(buffer, planes)
                        }
                        _ => adjust_finish(kind, buffer, picture.space),
                    };
                    for (at, (pixel, new)) in buffer
                        .as_chunks_mut::<3>()
                        .0
                        .iter_mut()
                        .zip(adjusted.as_chunks::<3>().0)
                        .enumerate()
                    {
                        *pixel = cover_mix(*pixel, *new, cover(at));
                    }
                }
            }
        }
    }
    out
}

/// A Finish step that maps each pixel alone, over interleaved RGB.
fn adjust_finish(kind: &FinishKind, rgb: &[f32], space: WorkingSpace) -> Vec<f32> {
    match kind {
        FinishKind::Stretch(plan) => {
            // Uncovered pixels are NaN in the output whatever a stretch
            // gives them; stretch them as black.
            let finite: Vec<f32> = rgb
                .iter()
                .map(|value| if value.is_finite() { *value } else { 0.0 })
                .collect();
            plan.apply_f32(&finite, 3).unwrap_or(finite)
        }
        FinishKind::Tone(tone) => rgb
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|pixel| tone.apply(*pixel, space))
            .collect(),
        FinishKind::Curves(amount) => rgb
            .iter()
            .map(|value| contrast_curve(*value, *amount))
            .collect(),
        FinishKind::Saturation(amount) => rgb
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|pixel| saturated(*pixel, *amount, space))
            .collect(),
        FinishKind::ToneCurve(curve) => {
            let curve = curve.resolved();
            rgb.as_chunks::<3>()
                .0
                .iter()
                .flat_map(|pixel| curve.apply(*pixel, space))
                .collect()
        }
        FinishKind::ColorMixer(mixer) => {
            let (mixer, ok) = (mixer.resolved(), crate::grade::Oklab::of(space));
            rgb.as_chunks::<3>()
                .0
                .iter()
                .flat_map(|pixel| mixer.apply(*pixel, &ok))
                .collect()
        }
        FinishKind::ColorGrading(grading) => {
            let (grading, ok) = (grading.resolved(), crate::grade::Oklab::of(space));
            rgb.as_chunks::<3>()
                .0
                .iter()
                .flat_map(|pixel| grading.apply(*pixel, &ok))
                .collect()
        }
        FinishKind::Multiscale(step) => {
            let step = step.resolved();
            rgb.as_chunks::<3>()
                .0
                .iter()
                .flat_map(|pixel| step.apply(*pixel, space))
                .collect()
        }
        FinishKind::WhiteBalance(balance) if balance.is_identity() => rgb.to_vec(),
        FinishKind::WhiteBalance(balance) => {
            let gains = balance.gains(space);
            rgb.as_chunks::<3>()
                .0
                .iter()
                .flat_map(|pixel| crate::white_balance::apply_gains(*pixel, gains))
                .collect()
        }
        // With no reads at hand, an input a pixel math names is 0. The
        // renderer applies the step where it has them.
        FinishKind::PixelMath(step) => step.apply_planes(rgb, &[]),
        FinishKind::RollOff(step) => rgb
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|pixel| step.apply(*pixel))
            .collect(),
        // One of these that changes the picture reads each pixel's
        // surroundings, and is applied where they are measured.
        FinishKind::Unsharp(_)
        | FinishKind::Glow(_)
        | FinishKind::ColorNoise(_)
        | FinishKind::LocalEqualization(_)
        | FinishKind::Heal { .. } => rgb.to_vec(),
    }
}

fn saturated(color: [f32; 3], amount: f32, space: WorkingSpace) -> [f32; 3] {
    let luminance = space.luma(color);
    color.map(|channel| mix(luminance, channel, amount).max(0.0))
}

/// How a layer's color combines with what is beneath it, before opacity.
/// `peak` is the brightest value the picture shows: screen works up to it,
/// so values above SDR white keep their order under a screened layer.
fn blend(
    mode: Blend,
    below: [f32; 3],
    layer: [f32; 3],
    space: WorkingSpace,
    peak: f32,
) -> [f32; 3] {
    match mode {
        Blend::Normal => layer,
        Blend::Screen => {
            let peak = peak.max(1.0);
            [0, 1, 2].map(|channel| screen(below[channel], layer[channel], peak))
        }
        Blend::Add => [
            below[0] + layer[0],
            below[1] + layer[1],
            below[2] + layer[2],
        ],
        Blend::Multiply => [
            below[0] * layer[0],
            below[1] * layer[1],
            below[2] * layer[2],
        ],
        Blend::Lighten => [
            below[0].max(layer[0]),
            below[1].max(layer[1]),
            below[2].max(layer[2]),
        ],
        Blend::Darken => [
            below[0].min(layer[0]),
            below[1].min(layer[1]),
            below[2].min(layer[2]),
        ],
        Blend::Luminance => {
            let shift = space.luma(layer) - space.luma(below);
            below.map(|channel| (channel + shift).max(0.0))
        }
        Blend::SoftLight => [0, 1, 2].map(|channel| soft_light(below[channel], layer[channel])),
        Blend::Overlay => [0, 1, 2].map(|channel| overlay(below[channel], layer[channel])),
    }
}

/// The most a black point is raised to. At 1 no value would be left
/// between the black point and SDR white.
pub(crate) const MOST_BLACK_POINT: f32 = 0.999;

/// Soft light of `layer` over `below`, by the W3C compositing formula. A
/// layer of 0.5 changes nothing. A value at or above SDR white is kept,
/// as the formula keeps 1.
pub(crate) fn soft_light(below: f32, layer: f32) -> f32 {
    if below >= 1.0 {
        return below;
    }
    let below = below.max(0.0);
    let layer = layer.clamp(0.0, 1.0);
    if layer <= 0.5 {
        below - (1.0 - 2.0 * layer) * below * (1.0 - below)
    } else {
        let lifted = if below <= 0.25 {
            ((16.0 * below - 12.0) * below + 4.0) * below
        } else {
            below.sqrt()
        };
        below + (2.0 * layer - 1.0) * (lifted - below)
    }
}

/// Overlay of `layer` over `below`: multiply under mid gray and screen
/// above it. A layer of 0.5 changes nothing. A value at or above SDR
/// white is kept, as the formula keeps 1.
pub(crate) fn overlay(below: f32, layer: f32) -> f32 {
    if below >= 1.0 {
        return below;
    }
    let below = below.max(0.0);
    let layer = layer.clamp(0.0, 1.0);
    if below <= 0.5 {
        2.0 * below * layer
    } else {
        1.0 - 2.0 * (1.0 - below) * (1.0 - layer)
    }
}

/// `value` with the black point raised to `black`: 0 at or beneath it, and
/// the values up to SDR white spread over the whole range. A value above
/// SDR white is kept.
pub(crate) fn black_point(value: f32, black: f32) -> f32 {
    if value >= 1.0 {
        return value;
    }
    let black = black.clamp(0.0, MOST_BLACK_POINT);
    ((value - black) / (1.0 - black)).max(0.0)
}

/// Screen over the range 0 to `peak`: `peak · (1 − (1 − a/peak)(1 − b/peak))`.
/// At a peak of 1 it is the usual screen. Above SDR white it keeps what is
/// beneath: a bright core under a star layer stays brighter where it was
/// brighter, rather than every value meeting at 1.
pub(crate) fn screen(below: f32, layer: f32, peak: f32) -> f32 {
    let below = below.clamp(0.0, peak);
    let layer = layer.clamp(0.0, peak);
    peak - (peak - below) * (peak - layer) / peak
}

fn adjusted(color: [f32; 3], adjustment: Adjustment, space: WorkingSpace) -> [f32; 3] {
    match adjustment {
        Adjustment::Exposure(stops) => color.map(|channel| channel * stops.exp2()),
        Adjustment::Curves(amount) => color.map(|channel| contrast_curve(channel, amount)),
        Adjustment::Saturation(amount) => saturated(color, amount, space),
        Adjustment::GreenReduction(amount) => {
            let [red, green, blue] = color;
            let excess = (green - red.max(blue)).max(0.0);
            [red, green - amount.clamp(0.0, 1.0) * excess, blue]
        }
        Adjustment::BlackPoint(black) => color.map(|channel| black_point(channel, black)),
    }
}

/// One brush segment over a mask: a capsule whose coverage falls off from
/// `radius * hardness` to `radius`, blended over what the mask holds.
fn draw_segment(mask: &mut [f32], padded: &Padded, segment: &Segment) {
    let radius = segment.radius.max(0.0);
    if radius <= 0.0 {
        return;
    }
    let left = segment.from[0].min(segment.to[0]) - radius;
    let right = segment.from[0].max(segment.to[0]) + radius;
    let top = segment.from[1].min(segment.to[1]) - radius;
    let bottom = segment.from[1].max(segment.to[1]) + radius;
    let clip = |value: f32, origin: i64, length: usize| {
        (value.floor() as i64 - origin).clamp(0, length as i64) as usize
    };
    let (x0, x1) = (
        clip(left, padded.x, padded.width),
        clip(right.ceil() + 1.0, padded.x, padded.width),
    );
    let (y0, y1) = (
        clip(top, padded.y, padded.height),
        clip(bottom.ceil() + 1.0, padded.y, padded.height),
    );
    for y in y0..y1 {
        for x in x0..x1 {
            // The pixel's center in the picture's coordinates.
            let doc = [
                (padded.x + x as i64) as f32 + 0.5,
                (padded.y + y as i64) as f32 + 0.5,
            ];
            let coverage = segment.coverage(doc);
            if coverage <= 0.0 {
                continue;
            }
            let at = y * padded.width + x;
            mask[at] = segment.painted(mask[at], coverage);
        }
    }
}

/// A gradient over a mask: its coverage at each pixel's center, blended
/// over what the mask holds. A gradient covers the whole picture, so every
/// pixel of the area is drawn.
fn draw_gradient(mask: &mut [f32], padded: &Padded, gradient: &MaskPart) {
    use rayon::prelude::*;
    mask.par_chunks_mut(padded.width)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, value) in row.iter_mut().enumerate() {
                let doc = [
                    (padded.x + x as i64) as f32 + 0.5,
                    (padded.y + y as i64) as f32 + 0.5,
                ];
                *value = gradient.painted(*value, gradient.coverage(doc));
            }
        });
}

/// `color` and `layer` mixed by `cover`: `layer` itself where it covers in
/// full, so a fully covering layer keeps its exact samples.
fn cover_mix(color: [f32; 3], layer: [f32; 3], cover: f32) -> [f32; 3] {
    if cover >= 1.0 {
        layer
    } else if cover <= 0.0 {
        color
    } else {
        [
            mix(color[0], layer[0], cover),
            mix(color[1], layer[1], cover),
            mix(color[2], layer[2], cover),
        ]
    }
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[cfg(test)]
mod tests {
    use super::{black_point, overlay, screen, soft_light};

    #[test]
    fn a_mid_gray_layer_changes_nothing_under_soft_light_or_overlay() {
        for below in [0.0, 0.1, 0.25, 0.4, 0.5, 0.8, 1.0, 2.5] {
            assert!((soft_light(below, 0.5) - below).abs() < 1e-6, "{below}");
            assert!((overlay(below, 0.5) - below).abs() < 1e-6, "{below}");
        }
    }

    #[test]
    fn soft_light_and_overlay_brighten_above_mid_gray_and_darken_beneath_it() {
        for below in [0.1, 0.3, 0.5, 0.7, 0.9] {
            assert!(soft_light(below, 0.8) > below, "{below}");
            assert!(soft_light(below, 0.2) < below, "{below}");
            assert!(overlay(below, 0.8) > below, "{below}");
            assert!(overlay(below, 0.2) < below, "{below}");
        }
    }

    #[test]
    fn soft_light_and_overlay_stay_in_range_and_rise_with_what_is_beneath() {
        for layer in [0.0, 0.2, 0.5, 0.8, 1.0, 1.7] {
            let mut last = (-1.0f32, -1.0f32);
            for step in 0..=120 {
                let below = step as f32 / 100.0;
                let made = (soft_light(below, layer), overlay(below, layer));
                assert!(made.0 >= last.0 - 1e-6 && made.1 >= last.1 - 1e-6);
                assert!(made.0 >= 0.0 && made.1 >= 0.0);
                if below <= 1.0 {
                    assert!(made.0 <= 1.0 + 1e-6 && made.1 <= 1.0 + 1e-6);
                } else {
                    // What is above SDR white is kept.
                    assert_eq!(made, (below, below));
                }
                last = made;
            }
        }
    }

    #[test]
    fn a_raised_black_point_leaves_the_values_above_it_and_keeps_white() {
        assert_eq!(black_point(0.1, 0.2), 0.0);
        assert_eq!(black_point(0.2, 0.2), 0.0);
        assert!((black_point(0.6, 0.2) - 0.5).abs() < 1e-6);
        assert!((black_point(1.0, 0.2) - 1.0).abs() < 1e-6);
        assert_eq!(black_point(1.8, 0.2), 1.8);
        // At 0 nothing changes, and a value past the most is held to it.
        assert_eq!(black_point(0.37, 0.0), 0.37);
        assert!(black_point(0.5, 5.0).is_finite());
    }

    #[test]
    fn a_stroke_at_part_strength_is_that_strength_along_its_whole_length() {
        use crate::ReferenceRegion;
        use crate::picture::{MaskPart, Segment, SegmentBlend};
        let paint_mask = |segments: &[Segment], region| {
            let parts: Vec<MaskPart> = segments.iter().copied().map(MaskPart::from).collect();
            crate::render::paint_mask(&parts, region)
        };
        let region = ReferenceRegion {
            x: 0,
            y: 0,
            width: 80,
            height: 40,
        };
        let segment = |from: [f32; 2], to: [f32; 2], value, blend| Segment {
            from,
            to,
            radius: 8.0,
            hardness: 0.5,
            value,
            blend,
        };
        let at = |mask: &[f32], x: usize, y: usize| mask[y * region.width + x];
        // Two segments that meet at (40, 20): where both cover, the mask is
        // raised once.
        let raised = [
            segment([10.0, 20.0], [40.0, 20.0], 0.5, SegmentBlend::Raise),
            segment([40.0, 20.0], [70.0, 20.0], 0.5, SegmentBlend::Raise),
        ];
        let mask = paint_mask(&raised, region);
        for x in [12, 30, 40, 41, 60] {
            assert!((at(&mask, x, 20) - 0.5).abs() < 1e-6, "{x}");
        }
        assert_eq!(at(&mask, 40, 2), 0.0);
        // Moved toward the value in place of raised, the same two add up
        // where they meet.
        let toward: Vec<Segment> = raised
            .iter()
            .map(|segment| Segment {
                blend: SegmentBlend::Toward,
                ..*segment
            })
            .collect();
        assert!((at(&paint_mask(&toward, region), 40, 20) - 0.5).abs() < 1e-6);
        let soft = paint_mask(&toward, region);
        let once = paint_mask(&toward[..1], region);
        assert!(at(&soft, 40, 13) > at(&once, 40, 13));
        // Raised, the soft edge where they meet is the fuller of the two.
        let alone = [0, 1].map(|one| at(&paint_mask(&raised[one..one + 1], region), 40, 13));
        assert!((at(&mask, 40, 13) - alone[0].max(alone[1])).abs() < 1e-6);
        // Raising does not lower a mask that is fuller, and an eraser at
        // part strength lowers it to its level and raises nothing.
        let mut full = vec![segment(
            [10.0, 20.0],
            [70.0, 20.0],
            1.0,
            SegmentBlend::Toward,
        )];
        full.push(raised[0]);
        assert!((at(&paint_mask(&full, region), 30, 20) - 1.0).abs() < 1e-6);
        full.push(segment(
            [40.0, 5.0],
            [40.0, 35.0],
            0.25,
            SegmentBlend::Lower,
        ));
        let erased = paint_mask(&full, region);
        assert!((at(&erased, 40, 20) - 0.25).abs() < 1e-6);
        assert!((at(&erased, 20, 20) - 1.0).abs() < 1e-6);
        assert_eq!(at(&erased, 40, 2), 0.0);
    }

    #[test]
    fn a_contrast_curve_keeps_what_is_above_white() {
        use super::contrast_curve;
        // Up to white, as before: the ends and the middle stay, and a
        // positive amount steepens the middle.
        for amount in [-1.0, -0.4, 0.0, 0.4, 1.0] {
            assert!((contrast_curve(0.5, amount) - 0.5).abs() < 1e-6);
        }
        assert_eq!(contrast_curve(0.0, 0.6), 0.0);
        assert_eq!(contrast_curve(1.0, 0.6), 1.0);
        assert!(contrast_curve(0.75, 0.6) > 0.75 && contrast_curve(0.25, 0.6) < 0.25);
        assert_eq!(contrast_curve(-0.2, 0.6), 0.0);
        // Above white a positive amount passes the value, so the curve
        // meets it at white and the headroom keeps its order.
        assert_eq!(contrast_curve(1.4, 0.6), 1.4);
        assert_eq!(contrast_curve(2.2, 1.0), 2.2);
        assert!(contrast_curve(0.999, 1.0) < contrast_curve(1.001, 1.0));
        // A negative amount draws it toward mid gray along the line the
        // values beneath follow.
        let flat = |x: f32| contrast_curve(x, -0.5);
        assert!((flat(2.0) - (2.0 + (0.5 - 2.0) * 0.25)).abs() < 1e-6);
        assert!(((flat(2.0) - flat(1.0)) - (flat(1.0) - flat(0.0))).abs() < 1e-6);
        assert!(flat(2.0) > flat(1.5) && flat(1.5) > flat(1.0));
    }

    #[test]
    fn below_white_curves_up_to_white_and_passes_the_headroom() {
        use crate::picture::{Transfer, TransferStage};
        let curve = seiza_stretch::ResolvedCurve::Mtf {
            shadows: 0.0,
            midtone: 0.25,
            highlights: 1.0,
        };
        let mut samples = [0.0, 0.25, 1.0, 1.5, 2.0];
        Transfer::of([TransferStage::BelowWhite(curve)]).apply(&mut samples);
        assert_eq!(samples[0], 0.0);
        assert!((samples[1] - 0.5).abs() < 1e-6, "{samples:?}");
        assert_eq!(&samples[2..], &[1.0, 1.5, 2.0]);
    }

    #[test]
    fn screen_works_up_to_the_peak_and_is_the_usual_screen_at_one() {
        // At a peak of 1 it is 1 - (1 - a)(1 - b).
        assert!((screen(0.5, 0.5, 1.0) - 0.75).abs() < 1e-6);
        assert_eq!(screen(1.0, 0.3, 1.0), 1.0);
        // Above SDR white, a brighter value beneath stays brighter, and a
        // layer of 0 leaves it as it is.
        let peak = 2.45;
        assert!((screen(2.0, 0.0, peak) - 2.0).abs() < 1e-6);
        assert!(screen(2.0, 1.0, peak) > screen(1.5, 1.0, peak));
        assert!(screen(2.0, 1.0, peak) > 2.0 && screen(2.0, 1.0, peak) <= peak);
        assert_eq!(screen(peak, 1.0, peak), peak);
    }
}
