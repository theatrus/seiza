//! The GPU compositor without a window: a picture rendered from a
//! [`Source`] into a [`Sink`], tile by tile, as [`crate::render::render`]
//! renders it on the CPU.

use super::{DrawArea, GpuCompositor, GpuInput, GpuScene, GpuView, TileDraw};
use crate::picture::Picture;
use crate::render::{PaddedPlanes, Plan, RenderOptions, Sink, Source};
use crate::{Error, ReferenceRegion, Result};

/// A GPU device to render on.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl GpuContext {
    /// A device on the system's GPU, or `None` when it has none wgpu can
    /// use. Of the adapters that can draw the compositor's textures (see
    /// [`Self::adapter_is_usable`]), the fastest kind: a discrete GPU, then
    /// an integrated one, then a virtual one, then a CPU. Not simply
    /// wgpu's choice: on Linux it prefers an integrated GPU through OpenGL,
    /// which cannot render to full floats, to Mesa's software Vulkan, which
    /// can.
    ///
    /// On Windows, build wgpu with its `static-dxc` feature, or have
    /// `dxcompiler.dll` on the path. Without either, wgpu compiles the
    /// shaders with FXC, which takes minutes and has compiled them wrongly.
    pub fn new() -> Option<Self> {
        pollster::block_on(async {
            let instance = wgpu::Instance::default();
            let adapter = instance
                .enumerate_adapters(wgpu::Backends::all())
                .await
                .into_iter()
                .filter(Self::adapter_is_usable)
                // A stable sort: within a kind, wgpu's own order of backends.
                .min_by_key(|adapter| match adapter.get_info().device_type {
                    wgpu::DeviceType::DiscreteGpu => 0,
                    wgpu::DeviceType::IntegratedGpu => 1,
                    wgpu::DeviceType::VirtualGpu => 2,
                    wgpu::DeviceType::Cpu => 3,
                    wgpu::DeviceType::Other => 4,
                })?;
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("seiza compose"),
                    required_limits: adapter.limits(),
                    ..Default::default()
                })
                .await
                .ok()?;
            Some(Self { device, queue })
        })
    }

    /// Whether `adapter` can draw what the compositor draws: half-float
    /// masks it renders, blends and filters, full-float pictures and
    /// measurements it renders and reads, and the full-float layered maps it
    /// reads. Not every adapter can: Mesa's software OpenGL (llvmpipe), for
    /// one, cannot render to full floats, and wgpu then panics on the first
    /// draw. [`Self::new`] checks; check a host's adapter before
    /// [`Self::from_device`].
    pub fn adapter_is_usable(adapter: &wgpu::Adapter) -> bool {
        use wgpu::{TextureFormatFeatureFlags as Flags, TextureUsages as Usages};
        let has = |format: wgpu::TextureFormat, usages: Usages, flags: Flags| {
            let features = adapter.get_texture_format_features(format);
            features.allowed_usages.contains(usages) && features.flags.contains(flags)
        };
        let drawn = Usages::RENDER_ATTACHMENT | Usages::TEXTURE_BINDING;
        [
            super::MASK_FORMAT,
            super::SMOOTHED_FORMAT,
            super::HEALED_FORMAT,
        ]
        .into_iter()
        .all(|format| has(format, drawn, Flags::BLENDABLE | Flags::FILTERABLE))
            && has(super::COMBINED_FORMAT, drawn, Flags::empty())
            && has(super::LOCAL_FORMAT, drawn, Flags::empty())
            && has(
                super::LAYERED_MAP_FORMAT,
                Usages::TEXTURE_BINDING | Usages::COPY_DST,
                Flags::empty(),
            )
    }

    /// The device and queue, for this crate's own GPU checks.
    #[cfg(test)]
    pub(crate) fn parts(&self) -> (&wgpu::Device, &wgpu::Queue) {
        (&self.device, &self.queue)
    }

    /// A context on a device and queue the host already has.
    pub fn from_device(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
        }
    }
}

/// Renders `region` of `picture` on the GPU, as [`crate::render::render`]
/// renders it on the CPU: in tiles of `options.tile`, each with the margin
/// its masks and heals read, reflected at the region's edge. Inputs go to
/// the GPU as half floats, divided by their largest sample in the region.
/// An uncovered pixel is `NaN`, as on the CPU.
pub fn render_gpu(
    picture: &Picture,
    source: &dyn Source,
    region: ReferenceRegion,
    sink: &dyn Sink,
    context: &GpuContext,
    options: &RenderOptions<'_>,
) -> Result<()> {
    render_gpu_inset(picture, source, region, sink, context, options, 0, false)
}

/// [`render_gpu`], with each tile drawn in a viewport `inset` pixels inside
/// targets that much larger on every side, as a canvas draws a picture in
/// part of its window. With `coarsely`, the smoothed masks may be worked
/// out at half the drawn size, as a canvas asks
/// ([`GpuCompositor::draw_coarsely`]).
#[allow(clippy::too_many_arguments)]
fn render_gpu_inset(
    picture: &Picture,
    source: &dyn Source,
    region: ReferenceRegion,
    sink: &dyn Sink,
    context: &GpuContext,
    options: &RenderOptions<'_>,
    inset: usize,
    coarsely: bool,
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
    // Finish steps past what one draw holds are drawn as steps on the
    // stack, whose reaches add up, so a tile takes the larger margin.
    let plan = {
        let finish = Plan::new(picture);
        let stacked = Plan::new(&super::stack_finish(picture));
        if stacked.margin > finish.margin {
            stacked
        } else {
            finish
        }
    };
    // Each input's largest sample in the region: what a texel of 1 stands
    // for.
    let mut scales = vec![f32::MIN_POSITIVE; plan.inputs.len()];
    for row in (region.y..region.y + region.height).step_by(256) {
        let strip = ReferenceRegion {
            x: region.x,
            y: row,
            width: region.width,
            height: 256.min(region.y + region.height - row),
        };
        for (scale, input) in scales.iter_mut().zip(&plan.inputs) {
            for sample in source.read(*input, strip)? {
                if sample.is_finite() {
                    *scale = scale.max(sample);
                }
            }
        }
    }
    let largest_input = plan.inputs.iter().copied().max().unwrap_or(0);
    let mut placed = vec![
        GpuInput {
            layer: 0,
            scale: 1.0
        };
        largest_input + 1
    ];
    for (layer, (input, scale)) in plan.inputs.iter().zip(&scales).enumerate() {
        placed[*input] = GpuInput {
            layer,
            scale: *scale,
        };
    }
    let scene = GpuScene::new(picture, &placed);
    let mut compositor = GpuCompositor::new(
        &context.device,
        &context.queue,
        wgpu::TextureFormat::Rgba32Float,
    );
    compositor.draw_coarsely(coarsely);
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
    for (done, tile) in tiles.iter().enumerate() {
        if options.stop.is_some_and(|stop| stop()) {
            return Err(Error::Cancelled);
        }
        let pixels = draw_tile(
            &mut compositor,
            &scene,
            &plan,
            &scales,
            source,
            region,
            *tile,
            context,
            inset,
        )?;
        sink.put(*tile, &pixels)?;
        if let Some(progress) = options.progress {
            progress((done + 1) as f32 / tiles.len() as f32);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn draw_tile(
    compositor: &mut GpuCompositor,
    scene: &GpuScene,
    plan: &Plan,
    scales: &[f32],
    source: &dyn Source,
    region: ReferenceRegion,
    tile: ReferenceRegion,
    context: &GpuContext,
    inset: usize,
) -> Result<Vec<f32>> {
    let PaddedPlanes {
        planes,
        origin,
        width,
        height,
    } = plan.padded_planes(source, region, tile)?;
    // A picture drawn layer by layer is covered everywhere; any other,
    // where every input has a sample.
    let covered: Vec<bool> = (0..width * height)
        .map(|at| plan.each_layer || planes.iter().all(|plane| plane[at].is_finite()))
        .collect();
    // The inputs as the GPU reads them: one layer each, divided by its
    // scale, within 0 to 1, and below 0 where the input has no sample.
    let layers = planes.len().max(1);
    let mut bits = Vec::with_capacity(width * height * layers);
    for (plane, scale) in planes.iter().zip(scales) {
        bits.extend(plane.iter().map(|sample| {
            let value = if sample.is_finite() {
                (sample / scale).clamp(0.0, 1.0)
            } else {
                super::NO_SAMPLE
            };
            half::f16::from_f32(value).to_bits()
        }));
    }
    bits.resize(width * height * layers, 0);
    let texture = context.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("compose inputs"),
        size: wgpu::Extent3d {
            width: width as u32,
            height: height as u32,
            depth_or_array_layers: layers as u32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    context.queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&bits),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width as u32 * 2),
            rows_per_image: Some(height as u32),
        },
        texture.size(),
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let inputs = context
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compose inputs"),
            layout: compositor.tile_layout(),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
    let across = width + 2 * inset;
    let targets = compositor.targets(across as u32, (height + 2 * inset) as u32);
    let left = origin[0] as f32;
    let top = origin[1] as f32;
    let whole = [inset as u32, inset as u32, width as u32, height as u32];
    compositor.draw(
        scene,
        Some(0),
        &targets,
        GpuView {
            center: [
                origin[0] as f64 + width as f64 / 2.0,
                origin[1] as f64 + height as f64 / 2.0,
            ],
            zoom: 1.0,
        },
        DrawArea {
            viewport: whole,
            scissor: whole,
        },
        &[TileDraw {
            inputs: &inputs,
            rect: [left, top, left + width as f32, top + height as f32],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
        }],
        &[],
        0.0,
        true,
    );
    let row_bytes = (across as u32 * 16).next_multiple_of(256);
    let buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("compose readback"),
        size: u64::from(row_bytes) * (height + 2 * inset) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = context
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        targets.finished.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_bytes),
                rows_per_image: None,
            },
        },
        targets.finished.size(),
    );
    context.queue.submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    context
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| Error::Color(format!("the GPU did not finish: {error}")))?;
    let mapped = buffer
        .slice(..)
        .get_mapped_range()
        .map_err(|error| Error::Color(format!("the GPU's result could not be read: {error}")))?;
    let margin = plan.margin;
    let mut out = Vec::with_capacity(tile.width * tile.height * 3);
    for row in 0..tile.height {
        let start = (row + margin + inset) * row_bytes as usize;
        let line: &[f32] = bytemuck::cast_slice(&mapped[start..start + across * 16]);
        for column in 0..tile.width {
            let at = (row + margin) * width + column + margin;
            if covered[at] {
                let texel = &line[(column + margin + inset) * 4..(column + margin + inset) * 4 + 3];
                out.extend_from_slice(texel);
            } else {
                out.extend_from_slice(&[f32::NAN; 3]);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{GpuContext, render_gpu_inset};
    use crate::heal::{HealMatch, KNOTS};
    use crate::picture::{
        ComputedMask, FinishKind, FinishStep, InputRead, Layer, LayerHeal, Picture, Segment,
        Transfer, TransferStage,
    };
    use crate::render::{ImageSink, ImageSource, RenderOptions, render_image};
    use crate::{LinearImage, ReferenceRegion};
    use std::sync::Arc;

    /// What a heal of a stroke from `from` to `to` with `radius` adds: a
    /// surface that waves by `size` along the stroke and differs between
    /// its sides and its channels.
    fn matched(from: [f32; 2], to: [f32; 2], radius: f32, size: f32) -> Arc<HealMatch> {
        let delta = [to[0] - from[0], to[1] - from[1]];
        let span = delta[0].hypot(delta[1]);
        let axis = [delta[0] / span, delta[1] / span];
        let mut surface = HealMatch::level([0.0; 3]);
        surface.origin = [from[0] - axis[0] * radius, from[1] - axis[1] * radius];
        surface.axis = axis;
        surface.length = span + 2.0 * radius;
        surface.half_width = radius;
        for (side, values) in surface.sides.iter_mut().enumerate() {
            for (knot, value) in values.iter_mut().enumerate() {
                let along = knot as f32 / (KNOTS - 1) as f32;
                *value = std::array::from_fn(|channel| {
                    size * ((along * 9.0 + channel as f32).sin() + 0.5 * side as f32 - 0.2)
                });
            }
        }
        Arc::new(surface)
    }

    /// A matched heal adds its surface at the picture's pixel, wherever the
    /// viewport is in the targets: a heal of the finished picture, one of a
    /// layer's samples and one of a layer's stretched values, drawn in a
    /// viewport inside larger targets, match the CPU render.
    #[test]
    fn matched_heals_in_an_inset_viewport_match_the_cpu() {
        let Some(context) = GpuContext::new() else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let (width, height) = (240, 180);
        let mut data: Vec<f32> = (0..width * height)
            .map(|index| {
                let (x, y) = ((index % width) as f32, (index / width) as f32);
                0.1 + 0.3 * (x * 0.03).sin().abs() + 0.2 * (y * 0.05).cos().abs()
            })
            .collect();
        data[0] = 1.0;
        let image = LinearImage::new(width, height, 1, data).unwrap();
        let strokes = [
            ([60.0, 50.0], [110.0, 60.0]),
            ([150.0, 40.0], [190.0, 70.0]),
            ([80.0, 120.0], [160.0, 130.0]),
        ];
        let radius = 14.0;
        let surface = |stroke: usize| {
            let (from, to) = strokes[stroke];
            Some(matched(from, to, radius, 0.05))
        };
        let read = InputRead::new(
            0,
            Transfer::of([TransferStage::Curve(seiza_stretch::ResolvedCurve::Mtf {
                shadows: 0.0,
                midtone: 0.3,
                highlights: 1.0,
            })]),
        );
        let picture = Picture {
            layers: vec![Layer::added(read, [1.0, 0.8, 0.6])],
            computed: Vec::new(),
            masks: strokes
                .iter()
                .map(|(from, to)| {
                    vec![
                        Segment {
                            from: *from,
                            to: *to,
                            radius,
                            hardness: 0.4,
                            value: 1.0,
                            ..Segment::default()
                        }
                        .into(),
                    ]
                })
                .collect(),
            heals: vec![
                LayerHeal {
                    layer: 0,
                    before_transfer: true,
                    offset: [9, 6],
                    shift: 0.0,
                    matched: surface(0),
                    mask: 0,
                },
                LayerHeal {
                    layer: 0,
                    before_transfer: false,
                    offset: [-8, 7],
                    shift: 0.0,
                    matched: surface(1),
                    mask: 1,
                },
            ],
            finish: vec![FinishStep {
                kind: FinishKind::Heal {
                    offset: [7, -9],
                    shift: [0.0; 3],
                    matched: surface(2),
                },
                opacity: 1.0,
                mask: Some(2),
                range: None,
            }],
            space: crate::space::WorkingSpace::default(),
            headroom: 0.0,
            cover: Default::default(),
        };
        let source = ImageSource::new(vec![&image]).unwrap();
        let region = ReferenceRegion {
            x: 0,
            y: 0,
            width,
            height,
        };
        let options = RenderOptions {
            tile: 256,
            ..RenderOptions::default()
        };
        let cpu = render_image(&picture, &source, region, &options)
            .unwrap()
            .data;
        for inset in [0, 37] {
            let sink = ImageSink::new(region);
            render_gpu_inset(
                &picture, &source, region, &sink, &context, &options, inset, false,
            )
            .unwrap();
            let gpu = sink.into_image().unwrap().data;
            let mut gaps: Vec<f32> = cpu.iter().zip(&gpu).map(|(a, b)| (a - b).abs()).collect();
            gaps.sort_by(f32::total_cmp);
            let mean = gaps.iter().sum::<f32>() / gaps.len() as f32;
            let p99 = gaps[(gaps.len() - 1) * 99 / 100];
            eprintln!("matched heals, inset {inset}: mean {mean:e}, p99 {p99:e}");
            assert!(
                mean < 1e-3 && p99 < 5e-3,
                "inset {inset}: mean {mean:e}, p99 {p99:e}"
            );
        }
    }

    /// Masks smoothed at half the drawn size stay close to those smoothed
    /// at full size and to the CPU render, with the viewport at an even
    /// place, at an odd one and across tiles. A blur narrower than two
    /// pixels is left at full size, and its draw does not change.
    #[test]
    fn masks_smoothed_coarsely_stay_close_to_those_smoothed_at_full_size() {
        let Some(context) = GpuContext::new() else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let (width, height) = (301, 227);
        let plane = |phase: f32| {
            let mut data: Vec<f32> = (0..width * height)
                .map(|index| {
                    let (x, y) = ((index % width) as f32, (index / width) as f32);
                    // A slow wave with pixel noise on it, which smoothing
                    // is there to take out of a mask.
                    let noise = ((x * 12.9898 + y * 78.233 + phase).sin() * 43_758.547).fract();
                    0.25 + 0.2 * (x * 0.04 + phase).sin() * (y * 0.05).cos() + 0.04 * noise
                })
                .collect();
            data[0] = 1.0;
            LinearImage::new(width, height, 1, data).unwrap()
        };
        let images = [plane(0.0), plane(1.7)];
        let read = |input: usize| InputRead::new(input, Transfer::identity());
        let picture = |smoothing: f32| {
            let mut masked = Layer::added(read(1), [0.2, 0.9, 0.7]);
            masked.computed = Some(0);
            Picture {
                layers: vec![Layer::added(read(0), [1.0, 0.5, 0.2]), masked],
                computed: vec![ComputedMask::foraxx(vec![read(0), read(1)], smoothing)],
                masks: Vec::new(),
                heals: Vec::new(),
                finish: Vec::new(),
                space: crate::space::WorkingSpace::default(),
                headroom: 0.0,
                cover: Default::default(),
            }
        };
        let source = ImageSource::new(images.iter().collect()).unwrap();
        let region = ReferenceRegion {
            x: 0,
            y: 0,
            width,
            height,
        };
        let options = RenderOptions {
            tile: 128,
            ..RenderOptions::default()
        };
        let drawn = |picture: &Picture, inset: usize, coarsely: bool| {
            let sink = ImageSink::new(region);
            render_gpu_inset(
                picture, &source, region, &sink, &context, &options, inset, coarsely,
            )
            .unwrap();
            sink.into_image().unwrap().data
        };
        let gap = |a: &[f32], b: &[f32]| {
            let mut gaps: Vec<f32> = a.iter().zip(b).map(|(a, b)| (a - b).abs()).collect();
            gaps.sort_by(f32::total_cmp);
            (
                gaps.iter().sum::<f32>() / gaps.len() as f32,
                gaps[(gaps.len() - 1) * 99 / 100],
                gaps[gaps.len() - 1],
            )
        };
        let smoothed = picture(4.0);
        let cpu = render_image(&smoothed, &source, region, &options)
            .unwrap()
            .data;
        for inset in [0, 37] {
            let full = drawn(&smoothed, inset, false);
            let coarse = drawn(&smoothed, inset, true);
            let (mean, p99, largest) = gap(&full, &coarse);
            eprintln!(
                "coarse and full, inset {inset}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
            );
            assert!(
                mean < 2e-4 && p99 < 1e-3 && largest < 1e-2,
                "inset {inset}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
            );
            let (mean, p99, largest) = gap(&cpu, &coarse);
            eprintln!(
                "coarse and the CPU, inset {inset}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
            );
            assert!(
                mean < 5e-3 && p99 < 3e-2,
                "inset {inset}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
            );
        }
        let narrow = picture(1.5);
        assert_eq!(drawn(&narrow, 0, false), drawn(&narrow, 0, true));
    }

    /// The means over a local step's wide window, worked out at a part of
    /// the drawn size, stay close to those at full size and to the CPU
    /// render: a Tone step with Clarity and Dehaze, a multiscale step, and
    /// a glow's Gaussian, with the viewport at an even place, at an odd one
    /// and across tiles.
    #[test]
    fn wide_windows_measured_coarsely_stay_close_to_those_at_full_size() {
        use crate::multiscale::Multiscale;
        use crate::tone::Tone;
        let Some(context) = GpuContext::new() else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let (width, height) = (333, 251);
        let mut data: Vec<f32> = (0..width * height)
            .map(|index| {
                let (x, y) = ((index % width) as f32, (index / width) as f32);
                let noise = ((x * 12.9898 + y * 78.233).sin() * 43_758.547).fract();
                let glow = (-((x - 160.0).powi(2) + (y - 120.0).powi(2)) / 3000.0).exp();
                0.15 + 0.5 * glow + 0.1 * (x * 0.05).sin() * (y * 0.04).cos() + 0.03 * noise
            })
            .collect();
        data[0] = 1.0;
        let image = LinearImage::new(width, height, 1, data).unwrap();
        let read = InputRead::new(0, Transfer::identity());
        let picture = |kind: FinishKind| Picture {
            layers: vec![Layer::added(read.clone(), [1.0, 0.8, 0.6])],
            computed: Vec::new(),
            masks: Vec::new(),
            heals: Vec::new(),
            finish: vec![FinishStep {
                kind,
                opacity: 1.0,
                mask: None,
                range: None,
            }],
            space: crate::space::WorkingSpace::default(),
            headroom: 0.0,
            cover: Default::default(),
        };
        let source = ImageSource::new(vec![&image]).unwrap();
        let region = ReferenceRegion {
            x: 0,
            y: 0,
            width,
            height,
        };
        let options = RenderOptions {
            tile: 128,
            ..RenderOptions::default()
        };
        let gap = |a: &[f32], b: &[f32]| {
            let mut gaps: Vec<f32> = a.iter().zip(b).map(|(a, b)| (a - b).abs()).collect();
            gaps.sort_by(f32::total_cmp);
            (
                gaps.iter().sum::<f32>() / gaps.len() as f32,
                gaps[(gaps.len() - 1) * 99 / 100],
                gaps[gaps.len() - 1],
            )
        };
        let steps = [
            (
                "Tone",
                FinishKind::Tone(Tone {
                    clarity: 0.6,
                    dehaze: 0.4,
                    shadows: 0.3,
                    ..Tone::default()
                }),
            ),
            (
                "Multiscale",
                FinishKind::Multiscale(Multiscale {
                    amount: 1.0,
                    starts_at: 0.2,
                    detail: 0.5,
                    ..Multiscale::hdr()
                }),
            ),
            (
                "Multiscale on dark structure",
                FinishKind::Multiscale(Multiscale {
                    amount: 1.0,
                    protect_below: 0.05,
                    ..Multiscale::dark()
                }),
            ),
            (
                "Clarity over a window of its own",
                FinishKind::Tone(Tone {
                    clarity: 0.8,
                    clarity_scale: 120.0,
                    shadows: 0.3,
                    ..Tone::default()
                }),
            ),
            // A Gaussian of 20 pixels is worked out at a quarter of the
            // size, one of 9 at a half.
            (
                "Glow",
                FinishKind::Glow(crate::glow::Glow {
                    amount: 1.0,
                    radius: 20.0,
                    black_point: 0.2,
                }),
            ),
            (
                "Color noise reduction",
                FinishKind::ColorNoise(crate::color_noise::ColorNoise {
                    amount: 1.0,
                    radius: 12.0,
                    protect_above: 1.0,
                }),
            ),
            (
                "Local histogram equalization",
                FinishKind::LocalEqualization(crate::equalize::LocalEqualization {
                    amount: 1.0,
                    limit: 2.0,
                    radius: 64.0,
                }),
            ),
            (
                "Glow, a narrower one",
                FinishKind::Glow(crate::glow::Glow {
                    amount: 1.0,
                    radius: 9.0,
                    black_point: 0.3,
                }),
            ),
        ];
        for (name, kind) in steps {
            let picture = picture(kind);
            let cpu = render_image(&picture, &source, region, &options)
                .unwrap()
                .data;
            for inset in [0, 37] {
                let drawn = |coarsely: bool| {
                    let sink = ImageSink::new(region);
                    render_gpu_inset(
                        &picture, &source, region, &sink, &context, &options, inset, coarsely,
                    )
                    .unwrap();
                    sink.into_image().unwrap().data
                };
                let (full, coarse) = (drawn(false), drawn(true));
                let (mean, p99, largest) = gap(&full, &coarse);
                eprintln!(
                    "{name}, coarse and full, inset {inset}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
                );
                assert!(
                    mean > 0.0 && mean < 1e-3 && p99 < 5e-3,
                    "{name}, inset {inset}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
                );
                let (mean, p99, largest) = gap(&cpu, &coarse);
                eprintln!(
                    "{name}, coarse and the CPU, inset {inset}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
                );
                let (full_mean, full_p99, _) = gap(&cpu, &full);
                eprintln!("{name}, full and the CPU: mean {full_mean:e}, p99 {full_p99:e}");
                assert!(
                    mean < 2e-3 && p99 < 1e-2,
                    "{name}, inset {inset}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
                );
            }
        }
    }
}
