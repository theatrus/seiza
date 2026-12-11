//! The GPU compositor draws what the CPU compositor draws, within the
//! precision of its half-float inputs and tables. The CPU render is the
//! reference. Without a GPU wgpu can use, these tests pass without checking.

#![cfg(feature = "gpu")]

mod common;

use common::{everything, plane, plane_without, whole};
use seiza_compose::gpu::{GpuContext, render_gpu};
use seiza_compose::picture::Picture;
use seiza_compose::render::{ImageSink, ImageSource, RenderOptions, render_image};
use seiza_stacking::LinearImage;

/// How far apart two renders are over pixels both cover: the mean, the
/// 99th percentile and the largest difference of any channel.
fn gap(cpu: &[f32], gpu: &[f32]) -> (f64, f32, f32) {
    let mut differences: Vec<f32> = cpu
        .iter()
        .zip(gpu)
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .map(|(a, b)| (a - b).abs())
        .collect();
    differences.sort_by(f32::total_cmp);
    let mean = differences
        .iter()
        .map(|value| f64::from(*value))
        .sum::<f64>()
        / differences.len().max(1) as f64;
    let at = |share: f64| differences[((differences.len() - 1) as f64 * share) as usize];
    (mean, at(0.99), at(1.0))
}

/// The CPU and GPU renders of `picture`, or `None` without a GPU.
fn both(picture: &Picture, images: &[&LinearImage]) -> Option<(Vec<f32>, Vec<f32>)> {
    let context = GpuContext::new()?;
    let source = ImageSource::new(images.to_vec()).unwrap();
    let region = whole(images[0]);
    let options = RenderOptions {
        tile: 256,
        ..RenderOptions::default()
    };
    let cpu = render_image(picture, &source, region, &options)
        .unwrap()
        .data;
    let sink = ImageSink::new(region);
    render_gpu(picture, &source, region, &sink, &context, &options).unwrap();
    let gpu = sink.into_image().unwrap().data;
    for (a, b) in cpu.iter().zip(&gpu) {
        assert_eq!(
            a.is_nan(),
            b.is_nan(),
            "a pixel is covered in one render only"
        );
    }
    Some((cpu, gpu))
}

fn inputs() -> [LinearImage; 3] {
    let (width, height) = (520, 390);
    [
        plane(width, height, 1, true),
        plane(width, height, 2, false),
        plane(width, height, 3, false),
    ]
}

#[test]
fn layers_masks_heals_and_finishing_match_the_cpu() {
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let mut picture = everything();
    // Smoothing is the GPU's own approximation; the next test covers it.
    picture.computed[0].smoothing = 0.0;
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("unsmoothed: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 1e-3 && p99 < 5e-3,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

#[test]
fn a_picture_drawn_layer_by_layer_matches_the_cpu() {
    use seiza_compose::picture::{Cover, InputRead, Layer, LayerKind, LuminanceTarget, Transfer};
    let (width, height) = (300, 200);
    // Red and green are one color, blue is added light, and a luminance
    // lights them. Each lacks samples somewhere, and none has one in the
    // last columns.
    let inputs = [
        plane_without(width, height, 1, 0..40),
        plane_without(width, height, 2, 250..300),
        plane_without(width, height, 3, 100..120),
        plane_without(width, height, 4, 180..200),
    ];
    let mut inputs = inputs;
    for input in [0, 2, 3] {
        for row in 0..height {
            inputs[input].data[row * width..][290..300].fill(f32::NAN);
        }
    }
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let read = |input: usize| InputRead::new(input, Transfer::identity());
    for together in [Vec::new(), vec![vec![0, 1]], vec![vec![0, 1], vec![1, 3]]] {
        let picture = Picture {
            layers: vec![
                Layer::added(read(0), [1.0, 0.0, 0.0]),
                Layer::added(read(1), [0.0, 1.0, 0.0]),
                Layer::added(read(2), [0.0, 0.0, 1.0]),
                Layer::new(LayerKind::Luminance {
                    read: Some(read(3)),
                    target: LuminanceTarget::Super,
                }),
            ],
            cover: Cover::EachLayer {
                together: together.clone(),
            },
            ..Picture::default()
        };
        let Some((cpu, gpu)) = both(&picture, &images) else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let (mean, p99, largest) = gap(&cpu, &gpu);
        eprintln!("together {together:?}: mean {mean:e}, p99 {p99:e}, max {largest:e}");
        assert!(
            mean < 1e-3 && largest < 5e-3,
            "together {together:?}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
        // Where no input has a sample the pixel is black, on both.
        let none = (50 * width + 295) * 3;
        assert_eq!(cpu[none..none + 3], [0.0, 0.0, 0.0]);
        assert_eq!(gpu[none..none + 3], [0.0, 0.0, 0.0]);
        // Where red has none and green is drawn with it, neither is drawn.
        if !together.is_empty() {
            let at = (50 * width + 20) * 3;
            assert_eq!(gpu[at..at + 2], [0.0, 0.0]);
        }
    }
}

#[test]
fn smoothed_masks_stay_close_to_the_cpu() {
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let Some((cpu, gpu)) = both(&everything(), &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("smoothed: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 5e-3 && p99 < 3e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// Reads through one transfer of one input share a stretch-table row, so
/// a mask that reads what its layers show takes no row of its own. A
/// picture with more reads than the rows hold is drawn in batches.
#[test]
fn reads_share_stretch_rows_and_more_than_the_rows_hold_go_in_batches() {
    use seiza_compose::gpu::{GpuInput, GpuScene, LAYER_ROWS, MAX_LAYERS};
    use seiza_compose::picture::{ComputedMask, InputRead, Layer, Transfer, TransferStage};
    let read = |row: usize| InputRead::new(0, Transfer::of([TransferStage::Scale(row as f32)]));
    let place = [GpuInput {
        layer: 0,
        scale: 1.0,
    }];
    let mut picture = Picture {
        layers: (0..MAX_LAYERS)
            .map(|row| Layer::added(read(row), [1.0; 3]))
            .collect(),
        ..Picture::default()
    };
    // Every row is taken by a layer; a mask that reads two of them fits.
    picture
        .computed
        .push(ComputedMask::foraxx(vec![read(0), read(5)], 0.0));
    picture.layers[0].computed = Some(0);
    assert_eq!(
        GpuScene::new(&picture, &place).left_out,
        Vec::<String>::new()
    );
    // A mask through a transfer no layer uses needs a row of its own: the
    // rows left after the layers' take masks until none is left.
    let spare = LAYER_ROWS - MAX_LAYERS;
    for mask in 0..=spare / 2 {
        let first = MAX_LAYERS + 2 * mask;
        picture.computed.push(ComputedMask::foraxx(
            vec![read(first), read(first + 1)],
            0.0,
        ));
    }
    // Each layer limited by one of them, so every mask is needed.
    for mask in 1..picture.computed.len() {
        picture.layers[mask].computed = Some(mask);
    }
    // More rows than one draw holds: the layers are drawn in batches, and
    // nothing is left out.
    let scene = GpuScene::new(&picture, &place);
    assert!(scene.batches() > 1, "drawn in one batch");
    assert_eq!(scene.left_out, Vec::<String>::new());
}

/// Two Tone steps that read neighborhoods, each over the picture the one
/// before left: the GPU measures each in its own layer, as the CPU does.
#[test]
fn two_local_tone_steps_match_the_cpu() {
    use seiza_compose::picture::{FinishKind, FinishStep};
    use seiza_compose::tone::Tone;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let mut picture = everything();
    picture.computed[0].smoothing = 0.0;
    picture.finish.push(FinishStep {
        kind: FinishKind::Tone(Tone {
            clarity: -0.6,
            highlights: 0.5,
            dehaze: -0.4,
            ..Tone::default()
        }),
        opacity: 0.8,
        mask: None,
        range: None,
    });
    let place: Vec<seiza_compose::gpu::GpuInput> = (0..3)
        .map(|layer| seiza_compose::gpu::GpuInput { layer, scale: 1.0 })
        .collect();
    assert_eq!(
        seiza_compose::gpu::GpuScene::new(&picture, &place).left_out,
        Vec::<String>::new()
    );
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("two local steps: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 1e-3 && p99 < 5e-3,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// A Tone step whose Texture and Clarity have scales of their own, in the
/// Finish stage and in the stack: the GPU measures Clarity's window in a
/// layer of its own where another control reads the usual one, and in its
/// place where none does, and matches the CPU either way.
#[test]
fn tone_steps_with_scales_match_the_cpu() {
    use seiza_compose::gpu::{GpuInput, GpuScene};
    use seiza_compose::picture::{FinishKind, FinishStep, Layer, LayerKind};
    use seiza_compose::tone::Tone;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let place: Vec<GpuInput> = (0..3).map(|layer| GpuInput { layer, scale: 1.0 }).collect();
    let alone = Tone {
        clarity: 0.9,
        clarity_scale: 110.0,
        texture: 0.6,
        texture_scale: 8.0,
        ..Tone::default()
    };
    let beside = Tone {
        shadows: 0.5,
        dehaze: 0.3,
        clarity: -0.7,
        clarity_scale: 14.0,
        ..Tone::default()
    };
    let picture = |kind: Tone, stacked: bool| {
        let mut picture = everything();
        picture.computed[0].smoothing = 0.0;
        picture.finish.clear();
        if stacked {
            picture
                .layers
                .push(Layer::new(LayerKind::Step(FinishKind::Tone(kind))));
        } else {
            picture.finish.push(FinishStep {
                kind: FinishKind::Tone(kind),
                opacity: 0.9,
                mask: None,
                range: None,
            });
        }
        picture
    };
    for (name, kind, stacked) in [
        ("Clarity alone", alone, false),
        ("Clarity beside Shadows", beside, false),
        ("Clarity alone, in the stack", alone, true),
        ("Clarity beside Shadows, in the stack", beside, true),
    ] {
        let with = picture(kind, stacked);
        assert_eq!(
            GpuScene::new(&with, &place).left_out,
            Vec::<String>::new(),
            "{name}"
        );
        let Some((cpu, gpu)) = both(&with, &images) else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let (mean, p99, largest) = gap(&cpu, &gpu);
        eprintln!("{name}: mean {mean:e}, p99 {p99:e}, max {largest:e}");
        assert!(
            mean < 1e-3 && p99 < 5e-3,
            "{name}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
        // The scale is what the comparison is of: with Clarity's usual one
        // the picture is another.
        let usual = Tone {
            clarity_scale: Tone::default().clarity_scale,
            ..kind
        };
        let (without, _) = both(&picture(usual, stacked), &images).unwrap();
        let (moved, _, _) = gap(&without, &cpu);
        assert!(moved > 10.0 * mean, "{name}: the scale moved it {moved:e}");
    }
}

/// A picture with headroom of its own makes its Tone steps HDR ones, on the
/// GPU as on the CPU.
#[test]
fn a_picture_s_headroom_makes_its_tone_hdr() {
    use seiza_compose::picture::FinishKind;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let mut picture = everything();
    picture.computed[0].smoothing = 0.0;
    picture.headroom = 2.0;
    for step in &mut picture.finish {
        if let FinishKind::Tone(tone) = &mut step.kind {
            tone.hdr = false;
            tone.exposure = 1.5;
        }
    }
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let above = cpu.iter().filter(|value| **value > 1.0).count();
    assert!(above > 100, "the picture reaches above SDR white: {above}");
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("picture headroom: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 2e-3 && p99 < 1e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// Curves after the steps that lift an HDR picture's highlights keeps what
/// is above SDR white, as a step on the picture and as an adjustment layer,
/// on the GPU as on the CPU.
#[test]
fn curves_keep_an_hdr_picture_s_highlights() {
    use seiza_compose::picture::{Adjustment, FinishKind, FinishStep, Layer, LayerKind};
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let mut lifted = everything();
    lifted.computed[0].smoothing = 0.0;
    lifted.headroom = 2.0;
    for step in &mut lifted.finish {
        if let FinishKind::Tone(tone) = &mut step.kind {
            tone.hdr = false;
            tone.exposure = 1.5;
        }
    }
    let above = |values: &[f32]| values.iter().filter(|value| **value > 1.0).count();
    let Some((before, _)) = both(&lifted, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let lit = above(&before);
    assert!(lit > 100, "the picture reaches above SDR white: {lit}");
    for (name, amount) in [("steeper", 0.6_f32), ("flatter", -0.4)] {
        // As a step on the picture.
        let mut stepped = lifted.clone();
        stepped.finish.push(FinishStep {
            kind: FinishKind::Curves(amount),
            opacity: 1.0,
            mask: None,
            range: None,
        });
        // As an adjustment layer over every layer.
        let mut adjusted = lifted.clone();
        adjusted
            .layers
            .push(Layer::new(LayerKind::Adjustment(Adjustment::Curves(
                amount,
            ))));
        for (kind, picture) in [("step", &stepped), ("adjustment", &adjusted)] {
            let (cpu, gpu) = both(picture, &images).unwrap();
            let kept = above(&cpu);
            eprintln!("{name} {kind}: {kept} of {lit} values above white");
            if kind == "step" && amount > 0.0 {
                // A steeper curve passes every value above white as it is.
                assert_eq!(kept, lit, "{name} {kind}");
            }
            let (mean, p99, largest) = gap(&cpu, &gpu);
            assert!(
                mean < 2e-3 && p99 < 1e-2,
                "{name} {kind}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
            );
        }
    }
}

/// An HDR Tone step's highlights above SDR white are drawn on the GPU as
/// the CPU renders them.
#[test]
fn an_hdr_tone_step_matches_the_cpu() {
    use seiza_compose::picture::FinishKind;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let mut picture = everything();
    picture.computed[0].smoothing = 0.0;
    for step in &mut picture.finish {
        if let FinishKind::Tone(tone) = &mut step.kind {
            tone.hdr = true;
            tone.headroom = 2.0;
            tone.exposure = 1.5;
        }
    }
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let above = cpu.iter().filter(|value| **value > 1.0).count();
    // The picture keeps within its peak, on both; NaN marks a pixel the
    // picture does not cover.
    let peak = seiza_compose::tone::extended_srgb_encode(4.0);
    assert!(
        cpu.iter()
            .chain(&gpu)
            .filter(|value| !value.is_nan())
            .all(|value| *value <= peak + 1e-3)
    );
    assert!(above > 100, "the picture reaches above SDR white: {above}");
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("hdr: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 2e-3 && p99 < 1e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// A layer whose transfer is an HDR layered stretch, with its core
/// compression and contrast recovery reading maps of the whole picture, is
/// drawn on the GPU as the CPU renders it.
#[test]
fn a_layered_stretch_matches_the_cpu() {
    use seiza_compose::picture::{
        InputRead, Layer, LayerKind, LayeredStage, Transfer, TransferStage,
    };
    use seiza_stretch::{
        ColorStrategy, LayeredHdr, LayeredHdrParams, LayeredParams, ResolvedCurve, StretchConfig,
        StretchModel, reduce_luminance,
    };
    use std::sync::Arc;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let image = &inputs[0];
    let config = StretchConfig {
        model: StretchModel::LayeredHdr(LayeredHdrParams {
            layered: LayeredParams {
                contrast_recovery: 0.6,
                scale_separation: 64,
                ..LayeredParams::default()
            },
            hdr: LayeredHdr {
                headroom: 2.0,
                core_threshold: 60.0,
                core_compression: 0.3,
                core_scale: 8.0,
                ..LayeredHdr::default()
            },
        }),
        color_strategy: ColorStrategy::Linked,
        max_analysis_samples: 200_000,
    };
    let finite: Vec<f32> = image
        .data
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let plan = config.resolve_for(&finite, 1).unwrap();
    let ResolvedCurve::Layered(layered) = plan.curves()[0] else {
        panic!("not a layered curve");
    };
    let (reduced, width, height) = reduce_luminance(&image.data, image.width, image.height);
    let maps = Arc::new(layered.measure(&reduced, width, height));
    assert!(!maps.core.is_empty() && !maps.large.is_empty());
    let stage = LayeredStage::new(layered, maps);
    let picture = Picture {
        layers: vec![Layer::new(LayerKind::Input {
            read: InputRead::new(0, Transfer::of([TransferStage::Layered(stage)])),
            color: [1.0, 0.8, 0.6],
            curve: 0.0,
        })],
        headroom: 2.0,
        ..Picture::default()
    };
    let place: Vec<seiza_compose::gpu::GpuInput> = (0..3)
        .map(|layer| seiza_compose::gpu::GpuInput { layer, scale: 1.0 })
        .collect();
    assert_eq!(
        seiza_compose::gpu::GpuScene::new(&picture, &place).left_out,
        Vec::<String>::new()
    );
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let above = cpu.iter().filter(|value| **value > 1.0).count();
    assert!(above > 50, "the stretch reaches above SDR white: {above}");
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("layered: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 2e-3 && p99 < 1e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// A stretch after a layered HDR one shapes the range up to SDR white and
/// keeps the headroom, on the GPU as on the CPU.
#[test]
fn a_stretch_after_a_layered_hdr_one_keeps_the_headroom_on_the_gpu() {
    use seiza_compose::picture::{
        InputRead, Layer, LayerKind, LayeredStage, Transfer, TransferStage,
    };
    use seiza_stretch::{
        ColorStrategy, LayeredHdr, LayeredHdrParams, LayeredParams, ResolvedCurve, StretchConfig,
        StretchModel, reduce_luminance,
    };
    use std::sync::Arc;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let image = &inputs[0];
    let config = StretchConfig {
        model: StretchModel::LayeredHdr(LayeredHdrParams {
            layered: LayeredParams {
                contrast_recovery: 0.6,
                scale_separation: 64,
                ..LayeredParams::default()
            },
            hdr: LayeredHdr {
                headroom: 2.0,
                core_threshold: 60.0,
                core_compression: 0.3,
                core_scale: 8.0,
                ..LayeredHdr::default()
            },
        }),
        color_strategy: ColorStrategy::Linked,
        max_analysis_samples: 200_000,
    };
    let finite: Vec<f32> = image
        .data
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let plan = config.resolve_for(&finite, 1).unwrap();
    let ResolvedCurve::Layered(layered) = plan.curves()[0] else {
        panic!("not a layered curve");
    };
    let (reduced, width, height) = reduce_luminance(&image.data, image.width, image.height);
    let maps = Arc::new(layered.measure(&reduced, width, height));
    assert!(!maps.core.is_empty() && !maps.large.is_empty());
    let stage = LayeredStage::new(layered, maps);
    let picture = Picture {
        layers: vec![Layer::new(LayerKind::Input {
            read: InputRead::new(
                0,
                Transfer::of([
                    TransferStage::Layered(stage),
                    // A midtones stretch after it, up to SDR white only.
                    TransferStage::BelowWhite(ResolvedCurve::Mtf {
                        shadows: 0.0,
                        midtone: 0.35,
                        highlights: 1.0,
                    }),
                ]),
            ),
            color: [1.0, 0.8, 0.6],
            curve: 0.0,
        })],
        headroom: 2.0,
        ..Picture::default()
    };
    let place: Vec<seiza_compose::gpu::GpuInput> = (0..3)
        .map(|layer| seiza_compose::gpu::GpuInput { layer, scale: 1.0 })
        .collect();
    assert_eq!(
        seiza_compose::gpu::GpuScene::new(&picture, &place).left_out,
        Vec::<String>::new()
    );
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let above = cpu.iter().filter(|value| **value > 1.0).count();
    assert!(above > 50, "the stretch reaches above SDR white: {above}");
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("after layered: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 2e-3 && p99 < 1e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

#[test]
fn a_frame_draws_more_than_four_layered_stretches() {
    use seiza_compose::picture::{
        InputRead, Layer, LayerKind, LayeredStage, Transfer, TransferStage,
    };
    use seiza_stretch::{
        ColorStrategy, LayeredHdr, LayeredHdrParams, LayeredParams, ResolvedCurve, StretchConfig,
        StretchModel, reduce_luminance,
    };
    use std::sync::Arc;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let image = &inputs[0];
    let config = StretchConfig {
        model: StretchModel::LayeredHdr(LayeredHdrParams {
            layered: LayeredParams {
                contrast_recovery: 0.6,
                scale_separation: 64,
                ..LayeredParams::default()
            },
            hdr: LayeredHdr {
                headroom: 2.0,
                core_threshold: 60.0,
                core_compression: 0.3,
                core_scale: 8.0,
                ..LayeredHdr::default()
            },
        }),
        color_strategy: ColorStrategy::Linked,
        max_analysis_samples: 200_000,
    };
    let finite: Vec<f32> = image
        .data
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let plan = config.resolve_for(&finite, 1).unwrap();
    let ResolvedCurve::Layered(layered) = plan.curves()[0] else {
        panic!("not a layered curve");
    };
    let (reduced, width, height) = reduce_luminance(&image.data, image.width, image.height);
    let maps = Arc::new(layered.measure(&reduced, width, height));
    assert!(!maps.core.is_empty() && !maps.large.is_empty());
    let stage = LayeredStage::new(layered, maps);
    // Six bands, each with its layered stretch, as a narrowband picture
    // with RGB stars has.
    let picture = Picture {
        layers: (0..6)
            .map(|_| {
                Layer::new(LayerKind::Input {
                    read: InputRead::new(0, Transfer::of([TransferStage::Layered(stage.clone())])),
                    color: [1.0, 1.0, 1.0],
                    curve: 0.0,
                })
            })
            .collect(),
        headroom: 2.0,
        ..Picture::default()
    };
    let place: Vec<seiza_compose::gpu::GpuInput> = (0..3)
        .map(|layer| seiza_compose::gpu::GpuInput { layer, scale: 1.0 })
        .collect();
    assert_eq!(
        seiza_compose::gpu::GpuScene::new(&picture, &place).left_out,
        Vec::<String>::new()
    );
    let _ = images;
}

/// The same stretch with a sky floor: the sky goes to black on the GPU as
/// on the CPU, and the range above fills to the peak again.
#[test]
fn a_layered_stretch_with_a_sky_floor_matches_the_cpu() {
    use seiza_compose::picture::{
        InputRead, Layer, LayerKind, LayeredStage, Transfer, TransferStage,
    };
    use seiza_stretch::{
        ColorStrategy, LayeredHdr, LayeredHdrParams, LayeredParams, ResolvedCurve, StretchConfig,
        StretchModel, reduce_luminance,
    };
    use std::sync::Arc;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let image = &inputs[0];
    let config = StretchConfig {
        model: StretchModel::LayeredHdr(LayeredHdrParams {
            layered: LayeredParams {
                contrast_recovery: 0.6,
                scale_separation: 64,
                sky_floor: 0.15,
                ..LayeredParams::default()
            },
            hdr: LayeredHdr {
                headroom: 2.0,
                core_threshold: 60.0,
                core_compression: 0.3,
                core_scale: 8.0,
                ..LayeredHdr::default()
            },
        }),
        color_strategy: ColorStrategy::Linked,
        max_analysis_samples: 200_000,
    };
    let finite: Vec<f32> = image
        .data
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let plan = config.resolve_for(&finite, 1).unwrap();
    let ResolvedCurve::Layered(layered) = plan.curves()[0] else {
        panic!("not a layered curve");
    };
    let (reduced, width, height) = reduce_luminance(&image.data, image.width, image.height);
    let maps = Arc::new(layered.measure(&reduced, width, height));
    assert!(!maps.core.is_empty() && !maps.large.is_empty());
    let stage = LayeredStage::new(layered, maps);
    let picture = Picture {
        layers: vec![Layer::new(LayerKind::Input {
            read: InputRead::new(0, Transfer::of([TransferStage::Layered(stage)])),
            color: [1.0, 0.8, 0.6],
            curve: 0.0,
        })],
        headroom: 2.0,
        ..Picture::default()
    };
    let place: Vec<seiza_compose::gpu::GpuInput> = (0..3)
        .map(|layer| seiza_compose::gpu::GpuInput { layer, scale: 1.0 })
        .collect();
    assert_eq!(
        seiza_compose::gpu::GpuScene::new(&picture, &place).left_out,
        Vec::<String>::new()
    );
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let above = cpu.iter().filter(|value| **value > 1.0).count();
    assert!(above > 50, "the stretch reaches above SDR white: {above}");
    // The sky goes to black under the floor.
    let black = cpu.iter().filter(|value| **value == 0.0).count();
    assert!(
        black > cpu.len() / 10,
        "the floor takes the sky to black: {black}"
    );
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("layered with a sky floor: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 2e-3 && p99 < 1e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// A layered stretch that follows another input's luminance and compresses
/// star cores against that luminance's fine blur draws on the GPU as the
/// CPU renders it, with and without the mean of the channels to read in the
/// sky.
#[test]
fn a_layered_stretch_with_guides_matches_the_cpu() {
    use seiza_compose::picture::{
        InputRead, Layer, LayerKind, LayeredStage, Transfer, TransferStage,
    };
    use seiza_stretch::{
        ColorStrategy, LayeredParams, ResolvedCurve, StretchConfig, StretchModel, fine_luminance,
        reduce_luminance,
    };
    use std::sync::Arc;
    let [first, luminance, third] = inputs();
    let fine = LinearImage::new(
        luminance.width,
        luminance.height,
        1,
        fine_luminance(&luminance.data, luminance.width, luminance.height),
    )
    .unwrap();
    let average = LinearImage::new(
        luminance.width,
        luminance.height,
        1,
        (0..luminance.data.len())
            .map(|at| (first.data[at] + luminance.data[at] + third.data[at]) / 3.0)
            .collect(),
    )
    .unwrap();
    let all = [first, luminance, third, fine, average];
    let images: Vec<&LinearImage> = all.iter().collect();
    let guide = &all[1];
    let config = StretchConfig {
        model: StretchModel::Layered(LayeredParams {
            dynamic_range_compression: 0.8,
            contrast_recovery: 0.4,
            scale_separation: 64,
            ..LayeredParams::default()
        }),
        color_strategy: ColorStrategy::Linked,
        max_analysis_samples: 200_000,
    };
    let finite: Vec<f32> = guide
        .data
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let plan = config.resolve_for(&finite, 1).unwrap();
    let ResolvedCurve::Layered(layered) = plan.curves()[0] else {
        panic!("not a layered curve");
    };
    assert!(layered.compresses_star_cores());
    let (reduced, width, height) = reduce_luminance(&guide.data, guide.width, guide.height);
    let maps = Arc::new(layered.measure(&reduced, width, height));
    for (average, inputs) in [(None, vec![0, 1, 3]), (Some(4), vec![0, 1, 3, 4])] {
        let stage = LayeredStage::new(layered, maps.clone())
            .with_guides(Some(1), Some(3))
            .with_average(average);
        let picture = Picture {
            layers: vec![Layer::new(LayerKind::Input {
                read: InputRead::new(0, Transfer::of([TransferStage::Layered(stage)])),
                color: [1.0, 0.0, 0.0],
                curve: 0.0,
            })],
            ..Picture::default()
        };
        assert_eq!(picture.inputs(), inputs);
        let Some((cpu, gpu)) = both(&picture, &images) else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let (mean, p99, largest) = gap(&cpu, &gpu);
        eprintln!("guided, average {average:?}: mean {mean:e}, p99 {p99:e}, max {largest:e}");
        // No speck where the luminance is at the black point: a channel
        // that follows it divides by at least one noise sigma.
        assert!(largest < 0.1, "max {largest:e}");
        assert!(
            mean < 2e-3 && p99 < 1e-2,
            "mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
    }
}

/// Red, green and blue, each following a masked curve of the luminance they
/// share, which a fourth input holds, and in the sky the input `average`
/// when it is given: the fifth holds the mean of the three.
fn channels_following_a_luminance(
    headroom: f32,
    scale: f32,
    average: Option<usize>,
) -> (Picture, [LinearImage; 5]) {
    use seiza_compose::picture::{
        Blend, InputRead, Layer, LayerKind, LuminanceCurveStage, Transfer, TransferStage,
    };
    use seiza_stretch::{HdrTail, HdrTailParams, StretchConfig, StretchModel};
    let [red, green, blue] = inputs();
    // The pixel the red plane does not cover has the luminance of the
    // other two.
    let luminance: Vec<f32> = (0..red.data.len())
        .map(|at| {
            let red = if red.data[at].is_finite() {
                red.data[at]
            } else {
                green.data[at]
            };
            0.2126 * red + 0.7152 * green.data[at] + 0.0722 * blue.data[at]
        })
        .collect();
    let config = StretchConfig {
        model: StretchModel::Masked(Default::default()),
        color_strategy: Default::default(),
        max_analysis_samples: 400_000,
    };
    // The curve works on the luminance times `scale`.
    let read: Vec<f32> = luminance.iter().map(|value| value * scale).collect();
    let curve = config.resolve_for(&read, 1).unwrap().curves()[0];
    let mut sorted = read.clone();
    sorted.sort_by(f32::total_cmp);
    let median = sorted[sorted.len() / 2];
    let mean: Vec<f32> = (0..red.data.len())
        .map(|at| (red.data[at] + green.data[at] + blue.data[at]) / 3.0)
        .collect();
    let tail = (headroom > 0.0)
        .then(|| {
            HdrTail::resolve(
                curve,
                HdrTailParams {
                    headroom: f64::from(headroom),
                    knee: 0.75,
                    white: f64::from(scale),
                    relax: HdrTailParams::default().relax,
                },
            )
        })
        .flatten();
    assert_eq!(tail.is_some(), headroom > 0.0);
    let stage = LuminanceCurveStage::new(curve, 3)
        .with_tail(tail)
        .reading(scale, 0.003 * scale)
        .with_average(average, median);
    let layer = |input: usize, color: [f32; 3]| {
        let mut layer = Layer::new(LayerKind::Input {
            read: InputRead::new(
                input,
                Transfer::of([
                    TransferStage::Scale(scale),
                    TransferStage::LuminanceCurve(stage.clone()),
                    TransferStage::Clamp {
                        low: 0.0,
                        high: stage.peak(),
                    },
                ]),
            ),
            color,
            curve: 0.0,
        });
        layer.blend = Blend::Add;
        layer
    };
    let picture = Picture {
        layers: vec![
            layer(0, [1.0, 0.0, 0.0]),
            layer(1, [0.0, 1.0, 0.0]),
            layer(2, [0.0, 0.0, 1.0]),
        ],
        headroom,
        ..Picture::default()
    };
    let of = |data: Vec<f32>| LinearImage::new(red.width, red.height, 1, data).unwrap();
    let (luminance, mean) = (of(luminance), of(mean));
    (picture, [red, green, blue, luminance, mean])
}

/// Channels that follow a plain curve of a luminance in another input draw
/// on the GPU as the CPU renders them.
#[test]
fn a_curve_of_a_luminance_matches_the_cpu() {
    let (picture, all) = channels_following_a_luminance(0.0, 1.0, None);
    assert_eq!(picture.inputs(), vec![0, 1, 2, 3]);
    let images: Vec<&LinearImage> = all.iter().collect();
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    // The channels differ, so the picture has color to keep.
    let (pixels, _) = cpu.as_chunks::<3>();
    let colored = pixels
        .iter()
        .filter(|pixel| (pixel[0] - pixel[2]).abs() > 0.05)
        .count();
    assert!(colored > pixels.len() / 10, "{colored} colored pixels");
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("curve of a luminance: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(largest < 0.1, "max {largest:e}");
    assert!(
        mean < 2e-3 && p99 < 1e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// The same with the channels and the luminance scaled onto the curve's
/// range, and the curve continued into an HDR picture's headroom.
#[test]
fn a_scaled_curve_of_a_luminance_with_a_tail_matches_the_cpu() {
    let (picture, all) = channels_following_a_luminance(2.0, 0.8, None);
    let images: Vec<&LinearImage> = all.iter().collect();
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let brightest = cpu
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0, f32::max);
    assert!(brightest > 1.05, "brightest {brightest}");
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("scaled, tailed curve of a luminance: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(largest < 0.1, "max {largest:e}");
    assert!(
        mean < 2e-3 && p99 < 1e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// The same with each channel following the mean of the three in the sky,
/// on the curve's range and scaled onto it.
#[test]
fn a_curve_of_a_luminance_with_a_neutral_sky_matches_the_cpu() {
    for (headroom, scale) in [(0.0, 1.0), (2.0, 0.8)] {
        let (plain, _) = channels_following_a_luminance(headroom, scale, None);
        let (picture, all) = channels_following_a_luminance(headroom, scale, Some(4));
        assert_eq!(picture.inputs(), vec![0, 1, 2, 3, 4]);
        let images: Vec<&LinearImage> = all.iter().collect();
        let (Some((cpu, gpu)), Some((unguided, _))) =
            (both(&picture, &images), both(&plain, &images))
        else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        // The mean changes the picture.
        let (changed, _, _) = gap(&cpu, &unguided);
        assert!(changed > 1e-3, "changed {changed:e}");
        let (mean, p99, largest) = gap(&cpu, &gpu);
        eprintln!("neutral sky, scale {scale}: mean {mean:e}, p99 {p99:e}, max {largest:e}");
        assert!(largest < 0.1, "max {largest:e}");
        assert!(
            mean < 2e-3 && p99 < 1e-2,
            "mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
    }
}

/// A screened layer over a picture brighter than SDR white keeps what is
/// beneath in order, up to the picture's peak, on the GPU as on the CPU:
/// stars screened over an HDR core leave the core's detail.
#[test]
fn screen_keeps_values_above_sdr_white_in_order() {
    use seiza_compose::picture::{Blend, InputRead, Layer, LayerKind, Transfer, TransferStage};
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let curve = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.3,
        highlights: 1.0,
    };
    let read = |input: usize| InputRead::new(input, Transfer::of([TransferStage::Curve(curve)]));
    // A bright layer, three times SDR white at most, then a dim one screened
    // over it.
    let mut bright = Layer::new(LayerKind::Input {
        read: read(0),
        color: [3.0, 3.0, 3.0],
        curve: 0.0,
    });
    bright.blend = Blend::Add;
    let mut stars = Layer::new(LayerKind::Input {
        read: read(1),
        color: [0.5, 0.5, 0.5],
        curve: 0.0,
    });
    stars.blend = Blend::Screen;
    let mut picture = Picture {
        layers: vec![bright.clone()],
        headroom: 2.0,
        ..Picture::default()
    };
    let peak = picture.peak();
    let source = seiza_compose::render::ImageSource::new(images.clone()).unwrap();
    let region = whole(images[0]);
    let alone = render_image(&picture, &source, region, &RenderOptions::default())
        .unwrap()
        .data;
    picture.layers.push(stars);
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    // Where the layer beneath is above SDR white and below the peak, the
    // screened picture is above it too, and never below what was beneath.
    let mut above = 0;
    for (before, after) in alone.iter().zip(&cpu) {
        if before.is_nan() {
            continue;
        }
        let before = before.min(peak);
        assert!(
            *after >= before - 1e-4,
            "screen darkened {before} to {after}"
        );
        if before > 1.05 && before < peak - 0.05 {
            above += 1;
            assert!(*after > 1.0, "{before} above SDR white became {after}");
        }
    }
    assert!(above > 100, "the picture reaches above SDR white: {above}");
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("hdr screen: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 2e-3 && p99 < 1e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// Soft light and Overlay, each over a picture that reaches above SDR
/// white, and a layer with a raised black point of its own, are drawn by
/// the GPU as by the CPU.
#[test]
fn soft_light_overlay_and_a_black_point_match_the_cpu() {
    use seiza_compose::picture::{Adjustment, Blend, Layer, LayerKind};
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    for blend in [Blend::SoftLight, Blend::Overlay] {
        let picture = Picture {
            layers: vec![
                Layer::added(read(0), [1.6, 1.1, 0.7]),
                Layer {
                    blend,
                    opacity: 0.8,
                    ..Layer::new(LayerKind::Input {
                        read: read(1),
                        color: [1.0, 0.8, 0.3],
                        curve: 0.0,
                    })
                },
                Layer {
                    own: true,
                    ..Layer::new(LayerKind::Adjustment(Adjustment::BlackPoint(0.25)))
                },
                Layer {
                    blend: Blend::Screen,
                    ..Layer::new(LayerKind::Input {
                        read: read(2),
                        color: [0.9, 0.7, 0.2],
                        curve: 0.0,
                    })
                },
                Layer {
                    own: true,
                    ..Layer::new(LayerKind::Adjustment(Adjustment::BlackPoint(0.4)))
                },
            ],
            headroom: 1.0,
            ..Picture::default()
        };
        let source = seiza_compose::render::ImageSource::new(images.clone()).unwrap();
        let region = whole(images[0]);
        let cpu_only = render_image(&picture, &source, region, &RenderOptions::default())
            .unwrap()
            .data;
        // The blend changes the picture, and the picture has values on both
        // sides of SDR white.
        let plain = Picture {
            layers: picture.layers[..1].to_vec(),
            ..picture.clone()
        };
        let base = render_image(&plain, &source, region, &RenderOptions::default())
            .unwrap()
            .data;
        let changed = base
            .iter()
            .zip(&cpu_only)
            .filter(|(a, b)| a.is_finite() && (*a - *b).abs() > 1e-3)
            .count();
        assert!(changed > 1000, "{blend:?} changed {changed} samples");
        assert!(base.iter().any(|value| *value > 1.05));
        let Some((cpu, gpu)) = both(&picture, &images) else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let (mean, p99, largest) = gap(&cpu, &gpu);
        eprintln!("{blend:?}: mean {mean:e}, p99 {p99:e}, max {largest:e}");
        assert!(
            mean < 2e-3 && p99 < 1e-2 && largest < 5e-2,
            "{blend:?}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
    }
}

/// Steps in the stack that map each pixel alone are drawn by the layers
/// pass, as the CPU draws them.
#[test]
fn steps_in_the_stack_match_the_cpu() {
    use seiza_compose::picture::{
        FinishKind, InputRead, Layer, LayerKind, Transfer, TransferStage,
    };
    use seiza_compose::tone::Tone;
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let curve = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.3,
        highlights: 1.0,
    };
    let read = |input: usize| InputRead::new(input, Transfer::of([TransferStage::Curve(curve)]));
    let step = |kind| Layer::new(LayerKind::Step(kind));
    let picture = Picture {
        layers: vec![
            Layer::added(read(0), [1.0, 0.2, 0.1]),
            step(FinishKind::Curves(0.5)),
            Layer::added(read(1), [0.1, 0.9, 0.3]),
            Layer {
                opacity: 0.6,
                ..step(FinishKind::Saturation(0.2))
            },
            Layer {
                opacity: 0.8,
                ..Layer::new(LayerKind::Adjustment(
                    seiza_compose::picture::Adjustment::GreenReduction(0.7),
                ))
            },
            Layer::new(LayerKind::GroupBegin),
            Layer::added(read(2), [0.2, 0.1, 0.8]),
            step(FinishKind::Tone(Tone {
                exposure: 0.4,
                contrast: 0.3,
                vibrance: 0.2,
                ..Tone::default()
            })),
            Layer {
                blend: seiza_compose::picture::Blend::Screen,
                ..Layer::new(LayerKind::GroupEnd)
            },
        ],
        ..Picture::default()
    };
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("steps in the stack: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 1e-3 && p99 < 5e-3,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// Steps in the stack that read neighbors, heals and Tone steps with local
/// controls, are drawn in stages: the layers beneath each first, the step on
/// what they made, and the layers above from there; inside a group, on what
/// its members made, with the picture beneath the group kept for its end.
/// The GPU then matches the CPU, which works the same way.
#[test]
fn steps_that_read_neighbors_match_the_cpu_in_the_stack() {
    use seiza_compose::gpu::{GpuInput, GpuScene};
    use seiza_compose::picture::{
        FinishKind, InputRead, Layer, LayerKind, Transfer, TransferStage,
    };
    use seiza_compose::tone::Tone;
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let curve = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.3,
        highlights: 1.0,
    };
    let read = |input: usize| InputRead::new(input, Transfer::of([TransferStage::Curve(curve)]));
    let step = |kind| Layer::new(LayerKind::Step(kind));
    let picture = Picture {
        layers: vec![
            Layer::added(read(0), [1.0, 0.2, 0.1]),
            step(FinishKind::Tone(Tone {
                clarity: 0.7,
                texture: 0.4,
                dehaze: 0.3,
                ..Tone::default()
            })),
            Layer::added(read(1), [0.1, 0.9, 0.3]),
            Layer {
                mask: Some(0),
                ..step(FinishKind::Heal {
                    offset: [21, -13],
                    shift: [0.0; 3],
                    matched: None,
                })
            },
            Layer::added(read(2), [0.2, 0.1, 0.8]),
            Layer {
                opacity: 0.7,
                ..step(FinishKind::Tone(Tone {
                    clarity: -0.4,
                    highlights: 0.3,
                    ..Tone::default()
                }))
            },
            step(FinishKind::Curves(0.3)),
            // Inside a group the steps work on its members alone, and the
            // group is then screened over what is beneath it.
            Layer::new(LayerKind::GroupBegin),
            Layer::added(read(1), [0.6, 0.6, 0.6]),
            Layer {
                mask: Some(1),
                ..step(FinishKind::Heal {
                    offset: [-17, 24],
                    shift: [0.0; 3],
                    matched: None,
                })
            },
            // A group in the group, with a heal limited by a clip and a
            // computed mask, and a local Tone step at half strength.
            Layer::new(LayerKind::GroupBegin),
            Layer::added(read(2), [0.3, 0.5, 0.9]),
            Layer {
                mask: Some(2),
                clip: Some(1),
                computed: Some(0),
                ..step(FinishKind::Heal {
                    offset: [9, -14],
                    shift: [0.02, 0.0, -0.01],
                    matched: None,
                })
            },
            Layer {
                opacity: 0.5,
                computed: Some(0),
                ..step(FinishKind::Tone(Tone {
                    clarity: 0.6,
                    ..Tone::default()
                }))
            },
            Layer {
                blend: seiza_compose::picture::Blend::Add,
                ..Layer::new(LayerKind::GroupEnd)
            },
            step(FinishKind::Tone(Tone {
                clarity: 0.5,
                ..Tone::default()
            })),
            Layer::added(read(0), [0.2, 0.2, 0.2]),
            Layer {
                blend: seiza_compose::picture::Blend::Screen,
                opacity: 0.8,
                ..Layer::new(LayerKind::GroupEnd)
            },
        ],
        computed: vec![seiza_compose::picture::ComputedMask::foraxx(
            vec![read(0), read(2)],
            0.0,
        )],
        masks: vec![
            common::stroke([60.0, 50.0], [150.0, 120.0], 18.0),
            common::stroke([300.0, 200.0], [380.0, 260.0], 22.0),
            common::stroke([200.0, 150.0], [320.0, 230.0], 30.0),
        ],
        ..Picture::default()
    };
    let places: Vec<GpuInput> = (0..3).map(|layer| GpuInput { layer, scale: 1.0 }).collect();
    assert_eq!(
        GpuScene::new(&picture, &places).left_out,
        Vec::<String>::new()
    );
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("neighbors in the stack: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 1e-3 && p99 < 5e-3,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// Computed masks written as pixel math, of one input, of three, with
/// named values, functions and comparisons, smoothed or not: the GPU runs
/// each mask's program as the CPU does. The first is Foraxx's blend factor
/// and matches the mask made the built-in way.
#[test]
fn pixel_math_masks_match_the_cpu() {
    use seiza_compose::gpu::{GpuInput, GpuScene};
    use seiza_compose::picture::{ComputedMask, InputRead, Layer, Transfer, TransferStage};
    use seiza_compose::pixel_math::Expression;
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let read = |input: usize| {
        InputRead::new(
            input,
            Transfer::of([TransferStage::Curve(ResolvedCurve::Mtf {
                shadows: 0.0,
                midtone: 0.25,
                highlights: 1.0,
            })]),
        )
    };
    // An input read with another curve, so a mask has more reads than the
    // test has inputs.
    let read_with = |input: usize, midtone: f64| {
        InputRead::new(
            input,
            Transfer::of([TransferStage::Curve(ResolvedCurve::Mtf {
                shadows: 0.0,
                midtone,
                highlights: 1.0,
            })]),
        )
    };
    let masked = |computed: ComputedMask| Picture {
        layers: vec![
            Layer::added(read(1), [0.1, 0.5, 0.2]),
            Layer {
                computed: Some(0),
                ..Layer::added(read(0), [0.9, 0.3, 0.1])
            },
        ],
        computed: vec![computed],
        ..Picture::default()
    };
    let of = |source: &str, reads: Vec<InputRead>, smoothing: f32| {
        let expression = Expression::parse(source).unwrap();
        assert_eq!(expression.inputs().len(), reads.len(), "{source}");
        masked(ComputedMask::of_expression(expression, reads, smoothing))
    };
    let places: Vec<GpuInput> = (0..3).map(|layer| GpuInput { layer, scale: 1.0 }).collect();
    let built_in = masked(ComputedMask::foraxx(vec![read(0), read(2)], 0.0));
    let cases = [
        ("p = a * c; p ^ ~p", vec![read(0), read(2)], 0.0),
        ("a ^ ~a", vec![read(0)], 3.0),
        (
            "m = max(a, b, c); n = mean(a, b, c); iif(m > 0.3, rescale(n, 0.1, 0.6), mtf(0.2, min(a, b)) / 2)",
            vec![read(0), read(1), read(2)],
            0.0,
        ),
        (
            "range(sqrt(abs(a - b)) + 0.25 * (c >= 0.2 && !(a < 0.05)), 0, 1)",
            vec![read(0), read(1), read(2)],
            2.0,
        ),
        // A mask by color: a range of hue, of colors far enough from gray.
        (
            "near_hue(hue(a, b, c), 240, 120, 30) * within(saturation(a, b, c), 0.15, 1, 0.1)",
            vec![read(0), read(1), read(2)],
            0.0,
        ),
        (
            "s = saturation(a, b, c); within(hue(a, b, c), 20, 200, 40) * s + 0.2 * near_hue(360 * a, 350, 40, 15)",
            vec![read(0), read(1), read(2)],
            0.0,
        ),
        // Eight reads, the most a mask has.
        (
            "p = a * b * c; q = max(d, e, f); iif(g > h, p ^ ~q, mean(a, d, g, h)) + 0.1 * (e - f)",
            vec![
                read(0),
                read(1),
                read(2),
                read_with(0, 0.1),
                read_with(1, 0.1),
                read_with(2, 0.1),
                read_with(0, 0.4),
                read_with(1, 0.5),
            ],
            0.0,
        ),
    ];
    for (at, (source, reads, smoothing)) in cases.into_iter().enumerate() {
        let picture = of(source, reads, smoothing);
        assert_eq!(
            GpuScene::new(&picture, &places).left_out,
            Vec::<String>::new(),
            "{source}"
        );
        let Some((cpu, gpu)) = both(&picture, &images) else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let (mean, p99, largest) = gap(&cpu, &gpu);
        eprintln!("{source}: mean {mean:e}, p99 {p99:e}, max {largest:e}");
        assert!(
            mean < 1e-3 && p99 < 5e-3,
            "{source}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
        if at == 0 {
            let (same, _) = both(&built_in, &images).unwrap();
            let (mean, _, largest) = gap(&cpu, &same);
            assert!(largest < 1e-6, "mean {mean:e}, max {largest:e}");
        } else {
            // The mask is not all 0 or all 1: it changes the picture.
            let (plain, _) = both(&of("0 * a", vec![read(0)], 0.0), &images).unwrap();
            let (moved, _, _) = gap(&cpu, &plain);
            assert!(moved > 1e-3, "{source}: moved {moved:e}");
        }
    }
}

/// A computed mask grown or shrunk by a number of pixels, alone and before
/// it is smoothed, of a product and of pixel math: the GPU makes the four
/// passes the CPU makes. A mask grown covers more of the picture and one
/// shrunk less.
#[test]
fn grown_masks_match_the_cpu() {
    use seiza_compose::gpu::{GpuInput, GpuScene};
    use seiza_compose::picture::{ComputedMask, InputRead, Layer, Transfer, TransferStage};
    use seiza_compose::pixel_math::Expression;
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let read = |input: usize| {
        InputRead::new(
            input,
            Transfer::of([TransferStage::Curve(ResolvedCurve::Mtf {
                shadows: 0.0,
                midtone: 0.25,
                highlights: 1.0,
            })]),
        )
    };
    let shown = |computed: ComputedMask| Picture {
        layers: vec![
            Layer::added(read(1), [0.1, 0.5, 0.2]),
            Layer {
                computed: Some(0),
                ..Layer::added(read(0), [0.9, 0.3, 0.1])
            },
        ],
        computed: vec![computed],
        ..Picture::default()
    };
    let places: Vec<GpuInput> = (0..3).map(|layer| GpuInput { layer, scale: 1.0 }).collect();
    let product = |grow: f32, smoothing: f32| ComputedMask {
        grow,
        ..ComputedMask::foraxx(vec![read(0), read(2)], smoothing)
    };
    let math = |grow: f32, smoothing: f32| ComputedMask {
        grow,
        ..ComputedMask::of_expression(
            Expression::parse("a > 0.6").unwrap(),
            vec![read(0)],
            smoothing,
        )
    };
    if both(&shown(math(0.0, 0.0)), &images).is_none() {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    }
    for (name, mask, close) in [
        ("grown by 6", product(6.0, 0.0), [1e-3, 5e-3]),
        ("grown by 2.5", product(2.5, 0.0), [1e-3, 5e-3]),
        ("shrunk by 4", product(-4.0, 0.0), [1e-3, 5e-3]),
        ("grown by the most", product(32.0, 0.0), [1e-3, 5e-3]),
        ("a hard edge grown by 9.25", math(9.25, 0.0), [1e-3, 5e-3]),
        ("a hard edge shrunk by 3.5", math(-3.5, 0.0), [1e-3, 5e-3]),
        // Smoothing is the GPU's own approximation.
        ("grown by 5, smoothed", product(5.0, 3.0), [5e-3, 3e-2]),
        (
            "a hard edge shrunk by 6, smoothed",
            math(-6.0, 4.0),
            [5e-3, 3e-2],
        ),
    ] {
        let picture = shown(mask.clone());
        assert_eq!(
            GpuScene::new(&picture, &places).left_out,
            Vec::<String>::new(),
            "{name}"
        );
        let (cpu, gpu) = both(&picture, &images).unwrap();
        let (mean, p99, largest) = gap(&cpu, &gpu);
        eprintln!("{name}: mean {mean:e}, p99 {p99:e}, max {largest:e}");
        assert!(
            mean < f64::from(close[0]) && p99 < close[1],
            "{name}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
        // The mask is not as it was before it was grown.
        let before = ComputedMask { grow: 0.0, ..mask };
        let (ungrown, _) = both(&shown(before), &images).unwrap();
        let (moved, _, _) = gap(&cpu, &ungrown);
        assert!(moved > 1e-3, "{name}: moved {moved:e}");
    }
    // The layer behind the mask is brighter in red than the one beneath:
    // more of it shows through a mask that is grown, less through one
    // that is shrunk.
    let red = |mask: ComputedMask| -> f64 {
        let (cpu, _) = both(&shown(mask), &images).unwrap();
        cpu.iter()
            .step_by(3)
            .filter(|value| value.is_finite())
            .map(|value| f64::from(*value))
            .sum()
    };
    let (shrunk, as_made, grown) = (
        red(math(-4.0, 0.0)),
        red(math(0.0, 0.0)),
        red(math(4.0, 0.0)),
    );
    assert!(
        shrunk < as_made && as_made < grown,
        "{shrunk} {as_made} {grown}"
    );
}

/// Pixel math steps in the stack: of the picture beneath alone, and of
/// inputs by name beside it, under a mask and an opacity. The GPU runs the
/// three programs with the same inputs the CPU hands them. A step that
/// writes Foraxx's SHO mix from the inputs alone matches the same picture
/// made of tinted layers behind computed masks.
#[test]
fn pixel_math_steps_match_the_cpu() {
    use seiza_compose::gpu::{GpuInput, GpuScene};
    use seiza_compose::picture::{
        ComputedMask, FinishKind, InputRead, Layer, LayerKind, Transfer, TransferStage,
    };
    use seiza_compose::pixel_math::{Expression, PixelMath};
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let read = |input: usize| {
        InputRead::new(
            input,
            Transfer::of([TransferStage::Curve(ResolvedCurve::Mtf {
                shadows: 0.0,
                midtone: 0.25,
                highlights: 1.0,
            })]),
        )
    };
    let named = |name: &str| match name {
        "sii" => Some(read(0)),
        "ha" => Some(read(1)),
        "oiii" => Some(read(2)),
        _ => None,
    };
    let math = |channels: [&str; 3]| {
        let step = PixelMath::new(
            channels.map(|source| Expression::parse(source).unwrap()),
            named,
        )
        .unwrap();
        FinishKind::PixelMath(std::sync::Arc::new(step))
    };
    let beneath = vec![
        Layer::added(read(0), [0.9, 0.2, 0.1]),
        Layer::added(read(1), [0.1, 0.7, 0.2]),
        Layer::added(read(2), [0.1, 0.2, 0.8]),
    ];
    let over = |step: Layer| Picture {
        layers: beneath.iter().cloned().chain([step]).collect(),
        masks: vec![common::stroke([60.0, 50.0], [300.0, 220.0], 40.0)],
        ..Picture::default()
    };
    let places: Vec<GpuInput> = (0..3).map(|layer| GpuInput { layer, scale: 1.0 }).collect();
    let foraxx = [
        "m = OIII ^ ~OIII; m * SII + ~m * Ha",
        "p = Ha * OIII; m = p ^ ~p; m * Ha + ~m * OIII",
        "OIII",
    ];
    let cases = [
        // The picture beneath alone: a swap and a gain.
        Layer::new(LayerKind::Step(math([
            "b",
            "max(r, g) * 0.8",
            "~r * g + 0.1",
        ]))),
        // The luminance beneath: a saturation written out.
        Layer::new(LayerKind::Step(math([
            "max(l + (t - l) * 1.6, 0)",
            "max(l + (t - l) * 1.6, 0)",
            "max(l + (t - l) * 1.6, 0)",
        ]))),
        // Inputs beside the picture beneath, behind a mask at an opacity.
        Layer {
            mask: Some(0),
            opacity: 0.7,
            ..Layer::new(LayerKind::Step(math([
                "iif(Ha > 0.3, r, SII)",
                "mean(g, Ha, OIII)",
                "rescale(b * ~SII, 0.05, 0.7)",
            ])))
        },
        Layer::new(LayerKind::Step(math(foraxx))),
    ];
    let mut last = Vec::new();
    for (at, step) in cases.into_iter().enumerate() {
        let picture = over(step);
        assert_eq!(
            GpuScene::new(&picture, &places).left_out,
            Vec::<String>::new(),
            "case {at}"
        );
        let Some((cpu, gpu)) = both(&picture, &images) else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let (mean, p99, largest) = gap(&cpu, &gpu);
        eprintln!("pixel math step {at}: mean {mean:e}, p99 {p99:e}, max {largest:e}");
        assert!(
            mean < 1e-3 && p99 < 5e-3,
            "case {at}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
        let (plain, _) = both(
            &Picture {
                layers: beneath.clone(),
                ..Picture::default()
            },
            &images,
        )
        .unwrap();
        let (moved, _, _) = gap(&cpu, &plain);
        assert!(moved > 1e-3, "case {at}: moved {moved:e}");
        last = cpu;
    }
    // A result that leaves the range, rescaled into it from its measured
    // lowest and highest, in an SDR picture and in one with headroom.
    for headroom in [0.0, 1.5] {
        let mut step = PixelMath::new(
            ["t * 4 - 0.9", "t * 4 - 0.9", "t * 4 - 0.9"]
                .map(|source| Expression::parse(source).unwrap()),
            named,
        )
        .unwrap();
        let unscaled = Picture {
            headroom,
            ..over(Layer::new(LayerKind::Step(FinishKind::PixelMath(
                std::sync::Arc::new(step.clone()),
            ))))
        };
        let (raw, _) = both(&unscaled, &images).unwrap();
        let finite = || raw.iter().copied().filter(|value| value.is_finite());
        let (low, high) = (
            finite().fold(f32::INFINITY, f32::min),
            finite().fold(f32::NEG_INFINITY, f32::max),
        );
        let peak = unscaled.peak();
        assert!(low < 0.0 && high > peak, "{low} to {high}, peak {peak}");
        step.fit = Some([low, high]);
        let fitted = Picture {
            headroom,
            ..over(Layer::new(LayerKind::Step(FinishKind::PixelMath(
                std::sync::Arc::new(step),
            ))))
        };
        let (cpu, gpu) = both(&fitted, &images).unwrap();
        let (mean, p99, largest) = gap(&cpu, &gpu);
        assert!(
            mean < 1e-3 && p99 < 5e-3,
            "rescaled, headroom {headroom}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
        let within = || cpu.iter().copied().filter(|value| value.is_finite());
        let (least, most) = (
            within().fold(f32::INFINITY, f32::min),
            within().fold(f32::NEG_INFINITY, f32::max),
        );
        assert!(
            least.abs() < 1e-5 && (most - peak).abs() < 1e-4,
            "{least} to {most}, peak {peak}"
        );
    }
    // The Foraxx mix as tinted layers behind computed masks.
    let behind = |input: usize, tint: [f32; 3], mask: usize, inverted: bool| Layer {
        computed: Some(mask + usize::from(inverted) * 2),
        ..Layer::added(read(input), tint)
    };
    let weak = |mask: ComputedMask| ComputedMask {
        inverted: true,
        ..mask
    };
    let layered = Picture {
        layers: vec![
            behind(0, [1.0, 0.0, 0.0], 0, false),
            behind(1, [1.0, 0.0, 0.0], 0, true),
            behind(1, [0.0, 1.0, 0.0], 1, false),
            behind(2, [0.0, 1.0, 0.0], 1, true),
            Layer::added(read(2), [0.0, 0.0, 1.0]),
        ],
        computed: vec![
            ComputedMask::foraxx(vec![read(2)], 0.0),
            ComputedMask::foraxx(vec![read(1), read(2)], 0.0),
            weak(ComputedMask::foraxx(vec![read(2)], 0.0)),
            weak(ComputedMask::foraxx(vec![read(1), read(2)], 0.0)),
        ],
        ..Picture::default()
    };
    let (layers, _) = both(&layered, &images).unwrap();
    let (mean, _, largest) = gap(&last, &layers);
    assert!(largest < 1e-4, "mean {mean:e}, max {largest:e}");
}

/// Multiscale steps, in the Finish stage and in the stack, in an HDR
/// picture: the GPU measures each one's wide and fine windows in its own
/// layer of the local textures, with the step's own half-widths, and maps
/// the base as the CPU does. Multiscale HDR lifts the picture above white
/// and HDR to SDR brings it back under.
#[test]
fn multiscale_steps_match_the_cpu() {
    use seiza_compose::gpu::{GpuInput, GpuScene};
    use seiza_compose::multiscale::Multiscale;
    use seiza_compose::picture::{
        FinishKind, FinishStep, InputRead, Layer, LayerKind, Transfer, TransferStage,
    };
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs[1..].iter().collect();
    let curve = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.2,
        highlights: 1.0,
    };
    let read = |input: usize| InputRead::new(input, Transfer::of([TransferStage::Curve(curve)]));
    let finish = |kind| FinishStep {
        kind,
        opacity: 1.0,
        mask: None,
        range: None,
    };
    let lift = Multiscale {
        amount: 0.9,
        starts_at: 0.35,
        scale: 20.0,
        detail: 0.6,
        into_headroom: 0.8,
        ..Multiscale::hdr()
    };
    let compress = Multiscale {
        amount: 0.7,
        starts_at: 0.3,
        scale: 12.0,
        detail: 0.3,
        into_headroom: 0.0,
        ..Multiscale::hdr()
    };
    let to_sdr = Multiscale {
        starts_at: 0.6,
        scale: 16.0,
        detail: 0.4,
        ..Multiscale::to_sdr()
    };
    let dark = Multiscale {
        amount: 0.9,
        scale: 24.0,
        protect_below: 0.05,
        ..Multiscale::dark()
    };
    let layers = vec![
        Layer::added(read(0), [1.0, 0.5, 0.3]),
        Layer::added(read(1), [0.2, 0.6, 0.9]),
    ];
    let places: Vec<GpuInput> = (0..2).map(|layer| GpuInput { layer, scale: 1.0 }).collect();
    let cases = [
        (
            "lifted",
            Picture {
                layers: layers.clone(),
                finish: vec![finish(FinishKind::Multiscale(lift))],
                headroom: 2.0,
                ..Picture::default()
            },
        ),
        (
            "compressed, SDR",
            Picture {
                layers: layers.clone(),
                finish: vec![finish(FinishKind::Multiscale(compress))],
                ..Picture::default()
            },
        ),
        (
            "dark structure",
            Picture {
                layers: layers.clone(),
                finish: vec![finish(FinishKind::Multiscale(dark))],
                headroom: 2.0,
                ..Picture::default()
            },
        ),
        (
            "lifted, then to SDR",
            Picture {
                layers: layers.clone(),
                finish: vec![
                    finish(FinishKind::Multiscale(lift)),
                    finish(FinishKind::Multiscale(to_sdr)),
                ],
                headroom: 2.0,
                ..Picture::default()
            },
        ),
        (
            "in the stack",
            Picture {
                layers: vec![
                    layers[0].clone(),
                    Layer {
                        mask: Some(0),
                        opacity: 0.8,
                        ..Layer::new(LayerKind::Step(FinishKind::Multiscale(lift)))
                    },
                    layers[1].clone(),
                    Layer::new(LayerKind::Step(FinishKind::Multiscale(to_sdr))),
                ],
                masks: vec![common::stroke([200.0, 150.0], [320.0, 260.0], 60.0)],
                headroom: 2.0,
                ..Picture::default()
            },
        ),
    ];
    for (name, picture) in &cases {
        assert_eq!(
            GpuScene::new(picture, &places).left_out,
            Vec::<String>::new()
        );
        let Some((cpu, gpu)) = both(picture, &images) else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let brightest = cpu.iter().copied().fold(0.0_f32, f32::max);
        match *name {
            "lifted" => assert!(brightest > 1.2, "{name}: {brightest}"),
            "compressed, SDR" | "dark structure" => {}
            _ => assert!(brightest <= 1.0, "{name}: {brightest}"),
        }
        let (mean, p99, largest) = gap(&cpu, &gpu);
        eprintln!("multiscale, {name}: mean {mean:e}, p99 {p99:e}, max {largest:e}");
        assert!(
            mean < 1e-3 && p99 < 5e-3,
            "{name}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
    }
    // The step changes the picture: without it the render is far from this
    // one, so the comparison above is of the step and not of its absence.
    let plain = Picture {
        layers,
        headroom: 2.0,
        ..Picture::default()
    };
    if let Some((without, _)) = both(&plain, &images) {
        let (with, _) = both(&cases[0].1, &images).unwrap();
        let (mean, _, _) = gap(&without, &with);
        assert!(mean > 0.02, "the step moved the picture by {mean:e}");
    }
}

/// Heals of an input whose largest sample is not 1, which the GPU holds
/// divided by that sample: a heal before the transfer, one after it and one
/// of the finished picture, each with a matched surface and each with a
/// shift alone, add on the GPU what they add on the CPU.
#[test]
fn heals_of_an_input_below_full_scale_match_the_cpu() {
    use seiza_compose::picture::{
        FinishKind, FinishStep, InputRead, Layer, LayerHeal, Transfer, TransferStage,
    };
    use seiza_stretch::ResolvedCurve;
    let mut image = plane(520, 390, 2, false);
    image.data.iter_mut().for_each(|sample| *sample *= 0.6);
    let largest = image.data.iter().copied().fold(0.0_f32, f32::max);
    assert!((0.5..0.65).contains(&largest), "{largest}");
    let images = [&image];
    let read = InputRead::new(
        0,
        Transfer::of([TransferStage::Curve(ResolvedCurve::Mtf {
            shadows: 0.0,
            midtone: 0.3,
            highlights: 1.0,
        })]),
    );
    let strokes: Vec<([f32; 2], [f32; 2])> = (0..6)
        .map(|at| {
            let (x, y) = (
                70.0 + 150.0 * (at % 3) as f32,
                90.0 + 180.0 * (at / 3) as f32,
            );
            ([x, y], [x + 70.0, y + 25.0])
        })
        .collect();
    let radius = 22.0;
    let surface = |stroke: usize| {
        let (from, to) = strokes[stroke];
        Some(common::matched(from, to, radius, 0.04))
    };
    let layer_heal = |before_transfer, mask: usize, matched: bool| LayerHeal {
        layer: 0,
        before_transfer,
        offset: [19, -13],
        shift: if matched { 0.0 } else { 0.05 },
        matched: if matched { surface(mask) } else { None },
        mask,
    };
    let finish_heal = |mask: usize, matched: bool| FinishStep {
        kind: FinishKind::Heal {
            offset: [-17, 12],
            shift: if matched {
                [0.0; 3]
            } else {
                [0.05, -0.03, 0.04]
            },
            matched: if matched { surface(mask) } else { None },
        },
        opacity: 1.0,
        mask: Some(mask),
        range: None,
    };
    let shell = Picture {
        layers: vec![Layer::added(read, [1.0, 0.8, 0.6])],
        masks: strokes
            .iter()
            .map(|(from, to)| common::stroke(*from, *to, radius))
            .collect(),
        ..Picture::default()
    };
    let cases = [
        (
            "before the transfer, matched",
            vec![layer_heal(true, 0, true)],
            vec![],
        ),
        (
            "before the transfer, shifted",
            vec![layer_heal(true, 1, false)],
            vec![],
        ),
        (
            "after the transfer, matched",
            vec![layer_heal(false, 2, true)],
            vec![],
        ),
        (
            "after the transfer, shifted",
            vec![layer_heal(false, 3, false)],
            vec![],
        ),
        (
            "finished picture, matched",
            vec![],
            vec![finish_heal(4, true)],
        ),
        (
            "finished picture, shifted",
            vec![],
            vec![finish_heal(5, false)],
        ),
    ];
    let Some((plain, _)) = both(&shell, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    for (name, heals, finish) in cases {
        let picture = Picture {
            heals,
            finish,
            ..shell.clone()
        };
        let (cpu, gpu) = both(&picture, &images).unwrap();
        // Only the pixels the heal changed, so the stroke is not averaged
        // away by the rest of the picture.
        let (healed_cpu, healed_gpu): (Vec<f32>, Vec<f32>) = cpu
            .iter()
            .zip(&gpu)
            .zip(&plain)
            .filter(|((cpu, _), plain)| (*cpu - *plain).abs() > 1e-3)
            .map(|((cpu, gpu), _)| (*cpu, *gpu))
            .unzip();
        assert!(healed_cpu.len() > 3000, "{name}: {}", healed_cpu.len());
        let (mean, p99, largest) = gap(&healed_cpu, &healed_gpu);
        eprintln!("heal, {name}: mean {mean:e}, p99 {p99:e}, max {largest:e}");
        assert!(
            mean < 1e-3 && p99 < 5e-3,
            "{name}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
    }
}

/// HDR to SDR after an HDR Tone step, in a picture with no headroom of its
/// own, works on the range the Tone step leaves: what the Tone step lifted
/// above SDR white comes under it in order, on the CPU and on the GPU, as
/// Finish steps and as steps in the stack.
#[test]
fn hdr_to_sdr_after_an_hdr_tone_step_keeps_what_was_above_white() {
    use seiza_compose::gpu::{GpuInput, GpuScene};
    use seiza_compose::multiscale::Multiscale;
    use seiza_compose::picture::{
        FinishKind, FinishStep, InputRead, Layer, LayerKind, Transfer, TransferStage,
    };
    use seiza_compose::tone::Tone;
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs[1..2].iter().collect();
    let read = InputRead::new(
        0,
        Transfer::of([TransferStage::Curve(ResolvedCurve::Mtf {
            shadows: 0.0,
            midtone: 0.2,
            highlights: 1.0,
        })]),
    );
    let layers = vec![Layer::added(read, [1.0, 1.0, 1.0])];
    let tone = FinishKind::Tone(Tone {
        hdr: true,
        headroom: 2.0,
        exposure: 1.5,
        ..Tone::default()
    });
    let to_sdr = FinishKind::Multiscale(Multiscale {
        starts_at: 0.6,
        scale: 16.0,
        ..Multiscale::to_sdr()
    });
    let finish = |kind: &FinishKind| FinishStep {
        kind: kind.clone(),
        opacity: 1.0,
        mask: None,
        range: None,
    };
    let lifted = Picture {
        layers: layers.clone(),
        finish: vec![finish(&tone)],
        ..Picture::default()
    };
    assert!(lifted.peak() > 1.5);
    let cases = [
        (
            "Finish steps",
            Picture {
                layers: layers.clone(),
                finish: vec![finish(&tone), finish(&to_sdr)],
                ..Picture::default()
            },
        ),
        (
            "steps in the stack",
            Picture {
                layers: vec![
                    layers[0].clone(),
                    Layer::new(LayerKind::Step(tone.clone())),
                    Layer::new(LayerKind::Step(to_sdr.clone())),
                ],
                ..Picture::default()
            },
        ),
    ];
    let source = ImageSource::new(images.clone()).unwrap();
    let region = whole(images[0]);
    let options = RenderOptions::default();
    let before = render_image(&lifted, &source, region, &options)
        .unwrap()
        .data;
    let places = [GpuInput {
        layer: 0,
        scale: 1.0,
    }];
    for (name, picture) in &cases {
        assert_eq!(picture.peak(), 1.0, "{name}");
        let after = render_image(picture, &source, region, &options)
            .unwrap()
            .data;
        // The pixels the Tone step put well above white.
        let above: Vec<f32> = before
            .iter()
            .zip(&after)
            .filter(|(before, _)| **before > 1.1)
            .map(|(_, after)| *after)
            .collect();
        assert!(above.len() > 1000, "{name}: {} above white", above.len());
        assert!(above.iter().all(|value| *value <= 1.0), "{name}");
        // With the step's peak left at 1 all of them are at white.
        let at_white = above.iter().filter(|value| **value > 0.995).count();
        assert!(
            at_white * 2 < above.len(),
            "{name}: {at_white} of {} are clipped at white",
            above.len()
        );
        assert_eq!(
            GpuScene::new(picture, &places).left_out,
            Vec::<String>::new()
        );
        let Some((cpu, gpu)) = both(picture, &images) else {
            eprintln!("no GPU: the GPU compositor was not checked");
            continue;
        };
        let (mean, p99, largest) = gap(&cpu, &gpu);
        eprintln!("tone, then to SDR, {name}: mean {mean:e}, p99 {p99:e}, max {largest:e}");
        assert!(
            mean < 1e-3 && p99 < 5e-3,
            "{name}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
    }
}

/// Groups as deep as they nest, each ended with its own blend and opacity,
/// with a step that reads neighbors inside the deepest: the GPU keeps what
/// is beneath every one of them, as the CPU does. One group more is
/// flattened by both.
#[test]
fn groups_as_deep_as_they_nest_match_the_cpu() {
    use seiza_compose::gpu::{GpuInput, GpuScene};
    use seiza_compose::picture::{
        Blend, FinishKind, InputRead, Layer, LayerKind, MAX_GROUP_DEPTH, Transfer, TransferStage,
    };
    use seiza_compose::tone::Tone;
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let curve = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.3,
        highlights: 1.0,
    };
    let read = |input: usize| InputRead::new(input, Transfer::of([TransferStage::Curve(curve)]));
    let blends = [Blend::Screen, Blend::Normal, Blend::Add];
    for depth in [MAX_GROUP_DEPTH, MAX_GROUP_DEPTH + 1] {
        let mut layers = vec![Layer::added(read(0), [0.5, 0.3, 0.2])];
        // A layer at each depth, so each group has something beneath it.
        for level in 0..depth {
            layers.push(Layer::new(LayerKind::GroupBegin));
            layers.push(Layer {
                opacity: 0.6,
                ..Layer::added(
                    read(level % 3),
                    [0.1 + 0.1 * level as f32, 0.25, 0.4 - 0.05 * level as f32],
                )
            });
        }
        // A step that reads neighbors in the deepest group, which is drawn
        // in a stage of its own with every open group's picture kept.
        layers.push(Layer {
            opacity: 0.7,
            ..Layer::new(LayerKind::Step(FinishKind::Tone(Tone {
                clarity: 0.5,
                exposure: 0.3,
                ..Tone::default()
            })))
        });
        for level in (0..depth).rev() {
            layers.push(Layer {
                blend: blends[level % blends.len()],
                opacity: 0.9 - 0.1 * level as f32,
                ..Layer::new(LayerKind::GroupEnd)
            });
        }
        let picture = Picture {
            layers,
            ..Picture::default()
        };
        let places: Vec<GpuInput> = (0..3).map(|layer| GpuInput { layer, scale: 1.0 }).collect();
        assert_eq!(
            GpuScene::new(&picture, &places).left_out,
            Vec::<String>::new()
        );
        let Some((cpu, gpu)) = both(&picture, &images) else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let (mean, p99, largest) = gap(&cpu, &gpu);
        eprintln!("groups {depth} deep: mean {mean:e}, p99 {p99:e}, max {largest:e}");
        assert!(
            mean < 1e-3 && p99 < 5e-3,
            "{depth} deep: mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
    }
}

/// Range masks by brightness, on an input layer (its value), an adjustment
/// and a step in the stack (the picture beneath), a group (what its members
/// made), a step that reads neighbors, and a Finish step: the GPU weighs
/// each as the CPU does.
#[test]
fn range_masks_match_the_cpu() {
    use seiza_compose::picture::{
        Adjustment, FinishKind, FinishStep, InputRead, Layer, LayerKind, RangeMask, Transfer,
        TransferStage,
    };
    use seiza_compose::tone::Tone;
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let curve = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.3,
        highlights: 1.0,
    };
    let read = |input: usize| InputRead::new(input, Transfer::of([TransferStage::Curve(curve)]));
    let range = |low, high, feather| Some(RangeMask { low, high, feather });
    let picture = Picture {
        layers: vec![
            Layer::added(read(0), [1.0, 0.2, 0.1]),
            Layer {
                range: range(0.3, 0.8, 0.1),
                ..Layer::added(read(1), [0.1, 0.9, 0.3])
            },
            Layer {
                range: range(0.0, 0.35, 0.15),
                ..Layer::new(LayerKind::Adjustment(Adjustment::Exposure(0.8)))
            },
            Layer {
                range: range(0.4, 2.0, 0.0),
                ..Layer::new(LayerKind::Step(FinishKind::Curves(0.6)))
            },
            Layer::new(LayerKind::GroupBegin),
            Layer::added(read(2), [0.2, 0.1, 0.8]),
            Layer {
                blend: seiza_compose::picture::Blend::Screen,
                range: range(0.1, 0.5, 0.2),
                ..Layer::new(LayerKind::GroupEnd)
            },
            Layer {
                range: range(0.2, 0.6, 0.1),
                ..Layer::new(LayerKind::Step(FinishKind::Tone(Tone {
                    clarity: 0.5,
                    ..Tone::default()
                })))
            },
        ],
        finish: vec![FinishStep {
            kind: FinishKind::Saturation(1.8),
            opacity: 1.0,
            mask: None,
            range: range(0.5, 1.0, 0.25),
        }],
        ..Picture::default()
    };
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("range masks: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 1e-3 && p99 < 5e-3,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// Core compression before an ordinary curve: the GPU compresses with the
/// map as the CPU does, then reads the curve from the row after it.
#[test]
fn core_compression_before_any_curve_matches_the_cpu() {
    use seiza_compose::picture::{CoreStage, InputRead, Layer, LayerKind, Transfer, TransferStage};
    use seiza_stretch::{
        CoreCompression, ResolvedCore, ResolvedCurve, StretchAnalysis, reduce_luminance,
    };
    use std::sync::Arc;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let image = &inputs[0];
    let finite: Vec<f32> = image
        .data
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let analysis = StretchAnalysis::analyze(&finite, 1, 200_000).unwrap();
    let core = ResolvedCore::from_analysis(
        CoreCompression {
            amount: 0.6,
            threshold: 20.0,
            scale: 8.0,
        },
        &analysis,
    )
    .unwrap();
    let (reduced, width, height) = reduce_luminance(&image.data, image.width, image.height);
    let maps = Arc::new(core.measure(&reduced, width, height));
    assert!(!maps.core.is_empty());
    let curve = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.2,
        highlights: 1.0,
    };
    let compressed = Transfer::of([
        TransferStage::Core(CoreStage::new(core, maps)),
        TransferStage::Curve(curve),
    ]);
    let picture = Picture {
        layers: vec![Layer::new(LayerKind::Input {
            read: InputRead::new(0, compressed),
            color: [1.0, 0.8, 0.6],
            curve: 0.0,
        })],
        ..Picture::default()
    };
    let place: Vec<seiza_compose::gpu::GpuInput> = (0..3)
        .map(|layer| seiza_compose::gpu::GpuInput { layer, scale: 1.0 })
        .collect();
    assert_eq!(
        seiza_compose::gpu::GpuScene::new(&picture, &place).left_out,
        Vec::<String>::new()
    );
    // The compression changes the picture: the plain curve gives more.
    let plain = Picture {
        layers: vec![Layer::new(LayerKind::Input {
            read: InputRead::new(0, Transfer::of([TransferStage::Curve(curve)])),
            color: [1.0, 0.8, 0.6],
            curve: 0.0,
        })],
        ..Picture::default()
    };
    let source = ImageSource::new(images.clone()).unwrap();
    let options = RenderOptions::default();
    let with = render_image(&picture, &source, whole(image), &options)
        .unwrap()
        .data;
    let without = render_image(&plain, &source, whole(image), &options)
        .unwrap()
        .data;
    let lowered = with
        .iter()
        .zip(&without)
        .filter(|(a, b)| a.is_finite() && b.is_finite() && **b - **a > 1e-3)
        .count();
    assert!(lowered > 50, "core compression lowered {lowered} samples");
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("core compression: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 2e-3 && p99 < 1e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// A core-compressed layer between two layered stretches: each layer reads
/// its own constants and maps on the GPU, as on the CPU.
#[test]
fn core_compression_beside_layered_stretches_matches_the_cpu() {
    use seiza_compose::picture::{
        Blend, CoreStage, InputRead, Layer, LayerKind, LayeredStage, Transfer, TransferStage,
    };
    use seiza_stretch::{
        ColorStrategy, CoreCompression, LayeredHdr, LayeredHdrParams, LayeredParams, ResolvedCore,
        ResolvedCurve, StretchAnalysis, StretchConfig, StretchModel, reduce_luminance,
    };
    use std::sync::Arc;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let layered_of = |image: &LinearImage| {
        let finite: Vec<f32> = image
            .data
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        let config = StretchConfig {
            model: StretchModel::LayeredHdr(LayeredHdrParams {
                layered: LayeredParams::default(),
                hdr: LayeredHdr {
                    headroom: 1.0,
                    core_compression: 0.0,
                    ..LayeredHdr::default()
                },
            }),
            color_strategy: ColorStrategy::Linked,
            max_analysis_samples: 200_000,
        };
        let plan = config.resolve_for(&finite, 1).unwrap();
        let ResolvedCurve::Layered(layered) = plan.curves()[0] else {
            panic!("not layered");
        };
        let (reduced, width, height) = reduce_luminance(&image.data, image.width, image.height);
        let maps = Arc::new(layered.measure(&reduced, width, height));
        TransferStage::Layered(LayeredStage::new(layered, maps))
    };
    let core_of = |image: &LinearImage| {
        let finite: Vec<f32> = image
            .data
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        let analysis = StretchAnalysis::analyze(&finite, 1, 200_000).unwrap();
        let core = ResolvedCore::from_analysis(
            CoreCompression {
                amount: 0.7,
                threshold: 15.0,
                scale: 8.0,
            },
            &analysis,
        )
        .unwrap();
        let (reduced, width, height) = reduce_luminance(&image.data, image.width, image.height);
        let maps = Arc::new(core.measure(&reduced, width, height));
        TransferStage::Core(CoreStage::new(core, maps))
    };
    let curve = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.2,
        highlights: 1.0,
    };
    let layer = |input: usize, transfer: Transfer, color: [f32; 3], blend: Blend| Layer {
        blend,
        ..Layer::new(LayerKind::Input {
            read: InputRead::new(input, transfer),
            color,
            curve: 0.0,
        })
    };
    let picture = Picture {
        layers: vec![
            layer(
                0,
                Transfer::of([layered_of(&inputs[0])]),
                [1.0, 0.2, 0.1],
                Blend::Add,
            ),
            layer(
                1,
                Transfer::of([core_of(&inputs[1]), TransferStage::Curve(curve)]),
                [0.1, 1.0, 0.2],
                Blend::Add,
            ),
            layer(
                2,
                Transfer::of([layered_of(&inputs[2])]),
                [0.1, 0.2, 1.0],
                Blend::Screen,
            ),
        ],
        headroom: 1.0,
        ..Picture::default()
    };
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("core beside layered: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 2e-3 && p99 < 1e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// A computed mask and a pixel math step that read inputs stretched with
/// layered stretches: the GPU draws each input's whole stretch, with its
/// maps, as the CPU does, and nothing is left out as drawn with its curve
/// alone.
#[test]
fn masks_and_pixel_math_read_a_layered_stretch_in_full() {
    use seiza_compose::gpu::{GpuInput, GpuScene};
    use seiza_compose::picture::{
        ComputedMask, FinishKind, InputRead, Layer, LayerKind, LayeredStage, Transfer,
        TransferStage,
    };
    use seiza_compose::pixel_math::{Expression, PixelMath};
    use seiza_stretch::{
        ColorStrategy, LayeredParams, ResolvedCurve, StretchConfig, StretchModel, reduce_luminance,
    };
    use std::sync::Arc;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let layered_read = |input: usize| {
        let image = &inputs[input];
        let finite: Vec<f32> = image
            .data
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        let config = StretchConfig {
            model: StretchModel::Layered(LayeredParams::default()),
            color_strategy: ColorStrategy::Linked,
            max_analysis_samples: 200_000,
        };
        let plan = config.resolve_for(&finite, 1).unwrap();
        let ResolvedCurve::Layered(layered) = plan.curves()[0] else {
            panic!("not layered");
        };
        let (reduced, width, height) = reduce_luminance(&image.data, image.width, image.height);
        let maps = Arc::new(layered.measure(&reduced, width, height));
        InputRead::new(
            input,
            Transfer::of([TransferStage::Layered(LayeredStage::new(layered, maps))]),
        )
    };
    let reads = [layered_read(0), layered_read(1), layered_read(2)];
    let math = PixelMath::new(
        ["m = OIII ^ ~OIII; m * SII + ~m * r", "mean(g, Ha)", "b"]
            .map(|source| Expression::parse(source).unwrap()),
        |name| match name {
            "sii" => Some(reads[0].clone()),
            "ha" => Some(reads[1].clone()),
            "oiii" => Some(reads[2].clone()),
            _ => None,
        },
    )
    .unwrap();
    let picture = Picture {
        layers: vec![
            Layer::added(reads[1].clone(), [0.2, 0.8, 0.3]),
            Layer {
                computed: Some(0),
                ..Layer::added(reads[0].clone(), [0.9, 0.2, 0.1])
            },
            Layer::new(LayerKind::Step(FinishKind::PixelMath(Arc::new(math)))),
        ],
        computed: vec![ComputedMask::of_expression(
            Expression::parse("p = Ha * OIII; p ^ ~p").unwrap(),
            vec![reads[1].clone(), reads[2].clone()],
            0.0,
        )],
        ..Picture::default()
    };
    let places: Vec<GpuInput> = (0..3).map(|layer| GpuInput { layer, scale: 1.0 }).collect();
    assert_eq!(
        GpuScene::new(&picture, &places).left_out,
        Vec::<String>::new()
    );
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("layered reads: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 2e-3 && p99 < 1e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// Two layers that share a row made after a layered stretch's own row: the
/// second reads the shared row, not the one before it.
#[test]
fn a_shared_row_after_a_layered_stretch_s_own_row_is_the_right_one() {
    use seiza_compose::picture::{
        Blend, InputRead, Layer, LayerKind, LayeredStage, Transfer, TransferStage,
    };
    use seiza_stretch::{
        ColorStrategy, LayeredParams, ResolvedCurve, StretchConfig, StretchModel, reduce_luminance,
    };
    use std::sync::Arc;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let image = &inputs[0];
    let finite: Vec<f32> = image
        .data
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let config = StretchConfig {
        model: StretchModel::Layered(LayeredParams::default()),
        color_strategy: ColorStrategy::Linked,
        max_analysis_samples: 200_000,
    };
    let plan = config.resolve_for(&finite, 1).unwrap();
    let ResolvedCurve::Layered(layered) = plan.curves()[0] else {
        panic!("not layered");
    };
    let (reduced, width, height) = reduce_luminance(&image.data, image.width, image.height);
    let maps = Arc::new(layered.measure(&reduced, width, height));
    // A curve after the layered stretch, which takes a row of its own.
    let after = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.3,
        highlights: 1.0,
    };
    let shared = Transfer::of([TransferStage::Curve(ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.1,
        highlights: 1.0,
    })]);
    let layer = |input: usize, transfer: Transfer, color: [f32; 3]| Layer {
        blend: Blend::Add,
        ..Layer::new(LayerKind::Input {
            read: InputRead::new(input, transfer),
            color,
            curve: 0.0,
        })
    };
    let picture = Picture {
        layers: vec![
            layer(
                0,
                Transfer::of([
                    TransferStage::Layered(LayeredStage::new(layered, maps)),
                    TransferStage::Curve(after),
                ]),
                [0.5, 0.0, 0.0],
            ),
            // The row these two share comes after the layered stretch's own.
            layer(1, shared.clone(), [0.0, 0.5, 0.0]),
            layer(2, shared, [0.0, 0.0, 0.5]),
        ],
        ..Picture::default()
    };
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("shared row: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 2e-3 && p99 < 1e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// What the GPU cannot draw as the CPU does is named; a mask past one
/// draw's room is drawn in a batch of its own.
#[test]
fn what_the_gpu_cannot_draw_is_named_and_what_it_cannot_hold_is_batched() {
    use seiza_compose::gpu::{GpuInput, GpuScene};
    use seiza_compose::picture::{
        CoreStage, InputRead, Layer, LayerHeal, LayerKind, LuminanceTarget, Transfer, TransferStage,
    };
    use seiza_stretch::{CoreCompression, LayeredMaps, ResolvedCore};
    use std::sync::Arc;
    let place: Vec<GpuInput> = (0..3).map(|layer| GpuInput { layer, scale: 1.0 }).collect();
    let input = |read: Transfer| {
        Layer::new(LayerKind::Input {
            read: InputRead::new(0, read),
            color: [1.0; 3],
            curve: 0.0,
        })
    };
    let curve = seiza_stretch::ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.3,
        highlights: 1.0,
    };
    // Sixteen painted masks; a layer limited by the sixteenth.
    let stroke = common::stroke([10.0, 10.0], [20.0, 20.0], 4.0);
    let masked = Picture {
        layers: vec![Layer {
            mask: Some(15),
            ..input(Transfer::of([TransferStage::Curve(curve)]))
        }],
        masks: vec![stroke.clone(); 16],
        ..Picture::default()
    };
    // A batch holds only the masks its layers use: nothing is left out.
    let scene = GpuScene::new(&masked, &place);
    assert_eq!(scene.left_out, Vec::<String>::new());
    // A heal of a luminance layer, which only the CPU heals.
    let luminance = Picture {
        layers: vec![Layer::new(LayerKind::Luminance {
            read: Some(InputRead::new(
                0,
                Transfer::of([TransferStage::Curve(curve)]),
            )),
            target: LuminanceTarget::Replace,
        })],
        masks: vec![stroke],
        heals: vec![LayerHeal {
            layer: 0,
            before_transfer: true,
            offset: [5, 0],
            shift: 0.0,
            matched: None,
            mask: 0,
        }],
        ..Picture::default()
    };
    let scene = GpuScene::new(&luminance, &place);
    assert!(
        scene
            .left_out
            .iter()
            .any(|words| words.contains("a heal of layer 0")),
        "{:?}",
        scene.left_out
    );
    // Two stages that read maps in one transfer.
    let core = CoreStage::new(
        ResolvedCore::new(CoreCompression::default(), 0.1, 0.01).unwrap(),
        Arc::new(LayeredMaps::default()),
    );
    let twice = Picture {
        layers: vec![input(Transfer::of([
            TransferStage::Core(core.clone()),
            TransferStage::Core(core),
            TransferStage::Curve(curve),
        ]))],
        ..Picture::default()
    };
    let scene = GpuScene::new(&twice, &place);
    assert!(
        scene
            .left_out
            .iter()
            .any(|words| words.contains("second stage that reads maps")),
        "{:?}",
        scene.left_out
    );
}

/// A picture with more than one draw holds of everything (layers, painted
/// and computed masks, steps, Finish steps) and a group open across a
/// batch's end: the GPU draws it in batches, leaves nothing out and matches
/// the CPU.
#[test]
fn a_picture_past_every_limit_is_drawn_in_batches_as_the_cpu_draws_it() {
    use seiza_compose::gpu::{
        GpuInput, GpuScene, MAX_COMPUTED_MASKS, MAX_FINISH_STEPS, MAX_LAYERS, MAX_MASKS,
    };
    use seiza_compose::picture::{
        Blend, ComputedMask, FinishKind, FinishStep, InputRead, Layer, LayerKind, Transfer,
        TransferStage,
    };
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let read = |input: usize, midtone: f64| {
        InputRead::new(
            input,
            Transfer::of([TransferStage::Curve(ResolvedCurve::Mtf {
                shadows: 0.0,
                midtone,
                highlights: 1.0,
            })]),
        )
    };
    let count = MAX_LAYERS * 2;
    let mut layers = Vec::new();
    let mut masks = Vec::new();
    let mut computed = Vec::new();
    // A group open across the first batch's end.
    layers.push(Layer::new(LayerKind::GroupBegin));
    for at in 0..count {
        let input = at % 3;
        let midtone = 0.1 + 0.8 * at as f64 / count as f64;
        let mut layer = Layer {
            opacity: 0.08,
            blend: if at % 2 == 0 {
                Blend::Add
            } else {
                Blend::Screen
            },
            ..Layer::added(read(input, midtone), [0.9, 0.5 + 0.01 * at as f32, 0.3])
        };
        // Painted masks past the GPU's room for them.
        if at < MAX_MASKS + 6 {
            let x = 20.0 + 18.0 * at as f32;
            masks.push(common::stroke([x, 40.0], [x + 30.0, 300.0], 25.0));
            layer.mask = Some(masks.len() - 1);
        }
        // Computed masks past the GPU's room for them.
        if (MAX_MASKS + 6..MAX_MASKS + 6 + MAX_COMPUTED_MASKS + 3).contains(&at) {
            computed.push(ComputedMask::foraxx(vec![read((input + 1) % 3, 0.3)], 0.0));
            layer.computed = Some(computed.len() - 1);
        }
        layers.push(layer);
        if at == MAX_LAYERS + 3 {
            layers.push(Layer {
                blend: Blend::Screen,
                ..Layer::new(LayerKind::GroupEnd)
            });
        }
        // Steps in the stack past the GPU's room for them.
        if at % 5 == 4 {
            layers.push(Layer {
                opacity: 0.5,
                ..Layer::new(LayerKind::Step(FinishKind::Curves(0.2)))
            });
        }
        // Steps that draw in stages, in later batches: a local Tone step and
        // a heal, each on a picture a batch before it carried on.
        if at == MAX_LAYERS + 10 {
            layers.push(Layer::new(LayerKind::Step(FinishKind::Tone(
                seiza_compose::tone::Tone {
                    clarity: 0.4,
                    ..seiza_compose::tone::Tone::default()
                },
            ))));
        }
        if at == count - 6 {
            masks.push(common::stroke([150.0, 150.0], [220.0, 180.0], 20.0));
            layers.push(Layer {
                mask: Some(masks.len() - 1),
                ..Layer::new(LayerKind::Step(FinishKind::Heal {
                    offset: [40, -25],
                    shift: [0.0; 3],
                    matched: None,
                }))
            });
        }
    }
    let picture = Picture {
        layers,
        masks,
        computed,
        finish: (0..MAX_FINISH_STEPS + 3)
            .map(|at| FinishStep {
                kind: FinishKind::Saturation(1.0 + 0.02 * at as f32),
                opacity: 1.0,
                mask: None,
                range: None,
            })
            .collect(),
        ..Picture::default()
    };
    let place: Vec<GpuInput> = (0..3).map(|layer| GpuInput { layer, scale: 1.0 }).collect();
    let scene = GpuScene::new(&picture, &place);
    assert!(scene.batches() > 2, "{} batches", scene.batches());
    assert_eq!(scene.left_out, Vec::<String>::new());
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!(
        "batched ({} batches): mean {mean:e}, p99 {p99:e}, max {largest:e}",
        scene.batches()
    );
    assert!(
        mean < 2e-3 && p99 < 1e-2 && largest < 5e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// The three inputs as the GPU holds them.
fn placed() -> Vec<seiza_compose::gpu::GpuInput> {
    (0..3)
        .map(|layer| seiza_compose::gpu::GpuInput { layer, scale: 1.0 })
        .collect()
}

/// One input through a midtones curve.
fn read(input: usize) -> seiza_compose::picture::InputRead {
    use seiza_compose::picture::{InputRead, Transfer, TransferStage};
    InputRead::new(
        input,
        Transfer::of([TransferStage::Curve(seiza_stretch::ResolvedCurve::Mtf {
            shadows: 0.0,
            midtone: 0.3,
            highlights: 1.0,
        })]),
    )
}

/// Layers past one draw that show nothing, so a picture is batched.
fn hidden_layers(count: usize) -> Vec<seiza_compose::picture::Layer> {
    use seiza_compose::picture::{Layer, LayerKind};
    (0..count)
        .map(|_| Layer {
            opacity: 0.0,
            ..Layer::new(LayerKind::Solid {
                color: [1.0, 0.0, 0.0],
            })
        })
        .collect()
}

/// An adjustment of only the layer before it is drawn in that layer's
/// batch: the shader applies it to the layer before blending it, which a
/// batch that starts with the adjustment cannot.
#[test]
fn an_adjustment_of_one_layer_stays_in_its_layer_s_batch() {
    use seiza_compose::gpu::{GpuScene, MAX_MASKS};
    use seiza_compose::picture::{Adjustment, Layer, LayerKind};
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let mut layers = Vec::new();
    let mut masks = Vec::new();
    // Every mask one draw holds, then a layer, then its own adjustment with
    // one mask more: the draw is full just before the adjustment.
    for at in 0..MAX_MASKS {
        let x = 10.0 + 20.0 * at as f32;
        masks.push(common::stroke([x, 30.0], [x + 30.0, 300.0], 20.0));
        layers.push(Layer {
            opacity: 0.05,
            mask: Some(at),
            ..Layer::added(read(at % 3), [0.5, 0.5, 0.5])
        });
    }
    layers.push(Layer {
        opacity: 0.5,
        ..Layer::added(read(1), [0.3, 0.6, 0.9])
    });
    masks.push(common::stroke([0.0, 0.0], [520.0, 390.0], 600.0));
    layers.push(Layer {
        own: true,
        mask: Some(MAX_MASKS),
        ..Layer::new(LayerKind::Adjustment(Adjustment::Exposure(1.5)))
    });
    let picture = Picture {
        layers,
        masks,
        ..Picture::default()
    };
    let scene = GpuScene::new(&picture, &placed());
    assert!(scene.batches() > 1, "{} batches", scene.batches());
    assert_eq!(scene.left_out, Vec::<String>::new());
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let (mean, p99, largest) = gap(&cpu, &gpu);
    assert!(
        mean < 2e-3 && p99 < 1e-2 && largest < 5e-2,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
}

/// A batched picture's Finish steps stay Finish steps, in the last batch:
/// two overlapping heals both copy from the picture without heals, and a
/// local Tone step measures it, as on the CPU.
#[test]
fn finish_steps_of_a_batched_picture_stay_finish_steps() {
    use seiza_compose::gpu::GpuScene;
    use seiza_compose::picture::{FinishKind, FinishStep, Layer};
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let heal = || FinishStep {
        kind: FinishKind::Heal {
            offset: [30, 0],
            shift: [0.0; 3],
            matched: None,
        },
        opacity: 1.0,
        mask: Some(0),
        range: None,
    };
    let mut heals = Picture {
        layers: vec![Layer::added(read(0), [1.0, 1.0, 1.0])],
        masks: vec![common::stroke([100.0, 100.0], [300.0, 200.0], 40.0)],
        finish: vec![heal(), heal()],
        ..Picture::default()
    };
    heals.layers.extend(hidden_layers(30));
    let mut all = everything();
    all.layers.extend(hidden_layers(30));
    for picture in [heals, all] {
        let scene = GpuScene::new(&picture, &placed());
        assert!(scene.batches() > 1, "{} batches", scene.batches());
        assert_eq!(scene.left_out, Vec::<String>::new());
        let Some((cpu, gpu)) = both(&picture, &images) else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let (mean, p99, largest) = gap(&cpu, &gpu);
        assert!(
            mean < 2e-3 && p99 < 1e-2 && largest < 5e-2,
            "mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
    }
}

/// A picture with no layers whose masks pass what one draw holds is one
/// draw, not a panic.
#[test]
fn a_picture_without_layers_past_the_masks_is_one_draw() {
    use seiza_compose::gpu::{GpuScene, MAX_MASKS};
    use seiza_compose::picture::ComputedMask;
    let picture = Picture {
        masks: (0..=MAX_MASKS)
            .map(|at| common::stroke([at as f32, 0.0], [at as f32, 9.0], 3.0))
            .collect(),
        computed: vec![ComputedMask {
            added: Some(MAX_MASKS),
            ..ComputedMask::foraxx(vec![read(0)], 0.0)
        }],
        ..Picture::default()
    };
    assert_eq!(GpuScene::new(&picture, &placed()).batches(), 1);
}

/// What a later batch cannot draw is named by its place in the whole
/// picture, not in its batch.
#[test]
fn what_a_later_batch_leaves_out_is_named_by_its_place_in_the_picture() {
    use seiza_compose::gpu::{GpuScene, MAX_HEALS};
    use seiza_compose::picture::{Layer, LayerHeal, LayerKind, LuminanceTarget};
    let mut layers = hidden_layers(30);
    layers.push(Layer::new(LayerKind::Luminance {
        read: Some(read(0)),
        target: LuminanceTarget::Replace,
    }));
    let heal = |layer: usize, mask: usize| LayerHeal {
        layer,
        before_transfer: true,
        offset: [3, 3],
        shift: 0.0,
        matched: None,
        mask,
    };
    let luminance = Picture {
        layers,
        masks: vec![common::stroke([0.0, 0.0], [10.0, 10.0], 5.0)],
        heals: vec![heal(30, 0)],
        ..Picture::default()
    };
    assert_eq!(
        GpuScene::new(&luminance, &placed()).left_out,
        ["a heal of layer 30, which is not an input's"]
    );
    // More heals of one layer than a draw holds.
    let many = Picture {
        layers: (0..30)
            .map(|_| Layer::added(read(0), [0.1, 0.1, 0.1]))
            .collect(),
        masks: (0..=MAX_HEALS)
            .map(|at| common::stroke([at as f32 * 10.0, 0.0], [at as f32 * 10.0, 50.0], 4.0))
            .collect(),
        heals: (0..=MAX_HEALS).map(|at| heal(27, at)).collect(),
        ..Picture::default()
    };
    assert_eq!(
        GpuScene::new(&many, &placed()).left_out,
        ["a heal of layer 27"]
    );
}

/// A color mixer and a color grading, as steps on the picture and as steps
/// in the stack, under opacity, a painted mask and a range mask, in an SDR
/// picture and in an HDR one whose values rise above SDR white, are drawn
/// on the GPU as the CPU renders them.
#[test]
fn a_color_mixer_and_a_color_grading_match_the_cpu() {
    use seiza_compose::grade::{ColorGrading, ColorMixer, Grade, HueAdjust};
    use seiza_compose::picture::{
        Adjustment, FinishKind, FinishStep, InputRead, Layer, LayerKind, RangeMask, Transfer,
        TransferStage,
    };
    use seiza_compose::space::WorkingSpace;
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let curve = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.3,
        highlights: 1.0,
    };
    let read = |input: usize| InputRead::new(input, Transfer::of([TransferStage::Curve(curve)]));
    let adjust = |hue, saturation, luminance| HueAdjust {
        hue,
        saturation,
        luminance,
    };
    let mixer = FinishKind::ColorMixer(ColorMixer {
        red: adjust(0.8, 0.5, -0.6),
        orange: adjust(-0.4, -0.7, 0.5),
        green: adjust(-1.0, 1.0, 1.0),
        aqua: adjust(0.6, -1.0, 0.0),
        blue: adjust(0.3, 0.6, -1.0),
        magenta: adjust(-0.7, 0.4, 0.8),
        ..ColorMixer::default()
    });
    let grade = |hue, saturation, luminance| Grade {
        hue,
        saturation,
        luminance,
    };
    let grading = FinishKind::ColorGrading(ColorGrading {
        shadows: grade(230.0, 0.9, -0.6),
        midtones: grade(20.0, 0.5, 0.4),
        highlights: grade(55.0, 1.0, 1.0),
        global: grade(300.0, 0.3, -0.2),
        blending: 0.7,
        balance: -0.4,
    });
    // Three colors, lifted so an HDR picture reaches above SDR white.
    let layers = |stops: f32| {
        vec![
            Layer::added(read(0), [1.0, 0.25, 0.1]),
            Layer::added(read(1), [0.1, 0.8, 0.9]),
            Layer::added(read(2), [0.3, 0.1, 0.9]),
            Layer::new(LayerKind::Adjustment(Adjustment::Exposure(stops))),
        ]
    };
    let step = |kind: &FinishKind| FinishStep {
        kind: kind.clone(),
        opacity: 1.0,
        mask: None,
        range: None,
    };
    let masks = vec![common::layered_stroke([120.0, 90.0], [400.0, 300.0], 70.0)];
    let range = Some(RangeMask {
        low: 0.25,
        high: 2.0,
        feather: 0.15,
    });
    for (name, space, headroom, stops) in [
        ("sdr", WorkingSpace::Srgb, 0.0, 0.0),
        ("hdr", WorkingSpace::Rec2020, 2.0, 1.2),
    ] {
        let shell = Picture {
            layers: layers(stops),
            masks: masks.clone(),
            space,
            headroom,
            ..Picture::default()
        };
        let Some((plain, _)) = both(&shell, &images) else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let above = plain.iter().filter(|value| **value > 1.0).count();
        if headroom > 0.0 {
            assert!(above > 1000, "the picture reaches above SDR white: {above}");
        }
        // Each step whole; then both with opacity, a painted mask and a
        // range mask; then both in the stack, one inside a group.
        let whole = |kind: &FinishKind| Picture {
            finish: vec![step(kind)],
            ..shell.clone()
        };
        let limited = Picture {
            finish: vec![
                FinishStep {
                    opacity: 0.6,
                    mask: Some(0),
                    ..step(&mixer)
                },
                FinishStep {
                    range,
                    ..step(&grading)
                },
            ],
            ..shell.clone()
        };
        let mut stacked = shell.clone();
        stacked.layers.insert(
            2,
            Layer {
                opacity: 0.8,
                mask: Some(0),
                ..Layer::new(LayerKind::Step(grading.clone()))
            },
        );
        stacked.layers.insert(0, Layer::new(LayerKind::GroupBegin));
        stacked.layers.insert(
            2,
            Layer {
                range,
                ..Layer::new(LayerKind::Step(mixer.clone()))
            },
        );
        stacked.layers.insert(3, Layer::new(LayerKind::GroupEnd));
        for (kind, picture) in [
            ("mixer", whole(&mixer)),
            ("grading", whole(&grading)),
            ("limited", limited),
            ("stacked", stacked),
        ] {
            let (cpu, gpu) = both(&picture, &images).unwrap();
            // The step changes the picture, and keeps what is above white
            // above it.
            let changed = cpu
                .iter()
                .zip(&plain)
                .filter(|(a, b)| (*a - *b).abs() > 0.02)
                .count();
            assert!(changed > 10_000, "{name} {kind}: {changed} values changed");
            let kept = cpu.iter().filter(|value| **value > 1.0).count();
            eprintln!("{name} {kind}: {kept} values above white, {above} before");
            if headroom > 0.0 {
                assert!(kept > 1000, "{name} {kind}: {kept} above white");
            }
            let (mean, p99, largest) = gap(&cpu, &gpu);
            eprintln!("{name} {kind}: mean {mean:e}, p99 {p99:e}, max {largest:e}");
            assert!(
                mean < 2e-3 && p99 < 1e-2,
                "{name} {kind}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
            );
        }
    }
}

/// A tone curve at its defaults leaves the picture as it is, a channel
/// below 0 included, on the GPU as on the CPU, as a Finish step and as a
/// step in the stack.
#[test]
fn a_tone_curve_at_its_defaults_leaves_a_negative_channel_as_it_is() {
    use seiza_compose::curve::{CurveChannels, ToneCurve};
    use seiza_compose::picture::{
        FinishKind, FinishStep, InputRead, Layer, LayerKind, Transfer, TransferStage,
    };
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs[1..2].iter().collect();
    let read = InputRead::new(
        0,
        Transfer::of([TransferStage::Curve(ResolvedCurve::Mtf {
            shadows: 0.0,
            midtone: 0.3,
            highlights: 1.0,
        })]),
    );
    // A color with a negative part gives the picture a channel below 0.
    let layers = vec![Layer::added(read, [1.0, -0.4, 0.5])];
    let plain = Picture {
        layers: layers.clone(),
        ..Picture::default()
    };
    for channels in [CurveChannels::Luminance, CurveChannels::Rgb] {
        let curve = ToneCurve {
            channels,
            ..ToneCurve::default()
        };
        assert!(curve.is_identity());
        let kind = FinishKind::ToneCurve(curve);
        let finished = Picture {
            finish: vec![FinishStep {
                kind: kind.clone(),
                opacity: 1.0,
                mask: None,
                range: None,
            }],
            ..plain.clone()
        };
        let mut stacked = plain.clone();
        stacked.layers.push(Layer::new(LayerKind::Step(kind)));
        let Some((without, _)) = both(&plain, &images) else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let negative = without.iter().filter(|value| **value < -0.01).count();
        assert!(negative > 10_000, "{negative} values below 0");
        for (name, picture) in [("Finish", finished), ("stack", stacked)] {
            let (cpu, gpu) = both(&picture, &images).unwrap();
            assert!(cpu == without, "{channels:?}, {name}: the CPU changed it");
            let kept = gpu.iter().filter(|value| **value < -0.01).count();
            let (mean, p99, largest) = gap(&cpu, &gpu);
            eprintln!(
                "identity curve, {channels:?}, {name}: {kept} of {negative} below 0, \
                 mean {mean:e}, p99 {p99:e}, max {largest:e}"
            );
            assert_eq!(kept, negative, "{channels:?}, {name}");
            assert!(
                mean < 1e-3 && p99 < 5e-3,
                "{channels:?}, {name}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
            );
        }
    }
}

/// A tone curve, with its regions, with a point curve and with both, of the
/// luminance and of red, green and blue, as a step on the picture and in
/// the stack under opacity and masks, in an SDR picture and in an HDR one,
/// is drawn on the GPU from its row of the stretch table as the CPU
/// evaluates it.
#[test]
fn a_tone_curve_matches_the_cpu() {
    use seiza_compose::curve::{CurveChannels, ToneCurve};
    use seiza_compose::picture::{
        Adjustment, FinishKind, FinishStep, InputRead, Layer, LayerKind, RangeMask, Transfer,
        TransferStage,
    };
    use seiza_compose::space::WorkingSpace;
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let curve = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.3,
        highlights: 1.0,
    };
    let read = |input: usize| InputRead::new(input, Transfer::of([TransferStage::Curve(curve)]));
    let regions = ToneCurve {
        shadows: 1.0,
        darks: -0.7,
        lights: 0.8,
        highlights: -1.0,
        splits: [0.15, 0.4, 0.7],
        ..ToneCurve::default()
    };
    let points = ToneCurve {
        points: vec![[0.0, 0.03], [0.12, 0.3], [0.45, 0.5], [0.8, 0.95]],
        channels: CurveChannels::Rgb,
        ..ToneCurve::default()
    };
    let composed = ToneCurve {
        points: vec![[0.2, 0.35], [0.6, 0.7]],
        ..regions.clone()
    };
    let step = |curve: &ToneCurve| FinishStep {
        kind: FinishKind::ToneCurve(curve.clone()),
        opacity: 1.0,
        mask: None,
        range: None,
    };
    let range = Some(RangeMask {
        low: 0.2,
        high: 2.0,
        feather: 0.1,
    });
    for (name, space, headroom, stops) in [
        ("sdr", WorkingSpace::Srgb, 0.0, 0.0),
        ("hdr", WorkingSpace::Rec2020, 2.0, 1.2),
    ] {
        let shell = Picture {
            layers: vec![
                Layer::added(read(0), [1.0, 0.25, 0.1]),
                Layer::added(read(1), [0.1, 0.8, 0.9]),
                Layer::added(read(2), [0.3, 0.1, 0.9]),
                Layer::new(LayerKind::Adjustment(Adjustment::Exposure(stops))),
            ],
            masks: vec![common::layered_stroke([120.0, 90.0], [400.0, 300.0], 70.0)],
            space,
            headroom,
            ..Picture::default()
        };
        let Some((plain, _)) = both(&shell, &images) else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let above = plain.iter().filter(|value| **value > 1.0).count();
        let whole = |curve: &ToneCurve| Picture {
            finish: vec![step(curve)],
            ..shell.clone()
        };
        // Two curves as steps, each with its own row, one under a painted
        // mask at part opacity and one under a range mask.
        let limited = Picture {
            finish: vec![
                FinishStep {
                    opacity: 0.6,
                    mask: Some(0),
                    ..step(&regions)
                },
                FinishStep {
                    range,
                    ..step(&points)
                },
            ],
            ..shell.clone()
        };
        // In the stack: one inside a group, one over every layer.
        let mut stacked = shell.clone();
        stacked.layers.push(Layer {
            opacity: 0.8,
            mask: Some(0),
            ..Layer::new(LayerKind::Step(FinishKind::ToneCurve(composed.clone())))
        });
        stacked.layers.insert(0, Layer::new(LayerKind::GroupBegin));
        stacked.layers.insert(
            2,
            Layer::new(LayerKind::Step(FinishKind::ToneCurve(points.clone()))),
        );
        stacked.layers.insert(3, Layer::new(LayerKind::GroupEnd));
        for (kind, picture) in [
            ("regions", whole(&regions)),
            ("points", whole(&points)),
            ("composed", whole(&composed)),
            ("limited", limited),
            ("stacked", stacked),
        ] {
            let (cpu, gpu) = both(&picture, &images).unwrap();
            let changed = cpu
                .iter()
                .zip(&plain)
                .filter(|(a, b)| (*a - *b).abs() > 0.02)
                .count();
            assert!(changed > 10_000, "{name} {kind}: {changed} values changed");
            let kept = cpu.iter().filter(|value| **value > 1.0).count();
            eprintln!("{name} {kind}: {kept} values above white, {above} before");
            if headroom > 0.0 {
                assert!(kept > 1000, "{name} {kind}: {kept} above white");
            }
            let (mean, p99, largest) = gap(&cpu, &gpu);
            eprintln!("{name} {kind}: mean {mean:e}, p99 {p99:e}, max {largest:e}");
            assert!(
                mean < 2e-3 && p99 < 1e-2,
                "{name} {kind}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
            );
        }
    }
}

/// The inputs with every sample multiplied by `factor`, so an input's
/// largest sample is not 1 and the GPU reads it through its scale.
fn inputs_times(factor: f32) -> [LinearImage; 3] {
    inputs().map(|image| {
        let data = image.data.iter().map(|value| value * factor).collect();
        LinearImage::new(image.width, image.height, 1, data).unwrap()
    })
}

/// A mask of gradients and a stroke: a linear gradient, a radial one added
/// to it, a stroke taken away, and the whole intersected with a second
/// radial gradient that covers outside its ellipse.
fn gradient_mask() -> Vec<seiza_compose::picture::MaskPart> {
    use seiza_compose::picture::{
        GradientEasing, LinearGradient, MaskPart, RadialGradient, SegmentBlend,
    };
    let mut parts = vec![
        MaskPart::Linear(LinearGradient::new([80.0, 60.0], [330.0, 250.0])),
        RadialGradient {
            rotation: 0.6,
            feather: 0.7,
            ..RadialGradient::new([380.0, 120.0], [110.0, 60.0])
        }
        .added(),
    ];
    parts.extend(
        common::stroke([120.0, 300.0], [300.0, 180.0], 26.0)
            .into_iter()
            .map(|part| part.with(0.0, SegmentBlend::Toward)),
    );
    parts.push(
        RadialGradient {
            feather: 0.3,
            inverted: true,
            easing: GradientEasing::Linear,
            ..RadialGradient::new([250.0, 200.0], [40.0, 70.0])
        }
        .intersected(),
    );
    parts
}

/// Pictures with `kind` wherever a step can go: as a Finish step under a
/// painted mask and a range mask, as a step in the stack under opacity and
/// a mask of gradients, as a step on one layer (in a group with it), and
/// each of the first two again in a picture with HDR headroom. The inputs'
/// samples are `factor` times the usual ones, and read through a scale
/// that undoes it.
fn placements(
    kind: &seiza_compose::picture::FinishKind,
    factor: f32,
) -> Vec<(&'static str, Picture)> {
    use seiza_compose::picture::{
        Blend, FinishStep, InputRead, Layer, LayerKind, RangeMask, Transfer, TransferStage,
    };
    use seiza_stretch::ResolvedCurve;
    let curve = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.3,
        highlights: 1.0,
    };
    let read = |input: usize| {
        InputRead::new(
            input,
            Transfer::of([
                TransferStage::Scale(1.0 / factor),
                TransferStage::Curve(curve),
            ]),
        )
    };
    let step = || Layer::new(LayerKind::Step(kind.clone()));
    let layers = [
        Layer::added(read(0), [1.0, 0.25, 0.1]),
        Layer::added(read(1), [0.1, 0.8, 0.3]),
        Layer::added(read(2), [0.2, 0.15, 0.9]),
    ];
    let base = Picture {
        layers: layers.to_vec(),
        masks: vec![
            common::stroke([60.0, 50.0], [400.0, 300.0], 70.0),
            gradient_mask(),
        ],
        ..Picture::default()
    };
    let finished = Picture {
        finish: vec![FinishStep {
            kind: kind.clone(),
            opacity: 0.9,
            mask: Some(0),
            range: Some(RangeMask {
                low: 0.08,
                high: 3.0,
                feather: 0.1,
            }),
        }],
        ..base.clone()
    };
    let stacked = Picture {
        layers: vec![
            layers[0].clone(),
            layers[1].clone(),
            Layer {
                opacity: 0.8,
                mask: Some(1),
                ..step()
            },
            layers[2].clone(),
        ],
        ..base.clone()
    };
    let on_a_layer = Picture {
        layers: vec![
            layers[0].clone(),
            Layer::new(LayerKind::GroupBegin),
            layers[1].clone(),
            step(),
            Layer {
                blend: Blend::Add,
                ..Layer::new(LayerKind::GroupEnd)
            },
            layers[2].clone(),
        ],
        ..base.clone()
    };
    let hdr = |picture: &Picture| Picture {
        headroom: 2.0,
        ..picture.clone()
    };
    vec![
        ("HDR, a Finish step", hdr(&finished)),
        ("HDR, a step in the stack", hdr(&stacked)),
        ("a Finish step", finished),
        ("a step in the stack", stacked),
        ("a step on one layer", on_a_layer),
    ]
}

/// Holds the GPU to the CPU for `kind` in every placement, with inputs
/// whose largest sample is 1, below it and above it. `changes` says
/// whether the step is expected to change the picture.
fn check_placements(label: &str, kind: &seiza_compose::picture::FinishKind, changes: bool) {
    use seiza_compose::gpu::{GpuInput, GpuScene};
    for factor in [1.0_f32, 0.6, 3.5] {
        let inputs = inputs_times(factor);
        let images: Vec<&LinearImage> = inputs.iter().collect();
        for (name, picture) in placements(kind, factor) {
            let places: Vec<GpuInput> =
                (0..3).map(|layer| GpuInput { layer, scale: 1.0 }).collect();
            assert_eq!(
                GpuScene::new(&picture, &places).left_out,
                Vec::<String>::new(),
                "{label}, {name}"
            );
            let Some((cpu, gpu)) = both(&picture, &images) else {
                eprintln!("no GPU: the GPU compositor was not checked");
                return;
            };
            let (mean, p99, largest) = gap(&cpu, &gpu);
            eprintln!(
                "{label}, {name}, inputs x{factor}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
            );
            assert!(
                mean < 1e-3 && p99 < 5e-3,
                "{label}, {name}, inputs x{factor}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
            );
            // The step does something, so the two renders agree on more
            // than a picture it left alone.
            let mut without = picture.clone();
            without.finish.clear();
            without
                .layers
                .retain(|layer| !matches!(layer.kind, seiza_compose::picture::LayerKind::Step(_)));
            let source = ImageSource::new(images.clone()).unwrap();
            let plain = render_image(
                &without,
                &source,
                whole(images[0]),
                &RenderOptions::default(),
            )
            .unwrap()
            .data;
            let (moved, _, _) = gap(&plain, &cpu);
            // One layer is one color, which a step of color alone leaves.
            let one_color = name == "a step on one layer"
                && matches!(kind, seiza_compose::picture::FinishKind::ColorNoise(_));
            if changes && one_color {
                assert!(moved < 2e-5, "{label}, {name}: the step moved {moved:e}");
            } else if changes {
                assert!(moved > 2e-5, "{label}, {name}: the step moved {moved:e}");
            } else {
                // To the bit; an uncovered pixel is NaN in both.
                let bits = |values: &[f32]| -> Vec<u32> {
                    values.iter().map(|value| value.to_bits()).collect()
                };
                assert!(
                    bits(&plain) == bits(&cpu),
                    "{label}, {name}: the step changed the picture"
                );
            }
            if picture.headroom > 0.0 {
                let above = cpu.iter().filter(|value| **value > 1.0).count();
                assert!(above > 100, "{label}, {name}: {above} values above white");
            }
        }
    }
}

/// A white balance, as a Finish step, in the stack and on one layer, under
/// masks, in SDR and HDR pictures and from inputs of any scale: the GPU
/// multiplies the light of each channel by the gains the CPU does.
#[test]
fn a_white_balance_matches_the_cpu() {
    use seiza_compose::picture::FinishKind;
    use seiza_compose::white_balance::WhiteBalance;
    for (temperature, tint) in [(0.6, -0.35), (-0.8, 0.5)] {
        check_placements(
            &format!("white balance {temperature} {tint}"),
            &FinishKind::WhiteBalance(WhiteBalance { temperature, tint }),
            true,
        );
    }
    check_placements(
        "white balance at 0",
        &FinishKind::WhiteBalance(WhiteBalance::default()),
        false,
    );
}

/// A roll-off of the highlights in the same placements: the GPU scales a
/// pixel whose brightest channel is above the knee as the CPU does, toward
/// the peak of the picture the step works on.
#[test]
fn a_roll_off_matches_the_cpu() {
    use seiza_compose::picture::FinishKind;
    use seiza_compose::roll_off::RollOff;
    // A low knee, which the test pictures reach in an HDR picture too.
    check_placements(
        "roll-off",
        &FinishKind::RollOff(RollOff {
            knee: 0.3,
            peak: 1.0,
            ceiling: None,
        }),
        true,
    );
    // With a ceiling, which compresses the range above a knee under a
    // value the host chooses: here under SDR white's half.
    check_placements(
        "roll-off to a ceiling",
        &FinishKind::RollOff(RollOff {
            knee: 0.4,
            peak: 1.0,
            ceiling: Some(0.5),
        }),
        true,
    );
}

/// An unsharp mask in the same placements: the GPU measures the Gaussian
/// and the window's means and range in the step's layer of the local
/// textures, and sharpens as the CPU does.
#[test]
fn an_unsharp_mask_matches_the_cpu() {
    use seiza_compose::picture::FinishKind;
    use seiza_compose::sharpen::UnsharpMask;
    for step in [
        UnsharpMask {
            amount: 2.0,
            radius: 1.0,
            threshold: 0.0,
            masking: 0.0,
        },
        UnsharpMask {
            amount: 4.0,
            radius: 2.6,
            threshold: 0.002,
            masking: 0.15,
        },
    ] {
        check_placements(
            &format!("unsharp mask, radius {}", step.radius),
            &FinishKind::Unsharp(step),
            true,
        );
    }
    check_placements(
        "unsharp mask at an amount of 0",
        &FinishKind::Unsharp(UnsharpMask {
            radius: 3.0,
            masking: 0.5,
            ..UnsharpMask::default()
        }),
        false,
    );
}

/// A glow in the same placements: the GPU measures the light each pixel
/// gives the glow and its Gaussian in the step's layer of the local
/// textures, and adds it as the CPU does.
#[test]
fn a_glow_matches_the_cpu() {
    use seiza_compose::glow::Glow;
    use seiza_compose::picture::FinishKind;
    for step in [
        Glow {
            amount: 0.8,
            radius: 3.0,
            black_point: 0.1,
        },
        Glow {
            amount: 1.0,
            radius: 12.0,
            black_point: 0.3,
        },
    ] {
        check_placements(
            &format!("glow, radius {}", step.radius),
            &FinishKind::Glow(step),
            true,
        );
    }
    check_placements(
        "glow at an amount of 0",
        &FinishKind::Glow(Glow {
            radius: 8.0,
            ..Glow::default()
        }),
        false,
    );
}

/// A color noise reduction in the same placements.
#[test]
fn a_color_noise_reduction_matches_the_cpu() {
    use seiza_compose::color_noise::ColorNoise;
    use seiza_compose::picture::FinishKind;
    for step in [
        ColorNoise {
            amount: 1.0,
            radius: 2.0,
            protect_above: 1.0,
        },
        ColorNoise {
            amount: 0.8,
            radius: 9.0,
            protect_above: 0.4,
        },
    ] {
        check_placements(
            &format!("color noise, radius {}", step.radius),
            &FinishKind::ColorNoise(step),
            true,
        );
    }
    check_placements(
        "color noise at an amount of 0",
        &FinishKind::ColorNoise(ColorNoise {
            amount: 0.0,
            ..ColorNoise::default()
        }),
        false,
    );
}

/// A local histogram equalization in the same placements: the GPU counts
/// the window's eight bins in two layers of the local textures.
#[test]
fn a_local_equalization_matches_the_cpu() {
    use seiza_compose::equalize::LocalEqualization;
    use seiza_compose::picture::FinishKind;
    for step in [
        LocalEqualization {
            amount: 1.0,
            limit: 2.0,
            radius: 10.0,
        },
        LocalEqualization {
            amount: 0.6,
            limit: 4.0,
            radius: 40.0,
        },
    ] {
        check_placements(
            &format!("local equalization, radius {}", step.radius),
            &FinishKind::LocalEqualization(step),
            true,
        );
    }
    check_placements(
        "local equalization at a limit of 1",
        &FinishKind::LocalEqualization(LocalEqualization {
            limit: 1.0,
            ..LocalEqualization::default()
        }),
        false,
    );
}

/// A white balance and an unsharp mask of a picture with a channel below
/// 0. At their defaults both renders leave the picture as it is, to the
/// bit on the CPU. Set, neither render clips the negative channel: the
/// white balance scales it with its sign, and the unsharp mask scales it
/// with the pixel.
#[test]
fn white_balance_and_unsharp_mask_keep_a_negative_channel() {
    use seiza_compose::picture::{
        FinishKind, FinishStep, InputRead, Layer, LayerKind, Transfer, TransferStage,
    };
    use seiza_compose::sharpen::UnsharpMask;
    use seiza_compose::white_balance::WhiteBalance;
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs[1..2].iter().collect();
    let read = InputRead::new(
        0,
        Transfer::of([TransferStage::Curve(ResolvedCurve::Mtf {
            shadows: 0.0,
            midtone: 0.3,
            highlights: 1.0,
        })]),
    );
    let plain = Picture {
        layers: vec![Layer::added(read, [1.0, -0.4, 0.5])],
        ..Picture::default()
    };
    let Some((without, _)) = both(&plain, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let negative = without.iter().filter(|value| **value < -0.01).count();
    assert!(negative > 10_000, "{negative} values below 0");
    let sharpen = UnsharpMask {
        amount: 2.0,
        radius: 1.5,
        ..UnsharpMask::default()
    };
    let warm = WhiteBalance {
        temperature: 0.5,
        tint: 0.3,
    };
    for (label, kind, identity) in [
        (
            "white balance at 0",
            FinishKind::WhiteBalance(WhiteBalance::default()),
            true,
        ),
        (
            "unsharp mask at 0",
            FinishKind::Unsharp(UnsharpMask::default()),
            true,
        ),
        ("white balance", FinishKind::WhiteBalance(warm), false),
        ("unsharp mask", FinishKind::Unsharp(sharpen), false),
    ] {
        let finished = Picture {
            finish: vec![FinishStep {
                kind: kind.clone(),
                opacity: 1.0,
                mask: None,
                range: None,
            }],
            ..plain.clone()
        };
        let mut stacked = plain.clone();
        stacked.layers.push(Layer::new(LayerKind::Step(kind)));
        for (name, picture) in [("Finish", finished), ("stack", stacked)] {
            let (cpu, gpu) = both(&picture, &images).unwrap();
            if identity {
                assert!(cpu == without, "{label}, {name}: the CPU changed it");
            }
            let on_cpu = cpu.iter().filter(|value| **value < -0.01).count();
            let on_gpu = gpu.iter().filter(|value| **value < -0.01).count();
            let (mean, p99, largest) = gap(&cpu, &gpu);
            eprintln!(
                "{label}, {name}: {on_cpu} and {on_gpu} of {negative} below 0, \
                 mean {mean:e}, p99 {p99:e}, max {largest:e}"
            );
            // The same pixels are negative before and after, on both.
            assert!(
                on_cpu.abs_diff(negative) < negative / 20 && on_gpu.abs_diff(on_cpu) < 50,
                "{label}, {name}: {on_cpu} on the CPU, {on_gpu} on the GPU, {negative} before"
            );
            assert!(
                mean < 1e-3 && p99 < 5e-3,
                "{label}, {name}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
            );
        }
    }
}

/// Gradients as parts of painted masks, wherever a mask goes: on a layer,
/// on a layer clipped to it, on a step in the stack, on a Finish step
/// beside a range mask, and as a computed mask's touch-ups. Linear and
/// radial, eased both ways, turned and inverted, added, taken away and
/// intersected, before and after strokes.
#[test]
fn gradient_masks_match_the_cpu() {
    use seiza_compose::picture::{
        ComputedMask, FinishKind, FinishStep, GradientEasing, InputRead, Layer, LayerKind,
        LinearGradient, MaskPart, RadialGradient, RangeMask, SegmentBlend, Transfer, TransferStage,
    };
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let curve = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.3,
        highlights: 1.0,
    };
    let read = |input: usize| InputRead::new(input, Transfer::of([TransferStage::Curve(curve)]));
    let smooth = LinearGradient {
        easing: GradientEasing::Smooth,
        ..LinearGradient::new([420.0, 40.0], [150.0, 330.0])
    };
    let masks: Vec<Vec<MaskPart>> = vec![
        // A linear gradient alone.
        vec![LinearGradient::new([100.0, 0.0], [400.0, 0.0]).into()],
        // A radial gradient alone, turned, with a wide feather.
        vec![
            RadialGradient {
                rotation: -0.9,
                feather: 0.8,
                ..RadialGradient::new([260.0, 190.0], [200.0, 90.0])
            }
            .into(),
        ],
        // Gradients and a stroke, each of the three ways.
        gradient_mask(),
        // A stroke first, then a gradient at part strength that raises
        // the mask, and one that lowers it.
        {
            let mut parts = common::layered_stroke([90.0, 80.0], [420.0, 300.0], 40.0);
            parts.push(MaskPart::from(smooth).with(0.5, SegmentBlend::Raise));
            parts.push(
                MaskPart::from(RadialGradient::new([150.0, 280.0], [90.0, 90.0]))
                    .with(0.2, SegmentBlend::Lower),
            );
            parts
        },
        // A hard-edged ellipse, and a gradient whose points coincide,
        // which covers nothing.
        vec![
            RadialGradient {
                feather: 0.0,
                ..RadialGradient::new([300.0, 150.0], [120.0, 50.0])
            }
            .into(),
            LinearGradient::new([200.0, 200.0], [200.0, 200.0]).added(),
        ],
    ];
    let picture = Picture {
        layers: vec![
            Layer::added(read(0), [1.0, 0.2, 0.1]),
            Layer {
                mask: Some(0),
                ..Layer::added(read(1), [0.1, 0.9, 0.3])
            },
            Layer {
                mask: Some(1),
                clip: Some(0),
                computed: Some(0),
                ..Layer::added(read(2), [0.2, 0.1, 0.8])
            },
            Layer {
                mask: Some(2),
                ..Layer::new(LayerKind::Step(FinishKind::Curves(0.7)))
            },
            Layer {
                mask: Some(4),
                opacity: 0.6,
                ..Layer::new(LayerKind::Solid {
                    color: [0.9, 0.7, 0.2],
                })
            },
        ],
        computed: vec![ComputedMask {
            added: Some(1),
            removed: Some(3),
            ..ComputedMask::foraxx(vec![read(0), read(2)], 0.0)
        }],
        masks,
        finish: vec![FinishStep {
            kind: FinishKind::Saturation(1.9),
            opacity: 1.0,
            mask: Some(3),
            range: Some(RangeMask {
                low: 0.2,
                high: 1.5,
                feather: 0.2,
            }),
        }],
        ..Picture::default()
    };
    let Some((cpu, gpu)) = both(&picture, &images) else {
        eprintln!("no GPU: the GPU compositor was not checked");
        return;
    };
    let (mean, p99, largest) = gap(&cpu, &gpu);
    eprintln!("gradient masks: mean {mean:e}, p99 {p99:e}, max {largest:e}");
    assert!(
        mean < 1e-3 && p99 < 5e-3,
        "mean {mean:e}, p99 {p99:e}, max {largest:e}"
    );
    // The masks are doing something: without them the picture differs.
    let mut unmasked = picture.clone();
    unmasked.masks.clear();
    let source = ImageSource::new(images.clone()).unwrap();
    let plain = render_image(
        &unmasked,
        &source,
        whole(images[0]),
        &RenderOptions::default(),
    )
    .unwrap()
    .data;
    assert!(gap(&plain, &cpu).0 > 1e-2);
}

/// More masks of gradients than one draw holds are drawn in batches, and a
/// mask of many gradients that blend in turn is drawn in order, as the CPU
/// draws them.
#[test]
fn many_gradients_are_batched_and_drawn_in_order() {
    use seiza_compose::gpu::{GpuInput, GpuScene, MAX_MASKS};
    use seiza_compose::picture::{
        InputRead, Layer, LinearGradient, MaskPart, RadialGradient, SegmentBlend, Transfer,
        TransferStage,
    };
    use seiza_stretch::ResolvedCurve;
    let inputs = inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let curve = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.3,
        highlights: 1.0,
    };
    let read = |input: usize| InputRead::new(input, Transfer::of([TransferStage::Curve(curve)]));
    let places: Vec<GpuInput> = (0..3).map(|layer| GpuInput { layer, scale: 1.0 }).collect();
    // One mask of 48 gradients, each blended another way than the last.
    let blends = [
        SegmentBlend::Toward,
        SegmentBlend::Raise,
        SegmentBlend::Lower,
    ];
    let many: Vec<MaskPart> = (0..48)
        .map(|index| {
            let turn = index as f32 * 0.7;
            let center = [260.0 + 180.0 * turn.cos(), 195.0 + 130.0 * turn.sin()];
            let part: MaskPart = if index % 2 == 0 {
                RadialGradient {
                    rotation: turn,
                    inverted: index % 3 == 0,
                    ..RadialGradient::new(center, [70.0, 35.0])
                }
                .into()
            } else {
                LinearGradient::new(center, [260.0, 195.0]).into()
            };
            part.with(
                0.2 + 0.8 * ((index * 5) % 7) as f32 / 6.0,
                blends[index % 3],
            )
        })
        .collect();
    let one = Picture {
        layers: vec![
            Layer::added(read(0), [1.0, 0.2, 0.1]),
            Layer {
                mask: Some(0),
                ..Layer::added(read(1), [0.1, 0.9, 0.3])
            },
        ],
        masks: vec![many],
        ..Picture::default()
    };
    let scene = GpuScene::new(&one, &places);
    assert_eq!(scene.batches(), 1);
    assert_eq!(scene.left_out, Vec::<String>::new());
    // More masks than a draw holds, each a gradient with a stroke taken
    // away, on a layer of its own.
    let count = MAX_MASKS + 9;
    let masks: Vec<Vec<MaskPart>> = (0..count)
        .map(|index| {
            let along = index as f32 / count as f32;
            let mut parts = vec![MaskPart::Radial(RadialGradient {
                rotation: along * 3.0,
                ..RadialGradient::new([60.0 + 400.0 * along, 100.0 + 200.0 * along], [90.0, 50.0])
            })];
            parts.extend(
                common::stroke([0.0, 390.0 * along], [520.0, 390.0 * along], 6.0)
                    .into_iter()
                    .map(|part| part.with(0.0, SegmentBlend::Toward)),
            );
            parts
        })
        .collect();
    let batched = Picture {
        layers: (0..count)
            .map(|index| Layer {
                mask: Some(index),
                ..Layer::added(read(index % 3), [0.2, 0.1 + 0.02 * index as f32, 0.15])
            })
            .collect(),
        masks,
        ..Picture::default()
    };
    let scene = GpuScene::new(&batched, &places);
    assert!(scene.batches() > 1, "{} batches", scene.batches());
    assert_eq!(scene.left_out, Vec::<String>::new());
    for (name, picture) in [("one mask", one), ("batched", batched)] {
        let Some((cpu, gpu)) = both(&picture, &images) else {
            eprintln!("no GPU: the GPU compositor was not checked");
            return;
        };
        let (mean, p99, largest) = gap(&cpu, &gpu);
        eprintln!("many gradients, {name}: mean {mean:e}, p99 {p99:e}, max {largest:e}");
        assert!(
            mean < 1e-3 && p99 < 5e-3,
            "{name}: mean {mean:e}, p99 {p99:e}, max {largest:e}"
        );
    }
}
