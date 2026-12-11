//! The compositor renders a picture the same in any tiling, and draws what
//! its layers, masks, heals and finishing steps describe.

mod common;

use common::{everything, plane, plane_without, whole};
use seiza_compose::picture::{
    Cover, InputRead, Layer, LayerKind, LuminanceTarget, MaskPart, Picture, Segment, Transfer,
};
use seiza_compose::render::{ImageSource, RenderOptions, render_image};
use seiza_stacking::{LinearImage, ReferenceRegion};

fn render(
    picture: &Picture,
    images: &[&LinearImage],
    region: ReferenceRegion,
    tile: usize,
) -> Vec<f32> {
    let source = ImageSource::new(images.to_vec()).unwrap();
    render_image(
        picture,
        &source,
        region,
        &RenderOptions {
            tile,
            ..RenderOptions::default()
        },
    )
    .unwrap()
    .data
}

#[test]
fn any_tiling_gives_the_same_pixels() {
    let (width, height) = (520, 390);
    let inputs = [
        plane(width, height, 1, true),
        plane(width, height, 2, false),
        plane(width, height, 3, false),
    ];
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let picture = everything();
    let one = render(&picture, &images, whole(&inputs[0]), 4096);
    for tile in [48, 128, 300] {
        let tiled = render(&picture, &images, whole(&inputs[0]), tile);
        let same = one
            .iter()
            .zip(&tiled)
            .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
        assert!(same, "tiles of {tile} differ from one tile");
    }
    // A region inside the inputs reflects at its own edge, in any tiling.
    let inner = ReferenceRegion {
        x: 31,
        y: 17,
        width: 400,
        height: 300,
    };
    let one = render(&picture, &images, inner, 4096);
    let tiled = render(&picture, &images, inner, 64);
    assert!(
        one.iter()
            .zip(&tiled)
            .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
    );
}

/// A Tone step that reads neighborhoods gives the same pixels in any
/// tiling: each tile reads far enough around it. Nothing else in this
/// picture reads beyond a pixel, so its margin is the Tone step's alone.
#[test]
fn a_tone_step_s_neighborhoods_do_not_depend_on_tiling() {
    use seiza_compose::picture::{FinishKind, FinishStep};
    use seiza_compose::tone::Tone;
    let (width, height) = (300, 220);
    let input = plane(width, height, 4, false);
    let picture = Picture {
        layers: vec![Layer::added(
            InputRead::new(
                0,
                Transfer::of([seiza_compose::picture::TransferStage::Scale(20.0)]),
            ),
            [1.0, 0.9, 0.8],
        )],
        finish: vec![FinishStep {
            kind: FinishKind::Tone(Tone {
                shadows: 0.6,
                clarity: 0.8,
                texture: 0.5,
                dehaze: 0.4,
                ..Tone::default()
            }),
            opacity: 1.0,
            mask: None,
            range: None,
        }],
        ..Picture::default()
    };
    let mut twice = picture.clone();
    // A second such step reads around a picture the first read around.
    twice.finish.push(FinishStep {
        kind: FinishKind::Tone(Tone {
            clarity: -0.5,
            highlights: 0.4,
            ..Tone::default()
        }),
        opacity: 1.0,
        mask: None,
        range: None,
    });
    // Windows wider than the usual ones are read as far around.
    let mut scaled = picture.clone();
    scaled.finish[0].kind = FinishKind::Tone(Tone {
        shadows: 0.6,
        clarity: 0.8,
        clarity_scale: 90.0,
        texture: 0.5,
        texture_scale: 9.0,
        ..Tone::default()
    });
    for picture in [&picture, &twice, &scaled] {
        let one = render(picture, &[&input], whole(&input), 4096);
        for tile in [32, 100] {
            let tiled = render(picture, &[&input], whole(&input), tile);
            assert!(
                one.iter()
                    .zip(&tiled)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "tiles of {tile} differ from one tile with {} steps",
                picture.finish.len()
            );
        }
    }
}

#[test]
fn an_uncovered_input_leaves_its_pixel_uncovered() {
    let (width, height) = (40, 30);
    let inputs = [
        plane(width, height, 1, true),
        plane(width, height, 2, false),
    ];
    let picture = Picture {
        layers: vec![
            Layer::added(InputRead::new(0, Transfer::identity()), [1.0, 0.0, 0.0]),
            Layer::added(InputRead::new(1, Transfer::identity()), [0.0, 1.0, 0.0]),
        ],
        ..Picture::default()
    };
    let out = render(&picture, &[&inputs[0], &inputs[1]], whole(&inputs[0]), 512);
    let gap = (3 * width + 5) * 3;
    assert!(out[gap..gap + 3].iter().all(|value| value.is_nan()));
    assert!(out[..gap].iter().all(|value| value.is_finite()));
}

/// Red, green and blue from three inputs, each with columns it has no
/// sample in: red 0 to 10 and 39, green 30 to 40, blue 38 to 40.
fn three_with_gaps(cover: Cover) -> (Picture, [LinearImage; 3]) {
    let (width, height) = (40, 30);
    let mut red = plane_without(width, height, 1, 0..10);
    for row in 0..height {
        red.data[row * width + 39] = f32::NAN;
    }
    let inputs = [
        red,
        plane_without(width, height, 2, 30..40),
        plane_without(width, height, 3, 38..40),
    ];
    let picture = Picture {
        layers: vec![
            Layer::added(InputRead::new(0, Transfer::identity()), [1.0, 0.0, 0.0]),
            Layer::added(InputRead::new(1, Transfer::identity()), [0.0, 1.0, 0.0]),
            Layer::added(InputRead::new(2, Transfer::identity()), [0.0, 0.0, 1.0]),
        ],
        cover,
        ..Picture::default()
    };
    (picture, inputs)
}

#[test]
fn a_picture_drawn_layer_by_layer_draws_each_layer_where_it_has_samples() {
    let (picture, inputs) = three_with_gaps(Cover::EachLayer {
        together: Vec::new(),
    });
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let out = render(&picture, &images, whole(&inputs[0]), 512);
    let pixel = |x: usize, y: usize| &out[(y * 40 + x) * 3..][..3];
    let sample = |input: usize, x: usize, y: usize| inputs[input].data[y * 40 + x];
    // Where red has no sample, green and blue are drawn alone.
    assert_eq!(pixel(5, 7), [0.0, sample(1, 5, 7), sample(2, 5, 7)]);
    // Where every input has one, the picture is whole.
    assert_eq!(
        pixel(20, 7),
        [sample(0, 20, 7), sample(1, 20, 7), sample(2, 20, 7)]
    );
    assert_eq!(pixel(33, 7), [sample(0, 33, 7), 0.0, sample(2, 33, 7)]);
    // Where none has, the pixel is black, and covered as every pixel is.
    assert_eq!(pixel(39, 7), [0.0, 0.0, 0.0]);
    assert!(out.iter().all(|value| value.is_finite()));
    // The default leaves out every pixel an input lacks.
    let (strict, _) = three_with_gaps(Cover::EveryInput);
    let out = render(&strict, &images, whole(&inputs[0]), 512);
    let pixel = |x: usize, y: usize| &out[(y * 40 + x) * 3..][..3];
    for x in [5, 33, 38, 39] {
        assert!(pixel(x, 7).iter().all(|value| value.is_nan()), "column {x}");
    }
    assert!(pixel(20, 7).iter().all(|value| value.is_finite()));
}

#[test]
fn inputs_drawn_together_are_left_out_where_one_has_no_sample() {
    // Red and green make one color; blue is light added to it.
    let (picture, inputs) = three_with_gaps(Cover::EachLayer {
        together: vec![vec![0, 1]],
    });
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let out = render(&picture, &images, whole(&inputs[0]), 512);
    let pixel = |x: usize, y: usize| &out[(y * 40 + x) * 3..][..3];
    let sample = |input: usize, x: usize, y: usize| inputs[input].data[y * 40 + x];
    // Green is not drawn where red has no sample, and red not where green
    // has none; blue is drawn wherever it has one.
    assert_eq!(pixel(5, 7), [0.0, 0.0, sample(2, 5, 7)]);
    assert_eq!(pixel(33, 7), [0.0, 0.0, sample(2, 33, 7)]);
    assert_eq!(
        pixel(20, 7),
        [sample(0, 20, 7), sample(1, 20, 7), sample(2, 20, 7)]
    );
    // Where only red has a sample the pixel is black.
    assert_eq!(pixel(38, 7), [0.0, 0.0, 0.0]);
    // An input in the list counts though no layer shows it.
    let mut unseen = picture.clone();
    unseen.layers.remove(0);
    let out = render(&unseen, &images, whole(&inputs[0]), 512);
    assert_eq!(out[(7 * 40 + 5) * 3..][..3], [0.0, 0.0, sample(2, 5, 7)]);
    // The picture is the same in any tiling.
    let one = render(&picture, &images, whole(&inputs[0]), 4096);
    for tile in [7, 16] {
        let tiled = render(&picture, &images, whole(&inputs[0]), tile);
        assert!(
            one.iter()
                .zip(&tiled)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "tiles of {tile} differ from one tile"
        );
    }
}

#[test]
fn a_luminance_layer_is_left_out_where_it_has_no_sample() {
    let (width, height) = (40, 30);
    let inputs = [
        plane(width, height, 1, false),
        plane_without(width, height, 2, 0..10),
    ];
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let color = Layer::added(InputRead::new(0, Transfer::identity()), [1.0, 0.6, 0.3]);
    let lit = |cover: Cover| Picture {
        layers: vec![
            color.clone(),
            Layer::new(LayerKind::Luminance {
                read: Some(InputRead::new(1, Transfer::identity())),
                target: LuminanceTarget::Replace,
            }),
        ],
        cover,
        ..Picture::default()
    };
    let plain = Picture {
        layers: vec![color.clone()],
        ..Picture::default()
    };
    let alone = render(&plain, &images[..1], whole(&inputs[0]), 512);
    let each = render(
        &lit(Cover::EachLayer {
            together: Vec::new(),
        }),
        &images,
        whole(&inputs[0]),
        512,
    );
    let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6);
    let pixel = |out: &[f32], x: usize| out[(7 * width + x) * 3..][..3].to_vec();
    // The color is as it was where the luminance has no sample, and lit
    // where it has one.
    assert!(close(&pixel(&each, 5), &pixel(&alone, 5)));
    assert!(!close(&pixel(&each, 20), &pixel(&alone, 20)));
    // Drawn together, neither is drawn where the luminance has none.
    let together = render(
        &lit(Cover::EachLayer {
            together: vec![vec![0, 1]],
        }),
        &images,
        whole(&inputs[0]),
        512,
    );
    assert_eq!(pixel(&together, 5), [0.0, 0.0, 0.0]);
    assert!(close(&pixel(&together, 20), &pixel(&each, 20)));
}

#[test]
fn a_painted_mask_limits_its_layer() {
    let (width, height) = (100, 100);
    let inputs = [
        plane(width, height, 1, false),
        plane(width, height, 2, false),
    ];
    let picture = Picture {
        layers: vec![
            Layer::new(LayerKind::Input {
                read: InputRead::new(0, Transfer::identity()),
                color: [1.0, 0.0, 0.0],
                curve: 0.0,
            }),
            Layer {
                mask: Some(0),
                ..Layer::new(LayerKind::Input {
                    read: InputRead::new(1, Transfer::identity()),
                    color: [0.0, 1.0, 0.0],
                    curve: 0.0,
                })
            },
        ],
        masks: vec![vec![
            Segment {
                from: [50.0, 50.0],
                to: [50.0, 50.0],
                radius: 10.0,
                hardness: 1.0,
                value: 1.0,
                ..Segment::default()
            }
            .into(),
        ]],
        ..Picture::default()
    };
    let out = render(&picture, &[&inputs[0], &inputs[1]], whole(&inputs[0]), 512);
    let at = |x: usize, y: usize| &out[(y * width + x) * 3..(y * width + x) * 3 + 3];
    assert_eq!(at(50, 50)[0], 0.0);
    assert!(at(50, 50)[1] > 0.0);
    assert!(at(10, 10)[0] > 0.0);
    assert_eq!(at(10, 10)[1], 0.0);
}

#[test]
fn a_stop_ends_the_render() {
    let image = plane(300, 200, 1, false);
    let picture = Picture {
        layers: vec![Layer::added(
            InputRead::new(0, Transfer::identity()),
            [1.0; 3],
        )],
        ..Picture::default()
    };
    let source = ImageSource::new(vec![&image]).unwrap();
    let stopped = render_image(
        &picture,
        &source,
        whole(&image),
        &RenderOptions {
            tile: 64,
            stop: Some(&|| true),
            progress: None,
        },
    );
    assert!(stopped.is_err());
}

#[test]
fn a_region_past_the_inputs_is_refused() {
    let image = plane(30, 20, 1, false);
    let picture = Picture::default();
    let source = ImageSource::new(vec![&image]).unwrap();
    let region = ReferenceRegion {
        x: 10,
        y: 0,
        width: 30,
        height: 20,
    };
    assert!(render_image(&picture, &source, region, &RenderOptions::default()).is_err());
}

/// A mask painted on its own is the mask a layer is limited by: where a
/// masked layer shows, the painted mask is 1, and it is 0 where it does not.
#[test]
fn a_painted_mask_on_its_own_is_the_layer_s_mask() {
    use seiza_compose::render::paint_mask;
    let stroke = [MaskPart::Stroke(Segment {
        from: [30.0, 40.0],
        to: [70.0, 40.0],
        radius: 8.0,
        hardness: 1.0,
        value: 1.0,
        ..Segment::default()
    })];
    let region = ReferenceRegion {
        x: 20,
        y: 30,
        width: 60,
        height: 20,
    };
    let mask = paint_mask(&stroke, region);
    assert_eq!(mask.len(), 60 * 20);
    // On the stroke's line, inside it: covered. Its region's corner, more
    // than a radius away: not.
    assert!(mask[10 * 60 + 30] > 0.99, "{}", mask[10 * 60 + 30]);
    assert_eq!(mask[0], 0.0);
    // The same pixels as the compositor's: a picture of the mask alone.
    let input = plane(100, 100, 1, false);
    let picture = Picture {
        layers: vec![Layer {
            mask: Some(0),
            ..Layer::new(LayerKind::Solid { color: [1.0; 3] })
        }],
        masks: vec![stroke.to_vec()],
        ..Picture::default()
    };
    let rendered = render(&picture, &[&input], region, 4096);
    for (at, cover) in mask.iter().enumerate() {
        assert!((rendered[at * 3] - cover).abs() < 1e-6, "pixel {at}");
    }
}

/// Three planes and a read of each through a midtones curve.
fn stacked_inputs() -> ([LinearImage; 3], impl Fn(usize) -> InputRead) {
    use seiza_compose::picture::TransferStage;
    use seiza_stretch::ResolvedCurve;
    let (width, height) = (240, 180);
    let curve = ResolvedCurve::Mtf {
        shadows: 0.0,
        midtone: 0.3,
        highlights: 1.0,
    };
    (
        [
            plane(width, height, 1, false),
            plane(width, height, 2, false),
            plane(width, height, 3, false),
        ],
        move |input: usize| InputRead::new(input, Transfer::of([TransferStage::Curve(curve)])),
    )
}

fn close(a: &[f32], b: &[f32], tolerance: f32) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tolerance)
}

fn step(kind: seiza_compose::picture::FinishKind) -> Layer {
    Layer::new(LayerKind::Step(kind))
}

/// Steps at the top of the stack do what the same steps in the Finish stage
/// do, sample for sample: the stack is the one place to adjust.
#[test]
fn steps_on_top_of_the_stack_are_finish_steps() {
    use seiza_compose::picture::{FinishKind, FinishStep};
    use seiza_compose::tone::Tone;
    let (inputs, read) = stacked_inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let kinds = [
        FinishKind::Curves(0.4),
        FinishKind::Tone(Tone {
            shadows: 0.5,
            clarity: 0.6,
            texture: 0.3,
            dehaze: 0.2,
            ..Tone::default()
        }),
        FinishKind::Saturation(1.3),
    ];
    let layers = vec![
        Layer::added(read(0), [1.0, 0.2, 0.1]),
        Layer::added(read(1), [0.1, 0.9, 0.3]),
    ];
    let finished = Picture {
        layers: layers.clone(),
        finish: kinds
            .iter()
            .map(|kind| FinishStep {
                kind: kind.clone(),
                opacity: 1.0,
                mask: None,
                range: None,
            })
            .collect(),
        ..Picture::default()
    };
    let stacked = Picture {
        layers: layers
            .into_iter()
            .chain(kinds.iter().cloned().map(step))
            .collect(),
        ..Picture::default()
    };
    let region = whole(&inputs[0]);
    let a = render(&finished, &images, region, 4096);
    let b = render(&stacked, &images, region, 4096);
    assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()));
}

/// A step in the stack changes the layers beneath it, and the layers above
/// it are blended onto its result; inside a group it changes the group's
/// members beneath it only.
#[test]
fn a_step_changes_only_what_is_beneath_it() {
    use seiza_compose::picture::FinishKind;
    let (inputs, read) = stacked_inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let region = whole(&inputs[0]);
    let gray = || step(FinishKind::Saturation(0.0));
    let red = || Layer::added(read(0), [1.0, 0.2, 0.1]);
    let green = || Layer::added(read(1), [0.1, 0.9, 0.3]);
    let picture = |layers: Vec<Layer>| Picture {
        layers,
        ..Picture::default()
    };
    let both = render(
        &picture(vec![red(), gray(), green()]),
        &images,
        region,
        4096,
    );
    let beneath = render(&picture(vec![red(), gray()]), &images, region, 4096);
    let above = render(&picture(vec![green()]), &images, region, 4096);
    let sum: Vec<f32> = beneath.iter().zip(&above).map(|(a, b)| a + b).collect();
    assert!(close(&both, &sum, 1e-6));
    // The red layer is gray beneath the step, and the green one keeps its
    // color above it.
    assert!((beneath[0] - beneath[1]).abs() < 1e-6 && (beneath[1] - beneath[2]).abs() < 1e-6);

    // In a group, the layers beneath the group keep their color.
    let grouped = render(
        &picture(vec![
            green(),
            Layer::new(LayerKind::GroupBegin),
            red(),
            gray(),
            Layer {
                blend: seiza_compose::picture::Blend::Add,
                ..Layer::new(LayerKind::GroupEnd)
            },
        ]),
        &images,
        region,
        4096,
    );
    let sum: Vec<f32> = above.iter().zip(&beneath).map(|(a, b)| a + b).collect();
    assert!(close(&grouped, &sum, 1e-6));
}

/// A color mixer and a color grading are steps like any other: on the
/// picture or in the stack they give each pixel what `apply` gives it, and
/// a painted mask and an opacity limit them.
#[test]
fn color_steps_apply_to_each_pixel_within_their_mask_and_opacity() {
    use seiza_compose::grade::{ColorGrading, ColorMixer, Grade, HueAdjust};
    use seiza_compose::picture::{FinishKind, FinishStep};
    let (inputs, read) = stacked_inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let region = whole(&inputs[0]);
    let mixer = ColorMixer {
        red: HueAdjust {
            hue: 0.7,
            saturation: 0.5,
            luminance: -0.4,
        },
        green: HueAdjust {
            hue: -1.0,
            saturation: -0.6,
            luminance: 0.8,
        },
        ..ColorMixer::default()
    };
    let grading = ColorGrading {
        shadows: Grade {
            hue: 220.0,
            saturation: 0.8,
            luminance: -0.5,
        },
        highlights: Grade {
            hue: 45.0,
            saturation: 0.6,
            luminance: 0.5,
        },
        ..ColorGrading::default()
    };
    let layers = vec![
        Layer::added(read(0), [1.0, 0.2, 0.1]),
        Layer::added(read(1), [0.1, 0.9, 0.3]),
    ];
    let plain = Picture {
        layers: layers.clone(),
        masks: vec![common::stroke([60.0, 60.0], [150.0, 110.0], 30.0)],
        ..Picture::default()
    };
    let before = render(&plain, &images, region, 4096);
    let space = plain.space;
    type Apply<'a> = &'a dyn Fn([f32; 3]) -> [f32; 3];
    let kinds: [(FinishKind, Apply); 2] = [
        (FinishKind::ColorMixer(mixer), &|color| {
            mixer.apply(color, space)
        }),
        (FinishKind::ColorGrading(grading), &|color| {
            grading.apply(color, space)
        }),
    ];
    for (kind, apply) in kinds {
        let wanted: Vec<f32> = before
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|pixel| apply(*pixel))
            .collect();
        assert!(
            !close(&wanted, &before, 0.05),
            "the step changes the picture"
        );
        let finished = |opacity, mask| Picture {
            finish: vec![FinishStep {
                kind: kind.clone(),
                opacity,
                mask,
                range: None,
            }],
            ..plain.clone()
        };
        let whole_step = render(&finished(1.0, None), &images, region, 64);
        assert!(close(&whole_step, &wanted, 1e-6));
        let mut stacked = plain.clone();
        stacked.layers.push(step(kind.clone()));
        let in_stack = render(&stacked, &images, region, 4096);
        assert!(
            in_stack
                .iter()
                .zip(&whole_step)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        // Under a mask at half opacity: untouched outside the stroke, and
        // halfway to the step's result where the stroke covers in full.
        let limited = render(&finished(0.5, Some(0)), &images, region, 4096);
        let at = |x: usize, y: usize| (y * region.width + x) * 3;
        let (outside, inside) = (at(200, 20), at(100, 82));
        assert_eq!(limited[outside..outside + 3], before[outside..outside + 3]);
        for channel in inside..inside + 3 {
            let halfway = (before[channel] + wanted[channel]) / 2.0;
            assert!((limited[channel] - halfway).abs() < 1e-6);
        }
        assert!((wanted[inside] - before[inside]).abs() > 0.01);
    }
}

/// Steps in the stack that read neighboring pixels, a local Tone step and
/// a heal, give the same pixels in any tiling: a tile reads far enough
/// around it for each.
#[test]
fn steps_in_the_stack_do_not_depend_on_tiling() {
    use seiza_compose::picture::FinishKind;
    use seiza_compose::tone::Tone;
    let (inputs, read) = stacked_inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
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
            step(FinishKind::Tone(Tone {
                clarity: -0.4,
                highlights: 0.3,
                ..Tone::default()
            })),
        ],
        masks: vec![common::stroke([60.0, 50.0], [150.0, 120.0], 18.0)],
        ..Picture::default()
    };
    let one = render(&picture, &images, whole(&inputs[0]), 4096);
    for tile in [32, 90] {
        let tiled = render(&picture, &images, whole(&inputs[0]), tile);
        assert!(
            one.iter()
                .zip(&tiled)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "tiles of {tile} differ from one tile"
        );
    }
}

/// A multiscale step gives the same pixels in any tiling, as a Finish step
/// and in the stack, with a second one reading around a picture the first
/// read around: each tile reads a margin of each step's wide window.
#[test]
fn a_multiscale_step_does_not_depend_on_tiling() {
    use seiza_compose::multiscale::Multiscale;
    use seiza_compose::picture::{FinishKind, FinishStep};
    let (inputs, read) = stacked_inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let lift = FinishKind::Multiscale(Multiscale {
        amount: 0.8,
        starts_at: 0.2,
        scale: 24.0,
        into_headroom: 0.7,
        ..Multiscale::hdr()
    });
    let to_sdr = FinishKind::Multiscale(Multiscale {
        starts_at: 0.5,
        scale: 12.0,
        detail: 0.6,
        ..Multiscale::to_sdr()
    });
    let picture = Picture {
        layers: vec![
            Layer::added(read(0), [1.4, 0.5, 0.3]),
            Layer {
                mask: Some(0),
                opacity: 0.8,
                ..step(lift.clone())
            },
            Layer::added(read(1), [0.3, 1.2, 0.4]),
        ],
        finish: vec![
            FinishStep {
                kind: lift,
                opacity: 1.0,
                mask: None,
                range: None,
            },
            FinishStep {
                kind: to_sdr,
                opacity: 1.0,
                mask: None,
                range: None,
            },
        ],
        masks: vec![common::stroke([60.0, 50.0], [150.0, 120.0], 30.0)],
        headroom: 2.0,
        ..Picture::default()
    };
    let one = render(&picture, &images, whole(&inputs[0]), 4096);
    // The last step is HDR to SDR over the whole picture.
    assert!(one.iter().all(|value| (0.0..=1.0).contains(value)));
    assert!(one.iter().any(|value| *value > 0.6));
    // Without it the picture reaches above white.
    let mut lifted = picture.clone();
    lifted.finish.pop();
    let above = render(&lifted, &images, whole(&inputs[0]), 4096);
    assert!(above.iter().any(|value| *value > 1.05));
    for tile in [32, 90] {
        let tiled = render(&picture, &images, whole(&inputs[0]), tile);
        assert!(
            one.iter()
                .zip(&tiled)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "tiles of {tile} differ from one tile"
        );
    }
}

/// A multiscale step on top of the stack is the same step in the Finish
/// stage, and its opacity and mask limit it.
#[test]
fn a_multiscale_step_in_the_stack_is_the_finish_step() {
    use seiza_compose::multiscale::Multiscale;
    use seiza_compose::picture::{FinishKind, FinishStep};
    let (inputs, read) = stacked_inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let kind = FinishKind::Multiscale(Multiscale {
        amount: 1.0,
        starts_at: 0.1,
        scale: 16.0,
        ..Multiscale::hdr()
    });
    let layers = vec![Layer::added(read(0), [1.0, 0.8, 0.6])];
    let plain = Picture {
        layers: layers.clone(),
        ..Picture::default()
    };
    let finished = Picture {
        finish: vec![FinishStep {
            kind: kind.clone(),
            opacity: 1.0,
            mask: None,
            range: None,
        }],
        ..plain.clone()
    };
    let stacked = |opacity: f32, mask: Option<usize>| Picture {
        layers: layers
            .iter()
            .cloned()
            .chain([Layer {
                opacity,
                mask,
                ..step(kind.clone())
            }])
            .collect(),
        masks: vec![common::stroke([60.0, 50.0], [150.0, 120.0], 30.0)],
        ..Picture::default()
    };
    let region = whole(&inputs[0]);
    let before = render(&plain, &images, region, 4096);
    let whole_step = render(&finished, &images, region, 4096);
    let on_top = render(&stacked(1.0, None), &images, region, 4096);
    assert!(
        whole_step
            .iter()
            .zip(&on_top)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert!(!close(&before, &whole_step, 0.02));
    // At half opacity, halfway; under a mask, only where it is painted.
    let half = render(&stacked(0.5, None), &images, region, 4096);
    let halfway: Vec<f32> = before
        .iter()
        .zip(&whole_step)
        .map(|(a, b)| (a + b) / 2.0)
        .collect();
    assert!(close(&half, &halfway, 1e-5));
    let masked = render(&stacked(1.0, Some(0)), &images, region, 4096);
    let width = inputs[0].width;
    let at = |x: usize, y: usize| (y * width + x) * 3;
    assert_eq!(masked[at(5, 5)], before[at(5, 5)]);
    assert_eq!(masked[at(105, 85)], whole_step[at(105, 85)]);
}

/// A heal inside a group copies the group's members from beside it, before
/// the group is blended over what is beneath: a small region of a large
/// picture, so the copy comes from the margin around it.
#[test]
fn a_heal_inside_a_group_copies_its_members() {
    use seiza_compose::picture::{Blend, FinishKind};
    let inputs = [plane(200, 120, 1, true), plane(200, 120, 2, false)];
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let read = |input: usize| InputRead::new(input, Transfer::identity());
    let picture = |healed: bool| Picture {
        layers: [
            vec![
                Layer::added(read(0), [0.3, 0.3, 0.3]),
                Layer::new(LayerKind::GroupBegin),
                Layer::added(read(1), [1.0, 1.0, 1.0]),
            ],
            healed
                .then(|| Layer {
                    mask: Some(0),
                    ..Layer::new(LayerKind::Step(FinishKind::Heal {
                        offset: [20, 0],
                        shift: [0.0; 3],
                        matched: None,
                    }))
                })
                .into_iter()
                .collect(),
            vec![Layer {
                blend: Blend::Screen,
                ..Layer::new(LayerKind::GroupEnd)
            }],
        ]
        .concat(),
        masks: vec![common::stroke([100.0, 60.0], [100.0, 60.0], 9.0)],
        ..Picture::default()
    };
    let region = ReferenceRegion {
        x: 96,
        y: 56,
        width: 8,
        height: 8,
    };
    let plain = render(&picture(false), &images, region, 256);
    let healed = render(&picture(true), &images, region, 256);
    let gap = plain
        .iter()
        .zip(&healed)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(gap > 1e-3, "the heal changed nothing");
}

/// Groups nest: added groups in added groups make the same sum as the
/// layers added flat, and so does a group nested past the deepest kept,
/// whose members blend into the group around it.
#[test]
fn nested_groups_blend_as_their_members() {
    use seiza_compose::picture::{Blend, MAX_GROUP_DEPTH};
    let inputs = [plane(60, 40, 1, true), plane(60, 40, 2, false)];
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let read = |input: usize| InputRead::new(input, Transfer::identity());
    let added = |input: usize, color: [f32; 3]| Layer::added(read(input), color);
    let end = || Layer {
        blend: Blend::Add,
        ..Layer::new(LayerKind::GroupEnd)
    };
    let flat = Picture {
        layers: vec![added(0, [0.4, 0.2, 0.1]), added(1, [0.1, 0.3, 0.5])],
        ..Picture::default()
    };
    for depth in [1, 2, MAX_GROUP_DEPTH + 2] {
        let mut layers = vec![added(0, [0.4, 0.2, 0.1])];
        layers.extend((0..depth).map(|_| Layer::new(LayerKind::GroupBegin)));
        layers.push(added(1, [0.1, 0.3, 0.5]));
        layers.extend((0..depth).map(|_| end()));
        let nested = Picture {
            layers,
            ..Picture::default()
        };
        let a = render(&flat, &images, whole(&inputs[0]), 256);
        let b = render(&nested, &images, whole(&inputs[0]), 256);
        let gap = a
            .iter()
            .zip(&b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(gap < 1e-6, "{depth} groups deep: {gap}");
    }
}

/// The balance stage gives a channel the curve Seiza's narrowband balance
/// resolves for it: applied to OIII, it matches the balanced image.
#[test]
fn the_balance_stage_matches_the_narrowband_balance() {
    use seiza_compose::picture::TransferStage;
    use seiza_compose::{NarrowbandBalanceOptions, balance_narrowband};
    let (width, height) = (160, 120);
    // H-alpha bright, OIII faint, SII between, each with structure.
    let data: Vec<f32> = (0..width * height)
        .flat_map(|at| {
            let (x, y) = ((at % width) as f32, (at / width) as f32);
            let wave = ((x * 0.07).sin() * (y * 0.05).cos()).max(0.0);
            let grain = ((at * 7919) % 101) as f32 / 101.0 * 0.01;
            [
                0.15 + 0.6 * wave + grain,
                0.10 + 0.15 * wave + grain,
                0.12 + 0.3 * wave + grain,
            ]
        })
        .collect();
    let original = LinearImage::new(width, height, 3, data).unwrap();
    let mut balanced = original.clone();
    let report = balance_narrowband(&mut balanced, &NarrowbandBalanceOptions::default()).unwrap();
    let oiii = &report.channels[1];
    let (Some(background), Some(midtone)) = (oiii.background, oiii.midtone) else {
        panic!("OIII was not balanced: {report:?}");
    };
    let transfer = Transfer::of([TransferStage::Balance {
        background: background as f32,
        midtone: midtone as f32,
    }]);
    for (pixel, after) in original
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .zip(balanced.data.as_chunks::<3>().0)
    {
        assert!((transfer.map(pixel[1]) - after[1]).abs() < 1e-5);
    }
}

/// Whether two renders are the same to the bit, with an uncovered pixel
/// uncovered in both.
fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
}

/// A picture with a white balance, unsharp masks and masks of gradients,
/// in the stack and as Finish steps.
fn balanced_and_sharpened() -> ([LinearImage; 3], Picture) {
    use seiza_compose::picture::{
        FinishKind, FinishStep, LinearGradient, MaskPart, RadialGradient, RangeMask,
    };
    use seiza_compose::sharpen::UnsharpMask;
    use seiza_compose::white_balance::WhiteBalance;
    let (inputs, read) = stacked_inputs();
    let sharpen = |amount: f32, radius: f32, masking: f32| {
        FinishKind::Unsharp(UnsharpMask {
            amount,
            radius,
            threshold: 0.002,
            masking,
        })
    };
    let mut gradients: Vec<MaskPart> =
        vec![LinearGradient::new([40.0, 30.0], [180.0, 120.0]).into()];
    gradients.push(
        RadialGradient {
            rotation: 0.5,
            ..RadialGradient::new([120.0, 90.0], [80.0, 40.0])
        }
        .intersected(),
    );
    gradients.extend(common::stroke([20.0, 140.0], [220.0, 20.0], 12.0));
    let picture = Picture {
        layers: vec![
            Layer::added(read(0), [1.0, 0.25, 0.1]),
            Layer::added(read(1), [0.1, 0.8, 0.3]),
            Layer {
                mask: Some(0),
                ..step(sharpen(2.5, 1.2, 0.0))
            },
            Layer::added(read(2), [0.2, 0.15, 0.9]),
            Layer {
                opacity: 0.8,
                ..step(FinishKind::WhiteBalance(WhiteBalance {
                    temperature: 0.4,
                    tint: -0.2,
                }))
            },
        ],
        masks: vec![gradients],
        finish: vec![
            FinishStep {
                kind: sharpen(3.0, 3.3, 0.2),
                opacity: 1.0,
                mask: None,
                range: Some(RangeMask {
                    low: 0.1,
                    high: 2.0,
                    feather: 0.05,
                }),
            },
            FinishStep {
                kind: FinishKind::WhiteBalance(WhiteBalance {
                    temperature: -0.3,
                    tint: 0.5,
                }),
                opacity: 1.0,
                mask: Some(0),
                range: None,
            },
        ],
        ..Picture::default()
    };
    (inputs, picture)
}

/// A white balance, unsharp masks and gradients give the same pixels to
/// the bit in any tiling and on any number of threads: a tile reads each
/// unsharp mask's reach around it, and every window is summed in one
/// order.
#[test]
fn white_balance_unsharp_masks_and_gradients_do_not_depend_on_tiling_or_threads() {
    let (inputs, picture) = balanced_and_sharpened();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let region = whole(&inputs[0]);
    let one = render(&picture, &images, region, 4096);
    for tile in [32, 90, 128] {
        let tiled = render(&picture, &images, region, tile);
        assert!(
            same_bits(&one, &tiled),
            "tiles of {tile} differ from one tile"
        );
    }
    for threads in [1, 2, 7] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let threaded = pool.install(|| render(&picture, &images, region, 64));
        assert!(same_bits(&one, &threaded), "{threads} threads differ");
    }
    // A region inside the inputs reflects at its own edge, in any tiling.
    let inner = ReferenceRegion {
        x: 23,
        y: 11,
        width: 150,
        height: 100,
    };
    assert!(same_bits(
        &render(&picture, &images, inner, 4096),
        &render(&picture, &images, inner, 48)
    ));
    // The steps do change the picture.
    let mut plain = picture.clone();
    plain.finish.clear();
    plain
        .layers
        .retain(|layer| !matches!(layer.kind, LayerKind::Step(_)));
    assert!(!close(&one, &render(&plain, &images, region, 4096), 1e-3));
}

/// A white balance or an unsharp mask on top of the stack is the Finish
/// step, and at their defaults they leave the picture as it is, to the
/// bit.
#[test]
fn white_balance_and_unsharp_mask_in_the_stack_are_the_finish_steps() {
    use seiza_compose::picture::{FinishKind, FinishStep};
    use seiza_compose::sharpen::UnsharpMask;
    use seiza_compose::white_balance::WhiteBalance;
    let (inputs, read) = stacked_inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let region = whole(&inputs[0]);
    let layers = vec![
        Layer::added(read(0), [1.0, 0.25, 0.1]),
        Layer::added(read(1), [0.1, 0.8, 0.3]),
    ];
    let plain = Picture {
        layers: layers.clone(),
        ..Picture::default()
    };
    let without = render(&plain, &images, region, 128);
    for (kind, changes) in [
        (
            FinishKind::WhiteBalance(WhiteBalance {
                temperature: 0.5,
                tint: 0.2,
            }),
            true,
        ),
        (
            FinishKind::Unsharp(UnsharpMask {
                amount: 2.0,
                radius: 1.5,
                ..UnsharpMask::default()
            }),
            true,
        ),
        (FinishKind::WhiteBalance(WhiteBalance::default()), false),
        (FinishKind::Unsharp(UnsharpMask::default()), false),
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
        stacked.layers.push(step(kind.clone()));
        let as_finish = render(&finished, &images, region, 128);
        let in_stack = render(&stacked, &images, region, 128);
        assert!(same_bits(&as_finish, &in_stack), "{kind:?}");
        assert_eq!(same_bits(&as_finish, &without), !changes, "{kind:?}");
    }
}

/// A glow in the stack and as a Finish step gives the same pixels to the
/// bit in any tiling and on any number of threads: a tile reads the
/// Gaussian's reach around it. On top of the stack it is the Finish step,
/// and at an Amount of 0 it leaves the picture as it is.
#[test]
fn a_glow_does_not_depend_on_tiling_or_threads() {
    use seiza_compose::glow::Glow;
    use seiza_compose::picture::{FinishKind, FinishStep};
    let (inputs, read) = stacked_inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let region = whole(&inputs[0]);
    let glow = |amount: f32, radius: f32, black_point: f32| {
        FinishKind::Glow(Glow {
            amount,
            radius,
            black_point,
        })
    };
    let finish = |kind: FinishKind| FinishStep {
        kind,
        opacity: 1.0,
        mask: None,
        range: None,
    };
    let plain = Picture {
        layers: vec![
            Layer::added(read(0), [1.0, 0.25, 0.1]),
            Layer::added(read(1), [0.1, 0.8, 0.3]),
        ],
        ..Picture::default()
    };
    let mut picture = plain.clone();
    picture.layers.push(Layer {
        opacity: 0.7,
        ..step(glow(0.8, 3.5, 0.1))
    });
    picture.layers.push(Layer::added(read(2), [0.2, 0.15, 0.9]));
    picture.finish = vec![finish(glow(0.6, 9.0, 0.2))];
    let one = render(&picture, &images, region, 4096);
    for tile in [32, 90, 128] {
        let tiled = render(&picture, &images, region, tile);
        assert!(
            same_bits(&one, &tiled),
            "tiles of {tile} differ from one tile"
        );
    }
    for threads in [1, 2, 7] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let threaded = pool.install(|| render(&picture, &images, region, 64));
        assert!(same_bits(&one, &threaded), "{threads} threads differ");
    }
    let without = render(&plain, &images, region, 128);
    for (kind, changes) in [(glow(0.7, 4.0, 0.05), true), (glow(0.0, 4.0, 0.05), false)] {
        let finished = Picture {
            finish: vec![finish(kind.clone())],
            ..plain.clone()
        };
        let mut stacked = plain.clone();
        stacked.layers.push(step(kind.clone()));
        let as_finish = render(&finished, &images, region, 128);
        assert!(
            same_bits(&as_finish, &render(&stacked, &images, region, 128)),
            "{kind:?}"
        );
        assert_eq!(same_bits(&as_finish, &without), !changes, "{kind:?}");
        if changes {
            // A glow adds light and takes none away.
            assert!(
                as_finish
                    .iter()
                    .zip(&without)
                    .all(|(lit, plain)| lit >= plain || lit.is_nan())
            );
            assert!(!close(&as_finish, &without, 1e-3));
        }
    }
}

/// A color noise reduction and a local histogram equalization give the same
/// pixels to the bit in any tiling, in the stack and as Finish steps, and
/// change nothing at an Amount of 0.
#[test]
fn the_window_steps_do_not_depend_on_tiling() {
    use seiza_compose::color_noise::ColorNoise;
    use seiza_compose::equalize::LocalEqualization;
    use seiza_compose::picture::{FinishKind, FinishStep};
    let (inputs, read) = stacked_inputs();
    let images: Vec<&LinearImage> = inputs.iter().collect();
    let region = whole(&inputs[0]);
    let noise = |amount: f32| {
        FinishKind::ColorNoise(ColorNoise {
            amount,
            radius: 3.0,
            protect_above: 1.0,
        })
    };
    let equalized = |amount: f32| {
        FinishKind::LocalEqualization(LocalEqualization {
            amount,
            limit: 3.0,
            radius: 12.0,
        })
    };
    let plain = Picture {
        layers: vec![
            Layer::added(read(0), [0.6, 0.25, 0.1]),
            Layer::added(read(1), [0.1, 0.5, 0.3]),
        ],
        ..Picture::default()
    };
    let without = render(&plain, &images, region, 128);
    for (kind, changes) in [
        (noise(0.9), true),
        (equalized(0.8), true),
        (noise(0.0), false),
        (equalized(0.0), false),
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
        stacked.layers.push(step(kind.clone()));
        let one = render(&finished, &images, region, 4096);
        for tile in [32, 90, 128] {
            let tiled = render(&finished, &images, region, tile);
            assert!(same_bits(&one, &tiled), "{kind:?}, tiles of {tile}");
        }
        let in_stack = render(&stacked, &images, region, 128);
        assert!(same_bits(&one, &in_stack), "{kind:?}");
        assert_eq!(same_bits(&one, &without), !changes, "{kind:?}");
    }
}

/// A white balance in a picture renders with the gains of the picture's
/// working space, and a neutral patch a host samples from the render is
/// neutral after the step `WhiteBalance::neutralizing` answers with.
#[test]
fn the_neutralizing_white_balance_makes_a_rendered_patch_neutral() {
    use seiza_compose::picture::{FinishKind, FinishStep};
    use seiza_compose::space::WorkingSpace;
    use seiza_compose::white_balance::WhiteBalance;
    let input = LinearImage::new(40, 30, 1, vec![0.5; 40 * 30]).unwrap();
    for space in [WorkingSpace::Srgb, WorkingSpace::Rec2020] {
        // A gray sky with a cast.
        let cast = Picture {
            layers: vec![Layer::added(
                InputRead::new(0, Transfer::identity()),
                [0.62, 0.8, 0.7],
            )],
            space,
            ..Picture::default()
        };
        let rendered = render(&cast, &[&input], whole(&input), 64);
        let sampled = [rendered[0], rendered[1], rendered[2]];
        let balance = WhiteBalance::neutralizing(sampled).unwrap();
        let balanced = Picture {
            finish: vec![FinishStep {
                kind: FinishKind::WhiteBalance(balance),
                opacity: 1.0,
                mask: None,
                range: None,
            }],
            ..cast
        };
        let out = render(&balanced, &[&input], whole(&input), 64);
        for pixel in out.chunks(3) {
            assert!(
                (pixel[0] - pixel[1]).abs() < 1e-5 && (pixel[2] - pixel[1]).abs() < 1e-5,
                "{space:?}: {pixel:?}"
            );
        }
        // The gray's luminance is where it was, by the step's convention:
        // within a few percent of the light.
        let before = space.luma(sampled);
        let after = space.luma([out[0], out[1], out[2]]);
        assert!((after / before - 1.0).abs() < 0.03, "{before} to {after}");
    }
}

/// A gradient is placed in the picture's pixels: a render of a region
/// inside the picture holds the same mask values as the same pixels of a
/// render of the whole, and `paint_mask` gives the values the compositor
/// draws with.
#[test]
fn gradients_stay_where_they_are_when_the_picture_is_cropped() {
    use seiza_compose::picture::{GradientEasing, LinearGradient, RadialGradient};
    use seiza_compose::render::paint_mask;
    let input = plane(160, 120, 1, false);
    let parts: Vec<MaskPart> = vec![
        LinearGradient {
            easing: GradientEasing::Smooth,
            ..LinearGradient::new([30.0, 20.0], [130.0, 90.0])
        }
        .into(),
        RadialGradient {
            rotation: 1.1,
            feather: 0.6,
            ..RadialGradient::new([90.0, 50.0], [50.0, 25.0])
        }
        .subtracted(),
    ];
    let picture = Picture {
        layers: vec![Layer {
            mask: Some(0),
            ..Layer::new(LayerKind::Solid { color: [1.0; 3] })
        }],
        masks: vec![parts.clone()],
        ..Picture::default()
    };
    let all = render(&picture, &[&input], whole(&input), 4096);
    let inner = ReferenceRegion {
        x: 37,
        y: 22,
        width: 110,
        height: 90,
    };
    let cropped = render(&picture, &[&input], inner, 32);
    let mask = paint_mask(&parts, inner);
    let mut covered = [0usize; 3];
    for y in 0..inner.height {
        for x in 0..inner.width {
            let whole_at = ((y + inner.y) * 160 + x + inner.x) * 3;
            let at = y * inner.width + x;
            assert_eq!(cropped[at * 3], all[whole_at], "{x},{y}");
            assert_eq!(cropped[at * 3], mask[at], "{x},{y}");
            // The mask is the gradients' own coverage at the pixel's
            // center: the linear one, less the radial one.
            let center = [(x + inner.x) as f32 + 0.5, (y + inner.y) as f32 + 0.5];
            let expected = parts[0].coverage(center) * (1.0 - parts[1].coverage(center));
            assert!((mask[at] - expected).abs() < 1e-6, "{x},{y}");
            covered[if mask[at] <= 0.0 {
                0
            } else if mask[at] >= 1.0 {
                2
            } else {
                1
            }] += 1;
        }
    }
    // Uncovered, partly covered and fully covered pixels are all there.
    assert!(covered.iter().all(|count| *count > 50), "{covered:?}");
}
