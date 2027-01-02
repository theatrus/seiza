//! Stacking runs in the Rayon pool its caller installs.
//!
//! Every entry point here runs inside a one-thread and a two-thread pool,
//! and must give the same bits in both. The global pool must never start:
//! Rayon work that left the caller's pool, from a thread of the crate's own
//! or spawned outside the pool, would start it. That can be checked once
//! per process, and each file under `tests/` runs as a process of its own,
//! so this is one test.

use rayon::ThreadPoolBuilder;
use seiza_fits::HeaderValue;
use seiza_stacking::{
    BatchStackOptions, CalibrationMasters, CfaIntegration, Continue, DarkLevelScreening,
    DrizzleEvaluationPlan, DrizzleGeometry, DrizzleGeometryOptions, DrizzleOptions, DrizzleSource,
    DrizzleSourceFrame, FitsFrame, FrameWeighting, ImpulseFilterOptions, Interpolation,
    LinearImage, LiveStacker, MasterBuildOptions, MasterFrameKind, NormalizationMap,
    NormalizationMode, PipelineOptions, ReferenceRegion, RegisteredFrameMapping, RegistrationModel,
    RejectionMode, SimilarityTransform, StackOptions, StackSnapshot, analyze_drizzle_geometry,
    build_master_from_fits_with_scratch, evaluate_drizzle_candidates, frame_noise,
    integrate_and_drizzle_registered_frames_banded, integrate_registered_frames, measure_depth,
    reference_score, resample_to_reference, suppress_impulses,
};
use std::path::{Path, PathBuf};

const WIDTH: usize = 192;
const HEIGHT: usize = 160;
const FRAMES: usize = 6;

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn bits64(value: f64) -> [u32; 2] {
    let bits = value.to_bits();
    [bits as u32, (bits >> 32) as u32]
}

fn snapshot_bits(snapshot: &StackSnapshot) -> Vec<u32> {
    let mut out = bits(&snapshot.image.data);
    out.extend(bits(&snapshot.variance.data));
    out.extend(&snapshot.coverage);
    out.extend(&snapshot.rejected_samples);
    out.push(snapshot.accepted_frames);
    out
}

/// What a geometry analysis reports of each region: the frames that reach
/// it, each channel's phases, and each candidate's predicted coverage.
fn geometry_bits(geometry: &DrizzleGeometry) -> Vec<u32> {
    let mut out = Vec::new();
    for region in &geometry.regions {
        out.push(region.reaching_frames as u32);
        for phases in &region.phases {
            out.extend(phases.histogram.iter().flat_map(|&bin| bits64(bin)));
            out.extend(bits64(phases.total_weight));
            out.extend(&phases.distinct_phases);
        }
        for coverage in &region.coverage {
            out.push(coverage.evaluated_tiles as u32);
            for channel in &coverage.channels {
                out.extend(bits64(channel.pixels as f64));
                for value in [
                    channel.zero_weight_fraction,
                    channel.zero_weight_fraction_error,
                    channel.interior_hole_fraction,
                    channel.interior_hole_fraction_error,
                    channel.boundary_hole_fraction,
                    channel.boundary_hole_fraction_error,
                    channel.weight_median.unwrap_or(f64::NAN),
                    channel.weight_lower_decile.unwrap_or(f64::NAN),
                ] {
                    out.extend(bits64(value));
                }
            }
        }
    }
    out
}

/// A dithered star field with a little fixed-pattern noise.
fn star_field(frame: usize) -> LinearImage {
    let stars: Vec<(f32, f32, f32)> = (0..24)
        .map(|index| {
            let x = ((index * 7919) % 1000) as f32 / 1000.0 * (WIDTH as f32 - 24.0) + 12.0;
            let y = ((index * 6271) % 1000) as f32 / 1000.0 * (HEIGHT as f32 - 24.0) + 12.0;
            (x, y, 6000.0 + ((index * 37) % 41) as f32 * 300.0)
        })
        .collect();
    let (dx, dy) = (
        ((frame * 13) % 5) as f32 - 2.0,
        ((frame * 7) % 3) as f32 - 1.0,
    );
    let data = (0..WIDTH * HEIGHT)
        .map(|index| {
            let (x, y) = (index % WIDTH, index / WIDTH);
            let mut value = 1000.0 + ((x * 17 + y * 31 + frame * 11) % 23) as f32 * 1.5;
            for (star_x, star_y, brightness) in &stars {
                let ddx = x as f32 - (star_x + dx);
                let ddy = y as f32 - (star_y + dy);
                let r2 = ddx.mul_add(ddx, ddy * ddy);
                if r2 < 40.0 {
                    value += brightness * (-r2 / 3.2).exp();
                }
            }
            value.round()
        })
        .collect();
    LinearImage::new(WIDTH, HEIGHT, 1, data).unwrap()
}

/// A flat field, or a dark at `level` with a little noise.
fn calibration_frame(index: usize, flat: bool) -> LinearImage {
    let data = (0..WIDTH * HEIGHT)
        .map(|sample| {
            let noise = ((sample * 37 + index * 11) % 17) as f32 * 0.6;
            if flat {
                let (x, y) = ((sample % WIDTH) as f32, (sample / WIDTH) as f32);
                let r2 = (x - 96.0).powi(2) + (y - 80.0).powi(2);
                20_000.0 - r2 * 0.05 + noise
            } else {
                500.0 + noise + if index == 4 { 400.0 } else { 0.0 }
            }
        })
        .collect();
    LinearImage::new(WIDTH, HEIGHT, 1, data).unwrap()
}

struct Inputs {
    directory: tempfile::TempDir,
    lights: Vec<PathBuf>,
    bayer: Vec<PathBuf>,
    darks: Vec<PathBuf>,
    flats: Vec<PathBuf>,
}

fn write(
    directory: &Path,
    name: String,
    image: &LinearImage,
    headers: &[(String, HeaderValue)],
) -> PathBuf {
    let path = directory.join(name);
    seiza_stacking::write_processed_image_fits_f32(&path, image, headers, &[]).unwrap();
    path
}

/// `image` as a camera writes it: 16-bit unsigned samples, stored signed
/// with BZERO 32768.
fn write_camera(directory: &Path, name: String, image: &LinearImage) -> PathBuf {
    let path = directory.join(name);
    let cards = [
        ("SIMPLE", "T".to_string()),
        ("BITPIX", "16".to_string()),
        ("NAXIS", "2".to_string()),
        ("NAXIS1", image.width.to_string()),
        ("NAXIS2", image.height.to_string()),
        ("BZERO", "32768".to_string()),
        ("BSCALE", "1".to_string()),
    ];
    let mut bytes = cards
        .iter()
        .map(|(keyword, value)| format!("{keyword:<8}= {value:>20}{:50}", ""))
        .chain([format!("{:<80}", "END")])
        .collect::<String>()
        .into_bytes();
    bytes.resize(bytes.len().next_multiple_of(2880), b' ');
    for &value in &image.data {
        let stored = (value.round().clamp(0.0, 65535.0) as i32 - 32768) as i16;
        bytes.extend(stored.to_be_bytes());
    }
    bytes.resize(bytes.len().next_multiple_of(2880), 0);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Lights and darks are written as a camera writes them, and Bayer frames
/// and flats as floating point, so both decodes run in the caller's pool.
fn inputs() -> Inputs {
    let directory = tempfile::tempdir().unwrap();
    let bayer = [("BAYERPAT".to_string(), HeaderValue::String("RGGB".into()))];
    let path = directory.path();
    Inputs {
        lights: (0..FRAMES)
            .map(|frame| write_camera(path, format!("light-{frame}.fits"), &star_field(frame)))
            .collect(),
        bayer: (0..FRAMES)
            .map(|frame| {
                write(
                    path,
                    format!("bayer-{frame}.fits"),
                    &star_field(frame),
                    &bayer,
                )
            })
            .collect(),
        darks: (0..5)
            .map(|index| {
                write_camera(
                    path,
                    format!("dark-{index}.fits"),
                    &calibration_frame(index, false),
                )
            })
            .collect(),
        flats: (0..4)
            .map(|index| {
                write(
                    path,
                    format!("flat-{index}.fits"),
                    &calibration_frame(index, true),
                    &[],
                )
            })
            .collect(),
        directory,
    }
}

fn open(reference: &Path, options: StackOptions) -> LiveStacker {
    LiveStacker::open_fits(reference, None, None, None, None, options).unwrap()
}

fn options_for(normalization: NormalizationMode, cfa: CfaIntegration) -> StackOptions {
    StackOptions {
        normalization,
        cfa_integration: cfa,
        ..StackOptions::default()
    }
}

/// Everything run inside `pool`, as the bits of each result.
fn run(pool: &rayon::ThreadPool, inputs: &Inputs) -> Vec<(&'static str, Vec<u32>)> {
    let mut results = Vec::new();
    let lights = &inputs.lights;
    let scratch = inputs.directory.path();
    let batch = BatchStackOptions {
        scratch_directory: Some(scratch.to_path_buf()),
        ..BatchStackOptions::default()
    };
    // One-row bands exercise the smallest memory budget. Whole-frame
    // equivalence is covered by the internal replay_with(false) tests.
    let narrow_bands = BatchStackOptions {
        scratch_directory: Some(scratch.to_path_buf()),
        band_memory_bytes: 1,
        ..BatchStackOptions::default()
    };
    let drizzle = DrizzleOptions {
        scale: 2,
        drop_shrink: Some(0.8),
    };

    // Frames pushed one at a time, then measured and replayed.
    for (name, normalization) in [
        ("global", NormalizationMode::Global),
        (
            "local background",
            NormalizationMode::LocalBackground { tile_size: 32 },
        ),
    ] {
        let (live, banded, whole, drizzled) = pool.install(|| {
            let mut stacker = open(
                &lights[0],
                options_for(normalization, CfaIntegration::Demosaic),
            );
            for path in &lights[1..] {
                stacker.push_fits(path).unwrap();
            }
            let depth = measure_depth(stacker.view()).unwrap();
            let live = stacker.snapshot().unwrap();
            let banded = stacker.reintegrate(&batch, |_, _, _| {}).unwrap();
            let whole = stacker.reintegrate(&narrow_bands, |_, _, _| {}).unwrap();
            let (_, drizzled) = stacker
                .reintegrate_drizzled(&batch, &drizzle, |_, _, _| {})
                .unwrap();
            let (_, whole_drizzled) = stacker
                .reintegrate_drizzled(&narrow_bands, &drizzle, |_, _, _| {})
                .unwrap();
            assert_eq!(bits(&drizzled.image.data), bits(&whole_drizzled.image.data));
            let mut live_bits = snapshot_bits(&live);
            live_bits.extend(bits64(depth.noise));
            (
                live_bits,
                snapshot_bits(&banded.snapshot),
                snapshot_bits(&whole.snapshot),
                bits(&drizzled.image.data),
            )
        });
        assert_eq!(
            banded, whole,
            "{name}: banded and whole-frame replays differ"
        );
        results.push((name, live));
        results.push((name, banded));
        results.push((name, drizzled));
    }

    // Two calibration sets loaded from paths, and the options the command
    // line uses. Replay loads the first set again while it prepares frames
    // ahead; one stack keeps its frames as they are stacked, the other reads
    // every frame whole for each pass.
    let sessions = pool.install(|| {
        let mut options = StackOptions {
            normalization: NormalizationMode::LocalBackground { tile_size: 32 },
            interpolation: Interpolation::Lanczos3,
            weighting: FrameWeighting::inverse_noise_variance(),
            ..StackOptions::default()
        };
        options.registration.model = RegistrationModel::Quadratic;
        let stack = |retain: bool| {
            let mut stacker = LiveStacker::open_fits(
                &lights[0],
                Some(&inputs.darks[0]),
                None,
                None,
                None,
                options.clone(),
            )
            .unwrap();
            if retain {
                stacker
                    .retain_frames_for_reintegration(Some(scratch))
                    .unwrap();
            }
            for path in &lights[1..3] {
                stacker.push_fits(path).unwrap();
            }
            stacker
                .set_calibration_from_fits_paths(Some(&inputs.darks[1]), None, None, None)
                .unwrap();
            for path in &lights[3..] {
                stacker.push_fits(path).unwrap();
            }
            stacker
        };
        let (kept, read) = (stack(true), stack(false));
        let banded = kept.reintegrate(&batch, |_, _, _| {}).unwrap();
        let whole = read.reintegrate(&narrow_bands, |_, _, _| {}).unwrap();
        assert_eq!(
            snapshot_bits(&banded.snapshot),
            snapshot_bits(&whole.snapshot)
        );
        let (_, banded_drizzle) = kept
            .reintegrate_drizzled(&batch, &drizzle, |_, _, _| {})
            .unwrap();
        let (_, whole_drizzle) = read
            .reintegrate_drizzled(&narrow_bands, &drizzle, |_, _, _| {})
            .unwrap();
        assert_eq!(
            bits(&banded_drizzle.image.data),
            bits(&whole_drizzle.image.data)
        );
        let mut out = snapshot_bits(&banded.snapshot);
        out.extend(bits(&banded_drizzle.image.data));
        out
    });
    results.push(("two sessions", sessions));

    // Bayer frames drizzled live, then replayed.
    let (bayer_live, bayer_replayed) = pool.install(|| {
        let options = StackOptions {
            normalization: NormalizationMode::None,
            rejection: RejectionMode::None,
            ..options_for(NormalizationMode::None, CfaIntegration::BayerDrizzle)
        };
        let mut stacker = open(&inputs.bayer[0], options);
        for path in &inputs.bayer[1..] {
            stacker.push_fits(path).unwrap();
        }
        let replayed = stacker.reintegrate(&batch, |_, _, _| {}).unwrap();
        (
            snapshot_bits(&stacker.snapshot().unwrap()),
            snapshot_bits(&replayed.snapshot),
        )
    });
    results.push(("bayer drizzle", bayer_live));
    results.push(("bayer drizzle replay", bayer_replayed));

    // Batches: pipelined and one at a time in a named pool, called from
    // outside it, and the older pipelined call under `install`.
    let named = || pool.install(|| open(&lights[0], StackOptions::default()));
    let mut pipelined = named();
    let _ = pipelined
        .push_fits_pipelined_with_pool(
            &lights[1..],
            &PipelineOptions::default(),
            pool,
            |_, outcome| {
                outcome.unwrap();
                Continue::Yes
            },
        )
        .unwrap();
    let mut sequential = named();
    let _ = sequential
        .push_fits_sequential_with_pool(&lights[1..], None, pool, |_, outcome| {
            outcome.unwrap();
            Continue::Yes
        })
        .unwrap();
    let installed = pool.install(|| {
        let mut stacker = open(&lights[0], StackOptions::default());
        let _ = stacker
            .push_fits_pipelined(&lights[1..], &PipelineOptions::default(), |_, outcome| {
                outcome.unwrap();
                Continue::Yes
            })
            .unwrap();
        stacker.snapshot().unwrap()
    });
    let pipelined = pool.install(|| pipelined.snapshot().unwrap());
    let sequential = pool.install(|| sequential.snapshot().unwrap());
    assert_eq!(snapshot_bits(&pipelined), snapshot_bits(&sequential));
    assert_eq!(snapshot_bits(&pipelined), snapshot_bits(&installed));
    results.push(("pipelined", snapshot_bits(&pipelined)));

    // Masters, calibration and single-frame measures.
    let masters = pool.install(|| {
        let screened = MasterBuildOptions {
            dark_level_screening: Some(DarkLevelScreening::default()),
            ..MasterBuildOptions::default()
        };
        let dark = build_master_from_fits_with_scratch(
            &inputs.darks,
            MasterFrameKind::Dark,
            &screened,
            scratch,
        )
        .unwrap();
        let flat = build_master_from_fits_with_scratch(
            &inputs.flats,
            MasterFrameKind::Flat,
            &MasterBuildOptions::default(),
            scratch,
        )
        .unwrap();
        let mut out = bits(&dark.image.data);
        out.extend(bits(&flat.image.data));
        out.push(dark.input_frames as u32);
        out
    });
    results.push(("masters", masters));
    let calibrated = pool.install(|| {
        let mut stacker = open(&lights[0], StackOptions::default());
        let bias = FitsFrame::open(&inputs.darks[0]).unwrap();
        let masters = CalibrationMasters::new(Some(bias.image), None, None).unwrap();
        stacker.set_calibration(masters).unwrap();
        stacker.push_fits(&lights[1]).unwrap();
        snapshot_bits(&stacker.snapshot().unwrap())
    });
    results.push(("calibrated", calibrated));
    let single = pool.install(|| {
        let frame = FitsFrame::open(&lights[2]).unwrap();
        let score = reference_score(&frame).unwrap();
        let mut image = frame.image.clone();
        let replaced =
            suppress_impulses(&mut image, None, &ImpulseFilterOptions::default()).unwrap();
        let mut out = bits(&frame_noise(&frame.image).unwrap());
        out.extend(bits(&image.data));
        out.push(replaced as u32);
        out.push(score.stars as u32);
        out.push(score.background.to_bits());
        out
    });
    results.push(("single frame", single));

    // Registered frames integrated as a batch, and one resampled. Composing
    // into color is seiza-compose's, and its tests hold it to the pool.
    let (batch_bits, resampled) = pool.install(|| {
        let frames = lights
            .iter()
            .map(|path| FitsFrame::open(path).unwrap().image)
            .collect::<Vec<_>>();
        let integrated =
            integrate_registered_frames(frames.len(), &BatchStackOptions::default(), |_, index| {
                Ok(frames[index].clone())
            })
            .unwrap();
        let shifted =
            resample_to_reference(&frames[1], WIDTH, HEIGHT, SimilarityTransform::IDENTITY)
                .unwrap();
        (snapshot_bits(&integrated.snapshot), bits(&shifted.data))
    });
    results.push(("batch", batch_bits));
    results.push(("resampled", resampled));

    // Registered frames integrated once and drizzled at several settings,
    // over the whole grid and over parts of it: the whole grid's bands and
    // the regions' are drizzled as tasks of the caller's pool. Read in one
    // band with four sources together, and in one-row bands with one source
    // at a time, the results are the same, and a setting's whole drizzle is
    // the one its own call makes.
    //
    // The weights each setting would give those regions are then predicted
    // from the mappings alone, by the same accumulation in the same pool:
    // for every output pixel, and for a sample of the output's tiles.
    let (evaluated, geometry) = pool.install(|| {
        let canvas = LinearImage::new(WIDTH, HEIGHT, 1, vec![0.0; WIDTH * HEIGHT]).unwrap();
        let region = |x, y, width, height| ReferenceRegion {
            x,
            y,
            width,
            height,
        };
        let sources = (0..FRAMES)
            .map(|frame| {
                // The whole pixels `star_field` moved the frame's stars by,
                // and part of a pixel and a small turn more, so that its
                // drops fall between the output's pixels as parallelograms.
                // The stars are registered that far apart, which only the
                // rejection sees: this test is of the pool.
                let (dx, dy) = (
                    ((frame * 13) % 5) as f64 - 2.0 + (frame % 3) as f64 / 3.0,
                    ((frame * 7) % 3) as f64 - 1.0 + (frame / 3) as f64 / 3.0,
                );
                let transform = SimilarityTransform {
                    scale: 1.0,
                    rotation_radians: 0.002 * frame as f64,
                    translation_x: -dx,
                    translation_y: -dy,
                };
                DrizzleSource {
                    image: star_field(frame),
                    layout: None,
                    mapping: RegisteredFrameMapping::new(
                        WIDTH,
                        HEIGHT,
                        transform,
                        NormalizationMap::identity(&canvas),
                    )
                    .unwrap(),
                }
            })
            .collect::<Vec<_>>();
        let registered = sources
            .iter()
            .map(|source| {
                let whole = region(0, 0, WIDTH, HEIGHT);
                source.mapping.extract_region(&source.image, whole).unwrap()
            })
            .collect::<Vec<_>>();
        let described = sources
            .iter()
            .map(|source| DrizzleSourceFrame {
                mapping: &source.mapping,
                width: WIDTH,
                height: HEIGHT,
                layout: None,
            })
            .collect::<Vec<_>>();
        let candidates = [
            drizzle,
            DrizzleOptions {
                scale: 3,
                drop_shrink: None,
            },
            DrizzleOptions {
                scale: 1,
                drop_shrink: Some(0.8),
            },
        ];
        let regions = [
            region(0, 0, WIDTH, HEIGHT),
            region(21, 33, 75, 70),
            region(0, 100, WIDTH, 7),
        ];
        let evaluate = |stack: &BatchStackOptions| {
            let evaluation = evaluate_drizzle_candidates(
                &DrizzleEvaluationPlan {
                    frames: &described,
                    candidates: &candidates,
                    regions: &regions,
                    memory_budget_bytes: None,
                },
                stack,
                |index| Ok(registered[index].clone()),
                |index| Ok(sources[index].clone()),
                |_, _, _| {},
            )
            .unwrap();
            let mut out = snapshot_bits(&evaluation.baseline.snapshot);
            for candidate in &evaluation.candidates {
                assert_eq!(candidate.results.len(), regions.len());
                for result in &candidate.results {
                    out.extend(bits(&result.image.data));
                    out.extend(bits(&result.weight.data));
                }
            }
            (out, evaluation)
        };
        let (banded, evaluation) = evaluate(&batch);
        let (narrow, _) = evaluate(&narrow_bands);
        assert!(
            banded == narrow,
            "a drizzle evaluation differs with the bands it is read in"
        );
        let (_, single) = integrate_and_drizzle_registered_frames_banded(
            FRAMES,
            &batch,
            &drizzle,
            |index| Ok(registered[index].clone()),
            |index| Ok(sources[index].clone()),
            |_, _, _| {},
        )
        .unwrap();
        let whole = evaluation.result(0, 0).unwrap();
        assert!(bits(&whole.image.data) == bits(&single.image.data));
        assert!(bits(&whole.weight.data) == bits(&single.weight.data));

        let plan = DrizzleEvaluationPlan {
            frames: &described,
            candidates: &candidates,
            regions: &regions,
            memory_budget_bytes: None,
        };
        let exact = analyze_drizzle_geometry(&plan, &DrizzleGeometryOptions::default()).unwrap();
        let sampled = analyze_drizzle_geometry(
            &plan,
            &DrizzleGeometryOptions {
                sampled_tiles: Some(6),
                ..Default::default()
            },
        )
        .unwrap();
        // The whole grid has more tiles than the sample takes.
        let (sample, every) = (
            &sampled.regions[0].coverage[0],
            &exact.regions[0].coverage[0],
        );
        assert!((6..every.total_tiles).contains(&sample.evaluated_tiles));
        assert!(every.evaluated_tiles == every.total_tiles && every.total_tiles > 6);
        let mut geometry = geometry_bits(&exact);
        geometry.extend(geometry_bits(&sampled));
        (banded, geometry)
    });
    results.push(("drizzle evaluation", evaluated));
    results.push(("drizzle geometry", geometry));
    results
}

#[test]
fn stacking_stays_in_the_callers_pool() {
    let pools = [1, 2].map(|threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(move |index| format!("caller-{threads}-{index}"))
            .build()
            .unwrap()
    });
    let inputs = pools[0].install(inputs);
    let one = run(&pools[0], &inputs);
    let two = run(&pools[1], &inputs);
    assert_eq!(one.len(), two.len());
    for ((name, one), (_, two)) in one.iter().zip(&two) {
        assert!(one == two, "{name} differs between one and two threads");
    }
    ThreadPoolBuilder::new()
        .build_global()
        .expect("work escaped the caller's pool and started the global pool");
}
