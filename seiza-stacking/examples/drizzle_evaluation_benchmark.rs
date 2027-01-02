//! Time and weigh a drizzle evaluation against the calls it replaces, and a
//! sampled coverage prediction against the exact one.
//!
//! `docs/benchmarks/drizzle-evaluation/measure.py` runs every case; one at a
//! time:
//!
//! ```sh
//! cargo run --release -p seiza-stacking --example drizzle_evaluation_benchmark -- \
//!     prepare DIR WIDTH HEIGHT FRAMES mono|rggb plain|warped
//! cargo run --release -p seiza-stacking --example drizzle_evaluation_benchmark -- \
//!     run DIR repeated|whole|regions SCALE:DROP[,SCALE:DROP...] [REGION_SIDE]
//! cargo run --release -p seiza-stacking --example drizzle_evaluation_benchmark -- \
//!     coverage WIDTH HEIGHT
//! ```
//!
//! `prepare` writes noise with a trail across one frame, registered and not.
//! `run` prints one JSON object: `repeated` calls
//! `integrate_and_drizzle_registered_frames_banded` once per candidate,
//! `whole` makes one evaluation of the whole grid, and `regions` one of three
//! squares. Each run is its own process, so that its peak is its own. Threads
//! are `RAYON_NUM_THREADS`. `coverage` prints one JSON object per case.

use seiza_fits::HeaderValue;
use seiza_stacking::{
    BatchStackOptions, BayerLayout, DrizzleEvaluationPlan, DrizzleGeometry, DrizzleGeometryOptions,
    DrizzleOptions, DrizzleSource, DrizzleSourceFrame, FitsFrame, Interpolation, LinearImage,
    NormalizationMap, PolynomialWarp, ReferenceRegion, RegisteredFrameMapping, Result,
    SimilarityTransform, analyze_drizzle_geometry, estimate_drizzle_evaluation_memory,
    evaluate_drizzle_candidates, integrate_and_drizzle_registered_frames_banded,
    write_processed_image_fits_f32,
};
use serde_json::{Value, json};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

/// The system allocator, counting the bytes live at once.
struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn allocated(bytes: usize) {
    PEAK.fetch_max(LIVE.fetch_add(bytes, Relaxed) + bytes, Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        allocated(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        allocated(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// A repeatable value from 0 to 1 for each `index`.
fn random(index: u64) -> f64 {
    let mut value = index.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (value >> 40) as f64 / (1_u64 << 24) as f64
}

/// A frame's mapping: a shift and a turn about the centre, or a shift with a
/// bend of up to about two pixels at the corners.
fn mapping(
    (width, height): (usize, usize),
    channels: usize,
    (dx, dy): (f64, f64),
    degrees: f64,
    bent: bool,
) -> RegisteredFrameMapping {
    let (sine, cosine) = degrees.to_radians().sin_cos();
    let centre = (width as f64 / 2.0, height as f64 / 2.0);
    let half = width.max(height) as f64 / 2.0;
    let transform = SimilarityTransform {
        scale: 1.0,
        rotation_radians: degrees.to_radians(),
        translation_x: centre.0 - cosine * centre.0 + sine * centre.1 + dx,
        translation_y: centre.1 - sine * centre.0 - cosine * centre.1 + dy,
    };
    // An identity without an image to take the shape from.
    let normalization: NormalizationMap = serde_json::from_value(json!({
        "schema_version": 1, "width": width, "height": height, "channels": channels,
        "tile_size": width.max(height), "columns": 1, "rows": 1,
        "gains": vec![1.0; channels], "offsets": vec![0.0; channels],
    }))
    .unwrap();
    let mut mapping = RegisteredFrameMapping::new(width, height, transform, normalization).unwrap();
    if bent {
        // Reference to source, on coordinates from the centre over `half`:
        // the terms are 1, u, v, u^2, uv and v^2.
        let warp: PolynomialWarp = serde_json::from_value(json!({
            "order": 2, "center_x": centre.0, "center_y": centre.1, "scale": half,
            "x": [centre.0 - dx, half, 0.0, 1.5, 0.4, 0.3],
            "y": [centre.1 - dy, 0.0, half, 0.3, 0.4, 1.5],
        }))
        .unwrap();
        mapping.set_warp(Some(warp)).unwrap();
    }
    mapping
}

fn whole((width, height): (usize, usize)) -> ReferenceRegion {
    ReferenceRegion {
        x: 0,
        y: 0,
        width,
        height,
    }
}

fn prepare(directory: &Path, size: (usize, usize), frames: usize, rggb: bool, bent: bool) {
    std::fs::create_dir_all(directory).unwrap();
    let (width, height) = size;
    let channels = if rggb { 3 } else { 1 };
    let mut mappings = Vec::new();
    for frame in 0..frames {
        let shift = |axis: u64| match frame {
            0 => 0.0,
            _ => 30.0 * random(1000 + 2 * frame as u64 + axis) - 15.0,
        };
        let mapping = mapping(size, channels, (shift(0), shift(1)), 0.0, bent);
        let plane = |colour: usize| {
            let data = (0..width * height)
                .map(|index| {
                    let noise = random(((frame * 3 + colour) * width * height + index) as u64);
                    let trail = frame == frames / 2 && index / width == height / 3;
                    (500.0 + 100.0 * colour as f64 + 60.0 * noise) as f32
                        + if trail { 3000.0 } else { 0.0 }
                })
                .collect();
            LinearImage::new(width, height, 1, data).unwrap()
        };
        let planes = (0..channels).map(plane).collect::<Vec<_>>();
        let registered = planes
            .iter()
            .map(|plane| {
                let single = self::mapping(size, 1, (shift(0), shift(1)), 0.0, bent);
                single
                    .extract_region_with(plane, whole(size), Interpolation::Lanczos3)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let interleaved = (0..width * height)
            .flat_map(|pixel| registered.iter().map(move |plane| plane.data[pixel]))
            .collect();
        let registered = LinearImage::new(width, height, channels, interleaved).unwrap();
        let mosaic = (0..width * height)
            .map(|pixel| {
                let colour = if rggb {
                    pixel % width % 2 + pixel / width % 2
                } else {
                    0
                };
                planes[colour].data[pixel]
            })
            .collect();
        let source = LinearImage::new(width, height, 1, mosaic).unwrap();
        let pattern = [("BAYERPAT".to_owned(), HeaderValue::String("RGGB".into()))];
        let headers = if rggb { &pattern[..] } else { &[] };
        let path = |kind: &str| directory.join(format!("{kind}-{frame:03}.fits"));
        write_processed_image_fits_f32(path("registered"), &registered, &[], &[]).unwrap();
        write_processed_image_fits_f32(path("source"), &source, headers, &[]).unwrap();
        mappings.push(mapping);
    }
    let layout = rggb.then_some("RGGB");
    let set = json!({"mappings": mappings, "width": width, "height": height, "layout": layout});
    std::fs::write(directory.join("set.json"), set.to_string()).unwrap();
}

/// What a set of loads came to.
#[derive(Default)]
struct Loads {
    count: Cell<usize>,
    seconds: Cell<f64>,
}

impl Loads {
    fn open(&self, path: PathBuf) -> Result<FitsFrame> {
        let started = Instant::now();
        let frame = FitsFrame::open(path);
        self.count.set(self.count.get() + 1);
        self.seconds
            .set(self.seconds.get() + started.elapsed().as_secs_f64());
        frame
    }
}

fn run(directory: &Path, mode: &str, candidates: &[DrizzleOptions], side: usize) -> Value {
    let set: Value =
        serde_json::from_slice(&std::fs::read(directory.join("set.json")).unwrap()).unwrap();
    let mappings: Vec<RegisteredFrameMapping> =
        serde_json::from_value(set["mappings"].clone()).unwrap();
    let side_of = |name: &str| set[name].as_u64().unwrap() as usize;
    let (width, height) = (side_of("width"), side_of("height"));
    let layout = set["layout"].as_str().map(|pattern| BayerLayout {
        pattern: pattern.parse().unwrap(),
        x_offset: 0,
        y_offset: 0,
    });
    let frames = mappings
        .iter()
        .map(|mapping| DrizzleSourceFrame {
            mapping,
            width,
            height,
            layout,
        })
        .collect::<Vec<_>>();
    let square = |x, y| ReferenceRegion {
        x,
        y,
        width: side,
        height: side,
    };
    let regions = match mode {
        // The middle, off it on no tile's edge, and a corner.
        "regions" => vec![
            square((width - side) / 2, (height - side) / 2),
            square(width / 5 + 1, height / 7 + 1),
            square(0, 0),
        ],
        _ => vec![whole((width, height))],
    };
    let plan = DrizzleEvaluationPlan {
        frames: &frames,
        candidates,
        regions: &regions,
        memory_budget_bytes: None,
    };
    let stack = BatchStackOptions {
        scratch_directory: Some(directory.into()),
        ..Default::default()
    };
    let estimate = estimate_drizzle_evaluation_memory(&plan, &stack).unwrap();
    let (registered, sources) = (Loads::default(), Loads::default());
    let load = |index: usize| {
        let path = directory.join(format!("registered-{index:03}.fits"));
        Ok(registered.open(path)?.image)
    };
    let load_source = |index: usize| {
        let frame = sources.open(directory.join(format!("source-{index:03}.fits")))?;
        Ok(DrizzleSource {
            image: frame.image,
            layout: frame.bayer,
            mapping: mappings[index].clone(),
        })
    };
    let before = LIVE.load(Relaxed);
    PEAK.store(before, Relaxed);
    let started = Instant::now();
    let report = if mode == "repeated" {
        for options in candidates {
            let (stack, drizzled) = integrate_and_drizzle_registered_frames_banded(
                frames.len(),
                &stack,
                options,
                load,
                load_source,
                |_, _, _| {},
            )
            .unwrap();
            std::hint::black_box((stack, drizzled));
        }
        Value::Null
    } else {
        let evaluation =
            evaluate_drizzle_candidates(&plan, &stack, load, load_source, |_, _, _| {}).unwrap();
        serde_json::to_value(evaluation.report).unwrap()
    };
    json!({
        "mode": mode,
        "width": width,
        "height": height,
        "frames": frames.len(),
        "layout": set["layout"],
        "warped": mappings[0].warp().is_some(),
        "threads": rayon::current_num_threads(),
        "candidates": candidates,
        "regions": regions,
        "seconds": started.elapsed().as_secs_f64(),
        "peak_bytes": PEAK.load(Relaxed) - before,
        // One call's estimate; `repeated` frees each call's results.
        "estimated_peak_bytes": (mode != "repeated").then_some(estimate.peak_bytes),
        "registered_loads": registered.count.get(),
        "source_loads": sources.count.get(),
        "load_seconds": registered.seconds.get() + sources.seconds.get(),
        "report": report,
    })
}

/// Predict coverage exactly and from samples for sets whose holes differ in
/// kind, and print how far apart the two are.
fn coverage(size: (usize, usize)) {
    let dither = |seed: u64| {
        move |frame: u64| {
            let value = |axis| 30.0 * random(seed + 2 * frame + axis) - 15.0;
            (value(0), value(1))
        }
    };
    let whole_pixels = |frame: u64| ((3 * (frame % 5)) as f64, (2 * (frame % 7)) as f64);
    let half_pixels = move |frame: u64| {
        let (x, y) = whole_pixels(frame);
        (
            x + 0.5 * (frame % 2) as f64,
            y + 0.5 * (frame / 2 % 2) as f64,
        )
    };
    let even = move |frame: u64| {
        let (x, y) = whole_pixels(frame);
        (2.0 * x, 2.0 * y)
    };
    let panels = move |frame: u64| {
        let value =
            |axis: u64, span: usize| 0.4 * span as f64 * (random(8 + 2 * frame + axis) - 0.5);
        (value(0, size.0), value(1, size.1))
    };
    type Shift = Box<dyn Fn(u64) -> (f64, f64)>;
    // A name, its frames, each one's shift and turn, a bend and a Bayer
    // pattern.
    let cases: Vec<(&str, usize, Shift, f64, bool, bool)> = vec![
        (
            "whole-pixel shifts",
            8,
            Box::new(whole_pixels),
            0.0,
            false,
            false,
        ),
        (
            "half-pixel grid",
            8,
            Box::new(half_pixels),
            0.0,
            false,
            false,
        ),
        ("random dithers", 4, Box::new(dither(1)), 0.0, false, false),
        ("random dithers", 8, Box::new(dither(2)), 0.0, false, false),
        ("random dithers", 24, Box::new(dither(3)), 0.0, false, false),
        (
            "random dithers, turned",
            4,
            Box::new(dither(4)),
            0.5,
            false,
            false,
        ),
        (
            "random dithers, turned",
            8,
            Box::new(dither(5)),
            0.5,
            false,
            false,
        ),
        (
            "random dithers, bent",
            8,
            Box::new(dither(6)),
            0.0,
            true,
            false,
        ),
        (
            "Bayer, even whole shifts",
            16,
            Box::new(even),
            0.0,
            false,
            true,
        ),
        (
            "Bayer, random dithers",
            16,
            Box::new(dither(7)),
            0.0,
            false,
            true,
        ), // Panels up to a fifth of the field from its middle, turned over
        // thirty degrees: their edges cross most of the grid.
        ("mosaic, turned", 60, Box::new(panels), 30.0, false, false),
    ];
    let candidates = parse("1:0.6,1:1.0,2:0.6,2:0.85,2:1.0,3:0.3");
    for (name, count, shift, degrees, bent, bayer) in cases {
        let channels = if bayer { 3 } else { 1 };
        let mappings = (0..count as u64)
            .map(|frame| {
                // Turned frames each by their own part of the angle.
                let degrees = degrees * (frame as f64 / count as f64 - 0.5);
                mapping(size, channels, shift(frame), degrees, bent)
            })
            .collect::<Vec<_>>();
        let frames = mappings
            .iter()
            .map(|mapping| DrizzleSourceFrame {
                mapping,
                width: size.0,
                height: size.1,
                layout: bayer.then(|| BayerLayout {
                    pattern: "RGGB".parse().unwrap(),
                    x_offset: 0,
                    y_offset: 0,
                }),
            })
            .collect::<Vec<_>>();
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        };
        let analyze = |sampled_tiles| {
            let before = LIVE.load(Relaxed);
            PEAK.store(before, Relaxed);
            let started = Instant::now();
            let options = DrizzleGeometryOptions {
                sampled_tiles,
                ..Default::default()
            };
            let geometry = analyze_drizzle_geometry(&plan, &options).unwrap();
            let seconds = started.elapsed().as_secs_f64();
            (geometry, seconds, PEAK.load(Relaxed) - before)
        };
        let (exact, seconds, peak) = analyze(None);
        let largest = channels_of(&exact)
            .map(|channel| channel.interior_hole_fraction)
            .fold(0.0, f64::max);
        let samples = [16, 64, 256, 1024].map(|tiles| {
            let (sampled, seconds, peak) = analyze(Some(tiles));
            let mut worst = [0.0_f64; 4];
            let (mut missed, mut beyond) = (0, 0);
            for (exact, sampled) in channels_of(&exact).zip(channels_of(&sampled)) {
                let error = (sampled.interior_hole_fraction - exact.interior_hole_fraction).abs();
                let stated = sampled.interior_hole_fraction_error;
                worst[0] = worst[0].max(error);
                worst[1] = worst[1].max(stated);
                // Holes there are, of which the sample saw none; and misses
                // of more than three stated errors.
                missed += usize::from(
                    exact.interior_hole_fraction > 0.0 && sampled.interior_hole_fraction == 0.0,
                );
                beyond += usize::from(error > 3.0 * stated + 1e-12);
                let relative = |sampled: Option<f64>, exact: Option<f64>| match (sampled, exact) {
                    (Some(sampled), Some(exact)) if exact > 0.0 => (sampled / exact - 1.0).abs(),
                    (sampled, exact) => f64::from(u8::from(sampled != exact)),
                };
                worst[2] = worst[2].max(relative(sampled.weight_median, exact.weight_median));
                worst[3] = worst[3].max(relative(
                    sampled.weight_lower_decile,
                    exact.weight_lower_decile,
                ));
            }
            json!({
                "tiles": tiles, "seconds": seconds, "peak_bytes": peak,
                "interior_hole_fraction_miss": worst[0],
                "interior_hole_fraction_stated_error": worst[1],
                "holes_unseen": missed, "beyond_three_errors": beyond,
                "weight_median_relative_miss": worst[2],
                "weight_lower_decile_relative_miss": worst[3],
            })
        });
        println!(
            "{}",
            json!({
                "case": name, "frames": count, "width": size.0, "height": size.1,
                "threads": rayon::current_num_threads(),
                "channel_candidates": channels_of(&exact).count(),
                "exact_seconds": seconds, "exact_peak_bytes": peak,
                "largest_interior_hole_fraction": largest,
                "sampled": samples,
            })
        );
    }
}

/// Every candidate's channels over the one region.
fn channels_of(
    geometry: &DrizzleGeometry,
) -> impl Iterator<Item = &seiza_stacking::DrizzleChannelCoverage> {
    geometry.regions[0]
        .coverage
        .iter()
        .flat_map(|candidate| &candidate.channels)
}

fn parse(candidates: &str) -> Vec<DrizzleOptions> {
    candidates
        .split(',')
        .map(|candidate| {
            let (scale, drop) = candidate.split_once(':').expect("SCALE:DROP");
            DrizzleOptions {
                scale: scale.parse().unwrap(),
                drop_shrink: Some(drop.parse().unwrap()),
            }
        })
        .collect()
}

fn main() {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    let words = arguments.iter().map(String::as_str).collect::<Vec<_>>();
    let number = |word: &str| word.parse::<usize>().unwrap();
    match words[..] {
        ["prepare", directory, width, height, frames, layout, shape] => prepare(
            Path::new(directory),
            (number(width), number(height)),
            number(frames),
            layout == "rggb",
            shape == "warped",
        ),
        ["run", directory, mode, candidates] => {
            println!(
                "{}",
                run(Path::new(directory), mode, &parse(candidates), 512)
            );
        }
        ["run", directory, mode, candidates, side] => println!(
            "{}",
            run(Path::new(directory), mode, &parse(candidates), number(side))
        ),
        ["coverage", width, height] => coverage((number(width), number(height))),
        _ => panic!("see the usage at the top of this file"),
    }
}
