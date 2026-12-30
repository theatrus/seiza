//! A tiny star-removal model through ONNX Runtime itself
//! (`fixtures/make_starless_fixtures.py`): a 1 × 1 convolution, so what it
//! gives at a pixel is worked out here by hand from what the runtime must have
//! read there. These need the library, so they run only where
//! `SEIZA_ONNXRUNTIME` names one.

use seiza_model::{
    Backend, BackendOptions, GalaxyEllipse, ImageView, KeptShares, ModelBundle, ModelError,
    Starless, StarlessFit, StarlessModel, StarlessOptions,
};
use seiza_stars::CatalogueStar;
use std::path::Path;

const WIDTH: usize = 200;
const HEIGHT: usize = 150;
const ASINH: f64 = 5.0;

fn runtime_present() -> bool {
    let present = std::env::var_os("SEIZA_ONNXRUNTIME").is_some();
    if !present {
        eprintln!("skipped: SEIZA_ONNXRUNTIME names no ONNX Runtime library");
    }
    present
}

fn open(tile: Option<usize>) -> StarlessModel {
    let root = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/starless/tiny"
    ));
    let bundle = ModelBundle::open(root).unwrap();
    let options = BackendOptions {
        tile,
        ..Default::default()
    };
    StarlessModel::open(&bundle, Backend::Cpu, &options).unwrap()
}

/// A noisy sky on a gradient with Gaussian stars and a corner nothing covers;
/// the stars' light alone; and the stars listed.
fn field() -> (Vec<f32>, Vec<f32>, Vec<CatalogueStar>) {
    let stars = [
        (30.2, 40.7, 9.0),
        (120.5, 75.5, 11.5),
        (170.0, 20.0, 13.0),
        (64.0, 130.0, 10.0),
    ];
    let mut state = 0x9e37_79b9_u32;
    let mut image = Vec::with_capacity(WIDTH * HEIGHT);
    let mut light = Vec::with_capacity(WIDTH * HEIGHT);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let noise = (state as f32 / u32::MAX as f32 - 0.5) * 0.01;
            let star: f32 = stars
                .iter()
                .map(|&(sx, sy, magnitude): &(f64, f64, f64)| {
                    let peak = 10.0_f64.powf(-0.4 * (magnitude - 9.0)) * 2.0;
                    let r2 = (x as f64 - sx).powi(2) + (y as f64 - sy).powi(2);
                    (peak * (-r2 / (2.0 * 1.5 * 1.5)).exp()) as f32
                })
                .sum();
            light.push(star);
            image.push(if x < 4 && y < 4 {
                f32::NAN
            } else {
                0.05 + 0.0002 * x as f32 + star + noise
            });
        }
    }
    let listed = stars
        .iter()
        .map(|&(x, y, magnitude)| CatalogueStar { x, y, magnitude })
        .collect();
    (image, light, listed)
}

fn run(model: &mut StarlessModel, fit: Option<&[StarlessFit]>) -> Result<Starless, ModelError> {
    let (image, _, stars) = field();
    let view = ImageView::new(&image, WIDTH, HEIGHT, 1).unwrap();
    model.remove_stars(
        view,
        &stars,
        &StarlessOptions {
            fit,
            ..Default::default()
        },
    )
}

fn fit() -> Vec<StarlessFit> {
    let (image, light, _) = field();
    vec![StarlessFit {
        starless: image.iter().zip(&light).map(|(i, l)| i - l).collect(),
        model: light,
    }]
}

#[test]
fn a_tiny_starless_model_gives_what_its_graph_makes_of_the_planes_read() {
    if !runtime_present() {
        return;
    }
    let mut model = open(None);
    let fits = fit();
    let result = run(&mut model, Some(&fits)).unwrap();
    let read = result.report.channels[0];
    assert!(result.report.reads_fit);
    assert_eq!(read.stars, 4);
    assert_eq!(read.fit, None, "the fit and its stars were given");
    let (image, light, _) = field();

    // What the graph makes of the planes, released as the trainer releases
    // them: one level and scale for the whole image.
    let scale = read.scale;
    let unit = (f64::from(scale) * ASINH) as f32;
    let release = |value: f32| value.sinh() * scale * ASINH as f32;
    let compress = |value: f32, about: f32| ((value - about) / unit).asinh();
    let layers = result
        .kept(&KeptShares {
            halos: 1.0,
            galaxies: 1.0,
        })
        .unwrap();
    // Halos all kept: the stars layer holds the cores and wings alone.
    let marked = |x: usize, y: usize| [(30, 41), (120, 76), (170, 20), (64, 130)].contains(&(x, y));
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let index = y * WIDTH + x;
            if image[index].is_nan() {
                assert!(layers.starless[index].is_nan());
                continue;
            }
            let close = |found: f32, expected: f32, what: &str| {
                assert!(
                    (found - expected).abs() <= 2e-5 * expected.abs().max(1.0),
                    "{what} at ({x}, {y}): {found} against {expected}"
                );
            };
            let halos = release(0.1 * compress(light[index], 0.0));
            close(layers.starless[index], image[index] + halos, "starless");
            let spikes = if marked(x, y) {
                // Each star's light share of the brightest's.
                let magnitude = match (x, y) {
                    (30, 41) => 9.0,
                    (120, 76) => 11.5,
                    (170, 20) => 13.0,
                    _ => 10.0,
                };
                release(0.05 * 10.0_f64.powf(-0.4 * (magnitude - 9.0)) as f32)
            } else {
                0.0
            };
            close(layers.spikes[index], spikes, "spikes");
            close(layers.galaxies[index], 0.0, "galaxies");
            close(
                layers.stars[index],
                image[index] - (image[index] + halos) - spikes,
                "stars",
            );
        }
    }
    // Every share adds back to the image.
    let moved = result
        .kept(&KeptShares {
            halos: 0.3,
            galaxies: 0.0,
        })
        .unwrap();
    for (index, &value) in image.iter().enumerate().filter(|(_, v)| v.is_finite()) {
        let sum = moved.starless[index]
            + moved.stars[index]
            + moved.spikes[index]
            + moved.galaxies[index];
        assert!((sum - value).abs() < 1e-5, "{index}: {sum} against {value}");
    }
}

#[test]
fn the_tile_does_not_change_a_star_removal() {
    if !runtime_present() {
        return;
    }
    let fits = fit();
    let shares = KeptShares {
        halos: 0.5,
        galaxies: 0.5,
    };
    let small = run(&mut open(None), Some(&fits))
        .unwrap()
        .kept(&shares)
        .unwrap();
    let large = run(&mut open(Some(128)), Some(&fits))
        .unwrap()
        .kept(&shares)
        .unwrap();
    for (a, b) in small.starless.iter().zip(&large.starless) {
        assert!(
            (a - b).abs() < 1e-6 || (a.is_nan() && b.is_nan()),
            "{a} {b}"
        );
    }
    for (a, b) in small.stars.iter().zip(&large.stars) {
        assert!(
            (a - b).abs() < 1e-6 || (a.is_nan() && b.is_nan()),
            "{a} {b}"
        );
    }
}

/// The fixture `fixtures/make_starless_fit_fixtures.py` recorded: an image,
/// the catalogue and galaxy listed over it, and what the trainer made of it.
struct Recorded {
    width: usize,
    height: usize,
    image: Vec<f32>,
    model: Vec<f32>,
    expected: serde_json::Value,
}

fn recorded() -> Recorded {
    let directory = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/starless/fit");
    let plane = |name: &str| -> Vec<f32> {
        std::fs::read(format!("{directory}/{name}"))
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    };
    let expected: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{directory}/expected.json")).unwrap(),
    )
    .unwrap();
    Recorded {
        width: expected["width"].as_u64().unwrap() as usize,
        height: expected["height"].as_u64().unwrap() as usize,
        image: plane("image.f32"),
        model: plane("model.f32"),
        expected,
    }
}

#[test]
fn a_run_given_no_fit_lists_and_fits_the_stars_itself() {
    if !runtime_present() {
        return;
    }
    let Recorded {
        width,
        height,
        image,
        model: fitted,
        expected,
    } = recorded();
    let rows = |key: &str| -> Vec<Vec<f64>> {
        expected[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|value| value.as_f64().unwrap())
                    .collect()
            })
            .collect()
    };
    let stars: Vec<CatalogueStar> = rows("catalogue")
        .iter()
        .map(|star| CatalogueStar {
            x: star[0],
            y: star[1],
            magnitude: star[2],
        })
        .collect();
    let galaxies: Vec<GalaxyEllipse> = rows("galaxies")
        .iter()
        .map(|galaxy| GalaxyEllipse {
            x: galaxy[0],
            y: galaxy[1],
            semi_major: galaxy[2],
            semi_minor: galaxy[3],
            angle_deg: galaxy[4],
        })
        .collect();
    let mut model = open(None);
    let view = ImageView::new(&image, width, height, 1).unwrap();
    let result = model
        .remove_stars(
            view,
            &stars,
            &StarlessOptions {
                galaxies: &galaxies,
                ..Default::default()
            },
        )
        .unwrap();
    let read = result.report.channels[0];
    let fit = read.fit.expect("the run's own fit");
    let count = |key: &str| expected[key].as_u64().unwrap() as usize;
    assert_eq!(
        (fit.listed, fit.shown, fit.galaxy_sources, fit.detected),
        (
            count("listed"),
            count("shown"),
            count("galaxy_sources"),
            count("detected")
        )
    );
    assert_eq!(read.stars, rows("stars").len());
    assert_eq!(fit.winged, count("winged"));
    assert!(fit.psf_miss);

    // The tiny graph's halos are a tenth of the fit's model as it read it:
    // the trainer's model, through ONNX Runtime.
    let scale = read.scale;
    let unit = (f64::from(scale) * ASINH) as f32;
    let release = |value: f32| value.sinh() * scale * ASINH as f32;
    let layers = result
        .kept(&KeptShares {
            halos: 1.0,
            galaxies: 1.0,
        })
        .unwrap();
    let mut most = 0.0_f32;
    for (index, &value) in image.iter().enumerate() {
        if value.is_nan() {
            assert!(layers.starless[index].is_nan());
            continue;
        }
        let halos = release(0.1 * (fitted[index] / unit).asinh());
        let found = layers.starless[index] - value;
        most = most.max((found - halos).abs() / halos.abs().max(scale));
    }
    // The starless image less a pixel of up to 6000 holds its rounding.
    assert!(most < 1e-3, "the fit's model read {most} of the noise off");
}

#[cfg(feature = "files")]
#[test]
fn a_star_preview_runs_only_contributing_tiles_unless_separating_galaxies() {
    use seiza_model::{FileError, RestorationArea, RestorationImage};
    use seiza_stacking::{LinearImage, ReferenceRegion, write_processed_image_fits_f32};
    use std::sync::atomic::{AtomicUsize, Ordering};

    if !runtime_present() {
        return;
    }
    let Recorded {
        width,
        height,
        image,
        expected,
        ..
    } = recorded();
    let stars: Vec<_> = expected["catalogue"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| CatalogueStar {
            x: row[0].as_f64().unwrap(),
            y: row[1].as_f64().unwrap(),
            magnitude: row[2].as_f64().unwrap(),
        })
        .collect();
    let input = LinearImage::new(width, height, 1, image.clone()).unwrap();
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("input.fits");
    write_processed_image_fits_f32(&source, &input, &[], &[]).unwrap();
    let load = || RestorationImage::open(&source, RestorationArea::Full).unwrap();
    let mut model = open(None);
    let calls = AtomicUsize::new(0);
    let progress = |p: seiza_model::Progress| {
        assert_eq!(calls.fetch_add(1, Ordering::Relaxed) + 1, p.tile);
        assert!(p.tile <= p.tiles);
    };
    let options = StarlessOptions {
        progress: Some(&progress),
        ..Default::default()
    };
    let full = load().remove_stars(&mut model, &stars, &options).unwrap();
    let total = calls.swap(0, Ordering::Relaxed);
    let region = ReferenceRegion {
        x: width - 41,
        y: 0,
        width: 41,
        height: 53,
    };
    for galaxies in [1.0, 0.35] {
        let patch = load()
            .remove_stars_region(&mut model, &stars, &options, region, Some(galaxies))
            .unwrap();
        let tiles = calls.swap(0, Ordering::Relaxed);
        if galaxies == 1.0 {
            assert!((1..total).contains(&tiles));
            assert!(
                patch
                    .starless()
                    .kept(&KeptShares {
                        halos: 0.0,
                        galaxies: 0.0
                    })
                    .is_err()
            );
        } else {
            assert_eq!(tiles, total);
        }
        let shares = KeptShares {
            halos: 0.3,
            galaxies,
        };
        let want = full.starless().kept(&shares).unwrap();
        let got = patch.starless().kept(&shares).unwrap();
        for (layer, preview) in [
            (want.starless, got.starless),
            (want.stars, got.stars),
            (want.spikes, got.spikes),
            (want.galaxies, got.galaxies),
        ] {
            for (i, actual) in preview.into_iter().enumerate() {
                let expected = if i % width >= region.x && i / width < region.height {
                    layer[i]
                } else {
                    image[i]
                };
                assert!(actual == expected || (actual.is_nan() && expected.is_nan()));
            }
        }
    }
    for bad in [
        ReferenceRegion {
            height: 0,
            ..region
        },
        ReferenceRegion {
            y: usize::MAX,
            ..region
        },
    ] {
        assert!(matches!(
            load().remove_stars_region(&mut model, &stars, &options, bad, None),
            Err(FileError::Region)
        ));
    }
}
