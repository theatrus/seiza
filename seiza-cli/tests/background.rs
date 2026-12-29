use seiza_fits::{F32ImageData, FitsImage, HeaderValue, WriteHeaderCard, write_f32_image};
use std::process::Command;

fn normalized(value: usize, extent: usize) -> f32 {
    2.0 * value as f32 / (extent - 1) as f32 - 1.0
}

#[test]
fn background_cli_writes_corrected_model_and_diagnostics() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("gradient.fits");
    let output = directory.path().join("corrected.fits");
    let model = directory.path().join("model.fits");
    let diagnostics = directory.path().join("fit.json");
    let (width, height) = (96, 72);
    let mut values = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            values.push(0.2 + 0.08 * normalized(x, width) - 0.04 * normalized(y, height));
        }
    }
    let wcs = [
        WriteHeaderCard::new("CRPIX1", HeaderValue::Float(48.0)),
        WriteHeaderCard::new("CRPIX2", HeaderValue::Float(36.0)),
        WriteHeaderCard::new("CRVAL1", HeaderValue::Float(180.0)),
        WriteHeaderCard::new("CRVAL2", HeaderValue::Float(20.0)),
        WriteHeaderCard::new("CTYPE1", HeaderValue::String("RA---TAN".into())),
        WriteHeaderCard::new("CTYPE2", HeaderValue::String("DEC--TAN".into())),
    ];
    write_f32_image(&input, width, height, F32ImageData::Mono(&values), &wcs).unwrap();

    let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .args([
            "background",
            input.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--model-output",
            model.to_str().unwrap(),
            "--diagnostics",
            diagnostics.to_str().unwrap(),
            "--degree",
            "1",
            "--sample-radius",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );

    let corrected = FitsImage::open(&output).unwrap();
    let corrected = match corrected.pixels {
        seiza_fits::Pixels::F32(values) => values,
        pixels => panic!("expected f32 output, got {pixels:?}"),
    };
    let left = corrected[height / 2 * width + 3];
    let right = corrected[height / 2 * width + width - 4];
    assert!((left - right).abs() < 0.003);
    let output_headers = FitsImage::open(&output).unwrap();
    assert_eq!(
        output_headers
            .header("SEIZABG")
            .and_then(HeaderValue::as_str),
        Some("SUBTRACT")
    );
    assert_eq!(
        output_headers
            .header("BGMODEL")
            .and_then(HeaderValue::as_str),
        Some("POLYNOMIAL")
    );
    assert_eq!(output_headers.header_f64("BGSTR"), Some(1.0));
    assert_eq!(output_headers.header_f64("CRVAL1"), Some(180.0));
    assert!(model.is_file());
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(diagnostics).unwrap()).unwrap();
    assert!(report["diagnostics"]["accepted_samples"].as_u64().unwrap() > 10);
    assert_eq!(
        report["diagnostics"]["model_selection"]["selected"],
        "polynomial_1"
    );
    assert_eq!(
        report["diagnostics"]["model_selection"]["candidates"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn background_cli_refuses_to_overwrite_its_input() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("gradient.fits");
    let values = vec![0.2_f32; 32 * 32];
    write_f32_image(&input, 32, 32, F32ImageData::Mono(&values), &[]).unwrap();
    let original = std::fs::read(&input).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .args([
            "background",
            input.to_str().unwrap(),
            "--output",
            input.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("same file"));
    assert_eq!(std::fs::read(input).unwrap(), original);
}

#[test]
fn background_cli_rejects_an_undebayered_cfa() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("raw-cfa.fits");
    let output = directory.path().join("incorrect.fits");
    let values = vec![0.2_f32; 32 * 32];
    let headers = [WriteHeaderCard::new(
        "BAYERPAT",
        HeaderValue::String("RGGB".into()),
    )];
    write_f32_image(&input, 32, 32, F32ImageData::Mono(&values), &headers).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .args([
            "background",
            input.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("raw Bayer subchannels"));
    assert!(!output.exists());
}

const WIDTH: usize = 384;
const HEIGHT: usize = 288;

fn sky(x: usize, y: usize) -> f32 {
    0.1 + 0.024 * (x as f32 * 0.046).sin() * (y as f32 * 0.064).cos()
}

/// All panels have the same tangent point. A cropped panel's CRPIX
/// shifts left by the offset of the crop in the target.
fn panel(path: &std::path::Path, left: usize, width: usize, filter: &str, offset: f32) {
    use seiza_stacking::{LinearImage, write_linear_image_fits_f32};
    let values = (0..width * HEIGHT)
        .map(|i| sky(i % width + left, i / width) + offset)
        .collect();
    let image = LinearImage::new(width, HEIGHT, 1, values).unwrap();
    let headers = [
        (
            "CRPIX1",
            HeaderValue::Float((WIDTH as f64 + 1.0) / 2.0 - left as f64),
        ),
        ("CRPIX2", HeaderValue::Float((HEIGHT as f64 + 1.0) / 2.0)),
        ("CRVAL1", HeaderValue::Float(313.1)),
        ("CRVAL2", HeaderValue::Float(43.9)),
        ("CTYPE1", HeaderValue::String("RA---TAN".into())),
        ("CTYPE2", HeaderValue::String("DEC--TAN".into())),
        ("CD1_1", HeaderValue::Float(-0.00035)),
        ("CD1_2", HeaderValue::Float(0.0)),
        ("CD2_1", HeaderValue::Float(0.0)),
        ("CD2_2", HeaderValue::Float(0.00035)),
        ("FILTER", HeaderValue::String(filter.into())),
        ("BUNIT", HeaderValue::String("Jy".into())),
    ]
    .map(|(k, v)| WriteHeaderCard::new(k, v));
    write_linear_image_fits_f32(path, &image, &[], &headers).unwrap();
}

fn run_background(dir: &std::path::Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_seiza"))
        .current_dir(dir)
        .args(["background", "target.fits", "--output", "corrected.fits"])
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn reprojects_and_matches_overlapping_panels_before_wavelet_fitting() {
    use seiza_stacking::FitsFrame;
    let directory = tempfile::tempdir().unwrap();
    let dir = directory.path();
    panel(&dir.join("target.fits"), 0, WIDTH, "Ha", 0.4);
    panel(&dir.join("left.fits"), 0, 256, "Ha", 0.0);
    panel(&dir.join("right.xisf"), 128, 256, "Ha", 0.035);
    let result = run_background(
        dir,
        &[
            "--model",
            "wavelet",
            "--reference",
            "left.fits",
            "--reference",
            "right.xisf",
            "--reproject-reference",
            "--reference-output",
            "survey.fits",
            "--model-output",
            "model.fits",
            "--diagnostics",
            "fit.json",
            "--reference-scale",
            "1.0",
        ],
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let survey = FitsFrame::open(dir.join("survey.fits")).unwrap();
    let corrected = FitsFrame::open(dir.join("corrected.fits")).unwrap();
    let card = |image: &FitsFrame, key: &str| {
        image
            .headers
            .iter()
            .find(|(k, _)| k == key)
            .unwrap()
            .1
            .clone()
    };
    assert_eq!(card(&survey, "BGNREF"), HeaderValue::Integer(2));
    assert_eq!(card(&survey, "BGREPROJ"), HeaderValue::Logical(true));
    assert_eq!(card(&survey, "BUNIT").as_str(), Some("Jy"));
    assert_eq!(card(&survey, "CRPIX1").as_f64(), Some(192.5));
    assert_eq!(card(&corrected, "BGREF").as_str(), Some("WAVELET"));
    assert!(card(&corrected, "BGCOVER").as_f64().unwrap() > 0.8);
    assert_eq!((survey.image.width, survey.image.height), (WIDTH, HEIGHT));
    // The sky includes a sinusoid across the join. Only an arbitrary
    // constant may remain after matching the panels' different zero points.
    let anchor = survey.image.data[100 * WIDTH + 32] - sky(32, 100);
    assert!((card(&survey, "BGO0011").as_f64().unwrap() - 0.0175).abs() < 1e-5);
    assert!((card(&survey, "BGO0021").as_f64().unwrap() + 0.0175).abs() < 1e-5);
    for x in [24, 124, 180, 240, 260, 350] {
        let i = 100 * WIDTH + x;
        let delta = survey.image.data[i] - sky(x, 100) - anchor;
        assert!(
            delta.abs() < 0.0003,
            "at {x} the panel left a step of {delta}"
        );
        assert!((corrected.image.data[i] - sky(x, 100) - 0.4).abs() < 0.0003);
    }
    let fit: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("fit.json")).unwrap()).unwrap();
    assert_eq!(fit["diagnostics"]["matching"]["mode"], "subtract");
    assert_eq!(fit["diagnostics"]["reference_scale"][0], 1.0);
    assert!(dir.join("model.fits").is_file());
}

#[test]
fn the_mask_protects_unmatched_light_and_still_corrects_the_gradient_beneath_it() {
    use seiza_stacking::{FitsFrame, LinearImage, write_linear_image_fits_f32};
    let directory = tempfile::tempdir().unwrap();
    let dir = directory.path();
    panel(&dir.join("ref.fits"), 0, WIDTH, "Ha", 0.);
    let mut target = Vec::new();
    let mut mask = Vec::new();
    let mut expected = Vec::new();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let protect = (144..240).contains(&x) && (84..204).contains(&y);
            let value = sky(x, y) + if protect { 0.3 } else { 0.0 };
            mask.push(if protect { 1.0 } else { 0.0 });
            target.push(value + 0.1 * x as f32 / WIDTH as f32);
            expected.push(value);
        }
    }
    for (name, values) in [("target.fits", target), ("mask.fits", mask)] {
        let image = LinearImage::new(WIDTH, HEIGHT, 1, values).unwrap();
        write_linear_image_fits_f32(dir.join(name), &image, &[], &[]).unwrap();
    }
    let args = [
        "--model",
        "wavelet",
        "--reference",
        "ref.fits",
        "--reference-scale",
        "1",
        "--mask",
        "mask.fits",
        "--diagnostics",
        "fit.json",
    ];
    let result = run_background(dir, &args);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("fit.json")).unwrap()).unwrap();
    let coverage = report["diagnostics"]["matching"]["coverage"]
        .as_f64()
        .unwrap();
    assert!((0.7..0.9).contains(&coverage));
    let image = FitsFrame::open(dir.join("corrected.fits")).unwrap().image;
    let level = image.data[0] - expected[0];
    assert!(
        image
            .data
            .iter()
            .zip(expected)
            .all(|(actual, sky)| (actual - sky - level).abs() < 0.001)
    );
    panel(&dir.join("short.fits"), 0, WIDTH - 5, "Ha", 0.);
    let result = run_background(dir, &["--mask", "short.fits"]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("mask must be mono"));
}

#[test]
fn catalog_and_hand_masks_share_the_target_grid_without_reprojecting_a_registered_reference() {
    use seiza::objects::{ObjectCatalog, ObjectKind, ObjectMetadata, SkyObject};
    use seiza_stacking::{FitsFrame, LinearImage, write_linear_image_fits_f32};
    let directory = tempfile::tempdir().unwrap();
    let dir = directory.path();
    ObjectCatalog::new(vec![SkyObject {
        kind: ObjectKind::Nebula,
        ra: 313.1,
        dec: 43.9,
        mag: None,
        major_arcmin: Some(2.0),
        minor_arcmin: Some(1.0),
        position_angle_deg: Some(90.),
        name: "Nebula".into(),
        common_name: "Puff".into(),
        metadata: ObjectMetadata {
            id: "test:1".into(),
            ..Default::default()
        },
    }])
    .write_to(&dir.join("objects.bin"))
    .unwrap();
    panel(&dir.join("target.fits"), 0, WIDTH, "Ha", 0.4);
    let pixels = (0..WIDTH * HEIGHT)
        .map(|i| sky(i % WIDTH, i / WIDTH))
        .collect();
    let mut manual = vec![0.; WIDTH * HEIGHT];
    manual[0] = f32::NAN;
    let center = HEIGHT / 2 * WIDTH + WIDTH / 2;
    manual[center] = 1.;
    for (name, data) in [("manual.fits", manual), ("registered.fits", pixels)] {
        let image = LinearImage::new(WIDTH, HEIGHT, 1, data).unwrap();
        write_linear_image_fits_f32(dir.join(name), &image, &[], &[]).unwrap();
    }
    for (bad_args, message) in [
        (
            &["--protect-catalog", ".", "--protect-object", "absent"][..],
            "no catalog object",
        ),
        (
            &["--protect-catalog", ".", "--mask-output", "objects.bin"][..],
            "same file",
        ),
        (&["--protect-padding", "2"][..], "requires"),
        (&["--mask-output", "output.fits"][..], "requires"),
        (
            &[
                "--protect-catalog",
                ".",
                "--protect-object",
                "Puff",
                "--protect-padding",
                "400",
            ][..],
            "whole image",
        ),
    ] {
        let result = run_background(dir, bad_args);
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(
            !result.status.success() && error.contains(message),
            "{error}"
        );
        assert!(!dir.join("corrected.fits").exists());
    }
    let auto = run_background(dir, &["--protect-catalog", "."]);
    let warning = String::from_utf8_lossy(&auto.stderr);
    assert!(
        auto.status.success() && warning.contains("protected no pixels"),
        "{warning}"
    );
    let result = run_background(
        dir,
        &[
            "--model",
            "wavelet",
            "--reference",
            "registered.fits",
            "--reference-scale",
            "1",
            "--protect-catalog",
            ".",
            "--protect-object",
            "Puff",
            "--protect-object",
            "test:1",
            "--protect-padding",
            "2",
            "--mask",
            "manual.fits",
            "--mask-output",
            "effective.fits",
            "--diagnostics",
            "fit.json",
        ],
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let mask = FitsFrame::open(dir.join("effective.fits")).unwrap();
    let pixels = &mask.image.data;
    assert_eq!(pixels[0], 1.);
    assert_eq!(pixels[1], 0.);
    assert_eq!(pixels[center], 1.);
    assert_eq!(pixels[center + 49], 1.);
    assert_eq!(pixels[center + 50], 0.);
    assert_eq!(pixels[center + 30 * WIDTH], 0.);
    let count = pixels.iter().filter(|v| **v == 1.).count();
    let fit: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("fit.json")).unwrap()).unwrap();
    let catalog = &fit["catalog"];
    assert_eq!(catalog["pixels"], count - 1);
    assert_eq!(catalog["excluded"], count);
    assert_eq!(catalog["padding"], 2);
    assert_eq!(catalog["extents"], serde_json::json!(["test:1"]));
    let corrected = FitsFrame::open(dir.join("corrected.fits")).unwrap();
    for frame in [&mask, &corrected] {
        let card = |name| {
            frame
                .headers
                .iter()
                .find(|(k, _)| k == name)
                .unwrap()
                .1
                .clone()
        };
        assert_eq!(card("CRPIX1").as_f64(), Some(192.5));
        assert_eq!(card("BGREPROJ"), HeaderValue::Logical(false));
        assert_eq!(card("BGEXTENT"), HeaderValue::Integer(1));
        assert_eq!(card("BGMASKPX"), HeaderValue::Integer(count as i64));
    }
}

#[test]
fn illumination_defaults_to_division_and_refuses_subtraction() {
    let directory = tempfile::tempdir().unwrap();
    let dir = directory.path();
    panel(&dir.join("target.fits"), 0, WIDTH, "Ha", 0.4);
    panel(&dir.join("ref.fits"), 0, WIDTH, "Ha", 0.0);
    let args = ["--model", "illumination", "--reference", "ref.fits"];
    let result = run_background(dir, &args);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let image = seiza_stacking::FitsFrame::open(dir.join("corrected.fits")).unwrap();
    assert!(
        image
            .headers
            .iter()
            .any(|(k, v)| k == "SEIZABG" && v.as_str() == Some("DIVIDE"))
    );
    let wrong = run_background(dir, &[&args[..], &["--mode", "subtract"]].concat());
    assert!(!wrong.status.success());
    assert!(String::from_utf8_lossy(&wrong.stderr).contains("divide"));
}

#[test]
fn reference_validation_precedes_writing_any_image() {
    use seiza_stacking::{LinearImage, write_linear_image_fits_f32};
    let directory = tempfile::tempdir().unwrap();
    let dir = directory.path();
    panel(&dir.join("target.fits"), 0, WIDTH, "Ha", 0.4);
    panel(&dir.join("ref.fits"), 0, WIDTH, "Ha", 0.0);
    panel(&dir.join("wrong.fits"), 0, WIDTH, "OIII", 0.0);
    let blank = LinearImage::new(WIDTH, HEIGHT, 1, vec![0.0; WIDTH * HEIGHT]).unwrap();
    write_linear_image_fits_f32(dir.join("unsolved.fits"), &blank, &[], &[]).unwrap();
    write_linear_image_fits_f32(
        dir.join("cfa.fits"),
        &blank,
        &[],
        &[WriteHeaderCard::new(
            "BAYERPAT",
            HeaderValue::String("RGGB".into()),
        )],
    )
    .unwrap();
    let previous = std::fs::read(dir.join("ref.fits")).unwrap();
    std::fs::hard_link(dir.join("ref.fits"), dir.join("alias.fits")).unwrap();
    for (opts, expected) in [
        (
            vec![
                "--reference",
                "ref.fits",
                "--reference-output",
                "alias.fits",
            ],
            "same file",
        ),
        (
            vec!["--reference", "ref.fits", "--reference", "wrong.fits"],
            "passband",
        ),
        (
            vec!["--reference", "unsolved.fits", "--reproject-reference"],
            "plate-solve",
        ),
        (vec!["--reference", "cfa.fits"], "Bayer reference"),
        (
            vec!["--reference", "ref.fits", "--mode", "divide"],
            "subtract",
        ),
        (
            vec!["--reference", "ref.fits", "--reference-scale", "0.1,0.2"],
            "multipliers",
        ),
    ] {
        let result = run_background(dir, &[&["--model", "wavelet"][..], &opts].concat());
        assert!(!result.status.success(), "{opts:?}");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains(expected), "{opts:?} gave {stderr}");
        assert!(!dir.join("corrected.fits").exists());
    }
    assert_eq!(std::fs::read(dir.join("ref.fits")).unwrap(), previous);
}

#[test]
fn a_saved_survey_keeps_its_credit_and_cannot_be_mixed_across_lines() {
    use seiza_stacking::{FitsFrame, LinearImage, write_linear_image_fits_f32};
    let directory = tempfile::tempdir().unwrap();
    let dir = directory.path();
    panel(&dir.join("target.fits"), 0, WIDTH, "Ha", 0.4);
    let pixels = (0..WIDTH * HEIGHT)
        .map(|i| sky(i % WIDTH, i / WIDTH))
        .collect();
    let image = LinearImage::new(WIDTH, HEIGHT, 1, pixels).unwrap();
    let notice = "Example observer and survey. This credit spans more than a single FITS card.";
    for line in ["halpha", "oiii"] {
        let headers = [
            WriteHeaderCard::new("BGHIPS", HeaderValue::String(format!("test/P/{line}"))),
            WriteHeaderCard::new("CPYRIGHT", HeaderValue::String(notice.into())),
        ];
        write_linear_image_fits_f32(dir.join(format!("{line}.fits")), &image, &[], &headers)
            .unwrap();
    }
    let result = run_background(
        dir,
        &[
            "--model",
            "wavelet",
            "--reference",
            "halpha.fits",
            "--reference-output",
            "saved.fits",
        ],
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let saved = FitsFrame::open(dir.join("saved.fits")).unwrap();
    for (name, value) in [("BGHIPS", "test/P/halpha"), ("CPYRIGHT", notice)] {
        assert!(
            saved
                .headers
                .iter()
                .any(|(key, v)| key == name && v.as_str() == Some(value))
        );
    }
    panel(&dir.join("local.fits"), 0, WIDTH, "Ha", 0.);
    for (second, message) in [
        ("oiii.fits", "BGHIPS"),
        ("local.fits", "same survey product"),
    ] {
        let result = run_background(
            dir,
            &[
                "--model",
                "wavelet",
                "--reference",
                "saved.fits",
                "--reference",
                second,
            ],
        );
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains(message));
    }
}

#[test]
fn survey_prefetch_and_offline_background_use_the_same_validated_cache() {
    use seiza_background::survey::MDW_INDEX;
    use seiza_stacking::{LinearImage, write_linear_image_fits_f32};
    let directory = tempfile::tempdir().unwrap();
    let dir = directory.path();
    panel(&dir.join("target.fits"), 0, WIDTH, "Ha", 0.4);
    let file = "calibrated_hlsp_MDW_DMO-OBT_stack4k_0100-Mean-HAlpha_DR1-V2.1_img.fits";
    let index = format!(
        "Field,RA(hours),DEC(degrees),Calibrated\n0100,20.8733333333,43.9,downloads2/0100/{file}\n"
    );
    let cache = dir.join("cache");
    std::fs::create_dir(&cache).unwrap();
    std::fs::write(cache.join(MDW_INDEX), index).unwrap();
    let prefetch = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_seiza"))
            .current_dir(dir)
            .args([
                "download-data",
                "survey",
                "--survey",
                "mdw",
                "--survey-cache",
                "cache",
                "target.fits",
            ])
            .args(args)
            .output()
            .unwrap()
    };
    let plan = prefetch(&["--plan", "--offline", "target.fits"]);
    assert!(
        plan.status.success(),
        "{}",
        String::from_utf8_lossy(&plan.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&plan.stdout).lines().count(), 2);
    for line in String::from_utf8_lossy(&plan.stdout).lines() {
        let row: serde_json::Value = serde_json::from_str(line).unwrap();
        assert_eq!(row["fields"][0]["field"], "0100");
        assert_eq!(row["fields"][0]["cached"], false);
    }
    // One broken exposure in the middle should not drop later targets.
    // The exit code must still tell a batch job that the plan is incomplete.
    panel(&dir.join("outside.fits"), 10000, WIDTH, "Ha", 0.4);
    let partial = prefetch(&[
        "--plan",
        "--offline",
        "missing.fits",
        "outside.fits",
        "target.fits",
    ]);
    assert!(!partial.status.success());
    let warnings = String::from_utf8_lossy(&partial.stderr);
    assert!(warnings.contains("missing.fits"));
    assert!(warnings.contains("outside.fits: no mdw coverage"));
    assert!(warnings.contains("completed 2 of 4 survey targets"));
    assert_eq!(String::from_utf8_lossy(&partial.stdout).lines().count(), 2);
    let opts = [
        "--survey",
        "mdw",
        "--survey-cache",
        "cache",
        "--offline",
        "--reference-scale",
        "1.0",
    ];
    let missing = run_background(dir, &opts);
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("offline survey cache"));
    assert!(!dir.join("corrected.fits").exists());

    // One synthetic MDW product at the release's actual size and pixel scale.
    let headers = [
        ("CTYPE1", HeaderValue::String("RA---TAN".into())),
        ("CTYPE2", HeaderValue::String("DEC--TAN".into())),
        ("CRVAL1", HeaderValue::Float(313.1)),
        ("CRVAL2", HeaderValue::Float(43.9)),
        ("CRPIX1", HeaderValue::Float(2000.5)),
        ("CRPIX2", HeaderValue::Float(2000.5)),
        ("CDELT1", HeaderValue::Float(-0.000875)),
        ("CDELT2", HeaderValue::Float(0.000875)),
        ("BUNIT", HeaderValue::String("Jy".into())),
        ("FILTER", HeaderValue::String("H-Alpha 656/3".into())),
        ("HLSPID", HeaderValue::String("MDW".into())),
        ("HLSPVER", HeaderValue::String("DR1".into())),
        ("HLSPTARG", HeaderValue::String("0100".into())),
    ]
    .map(|(k, v)| WriteHeaderCard::new(k, v));
    let mut pixels = vec![0.1; 4000 * 4000];
    for y in 1900..2100 {
        for x in 1900..2100 {
            let u = (x as f32 - 1999.5) * 2.5 + (WIDTH - 1) as f32 / 2.0;
            let v = (y as f32 - 1999.5) * 2.5 + (HEIGHT - 1) as f32 / 2.0;
            pixels[y * 4000 + x] += 0.024 * (u * 0.046).sin() * (v * 0.064).cos();
        }
    }
    let image = LinearImage::new(4000, 4000, 1, pixels).unwrap();
    write_linear_image_fits_f32(cache.join(file), &image, &[], &headers).unwrap();
    drop(image);
    // The index and field exist. This registers fingerprints without network access.
    let fetch = prefetch(&[]);
    assert!(
        fetch.status.success(),
        "{}",
        String::from_utf8_lossy(&fetch.stderr)
    );
    let info: serde_json::Value = serde_json::from_slice(&fetch.stdout).unwrap();
    let field = &info["fields"][0];
    assert_eq!(field["cached"], true);
    assert_eq!(field["sha256"].as_str().unwrap().len(), 64);
    for index in [&[][..], &["--mdw-index", "cache/MDW_DR1_web_v2.1.csv"]] {
        let collision = run_background(
            dir,
            &[
                &opts[..],
                index,
                &["--diagnostics", "cache/MDW_DR1_web_v2.1.csv.sha256"],
            ]
            .concat(),
        );
        assert!(!collision.status.success());
        assert!(String::from_utf8_lossy(&collision.stderr).contains("same file"));
    }
    let fit = run_background(dir, &opts);
    assert!(
        fit.status.success(),
        "{}",
        String::from_utf8_lossy(&fit.stderr)
    );
    let output =
        seiza_image_io::read_image(&dir.join("corrected.fits"), &Default::default()).unwrap();
    let card = |key: &str| {
        output
            .header
            .cards
            .iter()
            .find(|(k, _)| k == key)
            .unwrap()
            .1
            .as_str()
            .unwrap()
    };
    assert_eq!(card("BGSURVEY"), "mdw");
    assert_eq!(card("BGID001"), "0100");
    assert_eq!(card("BGCREDIT"), field["credit"]);
    assert_eq!(card("BGTERMS"), field["terms"]);
    assert_eq!(card("BGSHA001"), field["sha256"]);
    assert_eq!(card("BGURL001"), field["url"]);
    assert!(
        output.image.samples.iter().enumerate().all(|(i, &v)| (v
            - sky(i % WIDTH, i / WIDTH)
            - 0.4)
            .abs()
            < 0.001)
    );

    let hash = cache.join(format!("{file}.sha256"));
    std::fs::write(&hash, "0".repeat(64)).unwrap();
    let changed = prefetch(&["--offline", "never-read.fits"]);
    assert!(!changed.status.success());
    assert!(String::from_utf8_lossy(&changed.stderr).contains("checksum mismatch"));
    assert!(!String::from_utf8_lossy(&changed.stderr).contains("never-read.fits"));
    assert_eq!(std::fs::read_to_string(hash).unwrap(), "0".repeat(64));
}
