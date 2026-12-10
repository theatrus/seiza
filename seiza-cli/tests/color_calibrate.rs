use seiza_fits::{F32ImageData, FitsImage, HeaderValue, WriteHeaderCard, write_f32_image};
use std::fmt::Write as _;
use std::process::Command;

/// A camera that records a solar-coloured star at R/G 0.6 and B/G 1.4:
/// calibration should find gains of 1/0.6 and 1/1.4, from a Gaia CSV
/// supplied offline.
#[test]
fn color_calibrate_cli_recovers_channel_gains_from_a_gaia_csv() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("rgb.fits");
    let output = directory.path().join("calibrated.fits");
    let report = directory.path().join("report.json");
    let gaia = directory.path().join("gaia.csv");
    let (width, height) = (1200, 1000);
    let wcs =
        seiza::Wcs::from_center_scale_rotation((56.75, 24.1), (600.0, 500.0), 3.0, 10.0, false);
    let sky = [120.0_f32, 100.0, 90.0];
    let mut data = (0..width * height * 3)
        .map(|index| sky[index % 3] + ((index * 7919) % 13) as f32 * 0.3)
        .collect::<Vec<_>>();
    let mut csv =
        "ra,dec,pmra,pmdec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,ruwe\n".to_owned();
    for index in 0..140 {
        let x = 30.0 + ((index * 7919) % 1140) as f64 + ((index % 7) as f64) * 0.13;
        let y = 30.0 + ((index * 6271) % 940) as f64 + ((index % 5) as f64) * 0.17;
        let bp_rp = 0.1 + ((index * 37) % 160) as f64 / 100.0;
        let g = 9.0 + ((index * 13) % 40) as f64 / 10.0;
        let (ra, dec) = wcs.pixel_to_world(x, y);
        writeln!(
            csv,
            "{ra},{dec},0,0,{g},{},{},1.0",
            g + 0.3,
            g + 0.3 - bp_rp
        )
        .unwrap();
        let flux = 2.0e5 * 10f64.powf(-0.4 * (g - 9.0));
        let delta = bp_rp - 0.82;
        let ratios = [
            0.6 * 10f64.powf(0.2 * delta),
            1.0,
            1.4 * 10f64.powf(-0.32 * delta),
        ];
        for py in (y as usize).saturating_sub(10)..(y as usize + 11).min(height) {
            for px in (x as usize).saturating_sub(10)..(x as usize + 11).min(width) {
                let r2 = (px as f64 - x).powi(2) + (py as f64 - y).powi(2);
                let profile = (-r2 / 4.5).exp() / (std::f64::consts::PI * 4.5);
                for (channel, ratio) in ratios.iter().enumerate() {
                    data[(py * width + px) * 3 + channel] += (flux * ratio * profile) as f32;
                }
            }
        }
    }
    std::fs::write(&gaia, csv).unwrap();
    let cards = wcs
        .fits_header_cards()
        .into_iter()
        .map(|(key, value)| {
            let value = match value {
                seiza::FitsCardValue::Text(text) => HeaderValue::String(text.into()),
                seiza::FitsCardValue::Integer(number) => HeaderValue::Integer(i64::from(number)),
                seiza::FitsCardValue::Number(number) => HeaderValue::Float(number),
            };
            WriteHeaderCard::new(&key, value)
        })
        .collect::<Vec<_>>();
    write_f32_image(
        &input,
        width,
        height,
        F32ImageData::RgbInterleaved(&data),
        &cards,
    )
    .unwrap();

    let run = |args: &[&str]| {
        let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    };
    let check_gains = |report: &std::path::Path| {
        let report: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(report).unwrap()).unwrap();
        let gains = report["gains"].as_array().unwrap();
        let gain = |channel: usize| gains[channel].as_f64().unwrap();
        assert!((gain(0) - 1.0 / 0.6).abs() < 0.03, "{gains:?}");
        assert!((gain(2) - 1.0 / 1.4).abs() < 0.02, "{gains:?}");
    };
    run(&[
        "color-calibrate",
        input.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
        "--report",
        report.to_str().unwrap(),
        "--gaia-csv",
        gaia.to_str().unwrap(),
    ]);
    check_gains(&report);

    // The same stars as an offline photometry catalog give the same gains.
    let chunks = directory.path().join("chunks");
    std::fs::create_dir(&chunks).unwrap();
    std::fs::copy(&gaia, chunks.join("gaiaphot-0000.csv")).unwrap();
    let catalog = directory.path().join("stars-gaia-photometry.bin");
    run(&[
        "build-data",
        "gaia-photometry",
        "--input",
        chunks.to_str().unwrap(),
        "--output",
        catalog.to_str().unwrap(),
    ]);
    let offline_report = directory.path().join("offline.json");
    run(&[
        "color-calibrate",
        input.to_str().unwrap(),
        "--output",
        directory.path().join("offline.fits").to_str().unwrap(),
        "--report",
        offline_report.to_str().unwrap(),
        "--gaia-catalog",
        catalog.to_str().unwrap(),
    ]);
    check_gains(&offline_report);
    let written = FitsImage::open(&output).unwrap();
    let header = |key: &str| {
        written
            .headers
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.clone())
    };
    assert_eq!(
        header("COLORCAL").and_then(|value| value.as_str().map(str::to_owned)),
        Some("Gaia DR3 BP-RP".to_owned())
    );
    assert!(
        header("CRVAL1").is_some(),
        "the astrometric solution is kept"
    );

    // With a display image the calibrated colours are stretched, linked.
    let display = directory.path().join("display.png");
    let run_output = |args: &[&str]| {
        let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        String::from_utf8_lossy(&result.stdout).into_owned()
    };
    let stdout = run_output(&[
        "color-calibrate",
        input.to_str().unwrap(),
        "--output",
        directory.path().join("stretched.fits").to_str().unwrap(),
        "--gaia-csv",
        gaia.to_str().unwrap(),
        "--display",
        display.to_str().unwrap(),
        "--stretch",
        r#"{"model": {"type": "auto-mtf", "target_median": 0.25, "shadows_clip": -2.8}, "color_strategy": "linked", "max_analysis_samples": 200000}"#,
    ]);
    assert!(stdout.contains("gains R"), "{stdout}");
    let shown = image::open(&display).unwrap().to_rgb8();
    assert_eq!(shown.dimensions(), (width as u32, height as u32));
    // The sky, calibrated and linked, comes out grey, and its ADU are
    // mapped to the curve's range first, so it is neither black nor white.
    let corner = shown.get_pixel(5, 5);
    assert!(
        corner.0.iter().max().unwrap() - corner.0.iter().min().unwrap() <= 6,
        "{corner:?}"
    );
    assert!((15..=200).contains(&corner.0[1]), "{corner:?}");

    // A spectral calibration into Rec. 2020 records its space in the FITS
    // and the report, and its sRGB display keeps the sky grey.
    let wide = directory.path().join("wide.fits");
    let wide_report = directory.path().join("wide.json");
    let wide_display = directory.path().join("wide.png");
    let stdout = run_output(&[
        "color-calibrate",
        input.to_str().unwrap(),
        "--output",
        wide.to_str().unwrap(),
        "--report",
        wide_report.to_str().unwrap(),
        "--gaia-csv",
        gaia.to_str().unwrap(),
        "--filters",
        "chroma-27041-red,chroma-27042-green,chroma-27043-blue",
        "--sensor",
        "sony-imx571",
        "--space",
        "rec2020",
        "--display",
        wide_display.to_str().unwrap(),
    ]);
    assert!(stdout.contains("into rec2020"), "{stdout}");
    let report: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&wide_report).unwrap()).unwrap();
    assert_eq!(report["space"], "rec2020");
    assert_eq!(report["matrix"].as_array().unwrap().len(), 3);
    let written = FitsImage::open(&wide).unwrap();
    let space = written
        .headers
        .iter()
        .find(|(name, _)| name == "COLORSPC")
        .and_then(|(_, value)| value.as_str().map(str::to_owned));
    assert_eq!(space.as_deref(), Some("rec2020"));
    let corner = *image::open(&wide_display)
        .unwrap()
        .to_rgb8()
        .get_pixel(5, 5);
    assert!(
        corner.0.iter().max().unwrap() - corner.0.iter().min().unwrap() <= 6,
        "{corner:?}"
    );
    // A space is for colours seen as the eye sees them, not narrowband.
    let refused = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .args([
            "color-calibrate",
            input.to_str().unwrap(),
            "--output",
            wide.to_str().unwrap(),
            "--gaia-csv",
            gaia.to_str().unwrap(),
            "--filters",
            "chroma-27009-sii-3nm,chroma-27001-ha-3nm,chroma-27006-oiii-3nm",
            "--sensor",
            "sony-imx571",
            "--lines",
            "671.6,656.28,500.7",
            "--space",
            "rec2020",
        ])
        .output()
        .unwrap();
    assert!(!refused.status.success());

    // Too few stars: the display is still written, and the reason printed.
    let few = directory.path().join("few.csv");
    let rows = std::fs::read_to_string(&gaia).unwrap();
    std::fs::write(&few, rows.lines().take(6).collect::<Vec<_>>().join("\n")).unwrap();
    let uncalibrated = directory.path().join("uncalibrated.png");
    let stdout = run_output(&[
        "color-calibrate",
        input.to_str().unwrap(),
        "--output",
        directory.path().join("uncalibrated.fits").to_str().unwrap(),
        "--gaia-csv",
        few.to_str().unwrap(),
        "--display",
        uncalibrated.to_str().unwrap(),
    ]);
    assert!(stdout.contains("not colour calibrated"), "{stdout}");
    assert!(uncalibrated.is_file());

    // A header without a solution: with --display the image is still
    // stretched, and the report says why it was not calibrated.
    let unsolved = directory.path().join("unsolved.fits");
    write_f32_image(
        &unsolved,
        width,
        height,
        F32ImageData::RgbInterleaved(&data),
        &[],
    )
    .unwrap();
    let skip_report = directory.path().join("skip.json");
    let stdout = run_output(&[
        "color-calibrate",
        unsolved.to_str().unwrap(),
        "--output",
        directory.path().join("unsolved-out.fits").to_str().unwrap(),
        "--report",
        skip_report.to_str().unwrap(),
        "--gaia-csv",
        gaia.to_str().unwrap(),
        "--display",
        directory.path().join("unsolved.png").to_str().unwrap(),
    ]);
    assert!(stdout.contains("not colour calibrated"), "{stdout}");
    let report: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&skip_report).unwrap()).unwrap();
    assert_eq!(report["status"], "skipped");
    assert_eq!(report["reason"], "no_solution");
    assert!(directory.path().join("unsolved.png").is_file());
}
