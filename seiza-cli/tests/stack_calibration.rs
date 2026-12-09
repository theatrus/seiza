use seiza_fits::{F32ImageData, HeaderValue, WriteHeaderCard, write_f32_image};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const WIDTH: usize = 128;
const HEIGHT: usize = 128;

/// The textured sky under every star field.
fn sky() -> Vec<f32> {
    (0..WIDTH * HEIGHT)
        .map(|index| 0.01 + ((index * 37 + index / WIDTH * 19) % 29) as f32 * 1.0e-4)
        .collect()
}

fn star_field(shift_x: usize, shift_y: usize) -> Vec<f32> {
    let mut values = sky();
    let stars = [
        (18, 17),
        (43, 22),
        (77, 16),
        (108, 31),
        (29, 53),
        (61, 67),
        (96, 58),
        (19, 91),
        (55, 103),
        (88, 94),
        (111, 110),
    ];
    for (index, (x, y)) in stars.into_iter().enumerate() {
        let (x, y) = (x + shift_x, y + shift_y);
        let peak = 5.0 + index as f32 * 0.7;
        for (dx, dy, weight) in [
            (0, 0, 1.0),
            (-1, 0, 0.45),
            (1, 0, 0.45),
            (0, -1, 0.45),
            (0, 1, 0.45),
        ] {
            let sample_x = x.checked_add_signed(dx).unwrap();
            let sample_y = y.checked_add_signed(dy).unwrap();
            values[sample_y * WIDTH + sample_x] += peak * weight;
        }
    }
    values
}

fn sensor_cards(temperature: Option<f64>) -> Vec<WriteHeaderCard> {
    let mut cards = vec![
        WriteHeaderCard::new("EXPTIME", HeaderValue::Float(60.0)),
        WriteHeaderCard::new("GAIN", HeaderValue::Integer(100)),
    ];
    if let Some(temperature) = temperature {
        cards.push(WriteHeaderCard::new(
            "CCD-TEMP",
            HeaderValue::Float(temperature),
        ));
        cards.push(WriteHeaderCard::new(
            "SET-TEMP",
            HeaderValue::Float(temperature),
        ));
    }
    cards
}

/// Two cooled lights at -10C, a few pixels apart.
fn write_lights(directory: &Path) -> Vec<PathBuf> {
    [(0, 0), (3, 2)]
        .into_iter()
        .enumerate()
        .map(|(index, (shift_x, shift_y))| {
            let path = directory.join(format!("light-{index}.fits"));
            let mut cards = sensor_cards(Some(-10.0));
            cards.push(WriteHeaderCard::new(
                "IMAGETYP",
                HeaderValue::String("LIGHT".into()),
            ));
            write_f32_image(
                &path,
                WIDTH,
                HEIGHT,
                F32ImageData::Mono(&star_field(shift_x, shift_y)),
                &cards,
            )
            .unwrap();
            path
        })
        .collect()
}

fn write_master_dark(path: &Path, temperature: Option<f64>) {
    let mut cards = sensor_cards(temperature);
    cards.push(WriteHeaderCard::new(
        "SEIZAMST",
        HeaderValue::String("DARK".into()),
    ));
    write_f32_image(
        path,
        WIDTH,
        HEIGHT,
        F32ImageData::Mono(&vec![1.0e-3; WIDTH * HEIGHT]),
        &cards,
    )
    .unwrap();
}

fn stack(lights: &[PathBuf], dark: &Path, output: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_seiza"))
        .arg("stack")
        .args(lights)
        .arg("--dark")
        .arg(dark)
        .args(["--reference", "first", "--output"])
        .arg(output)
        .output()
        .unwrap()
}

#[test]
fn flat_gain_offset_mismatch_requires_opt_in_and_dark_subtraction() {
    let directory = tempfile::tempdir().unwrap();
    let lights: Vec<_> = [(0, 0), (3, 2)]
        .into_iter()
        .enumerate()
        .map(|(index, (x, y))| {
            let path = directory.path().join(format!("light-{index}.fits"));
            let mut headers = sensor_cards(Some(-10.0));
            headers.push(WriteHeaderCard::new("OFFSET", HeaderValue::Integer(80)));
            seiza_image_io::save_f32(
                &path,
                WIDTH,
                HEIGHT,
                F32ImageData::Mono(&star_field(x, y)),
                &seiza_image_io::SaveOptions {
                    headers: &headers,
                    ..Default::default()
                },
            )
            .unwrap();
            path
        })
        .collect();
    let flat = directory.path().join("flat.fits");
    let output = directory.path().join("stack.fits");
    let report = directory.path().join("stack.json");
    for dark_subtracted in [false, true] {
        seiza_image_io::save_f32(
            &flat,
            WIDTH,
            HEIGHT,
            F32ImageData::Mono(&vec![1.0; WIDTH * HEIGHT]),
            &seiza_image_io::SaveOptions {
                headers: &[
                    WriteHeaderCard::new("SEIZAMST", HeaderValue::String("FLAT".into())),
                    WriteHeaderCard::new("GAIN", HeaderValue::Integer(0)),
                    WriteHeaderCard::new("OFFSET", HeaderValue::Integer(0)),
                    WriteHeaderCard::new("DARKSUB", HeaderValue::Logical(dark_subtracted)),
                ],
                ..Default::default()
            },
        )
        .unwrap();
        for allow in [false, true] {
            let mut command = Command::new(env!("CARGO_BIN_EXE_seiza"));
            command
                .arg("stack")
                .args(&lights)
                .arg("--flat")
                .arg(&flat)
                .args(["--reference", "first", "--defects", "off", "--output"])
                .arg(&output)
                .arg("--report")
                .arg(&report);
            if allow {
                command.arg("--allow-flat-gain-offset-mismatch");
            }
            let result = command.output().unwrap();
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert_eq!(
                result.status.success(),
                allow && dark_subtracted,
                "allow={allow}, DARKSUB={dark_subtracted}: {stderr}"
            );
            if result.status.success() {
                let report: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap();
                assert_eq!(report["accepted_frames"], 2);
            } else {
                assert!(stderr.contains("gain"), "{stderr}");
                assert!(!stderr.contains("unexpected argument"), "{stderr}");
            }
        }
    }
}

/// Issue #391: lights from a manual rotator record its real angle, and the
/// flats, taken with no rotator reading, record N.I.N.A.'s 0 placeholder.
/// The default refuses the flat and suggests `--light-rotation unknown`,
/// which skips the angle check; a measured angle near the flat's passes
/// too, and one far from it is refused without the suggestion.
#[test]
fn a_placeholder_flat_rotation_is_refused_until_the_lights_angle_is_unknown() {
    let directory = tempfile::tempdir().unwrap();
    let write_lights = |prefix: &str| -> Vec<PathBuf> {
        [(0, 0), (3, 2)]
            .into_iter()
            .enumerate()
            .map(|(index, (x, y))| {
                let path = directory.path().join(format!("{prefix}-{index}.fits"));
                let mut headers = sensor_cards(Some(-10.0));
                headers.push(WriteHeaderCard::new("ROTATANG", HeaderValue::Float(269.06)));
                seiza_image_io::save_f32(
                    &path,
                    WIDTH,
                    HEIGHT,
                    F32ImageData::Mono(&star_field(x, y)),
                    &seiza_image_io::SaveOptions {
                        headers: &headers,
                        ..Default::default()
                    },
                )
                .unwrap();
                path
            })
            .collect()
    };
    let lights = write_lights("light");
    let flat = directory.path().join("flat.fits");
    seiza_image_io::save_f32(
        &flat,
        WIDTH,
        HEIGHT,
        F32ImageData::Mono(&vec![1.0; WIDTH * HEIGHT]),
        &seiza_image_io::SaveOptions {
            headers: &[
                WriteHeaderCard::new("SEIZAMST", HeaderValue::String("FLAT".into())),
                WriteHeaderCard::new("GAIN", HeaderValue::Integer(100)),
                WriteHeaderCard::new("ROTATOR", HeaderValue::Float(0.0)),
            ],
            ..Default::default()
        },
    )
    .unwrap();
    let output = directory.path().join("stack.fits");
    let report = directory.path().join("stack.json");
    let hint = "--light-rotation unknown";
    for light_rotation in [
        None,
        Some("recorded"),
        Some("unknown"),
        Some("0.5"),
        Some("-0.5"),
        Some("90"),
    ] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_seiza"));
        command
            .arg("stack")
            .args(&lights)
            .arg("--flat")
            .arg(&flat)
            .args(["--reference", "first", "--defects", "off", "--output"])
            .arg(&output)
            .arg("--report")
            .arg(&report);
        if let Some(value) = light_rotation {
            // As two arguments: a negative angle must not need `=`.
            command.args(["--light-rotation", value]);
        }
        let result = command.output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        let accepted = matches!(light_rotation, Some("unknown" | "0.5" | "-0.5"));
        assert_eq!(
            result.status.success(),
            accepted,
            "{light_rotation:?}: {stderr}"
        );
        if accepted {
            let report: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap();
            assert_eq!(report["accepted_frames"], 2);
            // The report records the angle the lights were compared at.
            let expected = match light_rotation {
                Some("unknown") => serde_json::json!({"basis": "unknown"}),
                Some(degrees) => serde_json::json!({
                    "basis": "measured",
                    "degrees": degrees.parse::<f64>().unwrap(),
                }),
                None => unreachable!(),
            };
            assert_eq!(report["calibration"]["light_rotation"], expected);
        } else {
            assert!(stderr.contains("rotation"), "{stderr}");
            // A measured angle is the user's own; it gets no suggestion.
            assert_eq!(
                stderr.contains(hint),
                light_rotation != Some("90"),
                "{light_rotation:?}: {stderr}"
            );
        }
    }

    // The flats of --joint-canvas groups are compared the same way, and the
    // option needs no --flat there.
    let groups = directory.path().join("groups.json");
    std::fs::write(
        &groups,
        serde_json::to_vec(&serde_json::json!([
            {"paths": write_lights("group"), "flat": &flat},
        ]))
        .unwrap(),
    )
    .unwrap();
    for light_rotation in [None, Some("unknown")] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_seiza"));
        command
            .arg("stack")
            .args(&lights)
            .arg("--joint-canvas")
            .arg(&groups)
            .args(["--defects", "off", "--output"])
            .arg(&output);
        if let Some(value) = light_rotation {
            command.args(["--light-rotation", value]);
        }
        let result = command.output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(
            result.status.success(),
            light_rotation.is_some(),
            "{light_rotation:?}: {stderr}"
        );
        if light_rotation.is_none() {
            assert!(stderr.contains(hint), "{stderr}");
        }
    }

    // A value that is neither recorded, unknown nor an angle is refused, and
    // the option needs a flat to compare against.
    let refused = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .arg("stack")
        .args(&lights)
        .arg("--flat")
        .arg(&flat)
        .args(["--light-rotation", "sideways", "--output"])
        .arg(&output)
        .output()
        .unwrap();
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("recorded, unknown"));
    let no_flat = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .arg("stack")
        .args(&lights)
        .args(["--light-rotation", "unknown", "--output"])
        .arg(&output)
        .output()
        .unwrap();
    assert!(!no_flat.status.success());
    let stderr = String::from_utf8_lossy(&no_flat.stderr);
    assert!(
        stderr.contains("--flat") && stderr.contains("--joint-canvas"),
        "{stderr}"
    );
}

#[test]
fn common_reference_aligns_channels_without_contributing_pixels() {
    let directory = tempfile::tempdir().unwrap();
    let reference = directory.path().join("common.fits");
    let width = WIDTH + 16;
    let height = HEIGHT + 8;
    let mut reference_pixels = vec![100.0; width * height];
    for (y, row) in star_field(5, 4).chunks(WIDTH).enumerate() {
        for (x, value) in row.iter().enumerate() {
            reference_pixels[y * width + x] += value * 2.0;
        }
    }
    write_f32_image(
        &reference,
        width,
        height,
        F32ImageData::Mono(&reference_pixels),
        &[
            WriteHeaderCard::new("CRPIX1", HeaderValue::Float(64.5)),
            WriteHeaderCard::new("CRPIX2", HeaderValue::Float(64.5)),
            WriteHeaderCard::new("CRVAL1", HeaderValue::Float(120.0)),
            WriteHeaderCard::new("CRVAL2", HeaderValue::Float(30.0)),
            WriteHeaderCard::new("CTYPE1", HeaderValue::String("RA---TAN".into())),
            WriteHeaderCard::new("CTYPE2", HeaderValue::String("DEC--TAN".into())),
            WriteHeaderCard::new("CD1_1", HeaderValue::Float(-0.001)),
            WriteHeaderCard::new("CD1_2", HeaderValue::Float(0.0)),
            WriteHeaderCard::new("CD2_1", HeaderValue::Float(0.0)),
            WriteHeaderCard::new("CD2_2", HeaderValue::Float(0.001)),
        ],
    )
    .unwrap();
    for reintegrate in [false, true] {
        for (channel, gain) in [("red", 1.0), ("green", 0.5)] {
            let lights = [(0, 0), (3, 2)]
                .into_iter()
                .enumerate()
                .map(|(i, (x, y))| {
                    let path = directory.path().join(format!("{channel}-{i}.fits"));
                    let pixels = star_field(x, y)
                        .into_iter()
                        // The second light needs real within-channel gain and
                        // background correction; disabling normalization fails.
                        .map(|v| {
                            if i == 0 {
                                v * gain
                            } else {
                                v * gain * 1.5 + 0.2
                            }
                        })
                        .collect::<Vec<_>>();
                    write_f32_image(&path, WIDTH, HEIGHT, F32ImageData::Mono(&pixels), &[])
                        .unwrap();
                    path
                })
                .collect::<Vec<_>>();
            let output = directory
                .path()
                .join(format!("{channel}-{reintegrate}.fits"));
            let report = output.with_extension("json");
            let mut command = Command::new(env!("CARGO_BIN_EXE_seiza"));
            command
                .arg("stack")
                .args(&lights)
                .arg("--reference-image")
                .arg(&reference)
                .args(["--reference", "first", "--rejection", "none"])
                .arg("--output")
                .arg(&output)
                .arg("--report")
                .arg(&report);
            if reintegrate {
                command.arg("--reintegrate");
            }
            let result = command.output().unwrap();
            assert!(
                result.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            );
            let frame = seiza_stacking::FitsFrame::open(&output).unwrap();
            assert_eq!((frame.image.width, frame.image.height), (width, height));
            let peak = frame.image.data[(17 + 4) * width + 18 + 5];
            assert!(
                (peak - 5.01 * gain).abs() < 0.1,
                "{channel}, reintegrate={reintegrate}: {peak}"
            );
            assert!(
                frame.image.data[70 * width + 70] < 0.1,
                "reference background leaked"
            );
            assert!(
                frame
                    .headers
                    .iter()
                    .any(|(key, value)| key == "CRPIX1" && *value == HeaderValue::Float(64.5))
            );
            let report: serde_json::Value =
                serde_json::from_slice(&std::fs::read(report).unwrap()).unwrap();
            assert_eq!(report["accepted_frames"], 2);
            assert_eq!(report["frames"].as_array().unwrap().len(), 2);
            assert_eq!(report["reference_integrated"], false);
            // Only expanded stacks report a canvas.
            assert!(report["configuration"].get("expanded_canvas").is_none());
            assert!(
                report["configuration"]
                    .get("maximum_canvas_samples")
                    .is_none()
            );
            assert_eq!(report["reference"]["path"], reference.display().to_string());
            assert_eq!(
                report["normalization_reference"]["path"],
                lights[0].display().to_string()
            );
            let frames = report["frames"].as_array().unwrap();
            assert!((frames[0]["diagnostics"]["weight"][0].as_f64().unwrap() - 1.0).abs() < 0.01);
            assert!(
                frames[1]["diagnostics"]["normalization_mean_gain"]
                    .as_f64()
                    .unwrap()
                    < 0.9
            );
        }
    }
}

#[test]
fn reference_auto_tries_the_next_light_when_the_best_does_not_align() {
    let directory = tempfile::tempdir().unwrap();
    let reference = directory.path().join("reference.fits");
    write_f32_image(
        &reference,
        WIDTH,
        HEIGHT,
        F32ImageData::Mono(&star_field(5, 4)),
        &[],
    )
    .unwrap();
    let mut lights = write_lights(directory.path());
    // This light's stars stand three times higher above the sky, so it
    // scores best, but it is turned a quarter turn and cannot align.
    let bright = star_field(1, 1)
        .into_iter()
        .zip(sky())
        .map(|(value, sky)| sky + (value - sky) * 3.0)
        .collect::<Vec<_>>();
    let turned = (0..WIDTH * HEIGHT)
        .map(|index| bright[(HEIGHT - 1 - index % WIDTH) * WIDTH + index / WIDTH])
        .collect::<Vec<_>>();
    let turned_path = directory.path().join("turned.fits");
    write_f32_image(
        &turned_path,
        WIDTH,
        HEIGHT,
        F32ImageData::Mono(&turned),
        &[],
    )
    .unwrap();
    lights.insert(1, turned_path.clone());
    let output = directory.path().join("stack.fits");
    let report = directory.path().join("stack.json");
    let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .arg("stack")
        .args(&lights)
        .arg("--reference-image")
        .arg(&reference)
        .arg("--output")
        .arg(&output)
        .arg("--report")
        .arg(&report)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&result.stdout);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{stdout}\n{stderr}");
    assert!(
        stdout.contains(&format!(
            "chose      {} as reference",
            turned_path.display()
        )),
        "{stdout}"
    );
    assert!(
        stderr.contains(&format!(
            "{} does not align to the reference image",
            turned_path.display()
        )),
        "{stderr}"
    );
    assert!(stdout.contains("2 accepted frame(s)"), "{stdout}");
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(report).unwrap()).unwrap();
    // Either other light may come next; it is pushed first.
    let channel = &report["normalization_reference"]["path"];
    assert_ne!(channel, &turned_path.display().to_string());
    let frames = report["frames"].as_array().unwrap();
    assert_eq!(frames.len(), 3);
    assert_eq!(&frames[0]["source"]["path"], channel);
    let turned_frame = frames
        .iter()
        .find(|frame| frame["source"]["path"] == turned_path.display().to_string())
        .unwrap();
    assert_eq!(turned_frame["disposition"], "rejected");

    // Asked for the first light, the stack does not try another.
    let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .arg("stack")
        .arg(&turned_path)
        .args(&lights[..1])
        .arg("--reference-image")
        .arg(&reference)
        .args(["--reference", "first", "--output"])
        .arg(directory.path().join("first.fits"))
        .output()
        .unwrap();
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("could not be aligned to the reference image"),
        "{stderr}"
    );
}

#[test]
fn common_reference_can_also_be_an_explicit_light_once() {
    let directory = tempfile::tempdir().unwrap();
    let lights = write_lights(directory.path());
    for reintegrate in [false, true] {
        let output = directory.path().join(format!("stack-{reintegrate}.fits"));
        let mut command = Command::new(env!("CARGO_BIN_EXE_seiza"));
        command
            .arg("stack")
            .args(&lights)
            .arg("--reference-image")
            .arg(&lights[0])
            .arg("--output")
            .arg(output);
        if reintegrate {
            command.arg("--reintegrate");
        }
        let result = command.output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(String::from_utf8_lossy(&result.stdout).contains("2 accepted frame(s)"));
    }
}

#[test]
fn common_reference_is_not_calibrated_with_the_channel_masters() {
    let directory = tempfile::tempdir().unwrap();
    let lights = write_lights(directory.path());
    let reference = directory.path().join("reference.fits");
    write_f32_image(
        &reference,
        WIDTH,
        HEIGHT,
        F32ImageData::Mono(&star_field(5, 4)),
        &sensor_cards(Some(0.0)),
    )
    .unwrap();
    let dark = directory.path().join("dark.fits");
    write_master_dark(&dark, Some(-10.0));
    for reintegrate in [false, true] {
        let output = directory.path().join(format!("stack-{reintegrate}.fits"));
        let mut command = Command::new(env!("CARGO_BIN_EXE_seiza"));
        command
            .arg("stack")
            .args(&lights)
            .arg("--reference-image")
            .arg(&reference)
            .arg("--dark")
            .arg(&dark)
            .arg("--output")
            .arg(&output);
        if reintegrate {
            command.arg("--reintegrate");
        }
        let result = command.output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(String::from_utf8_lossy(&result.stdout).contains("2 accepted frame(s)"));
    }
    // The same incompatible master must still reject the actual lights.
    write_master_dark(&dark, Some(0.0));
    let output = directory.path().join("rejected.fits");
    let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .arg("stack")
        .args(&lights)
        .arg("--reference-image")
        .arg(&reference)
        .arg("--dark")
        .arg(&dark)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("temperature light=-10C master=0C"));
    assert!(!output.exists());
}

#[test]
fn common_reference_rejects_output_aliases_with_either_channel_selection() {
    let directory = tempfile::tempdir().unwrap();
    let lights = write_lights(directory.path());
    let reference = directory.path().join("reference.fits");
    std::fs::copy(&lights[0], &reference).unwrap();
    let original = std::fs::read(&reference).unwrap();
    for selection in [None, Some("first"), Some("auto")] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_seiza"));
        command
            .arg("stack")
            .args(&lights)
            .arg("--reference-image")
            .arg(&reference)
            .arg("--output")
            .arg(&reference);
        if let Some(selection) = selection {
            command.args(["--reference", selection]);
        }
        let result = command.output().unwrap();
        assert!(!result.status.success());
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains("same file"), "{stderr}");
        assert_eq!(std::fs::read(&reference).unwrap(), original);
    }
}

#[test]
fn a_dark_master_at_the_lights_temperature_calibrates_them() {
    // The master's CCD-TEMP was dropped on load, so every cooled light was
    // refused: "temperature light=-10C, master did not record one".
    let directory = tempfile::tempdir().unwrap();
    let lights = write_lights(directory.path());
    let dark = directory.path().join("master-dark.fits");
    write_master_dark(&dark, Some(-10.0));
    let output = directory.path().join("stack.fits");

    let result = stack(&lights, &dark, &output);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{stderr}");
    assert!(!stderr.contains("temperature"), "{stderr}");
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(stdout.contains("2 accepted frame(s)"), "{stdout}");
    assert!(output.exists());
}

#[test]
fn a_dark_master_at_another_temperature_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    let lights = write_lights(directory.path());
    let dark = directory.path().join("master-dark.fits");
    write_master_dark(&dark, Some(0.0));
    let output = directory.path().join("stack.fits");

    let result = stack(&lights, &dark, &output);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(!result.status.success(), "{stderr}");
    assert!(
        stderr.contains("temperature light=-10C master=0C"),
        "{stderr}"
    );
    assert!(!output.exists());
}

#[test]
fn a_dark_master_without_a_temperature_is_used_with_a_warning() {
    let directory = tempfile::tempdir().unwrap();
    let lights = write_lights(directory.path());
    let dark = directory.path().join("master-dark.fits");
    write_master_dark(&dark, None);
    let output = directory.path().join("stack.fits");

    let result = stack(&lights, &dark, &output);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{stderr}");
    assert!(
        stderr.contains("master dark records no sensor temperature"),
        "{stderr}"
    );
    assert!(output.exists());
}

#[test]
fn completed_reports_preserve_pixels_and_existing_provenance() {
    let directory = tempfile::tempdir().unwrap();
    let lights = write_lights(directory.path());
    for reintegrate in [false, true] {
        let output = directory.path().join(format!("plain-{reintegrate}.fits"));
        let reported = directory
            .path()
            .join(format!("reported-{reintegrate}.fits"));
        let json = directory.path().join(format!("report-{reintegrate}.json"));
        let html = directory.path().join(format!("report-{reintegrate}.html"));
        for path in [&output, &reported] {
            let mut command = Command::new(env!("CARGO_BIN_EXE_seiza"));
            command.arg("stack").args(&lights).arg("--output").arg(path);
            if reintegrate {
                command.arg("--reintegrate");
            }
            if path == &reported {
                command
                    .arg("--report")
                    .arg(&json)
                    .arg("--report-html")
                    .arg(&html);
            }
            let result = command.output().unwrap();
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
        let plain = seiza_stacking::FitsFrame::open(&output).unwrap();
        let with_report = seiza_stacking::FitsFrame::open(&reported).unwrap();
        assert_eq!(plain.image.data, with_report.image.data);
        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(json).unwrap()).unwrap();
        assert_eq!(document["schema_version"], 2);
        assert!(document["output"]["sha256"].is_null());
        assert_eq!(document["report_level"], "cheap");
        assert!(document["frames"].is_array());
        assert_eq!(
            document["post_stack"]["stage"],
            if reintegrate { "batch" } else { "online" }
        );
        assert_eq!(
            document["post_stack"]["accepted_frames"],
            document["accepted_frames"]
        );
        let html = std::fs::read_to_string(html).unwrap();
        assert!(html.contains("Completed stack"));
        assert!(!html.contains("__REPORT_"));
    }
}

#[test]
fn html_report_alone_collects_provenance_and_protects_inputs() {
    let directory = tempfile::tempdir().unwrap();
    let lights = write_lights(directory.path());
    let html = directory.path().join("only.html");
    let output = directory.path().join("only.fits");
    let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .arg("stack")
        .args(&lights)
        .arg("--output")
        .arg(&output)
        .arg("--report-html")
        .arg(&html)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let html = std::fs::read_to_string(html).unwrap();
    let embedded = html
        .split("<script id=\"data\" type=\"application/json\">")
        .nth(1)
        .unwrap()
        .split("</script>")
        .next()
        .unwrap();
    let report: serde_json::Value = serde_json::from_str(embedded).unwrap();
    assert!(report["provenance"]["output"]["sha256"].is_null());
    assert!(report["provenance"]["frames"].is_array());
    let before = std::fs::read(&lights[0]).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .arg("stack")
        .args(&lights)
        .arg("--output")
        .arg(&output)
        .arg("--report-html")
        .arg(&lights[0])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert_eq!(std::fs::read(&lights[0]).unwrap(), before);
}

#[test]
fn report_levels_preserve_pixels_and_validate_destinations() {
    let directory = tempfile::tempdir().unwrap();
    let lights = write_lights(directory.path());
    let mut pixels = None;
    for level in ["none", "cheap", "rich"] {
        let output = directory.path().join(format!("{level}.fits"));
        let json = directory.path().join(format!("{level}.json"));
        let mut command = Command::new(env!("CARGO_BIN_EXE_seiza"));
        command
            .arg("stack")
            .args(&lights)
            .args(["--report-level", level])
            .arg("--output")
            .arg(&output);
        if level != "none" {
            command.arg("--report").arg(&json);
        }
        let result = command.output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let frame = seiza_stacking::FitsFrame::open(&output).unwrap();
        if let Some(expected) = &pixels {
            assert_eq!(&frame.image.data, expected);
        } else {
            pixels = Some(frame.image.data);
        }
        if level == "none" {
            assert!(!json.exists());
            continue;
        }
        let report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(json).unwrap()).unwrap();
        assert_eq!(report["report_level"], level);
        assert_eq!(report["output"]["sha256"].is_string(), level == "rich");
        assert_eq!(report["reference"]["sha256"].is_string(), level == "rich");
        for frame in report["frames"].as_array().unwrap() {
            assert_eq!(frame["source"]["sha256"].is_string(), level == "rich");
        }
        let details = &report["post_stack"]["provenance"]["reporting"];
        assert_eq!(details["level"], level);
        assert_eq!(details["analysis"].is_object(), level == "rich");
        if level == "rich" {
            assert_eq!(
                details["analysis"]["frames"].as_array().unwrap().len(),
                lights.len()
            );
        }
    }
    for (level, destination) in [("none", true), ("cheap", false), ("rich", false)] {
        let output = directory.path().join(format!("invalid-{level}.fits"));
        let mut command = Command::new(env!("CARGO_BIN_EXE_seiza"));
        command
            .arg("stack")
            .args(&lights)
            .args(["--report-level", level])
            .arg("--output")
            .arg(&output);
        if destination {
            command
                .arg("--report")
                .arg(directory.path().join("invalid.json"));
        }
        assert!(!command.output().unwrap().status.success());
        assert!(!output.exists());
    }
}

#[test]
fn a_renamed_telescope_flat_needs_the_opt_in() {
    let directory = tempfile::tempdir().unwrap();
    let lights: Vec<PathBuf> = [(0, 0), (3, 2)]
        .into_iter()
        .enumerate()
        .map(|(index, (x, y))| {
            let path = directory.path().join(format!("light-{index}.fits"));
            let mut headers = sensor_cards(Some(-10.0));
            headers.push(WriteHeaderCard::new(
                "TELESCOP",
                HeaderValue::String("Pleiades 111".into()),
            ));
            headers.push(WriteHeaderCard::new("FOCALLEN", HeaderValue::Float(528.0)));
            write_f32_image(
                &path,
                WIDTH,
                HEIGHT,
                F32ImageData::Mono(&star_field(x, y)),
                &headers,
            )
            .unwrap();
            path
        })
        .collect();
    let flat = directory.path().join("flat.fits");
    write_f32_image(
        &flat,
        WIDTH,
        HEIGHT,
        F32ImageData::Mono(&vec![1.0; WIDTH * HEIGHT]),
        &[
            WriteHeaderCard::new("SEIZAMST", HeaderValue::String("FLAT".into())),
            WriteHeaderCard::new("GAIN", HeaderValue::Integer(100)),
            WriteHeaderCard::new(
                "TELESCOP",
                HeaderValue::String("William?Optics Pleiades?111".into()),
            ),
            WriteHeaderCard::new("FOCALLEN", HeaderValue::Float(528.0)),
        ],
    )
    .unwrap();
    let output = directory.path().join("stack.fits");
    let report = directory.path().join("stack.json");
    for allow in [false, true] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_seiza"));
        command
            .arg("stack")
            .args(&lights)
            .arg("--flat")
            .arg(&flat)
            .args(["--reference", "first", "--defects", "off", "--output"])
            .arg(&output)
            .arg("--report")
            .arg(&report);
        if allow {
            command.arg("--allow-flat-telescope-mismatch");
        }
        let result = command.output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.success(), allow, "{stderr}");
        if allow {
            let report: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap();
            assert_eq!(report["accepted_frames"], 2);
            assert_eq!(report["calibration"]["allow_flat_telescope_mismatch"], true);
        } else {
            assert!(stderr.contains("telescope"), "{stderr}");
        }
    }

    // The option needs a flat to compare against.
    let refused = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .arg("stack")
        .args(&lights)
        .args(["--allow-flat-telescope-mismatch", "--output"])
        .arg(&output)
        .output()
        .unwrap();
    assert!(!refused.status.success());
}

#[test]
fn rotation_and_normalization_gain_limits_reach_the_stack() {
    let directory = tempfile::tempdir().unwrap();
    let lights = write_lights(directory.path());
    let output = directory.path().join("stack.fits");
    let report = directory.path().join("stack.json");
    let run = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_seiza"))
            .arg("stack")
            .args(&lights)
            .args(["--reference", "first", "--defects", "off", "--output"])
            .arg(&output)
            .arg("--report")
            .arg(&report)
            .args(extra)
            .output()
            .unwrap()
    };

    let result = run(&[]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let read = || -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap()
    };
    let configuration = &read()["configuration"];
    assert_eq!(configuration["maximum_rotation_degrees"], 10.0);
    assert_eq!(configuration["minimum_normalization_gain"], 0.25);
    assert_eq!(configuration["maximum_normalization_gain"], 4.0);

    let result = run(&[
        "--max-rotation",
        "180",
        "--min-normalization-gain",
        "0.05",
        "--max-normalization-gain",
        "20",
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let configuration = &read()["configuration"];
    assert_eq!(configuration["maximum_rotation_degrees"], 180.0);
    assert_eq!(
        configuration["minimum_normalization_gain"]
            .as_f64()
            .unwrap() as f32,
        0.05
    );
    assert_eq!(configuration["maximum_normalization_gain"], 20.0);

    // A gain range that excludes 1 rejects every frame but the reference.
    let result = run(&[
        "--min-normalization-gain",
        "2",
        "--max-normalization-gain",
        "3",
    ]);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("normalization gain"), "{stderr}");

    // A light from a camera turned 90 degrees between sessions is refused
    // by default and admitted onto the reference grid at 180.
    let turned = directory.path().join("turned.fits");
    let field = star_field(2, 1);
    let rotated: Vec<f32> = (0..WIDTH * HEIGHT)
        .map(|index| {
            let (x, y) = (index % WIDTH, index / WIDTH);
            field[(WIDTH - 1 - x) * WIDTH + y]
        })
        .collect();
    write_f32_image(
        &turned,
        WIDTH,
        HEIGHT,
        F32ImageData::Mono(&rotated),
        &sensor_cards(Some(-10.0)),
    )
    .unwrap();
    let with_turned = |extra: &[&str]| {
        let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
            .arg("stack")
            .args(&lights)
            .arg(&turned)
            .args(["--reference", "first", "--defects", "off", "--output"])
            .arg(&output)
            .arg("--report")
            .arg(&report)
            .args(extra)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        read()["accepted_frames"].as_u64().unwrap()
    };
    assert_eq!(with_turned(&[]), 2);
    assert_eq!(with_turned(&["--max-rotation", "180"]), 3);

    for refused in [
        &["--max-rotation", "181"][..],
        &["--max-rotation", "-1"],
        &["--min-normalization-gain", "0"],
        &[
            "--min-normalization-gain",
            "2",
            "--max-normalization-gain",
            "1",
        ],
        &["--reference", "expand", "--max-rotation", "90"],
    ] {
        let result = run(refused);
        assert!(!result.status.success(), "{refused:?}");
    }
}

#[test]
fn shared_detector_sky_flag_matches_session_replay_on_both_grids() {
    let dir = tempfile::tempdir().unwrap();
    let lights = write_lights(dir.path());
    let flat = dir.path().join("donor.fits");
    let response: Vec<_> = (0..WIDTH * HEIGHT)
        .map(|i| if i % WIDTH < 32 { 0.5 } else { 1.0 })
        .collect();
    seiza_image_io::save_f32(
        &flat,
        WIDTH,
        HEIGHT,
        F32ImageData::Mono(&response),
        &seiza_image_io::SaveOptions {
            headers: &[WriteHeaderCard::new("FLATNORM", HeaderValue::Logical(true))],
            ..Default::default()
        },
    )
    .unwrap();
    let manifest = dir.path().join("sessions.json");
    std::fs::write(
        &manifest,
        serde_json::json!({
            "sessions": [{"flat": flat, "sky_flat_pedestal_adu": 0.0}], "assignments": [0, 0]
        })
        .to_string(),
    )
    .unwrap();
    for grid in ["auto", "first", "expand"] {
        let mut results = Vec::new();
        for direct in [true, false] {
            let out = dir.path().join(format!("{grid}-{direct}.fits"));
            let report = out.with_extension("json");
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_seiza"));
            cmd.arg("stack")
                .args(&lights)
                .args([
                    "--no-gpu",
                    "--reference",
                    grid,
                    "--reintegrate",
                    "--defects",
                    "on",
                    "--output",
                ])
                .arg(&out)
                .arg("--report")
                .arg(&report);
            if direct {
                cmd.arg("--flat")
                    .arg(&flat)
                    .args(["--sky-flat-pedestal-adu", "0"]);
            } else {
                cmd.arg("--calibration-sessions").arg(&manifest);
            }
            let run = cmd.output().unwrap();
            assert!(
                run.status.success(),
                "{}",
                String::from_utf8_lossy(&run.stderr)
            );
            let doc: serde_json::Value =
                serde_json::from_slice(&std::fs::read(report).unwrap()).unwrap();
            assert_eq!(doc["accepted_frames"], 2);
            assert_eq!(doc["reference_integrated"], grid != "expand");
            let ctx = &doc["post_stack"]["context"];
            for frame in ctx["frames"].as_array().unwrap() {
                assert_eq!(
                    ctx["calibrations"][frame["calibration_index"].as_u64().unwrap() as usize]["sky_flat_pedestal_adu"],
                    0.0
                );
            }
            let pixels = seiza_stacking::FitsFrame::open(out).unwrap().image;
            if grid != "expand" {
                assert_eq!((pixels.width, pixels.height), (WIDTH, HEIGHT));
            }
            results.push(
                pixels
                    .data
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
            );
        }
        assert_eq!(results[0], results[1]);
    }
}

#[test]
fn a_session_masters_hard_link_cannot_be_a_stack_destination() {
    let directory = tempfile::tempdir().unwrap();
    let lights = write_lights(directory.path());
    let dark = directory.path().join("master-dark.fits");
    write_master_dark(&dark, Some(-10.0));
    let original = std::fs::read(&dark).unwrap();
    let manifest = directory.path().join("sessions.json");
    std::fs::write(
        &manifest,
        serde_json::json!({
            "sessions": [{"dark": dark}], "assignments": [0, 0],
        })
        .to_string(),
    )
    .unwrap();
    let preview = directory.path().join("preview.png");
    std::fs::hard_link(&dark, &preview).unwrap();
    let output = directory.path().join("stack.fits");
    let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .arg("stack")
        .args(&lights)
        .args(["--reference", "first", "--calibration-sessions"])
        .arg(manifest)
        .arg("--output")
        .arg(&output)
        .arg("--preview")
        .arg(&preview)
        .output()
        .unwrap();
    assert!(
        !result.status.success(),
        "accepted an output hard-linked to the master"
    );
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("same file"), "{stderr}");
    assert!(!output.exists());
    assert_eq!(std::fs::read(&preview).unwrap(), original);
}
