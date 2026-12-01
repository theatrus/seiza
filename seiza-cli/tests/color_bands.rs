use seiza_fits::{F32ImageData, write_f32_image};
use std::path::Path;
use std::process::Command;

/// A small linear one-shot-color stack: three planes that differ.
fn write_stack(path: &Path) {
    let (width, height) = (16, 12);
    let values: Vec<f32> = (0..width * height * 3)
        .map(|index| 0.05 + (index % 97) as f32 / 400.0)
        .collect();
    write_f32_image(path, width, height, F32ImageData::RgbPlanar(&values), &[]).unwrap();
}

/// The wrong number of outputs is refused before any work: no report and no
/// output is written, for a line separation and for a split into red, green
/// and blue.
#[test]
fn color_bands_checks_the_output_count_before_writing_anything() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("stack.fits");
    write_stack(&input);
    let report = directory.path().join("report.json");
    let only = directory.path().join("only.fits");
    let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .args(["color", "bands", "--input", input.to_str().unwrap()])
        .args(["--lines", "ha,oiii", "--noise", "0.01,0.01,0.01"])
        .args(["--output", only.to_str().unwrap()])
        .args(["--report", report.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!result.status.success());
    let message = String::from_utf8_lossy(&result.stderr);
    assert!(
        message.contains("Supply 2 outputs: one per line"),
        "{message}"
    );
    assert!(!report.exists(), "a report was written");
    assert!(!only.exists(), "an output was written");

    let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .args(["color", "bands", "--input", input.to_str().unwrap()])
        .args(["--output", only.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!result.status.success());
    let message = String::from_utf8_lossy(&result.stderr);
    assert!(
        message.contains("Supply 3 outputs: one per plane"),
        "{message}"
    );
    assert!(!only.exists(), "an output was written");
}

/// With an output per line, the separation writes them and its report.
#[test]
fn color_bands_writes_an_output_per_line_and_the_report() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("stack.fits");
    write_stack(&input);
    let report = directory.path().join("report.json");
    let outputs = [
        directory.path().join("ha.fits"),
        directory.path().join("oiii.fits"),
    ];
    let result = Command::new(env!("CARGO_BIN_EXE_seiza"))
        .args(["color", "bands", "--input", input.to_str().unwrap()])
        .args([
            "--lines",
            "ha,oiii",
            "--noise",
            "0.01,0.01,0.01",
            "--output",
        ])
        .args(outputs.iter().map(|path| path.to_str().unwrap()))
        .args(["--report", report.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(report.exists());
    assert!(outputs.iter().all(|path| path.exists()));
}
