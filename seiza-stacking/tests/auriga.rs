//! Full-resolution regression using the 116-light Auriga H-alpha list.
//! Set SEIZA_AURIGA_LIGHTS to the list and run with --ignored --nocapture.
//! Optionally set SEIZA_AURIGA_OUTPUT to an unused FITS path on a volume
//! with room for the registered footprints. This also exercises background
//! matching on the raw data for comparison, without replacing the original.
use seiza_stacking::{
    BatchStackOptions, CalibrationMasters, Continue, FrameAcceptanceCriteria, FrameDisposition,
    LiveStacker, StackOptions, StackSnapshot, write_processed_image_fits_f32,
};
use std::path::PathBuf;

fn lights() -> Vec<PathBuf> {
    let list = std::env::var_os("SEIZA_AURIGA_LIGHTS").unwrap();
    let paths: Vec<_> = std::fs::read_to_string(list)
        .unwrap()
        .trim_start_matches('\u{feff}')
        .lines()
        .map(PathBuf::from)
        .collect();
    assert_eq!(paths.len(), 116);
    paths
}

#[test]
#[ignore = "requires the Auriga dataset and a large expanded canvas"]
fn auriga_retains_the_lens_fit() {
    let mut inputs = lights();
    let ordered = |paths: &[PathBuf]| {
        seiza_stacking::mosaic_order(paths)
            .unwrap()
            .into_iter()
            .map(|index| paths[index].clone())
            .collect::<Vec<_>>()
    };
    let paths = ordered(&inputs);
    inputs.reverse();
    assert_eq!(ordered(&inputs), paths);
    inputs.sort_by_key(|path| path.file_name().unwrap().len());
    inputs.rotate_left(37);
    assert_eq!(ordered(&inputs), paths);
    // The saved mosaic's CRVAL1/2 identify the last exposure as its anchor.
    assert!(
        paths[0].ends_with("Light_Auriga Ha R1E2_300.0s_Bin1_H_20261213-045439_92.8deg_0003.fit")
    );
    let output = std::env::var_os("SEIZA_AURIGA_OUTPUT").map(PathBuf::from);
    let defects = seiza_stacking::detect_defects(
        &paths,
        &CalibrationMasters::default(),
        &seiza_stacking::DefectDetectionOptions::default(),
    )
    .unwrap();
    eprintln!(
        "{} sites from {} lights",
        defects.pixels().len(),
        defects.frames()
    );
    // The 64 repeated (+1, +5) offsets in R1E1 traced to persistent
    // detector sites. Sample them across the affected tile.
    for (x, y) in [
        (4373, 2007),
        (4300, 2070),
        (3900, 2195),
        (4149, 2314),
        (4066, 2411),
        (3851, 2513),
        (3633, 2574),
        (4055, 2683),
    ] {
        assert!(defects.pixels().contains(&(y * 6248 + x)));
    }
    let mut options = StackOptions {
        defects: Some(defects),
        match_mosaic_backgrounds: output.is_some(),
        ..StackOptions::default()
    };
    options.acceptance.minimum_overlap_fraction =
        FrameAcceptanceCriteria::EXPANDED_MINIMUM_OVERLAP_FRACTION;
    let mut stacker = LiveStacker::with_expanding_reference(
        &paths,
        CalibrationMasters::default(),
        options,
        900_000_000,
        |_, count, width, height| {
            eprintln!("{count} lights, {width} x {height}");
            Continue::Yes
        },
    )
    .unwrap();
    for note in stacker.expansion_planning_notes() {
        eprintln!("{note}");
    }
    let lens = stacker.expanded_lens().expect("lens-corrected canvas");
    eprintln!("{lens:?}");
    assert!(lens.overlap_rms_pixels.unwrap() < 1.0);
    if let Some(path) = &output {
        assert!(!path.exists());
        stacker
            .retain_frames_for_reintegration(path.parent())
            .unwrap();
    }
    let mut residuals = Vec::new();
    for (i, path) in paths.iter().enumerate() {
        match stacker.push_fits(path).unwrap() {
            FrameDisposition::Accepted(d) => {
                residuals.push(d.registration_rms_pixels);
                eprintln!(
                    "{} RMS {:.3}px, order {:?}",
                    i + 1,
                    d.registration_rms_pixels,
                    d.mapping.warp().map(|warp| warp.order())
                );
            }
            FrameDisposition::Rejected(reason) => {
                eprintln!("{} rejected: {reason:?}", path.display())
            }
        }
    }
    residuals.sort_by(f64::total_cmp);
    eprintln!("{} accepted", residuals.len());
    if let Some(path) = output {
        let headers = stacker.reference_headers().to_vec();
        let result = stacker
            .finish_reintegration(&BatchStackOptions::default(), |pass, i, n| {
                if i % 10 == 0 {
                    eprintln!("{pass:?} {i} of {n}");
                }
            })
            .unwrap();
        write_processed_image_fits_f32(path, &result.snapshot.image, &headers, &[]).unwrap();
    }
    assert!(residuals.len() >= 108);
    assert!(residuals[residuals.len() * 95 / 100] < 1.0);
}

// Compare the same patch of sky with and without replay matching. This
// measures abrupt changes at coverage boundaries, not absolute sky levels.
#[test]
#[ignore = "requires the 116-light Auriga list and space for registered frames"]
fn auriga_background_steps() {
    let all = lights();
    let paths = [34, 32, 33, 29, 30, 31, 63, 64, 65, 66, 67, 68].map(|i| all[i].clone());
    let measure = |match_mosaic_backgrounds| {
        let mut options = StackOptions {
            match_mosaic_backgrounds,
            ..StackOptions::default()
        };
        options.acceptance.minimum_overlap_fraction =
            FrameAcceptanceCriteria::EXPANDED_MINIMUM_OVERLAP_FRACTION;
        let mut stacker = LiveStacker::with_expanding_reference(
            &paths,
            CalibrationMasters::default(),
            options,
            200_000_000,
            |_, _, _, _| Continue::Yes,
        )
        .unwrap();
        let lens = stacker.expanded_lens().unwrap();
        assert!(lens.overlap_rms_pixels.unwrap() < 1.0);
        stacker.retain_frames_for_reintegration(None).unwrap();
        for path in &paths {
            assert!(matches!(
                stacker.push_fits(path).unwrap(),
                FrameDisposition::Accepted(_)
            ));
        }
        let stack = stacker
            .finish_reintegration(&BatchStackOptions::default(), |_, _, _| {})
            .unwrap();
        let steps = boundary_steps(&stack.snapshot);
        eprintln!(
            "matching {match_mosaic_backgrounds}, median and 95th percentile in ADU {steps:?}"
        );
        steps
    };
    let original = measure(false);
    let matched = measure(true);
    assert!(matched.0 < original.0 && matched.1 < original.1);
}

// Four adjacent 32-pixel squares. Subtract the mean slope on either side
// from the change across the middle. Ignore incomplete squares and require
// constant median coverage on each side of the step.
fn boundary_steps(stack: &StackSnapshot) -> (f32, f32) {
    let (w, h) = (stack.image.width, stack.image.height);
    let mut steps = Vec::new();
    let mut values = Vec::with_capacity(1024);
    let mut counts = Vec::with_capacity(1024);
    for (width, height, dx, dy) in [(w, h, 1, w), (h, w, w, 1)] {
        for y in (0..height - 32).step_by(32) {
            let mut row = Vec::new();
            for x in (0..width - 32).step_by(32) {
                values.clear();
                counts.clear();
                for j in y..y + 32 {
                    for i in x..x + 32 {
                        let p = j * dy + i * dx;
                        if stack.image.data[p].is_finite() {
                            values.push(stack.image.data[p]);
                            counts.push(stack.coverage[p]);
                        }
                    }
                }
                row.push(if values.len() == 1024 {
                    (
                        *values.select_nth_unstable_by(512, f32::total_cmp).1,
                        *counts.select_nth_unstable(512).1,
                    )
                } else {
                    (f32::NAN, 0)
                });
            }
            for cells in row.windows(4) {
                let &[(a, i), (b, j), (c, k), (d, l)] = cells else {
                    unreachable!()
                };
                if i > 0 && k > 0 && i == j && k == l && j != k {
                    steps.push(((c - b) - 0.5 * ((b - a) + (d - c))).abs());
                }
            }
        }
    }
    assert!(steps.len() > 1000);
    steps.sort_by(f32::total_cmp);
    (steps[steps.len() / 2], steps[steps.len() * 95 / 100])
}
