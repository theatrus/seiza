use super::{Job, Run, cpu};
use seiza_stacking::{
    BatchStackOptions, CalibrationMasters, FitsFrame, Interpolation, LinearImage, MasterFlat,
    ReferenceRegion, Result, integrate_registered_frames_banded, suppress_impulses,
    write_processed_image_fits_f32,
};
use serde::Deserialize;
use std::cmp::Ordering;
use std::{fs, path::Path};

#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Matched,
    Missing,
    Sky,
    Divide,
}

#[derive(Deserialize)]
pub(super) struct Arm {
    panels: Vec<Mode>,
    donor: usize,
    #[serde(default)]
    narrow_overlap: bool,
}

fn median(data: &mut [f32]) -> f32 {
    let mid = data.len() / 2;
    *data
        .select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap_or(Ordering::Greater))
        .1
}

// A low-frequency response for the additive sky model. Full flat division uses
// Seiza's calibrated master directly, including its pixel-scale response.
fn illumination(flat: &LinearImage) -> LinearImage {
    let (w, h) = (flat.width, flat.height);
    let (gw, gh) = (w.div_ceil(32), h.div_ceil(32));
    let mut grid = vec![0.; gw * gh];
    let mut cell = Vec::with_capacity(1024);
    for gy in 0..gh {
        for gx in 0..gw {
            cell.clear();
            for y in gy * 32..((gy + 1) * 32).min(h) {
                cell.extend(
                    flat.data[y * w + gx * 32..y * w + ((gx + 1) * 32).min(w)]
                        .iter()
                        .copied()
                        .filter(|x| x.is_finite() && *x > 0.),
                );
            }
            grid[gy * gw + gx] = median(&mut cell);
        }
    }
    let scale = median(&mut grid.clone());
    let axis = |i: usize, n: usize| {
        let g = ((i as f32 - 15.5) / 32.).clamp(0., (n - 1) as f32);
        let left = g as usize;
        (left, (left + 1).min(n - 1), g - left as f32)
    };
    let mut out = flat.clone();
    for y in 0..h {
        let (top, bottom, fy) = axis(y, gh);
        for x in 0..w {
            let (left, right, fx) = axis(x, gw);
            let t = grid[top * gw + left] * (1. - fx) + grid[top * gw + right] * fx;
            let b = grid[bottom * gw + left] * (1. - fx) + grid[bottom * gw + right] * fx;
            out.data[y * w + x] = (t * (1. - fy) + b * fy) / scale - 1.;
        }
    }
    out
}

fn masters(job: &Job, flat: Option<&Path>) -> Result<CalibrationMasters> {
    if let Some(level) = job.pedestal {
        let Some(path) = flat else {
            return Ok(CalibrationMasters::default());
        };
        let frame = FitsFrame::open(path)?;
        let bias = LinearImage::new(
            frame.image.width,
            frame.image.height,
            1,
            vec![level; frame.image.data.len()],
        )?;
        return CalibrationMasters::new(
            Some(bias),
            None,
            Some(MasterFlat::from_fits_frame(frame)?),
        );
    }
    CalibrationMasters::from_fits_paths(job.bias.as_deref(), job.dark.as_deref(), flat, None)
}

fn subtract_benchmark_sky(image: &mut LinearImage, response: &LinearImage, pedestal: f32) {
    let mut sky: Vec<_> = (0..image.height)
        .step_by(32)
        .flat_map(|y| {
            image.data[y * image.width..(y + 1) * image.width]
                .iter()
                .step_by(32)
                .copied()
        })
        .filter(|p| p.is_finite())
        .collect();
    let amplitude = median(&mut sky) - pedestal;
    assert_eq!(response.data.len(), image.data.len());
    for (value, shape) in image.data.iter_mut().zip(&response.data) {
        *value -= amplitude * shape;
    }
}

// Compare the public stack session's active correction to the original
// benchmark before any choice of registration or normalization can intervene.
pub(super) fn verify_heart_sessions(job: &Job, output: &Path) -> Run<()> {
    use seiza_stacking::{Continue, FileCalibrationSession, LiveStacker, StackOptions};
    let pedestal = job
        .pedestal
        .ok_or("Heart verification needs the archived pedestal")?;
    let donor = job
        .flats
        .get(1)
        .and_then(Option::as_ref)
        .ok_or("missing panel 2 donor")?;
    let response = illumination(&FitsFrame::open(donor)?.image);
    let mut results = Vec::new();
    let mut differences = 0;
    for matched in [false, true] {
        let mut session = FileCalibrationSession {
            flat: Some(donor.clone()),
            pedestal: matched.then_some(pedestal),
            sky_flat_pedestal_adu: (!matched).then_some(pedestal),
            ..Default::default()
        };
        if !matched {
            session.tolerances.rotation_deg = 3.0;
        }
        let frames: Vec<_> = job
            .frames
            .iter()
            .filter(|f| (f.panel == 1) == matched)
            .collect();
        let anchor = frames.first().ok_or("missing session lights")?;
        let active = LiveStacker::open_fits_expanding_sessions(
            std::slice::from_ref(&anchor.path),
            std::slice::from_ref(&session),
            &[0],
            StackOptions {
                gpu: cpu(),
                bin_factor: 4,
                ..Default::default()
            },
            usize::MAX,
            |_, _, _, _| Continue::Yes,
        )?;
        let actual = active.calibration().clone();
        drop(active);
        let reference = masters(job, matched.then_some(donor.as_path()))?;
        let (mut different, mut pixels) = (0_u64, 0_u64);
        for f in &frames {
            let raw = FitsFrame::open(&f.path)?;
            actual.validate_light_frame_with(&raw, &session.tolerances)?;
            let mut corrected = raw.image.clone();
            actual.apply(&mut corrected, raw.exposure_seconds, raw.bayer)?;
            let mut expected = raw.image;
            reference.apply(&mut expected, raw.exposure_seconds, raw.bayer)?;
            if !matched {
                subtract_benchmark_sky(&mut expected, &response, pedestal);
            }
            pixels += expected.data.len() as u64;
            different += expected
                .data
                .iter()
                .zip(&corrected.data)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count() as u64;
        }
        differences += different;
        results.push(serde_json::json!({
            "treatment": if matched { "matched" } else { "sky" },
            "lights": frames.len(),
            "pixels": pixels,
            "different_pixels": different,
        }));
    }
    fs::write(
        output,
        format!("{}\n", serde_json::to_string_pretty(&results)?),
    )?;
    if differences != 0 {
        return Err(format!("{differences} calibrated samples differ from the benchmark").into());
    }
    Ok(())
}

pub(super) fn run(job: &Job, arm: Arm, output: &Path) -> Run<()> {
    if arm.panels.len() != job.flats.len() {
        return Err("one mode required per panel".into());
    }
    let scratch = output.join("scratch");
    fs::create_dir_all(&scratch)?;
    let donor = job.flats[arm.donor]
        .as_deref()
        .ok_or("missing donor master")?;
    let response = illumination(&FitsFrame::open(donor)?.image);
    let mut calibrations = Vec::new();
    for (panel, mode) in arm.panels.iter().enumerate() {
        let flat = match mode {
            Mode::Matched => Some(
                job.flats[panel]
                    .as_deref()
                    .ok_or("matched arm requires its own flat")?,
            ),
            Mode::Divide => Some(donor),
            _ => None,
        };
        calibrations.push(masters(job, flat)?);
    }
    let first = job.frames[0]
        .mapping
        .as_ref()
        .ok_or("missing registration")?;
    let (w, h) = (first.reference_width(), first.reference_height());
    let region = ReferenceRegion {
        x: 0,
        y: 0,
        width: w,
        height: h,
    };
    let grid_w = w / 8;
    let grid_h = h / 8;
    let mut sums = vec![vec![0f64; grid_w * grid_h]; job.flats.len()];
    let mut weights = sums.clone();
    let options = BatchStackOptions {
        gpu: cpu(),
        scratch_directory: Some(scratch),
        band_memory_bytes: 512 * 1024 * 1024,
        frame_weights: Some(job.frames.iter().map(|f| f.weight.clone()).collect()),
        mosaic_panels: Some(job.frames.iter().map(|f| f.panel as u32).collect()),
        ..Default::default()
    };
    let result = integrate_registered_frames_banded(
        job.frames.len(),
        &options,
        |i| {
            let f = &job.frames[i];
            let panel = f.panel;
            let mode = arm.panels[panel];
            let mut raw = FitsFrame::open(&f.path)?;
            calibrations[panel].apply(&mut raw.image, raw.exposure_seconds, raw.bayer)?;
            let pedestal = job.pedestal.unwrap_or(0.);
            if mode == Mode::Sky {
                subtract_benchmark_sky(&mut raw.image, &response, pedestal);
            } else if mode == Mode::Divide && job.pedestal.is_some() {
                // The Heart archive normalized unflatted lights with their bias still present.
                for value in &mut raw.image.data {
                    *value += pedestal;
                }
            }
            suppress_impulses(&mut raw.image, raw.bayer, &Default::default())?;
            let mut mapped = f
                .mapping
                .as_ref()
                .expect("validated mappings")
                .extract_region_with_gpu(&raw.image, region, Interpolation::Lanczos3, &cpu())?;
            if arm.narrow_overlap {
                let cut = if panel == 0 {
                    3 * w / 5..w
                } else {
                    0..2 * w / 5
                };
                for row in mapped.data.chunks_exact_mut(w) {
                    row[cut.clone()].fill(f32::NAN);
                }
            }
            if job.mean_blocks {
                let unit = f64::from(f.weight[0]) / 64.;
                for y in 0..grid_h * 8 {
                    let row = &mapped.data[y * w..y * w + grid_w * 8];
                    for (gx, block) in row.as_chunks::<8>().0.iter().enumerate() {
                        let (mut sum, mut count) = (0., 0u32);
                        for &value in block {
                            if value.is_finite() {
                                sum += f64::from(value);
                                count += 1;
                            }
                        }
                        let k = y / 8 * grid_w + gx;
                        sums[panel][k] += sum * unit;
                        weights[panel][k] += f64::from(count) * unit;
                    }
                }
            } else {
                for gy in 0..grid_h {
                    let row = (gy * 8 + 3) * w;
                    for gx in 0..grid_w {
                        let value = mapped.data[row + gx * 8 + 3];
                        if value.is_finite() {
                            let k = gy * grid_w + gx;
                            sums[panel][k] += f64::from(f.weight[0]) * f64::from(value);
                            weights[panel][k] += f64::from(f.weight[0]);
                        }
                    }
                }
            }
            if (i + 1) % 40 == 0 {
                eprintln!("prepared {} of {} native frames", i + 1, job.frames.len());
            }
            Ok(mapped)
        },
        |_, _, _| {},
    )?;
    for (p, values) in sums.iter().enumerate() {
        let total: f64 = job
            .frames
            .iter()
            .filter(|f| f.panel == p)
            .map(|f| f64::from(f.weight[0]))
            .sum();
        let grid = LinearImage::new(
            grid_w,
            grid_h,
            1,
            values
                .iter()
                .zip(&weights[p])
                .map(|(s, w)| {
                    if *w >= 0.85 * total {
                        (s / w) as f32
                    } else {
                        f32::NAN
                    }
                })
                .collect(),
        )?;
        write_processed_image_fits_f32(output.join(format!("panel-{p}.fits")), &grid, &[], &[])?;
    }
    write_processed_image_fits_f32(output.join("stack.fits"), &result.snapshot.image, &[], &[])?;
    Ok(())
}
