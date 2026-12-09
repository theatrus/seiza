//! Detector-coordinate illumination subtraction for monochrome sessions.
use super::*;

const CELL: usize = 32;

// Use the upper middle sample, as in the native Heart replay.
fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    let middle = values.len() / 2;
    Some(*values.select_nth_unstable_by(middle, f32::total_cmp).1)
}

/// Replace a calibrated flat with its smooth fractional response. Each cell
/// must constrain the fit; a hole in an entire cell is not a zero response.
pub(super) fn prepare(flat: &mut MasterFlat) -> Result<()> {
    if !flat.calibrated || flat.image.channels != 1 || flat.bayer.is_some() {
        return Err(Error::Calibration(
            "additive sky correction requires a calibrated monochrome master flat".into(),
        ));
    }
    let image = &mut flat.image;
    let w = image.width;
    let cols = w.div_ceil(CELL);
    let rows = image.height.div_ceil(CELL);
    let mut grid = Vec::with_capacity(cols * rows);
    let mut cell = Vec::with_capacity(CELL * CELL);
    for y in (0..image.height).step_by(CELL) {
        for x in (0..w).step_by(CELL) {
            cell.clear();
            for row in y..(y + CELL).min(image.height) {
                cell.extend(
                    image.data[row * w + x..row * w + (x + CELL).min(w)]
                        .iter()
                        .copied()
                        .filter(|v| v.is_finite() && *v > 0.0),
                );
            }
            grid.push(median(&mut cell).ok_or_else(|| {
                Error::Calibration(format!(
                    "sky flat has no positive finite response in the cell at ({x}, {y})"
                ))
            })?);
        }
    }
    let scale = median(&mut grid.clone()).expect("nonempty image");
    let axis = |i: usize, count: usize| {
        let g = ((i as f32 - (CELL - 1) as f32 * 0.5) / CELL as f32).clamp(0.0, (count - 1) as f32);
        let lo = g as usize;
        (lo, (lo + 1).min(count - 1), g - lo as f32)
    };
    image
        .data
        .par_chunks_mut(w)
        .enumerate()
        .try_for_each(|(y, row)| {
            let (top, bottom, fy) = axis(y, rows);
            for (x, value) in row.iter_mut().enumerate() {
                let (left, right, fx) = axis(x, cols);
                let a = grid[top * cols + left] * (1.0 - fx) + grid[top * cols + right] * fx;
                let b = grid[bottom * cols + left] * (1.0 - fx) + grid[bottom * cols + right] * fx;
                *value = (a * (1.0 - fy) + b * fy) / scale - 1.0;
                if !value.is_finite() {
                    return Err(Error::Calibration(
                        "nonfinite normalized sky flat response".into(),
                    ));
                }
            }
            Ok(())
        })
}

/// Measure the calibrated sky before mutating the light. A masked sampling
/// grid can still have valid sky between probes.
pub(super) fn level(
    image: &LinearImage,
    calibrated: impl Fn(usize) -> f32,
    pedestal: f32,
) -> Result<f32> {
    let mut samples = Vec::new();
    for y in (0..image.height).step_by(CELL) {
        for x in (0..image.width).step_by(CELL) {
            let value = calibrated(y * image.width + x);
            if value.is_finite() {
                samples.push(value);
            }
        }
    }
    if samples.is_empty() {
        // A finite pixel adjacent to a missing probe is a local substitute.
        // Bound storage to one value per cell even on severely masked images.
        for y in (0..image.height).step_by(CELL) {
            for x in (0..image.width).step_by(CELL) {
                if let Some(value) = (y..(y + CELL).min(image.height)).find_map(|row| {
                    (x..(x + CELL).min(image.width))
                        .map(|col| calibrated(row * image.width + col))
                        .find(|v| v.is_finite())
                }) {
                    samples.push(value);
                }
            }
        }
    }
    median(&mut samples)
        .map(|sky| sky - pedestal)
        .filter(|level| level.is_finite())
        .ok_or_else(|| Error::Calibration("no measurable finite detector sky in the light".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blank_donor_cells_are_refused_and_flat_sky_preserves_sources() {
        let mut flat = MasterFlat {
            image: LinearImage::new(65, 33, 1, vec![1.0; 65 * 33]).unwrap(),
            calibrated: true,
            bayer: None,
        };
        let raw = flat.image.clone();
        flat.image.data[32 * 65 + 64] = f32::NAN;
        assert!(prepare(&mut flat).is_err());
        flat.image = raw.clone();
        prepare(&mut flat).unwrap();
        let mut light = raw;
        light.data[0] = -5.0;
        light.data[1] = f32::NAN;
        light.data[2] = 800.0;
        let masters = CalibrationMasters {
            flat_response: Some(flat.image),
            sky_flat_pedestal_adu: Some(300.0),
            ..Default::default()
        };
        masters.apply(&mut light, None, None).unwrap();
        assert_eq!(light.data[0], -5.0);
        assert!(light.data[1].is_nan());
        assert_eq!(light.data[2], 800.0);
    }

    #[test]
    fn masked_sky_probes_find_finite_neighbors_and_empty_sky_refuses_before_calibration() {
        let mut frame = LinearImage::new(33, 17, 1, vec![400.0; 33 * 17]).unwrap();
        frame.data[0] = f32::NAN;
        frame.data[32] = f32::NAN;
        assert_eq!(level(&frame, |i| frame.data[i], 300.0).unwrap(), 100.0);
        let mut flat = MasterFlat::raw(frame.clone());
        assert!(prepare(&mut flat).is_err());
        let mut bias = frame.clone();
        bias.data.fill(f32::NAN);
        let masters = CalibrationMasters {
            bias: Some(bias),
            flat_response: Some(frame.clone()),
            sky_flat_pedestal_adu: Some(0.0),
            ..Default::default()
        };
        assert!(masters.apply(&mut frame, None, None).is_err());
        assert_eq!(frame.data[1], 400.0);
    }
}
