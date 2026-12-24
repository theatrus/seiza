//! How deep a master is from place to place.
//!
//! A mosaic whose panels had different numbers of frames, or a stack of
//! frames that only partly overlap, is less noisy in one part than in
//! another. Its depth map says by how much: the noise variance at a pixel
//! is the master's noise spectrum over the depth there.

use super::FusionError;
use super::support::{box_mean, median_in_place, push_pull_fill};
use crate::LinearImage;
use crate::reproject::{ReprojectOptions, reproject};
use rayon::prelude::*;
use seiza::Wcs;

/// The least depth a pixel with data can have, as a share of the master's
/// typical depth: a map that is 0 under a pixel with data is wrong there.
const LEAST: f32 = 1e-3;

/// `map`, a depth map of any size, spread over the whole of `image` and
/// divided by its median where `image` has data: 1 is the depth typical of
/// the image.
pub(crate) fn relative(map: &LinearImage, image: &LinearImage) -> Result<Vec<f32>, FusionError> {
    if map.channels != 1
        || map.width == 0
        || map.height == 0
        || map.data.len() != map.width * map.height
    {
        return Err(FusionError::Depth("it must have one value for each cell"));
    }
    if map.data.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(FusionError::Depth(
            "its values must be finite and not negative",
        ));
    }
    // Between the centres of the cells the depth is interpolated; past the
    // outermost centres it is that of the outermost cells.
    let axis = |i: usize, size: usize, cells: usize| {
        let at =
            ((i as f64 + 0.5) * cells as f64 / size as f64 - 0.5).clamp(0.0, (cells - 1) as f64);
        let low = at.floor() as usize;
        (low, (low + 1).min(cells - 1), (at - low as f64) as f32)
    };
    let columns: Vec<(usize, usize, f32)> = (0..image.width)
        .map(|x| axis(x, image.width, map.width))
        .collect();
    let mut spread = vec![0.0_f32; image.width * image.height];
    spread
        .par_chunks_mut(image.width)
        .enumerate()
        .for_each(|(y, row)| {
            let (y0, y1, ty) = axis(y, image.height, map.height);
            let upper = &map.data[y0 * map.width..(y0 + 1) * map.width];
            let lower = &map.data[y1 * map.width..(y1 + 1) * map.width];
            for (value, &(x0, x1, tx)) in row.iter_mut().zip(&columns) {
                let top = upper[x0] * (1.0 - tx) + upper[x1] * tx;
                let bottom = lower[x0] * (1.0 - tx) + lower[x1] * tx;
                *value = top * (1.0 - ty) + bottom * ty;
            }
        });
    let mut with_data: Vec<f32> = spread
        .iter()
        .zip(image.data.chunks_exact(image.channels))
        .filter(|(_, pixel)| pixel[0].is_finite())
        .map(|(&depth, _)| depth)
        .collect();
    let typical = median_in_place(&mut with_data);
    if !(typical.is_finite() && typical > 0.0) {
        return Err(FusionError::Depth("it is 0 over most of the image's data"));
    }
    spread
        .par_iter_mut()
        .for_each(|v| *v = (*v / typical).max(LEAST));
    Ok(spread)
}

/// `depth`, one value for each pixel of a master solved by `from`, on the
/// `width × height` grid solved by `to`.
pub(crate) fn onto_grid(
    depth: Vec<f32>,
    master: (usize, usize),
    from: &Wcs,
    to: &Wcs,
    (width, height): (usize, usize),
    options: &ReprojectOptions,
) -> Result<Vec<f32>, FusionError> {
    let image = |error: crate::Error| FusionError::Image(error.to_string());
    let plane = LinearImage::new(master.0, master.1, 1, depth).map_err(image)?;
    let mut depth = reproject(&plane, from, to, width, height, options)
        .map_err(image)?
        .image
        .data;
    // Past the master's edge there is no data to weigh; the values there
    // only have to be sane.
    push_pull_fill(&mut depth, width, height);
    depth.par_iter_mut().for_each(|v| *v = v.max(LEAST));
    Ok(depth)
}

/// `depth` changed gradually, over about `taper` pixels, across each step.
/// The inputs differ in sharpness, so a weight that changed at once from
/// one pixel to the next would show in the stars there. The logarithm is
/// smoothed, so a step up and a step down of the same ratio are alike.
pub(crate) fn gradual(
    depth: &[f32],
    has_data: impl Fn(usize) -> bool + Sync,
    width: usize,
    height: usize,
    taper: f32,
) -> Vec<f32> {
    let radius = (taper / 4.0).round() as usize;
    let mut log: Vec<f32> = depth
        .par_iter()
        .enumerate()
        .map(|(p, &v)| if has_data(p) { v.ln() } else { f32::NAN })
        .collect();
    if radius > 0 {
        for _ in 0..2 {
            log = box_mean(&log, width, height, radius);
        }
    }
    log.par_iter_mut()
        .for_each(|v| *v = if v.is_finite() { v.exp() } else { 1.0 });
    log
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(width: usize, height: usize) -> LinearImage {
        LinearImage::new(width, height, 1, vec![1.0; width * height]).unwrap()
    }

    #[test]
    fn a_coarse_map_covers_the_image_and_its_median_is_1() {
        let map = LinearImage::new(4, 1, 1, vec![10.0, 10.0, 10.0, 40.0]).unwrap();
        let depth = relative(&map, &flat(400, 40)).unwrap();
        assert_eq!(depth.len(), 400 * 40);
        assert_eq!(depth[10], 1.0);
        assert_eq!(depth[399], 4.0);
        // Halfway between the last two cells' centres.
        assert!((depth[300] - 2.5).abs() < 0.03, "{}", depth[300]);
    }

    #[test]
    fn a_map_the_size_of_the_image_is_used_as_it_is() {
        let values: Vec<f32> = (0..64).map(|i| 1.0 + (i % 5) as f32).collect();
        let map = LinearImage::new(8, 8, 1, values.clone()).unwrap();
        for (depth, value) in relative(&map, &flat(8, 8)).unwrap().iter().zip(values) {
            assert!((depth * 3.0 - value).abs() < 1e-5);
        }
    }

    #[test]
    fn maps_that_cannot_be_depths_are_refused() {
        let map = |data: Vec<f32>| LinearImage::new(2, 1, 1, data).unwrap();
        for data in [vec![0.0, 0.0], vec![1.0, -1.0], vec![f32::NAN, 1.0]] {
            assert!(matches!(
                relative(&map(data), &flat(16, 16)),
                Err(FusionError::Depth(_))
            ));
        }
    }

    #[test]
    fn a_step_becomes_gradual_and_an_even_depth_stays_even() {
        let step: Vec<f32> = (0..200 * 8)
            .map(|p| if p % 200 < 100 { 1.0 } else { 9.0 })
            .collect();
        let smoothed = gradual(&step, |_| true, 200, 8, 40.0);
        assert!((smoothed[60] - 1.0).abs() < 1e-3);
        assert!((smoothed[140] - 9.0).abs() < 1e-2);
        // At the step, the geometric mean of its sides.
        assert!((smoothed[100] - 3.0).abs() < 0.4, "{}", smoothed[100]);
        assert_eq!(gradual(&[1.0; 64], |_| true, 8, 8, 40.0), vec![1.0_f32; 64]);
    }
}
