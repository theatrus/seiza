//! Growing and shrinking a mask by a number of pixels.
//!
//! A mask grown by a radius is, at each pixel, the greatest value the mask
//! has within that radius; a mask shrunk by it is the least. A star mask
//! grown this way covers the halo around each star, and a mask shrunk
//! this way stays clear of an object's edge.
//!
//! The neighborhood is an octagon, not a circle, so the greatest value is
//! found in four passes along lines: across, down, and along the two
//! diagonals. Each pass reads the pass before it. The octagon's edges are
//! 4% inside the circle of the radius and its corners 4% outside.
//!
//! A pass reads whole pixels along its line, and one value between two
//! pixels at each end, so the mask grows smoothly as the radius does. The
//! GPU's shader makes the same passes (`grow_fragment` in `layers.wgsl`).

/// The most a mask is grown or shrunk, in pixels.
pub const MOST_GROW: f32 = 32.0;

/// A pass's reach along its line over the radius, the same for the four
/// passes: an octagon whose edges are `radius` from its center has
/// `1 / (1 + √2)`, and 0.9604 of that puts the edges and the corners as
/// far inside the circle as outside it.
pub(crate) const PASS_SHARE: f32 = 0.9604 / (1.0 + std::f32::consts::SQRT_2);

/// The four passes' steps from one pixel to the next along their lines.
pub(crate) const PASSES: [[i64; 2]; 4] = [[1, 0], [0, 1], [1, 1], [1, -1]];

/// How many steps of the pass `step` reach as far as a mask grown by
/// `radius` pixels reads along it: a diagonal step is √2 pixels long.
pub(crate) fn pass_steps(radius: f32, step: [i64; 2]) -> f32 {
    let reach = radius.abs().min(MOST_GROW) * PASS_SHARE;
    if step[0] != 0 && step[1] != 0 {
        reach / std::f32::consts::SQRT_2
    } else {
        reach
    }
}

/// How far from a pixel a mask grown by `radius` reads, in whole pixels:
/// along an axis, the pass along it and the two diagonal passes, each
/// with the pixel past its last whole step.
pub(crate) fn margin(radius: f32) -> usize {
    if radius == 0.0 {
        0
    } else {
        radius.abs().min(MOST_GROW).ceil() as usize + 3
    }
}

/// `mask`, `width` by `height` pixels of values from 0 to 1, grown by
/// `radius` pixels, or shrunk by it when it is below 0. A pixel `counted`
/// is false for is left out: it neither grows into its neighbors nor
/// holds them back, and it comes back as 0. A line that leaves the image
/// reads the pixel at its edge.
pub(crate) fn grown(
    mask: &[f32],
    width: usize,
    height: usize,
    radius: f32,
    counted: impl Fn(usize) -> bool,
) -> Vec<f32> {
    if radius == 0.0 || width == 0 || height == 0 {
        return mask.to_vec();
    }
    let grows = radius > 0.0;
    // A value that never wins: the least for a mask that grows, the
    // greatest for one that shrinks.
    let left_out = if grows { 0.0 } else { 1.0 };
    let further = |a: f32, b: f32| if grows { a.max(b) } else { a.min(b) };
    let mut from: Vec<f32> = mask
        .iter()
        .enumerate()
        .map(|(at, value)| if counted(at) { *value } else { left_out })
        .collect();
    let mut to = vec![0.0_f32; from.len()];
    let (last_x, last_y) = (width as i64 - 1, height as i64 - 1);
    for step in PASSES {
        let steps = pass_steps(radius, step);
        let whole = steps.floor() as i64;
        let part = steps - whole as f32;
        for y in 0..height as i64 {
            for x in 0..width as i64 {
                let read = |count: i64| {
                    let (x, y) = (
                        (x + count * step[0]).clamp(0, last_x),
                        (y + count * step[1]).clamp(0, last_y),
                    );
                    from[y as usize * width + x as usize]
                };
                let mut value = read(0);
                for count in 1..=whole {
                    value = further(value, further(read(count), read(-count)));
                }
                if part > 0.0 {
                    for side in [1, -1] {
                        let (near, far) = (read(side * whole), read(side * (whole + 1)));
                        value = further(value, near + (far - near) * part);
                    }
                }
                to[y as usize * width + x as usize] = value;
            }
        }
        std::mem::swap(&mut from, &mut to);
    }
    for (at, value) in from.iter_mut().enumerate() {
        if !counted(at) {
            *value = 0.0;
        }
    }
    from
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(size: usize) -> Vec<f32> {
        let mut mask = vec![0.0_f32; size * size];
        mask[(size / 2) * size + size / 2] = 1.0;
        mask
    }

    /// One pixel grown by a radius becomes an octagon of that radius: it
    /// reaches the radius along the axes and the diagonals, to within the
    /// 4% the octagon differs from a circle, and no further.
    #[test]
    fn a_pixel_grows_into_an_octagon_of_the_radius() {
        let size = 65;
        let center = (size / 2) as f32;
        for radius in [3.0_f32, 8.0, 12.5, 20.0] {
            let grown = grown(&dot(size), size, size, radius, |_| true);
            for y in 0..size {
                for x in 0..size {
                    let from = (x as f32 - center).hypot(y as f32 - center);
                    let value = grown[y * size + x];
                    // A pixel two steps inside the octagon's edge is in it
                    // in full: a diagonal step is longer than a pixel. One a step outside its corner has at most the
                    // little the passes' part steps leave when they are
                    // multiplied, and nothing is past the margin.
                    if from <= 0.96 * radius - 2.0 {
                        assert_eq!(value, 1.0, "{radius}: {x}, {y} at {from}");
                    }
                    if from >= 1.04 * radius + 1.5 {
                        assert!(value < 0.05, "{radius}: {x}, {y} at {from}: {value}");
                    }
                    let along = (x as f32 - center).abs().max((y as f32 - center).abs());
                    if along > margin(radius) as f32 {
                        assert_eq!(value, 0.0, "{radius}: {x}, {y}");
                    }
                }
            }
        }
    }

    /// A radius between two whole numbers of pixels grows the mask by a
    /// share of the next pixel, so a mask grows smoothly as its radius
    /// does.
    #[test]
    fn the_mask_grows_smoothly_with_the_radius() {
        let size = 33;
        let covered =
            |radius: f32| -> f32 { grown(&dot(size), size, size, radius, |_| true).iter().sum() };
        let mut before = covered(0.0);
        assert_eq!(before, 1.0);
        let mut radius = 0.0_f32;
        while radius < 10.0 {
            radius += 0.25;
            let now = covered(radius);
            assert!(now > before, "{radius}: {now} after {before}");
            // A quarter of a pixel more never adds a whole ring.
            assert!(now - before < 0.5 * (std::f32::consts::TAU * radius + 8.0));
            before = now;
        }
    }

    /// Shrinking is growing what the mask leaves out: a mask shrunk by a
    /// radius is 1 minus its inverse grown by it. A hole of one pixel
    /// spreads, and a block narrower than twice the radius goes.
    #[test]
    fn a_mask_shrinks_as_its_inverse_grows() {
        let size = 48;
        let mask: Vec<f32> = (0..size * size)
            .map(|at| {
                let (x, y) = (at % size, at / size);
                // A soft-edged block with a hole in it.
                let block = (10..38).contains(&x) && (10..38).contains(&y);
                let hole = (x, y) == (24, 24);
                if hole {
                    0.0
                } else if block {
                    0.25 + 0.5 * (x as f32 / size as f32)
                } else {
                    0.0
                }
            })
            .collect();
        let inverse: Vec<f32> = mask.iter().map(|value| 1.0 - value).collect();
        let shrunk = grown(&mask, size, size, -5.0, |_| true);
        let inverse_grown = grown(&inverse, size, size, 5.0, |_| true);
        for (at, (shrunk, grown)) in shrunk.iter().zip(&inverse_grown).enumerate() {
            assert!((shrunk - (1.0 - grown)).abs() < 1e-6, "{at}");
        }
        // The hole spread, and the block's edge moved in.
        assert_eq!(shrunk[24 * size + 27], 0.0);
        assert_eq!(shrunk[12 * size + 24], 0.0);
        assert!(shrunk[17 * size + 17] > 0.0);
        // A strip four pixels wide is gone at a radius of five.
        let strip: Vec<f32> = (0..size * size)
            .map(|at| f32::from((20..24).contains(&(at % size))))
            .collect();
        assert!(
            grown(&strip, size, size, -5.0, |_| true)
                .iter()
                .all(|value| *value == 0.0)
        );
    }

    /// A pixel that is left out neither grows nor holds a shrinking mask
    /// back, and the image's edge does not either.
    #[test]
    fn a_pixel_left_out_and_the_edge_do_not_count() {
        let size = 24;
        // Everything is in the mask; the left half is left out.
        let mask = vec![1.0_f32; size * size];
        let counted = |at: usize| at % size >= size / 2;
        let shrunk = grown(&mask, size, size, -4.0, counted);
        for (at, value) in shrunk.iter().enumerate() {
            assert_eq!(*value, f32::from(counted(at)), "{at}");
        }
        // A pixel left out that holds 1 does not grow into the rest.
        let mut mask = vec![0.0_f32; size * size];
        mask[12 * size + 11] = 1.0;
        let spread = grown(&mask, size, size, 4.0, counted);
        assert!(spread.iter().all(|value| *value == 0.0));
        // No radius leaves the mask as it is.
        assert_eq!(grown(&mask, size, size, 0.0, |_| true), mask);
        assert_eq!(margin(0.0), 0);
        assert_eq!(margin(-8.0), 11);
        assert_eq!(margin(0.5), 4);
        // A radius past the most grows by the most.
        assert_eq!(margin(500.0), margin(MOST_GROW));
    }
}
