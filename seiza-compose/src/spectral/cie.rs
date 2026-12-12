//! What a camera's channels are in colorimetric terms: the CIE 1931
//! colour-matching functions, and the matrix that carries a calibrated
//! camera's red, green and blue to CIE XYZ.
//!
//! A camera records `∫ L(λ) λ R(λ) dλ` in each channel: the light's energy
//! `L` turned to photons, times the filter's transmission and the sensor's
//! quantum efficiency, `R`. The eye's response is `∫ L(λ) x̄(λ) dλ` for X,
//! and likewise for Y and Z. Unless the channels' curves are a mix of the
//! colour-matching functions, no matrix turns one into the other for every
//! spectrum. [`CameraMatrix`] is the matrix that comes closest over every
//! wavelength the camera sees: a least-squares fit of the colour-matching
//! functions to the channels' curves, which needs nothing but the curves.

use super::{Passband, SPAN_NM};
use crate::space::WorkingSpace;
use crate::{Error, Result};
use seiza::catalog::gaia_dr4::GaiaDr4Spectrum;
use serde::{Deserialize, Serialize};

/// The CIE 1931 2° standard colorimetric observer (CIE 018:2019, ISO/CIE
/// 11664-1): x̄, ȳ and z̄ at each wavelength in nanometres, every 5 nm from
/// 380 to 780 nm, as the CIE tabulates them.
const CIE_1931: [(f64, [f64; 3]); 81] = [
    (380.0, [0.001368, 0.000039, 0.006450001]),
    (385.0, [0.002236, 0.000064, 0.01054999]),
    (390.0, [0.004243, 0.00012, 0.02005001]),
    (395.0, [0.00765, 0.000217, 0.03621]),
    (400.0, [0.01431, 0.000396, 0.06785001]),
    (405.0, [0.02319, 0.00064, 0.1102]),
    (410.0, [0.04351, 0.00121, 0.2074]),
    (415.0, [0.07763, 0.00218, 0.3713]),
    (420.0, [0.13438, 0.004, 0.6456]),
    (425.0, [0.21477, 0.0073, 1.0390501]),
    (430.0, [0.2839, 0.0116, 1.3856]),
    (435.0, [0.3285, 0.01684, 1.62296]),
    (440.0, [0.34828, 0.023, 1.74706]),
    (445.0, [0.34806, 0.0298, 1.7826]),
    (450.0, [0.3362, 0.038, 1.77211]),
    (455.0, [0.3187, 0.048, 1.7441]),
    (460.0, [0.2908, 0.06, 1.6692]),
    (465.0, [0.2511, 0.0739, 1.5281]),
    (470.0, [0.19536, 0.09098, 1.28764]),
    (475.0, [0.1421, 0.1126, 1.0419]),
    (480.0, [0.09564, 0.13902, 0.8129501]),
    (485.0, [0.05795001, 0.1693, 0.6162]),
    (490.0, [0.03201, 0.20802, 0.46518]),
    (495.0, [0.0147, 0.2586, 0.3533]),
    (500.0, [0.0049, 0.323, 0.272]),
    (505.0, [0.0024, 0.4073, 0.2123]),
    (510.0, [0.0093, 0.503, 0.1582]),
    (515.0, [0.0291, 0.6082, 0.1117]),
    (520.0, [0.06327, 0.71, 0.07824999]),
    (525.0, [0.1096, 0.7932, 0.05725001]),
    (530.0, [0.1655, 0.862, 0.04216]),
    (535.0, [0.2257499, 0.9148501, 0.02984]),
    (540.0, [0.2904, 0.954, 0.0203]),
    (545.0, [0.3597, 0.9803, 0.0134]),
    (550.0, [0.4334499, 0.9949501, 0.008749999]),
    (555.0, [0.5120501, 1.0, 0.005749999]),
    (560.0, [0.5945, 0.995, 0.0039]),
    (565.0, [0.6784, 0.9786, 0.002749999]),
    (570.0, [0.7621, 0.952, 0.0021]),
    (575.0, [0.8425, 0.9154, 0.0018]),
    (580.0, [0.9163, 0.87, 0.001650001]),
    (585.0, [0.9786, 0.8163, 0.0014]),
    (590.0, [1.0263, 0.757, 0.0011]),
    (595.0, [1.0567, 0.6949, 0.001]),
    (600.0, [1.0622, 0.631, 0.0008]),
    (605.0, [1.0456, 0.5668, 0.0006]),
    (610.0, [1.0026, 0.503, 0.00034]),
    (615.0, [0.9384, 0.4412, 0.00024]),
    (620.0, [0.8544499, 0.381, 0.00019]),
    (625.0, [0.7514, 0.321, 0.0001]),
    (630.0, [0.6424, 0.265, 0.00005]),
    (635.0, [0.5419, 0.217, 0.00003]),
    (640.0, [0.4479, 0.175, 0.00002]),
    (645.0, [0.3608, 0.1382, 0.00001]),
    (650.0, [0.2835, 0.107, 0.0]),
    (655.0, [0.2187, 0.0816, 0.0]),
    (660.0, [0.1649, 0.061, 0.0]),
    (665.0, [0.1212, 0.04458, 0.0]),
    (670.0, [0.0874, 0.032, 0.0]),
    (675.0, [0.0636, 0.0232, 0.0]),
    (680.0, [0.04677, 0.017, 0.0]),
    (685.0, [0.0329, 0.01192, 0.0]),
    (690.0, [0.0227, 0.00821, 0.0]),
    (695.0, [0.01584, 0.005723, 0.0]),
    (700.0, [0.01135916, 0.004102, 0.0]),
    (705.0, [0.008110916, 0.002929, 0.0]),
    (710.0, [0.005790346, 0.002091, 0.0]),
    (715.0, [0.004109457, 0.001484, 0.0]),
    (720.0, [0.002899327, 0.001047, 0.0]),
    (725.0, [0.00204919, 0.00074, 0.0]),
    (730.0, [0.001439971, 0.00052, 0.0]),
    (735.0, [0.0009999493, 0.0003611, 0.0]),
    (740.0, [0.0006900786, 0.0002492, 0.0]),
    (745.0, [0.0004760213, 0.0001719, 0.0]),
    (750.0, [0.0003323011, 0.00012, 0.0]),
    (755.0, [0.0002348261, 0.0000848, 0.0]),
    (760.0, [0.0001661505, 0.00006, 0.0]),
    (765.0, [0.000117413, 0.0000424, 0.0]),
    (770.0, [0.0000830753, 0.00003, 0.0]),
    (775.0, [0.0000587065, 0.0000212, 0.0]),
    (780.0, [0.0000415099, 0.00001499, 0.0]),
];

/// x̄, ȳ and z̄ at `nm` nanometres: linear between the CIE's samples, 0
/// outside 380 to 780 nm.
pub(crate) fn color_matching(nm: f64) -> [f64; 3] {
    let (first, last) = (CIE_1931[0].0, CIE_1931[CIE_1931.len() - 1].0);
    if !(first..=last).contains(&nm) {
        return [0.0; 3];
    }
    let above = CIE_1931.partition_point(|(x, _)| *x <= nm);
    if above >= CIE_1931.len() {
        return CIE_1931[CIE_1931.len() - 1].1;
    }
    let (x0, y0) = CIE_1931[above - 1];
    let (x1, y1) = CIE_1931[above];
    let t = (nm - x0) / (x1 - x0);
    std::array::from_fn(|axis| y0[axis] + t * (y1[axis] - y0[axis]))
}

/// CIE 1931 color measured from a Gaia DR4 XP spectrum.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GaiaXpColor {
    /// Flux integrated against the X, Y and Z functions, in W m⁻².
    pub xyz: [f64; 3],
    /// Upper bound on each axis's standard error in the same units, assuming
    /// perfect correlation. Absent when a visible sample has no error estimate.
    pub xyz_error_upper_bound: Option<[f64; 3]>,
}

/// Integrate the energy spectrum against Seiza's CIE 1931 2° observer
/// over 380–780 nm. Retains negative flux samples, and requires complete
/// visible fluxes. Samples outside that range do not contribute. The result
/// has the source's measured chromaticity and flux scale.
pub fn gaia_dr4_xp_color(spectrum: &GaiaDr4Spectrum) -> Result<GaiaXpColor> {
    const FIRST_VISIBLE: usize = 5;
    const LAST_VISIBLE: usize = 45;
    let count = GaiaDr4Spectrum::WAVELENGTHS_NM.len();
    if spectrum.flux.len() != count || spectrum.flux_error.len() != count {
        return Err(Error::Color(format!(
            "Gaia DR4 XP requires {count} flux and error samples"
        )));
    }
    let flux = &spectrum.flux[FIRST_VISIBLE..=LAST_VISIBLE];
    let errors = &spectrum.flux_error[FIRST_VISIBLE..=LAST_VISIBLE];
    if flux
        .iter()
        .any(|sample| !sample.is_some_and(f32::is_finite))
    {
        return Err(Error::Color(
            "Gaia DR4 XP requires finite flux samples over 380–780 nm".into(),
        ));
    }
    if errors.iter().flatten().any(|e| !e.is_finite() || *e < 0.0) {
        return Err(Error::Color(
            "Gaia DR4 XP sample errors must be nonnegative and finite".into(),
        ));
    }
    let estimate_error = errors.iter().all(Option::is_some);
    let mut xyz = [0.0; 3];
    let mut bound = [0.0; 3];
    for (index, matching) in CIE_1931.windows(2).enumerate() {
        // Integrate the product of two linear functions exactly over each
        // 5 nm interval. An odd CIE knot is midway between two 10 nm XP samples.
        let (left, right) = (index / 2, index.div_ceil(2));
        let knots = |samples: &[Option<f32>]| {
            let a = f64::from(samples[left].unwrap_or(0.0));
            let b = f64::from(samples[right].unwrap_or(0.0));
            let c = f64::from(samples[left + 1].unwrap_or(0.0));
            [(a + b) / 2.0, (b + c) / 2.0]
        };
        let [flux0, flux1] = knots(flux);
        let [error0, error1] = knots(errors);
        for axis in 0..3 {
            let (c0, c1) = (matching[0].1[axis], matching[1].1[axis]);
            let w0 = (2.0 * c0 + c1) * (5.0 / 6.0);
            let w1 = (c0 + 2.0 * c1) * (5.0 / 6.0);
            xyz[axis] += w0 * flux0 + w1 * flux1;
            bound[axis] += w0 * error0 + w1 * error1;
        }
    }
    Ok(GaiaXpColor {
        xyz,
        xyz_error_upper_bound: estimate_error.then_some(bound),
    })
}

/// The step of the fit's sums, in nanometres: the colour-matching
/// functions are tabulated every 5 nm, and a filter's edge is a few
/// nanometres wide.
const FIT_STEP_NM: f64 = 1.0;

/// Bradford's cone response matrix (Lam 1985), by rows: the space a white
/// point is adapted in.
const BRADFORD: [[f64; 3]; 3] = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

/// What a colour-calibrated camera's red, green and blue are in CIE XYZ:
/// the matrix from a calibrated pixel to the light the eye would see, with
/// the calibration's white reference seen as white.
///
/// A calibration renders its white reference, a star like the Sun by
/// default, as equal red, green and blue. The matrix keeps that: it takes
/// `[1, 1, 1]` to the white of D65 with a luminance of 1, as the eye
/// adapted to the white reference would see it (Bradford's adaptation).
/// So it changes only hue and saturation, never the balance a calibration
/// set, and in any [`WorkingSpace`] each row of [`CameraMatrix::to_space`]
/// sums to 1.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraMatrix {
    to_xyz: [[f64; 3]; 3],
    fit_error: f64,
}

impl CameraMatrix {
    /// From calibrated red, green and blue to CIE XYZ, by rows.
    pub fn to_xyz(&self) -> [[f64; 3]; 3] {
        self.to_xyz
    }

    /// How far the channels' curves are from a mix of the colour-matching
    /// functions: the fit's root-mean-square residual over the functions'
    /// own, from 0 for a camera that sees colour as the eye does. The
    /// flat-topped, sharp-edged RGB filters astronomers use give about 0.4
    /// to 0.7; stars, whose spectra are smooth, still come out close to
    /// their true colours.
    pub fn fit_error(&self) -> f64 {
        self.fit_error
    }

    /// From calibrated red, green and blue to linear light in `space`, by
    /// rows. Each row sums to 1, so a pixel the calibration made neutral
    /// stays neutral and as bright.
    pub fn to_space(&self, space: WorkingSpace) -> [[f32; 3]; 3] {
        let from_xyz = invert(space.to_xyz().map(|row| row.map(f64::from)))
            .expect("a working space's primaries are independent");
        let rows = multiply(from_xyz, self.to_xyz);
        // The spaces' whites agree with D65 to a few parts in a million;
        // make the white exact.
        rows.map(|row| {
            let sum: f64 = row.iter().sum();
            row.map(|value| (value / sum) as f32)
        })
    }
}

/// The white of D65 with a luminance of 1, as the working spaces' matrices
/// give it.
fn d65() -> [f64; 3] {
    WorkingSpace::Srgb
        .to_xyz()
        .map(|row| row.iter().map(|value| f64::from(*value)).sum())
}

/// The [`CameraMatrix`] of `passbands`, whose calibration renders a source
/// that gives them `white` photons each as white.
pub(crate) fn camera_matrix(passbands: &[Passband; 3], white: [f64; 3]) -> Result<CameraMatrix> {
    if white
        .iter()
        .any(|photons| !photons.is_finite() || *photons <= 0.0)
    {
        return Err(Error::Color(
            "a camera matrix needs a white reference that every channel sees".into(),
        ));
    }
    // Each channel's response to light's energy, scaled so the white
    // reference gives 1 in every channel, as it does after calibration.
    let sensitivity = |nm: f64| -> [f64; 3] {
        std::array::from_fn(|channel| passbands[channel].response(nm) * nm / white[channel])
    };
    // The normal equations of `matching ≈ A · sensitivity`, over every
    // wavelength silicon sees: light the eye does not see should give no
    // colour either.
    let steps = ((SPAN_NM.1 - SPAN_NM.0) / FIT_STEP_NM) as usize;
    let wavelengths = (0..=steps).map(|step| SPAN_NM.0 + step as f64 * FIT_STEP_NM);
    let mut gram = [[0.0; 3]; 3];
    let mut cross = [[0.0; 3]; 3];
    for nm in wavelengths.clone() {
        let s = sensitivity(nm);
        let matching = color_matching(nm);
        for row in 0..3 {
            for column in 0..3 {
                gram[row][column] += s[row] * s[column];
                cross[row][column] += matching[row] * s[column];
            }
        }
    }
    let inverse = invert(gram).ok_or_else(|| {
        Error::Color("a camera matrix needs three channels that see different colours".into())
    })?;
    let fit = multiply(cross, inverse);
    let (mut residual, mut total) = (0.0, 0.0);
    for nm in wavelengths {
        let predicted = apply(fit, sensitivity(nm));
        for (matching, predicted) in color_matching(nm).into_iter().zip(predicted) {
            residual += (matching - predicted).powi(2);
            total += matching.powi(2);
        }
    }
    // The white reference as the fit sees it, adapted to D65.
    let white_xyz = apply(fit, [1.0; 3]);
    if !(white_xyz[1].is_finite() && white_xyz[1] > 0.0) {
        return Err(Error::Color(
            "the channels' curves give the white reference no luminance".into(),
        ));
    }
    let source = white_xyz.map(|axis| axis / white_xyz[1]);
    let adapt = bradford(source, d65());
    let to_xyz = multiply(adapt, fit).map(|row| row.map(|value| value / white_xyz[1]));
    Ok(CameraMatrix {
        to_xyz,
        fit_error: (residual / total).sqrt(),
    })
}

/// Bradford's adaptation from the white `source` to the white
/// `destination`, both with a luminance of 1.
fn bradford(source: [f64; 3], destination: [f64; 3]) -> [[f64; 3]; 3] {
    let from = apply(BRADFORD, source);
    let to = apply(BRADFORD, destination);
    let scale: [[f64; 3]; 3] = std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            if row == column {
                to[row] / from[row]
            } else {
                0.0
            }
        })
    });
    let back = invert(BRADFORD).expect("Bradford's matrix is invertible");
    multiply(back, multiply(scale, BRADFORD))
}

fn apply(matrix: [[f64; 3]; 3], vector: [f64; 3]) -> [f64; 3] {
    matrix.map(|row| row[0] * vector[0] + row[1] * vector[1] + row[2] * vector[2])
}

fn multiply(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| (0..3).map(|k| a[row][k] * b[k][column]).sum())
    })
}

/// The inverse of `m`; `None` when it has none.
fn invert(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let cofactor =
        |r0: usize, r1: usize, c0: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    let adjugate = [
        [
            cofactor(1, 2, 1, 2),
            -cofactor(0, 2, 1, 2),
            cofactor(0, 1, 1, 2),
        ],
        [
            -cofactor(1, 2, 0, 2),
            cofactor(0, 2, 0, 2),
            -cofactor(0, 1, 0, 2),
        ],
        [
            cofactor(1, 2, 0, 1),
            -cofactor(0, 2, 0, 1),
            cofactor(0, 1, 0, 1),
        ],
    ];
    let determinant: f64 = (0..3)
        .map(|column| m[0][column] * adjugate[column][0])
        .sum();
    let scale = m
        .iter()
        .flatten()
        .map(|value| value.abs())
        .fold(0.0, f64::max);
    if !determinant.is_finite() || determinant.abs() <= 1e-12 * scale.powi(3) {
        return None;
    }
    Some(adjugate.map(|row| row.map(|value| value / determinant)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectral::{Curve, SpectralModel};

    #[test]
    fn the_observer_sees_equal_energy_as_equal_x_y_and_z() {
        // The CIE scaled the functions so that light of equal energy at
        // every wavelength has X = Y = Z.
        let sums: [f64; 3] = std::array::from_fn(|axis| {
            (380..=780)
                .map(|nm| color_matching(f64::from(nm))[axis])
                .sum()
        });
        for axis in 0..3 {
            assert!((sums[axis] / sums[1] - 1.0).abs() < 1e-3, "{sums:?}");
        }
        assert_eq!(color_matching(555.0)[1], 1.0);
        assert_eq!(color_matching(379.0), [0.0; 3]);
        assert_eq!(color_matching(781.0), [0.0; 3]);
        // Halfway between two samples.
        let between = color_matching(597.5)[0];
        assert!(
            (between - (1.0567 + 1.0622) / 2.0).abs() < 1e-12,
            "{between}"
        );
    }

    /// A camera whose channels see light as the eye's x̄, ȳ and z̄ do,
    /// through a sensor of even efficiency.
    fn eye_camera() -> SpectralModel {
        let band = |axis: usize| {
            // The camera counts photons, so its filter is the function over
            // the wavelength.
            let points = (380..=780)
                .map(|nm| {
                    let nm = nm as f32;
                    let value = color_matching(f64::from(nm))[axis] / f64::from(nm) * 400.0;
                    (nm, value as f32)
                })
                .collect();
            Passband {
                filter: Curve::new(points).unwrap(),
                sensor: Curve::new(vec![(300.0, 1.0), (1100.0, 1.0)]).unwrap(),
                line_nm: None,
            }
        };
        let mut model = SpectralModel::chroma_rgb_imx571();
        model.passbands = [band(0), band(1), band(2)];
        model
    }

    /// The XYZ of a black body at `kelvin`, with a luminance of 1.
    fn black_body_xyz(kelvin: f64) -> [f64; 3] {
        let xyz: [f64; 3] = std::array::from_fn(|axis| {
            (380..=780)
                .map(|nm| {
                    let nm = f64::from(nm);
                    color_matching(nm)[axis] * super::super::black_body_density(nm, kelvin) / nm
                })
                .sum()
        });
        xyz.map(|axis| axis / xyz[1])
    }

    #[test]
    fn a_camera_that_sees_as_the_eye_does_needs_no_more_than_a_white_point() {
        let model = eye_camera();
        let matrix = model.camera_matrix(0.82).unwrap();
        assert!(matrix.fit_error() < 1e-3, "{}", matrix.fit_error());
        // The calibrated channels of a 3500 K black body, through the
        // matrix, are its XYZ as the eye adapted to the white star sees it.
        let kelvin = model.temperature(0.82);
        let channel = |kelvin: f64| -> [f64; 3] {
            model
                .passbands
                .each_ref()
                .map(|band| band.black_body_photons(kelvin))
        };
        let white = channel(kelvin);
        let warm = channel(3500.0);
        let calibrated: [f64; 3] = std::array::from_fn(|axis| warm[axis] / white[axis]);
        let seen = apply(matrix.to_xyz(), calibrated);
        let seen = seen.map(|axis| axis / seen[1]);
        let adapted = apply(
            bradford(black_body_xyz(kelvin), d65()),
            black_body_xyz(3500.0),
        );
        let adapted = adapted.map(|axis| axis / adapted[1]);
        for axis in 0..3 {
            assert!(
                (seen[axis] - adapted[axis]).abs() < 2e-3,
                "{seen:?} {adapted:?}"
            );
        }
    }

    #[test]
    fn white_stays_white_and_as_bright_in_every_space() {
        let matrix = SpectralModel::chroma_rgb_imx571()
            .camera_matrix(0.82)
            .unwrap();
        let white = apply(matrix.to_xyz(), [1.0; 3]);
        for (axis, d65) in white.iter().zip(d65()) {
            assert!((axis - d65).abs() < 1e-9, "{white:?}");
        }
        for space in [
            WorkingSpace::Srgb,
            WorkingSpace::DisplayP3,
            WorkingSpace::Rec2020,
        ] {
            for row in matrix.to_space(space) {
                assert!(
                    (row.iter().sum::<f32>() - 1.0).abs() < 1e-6,
                    "{space:?} {row:?}"
                );
            }
        }
    }

    #[test]
    fn a_red_filter_sees_a_red_deeper_than_srgb_has() {
        let matrix = SpectralModel::chroma_rgb_imx571()
            .camera_matrix(0.82)
            .unwrap();
        // Flat-topped filters with sharp edges are far from the eye's
        // rounded functions; smooth spectra still come out close, below.
        assert!(matrix.fit_error() < 0.75, "{}", matrix.fit_error());
        let to_srgb = matrix.to_space(WorkingSpace::Srgb);
        // Each channel is mostly its own primary.
        for (channel, row) in to_srgb.iter().enumerate() {
            let own = row[channel];
            assert!(
                row.iter()
                    .enumerate()
                    .all(|(other, value)| other == channel || own > *value),
                "{to_srgb:?}"
            );
        }
        // The camera's pure red is a deeper red than sRGB's own primary: a
        // channel of red light alone has a negative component in sRGB.
        let red = crate::space::apply(to_srgb, [1.0, 0.0, 0.0]);
        assert!(red.iter().any(|value| *value < 0.0), "{red:?}");
        // In Rec. 2020 it is closer to inside.
        let wide = crate::space::apply(matrix.to_space(WorkingSpace::Rec2020), [1.0, 0.0, 0.0]);
        let least = |color: [f32; 3]| color.into_iter().fold(f32::MAX, f32::min);
        assert!(least(wide) > least(red), "{wide:?} {red:?}");
    }

    #[test]
    fn stars_through_rgb_filters_come_out_near_their_true_colour() {
        // A star is close to a black body. Through Chroma's RGB filters and
        // the matrix, each comes out near what the eye, adapted to the white
        // star, would see: measured 0.013 in chromaticity at 3000 K, 0.004
        // at 4500 K, 0.001 at 6500 K, 0.005 at 10 000 K and 0.008 at
        // 20 000 K. Flat-topped filters see a cool star's spectrum
        // differently from the eye, which no matrix undoes; weighing the fit
        // by the white star's light does not help.
        let model = SpectralModel::chroma_rgb_imx571();
        let matrix = model.camera_matrix(0.82).unwrap();
        let white_kelvin = model.temperature(0.82);
        let photons = |kelvin: f64| {
            model
                .passbands
                .each_ref()
                .map(|band| band.black_body_photons(kelvin))
        };
        let white = photons(white_kelvin);
        let adapt = bradford(black_body_xyz(white_kelvin), d65());
        let chromaticity = |xyz: [f64; 3]| {
            let sum: f64 = xyz.iter().sum();
            [xyz[0] / sum, xyz[1] / sum]
        };
        let mut errors = Vec::new();
        for kelvin in [3000.0, 4500.0, 6500.0, 10_000.0, 20_000.0] {
            let star = photons(kelvin);
            let calibrated: [f64; 3] = std::array::from_fn(|axis| star[axis] / white[axis]);
            let seen = chromaticity(apply(matrix.to_xyz(), calibrated));
            let truth = chromaticity(apply(adapt, black_body_xyz(kelvin)));
            errors.push((kelvin, (seen[0] - truth[0]).hypot(seen[1] - truth[1])));
        }
        assert!(errors.iter().all(|(_, error)| *error < 0.015), "{errors:?}");
    }

    #[test]
    fn channels_that_see_the_same_light_have_no_matrix() {
        let mut model = SpectralModel::chroma_rgb_imx571();
        model.passbands[2] = model.passbands[1].clone();
        assert!(model.camera_matrix(0.82).is_err());
    }
}
