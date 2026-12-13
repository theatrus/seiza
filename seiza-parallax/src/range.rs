//! The range of the display values a video is made from and written in.
//!
//! A stretched image's values run from 0 to 1, black to white. An HDR
//! image's go on above white: 1 is still the white of a page, SDR white,
//! and a star's core or a bright nebula rises to the image's peak.
//!
//! The renderer's light, [`crate::light`], is that of a screen blend, which
//! is only defined from 0 to 1. So an HDR image is brought into that range
//! before anything is made of it, and each frame is brought back out:
//! values up to a knee stay as they are, so the stars and the dust are
//! found as they are in an SDR image, and the values above the knee are
//! spread evenly over what is left below 1. An 8-bit frame of an HDR video
//! is that compressed image, which is what an SDR screen can show of it.

use image::Rgb32FImage;
use rayon::prelude::*;

/// The display value up to which an HDR image's values are kept as they
/// are when it is brought into 0 to 1.
const KNEE: f32 = 0.75;

/// The range of an image's display values: SDR, from 0 to 1, or HDR, from
/// 0 to a peak above 1, where 1 is SDR white.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisplayRange {
    peak: f32,
}

impl Default for DisplayRange {
    fn default() -> Self {
        Self::SDR
    }
}

impl DisplayRange {
    /// Values from 0 to 1.
    pub const SDR: Self = Self { peak: 1.0 };

    /// Values from 0 to `peak`, where 1 is SDR white. A peak that is not
    /// above 1, or is not a number, is [`Self::SDR`].
    pub fn hdr(peak: f32) -> Self {
        if peak.is_finite() && peak > 1.0 {
            Self { peak }
        } else {
            Self::SDR
        }
    }

    /// The brightest display value: 1 for SDR.
    pub fn peak(self) -> f32 {
        self.peak
    }

    /// Whether values rise above SDR white.
    pub fn is_hdr(self) -> bool {
        self.peak > 1.0
    }

    /// Display value `value` as the renderer works on it, from 0 to 1:
    /// unchanged for SDR and below the knee; above it, in proportion to
    /// how far it is toward the peak.
    pub fn compressed(self, value: f32) -> f32 {
        if !self.is_hdr() || value.is_nan() || value <= KNEE {
            return value;
        }
        KNEE + (value.min(self.peak) - KNEE) * (1.0 - KNEE) / (self.peak - KNEE)
    }

    /// The display value the renderer's `value` stands for: the inverse of
    /// [`Self::compressed`].
    pub fn expanded(self, value: f32) -> f32 {
        if !self.is_hdr() || value.is_nan() || value <= KNEE {
            return value;
        }
        KNEE + (value.min(1.0) - KNEE) * (self.peak - KNEE) / (1.0 - KNEE)
    }

    /// `image` with every value [`Self::compressed`]; an SDR image as it
    /// is.
    pub(crate) fn compressed_image(self, image: &Rgb32FImage) -> Rgb32FImage {
        let mut out = image.clone();
        if self.is_hdr() {
            out.par_iter_mut()
                .for_each(|value| *value = self.compressed(*value));
        }
        out
    }
}

/// The stars of `picture` over its `starless` image, both in display values
/// of `range`: what a screen blend over the starless image needs to give
/// the picture, from 0 to 1, which is the stars image
/// [`crate::Parallax::prepare`] takes. For a program that keeps the stars
/// on layers of their own rather than as a screened image.
///
/// A star cannot darken the picture, so a sample darker than its starless
/// one has no star, and nothing shows over a starless sample at the peak.
///
/// # Panics
///
/// When the two images differ in size.
pub fn unscreened(
    picture: &Rgb32FImage,
    starless: &Rgb32FImage,
    range: DisplayRange,
) -> Rgb32FImage {
    assert_eq!(
        picture.dimensions(),
        starless.dimensions(),
        "the picture and its starless image differ in size"
    );
    let data: Vec<f32> = picture
        .as_raw()
        .par_iter()
        .zip(starless.as_raw().par_iter())
        .map(|(&picture, &starless)| {
            let (picture, starless) = (range.compressed(picture), range.compressed(starless));
            // The comparisons are false for a NaN, which is dark.
            if starless < 1.0 && picture > starless {
                (1.0 - (1.0 - picture.min(1.0)) / (1.0 - starless.max(0.0))).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    Rgb32FImage::from_raw(picture.width(), picture.height(), data)
        .expect("as many samples as the picture has")
}

/// The red, green and blue an image's values are of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Primaries {
    /// sRGB's, which are BT.709's.
    #[default]
    Srgb,
    /// Display P3's, with a D65 white.
    DisplayP3,
    /// BT.2020's.
    Rec2020,
}

impl Primaries {
    /// The matrix that takes linear light of these primaries to BT.2020's.
    pub(crate) fn to_rec2020(self) -> [[f32; 3]; 3] {
        match self {
            Self::Srgb => [
                [0.627_404, 0.329_283, 0.043_313],
                [0.069_097, 0.919_540, 0.011_362],
                [0.016_391, 0.088_013, 0.895_595],
            ],
            Self::DisplayP3 => [
                [0.753_833, 0.198_597, 0.047_570],
                [0.045_744, 0.941_777, 0.012_479],
                [-0.001_210, 0.017_602, 0.983_609],
            ],
            Self::Rec2020 => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }
}

/// The light of display value `value` on the sRGB curve, carried on above
/// white: 1 is SDR white's light.
pub(crate) fn srgb_light(value: f32) -> f32 {
    if value <= 0.040_45 {
        value.max(0.0) / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

/// The luminance of SDR white in an HDR video, in candelas a square metre,
/// as BT.2408 has it.
pub const SDR_WHITE_NITS: f32 = 203.0;

/// The PQ (SMPTE ST 2084) signal, from 0 to 1, of a luminance in candelas
/// a square metre, up to 10,000.
pub(crate) fn pq_signal(nits: f32) -> f32 {
    const M1: f32 = 2610.0 / 16384.0;
    const M2: f32 = 2523.0 / 4096.0 * 128.0;
    const C1: f32 = 3424.0 / 4096.0;
    const C2: f32 = 2413.0 / 4096.0 * 32.0;
    const C3: f32 = 2392.0 / 4096.0 * 32.0;
    let light = (nits.max(0.0) / 10_000.0).min(1.0).powf(M1);
    ((C1 + C2 * light) / (1.0 + C3 * light)).powf(M2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_sdr_range_changes_nothing() {
        let range = DisplayRange::SDR;
        for value in [0.0, 0.3, 0.9, 1.0] {
            assert_eq!(range.compressed(value), value);
            assert_eq!(range.expanded(value), value);
        }
        assert_eq!(DisplayRange::hdr(0.5), DisplayRange::SDR);
        assert_eq!(DisplayRange::hdr(f32::NAN), DisplayRange::SDR);
        assert!(!DisplayRange::default().is_hdr());
    }

    #[test]
    fn an_hdr_range_is_brought_into_one_and_back() {
        let range = DisplayRange::hdr(2.5);
        // Below the knee nothing changes, so stars are found as in SDR.
        assert_eq!(range.compressed(0.4), 0.4);
        assert_eq!(range.compressed(KNEE), KNEE);
        // The peak is white, and the values between keep their order.
        assert!((range.compressed(2.5) - 1.0).abs() < 1e-6);
        assert!(range.compressed(1.0) > KNEE && range.compressed(1.0) < range.compressed(2.0));
        assert_eq!(range.compressed(9.0), range.compressed(2.5));
        for value in [0.0, 0.2, 0.75, 0.9, 1.0, 1.7, 2.5] {
            let back = range.expanded(range.compressed(value));
            assert!((back - value).abs() < 1e-5, "{value} came back as {back}");
        }
    }

    #[test]
    fn the_stars_are_what_a_screen_blend_needs_over_the_starless_image() {
        let image = |values: [f32; 6]| Rgb32FImage::from_raw(2, 1, values.to_vec()).unwrap();
        for range in [DisplayRange::SDR, DisplayRange::hdr(3.0)] {
            let peak = range.peak();
            let starless = image([0.2, 0.5, 0.0, peak, 0.4, 0.3]);
            let stars_were = [0.5, 0.0, 1.0, 0.7, 0.25, 0.0];
            // The picture is the stars screened over the starless image,
            // in the range the renderer works in.
            let mut picture = [0.0; 6];
            for at in 0..6 {
                let under = range.compressed(starless.as_raw()[at]);
                picture[at] = range.expanded(1.0 - (1.0 - under) * (1.0 - stars_were[at]));
            }
            let stars = unscreened(&image(picture), &starless, range);
            for (at, (&found, was)) in stars.as_raw().iter().zip(stars_were).enumerate() {
                // Over the peak nothing shows, so no star is found there.
                let expected = if starless.as_raw()[at] >= peak {
                    0.0
                } else {
                    was
                };
                assert!((found - expected).abs() < 1e-5, "sample {at}: {found}");
            }
        }
        // A picture darker than its starless image has no stars there, and
        // neither has a sample that is not a number.
        let darker = unscreened(&image([0.1; 6]), &image([0.3; 6]), DisplayRange::SDR);
        assert!(darker.as_raw().iter().all(|&value| value == 0.0));
        let blank = unscreened(&image([f32::NAN; 6]), &image([0.3; 6]), DisplayRange::SDR);
        assert!(blank.as_raw().iter().all(|&value| value == 0.0));
    }

    #[test]
    fn primaries_keep_white_white() {
        for primaries in [Primaries::Srgb, Primaries::DisplayP3, Primaries::Rec2020] {
            for row in primaries.to_rec2020() {
                let sum: f32 = row.iter().sum();
                assert!((sum - 1.0).abs() < 1e-4, "{primaries:?}: {sum}");
            }
        }
    }

    #[test]
    fn the_pq_signal_matches_its_known_levels() {
        // ST 2084's levels: 100 nits is near 0.508 and 1,000 near 0.752.
        assert!(pq_signal(0.0) < 1e-6);
        assert!((pq_signal(100.0) - 0.508).abs() < 2e-3);
        assert!((pq_signal(1_000.0) - 0.752).abs() < 2e-3);
        assert!((pq_signal(10_000.0) - 1.0).abs() < 1e-5);
        assert_eq!(pq_signal(20_000.0), pq_signal(10_000.0));
        // sRGB's curve carries on above white.
        assert!((srgb_light(1.0) - 1.0).abs() < 1e-6);
        assert!(srgb_light(1.5) > 2.0);
    }
}
