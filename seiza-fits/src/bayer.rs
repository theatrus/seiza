//! Bilinear debayering for one-shot-color camera FITS files.
//!
//! OSC cameras write the raw color filter array: each pixel carries only
//! one of R/G/B, laid out in a 2×2 mosaic named by the `BAYERPAT` header
//! (with optional `XBAYROFF`/`YBAYROFF` origin offsets). `ROWORDER` maps
//! that sensor pattern into storage order without moving any pixels.
//! Missing channel
//! samples are reconstructed by averaging every carrier of that channel
//! in the 3×3 neighborhood — bilinear interpolation, adequate for star
//! detection and display.

use rayon::prelude::*;

/// The stored row direction declared by the FITS `ROWORDER` keyword.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowOrder {
    TopDown,
    BottomUp,
}

impl RowOrder {
    /// Parse a `ROWORDER` value, allowing FITS padding and mixed case.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_uppercase().as_str() {
            "TOP-DOWN" => Some(Self::TopDown),
            "BOTTOM-UP" => Some(Self::BottomUp),
            _ => None,
        }
    }

    /// Canonical FITS `ROWORDER` spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TopDown => "TOP-DOWN",
            Self::BottomUp => "BOTTOM-UP",
        }
    }
}

/// The 2×2 color filter array layout, named by its origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BayerPattern {
    Rggb,
    Bggr,
    Grbg,
    Gbrg,
}

impl BayerPattern {
    /// Parse a `BAYERPAT` header value, as cameras and programs write it:
    /// in any case, padded, quoted or not, and with the four colors run
    /// together or apart (`RGGB`, `rggb`, `'RGGB '`, `R G G B`, `RG/GB`,
    /// `R-G-G-B`).
    pub fn parse(name: &str) -> Option<BayerPattern> {
        let letters: String = name
            .chars()
            .filter(|c| {
                !matches!(
                    c,
                    ' ' | '\t' | '\'' | '"' | '-' | '_' | '/' | ',' | ';' | ':'
                )
            })
            .flat_map(char::to_uppercase)
            .collect();
        match letters.as_str() {
            "RGGB" => Some(Self::Rggb),
            "BGGR" => Some(Self::Bggr),
            "GRBG" => Some(Self::Grbg),
            "GBRG" => Some(Self::Gbrg),
            _ => None,
        }
    }

    /// Canonical FITS `BAYERPAT` spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rggb => "RGGB",
            Self::Bggr => "BGGR",
            Self::Grbg => "GRBG",
            Self::Gbrg => "GBRG",
        }
    }

    /// Convert a top-left sensor pattern to the pattern at the first stored
    /// pixel. For bottom-up data, sensor row `height - 1` is stored first:
    /// even heights swap the two CFA rows; odd heights retain their phase.
    /// Origin offsets can be applied after this conversion.
    ///
    /// This is also its own inverse, for writing a stored pattern back to a
    /// FITS header. It never flips pixel data or changes image coordinates.
    pub fn in_row_order(self, row_order: RowOrder, height: usize) -> Self {
        if row_order == RowOrder::BottomUp && height > 0 && height.is_multiple_of(2) {
            match self {
                Self::Rggb => Self::Gbrg,
                Self::Bggr => Self::Grbg,
                Self::Grbg => Self::Bggr,
                Self::Gbrg => Self::Rggb,
            }
        } else {
            self
        }
    }

    /// Channel (0 = R, 1 = G, 2 = B) captured at pixel `(x, y)`, after
    /// applying the pattern origin offsets.
    fn channel_at(self, x: usize, y: usize, x_off: usize, y_off: usize) -> usize {
        let (col, row) = ((x + x_off) & 1, (y + y_off) & 1);
        match self {
            Self::Rggb => [[0, 1], [1, 2]][row][col],
            Self::Bggr => [[2, 1], [1, 0]][row][col],
            Self::Grbg => [[1, 0], [2, 1]][row][col],
            Self::Gbrg => [[1, 2], [0, 1]][row][col],
        }
    }
}

/// A word that is not `RGGB`, `BGGR`, `GRBG` or `GBRG`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseBayerPatternError {
    /// The word.
    pub word: String,
}

impl std::fmt::Display for ParseBayerPatternError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "unknown Bayer pattern `{}`: expected RGGB, BGGR, GRBG or GBRG",
            self.word
        )
    }
}

impl std::error::Error for ParseBayerPatternError {}

impl std::str::FromStr for BayerPattern {
    type Err = ParseBayerPatternError;

    /// Read a pattern as [`BayerPattern::parse`] reads a `BAYERPAT` value.
    fn from_str(word: &str) -> Result<Self, Self::Err> {
        Self::parse(word).ok_or_else(|| ParseBayerPatternError {
            word: word.to_owned(),
        })
    }
}

impl std::fmt::Display for BayerPattern {
    /// The spelling [`BayerPattern::as_str`] gives.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Interleaved 16-bit RGB image produced by [`debayer_rgb16`].
#[derive(Debug, Clone)]
pub struct RgbImage16 {
    pub width: usize,
    pub height: usize,
    /// `width * height * 3` samples, RGB interleaved, row-major
    pub data: Vec<u16>,
}

/// Interleaved linear floating-point RGB image produced by [`debayer_rgb_f32`].
#[derive(Debug, Clone)]
pub struct RgbImageF32 {
    pub width: usize,
    pub height: usize,
    /// `width * height * 3` samples, RGB interleaved, row-major
    pub data: Vec<f32>,
}

trait DebayerSample: Copy + Default {
    type Sum: Default;

    fn add(sum: &mut Self::Sum, value: Self);
    fn average(sum: Self::Sum, count: u32) -> Self;
}

impl DebayerSample for u16 {
    type Sum = u32;

    fn add(sum: &mut Self::Sum, value: Self) {
        *sum += u32::from(value);
    }

    fn average(sum: Self::Sum, count: u32) -> Self {
        (sum / count.max(1)) as u16
    }
}

impl DebayerSample for f32 {
    type Sum = f64;

    fn add(sum: &mut Self::Sum, value: Self) {
        *sum += f64::from(value);
    }

    fn average(sum: Self::Sum, count: u32) -> Self {
        (sum / f64::from(count.max(1))) as f32
    }
}

impl RgbImage16 {
    /// Collapse to luminance as `(R + 2G + B) / 4`.
    pub fn to_luma_u16(&self) -> Vec<u16> {
        self.data
            .par_chunks_exact(3)
            .with_min_len(1 << 14)
            .map(|px| ((px[0] as u32 + 2 * px[1] as u32 + px[2] as u32) / 4) as u16)
            .collect()
    }
}

/// Bilinear-debayer a raw CFA frame into interleaved RGB, in storage order.
/// For a sensor pattern with `ROWORDER`, first use [`BayerPattern::in_row_order`].
pub fn debayer_rgb16(
    mosaic: &[u16],
    width: usize,
    height: usize,
    pattern: BayerPattern,
    x_offset: usize,
    y_offset: usize,
) -> RgbImage16 {
    RgbImage16 {
        width,
        height,
        data: debayer_interleaved(mosaic, width, height, pattern, x_offset, y_offset),
    }
}

/// Bilinear-debayer a linear floating-point CFA frame into interleaved RGB.
///
/// This uses the same kernel and native-sample preservation as [`debayer_rgb16`]
/// without quantizing calibrated sensor values. The pattern and result are in
/// storage order; use [`BayerPattern::in_row_order`] for a sensor pattern.
pub fn debayer_rgb_f32(
    mosaic: &[f32],
    width: usize,
    height: usize,
    pattern: BayerPattern,
    x_offset: usize,
    y_offset: usize,
) -> RgbImageF32 {
    RgbImageF32 {
        width,
        height,
        data: debayer_interleaved(mosaic, width, height, pattern, x_offset, y_offset),
    }
}

/// Bilinear-debayer rows `first_row..` of a floating-point CFA frame into
/// `out`, which holds a whole number of interleaved RGB rows.
///
/// Each output row depends only on the mosaic, so callers can fill disjoint
/// bands of one image from several threads. The samples are exactly those
/// [`debayer_rgb_f32`] produces for the same rows.
///
/// # Panics
///
/// When `mosaic` is not `width * height` samples, `out` is not a whole number
/// of `width * 3` rows, or the band runs past the last row.
#[allow(clippy::too_many_arguments)]
pub fn debayer_rgb_f32_rows(
    mosaic: &[f32],
    width: usize,
    height: usize,
    pattern: BayerPattern,
    x_offset: usize,
    y_offset: usize,
    first_row: usize,
    out: &mut [f32],
) {
    debayer_rows(
        mosaic, width, height, pattern, x_offset, y_offset, first_row, out,
    );
}

/// Rows one rayon task debayers in [`debayer_interleaved`].
const BAND_ROWS: usize = 32;

/// Each output row depends only on the mosaic, so bands of rows debayer in
/// parallel into exactly the samples one pass over the image gives.
fn debayer_interleaved<T: DebayerSample + Send + Sync>(
    mosaic: &[T],
    width: usize,
    height: usize,
    pattern: BayerPattern,
    x_offset: usize,
    y_offset: usize,
) -> Vec<T> {
    assert_eq!(mosaic.len(), width * height);
    let mut data = vec![T::default(); width * height * 3];
    if width == 0 {
        return data;
    }
    data.par_chunks_mut(width * 3 * BAND_ROWS)
        .enumerate()
        .for_each(|(band, rows)| {
            debayer_rows(
                mosaic,
                width,
                height,
                pattern,
                x_offset,
                y_offset,
                band * BAND_ROWS,
                rows,
            );
        });
    data
}

/// The luminance of [`debayer_rgb16`]'s image, as [`RgbImage16::to_luma_u16`]
/// computes it, without holding the RGB image or passing over it twice.
///
/// Red and blue weigh the same in that luminance, `(r + 2g + b) / 4`, so an
/// interior pixel's value depends only on whether its site is green, and
/// [`luma_row_interior`] computes it with whole-number sums of the same
/// neighbors and the same flooring divisions as [`debayer_rows`]. Edge
/// pixels take [`debayer_edge_pixel`], as there.
pub(crate) fn debayer_luma16(
    mosaic: &[u16],
    width: usize,
    height: usize,
    pattern: BayerPattern,
    x_offset: usize,
    y_offset: usize,
) -> Vec<u16> {
    assert_eq!(mosaic.len(), width * height);
    let mut luma = vec![0u16; width * height];
    if width == 0 {
        return luma;
    }
    let edge = |x: usize, y: usize| {
        let mut px = [0u16; 3];
        debayer_edge_pixel(
            mosaic, width, height, pattern, x_offset, y_offset, x, y, &mut px,
        );
        luma_of(px)
    };
    luma.par_chunks_mut(width * BAND_ROWS)
        .enumerate()
        .for_each(|(band, rows)| {
            for (band_row, out) in rows.chunks_exact_mut(width).enumerate() {
                let y = band * BAND_ROWS + band_row;
                if y == 0 || y + 1 == height || width < 3 {
                    for (x, out) in out.iter_mut().enumerate() {
                        *out = edge(x, y);
                    }
                    continue;
                }
                let row = |y: usize| &mosaic[y * width..(y + 1) * width];
                let green_parity = usize::from(pattern.channel_at(0, y, x_offset, y_offset) != 1);
                luma_row_interior(row(y - 1), row(y), row(y + 1), green_parity, out);
                out[0] = edge(0, y);
                out[width - 1] = edge(width - 1, y);
            }
        });
    luma
}

fn luma_of(px: [u16; 3]) -> u16 {
    ((u32::from(px[0]) + 2 * u32::from(px[1]) + u32::from(px[2])) / 4) as u16
}

/// The luminance of a row's interior pixels, `out[1..width - 1]`, from the
/// rows above and below. Green sites are those whose column has the parity
/// `green_parity`. A green site's other two channels are the averages of its
/// left and right neighbors and of those above and below; a red or blue
/// site's are the averages of its four edge and four corner neighbors.
fn luma_row_interior(up: &[u16], mid: &[u16], down: &[u16], green_parity: usize, out: &mut [u16]) {
    let width = mid.len();
    for (x, out) in out.iter_mut().enumerate().take(width - 1).skip(1) {
        let at = |row: &[u16], x: usize| u32::from(row[x]);
        let centre = at(mid, x);
        let (left, right) = (at(mid, x - 1), at(mid, x + 1));
        let (above, below) = (at(up, x), at(down, x));
        let green = ((left + right) / 2 + 2 * centre + (above + below) / 2) / 4;
        let cross = (above + left + right + below) / 4;
        let corners = (at(up, x - 1) + at(up, x + 1) + at(down, x - 1) + at(down, x + 1)) / 4;
        let other = (centre + 2 * cross + corners) / 4;
        *out = if x & 1 == green_parity { green } else { other } as u16;
    }
}

/// Every carrier of a channel in the 3×3 neighborhood, averaged. Interior
/// pixels take a fixed shape by site: at a red or blue site the other two
/// channels sit on the four edge and four corner neighbors; at a green site
/// they sit left and right, and above and below. The sums run in the same
/// row-major neighbor order as the general case, so both paths agree exactly.
#[allow(clippy::too_many_arguments)]
fn debayer_rows<T: DebayerSample>(
    mosaic: &[T],
    width: usize,
    height: usize,
    pattern: BayerPattern,
    x_offset: usize,
    y_offset: usize,
    first_row: usize,
    out: &mut [T],
) {
    assert_eq!(mosaic.len(), width * height);
    if width == 0 {
        return;
    }
    let row_samples = width * 3;
    assert_eq!(out.len() % row_samples, 0, "output is not whole rows");
    let rows = out.len() / row_samples;
    assert!(first_row + rows <= height, "output runs past the last row");

    let average = |values: &[T]| {
        let mut sum = T::Sum::default();
        for &value in values {
            T::add(&mut sum, value);
        }
        T::average(sum, values.len() as u32)
    };
    for (band_row, out_row) in out.chunks_exact_mut(row_samples).enumerate() {
        let y = first_row + band_row;
        let interior_row = y > 0 && y + 1 < height;
        // Channels by column parity on this row and the rows above and below.
        let own = [
            pattern.channel_at(0, y, x_offset, y_offset),
            pattern.channel_at(1, y, x_offset, y_offset),
        ];
        let vertical = [
            pattern.channel_at(0, y + 1, x_offset, y_offset),
            pattern.channel_at(1, y + 1, x_offset, y_offset),
        ];
        for x in 0..width {
            let pixel = &mut out_row[x * 3..x * 3 + 3];
            if !interior_row || x == 0 || x + 1 == width {
                debayer_edge_pixel(
                    mosaic, width, height, pattern, x_offset, y_offset, x, y, pixel,
                );
                continue;
            }
            let at = |dx: isize, dy: isize| {
                mosaic[(y as isize + dy) as usize * width + (x as isize + dx) as usize]
            };
            let channel = own[x & 1];
            pixel[channel] = at(0, 0);
            if channel == 1 {
                // Green: the row's other color left and right, the
                // column's other color above and below.
                pixel[own[(x + 1) & 1]] = average(&[at(-1, 0), at(1, 0)]);
                pixel[vertical[x & 1]] = average(&[at(0, -1), at(0, 1)]);
            } else {
                pixel[1] = average(&[at(0, -1), at(-1, 0), at(1, 0), at(0, 1)]);
                pixel[2 - channel] = average(&[at(-1, -1), at(1, -1), at(-1, 1), at(1, 1)]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn debayer_edge_pixel<T: DebayerSample>(
    mosaic: &[T],
    width: usize,
    height: usize,
    pattern: BayerPattern,
    x_offset: usize,
    y_offset: usize,
    x: usize,
    y: usize,
    out: &mut [T],
) {
    let mut sums: [T::Sum; 3] = std::array::from_fn(|_| T::Sum::default());
    let mut counts = [0u32; 3];
    for ny in y.saturating_sub(1)..(y + 2).min(height) {
        for nx in x.saturating_sub(1)..(x + 2).min(width) {
            let channel = pattern.channel_at(nx, ny, x_offset, y_offset);
            T::add(&mut sums[channel], mosaic[ny * width + nx]);
            counts[channel] += 1;
        }
    }
    let own = pattern.channel_at(x, y, x_offset, y_offset);
    for (channel, (sum, count)) in sums.into_iter().zip(counts).enumerate() {
        out[channel] = if channel == own {
            mosaic[y * width + x]
        } else {
            T::average(sum, count)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pattern_is_read_however_it_is_written() {
        for written in [
            "RGGB",
            "rggb",
            " 'RGGB ' ",
            "\"RGGB\"",
            "R G G B",
            "RG/GB",
            "R-G-G-B",
            "r,g,g,b",
        ] {
            assert_eq!(
                BayerPattern::parse(written),
                Some(BayerPattern::Rggb),
                "{written}"
            );
        }
        assert_eq!(BayerPattern::parse("gb rg"), Some(BayerPattern::Gbrg));
        for not in ["", "MONO", "RGB", "RGGBX", "COLOR"] {
            assert_eq!(BayerPattern::parse(not), None, "{not}");
        }
    }

    #[test]
    fn a_bayer_pattern_is_parsed_and_displayed_as_a_word() {
        for pattern in [
            BayerPattern::Rggb,
            BayerPattern::Bggr,
            BayerPattern::Grbg,
            BayerPattern::Gbrg,
        ] {
            assert_eq!(pattern.to_string(), pattern.as_str());
            assert_eq!(pattern.to_string().parse(), Ok(pattern));
        }
        // As a header writes it, too.
        assert_eq!(" 'gb rg' ".parse(), Ok(BayerPattern::Gbrg));
        let error = "XTRANS".parse::<BayerPattern>().unwrap_err();
        assert_eq!(
            error,
            ParseBayerPatternError {
                word: "XTRANS".into()
            }
        );
        assert_eq!(
            error.to_string(),
            "unknown Bayer pattern `XTRANS`: expected RGGB, BGGR, GRBG or GBRG"
        );
        assert!("".parse::<BayerPattern>().is_err());
    }

    #[test]
    fn luma_by_bands_matches_the_luma_of_the_full_debayer() {
        // Heights that end mid-band, widths of one and two pixels, and every
        // pattern and offset.
        let mut state = 0x9e37_79b9u32;
        for (width, height) in [(37, 70), (1, 40), (2, 3), (64, 33)] {
            let mosaic: Vec<u16> = (0..width * height)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    state as u16
                })
                .collect();
            for pattern in [
                BayerPattern::Rggb,
                BayerPattern::Bggr,
                BayerPattern::Grbg,
                BayerPattern::Gbrg,
            ] {
                for (x_off, y_off) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let full = debayer_rgb16(&mosaic, width, height, pattern, x_off, y_off);
                    assert_eq!(
                        debayer_luma16(&mosaic, width, height, pattern, x_off, y_off),
                        full.to_luma_u16(),
                        "{width}x{height} {pattern:?} {x_off},{y_off}"
                    );
                }
            }
        }
    }

    #[test]
    fn pattern_parsing() {
        assert_eq!(BayerPattern::parse("RGGB"), Some(BayerPattern::Rggb));
        assert_eq!(BayerPattern::parse(" bggr "), Some(BayerPattern::Bggr));
        assert_eq!(BayerPattern::parse("XTRANS"), None);
    }

    #[test]
    fn row_order_parsing() {
        for order in [RowOrder::TopDown, RowOrder::BottomUp] {
            assert_eq!(RowOrder::parse(order.as_str()), Some(order));
        }
        assert_eq!(RowOrder::parse(" bottom-up "), Some(RowOrder::BottomUp));
        assert_eq!(RowOrder::parse("Top-Down"), Some(RowOrder::TopDown));
        assert_eq!(RowOrder::parse(""), None);
        assert_eq!(RowOrder::parse("SIDEWAYS"), None);
    }

    #[test]
    fn row_order_preserves_color_and_native_samples_in_both_kernels() {
        // Independent sensor layouts. Vary the stored values by position so
        // an accidental pixel flip cannot pass as a correctly colored field.
        for (pattern, sites) in [
            (BayerPattern::Rggb, [[0, 1], [1, 2]]),
            (BayerPattern::Bggr, [[2, 1], [1, 0]]),
            (BayerPattern::Grbg, [[1, 0], [2, 1]]),
            (BayerPattern::Gbrg, [[1, 2], [0, 1]]),
        ] {
            for height in [5, 6] {
                for order in [RowOrder::TopDown, RowOrder::BottomUp] {
                    for (x_off, y_off) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let width = 6;
                        let channels = (0..width * height)
                            .map(|i| {
                                let sensor_y = match order {
                                    RowOrder::TopDown => i / width,
                                    RowOrder::BottomUp => height - 1 - i / width,
                                };
                                sites[(sensor_y + y_off) % 2][(i % width + x_off) % 2]
                            })
                            .collect::<Vec<_>>();
                        let mosaic = channels
                            .iter()
                            .enumerate()
                            .map(|(i, &channel)| [1000, 2000, 3000][channel] + i as u16)
                            .collect::<Vec<_>>();
                        let floats = mosaic.iter().map(|&v| f32::from(v)).collect::<Vec<_>>();
                        let stored = pattern.in_row_order(order, height);
                        let rgb16 = debayer_rgb16(&mosaic, width, height, stored, x_off, y_off);
                        let rgb32 = debayer_rgb_f32(&floats, width, height, stored, x_off, y_off);
                        for (i, &own) in channels.iter().enumerate() {
                            assert_eq!(rgb16.data[3 * i + own], mosaic[i]);
                            assert_eq!(rgb32.data[3 * i + own], floats[i]);
                            for channel in 0..3 {
                                let base = [1000, 2000, 3000][channel];
                                assert!((base..base + 36).contains(&rgb16.data[3 * i + channel]));
                                assert!(
                                    (f32::from(base)..f32::from(base + 36))
                                        .contains(&rgb32.data[3 * i + channel])
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn flat_color_field_reconstructs_exactly() {
        // A flat scene of R=4000, G=2000, B=1000 sampled through an RGGB
        // mosaic must debayer back to the flat scene everywhere
        let (w, h) = (8, 6);
        let mut mosaic = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                mosaic[y * w + x] = match (y & 1, x & 1) {
                    (0, 0) => 4000,
                    (0, 1) | (1, 0) => 2000,
                    (1, 1) => 1000,
                    _ => unreachable!(),
                };
            }
        }
        let rgb = debayer_rgb16(&mosaic, w, h, BayerPattern::Rggb, 0, 0);
        for px in rgb.data.as_chunks::<3>().0.iter() {
            assert_eq!(px, &[4000, 2000, 1000]);
        }
        let luma = rgb.to_luma_u16();
        assert!(luma.iter().all(|&v| v == (4000 + 2 * 2000 + 1000) / 4));
    }

    #[test]
    fn offsets_shift_the_pattern() {
        // With a (1, 1) offset, RGGB behaves like BGGR at the origin
        assert_eq!(BayerPattern::Rggb.channel_at(0, 0, 1, 1), 2);
        assert_eq!(BayerPattern::Bggr.channel_at(0, 0, 0, 0), 2);
    }

    #[test]
    fn integer_and_float_kernels_preserve_all_native_color_sites() {
        let integers = (0_u16..16).collect::<Vec<_>>();
        let floats = integers
            .iter()
            .map(|&value| f32::from(value))
            .collect::<Vec<_>>();
        let integer_rgb = debayer_rgb16(&integers, 4, 4, BayerPattern::Rggb, 0, 0);
        let float_rgb = debayer_rgb_f32(&floats, 4, 4, BayerPattern::Rggb, 0, 0);

        for y in 0..4 {
            for x in 0..4 {
                let channel = BayerPattern::Rggb.channel_at(x, y, 0, 0);
                let output = (y * 4 + x) * 3 + channel;
                let input = y * 4 + x;
                assert_eq!(integer_rgb.data[output], integers[input]);
                assert_eq!(float_rgb.data[output], floats[input]);
            }
        }
    }

    /// The original per-neighbor kernel, kept as the reference the fast
    /// interior path must match sample for sample.
    fn reference_debayer(
        mosaic: &[f32],
        width: usize,
        height: usize,
        pattern: BayerPattern,
        x_offset: usize,
        y_offset: usize,
    ) -> Vec<f32> {
        let mut data = vec![0.0; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                debayer_edge_pixel(
                    mosaic,
                    width,
                    height,
                    pattern,
                    x_offset,
                    y_offset,
                    x,
                    y,
                    &mut data[(y * width + x) * 3..(y * width + x) * 3 + 3],
                );
            }
        }
        data
    }

    #[test]
    fn parallel_bands_match_one_serial_pass() {
        let mut state = 0x2545_f491_u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        // Heights that end the bands part way, and odd widths.
        for (width, height) in [(0, 0), (1, 40), (5, 70), (33, 97), (64, 65)] {
            let integers = (0..width * height)
                .map(|_| next() as u16)
                .collect::<Vec<_>>();
            let floats = (0..width * height)
                .map(|_| match next() % 23 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => -0.0,
                    _ => (next() % 65_536) as f32 * 0.37 + 0.1,
                })
                .collect::<Vec<_>>();
            for pattern in [BayerPattern::Rggb, BayerPattern::Gbrg] {
                for (x_offset, y_offset) in [(0, 0), (1, 1)] {
                    let mut serial = vec![0_u16; width * height * 3];
                    debayer_rows(
                        &integers,
                        width,
                        height,
                        pattern,
                        x_offset,
                        y_offset,
                        0,
                        &mut serial,
                    );
                    let rgb = debayer_rgb16(&integers, width, height, pattern, x_offset, y_offset);
                    assert_eq!(rgb.data, serial, "{width}x{height} {pattern:?}");
                    let luma = serial
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|px| ((px[0] as u32 + 2 * px[1] as u32 + px[2] as u32) / 4) as u16)
                        .collect::<Vec<_>>();
                    assert_eq!(rgb.to_luma_u16(), luma, "{width}x{height} {pattern:?}");

                    let mut serial = vec![0.0_f32; width * height * 3];
                    debayer_rows(
                        &floats,
                        width,
                        height,
                        pattern,
                        x_offset,
                        y_offset,
                        0,
                        &mut serial,
                    );
                    let rgb = debayer_rgb_f32(&floats, width, height, pattern, x_offset, y_offset);
                    assert_eq!(
                        rgb.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        serial.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{width}x{height} {pattern:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn interior_kernel_and_bands_match_the_reference_exactly() {
        let mut state = 0x9e37_79b9_u32;
        for (width, height) in [(1, 1), (2, 2), (3, 2), (7, 5), (16, 9), (33, 17)] {
            let mosaic = (0..width * height)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    (state % 65_536) as f32 * 0.37 + 0.1
                })
                .collect::<Vec<_>>();
            for pattern in [
                BayerPattern::Rggb,
                BayerPattern::Bggr,
                BayerPattern::Grbg,
                BayerPattern::Gbrg,
            ] {
                for (x_offset, y_offset) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let expected =
                        reference_debayer(&mosaic, width, height, pattern, x_offset, y_offset);
                    let whole =
                        debayer_rgb_f32(&mosaic, width, height, pattern, x_offset, y_offset);
                    assert_eq!(
                        whole.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{width}x{height} {pattern:?} offset ({x_offset}, {y_offset})"
                    );
                    let mut banded = vec![0.0; width * height * 3];
                    for (band, rows) in banded.chunks_mut(width * 3 * 2).enumerate() {
                        debayer_rgb_f32_rows(
                            &mosaic,
                            width,
                            height,
                            pattern,
                            x_offset,
                            y_offset,
                            band * 2,
                            rows,
                        );
                    }
                    assert_eq!(banded, whole.data);
                }
            }
        }
    }
}
