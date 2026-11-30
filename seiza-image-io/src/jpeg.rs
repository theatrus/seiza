//! JPEG for finished pictures: an SDR JPEG, and a JPEG with a gain map for
//! an HDR picture.
//!
//! [`save_jpeg`] writes display-encoded red, green and blue as an 8-bit
//! JPEG with an ICC profile.
//!
//! [`save_gain_map_jpeg`] writes an HDR picture as a JPEG any reader
//! shows as SDR and an HDR reader shows as HDR. The file holds two JPEGs:
//! the SDR rendition, and after it a gray gain map that says how much
//! brighter each pixel of the HDR picture is. An HDR reader multiplies the
//! SDR rendition by as much of the gain as its display has headroom for.
//! The metadata is written twice, for the two kinds of reader there are:
//! Adobe's gain map XMP (`hdrgm`, which Android's Ultra HDR reads) and ISO
//! 21496-1, and the two images are listed in a Multi-Picture Format
//! segment.
//!
//! [`SdrRendition`] makes the SDR rendition and the gain together, so the
//! HDR picture is the SDR one times the gain exactly, before either is
//! rounded to 8 bits.

use crate::Error;
use image::ImageEncoder;
use image::codecs::jpeg::JpegEncoder;
use std::io::Write;
use std::path::Path;

/// How a JPEG is encoded.
#[derive(Clone, Copy, Debug)]
pub struct JpegOptions<'a> {
    /// From 1 (smallest file) to 100 (closest to the samples).
    pub quality: u8,
    /// The ICC profile of the samples' space, embedded when there is one.
    /// A reader takes a JPEG with none to be sRGB.
    pub profile: Option<&'a [u8]>,
}

impl Default for JpegOptions<'_> {
    fn default() -> Self {
        Self {
            quality: 95,
            profile: None,
        }
    }
}

/// The sRGB curve's signal for linear light from 0 to 1.
pub fn srgb_encode(linear: f32) -> f32 {
    let linear = linear.clamp(0.0, 1.0);
    if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

/// The linear light of an sRGB signal from 0 to 1.
pub fn srgb_decode(signal: f32) -> f32 {
    let signal = signal.clamp(0.0, 1.0);
    if signal <= 0.040_45 {
        signal / 12.92
    } else {
        ((signal + 0.055) / 1.055).powf(2.4)
    }
}

fn eight_bits(value: f32) -> u8 {
    if value.is_finite() {
        (value.clamp(0.0, 1.0) * 255.0).round() as u8
    } else {
        0
    }
}

fn encoded(
    path: &Path,
    samples: &[u8],
    width: usize,
    height: usize,
    color: image::ExtendedColorType,
    options: &JpegOptions<'_>,
) -> Result<Vec<u8>, Error> {
    let (Ok(wide), Ok(high)) = (u32::try_from(width), u32::try_from(height)) else {
        return Err(Error::save(path, "it is too large for a JPEG"));
    };
    if wide > 65_535 || high > 65_535 {
        return Err(Error::save(
            path,
            "a JPEG holds at most 65,535 pixels a side",
        ));
    }
    let mut bytes = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut bytes, options.quality.clamp(1, 100));
    if let Some(profile) = options.profile {
        encoder
            .set_icc_profile(profile.to_vec())
            .map_err(|error| Error::save(path, error.to_string()))?;
    }
    encoder
        .write_image(samples, wide, high, color)
        .map_err(|error| Error::save(path, error.to_string()))?;
    Ok(bytes)
}

fn checked(path: &Path, width: usize, height: usize, samples: usize) -> Result<(), Error> {
    if width == 0 || height == 0 || samples != width * height * 3 {
        return Err(Error::save(path, "its samples do not fill its size"));
    }
    Ok(())
}

/// Writes `rgb`, `width` by `height` pixels of red, green and blue
/// interleaved on their display curve, from 0 to 1, as an 8-bit JPEG. A
/// sample outside 0 to 1 is held to it, and one that is not a number is
/// black. Written atomically.
pub fn save_jpeg(
    path: &Path,
    width: usize,
    height: usize,
    rgb: &[f32],
    options: &JpegOptions<'_>,
) -> Result<(), Error> {
    checked(path, width, height, rgb.len())?;
    let samples: Vec<u8> = rgb.iter().map(|value| eight_bits(*value)).collect();
    let bytes = encoded(
        path,
        &samples,
        width,
        height,
        image::ExtendedColorType::Rgb8,
        options,
    )?;
    crate::write_raster_atomic(path, |writer| Ok(writer.write_all(&bytes)?))
}

/// What a gain map adds to both renditions before it divides them, so a
/// black pixel has a gain: 1/64, as Adobe's and Android's writers use.
pub const GAIN_OFFSET: f32 = 1.0 / 64.0;

/// Where the SDR rendition starts to compress the HDR picture: values
/// beneath this share of SDR white are the same in both.
pub const SDR_KNEE: f32 = 0.8;

/// The SDR rendition of an HDR picture, with the gain that gives the HDR
/// picture back.
///
/// A pixel whose largest channel is at most [`SDR_KNEE`] is the same in
/// both. Above it, the largest channel is compressed toward SDR white
/// along a curve that leaves the knee at the HDR picture's slope and
/// never passes white, and the other channels are scaled with it, so no
/// channel clips and the pixel keeps its hue. With [`GAIN_OFFSET`] `k`,
/// every channel satisfies `hdr + k = (sdr + k) × gain`.
#[derive(Clone, Debug, PartialEq)]
pub struct SdrRendition {
    /// Linear red, green and blue interleaved, from 0 to 1.
    pub sdr: Vec<f32>,
    /// One gain per pixel, at least 1.
    pub gain: Vec<f32>,
}

impl SdrRendition {
    /// The rendition of `hdr`: linear red, green and blue interleaved, in
    /// the primaries the JPEG is written in, where 1 is SDR white. A
    /// sample below 0, or one that is not a number, is black.
    pub fn of(hdr: &[f32]) -> Self {
        let pixels = hdr.as_chunks::<3>().0;
        let mut sdr = Vec::with_capacity(pixels.len() * 3);
        let mut gain = Vec::with_capacity(pixels.len());
        for pixel in pixels {
            let pixel = pixel.map(|value| {
                if value.is_finite() {
                    value.max(0.0)
                } else {
                    0.0
                }
            });
            let most = pixel[0].max(pixel[1]).max(pixel[2]);
            let factor = (most + GAIN_OFFSET) / (compressed(most) + GAIN_OFFSET);
            gain.push(factor);
            sdr.extend(
                pixel.map(|value| ((value + GAIN_OFFSET) / factor - GAIN_OFFSET).clamp(0.0, 1.0)),
            );
        }
        Self { sdr, gain }
    }

    /// The largest gain of any pixel: how many times SDR white the
    /// brightest part of the HDR picture needs.
    pub fn largest_gain(&self) -> f32 {
        self.gain.iter().copied().fold(1.0, f32::max)
    }
}

/// The SDR value of an HDR value: itself up to the knee, then compressed
/// toward 1.
fn compressed(value: f32) -> f32 {
    if value <= SDR_KNEE {
        return value;
    }
    let room = 1.0 - SDR_KNEE;
    SDR_KNEE + room * (1.0 - (-(value - SDR_KNEE) / room).exp())
}

/// How [`save_gain_map_jpeg`] encodes.
#[derive(Clone, Copy, Debug)]
pub struct GainMapJpegOptions<'a> {
    /// The SDR rendition's encoding. Its profile is of the primaries the
    /// HDR samples are in, on the sRGB curve: sRGB's, or Display P3's.
    pub base: JpegOptions<'a>,
    /// The gain map's quality, from 1 to 100.
    pub map_quality: u8,
}

impl Default for GainMapJpegOptions<'_> {
    fn default() -> Self {
        Self {
            base: JpegOptions::default(),
            map_quality: 90,
        }
    }
}

/// What [`save_gain_map_jpeg`] wrote.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GainMapWritten {
    /// The headroom, in stops above SDR white, a display needs to show the
    /// HDR picture in full: the file's `HDRCapacityMax`. 0 when the
    /// picture has nothing above SDR white.
    pub headroom_stops: f32,
}

/// Writes `hdr`, `width` by `height` pixels of linear red, green and blue
/// interleaved where 1 is SDR white, as a JPEG with a gain map: the SDR
/// rendition [`SdrRendition`] makes, on the sRGB curve, and a gray gain
/// map of the picture's size. The gain map holds the base-2 logarithm of
/// each pixel's gain, from 0 to the largest in the picture, at 8 bits.
/// Written atomically.
pub fn save_gain_map_jpeg(
    path: &Path,
    width: usize,
    height: usize,
    hdr: &[f32],
    options: &GainMapJpegOptions<'_>,
) -> Result<GainMapWritten, Error> {
    checked(path, width, height, hdr.len())?;
    let rendition = SdrRendition::of(hdr);
    // A picture with nothing above the knee still gets a map, of a range
    // wide enough to divide by.
    let stops = rendition.largest_gain().log2().max(0.0);
    let range = stops.max(1.0e-3);
    let base: Vec<u8> = rendition
        .sdr
        .iter()
        .map(|value| eight_bits(srgb_encode(*value)))
        .collect();
    let map: Vec<u8> = rendition
        .gain
        .iter()
        .map(|gain| eight_bits(gain.log2() / range))
        .collect();
    let metadata = GainMapMetadata {
        log2_max: range,
        capacity_max: stops,
    };
    let primary = encoded(
        path,
        &base,
        width,
        height,
        image::ExtendedColorType::Rgb8,
        &options.base,
    )?;
    let secondary = encoded(
        path,
        &map,
        width,
        height,
        image::ExtendedColorType::L8,
        &JpegOptions {
            quality: options.map_quality,
            profile: None,
        },
    )?;
    let bytes =
        joined(&primary, &secondary, &metadata).map_err(|message| Error::save(path, message))?;
    crate::write_raster_atomic(path, |writer| Ok(writer.write_all(&bytes)?))?;
    Ok(GainMapWritten {
        headroom_stops: stops,
    })
}

/// A gain map's numbers. Its least gain is 1 (a logarithm of 0), its gamma
/// 1, and both offsets [`GAIN_OFFSET`].
#[derive(Clone, Copy, Debug)]
struct GainMapMetadata {
    /// The base-2 logarithm of the gain a map value of 255 stands for.
    log2_max: f32,
    /// The headroom, in stops, at which the whole gain is applied.
    capacity_max: f32,
}

const XMP_HEADER: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const ISO_HEADER: &[u8] = b"urn:iso:std:iso:ts:21496:-1\0";
const MPF_HEADER: &[u8] = b"MPF\0";

/// One JPEG marker segment: the marker, its length, and its bytes.
fn segment(marker: u8, parts: &[&[u8]]) -> Result<Vec<u8>, String> {
    let length: usize = 2 + parts.iter().map(|part| part.len()).sum::<usize>();
    let length = u16::try_from(length).map_err(|_| "a metadata segment is too long")?;
    let mut bytes = vec![0xFF, marker];
    bytes.extend(length.to_be_bytes());
    for part in parts {
        bytes.extend_from_slice(part);
    }
    Ok(bytes)
}

/// The XMP of the SDR rendition: it has a gain map, `map_length` bytes
/// long, after it.
fn primary_xmp(map_length: usize) -> String {
    format!(
        concat!(
            r#"<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 5.1.2">"#,
            r#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">"#,
            r#"<rdf:Description xmlns:Container="http://ns.google.com/photos/1.0/container/" "#,
            r#"xmlns:Item="http://ns.google.com/photos/1.0/container/item/" "#,
            r#"xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0">"#,
            r#"<Container:Directory><rdf:Seq>"#,
            r#"<rdf:li rdf:parseType="Resource">"#,
            r#"<Container:Item Item:Semantic="Primary" Item:Mime="image/jpeg"/></rdf:li>"#,
            r#"<rdf:li rdf:parseType="Resource">"#,
            r#"<Container:Item Item:Semantic="GainMap" Item:Mime="image/jpeg" "#,
            r#"Item:Length="{}"/></rdf:li>"#,
            r#"</rdf:Seq></Container:Directory>"#,
            r#"</rdf:Description></rdf:RDF></x:xmpmeta>"#
        ),
        map_length
    )
}

/// The XMP of the gain map: Adobe's gain map metadata.
fn map_xmp(metadata: &GainMapMetadata) -> String {
    format!(
        concat!(
            r#"<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 5.1.2">"#,
            r#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">"#,
            r#"<rdf:Description xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" "#,
            r#"hdrgm:Version="1.0" hdrgm:GainMapMin="0" hdrgm:GainMapMax="{max}" "#,
            r#"hdrgm:Gamma="1" hdrgm:OffsetSDR="{offset}" hdrgm:OffsetHDR="{offset}" "#,
            r#"hdrgm:HDRCapacityMin="0" hdrgm:HDRCapacityMax="{capacity}" "#,
            r#"hdrgm:BaseRenditionIsHDR="False"/>"#,
            r#"</rdf:RDF></x:xmpmeta>"#
        ),
        max = metadata.log2_max,
        offset = GAIN_OFFSET,
        capacity = metadata.capacity_max.max(metadata.log2_max.min(1.0e-3)),
    )
}

/// The denominator ISO 21496-1's fractions are written with.
const ISO_DENOMINATOR: u32 = 1_000_000;

/// ISO 21496-1's version alone, which the SDR rendition carries to say a
/// gain map follows.
fn iso_version() -> Vec<u8> {
    // The minimum version and the writer's version, both 0.
    vec![0, 0, 0, 0]
}

/// ISO 21496-1's gain map metadata, for a map of one channel: each number
/// a fraction, a numerator and then a denominator of 32 bits, as Apple's
/// writer lays them out.
fn iso_metadata(metadata: &GainMapMetadata) -> Vec<u8> {
    let numerator = |value: f32| (f64::from(value) * f64::from(ISO_DENOMINATOR)).round();
    let unsigned = |value: f32| {
        let mut bytes = (numerator(value).max(0.0) as u32).to_be_bytes().to_vec();
        bytes.extend(ISO_DENOMINATOR.to_be_bytes());
        bytes
    };
    let signed = |value: f32| {
        let mut bytes = (numerator(value) as i32).to_be_bytes().to_vec();
        bytes.extend(ISO_DENOMINATOR.to_be_bytes());
        bytes
    };
    let mut bytes = iso_version();
    // One channel, in the base image's color space, from the base image
    // to the alternate.
    const USE_BASE_COLOR_SPACE: u8 = 1 << 6;
    bytes.push(USE_BASE_COLOR_SPACE);
    // The base image's headroom, none, then the alternate's.
    bytes.extend(unsigned(0.0));
    bytes.extend(unsigned(
        metadata.capacity_max.max(metadata.log2_max.min(1.0e-3)),
    ));
    // The channel: least and greatest logarithm of the gain, gamma, and
    // the base's and the alternate's offsets.
    bytes.extend(signed(0.0));
    bytes.extend(signed(metadata.log2_max));
    bytes.extend(unsigned(1.0));
    bytes.extend(signed(GAIN_OFFSET));
    bytes.extend(signed(GAIN_OFFSET));
    bytes
}

/// The bytes of a Multi-Picture Format index of two images, after its
/// `MPF\0` header: the first `primary_length` bytes long at the start of
/// the file, the second `map_length` bytes long, `map_offset` bytes after
/// the index's own start.
fn mpf_index(primary_length: u32, map_length: u32, map_offset: u32) -> Vec<u8> {
    const UNDEFINED: u16 = 7;
    const LONG: u16 = 4;
    let mut bytes = Vec::new();
    // A big-endian TIFF header, with its first directory 8 bytes in.
    bytes.extend(b"MM\0*");
    bytes.extend(8_u32.to_be_bytes());
    // Three entries: the version, the number of images, and where the
    // images' entries are.
    bytes.extend(3_u16.to_be_bytes());
    let entries_at: u32 = 8 + 2 + 3 * 12 + 4;
    let mut entry = |tag: u16, kind: u16, count: u32, value: [u8; 4]| {
        bytes.extend(tag.to_be_bytes());
        bytes.extend(kind.to_be_bytes());
        bytes.extend(count.to_be_bytes());
        bytes.extend(value);
    };
    entry(0xB000, UNDEFINED, 4, *b"0100");
    entry(0xB001, LONG, 1, 2_u32.to_be_bytes());
    entry(0xB002, UNDEFINED, 32, entries_at.to_be_bytes());
    // No directory follows.
    bytes.extend(0_u32.to_be_bytes());
    // The primary image: a JPEG, the representative image, at offset 0.
    const PRIMARY: u32 = 0x0003_0000;
    for (attribute, length, offset) in [(PRIMARY, primary_length, 0), (0, map_length, map_offset)] {
        bytes.extend(attribute.to_be_bytes());
        bytes.extend(length.to_be_bytes());
        bytes.extend(offset.to_be_bytes());
        // Neither image depends on another.
        bytes.extend([0; 4]);
    }
    bytes
}

/// A JPEG with `segments` put in after its start-of-image marker.
fn with_segments(jpeg: &[u8], segments: &[u8]) -> Result<Vec<u8>, String> {
    if jpeg.len() < 2 || jpeg[..2] != [0xFF, 0xD8] {
        return Err("the encoder wrote no JPEG".to_string());
    }
    let mut bytes = Vec::with_capacity(jpeg.len() + segments.len());
    bytes.extend_from_slice(&jpeg[..2]);
    bytes.extend_from_slice(segments);
    bytes.extend_from_slice(&jpeg[2..]);
    Ok(bytes)
}

/// The file: the SDR rendition with its metadata and the index of both
/// images, then the gain map with its metadata.
fn joined(primary: &[u8], map: &[u8], metadata: &GainMapMetadata) -> Result<Vec<u8>, String> {
    let mut map_segments = segment(0xE1, &[XMP_HEADER, map_xmp(metadata).as_bytes()])?;
    map_segments.extend(segment(0xE2, &[ISO_HEADER, &iso_metadata(metadata)])?);
    let map = with_segments(map, &map_segments)?;

    let mut before_index = segment(0xE1, &[XMP_HEADER, primary_xmp(map.len()).as_bytes()])?;
    before_index.extend(segment(0xE2, &[ISO_HEADER, &iso_version()])?);
    // The index's length does not depend on what it holds, so its place
    // and the primary image's length are known before it is written.
    let index_length = segment(0xE2, &[MPF_HEADER, &mpf_index(0, 0, 0)])?.len();
    let primary_length = primary.len() + before_index.len() + index_length;
    // Offsets are counted from the index's TIFF header: after the
    // start-of-image marker, the segments before the index, and the
    // index's marker, length and `MPF\0`.
    let index_at = 2 + before_index.len() + 4 + MPF_HEADER.len();
    let too_large = |_| "the picture is too large for a JPEG with a gain map".to_string();
    let index = mpf_index(
        u32::try_from(primary_length).map_err(too_large)?,
        u32::try_from(map.len()).map_err(too_large)?,
        u32::try_from(primary_length - index_at).map_err(too_large)?,
    );
    let mut segments = before_index;
    segments.extend(segment(0xE2, &[MPF_HEADER, &index])?);
    let mut bytes = with_segments(primary, &segments)?;
    debug_assert_eq!(bytes.len(), primary_length);
    bytes.extend(map);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture with a dark sky, a midtone, and a core four times SDR
    /// white, tinted.
    fn picture(width: usize, height: usize) -> Vec<f32> {
        (0..height)
            .flat_map(|y| {
                (0..width).flat_map(move |x| {
                    let across = x as f32 / (width - 1) as f32;
                    let down = y as f32 / (height - 1) as f32;
                    let light = 0.02 + 3.98 * across * across;
                    [light, light * (0.6 + 0.4 * down), light * 0.5]
                })
            })
            .collect()
    }

    #[test]
    fn the_sdr_rendition_times_the_gain_is_the_hdr_picture() {
        let hdr = picture(64, 16);
        let rendition = SdrRendition::of(&hdr);
        assert_eq!(rendition.sdr.len(), hdr.len());
        assert_eq!(rendition.gain.len(), hdr.len() / 3);
        for (index, gain) in rendition.gain.iter().enumerate() {
            assert!(*gain >= 1.0);
            for channel in 0..3 {
                let (sdr, wanted) = (rendition.sdr[index * 3 + channel], hdr[index * 3 + channel]);
                assert!((0.0..=1.0).contains(&sdr));
                let back = (sdr + GAIN_OFFSET) * gain - GAIN_OFFSET;
                assert!((back - wanted).abs() < 1e-4, "{back} for {wanted}");
            }
        }
        // Beneath the knee both renditions are the same.
        let dark = SdrRendition::of(&[0.1, 0.5, SDR_KNEE]);
        assert_eq!(dark.sdr, [0.1, 0.5, SDR_KNEE]);
        assert_eq!(dark.gain, [1.0]);
        // Above it the rendition rises with the picture and stays under
        // white, and the pixel keeps the ratios of its channels.
        let bright = SdrRendition::of(&[4.0, 2.0, 1.0, 8.0, 4.0, 2.0]);
        assert!(bright.sdr[0] <= 1.0 && bright.sdr[3] <= 1.0);
        assert!(bright.sdr[3] >= bright.sdr[0]);
        assert!(bright.sdr[1] < bright.sdr[0] && bright.sdr[2] < bright.sdr[1]);
        assert!((bright.largest_gain() - bright.gain[1]).abs() < 1e-6);
        // Samples that are not light are black.
        let odd = SdrRendition::of(&[f32::NAN, -1.0, 0.25]);
        assert_eq!(odd.sdr, [0.0, 0.0, 0.25]);
    }

    #[test]
    fn the_srgb_curve_goes_there_and_back() {
        for value in [0.0, 0.001, 0.003, 0.2, 0.5, 1.0] {
            assert!((srgb_decode(srgb_encode(value)) - value).abs() < 1e-5);
        }
        assert!((srgb_encode(0.214) - 0.5).abs() < 2e-3);
        assert!((srgb_encode(2.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_jpeg_is_written_with_its_profile() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("picture.jpg");
        let rgb: Vec<f32> = (0..32 * 16 * 3).map(|at| (at % 97) as f32 / 96.0).collect();
        let profile = b"a profile's bytes".to_vec();
        save_jpeg(
            &path,
            32,
            16,
            &rgb,
            &JpegOptions {
                quality: 90,
                profile: Some(&profile),
            },
        )
        .unwrap();
        let read = image::open(&path).unwrap();
        assert_eq!((read.width(), read.height()), (32, 16));
        assert_eq!(read.color(), image::ColorType::Rgb8);
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.windows(profile.len()).any(|window| window == profile));
        assert!(save_jpeg(&path, 32, 16, &rgb[..9], &JpegOptions::default()).is_err());
    }

    /// The segments of a JPEG up to its scan: each marker with its bytes.
    fn segments(jpeg: &[u8]) -> Vec<(u8, &[u8])> {
        assert_eq!(jpeg[..2], [0xFF, 0xD8]);
        let mut found = Vec::new();
        let mut at = 2;
        while jpeg[at] == 0xFF && jpeg[at + 1] != 0xDA {
            let length = usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
            found.push((jpeg[at + 1], &jpeg[at + 4..at + 2 + length]));
            at += 2 + length;
        }
        found
    }

    fn attribute(xmp: &str, name: &str) -> f32 {
        let from = xmp.find(&format!("{name}=\"")).unwrap() + name.len() + 2;
        let to = xmp[from..].find('"').unwrap();
        xmp[from..from + to].parse().unwrap()
    }

    #[test]
    fn a_gain_map_jpeg_holds_both_images_and_gives_the_hdr_picture_back() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("picture.jpg");
        let (width, height) = (96, 48);
        let hdr = picture(width, height);
        let written = save_gain_map_jpeg(
            &path,
            width,
            height,
            &hdr,
            &GainMapJpegOptions {
                base: JpegOptions {
                    quality: 100,
                    profile: None,
                },
                map_quality: 100,
            },
        )
        .unwrap();
        // The core is four times SDR white, compressed to just under it.
        assert!(written.headroom_stops > 1.9 && written.headroom_stops < 2.1);

        let bytes = std::fs::read(&path).unwrap();
        // Any reader shows the SDR rendition.
        let base = image::load_from_memory(&bytes).unwrap().to_rgb8();
        assert_eq!(
            (base.width() as usize, base.height() as usize),
            (width, height)
        );

        // The index lists both images, and the second starts where it says.
        let primary = segments(&bytes);
        let index = primary
            .iter()
            .find(|(marker, body)| *marker == 0xE2 && body.starts_with(MPF_HEADER))
            .map(|(_, body)| &body[MPF_HEADER.len()..])
            .unwrap();
        let index_at = index.as_ptr() as usize - bytes.as_ptr() as usize;
        let long = |at: usize| u32::from_be_bytes(index[at..at + 4].try_into().unwrap()) as usize;
        let entries = long(8 + 2 + 2 * 12 + 8);
        let (primary_length, map_length) = (long(entries + 4), long(entries + 16 + 4));
        let map_at = index_at + long(entries + 16 + 8);
        assert_eq!(long(entries + 8), 0);
        assert_eq!(map_at, primary_length);
        assert_eq!(map_at + map_length, bytes.len());
        assert_eq!(bytes[map_at..map_at + 2], [0xFF, 0xD8]);
        assert_eq!(bytes[bytes.len() - 2..], [0xFF, 0xD9]);

        // The primary image's XMP gives the gain map's length.
        let xmp_of = |list: &[(u8, &[u8])]| -> String {
            list.iter()
                .find(|(marker, body)| *marker == 0xE1 && body.starts_with(XMP_HEADER))
                .map(|(_, body)| String::from_utf8(body[XMP_HEADER.len()..].to_vec()).unwrap())
                .unwrap()
        };
        let xmp = xmp_of(&primary);
        assert!(
            xmp.contains(&format!("Item:Length=\"{map_length}\"")),
            "{xmp}"
        );
        assert!(xmp.contains("hdrgm:Version=\"1.0\""));

        // The gain map's metadata, in both forms, says the same.
        let map_bytes = &bytes[map_at..];
        let of_map = segments(map_bytes);
        let xmp = xmp_of(&of_map);
        let log2_max = attribute(&xmp, "hdrgm:GainMapMax");
        assert!((log2_max - written.headroom_stops).abs() < 1e-4);
        assert_eq!(attribute(&xmp, "hdrgm:GainMapMin"), 0.0);
        assert_eq!(attribute(&xmp, "hdrgm:OffsetSDR"), GAIN_OFFSET);
        assert!((attribute(&xmp, "hdrgm:HDRCapacityMax") - log2_max).abs() < 1e-6);
        let iso = of_map
            .iter()
            .find(|(marker, body)| *marker == 0xE2 && body.starts_with(ISO_HEADER))
            .map(|(_, body)| &body[ISO_HEADER.len()..])
            .unwrap();
        // Versions, flags, two headrooms and five numbers, each a
        // numerator and a denominator.
        assert_eq!(iso.len(), 4 + 1 + 7 * 8);
        assert_eq!(iso[4], 1 << 6);
        let number = |index: usize| {
            let at = 5 + index * 8;
            f64::from(i32::from_be_bytes(iso[at..at + 4].try_into().unwrap()))
                / f64::from(u32::from_be_bytes(iso[at + 4..at + 8].try_into().unwrap()))
        };
        assert_eq!(number(0), 0.0);
        assert!((number(1) - f64::from(log2_max)).abs() < 1e-5);
        assert_eq!(number(2), 0.0);
        assert!((number(3) - f64::from(log2_max)).abs() < 1e-5);
        assert_eq!(number(4), 1.0);
        assert!((number(5) - f64::from(GAIN_OFFSET)).abs() < 1e-6);
        assert!((number(6) - f64::from(GAIN_OFFSET)).abs() < 1e-6);

        // The HDR picture is the SDR rendition times the gain, as a reader
        // with enough headroom applies it.
        let map = image::load_from_memory(map_bytes).unwrap().to_luma8();
        assert_eq!(
            (map.width() as usize, map.height() as usize),
            (width, height)
        );
        let mut worst = 0.0_f32;
        for (index, pixel) in hdr.as_chunks::<3>().0.iter().enumerate() {
            let (x, y) = ((index % width) as u32, (index / width) as u32);
            let gain = 2.0_f32.powf(f32::from(map.get_pixel(x, y).0[0]) / 255.0 * log2_max);
            for (channel, wanted) in pixel.iter().enumerate() {
                let sdr = srgb_decode(f32::from(base.get_pixel(x, y).0[channel]) / 255.0);
                let back = (sdr + GAIN_OFFSET) * gain - GAIN_OFFSET;
                worst = worst.max((back - wanted).abs() / (wanted + 0.05));
            }
        }
        assert!(worst < 0.12, "{worst}");
    }

    #[test]
    fn a_picture_with_no_highlights_has_a_flat_gain_map() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("sdr.jpg");
        let rgb = vec![0.25_f32; 16 * 16 * 3];
        let written =
            save_gain_map_jpeg(&path, 16, 16, &rgb, &GainMapJpegOptions::default()).unwrap();
        assert_eq!(written.headroom_stops, 0.0);
        assert!(image::open(&path).is_ok());
    }
}
