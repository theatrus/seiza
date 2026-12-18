//! Comet stacking: frames registered on the stars, then moved by the comet's
//! motion since the reference frame, so the comet stays in one place and the
//! stars trail for rejection to remove.
//!
//! A [`CometTrack`] says where the nucleus lies on the reference grid at each
//! moment. It comes from an ephemeris ([`CometTrack::from_ephemeris`]), from
//! the nucleus marked in two or more frames ([`CometTrack::new`]), or from a
//! rate ([`CometTrack::from_rate`]). [`locate_nucleus`] measures the nucleus
//! in an image, which a stack does for every frame it admits, so a host can
//! see how well the track fits ([`CometFrame::nucleus_offset`]).

use crate::{Error, FitsFrame, LinearImage, Result};
use seiza::Wcs;
use seiza::minor_bodies::{MinorBody, MinorBodyCatalog};
use seiza_fits::HeaderValue;
use serde::{Deserialize, Serialize};

/// Seconds that Terrestrial Time runs ahead of UTC, since 2017.
const TT_MINUS_UTC_SECONDS: f64 = 69.184;
/// Earth's equatorial radius in astronomical units.
const EARTH_RADIUS_AU: f64 = 4.263_52e-5;
/// Earth's equatorial radius in metres.
const EARTH_RADIUS_METRES: f64 = 6_378_137.0;
/// The polar radius over the equatorial one.
const EARTH_AXIS_RATIO: f64 = 0.996_647_19;
/// The longest step between the positions [`CometTrack::from_ephemeris`]
/// samples, in days: two minutes. A comet's path over that time is straight
/// to well under a pixel.
const EPHEMERIS_STEP_DAYS: f64 = 2.0 / 1_440.0;
/// The most positions [`CometTrack::from_ephemeris`] samples.
const EPHEMERIS_MAXIMUM_POSITIONS: usize = 2_000;
/// Width, in pixels, of the blur under which [`locate_nucleus`] looks for the
/// coma's peak. A star's peak falls to a tenth under it; a coma's hardly
/// moves.
const NUCLEUS_SEARCH_SIGMA: f64 = 4.0;
/// Radius, in pixels, of the aperture [`locate_nucleus`] takes its centroid
/// in.
const NUCLEUS_CENTROID_RADIUS: f64 = 6.0;
/// How far around the reference's nucleus a stack looks for each frame's, in
/// working pixels.
pub(crate) const NUCLEUS_FRAME_RADIUS: f64 = 32.0;
/// How far around the track's position a stack looks for the reference's
/// nucleus, as a part of the reference's larger side: an ephemeris and a
/// plate solution together can be this far off.
pub(crate) const NUCLEUS_REFERENCE_FRACTION: f64 = 0.04;

/// Where a comet's nucleus lies on the reference grid at one moment.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CometPosition {
    /// The moment, as a Julian date in UTC: the middle of an exposure, as
    /// [`FitsFrame::mid_exposure_julian_date`] gives it.
    pub julian_date: f64,
    /// Horizontal position in the reference's pixels, at the sensor's own
    /// resolution whatever [`crate::StackOptions::bin_factor`] is.
    pub x: f64,
    /// Vertical position in the reference's pixels.
    pub y: f64,
}

/// A comet's path across the reference grid: where its nucleus lies at each
/// moment of the session.
///
/// Between two positions the comet moves in a straight line at a steady
/// rate, and before the first and after the last it keeps the rate of the
/// nearest pair. Only differences matter to a stack: a frame is moved by
/// where the track puts the comet at the reference's time less where it puts
/// it at the frame's, so a track that is off by the same amount everywhere
/// stacks as well as a true one.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CometTrack {
    /// The positions, in order of time. At least two, at different times.
    pub positions: Vec<CometPosition>,
}

/// Where a telescope stands, for the parallax of a comet seen from it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObservingSite {
    /// Latitude in degrees, north positive.
    pub latitude_degrees: f64,
    /// Longitude in degrees, east positive.
    pub longitude_degrees: f64,
    /// Height above sea level in metres.
    pub elevation_metres: f64,
}

/// What a comet stack did with one admitted frame.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct CometFrame {
    /// How far the frame was moved after its stars were registered, in the
    /// sensor's pixels: where the track puts the comet at the reference's
    /// time less where it puts it at the frame's.
    pub shift: (f64, f64),
    /// Where the frame's nucleus was measured once moved, less where the
    /// reference's was, in the sensor's pixels: what the track missed by.
    /// `None` when either could not be measured.
    pub nucleus_offset: Option<(f64, f64)>,
}

impl CometTrack {
    /// A track through `positions`, which it sorts by time.
    pub fn new(mut positions: Vec<CometPosition>) -> Result<Self> {
        positions.sort_by(|a, b| a.julian_date.total_cmp(&b.julian_date));
        let track = Self { positions };
        track.validate()?;
        Ok(track)
    }

    /// A track through `at`, moving `x_per_hour` and `y_per_hour` reference
    /// pixels each hour.
    pub fn from_rate(at: CometPosition, x_per_hour: f64, y_per_hour: f64) -> Result<Self> {
        Self::new(vec![
            at,
            CometPosition {
                julian_date: at.julian_date + 1.0 / 24.0,
                x: at.x + x_per_hour,
                y: at.y + y_per_hour,
            },
        ])
    }

    /// The track of `body` across the grid of `wcs`, the reference's plate
    /// solution, from `start` to `end` (Julian dates in UTC, in either
    /// order), sampled every two minutes at most.
    ///
    /// With a `site` the positions are as seen from it. A comet half an
    /// astronomical unit away shifts by up to 18 arcseconds between the
    /// horizon and the zenith, and by several over an hour, so a track
    /// without one drifts off the nucleus through a session.
    ///
    /// Fails when the orbit cannot be propagated, or the comet lies where
    /// the solution's projection does not reach.
    pub fn from_ephemeris(
        body: &MinorBody,
        wcs: &Wcs,
        site: Option<ObservingSite>,
        start: f64,
        end: f64,
    ) -> Result<Self> {
        if !start.is_finite() || !end.is_finite() {
            return Err(Error::Stack(
                "a comet track's start and end must be finite Julian dates".into(),
            ));
        }
        let (start, end) = (start.min(end), start.max(end));
        // A track needs two moments even for a single frame.
        let end = end.max(start + EPHEMERIS_STEP_DAYS);
        let steps = (((end - start) / EPHEMERIS_STEP_DAYS).ceil() as usize)
            .clamp(1, EPHEMERIS_MAXIMUM_POSITIONS - 1);
        let positions = (0..=steps)
            .map(|step| {
                let julian_date = start + (end - start) * step as f64 / steps as f64;
                let (ra, dec) = apparent_position(body, julian_date, site).ok_or_else(|| {
                    Error::Stack(format!(
                        "the orbit of {} could not be propagated",
                        body.name
                    ))
                })?;
                let (x, y) = wcs.world_to_pixel(ra, dec).ok_or_else(|| {
                    Error::Stack(format!(
                        "{} lies outside the reference's plate solution",
                        body.name
                    ))
                })?;
                Ok(CometPosition { julian_date, x, y })
            })
            .collect::<Result<Vec<_>>>()?;
        Self::new(positions)
    }

    /// Check that the track has two positions or more, in order of time,
    /// finite, and not all at one moment.
    pub fn validate(&self) -> Result<()> {
        if self.positions.len() < 2 {
            return Err(Error::Stack(
                "a comet track needs at least two positions".into(),
            ));
        }
        if self.positions.iter().any(|position| {
            !position.julian_date.is_finite() || !position.x.is_finite() || !position.y.is_finite()
        }) {
            return Err(Error::Stack(
                "a comet track's positions must be finite".into(),
            ));
        }
        if self
            .positions
            .windows(2)
            .any(|pair| pair[1].julian_date <= pair[0].julian_date)
        {
            return Err(Error::Stack(
                "a comet track's positions must be at different times, in order".into(),
            ));
        }
        Ok(())
    }

    /// Where the nucleus lies at `julian_date`, in the reference's pixels.
    pub fn position_at(&self, julian_date: f64) -> (f64, f64) {
        let positions = &self.positions;
        let (first, second) = match positions.len() {
            0 => return (f64::NAN, f64::NAN),
            1 => return (positions[0].x, positions[0].y),
            count => {
                // The pair around the moment, or the nearest pair beyond
                // either end.
                let after = positions
                    .partition_point(|position| position.julian_date <= julian_date)
                    .clamp(1, count - 1);
                (positions[after - 1], positions[after])
            }
        };
        let span = second.julian_date - first.julian_date;
        if span <= 0.0 {
            return (first.x, first.y);
        }
        let along = (julian_date - first.julian_date) / span;
        (
            first.x + (second.x - first.x) * along,
            first.y + (second.y - first.y) * along,
        )
    }

    /// How far to move a frame taken at `frame` so its comet lies where the
    /// reference's does, taken at `reference`: Julian dates in UTC, and the
    /// reference's pixels.
    pub fn shift(&self, reference: f64, frame: f64) -> (f64, f64) {
        let (at_reference, at_frame) = (self.position_at(reference), self.position_at(frame));
        (at_reference.0 - at_frame.0, at_reference.1 - at_frame.1)
    }

    /// This track moved so that it passes through `nucleus` at
    /// `julian_date`: for a track from an ephemeris, once the nucleus has
    /// been measured in one frame.
    pub fn anchored_at(&self, julian_date: f64, nucleus: (f64, f64)) -> Self {
        let at = self.position_at(julian_date);
        let (dx, dy) = (nucleus.0 - at.0, nucleus.1 - at.1);
        Self {
            positions: self
                .positions
                .iter()
                .map(|position| CometPosition {
                    julian_date: position.julian_date,
                    x: position.x + dx,
                    y: position.y + dy,
                })
                .collect(),
        }
    }
}

impl ObservingSite {
    /// The site a frame's `SITELAT`, `SITELONG` and `SITEELEV` cards give
    /// (or `OBSGEO-B`, `OBSGEO-L` and `OBSGEO-H`), when it has the first
    /// two.
    pub fn from_headers(headers: &[(String, HeaderValue)]) -> Option<Self> {
        let number = |keys: &[&str]| {
            keys.iter().find_map(|key| {
                headers
                    .iter()
                    .find(|(candidate, _)| candidate.eq_ignore_ascii_case(key))
                    .and_then(|(_, value)| value.as_f64())
                    .filter(|value| value.is_finite())
            })
        };
        let latitude_degrees = number(&["SITELAT", "OBSGEO-B", "LAT-OBS"])?;
        let longitude_degrees = number(&["SITELONG", "OBSGEO-L", "LONG-OBS"])?;
        if latitude_degrees.abs() > 90.0 || longitude_degrees.abs() > 360.0 {
            return None;
        }
        Some(Self {
            latitude_degrees,
            longitude_degrees,
            elevation_metres: number(&["SITEELEV", "OBSGEO-H", "ALT-OBS"]).unwrap_or(0.0),
        })
    }

    /// The site's place from Earth's centre at `julian_date` (UTC), in
    /// astronomical units along the equatorial axes.
    fn geocentric(self, julian_date: f64) -> [f64; 3] {
        let latitude = self.latitude_degrees.to_radians();
        let height = self.elevation_metres / EARTH_RADIUS_METRES;
        let reduced = (EARTH_AXIS_RATIO * latitude.tan()).atan();
        let along_axis = EARTH_AXIS_RATIO * reduced.sin() + height * latitude.sin();
        let from_axis = reduced.cos() + height * latitude.cos();
        // Greenwich mean sidereal time, then the site's own.
        let sidereal = (280.460_618_37
            + 360.985_647_366_29 * (julian_date - 2_451_545.0)
            + self.longitude_degrees)
            .rem_euclid(360.0)
            .to_radians();
        [
            EARTH_RADIUS_AU * from_axis * sidereal.cos(),
            EARTH_RADIUS_AU * from_axis * sidereal.sin(),
            EARTH_RADIUS_AU * along_axis,
        ]
    }
}

/// Right ascension and declination of `body` in degrees at `julian_date`
/// (UTC), from `site` when there is one and from Earth's centre otherwise.
fn apparent_position(
    body: &MinorBody,
    julian_date: f64,
    site: Option<ObservingSite>,
) -> Option<(f64, f64)> {
    let (ra, dec, _, distance) =
        MinorBodyCatalog::position_at(body, julian_date + TT_MINUS_UTC_SECONDS / 86_400.0)?;
    let Some(site) = site else {
        return Some((ra, dec));
    };
    let (ra, dec) = (ra.to_radians(), dec.to_radians());
    let observer = site.geocentric(julian_date);
    let seen = [
        distance * dec.cos() * ra.cos() - observer[0],
        distance * dec.cos() * ra.sin() - observer[1],
        distance * dec.sin() - observer[2],
    ];
    let range = seen.iter().map(|axis| axis * axis).sum::<f64>().sqrt();
    (range > 0.0).then(|| {
        (
            seen[1].atan2(seen[0]).to_degrees().rem_euclid(360.0),
            (seen[2] / range).asin().to_degrees(),
        )
    })
}

impl FitsFrame {
    /// The middle of the frame's exposure as a Julian date in UTC: its
    /// `DATE-AVG`, or else its `DATE-OBS` (or `DATE-BEG`) and half its
    /// exposure. `None` when its headers give no time.
    pub fn mid_exposure_julian_date(&self) -> Option<f64> {
        mid_exposure_julian_date(&self.headers, self.exposure_seconds)
    }
}

/// [`FitsFrame::mid_exposure_julian_date`] of `headers`, whose frame was
/// exposed for `exposure_seconds`.
pub(crate) fn mid_exposure_julian_date(
    headers: &[(String, HeaderValue)],
    exposure_seconds: Option<f64>,
) -> Option<f64> {
    let time = |key: &str| {
        headers
            .iter()
            .find(|(candidate, _)| candidate.eq_ignore_ascii_case(key))
            .and_then(|(_, value)| match value {
                HeaderValue::String(text) | HeaderValue::Raw(text) => {
                    seiza::field_objects::capture_julian_date(text)
                }
                _ => None,
            })
            .filter(|julian_date| julian_date.is_finite())
    };
    time("DATE-AVG").or_else(|| {
        let start = time("DATE-OBS").or_else(|| time("DATE-BEG"))?;
        let exposure = exposure_seconds
            .or_else(|| crate::fits::header_exposure_seconds(headers))
            .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
            .unwrap_or(0.0);
        Some(start + exposure / 2.0 / 86_400.0)
    })
}

/// The centre of a comet's coma in `image` within `radius` pixels of
/// `near`, in pixels: its nucleus, as nearly as an image shows one. `None`
/// when no peak stands above the sky there.
///
/// The peak is sought under a blur four pixels wide, which keeps a coma and
/// flattens a star, so a star in the coma is passed over unless it outshines
/// the coma several times over. The centroid of the light around the peak
/// then places it to a fraction of a pixel.
pub fn locate_nucleus(image: &LinearImage, near: (f64, f64), radius: f64) -> Option<(f64, f64)> {
    if !near.0.is_finite() || !near.1.is_finite() || !radius.is_finite() || radius < 1.0 {
        return None;
    }
    let margin = (3.0 * NUCLEUS_SEARCH_SIGMA).ceil() + NUCLEUS_CENTROID_RADIUS;
    let reach = radius + margin;
    let left = (near.0 - reach).floor().max(0.0) as usize;
    let top = (near.1 - reach).floor().max(0.0) as usize;
    let right = ((near.0 + reach).ceil() + 1.0).clamp(0.0, image.width as f64) as usize;
    let bottom = ((near.1 + reach).ceil() + 1.0).clamp(0.0, image.height as f64) as usize;
    if right <= left + 2 || bottom <= top + 2 {
        return None;
    }
    let (width, height) = (right - left, bottom - top);
    // The window's brightness: the mean of each pixel's finite channels.
    let mut window = vec![f32::NAN; width * height];
    for (row, out) in window.chunks_exact_mut(width).enumerate() {
        let start = ((top + row) * image.width + left) * image.channels;
        for (pixel, out) in image.data[start..start + width * image.channels]
            .chunks_exact(image.channels)
            .zip(out)
        {
            let (sum, count) = pixel
                .iter()
                .filter(|value| value.is_finite())
                .fold((0.0_f32, 0_u32), |(sum, count), value| {
                    (sum + value, count + 1)
                });
            if count > 0 {
                *out = sum / count as f32;
            }
        }
    }
    let mut finite: Vec<f32> = window.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() < window.len() / 2 {
        return None;
    }
    let sky = seiza_stats::median_in_place(&mut finite)?;
    let noise = seiza_stats::robust_sigma_in_place(&mut finite, sky).filter(|n| *n > 0.0);
    let lit: Vec<f64> = window
        .iter()
        .map(|value| {
            if value.is_finite() {
                f64::from(value - sky)
            } else {
                0.0
            }
        })
        .collect();
    // Whatever stands sharply above the blurred light is a star, or the
    // nucleus's own point: each is put back to the blur's level, which
    // takes a star out of the coma and leaves the coma's centre where it
    // was. Twice, since a bright star lifts the first blur around itself.
    let mut lit = lit;
    let mut blurred = gaussian_blur(&lit, width, height, NUCLEUS_SEARCH_SIGMA);
    for _ in 0..2 {
        let sharp = 4.0 * noise.map_or(0.0, f64::from);
        for (value, smooth) in lit.iter_mut().zip(&blurred) {
            if *value - smooth > sharp.max(0.25 * smooth.abs()) {
                *value = *smooth;
            }
        }
        blurred = gaussian_blur(&lit, width, height, NUCLEUS_SEARCH_SIGMA);
    }
    let local = (near.0 - left as f64, near.1 - top as f64);
    let mut peak: Option<(usize, usize, f64)> = None;
    for y in 0..height {
        for x in 0..width {
            let (dx, dy) = (x as f64 - local.0, y as f64 - local.1);
            if dx * dx + dy * dy > radius * radius {
                continue;
            }
            let value = blurred[y * width + x];
            if peak.is_none_or(|(_, _, best)| value > best) {
                peak = Some((x, y, value));
            }
        }
    }
    let (peak_x, peak_y, peak_value) = peak?;
    // Under the blur a pixel's noise averages over about 4 pi sigma^2
    // pixels; the peak must stand five of those above the sky.
    if let Some(noise) = noise {
        let blurred_noise = f64::from(noise)
            / (4.0 * std::f64::consts::PI * NUCLEUS_SEARCH_SIGMA * NUCLEUS_SEARCH_SIGMA).sqrt();
        if peak_value < 5.0 * blurred_noise {
            return None;
        }
    } else if peak_value <= 0.0 {
        return None;
    }
    // The centroid of the blurred light around the peak, above the faintest
    // of it, taken again about each estimate. Under the same blur, so a
    // star in the coma pulls it a tenth as far as it would the light's own.
    let fine = &blurred;
    let mut centre = (peak_x as f64, peak_y as f64);
    for _ in 0..8 {
        let x0 = (centre.0 - NUCLEUS_CENTROID_RADIUS).floor().max(0.0) as usize;
        let y0 = (centre.1 - NUCLEUS_CENTROID_RADIUS).floor().max(0.0) as usize;
        let x1 = ((centre.0 + NUCLEUS_CENTROID_RADIUS).ceil() as usize + 1).min(width);
        let y1 = ((centre.1 + NUCLEUS_CENTROID_RADIUS).ceil() as usize + 1).min(height);
        let inside = |x: usize, y: usize| {
            let (dx, dy) = (x as f64 - centre.0, y as f64 - centre.1);
            dx * dx + dy * dy <= NUCLEUS_CENTROID_RADIUS * NUCLEUS_CENTROID_RADIUS
        };
        let mut floor = f64::INFINITY;
        for y in y0..y1 {
            for x in x0..x1 {
                if inside(x, y) {
                    floor = floor.min(fine[y * width + x]);
                }
            }
        }
        let (mut sum, mut sum_x, mut sum_y) = (0.0, 0.0, 0.0);
        for y in y0..y1 {
            for x in x0..x1 {
                if inside(x, y) {
                    let weight = fine[y * width + x] - floor;
                    sum += weight;
                    sum_x += weight * x as f64;
                    sum_y += weight * y as f64;
                }
            }
        }
        if sum <= 0.0 {
            return None;
        }
        let next = (sum_x / sum, sum_y / sum);
        let moved = (next.0 - centre.0).hypot(next.1 - centre.1);
        centre = next;
        if moved < 0.01 {
            break;
        }
    }
    let found = (centre.0 + left as f64, centre.1 + top as f64);
    ((found.0 - near.0).hypot(found.1 - near.1) <= radius + NUCLEUS_CENTROID_RADIUS)
        .then_some(found)
}

/// `values`, a `width` by `height` image, blurred by a Gaussian `sigma`
/// pixels wide, its edges repeated outward.
fn gaussian_blur(values: &[f64], width: usize, height: usize, sigma: f64) -> Vec<f64> {
    let reach = (3.0 * sigma).ceil() as isize;
    let kernel: Vec<f64> = (-reach..=reach)
        .map(|offset| (-0.5 * (offset as f64 / sigma).powi(2)).exp())
        .collect();
    let total: f64 = kernel.iter().sum();
    let mut across = vec![0.0; values.len()];
    for y in 0..height {
        for x in 0..width {
            across[y * width + x] = kernel
                .iter()
                .zip(-reach..=reach)
                .map(|(weight, offset)| {
                    let at = (x as isize + offset).clamp(0, width as isize - 1) as usize;
                    weight * values[y * width + at]
                })
                .sum::<f64>()
                / total;
        }
    }
    let mut blurred = vec![0.0; values.len()];
    for y in 0..height {
        for x in 0..width {
            blurred[y * width + x] = kernel
                .iter()
                .zip(-reach..=reach)
                .map(|(weight, offset)| {
                    let at = (y as isize + offset).clamp(0, height as isize - 1) as usize;
                    weight * across[at * width + x]
                })
                .sum::<f64>()
                / total;
        }
    }
    blurred
}

/// Why a comet stack turns away a frame it cannot place.
pub(crate) const NO_TIME: &str =
    "a comet stack places each frame by its capture time, and this one has no DATE-OBS or DATE-AVG";

/// Where a comet stack puts one frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CometPlacement<'a> {
    pub(crate) alignment: &'a CometAlignment,
    /// How far the frame moves once its stars are registered, in working
    /// pixels.
    pub(crate) shift: (f64, f64),
}

/// A stack's comet track with what it needs to place each frame: the
/// reference's time and, when it shows one, its nucleus.
#[derive(Clone, Debug)]
pub(crate) struct CometAlignment {
    track: CometTrack,
    /// The middle of the reference's exposure, as a Julian date in UTC.
    reference_julian_date: f64,
    /// The reference's nucleus in working pixels, when one was found.
    nucleus: Option<(f64, f64)>,
    scale: crate::binning::Scale,
    /// How far the stack's own reference was moved, in working pixels: zero
    /// unless a separate reference image gives the grid, when the channel's
    /// reference frame is placed along the track like any other.
    reference_shift: (f64, f64),
}

impl CometAlignment {
    /// The alignment of a stack onto `reference`, whose headers are
    /// `headers`, along `track`. Fails when the headers give no time.
    pub(crate) fn new(
        track: &CometTrack,
        reference: &LinearImage,
        headers: &[(String, HeaderValue)],
        scale: crate::binning::Scale,
    ) -> Result<Self> {
        track.validate()?;
        let reference_julian_date = mid_exposure_julian_date(headers, None).ok_or_else(|| {
            Error::Stack(
                "a comet stack's reference needs a DATE-OBS or DATE-AVG header to place the comet"
                    .into(),
            )
        })?;
        let expected = track.position_at(reference_julian_date);
        let expected = (scale.length(expected.0), scale.length(expected.1));
        let radius = (NUCLEUS_REFERENCE_FRACTION * reference.width.max(reference.height) as f64)
            .max(NUCLEUS_FRAME_RADIUS);
        Ok(Self {
            track: track.clone(),
            reference_julian_date,
            nucleus: locate_nucleus(reference, expected, radius),
            scale,
            reference_shift: (0.0, 0.0),
        })
    }

    /// The alignment of a stack whose own reference was moved by `shift`
    /// working pixels onto a separate reference image.
    pub(crate) fn with_reference_shift(mut self, shift: (f64, f64)) -> Self {
        self.reference_shift = shift;
        self
    }

    /// How far the stack's own reference was moved, in working pixels.
    pub(crate) fn reference_shift(&self) -> (f64, f64) {
        self.reference_shift
    }

    /// How far to move `frame` once its stars are registered, in working
    /// pixels, or why it is turned away.
    pub(crate) fn place(
        &self,
        frame: &FitsFrame,
    ) -> std::result::Result<(f64, f64), crate::FrameRejectionReason> {
        let julian_date = frame
            .mid_exposure_julian_date()
            .ok_or_else(|| crate::FrameRejectionReason::IncompatibleImage(NO_TIME.into()))?;
        let (dx, dy) = self.track.shift(self.reference_julian_date, julian_date);
        Ok((self.scale.length(dx), self.scale.length(dy)))
    }

    /// The placement of a frame [`Self::place`] moves by `shift`.
    pub(crate) fn placement(&self, shift: (f64, f64)) -> CometPlacement<'_> {
        CometPlacement {
            alignment: self,
            shift,
        }
    }

    /// What the stack did with a frame it moved by `shift` working pixels,
    /// whose moved image is `registered` over the region at `origin` of the
    /// reference grid.
    pub(crate) fn frame(
        &self,
        shift: (f64, f64),
        registered: &LinearImage,
        origin: (usize, usize),
    ) -> CometFrame {
        let nucleus_offset = self.nucleus.and_then(|nucleus| {
            let near = (nucleus.0 - origin.0 as f64, nucleus.1 - origin.1 as f64);
            let found = locate_nucleus(registered, near, NUCLEUS_FRAME_RADIUS)?;
            Some((
                self.scale.native_length(found.0 - near.0),
                self.scale.native_length(found.1 - near.1),
            ))
        });
        CometFrame {
            shift: (
                self.scale.native_length(shift.0),
                self.scale.native_length(shift.1),
            ),
            nucleus_offset,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(julian_date: f64, x: f64, y: f64) -> CometPosition {
        CometPosition { julian_date, x, y }
    }

    #[test]
    fn a_track_interpolates_and_keeps_its_end_rates() {
        let track = CometTrack::new(vec![
            at(2.0, 20.0, 0.0),
            at(0.0, 0.0, 0.0),
            at(1.0, 10.0, 0.0),
            at(3.0, 20.0, 30.0),
        ])
        .unwrap();
        assert_eq!(track.position_at(0.5), (5.0, 0.0));
        assert_eq!(track.position_at(2.5), (20.0, 15.0));
        assert_eq!(track.position_at(-1.0), (-10.0, 0.0));
        assert_eq!(track.position_at(4.0), (20.0, 60.0));
        assert_eq!(track.shift(1.0, 2.5), (-10.0, -15.0));
        assert_eq!(track.shift(1.0, 1.0), (0.0, 0.0));
    }

    #[test]
    fn a_track_from_a_rate_moves_that_much_each_hour() {
        let track = CometTrack::from_rate(at(100.0, 50.0, 60.0), 12.0, -6.0).unwrap();
        let later = track.position_at(100.0 + 2.0 / 24.0);
        assert!((later.0 - 74.0).abs() < 1e-6 && (later.1 - 48.0).abs() < 1e-6);
    }

    #[test]
    fn a_track_refuses_too_few_or_simultaneous_positions() {
        assert!(CometTrack::new(vec![at(1.0, 0.0, 0.0)]).is_err());
        assert!(CometTrack::new(vec![at(1.0, 0.0, 0.0), at(1.0, 5.0, 0.0)]).is_err());
        assert!(CometTrack::new(vec![at(1.0, 0.0, 0.0), at(2.0, f64::NAN, 0.0)]).is_err());
    }

    #[test]
    fn an_anchored_track_passes_through_the_nucleus_and_keeps_its_motion() {
        let track = CometTrack::new(vec![at(0.0, 0.0, 0.0), at(1.0, 10.0, 4.0)]).unwrap();
        let anchored = track.anchored_at(0.5, (100.0, 200.0));
        assert_eq!(anchored.position_at(0.5), (100.0, 200.0));
        assert_eq!(anchored.shift(0.0, 1.0), track.shift(0.0, 1.0));
    }

    #[test]
    fn the_middle_of_an_exposure_comes_from_its_headers() {
        let start = (
            "DATE-OBS".to_string(),
            HeaderValue::String("2025-10-12T12:22:16.440".into()),
        );
        let middle = (
            "DATE-AVG".to_string(),
            HeaderValue::String("2025-10-12T12:22:31.667".into()),
        );
        let from_start =
            mid_exposure_julian_date(std::slice::from_ref(&start), Some(30.0)).unwrap();
        for (exptime, key) in [(10.0, "XPOSURE"), (0.0, "EXPOSURE")] {
            let reference = [
                start.clone(),
                ("EXPTIME".into(), HeaderValue::Float(exptime)),
                (key.into(), HeaderValue::Float(30.0)),
            ];
            assert_eq!(mid_exposure_julian_date(&reference, None), Some(from_start));
        }
        let from_middle = mid_exposure_julian_date(&[start, middle], Some(30.0)).unwrap();
        // NINA's midpoint includes the readout, a fraction of a second.
        assert!(((from_start - from_middle) * 86_400.0).abs() < 0.5);
        assert!((from_start - 2_460_961.015_64).abs() < 1e-4);
        assert_eq!(mid_exposure_julian_date(&[], Some(30.0)), None);
    }

    #[test]
    fn a_site_shifts_a_near_comet_by_its_parallax() {
        // A body 0.6 AU away on the equator, seen from the equator.
        let site = ObservingSite {
            latitude_degrees: 0.0,
            longitude_degrees: 0.0,
            elevation_metres: 0.0,
        };
        let observer = site.geocentric(2_460_961.0);
        let radius = observer.iter().map(|a| a * a).sum::<f64>().sqrt();
        assert!((radius - EARTH_RADIUS_AU).abs() < 1e-9);
        // Six hours later the site has turned a quarter of the way round.
        let later = site.geocentric(2_460_961.0 + 0.25 * 0.997_27);
        let dot: f64 = observer.iter().zip(later).map(|(a, b)| a * b).sum();
        assert!(dot.abs() < 1e-3 * EARTH_RADIUS_AU * EARTH_RADIUS_AU);
    }

    /// A coma at `centre` over a flat sky, with a sharp star beside it.
    fn coma(centre: (f64, f64), star: Option<(f64, f64, f32)>) -> LinearImage {
        let (width, height) = (160, 120);
        let mut data = vec![0.0_f32; width * height];
        for y in 0..height {
            for x in 0..width {
                let r = (x as f64 - centre.0).hypot(y as f64 - centre.1);
                let mut value = 100.0 + 400.0 / (1.0 + (r / 5.0).powi(2));
                // A little fixed texture, so the sky has a spread to measure.
                value += ((x * 7 + y * 13) % 5) as f64 - 2.0;
                if let Some((sx, sy, peak)) = star {
                    let s = (x as f64 - sx).hypot(y as f64 - sy);
                    value += f64::from(peak) * (-0.5 * (s / 1.2).powi(2)).exp();
                }
                data[y * width + x] = value as f32;
            }
        }
        LinearImage::new(width, height, 1, data).unwrap()
    }

    #[test]
    fn the_nucleus_is_found_to_a_fraction_of_a_pixel() {
        let image = coma((83.3, 61.7), None);
        let found = locate_nucleus(&image, (75.0, 55.0), 20.0).unwrap();
        assert!(
            (found.0 - 83.3).abs() < 0.15 && (found.1 - 61.7).abs() < 0.15,
            "{found:?}"
        );
    }

    #[test]
    fn a_star_beside_the_coma_is_passed_over() {
        // Twice the coma's peak, 14 pixels away.
        let image = coma((83.3, 61.7), Some((97.0, 58.0, 800.0)));
        let found = locate_nucleus(&image, (80.0, 60.0), 24.0).unwrap();
        assert!(
            (found.0 - 83.3).abs() < 0.3 && (found.1 - 61.7).abs() < 0.3,
            "{found:?}"
        );
    }

    /// A session on a comet: a star field, dithered a little from frame to
    /// frame, that a coma crosses at `rate` pixels a minute. Frame `index`
    /// is taken `index` minutes after the first.
    struct Session {
        stars: Vec<(f64, f64, f64)>,
        rate: (f64, f64),
        comet: (f64, f64),
    }

    impl Session {
        const SIZE: (usize, usize) = (400, 300);

        fn new() -> Self {
            let mut state = 0x9e37_79b9_u32;
            let mut random = move || {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                f64::from(state) / f64::from(u32::MAX)
            };
            let comet = (170.0, 160.0);
            let stars = (0..110)
                .map(|_| {
                    (
                        -20.0 + random() * (Self::SIZE.0 as f64 + 40.0),
                        -20.0 + random() * (Self::SIZE.1 as f64 + 40.0),
                        300.0 + random() * 3000.0,
                    )
                })
                // None in the core of the reference's coma, where a star
                // several times the coma's peak pulls the measured nucleus
                // by half a pixel. Later frames' comas do cross stars.
                .filter(|&(x, y, _): &(f64, f64, f64)| (x - comet.0).hypot(y - comet.1) > 14.0)
                .collect();
            Self {
                stars,
                rate: (4.0, -2.5),
                comet,
            }
        }

        fn julian_date(index: usize) -> f64 {
            seiza::field_objects::capture_julian_date("2025-10-11T12:00:00").unwrap()
                + index as f64 / 1_440.0
        }

        fn dither(index: usize) -> (f64, f64) {
            let turn = index as f64 * 2.4;
            (1.7 * turn.cos() * (index.min(1) as f64), 1.3 * turn.sin())
        }

        /// Where frame `index` shows the comet.
        fn comet_in(&self, index: usize) -> (f64, f64) {
            let (dx, dy) = Self::dither(index);
            (
                self.comet.0 + self.rate.0 * index as f64 + dx,
                self.comet.1 + self.rate.1 * index as f64 + dy,
            )
        }

        fn frame(&self, index: usize, comet: bool) -> FitsFrame {
            let (width, height) = Self::SIZE;
            let (dx, dy) = Self::dither(index);
            let mut data = vec![100.0_f32; width * height];
            for (pixel, value) in data.iter_mut().enumerate() {
                // Texture that differs in every frame, so rejection has a
                // spread to judge by.
                *value += ((pixel * 31 + index * 17) % 7) as f32 - 3.0;
            }
            for &(sx, sy, flux) in &self.stars {
                let (x, y) = (sx + dx, sy + dy);
                let (left, right) = (
                    (x - 6.0).max(0.0) as usize,
                    ((x + 7.0).max(0.0) as usize).min(width),
                );
                let (top, bottom) = (
                    (y - 6.0).max(0.0) as usize,
                    ((y + 7.0).max(0.0) as usize).min(height),
                );
                for py in top..bottom {
                    for px in left..right {
                        let (ox, oy) = (px as f64 - x, py as f64 - y);
                        data[py * width + px] += (flux * (-(ox * ox + oy * oy) / 2.9).exp()) as f32;
                    }
                }
            }
            if comet {
                let (cx, cy) = self.comet_in(index);
                for py in 0..height {
                    for px in 0..width {
                        let r = (px as f64 - cx).hypot(py as f64 - cy);
                        data[py * width + px] += (600.0 / (1.0 + (r / 4.0).powi(2))) as f32;
                    }
                }
            }
            let seconds = index * 60;
            FitsFrame {
                image: LinearImage::new(width, height, 1, data).unwrap(),
                headers: vec![(
                    "DATE-AVG".into(),
                    HeaderValue::String(format!(
                        "2025-10-11T12:{:02}:{:02}",
                        seconds / 60,
                        seconds % 60
                    )),
                )],
                exposure_seconds: Some(30.0),
                bayer: None,
                source: None,
                bounds: None,
            }
        }

        /// The track of the comet on the first frame's grid.
        fn track(&self) -> CometTrack {
            let hour = 60.0;
            CometTrack::from_rate(
                CometPosition {
                    julian_date: Self::julian_date(0),
                    x: self.comet.0,
                    y: self.comet.1,
                },
                self.rate.0 * hour,
                self.rate.1 * hour,
            )
            .unwrap()
        }

        fn stack(
            &self,
            options: crate::StackOptions,
            frames: usize,
        ) -> (LinearImage, Vec<CometFrame>) {
            let mut stacker = crate::LiveStacker::new(
                self.frame(0, true),
                crate::CalibrationMasters::default(),
                options,
            )
            .unwrap();
            let placed = (1..frames)
                .map(
                    |index| match stacker.push(self.frame(index, true)).unwrap() {
                        crate::FrameDisposition::Accepted(diagnostics) => diagnostics
                            .comet
                            .expect("a comet stack reports each placement"),
                        crate::FrameDisposition::Rejected(reason) => {
                            panic!("frame {index}: {reason}")
                        }
                    },
                )
                .collect();
            (stacker.into_snapshot().unwrap().image, placed)
        }
    }

    /// The header times the session writes are the Julian dates its track
    /// is built on.
    #[test]
    fn the_sessions_times_are_its_tracks() {
        let session = Session::new();
        let frame = session.frame(7, true);
        let read = frame.mid_exposure_julian_date().unwrap();
        assert!(((read - Session::julian_date(7)) * 86_400.0).abs() < 1e-3);
    }

    #[test]
    fn a_comet_stack_holds_the_comet_and_rejects_the_stars() {
        let session = Session::new();
        let options = crate::StackOptions {
            comet: Some(session.track()),
            ..Default::default()
        };
        let frames = 14;
        let (image, placed) = session.stack(options, frames);
        // Each frame was moved back by the comet's motion, and its nucleus
        // then lay on the reference's: within a pixel while the coma
        // crosses a star several times its peak, and closer otherwise.
        let mut misses = Vec::new();
        for (index, frame) in placed.iter().enumerate() {
            let minutes = (index + 1) as f64;
            assert!(
                (frame.shift.0 + session.rate.0 * minutes).abs() < 1e-3,
                "{frame:?}"
            );
            assert!(
                (frame.shift.1 + session.rate.1 * minutes).abs() < 1e-3,
                "{frame:?}"
            );
            let offset = frame.nucleus_offset.expect("the nucleus is bright");
            assert!(
                offset.0.hypot(offset.1) < 1.0,
                "frame {}: {offset:?}",
                index + 1
            );
            misses.push(offset.0.hypot(offset.1));
        }
        assert!(
            seiza_stats::median_f64(&misses).unwrap() < 0.25,
            "{misses:?}"
        );
        // The comet is as sharp as in one frame: its peak keeps its height.
        let nucleus = locate_nucleus(&image, session.comet, 10.0).unwrap();
        assert!(
            (nucleus.0 - session.comet.0).hypot(nucleus.1 - session.comet.1) < 0.25,
            "{nucleus:?}"
        );
        let at = |x: usize, y: usize| image.data[y * image.width + x];
        let peak = at(session.comet.0 as usize, session.comet.1 as usize);
        assert!(peak > 100.0 + 0.9 * 600.0, "peak {peak}");
    }

    /// The live pass's running rejection admits its first frames whole, so
    /// their stars stay in the stack; a reintegration judges every sample
    /// against all the frames, and the trailed stars go.
    #[test]
    fn a_reintegrated_comet_stack_rejects_the_stars() {
        let session = Session::new();
        let frames = 14;
        let directory = tempfile::tempdir().unwrap();
        let paths: Vec<_> = (0..frames)
            .map(|index| {
                let frame = session.frame(index, true);
                let path = directory.path().join(format!("light-{index:02}.fits"));
                let (key, value) = frame.headers[0].clone();
                crate::write_linear_image_fits_f32(
                    &path,
                    &frame.image,
                    &[],
                    &[seiza_fits::WriteHeaderCard::new(&key, value)],
                )
                .unwrap();
                path
            })
            .collect();
        let stack = |comet: Option<CometTrack>| {
            let options = crate::StackOptions {
                comet,
                ..Default::default()
            };
            let mut stacker =
                crate::LiveStacker::open_fits(&paths[0], None, None, None, None, options).unwrap();
            for path in &paths[1..] {
                assert!(matches!(
                    stacker.push_fits(path).unwrap(),
                    crate::FrameDisposition::Accepted(_)
                ));
            }
            stacker
                .reintegrate(&crate::BatchStackOptions::default(), |_, _, _| {})
                .unwrap()
                .snapshot
                .image
        };
        let far = |x: usize, y: usize| {
            (x as f64 - session.comet.0).hypot(y as f64 - session.comet.1) > 60.0
        };
        let bright = |image: &LinearImage| {
            (20..image.height - 20)
                .flat_map(|y| (60..image.width - 20).map(move |x| (x, y)))
                .filter(|&(x, y)| far(x, y) && image.data[y * image.width + x] > 250.0)
                .count()
        };
        let (starry, comet) = (stack(None), stack(Some(session.track())));
        assert!(bright(&starry) > 300, "stars kept: {}", bright(&starry));
        assert!(
            bright(&comet) < bright(&starry) / 10,
            "stars left: {} of {}",
            bright(&comet),
            bright(&starry)
        );
        // And the comet is where the reference has it, at its full height.
        let nucleus = locate_nucleus(&comet, session.comet, 10.0).unwrap();
        assert!(
            (nucleus.0 - session.comet.0).hypot(nucleus.1 - session.comet.1) < 0.25,
            "{nucleus:?}"
        );
    }

    /// Stacks of several filters aligned to one reference image hold the
    /// comet where that image has it, whichever frame each starts from.
    #[test]
    fn a_comet_stack_on_a_reference_image_holds_the_comet_where_the_image_has_it() {
        let session = Session::new();
        // Local normalization measures each frame's stars against the
        // channel reference's, which lie where that frame's motion put them.
        let options = crate::StackOptions {
            comet: Some(session.track()),
            normalization: crate::NormalizationMode::LocalBackground { tile_size: 64 },
            ..Default::default()
        };
        // The channel's own frames start five minutes after the image.
        let mut stacker = crate::LiveStacker::with_reference_image(
            session.frame(0, true),
            session.frame(5, true),
            crate::CalibrationMasters::default(),
            options,
        )
        .unwrap();
        let directory = tempfile::tempdir().unwrap();
        let context = directory.path().join("comet.seiza-stack");
        for index in 6..14 {
            // A reopened stack places and normalizes frames as before.
            if index == 10 {
                stacker.save_context(&context).unwrap();
                stacker = crate::LiveStacker::open_context(&context).unwrap();
            }
            // Thin cloud: the frames come in at half the reference's
            // brightness, which their stars show.
            let mut frame = session.frame(index, true);
            for value in &mut frame.image.data {
                *value *= 0.5;
            }
            match stacker.push(frame).unwrap() {
                crate::FrameDisposition::Accepted(diagnostics) => {
                    let comet = diagnostics.comet.unwrap();
                    assert!((comet.shift.0 + session.rate.0 * index as f64).abs() < 1e-3);
                }
                crate::FrameDisposition::Rejected(reason) => panic!("frame {index}: {reason}"),
            }
        }
        let image = stacker.into_snapshot().unwrap().image;
        let nucleus = locate_nucleus(&image, session.comet, 10.0).unwrap();
        assert!(
            (nucleus.0 - session.comet.0).hypot(nucleus.1 - session.comet.1) < 0.4,
            "{nucleus:?}"
        );
        // Each frame was put on the channel reference's scale.
        let at = |image: &LinearImage, (x, y): (f64, f64)| {
            image.data[y.round() as usize * image.width + x.round() as usize]
        };
        let expected = at(&session.frame(5, true).image, session.comet_in(5)) - 100.0;
        let stacked = at(&image, session.comet) - 100.0;
        assert!(
            (stacked / expected - 1.0).abs() < 0.05,
            "{stacked} for {expected}"
        );
    }

    #[test]
    fn a_wrong_track_shows_in_the_nucleus_offsets() {
        let session = Session::new();
        // A track that runs a pixel a minute slow along x.
        let slow = CometTrack::from_rate(
            session.track().positions[0],
            (session.rate.0 - 1.0) * 60.0,
            session.rate.1 * 60.0,
        )
        .unwrap();
        let (_, placed) = session.stack(
            crate::StackOptions {
                comet: Some(slow),
                ..Default::default()
            },
            8,
        );
        let mut misses = Vec::new();
        for (index, frame) in placed.iter().enumerate() {
            let offset = frame.nucleus_offset.unwrap();
            let expected = (index + 1) as f64;
            assert!(
                (offset.0 - expected).abs() < 1.0 && offset.1.abs() < 1.0,
                "{offset:?}"
            );
            misses.push((offset.0 - expected).hypot(offset.1));
        }
        assert!(
            seiza_stats::median_f64(&misses).unwrap() < 0.5,
            "{misses:?}"
        );
    }

    #[test]
    fn a_comet_stack_needs_times() {
        let session = Session::new();
        let options = crate::StackOptions {
            comet: Some(session.track()),
            ..Default::default()
        };
        let mut untimed = session.frame(0, true);
        untimed.headers.clear();
        assert!(
            crate::LiveStacker::new(untimed.clone(), Default::default(), options.clone()).is_err()
        );
        let mut stacker =
            crate::LiveStacker::new(session.frame(0, true), Default::default(), options).unwrap();
        untimed.image = session.frame(1, true).image;
        assert!(matches!(
            stacker.push(untimed).unwrap(),
            crate::FrameDisposition::Rejected(crate::FrameRejectionReason::IncompatibleImage(_))
        ));
    }

    #[test]
    fn comet_options_serialize_only_when_set() {
        let plain = serde_json::to_string(&crate::StackOptions::default()).unwrap();
        assert!(!plain.contains("comet"));
        let options = crate::StackOptions {
            comet: Some(Session::new().track()),
            ..Default::default()
        };
        let text = serde_json::to_string(&options).unwrap();
        let read: crate::StackOptions = serde_json::from_str(&text).unwrap();
        assert_eq!(read.comet, options.comet);
    }

    #[test]
    fn empty_sky_has_no_nucleus() {
        let (width, height) = (120, 120);
        let data = (0..width * height)
            .map(|index| 100.0 + ((index * 2_654_435_761_usize) % 7) as f32)
            .collect();
        let image = LinearImage::new(width, height, 1, data).unwrap();
        assert_eq!(locate_nucleus(&image, (60.0, 60.0), 20.0), None);
        assert_eq!(locate_nucleus(&image, (f64::NAN, 60.0), 20.0), None);
    }
}
