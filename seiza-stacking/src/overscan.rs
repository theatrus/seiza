//! Overscan calibration: trim a raw frame to its optical area and subtract the
//! bias level measured in its overscan.
//!
//! Some cameras read out columns or rows that no light reaches, either masked
//! photosites or virtual pixels clocked past the edge of the array. Their
//! level follows the bias of the frame they were read with, so subtracting it
//! removes the frame-to-frame bias drift a master bias cannot. Only the
//! optical area then goes on to calibration, registration and integration.
//!
//! An [`Overscan`] describes one sensor readout: the full size of the raw
//! frame, the optical area to keep and the overscan regions to measure.
//! It applies only to a frame of exactly that full size, so a frame read
//! without overscan, or one already trimmed (a master built from trimmed
//! inputs), passes through unchanged.
//!
//! Every region is in stored pixel order: `x` counts columns from the first
//! stored sample of a row, `y` counts rows in the order the file stores them.
//! These are the coordinates of a FITS `TRIMSEC` or `BIASSEC` section less
//! one, which [`Overscan::from_headers`] reads.

use crate::{BayerLayout, Error, FitsFrame, LinearImage, Result};
use seiza_fits::HeaderValue;
use serde::{Deserialize, Serialize};

/// A rectangle of a raw frame's photosites, zero-based, in stored order.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SensorRegion {
    /// First column.
    pub x: usize,
    /// First row, counted in the order the file stores rows.
    pub y: usize,
    /// Columns.
    pub width: usize,
    /// Rows.
    pub height: usize,
}

impl SensorRegion {
    fn right(self) -> usize {
        self.x + self.width
    }

    fn bottom(self) -> usize {
        self.y + self.height
    }

    fn overlaps(self, other: Self) -> bool {
        self.x < other.right()
            && other.x < self.right()
            && self.y < other.bottom()
            && other.y < self.bottom()
    }

    fn contains(self, x: usize, y: usize) -> bool {
        (self.x..self.right()).contains(&x) && (self.y..self.bottom()).contains(&y)
    }

    /// The region as a one-based FITS section, `[x1:x2,y1:y2]`.
    pub fn fits_section(self) -> String {
        format!(
            "[{}:{},{}:{}]",
            self.x + 1,
            self.right(),
            self.y + 1,
            self.bottom()
        )
    }

    /// Read a one-based, inclusive FITS section such as `[1:9576,1:6388]`.
    /// Either end of a range may come first, as IRAF allows for flipped
    /// readouts.
    pub fn from_fits_section(section: &str) -> Result<Self> {
        let invalid = || Error::InvalidImage(format!("{section:?} is not a FITS section"));
        let inner = section
            .trim()
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
            .ok_or_else(invalid)?;
        let (columns, rows) = inner.split_once(',').ok_or_else(invalid)?;
        let range = |text: &str| -> Result<(usize, usize)> {
            let (first, last) = text.split_once(':').ok_or_else(invalid)?;
            let first: usize = first.trim().parse().map_err(|_| invalid())?;
            let last: usize = last.trim().parse().map_err(|_| invalid())?;
            if first == 0 || last == 0 {
                return Err(invalid());
            }
            Ok((first.min(last) - 1, first.max(last) - first.min(last) + 1))
        };
        let (x, width) = range(columns)?;
        let (y, height) = range(rows)?;
        Ok(Self {
            x,
            y,
            width,
            height,
        })
    }
}

/// How the overscan level is measured and subtracted.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "kebab-case")]
pub enum OverscanLevel {
    /// One median of every overscan sample, subtracted from the whole
    /// optical area. PixInsight's ImageCalibration does this.
    #[default]
    Frame,
    /// The median of each row's overscan samples, subtracted from that row,
    /// for a sensor whose bias drifts down the readout. A row with no
    /// overscan sample takes the frame median.
    Row,
    /// The median of each column's overscan samples, subtracted from that
    /// column. A column with no overscan sample takes the frame median.
    Column,
}

/// One sensor readout's overscan geometry.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Overscan {
    /// Width of the raw frame, overscan included.
    pub sensor_width: usize,
    /// Height of the raw frame, overscan included.
    pub sensor_height: usize,
    /// The optical area kept for calibration and stacking.
    pub image: SensorRegion,
    /// Regions whose level is subtracted from the optical area. Empty trims
    /// the frame without subtracting anything.
    #[serde(default)]
    pub bias: Vec<SensorRegion>,
    /// How the level is measured.
    #[serde(default)]
    pub level: OverscanLevel,
}

/// What [`FitsFrame::apply_overscan`] did to one frame: enough to repeat it
/// on a window of the same raw file without decoding the whole frame again.
#[derive(Clone, Debug, PartialEq)]
pub struct OverscanCorrection {
    /// Width of the raw frame it was measured on.
    pub sensor_width: usize,
    /// Height of the raw frame it was measured on.
    pub sensor_height: usize,
    /// The optical area that was kept.
    pub image: SensorRegion,
    /// Level subtracted from each channel, by row or column of the optical
    /// area for [`OverscanLevel::Row`] and [`OverscanLevel::Column`]:
    /// `levels[line * channels + channel]`. One line for
    /// [`OverscanLevel::Frame`], none when nothing was subtracted.
    pub levels: Vec<f32>,
    /// How `levels` is indexed.
    pub level: OverscanLevel,
    /// Channels in the frame.
    pub channels: usize,
}

impl OverscanCorrection {
    /// The level subtracted from `channel` at `(x, y)` of the optical area.
    pub fn level_at(&self, x: usize, y: usize, channel: usize) -> f32 {
        if self.levels.is_empty() {
            return 0.0;
        }
        let line = match self.level {
            OverscanLevel::Frame => 0,
            OverscanLevel::Row => y,
            OverscanLevel::Column => x,
        };
        self.levels[line * self.channels + channel]
    }

    /// The largest level subtracted from any sample.
    pub fn max_level(&self) -> f32 {
        self.levels.iter().copied().fold(0.0, f32::max)
    }
}

impl Overscan {
    /// Check that every region lies inside the sensor and that no overscan
    /// region overlaps the optical area.
    pub fn validate(&self) -> Result<()> {
        let fits = |region: SensorRegion, what: &str| -> Result<()> {
            if region.width == 0
                || region.height == 0
                || region.right() > self.sensor_width
                || region.bottom() > self.sensor_height
            {
                return Err(Error::InvalidImage(format!(
                    "{what} {} does not fit a {}x{} sensor",
                    region.fits_section(),
                    self.sensor_width,
                    self.sensor_height
                )));
            }
            Ok(())
        };
        fits(self.image, "optical area")?;
        if self.image.width == self.sensor_width
            && self.image.height == self.sensor_height
            && self.bias.is_empty()
        {
            return Err(Error::InvalidImage(
                "the optical area covers the whole sensor and there is no overscan region".into(),
            ));
        }
        for region in &self.bias {
            fits(*region, "overscan region")?;
            if region.overlaps(self.image) {
                return Err(Error::InvalidImage(format!(
                    "overscan region {} overlaps the optical area {}",
                    region.fits_section(),
                    self.image.fits_section()
                )));
            }
        }
        Ok(())
    }

    /// Whether `image` is a raw frame of this sensor readout.
    pub fn applies_to(&self, image: &LinearImage) -> bool {
        image.width == self.sensor_width && image.height == self.sensor_height
    }

    /// The geometry a frame's `TRIMSEC` (or `DATASEC`) and `BIASSEC` cards
    /// describe, for a frame `width` by `height`. `None` when the frame has
    /// neither card, or when its trim section is the whole frame and it
    /// declares no overscan.
    pub fn from_headers(
        headers: &[(String, HeaderValue)],
        width: usize,
        height: usize,
    ) -> Result<Option<Self>> {
        let section = |name: &str| {
            headers
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(name))
                .and_then(|(_, value)| match value {
                    HeaderValue::String(text) | HeaderValue::Raw(text) => Some(text.as_str()),
                    _ => None,
                })
                .filter(|text| !text.trim().is_empty())
        };
        let trim = section("TRIMSEC").or_else(|| section("DATASEC"));
        let bias = section("BIASSEC");
        if trim.is_none() && bias.is_none() {
            return Ok(None);
        }
        let image = match trim {
            Some(text) => SensorRegion::from_fits_section(text)?,
            None => SensorRegion {
                x: 0,
                y: 0,
                width,
                height,
            },
        };
        let bias = bias
            .map(SensorRegion::from_fits_section)
            .transpose()?
            .into_iter()
            .collect::<Vec<_>>();
        let overscan = Self {
            sensor_width: width,
            sensor_height: height,
            image,
            bias,
            level: OverscanLevel::Frame,
        };
        if overscan.image.width == width
            && overscan.image.height == height
            && overscan.bias.is_empty()
        {
            return Ok(None);
        }
        // A BIASSEC that overlaps the trim section, or a trim section larger
        // than the frame, describes some other readout; trust neither.
        overscan.validate()?;
        Ok(Some(overscan))
    }

    /// Measure the overscan level of a raw frame of this readout.
    pub fn measure(&self, image: &LinearImage) -> Result<OverscanCorrection> {
        self.validate()?;
        if !self.applies_to(image) {
            return Err(Error::InvalidImage(format!(
                "overscan geometry is for a {}x{} frame, not {}x{}",
                self.sensor_width, self.sensor_height, image.width, image.height
            )));
        }
        let channels = image.channels;
        let mut correction = OverscanCorrection {
            sensor_width: self.sensor_width,
            sensor_height: self.sensor_height,
            image: self.image,
            levels: Vec::new(),
            level: self.level,
            channels,
        };
        if self.bias.is_empty() {
            return Ok(correction);
        }
        let frame = self.frame_levels(image)?;
        correction.levels = match self.level {
            OverscanLevel::Frame => frame,
            OverscanLevel::Row => self.line_levels(
                image,
                &frame,
                self.image.y,
                self.image.height,
                |row, region| {
                    (region.y..region.bottom())
                        .contains(&row)
                        .then_some((region.x..region.right(), row..row + 1))
                },
            ),
            OverscanLevel::Column => self.line_levels(
                image,
                &frame,
                self.image.x,
                self.image.width,
                |column, region| {
                    (region.x..region.right())
                        .contains(&column)
                        .then_some((column..column + 1, region.y..region.bottom()))
                },
            ),
        };
        Ok(correction)
    }

    /// The median of every overscan sample, by channel. A sample inside two
    /// overlapping overscan regions counts once.
    fn frame_levels(&self, image: &LinearImage) -> Result<Vec<f32>> {
        let channels = image.channels;
        let mut levels = Vec::with_capacity(channels);
        let mut samples = Vec::new();
        for channel in 0..channels {
            samples.clear();
            for (index, region) in self.bias.iter().enumerate() {
                for y in region.y..region.bottom() {
                    for x in region.x..region.right() {
                        if self.bias[..index]
                            .iter()
                            .any(|earlier| earlier.contains(x, y))
                        {
                            continue;
                        }
                        let value = image.data[(y * image.width + x) * channels + channel];
                        if value.is_finite() {
                            samples.push(value);
                        }
                    }
                }
            }
            levels.push(median(&mut samples).ok_or_else(|| {
                Error::Calibration("the overscan regions hold no finite sample".into())
            })?);
        }
        Ok(levels)
    }

    /// The median of the overscan samples on each line of the optical area,
    /// by channel, falling back to `frame` for a line with none.
    fn line_levels(
        &self,
        image: &LinearImage,
        frame: &[f32],
        first: usize,
        lines: usize,
        span: impl Fn(usize, SensorRegion) -> Option<(std::ops::Range<usize>, std::ops::Range<usize>)>,
    ) -> Vec<f32> {
        let channels = image.channels;
        let mut levels = Vec::with_capacity(lines * channels);
        let mut samples = Vec::new();
        for line in first..first + lines {
            for (channel, fallback) in frame.iter().enumerate() {
                samples.clear();
                for (index, region) in self.bias.iter().enumerate() {
                    let Some((columns, rows)) = span(line, *region) else {
                        continue;
                    };
                    for y in rows {
                        for x in columns.clone() {
                            if self.bias[..index]
                                .iter()
                                .any(|earlier| earlier.contains(x, y))
                            {
                                continue;
                            }
                            let value = image.data[(y * image.width + x) * channels + channel];
                            if value.is_finite() {
                                samples.push(value);
                            }
                        }
                    }
                }
                levels.push(median(&mut samples).unwrap_or(*fallback));
            }
        }
        levels
    }
}

impl FitsFrame {
    /// Trim this frame to `overscan`'s optical area and subtract its overscan
    /// level, when the frame is a raw frame of that readout. Returns what was
    /// done, or `None` for a frame of any other size, which is left as it is.
    ///
    /// The headers follow the pixels: `NAXIS1`/`NAXIS2` take the new size,
    /// `CRPIX1`/`CRPIX2` and `LTV1`/`LTV2` move with the origin, the Bayer
    /// offsets keep each photosite's colour, `SATURATE` drops by the largest
    /// level subtracted so clipped pixels are still recognized, and the
    /// `TRIMSEC`, `DATASEC` and `BIASSEC` cards, which no longer describe the
    /// frame, are removed.
    pub fn apply_overscan(&mut self, overscan: &Overscan) -> Result<Option<OverscanCorrection>> {
        if !overscan.applies_to(&self.image) {
            return Ok(None);
        }
        let correction = overscan.measure(&self.image)?;
        let saturation = crate::saturation::ceiling(&self.headers);
        let region = correction.image;
        let mut trimmed = self.image.crop(crate::ReferenceRegion {
            x: region.x,
            y: region.y,
            width: region.width,
            height: region.height,
        })?;
        if !correction.levels.is_empty() {
            let (width, channels) = (trimmed.width, trimmed.channels);
            for (index, sample) in trimmed.data.iter_mut().enumerate() {
                let pixel = index / channels;
                *sample -= correction.level_at(pixel % width, pixel / width, index % channels);
            }
        }
        crate::recycle::give(std::mem::replace(&mut self.image, trimmed).data);
        if let Some(bayer) = &mut self.bayer {
            *bayer = BayerLayout {
                pattern: bayer.pattern,
                x_offset: (bayer.x_offset + region.x) % 2,
                y_offset: (bayer.y_offset + region.y) % 2,
            };
        }
        let (x_offset, y_offset) = self.bayer.map_or((None, None), |bayer| {
            (Some(bayer.x_offset), Some(bayer.y_offset))
        });
        self.headers.retain(|(key, _)| {
            !["TRIMSEC", "DATASEC", "BIASSEC"]
                .iter()
                .any(|name| key.eq_ignore_ascii_case(name))
        });
        for (key, value) in &mut self.headers {
            let shift = |value: &mut HeaderValue, by: usize| {
                if let Some(current) = value.as_f64() {
                    *value = HeaderValue::Float(current - by as f64);
                }
            };
            match key.to_ascii_uppercase().as_str() {
                "NAXIS1" => *value = HeaderValue::Integer(region.width as i64),
                "NAXIS2" => *value = HeaderValue::Integer(region.height as i64),
                "CRPIX1" | "LTV1" => shift(value, region.x),
                "CRPIX2" | "LTV2" => shift(value, region.y),
                "XBAYROFF" => {
                    if let Some(offset) = x_offset {
                        *value = HeaderValue::Integer(offset as i64);
                    }
                }
                "YBAYROFF" => {
                    if let Some(offset) = y_offset {
                        *value = HeaderValue::Integer(offset as i64);
                    }
                }
                _ => {}
            }
        }
        if let Some(ceiling) = saturation
            && !correction.levels.is_empty()
        {
            let lowered = HeaderValue::Float(f64::from(ceiling - correction.max_level()));
            match self
                .headers
                .iter_mut()
                .find(|(key, _)| key.eq_ignore_ascii_case("SATURATE"))
            {
                Some((_, value)) => *value = lowered,
                None => self.headers.push(("SATURATE".into(), lowered)),
            }
            self.headers
                .retain(|(key, _)| !key.eq_ignore_ascii_case("SATLEVEL"));
        }
        Ok(Some(correction))
    }
}

/// The median of `samples`, reordering them; the mean of the middle two for
/// an even count. `None` when empty.
fn median(samples: &mut [f32]) -> Option<f32> {
    if samples.is_empty() {
        return None;
    }
    let count = samples.len();
    let (lower, upper, _) = samples.select_nth_unstable_by(count / 2, f32::total_cmp);
    let upper = *upper;
    if count % 2 == 1 {
        return Some(upper);
    }
    let below = lower.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    Some((below + upper) / 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use seiza_fits::BayerPattern;

    /// A 6x4 raw frame: optical columns 0..4 at `signal + level`, then two
    /// overscan columns at `level + row`, so each row's bias differs.
    fn raw(level: f32) -> FitsFrame {
        let (width, height) = (6, 4);
        let mut data = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let bias = level + y as f32;
                data.push(if x < 4 { bias + 100.0 + x as f32 } else { bias });
            }
        }
        FitsFrame {
            image: LinearImage::new(width, height, 1, data).unwrap(),
            headers: vec![
                ("NAXIS1".into(), HeaderValue::Integer(6)),
                ("NAXIS2".into(), HeaderValue::Integer(4)),
                ("CRPIX1".into(), HeaderValue::Float(3.0)),
                ("CRPIX2".into(), HeaderValue::Float(2.0)),
                ("SATURATE".into(), HeaderValue::Float(65535.0)),
                ("TRIMSEC".into(), HeaderValue::String("[1:4,1:4]".into())),
                ("BIASSEC".into(), HeaderValue::String("[5:6,1:4]".into())),
            ],
            exposure_seconds: Some(1.0),
            bayer: None,
            source: None,
            bounds: None,
        }
    }

    fn geometry(level: OverscanLevel) -> Overscan {
        Overscan {
            sensor_width: 6,
            sensor_height: 4,
            image: SensorRegion {
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            },
            bias: vec![SensorRegion {
                x: 4,
                y: 0,
                width: 2,
                height: 4,
            }],
            level,
        }
    }

    #[test]
    fn reads_and_writes_fits_sections() {
        let region = SensorRegion::from_fits_section("[ 1:9576 , 34:6421 ]").unwrap();
        assert_eq!(
            region,
            SensorRegion {
                x: 0,
                y: 33,
                width: 9576,
                height: 6388
            }
        );
        assert_eq!(region.fits_section(), "[1:9576,34:6421]");
        assert_eq!(
            SensorRegion::from_fits_section("[10:1,1:2]").unwrap(),
            SensorRegion {
                x: 0,
                y: 0,
                width: 10,
                height: 2
            }
        );
        for bad in ["1:2,1:2", "[0:2,1:2]", "[1:2]", "[a:2,1:2]"] {
            assert!(SensorRegion::from_fits_section(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn frame_level_trims_and_subtracts_one_median() {
        let mut frame = raw(1000.0);
        let correction = frame
            .apply_overscan(&geometry(OverscanLevel::Frame))
            .unwrap()
            .unwrap();
        // Overscan samples are 1000..=1003 twice: the median is 1001.5.
        assert_eq!(correction.levels, vec![1001.5]);
        assert_eq!((frame.image.width, frame.image.height), (4, 4));
        assert_eq!(frame.image.data[0], 1000.0 + 100.0 - 1001.5);
        let header = |name: &str| {
            frame
                .headers
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value.clone())
        };
        assert_eq!(header("NAXIS1"), Some(HeaderValue::Integer(4)));
        assert_eq!(
            header("SATURATE"),
            Some(HeaderValue::Float(65535.0 - 1001.5))
        );
        assert_eq!(header("TRIMSEC"), None);
        assert_eq!(header("BIASSEC"), None);
        // A second call meets a frame of another size and does nothing.
        assert_eq!(
            frame
                .apply_overscan(&geometry(OverscanLevel::Frame))
                .unwrap(),
            None
        );
    }

    #[test]
    fn row_level_follows_bias_down_the_readout() {
        let mut frame = raw(500.0);
        frame
            .apply_overscan(&geometry(OverscanLevel::Row))
            .unwrap()
            .unwrap();
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(frame.image.data[y * 4 + x], 100.0 + x as f32, "({x}, {y})");
            }
        }
    }

    #[test]
    fn column_level_falls_back_to_the_frame_median() {
        let mut frame = raw(500.0);
        let correction = frame
            .apply_overscan(&geometry(OverscanLevel::Column))
            .unwrap()
            .unwrap();
        // No optical column has an overscan sample of its own.
        assert_eq!(correction.levels, vec![501.5; 4]);
    }

    #[test]
    fn crop_only_keeps_samples_and_moves_the_origin() {
        let mut frame = raw(0.0);
        let mut overscan = geometry(OverscanLevel::Frame);
        overscan.bias.clear();
        overscan.image = SensorRegion {
            x: 1,
            y: 1,
            width: 3,
            height: 2,
        };
        frame.bayer = Some(BayerLayout {
            pattern: BayerPattern::Rggb,
            x_offset: 0,
            y_offset: 0,
        });
        frame.apply_overscan(&overscan).unwrap().unwrap();
        assert_eq!(frame.image.data[0], 1.0 + 100.0 + 1.0);
        let bayer = frame.bayer.unwrap();
        assert_eq!((bayer.x_offset, bayer.y_offset), (1, 1));
        // The photosite at the new origin keeps the colour it had.
        assert_eq!(bayer.channel_at(0, 0), 2);
        let crpix: Vec<_> = frame
            .headers
            .iter()
            .filter(|(key, _)| key.starts_with("CRPIX"))
            .map(|(_, value)| value.as_f64().unwrap())
            .collect();
        assert_eq!(crpix, vec![2.0, 1.0]);
    }

    #[test]
    fn reads_geometry_from_headers() {
        let frame = raw(0.0);
        let overscan = Overscan::from_headers(&frame.headers, 6, 4)
            .unwrap()
            .unwrap();
        assert_eq!(overscan, geometry(OverscanLevel::Frame));
        assert_eq!(Overscan::from_headers(&[], 6, 4).unwrap(), None);
        let whole = vec![(
            "TRIMSEC".to_string(),
            HeaderValue::String("[1:6,1:4]".into()),
        )];
        assert_eq!(Overscan::from_headers(&whole, 6, 4).unwrap(), None);
        let overlapping = vec![
            (
                "TRIMSEC".to_string(),
                HeaderValue::String("[1:5,1:4]".into()),
            ),
            (
                "BIASSEC".to_string(),
                HeaderValue::String("[5:6,1:4]".into()),
            ),
        ];
        assert!(Overscan::from_headers(&overlapping, 6, 4).is_err());
    }

    #[test]
    fn refuses_geometry_outside_the_sensor() {
        let mut overscan = geometry(OverscanLevel::Frame);
        overscan.bias[0].width = 3;
        assert!(overscan.validate().is_err());
        let mut whole = geometry(OverscanLevel::Frame);
        whole.bias.clear();
        whole.image.width = 6;
        assert!(whole.validate().is_err());
    }

    #[test]
    fn median_of_even_and_odd_counts() {
        assert_eq!(median(&mut []), None);
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), Some(2.5));
    }
}
