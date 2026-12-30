use super::{CalibrationMasters, Problem};
use crate::{FitsFrame, Result};
use serde::{Deserialize, Serialize};
use std::{fmt, str::FromStr};

/// Why a background estimate could not be made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationIssue {
    /// The light or master lacks an exposure needed to match or scale a dark.
    MissingExposure,
    /// No sampled position has both a finite raw and a finite corrected value.
    NoValidSamples,
}

impl fmt::Display for CalibrationIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::MissingExposure => "missing_exposure",
            Self::NoValidSamples => "no_valid_samples",
        })
    }
}

impl FromStr for CalibrationIssue {
    type Err = serde::de::value::Error;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Self::deserialize(serde::de::value::StrDeserializer::new(s))
    }
}

/// Background evidence in the light's own sample units, before flat correction.
#[derive(Clone, Debug, Serialize)]
pub struct CalibrationDiagnostics {
    /// Number of finite raw/corrected sample pairs, counting channels separately.
    pub sample_count: usize,
    /// Median of the original samples.
    pub raw_median: Option<f32>,
    /// Median of the signed differences, not the difference of two medians.
    pub corrected_median: Option<f32>,
    /// Multiplier of the prepared dark signal. Absent without a dark or known scale.
    pub dark_scale: Option<f32>,
    /// Fraction of corrected samples strictly below zero.
    pub negative_fraction: Option<f64>,
    /// Declared BUNIT, "normalized" for declared unit bounds, or "native" if unspecified.
    pub units: String,
    /// Why both medians and the fraction are absent.
    pub indeterminate: Option<CalibrationIssue>,
}

// Centre a patch in each third. Small images use every pixel once.
fn positions(size: usize) -> impl Iterator<Item = usize> {
    (0..3).flat_map(move |third| {
        let start = third * size / 3;
        let end = (third + 1) * size / 3;
        let width = if size < 12 {
            end - start
        } else {
            (size / 6).min(64)
        };
        let first = start + (end - start - width) / 2;
        first..first + width
    })
}

impl CalibrationMasters {
    /// Measure a light after bias and dark subtraction without modifying any image.
    ///
    /// Samples the middle (up to 64 by 64 pixels) of each cell of a 3 by 3
    /// grid. No flat division, clipping, unit conversion or warning threshold
    /// is applied. Supply masters in the light's units. With neither bias nor
    /// dark the corrected samples equal the raw samples.
    ///
    /// Incompatible masters are errors under the same default checks as
    /// [`Self::validate_light_frame`]. Missing exposure alone is indeterminate.
    pub fn calibration_diagnostics(&self, light: &FitsFrame) -> Result<CalibrationDiagnostics> {
        let image = &light.image;
        let units = if light.bounds == Some((0., 1.)) {
            "normalized"
        } else {
            light
                .headers
                .iter()
                .find(|(key, _)| key == "BUNIT")
                .and_then(|(_, value)| value.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("native")
        };
        let mut report = CalibrationDiagnostics {
            sample_count: 0,
            raw_median: None,
            corrected_median: None,
            dark_scale: None,
            negative_fraction: None,
            units: units.to_owned(),
            indeterminate: Some(CalibrationIssue::MissingExposure),
        };
        if let Err(error) = self.validate_light_frame(light) {
            // A pedestal dark needs both times even though its multiplier is one.
            let metadata = light.metadata();
            Self::validate_light_role(&metadata)?;
            let refusals = self.refusals(&metadata.signature, &Default::default());
            if matches!(refusals.as_slice(), [r] if matches!(r.problem, Problem::UnknownExposure)) {
                return Ok(report);
            }
            return Err(error);
        }
        let Some(scale) = self.checked_scale(image, light.exposure_seconds, light.bayer)? else {
            return Ok(report);
        };
        report.dark_scale = self.has_dark().then_some(scale);
        let mut raw = Vec::new();
        let mut corrected = Vec::new();
        for y in positions(image.height) {
            for x in positions(image.width) {
                let first = (y * image.width + x) * image.channels;
                for i in first..first + image.channels {
                    let value = image.data[i];
                    let residual = self.subtract(value, i, scale);
                    if value.is_finite() && residual.is_finite() {
                        raw.push(value);
                        corrected.push(residual);
                    }
                }
            }
        }
        report.sample_count = raw.len();
        if raw.is_empty() {
            report.indeterminate = Some(CalibrationIssue::NoValidSamples);
        } else {
            report.indeterminate = None;
            let negative = corrected.iter().filter(|&&v| v < 0.).count();
            report.negative_fraction = Some(negative as f64 / raw.len() as f64);
            report.raw_median = seiza_stats::median_in_place(&mut raw);
            report.corrected_median = seiza_stats::median_in_place(&mut corrected);
        }
        Ok(report)
    }
}
