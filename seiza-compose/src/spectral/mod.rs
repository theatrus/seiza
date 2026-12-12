//! What a camera records of a star, from its filters' and sensor's curves.
//!
//! Spectrophotometric colour calibration predicts, for each Gaia star, the
//! signal each channel collects: the star's spectrum times the channel's
//! filter transmission times the sensor's quantum efficiency, summed over
//! wavelength. A star's spectrum is Gaia's own when the caller has it: a
//! Gaia DR3 XP spectrum, sampled on a grid of wavelengths
//! ([`SampledSpectrum`]). Otherwise it is a black body, by default the one
//! whose BP − RP through Gaia's own passbands is the star's
//! ([`StarSpectra::GaiaBlackBody`]). The predicted colours follow the
//! camera's real response across hot and cool stars, so the stars need
//! only fix each channel's overall scale: one number per channel, not a
//! line.
//!
//! A black body misses absorption lines and molecular bands. Across
//! broadband filters that shifts every star's predicted colour by a smooth
//! amount, which the per-channel scale absorbs, except for M dwarfs, whose
//! bands are deep: the default fit range stops short of them. An XP
//! spectrum has the bands, at Gaia's low resolution.

mod cie;
mod data;

pub use cie::{CameraMatrix, GaiaXpColor, gaia_dr4_xp_color};

use crate::space::WorkingSpace;
use crate::{Error, Result};
use serde::{Deserialize, Serialize};

/// A curve over wavelength: a filter's transmission or a sensor's quantum
/// efficiency, from 0 to 1, linear between its points and 0 outside them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Curve {
    /// Wavelength in nanometres, increasing, and the value there.
    points: Vec<(f32, f32)>,
}

/// The names [`Curve::named`] knows.
pub const CURVE_NAMES: [&str; 67] = [
    "sony-imx571",
    "sony-imx455",
    "sony-imx585",
    "chroma-27040-lum",
    "chroma-27041-red",
    "chroma-27042-green",
    "chroma-27043-blue",
    "chroma-27001-ha-3nm",
    "chroma-27006-oiii-3nm",
    "chroma-27009-sii-3nm",
    "antlia-lrgb-v-pro-lum",
    "antlia-lrgb-v-pro-red",
    "antlia-lrgb-v-pro-green",
    "antlia-lrgb-v-pro-blue",
    "astronomik-deep-sky-red",
    "astronomik-deep-sky-green",
    "astronomik-deep-sky-blue",
    "baader-lrgb-cmos-red",
    "baader-lrgb-cmos-green",
    "baader-lrgb-cmos-blue",
    "chroma-27055-sloan-u",
    "chroma-27056-sloan-g",
    "chroma-27057-sloan-r",
    "chroma-27058-sloan-i",
    "chroma-27059-sloan-z",
    "antlia-3nm-pro-ha",
    "antlia-3nm-pro-oiii",
    "antlia-3nm-pro-sii",
    "baader-ultra-3.5nm-ha",
    "baader-ultra-3.5nm-oiii",
    "baader-ultra-3.5nm-sii",
    "astronomik-maxfr-6nm-ha",
    "astronomik-maxfr-6nm-oiii",
    "astronomik-maxfr-6nm-sii",
    "sony-imx571c-red",
    "sony-imx571c-green",
    "sony-imx571c-blue",
    "sony-imx455c-red",
    "sony-imx455c-green",
    "sony-imx455c-blue",
    "sony-imx585c-red",
    "sony-imx585c-green",
    "sony-imx585c-blue",
    "sony-imx533c-red",
    "sony-imx533c-green",
    "sony-imx533c-blue",
    "sony-imx294c-red",
    "sony-imx294c-green",
    "sony-imx294c-blue",
    "uv-ir-cut",
    "chroma-27002-ha-5nm",
    "chroma-27003-ha-8nm",
    "chroma-27007-oiii-5nm",
    "chroma-27008-oiii-8nm",
    "chroma-27010-sii-5nm",
    "chroma-27011-sii-8nm",
    "chroma-27013-nii-3nm",
    "chroma-27068-heii-4nm",
    "astronomik-maxfr-12nm-ha",
    "astronomik-maxfr-12nm-oiii",
    "astronomik-maxfr-12nm-sii",
    "baader-cmos-6.5nm-ha",
    "baader-cmos-6.5nm-oiii",
    "baader-cmos-6.5nm-sii",
    "antlia-4.5nm-edge-ha",
    "antlia-4.5nm-edge-oiii",
    "antlia-4.5nm-edge-sii",
];

impl Curve {
    /// A curve through `points`, wavelength in nanometres first. Fails
    /// unless there are at least two points, every value is finite and
    /// not negative, and the wavelengths increase.
    pub fn new(points: Vec<(f32, f32)>) -> Result<Self> {
        if points.len() < 2 {
            return Err(Error::Color("a curve needs at least two points".into()));
        }
        if points
            .iter()
            .any(|(nm, value)| !nm.is_finite() || !value.is_finite() || *value < 0.0)
        {
            return Err(Error::Color(
                "a curve's wavelengths and values are finite, and its values not negative".into(),
            ));
        }
        if points.windows(2).any(|pair| pair[1].0 <= pair[0].0) {
            return Err(Error::Color("a curve's wavelengths must increase".into()));
        }
        Ok(Self { points })
    }

    /// A curve Seiza ships, by one of [`CURVE_NAMES`].
    pub fn named(name: &str) -> Option<Self> {
        let points = match name {
            "sony-imx571" | "sony-imx455" => data::SONY_IMX571_IMX455,
            "chroma-27040-lum" => data::CHROMA_27040_LUM,
            "chroma-27041-red" => data::CHROMA_27041_RED,
            "chroma-27042-green" => data::CHROMA_27042_GREEN,
            "chroma-27043-blue" => data::CHROMA_27043_BLUE,
            "chroma-27001-ha-3nm" => data::CHROMA_27001_HA_3NM,
            "chroma-27006-oiii-3nm" => data::CHROMA_27006_OIII_3NM,
            "chroma-27009-sii-3nm" => data::CHROMA_27009_SII_3NM,
            "sony-imx585" => data::SONY_IMX585,
            "antlia-lrgb-v-pro-lum" => data::ANTLIA_LRGB_V_PRO_LUM,
            "antlia-lrgb-v-pro-red" => data::ANTLIA_LRGB_V_PRO_RED,
            "antlia-lrgb-v-pro-green" => data::ANTLIA_LRGB_V_PRO_GREEN,
            "antlia-lrgb-v-pro-blue" => data::ANTLIA_LRGB_V_PRO_BLUE,
            "astronomik-deep-sky-red" => data::ASTRONOMIK_DEEP_SKY_RED,
            "astronomik-deep-sky-green" => data::ASTRONOMIK_DEEP_SKY_GREEN,
            "astronomik-deep-sky-blue" => data::ASTRONOMIK_DEEP_SKY_BLUE,
            "baader-lrgb-cmos-red" => data::BAADER_LRGB_CMOS_RED,
            "baader-lrgb-cmos-green" => data::BAADER_LRGB_CMOS_GREEN,
            "baader-lrgb-cmos-blue" => data::BAADER_LRGB_CMOS_BLUE,
            "chroma-27055-sloan-u" => data::CHROMA_27055_SLOAN_U,
            "chroma-27056-sloan-g" => data::CHROMA_27056_SLOAN_G,
            "chroma-27057-sloan-r" => data::CHROMA_27057_SLOAN_R,
            "chroma-27058-sloan-i" => data::CHROMA_27058_SLOAN_I,
            "chroma-27059-sloan-z" => data::CHROMA_27059_SLOAN_Z,
            "antlia-3nm-pro-ha" => data::ANTLIA_3NM_PRO_HA,
            "antlia-3nm-pro-oiii" => data::ANTLIA_3NM_PRO_OIII,
            "antlia-3nm-pro-sii" => data::ANTLIA_3NM_PRO_SII,
            "baader-ultra-3.5nm-ha" => data::BAADER_ULTRA_3_5NM_HA,
            "baader-ultra-3.5nm-oiii" => data::BAADER_ULTRA_3_5NM_OIII,
            "baader-ultra-3.5nm-sii" => data::BAADER_ULTRA_3_5NM_SII,
            "astronomik-maxfr-6nm-ha" => data::ASTRONOMIK_MAXFR_6NM_HA,
            "astronomik-maxfr-6nm-oiii" => data::ASTRONOMIK_MAXFR_6NM_OIII,
            "astronomik-maxfr-6nm-sii" => data::ASTRONOMIK_MAXFR_6NM_SII,
            "chroma-27002-ha-5nm" => data::CHROMA_27002_HA_5NM,
            "chroma-27003-ha-8nm" => data::CHROMA_27003_HA_8NM,
            "chroma-27007-oiii-5nm" => data::CHROMA_27007_OIII_5NM,
            "chroma-27008-oiii-8nm" => data::CHROMA_27008_OIII_8NM,
            "chroma-27010-sii-5nm" => data::CHROMA_27010_SII_5NM,
            "chroma-27011-sii-8nm" => data::CHROMA_27011_SII_8NM,
            "chroma-27013-nii-3nm" => data::CHROMA_27013_NII_3NM,
            "chroma-27068-heii-4nm" => data::CHROMA_27068_HEII_4NM,
            "astronomik-maxfr-12nm-ha" => data::ASTRONOMIK_MAXFR_12NM_HA,
            "astronomik-maxfr-12nm-oiii" => data::ASTRONOMIK_MAXFR_12NM_OIII,
            "astronomik-maxfr-12nm-sii" => data::ASTRONOMIK_MAXFR_12NM_SII,
            "baader-cmos-6.5nm-ha" => data::BAADER_CMOS_6_5NM_HA,
            "baader-cmos-6.5nm-oiii" => data::BAADER_CMOS_6_5NM_OIII,
            "baader-cmos-6.5nm-sii" => data::BAADER_CMOS_6_5NM_SII,
            "antlia-4.5nm-edge-ha" => data::ANTLIA_4_5NM_EDGE_HA,
            "antlia-4.5nm-edge-oiii" => data::ANTLIA_4_5NM_EDGE_OIII,
            "antlia-4.5nm-edge-sii" => data::ANTLIA_4_5NM_EDGE_SII,
            "sony-imx571c-red" => data::SONY_IMX571C_RED,
            "sony-imx571c-green" => data::SONY_IMX571C_GREEN,
            "sony-imx571c-blue" => data::SONY_IMX571C_BLUE,
            "sony-imx455c-red" => data::SONY_IMX455C_RED,
            "sony-imx455c-green" => data::SONY_IMX455C_GREEN,
            "sony-imx455c-blue" => data::SONY_IMX455C_BLUE,
            "sony-imx585c-red" => data::SONY_IMX585C_RED,
            "sony-imx585c-green" => data::SONY_IMX585C_GREEN,
            "sony-imx585c-blue" => data::SONY_IMX585C_BLUE,
            "sony-imx533c-red" => data::SONY_IMX533C_RED,
            "sony-imx533c-green" => data::SONY_IMX533C_GREEN,
            "sony-imx533c-blue" => data::SONY_IMX533C_BLUE,
            "sony-imx294c-red" => data::SONY_IMX294C_RED,
            "sony-imx294c-green" => data::SONY_IMX294C_GREEN,
            "sony-imx294c-blue" => data::SONY_IMX294C_BLUE,
            "uv-ir-cut" => data::UV_IR_CUT,
            _ => return None,
        };
        Some(Self {
            points: points.to_vec(),
        })
    }

    /// The curve's points, wavelength in nanometres first.
    pub fn points(&self) -> &[(f32, f32)] {
        &self.points
    }

    /// The value at `nm` nanometres: 0 outside the curve.
    pub fn at(&self, nm: f64) -> f64 {
        let nm = nm as f32;
        let (first, last) = (self.points[0], self.points[self.points.len() - 1]);
        if !(first.0..=last.0).contains(&nm) {
            return 0.0;
        }
        let above = self.points.partition_point(|(x, _)| *x <= nm);
        if above == 0 || above >= self.points.len() {
            return f64::from(last.1);
        }
        let (x0, y0) = self.points[above - 1];
        let (x1, y1) = self.points[above];
        let t = (nm - x0) / (x1 - x0);
        f64::from(y0 + t * (y1 - y0))
    }
}

/// One channel's response: its filter, the sensor behind it, and, for a
/// narrowband filter, the emission line it is meant for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Passband {
    pub filter: Curve,
    pub sensor: Curve,
    /// The line's wavelength in nanometres, such as 656.28 for H-alpha:
    /// what [`SpectralWhite::EqualLineFlux`] renders equal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_nm: Option<f64>,
}

/// The wavelengths the sums run over, in nanometres: what silicon sees.
const SPAN_NM: (f64, f64) = (300.0, 1100.0);
/// The step of the sums: fine enough for a 3 nm bandpass.
const STEP_NM: f64 = 0.25;
/// The second radiation constant, h c / k, in nanometre kelvins.
const C2_NM_K: f64 = 1.438_776_877e7;

impl Passband {
    /// The fraction of photons at `nm` nanometres the channel records.
    pub fn response(&self, nm: f64) -> f64 {
        self.filter.at(nm) * self.sensor.at(nm)
    }

    /// Photons a black body at `kelvin` gives this channel, in arbitrary
    /// units that are the same for every passband.
    pub fn black_body_photons(&self, kelvin: f64) -> f64 {
        let steps = ((SPAN_NM.1 - SPAN_NM.0) / STEP_NM) as usize;
        (0..=steps)
            .map(|step| SPAN_NM.0 + step as f64 * STEP_NM)
            .map(|nm| {
                let response = self.response(nm);
                if response == 0.0 {
                    return 0.0;
                }
                response * black_body_density(nm, kelvin)
            })
            .sum::<f64>()
            * STEP_NM
    }

    /// Photons a star of `spectrum` gives this channel, in the units of
    /// [`Passband::black_body_photons`] up to a factor shared by every
    /// passband for the same star. Beyond the spectrum's ends, within 300 to
    /// 1100 nm, the star continues as a black body at `kelvin`, scaled to
    /// meet the spectrum's last 10 nm at each end.
    pub fn spectrum_photons(&self, spectrum: &SampledSpectrum, kelvin: f64) -> f64 {
        let (blue, red) = spectrum.end_scales(kelvin);
        let (first, _) = spectrum.span();
        let steps = ((SPAN_NM.1 - SPAN_NM.0) / STEP_NM) as usize;
        (0..=steps)
            .map(|step| SPAN_NM.0 + step as f64 * STEP_NM)
            .map(|nm| {
                let response = self.response(nm);
                if response == 0.0 {
                    return 0.0;
                }
                let density = match spectrum.at(nm) {
                    Some(flux) => flux * nm,
                    None if nm < first => blue * black_body_density(nm, kelvin),
                    None => red * black_body_density(nm, kelvin),
                };
                response * density
            })
            .sum::<f64>()
            * STEP_NM
    }

    /// Photons an emission line gives this channel, per unit of the line's
    /// energy flux, in the units of [`Passband::black_body_photons`] up to
    /// one shared factor. `None` without a line.
    fn line_photons(&self) -> Option<f64> {
        self.line_nm.map(|nm| self.response(nm) * nm)
    }
}

/// Photon spectral radiance of a black body at `kelvin`, at `nm`
/// nanometres: B_λ λ / (h c) ∝ λ⁻⁴ / (e^(c₂/λT) − 1), with λ in micrometres
/// so the numbers stay near 1.
fn black_body_density(nm: f64, kelvin: f64) -> f64 {
    let microns = nm / 1000.0;
    1.0 / (microns.powi(4) * (C2_NM_K / (nm * kelvin)).exp_m1())
}

/// A star's Gaia DR3 XP spectrum, sampled on a grid of wavelengths: flux
/// per unit wavelength (W m⁻² nm⁻¹, though only its shape matters here).
/// The Gaia archive samples it every 2 nm from 336 to 1020 nm; GAVO's
/// mirror every 10 nm from 400 to 800 nm.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SampledSpectrum {
    /// Wavelength in nanometres, increasing, and the flux there.
    points: Vec<(f32, f32)>,
}

impl SampledSpectrum {
    /// A spectrum of `fluxes` at `wavelengths` in nanometres. A negative
    /// flux, which noise gives at the faint ends, counts as none. Fails
    /// unless there are as many fluxes as wavelengths and at least two,
    /// the wavelengths increase, every value is finite, and there is some
    /// light.
    pub fn new(wavelengths: &[f32], fluxes: &[f32]) -> Result<Self> {
        if wavelengths.len() != fluxes.len() || wavelengths.len() < 2 {
            return Err(Error::Color(format!(
                "a sampled spectrum needs a flux at each of two or more wavelengths, not {} fluxes at {} wavelengths",
                fluxes.len(),
                wavelengths.len()
            )));
        }
        if wavelengths
            .iter()
            .chain(fluxes)
            .any(|value| !value.is_finite())
        {
            return Err(Error::Color(
                "a spectrum's wavelengths and fluxes must be finite".into(),
            ));
        }
        if wavelengths.windows(2).any(|pair| pair[1] <= pair[0]) {
            return Err(Error::Color(
                "a spectrum's wavelengths must increase".into(),
            ));
        }
        let points = wavelengths
            .iter()
            .zip(fluxes)
            .map(|(nm, flux)| (*nm, flux.max(0.0)))
            .collect::<Vec<_>>();
        if points.iter().all(|(_, flux)| *flux == 0.0) {
            return Err(Error::Color("a spectrum with no flux".into()));
        }
        Ok(Self { points })
    }

    /// The samples, wavelength in nanometres first.
    pub fn points(&self) -> &[(f32, f32)] {
        &self.points
    }

    /// The flux at `nm` nanometres, linear between samples; `None` outside
    /// the spectrum.
    pub fn at(&self, nm: f64) -> Option<f64> {
        let (first, last) = (self.points[0].0, self.points[self.points.len() - 1].0);
        if !(f64::from(first)..=f64::from(last)).contains(&nm) {
            return None;
        }
        let above = self.points.partition_point(|(x, _)| f64::from(*x) <= nm);
        if above >= self.points.len() {
            return Some(f64::from(self.points[self.points.len() - 1].1));
        }
        let (x0, y0) = self.points[above - 1];
        let (x1, y1) = self.points[above];
        let t = (nm - f64::from(x0)) / f64::from(x1 - x0);
        Some(f64::from(y0) + t * f64::from(y1 - y0))
    }

    /// The first and last wavelengths, in nanometres.
    fn span(&self) -> (f64, f64) {
        (
            f64::from(self.points[0].0),
            f64::from(self.points[self.points.len() - 1].0),
        )
    }

    /// The factors that carry a black body at `kelvin` onto the spectrum's
    /// blue and red ends: each the ratio of the spectrum's photons to the
    /// black body's over the samples within 10 nm of the end.
    fn end_scales(&self, kelvin: f64) -> (f64, f64) {
        let (first, last) = self.span();
        let scale = |near: &dyn Fn(f64) -> bool| {
            let (mut star, mut body) = (0.0, 0.0);
            for (nm, flux) in &self.points {
                let nm = f64::from(*nm);
                if near(nm) {
                    star += f64::from(*flux) * nm;
                    body += black_body_density(nm, kelvin);
                }
            }
            if body > 0.0 { star / body } else { 0.0 }
        };
        (
            scale(&|nm| nm <= first + 10.0),
            scale(&|nm| nm >= last - 10.0),
        )
    }
}

/// The spectrum a star without its own XP spectrum is given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StarSpectra {
    /// The black body whose BP − RP through Gaia's EDR3 passbands is the
    /// star's: it has the star's measured slope from 330 to 1050 nm.
    #[default]
    GaiaBlackBody,
    /// The black body at the effective temperature of a main sequence star
    /// of the star's BP − RP ([`star_temperature`]). Across Gaia's bands a
    /// real star is bluer than the black body at its temperature (the Sun's
    /// BP − RP is 0.82; a 5772 K black body's is 0.87), so this predicts
    /// every star a little redder than it is.
    DwarfSequence,
}

/// What a spectral calibration renders white.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpectralWhite {
    /// A star of the white reference's BP − RP colour, the Sun's by default.
    #[default]
    Star,
    /// Emission lines of equal energy flux, one in each channel at its
    /// passband's [`Passband::line_nm`]: so that line ratios in a
    /// narrowband image are physical, with filters of different width and
    /// a sensor of different efficiency at each line accounted for.
    EqualLineFlux,
}

/// The channels' responses, for a spectrophotometric colour calibration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectralModel {
    /// The three channels' passbands, in the image's channel order. The
    /// middle channel is the reference whose gain is 1.
    pub passbands: [Passband; 3],
    #[serde(default)]
    pub white: SpectralWhite,
    /// The spectrum of a star without its own XP spectrum.
    #[serde(default)]
    pub stars: StarSpectra,
    /// The space whose primaries the calibrated channels become. With a
    /// space, a calibration through this model carries the camera's red,
    /// green and blue to that space's through the model's
    /// [`SpectralModel::camera_matrix`], and the colours it gives a star
    /// ([`SpectralModel::star_rgb`], [`crate::StarTints`]) are in that
    /// space too. `None` leaves the camera's channels as they are, and the
    /// host decides which primaries they stand for. A space needs a star
    /// as white ([`SpectralWhite::Star`]): rendering equal line fluxes is
    /// false colour.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub space: Option<WorkingSpace>,
}

impl SpectralModel {
    /// Sony IMX571 or IMX455 behind Chroma's red, green and blue filters.
    pub fn chroma_rgb_imx571() -> Self {
        let band = |filter: &str| Passband {
            filter: Curve::named(filter).expect("a shipped curve"),
            sensor: Curve::named("sony-imx571").expect("a shipped curve"),
            line_nm: None,
        };
        Self {
            passbands: [
                band("chroma-27041-red"),
                band("chroma-27042-green"),
                band("chroma-27043-blue"),
            ],
            white: SpectralWhite::Star,
            stars: StarSpectra::GaiaBlackBody,
            space: None,
        }
    }

    /// What the channels, calibrated to render a star of `white_bp_rp`
    /// white, are in CIE XYZ: a least-squares fit of the colour-matching
    /// functions to the channels' curves ([`CameraMatrix`]). Fails for a
    /// model that renders equal line fluxes white, whose colours are false,
    /// for a white reference that is not a finite colour, and for channels
    /// that do not see three different colours.
    pub fn camera_matrix(&self, white_bp_rp: f64) -> Result<CameraMatrix> {
        if self.white != SpectralWhite::Star {
            return Err(Error::Color(
                "a camera matrix needs a star as white; equal line fluxes are false colour".into(),
            ));
        }
        if !white_bp_rp.is_finite() {
            return Err(Error::Color(format!(
                "a white reference of BP − RP {white_bp_rp} has no colour"
            )));
        }
        let kelvin = self.temperature(white_bp_rp);
        let white = self
            .passbands
            .each_ref()
            .map(|band| band.black_body_photons(kelvin));
        cie::camera_matrix(&self.passbands, white)
    }

    /// The black-body temperature this model gives a star of `bp_rp`.
    pub fn temperature(&self, bp_rp: f64) -> f64 {
        match self.stars {
            StarSpectra::GaiaBlackBody => gaia_black_body_temperature(bp_rp),
            StarSpectra::DwarfSequence => star_temperature(bp_rp),
        }
    }

    /// Checks that every passband passes some light, that
    /// [`SpectralWhite::EqualLineFlux`] has a line in every passband, and
    /// that a model with a [`SpectralModel::space`] renders a star white.
    pub fn validate(&self) -> Result<()> {
        if self.space.is_some() && self.white != SpectralWhite::Star {
            return Err(Error::Color(
                "rendering calibrated colours in a space needs a star as white; equal line fluxes are false colour".into(),
            ));
        }
        for (channel, passband) in self.passbands.iter().enumerate() {
            let photons = passband.black_body_photons(5772.0);
            if !photons.is_finite() || photons <= 0.0 {
                return Err(Error::Color(format!(
                    "channel {channel}'s filter and sensor pass no light between 300 and 1100 nm"
                )));
            }
            if self.white == SpectralWhite::EqualLineFlux {
                match passband.line_photons() {
                    Some(photons) if photons > 0.0 => {}
                    Some(_) => {
                        return Err(Error::Color(format!(
                            "channel {channel}'s filter passes nothing at its line"
                        )));
                    }
                    None => {
                        return Err(Error::Color(format!(
                            "rendering equal line fluxes needs channel {channel}'s line wavelength"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// The colours, `−2.5 log10(first / middle)` and `−2.5 log10(last /
    /// middle)`, that the channels record of a star of colour `bp_rp`
    /// through a camera of unit gain in every channel.
    pub fn star_colors(&self, bp_rp: f64) -> [f64; 2] {
        let kelvin = self.temperature(bp_rp);
        colors(
            self.passbands
                .each_ref()
                .map(|band| band.black_body_photons(kelvin)),
        )
    }

    /// The colours, as [`SpectralModel::star_colors`] gives them, of a star
    /// of colour `bp_rp` whose XP spectrum is `spectrum`.
    pub fn spectrum_colors(&self, spectrum: &SampledSpectrum, bp_rp: f64) -> [f64; 2] {
        let kelvin = self.temperature(bp_rp);
        colors(
            self.passbands
                .each_ref()
                .map(|band| band.spectrum_photons(spectrum, kelvin)),
        )
    }

    /// The linear values of the three channels that a calibrated image
    /// gives a star of colour `bp_rp`, beside what the model renders white
    /// ([`SpectralModel::white_colors`] of `white_bp_rp`), with the
    /// brightest channel at 1. A star of the white reference's colour is
    /// `[1, 1, 1]`; a redder star has less in the last channel, a bluer
    /// one less in the first.
    ///
    /// With a [`SpectralModel::space`], the values are in that space's
    /// primaries: the camera's, through [`SpectralModel::camera_matrix`],
    /// brought inside the space's gamut as
    /// [`crate::space::within_gamut`] does.
    pub fn star_rgb(&self, bp_rp: f64, white_bp_rp: f64) -> Result<[f32; 3]> {
        self.star_rendering(white_bp_rp)?
            .rgb(self.star_colors(bp_rp), bp_rp)
    }

    /// What [`SpectralModel::star_rgb`] needs of the white reference, found
    /// once for many stars.
    pub(crate) fn star_rendering(&self, white_bp_rp: f64) -> Result<StarRendering> {
        let white = self.white_colors(white_bp_rp)?;
        let space = match self.space {
            Some(space) => Some((self.camera_matrix(white_bp_rp)?.to_space(space), space)),
            None => None,
        };
        Ok(StarRendering { white, space })
    }

    /// The colours, as [`SpectralModel::star_colors`] gives them, of what
    /// the calibration renders white: a star of `white_bp_rp`, or equal
    /// line fluxes.
    pub fn white_colors(&self, white_bp_rp: f64) -> Result<[f64; 2]> {
        match self.white {
            SpectralWhite::Star => Ok(self.star_colors(white_bp_rp)),
            SpectralWhite::EqualLineFlux => {
                let photons = self.passbands.each_ref().map(Passband::line_photons);
                let [Some(a), Some(b), Some(c)] = photons else {
                    return Err(Error::Color(
                        "rendering equal line fluxes needs each channel's line wavelength".into(),
                    ));
                };
                Ok(colors([a, b, c]))
            }
        }
    }
}

/// How a model renders stars' colours: beside its white reference's
/// colours, and into its space when it has one.
pub(crate) struct StarRendering {
    white: [f64; 2],
    /// The matrix from calibrated camera channels to the space, and the
    /// space.
    space: Option<([[f32; 3]; 3], WorkingSpace)>,
}

impl StarRendering {
    /// [`SpectralModel::star_rgb`] of a star whose colours, as
    /// [`SpectralModel::star_colors`] gives them, are `star`; `bp_rp` is
    /// the star's colour, for the error.
    pub(crate) fn rgb(&self, star: [f64; 2], bp_rp: f64) -> Result<[f32; 3]> {
        let camera = rgb_beside(star, self.white, bp_rp)?;
        let Some((matrix, space)) = self.space else {
            return Ok(camera);
        };
        let light =
            crate::space::within_gamut(crate::space::apply(matrix, camera), space.luma_weights());
        let brightest = light.into_iter().fold(0.0_f32, f32::max);
        if !(brightest.is_finite() && brightest > 0.0) {
            return Err(Error::Color(format!(
                "a star of BP − RP {bp_rp} has no colour in {space}"
            )));
        }
        Ok(light.map(|value| value / brightest))
    }
}

/// [`SpectralModel::star_rgb`] of a star whose colours are `star`, beside
/// the white colours `white`, both as [`SpectralModel::star_colors`] gives
/// them; `bp_rp` is the star's colour, for the error. A channel that is not
/// a finite positive value, as when a passband passes none of the star's
/// light, is refused.
pub(crate) fn rgb_beside(star: [f64; 2], white: [f64; 2], bp_rp: f64) -> Result<[f32; 3]> {
    let beside_middle = |channel: usize| 10.0_f64.powf(-0.4 * (star[channel] - white[channel]));
    let rgb = [beside_middle(0), 1.0, beside_middle(1)];
    if rgb.iter().any(|value| !value.is_finite() || *value <= 0.0) {
        return Err(Error::Color(format!(
            "a star of BP − RP {bp_rp} has no colour through these passbands"
        )));
    }
    let brightest = rgb.into_iter().fold(0.0_f64, f64::max);
    Ok(rgb.map(|value| (value / brightest) as f32))
}

fn colors(photons: [f64; 3]) -> [f64; 2] {
    [
        -2.5 * (photons[0] / photons[1]).log10(),
        -2.5 * (photons[2] / photons[1]).log10(),
    ]
}

/// Gaia BP − RP colour and effective temperature in kelvins of main
/// sequence stars from B9 to M5: E. Mamajek, "A Modern Mean Dwarf Stellar
/// Color and Effective Temperature Sequence", version 2022.04.16, after
/// Pecaut & Mamajek (2013, ApJS 208, 9).
const DWARF_SEQUENCE: [(f64, f64); 54] = [
    (-0.120, 10700.0),
    (-0.087, 10400.0),
    (-0.037, 9700.0),
    (0.005, 9300.0),
    (0.068, 8800.0),
    (0.110, 8600.0),
    (0.166, 8250.0),
    (0.194, 8100.0),
    (0.222, 7910.0),
    (0.263, 7760.0),
    (0.320, 7590.0),
    (0.327, 7400.0),
    (0.377, 7220.0),
    (0.434, 7020.0),
    (0.490, 6820.0),
    (0.518, 6750.0),
    (0.546, 6670.0),
    (0.587, 6550.0),
    (0.640, 6350.0),
    (0.670, 6280.0),
    (0.694, 6180.0),
    (0.719, 6050.0),
    (0.767, 5990.0),
    (0.784, 5930.0),
    (0.803, 5860.0),
    (0.823, 5770.0),
    (0.832, 5720.0),
    (0.841, 5680.0),
    (0.850, 5660.0),
    (0.869, 5600.0),
    (0.880, 5550.0),
    (0.900, 5480.0),
    (0.950, 5380.0),
    (0.983, 5270.0),
    (1.010, 5170.0),
    (1.100, 5100.0),
    (1.210, 4830.0),
    (1.340, 4600.0),
    (1.430, 4440.0),
    (1.530, 4300.0),
    (1.700, 4100.0),
    (1.730, 3990.0),
    (1.790, 3930.0),
    (1.840, 3850.0),
    (1.970, 3770.0),
    (2.090, 3660.0),
    (2.130, 3620.0),
    (2.230, 3560.0),
    (2.390, 3470.0),
    (2.500, 3430.0),
    (2.780, 3270.0),
    (2.940, 3210.0),
    (3.160, 3110.0),
    (3.350, 3060.0),
];

/// The effective temperature in kelvins of a main sequence star of Gaia
/// colour `bp_rp`, interpolated along the dwarf sequence and held at its
/// ends (10 700 K and 3 060 K).
pub fn star_temperature(bp_rp: f64) -> f64 {
    let (first, last) = (DWARF_SEQUENCE[0], DWARF_SEQUENCE[DWARF_SEQUENCE.len() - 1]);
    if !bp_rp.is_finite() || bp_rp <= first.0 {
        return first.1;
    }
    if bp_rp >= last.0 {
        return last.1;
    }
    let above = DWARF_SEQUENCE.partition_point(|(colour, _)| *colour <= bp_rp);
    let (c0, t0) = DWARF_SEQUENCE[above - 1];
    let (c1, t1) = DWARF_SEQUENCE[above];
    t0 + (bp_rp - c0) / (c1 - c0) * (t1 - t0)
}

/// The temperature in kelvins of the black body whose BP − RP colour
/// through Gaia's EDR3 passbands is `bp_rp`, interpolated in its logarithm
/// and held at the table's ends (25 561 K at −0.35, 1 982 K at 3.5).
pub fn gaia_black_body_temperature(bp_rp: f64) -> f64 {
    let table = &data::GAIA_BLACK_BODY;
    let (first, last) = (table[0], table[table.len() - 1]);
    if !bp_rp.is_finite() || bp_rp <= first.0 {
        return first.1;
    }
    if bp_rp >= last.0 {
        return last.1;
    }
    let above = table.partition_point(|(colour, _)| *colour <= bp_rp);
    let (c0, t0) = table[above - 1];
    let (c1, t1) = table[above];
    (t0.ln() + (bp_rp - c0) / (c1 - c0) * (t1.ln() - t0.ln())).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where a curve reaches half its peak on each side, in nanometres.
    fn half_peak(curve: &Curve) -> (f32, f32) {
        let peak = curve
            .points()
            .iter()
            .map(|(_, value)| *value)
            .fold(0.0, f32::max);
        let above: Vec<f32> = curve
            .points()
            .iter()
            .filter(|(_, value)| *value >= peak / 2.0)
            .map(|(nm, _)| *nm)
            .collect();
        (above[0], above[above.len() - 1])
    }

    /// Each narrowband curve passes its line, and is as wide as its name
    /// says, within the half nanometre the curves are sampled at.
    #[test]
    fn narrowband_curves_pass_their_lines_at_their_widths() {
        for (name, line, width) in [
            ("chroma-27002-ha-5nm", 656.3, 5.0),
            ("chroma-27003-ha-8nm", 656.3, 8.0),
            ("chroma-27007-oiii-5nm", 500.7, 5.0),
            ("chroma-27008-oiii-8nm", 500.7, 8.0),
            ("chroma-27010-sii-5nm", 671.7, 5.0),
            ("chroma-27011-sii-8nm", 671.7, 8.0),
            ("chroma-27013-nii-3nm", 658.4, 3.0),
            ("chroma-27068-heii-4nm", 468.6, 4.0),
            ("astronomik-maxfr-12nm-ha", 656.3, 12.0),
            ("baader-cmos-6.5nm-oiii", 500.7, 6.5),
        ] {
            let curve = Curve::named(name).unwrap();
            let (low, high) = half_peak(&curve);
            assert!(low < line && line < high, "{name}: {low} to {high}");
            assert!(
                ((high - low) - width).abs() <= 1.5,
                "{name}: {} nm wide",
                high - low
            );
        }
    }

    fn band(filter: &str) -> Passband {
        Passband {
            filter: Curve::named(filter).unwrap(),
            sensor: Curve::named("sony-imx571").unwrap(),
            line_nm: None,
        }
    }

    #[test]
    fn every_named_curve_loads_and_passes_light() {
        for name in CURVE_NAMES {
            let curve = Curve::named(name).unwrap();
            assert!(Curve::new(curve.points().to_vec()).is_ok(), "{name}");
            assert!(
                curve.points().iter().any(|(_, value)| *value > 0.5),
                "{name}"
            );
        }
        assert!(Curve::named("no-such-filter").is_none());
    }

    #[test]
    fn a_curve_is_linear_between_points_and_zero_outside() {
        let curve = Curve::new(vec![(500.0, 0.0), (510.0, 1.0), (520.0, 0.5)]).unwrap();
        assert_eq!(curve.at(499.0), 0.0);
        assert!((curve.at(505.0) - 0.5).abs() < 1e-6);
        assert!((curve.at(515.0) - 0.75).abs() < 1e-6);
        assert_eq!(curve.at(520.5), 0.0);
        assert!(Curve::new(vec![(500.0, 1.0)]).is_err());
        assert!(Curve::new(vec![(500.0, 1.0), (500.0, 1.0)]).is_err());
        assert!(Curve::new(vec![(500.0, -1.0), (510.0, 1.0)]).is_err());
    }

    #[test]
    fn the_dwarf_sequence_gives_the_suns_temperature_at_its_colour() {
        assert!((star_temperature(0.823) - 5770.0).abs() < 1.0);
        assert_eq!(star_temperature(-1.0), 10700.0);
        assert_eq!(star_temperature(9.0), 3060.0);
        assert!(
            DWARF_SEQUENCE
                .windows(2)
                .all(|pair| pair[1].0 > pair[0].0 && pair[1].1 <= pair[0].1)
        );
    }

    #[test]
    fn redder_stars_are_predicted_redder_through_rgb_filters() {
        let model = SpectralModel::chroma_rgb_imx571();
        model.validate().unwrap();
        let hot = model.star_colors(0.0);
        let sun = model.star_colors(0.823);
        let cool = model.star_colors(1.6);
        // −2.5 log(R/G) falls as stars redden; −2.5 log(B/G) rises.
        assert!(
            hot[0] > sun[0] && sun[0] > cool[0],
            "{hot:?} {sun:?} {cool:?}"
        );
        assert!(
            hot[1] < sun[1] && sun[1] < cool[1],
            "{hot:?} {sun:?} {cool:?}"
        );
        // Through these filters a Sun-like star is nearly white: the
        // camera's colours are within half a magnitude of neutral.
        assert!(sun[0].abs() < 0.5 && sun[1].abs() < 0.5, "{sun:?}");
    }

    #[test]
    fn a_black_body_matches_planck_through_a_narrow_box() {
        // A 1 nm box at 600 nm: the sum is the photon radiance there.
        let filter = Curve::new(vec![(599.5, 1.0), (600.5, 1.0)]).unwrap();
        let flat = Curve::new(vec![(300.0, 1.0), (1100.0, 1.0)]).unwrap();
        let band = Passband {
            filter,
            sensor: flat,
            line_nm: None,
        };
        let kelvin = 5772.0;
        let microns: f64 = 0.6;
        let planck = 1.0 / (microns.powi(4) * (C2_NM_K / (600.0 * kelvin)).exp_m1());
        let summed = band.black_body_photons(kelvin);
        assert!((summed / planck - 1.0).abs() < 0.3, "{summed} {planck}");
    }

    #[test]
    fn a_model_with_a_space_gives_star_colours_in_that_space() {
        let camera = SpectralModel::chroma_rgb_imx571();
        let mut wide = camera.clone();
        wide.space = Some(WorkingSpace::Rec2020);
        wide.validate().unwrap();
        // The white star stays white.
        let sun = wide.star_rgb(0.82, 0.82).unwrap();
        assert!(
            sun.iter().all(|value| (value - 1.0).abs() < 1e-5),
            "{sun:?}"
        );
        // A red star is red in both, and less saturated in the wider
        // space's numbers, whose red primary is deeper.
        let red_camera = camera.star_rgb(2.2, 0.82).unwrap();
        let red_wide = wide.star_rgb(2.2, 0.82).unwrap();
        for red in [red_camera, red_wide] {
            assert!(
                red[0] == 1.0 && red[0] > red[1] && red[1] > red[2],
                "{red:?}"
            );
        }
        assert!(red_wide[2] > red_camera[2], "{red_wide:?} {red_camera:?}");
        // Its light is the camera's through the matrix.
        let matrix = wide
            .camera_matrix(0.82)
            .unwrap()
            .to_space(WorkingSpace::Rec2020);
        let through = crate::space::apply(matrix, red_camera);
        let brightest = through.into_iter().fold(0.0_f32, f32::max);
        for (got, want) in red_wide.iter().zip(through.map(|value| value / brightest)) {
            assert!((got - want).abs() < 1e-5, "{red_wide:?} {through:?}");
        }
    }

    #[test]
    fn false_colour_has_no_space() {
        let band = |filter: &str, line_nm: f64| Passband {
            filter: Curve::named(filter).unwrap(),
            sensor: Curve::named("sony-imx571").unwrap(),
            line_nm: Some(line_nm),
        };
        let model = SpectralModel {
            passbands: [
                band("chroma-27009-sii-3nm", 671.6),
                band("chroma-27001-ha-3nm", 656.28),
                band("chroma-27006-oiii-3nm", 500.7),
            ],
            white: SpectralWhite::EqualLineFlux,
            stars: StarSpectra::GaiaBlackBody,
            space: Some(WorkingSpace::Rec2020),
        };
        assert!(model.validate().is_err());
        assert!(model.camera_matrix(0.82).is_err());
        assert!(
            SpectralModel::chroma_rgb_imx571()
                .camera_matrix(f64::NAN)
                .is_err()
        );
    }

    #[test]
    fn equal_line_fluxes_need_each_line_and_weigh_each_filter_at_it() {
        let mut model = SpectralModel {
            passbands: [
                band("chroma-27009-sii-3nm"),
                band("chroma-27001-ha-3nm"),
                band("chroma-27006-oiii-3nm"),
            ],
            white: SpectralWhite::EqualLineFlux,
            stars: StarSpectra::GaiaBlackBody,
            space: None,
        };
        assert!(model.validate().is_err());
        for (passband, line) in model.passbands.iter_mut().zip([671.6, 656.28, 500.7]) {
            passband.line_nm = Some(line);
        }
        model.validate().unwrap();
        let white = model.white_colors(0.823).unwrap();
        // The sensor is more efficient at OIII than at H-alpha, and a line
        // of equal energy has fewer photons at 500 nm: the two nearly
        // cancel, within a third of a magnitude.
        assert!(white[1].abs() < 0.35, "{white:?}");
        assert!(white[0].abs() < 0.35, "{white:?}");
    }
    #[test]
    fn the_gaia_black_body_has_the_colour_it_is_looked_up_by() {
        // A black body at the Sun's 5772 K is redder in BP − RP than the
        // Sun: the black body with the Sun's colour is hotter.
        let sun = gaia_black_body_temperature(0.82);
        assert!((5900.0..6100.0).contains(&sun), "{sun}");
        assert_eq!(gaia_black_body_temperature(-5.0), 25561.0);
        assert_eq!(gaia_black_body_temperature(9.0), 1982.0);
        assert!(
            data::GAIA_BLACK_BODY
                .windows(2)
                .all(|pair| pair[1].0 > pair[0].0 && pair[1].1 < pair[0].1)
        );
        let mut model = SpectralModel::chroma_rgb_imx571();
        let gaia = model.star_colors(0.82);
        model.stars = StarSpectra::DwarfSequence;
        let dwarf = model.star_colors(0.82);
        // The hotter Gaia black body is predicted bluer.
        assert!(
            gaia[0] > dwarf[0] && gaia[1] < dwarf[1],
            "{gaia:?} {dwarf:?}"
        );
    }

    #[test]
    fn a_black_body_sampled_as_a_spectrum_gives_the_black_bodys_colours() {
        let model = SpectralModel::chroma_rgb_imx571();
        let bp_rp = 1.1;
        let kelvin = model.temperature(bp_rp);
        // GAVO's grid: 400 to 800 nm every 10 nm; beyond it, the black body.
        let wavelengths = (0..41)
            .map(|index| 400.0 + 10.0 * index as f32)
            .collect::<Vec<_>>();
        let flux = wavelengths
            .iter()
            .map(|nm| {
                let nm = f64::from(*nm);
                // Energy flux: the photon density times h c / λ.
                (black_body_density(nm, kelvin) / nm * 1e3) as f32
            })
            .collect::<Vec<_>>();
        let spectrum = SampledSpectrum::new(&wavelengths, &flux).unwrap();
        let sampled = model.spectrum_colors(&spectrum, bp_rp);
        let body = model.star_colors(bp_rp);
        assert!(
            (sampled[0] - body[0]).abs() < 0.005 && (sampled[1] - body[1]).abs() < 0.005,
            "{sampled:?} {body:?}"
        );
        assert!(SampledSpectrum::new(&[500.0], &[1.0]).is_err());
        assert!(SampledSpectrum::new(&[500.0, 510.0], &[1.0]).is_err());
        assert!(SampledSpectrum::new(&[510.0, 500.0], &[1.0, 1.0]).is_err());
        assert!(SampledSpectrum::new(&[500.0, 510.0], &[0.0, -1.0]).is_err());
        assert!(SampledSpectrum::new(&[500.0, 510.0], &[f32::NAN, 1.0]).is_err());
    }

    #[test]
    fn a_one_shot_colour_camera_behind_a_uv_ir_cut_predicts_redder_stars_redder() {
        for sensor in ["imx571c", "imx455c", "imx585c", "imx533c", "imx294c"] {
            let band = |channel: &str| Passband {
                filter: Curve::named("uv-ir-cut").unwrap(),
                sensor: Curve::named(&format!("sony-{sensor}-{channel}")).unwrap(),
                line_nm: None,
            };
            let model = SpectralModel {
                passbands: [band("red"), band("green"), band("blue")],
                white: SpectralWhite::Star,
                stars: StarSpectra::GaiaBlackBody,
                space: None,
            };
            model.validate().unwrap();
            let (hot, cool) = (model.star_colors(0.2), model.star_colors(1.6));
            assert!(
                hot[0] > cool[0] && hot[1] < cool[1],
                "{sensor} {hot:?} {cool:?}"
            );
        }
    }
}
