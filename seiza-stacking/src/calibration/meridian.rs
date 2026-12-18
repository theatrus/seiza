//! A mount flip turns the sky and leaves the flat in detector coordinates.
//! A mechanical rotator can also turn by 180 degrees. Never fold all angles
//! modulo 180 or rotate any master pixels.
use super::{CalibrationMasters, FitsFrame, FrameSignature, LightRotation, MatchTolerances};
use seiza_calibration::rotation_matches;
use seiza_fits::HeaderValue;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum PierSide {
    East,
    West,
    // An explicit mechanical angle or ambiguous pier information must not
    // be treated like an absent card, including after a context is restored.
    Blocked,
}

fn card<'a>(frame: &'a FitsFrame, name: &str) -> Option<&'a HeaderValue> {
    frame
        .headers
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, v)| v)
}

pub(crate) fn pier_side(frame: &FitsFrame) -> Option<PierSide> {
    if mechanical_angle(&frame.headers) {
        return Some(PierSide::Blocked);
    }
    recorded_side(&frame.headers)
}

// The master writer canonicalizes ROTPOS as ROTATANG. Retain its origin
// so that reloading a master cannot turn a mechanical angle into a sky angle.
pub(crate) fn mechanical_angle(headers: &[(String, HeaderValue)]) -> bool {
    headers.iter().any(|(k, value)| {
        k.eq_ignore_ascii_case("ROTPOS")
            || (k.eq_ignore_ascii_case("SEIZAMEC") && value.as_bool() != Some(false))
    })
}

pub(crate) fn recorded_side(headers: &[(String, HeaderValue)]) -> Option<PierSide> {
    let (_, value) = headers
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case("PIERSIDE"))?;
    let side = value.as_str().unwrap_or("").trim();
    Some(
        if side.eq_ignore_ascii_case("east") || side.eq_ignore_ascii_case("e") {
            PierSide::East
        } else if side.eq_ignore_ascii_case("west") || side.eq_ignore_ascii_case("w") {
            PierSide::West
        } else {
            PierSide::Blocked
        },
    )
}

pub(super) fn matches(
    masters: &CalibrationMasters,
    frame: &FitsFrame,
    light: &FrameSignature,
    tolerances: &MatchTolerances,
) -> bool {
    let Some(flat) = &masters.flat_signature else {
        return false;
    };
    let (Some(angle), Some(reference)) = (light.rotation_deg, flat.rotation_deg) else {
        return false;
    };
    let limit = tolerances
        .rotation_deg
        .min(MatchTolerances::default().rotation_deg);
    if !tolerances.light_rotation.is_recorded()
        || masters.sky_flat_pedestal_adu.is_some()
        || !angle.is_finite()
        || !reference.is_finite()
        || !rotation_matches(Some(angle), Some(reference + 180.0), limit)
        || !same_name(&light.camera, &flat.camera)
        || !same_name(&light.telescope, &flat.telescope)
    {
        return false;
    }

    // Re-run every ordinary check, changing only this light's angle.
    let flipped = MatchTolerances {
        light_rotation: LightRotation::Measured {
            degrees: (angle + 180.0).rem_euclid(360.0),
        },
        ..*tolerances
    };
    if masters
        .validate_light_signature_with(light, &flipped)
        .is_err()
    {
        return false;
    }

    if !consistent_sky_angle(frame, angle) {
        return false;
    }
    use PierSide::{Blocked, East, West};
    match (masters.flat_pier_side, pier_side(frame)) {
        (Some(Blocked), _) | (_, Some(Blocked)) => false,
        (Some(a), Some(b)) => matches!((a, b), (East, West) | (West, East)),
        _ => air_sky_angle(frame, angle) && detector_agrees(masters, frame),
    }
}

fn same_name(a: &Option<String>, b: &Option<String>) -> bool {
    matches!((a, b), (Some(a), Some(b)) if !a.trim().is_empty() && a.trim().eq_ignore_ascii_case(b.trim()))
}

// ASIAIR can write the sky position angle as ROTATOR without PIERSIDE.
// Do not reinterpret mechanical angles from arbitrary capture programs.
// Some exposures have no plate solution. A present but inconsistent or
// incomplete one vetoes the inference.
fn air_sky_angle(frame: &FitsFrame, angle: f64) -> bool {
    let Some(creator) = card(frame, "CREATOR").and_then(HeaderValue::as_str) else {
        return false;
    };
    let creator = creator.trim().to_ascii_uppercase();
    (creator.starts_with("ASIAIR") || (creator.starts_with("ZWO ") && creator.ends_with("AIR")))
        && card(frame, "ROTATANG").is_none()
        && card(frame, "ROTATOR").and_then(HeaderValue::as_f64) == Some(angle)
}

fn consistent_sky_angle(frame: &FitsFrame, angle: f64) -> bool {
    let wcs = seiza::Wcs::from_fits_values(
        |key| card(frame, key).and_then(HeaderValue::as_f64),
        |key| {
            card(frame, key)
                .and_then(HeaderValue::as_str)
                .map(str::to_owned)
        },
    );
    match wcs {
        Some(wcs) => {
            let sky = wcs.rotation_degrees();
            sky.is_finite()
                && rotation_matches(
                    Some(angle),
                    Some(sky),
                    MatchTolerances::default().rotation_deg,
                )
        }
        None => ![
            "CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1",
            "CD2_2", "PC1_1", "PC1_2", "PC2_1", "PC2_2", "CDELT1", "CDELT2", "CROTA2",
        ]
        .iter()
        .any(|key| card(frame, key).is_some()),
    }
}

// Compare the small-scale detector response in a mono light and its flat.
// A 2x2 diagonal difference removes the local sky level and linear slope.
// Subtract the diametrically opposite block's difference so a symmetric
// response casts no vote, and a reversed response reverses the vote.
// Count each pair once. Signs bound the influence of stars and hot pixels.
fn detector_agrees(masters: &CalibrationMasters, frame: &FitsFrame) -> bool {
    let (Some(flat), Some(bias)) = (&masters.flat_response, &masters.bias) else {
        return false;
    };
    let light = &frame.image;
    let (w, h) = (light.width, light.height);
    if frame.bayer.is_some()
        || masters.flat_bayer.is_some()
        || [light, flat, bias].iter().any(|a| {
            (a.width, a.height, a.channels) != (w, h, 1) || w.checked_mul(h) != Some(a.data.len())
        })
    {
        return false;
    }
    let mut votes = 0_i64;
    let mut count = 0_u64;
    let contrast =
        |data: &[f32], i: usize| (data[i] - data[i + 1]) - (data[i + w] - data[i + w + 1]);
    for row in 0..h / 4 {
        let y = 2 * row;
        for column in 0..w / 2 {
            let x = 2 * column;
            let i = y * w + x;
            let j = (h - 2 - y) * w + w - 2 - x;
            let odd = |data: &[f32]| contrast(data, i) - contrast(data, j);
            let response = odd(&flat.data);
            let signal = odd(&light.data) - odd(&bias.data);
            if response.is_finite() && signal.is_finite() && response != 0.0 && signal != 0.0 {
                count += 1;
                votes += if response.is_sign_positive() == signal.is_sign_positive() {
                    1
                } else {
                    -1
                };
            }
        }
    }
    // Require substantial support and a margin well above the sqrt(N)
    // scatter of independent random signs. This is an evidence gate, not
    // a confidence interval for a spatially correlated sky.
    count >= 4096 && votes as f64 > 8.0 * (count as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Error, LinearImage};

    fn frame(kind: &str, angle: f64, side: Option<&str>) -> FitsFrame {
        let mut headers = vec![
            ("IMAGETYP".into(), HeaderValue::String(kind.into())),
            ("INSTRUME".into(), HeaderValue::String("camera".into())),
            ("TELESCOP".into(), HeaderValue::String("scope".into())),
            ("FILTER".into(), HeaderValue::String("Ha".into())),
            ("ROTATOR".into(), HeaderValue::Float(angle)),
        ];
        if let Some(side) = side {
            headers.push(("PIERSIDE".into(), HeaderValue::String(side.into())));
        }
        if kind == "FLAT" {
            headers.push(("FLATNORM".into(), HeaderValue::Logical(true)));
        }
        let data = (0..256 * 256)
            .map(|i| {
                let response = if i % 7 == 0 { 0.9 } else { 1.0 };
                match kind {
                    "FLAT" => response,
                    "BIAS" => 10.0,
                    _ => 10.0 + 100.0 * response,
                }
            })
            .collect();
        FitsFrame {
            image: LinearImage::new(256, 256, 1, data).unwrap(),
            headers,
            exposure_seconds: None,
            bayer: None,
            source: None,
            bounds: None,
        }
    }

    fn masters(side: Option<&str>) -> CalibrationMasters {
        CalibrationMasters::from_fits_frames(
            Some(frame("BIAS", 0.0, None)),
            None,
            Some(frame("FLAT", 359.5, side)),
            None,
        )
        .unwrap()
    }

    #[test]
    fn opposite_pier_sides_change_only_this_lights_angle() {
        let masters = masters(Some("East"));
        let mut light = frame("LIGHT", 180.0, Some("W"));
        assert!(matches!(
            masters.validate_light_signature(&light.metadata().signature),
            Err(Error::FlatRotation(_))
        ));
        masters.validate_light_frame(&light).unwrap();
        masters.apply(&mut light.image, None, None).unwrap();
        assert!(light.image.data.iter().all(|&v| (v - 100.).abs() < 0.001));
        for (angle, side) in [
            (180., Some("EAST")),
            (180., None),
            (180., Some("?")),
            (90., Some("W")),
            (182., Some("WEST")),
        ] {
            assert!(matches!(
                masters.validate_light_frame(&frame("LIGHT", angle, side)),
                Err(Error::FlatRotation(_))
            ));
        }
        for gate in [
            MatchTolerances {
                rotation_deg: 0.1,
                ..Default::default()
            },
            MatchTolerances {
                light_rotation: LightRotation::Measured { degrees: 180.0 },
                ..Default::default()
            },
        ] {
            assert!(matches!(
                masters.validate_light_frame_with(&light, &gate),
                Err(Error::FlatRotation(_))
            ));
        }
        let mut wrong = frame("LIGHT", 180., Some("West"));
        wrong
            .headers
            .iter_mut()
            .find(|v| v.0 == "FILTER")
            .unwrap()
            .1 = HeaderValue::String("OIII".into());
        assert!(matches!(
            masters.validate_light_frame(&wrong),
            Err(Error::Calibration(_))
        ));
        masters
            .validate_light_frame(&frame("LIGHT", 0., None))
            .unwrap();
    }

    #[test]
    fn air_requires_detector_evidence_and_no_conflicting_cards() {
        let masters = masters(None);
        let mut light = frame("LIGHT", 180., None);
        assert!(matches!(
            masters.validate_light_frame(&light),
            Err(Error::FlatRotation(_))
        ));
        light
            .headers
            .push(("CREATOR".into(), HeaderValue::String("ZWO 2600AIR".into())));
        masters.validate_light_frame(&light).unwrap();
        for key in ["ROTPOS", "ROTATANG", "CTYPE1", "CD2_2", "CRPIX2"] {
            let mut bad = light.clone();
            bad.headers.push((key.into(), HeaderValue::Float(180.)));
            assert!(matches!(
                masters.validate_light_frame(&bad),
                Err(Error::FlatRotation(_))
            ));
        }
        let mut bad = light.clone();
        bad.image.data.reverse();
        assert!(matches!(
            masters.validate_light_frame(&bad),
            Err(Error::FlatRotation(_))
        ));
        bad.image.data.fill(100.);
        assert!(matches!(
            masters.validate_light_frame(&bad),
            Err(Error::FlatRotation(_))
        ));
        for (key, value) in [("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN")] {
            light
                .headers
                .push((key.into(), HeaderValue::String(value.into())));
        }
        for (key, value) in [
            ("CRVAL1", 80.),
            ("CRVAL2", 30.),
            ("CRPIX1", 128.),
            ("CRPIX2", 128.),
            ("CDELT1", -0.001),
            ("CDELT2", 0.001),
        ] {
            light.headers.push((key.into(), HeaderValue::Float(value)));
        }
        masters.validate_light_frame(&light).unwrap();
        light
            .headers
            .push(("CROTA2".into(), HeaderValue::Float(180.)));
        assert!(matches!(
            masters.validate_light_frame(&light),
            Err(Error::FlatRotation(_))
        ));
    }
}
