//! Peer grading of calibration frames.
//!
//! Extracted from theatrus/psf-guard at 79f5e31d53b8371e8fcd0b22a9b69692412cd8b4.
//! Copyright the PSF Guard contributors; Apache-2.0.
use super::*;

struct Measured<'a> {
    frame: &'a CalibrationFrame,
    signature: Signature,
    measurement: &'a StoredMeasurement,
}

#[derive(PartialEq, Eq)]
struct FlatSessionKey {
    rig: String,
    night: String,
    filter: Option<String>,
    width: usize,
    height: usize,
}

/// Judge every measured raw frame against its peers, by its rig's limits.
///
/// Peers are the frames that should agree. A bias or dark is judged against
/// every frame that could stand in for it: same kind, rig and sensor
/// settings, matching exposure and temperature, from any night, so a morning
/// whose darks all caught light is still caught by a clean set from another
/// night. Flats are judged within their session: one night, rig, filter,
/// rotation and sensor mode. Give only current measurements; their order
/// does not matter. Masters and measurements of the wrong kind are skipped.
pub fn grade<'a>(
    measured: impl IntoIterator<Item = (&'a CalibrationFrame, &'a StoredMeasurement)>,
    rules: &RuleBook,
    nights: &dyn NightSplit,
) -> HashMap<String, Judged> {
    let mut measured: Vec<Measured> = measured
        .into_iter()
        .filter(|(frame, measurement)| {
            !frame.is_master
                && matches!(measurement, StoredMeasurement::Flat(_))
                    == (frame.kind == CalibrationKind::Flat)
        })
        .map(|(frame, measurement)| Measured {
            frame,
            signature: frame_signature(frame),
            measurement,
        })
        .collect();
    // Oldest first, the id breaking equal capture times: a session's first
    // flat anchors it.
    measured.sort_by(|a, b| {
        (a.frame.captured_at, a.frame.id, &a.frame.frame_uuid).cmp(&(
            b.frame.captured_at,
            b.frame.id,
            &b.frame.frame_uuid,
        ))
    });
    let mut judged = HashMap::new();
    judge_darks(&measured, &mut judged, rules);
    judge_flats(&measured, nights, &mut judged, rules);
    judged
}

/// What decides whether a frame stays out of masters and exports.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KeptOut<'a> {
    /// A person's choice for the frame, which comes first.
    pub choice: Option<QualityOverride>,
    /// Its grade: a poor one keeps it out.
    pub grade: Option<Grade>,
    /// Why it was graded as it was.
    pub grade_reason: Option<&'a str>,
    /// The stray-light mark an older build left on a frame not graded yet.
    pub stray_light: Option<&'a str>,
}
impl KeptOut<'_> {
    /// Why the frame stays out, or `None` when it serves: "by hand", the
    /// poor grade's reason, or for a frame not graded yet its stray-light
    /// mark.
    pub fn reason(&self) -> Option<String> {
        match self.choice {
            Some(QualityOverride::Use) => None,
            Some(QualityOverride::Exclude) => Some("by hand".into()),
            None => match self.grade {
                Some(Grade::Poor) => Some(
                    self.grade_reason
                        .map_or_else(|| "graded poor".into(), str::to_string),
                ),
                Some(_) => None,
                None => self.stray_light.map(str::to_string),
            },
        }
    }
}
fn judge_darks(
    measured: &[Measured],
    judged: &mut HashMap<String, Judged>,
    book: &rules::RuleBook,
) {
    let mut buckets: HashMap<(CalibrationKind, &str), Vec<(&Measured, &DarkMeasurement)>> =
        HashMap::new();
    for entry in measured {
        if let StoredMeasurement::Dark(dark) = entry.measurement
            && entry.frame.kind != CalibrationKind::Flat
        {
            buckets
                .entry((entry.frame.kind, entry.frame.rig_uuid.as_str()))
                .or_default()
                .push((entry, dark));
        }
    }
    for ((kind, rig), frames) in buckets {
        // Each rig's frames are graded by its own limits.
        let rules = book.for_rig(rig);
        let (dark_screening, bias_screening): (&DarkScreening, &BiasScreening) =
            (&rules.dark, &rules.bias);
        for (entry, _) in &frames {
            let peers: Vec<&(&Measured, &DarkMeasurement)> = frames
                .iter()
                .filter(|(other, _)| {
                    signature_sensor_matches(&entry.signature, &other.signature)
                        && exposure_matches(entry.frame.exposure_s, other.frame.exposure_s)
                        && temperature_matches(
                            entry.frame.camera_temp,
                            other.frame.camera_temp,
                            &rules,
                        )
                })
                .collect();
            let Some(index) = peers
                .iter()
                .position(|(other, _)| other.frame.frame_uuid == entry.frame.frame_uuid)
            else {
                continue;
            };
            let set: Vec<DarkMeasurement> = peers.iter().map(|(_, dark)| (*dark).clone()).collect();
            let verdicts = if kind == CalibrationKind::Bias {
                crate::screen_bias(&set, bias_screening)
            } else {
                crate::screen_darks(&set, dark_screening)
            };
            let Some(verdict) = verdicts.into_iter().nth(index) else {
                continue;
            };
            let stray_light = (kind != CalibrationKind::Bias)
                .then(|| stray_light_text(&verdict, &set, index, dark_screening))
                .flatten();
            judged.insert(
                entry.frame.frame_uuid.clone(),
                judge(verdict, stray_light, kind),
            );
        }
    }
}
fn stray_light_text(
    verdict: &FrameVerdict,
    set: &[DarkMeasurement],
    index: usize,
    screening: &DarkScreening,
) -> Option<String> {
    let finding = verdict
        .findings
        .iter()
        .find(|finding| finding.code == FindingCode::LevelExcess && finding.grade == Grade::Poor)?;
    // The rise was counted in the unit screening used: the quietest dark's
    // pixel spread, or the camera's sample step when that is larger.
    let reference = crate::quality::LevelReference::of(set, screening)?;
    let level = set.get(index)?.screened_level();
    Some(format!(
        "stray light: level {:.1} sits {:.1} above the quietest dark, {:.1} times its {} of {:.1}",
        level,
        level - reference.level,
        finding.value,
        if reference.scale_is_step {
            "sample step"
        } else {
            "pixel spread"
        },
        reference.scale
    ))
}
fn judge_flats(
    measured: &[Measured],
    nights: &dyn NightSplit,
    judged: &mut HashMap<String, Judged>,
    book: &rules::RuleBook,
) {
    for set in flat_sessions(measured, nights, book) {
        let measurements: Vec<FlatMeasurement> = set
            .iter()
            .filter_map(|entry| match entry.measurement {
                StoredMeasurement::Flat(flat) => Some(flat.measurement.clone()),
                StoredMeasurement::Dark(_) => None,
            })
            .collect();
        // A session is one rig's, so its flats are graded by that rig's limits.
        let Some(rig) = set.first().map(|entry| entry.frame.rig_uuid.as_str()) else {
            continue;
        };
        let rules = book.for_rig(rig);
        // A session the screen refuses (mismatched sizes) keeps its stored
        // grades.
        let Ok(report) = crate::screen_flats(&measurements, &rules.flat) else {
            continue;
        };
        for (entry, verdict) in set.iter().zip(report.frames) {
            judged.insert(
                entry.frame.frame_uuid.clone(),
                judge(verdict, None, CalibrationKind::Flat),
            );
        }
    }
}
fn flat_sessions<'a, 'b>(
    measured: &'b [Measured<'a>],
    nights: &dyn NightSplit,
    book: &rules::RuleBook,
) -> Vec<Vec<&'b Measured<'a>>> {
    let mut sessions: Vec<(FlatSessionKey, Vec<&Measured>)> = Vec::new();
    for entry in measured {
        let StoredMeasurement::Flat(flat) = entry.measurement else {
            continue;
        };
        if entry.frame.kind != CalibrationKind::Flat {
            continue;
        }
        let key = FlatSessionKey {
            rig: entry.frame.rig_uuid.clone(),
            night: entry
                .frame
                .captured_at
                .map(|at| nights.night_of_frame(&entry.frame.rig_uuid, &entry.frame.frame_uuid, at))
                .unwrap_or_else(|| "unknown".into()),
            filter: entry
                .frame
                .filter
                .as_deref()
                .map(|filter| filter.trim().to_ascii_lowercase()),
            width: flat.width,
            height: flat.height,
        };
        let tolerances = book.for_rig(&entry.frame.rig_uuid).tolerances();
        let joins = |(session_key, frames): &&mut (FlatSessionKey, Vec<&Measured>)| {
            *session_key == key
                && frames.first().is_some_and(|first| {
                    signature_sensor_consistent(&first.signature, &entry.signature)
                        && crate::optics_consistent(
                            &first.signature.seiza,
                            &entry.signature.seiza,
                            &tolerances,
                        )
                })
        };
        match sessions.iter_mut().find(|session| joins(session)) {
            Some((_, frames)) => frames.push(entry),
            None => sessions.push((key, vec![entry])),
        }
    }
    sessions.into_iter().map(|(_, frames)| frames).collect()
}
fn judge(verdict: FrameVerdict, stray_light: Option<String>, kind: CalibrationKind) -> Judged {
    // The worst finding speaks for the frame; the first of equal grade.
    let main = verdict
        .findings
        .iter()
        .find(|finding| finding.grade == verdict.grade)
        .filter(|_| verdict.grade != Grade::Ok);
    let reason = main.map(|finding| match (&stray_light, finding.code) {
        (Some(text), FindingCode::LevelExcess) if finding.grade == Grade::Poor => text.clone(),
        _ => describe_finding(finding, kind),
    });
    Judged {
        grade: verdict.grade,
        code: main.map(|finding| finding.code),
        reason,
        findings: verdict.findings,
        stray_light,
    }
}
pub fn describe_finding(finding: &Finding, kind: CalibrationKind) -> String {
    let value = finding.value;
    let peers = if kind == CalibrationKind::Flat {
        "its session"
    } else {
        "its peers"
    };
    match finding.code {
        FindingCode::Clipped => format!("{:.2}% of samples clipped", value * 100.0),
        FindingCode::Bright => format!("brightest channel at {:.0}% of full scale", value * 100.0),
        FindingCode::Dim => format!("dimmest channel at {:.1}% of full scale", value * 100.0),
        FindingCode::Illumination => {
            format!(
                "light falls {:.1}% off the pattern of {peers}",
                value * 100.0
            )
        }
        FindingCode::Features => format!("{value:.0} clear spots"),
        FindingCode::ChangingFeatures => format!("{value:.0} spots that change across {peers}"),
        FindingCode::CarriedFeatures => format!("{value:.0} changing spots in most frames"),
        FindingCode::Level => match finding.reference {
            Some(level) => {
                format!("level {value:.1} times the noise from its peers' median of {level:.1}")
            }
            None => format!("level {value:.1} times the noise from {peers}"),
        },
        FindingCode::LevelExcess => match finding.reference {
            Some(level) => {
                format!("level {value:.2} times its spread above the quietest dark's {level:.1}")
            }
            None => format!("level {value:.2} times its spread above the quietest dark"),
        },
        // A dark's noise and hot pixels are compared only with its peers
        // without stray light, which may be fewer than its session.
        FindingCode::Noise => match finding.reference {
            Some(noise) if kind == CalibrationKind::Bias => {
                format!("noise {value:.2} times its peers' median of {noise:.2}")
            }
            Some(noise) => format!(
                "noise {value:.2} times the median of {noise:.2} among its peers without stray \
                 light"
            ),
            None => format!("noise {value:.2} times that of {peers}"),
        },
        FindingCode::RowBanding => format!("row banding {value:.2} of the noise"),
        FindingCode::ColumnBanding => format!("column banding {value:.2} of the noise"),
        FindingCode::HotPixels => match finding.reference {
            Some(count) => format!(
                "{value:.1} times the median of {count:.0} hot pixels among its peers without \
                 stray light"
            ),
            None => format!("{value:.1} times the hot pixels of {peers}"),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dark(level: f32, sigma: f32, sample_step: Option<f32>) -> DarkMeasurement {
        serde_json::from_value(serde_json::json!({
            "algorithm_version": crate::FRAME_QUALITY_ALGORITHM_VERSION,
            "width": 300, "height": 200, "level": level, "mean_level": level,
            "sample_step": sample_step, "sigma": sigma, "noise": sigma,
            "row_banding": 0.1, "column_banding": 0.1, "hot_pixels": 0,
            "hot_threshold": level + 8.0 * sigma,
        }))
        .unwrap()
    }

    fn text(set: &[DarkMeasurement]) -> String {
        let screening = DarkScreening::default();
        let index = set.len() - 1;
        let verdict = crate::screen_darks(set, &screening).swap_remove(index);
        stray_light_text(&verdict, set, index, &screening).unwrap()
    }

    #[test]
    fn stray_light_text_gives_the_unit_the_rise_was_counted_in() {
        // A 16-bit camera: the rise counts in the quietest dark's spread.
        let mut set = vec![dark(500.0, 4.0, Some(1.0)); 4];
        set.push(dark(540.0, 4.0, Some(1.0)));
        assert_eq!(
            text(&set),
            "stray light: level 540.0 sits 40.0 above the quietest dark, 10.0 times its pixel \
             spread of 4.0"
        );
        // A 12-bit camera written as 16-bit, with a spread under its step of
        // 16: the rise counts in steps, and the text says so.
        let mut set = vec![dark(1600.0, 10.0, Some(16.0)); 8];
        set.push(dark(1712.0, 10.0, Some(16.0)));
        assert_eq!(
            text(&set),
            "stray light: level 1712.0 sits 112.0 above the quietest dark, 7.0 times its sample \
             step of 16.0"
        );
    }
}
