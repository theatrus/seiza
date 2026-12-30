//! Screening raw lights before a stack picks its reference.
//!
//! [`crate::quality`] judges a light's stars and its background on a coarse
//! grid. This looks for what passes in front of the sky while a run is under
//! way: branches, roofs and other foreground, cloud and bright streaks. It
//! follows shadows across a fine sky grid and compares each exposure with
//! those taken just before and after it, aligned by their stars.
//!
//! The limits were tuned on ZWO Seestar S30 and S50 lights of 10 to 30 s.
//! The grid scales with the sensor and the time limits with the exposure, so
//! that they carry over to other cameras. Results are advice: no file is
//! changed, and the host decides what to leave out.
mod registered;
mod shadows;
mod sky;
#[cfg(test)]
mod tests;
mod trails;

use crate::Error;
use crate::quality::LightFlag;
use chrono::NaiveDateTime;
use rayon::prelude::*;
use registered::RegisteredFrame;
use seiza_core::CancelSignal;
use seiza_fits::{HeaderValue, Pixels};
use serde::Serialize;
use shadows::ShadowMap;
use sky::{Field, MINIMUM_STARS, Star, Transform, find_drops};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The local fall in sky level, as a fraction, that makes a shadow.
const THRESHOLD: f64 = 0.04;
/// How many exposures on either side of one it is compared with.
const RADIUS: usize = 20;

/// What screening found in one light.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LightScreening {
    /// Why the light could not be measured. Nothing else is set then.
    pub problem: Option<String>,
    /// The strongest local fall in sky level, as a fraction of the sky
    /// around it. It says how dark a shadow is, not how much it covers.
    pub shadow_contrast: Option<f32>,
    /// The problem that makes the light worth leaving out, if any.
    pub finding: Option<LightFinding>,
    /// Why a shadow in this light does not count as an obstruction.
    pub cleared: Option<ClearedShadow>,
}

/// A reason to leave a light out. A light has at most one.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(tag = "flag", rename_all = "snake_case")]
pub enum LightFinding {
    /// Something in front of the sky. A dark nebula can look the same.
    Obstruction {
        /// The check that found it.
        shadow: ShadowKind,
    },
    /// A long, narrow bright streak.
    Streak,
    /// Most stars are gone, in this light and its neighbors, and the rest do
    /// not line up with the session's.
    Stars {
        /// Star candidates found, 80 at most.
        candidates: usize,
        /// The session's median, 80 at most.
        typical: usize,
    },
    /// Cloud or haze: the same stars are dimmer than in clear exposures,
    /// under a brighter sky.
    Haze {
        /// The share of starlight that is left.
        transmission: f32,
    },
}

impl LightFinding {
    /// The flag [`crate::quality`] would give the same problem, so a host
    /// can show both under one name.
    pub fn flag(&self) -> LightFlag {
        match self {
            Self::Obstruction { .. } => LightFlag::Obstruction,
            Self::Streak => LightFlag::Streak,
            Self::Stars { .. } => LightFlag::Stars,
            Self::Haze { .. } => LightFlag::Haze,
        }
    }
}

/// How a shadow shows itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ShadowKind {
    /// A patch clearly darker than the sky around it.
    DarkPatch,
    /// A faint, unbroken shadow across at least 16 tiles.
    Extended,
    /// Aligned dips that continue across small gaps.
    Branch,
    /// Faint dips that drift across three exposures, against the stars.
    Moving,
    /// A long, wide and shallow dip.
    Broad,
    /// A side of the frame darker than in nearby exposures.
    Edge,
    /// An interrupted curve that comes and goes between exposures.
    Curved,
    /// A shadow that shows once the shared sky is subtracted.
    Registered,
}

/// Why a shadow is not an obstruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ClearedShadow {
    /// It repeats at the same place on the sky, so it is part of the sky.
    RepeatedSky,
    /// The sky there is as bright as in at least five aligned exposures.
    MatchedBrightness,
    /// A small mark fixed to the edge of the sensor while the stars move.
    PersistentEdge,
    /// Exposures half an hour or more away show the same, so it is a dark
    /// nebula, vignetting or dust.
    LastingSky,
}

/// Spells a word enum as serde does, and reads it back.
macro_rules! words {
    ($type:ident, $what:literal, $($variant:ident => $word:literal),+ $(,)?) => {
        impl $type {
            /// Every value.
            pub const ALL: &[Self] = &[$(Self::$variant),+];
        }
        impl std::fmt::Display for $type {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(match self { $(Self::$variant => $word),+ })
            }
        }
        impl std::str::FromStr for $type {
            type Err = Error;
            fn from_str(text: &str) -> Result<Self, Error> {
                match text {
                    $($word => Ok(Self::$variant),)+
                    _ => Err(Error::Invalid(format!(concat!("unknown ", $what, " {:?}"), text))),
                }
            }
        }
    };
}
words!(ShadowKind, "shadow kind",
    DarkPatch => "dark_patch", Extended => "extended", Branch => "branch", Moving => "moving",
    Broad => "broad", Edge => "edge", Curved => "curved", Registered => "registered");
words!(ClearedShadow, "cleared shadow",
    RepeatedSky => "repeated_sky", MatchedBrightness => "matched_brightness",
    PersistentEdge => "persistent_edge", LastingSky => "lasting_sky");

/// Screen raw lights, returning one result per path in the given order.
///
/// Lights are compared within their folder and filter, in file name order.
/// The checks over time also need when each was taken: from a name such as
/// `Light_<target>_<exposure>_<filter>_<yyyyMMdd-HHmmss>`, or else from
/// `DATE-OBS`. A result depends on the other lights given with it: to add
/// lights to a folder, screen the whole folder again. A light that cannot be
/// measured says so in [`LightScreening::problem`] and stops nothing.
///
/// `progress` hears, on the calling thread, how many of `paths` are read.
/// The only error is [`Error::Cancelled`].
pub fn screen_lights<P: AsRef<Path>>(
    paths: &[P],
    cancel: &CancelSignal,
    progress: impl FnMut(usize, usize),
) -> Result<Vec<LightScreening>, Error> {
    screen_lights_with_groups(paths, None, cancel, progress)
}

/// Like [`screen_lights`], with optional case-sensitive group names in place
/// of parent folders. Each group is screened in file name order, breaking
/// ties by full path. Filter and time checks still apply. Results follow
/// input order, including repeated paths.
///
/// Returns [`Error::Invalid`] before reading if the number of names differs
/// from the number of paths or a repeated path has conflicting names.
pub fn screen_lights_with_groups<P: AsRef<Path>>(
    paths: &[P],
    groups: Option<&[String]>,
    cancel: &CancelSignal,
    mut progress: impl FnMut(usize, usize),
) -> Result<Vec<LightScreening>, Error> {
    if groups.is_some_and(|names| names.len() != paths.len()) {
        return Err(Error::Invalid("expected one group per path".into()));
    }

    #[derive(Hash, PartialEq, Eq)]
    enum Group<'a> {
        Folder(Option<PathBuf>),
        Named(&'a str),
    }

    // A path given twice must not vouch for itself.
    let mut firsts = HashMap::new();
    let mut partitions: HashMap<_, Vec<usize>> = HashMap::new();
    let mut originals = Vec::with_capacity(paths.len());
    for (index, path) in paths.iter().enumerate() {
        let path = path.as_ref();
        let first = *firsts.entry(file_key(path)).or_insert(index);
        if first == index {
            let group = match groups {
                Some(names) => Group::Named(&names[index]),
                None => Group::Folder(path.parent().map(file_key)),
            };
            partitions.entry(group).or_default().push(index);
        } else if let Some(names) = groups
            && names[first] != names[index]
        {
            return Err(Error::Invalid(
                "conflicting groups for the same path".into(),
            ));
        }
        originals.push(first);
    }

    let mut results = vec![None; paths.len()];
    let mut done = paths.len() - partitions.values().map(Vec::len).sum::<usize>();
    // Reading takes most of the time; judging must follow the file order.
    let batch = rayon::current_num_threads().clamp(1, 8);
    for mut indices in partitions.into_values() {
        indices.sort_by_cached_key(|&index| {
            let path = paths[index].as_ref();
            let name = if groups.is_some() {
                path.file_name().unwrap_or(path.as_os_str())
            } else {
                path.as_os_str()
            };
            (name.to_string_lossy().to_uppercase(), name, path)
        });
        let mut screener = Screener::default();
        for batch in indices.chunks(batch) {
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            let lights = batch
                .iter()
                .map(|&index| (index, paths[index].as_ref()))
                .collect::<Vec<_>>();
            let read = lights
                .into_par_iter()
                .map(|(index, path)| Exposure::read(index, path))
                .collect::<Vec<_>>();
            for light in read {
                screener.push(light, cancel)?;
                done += 1;
                progress(done, paths.len());
            }
        }
        for (index, result) in screener.finish(cancel)? {
            results[index] = Some(result);
        }
    }
    Ok(originals
        .into_iter()
        .map(|first| results[first].clone().expect("every light has a result"))
        .collect())
}

/// Windows takes two spellings of a path for one file.
fn file_key(path: &Path) -> PathBuf {
    if cfg!(windows) {
        path.to_string_lossy().to_uppercase().into()
    } else {
        path.to_owned()
    }
}

/// One light, as its neighbors need it.
#[derive(Clone, Debug)]
struct Exposure {
    /// Its place in the caller's list.
    index: usize,
    /// `None` when it cannot be measured.
    field: Option<Field>,
    problem: Option<String>,
    /// In capitals, so spellings compare.
    filter: Option<String>,
    session: Option<Session>,
}

impl Exposure {
    fn read(index: usize, path: &Path) -> Self {
        let (field, headers, problem) = match measure(path) {
            Ok((field, headers)) => (Some(field), headers, None),
            Err(error) => (None, Vec::new(), Some(error.to_string())),
        };
        let filter = text(&headers, "FILTER").map(str::to_uppercase);
        let session = field
            .as_ref()
            .and_then(|field| Session::of(path, &headers, filter.as_deref(), field));
        Self {
            index,
            field,
            problem,
            filter,
            session,
        }
    }

    fn stars(&self) -> &[Star] {
        self.field.as_ref().map_or(&[], |field| &field.stars)
    }

    fn shadows(&self) -> Option<&ShadowMap> {
        self.field.as_ref()?.shadows.as_ref()
    }
}

type Headers = Vec<(String, HeaderValue)>;

fn text<'a>(cards: &'a [(String, HeaderValue)], key: &str) -> Option<&'a str> {
    cards.iter().find_map(|(name, value)| match value {
        HeaderValue::String(text) | HeaderValue::Raw(text) if name.eq_ignore_ascii_case(key) => {
            Some(text.trim()).filter(|text| !text.is_empty())
        }
        _ => None,
    })
}

fn measure(path: &Path) -> Result<(Field, Headers), Error> {
    let mut image = seiza_image_io::read_astronomy(path)
        .map_err(|error| Error::Invalid(error.to_string()))?
        .image;
    let (width, height) = (image.width, image.height);
    let bitpix = image.header("BITPIX").and_then(HeaderValue::as_i64);
    if image.planes != 1 || !(matches!(image.pixels, Pixels::U16(_)) || bitpix == Some(16)) {
        return Err(Error::Invalid(
            "screening needs a 16-bit single-plane light".into(),
        ));
    }
    if width.min(height) < 480 {
        return Err(Error::Invalid(format!(
            "screening needs sides of at least 480 pixels, not {width}x{height}"
        )));
    }
    let headers = std::mem::take(&mut image.headers);
    let field = Field::measure(&image.into_physical_f32(), width, height);
    Ok((field, headers))
}

/// The run of exposures a light belongs to, and when it was taken.
#[derive(Clone, Debug)]
struct Session {
    key: SessionKey,
    /// Seconds, in the time zone of the file name or in UTC.
    time: i64,
    /// How many times longer than the 30 s the time limits were tuned for
    /// the exposure is, and at least 1.
    pace: f64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SessionKey {
    /// The name before the time, or the target, exposure and camera.
    prefix: String,
    filter: Option<String>,
    /// Days, from noon to noon so a run can cross midnight. `None` where the
    /// time is UTC, whose noon can fall in the night.
    night: Option<i64>,
    grid: (usize, usize, usize),
}

impl Session {
    fn of(
        path: &Path,
        headers: &[(String, HeaderValue)],
        filter: Option<&str>,
        field: &Field,
    ) -> Option<Self> {
        let exposure = ["EXPTIME", "EXPOSURE"].iter().find_map(|key| {
            let (_, value) = headers.iter().find(|(name, _)| name == key)?;
            value.as_f64().filter(|seconds| *seconds > 0.)
        });
        let (prefix, time, night) = match named_time(path) {
            Some((prefix, time)) => (prefix, time, Some((time - 43_200).div_euclid(86_400))),
            None => {
                let time = text(headers, "DATE-OBS")?.trim_end_matches('Z');
                let time = NaiveDateTime::parse_from_str(time, "%Y-%m-%dT%H:%M:%S%.f").ok()?;
                let of = |key| text(headers, key).unwrap_or_default();
                let prefix = format!("{}|{exposure:?}|{}", of("OBJECT"), of("INSTRUME"));
                (prefix.to_uppercase(), time.and_utc().timestamp(), None)
            }
        };
        Some(Self {
            key: SessionKey {
                prefix,
                filter: filter.map(str::to_owned),
                night,
                grid: (field.columns, field.rows, field.tile),
            },
            time,
            pace: exposure.map_or(1., |seconds| (seconds / 30.).max(1.)),
        })
    }

    /// A time limit tuned for exposures of 30 s, for this session's.
    fn limit(&self, seconds: u64) -> u64 {
        (seconds as f64 * self.pace) as u64
    }

    /// Seconds between this exposure and `other`, if of the same session.
    fn seconds_to(&self, other: &Exposure) -> Option<u64> {
        let other = other.session.as_ref()?;
        (other.key == self.key).then(|| self.time.abs_diff(other.time))
    }
}

/// Split `Light_<...>_<yyyyMMdd-HHmmss>` into what precedes the time, in
/// capitals, and the time in seconds.
fn named_time(path: &Path) -> Option<(String, i64)> {
    let split = |name: &str| {
        let (prefix, stamp) = name.split_at_checked(name.len().checked_sub(15)?)?;
        let start = prefix.get(..6)?;
        if !start.eq_ignore_ascii_case("light_") || prefix.len() < 8 || !prefix.ends_with('_') {
            return None;
        }
        let digits = |(i, b): (usize, u8)| {
            if i == 8 {
                b == b'-'
            } else {
                b.is_ascii_digit()
            }
        };
        if !stamp.bytes().enumerate().all(digits) {
            return None;
        }
        let time = NaiveDateTime::parse_from_str(stamp, "%Y%m%d-%H%M%S").ok()?;
        Some((prefix.to_uppercase(), time.and_utc().timestamp()))
    };
    let name = path.file_stem()?.to_str()?;
    split(name).or_else(|| {
        // A repeated name may carry a trailing count.
        let (name, count) = name.rsplit_once('_')?;
        let counted = !count.is_empty() && count.bytes().all(|b| b.is_ascii_digit());
        counted.then(|| split(name)).flatten()
    })
}

/// A side of the frame. The order pairs opposite sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Top,
    Bottom,
    Left,
    Right,
}

impl Side {
    const ALL: [Self; 4] = [Self::Top, Self::Bottom, Self::Left, Self::Right];

    fn opposite(self) -> Self {
        match self {
            Self::Top => Self::Bottom,
            Self::Bottom => Self::Top,
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }

    fn length(self, w: usize, h: usize) -> usize {
        match self {
            Self::Top | Self::Bottom => w,
            Self::Left | Self::Right => h,
        }
    }

    /// The tile `along` the side and `depth` in from it.
    fn tile(self, along: usize, depth: usize, w: usize, h: usize) -> usize {
        match self {
            Self::Top => depth * w + along,
            Self::Bottom => (h - 1 - depth) * w + along,
            Self::Left => along * w + depth,
            Self::Right => along * w + w - 1 - depth,
        }
    }
}

/// What is decided about one light so far.
#[derive(Clone, Debug)]
struct Decision {
    index: usize,
    result: LightScreening,
}

impl Decision {
    fn passes(&self) -> bool {
        self.result.finding.is_none()
    }

    fn obstructed_by(&mut self, shadow: ShadowKind) {
        self.result.finding = Some(LightFinding::Obstruction { shadow });
    }
}

/// What a session's checks need of a light after its grids are dropped.
struct Sample {
    /// Its place among the decisions.
    decision: usize,
    time: i64,
    /// The longest time to a light that supports a loss of stars.
    reach: u64,
    stars: Vec<Star>,
    background: f32,
}

/// Judges one folder's lights in file name order, holding the grids of only
/// the [`RADIUS`] on either side of the one it is judging.
#[derive(Default)]
struct Screener {
    window: Vec<Exposure>,
    /// The next light of the window to judge.
    next: usize,
    decisions: Vec<Decision>,
    sessions: HashMap<SessionKey, Vec<Sample>>,
    /// Lights compared with their own aligned sky, waiting for those around
    /// them to be compared with theirs.
    registered: Vec<RegisteredFrame>,
    pending: usize,
    /// Places among the decisions of the lights such a comparison convicts.
    confirmed: Vec<usize>,
}

impl Screener {
    fn push(&mut self, exposure: Exposure, cancel: &CancelSignal) -> Result<(), Error> {
        self.window.push(exposure);
        if self.window.len() <= self.next + RADIUS {
            return Ok(());
        }
        self.judge_next(cancel)?;
        if self.next > RADIUS {
            self.window.remove(0);
            self.next -= 1;
        }
        Ok(())
    }

    fn finish(
        mut self,
        cancel: &CancelSignal,
    ) -> Result<impl Iterator<Item = (usize, LightScreening)>, Error> {
        while self.next < self.window.len() {
            self.judge_next(cancel)?;
        }
        for (key, mut session) in std::mem::take(&mut self.sessions) {
            session.sort_by_key(|sample| sample.time);
            // UTC does not tell nights apart. A day's pause does.
            for night in session.chunk_by(|a, b| key.night.is_some() || b.time - a.time < 6 * 3600)
            {
                check_lost_stars(night, &mut self.decisions, cancel)?;
            }
        }
        while self.pending < self.registered.len() {
            self.confirm_next();
        }
        for at in self.confirmed {
            if self.decisions[at].passes() {
                self.decisions[at].obstructed_by(ShadowKind::Registered);
            }
        }
        Ok(self.decisions.into_iter().map(|d| (d.index, d.result)))
    }

    fn judge_next(&mut self, cancel: &CancelSignal) -> Result<(), Error> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let at = self.next;
        self.next += 1;
        let window = &self.window[..];
        let exposure = &window[at];
        let place = self.decisions.len();
        let mut decision = judge(window, at);
        if let Some((field, session)) = exposure.field.as_ref().zip(exposure.session.as_ref()) {
            self.sessions
                .entry(session.key.clone())
                .or_default()
                .push(Sample {
                    decision: place,
                    time: session.time,
                    reach: session.limit(300),
                    stars: field.stars.clone(),
                    background: field.background,
                });
            let candidate = decision.passes() && decision.result.cleared.is_none();
            let mut frame = RegisteredFrame::measure(window, at, candidate);
            if candidate && let Some(shadows) = &field.shadows {
                // A mosaic's edge must stay dark against the aligned sky.
                let remains = |side: &Side| {
                    frame
                        .as_ref()
                        .is_none_or(|f| !f.local || f.edge_remains(*side))
                };
                if shadows::transient_edges(window, at).iter().any(remains) {
                    decision.obstructed_by(ShadowKind::Edge);
                } else if shadows
                    .curve
                    .as_ref()
                    .is_some_and(|curve| curve.is_transient(window, at))
                {
                    decision.obstructed_by(ShadowKind::Curved);
                }
            }
            if let Some(frame) = &mut frame {
                frame.index = place;
            }
            self.registered.extend(frame);
        }
        self.decisions.push(decision);
        if self.registered.len() > self.pending + RADIUS {
            self.confirm_next();
        }
        Ok(())
    }

    fn confirm_next(&mut self) {
        let frame = &self.registered[self.pending];
        if frame.confirmed(&self.registered) {
            self.confirmed.push(frame.index);
        }
        self.pending += 1;
        if self.pending > RADIUS {
            self.registered.remove(0);
            self.pending -= 1;
        }
    }
}

/// Judge a light by its own shadows and streaks, and by whether its
/// neighbors explain them.
fn judge(window: &[Exposure], at: usize) -> Decision {
    let exposure = &window[at];
    let mut decision = Decision {
        index: exposure.index,
        result: LightScreening {
            problem: exposure.problem.clone(),
            shadow_contrast: None,
            finding: None,
            cleared: None,
        },
    };
    let Some(field) = &exposure.field else {
        return decision;
    };
    decision.result.shadow_contrast = Some(field.peak);
    if field.dark_patch() {
        let neighbors = window
            .iter()
            .enumerate()
            .filter(|(i, other)| *i != at && other.filter == exposure.filter)
            .filter_map(|(_, other)| other.field.as_ref())
            .collect::<Vec<_>>();
        let enough_stars = field.stars.len() >= 4 * MINIMUM_STARS;
        if matches_sky(field, &neighbors) {
            decision.result.cleared = Some(ClearedShadow::RepeatedSky);
        } else if enough_stars && trails::has_severe_trail(field) {
            decision.result.finding = Some(LightFinding::Streak);
        } else if enough_stars && matches_brightness(field, &neighbors) {
            decision.result.cleared = Some(ClearedShadow::MatchedBrightness);
        } else if enough_stars && is_persistent_edge(window, at) {
            decision.result.cleared = Some(ClearedShadow::PersistentEdge);
        } else {
            decision.obstructed_by(ShadowKind::DarkPatch);
        }
    } else if field.connected_shadow {
        decision.obstructed_by(ShadowKind::Extended);
    }
    // An actual dark obstruction takes priority over a bright line along its
    // edge. Thin streaks need no shadow to prompt them.
    if decision.passes() && field.thin_trail {
        decision.result.finding = Some(LightFinding::Streak);
    }
    if decision.passes()
        && !field.dark_patch()
        && let Some(shadows) = &field.shadows
    {
        if shadows.branch {
            decision.obstructed_by(ShadowKind::Branch);
        } else if shadows::has_moving_shadow(window, at) {
            decision.obstructed_by(ShadowKind::Moving);
        } else if shadows.broad {
            decision.obstructed_by(ShadowKind::Broad);
        }
    }
    let alone = !matches!(
        decision.result.finding,
        Some(LightFinding::Obstruction {
            shadow: ShadowKind::Moving
        })
    );
    let obstructed = matches!(
        decision.result.finding,
        Some(LightFinding::Obstruction { .. })
    );
    if obstructed && alone && is_lasting(window, at) {
        decision.result.finding = None;
        decision.result.cleared = Some(ClearedShadow::LastingSky);
    }
    decision
}

/// Whether nothing dark remains once a light is divided by the sky that
/// exposures at least half an hour away show. The sky turns 7.5 degrees in
/// that time, so foreground has left the stars it covered, while a dark
/// nebula, vignetting or dust is still there.
fn is_lasting(window: &[Exposure], at: usize) -> bool {
    const AWAY: u64 = 30 * 60;
    const REFERENCES: usize = 5;
    let exposure = &window[at];
    let Some((field, session)) = exposure.field.as_ref().zip(exposure.session.as_ref()) else {
        return false;
    };
    let Some(shadows) = &field.shadows else {
        return false;
    };
    let (w, h) = (shadows.width, shadows.height);
    let mut sky = field.sky.clone();
    let mut grid = shadows.grid.clone();
    if sky.len() != grid.len() {
        return false;
    }
    let references = window
        .iter()
        .filter(|other| session.seconds_to(other).is_some_and(|s| s >= AWAY))
        .filter_map(|other| {
            let shown = other.shadows().filter(|s| (s.width, s.height) == (w, h))?;
            let map = Transform::register_turned(&field.stars, other.stars())?;
            let mut aligned = vec![f32::NAN; grid.len()];
            for (p, value) in aligned.iter_mut().enumerate() {
                let u = map.apply(Star::at((p % w) as f32, (p / w) as f32));
                if u.x > -0.5 && u.y > -0.5 && u.x < w as f32 - 0.5 && u.y < h as f32 - 0.5 {
                    *value = interpolate(&shown.grid, w, h, u);
                }
            }
            fit_sky(&mut aligned, &grid).then_some(aligned)
        })
        .collect::<Vec<_>>();
    if references.len() < REFERENCES {
        return false;
    }
    let background = sky::median(&mut grid.clone());
    let mut values = Vec::with_capacity(references.len());
    let mut levels = (0..grid.len())
        .map(|p| {
            values.clear();
            values.extend(references.iter().map(|r| r[p]).filter(|v| v.is_finite()));
            // The clearer quarter, so that a roof the field sinks behind does
            // not vouch for itself.
            let clear = values.len() * 3 / 4;
            (values.len() >= REFERENCES)
                .then(|| sky::nth(&mut values, clear) / background)
                .filter(|level| *level > 0.)
        })
        .collect::<Vec<_>>();
    if levels.iter().all(Option::is_none) {
        return false;
    }
    // Carry the level on to tiles that too few exposures cover. A dip there
    // stays unexplained, and the border makes no dip of its own.
    while levels.iter().any(Option::is_none) {
        let known = levels.clone();
        for (p, level) in levels.iter_mut().enumerate().filter(|(_, l)| l.is_none()) {
            let (x, y) = (p % w, p / w);
            let around = [
                (x > 0).then(|| known[p - 1]),
                (x + 1 < w).then(|| known[p + 1]),
                (y > 0).then(|| known[p - w]),
                (y + 1 < h).then(|| known[p + w]),
            ];
            let around = around.into_iter().flatten().flatten().collect::<Vec<_>>();
            if !around.is_empty() {
                *level = Some(around.iter().sum::<f32>() / around.len() as f32);
            }
        }
    }
    for (p, level) in levels.into_iter().flatten().enumerate() {
        sky[p] /= level;
        grid[p] /= level;
    }
    // Only what the light itself shows counts. Dividing can darken tiles
    // where different exposures cover their neighbors.
    let (mut drops, ..) = find_drops(&sky, w, h);
    for (left, &shown) in drops.iter_mut().zip(&field.drops) {
        *left = left.min(shown);
    }
    dark_patches(&drops, w, h).next().is_none()
        && ShadowMap::follow(grid, w, h).is_some_and(|s| !s.connected && !s.branch && !s.broad)
}

/// The value of `grid` at `place`, or at the nearest place inside it.
fn interpolate(grid: &[f32], w: usize, h: usize, place: Star) -> f32 {
    let x = place.x.clamp(0., (w - 1) as f32);
    let y = place.y.clamp(0., (h - 1) as f32);
    let (i, j) = ((x as usize).min(w - 2), (y as usize).min(h - 2));
    let (fx, fy) = (x - i as f32, y - j as f32);
    let row = |p: usize| grid[p] * (1. - fx) + grid[p + 1] * fx;
    row(j * w + i) * (1. - fy) + row((j + 1) * w + i) * fy
}

/// Scale and shift `other` to the sky of `target`. Moonlight and haze change
/// how strongly a nebula stands out as well as how bright the sky is. Tiles
/// that disagree, such as those behind foreground, are left out of the fit.
fn fit_sky(other: &mut [f32], target: &[f32]) -> bool {
    let mut pairs = other
        .iter()
        .zip(target)
        .filter(|(a, _)| a.is_finite())
        .map(|(&a, &b)| (f64::from(a), f64::from(b)))
        .collect::<Vec<_>>();
    let (mut scale, mut shift) = (1., 0.);
    for _ in 0..4 {
        if pairs.len() < 128 {
            return false;
        }
        let n = pairs.len() as f64;
        let mx = pairs.iter().map(|p| p.0).sum::<f64>() / n;
        let my = pairs.iter().map(|p| p.1).sum::<f64>() / n;
        let xx = pairs.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
        let xy = pairs.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>();
        scale = if xx > 0. { (xy / xx).max(0.) } else { 0. };
        shift = my - scale * mx;
        let miss = |p: &(f64, f64)| (p.1 - scale * p.0 - shift).abs();
        let mut misses = pairs.iter().map(|p| miss(p) as f32).collect::<Vec<_>>();
        let typical = f64::from(sky::median(&mut misses));
        let limit = (4. * typical).max(0.01 * my);
        pairs.retain(|p| miss(p) <= limit);
    }
    for value in other {
        *value = (scale * f64::from(*value) + shift) as f32;
    }
    true
}

/// Find lights that lost most of their stars, against their session.
fn check_lost_stars(
    frames: &[Sample],
    decisions: &mut [Decision],
    cancel: &CancelSignal,
) -> Result<(), Error> {
    if frames.len() < 8 {
        return Ok(());
    }
    let mut counts = frames.iter().map(|f| f.stars.len()).collect::<Vec<_>>();
    counts.sort_unstable();
    let typical = counts[(counts.len() - 1) / 2];
    let mut skies = frames.iter().map(|f| f.background).collect::<Vec<_>>();
    let sky = sky::nth(&mut skies, frames.len() / 2);
    if typical < 4 * MINIMUM_STARS || sky <= 0. {
        return Ok(());
    }

    // Use a session baseline so a long stretch behind trees cannot become
    // its own reference. Require two nearby weak exposures too.
    let weak = |sample: &Sample| sample.stars.len() <= typical / 4;
    for (i, frame) in frames.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let result = &mut decisions[frame.decision].result;
        let explained = matches!(
            result.cleared,
            Some(ClearedShadow::RepeatedSky | ClearedShadow::MatchedBrightness)
        );
        if !weak(frame) || result.finding.is_some() || explained {
            continue;
        }
        let shifted = frame.background <= sky / 2. || frame.background >= sky * 2.;
        if !shifted && frame.stars.len() >= MINIMUM_STARS {
            continue;
        }
        let around = i.saturating_sub(2)..=(i + 2).min(frames.len() - 1);
        let support = around
            .filter(|&j| {
                j != i && weak(&frames[j]) && frames[j].time.abs_diff(frame.time) <= frame.reach
            })
            .count();
        if support < 2 {
            continue;
        }
        let mut aligned = false;
        let mut transmission = Vec::new();
        if frame.stars.len() >= MINIMUM_STARS {
            // A few bright stars can still register through heavy haze.
            // Compare those same stars with well-populated exposures.
            let mut controls = frames
                .iter()
                .filter(|f| f.stars.len() >= typical)
                .collect::<Vec<_>>();
            controls.sort_by_key(|f| f.time.abs_diff(frame.time));
            let bright = frame.background >= 2. * sky;
            for (attempt, control) in controls.into_iter().take(10).enumerate() {
                // Three exposures decide whether the stars line up. Once they
                // do, look farther for three usable flux comparisons.
                if attempt >= 3 && !(aligned && bright) {
                    break;
                }
                let Some(map) = Transform::register(&frame.stars, &control.stars) else {
                    continue;
                };
                aligned = true;
                if bright && control.background < 1.5 * sky {
                    transmission.extend(map.relative_signal(&frame.stars, &control.stars));
                }
                if transmission.len() == 3 {
                    break;
                }
            }
        }
        if !aligned {
            result.finding = Some(LightFinding::Stars {
                candidates: frame.stars.len(),
                typical,
            });
        } else if transmission.len() >= 2 {
            let middle = transmission.len() / 2;
            let transmission = sky::nth(&mut transmission, middle);
            if transmission <= 0.6 {
                result.finding = Some(LightFinding::Haze { transmission });
            }
        }
    }
    Ok(())
}

/// The centers of the 3x3 patches with at least three dark tiles.
fn dark_patches(
    drops: &[f32],
    w: usize,
    h: usize,
) -> impl Iterator<Item = (usize, usize, Vec<usize>)> + '_ {
    (1..h - 1).flat_map(move |y| {
        (1..w - 1).filter_map(move |x| {
            let dark = (y - 1..=y + 1)
                .flat_map(|j| (x - 1..=x + 1).map(move |i| j * w + i))
                .filter(|&p| f64::from(drops[p]) >= THRESHOLD)
                .collect::<Vec<_>>();
            (dark.len() >= 3).then_some((x, y, dark))
        })
    })
}

/// A bright nebula can raise the comparison ring around ordinary sky. Only
/// clear that warning when the surrounding structure follows the stars in
/// two independent exposures. A real deficit below the frame's background,
/// or any unexplained patch, keeps the original warning.
fn matches_sky(field: &Field, neighbors: &[&Field]) -> bool {
    if field.stars.len() < MINIMUM_STARS {
        return false;
    }
    let background = f64::from(field.background);
    let mut patches = Vec::new();
    for (x, y, _) in dark_patches(&field.drops, field.columns, field.rows) {
        if f64::from(field.sky[y * field.columns + x]) < background * (1. - THRESHOLD)
            || !has_bright_surround(field, x, y)
        {
            return false;
        }
        patches.push((Star::at(x as f32, y as f32), 0, false));
    }
    let mut remaining = patches.len();
    if remaining == 0 {
        return false;
    }
    for other in neighbors {
        if (other.columns, other.rows, other.tile) != (field.columns, field.rows, field.tile)
            || other.stars.len() < MINIMUM_STARS
        {
            continue;
        }
        let Some(map) = Transform::register(&field.stars, &other.stars) else {
            continue;
        };
        for (center, votes, moved) in &mut patches {
            if (*votes >= 2 && *moved) || !same_patch(field, other, *center, map) {
                continue;
            }
            // Identical pointings cannot distinguish a stationary foreground
            // from a sky feature. Require a displacement beyond the center
            // tile and its immediate neighbors.
            *moved |= distance_squared(map.apply(*center), *center) >= 4.;
            *votes += 1;
            if *votes >= 2 && *moved {
                remaining -= 1;
                if remaining == 0 {
                    return true;
                }
            }
        }
    }
    false
}

fn distance_squared(a: Star, b: Star) -> f32 {
    let (dx, dy) = (a.x - b.x, a.y - b.y);
    dx * dx + dy * dy
}

/// Slow-moving branches can correlate between neighboring exposures. Only
/// consider a sky match when multiple tiles within two ring radii rise above
/// the background by twice the warning contrast.
fn has_bright_surround(field: &Field, x: usize, y: usize) -> bool {
    let level = f64::from(field.background) * (1. + 2. * THRESHOLD);
    (y.saturating_sub(10)..=(y + 10).min(field.rows - 1))
        .flat_map(|j| {
            (x.saturating_sub(10)..=(x + 10).min(field.columns - 1))
                .map(move |i| j * field.columns + i)
        })
        .filter(|&p| f64::from(field.sky[p]) >= level)
        .nth(1)
        .is_some()
}

/// Pearson correlation after resampling the neighboring sky grid. Offset and
/// throughput differences should not change the verdict.
fn same_patch(source: &Field, target: &Field, center: Star, map: Transform) -> bool {
    let (w, h) = (source.columns, source.rows);
    let mapped = map.apply(center);
    if !(mapped.x >= -0.5
        && mapped.x < w as f32 - 0.5
        && mapped.y >= -0.5
        && mapped.y < h as f32 - 0.5)
    {
        return false;
    }
    let (cx, cy) = (center.x as usize, center.y as usize);
    let (mut sx, mut sy, mut xx, mut yy, mut xy, mut n) = (0., 0., 0., 0., 0., 0);
    for y in cy.saturating_sub(6)..=(cy + 6).min(h - 1) {
        for x in cx.saturating_sub(6)..=(cx + 6).min(w - 1) {
            let p = map.apply(Star::at(x as f32, y as f32));
            if !(p.x >= 0. && p.y >= 0. && p.x < (w - 1) as f32 && p.y < (h - 1) as f32) {
                continue;
            }
            let i = p.y as usize * w + p.x as usize;
            let mix = |a: f32, b: f32, t: f32| a * (1. - t) + b * t;
            let (fx, fy) = (p.x.fract(), p.y.fract());
            let s = &target.sky;
            let a = f64::from(source.sky[y * w + x]);
            let b = f64::from(mix(
                mix(s[i], s[i + 1], fx),
                mix(s[i + w], s[i + w + 1], fx),
                fy,
            ));
            sx += a;
            sy += b;
            xx += a * a;
            yy += b * b;
            xy += a * b;
            n += 1;
        }
    }
    if n < 36 {
        return false;
    }
    let n = f64::from(n);
    let (vx, vy) = (xx - sx * sx / n, yy - sy * sy / n);
    vx > 0. && vy > 0. && xy - sx * sy / n >= 0.8 * (vx * vy).sqrt()
}

/// At a mosaic edge a whole correlation patch may not overlap. Check each
/// contributing tile instead, normalized for changes in sky level.
fn matches_brightness(field: &Field, neighbors: &[&Field]) -> bool {
    if field.background <= 0. || f64::from(field.peak) >= 0.10 {
        return false;
    }
    let (w, h) = (field.columns, field.rows);
    let mut tiles = dark_patches(&field.drops, w, h)
        .flat_map(|(_, _, dark)| dark)
        .collect::<Vec<_>>();
    tiles.sort_unstable();
    tiles.dedup();
    let dim = |&p: &usize| f64::from(field.sky[p]) < 0.98 * f64::from(field.background);
    if tiles.is_empty() || tiles.iter().any(dim) {
        return false;
    }
    let references = neighbors
        .iter()
        .filter(|other| {
            (other.columns, other.rows, other.tile) == (w, h, field.tile)
                && other.stars.len() >= MINIMUM_STARS
                && other.background > 0.
        })
        .filter_map(|other| Some((other, Transform::register(&field.stars, &other.stars)?)))
        .collect::<Vec<_>>();
    references.len() >= 5
        && tiles.into_iter().all(|tile| {
            let center = Star::at((tile % w) as f32, (tile / w) as f32);
            let mut values = references
                .iter()
                .filter_map(|(other, map)| {
                    let p = map.apply(center);
                    let (x, y) = (p.x.round_ties_even(), p.y.round_ties_even());
                    (x >= 0. && x < w as f32 && y >= 0. && y < h as f32)
                        .then(|| other.sky[y as usize * w + x as usize] / other.background)
                })
                .collect::<Vec<_>>();
            if values.len() < 5 {
                return false;
            }
            let middle = values.len() / 2;
            f64::from(field.sky[tile] / field.background)
                >= (1. - THRESHOLD) * f64::from(sky::nth(&mut values, middle))
        })
}

/// Only excuse a single marginal three-tile notch on the outermost row or
/// column. A second suspect area, corner or wider shadow vetoes it.
fn is_persistent_edge(window: &[Exposure], at: usize) -> bool {
    let exposure = &window[at];
    let Some((field, session)) = exposure.field.as_ref().zip(exposure.session.as_ref()) else {
        return false;
    };
    let (w, h) = (field.columns, field.rows);
    let mut suspect = Vec::new();
    for (p, &drop) in field.drops.iter().enumerate() {
        if f64::from(drop) < THRESHOLD {
            continue;
        }
        if suspect.len() == 3 || drop > 0.06 {
            return false;
        }
        suspect.push(p);
    }
    let &[before, center, after] = &suspect[..] else {
        return false;
    };
    let (x, y) = (center % w, center / w);
    let (side, along, step) = match (x, y) {
        (0, _) => (Side::Left, y, w),
        (x, _) if x == w - 1 => (Side::Right, y, w),
        (_, 0) => (Side::Top, x, 1),
        (_, y) if y == h - 1 => (Side::Bottom, x, 1),
        _ => return false,
    };
    let depth = if step == 1 { h } else { w };
    if before + step != center
        || center + step != after
        || along < 2
        || along + 2 >= side.length(w, h)
        || depth < 5
    {
        return false;
    }

    // Compare with the adjacent strip, even when noise pushes a neighboring
    // exposure below the original detection threshold.
    let same_notch = |other: &Field| {
        let mut strip = (along - 2..=along + 2)
            .flat_map(|i| (1..=4).map(move |j| side.tile(i, j, w, h)))
            .map(|p| other.sky[p])
            .collect::<Vec<_>>();
        strip.sort_unstable_by(f32::total_cmp);
        let level = strip[10];
        level > 0.
            && strip[0] >= 0.96 * level
            && (along - 2..=along + 2).all(|i| {
                let deficit = 1. - other.sky[side.tile(i, 0, w, h)] / level;
                deficit <= 0.08
                    && match i.abs_diff(along) {
                        2 => deficit <= 0.02,
                        1 => deficit >= 0.01,
                        _ => deficit >= 0.03,
                    }
            })
    };
    if !same_notch(field) {
        return false;
    }
    let mark = Star::at(x as f32, y as f32);
    let (mut earlier, mut later, mut moved) = (0, 0, false);
    let mut times = Vec::new();
    let mut positions = vec![mark];
    for (i, neighbor) in window.iter().enumerate() {
        let Some(((other, sample), delay)) = neighbor
            .field
            .as_ref()
            .zip(neighbor.session.as_ref())
            .zip(session.seconds_to(neighbor))
        else {
            continue;
        };
        if i == at || !(1..=session.limit(300)).contains(&delay) || times.contains(&sample.time) {
            continue;
        }
        times.push(sample.time);
        if !same_notch(other) || other.stars.len() < MINIMUM_STARS {
            continue;
        }
        let Some(map) = Transform::register(&field.stars, &other.stars) else {
            continue;
        };
        if sample.time < session.time {
            earlier += 1;
        } else {
            later += 1;
        }
        let point = map.apply(mark);
        moved |= positions
            .iter()
            .any(|&prior| distance_squared(point, prior) >= 4.);
        positions.push(point);
    }
    let matches = earlier + later;
    moved && earlier >= 2 && later >= 2 && matches >= 6 && matches * 4 >= times.len() * 3
}
