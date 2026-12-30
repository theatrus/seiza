//! Find compact moving sources and new stationary sources in a single field.
//! Link detections independently of any ephemeris. Catalogs annotate the result.

use seiza::{
    Wcs,
    detect::{DetectConfig, detect_stars_luma_f32},
    minor_bodies::{MinorBodyCatalog, MinorBodyKind},
};
use serde::{Deserialize, Serialize};

/// Exposure midpoint (Julian date TT) and measured J2000 (RA, Dec) pairs in degrees.
/// Keep the original source order to map flags back to a host's detections.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    /// Mid-exposure Julian date TT.
    pub jd: f64,
    /// Sky positions, in degrees.
    pub sources: Vec<(f64, f64)>,
}

/// Detection tolerances for one field. All angular distances are in arcseconds.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    /// Maximum distance from the fitted position at each epoch.
    #[serde(alias = "radiusArcsec")]
    pub radius_arcsec: f64,
    /// Minimum independent exposures per candidate, at least three.
    #[serde(alias = "minFrames")]
    pub min_frames: usize,
    /// Upper search speed, in arcseconds per hour.
    #[serde(alias = "maxSpeed")]
    pub max_speed: f64,
    /// Maximum separation from a minor body's prediction at every epoch.
    #[serde(alias = "catalogRadiusArcsec")]
    pub catalog_radius_arcsec: f64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            radius_arcsec: 1.5,
            min_frames: 4,
            max_speed: 600.,
            catalog_radius_arcsec: 10.,
        }
    }
}

/// Why a candidate was flagged.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// The source moves by at least five search radii.
    Moving,
    /// Repeated stationary detection absent from the host's reference.
    Stationary,
}

/// A possible association, not an identification.
#[derive(Debug, Clone, Serialize)]
pub struct Association {
    /// Minor body designation.
    pub name: String,
    /// True for a comet, false for an asteroid.
    pub comet: bool,
    /// Largest angular residual against the ephemeris, in arcseconds.
    pub separation: f64,
}

/// Flag for review. Motion is tangent to the sky at the fitted midpoint.
#[derive(Debug, Clone, Serialize)]
pub struct Candidate {
    /// Trigger for review.
    pub kind: Kind,
    /// Midpoint of the first and last associated measurements, JD TT.
    pub jd: f64,
    /// J2000 right ascension in degrees.
    pub ra: f64,
    /// J2000 declination in degrees.
    pub dec: f64,
    /// Eastward speed (RA rate times cosine of declination), arcseconds per hour.
    pub east: f64,
    /// Northward speed, arcseconds per hour.
    pub north: f64,
    /// Angular speed in arcseconds per hour.
    pub speed: f64,
    /// Position angle in degrees east of north, absent for stationary sources.
    pub pa: Option<f64>,
    /// Root mean squared radial residual in arcseconds.
    pub rms: f64,
    /// Chronological (input frame index, source index) pairs, zero based.
    pub hits: Vec<(usize, usize)>,
    /// None when no catalog was supplied. An empty list means no match.
    pub matches: Option<Vec<Association>>,
}

/// Input errors. A valid night with no candidates succeeds with an empty list.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The image or threshold is invalid.
    #[error("expected nonempty mono pixels, finite positive sigma and a valid exposure midpoint")]
    Image,
    /// Detection settings cannot describe a track.
    #[error(
        "need at least three epochs, positive finite radii and a positive finite maximum speed"
    )]
    Options,
    /// Time ordering is needed to count independent observations.
    #[error("invalid or non-increasing exposure midpoint at frame {0}")]
    Time(usize),
    /// Sky coordinates are invalid or outside the common tangent field.
    #[error("expected finite sky coordinates in one field within 10 degrees of the first source")]
    Field,
    /// A missing baseline is different from a blank list.
    #[error("a stationary search needs measured reference sources")]
    Reference,
}

fn valid_jd(jd: f64) -> bool {
    jd.is_finite() && jd > 0. && jd < 1e8
}

/// Extract compact sources from a solved mono exposure or short stack.
/// Use the exposure midpoint (JD TT). The output can be cached without the pixels.
pub fn detect_frame(
    pixels: &[f32],
    dimensions: (u32, u32),
    wcs: &Wcs,
    jd: f64,
    sigma: f32,
) -> Result<Frame, Error> {
    let (w, h) = dimensions;
    if pixels.is_empty()
        || w.checked_mul(h).map(|n| n as usize) != Some(pixels.len())
        || !valid_jd(jd)
        || !sigma.is_finite()
        || sigma <= 0.
    {
        return Err(Error::Image);
    }
    let config = DetectConfig {
        sigma,
        max_stars: usize::MAX,
        ..Default::default()
    };
    let sources: Vec<_> = detect_stars_luma_f32(pixels, w, h, &config)
        .iter()
        .map(|s| wcs.pixel_to_world(s.x, s.y))
        .collect();
    if sources
        .iter()
        .any(|&(ra, dec)| !ra.is_finite() || !(-90.0..=90.0).contains(&dec))
    {
        return Err(Error::Field);
    }
    Ok(Frame { jd, sources })
}

type Point = (f64, f64);
type Hit = (usize, usize);
fn plane(center: Point) -> Wcs {
    Wcs::from_center_scale_rotation(center, (0., 0.), 1., 0., true)
}
fn distance(a: Point, b: Point) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

struct Epoch {
    time: f64,
    points: Vec<Point>,
    order: Vec<usize>,
}
impl Epoch {
    fn new(time: f64, sky: &[Point], wcs: &Wcs) -> Result<Self, Error> {
        let points = sky
            .iter()
            .map(|&(ra, dec)| {
                if !(0.0..360.0).contains(&ra) || !(-90.0..=90.0).contains(&dec) {
                    return Err(Error::Field);
                }
                wcs.world_to_pixel(ra, dec)
                    .filter(|&p| {
                        distance(p, (0., 0.)) <= 10_f64.to_radians().tan().to_degrees() * 3600.
                    })
                    .ok_or(Error::Field)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut epoch = Self {
            time,
            points,
            order: (0..sky.len()).collect(),
        };
        epoch.order.sort_unstable_by(|&a, &b| {
            epoch.points[a]
                .0
                .total_cmp(&epoch.points[b].0)
                .then(a.cmp(&b))
        });
        Ok(epoch)
    }
    fn near(&self, p: Point, r: f64) -> impl Iterator<Item = usize> + '_ {
        let x = |i: &usize| self.points[*i].0;
        let first = self.order.partition_point(|i| x(i) < p.0 - r);
        self.order[first..]
            .iter()
            .take_while(move |i| x(i) <= p.0 + r)
            .copied()
            .filter(move |&i| distance(p, self.points[i]) <= r)
    }
    fn closest(&self, p: Point, r: f64) -> Option<usize> {
        self.near(p, r)
            .min_by(|&a, &b| distance(p, self.points[a]).total_cmp(&distance(p, self.points[b])))
    }
}

#[derive(Clone, Copy)]
struct Line {
    t: f64,
    p: Point,
    v: Point,
}
impl Line {
    fn at(self, t: f64) -> Point {
        (
            self.p.0 + self.v.0 * (t - self.t),
            self.p.1 + self.v.1 * (t - self.t),
        )
    }
    fn collect(self, epochs: &[Epoch], r: f64) -> Vec<Hit> {
        epochs
            .iter()
            .enumerate()
            .filter_map(|(i, e)| e.closest(self.at(e.time), r).map(|j| (i, j)))
            .collect()
    }
    fn fit(epochs: &[Epoch], hits: &[Hit], kind: Kind) -> Self {
        let n = hits.len() as f64;
        let (mut t, mut x, mut y) = (0., 0., 0.);
        for &(i, j) in hits {
            t += epochs[i].time;
            x += epochs[i].points[j].0;
            y += epochs[i].points[j].1;
        }
        let mut line = Self {
            t: t / n,
            p: (x / n, y / n),
            v: (0., 0.),
        };
        if kind == Kind::Moving {
            let mut sum = 0.;
            for &(i, j) in hits {
                let dt = epochs[i].time - line.t;
                let p = epochs[i].points[j];
                line.v.0 += dt * (p.0 - line.p.0);
                line.v.1 += dt * (p.1 - line.p.1);
                sum += dt * dt;
            }
            line.v = (line.v.0 / sum, line.v.1 / sum);
        }
        line
    }
}

fn candidate(
    line: Line,
    hits: Vec<Hit>,
    epochs: &[Epoch],
    kind: Kind,
    wcs: &Wcs,
    start: f64,
    options: &Options,
) -> Option<Candidate> {
    let first = epochs[hits.first()?.0].time;
    let last = epochs[hits.last()?.0].time;
    let mid = (first + last) * 0.5;
    let mut sum = 0.;
    for &(i, j) in &hits {
        let error = distance(line.at(epochs[i].time), epochs[i].points[j]);
        if error > options.radius_arcsec {
            return None;
        }
        sum += error * error;
    }
    let world = |t| {
        let (x, y) = line.at(t);
        wcs.pixel_to_world(x, y)
    };
    let (ra, dec) = world(mid);
    // Rotate the velocity into the local east/north basis, including the
    // convergence of celestial meridians away from the field centre.
    let local = plane((ra, dec));
    let project = |t| {
        let (a, d) = world(t);
        local.world_to_pixel(a, d)
    };
    let a = project(first)?;
    let b = project(last)?;
    let east = (b.0 - a.0) / (last - first);
    let north = (a.1 - b.1) / (last - first);
    if kind == Kind::Moving
        && (distance(a, b) < 5. * options.radius_arcsec || east.hypot(north) > options.max_speed)
    {
        return None;
    }
    Some(Candidate {
        kind,
        jd: start + mid / 24.,
        ra,
        dec,
        east,
        north,
        speed: east.hypot(north),
        pa: (kind == Kind::Moving).then(|| east.atan2(north).to_degrees().rem_euclid(360.)),
        rms: (sum / hits.len() as f64).sqrt(),
        hits,
        matches: None,
    })
}

fn annotate(flags: &mut [Candidate], frames: &[Frame], catalog: &MinorBodyCatalog, radius: f64) {
    if flags.is_empty() {
        return;
    }
    for flag in flags.iter_mut() {
        flag.matches = Some(Vec::new());
    }
    // Group by first epoch to share the expensive initial propagation
    // between tracks. Only nearby bodies need the rest of the ephemeris.
    let mut groups = std::collections::BTreeMap::new();
    for (k, flag) in flags.iter().enumerate() {
        groups
            .entry(flag.hits[0].0)
            .or_insert_with(Vec::new)
            .push(k);
    }
    for (first, indices) in groups {
        let positions = indices
            .iter()
            .map(|&k| {
                flags[k]
                    .hits
                    .iter()
                    .map(|&(i, j)| (frames[i].jd, plane(frames[i].sources[j])))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for body in catalog.bodies() {
            let Some(initial) = MinorBodyCatalog::position_at(body, frames[first].jd) else {
                continue;
            };
            for (&k, track) in indices.iter().zip(&positions) {
                let worst = track
                    .iter()
                    .enumerate()
                    .try_fold(0_f64, |worst, (n, (jd, wcs))| {
                        let (ra, dec, ..) = if n == 0 {
                            initial
                        } else {
                            MinorBodyCatalog::position_at(body, *jd)?
                        };
                        let (x, y) = wcs.world_to_pixel(ra, dec)?;
                        let residual = x.hypot(y);
                        (residual <= radius).then_some(worst.max(residual))
                    });
                if let Some(separation) = worst {
                    flags[k].matches.as_mut().unwrap().push(Association {
                        name: body.name.clone(),
                        comet: body.kind == MinorBodyKind::Comet,
                        separation,
                    });
                }
            }
        }
    }
}

/// Flag compact sources for overnight review. Supply one time-ordered field
/// at a time. Non-overlapping exposures or short stacks must have independent
/// detections. Missing epochs and irregular cadence are allowed.
///
/// A reference enables stationary candidates. Only pass one for a common
/// footprint with comparable or deeper detection limits. An absence is not
/// evidence of a supernova on its own. A minor-body catalog is optional.
pub fn flag_transients(
    frames: &[Frame],
    reference: Option<&[(f64, f64)]>,
    catalog: Option<&MinorBodyCatalog>,
    options: &Options,
) -> Result<Vec<Candidate>, Error> {
    let r = options.radius_arcsec;
    if options.min_frames < 3
        || [r, options.max_speed, options.catalog_radius_arcsec]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
    {
        return Err(Error::Options);
    }
    if reference.is_some_and(|v| v.is_empty()) {
        return Err(Error::Reference);
    }
    for (i, f) in frames.iter().enumerate() {
        if !valid_jd(f.jd) || (i > 0 && f.jd <= frames[i - 1].jd) {
            return Err(Error::Time(i));
        }
    }
    let Some(&center) = frames.iter().find_map(|f| f.sources.first()) else {
        return Ok(vec![]);
    };
    let wcs = plane(center);
    let start = frames[0].jd;
    let mut epochs = frames
        .iter()
        .map(|f| Epoch::new((f.jd - start) * 24., &f.sources, &wcs))
        .collect::<Result<Vec<_>, _>>()?;
    let baseline = reference.map(|sky| Epoch::new(0., sky, &wcs)).transpose()?;
    if frames.len() < options.min_frames {
        return Ok(vec![]);
    }
    let mut flags = Vec::new();
    let mut used = epochs
        .iter()
        .map(|e| vec![false; e.points.len()])
        .collect::<Vec<_>>();
    // Remove persistent stars before pairing. Require a long time baseline
    // so closely spaced detections of a slow mover survive this pass.
    let span = epochs.last().unwrap().time;
    for (i, e) in epochs.iter().enumerate() {
        for (j, &p) in e.points.iter().enumerate() {
            if used[i][j] {
                continue;
            }
            let seed = Line {
                t: e.time,
                p,
                v: (0., 0.),
            };
            let hits = seed.collect(&epochs, r);
            if hits.len() < options.min_frames
                || epochs[hits.last().unwrap().0].time - epochs[hits[0].0].time < span * 0.5
            {
                continue;
            }
            let line = Line::fit(&epochs, &hits, Kind::Stationary);
            let hits = line.collect(&epochs, r);
            if hits.len() < options.min_frames
                || epochs[hits.last().unwrap().0].time - epochs[hits[0].0].time < span * 0.5
                || hits.iter().any(|&(a, b)| used[a][b])
            {
                continue;
            }
            for &(a, b) in &hits {
                used[a][b] = true;
            }
            if let Some(base) = &baseline
                && base.closest(line.p, 2. * r).is_none()
                && let Some(flag) =
                    candidate(line, hits, &epochs, Kind::Stationary, &wcs, start, options)
            {
                flags.push(flag);
            }
        }
    }
    for (epoch, mask) in epochs.iter_mut().zip(&used) {
        epoch.order.retain(|&j| !mask[j]);
    }
    // Long baselines constrain the initial rate best. A greedy assignment
    // keeps a single detection from voting for multiple tracks.
    for gap in (options.min_frames - 1..epochs.len()).rev() {
        for i in 0..epochs.len() - gap {
            let (a, b) = (&epochs[i], &epochs[i + gap]);
            let dt = b.time - a.time;
            for &j in &a.order {
                if used[i][j] {
                    continue;
                }
                let p = a.points[j];
                let mut best: Option<Candidate> = None;
                for k in b.near(p, options.max_speed * dt + 2. * r) {
                    let q = b.points[k];
                    if used[i + gap][k] || distance(p, q) < 3. * r {
                        continue;
                    }
                    let seed = Line {
                        t: a.time,
                        p,
                        v: ((q.0 - p.0) / dt, (q.1 - p.1) / dt),
                    };
                    let hits = seed.collect(&epochs, 2. * r);
                    if hits.len() < options.min_frames {
                        continue;
                    }
                    let fit = Line::fit(&epochs, &hits, Kind::Moving);
                    let hits = fit.collect(&epochs, r);
                    if hits.len() < options.min_frames
                        || hits.iter().any(|&(a, b)| used[a][b])
                        || !hits.contains(&(i, j))
                        || !hits.contains(&(i + gap, k))
                    {
                        continue;
                    }
                    let fit = Line::fit(&epochs, &hits, Kind::Moving);
                    if let Some(flag) =
                        candidate(fit, hits, &epochs, Kind::Moving, &wcs, start, options)
                        && best.as_ref().is_none_or(|prev| {
                            flag.hits.len() > prev.hits.len()
                                || (flag.hits.len() == prev.hits.len() && flag.rms < prev.rms)
                        })
                    {
                        best = Some(flag);
                    }
                }
                if let Some(flag) = best {
                    for &(a, b) in &flag.hits {
                        used[a][b] = true;
                    }
                    flags.push(flag);
                }
            }
        }
    }
    if let Some(catalog) = catalog {
        annotate(&mut flags, frames, catalog, options.catalog_radius_arcsec)
    }
    Ok(flags)
}
