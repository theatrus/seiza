//! Distances for stars detected in a solved image, from Gaia and Hipparcos.

use crate::pipeline::{Error, Event};
use crate::scene::Star;
use seiza::Wcs;
use seiza::catalog::gaia_dr4::{GaiaDr4Catalog, GaiaDr4Cone};
use seiza_sources::{GaiaDistance, HipparcosStar};
use seiza_stars::PeakStar;
use std::path::{Path, PathBuf};

/// A field's Gaia stars and Hipparcos stars.
type CatalogueStars = (Vec<FieldStar>, Vec<HipparcosStar>);

pub(crate) struct FieldStar {
    pub(crate) ra: f64,
    pub(crate) dec: f64,
    g: f32,
    pub(crate) distance_pc: Option<f64>,
}

/// Where the field's catalogue stars come from.
pub(crate) struct FieldSource<'a> {
    /// The offline star distance file, or `None` for the standard places.
    pub star_distances: Option<&'a Path>,
    /// The faintest Gaia G magnitude to match.
    pub gaia_max_mag: f32,
    /// Where fetched fields are kept, or `None` for Seiza's data directory.
    pub cache: Option<&'a Path>,
    /// Whether the archives may be asked when there is no offline file.
    pub online: bool,
}

/// The field's Gaia and Hipparcos stars, offline if the star distance file
/// is installed and goes deep enough, else from the archives.
pub(crate) fn catalogue_stars(
    source: &FieldSource,
    wcs: &Wcs,
    (width, height): (usize, usize),
    report: &mut dyn FnMut(Event),
) -> Result<CatalogueStars, Error> {
    if let Some(field) = offline_field(source, wcs, width, height, report)? {
        return Ok(field);
    }
    if !source.online {
        report(Event::Warning(
            "no star distance file deep enough for the field, and fetching online is off: \
             every star sits at one distance",
        ));
        return Ok((Vec::new(), Vec::new()));
    }
    Ok((
        gaia_field(source, wcs, width, height, report)?
            .into_iter()
            .map(|star| FieldStar {
                ra: star.ra,
                dec: star.dec,
                g: star.g,
                distance_pc: star.best_distance(),
            })
            .collect(),
        hipparcos_field(source, wcs, width, height, report),
    ))
}

/// The sky circle around the image and its centre.
fn field(wcs: &Wcs, width: usize, height: usize) -> ((f64, f64), f64) {
    let centre = wcs.pixel_to_world(width as f64 / 2.0, height as f64 / 2.0);
    let radius = [
        (0.0, 0.0),
        (width as f64, 0.0),
        (0.0, height as f64),
        (width as f64, height as f64),
    ]
    .iter()
    .map(|&(x, y)| separation(centre, wcs.pixel_to_world(x, y)))
    .fold(0.0_f64, f64::max)
        * 1.02;
    (centre, radius)
}

fn separation(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (ra1, dec1) = (a.0.to_radians(), a.1.to_radians());
    let (ra2, dec2) = (b.0.to_radians(), b.1.to_radians());
    let haversine = ((dec2 - dec1) / 2.0).sin().powi(2)
        + dec1.cos() * dec2.cos() * ((ra2 - ra1) / 2.0).sin().powi(2);
    (2.0 * haversine.sqrt().asin()).to_degrees()
}

/// Where fetched Gaia and Hipparcos fields are kept by default, beside
/// Seiza's catalogs.
pub fn default_gaia_cache() -> PathBuf {
    let catalogs = seiza::data_paths::default_catalog_dir();
    catalogs
        .parent()
        .map_or_else(|| catalogs.clone(), Path::to_path_buf)
        .join("gaia-fields")
}

/// The field's Gaia and Hipparcos stars from the offline star distance
/// file, or `None` when there is none or it stops short of the magnitude
/// asked for.
fn offline_field(
    source: &FieldSource,
    wcs: &Wcs,
    width: usize,
    height: usize,
    report: &mut dyn FnMut(Event),
) -> Result<Option<CatalogueStars>, Error> {
    let Some(path) = seiza::data_paths::star_distances(source.star_distances)
        .map_err(|error| Error::Invalid(error.to_string()))?
    else {
        return Ok(None);
    };
    let catalog = match seiza::catalog::StarDistanceCatalog::open(&path) {
        Ok(catalog) => catalog,
        Err(error) => {
            let catalog = GaiaDr4Catalog::open(&path).map_err(|_| Error::Catalog {
                path: path.clone(),
                message: error.to_string(),
            })?;
            let ((ra, dec), radius_deg) = field(wcs, width, height);
            let rows = catalog
                .cone_search(GaiaDr4Cone {
                    ra,
                    dec,
                    radius_deg,
                    max_mag: source.gaia_max_mag,
                })
                .map_err(|error| Error::Catalog {
                    path: path.clone(),
                    message: error.to_string(),
                })?;
            let stars = rows
                .into_iter()
                .map(|star| FieldStar {
                    ra: star.ra,
                    dec: star.dec,
                    g: star.g,
                    distance_pc: star
                        .gsp_phot_distance
                        .map(|distance| f64::from(distance.distance_parsecs)),
                })
                .collect::<Vec<_>>();
            report(Event::Note(&format!(
                "{} Gaia DR4 stars from {}",
                stars.len(),
                path.display()
            )));
            return Ok(Some((stars, Vec::new())));
        }
    };
    let mut max_mag = source.gaia_max_mag;
    if catalog.max_mag() < max_mag && catalog.attribution().starts_with("Gaia DR4 (") {
        max_mag = catalog.max_mag();
        report(Event::Note(&format!(
            "{} holds Gaia DR4 stars to G {max_mag}; fainter stars are unmatched",
            path.display(),
        )));
    }
    if catalog.max_mag() < max_mag {
        report(Event::Note(&format!(
            "{} holds Gaia stars to G {}, short of G {}; fetching online",
            path.display(),
            catalog.max_mag(),
            source.gaia_max_mag
        )));
        return Ok(None);
    }
    let (centre, radius) = field(wcs, width, height);
    let (mut gaia, mut hipparcos) = (Vec::new(), Vec::new());
    // Hipparcos stars whatever the Gaia magnitude limit, as online.
    for star in catalog.cone_search(centre.0, centre.1, radius, 99.0) {
        if star.hipparcos {
            hipparcos.push(HipparcosStar {
                hip: 0,
                ra: star.ra,
                dec: star.dec,
                // A parallax that gives back the distance, as precise as
                // the catalogue found it.
                parallax: star.distance_pc.map(|distance| 1000.0 / distance),
                parallax_error: Some(0.0),
                hp_mag: Some(star.mag),
                pmra: None,
                pmdec: None,
            });
        } else if star.mag <= max_mag {
            gaia.push(FieldStar {
                ra: star.ra,
                dec: star.dec,
                g: star.mag,
                distance_pc: star.distance_pc,
            });
        }
    }
    report(Event::Note(&format!(
        "{} Gaia and {} Hipparcos stars from {}",
        gaia.len(),
        hipparcos.len(),
        path.display()
    )));
    Ok(Some((gaia, hipparcos)))
}

fn gaia_field(
    source: &FieldSource,
    wcs: &Wcs,
    width: usize,
    height: usize,
    report: &mut dyn FnMut(Event),
) -> Result<Vec<GaiaDistance>, Error> {
    let gaia_error = |error: &dyn std::fmt::Display| Error::Gaia(error.to_string());
    let (centre, radius) = field(wcs, width, height);
    let cache = source
        .cache
        .map_or_else(default_gaia_cache, Path::to_path_buf);
    let max_mag = source.gaia_max_mag;
    // Keyed as finely as the cones are, so a re-solved or cropped image of
    // the same target never reuses a field that misses its corners.
    let path = cache.join(format!(
        "gaia-dr3-distances-{:.4}{:+.4}-r{:.4}-g{}.csv",
        centre.0, centre.1, radius, max_mag
    ));
    if let Ok(csv) = std::fs::read_to_string(&path)
        && let Ok(stars) = seiza_sources::parse_gaia_distances(&csv)
    {
        report(Event::Note(&format!(
            "{} Gaia stars from {}",
            stars.len(),
            path.display()
        )));
        return Ok(stars);
    }
    let cones = cones(wcs, width, height);
    report(Event::Note(&format!(
        "fetching Gaia DR3 distances within {radius:.2} deg of ({:.4}, {:+.4}) in {} cone(s)",
        centre.0,
        centre.1,
        cones.len()
    )));
    let downloader = seiza_sources::SourceDownloader::new().map_err(|error| gaia_error(&error))?;
    // Each cone is kept as it arrives, so a run stopped part way, or one
    // whose last cone fails, does not fetch the others again.
    let cone_path = move |&(ra, dec, radius): &(f64, f64, f64)| {
        format!("gaia-dr3-distances-cone-{ra:.4}{dec:+.4}-r{radius:.4}-g{max_mag}.csv")
    };
    let _ = std::fs::create_dir_all(&cache);
    let mut bodies = Vec::new();
    let mut missing = Vec::new();
    for cone in cones {
        match std::fs::read_to_string(cache.join(cone_path(&cone))) {
            Ok(csv) if seiza_sources::parse_gaia_distances(&csv).is_ok() => bodies.push(csv),
            _ => missing.push(cone),
        }
    }
    let cone_cache = cache.clone();
    // The outer future runs on this thread, so it may report as it goes.
    let fetched = runtime()?.block_on(async {
        // A few archive queries at once.
        let mut pending = missing.into_iter();
        let mut running = tokio::task::JoinSet::new();
        let mut fetched = Vec::new();
        loop {
            while running.len() < 4
                && let Some(cone) = pending.next()
            {
                let downloader = downloader.clone();
                running.spawn(async move {
                    let (ra, dec, radius) = cone;
                    let csv = downloader
                        .gaia_distance_cone_csv(ra, dec, radius, max_mag)
                        .await;
                    (cone, csv)
                });
            }
            let Some(done) = running.join_next().await else {
                break;
            };
            let (cone, csv) = done.map_err(|error| gaia_error(&error))?;
            let csv = csv.map_err(|error| gaia_error(&error))?;
            let path = cone_cache.join(cone_path(&cone));
            let partial = path.with_extension("csv.partial");
            if std::fs::write(&partial, &csv).is_ok() {
                let _ = std::fs::rename(&partial, &path);
            }
            fetched.push(csv);
            report(Event::Note(&format!("  {} cone(s) fetched", fetched.len())));
        }
        Ok::<_, Error>(fetched)
    })?;
    bodies.extend(fetched);
    let csv = seiza_sources::merge_csv(&bodies);
    let stars = seiza_sources::parse_gaia_distances(&csv).map_err(|error| gaia_error(&error))?;
    if std::fs::create_dir_all(&cache).is_ok() {
        let partial = path.with_extension("csv.partial");
        if std::fs::write(&partial, &csv).is_ok() {
            let _ = std::fs::rename(&partial, &path);
        }
    }
    report(Event::Note(&format!("{} Gaia stars", stars.len())));
    Ok(stars)
}

/// Cones about 1.2 degrees in radius covering the image, on a grid of
/// image cells: `(ra, dec, radius)`.
pub(crate) fn cones(wcs: &Wcs, width: usize, height: usize) -> Vec<(f64, f64, f64)> {
    let scale_deg = wcs.scale_arcsec_per_px() / 3600.0;
    let cell = (1.6 / scale_deg).max(1.0);
    let columns = (width as f64 / cell).ceil().max(1.0) as usize;
    let rows = (height as f64 / cell).ceil().max(1.0) as usize;
    let (cell_w, cell_h) = (width as f64 / columns as f64, height as f64 / rows as f64);
    let mut cones = Vec::with_capacity(columns * rows);
    for row in 0..rows {
        for column in 0..columns {
            let (left, top) = (column as f64 * cell_w, row as f64 * cell_h);
            let centre = wcs.pixel_to_world(left + cell_w / 2.0, top + cell_h / 2.0);
            let radius = [
                (left, top),
                (left + cell_w, top),
                (left, top + cell_h),
                (left + cell_w, top + cell_h),
            ]
            .iter()
            .map(|&(x, y)| separation(centre, wcs.pixel_to_world(x, y)))
            .fold(0.0_f64, f64::max)
                * 1.02;
            cones.push((centre.0, centre.1, radius));
        }
    }
    cones
}

/// Hipparcos stars in the field, or none when VizieR does not answer: they
/// only fill in the brightest stars' distances.
fn hipparcos_field(
    source: &FieldSource,
    wcs: &Wcs,
    width: usize,
    height: usize,
    report: &mut dyn FnMut(Event),
) -> Vec<HipparcosStar> {
    let (centre, radius) = field(wcs, width, height);
    // Kept beside the Gaia fields, so a field is asked for once.
    let cache = source
        .cache
        .map_or_else(default_gaia_cache, Path::to_path_buf);
    // With proper motions, which older cached answers lack.
    let path = cache.join(format!(
        "hipparcos-pm-{:.4}{:+.4}-r{:.4}.csv",
        centre.0, centre.1, radius
    ));
    if let Ok(csv) = std::fs::read_to_string(&path)
        && let Ok(stars) = seiza_sources::parse_hipparcos(&csv)
    {
        return to_gaia_epoch(stars);
    }
    let fetched = seiza_sources::SourceDownloader::new()
        .map_err(|error| error.to_string())
        .and_then(|downloader| {
            runtime()
                .map_err(|error| error.to_string())?
                .block_on(downloader.hipparcos_cone_csv(centre.0, centre.1, radius))
                .map_err(|error| error.to_string())
        })
        .and_then(|csv| {
            let stars = seiza_sources::parse_hipparcos(&csv).map_err(|error| error.to_string())?;
            let partial = path.with_extension("csv.partial");
            if std::fs::create_dir_all(&cache).is_ok() && std::fs::write(&partial, &csv).is_ok() {
                let _ = std::fs::rename(&partial, &path);
            }
            Ok(stars)
        });
    match fetched {
        Ok(stars) => to_gaia_epoch(stars),
        Err(error) => {
            report(Event::Warning(&format!(
                "no Hipparcos distances for the brightest stars: {error}"
            )));
            Vec::new()
        }
    }
}

/// Hipparcos stars moved from their J1991.25 places along their proper
/// motions to Gaia DR3's J2016.0, so the two catalogues meet at one epoch:
/// a star moving more than a fifth of an arcsecond a year (Vega, Pollux)
/// would otherwise miss its Gaia self.
fn to_gaia_epoch(mut stars: Vec<HipparcosStar>) -> Vec<HipparcosStar> {
    const YEARS: f64 = 2016.0 - 1991.25;
    const MAS_PER_DEGREE: f64 = 3.6e6;
    for star in &mut stars {
        if let (Some(pmra), Some(pmdec)) = (star.pmra, star.pmdec) {
            let cos = star.dec.to_radians().cos().max(1e-6);
            star.ra = (star.ra + pmra * YEARS / MAS_PER_DEGREE / cos).rem_euclid(360.0);
            star.dec = (star.dec + pmdec * YEARS / MAS_PER_DEGREE).clamp(-90.0, 90.0);
        }
    }
    stars
}

fn runtime() -> Result<tokio::runtime::Runtime, Error> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| Error::Gaia(format!("could not start the network runtime: {error}")))
}

/// Each detection with the distance of the Gaia star at its place, nearest
/// first and each Gaia star used once, and how many found a Gaia star.
/// Gaia's brightest stars have no parallax; a Hipparcos star at the same
/// place gives theirs.
pub(crate) fn match_distances(
    detections: &[PeakStar],
    gaia: &[FieldStar],
    hipparcos: &[HipparcosStar],
    wcs: &Wcs,
    scale_arcsec: f64,
) -> (Vec<Star>, usize) {
    let projected: Vec<(f64, f64)> = gaia
        .iter()
        .map(|star| {
            wcs.world_to_pixel(star.ra, star.dec)
                .unwrap_or((f64::NAN, f64::NAN))
        })
        .collect();
    let grid = Grid::new(&projected, 16.0);
    let mut used = vec![false; gaia.len()];
    let mut stars = Vec::with_capacity(detections.len());
    let mut found = 0;
    for detection in detections {
        // A saturated star's centroid can sit a few pixels off its catalog
        // place; a faint one's should not.
        let footprint = (detection.area as f64 / std::f64::consts::PI).sqrt();
        let reach = (2.0_f64).max(2.0 / scale_arcsec) + footprint * 0.25;
        let candidates = grid
            .near(detection.x, detection.y, reach)
            .filter(|index| !used[*index])
            .map(|index| {
                let (x, y) = projected[index];
                (index, (x - detection.x).hypot(y - detection.y))
            })
            .filter(|(_, distance)| *distance <= reach);
        // A large, saturated star is the brightest catalog star under it; a
        // fainter neighbour may lie nearer its centroid.
        let chosen = if footprint >= 4.0 {
            candidates.min_by(|a, b| gaia[a.0].g.total_cmp(&gaia[b.0].g))
        } else {
            candidates.min_by(|a, b| a.1.total_cmp(&b.1))
        };
        // Gaia misses some of the brightest stars. A Hipparcos star under a
        // saturated one, brighter by far than the Gaia star chosen, is the
        // star itself, not that faint neighbour.
        let hipparcos_under = (footprint >= 4.0)
            .then(|| {
                hipparcos
                    .iter()
                    .filter_map(|hip| {
                        let (x, y) = wcs.world_to_pixel(hip.ra, hip.dec)?;
                        let offset = (x - detection.x).hypot(y - detection.y);
                        (offset <= reach).then_some((offset, hip))
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|(_, hip)| hip)
            })
            .flatten();
        let chosen = chosen.filter(
            |(index, _)| match hipparcos_under.and_then(|hip| hip.hp_mag) {
                Some(hp) => f64::from(gaia[*index].g) <= f64::from(hp) + 3.0,
                None => true,
            },
        );
        let gaia_distance = chosen.and_then(|(index, _)| {
            used[index] = true;
            found += 1;
            let star = &gaia[index];
            star.distance_pc.or_else(|| {
                hipparcos
                    .iter()
                    .filter(|hip| separation((hip.ra, hip.dec), (star.ra, star.dec)) * 3600.0 < 5.0)
                    .find_map(HipparcosStar::distance)
            })
        });
        // Gaia lists no parallax, or no position at all, for some of the
        // brightest stars; Hipparcos measured them.
        let distance_pc = gaia_distance.or_else(|| {
            if footprint < 4.0 {
                return None;
            }
            hipparcos
                .iter()
                .filter_map(|hip| {
                    let (x, y) = wcs.world_to_pixel(hip.ra, hip.dec)?;
                    let offset = (x - detection.x).hypot(y - detection.y);
                    (offset <= reach).then_some((offset, hip))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .and_then(|(_, hip)| hip.distance())
        });
        stars.push(Star {
            x: detection.x,
            y: detection.y,
            distance_pc,
        });
    }
    (stars, found)
}

/// Points binned into square cells for neighbour lookups.
struct Grid {
    cell: f64,
    cells: std::collections::HashMap<(i64, i64), Vec<usize>>,
}

impl Grid {
    fn new(points: &[(f64, f64)], cell: f64) -> Self {
        let mut cells: std::collections::HashMap<(i64, i64), Vec<usize>> =
            std::collections::HashMap::new();
        for (index, (x, y)) in points.iter().enumerate() {
            if x.is_finite() && y.is_finite() {
                cells
                    .entry(((x / cell).floor() as i64, (y / cell).floor() as i64))
                    .or_default()
                    .push(index);
            }
        }
        Self { cell, cells }
    }

    fn near(&self, x: f64, y: f64, reach: f64) -> impl Iterator<Item = usize> + '_ {
        let span = (reach / self.cell).ceil() as i64;
        let (cx, cy) = (
            (x / self.cell).floor() as i64,
            (y / self.cell).floor() as i64,
        );
        (cy - span..=cy + span)
            .flat_map(move |row| (cx - span..=cx + span).map(move |column| (column, row)))
            .filter_map(|key| self.cells.get(&key))
            .flatten()
            .copied()
    }
}

/// The median distance of the stars within a fifth of the image's
/// diagonal of the focus point.
pub(crate) fn median_distance_near(
    stars: &[Star],
    focus: (f64, f64),
    width: usize,
    height: usize,
) -> Option<f64> {
    let reach = (width as f64).hypot(height as f64) / 5.0;
    median(
        stars
            .iter()
            .filter(|star| (star.x - focus.0).hypot(star.y - focus.1) <= reach)
            .filter_map(|star| star.distance_pc),
    )
}

pub(crate) fn median(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut values: Vec<f64> = values.collect();
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    Some(values[values.len() / 2])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_all_sky_dr4_distance_file_uses_its_depth_and_keeps_hipparcos() {
        use seiza::catalog::{DistanceStar, StarDistanceCatalogBuilder};

        let wcs = Wcs::from_center_scale_rotation((20.0, 10.0), (49.5, 49.5), 1.0, 0.0, false);
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut catalog =
            StarDistanceCatalogBuilder::new(180, 2017.5, 13.0, "Gaia DR4 (ESA/Gaia/DPAC)");
        for (mag, distance_pc, hipparcos) in [(12.0, 500.0, false), (4.0, 50.0, true)] {
            catalog.add(DistanceStar {
                ra: 20.0,
                dec: 10.0,
                mag,
                distance_pc: Some(distance_pc),
                hipparcos,
            });
        }
        catalog.write_to(file.path()).unwrap();
        let source = FieldSource {
            star_distances: Some(file.path()),
            gaia_max_mag: 16.0,
            cache: None,
            online: false,
        };
        let (gaia, hipparcos) = catalogue_stars(&source, &wcs, (100, 100), &mut |_| {}).unwrap();
        assert_eq!(gaia.len(), 1);
        assert_eq!(hipparcos.len(), 1);
        assert!((gaia[0].distance_pc.unwrap() - 500.0).abs() < 1.0);
        assert!((hipparcos[0].distance().unwrap() - 50.0).abs() < 1.0);
    }

    #[test]
    fn a_regional_dr4_catalog_supplies_a_faint_scene_distance() {
        use seiza::catalog::gaia_dr4::{GaiaDr4Distance, GaiaDr4Star};

        let wcs = Wcs::from_center_scale_rotation((20.0, 10.0), (49.5, 49.5), 1.0, 0.0, false);
        let (ra, dec) = wcs.pixel_to_world(49.5, 49.5);
        let mut file = tempfile::NamedTempFile::new().unwrap();
        GaiaDr4Catalog::write_regional(
            file.as_file_mut(),
            GaiaDr4Cone {
                ra,
                dec,
                radius_deg: 0.1,
                max_mag: 20.0,
            },
            vec![GaiaDr4Star {
                source_id: 42,
                ra,
                dec,
                g: 19.95,
                bp: None,
                rp: None,
                g_flux_over_error: None,
                bp_flux_over_error: None,
                rp_flux_over_error: None,
                ruwe: None,
                pmra: None,
                pmdec: None,
                parallax_mas: Some(-0.2),
                parallax_error_mas: Some(0.4),
                gsp_phot_distance: Some(GaiaDr4Distance {
                    distance_parsecs: 800.0,
                    lower_parsecs: 700.0,
                    upper_parsecs: 950.0,
                }),
                xp: None,
            }],
        )
        .unwrap();
        let source = FieldSource {
            star_distances: Some(file.path()),
            gaia_max_mag: 20.0,
            cache: None,
            online: false,
        };
        let (gaia, hipparcos) = catalogue_stars(&source, &wcs, (100, 100), &mut |_| {}).unwrap();
        let star = PeakStar {
            x: 49.5,
            y: 49.5,
            area: 10,
            flux: 400.0,
        };
        let (stars, found) = match_distances(&[star], &gaia, &hipparcos, &wcs, 1.0);
        assert_eq!(found, 1);
        assert_eq!(stars[0].distance_pc, Some(800.0));
    }

    #[test]
    fn cones_cover_the_image_and_merged_rows_appear_once() {
        let wcs =
            Wcs::from_center_scale_rotation((56.75, 24.12), (3124.0, 2088.0), 4.47, 0.0, false);
        let cones = cones(&wcs, 6248, 4176);
        assert_eq!(cones.len(), 20);
        // Every corner of the image lies inside some cone.
        for (x, y) in [
            (0.0, 0.0),
            (6248.0, 0.0),
            (0.0, 4176.0),
            (6248.0, 4176.0),
            (3124.0, 2088.0),
        ] {
            let point = wcs.pixel_to_world(x, y);
            assert!(
                cones
                    .iter()
                    .any(|&(ra, dec, radius)| separation((ra, dec), point) <= radius)
            );
        }
        assert!(cones.iter().all(|cone| cone.2 < 1.3));
    }

    #[test]
    fn detections_take_the_nearest_unused_gaia_star() {
        let wcs = Wcs::from_center_scale_rotation((56.75, 24.12), (500.0, 500.0), 2.0, 0.0, false);
        let place = |dx: f64, dy: f64| wcs.pixel_to_world(500.0 + dx, 500.0 + dy);
        let gaia_star = |(ra, dec): (f64, f64), distance_pc: Option<f64>| FieldStar {
            ra,
            dec,
            g: 10.0,
            distance_pc,
        };
        let gaia = [
            gaia_star(place(0.5, 0.0), Some(136.0)),
            gaia_star(place(40.0, 0.0), None),
        ];
        let hipparcos = [HipparcosStar {
            hip: 1,
            ra: place(40.0, 0.0).0,
            dec: place(40.0, 0.0).1,
            parallax: Some(10.0),
            parallax_error: Some(0.5),
            hp_mag: Some(3.0),
            pmra: None,
            pmdec: None,
        }];
        let detection = |x: f64, y: f64| PeakStar {
            x: 500.0 + x,
            y: 500.0 + y,
            flux: 100.0,
            area: 9,
        };
        let detections = [
            detection(0.0, 0.0),
            detection(40.3, 0.2),
            detection(200.0, 0.0),
        ];
        let (stars, found) = match_distances(&detections, &gaia, &hipparcos, &wcs, 2.0);
        assert_eq!(found, 2);
        assert_eq!(stars[0].distance_pc, Some(136.0));
        let hip = stars[1].distance_pc.unwrap();
        assert!((hip - 100.0).abs() < 1e-9, "{hip}");
        assert_eq!(stars[2].distance_pc, None, "no Gaia star there");
        assert_eq!(
            median_distance_near(&stars, (500.0, 500.0), 1000, 1000),
            Some(136.0)
        );
    }

    #[test]
    fn a_bright_star_gaia_lacks_takes_its_hipparcos_distance() {
        let wcs = Wcs::from_center_scale_rotation((56.75, 24.12), (500.0, 500.0), 2.0, 0.0, false);
        let place = |dx: f64, dy: f64| wcs.pixel_to_world(500.0 + dx, 500.0 + dy);
        // Gaia has only a faint field star 2.5 pixels off the bright one.
        let (ra, dec) = place(2.5, 0.0);
        let gaia = [FieldStar {
            ra,
            dec,
            g: 15.0,
            distance_pc: Some(3000.0),
        }];
        let (ra, dec) = place(0.0, 0.0);
        let hipparcos = [HipparcosStar {
            hip: 2,
            ra,
            dec,
            parallax: Some(20.0),
            parallax_error: Some(0.5),
            hp_mag: Some(2.0),
            pmra: None,
            pmdec: None,
        }];
        let saturated = PeakStar {
            x: 500.0,
            y: 500.0,
            flux: 1e5,
            area: 177,
        };
        let (stars, found) = match_distances(&[saturated], &gaia, &hipparcos, &wcs, 2.0);
        assert_eq!(found, 0);
        let distance = stars[0].distance_pc.unwrap();
        assert!((distance - 50.0).abs() < 1e-9, "{distance}");
    }

    #[test]
    fn hipparcos_places_move_to_gaias_epoch() {
        let star = HipparcosStar {
            hip: 3,
            ra: 10.0,
            dec: 60.0,
            parallax: None,
            parallax_error: None,
            hp_mag: None,
            pmra: Some(1000.0),
            pmdec: Some(-500.0),
        };
        let moved = to_gaia_epoch(vec![star]);
        // 24.75 years: 24.75" along the sky east, 12.375" south.
        let east = (moved[0].ra - 10.0) * 60.0_f64.to_radians().cos() * 3600.0;
        let north = (moved[0].dec - 60.0) * 3600.0;
        assert!(
            (east - 24.75).abs() < 1e-6 && (north + 12.375).abs() < 1e-6,
            "{east} {north}"
        );
        // No motion, no move.
        let still = HipparcosStar { pmra: None, ..star };
        assert_eq!(to_gaia_epoch(vec![still])[0].ra, still.ra);
    }
}
