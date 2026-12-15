//! What a star removal takes out of an image besides the image itself: the
//! catalogue's stars over its plate solution, the object catalogue's
//! galaxies, and a comet stack's star track, found as the models were
//! trained.

use crate::{FileError, GalaxyEllipse, RestorationImage, StarTrack};
use seiza_fits::HeaderValue;
use seiza_stars::CatalogueStar;
use std::fmt;
use std::path::Path;

/// The cards `seiza stack --comet` writes: the nucleus in the comet stack,
/// then the two ends of the line it drew across a stack of the same frames
/// made on the stars. Pixels count from 0.
pub const COMET_CARDS: [&str; 6] = [
    "CMTNUCX", "CMTNUCY", "CMTPTHX1", "CMTPTHY1", "CMTPTHX2", "CMTPTHY2",
];

/// The most catalogue stars one search returns.
const MOST_CATALOGUE_STARS: usize = 5_000_000;

/// The models were trained with catalogues listing stars to G 17 and deeper,
/// and take out little of a star their list lacks. A list of at least
/// [`SHALLOW_LIST_LEAST`] stars over an image whose faintest is brighter
/// than this magnitude is from a shallower catalogue (the standard Gaia DR4
/// bundle ends at G 13); fewer stars than that tell too little.
const SHALLOW_FAINTEST: f64 = 16.0;
/// The fewest catalogue stars over an image whose faintest is judged.
const SHALLOW_LIST_LEAST: usize = 50;

/// Where a star removal finds what it takes out, besides the image. Every
/// field may be left out.
#[derive(Clone, Copy, Debug, Default)]
pub struct StarlessSources<'a> {
    /// The stars, at their places in the image's pixels, in place of the
    /// star catalogue's.
    pub stars: Option<&'a [CatalogueStar]>,
    /// The star catalogue, a file or the directory holding it; when `None`,
    /// the installed one that lists the most stars
    /// ([`seiza::data_paths::deepest_star_data`]).
    pub star_data: Option<&'a Path>,
    /// The directory holding the object catalogue, whose galaxies keep their
    /// own sources; the installed one when `None`.
    pub objects: Option<&'a Path>,
    /// A comet stack's nucleus, in place of its `CMTNUCX` and `CMTNUCY`
    /// cards.
    pub nucleus: Option<(f64, f64)>,
    /// The ends of the line a comet stack's nucleus drew across a stack of
    /// the same frames made on the stars, in place of its `CMTPTHX1` to
    /// `CMTPTHY2` cards.
    pub comet_path: Option<[(f64, f64); 2]>,
}

/// What a star removal of an image takes out, for
/// [`StarlessModel::remove_stars`](crate::StarlessModel::remove_stars) and
/// [`RestorationImage::remove_stars`].
#[derive(Clone, Debug, PartialEq)]
pub struct StarlessInputs {
    /// The stars, at their places in the image's pixels. Empty when the
    /// image has no plate solution and no stars were given: the run then
    /// takes out the stars its detector finds.
    pub stars: Vec<CatalogueStar>,
    /// The object catalogue's galaxies over the image, whose own sources
    /// stay with them.
    pub galaxies: Vec<GalaxyEllipse>,
    /// The track every star drew across a comet stack; `None` for a stack
    /// held on the stars.
    pub track: Option<StarTrack>,
    /// Where the inputs fall short of what the models were trained with,
    /// for the host to tell its user.
    pub notes: Vec<StarlessNote>,
}

/// A way the inputs fall short of what the models were trained with. The
/// run still goes ahead.
#[derive(Clone, Debug, PartialEq)]
pub enum StarlessNote {
    /// The image has no TAN plate solution in its headers, so its stars are
    /// the ones its detector finds.
    Unsolved,
    /// The star catalogue lists stars over the image only to this magnitude,
    /// short of the G 17 and deeper the models were trained with, so fainter
    /// stars are left to the detector and many stay in the starless image.
    ShallowCatalogue {
        /// The faintest star the catalogue lists over the image.
        faintest: f64,
    },
    /// The object catalogue could not be read, so no galaxy keeps its own
    /// sources apart from the stars.
    NoObjectCatalog(String),
}

impl fmt::Display for StarlessNote {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsolved => f.write_str(
                "the image has no TAN plate solution in its headers, so its stars are the ones \
                 its detector finds; plate-solve it, or give its stars, for the catalogue's",
            ),
            Self::ShallowCatalogue { faintest } => write!(
                f,
                "the star catalogue lists stars over the image only to G {faintest:.1}, and the \
                 model was trained with catalogues to G 17 and deeper, so many fainter stars stay \
                 in the starless image; install a catalogue to G 17 (the gaia-dr4-g17 package) \
                 or give one"
            ),
            Self::NoObjectCatalog(error) => {
                write!(f, "no galaxies are kept apart from the stars: {error}")
            }
        }
    }
}

impl StarlessInputs {
    /// Find what a star removal takes out of an image `width` × `height`
    /// with these header cards:
    ///
    /// - the stars given, or else the star catalogue's over the TAN plate
    ///   solution in `cards`: every star within the field's half diagonal,
    ///   and a twentieth more, that falls on the image or within a comet
    ///   track's reach of it, as the models were trained with, from the
    ///   catalogue given or else the installed one listing the most stars,
    ///   with a [`StarlessNote::ShallowCatalogue`] when it stops short of
    ///   the depth they were trained with;
    /// - the object catalogue's galaxies over the solution;
    /// - a comet stack's track, from `sources` or from the cards
    ///   [`COMET_CARDS`] lists.
    ///
    /// An image with no solution and no stars given is run on its detector's
    /// stars, with a [`StarlessNote::Unsolved`]; a comet stack has no such
    /// fallback, since its stars trailed.
    pub fn find(
        cards: &[(String, HeaderValue)],
        width: usize,
        height: usize,
        sources: &StarlessSources<'_>,
    ) -> Result<Self, FileError> {
        let wcs = plate_solution(cards);
        let track = comet_track(cards, sources)?;
        let mut notes = Vec::new();
        let stars = match (sources.stars, &wcs) {
            (Some(stars), _) => stars.to_vec(),
            (None, Some(wcs)) => {
                let stars = catalogue_stars(
                    wcs,
                    width,
                    height,
                    track.map_or(0.0, |track| track.reach()),
                    sources.star_data,
                )?;
                if let Some(faintest) = shallow(&stars) {
                    notes.push(StarlessNote::ShallowCatalogue { faintest });
                }
                stars
            }
            (None, None) if track.is_some() => return Err(FileError::UnsolvedComet),
            (None, None) => {
                notes.push(StarlessNote::Unsolved);
                Vec::new()
            }
        };
        let galaxies = match &wcs {
            Some(wcs) => galaxies_over(wcs, width, height, sources.objects, &mut notes),
            None => Vec::new(),
        };
        Ok(Self {
            stars,
            galaxies,
            track,
            notes,
        })
    }
}

impl RestorationImage {
    /// [`StarlessInputs::find`] for this image, from the headers it was
    /// read with. A crop keeps no headers, so it is run on its detector's
    /// stars unless `sources` gives them.
    pub fn starless_inputs(
        &self,
        sources: &StarlessSources<'_>,
    ) -> Result<StarlessInputs, FileError> {
        StarlessInputs::find(
            self.headers().unwrap_or_default(),
            self.width(),
            self.height(),
            sources,
        )
    }
}

/// The TAN plate solution in `cards`, if they hold one.
fn plate_solution(cards: &[(String, HeaderValue)]) -> Option<seiza::Wcs> {
    let card = |key: &str| {
        cards
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    };
    seiza::Wcs::from_fits_values(
        |key| card(key).and_then(HeaderValue::as_f64),
        |key| card(key).and_then(|value| value.as_str().map(str::to_owned)),
    )
}

/// A place in an image's pixels, x then y.
type Point = (f64, f64);

/// The nucleus and path a comet stack's cards give, when it has all of them.
fn stacked_comet(cards: &[(String, HeaderValue)]) -> Option<(Point, [Point; 2])> {
    let mut values = [0.0; 6];
    for (value, name) in values.iter_mut().zip(COMET_CARDS) {
        *value = cards
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))?
            .1
            .as_f64()?;
    }
    Some((
        (values[0], values[1]),
        [(values[2], values[3]), (values[4], values[5])],
    ))
}

/// The track a comet stack's stars drew, from `sources` or the stack's
/// cards; `None` for a stack with neither.
fn comet_track(
    cards: &[(String, HeaderValue)],
    sources: &StarlessSources<'_>,
) -> Result<Option<StarTrack>, FileError> {
    let stacked = stacked_comet(cards);
    let nucleus = sources.nucleus.or(stacked.map(|(nucleus, _)| nucleus));
    let path = sources.comet_path.or(stacked.map(|(_, path)| path));
    match (nucleus, path) {
        (Some(nucleus), Some(path)) => Ok(Some(StarTrack::of_comet(nucleus, path))),
        (None, None) => Ok(None),
        (None, Some(_)) => Err(FileError::CometNucleus),
        (Some(_), None) => Err(FileError::CometPath),
    }
}

/// The star catalogue's stars over an image of `width` × `height` that
/// `wcs` solves, within `margin` pixels of it.
fn catalogue_stars(
    wcs: &seiza::Wcs,
    width: usize,
    height: usize,
    margin: f64,
    data: Option<&Path>,
) -> Result<Vec<CatalogueStar>, FileError> {
    use seiza::catalog::{StarCatalog, TileCatalog};

    let data = seiza::data_paths::deepest_star_data(data).map_err(FileError::NoStarCatalog)?;
    let catalog = TileCatalog::open(&data).map_err(|source| FileError::StarCatalog {
        path: data.clone(),
        source,
    })?;
    let middle = ((width as f64 - 1.0) / 2.0, (height as f64 - 1.0) / 2.0);
    let (ra, dec) = wcs.pixel_to_world(middle.0, middle.1);
    let radius = (0.5 * (width as f64).hypot(height as f64) * 1.05 + margin * 2.0_f64.sqrt())
        * wcs.scale_arcsec_per_px()
        / 3600.0;
    Ok(catalog
        .cone_search(ra, dec, radius, MOST_CATALOGUE_STARS)
        .into_iter()
        .filter_map(|star| {
            let (x, y) = wcs.world_to_pixel(star.ra, star.dec)?;
            (x >= -margin
                && y >= -margin
                && x < width as f64 + margin
                && y < height as f64 + margin)
                .then_some(CatalogueStar {
                    x,
                    y,
                    magnitude: f64::from(star.mag),
                })
        })
        .collect())
}

/// The faintest of a catalogue's `stars` over an image when the list is
/// long enough to judge and stops short of [`SHALLOW_FAINTEST`].
fn shallow(stars: &[CatalogueStar]) -> Option<f64> {
    if stars.len() < SHALLOW_LIST_LEAST {
        return None;
    }
    let faintest = stars
        .iter()
        .map(|star| star.magnitude)
        .fold(f64::NEG_INFINITY, f64::max);
    (faintest < SHALLOW_FAINTEST).then_some(faintest)
}

/// The object catalogue's galaxies over an image of `width` × `height` that
/// `wcs` solves, as ellipses in its pixels; none, with a note, when the
/// catalogue cannot be read.
fn galaxies_over(
    wcs: &seiza::Wcs,
    width: usize,
    height: usize,
    objects: Option<&Path>,
    notes: &mut Vec<StarlessNote>,
) -> Vec<GalaxyEllipse> {
    let dimensions = (
        u32::try_from(width).unwrap_or(u32::MAX),
        u32::try_from(height).unwrap_or(u32::MAX),
    );
    let found = seiza::field_objects::field_objects(objects, wcs, dimensions, None);
    if let Some(error) = found.object_catalog_error {
        notes.push(StarlessNote::NoObjectCatalog(error));
    }
    found
        .objects
        .iter()
        .filter(|object| object.kind == "galaxy")
        .map(|object| GalaxyEllipse {
            x: object.x,
            y: object.y,
            semi_major: object.semi_major_px,
            semi_minor: object.semi_minor_px,
            angle_deg: object.angle_deg.unwrap_or(0.0),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use seiza::catalog::TileSetBuilder;
    use seiza::objects::{ObjectCatalog, ObjectKind, ObjectMetadata, SkyObject};

    const WIDTH: usize = 100;
    const HEIGHT: usize = 80;
    /// The image's middle, at RA 150°, Dec 20°.
    const MIDDLE: (f64, f64) = (49.5, 39.5);
    const ARCSEC: f64 = 1.0 / 3600.0;

    fn card(name: &str, value: HeaderValue) -> (String, HeaderValue) {
        (name.to_string(), value)
    }

    /// A TAN solution of 1″ pixels, north up and east left, centred on the
    /// image's middle.
    fn solved() -> Vec<(String, HeaderValue)> {
        vec![
            card("CTYPE1", HeaderValue::String("RA---TAN".into())),
            card("CTYPE2", HeaderValue::String("DEC--TAN".into())),
            card("CRVAL1", HeaderValue::Float(150.0)),
            card("CRVAL2", HeaderValue::Float(20.0)),
            card("CRPIX1", HeaderValue::Float(MIDDLE.0 + 1.0)),
            card("CRPIX2", HeaderValue::Float(MIDDLE.1 + 1.0)),
            card("CD1_1", HeaderValue::Float(-ARCSEC)),
            card("CD1_2", HeaderValue::Float(0.0)),
            card("CD2_1", HeaderValue::Float(0.0)),
            card("CD2_2", HeaderValue::Float(ARCSEC)),
        ]
    }

    fn comet_cards(nucleus: (f64, f64), path: [(f64, f64); 2]) -> Vec<(String, HeaderValue)> {
        let values = [
            nucleus.0, nucleus.1, path[0].0, path[0].1, path[1].0, path[1].1,
        ];
        COMET_CARDS
            .iter()
            .zip(values)
            .map(|(name, value)| card(name, HeaderValue::Float(value)))
            .collect()
    }

    /// A star catalogue with a star at the middle, one 60 px east of it,
    /// past the image's edge, and one a degree north, far off it; and an
    /// object catalogue with a galaxy 2′ across at the middle.
    fn catalogues(dir: &Path) -> (std::path::PathBuf, std::path::PathBuf) {
        let stars = dir.join("stars.bin");
        let mut builder = TileSetBuilder::new(45, 2016.0, "test");
        builder.add(150.0, 20.0, 9.0);
        builder.add(
            150.0 + 60.0 * ARCSEC / 20.0_f64.to_radians().cos(),
            20.0,
            11.0,
        );
        builder.add(150.0, 21.0, 10.0);
        builder.write_to(&stars).unwrap();
        let objects = dir.join("objects");
        std::fs::create_dir(&objects).unwrap();
        ObjectCatalog::new(vec![SkyObject {
            kind: ObjectKind::Galaxy,
            ra: 150.0,
            dec: 20.0,
            mag: Some(12.0),
            major_arcmin: Some(2.0),
            minor_arcmin: Some(1.0),
            position_angle_deg: Some(0.0),
            name: "Test Galaxy".into(),
            common_name: String::new(),
            metadata: ObjectMetadata {
                id: "test:galaxy".into(),
                source: "test".into(),
                aliases: Vec::new(),
                parent_ids: Vec::new(),
                alternate_ids: Vec::new(),
                alternate_sources: Vec::new(),
            },
        }])
        .write_to(&objects.join("objects.bin"))
        .unwrap();
        (stars, objects)
    }

    #[test]
    fn a_solved_image_takes_the_catalogues_stars_on_it_and_its_galaxies() {
        let dir = tempfile::tempdir().unwrap();
        let (stars, objects) = catalogues(dir.path());
        let sources = StarlessSources {
            star_data: Some(&stars),
            objects: Some(&objects),
            ..Default::default()
        };
        let found = StarlessInputs::find(&solved(), WIDTH, HEIGHT, &sources).unwrap();
        assert_eq!(found.stars.len(), 1, "{:?}", found.stars);
        let star = found.stars[0];
        assert!((star.x - MIDDLE.0).abs() < 0.01 && (star.y - MIDDLE.1).abs() < 0.01);
        assert_eq!(star.magnitude, 9.0);
        assert_eq!(found.galaxies.len(), 1, "{:?}", found.galaxies);
        let galaxy = found.galaxies[0];
        assert!((galaxy.x - MIDDLE.0).abs() < 0.01 && (galaxy.y - MIDDLE.1).abs() < 0.01);
        assert!((galaxy.semi_major - 60.0).abs() < 0.5, "{galaxy:?}");
        assert_eq!(found.track, None);
        assert!(found.notes.is_empty(), "{:?}", found.notes);
    }

    /// A star catalogue of 60 stars of G 12 on the image, in a row along
    /// its middle, and `faint` more of G 17 in a row below them.
    fn crowded(dir: &Path, faint: usize) -> std::path::PathBuf {
        let path = dir.join(format!("crowded-{faint}.bin"));
        let mut builder = TileSetBuilder::new(45, 2016.0, "test");
        let east = |px: f64| 150.0 + px * ARCSEC / 20.0_f64.to_radians().cos();
        for star in 0..60 {
            builder.add(east(star as f64 - 30.0), 20.0, 12.0);
        }
        for star in 0..faint {
            builder.add(east(star as f64 - 30.0), 20.0 - 10.0 * ARCSEC, 17.0);
        }
        builder.write_to(&path).unwrap();
        path
    }

    #[test]
    fn a_shallow_catalogue_is_noted() {
        let dir = tempfile::tempdir().unwrap();
        let shallow = crowded(dir.path(), 0);
        let sources = StarlessSources {
            star_data: Some(&shallow),
            objects: Some(dir.path()),
            ..Default::default()
        };
        let found = StarlessInputs::find(&solved(), WIDTH, HEIGHT, &sources).unwrap();
        assert_eq!(found.stars.len(), 60);
        assert!(
            found
                .notes
                .contains(&StarlessNote::ShallowCatalogue { faintest: 12.0 }),
            "{:?}",
            found.notes
        );
        assert!(found.notes[0].to_string().contains("only to G 12.0"));

        // The same stars with fainter ones below them are as deep as the
        // models were trained with.
        let deep = crowded(dir.path(), 5);
        let sources = StarlessSources {
            star_data: Some(&deep),
            ..sources
        };
        let found = StarlessInputs::find(&solved(), WIDTH, HEIGHT, &sources).unwrap();
        assert_eq!(found.stars.len(), 65);
        assert!(
            !found
                .notes
                .iter()
                .any(|note| matches!(note, StarlessNote::ShallowCatalogue { .. })),
            "{:?}",
            found.notes
        );
    }

    #[test]
    fn a_comet_stack_takes_the_stars_whose_tracks_cross_it() {
        let dir = tempfile::tempdir().unwrap();
        let (stars, objects) = catalogues(dir.path());
        let mut cards = solved();
        // The nucleus moved 15 px each way along x: stars trail 15 px.
        cards.extend(comet_cards((40.0, 40.0), [(25.0, 40.0), (55.0, 40.0)]));
        let sources = StarlessSources {
            star_data: Some(&stars),
            objects: Some(&objects),
            ..Default::default()
        };
        let found = StarlessInputs::find(&cards, WIDTH, HEIGHT, &sources).unwrap();
        let track = found.track.unwrap();
        assert_eq!(track.ends, [(-15.0, 0.0), (15.0, 0.0)]);
        // The star 60 px east lies 10.5 px past the edge, within the track's
        // reach; the one a degree north does not.
        assert_eq!(found.stars.len(), 2, "{:?}", found.stars);

        // A nucleus given in place of the cards' keeps their path.
        let moved = StarlessSources {
            nucleus: Some((45.0, 40.0)),
            ..sources
        };
        let found = StarlessInputs::find(&cards, WIDTH, HEIGHT, &moved).unwrap();
        assert_eq!(found.track.unwrap().ends, [(-20.0, 0.0), (10.0, 0.0)]);
    }

    #[test]
    fn an_unsolved_image_runs_on_its_detectors_stars_with_a_note() {
        let found = StarlessInputs::find(&[], WIDTH, HEIGHT, &StarlessSources::default()).unwrap();
        assert!(found.stars.is_empty() && found.galaxies.is_empty());
        assert_eq!(found.notes, vec![StarlessNote::Unsolved]);

        let given = [CatalogueStar {
            x: 10.0,
            y: 12.0,
            magnitude: 8.0,
        }];
        let sources = StarlessSources {
            stars: Some(&given),
            ..Default::default()
        };
        let found = StarlessInputs::find(&[], WIDTH, HEIGHT, &sources).unwrap();
        assert_eq!(found.stars, given);
        assert!(found.notes.is_empty());
    }

    #[test]
    fn a_comet_needs_a_solution_or_its_stars_and_its_whole_track() {
        let cards = comet_cards((40.0, 40.0), [(25.0, 40.0), (55.0, 40.0)]);
        let none = StarlessSources::default();
        assert!(matches!(
            StarlessInputs::find(&cards, WIDTH, HEIGHT, &none),
            Err(FileError::UnsolvedComet)
        ));
        let nucleus_only = StarlessSources {
            nucleus: Some((1.0, 2.0)),
            ..Default::default()
        };
        assert!(matches!(
            StarlessInputs::find(&[], WIDTH, HEIGHT, &nucleus_only),
            Err(FileError::CometPath)
        ));
        let path_only = StarlessSources {
            comet_path: Some([(0.0, 0.0), (1.0, 1.0)]),
            ..Default::default()
        };
        assert!(matches!(
            StarlessInputs::find(&[], WIDTH, HEIGHT, &path_only),
            Err(FileError::CometNucleus)
        ));
    }

    #[test]
    fn a_missing_star_catalogue_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let sources = StarlessSources {
            star_data: Some(&dir.path().join("none.bin")),
            ..Default::default()
        };
        assert!(matches!(
            StarlessInputs::find(&solved(), WIDTH, HEIGHT, &sources),
            Err(FileError::NoStarCatalog(_) | FileError::StarCatalog { .. })
        ));
    }
}
