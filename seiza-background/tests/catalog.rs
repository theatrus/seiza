#![cfg(feature = "catalog")]

use seiza::{
    Sip, Wcs,
    objects::{
        GeometryData, GeometryQuality, GeometryRole, ObjectCatalog, ObjectCatalogData,
        ObjectContour, ObjectGeometry, ObjectKind, ObjectMetadata, SkyObject,
    },
};
use seiza_background::{
    BackgroundConfig, ModelConfig,
    catalog::{CatalogMaskOptions, Error, background_catalog_mask},
    fit_background_against_reference,
};

fn field() -> Wcs {
    Wcs::from_center_scale_rotation((359.98, 65.), (80., 50.), 6., 0., false)
}

fn nebula(name: &str, (ra, dec): (f64, f64)) -> SkyObject {
    SkyObject {
        kind: ObjectKind::Nebula,
        ra,
        dec,
        mag: None,
        major_arcmin: Some(4.0),
        minor_arcmin: Some(1.0),
        position_angle_deg: Some(90.0),
        name: name.to_owned(),
        common_name: String::new(),
        metadata: ObjectMetadata {
            id: format!("test:{name}"),
            ..Default::default()
        },
    }
}

fn select(name: &str) -> CatalogMaskOptions {
    CatalogMaskOptions {
        names: vec![name.into()],
        padding: 0,
    }
}

fn outlined(obj: SkyObject, contours: Vec<ObjectContour>) -> ObjectCatalog {
    let source_record_id = obj.metadata.id.clone();
    let mut data = ObjectCatalogData::from_objects(vec![obj]);
    data.details[0].geometries.push(ObjectGeometry {
        id: "outline".into(),
        source_record_id,
        role: GeometryRole::BrightnessLevel,
        quality: GeometryQuality::Catalog,
        method: String::new(),
        evidence: String::new(),
        data: GeometryData::OutlineSet {
            level: None,
            contours,
        },
    });
    ObjectCatalog::from_data(data).unwrap()
}

#[test]
fn the_position_angle_is_on_the_sky_and_missing_angles_use_a_bounding_circle() {
    for (rotation, flipped) in [(0., false), (90., true), (37., false), (141., true)] {
        let wcs = Wcs::from_center_scale_rotation((359.98, 65.), (80., 50.), 6., rotation, flipped);
        let mut obj = nebula("cloud", wcs.crval);
        let mask = |obj| {
            background_catalog_mask(
                &ObjectCatalog::new(vec![obj]),
                &wcs,
                161,
                101,
                &select("cloud"),
            )
            .unwrap()
        };
        let along = |dx, dy| {
            let (ra, dec) = field().pixel_to_world(80. + dx, 50. + dy);
            let (x, y) = wcs.world_to_pixel(ra, dec).unwrap();
            y.round() as usize * 161 + x.round() as usize
        };
        let ellipse = mask(obj.clone());
        assert!(ellipse.mask[along(17., 0.)]);
        assert!(!ellipse.mask[along(0., 10.)]);
        assert!((290..340).contains(&ellipse.info.pixels));
        obj.position_angle_deg = None;
        let circle = mask(obj);
        assert!(circle.mask[along(0., 17.)]);
        assert!(!circle.mask[along(0., 22.)]);
    }
}

#[test]
fn use_disjoint_closed_contours_instead_of_the_enclosing_extent() {
    let mut wcs = field();
    wcs.sip = Some(Sip {
        order: 2,
        a: vec![0., 0., 0.001],
        b: vec![0., 0., 0.],
        ..Default::default()
    });
    let contour = |left: f64, closed| ObjectContour {
        closed,
        vertices: [
            (left, 35.5),
            (left + 10., 35.5),
            (left + 10., 45.5),
            (left, 45.5),
            (left, 35.5),
        ]
        .map(|(x, y)| wcs.pixel_to_world(x, y))
        .to_vec(),
    };
    let mut obj = nebula("complex", wcs.crval);
    obj.major_arcmin = Some(120.);
    let catalog = outlined(
        obj,
        vec![
            contour(-3.5, true),
            contour(115.5, true),
            contour(75.5, false),
        ],
    );
    let opts = CatalogMaskOptions {
        padding: 2,
        ..Default::default()
    };
    let mask = background_catalog_mask(&catalog, &wcs, 161, 101, &opts).unwrap();
    assert_eq!(mask.info.outlines, ["test:complex"]);
    assert!(mask.info.extents.is_empty() && mask.info.oversized.is_empty());
    assert_eq!(mask.info.pixels, (9 + 14) * 14);
    for (i, &bit) in mask.mask.iter().enumerate() {
        let (x, y) = (i % 161, i / 161);
        assert_eq!(
            bit,
            (34..48).contains(&y) && (x < 9 || (114..128).contains(&x))
        );
    }
}

#[test]
fn auto_measures_the_union_of_clipped_outlines_and_skips_field_sized_complexes() {
    let wcs = field();
    let contour = |right| ObjectContour {
        closed: true,
        vertices: [(-90.5, -10.5), (right, -10.5), (right, 59.5), (-90.5, 59.5)]
            .map(|(x, y)| wcs.pixel_to_world(x, y))
            .to_vec(),
    };
    let catalog = |right| {
        outlined(
            nebula("cloud", wcs.crval),
            vec![contour(59.5), contour(right)],
        )
    };
    let run = |right, options| {
        background_catalog_mask(&catalog(right), &wcs, 161, 101, &options).unwrap()
    };
    let small = run(61.5, CatalogMaskOptions::default());
    assert_eq!(small.info.pixels, 62 * 60);
    assert_eq!(small.info.outlines, ["test:cloud"]);
    let large = run(119.5, CatalogMaskOptions::default());
    assert_eq!(large.info.oversized, ["test:cloud"]);
    assert_eq!(large.info.pixels, 0);
    let named = run(119.5, select("cloud"));
    assert_eq!(named.info.pixels, 120 * 60);
    assert_eq!(named.info.outlines, ["test:cloud"]);
}

#[test]
fn auto_includes_off_frame_extents_and_names_override_the_size_cut() {
    let wcs = field();
    let mut giant = nebula("wide", wcs.crval);
    giant.major_arcmin = Some(8.);
    giant.metadata.aliases.push("wide cloud".into());
    let mut edge = nebula("rim", wcs.pixel_to_world(-10., 25.));
    edge.major_arcmin = Some(2.4);
    let mut star = nebula("star", wcs.crval);
    star.kind = ObjectKind::Star;
    let catalog = ObjectCatalog::new(vec![giant, edge, star]);
    let auto = background_catalog_mask(&catalog, &wcs, 161, 101, &Default::default()).unwrap();
    assert_eq!(auto.info.oversized, ["test:wide"]);
    assert_eq!(auto.info.extents, ["test:rim"]);
    assert!(auto.mask[25 * 161]);
    assert!(!auto.mask[50 * 161 + 80]);
    let mut names = select("Wide cloud");
    names.names.push("test:wide".into());
    let named = background_catalog_mask(&catalog, &wcs, 161, 101, &names).unwrap();
    assert_eq!(named.info.extents, ["test:wide"]);
    assert!(!named.mask[25 * 161]);
    assert!(named.mask[50 * 161 + 115]);
}

#[test]
fn an_explicit_request_never_silently_loses_protection() {
    let wcs = field();
    let mut first = nebula("one", wcs.crval);
    first.common_name = "ambiguous".into();
    let mut other = nebula("two", wcs.pixel_to_world(300., 200.));
    other.common_name = first.common_name.clone();
    let mut point = nebula("tiny", wcs.crval);
    point.major_arcmin = None;
    let catalog = ObjectCatalog::new(vec![first, other, point]);
    let run = |name| background_catalog_mask(&catalog, &wcs, 161, 101, &select(name));
    assert!(matches!(run("absent"), Err(Error::Unknown(_))));
    assert!(matches!(run("ambiguous"), Err(Error::Ambiguous(_))));
    assert!(matches!(run("two"), Err(Error::Outside(_))));
    assert!(matches!(run("tiny"), Err(Error::NoExtent(_))));
    assert!(matches!(
        background_catalog_mask(&catalog, &wcs, 0, 2, &select("one")),
        Err(Error::Dimensions)
    ));
    let mut invalid = wcs;
    invalid.cd = [[0.; 2]; 2];
    assert!(matches!(
        background_catalog_mask(&catalog, &invalid, 161, 101, &select("one")),
        Err(Error::InvalidWcs)
    ));
}

#[test]
fn a_catalog_exclusion_keeps_a_cloud_that_the_survey_lacks() {
    let (width, height) = (768, 512);
    let wcs = Wcs::from_center_scale_rotation((0., 0.), (384., 256.), 1., 0., false);
    let mut cloud = nebula("missing", wcs.crval);
    cloud.minor_arcmin = None;
    let catalog = ObjectCatalog::new(vec![cloud]);
    let mask = background_catalog_mask(&catalog, &wcs, width, height, &select("missing")).unwrap();
    let mut target = Vec::new();
    let mut reference = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let (u, v) = (x as f32 - 384., y as f32 - 256.);
            let shared = 0.12 + 0.008 * (u * 0.048).sin() * (v * 0.052).cos();
            let signal = 0.02 * (-0.5 * (u * u + v * v) / 1600.).exp();
            reference.push(shared);
            target.push(shared + signal + 0.0001 * u);
        }
    }
    let config = BackgroundConfig {
        model: ModelConfig::Wavelet {
            scale: 0.125,
            smoothness: 0.5,
            reference_scale: None,
        },
        ..Default::default()
    };
    let contrast = |mask: Option<&[bool]>| {
        let fit =
            fit_background_against_reference(&target, &reference, width, height, 1, mask, &config)
                .unwrap();
        let image = fit
            .correct(&target, seiza_background::CorrectionMode::Subtract)
            .unwrap();
        let at = |x: usize| image[256 * width + x] - reference[256 * width + x];
        (at(384) - at(64)) / 0.02
    };
    assert!(contrast(None) < 0.4);
    assert!((0.97..1.03).contains(&contrast(Some(&mask.mask))));
}
