use seiza::{
    Wcs,
    minor_bodies::{MinorBody, MinorBodyCatalog, MinorBodyKind},
};
use seiza_science::transients::{Error, Frame, Kind, Options, detect_frame, flag_transients};

const JD: f64 = 2460100.5;

#[test]
fn dithered_images_recover_motion_and_new_fixed_source() {
    let mut frames = Vec::new();
    for i in 0usize..6 {
        let mut pixels = vec![0_f32; 128 * 128];
        let offset = i % 3;
        let wcs = Wcs::from_center_scale_rotation(
            (359.999, 70.),
            (64. + offset as f64, 64.),
            1.,
            0.,
            true,
        );
        let mut paint = |x: usize, y: usize| {
            for a in x - 1..=x + 1 {
                for b in y - 1..=y + 1 {
                    pixels[b * 128 + a + offset] = 100.;
                }
            }
        };
        paint(24, 20);
        paint(80, 24);
        if i != 2 {
            paint(54 + i * 4, 90 - i * 2);
        }
        if i == 1 {
            paint(50, 50);
        }
        frames.push(detect_frame(&pixels, (128, 128), &wcs, JD + i as f64 / 96., 4.).unwrap());
    }
    let reference = [
        Wcs::from_center_scale_rotation((359.999, 70.), (64., 64.), 1., 0., true)
            .pixel_to_world(24., 20.),
    ];
    let options = Options::default();
    let flags = flag_transients(&frames, Some(&reference), None, &options).unwrap();
    assert_eq!(flags.len(), 2, "{flags:?}");
    let fixed = &flags[0];
    assert_eq!(fixed.kind, Kind::Stationary);
    assert_eq!(fixed.hits.len(), 6);
    let mover = &flags[1];
    assert_eq!(mover.kind, Kind::Moving);
    assert!(mover.matches.is_none());
    assert_eq!(
        mover.hits.iter().map(|p| p.0).collect::<Vec<_>>(),
        [0, 1, 3, 4, 5]
    );
    assert!(
        (mover.east - 16.).abs() < 0.02 && (mover.north - 8.).abs() < 0.02,
        "{mover:?}"
    );
    assert!((mover.speed - 16_f64.hypot(8.)).abs() < 0.02);
    assert!((mover.pa.unwrap() - 63.435).abs() < 0.1);
    assert_eq!(fixed.pa, None);
    assert!(mover.rms < 0.01);
    assert_eq!(
        flag_transients(&frames, None, None, &options)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn orbital_matches_require_the_whole_path_and_do_not_hide_unknowns() {
    for kind in [MinorBodyKind::Asteroid, MinorBodyKind::Comet] {
        let body = MinorBody {
            kind,
            name: "test".into(),
            epoch_jd: JD - 100.,
            q_or_a: 2.5,
            eccentricity: 0.2,
            inclination_deg: 12.,
            node_deg: 45.,
            arg_perihelion_deg: 110.,
            mean_anomaly_deg: 30.,
            h_mag: 10.,
            slope: 0.15,
        };
        let frames = [0., 0.2, 0.55, 1., 1.5]
            .into_iter()
            .map(|hour| {
                let jd = JD + hour / 24.;
                let (ra, dec, ..) = MinorBodyCatalog::position_at(&body, jd).unwrap();
                Frame {
                    jd,
                    sources: vec![(ra, dec), (ra + 0.02, dec + hour / 100.)],
                }
            })
            .collect::<Vec<_>>();
        let catalog = MinorBodyCatalog::new(vec![body]);
        let flags = flag_transients(&frames, None, Some(&catalog), &Options::default()).unwrap();
        assert_eq!(flags.len(), 2, "{flags:?}");
        let matches = flags[0].matches.as_ref().unwrap();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].comet, kind == MinorBodyKind::Comet);
        assert!(flags[1].matches.as_ref().unwrap().is_empty());
    }
}

#[test]
fn duplicates_and_bad_coordinates_do_not_vote() {
    let f = Frame {
        jd: JD,
        sources: vec![(0., 1.)],
    };
    let run = |frames: &[Frame]| flag_transients(frames, None, None, &Options::default());
    assert!(matches!(run(&[f.clone(), f]), Err(Error::Time(1))));
    assert!(matches!(
        run(&[Frame {
            jd: JD,
            sources: vec![(0., 91.)]
        }]),
        Err(Error::Field)
    ));
    assert!(run(&[]).unwrap().is_empty());
}

#[test]
fn planted_mover_in_a_night_of_jitter_and_intermittent_sources() {
    let mut state = 12345u64;
    let mut sample = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as f64 / u32::MAX as f64
    };
    let stars = (0..1000)
        .map(|_| (50. + sample(), 10. + sample()))
        .collect::<Vec<_>>();
    let frames = (0..60)
        .map(|i| {
            let t = i as f64 / 12.;
            let mut sources = Vec::new();
            for &(ra, dec) in &stars {
                if sample() > 0.1 {
                    sources.push((
                        ra + (sample() - 0.5) / 7200.,
                        dec + (sample() - 0.5) / 7200.,
                    ));
                }
            }
            for _ in 0..5 {
                sources.push((50. + sample(), 10. + sample()));
            }
            sources.push((50.5 + t / 100., 10.5 - t / 200.));
            Frame {
                jd: JD + t / 24.,
                sources,
            }
        })
        .collect::<Vec<_>>();
    let flags = flag_transients(&frames, None, None, &Options::default()).unwrap();
    assert_eq!(flags.len(), 1, "{flags:?}");
    assert!(flags[0].hits.len() >= 58);
    assert!((flags[0].east - 35.4).abs() < 0.1);
    assert!((flags[0].north + 18.).abs() < 0.1);
}
