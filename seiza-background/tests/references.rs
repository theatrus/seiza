use seiza_background::{Error, combine_background_references};

#[test]
fn a_chain_of_panels_retains_the_sky_including_its_slope_and_colour() {
    let (w, h) = (220, 60);
    let sky = |x: usize, y: usize| {
        let value = x as f32 * 0.003 - y as f32 * 0.004;
        [value, 2.0 * value, 0.8 * value]
    };
    let origins = [[0.1, 0.3, 0.0], [-0.1, 0.2, 0.1], [0.0, -0.5, -0.1]];
    let panel = |i: usize| {
        let mut data = vec![f32::NAN; w * h * 3];
        for y in 0..h {
            for x in i * 60..i * 60 + 100 {
                let rgb = sky(x, y);
                for ch in 0..3 {
                    data[(y * w + x) * 3 + ch] = rgb[ch] + origins[i][ch];
                }
            }
        }
        data
    };
    let (mut a, b, mut c) = (panel(0), panel(1), panel(2));
    a[0] = f32::INFINITY;
    // Rare outliers in two different overlaps must not bias the fit.
    a[85 * 3] = 200.;
    c[140 * 3 + 1] = 600.;
    let result = combine_background_references(&[&a, &c, &b], w, h, 3).unwrap();
    for (got, idx) in result.offsets.iter().zip([0, 2, 1]) {
        for (offset, level) in got.iter().zip(origins[idx]) {
            assert!((offset + f64::from(level)).abs() < 1e-6);
        }
    }
    assert!(result.data[..3].iter().all(|v| v.is_nan()));
    for y in 1..h {
        for x in 0..w {
            let rgb = sky(x, y);
            for (ch, expected) in rgb.into_iter().enumerate() {
                assert!((result.data[(y * w + x) * 3 + ch] - expected).abs() < 1e-6);
            }
        }
    }
    assert!(matches!(
        combine_background_references(&[&a, &c], w, h, 3),
        Err(Error::DisconnectedReference { index: 1 })
    ));
}

#[test]
fn tapers_at_internal_edges_even_where_the_seam_reaches_the_border() {
    let (w, h) = (180, 160);
    let mut left = vec![0.; w * h];
    let mut right = vec![0.; w * h];
    for y in 0..h {
        left[y * w + 120..(y + 1) * w].fill(f32::NAN);
        right[y * w..y * w + 60].fill(f32::NAN);
    }
    // One row has different signal, independent of the common pedestal.
    right[60..120].fill(1.);
    let model = combine_background_references(&[&left, &right], w, h, 1).unwrap();
    assert_eq!(model.offsets, vec![vec![0.], vec![0.]]);
    assert!(model.data[60] > 0. && model.data[60] < 0.05);
    assert_eq!(model.data[90], 0.5);
    assert!(model.data[119] > 0.95 && model.data[119] < 1.);
    assert!(model.data[60..120].windows(2).all(|p| p[0] <= p[1]));
    assert!(matches!(
        combine_background_references(&[], w, h, 1),
        Err(Error::InvalidImage(_))
    ));
    assert!(matches!(
        combine_background_references(&[&left, &right[..20]], w, h, 1),
        Err(Error::InvalidImage(_))
    ));
}

#[test]
fn even_a_narrow_overlap_is_measured_on_the_common_footprint() {
    // Over 2^18 pixels, a regular subsample can miss all sixteen matches.
    let (w, h) = (1024, 700);
    let mut left = vec![f32::NAN; w * h];
    let mut right = vec![f32::NAN; w * h];
    for y in (3..35).step_by(2) {
        left[y * w + 401] = 0.25;
        right[y * w + 401] = 0.75;
    }
    let joined = combine_background_references(&[&left, &right], w, h, 1).unwrap();
    assert_eq!(joined.offsets, [[0.25], [-0.25]]);
    assert_eq!(joined.data[3 * w + 401], 0.5);
    right[3 * w + 401] = f32::NAN;
    assert!(matches!(
        combine_background_references(&[&left, &right], w, h, 1),
        Err(Error::DisconnectedReference { index: 1 })
    ));
}
