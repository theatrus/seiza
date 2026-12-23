use super::*;
use seiza_fits::F32ImageData;
use std::collections::BTreeMap;
use std::f64::consts::PI;

const W: usize = 54;
const H: usize = 96;

/// SplitMix64: test data must not depend on a library's generator.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1 << 24) as f32
    }

    /// A whole number from `-reach` to `reach`.
    fn noise(&mut self, reach: i32) -> f32 {
        (self.next() * (2 * reach + 1) as f32).floor() - reach as f32
    }
}

fn exposure(name: &str, field: Field, filter: &str) -> Exposure {
    let session = Session::of(Path::new(name), &[], Some(filter), &field);
    Exposure {
        index: 0,
        field: Some(field),
        problem: None,
        filter: Some(filter.into()),
        session,
    }
}

fn field_mut(exposure: &mut Exposure) -> &mut Field {
    exposure.field.as_mut().unwrap()
}

/// Judge exposures by name, whatever order they come in.
fn review(
    lights: impl IntoIterator<Item = (String, Exposure)>,
) -> BTreeMap<String, LightScreening> {
    let lights = lights.into_iter().collect::<BTreeMap<_, _>>();
    let names = lights.keys().cloned().collect::<Vec<_>>();
    let cancel = CancelSignal::new(|| false);
    let mut screener = Screener::default();
    for (index, light) in lights.into_values().enumerate() {
        screener.push(Exposure { index, ..light }, &cancel).unwrap();
    }
    let results = screener.finish(&cancel).unwrap();
    results.map(|(i, r)| (names[i].clone(), r)).collect()
}

fn review_one(field: Field) -> LightScreening {
    review([("a.fit".to_owned(), exposure("a.fit", field, "LP"))])
        .remove("a.fit")
        .unwrap()
}

fn shadow(result: &LightScreening) -> Option<ShadowKind> {
    match result.finding {
        Some(LightFinding::Obstruction { shadow }) => Some(shadow),
        _ => None,
    }
}

/// The name of the `index`th 30 s capture of a night that crosses midnight.
fn capture_of(index: i64, exposure: &str) -> String {
    let seconds = 23 * 3600 + 1800 + 30 * index;
    let (day, clock) = (18 + seconds.div_euclid(86_400), seconds.rem_euclid(86_400));
    format!(
        "Light_Test_{exposure}_LP_202612{day:02}-{:02}{:02}{:02}.fit",
        clock / 3600,
        clock / 60 % 60,
        clock % 60
    )
}

fn capture(index: i64) -> String {
    capture_of(index, "30.0s")
}

/// A flat sky with random stars. Fewer stars of one seed are the first of
/// more.
fn sample(count: usize, background: f32, seed: u64) -> Field {
    let mut random = Random(seed);
    Field {
        columns: W,
        rows: H,
        tile: 20,
        sky: vec![background; W * H],
        drops: vec![0.; W * H],
        peak: 0.,
        stars: (0..count)
            .map(|_| Star::at(random.next() * W as f32, random.next() * H as f32))
            .collect(),
        thin_trail: false,
        connected_shadow: false,
        normalized: Vec::new(),
        shadows: None,
        background,
    }
}

fn clear_field() -> Field {
    sample(80, 2000., 42)
}

fn binned(value: impl Fn(i32, i32) -> f32) -> Vec<f32> {
    (0..270 * 480)
        .map(|i| value(i % 270 / 5, i / 270 / 5))
        .collect()
}

/// A field whose tiles are level and whose finer bins hold `value`.
fn shaded(level: f32, value: impl Fn(i32, i32) -> f32) -> Field {
    Field::analyze(vec![level; W * H], W, H, 20, &binned(value), 270, 480)
}

fn with_stars(mut field: Field) -> Field {
    field.stars = sample(40, 2000., 42).stars;
    field
}

#[test]
fn an_extended_shadow_shows_in_any_direction() {
    for direction in 0..3 {
        let field = shaded(80., |x, y| {
            let offset = [x - 20, y - 30, x - y / 2][direction];
            if offset.abs() <= 1 { 72. } else { 80. }
        });
        assert!(field.connected_shadow);
        assert_eq!(field.peak, 0.);
        assert_eq!(shadow(&review_one(field)), Some(ShadowKind::Extended));
    }
}

#[test]
fn spots_and_one_sided_gradients_make_no_extended_shadow() {
    let spots = |x: i32, y: i32| {
        if (24..=26).contains(&x) && y % 16 < 9 {
            72.
        } else {
            80.
        }
    };
    let gradient = |x: i32, y: i32| (80 + x + y) as f32;
    let edge = |x: i32, _: i32| if x < 3 { 72. } else { 80. };
    for bins in [binned(spots), binned(gradient), binned(edge)] {
        assert!(!ShadowMap::measure(&bins, 270, 480).unwrap().connected);
    }
}

#[test]
fn a_branch_needs_aligned_segments() {
    for (shift, expected) in [(1, Some(ShadowKind::Branch)), (10, None)] {
        let field = shaded(100., |x, y| {
            let upper = (20..=28).contains(&y) && (x - 25).abs() <= 1;
            let lower = (33..=41).contains(&y) && (x - 25 - shift).abs() <= 1;
            if upper || lower { 94. } else { 100. }
        });
        assert!(!field.connected_shadow);
        assert_eq!(shadow(&review_one(field)), expected);
    }
}

#[test]
fn a_moving_shadow_needs_three_nearby_frames_and_drift_against_the_stars() {
    for (drift, sky_drift, filter, last, expected) in [
        (1, 0., "LP", 2, Some(ShadowKind::Moving)),
        (0, 0., "LP", 2, None),
        (1, 1., "LP", 2, None),
        (1, 0., "IR", 2, None),
        (1, 0., "LP", 20, None),
    ] {
        let lights = (0..3).map(|i| {
            let mut field = with_stars(shaded(100., |x, y| {
                let lane = (20..=49).contains(&y) && (x - 25 - drift * i).abs() <= 1;
                if lane { 98. } else { 100. }
            }));
            for star in &mut field.stars {
                star.x += i as f32 * sky_drift;
            }
            let name = capture(if i == 2 { last } else { i.into() });
            let light = exposure(&name, field, if i == 1 { filter } else { "LP" });
            (name, light)
        });
        for result in review(lights).values() {
            assert_eq!(shadow(result), expected);
        }
    }
}

#[test]
fn a_broad_shadow_needs_clear_sky_on_both_sides() {
    for (half_width, expected) in [
        (3, Some(ShadowKind::Broad)),
        (5, Some(ShadowKind::Broad)),
        (12, None),
    ] {
        let field = shaded(100., |x, _| {
            if (x - 25).abs() <= half_width {
                98.
            } else {
                100.
            }
        });
        assert_eq!(shadow(&review_one(field)), expected);
    }
}

/// The result of capture `index` of `count`, with fields made per capture.
fn review_run(
    count: i64,
    index: i64,
    light: impl Fn(i64) -> (Field, &'static str),
) -> LightScreening {
    let lights = (0..count).map(|i| {
        let (field, filter) = light(i);
        (capture(i), exposure(&capture(i), field, filter))
    });
    review(lights).remove(&capture(index)).unwrap()
}

#[test]
fn a_transient_edge_needs_nearby_support_and_clear_controls() {
    let clear = with_stars(shaded(100., |_, _| 100.));
    for side in 0..4 {
        let dark = with_stars(shaded(100., |x, y| {
            if [y, 95 - y, x, 53 - x][side] < 4 {
                97.
            } else {
                100.
            }
        }));
        let check = |affected: fn(i64) -> bool, filter: &'static str, index| {
            let result = review_run(12, index, |i| {
                let field = if affected(i) { &dark } else { &clear };
                (field.clone(), if i == 6 { filter } else { "LP" })
            });
            shadow(&result)
        };
        let pair = |i| i == 5 || i == 6;
        assert_eq!(check(pair, "LP", 5), Some(ShadowKind::Edge));
        assert_eq!(check(pair, "LP", 4), None);
        assert_eq!(check(pair, "IR", 5), None);
        assert_eq!(check(|i| i == 5, "LP", 5), None);
        assert_eq!(check(|_| true, "LP", 5), None);
    }
}

#[test]
fn the_edge_check_ignores_gradients_and_shaded_references() {
    let clear = with_stars(shaded(100., |_, _| 100.));
    let gradient = with_stars(shaded(100., |x, _| 92. + 0.3 * x as f32));
    let vignette = with_stars(shaded(100., |x, _| if x < 4 { 97. } else { 100. }));
    let shaded = with_stars(shaded(
        100.,
        |x, _| {
            if (8..=13).contains(&x) { 80. } else { 100. }
        },
    ));
    let check = |candidate: &Field, reference: &Field| {
        let result = review_run(12, 5, |i| {
            (if i < 4 { reference } else { candidate }.clone(), "LP")
        });
        shadow(&result) == Some(ShadowKind::Edge)
    };
    assert!(!check(&gradient, &clear));
    assert!(!check(&vignette, &shaded));
    assert!(check(&vignette, &clear));
}

#[test]
fn a_mosaic_edge_must_stay_dark_only_where_the_sky_overlaps() {
    for side in Side::ALL {
        let mut residual = vec![0.; W * H];
        let remains = |residual: &[f32]| registered::edge_remains(residual, W, H, side);
        assert!(!remains(&residual));
        for along in 0..side.length(W, H) {
            residual[side.tile(along, 2, W, H)] = 0.6;
        }
        assert!(remains(&residual));
        assert!(remains(&vec![f32::NAN; W * H]));
    }
}

#[test]
fn an_interrupted_curve_must_come_and_go_along_its_whole_length() {
    let clear = shaded(100., |_, _| 100.);
    for horizontal in [false, true] {
        let curve = |middle: i32| {
            shaded(100., |x, y| {
                let (along, across) = if horizontal { (x - 10, y) } else { (y - 10, x) };
                let segment = [-2..=5, 13..=19, 27..=34]
                    .iter()
                    .any(|s| s.contains(&along));
                let bow = f64::from(along * (32 - along)) / 64.;
                let mut center = 22 + bow.round_ties_even() as i32;
                if (13..=19).contains(&along) {
                    center += middle;
                }
                if segment && (across - center).abs() <= 1 {
                    98.
                } else {
                    100.
                }
            })
        };
        let check = |curve: &Field, count, filter| {
            let result = review_run(9, 0, |i| {
                let field = if i < count { curve } else { &clear };
                (field.clone(), if i == 1 { filter } else { "LP" })
            });
            shadow(&result)
        };
        let aligned = curve(0);
        assert_eq!(check(&aligned, 2, "LP"), Some(ShadowKind::Curved));
        assert_eq!(check(&aligned, 1, "LP"), None);
        assert_eq!(check(&aligned, 2, "IR"), None);
        assert_eq!(check(&aligned, 9, "LP"), None);
        assert_eq!(check(&curve(13), 2, "LP"), None);
    }
}

#[test]
fn a_registered_shadow_needs_local_coverage_and_must_be_transient() {
    for (shift, affected, expected) in [
        (0, 4, true),
        (14, 4, true),
        (14, 2, false),
        (14, 14, false),
        (40, 4, false),
    ] {
        let name = |i| capture_of(i, "10.0s");
        let lights = (0..14).map(|i| {
            let dx = if i < 4 { 0 } else { shift };
            let mut field = sample(40, 2000., 42);
            field.normalized = vec![1.; W * H];
            if i < affected {
                for y in 15..59 {
                    for x in 19..=21 {
                        field.normalized[y * W + x + dx] = 0.96;
                    }
                }
            }
            field.stars.retain(|s| s.x + (dx as f32) < W as f32);
            for star in &mut field.stars {
                star.x += dx as f32;
            }
            (name(i), exposure(&name(i), field, "LP"))
        });
        let results = review(lights);
        let expected = expected.then_some(ShadowKind::Registered);
        assert_eq!(shadow(&results[&name(1)]), expected);
        assert_eq!(shadow(&results[&name(13)]), None);
    }
}

const WIDE: usize = 1080;
const TALL: usize = 1920;

fn noisy(level: f32, reach: i32, seed: u64) -> Vec<f32> {
    let mut random = Random(seed);
    (0..WIDE * TALL)
        .map(|_| level + random.noise(reach))
        .collect()
}

#[test]
fn a_faint_shadow_needs_spatial_support_above_the_noise() {
    let mut pixels = noisy(80., 30, 831);
    let shade = |pixels: &mut [f32], rows: std::ops::Range<usize>| {
        for y in rows {
            for pixel in &mut pixels[y * WIDE + 100..y * WIDE + 160] {
                *pixel *= 0.75;
            }
        }
    };
    assert!(!Field::measure(&pixels, WIDE, TALL).dark_patch());
    shade(&mut pixels, 100..120);
    assert!(!Field::measure(&pixels, WIDE, TALL).dark_patch());
    shade(&mut pixels, 120..TALL);
    let field = Field::measure(&pixels, WIDE, TALL);
    assert!(field.dark_patch());
    assert!(!field.thin_trail);
}

#[test]
fn a_narrow_streak_needs_no_dark_patch() {
    for slope in [0, 1, -1] {
        let mut pixels = noisy(600., 32, 13);
        for y in 150..850_i32 {
            let center = 540 + slope * (y - 500);
            for x in center - 2..=center + 2 {
                pixels[y as usize * WIDE + x as usize] += 800.;
            }
        }
        let field = Field::measure(&pixels, WIDE, TALL);
        assert!(!field.dark_patch());
        let result = review_one(field);
        assert_eq!(result.finding, Some(LightFinding::Streak));
        assert_eq!(result.finding.unwrap().flag(), LightFlag::Streak);
    }
}

#[test]
fn a_row_of_separate_stars_is_no_streak() {
    let mut pixels = noisy(300., 20, 17);
    for y in (25..TALL - 25).step_by(32) {
        for row in y - 3..=y + 3 {
            for pixel in &mut pixels[row * WIDE + 537..row * WIDE + 544] {
                *pixel += 1200.;
            }
        }
    }
    assert!(!Field::measure(&pixels, WIDE, TALL).thin_trail);
}

/// A dark patch in the corner that nothing yet explains.
fn suspect() -> Field {
    let mut field = clear_field();
    field.peak = 0.06;
    field.drops[..3].fill(0.06);
    field
}

fn review_suspect(field: Field, controls: i64, level: f32, filter: &'static str) -> LightScreening {
    review_run(controls + 1, 0, |i| match i {
        0 => (field.clone(), "LP"),
        _ => (sample(80, level, 42), filter),
    })
}

#[test]
fn only_long_narrow_ridges_explain_a_patch() {
    let mut field = suspect();
    for y in 0..9 {
        field.sky[y * W + 8] = 4000.;
    }
    let check = |field: &Field| review_suspect(field.clone(), 0, 2000., "LP").finding;
    let obstruction = Some(LightFinding::Obstruction {
        shadow: ShadowKind::DarkPatch,
    });
    assert_eq!(check(&field), obstruction);
    field.sky[9 * W + 8] = 4000.;
    assert_eq!(check(&field), Some(LightFinding::Streak));
    field.sky[4 * W + 9] = 4000.;
    assert_eq!(check(&field), obstruction);
}

#[test]
fn a_bright_ridge_at_any_angle_needs_contrast_along_its_length() {
    for (shift, transpose) in [(0, true), (-8, false), (11, true), (15, false)] {
        let mut field = suspect();
        for i in 0..16_usize {
            let x = (20. + (i as f64 * f64::from(shift) / 15.).round_ties_even()) as usize;
            let y = 10 + i;
            field.sky[if transpose { x * W + y } else { y * W + x }] = 5000.;
        }
        let check = |field: &Field| review_suspect(field.clone(), 0, 2000., "LP").finding;
        assert_eq!(check(&field), Some(LightFinding::Streak));
        field.sky.fill(4000.);
        field.background = 4000.;
        assert_ne!(check(&field), Some(LightFinding::Streak));
    }
}

#[test]
fn matched_brightness_needs_five_registered_frames_and_every_tile() {
    let mut field = suspect();
    let check = |field: &Field, controls, level, filter| {
        let result = review_suspect(field.clone(), controls, level, filter);
        assert_eq!(result.cleared.is_some(), result.finding.is_none());
        result.cleared
    };
    assert_eq!(check(&field, 4, 2000., "LP"), None);
    assert_eq!(check(&field, 5, 2000., "IRCUT"), None);
    let cleared = Some(ClearedShadow::MatchedBrightness);
    assert_eq!(check(&field, 5, 4000., "LP"), cleared);
    field.peak = 0.12;
    assert_eq!(check(&field, 5, 2000., "LP"), None);
    field.peak = 0.06;
    field.sky[2] = 1900.;
    assert_eq!(check(&field, 5, 2000., "LP"), None);
}

#[test]
fn a_registered_deficit_against_bright_sky_keeps_the_warning() {
    let result = review_run(6, 0, |i| {
        let mut field = if i == 0 { suspect() } else { clear_field() };
        if i > 0 {
            field.sky[1] = 2200.;
        }
        (field, "LP")
    });
    assert_eq!(shadow(&result), Some(ShadowKind::DarkPatch));
}

#[test]
fn only_a_small_fixed_edge_mark_with_moving_stars_clears() {
    for (x, y, along) in [(0, 25, W), (53, 58, W), (25, 0, 1), (25, 95, 1)] {
        let center = y * W + x;
        let mut lights = (-3..=3)
            .map(|i| {
                let mut field = sample(49, 2000., 42);
                field.peak = if i == 0 { 0.045 } else { 0.03 };
                for (p, level) in [
                    (center - along, 1940.),
                    (center, 1910.),
                    (center + along, 1940.),
                ] {
                    field.sky[p] = level;
                    field.drops[p] = field.peak;
                }
                for star in &mut field.stars {
                    star.x += i as f32 * 0.5;
                }
                (capture(i), exposure(&capture(i), field, "LP"))
            })
            .collect::<BTreeMap<_, _>>();
        let source = capture(0);
        let first = capture(-3);
        let check = |lights: &BTreeMap<String, Exposure>| {
            let result = review(lights.clone()).remove(&source).unwrap();
            assert_eq!(result.cleared.is_some(), result.finding.is_none());
            result.cleared
        };
        assert_eq!(check(&lights), Some(ClearedShadow::PersistentEdge));

        let original = lights.clone();
        // A second suspect area.
        field_mut(lights.get_mut(&source).unwrap()).drops[12 * W + 12] = 0.05;
        assert_eq!(check(&lights), None);
        // A wider mark.
        lights = original.clone();
        field_mut(lights.get_mut(&source).unwrap()).sky[center + 2 * along] = 1850.;
        assert_eq!(check(&lights), None);
        // One supporting frame in another filter.
        lights = original.clone();
        let field = lights[&first].field.clone().unwrap();
        lights.insert(first.clone(), exposure(&first, field, "IRCUT"));
        assert_eq!(check(&lights), None);
        // One supporting frame without the mark.
        lights = original.clone();
        field_mut(lights.get_mut(&first).unwrap()).sky[center] = 2000.;
        assert_eq!(check(&lights), None);
        // Stars that stay put.
        lights = original;
        let stars = lights[&source].stars().to_vec();
        for light in lights.values_mut() {
            field_mut(light).stars = stars.clone();
        }
        assert_eq!(check(&lights), None);
    }
}

#[test]
fn haze_needs_repeated_dimming_under_a_brighter_sky() {
    let lit = |count, background, signal: f32| {
        let mut field = sample(count, background, 42);
        for (i, star) in field.stars.iter_mut().enumerate() {
            star.signal = signal * (100 - i) as f32;
        }
        field
    };
    // Only the third nearest healthy frame aligns. The brightness check must
    // look farther for another independent comparison.
    let field = |i| match i {
        8 => sample(80, 2000., 9),
        9 => sample(80, 2000., 17),
        11 => lit(16, 4500., 0.95),
        12 => lit(16, 2300., 0.4),
        10.. => lit(16, 4500., 0.4),
        _ => lit(80, 2000., 1.),
    };
    let result = |index| review_run(15, index, |i| (field(i), "LP")).finding;
    let Some(LightFinding::Haze { transmission }) = result(10) else {
        panic!("{:?}", result(10));
    };
    assert!((transmission - 0.4).abs() < 1e-6);
    assert_eq!(result(11), None);
    assert_eq!(result(12), None);
    let unaligned = review_run(15, 10, |i| match i {
        7 => (sample(80, 2000., 19), "LP"),
        _ => (field(i), "LP"),
    });
    assert!(matches!(
        unaligned.finding,
        Some(LightFinding::Stars { .. })
    ));
}

#[test]
fn a_long_loss_of_stars_across_midnight_uses_the_healthy_baseline() {
    let lights = (0..103).map(|i| {
        let field = match i {
            0..60 => clear_field(),
            102 => sample(9, 600., 19),
            _ => sample(1, 2000., 42),
        };
        (capture(i), exposure(&capture(i), field, "LP"))
    });
    let results = review(lights);
    let lost = results.values().filter(|r| r.finding.is_some()).count();
    assert_eq!(lost, 43);
    let expected = LightFinding::Stars {
        candidates: 9,
        typical: 80,
    };
    assert_eq!(results[&capture(102)].finding, Some(expected));
}

#[test]
fn sparse_frames_that_align_or_stand_alone_pass() {
    let lights = (0..15).map(|i| {
        let field = match i {
            1 | 2 => sample(0, 2000., 42),
            // The same nine stars as the controls.
            10 | 11 => sample(9, 600., 42),
            // Unmatched but with no background shift.
            12 => sample(9, 2000., 19),
            _ => clear_field(),
        };
        (capture(i), exposure(&capture(i), field, "LP"))
    });
    assert!(review(lights).values().all(|r| r.finding.is_none()));
}

#[test]
fn other_nights_filters_exposures_and_distant_frames_are_no_evidence() {
    let mut lights = (0..20)
        .map(|i| (capture(i), exposure(&capture(i), clear_field(), "LP")))
        .collect::<BTreeMap<_, _>>();
    for i in 20..23 {
        for (name, filter) in [
            (capture(i + 2880), "LP"),
            (capture_of(i, "10.0s"), "LP"),
            (capture(i), "IRCUT"),
            (capture(i * 12), "LP"),
        ] {
            let light = exposure(&name, sample(0, 2000., 42), filter);
            lights.insert(name, light);
        }
    }
    assert!(review(lights).values().all(|r| r.finding.is_none()));
}

/// A lane in bright nebulosity is dark relative to the ring, but is still at
/// the sky level. Shift the stars and the lane independently.
fn nebula(star_shift: i32, lane_shift: i32, branch: bool, angle: f64, faint: bool) -> Field {
    const WIDTH: i32 = 960;
    const HEIGHT: i32 = 800;
    let (sin, cos) = angle.sin_cos();
    let mut pixels = Vec::new();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let (across, down) = (f64::from(x - 480 - lane_shift), f64::from(y - 400));
            let dx = across * cos + down * sin;
            let dy = down * cos - across * sin;
            let glow = if faint { 120. } else { 400. };
            let mut value = 2000. + glow * (-(dx * dx + dy * dy) / 20_000.).exp();
            if dx.abs() < 20. && dy.abs() < 60. {
                value = if faint { 1950. } else { 2000. };
            }
            if branch && x < 60 && (80..140).contains(&y) {
                value = 1550.;
            }
            pixels.push(value as f32);
        }
    }
    let mut random = Random(702);
    for i in 0..30 {
        let dx = f64::from(random.next()) * 640. - 320.;
        let dy = f64::from(random.next()) * 640. - 320.;
        let x = 480 + star_shift + (dx * cos - dy * sin).round() as i32;
        let y = 400 + (dx * sin + dy * cos).round() as i32;
        pixels[(y * WIDTH + x) as usize] += (50_000 - i * 1000) as f32;
    }
    Field::measure(&pixels, WIDTH as usize, HEIGHT as usize)
}

fn lane(star_shift: i32, lane_shift: i32) -> Field {
    nebula(star_shift, lane_shift, false, 0., false)
}

#[test]
fn a_second_aligned_exposure_clears_a_dark_lane() {
    let light =
        |name: &str, shift, filter| (name.to_owned(), exposure(name, lane(shift, shift), filter));
    let (a, b) = (light("a", -80, "LP"), light("b", 0, "LP"));
    let check = |lights: Vec<_>| review(lights).remove("b").unwrap();
    let alone = check(vec![a.clone(), b.clone()]);
    assert_eq!(shadow(&alone), Some(ShadowKind::DarkPatch));
    assert!(f64::from(alone.shadow_contrast.unwrap()) >= THRESHOLD);
    let other_filter = check(vec![a.clone(), b.clone(), light("c", 100, "IRCUT")]);
    assert_eq!(shadow(&other_filter), Some(ShadowKind::DarkPatch));
    let matched = check(vec![a, b, light("c", 100, "LP")]);
    assert_eq!(matched.cleared, Some(ClearedShadow::RepeatedSky));
    assert_eq!(matched.finding, None);
}

#[test]
fn a_sky_match_survives_rotation_but_not_moving_foreground() {
    let source = lane(0, 0);
    let (left, right) = (lane(-80, -80), lane(100, 100));
    assert!(source.dark_patch());
    let turned = [
        nebula(-80, -80, false, PI * 0.038, false),
        nebula(100, 100, false, PI * -0.025, false),
    ];
    assert!(matches_sky(&source, &[&turned[0], &turned[1]]));
    // Identical pointings, a lane that stays with the camera, no stars.
    assert!(!matches_sky(&source, &[&source, &source]));
    assert!(!matches_sky(&source, &[&left, &lane(100, 0)]));
    let mut starless = right.clone();
    starless.stars.clear();
    assert!(!matches_sky(&source, &[&left, &starless]));
    let branch = nebula(0, 0, true, 0., false);
    assert!(!matches_sky(&branch, &[&left, &right]));
    // A faint lane without bright sky around it could be a branch.
    let faint = |shift| nebula(shift, shift, false, 0., true);
    assert!(faint(0).dark_patch());
    assert!(!matches_sky(&faint(0), &[&faint(-80), &faint(100)]));
}

#[test]
fn capture_names_split_into_a_prefix_and_a_time() {
    let field = clear_field();
    let session = |name: &str| Session::of(Path::new(name), &[], Some("LP"), &field);
    let base = session("Light_M 31_10.0s_LP_20240229-235959.fit").unwrap();
    let next = session("light_m 31_10.0s_lp_20240301-000000_2.fit").unwrap();
    assert_eq!(base.key, next.key);
    assert_eq!(next.time - base.time, 1);
    let year = session("Light_M 31_10.0s_LP_20250101-000000.fit").unwrap();
    let eve = session("Light_M 31_10.0s_LP_20241231-235959.fit").unwrap();
    assert_eq!(year.time - eve.time, 1);
    let noon = session("Light_M 31_10.0s_LP_20240301-120000.fit").unwrap();
    assert_ne!(noon.key, next.key);
    for name in [
        "Light_20240229-235959.fit",
        "Dark_M 31_20240229-235959.fit",
        "Light_M 31_20230229-235959.fit",
        "Light_M 31_20240229-245959.fit",
        "Light_M 31_20240229-235959_a.fit",
        "Light_é.fit",
    ] {
        assert!(session(name).is_none(), "{name}");
    }
}

fn write_light(path: &Path, bitpix: i64, shadow: bool) {
    let (w, h) = (500, 600);
    let pixels = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            if shadow && x >= 460 && (100..180).contains(&y) {
                1600.
            } else if x % 47 == 0 && y % 43 == 0 {
                60_000.
            } else {
                (2000 + x / 4 + y / 8) as f32
            }
        })
        .collect::<Vec<_>>();
    if bitpix == 16 {
        let mut bytes = String::new();
        for card in [
            "SIMPLE  =                    T".to_owned(),
            "BITPIX  =                   16".to_owned(),
            "NAXIS   =                    2".to_owned(),
            format!("NAXIS1  = {w:>20}"),
            format!("NAXIS2  = {h:>20}"),
            "BZERO   =                32768".to_owned(),
            "BSCALE  =                    1".to_owned(),
            "END".to_owned(),
        ] {
            bytes += &format!("{card:<80}");
        }
        let mut bytes = format!("{bytes:<2880}").into_bytes();
        bytes.extend(
            pixels
                .iter()
                .flat_map(|&p| ((p - 32768.) as i16).to_be_bytes()),
        );
        bytes.resize(bytes.len().next_multiple_of(2880), 0);
        std::fs::write(path, bytes).unwrap();
    } else {
        seiza_image_io::save_f32(path, w, h, F32ImageData::Mono(&pixels), &Default::default())
            .unwrap();
    }
}

#[test]
fn files_come_back_in_order_and_one_bad_file_stops_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    write_light(&path("shadow.fit"), 16, true);
    write_light(&path("clear.fit"), 16, false);
    write_light(&path("float.fits"), -32, false);
    let names = [
        "shadow.fit",
        "missing.fit",
        "float.fits",
        "clear.fit",
        "shadow.fit",
    ];
    let paths = names.map(path);
    let never = CancelSignal::new(|| false);
    let mut heard = Vec::new();
    let results = screen_lights(&paths, &never, |done, total| heard.push((done, total))).unwrap();
    assert_eq!(heard, [2, 3, 4, 5].map(|done| (done, 5)));
    assert_eq!(shadow(&results[0]), Some(ShadowKind::DarkPatch));
    assert_eq!(results[0], results[4]);
    assert!(results[1].problem.is_some());
    assert!(results[2].problem.as_ref().unwrap().contains("16-bit"));
    assert_eq!((&results[3].problem, results[3].finding), (&None, None));

    let stop = CancelSignal::new(|| true);
    let stopped = screen_lights(&paths, &stop, |_, _| ());
    assert!(matches!(stopped, Err(Error::Cancelled)));
}

#[test]
fn a_header_gives_the_session_a_name_does_not() {
    let field = clear_field();
    let session = |name: &str, time: &str, seconds: f64| {
        let headers = [
            ("OBJECT".to_owned(), HeaderValue::String("M 31".into())),
            ("DATE-OBS".to_owned(), HeaderValue::String(time.into())),
            ("EXPTIME".to_owned(), HeaderValue::Float(seconds)),
        ];
        Session::of(Path::new(name), &headers, Some("H"), &field)
    };
    let first = session("0001.fits", "2026-11-04T11:59:43.9783327", 900.).unwrap();
    let next = session("0002.fits", "2026-11-04T12:15:00Z", 900.).unwrap();
    assert_eq!(first.key, next.key);
    assert_eq!(next.time - first.time, 917);
    // The limits hold as many exposures of 900 s as of 30 s.
    assert_eq!(first.limit(60), 1800);
    assert_ne!(
        first.key,
        session("3.fits", "2026-11-04T12:30:00", 60.).unwrap().key
    );
    assert!(session("4.fits", "yesterday", 900.).is_none());
    // A name's own time comes first, and short exposures keep the limits.
    let named = session("Light_M 31_10.0s_20261104-120000.fit", "yesterday", 10.).unwrap();
    assert_eq!(named.limit(60), 60);
}

#[test]
fn only_what_stays_on_the_stars_for_half_an_hour_is_sky() {
    // Exposures of 900 s, with a dark lane in those that `dark` names.
    let check = |flip: bool, exposure: f64, dark: fn(i64) -> bool| {
        let lights = (0..20).map(|i| {
            let mut field = with_stars(shaded(100., |x, y| {
                if dark(i) && (x - y / 2).abs() <= 1 {
                    72.
                } else {
                    100.
                }
            }));
            if flip && i > 10 {
                field.shadows.as_mut().unwrap().grid.reverse();
                for star in &mut field.stars {
                    (star.x, star.y) = ((W - 1) as f32 - star.x, (H - 1) as f32 - star.y);
                }
            }
            field.sky = field.shadows.as_ref().unwrap().grid.clone();
            let minutes = i * exposure as i64 / 60;
            let headers = [
                ("EXPTIME".to_owned(), HeaderValue::Float(exposure)),
                (
                    "DATE-OBS".to_owned(),
                    HeaderValue::String(format!(
                        "2026-11-{:02}T{:02}:{:02}:00",
                        4 + minutes / 1440,
                        minutes / 60 % 24,
                        minutes % 60
                    )),
                ),
            ];
            let name = format!("{i:04}.fits");
            let session = Session::of(Path::new(&name), &headers, None, &field);
            let light = Exposure {
                index: 0,
                field: Some(field),
                problem: None,
                filter: None,
                session,
            };
            (name, light)
        });
        review(lights).remove("0010.fits").unwrap()
    };
    for flip in [false, true] {
        let nebula = check(flip, 900., |_| true);
        assert_eq!(nebula.cleared, Some(ClearedShadow::LastingSky));
        assert_eq!(nebula.finding, None);
    }
    // Passing foreground, a roof the field sinks behind, and a run too short
    // to tell.
    for (exposure, dark) in [
        (900., (|i| (9..=11).contains(&i)) as fn(i64) -> bool),
        (900., |i| i >= 5),
        (60., |_| true),
    ] {
        let result = check(false, exposure, dark);
        assert_eq!(shadow(&result), Some(ShadowKind::Extended), "{exposure}");
        assert_eq!(result.cleared, None);
    }
}

#[test]
fn a_run_that_covers_part_of_the_sky_makes_no_shadow_of_its_own() {
    // A dark nebula that every exposure sees, on a glow, and a
    // pointing that leaves a strip of the glow to this light alone.
    let light = |i: i64| {
        let shift = if i == 0 { 0 } else { 4 };
        let level = |x: i32, y: i32| {
            let (x, y) = (x + shift, y);
            let nebula = (20..24).contains(&x) && (40..44).contains(&y);
            let glow = 2000. + 12. * x as f32;
            if nebula { 0.8 * glow } else { glow }
        };
        let mut field = with_stars(shaded(2000., level));
        field.sky = field.shadows.as_ref().unwrap().grid.clone();
        (field.drops, field.peak, field.background) = find_drops(&field.sky, W, H);
        for star in &mut field.stars {
            star.x -= shift as f32;
        }
        field.stars.retain(|s| s.x >= 0.);
        let headers = [
            ("EXPTIME".to_owned(), HeaderValue::Float(1800.)),
            (
                "DATE-OBS".to_owned(),
                HeaderValue::String(format!("2026-11-04T{:02}:{:02}:00", i / 2, i % 2 * 30)),
            ),
        ];
        let name = format!("{i:04}.fits");
        let session = Session::of(Path::new(&name), &headers, None, &field);
        let light = Exposure {
            index: 0,
            field: Some(field),
            problem: None,
            filter: None,
            session,
        };
        (name, light)
    };
    let source = light(0).1;
    assert!(source.field.unwrap().dark_patch());
    let result = review((0..12).map(light)).remove("0000.fits").unwrap();
    assert!(result.cleared.is_some(), "{result:?}");
}

#[test]
fn a_turned_camera_registers_only_where_asked() {
    let stars = sample(40, 2000., 42).stars;
    for degrees in [10., 25., 90., 180., 200.] {
        let (sin, cos) = f32::to_radians(degrees).sin_cos();
        let turn = |s: Star| Star::at(cos * s.x - sin * s.y + 3., sin * s.x + cos * s.y - 5.);
        let turned = stars.iter().map(|&s| turn(s)).collect::<Vec<_>>();
        let near = Transform::register(&stars, &turned);
        assert_eq!(near.is_some(), degrees == 10.);
        let map = Transform::register_turned(&stars, &turned).unwrap();
        for &star in &stars {
            assert!(distance_squared(map.apply(star), turn(star)) < 0.01);
        }
    }
    let others = sample(40, 2000., 7).stars;
    assert!(Transform::register_turned(&stars, &others).is_none());
}

#[test]
fn a_tile_is_the_same_share_of_every_sensor() {
    for (width, height, tile) in [
        (1080, 1920, 20),
        (2160, 3840, 40),
        (6248, 4176, 80),
        (9576, 6388, 120),
        (640, 480, 20),
    ] {
        let field = Field::measure(&vec![500.; width * height], width, height);
        assert_eq!(field.tile, tile);
    }
}

#[test]
fn words_read_back_as_serde_writes_them() {
    fn check<T>(values: &[T])
    where
        T: Serialize + std::fmt::Display + std::str::FromStr<Err = Error> + PartialEq,
    {
        for value in values {
            let word = value.to_string();
            assert_eq!(serde_json::to_value(value).unwrap(), word);
            assert!(word.parse::<T>().unwrap() == *value);
        }
        assert!("nonsense".parse::<T>().is_err());
    }
    check(ShadowKind::ALL);
    check(ClearedShadow::ALL);
    let finding = LightFinding::Obstruction {
        shadow: ShadowKind::DarkPatch,
    };
    assert_eq!(
        serde_json::to_value(finding).unwrap(),
        serde_json::json!({"flag": "obstruction", "shadow": "dark_patch"})
    );
    for finding in [
        finding,
        LightFinding::Streak,
        LightFinding::Stars {
            candidates: 1,
            typical: 80,
        },
        LightFinding::Haze { transmission: 0.5 },
    ] {
        let value = serde_json::to_value(finding).unwrap();
        assert_eq!(value["flag"], finding.flag().to_string());
    }
}
