use seiza::Wcs;
use seiza::catalog::TileSetBuilder;
use seiza_fits::{F32ImageData, HeaderValue, WriteHeaderCard, parse_header_value};
use seiza_image_io::{SaveOptions, save_f32};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Field {
    directory: tempfile::TempDir,
    image: PathBuf,
    catalog: PathBuf,
}

const STAR_FIELD_CENTER: (f64, f64) = (150.5, 33.2);
const STAR_FIELD_SCALE: f64 = 5.0;

fn star_field_wcs(center: (f64, f64)) -> Wcs {
    Wcs::from_center_scale_rotation(center, (399.5, 299.5), STAR_FIELD_SCALE, 30.0, false)
}

fn wcs_cards(wcs: &Wcs) -> Vec<WriteHeaderCard> {
    wcs.fits_header_cards()
        .into_iter()
        .map(|(key, value)| {
            let value = match value {
                seiza::FitsCardValue::Text(value) => HeaderValue::String(value.into()),
                seiza::FitsCardValue::Integer(value) => HeaderValue::Integer(i64::from(value)),
                seiza::FitsCardValue::Number(value) => HeaderValue::Float(value),
            };
            WriteHeaderCard::new(&key, value)
        })
        .collect()
}

impl Field {
    fn new() -> Self {
        let wcs = Wcs::from_center_scale_rotation((10.0, 20.0), (31.5, 23.5), 1.5, 15.0, false);
        let mut stars = TileSetBuilder::new(2, 2000.0, "output collision regression");
        stars.add(10.0, 20.0, 5.0);
        Self::write(64, 48, &[100.0; 64 * 48], &wcs_cards(&wcs), stars)
    }

    fn write(
        width: usize,
        height: usize,
        data: &[f32],
        headers: &[WriteHeaderCard],
        stars: TileSetBuilder,
    ) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let image = directory.path().join("field.fits");
        save_f32(
            &image,
            width,
            height,
            F32ImageData::Mono(data),
            &SaveOptions {
                headers,
                ..SaveOptions::default()
            },
        )
        .unwrap();
        let catalog = directory.path().join("stars.bin");
        stars.write_to(&catalog).unwrap();
        Self {
            directory,
            image,
            catalog,
        }
    }

    fn with_stars(headers: &[WriteHeaderCard]) -> Self {
        Self::with_stars_from(7.0, headers, &[])
    }

    fn with_stars_from(
        brightest: f64,
        headers: &[WriteHeaderCard],
        off_image: &[(f64, f64, f32)],
    ) -> Self {
        Self::with_counts(80, 80, brightest, headers, off_image)
    }

    fn with_weak_match(real: usize, image_only: usize, catalog_only: usize) -> Self {
        let truth = star_field_wcs(STAR_FIELD_CENTER);
        let unseen = (0..catalog_only)
            .map(|index| {
                let x = 10.0 + (index as f64 * 0.7548776662466927).fract() * 780.0;
                let y = 10.0 + (index as f64 * 0.5698402909980532).fract() * 580.0;
                let (ra, dec) = truth.pixel_to_world(x, y);
                (ra, dec, 9.0)
            })
            .collect::<Vec<_>>();
        Self::with_counts(real + image_only, real, 7.0, &[], &unseen)
    }

    fn with_counts(
        drawn: usize,
        catalogued: usize,
        brightest: f64,
        headers: &[WriteHeaderCard],
        off_image: &[(f64, f64, f32)],
    ) -> Self {
        let truth = star_field_wcs(STAR_FIELD_CENTER);
        let (width, height) = (800, 600);
        let mut stars = TileSetBuilder::new(2, 2000.0, "lazy blind index");
        let mut data = (0..width * height)
            .map(|i| 100.0 + ((i * 7919) % 13) as f32 * 0.01)
            .collect::<Vec<_>>();
        let mut seed = 5_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1_u64 << 53) as f64
        };
        for index in 0..drawn {
            let x = 20.0 + next() * 760.0;
            let y = 20.0 + next() * 560.0;
            let magnitude = brightest + index as f64 * 0.03;
            let (ra, dec) = truth.pixel_to_world(x, y);
            if index < catalogued {
                stars.add(ra, dec, magnitude as f32);
            }
            let peak = 5000.0 * 10.0_f64.powf(-0.4 * (magnitude - brightest));
            for py in y as usize - 7..=y as usize + 7 {
                for px in x as usize - 7..=x as usize + 7 {
                    let r2 = (px as f64 - x).powi(2) + (py as f64 - y).powi(2);
                    data[py * width + px] += (peak * (-r2 / 4.5).exp()) as f32;
                }
            }
        }
        for &(ra, dec, magnitude) in off_image {
            stars.add(ra, dec, magnitude);
        }
        Self::write(width, height, &data, headers, stars)
    }

    fn solve_blind_without_index(&self) -> String {
        stdout_of(&mut self.isolated("f32"))
    }

    fn isolated(&self, backend: &str) -> Command {
        let mut command = self.command_with_backend("solve-blind", backend);
        command
            .env_remove("SEIZA_BLIND_INDEX")
            .env("SEIZA_CATALOG_DIR", self.directory.path())
            .env("HOME", self.directory.path())
            .env("XDG_DATA_HOME", self.directory.path())
            .env("LOCALAPPDATA", self.directory.path());
        command
    }

    fn build_full_index(&self) -> (PathBuf, usize) {
        let directory = self.directory.path().join("prebuilt");
        std::fs::create_dir(&directory).unwrap();
        let index = directory.join("full.idx");
        let text = stdout_of(
            Command::new(env!("CARGO_BIN_EXE_seiza"))
                .arg("build-blind-index")
                .arg("--data")
                .arg(&self.catalog)
                .arg("--output")
                .arg(&index)
                .args(["--index-mag-limit", "12.7"]),
        );
        let count = text.split_whitespace().nth(1).unwrap();
        (index, count.parse().unwrap())
    }

    fn command(&self, subcommand: &str) -> Command {
        self.command_with_backend(subcommand, "f32")
    }

    fn command_with_backend(&self, subcommand: &str, backend: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_seiza"));
        command
            .arg(subcommand)
            .arg(&self.image)
            .args(["--detection-backend", backend]);
        if subcommand != "detect" {
            command.arg("--data").arg(&self.catalog);
        }
        command
    }
}

#[test]
fn a_header_solve_builds_no_blind_index() {
    let field = Field::with_stars(&wcs_cards(&star_field_wcs(STAR_FIELD_CENTER)));
    let text = field.solve_blind_without_index();
    assert!(
        text.contains("solved from: header-checked") || text.contains("solved from: header-hint"),
        "{text}"
    );
    assert!(!text.contains("pattern index:"), "{text}");
}

#[test]
fn a_wrong_header_position_falls_back_to_a_built_blind_index() {
    let (ra, dec) = STAR_FIELD_CENTER;
    let field = Field::with_stars(&[
        WriteHeaderCard::new("RA", HeaderValue::Float(ra)),
        WriteHeaderCard::new("DEC", HeaderValue::Float(dec + 10.0)),
        WriteHeaderCard::new("PIXSCALE", HeaderValue::Float(STAR_FIELD_SCALE)),
    ]);
    assert_blind_solve_with_a_built_index(&field.solve_blind_without_index());
}

fn stdout_of(command: &mut Command) -> String {
    let output = command.output().unwrap();
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        output.status.success(),
        "{text}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    text
}

fn built_pattern_counts(text: &str) -> Vec<usize> {
    text.lines()
        .filter_map(|line| line.strip_prefix("pattern index: "))
        .filter_map(|line| line.split_once(" patterns built"))
        .map(|(count, _)| count.parse().unwrap())
        .collect()
}

fn assert_the_first_rung_is_enough(headers: &[WriteHeaderCard]) -> (Field, String) {
    let field = Field::with_stars(headers);
    let text = field.solve_blind_without_index();
    assert_blind_solve_with_a_built_index(&text);
    let first_rung = stdout_of(field.isolated("f32").args(["--index-mag-limit", "7.6"]));
    assert_eq!(
        built_pattern_counts(&text),
        built_pattern_counts(&first_rung),
        "{text}"
    );
    (field, text)
}

#[test]
fn a_blind_solve_stops_at_the_shallow_index_that_solves_it() {
    assert_the_first_rung_is_enough(&[]);
}

#[test]
fn a_header_miss_searches_the_shallow_index_first() {
    let (ra, dec) = STAR_FIELD_CENTER;
    let (field, shallow) =
        assert_the_first_rung_is_enough(&wcs_cards(&star_field_wcs((ra, dec + 10.0))));
    let (index, _) = field.build_full_index();
    let full = stdout_of(field.isolated("f32").arg("--index").arg(&index));
    assert!(full.contains("patterns mapped from"), "{full}");
    assert_eq!(
        false_match_probability(&shallow),
        false_match_probability(&full),
        "{shallow}\n{full}"
    );
}

#[test]
fn a_blind_solve_deepens_the_index_after_a_miss() {
    let (ra, dec) = STAR_FIELD_CENTER;
    let faint_group = [
        (0.0, 0.0),
        (0.07, 0.01),
        (0.02, 0.09),
        (-0.05, 0.04),
        (0.03, -0.06),
    ]
    .map(|(east, north)| (ra + east, dec + 3.0 + north, 11.5));
    let field = Field::with_stars_from(8.0, &[], &faint_group);
    let text = field.solve_blind_without_index();
    assert_blind_solve_with_a_built_index(&text);
    let counts = built_pattern_counts(&text);
    assert_eq!(counts.len(), 2, "{text}");
    let second_rung = stdout_of(field.isolated("f32").args(["--index-mag-limit", "10.7"]));
    assert_eq!(counts, built_pattern_counts(&second_rung), "{text}");
    assert_ne!(counts[1], field.build_full_index().1, "{text}");
}

fn assert_wcs_files_agree(built: &Path, opened: &Path) {
    let built = std::fs::read_to_string(built).unwrap();
    let opened = std::fs::read_to_string(opened).unwrap();
    assert_eq!(built.len(), opened.len());
    for start in (0..built.len()).step_by(80) {
        let (left, right) = (&built[start..start + 80], &opened[start..start + 80]);
        let value = |card: &str| parse_header_value(&card[10..]).as_f64().unwrap();
        let tolerance = match left[..8].trim_end() {
            "CRVAL1" | "CRVAL2" => 1e-8,
            "CRPIX1" | "CRPIX2" => 1e-5,
            "CD1_1" | "CD1_2" | "CD2_1" | "CD2_2" => 1e-9 * value(right).abs(),
            _ => {
                assert_eq!(left, right);
                continue;
            }
        };
        assert_eq!(&left[..10], &right[..10]);
        assert!(
            (value(left) - value(right)).abs() <= tolerance,
            "{left}\n{right}"
        );
    }
}

#[test]
fn a_shallow_index_solve_agrees_with_a_full_index_solve() {
    let field = Field::with_stars(&[]);
    let (index, _) = field.build_full_index();
    let built = field.directory.path().join("built.wcs");
    let opened = field.directory.path().join("opened.wcs");
    let shallow = stdout_of(field.isolated("f32").arg("--wcs").arg(&built));
    assert_blind_solve_with_a_built_index(&shallow);
    let full = stdout_of(
        field
            .isolated("f32")
            .arg("--index")
            .arg(&index)
            .arg("--wcs")
            .arg(&opened),
    );
    assert!(full.contains("patterns mapped from"), "{full}");
    assert_wcs_files_agree(&built, &opened);
    assert_eq!(
        false_match_probability(&shallow),
        false_match_probability(&full),
        "{shallow}\n{full}"
    );
}

#[test]
fn the_f32_retry_searches_the_full_index_that_already_exists() {
    let field = Field::with_stars(&[]);
    let mut unrelated = TileSetBuilder::new(2, 2000.0, "no matching field");
    unrelated.add(10.0, 20.0, 5.0);
    unrelated.write_to(&field.catalog).unwrap();
    let output = field.isolated("auto").output().unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{text}");
    assert!(errors.contains("retrying with f32 detection"), "{errors}");
    assert_eq!(built_pattern_counts(&text).len(), 3, "{text}");
}

fn false_match_probability(text: &str) -> f64 {
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("  by chance  : "))
        .unwrap();
    line.split_once(' ').unwrap().0.parse().unwrap()
}

#[test]
fn a_shallow_index_refuses_a_weak_match() {
    let field = Field::with_weak_match(14, 9, 236);
    let reference = stdout_of(field.isolated("f32").args(["--index-mag-limit", "7.6"]));
    let chance = false_match_probability(&reference);
    assert!(chance > 5e-14 && chance <= 1e-9, "{reference}");
    let output = field.isolated("f32").output().unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(built_pattern_counts(&text).len() >= 2, "{text}");
}

#[test]
fn a_time_out_on_a_shallow_index_ends_the_solve() {
    let field = Field::with_stars(&[]);
    let output = field
        .isolated("f32")
        .args(["--time-limit", "0.000001"])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{text}");
    assert!(
        errors.contains("solve stopped at its time limit"),
        "{errors}"
    );
    assert_eq!(built_pattern_counts(&text).len(), 1, "{text}");
}

fn assert_blind_solve_with_a_built_index(text: &str) {
    let (ra, dec) = STAR_FIELD_CENTER;
    assert!(text.contains("patterns built"), "{text}");
    assert!(!text.contains("solved from:"), "{text}");
    let center = text
        .lines()
        .find(|line| line.trim_start().starts_with("center"))
        .unwrap()
        .rsplit_once('(')
        .unwrap()
        .1
        .trim_end_matches(')');
    let degrees = |value: &str| value.trim().trim_end_matches('°').parse::<f64>().unwrap();
    let (found_ra, found_dec) = center.split_once(',').unwrap();
    assert!(
        (degrees(found_ra) - ra).abs() < 0.01 && (degrees(found_dec) - dec).abs() < 0.01,
        "{text}"
    );
}

#[test]
fn blind_wcs_output_cannot_replace_the_input_image() {
    let field = Field::new();
    let before = std::fs::read(&field.image).unwrap();
    let result = field
        .command("solve-blind")
        .arg("--wcs")
        .arg(&field.image)
        .output()
        .unwrap();
    let after = std::fs::read(&field.image).unwrap();
    assert!(
        after == before,
        "input changed from {} to {} bytes; stdout: {}; stderr: {}",
        before.len(),
        after.len(),
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("same file"));
}

fn assert_collision(result: &Output, role: &str) {
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(
        !result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stdout)
    );
    assert!(
        error.contains("same file") && error.contains(role),
        "{error}"
    );
    assert!(!String::from_utf8_lossy(&result.stdout).contains("stars detected"));
}

#[test]
fn detection_and_solve_annotations_cannot_replace_the_input() {
    for command in ["detect", "solve", "solve-blind"] {
        let field = Field::new();
        let before = std::fs::read(&field.image).unwrap();
        let result = field
            .command(command)
            .arg("--annotate")
            .arg(&field.image)
            .output()
            .unwrap();
        assert_collision(&result, "annotation output");
        assert_eq!(std::fs::read(&field.image).unwrap(), before);
    }
}

#[test]
fn sky_maps_cannot_replace_the_input() {
    for command in ["solve", "solve-blind"] {
        let field = Field::new();
        let before = std::fs::read(&field.image).unwrap();
        let result = field
            .command(command)
            .arg("--sky-map")
            .arg(&field.image)
            .output()
            .unwrap();
        assert_collision(&result, "sky-map output");
        assert_eq!(std::fs::read(&field.image).unwrap(), before);
    }
}

#[test]
fn blind_wcs_output_cannot_replace_the_catalog_or_index() {
    for role in ["star catalog", "blind index"] {
        let field = Field::new();
        let mut command = field.command("solve-blind");
        let path = if role == "star catalog" {
            field.catalog.clone()
        } else {
            let path = field.directory.path().join("index.bin");
            std::fs::write(&path, b"index must not be opened or overwritten").unwrap();
            command.arg("--index").arg(&path);
            path
        };
        let before = std::fs::read(&path).unwrap();
        let result = command.arg("--wcs").arg(&path).output().unwrap();
        assert_collision(&result, role);
        assert_eq!(std::fs::read(path).unwrap(), before);
    }
}

#[test]
fn solve_outputs_must_have_distinct_destinations() {
    for (command, flags) in [
        ("solve", ["--annotate", "--sky-map"]),
        ("solve-blind", ["--wcs", "--annotate"]),
        ("solve-blind", ["--wcs", "--sky-map"]),
        ("solve-blind", ["--annotate", "--sky-map"]),
    ] {
        let field = Field::new();
        let child = field.directory.path().join("child");
        std::fs::create_dir(&child).unwrap();
        let output = field.directory.path().join("output.fits");
        let alias = child.join("../output.fits");
        let before = std::fs::read(&field.image).unwrap();
        let result = field
            .command(command)
            .arg(flags[0])
            .arg(&output)
            .arg(flags[1])
            .arg(alias)
            .output()
            .unwrap();
        assert_collision(&result, "output");
        assert!(!output.exists());
        assert_eq!(std::fs::read(&field.image).unwrap(), before);
    }
}

#[test]
fn hard_link_outputs_cannot_replace_the_input_or_share_a_destination() {
    let field = Field::new();
    let alias = field.directory.path().join("linked.fits");
    std::fs::hard_link(&field.image, &alias).unwrap();
    let before = std::fs::read(&field.image).unwrap();
    let result = field
        .command("solve-blind")
        .arg("--wcs")
        .arg(&alias)
        .output()
        .unwrap();
    assert_collision(&result, "image input");
    assert_eq!(std::fs::read(&field.image).unwrap(), before);
    assert_eq!(std::fs::read(&alias).unwrap(), before);

    let output = field.directory.path().join("output.fits");
    let linked_output = field.directory.path().join("linked-output.fits");
    std::fs::write(&output, b"existing output").unwrap();
    std::fs::hard_link(&output, &linked_output).unwrap();
    let result = field
        .command("solve-blind")
        .arg("--wcs")
        .arg(&output)
        .arg("--annotate")
        .arg(&linked_output)
        .output()
        .unwrap();
    assert_collision(&result, "output");
    assert_eq!(std::fs::read(output).unwrap(), b"existing output");
    assert_eq!(std::fs::read(linked_output).unwrap(), b"existing output");
}

#[cfg(unix)]
#[test]
fn symlink_outputs_cannot_replace_the_input() {
    let field = Field::new();
    let alias = field.directory.path().join("linked.fits");
    std::os::unix::fs::symlink(&field.image, &alias).unwrap();
    let before = std::fs::read(&field.image).unwrap();
    let result = field
        .command("solve-blind")
        .arg("--wcs")
        .arg(&alias)
        .output()
        .unwrap();
    assert_collision(&result, "image input");
    assert_eq!(std::fs::read(&field.image).unwrap(), before);
    assert_eq!(std::fs::read(alias).unwrap(), before);
}

#[test]
fn distinct_outputs_still_write_the_wcs_and_annotations() {
    let field = Field::new();
    let wcs = field.directory.path().join("solution.wcs");
    let annotation = field.directory.path().join("annotation.png");
    let before = std::fs::read(&field.image).unwrap();
    let result = field
        .command("solve-blind")
        .arg("--wcs")
        .arg(&wcs)
        .arg("--annotate")
        .arg(&annotation)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let header = std::fs::read(wcs).unwrap();
    assert!(header.starts_with(b"SIMPLE"));
    assert!(header.windows(7).any(|value| value == b"CD1_1  "));
    assert_eq!(
        seiza_image_io::open_raster(&annotation)
            .unwrap()
            .coordinates
            .oriented_dimensions,
        (64, 48)
    );
    assert_eq!(std::fs::read(&field.image).unwrap(), before);
}
