use seiza::Wcs;
use seiza::catalog::TileSetBuilder;
use seiza_fits::{F32ImageData, HeaderValue, WriteHeaderCard};
use seiza_image_io::{SaveOptions, save_f32};
use std::path::PathBuf;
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
        let directory = tempfile::tempdir().unwrap();
        let image = directory.path().join("field.fits");
        let wcs = Wcs::from_center_scale_rotation((10.0, 20.0), (31.5, 23.5), 1.5, 15.0, false);
        let headers = wcs_cards(&wcs);
        save_f32(
            &image,
            64,
            48,
            F32ImageData::Mono(&vec![100.0; 64 * 48]),
            &SaveOptions {
                headers: &headers,
                ..SaveOptions::default()
            },
        )
        .unwrap();
        let catalog = directory.path().join("stars.bin");
        let mut stars = TileSetBuilder::new(2, 2000.0, "output collision regression");
        stars.add(10.0, 20.0, 5.0);
        stars.write_to(&catalog).unwrap();
        Self {
            directory,
            image,
            catalog,
        }
    }

    fn with_stars(headers: &[WriteHeaderCard]) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let image = directory.path().join("field.fits");
        let catalog = directory.path().join("stars.bin");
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
        for index in 0..80 {
            let x = 20.0 + next() * 760.0;
            let y = 20.0 + next() * 560.0;
            let magnitude = 7.0 + index as f64 * 0.03;
            let (ra, dec) = truth.pixel_to_world(x, y);
            stars.add(ra, dec, magnitude as f32);
            let peak = 5000.0 * 10.0_f64.powf(-0.4 * (magnitude - 7.0));
            for py in y as usize - 7..=y as usize + 7 {
                for px in x as usize - 7..=x as usize + 7 {
                    let r2 = (px as f64 - x).powi(2) + (py as f64 - y).powi(2);
                    data[py * width + px] += (peak * (-r2 / 4.5).exp()) as f32;
                }
            }
        }
        stars.write_to(&catalog).unwrap();
        save_f32(
            &image,
            width,
            height,
            F32ImageData::Mono(&data),
            &SaveOptions {
                headers,
                ..SaveOptions::default()
            },
        )
        .unwrap();
        Self {
            directory,
            image,
            catalog,
        }
    }

    fn solve_blind_without_index(&self) -> String {
        let output = self
            .command("solve-blind")
            .env_remove("SEIZA_BLIND_INDEX")
            .env("SEIZA_CATALOG_DIR", self.directory.path())
            .env("HOME", self.directory.path())
            .env("XDG_DATA_HOME", self.directory.path())
            .env("LOCALAPPDATA", self.directory.path())
            .output()
            .unwrap();
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(
            output.status.success(),
            "{text}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        text
    }

    fn command(&self, subcommand: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_seiza"));
        command
            .arg(subcommand)
            .arg(&self.image)
            .args(["--detection-backend", "f32"]);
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

#[test]
fn a_stale_header_wcs_falls_back_to_a_built_blind_index() {
    let (ra, dec) = STAR_FIELD_CENTER;
    let field = Field::with_stars(&wcs_cards(&star_field_wcs((ra, dec + 10.0))));
    assert_blind_solve_with_a_built_index(&field.solve_blind_without_index());
}

fn assert_blind_solve_with_a_built_index(text: &str) {
    let (ra, dec) = STAR_FIELD_CENTER;
    assert!(
        text.contains("pattern index:") && text.contains("patterns built"),
        "{text}"
    );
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
