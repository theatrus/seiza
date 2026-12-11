use anyhow::{Context, Result, ensure};
use seiza::catalog::gaia_dr4::{
    GaiaDr4Catalog, GaiaDr4Cell, GaiaDr4CompactBuilder, GaiaDr4Cone, GaiaDr4Distance,
    GaiaDr4Spectrum, GaiaDr4Star, write_xp_pack,
};
use seiza::catalog::{
    DistanceStar, ProperMotions, StarDistanceCatalog, StarDistanceCatalogBuilder, TileCatalog,
    TileSetBuilder,
};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter};
use std::path::{Path, PathBuf};

const GAIA: &str = "Gaia DR4 (ESA/Gaia/DPAC, CC BY-SA 3.0 IGO)";
const DISTANCES: &str = "Gaia DR4 (ESA/Gaia/DPAC, CC BY-SA 3.0 IGO), GSP-Phot distances; \
    Hipparcos, the new reduction, van Leeuwen 2007, A&A 474, 653 (VizieR I/311)";
const BANDS: u32 = 180;
const END_OF_SKY: u64 = 12 << 59;

#[derive(clap::Args)]
pub(crate) struct BundleArgs {
    /// Directory containing raw source partitions for the selected depth.
    #[arg(long)]
    input: PathBuf,
    /// Build one complete nested HEALPix cell from the raw partitions (ORDER/PIXEL).
    #[arg(long, value_parser = parse_cell)]
    cell: Option<GaiaDr4Cell>,
    /// Write compact G17 science blocks, a fixed-key blind index and optional separate XP files.
    #[arg(long)]
    compact: bool,
    /// Write just the complete regional science file, skipping the solver and distance sidecars.
    #[arg(long, requires_all = ["cell", "compact"], conflicts_with_all = ["hipparcos", "xp"])]
    science_only: bool,
    /// Original Hipparcos reduction CSV from the existing distance bundle.
    #[arg(long, required_unless_present = "science_only")]
    hipparcos: Option<PathBuf>,
    /// A verified XP partition directory containing xp.json and xp.jsonl. Repeat for more tiles.
    #[arg(long)]
    xp: Vec<PathBuf>,
    /// Directory to write the bundle into.
    #[arg(long)]
    output: PathBuf,
}

#[derive(Deserialize)]
struct SourcePartition {
    release: String,
    epoch: f64,
    max_mag: f32,
    min_mag_exclusive: Option<f64>,
    source_id_min_inclusive: u64,
    source_id_max_exclusive: u64,
    sources: usize,
    bytes: u64,
    sha256: String,
}

#[derive(Deserialize)]
struct SourceRow {
    source_id: u64,
    ref_epoch: f64,
    ra: f64,
    dec: f64,
    phot_g_mean_mag: f32,
    phot_bp_mean_mag: Option<f32>,
    phot_rp_mean_mag: Option<f32>,
    phot_g_mean_flux_over_error: Option<f32>,
    phot_bp_mean_flux_over_error: Option<f32>,
    phot_rp_mean_flux_over_error: Option<f32>,
    ruwe: Option<f32>,
    pmra: Option<f64>,
    pmdec: Option<f64>,
    parallax: Option<f64>,
    parallax_error: Option<f64>,
    distance_gspphot: Option<f32>,
    distance_gspphot_lower: Option<f32>,
    distance_gspphot_upper: Option<f32>,
    has_xp: String,
}

impl SourceRow {
    fn into_star(self, xp: Option<GaiaDr4Spectrum>) -> GaiaDr4Star {
        let gsp_phot_distance = match (
            self.distance_gspphot,
            self.distance_gspphot_lower,
            self.distance_gspphot_upper,
        ) {
            (Some(distance_parsecs), Some(lower_parsecs), Some(upper_parsecs)) => {
                Some(GaiaDr4Distance {
                    distance_parsecs,
                    lower_parsecs,
                    upper_parsecs,
                })
            }
            _ => None,
        };
        GaiaDr4Star {
            source_id: self.source_id,
            ra: self.ra,
            dec: self.dec,
            g: self.phot_g_mean_mag,
            bp: self.phot_bp_mean_mag,
            rp: self.phot_rp_mean_mag,
            g_flux_over_error: self.phot_g_mean_flux_over_error,
            bp_flux_over_error: self.phot_bp_mean_flux_over_error,
            rp_flux_over_error: self.phot_rp_mean_flux_over_error,
            ruwe: self.ruwe,
            pmra: self.pmra,
            pmdec: self.pmdec,
            parallax_mas: self.parallax,
            parallax_error_mas: self.parallax_error,
            gsp_phot_distance,
            xp,
        }
    }
}

#[derive(Deserialize)]
struct XpPartition {
    release: String,
    product: String,
    wavelengths_nm: Vec<f32>,
    expected_spectra: usize,
    bytes: u64,
    sha256: String,
}

#[derive(Deserialize)]
struct XpRow {
    source_id: u64,
    flux: Vec<Option<f32>>,
    flux_error: Vec<Option<f32>>,
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let read = || -> Result<T> { Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?) };
    read().with_context(|| format!("could not read {}", path.display()))
}

fn verify(path: &Path, bytes: u64, sha256: &str) -> Result<()> {
    let (actual_bytes, actual_hash) = crate::build_data::file_digest(path)
        .with_context(|| format!("could not verify {}", path.display()))?;
    ensure!(
        actual_bytes == bytes && actual_hash == sha256,
        "{} does not match its raw manifest",
        path.display(),
    );
    Ok(())
}

fn parse_cell(spec: &str) -> Result<GaiaDr4Cell> {
    let (order, pixel) = spec.split_once('/').context("expected ORDER/PIXEL")?;
    let cell = GaiaDr4Cell {
        order: order.parse()?,
        pixel: pixel.parse()?,
    };
    cell.source_ids().context("invalid Gaia HEALPix cell")?;
    Ok(cell)
}

fn read_partitions(
    root: &Path,
    cell: Option<GaiaDr4Cell>,
    product: &str,
) -> Result<Vec<(PathBuf, SourcePartition)>> {
    let mut partitions = Vec::new();
    for order in fs::read_dir(root)? {
        let order = order?;
        if !order.file_type()?.is_dir()
            || !order.file_name().to_string_lossy().starts_with("order-")
        {
            continue;
        }
        for pixel in fs::read_dir(order.path())? {
            let pixel = pixel?;
            if pixel.file_type()?.is_dir()
                && pixel.file_name().to_string_lossy().starts_with("pixel-")
            {
                let path = pixel.path();
                // Skip other NESTED cells before opening thousands of manifests.
                if let Some(c) = cell {
                    let order: u8 =
                        order.file_name().to_string_lossy()["order-".len()..].parse()?;
                    let pixel: u64 =
                        pixel.file_name().to_string_lossy()["pixel-".len()..].parse()?;
                    let range = GaiaDr4Cell { order, pixel }
                        .source_ids()
                        .context("invalid partition directory")?;
                    let wanted = c.source_ids().unwrap();
                    if range.end <= wanted.start || range.start >= wanted.end {
                        continue;
                    }
                }
                let manifest = path.join(format!("{product}.json"));
                // A downloader can leave a directory for a parent that it split.
                if manifest.is_file() {
                    partitions.push((
                        path.join(format!("{product}.csv")),
                        read_json::<SourcePartition>(&manifest)?,
                    ));
                }
            }
        }
    }
    let selected = cell
        .map(|c| c.source_ids().unwrap())
        .unwrap_or(0..END_OF_SKY);
    partitions.retain(|(_, part)| {
        part.source_id_max_exclusive > selected.start && part.source_id_min_inclusive < selected.end
    });
    partitions.sort_unstable_by_key(|(_, partition)| partition.source_id_min_inclusive);
    let max_mag = partitions
        .first()
        .context("no Gaia DR4 source partitions")?
        .1
        .max_mag;
    let mut end = selected.start;
    for (path, part) in &partitions {
        ensure!(
            part.release == "Gaia DR4"
                && part.epoch == GaiaDr4Star::EPOCH
                && part.max_mag.is_finite()
                && part.max_mag == max_mag
                && part.source_id_min_inclusive == end
                && part.source_id_max_exclusive > end
                && part.source_id_max_exclusive <= selected.end,
            "invalid, overlapping, or incomplete source-ID coverage at {}",
            path.display(),
        );
        end = part.source_id_max_exclusive;
    }
    ensure!(
        end == selected.end,
        "raw partitions do not cover the requested region"
    );
    Ok(partitions)
}

fn read_spectra(dirs: &[PathBuf]) -> Result<HashMap<u64, GaiaDr4Spectrum>> {
    let mut spectra = HashMap::new();
    for directory in dirs {
        let manifest: XpPartition = read_json(&directory.join("xp.json"))?;
        let grid = GaiaDr4Spectrum::WAVELENGTHS_NM;
        ensure!(
            manifest.release == "Gaia DR4"
                && manifest.product == "xp_continuous_mean_spectrum"
                && manifest.wavelengths_nm == grid,
            "{} is not a Gaia DR4 XP partition on the Seiza wavelength grid",
            directory.display(),
        );
        let path = directory.join("xp.jsonl");
        verify(&path, manifest.bytes, &manifest.sha256)?;
        let mut count = 0;
        for line in BufReader::new(File::open(&path)?).lines() {
            let row: XpRow = serde_json::from_str(&line?)?;
            ensure!(
                row.flux.len() == grid.len() && row.flux_error.len() == grid.len(),
                "invalid XP sample count for source {}",
                row.source_id,
            );
            ensure!(
                spectra
                    .insert(
                        row.source_id,
                        GaiaDr4Spectrum {
                            flux: row.flux,
                            flux_error: row.flux_error
                        }
                    )
                    .is_none(),
                "repeated XP source {}",
                row.source_id,
            );
            count += 1;
        }
        ensure!(
            count == manifest.expected_spectra,
            "{} has an incomplete XP partition",
            path.display()
        );
    }
    Ok(spectra)
}

#[derive(clap::Args)]
pub(crate) struct XpPackArgs {
    /// Order-3 NESTED pixel of the spectra.
    #[arg(long)]
    pixel: u64,
    /// Directory with verified xp.json and xp.jsonl, repeatable.
    #[arg(long, required = true)]
    xp: Vec<PathBuf>,
    /// Destination for the optional XP pack.
    #[arg(long)]
    output: PathBuf,
}

pub(crate) fn build_xp_pack(args: XpPackArgs) -> Result<()> {
    let rows = read_spectra(&args.xp)?.into_iter().collect();
    let dir = args
        .output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut staging = tempfile::NamedTempFile::new_in(dir)?;
    write_xp_pack(BufWriter::new(staging.as_file_mut()), args.pixel, &rows)?;
    staging.persist_noclobber(&args.output)?;
    crate::common::wrote(&args.output, format_args!("{} DR4 XP spectra", rows.len()));
    Ok(())
}

pub(crate) fn build_bundle(args: BundleArgs) -> Result<()> {
    ensure!(
        !args.output.exists(),
        "{} already exists",
        args.output.display()
    );
    let partitions = read_partitions(&args.input, args.cell, "science")?;
    let mut spectra = read_spectra(&args.xp)?;
    let spectra_count = spectra.len();
    let max_mag = partitions[0].1.max_mag;
    let epoch = GaiaDr4Star::EPOCH;
    let mut sidecars = if let Some(path) = &args.hipparcos {
        let mut distances = StarDistanceCatalogBuilder::new(BANDS, epoch, max_mag, DISTANCES);
        let hipparcos = crate::build_data::add_hipparcos_distances(path, epoch, &mut distances)?;
        ensure!(
            hipparcos > 0,
            "{} contains no Hipparcos magnitudes",
            path.display()
        );
        Some((
            TileSetBuilder::new(BANDS, epoch, GAIA),
            distances,
            hipparcos,
        ))
    } else {
        None
    };
    let total_sources: usize = partitions.iter().map(|(_, part)| part.sources).sum();
    ensure!(total_sources > 0, "bundle has no Gaia sources");
    let parent = args
        .output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let staging = tempfile::tempdir_in(parent)?;
    let mut compact = if args.compact {
        Some(GaiaDr4CompactBuilder::new(
            tempfile::tempfile_in(parent)?,
            args.cell,
            max_mag,
        )?)
    } else {
        None
    };
    let mut xp_packs =
        std::collections::BTreeMap::<u64, std::collections::BTreeMap<u64, GaiaDr4Spectrum>>::new();
    let mut total = 0;
    let mut stars = Vec::with_capacity(if args.compact { 0 } else { total_sources });
    for (index, (path, part)) in partitions.iter().enumerate() {
        verify(path, part.bytes, &part.sha256)?;
        let mut csv = csv::Reader::from_path(path)?;
        let mut previous = 0;
        let before = total;
        for row in csv.deserialize::<SourceRow>() {
            let row = row.with_context(|| format!("could not decode {}", path.display()))?;
            let id = row.source_id;
            ensure!(
                id > previous
                    && (part.source_id_min_inclusive..part.source_id_max_exclusive).contains(&id)
                    && row.ref_epoch == epoch
                    && row.phot_g_mean_mag.is_finite()
                    && row.phot_g_mean_mag <= max_mag
                    && (0.0..360.0).contains(&row.ra)
                    && (-90.0..=90.0).contains(&row.dec),
                "invalid or repeated Gaia source {id} in {}",
                path.display(),
            );
            previous = id;
            let mut xp = spectra.remove(&id);
            ensure!(
                xp.is_none()
                    || matches!(row.has_xp.to_ascii_lowercase().as_str(), "true" | "t" | "1"),
                "spectrum for source {id} is marked unavailable in Gaia DR4",
            );
            let distance_pc = row
                .distance_gspphot
                .filter(|value| value.is_finite() && *value > 0.0);
            if args.compact
                && let Some(samples) = xp.take()
            {
                xp_packs.entry(id >> 53).or_default().insert(id, samples);
            }
            let star = row.into_star(xp);
            if let Some((solver, distances, _)) = &mut sidecars {
                solver.add_moving(star.ra, star.dec, star.g, star.pmra.zip(star.pmdec));
                distances.add(DistanceStar {
                    ra: star.ra,
                    dec: star.dec,
                    mag: star.g,
                    distance_pc: distance_pc.map(f64::from),
                    hipparcos: false,
                });
            }
            stars.push(star);
            total += 1;
        }
        ensure!(
            total - before == part.sources,
            "{} has an incomplete source partition",
            path.display()
        );
        if let Some(writer) = compact.as_mut() {
            writer.add_partition(std::mem::take(&mut stars))?;
        }
        if (index + 1) % 32 == 0 || index + 1 == partitions.len() {
            println!(
                "Read {}/{} raw partitions ({} Gaia sources)",
                index + 1,
                partitions.len(),
                total
            );
        }
    }
    ensure!(
        spectra.is_empty(),
        "XP input includes sources outside the source partitions"
    );

    let science_path = staging.path().join("gaia-dr4.bin");
    let stars_path = staging.path().join("stars-gaia.bin");
    let motions_path = ProperMotions::path_for(&stars_path);
    let distances_path = staging.path().join("star-distances.bin");
    println!("Writing Gaia DR4 science catalog");
    let science = BufWriter::new(File::create(&science_path)?);
    if let Some(writer) = compact {
        writer.write_to(science)?;
        if !xp_packs.is_empty() {
            let dir = science_path.with_extension("xp");
            fs::create_dir(&dir)?;
            for (pixel, pack) in xp_packs {
                write_xp_pack(
                    BufWriter::new(File::create(dir.join(format!("pixel-{pixel:08}.bin")))?),
                    pixel,
                    &pack,
                )?;
            }
        }
    } else if let Some(cell) = args.cell {
        GaiaDr4Catalog::write_cell(science, cell, max_mag, stars)?;
    } else {
        GaiaDr4Catalog::write_regional(
            science,
            GaiaDr4Cone {
                ra: 0.0,
                dec: 0.0,
                radius_deg: 180.0,
                max_mag,
            },
            stars,
        )?;
    }
    ensure!(
        GaiaDr4Catalog::open(&science_path)?.validate_regional()? == total_sources,
        "science catalog count does not match the source partitions"
    );
    let Some((solver, distances, hipparcos)) = sidecars else {
        fs::rename(staging.path(), &args.output)?;
        crate::common::wrote(
            &args.output,
            format_args!("{total_sources} regional non-XP science sources"),
        );
        return Ok(());
    };
    println!("Writing solver tiles and the parallax catalog");
    solver.write_with_motions(&stars_path, &motions_path)?;
    distances.write_to(&distances_path)?;

    let stars = TileCatalog::open(&stars_path)?;
    stars.validate()?;
    ProperMotions::open(&motions_path, &stars)?;
    ensure!(
        stars.star_count() == total_sources as u64,
        "solver catalog count does not match the source partitions"
    );
    ensure!(
        StarDistanceCatalog::open(&distances_path)?.star_count()
            == total_sources as u64 + hipparcos,
        "parallax catalog count does not match the Gaia and Hipparcos inputs"
    );

    let blind_path = staging.path().join(format!("blind-gaia{max_mag}.idx"));
    println!("Building blind-solver index to G {max_mag}");
    crate::build_blind_index_command(&stars_path, &blind_path, max_mag, 6.0, args.compact)?;
    seiza::blind::BlindIndex::open(&blind_path)?.validate()?;
    fs::rename(staging.path(), &args.output)?;
    crate::common::wrote(
        &args.output,
        format_args!(
            "{total_sources} Gaia DR4 sources to G {max_mag}, {spectra_count} XP spectra, {hipparcos} Hipparcos stars"
        ),
    );
    Ok(())
}

#[derive(clap::Args)]
pub(crate) struct ExtensionArgs {
    /// Verified solver partitions for 17 < G ≤ 20.
    #[arg(long)]
    input: PathBuf,
    /// Complete NESTED cell to pack.
    #[arg(long, value_parser = parse_cell)]
    cell: GaiaDr4Cell,
    #[arg(long)]
    output: PathBuf,
}

#[derive(Deserialize)]
struct SolverRow {
    source_id: u64,
    ref_epoch: f64,
    ra: f64,
    dec: f64,
    phot_g_mean_mag: f64,
}

pub(crate) fn build_extension(args: ExtensionArgs) -> Result<()> {
    let mut builder = TileSetBuilder::new(BANDS, GaiaDr4Star::EPOCH, GAIA);
    for (path, part) in read_partitions(&args.input, Some(args.cell), "solver")? {
        ensure!(
            part.max_mag == 20. && part.min_mag_exclusive == Some(17.),
            "expected the G17 to G20 extension"
        );
        verify(&path, part.bytes, &part.sha256)?;
        let mut previous = None;
        let before = builder.star_count();
        for row in csv::Reader::from_path(&path)?.deserialize::<SolverRow>() {
            let row = row?;
            ensure!(
                previous.is_none_or(|id| id < row.source_id)
                    && (part.source_id_min_inclusive..part.source_id_max_exclusive)
                        .contains(&row.source_id)
                    && row.ref_epoch == GaiaDr4Star::EPOCH
                    && (0.0..360.).contains(&row.ra)
                    && (-90.0..=90.).contains(&row.dec)
                    && row.phot_g_mean_mag > 17.
                    && row.phot_g_mean_mag <= 20.,
                "invalid solver source {} in {}",
                row.source_id,
                path.display()
            );
            builder.add(row.ra, row.dec, row.phot_g_mean_mag as f32);
            previous = Some(row.source_id);
        }
        ensure!(
            builder.star_count() - before == part.sources as u64,
            "solver partition count mismatch"
        );
    }
    let file = tempfile::NamedTempFile::new_in(
        args.output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    builder.write_to(file.path())?;
    TileCatalog::open(file.path())?.validate()?;
    file.persist_noclobber(args.output)?;
    Ok(())
}
