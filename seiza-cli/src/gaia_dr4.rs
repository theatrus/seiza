use anyhow::{Context, Result};
use seiza::catalog::gaia_dr4::{GaiaDr4Catalog, GaiaDr4Cone, GaiaDr4Star};
use std::io::{BufRead, BufReader, BufWriter};
use std::path::Path;

mod bundle;
pub(crate) use bundle::{
    BundleArgs, ExtensionArgs, XpPackArgs, build_bundle, build_extension, build_xp_pack,
};

#[derive(clap::Args)]
pub(crate) struct ConeArgs {
    /// Right ascension in degrees.
    #[arg(long, allow_negative_numbers = true)]
    ra: f64,
    /// Declination in degrees.
    #[arg(long, allow_negative_numbers = true)]
    dec: f64,
    /// Cone radius in degrees.
    #[arg(long)]
    radius_deg: f64,
    /// Faint Gaia G magnitude limit.
    #[arg(long, default_value_t = 20.0, allow_negative_numbers = true)]
    max_mag: f32,
}

impl From<ConeArgs> for GaiaDr4Cone {
    fn from(args: ConeArgs) -> Self {
        Self {
            ra: args.ra,
            dec: args.dec,
            radius_deg: args.radius_deg,
            max_mag: args.max_mag,
        }
    }
}

pub(crate) fn build(input: &Path, output: &Path) -> Result<()> {
    let file = std::fs::File::open(input)
        .with_context(|| format!("could not open {}", input.display()))?;
    let mut lines = BufReader::new(file).lines();
    let header = lines.next().context("missing Gaia DR4 coverage")??;
    let coverage = serde_json::from_str(&header).context("invalid Gaia DR4 coverage")?;
    let stars = lines
        .enumerate()
        .map(|(index, line)| {
            serde_json::from_str::<GaiaDr4Star>(&line?)
                .with_context(|| format!("invalid Gaia DR4 source at line {}", index + 2))
        })
        .collect::<Result<Vec<_>>>()?;
    let count = stars.len();
    let directory = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut staging = tempfile::NamedTempFile::new_in(directory)?;
    GaiaDr4Catalog::write_regional(BufWriter::new(staging.as_file_mut()), coverage, stars)?;
    staging.persist(output)?;
    crate::common::wrote(output, format_args!("{count} Gaia DR4 sources"));
    Ok(())
}

pub(crate) fn query(data: &Path, cone: GaiaDr4Cone, fetch_xp: bool) -> Result<()> {
    let catalog =
        GaiaDr4Catalog::open(data).with_context(|| format!("could not open {}", data.display()))?;
    let rows = if fetch_xp {
        let manager = seiza_download::CatalogManager::builder().build()?;
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(catalog.cone_search_with_xp(cone, &manager))?
    } else {
        catalog.cone_search(cone)?
    };
    serde_json::to_writer(
        std::io::stdout().lock(),
        &serde_json::json!({
            "coverage": catalog.coverage(),
            "healpixCell": catalog.cell(),
            "epoch": GaiaDr4Star::EPOCH,
            "wavelengthsNm": seiza::catalog::gaia_dr4::GaiaDr4Spectrum::WAVELENGTHS_NM.as_slice(),
            "stars": rows,
        }),
    )?;
    println!();
    Ok(())
}

pub(crate) fn live_xp(source_ids: &[u64]) -> Result<()> {
    use seiza::catalog::gaia_dr4::{GaiaDr4Spectrum, GaiaDr4XpClient};

    let client = GaiaDr4XpClient::new()?;
    let spectra = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(client.spectra(source_ids))?;
    serde_json::to_writer(
        std::io::stdout().lock(),
        &serde_json::json!({
            "wavelengthsNm": GaiaDr4Spectrum::WAVELENGTHS_NM.as_slice(),
            "spectra": spectra,
        }),
    )?;
    println!();
    Ok(())
}
