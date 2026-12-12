mod archive;
mod calibration;

use super::GaiaDr4Spectrum;
use archive::{ARCHIVE, ArchiveFile};
use futures_util::{StreamExt, TryStreamExt, stream};
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// A live Gaia DR4 XP request could not complete.
#[derive(Debug, thiserror::Error)]
pub enum GaiaDr4XpError {
    /// The identifier falls outside Gaia's source-ID range.
    #[error("invalid Gaia DR4 source ID {0}")]
    InvalidSource(u64),
    /// The archive request failed.
    #[error("Gaia DR4 XP request failed: {0}")]
    Http(#[from] reqwest::Error),
    /// The archive returned an unrecognized layout or an invalid spectrum.
    #[error("invalid Gaia DR4 XP archive data: {0}")]
    Archive(String),
    /// The operating system could not provide a local cache path.
    #[error("could not determine the Seiza cache directory")]
    NoCache,
    /// Reading or writing the local cache failed.
    #[error("Gaia DR4 XP cache: {0}")]
    Cache(#[from] io::Error),
    /// A background Parquet reader did not finish.
    #[error("Gaia DR4 XP reader did not finish: {0}")]
    Worker(#[from] tokio::task::JoinError),
}

/// On-demand Gaia DR4 mean XP spectra on the same grid as Seiza's offline packs.
#[derive(Clone, Debug)]
pub struct GaiaDr4XpClient {
    http: reqwest::Client,
    cache: PathBuf,
}

impl GaiaDr4XpClient {
    /// Use Seiza's standard per-user storage for live spectra and the archive inventory.
    pub fn new() -> Result<Self, GaiaDr4XpError> {
        let dirs = directories::ProjectDirs::from("fyi", "Seiza", "seiza")
            .ok_or(GaiaDr4XpError::NoCache)?;
        Self::with_cache_dir(dirs.cache_dir().join("gaia-xp"))
    }

    /// Use a caller's local cache directory for XP obtained from the Gaia archive.
    pub fn with_cache_dir(cache: impl AsRef<Path>) -> Result<Self, GaiaDr4XpError> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("Seiza/", env!("CARGO_PKG_VERSION")))
            .timeout(Duration::from_secs(45))
            .build()?;
        Ok(Self {
            http,
            cache: cache
                .as_ref()
                .join("native-dr4-330-1050-10nm-gaiaxpy-3.0.0"),
        })
    }

    /// Return each requested spectrum available in the local cache or ESA archive.
    /// A source absent from a successful archive lookup has no entry.
    /// Archive failures return an error, so callers can distinguish them from missing data.
    pub async fn spectra(
        &self,
        source_ids: &[u64],
    ) -> Result<BTreeMap<u64, GaiaDr4Spectrum>, GaiaDr4XpError> {
        let ids: BTreeSet<_> = source_ids.iter().copied().collect();
        if let Some(&id) = ids.iter().find(|&&id| id == 0 || id >= 12 << 59) {
            return Err(GaiaDr4XpError::InvalidSource(id));
        }
        let mut spectra = BTreeMap::new();
        let mut missing = Vec::new();
        for id in ids {
            match tokio::fs::read(self.cache.join(format!("{id}.json"))).await {
                Ok(bytes) => {
                    let record: GaiaDr4Spectrum = serde_json::from_slice(&bytes)
                        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
                    let samples = GaiaDr4Spectrum::WAVELENGTHS_NM.len();
                    if record.flux.len() != samples || record.flux_error.len() != samples {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "invalid cached XP length",
                        )
                        .into());
                    }
                    spectra.insert(id, record);
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => missing.push(id),
                Err(error) => return Err(error.into()),
            }
        }
        if missing.is_empty() {
            return Ok(spectra);
        }

        tokio::fs::create_dir_all(&self.cache).await?;
        let path = self.cache.join("xp-file-sizes.txt");
        let inventory = match tokio::fs::read_to_string(&path).await {
            Ok(inventory) => inventory,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                let inventory = self
                    .http
                    .get(format!("{ARCHIVE}_data_file_sizes.txt"))
                    .send()
                    .await?
                    .error_for_status()?
                    .text()
                    .await?;
                // Validate before keeping the upstream inventory for later lookups.
                ArchiveFile::for_sources(&inventory, &missing)?;
                write_cache(&path, inventory.as_bytes())?;
                inventory
            }
            Err(error) => return Err(error.into()),
        };
        let files = ArchiveFile::for_sources(&inventory, &missing)?;
        let mut tasks = stream::iter(files.into_iter().map(|file| {
            let http = self.http.clone();
            let runtime = tokio::runtime::Handle::current();
            async move { tokio::task::spawn_blocking(move || file.read(http, runtime)).await? }
        }))
        .buffer_unordered(4);
        while let Some(found) = tasks.try_next().await? {
            for (id, record) in found {
                if spectra.insert(id, record.clone()).is_some() {
                    return Err(GaiaDr4XpError::Archive(format!(
                        "duplicate XP spectrum for {id}"
                    )));
                }
                let bytes = serde_json::to_vec(&record).map_err(io::Error::other)?;
                write_cache(&self.cache.join(format!("{id}.json")), &bytes)?;
            }
        }
        Ok(spectra)
    }
}

fn write_cache(path: &Path, bytes: &[u8]) -> io::Result<()> {
    use std::io::Write;
    let mut temporary = tempfile::NamedTempFile::new_in(path.parent().expect("cache directory"))?;
    temporary.write_all(bytes)?;
    temporary.persist(path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cached_spectra_are_returned_without_an_inventory() {
        let directory = tempfile::tempdir().unwrap();
        let client = GaiaDr4XpClient::with_cache_dir(directory.path()).unwrap();
        assert!(client.spectra(&[]).await.unwrap().is_empty());
        let id = 1522216674051228544;
        let record = GaiaDr4Spectrum {
            flux: vec![Some(1e-17); GaiaDr4Spectrum::WAVELENGTHS_NM.len()],
            flux_error: vec![None; GaiaDr4Spectrum::WAVELENGTHS_NM.len()],
        };
        std::fs::create_dir_all(&client.cache).unwrap();
        write_cache(
            &client.cache.join(format!("{id}.json")),
            &serde_json::to_vec(&record).unwrap(),
        )
        .unwrap();

        assert_eq!(
            client.spectra(&[id, id]).await.unwrap(),
            BTreeMap::from([(id, record)])
        );
        assert!(matches!(
            client.spectra(&[id, 0]).await,
            Err(GaiaDr4XpError::InvalidSource(0))
        ));
        assert!(!client.cache.join("xp-file-sizes.txt").exists());
    }
}
