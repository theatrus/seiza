mod archive;
mod calibration;

use super::{GaiaDr4Spectrum, xp::Packs};
use archive::{ARCHIVE, ArchiveFile};
use futures_util::{StreamExt, TryStreamExt, stream};
use seiza_download::{CachePolicy, CatalogManager};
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
    /// A hosted XP pack or its manifest could not be read or verified.
    #[error(transparent)]
    Download(#[from] seiza_download::Error),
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

    /// Find XP by source ID in local catalogs and the per-source cache, then in
    /// Seiza's published packs, then at ESA for IDs still missing.
    /// A source absent from a successful lookup has no entry.
    /// Transfer and verification failures return an error.
    pub async fn spectra(
        &self,
        source_ids: &[u64],
    ) -> Result<BTreeMap<u64, GaiaDr4Spectrum>, GaiaDr4XpError> {
        self.resolve(
            source_ids
                .iter()
                .map(|&id| (id, f32::NEG_INFINITY))
                .collect(),
            None,
        )
        .await
    }

    pub(super) async fn resolve(
        &self,
        mut missing: BTreeMap<u64, f32>,
        manager: Option<&CatalogManager>,
    ) -> Result<BTreeMap<u64, GaiaDr4Spectrum>, GaiaDr4XpError> {
        if let Some(&id) = missing.keys().find(|&&id| id == 0 || id >= 12 << 59) {
            return Err(GaiaDr4XpError::InvalidSource(id));
        }
        let mut spectra = BTreeMap::new();
        for id in missing.keys().copied().collect::<Vec<_>>() {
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
                    missing.remove(&id);
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => (),
                Err(error) => return Err(error.into()),
            }
        }
        if missing.is_empty() {
            return Ok(spectra);
        }

        for dir in crate::data_paths::search_dirs() {
            let pixels: BTreeSet<_> = missing.keys().map(|id| id >> 53).collect();
            let mut paths = Vec::new();
            let mut pilots = Vec::new();
            for pixel in pixels {
                let path = dir.join(format!("gaia-dr4-xp-pixel-{pixel:08}.bin"));
                if path.is_file() {
                    paths.push(path);
                } else {
                    let path = dir
                        .join("gaia-dr4.xp")
                        .join(format!("pixel-{pixel:08}.bin"));
                    if path.is_file() {
                        pilots.push(path);
                    }
                }
            }
            let flat_count = paths.len();
            paths.extend(pilots);
            if !paths.is_empty() {
                read_packs(paths, flat_count, &mut missing, &mut spectra)?;
            }
            if missing.is_empty() {
                return Ok(spectra);
            }
        }

        let default;
        let manager = match manager {
            Some(manager) => manager,
            None => {
                default = CatalogManager::builder().build()?;
                &default
            }
        };
        let mut brightest = BTreeMap::new();
        for (&id, &g) in &missing {
            brightest
                .entry((id >> 53) as u16)
                .and_modify(|value: &mut f32| *value = value.min(g))
                .or_insert(g);
        }
        let paths = manager.ensure_dr4_xp(&brightest).await?;
        if !paths.is_empty() {
            let flat_count = paths.len();
            read_packs(paths, flat_count, &mut missing, &mut spectra)?;
        }
        if missing.is_empty() || manager.cache_policy() == CachePolicy::OfflineOnly {
            return Ok(spectra);
        }

        let missing: Vec<_> = missing.into_keys().collect();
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

fn read_packs(
    paths: Vec<PathBuf>,
    flat_count: usize,
    missing: &mut BTreeMap<u64, f32>,
    spectra: &mut BTreeMap<u64, GaiaDr4Spectrum>,
) -> io::Result<()> {
    let packs = Packs::from_paths(paths, flat_count)?;
    for id in missing.keys().copied().collect::<Vec<_>>() {
        if let Some(spectrum) = packs.get(id)? {
            spectra.insert(id, spectrum);
            missing.remove(&id);
        }
    }
    Ok(())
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
    async fn hosted_pack_resolves_a_source_before_the_archive() {
        use seiza_download::{
            BundleManifest, BundleManifestDocument, CatalogProduct, ManifestFile,
        };
        use sha2::{Digest, Sha256};
        use std::fmt::Write;

        let directory = tempfile::tempdir().unwrap();
        let client = GaiaDr4XpClient::with_cache_dir(directory.path()).unwrap();
        let hosted = directory.path().join("hosted");
        let id = 1;
        let name = "gaia-dr4-xp-pixel-00000000.bin";
        let record = GaiaDr4Spectrum {
            flux: vec![Some(1.0); GaiaDr4Spectrum::WAVELENGTHS_NM.len()],
            flux_error: vec![Some(0.0); GaiaDr4Spectrum::WAVELENGTHS_NM.len()],
        };
        let mut contents = Vec::new();
        super::super::write_xp_pack(&mut contents, 0, &BTreeMap::from([(id, record.clone())]))
            .unwrap();
        let mut sha = String::with_capacity(64);
        for byte in Sha256::digest(&contents) {
            write!(sha, "{byte:02x}").unwrap();
        }
        let object = hosted.join("objects").join(&sha).join(name);
        std::fs::create_dir_all(object.parent().unwrap()).unwrap();
        std::fs::write(object, &contents).unwrap();
        let mut files: Vec<_> = seiza_download::REQUIRED_BUNDLE_FILES
            .iter()
            .map(|&name| ManifestFile {
                name: name.into(),
                key: Some(format!("artifacts/{sha}/{name}")),
                bytes: 1,
                sha256: sha.clone(),
            })
            .collect();
        files.push(ManifestFile {
            name: name.into(),
            key: Some(format!("artifacts/{sha}/{name}")),
            bytes: contents.len() as u64,
            sha256: sha,
        });
        let document = BundleManifestDocument {
            manifest: BundleManifest {
                version: "catalog-bundle-v4-test".into(),
                files,
            },
            transports: Vec::new(),
            products: BTreeMap::from([(
                "xp-0".into(),
                CatalogProduct {
                    description: "Test XP pack".into(),
                    formats: vec!["SEIZAXP1".into()],
                    files: vec![name.into()],
                    max_g: Some(20),
                    healpix_order3_pixel: Some(0),
                    url: None,
                    sources: None,
                    spectra: Some(1),
                },
            )]),
        };
        let path = hosted.join("manifests/catalog-bundle-v6.json");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, serde_json::to_vec(&document).unwrap()).unwrap();

        // This cached inventory makes any attempted ESA lookup fail locally.
        std::fs::create_dir_all(&client.cache).unwrap();
        std::fs::write(client.cache.join("xp-file-sizes.txt"), "invalid inventory").unwrap();
        let manager = |policy| {
            CatalogManager::builder()
                .cache_dir(&hosted)
                .policy(policy)
                .build()
                .unwrap()
        };
        let online = manager(CachePolicy::PreferCached);
        let found = client
            .resolve(BTreeMap::from([(id, 20.0)]), Some(&online))
            .await
            .unwrap();
        assert_eq!(found, BTreeMap::from([(id, record)]));
        let mixed = BTreeMap::from([(id, 20.0), (2, 20.0)]);
        assert!(matches!(
            client.resolve(mixed.clone(), Some(&online)).await,
            Err(GaiaDr4XpError::Archive(_))
        ));
        let offline = manager(CachePolicy::OfflineOnly);
        assert_eq!(client.resolve(mixed, Some(&offline)).await.unwrap(), found);
    }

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
