use crate::bundle;
use crate::error::io;
use crate::hosted::{Hosted, HostedManifest, scoped_manifest_file};
use crate::{
    BundleManifestDocument, CatalogSet, DEFAULT_BUNDLE_BASE_URL, DR3_BUNDLE_BASE_URL, Dataset,
    Error, LEGACY_V2_BUNDLE_BASE_URL, Result,
};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Controls when the small hosted bundle manifest may use the cached copy.
/// Catalog artifacts themselves are immutable and content-addressed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CachePolicy {
    /// Never access the network.
    OfflineOnly,
    /// Use any valid cached manifest, fetching only when none exists.
    PreferCached,
    /// Refresh a cached manifest after the given age. A stale manifest remains
    /// usable when the refresh fails.
    RefreshIfOlderThan(Duration),
    /// Require a fresh manifest from the server.
    ForceRefresh,
}

impl Default for CachePolicy {
    fn default() -> Self {
        Self::RefreshIfOlderThan(Duration::from_secs(24 * 60 * 60))
    }
}

/// Observable cache and transfer activity. Libraries do not print; callers
/// can translate these events into logs, progress bars, or UI state.
///
/// It serializes with its kind under `event`, spelt in kebab case, beside its
/// fields: `{"event": "download-progress", "name": …, "downloaded": …}`. The
/// C ABI and Python hand that to a host's progress callback.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(tag = "event", rename_all = "kebab-case")]
pub enum DownloadEvent {
    FetchingManifest {
        url: String,
    },
    UsingCachedManifest {
        version: String,
        stale: bool,
    },
    CacheHit {
        name: String,
        path: PathBuf,
    },
    DownloadStarted {
        name: String,
        bytes: u64,
    },
    DownloadProgress {
        name: String,
        /// Transferred bytes: encoded bytes for a compressed transport.
        downloaded: u64,
        /// Total transfer size in bytes.
        total: u64,
        /// Bytes written to the local file so far. Equal to `downloaded` for
        /// an uncompressed transfer; ahead of it while decompressing.
        written: u64,
    },
    DownloadComplete {
        name: String,
        path: PathBuf,
    },
    /// A cached artifact is being exhaustively re-hashed by `verify`.
    Verifying {
        name: String,
    },
    /// A verified cache object is being linked or copied into the output
    /// directory by `materialize`.
    Installing {
        name: String,
        path: PathBuf,
    },
    /// The artifact is in place in the output directory.
    InstallComplete {
        name: String,
        path: PathBuf,
    },
}

/// One verified immutable artifact in the local cache.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CatalogArtifact {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
    pub path: PathBuf,
}

/// Paths for a coherent manifest version. Pass these directly to `seiza`'s
/// memory-mapped catalog readers to avoid an extra copy.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CatalogBundle {
    pub version: String,
    artifacts: BTreeMap<String, CatalogArtifact>,
}

impl CatalogBundle {
    pub fn path(&self, dataset: Dataset) -> Result<&Path> {
        self.path_by_name(dataset.file_name())
    }

    pub fn path_by_name(&self, name: &str) -> Result<&Path> {
        self.artifacts
            .get(name)
            .map(|artifact| artifact.path.as_path())
            .ok_or_else(|| Error::MissingArtifact(name.into()))
    }

    pub fn artifacts(&self) -> impl ExactSizeIterator<Item = &CatalogArtifact> {
        self.artifacts.values()
    }

    /// Exhaustively re-hash the selected cached artifacts. Normal `ensure`
    /// calls intentionally use only manifest size metadata on cache hits.
    pub async fn verify(&self) -> Result<()> {
        self.verify_with(|_| {}).await
    }

    /// Like [`verify`](Self::verify), but reports a [`DownloadEvent::Verifying`]
    /// per artifact and re-hashes all artifacts concurrently. Each artifact's
    /// hash runs on the blocking pool, so distinct files hash in parallel.
    pub async fn verify_with<F>(&self, report: F) -> Result<()>
    where
        F: Fn(DownloadEvent) + Send + Sync,
    {
        use futures_util::stream::{FuturesUnordered, StreamExt};

        let report = &report;
        let mut pending = self
            .artifacts
            .values()
            .map(|artifact| async move {
                report(DownloadEvent::Verifying {
                    name: artifact.name.clone(),
                });
                bundle::verify_file(
                    &artifact.path,
                    artifact.bytes,
                    &artifact.sha256,
                    &artifact.name,
                )
                .await
            })
            .collect::<FuturesUnordered<_>>();
        while let Some(result) = pending.next().await {
            result?;
        }
        Ok(())
    }

    /// Place the selected artifacts into the CLI-compatible flat directory.
    /// Applications should normally consume the cache paths directly.
    pub async fn materialize(&self, output: impl AsRef<Path>) -> Result<Vec<PathBuf>> {
        self.materialize_with(output, |_| {}).await
    }

    /// Like [`materialize`](Self::materialize), but reports install progress.
    ///
    /// Cache objects are immutable and were SHA-256 verified when downloaded.
    /// Installation hard-links them into the output directory — sharing the
    /// verified inode, so no bytes are copied and nothing is re-hashed. Across
    /// filesystems it falls back to a byte copy, which is then re-verified
    /// because the copy does not share the source's proven integrity.
    ///
    /// An existing output file is left untouched only when it is a hard link to
    /// the current cache object (proven by inode identity, not by size alone).
    /// A same-size but independent file — a stale or corrupt copy — is not that
    /// inode, so it is reinstalled rather than trusted. Identity is only checked
    /// on Unix (see `bundle::is_same_file`); elsewhere every call reinstalls,
    /// which re-links without re-hashing and is therefore still cheap.
    pub async fn materialize_with<F>(
        &self,
        output: impl AsRef<Path>,
        report: F,
    ) -> Result<Vec<PathBuf>>
    where
        F: Fn(DownloadEvent) + Send + Sync,
    {
        let output = output.as_ref();
        tokio::fs::create_dir_all(output)
            .await
            .map_err(|source| io("create directory", output, source))?;
        let mut paths = Vec::with_capacity(self.artifacts.len());

        for artifact in self.artifacts.values() {
            let target = output.join(&artifact.name);
            // Trust an output file only when it is a hard link to the verified
            // cache object — then it is provably byte-identical with no re-hash.
            // A same-size-but-corrupt independent file is not the same inode, so
            // it falls through and is reinstalled. `size_matches` must be checked
            // first: it treats a missing target as a miss, whereas `is_same_file`
            // would surface an I/O error on the fresh-install path.
            if bundle::size_matches(&target, artifact.bytes).await?
                && bundle::is_same_file(&artifact.path, &target).await?
            {
                paths.push(target);
                continue;
            }

            report(DownloadEvent::Installing {
                name: artifact.name.clone(),
                path: target.clone(),
            });
            // Clear any stale or truncated file so the hard link can be created.
            let _ = tokio::fs::remove_file(&target).await;
            // A hard link shares the verified inode; a cross-filesystem copy is
            // fresh, unverified bytes, so re-hash only that case.
            if bundle::hardlink_or_copy(&artifact.path, &target).await? == bundle::Installed::Copied
            {
                bundle::verify_file(&target, artifact.bytes, &artifact.sha256, &artifact.name)
                    .await?;
            }
            report(DownloadEvent::InstallComplete {
                name: artifact.name.clone(),
                path: target.clone(),
            });
            paths.push(target);
        }
        Ok(paths)
    }
}

/// Configures a catalog manager without creating an async runtime.
#[derive(Clone, Debug, Default)]
pub struct CatalogManagerBuilder {
    cache_dir: Option<PathBuf>,
    base_url: Option<String>,
    policy: CachePolicy,
}

impl CatalogManagerBuilder {
    pub fn cache_dir(mut self, cache_dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(cache_dir.into());
        self
    }

    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into().trim_end_matches('/').to_string());
        self
    }

    pub fn policy(mut self, policy: CachePolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn build(self) -> Result<CatalogManager> {
        let use_default = self.base_url.is_none();
        let base_url = self
            .base_url
            .unwrap_or_else(|| DEFAULT_BUNDLE_BASE_URL.into());
        let manifest_file = manifest_cache_file_name(&base_url);
        let hosted = Hosted::new(
            self.cache_dir,
            "catalogs",
            base_url,
            self.policy,
            manifest_file,
        )?;
        let legacy = use_default.then(|| {
            hosted.at_endpoint(
                DR3_BUNDLE_BASE_URL,
                manifest_cache_file_name(DR3_BUNDLE_BASE_URL),
            )
        });
        Ok(CatalogManager { hosted, legacy })
    }
}

/// Async manager for hosted manifests and immutable catalog artifacts.
#[derive(Clone, Debug)]
pub struct CatalogManager {
    hosted: Hosted,
    legacy: Option<Hosted>,
}

/// What a regional Gaia DR4 file holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Dr4RegionalKind {
    /// A sky cell's science catalog: photometry and astrometry.
    Science,
    /// A sky cell's pack of XP spectra.
    Xp,
}

/// A regional Gaia DR4 file the catalog inventory publishes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Dr4RegionalFile {
    /// Order-3 NESTED pixel of the file's sky cell.
    pub pixel: u16,
    /// What the file holds.
    pub kind: Dr4RegionalKind,
    /// Artifact name, as [`CatalogSet::from_names`] takes it.
    pub name: String,
    /// Size of the installed file in bytes.
    pub bytes: u64,
    /// Faintest Gaia G magnitude the file holds, when the inventory gives it.
    pub max_g: Option<u8>,
}

impl CatalogManager {
    pub fn builder() -> CatalogManagerBuilder {
        CatalogManagerBuilder::default()
    }

    pub fn cache_dir(&self) -> &Path {
        &self.hosted.cache_dir
    }

    /// Cache only the published DR4 XP packs covering the given order-3 NESTED
    /// pixels and their brightest requested Gaia G magnitudes. Cells with no
    /// matching published spectra contribute no files.
    pub async fn ensure_dr4_xp(&self, brightest: &BTreeMap<u16, f32>) -> Result<Vec<PathBuf>> {
        if brightest.is_empty() {
            return Ok(Vec::new());
        }
        let (hosted, manifest) = self.dr4_manifest().await?;
        let hosted = &hosted;
        let mut paths = Vec::new();
        for (&pixel, &magnitude) in brightest {
            let name = format!("gaia-dr4-xp-pixel-{pixel:08}.bin");
            let published = manifest.products.values().any(|p| {
                p.healpix_order3_pixel == Some(pixel)
                    && p.max_g.is_none_or(|limit| magnitude <= f32::from(limit))
                    && p.formats.iter().any(|format| format == "SEIZAXP1")
                    && p.files.contains(&name)
            });
            if published {
                let file = manifest
                    .manifest
                    .files
                    .iter()
                    .find(|file| file.name == name)
                    .ok_or_else(|| Error::MissingArtifact(name.clone()))?;
                paths.push(
                    hosted
                        .ensure_file(file, manifest.preferred_transport(&name), &|_| {})
                        .await?,
                );
            }
        }
        Ok(paths)
    }

    /// The endpoint that publishes regional Gaia DR4 files, with its
    /// inventory. A default manager reads the DR4 inventory; a manager given
    /// a base URL reads its own.
    async fn dr4_manifest(&self) -> Result<(Hosted, BundleManifestDocument)> {
        let hosted = if self.legacy.is_some() {
            let url = crate::DR4_G17_BUNDLE_BASE_URL;
            self.hosted.at_endpoint(url, manifest_cache_file_name(url))
        } else {
            self.hosted.clone()
        };
        let manifest = hosted.load_manifest(&|_| {}).await?;
        Ok((hosted, manifest))
    }

    /// The published regional Gaia DR4 files for the given order-3 NESTED
    /// pixels: each cell's science catalog and its XP pack, where the
    /// inventory has them, by pixel and then by name. A host shows a field's
    /// download size from this before it requests the files with
    /// [`CatalogSet::from_names`]. A cell with nothing published contributes
    /// no files.
    pub async fn dr4_regional_files(&self, pixels: &[u16]) -> Result<Vec<Dr4RegionalFile>> {
        if pixels.is_empty() {
            return Ok(Vec::new());
        }
        let manifest = self.dr4_manifest().await?.1;
        let pixels: std::collections::BTreeSet<u16> = pixels.iter().copied().collect();
        let mut files = Vec::new();
        for pixel in pixels {
            for (kind, prefix) in [
                (Dr4RegionalKind::Science, "gaia-dr4-g20-science-pixel-"),
                (Dr4RegionalKind::Xp, "gaia-dr4-xp-pixel-"),
            ] {
                let name = format!("{prefix}{pixel:08}.bin");
                let Some(file) = manifest.manifest.files.iter().find(|f| f.name == name) else {
                    continue;
                };
                let max_g = manifest
                    .products
                    .values()
                    .find(|product| product.files.contains(&name))
                    .and_then(|product| product.max_g);
                files.push(Dr4RegionalFile {
                    pixel,
                    kind,
                    name,
                    bytes: file.bytes,
                    max_g,
                });
            }
        }
        Ok(files)
    }

    pub async fn ensure(&self, set: &CatalogSet) -> Result<CatalogBundle> {
        self.ensure_with(set, |_| {}).await
    }

    pub async fn ensure_with<F>(&self, set: &CatalogSet, report: F) -> Result<CatalogBundle>
    where
        F: Fn(DownloadEvent) + Send + Sync,
    {
        let deep;
        let hosted = match &self.legacy {
            Some(_)
                if set.requested_names().is_some()
                    && (set.contains(Dataset::BlindGaia17.file_name())
                        || set.contains(Dataset::StarsDeepDr4Gaia20.file_name())
                        || set.requested_names().is_some_and(|names| {
                            names.iter().any(|name| crate::is_dr4_regional_file(name))
                        })) =>
            {
                let url = crate::DR4_G17_BUNDLE_BASE_URL;
                deep = self.hosted.at_endpoint(url, manifest_cache_file_name(url));
                &deep
            }
            Some(legacy) if set.requests_dr3_data() => legacy,
            _ => &self.hosted,
        };
        let manifest: BundleManifestDocument = hosted.load_manifest(&report).await?;
        let plan = manifest.manifest.plan(set)?;
        let mut artifacts = BTreeMap::new();

        for file in plan {
            let transport = manifest.preferred_transport(&file.name);
            let path = hosted.ensure_file(&file, transport, &report).await?;
            artifacts.insert(
                file.name.clone(),
                CatalogArtifact {
                    name: file.name,
                    bytes: file.bytes,
                    sha256: file.sha256,
                    path,
                },
            );
        }

        Ok(CatalogBundle {
            version: manifest.manifest.version,
            artifacts,
        })
    }
}

impl HostedManifest for BundleManifestDocument {
    fn parse(json: &[u8]) -> Result<Self> {
        BundleManifestDocument::parse(json)
    }

    fn version(&self) -> &str {
        &self.manifest.version
    }
}

fn manifest_cache_file_name(base_url: &str) -> String {
    if base_url == DEFAULT_BUNDLE_BASE_URL {
        return "catalog-bundle-v5.json".into();
    }
    if base_url == DR3_BUNDLE_BASE_URL {
        return "catalog-bundle-v4.json".into();
    }
    if base_url == LEGACY_V2_BUNDLE_BASE_URL {
        // Preserve the v0.5 cache location for explicitly configured v2 use.
        return "catalog-bundle-v2.json".into();
    }
    scoped_manifest_file("catalog-bundle", base_url)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ManifestFile, ManifestTransport, REQUIRED_BUNDLE_FILES};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    fn sha256(bytes: &[u8]) -> String {
        bundle::sha256_hex(bytes)
    }

    fn cached_manifest(selected_bytes: &[u8]) -> BundleManifestDocument {
        BundleManifestDocument {
            products: Default::default(),
            manifest: crate::BundleManifest {
                version: "catalog-bundle-v4-test".into(),
                files: REQUIRED_BUNDLE_FILES
                    .iter()
                    .enumerate()
                    .map(|(index, &name)| {
                        let bytes = if name == "objects.bin" {
                            selected_bytes.to_vec()
                        } else {
                            vec![index as u8 + 1]
                        };
                        let sha256 = sha256(&bytes);
                        ManifestFile {
                            name: name.into(),
                            key: Some(format!("artifacts/{sha256}/{name}")),
                            bytes: bytes.len() as u64,
                            sha256,
                        }
                    })
                    .collect(),
            },
            transports: Vec::new(),
        }
    }

    #[tokio::test]
    async fn on_demand_xp_selects_only_available_cells_and_magnitudes() {
        let dir = tempfile::tempdir().unwrap();
        let manager = CatalogManager::builder()
            .cache_dir(dir.path())
            .base_url("http://127.0.0.1:1/test")
            .policy(CachePolicy::OfflineOnly)
            .build()
            .unwrap();
        assert!(
            manager
                .ensure_dr4_xp(&BTreeMap::new())
                .await
                .unwrap()
                .is_empty()
        );
        let mut manifest = cached_manifest(b"objects");
        let mut expected = Vec::new();
        for pixel in [168, 304, 450] {
            let name = format!("gaia-dr4-xp-pixel-{pixel:08}.bin");
            let digest = sha256(name.as_bytes());
            manifest.manifest.files.push(ManifestFile {
                key: Some(format!("artifacts/{digest}/{name}")),
                name: name.clone(),
                bytes: name.len() as u64,
                sha256: digest.clone(),
            });
            manifest.products.insert(
                format!("xp-{pixel}"),
                crate::CatalogProduct {
                    description: "Regional XP".into(),
                    formats: vec!["SEIZAXP1".into()],
                    files: vec![name.clone()],
                    max_g: Some(17),
                    healpix_order3_pixel: Some(pixel),
                    url: None,
                    sources: None,
                    spectra: Some(1),
                },
            );
            if pixel == 168 {
                let path = dir.path().join("objects").join(digest).join(&name);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(&path, name.as_bytes()).unwrap();
                expected.push(path);
            }
        }
        let path = manager.hosted.manifest_path();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        // 169 has no XP, 304 is too faint, and the field never requested 450.
        let field = BTreeMap::from([(168, 17.0), (169, 12.0), (304, 19.0)]);
        assert_eq!(manager.ensure_dr4_xp(&field).await.unwrap(), expected);
        // A host lists what is published for a field's cells, with sizes.
        let listed = manager.dr4_regional_files(&[304, 169, 168, 304]).await;
        let name = |pixel| format!("gaia-dr4-xp-pixel-{pixel:08}.bin");
        assert_eq!(
            listed.unwrap(),
            [168, 304].map(|pixel| Dr4RegionalFile {
                pixel,
                kind: Dr4RegionalKind::Xp,
                name: name(pixel),
                bytes: name(pixel).len() as u64,
                max_g: Some(17),
            })
        );
        assert!(manager.dr4_regional_files(&[]).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn offline_cache_hit_does_not_hash_the_artifact() {
        let temp = tempfile::tempdir().unwrap();
        let original = b"object catalog";
        let manifest = cached_manifest(original);
        let manager = CatalogManager::builder()
            .cache_dir(temp.path())
            .base_url("http://127.0.0.1:1/unreachable")
            .policy(CachePolicy::OfflineOnly)
            .build()
            .unwrap();
        let manifest_path = manager.hosted.manifest_path();
        std::fs::create_dir_all(manifest_path.parent().unwrap()).unwrap();
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

        let entry = manifest
            .manifest
            .files
            .iter()
            .find(|file| file.name == "objects.bin")
            .unwrap();
        let object_path = temp
            .path()
            .join("objects")
            .join(&entry.sha256)
            .join(&entry.name);
        std::fs::create_dir_all(object_path.parent().unwrap()).unwrap();
        std::fs::write(&object_path, original).unwrap();

        let bundle = manager
            .ensure(&CatalogSet::dataset(Dataset::Objects))
            .await
            .unwrap();
        assert_eq!(bundle.path(Dataset::Objects).unwrap(), object_path);

        std::fs::write(&object_path, b"broken catalog").unwrap();
        assert_eq!(b"broken catalog".len(), original.len());
        manager
            .ensure(&CatalogSet::dataset(Dataset::Objects))
            .await
            .unwrap();
        assert!(bundle.verify().await.is_err());
    }

    #[tokio::test]
    async fn materialize_repairs_a_corrupt_same_size_output() {
        let temp = tempfile::tempdir().unwrap();
        let output = tempfile::tempdir().unwrap();
        let original = b"object catalog";
        let manifest = cached_manifest(original);
        let manager = CatalogManager::builder()
            .cache_dir(temp.path())
            .policy(CachePolicy::OfflineOnly)
            .build()
            .unwrap();
        let manifest_path = manager.hosted.manifest_path();
        std::fs::create_dir_all(manifest_path.parent().unwrap()).unwrap();
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        let entry = manifest
            .manifest
            .files
            .iter()
            .find(|file| file.name == "objects.bin")
            .unwrap();
        let object_path = temp
            .path()
            .join("objects")
            .join(&entry.sha256)
            .join(&entry.name);
        std::fs::create_dir_all(object_path.parent().unwrap()).unwrap();
        std::fs::write(&object_path, original).unwrap();
        std::fs::write(output.path().join("objects.bin"), b"broken catalog").unwrap();

        let bundle = manager
            .ensure(&CatalogSet::dataset(Dataset::Objects))
            .await
            .unwrap();
        bundle.materialize(output.path()).await.unwrap();
        assert_eq!(
            std::fs::read(output.path().join("objects.bin")).unwrap(),
            original
        );
    }

    #[tokio::test]
    async fn materialize_removes_temporary_file_when_install_fails() {
        let cache = tempfile::tempdir().unwrap();
        let output = tempfile::tempdir().unwrap();
        let content = b"object catalog";
        let source = cache.path().join("objects.bin");
        std::fs::write(&source, content).unwrap();

        let name = "objects.bin".to_string();
        let bundle = CatalogBundle {
            version: "catalog-bundle-v4-test".into(),
            artifacts: BTreeMap::from([(
                name.clone(),
                CatalogArtifact {
                    name: name.clone(),
                    bytes: content.len() as u64,
                    sha256: sha256(content),
                    path: source,
                },
            )]),
        };

        // A directory at the destination cannot be linked or copied over, so
        // installation fails and the error is surfaced to the caller.
        std::fs::create_dir(output.path().join(&name)).unwrap();
        assert!(bundle.materialize(output.path()).await.is_err());

        let entries = std::fs::read_dir(output.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect::<Vec<_>>();
        assert!(
            !entries
                .iter()
                .any(|entry| { entry.to_string_lossy().starts_with(".objects.bin.part-") })
        );
    }

    #[tokio::test]
    async fn materialize_hardlinks_and_reruns_without_rehashing() {
        let cache = tempfile::tempdir().unwrap();
        let output = tempfile::tempdir().unwrap();
        let content = b"object catalog";
        let source = cache.path().join("objects.bin");
        std::fs::write(&source, content).unwrap();

        let name = "objects.bin".to_string();
        let bundle = CatalogBundle {
            version: "catalog-bundle-v4-test".into(),
            artifacts: BTreeMap::from([(
                name.clone(),
                CatalogArtifact {
                    name: name.clone(),
                    bytes: content.len() as u64,
                    sha256: sha256(content),
                    path: source.clone(),
                },
            )]),
        };

        let target = output.path().join(&name);
        bundle.materialize(output.path()).await.unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), content);

        // A second run must remain correct on every platform.
        let events = std::sync::Mutex::new(Vec::new());
        bundle
            .materialize_with(output.path(), |event| events.lock().unwrap().push(event))
            .await
            .unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), content);

        // On Unix the output is a hard link to the cache object (shared inode),
        // so the rerun recognises it and installs nothing. Elsewhere identity is
        // unobservable (see `is_same_file`), so the rerun cheaply re-links and
        // reports install events instead of skipping.
        #[cfg(unix)]
        {
            assert!(bundle::is_same_file(&source, &target).await.unwrap());
            assert!(events.lock().unwrap().is_empty());
        }
        #[cfg(not(unix))]
        assert!(!events.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn remote_manifest_and_artifact_are_streamed_into_the_cache() {
        let content = b"hosted object catalog".to_vec();
        let manifest = cached_manifest(&content);
        let artifact_request = format!(
            "GET /{} ",
            manifest
                .manifest
                .files
                .iter()
                .find(|file| file.name == "objects.bin")
                .unwrap()
                .artifact_key()
        );
        let manifest_json = serde_json::to_vec(&manifest).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            // Two callers each refresh the manifest, but the per-artifact
            // lock permits only one objects.bin transfer.
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = [0u8; 4096];
                let read = stream.read(&mut request).unwrap();
                let request = String::from_utf8_lossy(&request[..read]);
                let body = if request.starts_with("GET /manifest.json ") {
                    manifest_json.as_slice()
                } else if request.starts_with(&artifact_request) {
                    content.as_slice()
                } else {
                    panic!("unexpected request: {request}");
                };
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                stream.write_all(body).unwrap();
            }
        });

        let cache = tempfile::tempdir().unwrap();
        let manager = CatalogManager::builder()
            .cache_dir(cache.path())
            .base_url(format!("http://{address}"))
            .policy(CachePolicy::ForceRefresh)
            .build()
            .unwrap();
        let selection = CatalogSet::dataset(Dataset::Objects);
        let (first, second) = tokio::join!(manager.ensure(&selection), manager.ensure(&selection));
        let bundle = first.unwrap();
        let second = second.unwrap();
        bundle.verify().await.unwrap();
        second.verify().await.unwrap();
        assert_eq!(
            std::fs::read(bundle.path(Dataset::Objects).unwrap()).unwrap(),
            b"hosted object catalog"
        );
        server.join().unwrap();
    }

    #[tokio::test]
    async fn zstd_transport_is_streamed_into_the_uncompressed_cache() {
        let content = b"hosted object catalog\n".repeat(4096);
        let encoded = zstd::stream::encode_all(content.as_slice(), 22).unwrap();
        let mut manifest = cached_manifest(&content);
        let encoded_sha256 = sha256(&encoded);
        manifest.transports.push(ManifestTransport {
            name: "objects.bin".into(),
            encoding: "zstd".into(),
            key: format!("artifacts/{encoded_sha256}/objects.bin.zst"),
            bytes: encoded.len() as u64,
            sha256: encoded_sha256,
        });
        let artifact_request = format!(
            "GET /{} ",
            manifest.preferred_transport("objects.bin").unwrap().key
        );
        let manifest_json = serde_json::to_vec(&manifest).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = [0u8; 4096];
                let read = stream.read(&mut request).unwrap();
                let request = String::from_utf8_lossy(&request[..read]);
                let body = if request.starts_with("GET /manifest.json ") {
                    manifest_json.as_slice()
                } else if request.starts_with(&artifact_request) {
                    encoded.as_slice()
                } else {
                    panic!("unexpected request: {request}");
                };
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                stream.write_all(body).unwrap();
            }
        });

        let cache = tempfile::tempdir().unwrap();
        let manager = CatalogManager::builder()
            .cache_dir(cache.path())
            .base_url(format!("http://{address}"))
            .policy(CachePolicy::ForceRefresh)
            .build()
            .unwrap();
        let events = Arc::new(Mutex::new(Vec::new()));
        let reported = Arc::clone(&events);
        let bundle = manager
            .ensure_with(&CatalogSet::dataset(Dataset::Objects), move |event| {
                reported.lock().unwrap().push(event);
            })
            .await
            .unwrap();
        bundle.verify().await.unwrap();
        assert_eq!(
            std::fs::read(bundle.path(Dataset::Objects).unwrap()).unwrap(),
            content
        );
        let events = events.lock().unwrap();
        assert!(events.iter().any(|event| matches!(
            event,
            DownloadEvent::DownloadStarted { name, bytes }
                if name == "objects.bin" && *bytes < content.len() as u64
        )));
        assert!(
            std::fs::read_dir(cache.path().join("partial"))
                .unwrap()
                .next()
                .is_none()
        );
        server.join().unwrap();
    }

    #[tokio::test]
    async fn invalid_zstd_transport_is_not_installed() {
        let content = b"hosted object catalog\n".repeat(128);
        let encoded = zstd::stream::encode_all(content.as_slice(), 22).unwrap();
        let mut manifest = cached_manifest(&content);
        let advertised_sha256 = sha256(b"not the encoded artifact");
        manifest.transports.push(ManifestTransport {
            name: "objects.bin".into(),
            encoding: "zstd".into(),
            key: format!("artifacts/{advertised_sha256}/objects.bin.zst"),
            bytes: encoded.len() as u64,
            sha256: advertised_sha256,
        });
        let logical_sha256 = manifest
            .manifest
            .files
            .iter()
            .find(|file| file.name == "objects.bin")
            .unwrap()
            .sha256
            .clone();
        let artifact_request = format!(
            "GET /{} ",
            manifest.preferred_transport("objects.bin").unwrap().key
        );
        let manifest_json = serde_json::to_vec(&manifest).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = [0u8; 4096];
                let read = stream.read(&mut request).unwrap();
                let request = String::from_utf8_lossy(&request[..read]);
                let body = if request.starts_with("GET /manifest.json ") {
                    manifest_json.as_slice()
                } else if request.starts_with(&artifact_request) {
                    encoded.as_slice()
                } else {
                    panic!("unexpected request: {request}");
                };
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                stream.write_all(body).unwrap();
            }
        });

        let cache = tempfile::tempdir().unwrap();
        let manager = CatalogManager::builder()
            .cache_dir(cache.path())
            .base_url(format!("http://{address}"))
            .policy(CachePolicy::ForceRefresh)
            .build()
            .unwrap();
        let error = manager
            .ensure(&CatalogSet::dataset(Dataset::Objects))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Checksum { name, .. } if name.contains("zstd transport")));
        assert!(
            !cache
                .path()
                .join("objects")
                .join(logical_sha256)
                .join("objects.bin")
                .exists()
        );
        assert!(
            std::fs::read_dir(cache.path().join("partial"))
                .unwrap()
                .next()
                .is_none()
        );
        server.join().unwrap();
    }

    #[tokio::test]
    async fn oversized_zstd_frame_aborts_before_decompressing_completely() {
        let content = b"hosted object catalog\n".repeat(128);
        // A ~64 MiB frame that transfers as a few kilobytes. The declared
        // canonical size is only a few KiB, so decoding must stop within the
        // first buffers instead of writing the complete expansion.
        let bomb = vec![0u8; 64 * 1024 * 1024];
        let encoded = zstd::stream::encode_all(bomb.as_slice(), 3).unwrap();
        let mut manifest = cached_manifest(&content);
        let encoded_sha256 = sha256(&encoded);
        manifest.transports.push(ManifestTransport {
            name: "objects.bin".into(),
            encoding: "zstd".into(),
            key: format!("artifacts/{encoded_sha256}/objects.bin.zst"),
            bytes: encoded.len() as u64,
            sha256: encoded_sha256,
        });
        let logical_sha256 = manifest
            .manifest
            .files
            .iter()
            .find(|file| file.name == "objects.bin")
            .unwrap()
            .sha256
            .clone();
        let artifact_request = format!(
            "GET /{} ",
            manifest.preferred_transport("objects.bin").unwrap().key
        );
        let manifest_json = serde_json::to_vec(&manifest).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = [0u8; 4096];
                let read = stream.read(&mut request).unwrap();
                let request = String::from_utf8_lossy(&request[..read]);
                let body = if request.starts_with("GET /manifest.json ") {
                    manifest_json.as_slice()
                } else if request.starts_with(&artifact_request) {
                    encoded.as_slice()
                } else {
                    panic!("unexpected request: {request}");
                };
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                stream.write_all(body).unwrap();
            }
        });

        let cache = tempfile::tempdir().unwrap();
        let manager = CatalogManager::builder()
            .cache_dir(cache.path())
            .base_url(format!("http://{address}"))
            .policy(CachePolicy::ForceRefresh)
            .build()
            .unwrap();
        let error = manager
            .ensure(&CatalogSet::dataset(Dataset::Objects))
            .await
            .unwrap_err();
        match error {
            Error::Size {
                name,
                expected,
                actual,
            } => {
                assert_eq!(name, "objects.bin");
                assert_eq!(expected, content.len() as u64);
                assert!(actual > expected);
                assert!(
                    actual <= expected + bundle::IO_BUFFER_BYTES as u64,
                    "decoding continued beyond the first oversized chunk: {actual} bytes"
                );
            }
            other => panic!("expected a size error, got {other:?}"),
        }
        assert!(
            !cache
                .path()
                .join("objects")
                .join(logical_sha256)
                .join("objects.bin")
                .exists()
        );
        assert!(
            std::fs::read_dir(cache.path().join("partial"))
                .unwrap()
                .next()
                .is_none()
        );
        server.join().unwrap();
    }

    #[tokio::test]
    async fn explicitly_configured_v2_manifest_uses_the_legacy_flat_url() {
        let content = b"legacy object catalog".to_vec();
        let mut manifest = cached_manifest(&content);
        manifest.manifest.version = "catalog-bundle-v2-test".into();
        for file in &mut manifest.manifest.files {
            file.key = None;
        }
        let manifest_json = serde_json::to_vec(&manifest).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = [0u8; 4096];
                let read = stream.read(&mut request).unwrap();
                let request = String::from_utf8_lossy(&request[..read]);
                let body = if request.starts_with("GET /manifest.json ") {
                    manifest_json.as_slice()
                } else if request.starts_with("GET /objects.bin ") {
                    content.as_slice()
                } else {
                    panic!("unexpected request: {request}");
                };
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                stream.write_all(body).unwrap();
            }
        });

        let cache = tempfile::tempdir().unwrap();
        let manager = CatalogManager::builder()
            .cache_dir(cache.path())
            .base_url(format!("http://{address}"))
            .policy(CachePolicy::ForceRefresh)
            .build()
            .unwrap();
        let bundle = manager
            .ensure(&CatalogSet::dataset(Dataset::Objects))
            .await
            .unwrap();
        bundle.verify().await.unwrap();
        assert_eq!(
            std::fs::read(bundle.path(Dataset::Objects).unwrap()).unwrap(),
            b"legacy object catalog"
        );
        server.join().unwrap();
    }

    #[test]
    fn manifest_caches_are_scoped_without_discarding_the_legacy_v2_path() {
        assert_eq!(
            manifest_cache_file_name(DEFAULT_BUNDLE_BASE_URL),
            "catalog-bundle-v5.json"
        );
        assert_eq!(
            manifest_cache_file_name(DR3_BUNDLE_BASE_URL),
            "catalog-bundle-v4.json"
        );
        assert_eq!(
            manifest_cache_file_name(LEGACY_V2_BUNDLE_BASE_URL),
            "catalog-bundle-v2.json"
        );
        assert_ne!(
            manifest_cache_file_name("https://example.test/one"),
            manifest_cache_file_name("https://example.test/two")
        );
    }
}
