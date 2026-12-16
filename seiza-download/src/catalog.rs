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

/// Which Gaia catalog a [`CatalogManager`] installs.
///
/// Spelled `dr4`, `dr4-g17` and `dr3`, as [`FromStr`](std::str::FromStr)
/// reads it and [`Display`](std::fmt::Display) writes it.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum GaiaRelease {
    /// The standard Gaia DR4 bundle, to G≤13.
    Dr4,
    /// The Gaia DR4 bundle to G≤17, with its deep blind index.
    Dr4G17,
    /// The Gaia DR3 bundle, with its deeper solver and XP catalogs.
    Dr3,
}

impl GaiaRelease {
    /// Every release, in the order a host lists them.
    pub const ALL: [Self; 3] = [Self::Dr4, Self::Dr4G17, Self::Dr3];

    /// The word for the release.
    pub const fn as_word(self) -> &'static str {
        match self {
            Self::Dr4 => "dr4",
            Self::Dr4G17 => "dr4-g17",
            Self::Dr3 => "dr3",
        }
    }
}

impl std::fmt::Display for GaiaRelease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_word())
    }
}

/// A word that is not a [`GaiaRelease`].
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("unknown Gaia release {0:?}; expected dr4, dr4-g17 or dr3")]
pub struct UnknownGaiaRelease(pub String);

impl std::str::FromStr for GaiaRelease {
    type Err = UnknownGaiaRelease;

    fn from_str(word: &str) -> std::result::Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|release| release.as_word() == word)
            .ok_or_else(|| UnknownGaiaRelease(word.into()))
    }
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
    gaia_release: Option<GaiaRelease>,
    policy: CachePolicy,
}

impl CatalogManagerBuilder {
    pub fn cache_dir(mut self, cache_dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(cache_dir.into());
        self
    }

    /// Read the manifest at `base_url` in place of the hosted one. Its files
    /// install as it lists them, unless it is a v6 manifest and
    /// [`gaia_release`](Self::gaia_release) asks for the Gaia DR4 G≤13
    /// bundle it carries.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into().trim_end_matches('/').to_string());
        self
    }

    /// Install only from `release`. Without one, a manager installs the
    /// standard Gaia DR4 G≤13 bundle, the G≤17 files when a request needs
    /// them (the G≤17 blind index, the G≤20 verifier or a regional file),
    /// and Gaia DR3 for a file only DR3 has.
    pub fn gaia_release(mut self, release: GaiaRelease) -> Self {
        self.gaia_release = Some(release);
        self
    }

    pub fn policy(mut self, policy: CachePolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn build(self) -> Result<CatalogManager> {
        let use_default = self.base_url.is_none();
        let base_url = self.base_url.unwrap_or_else(|| {
            match self.gaia_release {
                Some(GaiaRelease::Dr3) => DR3_BUNDLE_BASE_URL,
                _ => DEFAULT_BUNDLE_BASE_URL,
            }
            .into()
        });
        let manifest_file = manifest_cache_file_name(&base_url);
        let hosted = Hosted::new(
            self.cache_dir,
            "catalogs",
            base_url,
            self.policy,
            manifest_file,
        )?;
        let route = match self.gaia_release {
            Some(GaiaRelease::Dr4) => Route::G13,
            Some(GaiaRelease::Dr4G17 | GaiaRelease::Dr3) => Route::AsListed,
            None if use_default => Route::Default {
                dr3: hosted.at_endpoint(
                    DR3_BUNDLE_BASE_URL,
                    manifest_cache_file_name(DR3_BUNDLE_BASE_URL),
                ),
            },
            None => Route::AsListed,
        };
        Ok(CatalogManager { hosted, route })
    }
}

/// Async manager for hosted manifests and immutable catalog artifacts.
#[derive(Clone, Debug)]
pub struct CatalogManager {
    hosted: Hosted,
    route: Route,
}

/// How a manager chooses a request's files.
#[derive(Clone, Debug)]
enum Route {
    /// Every file as the manifest lists it.
    AsListed,
    /// The Gaia DR4 G≤13 bundle a v6 manifest carries.
    G13,
    /// The G≤13 bundle, G≤17 files as a request needs them, and Gaia DR3,
    /// from `dr3`, for a file only DR3 has.
    Default { dr3: Hosted },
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

    /// How this manager uses its cache and accesses the network.
    pub fn cache_policy(&self) -> CachePolicy {
        self.hosted.policy
    }

    /// Cache only the published DR4 XP packs covering the given order-3 NESTED
    /// pixels and their brightest requested Gaia G magnitudes. Cells with no
    /// matching published spectra or packs missing from the host contribute no files.
    /// An offline manager uses only packs already present in its cache.
    pub async fn ensure_dr4_xp(&self, brightest: &BTreeMap<u16, f32>) -> Result<Vec<PathBuf>> {
        if brightest.is_empty() {
            return Ok(Vec::new());
        }
        let (hosted, manifest) = match self.dr4_manifest().await {
            Err(Error::CachedManifestUnavailable(_)) => return Ok(Vec::new()),
            Err(error) if xp_unavailable(&error) => return Ok(Vec::new()),
            result => result?,
        };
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
                if self.cache_policy() == CachePolicy::OfflineOnly {
                    let path = hosted.object_path(file);
                    if bundle::size_matches(&path, file.bytes).await? {
                        paths.push(path);
                    }
                    continue;
                }
                let transport = manifest.preferred_transport(&name);
                let result = match hosted.ensure_file(file, transport, &|_| {}).await {
                    Err(error) if transport.is_some() && xp_unavailable(&error) => {
                        hosted.ensure_file(file, None, &|_| {}).await
                    }
                    result => result,
                };
                match result {
                    Ok(path) => paths.push(path),
                    Err(error) if xp_unavailable(&error) => (),
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(paths)
    }

    /// The endpoint that publishes regional Gaia DR4 files, with its
    /// inventory: the manager's own.
    async fn dr4_manifest(&self) -> Result<(Hosted, BundleManifestDocument)> {
        let manifest = self.hosted.load_manifest(&|_| {}).await?;
        Ok((self.hosted.clone(), manifest))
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
        let (hosted, g13) = match &self.route {
            Route::AsListed => (&self.hosted, false),
            Route::G13 => (&self.hosted, true),
            Route::Default { .. } if set.requests_dr4_g17_data() => (&self.hosted, false),
            Route::Default { dr3 } if set.requests_dr3_data() => (dr3, false),
            Route::Default { .. } => (&self.hosted, true),
        };
        let manifest: BundleManifestDocument = hosted.load_manifest(&report).await?;
        // Only v6 carries the G≤13 bundle beside another; any other manifest
        // is one bundle, planned as listed.
        let plan = if g13 && manifest.manifest.version.starts_with("catalog-bundle-v6-") {
            manifest.plan_g13(set)?
        } else {
            manifest
                .manifest
                .plan(set)?
                .into_iter()
                .map(|file| {
                    let transport = manifest.preferred_transport(&file.name).cloned();
                    (file, transport)
                })
                .collect()
        };
        let mut artifacts = BTreeMap::new();

        for (file, transport) in plan {
            // A G≤13 file keeps its hosted key but carries its install name,
            // so its cache object is the one a v5 download made.
            let path = hosted
                .ensure_file(&file, transport.as_ref(), &report)
                .await?;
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

fn xp_unavailable(error: &Error) -> bool {
    // The public S3 origin returns 403 when an object is missing.
    matches!(
        error,
        Error::HttpStatus {
            status: 403 | 404 | 410,
            ..
        }
    )
}

fn manifest_cache_file_name(base_url: &str) -> String {
    if base_url == DEFAULT_BUNDLE_BASE_URL {
        return "catalog-bundle-v6.json".into();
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
        assert!(
            manager
                .ensure_dr4_xp(&BTreeMap::from([(168, 17.0)]))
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
        assert!(
            manager
                .ensure_dr4_xp(&BTreeMap::from([(304, 16.0)]))
                .await
                .unwrap()
                .is_empty()
        );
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
    async fn an_unavailable_xp_pack_leaves_the_cell_unresolved() {
        let name = "gaia-dr4-xp-pixel-00000168.bin";
        let sha256 = sha256(name.as_bytes());
        let mut manifest = cached_manifest(b"objects");
        manifest.manifest.files.push(ManifestFile {
            key: Some(format!("artifacts/{sha256}/{name}")),
            name: name.into(),
            bytes: name.len() as u64,
            sha256,
        });
        manifest.products.insert(
            "xp-168".into(),
            crate::CatalogProduct {
                description: "Regional XP".into(),
                formats: vec!["SEIZAXP1".into()],
                files: vec![name.into()],
                max_g: Some(17),
                healpix_order3_pixel: Some(168),
                url: None,
                sources: None,
                spectra: Some(1),
            },
        );
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0; 4096];
            let read = stream.read(&mut request).unwrap();
            assert!(String::from_utf8_lossy(&request[..read]).contains(name));
            write!(
                stream,
                "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
        });

        let cache = tempfile::tempdir().unwrap();
        let manager = CatalogManager::builder()
            .cache_dir(cache.path())
            .base_url(format!("http://{address}"))
            .policy(CachePolicy::PreferCached)
            .build()
            .unwrap();
        let path = manager.hosted.manifest_path();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(
            manager
                .ensure_dr4_xp(&BTreeMap::from([(168, 16.0)]))
                .await
                .unwrap()
                .is_empty()
        );
        server.join().unwrap();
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

    /// A v6 manifest with both depths: each G≤17 file holds `g17 <name>`,
    /// each G≤13 file `g13 <name>`, under the names v6 hosts them by.
    fn two_depth_v6_manifest() -> BundleManifestDocument {
        let mut names = vec![
            "blind-gaia13.idx",
            "blind-gaia17.idx",
            "gaia-dr4.bin",
            "gaia-dr4-g13.bin",
            "minor-bodies.bin",
            "objects.bin",
            "star-distances.bin",
            "star-distances-g13.bin",
            "stars-gaia.bin",
            "stars-gaia13.bin",
            "stars-gaia.pm.bin",
            "stars-gaia13.pm.bin",
            "stars-lite-tycho2.bin",
            "stars-lite-tycho2.ids.bin",
            "transients.bin",
        ];
        names.sort();
        let files = names
            .into_iter()
            .map(|name| {
                let depth = if name.contains("13") { "g13" } else { "g17" };
                let bytes = format!("{depth} {name}").into_bytes();
                let sha256 = sha256(&bytes);
                ManifestFile {
                    name: name.into(),
                    key: Some(format!("artifacts/{sha256}/{name}")),
                    bytes: bytes.len() as u64,
                    sha256,
                }
            })
            .collect();
        let document = BundleManifestDocument {
            products: Default::default(),
            manifest: crate::BundleManifest {
                version: "catalog-bundle-v6-test".into(),
                files,
            },
            transports: Vec::new(),
        };
        document.validate().unwrap();
        document
    }

    #[test]
    fn gaia_releases_read_and_write_as_words() {
        for release in GaiaRelease::ALL {
            assert_eq!(release.to_string().parse::<GaiaRelease>(), Ok(release));
        }
        assert_eq!("dr4-g17".parse(), Ok(GaiaRelease::Dr4G17));
        assert_eq!(
            "dr5".parse::<GaiaRelease>(),
            Err(UnknownGaiaRelease("dr5".into()))
        );
    }

    #[tokio::test]
    async fn the_dr4_release_installs_the_g13_files_under_their_usual_names() {
        let manifest = two_depth_v6_manifest();
        let hosted = manifest
            .manifest
            .files
            .iter()
            .map(|file| {
                let body = std::str::from_utf8(&manifest_body(file))
                    .unwrap()
                    .to_owned();
                (format!("GET /{} ", file.artifact_key()), body)
            })
            .collect::<Vec<_>>();
        let manifest_json = serde_json::to_vec(&manifest).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&requests);
        let server = std::thread::spawn(move || {
            // The manifest, then the G≤13 stars and their proper motions.
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = [0u8; 4096];
                let read = stream.read(&mut request).unwrap();
                let request = String::from_utf8_lossy(&request[..read]).into_owned();
                let body = if request.starts_with("GET /manifest.json ") {
                    manifest_json.clone()
                } else {
                    let (_, body) = hosted
                        .iter()
                        .find(|(line, _)| request.starts_with(line.as_str()))
                        .unwrap_or_else(|| panic!("unexpected request: {request}"));
                    seen.lock().unwrap().push(body.clone());
                    body.clone().into_bytes()
                };
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                stream.write_all(&body).unwrap();
            }
        });

        let cache = tempfile::tempdir().unwrap();
        let manager = CatalogManager::builder()
            .cache_dir(cache.path())
            .base_url(format!("http://{address}"))
            .gaia_release(GaiaRelease::Dr4)
            .policy(CachePolicy::ForceRefresh)
            .build()
            .unwrap();
        let bundle = manager
            .ensure(&CatalogSet::dataset(Dataset::StarsGaia))
            .await
            .unwrap();
        bundle.verify().await.unwrap();
        server.join().unwrap();
        assert_eq!(
            bundle
                .artifacts
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["stars-gaia.bin", "stars-gaia.pm.bin"]
        );
        let output = tempfile::tempdir().unwrap();
        bundle.materialize(output.path()).await.unwrap();
        assert_eq!(
            std::fs::read_to_string(output.path().join("stars-gaia.bin")).unwrap(),
            "g13 stars-gaia13.bin"
        );
        assert_eq!(
            std::fs::read_to_string(output.path().join("stars-gaia.pm.bin")).unwrap(),
            "g13 stars-gaia13.pm.bin"
        );
        assert_eq!(requests.lock().unwrap().len(), 2);
    }

    fn manifest_body(file: &ManifestFile) -> Vec<u8> {
        let depth = if file.name.contains("13") {
            "g13"
        } else {
            "g17"
        };
        format!("{depth} {}", file.name).into_bytes()
    }

    #[test]
    fn the_g13_plan_mirrors_v5_and_leaves_out_the_g17_files() {
        let manifest = two_depth_v6_manifest();
        let plan = |set: &CatalogSet| {
            manifest
                .plan_g13(set)
                .unwrap()
                .into_iter()
                .map(|(file, _)| {
                    let hosted = file.key.unwrap().rsplit('/').next().unwrap().to_owned();
                    (file.name, hosted)
                })
                .collect::<Vec<_>>()
        };
        let all = plan(&CatalogSet::all());
        assert_eq!(
            all.iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            crate::manifest::REQUIRED_V5_FILES
        );
        assert!(all.contains(&("gaia-dr4.bin".into(), "gaia-dr4-g13.bin".into())));
        assert!(all.contains(&("star-distances.bin".into(), "star-distances-g13.bin".into())));
        assert!(all.contains(&("objects.bin".into(), "objects.bin".into())));
        let error = manifest
            .plan_g13(&CatalogSet::dataset(Dataset::BlindGaia17))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("unavailable in the G≤13 bundle: blind-gaia17.idx"),
            "{error}"
        );

        let mut v5 = manifest.clone();
        v5.manifest.version = "catalog-bundle-v5-test".into();
        assert!(v5.plan_g13(&CatalogSet::all()).is_err());
        let mut older = manifest;
        older
            .manifest
            .files
            .retain(|file| file.name != "gaia-dr4-g13.bin");
        let error = older.plan_g13(&CatalogSet::all()).unwrap_err().to_string();
        assert!(error.contains("missing: gaia-dr4.bin"), "{error}");
    }

    #[test]
    fn manifest_caches_are_scoped_without_discarding_the_legacy_v2_path() {
        assert_eq!(
            manifest_cache_file_name(DEFAULT_BUNDLE_BASE_URL),
            "catalog-bundle-v6.json"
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
