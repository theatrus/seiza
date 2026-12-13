use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Files that make a coherent legacy v2 or Gaia DR3 v4 bundle.
pub const REQUIRED_BUNDLE_FILES: &[&str] = &[
    "blind-gaia16.idx",
    "minor-bodies.bin",
    "objects.bin",
    "stars-deep-gaia17.bin",
    "stars-gaia.bin",
    "stars-lite-tycho2.bin",
    "stars-lite-tycho2.ids.bin",
    "transients.bin",
];

/// Files required by the previous v2 bundle.
///
/// V2 and v4 intentionally contain the same logical datasets. New code should
/// use [`REQUIRED_BUNDLE_FILES`]; this alias remains so existing library users
/// do not need to change merely to read a legacy manifest.
pub const REQUIRED_V2_FILES: &[&str] = REQUIRED_BUNDLE_FILES;

pub(crate) const REQUIRED_V5_FILES: &[&str] = &[
    "blind-gaia13.idx",
    "gaia-dr4.bin",
    "minor-bodies.bin",
    "objects.bin",
    "star-distances.bin",
    "stars-gaia.bin",
    "stars-gaia.pm.bin",
    "stars-lite-tycho2.bin",
    "stars-lite-tycho2.ids.bin",
    "transients.bin",
];

const REQUIRED_V6_FILES: &[&str] = &[
    "blind-gaia17.idx",
    "gaia-dr4.bin",
    "minor-bodies.bin",
    "objects.bin",
    "star-distances.bin",
    "stars-gaia.bin",
    "stars-gaia.pm.bin",
    "stars-lite-tycho2.bin",
    "stars-lite-tycho2.ids.bin",
    "transients.bin",
];

/// A known artifact in the current hosted bundle.
///
/// Not every variant is part of the coherent [`REQUIRED_BUNDLE_FILES`] set:
/// [`Dataset::StarsDeepGaia20`] is an optional, very large deep catalog,
/// [`Dataset::GaiaPhotometry`] holds Gaia DR3 colours for photometric colour
/// calibration, [`Dataset::GaiaSpectra`] Gaia DR3 XP spectra for spectral
/// colour calibration, [`Dataset::ObjectDistances`] holds distances to the
/// objects in `objects.bin`, and [`Dataset::StarDistances`] distances to
/// Gaia and Hipparcos stars. They host alongside the bundle but are fetched
/// only on explicit request.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Dataset {
    /// Blind-solver index for the Gaia DR4 G≤13 star tiles.
    BlindGaia13,
    BlindGaia16,
    /// Compact DR4 G17 blind index.
    BlindGaia17,
    /// Gaia DR4 astrometry, G/BP/RP photometry, and available XP spectra.
    GaiaDr4,
    /// Proper motions paired with the Gaia DR4 solver star tiles.
    GaiaProperMotions,
    GaiaPhotometry,
    GaiaSpectra,
    MinorBodies,
    ObjectDistances,
    Objects,
    StarDistances,
    StarsDeepGaia17,
    StarsDeepGaia20,
    /// Optional all-sky Gaia DR4 verifier to G20.
    StarsDeepDr4Gaia20,
    StarsGaia,
    StarsLiteTycho2,
    StarsLiteTycho2Identifiers,
    Transients,
}

impl Dataset {
    /// Files for DR4 blind solving with G16 pattern stars and G17 verification stars.
    pub const DR4_SOLVER: &'static [Self] = &[
        Self::Objects,
        Self::MinorBodies,
        Self::Transients,
        Self::StarsGaia,
        Self::BlindGaia17,
    ];

    /// Files for the all-sky DR4 G20 verifier and the shared DR4 blind index.
    pub const DR4_SOLVER_G20: &'static [Self] = &[
        Self::Objects,
        Self::MinorBodies,
        Self::Transients,
        Self::StarsDeepDr4Gaia20,
        Self::BlindGaia17,
    ];

    pub const fn file_name(self) -> &'static str {
        match self {
            Self::BlindGaia13 => "blind-gaia13.idx",
            Self::BlindGaia17 => "blind-gaia17.idx",
            Self::BlindGaia16 => "blind-gaia16.idx",
            Self::GaiaDr4 => "gaia-dr4.bin",
            Self::GaiaProperMotions => "stars-gaia.pm.bin",
            Self::GaiaPhotometry => "stars-gaia-photometry.bin",
            Self::GaiaSpectra => "stars-gaia-spectra.bin",
            Self::MinorBodies => "minor-bodies.bin",
            Self::ObjectDistances => "object-distances.bin",
            Self::Objects => "objects.bin",
            Self::StarDistances => "star-distances.bin",
            Self::StarsDeepGaia17 => "stars-deep-gaia17.bin",
            Self::StarsDeepDr4Gaia20 => "stars-deep-dr4-gaia20.bin",
            Self::StarsDeepGaia20 => "stars-deep-gaia20.bin",
            Self::StarsGaia => "stars-gaia.bin",
            Self::StarsLiteTycho2 => "stars-lite-tycho2.bin",
            Self::StarsLiteTycho2Identifiers => "stars-lite-tycho2.ids.bin",
            Self::Transients => "transients.bin",
        }
    }
}

/// A flat, independently installable regional artifact in the DR4 manifest.
pub fn is_dr4_regional_file(name: &str) -> bool {
    ["gaia-dr4-xp-pixel-", "gaia-dr4-g20-science-pixel-"]
        .iter()
        .any(|prefix| {
            name.strip_prefix(prefix)
                .and_then(|s| s.strip_suffix(".bin"))
                .is_some_and(|pixel| {
                    pixel.len() == 8
                        && pixel.bytes().all(|b| b.is_ascii_digit())
                        && pixel.parse::<u32>().is_ok_and(|n| n < 768)
                })
        })
}

/// A requested group of catalog artifacts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CatalogSet {
    names: Option<BTreeSet<String>>,
}

impl CatalogSet {
    /// The complete standard bundle for the selected release. Large;
    /// applications should normally request only the datasets they use. Optional
    /// extras hosted outside the required bundle (e.g. the G≤20 catalog) are NOT
    /// included here — name them explicitly via [`CatalogSet::from_names`] or a
    /// dataset selector.
    pub fn all() -> Self {
        Self { names: None }
    }

    pub fn empty() -> Self {
        Self {
            names: Some(BTreeSet::new()),
        }
    }

    pub fn dataset(dataset: Dataset) -> Self {
        Self::empty().with(dataset)
    }

    /// Object search, Solar System, and active-transient data included in
    /// every named solver package so annotation works without a separate
    /// request. Callers that want a bare star catalog can use
    /// [`CatalogSet::dataset`].
    fn annotation() -> Self {
        Self::empty()
            .with(Dataset::Objects)
            .with(Dataset::MinorBodies)
            .with(Dataset::Transients)
    }

    /// The compact Tycho-2 solver catalog plus the standard object, Solar
    /// System, and transient annotation data.
    pub fn solver_lite() -> Self {
        Self::annotation().with(Dataset::StarsLiteTycho2)
    }

    /// The denser Gaia solver catalog plus the standard object, Solar System,
    /// and transient annotation data.
    pub fn solver_gaia() -> Self {
        Self::annotation().with(Dataset::StarsGaia)
    }

    /// The deep G≤17 catalog and blind index plus the standard object, Solar
    /// System, and transient annotation data.
    pub fn blind_deep() -> Self {
        Self::annotation()
            .with(Dataset::StarsDeepGaia17)
            .with(Dataset::BlindGaia16)
    }

    /// The deepest solver package: the optional G≤20 star catalog paired with
    /// the shared bright-star blind index, plus the standard object, Solar
    /// System, and transient annotation data. The G20 catalog is not part of
    /// the required bundle (it is many gigabytes), so this is an explicit
    /// opt-in. The G16 blind index supplies field-finding hypotheses; the deep
    /// catalog verifies them, so no separate deep blind index is needed.
    pub fn blind_deep_gaia20() -> Self {
        Self::annotation()
            .with(Dataset::StarsDeepGaia20)
            .with(Dataset::BlindGaia16)
    }

    /// The optional Gaia DR3 photometry catalog (G≤15) that colour
    /// calibration reads instead of querying the Gaia archive.
    pub fn gaia_photometry() -> Self {
        Self::dataset(Dataset::GaiaPhotometry)
    }

    /// The optional Gaia DR3 XP spectra catalog (G≤13) that spectral colour
    /// calibration predicts stars from.
    pub fn gaia_spectra() -> Self {
        Self::dataset(Dataset::GaiaSpectra)
    }

    /// The optional distances to catalog objects, for placing a nebula or
    /// galaxy at depth among stars.
    pub fn object_distances() -> Self {
        Self::dataset(Dataset::ObjectDistances)
    }

    /// The optional distances to Gaia (G≤16) and Hipparcos stars, for
    /// placing a field's stars at depth without querying the archives.
    pub fn star_distances() -> Self {
        Self::dataset(Dataset::StarDistances)
    }

    /// Build a selection from hosted filenames. An empty iterator retains the
    /// CLI's existing meaning of the complete bundle.
    pub fn from_names<I, S>(names: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let names = names.into_iter().map(Into::into).collect::<BTreeSet<_>>();
        if names.is_empty() {
            return Ok(Self::all());
        }
        for name in &names {
            validate_file_name(name)?;
        }
        Ok(Self { names: Some(names) })
    }

    pub fn with(mut self, dataset: Dataset) -> Self {
        if let Some(names) = &mut self.names {
            names.insert(dataset.file_name().to_string());
        }
        self
    }

    pub fn is_all(&self) -> bool {
        self.names.is_none()
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.names.as_ref().is_none_or(|names| names.contains(name))
    }

    pub(crate) fn requested_names(&self) -> Option<&BTreeSet<String>> {
        self.names.as_ref()
    }

    /// Whether the set asks for a file that goes with the Gaia DR4 G≤17
    /// stars: the G≤17 blind index, the G≤20 verifier, or a regional file.
    pub(crate) fn requests_dr4_g17_data(&self) -> bool {
        self.names.as_ref().is_some_and(|names| {
            names.contains(Dataset::BlindGaia17.file_name())
                || names.contains(Dataset::StarsDeepDr4Gaia20.file_name())
                || names.iter().any(|name| is_dr4_regional_file(name))
        })
    }

    pub(crate) fn requests_dr3_data(&self) -> bool {
        [
            Dataset::BlindGaia16,
            Dataset::GaiaPhotometry,
            Dataset::GaiaSpectra,
            Dataset::StarsDeepGaia17,
            Dataset::StarsDeepGaia20,
        ]
        .iter()
        .any(|dataset| {
            self.names
                .as_ref()
                .is_some_and(|names| names.contains(dataset.file_name()))
        })
    }
}

impl Default for CatalogSet {
    fn default() -> Self {
        Self::solver_lite()
    }
}

/// One alternate transport for a hosted file.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ManifestTransport {
    /// Logical filename from [`BundleManifest::files`].
    pub name: String,
    /// Transport encoding understood by a downloader, currently `zstd`.
    /// Readers skip encodings they do not support.
    pub encoding: String,
    /// Immutable S3 key relative to the bundle base URL.
    pub key: String,
    /// Encoded transfer size in bytes.
    pub bytes: u64,
    /// SHA-256 of the encoded bytes.
    pub sha256: String,
}

/// One file entry from the hosted manifest.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ManifestFile {
    pub name: String,
    /// Immutable S3 key relative to the bundle base URL. Required by v4.
    /// Legacy v2 manifests omit it and resolve artifacts directly by `name`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    pub bytes: u64,
    pub sha256: String,
}

impl ManifestFile {
    /// Relative URL used to download this artifact.
    pub fn artifact_key(&self) -> &str {
        self.key.as_deref().unwrap_or(&self.name)
    }
}

/// A complete, coherent set of hosted catalog artifacts.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct BundleManifest {
    pub version: String,
    pub files: Vec<ManifestFile>,
}

impl BundleManifest {
    pub fn parse(json: &[u8]) -> Result<Self> {
        let manifest: Self = serde_json::from_slice(json)?;
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn validate(&self) -> Result<()> {
        let generation = if self.version.starts_with("catalog-bundle-v2-") {
            2
        } else if self.version.starts_with("catalog-bundle-v4-") {
            4
        } else if self.version.starts_with("catalog-bundle-v5-") {
            5
        } else if self.version.starts_with("catalog-bundle-v6-") {
            6
        } else {
            return Err(Error::Manifest(format!(
                "unsupported version {}; expected a v2, v4, v5 or v6 catalog bundle",
                self.version
            )));
        };

        let mut offered = BTreeSet::new();
        for file in &self.files {
            validate_file_name(&file.name)?;
            if file.bytes == 0 {
                return Err(Error::Manifest(format!("{} is empty", file.name)));
            }
            validate_sha256(&file.sha256, &file.name)?;
            match generation {
                2 if file.key.is_some() => {
                    return Err(Error::Manifest(format!(
                        "legacy v2 artifact {} must not define a key",
                        file.name
                    )));
                }
                4..=6 => validate_content_key(file, "catalog artifact")?,
                _ => {}
            }
            if !offered.insert(file.name.as_str()) {
                return Err(Error::Manifest(format!("duplicate file: {}", file.name)));
            }
        }

        let missing = self
            .required_files()
            .iter()
            .filter(|name| !offered.contains(**name))
            .copied()
            .collect::<Vec<_>>();
        if !missing.is_empty() {
            return Err(Error::Manifest(format!(
                "catalog bundle v{generation} is incomplete; missing: {}",
                missing.join(", ")
            )));
        }
        Ok(())
    }

    pub fn plan(&self, set: &CatalogSet) -> Result<Vec<ManifestFile>> {
        self.validate()?;
        let offered = self
            .files
            .iter()
            .map(|file| file.name.as_str())
            .collect::<BTreeSet<_>>();
        if let Some(requested) = set.requested_names() {
            let missing = requested
                .iter()
                .filter(|name| !offered.contains(name.as_str()))
                .cloned()
                .collect::<Vec<_>>();
            if !missing.is_empty() {
                return Err(Error::Manifest(format!(
                    "requested file(s) unavailable: {}; the manifest offers: {}",
                    missing.join(", "),
                    offered.into_iter().collect::<Vec<_>>().join(", ")
                )));
            }
        }

        let required = self.required_files();
        let include_motions = (self.version.starts_with("catalog-bundle-v5-")
            || self.version.starts_with("catalog-bundle-v6-"))
            && set.contains(Dataset::StarsGaia.file_name())
            && !(Dataset::DR4_SOLVER
                .iter()
                .all(|d| set.contains(d.file_name()))
                && !set.contains(Dataset::GaiaDr4.file_name()));
        let plan = self
            .files
            .iter()
            .filter(|file| match set.requested_names() {
                // An explicit selection may include optional extras that are
                // hosted alongside the bundle but outside it (e.g. the very
                // large G≤20 catalog).
                Some(_) => {
                    set.contains(&file.name)
                        || (include_motions && file.name == Dataset::GaiaProperMotions.file_name())
                }
                // The default (`all`) set is the complete *standard* bundle.
                // Optional extras beyond REQUIRED_BUNDLE_FILES must be requested
                // by name, so a plain `download-data prebuilt` never pulls a
                // multi-gigabyte specialist catalog onto an unsuspecting host.
                None => required.contains(&file.name.as_str()),
            })
            .cloned()
            .collect::<Vec<_>>();
        if plan.is_empty() {
            return Err(Error::Manifest("nothing matched the requested set".into()));
        }
        Ok(plan)
    }

    fn required_files(&self) -> &'static [&'static str] {
        if self.version.starts_with("catalog-bundle-v6-") {
            REQUIRED_V6_FILES
        } else if self.version.starts_with("catalog-bundle-v5-") {
            REQUIRED_V5_FILES
        } else {
            REQUIRED_BUNDLE_FILES
        }
    }
}

/// The Gaia DR4 G≤13 files a v6 manifest carries beside its G≤17 files, as
/// (install name, hosted name). v6 lists the G≤17 files under the names a
/// catalog directory uses, so the G≤13 files that share those names are
/// hosted under their own.
const V6_G13_FILES: &[(&str, &str)] = &[
    ("stars-gaia.bin", "stars-gaia13.bin"),
    ("stars-gaia.pm.bin", "stars-gaia13.pm.bin"),
    ("gaia-dr4.bin", "gaia-dr4-g13.bin"),
    ("star-distances.bin", "star-distances-g13.bin"),
];

/// v6 files that go with its G≤17 stars and so have no place in its G≤13
/// bundle.
const V6_G17_ONLY_FILES: &[&str] = &["blind-gaia17.idx", "stars-deep-dr4-gaia20.bin"];

/// An entry in the DR4 inventory. Local files resolve through the manifest's
/// verified artifacts and transports. A URL identifies a previously published product.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct CatalogProduct {
    /// Human-readable contents and intended use.
    pub description: String,
    /// On-disk catalog format identifiers for the primary data products.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub formats: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    /// Artifact names resolved against this same manifest.
    pub files: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Existing download or release descriptor for an externally hosted product.
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Faintest selected Gaia G magnitude.
    pub max_g: Option<u8>,
    /// Order-3 NESTED pixel, absent for products without a regional restriction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub healpix_order3_pixel: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Number of catalog sources in the product coverage.
    pub sources: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Number of measured XP spectra supplied.
    pub spectra: Option<u64>,
}

/// The extensible hosted JSON document. `manifest` remains the stable logical
/// bundle read by older clients; `transports` is an optional additive section.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct BundleManifestDocument {
    #[serde(flatten)]
    pub manifest: BundleManifest,
    /// Alternate transfer representations. The installed/cache file is always
    /// the canonical uncompressed entry in `manifest.files`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transports: Vec<ManifestTransport>,
    /// Discoverable products, including optional regional XP and science catalogs.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub products: BTreeMap<String, CatalogProduct>,
}

impl BundleManifestDocument {
    pub fn parse(json: &[u8]) -> Result<Self> {
        let document: Self = serde_json::from_slice(json)?;
        document.validate()?;
        Ok(document)
    }

    pub fn validate(&self) -> Result<()> {
        self.manifest.validate()?;
        for (id, product) in &self.products {
            if id.is_empty()
                || product.description.is_empty()
                || (product.files.is_empty() && product.url.is_none())
                || product.healpix_order3_pixel.is_some_and(|p| p >= 768)
                || product
                    .files
                    .iter()
                    .any(|name| !self.manifest.files.iter().any(|f| &f.name == name))
            {
                return Err(Error::Manifest(format!("invalid catalog product {id}")));
            }
        }
        if self.manifest.version.starts_with("catalog-bundle-v2-") && !self.transports.is_empty() {
            return Err(Error::Manifest(
                "legacy v2 manifests must not define alternate transports".into(),
            ));
        }

        let offered = self
            .manifest
            .files
            .iter()
            .map(|file| file.name.as_str())
            .collect::<BTreeSet<_>>();
        validate_transports(&self.transports, &offered)
    }

    /// Best transport this version of the downloader understands.
    pub fn preferred_transport(&self, name: &str) -> Option<&ManifestTransport> {
        preferred_transport(&self.transports, name)
    }

    /// The files of `set` from the Gaia DR4 G≤13 bundle a v6 manifest
    /// carries, chosen as a v5 manifest would choose them, each with its
    /// best transport. Every file and transport keeps its hosted key and
    /// takes the name it installs as: `stars-gaia13.bin` comes back as
    /// `stars-gaia.bin`. The G≤17 files those names stand for in v6, and the
    /// files that go only with them, are left out.
    pub(crate) fn plan_g13(
        &self,
        set: &CatalogSet,
    ) -> Result<Vec<(ManifestFile, Option<ManifestTransport>)>> {
        let version = &self.manifest.version;
        if !version.starts_with("catalog-bundle-v6-") {
            return Err(Error::Manifest(format!(
                "{version} is not a v6 catalog bundle, so it has no G≤13 bundle"
            )));
        }
        let offered = self
            .manifest
            .files
            .iter()
            .filter_map(|file| {
                let name = file.name.as_str();
                match V6_G13_FILES.iter().find(|(_, hosted)| *hosted == name) {
                    Some((install, _)) => Some((*install, file)),
                    None if V6_G13_FILES.iter().any(|(install, _)| *install == name)
                        || V6_G17_ONLY_FILES.contains(&name) =>
                    {
                        None
                    }
                    None => Some((name, file)),
                }
            })
            .collect::<BTreeMap<_, _>>();
        let missing = REQUIRED_V5_FILES
            .iter()
            .filter(|name| !offered.contains_key(**name))
            .copied()
            .collect::<Vec<_>>();
        if !missing.is_empty() {
            return Err(Error::Manifest(format!(
                "{version} has no complete G≤13 bundle; missing: {}",
                missing.join(", ")
            )));
        }

        let names = match set.requested_names() {
            Some(requested) => {
                let missing = requested
                    .iter()
                    .filter(|name| !offered.contains_key(name.as_str()))
                    .cloned()
                    .collect::<Vec<_>>();
                if !missing.is_empty() {
                    let (regional, bundle): (Vec<&str>, Vec<&str>) = offered
                        .keys()
                        .copied()
                        .partition(|name| is_dr4_regional_file(name));
                    let regional = match regional.len() {
                        0 => String::new(),
                        count => format!(", and {count} regional files"),
                    };
                    return Err(Error::Manifest(format!(
                        "requested file(s) unavailable in the G≤13 bundle: {}; it offers: {}{regional}",
                        missing.join(", "),
                        bundle.join(", ")
                    )));
                }
                let mut names = requested
                    .iter()
                    .map(String::as_str)
                    .collect::<BTreeSet<_>>();
                // Proper motions always come with the G≤13 stars, as in v5.
                if names.contains(Dataset::StarsGaia.file_name()) {
                    names.insert(Dataset::GaiaProperMotions.file_name());
                }
                names
            }
            None => REQUIRED_V5_FILES.iter().copied().collect(),
        };
        if names.is_empty() {
            return Err(Error::Manifest("nothing matched the requested set".into()));
        }
        Ok(names
            .into_iter()
            .map(|install| {
                let file = offered[install];
                let transport =
                    self.preferred_transport(&file.name)
                        .map(|transport| ManifestTransport {
                            name: install.into(),
                            ..transport.clone()
                        });
                let file = ManifestFile {
                    name: install.into(),
                    ..file.clone()
                };
                (file, transport)
            })
            .collect())
    }
}

/// The best of `transports` for the file `name` that this version of the
/// downloader understands.
pub(crate) fn preferred_transport<'a>(
    transports: &'a [ManifestTransport],
    name: &str,
) -> Option<&'a ManifestTransport> {
    transports
        .iter()
        .find(|transport| transport.name == name && transport.encoding == "zstd")
}

/// Refuse alternate transports that name a file outside `offered`, repeat an
/// encoding, or are not content-addressed.
pub(crate) fn validate_transports(
    transports: &[ManifestTransport],
    offered: &BTreeSet<&str>,
) -> Result<()> {
    let mut seen = BTreeSet::new();
    for transport in transports {
        validate_file_name(&transport.name)?;
        if !offered.contains(transport.name.as_str()) {
            return Err(Error::Manifest(format!(
                "alternate transport references unknown file {}",
                transport.name
            )));
        }
        if transport.encoding.is_empty()
            || !transport
                .encoding
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
        {
            return Err(Error::Manifest(format!(
                "{} has an invalid transport encoding {:?}",
                transport.name, transport.encoding
            )));
        }
        if !seen.insert((transport.name.as_str(), transport.encoding.as_str())) {
            return Err(Error::Manifest(format!(
                "{} has duplicate {} transports",
                transport.name, transport.encoding
            )));
        }
        if transport.bytes == 0 {
            return Err(Error::Manifest(format!(
                "{} {} transport is empty",
                transport.name, transport.encoding
            )));
        }
        validate_sha256(
            &transport.sha256,
            &format!("{} {} transport", transport.name, transport.encoding),
        )?;
        validate_transport_key(transport)?;
    }
    Ok(())
}

/// Refuse `file` unless its key is `artifacts/<sha256>/<name>`, so no
/// published artifact is ever replaced. `kind` names it in the error.
pub(crate) fn validate_content_key(file: &ManifestFile, kind: &str) -> Result<()> {
    let expected = format!("artifacts/{}/{}", file.sha256, file.name);
    if file.key.as_deref() != Some(expected.as_str()) {
        return Err(Error::Manifest(format!(
            "{kind} {} must use immutable key {}",
            file.name, expected
        )));
    }
    Ok(())
}

pub(crate) fn validate_file_name(name: &str) -> Result<()> {
    if name.is_empty() || name == "." || name == ".." || name.contains('/') || name.contains('\\') {
        return Err(Error::Manifest(format!(
            "unsafe artifact filename: {name:?}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_sha256(sha256: &str, label: &str) -> Result<()> {
    if sha256.len() != 64
        || !sha256
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(Error::Manifest(format!(
            "{label} has an invalid lowercase SHA-256"
        )));
    }
    Ok(())
}

fn validate_transport_key(transport: &ManifestTransport) -> Result<()> {
    let prefix = format!("artifacts/{}/", transport.sha256);
    let Some(leaf) = transport.key.strip_prefix(&prefix) else {
        return Err(Error::Manifest(format!(
            "{} {} transport must use an immutable key below {prefix}",
            transport.name, transport.encoding
        )));
    };
    validate_file_name(leaf)?;
    if transport.encoding == "zstd" {
        let expected = format!("{}.zst", transport.name);
        if leaf != expected {
            return Err(Error::Manifest(format!(
                "{} zstd transport must use filename {expected}",
                transport.name
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn v6_requires_the_compact_blind_index_and_pairs_motions_with_positions() {
        let doc = BundleManifest {
            version: "catalog-bundle-v6-test".into(),
            files: REQUIRED_V6_FILES
                .iter()
                .map(|&name| {
                    let hash = "1".repeat(64);
                    ManifestFile {
                        name: name.into(),
                        bytes: 42,
                        sha256: hash.clone(),
                        key: Some(format!("artifacts/{hash}/{name}")),
                    }
                })
                .collect(),
        };
        doc.validate().unwrap();
        assert_eq!(
            doc.plan(&CatalogSet::dataset(Dataset::StarsGaia))
                .unwrap()
                .len(),
            2
        );
        let solver =
            CatalogSet::from_names(Dataset::DR4_SOLVER.iter().map(|d| d.file_name())).unwrap();
        assert_eq!(doc.plan(&solver).unwrap().len(), 5);
        assert!(
            doc.plan(&solver)
                .unwrap()
                .iter()
                .all(|f| f.name != Dataset::GaiaProperMotions.file_name())
        );
        let mut missing = doc;
        missing
            .files
            .retain(|file| file.name != Dataset::BlindGaia17.file_name());
        assert!(missing.validate().is_err());
    }

    #[test]
    fn dr4_requires_the_new_files_and_pairs_solver_tiles_with_motions() {
        let mut manifest = BundleManifest {
            version: "catalog-bundle-v5-test".into(),
            files: REQUIRED_V5_FILES
                .iter()
                .map(|name| {
                    let sha256 = "a".repeat(64);
                    ManifestFile {
                        name: (*name).into(),
                        key: Some(format!("artifacts/{sha256}/{name}")),
                        bytes: 1,
                        sha256,
                    }
                })
                .collect(),
        };
        assert_eq!(
            manifest.plan(&CatalogSet::all()).unwrap().len(),
            REQUIRED_V5_FILES.len()
        );
        let solver = manifest
            .plan(&CatalogSet::dataset(Dataset::StarsGaia))
            .unwrap();
        assert_eq!(
            solver
                .iter()
                .map(|file| file.name.as_str())
                .collect::<Vec<_>>(),
            ["stars-gaia.bin", "stars-gaia.pm.bin"]
        );
        assert!(manifest.plan(&CatalogSet::blind_deep()).is_err());
        manifest
            .files
            .retain(|file| file.name != Dataset::GaiaDr4.file_name());
        assert!(manifest.validate().is_err());
    }

    use super::*;

    fn hash(byte: char) -> String {
        std::iter::repeat_n(byte, 64).collect()
    }

    fn manifest() -> BundleManifest {
        BundleManifest {
            version: "catalog-bundle-v4-test".into(),
            files: REQUIRED_BUNDLE_FILES
                .iter()
                .enumerate()
                .map(|(index, &name)| {
                    let sha256 = hash(char::from(b"abcdef"[index % 6]));
                    ManifestFile {
                        name: name.into(),
                        key: Some(format!("artifacts/{sha256}/{name}")),
                        bytes: index as u64 + 1,
                        sha256,
                    }
                })
                .collect(),
        }
    }

    fn legacy_v2_manifest() -> BundleManifest {
        let mut manifest = manifest();
        manifest.version = "catalog-bundle-v2-test".into();
        for file in &mut manifest.files {
            file.key = None;
        }
        manifest
    }

    fn transport(name: &str, kind: &str, suffix: &str) -> ManifestTransport {
        let sha256 = hash('1');
        ManifestTransport {
            name: name.into(),
            encoding: kind.into(),
            key: format!("artifacts/{sha256}/{name}.{suffix}"),
            bytes: 7,
            sha256,
        }
    }

    #[test]
    fn named_solver_sets_include_annotation_data() {
        for set in [
            CatalogSet::solver_lite(),
            CatalogSet::solver_gaia(),
            CatalogSet::blind_deep(),
            CatalogSet::blind_deep_gaia20(),
        ] {
            for dataset in [Dataset::Objects, Dataset::MinorBodies, Dataset::Transients] {
                assert!(set.contains(dataset.file_name()));
            }
        }
    }

    #[test]
    fn complete_manifest_and_explicit_selection_are_accepted() {
        let manifest = manifest();
        manifest.validate().unwrap();
        let set = CatalogSet::from_names(["objects.bin", "transients.bin"]).unwrap();
        let plan = manifest.plan(&set).unwrap();
        assert_eq!(
            plan.iter()
                .map(|file| file.name.as_str())
                .collect::<Vec<_>>(),
            ["objects.bin", "transients.bin"]
        );
    }

    #[test]
    fn legacy_v2_manifest_without_keys_remains_accepted() {
        let manifest = legacy_v2_manifest();
        manifest.validate().unwrap();
        assert_eq!(manifest.files[0].artifact_key(), manifest.files[0].name);
    }

    #[test]
    fn v4_requires_content_addressed_artifact_keys() {
        let mut missing = manifest();
        missing.files[0].key = None;
        assert!(
            missing
                .validate()
                .unwrap_err()
                .to_string()
                .contains("immutable key")
        );

        let mut mismatched = manifest();
        mismatched.files[0].key = Some("artifacts/not-the-hash/objects.bin".into());
        assert!(
            mismatched
                .validate()
                .unwrap_err()
                .to_string()
                .contains("immutable key")
        );
    }

    #[test]
    fn v4_accepts_content_addressed_zstd_and_unknown_transports() {
        let manifest = manifest();
        let name = manifest.files[0].name.clone();
        let mut document = BundleManifestDocument {
            products: Default::default(),
            manifest,
            transports: vec![
                transport(&name, "zstd", "zst"),
                transport(&name, "future-codec", "future"),
            ],
        };
        document.validate().unwrap();
        assert_eq!(
            document.preferred_transport(&name).unwrap().encoding,
            "zstd"
        );

        document.transports[0].key = "objects.bin.zst".into();
        assert!(
            document
                .validate()
                .unwrap_err()
                .to_string()
                .contains("immutable key")
        );
    }

    #[test]
    fn unknown_json_fields_are_ignored() {
        let manifest = manifest();
        let name = manifest.files[0].name.clone();
        let document = BundleManifestDocument {
            products: Default::default(),
            manifest,
            transports: vec![transport(&name, "zstd", "zst")],
        };
        let mut value = serde_json::to_value(document).unwrap();
        value["future_manifest_field"] = serde_json::json!({ "format": 5 });
        value["files"][0]["future_file_field"] = serde_json::json!(true);
        value["transports"][0]["future_transport_field"] = serde_json::json!("ignored");
        let json = serde_json::to_vec(&value).unwrap();
        BundleManifestDocument::parse(&json).unwrap();
        // Models a released reader which knows only the stable logical fields.
        BundleManifest::parse(&json).unwrap();
    }

    #[test]
    fn legacy_v2_rejects_alternate_transports() {
        let manifest = legacy_v2_manifest();
        let name = manifest.files[0].name.clone();
        let document = BundleManifestDocument {
            products: Default::default(),
            manifest,
            transports: vec![transport(&name, "zstd", "zst")],
        };
        assert!(
            document
                .validate()
                .unwrap_err()
                .to_string()
                .contains("alternate transports")
        );
    }

    #[test]
    fn historical_v3_bundle_version_is_not_repurposed() {
        let mut manifest = manifest();
        manifest.version = "catalog-bundle-v3-test".into();
        assert!(
            manifest
                .validate()
                .unwrap_err()
                .to_string()
                .contains("unsupported version")
        );
    }

    #[test]
    fn incomplete_bundle_is_rejected_for_a_single_file_request() {
        let mut manifest = manifest();
        manifest
            .files
            .retain(|file| file.name != "stars-lite-tycho2.ids.bin");
        assert!(
            manifest
                .validate()
                .unwrap_err()
                .to_string()
                .contains("stars-lite-tycho2.ids.bin")
        );
    }

    #[test]
    fn traversal_and_unknown_names_are_rejected() {
        assert!(CatalogSet::from_names(["../objects.bin"]).is_err());
        let error = manifest()
            .plan(&CatalogSet::from_names(["unknown.bin"]).unwrap())
            .unwrap_err();
        assert!(error.to_string().contains("unknown.bin"));
    }

    #[test]
    fn default_set_is_small() {
        let set = CatalogSet::default();
        assert!(!set.is_all());
        assert!(set.contains(Dataset::StarsLiteTycho2.file_name()));
        assert!(set.contains(Dataset::Objects.file_name()));
        assert!(!set.contains(Dataset::StarsDeepGaia17.file_name()));
        assert!(!set.contains(Dataset::StarsDeepGaia20.file_name()));
    }

    #[test]
    fn optional_gaia_photometry_is_hostable_but_not_required() {
        let name = Dataset::GaiaPhotometry.file_name();
        assert!(!REQUIRED_BUNDLE_FILES.contains(&name));
        let mut manifest = manifest();
        let sha256 = hash('e');
        manifest.files.push(ManifestFile {
            key: Some(format!("artifacts/{sha256}/{name}")),
            bytes: 7,
            sha256,
            name: name.to_string(),
        });
        manifest.validate().unwrap();
        let plan = manifest
            .plan(&CatalogSet::gaia_photometry())
            .unwrap()
            .into_iter()
            .map(|file| file.name)
            .collect::<Vec<_>>();
        assert_eq!(plan, [name]);
        assert!(
            !manifest
                .plan(&CatalogSet::all())
                .unwrap()
                .iter()
                .any(|file| file.name == name)
        );
    }

    #[test]
    fn optional_gaia_spectra_are_hostable_but_not_required() {
        let name = Dataset::GaiaSpectra.file_name();
        assert_eq!(name, "stars-gaia-spectra.bin");
        assert!(!REQUIRED_BUNDLE_FILES.contains(&name));
        let mut manifest = manifest();
        let sha256 = hash('d');
        manifest.files.push(ManifestFile {
            key: Some(format!("artifacts/{sha256}/{name}")),
            bytes: 8,
            sha256,
            name: name.to_string(),
        });
        manifest.validate().unwrap();
        let plan = manifest
            .plan(&CatalogSet::gaia_spectra())
            .unwrap()
            .into_iter()
            .map(|file| file.name)
            .collect::<Vec<_>>();
        assert_eq!(plan, [name]);
        assert!(
            !manifest
                .plan(&CatalogSet::all())
                .unwrap()
                .iter()
                .any(|file| file.name == name)
        );
    }

    #[test]
    fn optional_object_distances_are_hostable_but_not_required() {
        let name = Dataset::ObjectDistances.file_name();
        assert!(!REQUIRED_BUNDLE_FILES.contains(&name));
        let mut manifest = manifest();
        let sha256 = hash('f');
        manifest.files.push(ManifestFile {
            key: Some(format!("artifacts/{sha256}/{name}")),
            bytes: 9,
            sha256,
            name: name.to_string(),
        });
        manifest.validate().unwrap();
        let plan = manifest
            .plan(&CatalogSet::object_distances())
            .unwrap()
            .into_iter()
            .map(|file| file.name)
            .collect::<Vec<_>>();
        assert_eq!(plan, [name]);
        assert!(
            !manifest
                .plan(&CatalogSet::all())
                .unwrap()
                .iter()
                .any(|file| file.name == name)
        );
    }

    #[test]
    fn optional_deep_gaia20_is_hostable_but_not_required() {
        // The G20 catalog is an opt-in extra: never in the required set, but a
        // manifest that offers it (with a valid v4 key) still validates, and an
        // explicit selection plans exactly that one file.
        assert!(!REQUIRED_BUNDLE_FILES.contains(&Dataset::StarsDeepGaia20.file_name()));

        let mut manifest = manifest();
        let sha256 = hash('f');
        let name = Dataset::StarsDeepGaia20.file_name().to_string();
        manifest.files.push(ManifestFile {
            key: Some(format!("artifacts/{sha256}/{name}")),
            bytes: 99,
            sha256,
            name: name.clone(),
        });
        manifest.validate().unwrap();

        // Explicit selection pulls the optional catalog...
        let plan = manifest
            .plan(&CatalogSet::blind_deep_gaia20())
            .unwrap()
            .into_iter()
            .map(|file| file.name)
            .collect::<Vec<_>>();
        assert!(plan.contains(&name));
        assert!(plan.contains(&Dataset::BlindGaia16.file_name().to_string()));

        // ...but the default (`all`) bundle never does, so a plain
        // `download-data prebuilt` will not fetch the multi-gigabyte extra.
        let default_plan = manifest
            .plan(&CatalogSet::all())
            .unwrap()
            .into_iter()
            .map(|file| file.name)
            .collect::<Vec<_>>();
        assert!(!default_plan.contains(&name));
        assert_eq!(default_plan.len(), REQUIRED_BUNDLE_FILES.len());
    }
}
