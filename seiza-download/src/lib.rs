//! Async installation and caching for published Seiza catalog bundles and
//! learned models.
//!
//! This crate deliberately stops at verified local files. It never opens a
//! catalog or a model and does not depend on `seiza`; applications can await
//! downloads here and pass the returned paths to the memory-mapped readers in
//! `seiza`, or a model's to `seiza-model`.

pub mod bundle;
mod catalog;
mod error;
mod hosted;
mod manifest;
mod models;
mod onnxruntime;

pub use onnxruntime::{InstalledOnnxRuntime, OnnxRuntimeInstaller};

pub use catalog::{
    CachePolicy, CatalogArtifact, CatalogBundle, CatalogManager, CatalogManagerBuilder,
    DownloadEvent, Dr4RegionalFile, Dr4RegionalKind, GaiaRelease, UnknownGaiaRelease,
};
pub use error::{Error, Result};
pub use manifest::{
    BundleManifest, BundleManifestDocument, CatalogProduct, CatalogSet, Dataset, ManifestFile,
    ManifestTransport, REQUIRED_BUNDLE_FILES, REQUIRED_V2_FILES, is_dr4_regional_file,
};
pub use models::{
    HostedModel, MODEL_CARD_FILE, ModelFiles, ModelManager, ModelManagerBuilder, ModelManifest,
};

/// The hosted Gaia DR4 catalog bundle: the G≤17 bundle, the G≤13 bundle
/// under its own file names, the G≤20 verifier, and the regional science
/// and XP files, with an inventory of them.
///
/// `/data` and `/data/v2` remain frozen compatibility surfaces for v1 and the
/// complete v2 bundle. The historical `/data/v3` probe URL remains reserved
/// and may be absent. `/data/v5`, the G≤13 bundle that seiza 0.70 and 0.71
/// read, stays published for them. New clients never replace artifacts under
/// those URLs.
pub const DEFAULT_BUNDLE_BASE_URL: &str = "https://downloads.seiza.fyi/data/v6";

/// The Gaia DR3 bundle, including the original deeper solver and XP catalogs.
pub const DR3_BUNDLE_BASE_URL: &str = "https://downloads.seiza.fyi/data/v4";

/// Frozen complete v2 bundle for applications that explicitly need the
/// previous `SEIZAOB3` object artifact.
pub const LEGACY_V2_BUNDLE_BASE_URL: &str = "https://downloads.seiza.fyi/data/v2";

/// The hosted model manifest and the models it offers.
pub const DEFAULT_MODEL_BASE_URL: &str = "https://downloads.seiza.fyi/models/v1";
