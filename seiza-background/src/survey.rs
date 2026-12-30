//! On-demand survey FITS for a plate-solved narrowband image.
//!
//! The optional `surveys` feature adds network and file I/O. The numerical
//! fit never initiates a download. Supply a target WCS, choose the actual
//! passband, then reproject the returned files before combining them.

use directories::ProjectDirs;
use seiza_core::Wcs;
use serde::{Deserialize, Serialize};
use std::{fmt, path::PathBuf, str::FromStr};

mod cache;
mod footprint;
mod shassa;
mod transport;

/// Filename of the MDW DR1 calibrated field index in the cache directory.
pub const MDW_INDEX: &str = "MDW_DR1_web_v2.1.csv";

/// Filename of the SHASSA field table in the cache directory.
pub const SHASSA_INDEX: &str = "shassa-fields.txt";

fn hex(bytes: &[u8]) -> String {
    use fmt::Write;
    let mut s = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(s, "{byte:02x}").unwrap();
    }
    s
}

/// Scientific reference images available from their original providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Survey {
    /// MDW DR1 calibrated H-alpha panels from Columbia.
    Mdw,
    /// SHASSA continuum-corrected H-alpha. Scientific and educational
    /// use with credit. Commercial use requires separate permission.
    Shassa,
    /// Northern Sky Narrowband Survey DR0.2 H-alpha from CDS.
    NsnsHalpha,
    /// Northern Sky Narrowband Survey DR0.2 [O III] from CDS.
    NsnsOiii,
    /// Northern Sky Narrowband Survey DR0.2 [S II] from CDS.
    NsnsSii,
}

impl Survey {
    fn attribution(self) -> (&'static str, &'static str) {
        match self {
            Self::Mdw => (
                "MDW H-alpha Sky Survey DR1, Aftab et al. (2026), doi:10.3847/1538-3881/ae17b4",
                "https://mdw.astro.columbia.edu/index.html#acknowledgements",
            ),
            Self::Shassa => (
                "The Southern H-Alpha Sky Survey Atlas (SHASSA), supported by the National Science Foundation. Gaustad et al. (2001), PASP 113, 1326",
                "https://amundsen.swarthmore.edu/ack.html",
            ),
            _ => (
                "Northern Sky Narrowband Survey DR0.2 by Stefan Ziegenbalg via CDS, WHAM, CC BY-NC-SA 4.0",
                "https://www.simg.de/nebulae3/dr0_2/",
            ),
        }
    }
}

impl fmt::Display for Survey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Mdw => "mdw",
            Self::Shassa => "shassa",
            Self::NsnsHalpha => "nsns-halpha",
            Self::NsnsOiii => "nsns-oiii",
            Self::NsnsSii => "nsns-sii",
        })
    }
}

impl FromStr for Survey {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Error> {
        match s {
            "mdw" => Ok(Self::Mdw),
            "shassa" => Ok(Self::Shassa),
            "nsns-halpha" => Ok(Self::NsnsHalpha),
            "nsns-oiii" => Ok(Self::NsnsOiii),
            "nsns-sii" => Ok(Self::NsnsSii),
            _ => Err(Error::UnknownSurvey(s.to_owned())),
        }
    }
}

/// Where to keep original survey files and how much to fetch.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields, rename_all = "camelCase")]
pub struct SurveyOptions {
    /// Directory of original FITS, checksums and field index. Defaults to
    /// the platform's Seiza cache under `surveys`.
    pub cache_dir: Option<PathBuf>,
    /// Optional local MDW DR1 field index in the survey's CSV format.
    pub mdw_index: Option<PathBuf>,
    /// Forbid all network access, including downloading field indexes.
    pub offline: bool,
    /// List selected paths and URLs without fetching or decoding images.
    /// MDW and SHASSA still need their indexes to identify the fields.
    pub plan_only: bool,
    /// Refuse before fetching any images if more than this many are
    /// required. Defaults to 16 (about 1 GB for MDW). Ignored for a plan.
    pub max_fields: usize,
}

impl Default for SurveyOptions {
    fn default() -> Self {
        Self {
            cache_dir: None,
            mdw_index: None,
            offline: false,
            plan_only: false,
            max_fields: 16,
        }
    }
}

/// An original survey field or a CDS FITS cutout for a specific footprint.
#[derive(Clone, Debug, Serialize)]
pub struct SurveyField {
    /// MDW or SHASSA field number, or NSNS HiPS identifier.
    pub field: String,
    /// Survey attribution to carry with this reference.
    pub credit: &'static str,
    /// Provider's credit or usage page. Check before distributing a product.
    pub terms: &'static str,
    /// Original download URL, including the exact cutout parameters.
    pub url: String,
    /// File to open through seiza-image-io. A plan can name an absent file.
    pub path: PathBuf,
    /// Fraction of the WCS sample grid inside this nominal panel.
    /// Actual valid sky coverage is measured by the fit. Unknown for CDS.
    pub coverage: Option<f64>,
    /// File was already present on disk before the request.
    pub cached: bool,
    /// SHA-256 of the uncompressed FITS file, absent for a plan.
    pub sha256: Option<String>,
}

/// Reasons a survey lookup, download or cache validation can fail.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The survey name is not supported.
    #[error("unknown survey {0:?}, choose mdw, shassa, nsns-halpha, nsns-oiii or nsns-sii")]
    UnknownSurvey(String),
    /// Invalid target WCS, dimensions or incompatible survey options.
    #[error("invalid survey request: {0}")]
    InvalidRequest(&'static str),
    /// No field covers the sampled position.
    #[error("no {0} coverage for the target footprint")]
    NoCoverage(Survey),
    /// The size guard refused this set of panels before downloading it.
    #[error("the target needs {required} fields, above the limit of {limit}")]
    TooManyFields {
        /// Number of selected fields.
        required: usize,
        /// Maximum accepted for this call.
        limit: usize,
    },
    /// A required file is missing from an offline cache.
    #[error("offline survey cache is missing {}", .0.display())]
    OfflineMiss(PathBuf),
    /// A cached file has changed since its first use.
    #[error("survey checksum mismatch for {}, check the file and its .sha256 sidecar", .0.display())]
    Checksum(PathBuf),
    /// A survey file exceeds the accepted size.
    #[error("survey response too large for {0}")]
    TooLarge(String),
    /// The downloaded image has the wrong dimensions, WCS, identity or pixels.
    #[error("invalid survey FITS for {0}: {1}")]
    InvalidField(String, &'static str),
    /// Unexpected index schema, coordinates or calibrated product.
    #[error("invalid survey field index: {0}")]
    Index(String),
    /// A local cache or I/O operation failed.
    #[error("survey cache: {0}")]
    Io(#[from] std::io::Error),
    /// The image decoder rejected a field.
    #[error("survey FITS: {0}")]
    Image(#[from] seiza_image_io::Error),
    /// The platform TLS verifier could not start.
    #[error("survey TLS: {0}")]
    Tls(#[from] rustls::Error),
    /// An HTTP request failed.
    #[error("survey download: {0}")]
    Download(#[from] reqwest::Error),
    /// An unexpected HTTP status, including redirects and partial responses.
    #[error("expected a complete survey file from {url}, got HTTP {status}")]
    Status {
        /// Requested survey URL.
        url: String,
        /// HTTP status code.
        status: u16,
    },
    /// A blocking cache worker failed.
    #[error("survey cache worker: {0}")]
    Worker(#[from] tokio::task::JoinError),
}

/// Find and cache the calibrated fields covering a target (Tokio runtime).
///
/// Only the field IDs go to Columbia or Swarthmore. For NSNS the position, extent,
/// sampling and line go to CDS. No target pixels or local paths are sent.
/// Fields are fetched serially, checked and published individually so a
/// failed run can be resumed. `offline` requires no network or cache writes.
/// A plan may fetch the index unless `offline` is set. Survey attribution
/// and reuse conditions apply to the returned files and their derivatives.
pub async fn survey_references(
    survey: Survey,
    wcs: &Wcs,
    width: usize,
    height: usize,
    options: &SurveyOptions,
) -> Result<Vec<SurveyField>, Error> {
    if survey != Survey::Mdw && options.mdw_index.is_some() {
        return Err(Error::InvalidRequest("an MDW index applies only to mdw"));
    }
    if !options.plan_only && !(1..=crate::MAX_REFERENCE_PANELS).contains(&options.max_fields) {
        return Err(Error::InvalidRequest("max_fields must be in 1..=256"));
    }
    let target = footprint::Target::new(wcs, width, height)?;
    let directory = match &options.cache_dir {
        Some(path) => path.clone(),
        None => ProjectDirs::from("fyi", "Seiza", "seiza")
            .ok_or(Error::InvalidRequest("provide a survey cache directory"))?
            .cache_dir()
            .join("surveys"),
    };
    let mut cache = cache::Cache::new(survey, directory, options.offline);
    let fields = match survey {
        Survey::Mdw | Survey::Shassa => {
            let index = cache.index(options.mdw_index.as_deref()).await?;
            tokio::task::spawn_blocking(move || target.panels(survey, index)).await??
        }
        _ => vec![target.nsns(survey)?],
    };
    if !options.plan_only && fields.len() > options.max_fields {
        return Err(Error::TooManyFields {
            required: fields.len(),
            limit: options.max_fields,
        });
    }
    let mut result = Vec::with_capacity(fields.len());
    for field in fields {
        result.push(cache.field(field, options.plan_only).await?);
    }
    Ok(result)
}
