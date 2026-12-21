//! Catalog and index path resolution shared by the CLI, the
//! compatibility modes, and embedding applications.
//!
//! Each resolver accepts what the caller has:
//!
//! - **A file** — used as given.
//! - **A directory** — the right file inside is picked: the deepest
//!   star catalog present, `objects.bin`, `object-distances.bin`,
//!   `minor-bodies.bin`, `transients.bin`, any `.idx` blind index, any
//!   `.ids.bin` star identifier sidecar.
//! - **Nothing** — the standard places are checked in order: the
//!   kind's environment variable (`SEIZA_STAR_DATA`,
//!   `SEIZA_BLIND_INDEX`; each takes a file or a directory, and a set
//!   variable that resolves to nothing is an error, not a fallback), a
//!   `seiza.toml` or data file next to the executable, then the shared
//!   catalog directories `seiza setup` installs into ([`CATALOG_DIR_ENV`]
//!   and the platform data dirs). There the first directory's catalog is
//!   taken, except by [`deepest_star_data`], which takes the one that
//!   lists the most stars.
//!
//! An application that keeps every catalog in one directory needs a
//! single configured path:
//!
//! ```no_run
//! use std::path::Path;
//!
//! let dir = Some(Path::new("/var/lib/seiza/catalogs"));
//! let stars = seiza::data_paths::star_data(dir)?;
//! let objects = seiza::data_paths::objects(dir)?;
//! let transients = seiza::data_paths::transients(dir)?;
//! # Ok::<(), seiza::data_paths::DataPathError>(())
//! ```

use directories::ProjectDirs;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Environment variable naming the shared catalog directory that
/// `seiza setup` installs into.
pub const CATALOG_DIR_ENV: &str = "SEIZA_CATALOG_DIR";

/// Installation subdirectory for the standard Gaia DR4 catalog bundle.
pub const GAIA_DR4_SUBDIRECTORY: &str = "gaia-dr4";

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DataPathError {
    #[error("no {kind} found directly in {} (expected one of: {expected}; subdirectories are not searched)", path.display())]
    NotFoundInDirectory {
        kind: &'static str,
        path: PathBuf,
        expected: String,
    },
    #[error("{kind} {} does not exist", path.display())]
    Missing { kind: &'static str, path: PathBuf },
    #[error("{var} is set to {} but no {kind} was found there", path.display())]
    EnvVar {
        kind: &'static str,
        var: &'static str,
        path: PathBuf,
    },
    #[error(
        "no {kind} found; pass a file or a directory, run `seiza setup`, \
         or run: seiza download-data prebuilt --output <dir> (https://downloads.seiza.fyi)"
    )]
    NoDefault { kind: &'static str },
}

/// Solver star tile catalogs, preferring the deepest available. The optional
/// G≤20 catalog (hosted as an opt-in download, not part of the standard bundle)
/// is deepest, so a host that has installed it prefers it automatically.
const STAR_DATA_NAMES: &[&str] = &[
    "stars-deep-dr4-gaia20.bin",
    "stars-deep-gaia20.bin",
    "stars-deep-gaia17.bin",
    "stars-gaia.bin",
    "stars-lite-tycho2.bin",
    "stars.bin",
];

const BLIND_INDEX_NAMES: &[&str] = &["blind-gaia17.idx", "blind-gaia16.idx", "blind-gaia13.idx"];

pub fn star_data(arg: Option<&Path>) -> Result<PathBuf, DataPathError> {
    resolve(
        arg,
        "star catalog",
        Some("SEIZA_STAR_DATA"),
        Some("star_data"),
        STAR_DATA_NAMES,
        None,
    )
}

/// A catalog in a later shared directory is taken over the one found first
/// only when it lists more than this many times its stars: a deeper
/// catalog, not the same depth again (G 13 to G 17 is about twentyfold).
const DEEPER_STARS: u64 = 2;

/// The star catalog for work that lists every star over an image rather
/// than solving it: star removal fits each star the catalog lists, and its
/// models were trained with catalogs to G 17 and deeper.
///
/// As [`star_data`] when a catalog is given, named by `SEIZA_STAR_DATA` or
/// found beside the executable. Among the shared catalog directories, where
/// [`star_data`] takes the first directory's catalog (the standard Gaia DR4
/// bundle, to G 13, ahead of a deeper catalog installed beside it), this
/// takes the one that lists the most stars, so a deep catalog anywhere in
/// them is used. A later directory's catalog replaces the first one found
/// only when it lists more than twice its stars.
pub fn deepest_star_data(arg: Option<&Path>) -> Result<PathBuf, DataPathError> {
    let first = star_data(arg)?;
    let pinned =
        arg.is_some() || std::env::var_os("SEIZA_STAR_DATA").is_some_and(|value| !value.is_empty());
    let dirs = search_dirs();
    if pinned
        || !first
            .parent()
            .is_some_and(|dir| dirs.iter().any(|d| d == dir))
    {
        return Ok(first);
    }
    Ok(deepest_among(first, &dirs))
}

/// `first`, or the star catalog in one of `dirs` that lists more than
/// [`DEEPER_STARS`] times as many stars as the one kept so far.
fn deepest_among(first: PathBuf, dirs: &[PathBuf]) -> PathBuf {
    let mut kept = (listed_stars(&first), first);
    for dir in dirs {
        if let Some(path) = find_in_dir(dir, STAR_DATA_NAMES, None)
            && path != kept.1
        {
            let stars = listed_stars(&path);
            if stars > kept.0.saturating_mul(DEEPER_STARS) {
                kept = (stars, path);
            }
        }
    }
    kept.1
}

/// How many stars the star catalog at `path` lists, from its header; 0 for
/// a file that cannot be read as one.
fn listed_stars(path: &Path) -> u64 {
    crate::catalog::TileCatalog::open(path).map_or(0, |catalog| catalog.star_count())
}

/// Gaia photometry for colour calibration. A directory can contain
/// `gaia-dr4.bin` or the legacy `stars-gaia-photometry.bin`.
pub fn gaia_photometry(arg: Option<&Path>) -> Result<Option<PathBuf>, DataPathError> {
    let result = resolve(
        arg,
        "Gaia photometry catalog",
        Some("SEIZA_GAIA_PHOTOMETRY"),
        Some("gaia_photometry"),
        &["gaia-dr4.bin", "stars-gaia-photometry.bin"],
        None,
    );
    match arg {
        Some(_) => result.map(Some),
        None => match result {
            Err(DataPathError::NoDefault { .. }) => Ok(None),
            other => other.map(Some),
        },
    }
}

/// Gaia DR3 XP spectra catalog for spectral colour calibration
/// (`stars-gaia-spectra.bin`, built by `seiza build-data gaia-spectra`).
/// Optional: `Ok(None)` means none is installed, and stars are predicted
/// from black bodies.
pub fn gaia_spectra(arg: Option<&Path>) -> Result<Option<PathBuf>, DataPathError> {
    let result = resolve(
        arg,
        "Gaia spectra catalog",
        Some("SEIZA_GAIA_SPECTRA"),
        Some("gaia_spectra"),
        &["stars-gaia-spectra.bin"],
        None,
    );
    match arg {
        Some(_) => result.map(Some),
        None => match result {
            Err(DataPathError::NoDefault { .. }) => Ok(None),
            other => other.map(Some),
        },
    }
}

/// Prebuilt blind pattern index. Optional: `Ok(None)` means "none found,
/// build in memory"; an explicitly given path that resolves to nothing is
/// an error.
pub fn blind_index(arg: Option<&Path>) -> Result<Option<PathBuf>, DataPathError> {
    let result = resolve(
        arg,
        "blind index",
        Some("SEIZA_BLIND_INDEX"),
        Some("blind_index"),
        BLIND_INDEX_NAMES,
        Some("idx"),
    );
    match arg {
        Some(_) => result.map(Some),
        // Omitted and absent means "build the index in memory" — but a set
        // env var that resolves nothing is still an error, never a fallback.
        None => match result {
            Err(DataPathError::NoDefault { .. }) => Ok(None),
            other => other.map(Some),
        },
    }
}

/// The blind index to use with the star catalog at `star_data`: an
/// explicit `arg` or `SEIZA_BLIND_INDEX` first, then a matching Gaia index
/// (or other `.idx`) in the catalog's own directory, then the usual default
/// locations. Catalogs and their index ship together, so a catalog found in
/// a directory finds the index beside it instead of building one in memory.
pub fn blind_index_beside(
    arg: Option<&Path>,
    star_data: &Path,
) -> Result<Option<PathBuf>, DataPathError> {
    let env_set = std::env::var_os("SEIZA_BLIND_INDEX").is_some_and(|value| !value.is_empty());
    let names: &[&str] = match star_data.file_name().and_then(|name| name.to_str()) {
        Some("stars-deep-gaia17.bin" | "stars-deep-gaia20.bin") => &["blind-gaia16.idx"],
        _ => BLIND_INDEX_NAMES,
    };
    if let Some(dir) = arg.filter(|p| p.is_dir())
        && let Some(index) = find_in_dir(dir, names, Some("idx"))
    {
        return Ok(Some(index));
    }
    if arg.is_none()
        && !env_set
        && let Some(beside) = star_data
            .parent()
            .and_then(|dir| find_in_dir(dir, names, Some("idx")))
    {
        return Ok(Some(beside));
    }
    blind_index(arg)
}

pub fn objects(arg: Option<&Path>) -> Result<PathBuf, DataPathError> {
    resolve(arg, "object catalog", None, None, &["objects.bin"], None)
}

/// Distances to Gaia and Hipparcos stars (`star-distances.bin`, built by
/// `seiza build-data star-distances`). Optional: `Ok(None)` means none is
/// installed.
pub fn star_distances(arg: Option<&Path>) -> Result<Option<PathBuf>, DataPathError> {
    let result = resolve(
        arg,
        "star distance file",
        Some("SEIZA_STAR_DISTANCES"),
        Some("star_distances"),
        &["star-distances.bin"],
        None,
    );
    match arg {
        Some(_) => result.map(Some),
        None => match result {
            Err(DataPathError::NoDefault { .. }) => Ok(None),
            other => other.map(Some),
        },
    }
}

/// Distances to catalog objects (`object-distances.bin`, built by `seiza
/// build-data object-distances`). Optional: `Ok(None)` means none is
/// installed.
pub fn object_distances(arg: Option<&Path>) -> Result<Option<PathBuf>, DataPathError> {
    let result = resolve(
        arg,
        "object distance file",
        Some("SEIZA_OBJECT_DISTANCES"),
        Some("object_distances"),
        &["object-distances.bin"],
        None,
    );
    match arg {
        Some(_) => result.map(Some),
        None => match result {
            Err(DataPathError::NoDefault { .. }) => Ok(None),
            other => other.map(Some),
        },
    }
}

/// The distance file to use with the object catalog at `objects`: an
/// explicit `arg` or `SEIZA_OBJECT_DISTANCES` first, then an
/// `object-distances.bin` beside the catalog, then the usual default
/// locations.
pub fn object_distances_beside(
    arg: Option<&Path>,
    objects: &Path,
) -> Result<Option<PathBuf>, DataPathError> {
    let env_set = std::env::var_os("SEIZA_OBJECT_DISTANCES").is_some_and(|value| !value.is_empty());
    if arg.is_none()
        && !env_set
        && let Some(beside) = objects
            .parent()
            .and_then(|dir| find_in_dir(dir, &["object-distances.bin"], None))
    {
        return Ok(Some(beside));
    }
    object_distances(arg)
}

pub fn star_identifiers(arg: Option<&Path>) -> Result<PathBuf, DataPathError> {
    resolve(
        arg,
        "star identifier sidecar",
        None,
        None,
        &["stars-lite-tycho2.ids.bin"],
        Some("ids.bin"),
    )
}

pub fn minor_bodies(arg: Option<&Path>) -> Result<PathBuf, DataPathError> {
    resolve(
        arg,
        "minor-body catalog",
        None,
        None,
        &["minor-bodies.bin"],
        None,
    )
}

pub fn transients(arg: Option<&Path>) -> Result<PathBuf, DataPathError> {
    resolve(
        arg,
        "transient catalog",
        None,
        None,
        &["transients.bin"],
        None,
    )
}

fn resolve(
    arg: Option<&Path>,
    kind: &'static str,
    env: Option<&'static str>,
    toml_key: Option<&str>,
    names: &[&str],
    extension: Option<&str>,
) -> Result<PathBuf, DataPathError> {
    if let Some(path) = arg {
        if path.is_dir() {
            return find_in_dir(path, names, extension).ok_or_else(|| {
                DataPathError::NotFoundInDirectory {
                    kind,
                    path: path.to_path_buf(),
                    expected: names.join(", "),
                }
            });
        }
        if path.exists() {
            return Ok(path.to_path_buf());
        }
        return Err(DataPathError::Missing {
            kind,
            path: path.to_path_buf(),
        });
    }

    if let Some(var) = env
        && let Some(value) = std::env::var_os(var).filter(|value| !value.is_empty())
    {
        return env_candidate(kind, var, &PathBuf::from(value), names, extension);
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        if let Some(key) = toml_key
            && let Ok(content) = std::fs::read_to_string(dir.join("seiza.toml"))
        {
            for line in content.lines() {
                if let Some((name, value)) = line.split_once('=')
                    && name.trim() == key
                {
                    let path = PathBuf::from(value.trim().trim_matches('"'));
                    if path.exists() {
                        return Ok(path);
                    }
                }
            }
        }
        if let Some(found) = find_in_dir(dir, names, extension) {
            return Ok(found);
        }
    }

    let dirs = search_dirs();
    // A separately installed DR4 science or solver bundle can precede the
    // legacy directory. Keep the opted-in G20 verification catalog deepest.
    if (names == STAR_DATA_NAMES || names == BLIND_INDEX_NAMES)
        && configured_catalog_dir(std::env::var_os(CATALOG_DIR_ENV)).is_none()
    {
        for (stars, index) in [
            ("stars-deep-dr4-gaia20.bin", "blind-gaia17.idx"),
            ("stars-deep-gaia20.bin", "blind-gaia16.idx"),
        ] {
            if let Some(dir) = dirs.iter().find(|dir| dir.join(stars).is_file()) {
                if names == STAR_DATA_NAMES {
                    return Ok(dir.join(stars));
                }
                if dir.join(index).is_file() {
                    return Ok(dir.join(index));
                }
            }
        }
    }
    for base in dirs {
        if let Some(found) = find_in_dir(&base, names, extension) {
            return Ok(found);
        }
    }
    Err(DataPathError::NoDefault { kind })
}

/// A set environment variable is a pinned choice: when it resolves to
/// nothing, that is an error — never a silent fallback to other catalogs.
fn env_candidate(
    kind: &'static str,
    var: &'static str,
    path: &Path,
    names: &[&str],
    extension: Option<&str>,
) -> Result<PathBuf, DataPathError> {
    if path.is_dir() {
        if let Some(found) = find_in_dir(path, names, extension) {
            return Ok(found);
        }
    } else if path.exists() {
        return Ok(path.to_path_buf());
    }
    Err(DataPathError::EnvVar {
        kind,
        var,
        path: path.to_path_buf(),
    })
}

/// Search one directory: exact names in priority order, then any file
/// with the fallback extension (e.g. `.idx`, `.ids.bin`).
fn find_in_dir(dir: &Path, names: &[&str], extension: Option<&str>) -> Option<PathBuf> {
    for name in names {
        let path = dir.join(name);
        if path.exists() {
            return Some(path);
        }
    }
    let suffix = format!(".{}", extension?);
    let mut matches: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.ends_with(&suffix))
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

/// The shared catalog directories `seiza setup` installs into.
pub fn search_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![default_catalog_dir()];
    if configured_catalog_dir(std::env::var_os(CATALOG_DIR_ENV)).is_none() {
        let g20 = dirs[0].join("gaia-dr4-g20");
        let g17 = dirs[0].join("gaia-dr4-g17");
        let dr4 = dirs[0].join(GAIA_DR4_SUBDIRECTORY);
        if [
            "gaia-dr4.bin",
            "stars-gaia.bin",
            "stars-gaia.pm.bin",
            "blind-gaia13.idx",
            "star-distances.bin",
        ]
        .iter()
        .all(|name| dr4.join(name).is_file())
        {
            dirs.insert(0, dr4);
        }
        if g17.join("stars-gaia.bin").is_file() && g17.join("blind-gaia17.idx").is_file() {
            dirs.insert(0, g17);
        }
        if g20.join("stars-deep-dr4-gaia20.bin").is_file() && g20.join("blind-gaia17.idx").is_file()
        {
            dirs.insert(0, g20);
        }
    }
    for base in [
        std::env::var("LOCALAPPDATA").ok().map(PathBuf::from),
        dirs_data_dir(),
    ]
    .into_iter()
    .flatten()
    .map(|base| base.join("seiza"))
    {
        if !dirs.contains(&base) {
            dirs.push(base);
        }
    }
    dirs
}

/// The directory `seiza setup` installs into by default:
/// [`CATALOG_DIR_ENV`] when set, else the platform data directory.
pub fn default_catalog_dir() -> PathBuf {
    configured_catalog_dir(std::env::var_os(CATALOG_DIR_ENV)).unwrap_or_else(|| {
        ProjectDirs::from("fyi", "Seiza", "seiza")
            .map(|dirs| dirs.data_local_dir().join("catalogs"))
            .unwrap_or_else(|| PathBuf::from("seiza-data"))
    })
}

fn configured_catalog_dir(value: Option<OsString>) -> Option<PathBuf> {
    value.filter(|value| !value.is_empty()).map(PathBuf::from)
}

fn dirs_data_dir() -> Option<PathBuf> {
    directories::BaseDirs::new().map(|dirs| dirs.data_local_dir().to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_catalog_directory_prefers_dr4_photometry_and_accepts_a_pinned_dr3_file() {
        let dir = tempfile::tempdir().unwrap();
        let dr3 = dir.path().join("stars-gaia-photometry.bin");
        let dr4 = dir.path().join("gaia-dr4.bin");
        for path in [&dr3, &dr4] {
            std::fs::write(path, b"catalog").unwrap();
        }
        assert_eq!(gaia_photometry(Some(dir.path())).unwrap(), Some(dr4));
        assert_eq!(gaia_photometry(Some(&dr3)).unwrap(), Some(dr3));
    }

    #[test]
    fn a_catalog_finds_the_blind_index_beside_it() {
        let dir = tempfile::tempdir().unwrap();
        let stars = dir.path().join("stars-deep-gaia17.bin");
        std::fs::write(&stars, b"stars").unwrap();
        // No index beside the catalog: the usual resolution (none here).
        if std::env::var_os("SEIZA_BLIND_INDEX").is_none() {
            let without = blind_index_beside(None, &stars).unwrap();
            assert!(without.is_none_or(|path| !path.starts_with(dir.path())));
            let index = dir.path().join("blind-gaia16.idx");
            std::fs::write(&index, b"index").unwrap();
            let dr4 = dir.path().join("blind-gaia17.idx");
            std::fs::write(&dr4, b"DR4 index").unwrap();
            assert_eq!(blind_index_beside(None, &stars).unwrap(), Some(index));
            assert_eq!(
                blind_index_beside(None, &dir.path().join("stars-gaia.bin")).unwrap(),
                Some(dr4)
            );
        }
        // An explicit index always wins.
        let other = tempfile::tempdir().unwrap();
        let explicit = other.path().join("custom.idx");
        std::fs::write(&explicit, b"index").unwrap();
        assert_eq!(
            blind_index_beside(Some(&explicit), &stars).unwrap(),
            Some(explicit)
        );
    }

    #[test]
    fn catalog_search_starts_with_setup_directory() {
        assert_eq!(search_dirs().first(), Some(&default_catalog_dir()));
    }

    #[test]
    fn configured_catalog_directory_ignores_empty_values() {
        assert_eq!(configured_catalog_dir(None), None);
        assert_eq!(configured_catalog_dir(Some(OsString::new())), None);
        assert_eq!(
            configured_catalog_dir(Some(OsString::from("shared-catalogs"))),
            Some(PathBuf::from("shared-catalogs"))
        );
    }

    #[test]
    fn directory_argument_picks_the_best_catalog() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("stars-lite-tycho2.bin"), b"lite").unwrap();
        let picked = star_data(Some(dir.path())).unwrap();
        assert!(picked.ends_with("stars-lite-tycho2.bin"));

        std::fs::write(dir.path().join("stars-gaia.bin"), b"gaia").unwrap();
        let picked = star_data(Some(dir.path())).unwrap();
        assert!(picked.ends_with("stars-gaia.bin"), "prefers deeper catalog");

        std::fs::write(dir.path().join("stars-deep-gaia17.bin"), b"g17").unwrap();
        let picked = star_data(Some(dir.path())).unwrap();
        assert!(
            picked.ends_with("stars-deep-gaia17.bin"),
            "prefers deep G17"
        );

        std::fs::write(dir.path().join("stars-deep-gaia20.bin"), b"g20").unwrap();
        let picked = star_data(Some(dir.path())).unwrap();
        assert!(
            picked.ends_with("stars-deep-gaia20.bin"),
            "prefers the optional deepest G20 catalog when present"
        );
    }

    /// A star catalog of `count` stars at `path`.
    fn catalog_of(path: &Path, count: usize) {
        let mut builder = crate::catalog::TileSetBuilder::new(45, 2016.0, "test");
        for star in 0..count {
            builder.add(150.0, -60.0 + star as f64 * 0.01, 12.0);
        }
        builder.write_to(path).unwrap();
    }

    #[test]
    fn the_deepest_catalog_is_the_one_listing_far_more_stars() {
        // The standard bundle's directory comes first, as `search_dirs`
        // puts it; a deep catalog sits in the directory after it.
        let standard = tempfile::tempdir().unwrap();
        let legacy = tempfile::tempdir().unwrap();
        let dirs = [standard.path().to_path_buf(), legacy.path().to_path_buf()];
        let shallow = standard.path().join("stars-gaia.bin");
        catalog_of(&shallow, 10);

        // About as many stars is the same depth: the first stays.
        let same = legacy.path().join("stars-deep-gaia17.bin");
        catalog_of(&same, 15);
        assert_eq!(deepest_among(shallow.clone(), &dirs), shallow);

        // Over twice as many is deeper.
        catalog_of(&same, 40);
        assert_eq!(deepest_among(shallow.clone(), &dirs), same);

        // A first file that is no catalog gives way to one that is.
        std::fs::write(&shallow, b"not a catalog").unwrap();
        catalog_of(&same, 1);
        assert_eq!(deepest_among(shallow, &dirs), same);
    }

    #[test]
    fn a_given_star_catalog_is_kept_however_shallow() {
        let dir = tempfile::tempdir().unwrap();
        let given = dir.path().join("stars-lite-tycho2.bin");
        catalog_of(&given, 3);
        assert_eq!(deepest_star_data(Some(&given)).unwrap(), given);
        assert_eq!(deepest_star_data(Some(dir.path())).unwrap(), given);
    }

    #[test]
    fn directory_argument_resolves_index_objects_and_identifiers() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("custom-blind.idx"), b"idx").unwrap();
        std::fs::write(dir.path().join("objects.bin"), b"objects").unwrap();
        std::fs::write(dir.path().join("stars-lite-tycho2.ids.bin"), b"ids").unwrap();

        let index = blind_index(Some(dir.path())).unwrap().unwrap();
        assert!(index.ends_with("custom-blind.idx"), "extension fallback");
        assert!(objects(Some(dir.path())).unwrap().ends_with("objects.bin"));
        assert!(
            star_identifiers(Some(dir.path()))
                .unwrap()
                .ends_with("stars-lite-tycho2.ids.bin")
        );
    }

    #[test]
    fn object_distances_are_found_beside_the_object_catalog() {
        let dir = tempfile::tempdir().unwrap();
        let objects = dir.path().join("objects.bin");
        std::fs::write(&objects, b"objects").unwrap();
        let distances = dir.path().join("object-distances.bin");
        assert!(object_distances(Some(dir.path())).is_err());
        std::fs::write(&distances, b"distances").unwrap();
        assert_eq!(
            object_distances(Some(dir.path())).unwrap(),
            Some(distances.clone())
        );
        if std::env::var_os("SEIZA_OBJECT_DISTANCES").is_none() {
            assert_eq!(
                object_distances_beside(None, &objects).unwrap(),
                Some(distances)
            );
        }
        let other = tempfile::tempdir().unwrap();
        let explicit = other.path().join("custom-distances.bin");
        std::fs::write(&explicit, b"distances").unwrap();
        assert_eq!(
            object_distances_beside(Some(&explicit), &objects).unwrap(),
            Some(explicit)
        );
    }

    #[test]
    fn directory_argument_resolves_sky_annotation_catalogs() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("minor-bodies.bin"), b"mb").unwrap();
        std::fs::write(dir.path().join("transients.bin"), b"tr").unwrap();

        assert!(
            minor_bodies(Some(dir.path()))
                .unwrap()
                .ends_with("minor-bodies.bin")
        );
        assert!(
            transients(Some(dir.path()))
                .unwrap()
                .ends_with("transients.bin")
        );
    }

    #[test]
    fn set_env_var_that_resolves_nothing_is_an_error_not_a_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let error = env_candidate(
            "star catalog",
            "SEIZA_STAR_DATA",
            &dir.path().join("typo.bin"),
            STAR_DATA_NAMES,
            None,
        )
        .unwrap_err();
        assert!(matches!(error, DataPathError::EnvVar { .. }));
        assert!(error.to_string().contains("SEIZA_STAR_DATA"), "{error}");

        // An empty directory behind the variable is just as much an error
        let error = env_candidate(
            "star catalog",
            "SEIZA_STAR_DATA",
            dir.path(),
            STAR_DATA_NAMES,
            None,
        )
        .unwrap_err();
        assert!(matches!(error, DataPathError::EnvVar { .. }));

        std::fs::write(dir.path().join("stars-gaia.bin"), b"gaia").unwrap();
        let found = env_candidate(
            "star catalog",
            "SEIZA_STAR_DATA",
            dir.path(),
            STAR_DATA_NAMES,
            None,
        )
        .unwrap();
        assert!(found.ends_with("stars-gaia.bin"));
    }

    #[test]
    fn missing_paths_error_and_empty_directories_explain_expectations() {
        let dir = tempfile::tempdir().unwrap();
        let error = star_data(Some(&dir.path().join("nope.bin"))).unwrap_err();
        assert!(error.to_string().contains("does not exist"));
        let error = objects(Some(dir.path())).unwrap_err();
        assert!(error.to_string().contains("objects.bin"), "{error}");
        let error = transients(Some(dir.path())).unwrap_err();
        assert!(error.to_string().contains("transients.bin"), "{error}");
        // An explicit missing index errors; an omitted one is simply absent.
        assert!(blind_index(Some(&dir.path().join("no.idx"))).is_err());
    }
}
