//! Regional Gaia DR4 science catalogs with a memory-mapped sky index.

use super::{angular_separation_deg, tiles::Grid};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"SEIZAG41";
const HEADER_SIZE: usize = 8 + 4 * 8;
const BANDS: u32 = 180;
const ANGLE_EPSILON: f64 = 1e-10;
const GAIA_DR4_EPOCH: f64 = 2017.5;

/// An ICRS cone at the Gaia DR4 reference epoch, with a faint Gaia G limit.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GaiaDr4Cone {
    /// Right ascension in degrees.
    pub ra: f64,
    /// Declination in degrees.
    pub dec: f64,
    /// Angular radius in degrees.
    pub radius_deg: f64,
    /// Include sources with Gaia G magnitudes at or brighter than this limit.
    pub max_mag: f32,
}

impl GaiaDr4Cone {
    fn is_valid(self) -> bool {
        self.ra.is_finite()
            && (-90.0..=90.0).contains(&self.dec)
            && (0.0..=180.0).contains(&self.radius_deg)
            && self.max_mag.is_finite()
    }

    fn contains_position(self, ra: f64, dec: f64) -> bool {
        angular_separation_deg(self.ra, self.dec, ra, dec) <= self.radius_deg + ANGLE_EPSILON
    }

    fn covers(self, query: Self) -> bool {
        query.max_mag <= self.max_mag
            && (self.radius_deg == 180.0
                || angular_separation_deg(self.ra, self.dec, query.ra, query.dec)
                    + query.radius_deg
                    <= self.radius_deg + ANGLE_EPSILON)
    }
}

/// DR4 GSP-Phot distance and its 16th and 84th percentiles, in parsecs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GaiaDr4Distance {
    /// Published GSP-Phot distance estimate.
    pub distance_parsecs: f32,
    /// Lower confidence limit.
    pub lower_parsecs: f32,
    /// Upper confidence limit.
    pub upper_parsecs: f32,
}

/// Samples of the externally calibrated Gaia DR4 mean BP/RP spectrum.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GaiaDr4Spectrum {
    /// Flux density in W m⁻² nm⁻¹. A missing sample is outside the available band.
    pub flux: Vec<Option<f32>>,
    /// Standard errors in W m⁻² nm⁻¹ on the same grid.
    pub flux_error: Vec<Option<f32>>,
}

impl GaiaDr4Spectrum {
    /// Common wavelength grid, in nanometres, for the DR4 regional catalogs.
    pub const WAVELENGTHS_NM: [f32; 73] = {
        let mut wavelengths = [0.0; 73];
        let mut index = 0;
        while index < wavelengths.len() {
            wavelengths[index] = 330.0 + index as f32 * 10.0;
            index += 1;
        }
        wavelengths
    };
}

/// One Gaia DR4 source at J2017.5. Measurements unavailable in DR4 are absent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GaiaDr4Star {
    /// Source identifier in the Gaia DR4 namespace.
    pub source_id: u64,
    /// Right ascension, ICRS degrees.
    pub ra: f64,
    /// Declination, ICRS degrees.
    pub dec: f64,
    /// Gaia G-band mean magnitude.
    pub g: f32,
    /// Gaia BP-band mean magnitude.
    pub bp: Option<f32>,
    /// Gaia RP-band mean magnitude.
    pub rp: Option<f32>,
    /// Signal-to-noise ratio of the mean G-band flux.
    pub g_flux_over_error: Option<f32>,
    /// Signal-to-noise ratio of the mean BP-band flux.
    pub bp_flux_over_error: Option<f32>,
    /// Signal-to-noise ratio of the mean RP-band flux.
    pub rp_flux_over_error: Option<f32>,
    /// Renormalized unit weight error of the astrometric solution.
    pub ruwe: Option<f32>,
    /// Proper motion in right ascension times cos(dec), mas/yr.
    pub pmra: Option<f64>,
    /// Proper motion in declination, mas/yr.
    pub pmdec: Option<f64>,
    /// Published parallax in mas, which can be negative.
    pub parallax_mas: Option<f64>,
    /// Standard error of the parallax, in mas.
    pub parallax_error_mas: Option<f64>,
    /// Published GSP-Phot distance and its confidence interval.
    pub gsp_phot_distance: Option<GaiaDr4Distance>,
    /// Calibrated mean XP samples, when available.
    pub xp: Option<GaiaDr4Spectrum>,
}

impl GaiaDr4Star {
    /// The reference Julian year of the position and proper motions.
    pub const EPOCH: f64 = GAIA_DR4_EPOCH;
}

/// A catalog could not answer a cone search.
#[derive(Debug, thiserror::Error)]
pub enum GaiaDr4QueryError {
    /// A supplied coordinate, search radius, or magnitude limit is invalid.
    #[error("invalid Gaia DR4 cone")]
    InvalidCone,
    /// The cone or its magnitude limit would extend outside the catalog.
    #[error("the query exceeds the Gaia DR4 catalog's sky or magnitude coverage")]
    OutsideCoverage,
    /// A selected tile could not be decoded.
    #[error("invalid Gaia DR4 tile: {0}")]
    InvalidTile(#[from] postcard::Error),
}

/// A versioned, read-only regional Gaia DR4 catalog.
///
/// Each sky tile is decoded only when queried. Coverage comes from the
/// upstream selection, including where some measurements are unavailable.
pub struct GaiaDr4Catalog {
    map: memmap2::Mmap,
    grid: Grid,
    coverage: GaiaDr4Cone,
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn valid_star(star: &GaiaDr4Star, coverage: GaiaDr4Cone) -> bool {
    star.source_id > 0
        && star.source_id <= i64::MAX as u64
        && star.g.is_finite()
        && star.g <= coverage.max_mag
        && (0.0..360.0).contains(&star.ra)
        && (-90.0..=90.0).contains(&star.dec)
        && coverage.contains_position(star.ra, star.dec)
        && star.xp.as_ref().is_none_or(|xp| {
            let count = GaiaDr4Spectrum::WAVELENGTHS_NM.len();
            xp.flux.len() == count && xp.flux_error.len() == count
        })
}

impl GaiaDr4Catalog {
    /// Encode one regional catalog from records at J2017.5. Each source must
    /// be unique and within the declared sky and magnitude coverage. Install
    /// the resulting file atomically if there may be concurrent readers.
    pub fn write_regional(
        mut out: impl Write,
        coverage: GaiaDr4Cone,
        stars: Vec<GaiaDr4Star>,
    ) -> io::Result<()> {
        if !coverage.is_valid() {
            return Err(invalid("invalid Gaia DR4 catalog coverage"));
        }
        let grid = Grid::new(BANDS);
        let tile_count = grid.n_tiles() as usize;
        let mut tiles = vec![Vec::new(); tile_count];
        let mut ids = std::collections::HashSet::with_capacity(stars.len());
        for star in stars {
            if !valid_star(&star, coverage) || !ids.insert(star.source_id) {
                return Err(invalid("invalid or repeated Gaia DR4 source"));
            }
            tiles[grid.tile_of(star.ra, star.dec) as usize].push(star);
        }

        out.write_all(MAGIC)?;
        for value in [
            coverage.ra,
            coverage.dec,
            coverage.radius_deg,
            f64::from(coverage.max_mag),
        ] {
            out.write_all(&value.to_le_bytes())?;
        }
        // Tile boundaries are written first so opening the index needs no
        // scan of the measurements. Only one encoded tile is held at a time.
        let mut offset = (HEADER_SIZE + (tile_count + 1) * 8) as u64;
        for tile in &tiles {
            out.write_all(&offset.to_le_bytes())?;
            if !tile.is_empty() {
                offset +=
                    postcard::experimental::serialized_size(tile).map_err(io::Error::other)? as u64;
            }
        }
        out.write_all(&offset.to_le_bytes())?;
        for mut tile in tiles {
            if !tile.is_empty() {
                tile.sort_unstable_by_key(|star| star.source_id);
                postcard::to_io(&tile, &mut out).map_err(io::Error::other)?;
            }
        }
        out.flush()
    }

    /// Open and validate the index of a regional Gaia DR4 catalog.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: catalog publishers replace files atomically and never
        // modify or truncate a file in place while a reader holds it.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let grid = Grid::new(BANDS);
        let tile_count = grid.n_tiles() as usize;
        let data_start = HEADER_SIZE + (tile_count + 1) * 8;
        if map.len() < data_start || &map[..8] != MAGIC {
            return Err(invalid("not a complete SEIZAG41 Gaia DR4 catalog"));
        }
        let read_f64 = |at| f64::from_le_bytes(map[at..at + 8].try_into().unwrap());
        let coverage = GaiaDr4Cone {
            ra: read_f64(8),
            dec: read_f64(16),
            radius_deg: read_f64(24),
            max_mag: read_f64(32) as f32,
        };
        let first = read_offset(&map, 0);
        let mut previous = first;
        for tile in 1..=tile_count {
            let offset = read_offset(&map, tile);
            if offset < previous {
                return Err(invalid("Gaia DR4 tile offsets are not ordered"));
            }
            previous = offset;
        }
        if !coverage.is_valid() || first != data_start as u64 || previous != map.len() as u64 {
            return Err(invalid("invalid Gaia DR4 coverage or tile offsets"));
        }
        Ok(Self {
            map,
            grid,
            coverage,
        })
    }

    /// The sky and magnitude limits applied by the catalog builder.
    pub fn coverage(&self) -> GaiaDr4Cone {
        self.coverage
    }

    /// Decode every tile and verify source identifiers, tile placement, and
    /// spectrum lengths. Returns the number of sources in the catalog.
    pub fn validate_regional(&self) -> io::Result<usize> {
        let mut ids = std::collections::HashSet::new();
        for tile in 0..self.grid.n_tiles() {
            let rows = self.read_tile(tile).map_err(io::Error::other)?;
            for star in rows {
                if !valid_star(&star, self.coverage)
                    || self.grid.tile_of(star.ra, star.dec) != tile
                    || !ids.insert(star.source_id)
                {
                    return Err(invalid("invalid or repeated Gaia DR4 source"));
                }
            }
        }
        Ok(ids.len())
    }

    /// Read Gaia science measurements within an ICRS cone at J2017.5.
    pub fn cone_search(&self, query: GaiaDr4Cone) -> Result<Vec<GaiaDr4Star>, GaiaDr4QueryError> {
        if !query.is_valid() {
            return Err(GaiaDr4QueryError::InvalidCone);
        }
        if !self.coverage.covers(query) {
            return Err(GaiaDr4QueryError::OutsideCoverage);
        }
        let mut stars = Vec::new();
        for tile in self.grid.cone_tiles(query.ra, query.dec, query.radius_deg) {
            stars.extend(self.read_tile(tile)?.into_iter().filter(|star| {
                star.g <= query.max_mag && query.contains_position(star.ra, star.dec)
            }));
        }
        stars.sort_unstable_by(|a, b| a.g.total_cmp(&b.g).then(a.source_id.cmp(&b.source_id)));
        Ok(stars)
    }

    fn read_tile(&self, tile: u32) -> postcard::Result<Vec<GaiaDr4Star>> {
        let start = read_offset(&self.map, tile as usize) as usize;
        let end = read_offset(&self.map, tile as usize + 1) as usize;
        if start == end {
            return Ok(Vec::new());
        }
        let (rows, remaining) = postcard::take_from_bytes(&self.map[start..end])?;
        if remaining.is_empty() {
            Ok(rows)
        } else {
            Err(postcard::Error::DeserializeBadEncoding)
        }
    }
}

fn read_offset(map: &[u8], tile: usize) -> u64 {
    let at = HEADER_SIZE + 8 * tile;
    u64::from_le_bytes(map[at..at + 8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn star(source_id: u64, ra: f64, g: f32) -> GaiaDr4Star {
        GaiaDr4Star {
            source_id,
            ra,
            dec: 0.0,
            g,
            bp: Some(20.2),
            rp: Some(19.5),
            g_flux_over_error: Some(30.0),
            bp_flux_over_error: None,
            rp_flux_over_error: None,
            ruwe: Some(1.1),
            pmra: None,
            pmdec: None,
            parallax_mas: Some(-0.25),
            parallax_error_mas: Some(0.20),
            gsp_phot_distance: Some(GaiaDr4Distance {
                distance_parsecs: 700.0,
                lower_parsecs: 650.0,
                upper_parsecs: 800.0,
            }),
            xp: Some(GaiaDr4Spectrum {
                flux: vec![Some(1e-17); GaiaDr4Spectrum::WAVELENGTHS_NM.len()],
                flux_error: vec![None; GaiaDr4Spectrum::WAVELENGTHS_NM.len()],
            }),
        }
    }

    #[test]
    fn reads_faint_measurements_across_ra_zero_and_checks_coverage() {
        let coverage = GaiaDr4Cone {
            ra: 0.0,
            dec: 0.0,
            radius_deg: 0.3,
            max_mag: 20.0,
        };
        let stars = [star(1, 359.99, 19.9), star(2, 0.04, 20.0)];
        let mut file = tempfile::NamedTempFile::new().unwrap();
        GaiaDr4Catalog::write_regional(file.as_file_mut(), coverage, stars.to_vec()).unwrap();
        let catalog = GaiaDr4Catalog::open(file.path()).unwrap();
        let search = GaiaDr4Cone {
            radius_deg: 0.05,
            ..coverage
        };
        assert_eq!(catalog.cone_search(search).unwrap(), stars);
        let search = GaiaDr4Cone {
            max_mag: 19.95,
            ..search
        };
        assert_eq!(catalog.cone_search(search).unwrap(), stars[..1]);
        let search = GaiaDr4Cone {
            radius_deg: 0.4,
            ..coverage
        };
        assert!(matches!(
            catalog.cone_search(search),
            Err(GaiaDr4QueryError::OutsideCoverage)
        ));
    }
}
