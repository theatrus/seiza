//! Regional Gaia DR4 science catalogs with a memory-mapped sky index.

mod compact;
#[cfg(feature = "live-xp")]
mod live;
#[cfg(feature = "live-xp")]
pub use live::{GaiaDr4XpClient, GaiaDr4XpError};
mod xp;
pub use compact::GaiaDr4CompactBuilder;
pub use xp::write_xp_pack;

use super::{angular_separation_deg, tiles::Grid};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"SEIZAG41";
const CELL_MAGIC: &[u8; 8] = b"SEIZAG42";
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

/// A NESTED HEALPix cell in the Gaia source identifier at orders 0 through 12.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GaiaDr4Cell {
    /// HEALPix subdivision order.
    pub order: u8,
    /// NESTED pixel number at this order.
    pub pixel: u64,
}

impl GaiaDr4Cell {
    /// The order of the sky cells Seiza publishes regional science catalogs
    /// and XP packs for.
    pub const PUBLISHED_ORDER: u8 = 3;

    /// The cells at `order` that `cone` touches, by pixel number. A cell
    /// catalog answers a cone search only for a cone that touches no other
    /// cell, so a host can tell which cell catalog serves a field, or that
    /// none can because the field crosses a cell edge. Empty for an invalid
    /// cone or an order above 12. The cone's magnitude limit is not used.
    pub fn touching(order: u8, cone: GaiaDr4Cone) -> Vec<Self> {
        if order > 12 || !cone.is_valid() {
            return Vec::new();
        }
        let layer = healpix::get(order);
        let center = [
            cone.ra.rem_euclid(360.0).to_radians(),
            cone.dec.to_radians(),
        ];
        let mut pixels = vec![layer.hash(center)];
        if cone.radius_deg > 0.0 {
            pixels.extend(
                layer
                    .cone_coverage_approx_custom(5, center, cone.radius_deg.to_radians())
                    .into_flat_iter(),
            );
        }
        pixels.sort_unstable();
        pixels.dedup();
        pixels
            .into_iter()
            .map(|pixel| Self { order, pixel })
            .collect()
    }

    /// Source-ID interval selected by the Gaia archive, or None for an invalid cell.
    pub fn source_ids(self) -> Option<std::ops::Range<u64>> {
        if self.order > 12 || self.pixel >= (12 << (2 * self.order)) {
            return None;
        }
        let shift = 59 - 2 * self.order;
        Some((self.pixel << shift)..((self.pixel + 1) << shift))
    }

    fn bounds(self, max_mag: f32) -> io::Result<GaiaDr4Cone> {
        self.source_ids()
            .ok_or_else(|| invalid("invalid Gaia DR4 HEALPix cell"))?;
        let center = healpix::get(self.order).center(self.pixel);
        Ok(GaiaDr4Cone {
            ra: center.lon.to_degrees(),
            dec: center.lat.to_degrees(),
            // A conservative envelope for the curved cell and the measured
            // positions assigned to it by Gaia. The cell itself gates queries.
            radius_deg: (2.0 / f64::from(1_u32 << self.order)).to_degrees(),
            max_mag,
        })
    }

    fn covers(self, query: GaiaDr4Cone) -> bool {
        Self::touching(self.order, query) == [self]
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
    /// A compact column block or optional XP pack could not be decoded.
    #[error("invalid Gaia DR4 compact data: {0}")]
    Compact(#[from] io::Error),
    /// The on-demand XP manifest or a selected regional artifact could not be fetched.
    #[cfg(feature = "downloads")]
    #[error(transparent)]
    Download(#[from] seiza_download::Error),
    /// The XP lookup could not complete.
    #[cfg(feature = "live-xp")]
    #[error(transparent)]
    Xp(#[from] GaiaDr4XpError),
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
    xp: xp::Packs,
    grid: Grid,
    coverage: GaiaDr4Cone,
    cell: Option<GaiaDr4Cell>,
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
        out: impl Write,
        coverage: GaiaDr4Cone,
        stars: Vec<GaiaDr4Star>,
    ) -> io::Result<()> {
        Self::write(out, coverage, None, stars)
    }

    /// Encode a complete source-ID cell, including all its raw child partitions.
    pub fn write_cell(
        out: impl Write,
        cell: GaiaDr4Cell,
        max_mag: f32,
        stars: Vec<GaiaDr4Star>,
    ) -> io::Result<()> {
        Self::write(out, cell.bounds(max_mag)?, Some(cell), stars)
    }

    fn write(
        mut out: impl Write,
        coverage: GaiaDr4Cone,
        cell: Option<GaiaDr4Cell>,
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
            if cell.is_some_and(|c| !c.source_ids().unwrap().contains(&star.source_id))
                || !valid_star(&star, coverage)
                || !ids.insert(star.source_id)
            {
                return Err(invalid("invalid or repeated Gaia DR4 source"));
            }
            tiles[grid.tile_of(star.ra, star.dec) as usize].push(star);
        }

        if let Some(cell) = cell {
            out.write_all(CELL_MAGIC)?;
            for value in [u64::from(cell.order), cell.pixel, 0] {
                out.write_all(&value.to_le_bytes())?;
            }
            out.write_all(&f64::from(coverage.max_mag).to_le_bytes())?;
        } else {
            out.write_all(MAGIC)?;
            for value in [
                coverage.ra,
                coverage.dec,
                coverage.radius_deg,
                f64::from(coverage.max_mag),
            ] {
                out.write_all(&value.to_le_bytes())?;
            }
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
        if map.len() < data_start
            || (&map[..8] != MAGIC && &map[..8] != CELL_MAGIC && &map[..8] != compact::MAGIC)
        {
            return Err(invalid(
                "not a complete SEIZAG41, SEIZAG42 or SEIZAG43 Gaia DR4 catalog",
            ));
        }
        let read_f64 = |at| f64::from_le_bytes(map[at..at + 8].try_into().unwrap());
        let compact = &map[..8] == compact::MAGIC;
        let whole_sky = compact && map[8..16] == u64::MAX.to_le_bytes();
        if whole_sky && map[16..32] != [0; 16] {
            return Err(invalid("invalid all-sky compact header"));
        }
        let cell = if &map[..8] == CELL_MAGIC || (compact && !whole_sky) {
            let word = |at| u64::from_le_bytes(map[at..at + 8].try_into().unwrap());
            if word(24) != 0 {
                return Err(invalid("invalid Gaia DR4 HEALPix header"));
            }
            Some(GaiaDr4Cell {
                order: word(8)
                    .try_into()
                    .map_err(|_| invalid("invalid HEALPix order"))?,
                pixel: word(16),
            })
        } else {
            None
        };
        let coverage = if let Some(cell) = cell {
            cell.bounds(read_f64(32) as f32)?
        } else if whole_sky {
            GaiaDr4Cone {
                ra: 0.,
                dec: 0.,
                radius_deg: 180.,
                max_mag: read_f64(32) as f32,
            }
        } else {
            GaiaDr4Cone {
                ra: read_f64(8),
                dec: read_f64(16),
                radius_deg: read_f64(24),
                max_mag: read_f64(32) as f32,
            }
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
            xp: if compact {
                xp::Packs::open(path)?
            } else {
                Default::default()
            },
            map,
            grid,
            coverage,
            cell,
        })
    }

    /// The source-ID cell for a HEALPix shard. Cone-selected catalogs return None.
    pub fn cell(&self) -> Option<GaiaDr4Cell> {
        self.cell
    }

    /// Bounding cone and magnitude limit. For a cell shard the cell further limits queries.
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
                if self
                    .cell
                    .is_some_and(|c| !c.source_ids().unwrap().contains(&star.source_id))
                    || !valid_star(&star, self.coverage)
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
        if !self.coverage.covers(query) || self.cell.is_some_and(|cell| !cell.covers(query)) {
            return Err(GaiaDr4QueryError::OutsideCoverage);
        }
        let mut stars = Vec::new();
        for tile in self.grid.cone_tiles(query.ra, query.dec, query.radius_deg) {
            stars.extend(self.read_tile(tile)?.into_iter().filter(|star| {
                star.g <= query.max_mag && query.contains_position(star.ra, star.dec)
            }));
        }
        for star in &mut stars {
            if let Some(spectrum) = self.xp.get(star.source_id)? {
                star.xp = Some(spectrum);
            }
        }
        stars.sort_unstable_by(|a, b| a.g.total_cmp(&b.g).then(a.source_id.cmp(&b.source_id)));
        Ok(stars)
    }

    /// Query local science data and fill missing XP from Seiza's published packs.
    /// With the `live-xp` feature, use the local spectrum cache and request
    /// any spectra still missing from ESA. An offline manager uses local data.
    /// Stars without available spectra keep their science rows.
    #[cfg(feature = "downloads")]
    pub async fn cone_search_with_xp(
        &self,
        query: GaiaDr4Cone,
        manager: &seiza_download::CatalogManager,
    ) -> Result<Vec<GaiaDr4Star>, GaiaDr4QueryError> {
        let mut stars = self.cone_search(query)?;
        #[cfg(feature = "live-xp")]
        if stars.iter().any(|star| star.xp.is_none()) {
            let requested = stars
                .iter()
                .filter(|star| star.xp.is_none())
                .map(|star| (star.source_id, star.g))
                .collect();
            let mut spectra = GaiaDr4XpClient::new()?
                .resolve(requested, Some(manager))
                .await?;
            for star in stars.iter_mut().filter(|star| star.xp.is_none()) {
                star.xp = spectra.remove(&star.source_id);
            }
        }
        #[cfg(not(feature = "live-xp"))]
        {
            let mut brightest = std::collections::BTreeMap::<u16, f32>::new();
            for star in stars.iter().filter(|s| s.xp.is_none()) {
                brightest
                    .entry((star.source_id >> 53) as u16)
                    .and_modify(|g| *g = g.min(star.g))
                    .or_insert(star.g);
            }
            let paths = manager.ensure_dr4_xp(&brightest).await?;
            if !paths.is_empty() {
                let count = paths.len();
                let packs = xp::Packs::from_paths(paths, count)?;
                for star in stars.iter_mut().filter(|s| s.xp.is_none()) {
                    star.xp = packs.get(star.source_id)?;
                }
            }
        }
        Ok(stars)
    }

    fn read_tile(&self, tile: u32) -> Result<Vec<GaiaDr4Star>, GaiaDr4QueryError> {
        let start = read_offset(&self.map, tile as usize) as usize;
        let end = read_offset(&self.map, tile as usize + 1) as usize;
        if start == end {
            return Ok(Vec::new());
        }
        if &self.map[..8] == compact::MAGIC {
            return Ok(compact::decode(&self.map[start..end])?);
        }
        let (rows, remaining) = postcard::take_from_bytes(&self.map[start..end])?;
        if remaining.is_empty() {
            Ok(rows)
        } else {
            Err(postcard::Error::DeserializeBadEncoding.into())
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
    fn compact_blocks_preserve_science_and_load_an_optional_xp_pack() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("gaia-dr4.bin");
        let cell = GaiaDr4Cell {
            order: 3,
            pixel: 304,
        };
        let mut original = star(cell.source_ids().unwrap().start + 1, 0.0, 16.);
        original.dec = cell.bounds(17.).unwrap().dec;
        let mut spectrum = original.xp.take().unwrap();
        spectrum.flux[2] = None;
        spectrum.flux[3] = Some(-2e-17);
        let scratch = tempfile::tempfile().unwrap();
        let mut writer = GaiaDr4CompactBuilder::new(scratch, None, 17.).unwrap();
        writer.add_partition(vec![original.clone()]).unwrap();
        writer.write_to(File::create(&path).unwrap()).unwrap();
        let query = GaiaDr4Cone {
            ra: 0.,
            dec: original.dec,
            radius_deg: 0.1,
            max_mag: 17.,
        };
        let core = GaiaDr4Catalog::open(&path).unwrap();
        assert_eq!(core.cone_search(query).unwrap(), vec![original.clone()]);
        let dir = path.with_extension("xp");
        std::fs::create_dir(&dir).unwrap();
        let pack = dir.join("pixel-00000304.bin");
        write_xp_pack(
            File::create(&pack).unwrap(),
            304,
            &[(original.source_id, spectrum)].into(),
        )
        .unwrap();
        let catalog = GaiaDr4Catalog::open(&path).unwrap();
        let mut row = catalog.cone_search(query).unwrap().pop().unwrap();
        let xp = row.xp.take().unwrap();
        assert_eq!(row, original);
        assert!(xp.flux_error.iter().all(Option::is_none));
        assert!(xp.flux[2].is_none());
        assert!((xp.flux[3].unwrap() + 2e-17).abs() < 1e-21);
        drop(catalog);
        std::fs::write(pack, b"short").unwrap();
        assert!(GaiaDr4Catalog::open(&path).is_err());
    }

    #[test]
    fn cell_shards_check_queries_against_the_pixel_and_source_ids() {
        let cell = GaiaDr4Cell {
            order: 3,
            pixel: 304,
        };
        let bounds = cell.bounds(17.0).unwrap();
        let mut source = star(cell.source_ids().unwrap().start + 1, bounds.ra, 16.0);
        source.dec = bounds.dec;
        let mut file = tempfile::NamedTempFile::new().unwrap();
        GaiaDr4Catalog::write_cell(file.as_file_mut(), cell, 17.0, vec![source.clone()]).unwrap();
        let catalog = GaiaDr4Catalog::open(file.path()).unwrap();
        assert_eq!(catalog.cell(), Some(cell));
        assert_eq!(catalog.validate_regional().unwrap(), 1);
        assert_eq!(
            catalog
                .cone_search(GaiaDr4Cone {
                    radius_deg: 0.1,
                    ..bounds
                })
                .unwrap(),
            vec![source.clone()]
        );
        assert!(matches!(
            catalog.cone_search(bounds),
            Err(GaiaDr4QueryError::OutsideCoverage)
        ));
        // The cell's southern vertex is at (0, 0); this cone crosses it.
        assert!(matches!(
            catalog.cone_search(GaiaDr4Cone {
                ra: 0.0,
                dec: 0.05,
                radius_deg: 0.1,
                ..bounds
            }),
            Err(GaiaDr4QueryError::OutsideCoverage)
        ));
        // A host asks which cells a field touches before it fetches one.
        let inside = GaiaDr4Cone {
            radius_deg: 0.1,
            ..bounds
        };
        assert_eq!(
            GaiaDr4Cell::touching(GaiaDr4Cell::PUBLISHED_ORDER, inside),
            [cell]
        );
        let crossing = GaiaDr4Cell::touching(
            GaiaDr4Cell::PUBLISHED_ORDER,
            GaiaDr4Cone {
                ra: 0.0,
                dec: 0.05,
                radius_deg: 0.1,
                ..bounds
            },
        );
        assert!(
            crossing.len() > 1 && crossing.contains(&cell),
            "{crossing:?}"
        );
        assert!(crossing.is_sorted_by_key(|cell| cell.pixel));
        assert!(GaiaDr4Cell::touching(13, inside).is_empty());
        assert!(
            GaiaDr4Cell::touching(
                3,
                GaiaDr4Cone {
                    dec: 91.0,
                    ..inside
                }
            )
            .is_empty()
        );
        source.source_id = cell.source_ids().unwrap().end;
        assert!(GaiaDr4Catalog::write_cell(Vec::new(), cell, 17.0, vec![source]).is_err());
        assert!(
            GaiaDr4Cell {
                order: 13,
                pixel: 0
            }
            .source_ids()
            .is_none()
        );
        assert!(
            GaiaDr4Cell {
                order: 3,
                pixel: 768
            }
            .source_ids()
            .is_none()
        );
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
