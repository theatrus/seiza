//! Gaia XP spectra tiles for spectral colour calibration.
//!
//! Format `SEIZAXP1` (little-endian), the [`super::tiles`] layout with each
//! star's spectrum:
//!
//! ```text
//! magic        [u8; 8]  = b"SEIZAXP1"
//! n_bands      u32          declination bands from -90° to +90°
//! epoch        f64          positions are proper-motion corrected to this year
//! star_count   u64
//! n_samples    u16          wavelengths each spectrum is sampled at
//! wavelengths  f32 × n_samples, nanometres, increasing
//! attribution  u16 len + UTF-8 bytes (source + license note)
//! padding      to an 8-byte boundary
//! index        n_tiles ×  { offset: u64, count: u32 }
//! data         per tile, columnar: ra[u32; n]  dec[u32; n]  g[u16; n]
//!              source_id[i64; n]  scale[f32; n]  flux[u16; n × n_samples]
//!              (each tile padded to 4 bytes)
//! ```
//!
//! `g` is the Gaia G magnitude in the star tiles' quantization. A star's
//! flux at each wavelength is `scale × flux / 65535`: `scale` is its
//! largest flux, in W m⁻² nm⁻¹, so every spectrum keeps 16 bits of its
//! shape. Records within a tile are sorted brightest-first.

use super::tiles::{Grid, pack_dec, pack_mag, pack_ra, unpack_dec, unpack_mag, unpack_ra};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"SEIZAXP1";

/// A catalogue star with its Gaia XP spectrum, at the catalogue's epoch.
#[derive(Clone, Debug, PartialEq)]
pub struct SpectrumStar {
    /// ICRS degrees.
    pub ra: f64,
    pub dec: f64,
    /// Gaia G magnitude.
    pub g: f32,
    /// Gaia DR3 `source_id`.
    pub source_id: i64,
    /// Flux per nanometre at each of the catalogue's wavelengths,
    /// W m⁻² nm⁻¹.
    pub flux: Vec<f32>,
}

/// One packed record: RA, Dec, G, source_id, scale and the scaled flux.
type PackedStar = (u32, u32, u16, i64, f32, Vec<u16>);

fn record_size(samples: usize) -> u64 {
    4 + 4 + 2 + 8 + 4 + 2 * samples as u64
}

/// Accumulates stars in memory, then writes a `SEIZAXP1` file.
pub struct GaiaSpectraCatalogBuilder {
    grid: Grid,
    epoch: f64,
    wavelengths: Vec<f32>,
    attribution: String,
    tiles: Vec<Vec<PackedStar>>,
    count: u64,
}

impl GaiaSpectraCatalogBuilder {
    /// `n_bands` sets the tile size: 90 bands gives tiles of about 2°.
    /// Every spectrum is sampled at `wavelengths`, in nanometres.
    /// `attribution` records the data source and license inside the file.
    pub fn new(n_bands: u32, epoch: f64, wavelengths: Vec<f32>, attribution: &str) -> Self {
        let grid = Grid::new(n_bands);
        let tiles = vec![Vec::new(); grid.n_tiles() as usize];
        Self {
            grid,
            epoch,
            wavelengths,
            attribution: attribution.to_string(),
            tiles,
            count: 0,
        }
    }

    /// Add a star. Fails when its spectrum has another length than the
    /// catalogue's wavelengths, or no finite positive flux.
    pub fn add(&mut self, star: &SpectrumStar) -> io::Result<()> {
        if star.flux.len() != self.wavelengths.len() {
            return Err(invalid("a spectrum has another length than the catalog's"));
        }
        let scale = star
            .flux
            .iter()
            .copied()
            .filter(|flux| flux.is_finite())
            .fold(0.0_f32, f32::max);
        if scale <= 0.0 {
            return Err(invalid("a spectrum has no flux"));
        }
        let flux = star
            .flux
            .iter()
            .map(|flux| {
                if flux.is_finite() {
                    (flux / scale * 65535.0).round().clamp(0.0, 65535.0) as u16
                } else {
                    0
                }
            })
            .collect();
        let tile = self.grid.tile_of(star.ra, star.dec);
        self.tiles[tile as usize].push((
            pack_ra(star.ra),
            pack_dec(star.dec),
            pack_mag(star.g),
            star.source_id,
            scale,
            flux,
        ));
        self.count += 1;
        Ok(())
    }

    pub fn star_count(&self) -> u64 {
        self.count
    }

    pub fn write_to(mut self, path: &Path) -> io::Result<()> {
        let samples = self.wavelengths.len();
        let mut out = BufWriter::new(File::create(path)?);
        out.write_all(MAGIC)?;
        out.write_all(&self.grid.n_bands.to_le_bytes())?;
        out.write_all(&self.epoch.to_le_bytes())?;
        out.write_all(&self.count.to_le_bytes())?;
        out.write_all(&(samples as u16).to_le_bytes())?;
        for nm in &self.wavelengths {
            out.write_all(&nm.to_le_bytes())?;
        }
        let attribution = self.attribution.as_bytes();
        let attr_len = attribution.len().min(u16::MAX as usize);
        out.write_all(&(attr_len as u16).to_le_bytes())?;
        out.write_all(&attribution[..attr_len])?;

        let mut position = 8 + 4 + 8 + 8 + 2 + 4 * samples as u64 + 2 + attr_len as u64;
        let pad = position.next_multiple_of(8) - position;
        out.write_all(&vec![0u8; pad as usize])?;
        position += pad;

        let record = record_size(samples);
        let n_tiles = self.grid.n_tiles() as u64;
        let mut offset = position + n_tiles * 12;
        for tile in &mut self.tiles {
            tile.sort_by_key(|star| star.2);
            out.write_all(&offset.to_le_bytes())?;
            out.write_all(&(tile.len() as u32).to_le_bytes())?;
            offset += (tile.len() as u64 * record).next_multiple_of(4);
        }
        for tile in &self.tiles {
            for star in tile {
                out.write_all(&star.0.to_le_bytes())?;
            }
            for star in tile {
                out.write_all(&star.1.to_le_bytes())?;
            }
            for star in tile {
                out.write_all(&star.2.to_le_bytes())?;
            }
            for star in tile {
                out.write_all(&star.3.to_le_bytes())?;
            }
            for star in tile {
                out.write_all(&star.4.to_le_bytes())?;
            }
            for star in tile {
                for flux in &star.5 {
                    out.write_all(&flux.to_le_bytes())?;
                }
            }
            let data = tile.len() as u64 * record;
            out.write_all(&vec![0u8; (data.next_multiple_of(4) - data) as usize])?;
        }
        out.flush()
    }
}

/// A read-only, memory-mapped `SEIZAXP1` catalogue.
pub struct GaiaSpectraCatalog {
    map: memmap2::Mmap,
    grid: Grid,
    epoch: f64,
    star_count: u64,
    wavelengths: Vec<f32>,
    attribution: String,
    index: Vec<(u64, u32)>,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

impl GaiaSpectraCatalog {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        // Safety: the file is opened read-only; concurrent truncation would
        // fault, which is acceptable for locally managed data files.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        if map.len() < 30 || &map[..8] != MAGIC {
            return Err(invalid("not a SEIZAXP1 spectra catalog"));
        }
        let u16_at = |at: usize| u16::from_le_bytes(map[at..at + 2].try_into().unwrap());
        let u32_at = |at: usize| u32::from_le_bytes(map[at..at + 4].try_into().unwrap());
        let u64_at = |at: usize| u64::from_le_bytes(map[at..at + 8].try_into().unwrap());
        let n_bands = u32_at(8);
        if n_bands == 0 || n_bands > 10_000 {
            return Err(invalid("spectra catalog has an invalid band count"));
        }
        let epoch = f64::from_le_bytes(map[12..20].try_into().unwrap());
        let star_count = u64_at(20);
        let samples = u16_at(28) as usize;
        let attr_at = 30 + 4 * samples;
        if samples < 2 || map.len() < attr_at + 2 {
            return Err(invalid("spectra catalog header is truncated"));
        }
        let wavelengths = (0..samples)
            .map(|sample| {
                f32::from_le_bytes(map[30 + 4 * sample..34 + 4 * sample].try_into().unwrap())
            })
            .collect::<Vec<_>>();
        if wavelengths.windows(2).any(|pair| pair[1] <= pair[0]) {
            return Err(invalid("spectra catalog wavelengths do not increase"));
        }
        let attr_len = u16_at(attr_at) as usize;
        if map.len() < attr_at + 2 + attr_len {
            return Err(invalid("spectra catalog header is truncated"));
        }
        let attribution =
            String::from_utf8_lossy(&map[attr_at + 2..attr_at + 2 + attr_len]).into_owned();
        let grid = Grid::new(n_bands);
        let index_start = ((attr_at + 2 + attr_len) as u64).next_multiple_of(8) as usize;
        let n_tiles = grid.n_tiles() as usize;
        let index_end = index_start + n_tiles * 12;
        if map.len() < index_end {
            return Err(invalid("spectra catalog index is truncated"));
        }
        let record = record_size(samples);
        let mut index = Vec::with_capacity(n_tiles);
        for tile in 0..n_tiles {
            let at = index_start + tile * 12;
            let (offset, count) = (u64_at(at), u32_at(at + 8));
            let end = offset
                .checked_add(u64::from(count) * record)
                .ok_or_else(|| invalid("spectra catalog tile overflows"))?;
            if offset < index_end as u64 || end > map.len() as u64 {
                return Err(invalid("spectra catalog tile lies outside the file"));
            }
            index.push((offset, count));
        }
        Ok(Self {
            map,
            grid,
            epoch,
            star_count,
            wavelengths,
            attribution,
            index,
        })
    }

    /// The year positions were proper-motion corrected to.
    pub fn epoch(&self) -> f64 {
        self.epoch
    }

    pub fn star_count(&self) -> u64 {
        self.star_count
    }

    /// The wavelengths every spectrum is sampled at, in nanometres.
    pub fn wavelengths(&self) -> &[f32] {
        &self.wavelengths
    }

    pub fn attribution(&self) -> &str {
        &self.attribution
    }

    /// Stars within `radius_deg` of `(ra, dec)` down to G `max_mag`, with
    /// their spectra.
    pub fn cone_search(
        &self,
        ra: f64,
        dec: f64,
        radius_deg: f64,
        max_mag: f32,
    ) -> Vec<SpectrumStar> {
        let samples = self.wavelengths.len();
        let (sin_dec, cos_dec) = dec.to_radians().sin_cos();
        let cos_radius = radius_deg.to_radians().cos();
        let mut stars = Vec::new();
        for tile in self.grid.cone_tiles(ra, dec, radius_deg) {
            let (offset, count) = self.index[tile as usize];
            let (offset, n) = (offset as usize, count as usize);
            let column = |start: usize, width: usize| {
                &self.map[offset + start * n..offset + (start + width) * n]
            };
            let ras = column(0, 4);
            let decs = column(4, 4);
            let gs = column(8, 2);
            let ids = column(10, 8);
            let scales = column(18, 4);
            let fluxes = &self.map[offset + 22 * n..offset + (22 + 2 * samples) * n];
            for record in 0..n {
                let g = unpack_mag(u16::from_le_bytes([gs[2 * record], gs[2 * record + 1]]));
                // Sorted brightest-first: the rest of the tile is fainter.
                if g > max_mag {
                    break;
                }
                let star_ra = unpack_ra(u32::from_le_bytes(
                    ras[4 * record..4 * record + 4].try_into().unwrap(),
                ));
                let star_dec = unpack_dec(u32::from_le_bytes(
                    decs[4 * record..4 * record + 4].try_into().unwrap(),
                ));
                let (sin_d, cos_d) = star_dec.to_radians().sin_cos();
                let cos_separation =
                    sin_dec * sin_d + cos_dec * cos_d * (star_ra - ra).to_radians().cos();
                if cos_separation < cos_radius {
                    continue;
                }
                let scale =
                    f32::from_le_bytes(scales[4 * record..4 * record + 4].try_into().unwrap());
                let flux = fluxes[2 * samples * record..2 * samples * (record + 1)]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|bytes| f32::from(u16::from_le_bytes(*bytes)) / 65535.0 * scale)
                    .collect();
                stars.push(SpectrumStar {
                    ra: star_ra,
                    dec: star_dec,
                    g,
                    source_id: i64::from_le_bytes(
                        ids[8 * record..8 * record + 8].try_into().unwrap(),
                    ),
                    flux,
                });
            }
        }
        stars
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectra_round_trip_through_a_file_and_cone_search() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("spectra.bin");
        let wavelengths = vec![400.0, 500.0, 600.0];
        let mut builder = GaiaSpectraCatalogBuilder::new(90, 2026.0, wavelengths.clone(), "test");
        let star = |ra, dec, g, source_id, flux: [f32; 3]| SpectrumStar {
            ra,
            dec,
            g,
            source_id,
            flux: flux.to_vec(),
        };
        let stars = [
            star(56.75, 24.1, 3.0, 1, [1.0e-15, 2.0e-15, 1.5e-15]),
            star(56.8, 24.2, 12.5, 2, [3.0e-17, 2.0e-17, 1.0e-17]),
            star(359.95, 0.0, 9.0, 3, [1.0, 1.0, 1.0]),
        ];
        for star in &stars {
            builder.add(star).unwrap();
        }
        assert!(
            builder
                .add(&star(10.0, 10.0, 5.0, 4, [0.0, 0.0, 0.0]))
                .is_err()
        );
        let mut short = stars[0].clone();
        short.flux.pop();
        assert!(builder.add(&short).is_err());
        assert_eq!(builder.star_count(), 3);
        builder.write_to(&path).unwrap();

        let catalog = GaiaSpectraCatalog::open(&path).unwrap();
        assert_eq!((catalog.star_count(), catalog.epoch()), (3, 2026.0));
        assert_eq!(catalog.wavelengths(), &wavelengths[..]);
        assert_eq!(catalog.attribution(), "test");
        let found = catalog.cone_search(56.75, 24.1, 0.5, 20.0);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].source_id, 1);
        assert!((found[0].ra - 56.75).abs() < 1e-6 && (found[0].dec - 24.1).abs() < 1e-6);
        for (read, written) in found[0].flux.iter().zip(&stars[0].flux) {
            assert!((read / written - 1.0).abs() < 1e-4, "{read} {written}");
        }
        assert_eq!(found[1].source_id, 2);
        assert_eq!(catalog.cone_search(56.75, 24.1, 0.5, 10.0).len(), 1);
        let wrapped = catalog.cone_search(0.02, 0.0, 0.2, 20.0);
        assert_eq!(wrapped.len(), 1);
        assert_eq!(wrapped[0].source_id, 3);
        assert!(GaiaSpectraCatalog::open(&directory.path().join("missing")).is_err());
    }
}
