//! Independently compressed column blocks indexed by the solver's sky grid.
use super::*;
use std::io::{Read, Seek, SeekFrom};

pub(super) const MAGIC: &[u8; 8] = b"SEIZAG43";
const MAX_ROWS: usize = 65_536;
const ROW_BYTES: usize = 7 * 8 + 10 * 4;

// Transposing each fixed-width column by byte significance keeps like bits
// adjacent for zstd. Missing optional measurements have a canonical NaN.
fn column<const W: usize>(
    out: &mut Vec<u8>,
    rows: &[GaiaDr4Star],
    get: impl Fn(&GaiaDr4Star) -> [u8; W],
) {
    let start = out.len();
    out.resize(start + W * rows.len(), 0);
    for (i, row) in rows.iter().enumerate() {
        for (b, v) in get(row).into_iter().enumerate() {
            out[start + b * rows.len() + i] = v;
        }
    }
}

fn encode(rows: &[GaiaDr4Star]) -> io::Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(rows.len() * ROW_BYTES);
    column(&mut raw, rows, |s| s.source_id.to_le_bytes());
    column(&mut raw, rows, |s| s.ra.to_le_bytes());
    column(&mut raw, rows, |s| s.dec.to_le_bytes());
    macro_rules! optional {
        ($ty:ty, $($field:ident),*) => {$(column(&mut raw,rows,|s| s.$field.unwrap_or(<$ty>::NAN).to_le_bytes());)*};
    }
    optional!(f64, pmra, pmdec, parallax_mas, parallax_error_mas);
    column(&mut raw, rows, |s| s.g.to_le_bytes());
    optional!(
        f32,
        bp,
        rp,
        g_flux_over_error,
        bp_flux_over_error,
        rp_flux_over_error,
        ruwe
    );
    for index in 0..3 {
        column(&mut raw, rows, |s| {
            s.gsp_phot_distance
                .map(|d| [d.distance_parsecs, d.lower_parsecs, d.upper_parsecs][index])
                .unwrap_or(f32::NAN)
                .to_le_bytes()
        });
    }
    zstd::bulk::compress(&raw, 3)
}

struct Columns<'a> {
    raw: &'a [u8],
    n: usize,
    at: usize,
    row: usize,
}
impl Columns<'_> {
    fn next<const N: usize>(&mut self) -> [u8; N] {
        let bytes = std::array::from_fn(|b| self.raw[(self.at + b) * self.n + self.row]);
        self.at += N;
        bytes
    }
    fn number(&mut self) -> Option<f32> {
        let v = f32::from_le_bytes(self.next());
        (!v.is_nan()).then_some(v)
    }
    fn double(&mut self) -> Option<f64> {
        let v = f64::from_le_bytes(self.next());
        (!v.is_nan()).then_some(v)
    }
    fn star(&mut self) -> GaiaDr4Star {
        GaiaDr4Star {
            source_id: u64::from_le_bytes(self.next()),
            ra: f64::from_le_bytes(self.next()),
            dec: f64::from_le_bytes(self.next()),
            pmra: self.double(),
            pmdec: self.double(),
            parallax_mas: self.double(),
            parallax_error_mas: self.double(),
            g: f32::from_le_bytes(self.next()),
            bp: self.number(),
            rp: self.number(),
            g_flux_over_error: self.number(),
            bp_flux_over_error: self.number(),
            rp_flux_over_error: self.number(),
            ruwe: self.number(),
            gsp_phot_distance: match (self.number(), self.number(), self.number()) {
                (Some(distance_parsecs), Some(lower_parsecs), Some(upper_parsecs)) => {
                    Some(GaiaDr4Distance {
                        distance_parsecs,
                        lower_parsecs,
                        upper_parsecs,
                    })
                }
                _ => None,
            },
            xp: None,
        }
    }
}

pub(super) fn decode(mut block: &[u8]) -> io::Result<Vec<GaiaDr4Star>> {
    let mut stars = Vec::new();
    while !block.is_empty() {
        let header = block
            .get(..8)
            .ok_or_else(|| invalid("truncated Gaia science block"))?;
        let count = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
        let len = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize;
        if !(1..=MAX_ROWS).contains(&count) || len > block.len() - 8 {
            return Err(invalid("invalid Gaia science block length"));
        }
        let raw = zstd::bulk::decompress(&block[8..8 + len], count * ROW_BYTES)?;
        if raw.len() != count * ROW_BYTES {
            return Err(invalid("truncated Gaia science columns"));
        }
        stars.extend((0..count).map(|row| {
            Columns {
                raw: &raw,
                n: count,
                at: 0,
                row,
            }
            .star()
        }));
        block = &block[8 + len..];
    }
    Ok(stars)
}

/// Streams source-ID ordered partitions into spatially indexed, lossless G17 science blocks.
pub struct GaiaDr4CompactBuilder {
    spool: File,
    grid: Grid,
    blocks: Vec<Vec<(u64, u32)>>,
    cell: Option<GaiaDr4Cell>,
    coverage: GaiaDr4Cone,
    previous: u64,
}

impl GaiaDr4CompactBuilder {
    /// Use an empty scratch file for compressed blocks. None selects the full sky.
    pub fn new(spool: File, cell: Option<GaiaDr4Cell>, max_mag: f32) -> io::Result<Self> {
        if !max_mag.is_finite() {
            return Err(invalid("invalid magnitude limit"));
        }
        if spool.metadata()?.len() != 0 {
            return Err(invalid("science scratch file must be empty"));
        }
        let coverage = match cell {
            Some(c) => c.bounds(max_mag)?,
            None => GaiaDr4Cone {
                ra: 0.,
                dec: 0.,
                radius_deg: 180.,
                max_mag,
            },
        };
        let grid = Grid::new(BANDS);
        Ok(Self {
            blocks: vec![Vec::new(); grid.n_tiles() as usize],
            grid,
            spool,
            cell,
            coverage,
            previous: 0,
        })
    }

    /// Append one verified partition. XP spectra are delivered separately.
    pub fn add_partition(&mut self, stars: Vec<GaiaDr4Star>) -> io::Result<()> {
        let mut tiles = std::collections::BTreeMap::<u32, Vec<GaiaDr4Star>>::new();
        let range = self.cell.and_then(|c| c.source_ids());
        for s in stars {
            let finite = [
                s.bp,
                s.rp,
                s.g_flux_over_error,
                s.bp_flux_over_error,
                s.rp_flux_over_error,
                s.ruwe,
            ]
            .into_iter()
            .flatten()
            .all(f32::is_finite)
                && [s.pmra, s.pmdec, s.parallax_mas, s.parallax_error_mas]
                    .into_iter()
                    .flatten()
                    .all(f64::is_finite)
                && s.gsp_phot_distance.is_none_or(|d| {
                    [d.distance_parsecs, d.lower_parsecs, d.upper_parsecs]
                        .into_iter()
                        .all(f32::is_finite)
                });
            if !finite
                || !valid_star(&s, self.coverage)
                || s.source_id <= self.previous
                || range.as_ref().is_some_and(|r| !r.contains(&s.source_id))
                || s.xp.is_some()
            {
                return Err(invalid("invalid compact Gaia science row"));
            }
            self.previous = s.source_id;
            tiles
                .entry(self.grid.tile_of(s.ra, s.dec))
                .or_default()
                .push(s);
        }
        for (tile, rows) in tiles {
            for chunk in rows.chunks(MAX_ROWS) {
                let data = encode(chunk)?;
                let pos = self.spool.stream_position()?;
                self.spool.write_all(&(chunk.len() as u32).to_le_bytes())?;
                self.spool.write_all(&(data.len() as u32).to_le_bytes())?;
                self.spool.write_all(&data)?;
                self.blocks[tile as usize].push((pos, (data.len() + 8) as u32));
            }
        }
        Ok(())
    }

    /// Finish a complete catalog, writing the tile directory before the compressed blocks.
    pub fn write_to(mut self, mut out: impl Write) -> io::Result<()> {
        out.write_all(MAGIC)?;
        let (order, pixel) = self
            .cell
            .map_or((u64::MAX, 0), |c| (u64::from(c.order), c.pixel));
        for w in [order, pixel, 0] {
            out.write_all(&w.to_le_bytes())?;
        }
        out.write_all(&f64::from(self.coverage.max_mag).to_le_bytes())?;
        let mut offset = (HEADER_SIZE + 8 * (self.blocks.len() + 1)) as u64;
        for tile in &self.blocks {
            out.write_all(&offset.to_le_bytes())?;
            offset += tile.iter().map(|b| u64::from(b.1)).sum::<u64>();
        }
        out.write_all(&offset.to_le_bytes())?;
        let mut buf = Vec::new();
        for (at, len) in self.blocks.into_iter().flatten() {
            self.spool.seek(SeekFrom::Start(at))?;
            buf.resize(len as usize, 0);
            self.spool.read_exact(&mut buf)?;
            out.write_all(&buf)?;
        }
        out.flush()
    }
}
