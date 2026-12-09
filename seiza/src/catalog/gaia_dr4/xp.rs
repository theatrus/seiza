//! Optional order-3 XP packs, joined to source rows by the full Gaia source ID.
use super::*;
use std::collections::BTreeMap;

const MAGIC: &[u8; 8] = b"SEIZAXP1";
const HEADER: usize = 32;
const SAMPLES: usize = GaiaDr4Spectrum::WAVELENGTHS_NM.len();
const BLOCK: usize = 16;
const SERIES: usize = 2 * SAMPLES + 4 * SAMPLES.div_ceil(BLOCK);
const RECORD: usize = 2 * SERIES;

fn encode_series(mut out: impl Write, values: &[Option<f32>]) -> io::Result<()> {
    if values.len() != SAMPLES {
        return Err(invalid("invalid XP wavelength grid"));
    }
    for chunk in values.chunks(BLOCK) {
        let mut peak = 0.0f32;
        for value in chunk.iter().flatten() {
            if !value.is_finite() {
                return Err(invalid("nonfinite XP sample"));
            }
            peak = peak.max(value.abs());
        }
        let scale = if peak == 0.0 {
            0.0
        } else {
            (peak / 32767.0).max(f32::from_bits(1))
        };
        out.write_all(&scale.to_le_bytes())?;
        for value in chunk {
            let packed = match value {
                None => i16::MIN,
                Some(_) if scale == 0.0 => 0,
                Some(v) => (v / scale).round().clamp(-32767.0, 32767.0) as i16,
            };
            out.write_all(&packed.to_le_bytes())?;
        }
    }
    Ok(())
}

fn decode_series(mut data: &[u8]) -> io::Result<Vec<Option<f32>>> {
    let mut samples = Vec::with_capacity(SAMPLES);
    while samples.len() < SAMPLES {
        let scale = f32::from_le_bytes(data[..4].try_into().unwrap());
        if !scale.is_finite() || scale < 0.0 {
            return Err(invalid("invalid XP scale"));
        }
        data = &data[4..];
        for _ in 0..BLOCK.min(SAMPLES - samples.len()) {
            let q = i16::from_le_bytes(data[..2].try_into().unwrap());
            samples.push((q != i16::MIN).then(|| f32::from(q) * scale));
            data = &data[2..];
        }
    }
    Ok(samples)
}

/// Write calibrated DR4 samples for one order-3 cell in source-ID order.
pub fn write_xp_pack(
    mut out: impl Write,
    pixel: u64,
    spectra: &BTreeMap<u64, GaiaDr4Spectrum>,
) -> io::Result<()> {
    let range = GaiaDr4Cell { order: 3, pixel }
        .source_ids()
        .ok_or_else(|| invalid("invalid XP pixel"))?;
    out.write_all(MAGIC)?;
    for w in [pixel, spectra.len() as u64, 0] {
        out.write_all(&w.to_le_bytes())?;
    }
    for id in spectra.keys() {
        if *id == 0 || !range.contains(id) {
            return Err(invalid("XP source outside shard"));
        }
        out.write_all(&id.to_le_bytes())?;
    }
    for xp in spectra.values() {
        encode_series(&mut out, &xp.flux)?;
        encode_series(&mut out, &xp.flux_error)?;
    }
    out.flush()
}

#[derive(Default)]
pub(super) struct Packs(BTreeMap<u64, memmap2::Mmap>);
impl Packs {
    pub(super) fn open(science: &Path) -> io::Result<Self> {
        let mut paths = Vec::new();
        // The flat filenames are catalog-manager installs. Older pilot packs
        // live beside the science file in a separate .xp directory.
        let parent = science
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        for entry in std::fs::read_dir(parent)? {
            let path = entry?.path();
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("gaia-dr4-xp-pixel-") && n.ends_with(".bin"))
            {
                paths.push(path);
            }
        }
        let flat_count = paths.len();
        match std::fs::read_dir(science.with_extension("xp")) {
            Ok(dir) => {
                for entry in dir {
                    let path = entry?.path();
                    if path.extension().is_some_and(|s| s == "bin") {
                        paths.push(path);
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            Err(e) => return Err(e),
        }
        Self::from_paths(paths, flat_count)
    }

    pub(super) fn from_paths(
        paths: Vec<std::path::PathBuf>,
        flat_count: usize,
    ) -> io::Result<Self> {
        let mut packs = BTreeMap::new();
        let mut flat_pixels = std::collections::BTreeSet::new();
        for (i, path) in paths.into_iter().enumerate() {
            let file = File::open(&path)?;
            // SAFETY: like the science file, packs are installed with atomic replacement.
            let map = unsafe { memmap2::Mmap::map(&file)? };
            if map.len() < HEADER || &map[..8] != MAGIC || map[24..32] != [0; 8] {
                return Err(invalid("invalid XP pack header"));
            }
            let pixel = u64::from_le_bytes(map[8..16].try_into().unwrap());
            if i < flat_count {
                if path.file_name().and_then(|n| n.to_str())
                    != Some(&format!("gaia-dr4-xp-pixel-{pixel:08}.bin"))
                {
                    return Err(invalid("XP pack filename and pixel disagree"));
                }
                flat_pixels.insert(pixel);
            } else if flat_pixels.contains(&pixel) {
                continue;
            }
            let n = u64::from_le_bytes(map[16..24].try_into().unwrap());
            if n.checked_mul((8 + RECORD) as u64)
                .and_then(|s| s.checked_add(HEADER as u64))
                != Some(map.len() as u64)
            {
                return Err(invalid("truncated XP pack"));
            }
            let range = GaiaDr4Cell { order: 3, pixel }
                .source_ids()
                .ok_or_else(|| invalid("invalid XP pixel"))?;
            let mut last = 0;
            for &id in map[HEADER..HEADER + n as usize * 8].as_chunks::<8>().0 {
                let id = u64::from_le_bytes(id);
                if id <= last || !range.contains(&id) {
                    return Err(invalid("invalid XP source ID order"));
                }
                last = id;
            }
            if packs.insert(pixel, map).is_some() {
                return Err(invalid("duplicate XP shard"));
            }
        }
        Ok(Self(packs))
    }
    pub(super) fn get(&self, id: u64) -> io::Result<Option<GaiaDr4Spectrum>> {
        let Some(map) = self.0.get(&(id >> 53)) else {
            return Ok(None);
        };
        let n = (map.len() - HEADER) / (8 + RECORD);
        let key = |i: usize| {
            u64::from_le_bytes(map[HEADER + 8 * i..HEADER + 8 * i + 8].try_into().unwrap())
        };
        let (mut lo, mut hi) = (0, n);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if key(mid) < id {
                lo = mid + 1
            } else {
                hi = mid
            }
        }
        if lo == n || key(lo) != id {
            return Ok(None);
        }
        let at = HEADER + 8 * n + RECORD * lo;
        Ok(Some(GaiaDr4Spectrum {
            flux: decode_series(&map[at..at + SERIES])?,
            flux_error: decode_series(&map[at + SERIES..at + RECORD])?,
        }))
    }
}
