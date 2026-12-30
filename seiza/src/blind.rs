//! Blind plate solving: no position hint, only a plausible pixel-scale
//! range.
//!
//! The approach is hypothesis-and-verify. A [`BlindIndex`] holds 4-star
//! patterns built from the catalog's bright stars: each pattern's six
//! pairwise distances, divided by the largest, form a 5-value descriptor
//! that is invariant to rotation, scale, translation, and parity. Image
//! patterns built the same way look up candidates in a quantized hash of
//! that descriptor; every candidate implies a field center and pixel
//! scale, and the strongest hypotheses are handed to the hinted solver
//! ([`crate::solve::solve`]) for verification and refinement.

use crate::catalog::{CatalogStar, StarCatalog};
use crate::detect::DetectedStar;
use crate::solve::{Solution, SolveHint, SolveLimits};
use crate::wcs::Wcs;
use memmap2::{Mmap, MmapOptions};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

mod ladder;
pub use ladder::IndexLadder;

#[derive(Debug, Clone)]
pub struct BlindParams {
    /// Pixel-scale search range, arcseconds per pixel
    pub min_scale_arcsec_px: f64,
    pub max_scale_arcsec_px: f64,
    /// Catalog stars brighter than this build the pattern index
    pub index_mag_limit: f32,
    /// Longest allowed pattern edge on the sky, degrees. Should be around
    /// half of the smallest field of view you expect to solve.
    pub max_pattern_deg: f64,
    /// How many hypotheses to verify before giving up
    pub max_hypotheses: usize,
    /// How many hypotheses to score with the coarse catalog projection
    /// before verification, at least `max_hypotheses`. Smoothed multi-vote
    /// regions are cheap to produce across a whole-sky search, so an image
    /// that will never solve pays to score every one of them — this caps
    /// that worst case.
    pub max_coarse_hypotheses: usize,
    /// Minimum matched stars to accept a blind verification — chance
    /// alignments of a handful of stars are common across a whole-sky
    /// search, so this must be stricter than the hinted solver's floor
    pub min_matches: usize,
    /// Maximum accepted RMS residual, in pixels (scale-relative — an
    /// arcsecond cap would reject coarse-scale images out of hand)
    pub max_rms_px: f64,
    /// The largest accepted [`Solution::false_match_probability`], counting
    /// every field the search scored. One in a billion by default: a whole
    /// sky offers many chances to be fooled, and a true field scores far
    /// below this.
    pub max_false_match_probability: f64,
    /// SIP distortion polynomial order for the accepted solution (0 or 1 =
    /// linear only). Hypothesis verification always runs linear; the final
    /// solution is re-fitted at this order when it improves the residual.
    pub sip_order: u8,
}

impl Default for BlindParams {
    fn default() -> Self {
        Self {
            min_scale_arcsec_px: 0.1,
            max_scale_arcsec_px: 20.0,
            index_mag_limit: 12.7,
            max_pattern_deg: 6.0,
            max_hypotheses: 400,
            max_coarse_hypotheses: 20_000,
            min_matches: 12,
            max_rms_px: 2.0,
            max_false_match_probability: crate::solve::SURE_FALSE_MATCH_PROBABILITY,
            sip_order: 0,
        }
    }
}

/// Pattern tiers: disc radius on the sky (degrees) paired with the
/// magnitude cap that keeps a typical disc at ~15-20 stars. Patterns are
/// anchored at stars that are the brightest within their disc; a field
/// that fully contains a disc sees the identical star set the index saw.
///
/// These tiers are part of the serialized index contract: any change to
/// this table, `BINS`, `descriptor`, `canonical_quad`, or the per-tier
/// disc-member truncation rule in `BlindIndex::build` changes which
/// patterns exist or how they hash, and MUST bump `INDEX_TIER_SCHEMA` or
/// every previously hosted `.idx` silently stops matching images.
const TIERS: &[(f64, f32)] = &[
    (6.0, 6.1),
    (3.0, 7.6),
    (1.5, 9.2),
    (0.75, 10.7),
    (0.4, 11.8),
    // Sub-degree fields; only fills from catalogs deeper than Tycho-2
    (0.2, 12.7),
    (0.1, 14.2),
    (0.06, 16.0),
];
/// Descriptor quantization bins per dimension.
const BINS: f64 = 128.0;
/// Probe the neighboring bin when a descriptor value is this close to a
/// bin edge (descriptor units). Measured image-vs-catalog descriptor
/// noise on real frames is below 0.0007; this is ~3x that.
const PROBE_EPSILON: f64 = 0.002;
/// Descriptor match tolerance in bins (probes adjacent bins).
const N_IMAGE_STARS: usize = 32;
/// Anchors of local windows enumerated between checks of the
/// [`SolveLimits`].
const ANCHORS_PER_CHECK: usize = 64;
/// Coarse position-only matches a hypothesis needs before verification
/// engages the rank-robust fallback ([`coarse_match_count`] projects
/// zero or one for random descriptor collisions).
const RR_VERIFY_COARSE_FLOOR: usize = 10;
/// A region with at least this many votes, and [`STANDOUT_RATIO`] times
/// the next region's, is verified before the others are scored. A field
/// that solves gets tens or hundreds of votes against a handful for the
/// next region (263 to 5 for a 26 MP M45 frame, 47 to 4 for a 2 MP
/// galaxy); fields that need the coarse score lead by one or two.
const STANDOUT_VOTES: u32 = 20;
/// See [`STANDOUT_VOTES`].
const STANDOUT_RATIO: u32 = 4;
/// A linear fit with an RMS residual of at most this many pixels leaves a
/// SIP polynomial nothing to take up, so a blind solve asked for SIP that
/// can't refine one doesn't solve the field again for it.
const LINEAR_ENOUGH_PX: f64 = 0.5;
/// Quads looked up before the first early check for a standout region;
/// each later chunk is twice the one before.
const FIRST_QUAD_CHUNK: usize = 256;
/// Bound the temporary per-anchor vectors created by parallel index
/// generation. Deep Gaia tiers contain tens of millions of stars; collecting
/// one `Vec` per anchor for an entire tier can otherwise consume gigabytes
/// before any patterns are merged.
const INDEX_ANCHOR_BATCH: usize = 65_536;
const INDEX_MAGIC: &[u8; 8] = b"SEIZABI1";
const COMPACT_INDEX_MAGIC: &[u8; 8] = b"SEIZABI2";
const INDEX_HEADER_SIZE: usize = 64;
const PATTERN_RECORD_SIZE: usize = 11 * size_of::<f32>();
const SERIALIZE_BATCH: usize = 65_536;
const INDEX_TIER_SCHEMA: u32 = 1;
/// Header offset of the index's flags, zero in indexes written before
/// there were any. Readers that predate a flag ignore it.
const INDEX_FLAGS_OFFSET: usize = 56;
/// Flag: each key's patterns are stored together, in key order, so the
/// candidate array counts up from zero and a lookup's patterns are one
/// contiguous run. Indexes written without it still read the same.
const INDEX_FLAG_KEY_ORDER: u32 = 1;

#[derive(Clone, Copy)]
struct Pattern {
    /// Tangent-plane coordinates (degrees) of the four stars about the
    /// pattern centroid, in canonical vertex order
    points: [(f32, f32); 4],
    /// Pattern centroid on the sky
    center: (f32, f32),
    /// Longest pairwise separation, degrees
    max_edge_deg: f32,
}

impl Pattern {
    fn points_f64(&self) -> [(f64, f64); 4] {
        self.points.map(|(x, y)| (x as f64, y as f64))
    }
}

/// Coarse (RA, Dec, log-scale) vote bucket for a field hypothesis.
type HypothesisKey = (i64, i64, i64);
/// Vote count with the implied field center and pixel scale.
type Hypothesis = (u32, (f64, f64), f64, Wcs);
type SmoothedHypothesis = (HypothesisKey, u32, (f64, f64), f64, Wcs);
type RankedHypothesis = (usize, u32, (f64, f64), f64, Wcs);

/// The regions non-max suppression has kept, filed in cells of 5 × 5 × 3
/// buckets. A kept region suppresses every bucket within 2 in centre and 1
/// in scale of its own, so a bucket's question only needs the kept regions
/// in the few cells its box overlaps, where marking each kept region's 75
/// neighbouring buckets took most of a blind search's ranking.
#[derive(Default)]
struct SuppressionGrid {
    cells: FxHashMap<HypothesisKey, Vec<HypothesisKey>>,
}

impl SuppressionGrid {
    const REACH: (i64, i64, i64) = (2, 2, 1);
    const CELL: (i64, i64, i64) = (5, 5, 3);

    fn cell(key: HypothesisKey) -> HypothesisKey {
        (
            key.0.div_euclid(Self::CELL.0),
            key.1.div_euclid(Self::CELL.1),
            key.2.div_euclid(Self::CELL.2),
        )
    }

    /// Whether a kept region lies within reach of `key`.
    fn suppresses(&self, key: HypothesisKey) -> bool {
        let low = Self::cell((
            key.0 - Self::REACH.0,
            key.1 - Self::REACH.1,
            key.2 - Self::REACH.2,
        ));
        let high = Self::cell((
            key.0 + Self::REACH.0,
            key.1 + Self::REACH.1,
            key.2 + Self::REACH.2,
        ));
        (low.0..=high.0).any(|cx| {
            (low.1..=high.1).any(|cy| {
                (low.2..=high.2).any(|cz| {
                    self.cells.get(&(cx, cy, cz)).is_some_and(|keys| {
                        keys.iter().any(|kept| {
                            (kept.0 - key.0).abs() <= Self::REACH.0
                                && (kept.1 - key.1).abs() <= Self::REACH.1
                                && (kept.2 - key.2).abs() <= Self::REACH.2
                        })
                    })
                })
            })
        })
    }

    fn keep(&mut self, key: HypothesisKey) {
        self.cells.entry(Self::cell(key)).or_default().push(key);
    }
}

fn smooth_hypotheses(hypotheses: &FxHashMap<HypothesisKey, Hypothesis>) -> Vec<SmoothedHypothesis> {
    hypotheses
        .keys()
        .map(|&key| {
            let mut sum = 0;
            let mut representative: Option<(HypothesisKey, &Hypothesis)> = None;
            for dx in -1..=1i64 {
                for dy in -1..=1i64 {
                    for dz in -1..=1i64 {
                        let neighbor_key = (key.0 + dx, key.1 + dy, key.2 + dz);
                        if let Some(hypothesis) = hypotheses.get(&neighbor_key) {
                            sum += hypothesis.0;
                            let replace = representative.is_none_or(|(best_key, best)| {
                                hypothesis.0 > best.0
                                    || (hypothesis.0 == best.0 && neighbor_key < best_key)
                            });
                            if replace {
                                representative = Some((neighbor_key, hypothesis));
                            }
                        }
                    }
                }
            }
            // `key` came from the map, so its own bucket always supplies a
            // representative. Carry the strongest direct-vote bucket's WCS
            // instead of the WCS attached to whichever smoothed bucket NMS
            // happens to retain.
            let (_, (_, implied, scale, coarse_wcs)) = representative.unwrap();
            (key, sum, *implied, *scale, coarse_wcs.clone())
        })
        .collect()
}

/// Whether the leading region's votes, against the next region's, make it
/// worth verifying before any other region is scored.
fn stands_out(first: Option<u32>, second: Option<u32>) -> bool {
    first.is_some_and(|first| {
        first >= STANDOUT_VOTES && first >= STANDOUT_RATIO.saturating_mul(second.unwrap_or(0))
    })
}

/// The leading region of `hypotheses`, ranked as the full search ranks
/// regions, when it stands out.
fn standout_region(
    hypotheses: &FxHashMap<HypothesisKey, Hypothesis>,
) -> Option<(HypothesisKey, Hypothesis)> {
    let mut smoothed = smooth_hypotheses(hypotheses);
    smoothed.sort_by_key(|entry| std::cmp::Reverse(entry.1));
    let mut kept = SuppressionGrid::default();
    let mut leaders = smoothed.into_iter().filter(|entry| {
        let keep = !kept.suppresses(entry.0);
        if keep {
            kept.keep(entry.0);
        }
        keep
    });
    let (key, votes, implied, scale, coarse_wcs) = leaders.next()?;
    let second = leaders.next().map(|entry| entry.1);
    stands_out(Some(votes), second).then_some((key, (votes, implied, scale, coarse_wcs)))
}

/// A searchable pattern index over a catalog's bright stars, frozen into
/// sorted arrays: hash-free branchless binary search per lookup, cache
/// friendly, and directly serializable.
pub struct BlindIndex {
    index_mag_limit: f32,
    max_pattern_deg: f32,
    /// Star count of the catalog the index was built from; 0 when unknown
    /// (indexes written before the field existed). Purely diagnostic — a
    /// mismatched runtime catalog still fails safe (nothing verifies).
    source_star_count: u64,
    storage: BlindIndexStorage,
}

enum BlindIndexStorage {
    Built {
        keys: Vec<u64>,
        starts: Vec<u32>,
        candidates: Vec<u32>,
        patterns: Vec<Pattern>,
    },
    Mapped(MappedIndex),
}

struct MappedIndex {
    map: Mmap,
    key_bytes: usize,
    keys_offset: usize,
    starts_offset: usize,
    candidates_offset: usize,
    patterns_offset: usize,
    keys_len: usize,
    candidates_len: usize,
    patterns_len: usize,
    /// [`INDEX_FLAG_KEY_ORDER`]: candidate `i` is pattern `i`.
    key_order: bool,
}

impl BlindIndex {
    fn keys_len(&self) -> usize {
        match &self.storage {
            BlindIndexStorage::Built { keys, .. } => keys.len(),
            BlindIndexStorage::Mapped(index) => index.keys_len,
        }
    }

    fn candidates_len(&self) -> usize {
        match &self.storage {
            BlindIndexStorage::Built { candidates, .. } => candidates.len(),
            BlindIndexStorage::Mapped(index) => index.candidates_len,
        }
    }

    fn key_at(&self, index: usize) -> u64 {
        match &self.storage {
            BlindIndexStorage::Built { keys, .. } => keys[index],
            BlindIndexStorage::Mapped(mapped) => {
                let at = mapped.keys_offset + index * mapped.key_bytes;
                let mut bytes = [0; 8];
                bytes[..mapped.key_bytes].copy_from_slice(&mapped.map[at..at + mapped.key_bytes]);
                u64::from_le_bytes(bytes)
            }
        }
    }

    fn start_at(&self, index: usize) -> u32 {
        match &self.storage {
            BlindIndexStorage::Built { starts, .. } => starts[index],
            BlindIndexStorage::Mapped(mapped) => {
                read_u32(&mapped.map, mapped.starts_offset + index * size_of::<u32>())
            }
        }
    }

    fn candidate_at(&self, index: usize) -> u32 {
        match &self.storage {
            BlindIndexStorage::Built { candidates, .. } => candidates[index],
            BlindIndexStorage::Mapped(mapped) if mapped.key_order => index as u32,
            BlindIndexStorage::Mapped(mapped) => read_u32(
                &mapped.map,
                mapped.candidates_offset + index * size_of::<u32>(),
            ),
        }
    }

    fn pattern_at(&self, index: usize) -> Pattern {
        match &self.storage {
            BlindIndexStorage::Built { patterns, .. } => patterns[index],
            BlindIndexStorage::Mapped(mapped) => {
                let mut offset = mapped.patterns_offset + index * PATTERN_RECORD_SIZE;
                let mut points = [(0.0, 0.0); 4];
                for point in &mut points {
                    point.0 = read_f32(&mapped.map, offset);
                    point.1 = read_f32(&mapped.map, offset + 4);
                    offset += 8;
                }
                let center = (
                    read_f32(&mapped.map, offset),
                    read_f32(&mapped.map, offset + 4),
                );
                Pattern {
                    points,
                    center,
                    max_edge_deg: read_f32(&mapped.map, offset + 8),
                }
            }
        }
    }

    fn lookup(&self, key: u64) -> Result<Range<usize>, crate::Error> {
        let mut left = 0;
        let mut right = self.keys_len();
        while left < right {
            let middle = left + (right - left) / 2;
            match self.key_at(middle).cmp(&key) {
                std::cmp::Ordering::Less => left = middle + 1,
                std::cmp::Ordering::Greater => right = middle,
                std::cmp::Ordering::Equal => {
                    let start = self.start_at(middle) as usize;
                    let end = self.start_at(middle + 1) as usize;
                    if start > end || end > self.candidates_len() {
                        return Err(invalid_mapped_index(
                            "candidate range is out of bounds or reversed",
                        ));
                    }
                    return Ok(start..end);
                }
            }
        }
        Ok(0..0)
    }

    fn checked_candidate_at(&self, index: usize) -> Result<u32, crate::Error> {
        if index >= self.candidates_len() {
            return Err(invalid_mapped_index("candidate offset is out of bounds"));
        }
        let candidate = self.candidate_at(index);
        if candidate as usize >= self.pattern_count() {
            return Err(invalid_mapped_index(
                "candidate refers past the pattern array",
            ));
        }
        Ok(candidate)
    }

    fn checked_pattern_at(&self, index: usize) -> Result<Pattern, crate::Error> {
        if index >= self.pattern_count() {
            return Err(invalid_mapped_index("pattern index is out of bounds"));
        }
        Ok(self.pattern_at(index))
    }
}

impl BlindIndex {
    /// Build the index: for each sky cell in a ladder of cell sizes, all
    /// 4-star combinations of the cell's brightest stars. Any field of
    /// view at least twice a tier's cell size in both axes fully contains
    /// some cell of that tier, and therefore all of that cell's quads —
    /// which are quads of *locally brightest* stars, exactly what the
    /// image side enumerates from its brightest detections.
    pub fn build(catalog: &dyn StarCatalog, params: &BlindParams) -> Self {
        let mut stars = catalog.all_brighter_than(params.index_mag_limit);
        stars.sort_unstable_by(|a, b| a.mag.total_cmp(&b.mag));
        // Unit vectors once per star: every radius test below becomes a
        // dot-product compare, with no per-pair trigonometry
        let units: Vec<[f64; 3]> = stars.iter().map(|s| unit_vector(s.ra, s.dec)).collect();

        let mut patterns = Vec::new();
        let mut entries: Vec<(u64, u32)> = Vec::new();
        let mut seen: FxHashSet<[u32; 4]> = FxHashSet::default();

        for &(radius, mag_cap) in TIERS {
            let tier_pattern_start = patterns.len();
            let n_tier = stars.partition_point(|s| s.mag <= mag_cap);
            let tier = &stars[..n_tier];
            let tier_units = &units[..n_tier];
            let cos_radius = radius.to_radians().cos();
            let mut grid: FxHashMap<(i32, i32), Vec<u32>> = FxHashMap::default();
            for (i, s) in tier.iter().enumerate() {
                grid.entry(cell_key(s.ra, s.dec, radius))
                    .or_default()
                    .push(i as u32);
            }

            // Anchors are independent: generate bounded batches in parallel,
            // then merge sequentially (dedup + bucket insert). Batching keeps
            // deep Gaia tiers from retaining one temporary Vec per catalog
            // star for the duration of the whole tier.
            for anchor_start in (0..n_tier).step_by(INDEX_ANCHOR_BATCH) {
                let anchor_end = (anchor_start + INDEX_ANCHOR_BATCH).min(n_tier);
                let anchor_quads: Vec<Vec<([u32; 4], Pattern)>> = (anchor_start..anchor_end)
                    .into_par_iter()
                    .map(|i| {
                        let star = &tier[i];
                        let unit = tier_units[i];
                        let mut members: Vec<u32> = Vec::new();
                        let (cx, cy) = cell_key(star.ra, star.dec, radius);
                        for dx in -1..=1 {
                            for dy in -1..=1 {
                                let Some(cell) = grid.get(&(cx + dx, cy + dy)) else {
                                    continue;
                                };
                                for &j in cell {
                                    if j as usize == i {
                                        continue;
                                    }
                                    let other = tier_units[j as usize];
                                    let dot = unit[0] * other[0]
                                        + unit[1] * other[1]
                                        + unit[2] * other[2];
                                    if dot >= cos_radius {
                                        if (j as usize) < i {
                                            // A brighter star owns this disc
                                            return Vec::new();
                                        }
                                        members.push(j);
                                    }
                                }
                            }
                        }
                        if members.len() < 3 {
                            return Vec::new();
                        }
                        members.sort_unstable();
                        // The deep tiers dominate index size. Five total
                        // members still provide five alternative quads while
                        // avoiding the 15 combinations produced by six.
                        members.truncate(if mag_cap > 12.7 { 4 } else { 5 });
                        members.push(i as u32);
                        members.sort_unstable();

                        let mut quads = Vec::new();
                        let m = members.len();
                        for a in 0..m {
                            for b in a + 1..m {
                                for c in b + 1..m {
                                    for d in c + 1..m {
                                        let ids = [members[a], members[b], members[c], members[d]];
                                        let quad = [
                                            (tier_units[ids[0] as usize], &tier[ids[0] as usize]),
                                            (tier_units[ids[1] as usize], &tier[ids[1] as usize]),
                                            (tier_units[ids[2] as usize], &tier[ids[2] as usize]),
                                            (tier_units[ids[3] as usize], &tier[ids[3] as usize]),
                                        ];
                                        let Some(pattern) = catalog_pattern(&quad) else {
                                            continue;
                                        };
                                        if pattern.max_edge_deg as f64 > params.max_pattern_deg {
                                            continue;
                                        }
                                        quads.push((ids, pattern));
                                    }
                                }
                            }
                        }
                        quads
                    })
                    .collect();

                for quads in anchor_quads {
                    for (ids, pattern) in quads {
                        if !seen.insert(ids) {
                            continue;
                        }
                        entries.push((
                            descriptor_key(&descriptor(&pattern.points_f64())),
                            patterns.len() as u32,
                        ));
                        patterns.push(pattern);
                    }
                }
            }
            if std::env::var("SEIZA_DEBUG").is_ok() {
                eprintln!(
                    "blind-index-tier: radius={radius:.2} mag<={mag_cap:.1} patterns={}",
                    patterns.len() - tier_pattern_start
                );
            }
        }

        // Each key's patterns together, in key order, and within a key in
        // the order they were built: a lookup reads one contiguous run.
        entries.par_sort_unstable();
        let mut keys = Vec::new();
        let mut starts = vec![0u32];
        let mut ordered = Vec::with_capacity(entries.len());
        for (key, index) in entries {
            if keys.last() != Some(&key) {
                keys.push(key);
                starts.push(ordered.len() as u32);
            }
            ordered.push(patterns[index as usize]);
            *starts.last_mut().unwrap() = ordered.len() as u32;
        }
        let candidates = (0..ordered.len() as u32).collect();
        let patterns = ordered;

        Self {
            index_mag_limit: params.index_mag_limit,
            max_pattern_deg: params.max_pattern_deg as f32,
            source_star_count: catalog.star_count(),
            storage: BlindIndexStorage::Built {
                keys,
                starts,
                candidates,
                patterns,
            },
        }
    }

    /// Open a versioned blind-pattern index without copying or exhaustively
    /// validating its arrays. The file remains memory-mapped for the lifetime
    /// of the index; call [`Self::validate`] for a deliberate full scan.
    pub fn open(path: &Path) -> Result<Self, crate::Error> {
        let file = File::open(path).map_err(|error| invalid_index(path, error))?;
        // SAFETY: the map is read-only and owned by the returned index. A
        // caller replacing the file while it is mapped has the same platform
        // constraints as the existing memory-mapped star catalog.
        let map =
            unsafe { MmapOptions::new().map(&file) }.map_err(|error| invalid_index(path, error))?;
        let compact = map.get(..8) == Some(COMPACT_INDEX_MAGIC);
        if map.len() < INDEX_HEADER_SIZE || (!compact && &map[..8] != INDEX_MAGIC) {
            return Err(invalid_index(path, "not a SEIZABI1 blind index"));
        }

        let keys_len = usize::try_from(read_u64(&map, 8))
            .map_err(|_| invalid_index(path, "key count does not fit this platform"))?;
        let candidates_len = usize::try_from(read_u64(&map, 16))
            .map_err(|_| invalid_index(path, "candidate count does not fit this platform"))?;
        let patterns_len = usize::try_from(read_u64(&map, 24))
            .map_err(|_| invalid_index(path, "pattern count does not fit this platform"))?;
        let index_mag_limit = read_f32(&map, 32);
        let max_pattern_deg = read_f32(&map, 36);
        // Zero in indexes written before provenance was recorded
        let source_star_count = read_u64(&map, 48);
        if !index_mag_limit.is_finite() || !max_pattern_deg.is_finite() || max_pattern_deg <= 0.0 {
            return Err(invalid_index(path, "invalid build parameters"));
        }
        if read_u32(&map, 40) != BINS as u32 || read_u32(&map, 44) != INDEX_TIER_SCHEMA {
            return Err(invalid_index(path, "unsupported descriptor or tier schema"));
        }
        if candidates_len > u32::MAX as usize || patterns_len > u32::MAX as usize {
            return Err(invalid_index(path, "index arrays exceed the format limits"));
        }
        let key_order = read_u32(&map, INDEX_FLAGS_OFFSET) & INDEX_FLAG_KEY_ORDER != 0;
        if compact && !key_order {
            return Err(invalid_index(path, "compact index must be in key order"));
        }
        if key_order && candidates_len != patterns_len {
            return Err(invalid_index(
                path,
                "a key-ordered index needs one candidate per pattern",
            ));
        }

        let Some((keys_offset, starts_offset, candidates_offset, patterns_offset, end)) =
            index_layout(keys_len, candidates_len, patterns_len, compact)
        else {
            return Err(invalid_index(path, "index size overflows this platform"));
        };
        if end != map.len() {
            return Err(invalid_index(
                path,
                format!("file length is {}, expected {end}", map.len()),
            ));
        }

        Ok(Self {
            index_mag_limit,
            max_pattern_deg,
            source_star_count,
            storage: BlindIndexStorage::Mapped(MappedIndex {
                map,
                key_bytes: if compact { 5 } else { 8 },
                keys_offset,
                starts_offset,
                candidates_offset,
                patterns_offset,
                keys_len,
                candidates_len,
                patterns_len,
                key_order,
            }),
        })
    }

    /// Exhaustively validate index ordering, candidate ranges, and pattern
    /// values. This intentionally touches every mapped array.
    pub fn validate(&self) -> Result<(), crate::Error> {
        let invalid = |message| crate::Error::Catalog(format!("invalid blind index: {message}"));
        if !self.index_mag_limit.is_finite()
            || !self.max_pattern_deg.is_finite()
            || self.max_pattern_deg <= 0.0
        {
            return Err(invalid("invalid build parameters"));
        }

        let mut previous = 0;
        for index in 0..=self.keys_len() {
            let current = self.start_at(index) as usize;
            if current < previous || current > self.candidates_len() {
                return Err(invalid("candidate offsets are not monotonic"));
            }
            previous = current;
        }
        if self.start_at(0) != 0 || self.start_at(self.keys_len()) as usize != self.candidates_len()
        {
            return Err(invalid("candidate offsets do not span the array"));
        }
        for index in 1..self.keys_len() {
            if self.key_at(index - 1) >= self.key_at(index) {
                return Err(invalid("descriptor keys are not strictly sorted"));
            }
        }
        for index in 0..self.candidates_len() {
            if self.candidate_at(index) as usize >= self.pattern_count() {
                return Err(invalid("candidate refers past the pattern array"));
            }
        }
        // Key-ordered files bypass the candidate array on every lookup. Check
        // the geometry in each contiguous run against its actual descriptor.
        if matches!(&self.storage, BlindIndexStorage::Mapped(mapped) if mapped.key_order) {
            for bucket in 0..self.keys_len() {
                let key = self.key_at(bucket);
                for index in self.start_at(bucket)..self.start_at(bucket + 1) {
                    let pattern = self.pattern_at(index as usize);
                    if descriptor_key(&descriptor(&pattern.points_f64())) != key {
                        return Err(invalid("pattern stored outside its descriptor bucket"));
                    }
                }
            }
        }
        for index in 0..self.pattern_count() {
            let pattern = self.pattern_at(index);
            if pattern
                .points
                .iter()
                .flat_map(|point| [point.0, point.1])
                .chain([pattern.center.0, pattern.center.1, pattern.max_edge_deg])
                .any(|value| !value.is_finite())
                || pattern.max_edge_deg <= 0.0
            {
                return Err(invalid("pattern contains invalid geometry"));
            }
        }
        Ok(())
    }

    /// Persist the index in the little-endian `SEIZABI1` format. The
    /// resulting file is suitable for memory-mapped reuse and CDN hosting.
    ///
    /// Patterns are written in key order ([`INDEX_FLAG_KEY_ORDER`]), from an
    /// index in any order: one opened from an older file is rewritten with
    /// the same lookups, each now reading one contiguous run of patterns.
    pub fn write_to(&self, path: &Path) -> io::Result<()> {
        self.write_index(path, false)
    }

    /// Write fixed five-byte descriptor keys and implicit candidate ordinals (SEIZABI2).
    pub fn write_compact(&self, path: &Path) -> io::Result<()> {
        self.write_index(path, true)
    }

    fn write_index(&self, path: &Path, compact: bool) -> io::Result<()> {
        let mut out = BufWriter::with_capacity(4 * 1024 * 1024, File::create(path)?);
        let mut header = [0u8; INDEX_HEADER_SIZE];
        header[..8].copy_from_slice(if compact {
            COMPACT_INDEX_MAGIC
        } else {
            INDEX_MAGIC
        });
        header[8..16].copy_from_slice(&(self.keys_len() as u64).to_le_bytes());
        header[16..24].copy_from_slice(&(self.candidates_len() as u64).to_le_bytes());
        // One pattern per candidate, in candidate order.
        header[24..32].copy_from_slice(&(self.candidates_len() as u64).to_le_bytes());
        header[32..36].copy_from_slice(&self.index_mag_limit.to_le_bytes());
        header[36..40].copy_from_slice(&self.max_pattern_deg.to_le_bytes());
        header[40..44].copy_from_slice(&(BINS as u32).to_le_bytes());
        header[44..48].copy_from_slice(&INDEX_TIER_SCHEMA.to_le_bytes());
        header[48..56].copy_from_slice(&self.source_star_count.to_le_bytes());
        header[INDEX_FLAGS_OFFSET..INDEX_FLAGS_OFFSET + 4]
            .copy_from_slice(&INDEX_FLAG_KEY_ORDER.to_le_bytes());
        out.write_all(&header)?;

        let mut buffer = Vec::with_capacity(SERIALIZE_BATCH * PATTERN_RECORD_SIZE);
        for start in (0..self.keys_len()).step_by(SERIALIZE_BATCH) {
            buffer.clear();
            for index in start..(start + SERIALIZE_BATCH).min(self.keys_len()) {
                let key = self.key_at(index);
                if compact && key >> 40 != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "descriptor exceeds 40 bits",
                    ));
                }
                buffer.extend_from_slice(&key.to_le_bytes()[..if compact { 5 } else { 8 }]);
            }
            out.write_all(&buffer)?;
        }
        for start in (0..=self.keys_len()).step_by(SERIALIZE_BATCH) {
            buffer.clear();
            for index in start..(start + SERIALIZE_BATCH).min(self.keys_len() + 1) {
                buffer.extend_from_slice(&self.start_at(index).to_le_bytes());
            }
            out.write_all(&buffer)?;
        }
        if !compact {
            for start in (0..self.candidates_len()).step_by(SERIALIZE_BATCH) {
                buffer.clear();
                for index in start..(start + SERIALIZE_BATCH).min(self.candidates_len()) {
                    buffer.extend_from_slice(&(index as u32).to_le_bytes());
                }
                out.write_all(&buffer)?;
            }
        }
        for start in (0..self.candidates_len()).step_by(SERIALIZE_BATCH) {
            buffer.clear();
            for index in start..(start + SERIALIZE_BATCH).min(self.candidates_len()) {
                let candidate = self.candidate_at(index) as usize;
                if candidate >= self.pattern_count() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "candidate refers past the pattern array",
                    ));
                }
                let pattern = self.pattern_at(candidate);
                for (x, y) in pattern.points {
                    buffer.extend_from_slice(&x.to_le_bytes());
                    buffer.extend_from_slice(&y.to_le_bytes());
                }
                buffer.extend_from_slice(&pattern.center.0.to_le_bytes());
                buffer.extend_from_slice(&pattern.center.1.to_le_bytes());
                buffer.extend_from_slice(&pattern.max_edge_deg.to_le_bytes());
            }
            out.write_all(&buffer)?;
        }
        out.flush()
    }

    pub fn pattern_count(&self) -> usize {
        match &self.storage {
            BlindIndexStorage::Built { patterns, .. } => patterns.len(),
            BlindIndexStorage::Mapped(index) => index.patterns_len,
        }
    }

    pub fn index_mag_limit(&self) -> f32 {
        self.index_mag_limit
    }

    pub fn max_pattern_deg(&self) -> f64 {
        self.max_pattern_deg as f64
    }

    /// Star count of the catalog this index was built from, 0 if unknown.
    /// Callers can compare against the runtime catalog to flag a likely
    /// index/catalog mismatch before paying for a doomed solve.
    pub fn source_star_count(&self) -> u64 {
        self.source_star_count
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn index_layout(
    keys_len: usize,
    candidates_len: usize,
    patterns_len: usize,
    compact: bool,
) -> Option<(usize, usize, usize, usize, usize)> {
    let keys_offset = INDEX_HEADER_SIZE;
    let starts_offset =
        keys_offset.checked_add(keys_len.checked_mul(if compact { 5 } else { 8 })?)?;
    let candidates_offset =
        starts_offset.checked_add(keys_len.checked_add(1)?.checked_mul(size_of::<u32>())?)?;
    let patterns_offset = candidates_offset
        .checked_add(candidates_len.checked_mul(if compact { 0 } else { 4 })?)?;
    let end = patterns_offset.checked_add(patterns_len.checked_mul(PATTERN_RECORD_SIZE)?)?;
    Some((
        keys_offset,
        starts_offset,
        candidates_offset,
        patterns_offset,
        end,
    ))
}

fn invalid_index(path: &Path, message: impl std::fmt::Display) -> crate::Error {
    crate::Error::Catalog(format!("invalid blind index {}: {message}", path.display()))
}

fn invalid_mapped_index(message: impl std::fmt::Display) -> crate::Error {
    crate::Error::Catalog(format!("invalid blind index: {message}"))
}

/// Solve with no position hint. `stars` must be sorted brightest-first
/// (as produced by [`crate::detect::detect_stars`]). Hypotheses are
/// verified in parallel across CPU cores.
pub fn solve_blind(
    stars: &[DetectedStar],
    catalog: &(dyn StarCatalog + Sync),
    index: &BlindIndex,
    params: &BlindParams,
    dimensions: (u32, u32),
) -> Result<Solution, crate::Error> {
    solve_blind_with_limits(
        stars,
        catalog,
        index,
        params,
        dimensions,
        &SolveLimits::default(),
    )
}

/// [`solve_blind`], giving up when `limits` say so. If the limits stop the
/// optional SIP refinement after a field is found, the linear solution is
/// returned.
pub fn solve_blind_with_limits(
    stars: &[DetectedStar],
    catalog: &(dyn StarCatalog + Sync),
    index: &BlindIndex,
    params: &BlindParams,
    dimensions: (u32, u32),
    limits: &SolveLimits,
) -> Result<Solution, crate::Error> {
    limits.check()?;
    if stars.len() < 6 {
        return Err(crate::Error::Solve(format!(
            "only {} stars detected; need at least 6",
            stars.len()
        )));
    }

    // Shared by every hypothesis verification: the rank-robust fallback's
    // star-list tables depend only on the image, not the hypothesis. They
    // are built the first time a hypothesis needs them, which a field that
    // verifies from its quad never does.
    let rr_tables = std::sync::OnceLock::new();
    let (solution, fields) = match solve_blind_with_global_ladder(
        stars,
        catalog,
        index,
        params,
        dimensions,
        &[8],
        &rr_tables,
        limits,
    ) {
        Ok(solution) => solution,
        Err(crate::Error::Solve(_)) => solve_blind_with_global_ladder(
            stars,
            catalog,
            index,
            params,
            dimensions,
            &[8, 10, 12, 16, 20, 26, 32],
            &rr_tables,
            limits,
        )?,
        Err(error) => return Err(error),
    };
    // Every field scored was a chance to be fooled, beyond the candidates
    // the verifying solve itself scored.
    let across_fields = |mut solution: Solution| {
        solution.false_match_probability =
            (solution.false_match_probability * fields.max(1) as f64).min(1.0);
        solution
    };
    let solution = across_fields(solution);
    if params.sip_order < 2 {
        return Ok(crate::solve::deepen(
            solution,
            stars,
            catalog,
            params.sip_order,
            dimensions,
        ));
    }
    // Hypothesis verification deliberately stays linear so acceptance
    // thresholds keep their meaning across the whole-sky search. The one
    // accepted solution is refitted at the requested SIP order against the
    // deep catalog, as a hinted solve's own result is. When that finds no
    // more stars to fit a polynomial to, which a wide field whose corners
    // the linear fit misses can do, it is re-solved at that order instead;
    // a field the linear fit already matches to within half a pixel has no
    // distortion for a polynomial to take up, and is left linear.
    let deepened = crate::solve::deepen(
        solution.clone(),
        stars,
        catalog,
        params.sip_order,
        dimensions,
    );
    if deepened.wcs.sip.is_some()
        || deepened.rms_arcsec <= LINEAR_ENOUGH_PX * deepened.wcs.scale_arcsec_per_px()
    {
        return Ok(deepened);
    }
    let center_px = crate::wcs::image_center(dimensions.0, dimensions.1);
    let center = solution.wcs.pixel_to_world(center_px.0, center_px.1);
    let hint = SolveHint {
        center,
        radius_deg: 0.0,
        scale_arcsec_px: solution.wcs.scale_arcsec_per_px(),
        scale_tolerance: 0.05,
        sip_order: params.sip_order,
    };
    // What was accepted stands when the re-solve does no better, and says
    // why it is linear.
    let reason = match crate::solve::solve_with_limits(stars, catalog, &hint, dimensions, limits) {
        Ok(refined) if refined.matched_stars >= solution.matched_stars => {
            return Ok(across_fields(refined));
        }
        Ok(refined) => refined.sip_rejected.or(deepened.sip_rejected),
        Err(_) => deepened.sip_rejected,
    };
    Ok(Solution {
        sip_rejected: reason,
        ..solution
    })
}

/// Run the blind funnel with a selected ladder of globally bright image-star
/// subsets. The public entry point first tries the compact rung, then retains
/// this function's complete ladder as a fallback for difficult fields.
#[allow(clippy::too_many_arguments)]
fn solve_blind_with_global_ladder(
    stars: &[DetectedStar],
    catalog: &(dyn StarCatalog + Sync),
    index: &BlindIndex,
    params: &BlindParams,
    dimensions: (u32, u32),
    global_ladder: &[usize],
    rr_tables: &std::sync::OnceLock<crate::solve::RankRobustTables>,
    limits: &SolveLimits,
) -> Result<(Solution, usize), crate::Error> {
    // Image patterns: each of the brightest stars with 3-subsets of its
    // nearest bright neighbors, mirroring the index construction. The
    // catalog's bright stars are usually the *locally* brightest
    // detections even in processed images where galaxy cores or nebula
    // knots dominate globally — so pick with spatial uniformity (capped
    // per grid cell), exactly as the index density-caps its stars, then
    // try a ladder of subset sizes.
    let (width, height) = (dimensions.0 as f64, dimensions.1 as f64);
    let mut per_cell = FxHashMap::default();
    let all_picked: Vec<(f64, f64)> = stars
        .iter()
        .filter(|s| {
            let cell = (
                ((s.x / width * 6.0) as i32).min(5),
                ((s.y / height * 6.0) as i32).min(5),
            );
            let count = per_cell.entry(cell).or_insert(0u32);
            *count += 1;
            *count <= 2
        })
        .take(N_IMAGE_STARS)
        .map(|s| (s.x, s.y))
        .collect();
    // The quads, in the order the search visits them. Building and
    // deduplicating them is cheap; looking each up in the index and working
    // out the field it implies is not, so that runs in parallel below.
    let mut quads: Vec<[(f64, f64); 4]> = Vec::new();
    let mut seen_quads = FxHashSet::default();

    // All 4-combinations of the brightest picks, in a ladder of subset
    // sizes. Index patterns are built from a SPARSE bright tier (5-nearest
    // among mag <= index_mag_limit spans degrees), so matching image quads
    // are wide — combinations of the brightest detections, not
    // nearest-neighbor cliques among a dense detection list.
    for &k in global_ladder {
        let picked = &all_picked[..k.min(all_picked.len())];
        let n = picked.len();
        for i in 0..n {
            limits.check()?;
            for a in i + 1..n {
                for b in a + 1..n {
                    for c in b + 1..n {
                        if seen_quads.insert([i, a, b, c]) {
                            quads.push([picked[i], picked[a], picked[b], picked[c]]);
                        }
                    }
                }
            }
        }
    }

    // Locally-windowed quads: dense fields bury a sky cell's brightest
    // stars far below the global brightest, so anchor a window at each
    // picked star across a ladder of radii and enumerate quads of the
    // window's brightest members. Windows whose anchor is not their own
    // brightest member are skipped (that region is covered by the window
    // anchored at the brighter star).
    let min_dim = width.min(height);
    let all_stars: Vec<(f64, f64)> = stars.iter().map(|s| (s.x, s.y)).collect();
    let mut seen_windows = FxHashSet::default();
    for anchor in 0..all_stars.len() {
        if anchor % ANCHORS_PER_CHECK == 0 {
            limits.check()?;
        }
        let (ax, ay) = all_stars[anchor];
        for divisor in [16.0, 11.0, 8.0, 5.6, 4.0, 2.8, 2.0] {
            let radius = min_dim / divisor;
            // The brightest five detections around this one — the anchor
            // itself need not make the cut: if a catalog anchor star went
            // undetected (star-shrink processing, saturation), windows
            // around its surviving neighbors still reproduce the rest of
            // its set, which the 6-member index patterns cover
            let mut window: Vec<usize> = Vec::new();
            for (j, &(x, y)) in all_stars.iter().enumerate() {
                if (x - ax).hypot(y - ay) <= radius {
                    window.push(j);
                    if window.len() == 5 {
                        break;
                    }
                }
            }
            if window.len() < 4 {
                continue;
            }
            let n = window.len();
            for a in 0..n {
                for b in a + 1..n {
                    for c in b + 1..n {
                        for d in c + 1..n {
                            let ids = [window[a], window[b], window[c], window[d]];
                            if seen_windows.insert(ids) {
                                quads.push(ids.map(|id| all_stars[id]));
                            }
                        }
                    }
                }
            }
        }
    }

    let image_center = crate::wcs::image_center(dimensions.0, dimensions.1);
    let detection_grid = DetectionGrid::new(
        stars.iter().take(200),
        (width.min(height) / 250.0).clamp(8.0, 32.0),
    );
    let score = |(votes, center, scale, coarse_wcs): (u32, (f64, f64), f64, Wcs)| {
        // A stopped solve scores nothing more; the check after the map
        // returns the reason.
        if limits.stopped() {
            return (0, votes, center, scale, coarse_wcs);
        }
        let matches = coarse_match_count(
            &coarse_wcs,
            center,
            scale,
            dimensions,
            catalog,
            &detection_grid,
        );
        (matches, votes, center, scale, coarse_wcs)
    };

    let hint_for = |center: (f64, f64), scale: f64| {
        // The implied center is precise and its error scales with the
        // field, so the search radius does too: a fixed radius makes
        // fine-scale verification cover dozens of FOV-sized triangle
        // windows, and a whole-sky search verifies hundreds of fine-scale
        // junk hypotheses per image
        let fov_radius_deg = (width.hypot(height) / 2.0) * scale / 3600.0;
        SolveHint {
            center,
            radius_deg: (fov_radius_deg * 0.25).clamp(0.02, 0.4),
            scale_arcsec_px: scale,
            scale_tolerance: 0.15,
            sip_order: 0,
        }
    };
    // Blind acceptance is stricter than the hinted floor: across a
    // whole-sky search, chance alignments of a few stars are routine.
    let accepted = |solution: Solution, scale: f64, fields: usize| {
        (solution.matched_stars >= params.min_matches
            && solution.rms_arcsec < params.max_rms_px * scale
            && solution.false_match_probability * fields.max(1) as f64
                <= params.max_false_match_probability)
            .then_some(solution)
    };
    let verify = |batch: &[RankedHypothesis], fields: usize| {
        first_verified(batch, limits, |hypothesis, limits| {
            let (coarse_matches, _, center, scale, ref coarse_wcs) = *hypothesis;
            let hint = hint_for(center, scale);
            // The quad's own solution first: one cone search and a refit,
            // where the triangle search below costs a fraction of a second.
            if let Some(solution) = crate::solve::solve_from_coarse_wcs(
                stars, catalog, coarse_wcs, &hint, dimensions, limits,
            )
            .ok()
            .and_then(|solution| accepted(solution, scale, fields))
            {
                return Some(solution);
            }
            // The rank-robust fallback is reserved for hypotheses whose
            // position-only coarse score shows real catalog agreement
            // (random collisions project zero or one): a correct field
            // defeated by untrustworthy flux ordering is rescued, while the
            // hundreds of junk hypotheses fail at plain triangle cost.
            let rank_robust = (coarse_matches >= RR_VERIFY_COARSE_FLOOR).then(|| {
                rr_tables.get_or_init(|| crate::solve::RankRobustTables::build(stars, dimensions))
            });
            crate::solve::solve_for_blind_hypothesis(
                stars,
                catalog,
                &hint_for(center, scale),
                dimensions,
                rank_robust,
                limits,
            )
            .ok()
            .and_then(|solution| accepted(solution, scale, fields))
        })
    };

    // Each quad's votes: the index patterns of its shape, at a plausible
    // scale, and the field each implies. A vote is strict when the
    // pattern's own descriptor agrees with the quad's to within the probe
    // width, not only by its bucket.
    type Vote = (HypothesisKey, (f64, f64), f64, Wcs, bool);
    let look_up = |quad: &[(f64, f64); 4]| -> Result<(Vec<Vote>, u64, u64, u64), crate::Error> {
        if limits.stopped() {
            return Ok((Vec::new(), 0, 0, 0));
        }
        let Some((points, max_edge_px)) = canonical_quad(quad) else {
            return Ok((Vec::new(), 0, 0, 0));
        };
        let (mut votes, mut candidates_seen, mut scale_ok) = (Vec::new(), 0u64, 0u64);
        let desc = descriptor(&points);
        for key in descriptor_keys(&desc) {
            let candidates = index.lookup(key)?;
            candidates_seen += candidates.len() as u64;
            for candidate_offset in candidates {
                let candidate = index.checked_candidate_at(candidate_offset)?;
                let pattern = index.checked_pattern_at(candidate as usize)?;
                // Implied pixel scale from the size ratio
                let scale = pattern.max_edge_deg as f64 * 3600.0 / max_edge_px;
                if scale < params.min_scale_arcsec_px || scale > params.max_scale_arcsec_px {
                    continue;
                }
                scale_ok += 1;
                // The canonical vertex order gives a tentative
                // correspondence: fit the affine and read off a precise
                // implied field center
                let Some((implied, coarse_wcs)) =
                    implied_wcs(&points, &pattern, image_center, scale)
                else {
                    continue;
                };
                // Coarse buckets so multiple correct quads merge votes
                // and outrank one-off noise
                let bucket = (
                    (implied.0 * 2.0) as i64,
                    (implied.1 * 2.0) as i64,
                    (scale.ln() * 10.0) as i64,
                );
                let strict = descriptors_agree(&desc, &descriptor(&pattern.points_f64()));
                votes.push((bucket, implied, scale, coarse_wcs, strict));
            }
        }
        Ok((votes, 1, candidates_seen, scale_ok))
    };

    // Quads are looked up in chunks that double in size, keeping their
    // order, so merging below gives every bucket the votes and the
    // representative a single pass would. After each chunk, a region that
    // stands out on strict votes alone is verified, and a field it solves
    // ends the search: a clear field stands out within the first few
    // hundred quads, and needs none of the rest.
    let mut per_quad = Vec::with_capacity(quads.len());
    let mut strict_votes: FxHashMap<HypothesisKey, Hypothesis> = FxHashMap::default();
    let mut tried_early: Option<HypothesisKey> = None;
    let mut chunk_start = 0;
    let mut chunk_len = FIRST_QUAD_CHUNK;
    while chunk_start < quads.len() {
        let chunk_end = (chunk_start + chunk_len).min(quads.len());
        let chunk = quads[chunk_start..chunk_end]
            .par_iter()
            .map(&look_up)
            .collect::<Result<Vec<_>, _>>()?;
        limits.check()?;
        for (votes, ..) in &chunk {
            for (bucket, implied, scale, coarse_wcs, strict) in votes {
                if *strict {
                    strict_votes
                        .entry(*bucket)
                        .or_insert_with(|| (0, *implied, *scale, coarse_wcs.clone()))
                        .0 += 1;
                }
            }
        }
        per_quad.extend(chunk);
        chunk_start = chunk_end;
        chunk_len *= 2;
        if chunk_start == quads.len() {
            // The full count below covers the last chunk.
            break;
        }
        let Some((key, leader)) = standout_region(&strict_votes) else {
            continue;
        };
        if tried_early.is_some_and(|tried| tried == key) {
            continue;
        }
        tried_early = Some(key);
        // Its chance of fooling the search is counted against the most
        // fields the full search could score.
        let fields = params.max_coarse_hypotheses.max(params.max_hypotheses);
        if let Some(solution) = verify(&[score(leader)], fields) {
            if std::env::var("SEIZA_DEBUG").is_ok() {
                eprintln!("blind-funnel: verified early, after {chunk_start} image quads");
            }
            return Ok((solution, fields));
        }
    }
    let mut hypotheses: FxHashMap<HypothesisKey, Hypothesis> = FxHashMap::default();
    let (mut stat_quads, mut stat_candidates, mut stat_scale_ok) = (0u64, 0u64, 0u64);
    for (votes, quads, candidates, scale_ok) in per_quad {
        stat_quads += quads;
        stat_candidates += candidates;
        stat_scale_ok += scale_ok;
        for (bucket, implied, scale, coarse_wcs, _) in votes {
            let entry = hypotheses
                .entry(bucket)
                .or_insert((0, implied, scale, coarse_wcs));
            entry.0 += 1;
        }
    }

    if std::env::var("SEIZA_DEBUG").is_ok() {
        eprintln!(
            "blind-funnel: {stat_quads} image quads, {stat_candidates} candidates, \
             {stat_scale_ok} scale-ok"
        );
    }
    // Correct quads vote for the same field but their implied centers
    // straddle bucket boundaries; sum each bucket with its neighbors so
    // split votes recombine while uniform junk stays flat
    let mut smoothed = smooth_hypotheses(&hypotheses);
    smoothed.sort_by_key(|entry| std::cmp::Reverse(entry.1));
    // Non-max suppression: a strong region floods all its neighbor
    // buckets with the same summed vote; verify each region once
    let mut kept = SuppressionGrid::default();
    let mut ranked: Vec<(u32, (f64, f64), f64, Wcs)> = Vec::new();
    for (key, votes, implied, scale, coarse_wcs) in smoothed {
        if kept.suppresses(key) {
            continue;
        }
        kept.keep(key);
        ranked.push((votes, implied, scale, coarse_wcs));
    }

    let score_count = ranked
        .partition_point(|hypothesis| hypothesis.0 >= 2)
        .max(params.max_hypotheses)
        .min(params.max_coarse_hypotheses.max(params.max_hypotheses))
        .min(ranked.len());
    // Verify a region that stands out by votes before scoring anything
    // else: scoring every multi-vote region costs a catalog cone search
    // each, far more than verifying one.
    let standout = stands_out(ranked.first().map(|r| r.0), ranked.get(1).map(|r| r.0));
    let leaders: Vec<RankedHypothesis> = ranked
        .iter()
        .take(usize::from(standout))
        .cloned()
        .map(score)
        .collect();
    limits.check()?;
    if let Some(solution) = verify(&leaders, score_count) {
        return Ok((solution, score_count));
    }

    // Deep, small-field tiers often yield only one or two matching quads;
    // vote-only ordering buries those among whole-sky descriptor collisions.
    // Re-rank every other multi-vote region (and at least the verification
    // budget) by cheaply projecting catalog stars through the quad's coarse
    // WCS.
    let mut ranked: Vec<RankedHypothesis> = ranked
        .into_par_iter()
        .take(score_count)
        .skip(leaders.len())
        .map(score)
        .collect();
    limits.check()?;
    ranked.par_sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

    if let Ok(truth) = std::env::var("SEIZA_DEBUG_TRUTH") {
        let parts: Vec<f64> = truth.split(',').filter_map(|v| v.parse().ok()).collect();
        if parts.len() == 2 {
            let near = ranked.iter().enumerate().min_by(|(_, a), (_, b)| {
                let a_sep =
                    crate::catalog::angular_separation_deg(a.2.0, a.2.1, parts[0], parts[1]);
                let b_sep =
                    crate::catalog::angular_separation_deg(b.2.0, b.2.1, parts[0], parts[1]);
                a_sep.total_cmp(&b_sep)
            });
            eprintln!(
                "blind-debug: {} hypotheses after {} standout; nearest-to-truth rank {:?}",
                ranked.len(),
                leaders.len(),
                near.map(|(rank, h)| (rank, h.0, h.1, h.2, h.3))
            );
        }
    }

    ranked.truncate(params.max_hypotheses.saturating_sub(leaders.len()));

    // Verify the rest in score order. The true field usually ranks first,
    // so begin with a small batch instead of speculatively launching one
    // full triangle solve per logical CPU. Widen after misses to recover
    // the machine's full throughput on difficult or unsolvable fields.
    let max_batch = rayon::current_num_threads().max(1);
    let mut batch = max_batch.min(4);
    let mut attempted = 0;
    while attempted < ranked.len() {
        limits.check()?;
        let end = (attempted + batch).min(ranked.len());
        if let Some(solution) = verify(&ranked[attempted..end], score_count) {
            return Ok((solution, score_count));
        }
        attempted = end;
        batch = (batch * 2).min(max_batch);
    }
    // A stop during the last batch reads as a miss inside it; report the
    // stop instead.
    limits.check()?;

    Err(crate::Error::Solve(format!(
        "no hypothesis verified (tried {})",
        ranked.len()
    )))
}

/// The first of `items` that `verify` accepts, trying them in parallel.
/// Once one is accepted, the others still running see their limits as
/// stopped, so the batch ends with its first success rather than with its
/// slowest wrong hypothesis. A stop from `limits` reaches every one too.
fn first_verified<T: Sync, S: Send>(
    items: &[T],
    limits: &SolveLimits,
    verify: impl Fn(&T, &SolveLimits) -> Option<S> + Sync,
) -> Option<S> {
    let found = Arc::new(AtomicBool::new(false));
    let caller = limits.cancel.clone();
    let seen = Arc::clone(&found);
    let batch_limits = SolveLimits {
        deadline: limits.deadline,
        cancel: Some(crate::CancelSignal::new(move || {
            seen.load(Ordering::Relaxed)
                || caller
                    .as_ref()
                    .is_some_and(crate::CancelSignal::is_cancelled)
        })),
    };
    items.par_iter().find_map_any(|item| {
        let verified = verify(item, &batch_limits)?;
        found.store(true, Ordering::Relaxed);
        Some(verified)
    })
}

struct DetectionGrid {
    cell_size: f64,
    cells: FxHashMap<(i32, i32), Vec<(f64, f64)>>,
}

impl DetectionGrid {
    fn new<'a>(stars: impl Iterator<Item = &'a DetectedStar>, cell_size: f64) -> Self {
        let mut cells: FxHashMap<(i32, i32), Vec<(f64, f64)>> = FxHashMap::default();
        for star in stars {
            cells
                .entry((
                    (star.x / cell_size).floor() as i32,
                    (star.y / cell_size).floor() as i32,
                ))
                .or_default()
                .push((star.x, star.y));
        }
        Self { cell_size, cells }
    }

    fn contains_near(&self, x: f64, y: f64) -> bool {
        let cell = (
            (x / self.cell_size).floor() as i32,
            (y / self.cell_size).floor() as i32,
        );
        let tolerance_sq = self.cell_size * self.cell_size;
        (-1..=1).any(|dx| {
            (-1..=1).any(|dy| {
                self.cells
                    .get(&(cell.0 + dx, cell.1 + dy))
                    .is_some_and(|points| {
                        points
                            .iter()
                            .any(|&(px, py)| (px - x).powi(2) + (py - y).powi(2) <= tolerance_sq)
                    })
            })
        })
    }
}

/// Cheaply score a quad-derived WCS before invoking the triangle solver.
/// Correct deep-field quads project many bright catalog stars near image
/// detections; random descriptor collisions almost always project zero or one.
fn coarse_match_count(
    wcs: &Wcs,
    center: (f64, f64),
    scale_arcsec_px: f64,
    dimensions: (u32, u32),
    catalog: &(dyn StarCatalog + Sync),
    detections: &DetectionGrid,
) -> usize {
    let radius_deg =
        (dimensions.0 as f64).hypot(dimensions.1 as f64) * 0.5 * scale_arcsec_px / 3600.0 * 1.1;
    catalog
        .cone_search(center.0, center.1, radius_deg, 512)
        .into_iter()
        .filter_map(|star| wcs.world_to_pixel(star.ra, star.dec))
        .filter(|&(x, y)| {
            x >= 0.0
                && y >= 0.0
                && x < dimensions.0 as f64
                && y < dimensions.1 as f64
                && detections.contains_near(x, y)
        })
        .count()
}

/// Fit the quad correspondence and project the image center onto the sky.
/// The canonical vertex order gives the correspondence; wrong matches are
/// rejected by shear and scale disagreement.
fn implied_wcs(
    image_points: &[(f64, f64); 4],
    pattern: &Pattern,
    image_center: (f64, f64),
    scale_arcsec_px: f64,
) -> Option<((f64, f64), Wcs)> {
    let pairs: Vec<((f64, f64), (f64, f64))> = image_points
        .iter()
        .copied()
        .zip(pattern.points_f64())
        .collect();
    let (a, b, c, d, e, f) = crate::solve::fit_affine(&pairs)?;
    let c1 = a.hypot(d);
    let c2 = b.hypot(e);
    if c1 <= 0.0 || c2 <= 0.0 {
        return None;
    }
    let ortho = (a * b + d * e).abs() / (c1 * c2);
    if ortho > 0.08 || (c1 / c2 - 1.0).abs() > 0.08 {
        return None;
    }
    let fitted_scale = (c1 * c2).sqrt() * 3600.0;
    if (fitted_scale / scale_arcsec_px - 1.0).abs() > 0.08 {
        return None;
    }

    let det = a * e - b * d;
    if det.abs() < 1e-18 {
        return None;
    }
    let wcs = Wcs {
        crval: (pattern.center.0 as f64, pattern.center.1 as f64),
        // cd * (pixel - crpix) is the fitted affine tangent plane.
        crpix: ((b * f - e * c) / det, (d * c - a * f) / det),
        cd: [[a, b], [d, e]],
        sip: None,
    };
    Some((wcs.pixel_to_world(image_center.0, image_center.1), wcs))
}

/// Sky cell for a position: declination band index plus an RA bin whose
/// width is scaled by the band's cosine so cells stay roughly square.
fn cell_key(ra: f64, dec: f64, cell_deg: f64) -> (i32, i32) {
    let band = ((dec + 90.0) / cell_deg) as i32;
    let band_mid_dec = (band as f64 + 0.5) * cell_deg - 90.0;
    let ra_width = cell_deg / band_mid_dec.to_radians().cos().max(0.05);
    (band, (ra.rem_euclid(360.0) / ra_width) as i32)
}

/// Unit vector for an ICRS position.
fn unit_vector(ra: f64, dec: f64) -> [f64; 3] {
    let (sin_ra, cos_ra) = ra.to_radians().sin_cos();
    let (sin_dec, cos_dec) = dec.to_radians().sin_cos();
    [cos_dec * cos_ra, cos_dec * sin_ra, sin_dec]
}

/// Project a catalog quad to the tangent plane about its centroid and
/// canonicalize. Works entirely from precomputed unit vectors: the
/// centroid is the normalized vector sum, and the gnomonic projection is
/// a pair of dot products per star.
fn catalog_pattern(quad: &[([f64; 3], &CatalogStar)]) -> Option<Pattern> {
    let mut center = [0.0f64; 3];
    for (u, _) in quad {
        center[0] += u[0];
        center[1] += u[1];
        center[2] += u[2];
    }
    let norm = (center[0] * center[0] + center[1] * center[1] + center[2] * center[2]).sqrt();
    if norm <= 0.0 {
        return None;
    }
    for v in &mut center {
        *v /= norm;
    }
    // Local east/north tangent basis at the centroid
    let horizontal = center[0].hypot(center[1]);
    if horizontal < 1e-12 {
        // Degenerate exactly at a pole; fall back to an arbitrary basis
        return None;
    }
    let east = [-center[1] / horizontal, center[0] / horizontal, 0.0];
    let north = [-center[2] * east[1], center[2] * east[0], horizontal];

    let mut points = [(0.0, 0.0); 4];
    for (i, (u, _)) in quad.iter().enumerate() {
        let depth = u[0] * center[0] + u[1] * center[1] + u[2] * center[2];
        if depth <= 0.0 {
            return None;
        }
        let xi = (u[0] * east[0] + u[1] * east[1] + u[2] * east[2]) / depth;
        let eta = (u[0] * north[0] + u[1] * north[1] + u[2] * north[2]) / depth;
        points[i] = (xi.to_degrees(), eta.to_degrees());
    }
    let (points, max_edge_deg) = canonical_quad(&points)?;
    Some(Pattern {
        points: points.map(|(x, y)| (x as f32, y as f32)),
        center: (
            center[1].atan2(center[0]).to_degrees().rem_euclid(360.0) as f32,
            center[2].asin().to_degrees() as f32,
        ),
        max_edge_deg: max_edge_deg as f32,
    })
}

/// Order quad vertices canonically (by total distance to the other three)
/// and return the longest edge.
fn canonical_quad(quad: &[(f64, f64); 4]) -> Option<([(f64, f64); 4], f64)> {
    let mut totals = [0.0f64; 4];
    let mut max_edge = 0.0f64;
    for i in 0..4 {
        for j in i + 1..4 {
            let d = (quad[i].0 - quad[j].0).hypot(quad[i].1 - quad[j].1);
            totals[i] += d;
            totals[j] += d;
            max_edge = max_edge.max(d);
        }
    }
    if max_edge <= 0.0 {
        return None;
    }
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&a, &b| totals[a].total_cmp(&totals[b]));
    Some((
        [
            quad[order[0]],
            quad[order[1]],
            quad[order[2]],
            quad[order[3]],
        ],
        max_edge,
    ))
}

/// Five sorted edge-length ratios (each in (0, 1]): the pattern descriptor.
fn descriptor(points: &[(f64, f64); 4]) -> [f64; 5] {
    let mut edges = [0.0f64; 6];
    let mut k = 0;
    for i in 0..4 {
        for j in i + 1..4 {
            edges[k] = (points[i].0 - points[j].0).hypot(points[i].1 - points[j].1);
            k += 1;
        }
    }
    edges.sort_by(|a, b| a.total_cmp(b));
    let max = edges[5].max(1e-12);
    [
        edges[0] / max,
        edges[1] / max,
        edges[2] / max,
        edges[3] / max,
        edges[4] / max,
    ]
}

/// Whether two descriptors agree in every dimension to within
/// [`PROBE_EPSILON`], the noise the query probes allow for.
fn descriptors_agree(image: &[f64; 5], pattern: &[f64; 5]) -> bool {
    image
        .iter()
        .zip(pattern)
        .all(|(a, b)| (a - b).abs() <= PROBE_EPSILON)
}

/// The home bucket key for a descriptor: floor-quantized bins packed
/// 8 bits per dimension (insertion side).
fn descriptor_key(desc: &[f64; 5]) -> u64 {
    let mut packed = 0u64;
    for &v in desc {
        packed = packed << 8 | ((v * BINS) as i64).clamp(0, 255) as u64;
    }
    packed
}

/// Query keys for a descriptor: the home bucket, plus the neighbor bin in
/// any dimension whose value lies within [`PROBE_EPSILON`] of a bin edge —
/// measurement noise can only flip a bin near its boundary, so distant
/// dimensions need no probing (typically 1-4 keys instead of 3^5).
fn descriptor_keys(desc: &[f64; 5]) -> Vec<u64> {
    let delta = PROBE_EPSILON * BINS;
    let mut options: [[i64; 2]; 5] = [[0, i64::MIN]; 5];
    let mut bins = [0i64; 5];
    for (dim, &v) in desc.iter().enumerate() {
        let scaled = v * BINS;
        let bin = scaled as i64;
        bins[dim] = bin;
        let frac = scaled - bin as f64;
        options[dim][0] = bin;
        if frac < delta && bin > 0 {
            options[dim][1] = bin - 1;
        } else if frac > 1.0 - delta && bin < 255 {
            options[dim][1] = bin + 1;
        }
    }
    let mut keys = Vec::with_capacity(4);
    let counts = options.map(|o| if o[1] == i64::MIN { 1usize } else { 2 });
    let total: usize = counts.iter().product();
    for combo in 0..total {
        let mut rest = combo;
        let mut packed = 0u64;
        for dim in 0..5 {
            let pick = rest % counts[dim];
            rest /= counts[dim];
            packed = packed << 8 | options[dim][pick].clamp(0, 255) as u64;
        }
        keys.push(packed);
    }
    keys
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::catalog::MemoryCatalog;

    pub(crate) struct Lcg(pub u64);
    impl Lcg {
        pub(crate) fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    pub(crate) fn whole_sky_catalog(rng: &mut Lcg) -> MemoryCatalog {
        // A bright "sky" plus a fainter background
        let mut stars = Vec::new();
        // Approximates the real sky's ~9000 stars brighter than mag 6.5
        for _ in 0..9000 {
            stars.push(CatalogStar {
                ra: rng.next() * 360.0,
                dec: (2.0 * rng.next() - 1.0).asin().to_degrees(),
                mag: 2.0 + rng.next() as f32 * 4.5, // bright: 2.0..6.5
            });
        }
        for _ in 0..40000 {
            stars.push(CatalogStar {
                ra: rng.next() * 360.0,
                dec: (2.0 * rng.next() - 1.0).asin().to_degrees(),
                mag: 6.5 + rng.next() as f32 * 5.5,
            });
        }
        MemoryCatalog::new(stars)
    }

    pub(crate) fn detections_for(
        truth: &Wcs,
        catalog: &MemoryCatalog,
        dims: (u32, u32),
        rng: &mut Lcg,
    ) -> Vec<DetectedStar> {
        let mut detected = Vec::new();
        for s in catalog.all_brighter_than(30.0) {
            if let Some((x, y)) = truth.world_to_pixel(s.ra, s.dec)
                && x > 0.0
                && y > 0.0
                && x < dims.0 as f64
                && y < dims.1 as f64
            {
                if rng.next() < 0.15 {
                    continue;
                }
                detected.push(DetectedStar {
                    x: x + (rng.next() - 0.5) * 0.6,
                    y: y + (rng.next() - 0.5) * 0.6,
                    flux: 10f64.powf(-0.4 * s.mag as f64) * 1e6,
                    peak: 0.5,
                    area: 20,
                });
            }
        }
        detected.sort_by(|a, b| b.flux.total_cmp(&a.flux));
        detected
    }

    #[test]
    fn smoothing_uses_the_strongest_bucket_representative() {
        let crpix = (2000.0, 1500.0);
        let good_center = (150.1, 35.1);
        let bad_center = (150.8, 35.6);
        let good_wcs = Wcs::from_center_scale_rotation(good_center, crpix, 1.0, 20.0, false);
        let bad_wcs = Wcs::from_center_scale_rotation(bad_center, crpix, 1.0, 80.0, false);
        let mut hypotheses = FxHashMap::default();
        hypotheses.insert((300, 70, 0), (12, good_center, 1.0, good_wcs));
        hypotheses.insert((301, 70, 0), (1, bad_center, 1.0, bad_wcs));

        let smoothed = smooth_hypotheses(&hypotheses);
        let (_, votes, center, _, wcs) = smoothed
            .iter()
            .find(|(key, _, _, _, _)| *key == (301, 70, 0))
            .unwrap();
        assert_eq!(*votes, 13);
        assert_eq!(*center, good_center);
        assert_eq!(wcs.crval, good_center);
    }

    #[test]
    fn smoothing_breaks_equal_vote_ties_by_bucket_key() {
        let crpix = (2000.0, 1500.0);
        let lower_center = (150.1, 35.1);
        let upper_center = (150.8, 35.6);
        let mut hypotheses = FxHashMap::default();
        hypotheses.insert(
            (300, 70, 0),
            (
                4,
                lower_center,
                1.0,
                Wcs::from_center_scale_rotation(lower_center, crpix, 1.0, 20.0, false),
            ),
        );
        hypotheses.insert(
            (301, 70, 0),
            (
                4,
                upper_center,
                1.0,
                Wcs::from_center_scale_rotation(upper_center, crpix, 1.0, 80.0, false),
            ),
        );

        let smoothed = smooth_hypotheses(&hypotheses);
        assert!(
            smoothed
                .iter()
                .all(|(_, _, center, _, _)| *center == lower_center)
        );
    }

    #[test]
    fn blind_solves_an_unknown_field() {
        let mut rng = Lcg(99);
        let catalog = whole_sky_catalog(&mut rng);
        let dims = (4000u32, 3000u32);
        // A wide field somewhere on the sky, never disclosed to the solver
        let truth =
            Wcs::from_center_scale_rotation((212.4, -35.7), (2000.0, 1500.0), 6.0, 74.0, false);
        let detected = detections_for(&truth, &catalog, dims, &mut rng);
        assert!(
            detected.len() > 25,
            "test scene too sparse: {}",
            detected.len()
        );

        let params = BlindParams {
            min_scale_arcsec_px: 1.0,
            max_scale_arcsec_px: 15.0,
            ..Default::default()
        };
        let index = BlindIndex::build(&catalog, &params);
        assert!(index.pattern_count() > 1000);

        let solution = solve_blind(&detected, &catalog, &index, &params, dims).unwrap();
        let (ra, dec) = solution.wcs.pixel_to_world(2000.0, 1500.0);
        let sep = crate::catalog::angular_separation_deg(ra, dec, 212.4, -35.7);
        assert!(sep < 0.01, "center off by {sep}°");
        assert!((solution.wcs.scale_arcsec_per_px() - 6.0).abs() < 0.05);
        // Sure, even counting every field the search scored.
        assert!(
            solution.false_match_probability < 1e-10,
            "{}",
            solution.false_match_probability
        );

        // A requested SIP order refines the accepted solution without
        // regressing it. This undistorted scene must not lose matches, and
        // may legitimately keep the linear solution when the polynomial
        // cannot beat it.
        let sip_params = BlindParams {
            sip_order: 3,
            ..params
        };
        let refined = solve_blind(&detected, &catalog, &index, &sip_params, dims).unwrap();
        assert!(refined.matched_stars >= solution.matched_stars);
        let (ra, dec) = refined.wcs.pixel_to_world(2000.0, 1500.0);
        let sep = crate::catalog::angular_separation_deg(ra, dec, 212.4, -35.7);
        assert!(sep < 0.01, "refined center off by {sep}°");
    }

    #[test]
    fn a_blind_sip_fit_refines_the_accepted_field_without_solving_it_again() {
        /// Counts cone searches, the cost of each solve over a field.
        use std::sync::atomic::AtomicUsize;
        struct Counting<'a>(&'a MemoryCatalog, AtomicUsize);
        impl StarCatalog for Counting<'_> {
            fn cone_search(
                &self,
                ra: f64,
                dec: f64,
                radius_deg: f64,
                limit: usize,
            ) -> Vec<CatalogStar> {
                self.1.fetch_add(1, Ordering::Relaxed);
                self.0.cone_search(ra, dec, radius_deg, limit)
            }
        }

        // A crowded 2″/px field with barrel distortion, 4.7 px at the
        // corners: verification matches its brightest few hundred stars,
        // and the deep refit has over a thousand more to fit SIP to.
        let mut rng = Lcg(0xACC0_0001);
        let dims = (4000u32, 3000u32);
        let truth =
            Wcs::from_center_scale_rotation((150.0, 33.0), (1999.5, 1499.5), 2.0, 0.0, true);
        let distort = |x: f64, y: f64| {
            let (u, v) = (x - 1999.5, y - 1499.5);
            let factor = 1.0 + 3e-10 * (u * u + v * v);
            (1999.5 + u * factor, 1499.5 + v * factor)
        };
        let mut stars = Vec::new();
        let mut detected = Vec::new();
        for _ in 0..6000 {
            let ra = 150.0 + (rng.next() - 0.5) * 3.6;
            let dec = 33.0 + (rng.next() - 0.5) * 3.0;
            let mag = (6.0 + rng.next() * 10.0) as f32;
            stars.push(CatalogStar { ra, dec, mag });
            let Some((x, y)) = truth.world_to_pixel(ra, dec) else {
                continue;
            };
            let (x, y) = distort(x, y);
            if x < 0.0 || y < 0.0 || x >= 4000.0 || y >= 3000.0 || rng.next() < 0.2 {
                continue;
            }
            detected.push(DetectedStar {
                x: x + (rng.next() - 0.5) * 0.2,
                y: y + (rng.next() - 0.5) * 0.2,
                flux: 10f64.powf(-0.4 * mag as f64) * 1e6,
                peak: 0.5,
                area: 20,
            });
        }
        detected.sort_by(|a, b| b.flux.total_cmp(&a.flux));
        detected.truncate(1500);
        let catalog = MemoryCatalog::new(stars);
        let params = BlindParams {
            min_scale_arcsec_px: 1.0,
            max_scale_arcsec_px: 4.0,
            max_pattern_deg: 1.5,
            index_mag_limit: 16.0,
            ..Default::default()
        };
        let index = BlindIndex::build(&catalog, &params);
        let searches = |sip_order: u8| {
            let counting = Counting(&catalog, AtomicUsize::new(0));
            let params = BlindParams {
                sip_order,
                ..params.clone()
            };
            let solution = solve_blind(&detected, &counting, &index, &params, dims).unwrap();
            (solution, counting.1.load(Ordering::Relaxed))
        };
        let (linear, linear_searches) = searches(0);
        let (fitted, fitted_searches) = searches(3);
        assert!(linear.wcs.sip.is_none());
        assert!(fitted.wcs.sip.is_some(), "a SIP fit was asked for");
        assert_eq!(fitted_searches, linear_searches, "no second solve");
        assert!(
            fitted.matched_stars > linear.matched_stars,
            "{} against {}",
            fitted.matched_stars,
            linear.matched_stars
        );
        // A corner, where the distortion is largest, lands on its star.
        let (x, y) = distort(3900.0, 2900.0);
        let (ra, dec) = fitted.wcs.pixel_to_world(x, y);
        let (true_ra, true_dec) = truth.pixel_to_world(3900.0, 2900.0);
        let off = crate::catalog::angular_separation_deg(ra, dec, true_ra, true_dec) * 3600.0;
        assert!(off < 0.5, "a corner is {off:.2}″ off");
    }

    /// When neither the deeper fit nor the re-solve can add SIP, the accepted
    /// linear solution says so.
    #[test]
    fn a_blind_solution_left_linear_says_why() {
        use std::sync::atomic::AtomicUsize;
        /// A catalog that runs dry after so many searches.
        struct Dry<'a> {
            catalog: &'a MemoryCatalog,
            searches: AtomicUsize,
            last: usize,
        }
        impl StarCatalog for Dry<'_> {
            fn cone_search(
                &self,
                ra: f64,
                dec: f64,
                radius_deg: f64,
                limit: usize,
            ) -> Vec<CatalogStar> {
                if self.searches.fetch_add(1, Ordering::Relaxed) >= self.last {
                    return Vec::new();
                }
                self.catalog.cone_search(ra, dec, radius_deg, limit)
            }
        }

        // Centroids off by more than a pixel, so the linear fit is not close
        // enough to leave alone.
        let mut rng = Lcg(0xACC0_0002);
        let dims = (4000u32, 3000u32);
        let truth =
            Wcs::from_center_scale_rotation((150.0, 33.0), (1999.5, 1499.5), 2.0, 0.0, true);
        let mut stars = Vec::new();
        let mut detected = Vec::new();
        for _ in 0..600 {
            let ra = 150.0 + (rng.next() - 0.5) * 3.6;
            let dec = 33.0 + (rng.next() - 0.5) * 3.0;
            let mag = (6.0 + rng.next() * 10.0) as f32;
            stars.push(CatalogStar { ra, dec, mag });
            let Some((x, y)) = truth.world_to_pixel(ra, dec) else {
                continue;
            };
            if x < 0.0 || y < 0.0 || x >= 4000.0 || y >= 3000.0 {
                continue;
            }
            detected.push(DetectedStar {
                x: x + (rng.next() - 0.5) * 3.0,
                y: y + (rng.next() - 0.5) * 3.0,
                flux: 10f64.powf(-0.4 * mag as f64) * 1e6,
                peak: 0.5,
                area: 20,
            });
        }
        detected.sort_by(|a, b| b.flux.total_cmp(&a.flux));
        let catalog = MemoryCatalog::new(stars);
        let params = BlindParams {
            min_scale_arcsec_px: 1.0,
            max_scale_arcsec_px: 4.0,
            max_pattern_deg: 1.5,
            index_mag_limit: 16.0,
            ..Default::default()
        };
        let index = BlindIndex::build(&catalog, &params);
        let solved = |sip_order: u8, last: usize| {
            let dry = Dry {
                catalog: &catalog,
                searches: AtomicUsize::new(0),
                last,
            };
            let params = BlindParams {
                sip_order,
                ..params.clone()
            };
            let solution = solve_blind(&detected, &dry, &index, &params, dims).unwrap();
            (solution, dry.searches.into_inner())
        };
        let (linear, searches) = solved(0, usize::MAX);
        assert_eq!(linear.sip_rejected, None);
        // The last search is the deeper fit's: it and the re-solve get none.
        let (fallback, fallback_searches) = solved(3, searches - 1);
        assert!(fallback_searches > searches, "the field is solved again");
        assert!(fallback.wcs.sip.is_none());
        assert_eq!(
            fallback.sip_rejected,
            Some(crate::SipRejection::NoMoreStars)
        );
    }

    #[test]
    fn blind_fails_cleanly_on_noise() {
        let mut rng = Lcg(7);
        let catalog = whole_sky_catalog(&mut rng);
        let params = BlindParams::default();
        let index = BlindIndex::build(&catalog, &params);

        // Pure noise detections
        let detected: Vec<DetectedStar> = (0..40)
            .map(|_| DetectedStar {
                x: rng.next() * 4000.0,
                y: rng.next() * 3000.0,
                flux: rng.next() * 1000.0,
                peak: 0.5,
                area: 12,
            })
            .collect();
        assert!(solve_blind(&detected, &catalog, &index, &params, (4000, 3000)).is_err());
    }

    #[test]
    fn noise_is_refused_even_under_a_weak_match_count() {
        // Against the real Gaia index, a six-match floor and 3 px let noise
        // solve to some field in every trial tried, at false-match
        // probabilities of 0.2 to 1; the probability limits refuse them.
        let mut rng = Lcg(7);
        let catalog = whole_sky_catalog(&mut rng);
        let detected: Vec<DetectedStar> = (0..40)
            .map(|_| DetectedStar {
                x: rng.next() * 4000.0,
                y: rng.next() * 3000.0,
                flux: rng.next() * 1000.0,
                peak: 0.5,
                area: 12,
            })
            .collect();
        let weak = BlindParams {
            min_matches: 6,
            max_rms_px: 3.0,
            max_hypotheses: 100,
            ..BlindParams::default()
        };
        let index = BlindIndex::build(&catalog, &weak);
        assert!(solve_blind(&detected, &catalog, &index, &weak, (4000, 3000)).is_err());
    }

    #[test]
    fn limits_stop_a_blind_solve() {
        let mut rng = Lcg(7);
        let catalog = whole_sky_catalog(&mut rng);
        let params = BlindParams::default();
        let index = BlindIndex::build(&catalog, &params);
        // Noise, so the search would run through every hypothesis.
        let detected: Vec<DetectedStar> = (0..40)
            .map(|_| DetectedStar {
                x: rng.next() * 4000.0,
                y: rng.next() * 3000.0,
                flux: rng.next() * 1000.0,
                peak: 0.5,
                area: 12,
            })
            .collect();
        let solve = |limits: &SolveLimits| {
            solve_blind_with_limits(&detected, &catalog, &index, &params, (4000, 3000), limits)
        };
        let passed = SolveLimits {
            deadline: Some(std::time::Instant::now()),
            cancel: None,
        };
        assert!(matches!(solve(&passed), Err(crate::Error::TimedOut)));

        // Cancelled partway through the search, it stops there.
        let asked = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = std::sync::Arc::clone(&asked);
        let cancel = crate::CancelSignal::new(move || {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 5
        });
        let result = solve(&SolveLimits::default().with_cancel(cancel));
        assert!(matches!(result, Err(crate::Error::Cancelled)), "{result:?}");
        assert!(asked.load(std::sync::atomic::Ordering::Relaxed) > 5);
    }

    #[test]
    fn a_region_stands_out_only_far_ahead_of_the_next() {
        let wcs = Wcs::from_center_scale_rotation((10.0, 20.0), (99.5, 99.5), 2.0, 0.0, false);
        let vote = |votes: u32| (votes, (10.0, 20.0), 2.0, wcs.clone());
        // A field's votes split over neighbouring buckets, which smoothing
        // sums: 14 + 12 = 26, and suppression keeps it as one region.
        let mut hypotheses: FxHashMap<HypothesisKey, Hypothesis> = FxHashMap::default();
        hypotheses.insert((20, 40, 7), vote(14));
        hypotheses.insert((21, 40, 7), vote(12));
        hypotheses.insert((300, -60, 3), vote(3));
        hypotheses.insert((500, 10, 9), vote(2));
        let (key, (votes, ..)) = standout_region(&hypotheses).expect("26 votes against 3");
        assert!(key == (20, 40, 7) || key == (21, 40, 7));
        assert_eq!(votes, 26);

        // Against a region with more than a quarter of its votes, it doesn't.
        hypotheses.insert((300, -60, 3), vote(7));
        assert!(standout_region(&hypotheses).is_none());
        // Nor with fewer than STANDOUT_VOTES, however far ahead.
        hypotheses.insert((300, -60, 3), vote(1));
        hypotheses.insert((21, 40, 7), vote(5));
        assert!(standout_region(&hypotheses).is_none());
        assert!(standout_region(&FxHashMap::default()).is_none());
    }

    #[test]
    fn the_suppression_grid_keeps_what_marking_every_neighbour_kept() {
        // Keys in a strongest-first order, as smoothing sorts them, over a
        // region that crosses zero, where floor division matters.
        let mut rng = Lcg(91);
        let keys: Vec<HypothesisKey> = (0..4000)
            .map(|_| {
                (
                    (rng.next() * 60.0) as i64 - 30,
                    (rng.next() * 60.0) as i64 - 30,
                    (rng.next() * 12.0) as i64 - 6,
                )
            })
            .collect();
        let mut marked: FxHashSet<HypothesisKey> = FxHashSet::default();
        let mut expected = Vec::new();
        for &key in &keys {
            if marked.contains(&key) {
                continue;
            }
            for dx in -2..=2i64 {
                for dy in -2..=2i64 {
                    for dz in -1..=1i64 {
                        marked.insert((key.0 + dx, key.1 + dy, key.2 + dz));
                    }
                }
            }
            expected.push(key);
        }
        let mut grid = SuppressionGrid::default();
        let mut kept = Vec::new();
        for &key in &keys {
            if !grid.suppresses(key) {
                grid.keep(key);
                kept.push(key);
            }
        }
        assert!(expected.len() > 50, "{}", expected.len());
        assert_eq!(kept, expected);
    }

    #[test]
    fn a_verified_hypothesis_stops_the_rest_of_its_batch() {
        // Item 0 verifies after a moment; the others are wrong fields whose
        // searches would run for a minute unless told to stop.
        let started = std::time::Instant::now();
        let items: Vec<usize> = (0..8).collect();
        let verified = first_verified(&items, &SolveLimits::default(), |&item, limits| {
            if item == 0 {
                std::thread::sleep(std::time::Duration::from_millis(50));
                return Some(item);
            }
            while started.elapsed() < std::time::Duration::from_secs(60) {
                if limits.stopped() {
                    return None;
                }
                std::thread::yield_now();
            }
            None
        });
        assert_eq!(verified, Some(0));
        assert!(started.elapsed() < std::time::Duration::from_secs(30));
    }

    #[test]
    fn a_callers_stop_reaches_every_hypothesis_of_a_batch() {
        let items: Vec<usize> = (0..8).collect();
        let cancel = crate::CancelSignal::new(|| true);
        let verified = first_verified(
            &items,
            &SolveLimits::default().with_cancel(cancel),
            |&item, limits| (!limits.stopped()).then_some(item),
        );
        assert_eq!(verified, None);
        let passed = SolveLimits {
            deadline: Some(std::time::Instant::now()),
            cancel: None,
        };
        let verified = first_verified(&items, &passed, |&item, limits| {
            (!limits.stopped()).then_some(item)
        });
        assert_eq!(verified, None);
    }

    #[test]
    fn blind_solves_a_deep_small_field() {
        let mut rng = Lcg(0x5E1A_D33F);
        let mut stars = whole_sky_catalog(&mut rng).all_brighter_than(30.0);
        let center: (f64, f64) = (202.43, 47.20);
        let cos_dec = center.1.to_radians().cos();

        // A Gaia-like dense patch whose brightest stars are all fainter than
        // the old G<=12.7 cutoff. The 0.33 x 0.28 degree image is also smaller
        // than the old 0.2-degree-radius tier expects.
        for _ in 0..600 {
            stars.push(CatalogStar {
                ra: center.0 + (rng.next() - 0.5) * 0.8 / cos_dec,
                dec: center.1 + (rng.next() - 0.5) * 0.8,
                mag: 12.8 + rng.next() as f32 * 3.2,
            });
        }
        let catalog = MemoryCatalog::new(stars);
        let dims = (1200, 1000);
        let truth = Wcs::from_center_scale_rotation(
            center,
            (dims.0 as f64 / 2.0, dims.1 as f64 / 2.0),
            1.0,
            17.0,
            false,
        );
        let detected = detections_for(&truth, &catalog, dims, &mut rng);
        assert!(
            detected.len() > 40,
            "test scene too sparse: {}",
            detected.len()
        );

        let params = BlindParams {
            min_scale_arcsec_px: 0.5,
            max_scale_arcsec_px: 2.0,
            index_mag_limit: 16.0,
            ..Default::default()
        };
        let built = BlindIndex::build(&catalog, &params);
        let dir = std::env::temp_dir().join(format!(
            "seiza-blind-index-{}-{}",
            std::process::id(),
            rng.0
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("blind-gaia16.idx");
        built.write_to(&path).unwrap();
        let index = BlindIndex::open(&path).unwrap();
        index.validate().unwrap();
        assert_eq!(index.pattern_count(), built.pattern_count());
        let compact_path = dir.join("compact.idx");
        index.write_compact(&compact_path).unwrap();
        let compact = BlindIndex::open(&compact_path).unwrap();
        compact.validate().unwrap();
        assert_eq!(patterns_by_key(&compact), patterns_by_key(&index));
        // Strictly sorted keys alone do not guarantee contiguous pattern runs.
        let mut scrambled = std::fs::read(&compact_path).unwrap();
        let first = scrambled.len() - compact.pattern_count() * PATTERN_RECORD_SIZE;
        let last = scrambled.len() - PATTERN_RECORD_SIZE;
        assert!(compact.keys_len() > 1);
        for byte in 0..PATTERN_RECORD_SIZE {
            scrambled.swap(first + byte, last + byte);
        }
        let scrambled_path = dir.join("scrambled.idx");
        std::fs::write(&scrambled_path, scrambled).unwrap();
        assert!(
            BlindIndex::open(&scrambled_path)
                .unwrap()
                .validate()
                .is_err()
        );
        assert!(compact_path.metadata().unwrap().len() < path.metadata().unwrap().len());
        let restored = dir.join("restored.idx");
        compact.write_to(&restored).unwrap();
        assert_eq!(
            std::fs::read(restored).unwrap(),
            std::fs::read(&path).unwrap()
        );
        assert_eq!(index.index_mag_limit(), 16.0);
        assert_eq!(index.max_pattern_deg(), params.max_pattern_deg);
        assert_eq!(index.source_star_count(), catalog.star_count());
        assert!(index.source_star_count() > 0);
        let solution = solve_blind(&detected, &catalog, &index, &params, dims).unwrap();
        let (ra, dec) = solution
            .wcs
            .pixel_to_world(dims.0 as f64 / 2.0, dims.1 as f64 / 2.0);
        let separation = crate::catalog::angular_separation_deg(ra, dec, center.0, center.1);
        assert!(separation < 0.01, "center off by {separation} degrees");
        assert!((solution.wcs.scale_arcsec_per_px() - 1.0).abs() < 0.05);
        std::fs::remove_dir_all(dir).ok();
    }

    /// Each key's patterns, in lookup order.
    fn patterns_by_key(index: &BlindIndex) -> Vec<(u64, Vec<[f32; 11]>)> {
        (0..index.keys_len())
            .map(|i| {
                let key = index.key_at(i);
                let patterns = index
                    .lookup(key)
                    .unwrap()
                    .map(|c| {
                        let p = index
                            .checked_pattern_at(index.checked_candidate_at(c).unwrap() as usize);
                        let p = p.unwrap();
                        let [a, b, c, d] = p.points;
                        [
                            a.0,
                            a.1,
                            b.0,
                            b.1,
                            c.0,
                            c.1,
                            d.0,
                            d.1,
                            p.center.0,
                            p.center.1,
                            p.max_edge_deg,
                        ]
                    })
                    .collect();
                (key, patterns)
            })
            .collect()
    }

    #[test]
    fn an_index_in_any_order_is_written_in_key_order() {
        let mut rng = Lcg(7);
        let catalog = whole_sky_catalog(&mut rng);
        let built = BlindIndex::build(&catalog, &BlindParams::default());
        assert!(built.pattern_count() > 1000);
        let BlindIndexStorage::Built {
            keys,
            starts,
            candidates,
            patterns,
        } = &built.storage
        else {
            unreachable!("built in memory");
        };
        assert!(candidates.iter().enumerate().all(|(i, &c)| c as usize == i));

        // The same index with its patterns stored back to front, as an
        // older build order would leave them: the same lookups.
        let n = patterns.len() as u32;
        let shuffled = BlindIndex {
            index_mag_limit: built.index_mag_limit,
            max_pattern_deg: built.max_pattern_deg,
            source_star_count: built.source_star_count,
            storage: BlindIndexStorage::Built {
                keys: keys.clone(),
                starts: starts.clone(),
                candidates: candidates.iter().map(|&c| n - 1 - c).collect(),
                patterns: patterns.iter().rev().copied().collect(),
            },
        };
        assert_eq!(patterns_by_key(&shuffled), patterns_by_key(&built));

        let dir = tempfile::tempdir().unwrap();
        let (ordered_path, shuffled_path) = (dir.path().join("a.idx"), dir.path().join("b.idx"));
        built.write_to(&ordered_path).unwrap();
        shuffled.write_to(&shuffled_path).unwrap();
        let bytes = std::fs::read(&ordered_path).unwrap();
        assert!(
            bytes == std::fs::read(&shuffled_path).unwrap(),
            "both write the same file"
        );
        assert_eq!(read_u32(&bytes, INDEX_FLAGS_OFFSET), INDEX_FLAG_KEY_ORDER);

        let opened = BlindIndex::open(&ordered_path).unwrap();
        opened.validate().unwrap();
        assert_eq!(patterns_by_key(&opened), patterns_by_key(&built));
        // An older reader ignores the flag and reads the candidate array,
        // which counts up from zero: the same lookups.
        let mut unflagged = bytes;
        unflagged[INDEX_FLAGS_OFFSET..INDEX_FLAGS_OFFSET + 4].fill(0);
        std::fs::write(&shuffled_path, unflagged).unwrap();
        let old_reader = BlindIndex::open(&shuffled_path).unwrap();
        assert_eq!(patterns_by_key(&old_reader), patterns_by_key(&built));
    }

    #[test]
    fn open_defers_exhaustive_blind_index_validation() {
        let dir = std::env::temp_dir().join(format!(
            "seiza-blind-index-lazy-open-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("blind.idx");
        let built = BlindIndex {
            index_mag_limit: 6.5,
            max_pattern_deg: 10.0,
            source_star_count: 4,
            storage: BlindIndexStorage::Built {
                keys: vec![1],
                starts: vec![0, 1],
                candidates: vec![0],
                patterns: vec![Pattern {
                    points: [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
                    center: (10.0, 20.0),
                    max_edge_deg: 1.0,
                }],
            },
        };
        built.write_to(&path).unwrap();
        // As an index written before patterns were stored in key order,
        // whose readers use the candidate array.
        let clear_flags = |path: &Path| {
            let mut bytes = std::fs::read(path).unwrap();
            bytes[INDEX_FLAGS_OFFSET..INDEX_FLAGS_OFFSET + 4].fill(0);
            std::fs::write(path, bytes).unwrap();
        };
        clear_flags(&path);

        let mut bytes = std::fs::read(&path).unwrap();
        let starts_offset = INDEX_HEADER_SIZE + size_of::<u64>();
        bytes[starts_offset + 4..starts_offset + 8].copy_from_slice(&u32::MAX.to_le_bytes());
        std::fs::write(&path, bytes).unwrap();

        let index = BlindIndex::open(&path).unwrap();
        assert!(index.lookup(1).is_err());
        assert!(index.validate().is_err());
        drop(index);

        built.write_to(&path).unwrap();
        clear_flags(&path);
        let mut bytes = std::fs::read(&path).unwrap();
        let candidates_offset = starts_offset + 2 * size_of::<u32>();
        bytes[candidates_offset..candidates_offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        std::fs::write(&path, bytes).unwrap();
        let index = BlindIndex::open(&path).unwrap();
        let candidates = index.lookup(1).unwrap();
        assert_eq!(candidates, 0..1);
        assert!(index.checked_candidate_at(0).is_err());
        assert!(index.validate().is_err());
        drop(index);
        std::fs::remove_dir_all(dir).ok();
    }
}

#[cfg(test)]
mod debug_tests {
    use crate::solve::SolveHint;
    use crate::wcs::Wcs;

    #[test]
    fn hinted_verify_works_at_this_scale() {
        let mut rng = super::tests::Lcg(99);
        let catalog = super::tests::whole_sky_catalog(&mut rng);
        let dims = (4000u32, 3000u32);
        let truth =
            Wcs::from_center_scale_rotation((212.4, -35.7), (2000.0, 1500.0), 6.0, 74.0, false);
        let detected = super::tests::detections_for(&truth, &catalog, dims, &mut rng);
        eprintln!("detections: {}", detected.len());

        let hint = SolveHint {
            center: (212.4, -35.7),
            radius_deg: 0.4,
            scale_arcsec_px: 6.0,
            scale_tolerance: 0.15,
            sip_order: 0,
        };
        let solution = crate::solve::solve(&detected, &catalog, &hint, dims);
        eprintln!("hinted with truth: {solution:?}");
        assert!(solution.is_ok());
    }
}
