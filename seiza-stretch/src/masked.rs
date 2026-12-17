//! The masked stretch: many small midtones passes, each held back by the
//! image's own brightness.
//!
//! A pass applies a midtones curve through a mask that is the sample as the
//! pass found it, so a sample that is already bright moves less than a dark
//! one:
//!
//! ```text
//! x <- x * x + (1 - x) * mtf(m, x)
//! ```
//!
//! The background reaches the target, and bright structure and star cores
//! stay under white with their colour. The result has less contrast than an
//! ordinary stretch.
//!
//! With the sample as its own mask the whole stretch is one curve of the
//! sample's value, which is what [`ResolvedMasked`] holds.
//!
//! A pass that lifts the background too far at once falls where it should
//! rise: samples around a third of white come out darker than the samples
//! below them. That happens when the background is very dark for the number
//! of passes asked for. Seiza then runs more passes, the fewest with which
//! every pass rises; see [`MaskedParams::iterations`].
//!
//! On colour the curve runs through a [`crate::ColorStrategy`]: each
//! channel masks itself under the linked and unlinked strategies, and the
//! luminance is stretched and the pixel scaled under the
//! luminance-preserving one.

use std::sync::{Arc, Mutex};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{Result, StretchError};

/// The most passes a masked stretch runs.
pub const MASKED_MAX_ITERATIONS: u32 = 1000;

/// Settings of the masked stretch; see [`crate::StretchModel::Masked`].
///
/// The samples are on 0 to 1. In JSON every field may be left out and takes
/// its default.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct MaskedParams {
    /// The level the background is brought to, above 0 and below 1
    /// (default 0.125). The background ends just under it: within 0.0005
    /// with 100 passes.
    pub target_background: f64,
    /// The least number of passes, from 1 through
    /// [`MASKED_MAX_ITERATIONS`] (default 100). More passes hold bright
    /// structure back more evenly.
    ///
    /// The stretch runs more passes than this when the background is so
    /// dark that the curve would otherwise fall where it should rise: the
    /// fewest with which it rises everywhere, and at most
    /// [`MASKED_MAX_ITERATIONS`]. With a target of 0.125, 100 passes are
    /// enough down to a background of about 0.000065 of white once the
    /// black point is taken off, and 1,000 down to about 0.000006.
    /// [`ResolvedMasked::iterations`] is the number that runs.
    pub iterations: u32,
    /// Share of the samples that the black point clips, counted past those
    /// at or below zero; at least 0 and below 1 (default 0.0005). 0 leaves
    /// the black point at 0.
    pub clipping_fraction: f64,
    /// The background is the median of the samples above this level and
    /// below `background_high`, once the black point is taken off (default
    /// 0).
    pub background_low: f64,
    /// Upper limit of the samples read as background, above
    /// `background_low` and at most 1 (default 0.05).
    pub background_high: f64,
}

impl Default for MaskedParams {
    fn default() -> Self {
        Self {
            target_background: 0.125,
            iterations: 100,
            clipping_fraction: 0.0005,
            background_low: 0.0,
            background_high: 0.05,
        }
    }
}

impl MaskedParams {
    fn validate(self) -> Result<()> {
        let target = self.target_background;
        if !(target > 0.0 && target < 1.0) {
            return Err(StretchError::Invalid(
                "masked stretch target background must be above zero and below one".into(),
            ));
        }
        if !(1..=MASKED_MAX_ITERATIONS).contains(&self.iterations) {
            return Err(StretchError::Invalid(format!(
                "masked stretch iterations must be from 1 through {MASKED_MAX_ITERATIONS}"
            )));
        }
        if !(0.0..1.0).contains(&self.clipping_fraction) {
            return Err(StretchError::Invalid(
                "masked stretch clipping fraction must be at least zero and below one".into(),
            ));
        }
        if !(self.background_low >= 0.0
            && self.background_low < self.background_high
            && self.background_high <= 1.0)
        {
            return Err(StretchError::Invalid(
                "masked stretch background limits must satisfy 0 <= low < high <= 1".into(),
            ));
        }
        Ok(())
    }
}

/// A masked stretch with its image-dependent values resolved.
///
/// The curve clips at `black`, rescales the rest to 0 to 1, and runs the
/// passes. It runs none, and so only clips, when `background` is not above
/// 0 and below `target`: an image with no sample between the background
/// limits, or one whose background is already at the target.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedMasked {
    /// Input level that maps to 0; samples below it clip.
    pub black: f64,
    /// The background once the black point is taken off, or 0 when no
    /// sample lay between the background limits.
    pub background: f64,
    /// The level the background is brought to.
    pub target: f64,
    /// Number of passes that run: the number asked for, or more when the
    /// background is too dark for that many; see
    /// [`MaskedParams::iterations`].
    pub iterations: u32,
}

impl ResolvedMasked {
    /// Resolve the stretch from an image's finite samples, sorted from the
    /// least.
    pub(crate) fn new(sorted: &[f32], params: MaskedParams) -> Result<Self> {
        params.validate()?;
        let black = black_point(sorted, params.clipping_fraction);
        let rescaled = |value: f32| (f64::from(value) - black) / (1.0 - black);
        let from = sorted.partition_point(|&value| rescaled(value) <= params.background_low);
        let to = sorted.partition_point(|&value| rescaled(value) < params.background_high);
        let background = match &sorted[from..to.max(from)] {
            [] => 0.0,
            within => {
                let middle = within.len() / 2;
                if within.len().is_multiple_of(2) {
                    (rescaled(within[middle - 1]) + rescaled(within[middle])) / 2.0
                } else {
                    rescaled(within[middle])
                }
            }
        };
        let target = params.target_background;
        Ok(Self {
            black,
            background,
            target,
            iterations: rising_iterations(background, target, params.iterations),
        })
    }

    /// Whether these could be resolved values.
    pub(crate) fn is_valid(self) -> bool {
        self.black.is_finite()
            && self.black < 1.0
            && self.background.is_finite()
            && self.target > 0.0
            && self.target < 1.0
            && (1..=MASKED_MAX_ITERATIONS).contains(&self.iterations)
    }

    fn passes(self) -> Passes {
        Passes::new(self.background, self.target, self.iterations)
    }

    /// The curve at `value`, from 0 to 1.
    pub fn map(self, value: f64) -> f64 {
        let mut value = self.rescale(value);
        for pass in self.passes() {
            value = pass.run(value);
        }
        value
    }

    /// The curve made ready for many samples: its passes worked out once,
    /// or with `as_table` a table of the curve.
    pub(crate) fn prepared(self, as_table: bool) -> MaskedPrepared {
        let passes = self.passes().collect::<Vec<_>>();
        if as_table && !passes.is_empty() {
            MaskedPrepared::Table(self.shared_table(&passes))
        } else {
            MaskedPrepared::Passes(passes)
        }
    }

    /// The table of this curve's `passes`: one kept from an earlier call
    /// with the same background, target and number of passes, or a new one,
    /// which is kept. A picture drawn tile by tile builds its table once.
    fn shared_table(self, passes: &[Pass]) -> Arc<Vec<f32>> {
        let key = (
            self.background.to_bits(),
            self.target.to_bits(),
            self.iterations,
        );
        let kept = |tables: &Vec<(TableKey, Arc<Vec<f32>>)>| {
            tables
                .iter()
                .find(|(other, _)| *other == key)
                .map(|(_, table)| table.clone())
        };
        if let Some(table) = TABLES.lock().ok().and_then(|tables| kept(&tables)) {
            return table;
        }
        // Built outside the lock: two callers may each build the table of a
        // new curve, and the first to finish keeps its own.
        let built = Arc::new(table(passes));
        let Ok(mut tables) = TABLES.lock() else {
            return built;
        };
        if let Some(table) = kept(&tables) {
            return table;
        }
        if tables.len() == KEPT_TABLES {
            tables.remove(0);
        }
        tables.push((key, built.clone()));
        built
    }

    /// The curve at `value` from what [`Self::prepared`] made. Passes give
    /// the same bits as [`Self::map`]; a table is within
    /// [`MASKED_TABLE_TOLERANCE`] of it.
    #[inline(always)]
    pub(crate) fn map_prepared(self, prepared: &MaskedPrepared, value: f64) -> f64 {
        let value = self.rescale(value);
        match prepared {
            MaskedPrepared::Passes(passes) => run(passes, value),
            MaskedPrepared::Table(table) => read(table, value),
        }
    }

    /// `value` with the black point taken off, on 0 to 1.
    #[inline(always)]
    fn rescale(self, value: f64) -> f64 {
        ((value - self.black) / (1.0 - self.black)).clamp(0.0, 1.0)
    }
}

/// A masked stretch's curve ready for many samples.
#[derive(Clone, Debug)]
pub(crate) enum MaskedPrepared {
    /// Each pass, for a sample to run through.
    Passes(Vec<Pass>),
    /// The curve at [`MASKED_TABLE_INTERVALS`] + 1 levels; see [`table`].
    Table(Arc<Vec<f32>>),
}

/// What a kept table is the curve of: the bits of its background and its
/// target, and its number of passes. The black point is taken off before a
/// table is read, so it is not part of the curve a table holds.
type TableKey = (u64, u64, u32);

/// How many tables are kept, 4 MiB each: the newest.
const KEPT_TABLES: usize = 4;

/// The tables built lately; see [`ResolvedMasked::shared_table`].
static TABLES: Mutex<Vec<(TableKey, Arc<Vec<f32>>)>> = Mutex::new(Vec::new());

/// Intervals in a masked stretch's table: 4 MiB of levels.
const MASKED_TABLE_INTERVALS: usize = 1 << 20;

/// How many samples a stretch of a whole image must map for a table to
/// pay: building one runs the passes on every level, so below this the
/// passes on each sample are quicker.
pub(crate) const MASKED_TABLE_MIN_LOOKUPS: usize = 1 << 21;

/// How many samples a [`crate::PreparedCurve`] must be made for to read a
/// table. It is often made for one tile of a larger picture, whose other
/// tiles read the same kept table, so a tile is enough. A short run, such
/// as the row of a lookup texture, runs the passes.
pub(crate) const MASKED_TILE_MIN_LOOKUPS: usize = 1 << 15;

/// The most a table's reading of the curve differs from the passes.
#[cfg(test)]
pub(crate) const MASKED_TABLE_TOLERANCE: f64 = 2e-7;

/// The curve after `passes` at evenly spaced square roots of the sample,
/// which puts most levels near black, where the curve is steepest.
fn table(passes: &[Pass]) -> Vec<f32> {
    (0..=MASKED_TABLE_INTERVALS)
        .into_par_iter()
        .map(|level| {
            let root = level as f64 / MASKED_TABLE_INTERVALS as f64;
            run(passes, root * root) as f32
        })
        .collect()
}

/// The table's curve at `value`, from 0 to 1: a straight line between the
/// two levels around it.
#[inline(always)]
fn read(table: &[f32], value: f64) -> f64 {
    let at = value.sqrt() * MASKED_TABLE_INTERVALS as f64;
    let below = (at as usize).min(MASKED_TABLE_INTERVALS - 1);
    let (low, high) = (f64::from(table[below]), f64::from(table[below + 1]));
    low + (high - low) * (at - below as f64)
}

/// `value`, from 0 to 1, after every pass.
#[inline(always)]
fn run(passes: &[Pass], mut value: f64) -> f64 {
    for pass in passes {
        value = pass.run(value);
    }
    value
}

/// The level that clips `fraction` of the samples, counted past those at
/// or below zero, and at least 0. Samples at or below zero, such as a
/// registered frame's empty border, are black already.
fn black_point(sorted: &[f32], fraction: f64) -> f64 {
    if fraction <= 0.0 || sorted.is_empty() {
        return 0.0;
    }
    let dark = sorted.partition_point(|&value| value <= 0.0);
    let clipped = (sorted.len() as f64 * fraction).round() as usize;
    let index = (dark + clipped).min(sorted.len() - 1);
    f64::from(sorted[index]).clamp(0.0, 1.0 - f64::EPSILON)
}

/// One pass: a midtones curve that takes the background where the pass
/// aims it, applied through the sample as its own mask.
///
/// The midtones curve with balance `m` is `(m - 1) x / ((2m - 1) x - m)`.
/// The balance that takes a background `b` to `aim` is that curve of `b`
/// with balance `aim`; put into the first, it leaves
/// `aim (1 - b) x / ((aim - b) x + (1 - aim) b)`, which is what the three
/// numbers hold. Its denominator is above zero for every sample from 0 to
/// 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pass {
    gain: f64,
    slope: f64,
    offset: f64,
}

impl Pass {
    fn new(background: f64, aim: f64) -> Self {
        Self {
            gain: aim * (1.0 - background),
            slope: aim - background,
            offset: (1.0 - aim) * background,
        }
    }

    /// The balance `m` of the pass's midtones curve.
    fn balance(self) -> f64 {
        self.offset / (self.gain + self.offset)
    }

    /// The pass on a sample from 0 to 1.
    #[inline(always)]
    fn run(self, value: f64) -> f64 {
        let curve = self.gain * value / (self.slope * value + self.offset);
        value * value + (1.0 - value) * curve
    }
}

/// The passes of a masked stretch, in the order they run.
///
/// Pass `i` of `n` aims the background a share `1 / (n - i)` of the way to
/// the target. Its mask holds the background a little short of there, and
/// the next pass starts from where it stopped.
struct Passes {
    /// The background as the next pass finds it.
    background: f64,
    target: f64,
    /// Passes still to run.
    left: u32,
}

impl Passes {
    /// The passes that take `background` to `target` in `iterations`
    /// passes: none unless the background is above 0 and below the target.
    fn new(background: f64, target: f64, iterations: u32) -> Self {
        let runs = background > 0.0 && background < target;
        Self {
            background,
            target,
            left: if runs { iterations } else { 0 },
        }
    }
}

/// The least balance of a midtones curve whose pass rises everywhere:
/// `(11 - 6 √3) / 13`.
///
/// A pass is `x * x + (1 - x) * mtf(m, x)`. A strong midtones curve, one
/// with a small `m`, is close to 1 over most of its range, which leaves
/// about `x * x + 1 - x`: that falls up to half of white. The pass's slope
/// is least at a third of white, where it is `(-13 m² + 22 m - 1)` over a
/// positive number, and so below zero for a smaller `m` than this.
const LEAST_RISING_BALANCE: f64 = 0.046_745_781_122_056_66;

/// Whether every one of `iterations` passes from `background` to `target`
/// rises everywhere, and so the curve does.
fn rises(background: f64, target: f64, iterations: u32) -> bool {
    Passes::new(background, target, iterations).all(|pass| pass.balance() >= LEAST_RISING_BALANCE)
}

/// The number of passes to run for `asked`: `asked` when the curve rises
/// everywhere with it, and otherwise the fewest more with which it does,
/// up to [`MASKED_MAX_ITERATIONS`]. Fewer passes each lift the background
/// further, so once a number of passes rises, every larger one does.
fn rising_iterations(background: f64, target: f64, asked: u32) -> u32 {
    if rises(background, target, asked) {
        return asked;
    }
    if !rises(background, target, MASKED_MAX_ITERATIONS) {
        return MASKED_MAX_ITERATIONS;
    }
    let (mut falls, mut rising) = (asked, MASKED_MAX_ITERATIONS);
    while rising - falls > 1 {
        let middle = falls + (rising - falls) / 2;
        if rises(background, target, middle) {
            rising = middle;
        } else {
            falls = middle;
        }
    }
    rising
}

impl Iterator for Passes {
    type Item = Pass;

    fn next(&mut self) -> Option<Pass> {
        if self.left == 0 {
            return None;
        }
        let aim = self.background + (self.target - self.background) / f64::from(self.left);
        let pass = Pass::new(self.background, aim);
        self.background = self.background * self.background + (1.0 - self.background) * aim;
        self.left -= 1;
        Some(pass)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midtones_transfer_function;

    fn resolved(background: f64, iterations: u32) -> ResolvedMasked {
        ResolvedMasked {
            black: 0.0,
            background,
            target: 0.125,
            iterations,
        }
    }

    /// The background after `iterations` passes, by the rule alone: each
    /// pass aims a share of the way to the target, and the mask holds the
    /// background back from where the pass aimed.
    fn background_after(mut background: f64, target: f64, iterations: u32) -> f64 {
        for left in (1..=iterations).rev() {
            let aim = background + (target - background) / f64::from(left);
            background = background * background + (1.0 - background) * aim;
        }
        background
    }

    #[test]
    fn the_background_ends_just_under_the_target() {
        for iterations in [1, 2, 10, 100, 1000] {
            for background in [1e-4, 0.002, 0.02, 0.1] {
                let curve = resolved(background, iterations);
                let landed = curve.map(background);
                let expected = background_after(background, 0.125, iterations);
                assert!(
                    (landed - expected).abs() < 1e-12,
                    "{background} after {iterations} passes: {landed}, not {expected}"
                );
                assert!(landed < 0.125, "{landed}");
            }
        }
        // The last pass's mask keeps the background under the target: by a
        // sixth of its distance with one pass, and by little with many.
        assert!((resolved(0.02, 1).map(0.02) - 0.1229).abs() < 1e-12);
        assert!(resolved(0.002, 100).map(0.002) > 0.1245);
        assert!(resolved(0.002, 1000).map(0.002) > 0.12495);
    }

    #[test]
    fn each_pass_follows_its_rule() {
        // By hand for a background of 0.01, a target of 0.125 and two
        // passes: the first aims halfway, at 0.0675, with the midtones
        // balance that takes 0.01 there.
        let passes = resolved(0.01, 2).passes().collect::<Vec<_>>();
        let first = midtones_transfer_function(0.0675, 0.01);
        let after_first = 0.01 * 0.01 + 0.99 * 0.0675;
        let second = midtones_transfer_function(0.125, after_first);
        assert_eq!(passes.len(), 2);
        for (pass, midtone) in passes.iter().zip([first, second]) {
            for value in [0.0, 1e-6, 0.01, 0.0675, 0.3, 0.9, 1.0] {
                let by_rule =
                    value * value + (1.0 - value) * midtones_transfer_function(midtone, value);
                assert!((pass.run(value) - by_rule).abs() < 1e-14, "{value}");
            }
        }
        assert!((passes[0].run(0.01) - after_first).abs() < 1e-15);
    }

    #[test]
    fn the_curve_rises_and_stays_under_white() {
        let curve = resolved(0.002, 100);
        let prepared = curve.prepared(false);
        assert!(matches!(prepared, MaskedPrepared::Passes(_)));
        let mut last = 0.0;
        for step in 0..=10_000 {
            let value = f64::from(step) / 10_000.0;
            let mapped = curve.map(value);
            assert_eq!(mapped, curve.map_prepared(&prepared, value), "{value}");
            assert!(mapped >= last && mapped <= 1.0, "{value}: {mapped}");
            last = mapped;
        }
        assert_eq!(curve.map(0.0), 0.0);
        assert_eq!(curve.map(1.0), 1.0);
    }

    #[test]
    fn bright_samples_move_less_than_under_one_midtones_curve() {
        // One midtones curve that takes the same background to the same
        // target lifts a bright sample much further.
        let curve = resolved(0.002, 100);
        let plain = midtones_transfer_function(0.125, 0.002);
        for bright in [0.05, 0.2, 0.5] {
            let masked = curve.map(bright);
            let unmasked = midtones_transfer_function(plain, bright);
            assert!(masked > bright && masked < unmasked, "{bright}: {masked}");
        }
        // A fifth of white is nearly white after the one curve.
        assert!(midtones_transfer_function(plain, 0.2) > 0.9);
        assert!(curve.map(0.2) < 0.75, "{}", curve.map(0.2));
    }

    #[test]
    fn a_table_reads_the_curve_the_passes_give() {
        // A background this dark makes the curve as steep near black as a
        // real stack's gets.
        for (background, iterations) in [(1e-5, 100), (0.002, 100), (0.02, 7)] {
            let curve = resolved(background, iterations);
            let table = curve.prepared(true);
            assert!(matches!(table, MaskedPrepared::Table(_)));
            let mut worst = 0.0_f64;
            for step in 0..=200_000 {
                // Dense near black, and off the table's own levels.
                let value = (f64::from(step) / 200_000.0).powi(3);
                let difference = (curve.map_prepared(&table, value) - curve.map(value)).abs();
                worst = worst.max(difference);
            }
            assert!(worst < MASKED_TABLE_TOLERANCE, "{background}: {worst}");
        }
        let curve = resolved(0.002, 100);
        let table = curve.prepared(true);
        assert_eq!(curve.map_prepared(&table, 0.0), 0.0);
        assert_eq!(curve.map_prepared(&table, 1.0), 1.0);
    }

    /// A picture drawn tile by tile asks for the same curve's table once
    /// for each tile, and builds it once. The black point is taken off
    /// before the table is read, so curves that differ only in it share
    /// one.
    #[test]
    fn a_table_built_before_is_used_again() {
        let curve = resolved(0.0031, 60);
        let table = |curve: ResolvedMasked| match curve.prepared(true) {
            MaskedPrepared::Table(table) => table,
            MaskedPrepared::Passes(_) => panic!("no table"),
        };
        let first = table(curve);
        assert!(Arc::ptr_eq(&first, &table(curve)));
        let clipped = ResolvedMasked {
            black: 0.01,
            ..curve
        };
        assert!(Arc::ptr_eq(&first, &table(clipped)));
        let other = ResolvedMasked {
            iterations: 61,
            ..curve
        };
        assert!(!Arc::ptr_eq(&first, &table(other)));
    }

    /// The least and the greatest slope of one pass with a midtones curve
    /// of `balance`, over 0 to 1.
    fn slopes(balance: f64) -> (f64, f64) {
        let pass =
            |value: f64| value * value + (1.0 - value) * midtones_transfer_function(balance, value);
        let steps = 200_000;
        let mut slopes = (f64::INFINITY, f64::NEG_INFINITY);
        for step in 0..steps {
            let (low, high) = (
                f64::from(step) / f64::from(steps),
                f64::from(step + 1) / f64::from(steps),
            );
            let slope = (pass(high) - pass(low)) * f64::from(steps);
            slopes = (slopes.0.min(slope), slopes.1.max(slope));
        }
        slopes
    }

    #[test]
    fn a_pass_rises_everywhere_from_the_least_rising_balance_up() {
        let exact = (11.0 - 6.0 * 3.0_f64.sqrt()) / 13.0;
        assert!((LEAST_RISING_BALANCE - exact).abs() < 1e-15);
        assert!(slopes(LEAST_RISING_BALANCE * 1.02).0 > 0.0);
        assert!(slopes(LEAST_RISING_BALANCE * 0.98).0 < 0.0);
        // A pass's balance is its midtones curve's.
        let pass = Pass::new(0.002, 0.01);
        let balance = pass.balance();
        for value in [0.001, 0.3, 0.9] {
            let by_curve =
                value * value + (1.0 - value) * midtones_transfer_function(balance, value);
            assert!((pass.run(value) - by_curve).abs() < 1e-14, "{value}");
        }
    }

    /// Whether the curve of a stretch from `background` in `iterations`
    /// passes falls anywhere.
    fn falls(background: f64, iterations: u32) -> bool {
        let curve = resolved(background, iterations);
        let mut last = 0.0;
        (0..=20_000).any(|step| {
            let mapped = curve.map((f64::from(step) / 20_000.0).powi(2));
            let fell = mapped < last - 1e-12;
            last = mapped;
            fell
        })
    }

    #[test]
    fn a_dark_background_runs_the_fewest_passes_that_rise() {
        // A background bright enough for the passes asked for runs them.
        assert_eq!(rising_iterations(0.002, 0.125, 100), 100);
        assert_eq!(rising_iterations(0.002, 0.125, 7), 7);
        assert!(!falls(0.002, 7));
        // With a target of 0.125, 100 passes are enough down to a
        // background of about 0.000065.
        assert_eq!(rising_iterations(0.000_066, 0.125, 100), 100);
        assert!(rising_iterations(0.000_064, 0.125, 100) > 100);
        // A darker one runs more: the fewest with which the curve rises.
        for background in [0.000_05, 0.000_01] {
            let run = rising_iterations(background, 0.125, 100);
            assert!(run > 100 && run < MASKED_MAX_ITERATIONS, "{run}");
            assert!(falls(background, 100), "{background}");
            assert!(!falls(background, run), "{background}: {run}");
            assert!(!rises(background, 0.125, run - 1), "{background}: {run}");
            assert!(falls(background, run * 9 / 10), "{background}: {run}");
            // Asking for more than that runs what was asked for.
            assert_eq!(rising_iterations(background, 0.125, run + 50), run + 50);
        }
        // Once a number of passes rises, every larger one does.
        let mut rose = false;
        for iterations in (50..=MASKED_MAX_ITERATIONS).step_by(25) {
            let now = rises(0.000_02, 0.125, iterations);
            assert!(now || !rose, "{iterations}");
            rose = now;
        }
        assert!(rose);
        // The most passes there are, when even they fall.
        assert_eq!(
            rising_iterations(0.000_000_1, 0.125, 100),
            MASKED_MAX_ITERATIONS
        );
        // Nothing to lift runs what was asked for, which is no pass.
        assert_eq!(rising_iterations(0.0, 0.125, 100), 100);
        assert_eq!(rising_iterations(0.3, 0.125, 100), 100);
    }

    #[test]
    fn a_resolved_stretch_holds_the_passes_that_run() {
        // A sky 0.00002 above black under a few bright samples.
        let mut sorted: Vec<f32> = (0..10_000)
            .map(|index| 0.000_01 + 0.000_02 * index as f32 / 10_000.0)
            .collect();
        sorted.extend([0.5, 0.9, 1.0]);
        let params = MaskedParams {
            clipping_fraction: 0.0,
            ..MaskedParams::default()
        };
        let curve = ResolvedMasked::new(&sorted, params).unwrap();
        assert!(curve.background > 0.0 && curve.background < 0.000_03);
        assert!(curve.iterations > params.iterations, "{curve:?}");
        assert!(!falls(curve.background, curve.iterations));
    }

    #[test]
    fn more_passes_hold_bright_samples_back_more() {
        let few = resolved(0.002, 2).map(0.2);
        let many = resolved(0.002, 100).map(0.2);
        assert!(many < few, "{many} against {few}");
    }

    #[test]
    fn the_black_point_clips_a_share_of_the_samples_above_zero() {
        // A tenth of the samples are an empty border at zero.
        let mut sorted = vec![0.0_f32; 1_000];
        sorted.extend((0..9_000).map(|index| 0.01 + index as f32 * 1e-6));
        let params = MaskedParams {
            clipping_fraction: 0.01,
            ..MaskedParams::default()
        };
        let curve = ResolvedMasked::new(&sorted, params).unwrap();
        // 1% of 10,000 samples, counted past the border.
        assert_eq!(curve.black, f64::from(sorted[1_100]));
        assert_eq!(curve.map(curve.black), 0.0);
        // The background is the median of what is left above the black
        // point and under the upper limit: every other sample.
        let rescaled = |value: f32| (f64::from(value) - curve.black) / (1.0 - curve.black);
        // point and under the upper limit: every other sample, an odd number.
        let within = &sorted[1_101..];
        assert_eq!(within.len() % 2, 1);
        let median = rescaled(within[within.len() / 2]);
        assert_eq!(curve.background, median);
        assert!((curve.map(f64::from(within[within.len() / 2])) - 0.125).abs() < 1e-3);

        let unclipped = ResolvedMasked::new(
            &sorted,
            MaskedParams {
                clipping_fraction: 0.0,
                ..MaskedParams::default()
            },
        )
        .unwrap();
        assert_eq!(unclipped.black, 0.0);
    }

    #[test]
    fn an_image_with_no_background_to_lift_only_clips() {
        // Every sample is over the background's upper limit.
        let bright = (0..1_000)
            .map(|index| 0.3 + index as f32 * 1e-4)
            .collect::<Vec<_>>();
        let curve = ResolvedMasked::new(
            &bright,
            MaskedParams {
                clipping_fraction: 0.0,
                ..MaskedParams::default()
            },
        )
        .unwrap();
        assert_eq!(curve.background, 0.0);
        assert_eq!(curve.passes().count(), 0);
        assert_eq!(curve.map(0.3), 0.3);

        // A background already over the target is left where it is.
        let lit = resolved(0.2, 100);
        assert_eq!(lit.passes().count(), 0);
        assert_eq!(lit.map(0.2), 0.2);
        // With no pass there is nothing for a table to hold.
        assert!(matches!(
            lit.prepared(true),
            MaskedPrepared::Passes(passes) if passes.is_empty()
        ));
    }

    #[test]
    fn settings_out_of_range_are_refused() {
        let refused = |params: MaskedParams| ResolvedMasked::new(&[0.01, 0.02], params).is_err();
        let default = MaskedParams::default();
        assert!(!refused(default));
        for target_background in [0.0, 1.0, f64::NAN] {
            assert!(refused(MaskedParams {
                target_background,
                ..default
            }));
        }
        for iterations in [0, MASKED_MAX_ITERATIONS + 1] {
            assert!(refused(MaskedParams {
                iterations,
                ..default
            }));
        }
        for clipping_fraction in [-0.1, 1.0, f64::NAN] {
            assert!(refused(MaskedParams {
                clipping_fraction,
                ..default
            }));
        }
        for (background_low, background_high) in [(0.05, 0.05), (-0.1, 0.05), (0.0, 1.5)] {
            assert!(refused(MaskedParams {
                background_low,
                background_high,
                ..default
            }));
        }
    }
}
