use super::{BlindIndex, BlindParams};
use crate::catalog::StarCatalog;
use crate::solve::{Solution, SolveLimits};
use std::time::{Duration, Instant};

const SHALLOW_MAG_LIMITS: [f32; 2] = [7.6, 10.7];
const SHALLOW_MAX_HYPOTHESES: usize = 1;

type BuildReport<'a> = Box<dyn FnMut(&BlindIndex, Duration) + Send + 'a>;

/// Blind indexes of growing depth for one image: G <= 7.6, then G <= 10.7,
/// then the depth the caller asks for, each built only after a miss.
pub struct IndexLadder<'a> {
    catalog: &'a (dyn StarCatalog + Sync),
    index: Option<BlindIndex>,
    limits: SolveLimits,
    on_build: BuildReport<'a>,
    left_out: Duration,
}

impl<'a> IndexLadder<'a> {
    /// A ladder over `catalog` under `limits`, which cover one image. An `index`
    /// that is as deep and as wide as the request is searched alone.
    pub fn new(
        catalog: &'a (dyn StarCatalog + Sync),
        index: Option<BlindIndex>,
        limits: SolveLimits,
    ) -> Self {
        Self {
            catalog,
            index,
            limits,
            on_build: Box::new(|_, _| {}),
            left_out: Duration::ZERO,
        }
    }

    /// Call `report` after each index build, with the time it took.
    pub fn on_build(mut self, report: impl FnMut(&BlindIndex, Duration) + Send + 'a) -> Self {
        self.on_build = Box::new(report);
        self
    }

    /// The index passed in or the full one built, kept for the next
    /// [`Self::solve`].
    pub fn index(&self) -> Option<&BlindIndex> {
        self.index.as_ref()
    }

    /// The time spent on index builds and missed shallow attempts.
    pub fn left_out(&self) -> Duration {
        self.left_out
    }

    /// The caller's limits, their deadline moved on by [`Self::left_out`].
    pub fn limits(&self) -> &SolveLimits {
        &self.limits
    }

    /// Run `attempt` on each index until one solves. A shallow index gets one
    /// hypothesis and the false-match limit of the full search. Any error but
    /// [`crate::Error::Solve`] ends the ladder at once.
    pub fn solve(
        &mut self,
        params: &BlindParams,
        mut attempt: impl FnMut(
            &BlindIndex,
            &BlindParams,
            &SolveLimits,
        ) -> Result<Solution, crate::Error>,
    ) -> Result<Solution, crate::Error> {
        if self.index.as_ref().is_none_or(|index| {
            index.index_mag_limit() < params.index_mag_limit
                || index.max_pattern_deg() < f64::from(params.max_pattern_deg as f32)
        }) {
            let fields = params
                .max_coarse_hypotheses
                .max(params.max_hypotheses)
                .max(1) as f64;
            let shallow_params = BlindParams {
                max_hypotheses: params.max_hypotheses.min(SHALLOW_MAX_HYPOTHESES),
                max_coarse_hypotheses: params.max_coarse_hypotheses.min(SHALLOW_MAX_HYPOTHESES),
                max_false_match_probability: params.max_false_match_probability / fields,
                ..params.clone()
            };
            for mag_limit in SHALLOW_MAG_LIMITS {
                if mag_limit >= params.index_mag_limit {
                    break;
                }
                let shallow = self.build(params, mag_limit);
                let started = Instant::now();
                match attempt(&shallow, &shallow_params, &self.limits) {
                    Err(crate::Error::Solve(_)) => {
                        self.leave_out(started.elapsed());
                        self.limits.check()?;
                    }
                    found => {
                        return found.map(|mut solution| {
                            solution.false_match_probability =
                                (solution.false_match_probability * fields).min(1.0);
                            solution
                        });
                    }
                }
            }
            self.index = Some(self.build(params, params.index_mag_limit));
        }
        let index = self.index.as_ref().expect("opened or just built");
        attempt(index, params, &self.limits)
    }

    fn leave_out(&mut self, spent: Duration) {
        self.left_out += spent;
        self.limits.deadline = self
            .limits
            .deadline
            .and_then(|deadline| deadline.checked_add(spent));
    }

    fn build(&mut self, params: &BlindParams, index_mag_limit: f32) -> BlindIndex {
        let started = Instant::now();
        let params = BlindParams {
            index_mag_limit,
            ..params.clone()
        };
        let index = BlindIndex::build(self.catalog, &params);
        (self.on_build)(&index, started.elapsed());
        self.leave_out(started.elapsed());
        index
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::MemoryCatalog;
    use crate::wcs::Wcs;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn solution(false_match_probability: f64) -> Solution {
        Solution {
            wcs: Wcs::from_center_scale_rotation((10.0, 20.0), (50.0, 50.0), 2.0, 0.0, false),
            matched_stars: 20,
            rms_arcsec: 0.1,
            false_match_probability,
            sip_rejected: None,
        }
    }

    fn miss() -> Result<Solution, crate::Error> {
        Err(crate::Error::Solve("no match".into()))
    }

    fn depths_tried(
        params: &BlindParams,
        solves_at: f32,
    ) -> (Vec<f32>, Vec<f32>, Result<Solution, crate::Error>) {
        let catalog = MemoryCatalog::new(Vec::new());
        let mut built = Vec::new();
        let mut tried = Vec::new();
        let found = IndexLadder::new(&catalog, None, SolveLimits::default())
            .on_build(|index, _| built.push(index.index_mag_limit()))
            .solve(params, |index, _, _| {
                tried.push(index.index_mag_limit());
                if index.index_mag_limit() >= solves_at {
                    Ok(solution(1e-30))
                } else {
                    miss()
                }
            });
        (built, tried, found)
    }

    #[test]
    fn each_miss_builds_the_next_deeper_index() {
        let params = BlindParams::default();
        for (solves_at, depths) in [
            (7.6, vec![7.6]),
            (10.7, vec![7.6, 10.7]),
            (12.7, vec![7.6, 10.7, 12.7]),
        ] {
            let (built, tried, found) = depths_tried(&params, solves_at);
            assert_eq!(built, depths);
            assert_eq!(tried, depths);
            found.unwrap();
        }
        let (built, _, found) = depths_tried(&params, 20.0);
        assert_eq!(built, [7.6, 10.7, 12.7]);
        assert!(matches!(found, Err(crate::Error::Solve(_))));
    }

    #[test]
    fn a_requested_depth_at_or_above_a_shallow_one_is_the_last() {
        for (requested, depths) in [(6.1, vec![6.1]), (7.6, vec![7.6]), (10.7, vec![7.6, 10.7])] {
            let params = BlindParams {
                index_mag_limit: requested,
                ..Default::default()
            };
            assert_eq!(depths_tried(&params, 20.0).0, depths);
        }
    }

    #[test]
    fn a_shallow_match_is_held_to_the_full_search_chance_limit() {
        let catalog = MemoryCatalog::new(Vec::new());
        let params = BlindParams::default();
        let fields = params.max_coarse_hypotheses as f64;
        let mut ladder = IndexLadder::new(&catalog, None, SolveLimits::default());
        let shallow = ladder
            .solve(&params, |_, attempt, _| {
                assert_eq!(attempt.max_hypotheses, 1);
                assert_eq!(attempt.max_coarse_hypotheses, 1);
                assert_eq!(
                    attempt.max_false_match_probability,
                    params.max_false_match_probability / fields
                );
                Ok(solution(1e-30))
            })
            .unwrap();
        assert_eq!(shallow.false_match_probability, 1e-30 * fields);
        assert!(ladder.index().is_none());
    }

    #[test]
    fn an_index_at_hand_is_searched_alone_with_the_caller_parameters() {
        let catalog = MemoryCatalog::new(Vec::new());
        let params = BlindParams::default();
        let full = Some(BlindIndex::build(&catalog, &params));
        let mut opened = IndexLadder::new(&catalog, full, SolveLimits::default())
            .on_build(|_, _| panic!("an index is already at hand"));
        let mut attempts = 0;
        let found = opened
            .solve(&params, |_, attempt, _| {
                attempts += 1;
                assert_eq!(attempt.max_hypotheses, params.max_hypotheses);
                Ok(solution(1e-30))
            })
            .unwrap();
        assert_eq!(attempts, 1);
        assert_eq!(found.false_match_probability, 1e-30);
        assert_eq!(opened.left_out(), Duration::ZERO);
    }

    #[test]
    fn a_time_out_ends_the_ladder_and_builds_and_misses_do_not_use_up_the_limit() {
        let catalog = MemoryCatalog::new(Vec::new());
        let params = BlindParams::default();
        let limits = SolveLimits::within(Duration::from_secs(60));
        let mut ladder = IndexLadder::new(&catalog, None, limits.clone())
            .on_build(|_, _| std::thread::sleep(Duration::from_millis(20)));
        let mut deadlines = Vec::new();
        let stopped = ladder.solve(&params, |index, _, limits| {
            deadlines.push(limits.deadline.unwrap());
            if index.index_mag_limit() < 10.0 {
                std::thread::sleep(Duration::from_millis(20));
                return miss();
            }
            Err(crate::Error::TimedOut)
        });
        assert!(matches!(stopped, Err(crate::Error::TimedOut)));
        assert_eq!(deadlines.len(), 2);
        assert!(deadlines[0] - limits.deadline.unwrap() >= Duration::from_millis(20));
        assert!(deadlines[1] - deadlines[0] >= Duration::from_millis(40));
        assert_eq!(
            ladder.limits().deadline.unwrap() - limits.deadline.unwrap(),
            ladder.left_out()
        );
    }

    #[test]
    fn a_cancel_during_a_missed_attempt_builds_no_deeper_index() {
        let catalog = MemoryCatalog::new(Vec::new());
        let cancelled = Arc::new(AtomicBool::new(false));
        let limits = SolveLimits::default().with_cancel(cancelled.clone().into());
        let mut built = 0;
        let stopped = IndexLadder::new(&catalog, None, limits)
            .on_build(|_, _| built += 1)
            .solve(&BlindParams::default(), |_, _, _| {
                cancelled.store(true, Ordering::Relaxed);
                miss()
            });
        assert!(matches!(stopped, Err(crate::Error::Cancelled)));
        assert_eq!(built, 1);
    }

    #[test]
    fn a_kept_index_that_does_not_cover_the_request_is_replaced() {
        let catalog = MemoryCatalog::new(Vec::new());
        let first = BlindParams {
            index_mag_limit: 10.7,
            max_pattern_deg: 1.3,
            ..Default::default()
        };
        let deeper = BlindParams {
            index_mag_limit: 12.7,
            ..first.clone()
        };
        let wider = BlindParams {
            max_pattern_deg: 6.0,
            ..deeper.clone()
        };
        let mut built = 0;
        let mut ladder =
            IndexLadder::new(&catalog, None, SolveLimits::default()).on_build(|_, _| built += 1);
        for params in [&first, &first, &deeper, &wider, &wider] {
            assert!(ladder.solve(params, |_, _, _| miss()).is_err());
            let index = ladder.index().unwrap();
            assert_eq!(index.index_mag_limit(), params.index_mag_limit);
            assert_eq!(
                index.max_pattern_deg() as f32,
                params.max_pattern_deg as f32
            );
        }
        drop(ladder);
        assert_eq!(built, 2 + 3 + 3);
    }
}
