//! Resource limits: refusals before anything loads, budgets, cancellation
//! and loader failures.

use crate::frames::{Field, RGGB, Source, frames, layouts, shifted};
use crate::parity::{Set, bayer, bits, candidate, mixed, mono, region, six};
use seiza_stacking::{
    BatchStackOptions, CancelSignal, DrizzleEvaluation, DrizzleEvaluationPlan, DrizzleOptions,
    DrizzleSource, DrizzleSourceFrame, DrizzleUnsupported, Error, LinearImage, ReferenceRegion,
    RegisteredFrameMapping, estimate_drizzle_evaluation_memory, evaluate_drizzle_candidates,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// An evaluation's outcome, and the frames each loader was asked for, in
/// the order it was asked.
struct Run {
    result: Result<DrizzleEvaluation, Error>,
    registered: Vec<usize>,
    sources: Vec<usize>,
}

/// An evaluation of `set` whose loaders answer through `registered` and
/// `source`.
fn run(
    set: &Set,
    stack: &BatchStackOptions,
    candidates: &[DrizzleOptions],
    regions: &[ReferenceRegion],
    mut registered: impl FnMut(usize) -> Result<LinearImage, Error>,
    mut source: impl FnMut(usize) -> Result<DrizzleSource, Error>,
) -> Run {
    let (mut registered_seen, mut sources_seen) = (Vec::new(), Vec::new());
    let result = evaluate_drizzle_candidates(
        &DrizzleEvaluationPlan {
            frames: &set.descriptions(),
            candidates,
            regions,
            memory_budget_bytes: None,
        },
        stack,
        |index| {
            registered_seen.push(index);
            registered(index)
        },
        |index| {
            sources_seen.push(index);
            source(index)
        },
        |_, _, _| {},
    );
    Run {
        result,
        registered: registered_seen,
        sources: sources_seen,
    }
}

/// `set`'s options with its frames kept in `scratch`, so that a run that
/// stops early can be seen to leave nothing there.
fn in_scratch(set: &Set, scratch: &tempfile::TempDir) -> BatchStackOptions {
    BatchStackOptions {
        scratch_directory: Some(scratch.path().to_path_buf()),
        ..set.stack.clone()
    }
}

fn files_in(scratch: &tempfile::TempDir) -> usize {
    std::fs::read_dir(scratch.path()).unwrap().count()
}

/// The refusal of `plan` under `stack`, from an evaluation whose loaders
/// must not be called, which is also the estimate's refusal.
fn refusal(plan: &DrizzleEvaluationPlan<'_>, stack: &BatchStackOptions) -> Error {
    let refused = evaluate_drizzle_candidates(
        plan,
        stack,
        |index| panic!("registered frame {index} was loaded"),
        |index| panic!("source {index} was loaded"),
        |_, _, _| panic!("progress was reported"),
    )
    .expect_err("the request was served");
    let estimate =
        estimate_drizzle_evaluation_memory(plan, stack).expect_err("the request was estimated");
    assert_eq!(refused.to_string(), estimate.to_string());
    refused
}

/// A mapping as another host would send it, with one field of its readable
/// form set.
fn mapping_with(
    mapping: &RegisteredFrameMapping,
    field: &str,
    value: serde_json::Value,
) -> RegisteredFrameMapping {
    let mut readable = serde_json::to_value(mapping).unwrap();
    readable[field] = value;
    serde_json::from_value(readable).unwrap()
}

#[test]
fn bad_requests_are_refused_before_anything_loads() {
    let set = mono(64, 48);
    let stack = set.stack.clone();
    let descriptions = set.descriptions();
    let candidates = [candidate(2, None)];
    let plan = DrizzleEvaluationPlan {
        frames: &descriptions,
        candidates: &candidates,
        regions: &[],
        memory_budget_bytes: None,
    };
    let stack_refusal =
        |plan: &DrizzleEvaluationPlan<'_>, stack: &BatchStackOptions| match refusal(plan, stack) {
            Error::Stack(message) => message,
            other => panic!("{other:?}"),
        };
    let message = |plan: &DrizzleEvaluationPlan<'_>| stack_refusal(plan, &stack);

    // No frames, and no candidates.
    assert_eq!(
        message(&DrizzleEvaluationPlan {
            frames: &[],
            ..plan
        }),
        "a drizzle evaluation needs at least one frame"
    );
    assert_eq!(
        message(&DrizzleEvaluationPlan {
            candidates: &[],
            ..plan
        }),
        "a drizzle evaluation needs at least one candidate"
    );

    // A scale outside 1 to 4, by the candidate's place in the list.
    for scale in [0, 5, u32::MAX] {
        assert_eq!(
            message(&DrizzleEvaluationPlan {
                candidates: &[candidate(2, Some(0.6)), candidate(scale, None)],
                ..plan
            }),
            "candidate 1: drizzle scale must be 1 to 4"
        );
    }
    // A drop size outside (0, 1].
    for drop in [0.0, 1.5, f32::NAN, -0.5, f32::INFINITY] {
        assert_eq!(
            message(&DrizzleEvaluationPlan {
                candidates: &[
                    candidate(1, None),
                    candidate(2, None),
                    candidate(2, Some(drop))
                ],
                ..plan
            }),
            "candidate 2: drizzle drop shrink must be greater than 0 and at most 1"
        );
    }

    // A region that is empty, that passes an edge, or whose far edge no
    // number holds, by its place in the list.
    for (bad, described) in [
        (region(3, 4, 0, 5), "0x5 at (3, 4)"),
        (region(3, 4, 5, 0), "5x0 at (3, 4)"),
        (region(60, 0, 5, 5), "5x5 at (60, 0)"),
        (region(0, 44, 5, 5), "5x5 at (0, 44)"),
        (region(64, 0, 1, 1), "1x1 at (64, 0)"),
        (region(0, 0, 65, 48), "65x48 at (0, 0)"),
        (
            region(usize::MAX, 0, 2, 2),
            "2x2 at (18446744073709551615, 0)",
        ),
        (
            region(2, 2, 2, usize::MAX),
            "2x18446744073709551615 at (2, 2)",
        ),
    ] {
        assert_eq!(
            message(&DrizzleEvaluationPlan {
                regions: &[region(0, 0, 64, 48), bad],
                ..plan
            }),
            format!("drizzle region 1 ({described}) is empty or outside the 64x48 reference")
        );
    }

    // Mappings of two grids: another size, and other channels.
    let wider = mono(72, 48);
    let colour = mixed(64, 48);
    for (other, grid) in [
        (&wider, "72x48 grid with 1"),
        (&colour, "64x48 grid with 3"),
    ] {
        let mut two = set.descriptions();
        two[2] = other.descriptions()[2];
        assert_eq!(
            message(&DrizzleEvaluationPlan {
                frames: &two,
                ..plan
            }),
            format!("frame 2 maps onto a {grid} channels; frame 0's is 64x48 with 1")
        );
    }

    // A mosaic on a one-channel reference, and a source without a pixel.
    let mut laid_out = set.descriptions();
    laid_out[1].layout = Some(RGGB);
    assert_eq!(
        message(&DrizzleEvaluationPlan {
            frames: &laid_out,
            ..plan
        }),
        "frame 1 has a Bayer layout, which needs a three-channel reference"
    );
    let mut empty = set.descriptions();
    empty[4].width = 0;
    assert_eq!(
        message(&DrizzleEvaluationPlan {
            frames: &empty,
            ..plan
        }),
        "frame 4's source is empty"
    );

    // A mapping for binned frames, and one that places each channel apart:
    // refused by what they are, not by a message.
    let binned = mapping_with(&set.sources[1].mapping, "bin_factor", 2.into());
    assert_eq!(binned.bin_factor(), 2);
    let mut frames = set.descriptions();
    frames[1] = DrizzleSourceFrame {
        mapping: &binned,
        ..frames[1]
    };
    let refused = refusal(
        &DrizzleEvaluationPlan {
            frames: &frames,
            ..plan
        },
        &stack,
    );
    assert!(
        matches!(
            refused,
            Error::DrizzleUnsupported(DrizzleUnsupported::BinnedMapping {
                frame: 1,
                bin_factor: 2
            })
        ),
        "{refused:?}"
    );
    let sited = mapping_with(
        &colour.sources[3].mapping,
        "channel_sites",
        serde_json::json!([[0.25, 0.25], [0.0, 0.0], [-0.25, -0.25]]),
    );
    let colour_descriptions = colour.descriptions();
    let mut frames = colour_descriptions.clone();
    frames[3] = DrizzleSourceFrame {
        mapping: &sited,
        ..frames[3]
    };
    let refused = refusal(
        &DrizzleEvaluationPlan {
            frames: &frames,
            ..plan
        },
        &colour.stack,
    );
    assert!(
        matches!(
            refused,
            Error::DrizzleUnsupported(DrizzleUnsupported::ChannelSites { frame: 3 })
        ),
        "{refused:?}"
    );

    // Integration options that do not fit the frames: weights for another
    // number of frames or of channels, panels for another number of
    // frames, and a rejection that is none.
    let weighted = |weights: Vec<Vec<f32>>| BatchStackOptions {
        frame_weights: Some(weights),
        ..stack.clone()
    };
    assert_eq!(
        stack_refusal(&plan, &weighted(vec![vec![1.0]; 7])),
        "batch stack has 7 frame weights for 8 frames"
    );
    let mut uneven = vec![vec![1.0]; 8];
    uneven[5] = vec![1.0; 3];
    assert_eq!(
        stack_refusal(&plan, &weighted(uneven)),
        "frame 5 has 3 weights for 1 channel(s)"
    );
    assert_eq!(
        stack_refusal(
            &DrizzleEvaluationPlan {
                frames: &colour_descriptions,
                ..plan
            },
            &weighted(vec![vec![1.0]; 8])
        ),
        "frame 0 has 1 weights for 3 channel(s)"
    );
    assert_eq!(
        stack_refusal(&plan, &weighted(vec![vec![0.0]; 8])),
        "batch frame weights must be finite and positive"
    );
    assert_eq!(
        stack_refusal(
            &plan,
            &BatchStackOptions {
                mosaic_panels: Some(vec![0, 1]),
                ..stack.clone()
            }
        ),
        "mosaic_panels must contain one panel ID per registered frame"
    );
    assert_eq!(
        stack_refusal(
            &plan,
            &BatchStackOptions {
                minimum_sigma: 0.0,
                ..stack.clone()
            }
        ),
        "invalid batch rejection options"
    );

    // The request these were made from is served.
    assert!(estimate_drizzle_evaluation_memory(&plan, &stack).is_ok());
    assert_eq!(set.evaluate(&candidates, &[]).candidates.len(), 1);
}

#[test]
fn a_request_over_budget_carries_its_estimate() {
    let set = bayer(96, 80);
    let descriptions = set.descriptions();
    let candidates = six();
    for regions in [vec![], vec![region(10, 12, 30, 20), region(50, 40, 40, 30)]] {
        let plan = |memory_budget_bytes| DrizzleEvaluationPlan {
            frames: &descriptions,
            candidates: &candidates,
            regions: &regions,
            memory_budget_bytes,
        };
        let estimate = estimate_drizzle_evaluation_memory(&plan(None), &set.stack).unwrap();
        assert!(estimate.peak_bytes > estimate.accumulator_bytes);
        // The budget is not the estimate's to apply.
        assert_eq!(
            estimate_drizzle_evaluation_memory(&plan(Some(0)), &set.stack).unwrap(),
            estimate
        );

        for budget in [estimate.peak_bytes - 1, estimate.retained_bytes, 0] {
            let refused = evaluate_drizzle_candidates(
                &plan(Some(budget)),
                &set.stack,
                |index| panic!("registered frame {index} was loaded"),
                |index| panic!("source {index} was loaded"),
                |_, _, _| panic!("progress was reported"),
            )
            .expect_err("a request over its budget was served");
            match refused {
                Error::DrizzleMemoryBudget {
                    estimate: carried,
                    budget_bytes,
                } => {
                    assert_eq!(carried, estimate);
                    assert_eq!(budget_bytes, budget);
                }
                other => panic!("{other:?}"),
            }
        }

        // A budget of exactly the estimate is enough.
        for budget in [estimate.peak_bytes, u64::MAX] {
            let evaluation = evaluate_drizzle_candidates(
                &plan(Some(budget)),
                &set.stack,
                |index| Ok(set.registered[index].clone()),
                |index| Ok(set.sources[index].clone()),
                |_, _, _| {},
            )
            .unwrap();
            assert_eq!(evaluation.memory, estimate);
            assert_eq!(evaluation.candidates.len(), 6);
        }
    }
    // Regions are what make a request fit: the whole grid's six drizzles
    // take more than two regions' do.
    let whole = estimate_drizzle_evaluation_memory(
        &DrizzleEvaluationPlan {
            frames: &descriptions,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        },
        &set.stack,
    )
    .unwrap();
    let part = estimate_drizzle_evaluation_memory(
        &DrizzleEvaluationPlan {
            frames: &descriptions,
            candidates: &candidates,
            regions: &[region(10, 12, 30, 20)],
            memory_budget_bytes: None,
        },
        &set.stack,
    )
    .unwrap();
    assert!(part.accumulator_bytes * 10 < whole.accumulator_bytes);
    assert!(part.retained_bytes < whole.retained_bytes);
}

/// A cancel signal that a test raises, in a stack's options.
fn cancellable(stack: BatchStackOptions) -> (BatchStackOptions, Arc<AtomicBool>) {
    let raised = Arc::new(AtomicBool::new(false));
    let stack = BatchStackOptions {
        cancel: Some(CancelSignal::from(Arc::clone(&raised))),
        ..stack
    };
    (stack, raised)
}

#[test]
fn cancelling_during_the_integration_stops_it() {
    let set = mono(96, 80);
    let regions = [region(0, 0, 96, 80), region(20, 20, 30, 30)];
    for at in [0, 3, 7] {
        let scratch = tempfile::tempdir().unwrap();
        let (stack, raised) = cancellable(in_scratch(&set, &scratch));
        let run = run(
            &set,
            &stack,
            &six(),
            &regions,
            |index| {
                if index == at {
                    raised.store(true, Ordering::SeqCst);
                }
                Ok(set.registered[index].clone())
            },
            |index| Ok(set.sources[index].clone()),
        );
        assert!(matches!(run.result, Err(Error::Cancelled)), "at {at}");
        // The frame being loaded was the last one asked for, and no source
        // was.
        assert_eq!(run.registered, (0..=at).collect::<Vec<_>>());
        assert!(run.sources.is_empty());
        assert_eq!(files_in(&scratch), 0, "at {at}");
    }
}

#[test]
fn cancelling_during_the_drizzle_stops_it() {
    let set = mono(96, 80);
    let regions = [region(0, 0, 96, 80), region(20, 20, 30, 30)];
    // Sources are held four together, and one at a time.
    for band_memory_bytes in [1 << 30, 1] {
        for at in [0, 2, 3, 4, 7] {
            let scratch = tempfile::tempdir().unwrap();
            let (stack, raised) = cancellable(BatchStackOptions {
                band_memory_bytes,
                ..in_scratch(&set, &scratch)
            });
            let run = run(
                &set,
                &stack,
                &six(),
                &regions,
                |index| Ok(set.registered[index].clone()),
                |index| {
                    if index == at {
                        raised.store(true, Ordering::SeqCst);
                    }
                    Ok(set.sources[index].clone())
                },
            );
            assert!(matches!(run.result, Err(Error::Cancelled)), "at {at}");
            assert_eq!(run.registered, (0..8).collect::<Vec<_>>());
            // No source after the one being loaded was asked for.
            assert_eq!(run.sources, (0..=at).collect::<Vec<_>>());
            assert_eq!(files_in(&scratch), 0, "at {at}");
        }
    }
}

#[test]
fn cancelling_before_a_result_is_finished_stops_it() {
    let set = mono(96, 80);
    let regions = [region(0, 0, 96, 80), region(20, 20, 30, 30)];
    let candidates = six();
    // After the last source is loaded the signal is asked once before each
    // of the six candidates' groups takes the last batch, then once before
    // each of the twelve results is finished. Raised at any of those
    // eighteen times, there is no result; it is not asked a nineteenth.
    let (groups, results) = (candidates.len(), candidates.len() * regions.len());
    let complete = set.evaluate(&candidates, &regions);
    for stop in 0..=groups + results {
        let scratch = tempfile::tempdir().unwrap();
        let loaded = Arc::new(AtomicBool::new(false));
        let asked = Arc::new(AtomicUsize::new(0));
        let stack = BatchStackOptions {
            cancel: Some(CancelSignal::new({
                let (loaded, asked) = (Arc::clone(&loaded), Arc::clone(&asked));
                move || {
                    loaded.load(Ordering::SeqCst) && asked.fetch_add(1, Ordering::SeqCst) >= stop
                }
            })),
            ..in_scratch(&set, &scratch)
        };
        let run = run(
            &set,
            &stack,
            &candidates,
            &regions,
            |index| Ok(set.registered[index].clone()),
            |index| {
                if index == 7 {
                    loaded.store(true, Ordering::SeqCst);
                }
                Ok(set.sources[index].clone())
            },
        );
        assert_eq!(run.registered, (0..8).collect::<Vec<_>>());
        assert_eq!(run.sources, (0..8).collect::<Vec<_>>());
        assert_eq!(files_in(&scratch), 0, "stopped at {stop}");
        if stop < groups + results {
            assert!(
                matches!(run.result, Err(Error::Cancelled)),
                "stopped at {stop}"
            );
            // Asked until it said to stop, and not again.
            assert_eq!(asked.load(Ordering::SeqCst), stop + 1);
        } else {
            let evaluation = run.result.unwrap();
            assert_eq!(asked.load(Ordering::SeqCst), groups + results);
            for candidate in 0..candidates.len() {
                for region in 0..regions.len() {
                    let (this, complete) = (
                        evaluation.result(candidate, region).unwrap(),
                        complete.result(candidate, region).unwrap(),
                    );
                    assert!(bits(&this.image.data) == bits(&complete.image.data));
                    assert!(bits(&this.weight.data) == bits(&complete.weight.data));
                }
            }
        }
    }
}

#[test]
fn a_failing_registered_loader_is_reported() {
    let set = mono(96, 80);
    let regions = [region(20, 20, 30, 30)];
    for at in [0, 4, 7] {
        let scratch = tempfile::tempdir().unwrap();
        let stack = in_scratch(&set, &scratch);
        let run = run(
            &set,
            &stack,
            &six(),
            &regions,
            |index| {
                if index == at {
                    return Err(Error::InvalidImage(format!("light {index} cannot be read")));
                }
                Ok(set.registered[index].clone())
            },
            |index| Ok(set.sources[index].clone()),
        );
        // The loader's own error, as it gave it.
        match run.result {
            Err(Error::InvalidImage(message)) => {
                assert_eq!(message, format!("light {at} cannot be read"));
            }
            other => panic!("at {at}: {other:?}"),
        }
        assert_eq!(run.registered, (0..=at).collect::<Vec<_>>());
        assert!(run.sources.is_empty());
        assert_eq!(files_in(&scratch), 0, "at {at}");
    }

    // A registered frame that is not on the reference grid its mapping
    // names is refused by its number, the first included.
    let narrow = mono(95, 80);
    let colour = mixed(96, 80);
    for (at, other, shape) in [
        (0, &narrow, "95x80x1"),
        (5, &narrow, "95x80x1"),
        (7, &colour, "96x80x3"),
    ] {
        let scratch = tempfile::tempdir().unwrap();
        let stack = in_scratch(&set, &scratch);
        let run = run(
            &set,
            &stack,
            &six(),
            &regions,
            |index| {
                let from = if index == at { other } else { &set };
                Ok(from.registered[index].clone())
            },
            |index| Ok(set.sources[index].clone()),
        );
        match run.result {
            Err(Error::Stack(message)) => assert_eq!(
                message,
                format!(
                    "registered frame {at} is {shape}, not the 96x80x1 reference its mapping names"
                )
            ),
            other => panic!("at {at}: {other:?}"),
        }
        assert!(run.sources.is_empty());
        assert_eq!(files_in(&scratch), 0, "at {at}");
    }
}

#[test]
fn a_failing_source_loader_is_reported() {
    let set = bayer(96, 80);
    let regions = [region(20, 20, 30, 30), region(0, 0, 96, 80)];
    for at in [0, 4, 7] {
        let scratch = tempfile::tempdir().unwrap();
        let stack = in_scratch(&set, &scratch);
        let run = run(
            &set,
            &stack,
            &six(),
            &regions,
            |index| Ok(set.registered[index].clone()),
            |index| {
                if index == at {
                    return Err(Error::Calibration(format!("source {index} has no dark")));
                }
                Ok(set.sources[index].clone())
            },
        );
        match run.result {
            Err(Error::Calibration(message)) => {
                assert_eq!(message, format!("source {at} has no dark"));
            }
            other => panic!("at {at}: {other:?}"),
        }
        assert_eq!(run.registered, (0..8).collect::<Vec<_>>());
        assert_eq!(run.sources, (0..=at).collect::<Vec<_>>());
        assert_eq!(files_in(&scratch), 0, "at {at}");
    }

    // A source that is not what its frame was described as is refused by
    // the frame's number: another size, a colour image for a mosaic,
    // another layout or none, a neighbour's mapping.
    let wider = bayer(98, 80);
    let taller = bayer(96, 82);
    let colour = mixed(96, 80);
    let other_layout = {
        let field = Field::of(Source::Bayer(layouts()[5])).sized(96, 80);
        Set::of("another layout", frames(&field, shifted, |_| 1.0))
    };
    // The frame a loader answers wrongly for, and that loader.
    type Unlike<'a> = (usize, Box<dyn Fn(usize) -> DrizzleSource + 'a>);
    let unlike: Vec<Unlike<'_>> = vec![
        (
            0,
            Box::new(|index| DrizzleSource {
                image: wider.sources[index].image.clone(),
                ..set.sources[index].clone()
            }),
        ),
        (
            3,
            Box::new(|index| DrizzleSource {
                image: taller.sources[index].image.clone(),
                ..set.sources[index].clone()
            }),
        ),
        (
            6,
            Box::new(|index| DrizzleSource {
                image: colour.sources[index].image.clone(),
                ..set.sources[index].clone()
            }),
        ),
        (2, Box::new(|index| other_layout.sources[index].clone())),
        (
            7,
            Box::new(|index| DrizzleSource {
                layout: None,
                ..set.sources[index].clone()
            }),
        ),
        (
            5,
            Box::new(|index| DrizzleSource {
                mapping: set.sources[index - 1].mapping.clone(),
                ..set.sources[index].clone()
            }),
        ),
    ];
    assert_eq!(colour.sources[6].image.channels, 3);
    assert_ne!(other_layout.sources[2].layout, set.sources[2].layout);
    for (case, (at, wrong)) in unlike.iter().enumerate() {
        let scratch = tempfile::tempdir().unwrap();
        let stack = in_scratch(&set, &scratch);
        let run = run(
            &set,
            &stack,
            &six(),
            &regions,
            |index| Ok(set.registered[index].clone()),
            |index| {
                Ok(if index == *at {
                    wrong(index)
                } else {
                    set.sources[index].clone()
                })
            },
        );
        match run.result {
            Err(Error::Stack(message)) => assert_eq!(
                message,
                format!("frame {at}'s source does not match its description"),
                "case {case}"
            ),
            other => panic!("case {case}: {other:?}"),
        }
        assert_eq!(run.sources, (0..=*at).collect::<Vec<_>>(), "case {case}");
        assert_eq!(files_in(&scratch), 0, "case {case}");
    }
}
