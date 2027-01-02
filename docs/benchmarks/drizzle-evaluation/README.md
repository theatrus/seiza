# Drizzle evaluation: one integration for several settings

How long `evaluate_drizzle_candidates` takes against calling
`integrate_and_drizzle_registered_frames_banded` once per setting, and how near
a sampled coverage prediction comes to the exact one.
[Drizzle evaluation](../../design/drizzle-evaluation.md) says what the calls do
and gives the figures for a real set.

## Measurement

January 2027. AMD Ryzen 9 7900X (12 cores, 24 threads), 128 GB of memory,
Windows 11, rustc 1.99.1, release build, CPU only. Frames are 3008 x 2008
pixels of made-up noise with a trail across one, read from FITS through
`FitsFrame::open` as the C ABI and Python do, each dithered by up to 15 pixels.
Each run is a process of its own, three to a case, with the files already
cached. Times are seconds, the median with the range. Peak memory is the most
bytes the process had allocated at once, loading included, beyond what it held
before the call.

Six settings: 1x and 2x with drops of 0.6, 0.85 and 1.0. Three regions of
512 x 512: the middle, one off every tile's edge, and a corner.

| Frames | Six single calls | One evaluation, whole grid | One evaluation, regions | Whole, times faster | Regions, times faster | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Mono, 16 frames | 7.59 (7.53–8.07) | 2.81 (2.79–2.85) | 1.20 (1.19–1.22) | 2.7 | 6.3 | 415 / 922 / 387 |
| The same on 8 threads | 10.92 (10.82–10.93) | 5.02 (5.00–5.10) | 1.72 (1.70–2.29) | 2.2 | 6.3 | 415 / 922 / 379 |
| Mono, 4 frames | 2.02 (1.99–2.05) | 0.77 (0.77–0.80) | 0.31 (0.31–0.33) | 2.6 | 6.5 | 398 / 904 / 303 |
| Mono, 16 frames, warped | 7.89 (7.88–8.37) | 3.01 (3.00–3.03) | 1.30 (1.28–1.31) | 2.6 | 6.1 | 415 / 922 / 387 |
| RGGB, 16 frames | 15.69 (15.67–16.54) | 4.02 (3.99–4.04) | 2.57 (2.57–2.59) | 3.9 | 6.1 | 1083 / 2604 / 800 |

The single calls read every registered frame and every source six times. An
evaluation reads each once.

### Where the gain goes

| 16 mono frames, whole grid | Single calls | One evaluation | Times faster | Peak MiB |
|---|---:|---:|---:|---:|
| One setting, 2x | 1.25 (1.25–1.27) | 1.27 (1.25–1.31) | 1.0 | 415 / 415 |
| Three settings, 4x | 4.52 (4.35–4.64) | 2.49 (2.39–2.53) | 1.8 | 968 / 2442 |

One setting alone gains nothing. At 4x the drizzle is most of the work, and
each setting still does its own. Holding every setting's result at once is the
price of the single pass: memory grows with settings and area, where single
calls free each result before the next.

| Six settings, 16 mono frames, three regions of | Seconds | Of which drizzle | Peak MiB |
|---|---:|---:|---:|
| 256 x 256 | 1.02 (1.01–1.02) | 0.11 | 387 |
| 512 x 512 | 1.20 (1.19–1.22) | 0.27 | 387 |
| 1024 x 1024 | 1.86 (1.83–1.87) | 0.90 | 590 |
| Whole grid | 2.81 (2.79–2.85) | 1.83 | 922 |

Integrating the whole grid and reading the files take about 0.95 s of each, so
regions smaller than 512 save little more.

## Sampled against exact coverage

`analyze_drizzle_geometry` over the whole grid for six settings (1x with drops
0.6 and 1.0; 2x with 0.6, 0.85 and 1.0; 3x with 0.3, which leaves holes on
purpose), exactly and from a sample of tiles. The misses are the largest over
all settings and channels. The stated error is the largest the sample gives.

| Frames | Seconds: exact / 64 / 256 tiles | Largest hole fraction | Its miss at 64 (stated error) | At 256 | Median / decile off at 64, % | At 256, % |
|---|---:|---:|---:|---:|---:|---:|
| whole-pixel shifts, 8 | 1.25 / 0.19 / 0.33 | 0.8889 | 0.0001 (± 0.015) | 0.0004 (± 0.004) | 0.0 / 0.0 | 0.0 / 0.0 |
| half-pixel grid, 8 | 1.48 / 0.18 / 0.35 | 0.0023 | 0.0000 (± 0.015) | 0.0000 (± 0.004) | 0.0 / 0.0 | 0.0 / 0.0 |
| random dithers, 4 | 1.08 / 0.12 / 0.23 | 0.0024 | 0.0002 (± 0.015) | 0.0001 (± 0.004) | 0.0 / 0.0 | 0.0 / 0.0 |
| random dithers, 8 | 1.49 / 0.09 / 0.31 | 0.0020 | 0.0002 (± 0.015) | 0.0001 (± 0.004) | 0.0 / 0.0 | 0.0 / 0.0 |
| random dithers, 24 | 3.10 / 0.17 / 0.51 | 0.0000 | 0.0000 (± 0.015) | 0.0000 (± 0.004) | 0.0 / 0.0 | 0.0 / 0.0 |
| random dithers, turned, 4 | 1.06 / 0.16 / 0.36 | 0.1270 | 0.0076 (± 0.015) | 0.0094 (± 0.006) | 3.4 / 2.2 | 0.9 / 0.8 |
| random dithers, turned, 8 | 1.51 / 0.13 / 0.43 | 0.0290 | 0.0038 (± 0.015) | 0.0032 (± 0.004) | 0.8 / 7.7 | 1.0 / 3.2 |
| random dithers, bent, 8 | 1.58 / 0.24 / 0.53 | 0.0108 | 0.0048 (± 0.015) | 0.0008 (± 0.004) | 3.1 / 2.7 | 1.5 / 3.0 |
| Bayer, even whole shifts, 16 | 1.82 / 0.25 / 0.51 | 0.9722 | 0.0001 (± 0.015) | 0.0002 (± 0.004) | 0.0 / 0.0 | 0.0 / 0.0 |
| Bayer, random dithers, 16 | 3.27 / 0.27 / 1.01 | 0.1426 | 0.0007 (± 0.015) | 0.0004 (± 0.004) | 0.0 / 0.0 | 0.0 / 0.0 |
| mosaic, turned, 60 | 17.76 / 0.73 / 2.73 | 0.0000 | 0.0000 (± 0.011) | 0.0000 (± 0.003) | 6.0 / 16.2 | 3.9 / 6.5 |

No hole fraction missed by more than three of its own stated errors, at 16, 64,
256 or 1,024 tiles. Shifts alone repeat one pattern over the field, so any
sample is as good as the whole. Frames turned against each other beat across
it, and there the median and decile need 256 tiles or more. Exact analysis
held 650 to 1,480 MiB and the 256-tile sample 48 to 102.

The mosaic's sixty panels lie up to a fifth of the field from its middle and
are turned over thirty degrees, so that some frame's edge crosses most tiles.
Those are sampled as a group of their own. Coverage varies across such a field
by more than a sampled weight shows: with 1,024 tiles its median was 0.8% off
and its decile 3.2%.

## What this does not show

- Times with the files not cached, on other machines, or on a GPU.
- Any image quality: the frames are noise. See the
  [real set](../../design/drizzle-evaluation.md#on-a-real-set).
- Anything about PixInsight.

## Output checks

Each result equals the single call's or its crop, bit for bit, in the tests
(`cargo test -p seiza-stacking --test drizzle_evaluation`), and on the real
set by hash.

## Reproduction

```sh
cargo build --release -p seiza-stacking --example drizzle_evaluation_benchmark
python docs/benchmarks/drizzle-evaluation/measure.py SCRATCH OUTPUT
```

It takes about five minutes and 3 GB of scratch space. The records behind the
tables are [`records/runs.jsonl`](records/runs.jsonl) and
[`records/coverage.jsonl`](records/coverage.jsonl).
