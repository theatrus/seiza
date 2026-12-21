# Regional Gaia DR4 science catalogs

Build Seiza with `cargo build -p seiza-cli`, then generate a regional pilot
catalog from a small Gaia DR4 cone. The script pins GaiaXPy so repeated
builds use the same external XP calibration.

```sh
uv run scripts/build-gaia-dr4-pilot.py --seiza target/debug/seiza \
  --output target/gaia-dr4-pilot/high-latitude --ra 192.86 --dec 27.13 \
  --radius-deg 0.075

target/debug/seiza catalog gaia-dr4 \
  --data target/gaia-dr4-pilot/high-latitude/gaia-dr4.bin \
  --ra 192.86 --dec 27.13 --radius-deg 0.05 --max-mag 20
```

The pilot gets the complete regional source list and GSP-Phot distances
from ESA TAP. It finds the associated XP Parquet partitions by source ID
and reads only row groups and columns that can contribute. Each completed
file leaves a small checkpoint containing the matching rows. Repeat the
same command to resume using the existing directory. GaiaXPy externally
calibrates the mean XP spectra onto a 330–1050 nm grid in 10 nm steps.
Missing XP samples and missing measurements are preserved. Positions are
at the DR4 reference epoch J2017.5. The data come from ESA's Gaia mission
and were processed by the Gaia Data Processing and Analysis Consortium.
[ESA bulk repository][bulk] ·
[GaiaXPy][gaiaxpy] · [Gaia data license][license]

The file describes its sky and magnitude coverage. Cone queries crossing the
catalog's boundary return an error. For image workflows, build a cone that
contains the image corners with some margin. Pass the file to
`color-calibrate --gaia-catalog` or to
`parallax-video --star-distances` with `--gaia-max-mag 20`. Color
calibration uses available XP spectra when run with filter and sensor
curves. By default the DR4 color fit stops three magnitudes above the
catalog limit, capped at G = 20, so that cataloged neighbors can disqualify
blends. `--calibrator-max-g` overrides the fit limit. Stars still need
sufficient image signal and isolation. Parallax scenes use published
GSP-Phot distances where available.

## Local inputs for index generation

Pull the source table, GSP-Phot distance intervals, and XP availability
flags to G = 13. This command starts with the 48 order-1 nested HEALPix
partitions encoded in Gaia source IDs. It subdivides requests expected to
exceed 75,000 rows or detected as truncated. An ESA TAP count on the DR4
release returned 7,296,148 main-catalog sources at G ≤ 13.

```sh
python3 scripts/pull-gaia-dr4-sources.py \
  --output target/gaia-dr4-all-sky --order 1 --all-sky --workers 2
```

For a targeted pull, use `--pixels` with explicit nested pixel numbers.
Each completed partition has `science.csv` and a `science.json` manifest.
The manifest records the release, reference epoch, magnitude cutoff,
half-open source-ID range, row counts, and SHA-256. Repeating the command
checks and reuses completed files. The index builder uses the measured
RA and declination to place rows in the Seiza sky grid.
[ESA bulk repository][bulk]

To add mean XP spectra to a downloaded partition, pull the continuous
coefficients for the sources flagged by Gaia and calibrate them with the
same GaiaXPy settings as the regional pilot.

```sh
python3 scripts/pull-gaia-dr4-sources.py \
  --output target/gaia-dr4-xp-pilot --order 6 --pixels 463
uv run scripts/pull-gaia-dr4-xp.py \
  target/gaia-dr4-xp-pilot/g13/order-6/pixel-00000463
```

The XP output is `xp.jsonl` with flux samples and their errors keyed by
`source_id`, plus an `xp.json` manifest paired to the science file by
SHA-256. The sample partition contained 123 sources and all 122
advertised mean spectra were downloaded and calibrated. The resulting
XP file was 424 KB from 157 MB of archive range reads.
[Gaia DR4 XP data model][xp-data-model]

## Pilot benchmarks

ESA archive measurements on December 7, 2026, using four workers per field.
Transfer is the XP range payload, excluding the shared inventory and HTTP
headers. Wall times include waiting for the first CLI build.
The source count and XP count matched in each tested cone.

| Field (ICRS) | Radius | Sources | Sources at G = 19–20 | XP transfer | Wall time | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Galactic plane (266.40°, −28.90°) | 0.015° | 36 | 7 | 139 MB | 52 s | 0.83 GiB |
| High latitude (192.86°, +27.13°) | 0.075° | 24 | 8 | 158 MB | 52 s | 0.83 GiB |
| RA wrap (0°, 0°) | 0.035° | 8 | 3 | 527 MB | 56 s | 1.01 GiB |

ESA's size inventories total approximately 581 GB for `GaiaSource`,
295 GB for `ApXp`, and 20.98 TB for `XpContinuousMeanSpectrum`. A separate
metadata sample of one file per field put the selected astrometry and
photometry columns at about 22% of the complete source files. The XP columns
used to calibrate flux and its errors account for over 99% of the sampled XP
files. The sample measures the cost of reading selected columns. The G = 20
selection can further exclude some rows or row groups. The regional
transfer-per-source rate depends heavily on cone geometry and file selection.

The three built catalogs use roughly 841 bytes per selected source in
populated tiles, including its sampled spectrum and errors. At one billion
similar sources that is about 841 GB of payload before indexing and
staging. Lossless Zstandard compression at level 3 reduced the trial tiles
to about 85% of their original size. An all-sky run needs a compact production layout and a way to merge
coverage across shards. Independently scaled signed 16-bit XP flux and
error samples take 300 bytes per spectrum. A trial on the 68 pilot spectra
changed fluxes integrated over three rectangular visible bands by at most
0.072%. A production format needs validation against the instrument
passbands and fainter, lower-signal spectra.

For the bulk stage, process the source, distance, and
XP partitions near the archive where possible and stage one region at a
time. The regional TAP query is capped at 10,000 sources and intended for
pilot work and archive comparisons.

## Comparing magnitude limits

The all-sky G≤13 inputs feed the standard bundle builder. Recover
`science.csv` from each `science.csv.zst` beside its `science.json`. An
optional verified XP partition supplies spectra for its available stars.

```sh
seiza build-data gaia-dr4-bundle --input path/to/g13 \
  --hipparcos path/to/hipparcos.csv --xp path/to/xp-partition \
  --output path/to/new-bundle
```

Raw inputs are archived under `s3://downloads-seiza-fyi/raw/gaia-dr4/`
and `barium:/oldcesium/gaia-archive/gaia-dr4/`. The G13 build pairs the
blind index and proper-motion file with the solver tiles and keeps the
original Hipparcos distance fallback alongside DR4 GSP-Phot distances.
See [hosted catalog bundles](catalog-bundles.md) for release selection.

Use the same cone at every depth. Start at G = 13 to compare DR4 with the
current DR3 XP workflow. Extend to G = 15, 17, 19, and 20, passing each
completed build to the next one with `--extend-from`. The builder verifies
the earlier source records against the deeper query and reuses their XP
results, including confirmed gaps. Each build remains independently
queryable, with its own magnitude limit in the header.

```sh
root=target/gaia-dr4-depth
previous=
for depth in 13 15 17 19 20; do
  output="$root/pleiades/g$depth"
  options=()
  if [[ -n "$previous" ]]; then
    options=(--extend-from "$previous")
  fi
  uv run scripts/build-gaia-dr4-pilot.py --seiza target/debug/seiza \
    --output "$output" --ra 56.75 --dec 24.12 --radius-deg 0.36 \
    --max-mag "$depth" "${options[@]}"
  target/debug/seiza catalog validate --data "$output/gaia-dr4.bin"
  previous=$output
done
python3 scripts/compare-gaia-dr4-depth.py "$root" --seiza target/debug/seiza
```

The G = 13 baseline covers the Pleiades (56.75°, +24.12°, radius 0.36°),
a field near the Galactic center (266.40°, −28.90°, radius 0.12°), and a
cone across RA = 0 (radius 0.35°). It contains 132 stars, 129 with XP. The
three missing Pleiades spectra also have no entry in ESA's DR4 XP summary.
Gaia's cross-match yielded 128 unambiguous DR3 counterparts in the three
fields. [DR3 cross-match][cross-match]

| DR4 minus DR3 | Pairs | Median | 95th percentile absolute difference |
| --- | ---: | ---: | ---: |
| G | 128 | +0.0179 mag | 0.0414 mag |
| BP − RP | 125 | +0.0063 mag | 0.0210 mag |
| Parallax | 116 | −0.0390 mas | 0.2379 mas |
| XP red minus green | 103 | +0.0192 mag | 0.0750 mag |
| XP blue minus green | 103 | +0.0035 mag | 0.0323 mag |

The XP comparison integrates GAVO's sampled DR3 spectra and GaiaXPy's
sampled DR4 spectra over rectangular 400–500, 500–600, and 600–700 nm
bands. The distance comparison pairs DR4 GSP-Phot estimates with
Bailer-Jones geometric distances from DR3. Comparing image calibration
gains calls for the same solved RGB exposure and instrument passbands at
each depth.

All 15 regional files validated, and every deeper file returned exactly the
same source records and spectra for the earlier stars.

| Added magnitude band | Cumulative sources | Added sources | Added with XP | Field median XP signal-to-noise at 550 nm | Field median parallax error |
| --- | ---: | ---: | ---: | ---: | ---: |
| G ≤ 13 | 132 | 132 | 129 | 118–149 | 0.009–0.010 mas |
| 13 < G ≤ 15 | 452 | 320 | 312 | 47–74 | 0.016–0.018 mas |
| 15 < G ≤ 17 | 1,371 | 919 | 912 | 17–21 | 0.039–0.043 mas |
| 17 < G ≤ 19 | 3,697 | 2,326 | 2,262 | 5.3–7.1 | 0.110–0.121 mas |
| 19 < G ≤ 20 | 5,562 | 1,865 | 1,814 | 1.5–2.2 | 0.264–0.299 mas |

The proposed signed 16-bit flux packing was tested on the same three bands.
The largest field-level 95th percentile color change was 0.00124 mag, in
the faintest layer. The worst individual change was 0.071 mag at G = 18.85
in the Galactic-plane field, where the mean blue-band flux was about
0.006% of the peak sample in the spectrum. Every band with positive
integrated flux that contributed to these colors stayed positive after
packing.

The depth ladder transferred 6.13 GB of XP ranges. Some Parquet row groups
contributed to multiple layers. A production ingest can generate several
depths in one pass over those groups after the regional checks.

## Published G13 and regional G17

The all-sky G ≤ 13 bundle has 7,296,148 Gaia sources. There are 6,827,459
published parallaxes and 7,254,795 GSP-Phot distance estimates in the raw
rows. The runtime bundle includes 117,955 Hipparcos stars and 122 sampled
XP spectra. Gaia advertises XP for 7,263,141 of the Gaia sources. The five
new Gaia files total 1.64 GB uncompressed or 1.42 GB over zstd transfers.
The [v6 manifest](https://downloads.seiza.fyi/data/v6/manifest.json) lists
them as its `g13` product. Seiza 0.70 and 0.71 read them from the
[v5 manifest](https://downloads.seiza.fyi/data/v5/manifest.json).

The G ≤ 17 source pull is complete for nested HEALPix order-3 pixels 7, 304,
and 450. The 60 raw shards contain 1,696,799 sources in 398 MB of CSV and
are mirrored on S3 and Barium. All 37,676 G ≤ 13 rows in those pixels
matched the all-sky pull field for field. The deeper pull added 207,267
sources at 13 < G ≤ 15, 416,203 at 15 < G ≤ 16, and 1,035,653 at
16 < G ≤ 17. Gaia advertises XP for 1,668,644 sources across these pixels.

On a synthetic Pleiades exposure rendered from DR4 sources, both solvers
recovered the field center and 3.5 arcsec/pixel image scale. The photometric
and spectrophotometric calibrations each measured 39 stars. The spectral
fit used 15 measured XP spectra. This exercises the runtime catalog paths.

### G17 runtime shards and all-sky sizing

Use `--cell ORDER/PIXEL` to build an independently usable bundle for one
complete NESTED source-ID cell. The raw child ranges must cover the cell
exactly. Keep the five generated files together in their own directory.
The optional `--xp` inputs must contain spectra belonging to this cell.

```sh
seiza build-data gaia-dr4-bundle --input path/to/g17 --cell 3/304 \
  --hipparcos path/to/hipparcos.csv --xp path/to/304-xp \
  --output path/to/new-pixel-304
```

| Order-3 pixel | Gaia sources | Stored XP | Blind patterns | Installed MB | zstd archive MB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 83,007 | 720 | 38,820 | 16.84 | 13.15 |
| 304 | 32,090 | 62 | 20,333 | 8.48 | 6.29 |
| 450 | 1,581,702 | 497 | 67,494 | 220.52 | 184.41 |

The three bundles use 245.84 MB installed or 203.84 MB in aggregate for
zstd level-3 tar archives (decimal units). Each includes the full Hipparcos
fallback. The science file uses `SEIZAG42` with the HEALPix cell in its
header. The cone query checks both the faint limit and the pixel footprint.
Its conservative overlap test can also reject cones very near an edge.
Use the all-sky G13 bundle for fields spanning shards. Older Seiza builds
can continue to read the G13 science file in the `SEIZAG41` format.

ESA TAP returned 156,473,001 rows for
`SELECT COUNT(*) FROM gaiadr4.gaia_source WHERE phot_g_mean_mag <= 17`.
The local file sizes imply about 16–17 GB of science rows with sparse XP,
2.2 GB of solver positions and motions, and 2.0 GB of distances in a single
all-sky bundle. Allow roughly 1–3 GB for blind patterns, based on the
measured pattern densities; the actual pattern count requires the complete
build. Budget **22–25 GB installed** for the core. Packaging 768 standalone
tiles would repeat their fixed headers and Hipparcos fallback. The measured
raw inputs scale to roughly 37 GB of CSV or 17 GB with zstd.
[ESA TAP service](https://gea.esac.esa.int/tap-server/tap)

On two synthetic fields at (0°, +4.7802°), we projected the raw G17
positions to the image plane, applied a deterministic 0.08-pixel centroid
perturbation, and supplied identical detections to each solver. Both
hinted and blind solves recovered the 0.85° field with 53 G13 matches
(0.233 arcsec RMS) or 459 G17 matches (0.238 arcsec RMS). The 0.23° field
contained 28 detections and only three G≤13 stars. The G13 hinted solve
failed and the blind solve reached its 12-second limit. Both G17 solves
recovered all 28 matches at 0.127 arcsec RMS. The existing blind pattern
tiers use anchors down to G16; the reference positions used to verify and
fit the solution extend to G17.

On the same 300-second M45 exposure from 2024-12-03, the CLI detected 200
stars. The hinted G13 solve matched 165 at 6.716 arcsec RMS; the regional
G17 solve matched 161 at 6.468 arcsec RMS. Their fitted centers agreed to
0.23 arcsec and both recovered a scale of 4.469 arcsec/pixel. This wide
field extends beyond pixel 7.

### Compact G17 distribution

The compact reader accepts earlier Gaia catalogs. The G17 core contains
the native `SEIZAST2` positions, `SEIZAPM1` motions, `SEIZADI1` distances
(including Hipparcos), `SEIZABI2` blind quads and `SEIZAG43` science
columns. Science preserves the native numeric precision and missing values.
Each sky tile has independent zstd blocks of up to 65,536 rows. Queries
read only intersecting tiles. Each block groups like-significance bytes
within a measurement column. Generation spools compressed blocks to disk
so it can process the all-sky source rows one partition at a time.

The [published regional manifest](https://downloads.seiza.fyi/data/v6/regions/2026-12-08/manifest.json)
lists the five core file hashes, a zstd tar archive and an optional XP pack
for each completed pilot. Resolve each artifact key relative to the manifest
directory. Extract a core into its own directory. For spectra, place the
listed XP file at its `install_path` beside `gaia-dr4.bin`. Each pack holds
source IDs, flux and error on the original 73-wavelength grid, with separate
signed 16-bit samples and float32 scales every 16 wavelengths. Missing samples
have a reserved code. These first packs contain the 1,279 measured pilot
spectra (720, 62 and 497 in pixels 7, 304 and 450). A source with unavailable
or uninstalled XP still has its published photometry and astrometry.

The three compact cores total 185.21 MB installed or 165.09 MB as downloads,
plus 0.435 MB of optional XP. Decoded science columns agreed with the
previous files on 993 queried stars. All 126,647 blind patterns and their
bucket assignments agreed exactly. Checking quantized flux in four
7-nm Gaussian passbands at 486.13, 500.7, 656.28 and 672.4 nm gave a
0.00201% 95th-percentile change and a 0.01276% maximum over 4,885 sums
with S/N above five. This checks quantization on the existing 10-nm grid.

Select the published all-sky science bundle at `/data/v6/manifest.json`
with `seiza setup --preset gaia-dr4-g17`, `download-data prebuilt
--gaia-release dr4-g17`, Python `fetch_catalogs(gaia_release="dr4-g17")`,
or C setup preset 6. Use the selected directory as `--data` or
`SEIZA_CATALOG_DIR` when solving. The G13 bundle in the same manifest
remains the default.
Raw partitions are archived incrementally at
`s3://downloads-seiza-fyi/raw/gaia-dr4/g17/` and
`barium:/oldcesium/gaia-archive/gaia-dr4/g17/`. Full-precision XP pilot
inputs are in the sibling `g17-xp-pilots/` archive.

For acquisition, use `pull-gaia-dr4-sources.py --order 3 --all-sky
--max-mag 17` with an output directory and run `archive-gaia-dr4-sources.py`
on its `g17` subdirectory. `publish-gaia-dr4-g17.py allsky` waits for
continuous full-sky source-ID coverage, matching mirrored partitions, and
the independently counted 156,473,001 rows. It builds and validates the
compact bundle, verifies uploaded SHA-256 hashes, reconstructs the G17
blind index from the G13 upgrade, then publishes the versioned manifest and
the initial v6 pointer. The upgrade metadata sits beside the revision manifest.
Apply the upgrade with `python3 scripts/gaia-dr4-blind-delta.py apply
blind-gaia13.idx upgrade.delta.zst blind-gaia17.idx`. Both the base and
reconstructed target hashes are checked. An optional XP pack can also be
generated independently from validated spectrum partitions with
`seiza build-data gaia-dr4-xp-pack --pixel PIXEL --xp INPUT --output OUTPUT`.

### Compact-format trials on the three G17 shards

The following trials use the same 1,696,799 source records and 126,647
blind patterns as the runtime shards. Sizes use decimal MB. These are
candidate formats; the distributed G13 reader and G17 solver files above
use the established layouts.

| Data | Existing size | Trial size | Method and verification |
| --- | ---: | ---: | --- |
| Blind indexes | 7.58 MB | 6.70 MB | Use five bytes for the five descriptor bins and infer the identity candidate array from storage order. The reconstructed files matched byte for byte. |
| Blind indexes | 7.58 MB | 6.06 MB | Store checkpoints every 128 keys, unsigned variable-length key differences and bucket counts. Verified every key and bucket offset. All 44 geometry bytes per quad are preserved. Lookup timings follow below. |
| Science files | 184.67 MB | 163.31 MB | Use a sparse tile directory and independent zstd frames for populated tiles. Every decompressed postcard tile matched byte for byte, including XP. |
| Source measurements | 1,696,799 rows | 129.00 MB | Store all source columns in 4,096-row Parquet groups in their 60 archive partitions, delta-encode source IDs, byte-shuffle floating-point columns, and apply zstd level 3. Every decoded column matched its input at native precision, including nulls. This trial excludes XP payloads and the runtime cone index. |

On pixel 450, a standalone warm-cache lookup microbenchmark used 1.2
million alternating stored-key and adjacent-key probes per run. Median
times over five runs were 157 ns for the existing 8-byte key, 163 ns for
the fixed 5-byte key, and 689 ns for 128-key delta blocks. All returned
identical bucket starts. Prefer fixed keys for random lookups pending an
end-to-end solve benchmark.

A separate opportunity is to reuse G13 data in an optional G17 upgrade.
Rebuilding the blind index with G13 and G17 cutoffs on the *same three
footprints* gave 57,095 byte-identical shared quads (45.1% of the G17
index), 69,552 G17-only quads and 53 G13-only quads. A base-plus-delta
format needs to supersede those 53 to reproduce a fresh G17 index exactly.
An all-sky base and a regional rebuild differ at shard boundaries; sky
shards need neighboring stars when building patterns that cross an edge.

For a single all-sky core, the columnar trial implies roughly 12 GB for the
science columns, plus solver positions, motions, distance data, and blind
patterns. The existing position, magnitude and motion payloads already
take 14 bytes per star combined. A shared all-sky blind index and a single
Hipparcos fallback would avoid repeating the same overhead per sky shard.
Design an indexed reader and benchmark cold and repeated cone lookups
before adopting the columnar layout.

The 62 filled XP spectra in pixel 304 added exactly 732 bytes each to the
native science file. Scaling the observed regional XP availability of 98.34%
to the all-sky G17 count implies about 113 GB of additional sampled spectra.
The all-sky XP fraction is an estimate. Changing the representation to
signed 16-bit samples, with independent float32 scales for flux and error
every 16 wavelengths and a reserved missing-sample code, takes 332 bytes,
or about 51 GB at the same fraction. This preserves negative flux samples.
Across 1,279 stored spectra, 3,807 rectangular band sums covering
400–500, 500–600 and 600–700 nm had complete samples and integrated S/N
above five using independent sample errors. The 95th-percentile absolute
flux change was 0.00075%, the largest 0.00926%, and the largest change in
quadrature uncertainty was 0.01105%. A single scale over the whole
spectrum saved another 32 bytes but raised the worst flux change to 0.53%.
Actual filter, sensor, and narrowband integrations still need validation.

### Color fits on real images

We ran both catalogs on the same solved linear RGB stacks, with a five-pixel
aperture, G ≤ 12 calibrators and a minimum of four stars per fit. This explicit
depth leaves one magnitude of neighbor coverage in the DR4 G13 bundle. The
default leaves three. The M45 stack is broadband. The sparser M101 stack was
taken with an L-eXtreme filter, so the two images exercise different responses.

| Field | Catalog | Measured stars | Red / blue gain (green = 1) | Held-out median absolute residual, R/G and B/G (mag) |
| --- | --- | ---: | --- | --- |
| M45 | DR3 | 733 | 1.5740 / 1.3115 | 0.02859 / 0.03010 |
| M45 | DR4 | 977 | 1.5785 / 1.3132 | 0.02883 / 0.03114 |
| M101 | DR3 | 140 | 1.3182 / 1.5048 | 0.02477 / 0.03117 |
| M101 | DR4 | 157 | 1.3203 / 1.5049 | 0.02564 / 0.03117 |

Gains come from each normal calibration. For the residual comparison we paired
unique measured centroids within one pixel, restricted both catalog colors to
the fit range, and held out every fifth pair in sky-image order. The common
unweighted color-line fit held out 129 of 644 pairs in M45 and 26 of 130 in
M101. DR4 added usable measurements in both fields. The held-out residuals
differed by at most 0.0011 mag, with no consistent decrease.
[Reproduce the comparison](../../seiza-py/examples/compare_gaia_color.py)

### Apertures, check stars and transparency

Five pinned 20-second Seestar exposures in the V1337 Cas field solved with
51–272 matches. We measured three-pixel apertures on the half-resolution green
plane, transformed to Johnson V with AAVSO standards and DR4 BP−RP, and
reserved AAVSO 000-BLT-667 as a check star. The four measurable check residuals
were +0.045, +0.126, +0.389 and +0.462 mag. Six or seven comparisons survived
per frame. Two DR4 sources lay inside the two-arcsecond target match radius,
so the routine excluded the target on every frame. These data do not establish
an individual V1337 Cas light curve or precision absolute V magnitudes.
[Pinned exposures](../../seiza-py/examples/v1337-cas-v1.json) · [AAVSO comparison sequence](https://apps.aavso.org/vsp/api/chart/X43488DJR/) · [V1337 Cas coordinates](https://var.astro.cz/en/Stars/11027)

For the two exposures 21 seconds apart, the catalog zero points gave a count-rate
ratio of 0.793 ± 0.178 at BP−RP = 1. This is a diagnostic of total throughput
under fixed camera settings. The uncertainty and check-star residuals do not
support attributing this change to the atmosphere. A controlled two-panel test
recovers an injected ratio of 0.600 at different exposure times with independent
standards and rejects a saturated measurement, overlapping apertures, and a
photometric outlier. The caller chooses whether to apply a scale.

[bulk]: https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_archive/sec_cu9arch_changes_compared_with_previous_version/ssec_cu9arch_bulk_download.html
[cross-match]: https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_cross_match/ssec_dm_dr3_neighbourhood.html
[gaiaxpy]: https://gaia-dpci.github.io/GaiaXPy-website/
[license]: https://www.cosmos.esa.int/web/gaia-users/license
[xp-data-model]: https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_xp_continuous_mean_spectrum.html


## The DR4 catalog inventory and solver depth

The [DR4 v6 manifest](https://downloads.seiza.fyi/data/v6/manifest.json) lists the installed files and zstd transports by size and SHA-256. Its `products` entries associate filenames with a purpose, magnitude limit, source or spectrum count, and NESTED order-3 pixel where applicable. The inventory also lists the G13 bundle and links the regional pilot archives and G13 blind-index upgrade. DR3 uses its existing v4 manifest.

| CLI setup preset | Blind pattern stars | Verification catalog | Science |
| --- | --- | --- | --- |
| `gaia-dr4-solver` (interactive default) | Through G16 | DR4 G17 | Optional |
| `gaia-dr4-g17` | Through G16 | DR4 G17 | All-sky G17 |
| `gaia-dr4-solver-g20` (when published) | Through G16 | DR4 G20 | Optional by region |
| `blind-deep-gaia20` | Through G16 | DR3 G20 | Optional |

Both DR4 solver presets use the same `blind-gaia17.idx`. The file header records its G17 input catalog. The faintest pattern tier caps its members at G16. Descriptor keys are sorted, and all quads belonging to a key occupy a contiguous run in the mapped pattern array. Full validation recomputes the descriptor of each stored quad and checks its bucket. The G20 extension adds fainter verification stars at epoch J2017.5. It reuses the G17 star coordinates, quantization and blind index.

For an optional product, pass its filename to `seiza download-data prebuilt --gaia-release dr4-g17 --file NAME --output DIRECTORY`, or to Python `fetch_catalogs(NAME)`. Install XP in the directory containing the DR4 science file. Its filename includes the NESTED pixel, for example `gaia-dr4-xp-pixel-00000168.bin`. A standalone regional science file such as `gaia-dr4-g20-science-pixel-00000168.bin` can be passed directly to a catalog query. Optional files are outside the standard download.

To maintain the G20 tier, pull `scripts/pull-gaia-dr4-sources.py --solver-extension --max-mag 20 --all-sky --output ROOT` and mirror its finalized solver partitions with `archive-gaia-dr4-sources.py --product solver`. The supervised `build-gaia-dr4-deep-solver.py` packs complete cells, merges their magnitude-sorted tiles with the verified G17 base, checks ESA's independent all-sky count, and adds the G20 verifier to v6. Build optional regional science from full science partitions with `build-data gaia-dr4-bundle --compact --cell 3/PIXEL` and a G20 source input. The raw archives on S3 and Barium use separate `g20-solver-extension/`, `g20-science/` and `g17-xp/` prefixes under `gaia-dr4/`.

### Northern G20 science and on-demand XP

The G20 solver downloads the 400 order-3 NESTED cells with positive-area coverage north of declination 0° first. This includes the 32 equator-crossing cells. It then continues through the remaining 368 cells. The northern science worker follows completed solver cells with one download worker. Each published science file includes all G≤20 source rows in its full cell, with the available astrometry, G/BP/RP measurements, uncertainties and GSP-Phot distances. Each row can be queried offline, including sources without XP.

To build a science file alone, use `build-data gaia-dr4-bundle --compact --science-only --cell 3/PIXEL --input G20_RAW --output DIRECTORY`. The publisher archives the input partitions on S3 and Barium and updates the existing v6 inventory. The shared G17 blind index and optional G20 verification catalog serve solving across science regions.

For spectra, add `--fetch-xp` to `seiza catalog gaia-dr4` or pass
`fetch_xp=True` to Python's `gaia_dr4_catalog_cone`. Rust hosts enable
`live-xp` and call `GaiaDr4Catalog::cone_search_with_xp`. The lookup uses
locally installed spectra and the per-source cache, then downloads Seiza's
published v6 XP packs for the remaining sources, then queries ESA for IDs
still missing. The science catalog supplies the rows and magnitudes.
Sources without available spectra keep their science rows. The default
cone search reads local data. A Rust host can use an offline catalog manager
for a cache-only lookup.


### Southern science and XP reference colors

The regional science worker accepts `--hemisphere southern` and publishes complete cells from the equator toward the south pole. It uses the same v6 inventory and verifies each raw archive on S3 and Barium. Each region can gain an independently downloadable XP pack after its science data are ready.

For a camera-independent stellar reference, `seiza_compose::spectral::gaia_dr4_xp_color` integrates the Gaia DR4 XP energy spectrum against the CIE 1931 2° observer over 380–780 nm. The result is XYZ on the input flux scale, with an optional upper bound on each axis's standard error that allows for correlated XP samples. The C ABI accepts the Gaia cone row's `xp` object through `seiza_gaia_dr4_xp_color_json`. In Python, pass the same row to `gaia_dr4_xp_color(**star["xp"])` when XP exists. The reference can be compared to XYZ predicted by the instrument passbands and the current camera matrix before fitting any refinement.

### Live XP from the Gaia archive

Fetch calibrated mean XP for one or more Gaia DR4 source IDs from an installed
Seiza CLI. This works before a regional XP pack is published.

```sh
seiza catalog gaia-dr4-xp 1522216674051228544
```

Rust hosts enable the `live-xp` feature on `seiza` and await
`GaiaDr4XpClient::spectra(&source_ids)`. Python hosts call
`seiza.gaia_dr4_xp_live(source_ids)`. The C ABI provides
`seiza_gaia_dr4_xp_live_json` and accepts a JSON array of integer source IDs.
The CLI and C results include `wavelengthsNm` and `spectra`, with source IDs as
JSON object keys. In Python, pass the spectrum to color calibration with
`seiza.gaia_dr4_xp_color(**result["spectra"][source_id])`.

Seiza looks in its per-source cache and installed catalog directories,
then uses available regional XP packs from the v6 manifest. Seiza fetches
IDs still missing from the [ESA bulk XP archive](https://cdn.gea.esac.esa.int/Gaia/gdr4/Spectroscopy/XpContinuousMeanSpectrum/).
At ESA it reads the necessary Parquet metadata and row groups by
HTTP range. Sources absent from a successful lookup have no entry. An archive
or decoding failure returns an error. Successful spectra are kept in the local
Seiza cache and can be reused offline. Regional XP packs still provide bulk
offline coverage through the v6 catalog manifest.

The native sampler uses the basic calibration model from
[GaiaXPy 3.0.0](https://github.com/gaia-dpci/GaiaXPy) and the same 330–1050 nm
grid as the regional publisher.
The bundled model was generated by `scripts/build-gaia-dr4-live-xp-model.py`
and is distributed under the
[GaiaXPy license](../../seiza/src/catalog/gaia_dr4/live/LICENSE-GaiaXPy).
