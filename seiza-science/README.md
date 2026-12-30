# seiza-science

## Flag transients overnight

Use one sequence per field and passband. Keep the individual exposures or
independent short stacks. A full-night stack loses the time information.
Calibrate and solve each image first, and use the **midpoint** of each
exposure in Julian days TT. Keep the frames in increasing time order.

A Rust host such as PSF Guard can keep its own detector and map each measured
centroid through that exposure's plate solution. Preserve the source order.
For a linear mono buffer, `detect_frame(pixels, (width, height), wcs, jd, 4.0)`
does the detection and projection. Cache just the returned frame per exposure.

```rust
use seiza::minor_bodies::MinorBodyCatalog;
use seiza_science::transients::{Candidate, Error, Frame, Options, flag_transients};

fn overnight(
    frames: &[Frame],
    deep_reference: Option<&[(f64, f64)]>,
    catalog: Option<&MinorBodyCatalog>,
) -> Result<Vec<Candidate>, Error> {
    flag_transients(frames, deep_reference, catalog, &Options::default())
}
```

For each flag, use `hits` to mark the corresponding input frames and sources
for review. Inspect cutouts in chronological order. The midpoint position is
J2000 RA and Dec in degrees. The vector `(east, north)` is in arcseconds per
hour, with the RA cosine factor already applied. The result also includes
`speed` in arcseconds per hour and `pa` in degrees east of north for movers.
`rms` measures the radial fit residual in arcseconds.

- **Moving** requires at least four epochs by default, a displacement of at
  least five search radii, a linear track within 1.5 arcseconds of each
  measurement and a speed up to 600 arcseconds per hour. Adjust the radius
  for centroid and plate-solution error. Use shorter windows for curved paths.
- **Stationary** requires detections spanning at least half the sequence and
  no source within two radii on a supplied deeper reference. Supply reference
  positions in the same sky system over the common usable footprint only.
  Without a reference the routine suppresses fixed stars and returns movers.
  A candidate can be a supernova, a variable, a blend, or an artifact.
  Confirm against earlier data and independent exposures.
- **Catalog matching** compares geocentric predictions at every hit. A match
  requires all separations within the catalog radius (10 arcseconds by
  default). `None` means no catalog was searched, an empty list means the
  supplied catalog had no match. A match is provisional. Orbital elements
  age, and nearby objects can have substantial topocentric parallax.

The search assumes a small field within ten degrees of the first source.
It operates on compact detections, so diffuse comae, long trails and sources
below the single-frame detection threshold can be missed. Crowded fields,
sensor defects and imperfect registration can create false associations.
The greedy linker assigns each detection once. Inspect ambiguous crossings
and reject detector-fixed artifacts before publishing any identification.
