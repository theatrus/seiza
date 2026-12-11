# Calibration sessions in ordinary stacks and expanded mosaics

Canvas planning, registration and integration must see the same calibrated sky.
`LiveStacker::open_fits_expanding_sessions` accepts original light paths,
`FileCalibrationSession` records and one session index per path. The C ABI
exports `seiza_live_stacker_open_fits_expanding_sessions`; Python exposes
`LiveStacker.open_fits_expanding_sessions`. The returned stack is empty.
Push every original light, including the anchor, in its original order.

For ordinary stacking, `LiveStacker::open_fits_sessions` takes the same
paths, sessions and assignments. The first light supplies the fixed grid
and is already integrated. Push the remaining lights. C exposes
`seiza_live_stacker_open_fits_sessions` and Python exposes
`LiveStacker.open_fits_sessions`.

A session specifies optional master bias, dark, and flat paths, a dark exposure
override, complete matching tolerances, and optional input scaling. An absent
master means none for that session. Every transition replaces the whole gate,
including recorded, measured, or ignored light rotation. Manual master or gate
replacement and anonymous prepared-pixel pushes are refused on assigned stacks.

PSF Guard's fitted-pedestal recipe is a normalized flat plus a nonnegative
`pedestal`, without bias or dark. The stacker reconstructs the constant bias
and preserves the flat's sensor and optical metadata. `normalized_full_scale`
rescales only a source declaring normalized `0:1` bounds; 65535 reproduces
PSF Guard's loader. Omission preserves original units. Pipeline scaling cannot
override a session's declaration.

Assignments are validated before planning. Canonical path and physical file
identity checks reject aliases between lights and masters, including hard
links, and between two roles of one session. A light given twice keeps its
first assignment, and its repeat, like a light that is an earlier light's file
under another name, is refused as a duplicate frame when pushed, as an
ordinary stack refuses a repeated path. Sources and masters, including future
lights, are protected from output overwrite.

Each light is checked when it is pushed, and a session's masters when they are
loaded, against the size and modification time recorded when the plan was
made: one metadata read per light. Within the process that holds the plan,
physical identity (device and inode, or volume and file index) is checked too,
so a file replaced under preserved metadata is refused; it is never saved,
because a remounted disk or network volume renumbers it. This detects
replacement and ordinary edits; it is not a cryptographic content check
against deliberately preserved in-place metadata.

The planner uses bounded read-ahead and a one-entry master cache; workers retain
only masters they are preparing with. Assigned file pipelines integrate in
order, reporting `SequentialCalibrationSessions`, rather than retaining every
session's master pixels in worker caches. Existing sample and pool budgets and
cancellation checks still apply.

The immutable assignment plan participates in the configuration fingerprint.
Checkpoints retain it alongside each historical calibration recipe, so resumed
integration and reintegration use the original gates, pedestal and scaling.
Opening a context reads none of the plan's files. A light that has gone or
changed fails only its own push, and a session whose master changed fails only
its lights; a context therefore resumes without lights it never took, or with
a rebuilt master for a session none of its frames used. A changed historical
master refuses the replay that needs it. Contexts written by Seiza 0.46, whose
plans also saved each file's device identity, still open and are checked by
size and modification time. Old contexts without session metadata retain their
existing behavior. An older reader refuses a context carrying the new metadata
rather than silently discarding assignments.

### Correcting detector illumination in a monochrome mosaic

For one set of monochrome lights sharing a donor flat, pass the flat and the
remaining electronic pedestal directly. This ordinary stack chooses its
reference automatically and keeps that light’s image dimensions:

```sh
seiza stack --flat green-donor.fits --sky-flat-pedestal-adu 300 \
  -o green-stack.fits lights/G/*.fits
```

Add `--reference expand` to cover multiple pointings, or `--reintegrate`
for three-pass rejection. Use `0` ADU when this stack subtracts the pedestal
with a master bias or dark. Supply raw lights for the correction. Seiza
refuses lights whose headers already record bias, dark, or flat calibration.
The direct option also works with an external reference image.
Joint multi-filter canvas planning and reuse of saved canvas geometry use
their own calibration interfaces.

A session can use a compatible, calibrated same-filter master flat to subtract
the sky imprint from lights whose own flat is missing. Set `flat` to that
donor and `sky_flat_pedestal_adu` to the electronic pedestal still present
in the light. Use zero with a master bias or dark. The pedestal is excluded
from the sky estimate and remains in the image. Omit the option in sessions
that use ordinary flat division. `pedestal` is a separate recipe for division
and cannot be combined with the additive correction.

Seiza takes the median positive response in 32 × 32 detector cells,
normalizes those cells to their median and interpolates between them.
For each light it measures the median sky on a 32-pixel grid after bias
and dark subtraction, excludes the residual pedestal, and subtracts that
level times the flat's fractional response. This runs before registration
and normalization, in planning, live integration and file replay. The usual
master/light matching rules apply. The donor must be monochrome and record
calibration or normalization. A fully masked donor cell cannot constrain
the model.

When lights need different recipes, use a manifest on an ordinary or expanded grid. For example, put the following in `sessions.json`.
Assignments index the sessions in the original positional light order, even
when Seiza chooses another light as its reference. Master paths are relative
to the working directory.

```json
{
  "sessions": [
    {"bias": "bias.fits", "flat": "green-flat.fits"},
    {"flat": "green-flat.fits", "sky_flat_pedestal_adu": 300.0}
  ],
  "assignments": [0, 0, 1, 1]
}
```

```sh
seiza stack --reference expand --calibration-sessions sessions.json \
  --reintegrate --match-mosaic-backgrounds -o mosaic.fits \
  panel-a-1.fits panel-a-2.fits panel-b-1.fits panel-b-2.fits
```

The CLI also learns the hot-pixel map from session-calibrated lights when
defect detection is enabled. Rust hosts can use `detect_session_defects`;
Python accepts the same `sessions` and `assignments` in `detect_defects`.

To fit a further quadratic gradient to the finished stack, run
`seiza background mosaic.fits --model polynomial --degree 2 --output mosaic-background.fits`.
Compare both outputs where the field contains broad nebulosity.

The C session key is `skyFlatPedestalAdu`. Rust and Python use
`sky_flat_pedestal_adu`. Normal flat division also corrects source throughput.
The additive option preserves spatial variation in stellar flux inherited from
the detector. [Heart, M31 and Sadr comparisons](benchmarks/heart-mosaic-background/native/README.md).
