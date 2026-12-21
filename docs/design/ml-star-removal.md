# A learned star removal model

Status: planned, 2026-11-25. Nothing is trained yet.

Seiza's third learned model, beside the noise model and the sharpening model
(`ml-restoration-training.md`, `ml-runtime.md`): it takes an image and gives
back two, the image without its stars and its stars alone, diffraction spikes
included. Its task is `starless` (`seiza model starless`, beside `denoise`
and `sharpen`), its published models `starless-v1-x<run>`, its runs X1, X2
and on.

## What it gives

- **Two layers that add back.** Removal happens before any stretch, on the
  linear image. The network gives the stars layer; the starless image is the
  input less it, so starless + stars is the input exactly. The stars layer
  holds the stars' light and nothing else: no noise, no nebula. The noise
  stays in the starless image, as the other models leave noise where it is.
- **Layers for Seiza's own star workflow.** The two are stretched apart and
  put back together: the starless image with a stretch for the nebula, the
  stars with Seiza's star stretch (`seiza color star-stretch`,
  `seiza_stacking::stretch_rgb_stars`, which takes the linear original and
  starless images, finds the stars as their difference and applies a
  rational stretch that keeps small stars small), then screened back over it
  (`seiza color screen-star-layer`). So what the model must get right is the
  linear starless image, and with it a stars layer that is only stars: any
  noise or nebula it held would be stretched as stars.
- **Colour.** The star stretch and screen work on RGB, and colour stacks are
  common: a colour image's stars are removed from its three channels
  together, from the same positions and the same shapes, so no channel keeps
  a star another lost and no coloured rim is left.
- **Spikes are stars, with a layer of their own.** A star's diffraction
  spikes leave the starless image clean, and can be given as a spikes image
  apart from the stars layer, so a user may keep stars without spikes, or
  spikes alone to restyle them; starless + stars + spikes is still the
  input. How many there are and where they point depends on the telescope's
  obstructions: none for a refractor or most catadioptrics, four from two
  crossed vanes, six from three, the 6 + 2 of JWST's hexagonal segments and
  its strut, and they may be thin, thick, chromatic or curved. Nothing in
  the model assumes one pattern. The bank keeps each composite's spikes'
  light apart for this: a made pupil's PSF less the same optics' without
  its vanes or hexagon, so the obstruction's rings stay with the star.
- **The catalogue and a network.** Seiza is a plate solver, so the model
  need not work from the image alone. The image is solved, its stars listed
  from Seiza's deep Gaia catalogue (to G 20), fitted with its own PSF field
  and taken out (`seiza.StarFit`), as the clean skies below are made; the
  network then does what fitting cannot. An image that will not solve falls
  back to the stars the detector finds on it.
- **Healing is the work.** What a fit leaves is where the network earns its
  place: the holes and remnants of bright and clipped cores, spikes, and
  above all the gaps, healed with the nebula or background that runs under
  them, so that nothing shows where a star was.
- **After sharpening too.** A common order is to sharpen an image and then
  take its stars out, so the model must take stars out of a sharpened image
  as well as a raw one: tighter cores, and whatever a sharpening leaves
  about them. The training composites are also met sharpened, by Seiza's
  sharpening model and as the sharpening goal sharpens, with the truth made
  alike: the starless truth is the clean sky sharpened, and the stars layer
  what sharpening the composite adds to it, so the two still add back to
  the sharpened input.
- **Halos are stars.** A bright star's halo (its wide wings, and the rings
  a filter's or a corrector's reflections throw) reaches far past any PSF
  stamp, tens to hundreds of pixels, and belongs in the stars layer with
  the star. On a deep stack of 8.6 px stars, the stars brighter than G 13
  leave light after the fit that the stack's two independent halves agree
  on, 13 times the noise of the mean at their cores; past 20 px the
  brightest leave about 3% of their light, and on a refractor's deep stack
  of 2.1 px stars the clipped stars of G 3 to 8 leave 9 to 13% of theirs,
  out past 300 px. A stack holds too few bright isolated stars to read a
  halo's shape cleanly over its nebula: the halos are read over many stacks
  of each telescope (2026-11-25).
- **Halo reduction is a setting.** How much of a halo leaves with its star
  is the user's to choose, from none (the halo stays in the starless image)
  to all of it, in either design. So the halos' light is given apart too: a
  halo layer, of which a chosen share goes back into the starless image and
  the rest with the stars, the layers still adding back to the input. The
  bank keeps each composite's halos' and rings' light apart for this, as it
  does the spikes'.

## The data

### Known truth first

A star removal network trained on what another method removes learns that
method's mistakes. So the first data has its truth known exactly, both
layers:

1. **Clean skies** (`starless_sky`). Each stack is solved, its stars listed
   from the deep Gaia catalogue to G 20 with the detector's stars the
   catalogue lacks, and those a first fit at their catalogue places
   measures at a signal to noise of 3 or more fitted with the stack's own
   PSF field (places refined from a signal to noise of 5, the faintest
   kept at the catalogue's) and taken out; the field's systematic miss,
   read from bright isolated stars' leftovers, is taken out with them.
   What is left is the stack's sky and nebula with its noise. About each
   star that is clipped, fits poorly, leaves its core far over or under its
   noise, or leaves it leaning to one side (a dipole: a star fitted a
   fraction of a pixel off), a disc is masked and kept out of the loss
   rather than patched. Around 1,100
   deep and multi-night stacks of seven telescopes give these, and the
   Hubble and JWST fields give sharper skies of other telescopes. On a deep
   stack of 8.6 px stars, with G 17: a tenth of a percent of each star's
   light left after the correction, and the stars between G 13 and G 17
   leaving nothing the stack's halves agree on more than on the sky beside
   them; with G 20, 7,968 stars taken out where G 17 listed 1,796 (a fit at
   the catalogue's places measures far fainter stars than the detector
   finds: it found 3 the G 17 list lacked), the fainter ones leaving small
   remnants the halves share, for the network to heal, and 3.9% of the
   image masked (2026-11-25).

   The first bank's windows showed the clean skies keeping bright stars'
   leftovers, dipoles and cores 30 to 100 times the sky's noise over or
   under. They passed because each was judged against a photon noise that
   had soaked up the PSF's shape miss. The leftovers' variance is now read
   as two terms, the stars' photon noise, growing with their light m as
   g·m, and the shape's miss, growing as (f·m)², and leftovers are judged
   against the photon noise alone. Deep stacks read g near 0 (many frames
   make a star's own photon noise small) and f of 8 to 13%, so a bright
   star's leftover is masked wherever it shows above the sky's noise. On a
   dense field of 2.3 px stars the masked share goes from 3.7% to 11.7%,
   and from refining at a signal to noise of 50 to refining at 5 alone it
   had gone from 6.0% to 3.7%.

   The pass over all 655 stacks of the corpus took 5.2 hours on two
   workers (2026-11-26) and gave 645 clean skies. Nine stacks had too few
   isolated stars for a PSF field that varies. Measured again with one PSF
   for all, seven of them gave clean skies, so 652 in all. The other two
   had no usable star at all, and one stack would not solve. The masked
   share's median is 4.6%,
   its quartiles 2.3% and 10.1%, and a tenth of the stacks are over 20%.
   The 34 over 30% are nearly all dense fields of undersampled stars, with
   FWHM about 2 px and 100,000 to 900,000 stars. There the PSF's shape
   miss is 10 to 30%, a pixel's phase changing the shape the field gives.
   Windows are cut only where 80% of the pixels are valid, so those fields
   give few windows: the first banks under-represent the densest
   undersampled fields until their fit is better.

   The validation bank's windows show the masks covering the dipoles and
   the clipped cores. They do not cover a bright star's halo. The fit's
   stamps are 33 px, or 7 FWHM where that is wider, so a star's light past
   them is never taken out. A masked disc grows with the logarithm of the
   star's peak over the noise, and even a clipped star's disc reaches only
   13 to 15 FWHM, about 30 px on 2.3 px stars. Its glow past that stays in
   the truth unmasked, and the network is taught to keep the halos of the
   brightest real stars. (Clipped stars' fitted fluxes are not capped by the
   clip: fitted from their wings, they read one to two times their
   catalogue brightness.)

   Taking that light out does not work on a stack. On 2.3 px stars, 129 px
   stamps leave nothing past 9 px. But on 8.3 px stars, every stamp size
   took out a flat 1 to 4 millionths of a star's light a pixel too much
   (5 to 8% of it), because a stamp measured from clipped stars reads its
   background far from the star. Reading what the fit leaves as a profile
   by flux, inside and outside the stamp, and taking that out, fails too,
   because what is left grows with a star's brightness. In a crowded field
   the faint stars on a bright one's wing take some of it for their own
   light: on a dense stack such a profile held −15% of a star's light, and
   would have added light about every bright star. A truth must hold only
   what was measured, so version 3 of the clean skies takes nothing more
   out and masks instead. About each clipped or very bright star, what is
   left is read ring by ring in eight sectors. A ring glows where, in seven
   of its sectors at least, the median stands over 0.3 of the noise above
   the same sector 1.55 times further out. A star's glow is round; a nebula
   about it slopes and passes on one side only. The star's disc reaches on
   while its rings glow (the reason "glow"): 10 to 16 stars on deep stacks
   of 2.3 px stars, with the masked share unchanged to a tenth of a
   percent.
2. **Stars put back** (`starless_bank`). Stars are drawn into a clean sky at
   random places, between half and one and a half times as many as the
   clean-sky pass took out of it, their magnitudes drawn from those it took
   out and their light from the stack's own magnitude scale, so the field's
   crowding and brightnesses are its own. Each is the shape of a PSF:
   - the stack's own, its field's stamps with their wings and asymmetry,
     carried on past the stamps' edge (65 px) by a Moffat wing matched to
     their light where they end;
   - or one made from a pupil: a central obstruction of a given share, 0,
     2, 3 or 4 vanes of given width at any angle, or JWST's segments, its
     diffraction pattern summed over the filter's wavelengths and blurred by
     seeing. These give every spike pattern, and spikes long enough to cross
     a whole tile for the brightest stars;
   - with a halo for the bright ones: wide wings and reflection rings, from
     the halos measured about our own stacks' bright stars (their mean
     profiles past the stamp, by brightness and telescope) and made ones of
     other radii and widths, so the network learns to take a halo out and
     heal what it covered.

   A star's stamp reaches as far as its light stays over a twentieth of the
   noise and fades out in a circle past that, so no star, halo or ring ends
   in a square edge, however bright: the first bank cut stamps at 31 or
   255 px, and wide stars ended in squares.

   Pooled over the 652 clean skies (2026-11-26), the light that bright,
   isolated stars leave past 20 px is small. On an SCT of 7.4 px stars
   (254 stacks), G 3 to 8 leave 2.5% of their light there and G 10 to 12
   leave 1.4%, fading out by about 100 px. On fast astrographs of 2.2 px
   stars (391 stacks), G 3 to 8 leave 0.8 to 2.4%. What looked like a
   reflection ring at 16 to 24 px on those, and a shelf at 24 to 37 px on
   the SCT, is the light past the fit's stamps (33 and 53 px): with
   stamps of 129 px the ring is gone. The first banks' made halos, 3 to 15%
   of a star's light, and rings, 0.5 to 3%, are stronger than these. Bank
   version 3 draws halos from 0.5% and rings from 0.2%, evenly in the
   logarithm, so that faint halos, the common kind, are among those
   learned.

   The fit's estimate in the bank (not the truth) draws each bright star's
   stamp out to 0.6 of its half side and blends it from there into a
   Moffat wing of the field's FWHM and β, matched on that ring, carried
   past the stamp and faded round. A measured stamp's outer part holds the
   field's noise and any pedestal, which a bright star's flux raises into a
   square of noise; X1 learned that square. On a test field of β 2.5
   stars, the estimate's model follows the stars' own wings to within 20%
   from 18 to 25 px, where the fit's alone falls to under a third of them.
3. **Noise.** The stars' own photon noise, at the stack's photon term, is
   added to the input, with the clean sky's noise already there.
4. **Saturation.** Cores are clipped where the stack clips.

   The truth: the starless image is the clean sky, with its noise; the
   stars layer is the input less it, the stars as the image shows them,
   clipped and with their photon noise, so the two add back to the input
   exactly.
5. **The fit.** Each composite is also fitted as the runtime will fit an
   image: its stars listed at the places they were put, as a catalogue
   lists them, with the PSF field measured on the composite itself. Its
   starless estimate and stars model are kept beside the truth, so both
   designs train from one bank.

### Pairs of real images

Known truth teaches what to remove; real pairs teach what the starless
image should look like where a star was, on fields like the user's. The
corpus's stacks will be paired with a goal starless image and stars image
for each (as the sharpening model's corpus pairs were), first on the train
split, and drawn beside the known-truth windows by a share.

## Measuring

Every run is measured on held-out fields before any is kept, at full size and
on sheets, beside the goal:

- **Light left behind.** Each Gaia star's light still in the starless image,
  by magnitude, from a ring photometry against its surroundings: what is left
  of bright stars, and whether faint stars are removed at all.
- **Holes and rings.** Dark dips and bright rings where stars were, in units
  of the noise.
- **Spikes left behind.** The starless image's mean along each spike
  direction of the brightest stars, against the same at other angles.
- **Nebula in the stars layer.** The stars layer's correlation with the
  starless image's structure away from stars; nebula must not leave with the
  stars.
- **What fills the gaps.** On independent halves of a stack, the structure
  both starless images share where stars were, against what they share
  elsewhere: a fill invented from noise is not shared.
- **The sum.** starless + stars = input to float precision.
- **Through the star workflow.** The layers star-stretched and screened as a
  user would, beside the goal's put through the same steps: star sizes,
  coloured rims, and what the screen shows where stars were.

## The model

The two designs are trained on one bank and compared (`train-starless`):

- `fit`: a residual U-Net reads the image, the catalogue fit's starless
  estimate and stars model, the noise map and the stars' places, and
  corrects the estimate: it heals the holes, remnants, spikes and halos
  the fit leaves.
- `image`: the same network reads the image, the noise map and the stars'
  places alone, and corrects the image.

Each starts as its baseline, the fit's estimate or the image, and its loss
is logged beside the baseline's. A tile is read in units of its own noise,
its sky taken off, through asinh, so a bright core and the sky's noise both
count; the loss is a Charbonnier penalty over the valid pixels, ten times
over where stars were.

Either design may also give the halos and the spikes (`--layers`): two
planes more from the same network, each the light the bank keeps apart
for it, read about zero through the same asinh and penalised alike beside
the starless image. The input is then four layers that add back to it: the
starless image, the halos and rings, the spikes, and the stars' cores and
wings, which is what is left and carries the stars' photon noise. Of the
halos a chosen share goes back into the starless image and the rest with
the stars (`starless_model.kept`), so halo reduction is a setting from 0 to
1, and the spikes are their own image. A spike's light is signed: the
vanes take from the core the light they throw out along the spikes, so the
spikes layer holds a small dip at each core, and a star without its spikes
has the core of the same telescope with no vanes.

Later, a U-Net as the other two (width 96 to 128, five levels), with the PSF
stamp encoder the sharpening model has, so it knows the stars' shape at each
tile. Big stars' halos and
spikes reach hundreds of pixels: tiles of 1024 and a binned pass for the
widest (`scale_to`), as sharpening does. The stars layer is given through the
asinh residual the sharpening model uses, so faint and bright stars weigh
alike.

### First runs (2026-11-26)

X1 (`fit`) and X2 (`image`) were trained for 10,000 steps of 16 tiles of
256 px, at width 32 and five levels, on the first full bank: 8,028 windows
of 512 px from 511 stacks, half with the stack's own stars and half with
made ones. Each took 11 minutes on one GPU. They were measured on 128
windows of the validation bank's 560, from 140 held-out stacks. Errors
below are in noise units, as medians over windows:

| | stars, rms | sky, rms | cores, mean | stars, stretched | sky, stretched |
|---|---|---|---|---|---|
| the fit's estimate alone | 0.884 | 0.067 | 0.049 | 0.081 | 0.0044 |
| X1, fit-first | 0.446 | 0.072 | 0.034 | 0.059 | 0.0039 |
| X2, image only | 0.556 | 0.125 | 0.048 | 0.079 | 0.0065 |

X1 halves the fit's error where stars were and leaves the sky as it found
it. Its mean error over windows falls from 8.6 to 0.51, because the bright
stars the fit leaves holes and remnants about are healed. X2 starts from the
image with its stars in (validation loss 0.245, against 0.045 for the fit's
estimate) and ends at 0.035, behind X1's 0.028. Its sky error is twice X1's,
because it takes some of the sky's noise out with the stars.

The sheets show what the numbers miss. The fit's star models end in square
stamps (33 to 65 px), whose outer parts hold the field's measured noise:
inside, the star is taken out with that noise raised by its flux, and
outside, its wing and halo are left. X1 learned that edge. About bright stars it leaves a
square-edged patch, and in the stars layer the sky's noise shows in a square
about each star. X2 has no squares, and over a bright star on nebula its
fill carries the nebula through where X1 leaves a flat blob. Both fill the
widest halos with a smooth patch a little darker than the sky about it, and
put the sky's noise there into the stars layer: where a star buries the
sky's noise, a network trained to the median gives none back.

Then (2026-11-26; results under Second runs):

- Clean skies of version 3 (bright stars' glows masked) and banks of
  version 3: the fit's estimate drawn with smooth wings past a trusted ring
  (the runtime's fit to do the same), halos and rings from the faint ones
  measured up, and each composite's halos' and spikes' light kept apart.
  The wings are most of a draw's cost: the field's shape (FWHM and β) is
  read at a star in about 1 ms, and it was read for 34,000 of a deep
  stack's 77,000 stars to give 6,300 of them wings. A bound on each star's
  light on the trusted ring now passes over the rest before their shapes
  are read: the same estimate to the bit, in 40% less time. The runtime's
  fit is to do the same.
- X3 (`fit`) and X4 (`image`), as X1 and X2 on the new banks, with X1 and
  X2 measured again on the new validation bank beside them.
- Where a star buries the sky's noise, the starless image is given noise
  to match after the network, and the same taken out of the stars layer,
  so the layers still add back to the input (`starless_model.filled`;
  built). It reads only the image: its grain (variance about a 3 px mean)
  against that grain's median over 96 px blocks, read again away from
  where the first reading found it lacking, so a wide fill does not lower
  its own measure; noise of the image's level and neighbour correlation
  (0.18 on our stacks) is drawn where 30% of the grain or more is
  missing, fully from 50%. A noise map will not do: it is raised about a
  bright star by the star (23 times the sky's at one core). X1's fills keep
  60 to 70% of the grain's spread in blotches, and lack it only within 10
  to 15 px of the core, where the fill now draws it. The measures are of
  the network's own output; `noise_kept` gives the grain kept where stars
  were, beside the filled output's.
- Later: a halo layer and a spikes layer from the network, for halo
  reduction as a setting and spikes as their own image; then the wider
  network.

### Second runs (2026-11-27)

The version 3 banks: 8,024 train windows from 511 stacks (one dropped,
too few stars for a PSF field), 3,908 with the stack's own stars and 4,116
with made ones, and 560 validation windows from 140 held-out stacks. X3
(`fit`) and X4 (`image`) were trained as X1 and X2 were, 10 minutes each.
All four were measured on 128 windows of the new validation bank, the
network's output and the same with matched noise drawn (`filled`).
Medians over windows, in noise units:

| | stars, rms | sky, rms | cores, mean | stars, stretched | noise kept |
|---|---|---|---|---|---|
| the fit's estimate alone | 0.829 | 0.060 | 0.072 | 0.076 | 1.064 |
| X1, fit-first (v2 bank) | 0.443 | 0.066 | 0.055 | 0.059 | 0.976 |
| X3, fit-first | 0.455 | 0.068 | -0.003 | 0.060 | 0.971 |
| X3, noise filled | 0.459 | 0.069 | -0.003 | 0.060 | 0.973 |
| X2, image only (v2 bank) | 0.560 | 0.125 | 0.033 | 0.080 | 0.919 |
| X4, image only | 0.552 | 0.114 | 0.042 | 0.078 | 0.915 |
| X4, noise filled | 0.574 | 0.118 | 0.037 | 0.080 | 0.935 |

- No run leaves a square on the new bank: the fit's estimate has none to
  learn, and X1, which learned the old one's, has none to copy.
- X3 is level with X1 and fills cores at the right level (its mean error
  there is 0, X1's +0.055). X4 is a little ahead of X2, most on the sky.
- About the brightest stars, the image-only runs do better. The fit's wing
  is round, so a pupil's spikes past the trusted ring are left to the
  network, and both fit-first runs leave them in part, X3 more than X1.
  12 to 40 px from the six brightest stars of the windows measured, X3
  leaves +0.02 to +0.41 noise of halo light on average, X1 -0.02 to +0.14,
  X2 and X4 within ±0.1.
- The drawn noise raises the grain kept where stars were (X4 0.915 to
  0.935); being noise of its own, not the truth's, it raises the rms a
  little.
- All four runs' validation losses flatten by 7,750 steps, as the one-cycle
  learning rate falls away; whether more steps or a wider network buy more
  is still to be seen.

### Third runs (2026-11-27)

X5 (`fit`) and X6 (`image`) are X3 and X4 with the halo and spike layers,
on the same banks, width and steps (11 minutes each), so the starless
image can be set beside theirs like for like. Beside the starless
measures, each layer is measured where its truth tops the noise: how much
of the truth it holds (the scale of the truth that best meets it, 1 all, 0
none), and the error where the truth holds under a tenth of the noise,
light put in the layer that is not its own. Medians over the same 128
windows, in noise units:

| | stars, rms | sky, rms | cores, mean | halos found | spikes found |
|---|---|---|---|---|---|
| X3, fit-first | 0.455 | 0.068 | -0.003 | | |
| X5, fit-first, layers | 0.463 | 0.084 | 0.016 | 0.75 | 0.003 |
| X4, image only | 0.552 | 0.114 | 0.042 | | |
| X6, image only, layers | 0.562 | 0.124 | 0.050 | 0.68 | 0.003 |

- The halo layer works: 70 to 75% of the halos' light found, and next to
  none put where there is no halo (0.007 to 0.009 noise rms).
- The spike layer learned nothing. Its penalty stayed at its zero-output
  baseline through both runs, and a run on the train bank's 327 windows
  with spikes above the noise alone moved it by about a tenth, while the
  halos and the starless image learned.
- The starless image is a little behind X3's and X4's, most on the sky.
- Every bank so far moved its made stars into place by Fourier transform,
  which rings along the row and the column through a core narrower than
  its sampling: every bright star carries a dotted cross along the pixel
  axes that no telescope makes, counted as the star's light. On composites
  cut alike but for this, the light 20 to 60 px from the brightest stars
  is 7 to 18 times as great along the axes as off them; moved by
  Lanczos-3, 0.4 to 2.6 (more than 1 where a spike runs near an axis). The
  cross is often brighter than a pupil's own spikes. The starless image
  need not tell the two apart, as both go; the spike layer must, and the
  cross is on every bright star, spikes on some, so a layer trained to the
  median that cannot yet tell them apart stays at zero. That is likely,
  not yet shown, to be why the spikes were not learned.
- The fit draws its stars by Lanczos-3, as `seiza.StarFit` does, so its
  estimate kept the crosses and the fit-first runs left part of them: some
  of what the second runs read as spikes left past the trusted ring was
  this cross.
- Banks of version 4 move made stars by Lanczos-3 (`starless_bank
  .add_star`), as the fit draws them; they are being cut. The spike layer
  is to be tried on them before more runs.

### Fourth runs (2026-11-27)

The version 4 banks are cut from the same stacks and draws as version 3
(8,024 train windows from 511 stacks, 560 validation windows), with made
stars moved by Lanczos-3. X7 (`fit`) and X8 (`image`) are X5 and X6 trained
on them, alike in all else (11 minutes each). All six runs so far with
these settings were measured on 128 windows of the version 4 validation
bank. Medians over windows, in noise units:

| | stars, rms | sky, rms | cores, mean | stars, stretched | halos found | spikes found |
|---|---|---|---|---|---|---|
| the fit's estimate alone | 0.617 | 0.047 | 0.023 | 0.069 | | |
| X3, fit-first (v3 bank) | 0.441 | 0.061 | 0.005 | 0.058 | | |
| X5, fit-first, layers (v3 bank) | 0.447 | 0.077 | 0.009 | 0.057 | 0.69 | 0.002 |
| X7, fit-first, layers | 0.415 | 0.066 | 0.018 | 0.054 | 0.82 | 0.003 |
| X4, image only (v3 bank) | 0.545 | 0.111 | 0.045 | 0.075 | | |
| X6, image only, layers (v3 bank) | 0.554 | 0.118 | 0.060 | 0.075 | 0.70 | 0.003 |
| X8, image only, layers | 0.544 | 0.102 | 0.030 | 0.075 | 0.70 | 0.003 |

- The fit's own estimate is much nearer the truth on the new bank (stars
  0.62 against 0.83 on version 3): it draws stars as the bank now does, so
  it has no cross to leave.
- X7 is the best run so far: the least error where stars were, plain and
  stretched, and 82% of the halos' light found. About the six brightest
  stars measured, 12 to 40 px out, it leaves 0.15 to 0.33 noise rms of
  error, mean -0.08 to +0.17, where X3 leaves 0.22 to 0.53, mean +0.03 to
  +0.42. The fit-first design is now level with the image-only runs about
  bright stars (X4 and X8 0.18 to 0.28), as well as ahead everywhere else.
- X8 is ahead of X6 on the sky and the cores, and level with X4 on the
  stars. Its mean over windows is worse than its median: a few windows of
  the stacks' own stars pull its mean stars error to 0.66 (X4 0.62).
- The spike layer still learned nothing (0.3% found). The cross was not
  the reason, or not the only one. Looked into on the train bank's 396
  windows with spikes over the noise, with a small network (width 16,
  800 steps), measured on the validation bank's 19 such windows:
  - The data holds. The spikes stand out in the stars' light, the spike
    truth lies on them, and the light less the truth is round.
  - On those windows the visible spikes carry 3.7% of the loss's weight
    and a third of the spike penalty a zero output pays; the dip the
    spikes leave in the core a quarter; light under the noise the rest. A
    run with the loss as it is gains 18% on the dip, 14% on the faint
    light and under 1% on the visible spikes, finding 0.4% of their light.
  - The spike channel trained alone finds 6.5% by the same penalty, 21%
    by squared error.
  - In the whole loss, the spike channel's penalty changed: squared error
    finds 13%, four times weighted 15%; a Charbonnier penalty quadratic up
    to 0.25 (about 1.3 noise), four times weighted, 12%, with the least
    light put where there are no spikes (0.035 noise rms, against 0.056
    for squared error and 0.023 for the loss as it is).
  - So two things hold the spikes back. The penalty seeks the median, so a
    pixel near a bright star stays at zero until the network can tell
    where spikes run, as it learns to only by first leaning toward them.
    And the spike channel's share of the loss is small beside the starless
    image's. That penalty suits the starless image, whose edges it keeps,
    but not a sparse layer.
- Next for spikes: the spike channel's penalty quadratic near zero and
  weighted up, perhaps with windows with spikes drawn more often.

### Fifth runs (2026-11-27)

X9 (`fit`) and X10 (`image`) are X7 and X8 with the spike layer's penalty
quadratic up to 0.25 and weighed four times (`--spike-quadratic 0.25
--spike-weight 4`), alike in all else. Medians over the same 128 windows:

| | stars, rms | sky, rms | cores, mean | halos found | spikes found | spikes stray |
|---|---|---|---|---|---|---|
| X7, fit-first | 0.415 | 0.066 | 0.018 | 0.82 | 0.003 | 0.004 |
| X9, fit-first, spikes eased | 0.420 | 0.060 | 0.014 | 0.79 | 0.056 | 0.017 |
| X8, image only | 0.544 | 0.102 | 0.030 | 0.70 | 0.003 | 0.004 |
| X10, image only, spikes eased | 0.539 | 0.105 | 0.024 | 0.69 | 0.045 | 0.014 |

- The spike layer moved, from 0.3% of the spikes' light found to 5%, 5 to
  15% on the windows with the most spikes, but it is far from taking them.
  The starless image is as before: every run still leaves most of a
  pupil's spikes in it, and the halo layer takes some of their light.
- The windows with spikes over the noise are 5% of the train bank (396 of
  8,024), so a run of 10,000 batches of 16 sees about 8,000 of them. On
  those windows alone (a width 16 network, batches of 8), with the eased
  penalty the spike layer finds about 10% up to 2,000 steps, then 78% at
  2,500 and 69 to 86% to 4,000, with 0.04 noise rms put where there are no
  spikes; by squared error it climbs sooner (35% at 2,000) to 78% at 2,500
  but falls back to 47% by 4,000, with more stray light (0.05 to 0.07).
  The layer learns once it has seen some 20,000 windows with spikes, so
  the fifth runs stopped short of it.
- Next for spikes: the eased penalty, with windows with spikes drawn as a
  share of every batch, enough for some 40,000 of them in a run.

### Sixth runs (2026-11-27)

X11 (`fit`) and X12 (`image`) are X9 and X10 with a quarter of every batch
drawn from the train bank's 397 windows with spikes over the noise
(`--spike-share 0.25`, `starless_model.spiky_windows`), some 40,000 of them
a run. Medians over the same 128 windows:

| | stars, rms | sky, rms | cores, mean | halos found | spikes found | spikes stray |
|---|---|---|---|---|---|---|
| X9, fit-first | 0.420 | 0.060 | 0.014 | 0.79 | 0.056 | 0.017 |
| X11, fit-first, windows with spikes | 0.422 | 0.053 | 0.030 | 0.83 | 0.18 | 0.022 |
| X10, image only | 0.539 | 0.105 | 0.024 | 0.69 | 0.045 | 0.014 |
| X12, image only, windows with spikes | 0.544 | 0.107 | 0.009 | 0.53 | 0.56 | 0.020 |

The layers add back to the input as the truth's do, so each layer's error,
projected on the spike truth, shares out the spikes' light. Over the
validation bank's 19 windows with spikes:

| | spike layer | left in the starless image | halo layer | stars layer |
|---|---|---|---|---|
| X7 | 0.01 | 0.13 | 0.47 | 0.39 |
| X9 | 0.10 | 0.11 | 0.54 | 0.25 |
| X11 | 1.03 | -0.01 | 0.08 | -0.10 |
| X8 | 0.00 | 0.04 | 0.37 | 0.59 |
| X10 | 0.05 | 0.04 | 0.49 | 0.42 |
| X12 | 0.88 | 0.02 | 0.14 | -0.05 |

- The spike layer is learned. X11 puts all the spikes' light in it and none
  in the starless image; X12 nearly all. The medians over windows are
  lower (0.18 and 0.56), as most windows' spikes are faint; their means are
  0.36 and 0.47.
- Before, the halo layer took about half of the spikes' light, so its
  share found read higher than it was. X12's halo layer finds less now
  (0.53 over all windows, 0.72 on a pupil's).
- The starless image is as good as before: X11 has the best sky yet
  (0.053), its stars level with X9's, its cores a little brighter (0.030).

### Whole images (2026-11-27)

X11 and X12 were run over four whole validation stacks, real stars with
no truth: the Elephant's Trunk in Hα (C925, 4176 × 6248, its brightest
star G 4.7), Sh2 230 in Hα, and NGC 6820 in Hα and in R (Ultracat, 6388 ×
9576, 165,000 to 590,000 catalogue stars). Each was fitted at its
catalogue stars' places as a bank fits a composite (12 s for the C925
stack, 1 to 3 minutes for the Ultracat ones), then read in 512 px tiles.
A whole Ultracat stack takes about 20 s through either network.

- The stars are gone and the nebula runs on through where they were, the
  brightest included, in Hα and in the dense R field. The fit's estimate
  alone leaves dark and bright marks at every bright star; the network
  heals them. X11 leaves a faint ring at the Trunk's brightest double star,
  where X12 leaves none.
- Tiles read about their own level and noise, as in training, disagree a
  little where they meet. Kept hard-edged (the middle 384 px of each),
  they leave steps of up to 0.7 noise (the 99.9th percentile of two
  offset tilings' difference). Overlapped by half and blended by
  raised-cosine weights, 0.27 to 0.29, 0.025 rms. Read about the whole
  image's level and noise, the blend leaves 0.03, but the starless image
  changes by 0.4 to 0.7 noise rms in bright nebula (10 to 50 noise over
  the image's median), as no tile read that way in training. The examples
  use the blend about each tile's own level; a runtime wants one level for
  the image, which training with the level moved at random would allow.
- The C925's stars throw no spikes, yet the spike layer puts a small dip
  in their cores, about 1% of the stars' light, balanced by as much spread
  thin about them. It adds back with the stars. X11 and X12 do the same on
  the composites' spike-free stars (0.8 to 1.1% of their light, X7 0.1%),
  so it comes of how the spike layer was trained, not of real stars.
- Both take some nebula out. Of the light each takes out of a stack, the
  share taken where no catalogue star is (outside a disc about every
  source the clean-sky pass lists, 3 star widths, wider for bright ones):
  X12 0.6 to 1.5% on the four nebulae, X11 0.4 to 0.9%. X12 dims bright
  nebula ridges and takes compact knots; X11 took a small bright shell
  about a listed star in Sh2 230 for its halo (43% in the halo layer, 53%
  in the stars). The points plane marks a star by its light's share of the
  brightest's, so a G 20 star's mark is a few millionths: in training most
  faint stars look unmarked, and a network learns to take an unmarked
  compact source as a star. A plane of where any star is marked (`marks`)
  and the made galaxies, compact and kept, answer that.

### Seventh runs (2026-11-27)

X13 (`fit`) and X14 (`image`) are X11 and X12 with each training tile read
about a level and noise moved from its own as far as a whole image's are
from its tiles' (`--level-jitter`, `starless_model.jittered`): nine times
in twenty 1.5 to 60 noise below, two in five near, three in twenty above.
X15 and X16 add a quarter of every batch from windows with bright stars
and no spikes (`--spikeless-share 0.25`), against the spikes' false dip.
Medians over the same 128 windows, each read about its own level:

| | stars, rms | sky, rms | cores, mean | halos found | spikes found |
|---|---|---|---|---|---|
| X11, fit-first | 0.422 | 0.053 | 0.030 | 0.83 | 0.18 |
| X13, level moved | 0.432 | 0.061 | 0.028 | 0.78 | 0.19 |
| X15, and bright spike-free windows | 0.434 | 0.059 | 0.065 | 0.77 | 0.14 |
| X12, image only | 0.544 | 0.107 | 0.009 | 0.53 | 0.56 |
| X14, level moved | 0.568 | 0.108 | 0.049 | 0.56 | 0.56 |
| X16, and bright spike-free windows | 0.567 | 0.101 | 0.079 | 0.67 | 0.61 |

Read about a level moved from the window's own, as a whole image read
about one moves it, the stars' rms (48 windows):

| | own level | 3 noise below | 10 below | 30 below |
|---|---|---|---|---|
| X11 | 0.453 | 0.589 | 0.994 | 3.55 |
| X13 | 0.478 | 0.484 | 0.510 | 0.652 |
| X12 | 0.543 | 0.972 | 2.30 | 3.75 |
| X14 | 0.567 | 0.584 | 0.616 | 0.736 |

- Trained about their own level only, the runs fall apart read about
  another: two to eight times the error 10 to 30 noise off, as a bright
  nebula's tiles are from a whole image's median. Trained with the level
  moved, they hold, for about 5% more error about their own. A runtime
  that reads an image about one level, with no seams between its tiles,
  needs this.
- The spikes are learned as before.
- The bright spike-free windows leave the false dip as it was (1.1% of the
  stars' light below zero with or without, 0.9% for X16), so it is not for
  want of seeing such stars; they are not kept.

### Eighth runs (2026-11-27)

X17 to X20 are X13 and X14 with twice the channels (64; X17, X18) or four
times the steps (40,000; X19, X20), all else the same. Medians over the
same 128 windows:

| | stars, rms | sky, rms | halos found | spikes found |
|---|---|---|---|---|
| X13, fit-first | 0.432 | 0.061 | 0.78 | 0.19 |
| X17, wider | 0.468 | 0.079 | 0.35 | 0.07 |
| X19, four times as long | 0.405 | 0.044 | 0.83 | 0.68 |
| X14, image only | 0.568 | 0.108 | 0.56 | 0.56 |
| X18, wider | 0.542 | 0.106 | 0.65 | 0.70 |
| X20, four times as long | 0.504 | 0.095 | 0.71 | 0.77 |

- Training longer is the gain. X19 is the best run so far: 6% less error
  on the stars than X13 and 29% less on the sky, and the fit-first run now
  finds the spikes (0.68, from 0.19), which were still being learned at
  10,000 steps. X20 has 11% less error than X14. Both level off by 36,000
  steps (validation 0.0769 at 30,000, 0.0754 at 40,000 for X19).
- The wider fit-first run stalls: its validation loss holds at 0.089 from
  step 2,000 on, the halos' grows, and it finds few spikes. The wider
  image-only run has 5% less error than X14, less than X20 gains.
- Fit-first stays ahead: 20% less error on the stars than image-only, at
  either length.
- The long runs hold about a moved level better too. Stars' rms (48
  windows) at their own level, then 3, 10 and 30 noise below: X19 0.417,
  0.423, 0.449, 0.496 (X13 0.478 to 0.652); X20 0.499, 0.509, 0.514, 0.570
  (X14 0.567 to 0.736).
- The spikes' false dip halves with the training: 0.6% of the stars' light
  below zero for both, from 1.1%.

On whole images, the long fit-first run keeps galaxies, though it has seen
none made. Coma and M51 with the clean skies that leave the galaxies'
sources out of the catalogue's stars (the same for every run here), share
of each galaxy's light kept in the starless image, and the share of the
light taken out where no star is listed:

| | Coma's small galaxies | NGC 4889 | NGC 4874 | Coma, unlisted | M51, unlisted |
|---|---|---|---|---|---|
| X11, fit-first | 0.28 to 0.98 | 0.19 | 0.41 | 3.1% | 12% |
| X13, level moved | 0.14 to 0.30 | 0.05 | 0.14 | 4.6% | 15% |
| X19, four times as long | 0.71 to 1.01 | 0.97 | 0.99 | 1.2% | 1.5% |
| X12, image only | about 0 | 0.03 | 0.12 | 5.4% | 25% |
| X20, four times as long | about 0 | 0.55 | 0.62 | 5.0% | 25% |

- At 40,000 steps the fit-first network takes out what the catalogue lists
  and little else: the stars around Coma's ellipticals go, the compact
  galaxies among them stay, and M51's and NGC 5195's cores and the knots of
  M51's arms are left whole. At 10,000 steps it took much of them out.
- The image-only runs have no list to go by and take out every compact
  thing, longer trained or not, and tear holes in M51's and NGC 5195's
  cores. The marks and made galaxies of the next runs are for them.
- On the four nebula stacks, the light taken out where no star is listed
  falls to 0.3% to 0.6% for X19 (X11 0.4% to 0.9%).
- Stars fainter than the catalogue's limit stay in the starless image, as
  they stay in the clean skies the runs learn from.

### Ninth runs (2026-11-28)

X21 (`fit`) and X22 (`image`) are X19 and X20 with the galaxy layer
(`--galaxies`) and the stars' marks (`--marks`), 40,000 steps, on the
version 5 banks: made galaxies kept in the starless truth, and clean skies
that keep their galaxies. X23, X21 at 80,000 steps, collapsed near step
6,500 (its loss equal to the fit's alone from then on: the network gave
nothing) and was stopped. Medians over 128 windows of the version 5
validation bank:

| | stars, rms | sky, rms | made galaxies kept | halos found | spikes found |
|---|---|---|---|---|---|
| the fit alone | 0.691 | 0.062 | 0.97 | | |
| X19, fit-first | 0.399 | 0.063 | 0.96 | 0.83 | 0.63 |
| X21, galaxies and marks | 0.471 | 0.094 | 0.55 | 0.18 | 0.08 |
| X20, image only | 0.493 | 0.137 | 0.02 | 0.58 | 0.73 |
| X22, galaxies and marks | 0.471 | 0.068 | 0.95 | 0.54 | 0.74 |

On whole images, Coma's galaxies' light kept and the light taken out where
no star is listed:

| | Coma's small galaxies | NGC 4889 | NGC 4874 | Coma, unlisted | M51, unlisted |
|---|---|---|---|---|---|
| X19 | 0.71 to 1.01 | 0.97 | 0.99 | 1.2% | 1.5% |
| X21 | 0.55 to 0.86 | 0.80 | 0.88 | 1.5% | 1.8% |
| X20 | about 0 | 0.55 | 0.62 | 5.0% | 25% |
| X22 | 0.99 to 1.00 | 0.97 | 0.99 | 1.5% | 1.7% |

- The image-only network keeps galaxies now. The marks tell it which
  compact things are listed, and the made galaxies show it what to leave.
  Its sky error halves (0.068, from 0.137), its stars' falls 4%, and M51's
  and NGC 5195's cores stay whole. On the four nebula stacks it takes out
  0.4% to 0.9% of its light where no star is listed (X20 0.5% to 1.2%).
- Thin edge-on galaxies are still partly taken out by it: of IC 4277, 61 ×
  7 px, it keeps 0.39.
- The galaxy layer learns nothing in either run (it finds 0.001 of the
  made galaxies' light), as the spike layer did before its penalty was
  eased. The setting that moves galaxies to their own output does not work
  yet.
- The fit-first network trains badly with them: its validation loss stalls
  from step 10,000, its training loss now and then jumps above the fit's
  alone, it finds few halos and spikes, and run longer it collapses. The
  wider fit-first run (X17) stalled the same way on the older banks.
  The cause was one window's noise map, read uncompressed (below).
- X19, trained without galaxies, is still the best: it keeps 0.96 of the
  made galaxies' light, and has the least error on the stars.

### The fit-first collapse

Short replays of a run's start, with the same seed and so the same
batches, found the cause. X21 and X23 jump at the same steps (1,500,
2,750, 3,500), and X22, which drew the same windows, does not. X19's own
recipe on the version 5 train bank, with no galaxy layer and no marks,
jumps at step 1,500 and gives nothing from step 2,000: the bank is the
cause, not the new settings.

Read step by step, the jumps are steps 1,264 and 1,406, and one window at
both: a tile under a star millions of times the noise at its core,
where the noise map, raised by the star's own light, reaches 10,800 times
its median. The noise map was read as its ratio to its median,
uncompressed. On that tile the network's output reached 1,700 (in the
compressed units where a bright core reads about 10), its loss 167, and the
gradient 3,000 times its usual norm. Clipping keeps each step to its usual
length, but every step then points along that one tile's gradient, and the
optimizer's momentum carries it on. Twice in 150 steps was enough. Each
train bank holds four or five such windows. X19 met none at a bad time; the
wider X17 may have.

The noise map is now read through asinh (`--compressed-noise`), and that
tile reads at most 10. The same replay with it passes both steps, and at
step 5,000 it is 5% under the fit's loss on validation, as X19 was there.

### Tenth runs (2026-11-28)

X24 (`fit`) and X25 (`image`) are X21 and X22 with three changes:

- **The noise map read through asinh**, as above.
- **The galaxy layer eased as the spike layer was**: its penalty quadratic
  to an error of 0.25 and weighed four times (`--galaxy-quadratic`,
  `--galaxy-weight`), and a quarter of every batch drawn from the windows
  whose made galaxies top the noise over 500 pixels (`--galaxy-share`; 763
  of the version 5 bank's 8,024).
- **Thin edge-on galaxies** (bank version 6): a quarter of the made
  galaxies are discs of axis ratio 0.05 to 0.2 with a small bulge, for
  IC 4277 and its kind. A disc thin across its minor axis is sampled finer;
  sampled at the pixels' centres alone it is a quarter to a half off.

They trained 40,000 steps on the version 6 banks (8,024 train windows,
560 validation) and are measured beside X19, X20 and X22 on the version 6
validation bank and on whole images. Neither collapsed: X24's training
loss stays under the fit's alone from the start, its validation loss ends
28% under it (0.130, the fit 0.182), and its galaxy layer starts to learn
near step 4,500. Medians over 128 windows of the version 6 validation
bank:

| | stars, rms | sky, rms | cores | made galaxies kept | halos found | spikes found | galaxy layer found |
|---|---|---|---|---|---|---|---|
| the fit alone | 0.605 | 0.059 | 0.146 | 0.95 | | | |
| X19, fit-first | 0.415 | 0.061 | 0.035 | 0.85 | 0.84 | 0.73 | |
| X24, fit-first | 0.425 | 0.067 | 0.020 | 0.98 | 0.80 | 0.72 | 0.76 |
| X20, image only | 0.492 | 0.128 | 0.060 | 0.02 | 0.80 | 0.88 | |
| X22, image only | 0.470 | 0.069 | 0.062 | 0.91 | 0.84 | 0.78 | 0.00 |
| X25, image only | 0.500 | 0.079 | 0.047 | 0.92 | 0.59 | 0.78 | 0.52 |

On whole images, galaxies' light kept, and the light taken out where no
star is listed:

| | NGC 4889 | NGC 4738, 37 × 5 px | IC 4277, 62 × 7 px | Coma, unlisted | M51, unlisted | C925's nebula, unlisted |
|---|---|---|---|---|---|---|
| X19 | 0.97 | 0.28 | 1.00 | 1.2% | 1.5% | 0.30% |
| X22 | 0.97 | 0.92 | 0.39 | 1.5% | 1.7% | 0.90% |
| X24 | 0.97 | 0.90 | 1.00 | 0.8% | 9.4% | 0.76% |
| X25 | 0.90 | 0.99 | 0.97 | 1.2% | 13.7% | 0.57% |

- X24 is the best run on the composites. It leaves half X19's light at the
  stars (0.0006 of it, X19 0.0012), less at their cores (0.020 noise, X19
  0.035), and keeps 0.98 of the made galaxies' light, thin ones too.
- The galaxy layer works in it: it holds 0.76 of the made galaxies' light
  (0.84 under pupil PSFs), and little else (0.011 noise elsewhere). The
  setting that moves galaxies to their own output can be used.
- On whole images it keeps the Coma Cluster's galaxies (0.90 to 1.00 of
  each one's light) and the thin edge-on ones the earlier runs lost.
- Its halos and spikes are a little weaker than X19's: it finds 0.80 of
  the halos' light (X19 0.84), and its spikes' error is 18% higher.
- It carves M51's bulge. X24 and X25 take a ring out of it: within 120 px
  of the nucleus, X24 puts about a tenth of its light each in the stars
  layer, the halos and the galaxy layer, and X25 a fifth in the stars
  layer, where X19 and X22 take nothing. No
  catalogue source lies there, and a flat noise map changes nothing: the
  networks read a galaxy's bright bulge, 250 px across, as a bright star
  and its halo. The made galaxies are 2 to 60 px across.
- It takes out more of bright nebulae's sharp edges than X19. Over the
  composites' structured sky away from stars and galaxies, its error is
  0.11 noise (X19 0.08, X22 0.035, X25 0.044); it errs more than X19 by
  0.1 noise or more in 8 of the 24 windows that have such sky, and the
  edges show in its stars and galaxy layers.
  On C925's nebula it is 1 to 2 noise along the ridge. Emptying the
  stars' places changes nothing.
- X25 learns the galaxy layer as well (0.52), but finds fewer halos (0.59)
  and errs more on the stars than X24.

Next, before longer runs:

1. **Large made galaxies.** Made galaxies up to a few hundred pixels
   across, some with bulges as bright as bright stars, so that a large
   bulge is known as a galaxy's (bank version 7).
2. **Nebula weighed.** The starless image's penalty weighs the sky's
   sharp structure as it weighs stars and galaxies, so that an edge is
   not cheap to lose.
3. **What the galaxy share costs.** X24's recipe without the share of
   galaxy windows, to see whether drawing them takes from the nebulae.

### Made stars brighter than their stacks

X26, X24's recipe without the galaxy share, collapsed near step 1,700 as
X21 and X23 had (its loss the fit's alone from then on), though it read
the noise map through asinh. It was stopped at step 14,000.

Replayed step by step, one train window stands out: it is in 20 of the 39
steps whose loss tops 1.5 times the fit's or whose gradient tops 20 times
its median. At step 1,500 it and another throw the gradient to 256 times
its median and the network's output to 52 (a bright core reads about 10).
Both hold stars of 10^7 to 10^9 times the noise, and the fit's hole under
them is millions of times the noise deep over a third of the tile.

No stack is that bright: the stacks these windows came from peak at 3,000
to 13,000 times their noise. They do not clip, so no clip level was known,
and their clean-sky star tables list stars of magnitude -5 to -7 against a
median of 17, measured from the wings of saturated stars. A made star drawn
from those magnitudes went in as it was. Every bank so far holds such
windows; X24 met them at better times.

From bank version 7, a made star's peak is at most the stack's own
brightest pixel where the stack does not clip, and 100 times the clip
level where it does (a saturated star's core runs past it). It is listed
at the light it was put with. Cut so, the worst of those stacks' windows
peak at 13,500 times the noise, not 10^8.

### Eleventh runs (planned)

- **Bank version 7.** A fifth of the windows hold one large made galaxy,
  centred in the window's middle three quarters. Its disc has a half-light
  radius of 15 to 150 px, and three in five are wound into two arms. Its
  bulge is 1 to 12 star widths across. The disc's middle is 2 to 300 times
  the noise, and the bulge's blurred peak 1 to 100 times the disc's: up to
  a bright star's, and past where the stack clips. Three in ten carry a
  catalogue source at their middle. And no made star is brighter than its
  stack allows (above).
- **Nebula weighed** (`--structure-weight`). The loss weighs the sky's
  sharp structure away from stars and galaxies as it weighs stars: ten
  times. Sharp structure is where the truth's 5 px mean is off its 65 px
  mean by over twice the noise, within 2 px of such a place, and with the
  65 px box all valid. It covers 0.3% of the version 6 train bank's pixels,
  so the stars' share of the loss moves only from 0.383 to 0.376. The
  evaluation now reports the error over it, away from stars (4 px) and
  galaxies (15 px), as `structure_rms`.
- **X27**: X24's recipe on the version 7 banks with the structure weighed.
  **X28**: the same without the galaxy share, the question X26 was to
  answer. Both 40,000 steps, measured beside X24, X19 and X22 on the
  version 7 validation bank, and on whole images.
- **X29** and **X30**: the same two on the version 6 banks while the
  version 7 ones are cut, so the structure weight's effect is seen apart
  from the new bank's. The version 6 train bank's seven windows whose stars
  peak past 300,000 times the noise are left out (`--skip-peak`); below
  them the brightest windows peak near 200,000, as a clipped stack can.

### Eleventh runs: the structure weight on version 6 (2026-11-29)

X29 and X30 ran their 40,000 steps without collapse, the seven windows
left out. On the version 6 validation bank (128 windows; medians over all
of them, means where they say so; errors in the noise):

| | structure | structure, mean | stars | sky | cores | galaxies kept | halos found | spikes found | galaxies found |
|---|---|---|---|---|---|---|---|---|---|
| X24 | 0.63 | 6.0 | 0.425 | 0.067 | 0.020 | 0.976 | 0.80 | 0.72 | 0.76 |
| X29 | 0.081 | 0.56 | 0.429 | 0.060 | 0.038 | 0.952 | 0.50 | 0.36 | 0.31 |
| X30 | 0.10 | 0.84 | 0.411 | 0.052 | 0.032 | 0.958 | 0.83 | 0.68 | 0.49 |
| X19 | 0.13 | 3.9 | 0.415 | 0.061 | 0.035 | 0.846 | 0.84 | 0.73 | |
| X22 | 0.057 | 1.08 | 0.470 | 0.069 | 0.062 | 0.910 | 0.84 | 0.78 | 0.00 |
| X25 | 0.39 | 4.2 | 0.500 | 0.079 | 0.047 | 0.920 | 0.59 | 0.78 | 0.52 |

- **The weight does what it was for.** The error over a nebula's sharp
  structure falls six to eight times against X24's, in the median and in
  the mean: X24 was the worst of the fit-first runs there, and X29 and X30
  are now the best, near the image-only X22.
- **It costs the cores a little.** Their mean error goes from 0.020 to
  about 0.035, X19's level, and the light left from 0.0006 to 0.0012. The
  galaxies kept drop from 0.976 to 0.95.
- **Without the galaxy share (X30) is better** on nearly every measure:
  stars, sky, cores, and above all the layers. X29's halos, spikes and
  galaxies found fall to half X24's; X30's halos and spikes are X24's, its
  galaxies found 0.49 against 0.76. With both the structure weight and the
  galaxy share, a quarter of each batch is galaxy windows and the sharp
  sky weighs ten times, and the halo and spike windows lose their share.
- On whole test images:
  - **M51 keeps its core.** X24 took the nuclei of M51 and NGC 5195 out
    as stars, and 9.4% of the light it took out lay where the catalogue
    lists no star. X29 and X30 keep both nuclei, and that share falls to
    1.6% and 2.0%.
  - **Coma's galaxies** are kept as X24 kept them (0.92 to 1.00 of the
    large ones' light), except NGC 4738, edge on, of which X29 keeps 0.65.
  - **The nebula's ridges** (C925) are about as before: the light taken
    out off the catalogue's stars is 0.7% to 0.8% for all three, and each
    still bites small notches out of an edge where an unlisted star sits
    on it.
  - **Bright stars** leave the least behind in X30's.
- So the structure weight stays, and the galaxy share goes, or is made
  smaller, unless the version 7 banks (X27, X28) say otherwise.

### Bright stars' halos cut short

On the Coma Cluster (Ultracat, 2.1 px stars, 254 frames) every run leaves
its brightest stars (G 4 to 6) as a dark disc in a bright ring about 45 px
out. Their light over the sky, in noise units, in rings out from the star:

| | 8 px | 20 px | 36 px | 48 px | 60 px | 76 px |
|---|---|---|---|---|---|---|
| input | 178 | 45 | 10 | 5.3 | 3.4 | 2.4 |
| the fit alone | 114 | 45 | 10 | 5.2 | 3.4 | 2.4 |
| X24 | -0.3 | 1.2 | 3.5 | 4.8 | 2.8 | 2.0 |
| X30 | -0.8 | 0.9 | 3.3 | 5.1 | 2.5 | 2.1 |

- The fit takes out the core and leaves the halo, which falls as r^-2 to
  r^-2.5 from 8 px on and still stands two to three times the noise at
  80 px. The networks take it out to about 40 px, and leave the rest.
- The clean skies mask real stars' glow, so the only halos the runs learn
  are the made ones, and those ended at 6 × 8 star widths: 48 px on 2 px
  stars, faded from 36 px. The runs take out just as far as they saw.
- On stacks of 10 px stars (C925) and on shallower 2 px ones, the same
  runs leave no ring: there the made halos reached far enough.

**Bank version 8.** A made halo is drawn as far as its light stays over a
twentieth of the noise, up to 511 px, past the window's edge if it runs
on, and its tail is as shallow as the real ones (β 1.1 to 2, from 1.2).

### After sharpening

Taking the stars out of a sharpened image will be among the commonest
uses. The six test stacks were sharpened as the sharpening goal sharpens,
at a middle and a strong setting, and run through X24 and X30:

- After the strong sharpening, both runs leave the Coma Cluster's
  brightest stars whole. The fit, with the PSF field measured on the
  sharpened image, gives the brightest a negative flux and calls it a poor
  fit, so it takes none of it out; and the networks, which have only met
  stars the fit took most of, leave what it leaves. X30 even lifts their
  cores.
- The runs have never met a sharpened image: tighter cores, halos shrunk
  or grown, a clipped core sharpened into a peak.
- It is the 2 px stars that fail. X30's light left at the brightest two
  stars' middles (in noise units; the input's there is 900 to 9,000):

  | | middle sharpening | strong sharpening |
  |---|---|---|
  | C925, 10 px stars (two stacks) | -3 to 1 | -4 to 1 |
  | Ultracat, 2 px stars (four stacks) | 4 to 58,000 | 2 to 31,000 |

  On the 10 px stars the sharpened halos come out as cleanly as the raw
  ones. On every Ultracat stack at least one of the two brightest is left
  in part or whole, often brighter than it came in. (Those four stacks are
  the ones the test fitted without a saturation level; see "The sharpened
  tests had no saturation level" below.)

**Sharpened composites.** `cut-starless --sharpened SHARE` sharpens that
share of the composites before they are fitted, by a sharpener drawn from
those given (`--sharpener`, repeated): `deconvolve`, a linear Gaussian
deconvolution to 0.5 to 0.85 of the stars' width, or any other as
`module:function`. The input is sharpened, and the starless truth is the
clean sky (with its galaxies) sharpened alike, so the stars layer is what
sharpening the composite adds to it and the two add back to the input. The
halos' and spikes' light is what sharpening adds with each over the
starless truth, the galaxies' what it takes away without them. The fit
runs on the sharpened input, its PSF field measured there, as at runtime,
and so fails there as it fails on real sharpened stacks, which is what the
network learns to heal. A sharpener that finds the PSF from the image
itself must be given one width for all of a composite's planes: the
starless truth has no stars to find it from, and sharpened unalike, the
galaxies leave a disc of their own in the stars layer.

### Eleventh runs: the version 7 banks (2026-11-29)

X27 and X28 ran their 40,000 steps on the version 7 banks without
collapse. On the version 7 validation bank (128 windows, a fifth with a
large made galaxy; medians, means where they say so; errors in the noise):

| | structure | structure, mean | stars | sky | cores | galaxies kept | halos found | spikes found | galaxies found |
|---|---|---|---|---|---|---|---|---|---|
| X24 | 1.17 | 7.3 | 0.429 | 0.091 | 0.029 | 0.969 | 0.68 | 0.62 | 0.62 |
| X27 | 0.145 | 0.40 | 0.472 | 0.069 | 0.030 | 0.927 | 0.35 | 0.19 | 0.17 |
| X28 | 0.136 | 1.53 | 0.424 | 0.063 | 0.036 | 0.955 | 0.54 | 0.45 | 0.39 |
| X19 | 0.30 | 3.6 | 0.418 | 0.069 | 0.021 | 0.910 | 0.80 | 0.71 | |
| X22 | 0.105 | 2.6 | 0.477 | 0.068 | 0.049 | 0.961 | 0.61 | 0.81 | 0.00 |

- **The version 7 banks agree with version 6.** The structure weight cuts
  the error over sharp structure eight times against X24's, and without
  the galaxy share (X28) the stars, sky and layers are better than with it
  (X27), whose spikes and galaxies found fall to a third of X24's.
- **The layers cost more here.** X28 finds 0.54 of the halos' light where
  X24 finds 0.68; on version 6, X30 found as much as X24. The large made
  galaxies, with the sharp sky weighed ten times, take a share of the loss
  the halos and spikes had.
- So the twelfth runs keep the structure weight and drop the galaxy
  share.

### Twelfth runs (planned)

- **X31**: X30's recipe (the structure weight, no galaxy share) on the
  version 8 banks, whose made halos reach as far as their light, for 80,000
  steps: longer has helped more than wider.
- **X32**: the same on the version 8 sharpened banks, half of whose
  composites are sharpened: two in three as the sharpening goal sharpens,
  at drawn settings (stars sharpened 0.2 to 0.7, the rest 0.25 to 1, the
  halos shrunk by up to half or grown a fifth), one in three by `deconvolve`.
  Of the validation bank's 556 windows, 304 are sharpened.
- Both measured with X30 and X28 on the plain and the sharpened version 8
  validation banks, and on the test stacks raw and sharpened.

### Twelfth runs: long halos and sharpened composites (2026-11-29)

Both ran their 80,000 steps without collapse. On the version 8 validation
banks (128 windows each; medians, means where they say so):

| | plain: structure | plain: stars | plain: sky | plain: halos found | plain: galaxies found | sharpened: structure | sharpened: cores, mean | sharpened: halos found |
|---|---|---|---|---|---|---|---|---|
| X30 | 0.086 | 0.424 | 0.064 | 0.81 | 0.46 | 0.100 | 1.35 | 0.52 |
| X31 | 0.082 | 0.406 | 0.052 | 0.76 | 0.60 | 0.089 | 1.86 | 0.55 |
| X32 | 0.237 | 0.435 | 0.072 | 0.52 | 0.32 | 0.247 | 1.08 | 0.34 |
| X28 | 0.128 | 0.425 | 0.064 | 0.60 | 0.39 | 0.149 | 1.36 | 0.32 |

On the sharpened bank no run finds the spikes: of its 128 windows 25 have
spike light over the noise, 17 of them sharpened, where the spikes,
narrowed, cover a few tens of pixels.

The test stacks tell the two apart more plainly. Light left at the middle
of each stack's two brightest stars, in noise units (the input's there is
900 to 9,000):

| | X30 | X31 | X32 |
|---|---|---|---|
| raw, C925 (two stacks) | -3 to 1 | -1 to 0.3 | -1.5 to 4 |
| raw, Ultracat (four stacks) | -6 to 15 | -0.1 to 1.8 | 0 to 152 |
| sharpened, C925 | -4 to 1.5 | -2.6 to -0.3 | -2.1 to 0.2 |
| sharpened, Ultracat | 2 to 58,000 | 13 to 9,800 | -1 to 10 |

- **X31 fixes the Coma ring.** Around the brightest star X30 left 3 to 5.5
  times the noise from 32 to 52 px out; X31 leaves at most 1.9 anywhere to
  80 px. The halos drawn as far as their light reaches did what they were
  for. On raw stacks X31 is the best run yet.
- **X32 takes the stars out of sharpened images.** Every bright star on the
  sharpened Ultracat stacks comes out, the worst to 10 times the noise
  where X30 left up to 58,000 and X31 up to 9,800.
- **But X32 forgets the raw halos.** On the raw Coma stack it leaves the
  brightest star's halo whole from 16 px out, and 150 times the noise at
  its middle, where the fit, failing, took out far too much. On the plain
  validation bank it finds two thirds of the halos X31 does, and its error
  over sharp structure is three times X31's.

**Several banks at once** (`train-starless --more-bank`, repeatable):
windows are drawn from all the banks given as from one, so the version 8
bank and the version 8 sharpened one together give a run a quarter of its
composites sharpened, and twice the raw windows of either.

### Thirteenth run: both version 8 banks (2026-11-30)

X33 is X31's recipe for 80,000 steps on the version 8 bank and the version
8 sharpened one together. It ran without collapse. On both validation
banks (128 windows each; medians, means where they say so):

| | plain: structure | plain: cores, mean | plain: halos / spikes / galaxies found | sharpened: structure | sharpened: cores, mean | sharpened: halos / galaxies found |
|---|---|---|---|---|---|---|
| X31 | 0.082 | 0.166 | 0.76 / 0.55 / 0.60 | 0.089 | 1.86 | 0.55 / 0.55 |
| X32 | 0.237 | 0.117 | 0.52 / 0.33 / 0.32 | 0.247 | 1.08 | 0.34 / 0.33 |
| X33 | 0.156 | 0.098 | 0.71 / 0.63 / 0.62 | 0.226 | 1.01 | 0.58 / 0.70 |

Light left at the middle of each test stack's two brightest stars, in
noise units:

| | X31 | X32 | X33 |
|---|---|---|---|
| raw, C925 | -1.3 to 0.3 | -1.5 to 4.3 | 0.1 to 1.0 |
| raw, Ultracat | -0.1 to 1.8 | 0.0 to 152 | -0.1 to 7.3 |
| sharpened, C925 | -2.6 to -0.3 | -2.1 to 0.2 | -1.2 to 3.1 |
| sharpened, Ultracat | 12.7 to 9,800 | -1.0 to 10.4 | 0.5 to 43 |

- **X33 takes the bright stars out of raw and sharpened images alike.**
  On the raw Coma stack the brightest star leaves 7 times the noise at its
  middle and is within 1 of the sky's level by 28 px, where X32 left its
  halo whole. On the sharpened Coma stacks it leaves 12 to 43 at the
  middle, more than X32's 3.5 to 10, but X32 leaves a rim of 8 to 28 from
  12 to 20 px out where X33 leaves 2 to 4. Everywhere else it leaves at
  most 6.
- **It keeps the galaxies** (the Coma galaxies 0.97 to 1.01 of their
  light, NGC 4738 whole where X32 kept 0.82), and its share of taken-out
  light where no star is, 0.15% to 1.4%, is about X31's.
- **But it carves bright nebula.** Its error over sharp structure is
  twice X31's on the plain bank, and on one Ultracat stack it takes 16% of
  a bright ridge's light, and up to 37% sharpened, where X31 takes 1% to
  11%. The other stacks show no such carving.
- On the raw Coma stack the halos X31 and X33 take out of the brightest
  stars end at straight edges (see the fifteenth run: not the tiles, the
  network's reach).

### Fourteenth run: the sharp sky weighed twice as much (2026-11-30)

X34 is X33 with the sharp sky weighed twenty times rather than ten. It ran
its 80,000 steps without collapse, but its halo loss ended where it began.

| | plain: structure | plain: halos / spikes / galaxies found | plain: galaxies stray | sharpened: structure | sharpened: cores, mean |
|---|---|---|---|---|---|
| X31 | 0.082 | 0.76 / 0.55 / 0.60 | 0.014 | 0.089 | 1.86 |
| X33 | 0.156 | 0.71 / 0.63 / 0.62 | 0.015 | 0.226 | 1.01 |
| X34 | 0.111 | 0.47 / 0.35 / 0.16 | 0.060 | 0.163 | 1.13 |

Share of the light of two bright ridges on the Ultracat stack X33 carved,
taken out (raw, then the two sharpenings):

| | first ridge | second ridge |
|---|---|---|
| X31 | 0.008, 0.008, 0.015 | 0.053, 0.089, 0.108 |
| X33 | 0.160, 0.201, 0.208 | 0.152, 0.328, 0.371 |
| X34 | 0.042, 0.046, 0.071 | 0.084, 0.096, 0.106 |

- **The ridges come back**, to about X31's share.
- **The halos and galaxies go.** On the raw stacks the middle of a bright
  star is left at up to 420 times the noise (X33: 7). The two brightest in
  Coma keep their halos whole from 28 px out raw and 20 px sharpened, as
  X32 did, where X33 takes them to within 2 of the sky; sharpened, they
  leave rims of 19 to 60 from 8 to 16 px out. NGC 4738 keeps 0.63 of its
  light.
- The weight takes from the layers what it gives the sky. Weighing it
  harder is not the way to keep X33's stars and X31's nebula.

### Fifteenth run: both banks, twice as long (2026-11-30)

X35 is X33 for 160,000 steps: with both banks a run has twice the windows,
so at 80,000 steps X33 saw each half as often as X31 saw its own. It ran
without collapse.

| | plain: structure, median / mean | plain: stars | plain: sky | plain: halos / spikes / galaxies found | plain: galaxies kept | sharpened: structure, median / mean | sharpened: cores, mean |
|---|---|---|---|---|---|---|---|
| X31 | 0.082 / 0.61 | 0.406 | 0.052 | 0.76 / 0.55 / 0.60 | 0.976 | 0.089 / 0.52 | 1.86 |
| X33 | 0.156 / 1.80 | 0.409 | 0.063 | 0.71 / 0.63 / 0.62 | 0.972 | 0.226 / 1.03 | 1.01 |
| X35 | 0.164 / 0.90 | 0.393 | 0.051 | 0.82 / 0.72 / 0.75 | 0.982 | 0.125 / 0.42 | 1.02 |

Share of the two bright ridges' light taken out (raw, then the two
sharpenings), and the light left at the middle of each test stack's two
brightest stars, in noise units:

| | first ridge | second ridge | raw, C925 | raw, Ultracat | sharpened, C925 | sharpened, Ultracat |
|---|---|---|---|---|---|---|
| X31 | 0.008, 0.008, 0.015 | 0.053, 0.089, 0.108 | -1.3 to 0.3 | -0.1 to 1.8 | -2.6 to -0.3 | 12.7 to 9,800 |
| X33 | 0.160, 0.201, 0.208 | 0.152, 0.328, 0.371 | 0.1 to 1.0 | -0.1 to 7.3 | -1.2 to 3.1 | 0.5 to 43 |
| X35 | 0.011, 0.013, 0.014 | 0.090, 0.108, 0.118 | 0.0 to 1.1 | 0.4 to 3.0 | -1.3 to 1.2 | -2.3 to 3.3 |

- **X35 is the best run yet.** It keeps the bright ridges as X31 does and
  takes the bright stars out of raw and sharpened stacks alike: no star's
  middle is left above 3.3 times the noise, where X31 left up to 9,800 on
  the sharpened Ultracat stacks and X33 up to 43 on the sharpened Coma.
  It finds the most of each layer of any run, and its stars and sky are
  the closest.
- **The median error over sharp structure on the plain bank is still
  X33's**, twice X31's, though its mean is half X33's, and on the
  sharpened bank it is second only to X31. On the Ultracat stack X33
  carved, its heaviest light taken where no star is lies in bright stars'
  outer halos, not in the nebula.
- It keeps the galaxies (the Coma galaxies 0.97 to 1.00, NGC 4738 whole),
  and its share of taken-out light where no star is, 0.11% to 1.3%, is
  the lowest of the three on most stacks.
- **What is left:** the brightest Coma star keeps up to 2.4 times the noise
  above the sky from 8 to 28 px out (X31 none), and its taken-out halo
  ends in a square about 100 px from the star, where the input's halo is
  still 0.5 to 1 times the noise.

**The square is the network's reach, not the tiles.** It falls in the same
place whatever the tile grid, and a pixel's output depends on the input
only within 100 px of it (five levels: the gradient of one output pixel is
zero past 101 px). A pixel further than that from a star cannot see it, so
cannot tell its halo from the sky. Tiling cannot mend this; the network
has to be told where the bright stars are from further off, or reach
further itself.

### Sixteenth run: the starlight from beyond reach (2026-12-01)

X36 is X35 with one more read, `--reach`: the fit's model of the stars'
light, summed in 8 px cells and spread by (1 + (r / 16 px)²)⁻¹ out to
512 px, then read on the asinh of its ratio to 1,000 times the noise. It is
made over the whole window in training, and over the whole image before
tiling, so a tile hears of a bright star far outside it. It costs about
1 ms a window and ran without collapse, at 192 ms a step against X35's 145.

| | plain: structure, median / mean | plain: stars | plain: sky | plain: halos / spikes / galaxies found | plain: galaxies kept | sharpened: structure, median / mean | sharpened: cores, mean |
|---|---|---|---|---|---|---|---|
| X31 | 0.082 / 0.61 | 0.406 | 0.052 | 0.76 / 0.55 / 0.60 | 0.976 | 0.089 / 0.52 | 1.86 |
| X35 | 0.164 / 0.90 | 0.393 | 0.051 | 0.82 / 0.72 / 0.75 | 0.982 | 0.125 / 0.42 | 1.02 |
| X36 | 0.105 / 0.91 | 0.397 | 0.050 | 0.84 / 0.81 / 0.77 | 0.985 | 0.101 / 0.335 | 1.09 |

| | first ridge | second ridge | raw, C925 | raw, Ultracat | sharpened, C925 | sharpened, Ultracat |
|---|---|---|---|---|---|---|
| X35 | 0.011, 0.013, 0.014 | 0.090, 0.108, 0.118 | 0.0 to 1.1 | 0.4 to 3.0 | -1.3 to 1.2 | -2.3 to 3.3 |
| X36 | 0.013, 0.014, 0.017 | 0.074, 0.141, 0.206 | -0.5 to 0.7 | -0.6 to 2.7 | -1.1 to 1.8 | -1.4 to 1.1 |

The brightest Coma star's halo, raw: the median light above the sky
(320 to 400 px out) in 8 px rings, in noise units:

| from the star | 48 px | 64 px | 80 px | 96 px | 112 px | 128 px | 160 px |
|---|---|---|---|---|---|---|---|
| input | 4.0 | 2.1 | 1.3 | 0.9 | 0.7 | 0.5 | 0.4 |
| X35 | 1.0 | 0.9 | 0.9 | 0.8 | 0.7 | 0.6 | 0.4 |
| X36 | 0.4 | 0.4 | 0.4 | 0.5 | 0.5 | 0.5 | 0.4 |

- **The square is gone, and the bank scores are the best yet.** The light
  X36 takes out about Coma's two brightest stars is as strong along the
  diagonals as along the axes at every radius, so it ends in a circle, not
  a square. X36 finds the most of every layer. Its sky is the closest, and
  its mean error over sharp structure on the sharpened bank is the lowest
  of any run. On the plain bank, its median error there is back near X31's.
  It leaves less light where no star is listed than X35 does on 15 of the 18
  stack views (six stacks, raw and both sharpenings). The exceptions are
  Coma's three views, because X36 takes more of its halos and they reach
  past the listed stars, and the raw a68180 stack, by a little. It brings the
  sharpened Ultracat stars' middles to within 1.4 times the noise, where X35
  left up to 3.3.
- **But it still stops about 115 px out.** The light it takes out falls to
  exactly nothing by 112 to 128 px from both Coma stars (X35: 96 px). Past
  that, the starless image there is the fit's own, and the fit's wing (a
  Moffat of the field's FWHM) has faded long before the real halo has. About
  the brightest star, what X36 leaves is a smooth 0.4 to 0.5 times the noise
  out to the point where the input's halo falls to that level, with no edge.
  About the second, it leaves 0.9 inside 64 px and 1.2 at 100 px, where the
  input's halo carries on: a disc 0.3 times the noise darker than the halo
  around it.
- **The reach plane tells the network where the star is, not how much halo
  it has.** On the plain bank's validation windows, both runs find about
  half the faint halo light 100 to 300 px from a halo's star (0.43 to 0.61
  of it), and X36 no more than X35. Halos in the banks vary widely in their
  share of the star's light, width and fall-off. Sub-noise light at that
  distance can't be told apart from a sky gradient within the network's
  ±101 px, so the network hedges.
- **It carves the bright ridge after sharpening.** It takes 14% and 21% of
  the second ridge's light after the two sharpenings, where X35 took 11% and
  12%. On the raw stack it takes less than X35.

**Next: measure the halo in the fit.** The fit gives each bright star's
wing a Moffat of the field's FWHM and β. That shape falls far faster than a
real halo, so it ends where the network's reach does. Taking each bright
star's wing from the image's own radial profile instead (ring medians out
to 512 px, about the sky beyond) would give the network the halo's amount,
not only its place, from the image alone. The banks' fit planes would have
to be cut again, and a run trained on them.

### Seventeenth run (planned): halos measured in the fit (2026-12-01)

The fit now takes each bright star's halo out as it is measured on the
image (`starless_sky.haloed`), and the version 9 banks are cut with it.
Getting there took several tries on the real test stacks. Each failure is
worth recording:

- **Rings read against a far sky.** A ring's light, as a quantile of its
  sectors' medians, was read over the sky 512 to 640 px out. That over-took
  every star by 0.7 to 1.4 times the noise. A sloping sky puts a ring's
  lower sectors below its mean, and Coma's brightest star still has light
  past 512 px.
- **A plane, bends and a power law.** A plane fitted under the rings fixed
  the slope. A power law plus a constant then took out the sky the plane
  misses, which brought both Coma stars to within 0.3 of the noise. But
  with every star over 20,000 times the noise read this way, the image
  came out pocked with dark discs. Near a vignetted edge, or in the
  cluster's glow, a moderately bright star reads the bend of the sky as its
  own halo.
- **One shape for every star, scaled by flux.** This fails too. The
  brightest stars' fluxes are clipped, and the shape their fainter
  neighbours give falls too soon.
- **Rings 8 px wide, drawn as read.** These stop at a reflection's flat disc
  and dig under it.

What works:

1. A star has its halo taken only if the halo stands over 3 times the noise
   48 px out.
2. The halo is drawn only while it keeps falling at least as r^-0.75. A
   bending sky falls slowly or not at all.
3. The sky under the halo is the median of the rings just past where the
   halo ends, so the cleaned area meets the sky around it.

On the six test stacks this takes halos about 0 to 18 stars a stack. Coma's
brightest star comes out clean into its surroundings, and no nebula is
touched. A reflection's flat disc with a bright rim, around a Coma star by
the image's edge, is not a halo's shape and is left. The step adds 1 to 28 s
a stack.

X37 is X35's recipe on the version 9 banks, without the reach plane: the
fit now carries how much halo light there is, not only where the star is.
X36's reach plane carved the bright ridge after sharpening.

### Seventeenth run: halos measured in the fit, the result (2026-12-02)

X37 trained cleanly in 6.5 hours, with no collapse. It is not better than
X36.

The version 9 validation banks hold the same windows as version 8, with the
same goals. Only the fit's planes differ, so the numbers line up (all
windows, run, median):

| | structure | stars | sky | cores | galaxies kept | halos found | galaxies found |
|---|---|---|---|---|---|---|---|
| X35, plain | .164 | .393 | .051 | .028 | .982 | .82 | .75 |
| X36, plain | .105 | .397 | .050 | .044 | .985 | .84 | .77 |
| X37, plain | .235 | .399 | .051 | .031 | .979 | .72 | .64 |
| X35, sharpened | .125 | .518 | .061 | .069 | .997 | .60 | .73 |
| X36, sharpened | .101 | .516 | .057 | .098 | .998 | .60 | .80 |
| X37, sharpened | .134 | .511 | .060 | .091 | .998 | .52 | .72 |

The mean structure error is worse still: 1.18 and 1.15, against X36's .91
and .34.

**The measured-halo step reads some galaxies as halos.** The fit's own
starless estimate is 41% worse on the plain validation bank than version
8's: its loss is .058, against .041. Window by window, the step is worse on
21 of 560 windows and better on 1. In each of those 21 windows, version 8's
fit was right where version 9 cuts a dark disc 200 to 500 px across and up
to 100 times the noise deep.

All of these windows hold a large made galaxy with a catalogue point on or
beside its nucleus. The rings around that point read the galaxy's light,
falling outward, as a halo. The clipping of odd sectors does not stop it,
because the galaxy fills most sectors. On the six test stacks, no point on
a galaxy was bright enough to pass the step's gate (M51's stack had no star
haloed), so the step looked clean there. A real image with a bright galaxy
nucleus in the catalogue would be carved the same way. The test stacks'
galaxies are kept as X35 and X36 kept them: Coma's at .97 to 1.0 of their
light.

The network learned to repair the fit, and it learned that the fit's halos
are often wrong. Around Coma's second bright star, X37 puts back about the
noise at 32 to 96 px out, where the fit had taken the halo out cleanly.
X37's starless loss ends level with X35's (.0188 against .0185), so the
network makes up for the step without gaining from it.

On the test stacks:

- **The ridge after sharpening is no longer carved.** a68180's bright ridge
  loses .064, .103 and .113 of its light (raw, s50, s70), against X36's
  .074, .141 and .206 and X35's .090, .108 and .118.
- **Unlisted light is higher than X36's** on 15 of the 18 stack views. Coma
  is the exception: .97, 1.32 and 1.33%, against 1.16, 1.42 and 1.50%.
- **More heavy blocks.** On a68180, 18 blocks have over 300 noise-pixels,
  against X36's 10. On Coma after sharpening, 71 do, against 49.
- **Coma's brightest star is cleaner in close.** Within 40 px, X37 leaves 0.1
  to 0.5 times the noise, against X36's 1.1 to 1.4. Past 100 px every run
  leaves the same light, about 0.5 of the noise out to 240 px. The fit reads
  that light, which falls slowly out to 600 px, as the cluster's sky.
- **The taken-out light is round** and ends by 112 px, as with X36.

These stack renders blend tiles as the runtime does. X31 to X36's renders
used a blend that weighted tile edges. That moves 99.9% of pixels by 0.02
of the noise or less, but beside bright stars it moves them by more, so the
comparisons near bright stars are rough. Next, the halo step needs a
test that a galaxy fails, before the banks are cut again:

- A halo is round. A ring's sectors must agree with one another, once the
  plane is fitted, to within a share of the ring's light.
- No halo is taken around a point inside a known galaxy. In the banks, these
  are the made galaxies; at runtime, the catalogue galaxies.

### Eighteenth run (planned): halos that are round (2026-12-02)

The halo step now leaves a star alone in two cases:
- **A lopsided ring.** Each ring is split into sectors and the plane is
  fitted. If the second faintest sector holds under half the light of the
  second brightest, the ring is lopsided. A star whose lopsided ring is over
  10 times the noise gets no halo taken. On made images:
  - a 3:1 galaxy is caught from 50 px out;
  - a 2:1 galaxy from 69 px;
  - a 1.5:1 galaxy from 114 px;
  - round halos are never caught, even beside a sky that bends near the
    image's edge.
- **A star inside a known galaxy.** This covers round, face-on galaxies,
  which the ring test can't catch. Known galaxies are:
  - in the banks, the made galaxies brighter than the noise and the
    catalogue's galaxies;
  - at runtime, the catalogue's galaxies.

When in doubt the step leaves a halo in, since a missed halo costs less than
a carved galaxy. The banks are cut again as version 10. The check against
version 8's validation windows:
- Plain: v10 is worse than version 8 in 4 windows, worse than version 9 in
  none, and better than version 9 in 18. The four are real halos taken about
  1 noise too deep, as version 9 also did; the most any takes over
  version 8 is 5.4 noise. Version 9's 21 galaxy cuts, up to 100 noise deep,
  are gone.
- Sharpened: v10 is worse than version 8 in no window.

The four windows had two causes, found by rebuilding them with the halo
step logged star by star:
- **Stars on a nebula with no halo of their own.** The nebula stood 2 to
  10 times the noise over the plane of the far sky. The strength test was
  read before the sky past the halo was taken off, so these stars passed it
  on the nebula alone. The step then took the nebula's small rise near them,
  1 to 3 times the noise.
- **Nebula on one side of a real halo.** A ring's light is the fitted mean
  of its sectors, so the nebula's sectors raised it, by 1.8 times the noise
  from 30 to 70 px.

Two changes fix both:
- The strength is read over the sky past the halo.
- A ring's halo is at most its second faintest sector, plus 0.15 of the
  noise and 1% of the light. Each sector is read over its own sky past the
  halo, so a sky that bends near the edge cancels out. A steep halo's
  sectors differ by about 0.2 of the noise, by how pixels fall in them;
  the small allowance covers that.

On 18 validation images rebuilt this way, with 3,052 stars bright enough to
have a halo taken:
- **Version 10 took a halo about 80 stars; the new step takes one about 3.**
  Most of the 80 had no halo left at all, and version 10 took up to 5.7
  times the noise near them.
- **Around those 80 stars, from 30 to 200 px, the light left falls from
  0.58 to 0.17 of the noise on average.** It is better about 40 stars and
  worse about 13. The 13 are real halos now left in, such as one of 1.5
  times the noise at 48 px. They are now under the strength bar of 3 times
  the noise.
- **Lowering the bar to 2 or 1.5 gains little.** The light left falls to
  0.16 of the noise, but those bars take halos of 1 to 2 times the noise
  about stars that have none. The bar stays at 3.

The banks are cut again as version 11. X38 is X35's recipe on the version 11
banks, plain and sharpened, on one GPU.

### Eighteenth run: halos that are round, the result (2026-12-03)

The version 11 validation banks passed the check against version 8: no
window worse by over 0.05 of the noise, plain or sharpened, and one better
in each. X38 trained in 6.5 hours with no collapse. Its validation loss
ends at .123, as X37's did.

The step now takes so few halos that the fit's own starless estimate on the
validation banks is the same as version 8's. X38 is close to X35 trained
again, and the numbers show it (all windows, run, median):

| | structure | stars | sky | cores | light left | halos found | galaxies found |
|---|---|---|---|---|---|---|---|
| X35, plain | .164 | .393 | .051 | .028 | .0015 | .82 | .75 |
| X36, plain | .105 | .397 | .050 | .044 | .0028 | .84 | .77 |
| X37, plain | .235 | .399 | .051 | .031 | .0021 | .72 | .64 |
| X38, plain | .173 | .394 | .052 | .030 | .0013 | .82 | .78 |
| X35, sharpened | .125 | .518 | .061 | .069 | .0037 | .60 | .73 |
| X36, sharpened | .101 | .516 | .057 | .098 | .0029 | .60 | .80 |
| X37, sharpened | .134 | .511 | .060 | .091 | .0036 | .52 | .72 |
| X38, sharpened | .133 | .502 | .062 | .079 | .0040 | .58 | .71 |

X37's losses are gone: halos and galaxies are found as often as X35 found
them. X38 leaves the least light on the plain bank and has the lowest star
error on the sharpened one. X36's reach still gives the lowest structure
error.

On the test stacks:

- **The ridge is carved least of any run.** a68180's bright ridge loses
  .051, .060 and .067 of its light (raw, s50, s70), against X37's .064,
  .103 and .113 and X35's .090, .108 and .118. The faint ridge is within
  .02 of its light in every view.
- **Unlisted light is about X37's.** Around .13 to .3% on four stacks, .56
  to .76% on M51's, and 1.15 to 1.52% on Coma's.
- **Coma has the most heavy blocks of any run.** Raw, 171 blocks have over
  300 noise-pixels (X37 133); after sharpening, 87 (X37 71, X36 49). On
  a68180, 13 (X37 18, X36 10).
- **Coma's brightest star is left brighter in close.** Within 16 px, X38
  leaves 1.5 to 2 times the noise raw, and 4 to 7 after sharpening, against
  X37's 0.1 and 3.6 to 4.9. Its second bright star is cleaner: about 1
  noise from 30 to 150 px out, where X37 put back up to 1.7.
- **Galaxies are kept** as before: Coma's at .97 to 1.0 of their light.
- **The taken-out light is round** and ends by 112 px.

The halo step is now safe, but it adds little: on real images it takes a
halo about 3 stars in 3,000, and X38 learns what X35 did. Next, X36's reach
on the version 11 banks, since reach gave the lowest structure error and
the fewest heavy blocks on Coma.

### Nineteenth run: reach on the version 11 banks (2026-12-04)

X39 is X36's recipe, reach included, on the version 11 banks. It trained in
8 hours with no collapse, but its validation loss ends at .145, against
X36's .120 and X38's .123. It trails X36 from the first readings (.225
against .185 at 40,000 steps), most of it in the galaxy layer (.018
against .012 at the end). The validation banks are the same as version 8's
in every plane but the fit, which differs in 2 of 560 windows. X38 tracked
X35 within .002 on the same banks. So reach runs vary more from run to run
than runs without it.

| | structure | stars | sky | cores | light left | halos found | galaxies found |
|---|---|---|---|---|---|---|---|
| X36, plain | .105 | .397 | .050 | .044 | .0028 | .84 | .77 |
| X38, plain | .173 | .394 | .052 | .030 | .0013 | .82 | .78 |
| X39, plain | .090 | .405 | .058 | .024 | .0023 | .77 | .62 |
| X36, sharpened | .101 | .516 | .057 | .098 | .0029 | .60 | .80 |
| X38, sharpened | .133 | .502 | .062 | .079 | .0040 | .58 | .71 |
| X39, sharpened | .136 | .524 | .066 | .072 | .0039 | .55 | .65 |

X39 has the lowest structure error yet on the plain bank, but finds fewer
halos and galaxies, and its mean galaxy error is a third higher than X38's
(2.17 against 1.61).

On the test stacks:

- **Coma's heavy blocks are the fewest of any run.** After sharpening, 17
  blocks have over 300 noise-pixels, against X38's 87 and X36's 49; raw,
  132 against 171. On a68180, 1 against 13.
- **But bright stars keep a ring.** About Coma's two bright stars, X39
  leaves 2 to 3.4 times the noise from 16 to 60 px out, raw and sharpened,
  where X38 leaves 0.3 to 1. The square test shows the same: X39 takes out
  about two thirds of what X38 does at 48 px raw, and a fifth after
  sharpening. X36 also left more light close in than the runs without
  reach.
- **Small galaxies lose more.** PGC 168945 keeps .10 of its light (X38
  .15), and PGC 1715692 keeps .57 after sharpening (X38 .81). Coma's large
  galaxies are kept at .98 to 1.0, as before.
- **Unlisted light and the ridge are about X38's.** Unlisted shares are
  within .16 points of X38's on every stack view: lower after sharpening on
  four stacks of six, higher raw on four. The bright ridge loses .068, .062 and .075
  of its light, against X38's .051, .060 and .067.

Reach trades the heavy blocks on Coma for a ring about bright stars and
weaker galaxies, and this run is weaker than X36 besides. X38 stays the
candidate.

### X38 through the runtime (2026-12-04)

X38, written as a bundle (f32, held to PyTorch within 1e-6), ran through
`seiza model starless` from the runtime branch on the CPU over the six
test stacks, each written as FITS with its plate solution in the headers.
The release build took 37 to 160 s a stack, the fit included. Its layers
add back to the input within .002 of the noise everywhere.

- **The runtime is the trainer's.** The trainer's own account of the
  runtime (`runtime_fit`, then the network tiled as the renders tile it)
  chooses the same stars, refines the same places, and gives the same
  starless image to .025 to .08 of the noise at the 99.9th percentile on
  every stack. More than 1 noise apart: at most 6 pixels in 100,000.
- **With the stars it lists itself**, from the deep catalogue, the
  runtime shows the clean-sky pass's stars: 8131 of 14,015 and 5 found by
  the detector on a C925 stack, as recorded; 164,843 of 298,538 on an
  Ultracat stack, against 164,833. Against the Python renders, which fit
  the clean-sky pass's own table, the starless images differ by .49 and
  .53 of the noise at the 99.9th percentile, half of what X38 and X39
  differ by. The differences go both ways: 118 stars of 165,000 are left
  at a signal to noise of 3 or more that the render took, 64 taken that
  it left. The worst are a bright nebula's rim and a galaxy's nucleus,
  where the two fits' small differences (places solved again, to .2 to
  .3 px, and refined stars chosen by a first fit's flux) move the network
  most.
- **A list already chosen is chosen again.** Given the clean-sky table
  itself as its list, the runtime fits a shorter list than the catalogue's,
  so faint stars' first fits change, and 5 to 15% of them fall under the
  signal-to-noise cut. The network then leaves them: 3800 to 13,000 stars
  at a signal to noise of 3 or more on the Ultracat stacks. A list given
  with `--star-list` should be the catalogue's, not stars already chosen.
- **The other two, from the catalogue too.** The densest Ultracat stack
  shows 587,174 of 988,703 catalogue stars and 12 detected, against the
  record's 587,185; the Coma stack 14,493 of 16,470 and 14 detected (210
  left as galaxies' own), against 14,504. Against the renders: .93 and
  .15 of the noise at the 99.9th percentile; 555 of 586,530 stars left at
  a signal to noise of 3 or more, 317 taken, on the dense stack, most of
  them at magnitude 17 to 21; 22 and 26 of 14,493 on Coma. The saturated
  star centred on the dense stack's top row, left whole when the runtime
  was given the table, goes as in the render.
- **A galaxy the object catalogue lacks.** On an Ultracat stack, a small
  galaxy no object catalogue entry covers carries three catalogue
  "stars" on its nucleus (magnitudes 12.3, 12.7 and 18.2). Both fits take
  them out and leave the core near the sky: 136 over its middle 5 by 5
  pixels in the render's fit, 62 in the runtime's, which refines all three
  by its first fit's flux. From the render's fit the network gives the
  nucleus back as a galaxy (846 at its peak, against 938 in the input);
  from the runtime's deeper fit it does not (234). The network's galaxy
  call there hangs on the fit's depth; only an object catalogue entry
  keeps it safely.
- **Why the runtime's fit is deeper there.** Crossing the two fits' star
  lists and refine marks pins it on the marks: the runtime's list with the
  render's marks gives the render's core, and the render's list with the
  runtime's marks the runtime's. Four 19th to 20th magnitude stars 17 to
  27 px out sit on the galaxy's outer light; fitted at their listed places,
  the first fit reads that light as theirs and marks them for refining,
  where the clean-sky table's flux, like a bank's true flux, leaves them
  fixed. Refined beside the nucleus they draw its fitted background down
  (132 to 122) and the core with it. Elsewhere the marks agree: every star
  brighter than about magnitude 16 is marked alike on all four stacks, and
  1 to 3% of the marked faint ones differ.
- **Marks from the magnitude.** Marking a catalogue star by the flux its
  magnitude predicts (the first fit's magnitude scale), alone or as well as
  by its first fit's flux, keeps the nucleus (703 at its peak, against the
  render's 753), changes nothing on Coma and the C925 stack, and leaves the
  rest a little further from the render: on the densest stack 803 and 826
  stars left at a signal to noise of 3 or more where the unchanged runtime
  leaves 774 (of 987,000), on the other Ultracat stack 176 to 179 taken
  where it takes 149. By the magnitude alone, the densest stack marks
  58,000 faint stars more than the table, by the magnitude scale's spread.
  Neither is taken into the runtime: one galaxy kept for a small loss
  everywhere else.
- **Open.** Two soft 14th-magnitude stars on a C925 stack, flagged as
  holes in the clean-sky pass, are left by both ways, more so by the
  runtime; and the galaxy above.

### Twentieth run: the version 12 banks (2026-12-04)

Rather than change the runtime's marks, the banks now fit a composite as
the runtime fits an image (bank version 12, `starless_bank.fitted`): its
catalogue stars and the detector's, a first fit at the listed places, the
stars it shows taken, refined by the first fit's flux. The points plane
comes from the stars taken. Half the listed galaxy nuclei carry one or
two more sources, 0.3 to 1.5 FWHM out and up to 3 magnitudes fainter, as a
catalogue splits a nucleus into stars.

- **Cut with seiza 0.61 on the training machine.** The plain version 11
  validation bank cut there matches the one cut before window for window
  (fit differences up to .003 of the noise). The sharpened one matches
  except in its sharpened windows, whose sharpening differs a little
  between the machines: in those 217 of 560 windows the 99.9th percentile
  of the difference is .05 of the noise in the input (median over windows)
  and .009 in the starless goal, and under one pixel in 1,000 differs by
  more than a tenth of the noise.
- **The banks.** Plain: train 8,028 windows of 512 products, validation
  560 of 140, none dropped. Sharpened: train 7,948 windows (3,950
  sharpened), validation 560 (240), with 6 train products dropped whose
  sharpened image left too few isolated stars for a PSF field.
- **X40** is X38's recipe (structure weight 10, no galaxy share, 160,000
  steps, width 32) on them, the plain and sharpened train banks together.

### Twentieth run: the result (2026-12-05)

On the validation banks X40 is ahead of X38 on the version 12 windows and
level on the version 11 ones: medians on plain v12 sky .063 against .068,
structure .146 against .185, galaxies kept .968 against .961; on sharpened
v12 galaxies kept .970 against .925. It leaves more light in star cores
(.072 against .048 on sharpened v12, .040 against .030 on plain v11).

Through the runtime, from the catalogue, on the six test stacks, it fails:

- **The nucleus is not kept.** The Ultracat galaxy's core comes out at 379
  against X38's 377 and the render's 753; the version 12 banks did not
  teach the network to give it back from the runtime's fit.
- **It adds light at some bright stars.** On the same stack,
  isolated 11th-magnitude stars the fit takes out with a dipole left
  (+320 and -200 over the sky, as with X38) come out of X40 brighter than
  the input: 4,379 at a star whose input peak is 1,680, with as much again
  in the galaxy layer when galaxies are not kept. PyTorch on the same fit
  gives the same (4,550 and 5,787 at two of them, X38 3), so it is the
  network, not the port. Light added where the starless image is above the
  input by 10 noise or more: 25,700 noise-pixels on that stack against
  X38's 5,000, 5,800 against 500 on a third Ultracat stack, 9,200 against
  3,100 on the C925 stack with 8,000 stars; less than X38 on the densest
  stack and Coma (740 against 2,100, 720 against 4,000).

X40 is not a candidate. The added light is unbounded extrapolation: no
bank window has a goal above its input, and X38 handles the same fit
residuals. The likeliest cause is the split nuclei, where a listed source
the fit takes out poorly sits on light the goal keeps.

At the six worst of those stars every layer from PyTorch puts the light in
the starless image: X40's starless image 1,000 to 5,800 over the sky where
the input is 560 to 1,700, its galaxy layer holding 620 to 2,000 of it,
and its halos and spikes under one. X38 gives 2 to 4 there.

### Twenty-first run: the version 13 banks (2026-12-05)

Bank version 13 is version 12 with no galaxy nucleus split into more
sources (`GALAXY_MORE_SHARE` 0): composites are still fitted as the
runtime fits an image. Cut on the training machine with seiza 0.61, the
plain and sharpened banks at once. X41 is X38's recipe (structure weight
10, no galaxy share, 160,000 steps, width 32) on them, the plain and
sharpened train banks together, which tells whether the split nuclei
taught X40 to add light.

The runtime now holds the starless image to the image (see "What a run
takes and gives"), so a model that does this again leaves a star in place
instead of drawing a brighter one. That bounds the failure but does not
take the star out, so X41 is judged on how much the limit takes off, and
in PyTorch without it.

Through the release CLI from the catalogue, the limit moves 5 to 60
pixels in a million and raises none. The light added (the stars output
below −10 of the image's median noise) falls on the Ultracat galaxy's
stack from 25,700 noise-pixels to 1,400 for X40 and from 5,000 to 200 for
X38, on the third Ultracat stack from 5,800 to none for X40, and on the
C925 stack with 8,000 stars from 9,200 to 1,200. What is left is where the
noise map at a pixel is above its median. X40's six worst stars come out
within the noise of the input, the star left in. X38's stars there and
the galaxy's nucleus do not move.

### Twenty-first run: the result (2026-12-06)

Split nuclei were the cause. X41's light added through the runtime,
without the limit (a build of the commit before it) and with it:

| stack | X38 | X40 | X41 | X41 held |
|---|---|---|---|---|
| Ultracat galaxy | 5,010 | 25,707 | 1,452 | 498 |
| third Ultracat | | 5,769 | 967 | 11 |
| C925, 8,000 stars | | 9,214 | 9,664 | 1,538 |

At the Ultracat galaxy's six worst X40 stars, X41's starless image is 3 to
6 over the sky, as X38's is, and its galaxy layer under 2. On the C925
stack the light is added at a few stars of a 10 px PSF; the limit takes
8,000 of it off.

On the validation banks, all four runs (X38, X40, X41, X42) on the same
windows, medians:

| | X38 | X40 | X41 |
|---|---|---|---|
| v13 cores | 0.035 | 0.050 | 0.024 |
| v13 starless (stars rms) | 0.428 | 0.425 | 0.426 |
| v13s cores | 0.075 | 0.064 | 0.050 |
| v13 spikes found | 0.70 | 0.74 | 0.72 |
| v13 galaxies found | 0.74 | 0.70 | 0.73 |

X41 is level with X38 on the rest and takes the most of the stars' cores
of any run.

The full sheets (the six test stacks, raw and after the sharpening tool)
show one fault X38 lacks. In the Coma Cluster, a galaxy pair's saturated,
unlisted second core (at 1808, 1008) is taken out, a dark hole left at its
middle: 61,000 noise-pixels of unlisted light gone where X38 takes 33 and
X42 11,000. X38's galaxy layer holds that core; X41's holds nothing there.
Elsewhere the four runs are level: unlisted light taken 0.1 to 1.5% of all
taken, the Coma galaxies' light kept 0.98 to 1.0, rings and far halos as
X38's. So X41 is not yet a clear step over X38: it takes cores better and
adds less light, but it can take an unlisted compact core.

### Galaxies

A galaxy is not a star. Small ones look like stars, and a large one's
nucleus does. They are kept in the starless image by default; a setting
moves them to an output of their own (`galaxies`), as the halos' share is
a setting, and the layers still add back to the input.

The runs so far take them out. Two test-split stacks the runs never saw,
the Coma Cluster (Ultracat, G, 254 frames; 395 galaxies in the object
catalogue over it) and the field of M51 (C925, L, 125 frames), share of
each galaxy's light (inside its catalogue ellipse, over the median about
it) left in the starless image:

| | size, px | X11 keeps | X12 keeps |
|---|---|---|---|
| eight of Coma's smallest | 8 | 0.16 to 0.98 | about 0 |
| NGC 4889, elliptical | 52 × 34 | 0.25 | 0.03 |
| NGC 4874, elliptical | 46 × 40 | 0.40 | 0.12 |
| NGC 4921, spiral | 39 × 36 | 0.64 | 0.78 |
| IC 4278 | 39 × 37 | 0.99 | 0.16 |
| IC 4277, edge on | 62 × 7 | 0.99 | 0 |

- The image-only run takes nearly every compact galaxy out with the stars.
- The fit-first run keeps more, but where Gaia lists a galaxy's nucleus as
  a source the fit takes it out as a star, and the network leaves the hole:
  NGC 4874's and NGC 4889's cores, and the nuclei of M51 and NGC 5195.
- Seiza's deep catalogue is Gaia DR3's sources to G 20, with no class, so
  it lists compact galaxies and galaxies' nuclei. The clean skies took them
  out as stars too, so the truth lacks them, and the point plane marks them.
- The made stars fall anywhere, and the clean skies are mostly the Milky
  Way's nebulae, so the networks have seldom seen a compact source to keep.

The plan:

1. **Which sources are galaxies.** The object catalogue lists galaxies
   with their ellipses (`seiza.field_objects`), down to 8 px on the
   Ultracat, and a runtime has it. A catalogue source within a galaxy's
   ellipse is the galaxy's, unless it is a star before it: point-like in
   the first fit and away from the galaxy's middle. Gaia's own galaxy
   candidates and astrometry could make this surer later, in the deep
   catalogue's bundles.
2. **Clean skies keep galaxies.** The galaxies' sources are not taken out,
   so the truth keeps them, and each stack's galaxies are kept with it.
3. **The point plane marks stars only**, and the fit leaves the galaxies'
   sources out, in the banks and at runtime alike.
4. **Made galaxies.** Composites get galaxies as well as stars: a bulge and
   a disc, 2 to 60 px across, of any shape and angle, the smallest as
   small as the stars, at the brightnesses of the stack's own. A
   `galaxies` truth plane holds them; the starless truth keeps them.
   Within the real galaxies' ellipses, the galaxy layer is not penalised
   (their own light is not known apart from the sky's).
5. **A galaxy layer.** The network gives `galaxies` beside the halos and
   spikes. By default it stays in the starless image; a share kept (`kept`)
   moves the rest to the galaxies output.
6. **Measures.** On composites, the made galaxies' light kept in the
   starless image and found in the layer. On the Coma Cluster and M51
   above, the catalogue galaxies' light kept.

## Order of work

1. The clean skies: Gaia fits with the PSF field, and checks that what is
   subtracted is the stars (the halves agree on what is left). Built.
2. The pupil PSF maker and the star-injection bank, with tests that put back
   known stars and find them. Built, and the trainer for both designs.
3. The corpus pairs on the train split.
4. The measures and the sheets.
5. First runs: X1 and X2, above.
6. A `starless` task in `seiza-model` beside `denoise` and `sharpen`,
   mono and RGB: the starless image and the stars layer, written as files
   `seiza color star-stretch` and `screen-star-layer` take, through the C
   ABI, Python and the CLI. Begun (2026-12-01): see Runtime below. The
   network's run, its card and the outputs are built; the catalogue fit
   is not yet ported.
7. Comets, after X41 (below).

### Comets (after X41)

A comet is stacked twice (`seiza stack --comet`): on the stars, where the
comet smears along its path, and on the comet, where each star is a dash
along the comet's motion, most of it rejected. `seiza color comet` joins
the comet stack's starless image to the star stack's star layer. A first
look on C/2025 A6 (Lemmon), 110 raw frames, with X38 (2026-12-05):

- **The star stack works now.** From the catalogue, X38 keeps the smeared
  comet in the starless image: its star layer holds about 1% of the light
  in a band along the path, about the stars there.
  Composed with no protection along the path, X38's star layer leaves no
  coloured smear and keeps the stars up to the coma, which the default
  protection leaves out.
- **The comet stack is refused.** Its stars are dashes, so the runtime
  finds too few round stars for a PSF field (1 of 3) and stops. The
  network has never seen a trailed star.
- **Colour specks.** Each channel lists and fits its own stars, so a faint
  star taken in one channel only leaves a single-colour speck in the star
  layer (the colour open question below).

The work, in order:

1. Let `seiza color comet` take its star layer from the starless model,
   with no path protection when it does.
2. Run on a comet stack with the PSF field and star list of its star stack
   (same grid), each star listed as its dash: the catalogue place moved
   along the comet's track over the stack's exposures, as the stack's
   headers give it.
3. Bank windows with trailed stars: stars drawn as dashes along a track
   with the gaps a reintegration leaves, marked as segments on the points
   plane, the comet's own light kept in the goal, and the fit made from
   the dash list as the runtime would make it.
4. One star list for the three channels.

Bank version 14 makes step 3 (2026-12-05). On the Lemmon red comet stack,
the brightest stars (12,000 times the noise) leave dashes of 10 to 60
times the noise, about 35 px long, one for each run of red frames, striped
by the frames' steps, and faint stars faint streaks. So 15% of a plain
bank's draws are made as a comet stack, a window at a time
(`starless_bank.trailed_window`): 20 to 60 frames in one to four runs with
gaps, the comet moving 10 to 400 px over the stack in any direction, the
reference one of the frames. Each frame's stars (the window's and those
whose tracks cross it) carry the stack's noise times the square root of
the frame count and are rejected per pixel beyond 2.5 to 3.5 times their
robust spread about the median. What is left of them, with its photon
noise, goes on the clean sky, which is the truth. Such a window has no
galaxies, halos or rings, nothing fitted (the fit's starless estimate is
the input and its model zero, as a runtime that fits no PSF to dashes would
give), and its stars marked along their whole tracks
(`starless_bank.segments_plane`). Sharpened banks have none, so X42 trains
on the plain version 14 banks and the sharpened version 13 one.

The check for X42 is the trainer's twin of such a run on the Lemmon red
comet stack: the deep catalogue over its solution, each star marked along
the track the stack's path cards give, nothing fitted. Along the tracks of
the 300 brightest stars away from the comet (within 3 px), the comet stack
holds 223,000 noise-pixels over the sky (99.9th percentile 32 times the
noise). X38 there takes light out along every marked track, dark streaks
over the whole field: −619,000.

#### Twenty-second run: X42 on the comet stack (2026-12-06)

X42 is X41's recipe on the plain version 14 train bank and the sharpened
version 13 one. Along the same tracks:

| | comet stack | X38 | X41 | X42 |
|---|---|---|---|---|
| light over the sky, noise-px | 223,000 | −619,000 | −442,000 | −84,000 |
| 99.9th percentile | 31.8 | 5.8 | 6.4 | 5.6 |

The dashes are gone and so are the dark streaks: X42's starless comet stack
is flat sky between the stars' tracks. On the comet stack windows of the
version 14 validation bank, the mean error on the stretched sky falls from
0.028 (X41) and 0.036 (X38) to 0.008, and the light left from −0.12 to
0.04. On plain windows X42 is a little behind X41 (v13 mean structure
error 0.78 against 0.60).

It bites into the comet, which it has never seen. Within 600 px of the
nucleus, X38 keeps 5% of the comet's light over the sky, X41 38%, X42 69%,
and X42's nucleus peaks at 138 times the noise where the stack's does at
268, with a dark bite beside it where stars' tracks cross the coma.

Through the runtime on plain stacks, X42 adds the least light of any run
(298, 510 and 3,510 noise-pixels without the limit; none with it). But on
the Ultracat galaxy's stack it keeps about eleven more bright stars than
X41 does: of 26,900 8 px blocks where a star peaks over 50 times the
noise, the starless image stands over 30 times the noise in 34 (X41 23,
X38 21). In PyTorch, X42's galaxy layer holds 40 to 290 at those stars'
cores, where X41's holds 1, as X40's did.

Bank version 15 puts the comet in (2026-12-06): half the comet stack
windows hold one, still in every frame and so in the truth with its shot
noise (`starless_bank.comet_light`). A coma falls as 1/√(r² + r₀²) and on
past 15 to 300 px exponentially, its peak 5 to 2,000 times the noise; a
nucleus as wide as the PSF, up to 1.5 times the coma's peak, which no
catalogue lists and no track marks; and a tail of its own direction,
opening as it goes, 2 to 40% of the coma's peak at its base, fading over
30 to 800 px. X43 is X42's recipe on the plain version 15 bank and the
sharpened version 13 one, and is judged on the comet's head, on the dashes
and on the bright stars X42 keeps.

#### Twenty-third run: X43 collapsed (2026-12-06)

X43 learned for 6,500 steps (validation 0.385 against the baseline's
0.411), then, as its learning rate neared the one-cycle peak at step 8,000,
its network died: from step 7,000 to the end it gave the baseline back
(validation 0.412 to 0.411), its last layer's weights shrinking to a
twentieth of X42's under weight decay and its galaxy layer a constant (a
stray galaxy share of 0.23 on every bank). Bank 15 holds nothing it could
blame: no plane is non-finite where a window is valid, and its comet
windows peak at 4,200 times the noise, under the plain windows' 66,000. So
the trainer now takes a run back when it collapses (`collapsed`): one that
came 5% under its baseline on validation and then stands within 0.5% of it
at two checks in a row returns to its best validation's weights and
optimizer state with the learning rate halved, at most four times, each
recorded in the run's `restores`. X44 is X43 again with it.

On the version 15 validation bank's comet stack windows, X42, which never
saw a comet, is already far ahead of X41 and X38 (mean stretched sky error
0.008 against 0.040 and 0.064; light left 0.04 against −0.17 and −0.47),
so X44 has X42 to beat there, and on the comet's head.

The runtime takes a comet stack the same way (2026-12-06):
`StarlessOptions::track`, read by `seiza model starless` from the stack's
`CMTNUCX`, `CMTNUCY` and `CMTPTH` cards (the track is each end of the path
less the nucleus), marks every catalogue star along its track, those off the
image whose tracks reach it too, and measures no PSF and fits nothing. On
the Lemmon red comet stack, X42 through the runtime matches its trainer run
to a median of 0 and a 99th percentile of 0.002 of the noise, and takes out
the same light to 0.01%; the few pixels that differ more (to 6 times the
noise) are where the runtime's limit on added light holds it.

#### Twenty-fourth run: X44, the comet kept (2026-12-07)

X44 is X43 with the trainer's collapse guard. It went past the learning
rate's peak without dying, so the guard never acted (no `restores`), and
ended at 0.120 on validation against the baseline's 0.411.

It keeps the comet. Through the runtime on the Lemmon red comet stack:

| | comet stack | X42 | X44 |
|---|---|---|---|
| comet's light within 60 px of the nucleus kept | | 45% | 99% |
| within 200 px | | 61% | 97% |
| nucleus peak, times the noise | 268 | 138 | 268 |
| light over the sky along the tracks, noise-px | 223,000 | −84,000 | −74,000 |
| its 99.9th percentile | 31.8 | 5.6 | 5.9 |

X42's dark bite where stars' tracks cross the coma is gone; X44 leaves a
few faint ghosts of dashes that X42 did not.

Validation means:

| | v15 X41 | v15 X42 | v15 X44 | v13 X41 | v13 X42 | v13 X44 |
|---|---|---|---|---|---|---|
| stars error | 2.21 | 0.77 | 0.75 | 0.47 | 0.49 | 0.47 |
| cores | 1.92 | 0.71 | 0.50 | 0.085 | 0.097 | 0.061 |
| stretched sky error | 0.040 | 0.008 | 0.010 | 0.004 | 0.004 | 0.005 |
| light left | −0.17 | 0.036 | 0.032 | 0.006 | 0.006 | 0.004 |
| structure error | 0.87 | 0.86 | 1.01 | 0.60 | 0.78 | 0.95 |
| stray galaxy light | 1.51 | 0.84 | 0.38 | 0.031 | 0.034 | 0.033 |

Stars, cores and stray galaxy light improve; the structure error grows on
every bank, a fifth over X42's and 60% over X41's on version 13, though on
the test stacks' crops the starless images of X42 and X44 look alike.

On the plain test stacks X44 is level with X42: the light taken where no
star is listed (1.00% against 1.03% on the C925 galaxy field), the bright
ridges left (11 blocks over 300 noise-pixels on the Ultracat galaxy's stack,
X42 16), the far halos, the galaxies kept (all within 4%) and, after the
sharpening tool, the light dug below the input. Two things stay or grow:

- The Coma core's unlisted light (10,600 noise-pixels at (1808, 1008),
  X42 11,100, X38 33): the hole X41 opened is still there.
- Bright stars kept in the starless image. Through the runtime on the
  Ultracat galaxy's stack, at seven bright stars X42 kept, X44 keeps more at
  five (at (9406, 4844), 313 of 1,420 against 48; at (9197, 6319), 435 of
  568 against 130), and the limit on added light now holds in five 8 px
  blocks (969 noise-pixels in all, to 47 times the noise beside a star at
  (9530, 6290)), where it held in none for X42. After the sharpening tool,
  the two brightest stars of the Coma stack leave cores of 9 and 10 times
  the noise, where X42 left 0.3 and 960.

So X44 is the run for comet stacks, and on plain stacks it trades a little
structure for better stars. Its kept bright stars sit in the galaxy layer
(386 and 447 at the two above), though they are catalogue stars of
magnitude 11 to 12 outside every catalogue galaxy, where that layer's truth
is already nothing. The bank taught it: of bank 15's made galaxies peaking
200 to 5,000 times the noise, half are as compact as its stars of that
peak (their half-peak areas no larger than nine stars in ten), and four in
five of those carry a catalogue mark, so its truth keeps some bright marked
points. The real sky's bright galaxies are large. Bank 16 (2026-12-08)
dims a made galaxy whose peak is at least half a star's of the same light
to peak at most 50 times the noise (`GALAXY_POINT_PEAK`), its catalogue
sources with it. X45 is X44's recipe on the plain and sharpened version 16
banks.

#### The runs after X45 (planned, 2026-12-08)

X38 through X44 share one recipe; only their banks differ. So the sky
structure lost from X41 to X44 (mean `structure_rms` on the version 13
windows 0.60, 0.78, 0.95) came with the trailed and comet windows, or is
the spread between two runs of one recipe, which no run has measured yet.
Five runs follow X45 on the version 16 banks, each X45's recipe with one
thing changed:

| run | change | asks |
|---|---|---|
| X46 | seed 1 | how far two runs of one recipe differ |
| X47 | structure weight 20 | whether the loss wins the structure back |
| X48 | 320,000 steps | whether a longer run does |
| X49 | width 48 | whether a wider network does |
| X50 | width 48, 320,000 steps | both |

Each is measured on the version 16, 15, 14 and 13 validation windows, as
X45 is.

#### Twenty-fifth run: X45 on bank 16 (2026-12-09)

X45 ended at 0.132 on validation against the baseline's 0.411, with no
restore. Version 16's validation windows are version 15's draws with only
the made galaxies dimmed; X44 ended at 0.120 on version 15.

Bank 16 did what it was cut for. Through the runtime on the Ultracat
galaxy's stack, the light left at the seven bright stars X42 and X44 kept:

| star | X42 | X44 | X45 |
|---|---|---|---|
| (8650, 5682) | 11 | 91 | 6 |
| (9397, 5476) | 13 | 36 | 4 |
| (9290, 5554) | 151 | 206 | 7 |
| (9406, 4844) | 48 | 312 | 3 |
| (9197, 6319) | 130 | 435 | 4 |
| (9115, 5453) | 9 | 10 | 4 |
| (5742, 4285) | 967 | 1,324 | 223 |

The light it adds there (the stars output below −10 times the noise) is
62 noise-pixels, on runtime inputs rebuilt on 2026-12-08 where X44's is 31
(969 on the inputs above), and none on the other two Ultracat stacks.

Nearly everything else is worse than X44:

- **Star dashes on the comet stack.** On the Lemmon red stack X45 keeps the
  comet (98% of its light within 60 px of the nucleus and 94% within
  200 px, X44 99% and 97%; the nucleus 266 times the noise, the stack's
  268), but it leaves the brightest stars' dashes nearly whole: the 99.9th
  percentile over the sky along the tracks is 12.2 times the noise, X44's
  5.9.
- **Worse validation, a little everywhere and a lot in a few windows.**
  Means on version 16:

  | | X44 | X45 |
  |---|---|---|
  | stars error | 0.75 | 1.88 |
  | cores | 0.50 | 1.97 |
  | sky error | 0.63 | 0.74 |
  | structure error | 1.01 | 1.12 |
  | galaxy error | 2.26 | 2.81 |
  | stray galaxy light | 0.38 | 0.71 |

  Most of the rise in the stars and cores means comes from a few windows
  of wide stars (below); without the worst of them, the stars error is
  0.69 for X44 and 0.82 for X45. Elsewhere the shift is small but broad:
  X45 is worse than X44 in 107 of 128 version 16 windows on stars and in
  110 on sky, by 3% and 6% at the median, and on version 13 in 113 and
  111, by 4% and 10%. The means there rise further (sky 0.54 to 0.80,
  spikes 2.34 to 3.44), again carried by a few windows. The medians of
  cores (0.028 against 0.033) and of structure on version 16 (0.285
  against 0.320) are better; structure on version 13 is worse at the
  median (0.262 against 0.240).
- **Bright stars kept where stars are wide.** In one version 16 window,
  from a multi-night stack with its own PSF field (FWHM 7.6 px, β 1.91),
  X45 leaves every bright star in the starless image, up to 2,433 times the
  noise above the truth (X44 180); its stars error there is 137 against
  X44's 7.8. Two more windows of wide stars (seeing 6.6 px, and a PSF
  field with β 2.32) go from 1.1 to 6.6 and from 0.8 to 2.5.
- **A galaxy layer in tiles.** The galaxy layer has square-edged patches in
  that window and in a comet window. On the Ultracat galaxy's stack it takes
  nebula into the layer the same way: a fifth of the light within 32 px of
  (6992, 688), where X44's layer holds 0.3%.

The whole-image sheets add two more:

- **Compact galaxies taken.** IC 4277 on the M51 field (62 by 7 px), and
  IC 4021 and IC 4011 in the Coma Cluster (8 px), keep 70 to 74% of their
  light; every earlier run kept 96% or more. The Coma galaxy pair's
  unlisted saturated core at (1808, 1008) is taken as X41 took it: 65,500
  noise-pixels of unlisted light, against X44's 10,600 and X38's 33. A
  compact unlisted source at (4112, 2256), which every earlier run kept,
  loses 60% (2,800 noise-pixels, X44 105).
- **Bright star cores left after sharpening.** On the Coma stack after the
  sharpening tool, the brightest star's core is left at 128 times the noise
  (X44 9.6). On the Ultracat galaxy's stack, six 32 px blocks of bright
  ridge hold over 1,000 noise-pixels each (X44 none).

The rest is level with X44: on the C925 galaxy field the unlisted light is
1.05% of all the light taken (X44 1.00%), and the far halos and the other
galaxies are unchanged.

So X45 takes the bright stars X44 kept, but it is not the more careful
model. It takes compact galaxies too, and keeps stars elsewhere. X46 is
X45 with seed 1, and it shows whether bank 16 or the seed did this. If
X46 shares X45's faults, the bank did. If it has X44's few faults, apart
from the bright stars, the spread between two runs of one recipe is this
large.

#### Twenty-sixth run: X46, X45 with seed 1 (2026-12-09)

X46 is X45 with seed 1, nothing else changed. The seed also draws the
validation windows used during training, so its final 0.275 (against a
baseline of 1.060 on those draws) cannot be set beside X45's 0.132. On all
128 version 16 validation windows, the medians:

| | X44 | X45 | X46 |
|---|---|---|---|
| stars error | 0.447 | 0.459 | 0.485 |
| sky error | 0.083 | 0.088 | 0.106 |
| cores | 0.033 | 0.028 | 0.013 |
| structure error | 0.320 | 0.285 | 0.236 |
| galaxies kept | 0.980 | 0.968 | 0.919 |
| galaxy error | 1.43 | 1.56 | 1.96 |
| stray galaxy light | 0.016 | 0.020 | 0.059 |

Two runs of one recipe differ as much as successive banks did. The mean
structure error on the version 13 windows is 1.05 for X45 and 0.88 for
X46; from X41 to X42 to X44 it went 0.60, 0.78, 0.95. So the structure
those runs seemed to lose is within the spread of one recipe, and a single
run with one thing changed, as planned for X47 to X50, cannot show an
effect of that size. X47 was stopped six minutes in, and the rest of that
plan with it.

Some of X45's faults are its seed's. X46 does not share them:

- **Wide stars.** In the window of wide stars X45 left whole (2,433 times
  the noise above the truth), X46 leaves at most 91 (X44 180).
- **Comet dashes.** On the Lemmon red stack the 99.9th percentile along
  the star tracks is 5.6 times the noise (X45 12.2, X44 5.9).
- **Compact galaxies.** IC 4277, IC 4021 and IC 4011 keep 98 to 100% of
  their light (X45 70 to 74%).
- **The Coma pair's core.** Within 32 px of (1808, 1008) X46's starless
  image keeps 505,000 of the input's 652,000 noise-pixels above the sky
  (X44 555,000, X45 146,000). The compact source at (4112, 2256) keeps 91%
  (X45 40%).

Others follow the bank: both version 16 runs have them, and X44 does not.
(X51, below, has most of these too, on bank 15: they come with seed 1, and
only the sharpened cores follow the bank.)

- **The Ultracat galaxy's bright stars are taken.** Through the runtime X46
  leaves 8 to 24 times the noise at six of the seven stars in the table
  above, and 77 at (5742, 4285) (X45 3 to 7, and 223).
- **The galaxy layer takes nebula, sky and comet.** X46 takes much more
  than X45. Within 32 px of (6992, 688) on the Ultracat galaxy's stack its
  galaxy layer holds two thirds of the light (X45 a fifth, X44 0.3%), and
  at (7312, 1168) nine tenths (X45 2%). Worse, the starless image itself,
  galaxies kept, has holes there: X46 takes a fifth of the nebula's light
  at (7312, 1168) and a seventh at (6992, 688) out with the stars (X45 a
  twentieth and a tenth, X44 under 1%), and on another Ultracat stack all of a
  nebula arc's at (5840, 3344). In the validation windows the layer holds a
  comet's coma, with dark dashes where the stars crossed it, and in another
  the sky with holes at the stars.
- **Bright star cores survive sharpening** (the Coma cores: the test's fault: see "The sharpened
  tests had no saturation level").
  On the sharpened Coma stack the
  two brightest stars' cores are left at 71 and 206 times the noise (X45
  128 and 22, X44 9.6 and 12). On the sharpened Ultracat galaxy's stack,
  71 of the 32 px blocks along bright ridges hold over 300 noise-pixels,
  and 8 over 1,000 (X45 21 and 6, X44 4 and none).

And some are X46's own:

- **The comet is dimmed.** X46 keeps 82% of the comet's light within 60 px
  of the nucleus and 85% within 200 px, and the nucleus peaks at 223 times
  the noise where the stack's peaks at 268 (X44 99% and 97%, X45 98% and
  94%).
- **An edge-on galaxy loses a fifth.** NGC 4738 in the Coma Cluster (37 by
  5 px) keeps 79% of its light; every other run kept 99% or more.
- **Light added.** On the Ultracat galaxy's stack the stars output falls
  below −10 times the noise in six blocks, 433 noise-pixels in all (X45 62,
  X44 31).

So bank 16 fixes the bright stars it was cut for, but in both of its runs
the galaxy layer takes light that is not a galaxy's, and bright cores
survive sharpening. Bank 16 dims each made galaxy as sharp as a star to at
most 50 times the noise, so the galaxy layer's bright targets are all
diffuse, more like nebula; that may be why. But X45 and X46 also changed
the sharpened bank, from version 13 to version 16 (trailed and comet
windows), so either could be the cause. X51 is X44's recipe and banks with seed 1. With X44 it gives two
runs on each bank, and shows which of X44's traits (the Ultracat galaxy's
bright stars kept, the comet kept whole, a clean galaxy layer) belong to
its banks. X52 and X53 follow: X45's recipe on version 16's plain bank
with version 13's sharpened bank, seeds 0 and 1. Set beside X45 and X46,
they show which of the two bank changes made the galaxy layer take nebula.

#### Twenty-seventh run: X51, X44 with seed 1 (2026-12-09)

X51 is X44's recipe and banks with seed 1. Banks 15 and 16 hold the same
draws, apart from bank 16 dimming the made galaxies as sharp as a star, and
the seed fixes both the starting weights and the windows drawn in training.
So two runs with one seed differ only by the bank, and the four runs make a
two-by-two. Medians on version 16's 128 validation windows:

| | X44 | X45 | X51 | X46 |
|---|---|---|---|---|
| bank | 15 | 16 | 15 | 16 |
| seed | 0 | 0 | 1 | 1 |
| stars error | 0.447 | 0.459 | 0.486 | 0.485 |
| sky error | 0.083 | 0.088 | 0.100 | 0.106 |
| cores | 0.033 | 0.028 | 0.035 | 0.013 |
| structure error | 0.320 | 0.285 | 0.201 | 0.236 |
| galaxies kept | 0.980 | 0.968 | 0.929 | 0.919 |
| halos error | 0.88 | 1.05 | 1.35 | 1.35 |
| stray galaxy light | 0.016 | 0.020 | 0.050 | 0.059 |

The seed sets the medians. X51 sits with X46 and X44 with X45 on every row
but cores, which bank 16 lowers at both seeds; the same holds on versions
15, 13 and 13s. Seed 1 keeps more of the sky's structure and does worse on
the other rows.

The whole-image checks split the same way. Most of what X46 was charged
with above comes with seed 1:

- **The galaxy layer takes nebula and comet.** Within 32 px of (7312, 1168)
  on the Ultracat galaxy's stack X51's galaxy layer holds all the light
  (X46 nine tenths), and at (6992, 688) three fifths (X46 two thirds). In
  the comet window it holds the coma, with dark dashes where the stars
  crossed it, as X46's does. X44's layer is empty in both places.
- **Holes in the starless image.** Against the fit's starless image, X51
  takes a ninth of the nebula's light at (7312, 1168) and a sixth at
  (6992, 688) out with the stars (X46 a fifth and a seventh), and two
  thirds of the nebula arc at (5840, 3344) on another Ultracat stack (X46
  all of it). Seed 0 holds there: X45 takes a twentieth, a tenth and a
  seventh, X44 at most 4%.
- **The comet dimmed.** X51 keeps 76% of the comet's light within 60 px of
  the nucleus and 81% within 200 px (X46 82% and 85%, X44 99% and 97%, X45
  98% and 94%), though its nucleus peak is whole.
- **NGC 4738 loses a fifth.** It keeps 80% (X46 79%); X44 and X45 keep it
  all.
- **Ridges taken after sharpening.** On the sharpened Ultracat galaxy's
  stack, 62 of the 32 px blocks hold over 300 noise-pixels of unlisted
  light and 10 over 1,000 (X46 71 and 8, X45 21 and 6, X44 4 and none).
- **Light added.** The stars output falls below −10 times the noise for
  153 noise-pixels on the Ultracat galaxy's stack (X46 433, X45 62, X44
  31): more with seed 1, and more on bank 16 at both seeds.

Two follow the bank at both seeds:

- **Bright cores survive sharpening** (the test's fault: see "The sharpened
  tests had no saturation level").
  On the sharpened Coma stack the two
  brightest stars' cores are left at 17 and 14 times the noise by X51 and
  10 and 12 by X44, against 128 and 22 (X45) and 71 and 206 (X46).
- **The Ultracat galaxy's bright stars.** Through the runtime, the light
  left at the seven stars of X45's table:

  | star | X44 | X45 | X51 | X46 |
  |---|---|---|---|---|
  | (8650, 5682) | 91 | 6 | 22 | 8 |
  | (9397, 5476) | 36 | 4 | 26 | 11 |
  | (9290, 5554) | 206 | 7 | 23 | 12 |
  | (9406, 4844) | 312 | 3 | 21 | 10 |
  | (9197, 6319) | 435 | 4 | 29 | 24 |
  | (9115, 5453) | 10 | 4 | 10 | 8 |
  | (5742, 4285) | 1,324 | 223 | 72 | 77 |

  Bank 16 takes more at both seeds, but X51 takes most of them on bank 15:
  keeping them is X44's own.

And X45's faults are its own, bank 16 at seed 0. X51 has none of them: in
the window of wide stars it leaves at most 114 times the noise (X45 2,433);
the comet's dashes stand at 6.4 (X45 12.2); IC 4277, IC 4021 and IC 4011
keep 99 to 101%; and within 32 px of the Coma pair's core it keeps 622,000
of the input's 652,000 noise-pixels, more than any other run (X44 555,000,
X45 146,000), with 3,400 noise-pixels of unlisted light taken (X44 10,600).
The compact source at (4112, 2256) keeps 99%.

So one recipe gives two different models. With seed 1 the galaxy layer
becomes a sink for diffuse light, and the starless image loses nebula and
comet with it, though it keeps more structure; with seed 0 the layer stays
nearly clean, and on bank 16 that run failed in other ways.

The seed 1 runs are not what the loss prefers: they are worse fits of it.
Scored with the training loss on one set of 3,200 windows, drawn afresh from
each pair of training banks, the four runs' losses are:

| windows from | X44 | X45 | X51 | X46 | baseline |
|---|---|---|---|---|---|
| banks 15 and 13s | 0.145 | 0.193 | 0.274 | 0.276 | 0.740 |
| banks 16 and 16s | 0.142 | 0.189 | 0.274 | 0.273 | 0.754 |

X44 has the lowest loss in 194 or more of the 200 batches of each set, on bank 16's
windows as well as its own, and in every part: the starless image (0.029
against 0.034 for the seed 1 runs), halos, spikes and, most of all, the
galaxy layer (0.015 against 0.045). The galaxy layer is zero at the start,
the network's last layer being set to zero, so the seed 1 runs learned
the sink in training and did not leave it. The training loss shows it early: at 30,000
of the 160,000 steps it is 0.260 for X44, 0.294 for X45, 0.367 for X51 and
0.404 for X46, in the order they end (0.154, 0.202, 0.282, 0.287).

So the next runs race seeds: each runs 30,000 steps of the full schedule,
checked on the same validation windows (`--validation-seed`, which keeps
the windows drawn with one seed whatever the run's), and the best goes on
to the end. That also shows how often a run lands in the sink. X52 and X53
(running) first split bank 16's two halves; at 30,000 steps X52's loss is
0.253, level with X44's.

#### Twenty-eighth run: X52, bank 16 with the older sharpened bank (2026-12-09)

X52 is X45's recipe and seed on version 16's plain bank with version 13's
sharpened bank, the one X44 trained on. Against X45 only the sharpened bank
changed; against X44 only the plain bank. Medians on version 16's 128
validation windows:

| median | X44 | X45 | X52 |
|---|---|---|---|
| `stars_rms` | 0.447 | 0.459 | 0.446 |
| `sky_rms` | 0.083 | 0.088 | 0.073 |
| `cores_mean` | 0.033 | 0.028 | 0.027 |
| `structure_rms` | 0.320 | 0.285 | 0.201 |
| `galaxies_kept` | 0.980 | 0.968 | 0.976 |
| `galaxies_stray` | 0.016 | 0.020 | 0.013 |
| `halos_rms` | 0.878 | 1.051 | 0.886 |
| `spikes_rms` | 0.861 | 0.938 | 0.827 |

Its mean structure is twice X44's (2.16 against 1.01), from two windows.
In window 202 the truth keeps two bright compact made galaxies; every run
takes them out, X52 most (`structure_rms` 44, X44 11). In window 145 X52's
galaxy layer takes short pieces of a faint trail that the truth keeps in
the starless image (24, X44 4.6).

On the test stacks X52 has X44's strengths and bank 16's:

- **A clean galaxy layer, the nebula kept.** In the three Ultracat blocks
  where X51's layer took 79,000, 73,000 and 11,000 noise-pixels, X52's
  takes 2,300, 1,200 and 1,200 (X44 under 400 each), and the starless
  image keeps 131,000 of the first block's 138,000 (X44 132,000).
- **The comet whole.** 99.9% of its light within 60 px of the nucleus and
  98.2% within 200 px (X44 99.3% and 97.0%), the nucleus at 267 times the
  noise (the stack's 268); the star dashes at 5.6 (X44 5.9).
- **The Ultracat galaxy's bright stars taken.** At the seven stars of
  X45's table it leaves 2, 4, 2, 1, 3 and 2, and 964 at (5742, 4285), the
  one every run keeps some of (X44 1,324).
- **Sharpened cores taken.** On the sharpened Coma stack the two brightest
  stars' cores are left at 12 and 20 times the noise (X44 10 and 12, X45
  128 and 22): with the older sharpened bank the cores go.
- **None of X45's own faults.** In the window of wide stars it leaves at
  most 44 times the noise (X44 180, X45 2,433); within 32 px of the Coma
  pair's core it keeps all the input's light (657,000 of 652,000
  noise-pixels); NGC 4738 and IC 4277 keep 100%.
- **Few ridges, and less light taken from nebula.** On the Ultracat
  galaxy's stack 12 blocks over 300 and none over 1,000 (X44 11 and 0, X51
  36 and 5), sharpened 2 and 0 (X44 4 and 0, X51 62 and 10). On the four
  stacks with nebula, less of the light taken out is away from every
  listed star: 0.19% to 0.65%, X44 0.30% to 0.70%.

But it takes compact galaxies for stars (three are named here; a count of
every galaxy, under X60 below, found 31). On the Coma stack IC 4021 keeps
8% of its light, IC 4011 13% and NGC 4851 83% (X44 100%, 96% and 100%;
X45 71%, 74% and 99%); the crops show them in the stars layer, with faint
rings left where they were. The blocks around them lose up to 3,700
noise-pixels of light away from every listed star, where X44 loses 26 to
460, and the Coma stack has more bright ridges: 207 blocks over 300 and
54 over 1,000 (X44 174 and 33), sharpened 111 and 23 (X44 88 and 6). It
also adds a little light on the Ultracat galaxy (196 noise-pixels below
−10 times the noise, X44 31), and on the sharpened stacks its starless
image dips below the input by 1.1 to 1.8 times as much as X44's.

Both bank 16 runs at seed 0 do this, X45 to a quarter of the light and
X52 to nearly all of it; both bank 15 runs keep the compact galaxies; X46
keeps them on bank 16, but in its sink of a galaxy layer. Bank 16 dims
every made galaxy as compact as a star to at most 50 times the noise, so
in its truth nothing bright and compact is a galaxy, and a model trained on
it takes every bright compact source for a star. Bank 15 taught the
opposite: its bright compact made galaxies mostly carry a catalogue mark,
so X44 keeps some bright marked stars. The Ultracat galaxy's bright stars
and Coma's compact galaxies are one confusion, seen from either side.

The training loss does not see it. On the same 3,200 windows of each pair
of training banks:

| windows from | X52 | X44 | X45 | X51 | X46 | baseline |
|---|---|---|---|---|---|---|
| banks 15 and 13s | 0.142 | 0.145 | 0.193 | 0.274 | 0.276 | 0.740 |
| banks 16 and 16s | 0.140 | 0.142 | 0.189 | 0.274 | 0.273 | 0.754 |
| banks 16 and 13s | 0.142 | 0.145 | 0.192 | 0.274 | 0.276 | 0.739 |

X52 is lowest in 130 to 145 of each set's 200 batches, by 0.002 to 0.003
against X44 (standard error 0.0007), on bank 15's windows too, where the
bright compact galaxies are: they are too few in any batch to count. And
X52 and X45 share seed 0 and the plain bank, yet X45 is a worse fit even
on its own windows. Adding a bank changes the windows drawn, and with them
the run's path, so it is the path, not the seed's number, that lands well
or badly: two runs of five (X44 and X52) landed well. (X53, below, shows
that the seed counts too: seed 1 lands badly on all three pairs.)

So the seed race (queue 31) runs on X44's banks, 15 and 13s, where both
seeds keep the compact galaxies: seeds 2 to 5 for 30,000 steps each,
checked on seed 0's validation windows, against X44's checks over the same
steps (mean validation 0.178 from 25,000 to 30,000). A seed that beats
X44 runs the whole schedule as X58; if none does, X44 stands. It starts
when X53 (X52 with seed 1) is done, about 02:00 on 2026-12-10. Telling
compact galaxies from stars needs the bank: its bright compact made
galaxies should be there, and marked no more often than the catalogue
marks real ones.

#### Bank 17: made galaxies in the object catalogue (2026-12-09)

The marks come from the fit, and the fit is where the bank and the runtime
part. The runtime knows the object catalogue's galaxies: a catalogue
source within one is the galaxy's when it lies near the middle or fits
poorly as a star, and the detector's stars within one are not stars. So
IC 4021, which the catalogue lists, reaches the network unmarked. No
catalogue lists a bank's made galaxies, so its fit marks every bright
compact one the detector finds. Bank 15 kept those bright and marked, and
X44 learnt that a bright marked point may be a galaxy; bank 16 dimmed
them, and X45 and X52 learnt that a bright compact source is a star,
marked or not.

How many real ones does the catalogue list? On the Coma cluster's stack,
of the bright sources (over 50 times the noise, unclipped) 1.1 to 1.41
times the stars' FWHM wide, as sharp as bank 16's dimmed galaxies, 63 lie
in a catalogued galaxy and 46 lie in none and on no catalogue star; crops
of the brightest of those 46 show galaxies, as do the 63, where those on a
catalogue star show stars. Of those 1.41 to 2 times as wide, 147 lie in a
catalogued galaxy and 13 do not. The other five test stacks hold a
catalogued galaxy or less each, and few bright sources the catalogue lacks.

Bank 17 lists 60% of the made galaxies as sharp as a star in the object
catalogue and 90% of the others, large ones included, drawn from each
galaxy's place so that its draws are bank 16's. Each listed galaxy is an
ellipse at its angle, twice its disc's half-light radius along each axis
with the blur's FWHM added in quadrature (IC 4021 is 8 px on a stack whose
stars are 3.1 px across), and the fit takes it as the runtime takes a
catalogued galaxy. A listed galaxy keeps its light, however sharp; only
one listed nowhere is dimmed as bank 16 dims it, as the fit marks it. So
the truth keeps bright compact galaxies left unmarked, and takes out every
bright marked point.

The fit also takes a catalogued galaxy's ellipse as the runtime does when
a bright star lies within it: a bright star fits poorly at its peak, so
the runtime leaves it as the galaxy's, unmarked. Bank 17 does the same,
and its truth takes such a star out.

X59 is X52's recipe on bank 17's plain half with version 13's sharpened
bank, seed 0, after the seed race; beside X52 only the plain bank changes,
and the two banks hold the same draws.

#### Twenty-ninth run: X53, X52 with seed 1 (2026-12-10)

X53 is X52's recipe and banks with seed 1, and completes the set: three
pairs of training banks, each at both seeds. Medians on version 16's 128
validation windows:

| | X52 | X53 | X46 | X51 |
|---|---|---|---|---|
| plain bank, sharpened bank | 16, 13s | 16, 13s | 16, 16s | 15, 13s |
| seed | 0 | 1 | 1 | 1 |
| stars error | 0.446 | 0.480 | 0.485 | 0.486 |
| sky error | 0.073 | 0.105 | 0.106 | 0.100 |
| cores | 0.027 | 0.045 | 0.013 | 0.035 |
| structure error | 0.201 | 0.247 | 0.236 | 0.201 |
| galaxies kept | 0.976 | 0.924 | 0.919 | 0.929 |
| halos error | 0.89 | 1.33 | 1.35 | 1.35 |
| spikes error | 0.83 | 1.40 | 1.35 | 1.17 |
| stray galaxy light | 0.013 | 0.055 | 0.059 | 0.050 |

X53 is the third seed 1 run and the third with the sink for a galaxy layer:

- **Nebula in the galaxy layer, and holes.** In the three Ultracat blocks
  X53's layer takes 72,000, 51,000 and 9,700 noise-pixels (X52 2,300,
  1,200 and 1,200). Against the fit's starless image it takes 8%, 9% and
  68% of the light out with the stars (X52 1%, 2% and 3%).
- **The comet dimmed.** It keeps 89% of the light within 60 px of the
  nucleus and 90% within 200 px (X52 99.9% and 98%); the nucleus is whole.
- **NGC 4738 loses a third.** It keeps 69% (X46 79%, X51 80%, X52 100%).
- **Ridges taken after sharpening.** 44 blocks over 300 noise-pixels and 5
  over 1,000 on the sharpened Ultracat galaxy's stack (X52 2 and none).

**The seed counts after all.** (Not shown: one seed has since given both
kinds of run. See the seed race below.) X52's record above says the path
and not the seed's number decides where a run lands, as X45 is worse than
X52 at the same seed. That holds within seed 0, but three bank pairs out of three put
seed 1 in the sink and none put seed 0 there. The mean training loss from
25,000 to 30,000 steps, and over the last 5,000:

| banks | seed 0 | | seed 1 | |
|---|---|---|---|---|
| | at 30,000 | at the end | at 30,000 | at the end |
| 15 and 13s (X44, X51) | 0.272 | 0.153 | 0.381 | 0.287 |
| 16 and 13s (X52, X53) | 0.264 | 0.150 | 0.385 | 0.284 |
| 16 and 16s (X45, X46) | 0.315 | 0.199 | 0.409 | 0.290 |

Scored on the same 3,200 windows of each pair of banks, X53's loss is 0.272,
0.271 and 0.272 (X52 0.142, 0.140 and 0.142), higher than X52's in 599 of
the 600 batches and level with X51's and X46's. Nine tenths of the gap is
the galaxy layer's part (0.044 against 0.014, weighted by 4).

A seed fixes the starting weights and, for banks of one size, the windows
drawn. Banks 16 and 16s hold 32 more windows than the other pairs, so X46
drew other windows than X51 and X53 and still ended in the sink: what the
three share is the starting weights. With two seeds that is a guess. The
race adds four more: seed 2's leg has finished, at 0.281 by 30,000
steps, on seed 0's side.

Two earlier readings are now checked at a second seed:

- **Version 16's sharpened bank leaves bright cores** (the test's fault: see "The sharpened
  tests had no saturation level";
  the choice stands, on other grounds). From X46 to X53 only
  the sharpened bank changes, and on the sharpened Coma stack the two
  brightest stars' cores go from 71 and 206 times the noise to 17 and 15,
  as from X45 to X52 at seed 0 (128 and 22 to 12 and 20). Version 13's
  sharpened bank stays.
- **Bank 16 takes compact galaxies only at seed 0.** X53 keeps IC 4021,
  IC 4011 and NGC 4851 whole (100%), all of their light in its galaxy
  layer; so does X46, with two thirds or more in its layer. X52 puts 92%
  and 87% of the first two in the stars. So the bank allows the mistake
  and does not force it: a run whose galaxy layer claims every galaxy does
  not make it, though both that do so claim nebula too. X59 runs at seed
  0, where bank 16 fails, so it still tests bank 17.

#### The seed race (2026-12-10)

Four more seeds of X44's recipe and banks ran 30,000 steps of the full
160,000-step schedule, checked on the validation windows seed 0's run was.
Means from 25,000 to 30,000 steps:

| seed | run | validation | training loss |
|---|---|---|---|
| 4 | X56 | 0.157 | 0.253 |
| 3 | X55 | 0.174 | 0.300 |
| 0 | X44 | 0.178 | 0.273 |
| 2 | X54 | 0.184 | 0.281 |
| 5 | X57 | 0.244 | 0.404 |
| 1 | X51 | other windows | 0.381 |

Seed 4 is ahead on both, so X58 began its whole schedule, from the start.

**X58 did not repeat the leg.** It has the leg's seed, recipe, code, device
and windows:

| steps | X56 loss | X58 loss | X56 validation | X58 validation |
|---|---|---|---|---|
| 3,000 | 0.7548 | 0.7548 | 0.4092 | 0.4092 |
| 5,000 | 0.6808 | 0.6804 | 0.4171 | 0.4180 |
| 10,000 | 0.493 | 0.676 | 0.350 | 0.450 |
| 15,000 | 0.369 | 0.495 | 0.237 | 0.237 |
| 20,000 | 0.291 | 0.403 | 0.178 | 0.209 |
| 25,000 to 30,000 | 0.253 | 0.389 | 0.157 | 0.234 |

A run on the GPU is not exact, and the two part by rounding before the loss
starts to fall, at about 10,000 steps. So a seed does not fix a run, and a
race of seeds picks a leg and not a seed. What it changes:

- **X58 was stopped** at 30,000 steps. X60 goes on from the leg's own
  weights instead, for the 130,000 steps left.
- **The trainer can stop a run and go on with it**: `--stop-at` keeps the
  weights, the optimizer, the schedule and the checks, and `--resume` goes
  on from them. X56 was killed, and has only its weights.
- **X53's section says the seed counts, and that is not shown.** Of the
  eleven runs on these banks, six stand at 0.25 to 0.32 in training loss
  from 25,000 to 30,000 steps (X44, X45, X52, X54, X55, X56) and five at
  0.38 to 0.41 (X46, X51, X53, X57, X58). Seed 1 is three of the five, and
  may tilt the odds; seed 4 is in both groups.
- **One run does not test a bank.** A change of bank read from one run
  against one can be the luck of the two runs. X59, bank 17's test, will
  run legs of 30,000 steps until one stands in the lower group, and go on
  with that one.

The six runs trained to the end kept the order they had there, but for X51
and X53, which ended level. X57 is in the upper group, but its validation
loss was still falling fast, from 0.278 at 25,000 steps to 0.200 at 30,000.

Two checks on stacks that hold almost no galaxies, with the galaxies moved
to their own output, so that its light is the layer's:

| run | seed | steps | layer's light on the Ultracat nebula stack, noise-pixels | layer's share of the comet's light within 200 px |
|---|---|---|---|---|
| X44 | 0 | 160,000 | 550,000 | 0.1% |
| X52 | 0 | 160,000 | 440,000 | 0.1% |
| X45 | 0 | 160,000 | 2,480,000 | 0.1% |
| X51 | 1 | 160,000 | 5,180,000 | 2.4% |
| X46 | 1 | 160,000 | 5,170,000 | 2.3% |
| X53 | 1 | 160,000 | 5,440,000 | 2.3% |
| X54 | 2 | 30,000 | 3,110,000 | 0.3% |
| X55 | 3 | 30,000 | 2,070,000 | 0.1% |
| X56 | 4 | 30,000 | 950,000 | -0.1% |
| X57 | 5 | 30,000 | 3,770,000 | 0.7% |

- **The sum over a nebula stack tells the sink.** The three finished seed 1
  runs agree within 6% and hold twice what the worst seed 0 run does.
- **X56 is the cleanest of the legs**, near X44 and X52 already.
- **X57 takes the most of the legs**, and is short of the finished seed 1
  runs. None of those was kept at 30,000 steps, so it is not settled
  whether X57 was bound for the sink.
- **The comet's light goes to the stars.** The seed 1 runs take 11 to 24%
  of the comet's light within 60 px into the stars and under 0.3% into the
  galaxy layer. The coma their layer holds is the one in the validation
  bank's comet window, not this stack's.
- **The comet cannot rank seeds this early.** At 30,000 steps seeds 2 to 5
  keep 92%, 99%, 98% and 99% of its light within 60 px, X57 no worse
  than X56, and all leave more of the dashes (99.9th percentile 12.8 to
  23.2 times the noise; X44 5.9 at the end).

#### Thirtieth run: X60, on from the race's best leg (2026-12-10)

X60 is X44's recipe and banks, going on from X56's weights at 30,000 steps
for 130,000 more, with a new optimizer and learning rate schedule. Medians
on version 16's 128 validation windows:

| median | X44 | X52 | X60 |
|---|---|---|---|
| `stars_rms` | 0.447 | 0.446 | 0.459 |
| `sky_rms` | 0.083 | 0.073 | 0.071 |
| `cores_mean` | 0.033 | 0.027 | 0.043 |
| `structure_rms` | 0.320 | 0.201 | 0.238 |
| `galaxies_kept` | 0.980 | 0.976 | 0.969 |
| `galaxies_stray` | 0.016 | 0.013 | 0.014 |
| `halos_rms` | 0.878 | 0.886 | 1.073 |
| `spikes_rms` | 0.861 | 0.827 | 0.911 |

**The leg's lead did not last.** At 30,000 steps it stood at 0.157 on
validation against X44's 0.178; at the end X60 stands at 0.119, X44 at
0.120 and X52 at 0.118. On the 3,200 windows of banks 15 and 13s X60's
loss is 0.144, X44's 0.145 and X52's 0.142. X60 did stay in the lower group
to the end, with a clean galaxy layer (510,000 noise-pixels on the nebula
stack, X44 550,000). On this one leg, a race sorts the groups and says
little about the order within one.

Better than X44:

- **The Ultracat galaxy's bright stars.** At the seven stars of X45's table
  it leaves 6, 8, 7, 6, 54, 6 and 1,110 (X44 91, 36, 206, 312, 435, 10 and
  1,324).
- **The sharpened Coma stack's two brightest stars** at the first setting:
  cores left at 6 and 2 times the noise (X44 10 and 12, X52 12 and 20). At
  the stronger one it is worse: 9 and 15 (X44 4 and −1, X52 5 and 18).

Worse:

- **The comet dims.** 92% of its light within 60 px of the nucleus and 93%
  within 200 px (X44 99% and 97%); the rest goes to the stars. The nucleus
  is whole, and the dashes are at 5.6 (X44 5.9).
- **M51 is bitten.** Beside its nucleus X60 takes a piece of a bright knot,
  1,800 noise-pixels (X44 171), and the sharpened stack has 28 blocks over
  300 and 11 over 1,000 (X44 18 and 2).
- **More of Coma's galaxies are taken for stars**, below.

**Two galaxies were too few to judge by.** The runs since X52 were judged
on IC 4021 and IC 4011, and X60 keeps both (97% and 96%). So every
catalogued galaxy on the Coma stack was counted: 312 of the 402 are bright
enough, clear of the edge and not lit by a star that the fit takes out.

| run | keep under 70% | keep under 90% | all their light lost |
|---|---|---|---|
| X38 | 1 | 2 | 0.5% |
| X40 | 2 | 4 | 0.7% |
| X41 | 2 | 4 | 10.0% |
| X42 | 3 | 7 | 2.4% |
| X44 | 2 | 8 | 2.6% |
| X45 | 11 | 24 | 12.9% |
| X46 | 1 | 7 | 4.2% |
| X51 | 1 | 4 | 1.4% |
| X52 | 31 | 39 | 7.1% |
| X53 | 2 | 8 | 1.9% |
| X60 | 7 | 12 | 3.6% |

- **X52 takes 31 galaxies, not three**: NGC 4898, 4867, 4875 and 4876 and
  IC 4026 and 4041 go whole. Its section above says three, the ones looked
  at.
- **X60 takes seven**, NGC 4867, 4858, 4898, 4853 and 4842 among them.
- **The runs whose galaxy layer takes nebula (X46, X51, X53) take one or
  two**, as few as any, so this count alone does not choose a run.
- One galaxy, PGC 83722, is taken by all but those three runs; its light
  is probably a star's.
- The last column hangs on NGC 4789, the brightest of those X41 and X45
  take.

Bright stars, counted the same way: of 2,808 places on the Ultracat
galaxy's stack where the fit takes over 200 times the noise, X44 leaves
eight over 20 times the noise, X60 three and X52 two; on the two stacks
with the most stars no run leaves more than four. So X44's fault is a
handful of stars, and X52's is a tenth of a cluster's galaxies.

X60 and X44 share their banks, and X60 takes more of both. So the trade
between stars and galaxies moves between two runs of one bank, and the bank
is not all of it; X52's 31 is far outside what those two runs span. **X44
stays the run for galaxies and comets.** X59 is to be judged by both
counts and the comet.

#### Thirty-first run: X59, bank 17 (2026-12-10)

X59 is X52's recipe with bank 17's plain half for bank 16's, so that a
galaxy in the object catalogue keeps its light. Its seed 0 leg stood at
0.289 in training loss from 25,000 to 30,000 steps, in the lower group, and
went on. Medians on version 16's 128 validation windows, then counts and
what real stacks keep:

| | X44 | X52 | X60 | X59 |
|---|---|---|---|---|
| `stars_rms` | 0.447 | 0.446 | 0.459 | 0.452 |
| `sky_rms` | 0.083 | 0.073 | 0.071 | 0.083 |
| `cores_mean` | 0.033 | 0.027 | 0.043 | 0.046 |
| `structure_rms` | 0.320 | 0.201 | 0.238 | 0.291 |
| `galaxies_kept` | 0.980 | 0.976 | 0.969 | 0.970 |
| `halos_rms` | 0.878 | 0.886 | 1.073 | 0.841 |
| `spikes_rms` | 0.861 | 0.827 | 0.911 | 0.849 |
| loss on banks 15 and 13s | 0.145 | 0.142 | 0.144 | 0.152 |
| loss on banks 17 and 13s | 0.147 | 0.145 | | 0.147 |
| Coma's galaxies that keep under 70% | 2 | 31 | 7 | 8 |
| and under 90% | 8 | 39 | 12 | 13 |
| all their light lost | 2.6% | 7.1% | 3.6% | 6.9% |
| bright stars left about Sh2 230, of 2,808 | 8 | 2 | 3 | 2 |
| the same, sharpened, at the two settings | 3, 4 | 5, 9 | 6, 5 | 10, 7 |
| the comet's light kept within 60 px | 99% | 99.9% | 92% | 94% |

**Bank 17 does what it was made for.** The galaxies X52 takes are back (NGC
4876, 4875, 4898 and 4867, IC 4041 and 4026, at 98 to 101%), with the stars
about Sh2 230 still taken. Most of the light X59 does lose is NGC 4789's,
the brightest of the 312, which keeps 65%.

**X59 is not a better run than X44.** Every full image was looked at whole,
raw and sharpened, all five outputs:

- **It leaves a bright star** (the test's fault: see "The sharpened
  tests had no saturation level").
  On the sharpened Coma stack at the first
  setting the brightest star keeps 13,300 times the noise at its peak in
  the starless image, a plain star (X44 43, X52 57), and another by the
  middle shows too. On the raw stack and at the stronger setting neither
  is left so.
- **It bites M51's core when sharpened.** The stars' layer takes dozens of
  the core's knots and leaves a ring of marks: 35,000 and 66,000
  noise-pixels within 95 px of the nucleus (X44 11,000 and 18,000, X52
  about none; X60 30,000 and 28,000). On the raw stack it takes 3,700, as
  X44 does.
- **The comet dims**, as X60's does, and its nucleus stays.
- **Dark pits** stand at some stars of the sharpened Coma stack, 23 and 29
  over 8 times the noise deep (X44 18 and 18, X52 31 and 50, X60 6 and 9).

X60 and X59 share two of these faults, the comet's and M51's core, on
different banks. So one run against one is a poor test still, though both
came from legs in the lower group. **The next two runs start from X44's
weights**, which are in a good place already, for 60,000 steps at a third
of the learning rate: X61 on bank 17, and X62 on X44's own bank 15 as the
control, with the same draws. What X61 has over X62 is bank 17's.

**The stars runs leave are ones the galaxies' layer claims.** On the
Elephant's Trunk every run leaves some stars, not the same ones in each.
The list has nearly all of them and the fit takes them almost whole, but
the network puts them in the galaxies' layer, which stays in the starless
image by default. Peaks over the noise:

| star | input | the fit takes | X44 leaves | its galaxies' layer holds |
|---|---|---|---|---|
| Elephant's Trunk (280, 2935) | 44 | 46 | 45 | 34 |
| Elephant's Trunk (4689, 3837) | 64 | 69 | 69 | 57 |
| M51's left edge (45, 3986) | 167 | 180 | 131 | 121 |
| about Sh2 230 (5741, 4285) | 762 | 711 | 673 | 565 |
| about Sh2 230 (9237, 5747) | 923 | 796 | 418 | 726 |
| about Sh2 230 (9196, 6320) | 247 | 221 | 206 | 194 |

Most of those about Sh2 230 are in the frame's lower right corner, and
(5741, 4285) lies in a small round nebula. The Trunk's stars are broad. The
other stars left are cut by the frame's edge (x or y of 0) and no list has
them.

The runtime cannot overrule the layer by its lists. On Coma's stack X44's
layer claims 110 listed sources over 8 times the noise, 100 of them Gaia's
and none in a catalogued galaxy, and the 28 brightest are all galaxies to
the eye. What tells them from stars is the light the fit leaves about the
core: over 20% of the star's on all 110, and under it on 22 of the Trunk's
27 claimed sources, 14 of the 25 about Sh2 230 and M51's one.

#### Banks whose star-like galaxies are the stars' (2026-12-10)

**The banks teach it.** A made galaxy's disc is of 0.25 to 6 star widths,
so some are a star to look at; 30% carry a catalogue source, which the fit
takes whole as a star; and the truth keeps them all, with the galaxies'
layer weighed four times. So a network learns that a star the fit takes
cleanly may be a galaxy. In the validation windows of banks 15 and 13s, the
pair X44 trained on, about a quarter and a sixth of the made galaxies that
peak over 8 times the noise are such. Bank 16 dimmed those to 50 times the
noise, and 17 hides most from the fit, but their sharpened half, 13s, has
them all.

`relabel-starless` copies a bank with those taken out with the stars
(`starless_bank.star_like_galaxies`): a patch of made galaxies' light of
which the fit takes at least half, and over which its estimate lies by
under 15% of that light, and under the sky by as little. Each counts alone:
the first rule let a hole dug in a large galaxy's middle cancel the light
left about it, and gave the stars several plain galaxies. Coma's galaxies
all leave more than that.

X63 is X62 on such copies of its banks (15 and 13s), with the same start,
steps and draws, so X63 beside X62 is the test: the Trunk's stars, Sh2 230's
corner, and Coma's galaxies.

#### The sharpened tests had no saturation level (2026-12-11)

The fit leaves a star's saturated pixels out, so it must know the level a
stack saturates at. The app reads it off the image's own peaks, and so do
the banks (`starless_sky.runtime_fit`). The script that renders the
sharpened test images did not: where sharpening lifted the brightest pixel
past the raw stack's level, it gave the fit none, and the fit took the flat
tops of the brightest stars for their shape. What it took out then
fell short by up to 15,600 times the noise or overshot by up to 10,700, and
the network was left to heal that.

It has done so since the first sharpened tests (2026-11-29, "After
sharpening" above), on the four stacks that saturate: Coma, Sh2 230 and
both of NGC 6820. M51 and the Elephant's Trunk were not touched, and raw
images never were. On sharpened Coma, over 18 shifts and quarter turns of
the tiles, the light left within 12 px of each bright star, in percent of
it:

| star | level | X44 | X61 | X62 | X63 |
|---|---|---|---|---|---|
| (8706, 2361) | none | 0.6 to 54 | 0.1 to 0.2 | 7 to 44 | 26 to 41 |
| | the image's | 0.1 to 0.3 | 0.1 to 0.3 | 0.1 to 0.3 | 0.1 to 0.3 |
| (435, 2151) | none | 0 to 44 | 0 | 0 to 28 | 0 to 30 |
| | the image's | 0.1 to 0.3 | 0.1 to 0.3 | 0.1 to 0.3 | 0.1 to 0.3 |

The app itself leaves 0.2% and under 0.1% of them, with X44 and X63 alike.
**The app never had this fault**, and the bright stars it was thought to
leave on sharpened images it takes.

So what is said above of bright stars, dark pits and bright ridges on the
sharpened Coma, Sh2 230 and NGC 6820 stacks measures the fault as much as
the run. M51's core bitten on the sharpened stack is the runs' own: those
numbers do not change.

**Six older runs tested again**, on sharpened Coma, Sh2 230 and M51 with
the image's own level, the starless images all looked at whole. The light
left within 8 px of Coma's two brightest stars, over the noise (the input
1,294 and 1,143, then 723 and 692):

| | X45 | X52 | X46 | X53 | X59 | X60 |
|---|---|---|---|---|---|---|
| banks | 16, 16s | 16, 13s | 16, 16s | 16, 13s | 17, 13s | 15, 13s |
| seed | 0 | 0 | 1 | 1 | 0 | 4, on |
| first setting | 2, 1 | 1, 2 | -2, 0 | 2, 4 | 1, 1 | 1, 1 |
| the stronger | 3, 3 | 1, 2 | 4, 7 | 7, 7 | 3, 3 | 4, 3 |
| dark pits on Coma | 49, 83 | 35, 56 | 42, 64 | 31, 52 | 34, 44 | 6, 8 |

- **No run leaves a bright core.** Version 16's sharpened bank was dropped
  for that, and wrongly. It stays dropped: with it X45 leaves most of the
  right star's halo, as a ring, where X52 takes it; its starless Coma has
  more small dark pits; and its galaxies' layer takes detail from all of
  Sh2 230's nebula, which X52's does not. At seed 1 both runs do all
  three, so that is one pair's word.
- **X59's bright star goes too.** Its other faults stand (M51's core, the
  comet, the pits), and so does the verdict on it.

#### Thirty-second runs: X61, X62 and X63, on from X44 (2026-12-11)

All three start from X44's weights and run 60,000 steps more at a third of
the learning rate, on the same draws: X61 on bank 17, X62 on X44's own bank
15, and X63 on bank 15 and 13s with their star-like galaxies made stars.

| | X44 | X61 | X62 | X63 |
|---|---|---|---|---|
| loss on banks 15 and 13s | 0.145 | 0.143 | 0.142 | 0.144 |
| loss on banks 17 and 13s | 0.147 | 0.143 | 0.144 | |
| `stars_rms` | 0.447 | 0.445 | 0.441 | 0.437 |
| `structure_rms` | 0.320 | 0.312 | 0.290 | 0.276 |
| `galaxies_kept` | 0.982 | 0.975 | 0.981 | 0.953 |
| `halos_rms` | 0.878 | 0.782 | 0.766 | 0.830 |
| Coma's galaxies that keep under 70% | 2 | 19 | 2 | 2 |
| and under 90% | 8 | 27 | 9 | 3 |
| all their light lost | 2.6% | 7.1% | 1.4% | 0.7% |
| the Trunk's stars the galaxies' layer claims | 27 | 8 | 15 | 3 |
| bright stars left about Sh2 230, of 2,808 | 8 | 5 | 3 | 2 |
| M51's core taken, sharpened, thousand noise-pixels | 11, 18 | 40, 75 | 10, 15 | 9, 15 |
| dark pits over 8 times the noise, raw Coma | 108 | | 87 | 74 |
| and sharpened | 14, 20 | 5, 10 | 7, 14 | 7, 13 |
| the comet's light kept within 60 px | 99.3% | 96.5% | 96.6% | 96.3% |

`galaxies_kept` falls for X63 because bank 15 still counts the star-like
galaxies as galaxies; on the copies it keeps 0.994 (X62 0.997). The raw
pits are the model's own galaxies' layer taken away: the runtime's rule
fills them.

**X63 is the best run yet.** Every full image was looked at whole, the six
stacks raw and sharpened at both settings, all five outputs, beside X44's:

- **The stars the galaxies' layer used to claim come out.** The left side
  of the Elephant's Trunk and the lower right corner of Sh2 230's stack are
  clean, and so is M51's left edge. Of the stars in the table above, only
  (5741, 4285), in its small round nebula, stays, as it should.
- **Galaxies are kept better too**, though it was taught to give some away:
  of Coma's 312 three lose over a tenth of their light. Two of them (PGC
  44803 and 83722) are low in every run.
- **Sharpened images** are as clean as X44's or cleaner: M51's right-edge
  star goes at the first setting, and so does most of a smudge NGC 6820's
  red stack keeps. At the stronger setting M51's right-edge star and a pair
  of small dots on the Trunk are left by both runs, and X44 leaves two more
  stars by M51 and a bright dot on the Trunk.
- **The comet's nucleus** is the one thing X44 does better.

**X61 and X62 are not better than X44.** X61, on bank 17, takes 19 of Coma's
galaxies and bites M51's core, as X59 did on that bank (and X60 did without
it): bank 17 is dropped.
X62 shows that the longer training alone brings a part of X63's gain.

Still there in all of them: the galaxies' layer claims bright nebula (the
Trunk's rim, Sh2 230's knots), so on nebulas galaxies should be kept; and
with Coma's galaxies moved out, its middle keeps faint dots.

X64 runs X63's banks for 60,000 steps more.

#### Thirty-third run: X64, on from X63 (2026-12-11)

| | X44 | X63 | X64 |
|---|---|---|---|
| loss on banks 15 and 13s | 0.145 | 0.144 | 0.142 |
| `stars_rms` | 0.447 | 0.437 | 0.436 |
| `structure_rms` | 0.320 | 0.276 | 0.290 |
| `galaxies_kept`, on the relabelled bank | | 0.994 | 0.994 |
| `halos_rms` | 0.878 | 0.830 | 0.796 |
| `spikes_rms` | 0.861 | 0.877 | 0.844 |
| Coma's galaxies that keep under 95%, 90%, 70% | 15, 8, 2 | 10, 3, 2 | 15, 10, 3 |
| all their light lost | 2.6% | 0.7% | 0.8% |
| the Trunk's stars the galaxies' layer claims | 27 | 3 | 2 |
| Sh2 230's | 25 | 14 | 17 |
| bright stars left about Sh2 230, of 2,808 | 8 | 2 | 2 |
| M51's core taken, raw and sharpened, thousand noise-pixels | 4, 11, 18 | 4, 9, 15 | 4, 12, 17 |
| dark pits over 8 times the noise, raw Coma | 108 | 74 | 70 |
| and sharpened | 14, 20 | 7, 13 | 4, 11 |
| left within 8 px of Coma's two bright stars, in noise | 2.1, 1.3 | 0.7, 0.4 | 1.9, 1.4 |
| the comet's light kept within 60 px | 99.3% | 96.3% | 97.3% |

**X63 stays the best run.** X64's loss is lower, on 144 of 200 batches, but
the images do not follow it. Every full image was looked at whole again, all
five outputs of the six stacks, raw and sharpened, beside X63's. Most cannot
be told apart. Where they differ, X64 is usually the worse:

- **Sharpened M51 keeps a star again.** X63 takes the one by the right edge
  at the first setting; X64's galaxies' layer claims it, as X44's did. At
  the stronger setting X64 also leaves one by the lower left, of which X63
  leaves a part.
- **Some of Coma's galaxies dim.** PGC 44636 keeps 64% of its light where
  X63 keeps 99%, the rest going to the stars, and NGC 4858 82%.
- **Coma's left star keeps a crescent** of its halo. X64's galaxies' layer
  claims that halo from about 100 px out, with straight edges: the square of
  the network's reach again (see the fifteenth run). X44 and X63 show it
  more faintly.
- **It claims more nebula as galaxy** than X63 on all four nebula stacks,
  by 4% to 21%.
- **For it:** fewer pits, the comet a little brighter, a smoother rim on
  the Elephant's Trunk.

So more steps on these banks do not help. X63 took the gain the relabelled
galaxies had to give, and X64 gives part of it back. The next gain has to
come from the banks or from the network's reach.

One fault is the same in all three runs: along the thinly covered bottom
edge of NGC 6820's Hα stack, the stars' layer takes noise.

#### Thirty-fourth run: X65, a network that sees twice as far (2026-12-11)

X65 adds a context block at the network's bottleneck (`--context 2 4`): two
3×3 convolutions, dilated 2 and 4 bottleneck pixels, which take the reach
from 109 px to 205. The block's last convolution starts at zero, so X65
starts exactly as X63, and it trained 60,000 steps on from it, on X63's
banks, in 448 px windows. Its runtime tiles are 1024 px with a 208 px
margin; the card's tile follows the reach.

| | X44 | X63 | X65 |
|---|---|---|---|
| loss on banks 15 and 13s, 448 px windows | 0.141 | 0.140 | 0.133 |
| `stars_rms` | 0.447 | 0.437 | 0.433 |
| `structure_rms` | 0.320 | 0.276 | 0.252 |
| `galaxies_kept`, on the relabelled bank | | 0.994 | 0.996 |
| `halos_rms` | 0.878 | 0.830 | 0.714 |
| `spikes_rms` | 0.861 | 0.877 | 0.820 |
| Coma's galaxies that keep under 95%, 90%, 70% | 15, 8, 2 | 10, 3, 2 | 34, 28, 24 |
| all their light lost | 2.6% | 0.7% | 4.1% |
| nebula the galaxies' layer claims, thousand noise-pixels: Trunk, Sh2 230 | 921, 1,761 | 743, 1,505 | 147, 707 |
| and NGC 6820 Hα, R | 550, 458 | 448, 358 | 220, 191 |
| the Trunk's stars the galaxies' layer claims | 27 | 3 | 0 |
| Sh2 230's | 25 | 14 | 24 |
| M51's core taken, raw and sharpened, thousand noise-pixels | 4, 11, 18 | 4, 9, 15 | 4, 11, 19 |
| dark pits over 8 times the noise, raw Coma | 108 | 74 | 86 |
| and sharpened | 14, 20 | 7, 13 | 10, 17 |
| the comet's light kept within 60 px | 99.3% | 96.3% | 99.0% |

**X63 stays the best run, though X65's numbers are better.** X65's loss is
lower than X63's on 122 of 150 shared batches, and every median of the bank
tests improves, halos by 14%. Every full image was looked at whole beside
X63's, all five outputs of the six stacks, raw and sharpened:

- **On nebula it is better.** Its galaxies' layer claims a fifth to a half
  of the nebula X63's does, and no longer claims the Trunk's stars; spikes
  leave fewer dark spots. The starless images look the same.
- **Coma's right bright star** keeps a smaller, rounder ring in the stars'
  layer, where X63's had the square of the reach. The reach helps there but
  does not finish it.
- **It takes Coma's crowded core for stars.** 24 galaxies keep under 70% of
  their light, where X63 has 2: IC 4021, IC 3960 and IC 4012 keep nothing,
  NGC 4876 4%, NGC 4875 10%, NGC 4898 11%. Nearly all lie within 600 px of
  the cluster's middle, and the stars' layer holds them as fuzzy dots. Away
  from the crowd, galaxies are kept as before.
- **Sharpened M51's core square doubles.** The galaxies' layer claims the
  core in a square, as X63's does, but twice as wide, and the stars' layer
  takes knots in the same square: 26% more light at the stronger setting.

The crowd is missing from the banks. Of bank 15r's 8,008 windows, 96.4%
hold no galaxy, 2.5% one, and only 5 hold five or more; Coma's core holds
dozens in one window. A network that sees 200 px sees a crowd of small
round things, and in the banks every such crowd is a star cluster. X63,
seeing half as far, judges each galaxy more by itself.

So the wider reach stays an option, and needs crowds of galaxies in the
banks before a model with it can ship: windows of real galaxy clusters
where the corpus has them, and galaxies' light added into windows where it
has not.

#### Clusters of galaxies in the banks (2026-12-11)

Bank version 18 can put a cluster of made galaxies in a share of its
windows (`cut-starless --clusters`), centred in the window's middle half:

| | |
|---|---|
| Members | 12 to 80 (evenly in the logarithm) |
| Core radius | 25 to 150 px; surface density falls as (1 + (r / core)²)⁻¹ out to four cores, at most 400 px |
| Size | discs of 0.4 to 4 star widths |
| Kind | 70% early types: mostly bulge, round |
| Brightness | each peaks, blurred, at 3 to 300 times the noise |
| Catalogue | listed, catalogued and dimmed as the other made galaxies are, so most are catalogued and unmarked, as Coma's are |

A trial cut on three stacks set the brightness. Drawn from the stack's
own stars' magnitudes, even its brightest 30%, a window's cluster held
only about 4 galaxies over ten times the noise, because on many stacks the
stars' light is far from the noise. With peaks drawn in units of the noise
it holds about 14; bank 15r holds 0.2. The tightest clusters, 30 or more
galaxies within a 25 to 40 px core, merge into one blob.

The trial also showed a defect in every bank since version 5. A bright
made galaxy ends in a square edge where its stamp does: its light drops
from 0.8 to 0.2 times the noise in one step at 114 px. Made galaxies'
stamps are not faded to a circle, as the stars' are. It is left for now,
so that the next run differs from X65 only by the clusters.

Bank version 19 fixes it. A made galaxy, large ones too, is now drawn as
far as a star of its light would stay over a twentieth of the noise,
counted from two half-light radii out, and it fades out in a circle over
a third as far again, as a star does. The stamp's own reach (six disc radii
and three star widths) is still the least it reaches. The blur under a
galaxy now goes as far as the galaxy's stamp: a field's stamp is carried
on by the telescope's wing past what the field trusts, as a star's is, and
a pupil's PSF fades out in a circle. Before, a field's blur ended at the
field's own stamp, a second square. Stretched so that a fiftieth of the
noise shows, version 18's bright galaxies are squares and version 19's are
round. The windows, draws and galaxies are 18's, only drawn further out.

Real crowds are rare in the corpus. Of 654 clean skies, only seven hold a
448 px window with ten or more catalogued galaxies in it: the Coma
cluster's test stack and six stacks of the Hercules cluster (Abell 2151),
a different field, all six train stacks. Bank 15 drew a window over their
crowd 5 times in 8008, because windows are drawn evenly over a stack. A
bank can now put a share of its windows over a stack's own crowd
(`cut-starless --crowded`): a window holding five catalogued galaxies or
more, the more the likelier, as far as there are such windows. Without
the option the windows are drawn as before. A bank of the six Hercules
stacks, every window over the crowd, is cut beside version 19's cluster
banks, ready for the run after X66.

X66 is that run: X65's run, on from X63's weights with the same seed and
draws, with a bank of clusters drawn beside 15r and 13sr. The cluster bank
has one composite of eight windows from each stack, every window holding a
cluster, and half its composites are sharpened as 13s's are. It is
relabelled as 15r and 13sr were, and makes about a fifth of the draws.

#### Thirty-fifth run: X66, crowds of made galaxies (2026-12-12)

| | X63 | X65 | X66 |
|---|---|---|---|
| loss on banks 15 and 13s, 448 px windows | 0.140 | 0.133 | 0.134 |
| and on the cluster bank's validation windows | 0.331 | 0.322 | 0.162 |
| `stars_rms` | 0.437 | 0.433 | 0.447 |
| `structure_rms`, median and mean | 0.276, 1.04 | 0.252, 1.26 | 0.297, 1.42 |
| `galaxies_kept`, relabelled bank 15r | 0.994 | 0.996 | 0.990 |
| and the cluster bank | 0.995 | 0.982 | 0.999 |
| `galaxies_rms`, the cluster bank | 8.35 | 8.31 | 2.20 |
| `halos_rms` | 0.830 | 0.714 | 0.629 |
| `spikes_rms` | 0.877 | 0.820 | 0.833 |
| sharpened bank 13s, `cores_mean` and `light_left`, means | −0.03, 0.015 | −0.08, 0.009 | 0.32, 0.034 |
| Coma's galaxies that keep under 95%, 90%, 70% | 10, 3, 2 | 34, 28, 24 | 5, 2, 1 |
| all their light lost | 0.7% | 4.1% | 2.9% |
| Coma's 312 galaxies over half in the galaxies' layer | 290 | 271 | 309 |
| nebula the galaxies' layer claims, thousand noise-pixels: Trunk, Sh2 230 | 743, 1,505 | 147, 707 | 176, 745 |
| and NGC 6820 Hα, R | 448, 358 | 220, 191 | 211, 175 |
| listed stars the galaxies' layer claims: Coma, Sh2 230, NGC 6820 Hα | 102, 14, 8 | 83, 24, 9 | 127, 36, 18 |
| M51's core taken, raw and sharpened, thousand noise-pixels | 4, 9, 15 | 4, 11, 19 | 3, 16, 24 |
| dark pits over 8 times the noise, raw Coma | 74 | 86 | 43 |
| and sharpened | 7, 13 | 10, 17 | 6, 12 |
| a held stack's bright star (peak 1,680 times the noise) left in the starless image | 0.4 | 1.0 | 58 |
| the comet's light kept within 60 px | 96.3% | 99.0% | 96.7% |

**The crowd is solved; X63 stays the default.** Every full image was
looked at whole beside X63's, all five outputs of the six stacks, raw and
sharpened, then in crops beside X63's and X65's:

- **Coma's crowded core is kept**, better than by any run before. One
  galaxy keeps under 70% of its light, a faint one at 60%, where X63 has
  two and X65 24. The galaxies' layer holds all but three of the 312
  counted galaxies, and in a crop of the core every small galaxy around
  NGC 4874 and NGC 4889 is in it; X63's and X65's layers miss many of the
  smallest. Of the 127 listed stars it claims on Coma, the brightest twelve
  are elongated, extended galaxies the star catalogue lists by their
  nuclei and the galaxy catalogue misses: keeping them is right.
- **On nebula it is as clean as X65.** The Trunk's and NGC 6820's
  galaxies' layers are nearly empty, and the ring X63's layer drew round
  M51's disc is gone. Sh2 230's two small bright-rimmed knots near
  (6580, 5050) are claimed more strongly than before, with the stars in
  them, though the starless image there is the same.
- **It leaves some bright stars' cores.** A bright star in Coma's
  vignetted corner keeps a dot in the starless image, and a dark pit in the
  stars' layer; so does one in NGC 6820 R at the milder sharpening, and a
  bright star of a held stack keeps 58 times the noise of its 1,680, where
  X63 keeps under one. The sharpened banks' cores keep light on average,
  where X63's and X65's do not. The cluster bank's galaxies are small,
  round and bright in the middle, as a star is, and the network has
  learned to spare some such things.
- **Sharpened M51's core goes further into the stars' layer**, a third more
  light than X65's at the stronger setting, though the galaxies' layer no
  longer cuts its core in a hard square. `structure_rms` slips, most in its
  mean.

The next run keeps the crowds and asks for the cores back. Version 19's
cluster banks and the Hercules bank put real stars beside real galaxies in
a crowd, which the made clusters cannot, and draw galaxies with round
edges; a smaller share of made clusters leaves more of the draws to the
banks where a bright round core is a star's.

#### Galaxies no larger than a star (2026-12-12)

The cluster bank taught X66 to spare stars because it kept galaxies that
are stars to every eye. The relabelling moves a made galaxy to the stars
only when the fit takes it out as a star; a catalogued galaxy is left
unmarked, so the fit never takes it, and it stayed in the truth however
small. Most cluster members are catalogued, and the smallest are discs of
0.4 star widths: blurred, a star. Counting kept galaxies peaking over
twenty times the noise, unmarked, and narrower than one and a half star
widths:

| bank | a window |
|---|---|
| 15r | 0.06 |
| 13sr | 0.10 |
| version 18's clusters, relabelled (X66's fifth) | 5.8 |
| version 19's clusters, relabelled | 6.1 |
| Hercules, relabelled | 0.5 |

So the relabelling now also moves, whether the fit takes it or not, a
made galaxy peaking over ten times the noise of which under 15% of the
light lies past a star of its peak grown 1.3 times each way, the star's
profile the median of the window's bright stars in the fit's model. Light
about a star-like core keeps it a galaxy: a bulge in a disc stays. A first
form, which compared only the light over a fifth of the peak, moved 78% of
the Hercules bank's made light, the large galaxies whole by their bulges.
Fainter galaxies stay as before, so that faint compact galaxies, as many
of Coma's, are not taught away.

On 150 windows of each raw bank:

| bank | patches moved a window, before and now | light moved, now | star-sized left a window, before and now |
|---|---|---|---|
| 15 | 0.53, 0.70 | 0.4% | 0.06, 0.02 |
| 13s | 0.60, 0.76 | 0.4% | 0.22, 0.12 |
| version 19's clusters | 2.8, 9.7 | 4.5% | 5.0, 1.9 |
| Hercules | 0.23, 0.73 | 0.1% | 0.48, 0.26 |

Sharpened windows' stars are narrower than the width the count measures
against, so the counts left overstate them there. In the clusters the
moved members are the small round ones; elongated and wider members, and
merged cores, stay galaxies.

The Hercules bank's windows were looked at before use: its cluster's
galaxies are whole in the clean sky's truth and in the galaxy mask, and
its stars go to the stars as elsewhere.

X67 is X66's run, on from X63's weights with the same seed, on banks 15
and 13s relabelled so, version 19's cluster bank relabelled so (about 19%
of the draws), and the Hercules bank (about 5%).

#### Thirty-sixth run: X67, star-sized galaxies with the stars (2026-12-12)

| | X63 | X66 | X67 |
|---|---|---|---|
| loss on banks 15 and 13s, 448 px windows | 0.140 | 0.134 | 0.136 |
| on version 18's cluster validation windows, as X66 learned them | 0.331 | 0.162 | 0.214 |
| on version 19's, relabelled as X67 learned them | 0.372 | 0.232 | 0.210 |
| `stars_rms` | 0.437 | 0.447 | 0.450 |
| `structure_rms`, median and mean | 0.276, 1.04 | 0.297, 1.42 | 0.392, 2.24 |
| `galaxies_kept`, relabelled bank 15r | 0.994 | 0.990 | 0.991 |
| and version 18's cluster bank; version 19's relabelled as X67 learned it | 0.995; 0.997 | 0.999; 1.000 | 0.846; 0.972 |
| `halos_rms` | 0.830 | 0.629 | 0.720 |
| `spikes_rms` | 0.877 | 0.833 | 0.816 |
| sharpened bank 13s, `cores_mean` median and mean | 0.066, −0.03 | 0.055, 0.32 | 0.039, 0.61 |
| Coma's galaxies that keep under 95%, 90%, 70% | 10, 3, 2 | 5, 2, 1 | 26, 21, 14 |
| all their light lost | 0.7% | 2.9% | 6.7% |
| Coma's 312 galaxies over half in the galaxies' layer | 290 | 309 | 287 |
| nebula the galaxies' layer claims, thousand noise-pixels: Trunk, Sh2 230 | 743, 1,505 | 176, 745 | 205, 894 |
| and NGC 6820 Hα, R | 448, 358 | 211, 175 | 321, 285 |
| M51's core taken, raw and sharpened, thousand noise-pixels | 4, 9, 15 | 3, 16, 24 | 3, 5, 7 |
| dark pits over 8 times the noise, raw Coma | 74 | 43 | 26 |
| a held stack's bright star (peak 1,680 times the noise) left in the starless image | 0.4 | 58 | 5.9 |
| Coma's corner star, NGC 6820 R's at the milder sharpening, NGC 6820 Hα's: peak left, in noise | 4, 16, 18 | 160, 120, 99 | 78, 80, 58 |
| the comet's light kept within 60 px | 96.3% | 96.7% | 99.4% |

**X67 takes Coma's compact galaxies with the stars; X63 stays the
default.** Every full image was looked at whole, all five outputs of the
six stacks, raw and sharpened, then in crops beside X63's and X66's:

- **On nebula the starless images are as clean as X66's**, and every
  sharpened one too. Sh2 230's stars cut by the frame's top edge, which
  X63 and X66 left, now mostly go. Sharpened M51's core stays out of the stars'
  layer, at a third of X66's light.
- **The bright cores X66 left are fewer but not gone.** The held stack's
  bright star keeps 6 times the noise of its 1,680 (X66 58, X63 under
  one); Coma's corner star, NGC 6820 R's and NGC 6820 Hα's keep about
  half of X66's peaks, still several times X63's, and the corner star is
  plain in a crop.
- **Coma's compact ellipticals go with the stars.** Fourteen galaxies keep
  under 70% of their light: NGC 4853, NGC 4875, NGC 4876, IC 4012, IC 4021
  and others near the core, each 8 to 14 px across, peaking 50 to 230
  times the noise, taken out nearly whole; the stars' layer holds them.
  Coma's galaxies lose 6.7% of their light, where X66's lose 2.9%.

The rule did not ask for this. Measured on Coma itself, with the
galaxies' light from X66's layer and the star profile from X63's stars,
not one of its catalogued galaxies peaking over ten times the noise has
under 15% of its light past a star grown 1.3 times (NGC 4853 has 65%);
none at 1.0 times. But in version 19's cluster bank about half of the made
galaxies over 30 times the noise are that small (300 windows):

| peak, times the noise | kept | moved | light past a star, kept (median) | moved |
|---|---|---|---|---|
| 10–30 | 923 | 1,391 | 0.19 | 0.05 |
| 30–100 | 783 | 1,084 | 0.29 | 0.04 |
| 100–300 | 184 | 182 | 0.42 | 0.04 |
| over 300 | 24 | 18 | 0.49 | 0.08 |

So in a crowd, a compact bright thing is a star about half the time, and
X67 learned that more broadly than the rule draws it: on its own
validation windows it keeps a median 97% of the galaxies the truth keeps,
where X66 keeps all. Keeping these galaxies (X66) taught that bright round
cores are galaxies; moving them (X67) taught that compact galaxies are
stars.

#### Neither way: the unsure galaxies out of the loss (2026-12-12)

A galaxy no larger than a star cannot be told from one by the image; the
network should not be taught either answer for it. `relabel-starless
--unsure ignore` keeps the truth of the made galaxies that only the size
test calls star-like and sets their pixels invalid, so the loss does not
look at them; the galaxies the fit takes out as stars still go with the
stars, as in the r banks. The network then learns stars from stars and
galaxies from galaxies large enough to show it. On version 19's cluster
validation bank this takes 2.4 million pixels out of the loss (1.6%) and
moves 1.1 million with the stars.

X68 is X67's run on the banks relabelled so: 15, 13s, version 19's
clusters and Hercules, on from X63 with the same seed. It should keep
Coma as X66 does and its bright stars as X63 does.

#### Thirty-seventh run: X68, the unsure galaxies out of the loss (2026-12-12)

| | X63 | X66 | X67 | X68 |
|---|---|---|---|---|
| loss on banks 15 and 13s, 448 px windows | 0.140 | 0.134 | 0.136 | 0.135 |
| on version 18's cluster validation windows, as X66 learned them | 0.331 | 0.162 | 0.214 | 0.164 |
| on version 19's, relabelled as X68 learned them | 0.325 | 0.159 | 0.178 | 0.159 |
| `stars_rms` | 0.439 | 0.447 | 0.450 | 0.448 |
| `structure_rms`, median and mean | 0.276, 1.04 | 0.297, 1.42 | 0.392, 2.24 | 0.332, 1.74 |
| `galaxies_kept`, relabelled bank 15r | 0.994 | 0.990 | 0.991 | 0.990 |
| and version 18's cluster bank; version 19's relabelled as X68 learned it | 0.995; 0.997 | 0.999; 1.000 | 0.846; 0.972 | 0.997; 0.999 |
| `halos_rms` | 0.830 | 0.629 | 0.720 | 0.674 |
| `spikes_rms` | 0.877 | 0.833 | 0.816 | 0.810 |
| sharpened bank 13s, `cores_mean` median and mean | 0.064, −0.03 | 0.061, 0.32 | 0.043, 0.61 | 0.055, 0.31 |
| Coma's galaxies that keep under 95%, 90%, 70% | 10, 3, 2 | 5, 2, 1 | 26, 21, 14 | 2, 2, 1 |
| all their light lost | 0.7% | 2.9% | 6.7% | 1.9% |
| Coma's 312 galaxies over half in the galaxies' layer | 290 | 309 | 287 | 303 |
| nebula the galaxies' layer claims, thousand noise-pixels: Trunk, Sh2 230 | 743, 1,505 | 176, 745 | 205, 894 | 206, 894 |
| and NGC 6820 Hα, R | 448, 358 | 211, 175 | 321, 285 | 286, 257 |
| M51's core taken, raw and sharpened, thousand noise-pixels | 4, 9, 15 | 3, 16, 24 | 3, 5, 7 | 3, 7, 10 |
| dark pits over 8 times the noise, raw Coma | 74 | 43 | 26 | 29 |
| a held stack's bright star (peak 1,680 times the noise) left in the starless image | 0.4 | 58 | 5.9 | 33 |
| Coma's corner star, NGC 6820 R's at the milder sharpening, NGC 6820 Hα's: peak left, in noise | 4, 16, 18 | 160, 120, 99 | 78, 80, 58 | 44, 104, 88 |
| the comet's light kept within 60 px | 96.3% | 96.7% | 99.4% | 99.1% |

**X68 keeps Coma best of all the runs but leaves part of bright stars'
cores; X63 stays the default.** Every full image was looked at whole, all
five outputs of the six stacks, raw and sharpened, then in crops beside
X63's, X66's and X67's:

- **On nebula the starless images are as clean as X66's**, raw and
  sharpened, and the Trunk's bright knot at the globule's head stays in
  the starless image, as X66 keeps it (X67 put two thirds of it in the
  stars).
- **Coma's galaxies stay.** Two keep under 95% of their light, where X63
  leaves ten and X66 five; the compact ellipticals X67 took (NGC 4853,
  NGC 4875, NGC 4876, IC 4012, IC 4021) all keep all of theirs, and the
  core in a crop matches X63's and X66's. Sharpened M51's core keeps out
  of the stars' layer better than X63's.
- **Bright stars' cores are halfway mended.** Each of the four is left
  fainter than X66 leaves it, Coma's corner star fainter than X67 leaves
  it too, but still 5 to 80 times X63's peak: a faint dot in a crop, and
  NGC 6820 R's at the milder sharpening shows in the whole image.

So leaving the star-sized galaxies out of the loss stops the network
learning that compact galaxies are stars, but not all of what X66 learned,
that bright compact things are galaxies. What still teaches it is the
crowds' galaxies just past the cut. Measured on version 19's cluster bank
(300 windows), the share of the bright made galaxies with under a given
share of their light past a star of their peak grown 1.3 times:

| peak, times the noise | galaxies | under 15% | under 25% | under 35% | under 42% |
|---|---|---|---|---|---|
| 10–30 | 2,314 | 74% | 85% | 90% | 92% |
| 30–100 | 1,867 | 65% | 76% | 83% | 87% |
| over 100 | 408 | 54% | 63% | 70% | 74% |

Of the brightest, a fifth lie between X68's cut at 15% and 42%, the least
any of Coma's catalogued galaxies has. They are compact with a little
more wing than the window's stars, as a bright star's own wings are
beside the median star's, and they stay in the loss as galaxies.

#### The size cut raised (2026-12-12)

`relabel-starless --past` sets the size test's cut, the share of a made
galaxy's light past the grown star under which it counts as star-sized;
its default, 15%, names the banks as before. X69 is X68's run on the banks
relabelled with `--unsure ignore --past 0.35`: the made galaxies with
under 35% of their light past the grown star keep their truth, out of the
loss, which leaves a margin under Coma's 42%. Nothing then teaches that a
bright compact thing is a galaxy unless its light reaches past a star's as
Coma's do. X69 should leave bright stars' cores as X63 does and keep Coma
as X68 does.

#### Thirty-eighth run: X69, the size cut raised (2026-12-12)

| | X63 | X68 | X69 |
|---|---|---|---|
| loss on banks 15 and 13s, 448 px windows | 0.140 | 0.135 | 0.135 |
| on version 18's cluster validation windows, as X66 learned them | 0.331 | 0.164 | 0.166 |
| on version 19's, relabelled as X68 learned them; as X69 learned them | 0.325; 0.319 | 0.159; 0.157 | 0.160; 0.157 |
| `stars_rms` | 0.439 | 0.448 | 0.447 |
| `structure_rms`, median and mean | 0.276, 1.04 | 0.332, 1.74 | 0.305, 1.86 |
| `galaxies_kept`, relabelled bank 15r | 0.994 | 0.990 | 0.991 |
| and version 18's cluster bank; version 19's relabelled as X69 learned it | 0.995; 0.996 | 0.997; 0.999 | 0.997; 0.999 |
| `halos_rms` | 0.830 | 0.674 | 0.684 |
| `spikes_rms` | 0.877 | 0.810 | 0.805 |
| sharpened bank 13s, `cores_mean` median and mean | 0.064, −0.03 | 0.055, 0.31 | 0.049, 0.30 |
| Coma's galaxies that keep under 95%, 90%, 70% | 10, 3, 2 | 2, 2, 1 | 3, 2, 1 |
| all their light lost | 0.7% | 1.9% | 1.7% |
| Coma's 312 galaxies over half in the galaxies' layer | 290 | 303 | 300 |
| nebula the galaxies' layer claims, thousand noise-pixels: Trunk, Sh2 230 | 743, 1,505 | 206, 894 | 205, 954 |
| and NGC 6820 Hα, R | 448, 358 | 286, 257 | 316, 244 |
| M51's core taken, raw and sharpened, thousand noise-pixels | 3.5, 9.3, 14.7 | 2.9, 7.0, 10.5 | 2.7, 6.8, 9.7 |
| dark pits in raw Coma over 8 and over 20 times the noise | 74, 9 | 29, 7 | 34, 3 |
| a held stack's bright star (peak 1,680 times the noise) left in the starless image | 0.4 | 33 | 1.3 |
| Coma's corner star, NGC 6820 R's at the milder sharpening, NGC 6820 Hα's: peak left, in noise | 4, 16, 18 | 44, 104, 88 | 6, 97, 124 |
| the comet's light kept within 60 px | 96.3% | 99.1% | 98.6% |

**X69 mends two of the four bright stars and keeps Coma as X68 does, but
leaves NGC 6820's two; X63 stays the default.** All 18 full sheets were
looked at whole first (the six stacks, raw and at both sharpenings, each
with its stars' and galaxies' layers), then in crops beside X63's and
X68's:

- **The starless images are clean whole** on every stack, raw and
  sharpened: the nebulas keep their structure, Coma's cluster and M51
  keep their light, and no dark holes show.
- **The held star and Coma's corner star are mended.** The held star
  leaves 1.3 times the noise where X68 left 33 and X63 0.4; Coma's corner
  star 6 where X68 left 44 and X63 4. In crops both look as X63's do.
- **Coma stays as X68 keeps it.** Three galaxies keep under 95% of their
  light, against X68's two and X63's ten, and a little less of their
  light is lost than with X68; pits deeper than 20 times the noise fall
  from 7 to 3. Sharpened M51's core keeps out of the stars' layer better
  than with any run yet.
- **NGC 6820 R's star at the milder sharpening keeps its core**, and it
  shows in the whole image: averaged in rings, 5 times the noise within
  4 px and 1 by 16 px, as X66 and X68 leave it, where X63 leaves under 1.
- **NGC 6820 Hα's star is left worse**: 124 times the noise, against
  X68's 88 and X63's 18. It is a Gaia star (magnitude 12.6, a PSF fit of
  χ² 1.5) on a faint round glow, and the galaxies' layer takes half of
  it, a bright point on a round glow read as a galaxy's nucleus.

The peak left on the full images, run by run:

| | X63 | X64 | X65 | X66 | X67 | X68 | X69 |
|---|---|---|---|---|---|---|---|
| NGC 6820 Hα's star | 18 | 11 | 48 | 99 | 58 | 88 | 124 |
| NGC 6820 R's, at the milder sharpening | 16 | 16 | 27 | 93 | 78 | 103 | 96 |
| Coma's corner star | 4 | 6 | 27 | 160 | 78 | 44 | 6 |

X64, which trains X63 on, leaves them as X63 does. The context block
alone (X65) raises each a little; the crowd banks with it (X66 and after)
raise NGC 6820's two to about 100. The relabelling with the raised cut
mends Coma's corner star but not those two, so what still teaches the
network is the crowds, the block, or the two together.

#### Without the context block (2026-12-12)

X70 is X69's run without the context block (`--context` left out): the
same relabelled banks, crowds and Hercules windows, on from X63 (which
has no block), seed 17. If NGC 6820's stars stay near 100, the crowds
teach it; if they fall to X63's level, the block, with the crowds, does,
and X70 also tells whether Coma's galaxies need the wider view at all
now that the relabelled banks keep them.

#### Thirty-ninth run: X70, without the context block (2026-12-13)

| | X63 | X69 | X70 |
|---|---|---|---|
| loss on banks 15 and 13s, 448 px windows | 0.140 | 0.135 | 0.139 |
| on version 18's cluster validation windows, as X66 learned them | 0.331 | 0.166 | 0.172 |
| on version 19's, relabelled as X68 learned them; as X69 learned them | 0.325; 0.319 | 0.160; 0.157 | 0.164; 0.161 |
| `stars_rms` | 0.439 | 0.447 | 0.447 |
| `structure_rms`, median and mean | 0.276, 1.04 | 0.305, 1.86 | 0.316, 1.75 |
| `galaxies_kept`, relabelled bank 15r | 0.994 | 0.991 | 0.990 |
| and version 18's cluster bank; version 19's relabelled as X69 learned it | 0.995; 0.996 | 0.997; 0.999 | 0.996; 0.998 |
| `halos_rms` | 0.830 | 0.684 | 0.815 |
| `spikes_rms` | 0.877 | 0.805 | 0.858 |
| sharpened bank 13s, `cores_mean` median and mean | 0.064, −0.03 | 0.049, 0.30 | 0.045, 0.72 |
| Coma's galaxies that keep under 95%, 90%, 70% | 10, 3, 2 | 3, 2, 1 | 4, 2, 1 |
| all their light lost | 0.7% | 1.7% | 2.3% |
| Coma's 312 galaxies over half in the galaxies' layer | 290 | 300 | 308 |
| nebula the galaxies' layer claims, thousand noise-pixels: Trunk, Sh2 230 | 743, 1,505 | 205, 954 | 658, 1,520 |
| and NGC 6820 Hα, R | 448, 358 | 316, 244 | 501, 402 |
| M51's core taken, raw and sharpened, thousand noise-pixels | 3.5, 9.3, 14.7 | 2.7, 6.8, 9.7 | 3.1, 4.9, 6.0 |
| dark pits in raw Coma over 8 and over 20 times the noise | 74, 9 | 34, 3 | 36, 6 |
| a held stack's bright star (peak 1,680 times the noise) left in the starless image | 0.4 | 1.3 | 1.3 |
| Coma's corner star, NGC 6820 R's at the milder sharpening, NGC 6820 Hα's: peak left, in noise | 4, 16, 18 | 6, 97, 124 | 4, 6, 62 |
| the comet's light kept within 60 px | 96.3% | 98.6% | 98.4% |

**The block it is: without it the bright stars come back out, but the
galaxies' layer takes nebula again. X63 stays the default.** All 18 full
sheets were looked at whole first, then in crops beside X63's and X69's:

- **The starless images are clean whole** on every stack, raw and
  sharpened, and NGC 6820 R's star no longer shows at the milder
  sharpening: it leaves 6 times the noise, under X63's 16. Coma's corner
  star and the held star are left as X69 leaves them, near X63's.
- **NGC 6820 Hα's star is halved** (62, X69 124) but still three times
  X63's. In a crop every run keeps a point on its round glow; X70's is
  between X63's and X69's.
- **Coma is kept nearly as X69 keeps it.** Four galaxies keep under 95%
  of their light (X69 three, X63 ten), and 308 of the 312 are over half
  in the galaxies' layer, the most of any run, but 2.3% of their light is
  lost, the most since X67. Sharpened M51's core keeps out of the stars'
  layer better than with any run yet, a third of X63's at the stronger
  sharpening.
- **What the block bought comes back.** The galaxies' layer claims as
  much nebula as X63's (the Trunk 658 thousand noise-pixels, X69 205),
  halos are fitted as loosely as X63's, and the loss is higher on every
  bank, by 0.004 on the plain ones and 0.005 on the crowds'; X70 wins few
  of the shared windows from X69.

So the wide view is what reads a bright point in a crowd of stars as a
galaxy's nucleus, and what keeps the galaxies' layer off nebula, which
matters only when galaxies are moved out, as they are not by default.
X70 keeps Coma about as X69 does, so the relabelled crowd banks, not the
wide view, keep Coma's galaxies.

#### Half the context block (2026-12-13)

X71 is X69's run with half the block (`--context 2`, not `2 4`): the
network's reach widened half as far, the same banks, on from X63, seed
17. Beside X69 (the full block) and X70 (none) it tells whether a middle
reach keeps the galaxies' layer off nebula, and the loss low, without
reading NGC 6820's bright stars as nuclei.

#### Fortieth run: X71, half the context block (2026-12-13)

| | X63 | X69 | X70 | X71 |
|---|---|---|---|---|
| loss on banks 15 and 13s, 448 px windows | 0.140 | 0.135 | 0.139 | 0.136 |
| on version 18's cluster validation windows, as X66 learned them | 0.331 | 0.166 | 0.172 | 0.168 |
| on version 19's, relabelled as X68 learned them; as X69 learned them | 0.325; 0.319 | 0.160; 0.157 | 0.164; 0.161 | 0.162; 0.158 |
| `stars_rms` | 0.439 | 0.447 | 0.447 | 0.447 |
| `structure_rms`, median and mean | 0.276, 1.04 | 0.305, 1.86 | 0.316, 1.75 | 0.344, 1.76 |
| `galaxies_kept`, relabelled bank 15r | 0.994 | 0.991 | 0.990 | 0.990 |
| and version 18's cluster bank; version 19's relabelled as X69 learned it | 0.995; 0.996 | 0.997; 0.999 | 0.996; 0.998 | 0.996; 0.998 |
| `halos_rms` | 0.830 | 0.684 | 0.815 | 0.764 |
| `spikes_rms` | 0.877 | 0.805 | 0.858 | 0.854 |
| sharpened bank 13s, `cores_mean` median and mean | 0.064, −0.03 | 0.049, 0.30 | 0.045, 0.72 | 0.046, 0.50 |
| Coma's galaxies that keep under 95%, 90%, 70% | 10, 3, 2 | 3, 2, 1 | 4, 2, 1 | 4, 1, 1 |
| all their light lost | 0.7% | 1.7% | 2.3% | 1.05% |
| Coma's 312 galaxies over half in the galaxies' layer | 290 | 300 | 308 | 307 |
| nebula the galaxies' layer claims, thousand noise-pixels: Trunk, Sh2 230 | 743, 1,505 | 205, 954 | 658, 1,520 | 390, 1,052 |
| and NGC 6820 Hα, R | 448, 358 | 316, 244 | 501, 402 | 390, 339 |
| M51's core taken, raw and sharpened, thousand noise-pixels | 3.5, 9.3, 14.7 | 2.7, 6.8, 9.7 | 3.1, 4.9, 6.0 | 3.3, 5.1, 6.0 |
| dark pits in raw Coma over 8 and over 20 times the noise | 74, 9 | 34, 3 | 36, 6 | 37, 5 |
| a held stack's bright star (peak 1,680 times the noise) left in the starless image | 0.4 | 1.3 | 1.3 | 1.7 |
| Coma's corner star, NGC 6820 R's at the milder sharpening, NGC 6820 Hα's: peak left, in noise | 4, 16, 18 | 6, 97, 124 | 4, 6, 62 | 4, 13, 54 |
| the comet's light kept within 60 px | 96.3% | 98.6% | 98.4% | 98.3% |

**Half the block lands half way on nearly every count, and NGC 6820
Hα's star stays. X63 stays the default.** All 18 full sheets were looked
at whole first, then the star in crops beside X63's and X70's:

- **The starless images are clean whole** on every stack. NGC 6820 R's
  star at the milder sharpening leaves 13 times the noise, as X63's 16;
  Coma's corner star 4, as X63's.
- **NGC 6820 Hα's star leaves 54**, X70's level and three times X63's.
  What is left is all in the galaxies' layer, in every run (X63 holds 14
  of its 16 there, X71 46 of 47). It is a Gaia star of magnitude 12.6
  that the fit takes with a star's χ² (1.5), on a round glow, in no
  catalogued galaxy: the network gives the fit's light back as a
  galaxy's nucleus.
- **Coma is kept best of the relabelled runs**: four galaxies under 95%
  of their light, one under 90%, and 1.05% of all their light lost (X69
  1.7%, X70 2.3%); NGC 4789 keeps 94% (X69 89%, X70 85%). Sharpened
  M51's core keeps out of the stars' layer as X70's does.
- **The nebula the galaxies' layer claims, the halos and the loss lie
  between X69's and X70's.** `structure_rms`'s median is the highest of
  any run (0.344), its mean X69's and X70's.

So no reach keeps the galaxies' layer off nebula without reading that
star as a nucleus. The block raises it (X64 11, X65 48) and so do the
crowd banks (X70, with none, 62): on those banks no reach brings it back
to X63's.

#### Galaxies' cores that fit as stars (2026-12-13)

The banks teach that reading. A made galaxy may hold a core nothing tells
from a star: a catalogue source at its middle, or a point the detector
finds there, that the fit takes as a star and that fits as one, on the
galaxy's disc. The truth gives the fit's light back as the galaxy's. In
version 19's crowd validation bank 0.72 fitted points a window over 20
times the noise are given back so (0.23 in bank 15, 0.18 in 13s, 0.12 in
the cluster bank), and about half of them fit as stars: within 1.5 FWHM
what the fit leaves differs from the disc's level by under 35% of what it
takes. The size test of the relabel (`star_like_galaxies`) looks at whole
galaxies, so it keeps a star-like core on a disc as the galaxy's by design.

`relabel-starless --cores` (`star_like_cores`) gives those cores' star-like
share to the stars:

- **The share is a star no wider than the window's stars**, as the fit has
  it about its peak, no wider than 1.5 times the window's stars' profile a
  pixel further in, and fading to nothing between 2.5 and 3.5 FWHM. Then
  no neighbour's fitted light goes with it, nor the rest of a core the fit
  splits into several.
- **It is scaled down to the most that leaves the galaxy whole.** What is
  left over its disc (a plane through its light 1.5 to 2.5 FWHM out) must
  still peak where the galaxy does, within a pixel of the fit's peak. And
  where the star is over a tenth of its peak, what is left must not fall
  under the disc. So a core on a wider part goes and the wider part stays,
  peaked where it was.
- **A core of which under half the fit's peak is a star is unsure**: the
  fit sits off the galaxy's peak, or the galaxy's light rises again within
  the core. Its truth stays the galaxy's, and with `--unsure ignore` it
  leaves the loss.

The first try took the fit's whole share. It left holes ringed by the
galaxies' wings: in the crowd banks most of what passes is a compact
galaxy a little wider than the stars under a wide blur, and the fit takes
all its middle. A test of what the fit leaves for dips then refused
nearly every core, because a fit on a glow takes a little too much near
its peak, as it does of NGC 6820 Hα's star. So the share was changed
instead. Sheets of the largest moves in 200 windows of each bank show no
holes. A few lopsided galaxies keep a crescent of what a round star
leaves.

| 200 windows of | cores that move | unsure |
|---|---|---|
| version 19's crowd validation bank | 34 | 20 |
| version 19's crowd training bank | 40 | 10 |
| bank 15 | 9 | 1 |
| bank 13s | 7 | 3 |
| the cluster bank | 2 | 0 |

X72 runs X69's command on banks relabelled so (the z banks), with only
the relabel changed.

#### X72 on the z banks (2026-12-13)

| | X63 | X69 | X71 | X72 |
|---|---|---|---|---|
| loss on banks 15 and 13s, 448 px windows | 0.140 | 0.135 | 0.136 | 0.135 |
| on version 18's cluster validation windows | 0.331 | 0.166 | 0.168 | 0.167 |
| on version 19's, as X68, X69 and X72 learned them | 0.325, 0.319, 0.315 | 0.160, 0.157, 0.157 | 0.162, 0.158, 0.158 | 0.161, 0.157, 0.157 |
| `structure_rms` on bank 15r, median and mean | 0.276, 1.04 | 0.305, 1.86 | 0.344, 1.76 | 0.315, 2.01 |
| `sky_rms` on bank 15r, median and mean | 0.072, 0.54 | 0.066, 0.64 | 0.065, 0.61 | 0.078, 0.92 |
| `galaxies_kept` on bank 15r, median and mean | 0.994, 0.917 | 0.991, 0.910 | 0.990, 0.911 | 0.986, 0.870 |
| and on version 19's crowd bank as X72 learned it | 0.996, 0.980 | 0.999, 0.996 | | 0.998, 0.993 |
| `halos_rms`, `spikes_rms` on bank 15r | 0.830, 0.877 | 0.684, 0.805 | 0.764, 0.854 | 0.674, 0.829 |
| sharpened bank 13sr, `cores_mean` median and mean | 0.064, −0.03 | 0.049, 0.30 | 0.050, 0.50 | 0.048, −0.04 |
| Coma's galaxies that keep under 95%, 90%, 70% | 10, 3, 2 | 3, 2, 1 | 4, 1, 1 | 5, 1, 1 |
| all their light lost | 0.7% | 1.7% | 1.05% | 1.5% |
| Coma's 312 galaxies over half in the galaxies' layer | 290 | 300 | 307 | 298 |
| nebula the galaxies' layer claims, thousand noise-pixels: Trunk, Sh2 230 | 743, 1,505 | 205, 954 | 390, 1,052 | 197, 947 |
| and NGC 6820 Hα, R | 448, 358 | 316, 244 | 390, 339 | 304, 245 |
| M51's core taken, raw and sharpened, thousand noise-pixels | 3.5, 9.3, 14.7 | 2.7, 6.8, 9.7 | 3.3, 5.1, 6.0 | 3.2, 5.0, 6.7 |
| dark pits in raw Coma over 8 and over 20 times the noise | 74, 9 | 34, 3 | 37, 5 | 32, 4 |
| Sh2 230's deepest pit, in noise | −210 | −224 | −246 | −58 |
| a held stack's bright star (peak 1,680 times the noise) left in the starless image | 0.4 | 1.3 | 1.7 | 1.1 |
| Coma's corner star, NGC 6820 R's at the milder sharpening, NGC 6820 Hα's: peak left, in noise | 4, 16, 18 | 6, 97, 124 | 4, 13, 54 | 4, 11, 32 |
| the comet's light kept within 60 px | 96.3% | 98.6% | 98.3% | 98.9% |

**X72 undoes most of what the y banks taught about cores and keeps
X69's gains, but takes too much of a bright galaxy core in one bank
window. X63 stays the default until X73, X72 at another seed, says
which of the two is the banks'.** All 18 full sheets were looked at whole
first, then crops beside X63's, X69's and X71's:

- **The starless images are clean whole** on every stack and both
  sharpenings, the nebulae healed and the stars' layers holding stars
  alone. The bright strip at the left edge of Coma's sharpened galaxies'
  layer, on the vignetted edge, is in every run (X63's blocky, X72's
  smooth). A star the frame cuts at NGC 6820 R's left edge leaves the same
  remnant in all four.
- **NGC 6820 Hα's star leaves 32 times the noise at its peak**, against
  X69's 124 and X71's 54 (X63 18); within 9 px, 27 is in the starless
  image and 26 of that in the galaxies' layer. Raw Hα has no pits, as
  X63's has none. Sh2 230's deepest pit is a quarter of every other run's.
- **The galaxies' layer claims the least nebula of any run on all four
  stacks.** M51's sharpened core keeps out of the stars' layer as X71's
  does (half X63's), and Coma's galaxies are kept as X69's: five under 95%
  of their light, one under 90%, 1.5% of all their light lost, NGC 4789
  91% (X69 89%, X71 94%).
- **The losses are X69's** to the third place, on every bank, and level
  with X69's on version 19's crowd bank as X72 learned it.
- **The mean sky error on the older banks is 40 to 70% above X69's**
  (bank 15r 0.92 against 0.64), with the medians level. Five of the 128
  windows carry 70% of it in each run. In three, X72's extra error is the
  relabel at work: a point as narrow as the window's stars on a galaxy's
  disc, which X72 gives the stars (two thirds of its light within 4 px,
  what is left still peaked where it was) and those banks' truth keeps as
  the galaxy's. The same moves lower `galaxies_kept` there (0.870 against
  0.910 on bank 15r). The fourth looked like a fault: bank 15 window 286,
  a bright galaxy core 5,479 times the noise and 8 px across, loses 61%
  of its light within 4 px and peaks 4 px off its middle. X69 takes 17%
  of it, X63 none, and all three leave it lumpy. (It is the relabel's
  too: the fit takes a star there, and the relabel would move half the
  core; see X73.)

X73 (`--seed 29`, X72's command otherwise) runs next. If it digs window
286 as X72 does, the cores relabel or what the network learns from it
reaches cores wider than the stars; if not, the dig is X72's seed.

#### X73: X72 at another seed (2026-12-13)

| | X63 | X69 | X72 | X73 |
|---|---|---|---|---|
| loss on banks 15 and 13s, 448 px windows | 0.140 | 0.135 | 0.135 | 0.135 |
| on version 18's cluster validation windows | 0.331 | 0.166 | 0.167 | 0.166 |
| on version 19's, as X68, X69 and X72 learned them | 0.325, 0.319, 0.315 | 0.160, 0.157, 0.157 | 0.161, 0.157, 0.157 | 0.160, 0.157, 0.157 |
| `structure_rms` on bank 15r, median and mean | 0.276, 1.04 | 0.305, 1.86 | 0.315, 2.01 | 0.326, 1.83 |
| `sky_rms` on bank 15r, median and mean | 0.072, 0.54 | 0.066, 0.64 | 0.078, 0.92 | 0.078, 0.77 |
| `galaxies_kept` on bank 15r, median and mean | 0.994, 0.917 | 0.991, 0.910 | 0.986, 0.870 | 0.987, 0.869 |
| and on version 19's crowd bank as X72 learned it | 0.996, 0.980 | 0.999, 0.996 | 0.998, 0.993 | 0.997, 0.994 |
| `halos_rms`, `spikes_rms` on bank 15r | 0.830, 0.877 | 0.684, 0.805 | 0.674, 0.829 | 0.749, 0.837 |
| sharpened bank 13sr, `cores_mean` median and mean | 0.064, −0.03 | 0.049, 0.30 | 0.048, −0.04 | 0.052, −0.17 |
| Coma's galaxies that keep under 95%, 90%, 70% | 10, 3, 2 | 3, 2, 1 | 5, 1, 1 | 3, 2, 0 |
| all their light lost | 0.7% | 1.7% | 1.5% | 2.0% |
| Coma's 312 galaxies over half in the galaxies' layer | 290 | 300 | 298 | 298 |
| nebula the galaxies' layer claims, thousand noise-pixels: Trunk, Sh2 230 | 743, 1,505 | 205, 954 | 197, 947 | 194, 828 |
| and NGC 6820 Hα, R | 448, 358 | 316, 244 | 304, 245 | 239, 207 |
| M51's core taken, raw and sharpened, thousand noise-pixels | 3.5, 9.3, 14.7 | 2.7, 6.8, 9.7 | 3.2, 5.0, 6.7 | 3.2, 7.5, 11.4 |
| dark pits in raw Coma over 8 and over 20 times the noise | 74, 9 | 34, 3 | 32, 4 | 34, 8 |
| Sh2 230's deepest pit, in noise | −210 | −224 | −58 | −46 |
| a held stack's bright star (peak 1,680 times the noise) left in the starless image | 0.4 | 1.3 | 1.1 | 1.1 |
| Coma's corner star, NGC 6820 R's at the milder sharpening, NGC 6820 Hα's: peak left, in noise | 4, 16, 18 | 6, 97, 124 | 4, 11, 32 | 4, 70, 29 |
| the comet's light kept within 60 px | 96.3% | 98.6% | 98.9% | 97.9% |
| bank 15 window 286's core within 4 px, thousand noise-pixels (relabelled truth 93) | 201 | 158 | 74 | 122 |
| and the rms from the relabelled truth within 12 px, in noise | 1,200 | 903 | 634 | 754 |

**What the z banks gave X72, X73 gives too, so it is the banks', not a
seed's. What X73 does worse varies with the seed, and X72 is the better
of the two on each. The bright core X72 seemed to dig is the relabel's
own call. X72 is the candidate to replace X63.** All 18 full sheets were
looked at whole first, then crops beside X63's, X69's and X72's:

- **The starless images are clean whole**, as X72's. One difference shows
  at full size: at NGC 6820 R's milder sharpening, the bright star at
  (3076, 5996) leaves a soft glow in the starless image, 70 times the
  noise at its peak, as X69's does (97). X72 and X63 leave a small dark
  middle (11, 16). M51's core shows faintly in the sharpened stars'
  layers, as in every run.
- **The same as X72, so the banks':** NGC 6820 Hα's star leaves 29 times
  the noise (X72 32, X69 124), raw Hα has no pits, and Sh2 230's deepest
  pit is −46 (X72 −58, the others −210 and worse). The losses match to
  the third place, and the galaxies' layer claims the least nebula of any
  run on all four stacks, less again than X72's.
- **Worse than X72, so the seed's:** halos on bank 15r (0.749 against
  0.674, X63 0.830), that R star, M51's sharpened core in the stars' layer
  (7.5 and 11.4 thousand against 5.0 and 6.7), Coma's light (2.0% lost
  against 1.5%, NGC 4789 87% against 91%, though no galaxy under 70%) and
  Coma's deep pits (8 against 4).
- **Window 286 is the relabel's.** The fit takes a star at the core's
  middle, 5,600 times the noise, with a star's fit. Run on that window,
  the relabel itself gives 52% of the core's light within 4 px to the
  stars and leaves the rest peaked at the middle. Against that truth X72
  is the nearest of the four runs and X73 next. The lump 3 px off the
  middle, which puts each run's peak 4 px off, is in all four. The other
  two windows behind most of the mean `sky_rms` (44 and 365) read the
  same: X72 and X73 are within 11 to 12 times the noise (rms, within
  12 px) of the relabelled truth, X63 and X69 64 to 80. So the sky tail on
  the older banks is the relabel disagreeing with their labels, not a new
  fault.
- **A bug the relabel brought, now fixed (41337106):** its core radius,
  named `CORE_REACH`, replaced the bank cutter's constant of that name
  (the least reach of a made star's stamp, 2 star widths), so a bank cut
  since 52189323 would have drawn faint stars on stamps of 1.5. None was:
  the five banks finished since are relabels. A test now fails on any
  module that sets a top-level name twice. It found one more, the
  sharpening sheets' edge step, which has run at 2.0 widths since it was
  written, not the 1.2 written for it; that is now its value by name.

X74 (X72's command, seed 17, 90,000 steps rather than 60,000) runs
overnight; longer beat wider before (X19). If it keeps X72's gains and
narrows the halos and Coma's light, it is the one to ship.

#### X74: X72 trained longer (2026-12-14)

| | X63 | X72 | X73 | X74 |
|---|---|---|---|---|
| loss on banks 15 and 13s, 448 px windows | 0.140 | 0.135 | 0.135 | 0.134 |
| on version 18's cluster validation windows | 0.331 | 0.167 | 0.166 | 0.165 |
| on version 19's, as X68, X69 and X72 learned them | 0.325, 0.319, 0.315 | 0.161, 0.157, 0.157 | 0.160, 0.157, 0.157 | 0.159, 0.154, 0.154 |
| `structure_rms` on bank 15r, median and mean | 0.276, 1.04 | 0.315, 2.01 | 0.326, 1.83 | 0.302, 2.76 |
| `sky_rms` on bank 15r, median and mean | 0.072, 0.54 | 0.078, 0.92 | 0.078, 0.77 | 0.075, 0.79 |
| `galaxies_kept` on bank 15r, median and mean | 0.994, 0.917 | 0.986, 0.870 | 0.987, 0.869 | 0.985, 0.869 |
| and on version 19's crowd bank as X72 learned it | 0.996, 0.980 | 0.998, 0.993 | 0.997, 0.994 | 0.997, 0.995 |
| `galaxies_stray` on that bank, mean | 1.25 | 1.19 | 1.22 | 0.065 |
| `halos_rms`, `spikes_rms` on bank 15r | 0.830, 0.877 | 0.674, 0.829 | 0.749, 0.837 | 0.708, 0.768 |
| sharpened bank 13sr, `cores_mean` median and mean | 0.064, −0.03 | 0.048, −0.04 | 0.052, −0.17 | 0.048, 0.36 |
| Coma's galaxies that keep under 95%, 90%, 70% | 10, 3, 2 | 5, 1, 1 | 3, 2, 0 | 3, 2, 0 |
| all their light lost | 0.7% | 1.5% | 2.0% | 2.2% |
| Coma's 312 galaxies over half in the galaxies' layer | 290 | 298 | 298 | 296 |
| nebula the galaxies' layer claims, thousand noise-pixels: Trunk, Sh2 230 | 743, 1,505 | 197, 947 | 194, 828 | 189, 848 |
| and NGC 6820 Hα, R | 448, 358 | 304, 245 | 239, 207 | 272, 226 |
| M51's core taken, raw and sharpened, thousand noise-pixels | 3.5, 9.3, 14.7 | 3.2, 5.0, 6.7 | 3.2, 7.5, 11.4 | 3.3, 10.7, 16.1 |
| dark pits in raw Coma over 8 and over 20 times the noise | 74, 9 | 32, 4 | 34, 8 | 30, 2 |
| Sh2 230's deepest pit, in noise | −210 | −58 | −46 | −46 |
| Sh2 230's deepest dark spot in the spikes' layer, in noise | −163 | −783 | −534 | −44 |
| a held stack's bright star (peak 1,680 times the noise) left in the starless image | 0.4 | 1.1 | 1.1 | 0.9 |
| Coma's corner star, NGC 6820 R's at the milder sharpening, NGC 6820 Hα's: peak left, in noise | 4, 16, 18 | 4, 11, 32 | 4, 70, 29 | 3, 86, 37 |
| the comet's light kept within 60 px | 96.3% | 98.9% | 97.9% | 98.9% |
| bank 15 window 286's core within 4 px, thousand noise-pixels (relabelled truth 93) | 201 | 74 | 122 | 131 |
| and the rms from the relabelled truth within 12 px, in noise | 1,200 | 634 | 754 | 742 |

**X74 has the lowest loss of any run on every bank, and the longer
training fixed two faults no seed did. It does not narrow the halos or
Coma's light: there it reads as X73, so X72 was the lucky draw on those.
X74 is the one to ship.** All 18 full sheets were looked at whole first,
then crops beside X72's:

- **The starless images are clean whole** on every stack and both
  sharpenings, as X72's. The one difference that shows whole is the same
  one X73 has: NGC 6820 R's bright star at (3076, 5996), at the milder
  sharpening, leaves a soft core 86 times the noise at its peak (X73 70,
  X69 97). X72 leaves a dark, mottled middle there instead (11). The star
  the frame cuts at that stack's left edge leaves more than X72's
  remnant, as it does in every run.
- **Two faults go that no seed fixed.** The spikes' layer no longer
  carries a dark spot in a saturated star's core (Sh2 230, −44 times the
  noise against −783 and −534). And the galaxies' layer on version 19's
  crowd bank no longer lights the windows that carried nearly all of its
  stray light in every earlier run (mean 0.065 against 1.19 to 1.25).
- **The losses are the lowest of any run on all five validation banks**,
  and not by a few batches: X74 has the lowest loss in 106 of 150 shared
  batches on banks 15 and 13s, and in 63 to 70 of 100 on each cluster
  bank. X72 has it in 9 to 14.
- **What X74 does worse is what X73 did worse:** halos on bank 15r
  (0.708 against 0.674), M51's sharpened core in the stars' layer (10.7
  and 16.1 thousand against 5.0 and 6.7, a little over X63's 9.3 and
  14.7; still about 1% of the core's light), Coma's light (2.2% lost against 1.5%,
  NGC 4789 86% against 91%, though no galaxy under 70%), and that R star.
  So these were X72's luck, not the z banks' gain.
- **The `structure_rms` mean on bank 15r is one window's.** Window 88
  carries it: that bank's truth keeps a bright compact source and two
  points about 800 times the noise and narrower than the stars, and every
  run takes the source (X63 too). X74 also takes the two points, which
  X72 half leaves. Without each run's three largest windows, X74 and X72
  are level (0.89 against 0.87).

X74 is published as `starless-v1-x74`, with the Core ML GPU allowed beside
the CPU (the largest difference on four whole images is 0.004 of the
noise).

#### The runs after X74: lowering the loss (planned, 2026-12-14)

Every run from X74 on goes on from X74's weights, on its banks, for 60,000
steps, seed 18, and is measured on the banks X74 was:

| run | width | learning rate | asks |
|---|---|---|---|
| X75 | 32 | 3e-5, a third of X74's | how much loss X74 still has at its width |
| X76 | 48 | 1e-4 | whether a wider network lowers it further |
| X77 | 32 | 1e-4 | X76 at X74's width: its control |

Every earlier run that went on from another (X62, X63, X64, X72, X74) used
1e-4, and each took about 0.002 off the loss. X75 asks whether a lower rate,
settling the network where it is, takes as much; X77 is that earlier way.

**A wider run starts as the narrower one.** A run given `--init-from` a
narrower run now widens its weights (`unet.widened`): each convolution
keeps its weights for the channels it had and gives its old outputs zero
weight on the new inputs, and the new outputs keep their random starting
weights, so they carry something and training moves the weights that read
them. X74 widened to 48 gives X74's output exactly, in doubles; it has 34.5
million weights to X74's 15.4. No run before tried a wider network since
the fit-first collapse was found (the wider X17 had stalled on it), so
width is untried as a way to lower the loss.

**Batches are built on threads.** The GPU was about a fifth busy: building
a batch took 203 ms of a 276 ms step, on one core. Batches are now built
ahead on `--batch-threads` threads (8 for these runs; 76 ms a batch), and
a step takes 78 ms, 3.5 times faster: 60,000 steps in 80 minutes. Each
step's batch comes from its own generator, so the batches are the same
whatever the threads (X75's first losses match its unthreaded start to the
fourth place, and a test holds the weights to it exactly on the CPU).

#### X75–X77: the loss is near its floor (2026-12-14)

Each took about 1% off X74's loss, and none much more than another:

| run | 15+13s | v18cr | v19cx | v19cy | v19cz |
|---|---|---|---|---|---|
| X74 | .1338 | .1647 | .1587 | .1543 | .1538 |
| X75 (3e-5) | .1328 | .1623 | .1565 | .1529 | .1523 |
| X76 (width 48) | .1322 | .1621 | .1565 | .1538 | .1532 |
| X77 (1e-4) | .1328 | .1623 | .1565 | .1536 | .1531 |

The loss cannot go under 0.10: each part's Charbonnier penalty is 0.01 at
no error, and the parts weigh 1 (starless), 1 (halos), 4 (spikes) and 4
(galaxies). Of the 0.0338 X74 had above that, X75 and X77 took 3% and X76
5%. Each run's validation loss stood still over its last 15,000 steps. The
lower rate settles where the usual one does (X75 and X77 are level), so it is
the length that helps. The wider network wins most batches (112 of 150 on
15+13s) but by little, and it pays for it:

- **X76 takes small galaxies as stars.** Two of Coma's catalogued galaxies
  go into its stars layer nearly whole (IC 3960 keeps 21% of its light, PGC
  44486 41%), and neither has a Gaia star on it (IC 3960's one Gaia source
  is its own centre); a third loses its bar. Its galaxies kept fall on every bank (v16s 0.69, X74
  0.74), and it puts more of M51's sharpened core into the stars layer
  (17,000 noise-pixels to X74's 11,000).
- **X75 and X77 take out stars beside galaxies that X74 left.** Coma's
  census counts them as galaxy light lost (5.0% and 4.2% of the light of 52
  star-like galaxies, X74 2.2%), but every one is a Gaia star of magnitude
  10 to 15 within a galaxy's ellipse: by NGC 4789 a magnitude 10 star whose
  core X74 left, with a hole in its stars layer. With length the runs also
  take more of the Trunk's brightest star (X77 leaves 780 noise of 3,190,
  X74 1,760) and of the R sharpened star at (3076, 5996) (9 to X74's 86),
  and leave fewer pits in Coma (9 to 30); X77 leaves a deeper dark spot on
  one bright star's spikes (-114 noise, X74 -44), and all three a little
  more of the Hα star X74 kept partly (42 to 44 noise, X74 33). Every
  whole image matches X74's to the eye.

**Where the rest of the loss lies.** Most of what is left of the starless
part's is where faint stars were: star light of 1 to 10 noise holds 23% of
15+13s's weight and 59% of the part's loss above its floor; the plain sky
holds half the weight and a tenth of it. On v18cr the faint stars hold 46%
and the weighed places with no star (its galaxies) 25%. The wider network
takes 4% off the faint stars' share.

That part is not light left: in noise units the starless image's error at
faint stars averages +0.05 (+0.10 at 3 to 10 noise; +0.17 where no listed
star is within 4 px, a fifth of them) against a size of 0.4 to 0.6, and it
is not the pixels' noise either, for over 3 by 3 pixels it falls only from
0.39 to 0.29. It is an error of the star's size, as big as measuring a star
of 1 to 3 noise allows: a star 2.5 pixels across is weighed from about 3.5
pixels' worth of its peak, so its brightness is known to about half the
noise at the peak whatever reads it. In the sky the error is 0.04 noise,
so the truth's noise there is the input's own and is matched. The one
place with a lean is the weighed places with no star, the galaxies and the
sky's sharp structure: the starless image is 0.12 to 0.15 noise under the
truth there (size 0.3), light taken that is the galaxies' and nebula's. That
is what a run could still learn, 12% of the starless part's excess on
15+13s and 25% on v18cr; runs that only go on longer, slower or wider take
a hundredth off the loss at most.

#### X78: a galaxy's light weighed up (2026-12-14)

Split further (60 batches of 15+13s, X74's weights), the lean is a tail,
not a shift. In the galaxies' places with no star light the error's median
is 0.00 to -0.03 noise at every brightness, its mean -0.02 where the truth
is under 3 noise, -0.06 from 3 to 30 and -0.7 over 30; in the sky's
structure the same. Those places hold 18% (galaxies) and 5% (structure) of
the weight and 8% and 5% of the starless part's excess. The worst of it is
where the fit took for a star light that is not one (a galaxy's nucleus, a
bright knot): 0.7% of the weight and 7% of the excess, the fit 3.3 noise
under the truth at the median and the run still 0.8 under.

Crops of the worst places show two things. In galaxies, a faint galaxy is
taken whole, a red disc in the run less the truth, or a starlike nucleus
the fit holed is put back only in part; X77 matches X74 in all of them. In
the sky's structure the worst places are crowded fields whose truth keeps
stars the clean sky held, where taking them is no fault. So the structure
weight stays as it was, and the galaxies' is raised:
`Settings.galaxy_light_weight` (`--galaxy-light-weight`) weighs the
galaxies' places with no star light over the noise that many times more.
X78 is X77 with it at 3 (galaxies 30 times the plain sky, stars 10): on
from X74, 60k steps at 1e-4, seed 18. Its own validation loss is on its
weights; it is judged on X74's, by the galaxies kept in the evaluations
and in Coma, and by star removal held where X74's is.

X78 keeps the galaxies, and pays for it in stars. On X74's weights its
loss is X77's (0.1329 on 15+13s, X77 0.1328; v18cr 0.1621 to 0.1623; v19cz
0.1548 to 0.1531). The made galaxies' light kept rises on every bank (v15
0.90 for X74 to 0.96, v16 0.91 to 0.96, v16s 0.93 to 0.97), the error over
the sky's structure falls by a fifth to a third (0.30 to 0.23 on the
composites, 0.16 to 0.11 on the crowds), and the galaxies' places' lean
halves on v18cr (-0.046 to -0.023 noise at 3 to 30, -0.18 to -0.11 over
30). Where the fit holed a nucleus the run is 0.25 noise under the truth at
the median (X74 0.62) on the crowds; faint galaxies taken whole are taken
as before. M51's core gives the stars layer a third less of its light.

The stars: on the crowd banks the cores keep a third more (0.18 to 0.25)
and a tenth more starlight is left; in Coma the catalogued stars beside
NGC 4927, NGC 4869 and PGC 44792 stay in the starless image as X74 left
them and X77 took them; the Hα star at (9426, 5006) keeps 61 noise (X74 37,
X77 51), part of it in the galaxies layer; the Trunk's brightest star
keeps 1,905 of 3,186 (X77 782); the galaxies layer holds a quarter more
light on the nebula fields, where there are no galaxies. The whole images
match X74's. Not shipped.

A star on a galaxy weighs a third of the galaxy about it, so near a galaxy
a run gains by leaving the star. X79 weighs the galaxies' places three
times with the stars on them (`Settings.galaxy_light_stars`), as X78
otherwise.

X79 lands between X74 and X78 on the galaxies and does not win the stars
back. On X74's weights its loss is the others' (0.1329 on 15+13s; v18cr
0.1617, X78 0.1621; v19cz 0.1543, X77 0.1531). The made galaxies' light
kept is 0.95 on v15 and v16 and 0.96 on v16s (X74 0.90, 0.91, 0.93; X78
0.96, 0.96, 0.97), the structure error 0.28 on the composites and 0.14 on
the crowds (X74 0.30 and 0.16, X78 0.23 and 0.11), and on v18cr the
galaxies' places lean -0.031 noise at 3 to 30 and -0.14 over 30, with a
holed nucleus 0.41 under the truth at the median (X74 -0.046, -0.18, 0.62).
In Coma the stars beside NGC 4869 and PGC 44792 go to the stars layer in
part, as X77 took them; NGC 4927's stays, as in X78. Everything else on
the stars is as bad as X78 or worse: the crowds' cores keep 0.22 (X74 0.18)
and their starlight left is the most of any run (0.0169 at the median, X74
0.0155, X78 0.0162); the Hα star at (9426, 5006) keeps 68 noise (X78 61, X74
37) with 72 in the galaxies layer; the Trunk's brightest star keeps 2,018
of 3,186 (X74 1,762); 67 Gaia stars in Coma are claimed (X78 56, X77 48);
and M51's sharpened core gives the stars layer more than X74 did (13.9
thousand noise-pixels at s50 and 21.1 at s70; X74 10.7 and 16.1, X78 6.8 and
10.4). The whole images match X74's. Not shipped.

So weighing a galaxy's place up, with or without its stars, trades star
removal for galaxies kept at this size, and no setting of it keeps X74's
stars. The loss on X74's weights moves by under 0.1% across X77 to X79:
what is left is not where the weights point. X74 stays the published model.

### Short star lists (X80)

X74 takes out little of a star its list lacks (see "Listing the stars"): on
a Crescent Nebula Hα stack with no plate solution, or with the standard
Gaia DR4 bundle's stars to G 13, it left 21,400 of the 23,200 points over
10 noise, and 1,600 with a G 17 catalogue's. Every bank composite lists all
the sources it holds, deeper than any catalogue would over its stack, so a
network learns that a point the list lacks is no star: a galaxy's compact
core, most often. The runtime is often given less: the G 13 bundle, a
Tycho-2 catalogue, or a stack master written with no plate solution.

`cut-starless --short-lists SHARE` (be362ed9) fits that share of the
composites from a shorter list (`list_depth`): a quarter from none, knowing
no catalogued galaxy and taking halos wherever the fit finds them, as the
runtime fits an unsolved image; the rest from the sources (stars and
galaxies' alike, on the stack's catalogue's G scale) to a magnitude drawn
evenly from 11 to 16. The depth is drawn on a stream of its own, so the
composites are those of a bank cut without, but for the draws that would
have been a comet stack's. The truths are the same, so what the network
must learn is to take out the stars the fit left in the input and the
marks plane lacks.

Two version 19 banks with every composite short (`--short-lists 1.0`), half
sharpened as the crowd banks are, relabelled as the z banks were: v19lz,
train (512 stacks, one draw of 8 windows) and validation (140 stacks, one
of 4). X80 is X77's run (on from X74, 60k steps, seed 18) with the train
bank added, about 16% of draws, so that X77 is its control. It is judged on
the v19lz validation bank beside X74 and X77, on the 13 banks X74 was, and on
whole images: the full-size sheets, the Crescent unsolved, to G 13 and to
G 17, and Coma's compact galaxies, which an unlisted-point-is-a-star network
may take.

## Runtime

Status, 2026-12-01: built and tested in `seiza-model` (`starless.rs`, the
fit in `starless_fit.rs`), with `seiza model starless`, the C ABI and
Python. A run needs the image alone: it lists the stars, fits them and makes
the reach plane itself, as the trainer does (`starless_sky.runtime_fit`).

### What a run takes and gives

A run takes an image from any stacker and, to start its list of stars from,
the star catalogue's stars over it (places in its pixels with a magnitude
each), or none, and the object catalogue's galaxies over it. Everything
else is a fixed operation on the image, as for every shipped model:

- **The noise map** is the image map the other two models read
  (`noise_model.image_sigma`, revision 2: 32 px blocks, the map's level
  1.13, raised as the image's noise correlation exceeds 1.24), from the
  card's `reading`.
- **The stars** are the ones the stack shows, as the clean-sky pass and the
  whole-image examples list them (below). `seiza model starless` lists the
  catalogue over a TAN solution in the headers (every source within the
  field's half diagonal and a twentieth more that falls on the image, as
  `starless_sky.listed_stars` does) and the object catalogue's galaxies;
  `--star-list` takes a CSV instead, which must be the catalogue's whole
  list, not stars already chosen: the first fit chooses again, and with
  fewer faint stars beside them it drops more; with neither, the
  detector's stars alone are taken out.
- **The fit** (fit-first models) is `clean_sky(image, stars, noise=...,
  clip=..., refine=..., wings=True)`'s starless sky and model.
- **The reach plane** (models that read it) is made from the fit's model
  over the whole image before it is tiled.

It gives four outputs, laid out as the image, which add back to it to
float precision: the starless image; the stars (their cores and wings,
with their photon noise, and the share of the halos not kept); the
diffraction spikes; and the share of the galaxies not kept. The network's
layers are held, so the shares are chosen after the run with no second
inference (`Starless::kept`, as a noise run's `Denoised::blend`).

Stars only add light, so the starless image is held to the image: at no
pixel is it brighter than the image by more than four times the noise map
there (`ADDED_NOISE`). A starless image keeps the image's own noise where
no star is and differs from it by about the noise where one was taken out,
so only light a network made reaches that far. What it gives over that
comes off its galaxy layer's positive part first, then off the rest of the
starless image, and the stars layer takes it back, so the outputs still add
back to the image. The trainer holds it the same way when asked
(`starless_model.held_to_image`, `layers(held=True)`); its validation
numbers are measured without it, so runs stay comparable.

| | Rust (`seiza-model`) | C ABI | Python |
|---|---|---|---|
| open | `StarlessModel::open(bundle, backend, options)` | `seiza_starless_model_open` | `StarlessModel(model, backend, ...)` |
| run | `remove_stars(image, &[CatalogueStar], &StarlessOptions { galaxies, fit, track, progress, cancel })` | `seiza_starless_model_remove_stars` (stars as `SeizaPsfCatalogueStar`, galaxies as `SeizaGalaxyEllipse`, a fit as two nullable planes laid out as the image, a comet stack's track as a nullable `SeizaStarTrack`) | `remove_stars(image, stars, galaxies=, fit_starless=, fit_model=, track=)` |
| outputs | `Starless::kept(&KeptShares { halos, galaxies })` → `StarlessLayers` | `seiza_starless_kept` (JSON `{halos, galaxies}`, four nullable buffers) | `Starless.kept(halos=, galaxies=)` → `StarlessLayers` |
| report | `Starless::report`, each channel's `fit: Option<StarlessFitReport>` | `seiza_starless_report_json` (`channels[].fit`) | `Starless.report` (`channels[i].fit`) |
| files | `RestorationImage::remove_stars`, `FileStarless::write_linear(&StarlessFiles, &KeptShares)` | none yet | none yet |
| CLI | `seiza model starless IN -o STARLESS [--stars-output] [--spikes-output] [--galaxies-output] [--halos-kept] [--galaxies-kept] [--star-list] [--data] [--objects] [--nucleus] [--comet-path]` | | |

A host that made a fit itself may give it, with the stars it took out as
`stars`, which are then marked as given; the report's `fit` is then none.
An image with too few stars for a PSF is refused (`ModelError::PsfField`,
`TooFewStarsError` in Python). An installed model lists its baseline, its
layers and the shares it keeps unless told (`InstalledModel.starless`, the
C listing's `starless`).

### Listing the stars

As `starless_sky.measure` lists a stack's stars, each channel:

1. The clip level from the brightest objects' peaks, and the detector's
   stars, as `psf_fields.detections` finds them (`psf::detections`, shared
   with sharpening: both structure removals, the clipped cores).
2. The PSF field with stars saturating at the clip, one PSF for the whole
   image where too few stars give a varying one.
3. A first fit at the catalogue's places (those on the image): a star it
   measures at SNR 3 or more, or finds saturated, is taken out, unless it
   lies in a galaxy's ellipse and fits poorly as a star (reduced χ² over 2)
   or lies within 0.15 of the way out from the galaxy's middle.
4. The detector's stars with no catalogue star within 3 px, off the
   galaxies, with magnitudes on the catalogue's scale (a line fitted to the
   catalogue stars measured over SNR 20, 20 at least; none added without
   it). With no catalogue star on the image, the detector's stars alone,
   by their instrumental magnitudes: a run from the image alone.
5. A star is refined when its flux (the first fit's, or the detector's)
   reaches 5 times the noise over a Gaussian's effective area for the
   field's FWHM at the middle, as the bank refines a composite's stars by
   their known flux (`starless_bank.fitted`) and the whole-image examples
   by the clean-sky pass's.

The places plane marks the stars so listed (shown, then detected).

The list's depth matters more than anything else a run is given
(2026-12-15). Every bank listed its stars from a catalogue to G 17 or G 20,
so the network learned to leave to the fit what the fit takes and takes
little of a star the list lacks. On a Crescent Nebula Hα stack (6248 ×
4176, 1.03″/px, 23,207 points over 10 noise), X74 left 21,411 of them with
no list (2,453 detector stars), 21,362 with the standard Gaia DR4 bundle's
1,237 stars to G 13 (1,310 more from the detector), and 1,643 with a G 17
catalogue's 31,783. The default catalogue was found as a solve finds it,
which takes the DR4 bundle's directory first, so a machine with a G 17
catalogue beside it still listed to G 13; and stack masters written without
a plate solution list none. The runtime now takes the installed catalogue
listing the most stars (`seiza::data_paths::deepest_star_data`) and notes a
list of 50 stars or more whose faintest is brighter than G 16
(`StarlessNote::ShallowCatalogue`). A model that also takes unlisted stars
would need banks listed short of their depth some of the time.

### The fit

`clean_sky(..., wings=True)` less what is the clean-sky pass's own (the
photon term, the mask, the glow rings, the core and dipole tests and the
star table): the refined stars fitted first (`StarPositions::Refined`, 1 px
at most), the rest at their places on what they leave, both against the
image map and saturating at the clip; the field's systematic miss
(`psf_miss`, `without_miss`, the Fourier shifts done as a direct transform
of the cut, whose kernel is real for an odd side); the wings (`winged`,
with the trainer's Lanczos-3 shift ported); then the halos (`haloed`): each
star over 20000 times its noise whose halo stands over 3 times the noise on
the 48 px ring has it read in 24 rings to 768 px and two sky rings to
1024 px, 8 sectors each (past 64 px from 4 px blocks' means), fitted as a
light per ring over a sloping plane by least squares of least norm
(sectors off the fit by 4 times the median miss dropped, three rounds), the
sky past where it ends taken off, and drawn while it falls at least as
r^−0.75; brightest first, each on what those before leave. A star is left
without one where a ring over 10 times the noise is not round (its
faintest sector but one under half its brightest but one), where it lies
within one of the catalogue galaxies the run is given (the trainer's
`galaxy_mask` at the star's pixel), or where the halo is not 3 times the
noise at 48 px over the sky past it; each ring holds no more than its
faintest sector but one over that sector's own sky past the halo, with
0.15 of the noise and 1% of its light to spare, where 4 sectors are read.
NaN where the image is.

Every constant is in the card's `starless.fit` section (the field's
options, the detector's, `shown_snr`, `refine_snr`, `max_shift_px`,
`same_star_px`, `scale_snr`, `scale_stars`, `galaxies`, `psf_miss`, `wings`,
`halos`), which the bundle writer fills from the trainer's constants, so a
change to the fit changes the card and its hash.

The port is held to the trainer by fixtures its Python records
(`make_starless_fit_fixtures.py`, `starless_parity.rs`): on a 288 × 224
star field with clipped stars, a galaxy and faint stars, the same stars,
refine flags and counts, the starless estimate and model within two float
steps (10⁻³ of a pixel of up to 6000), and the reach plane exactly; the
halo step on the trainer's own test scenes (a halo over a sloping sky and
by a vignetted edge, a faint one, a star on a broad nebula, a halo with a
nebula on one side, a long galaxy about a source on its nucleus, a round
one unknown and known, and a halo with a long galaxy across its outer
rings; `make_starless_halo_fixtures.py`, the noise drawn from a hash of
each pixel so the scenes need not be committed) changes the same pixels by
the same amounts.

### Reading a whole image about one level

The trainer reads a window about its own level and scale
(`starless_model.network_reads`); with `level_jitter`, which every run
since X13 has, it learns to read one about another, as a whole image read
about one does. So the runtime reads each channel of the whole image about
one level and one scale, and every tile reads a pixel exactly as every
other tile does:

- `level` is the median of the channel, `scale` the median of its noise
  map (1 where that is 0), each over every pixel with NaN read as 0, as
  the bank's windows hold them (`np.nan_to_num`) and the trainer took them.
- Every plane is read with NaN as 0, as the banks hold them. The image and
  the fit's starless estimate are read as `asinh((x − level) / (scale ·
  asinh))`, with `asinh` the card's 5; the fit's model the same about 0;
  the noise map as `σ / scale`, or its asinh where the card's
  `reading.noise_plane` is `asinh` (`Settings.compressed_noise`); the
  stars' places as they are; the marks as 1 where a place is marked; and
  the reach plane as `asinh(spread / (scale · 1000))`. Each step is single
  precision, in the trainer's order, and each divisor is rounded once, as
  numpy divides by it. The planes are made a row at a time as each tile
  reads them, so none is held whole.
- The network's first plane is a residual on the compressed baseline (the
  fit's estimate, or the image), its others are read about 0: the starless
  image is `sinh(baseline + r₀) · scale · asinh + level`, each layer
  `sinh(rₖ) · scale · asinh`. The stars are `(image − starless) − (halos +
  spikes)`; the galaxies lie within the starless image.
- `kept` with shares `h` and `g`: starless `starless + h · halos − (1 − g) ·
  galaxies`, stars `stars + (1 − h) · halos`, spikes as they are, galaxies
  `(1 − g) · galaxies`, with the large galaxies as below where `g` is under
  1.
- Every output is NaN where the image is not finite.

The stars' places mark each star at the pixel its place rounds to, half to
even as Python rounds, with `10^(−0.4 (m − m₀))` for `m₀` the brightest
listed, the larger where two meet (`starless_bank.points_plane`).

### Galaxies larger than the network sees

Moving the galaxies to an output of their own is optional, and off by
default (`kept.galaxies` is 1 on every card). Asked for, the network's layer
alone would tear a large galaxy apart: the network sees about 100 px about a
pixel, and the loss never told it about real galaxies' light, which the
banks do not know apart from the sky's. Of M51 on C925's stack, 2,500 px
across, the layer holds 23 to 38% in all eight runs measured (X38 to X60):
the nucleus, NGC 5195, some knots and slivers of the arms. Galaxies to 120 px
across come out whole, at 96 to 111% of their light. So, where `g` is under 1
(`starless_galaxies.rs`):

- **A galaxy whose outline's semi-major axis is over `reach_px`** is not
  taken from the layer. The sky in a ring 1.4 to 1.75 times its outline is
  read as medians of 16 px cells, other galaxies' left out, and carried
  under it as a stretched skin lies (each unknown cell the mean of those
  beside it, the image's edges free). Everything over that is moved, out to
  1.1 times the outline and by less and less to 1.4. An outline's short axis
  counts as a third of its long one at least. Outlines whose rings meet are
  moved as one.
- **The sky keeps its noise there.** Where the galaxy was, the starless
  image is left with the image's own fine noise if that is the sky's, or
  noise made as strong and as alike from pixel to pixel if the galaxy's
  detail or light hides it. Coarse noise (past about 10 px) cannot be told
  from the galaxy's light and leaves with it, so that is made everywhere, as
  strong as the ring's. Without it the sky stayed half as rough as it should
  at 16 px in a band about M51, plain to see once binned. All of it is drawn
  from each pixel's place, so a run repeats exactly.
- **It stays whole** in the starless image, none of it moved, where less
  than half of that ring is on the image.
- **With no outline** (no solution, no object catalogue), a piece of the
  layer longer than three times the reach, and the pieces as near it as it
  is wide, stay in the starless image. The same rule leaves there what the
  layer wrongly takes of a nebula or an image's edge.
- **No hole is dug under the sky.** The layer may hold more light than the
  starless image, most often at a star that the network takes in part as a
  star and whole as a galaxy; moved out, it left a black hole, up to 510
  times the noise deep about Sh2 230. Where moving the layer would leave a
  pixel over 4 times the noise under the sky (the median, over 7 cells each
  way, of the cells' medians), that pixel and those within 3 px that are
  over 1.5 times under are left at the sky with noise as strong as the
  image's. A place the starless image already shows as dark is not filled.
  X44's holes over 8 times the noise deep went from 109 to none on Coma,
  from 18 to 8 about Sh2 230, the worst 20 and within bright nebula, and
  from 7 to 1 on the other four stacks.

The outputs still add back to the image, and nothing is worked out until a
caller first keeps less than all of the galaxies.

X44 on real stacks with no galaxies kept, each image looked at whole: M51 and
NGC 5195 come out as one piece, bridge and outer arms too, and the sky left
shows no outline or ghost of them on a hard stretch, its noise 0.93 to 0.95
of the sky's at 1 px and 0.76 to 0.90 at 16. The 60 brightest spots of the
network's layer of Coma all leave, and its false strip at the frame's left
edge stays. With every galaxy kept, the galaxies' output is zero, and the
stars' and spikes' are the same bit for bit. Two stars cut by the left edge
of M51's frame, which the run leaves in the starless image, leave with the
galaxies instead: the network takes them for some.

What this does not mend: on nebulas, where no galaxy shows, the layer still
holds patches of nebula too short for the rule above, and they leave with
the galaxies. About Sh2 230 they are few and small. On the Elephant's Trunk
they are many: the bright rims at the top right, scraps along the trunk and
the glow inside the globule's head. On NGC 6820 there are a few faint ones
in Hα and a handful of dots in R. The layer is the network's, in X44 and X59
alike, so the cure is in training; until then, keep the galaxies on a nebula
(the default).

### Tiling

A pixel's output depends on the input within the network's reach and no
further: measured on X35's and X36's exported graphs by the gradient of one
output pixel, 109 px (five levels). So a tile's output past that from its
inner edges is exactly what a whole-image pass gives, and the card's
`starless.reach_px` must not exceed its tiling's `margin`, or the card is
refused. (The bundle writer measured it on the trained network until
2026-12-10, where SiLU's slope underflows to 0 in channels far below zero and
hides every path through them: X44's card said 13 px, X45's 4. It now reads
it off the network's shape. X44's tiles, with a margin of 16 px rather than
112, had moved 99.9% of M51's and Coma's pixels by under 0.005 of the noise,
so what those bundles were checked for stands.) Tiles start on multiples of 16 (2⁴ for five levels). The bundle
writer gives a 512 px tile, the reach rounded up to 8 as the margin (112)
and the rest of a 256 px overlap as the ramp (32). Past the margin the
blend's weights only mix outputs that agree, so it neither shows nor
matters where tiles meet; the network's planes are blended before they are
released. A GPU backend's 1024 px tile gives the same answer, faster.

`tiles::infer_planes` blends any number of output planes through the same
weights, keeping its f64 sums for one band of rows a tile tall and
finishing the rows above each row of tiles before moving on; the noise and
sharpening runs go through it with one plane, and their fixtures pass
unchanged.

### The card

```json
"task": "starless",
"inputs": [{"tensor": "planes",
            "planes": ["image", "fit-starless", "fit-model", "noise", "star-places", "star-marks",
                       "reach"]}],
"output": "output",
"reading": {"noise_map": "image", "noise_plane": "asinh", "sky": "global", "sky_block": 32,
            "flat_block": 256, "image_map_scale": 1.13, "noise_correlation": 1.24},
"tiling": {"tile": 512, "margin": 112, "ramp": 32, "multiple": 16},
"starless": {"baseline": "fit-starless", "layers": ["halos", "spikes", "galaxies"],
             "asinh": 5.0, "reach_px": 109, "kept": {"halos": 0.0, "galaxies": 1.0},
             "fit": {"field": {...}, "points": {...}, "shown_snr": 3.0, "refine_snr": 5.0, ...},
             "reach": {"cell_px": 8, "core_px": 16.0, "radius_px": 512, "soft": 1000.0}}
```

The planes are named as the trainer's `READS` with its `marks` and
`reach`, the points plane as `star-places` (a sharpening model's `points`
are rendered sources) and the marks as `star-marks`. The check refuses: a
fit estimate without its model or the other way round; a baseline that is
not the image or the fit's estimate, or not read; layers other than none,
halos and spikes, or those and the galaxies, in that order; no noise or
stars' places; a reach plane without a `reach` section or the fit, or a
section without the plane; a sharpening model's planes; a margin short of
`reach_px`; shares outside 0 to 1; fit constants out of range; a flattened
sky, a constant noise map or a hole guard; and any field it does not know,
so a card that needs more than a build has is never half run. Denoise and
sharpening cards refuse the starless planes and section.

`bundle.write_starless_bundle(store, run, directory, name=...)` writes it:
the graph traced with its height and width free, one per precision, the
single-precision one held to PyTorch on ONNX Runtime's CPU provider (10⁻⁶
of its output for X35 and X36); `reach_px` measured on the graph; the fit's
constants from `starless_sky` (`starless_fit_card`). A run without
`level_jitter` is refused: the runtime reads a whole image about one level.

### The reach plane

The fit model's positive light summed in 8 px cells, convolved with `(1 +
(r / 16 px)²)⁻¹` out to 512 px (by an FFT, as the trainer's), brought back
up bilinearly as PyTorch does with corners not aligned, over the whole
image before tiling: it matches the trainer's to the float on the fixture.

### Output versions

A star removal's output is `seiza_model::OUTPUT_VERSION`'s, which hosts key
cached results on with the card's hash, the backend and the precision, and
here also the stars, galaxies and fit given. The noise and sharpening
fixtures (`tests/runtime.rs`, `tests/sharpen.rs`) pass unchanged through the
banded blend and the halo step's later rules, and no star removal has
shipped, so the version stays. The
tiny starless bundle (`tests/fixtures/starless/tiny`, a 1 × 1 convolution
from six planes to four) holds the reading, the release, the tiling and the
outputs, from Rust, C and Python, on a fit given and on the fit fixture's
star field with the run's own. A change to the fit or the reading is a
change to what models were trained on: the trainer makes it too, the
fixtures are recorded from its Python, and `OUTPUT_VERSION` moves.

### Run time (2026-12-13)

X63 on NGC 6820 Hα (9576 × 6388, 989,000 catalogue stars on it, 344,000
taken out), the network on Core ML's GPU, the old and new builds run in
turn on a Mac shared with other work:

| Step | Before | Now |
|---|---|---|
| Detector and PSF field | 27.5 s | 4.8 s |
| Catalogue fit (positions fixed) | 14.3 s | 9.6 s |
| Sky fit (refined, then fixed), miss, wings, halos | 24.8 s | 12.2 s |
| Network (104 tiles of 1024) | 4.0 s | 4.0 s |
| Whole run | 72.4 s | 31.7 s |

The same run with the network on the CPU, at tiles of 512, took 150 s
before, 87 s of it in the network.

The starless, star, spike and galaxy images are byte-identical to before
every change (#593 for the detector and star fit, and the wings laid down
by bands of rows here). What changed:

- The detector measured its candidates one at a time; it now measures them
  in parallel.
- The star fit summed whole rows of zeros into both triangles of each
  group's normal matrix. It now sums only nonzero terms and only the
  lower triangle, which is all the Cholesky factor reads.
- Its stamp cache, too small for 989,000 stamps, kept none, so each stamp
  was placed about seven times. It now keeps as many as its 1 GiB holds.

Most of what is left is the star fit's own arithmetic, inherent in its
least squares, and the elliptical Moffat each candidate wing fits to its
stamp.

**Run the network on the GPU.** Bundles so far list only `cpu` under
parity, so the runtime picks the CPU unasked, and the network alone then
takes three times the rest of the run. Core ML on the GPU, at its 1024 px
tile, matches the CPU's 512 px run to 0.0002 of the noise in the starless
image and 0.0014 in the stars, at most. The next bundle should name
`coreml-gpu` as well.

### Open questions

- **Colour.** The trainer is mono; the runtime runs each channel alone,
  with its own list, field and fit. The plan wants one set of positions and
  shapes for the three channels.
- **The halos' default share**, chosen by eye on the sheets, and whether
  the galaxies' default stays all kept.
- **File calls in the C ABI and Python** (`seiza_starless_model_remove_stars_file`,
  `StarlessModel.remove_stars_file`), as the other two models have, once
  hosts want them; and whether the catalogue and object listing moves into
  a core crate so both bindings list stars as the CLI does.
- **The detector's memory.** The detector's two passes set a run's peak
  memory (5.2 GB, against 2.5 to 3.2 GB while the network runs). Since its
  candidates are measured in parallel, the passes take 5 s on NGC 6820's
  stack, and running them at once would save less than the 2 GB it adds.
- **Image-alone lists.** With no catalogue, the detector's stars are listed
  by their instrumental magnitudes; the trainer has never seen such a list.
