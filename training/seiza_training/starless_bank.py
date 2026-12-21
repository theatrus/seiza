"""Known-truth composites for the starless model, and their bank
(`docs/design/ml-star-removal.md`).

A composite is a stack's clean sky (`starless_sky`) with stars put back:

- as many as the clean-sky pass took out of it, up to half again or down to
  half, at random places, their magnitudes drawn from those it took out and
  their light from the stack's own magnitude scale, so the field's crowding
  and brightnesses are its own;
- all of one telescope's shape: the stack's own PSF field (its recorded or
  measured stamps), or a pupil's (`starless_stars`) of random vanes,
  obstruction and spikes, blurred to the stack's stars' width;
- the brightest with halos: wide wings holding a share of their light, and
  some an off-centre reflection ring;
- clipped where the stack clips, and with their own photon noise, at the
  stack's photon term.

And galaxies, which are not stars and are kept: a disc and a bulge each
(`starless_stars.galaxy_stamp`), blurred by the telescope as its stars are
(a pupil's without its vanes), the smallest as small as the stars, at the
stack's stars' brightnesses or fainter (`made_galaxies`). Some carry a
catalogue source at their middle, as a catalogue lists compact galaxies
and galaxies' nuclei among its stars: those are fitted as stars and marked
on the points plane, so that a network learns to give back what the fit
takes out of a galaxy.

Its truth: the starless image is the clean sky with the galaxies (their
light and its photon noise), the stars layer the composite less it (the
stars' light as the image shows it, clipped, with their photon noise), so
the two add back to the input exactly. The sky noise stays with the
starless image. The galaxies' own light, noise-free, is kept apart as the
halos' and spikes' are (`galaxies`), and where the clean sky's own
catalogue galaxies are (`galaxy_mask`), whose light is not known apart
from the sky's.

A share of the composites is sharpened, as a user sharpens a stack before
taking its stars out (`sharpened`): the input and each truth by the same
sharpening, so that the layers still add back to the sharpened input, and
the composite fitted after it.

So that a network can be trained to heal what the catalogue fit leaves, each
composite is also fitted as the runtime fits an image: its stars, listed at
the places they were put (as a catalogue lists them), fitted with the PSF
field measured on the composite itself and taken out (`starless_sky
.clean_sky`). The fit's starless estimate and stars model are kept beside
the truth, and a plane marking where the stars are, so both ways the plan
compares can be trained from one bank: a network that heals the fit's
estimate, and one that reads the image and the places alone.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import math
import multiprocessing
import os
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import starless_sky
from . import starless_stars as stars
from .store import Store

# Raised with the bank's layout or what it holds, so a bank of another is cut
# anew. 3: the fit's estimate carries bright stars past their stamps, fainter
# made halos and rings, the halos' and spikes' own light, on clean skies of
# version 3. 4: stars are moved into place by Lanczos-3, not by Fourier
# transform (`add_star`). 5: made galaxies, kept in the starless truth, and
# the clean sky's galaxies' ellipses, on clean skies of version 4 (galaxies'
# sources not taken out). 6: a quarter of the made galaxies thin discs seen
# edge-on, each sampled finer wherever its disc is thin. 7: large made
# galaxies, one in some windows, their bulges up to bright stars' peaks; no
# made star brighter than its stack allows (`PEAK_OVER_CLIP`). 8: halos
# drawn as far as their light reaches (`halo_reach`), with tails as shallow
# as real ones (`HALO_BETA`). 9: the fit's estimate takes out bright stars'
# halos as far as they are measured on the image (`starless_sky.haloed`).
# 10: no halo taken where it is not round, nor about a star within a galaxy,
# made (`HALO_FREE_GALAXY`) or catalogued. 11: a halo strong over the sky
# past it, and no brighter than its faint sectors (a nebula about a star is
# not its halo). 12: a composite is fitted as the runtime fits an image
# (`fitted`): the catalogue's sources a first fit at their places shows,
# with the detector's stars it lacks, refined by the first fit's flux, so a
# faint star on a galaxy's or a nebula's light is refined as the runtime
# refines it; and some listed galaxies carry more sources about their
# middle (`GALAXY_MORE_SHARE`), as a catalogue splits a nucleus. 13: as 12,
# with no galaxy carrying more sources (`GALAXY_MORE_SHARE` 0): X40, trained
# on 12, learnt to keep light at listed sources and through the runtime adds
# it at bright stars. 14: some draws of a plain bank are a comet stack's
# (`TRAILED_SHARE`, `trailed_window`): each star a dash along the comet's
# track, what a stack's rejection leaves of it, marked as a segment and not
# fitted. 15: as 14, with a comet in some of those windows (`TRAILED_HEAD_SHARE`,
# `comet_light`), its head and tail kept in the starless truth: X42, trained
# on 14, took the dashes off a comet stack but bit into the comet's head where
# stars' tracks cross it. 16: no made galaxy as sharp as a star peaks past
# `GALAXY_POINT_PEAK` times the noise: X44, trained on 15, kept bright stars
# in its galaxies' layer, as half of 15's bright made galaxies were as
# compact as its stars, most of those marked. 17: the object catalogue
# lists some made galaxies (`GALAXY_CATALOGUED`), and the fit takes them as
# the runtime takes a catalogued galaxy, so no source on one is marked; only
# a galaxy no catalogue lists is dimmed as 16 dims it. X45 and X52, trained
# on 16, took the Coma cluster's compact galaxies, which the catalogue lists
# and the runtime leaves unmarked, for stars. 18: a bank may put a cluster
# of galaxies in a share of its windows (`cut`'s `clusters`,
# `cluster_galaxies`): X65, which sees twice as far as X63, took the Coma
# cluster's crowded core for stars, and of version 15's windows only 5 in
# 8008 held five galaxies or more. A bank cut without clusters is 17's.
# 19: a made galaxy, large ones too, is drawn as far as its light reaches
# and fades out in a circle, as a star does (`galaxy_reach`): 18's ended in
# a square where their stamps did, a bright one's light dropping from 0.8
# to 0.2 times the noise in one step 114 px out, and a field's blur ended
# with the field's own stamp. A bank may also put a share of its windows
# over the clean sky's own crowds of catalogued galaxies (`cut`'s
# `crowded`, `window_corners`); a bank cut without is 19's all the same.
# And it may fit a share of its composites from a shorter list than all
# their sources (`cut`'s `short_lists`, `list_depth`); a bank cut without is
# 19's all the same too.
BANK_VERSION = 19
# Every composite lists all the sources it holds, as a catalogue deeper than
# its stack would: X74, trained so, takes out little of a star its list
# lacks, and the runtime is often given less, the standard Gaia DR4 bundle
# (to G 13), a Tycho-2 catalogue, or an image with no plate solution, whose
# stars are its detector's alone (2026-12-15). So a share of a bank's
# composites (`cut`'s `short_lists`) is fitted from a shorter list:
# `SHORT_UNSOLVED` of them list nothing and know no catalogued galaxy, as an
# image with no solution; the rest list their sources (stars and galaxies'
# alike, on the stack's catalogue's G scale) to a magnitude drawn evenly in
# `SHORT_DEPTH`. Drawn apart from the composite (`SHORT_STREAM`), so the
# composites are those of a bank cut without, but for the draws that would
# have been a comet stack's.
SHORT_UNSOLVED = 0.25
SHORT_DEPTH = (11.0, 16.0)
SHORT_STREAM = 1
# The fit takes no halo about a star where the made galaxies' light is over
# this many times the noise, nor within a catalogue galaxy's ellipse: as the
# runtime knows the catalogue's galaxies (`starless_sky.clean_sky`'s
# `halo_free`).
HALO_FREE_GALAXY = 1.0
# A bank's planes, a window each: the composite; its starless truth; the
# catalogue fit's starless estimate and its stars' model; the noise map a
# network reads, made from the input alone (`image_sigma`); where the loss
# may look (finite, and outside the clean sky's mask); the stars' places; and
# of the stars' light, noise-free, what their halos and rings hold and what
# their diffraction spikes do (a pupil's PSF less the same optics' without
# vanes or hexagon; 0 for a stack's own field, of refractors and SCTs with no
# spider), so that halos can be kept in part and spikes given a layer of
# their own: the stars layer less these is the stars' cores and wings. Then
# the made galaxies' light, noise-free, which the starless truth holds, and
# where the clean sky's own catalogue galaxies lie (1 inside an ellipse).
PLANES = ("input", "starless", "fit_starless", "fit_model", "noise", "valid", "points", "halos", "spikes",
          "galaxies", "galaxy_mask")
# Planes kept as bytes.
MASKS = ("valid", "galaxy_mask")
# A window is kept where at least this share of it is valid.
VALID_SHARE = 0.8
# Stacks are cut this many times the workers ahead of the one being stored,
# so one large stack does not leave the other workers idle.
AHEAD = 8

# A composite holds between these shares of the stars the clean-sky pass
# took out of its stack.
DENSITY = (0.5, 1.5)
# A made star's peak, before clipping, is at most this many times the clip
# level where its stack clips (a saturated star's core runs past it), and
# where it does not, at most the stack's own brightest pixel. Some stacks
# that do not clip list stars of magnitude -5 to -7 against a median of 17,
# measured from their wings: drawn as they are, such a star peaked at 10^8
# times the noise, where the stack itself reaches 10^4, and the fit's hole
# under it threw a training run (2026-11-29).
PEAK_OVER_CLIP = 100.0
# A comet stack holds the comet still and lets the stars trail: each frame
# is moved by the comet's motion since the reference frame, and a rejection
# takes out most of each star's trail, leaving dashes where a star covers the
# same pixels in many frames and faint streaks where it is faint. Of a plain
# bank's draws (never a sharpened bank's), `TRAILED_SHARE` are made so, a
# window at a time (`trailed_window`): `TRAILED_FRAMES` frames in
# `TRAILED_BLOCKS` runs with gaps between them (other filters' turns), the
# comet moving `TRAILED_LENGTH` px over the whole stack (evenly in the
# logarithm) in a direction drawn evenly, the reference a frame drawn from
# them; each frame's stars with the stack's noise times the square root of
# the frame count, rejected per pixel beyond `TRAILED_KAPPA` times the
# frames' robust spread about their median. No galaxies, halos or rings are
# made in such a window (a comet may be, below), and nothing is fitted: the runtime fits no PSF to
# dashes. Each star is marked along its whole track, as the runtime knows
# it from the stack's path.
TRAILED_SHARE = 0.15
TRAILED_FRAMES = (20, 60)
TRAILED_BLOCKS = (1, 4)
TRAILED_LENGTH = (10.0, 400.0)
TRAILED_KAPPA = (2.5, 3.5)
# Of those windows, `TRAILED_HEAD_SHARE` hold the comet itself, still in every
# frame and so in the starless truth (`comet_light`): a coma falling as
# 1/√(r² + r₀²) and on past `HEAD_REACH` exponentially, its peak `HEAD_PEAK`
# times the noise (evenly in the logarithm); a nucleus, a PSF-wide Gaussian of
# up to `NUCLEUS_SHARE` of the coma's peak, which no catalogue lists and no
# track marks; and a tail from the head in a direction of its own, opening as
# it goes and fading over `TAIL_LENGTH` px, its base `TAIL_SHARE` of the
# coma's peak. Its middle lies anywhere over the window or a fifth of a
# window past its edges. The comet's own shot noise is in the image and the
# truth alike, as the window's sky noise is.
TRAILED_HEAD_SHARE = 0.5
HEAD_PEAK = (5.0, 2000.0)
HEAD_CORE = (1.0, 10.0)
HEAD_REACH = (15.0, 300.0)
NUCLEUS_SHARE = 1.5
TAIL_SHARE = (0.02, 0.4)
TAIL_LENGTH = (30.0, 800.0)
TAIL_OPENING = (0.03, 0.3)
# The share of composites whose stars are a pupil's, with spikes, rather
# than the stack's own PSF field.
PUPIL_SHARE = 0.5
# A pupil composite's vanes, as `starless_stars.Pupil.vanes` counts them
# (radial bars: 4 is two crossed vanes), and how often each is drawn.
VANES = (0, 2, 3, 4)
# A star's stamp reaches as far as its light stays above `FADE` of the
# noise (`Telescope.reach`), and fades out in a circle from there to
# `FADE_BAND` times as far, so no star ends in a square edge however bright;
# it reaches `CORE_REACH` star widths at least and is at most `WIDE_STAMP`
# px across.
FADE = 0.05
FADE_BAND = 1.33
CORE_REACH = 2.0
WIDE_STAMP = 255
# A field's stamps end a few star widths out, their edges noisy: past
# `FIELD_TRUSTED` of a stamp's half side it gives way to a Moffat wing
# (`winged`), its β drawn from `WING_BETA` for each composite and its level
# matched to the stamp's light there, which runs on as far as the star's
# light reaches.
FIELD_TRUSTED = 0.6
WING_BETA = (1.8, 3.0)
# The brightest share of stars carry halos: wings holding between these
# shares of their light, drawn evenly in their logarithm, wide `HALO_WIDTH`
# star widths, and a reflection ring for `RING_SHARE` of them. Bright stars
# on our stacks leave 1 to 2.5% of their light past 20 px (2026-11-26), so
# halos are drawn from a half percent up, the faint ones as common as the
# strong.
HALO_STARS = 0.005
HALO_LIGHT = (0.005, 0.15)
HALO_WIDTH = (3.0, 8.0)
# A halo's tail falls as a Moffat of `HALO_BETA`: real ones fall as r^-2 to
# r^-2.5 past a few star widths (β 1 to 1.25). Its stamp reaches as far as
# its light stays over `HALO_FADE` of the noise, `HALO_REACH` px at most: on
# a 254-frame stack of 2.1 px stars, a G 4 star's halo stands 45 times the
# noise at 20 px, 10 at 36 and 2 to 3 at 60 to 80 px (2026-11-29). Stamps of
# 6 × 8 star widths ended such halos at 50 px, and runs left a bright ring
# there and a dark disc inside it.
HALO_BETA = (1.1, 2.0)
HALO_FADE = 0.05
HALO_REACH = 511
RING_SHARE = 0.3
# The built-in sharpening of a sharpened draw (`deconvolving`): the stars'
# width brought down to between these shares of their own, by a Gaussian
# deconvolution that raises no frequency more than between these gains.
DECONVOLVE_RATIO = (0.5, 0.85)
DECONVOLVE_GAIN = (2.0, 8.0)
RING_LIGHT = (0.002, 0.02)
RING_RADIUS = (6.0, 20.0)
# Made galaxies: so many a million pixels, drawn evenly in the logarithm;
# a disc of half-light radius `GALAXY_DISC` star widths (evenly in the
# logarithm, the smallest under a star's width), a bulge `GALAXY_BULGE` of
# the disc's, holding any share of the light; the disc's axis ratio
# `GALAXY_RATIO`, the bulge's `GALAXY_BULGE_RATIO`. `GALAXY_THIN` of them
# are thin discs seen edge-on, of axis ratio `GALAXY_THIN_RATIO` (evenly in
# the logarithm) and a bulge of at most `GALAXY_THIN_BULGE` of the light,
# as a thin edge-on disc's is small; magnitudes drawn from
# the stack's stars' and `GALAXY_FAINTER` fainter. `GALAXY_LISTED` of them
# carry a catalogue source at their middle, `GALAXY_CORE` magnitudes fainter
# than the galaxy, fitted as a star and marked on the points plane;
# `GALAXY_MORE_SHARE` of those carry `GALAXY_MORE` more, `GALAXY_MORE_SPREAD`
# star widths from the middle and `GALAXY_MORE_FAINTER` magnitudes fainter
# than its source. A
# galaxy's stamp reaches `GALAXY_REACH` disc radii, and the telescope's
# blur `GALAXY_BLUR` star widths, and is sampled `starless_stars
# .OVERSAMPLE` times finer where its disc is under `GALAXY_FINE` px across
# its minor axis's half-light radius.
GALAXY_DENSITY = (5.0, 60.0)
GALAXY_DISC = (0.25, 6.0)
GALAXY_BULGE = (0.1, 0.5)
GALAXY_RATIO = (0.15, 1.0)
GALAXY_THIN = 0.25
GALAXY_THIN_RATIO = (0.05, 0.2)
GALAXY_THIN_BULGE = 0.3
GALAXY_BULGE_RATIO = (0.6, 1.0)
GALAXY_FAINTER = (0.0, 2.0)
GALAXY_LISTED = 0.3
GALAXY_CORE = (0.5, 2.0)
GALAXY_MORE_SHARE = 0.0
GALAXY_MORE = (1, 2)
GALAXY_MORE_SPREAD = (0.3, 1.5)
GALAXY_MORE_FAINTER = (0.0, 3.0)
# A made galaxy's stamp reaches `GALAXY_REACH` of its disc's half-light
# radii and `GALAXY_BLUR` star widths past them, and further where its
# light, blurred, reaches further: as far past `GALAXY_MIDDLE` of its
# half-light radii as a star of its light stays over `FADE` of the noise
# (`galaxy_reach`). It fades out in a circle from there to `FADE_BAND`
# times as far, as a star's does.
GALAXY_REACH = 6.0
GALAXY_BLUR = 3.0
GALAXY_MIDDLE = 2.0
GALAXY_FINE = 2.0
# A made galaxy no catalogue lists whose peak is at least
# `GALAXY_POINT_SHARE` of a star's of the same light (as sharp as a star,
# near enough) peaks at most `GALAXY_POINT_PEAK` times the noise: the fit
# marks it as a star, and a bright marked point the truth keeps teaches a
# network to keep stars.
GALAXY_POINT_SHARE = 0.5
GALAXY_POINT_PEAK = 50.0
# The object catalogue lists `GALAXY_CATALOGUED` of the made galaxies, large
# ones too, and `GALAXY_CATALOGUED_SHARP` of those as sharp as a star (as
# on the Coma cluster's stack, where of the bright sources 1.1 to 1.41
# times the stars' FWHM that are galaxies, 63 lie in a catalogued galaxy and
# 46 in none, and of those 1.41 to 2 times, 147 and 13), each as an
# ellipse at the galaxy's angle reaching `GALAXY_CATALOGUE_REACH` times its
# disc's half-light radius along each axis with the blur's FWHM added in
# quadrature (`catalogue_ellipse`; at least `starless_sky.GALAXY_LEAST`), as
# a catalogue gives a compact galaxy the size it shows: IC 4021, 8 px on a
# stack whose stars are 3.1 px across. The fit takes them as the
# runtime takes the catalogue's galaxies (`starless_sky.runtime_stars`): a
# source near the middle of one, or fitted poorly as a star, is the
# galaxy's, and the detector's stars within one are not stars. So a
# catalogued galaxy is left unmarked however sharp and bright it is. Which
# galaxies are listed is drawn from their places (`catalogued_draw`), not
# from the composite's stream, so a bank's draws are those it had before.
GALAXY_CATALOGUED = 0.9
GALAXY_CATALOGUED_SHARP = 0.6
GALAXY_CATALOGUE_REACH = 2.0
# A made galaxy the fit takes out as it would a star, with no light left
# about it, is one nothing tells from a star (`star_like_galaxies`): the fit
# takes at least `STAR_LIKE_TAKEN` of its light over the noise, and its
# estimate lies over the sky by under `STAR_LIKE_LEFT` of it, and under the
# sky by as little: each counted alone, so that a hole dug in a wide
# galaxy's middle does not hide the light left about it. `STAR_LIKE_VALID` of it must be where the loss
# looks. The Coma cluster's galaxies no catalogue lists all leave more. Its
# light is followed out to `STAR_LIKE_FAINT` times the noise, at most
# `STAR_LIKE_REACH` px past where it tops it.
STAR_LIKE_TAKEN = 0.5
STAR_LIKE_LEFT = 0.15
STAR_LIKE_VALID = 0.9
STAR_LIKE_FAINT = 0.05
STAR_LIKE_REACH = 16
# A made galaxy no larger than the window's stars, peaking over
# `STAR_LIKE_SHOWN` times the noise, is one too, whether the fit takes it or
# not: a catalogued one is left unmarked, and a bank that keeps it teaches
# that a bright star missing from the list is a galaxy (version 18's
# clusters held about six a window over twenty times the noise, banks 15
# and 13s about a tenth). Under `STAR_LIKE_LEFT` of its light over the
# noise lies past a star of its peak, centred on its brightest pixel and
# grown `STAR_LIKE_WIDE` times each way: the stars' profile is the fit's
# model's, the median of at least `STAR_LIKE_STARS` stars peaking over
# `STAR_LIKE_BRIGHT` times the noise, out to `STAR_LIKE_PROFILE` px. Fainter
# galaxies stay as they were, so that faint compact ones, as many of the
# Coma cluster's, are not taught away.
#
# A bank that moves these with the stars teaches the opposite fault: in the
# crowds about half of the made galaxies over 30 times the noise are this
# small, none of the Coma cluster's catalogued ones are, and run X67 took
# Coma's compact ellipticals out whole. So `relabelled` can leave their
# truth alone and take them out of the loss instead (`UNSURE`): a network
# is then taught neither way about them, and learns stars and galaxies
# from those that can be told apart.
#
# Run X68, trained so, kept Coma's galaxies better than any run before it,
# but left a quarter to a half of a bright star's core that X63 took: in the
# crowds most of the bright made galaxies that stay lie just past the cut,
# compact with a little more wing than a star, as a bright star's is (of
# those over 100 times the noise 54% have under 15% of their light past the
# grown star, 74% under 42%; the Coma cluster's least has 42%). So the cut,
# the share of light past it, can be raised for the size test alone
# (`relabelled`'s `past`, `STAR_LIKE_LEFT` by default).
UNSURE = ("stars", "ignore")
STAR_LIKE_WIDE = 1.3
STAR_LIKE_SHOWN = 10.0
STAR_LIKE_BRIGHT = 20.0
STAR_LIKE_STARS = 3
STAR_LIKE_PROFILE = 48
# A made galaxy that is no star as a whole may still hold a core nothing
# tells from one: a catalogue source at its middle (`GALAXY_LISTED`), or a
# star the detector finds there, that the fit takes as a star and that
# fits as one, on the galaxy's disc. The truth gives the fit's light back
# as the galaxy's, so a network learns that a bright point the fit takes,
# on a round glow, is a galaxy's nucleus, and keeps a real star on a
# nebula's glow (NGC 6820 Hα's, a Gaia star of magnitude 12.6 that the fit
# takes with a star's χ²). In version 19's crowd banks about half the
# fitted points the truth gives back fit so (`star_like_cores`): over
# `CORE_BRIGHT` times the noise, where the galaxy holds at least
# `CORE_GIVEN` of the fit's peak, in no catalogued galaxy (whose sources
# the fit leaves, at runtime as here), where what the fit leaves of the
# galaxy (its light less the fit's model) is its disc: within `CORE_WITHIN`
# of the stars' FWHM of the peak it differs from the disc's level (its
# median `CORE_WITHIN` to `CORE_RING` FWHM out) by under `CORE_MISFIT` of
# what the fit takes there, and the level is at least `CORE_DISC` times the
# noise. A wider bulge leaves its excess about the peak, and stays the
# galaxy's, given back. `relabelled` can take the star-like share of those
# out with the stars (`cores`): the fit's star, as the fit has it about its
# peak and no wider than `CORE_LEEWAY` times the star as the window's stars
# have it a pixel further in (`star_profile`, scaled to the fit's peak; its
# rings, by whole pixels, fall short of a star near its peak, and the fit's
# peak sits up to half a pixel off), so that no neighbour's fitted light
# goes, nor more of a core the fit splits into several, and fading to
# nothing over `CORE_FADE` FWHM past the ring; scaled down to the most
# that leaves what is left of the galaxy over its disc (a plane through its
# light on the ring) peaked where the galaxy is, within a pixel of the
# fit's, and, where the star is over `CORE_FLOOR` of its peak, not under the
# disc. A fit that takes all a compact galaxy's middle, a little wider than
# the stars, so leaves no hole, and a core on a wider part goes without it.
# Less than `CORE_SHARE` of the fit's peak, as where the fit sits off the
# galaxy's peak, is no star, nor surely the galaxy's: the core stays the
# galaxy's, and with `unsure` "ignore" leaves the loss.
CORE_BRIGHT = 20.0
CORE_GIVEN = 0.5
CORE_WITHIN = 1.5
CORE_RING = 2.5
CORE_MISFIT = 0.35
CORE_DISC = 0.5
CORE_LEEWAY = 1.5
CORE_FADE = 1.0
CORE_FLOOR = 0.1
CORE_SHARE = 0.5
# Large galaxies, as a near one fills a window and its bulge looks like a
# bright star with a halo: `LARGE_SHARE` of the windows hold one, centred
# within the window's middle `LARGE_MIDDLE` of its side, its disc of
# half-light radius `LARGE_DISC` px and axis ratio `LARGE_RATIO`, its bulge
# `LARGE_BULGE` star widths (at most half the disc's) of axis ratio
# `GALAXY_BULGE_RATIO`, and `LARGE_ARMED` of them wound into two arms of
# `LARGE_ARMS` of the disc's light, pitched `LARGE_PITCH` degrees
# (`starless_stars.large_galaxy_parts`). The disc's middle is `LARGE_LIGHT`
# times the noise, and the bulge's, blurred, `LARGE_BULGE_PEAK` times the
# disc's (each evenly in the logarithm): up to a bright star's peak, and
# past where the stack clips. `GALAXY_LISTED` of them carry a catalogue
# source at their middle, the light of its blurred galaxy within a star's
# width of it times `LARGE_CORE`. Its stamp reaches `LARGE_REACH` disc
# radii, and at most `LARGE_STAMP` px across.
LARGE_SHARE = 0.2
LARGE_MIDDLE = 0.75
LARGE_DISC = (15.0, 150.0)
LARGE_RATIO = (0.3, 1.0)
LARGE_BULGE = (1.0, 12.0)
LARGE_ARMED = 0.6
LARGE_ARMS = (0.2, 0.8)
LARGE_PITCH = (10.0, 30.0)
LARGE_LIGHT = (2.0, 300.0)
LARGE_BULGE_PEAK = (1.0, 100.0)
LARGE_CORE = (0.5, 1.5)
LARGE_REACH = 5.0
LARGE_STAMP = 2047
# Real crowds of galaxies: a bank may put a share of its windows (`cut`'s
# `crowded`) where the clean sky's own catalogue holds the middles of
# `CROWD_LEAST` galaxies or more in one window, the more the likelier
# (`window_corners`). Of 654 clean skies, 7 hold a 448 px window of 10 or
# more: the Coma cluster's test stack and six of the Hercules cluster's,
# over whose crowd version 15 drew 5 windows in 8008.
CROWD_LEAST = 5
# Clusters of galaxies, as Coma's core packs dozens of compact galaxies,
# most of them catalogued and unmarked, into a window's width: in the share
# of a bank's windows it asks for (`cluster_places`), one, centred within
# the window's middle `CLUSTER_MIDDLE` of its side. `CLUSTER_MEMBERS`
# galaxies (evenly in the logarithm) about a core of `CLUSTER_CORE` px
# (evenly in the logarithm), their surface density falling as (1 + (r /
# core)²)⁻¹ out to `CLUSTER_REACH` core radii, at most `CLUSTER_MOST` px. Each
# is compact, a disc of `CLUSTER_DISC` star widths (evenly in the
# logarithm), and `CLUSTER_EARLY` of them early types, mostly bulge
# (`CLUSTER_EARLY_BULGE` of the light, of `CLUSTER_EARLY_SIZE` of the disc's
# radius) and round (`CLUSTER_EARLY_RATIO`); the rest are drawn as the
# made galaxies are. Each peaks, blurred, at `CLUSTER_PEAK` times the noise
# (evenly in the logarithm), so most stand well over it, as Coma's do: given
# the light of the stack's brightest 30% of stars, a trial window's cluster
# held only 4 galaxies over ten times the noise, the stars' light being so
# far from it on many stacks. They are catalogued, listed and dimmed as the
# made galaxies are (`placed_galaxy`).
CLUSTER_MIDDLE = 0.5
CLUSTER_MEMBERS = (12.0, 80.0)
CLUSTER_CORE = (25.0, 150.0)
CLUSTER_REACH = 4.0
CLUSTER_MOST = 400.0
CLUSTER_DISC = (0.4, 4.0)
CLUSTER_EARLY = 0.7
CLUSTER_EARLY_BULGE = (0.6, 1.0)
CLUSTER_EARLY_SIZE = (0.3, 1.0)
CLUSTER_EARLY_RATIO = (0.5, 1.0)
CLUSTER_PEAK = (3.0, 300.0)


def log_uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    """A draw between `bounds`, even in its logarithm."""
    return float(math.exp(rng.uniform(math.log(bounds[0]), math.log(bounds[1]))))


def radii(size: int) -> np.ndarray:
    """Each pixel's distance from a size × size grid's middle."""
    half = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) - half
    return np.hypot(xx, yy)


def rounded(stamp: np.ndarray, inner: float = 1.0 / FADE_BAND) -> np.ndarray:
    """`stamp` faded by a raised cosine from `inner` of its half side to
    nothing at its half side, so that it ends in a circle."""
    half = (stamp.shape[0] - 1) / 2.0
    if half <= 0:
        return stamp
    t = np.clip((radii(stamp.shape[0]) / half - inner) / (1.0 - inner), 0.0, 1.0)
    return stamp * (0.5 * (1.0 + np.cos(np.pi * t)))


def cropped(stamp: np.ndarray, size: int) -> np.ndarray:
    """The middle size × size of `stamp` (both odd), padded with zeros where
    `stamp` is smaller."""
    full = stamp.shape[0]
    if size == full:
        return stamp
    if size < full:
        start = (full - size) // 2
        return stamp[start:start + size, start:start + size]
    out = np.zeros((size, size), dtype=stamp.dtype)
    start = (size - full) // 2
    out[start:start + full, start:start + full] = stamp
    return out


def outer_light(stamp: np.ndarray) -> np.ndarray:
    """For each whole radius R from a stamp's middle, the most light (by
    size) of any of its pixels R px out or further."""
    ring = np.floor(radii(stamp.shape[0])).astype(int)
    most = np.zeros(ring.max() + 1)
    np.maximum.at(most, ring.ravel(), np.abs(stamp).ravel())
    return np.maximum.accumulate(most[::-1])[::-1]


def winged(source: np.ndarray, size: int, fwhm: float, beta: float) -> np.ndarray:
    """A field's stamp on a size × size grid, carried on by a Moffat wing of
    `fwhm` and `beta`: the stamp to `FIELD_TRUSTED` of its half side, the
    wing from nine tenths of it, blended between, the wing's level matched
    to the stamp's mean light in a ring where the blend starts (none where
    that is not above zero)."""
    half = source.shape[0] // 2
    placed = cropped(np.asarray(source, dtype=np.float64), size)
    distance = radii(size)
    start, end = FIELD_TRUSTED * half, 0.9 * half
    alpha = fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    moffat = (1.0 + (distance / alpha) ** 2) ** -beta
    ring = np.abs(distance - start) <= 1.0
    level = max(0.0, float(placed[ring].mean())) / float(moffat[ring].mean()) if ring.any() else 0.0
    t = np.clip((distance - start) / (end - start), 0.0, 1.0)
    keep = 0.5 * (1.0 + np.cos(np.pi * t))
    return keep * placed + (1.0 - keep) * level * moffat


@dataclass
class Telescope:
    """The shape every star of a composite takes: the stack's own field
    (`field`), carried on by a wing of `wing_beta`, or a pupil's PSF
    (`stamp`, `WIDE_STAMP` across), at the stack's star width `fwhm`."""

    field: Any | None = None
    stamp: np.ndarray | None = None
    description: str = ""
    fwhm: float = 3.0
    wing_beta: float = 2.5
    # A pupil's PSF without its vanes or hexagon, where it has them: the
    # stamp less this is the spikes.
    plain: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.field is None:
            envelope = np.asarray(self.stamp, dtype=np.float64)
        else:
            stamps = getattr(self.field, "arrays", {}).get("stamps")
            # The most light any of the field's stamps holds, carried on: a
            # star's reach is judged by the widest of them.
            envelope = winged(np.abs(np.asarray(stamps, dtype=np.float64)).max(axis=(0, 1)) if stamps is not None
                              else np.asarray(self.field.stamp_at(0.0, 0.0), dtype=np.float64),
                              WIDE_STAMP, self.fwhm, self.wing_beta)
        self.outer = outer_light(envelope)

    def reach(self, flux: float, floor: float) -> float:
        """How far out, in px, a star of `flux` stays above `FADE` × `floor`
        (the noise): `CORE_REACH` star widths at least."""
        above = np.nonzero(flux * self.outer >= FADE * floor)[0]
        found = float(above[-1] + 1) if above.size else 0.0
        return max(found, CORE_REACH * self.fwhm)

    def stamp_for(self, x: float, y: float, flux: float, floor: float) -> np.ndarray:
        """The stamp a star of `flux` at (x, y) is drawn on over the noise
        `floor`: as far as it reaches and `FADE_BAND` times on, faded out in
        a circle (`rounded`), its light per unit of `flux`."""
        return self.stamps_for(x, y, flux, floor)[0]

    def stamps_for(self, x: float, y: float, flux: float, floor: float) -> tuple[np.ndarray, np.ndarray | None]:
        """`stamp_for`'s stamp, and its diffraction spikes drawn alike (the
        stamp less `plain`), None where the telescope throws none."""
        outer = min(WIDE_STAMP // 2, int(math.ceil(self.reach(flux, floor) * FADE_BAND)))
        size = 2 * outer + 1
        if self.field is None:
            source = np.asarray(self.stamp, dtype=np.float64)
        else:
            source = np.asarray(self.field.stamp_at(x, y), dtype=np.float64)
            if outer > FIELD_TRUSTED * (source.shape[0] // 2):
                source = winged(source, size, self.fwhm, self.wing_beta)
        drawn = rounded(cropped(source, size))
        if self.plain is None:
            return drawn, None
        return drawn, rounded(cropped(source - np.asarray(self.plain, dtype=np.float64), size))


def magnitude_light(table: np.ndarray) -> tuple[float, float] | None:
    """The instrumental magnitude as `slope` × magnitude + `zero`, from a
    clean-sky star table's unclipped, kept stars; None with too few."""
    col = {name: index for index, name in enumerate(starless_sky.STAR_COLUMNS)}
    good = (table[:, col["flux"]] > 0) & (table[:, col["clipped"]] == 0) & (table[:, col["reasons"]] == 0) \
        & (table[:, col["flux"]] > starless_sky.SCALE_SNR * table[:, col["flux_error"]])
    if good.sum() < starless_sky.SCALE_STARS:
        return None
    slope, zero = np.polyfit(table[good, col["magnitude"]], -2.5 * np.log10(table[good, col["flux"]]), 1)
    return float(slope), float(zero)


def pupil_telescope(rng: np.random.Generator, fwhm: float) -> Telescope:
    """A telescope of random vanes and obstruction, its stars `fwhm` px wide
    as the stack's are (the seeing blur makes up the width diffraction does
    not)."""
    vanes = int(rng.choice(VANES))
    pupil = stars.Pupil(obstruction=float(rng.uniform(0.15, 0.45)) if vanes or rng.random() < 0.5 else 0.0,
                        vanes=vanes, vane_width=float(rng.uniform(0.006, 0.025)),
                        angle=float(rng.uniform(0.0, 180.0)))
    diffraction = float(rng.uniform(0.5, max(0.6, 0.6 * fwhm)))
    seeing = max(0.8, math.sqrt(max(fwhm**2 - (1.03 * diffraction) ** 2, 0.64)))
    optics = stars.Optics(diffraction_px=diffraction, broad=bool(rng.random() < 0.5), seeing_fwhm=seeing,
                          pupil=pupil)
    stamp = stars.pupil_psf(optics, WIDE_STAMP)
    plain = None
    if pupil.vanes or pupil.hexagon:
        bare = stars.Pupil(obstruction=pupil.obstruction)
        plain = stars.pupil_psf(stars.Optics(diffraction_px=optics.diffraction_px, broad=optics.broad,
                                             seeing_fwhm=optics.seeing_fwhm, seeing_beta=optics.seeing_beta,
                                             pupil=bare), WIDE_STAMP)
    return Telescope(stamp=stamp, fwhm=fwhm, plain=plain,
                     description=f"pupil vanes {vanes} obstruction {pupil.obstruction:.2f} "
                                 f"diffraction {diffraction:.2f} px seeing {seeing:.2f} px")


def blur_for(telescope: Telescope, x: float, y: float, size: int | None = None) -> np.ndarray:
    """The telescope's blur at (x, y) for a galaxy, of unit light: a field's
    stamp there, carried on by the telescope's wing (`winged`) where a
    stamp `size` across reaches past what the field trusts, as a star's is,
    or a pupil's PSF without its vanes (a galaxy's spikes are faint and not
    the spikes' plane's), faded out in a circle as the brightest star's is."""
    if telescope.field is not None:
        source = np.asarray(telescope.field.stamp_at(x, y), dtype=np.float64)
        if size is not None and size // 2 > FIELD_TRUSTED * (source.shape[0] // 2):
            source = winged(source, size, telescope.fwhm, telescope.wing_beta)
    else:
        source = rounded(np.asarray(telescope.plain if telescope.plain is not None else telescope.stamp,
                                    dtype=np.float64))
    source = np.clip(source, 0.0, None)
    return source / source.sum()


def galaxy_reach(telescope: Telescope, flux: float, floor: float | None, own: float, radius: float) -> float:
    """How far out, in px, a made galaxy's light reaches over the noise
    `floor`: its `own` reach, or further, as far past `GALAXY_MIDDLE` of its
    half-light `radius` as a star of its light `flux` stays over `FADE` of
    the noise."""
    if floor is None or floor <= 0.0:
        return own
    return max(own, telescope.reach(flux, floor) + GALAXY_MIDDLE * radius)


def galaxy_half(reach: float, most: int) -> int:
    """A galaxy stamp's half side for its `reach`: `FADE_BAND` times as far,
    to fade out in, at most `most`."""
    return min(most, max(int(math.ceil(reach * FADE_BAND)), 7))


def catalogued_draw(x: float, y: float, share: float) -> bool:
    """Whether the object catalogue lists the made galaxy at (x, y), one in
    `share`: drawn from its place, so that the composite's own stream draws
    what it drew before catalogues were made."""
    return bool(np.random.default_rng([int(x * 1e6), int(y * 1e6), 17]).random() < share)


def catalogue_ellipse(x: float, y: float, disc: float, ratio: float, angle: float,
                      fwhm: float) -> tuple[float, ...]:
    """The object catalogue's ellipse for a made galaxy at (x, y) of disc
    half-light radius `disc` px, axis ratio `ratio` and angle `angle`
    (degrees), seen through a blur `fwhm` px wide, as
    `starless_sky.GALAXY_COLUMNS`: `GALAXY_CATALOGUE_REACH` times the disc's
    radius and the blur's width added in quadrature along each axis."""
    least = starless_sky.GALAXY_LEAST
    return (x, y, max(GALAXY_CATALOGUE_REACH * math.hypot(disc, fwhm), least),
            max(GALAXY_CATALOGUE_REACH * math.hypot(disc * ratio, fwhm), least), angle)


def made_galaxies(shape: tuple[int, int], finite: np.ndarray, magnitudes: np.ndarray, scale: tuple[float, float],
                  telescope: Telescope, rng: np.random.Generator, floor: float | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Galaxies for a composite of `shape` (the module's `GALAXY_*`): their
    light, noise-free, the catalogue sources some carry, as (x, y,
    magnitude, flux), and the object catalogue's ellipses of those it lists
    (`GALAXY_CATALOGUED`, `GALAXY_CATALOGUED_SHARP`,
    `starless_sky.GALAXY_COLUMNS`). Over the noise
    `floor`, a galaxy no catalogue lists as concentrated as a star
    (`GALAXY_POINT_SHARE`) peaks at most `GALAXY_POINT_PEAK` times it,
    dimmed with its sources to that."""
    height, width = shape
    light = np.zeros(shape, dtype=np.float64)
    listed: list[tuple[float, float, float, float]] = []
    ellipses: list[tuple[float, ...]] = []
    if GALAXY_DENSITY[1] <= 0.0 or not len(magnitudes):
        return light, np.zeros((0, 4)), np.zeros((0, len(starless_sky.GALAXY_COLUMNS)))
    fwhm = telescope.fwhm
    count = int(round(height * width / 1e6 * log_uniform(rng, GALAXY_DENSITY)))
    for _ in range(count):
        x, y = rng.uniform(0, width - 1), rng.uniform(0, height - 1)
        magnitude = float(rng.choice(magnitudes)) + rng.uniform(*GALAXY_FAINTER)
        disc = fwhm * log_uniform(rng, GALAXY_DISC)
        bulge = disc * rng.uniform(*GALAXY_BULGE)
        thin = rng.random() < GALAXY_THIN
        ratio = log_uniform(rng, GALAXY_THIN_RATIO) if thin else rng.uniform(*GALAXY_RATIO)
        shares = (rng.uniform(0.0, GALAXY_THIN_BULGE if thin else 1.0), ratio, rng.uniform(*GALAXY_BULGE_RATIO),
                  rng.uniform(0.0, 180.0))
        is_listed = rng.random() < GALAXY_LISTED
        core = magnitude + rng.uniform(*GALAXY_CORE)
        if not finite[int(round(y)), int(round(x))]:
            continue
        placed_galaxy(light, listed, ellipses, (x, y), magnitude, disc, bulge, shares, is_listed, core, scale,
                      telescope, rng, floor)
    return (light, np.array(listed, dtype=np.float64).reshape(-1, 4),
            np.array(ellipses, dtype=np.float64).reshape(-1, len(starless_sky.GALAXY_COLUMNS)))


def placed_galaxy(light: np.ndarray, listed: list[tuple[float, float, float, float]],
                  ellipses: list[tuple[float, ...]], at: tuple[float, float], magnitude: float, disc: float,
                  bulge: float, shares: tuple[float, float, float, float], is_listed: bool, core: float,
                  scale: tuple[float, float], telescope: Telescope, rng: np.random.Generator,
                  floor: float | None, peak: float | None = None) -> None:
    """Put a made galaxy of `magnitude` at `at` into `light`: a disc of
    half-light radius `disc` px and a bulge of `bulge` px, of `shares` (the
    bulge's share of the light, the disc's axis ratio, the bulge's, the
    angle in degrees, as `starless_stars.galaxy_stamp` takes them), blurred
    by the telescope there. Its object catalogue ellipse goes into
    `ellipses` where the catalogue lists it; listed nowhere and as sharp as
    a star, it is dimmed to `GALAXY_POINT_PEAK` times the noise `floor`
    (`made_galaxies`); and with `is_listed`, a catalogue source of magnitude
    `core` at its middle goes into `listed`, with more about it for
    `GALAXY_MORE_SHARE` of them. Given a `peak`, its blurred light peaks
    there instead, its magnitude and its source's moved alike."""
    x, y = at
    slope, zero = scale
    fwhm = telescope.fwhm
    ratio = shares[1]
    oversample = stars.OVERSAMPLE if disc * ratio < GALAXY_FINE else 1
    own = GALAXY_REACH * disc + GALAXY_BLUR * fwhm

    def drawn(half: int) -> tuple[np.ndarray, np.ndarray]:
        size = 2 * half + 1
        blur = blur_for(telescope, x, y, size)
        shape_light = stars.galaxy_stamp(size, disc, bulge, *shares, oversample=oversample)
        light_there = np.clip(stars.convolved(shape_light, cropped(blur, size)), 0.0, None)
        return light_there / light_there.sum(), blur

    half = galaxy_half(own, WIDE_STAMP // 2)
    blurred, blur = drawn(half)
    flux = 10 ** (-0.4 * (slope * magnitude + zero))
    highest = float(blurred.max())
    if peak is not None:
        brighter = peak / (flux * highest)
        flux *= brighter
        core += -2.5 * math.log10(brighter) / slope
    sharp = highest >= GALAXY_POINT_SHARE * float(blur.max())
    if catalogued_draw(x, y, GALAXY_CATALOGUED_SHARP if sharp else GALAXY_CATALOGUED):
        ellipses.append(catalogue_ellipse(x, y, disc, ratio, shares[3], fwhm))
    elif floor is not None and sharp and flux * highest > GALAXY_POINT_PEAK * floor:
        # Listed nowhere, as sharp as a star and brighter than a compact
        # galaxy shows: dimmed, so no bright point the fit marks is kept.
        dimmer = GALAXY_POINT_PEAK * floor / (flux * highest)
        flux *= dimmer
        core += -2.5 * math.log10(dimmer) / slope
    # As far as its light reaches, faded out in a circle: no square edge
    # however bright, its light the same.
    wider = galaxy_half(galaxy_reach(telescope, flux, floor, own, disc), WIDE_STAMP // 2)
    if wider > half:
        blurred, _ = drawn(wider)
    add_star(light, rounded(blurred), x, y, flux)
    if is_listed:
        listed.append((x, y, core, 10 ** (-0.4 * (slope * core + zero))))
        if rng.random() < GALAXY_MORE_SHARE:
            for _ in range(int(rng.integers(GALAXY_MORE[0], GALAXY_MORE[1] + 1))):
                reach, angle = fwhm * rng.uniform(*GALAXY_MORE_SPREAD), rng.uniform(0.0, 2.0 * math.pi)
                more = core + rng.uniform(*GALAXY_MORE_FAINTER)
                listed.append((x + reach * math.cos(angle), y + reach * math.sin(angle), more,
                               10 ** (-0.4 * (slope * more + zero))))


def cluster_places(corners: list[tuple[int, int]], side: int, finite: np.ndarray, share: float,
                   rng: np.random.Generator) -> list[tuple[float, float]]:
    """Where a composite's clusters of galaxies go: in `share` of its
    windows (top left `corners`, `side` across), one each, within the
    window's middle `CLUSTER_MIDDLE`, where the sky is finite."""
    margin = side * (1.0 - CLUSTER_MIDDLE) / 2.0
    places = []
    for top, left in corners:
        if rng.random() >= share:
            continue
        x, y = left + rng.uniform(margin, side - margin), top + rng.uniform(margin, side - margin)
        if finite[int(round(y)), int(round(x))]:
            places.append((x, y))
    return places


def cluster_galaxies(shape: tuple[int, int], centres: list[tuple[float, float]], finite: np.ndarray,
                     magnitudes: np.ndarray, scale: tuple[float, float], telescope: Telescope,
                     rng: np.random.Generator, floor: float
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """A cluster of galaxies about each of `centres` (the module's
    `CLUSTER_*`) for a composite of `shape` whose noise is `floor`, of the
    stack's stars' `magnitudes`: their light, noise-free, the catalogue sources some carry,
    as (x, y, magnitude, flux), the object catalogue's ellipses of those it
    lists (as `made_galaxies`'), and each cluster's middle, the members put
    and its core's radius."""
    light = np.zeros(shape, dtype=np.float64)
    listed: list[tuple[float, float, float, float]] = []
    ellipses: list[tuple[float, ...]] = []
    clusters: list[dict[str, Any]] = []
    height, width = shape
    fwhm = telescope.fwhm
    for middle_x, middle_y in centres if len(magnitudes) else ():
        members = int(round(log_uniform(rng, CLUSTER_MEMBERS)))
        core_radius = log_uniform(rng, CLUSTER_CORE)
        # Within r of the middle lies ln(1 + (r / core)²) of the members,
        # up to the cluster's edge.
        spread = math.log1p((min(CLUSTER_REACH * core_radius, CLUSTER_MOST) / core_radius) ** 2)
        put = 0
        for _ in range(members):
            reach = core_radius * math.sqrt(math.expm1(rng.uniform(0.0, spread)))
            angle = rng.uniform(0.0, 2.0 * math.pi)
            x, y = middle_x + reach * math.cos(angle), middle_y + reach * math.sin(angle)
            magnitude = float(np.median(magnitudes))
            peak = log_uniform(rng, CLUSTER_PEAK) * floor
            disc = fwhm * log_uniform(rng, CLUSTER_DISC)
            if rng.random() < CLUSTER_EARLY:
                bulge = disc * rng.uniform(*CLUSTER_EARLY_SIZE)
                shares = (rng.uniform(*CLUSTER_EARLY_BULGE), rng.uniform(*CLUSTER_EARLY_RATIO),
                          rng.uniform(*CLUSTER_EARLY_RATIO), rng.uniform(0.0, 180.0))
            else:
                bulge = disc * rng.uniform(*GALAXY_BULGE)
                thin = rng.random() < GALAXY_THIN
                ratio = log_uniform(rng, GALAXY_THIN_RATIO) if thin else rng.uniform(*GALAXY_RATIO)
                shares = (rng.uniform(0.0, GALAXY_THIN_BULGE if thin else 1.0), ratio,
                          rng.uniform(*GALAXY_BULGE_RATIO), rng.uniform(0.0, 180.0))
            is_listed = rng.random() < GALAXY_LISTED
            core = magnitude + rng.uniform(*GALAXY_CORE)
            row, column = int(round(y)), int(round(x))
            if not (0 <= row < height and 0 <= column < width and finite[row, column]):
                continue
            placed_galaxy(light, listed, ellipses, (x, y), magnitude, disc, bulge, shares, is_listed, core, scale,
                          telescope, rng, floor, peak)
            put += 1
        clusters.append({"x": round(middle_x, 1), "y": round(middle_y, 1), "members": put,
                         "core": round(core_radius, 1)})
    return (light, np.array(listed, dtype=np.float64).reshape(-1, 4),
            np.array(ellipses, dtype=np.float64).reshape(-1, len(starless_sky.GALAXY_COLUMNS)), clusters)


def large_galaxies(shape: tuple[int, int], places: list[tuple[float, float]], scale: tuple[float, float],
                   telescope: Telescope, floor: float, rng: np.random.Generator,
                   most: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A large galaxy at each of `places` (the module's `LARGE_*`) for a
    composite of `shape` whose noise is `floor`, its disc's and bulge's
    peaks at most `most`: their light, noise-free, the catalogue sources
    some carry, as (x, y, magnitude, flux), and the object catalogue's
    ellipses of those it lists (`GALAXY_CATALOGUED`)."""
    light = np.zeros(shape, dtype=np.float64)
    listed: list[tuple[float, float, float, float]] = []
    ellipses: list[tuple[float, ...]] = []
    slope, zero = scale
    fwhm = telescope.fwhm
    for x, y in places:
        disc = log_uniform(rng, LARGE_DISC)
        bulge = min(fwhm * log_uniform(rng, LARGE_BULGE), 0.5 * disc)
        ratio, bulge_ratio = rng.uniform(*LARGE_RATIO), rng.uniform(*GALAXY_BULGE_RATIO)
        armed = rng.random() < LARGE_ARMED
        arms = rng.uniform(*LARGE_ARMS) if armed else 0.0
        pitch, phase, angle = rng.uniform(*LARGE_PITCH), rng.uniform(0.0, 2.0 * math.pi), rng.uniform(0.0, 180.0)
        middle = log_uniform(rng, LARGE_LIGHT) * floor
        peak = log_uniform(rng, LARGE_BULGE_PEAK) * middle
        if most:
            middle, peak = min(middle, most), min(peak, most)
        is_listed = rng.random() < GALAXY_LISTED
        core = rng.uniform(*LARGE_CORE)
        own = LARGE_REACH * disc + GALAXY_BLUR * fwhm

        def drawn(half: int) -> tuple[np.ndarray, float]:
            size = 2 * half + 1
            blur = cropped(blur_for(telescope, x, y, size), size)
            disc_light, bulge_light = stars.large_galaxy_parts(size, disc, bulge, ratio, bulge_ratio, angle, arms,
                                                               pitch, phase)
            disc_light = rounded(disc_light, inner=0.8)
            # The disc's middle before the blur (its arms fade in toward it).
            disc_flux = middle / float(disc_light[half, half])
            bulge_blurred = np.clip(stars.convolved(bulge_light, blur), 0.0, None)
            bulge_flux = peak / float(bulge_blurred.max())
            return (disc_flux * np.clip(stars.convolved(disc_light, blur), 0.0, None)
                    + bulge_flux * bulge_blurred), bulge_flux

        half = galaxy_half(own, LARGE_STAMP // 2)
        blurred, bulge_flux = drawn(half)
        # Its bright bulge's light reaches as far as a star's would.
        wider = galaxy_half(galaxy_reach(telescope, bulge_flux, floor, own, bulge), LARGE_STAMP // 2)
        if wider > half:
            half = wider
            blurred, _ = drawn(half)
        size = 2 * half + 1
        blurred = rounded(blurred)
        flux = float(blurred.sum())
        add_star(light, blurred / flux, x, y, flux)
        if catalogued_draw(x, y, GALAXY_CATALOGUED):
            ellipses.append(catalogue_ellipse(x, y, disc, ratio, angle, fwhm))
        if is_listed:
            within = blurred[radii(size) <= fwhm].sum() * core
            magnitude = (-2.5 * math.log10(within) - zero) / slope
            listed.append((x, y, magnitude, within))
    return (light, np.array(listed, dtype=np.float64).reshape(-1, 4),
            np.array(ellipses, dtype=np.float64).reshape(-1, len(starless_sky.GALAXY_COLUMNS)))


def large_places(corners: list[tuple[int, int]], side: int, finite: np.ndarray,
                 rng: np.random.Generator) -> list[tuple[float, float]]:
    """Where a composite's large galaxies go: in `LARGE_SHARE` of its
    windows (top left `corners`, `side` across), one each, within the
    window's middle `LARGE_MIDDLE`, where the sky is finite."""
    margin = side * (1.0 - LARGE_MIDDLE) / 2.0
    places = []
    for top, left in corners:
        if rng.random() >= LARGE_SHARE:
            continue
        x, y = left + rng.uniform(margin, side - margin), top + rng.uniform(margin, side - margin)
        if finite[int(round(y)), int(round(x))]:
            places.append((x, y))
    return places


def halo_reach(light: float, fwhm: float, beta: float, floor: float) -> float:
    """How far a halo of `light`, a Moffat profile of `fwhm` and `beta` (over
    1), stays over `HALO_FADE` of the noise `floor`: `HALO_REACH` px at most,
    and two of its widths at least."""
    alpha = fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    middle = light * (beta - 1.0) / (math.pi * alpha**2)
    over = middle / (HALO_FADE * floor) if floor > 0 else math.inf
    reach = alpha * math.sqrt(over ** (1.0 / beta) - 1.0) if over > 1.0 else 0.0
    return float(min(max(reach, 2.0 * fwhm), HALO_REACH))


Sharpening = Callable[[np.ndarray], np.ndarray]


def deconvolving(rng: np.random.Generator, fwhm: float) -> tuple[Sharpening, dict[str, Any]]:
    """A linear sharpening of stars `fwhm` px wide, drawn: a Gaussian
    deconvolution that brings them down to `DECONVOLVE_RATIO` of their width,
    no frequency raised by more than `DECONVOLVE_GAIN`, the image's level
    kept. Where the image is not finite it stays so, and its median stands in
    for it meanwhile. Answers the sharpening and what it is."""
    ratio, gain = float(rng.uniform(*DECONVOLVE_RATIO)), float(rng.uniform(*DECONVOLVE_GAIN))
    taken = (fwhm / 2.3548) ** 2 * (1.0 - ratio**2)

    def sharpen(image: np.ndarray) -> np.ndarray:
        image = np.asarray(image, dtype=np.float64)
        finite = np.isfinite(image)
        filled = np.where(finite, image, float(np.median(image[finite])) if finite.any() else 0.0)
        height, width = filled.shape
        frequency = (2.0 * np.pi) ** 2 * (np.fft.fftfreq(height)[:, None] ** 2 + np.fft.rfftfreq(width)[None, :] ** 2)
        boost = np.minimum(np.exp(0.5 * taken * frequency), gain)
        out = np.fft.irfft2(np.fft.rfft2(filled) * boost, s=(height, width))
        return np.where(finite, out, np.nan).astype(np.float32)

    return sharpen, {"sharpener": "deconvolve", "ratio": round(ratio, 3), "gain": round(gain, 2)}


SHARPENERS = {"deconvolve": deconvolving}


def sharpener(name: str) -> Callable[[np.random.Generator, float], tuple[Sharpening, dict[str, Any]]]:
    """The sharpener `name`: one of `SHARPENERS`, or `module:function`, a
    function of a random generator and the stars' width that answers a
    sharpening (an image to an image of its shape) and what it is."""
    if name in SHARPENERS:
        return SHARPENERS[name]
    module, _, function = name.partition(":")
    if not function:
        raise ValueError(f"unknown sharpener {name!r}: not one of {sorted(SHARPENERS)} nor module:function")
    return getattr(importlib.import_module(module), function)


def sharpened(made: dict[str, Any], sharpen: Sharpening) -> dict[str, Any]:
    """`made` (a `composite`) as a user sharpens a stack before taking its
    stars out: the input sharpened, and the starless truth its own clean
    sky and galaxies sharpened, so the stars layer is what sharpening the
    composite adds to them and the two still add back to the input. The
    halos' and spikes' light is what sharpening adds with each over the
    starless truth, and the galaxies' what it takes away without them (the
    starless truth holds them). Places, lists and the rest are kept."""
    out = dict(made)
    starless = np.asarray(made["starless"], dtype=np.float32)
    out["starless"] = sharpen(starless)
    out["input"] = sharpen(np.asarray(made["input"], dtype=np.float32))
    for name in ("halos", "spikes"):
        out[name] = sharpen(starless + np.asarray(made[name], dtype=np.float32)) - out["starless"]
    if np.any(made["galaxies"]):
        out["galaxies"] = out["starless"] - sharpen(starless - np.asarray(made["galaxies"], dtype=np.float32))
    return out


def add_star(light: np.ndarray, stamp: np.ndarray, x: float, y: float, flux: float) -> None:
    """Add `flux` × `stamp`, centred at (x, y), to `light`, clipped at its
    edges: moved within its pixel by Lanczos-3, as the fit draws a star
    (`starless_sky.lanczos_shifted`). A shift by Fourier transform rings
    along the row and the column through a core narrower than its
    sampling, a dotted cross no telescope makes, many times the noise
    beside a bright star."""
    half = stamp.shape[0] // 2
    column, row = int(round(x)), int(round(y))
    moved = starless_sky.lanczos_shifted(stamp, x - column, y - row) * flux
    height, width = light.shape
    top, left = row - half, column - half
    a0, b0 = max(0, top), max(0, left)
    a1, b1 = min(height, top + stamp.shape[0]), min(width, left + stamp.shape[1])
    if a0 >= a1 or b0 >= b1:
        return
    light[a0:a1, b0:b1] += moved[a0 - top:a1 - top, b0 - left:b1 - left]


def composite(sky: np.ndarray, table: np.ndarray, summary: dict[str, Any], telescope: Telescope,
              rng: np.random.Generator, noise: np.ndarray,
              large_at: list[tuple[float, float]] | None = None, brightest: float | None = None,
              clusters_at: list[tuple[float, float]] | None = None) -> dict[str, Any]:
    """`sky` with stars and galaxies put back (the module's list), a large
    galaxy at each of `large_at` (`large_galaxies`), a cluster of galaxies
    about each of `clusters_at` (`cluster_galaxies`, listed in
    `clusters`), no star's peak past
    `PEAK_OVER_CLIP` times the stack's clip level or, where it has none,
    past its `brightest` pixel (none, unbounded): the input,
    both truths, the stars' noise-free light and, of it, the halos' and
    rings' (`halos`) and the diffraction spikes' (`spikes`), the stars as (x,
    y, magnitude, flux) in the order they were put, the galaxies' light
    (`galaxies`, in the starless truth), the catalogue sources some carry
    (`listed`, as the stars) and the object catalogue's ellipses of those it
    lists (`catalogued`, `starless_sky.GALAXY_COLUMNS`)."""
    height, width = sky.shape
    col = {name: index for index, name in enumerate(starless_sky.STAR_COLUMNS)}
    scale = magnitude_light(table)
    if scale is None:
        raise ValueError("too few well-measured stars to scale magnitudes to light")
    slope, zero = scale
    magnitudes = table[np.isfinite(table[:, col["magnitude"]]), col["magnitude"]]
    count = int(round(len(magnitudes) * rng.uniform(*DENSITY)))
    drawn = rng.choice(magnitudes, size=count) + rng.normal(0.0, 0.15, size=count)
    finite = np.isfinite(sky)
    light = np.zeros((height, width), dtype=np.float64)
    # Of that light, the halos' and rings', and the spikes'.
    halo_light = np.zeros((height, width), dtype=np.float64)
    spike_light = np.zeros((height, width), dtype=np.float64)
    fwhm = float(summary.get("fwhm_px") or 3.0)
    floor = float(np.nanmedian(noise))
    placed = []
    # The brightest `HALO_STARS` of them, by count, carry halos (none at 0).
    halos = int(round(HALO_STARS * count))
    halo_cut = float(np.sort(drawn)[halos - 1]) if halos else -np.inf
    clip = summary.get("clip_level")
    most = PEAK_OVER_CLIP * float(clip) if clip else brightest
    for magnitude in drawn:
        x, y = rng.uniform(0, width - 1), rng.uniform(0, height - 1)
        if not finite[int(round(y)), int(round(x))]:
            continue
        flux = 10 ** (-0.4 * (slope * magnitude + zero))
        stamp, spikes = telescope.stamps_for(x, y, flux, floor)
        listed_as = float(magnitude)
        if most and flux * float(stamp.max()) > most:
            # No brighter than the stack allows, and listed at its light.
            stamp, spikes = telescope.stamps_for(x, y, most / float(stamp.max()), floor)
            flux = most / float(stamp.max())
            listed_as = (-2.5 * math.log10(flux) - zero) / slope
        add_star(light, stamp, x, y, flux)
        if spikes is not None:
            add_star(spike_light, spikes, x, y, flux)
        if magnitude <= halo_cut:
            share = log_uniform(rng, HALO_LIGHT)
            wide, beta = rng.uniform(*HALO_WIDTH) * fwhm, rng.uniform(*HALO_BETA)
            size = 2 * math.ceil(halo_reach(flux * share, wide, beta, floor)) + 1
            halo = rounded(stars.halo_wings(size, wide, beta))
            for target in (light, halo_light):
                add_star(target, halo, x, y, flux * share)
            if rng.random() < RING_SHARE:
                radius = rng.uniform(*RING_RADIUS) * fwhm
                ring_size = 2 * int(min(height, width, 2.6 * radius + 20) // 2) - 1
                ring = rounded(stars.reflection_ring(ring_size, radius, radius / rng.uniform(4.0, 8.0),
                                                     x=rng.normal(0, 0.05 * radius), y=rng.normal(0, 0.05 * radius)))
                ring_flux = flux * log_uniform(rng, RING_LIGHT)
                for target in (light, halo_light):
                    add_star(target, ring, x, y, ring_flux)
        placed.append((x, y, listed_as, flux))
    galaxies, listed, known = made_galaxies((height, width), finite, magnitudes, (slope, zero), telescope, rng,
                                            floor)
    if large_at:
        large, large_listed, large_known = large_galaxies((height, width), large_at, (slope, zero), telescope,
                                                          floor, rng, most)
        galaxies, listed = galaxies + large, np.concatenate([listed, large_listed])
        known = np.concatenate([known, large_known])
    clusters: list[dict[str, Any]] = []
    if clusters_at:
        crowd, crowd_listed, crowd_known, clusters = cluster_galaxies((height, width), clusters_at, finite, magnitudes,
                                                                      (slope, zero), telescope, rng, floor)
        galaxies, listed = galaxies + crowd, np.concatenate([listed, crowd_listed])
        known = np.concatenate([known, crowd_known])
    photon = float(summary.get("photon_term") or 0.0)
    shot = rng.standard_normal((height, width)) * np.sqrt(photon * np.clip(light, 0, None))
    starless = sky.astype(np.float64)
    if galaxies.any():
        starless = starless + galaxies + rng.standard_normal((height, width)) * np.sqrt(
            photon * np.clip(galaxies, 0, None))
    image = starless + light + shot
    if clip:
        image = np.minimum(image, float(clip))
        starless = np.minimum(starless, float(clip))
    image = np.where(finite, image, np.nan).astype(np.float32)
    starless = starless.astype(np.float32)
    return {"input": image, "starless": starless, "stars": (image - starless).astype(np.float32),
            "light": light.astype(np.float32), "halos": halo_light.astype(np.float32),
            "spikes": spike_light.astype(np.float32), "placed": np.array(placed, dtype=np.float64).reshape(-1, 4),
            "galaxies": galaxies.astype(np.float32), "listed": listed, "catalogued": known, "clusters": clusters}


def drawn_track(rng: np.random.Generator) -> dict[str, Any]:
    """A comet stack's frames (`TRAILED_FRAMES`, `TRAILED_BLOCKS`,
    `TRAILED_LENGTH`): each frame's move from the reference frame's place,
    `moves` (frames × (dx, dy)), which a star fixed on the sky is drawn
    less; and the moves at the stack's first and last moments, `ends`, the
    two ends of the path the runtime reads (a star at s is marked from
    s − ends[0] to s − ends[1])."""
    frames = int(rng.integers(TRAILED_FRAMES[0], TRAILED_FRAMES[1] + 1))
    blocks = int(rng.integers(TRAILED_BLOCKS[0], TRAILED_BLOCKS[1] + 1))
    blocks = min(blocks, frames // 5)
    spans = rng.uniform(0.5, 1.0, size=blocks)
    gaps = rng.uniform(0.0, 1.5, size=max(blocks - 1, 0)) * float(spans.mean())
    total = float(spans.sum() + gaps.sum())
    counts = np.full(blocks, frames // blocks)
    counts[:frames % blocks] += 1
    times, start = [], 0.0
    for index, (span, count) in enumerate(zip(spans, counts)):
        times.extend(start + span * (np.arange(count) + 0.5) / count)
        start += span + (gaps[index] if index < len(gaps) else 0.0)
    times = np.array(times) / total
    length = log_uniform(rng, TRAILED_LENGTH)
    angle = rng.uniform(0.0, 2.0 * math.pi)
    direction = np.array([math.cos(angle), math.sin(angle)])
    reference = float(times[int(rng.integers(len(times)))])
    moves = length * (times - reference)[:, None] * direction[None, :]
    ends = length * np.array([0.0 - reference, 1.0 - reference])[:, None] * direction[None, :]
    return {"moves": moves, "ends": ends, "frames": frames, "blocks": blocks, "length": length,
            "angle": angle, "kappa": float(rng.uniform(*TRAILED_KAPPA))}


def segments_plane(placed: np.ndarray, ends: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """`points_plane` for a comet stack: each star marked with its light
    share at every pixel of its track, from s − ends[0] to s − ends[1]."""
    plane = np.zeros(shape, dtype=np.float32)
    if not len(placed):
        return plane
    brightest = float(placed[:, 2].min())
    steps = max(2, int(math.ceil(2.0 * float(np.hypot(*(ends[1] - ends[0]))))) + 1)
    along = np.linspace(0.0, 1.0, steps)[:, None]
    path = ends[0][None, :] + along * (ends[1] - ends[0])[None, :]
    for x, y, magnitude, _ in placed:
        share = 10 ** (-0.4 * (magnitude - brightest))
        columns = np.round(x - path[:, 0]).astype(int)
        rows = np.round(y - path[:, 1]).astype(int)
        inside = (rows >= 0) & (rows < shape[0]) & (columns >= 0) & (columns < shape[1])
        if inside.any():
            np.maximum.at(plane, (rows[inside], columns[inside]), share)
    return plane


def frame_of(canvas: np.ndarray, margin: int, side: int, move: np.ndarray) -> np.ndarray:
    """One frame of a comet stack over a window: `canvas` (the window and
    `margin` px about it, the stars where the reference frame has them)
    sampled at each window pixel u plus `move`, by Lanczos-3, so a star at
    s on the canvas shows at s − move."""
    whole = np.round(move).astype(int)
    rest = move - whole
    edge = 4
    top, left = margin + int(whole[1]) - edge, margin + int(whole[0]) - edge
    size = side + 2 * edge
    cut = canvas[top:top + size, left:left + size]
    return starless_sky.lanczos_shifted(cut, -float(rest[0]), -float(rest[1]))[edge:edge + side, edge:edge + side]


def comet_light(rng: np.random.Generator, side: int, fwhm: float, floor: float) -> tuple[np.ndarray, dict[str, Any]]:
    """A comet's light over a `side` window, noise-free (`TRAILED_HEAD_SHARE`
    above): coma, nucleus and tail, the noise `floor` setting its peak; and
    what was drawn."""
    peak = log_uniform(rng, HEAD_PEAK) * floor
    core = max(log_uniform(rng, HEAD_CORE), 0.5 * fwhm)
    reach = log_uniform(rng, HEAD_REACH)
    x0, y0 = rng.uniform(-0.2 * side, 1.2 * side, size=2)
    rows, columns = np.mgrid[0:side, 0:side].astype(np.float64)
    dx, dy = columns - x0, rows - y0
    r = np.hypot(dx, dy)
    light = peak * core / np.sqrt(r * r + core * core) * np.exp(-r / reach)
    nucleus = float(rng.uniform(0.0, NUCLEUS_SHARE))
    width = fwhm / 2.3548
    light += nucleus * peak * np.exp(-0.5 * (r / width) ** 2)
    angle = rng.uniform(0.0, 2.0 * math.pi)
    along = dx * math.cos(angle) + dy * math.sin(angle)
    across = -dx * math.sin(angle) + dy * math.cos(angle)
    tail_share = log_uniform(rng, TAIL_SHARE)
    length = log_uniform(rng, TAIL_LENGTH)
    opening = float(rng.uniform(*TAIL_OPENING))
    base = core + fwhm
    spread = base + np.clip(along, 0.0, None) * opening
    # Behind the head the tail closes as the coma does, so it has no edge.
    falling = np.where(along >= 0.0, np.exp(-along / length), np.exp(-0.5 * (along / base) ** 2))
    light += tail_share * peak * falling * np.exp(-0.5 * (across / spread) ** 2)
    return light, {"peak": peak / floor, "core": core, "reach": reach, "nucleus": nucleus,
                   "middle": (float(x0), float(y0)), "tail": tail_share, "tail_length": length,
                   "tail_angle": angle, "opening": opening}


def trailed_window(sky: np.ndarray, table: np.ndarray, summary: dict[str, Any], telescope: Telescope,
                   rng: np.random.Generator, noise: np.ndarray, top: int, left: int, side: int,
                   brightest: float | None = None) -> dict[str, Any]:
    """One window of `sky` as a comet stack shows it (`drawn_track`): the
    module's stars drawn about it at `composite`'s density, each frame's
    with its noise, the frames rejected per pixel and averaged; with no
    galaxies, halos or rings, and in `TRAILED_HEAD_SHARE` of windows the
    comet (`comet_light`) in image and truth. The planes a window holds (`PLANES`), with
    nothing fitted (the fit's starless estimate the input, its model 0) and
    the stars marked along their tracks (`segments_plane`); and the track."""
    col = {name: index for index, name in enumerate(starless_sky.STAR_COLUMNS)}
    scale = magnitude_light(table)
    if scale is None:
        raise ValueError("too few well-measured stars to scale magnitudes to light")
    slope, zero = scale
    magnitudes = table[np.isfinite(table[:, col["magnitude"]]), col["magnitude"]]
    track = drawn_track(rng)
    moves = track["moves"]
    reach = WIDE_STAMP // 2 + 1
    margin = int(math.ceil(float(np.abs(moves).max()))) + reach + 8
    height, width = sky.shape
    span = side + 2 * margin
    area = span * span / float(height * width)
    count = int(round(len(magnitudes) * rng.uniform(*DENSITY) * area))
    drawn = rng.choice(magnitudes, size=count) + rng.normal(0.0, 0.15, size=count)
    floor = float(np.nanmedian(noise))
    clip = summary.get("clip_level")
    most = PEAK_OVER_CLIP * float(clip) if clip else brightest
    canvas = np.zeros((span, span), dtype=np.float64)
    placed = []
    for magnitude in drawn:
        x, y = rng.uniform(0, span - 1), rng.uniform(0, span - 1)
        # The telescope's field is read where the star would lie on the stack.
        sx, sy = min(max(left - margin + x, 0.0), width - 1.0), min(max(top - margin + y, 0.0), height - 1.0)
        flux = 10 ** (-0.4 * (slope * magnitude + zero))
        stamp, spikes = telescope.stamps_for(sx, sy, flux, floor)
        listed_as = float(magnitude)
        if most and flux * float(stamp.max()) > most:
            stamp, spikes = telescope.stamps_for(sx, sy, most / float(stamp.max()), floor)
            flux = most / float(stamp.max())
            listed_as = (-2.5 * math.log10(flux) - zero) / slope
        add_star(canvas, stamp, x, y, flux)
        if spikes is not None:
            add_star(canvas, spikes, x, y, flux)
        placed.append((x - margin, y - margin, listed_as, flux))
    cut = (slice(top, top + side), slice(left, left + side))
    window_sky = sky[cut].astype(np.float64)
    finite = np.isfinite(window_sky)
    frame_noise = np.nan_to_num(noise[cut].astype(np.float64), nan=floor) * math.sqrt(len(moves))
    values = np.empty((len(moves), side, side), dtype=np.float32)
    drawn_noise = np.empty_like(values)
    for index, move in enumerate(moves):
        drawn_noise[index] = rng.standard_normal((side, side)) * frame_noise
        values[index] = frame_of(canvas, margin, side, move) + drawn_noise[index]
    middle = np.median(values, axis=0)
    spread = 1.4826 * np.median(np.abs(values - middle), axis=0)
    kept = np.abs(values - middle) <= track["kappa"] * np.maximum(spread, 1e-12)
    held = np.maximum(kept.sum(axis=0), 1)
    # What the rejection leaves of the stars: the kept frames' mean less the
    # mean of the noise drawn (so where nothing is rejected the window's own
    # noise is all there is).
    left_light = (np.where(kept, values, 0.0).sum(axis=0) / held - drawn_noise.mean(axis=0)).astype(np.float64)
    del values, drawn_noise, kept
    photon = float(summary.get("photon_term") or 0.0)
    shot = rng.standard_normal((side, side)) * np.sqrt(photon * np.clip(left_light, 0, None))
    comet = None
    if rng.random() < TRAILED_HEAD_SHARE:
        light, comet = comet_light(rng, side, telescope.fwhm, floor)
        # Still in every frame, the comet is in the truth, its shot noise too.
        window_sky = window_sky + light + rng.standard_normal((side, side)) * np.sqrt(photon * light)
    image = window_sky + left_light + shot
    starless = window_sky
    if clip:
        image = np.minimum(image, float(clip))
        starless = np.minimum(starless, float(clip))
    image = np.where(finite, image, np.nan).astype(np.float32)
    zeros = np.zeros((side, side), dtype=np.float32)
    placed = np.array(placed, dtype=np.float64).reshape(-1, 4)
    return {"input": image, "starless": starless.astype(np.float32), "fit_starless": image,
            "fit_model": zeros, "points": segments_plane(placed, track["ends"], (side, side)),
            "halos": zeros, "spikes": zeros, "galaxies": zeros, "placed": placed,
            "track": {**{key: track[key] for key in ("frames", "blocks", "length", "angle", "kappa")},
                      "comet": comet}}


def list_depth(rng: np.random.Generator, share: float) -> float | None:
    """How far a composite's catalogue lists its sources, for `share` of
    composites short of all of them: None for all, `-inf` for none (an image
    with no plate solution, `SHORT_UNSOLVED` of the short), else a magnitude
    drawn evenly in `SHORT_DEPTH`."""
    if not share or rng.random() >= share:
        return None
    if rng.random() < SHORT_UNSOLVED:
        return -math.inf
    return float(rng.uniform(*SHORT_DEPTH))


def fitted(made: dict[str, Any], noise: np.ndarray, galaxies: np.ndarray | None = None,
           galaxy_mask: np.ndarray | None = None, listed_to: float | None = None) -> dict[str, Any]:
    """The catalogue fit of a composite, as the runtime fits an image
    (`starless_sky.runtime_fit`): of the catalogue's sources, its stars at
    the places they were put and the galaxies' listed sources, those a
    first fit at their places shows, less the own of the object catalogue's
    galaxies (the sky's `galaxies` and the made galaxies it lists,
    `catalogued`), and the detector's stars the catalogue lacks outside
    them; refined where the first
    fit's flux (not the light a star was put with) reaches
    `starless_sky.REFINE_SNR` over a Gaussian's footprint; with the field
    and clip level measured on the composite and bright stars carried on
    past their stamps. No halo is taken about a star within a galaxy, made
    (`HALO_FREE_GALAXY`) or in `galaxy_mask` and `galaxies`. The stars
    taken are `taken`, as (x, y, magnitude).

    With `listed_to` (`list_depth`), the catalogue lists only the sources
    no fainter than that magnitude; at `-inf` the image has no plate
    solution: no source is listed, no galaxy is known, and halos are taken
    wherever the fit finds them, as the runtime fits such an image."""
    if listed_to == -math.inf:
        return starless_sky.runtime_fit(made["input"], [], noise=noise)
    sources = catalogued(made)
    if listed_to is not None:
        sources = sources[sources[:, 2] <= listed_to]
    listed = [(float(x), float(y), float(m)) for x, y, m, _ in sources]
    halo_free = np.nan_to_num(made["galaxies"]) > HALO_FREE_GALAXY * noise
    if galaxy_mask is not None:
        halo_free |= galaxy_mask.astype(bool)
    columns = len(starless_sky.GALAXY_COLUMNS)
    known = np.concatenate([np.zeros((0, columns)) if galaxies is None else galaxies,
                            made.get("catalogued", np.zeros((0, columns)))]).reshape(-1, columns)
    return starless_sky.runtime_fit(made["input"], listed, noise=noise, galaxies=known, halo_free=halo_free)


def catalogued(made: dict[str, Any]) -> np.ndarray:
    """A composite's sources as a catalogue lists them, (x, y, magnitude,
    flux): its stars, then the galaxies' sources."""
    return np.concatenate([made["placed"], made.get("listed", np.zeros((0, 4)))]).reshape(-1, 4)


def points_plane(placed: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """A plane marking each star's place with its magnitude's light share:
    1 at the brightest, falling with magnitude, as the sharpening model's
    point plane marks sources."""
    plane = np.zeros(shape, dtype=np.float32)
    if not len(placed):
        return plane
    brightest = float(placed[:, 2].min())
    for x, y, magnitude, _ in placed:
        row, column = int(round(y)), int(round(x))
        if 0 <= row < shape[0] and 0 <= column < shape[1]:
            plane[row, column] = max(plane[row, column], 10 ** (-0.4 * (magnitude - brightest)))
    return plane


def window_corners(valid: np.ndarray, side: int, count: int, rng: np.random.Generator,
                   galaxies: np.ndarray | None = None, crowded: float = 0.0) -> list[tuple[int, int]]:
    """Up to `count` windows' top left corners, drawn from a grid half a
    window apart, each `VALID_SHARE` valid at least. Given `crowded`, each
    is one over a crowd of the catalogued `galaxies` (`CROWD_LEAST` of their
    middles at least, drawn as often as it holds them) with that chance, as
    far as there are such windows."""
    height, width = valid.shape
    corners = [(top, left) for top in range(0, height - side + 1, side // 2)
               for left in range(0, width - side + 1, side // 2)
               if valid[top:top + side, left:left + side].mean() >= VALID_SHARE]
    if not corners:
        return []
    wanted = min(count, len(corners))
    held = catalogued_in(corners, side, galaxies) if crowded and galaxies is not None else None
    dense = np.nonzero(held >= CROWD_LEAST)[0] if held is not None else np.zeros(0, dtype=int)
    if not dense.size:
        chosen = rng.choice(len(corners), size=wanted, replace=False)
        return [corners[index] for index in sorted(chosen)]
    crowds = min(int(rng.binomial(wanted, crowded)), dense.size)
    first = rng.choice(dense, size=crowds, replace=False, p=held[dense] / held[dense].sum())
    rest = np.setdiff1d(np.arange(len(corners)), first)
    more = rng.choice(rest, size=min(wanted - crowds, rest.size), replace=False)
    return [corners[int(index)] for index in sorted(np.concatenate([first, more]))]


def catalogued_in(corners: list[tuple[int, int]], side: int, galaxies: np.ndarray | None) -> np.ndarray:
    """How many of the catalogued `galaxies`' middles each window (top left
    `corners`, `side` across) holds."""
    if galaxies is None or not len(galaxies):
        return np.zeros(len(corners), dtype=int)
    x, y = galaxies[:, 0], galaxies[:, 1]
    return np.array([int(((x >= left) & (x < left + side) & (y >= top) & (y < top + side)).sum())
                     for top, left in corners], dtype=int)


def source_telescope(store: Store, product: dict[str, Any], rng: np.random.Generator, fwhm: float) -> Telescope:
    """A composite's telescope: a pupil's (`PUPIL_SHARE` of the time) or the
    stack's own PSF field, recorded or measured on the stack."""
    if rng.random() < PUPIL_SHARE:
        return pupil_telescope(rng, fwhm)
    from . import psf_fields

    try:
        field = psf_fields.Field(store, product["id"])
        if not field.usable:
            raise FileNotFoundError(product["id"])
    except (FileNotFoundError, KeyError):
        field = psf_fields.Field.measured_from(psf_fields.load_image(store, product))
    beta = float(rng.uniform(*WING_BETA))
    return Telescope(field=field, fwhm=fwhm, wing_beta=beta, description=f"the stack's own PSF field, wing β {beta:.2f}")


def prepared(store_root: str, scratch: str | None, product: dict[str, Any], *, draws: int, windows: int,
             side: int, seed: int, share: float = 0.0, sharpeners: tuple[str, ...] = ("deconvolve",),
             clusters: float = 0.0, crowded: float = 0.0, short_lists: float = 0.0) -> dict[str, Any]:
    """`draws` composites of one cleaned product, `share` of them sharpened
    by one of `sharpeners` (`sharpened`), each fitted, `short_lists` of them
    from a shorter list (`list_depth`), and up to `windows`
    windows of each, `clusters` of them holding a cluster of galaxies
    (`cluster_places`) and `crowded` of them over a crowd of the clean
    sky's catalogued galaxies, where it has one (`window_corners`): their
    planes (`PLANES`) and records. In a process of its own; an error comes
    back as the product's record."""
    from . import psf_fields
    from .noise_model import image_sigma

    store = Store(store_root, scratch)
    try:
        here = starless_sky.directory(store, product["id"])
        sky = np.load(here / "sky.npy")
        mask = np.load(here / "mask.npy")
        table = np.load(here / "stars.npz")["stars"]
        summary = json.loads((here / "sky.json").read_text())
        fwhm = float(summary.get("fwhm_px") or 3.0)
        clip = summary.get("clip_level")
        # Where the stack does not clip, no made star outshines it.
        brightest = None if clip else float(np.nanmax(psf_fields.load_image(store, product)))
        known = starless_sky.galaxies_of(here)
        galaxy_mask = starless_sky.galaxy_mask(known, sky.shape)
        found = []
        noise_sky = image_sigma(sky).astype(np.float32)
        # Only the clean sky's own mask is kept out of the loss, where its
        # truth is not to be trusted; where the fit fails is where healing is
        # learned. A composite is finite where its sky is.
        valid = np.isfinite(sky) & ~mask
        for draw in range(draws):
            key = [seed, int(hashlib.sha256(product["id"].encode()).hexdigest()[:8], 16), draw]
            rng = np.random.default_rng(key)
            listed_to = list_depth(np.random.default_rng([*key, SHORT_STREAM]), short_lists)
            # The windows first, so that large galaxies can be put in some.
            corners = window_corners(valid, side, windows, rng, known, crowded)
            held = dict(zip(corners, catalogued_in(corners, side, known).tolist()))
            telescope = source_telescope(store, product, rng, fwhm)
            # A comet stack's draw is drawn for with short lists too, so the
            # composites are a bank's cut without but for those draws.
            if not share and not clusters and not crowded and rng.random() < TRAILED_SHARE and not short_lists:
                # A comet stack's draw, a window at a time.
                for top, left in corners:
                    window = trailed_window(sky, table, summary, telescope, rng, noise_sky, top, left, side,
                                            brightest)
                    cut = (slice(top, top + side), slice(left, left + side))
                    window.update({"noise": image_sigma(window["input"]).astype(np.float32),
                                   "valid": valid[cut].astype(np.uint8),
                                   "galaxy_mask": galaxy_mask[cut].astype(np.uint8)})
                    found.append({"planes": {name: np.nan_to_num(window[name]) for name in PLANES},
                                  "record": {"product": product["id"], "draw": draw, "top": top, "left": left,
                                             "telescope": telescope.description, "fwhm_px": fwhm,
                                             "stars": int(len(window["placed"])), "telescope_kind":
                                                 "pupil" if telescope.field is None else "field",
                                             "sharpened": None, "trailed": window["track"]}})
                continue
            large_at = large_places(corners, side, np.isfinite(sky), rng)
            clusters_at = cluster_places(corners, side, np.isfinite(sky), clusters, rng) if clusters else None
            made = composite(sky, table, summary, telescope, rng, noise_sky, large_at, brightest, clusters_at)
            sharpening = None
            if share and rng.random() < share:
                sharpen, sharpening = sharpener(str(rng.choice(sharpeners)))(rng, fwhm)
                made = sharpened(made, sharpen)
            noise = image_sigma(made["input"]).astype(np.float32)
            fit = fitted(made, noise, known, galaxy_mask, listed_to)
            taken = np.array([(x, y, m, 0.0) for x, y, m in fit["taken"]], dtype=np.float64).reshape(-1, 4)
            plane = points_plane(taken, sky.shape)
            full = {"input": made["input"], "starless": made["starless"], "fit_starless": fit["sky"],
                    "fit_model": fit["model"], "noise": noise, "valid": valid.astype(np.uint8), "points": plane,
                    "halos": made["halos"], "spikes": made["spikes"], "galaxies": made["galaxies"],
                    "galaxy_mask": galaxy_mask.astype(np.uint8)}
            for top, left in corners:
                cut = (slice(top, top + side), slice(left, left + side))
                found.append({"planes": {name: np.nan_to_num(full[name][cut]) for name in PLANES},
                              "record": {"product": product["id"], "draw": draw, "top": top, "left": left,
                                         "telescope": telescope.description, "fwhm_px": fwhm,
                                         "stars": int(len(made["placed"])), "telescope_kind":
                                             "pupil" if telescope.field is None else "field",
                                         "sharpened": sharpening, "trailed": None,
                                         "unsolved": listed_to == -math.inf,
                                         "listed_to": (listed_to if listed_to is not None
                                                       and math.isfinite(listed_to) else None),
                                         "catalogued": held[(top, left)],
                                         "clusters": [cluster for cluster in made["clusters"]
                                                      if top <= cluster["y"] < top + side
                                                      and left <= cluster["x"] < left + side]}})
        return {"status": "cut", "product": product["id"], "windows": found}
    except Exception as error:  # noqa: BLE001 - reported in the summary
        return {"status": "dropped", "product": product["id"], "error": f"{type(error).__name__}: {error}",
                "windows": []}


def cut(store: Store, products: list[dict[str, Any]], *, work: Path, draws: int = 2, windows: int = 8,
        side: int = 512, seed: int = 0, workers: int = 2, sharpened: float = 0.0,
        sharpeners: tuple[str, ...] = ("deconvolve",), clusters: float = 0.0,
        crowded: float = 0.0, short_lists: float = 0.0) -> dict[str, Any]:
    """Cut a bank of composites of `products` (cleaned by the clean-sky
    pass) under `work`, named by a hash of what went into it: `draws`
    composites a product, up to `windows` windows of `side` a composite.
    Windows go into memory-mapped planes; `sources.json` names each
    window's product, draw, place, telescope and sharpening, and
    `done.json`, written last, the count. `sharpened` of the composites are
    sharpened, each by one of `sharpeners` drawn (`sharpener`), and
    `clusters` of the windows hold a cluster of galaxies (`cluster_places`)
    and `crowded` lie over a crowd of the clean sky's catalogued galaxies
    where it has one (`window_corners`; with either, no draw is a comet
    stack's), and `short_lists` of the composites are fitted from a shorter
    list (`list_depth`; with it, a draw that would be a comet stack's is a
    composite). A finished bank is not cut again."""
    parts = [BANK_VERSION, seed, draws, windows, side, [product["id"] for product in products]]
    if sharpened:
        parts += [sharpened, list(sharpeners)]
    if clusters:
        parts += ["clusters", clusters]
    if crowded:
        parts += ["crowded", crowded]
    if short_lists:
        parts += ["short_lists", short_lists]
    name = "starless-" + hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]
    directory = work / name
    if (directory / "done.json").exists():
        return json.loads((directory / "done.json").read_text())
    directory.mkdir(parents=True, exist_ok=True)
    capacity = max(1, len(products) * draws * windows)
    arrays = {plane: np.lib.format.open_memmap(directory / f"{plane}.npy", mode="w+",
                                               dtype=np.uint8 if plane in MASKS else np.float32,
                                               shape=(capacity, side, side)) for plane in PLANES}
    records, dropped, count = [], [], 0
    task = functools.partial(prepared, str(store.root), str(store.scratch), draws=draws, windows=windows, side=side,
                             seed=seed, share=sharpened, sharpeners=tuple(sharpeners), clusters=clusters,
                             crowded=crowded, short_lists=short_lists)
    from .noise_model import in_order

    began = time.monotonic()
    for done, result in enumerate(in_order(task, products, workers, ahead=AHEAD), start=1):
        if result["status"] != "cut":
            dropped.append({"product": result["product"], "error": result.get("error")})
        for window in result["windows"]:
            for plane in PLANES:
                arrays[plane][count] = window["planes"][plane]
            records.append(window["record"])
            count += 1
        print(json.dumps({"bank": name, "done": done, "of": len(products), "product": result["product"],
                          "status": result["status"], "windows": count, "error": result.get("error"),
                          "elapsed": round(time.monotonic() - began)}), file=sys.stderr, flush=True)
    for array in arrays.values():
        array.flush()
    (directory / "sources.json").write_text(json.dumps(records))
    summary = {"version": BANK_VERSION, "name": name, "windows": count, "capacity": capacity, "side": side,
               "draws": draws, "per_draw": windows, "seed": seed, "products": len(products), "dropped": dropped,
               "planes": list(PLANES), "sharpened": sharpened, "sharpeners": list(sharpeners) if sharpened else [],
               "sharpened_windows": sum(1 for record in records if record.get("sharpened")),
               "trailed_windows": sum(1 for record in records if record.get("trailed")),
               "comet_windows": sum(1 for record in records if (record.get("trailed") or {}).get("comet")),
               "clusters": clusters, "cluster_windows": sum(1 for record in records if record.get("clusters")),
               "crowded": crowded, "crowded_windows": sum(1 for record in records
                                                          if (record.get("catalogued") or 0) >= CROWD_LEAST),
               "short_lists": short_lists,
               "short_list_windows": sum(1 for record in records
                                         if record.get("unsolved") or record.get("listed_to") is not None),
               "unsolved_windows": sum(1 for record in records if record.get("unsolved")),
               "telescopes": {kind: sum(1 for record in records if record["telescope_kind"] == kind)
                              for kind in ("field", "pupil")}}
    (directory / "done.json").write_text(json.dumps(summary, indent=2))
    return summary


def patches(mask: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The connected patches of `mask` (by their sides), as indices."""
    height, width = mask.shape
    todo = mask.copy()
    found = []
    for y, x in zip(*np.nonzero(mask)):
        if not todo[y, x]:
            continue
        todo[y, x] = False
        stack, at = [(int(y), int(x))], []
        while stack:
            here = stack.pop()
            at.append(here)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                down, across = here[0] + dy, here[1] + dx
                if 0 <= down < height and 0 <= across < width and todo[down, across]:
                    todo[down, across] = False
                    stack.append((down, across))
        rows, columns = np.array(at).T
        found.append((rows, columns))
    return found


def star_profile(fit_model: np.ndarray, noise: np.ndarray) -> np.ndarray | None:
    """The window's stars' light, as the fit has them, by whole pixels of
    distance from their peak out to `STAR_LIKE_PROFILE`: each ring's light
    over the peak, the median of the stars peaking over `STAR_LIKE_BRIGHT`
    times the noise at least that far inside the window, and never rising
    outwards; or None, with fewer than `STAR_LIKE_STARS` such stars."""
    model = np.nan_to_num(np.asarray(fit_model, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    height, width = model.shape
    reach = STAR_LIKE_PROFILE
    rows, columns = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    rings = np.rint(np.hypot(rows, columns)).astype(int)
    inside = rings <= reach
    counts = np.bincount(rings[inside], minlength=reach + 1)
    profiles = []
    for at in patches(model > 0.5 * STAR_LIKE_BRIGHT * noise):
        top = int(np.argmax(model[at]))
        y, x = int(at[0][top]), int(at[1][top])
        peak = model[y, x]
        if peak < STAR_LIKE_BRIGHT * noise[y, x] or not (reach <= y < height - reach and reach <= x < width - reach):
            continue
        stamp = model[y - reach:y + reach + 1, x - reach:x + reach + 1] / peak
        profiles.append(np.bincount(rings[inside], weights=stamp[inside], minlength=reach + 1) / counts)
    if len(profiles) < STAR_LIKE_STARS:
        return None
    return np.minimum.accumulate(np.median(profiles, axis=0))


def past_a_star(light: np.ndarray, at: tuple[np.ndarray, np.ndarray], profile: np.ndarray) -> float:
    """How much of a patch's light, at `at` in `light`, lies past a star's
    of the same peak and `STAR_LIKE_WIDE` times as wide, `profile` its
    stars' (`star_profile`), centred on the patch's brightest pixel."""
    values = light[at]
    top = int(np.argmax(values))
    distance = np.hypot(at[0] - at[0][top], at[1] - at[1][top]) / STAR_LIKE_WIDE
    allowed = values[top] * np.interp(distance, np.arange(len(profile)), profile, right=0.0)
    return float(np.maximum(values - allowed, 0.0).sum())


def star_like_galaxies(planes: dict[str, np.ndarray], sized: bool = True,
                       past: float = STAR_LIKE_LEFT) -> np.ndarray:
    """Where a window's made galaxies are ones nothing tells from a star:
    the patches of their light that the fit takes out whole, as a star's,
    and with `sized` those no wider than the window's stars, whether the
    fit takes them or not: under `past` of their light lies past a grown
    star (`STAR_LIKE_*`)."""
    light = np.asarray(planes["galaxies"], dtype=np.float64)
    noise = np.asarray(planes["noise"], dtype=np.float64)
    shown = np.isfinite(light) & (light > noise)
    out = np.zeros(light.shape, dtype=bool)
    if not shown.any():
        return out
    stars = star_profile(planes["fit_model"], noise)
    if stars is None and not (shown & (np.asarray(planes["fit_model"]) > noise)).any():
        return out
    left = np.asarray(planes["fit_starless"], dtype=np.float64) - (planes["starless"] - light)
    left = np.where(np.isfinite(left), left, 0.0)
    # What noise alone would leave over the sky, or under it, is not light.
    over, under = (np.maximum(side, 0.0) - noise / math.sqrt(2.0 * math.pi) for side in (left, -left))
    valid = np.asarray(planes["valid"]) > 0
    others = np.zeros(light.shape, dtype=bool)
    for at in patches(shown):
        whole = float(light[at].sum())
        taken = float(np.asarray(planes["fit_model"])[at].sum()) / whole
        star_like = (taken >= STAR_LIKE_TAKEN
                     and max(float(over[at].sum()), float(under[at].sum())) < STAR_LIKE_LEFT * whole)
        if sized and not star_like and stars is not None \
                and float((light[at] / noise[at]).max()) >= STAR_LIKE_SHOWN:
            # As small as a star: under `past` of its light lies past a
            # star of its peak grown `STAR_LIKE_WIDE` times each way. Light
            # about a star-like core, as a bulge's disc, makes it a galaxy.
            star_like = past_a_star(light, at, stars) < past * whole
        star_like = star_like and float(valid[at].mean()) >= STAR_LIKE_VALID
        (out if star_like else others)[at] = True
    if not out.any():
        return out
    # And the light about each, short of the next galaxy's.
    around = np.isfinite(light) & (light > STAR_LIKE_FAINT * noise) & ~others
    for _ in range(STAR_LIKE_REACH):
        grown = out.copy()
        grown[1:] |= out[:-1]
        grown[:-1] |= out[1:]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        grown &= around | out
        if (grown == out).all():
            break
        out = grown
    return out


def star_like_cores(planes: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The light of a window's made galaxies' cores that the fit takes as
    stars and that fit as stars (`CORE_*`), to go with the stars: at each,
    the fit's star, no wider than `CORE_LEEWAY` times the star as the
    window's stars have it, scaled down to the most that leaves the galaxy
    over its disc peaked where it is and not under the disc. And where
    those stand (within `CORE_WITHIN` of the stars' FWHM) of which less than
    `CORE_SHARE` is a star: unsure. Nothing where there are none, or with
    too few stars to know their profile."""
    light = np.nan_to_num(np.asarray(planes["galaxies"], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    model = np.nan_to_num(np.asarray(planes["fit_model"], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    noise = np.asarray(planes["noise"], dtype=np.float64)
    out, unsure = np.zeros(light.shape), np.zeros(light.shape, dtype=bool)
    free = np.asarray(planes["valid"]) > 0
    if "galaxy_mask" in planes:
        free &= np.asarray(planes["galaxy_mask"]) == 0
    given = free & (model > CORE_BRIGHT * noise) & (light >= CORE_GIVEN * model)
    if not given.any():
        return out, unsure
    profile = star_profile(model, noise)
    if profile is None:
        return out, unsure
    below = np.nonzero(profile < 0.5)[0]
    if not len(below) or below[0] == 0:
        return out, unsure
    # The half maximum's radius, between the last ring over half and the first under.
    first = int(below[0])
    half = first - 1 + (profile[first - 1] - 0.5) / max(profile[first - 1] - profile[first], 1e-12)
    fwhm = 2.0 * half
    reach = len(profile) - 1
    rows, columns = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    distance = np.hypot(rows, columns)
    core, ring = distance <= CORE_WITHIN * fwhm, (distance > CORE_WITHIN * fwhm) & (distance <= CORE_RING * fwhm)
    plane = np.column_stack([np.ones(distance.size), rows.ravel(), columns.ravel()]).reshape(*distance.shape, 3)
    # The window's stars' light, a pixel further in: whole-pixel rings fall
    # short of a star near its peak, and a fit's peak sits up to half a pixel off.
    shape = np.interp(np.maximum(distance - 1.0, 0.0), np.arange(len(profile)), profile, right=0.0)
    # The star's share reaches past the ring, fading over `CORE_FADE` FWHM.
    fade = np.clip((CORE_RING + CORE_FADE - distance / fwhm) / CORE_FADE, 0.0, 1.0)
    height, width = light.shape
    padded = np.pad(model, 1, constant_values=-np.inf)
    peak = given.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                peak &= model >= padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
    for y, x in zip(*np.nonzero(peak)):
        top, bottom, left, right = y - reach, y + reach + 1, x - reach, x + reach + 1
        if top < 0 or left < 0 or bottom > height or right > width:
            continue
        g, f = light[top:bottom, left:right], model[top:bottom, left:right]
        left_of = g - f
        disc = float(np.median(left_of[ring]))
        taken = float(np.minimum(f, g)[core].clip(min=0.0).sum())
        if disc < CORE_DISC * noise[y, x] or taken <= 0.0 \
                or float(np.abs(left_of - disc)[core].sum()) >= CORE_MISFIT * taken:
            continue
        # The galaxy's light over its disc: less a plane through it on the ring.
        fitted, *_ = np.linalg.lstsq(plane[ring], g[ring], rcond=None)
        above = g - (plane @ fitted).reshape(g.shape)
        # The fit's star, as the fit has it about its peak, no wider than the window's stars.
        star = np.minimum(f / model[y, x], CORE_LEEWAY * shape).clip(min=0.0) * fade
        # What is left keeps its peak where the galaxy's is, within a pixel of the fit's.
        near = above[reach - 1:reach + 2, reach - 1:reach + 2]
        q = np.unravel_index(int(np.argmax(near)), near.shape)
        qy, qx = reach - 1 + q[0], reach - 1 + q[1]
        lower = core & (star < star[qy, qx])
        scale = float(model[y, x])
        if lower.any():
            scale = min(scale, float(((above[qy, qx] - above[lower]) / (star[qy, qx] - star[lower])).min()))
        # And nowhere the star shows does it go under the disc.
        shown = core & (star > CORE_FLOOR)
        scale = min(scale, float((above[shown] / star[shown]).min()))
        if scale < CORE_SHARE * model[y, x]:
            unsure[top:bottom, left:right] |= core
            continue
        share = np.minimum(scale * star, g).clip(min=0.0)
        out[top:bottom, left:right] = np.maximum(out[top:bottom, left:right], share)
    return out, unsure & (out == 0.0)


def _starred(directory: str, indices: np.ndarray, unsure: str = "stars",
             past: float = STAR_LIKE_LEFT, cores: bool = False) -> tuple[int, int, int, int]:
    """`relabelled`'s work on the windows `indices` of the bank under
    `directory`, in place: how many windows changed, how many pixels were
    taken out with the stars, how many taken out of the loss, and with
    `cores` how many of star-like cores' (`star_like_cores`) went with the
    stars. With `cores` and `unsure` "ignore", the unsure cores leave the
    loss too."""
    if unsure not in UNSURE:
        raise ValueError(f"unsure must be one of {UNSURE}, not {unsure!r}")
    changed = ("starless", "galaxies") + (("valid",) if unsure == "ignore" else ())
    names = ("fit_starless", "fit_model", "noise", "valid") + (("galaxy_mask",) if cores else ())
    read = {name: np.load(Path(directory) / f"{name}.npy", mmap_mode="r")
            for name in names if name not in changed and (Path(directory) / f"{name}.npy").exists()}
    written = {name: np.load(Path(directory) / f"{name}.npy", mmap_mode="r+") for name in changed}
    windows = moved = ignored = cored = 0
    for index in indices:
        planes = {name: np.asarray(plane[index]) for name, plane in (*read.items(), *written.items())}
        starless, galaxies = planes["starless"], planes["galaxies"]
        where = star_like_galaxies(planes, past=past)
        touched = bool(where.any())
        if touched:
            if unsure == "ignore":
                # The fit's own stand as before; the rest leave the loss.
                taken = star_like_galaxies(planes, sized=False)
                valid = planes["valid"].copy()
                valid[where & ~taken] = 0
                written["valid"][index] = valid
                planes["valid"] = valid
                ignored += int((where & ~taken).sum())
                where = taken
            if where.any():
                starless, galaxies = starless.copy(), galaxies.copy()
                starless[where] -= galaxies[where]
                galaxies[where] = 0.0
            moved += int(where.sum())
        if cores:
            share, doubt = star_like_cores({**planes, "galaxies": galaxies})
            if unsure == "ignore" and doubt.any():
                valid = planes["valid"].copy()
                ignored += int((doubt & (valid > 0)).sum())
                valid[doubt] = 0
                written["valid"][index] = valid
                touched = True
            if share.any():
                starless = (starless - share).astype(planes["starless"].dtype)
                galaxies = (galaxies - share).astype(planes["galaxies"].dtype)
                cored += int((share > 0).sum())
                touched = True
        if touched:
            written["starless"][index], written["galaxies"][index] = starless, galaxies
            windows += 1
    for plane in written.values():
        plane.flush()
    return windows, moved, ignored, cored


def relabelled(bank: Path, work: Path, workers: int = 2, unsure: str = "stars",
               past: float = STAR_LIKE_LEFT, cores: bool = False) -> dict[str, Any]:
    """A copy of the bank under `bank`, put under `work`, whose truth takes
    its star-like made galaxies (`star_like_galaxies`) out with the stars:
    a bank made before they were known. With `unsure` "ignore", those only
    as small as a star, that the fit leaves, keep their truth and are taken
    out of the loss instead (`UNSURE`). `past` is the size test's cut: the
    share of a galaxy's light past a grown star under which it is as small
    as one. With `cores`, the fit's share of the galaxies' cores that it
    takes as stars and that fit as stars goes with the stars too
    (`star_like_cores`), and with `unsure` "ignore" those that are not
    surely stars nor the galaxy's leave the loss. The planes that do not
    change are linked, not copied. A finished copy is not made again."""
    if unsure not in UNSURE:
        raise ValueError(f"unsure must be one of {UNSURE}, not {unsure!r}")
    bank = Path(bank)
    summary = json.loads((bank / "done.json").read_text())
    parts = [summary["name"], "star-like", STAR_LIKE_TAKEN, STAR_LIKE_LEFT, STAR_LIKE_VALID, STAR_LIKE_FAINT,
             STAR_LIKE_REACH, STAR_LIKE_WIDE, STAR_LIKE_SHOWN, STAR_LIKE_BRIGHT, STAR_LIKE_STARS,
             STAR_LIKE_PROFILE]
    if unsure != "stars":
        parts.append(f"unsure-{unsure}")
    if past != STAR_LIKE_LEFT:
        parts.append(f"past-{past}")
    if cores:
        parts += ["cores", CORE_BRIGHT, CORE_GIVEN, CORE_WITHIN, CORE_RING, CORE_MISFIT, CORE_DISC,
                  CORE_LEEWAY, CORE_FADE, CORE_FLOOR, CORE_SHARE]
    name = "starless-" + hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]
    directory = Path(work) / name
    if (directory / "done.json").exists():
        return json.loads((directory / "done.json").read_text())
    directory.mkdir(parents=True, exist_ok=True)
    copied = ("starless", "galaxies") + (("valid",) if unsure == "ignore" else ())
    for plane in summary["planes"]:
        target = directory / f"{plane}.npy"
        target.unlink(missing_ok=True)
        if plane in copied:
            shutil.copyfile(bank / f"{plane}.npy", target)
        else:
            os.link(bank / f"{plane}.npy", target)
    shutil.copyfile(bank / "sources.json", directory / "sources.json")
    shares = [share for share in np.array_split(np.arange(summary["windows"]), max(1, workers) * 8) if len(share)]
    if workers > 1:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            found = pool.starmap(_starred, [(str(directory), share, unsure, past, cores) for share in shares])
    else:
        found = [_starred(str(directory), share, unsure, past, cores) for share in shares]
    summary = {**summary, "name": name, "relabelled": summary["name"], "unsure": unsure, "past": past,
               "star_like_windows": sum(windows for windows, _, _, _ in found),
               "star_like_pixels": sum(moved for _, moved, _, _ in found),
               "unsure_pixels": sum(ignored for _, _, ignored, _ in found)}
    if cores:
        summary.update({"cores": True, "core_pixels": sum(cored for _, _, _, cored in found)})
    (directory / "done.json").write_text(json.dumps(summary, indent=2))
    return summary
