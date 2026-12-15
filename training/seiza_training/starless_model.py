"""The starless model's trainer (`docs/design/ml-star-removal.md`): a
residual U-Net (`unet.ResidualUNet`) trained on the composites of a starless
bank (`starless_bank`) to give an image's starless image.

Two ways, compared on one bank:

- `fit`: the network reads the image, the catalogue fit's starless estimate
  and its stars' model, the noise and the stars' places, and corrects the
  estimate: it heals what the fit leaves (remnants, clipped cores, spikes,
  halos) and fills where stars were.
- `image`: the network reads the image, the noise and the stars' places
  alone, and corrects the image to its starless one.

Either starts as its baseline, since the U-Net's last layer starts at zero:
the fit's estimate, or the image itself. A tile is read on the scale of its
own noise, its sky level taken off (`level`, the median of its valid
pixels; `scale`, its noise map's median), and every plane but the stars'
places and the noise map is compressed by `asinh(x / ASINH)`, so a bright
star's core and the sky's noise both count. The noise map is read as its
ratio to `scale`, or that ratio's asinh (`Settings.compressed_noise`). The network gives a residual in that space; the
starless image is the baseline's compressed value plus it, taken back
through `sinh`.

The loss is a Charbonnier penalty on the compressed starless image against
its truth, over the window's valid pixels, weighted `STAR_WEIGHT` times
where the image and its truth differ by more than the noise (where stars
were), where the healing is learned. Validation is the same loss over fixed
batches of a validation bank, with the baseline's alone beside it.

Weighed so, a nebula's sharp edges and filaments count for a tenth of a
star's pixels, and a network may take a little of them out with the stars
cheaply. With `Settings.structure_weight` the loss weighs the sky's sharp
structure away from stars and galaxies (`sky_structure`) that many times
too, so that losing it costs as much as leaving a star.

A galaxy's light weighs as a star's, and the network may still take it: a
faint galaxy whole, or a galaxy's starlike nucleus where the fit took it
for a star and the network does not put it back. With
`Settings.galaxy_light_weight` the loss weighs the galaxies' places with no
star light over the noise (made galaxies' light over the noise, and the
clean sky's own) that many times more again. So weighed, a star on a galaxy
counts for less than the galaxy about it, and a network leaves a star
beside a galaxy rather than take the galaxy's light; with
`Settings.galaxy_light_stars` the stars on the galaxies are weighed up with
them.

A run with `layers` gives two planes more: the stars' halos and rings, and
their diffraction spikes, each the light the bank keeps apart for it, read
about zero through the same compression and penalised alike beside the
starless image (`LAYER_WEIGHT`). The input is then four layers that add back
to it (`layers`): the starless image, the halos, the spikes, and the stars'
cores and wings, which is what is left and carries their photon noise. Of
the halos, a chosen share goes back into the starless image and the rest
with the stars (`kept`), so halo reduction is a setting.

The spikes are sparse: a pixel near a bright star holds one on some
telescopes and not on most. A penalty that seeks the median leaves such a
pixel at zero until the network can tell where spikes run, which it learns
only by first leaning toward them, so the spike layer can be penalised as
squared error up to an error of its own (`Settings.spike_quadratic`, as the
Charbonnier penalty's epsilon) and weighed up (`Settings.spike_weight`).
Few windows show spikes over the noise, and the layer learns only once it
has seen some tens of thousands of them, so a share of every batch can be
drawn from those that do (`train`'s `spike_share`, `spiky_windows`), and
another from windows with bright stars and no spikes, so that a core with
no spikes about it is given no spikes' dip (`spikeless_share`,
`spikeless_windows`).

A galaxy is not a star. A bank's starless truth keeps them, real and made,
and with `Settings.galaxies` the network gives the galaxies' light as a
layer within the starless image (`GALAXY`), penalised where the bank knows
it (the made ones') and not within the clean sky's own galaxies, whose
light is not known apart from the sky's; a share of it moves to an output
of its own (`kept`). The points plane marks each catalogue star by its
light's share of the brightest's, so a faint star's mark is all but none;
with `Settings.marks` the network also reads where any star is marked
(`MARKS`), so an unmarked compact source can be told from a star.
The galaxies' layer is as sparse as the spikes': a made galaxy tops the
noise over some hundreds of a window's pixels on one window in ten, and a
penalty that seeks the median leaves the layer at zero. So its penalty can
be eased and weighed up as the spikes' is (`Settings.galaxy_quadratic`,
`Settings.galaxy_weight`), and a share of every batch drawn from the windows
whose made galaxies top the noise (`galaxy_share`, `galaxy_windows`).

Each tile is read about its own median and noise. A runtime reading a whole
image in tiles wants one level and noise for all of them, or the tiles
disagree where they meet; with `Settings.level_jitter` each tile is read
about a level and noise moved from its own as far as a whole image's are
from its tiles' (`jittered`).
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .noise_model import Prefetch
from .store import Store
from .unet import ResidualUNet, widened

# The planes each way reads, in order, of a starless bank's (`noise` is read
# as the ratio of the window's noise map to its median, `points` as it is).
READS = {"fit": ("input", "fit_starless", "fit_model", "noise", "points"),
         "image": ("input", "noise", "points")}
BASELINE = {"fit": "fit_starless", "image": "input"}
# Planes that hold no sky, read about zero rather than the sky's level.
SKYLESS = ("fit_model",)
# The compression: planes in units of the noise, through asinh(x / ASINH).
ASINH = 5.0
# Where the image and its truth differ by over the noise, the loss weighs
# this many times as much.
STAR_WEIGHT = 10.0
CHARBONNIER = 0.01
VALIDATION_STREAM = 1 << 20
# What a run stopped short keeps to go on from, beside its weights.
STATE = "state.pt"
# A run has collapsed when, having once come `COLLAPSE_GAIN` under its
# baseline on the validation batches, it stands within `COLLAPSE_MARGIN` of
# the baseline at `COLLAPSE_CHECKS` checks in a row: its network has died and
# gives the baseline back, as X43's did near the peak learning rate, and
# weight decay only shrinks it further. It is taken back to its best
# validation's weights and optimizer state with the learning rate halved, at
# most `COLLAPSE_RESTORES` times.
COLLAPSE_GAIN = 0.05
COLLAPSE_MARGIN = 0.005
COLLAPSE_CHECKS = 2
COLLAPSE_RESTORES = 4
# The planes of the stars' light a run with `layers` gives beside the
# starless image, as a starless bank keeps them, and how much each one's
# penalty weighs against the starless image's.
LAYERS = ("halos", "spikes")
LAYER_WEIGHT = 1.0
# The galaxies' layer: their light within the starless image, the
# network's last plane after `LAYERS`.
GALAXY = "galaxies"
# The most a starless image may hold over its image at a pixel, in units of
# the noise map there, as the runtime holds it (`held_to_image`).
ADDED_NOISE = 4.0
# A plane read from the points plane: 1 wherever a star is marked.
MARKS = "marks"
# A plane read from the fit's stars, which tells a pixel how much starlight
# lies about it from further off than the network reaches (a pixel's output
# depends on the input within about 100 px of it, at five levels): the fit
# model's light summed in `REACH_CELL` px cells, spread by (1 + (r /
# `REACH_CORE`)²)⁻¹ out to `REACH_RADIUS` px, brought back to the pixels
# bilinearly, and read as asinh(spread / (noise × `REACH_SOFT`)). Made over
# a whole window or image before it is cut into tiles (`reach_plane`).
REACH = "reach"
REACH_CELL = 8
REACH_CORE = 16.0
REACH_RADIUS = 512
REACH_SOFT = 1000.0
# A window shows spikes when its spike truth tops the noise over this many
# pixels.
SPIKY_PIXELS = 500
# A window without spikes has a bright star when its stars' light peaks this
# many times its noise.
BRIGHT_PEAK = 500.0
# A window shows galaxies when its made galaxies' light tops the noise over
# this many pixels (away from the clean sky's own galaxies).
GALAXY_PIXELS = 500
# The sky's sharp structure, which a starless image must keep (a nebula's
# edges and filaments, a galaxy's arms): where the truth's mean over the
# first box differs from its mean over the second by over `STRUCTURE_NOISE`
# times the noise, the second box all valid.
STRUCTURE_BOXES = (5, 65)
STRUCTURE_NOISE = 2.0


@dataclass(frozen=True)
class Settings:
    """What a run reads and how: `way` (`READS`), the tile's side, the
    network's width and levels, whether it gives the halos and spikes as
    layers of their own (`LAYERS`), and with them the spike layer's penalty:
    quadratic up to an error of `spike_quadratic` (compressed) and
    `spike_weight` times as heavy as the starless image's (the defaults are
    the penalty every other part has), whether a tile is read about a
    level and noise moved from its own in training (`jittered`), whether it
    gives the galaxies' light as a layer (`GALAXY`), with its penalty
    quadratic up to `galaxy_quadratic` and `galaxy_weight` times as heavy
    (as the spikes'), whether it reads where stars are marked (`MARKS`),
    whether it reads the starlight about each pixel from beyond its own
    reach (`REACH`, a run reading the fit), the dilations of the
    convolutions at the network's coarsest level that widen its own reach
    (`unet.Context`; none, about 100 px at five levels, and (2, 4) twice
    that), and whether it reads the noise
    map through asinh, as its other planes
    are compressed: a bright star raises the noise map about it, up to tens
    of thousands of times its median on a few windows, and read as it is,
    one such tile throws the network's output to thousands and its
    gradient to thousands of times its usual size. And how many times the
    loss weighs the sky's sharp structure away from stars and galaxies
    (`sky_structure`; 1, as the rest of the sky), and how many times more it
    weighs the galaxies' places with no star light (1, as stars'), and with
    `galaxy_light_stars` the stars on them too."""

    way: str = "fit"
    tile: int = 256
    width: int = 32
    levels: int = 5
    layers: bool = False
    spike_quadratic: float = CHARBONNIER
    spike_weight: float = LAYER_WEIGHT
    level_jitter: bool = False
    galaxies: bool = False
    marks: bool = False
    galaxy_quadratic: float = CHARBONNIER
    galaxy_weight: float = LAYER_WEIGHT
    compressed_noise: bool = False
    structure_weight: float = 1.0
    galaxy_light_weight: float = 1.0
    galaxy_light_stars: bool = False
    reach: bool = False
    context: tuple[int, ...] = ()

    @property
    def outputs(self) -> int:
        """The planes the network gives: the starless image's residual, each
        of `LAYERS` with `layers`, and the galaxies' with `galaxies`."""
        return 1 + len(self.channels)

    @property
    def channels(self) -> tuple[str, ...]:
        """The layers the network gives after the starless image's residual,
        in order."""
        return (LAYERS if self.layers else ()) + ((GALAXY,) if self.galaxies else ())

    @property
    def reads(self) -> tuple[str, ...]:
        """The planes the network reads, in order."""
        return READS[self.way] + ((MARKS,) if self.marks else ()) + ((REACH,) if self.reach else ())

    def network(self) -> ResidualUNet:
        """The run's network, untrained."""
        return ResidualUNet(inputs=len(self.reads), outputs=self.outputs, width=self.width, levels=self.levels,
                            context=self.context)

    def __post_init__(self) -> None:
        # A configuration read back from JSON gives a list.
        object.__setattr__(self, "context", tuple(self.context))
        if any(dilation < 1 for dilation in self.context):
            raise ValueError(f"dilations of {self.context} are not all pixels apart")
        if self.way not in READS:
            raise ValueError(f"a starless run reads one of {sorted(READS)}, not {self.way}")
        if self.tile % 2 ** (self.levels - 1):
            raise ValueError(f"a tile of {self.tile} is not a multiple of {2 ** (self.levels - 1)}")
        if self.galaxies and not self.layers:
            raise ValueError("a galaxies' layer is given with the stars' layers")
        for what, quadratic, weight in (("spike", self.spike_quadratic, self.spike_weight),
                                        ("galaxy", self.galaxy_quadratic, self.galaxy_weight)):
            if quadratic <= 0.0 or weight < 0.0:
                raise ValueError(f"a {what} penalty quadratic to {quadratic} and weighed {weight} times is not one")
        if not self.galaxies and (self.galaxy_quadratic, self.galaxy_weight) != (CHARBONNIER, LAYER_WEIGHT):
            raise ValueError("a galaxy penalty is set for a run that gives no galaxies' layer")
        if self.structure_weight <= 0.0:
            raise ValueError(f"the sky's structure weighed {self.structure_weight} times is not a weight")
        if self.galaxy_light_weight <= 0.0:
            raise ValueError(f"the galaxies' light weighed {self.galaxy_light_weight} times is not a weight")
        if self.galaxy_light_stars and self.galaxy_light_weight == 1.0:
            raise ValueError("the stars on the galaxies are weighed with the galaxies' light, which is not weighed up")
        if self.reach and "fit_model" not in READS[self.way]:
            raise ValueError(f"the starlight from beyond reach is read from the fit, which a run reading "
                             f"the {self.way} has not")


class Bank:
    """A starless bank's planes, memory-mapped, and its windows' records."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.done = json.loads((self.directory / "done.json").read_text())
        self.count = int(self.done["windows"])
        self.planes = {name: np.load(self.directory / f"{name}.npy", mmap_mode="r") for name in self.done["planes"]}
        self.records = json.loads((self.directory / "sources.json").read_text())


class Joined:
    """One plane of several banks read as one: window `index` of the whole
    is that of the bank it falls in, counted on from the banks before."""

    def __init__(self, parts: list[np.ndarray]) -> None:
        self.parts = parts
        self.starts = np.cumsum([0] + [len(part) for part in parts])
        self.shape = (int(self.starts[-1]), *parts[0].shape[1:])

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key: int | tuple) -> np.ndarray:
        index, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        index = int(index)
        if not 0 <= index < self.shape[0]:
            raise IndexError(f"window {index} of {self.shape[0]}")
        part = int(np.searchsorted(self.starts, index, side="right")) - 1
        return self.parts[part][(index - int(self.starts[part]), *rest)]


class Banks:
    """Several starless banks' windows drawn as one bank's: a plain bank
    and a sharpened one, say, so a share of the composites a run meets is
    sharpened. Their planes and window sides must be the same."""

    def __init__(self, directories: list[Path]) -> None:
        banks = [Bank(directory) for directory in directories]
        first = banks[0]
        for other in banks[1:]:
            if set(other.planes) != set(first.planes) \
                    or other.planes["input"].shape[1:] != first.planes["input"].shape[1:]:
                raise ValueError(f"{other.directory} holds other planes or windows than {first.directory}")
        self.directory = first.directory
        self.directories = [bank.directory for bank in banks]
        self.count = sum(bank.count for bank in banks)
        self.planes = {name: Joined([bank.planes[name][:bank.count] for bank in banks]) for name in first.planes}
        self.records = [record for bank in banks for record in bank.records[:bank.count]]


def compressed(plane: np.ndarray, level: float, scale: float) -> np.ndarray:
    return np.arcsinh((plane - level) / (scale * ASINH)).astype(np.float32)


def released(plane: np.ndarray, level: float, scale: float) -> np.ndarray:
    """`compressed`'s inverse."""
    return (np.sinh(plane) * scale * ASINH + level).astype(np.float32)


def reach_plane(fit_model: np.ndarray) -> np.ndarray:
    """The fit's starlight about each pixel, from near and far (`REACH`), in
    the fit model's units, over the whole of `fit_model` (a window, or an
    image before it is tiled): its positive light summed in `REACH_CELL` px
    cells, spread by (1 + (r / `REACH_CORE`)²)⁻¹ out to `REACH_RADIUS` px
    with nothing beyond the edges, and brought back to the pixels
    bilinearly, each cell's sum at its centre."""
    height, width = fit_model.shape
    cell = REACH_CELL
    rows, columns = -(-height // cell), -(-width // cell)
    light = np.zeros((rows * cell, columns * cell), np.float64)
    light[:height, :width] = np.clip(np.nan_to_num(fit_model, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    sums = light.reshape(rows, cell, columns, cell).sum(axis=(1, 3))
    radius = REACH_RADIUS // cell
    offsets = np.arange(-radius, radius + 1) * float(cell)
    kernel = 1.0 / (1.0 + (offsets[:, None] ** 2 + offsets[None, :] ** 2) / REACH_CORE ** 2)
    size = (rows + 2 * radius, columns + 2 * radius)
    spread = np.fft.irfft2(np.fft.rfft2(sums, size) * np.fft.rfft2(kernel, size), size)
    spread = np.clip(spread[radius:radius + rows, radius:radius + columns], 0.0, None)
    fine = torch.nn.functional.interpolate(torch.from_numpy(spread)[None, None], scale_factor=cell,
                                           mode="bilinear", align_corners=False)[0, 0].numpy()
    return fine[:height, :width].astype(np.float32)


def network_reads(planes: dict[str, np.ndarray], way: str, level: float | None = None,
                  scale: float | None = None, marks: bool = False, compressed_noise: bool = False,
                  reach: bool = False) -> tuple[list[np.ndarray], float, float]:
    """The planes a way's network reads, and the level and scale they are
    read on: by default the input's median, as a runtime knows it with no
    mask, and the noise map's median, or those given (a whole image's). A
    plane with sky is read less the level, a plane without (`SKYLESS`) as
    it is, both compressed; the noise map as its ratio to the scale, or with
    `compressed_noise` through asinh (`Settings.compressed_noise`). With
    `marks`, where the points plane marks a star, 1, after them (`MARKS`);
    with `reach`, the starlight about each pixel (`REACH`), from the planes'
    own `reach` plane, made over the whole window or image they were cut
    from, or else made from their fit model."""
    level = float(np.nanmedian(planes["input"])) if level is None else float(level)
    scale = (float(np.median(planes["noise"])) or 1.0) if scale is None else float(scale)
    read = []
    for name in READS[way]:
        if name == "noise":
            ratio = planes["noise"] / scale
            read.append(np.arcsinh(ratio).astype(np.float32) if compressed_noise else ratio)
        elif name == "points":
            read.append(planes["points"])
        else:
            read.append(compressed(planes[name], 0.0 if name in SKYLESS else level, scale))
    if marks:
        read.append((planes["points"] > 0).astype(np.float32))
    if reach:
        spread = planes[REACH] if REACH in planes else reach_plane(planes["fit_model"])
        read.append(np.arcsinh(spread / (scale * REACH_SOFT)).astype(np.float32))
    return read, level, scale


def jittered(level: float, scale: float, rng: np.random.Generator) -> tuple[float, float]:
    """A tile's `level` and `scale` (its median and noise) moved as a whole
    image's are from its tiles': over a nebula's bright parts the image's
    median lies up to tens of noise below a tile's own, in dark lanes a few
    above, and its noise a little either side. In noise units: two times
    in five near the tile's own (normal, 1.5), nine in twenty below it
    (1.5 to 60, evenly in the log), three in twenty above (1 to 8); the
    noise times a log-normal of 0.15."""
    pick = rng.random()
    if pick < 0.4:
        offset = rng.normal(0.0, 1.5)
    elif pick < 0.85:
        offset = -math.exp(rng.uniform(math.log(1.5), math.log(60.0)))
    else:
        offset = math.exp(rng.uniform(0.0, math.log(8.0)))
    return level + offset * scale, scale * math.exp(rng.normal(0.0, 0.15))


def example(bank: Bank, index: int, settings: Settings, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """A tile of window `index`: the network's planes, the baseline and the
    truth compressed, the loss's weights, and with `layers` each of `LAYERS`
    compressed about zero; flipped and turned at random, and with
    `level_jitter` read about a level and noise moved from its own."""
    side = bank.planes["input"].shape[1]
    tile = settings.tile
    top, left = (int(rng.integers(0, side - tile + 1)) for _ in range(2))
    cut = (index, slice(top, top + tile), slice(left, left + tile))
    planes = {name: np.asarray(bank.planes[name][cut], dtype=np.float32) for name in bank.planes}
    if settings.reach:
        # Over the whole window, so a tile hears of the stars beyond it.
        planes[REACH] = reach_plane(np.asarray(bank.planes["fit_model"][index], dtype=np.float32))[cut[1:]]
    valid = planes["valid"] > 0
    read, level, scale = network_reads(planes, settings.way, marks=settings.marks,
                                       compressed_noise=settings.compressed_noise, reach=settings.reach)
    if settings.level_jitter:
        read, level, scale = network_reads(planes, settings.way, *jittered(level, scale, rng),
                                           marks=settings.marks, compressed_noise=settings.compressed_noise,
                                           reach=settings.reach)
    baseline = compressed(planes[BASELINE[settings.way]], level, scale)
    truth = compressed(planes["starless"], level, scale)
    # Weighed up where stars were, and where galaxies are, made or the clean
    # sky's own: what a network must tell apart.
    starred = np.abs(planes["input"] - planes["starless"]) > planes["noise"]
    galactic = np.zeros_like(starred)
    if GALAXY in planes:
        galactic = (planes[GALAXY] > planes["noise"]) | (planes["galaxy_mask"] > 0)
    heavy = starred | galactic
    weight = valid.astype(np.float32) * (1.0 + (STAR_WEIGHT - 1.0) * heavy)
    if settings.galaxy_light_weight != 1.0:
        # And more where a galaxy's light is and no star's, which a network
        # may take for a star's; or where a galaxy's light is at all, so
        # that a star on it counts as much as the galaxy about it.
        weighed = galactic if settings.galaxy_light_stars else galactic & ~starred
        weight = weight * np.where(weighed, np.float32(settings.galaxy_light_weight), np.float32(1.0))
    if settings.structure_weight != 1.0:
        # And the sky's sharp structure away from them, which a network may
        # otherwise take out with the stars cheaply.
        sharp = ~heavy & sky_structure(planes["starless"], planes["noise"], valid)
        weight = weight * np.where(sharp, np.float32(settings.structure_weight), np.float32(1.0))
    extras = {"baseline": baseline, "truth": truth, "weight": weight}
    if settings.layers:
        extras.update({name: compressed(planes[name], 0.0, scale) for name in LAYERS})
    if settings.galaxies:
        extras[GALAXY] = compressed(planes[GALAXY], 0.0, scale)
        extras["galaxy_weight"] = (weight * (planes["galaxy_mask"] == 0)).astype(np.float32)
    stacked = np.stack(read + list(extras.values()))
    turns = int(rng.integers(0, 4))
    stacked = np.rot90(stacked, turns, axes=(1, 2))
    if rng.random() < 0.5:
        stacked = stacked[:, :, ::-1]
    stacked = np.ascontiguousarray(stacked, dtype=np.float32)
    found = {"planes": stacked[:len(read)]}
    found.update({key: stacked[len(read) + offset] for offset, key in enumerate(extras)})
    return found


def batch_from(bank: Bank, indices: np.ndarray, settings: Settings, rng: np.random.Generator) -> dict[str, torch.Tensor]:
    examples = [example(bank, int(index), settings, rng) for index in indices]
    return {key: torch.from_numpy(np.stack([found[key] for found in examples])) for key in examples[0]}


def spiky_windows(bank: Bank, pixels: int = SPIKY_PIXELS) -> np.ndarray:
    """The windows of `bank` whose spike truth tops the noise over at least
    `pixels` pixels, in order."""
    return np.array([index for index in range(bank.count)
                     if int((np.asarray(bank.planes["spikes"][index]) > np.asarray(bank.planes["noise"][index])).sum())
                     >= pixels], dtype=np.int64)


def spikeless_windows(bank: Bank, peak: float = BRIGHT_PEAK) -> np.ndarray:
    """The windows of `bank` whose spike truth nowhere tops the noise and
    whose stars' light peaks at least `peak` times the window's noise (its
    median), in order: bright stars with no spikes."""
    found = []
    for index in range(bank.count):
        noise = np.asarray(bank.planes["noise"][index])
        if (np.asarray(bank.planes["spikes"][index]) > noise).any():
            continue
        light = np.asarray(bank.planes["input"][index]) - np.asarray(bank.planes["starless"][index])
        if float(light.max()) >= peak * float(np.median(noise)):
            found.append(index)
    return np.array(found, dtype=np.int64)


def galaxy_windows(bank: Bank, pixels: int = GALAXY_PIXELS) -> np.ndarray:
    """The windows of `bank` whose made galaxies' light tops the noise over
    at least `pixels` valid pixels away from the clean sky's own galaxies,
    in order."""
    found = []
    for index in range(bank.count):
        over = ((np.asarray(bank.planes[GALAXY][index]) > np.asarray(bank.planes["noise"][index]))
                & (np.asarray(bank.planes["valid"][index]) > 0) & (np.asarray(bank.planes["galaxy_mask"][index]) == 0))
        if int(over.sum()) >= pixels:
            found.append(index)
    return np.array(found, dtype=np.int64)


def drawn(count: int | np.ndarray, picks: list[tuple[np.ndarray, float]], batch: int,
          rng: np.random.Generator) -> np.ndarray:
    """A batch's windows: of each of `picks`, (windows, share), that share
    of the batch (rounded) from those windows, the rest from all `count`
    (or from the windows `count` lists); with no shares, as every run
    before drew them."""
    pool = None if isinstance(count, int) else np.asarray(count)

    def rest_of(n: int) -> np.ndarray:
        return rng.integers(0, count, n) if pool is None else pool[rng.integers(0, len(pool), n)]

    some = [(windows, round(share * batch)) for windows, share in picks if len(windows) and round(share * batch)]
    if not some:
        return rest_of(batch)
    rest = batch - sum(n for _, n in some)
    if rest < 0:
        raise ValueError(f"shares of {[share for _, share in picks]} take more than a batch of {batch}")
    return np.concatenate([rest_of(rest)] + [rng.choice(windows, n) for windows, n in some])


def bright_windows(bank: Bank, peak: float) -> np.ndarray:
    """The windows of `bank` whose stars' light (the input less the
    starless truth) peaks past `peak` times the window's noise (its
    median), in order. Banks before version 7 hold a few whose made stars
    are thousands of times brighter than their stacks allow
    (`starless_bank.PEAK_OVER_CLIP`), and the fit's hole under one can
    throw a fit-first run."""
    found = []
    for index in range(bank.count):
        light = np.asarray(bank.planes["input"][index], dtype=np.float64) - bank.planes["starless"][index]
        if float(light.max()) > peak * float(np.median(np.asarray(bank.planes["noise"][index]))):
            found.append(index)
    return np.array(found, dtype=np.int64)


def loss_of(model: torch.nn.Module, batch: dict[str, torch.Tensor], settings: Settings | None = None
            ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """The run's loss on `batch`, its baseline's (the residual 0, and no
    halos or spikes), and their parts, detached: the starless image's
    penalty and, with layers, each of its `channels`' (before its weight),
    each beside its baseline's (`<part>_baseline`). The spike and galaxy
    layers' penalties and weights are `settings`' (the others' without);
    the galaxies' layer is penalised by its own weights (`galaxy_weight`)."""
    settings = settings or Settings()
    out = model(batch["planes"])

    def penalty(estimate: torch.Tensor, truth: torch.Tensor, quadratic: float = CHARBONNIER,
                weight: torch.Tensor = batch["weight"]) -> torch.Tensor:
        # Charbonnier, quadratic up to `quadratic`; less its own floor and
        # plus the usual one, so every part reads from the same floor.
        return ((weight * (torch.sqrt((estimate - truth) ** 2 + quadratic**2) - quadratic + CHARBONNIER)).sum()
                / weight.sum().clamp_min(1.0))

    run = penalty(batch["baseline"] + out[:, 0], batch["truth"])
    base = penalty(batch["baseline"], batch["truth"]).detach()
    parts = {"starless": run.detach(), "starless_baseline": base}
    names = settings.channels if settings.outputs == out.shape[1] else LAYERS[:out.shape[1] - 1]
    for channel, name in enumerate(names, start=1):
        quadratic, heavy = {"spikes": (settings.spike_quadratic, settings.spike_weight),
                            GALAXY: (settings.galaxy_quadratic, settings.galaxy_weight)}.get(
                                name, (CHARBONNIER, LAYER_WEIGHT))
        weight = batch["galaxy_weight"] if name == GALAXY else batch["weight"]
        part = penalty(out[:, channel], batch[name], quadratic, weight)
        part_base = penalty(torch.zeros_like(batch[name]), batch[name], quadratic, weight).detach()
        parts[name], parts[f"{name}_baseline"] = part.detach(), part_base
        run = run + heavy * part
        base = base + heavy * part_base
    return run, base, parts


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_directory(store: Store, name: str) -> Path:
    return store.root / "models" / "starless" / name


def collapsed(checks: list[tuple[float, float]]) -> bool:
    """Whether a run whose validation checks since it was last taken back
    were `checks`, each (validation, its baseline), has collapsed: it came
    `COLLAPSE_GAIN` under its baseline once, and its last `COLLAPSE_CHECKS`
    stand within `COLLAPSE_MARGIN` of it."""
    if len(checks) < COLLAPSE_CHECKS:
        return False
    learned = any(found <= (1.0 - COLLAPSE_GAIN) * baseline for found, baseline in checks)
    returned = all(found >= (1.0 - COLLAPSE_MARGIN) * baseline for found, baseline in checks[-COLLAPSE_CHECKS:])
    return learned and returned


def train(store: Store, *, name: str, bank: Path, validation_bank: Path | None, settings: Settings,
          steps: int = 10_000, batch: int = 8, learning_rate: float = 3e-4, seed: int = 0, log_every: int = 250,
          checkpoint_every: int = 1000, validation_batches: int = 8, where: torch.device | None = None,
          init_from: str | None = None, spike_share: float = 0.0, spikeless_share: float = 0.0,
          galaxy_share: float = 0.0, skip_peak: float = 0.0, more_banks: tuple[Path, ...] = (),
          validation_seed: int | None = None, stop_at: int | None = None,
          resume: str | None = None, batch_threads: int = 4) -> dict[str, Any]:
    """Train a starless run on `bank` and keep it under
    `STORE/models/starless/<name>/`: its weights, its configuration and
    its log of the loss, the validation loss and the baseline's. With
    `more_banks`, their windows are drawn as the bank's own (`Banks`). With
    `spike_share`, that share of every batch is drawn from the windows that
    show spikes (`spiky_windows`); with `spikeless_share`, that share from
    those with bright stars and no spikes (`spikeless_windows`); with
    `galaxy_share`, that share from those with made galaxies
    (`galaxy_windows`). With `skip_peak`, the windows whose stars peak past
    that many times their noise are drawn for nothing (`bright_windows`).
    With `init_from`, the run starts from that run's weights: with a context
    block that run lacks, or wider (`widened`), it starts as that run. The
    validation batches are drawn with `validation_seed` (default
    `seed`): one validation seed for runs of several seeds checks them all
    on the same windows, so their losses can be set side by side.

    With `stop_at`, the run stops after that step of its `steps` and keeps
    what it needs to go on (`state.pt`). With `resume`, the run `resume` so
    stopped goes on under `name`, at its next step; the two must ask for the
    same training. One seed does not give one run: on a CUDA device two
    runs of a seed part by rounding within a few thousand steps and can end
    in different optima, so a run picked by how it stood at `stop_at` must
    go on, not start again.

    Batches are built ahead on `batch_threads` threads (0: each in its
    step). A step's batch is drawn from its own generator, so it is the same
    batch whatever the threads, and the threads are not part of the run's
    configuration."""
    if stop_at is not None and not (0 < stop_at <= steps and stop_at % log_every == 0):
        raise ValueError(f"a run of {steps} steps logged every {log_every} cannot stop at {stop_at}")
    if resume and init_from:
        raise ValueError("a resumed run has its weights already")
    for share, needs in ((spike_share, settings.layers), (spikeless_share, settings.layers),
                         (galaxy_share, settings.galaxies)):
        if not 0.0 <= share <= 1.0 or (share and not needs):
            raise ValueError(f"a share of {share} of windows is not one for this run")
    if spike_share + spikeless_share + galaxy_share > 1.0:
        raise ValueError(f"shares of {spike_share}, {spikeless_share} and {galaxy_share} take more than a batch")
    where = where or device()
    torch.manual_seed(seed)
    train_bank = Banks([bank, *more_banks]) if more_banks else Bank(bank)
    none = np.zeros(0, dtype=np.int64)
    spiky = spiky_windows(train_bank) if spike_share else none
    spikeless = spikeless_windows(train_bank) if spikeless_share else none
    galactic = galaxy_windows(train_bank) if galaxy_share else none
    skipped = bright_windows(train_bank, skip_peak) if skip_peak else none
    pool: int | np.ndarray = train_bank.count
    if len(skipped):
        pool = np.setdiff1d(np.arange(train_bank.count), skipped)
        spiky, spikeless, galactic = (np.setdiff1d(windows, skipped) for windows in (spiky, spikeless, galactic))
    for share, windows, kind in ((spike_share, spiky, "with spikes"),
                                 (spikeless_share, spikeless, "with bright stars and no spikes"),
                                 (galaxy_share, galactic, "with made galaxies")):
        if share and not len(windows):
            raise ValueError(f"{bank} has no windows {kind} to draw a share from")
    held = Bank(validation_bank) if validation_bank else None
    model = settings.network().to(where)
    directory = run_directory(store, name)
    directory.mkdir(parents=True, exist_ok=True)
    if init_from:
        weights = torch.load(run_directory(store, init_from) / "weights.pt", map_location=where)
        # A wider run goes on from a narrower one, which it starts as.
        if weights["first.0.weight"].shape[0] < settings.width:
            weights = widened(weights, model)
        found = model.load_state_dict(weights, strict=False)
        # A run with context goes on from one without, which it starts as.
        absent = [key for key in found.missing_keys if not key.startswith("context.")]
        if absent or found.unexpected_keys:
            raise ValueError(f"{init_from} is another network: it lacks {absent} and has {found.unexpected_keys}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=learning_rate, total_steps=steps,
                                                   pct_start=0.05)
    config = {"name": name, "settings": asdict(settings), "bank": str(bank),
              "more_banks": [str(more) for more in more_banks],
              "validation_bank": str(validation_bank) if validation_bank else None, "steps": steps, "batch": batch,
              "learning_rate": learning_rate, "seed": seed,
              "validation_seed": seed if validation_seed is None else validation_seed,
              "init_from": init_from, "reads": settings.reads,
              "asinh": ASINH, "star_weight": STAR_WEIGHT, "windows": train_bank.count,
              "layers": list(settings.channels), "layer_weight": LAYER_WEIGHT,
              "spike_share": spike_share, "spiky_windows": len(spiky), "spikeless_share": spikeless_share,
              "spikeless_windows": len(spikeless), "galaxy_share": galaxy_share, "galaxy_windows": len(galactic),
              "skip_peak": skip_peak, "skipped_windows": [int(index) for index in skipped],
              "parameters": sum(p.numel() for p in model.parameters())}
    state: dict[str, Any] | None = None
    if resume:
        state = torch.load(run_directory(store, resume) / STATE, map_location=where)
        asked = {key: value for key, value in config.items() if key != "name"}
        kept = {key: value for key, value in state["config"].items() if key != "name"}
        # As JSON, which is how a run's configuration is read back.
        if json.loads(json.dumps(asked)) != json.loads(json.dumps(kept)):
            differ = sorted(key for key in asked.keys() | kept.keys() if asked.get(key) != kept.get(key))
            raise ValueError(f"{resume} was trained with other {', '.join(differ)}")
    (directory / "config.json").write_text(json.dumps(config, indent=2))
    checks = []
    if held is not None and held.count:
        for index in range(validation_batches):
            rng = np.random.default_rng([seed if validation_seed is None else validation_seed,
                                         VALIDATION_STREAM, index])
            checks.append(batch_from(held, rng.integers(0, held.count, batch), settings, rng))

    def validation() -> dict[str, float]:
        totals: dict[str, float] = {}
        with torch.no_grad():
            for found in checks:
                moved = {key: value.to(where) for key, value in found.items()}
                run_loss, base_loss, parts = loss_of(model, moved, settings)
                for key, value in [("validation", float(run_loss)), ("validation_baseline", float(base_loss))] \
                        + [(f"validation_{part}", float(value)) for part, value in parts.items()]:
                    totals[key] = totals.get(key, 0.0) + value / len(checks)
        return totals

    history, began = [], time.monotonic()
    running: dict[str, float] = {}
    # The best validation so far, (validation, baseline, step, weights,
    # optimizer state); the checks since the run was last taken back to it;
    # each time it was; and the learning rates the schedule started from.
    best: tuple[float, float, int, dict[str, Any], dict[str, Any]] | None = None
    since: list[tuple[float, float]] = []
    restores: list[dict[str, Any]] = []
    rates = [{key: group[key] for key in ("initial_lr", "max_lr", "min_lr")} for group in optimizer.param_groups]
    first, last = 1, steps if stop_at is None else stop_at
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        first, history, best, since, restores = (state["step"] + 1, state["history"], state["best"],
                                                 state["since"], state["restores"])
        if first > last:
            raise ValueError(f"{resume} is at step {first - 1} already")
        began -= history[-1]["seconds"]
        print(f"starless {name}: going on from {resume} at step {first - 1}", flush=True)

    def made(step: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng([seed, step])
        chosen = drawn(pool, [(spiky, spike_share), (spikeless, spikeless_share),
                              (galactic, galaxy_share)], batch, rng)
        return batch_from(train_bank, chosen, settings, rng)

    source = Prefetch(made, 2 * batch_threads, batch_threads, start=first - 1) if batch_threads > 0 else None
    try:
        for step in range(first, last + 1):
            found = source.get() if source else made(step)
            moved = {key: value.to(where) for key, value in found.items()}
            run_loss, base_loss, parts = loss_of(model, moved, settings)
            optimizer.zero_grad(set_to_none=True)
            run_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            for key, value in [("loss", float(run_loss)), ("baseline", float(base_loss))] \
                    + [(f"loss_{part}", float(value)) for part, value in parts.items()]:
                running[key] = running.get(key, 0.0) + value
            if step % log_every == 0 or step == steps:
                window = log_every if step % log_every == 0 else step % log_every
                entry: dict[str, float] = {"step": step}
                entry.update({key: value / window for key, value in running.items()})
                entry["seconds"] = round(time.monotonic() - began, 1)
                if checks:
                    entry.update(validation())
                    check = (entry["validation"], entry["validation_baseline"])
                    since.append(check)
                    if best is None or check[0] < best[0]:
                        best = (*check, step, copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict()))
                    if best is not None and collapsed(since) and len(restores) < COLLAPSE_RESTORES:
                        model.load_state_dict(best[3])
                        optimizer.load_state_dict(best[4])
                        scale = 0.5 ** (len(restores) + 1)
                        for group, rate in zip(optimizer.param_groups, rates):
                            group.update({key: value * scale for key, value in rate.items()})
                        restores.append({"step": step, "back_to": best[2], "rate_scale": scale})
                        entry["restored_to"] = best[2]
                        since = [best[:2]]
                        print(f"starless {name}: collapsed at step {step}, back to step {best[2]}'s weights "
                              f"with the learning rate times {scale}", flush=True)
                history.append(entry)
                shown = "".join(f", {part} {entry[f'validation_{part}']:.4f} ({entry[f'validation_{part}_baseline']:.4f})"
                                for part in ("starless", *settings.channels)) if settings.layers and checks else ""
                print(f"starless {name}: step {step} loss {entry['loss']:.4f} (baseline {entry['baseline']:.4f})"
                      + (f", validation {entry['validation']:.4f} (baseline {entry['validation_baseline']:.4f})"
                         if checks else "") + shown + f" ({entry['seconds']:.0f} s)", flush=True)
                running = {}
            if step % checkpoint_every == 0 or step == last:
                torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()},
                           directory / "weights.tmp")
                (directory / "weights.tmp").replace(directory / "weights.pt")
    finally:
        if source:
            source.close()
    if last < steps:
        torch.save({"config": config, "step": last, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(), "history": history, "best": best, "since": since,
                    "restores": restores}, directory / "state.tmp")
        (directory / "state.tmp").replace(directory / STATE)
    record = {"config": config, "history": history, "restores": restores}
    (directory / "run.json").write_text(json.dumps(record, indent=2))
    return record


def starless(model: torch.nn.Module, planes: dict[str, np.ndarray], settings: Settings,
             where: torch.device | None = None) -> np.ndarray:
    """A window's starless image from a trained `model`, its planes as a
    bank keeps them, read as one tile (its side a multiple of the network's
    `multiple`)."""
    return layers(model, planes, settings, where)["starless"]


def layers(model: torch.nn.Module, planes: dict[str, np.ndarray], settings: Settings,
           where: torch.device | None = None, level: float | None = None,
           scale: float | None = None, held: bool = False) -> dict[str, np.ndarray]:
    """A window's layers from a trained `model`, which add back to its input:
    the starless image, the halos and rings, the diffraction spikes (both
    none from a run without `layers`), and the stars' cores and wings
    (`stars`, what is left, with the stars' photon noise); and of the
    starless image, the galaxies' light (`GALAXY`, none from a run without
    `galaxies`). Read about the window's own level and noise, or those given
    (`network_reads`). A run with `reach` reads the planes' `reach` plane,
    which a tile cut from a whole image takes from the whole image's
    (`reach_plane`), or else one made from the window's own fit. `held`
    holds the starless image to the input as the runtime does
    (`held_to_image`)."""
    where = where or next(model.parameters()).device
    read, level, scale = network_reads(planes, settings.way, level, scale, marks=settings.marks,
                                       compressed_noise=settings.compressed_noise, reach=settings.reach)
    baseline = compressed(planes[BASELINE[settings.way]], level, scale)
    with torch.no_grad():
        out = model(torch.from_numpy(np.stack(read)[None].astype(np.float32)).to(where))[0].cpu().numpy()
    found = {"starless": released(baseline + out[0], level, scale)}
    for name in (*LAYERS, GALAXY):
        channel = 1 + settings.channels.index(name) if name in settings.channels else None
        found[name] = (released(out[channel], 0.0, scale) if channel is not None
                       else np.zeros_like(found["starless"]))
    if held:
        found = held_to_image(found, planes["input"], planes["noise"])
    found["stars"] = (planes["input"] - found["starless"] - sum(found[name] for name in LAYERS)).astype(np.float32)
    return found


def held_to_image(found: dict[str, np.ndarray], image: np.ndarray, noise: np.ndarray) -> dict[str, np.ndarray]:
    """`layers`' starless image held to `image` and `ADDED_NOISE` times its
    noise map `noise` (the map's median where it has no positive value), as
    the runtime holds it: stars only add light. What it holds over that comes
    off the galaxies' positive part first, then off the starless image
    alone; a pixel the image does not cover is left as it is."""
    finite = np.isfinite(noise) & (noise > 0)
    scale = float(np.median(np.where(np.isfinite(noise), noise, 0.0)))
    most = image + ADDED_NOISE * np.where(finite, noise, scale)
    with np.errstate(invalid="ignore"):
        excess = np.where(np.isfinite(image) & (found["starless"] > most), found["starless"] - most, 0.0)
    held = dict(found)
    held["starless"] = (found["starless"] - excess).astype(np.float32)
    if GALAXY in found:
        galaxies = found[GALAXY]
        held[GALAXY] = (galaxies - np.minimum(excess, np.maximum(galaxies, 0.0))).astype(np.float32)
    return held


def kept(found: dict[str, np.ndarray], halo_kept: float, galaxy_kept: float = 1.0) -> dict[str, np.ndarray]:
    """`layers`' as a user takes them, with `halo_kept` (0 to 1) of the
    halos left in the starless image and the rest with the stars, and
    `galaxy_kept` of the galaxies left in it and the rest an output of their
    own: the starless image, the stars (cores, wings and the halos' other
    share), the spikes and the galaxies taken out, which still add back to
    the input."""
    for share, what in ((halo_kept, "halos"), (galaxy_kept, "galaxies")):
        if not 0.0 <= share <= 1.0:
            raise ValueError(f"the share of the {what} kept is between 0 and 1, not {share}")
    galaxies = found.get(GALAXY, np.zeros_like(found["starless"]))
    return {"starless": (found["starless"] + halo_kept * found["halos"]
                         - (1.0 - galaxy_kept) * galaxies).astype(np.float32),
            "stars": (found["stars"] + (1.0 - halo_kept) * found["halos"]).astype(np.float32),
            "spikes": found["spikes"], GALAXY: ((1.0 - galaxy_kept) * galaxies).astype(np.float32)}


def load_run(store: Store, name: str, where: torch.device | None = None) -> tuple[ResidualUNet, Settings]:
    """A starless run's network, with its weights, and its settings."""
    directory = run_directory(store, name)
    config = json.loads((directory / "config.json").read_text())
    settings = Settings(**config["settings"])
    model = settings.network()
    model.load_state_dict(torch.load(directory / "weights.pt", map_location="cpu"))
    return model.to(where or device()).eval(), settings


# Where a star buried the sky's noise, a network trained to the median gives
# a smooth fill. After it, noise to match is drawn there (`filled`). A
# starless image's grain is read as its variance about a 3 px box mean over a
# `FILL_WINDOW` px box, against that variance's median over `FILL_BLOCK` px
# blocks of the same image: where it falls short by `FILL_START` of it or more
# (fully from `FILL_FULL`), what it lacks of the image's own noise (read the
# same way, about a `FILL_BLUR` px box mean) is drawn, shaped to its grain
# (its neighbouring pixels' correlation, read where nothing is lacking), and
# the same is taken out of the stars layer, so the layers still add to the
# image. Nothing but the image is read: a noise map is raised about a bright
# star by the star itself (23 times the sky's at one core), and a network's
# fill keeps blotches of 5 to 10 px that a wider box reads as noise, though
# its grain is gone.
FILL_BLUR = 9
FILL_WINDOW = 15
FILL_BLOCK = 96
FILL_START = 0.3
FILL_FULL = 0.5


def box_mean(plane: np.ndarray, size: int) -> np.ndarray:
    """Each pixel's mean over the `size` × `size` box about it (size odd),
    over the part of the box within the plane."""
    half = size // 2
    padded = np.pad(np.asarray(plane, dtype=np.float64), ((half + 1, half), (half + 1, half)))
    ones = np.pad(np.ones(plane.shape), ((half + 1, half), (half + 1, half)))
    sums = padded.cumsum(0).cumsum(1)
    counts = ones.cumsum(0).cumsum(1)

    def boxed(table: np.ndarray) -> np.ndarray:
        return (table[size:, size:] - table[:-size, size:] - table[size:, :-size] + table[:-size, :-size])

    return boxed(sums) / boxed(counts)


def sky_structure(truth: np.ndarray, noise: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Where a starless truth has sharp structure (`STRUCTURE_BOXES`,
    `STRUCTURE_NOISE`): its mean over a small box differs from that over a
    large one by over that many times the noise, or does within the small
    box (on an edge itself the two means meet), the large box all valid (an
    edge of the valid pixels is no structure)."""
    small, large = STRUCTURE_BOXES
    truth = np.asarray(truth, dtype=np.float64)
    sharp = np.abs(box_mean(truth, small) - box_mean(truth, large)) > STRUCTURE_NOISE * noise
    return (box_mean(sharp, small) > 0) & (box_mean(~np.asarray(valid, dtype=bool), large) == 0)


def local_noise(plane: np.ndarray, blur: int = FILL_BLUR) -> np.ndarray:
    """A plane's local noise variance: its variance about a `blur` box mean
    over a `FILL_WINDOW` box, scaled for what the box mean takes of white
    noise."""
    away = plane - box_mean(plane, blur)
    return box_mean(away**2, FILL_WINDOW) / (1.0 - 1.0 / blur**2)


def block_median(plane: np.ndarray, where: np.ndarray | None = None, block: int = FILL_BLOCK) -> np.ndarray:
    """Each pixel's block's median over the pixels `where` marks (all when
    None), the blocks `block` px a side (the last of each row and column
    taking what is left), smoothed over a block; a block with under a
    quarter of its pixels marked takes the median of the others."""
    height, width = plane.shape
    rows = list(range(0, height, block))
    columns = list(range(0, width, block))
    found = np.empty(plane.shape)
    for top in rows:
        for left in columns:
            part = plane[top:top + block, left:left + block]
            marked = np.isfinite(part) if where is None else np.isfinite(part) & where[top:top + block,
                                                                                       left:left + block]
            values = part[marked]
            found[top:top + block, left:left + block] = np.median(values) if values.size >= part.size / 4 \
                else np.nan
    found = np.where(np.isfinite(found), found, np.nanmedian(found) if np.isfinite(found).any() else 0.0)
    return box_mean(found, block | 1)


def grain(plane: np.ndarray, where: np.ndarray) -> tuple[float, float]:
    """The correlation of neighbouring pixels of a plane's noise, across and
    down, read where `where` marks, about a `FILL_BLUR` box mean."""
    away = plane - box_mean(plane, FILL_BLUR)
    found = []
    for axis in (1, 0):
        a, b = (away[:, :-1], away[:, 1:]) if axis == 1 else (away[:-1, :], away[1:, :])
        both = (where[:, :-1] & where[:, 1:]) if axis == 1 else (where[:-1, :] & where[1:, :])
        if both.sum() < 100:
            found.append(0.0)
            continue
        found.append(float(np.clip(np.corrcoef(a[both], b[both])[0, 1], 0.0, 0.45)))
    return found[0], found[1]


def grained(shape: tuple[int, int], across: float, down: float, rng: np.random.Generator) -> np.ndarray:
    """Noise of unit variance whose neighbouring pixels correlate by `across`
    and `down`: white noise through a [c, 1, c] kernel each way."""
    noise = rng.standard_normal((shape[0] + 2, shape[1] + 2))
    for axis, rho in ((1, across), (0, down)):
        c = (1.0 - np.sqrt(1.0 - 2.0 * rho**2)) / (2.0 * rho) if rho > 1e-6 else 0.0
        noise = (noise + c * (np.roll(noise, 1, axis) + np.roll(noise, -1, axis))) / np.sqrt(1.0 + 2.0 * c**2)
    return noise[1:-1, 1:-1]


def filled(image: np.ndarray, starless: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A starless image with noise drawn where it lacks it (`FILL_*`), and
    the stars layer that adds back to `image` with it."""
    starless64 = np.nan_to_num(np.asarray(starless, dtype=np.float64))
    fine = local_noise(starless64, 3)
    # The image's own grain, read twice: the second time away from where the
    # first found it lacking, so a wide fill does not lower its own measure.
    quiet = None
    for _ in range(2):
        lacking = np.clip(1.0 - fine / np.maximum(block_median(fine, quiet), 1e-30), 0.0, 1.0)
        lacking = box_mean(lacking, FILL_WINDOW)
        quiet = lacking < FILL_START / 2
    ramp = np.clip((lacking - FILL_START) / (FILL_FULL - FILL_START), 0.0, 1.0)
    variance = block_median(local_noise(starless64), quiet)
    across, down = grain(starless64, lacking < 0.2)
    drawn = grained(starless64.shape, across, down, np.random.default_rng(seed))
    out = starless64 + drawn * np.sqrt(ramp * lacking * np.maximum(variance, 0.0))
    out = np.where(np.isfinite(starless), out, starless).astype(np.float32)
    return out, (np.asarray(image, dtype=np.float64) - out).astype(np.float32)


def measures(estimate: np.ndarray, planes: dict[str, np.ndarray]) -> dict[str, float | None]:
    """How an estimate of a window's starless image meets its truth, over
    its valid pixels and in units of its noise map's median: the error's
    root mean square where stars were (where the input and the truth differ
    by more than the noise) and on the sky elsewhere; its mean on the stars'
    cores (their light over ten times the noise: below 0 a hole, above a
    remnant); and the share of the stars' light left in the estimate. A
    bright core's error is thousands of times the noise, so beside these,
    the mean absolute error as the trainer reads images (`network_reads`'
    asinh, closer to a stretched image's eye) where stars were and on the
    sky; and how much of the truth's noise the estimate keeps where stars
    were (its local noise over the truth's: under 1 a smooth fill). Where a
    bank holds galaxies: how much of the made galaxies' light the estimate
    keeps (the scale of their light that best meets what it holds over the
    truth without them, where their light tops the noise; 1 all, 0 none),
    and the error's root mean square within the clean sky's own galaxies.
    And the error's root mean square over the sky's sharp structure
    (`sky_structure`) away from stars' light (4 px) and galaxies (15 px):
    a nebula's edges, which a run may take out with the stars."""
    scale = float(np.median(planes["noise"])) or 1.0
    level = float(np.nanmedian(planes["input"]))
    valid = planes["valid"] > 0
    light = planes["input"].astype(np.float64) - planes["starless"]
    stars = valid & (np.abs(light) > planes["noise"])
    cores = valid & (light > 10.0 * planes["noise"])
    sky = valid & ~stars
    error = (estimate.astype(np.float64) - planes["starless"]) / scale
    seen = np.abs(compressed(estimate, level, scale) - compressed(planes["starless"], level, scale))

    def rms(where: np.ndarray) -> float | None:
        return float(np.sqrt(np.mean(error[where] ** 2))) if where.any() else None

    def stretched(where: np.ndarray) -> float | None:
        return float(np.mean(seen[where])) if where.any() else None

    total = float(light[stars].sum())
    kept = None
    if stars.any():
        truth_noise = float(np.mean(local_noise(np.asarray(planes["starless"], dtype=np.float64), 3)[stars]))
        if truth_noise > 0:
            kept = math.sqrt(float(np.mean(local_noise(np.nan_to_num(estimate.astype(np.float64)), 3)[stars]))
                             / truth_noise)
    out = {"stars_rms": rms(stars), "sky_rms": rms(sky),
           "cores_mean": float(error[cores].mean()) if cores.any() else None,
           "light_left": float((error[stars] * scale).sum()) / total if total > 0 else None,
           "stars_stretched": stretched(stars), "sky_stretched": stretched(sky), "noise_kept": kept}
    away = sky & (box_mean(stars, 9) == 0)
    if GALAXY in planes:
        away &= box_mean((planes[GALAXY] > 0.01 * planes["noise"]) | (planes["galaxy_mask"] > 0), 31) == 0
    out["structure_rms"] = rms(away & sky_structure(planes["starless"], planes["noise"], valid))
    if GALAXY in planes:
        galaxies = planes[GALAXY].astype(np.float64)
        made = valid & (galaxies > planes["noise"]) & (planes["galaxy_mask"] == 0)
        held = estimate.astype(np.float64) - (planes["starless"] - galaxies)
        power = float((galaxies[made] ** 2).sum())
        out["galaxies_kept"] = float((held[made] * galaxies[made]).sum()) / power if made.any() else None
        out["real_galaxies_rms"] = rms(valid & (planes["galaxy_mask"] > 0))
    return out


def layer_measures(found: dict[str, np.ndarray], planes: dict[str, np.ndarray],
                   names: tuple[str, ...] = LAYERS) -> dict[str, float | None]:
    """How a run's halos and spikes (`layers`) meet the bank's, in units of
    the noise map's median, over the valid pixels: for each, the error's
    root mean square where the truth's light tops the noise; how much of
    the truth the layer holds there, as the scale of the truth that best
    meets it (1 all, 0 none); and the error's root mean square where the
    truth holds under a tenth of the noise (light put in the layer that is
    not its own: the sky, the nebula or the stars'). A spike's light is
    signed, as the vanes take from the core the light they throw out along
    the spikes; the dip at the core is not what shows, and is read by
    neither. `names` are the layers read; the galaxies' is read away from
    the clean sky's own galaxies."""
    scale = float(np.median(planes["noise"])) or 1.0
    out: dict[str, float | None] = {}
    for name in names:
        valid = planes["valid"] > 0
        if name == GALAXY:
            valid &= planes["galaxy_mask"] == 0
        truth = planes[name].astype(np.float64)
        estimate = found[name].astype(np.float64)
        inside = valid & (truth > planes["noise"])
        outside = valid & (np.abs(truth) < 0.1 * planes["noise"])
        power = float((truth[inside] ** 2).sum())
        out[f"{name}_rms"] = float(np.sqrt(np.mean(((estimate - truth)[inside] / scale) ** 2))) \
            if inside.any() else None
        out[f"{name}_found"] = float((estimate[inside] * truth[inside]).sum()) / power if inside.any() else None
        out[f"{name}_stray"] = float(np.sqrt(np.mean(((estimate - truth)[outside] / scale) ** 2))) \
            if outside.any() else None
    return out


def mean_of(found: list[dict[str, float | None]]) -> dict[str, dict[str, float | None]]:
    """Each measure's median and mean over the windows that have it: the
    median, as a few windows' bright cores can carry the mean."""
    out: dict[str, dict[str, float | None]] = {"median": {}, "mean": {}}
    for key in (found[0] if found else {}):
        values = [entry[key] for entry in found if entry[key] is not None]
        out["median"][key] = float(np.median(values)) if values else None
        out["mean"][key] = float(np.mean(values)) if values else None
    return out


def evaluate(store: Store, name: str, bank: Path, *, count: int = 64, sheet_rows: int = 6,
             where: torch.device | None = None) -> dict[str, Any]:
    """A run's `measures` on `count` windows of a bank, evenly spread, beside
    its baseline's and those of its output with noise drawn where it lacks
    it (`filled`), over all and by telescope kind; and a sheet of the first
    `sheet_rows` of them: the input, the baseline, the network, the network
    filled, the truth and the filled output's stars layer, stretched alike.
    A run with `layers` is measured on its halos and spikes too
    (`layer_measures`), and its sheet shows them beside the bank's, its
    stars layer then the cores and wings alone. Both are kept under the
    run's `evaluation/`, named for the bank."""
    model, settings = load_run(store, name, where)
    held = Bank(bank)
    indices = np.unique(np.linspace(0, held.count - 1, min(count, held.count)).round().astype(int))
    results: dict[str, list[dict[str, float | None]]] = {}
    rows = []
    for index in indices:
        planes = {plane: np.asarray(held.planes[plane][index], dtype=np.float32) for plane in held.planes}
        found = layers(model, planes, settings)
        estimate = found["starless"]
        baseline = planes[BASELINE[settings.way]]
        fill, stars = filled(planes["input"], estimate, seed=int(index))
        stars = stars - found["halos"] - found["spikes"]
        measured = measures(estimate, planes)
        if settings.layers:
            measured.update(layer_measures(found, planes, settings.channels))
        kind = held.records[index].get("telescope_kind", "all")
        for group in ("all", kind):
            results.setdefault(f"{group}/run", []).append(measured)
            results.setdefault(f"{group}/filled", []).append(measures(fill, planes))
            results.setdefault(f"{group}/baseline", []).append(measures(baseline, planes))
        if len(rows) < sheet_rows:
            tiles = [planes["input"], baseline, estimate, fill, planes["starless"], stars]
            if settings.layers:
                tiles += [found["halos"], planes["halos"], found["spikes"], planes["spikes"]]
            if settings.galaxies:
                tiles += [found[GALAXY], planes[GALAXY]]
            rows.append((held.records[index], tiles))
    summary = {"run": name, "bank": str(bank), "windows": int(len(indices)),
               "measures": {key: mean_of(found) for key, found in sorted(results.items())}}
    directory = run_directory(store, name) / "evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    label = Path(bank).name
    (directory / f"{label}.json").write_text(json.dumps(summary, indent=2))
    if rows:
        write_sheet(directory / f"{label}.png", rows, settings.way)
    return summary


# A sheet's columns: the starless images, then the layers of the stars'
# light, which a layered run adds.
SHEET_IMAGES = ("input", "baseline", "network", "network, noise filled", "truth")
SHEET_LAYERS = ("stars", "halos", "halos, truth", "spikes", "spikes, truth", "galaxies", "galaxies, truth")


def write_sheet(path: Path, rows: list[tuple[dict[str, Any], list[np.ndarray]]], way: str) -> None:
    """A starless sheet: a row a window (input, baseline, network, network
    filled, truth, stars layer, and a layered run's halos and spikes beside
    the bank's), each stretched on its truth's levels, the layers of the
    stars' light from the truth's floor."""
    from PIL import Image, ImageDraw

    images = len(SHEET_IMAGES)
    titles = list(SHEET_IMAGES + SHEET_LAYERS)[:len(rows[0][1])]
    titles[1] = "fit's starless" if way == "fit" else "input (baseline)"
    if len(titles) > images + 1:
        titles[images] = "stars, cores and wings"
    strips = []
    for record, tiles in rows:
        low, high = np.percentile(np.nan_to_num(tiles[images - 1]), (1.0, 99.5))

        def look(plane: np.ndarray, low: float = low, high: float = high) -> np.ndarray:
            t = np.clip((np.nan_to_num(plane) - low) / max(high - low, 1e-12), 0.0, 1.0)
            return (np.arcsinh(t * 30.0) / np.arcsinh(30.0) * 255.0).astype(np.uint8)

        shown = [look(tile) for tile in tiles[:images]] + [look(tile + low) for tile in tiles[images:]]
        gap = np.full((shown[0].shape[0], 6), 40, np.uint8)
        strip = np.concatenate([part for tile in shown for part in (tile, gap)][:-1], axis=1)
        strips.append((f"{record.get('product', '')} draw {record.get('draw', '')}: {record.get('telescope', '')}",
                       strip))
    width = max(strip.shape[1] for _, strip in strips)
    canvas = Image.new("L", (width, 18 + sum(strip.shape[0] + 18 for _, strip in strips)), 20)
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 2), " | ".join(titles), fill=230)
    top = 18
    for label, strip in strips:
        draw.text((4, top + 2), label, fill=200)
        canvas.paste(Image.fromarray(strip), (0, top + 18))
        top += strip.shape[0] + 18
    canvas.save(path)
