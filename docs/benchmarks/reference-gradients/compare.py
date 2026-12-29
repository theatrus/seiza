"""Reference gradient recovery on a synthetic field or a local mono image pair."""

import argparse
import json
import math

import numpy as np
import seiza


def coordinates(shape, dtype):
    h, w = shape
    return np.linspace(0, 1, w, dtype=dtype)[None, :], np.linspace(0, 1, h, dtype=dtype)[:, None]


def glow(u, v):
    return 0.02 * u - 0.012 * v + 0.03 * np.exp(-((1.0 - u) ** 2 + v**2) / 0.18)


def nebula(u, v):
    cloud = np.exp(-((u - 0.45) ** 2 / 0.115 + (v - 0.56) ** 2 / 0.06))
    lane = np.exp(-((u - 0.68 + 0.14 * np.sin(7.0 * v)) ** 2 / 0.008 + (v - 0.39) ** 2 / 0.1))
    return 0.006 * cloud - 0.003 * lane


def random_values(state):
    # Same sequence and rounding as mgc.js.
    while True:
        state = (1664525 * state + 1013904223) % 2**32
        yield state / 2**32


def scene(reference_sigma, field):
    h, w = 1536, 2048
    u, v = coordinates((h, w), np.float64)
    if field == "band":
        radius = np.sqrt((u - 0.55) ** 2 + (0.78 * (v - 0.53)) ** 2)
        signal = 0.0042 * np.exp(-0.5 * ((radius - 0.26) / 0.025) ** 2)
        signal -= 0.0025 * np.exp(-0.5 * (radius / 0.17) ** 2)
        gradient = 0.017 * np.exp(-0.5 * ((v - 0.28 - 0.30 * u) / 0.055) ** 2)
        gradient -= 0.01 * np.cos(2 * np.pi * (0.85 * u + 0.24 * v))
        random, stars = random_values(331751), 6000
    else:
        signal = nebula(u, v)
        gradient = glow(u, v)
        random, stars = random_values(12345), 2400
    noise = np.fromiter(random, dtype=np.float64, count=h * w * 2).reshape(h, w, 2)
    noise = (noise - 0.5) * math.sqrt(12.0) * 0.002
    target = np.float32(0.15 + signal + gradient + noise[:, :, 0])
    reference = np.float32(0.12 + signal + noise[:, :, 1])
    for _ in range(stars):
        cx, cy = next(random) * w, next(random) * h
        peak = 0.02 + 0.28 * next(random) ** 3
        for img, sigma in ((target, 1.4), (reference, reference_sigma)):
            radius = math.ceil(5 * sigma)
            x = slice(max(0, int(cx) - radius), min(w, int(cx) + radius + 1))
            y = slice(max(0, int(cy) - radius), min(h, int(cy) + radius + 1))
            dx2 = (np.arange(x.start, x.stop) - cx) ** 2
            dy2 = (np.arange(y.start, y.stop) - cy) ** 2
            img[y, x] += peak * (1.4 / sigma) ** 2 * np.exp(
                -(dx2[None, :] + dy2[:, None]) / (2 * sigma**2)
            )
    return target, reference, gradient, signal


def summarize(error, signal):
    """Remove only a pedestal. A positive projection measures sky lost to the model."""
    error = error - error.mean(dtype=np.float64)
    sky = signal - signal.mean(dtype=np.float64)
    projection = np.sum(sky * error, dtype=np.float64) / np.sum(sky * sky, dtype=np.float64)
    return {
        "rms": float(error.std(dtype=np.float64)),
        "max": float(np.max(np.abs(error))),
        "retained": float(1 - projection),
    }


def report(**values):
    print(json.dumps(values, allow_nan=False), flush=True)


def fits(scale, known_gain):
    yield dict(model="multiscale", scale=scale, protection=0.0)
    yield dict(model="wavelet", scale=scale)
    yield dict(model="wavelet", scale=scale, reference_scale=[known_gain])


def wide_field(reference):
    """Average in 8x8 blocks, extend edges and reproject by the known WCS."""
    h, w = reference.shape
    coarse = (
        reference.reshape(h // 8, 8, w // 8, 8)
        .mean(axis=(1, 3), dtype=np.float64)
        .astype(np.float32)
    )
    report(binned_sum=coarse.sum(dtype=np.float64))
    dx, dy = 7 * w // 16, 7 * h // 16
    wide = np.pad(coarse, ((dy, dy), (dx, dx)), mode="edge")
    center = ((w - 1) / 2, (h - 1) / 2)
    source = seiza.Wcs.from_center_scale_rotation((313.1, 43.9), center, 1.8 * 8)
    target = seiza.Wcs.from_center_scale_rotation((313.1, 43.9), center, 1.8)
    image, coverage = seiza.reproject(wide, source, target, w, h)
    assert coverage.min() == 1
    return image


def synthetic():
    for field, sigma, binning in (
        ("corner", 1.4, 1), ("corner", 2.8, 1), ("corner", 2.8, 8), ("band", 2.8, 8)
    ):
        t, r, g, s = scene(sigma, field)
        report(field=field, sigma=sigma, target_sum=t.sum(dtype=np.float64),
               reference_sum=r.sum(dtype=np.float64), gradient_rms=g.std(), signal_rms=s.std())
        if binning == 8:
            r = wide_field(r)
        for scale in (1 / 4, 1 / 8, 1 / 16, 1 / 32):
            for config in fits(scale, 1.0):
                fit = seiza.fit_background(t, reference=r, **config)
                error = t.astype(np.float64) - fit.correct(t) - g
                report(field=field, sigma=sigma, bin=binning, **config, gain=fit.diagnostics["reference_scale"],
                       **summarize(error, s))


def injection(target_path, reference_path, gain):
    t = seiza.read_image(target_path)[0]
    r = seiza.read_image(reference_path)[0]
    if t.ndim != 2 or t.shape != r.shape or not np.isfinite(t).all():
        raise ValueError("expected a finite mono target and a mono reference on the same grid")
    u, v = coordinates(t.shape, np.float32)
    g = 60 * u - 36 * v + 90 * np.exp(-((1 - u) ** 2 + v**2) / 0.18)
    s = 3600 * nebula(u, v)
    report(gradient_rms=float(g.std(dtype=np.float64)), signal_rms=float(s.std(dtype=np.float64)),
           coverage=float(np.isfinite(r).mean()))
    with_glow = t + g
    with_sky = with_glow + s
    shared = r + s / gain
    for scale in (1 / 8, 1 / 16, 1 / 32):
        for config in fits(scale, gain):
            base = seiza.fit_background(t, reference=r, **config)
            bright = seiza.fit_background(with_glow, reference=r, **config)
            sky = seiza.fit_background(with_sky, reference=shared, **config)
            gradient_error = bright.render() - base.render() - g
            # The sky added to both should cancel out of the gradient.
            sky_error = sky.render() - bright.render()
            report(**config, gain=base.diagnostics["reference_scale"],
                   gradient_rms=float(gradient_error.std(dtype=np.float64)),
                   gradient_max=float(np.max(np.abs(gradient_error - gradient_error.mean(dtype=np.float64)))),
                   sky=summarize(sky_error, s))


def missing_signal():
    """A diffuse source appears only in the target, as with a filter mismatch."""
    t, r, g, _ = scene(2.8, "corner")
    r = wide_field(r)
    h, w = t.shape
    u, v = coordinates(t.shape, np.float64)
    distance = np.hypot((u - 0.48) * (w - 1), (v - 0.53) * (h - 1))
    for fwhm in (128, 256, 512):
        sigma = fwhm / math.sqrt(8 * math.log(2))
        source = 0.003 * np.exp(-0.5 * (distance / sigma) ** 2)
        planted = np.float32(t + source)
        for protected in (False, True):
            mask = distance <= 3 * sigma if protected else None
            config = dict(model="wavelet", scale=1 / 8, reference=r, mask=mask)
            base = seiza.fit_background(t, **config)
            trial = seiza.fit_background(planted, **config)
            model = trial.render()
            change = model - base.render()
            # The paired comparison measures signal absorbed by the model.
            # Also score the actual gradient through each resulting hole.
            error = model - g
            report(fwhm=fwhm, protected=protected,
                   coverage=trial.diagnostics["matching"]["coverage"],
                   gradient_rms=error.std(), sky=summarize(change, source))


def catalog_test(target_path, reference_path, objects):
    """Plant light only in the IC 5070 exposure and leave the MDW reference alone."""
    t = seiza.read_image(target_path)[0]
    r, info = seiza.read_image(reference_path)
    if t.ndim != 2 or t.shape != r.shape:
        raise ValueError("expected a mono exposure and its aligned mono reference")
    wcs = seiza.Wcs.from_header(info["headers"])
    center = wcs.world_to_pixel(312.753, 44.4015) if wcs else None
    h, w = t.shape
    if not center or not (0 <= center[0] < w and 0 <= center[1] < h):
        raise ValueError("the aligned reference must have a WCS covering IC 5070")
    x, y = center
    d2 = (np.arange(w, dtype=np.float32) - x) ** 2 + (np.arange(h, dtype=np.float32)[:, None] - y) ** 2
    u, v = coordinates(t.shape, np.float32)
    g = 60 * u - 36 * v + 90 * np.exp(-((1 - u) ** 2 + v**2) / 0.18)
    for mode, padding in (("none", 0), ("automatic", 0), ("named", 0),
                          ("named", 400), ("named", 800), ("named", 1200)):
        case = dict(mode=mode, padding=padding)
        mask = None
        if mode != "none":
            mask, catalog = seiza.background_catalog_mask(
                wcs, w, h, catalog_path=objects, padding=padding,
                names=["IC 5070"] if mode == "named" else None,
            )
            report(**case, catalog=catalog)
        config = dict(reference=r, model="wavelet", scale=1 / 8, mask=mask)
        model = seiza.fit_background(t, **config).render()
        bright = seiza.fit_background(t + g, **config)
        base = bright.render()
        report(**case, coverage=bright.diagnostics["matching"]["coverage"],
               gradient_rms=float((base - model - g).std(dtype=np.float64)))
        for fwhm in (512, 1536):
            source = 24 * np.exp((-4 * math.log(2) / fwhm**2) * d2)
            trial = seiza.fit_background(t + g + source, **config)
            report(**case, fwhm=fwhm, sky=summarize(trial.render() - base, source))


def compare_models(first_path, second_path):
    a = seiza.read_image(first_path)[0]
    b = seiza.read_image(second_path)[0]
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("expected two mono models on the same grid")
    a -= a.mean(dtype=np.float64)
    b -= b.mean(dtype=np.float64)
    delta = a - b
    sa, sb = a.std(dtype=np.float64), b.std(dtype=np.float64)
    report(model_rms=[sa, sb], correlation=np.mean(a * b, dtype=np.float64) / (sa * sb),
           difference_rms=delta.std(dtype=np.float64),
           absolute_percentiles=np.percentile(abs(delta), [50, 95, 99, 100]).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare", nargs=2, metavar=("FIRST_MODEL", "SECOND_MODEL"))
    modes.add_argument("--inject", nargs=2, metavar=("TARGET", "REGISTERED_REFERENCE"))
    modes.add_argument("--missing-signal", action="store_true",
                       help="measure the loss of a source absent from the reference")
    modes.add_argument("--catalog-test", nargs=3, metavar=("IC5070", "ALIGNED_MDW", "OBJECTS"),
                       help="measure protection of target-only light at the center of IC 5070")
    parser.add_argument("--gain", type=float, default=147000.0, help="target ADU per reference unit")
    args = parser.parse_args()
    if args.compare:
        compare_models(*args.compare)
    elif args.inject:
        injection(*args.inject, args.gain)
    elif args.missing_signal:
        missing_signal()
    elif args.catalog_test:
        catalog_test(*args.catalog_test)
    else:
        synthetic()
