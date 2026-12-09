# seiza (星座)

[![MSRV](https://img.shields.io/badge/MSRV-1.92-blue.svg)](Cargo.toml)

Astrophotography tools in Rust, available as a CLI, Python package, Rust crates,
and C ABI.

<a href="https://seiza.fyi/"><img src="docs/images/powered-by-seiza.png" width="146" height="48" alt="Powered by Seiza"></a>

[PSF Guard](https://psf-guard.com/) uses Seiza to solve and stack frames.
[PSF Studio](https://psf.studio/) uses Seiza to stretch and combine channels.
[Use the badge in your project](docs/integrations.md#powered-by-seiza).

<a id="feature-matrix"></a><a id="status"></a><a id="features-and-performance"></a>

## Features

- **Plate solving:** hinted and blind solving, with WCS and SIP distortion output.
- **Star measurement:** subpixel positions, flux, HFR/FWHM, and sensor tilt analysis.
- **Project analysis:** `seiza analyze` measures mono FITS/XISF projects without
  stacking, with per-filter noise-depth curves and portable JSON/HTML reports.
- <a id="gpu-acceleration"></a>**Stacking:** calibrated batch and live stacking, GPU acceleration, rejection,
  drizzle, mosaics, and resumable sessions. Frames register through a quadratic
  warp, which follows lens distortion and atmospheric refraction.
- **Learned noise reduction (experimental):** `seiza model denoise` takes the
  noise out of a stacked linear image from any stacker, with a trained model run
  through ONNX Runtime on the CPU, CUDA, TensorRT, WebGPU or Core ML.
- **Image processing:** stretching, background correction, RGB/LRGB and narrowband
  composition, photometric color calibration, and experimental deconvolution.
- **Catalogs and overlays:** star and deep-sky lookup, constellations, sky maps,
  and satellite track prediction.
- **Parallax videos:** distance-based fly-throughs from starless and star images.
- **Image formats:** FITS, XISF, PNG, JPEG, and TIFF, and SER planetary
  sequences from Rust.

<a id="ways-to-use-it"></a><a id="minimum-supported-rust-version"></a>

<a id="native-apps"></a><a id="apps"></a>

## Install

[Try it in your browser](https://seiza.fyi), or install an app or library:

| Interface | Install |
|---|---|
| Mac app | `brew install --cask theatrus/seiza/seiza-mac` or [download a DMG](https://github.com/theatrus/seiza-mac/releases) |
| Windows app | [Seiza for Windows](https://github.com/theatrus/seiza-win) |
| CLI, macOS/Linux | `brew install theatrus/seiza/seiza` |
| CLI, Windows/Fedora/Ubuntu | MSI, portable ZIP, RPM, or deb from [releases](https://github.com/theatrus/seiza/releases) |
| CLI, from Rust | `cargo install seiza-cli` (Rust 1.92+) |
| Python | `pip install seiza` ([API and NumPy examples](seiza-py/README.md)) |
| Rust / C ABI | [Crate guide](docs/README.md#rust-crates) / [native API](seiza-cabi/README.md) |

<a id="quick-start"></a>

## Use

Install catalogs once, then solve images or stack light frames. Scales are in
arcseconds per pixel; hinted solving uses position metadata from the image.

```sh
seiza setup --preset blind-deep
seiza solve-blind image.fits --min-scale 0.5 --max-scale 15
seiza solve image.fits --scale 1.26
seiza stack lights/*.fits --output stack.fits --reintegrate --preview stack.png
```

Seiza finds installed catalogs automatically and solves locally. See the
[solving guide](docs/solving.md) for position and scale options.

## Documentation

- [Features and limits](docs/features.md)
- <a id="commands-and-services"></a>[Solving, annotations, and workers](docs/solving.md)
- [Learned noise reduction](seiza-cli/README.md#learned-models-experimental)
- <a id="image-stacking"></a><a id="automatic-background-extraction"></a><a id="color-from-mono-stacks"></a><a id="light-deconvolution-experimental"></a>[Stacking, background correction, color, and deconvolution](docs/image-processing.md)
- <a id="catalogs-and-data"></a>[Catalog setup, storage, and custom builds](docs/catalogs.md)
- <a id="use-with-nina-astap-compatible-mode"></a><a id="use-with-siril-solve-field-compatible-mode"></a>[N.I.N.A., Siril, and application integration](docs/integrations.md)
- <a id="performance"></a><a id="compared-with-asterion"></a><a id="compared-with-astap"></a>[Benchmarks and methodology](docs/performance.md)
- <a id="library-apis"></a>[CLI reference](seiza-cli/README.md), [Python API](seiza-py/README.md), [C ABI](seiza-cabi/README.md)
- <a id="layout"></a>[Crates, design notes, and development](docs/README.md)

Built into [PSF Guard](https://github.com/theatrus/psf-guard),
[Tenrankai](https://github.com/theatrus/tenrankai), and
[seiza-server](https://github.com/theatrus/seiza-server).

## Data sources

Seiza's catalogs and colour curves are built from the work of others. Each
catalog file also records its own source and licence. A catalog you build or
redistribute keeps its sources' terms, which can differ from Seiza's
Apache-2.0 code licence.

**Stars**

- **Gaia DR3** (European Space Agency mission Gaia, processed by the Gaia
  Data Processing and Analysis Consortium, ESA/Gaia/DPAC; CC BY-SA 3.0 IGO):
  the Gaia solver catalogs and blind index (`stars-gaia.bin`,
  `stars-deep-gaia17.bin`, `stars-deep-gaia20.bin`, `blind-gaia16.idx`;
  `build-data` reads Gaia from ESA's archive or from the ASTAP star
  database's copy), photometry
  (`stars-gaia-photometry.bin`, from ESA's Gaia archive or GAVO), XP sampled
  spectra (`stars-gaia-spectra.bin`, from the
  [GAVO data centre](https://dc.g-vo.org/)'s `gdr3spec` and `gaia.dr3lite`
  tables) and the stars in `star-distances.bin`.
- **Tycho-2** (Høg et al. 2000, CDS I/259): `stars-lite-tycho2.bin` and its
  identifiers; free for scientific use.
- **Star distances:** Bailer-Jones et al. 2021, AJ 161, 147 (VizieR I/352),
  and Hipparcos, the new reduction (van Leeuwen 2007, A&A 474, 653; VizieR
  I/311).
- **Star identifiers and names:** the Bright Star Catalogue (V/50), the
  General Catalogue of Variable Stars (B/gcvs), the Washington Double Star
  Catalog (B/wds) and the
  [IAU Catalog of Star Names](https://www.iau.org/public/themes/naming_stars/).

**Deep-sky objects** (`objects.bin`)

- [OpenNGC](https://github.com/mattiaverga/OpenNGC) by Mattia Verga
  (CC BY-SA 4.0), including its outlines.
- From [VizieR](https://vizier.cds.unistra.fr/) (CDS, Strasbourg):
  Sharpless (VII/20), Barnard (VII/220A), the Uppsala General Catalogue
  (VII/26D), Lynds dark nebulae (VII/7A), van den Bergh reflection nebulae
  (VII/21), Cederblad bright diffuse nebulae (VII/231), Lynds bright nebulae
  (VII/9), the Bright Star Catalogue (V/50), PGC (VII/237), Galactic
  supernova remnants (VII/284), Wolf-Rayet stars (III/215) and planetary
  nebula diameters from Acker et al. 1992 (V/84).
- [SIMBAD](https://simbad.cds.unistra.fr/simbad/) (CDS, Strasbourg):
  Galactic planetary nebulae, and the identifiers that match objects to
  their distances.

**Object distances** (`object-distances.bin`, ODbL 1.0 because it is built
from SIMBAD), from VizieR: Hunt & Reffert 2024 (J/A+A/686/A42), Cosmicflows-4
(J/ApJ/944/94), Chornay & Walton 2021 (J/A+A/656/A110), González-Santamaría
et al. 2021 (J/A+A/656/A51), Stanghellini & Haywood 2010 (J/ApJ/714/1096),
Foster & Brunt 2015 (J/AJ/150/147), Ranasinghe & Leahy 2023
(J/ApJS/265/53), Harris's Milky Way globular clusters (VII/202), the WISE
H II catalog
(J/ApJS/212/1), Zucker et al. 2020 (J/A+A/633/A51), Hilton & Lahulla 1995
(J/A+AS/113/325) and van den Bergh (VII/21).

**Solar System, transients and satellites**

- Comet and asteroid elements: the
  [Minor Planet Center](https://www.minorplanetcenter.net/) (`MPCORB`,
  `CometEls`) with JPL's Small-Body Database.
- Supernovae and novae: the "Latest Supernovae" list at
  [rochesterastronomy.org](https://www.rochesterastronomy.org/snimages/snactive.html).
- Satellite elements: [CelesTrak](https://celestrak.org/) and the IAU CPS
  [SatChecker](https://satchecker.cps.iau.org/).

**Colour calibration curves** (`seiza-compose`'s spectral data)

- Chroma Technology's measured filter transmission, from its
  [Spectra Viewer](https://www.chroma.com/spectra-viewer).
- Antlia, Astronomik and Baader filter curves digitized from the makers'
  published charts; their narrowband filters are modelled from the stated
  centre and width.
- Colour sensor curves (IMX571, IMX455, IMX585, IMX533, IMX294) digitized
  from Player One Astronomy's QE charts for its Poseidon-C Pro, Zeus 455C
  Pro, Uranus-C, Saturn-C SQR and Artemis-C Pro cameras; the mono IMX585
  from ToupTek's ATR585M chart. The mono IMX571/IMX455 model uses values
  from QHYCCD and Alarcon et al. 2023 (PASP 135, 055001).
- The Gaia black-body star model is derived from the Gaia EDR3 passbands and
  their zero points (Riello et al. 2021, A&A 649, A3; ESA/Gaia/DPAC,
  CC BY-SA 3.0 IGO), read through the
  [SVO Filter Profile Service](http://svo2.cab.inta-csic.es/theory/fps/).
- The dwarf-sequence star model: E. Mamajek, "A Modern Mean Dwarf Stellar
  Color and Effective Temperature Sequence" (version 2022.04.16), after
  Pecaut & Mamajek 2013 (ApJS 208, 9).

This research has made use of the VizieR catalogue access tool and the SIMBAD
database, operated at CDS, Strasbourg, France, and of data from the European
Space Agency mission Gaia, processed by the Gaia Data Processing and Analysis
Consortium (DPAC), funded by national institutions, in particular those
participating in the Gaia Multilateral Agreement.

## License

Apache-2.0 for the code. Catalog data keeps its sources' terms, listed under
[Data sources](#data-sources). `seiza-compose`'s `GAIA_BLACK_BODY` table, in
`seiza-compose/src/spectral/data.rs`, is derived from the Gaia EDR3
passbands (Riello et al. 2021; ESA/Gaia/DPAC) and is under CC BY-SA 3.0 IGO. Embedded constellation figures are CC BY 4.0
([attribution](seiza/data/constellation-lines/README.md)); Inter is SIL OFL 1.1
([font license](seiza-cli/fonts/README.md)).
