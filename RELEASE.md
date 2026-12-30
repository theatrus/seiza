# Releasing Seiza

Seiza ships three artifacts from one version bump: **crates on crates.io**, **OS
packages on the GitHub Release** (deb / rpm / Windows), and a **Python wheel on
PyPI**. They are cut from a single "Release `<version>`" PR followed by two tags.

## Versioning scheme

- `seiza`, `seiza-cabi`, and `seiza-cli` inherit the **workspace version**
  (`[workspace.package] version` in the root `Cargo.toml`) — they always move
  together, and the workspace version is *the* release version.
- Every other crate versions **independently** by what actually changed. Each
  has its own `version =` in its `Cargo.toml`, mirrored by its pin in the root
  `[workspace.dependencies]`. Rather than trust this list, ask the tree — a
  crate whose `Cargo.toml` says `version.workspace = true` moves with the
  workspace, and anything else versions on its own:

  ```bash
  grep -L 'version.workspace = true' seiza-*/Cargo.toml
  ```

  At the time of writing that is `seiza-analysis`, `seiza-background`, `seiza-calibration`,
  `seiza-core`, `seiza-deconvolution`, `seiza-download`, `seiza-draw`, `seiza-fits`,
  `seiza-image-io`, `seiza-image-ser`, `seiza-imgproc`, `seiza-model`, `seiza-parallax`, `seiza-pipeline`,
  `seiza-satellites`, `seiza-science`, `seiza-sources`, `seiza-stacking`, `seiza-compose`, `seiza-stars`,
  `seiza-stats`, `seiza-stretch`, and `seiza-xisf`. A list written down goes
  stale the first time a crate is added, which is how `seiza-calibration`,
  `seiza-stats`, `seiza-stretch`, `seiza-background` and
  `seiza-deconvolution` came to be missing from it.
- `seiza-py` is **`publish = false`** (it goes to PyPI, not crates.io) and its
  version **must always equal the workspace/`seiza` version** — the wheel and the
  crate are the same release.
- Pre-1.0 semver: **minor** bump for new features (e.g. 0.10 → 0.11), **patch**
  for fixes only (e.g. 0.8.0 → 0.8.1). Leaf crates bump by their own change size.

## 1. Decide the version

Diff `main` against the last `Release …` commit and see which crates changed:

```bash
git log --oneline "$(git log --grep='^Release' -1 --format=%H)"..HEAD
git diff --stat "$(git log --grep='^Release' -1 --format=%H)"..HEAD
```

Bump the workspace version if `seiza`, `seiza-cabi`, `seiza-cli`, or `seiza-py`
changed (they almost always do). Bump each changed leaf crate by its own change.
Fixes-only → patch; new features → minor.

For a pre-1.0 workspace minor bump, also bump every published leaf crate that
depends on `seiza`, even when its source did not change. Its existing caret
requirement cannot resolve the new minor, and published dependents would
otherwise build with two incompatible `seiza` versions.

## 2. Bump versions (the Release PR)

Edit, on a `release/<version>` branch:

- root `Cargo.toml`: `[workspace.package] version`, and the
  `[workspace.dependencies]` pin of **every crate whose version changed**.
- each changed leaf crate's own `Cargo.toml` `version =`.
- `seiza-py/Cargo.toml` `version =` — **set equal to the new workspace version**.

Run the same dependency-chain guard used by CI against the release branch's
base. It detects Cargo caret-compatibility boundaries and names every published
dependent that also needs a version bump:

```bash
python3 .github/scripts/check_release_version_chain.py origin/main
```

Do not open or merge the release PR until this passes. A pre-1.0 minor bump of
`seiza`, for example, requires new releases of `seiza-stacking`,
`seiza-satellites`, `seiza-cabi`, and `seiza-cli` because their previously
published requirements cannot resolve the new minor.

Regenerate both lockfiles (path-crate version sync only — no registry churn):

```bash
cargo check --workspace
(cd seiza-py && cargo check)
git diff -- Cargo.lock seiza-py/Cargo.lock   # expect ONLY version = lines
```

Open the PR:

```bash
git switch -c release/<version>
git commit -am "Release <version>"
gh pr create --title "Release <version>" --body "…summary of what's in it…"
```

CI (`ci.yml`, `python-wheels.yml` test job) must be green. Merge to `main`.

## 3. Publish crates to crates.io (manual, after merge)

`release.yml` does **not** publish to crates.io — do it by hand from a clean
checkout of the merged `main`. Publish **only the crates whose version changed**,
in dependency order (a dependency must be indexed before its dependents; `cargo`
waits for the index):

```
seiza-stats  →  seiza-stretch  →  seiza-imgproc  →  seiza-fits  →  seiza-xisf
→  seiza-image-ser  →  seiza-core  →  seiza-image-io  →  seiza-calibration
→  seiza-sources  →  seiza-download  →  seiza  →  seiza-science  →  seiza-background
→  seiza-satellites  →  seiza-stacking  →  seiza-compose  →  seiza-pipeline  →  seiza-stars
→  seiza-deconvolution  →  seiza-draw  →  seiza-parallax  →  seiza-analysis
→  seiza-model  →  seiza-cabi  →  seiza-cli
```

`seiza-model` sits before `seiza-cabi` and `seiza-cli`, which run its models.

`seiza-compose` sits after `seiza-stacking`, whose `LinearImage` it composes, and
before `seiza-cabi` and `seiza-cli`, which call it.

`seiza-deconvolution` sits after `seiza-stars`, whose `PsfField` its
field-varying deconvolution takes.

`seiza-calibration` sits before `seiza-stacking`, which depends on it, and
`seiza-image-io`, which needs `seiza-core`, `seiza-fits` and `seiza-xisf`, sits
before `seiza`, whose `image_solve` reads image files through it, and before
`seiza-stacking` and `seiza-parallax`, which read and write through it. If you
ever need to re-derive this order rather than trust it, `cargo tree` gives it:
a crate must be published after everything it depends on.

```bash
git switch main && git pull
cargo publish -p <crate> --locked      # for each changed crate, in the order above
```

(`seiza-py` is never published here — `publish = false`.)

## 4. Tag the OS-package release: `v<version>`

Pushing a `v*` tag triggers `release.yml`, which builds and attaches to the
GitHub Release: the Ubuntu `.deb` (`cargo-deb`), Fedora `.rpm`
(`cargo-generate-rpm`) for x86_64 on fc43, fc44 and fc45 and for aarch64 on
fc45, and the Windows `.zip` + `.msi`.

```bash
git tag -a v<version> -m "Seiza <version>"
git push origin v<version>
```

## 5. Tag the Python wheels: `py-v<version>`

Pushing a **separate** `py-v*` tag triggers the `publish` job in
`python-wheels.yml`, which builds abi3 wheels (linux x86_64 + aarch64, macOS
universal2, Windows x64) and an sdist, then publishes to **PyPI via OIDC trusted
publishing** (the `pypi` environment; no token). Because `seiza-py`'s version was
set to the workspace version in step 2, the wheel version matches the crate
release automatically.

```bash
git tag -a py-v<version> -m "seiza-py <version>"
git push origin py-v<version>
```

## Invariants / gotchas

- **Depend on `seiza` only for what only it has: the solver, the star
  detector, or the catalogs.** `seiza` takes a minor release almost every
  time, and each one forces a release of every published crate that depends
  on it. For `Wcs`, `CancelSignal` or `SolvePrior`, depend on `seiza-core`,
  which changes rarely. Where a crate needs one function, take it as a
  closure, as `seiza-satellites` takes the sky-to-pixel mapping. Image
  reading, raster orientation and EXIF live in `seiza-image-io`, which does
  not depend on `seiza` either. `seiza` depends on `seiza-image-io` and
  `seiza-fits`, to solve an image file (`seiza::image_solve`), so a release
  that bumps either of them releases `seiza` too; `seiza` moves with nearly
  every release anyway.

- **Bumping a crate means bumping every published crate that depends on
  it.** A dependent published with the old pin keeps resolving the old
  version, so crates.io consumers get two copies of the bumped crate (and
  the old behavior on the dependent's path), while workspace builds use one.
  Worse, the dependent's packaged `Cargo.lock` freezes the split: its
  bundled tests can stop compiling even though `cargo publish` passes,
  because publish verification only builds the lib. Check with
  `grep -rl <crate> */Cargo.toml` and bump the whole dependent chain in one
  release (this bit seiza-stretch 0.2.0 → seiza-fits/seiza-stacking →
  seiza-cabi in 0.12.1, fixed across 0.12.2).

- **`seiza-py` version == `seiza`/workspace version, always.** The Python package
  and the Rust crates are one release; the `v<version>` and `py-v<version>` tags
  carry the same `<version>`.
- **`OUTPUT_VERSION` moves only with output.** `seiza-stacking`,
  `seiza-stretch`, `seiza-pipeline` and `seiza-compose` each export their own
  crate version whose output they reproduce: a crate version, not a Seiza
  release. PSF Guard keys its cached stacks, masters, color pictures and
  previews on it. A release that leaves it alone
  keeps those caches; moving it makes every user rebuild every stack.
  - **The PR that changes output** sets it to the crate's next minor version,
    and records the new summary in the crate's `tests/output_version.rs`,
    which fails until both are done. `AGENTS.md` gives the steps.
  - **The release PR** takes a crate whose `OUTPUT_VERSION` is above its
    version up to that version, as a minor bump. Otherwise a release never
    touches it.
  - **An output change in a crate they call** (`seiza`, `seiza-calibration`,
    `seiza-imgproc` or `seiza-stats`) takes a minor bump of that crate, never
    a patch, so published stacking and stretch releases that require it by
    caret cannot pick it up unseen. It ships with a release of each crate
    whose output it changes, which moves `OUTPUT_VERSION` and raises the pin.
  - **Before tagging,** run each of those crates' `tests/output_version.rs` once more:
    a failure means a merged PR changed output without moving the version.
- The `v` tag and the `py-v` tag are **separate** — pushing one does not publish
  the other.
- crates.io publishing is **manual**; only `release.yml`'s OS packages and
  `python-wheels.yml`'s PyPI upload are automated by tags.
- If this is a repo's first PyPI publish, enable the trusted publisher / `pypi`
  environment on PyPI before pushing the `py-v` tag.

## Downstream (out of this repo)

The GitHub Release's `.rpm`/`.deb` are what downstream infra mirrors (e.g.
`pkg.stackworks.net`) and hosts consume via `dnf`/`apt`. Bumping a running host
to a new Seiza is a separate step in that infrastructure, after this release is
published.

The Homebrew tap [`theatrus/homebrew-seiza`](https://github.com/theatrus/homebrew-seiza)
pins the released tarball by sha256. After tagging, bump `Formula/seiza.rb`
(new `url` version and `sha256` of the `v<version>.tar.gz`) in that repo. The
formula has `depends_on "onnxruntime"` for `seiza model`, which the first release
carrying `seiza-model` adds.

## ONNX Runtime and the Visual C++ runtime

The deb, the rpm, the Windows zip and the MSI carry ONNX Runtime, pinned in
`packaging/onnxruntime.env`, and the Windows two carry the Visual C++ runtime it
links. CI and every package read that one file. `packaging/fetch-onnxruntime.sh`
downloads each archive from PSF Guard's release `onnxruntime-<version>` first,
since Microsoft's repository has returned 404 since about 2026-11-18, and from
Microsoft's release second; either must match the pinned hash. To move the
version, change the file, upload Microsoft's new archives to a PSF Guard release
of that name, read the new archive's `Privacy.md`, and let the `Packaged
runtime` workflow run: it installs each package on a machine with nothing else
on it.
