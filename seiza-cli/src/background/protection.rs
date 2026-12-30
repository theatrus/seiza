//! Catalog and manual masks use the same target grid.

use anyhow::{Context, Result};
use clap::Args;
use seiza::{Wcs, objects::ObjectCatalog};
use seiza_background::catalog::{CatalogMaskInfo, CatalogMaskOptions, background_catalog_mask};
use seiza_fits::{HeaderValue, WriteHeaderCard};
use seiza_stacking::LinearImage;
use std::path::{Path, PathBuf};

#[derive(Args)]
pub(super) struct CatalogArgs {
    /// Protect extended objects using this objects.bin file or catalog
    /// directory. Without names, use closed outlines and compact extents
    #[arg(long, value_name = "PATH")]
    protect_catalog: Option<PathBuf>,
    /// Protect just this designation, alias or stable ID. Repeat for more
    /// objects. Uses the standard catalog unless --protect-catalog is given
    #[arg(long, value_name = "NAME")]
    protect_object: Vec<String>,
    /// Grow catalog masks by this many pixels on each side
    #[arg(long, value_name = "PIXELS")]
    protect_padding: Option<u32>,
}

impl CatalogArgs {
    pub(super) fn path(&self) -> Result<Option<PathBuf>> {
        if self.protect_catalog.is_none() && self.protect_object.is_empty() {
            anyhow::ensure!(
                self.protect_padding.is_none(),
                "--protect-padding requires --protect-catalog or --protect-object"
            );
            return Ok(None);
        }
        Ok(Some(seiza::data_paths::objects(
            self.protect_catalog.as_deref(),
        )?))
    }

    pub(super) fn protect(
        self,
        path: &Path,
        wcs: &Wcs,
        image: &LinearImage,
        manual: Option<Vec<bool>>,
    ) -> Result<(Vec<bool>, Report)> {
        let catalog = ObjectCatalog::open(path)
            .with_context(|| format!("could not open {}", path.display()))?;
        let options = CatalogMaskOptions {
            names: self.protect_object,
            padding: self.protect_padding.unwrap_or_default(),
        };
        let result = background_catalog_mask(&catalog, wcs, image.width, image.height, &options)?;
        let info = result.info;
        let mut mask = result.mask;
        if info.pixels == 0 {
            eprintln!(
                "warning: the catalog protected no pixels. Check the plate solution, select an object with --protect-object or supply --mask"
            );
        }
        if let Some(manual) = manual {
            for (excluded, user) in mask.iter_mut().zip(manual) {
                *excluded |= user;
            }
        }
        let excluded = mask.iter().filter(|&&v| v).count();
        eprintln!(
            "catalog protection used {} outlined objects and {} extents, skipped {} oversized objects. Total excluded {:.2}%",
            info.outlines.len(),
            info.extents.len(),
            info.oversized.len(),
            100.0 * excluded as f64 / mask.len() as f64,
        );
        anyhow::ensure!(
            excluded < mask.len(),
            "the masks cover the whole image. Check --protect-object, --protect-padding and --mask"
        );
        Ok((
            mask,
            Report {
                info,
                padding: options.padding as usize,
                excluded,
            },
        ))
    }
}

#[derive(serde::Serialize)]
pub(super) struct Report {
    #[serde(flatten)]
    info: CatalogMaskInfo,
    padding: usize,
    excluded: usize,
}

impl Report {
    pub(super) fn cards(&self) -> Vec<WriteHeaderCard> {
        [
            (
                "BGOUTLIN",
                self.info.outlines.len(),
                "objects protected by contours",
            ),
            (
                "BGEXTENT",
                self.info.extents.len(),
                "objects protected by catalog sizes",
            ),
            (
                "BGSKIP",
                self.info.oversized.len(),
                "oversized catalog objects omitted",
            ),
            (
                "BGCPAD",
                self.padding,
                "additional catalog mask margin in pixels",
            ),
            (
                "BGCATPX",
                self.info.pixels,
                "pixels excluded by the catalog mask",
            ),
            ("BGMASKPX", self.excluded, "pixels excluded by all masks"),
        ]
        .into_iter()
        .map(|(key, value, comment)| {
            WriteHeaderCard::new(key, HeaderValue::Integer(value as i64)).with_comment(comment)
        })
        .collect()
    }
}
