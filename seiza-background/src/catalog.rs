//! Protect known sky structure in a background fit using a solved field.
//!
//! The catalog is read locally. Its outlines and angular extents supply
//! exclusions only. No brightness from the catalog enters the fit.

use seiza::{
    Wcs,
    field_objects::project_outlines,
    objects::{ObjectCatalog, ObjectKind, ObjectQuery, ObjectQueryError, SkyObject, SkyRegion},
};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// Which catalog footprints to exclude from background measurements.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CatalogMaskOptions {
    /// Exact catalog designations, aliases or stable IDs. An empty list
    /// selects extended objects across the field automatically.
    pub names: Vec<String>,
    /// Additional pixels on all four sides of each masked pixel. Zero
    /// keeps the catalog boundary. The square margin is clipped to the image.
    pub padding: u32,
}

/// What contributed to a catalog mask. Lists give canonical IDs, or the
/// primary name for legacy objects without an ID.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CatalogMaskInfo {
    /// Number of distinct excluded pixels, including padding.
    pub pixels: usize,
    /// Objects with one or more closed contours on the image.
    pub outlines: Vec<String>,
    /// Objects protected using a catalog ellipse or enclosing circle.
    pub extents: Vec<String>,
    /// Objects left out of automatic selection because of their size.
    pub oversized: Vec<String>,
}

/// Exclusions on the solved image's pixel grid.
#[derive(Clone, Debug)]
pub struct CatalogMask {
    /// One boolean per pixel in row-major order. Pass this slice as the
    /// exclusion mask to either background fitter.
    pub mask: Vec<bool>,
    /// Coverage and object identities for inspection.
    pub info: CatalogMaskInfo,
}

/// Reasons a catalog could not provide the requested protection.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The pixel grid cannot be allocated or has no two-dimensional footprint.
    #[error("catalog mask needs a representable image of at least 2 by 2 pixels")]
    Dimensions,
    /// Invalid, singular or non-finite plate solution.
    #[error("catalog mask requires a valid plate solution")]
    InvalidWcs,
    /// The field query failed.
    #[error("catalog mask footprint: {0}")]
    Query(#[from] ObjectQueryError),
    /// An indexed name or geometry record could not be read.
    #[error("catalog mask: {0}")]
    Catalog(#[from] std::io::Error),
    /// The catalog has no object by this name.
    #[error("no catalog object matches {0:?}")]
    Unknown(String),
    /// Several objects share the requested name.
    #[error("ambiguous catalog name {0:?}, specify a stable object ID")]
    Ambiguous(String),
    /// There is no measured size or closed contour for the requested object.
    #[error("no usable outline or extent for {0}")]
    NoExtent(String),
    /// An explicitly requested object covers no pixel centre in the field.
    #[error("catalog object {0} covers no pixels in this image")]
    Outside(String),
}

/// Project a catalog onto a target image using its TAN or TAN-SIP solution.
///
/// Automatic selection includes objects whose centres lie outside the frame
/// when their extents intersect it. Closed contours take precedence over
/// approximate sizes. A single large complex can leave too little sky to
/// measure a gradient. Automatic selection skips an outline set covering
/// over a quarter of the frame before padding, or an untraced diameter
/// larger than a quarter of the shorter side. Supply names to select just those
/// objects regardless of size. A named object must contribute.
///
/// Use the mask for estimating the background only. The fitted correction
/// still covers the masked area. Check that enough sky remains on all sides.
pub fn background_catalog_mask(
    catalog: &ObjectCatalog,
    wcs: &Wcs,
    width: usize,
    height: usize,
    options: &CatalogMaskOptions,
) -> Result<CatalogMask, Error> {
    let dimensions = (
        u32::try_from(width).map_err(|_| Error::Dimensions)?,
        u32::try_from(height).map_err(|_| Error::Dimensions)?,
    );
    if width < 2 || height < 2 {
        return Err(Error::Dimensions);
    }
    let scale = wcs.scale_arcsec_per_px();
    let corners = wcs.footprint(dimensions.0, dimensions.1);
    if !scale.is_finite()
        || scale <= 0.0
        || !(-90.0..=90.0).contains(&wcs.crval.1)
        || corners
            .iter()
            .any(|(x, y)| !x.is_finite() || !y.is_finite())
    {
        return Err(Error::InvalidWcs);
    }
    let automatic = options.names.is_empty();
    let objects = if automatic {
        let field = SkyRegion::Polygon {
            vertices: corners.to_vec(),
        };
        catalog
            .query_region(&field, &ObjectQuery::default())?
            .into_iter()
            .map(|hit| hit.object)
            .filter(|o| {
                !matches!(
                    o.kind,
                    ObjectKind::Star | ObjectKind::DoubleStar | ObjectKind::Transient
                )
            })
            .collect::<Vec<_>>()
    } else {
        let mut selected = Vec::new();
        for name in &options.names {
            let mut hits = catalog.lookup_name(name)?;
            let hit = hits.pop().ok_or_else(|| Error::Unknown(name.clone()))?;
            if !hits.is_empty() {
                return Err(Error::Ambiguous(name.clone()));
            }
            if !selected.contains(&hit.object) {
                selected.push(hit.object);
            }
        }
        selected
    };
    let mut canvas = Canvas::new(width, height, options.padding as usize)?;
    let mut info = CatalogMaskInfo::default();
    let has_outlines = catalog.capabilities().outlines;
    for object in objects {
        let id = &object.metadata.id;
        let label = if id.is_empty() { &object.name } else { id };
        let mut traced = false;
        if has_outlines && !id.is_empty() {
            for outline in project_outlines(catalog.geometries(id)?, wcs) {
                for contour in outline.contours.into_iter().filter(|c| c.closed) {
                    traced = true;
                    canvas.trace(&contour.points);
                }
            }
        }
        if !traced {
            let Some(major) = object.major_arcmin.filter(|m| *m > 0.0) else {
                if automatic {
                    continue;
                }
                return Err(Error::NoExtent(label.clone()));
            };
            let diameter =
                f64::from(major.max(object.minor_arcmin.unwrap_or(major))) * 60.0 / scale;
            // An unknown angle can turn a thin filament into a large disk.
            // Limit a size-only guess to at most pi/64 of a square frame.
            if automatic && diameter > width.min(height) as f64 / 4.0 {
                info.oversized.push(label.clone());
                continue;
            }
            if let Some(boundary) = ellipse(&object, major, wcs) {
                canvas.trace(&boundary);
            }
        }
        if canvas.runs.is_empty() {
            if automatic {
                continue;
            }
            return Err(Error::Outside(label.clone()));
        }
        if automatic && traced && canvas.area() > canvas.mask.len() / 4 {
            canvas.runs.clear();
            info.oversized.push(label.clone());
            continue;
        }
        canvas.fill();
        if traced {
            info.outlines.push(label.clone());
        } else {
            info.extents.push(label.clone());
        }
    }
    let mask = canvas.finish();
    info.pixels = mask.iter().filter(|&&excluded| excluded).count();
    Ok(CatalogMask { mask, info })
}

// Project the boundary through both tangent planes. Rotating an ellipse
// after normalizing its axes by the image dimensions would distort it on
// a rectangular sensor. A missing position angle warrants a bounding circle.
fn ellipse(object: &SkyObject, major: f32, wcs: &Wcs) -> Option<Vec<(f64, f64)>> {
    let minor = object.minor_arcmin.filter(|m| *m > 0.0).unwrap_or(major);
    let radius = |diameter: f32| {
        (f64::from(diameter) / 120.0)
            .to_radians()
            .tan()
            .to_degrees()
    };
    let (a, b, pa) = match object.position_angle_deg {
        Some(pa) => (radius(major), radius(minor), f64::from(pa).to_radians()),
        None => (radius(major.max(minor)), radius(major.max(minor)), 0.0),
    };
    let (sin, cos) = pa.sin_cos();
    let local = Wcs {
        crval: (object.ra, object.dec),
        crpix: (0.0, 0.0),
        // Position angle is measured east from north.
        cd: [[a * sin, b * cos], [a * cos, -b * sin]],
        sip: None,
    };
    (0..128)
        .map(|i| {
            let (v, u) = (TAU * f64::from(i) / 128.0).sin_cos();
            let (ra, dec) = local.pixel_to_world(u, v);
            wcs.world_to_pixel(ra, dec)
        })
        .collect()
}

struct Canvas {
    width: usize,
    height: usize,
    padding: usize,
    mask: Vec<bool>,
    // Linear half-open runs for one object, before adding the margin.
    runs: Vec<(usize, usize)>,
}

impl Canvas {
    fn new(width: usize, height: usize, padding: usize) -> Result<Self, Error> {
        let len = width.checked_mul(height).ok_or(Error::Dimensions)?;
        let mut mask = Vec::new();
        mask.try_reserve_exact(len).map_err(|_| Error::Dimensions)?;
        mask.resize(len, false);
        Ok(Self {
            width,
            height,
            padding: padding.min(width.max(height)),
            mask,
            runs: Vec::new(),
        })
    }

    // Intersect each row of pixel centres with the closed contour. A
    // half-open y interval counts a shared vertex once at a crossing.
    fn trace(&mut self, points: &[(f64, f64)]) {
        let mut low = self.height as f64;
        let mut high = 0.0_f64;
        for &(x, y) in points {
            if !x.is_finite() || !y.is_finite() {
                return;
            }
            low = low.min(y);
            high = high.max(y);
        }
        let mut crossings = Vec::new();
        for row in low.ceil() as usize..(high.ceil() as usize).min(self.height) {
            crossings.clear();
            let y = row as f64;
            let mut prev = points[points.len() - 1];
            for &point in points {
                if (prev.1 > y) != (point.1 > y) {
                    let t = (y - prev.1) / (point.1 - prev.1);
                    crossings.push(prev.0 + t * (point.0 - prev.0));
                }
                prev = point;
            }
            crossings.sort_unstable_by(f64::total_cmp);
            for [start, end] in crossings.as_chunks::<2>().0 {
                let left = start.ceil() as usize;
                let right = (end.ceil() as usize).min(self.width);
                if left < right {
                    let base = row * self.width;
                    self.runs.push((base + left, base + right));
                }
            }
        }
    }

    // Multiple brightness levels may trace the same pixels. Count their
    // union on the sensor so an off-frame or nested contour costs no sky.
    fn area(&mut self) -> usize {
        self.runs.sort_unstable();
        let mut area = 0;
        let mut end = 0;
        for &(left, right) in &self.runs {
            area += right.saturating_sub(left.max(end));
            end = end.max(right);
        }
        area
    }

    fn fill(&mut self) {
        for (left, right) in self.runs.drain(..) {
            let base = left - left % self.width;
            let start = left.saturating_sub(self.padding).max(base);
            let end = right.saturating_add(self.padding).min(base + self.width);
            self.mask[start..end].fill(true);
        }
    }

    // Horizontal padding was applied to the runs. Extend them vertically
    // in two passes so the work is independent of the size of the margin.
    fn finish(mut self) -> Vec<bool> {
        if self.padding != 0 {
            let mut remaining = vec![0; self.width];
            for reverse in [false, true] {
                remaining.fill(0);
                for i in 0..self.height {
                    let y = if reverse { self.height - 1 - i } else { i };
                    let start = y * self.width;
                    for (active, pixel) in remaining.iter_mut().zip(&mut self.mask[start..]) {
                        if *pixel {
                            *active = self.padding;
                        } else if *active > 0 {
                            *pixel = true;
                            *active -= 1;
                        }
                    }
                }
            }
        }
        self.mask
    }
}
