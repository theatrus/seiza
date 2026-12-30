//! Footprints are projected on the sphere. A bounding box in RA and
//! declination breaks at the meridian and close to either pole.

use super::{Error, MDW_INDEX, Survey};
use seiza_core::Wcs;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, path::Path};

const MDW: &str = "https://mdw.astro.columbia.edu";
const CDS: &str = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits";

pub(super) struct Target {
    center: (f64, f64),
    sky: Vec<(f64, f64)>,
}

#[derive(Debug)]
pub(super) enum Product {
    Mdw,
    Shassa,
    Nsns { fov_deg: f64 },
}

#[derive(Debug)]
pub(super) struct Field {
    pub product: Product,
    pub id: String,
    pub url: String,
    pub filename: String,
    pub coverage: Option<f64>,
    pub center: (f64, f64),
    pub size: (usize, usize),
}

#[derive(Deserialize)]
struct Row {
    #[serde(rename = "Field")]
    id: String,
    #[serde(rename = "RA(hours)")]
    ra: f64,
    #[serde(rename = "DEC(degrees)")]
    dec: f64,
    #[serde(rename = "Calibrated")]
    path: String,
}

pub(super) fn index_url() -> String {
    format!("{MDW}/js/{MDW_INDEX}")
}

pub(super) fn parse_index(path: &Path) -> Result<Vec<Field>, Error> {
    let mut seen = BTreeSet::new();
    let mut index = Vec::new();
    let mut reader = csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .from_reader(std::fs::File::open(path)?);
    for row in reader.deserialize::<Row>() {
        let Row { id, ra, dec, path } = row.map_err(|err| Error::Index(err.to_string()))?;
        if id.len() != 4
            || !id.bytes().all(|b| b.is_ascii_digit())
            || !seen.insert(id.clone())
            || !(0.0..24.0).contains(&ra)
            || !(-90.0..=90.0).contains(&dec)
        {
            return Err(Error::Index(
                "invalid field number, coordinates or duplicate row".into(),
            ));
        }
        // Use the revision listed by Columbia. DR1 is heterogeneous.
        // Only construct known release filenames, even for a local CSV.
        let filename = ["2", "2.1", "0"]
            .iter()
            .map(|version| {
                format!(
                    "calibrated_hlsp_MDW_DMO-OBT_stack4k_{id}-Mean-HAlpha_DR1-V{version}_img.fits"
                )
            })
            .find(|file| path == format!("downloads2/{id}/{file}"))
            .ok_or_else(|| Error::Index(format!("unexpected calibrated field entry for {id}")))?;
        index.push(Field {
            product: Product::Mdw,
            id,
            url: format!("{MDW}/{path}"),
            filename,
            coverage: None,
            center: (ra * 15.0, dec),
            size: (4000, 4000),
        });
    }
    if index.is_empty() {
        return Err(Error::Index("no field rows".into()));
    }
    Ok(index)
}

impl Target {
    pub(super) fn new(wcs: &Wcs, width: usize, height: usize) -> Result<Self, Error> {
        let scale = wcs.scale_arcsec_per_px();
        if width == 0
            || height == 0
            || !scale.is_finite()
            || scale == 0.0
            || !(-90.0..=90.0).contains(&wcs.crval.1)
        {
            return Err(Error::InvalidRequest(
                "expected positive dimensions and a valid WCS",
            ));
        }
        // Include the four edges, corners and centre. Capture SIP distortion
        // along the edges and a panel entirely inside a larger target.
        let mut sky = Vec::with_capacity(33 * 33);
        for j in 0..=32 {
            for i in 0..=32 {
                let (ra, dec) = wcs.pixel_to_world(
                    f64::from(i) * (width - 1) as f64 / 32.0,
                    f64::from(j) * (height - 1) as f64 / 32.0,
                );
                if !ra.is_finite() || !dec.is_finite() {
                    return Err(Error::InvalidRequest("non-finite target footprint"));
                }
                sky.push((ra.rem_euclid(360.0), dec));
            }
        }
        Ok(Self {
            center: sky[sky.len() / 2],
            sky,
        })
    }

    pub(super) fn panels(
        &self,
        survey: Survey,
        mut index: Vec<Field>,
    ) -> Result<Vec<Field>, Error> {
        // Each sample chooses the panel farthest from its nominal edge.
        // A panel whose entire overlap has better support elsewhere need
        // not be downloaded. Actual coverage comes from each file's WCS.
        let mut best = vec![(f64::INFINITY, None); self.sky.len()];
        // SHASSA fields rotate considerably with respect to north.
        // Use a circle inside the nominal 13-degree square.
        let (limit, half_diagonal) = if survey == Survey::Shassa {
            (6.5, 6.5)
        } else {
            (1.8, 2.6)
        };
        for (i, field) in index.iter_mut().enumerate() {
            let plane = tangent(field.center);
            let mut count = 0;
            for (&(ra, dec), (distance, chosen)) in self.sky.iter().zip(&mut best) {
                if (dec - field.center.1).abs() > half_diagonal {
                    continue;
                }
                if let Some((u, v)) = plane.world_to_pixel(ra, dec) {
                    let radius = if survey == Survey::Shassa {
                        u.hypot(v)
                    } else {
                        u.abs().max(v.abs())
                    };
                    if radius <= limit {
                        count += 1;
                        if radius < *distance {
                            *distance = radius;
                            *chosen = Some(i);
                        }
                    }
                }
            }
            field.coverage = Some(f64::from(count) / self.sky.len() as f64);
        }
        let selected: BTreeSet<_> = best.into_iter().filter_map(|(_, i)| i).collect();
        if selected.is_empty() {
            return Err(Error::NoCoverage(survey));
        }
        let mut fields: Vec<_> = index
            .into_iter()
            .enumerate()
            .filter_map(|(i, field)| selected.contains(&i).then_some(field))
            .collect();
        fields.sort_by(|a, b| {
            b.coverage
                .unwrap()
                .total_cmp(&a.coverage.unwrap())
                .then(a.id.cmp(&b.id))
        });
        Ok(fields)
    }

    pub(super) fn nsns(&self, survey: Survey) -> Result<Field, Error> {
        let line = match survey {
            Survey::NsnsHalpha => "halpha",
            Survey::NsnsOiii => "oiii",
            Survey::NsnsSii => "sii",
            Survey::Mdw | Survey::Shassa => unreachable!(),
        };
        if self.sky.iter().all(|&(_, dec)| dec < -16.0) {
            return Err(Error::NoCoverage(survey));
        }
        let plane = tangent(self.center);
        let (mut u, mut v) = (0.0_f64, 0.0_f64);
        for &(ra, dec) in &self.sky {
            let (x, y) = plane.world_to_pixel(ra, dec).ok_or(Error::InvalidRequest(
                "footprint too wide for one TAN cutout",
            ))?;
            u = u.max(x.abs());
            v = v.max(y.abs());
        }
        // HiPS pixels are about 6.4 arcsec. Allow for rounding, projection
        // and interpolation at the edge, then cap the long edge at 4096.
        const PIXEL: f64 = 6.4 / 3600.0;
        let rx = 1.03 * u + 2.0 * PIXEL;
        let ry = 1.03 * v + 2.0 * PIXEL;
        let radius = rx.max(ry);
        let pitch = PIXEL.max(2.0 * radius / 4096.0);
        let width = (2.0 * rx / pitch).ceil() as usize;
        let height = (2.0 * ry / pitch).ceil() as usize;
        let fov = 2.0 * radius.to_radians().atan().to_degrees();
        let (ra, dec) = self.center;
        let url = format!(
            "{CDS}?hips=simg.de%2FP%2FNSNS%2FDR0_2%2F{line}&width={width}&height={height}&fov={fov:.8}&ra={ra:.8}&dec={dec:.8}&projection=TAN&coordsys=icrs&format=fits"
        );
        let hash = super::hex(&Sha256::digest(url.as_bytes()));
        Ok(Field {
            product: Product::Nsns { fov_deg: fov },
            id: format!("simg.de/P/NSNS/DR0_2/{line}"),
            url,
            filename: format!("nsns-dr0_2-{line}-{}.fits", &hash[..16]),
            coverage: None,
            center: self.center,
            size: (width, height),
        })
    }
}

fn tangent(center: (f64, f64)) -> Wcs {
    Wcs::from_center_scale_rotation(center, (0.0, 0.0), 3600.0, 0.0, false)
}
