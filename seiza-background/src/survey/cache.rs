//! Original bytes are immutable. Fully validate a temporary file, publish
//! without replacing any existing file, and remember a local fingerprint.

use super::{
    Error, MDW_INDEX, SHASSA_INDEX, Survey, SurveyField,
    footprint::{self, Field, Product},
    shassa, transport,
};
use seiza_core::Wcs;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{ErrorKind, Read, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;
use tokio::io::AsyncWriteExt;

const INDEX_LIMIT: u64 = 4 * 1024 * 1024;
const SHASSA_LIMIT: u64 = 6 * 1024 * 1024;
const IMAGE_LIMIT: u64 = 72 * 1024 * 1024;

pub(super) struct Cache {
    survey: Survey,
    dir: PathBuf,
    offline: bool,
    client: Option<reqwest::Client>,
}

impl Cache {
    pub(super) fn new(survey: Survey, dir: PathBuf, offline: bool) -> Self {
        Self {
            survey,
            dir,
            offline,
            client: None,
        }
    }

    pub(super) async fn index(&mut self, local: Option<&Path>) -> Result<Vec<Field>, Error> {
        let survey = self.survey;
        let (filename, url) = if survey == Survey::Shassa {
            (SHASSA_INDEX, shassa::INDEX_URL.to_owned())
        } else {
            (MDW_INDEX, footprint::index_url())
        };
        let path = local
            .map(Path::to_owned)
            .unwrap_or_else(|| self.dir.join(filename));
        let temp = if local.is_some() {
            None
        } else {
            self.missing(&path, &url, INDEX_LIMIT).await?
        };
        let record = !self.offline && local.is_none();
        let (index, _) = tokio::task::spawn_blocking(move || {
            checked(&path, temp, INDEX_LIMIT, record, |file| {
                if survey == Survey::Shassa {
                    shassa::parse_index(file)
                } else {
                    footprint::parse_index(file)
                }
            })
        })
        .await??;
        Ok(index)
    }

    pub(super) async fn field(&mut self, field: Field, plan: bool) -> Result<SurveyField, Error> {
        let path = self.dir.join(&field.filename);
        let (credit, terms) = self.survey.attribution();
        let mut result = SurveyField {
            credit,
            terms,
            field: field.id.clone(),
            url: field.url.clone(),
            coverage: field.coverage,
            cached: path.try_exists()?,
            path: path.clone(),
            sha256: None,
        };
        if !plan {
            let gzip = matches!(field.product, Product::Shassa);
            let limit = if gzip { SHASSA_LIMIT } else { IMAGE_LIMIT };
            let temp = self.missing(&path, &field.url, limit).await?;
            let record = !self.offline;
            let (_, hash) = tokio::task::spawn_blocking(move || {
                let temp = if gzip {
                    temp.map(unpack).transpose()?
                } else {
                    temp
                };
                checked(&path, temp, limit, record, |file| validate(file, &field))
            })
            .await??;
            result.sha256 = Some(hash);
        }
        Ok(result)
    }

    async fn missing(
        &mut self,
        path: &Path,
        url: &str,
        limit: u64,
    ) -> Result<Option<NamedTempFile>, Error> {
        if path.try_exists()? {
            return Ok(None);
        }
        if self.offline {
            return Err(Error::OfflineMiss(path.to_owned()));
        }
        fs::create_dir_all(&self.dir)?;
        if self.client.is_none() {
            self.client = Some(transport::client(self.survey)?);
        }
        let client = self.client.as_ref().unwrap();
        let suffix = if url.ends_with(".gz") {
            ".gz"
        } else if path.extension().is_some_and(|ext| ext == "fits") {
            ".fits"
        } else {
            ".txt"
        };
        let temp = tempfile::Builder::new()
            .suffix(suffix)
            .tempfile_in(&self.dir)?;
        let mut response = client.get(url).send().await?.error_for_status()?;
        if response.status() != reqwest::StatusCode::OK {
            return Err(Error::Status {
                url: url.to_owned(),
                status: response.status().as_u16(),
            });
        }
        if response.content_length().is_some_and(|len| len > limit) {
            return Err(Error::TooLarge(url.to_owned()));
        }
        let mut output = tokio::io::BufWriter::new(tokio::fs::File::from_std(temp.reopen()?));
        let mut bytes = 0;
        while let Some(chunk) = response.chunk().await? {
            bytes += chunk.len() as u64;
            if bytes > limit {
                return Err(Error::TooLarge(url.to_owned()));
            }
            output.write_all(&chunk).await?;
        }
        output.flush().await?;
        Ok(Some(temp))
    }
}

// SHASSA distributes gzip archives. Check the expanded size and let
// the decoder reach the trailer before inspecting the FITS through Seiza.
fn unpack(archive: NamedTempFile) -> Result<NamedTempFile, Error> {
    let mut file = tempfile::Builder::new()
        .suffix(".fits")
        .tempfile_in(archive.path().parent().unwrap())?;
    let mut decoder = flate2::read::GzDecoder::new(archive.reopen()?).take(SHASSA_LIMIT + 1);
    if std::io::copy(&mut decoder, &mut file)? > SHASSA_LIMIT {
        return Err(Error::TooLarge("SHASSA field".into()));
    }
    Ok(file)
}

fn fingerprint(path: &Path, limit: u64) -> Result<String, Error> {
    let mut input = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0_u8; 64 * 1024];
    let mut total = 0;
    loop {
        let n = input.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > limit {
            return Err(Error::TooLarge(path.display().to_string()));
        }
        hash.update(&buffer[..n]);
    }
    Ok(super::hex(&hash.finalize()))
}

fn checked<T>(
    path: &Path,
    temp: Option<NamedTempFile>,
    limit: u64,
    record: bool,
    decode: impl Fn(&Path) -> Result<T, Error>,
) -> Result<(T, String), Error> {
    let source = temp.as_ref().map_or(path, |tmp| tmp.path());
    let hash = fingerprint(source, limit)?;
    let mut sidecar = path.as_os_str().to_owned();
    sidecar.push(".sha256");
    let sidecar = Path::new(&sidecar);
    let verify = || -> Result<(), Error> {
        let mut expected = String::new();
        File::open(sidecar)?
            .take(66)
            .read_to_string(&mut expected)?;
        if expected.trim() != hash {
            return Err(Error::Checksum(path.to_owned()));
        }
        Ok(())
    };
    let recorded = sidecar.try_exists()?;
    if recorded {
        verify()?;
    }
    let data = decode(source)?;
    if let Some(temp) = temp {
        temp.as_file().sync_all()?;
        match temp.persist_noclobber(path) {
            Ok(_) => {}
            Err(e) if e.error.kind() == ErrorKind::AlreadyExists => {
                // Another process won the race. Only accept identical bytes.
                if fingerprint(path, limit)? != hash {
                    return Err(Error::Checksum(path.to_owned()));
                }
            }
            Err(e) => return Err(e.error.into()),
        }
    }
    if record && !recorded {
        let mut temp = NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
        writeln!(temp, "{hash}")?;
        temp.as_file().sync_all()?;
        if let Err(e) = temp.persist_noclobber(sidecar) {
            if e.error.kind() != ErrorKind::AlreadyExists {
                return Err(e.error.into());
            }
            verify()?;
        }
    }
    Ok((data, hash))
}

fn validate(path: &Path, field: &Field) -> Result<(), Error> {
    // Bound the decoded allocation before reading any image data.
    let header = seiza_image_io::read_header(path)?;
    validate_header(&header, field)?;
    let image = seiza_image_io::read_image(path, &Default::default())?.image;
    if image.channels != 1
        || (image.width, image.height) != field.size
        || !image.samples.iter().any(|v| v.is_finite())
    {
        return Err(Error::InvalidField(
            field.id.clone(),
            "no usable mono sky pixels",
        ));
    }
    Ok(())
}

fn validate_header(header: &seiza_image_io::FitsHeader, field: &Field) -> Result<(), Error> {
    let value = |key: &str| header.cards.iter().find(|(k, _)| k == key).map(|(_, v)| v);
    let number = |key: &str| value(key).and_then(|v| v.as_f64());
    let text = |key: &str| value(key).and_then(|v| v.as_str()).map(str::trim);
    let invalid = |reason| Error::InvalidField(field.id.clone(), reason);
    let bitpix = if matches!(field.product, Product::Shassa) {
        32.0
    } else {
        -32.0
    };
    if number("NAXIS") != Some(2.0)
        || number("NAXIS1") != Some(field.size.0 as f64)
        || number("NAXIS2") != Some(field.size.1 as f64)
        || number("BITPIX") != Some(bitpix)
    {
        return Err(invalid(
            "expected a mono image of the requested size and type",
        ));
    }
    let wcs = Wcs::from_fits_values(number, |key| text(key).map(str::to_owned))
        .ok_or_else(|| invalid("missing or singular TAN WCS"))?;
    let centered = |tolerance: f64| {
        let center = wcs.pixel_to_world(
            (field.size.0 - 1) as f64 / 2.0,
            (field.size.1 - 1) as f64 / 2.0,
        );
        let plane = Wcs::from_center_scale_rotation(field.center, (0.0, 0.0), 3600.0, 0.0, false);
        plane
            .world_to_pixel(center.0, center.1)
            .is_some_and(|(u, v)| u.hypot(v) < tolerance)
    };
    match field.product {
        Product::Mdw => {
            let id = text("HLSPTARG").and_then(|s| s.parse::<u16>().ok());
            if text("BUNIT") != Some("Jy")
                || text("HLSPID") != Some("MDW")
                || text("HLSPVER") != Some("DR1")
                || id != field.id.parse().ok()
            {
                return Err(invalid(
                    "expected this calibrated MDW DR1 H-alpha field in Jy",
                ));
            }
            if !(2.8..=3.5).contains(&wcs.scale_arcsec_per_px()) || !centered(0.5) {
                return Err(invalid("unexpected MDW scale or position"));
            }
        }
        Product::Shassa => {
            if text("BUNIT") != Some("dR")
                || text("OBJECT") != Some(&field.id)
                || text("FILTER") != Some("3.0 nm H-Alpha")
                || !text("ORIGIN").is_some_and(|s| s.starts_with("SWARTHMORE COLLEGE"))
            {
                return Err(invalid(
                    "expected this continuum-corrected SHASSA field in dR",
                ));
            }
            if !(45.0..=50.0).contains(&wcs.scale_arcsec_per_px()) || !centered(1.0) {
                return Err(invalid("unexpected SHASSA scale or position"));
            }
        }
        Product::Nsns { fov_deg } => {
            let hips = format!("From HiPS {} ", field.id);
            if !header.history.iter().any(|line| line.starts_with(&hips)) {
                return Err(invalid("unexpected NSNS survey or line"));
            }
            let delta = (wcs.crval.0 - field.center.0 + 180.0).rem_euclid(360.0) - 180.0;
            if !(delta.abs() < 1e-6 && (wcs.crval.1 - field.center.1).abs() < 1e-6) {
                return Err(invalid("unexpected NSNS cutout position"));
            }
            let (width, height) = (field.size.0 as f64, field.size.1 as f64);
            // CDS rounds the spherical span of the longer axis to eight
            // decimal places. Verify both axes in the tangent plane.
            let pitch = 2.0 * (0.5 * fov_deg).to_radians().tan().to_degrees() / width.max(height);
            let [[xx, xy], [yx, yy]] = wcs.cd;
            if !((xx / pitch + 1.0).abs() < 1e-5
                && (yy / pitch - 1.0).abs() < 1e-5
                && xy.abs() < 1e-5 * pitch
                && yx.abs() < 1e-5 * pitch
                && (wcs.crpix.0 - (width - 1.0) * 0.5).abs() <= 1.0
                && (wcs.crpix.1 - (height - 1.0) * 0.5).abs() <= 1.0)
            {
                return Err(invalid("unexpected NSNS sampling or orientation"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use seiza_fits::{FitsHeader, HeaderValue};

    #[test]
    fn shassa_downloads_check_gzip_integrity_and_expanded_size() {
        use flate2::{Compression, write::GzEncoder};
        let dir = tempfile::tempdir().unwrap();
        let compress = |data: &[u8]| {
            let mut out = GzEncoder::new(
                NamedTempFile::new_in(dir.path()).unwrap(),
                Compression::fast(),
            );
            out.write_all(data).unwrap();
            out.finish().unwrap()
        };
        let input = b"decompressed bytes";
        let file = unpack(compress(input)).unwrap();
        assert_eq!(file.path().extension().unwrap(), "fits");
        assert_eq!(fs::read(file.path()).unwrap(), input);
        let broken = compress(input);
        broken.as_file().set_len(16).unwrap();
        assert!(matches!(unpack(broken), Err(Error::Io(_))));
        let large = compress(&vec![0; SHASSA_LIMIT as usize + 1]);
        assert!(matches!(unpack(large), Err(Error::TooLarge(_))));
    }

    #[test]
    fn an_interrupted_download_or_invalid_index_leaves_no_entry() {
        let dir = tempfile::tempdir().unwrap();
        let final_file = dir.path().join(MDW_INDEX);
        let mut invalid = NamedTempFile::new_in(dir.path()).unwrap();
        invalid
            .write_all(b"<html>service unavailable</html>")
            .unwrap();
        let result = checked(
            &final_file,
            Some(invalid),
            INDEX_LIMIT,
            true,
            footprint::parse_index,
        );
        assert!(matches!(result, Err(Error::Index(_))));
        assert_eq!(dir.path().read_dir().unwrap().count(), 0);
        let mut truncated = tempfile::Builder::new()
            .suffix(".fits")
            .tempfile_in(dir.path())
            .unwrap();
        truncated.write_all(b"not a complete file").unwrap();
        let field = cutout();
        let result = checked(
            &dir.path().join(&field.filename),
            Some(truncated),
            IMAGE_LIMIT,
            true,
            |path| validate(path, &field),
        );
        assert!(matches!(result, Err(Error::Image(_))));
        assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    }

    #[test]
    fn a_racing_writer_cannot_replace_a_different_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("example.csv");
        let put = |bytes: &[u8]| {
            let mut temp = NamedTempFile::new_in(dir.path()).unwrap();
            temp.write_all(bytes).unwrap();
            checked(&path, Some(temp), INDEX_LIMIT, true, |_| Ok(()))
        };
        let hash = put(b"original").unwrap().1;
        assert_eq!(put(b"original").unwrap().1, hash);
        assert!(matches!(put(b"changed"), Err(Error::Checksum(_))));
        assert_eq!(fs::read(&path).unwrap(), b"original");
        assert_eq!(dir.path().read_dir().unwrap().count(), 2);
        assert!(matches!(
            checked(&path, None, 2, false, |_| Ok(())),
            Err(Error::TooLarge(_))
        ));
    }

    fn cutout() -> Field {
        let wcs = Wcs::from_center_scale_rotation((0.0, 45.0), (31.5, 15.5), 4.2, 20.0, false);
        footprint::Target::new(&wcs, 64, 32)
            .unwrap()
            .nsns(Survey::NsnsOiii)
            .unwrap()
    }

    #[test]
    fn a_cutout_must_have_the_right_line_position_scale_and_shape() {
        use HeaderValue::{Float, Integer, String as Text};
        let field = cutout();
        let Product::Nsns { fov_deg } = field.product else {
            unreachable!()
        };
        let (w, h) = field.size;
        let pitch = 2.0 * (0.5 * fov_deg).to_radians().tan().to_degrees() / w.max(h) as f64;
        let header = FitsHeader {
            cards: [
                ("NAXIS", Integer(2)),
                ("BITPIX", Integer(-32)),
                ("NAXIS1", Integer(w as i64)),
                ("NAXIS2", Integer(h as i64)),
                ("CRVAL1", Float(360.0)),
                ("CRVAL2", Float(45.0)),
                ("CRPIX1", Float(w as f64 / 2.0)),
                ("CRPIX2", Float(h as f64 / 2.0)),
                ("CTYPE1", Text("RA---TAN".into())),
                ("CTYPE2", Text("DEC--TAN".into())),
                ("CDELT1", Float(-pitch)),
                ("CDELT2", Float(pitch)),
            ]
            .into_iter()
            .map(|(k, v)| (k.into(), v))
            .collect(),
            history: vec![format!("From HiPS {} at CDS", field.id)],
            comments: Vec::new(),
        };
        validate_header(&header, &field).unwrap();
        for (key, value) in [
            ("NAXIS2", Integer(77)),
            ("CRVAL1", Float(0.01)),
            ("CRPIX2", Float(0.0)),
            ("CDELT1", Float(pitch)),
            ("CDELT2", Float(2.0 * pitch)),
        ] {
            let mut wrong = header.clone();
            wrong.cards.iter_mut().find(|(k, _)| k == key).unwrap().1 = value;
            assert!(matches!(
                validate_header(&wrong, &field),
                Err(Error::InvalidField(_, _))
            ));
        }
        let mut wrong = header;
        wrong.history[0] = "From HiPS simg.de/P/NSNS/DR0_2/halpha at CDS".into();
        assert!(matches!(
            validate_header(&wrong, &field),
            Err(Error::InvalidField(_, _))
        ));
    }
}
