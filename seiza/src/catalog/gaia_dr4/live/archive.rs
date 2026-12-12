use super::calibration::{Band, sample};
use super::{GaiaDr4Spectrum, GaiaDr4XpError};
use bytes::Bytes;
use parquet::errors::{ParquetError, Result as ParquetResult};
use parquet::file::reader::{ChunkReader, FileReader, Length, SerializedFileReader};
use parquet::file::statistics::Statistics;
use parquet::record::{Field, Row};
use parquet::schema::types::Type;
use reqwest::header::{ACCEPT_ENCODING, CONTENT_RANGE, RANGE};
use std::collections::BTreeMap;
use std::io::{self, Read};
use tokio::runtime::Handle;

pub(super) const ARCHIVE: &str =
    "https://cdn.gea.esac.esa.int/Gaia/gdr4/Spectroscopy/XpContinuousMeanSpectrum/";
const SPECTRUM_COLUMNS: &[&str] = &[
    "source_id",
    "bp_coefficients",
    "bp_coefficient_errors",
    "bp_coefficient_correlations",
    "rp_coefficients",
    "rp_coefficient_errors",
    "rp_coefficient_correlations",
];

fn archive_error(error: impl ToString) -> GaiaDr4XpError {
    GaiaDr4XpError::Archive(error.to_string())
}

fn region_code(id: u64) -> String {
    use std::fmt::Write;
    // A level-12 NESTED HEALPix number occupies the high bits of a Gaia ID.
    let pixel = id >> 35;
    let mut code = format!("{:X}", pixel >> 24);
    for shift in (0..24).step_by(2).rev() {
        write!(code, "{}", (pixel >> shift) & 3).expect("writing to String");
    }
    code
}

pub(super) struct ArchiveFile {
    path: String,
    size: u64,
    sources: Vec<u64>,
}

impl ArchiveFile {
    pub(super) fn for_sources(inventory: &str, ids: &[u64]) -> Result<Vec<Self>, GaiaDr4XpError> {
        let mut regions: BTreeMap<&str, Vec<(&str, u64)>> = BTreeMap::new();
        for line in inventory.lines() {
            let (path, size) = line
                .split_once('\t')
                .ok_or_else(|| archive_error("invalid line in XP file inventory"))?;
            let components: Vec<_> = path.split('/').collect();
            let [".", "data", region, sector, name] = components.as_slice() else {
                return Err(archive_error("invalid XP archive path"));
            };
            let region = region
                .strip_prefix("region=")
                .filter(|region| {
                    let mut bytes = region.bytes();
                    bytes
                        .next()
                        .is_some_and(|b| matches!(b, b'0'..=b'9' | b'A'..=b'B'))
                        && bytes.all(|b| matches!(b, b'0'..=b'3'))
                })
                .ok_or_else(|| archive_error("invalid XP region"))?;
            if !sector.strip_prefix("sector_").is_some_and(|number| {
                !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit())
            }) || !name
                .strip_prefix("XpContinuousMeanSpectrum_")
                .and_then(|name| name.strip_suffix(".parquet"))
                .is_some_and(|name| {
                    !name.is_empty()
                        && name
                            .bytes()
                            .all(|b| b.is_ascii_digit() || b == b'_' || matches!(b, b'A'..=b'B'))
                })
            {
                return Err(archive_error("invalid XP file name"));
            }
            let size = size.parse().map_err(archive_error)?;
            regions.entry(region).or_default().push((&path[2..], size));
        }
        if regions.is_empty() {
            return Err(archive_error("empty XP file inventory"));
        }

        let mut by_region: BTreeMap<&str, Vec<u64>> = BTreeMap::new();
        for &id in ids {
            let code = region_code(id);
            let mut matches = (1..=code.len())
                .filter_map(|end| regions.get_key_value(&code[..end]).map(|(key, _)| *key));
            if let Some(region) = matches.next() {
                if matches.next().is_some() {
                    return Err(archive_error(format!("overlapping XP regions for {id}")));
                }
                by_region.entry(region).or_default().push(id);
            }
        }
        Ok(by_region
            .into_iter()
            .flat_map(|(region, sources)| {
                regions[region].iter().map(move |&(path, size)| Self {
                    path: path.into(),
                    size,
                    sources: sources.clone(),
                })
            })
            .collect())
    }

    pub(super) fn read(
        self,
        http: reqwest::Client,
        runtime: Handle,
    ) -> Result<BTreeMap<u64, GaiaDr4Spectrum>, GaiaDr4XpError> {
        self.read_spectra(http, runtime)
            .map_err(|error| archive_error(format!("{}: {error}", self.path)))
    }

    fn read_spectra(
        &self,
        http: reqwest::Client,
        runtime: Handle,
    ) -> Result<BTreeMap<u64, GaiaDr4Spectrum>, GaiaDr4XpError> {
        let reader = SerializedFileReader::new(RemoteFile {
            http,
            runtime,
            url: format!("{ARCHIVE}{}", self.path),
            size: self.size,
        })
        .map_err(archive_error)?;
        let schema = reader.metadata().file_metadata().schema_descr();
        let source_column = schema
            .columns()
            .iter()
            .position(|col| col.name() == "source_id")
            .ok_or_else(|| archive_error("missing source_id column"))?;
        let project = |names: &[&str]| {
            let fields = names
                .iter()
                .map(|name| {
                    schema
                        .root_schema()
                        .get_fields()
                        .iter()
                        .find(|field| field.name() == *name)
                        .cloned()
                        .ok_or_else(|| archive_error(format!("missing {name} column")))
                })
                .collect::<Result<_, _>>()?;
            Type::group_type_builder(schema.root_schema().name())
                .with_fields(fields)
                .build()
                .map_err(archive_error)
        };
        let ids = project(&["source_id"])?;
        let full = project(SPECTRUM_COLUMNS)?;
        let mut spectra = BTreeMap::new();
        for (index, group) in reader.metadata().row_groups().iter().enumerate() {
            if let Some(Statistics::Int64(stats)) = group.column(source_column).statistics()
                && let (Some(&min), Some(&max)) = (stats.min_opt(), stats.max_opt())
                && min > 0
                && max >= min
            {
                let first = self.sources.partition_point(|&id| id < min as u64);
                if self.sources.get(first).is_none_or(|&id| id > max as u64) {
                    continue;
                }
            }
            let group = reader.get_row_group(index).map_err(archive_error)?;
            let mut wanted = Vec::new();
            for (index, row) in group
                .get_row_iter(Some(ids.clone()))
                .map_err(archive_error)?
                .enumerate()
            {
                let id = row_id(&row.map_err(archive_error)?)?;
                if self.sources.binary_search(&id).is_ok() {
                    wanted.push(index);
                }
            }
            if wanted.is_empty() {
                continue;
            }

            let mut rows = group
                .get_row_iter(Some(full.clone()))
                .map_err(archive_error)?;
            let mut consumed = 0;
            for index in wanted {
                let row = rows
                    .nth(index - consumed)
                    .ok_or_else(|| archive_error("missing expected XP row"))?
                    .map_err(archive_error)?;
                consumed = index + 1;
                let id = row_id(&row)?;
                let fields = row.into_columns();
                let spectrum = sample(read_band(&fields[1..4])?, read_band(&fields[4..7])?)?;
                if spectra.insert(id, spectrum).is_some() {
                    return Err(archive_error(format!("duplicate XP spectrum for {id}")));
                }
            }
        }
        Ok(spectra)
    }
}

fn row_id(row: &Row) -> Result<u64, GaiaDr4XpError> {
    match row.get_column_iter().next() {
        Some((_, Field::Long(id))) if *id > 0 => Ok(*id as u64),
        _ => Err(archive_error("invalid XP source_id")),
    }
}

fn read_band(fields: &[(String, Field)]) -> Result<Option<Band>, GaiaDr4XpError> {
    let array = |field: &(String, Field)| match &field.1 {
        Field::ListInternal(list) => list
            .elements()
            .iter()
            .map(|value| match value {
                Field::Double(value) => Ok(*value),
                Field::Float(value) => Ok(f64::from(*value)),
                Field::Null => Ok(f64::NAN),
                _ => Err(archive_error(format!("invalid element in {}", field.0))),
            })
            .collect::<Result<_, _>>(),
        _ => Err(archive_error(format!("invalid {} column", field.0))),
    };
    if matches!(&fields[0].1, Field::Null)
        || matches!(&fields[0].1, Field::ListInternal(list) if list.elements().is_empty())
    {
        return Ok(None);
    }
    Ok(Some(Band {
        coefficients: array(&fields[0])?,
        errors: array(&fields[1])?,
        correlations: array(&fields[2])?,
    }))
}

#[derive(Clone)]
struct RemoteFile {
    http: reqwest::Client,
    runtime: Handle,
    url: String,
    size: u64,
}

impl Length for RemoteFile {
    fn len(&self) -> u64 {
        self.size
    }
}

impl ChunkReader for RemoteFile {
    type T = RangeReader;

    fn get_read(&self, start: u64) -> ParquetResult<Self::T> {
        Ok(RangeReader {
            file: self.clone(),
            position: start,
            buffer: Bytes::new(),
        })
    }

    fn get_bytes(&self, start: u64, length: usize) -> ParquetResult<Bytes> {
        if length == 0 {
            return Ok(Bytes::new());
        }
        let end = start
            .checked_add(length as u64)
            .filter(|&end| end <= self.size)
            .ok_or_else(|| ParquetError::General("invalid XP byte range".into()))?
            - 1;
        self.runtime.block_on(async {
            let request_error = |error| ParquetError::External(Box::new(error));
            let response = self
                .http
                .get(&self.url)
                .header(RANGE, format!("bytes={start}-{end}"))
                .header(ACCEPT_ENCODING, "identity")
                .send()
                .await
                .map_err(request_error)?
                .error_for_status()
                .map_err(request_error)?;
            let expected = format!("bytes {start}-{end}/{}", self.size);
            if response.status() != reqwest::StatusCode::PARTIAL_CONTENT
                || response
                    .headers()
                    .get(CONTENT_RANGE)
                    .and_then(|h| h.to_str().ok())
                    != Some(expected.as_str())
            {
                return Err(ParquetError::General(format!(
                    "archive did not return {expected}"
                )));
            }
            let bytes = response.bytes().await.map_err(request_error)?;
            if bytes.len() != length {
                return Err(ParquetError::EOF("short XP archive response".into()));
            }
            Ok(bytes)
        })
    }
}

struct RangeReader {
    file: RemoteFile,
    position: u64,
    buffer: Bytes,
}

impl Read for RangeReader {
    fn read(&mut self, target: &mut [u8]) -> io::Result<usize> {
        if target.is_empty() || self.position == self.file.size {
            return Ok(0);
        }
        if self.buffer.is_empty() {
            let length = (self.file.size.saturating_sub(self.position)).min(64 * 1024);
            self.buffer = self
                .file
                .get_bytes(self.position, length as usize)
                .map_err(io::Error::other)?;
        }
        let size = target.len().min(self.buffer.len());
        target[..size].copy_from_slice(&self.buffer.split_to(size));
        self.position += size as u64;
        Ok(size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xp_inventory_matches_variable_depth_gaia_regions() {
        let inventory = concat!(
            "./data/region=2221/sector_001/XpContinuousMeanSpectrum_2221_001_001.parquet\t200\n",
            "./data/region=A01/sector_001/XpContinuousMeanSpectrum_A01_001_001.parquet\t350\n",
        );
        let ids = [1, 1522216674051228544, (10 << 59) + (1 << 55)];
        let files = ArchiveFile::for_sources(inventory, &ids).unwrap();
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].sources, vec![ids[1]]);
        assert_eq!(files[1].sources, vec![ids[2]]);
        assert_eq!(files[1].size, 350);
    }
}
