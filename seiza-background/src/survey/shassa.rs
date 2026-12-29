//! Southern H-Alpha Sky Survey Atlas, continuum-corrected fields in dR.
//! The published table lists B1950 first. Use the J2000 columns.

use super::{
    Error,
    footprint::{Field, Product},
};
use std::{collections::BTreeSet, fs, path::Path};

pub(super) const INDEX_URL: &str = "https://amundsen.swarthmore.edu/SHASSA/table_by_field.html";
const IMAGES: &str = "https://amundsen.swarthmore.edu/SHASSA/Images";

pub(super) fn parse_index(path: &Path) -> Result<Vec<Field>, Error> {
    let mut fields = Vec::new();
    let mut seen = BTreeSet::new();
    let table = fs::read_to_string(path)?;
    for entry in table.split("href=\"ImagePages/").skip(1) {
        let (id, center) =
            row(entry).ok_or_else(|| Error::Index("unexpected SHASSA field row".into()))?;
        if !seen.insert(id) {
            return Err(Error::Index(format!("duplicate SHASSA field {id}")));
        }
        let filename = format!("{id}.fl.fits");
        fields.push(Field {
            product: Product::Shassa,
            id: id.to_owned(),
            url: format!("{IMAGES}/{filename}.gz"),
            filename,
            coverage: None,
            center,
            size: (1014, 998),
        });
    }
    // This is a fixed, completed atlas. Refuse a truncated HTML response.
    if fields.len() != 542 {
        return Err(Error::Index(format!(
            "expected 542 SHASSA fields, found {}",
            fields.len()
        )));
    }
    Ok(fields)
}

fn row(entry: &str) -> Option<(&str, (f64, f64))> {
    let (entry, _) = entry.split_once("</tr>")?;
    let (id, rest) = entry.split_once(".html\"")?;
    if id.len() != 3 || !id.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut columns = rest.split("<td align=right>").skip(3);
    let (hours, minutes) = columns.next()?.split_once("<sup>h</sup>")?;
    let (degrees, arcminutes) = columns.next()?.split_once("<sup>o</sup>")?;
    let h: u8 = hours.parse().ok()?;
    let m: u8 = minutes.split_once("<sup>m</sup>")?.0.parse().ok()?;
    let d: i16 = degrees.parse().ok()?;
    let arcminutes = arcminutes.split_once('\'')?.0;
    // Near zero the table prints e.g. +00 degrees 0-11 minutes.
    let am: i16 = if let Some(negative) = arcminutes.strip_prefix("0-") {
        -i16::from(negative.parse::<u8>().ok()?)
    } else {
        arcminutes.parse().ok()?
    };
    let sign = if degrees.starts_with('-') { -1.0 } else { 1.0 };
    let ra = f64::from(h) * 15.0 + f64::from(m) / 4.0;
    let dec = f64::from(d) + sign * f64::from(am) / 60.0;
    (m <= 60 && am.unsigned_abs() <= 60 && ra <= 360.0 && dec.abs() <= 90.0)
        .then_some((id, (ra, dec)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn uses_j2000_and_keeps_negative_arcminutes_at_the_equator() {
        let mut index = tempfile::NamedTempFile::new().unwrap();
        // Generated rows follow the published table's unusual formatting
        // near zero. The directory always comes from the known origin.
        let line = |id: usize| {
            format!(
                r#"<tr><td><a href="ImagePages/{id:03}.html">field</a></td><td align=right>B1950 RA</td><td align=right>B1950 Dec</td><td align=right>01<sup>h</sup>30<sup>m</sup></td><td align=right>+00<sup>o</sup>0-11'</td></tr>"#
            )
        };
        writeln!(index, "{}", line(1)).unwrap();
        assert!(matches!(parse_index(index.path()), Err(Error::Index(_))));
        for i in 2..=542 {
            writeln!(index, "{}", line(i)).unwrap();
        }
        let fields = parse_index(index.path()).unwrap();
        let first = &fields[0];
        assert_eq!(first.id, "001");
        assert_eq!(first.center, (22.5, -11.0 / 60.0));
        assert_eq!(first.url, format!("{IMAGES}/001.fl.fits.gz"));
        assert!(row("../outside.html\"</tr>").is_none());
        writeln!(index, "{}", line(1)).unwrap();
        assert!(matches!(parse_index(index.path()), Err(Error::Index(_))));
    }
}
