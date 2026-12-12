//! Fixed-grid linear sampling, using the GaiaXPy 3.0.0 DR4 basic bases.
use super::{GaiaDr4Spectrum, GaiaDr4XpError};
use serde::Deserialize;
use std::sync::LazyLock;

#[derive(Deserialize)]
struct BandModel {
    design: Vec<Vec<f64>>,
    weights: Vec<f64>,
    low: f32,
    high: f32,
    corrections: Vec<(f64, f64, Vec<f64>)>,
}

static MODEL: LazyLock<[BandModel; 2]> = LazyLock::new(|| {
    let data = zstd::stream::decode_all(include_bytes!("dr4-basic.json.zst").as_slice())
        .expect("the bundled XP model is valid zstd");
    serde_json::from_slice(&data).expect("the bundled XP model is valid JSON")
});

pub(super) struct Band {
    pub coefficients: Vec<f64>,
    pub errors: Vec<f64>,
    pub correlations: Vec<f64>,
}

fn evaluate(band: Band, model: &BandModel) -> Result<Vec<[f64; 2]>, GaiaDr4XpError> {
    let size = model.design[0].len();
    if band.coefficients.len() != size
        || band.errors.len() != size
        || band.correlations.len() != size * (size - 1) / 2
        || band.coefficients.iter().any(|v| !v.is_finite())
    {
        return Err(GaiaDr4XpError::Archive(
            "incompatible XP coefficient dimensions".into(),
        ));
    }
    let index_value = band.coefficients[0].clamp(
        model.corrections[0].0,
        model
            .corrections
            .last()
            .expect("band correction table is nonempty")
            .1,
    );
    let (_, _, correction) = model
        .corrections
        .iter()
        .find(|(low, high, _)| (*low..=*high).contains(&index_value))
        .ok_or_else(|| {
            GaiaDr4XpError::Archive("XP coefficient outside its correction table".into())
        })?;
    let coefficients: Vec<_> = band
        .coefficients
        .iter()
        .zip(correction)
        .map(|(a, b)| a + b)
        .collect();
    let mut weighted_errors = vec![0.0; size];
    Ok(model
        .design
        .iter()
        .map(|basis| {
            let flux = coefficients.iter().zip(basis).map(|(c, d)| c * d).sum();
            for (value, (d, error)) in weighted_errors
                .iter_mut()
                .zip(basis.iter().zip(&band.errors))
            {
                *value = d * error;
            }
            // Project the covariance using Gaia's packed lower triangle. The
            // normalization by the fit's standard deviation cancels when its
            // flux uncertainty is rescaled to the catalog's units.
            let mut variance = weighted_errors.iter().map(|v| v * v).sum::<f64>();
            let mut correlations = band.correlations.iter();
            for (index, row) in weighted_errors.iter().enumerate() {
                for col in &weighted_errors[..index] {
                    variance +=
                        2.0 * row * col * correlations.next().expect("validated dimensions");
                }
            }
            [flux, variance.sqrt()]
        })
        .collect())
}

pub(super) fn sample(
    bp: Option<Band>,
    rp: Option<Band>,
) -> Result<GaiaDr4Spectrum, GaiaDr4XpError> {
    let [bp_model, rp_model] = &*MODEL;
    let bp = bp.map(|band| evaluate(band, bp_model)).transpose()?;
    let rp = rp.map(|band| evaluate(band, rp_model)).transpose()?;
    let mut flux = Vec::new();
    let mut flux_error = Vec::new();
    let finite = |value: f64| {
        let value = value as f32;
        value.is_finite().then_some(value)
    };
    for (index, &wavelength) in GaiaDr4Spectrum::WAVELENGTHS_NM.iter().enumerate() {
        let pair = match (&bp, &rp) {
            (Some(bp), Some(rp)) => {
                let [b, r] = [bp_model.weights[index], rp_model.weights[index]];
                [
                    bp[index][0] * b + rp[index][0] * r,
                    (bp[index][1] * b).hypot(rp[index][1] * r),
                ]
            }
            (Some(bp), None) if wavelength < bp_model.high => bp[index],
            (None, Some(rp)) if wavelength > rp_model.low => rp[index],
            _ => [f64::NAN; 2],
        };
        flux.push(finite(pair[0]));
        flux_error.push(finite(pair[1]));
    }
    Ok(GaiaDr4Spectrum { flux, flux_error })
}
