#![cfg(feature = "surveys")]

use seiza_background::survey::{Error, MDW_INDEX, Survey, SurveyOptions, survey_references};
use seiza_core::Wcs;

fn field(id: &str, ra: f64, dec: f64) -> String {
    format!(
        "{id},{},{dec},downloads2/{id}/calibrated_hlsp_MDW_DMO-OBT_stack4k_{id}-Mean-HAlpha_DR1-V2_img.fits\n",
        ra / 15.0
    )
}

#[tokio::test]
async fn mdw_selects_the_interior_panel_and_includes_a_neighbour_for_a_wider_image() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(MDW_INDEX);
    let csv = format!(
        "Field,RA(hours),DEC(degrees),Calibrated\n{}{}{}",
        field("0001", 359.0, 0.0),
        field("0002", 2.0, 0.0),
        field("0003", 300.0, 10.0),
    );
    std::fs::write(&path, &csv).unwrap();
    let mut options = SurveyOptions {
        offline: true,
        plan_only: true,
        cache_dir: Some(dir.path().to_owned()),
        ..Default::default()
    };
    let wcs = Wcs::from_center_scale_rotation((0.36, 0.0), (50.0, 50.0), 1.0, 0.0, false);
    let plan = survey_references(Survey::Mdw, &wcs, 101, 101, &options)
        .await
        .unwrap();
    assert_eq!(plan.len(), 1);
    assert_eq!(plan[0].field, "0001");
    assert_eq!(plan[0].coverage, Some(1.0));
    assert!(!plan[0].cached);
    let wide = Wcs::from_center_scale_rotation((0.36, 0.0), (50.0, 50.0), 100.0, 0.0, false);
    let plan = survey_references(Survey::Mdw, &wide, 101, 101, &options)
        .await
        .unwrap();
    assert_eq!(plan.len(), 2);
    assert_eq!(plan[1].field, "0002");
    options.plan_only = false;
    options.max_fields = 1;
    assert!(matches!(
        survey_references(Survey::Mdw, &wide, 101, 101, &options).await,
        Err(Error::TooManyFields {
            required: 2,
            limit: 1
        })
    ));
    assert!(matches!(
        survey_references(Survey::Mdw, &wcs, 101, 101, &options).await,
        Err(Error::OfflineMiss(_))
    ));
    std::fs::write(&path, csv.replace("downloads2/0001", "../outside")).unwrap();
    assert!(matches!(
        survey_references(Survey::Mdw, &wcs, 101, 101, &options).await,
        Err(Error::Index(_))
    ));
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
}

#[tokio::test]
async fn a_request_is_bound_to_the_line_and_footprint() {
    let dir = tempfile::tempdir().unwrap();
    let options = SurveyOptions {
        cache_dir: Some(dir.path().to_owned()),
        offline: true,
        plan_only: true,
        ..Default::default()
    };
    let wcs = Wcs::from_center_scale_rotation((10.0, 80.0), (299.5, 199.5), 200.0, 30.0, false);
    let mut names = std::collections::HashSet::new();
    for line in [Survey::NsnsHalpha, Survey::NsnsOiii, Survey::NsnsSii] {
        assert_eq!(line.to_string().parse::<Survey>().unwrap(), line);
        let fields = survey_references(line, &wcs, 600, 400, &options)
            .await
            .unwrap();
        assert_eq!(fields.len(), 1);
        let field = &fields[0];
        assert!(field.url.contains("=4096&"));
        assert!(field.url.starts_with("https://alasky.cds.unistra.fr/"));
        assert!(names.insert(field.path.clone()));
        let next = survey_references(line, &wcs, 601, 400, &options)
            .await
            .unwrap();
        assert!(names.insert(next[0].path.clone()));
        assert!(field.sha256.is_none());
    }
    assert!(matches!(
        survey_references(Survey::NsnsSii, &wcs, 0, 1, &options).await,
        Err(Error::InvalidRequest(_))
    ));
    assert!(matches!(
        survey_references(Survey::Mdw, &wcs, 600, 400, &options).await,
        Err(Error::OfflineMiss(_))
    ));
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
}
