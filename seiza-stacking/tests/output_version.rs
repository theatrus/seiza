//! Holds [`seiza_stacking::OUTPUT_VERSION`] to the output it promises.
//!
//! Each case stacks or combines fixed synthetic frames and compares a summary
//! of the result with the one recorded here. A change that moves a summary
//! changes what callers' cached stacks and masters would hold: set
//! `OUTPUT_VERSION` to the release that ships the change, and record the new
//! summary, which the failure prints.

use seiza_fits::{HeaderValue, WriteHeaderCard};
use seiza_stacking::{
    BatchStackOptions, CalibrationMasters, CancelSignal, CfaIntegration, Continue,
    ContinuumClippingOrigin, DefectDetectionOptions, Demosaic, DrizzleOptions, FileCalibration,
    FitsFrame, FrameAcceptanceCriteria, FrameDisposition, FrameSelectionOptions, FrameWeighting,
    GpuOptions, ImpulseFilterOptions, Interpolation, LinearImage, LiveStacker, MasterBuildOptions,
    MasterFrameKind, NormalizationMode, RegistrationModel, RejectionMode, StackOptions,
    StackSnapshot, build_master_from_fits, detect_defects, write_master_fits_f32,
    write_processed_image_fits_f32,
};
use std::path::PathBuf;

const WIDTH: usize = 192;
const HEIGHT: usize = 160;

/// Relative to the larger of the recorded value and 1. Platforms differ in
/// the last bits of `exp` and friends; an algorithm change moves far more.
const TOLERANCE: f64 = 1e-5;

#[test]
fn joint_canvas_preserves_filter_only_coverage_and_photometry() {
    use seiza_stacking::CanvasChannel;
    let directory = tempfile::tempdir().unwrap();
    let paths = mosaic_panels(&directory);
    let mut faint = Vec::new();
    for (i, path) in paths[2..].iter().enumerate() {
        let mut frame = seiza_stacking::FitsFrame::open(path).unwrap();
        for pixel in &mut frame.image.data {
            *pixel *= 0.01;
        }
        let path = directory.path().join(format!("faint-{i}.fits"));
        write_processed_image_fits_f32(&path, &frame.image, &frame.headers, &[]).unwrap();
        faint.push(path);
    }
    let groups = vec![
        CanvasChannel {
            paths: paths[..2].to_vec(),
            bias: None,
            dark: None,
            flat: None,
            dark_exposure_seconds: None,
        },
        CanvasChannel {
            paths: faint,
            bias: None,
            dark: None,
            flat: None,
            dark_exposure_seconds: None,
        },
    ];
    let mut options = StackOptions {
        normalization: NormalizationMode::Global,
        gpu: GpuOptions {
            enabled: false,
            ..Default::default()
        },
        ..Default::default()
    };
    options.acceptance.minimum_overlap_fraction = 0.1;
    let mut first = LiveStacker::open_fits_joint_canvas(
        &groups,
        0,
        options.clone(),
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    assert_eq!(first.view().accepted_frames, 0);
    assert!(first.view().width > MOSAIC_PANEL.0 * 3 / 2);
    let mut second = first
        .open_fits_on_canvas(
            &groups[1].paths,
            None,
            None,
            None,
            None,
            options.clone(),
            |_, _, _, _| Continue::Yes,
        )
        .unwrap();
    for path in &groups[0].paths {
        admit(first.push_fits(path).unwrap());
    }
    for path in &groups[1].paths {
        admit(second.push_fits(path).unwrap());
    }
    let a = first.snapshot().unwrap();
    let b = second.snapshot().unwrap();
    assert_eq!(
        (a.image.width, a.image.height),
        (b.image.width, b.image.height)
    );
    let a_only = a
        .image
        .data
        .iter()
        .zip(&b.image.data)
        .filter(|(a, b)| a.is_finite() && !b.is_finite())
        .count();
    let b_only = a
        .image
        .data
        .iter()
        .zip(&b.image.data)
        .filter(|(a, b)| !a.is_finite() && b.is_finite())
        .count();
    assert!(
        a_only > a.image.data.len() / 4 && b_only > b.image.data.len() / 4,
        "{a_only}, {b_only}"
    );
    let paired: Vec<_> = a
        .image
        .data
        .iter()
        .zip(&b.image.data)
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .collect();
    assert!(paired.len() > 1000);
    let ratio = paired.iter().map(|(_, b)| f64::from(**b)).sum::<f64>()
        / paired.iter().map(|(a, _)| f64::from(**a)).sum::<f64>();
    assert!((ratio - 0.01).abs() < 0.001, "{ratio}");
    assert!(
        LiveStacker::open_fits_joint_canvas(
            &groups,
            0,
            options.clone(),
            usize::MAX,
            |_, _, _, _| Continue::No
        )
        .is_err()
    );
    assert!(
        LiveStacker::open_fits_joint_canvas(
            &groups,
            2,
            options.clone(),
            usize::MAX,
            |_, _, _, _| Continue::Yes
        )
        .is_err()
    );
    assert!(
        LiveStacker::open_fits_joint_canvas(&groups, 0, options, 10, |_, _, _, _| Continue::Yes)
            .is_err()
    );
}

#[test]
fn shared_mosaic_canvas_keeps_geometry_and_channel_brightness_separate() {
    let directory = tempfile::tempdir().unwrap();
    let paths = mosaic_panels(&directory);
    let channel: Vec<_> = paths
        .iter()
        .enumerate()
        .map(|(index, path)| {
            let mut frame = seiza_stacking::FitsFrame::open(path).unwrap();
            for pixel in &mut frame.image.data {
                *pixel *= 0.25;
            }
            let path = directory.path().join(format!("oiii-{index}.fits"));
            write_processed_image_fits_f32(&path, &frame.image, &frame.headers, &[]).unwrap();
            path
        })
        .collect();
    let mut options = StackOptions {
        normalization: NormalizationMode::Global,
        gpu: GpuOptions {
            enabled: false,
            ..GpuOptions::default()
        },
        ..StackOptions::default()
    };
    options.acceptance.minimum_overlap_fraction = 0.1;
    let mut source = LiveStacker::open_fits_expanding(
        &paths,
        None,
        None,
        None,
        None,
        options.clone(),
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    let context = directory.path().join("canvas.seiza-stack");
    for path in &paths {
        admit(source.push_fits(path).unwrap());
    }
    source.save_context(&context).unwrap();
    let restored = LiveStacker::open_context(&context).unwrap();
    let mut first = source
        .open_fits_on_canvas(
            &paths,
            None,
            None,
            None,
            None,
            options.clone(),
            |_, _, _, _| Continue::Yes,
        )
        .unwrap();
    let mut second = restored
        .open_fits_on_canvas(
            &channel,
            None,
            None,
            None,
            None,
            options.clone(),
            |_, _, _, _| Continue::Yes,
        )
        .unwrap();
    assert!(!second.reference_is_integrated());
    assert_eq!(second.view().accepted_frames, 0);
    assert_eq!(source.view().accepted_frames as usize, paths.len());
    assert_eq!(first.reference_headers(), second.reference_headers());
    for path in &paths {
        admit(first.push_fits(path).unwrap());
    }
    for path in &channel {
        admit(second.push_fits(path).unwrap());
    }
    let a = first.snapshot().unwrap();
    let b = second.snapshot().unwrap();
    assert_eq!(
        (a.image.width, a.image.height),
        (b.image.width, b.image.height)
    );
    let mut paired = 0;
    for (&a, &b) in a.image.data.iter().zip(&b.image.data) {
        if a.is_finite() && b.is_finite() {
            assert!(
                (a * 0.25 - b).abs() < 0.005 * a.abs().max(1.0),
                "{a} -> {b}"
            );
            paired += 1;
        }
    }
    assert!(paired > a.image.data.len() / 2);
    assert!(
        source
            .open_fits_on_canvas(
                &channel,
                None,
                None,
                None,
                None,
                options.clone(),
                |_, _, _, _| Continue::No,
            )
            .is_err()
    );
    options.bin_factor = 2;
    assert!(
        source
            .open_fits_on_canvas(&channel, None, None, None, None, options, |_, _, _, _| {
                Continue::Yes
            },)
            .err()
            .unwrap()
            .to_string()
            .contains("bin factor")
    );
}

#[rustfmt::skip]
const MONO_DEFAULT: &[f64] = &[
    1.4835510e2, 2.8592231e2, 3.9204758e3, 9.7156273e1, 9.9581932e1, 1.0100323e2,
    1.1871532e2, 1.0544968e2, 9.7902931e1, 1.0035307e2, 1.0213988e2, 1.0341476e2,
    1.0482466e2, 9.8180191e1, 1.0143280e2, 3.7782477e2, 1.0442571e2, 1.0646262e2,
    1.0008590e2, 1.0090702e2, 1.0369869e2, 1.0641956e2, 1.0768224e2, 1.0096002e2,
    1.7523038e2, 1.0491113e2, 1.0702999e2, 1.1143148e2,
];
#[rustfmt::skip]
const MONO_SELECTED: &[f64] = &[
    1.4623915e2, 2.6674309e2, 3.3138757e3, 9.6941544e1, 9.9409340e1, 1.0037880e2, 1.3246945e2,
    1.0479386e2, 9.7747719e1, 9.9764702e1, 1.0159086e2, 1.0316692e2, 1.0551293e2, 9.8309464e1,
    1.0077248e2, 1.0308546e2, 1.0458808e2, 1.0695569e2, 1.0029667e2, 1.0047546e2, 1.0310334e2,
    1.0540090e2, 1.0721133e2, 1.0067213e2, 1.9995909e2, 1.0420575e2, 1.0640292e2, 1.1696678e2,
];
#[rustfmt::skip]
const REFERENCE_AMONG_STARLESS: &[f64] = &[
    3.0000000e0, 5.0000000e0, 1.5009778e2, 2.9125014e2, 4.2147666e3, 1.0076688e2, 1.0177928e2,
    1.0306745e2, 1.0565253e2, 1.0791042e2, 1.0015804e2, 1.0319774e2, 1.0502040e2, 1.0792789e2,
    1.0826644e2, 1.0157822e2, 1.0267902e2, 1.0773729e2, 1.0825873e2, 1.1014462e2, 1.0316039e2,
    1.0500930e2, 1.0660213e2, 1.1032571e2, 1.1108978e2, 1.0342917e2, 1.0552921e2, 1.0821462e2,
    1.0945797e2, 2.2342148e3,
];
const MONO_CONFIGURED: &[f64] = &[
    1.4675320e2,
    2.8365085e2,
    4.0270366e3,
    9.7660736e1,
    1.0006578e2,
    1.0114170e2,
    1.1516280e2,
    1.0545539e2,
    9.8243484e1,
    1.0052736e2,
    1.0235727e2,
    1.0338194e2,
    1.0461739e2,
    9.8308769e1,
    1.0222260e2,
    4.3157071e2,
    1.0448914e2,
    1.0629512e2,
    1.0026187e2,
    1.0075533e2,
    1.0352768e2,
    1.0659035e2,
    1.0763119e2,
    1.0115057e2,
    1.6431621e2,
    1.0507720e2,
    1.0692920e2,
    1.1130820e2,
];
#[rustfmt::skip]
const BAYER_DEFAULT: &[f64] = &[
    4.5997909e2, 5.6700967e2, 5.5486519e3, 3.4617752e2, 4.2780089e2, 4.1672310e3,
    2.3022666e2, 2.8343051e2, 2.7395906e3, 4.0003683e2, 3.0023581e2, 2.0065260e2,
    4.0085056e2, 3.0008279e2, 2.0111510e2, 4.0071625e2, 3.0122803e2, 1.9936935e2,
    4.2822186e2, 3.2929889e2, 2.1589828e2, 4.0070880e2, 3.0015631e2, 2.0029289e2,
    3.9967078e2, 2.9972723e2, 2.0029242e2, 4.0132016e2, 3.0027393e2, 1.9899487e2,
    4.0048090e2, 3.0053088e2, 2.0024478e2, 3.9874377e2, 2.9950262e2, 2.0064078e2,
    3.9835126e2, 2.9881433e2, 1.9862039e2, 3.9781042e2, 2.9859549e2, 2.0001193e2,
    4.0229999e2, 3.0093875e2, 2.0069858e2, 4.0114334e2, 2.9982175e2, 2.0000229e2,
    3.9900464e2, 2.9965771e2, 1.9908920e2, 3.9859332e2, 2.9932312e2, 1.9946545e2,
    4.0095612e2, 3.0028061e2, 2.0119962e2, 3.9827237e2, 2.9866693e2, 1.9951340e2,
    3.9935376e2, 3.0045358e2, 1.9897159e2, 4.0024432e2, 3.0033688e2, 2.0081078e2,
    4.0007721e2, 2.9931595e2, 1.9919868e2, 3.9992365e2, 3.0025327e2, 1.9911864e2,
    5.0519611e2, 3.8917441e2, 2.5463911e2, 3.9861279e2, 3.0019730e2, 1.9942378e2,
    4.0142902e2, 3.0100272e2, 1.9984351e2, 4.0275519e2, 3.0402594e2, 2.0407870e2,
];
#[rustfmt::skip]
const BINNED: &[f64] = &[
    1.4311715e2, 2.4653842e2, 2.9428250e3, 9.8566231e1, 1.0354869e2, 1.0185313e2,
    1.0289874e2, 1.0433101e2, 9.8669312e1, 1.0080196e2, 1.0262335e2, 1.5487537e3,
    1.0499112e2, 3.2784250e2, 1.0115610e2, 1.0298831e2, 1.0412970e2, 1.0742923e2,
    1.0033507e2, 2.2662872e2, 1.0329276e2, 1.0484836e2, 5.1373145e2, 1.0109541e2,
    1.1836398e2, 1.0411025e2, 1.0556331e2, 1.0695666e2,
];
#[rustfmt::skip]
const FULL_RESOLUTION: &[f64] = &[
    1.4310797e2, 2.6825418e2, 3.6725220e3, 9.7422989e1, 9.9715958e1, 1.0107971e2,
    1.1757957e2, 1.0521172e2, 9.8150475e1, 1.0046536e2, 1.0211687e2, 1.0329865e2,
    1.0460469e2, 9.8414558e1, 1.0147755e2, 1.0316610e2, 1.0423871e2, 1.0615415e2,
    1.0020127e2, 1.0096130e2, 1.0359206e2, 1.0612683e2, 1.0727988e2, 1.0100352e2,
    1.7025096e2, 1.0470015e2, 1.0667790e2, 1.1075444e2,
];
#[rustfmt::skip]
const SUPERPIXEL: &[f64] = &[
    4.5056642e2, 5.1461645e2, 3.7941848e3, 3.4991561e2, 4.2811706e2, 3.7417290e3,
    2.2169566e2, 2.4952920e2, 1.9389568e3, 4.0112073e2, 2.9977878e2, 2.0000548e2,
    4.0481573e2, 3.0254874e2, 2.0079019e2, 4.0097467e2, 2.9991870e2, 2.0088794e2,
    4.0043704e2, 3.0047525e2, 1.9980557e2, 3.9878918e2, 3.0012012e2, 2.0062187e2,
    3.9961615e2, 2.9866693e2, 2.0009059e2, 4.0098495e2, 3.0070251e2, 1.9977524e2,
    3.9968878e2, 3.0110107e2, 2.0002367e2, 2.2513330e3, 2.0821128e3, 9.0497809e2,
    3.9951294e2, 2.9996356e2, 1.9996620e2, 7.0606750e2, 6.3206653e2, 3.0315860e2,
    4.0049579e2, 3.0004858e2, 1.9898215e2, 4.0048694e2, 2.9974792e2, 1.9960785e2,
    4.0029657e2, 2.9866653e2, 1.9957559e2, 4.0279974e2, 3.0297729e2, 2.0015086e2,
    4.0091287e2, 2.9898071e2, 1.9929868e2, 5.5209436e2, 4.5315872e2, 2.6305588e2,
    3.9998114e2, 2.9879013e2, 2.0003249e2, 3.9933450e2, 3.0003784e2, 1.9961035e2,
    9.3254974e2, 8.2864453e2, 4.1087515e2, 3.9988791e2, 3.0035577e2, 1.9985046e2,
    4.1872589e2, 3.2848203e2, 2.0588953e2, 4.0029883e2, 2.9965512e2, 2.0006384e2,
    3.9799783e2, 2.9996805e2, 1.9934007e2, 3.9979184e2, 2.9921347e2, 2.0013539e2,
];
#[rustfmt::skip]
const BINNED_DRIZZLED: &[f64] = &[
    1.4310613e2, 2.6877686e2, 3.6995620e3, 9.7408691e1, 9.9783958e1, 1.0105090e2,
    1.1783337e2, 1.0524158e2, 9.8157951e1, 1.0044919e2, 1.0214176e2, 1.0327659e2,
    1.0460580e2, 9.8405037e1, 1.0147527e2, 1.0319716e2, 1.0421772e2, 1.0610207e2,
    1.0018525e2, 1.0092257e2, 1.0354213e2, 1.0615263e2, 1.0729715e2, 1.0100514e2,
    1.7140848e2, 1.0446319e2, 1.0666625e2, 1.1061572e2,
];
#[rustfmt::skip]
const MOSAIC_FULL_RESOLUTION: &[f64] = &[2.2331948e2, 4.1443504e2, 5.0030029e3, 1.0010548e2, 1.0351777e2, 1.0383608e2, 1.4219244e2, 1.8869864e2, 1.0145433e2, 2.2181110e2, 9.8302478e2, 1.3625967e2, 1.4574036e2, 1.0225571e2, 1.0347095e2, 1.7035303e2, 1.7491243e2, 1.0640150e2, 1.0193350e2, 1.0151929e2, 1.0316725e2, 1.0595915e2, 1.0708731e2, 2.3934959e2, 1.8370648e2, 1.0550247e2, 8.6661340e2, 1.0833702e2];
#[rustfmt::skip]
const LENS_MOSAIC_SIBLINGS: &[f64] = &[1.1248227e2, 1.3248900e2, 4.2809961e3, 9.9621635e1, 1.0401961e2, 1.0109291e2, 1.1935750e2, 9.7427887e1, 9.9319954e1, 1.0011208e2, 1.0266560e2, 1.6070786e2, 1.0302679e2, 1.0011884e2, 1.0015338e2, 1.0428073e2, 1.0138506e2, 1.0049202e2, 9.9340057e1, 9.8439827e1, 1.0166298e2, 1.0112801e2, 1.0463013e2, 1.1425014e2, 1.0245366e2, 1.0088453e2, 1.0183040e2, 9.8820175e1, 6.0000000e0, 6.1900000e2, 1.0160000e3];
#[rustfmt::skip]
const MOSAIC_CHANGING_GRADIENTS: &[f64] = &[2.5205519e2, 5.0384011e2, 5.8680234e3, 9.8812561e1, 1.0233488e2, 1.0249349e2, 3.3500833e2, 1.0987485e2, 9.9067268e1, 1.5771979e2, 2.3425874e3, 1.3249153e2, 1.1010359e2, 9.9796318e1, 1.0389977e2, 3.5838339e2, 3.0979440e2, 1.0866457e2, 9.6661949e1, 1.0092986e2, 1.0431657e2, 1.0616840e2, 1.3656743e2, 6.1433667e2, 1.1862711e2, 1.2021701e2, 4.9289194e2, 2.3568457e2];
const MILD_LENS_MOSAIC: &[f64] = &[
    1.2960828e2,
    1.6207987e2,
    4.5277393e3,
    1.1111065e2,
    9.6237297e1,
    9.4285904e1,
    9.8662086e1,
    8.9378738e1,
    9.1767075e1,
    8.9939850e1,
    1.0243992e2,
    1.0821124e2,
    1.3069427e2,
    1.0031087e2,
    1.0040606e2,
    1.4348755e2,
    1.1478008e2,
    1.0798113e2,
    1.0999095e2,
    9.3656219e1,
    1.2736690e2,
    9.7731148e1,
    5.2945184e2,
    1.1229792e2,
    1.1016711e2,
    9.6875046e1,
    1.0947740e2,
    9.0252029e1,
    1.0000000e0,
    8.0000000e0,
    9.0300000e2,
    7.0300000e2,
];
const CLIPPED_BAYER_MAP: &[f64] = &[
    1.3575466e-2,
    1.0238972e-1,
    1.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    4.1703831e2,
    3.9800000e2,
];
const MOSAIC_BACKGROUND_REFERENCE: &[f64] = &[
    2.5158797e2,
    5.0328659e2,
    5.8666670e3,
    9.9539192e1,
    1.0163221e2,
    1.0012922e2,
    2.8398230e2,
    1.1400816e2,
    1.0038542e2,
    1.5720122e2,
    2.3802634e3,
    1.2204715e2,
    1.1453600e2,
    1.0172112e2,
    1.0446729e2,
    3.5445032e2,
    3.1716870e2,
    1.1444952e2,
    9.9245110e1,
    1.0214048e2,
    1.0268744e2,
    1.0386150e2,
    1.5108200e2,
    6.1617413e2,
    1.2052737e2,
    1.1987677e2,
    4.5942349e2,
    2.6497351e2,
];
#[rustfmt::skip]
const SHARED_NEBULA_BACKGROUND: &[f64] = &[
    1.0662690e0, -2.7621416e1, 2.3148637e2, 2.6217258e2, 5.2560767e2, 1.3647876e2,
    3.5316037e2, 3.3801196e2, 1.8140225e2, 1.9095937e2, 1.2601199e2, 2.6254865e2,
    4.7366315e2, 2.6814981e2, 2.3112440e2, 7.4395386e1, 1.3285132e2, 5.1343073e2,
    3.0254535e2, 1.4823747e2, 7.5180016e1, 9.7638176e1, 4.0146280e2, 2.9319531e2,
    1.0922065e2, 1.1703941e2, 1.4173183e2, 2.4023395e2, 3.1646753e2, 1.5533604e2,
];
#[rustfmt::skip]
const DARK_MASTER: &[f64] = &[5.0018532e2, 5.0018816e2, 5.0603180e2, 4.9912207e2, 5.0097729e2, 5.0010815e2, 5.0059845e2, 5.0013586e2, 5.0037161e2, 5.0096335e2, 5.0271860e2, 4.9982404e2, 4.9820868e2, 5.0218640e2, 4.9793271e2, 5.0408582e2, 4.9774274e2, 5.0003473e2, 5.0157532e2, 5.0029083e2, 5.0190503e2, 5.0215579e2, 4.9923734e2, 5.0075589e2, 4.9867374e2, 4.9978439e2, 5.0103198e2, 4.9647900e2];
#[rustfmt::skip]
const FLAT_MASTER: &[f64] = &[
    9.9502314e-1, 9.9747827e-1, 1.1070186e0, 8.8392133e-1, 9.7098047e-1, 9.9945378e-1,
    9.7076976e-1, 8.8421541e-1, 9.6401429e-1, 1.0505759e0, 1.0799839e0, 1.0501052e0,
    9.6203160e-1, 9.9122244e-1, 1.0760109e0, 1.1063745e0, 1.0758289e0, 9.9034131e-1,
    9.6445268e-1, 1.0503318e0, 1.0797215e0, 1.0510001e0, 9.6345681e-1, 8.8453329e-1,
    9.7012061e-1, 9.9929720e-1, 9.7092038e-1, 8.8284981e-1,
];

#[rustfmt::skip]
const LANCZOS_FAINT_SKY: &[f64] = &[8.3627119e1, 3.2315326e2, 5.0266499e3, 3.3497566e1, 3.1077627e1, 3.5379463e1, 5.7349735e1, 2.7232866e1, 3.0627705e1, 3.4982132e1, 3.2560734e1, 2.8207228e1, 1.3111811e1, 2.1641768e1, 3.9058727e1, 3.4432831e1, 2.7576889e1, 2.4210505e1, 3.6902695e1, 2.5914249e1, 2.5765648e1, 3.0998714e1, 2.8279078e1, 3.3960361e1, 1.1507903e2, 2.6778532e1, 2.6707981e1, 4.2834343e1];

#[rustfmt::skip]
const AFFINE_PICTURE_TURN: &[f64] = &[
    1.0669281e-1, 1.1753756e-1, 1.6638417e0, 1.0658413e-1, 1.1742865e-1, 1.6473383e0,
    1.0663032e-1, 1.1739160e-1, 1.6708460e0, 7.9387903e-2, 1.2469840e-1, 1.4431113e-1,
    1.0352906e-1, 5.8048442e-2, 5.0183203e-2, 9.3428887e-2, 1.3189806e-1, 1.3447787e-1,
    8.4333435e-2, 5.7701375e-2, 6.2326737e-2, 9.9504538e-2, 1.1294979e-1, 1.0617656e-1,
    1.2195657e-1, 9.2411712e-2, 8.8880800e-2, 1.2643628e-1, 1.4147381e-1, 1.3993628e-1,
    1.2601529e-1, 1.2433796e-1, 1.2500343e-1, 1.2292023e-1, 1.1556477e-1, 1.2180161e-1,
    1.5298671e-1, 1.6316076e-1, 1.4565592e-1, 1.0689178e-1, 9.5012993e-2, 9.8594643e-2,
    1.2339729e-1, 1.4097178e-1, 1.2867332e-1, 1.6638417e0, 1.6473383e0, 1.6708460e0,
    1.4135695e-1, 1.5128052e-1, 1.1765402e-1, 5.9970059e-2, 5.9050225e-2, 9.8070979e-2,
    1.3353065e-1, 1.5430766e-1, 1.2938201e-1, 7.2412282e-2, 6.0513813e-2, 9.1796108e-2,
    1.4548112e-1, 1.4828062e-1, 1.1683086e-1, 8.8169113e-2, 9.1312967e-2, 1.1580082e-1,
    1.2962399e-1, 1.2610015e-1, 1.1469796e-1, 1.0613766e-1, 1.0301665e-1, 1.2225404e-1,
    1.3304092e-1, 1.3246162e-1, 1.2431262e-1, 1.3540144e-1, 1.3351312e-1, 1.2630133e-1,
    9.5993750e-2, 1.0611773e-1, 1.2954190e-1, 1.5752660e-1, 1.3571103e-1, 9.9097133e-2,
];

#[rustfmt::skip]
const NO_REJECTION: &[f64] = &[
    1.4835552e2, 2.8592203e2, 3.9204758e3, 9.7156273e1, 9.9581932e1, 1.0100323e2,
    1.1871532e2, 1.0544968e2, 9.7902931e1, 1.0035307e2, 1.0213988e2, 1.0341476e2,
    1.0482466e2, 9.8180191e1, 1.0143280e2, 3.7782477e2, 1.0442571e2, 1.0646262e2,
    1.0008590e2, 1.0090702e2, 1.0369869e2, 1.0641956e2, 1.0768224e2, 1.0096002e2,
    1.7523038e2, 1.0491113e2, 1.0702999e2, 1.1143148e2,
];

#[rustfmt::skip]
const NO_NORMALIZATION: &[f64] = &[
    1.5167379e2, 2.8597475e2, 3.8939426e3, 1.0108342e2, 1.0350527e2, 1.0490619e2,
    1.2246421e2, 1.0930960e2, 1.0183619e2, 1.0425922e2, 1.0476214e2, 1.0602847e2,
    1.0869564e2, 1.0134892e2, 1.0532454e2, 3.8471097e2, 1.0830507e2, 1.1031990e2,
    1.0398833e2, 1.0323552e2, 1.0593650e2, 1.1028071e2, 1.1153486e2, 1.0413821e2,
    1.7847832e2, 1.0878827e2, 1.1088239e2, 1.1523884e2,
];

#[rustfmt::skip]
const LOCAL_NORMALIZATION: &[f64] = &[
    1.7070597e2, 4.0338009e2, 5.9989072e3, 9.7872574e1, 1.0013402e2, 1.0110046e2,
    1.2720847e2, 1.0561763e2, 9.8493698e1, 1.0039824e2, 1.0240100e2, 1.0306364e2,
    1.0442137e2, 9.8295601e1, 1.0182735e2, 4.3685776e2, 1.0421967e2, 1.0612961e2,
    1.0049208e2, 1.0049834e2, 1.0341342e2, 1.0668638e2, 1.0757182e2, 1.0133639e2,
    2.1256087e2, 1.0495863e2, 1.0714788e2, 1.1260919e2,
];

#[rustfmt::skip]
const REFRACTION: &[f64] = &[1.3991780e2, 6.6624326e2, 2.9518188e4, 1.0128709e2, 1.0028812e2, 1.0036816e2, 9.9808632e1, 9.9786339e1, 9.9635704e1, 9.9259949e1, 1.0202325e2, 1.0022146e2, 9.8683563e1, 1.0001917e2, 9.9167023e1, 9.9006927e1, 1.0113061e2, 1.0012267e2, 9.9943405e1, 1.0034864e2, 9.9516510e1, 1.0033967e2, 1.0045832e2, 9.9889999e1, 9.9135498e1, 1.0037537e2, 9.9310440e1, 1.0167795e2];
const REFRACTION_SIMILARITY: &[f64] = &[
    1.4266275e2,
    7.0291864e2,
    3.1021008e4,
    1.0115686e2,
    9.9657471e1,
    9.9839134e1,
    9.9318756e1,
    9.9558113e1,
    9.9489639e1,
    9.9464806e1,
    1.0262139e2,
    1.0096903e2,
    9.9618156e1,
    1.0016696e2,
    9.9498985e1,
    9.9043755e1,
    1.0145254e2,
    9.9778175e1,
    9.9935211e1,
    1.0098833e2,
    9.8272423e1,
    9.8875946e1,
    9.9647003e1,
    9.8789619e1,
    9.9234718e1,
    1.0029068e2,
    9.9087875e1,
    1.0103389e2,
];

const AFFINE: &[f64] = &[
    1.4835515e2,
    2.8592223e2,
    3.9203108e3,
    9.7157402e1,
    9.9582314e1,
    1.0100320e2,
    1.1871250e2,
    1.0544969e2,
    9.7903038e1,
    1.0035374e2,
    1.0213974e2,
    1.0341547e2,
    1.0482413e2,
    9.8179245e1,
    1.0143272e2,
    3.7778775e2,
    1.0442602e2,
    1.0646307e2,
    1.0008549e2,
    1.0090685e2,
    1.0369928e2,
    1.0642014e2,
    1.0768219e2,
    1.0096152e2,
    1.7520320e2,
    1.0491122e2,
    1.0702918e2,
    1.1143520e2,
];

#[rustfmt::skip]
const COSMETIC: &[f64] = &[
    1.4616230e2, 2.8399422e2, 3.9276370e3, 9.7141769e1, 9.9593956e1, 1.0101359e2,
    1.1868999e2, 1.0546960e2, 9.7891510e1, 1.0035527e2, 1.0215276e2, 1.0342080e2,
    1.0483676e2, 9.8179405e1, 1.0143327e2, 1.0328603e2, 1.0444096e2, 1.0648162e2,
    1.0008395e2, 1.0091266e2, 1.0369848e2, 1.0642391e2, 1.0771923e2, 1.0098036e2,
    1.7590361e2, 1.0492743e2, 1.0704359e2, 1.1148314e2,
];

#[rustfmt::skip]
const DEFECTS: &[f64] = &[
    1.4624760e2, 2.8432367e2, 3.9301108e3, 9.7182053e1, 9.9597610e1, 1.0102315e2,
    1.1859837e2, 1.0546263e2, 9.7914978e1, 1.0031285e2, 1.0215680e2, 1.0341294e2,
    1.0480682e2, 9.8183441e1, 1.0145301e2, 1.0331266e2, 1.0442049e2, 1.0647482e2,
    1.0005818e2, 1.0092070e2, 1.0373038e2, 1.0635432e2, 1.0780189e2, 1.0091165e2,
    1.7984712e2, 1.0493559e2, 1.0705829e2, 1.1151440e2,
];

#[rustfmt::skip]
const BAYER_MHC: &[f64] = &[4.5675366e2, 5.6636094e2, 5.8387529e3, 3.4587315e2, 4.3700553e2, 4.6289116e3, 2.2923415e2, 2.8382799e2, 2.8206504e3, 4.0082278e2, 3.0061069e2, 2.0076929e2, 4.0168674e2, 3.0026663e2, 2.0142804e2, 3.9993866e2, 3.0143381e2, 1.9926080e2, 4.1515451e2, 3.1114847e2, 2.1042010e2, 4.0130450e2, 3.0096399e2, 2.0039430e2, 3.9919031e2, 2.9931955e2, 1.9999344e2, 4.0147241e2, 3.0045004e2, 1.9934352e2, 4.0030234e2, 3.0056232e2, 2.0042383e2, 3.9908841e2, 2.9932587e2, 2.0045670e2, 3.9813220e2, 2.9877106e2, 1.9830125e2, 3.9736819e2, 2.9860498e2, 1.9951241e2, 4.0181259e2, 3.0142459e2, 2.0094264e2, 4.0032278e2, 2.9984180e2, 1.9966519e2, 3.9877905e2, 2.9995374e2, 1.9970589e2, 3.9832318e2, 2.9977182e2, 1.9961568e2, 4.0169818e2, 3.0076581e2, 2.0151212e2, 3.9818134e2, 2.9855704e2, 1.9941463e2, 3.9889542e2, 3.0004382e2, 1.9915308e2, 4.0125314e2, 3.0041183e2, 2.0090996e2, 3.9999777e2, 2.9934354e2, 1.9913457e2, 4.0033484e2, 3.0018228e2, 1.9928477e2, 4.7580011e2, 3.6241492e2, 2.4686710e2, 3.9967950e2, 3.0090323e2, 1.9925729e2, 4.0154950e2, 3.0145001e2, 2.0008643e2, 3.9854117e2, 2.9568115e2, 1.9733701e2];

#[rustfmt::skip]
const BAYER_BILINEAR: &[f64] = &[
    4.4532135e2, 5.0249783e2, 3.7279351e3, 3.3961835e2, 4.0067415e2, 3.5733315e3,
    2.2729018e2, 2.6711427e2, 2.3114009e3, 3.9958936e2, 3.0058551e2, 2.0092488e2,
    4.0055634e2, 2.9951251e2, 2.0120500e2, 4.0039825e2, 3.0130328e2, 1.9874049e2,
    4.3049490e2, 3.1959821e2, 2.1807420e2, 4.0045050e2, 3.0028745e2, 2.0023831e2,
    4.0000522e2, 2.9969037e2, 2.0008347e2, 4.0132108e2, 3.0008411e2, 1.9914508e2,
    4.0010211e2, 3.0023087e2, 2.0011893e2, 3.9914197e2, 2.9954105e2, 2.0062022e2,
    3.9895993e2, 2.9949704e2, 1.9900305e2, 3.9916818e2, 2.9955185e2, 1.9981927e2,
    4.0173218e2, 3.0050037e2, 2.0027942e2, 4.0112958e2, 3.0003711e2, 1.9961928e2,
    3.9919644e2, 3.0028970e2, 1.9992502e2, 3.9940820e2, 3.0018787e2, 1.9964224e2,
    4.0064685e2, 2.9991864e2, 2.0123351e2, 3.9855615e2, 2.9905096e2, 1.9965834e2,
    4.0002087e2, 3.0026233e2, 1.9891631e2, 4.0032013e2, 2.9961661e2, 2.0085553e2,
    4.0015137e2, 2.9959717e2, 1.9911827e2, 3.9965424e2, 2.9981110e2, 1.9964763e2,
    4.8951233e2, 3.8260168e2, 2.6975504e2, 3.9890515e2, 3.0054367e2, 1.9936063e2,
    4.0086646e2, 3.0089194e2, 1.9962515e2, 4.0250031e2, 3.0532333e2, 2.0750577e2,
];

#[rustfmt::skip]
const BAYER_DRIZZLE: &[f64] = &[
    4.5951580e2, 5.6755295e2, 6.0160151e3, 3.4746441e2, 4.4323055e2, 5.2259707e3,
    2.3047388e2, 2.8685669e2, 3.2797820e3, 3.9923260e2, 3.0393765e2, 2.0186697e2,
    4.0011829e2, 2.9658450e2, 2.0409583e2, 4.0099524e2, 3.0534592e2, 1.9661295e2,
    4.1587717e2, 3.3729636e2, 2.1399542e2, 4.0080438e2, 3.0006308e2, 2.0210049e2,
    4.0072708e2, 3.0219907e2, 1.9806848e2, 4.0350177e2, 3.0019653e2, 1.9883069e2,
    4.0032388e2, 3.0478967e2, 1.9957800e2, 3.9659116e2, 2.9667596e2, 1.9931903e2,
    3.9679935e2, 3.0547321e2, 1.9937373e2, 3.9883789e2, 2.9959451e2, 2.0000089e2,
    4.0429779e2, 2.9850314e2, 1.9934682e2, 4.0338095e2, 2.9771069e2, 1.9971652e2,
    3.9805411e2, 3.0309778e2, 1.9996103e2, 3.9771613e2, 2.9857166e2, 1.9869106e2,
    4.0010281e2, 2.9901306e2, 2.0293388e2, 3.9816422e2, 2.9785291e2, 1.9756851e2,
    4.0024710e2, 3.0012387e2, 1.9560718e2, 4.0186978e2, 2.9884662e2, 2.0124152e2,
    4.0112332e2, 2.9998157e2, 1.9951701e2, 3.9954153e2, 2.9632028e2, 2.0322150e2,
    4.9452203e2, 4.6048315e2, 2.5332556e2, 3.9893463e2, 3.0487146e2, 2.0192215e2,
    4.0237207e2, 3.0388763e2, 1.9660590e2, 4.0044229e2, 3.0016763e2, 2.0506046e2,
];

#[rustfmt::skip]
const HOST_INTEGRATED: &[f64] = &[
    1.5026973e2, 2.9195168e2, 4.1777139e3, 1.0074651e2, 1.0366454e2, 1.0547443e2,
    1.1940752e2, 1.0942122e2, 1.0227286e2, 1.0470843e2, 1.0725134e2, 1.0821719e2,
    1.0901280e2, 1.0415617e2, 1.0412110e2, 1.0803335e2, 1.0816547e2, 1.1112226e2,
    1.0462069e2, 1.0627757e2, 1.0888474e2, 1.1139577e2, 1.1152663e2, 1.0536192e2,
    1.6954681e2, 1.0875781e2, 1.1115813e2, 1.1303532e2,
];

#[rustfmt::skip]
const LARGE_LIVE: &[f64] = &[1.3779757e2, 4.2942332e2, 1.8049895e4, 9.7608536e1, 1.0074407e2, 1.0332184e2, 1.0640638e2, 1.0970229e2, 1.0199605e2, 1.0470302e2, 1.0888723e2, 1.1169564e2, 1.1423019e2, 1.0608424e2, 1.0971650e2, 1.1210617e2, 1.1694814e2, 1.1877670e2, 1.1073466e2, 1.1466608e2, 1.1635065e2, 1.1988017e2, 1.2327112e2, 1.1514566e2, 1.1829417e2, 1.2178259e2, 1.2421217e2, 1.2779926e2];

#[rustfmt::skip]
const LARGE_BAYER: &[f64] = &[4.3709394e2, 7.3619399e2, 2.6100654e4, 3.2694810e2, 5.3520999e2, 1.8506352e4, 2.1808514e2, 3.5896229e2, 1.2383860e4, 4.0051105e2, 3.0018546e2, 2.0045587e2, 3.9962506e2, 2.9976715e2, 1.9975337e2, 3.9953098e2, 3.0012228e2, 1.9953024e2, 3.9951880e2, 2.9954581e2, 1.9981729e2, 4.0076950e2, 2.9883566e2, 1.9906018e2, 3.9881311e2, 2.9911209e2, 2.0006647e2, 3.9864713e2, 3.0036859e2, 1.9870941e2, 4.0169595e2, 3.0038202e2, 2.0111478e2, 4.0058594e2, 3.0095810e2, 2.0120912e2, 4.0081305e2, 3.0000406e2, 2.0044235e2, 4.0017084e2, 2.9984808e2, 1.9977765e2, 3.9921445e2, 2.9975681e2, 1.9996881e2, 3.9955890e2, 2.9950311e2, 1.9945764e2, 4.0122272e2, 3.0141528e2, 2.0101450e2, 3.9955463e2, 3.0063074e2, 2.0016800e2, 3.9889575e2, 3.0023404e2, 2.0014806e2, 4.0034442e2, 3.0036490e2, 2.0079829e2, 3.9922461e2, 2.9927689e2, 1.9887283e2, 3.9959235e2, 2.9980215e2, 1.9983990e2, 3.9948801e2, 2.9909680e2, 1.9988406e2, 3.9961856e2, 2.9905637e2, 1.9947665e2, 3.9930899e2, 2.9961371e2, 2.0005316e2, 3.9946002e2, 3.0006345e2, 2.0044922e2, 4.0022586e2, 3.0035767e2, 2.0021016e2, 4.0079904e2, 2.9973773e2, 1.9990662e2];

#[rustfmt::skip]
const LARGE_REINTEGRATED: &[f64] = &[1.3750236e2, 4.2834678e2, 1.7887979e4, 9.7608536e1, 1.0074407e2, 1.0332184e2, 1.0640638e2, 1.0970229e2, 1.0199605e2, 1.0470302e2, 1.0888723e2, 1.1142408e2, 1.1423019e2, 1.0608424e2, 1.0971650e2, 1.1210617e2, 1.1694814e2, 1.1877670e2, 1.1073466e2, 1.1466608e2, 1.1635065e2, 1.1988017e2, 1.2327112e2, 1.1537349e2, 1.1829417e2, 1.2178259e2, 1.2421217e2, 1.2779926e2];

#[rustfmt::skip]
const REINTEGRATED: &[f64] = &[
    1.4613894e2, 2.8383271e2, 3.9288564e3, 9.7148277e1, 9.9584862e1, 1.0101023e2,
    1.1875857e2, 1.0546034e2, 9.7901772e1, 1.0035715e2, 1.0214648e2, 1.0342279e2,
    1.0483615e2, 9.8175110e1, 1.0144085e2, 1.0327808e2, 1.0444199e2, 1.0647711e2,
    1.0008474e2, 1.0090938e2, 1.0370780e2, 1.0643605e2, 1.0770409e2, 1.0096039e2,
    1.7538022e2, 1.0492811e2, 1.0705235e2, 1.1145596e2,
];

#[rustfmt::skip]
const REINTEGRATED_CHOSEN: &[f64] = &[
    1.4680276e2, 2.8517122e2, 3.9045286e3, 9.8006393e1, 9.9262321e1, 1.0055122e2,
    1.1880607e2, 1.0539186e2, 9.8017815e1, 1.0012206e2, 1.0237365e2, 1.0365538e2,
    1.0529183e2, 9.8916031e1, 1.0058815e2, 1.0281958e2, 1.0497234e2, 1.0686234e2,
    1.0049362e2, 1.0083041e2, 1.0340578e2, 1.0562513e2, 1.0804591e2, 1.0114957e2,
    1.7605489e2, 1.0455643e2, 1.0783926e2, 1.1210727e2,
];

#[rustfmt::skip]
const DRIZZLED: &[f64] = &[
    1.4613605e2, 2.8698624e2, 4.1971372e3, 9.6619240e1, 9.8821266e1, 1.0033887e2,
    1.0672266e2, 1.0450388e2, 9.7934311e1, 9.9977234e1, 1.0149843e2, 1.0543295e2,
    1.0556454e2, 9.8304504e1, 9.9548264e1, 1.0380981e2, 1.0412138e2, 1.0599422e2,
    9.8567917e1, 1.0117728e2, 1.0439243e2, 1.0632543e2, 1.0853813e2, 1.0066372e2,
    1.0316244e2, 1.0475816e2, 1.0750745e2, 1.0973293e2,
];

#[rustfmt::skip]
const MOSAIC: &[f64] = &[
    2.6282714e2, 5.3448414e2, 6.2964482e3, 1.0066447e2, 1.0196080e2, 1.0381591e2,
    2.3579346e2, 2.8704211e2, 1.0150757e2, 2.2715549e2, 1.4126470e3, 1.5307355e2,
    2.1004921e2, 1.0194611e2, 1.0400060e2, 1.9063486e2, 1.5825851e2, 1.0700441e2,
    1.0222562e2, 1.0330536e2, 1.0399973e2, 1.0613483e2, 1.0971373e2, 1.8902301e2,
    1.6568292e2, 1.0487677e2, 6.2708032e2, 1.0713017e2,
];

#[rustfmt::skip]
const NARROW_MOSAIC: &[f64] = &[2.6749296e2, 5.4331974e2, 9.5360508e3, 9.9730316e1, 1.3075892e3, 1.7956369e2, 9.9564240e1, 9.7771820e1, 1.0275453e2, 1.0595633e2, 1.0306667e2, 1.0512878e2, 1.0423298e2, 1.0897098e2, 1.1360798e2, 1.1000923e2, 1.3173114e3, 1.1040828e2, 1.1667413e2, 1.1419015e2, 1.2927397e3, 1.0491012e3, 1.8135284e2, 1.1889159e2, 1.1990228e2, 1.2090466e2, 1.1869447e2, 1.3721234e2];

#[rustfmt::skip]
const MOSAIC_QUADRATIC: &[f64] = &[
    2.6184846e2, 5.3270642e2, 6.4287822e3, 1.0098178e2, 1.0197623e2, 1.0388168e2,
    2.4814735e2, 2.4940155e2, 1.0158381e2, 2.2572668e2, 1.4497437e3, 1.5627357e2,
    2.0429832e2, 1.0203711e2, 1.0398335e2, 1.9151581e2, 1.5916586e2, 1.0734766e2,
    1.0271570e2, 1.0331667e2, 1.0390027e2, 1.0628079e2, 1.0931861e2, 1.8415189e2,
    1.6650204e2, 1.0509101e2, 6.8839563e2, 1.0732013e2,
];

#[rustfmt::skip]
const FLAT_MASTER_BIASED: &[f64] = &[
    9.9507321e-1, 9.9752802e-1, 1.1058390e0, 8.8442200e-1, 9.7103345e-1, 9.9948442e-1,
    9.7075170e-1, 8.8438344e-1, 9.6391153e-1, 1.0503253e0, 1.0790998e0, 1.0502412e0,
    9.6402162e-1, 9.9071038e-1, 1.0769354e0, 1.1056914e0, 1.0769274e0, 9.9073726e-1,
    9.6417946e-1, 1.0502132e0, 1.0793134e0, 1.0504037e0, 9.6409714e-1, 8.8441980e-1,
    9.7073954e-1, 9.9950612e-1, 9.7100949e-1, 8.8434505e-1,
];

#[rustfmt::skip]
const CALIBRATED_LANCZOS: &[f64] = &[7.5293554e1, 2.9026863e2, 4.5137847e3, 2.9686256e1, 3.0002674e1, 3.1971468e1, 5.1140911e1, 2.4282295e1, 2.8383778e1, 3.2027176e1, 2.8988453e1, 2.4537462e1, 1.2513845e1, 1.9604427e1, 3.5049919e1, 3.1494926e1, 2.4686691e1, 2.2152321e1, 3.2396805e1, 2.3073343e1, 2.3950983e1, 2.7644373e1, 2.5703491e1, 2.8222486e1, 1.0321863e2, 2.3448755e1, 2.5200651e1, 3.8926975e1];

#[rustfmt::skip]
const BIAS_MASTER: &[f64] = &[
    3.0007062e2, 3.0007339e2, 3.0441794e2, 2.9925772e2, 3.0073709e2, 2.9994614e2,
    3.0028802e2, 2.9983591e2, 3.0033102e2, 3.0190173e2, 3.0158337e2, 2.9967471e2,
    2.9826190e2, 3.0187531e2, 2.9826392e2, 3.0179602e2, 2.9797226e2, 2.9981561e2,
    3.0139807e2, 3.0026102e2, 3.0065182e2, 3.0243387e2, 2.9918311e2, 3.0074722e2,
    2.9894547e2, 2.9980435e2, 3.0077734e2, 2.9691653e2,
];

#[test]
fn output_version_is_no_newer_than_the_next_minor_version() {
    let parse = |version: &str| {
        version
            .split('.')
            .map(|part| part.parse::<u64>().unwrap())
            .collect::<Vec<_>>()
    };
    let output = parse(seiza_stacking::OUTPUT_VERSION);
    assert_eq!(output.len(), 3, "{}", seiza_stacking::OUTPUT_VERSION);
    // A PR that changes output sets the crate's next minor version, and the
    // release that ships the change bumps the crate to it.
    let version = parse(seiza_stacking::VERSION);
    let next_minor = vec![version[0], version[1] + 1, 0];
    assert!(
        output <= next_minor,
        "{} is past {}'s next minor",
        seiza_stacking::OUTPUT_VERSION,
        seiza_stacking::VERSION
    );
}

// Reference coefficients and signed samples were recorded from the planted
// linear model before implementing the continuum operations.
#[test]
fn continuum_linear_modes_keep_their_output() {
    use seiza_stacking::{
        ContinuumFitOutcome, ContinuumOrigin, ContinuumPhotometry, ContinuumPlan, ContinuumSource,
        ContinuumSources, ContinuumStar, ContinuumTransfer, fit_continuum, subtract_continuum,
    };
    let source = |name: &str| ContinuumSource {
        name: name.into(),
        revision: "v1".into(),
        transfer: ContinuumTransfer::Linear,
        saturation: Some(65535.0),
        clipping_revision: None,
        clipping_origin: ContinuumClippingOrigin::Producer,
    };
    let mut sources = ContinuumSources {
        width: 256,
        height: 256,
        narrowband: source("ha"),
        references: vec![source("red"), source("green")],
    };
    let measurement = |flux: f64, i: usize| ContinuumPhotometry {
        x: 25.0 + (i % 7) as f64 * 30.0,
        y: 25.0 + (i / 7) as f64 * 20.0,
        flux,
        peak: 100.0 + flux / 20.0,
        fwhm: 3.0,
        snr: 100.0,
    };
    let stars: Vec<_> = (0..40)
        .map(|i| {
            let r = 1000.0 + ((i * 17) % 157) as f64 * 50.0;
            let g = 1000.0 + ((i * 28 + 83) % 157) as f64 * 50.0;
            ContinuumStar {
                narrowband: measurement(0.4 * r + 0.2 * g, i),
                references: vec![measurement(r, i), measurement(g, i)],
            }
        })
        .collect();
    let ContinuumFitOutcome::Fitted { plan } =
        fit_continuum(&stars, &sources, &Default::default()).unwrap()
    else {
        panic!("planted continuum fit was skipped")
    };
    check("CONTINUUM_COEFFICIENTS", &plan.coefficients, &[0.4, 0.2]);
    sources.width = 3;
    sources.height = 1;
    sources.references.truncate(1);
    let plan = ContinuumPlan {
        psf_matching: None,
        schema_version: 1,
        sources: sources.clone(),
        coefficients: vec![0.35],
        reference_flux_ratios: Vec::new(),
        origin: ContinuumOrigin::Manual,
        diagnostics: None,
    };
    let broad = LinearImage::new(3, 1, 1, vec![0.5, 0.3, 0.4]).unwrap();
    let narrow = LinearImage::new(3, 1, 1, vec![0.2, 0.1, 0.5]).unwrap();
    let output = subtract_continuum(&narrow, &[&broad], &sources, &plan).unwrap();
    let signed: Vec<_> = output.data.iter().map(|v| f64::from(*v)).collect();
    check(
        "CONTINUUM_SIGNED",
        &signed,
        &[
            0.02500000223517418,
            -0.005000002682209015,
            0.36000001430511475,
        ],
    );
}

// Continuum measured from pixels: the sky annulus's clipped plane fit and the
// aperture sums behind each star, on a noisy gradient with a neighbour's
// light planted in every annulus, which only the clipping removes.
#[test]
fn continuum_measured_from_pixels_keeps_its_output() {
    use seiza_stacking::{
        ContinuumFitOutcome, ContinuumSource, ContinuumSources, ContinuumTransfer,
        measure_and_fit_continuum,
    };
    let source = |name: &str| ContinuumSource {
        name: name.into(),
        revision: "v1".into(),
        transfer: ContinuumTransfer::Linear,
        saturation: Some(65535.0),
        clipping_revision: None,
        clipping_origin: ContinuumClippingOrigin::Producer,
    };
    let sources = ContinuumSources {
        width: 256,
        height: 256,
        narrowband: source("ha"),
        references: vec![source("red")],
    };
    let positions: Vec<_> = (0..16)
        .map(|i| [32.3 + 48.0 * (i % 4) as f64, 31.6 + 48.0 * (i / 4) as f64])
        .collect();
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut noise = move || {
        // Twelve uniforms summed: close to a unit normal, and the same everywhere.
        let mut sum = 0.0;
        for _ in 0..12 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            sum += (state >> 11) as f64 / (1u64 << 53) as f64;
        }
        sum - 6.0
    };
    let mut narrow = vec![0.0_f32; 256 * 256];
    let mut broad = narrow.clone();
    for y in 0..256 {
        for x in 0..256 {
            let background = 300.0 + 0.15 * x as f64 + 0.1 * y as f64;
            let (mut n, mut b) = (0.35 * background, background);
            for (i, p) in positions.iter().enumerate() {
                let star = |cx: f64, cy: f64, sigma: f64| {
                    (-((x as f64 - cx).powi(2) + (y as f64 - cy).powi(2)) / (2.0 * sigma * sigma))
                        .exp()
                };
                let amplitude = 400.0 + 60.0 * i as f64;
                // The star, and a fainter neighbour inside its annulus.
                let light = amplitude * star(p[0], p[1], 1.5)
                    + 0.2 * amplitude * star(p[0] + 15.0, p[1] - 4.0, 1.5);
                n += 0.35 * light;
                b += light;
            }
            narrow[y * 256 + x] = (n + 0.4 * noise()) as f32;
            broad[y * 256 + x] = (b + 0.8 * noise()) as f32;
        }
    }
    let narrow = LinearImage::new(256, 256, 1, narrow).unwrap();
    let broad = LinearImage::new(256, 256, 1, broad).unwrap();
    let ContinuumFitOutcome::Fitted { plan } = measure_and_fit_continuum(
        &narrow,
        &[&broad],
        &sources,
        &positions,
        &Default::default(),
        &Default::default(),
    )
    .unwrap() else {
        panic!("the measured continuum fit was skipped")
    };
    let diagnostics = plan.diagnostics.unwrap();
    let mut summary = plan.coefficients.clone();
    for star in &diagnostics.stars {
        summary.extend([star.x, star.y, star.flux]);
        summary.push(star.fractional_residual.unwrap_or(-1.0));
    }
    let pixels = diagnostics.pixel_validation.unwrap();
    summary.extend([pixels.p90_absolute_fraction, pixels.median_core_fraction]);
    check("CONTINUUM_MEASURED", &summary, CONTINUUM_MEASURED);
}
const CONTINUUM_MEASURED: &[f64] = &[
    3.4997382e-1,
    1.7626448e2,
    1.7560938e2,
    6.4372364e3,
    1.1940252e-3,
    1.2826209e2,
    1.7560695e2,
    6.1301254e3,
    -4.8463083e-4,
    8.0266213e1,
    1.7560743e2,
    5.8290441e3,
    -1.2883795e-3,
    3.2263078e1,
    1.7560694e2,
    5.5275967e3,
    -1.2884550e-3,
    1.7626411e2,
    1.2760740e2,
    5.2361453e3,
    -2.2931757e-3,
    1.2826346e2,
    1.2760713e2,
    4.9422452e3,
    -1.0476712e-3,
    8.0264429e1,
    1.2760752e2,
    4.6469829e3,
    1.6705897e-3,
    3.2265061e1,
    1.2760775e2,
    4.3512722e3,
    1.1233758e-4,
    1.7626491e2,
    7.9606867e1,
    4.0417017e3,
    -4.0633523e-3,
    1.2827770e2,
    7.9607213e1,
    3.7609851e3,
    1.1602256e-3,
    8.0264212e1,
    7.9606919e1,
    3.4639319e3,
    -5.7037564e-4,
    3.2267812e1,
    7.9605643e1,
    3.1628191e3,
    1.1418997e-3,
    1.7626367e2,
    3.1609483e1,
    2.8605851e3,
    1.0567882e-3,
    1.2825848e2,
    3.1604096e1,
    2.5846776e3,
    5.4722386e-3,
    8.0278415e1,
    3.1610821e1,
    2.2670017e3,
    -2.4990892e-3,
    3.2262938e1,
    3.1601185e1,
    1.9774045e3,
    -2.3266541e-3,
    4.1134494e-5,
    -1.2649153e-4,
];

#[test]
fn a_mono_stack_with_default_options_keeps_its_output() {
    check(
        "MONO_DEFAULT",
        &mono_stack(StackOptions::default()),
        MONO_DEFAULT,
    );
}

#[path = "support/compressed_fits.rs"]
mod compressed_fits;

#[test]
fn gzip_2_lights_read_whole_keep_their_output() {
    gzip_2_light_stack(false);
}

#[test]
fn gzip_2_lights_read_in_windows_keep_their_output() {
    gzip_2_light_stack(true);
}

fn gzip_2_light_stack(windowed: bool) {
    let directory = tempfile::tempdir().unwrap();
    let paths = SHIFTS
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            let mut image = mono_field(dx, dy, 0.96 + 0.01 * frame as f32, frame);
            if frame == 4 {
                for x in 0..WIDTH {
                    image.data[(20 + x * 3 / 5) * WIDTH + x] += 3_000.0;
                }
            }
            let path = directory.path().join(format!("compressed-{frame}.fits"));
            std::fs::write(&path, compressed_fits::encode(&image)).unwrap();
            path
        })
        .collect::<Vec<_>>();
    if !windowed {
        check(
            "MONO_DEFAULT",
            &summary(&fits_stack(&paths, StackOptions::default()).image),
            MONO_DEFAULT,
        );
        return;
    }
    let mut images = paths.iter().map(|path| {
        let mut image = LinearImage::new(WIDTH, HEIGHT, 1, vec![0.0; WIDTH * HEIGHT]).unwrap();
        for y in (0..HEIGHT).step_by(43) {
            for x in (0..WIDTH).step_by(47) {
                let window = seiza_image_io::read_window(path, x, y, 47, 43, None).unwrap();
                for row in 0..window.height {
                    image.data[(y + row) * WIDTH + x..(y + row) * WIDTH + x + window.width]
                        .copy_from_slice(
                            &window.values[row * window.width..(row + 1) * window.width],
                        );
                }
            }
        }
        image
    });
    let mut stacker =
        LiveStacker::from_linear(images.next().unwrap(), StackOptions::default()).unwrap();
    for image in images {
        admit(stacker.push_linear(image).unwrap());
    }
    check(
        "MONO_DEFAULT",
        &summary(&stacker.snapshot().unwrap().image),
        MONO_DEFAULT,
    );
}

#[test]
fn uploaded_float_tiff_lights_keep_their_output() {
    let read = |image: LinearImage| {
        let packed = image.data.iter().flat_map(|&value| [value; 3]).collect();
        let pixels = image::Rgb32FImage::from_raw(WIDTH as u32, HEIGHT as u32, packed).unwrap();
        let mut bytes = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb32F(pixels)
            .write_to(&mut bytes, image::ImageFormat::Tiff)
            .unwrap();
        let decoded = seiza_image_io::raster::decode_oriented(bytes.get_ref()).unwrap();
        assert_eq!(
            decoded.coordinates.oriented_dimensions,
            (WIDTH as u32, HEIGHT as u32)
        );
        let data = decoded
            .pixels
            .into_rgb32f()
            .pixels()
            .map(|pixel| pixel.0[0])
            .collect();
        LinearImage::new(WIDTH, HEIGHT, 1, data).unwrap()
    };
    check(
        "MONO_DEFAULT",
        &mono_stack_read(StackOptions::default(), read),
        MONO_DEFAULT,
    );
}

#[test]
fn a_mono_stack_with_every_stage_configured_keeps_its_output() {
    let mut options = StackOptions {
        normalization: NormalizationMode::LocalBackground { tile_size: 32 },
        weighting: FrameWeighting::InverseNoiseVariance {
            minimum_weight: 0.05,
            maximum_weight: 20.0,
        },
        interpolation: Interpolation::Lanczos3,
        ..StackOptions::default()
    };
    options.registration.model = RegistrationModel::Quadratic;
    check("MONO_CONFIGURED", &mono_stack(options), MONO_CONFIGURED);
}

/// The mono lights with one light's stars widened and one light trailed,
/// selected and weighted from their scores.
#[test]
fn a_selected_and_psf_weighted_stack_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let gain = |frame: usize| 0.96 + 0.01 * frame as f32;
    let smear = |image: &LinearImage, length: usize| {
        let data = (0..image.data.len())
            .map(|index| {
                let x = index % WIDTH;
                let start = x.saturating_sub(length / 2);
                let end = (start + length).min(WIDTH);
                let row = index - x;
                image.data[row + start..row + end].iter().sum::<f32>() / (end - start) as f32
            })
            .collect();
        LinearImage::new(WIDTH, HEIGHT, 1, data).unwrap()
    };
    // A 3 by 3 mean spreads every star alike, without elongating it.
    let widen = |image: &LinearImage| {
        let data = (0..image.data.len())
            .map(|index| {
                let (x, y) = (index % WIDTH, index / WIDTH);
                let (mut sum, mut count) = (0.0, 0.0);
                for row in y.saturating_sub(1)..=(y + 1).min(HEIGHT - 1) {
                    for column in x.saturating_sub(1)..=(x + 1).min(WIDTH - 1) {
                        sum += image.data[row * WIDTH + column];
                        count += 1.0;
                    }
                }
                sum / count
            })
            .collect();
        LinearImage::new(WIDTH, HEIGHT, 1, data).unwrap()
    };
    let paths = SHIFTS
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            let mut image = mono_field(dx, dy, gain(frame), frame);
            if frame == 3 {
                image = widen(&image);
            }
            if frame == 5 {
                image = smear(&image, 9);
            }
            let path = directory.path().join(format!("light-{frame}.fits"));
            write_processed_image_fits_f32(&path, &image, &[], &[]).unwrap();
            path
        })
        .collect::<Vec<_>>();
    let (_, scores) = seiza_stacking::choose_reference(&paths, 2).unwrap();
    // The widened light spreads its stars by more than the default margin.
    let options = FrameSelectionOptions {
        minimum_psf_area_margin: 0.6,
        ..FrameSelectionOptions::default()
    };
    let selection = seiza_stacking::select_frames(&scores, &options).unwrap();
    let kept = selection.kept().collect::<Vec<_>>();
    assert!(
        !kept.contains(&5),
        "the trailed light is turned away: {selection:?}"
    );
    assert!(kept.contains(&3), "the softer light is kept: {selection:?}");
    let reference = selection.reference(&scores).unwrap();
    assert!(selection.weight_factor(3, reference).unwrap() < 1.0);
    let options = StackOptions {
        weighting: FrameWeighting::inverse_noise_variance(),
        gpu: GpuOptions::cpu(),
        ..StackOptions::default()
    };
    let mut stacker =
        LiveStacker::open_fits(&paths[reference], None, None, None, None, options).unwrap();
    stacker
        .set_frame_weight_factors(kept.iter().map(|&frame| {
            (
                paths[frame].as_path(),
                selection.weight_factor(frame, reference).unwrap(),
            )
        }))
        .unwrap();
    for &frame in kept.iter().filter(|&&frame| frame != reference) {
        admit(stacker.push_fits(&paths[frame]).unwrap());
    }
    let snapshot = stacker.snapshot().unwrap();
    assert_eq!(snapshot.accepted_frames, kept.len() as u32);
    check("MONO_SELECTED", &summary(&snapshot.image), MONO_SELECTED);
}

/// Lights from the start of a night, before the target cleared a roof: a
/// flat sky, no stars, and the cosmic-ray hits a long exposure collects.
/// They have the flattest sky of the batch and compact, bright finds, and
/// the stack must not be built on one of them.
#[test]
fn a_stack_on_the_chosen_reference_among_starless_lights_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let gain = |frame: usize| 0.96 + 0.01 * frame as f32;
    let starless = |frame: usize| {
        let mut data = (0..WIDTH * HEIGHT)
            .map(|index| 100.0 + noise(index, frame, 3.0))
            .collect::<Vec<_>>();
        // Each hit is a small blot at a place of its own.
        for hit in 0..12 {
            let x = 9 + (hit * 37 + frame * 53) % (WIDTH - 18);
            let y = 9 + (hit * 61 + frame * 29) % (HEIGHT - 18);
            let peak = 700.0 + 150.0 * hit as f32;
            for (dx, dy, share) in [
                (0, 0, 1.0),
                (1, 0, 0.6),
                (0, 1, 0.5),
                (1, 1, 0.3),
                (2, 0, 0.2),
            ] {
                data[(y + dy) * WIDTH + x + dx] += peak * share;
            }
        }
        // One hot sample at the sensor's ceiling.
        data[40 * WIDTH + 70] = 65_535.0;
        LinearImage::new(WIDTH, HEIGHT, 1, data).unwrap()
    };
    let paths = SHIFTS
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            let image = if frame < 3 {
                starless(frame)
            } else {
                mono_field(dx, dy, gain(frame), frame)
            };
            let path = directory.path().join(format!("light-{frame}.fits"));
            write_processed_image_fits_f32(&path, &image, &[], &[]).unwrap();
            path
        })
        .collect::<Vec<_>>();
    let (reference, scores) = seiza_stacking::choose_reference(&paths, 2).unwrap();
    let options = StackOptions {
        gpu: GpuOptions::cpu(),
        ..StackOptions::default()
    };
    let mut stacker =
        LiveStacker::open_fits(&paths[reference], None, None, None, None, options).unwrap();
    for path in paths.iter().filter(|path| **path != paths[reference]) {
        // The lights with no stars cannot be registered and are turned away.
        let _ = stacker.push_fits(path);
    }
    let snapshot = stacker.snapshot().unwrap();
    assert!(reference >= 3, "the reference has stars: {scores:?}");
    assert_eq!(snapshot.accepted_frames, 5, "every light with stars");
    let mut recorded = vec![reference as f64, f64::from(snapshot.accepted_frames)];
    recorded.extend(summary(&snapshot.image));
    assert_eq!(scores.iter().flatten().count(), paths.len());
    check(
        "REFERENCE_AMONG_STARLESS",
        &recorded,
        REFERENCE_AMONG_STARLESS,
    );
}

#[test]
fn a_debayered_stack_keeps_its_output() {
    let snapshot = bayer_stack(StackOptions::default());
    assert_eq!(snapshot.accepted_frames, 6);
    check("BAYER_DEFAULT", &summary(&snapshot.image), BAYER_DEFAULT);
}

/// A mosaic whose `BAYERPAT` is a word without quotes, as N.I.N.A. writes it
/// in an XISF keyword, is debayered as one whose pattern is a quoted string:
/// the same three planes, not one plane of the raw mosaic.
#[test]
fn a_mosaic_with_an_unquoted_pattern_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let unquoted = HeaderValue::Raw("RGGB".into());
    // The file holds the word without quotes.
    let path = directory.path().join("light.fits");
    let headers = [("BAYERPAT".to_string(), unquoted.clone())];
    write_processed_image_fits_f32(&path, &bayer_field(0.0, 0.0, 0), &headers, &[]).unwrap();
    let frame = FitsFrame::open(&path).unwrap();
    let stored = frame.headers.iter().find(|(key, _)| key == "BAYERPAT");
    assert_eq!(stored.map(|(_, value)| value), Some(&unquoted));

    let snapshot = bayer_stack_with_pattern(unquoted, StackOptions::default());
    assert_eq!(snapshot.image.channels, 3);
    check(
        "BAYER_DEFAULT, unquoted",
        &summary(&snapshot.image),
        BAYER_DEFAULT,
    );
}

#[test]
fn a_dark_master_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = (0..7)
        .map(|frame| {
            let mut data = (0..WIDTH * HEIGHT)
                .map(|index| 500.0 + 0.002 * (index % WIDTH) as f32 + noise(index, frame, 6.0))
                .collect::<Vec<_>>();
            // A cosmic-ray hit in one frame, which rejection removes.
            if frame == 3 {
                data[70 * WIDTH + 90] += 4_000.0;
            }
            write_raw(&directory, "dark", frame, data, "DARK")
        })
        .collect::<Vec<_>>();
    let master = build_master_from_fits(
        &paths,
        MasterFrameKind::Dark,
        &MasterBuildOptions::default(),
    )
    .unwrap();
    check("DARK_MASTER", &summary(&master.image), DARK_MASTER);
}

const DARK_EXPOSURE_ALIASES: &[f64] = &[3.0000000e0, 1.0000000e2];

#[test]
fn a_dark_master_with_exposure_aliases_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = [(98.0, 30.0), (100.0, 30.0), (102.0, 0.0)].map(|(level, exptime)| {
        let path = directory.path().join(format!("dark-{level}.fits"));
        let image = LinearImage::new(2, 2, 1, vec![level; 4]).unwrap();
        let cards = [
            WriteHeaderCard::new("EXPTIME", HeaderValue::Float(exptime)),
            WriteHeaderCard::new("EXPOSURE", HeaderValue::Float(30.0)),
        ];
        write_processed_image_fits_f32(&path, &image, &[], &cards).unwrap();
        path
    });
    let master = build_master_from_fits(
        &paths,
        MasterFrameKind::Dark,
        &MasterBuildOptions::default(),
    )
    .unwrap();
    check(
        "DARK_EXPOSURE_ALIASES",
        &[master.input_frames as f64, f64::from(master.image.data[0])],
        DARK_EXPOSURE_ALIASES,
    );
}

#[test]
fn a_flat_master_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = (0..7)
        .map(|frame| {
            let level = 20_000.0 * (0.9 + 0.03 * frame as f32);
            let data = (0..WIDTH * HEIGHT)
                .map(|index| level * vignetting(index) + noise(index, frame, 40.0))
                .collect::<Vec<_>>();
            write_raw(&directory, "flat", frame, data, "FLAT")
        })
        .collect::<Vec<_>>();
    let master = build_master_from_fits(
        &paths,
        MasterFrameKind::Flat,
        &MasterBuildOptions::default(),
    )
    .unwrap();
    check("FLAT_MASTER", &summary(&master.image), FLAT_MASTER);
}

/// Lanczos-3 on a calibrated sky a few sigma above zero, the case #295
/// fixed: its clamp fired on noise there, by sub-pixel phase, and the
/// rotated frames of a real target stacked into cross-hatched bands. The
/// bright sky of the other cases never trips the clamp, so only this case
/// sees how it treats noise.
#[test]
fn lanczos_on_a_faint_rotated_sky_keeps_its_output() {
    let options = StackOptions {
        interpolation: Interpolation::Lanczos3,
        ..StackOptions::default()
    };
    let mut stacker = LiveStacker::from_linear(faint_field(0), options).unwrap();
    for frame in 1..SHIFTS.len() {
        admit(stacker.push_linear(faint_field(frame)).unwrap());
    }
    let snapshot = stacker.snapshot().unwrap();
    check(
        "LANCZOS_FAINT_SKY",
        &summary(&snapshot.image),
        LANCZOS_FAINT_SKY,
    );
}

/// A finished color picture, stretched onto 0 to 1 with highlights above
/// it, turned 7.5 degrees by [`seiza_stacking::resample_affine`] with
/// Lanczos-3: its kernel, its range limit beside the stars, and its fill.
#[test]
fn an_affine_turn_of_a_picture_keeps_its_output() {
    let (width, height) = (96_usize, 80_usize);
    let mut data = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            for channel in 0..3 {
                let (x, y) = (x as f32, y as f32);
                let sky = 0.12
                    + 0.05 * (x * 0.21 + channel as f32).sin() * (y * 0.17).cos()
                    + 0.02
                        * if (x as usize + 2 * y as usize).is_multiple_of(3) {
                            1.0
                        } else {
                            -1.0
                        };
                // One-pixel and two-pixel stars, one of them above 1.
                let star = [
                    (20.0, 22.0, 0.8),
                    (48.0, 40.0, 1.6),
                    (71.0, 30.0, 0.5),
                    (48.0, 64.0, 0.9),
                ]
                .iter()
                .map(|&(star_x, star_y, peak): &(f32, f32, f32)| {
                    let distance = (x - star_x).powi(2) + (y - star_y).powi(2);
                    peak * (-distance / 0.8).exp()
                })
                .sum::<f32>();
                data.push(sky + star);
            }
        }
    }
    let picture = LinearImage::new(width, height, 3, data).unwrap();
    let (sine, cosine) = 7.5_f64.to_radians().sin_cos();
    let middle = ((width - 1) as f64 / 2.0, (height - 1) as f64 / 2.0);
    let turned = seiza_stacking::resample_affine(
        &picture,
        width,
        height,
        seiza_stacking::AffineTransform {
            matrix: [[cosine, -sine], [sine, cosine]],
            translation_x: middle.0 - (cosine * middle.0 - sine * middle.1),
            translation_y: middle.1 - (sine * middle.0 + cosine * middle.1),
        },
        &seiza_stacking::AffineResampling {
            interpolation: Interpolation::Lanczos3,
            fill: 0.0,
        },
    )
    .unwrap();
    check(
        "AFFINE_PICTURE_TURN",
        &summary(&turned),
        AFFINE_PICTURE_TURN,
    );
}

#[test]
fn a_stack_without_rejection_keeps_its_output() {
    let options = StackOptions {
        rejection: RejectionMode::None,
        ..StackOptions::default()
    };
    check("NO_REJECTION", &mono_stack(options), NO_REJECTION);
}

#[test]
fn a_stack_without_normalization_keeps_its_output() {
    let options = StackOptions {
        normalization: NormalizationMode::None,
        ..StackOptions::default()
    };
    check("NO_NORMALIZATION", &mono_stack(options), NO_NORMALIZATION);
}

#[test]
fn a_locally_normalized_stack_keeps_its_output() {
    let options = StackOptions {
        normalization: NormalizationMode::Local { tile_size: 32 },
        ..StackOptions::default()
    };
    check(
        "LOCAL_NORMALIZATION",
        &mono_stack(options),
        LOCAL_NORMALIZATION,
    );
}

#[test]
fn an_affine_registered_stack_keeps_its_output() {
    let mut options = StackOptions::default();
    options.registration.model = RegistrationModel::Affine;
    check("AFFINE", &mono_stack(options), AFFINE);
}

/// Frames taken as the target sinks: differential atmospheric refraction
/// squeezes each a little more along one axis than the last, to a pixel at
/// the frame's edge, which a similarity cannot follow and the default model
/// must. The field holds enough stars for a quadratic fit; the forty of the
/// small cases fall back to the similarity, whatever model is asked for,
/// and their dithers are shifts every model fits alike.
#[test]
fn a_stack_through_differential_refraction_keeps_its_output() {
    for (case, recorded, model, worst) in [
        ("REFRACTION", REFRACTION, None, 0.1),
        (
            "REFRACTION_SIMILARITY",
            REFRACTION_SIMILARITY,
            Some(RegistrationModel::Similarity),
            1.0,
        ),
    ] {
        let mut options = StackOptions::default();
        if let Some(model) = model {
            options.registration.model = model;
        }
        let mut stacker = LiveStacker::from_linear(refracted_field(0), options).unwrap();
        let mut rms = 0.0_f64;
        for frame in 1..REFRACTED_FRAMES {
            let FrameDisposition::Accepted(diagnostics) =
                stacker.push_linear(refracted_field(frame)).unwrap()
            else {
                panic!("{case}: frame {frame} was not accepted");
            };
            assert_eq!(
                diagnostics.mapping.warp().is_some(),
                model.is_none(),
                "{case}"
            );
            rms = rms.max(diagnostics.registration_rms_pixels);
        }
        // The default follows the squeeze to the centroid noise; the
        // similarity is left most of it.
        assert!(rms < worst, "{case}: {rms}");
        assert!(model.is_none() || rms > 0.3, "{case}: {rms}");
        check(case, &summary(&stacker.snapshot().unwrap().image), recorded);
    }
}

#[test]
fn a_stack_with_the_cosmetic_filter_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = defective_lights(&directory);
    let options = StackOptions {
        cosmetic: Some(ImpulseFilterOptions::default()),
        ..StackOptions::default()
    };
    let snapshot = fits_stack(&paths, options);
    check("COSMETIC", &summary(&snapshot.image), COSMETIC);
}

#[test]
fn a_stack_with_multiblock_fits_headers_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = defective_lights(&directory);
    for path in &paths {
        let bytes = std::fs::read(path).unwrap();
        let mut header = bytes[..2880].to_vec();
        let end = header
            .as_chunks::<80>()
            .0
            .iter()
            .position(|card| &card[..8] == b"END     ")
            .unwrap()
            * 80;
        header[end..end + 80].fill(b' ');
        header.resize(5760, b' ');
        header[2880..2883].copy_from_slice(b"END");
        header.extend_from_slice(&bytes[2880..]);
        std::fs::write(path, header).unwrap();
    }
    let options = StackOptions {
        cosmetic: Some(ImpulseFilterOptions::default()),
        ..StackOptions::default()
    };
    let snapshot = fits_stack(&paths, options);
    check("COSMETIC", &summary(&snapshot.image), COSMETIC);
}

#[test]
fn a_stack_repairing_learned_defects_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = defective_lights(&directory);
    let defects = detect_defects(
        &paths,
        &CalibrationMasters::default(),
        &DefectDetectionOptions::default(),
    )
    .unwrap();
    assert!(!defects.is_empty());
    // An electronic hot pixel present only in the raw lights and their bias
    // must disappear from learning after the assigned master removes it.
    let hot = WIDTH * 8 + 8;
    let mut bias_image = LinearImage::new(WIDTH, HEIGHT, 1, vec![0.0; WIDTH * HEIGHT]).unwrap();
    bias_image.data[hot] = 4096.0;
    let bias = directory.path().join("defect-bias.fits");
    write_processed_image_fits_f32(&bias, &bias_image, &[], &[]).unwrap();
    let mut raw_paths = Vec::new();
    for (i, path) in paths.iter().enumerate() {
        let mut frame = FitsFrame::open(path).unwrap();
        frame.image.data[hot] += 4096.0;
        let raw = directory.path().join(format!("hot-{i}.fits"));
        write_processed_image_fits_f32(&raw, &frame.image, &frame.headers, &[]).unwrap();
        raw_paths.push(raw);
    }
    let session = seiza_stacking::FileCalibrationSession {
        bias: Some(bias),
        ..Default::default()
    };
    let session_defects = seiza_stacking::detect_session_defects(
        &raw_paths,
        &[session],
        &vec![0; raw_paths.len()],
        &Default::default(),
    )
    .unwrap();
    assert_eq!(session_defects.pixels(), defects.pixels());
    let options = StackOptions {
        defects: Some(defects),
        ..StackOptions::default()
    };
    let snapshot = fits_stack(&paths, options);
    check("DEFECTS", &summary(&snapshot.image), DEFECTS);
}

#[test]
fn every_demosaic_and_bayer_drizzle_keep_their_output() {
    for (case, expected, options) in [
        (
            "BAYER_MHC",
            BAYER_MHC,
            StackOptions {
                demosaic: Demosaic::Mhc,
                ..StackOptions::default()
            },
        ),
        (
            "BAYER_BILINEAR",
            BAYER_BILINEAR,
            StackOptions {
                demosaic: Demosaic::Bilinear,
                ..StackOptions::default()
            },
        ),
        (
            "BAYER_DRIZZLE",
            BAYER_DRIZZLE,
            StackOptions {
                cfa_integration: CfaIntegration::BayerDrizzle,
                ..StackOptions::default()
            },
        ),
    ] {
        check(case, &summary(&bayer_stack(options).image), expected);
    }
}

/// The second pass hosts run over the frames a stack kept, and the drizzle
/// that rides on it.
#[test]
fn a_reintegration_and_its_drizzle_keep_their_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = SHIFTS
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            let image = mono_field(dx, dy, 0.96 + 0.01 * frame as f32, frame);
            write_raw(&directory, "light", frame, image.data, "LIGHT")
        })
        .collect::<Vec<_>>();
    let mut stacker =
        LiveStacker::open_fits(&paths[0], None, None, None, None, StackOptions::default()).unwrap();
    stacker.retain_frames_for_reintegration(None).unwrap();
    for path in &paths[1..] {
        admit(stacker.push_fits(path).unwrap());
    }
    let options = BatchStackOptions::default();
    let reintegrated = stacker.reintegrate(&options, |_, _, _| {}).unwrap();
    check(
        "REINTEGRATED",
        &summary(&reintegrated.snapshot.image),
        REINTEGRATED,
    );
    // Half the frames, as training pairs and frame selection use them: the
    // other frames still set the background reference.
    let chosen = paths.iter().skip(1).step_by(2).collect::<Vec<_>>();
    let half = stacker
        .reintegrate_frames(&chosen, &options, |_, _, _| {})
        .unwrap();
    check(
        "REINTEGRATED_CHOSEN",
        &summary(&half.snapshot.image),
        REINTEGRATED_CHOSEN,
    );
    let drizzle = DrizzleOptions {
        scale: 2,
        ..DrizzleOptions::default()
    };
    let (_, drizzled) = stacker
        .reintegrate_drizzled(&options, &drizzle, |_, _, _| {})
        .unwrap();
    check("DRIZZLED", &summary(&drizzled.image), DRIZZLED);
    let finished = stacker
        .finish_reintegration(&options, |_, _, _| {})
        .unwrap();
    check(
        "REINTEGRATED",
        &summary(&finished.snapshot.image),
        REINTEGRATED,
    );
}

/// Frames a host registered and normalized itself, integrated with frame
/// weights by the three passes PSF Guard's final pass runs, a trail across
/// the first: loaded on every pass, and once into scratch files.
#[test]
fn registered_frames_a_host_integrates_keep_their_output() {
    let frames = (0..8)
        .map(|frame| {
            let mut image = mono_field(0.0, 0.0, 1.0, frame);
            if frame == 0 {
                for x in 0..WIDTH {
                    image.data[(HEIGHT / 2 + x / 12) * WIDTH + x] += 400.0;
                }
            }
            image
        })
        .collect::<Vec<_>>();
    let options = BatchStackOptions {
        frame_weights: Some(
            (0..frames.len())
                .map(|frame| vec![1.0 / (1.0 + 0.1 * frame as f32)])
                .collect(),
        ),
        ..BatchStackOptions::default()
    };
    let whole = seiza_stacking::integrate_registered_frames(frames.len(), &options, |_, index| {
        Ok(frames[index].clone())
    })
    .unwrap();
    check(
        "HOST_INTEGRATED",
        &summary(&whole.snapshot.image),
        HOST_INTEGRATED,
    );
    let scratch = tempfile::tempdir().unwrap();
    let options = BatchStackOptions {
        scratch_directory: Some(scratch.path().to_path_buf()),
        ..options
    };
    let banded = seiza_stacking::integrate_registered_frames_banded(
        frames.len(),
        &options,
        |index| Ok(frames[index].clone()),
        |_, _, _| {},
    )
    .unwrap();
    check(
        "HOST_INTEGRATED",
        &summary(&banded.snapshot.image),
        HOST_INTEGRATED,
    );
}

/// Each pointing sees the same detector ramp. Matching its edges by
/// accumulating offsets across the strip turns it into a much larger
/// ramp. A faint shared feature spans the central overlap.
#[test]
fn a_wide_strip_keeps_its_background_and_shared_emission() {
    let (width, height) = (960, 160);
    let options = BatchStackOptions {
        mosaic_panels: Some((0..5).collect()),
        ..Default::default()
    };
    let emission = |x: usize| 8.0 * (-((x as f32 - 390.0) / 120.0).powi(2)).exp();
    let stack = |amplitude: f32| {
        seiza_stacking::integrate_registered_frames(5, &options, |_, index| {
            let left = index * 176;
            let data = (0..width * height)
                .map(|i| {
                    let x = i % width;
                    if (left..left + 256).contains(&x) {
                        100.0 + amplitude * emission(x) + (x as f32 - left as f32 - 127.5) / 16.0
                    } else {
                        f32::NAN
                    }
                })
                .collect();
            LinearImage::new(width, height, 1, data)
        })
        .unwrap()
    };
    let result = stack(1.0);
    let blank = stack(0.0);
    let row = &result.snapshot.image.data[80 * width..81 * width];
    assert!((row[943] - row[16]).abs() < 4.0);
    for (x, &pixel) in row.iter().enumerate() {
        let recovered = pixel - blank.snapshot.image.data[80 * width + x];
        assert!(
            (recovered - emission(x)).abs() < 0.5,
            "x={x}, recovered {recovered}"
        );
    }
    let levels = [16, 128, 224, 304, 390, 480, 656, 832, 943].map(|x| f64::from(row[x]));
    check("WIDE_STRIP", &levels, WIDE_STRIP);
}
const WIDE_STRIP: &[f64] = &[
    9.8515106e1,
    9.9387688e1,
    1.0112020e2,
    1.0478295e2,
    1.0807678e2,
    1.0455803e2,
    1.0006378e2,
    1.0068756e2,
    1.0148537e2,
];

/// A detector ramp repeats across five pointings on the lower edge.
#[test]
fn a_mosaic_with_a_repeated_gradient_keeps_its_output() {
    let (width, height) = (720, 592);
    for (enabled, label, expected) in [
        (false, "MOSAIC_TILT", MOSAIC_TILT),
        (true, "MOSAIC_EDGE", MOSAIC_EDGE),
    ] {
        let options = BatchStackOptions {
            mosaic_panels: Some((0..20).collect()),
            correct_mosaic_gradient: enabled,
            ..Default::default()
        };
        let result = seiza_stacking::integrate_registered_frames(20, &options, |_, index| {
            let (left, top) = (index % 5 * 128, index / 5 * 128);
            let data = (0..width * height)
                .map(|i| {
                    let (x, y) = (i % width, i / width);
                    if !(left..left + 208).contains(&x) || !(top..top + 208).contains(&y) {
                        return f32::NAN;
                    }
                    let strength = ((y as f32 - 210.) / 280.).clamp(0., 1.);
                    let ramp = (x as f32 - left as f32 - 103.5) * strength / 16.;
                    100. + ramp
                })
                .collect();
            LinearImage::new(width, height, 1, data)
        })
        .unwrap();
        check(label, &summary(&result.snapshot.image), expected);
    }
}
const MOSAIC_EDGE: &[f64] = &[
    1.0076093e2,
    1.0079155e2,
    1.0869566e2,
    1.0201308e2,
    1.0194557e2,
    1.0203063e2,
    1.0200132e2,
    1.0137174e2,
    1.0302335e2,
    1.0251207e2,
    1.0213477e2,
    1.0159935e2,
    1.0043140e2,
    1.0145092e2,
    1.0142402e2,
    1.0064669e2,
    9.9460342e1,
    9.8217003e1,
    9.4828033e1,
    9.8225990e1,
    1.0012050e2,
    1.0183862e2,
    1.0407636e2,
    9.0534508e1,
    9.5844887e1,
    9.9853935e1,
    1.0372716e2,
    1.0799881e2,
];
const MOSAIC_TILT: &[f64] = &[
    9.9900902e1,
    9.9932554e1,
    1.0869566e2,
    1.0189854e2,
    1.0059975e2,
    9.9453529e1,
    9.8192947e1,
    9.6332085e1,
    1.0293237e2,
    1.0144318e2,
    1.0008794e2,
    9.8574608e1,
    9.6428726e1,
    1.0145092e2,
    1.0142400e2,
    1.0064664e2,
    9.9460274e1,
    9.8216904e1,
    9.4828033e1,
    9.8225990e1,
    1.0012050e2,
    1.0183862e2,
    1.0407636e2,
    9.0534508e1,
    9.5844887e1,
    9.9853935e1,
    1.0372716e2,
    1.0799881e2,
];

/// Four registered panels with independent skies, shared extended emission,
/// and two observations per panel, through the host's final integration path.
#[test]
fn registered_mosaic_backgrounds_keep_their_output() {
    let (width, height) = (256, 240);
    let frames = (0..8)
        .map(|index| {
            let panel = index / 2;
            let (left, top) = ((panel % 2) * 96, (panel / 2) * 88);
            let data = (0..width * height)
                .map(|pixel| {
                    let (x, y) = (pixel % width, pixel / width);
                    if x < left || x >= left + 160 || y < top || y >= top + 152 {
                        return f32::NAN;
                    }
                    let (xx, yy) = (x as f32 / width as f32, y as f32 / height as f32);
                    let nebula =
                        110.0 * (-((xx - 0.43).powi(2) + (yy - 0.55).powi(2)) / 0.025).exp();
                    let sky = [0.0, 17.0, -12.0, 8.0][panel]
                        + [0.0, 22.0, -7.0, 13.0][panel] * xx
                        + [0.0, -15.0, 19.0, -9.0][panel] * yy;
                    100.0 + nebula + sky + noise(pixel, index, 0.4)
                })
                .collect();
            LinearImage::new(width, height, 1, data).unwrap()
        })
        .collect::<Vec<_>>();
    let options = BatchStackOptions {
        mosaic_panels: Some((0..8).map(|i| i / 2).collect()),
        ..Default::default()
    };
    let result = seiza_stacking::integrate_registered_frames(frames.len(), &options, |_, index| {
        Ok(frames[index].clone())
    })
    .unwrap();
    check(
        "REGISTERED_MOSAIC_BACKGROUNDS",
        &summary(&result.snapshot.image),
        REGISTERED_MOSAIC_BACKGROUNDS,
    );
}

const REGISTERED_MOSAIC_BACKGROUNDS: &[f64] = &[
    1.1784011e2,
    1.1949058e2,
    2.1827864e2,
    1.0593355e2,
    1.0802983e2,
    1.0996899e2,
    1.1201355e2,
    1.1455039e2,
    1.0586729e2,
    1.1042613e2,
    1.1471230e2,
    1.1176486e2,
    1.1382815e2,
    1.0599790e2,
    1.4850703e2,
    1.9072943e2,
    1.1452879e2,
    1.1306358e2,
    1.0557236e2,
    1.2173323e2,
    1.3830562e2,
    1.1219381e2,
    1.1256300e2,
    1.0508287e2,
    1.0660040e2,
    1.0832901e2,
    1.1044353e2,
    1.1217282e2,
];

/// Two nights on the upper pointing have different sky levels. One night
/// drops out partway through the overlap while the lower panel continues.
#[test]
fn a_partially_exposed_horizontal_mosaic_rim_keeps_its_output() {
    let (width, height) = (192, 320);
    let frames: Vec<_> = (0..6)
        .map(|frame| {
            let data = (0..width * height)
                .map(|pixel| {
                    let (x, y) = (pixel % width, pixel / width);
                    let (start, end, offset) = match frame {
                        0 | 1 => (0, 197, 4.0),
                        2 | 3 => (0, 231, -4.0),
                        _ => (120, height, 0.0),
                    };
                    if !(start..end).contains(&y) {
                        return f32::NAN;
                    }
                    80.0 + (0.07 * x as f32 + 0.02 * y as f32).sin() * 5.0
                        + offset
                        + noise(pixel, frame, 1.0)
                })
                .collect();
            LinearImage::new(width, height, 1, data).unwrap()
        })
        .collect();
    let options = BatchStackOptions {
        mosaic_panels: Some(vec![0, 0, 0, 0, 1, 1]),
        ..Default::default()
    };
    let result = seiza_stacking::integrate_registered_frames(frames.len(), &options, |_, i| {
        Ok(frames[i].clone())
    })
    .unwrap();
    let mut steps = Vec::new();
    for edge in [197, 231] {
        for x0 in [32, 96, 160] {
            let mut differences = Vec::new();
            for x in x0..x0 + 24 {
                let a = (edge - 2) * width + x;
                let b = (edge + 2) * width + x;
                let step = |im: &LinearImage| im.data[b] - im.data[a];
                differences.push(
                    step(&result.snapshot.image) - 0.5 * (step(&frames[4]) + step(&frames[5])),
                );
            }
            steps.push(f64::from(
                seiza_stats::median_in_place(&mut differences).unwrap(),
            ));
        }
    }
    assert!(steps.iter().all(|step| step.abs() < 0.5), "{steps:?}");
    check("DITHERED_HORIZONTAL_RIM", &steps, DITHERED_HORIZONTAL_RIM);
}
const DITHERED_HORIZONTAL_RIM: &[f64] = &[
    -4.2862320e-1,
    -4.0854073e-1,
    -3.9873123e-1,
    -1.0133553e-1,
    -1.0144043e-1,
    -1.0144043e-1,
];

/// The mosaic of the partially exposed rim, drizzled at twice the scale by
/// the host's final pass: each drop takes its registered sample's panel
/// correction and seam blending.
#[test]
fn a_drizzled_mosaic_with_a_partially_exposed_rim_keeps_its_output() {
    let (width, height) = (96, 160);
    let frames: Vec<_> = (0..6)
        .map(|frame| {
            let data = (0..width * height)
                .map(|pixel| {
                    let (x, y) = (pixel % width, pixel / width);
                    let (start, end, offset) = match frame {
                        0 | 1 => (0, 99, 4.0),
                        2 | 3 => (0, 116, -4.0),
                        _ => (60, height, 0.0),
                    };
                    if !(start..end).contains(&y) {
                        return f32::NAN;
                    }
                    80.0 + (0.14 * x as f32 + 0.04 * y as f32).sin() * 5.0
                        + offset
                        + noise(pixel, frame, 1.0)
                })
                .collect();
            LinearImage::new(width, height, 1, data).unwrap()
        })
        .collect();
    let options = BatchStackOptions {
        mosaic_panels: Some(vec![0, 0, 0, 0, 1, 1]),
        ..Default::default()
    };
    let (_, drizzled) = seiza_stacking::integrate_and_drizzle_registered_frames_banded(
        frames.len(),
        &options,
        &DrizzleOptions {
            scale: 2,
            drop_shrink: None,
        },
        |index| Ok(frames[index].clone()),
        |index| {
            Ok(seiza_stacking::DrizzleSource {
                image: frames[index].clone(),
                layout: None,
                mapping: seiza_stacking::RegisteredFrameMapping::identity(&frames[index]),
            })
        },
        |_, _, _| {},
    )
    .unwrap();
    check(
        "DRIZZLED_MOSAIC_RIM",
        &summary(&drizzled.image),
        DRIZZLED_MOSAIC_RIM,
    );
}
const DRIZZLED_MOSAIC_RIM: &[f64] = &[
    7.9223390e1,
    7.9312805e1,
    8.6494553e1,
    8.3707565e1,
    7.4610703e1,
    8.2378609e1,
    7.6484871e1,
    7.9184608e1,
    8.1126610e1,
    7.7169769e1,
    8.4088631e1,
    7.5374008e1,
    8.5184578e1,
    7.6280334e1,
    8.4564346e1,
    7.8403221e1,
    8.1705971e1,
    8.1601044e1,
    7.6078857e1,
    8.2477455e1,
    7.3965767e1,
    8.2984009e1,
    7.4215210e1,
    8.0098251e1,
    7.4429169e1,
    7.7719124e1,
    7.8325333e1,
    7.5424255e1,
];

/// What a host's calibrated source holds, for the drizzle cases below.
#[derive(Clone, Copy, PartialEq)]
enum HostSource {
    /// One channel.
    Mono,
    /// Three channels.
    Colour,
    /// An RGGB mosaic, registered from the whole colour frame.
    Bayer,
    /// An RGGB mosaic, registered a photosite at a time, so each registered
    /// pixel holds only its nearest photosite's colour.
    BayerPhotosites,
}

/// Frames a host registered itself: each calibrated source, its registered
/// image and the mapping between them.
struct HostFrames {
    sources: Vec<LinearImage>,
    registered: Vec<LinearImage>,
    mappings: Vec<seiza_stacking::RegisteredFrameMapping>,
    layout: Option<seiza_stacking::BayerLayout>,
}

/// Eight frames of the star field under `geometry`'s source-to-reference
/// transform and warp, with a bright trail across source row 70 of the
/// fourth. Each frame's signal is scaled by `gain`; with `normalize` its
/// mapping carries the global normalization that matches it to the first.
fn host_frames(
    kind: HostSource,
    geometry: impl Fn(
        usize,
    ) -> (
        seiza_stacking::SimilarityTransform,
        Option<seiza_stacking::PolynomialWarp>,
    ),
    gain: impl Fn(usize) -> f32,
    normalize: bool,
) -> HostFrames {
    const SKY: [f32; 3] = [400.0, 300.0, 200.0];
    const COLOR: [f32; 3] = [1.0, 0.8, 0.6];
    let stars = stars();
    let channels = if kind == HostSource::Mono { 1 } else { 3 };
    let layout = matches!(kind, HostSource::Bayer | HostSource::BayerPhotosites).then_some(
        seiza_stacking::BayerLayout {
            pattern: seiza_fits::BayerPattern::Rggb,
            x_offset: 0,
            y_offset: 0,
        },
    );
    let whole = seiza_stacking::ReferenceRegion {
        x: 0,
        y: 0,
        width: WIDTH,
        height: HEIGHT,
    };
    let mut frames = HostFrames {
        sources: Vec::new(),
        registered: Vec::new(),
        mappings: Vec::new(),
        layout,
    };
    for frame in 0..SHIFTS.len() {
        let (transform, warp) = geometry(frame);
        let mut data = Vec::with_capacity(WIDTH * HEIGHT * channels);
        for index in 0..WIDTH * HEIGHT {
            let (x, y) = ((index % WIDTH) as f64, (index / WIDTH) as f64);
            // Where this source pixel lies on the reference grid.
            let mut at = transform.apply(x, y);
            if let Some(warp) = &warp {
                for _ in 0..8 {
                    let (source_x, source_y) = warp.apply(at.0, at.1);
                    at = (at.0 - (source_x - x), at.1 - (source_y - y));
                }
            }
            let (at_x, at_y) = (at.0 as f32, at.1 as f32);
            let light = star_light(&stars, at_x, at_y);
            let gradient = 0.05 * at_x + 0.03 * at_y;
            let trail = if frame == 3 && index / WIDTH == 70 {
                3_000.0
            } else {
                0.0
            };
            for channel in 0..channels {
                let sky = if channels == 1 {
                    100.0 + gradient + light
                } else {
                    SKY[channel] + gradient + COLOR[channel] * light
                };
                data.push(
                    gain(frame) * sky + trail + noise(index * channels + channel, frame, 3.0),
                );
            }
        }
        let full = LinearImage::new(WIDTH, HEIGHT, channels, data).unwrap();
        let mut mapping = seiza_stacking::RegisteredFrameMapping::new(
            WIDTH,
            HEIGHT,
            transform,
            seiza_stacking::NormalizationMap::identity(&full),
        )
        .unwrap();
        mapping.set_warp(warp).unwrap();
        let register = |mapping: &seiza_stacking::RegisteredFrameMapping| match kind {
            HostSource::BayerPhotosites => mapping
                .extract_region_photosites(&full, whole, layout.unwrap())
                .unwrap(),
            _ => mapping.extract_region(&full, whole).unwrap(),
        };
        let mut registered = register(&mapping);
        if normalize {
            let reference = frames.registered.first().unwrap_or(&registered);
            let normalization = seiza_stacking::NormalizationMap::estimate(
                reference,
                &registered,
                NormalizationMode::Global,
            )
            .unwrap();
            mapping = mapping.with_normalization(normalization).unwrap();
            registered = register(&mapping);
        }
        let source = match layout {
            // RGGB: red, green / green, blue.
            Some(_) => {
                let mosaic = (0..WIDTH * HEIGHT)
                    .map(|index| {
                        let (x, y) = (index % WIDTH, index / WIDTH);
                        full.data[index * 3 + [[0, 1], [1, 2]][y & 1][x & 1]]
                    })
                    .collect();
                LinearImage::new(WIDTH, HEIGHT, 1, mosaic).unwrap()
            }
            None => full,
        };
        frames.sources.push(source);
        frames.registered.push(registered);
        frames.mappings.push(mapping);
    }
    frames
}

/// Each host frame moved by its whole dither, with no rotation.
fn shifted(
    frame: usize,
) -> (
    seiza_stacking::SimilarityTransform,
    Option<seiza_stacking::PolynomialWarp>,
) {
    let (dx, dy) = SHIFTS[frame];
    (
        seiza_stacking::SimilarityTransform {
            scale: 1.0,
            rotation_radians: 0.0,
            translation_x: -f64::from(dx),
            translation_y: -f64::from(dy),
        },
        None,
    )
}

/// Each host frame dithered and turned about the field's middle, up to a
/// little over three degrees: far enough that its drops are parallelograms.
fn rotated(
    frame: usize,
) -> (
    seiza_stacking::SimilarityTransform,
    Option<seiza_stacking::PolynomialWarp>,
) {
    let (dx, dy) = SHIFTS[frame];
    let rotation = 0.016 * (frame as f64 - 3.5);
    let (center_x, center_y) = ((WIDTH - 1) as f64 / 2.0, (HEIGHT - 1) as f64 / 2.0);
    let (sine, cosine) = rotation.sin_cos();
    (
        seiza_stacking::SimilarityTransform {
            scale: 1.0,
            rotation_radians: rotation,
            translation_x: center_x - (cosine * center_x - sine * center_y) - f64::from(dx),
            translation_y: center_y - (sine * center_x + cosine * center_y) - f64::from(dy),
        },
        None,
    )
}

/// Each host frame dithered and bent by a quadratic warp of up to a pixel
/// or so at the corners, growing with the frame.
fn warped(
    frame: usize,
) -> (
    seiza_stacking::SimilarityTransform,
    Option<seiza_stacking::PolynomialWarp>,
) {
    let (transform, _) = shifted(frame);
    let (center_x, center_y) = (WIDTH as f64 * 0.5, HEIGHT as f64 * 0.5);
    let scale = WIDTH.max(HEIGHT) as f64 * 0.5;
    let bend = 0.5 + 0.1 * frame as f64;
    // The source position of a reference pixel: the dither undone, then the
    // bend.
    let warp = serde_json::from_value(serde_json::json!({
        "order": 2,
        "center_x": center_x,
        "center_y": center_y,
        "scale": scale,
        "x": [
            center_x - transform.translation_x,
            scale,
            0.0,
            0.8 * bend,
            -0.3 * bend,
            0.5 * bend,
        ],
        "y": [
            center_y - transform.translation_y,
            0.0,
            scale,
            -0.4 * bend,
            0.6 * bend,
            0.7 * bend,
        ],
    }))
    .unwrap();
    (transform, Some(warp))
}

/// The drizzle of `frames` by the host's final pass.
fn host_drizzle(
    frames: &HostFrames,
    options: &BatchStackOptions,
    scale: u32,
    drop_shrink: Option<f32>,
) -> seiza_stacking::DrizzleResult {
    seiza_stacking::integrate_and_drizzle_registered_frames_banded(
        frames.sources.len(),
        options,
        &DrizzleOptions { scale, drop_shrink },
        |index| Ok(frames.registered[index].clone()),
        |index| {
            Ok(seiza_stacking::DrizzleSource {
                image: frames.sources[index].clone(),
                layout: frames.layout,
                mapping: frames.mappings[index].clone(),
            })
        },
        |_, _, _| {},
    )
    .unwrap()
    .1
}

/// A drizzle's image as [`summary`] reads it, with -1 where a grid point is
/// uncovered, then the number of its uncovered samples, then its weights as
/// [`summary`] reads them.
fn drizzle_summary(drizzled: &seiza_stacking::DrizzleResult) -> Vec<f64> {
    let mut values: Vec<f64> = summary(&drizzled.image)
        .into_iter()
        .map(|value| if value.is_finite() { value } else { -1.0 })
        .collect();
    values.push(
        drizzled
            .image
            .data
            .iter()
            .filter(|sample| !sample.is_finite())
            .count() as f64,
    );
    values.extend(summary(&drizzled.weight));
    values
}

/// A host's drizzle of monochrome frames at the reference scale and twice
/// it, with small, medium and whole drops, and with whole drops at four times
/// it, the widest a drop spreads: each leaves out the samples the integration
/// rejected under the fourth frame's trail.
#[test]
fn a_host_s_monochrome_drizzles_keep_their_output() {
    let frames = host_frames(HostSource::Mono, shifted, |_| 1.0, false);
    check_each(
        [
            (
                "HOST_DRIZZLED_MONO_1X_060",
                1,
                0.6,
                HOST_DRIZZLED_MONO_1X_060,
            ),
            (
                "HOST_DRIZZLED_MONO_1X_085",
                1,
                0.85,
                HOST_DRIZZLED_MONO_1X_085,
            ),
            (
                "HOST_DRIZZLED_MONO_1X_100",
                1,
                1.0,
                HOST_DRIZZLED_MONO_1X_100,
            ),
            (
                "HOST_DRIZZLED_MONO_2X_060",
                2,
                0.6,
                HOST_DRIZZLED_MONO_2X_060,
            ),
            (
                "HOST_DRIZZLED_MONO_2X_085",
                2,
                0.85,
                HOST_DRIZZLED_MONO_2X_085,
            ),
            (
                "HOST_DRIZZLED_MONO_2X_100",
                2,
                1.0,
                HOST_DRIZZLED_MONO_2X_100,
            ),
            (
                "HOST_DRIZZLED_MONO_4X_100",
                4,
                1.0,
                HOST_DRIZZLED_MONO_4X_100,
            ),
        ]
        .map(|(case, scale, shrink, expected)| {
            let drizzled =
                host_drizzle(&frames, &BatchStackOptions::default(), scale, Some(shrink));
            (case, drizzle_summary(&drizzled), expected)
        }),
    );
}

/// A host's evaluation of those monochrome drizzles together, from one
/// integration and one read of each source: each candidate's result over the
/// whole grid is the drizzle its own call makes, and is held to that
/// drizzle's recorded output.
#[test]
fn a_host_s_drizzle_evaluation_keeps_its_output() {
    let frames = host_frames(HostSource::Mono, shifted, |_| 1.0, false);
    let cases: [(&str, u32, f32, &[f64]); 7] = [
        (
            "HOST_DRIZZLED_MONO_1X_060",
            1,
            0.6,
            HOST_DRIZZLED_MONO_1X_060,
        ),
        (
            "HOST_DRIZZLED_MONO_1X_085",
            1,
            0.85,
            HOST_DRIZZLED_MONO_1X_085,
        ),
        (
            "HOST_DRIZZLED_MONO_1X_100",
            1,
            1.0,
            HOST_DRIZZLED_MONO_1X_100,
        ),
        (
            "HOST_DRIZZLED_MONO_2X_060",
            2,
            0.6,
            HOST_DRIZZLED_MONO_2X_060,
        ),
        (
            "HOST_DRIZZLED_MONO_2X_085",
            2,
            0.85,
            HOST_DRIZZLED_MONO_2X_085,
        ),
        (
            "HOST_DRIZZLED_MONO_2X_100",
            2,
            1.0,
            HOST_DRIZZLED_MONO_2X_100,
        ),
        (
            "HOST_DRIZZLED_MONO_4X_100",
            4,
            1.0,
            HOST_DRIZZLED_MONO_4X_100,
        ),
    ];
    let described = frames
        .mappings
        .iter()
        .zip(&frames.sources)
        .map(|(mapping, source)| seiza_stacking::DrizzleSourceFrame {
            mapping,
            width: source.width,
            height: source.height,
            layout: frames.layout,
        })
        .collect::<Vec<_>>();
    let candidates = cases.map(|(_, scale, shrink, _)| DrizzleOptions {
        scale,
        drop_shrink: Some(shrink),
    });
    let evaluation = seiza_stacking::evaluate_drizzle_candidates(
        &seiza_stacking::DrizzleEvaluationPlan {
            frames: &described,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        },
        &BatchStackOptions::default(),
        |index| Ok(frames.registered[index].clone()),
        |index| {
            Ok(seiza_stacking::DrizzleSource {
                image: frames.sources[index].clone(),
                layout: frames.layout,
                mapping: frames.mappings[index].clone(),
            })
        },
        |_, _, _| {},
    )
    .unwrap();
    check_each(
        cases
            .iter()
            .enumerate()
            .map(|(index, &(case, _, _, expected))| {
                let drizzled = evaluation.result(index, 0).unwrap();
                (case, drizzle_summary(drizzled), expected)
            }),
    );
}

/// A host's drizzle of Bayer frames, each photosite into its own colour: at
/// the reference scale and twice it, with small and medium drops and the
/// whole drops a Bayer frame takes by default; then one registered a
/// photosite at a time, where a sample's fate is its nearest photosite's.
#[test]
fn a_host_s_bayer_drizzles_keep_their_output() {
    let frames = host_frames(HostSource::Bayer, shifted, |_| 1.0, false);
    let photosites = host_frames(HostSource::BayerPhotosites, shifted, |_| 1.0, false);
    check_each(
        [
            (
                "HOST_DRIZZLED_BAYER_1X_060",
                &frames,
                1,
                Some(0.6),
                HOST_DRIZZLED_BAYER_1X_060,
            ),
            (
                "HOST_DRIZZLED_BAYER_1X_085",
                &frames,
                1,
                Some(0.85),
                HOST_DRIZZLED_BAYER_1X_085,
            ),
            (
                "HOST_DRIZZLED_BAYER_1X",
                &frames,
                1,
                None,
                HOST_DRIZZLED_BAYER_1X,
            ),
            (
                "HOST_DRIZZLED_BAYER_2X_060",
                &frames,
                2,
                Some(0.6),
                HOST_DRIZZLED_BAYER_2X_060,
            ),
            (
                "HOST_DRIZZLED_BAYER_2X_085",
                &frames,
                2,
                Some(0.85),
                HOST_DRIZZLED_BAYER_2X_085,
            ),
            (
                "HOST_DRIZZLED_BAYER_2X",
                &frames,
                2,
                None,
                HOST_DRIZZLED_BAYER_2X,
            ),
            (
                "HOST_DRIZZLED_BAYER_PHOTOSITES_2X",
                &photosites,
                2,
                None,
                HOST_DRIZZLED_BAYER_PHOTOSITES_2X,
            ),
        ]
        .map(|(case, frames, scale, shrink, expected)| {
            let drizzled = host_drizzle(frames, &BatchStackOptions::default(), scale, shrink);
            (case, drizzle_summary(&drizzled), expected)
        }),
    );
}

/// A host's drizzle of frames turned against the reference, whose drops are
/// parallelograms: weighted by frame and normalized to the first at three
/// times the scale, and with a monochrome frame's default drops at the
/// reference scale.
#[test]
fn a_host_s_drizzles_of_rotated_frames_keep_their_output() {
    let frames = host_frames(
        HostSource::Mono,
        rotated,
        |frame| 0.96 + 0.01 * frame as f32,
        true,
    );
    let weighted = BatchStackOptions {
        frame_weights: Some(
            (0..SHIFTS.len())
                .map(|frame| vec![0.6 + 0.1 * frame as f32])
                .collect(),
        ),
        ..Default::default()
    };
    check_each([
        (
            "HOST_DRIZZLED_ROTATED_WEIGHTED_3X_085",
            drizzle_summary(&host_drizzle(&frames, &weighted, 3, Some(0.85))),
            HOST_DRIZZLED_ROTATED_WEIGHTED_3X_085,
        ),
        (
            "HOST_DRIZZLED_ROTATED_1X",
            drizzle_summary(&host_drizzle(
                &frames,
                &BatchStackOptions::default(),
                1,
                None,
            )),
            HOST_DRIZZLED_ROTATED_1X,
        ),
    ]);
}

/// A host's drizzle of colour frames registered through a polynomial warp,
/// at twice the scale with the default drops.
#[test]
fn a_host_s_drizzle_of_warped_colour_frames_keeps_its_output() {
    let frames = host_frames(HostSource::Colour, warped, |_| 1.0, false);
    let drizzled = host_drizzle(&frames, &BatchStackOptions::default(), 2, None);
    check(
        "HOST_DRIZZLED_WARPED_COLOUR_2X",
        &drizzle_summary(&drizzled),
        HOST_DRIZZLED_WARPED_COLOUR_2X,
    );
}
const HOST_DRIZZLED_MONO_1X_060: &[f64] = &[
    1.5027377e2,
    2.8710068e2,
    4.0058911e3,
    1.0149068e2,
    1.0420005e2,
    1.0523391e2,
    1.2330762e2,
    1.1003805e2,
    1.0239073e2,
    1.0468677e2,
    1.0659827e2,
    1.0757552e2,
    1.0935816e2,
    1.0258688e2,
    1.0571466e2,
    1.0777866e2,
    1.0871856e2,
    1.1054937e2,
    1.0437077e2,
    1.0514413e2,
    1.0784708e2,
    1.1097273e2,
    1.1211502e2,
    1.0534496e2,
    1.8262962e2,
    1.0944292e2,
    1.1130067e2,
    1.1533146e2,
    0.0000000e0,
    2.7907132e0,
    2.8048531e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
    2.8800004e0,
];
const HOST_DRIZZLED_MONO_1X_085: &[f64] = &[
    1.5026747e2,
    2.8569894e2,
    3.9480776e3,
    1.0153308e2,
    1.0410612e2,
    1.0534749e2,
    1.2334718e2,
    1.0988337e2,
    1.0232752e2,
    1.0472015e2,
    1.0657238e2,
    1.0776984e2,
    1.0921679e2,
    1.0256603e2,
    1.0581043e2,
    1.0770583e2,
    1.0878286e2,
    1.1075687e2,
    1.0444575e2,
    1.0524379e2,
    1.0800718e2,
    1.1084161e2,
    1.1208830e2,
    1.0535030e2,
    1.8099800e2,
    1.0936287e2,
    1.1138363e2,
    1.1559046e2,
    0.0000000e0,
    5.5986102e0,
    5.6275280e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
    5.7799993e0,
];
const HOST_DRIZZLED_MONO_1X_100: &[f64] = &[
    1.5026429e2,
    2.8482216e2,
    3.9034568e3,
    1.0155798e2,
    1.0399076e2,
    1.0540032e2,
    1.2303788e2,
    1.0982355e2,
    1.0231656e2,
    1.0474874e2,
    1.0652995e2,
    1.0780870e2,
    1.0921518e2,
    1.0258318e2,
    1.0581809e2,
    1.0765459e2,
    1.0881824e2,
    1.1084465e2,
    1.0447614e2,
    1.0530553e2,
    1.0809082e2,
    1.1080149e2,
    1.1205939e2,
    1.0535052e2,
    1.7917072e2,
    1.0929914e2,
    1.1140522e2,
    1.1578284e2,
    0.0000000e0,
    7.7471766e0,
    7.7877609e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
    8.0000010e0,
];
const HOST_DRIZZLED_MONO_2X_060: &[f64] = &[
    1.5026487e2,
    2.8970553e2,
    4.2222812e3,
    1.0129729e2,
    1.0358533e2,
    1.0469318e2,
    1.1123532e2,
    1.0872923e2,
    1.0220811e2,
    1.0462252e2,
    1.0593919e2,
    1.1021134e2,
    1.1002942e2,
    1.0287177e2,
    1.0403275e2,
    1.0855786e2,
    1.0838898e2,
    1.0981673e2,
    1.0291799e2,
    1.0575931e2,
    1.0893162e2,
    1.1079196e2,
    1.1321442e2,
    1.0497916e2,
    1.0775171e2,
    1.0894897e2,
    1.1199686e2,
    1.1413647e2,
    0.0000000e0,
    2.7907131e0,
    2.8503227e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
    3.3600001e0,
];
const HOST_DRIZZLED_MONO_2X_085: &[f64] = &[
    1.5026411e2,
    2.8822608e2,
    4.1707910e3,
    1.0103624e2,
    1.0327280e2,
    1.0473938e2,
    1.1108933e2,
    1.0885641e2,
    1.0235249e2,
    1.0438436e2,
    1.0590620e2,
    1.0989297e2,
    1.0991140e2,
    1.0275732e2,
    1.0400631e2,
    1.0823388e2,
    1.0847379e2,
    1.1023297e2,
    1.0296047e2,
    1.0557822e2,
    1.0882526e2,
    1.1071024e2,
    1.1295991e2,
    1.0506953e2,
    1.0757890e2,
    1.0910509e2,
    1.1190683e2,
    1.1409843e2,
    0.0000000e0,
    5.5986110e0,
    5.6521854e0,
    6.3724999e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
    6.2075000e0,
];
const HOST_DRIZZLED_MONO_2X_100: &[f64] = &[
    1.5026455e2,
    2.8733310e2,
    4.1464917e3,
    1.0098228e2,
    1.0312658e2,
    1.0477331e2,
    1.1114952e2,
    1.0893922e2,
    1.0235268e2,
    1.0428615e2,
    1.0583650e2,
    1.0961398e2,
    1.0991801e2,
    1.0262148e2,
    1.0388721e2,
    1.0808736e2,
    1.0852650e2,
    1.1056992e2,
    1.0300735e2,
    1.0552042e2,
    1.0869186e2,
    1.1067026e2,
    1.1277059e2,
    1.0506451e2,
    1.0750368e2,
    1.0916798e2,
    1.1180569e2,
    1.1404897e2,
    0.0000000e0,
    7.7471758e0,
    7.7891163e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
];
const HOST_DRIZZLED_MONO_4X_100: &[f64] = &[
    1.5026508e2,
    2.8803126e2,
    4.2021758e3,
    9.9601021e1,
    1.0238012e2,
    1.0480977e2,
    1.0744141e2,
    1.0949984e2,
    1.0077821e2,
    1.0563649e2,
    1.0504604e2,
    1.0800254e2,
    1.0995025e2,
    1.0184619e2,
    1.0496445e2,
    1.0816816e2,
    1.1113407e2,
    1.1224309e2,
    1.0495348e2,
    1.0558244e2,
    1.0792465e2,
    1.1023519e2,
    1.1325019e2,
    1.0374001e2,
    1.0713140e2,
    1.0924281e2,
    1.1187926e2,
    1.1431580e2,
    0.0000000e0,
    7.7471758e0,
    7.7896079e0,
    8.0000000e0,
    7.2000008e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    7.0000000e0,
    7.2000008e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    7.0000000e0,
    7.2000008e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    7.0000000e0,
    7.2000008e0,
    8.0000000e0,
    8.0000000e0,
    8.0000000e0,
    7.0000000e0,
    6.2000008e0,
    7.0000000e0,
    7.0000000e0,
    7.0000000e0,
    6.0000000e0,
];
const HOST_DRIZZLED_BAYER_1X_060: &[f64] = &[
    4.5040800e2,
    5.1322034e2,
    4.2168818e3,
    3.4164277e2,
    3.9358167e2,
    3.4822397e3,
    2.3301609e2,
    2.7578398e2,
    2.6657061e3,
    4.0029120e2,
    3.0054904e2,
    2.0135599e2,
    4.0426965e2,
    3.0288574e2,
    2.0197282e2,
    4.0358261e2,
    3.0483157e2,
    2.0704846e2,
    4.1709033e2,
    3.2662439e2,
    2.1371910e2,
    4.1133209e2,
    3.0957333e2,
    2.0968169e2,
    4.0330908e2,
    3.0324487e2,
    2.0194118e2,
    4.0476129e2,
    3.0492502e2,
    2.0363507e2,
    4.0543155e2,
    3.0644739e2,
    2.0505463e2,
    4.0752478e2,
    3.0893713e2,
    2.0879674e2,
    4.1072366e2,
    3.1179666e2,
    2.0896049e2,
    4.0244287e2,
    3.0326437e2,
    2.0234050e2,
    4.0520602e2,
    3.0580527e2,
    2.0585538e2,
    4.0754135e2,
    3.0746155e2,
    2.0689087e2,
    4.0916922e2,
    3.0844821e2,
    2.0799825e2,
    4.1093259e2,
    3.1039056e2,
    2.1101080e2,
    4.0434689e2,
    3.0445526e2,
    2.0426349e2,
    4.0632852e2,
    3.0649536e2,
    2.0669707e2,
    4.0860510e2,
    3.0717532e2,
    2.0856908e2,
    4.1110907e2,
    3.0914386e2,
    2.0992116e2,
    4.1089838e2,
    3.1325598e2,
    2.1370479e2,
    4.0452701e2,
    3.0535541e2,
    2.0669463e2,
    4.7219272e2,
    3.9193430e2,
    2.4294789e2,
    4.0753952e2,
    3.0856390e2,
    2.1032381e2,
    4.1097708e2,
    3.1006650e2,
    2.0984668e2,
    4.1328485e2,
    3.1350800e2,
    2.1410934e2,
    1.0300000e2,
    6.9566215e-1,
    7.7029761e-1,
    1.1400001e0,
    1.3952325e0,
    1.5195971e0,
    2.0400000e0,
    7.0005082e-1,
    7.7206241e-1,
    1.1400001e0,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
    1.1400001e0,
    8.4000021e-1,
    8.9999992e-1,
];
const HOST_DRIZZLED_BAYER_1X_085: &[f64] = &[
    4.5027225e2,
    5.1169686e2,
    4.1729478e3,
    3.4163751e2,
    3.9284372e2,
    3.3933623e3,
    2.3301015e2,
    2.7495943e2,
    2.5772090e3,
    4.0022711e2,
    3.0074063e2,
    2.0129933e2,
    4.0410864e2,
    3.0285220e2,
    2.0220253e2,
    4.0369720e2,
    3.0502020e2,
    2.0691997e2,
    4.1702402e2,
    3.2623315e2,
    2.1332991e2,
    4.1124954e2,
    3.0947427e2,
    2.0961798e2,
    4.0321191e2,
    3.0316177e2,
    2.0186206e2,
    4.0488989e2,
    3.0463742e2,
    2.0358347e2,
    4.0561090e2,
    3.0615540e2,
    2.0511639e2,
    4.0753137e2,
    3.0887271e2,
    2.0881773e2,
    4.1065729e2,
    3.1169379e2,
    2.0909140e2,
    4.0243973e2,
    3.0310828e2,
    2.0232759e2,
    4.0526163e2,
    3.0553262e2,
    2.0576620e2,
    4.0759644e2,
    3.0732629e2,
    2.0693021e2,
    4.0912326e2,
    3.0851602e2,
    2.0804706e2,
    4.1085251e2,
    3.1045840e2,
    2.1121277e2,
    4.0436490e2,
    3.0420746e2,
    2.0420955e2,
    4.0623114e2,
    3.0648441e2,
    2.0658971e2,
    4.0865485e2,
    3.0729291e2,
    2.0863629e2,
    4.1124802e2,
    3.0925250e2,
    2.1007515e2,
    4.1095609e2,
    3.1341165e2,
    2.1350735e2,
    4.0435718e2,
    3.0546872e2,
    2.0667358e2,
    4.7066248e2,
    3.8542511e2,
    2.4180959e2,
    4.0758786e2,
    3.0875995e2,
    2.1023596e2,
    4.1117627e2,
    3.1010800e2,
    2.1002811e2,
    4.1357455e2,
    3.1373746e2,
    2.1429575e2,
    4.0000000e0,
    1.3958096e0,
    1.4877482e0,
    2.1293752e0,
    2.7990533e0,
    2.9484493e0,
    3.7912502e0,
    1.4042082e0,
    1.4912251e0,
    2.1293752e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
    2.1293752e0,
    1.9887500e0,
    1.6618750e0,
];
const HOST_DRIZZLED_BAYER_1X: &[f64] = &[
    4.5027047e2,
    5.1116084e2,
    4.1469390e3,
    3.4163576e2,
    3.9241180e2,
    3.3421074e3,
    2.3300956e2,
    2.7460612e2,
    2.5653293e3,
    4.0027911e2,
    3.0081018e2,
    2.0126089e2,
    4.0400720e2,
    3.0285696e2,
    2.0231126e2,
    4.0377127e2,
    3.0502341e2,
    2.0683208e2,
    4.1697195e2,
    3.2521762e2,
    2.1328229e2,
    4.1118069e2,
    3.0946994e2,
    2.0961819e2,
    4.0316714e2,
    3.0303882e2,
    2.0183838e2,
    4.0500623e2,
    3.0454941e2,
    2.0356625e2,
    4.0572644e2,
    3.0607803e2,
    2.0513242e2,
    4.0754398e2,
    3.0875003e2,
    2.0884691e2,
    4.1056256e2,
    3.1157806e2,
    2.0919267e2,
    4.0240482e2,
    3.0317041e2,
    2.0234099e2,
    4.0532718e2,
    3.0540125e2,
    2.0577400e2,
    4.0760947e2,
    3.0728500e2,
    2.0693837e2,
    4.0908481e2,
    3.0856595e2,
    2.0809317e2,
    4.1078824e2,
    3.1053366e2,
    2.1126039e2,
    4.0435654e2,
    3.0415131e2,
    2.0424123e2,
    4.0620880e2,
    3.0653110e2,
    2.0656169e2,
    4.0869244e2,
    3.0741711e2,
    2.0861612e2,
    4.1127771e2,
    3.0932681e2,
    2.1010889e2,
    4.1100320e2,
    3.1342166e2,
    2.1339284e2,
    4.0423502e2,
    3.0547971e2,
    2.0663365e2,
    4.6970029e2,
    3.8055490e2,
    2.4139249e2,
    4.0766193e2,
    3.0885068e2,
    2.1018794e2,
    4.1126123e2,
    3.1014102e2,
    2.1010295e2,
    4.1379517e2,
    3.1401187e2,
    2.1436336e2,
    4.0000000e0,
    1.9315918e0,
    2.0318083e0,
    2.8700001e0,
    3.8732359e0,
    4.0248128e0,
    5.0400004e0,
    1.9429798e0,
    2.0364764e0,
    2.8700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
    2.8700001e0,
    2.9600000e0,
    2.1700001e0,
];
const HOST_DRIZZLED_BAYER_2X_060: &[f64] = &[
    4.5074108e2,
    5.1538433e2,
    4.6118975e3,
    3.4171976e2,
    3.9537829e2,
    3.6270696e3,
    2.3313251e2,
    2.7697926e2,
    2.6752993e3,
    4.0112808e2,
    3.0031454e2,
    1.9793007e2,
    4.0045831e2,
    3.0392572e2,
    2.0418254e2,
    4.0522284e2,
    3.0523099e2,
    2.0652403e2,
    4.1125513e2,
    3.0785522e2,
    2.1219199e2,
    4.0803625e2,
    3.0878406e2,
    2.0997939e2,
    4.0224756e2,
    3.0260355e2,
    2.0399159e2,
    4.0415991e2,
    3.0321301e2,
    2.0206322e2,
    4.0804382e2,
    3.0638953e2,
    2.0897655e2,
    4.0881326e2,
    3.0855252e2,
    2.1045079e2,
    4.1210086e2,
    3.0986191e2,
    2.0816173e2,
    4.0397818e2,
    3.0433987e2,
    2.0459706e2,
    4.0390002e2,
    3.0345743e2,
    2.0468362e2,
    4.0744180e2,
    3.0782187e2,
    2.0543451e2,
    4.0970712e2,
    3.0909720e2,
    2.1193344e2,
    4.0933759e2,
    3.0956381e2,
    2.1407243e2,
    4.0218655e2,
    3.0250299e2,
    2.0451166e2,
    4.0573712e2,
    3.0764719e2,
    2.0823494e2,
    4.0768930e2,
    3.0952011e2,
    2.0746791e2,
    4.1000690e2,
    3.0916937e2,
    2.1316962e2,
    4.1292950e2,
    3.1360809e2,
    2.1310922e2,
    4.0441138e2,
    3.0644812e2,
    2.0756192e2,
    4.0858847e2,
    3.0623544e2,
    2.0536945e2,
    4.0779556e2,
    3.1108942e2,
    2.1139549e2,
    4.1105487e2,
    3.0998917e2,
    2.1397955e2,
    4.1245486e2,
    3.1166882e2,
    2.1554727e2,
    1.7506000e4,
    6.9566216e-1,
    8.8087134e-1,
    2.1199999e0,
    1.3952325e0,
    1.6527637e0,
    2.7599998e0,
    7.0005083e-1,
    8.8291329e-1,
    2.1199999e0,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
    2.1199999e0,
    6.0000050e-1,
    6.3999981e-1,
];
const HOST_DRIZZLED_BAYER_2X_085: &[f64] = &[
    4.5051746e2,
    5.1402807e2,
    4.5352847e3,
    3.4166546e2,
    3.9442050e2,
    3.5796653e3,
    2.3304761e2,
    2.7621681e2,
    2.6647473e3,
    4.0150079e2,
    3.0050787e2,
    1.9850778e2,
    4.0080853e2,
    3.0370215e2,
    2.0360887e2,
    4.0511398e2,
    3.0530734e2,
    2.0619254e2,
    4.1130325e2,
    3.0842996e2,
    2.1197632e2,
    4.0829721e2,
    3.0817484e2,
    2.0952356e2,
    4.0183325e2,
    3.0208511e2,
    2.0354529e2,
    4.0412622e2,
    3.0335233e2,
    2.0282318e2,
    4.0792014e2,
    3.0589514e2,
    2.0818503e2,
    4.0851575e2,
    3.0808212e2,
    2.0981955e2,
    4.1188266e2,
    3.0993811e2,
    2.0893120e2,
    4.0402136e2,
    3.0359293e2,
    2.0390929e2,
    4.0413565e2,
    3.0401721e2,
    2.0471329e2,
    4.0749582e2,
    3.0764539e2,
    2.0646362e2,
    4.0969244e2,
    3.0924481e2,
    2.1129230e2,
    4.0948138e2,
    3.1009589e2,
    2.1271266e2,
    4.0211441e2,
    3.0248376e2,
    2.0431294e2,
    4.0548297e2,
    3.0728192e2,
    2.0720184e2,
    4.0800534e2,
    3.0839554e2,
    2.0748610e2,
    4.0998972e2,
    3.0984573e2,
    2.1270992e2,
    4.1250336e2,
    3.1375610e2,
    2.1278093e2,
    4.0459821e2,
    3.0629892e2,
    2.0610773e2,
    4.0868021e2,
    3.0667047e2,
    2.0595386e2,
    4.0818408e2,
    3.1053522e2,
    2.1062610e2,
    4.1089740e2,
    3.1132117e2,
    2.1292911e2,
    4.1268137e2,
    3.1217804e2,
    2.1501195e2,
    1.0760000e3,
    1.3958096e0,
    1.5899857e0,
    3.1949999e0,
    2.7990533e0,
    3.0714845e0,
    4.6199999e0,
    1.4042082e0,
    1.5938838e0,
    3.1949999e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
    3.1949999e0,
    1.5875006e0,
    1.4249997e0,
];
const HOST_DRIZZLED_BAYER_2X: &[f64] = &[
    4.5052101e2,
    5.1355559e2,
    4.5367866e3,
    3.4166532e2,
    3.9409432e2,
    3.5736367e3,
    2.3304913e2,
    2.7590362e2,
    2.6645247e3,
    4.0169708e2,
    3.0046109e2,
    1.9903241e2,
    4.0098438e2,
    3.0363794e2,
    2.0321883e2,
    4.0498553e2,
    3.0534961e2,
    2.0589117e2,
    4.1132745e2,
    3.0861777e2,
    2.1175446e2,
    4.0838287e2,
    3.0806763e2,
    2.0917287e2,
    4.0161850e2,
    3.0209952e2,
    2.0326495e2,
    4.0407666e2,
    3.0346347e2,
    2.0321063e2,
    4.0780798e2,
    3.0583246e2,
    2.0776007e2,
    4.0832422e2,
    3.0805148e2,
    2.0945229e2,
    4.1175934e2,
    3.1002173e2,
    2.0949214e2,
    4.0408847e2,
    3.0340137e2,
    2.0345465e2,
    4.0425836e2,
    3.0414471e2,
    2.0459886e2,
    4.0761087e2,
    3.0764505e2,
    2.0697878e2,
    4.0971216e2,
    3.0932065e2,
    2.1084109e2,
    4.0955490e2,
    3.1016956e2,
    2.1206570e2,
    4.0205139e2,
    3.0256525e2,
    2.0423828e2,
    4.0533896e2,
    3.0712000e2,
    2.0655971e2,
    4.0811218e2,
    3.0807599e2,
    2.0759631e2,
    4.1005313e2,
    3.1002829e2,
    2.1235614e2,
    4.1223633e2,
    3.1370465e2,
    2.1251352e2,
    4.0470346e2,
    3.0622617e2,
    2.0519191e2,
    4.0866470e2,
    3.0671417e2,
    2.0644011e2,
    4.0848010e2,
    3.1030420e2,
    2.1028922e2,
    4.1089481e2,
    3.1167255e2,
    2.1233560e2,
    4.1293436e2,
    3.1229636e2,
    2.1465157e2,
    1.0760000e3,
    1.9315918e0,
    2.1145603e0,
    3.7199998e0,
    3.8732357e0,
    4.1169100e0,
    5.8399997e0,
    1.9429798e0,
    2.1195408e0,
    3.7199998e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
];
const HOST_DRIZZLED_BAYER_PHOTOSITES_2X: &[f64] = &[
    4.5116940e2,
    5.1579815e2,
    6.3616338e3,
    3.4171802e2,
    3.9431329e2,
    3.5736367e3,
    2.3304373e2,
    2.7587050e2,
    2.6645247e3,
    4.0169708e2,
    3.0046109e2,
    1.9903241e2,
    4.0098438e2,
    3.0363794e2,
    2.0321883e2,
    4.0498553e2,
    3.0534961e2,
    2.0589117e2,
    4.1132745e2,
    3.0861777e2,
    2.1175446e2,
    4.0885278e2,
    3.0806763e2,
    2.0917287e2,
    4.0161850e2,
    3.0209952e2,
    2.0326495e2,
    4.0407666e2,
    3.0346347e2,
    2.0321063e2,
    4.0780798e2,
    3.0583246e2,
    2.0776007e2,
    4.0832422e2,
    3.0805148e2,
    2.0945229e2,
    4.1175934e2,
    3.1002173e2,
    2.0949214e2,
    4.0408847e2,
    3.0340137e2,
    2.0345465e2,
    4.0425836e2,
    3.0414471e2,
    2.0459886e2,
    4.0761087e2,
    3.0764505e2,
    2.0697878e2,
    4.0971216e2,
    3.0932065e2,
    2.1084109e2,
    4.0955490e2,
    3.1016956e2,
    2.1206570e2,
    4.0205139e2,
    3.0256525e2,
    2.0423828e2,
    4.0533896e2,
    3.0712000e2,
    2.0655971e2,
    4.0811218e2,
    3.0807599e2,
    2.0759631e2,
    4.1005313e2,
    3.1002829e2,
    2.1235614e2,
    4.1223633e2,
    3.1370465e2,
    2.1251352e2,
    4.0470346e2,
    3.0622617e2,
    2.0519191e2,
    4.0866470e2,
    3.0671417e2,
    2.0644011e2,
    4.0848010e2,
    3.1030420e2,
    2.1028922e2,
    4.1089481e2,
    3.1167255e2,
    2.1233560e2,
    4.1293436e2,
    3.1229636e2,
    2.1465157e2,
    1.0700000e3,
    1.9305501e0,
    2.1138693e0,
    3.7199998e0,
    3.8758464e0,
    4.1201579e0,
    5.8399997e0,
    1.9450371e0,
    2.1212832e0,
    3.7199998e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    2.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
    3.7199998e0,
    2.3600006e0,
    1.9199996e0,
];
const HOST_DRIZZLED_ROTATED_WEIGHTED_3X_085: &[f64] = &[
    1.4396550e2,
    2.7597242e2,
    3.9917239e3,
    9.7317406e1,
    9.9340958e1,
    1.0236085e2,
    1.0276798e2,
    1.0410770e2,
    9.6960861e1,
    1.0071667e2,
    1.0299321e2,
    1.0400829e2,
    1.0552675e2,
    9.7473557e1,
    1.0047334e2,
    1.0376043e2,
    1.0398877e2,
    1.0639799e2,
    9.9909012e1,
    1.0117828e2,
    1.0303781e2,
    1.0657758e2,
    1.0839510e2,
    1.0127724e2,
    1.0268588e2,
    1.0390981e2,
    1.0850404e2,
    1.0965353e2,
    2.1000000e1,
    5.2851863e0,
    5.3568084e0,
    7.6000004e0,
    3.5729551e0,
    4.0907869e0,
    5.8560114e0,
    5.1044173e0,
    4.8262029e0,
    5.5743847e0,
    7.0533543e0,
    4.6772327e0,
    6.4463701e0,
    5.2915583e0,
    5.5445409e0,
    6.2768373e0,
    5.0736480e0,
    5.1731920e0,
    5.5005107e0,
    5.4684429e0,
    4.2782493e0,
    5.0347309e0,
    5.4393134e0,
    5.0519853e0,
    4.3443160e0,
    4.6011963e0,
    4.6901240e0,
    5.7359495e0,
    4.5853381e0,
];
const HOST_DRIZZLED_ROTATED_1X: &[f64] = &[
    1.4394603e2,
    2.7215162e2,
    3.7709658e3,
    9.7044807e1,
    1.0011536e2,
    1.0118020e2,
    1.1753482e2,
    1.0471965e2,
    9.7909416e1,
    1.0055168e2,
    1.0166579e2,
    1.0357892e2,
    1.0494433e2,
    9.9105904e1,
    1.0133363e2,
    1.0322153e2,
    1.0495417e2,
    1.0745101e2,
    1.0042216e2,
    1.0233423e2,
    1.0324010e2,
    1.0499694e2,
    1.0796823e2,
    1.0051128e2,
    1.6948645e2,
    1.0494370e2,
    1.0635906e2,
    1.1101746e2,
    0.0000000e0,
    6.2451463e0,
    6.2854540e0,
    6.4846258e0,
    6.4797053e0,
    6.4796877e0,
    6.4792376e0,
    6.4797235e0,
    6.4789243e0,
    6.4791384e0,
    6.4791160e0,
    6.4792118e0,
    6.4792399e0,
    6.4792409e0,
    6.4789233e0,
    6.4802346e0,
    6.4581137e0,
    6.4793558e0,
    6.4789238e0,
    6.4789228e0,
    6.4792948e0,
    6.4808540e0,
    6.4805536e0,
    6.4816699e0,
    6.4789233e0,
    6.4806504e0,
    6.4790602e0,
    6.4799953e0,
    6.4796505e0,
];
const HOST_DRIZZLED_WARPED_COLOUR_2X: &[f64] = &[
    4.5029008e2,
    5.1302148e2,
    4.4696230e3,
    3.4166967e2,
    3.9422732e2,
    3.5582747e3,
    2.3303845e2,
    2.7580312e2,
    2.6455950e3,
    4.0056259e2,
    3.0113828e2,
    2.0111435e2,
    4.0221243e2,
    3.0234451e2,
    2.0258798e2,
    4.0536130e2,
    3.0583203e2,
    2.0541447e2,
    4.1127994e2,
    3.1139447e2,
    2.0963670e2,
    4.0900381e2,
    3.0891617e2,
    2.0953494e2,
    4.0149261e2,
    3.0151300e2,
    2.0243169e2,
    4.0392474e2,
    3.0371619e2,
    2.0326215e2,
    4.0682877e2,
    3.0587296e2,
    2.0643239e2,
    4.0862601e2,
    3.0806946e2,
    2.0761450e2,
    4.0988080e2,
    3.1014459e2,
    2.1126860e2,
    4.0350891e2,
    3.0320294e2,
    2.0249715e2,
    4.0497839e2,
    3.0461554e2,
    2.0536082e2,
    4.0743890e2,
    3.0782062e2,
    2.0639737e2,
    4.0962863e2,
    3.0930219e2,
    2.0898180e2,
    4.1160147e2,
    3.1140720e2,
    2.1160027e2,
    4.0333243e2,
    3.0306470e2,
    2.0343130e2,
    4.0593057e2,
    3.0661398e2,
    2.0560110e2,
    4.0800598e2,
    3.0714053e2,
    2.0778613e2,
    4.1107751e2,
    3.0990591e2,
    2.0979102e2,
    4.1202127e2,
    3.1324347e2,
    2.1221983e2,
    4.0424658e2,
    3.0434738e2,
    2.0535091e2,
    4.0813034e2,
    3.0672723e2,
    2.0695950e2,
    4.0843350e2,
    3.0963364e2,
    2.0998286e2,
    4.1126990e2,
    3.1189569e2,
    2.1174951e2,
    4.1382565e2,
    3.1386996e2,
    2.1427521e2,
    0.0000000e0,
    6.2742045e0,
    6.3158732e0,
    7.2536316e0,
    6.2741968e0,
    6.3158233e0,
    7.2536316e0,
    6.2727781e0,
    6.3145272e0,
    7.2536316e0,
    6.4290032e0,
    6.4290032e0,
    6.4290032e0,
    6.4511418e0,
    6.4511418e0,
    6.4511418e0,
    6.4035807e0,
    6.4035807e0,
    6.4035807e0,
    7.0451393e0,
    7.0451393e0,
    7.0451393e0,
    6.2425942e0,
    6.2425942e0,
    6.2425942e0,
    7.1139560e0,
    7.1139560e0,
    7.1139560e0,
    6.7577982e0,
    6.7577982e0,
    6.7577982e0,
    6.6717343e0,
    6.6717343e0,
    6.3529663e0,
    6.8759699e0,
    6.8759699e0,
    6.8759699e0,
    6.1764903e0,
    6.1764903e0,
    6.1764903e0,
    6.6124992e0,
    6.6124992e0,
    6.6124992e0,
    6.7108707e0,
    6.7108707e0,
    6.7108707e0,
    6.7726560e0,
    6.7726560e0,
    6.7726560e0,
    6.7208114e0,
    6.7208114e0,
    6.7208114e0,
    6.6256013e0,
    6.6256013e0,
    6.6256013e0,
    6.1548023e0,
    6.1548023e0,
    6.1548023e0,
    6.8660669e0,
    6.8660669e0,
    6.8660669e0,
    6.6738653e0,
    6.6738653e0,
    6.6738653e0,
    6.7593727e0,
    6.7593727e0,
    6.7593727e0,
    7.1199546e0,
    7.1199546e0,
    7.1199546e0,
    6.2316351e0,
    6.2316351e0,
    6.2316351e0,
    7.0771012e0,
    7.0771012e0,
    7.0771012e0,
    6.4323792e0,
    6.4323792e0,
    6.4323792e0,
    6.4893742e0,
    6.4893742e0,
    6.4893742e0,
    6.4264331e0,
    6.4264331e0,
    6.4264331e0,
];

/// Neither panel reaches its usual depth in the handoff. Two exposures of
/// the left panel continue across it. The right panel starts with two bright
/// exposures before the third brings its mean back to the common sky.
#[test]
fn two_shallow_mosaic_rims_keep_their_output() {
    let (width, height) = (768, 96);
    let ranges = [
        (0, 384, 0.0),
        (0, 384, 0.0),
        (0, 230, 0.0),
        (264, width, 10.0),
        (266, width, 10.0),
        (276, width, -20.0),
    ];
    let options = BatchStackOptions {
        mosaic_panels: Some(vec![0, 0, 0, 1, 1, 1]),
        ..Default::default()
    };
    let result = seiza_stacking::integrate_registered_frames(ranges.len(), &options, |_, i| {
        let (start, end, offset) = ranges[i];
        let data = (0..width * height)
            .map(|p| {
                let x = p % width;
                if (start..end).contains(&x) {
                    100.0 + offset
                } else {
                    f32::NAN
                }
            })
            .collect();
        LinearImage::new(width, height, 1, data)
    })
    .unwrap();
    let row = &result.snapshot.image.data[48 * width..49 * width];
    let summary = [250, 263, 264, 270, 275, 276, 290, 340].map(|x| f64::from(row[x]));
    check("TWO_SHALLOW_RIMS", &summary, TWO_SHALLOW_RIMS);
    assert!(row[250..300].iter().all(|v| (*v - 100.0).abs() < 0.1));
}
const TWO_SHALLOW_RIMS: &[f64] = &[
    1.0000156e2,
    1.0000967e2,
    1.0000967e2,
    1.0000999e2,
    1.0000999e2,
    9.9998909e1,
    1.0000000e2,
    1.0000000e2,
];

/// The two panels agree on the sky level but have different scatter. Both
/// observations of the top panel share the same taper at the shallow rim.
#[test]
fn a_feathered_mosaic_reports_the_variance_of_its_weighted_mean() {
    let (width, height) = (128, 256);
    let frames: Vec<_> = [98.0, 102.0, 96.0, 104.0]
        .into_iter()
        .enumerate()
        .map(|(i, value)| {
            let data = (0..width * height)
                .map(|p| {
                    let y = p / width;
                    if (i < 2 && y < 160) || (i >= 2 && y >= 64) {
                        value
                    } else {
                        f32::NAN
                    }
                })
                .collect();
            LinearImage::new(width, height, 1, data).unwrap()
        })
        .collect();
    let opts = BatchStackOptions {
        mosaic_panels: Some(vec![0, 0, 1, 1]),
        ..Default::default()
    };
    let result =
        seiza_stacking::integrate_registered_frames(4, &opts, |_, i| Ok(frames[i].clone()))
            .unwrap()
            .snapshot;
    let at = 152 * width + width / 2;
    assert_eq!(result.coverage[at], 4);
    let mass = result.weight_sum.as_ref().unwrap()[at];
    assert!(mass > 2.0 && mass < 3.9, "{mass}");
    // The lower pair has unit weights and deviations ±4. The upper pair
    // contributes the remaining mass, with deviations ±2.
    let expected_variance = (32.0 + (mass - 2.0) * 4.0) / 3.0;
    assert!((result.variance.data[at] - expected_variance).abs() < 0.0001);
    let summary = [result.image.data[at], mass, result.variance.data[at]].map(f64::from);
    check(
        "FEATHERED_MOSAIC_VARIANCE",
        &summary,
        FEATHERED_MOSAIC_VARIANCE,
    );
}
const FEATHERED_MOSAIC_VARIANCE: &[f64] = &[1.0000000e2, 2.3027968e0, 1.1070403e1];

/// A native-scale mono canvas with two dithered exposures per pointing.
/// The panels share fine sky structure, and a weak curved offset is buried
/// in individual noisy samples near their edges.
#[test]
fn faint_residuals_at_native_mosaic_edges_keep_their_output() {
    let (width, height) = (4352, 256);
    let origins = [0, 3, 1899, 1902];
    let frames = origins
        .iter()
        .enumerate()
        .map(|(frame, &left)| {
            let data = (0..width * height)
                .map(|pixel| {
                    let (x, y) = (pixel % width, pixel / width);
                    if !(left..left + 2450).contains(&x) {
                        return f32::NAN;
                    }
                    let sky = 80.0 + (x as f32 * 0.03 + y as f32 * 0.07).sin() * 7.0;
                    let offset = if frame >= 2 {
                        (y as f32 * 0.025).cos() * 2.0
                    } else {
                        0.0
                    };
                    sky + offset + noise(pixel, frame, 6.0)
                })
                .collect();
            LinearImage::new(width, height, 1, data).unwrap()
        })
        .collect::<Vec<_>>();
    let options = BatchStackOptions {
        mosaic_panels: Some(vec![0, 0, 1, 1]),
        ..Default::default()
    };
    let stack =
        seiza_stacking::integrate_registered_frames(4, &options, |_, i| Ok(frames[i].clone()))
            .unwrap();
    let mut steps = Vec::new();
    for (edge, continuing) in [(1900, 0), (2451, 2)] {
        for start in (0..height).step_by(32) {
            let mut delta = Vec::new();
            for y in start..start + 32 {
                for x in edge - 8..edge {
                    let p = y * width + x;
                    let step = |data: &[f32]| data[p + 16] - data[p];
                    let trend =
                        (step(&frames[continuing].data) + step(&frames[continuing + 1].data)) * 0.5;
                    delta.push(step(&stack.snapshot.image.data) - trend);
                }
            }
            steps.push(f64::from(seiza_stats::median_in_place(&mut delta).unwrap()));
        }
    }
    check("NATIVE_MOSAIC_STEPS", &steps, NATIVE_MOSAIC_STEPS);
    // The planted 2 ADU offset should leave less than 0.75 ADU on either edge.
    assert!(steps.iter().all(|step| step.abs() < 0.75), "{steps:?}");
}
const NATIVE_MOSAIC_STEPS: &[f64] = &[
    1.3016701e-1,
    9.8316193e-2,
    -7.1258545e-2,
    -1.5550804e-1,
    -1.3902283e-1,
    -2.8701782e-2,
    1.1190605e-1,
    1.5917587e-1,
    2.3809433e-2,
    1.9462585e-2,
    -4.2917252e-2,
    -4.9465179e-2,
    -3.8764954e-2,
    -1.4190674e-2,
    8.4667206e-3,
    3.2142639e-2,
];

/// Extended emission fills the overlap: only a relative constant is
/// measurable safely when there are too few dim background cells.
#[test]
fn a_signal_dominated_registered_mosaic_keeps_its_output() {
    let (width, height) = (160, 96);
    let images = (0..4)
        .map(|frame| {
            let panel = frame / 2;
            let data = (0..width * height)
                .map(|pixel| {
                    let (x, y) = (pixel % width, pixel / width);
                    if x < panel * 48 || x >= panel * 48 + 112 {
                        return f32::NAN;
                    }
                    let nebula = 100.0
                        * (-((x as f32 - 78.0).powi(2) + (y as f32 - 48.0).powi(2)) / 180.0).exp();
                    20.0 + nebula + panel as f32 * 18.0
                })
                .collect();
            LinearImage::new(width, height, 1, data).unwrap()
        })
        .collect::<Vec<_>>();
    let options = BatchStackOptions {
        mosaic_panels: Some(vec![0, 0, 1, 1]),
        ..Default::default()
    };
    let result = seiza_stacking::integrate_registered_frames(4, &options, |_, index| {
        Ok(images[index].clone())
    })
    .unwrap();
    check(
        "REGISTERED_SIGNAL_DOMINATED_MOSAIC",
        &summary(&result.snapshot.image),
        REGISTERED_SIGNAL_DOMINATED_MOSAIC,
    );
}
const REGISTERED_SIGNAL_DOMINATED_MOSAIC: &[f64] = &[
    3.2681552e1,
    3.5193859e1,
    1.2900000e2,
    2.8999996e1,
    2.9002277e1,
    2.9330900e1,
    2.9000553e1,
    2.9000004e1,
    2.8999996e1,
    2.9162500e1,
    5.2587708e1,
    2.9039196e1,
    2.9000004e1,
    2.8999996e1,
    2.9673790e1,
    1.2680228e2,
    2.9162510e1,
    2.9000004e1,
    2.8999996e1,
    2.9162502e1,
    5.2587708e1,
    2.9039196e1,
    2.9000004e1,
    2.8999996e1,
    2.9002277e1,
    2.9330900e1,
    2.9000553e1,
    2.9000004e1,
];

/// Paired samples: stellar structure under a steep sky,
/// a partial-cell overlap, and independently missing RGB samples.
#[test]
fn registered_mosaic_paired_samples_keep_their_output() {
    let mut fingerprint = Vec::new();
    for mode in 0..3 {
        let (width, height, channels, span, shift) = match mode {
            0 => (256, 192, 1, 160, 96),
            1 => (248, 128, 1, 128, 120),
            _ => (160, 96, 3, 112, 48),
        };
        let frames = (0..2)
            .map(|panel| {
                let data = (0..width * height * channels)
                    .map(|sample| {
                        let (pixel, c) = (sample / channels, sample % channels);
                        let (x, y) = (pixel % width, pixel / width);
                        if x < panel * shift
                            || x >= panel * shift + span
                            || (mode == 2 && ((c == 0 && x % 2 == 1) || (c == 1 && x % 2 == 0)))
                        {
                            return f32::NAN;
                        }
                        if mode == 0 {
                            100.0
                                + panel as f32 * 1000.0 * x as f32 / 256.0
                                + 1000.0
                                    * (-((x as f32 - 103.0).powi(2) + (y as f32 - 82.0).powi(2))
                                        / 8.0)
                                        .exp()
                        } else {
                            100.0 + panel as f32 * 18.0
                        }
                    })
                    .collect();
                LinearImage::new(width, height, channels, data).unwrap()
            })
            .collect::<Vec<_>>();
        let options = BatchStackOptions {
            mosaic_panels: Some(vec![0, 1]),
            gpu: GpuOptions {
                enabled: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let result =
            seiza_stacking::integrate_registered_frames(2, &options, |_, i| Ok(frames[i].clone()))
                .unwrap();
        // Summaries operate on finite scalar samples; preserve each channel's
        // support separately rather than hiding NaNs by replacing them.
        for c in 0..channels {
            let finite = result
                .snapshot
                .image
                .data
                .iter()
                .skip(c)
                .step_by(channels)
                .copied()
                .filter(|v| v.is_finite())
                .collect::<Vec<_>>();
            fingerprint.extend([
                finite.iter().map(|&v| f64::from(v)).sum::<f64>() / finite.len() as f64,
                (finite.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / finite.len() as f64)
                    .sqrt(),
                f64::from(finite.iter().copied().fold(f32::NEG_INFINITY, f32::max)),
                f64::from(finite.iter().copied().fold(f32::INFINITY, f32::min)),
            ]);
            fingerprint.extend((0..16).map(|i| f64::from(finite[i * (finite.len() - 1) / 15])));
        }
    }
    check(
        "REGISTERED_MOSAIC_PAIRED_SAMPLES",
        &fingerprint,
        REGISTERED_MOSAIC_PAIRED_SAMPLES,
    );
}
const REGISTERED_MOSAIC_PAIRED_SAMPLES: &[f64] = &[
    4.4592348e2,
    4.7247157e2,
    1.3875098e3,
    1.8723769e2,
    1.8748378e2,
    6.0814319e2,
    4.8995944e2,
    3.8565118e2,
    2.8545847e2,
    7.2622266e2,
    6.0822565e2,
    4.9001605e2,
    3.8369473e2,
    2.8537601e2,
    7.2630511e2,
    6.0830811e2,
    4.8779202e2,
    3.8363150e2,
    2.8529355e2,
    7.2638757e2,
    1.0900000e2,
    1.0900000e2,
    1.0900001e2,
    1.0899999e2,
    1.0899999e2,
    1.0900000e2,
    1.0899999e2,
    1.0900001e2,
    1.0899999e2,
    1.0900001e2,
    1.0899999e2,
    1.0900001e2,
    1.0899999e2,
    1.0900001e2,
    1.0899999e2,
    1.0900001e2,
    1.0899999e2,
    1.0900001e2,
    1.0899999e2,
    1.0900001e2,
    1.0899652e2,
    1.0899700e2,
    1.0954594e2,
    1.0844716e2,
    1.0844716e2,
    1.0887691e2,
    1.0932520e2,
    1.0865411e2,
    1.0910201e2,
    1.0954594e2,
    1.0887691e2,
    1.0932520e2,
    1.0865411e2,
    1.0910201e2,
    1.0954594e2,
    1.0887691e2,
    1.0932520e2,
    1.0865411e2,
    1.0910201e2,
    1.0954594e2,
    1.0900348e2,
    1.0900395e2,
    1.0955284e2,
    1.0845406e2,
    1.0845406e2,
    1.0888393e2,
    1.0933209e2,
    1.0866101e2,
    1.0910904e2,
    1.0955284e2,
    1.0888393e2,
    1.0933209e2,
    1.0866101e2,
    1.0910904e2,
    1.0955284e2,
    1.0888393e2,
    1.0933209e2,
    1.0866101e2,
    1.0910904e2,
    1.0955284e2,
    1.0900000e2,
    1.0900048e2,
    1.0955284e2,
    1.0844716e2,
    1.0844716e2,
    1.0888393e2,
    1.0933209e2,
    1.0866101e2,
    1.0910904e2,
    1.0955284e2,
    1.0888393e2,
    1.0933209e2,
    1.0866101e2,
    1.0910904e2,
    1.0955284e2,
    1.0888393e2,
    1.0933209e2,
    1.0866101e2,
    1.0910904e2,
    1.0955284e2,
];

/// A transient hit on a sampled position is rejected in the full-resolution
/// pass; its background estimate must not carry it into neighboring cells.
#[test]
fn registered_mosaic_sampled_outliers_keep_their_output() {
    let frames = (0..6)
        .map(|index| {
            let panel = index / 3;
            let data = (0..256 * 192)
                .map(|pixel| {
                    let (x, y) = (pixel % 256, pixel / 256);
                    if x < panel * 96 || x >= panel * 96 + 160 {
                        return f32::NAN;
                    }
                    100.0
                        + panel as f32 * 18.0
                        + if index == 0 && (x, y) == (97, 85) {
                            3000.0
                        } else {
                            0.0
                        }
                })
                .collect();
            LinearImage::new(256, 192, 1, data).unwrap()
        })
        .collect::<Vec<_>>();
    let options = BatchStackOptions {
        mosaic_panels: Some(vec![0, 0, 0, 1, 1, 1]),
        gpu: GpuOptions {
            enabled: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let result =
        seiza_stacking::integrate_registered_frames(6, &options, |_, i| Ok(frames[i].clone()))
            .unwrap();
    check(
        "REGISTERED_MOSAIC_SAMPLED_OUTLIERS",
        &summary(&result.snapshot.image),
        REGISTERED_MOSAIC_SAMPLED_OUTLIERS,
    );
}
const REGISTERED_MOSAIC_SAMPLED_OUTLIERS: &[f64] = &[
    1.0899991e2,
    1.0900101e2,
    1.0984227e2,
    1.0826203e2,
    1.0863063e2,
    1.0900360e2,
    1.0937584e2,
    1.0974372e2,
    1.0826204e2,
    1.0863065e2,
    1.0900368e2,
    1.0937583e2,
    1.0974371e2,
    1.0826205e2,
    1.0863065e2,
    1.0900368e2,
    1.0937582e2,
    1.0974371e2,
    1.0826206e2,
    1.0863066e2,
    1.0900368e2,
    1.0937581e2,
    1.0974370e2,
    1.0826207e2,
    1.0863068e2,
    1.0900360e2,
    1.0937580e2,
    1.0974368e2,
];

/// Frames large enough that, with the `gpu` feature and a GPU present,
/// they resample there, and a reintegration whose bands integrate there:
/// stacked on the CPU, which recorded the summaries, and where the GPU may,
/// whose single-precision work must stay within this file's tolerance of
/// the CPU's.
#[test]
fn a_stack_large_enough_for_the_gpu_keeps_its_output() {
    large_stack(
        false,
        true,
        NormalizationMode::Global,
        LARGE_LIVE,
        LARGE_REINTEGRATED,
    );
}

/// Preparation runs ahead of admission, including the first batch before
/// the lazy accumulator would previously have been offered to the GPU.
#[test]
fn a_pipelined_stack_large_enough_for_the_gpu_keeps_its_output() {
    large_stack(
        true,
        true,
        NormalizationMode::Global,
        LARGE_LIVE,
        LARGE_REINTEGRATED,
    );
}

#[test]
fn a_locally_normalized_pipelined_stack_large_enough_for_the_gpu_keeps_its_output() {
    large_stack(
        true,
        true,
        NormalizationMode::LocalBackground { tile_size: 256 },
        LARGE_LOCAL_LIVE,
        LARGE_LOCAL_REINTEGRATED,
    );
}

#[test]
fn a_live_only_pipelined_stack_large_enough_for_the_gpu_keeps_its_output() {
    large_stack(
        true,
        false,
        NormalizationMode::Global,
        LARGE_LIVE,
        LARGE_REINTEGRATED,
    );
}

#[test]
fn a_live_only_locally_normalized_pipelined_stack_large_enough_for_the_gpu_keeps_its_output() {
    large_stack(
        true,
        false,
        NormalizationMode::LocalBackground { tile_size: 256 },
        LARGE_LOCAL_LIVE,
        LARGE_LOCAL_REINTEGRATED,
    );
}

// First recorded with lazy accumulator startup, before preparation began
// with resident moments. Local background fits exercise a grid of offsets.
#[rustfmt::skip]
const LARGE_LOCAL_LIVE: &[f64] = &[1.3753775e2, 4.2612594e2, 1.7901762e4, 9.7660126e1, 1.0077525e2, 1.0335691e2, 1.0640367e2, 1.0966858e2, 1.0201498e2, 1.0470515e2, 1.0887883e2, 1.1164466e2, 1.1414726e2, 1.0607574e2, 1.0968913e2, 1.1207592e2, 1.1686057e2, 1.1866357e2, 1.1070406e2, 1.1461203e2, 1.1628728e2, 1.1977869e2, 1.2313171e2, 1.1482958e2, 1.1821077e2, 1.2167986e2, 1.2407181e2, 1.2762688e2];
#[rustfmt::skip]
const LARGE_LOCAL_REINTEGRATED: &[f64] = &[1.3727505e2, 4.2586739e2, 1.7901766e4, 9.7693291e1, 1.0079839e2, 1.0335708e2, 1.0641228e2, 1.0968208e2, 1.0204198e2, 1.0472189e2, 1.0887451e2, 1.1138803e2, 1.1416536e2, 1.0608914e2, 1.0969269e2, 1.1206200e2, 1.1686639e2, 1.1867995e2, 1.1070447e2, 1.1460416e2, 1.1626633e2, 1.1977422e2, 1.2313666e2, 1.1530080e2, 1.1819907e2, 1.2166008e2, 1.2406720e2, 1.2763174e2];

fn large_stack(
    pipelined: bool,
    retain: bool,
    normalization: NormalizationMode,
    live_expected: &[f64],
    reintegrated_expected: &[f64],
) {
    let stars = large_stars();
    let directory = tempfile::tempdir().unwrap();
    let paths = SHIFTS
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            let gain = 0.97 + 0.01 * frame as f32;
            let mut data: Vec<f32> = (0..LARGE_WIDTH * LARGE_HEIGHT)
                .map(|index| {
                    let (x, y) = ((index % LARGE_WIDTH) as f32, (index / LARGE_WIDTH) as f32);
                    let sky = 100.0 + 0.01 * x + 0.02 * y;
                    let light = large_star_light(&stars, (x, y), (dx, dy));
                    gain * (sky + light) + noise(index, frame, 3.0)
                })
                .collect();
            // A satellite trail in the first frame, which only the
            // reintegration can take out.
            if frame == 0 {
                for x in 0..LARGE_WIDTH {
                    data[(100 + x / 2) * LARGE_WIDTH + x] += 2_000.0;
                }
            }
            let path = directory.path().join(format!("large-{frame}.fits"));
            let image = LinearImage::new(LARGE_WIDTH, LARGE_HEIGHT, 1, data).unwrap();
            let cards = [
                WriteHeaderCard::new("IMAGETYP", HeaderValue::String("LIGHT".into())),
                WriteHeaderCard::new("EXPTIME", HeaderValue::Float(60.0)),
            ];
            write_processed_image_fits_f32(&path, &image, &[], &cards).unwrap();
            path
        })
        .collect::<Vec<_>>();
    for (on, gpu) in [
        ("CPU", GpuOptions::cpu()),
        ("GPU", GpuOptions::default()),
        (
            "traced GPU",
            GpuOptions {
                trace: true,
                ..GpuOptions::default()
            },
        ),
    ] {
        eprintln!("on the {on}");
        let options = StackOptions {
            gpu,
            normalization,
            ..StackOptions::default()
        };
        let mut stacker =
            LiveStacker::open_fits(&paths[0], None, None, None, None, options.clone()).unwrap();
        if retain {
            stacker.retain_frames_for_reintegration(None).unwrap();
        }
        if pipelined {
            let report = stacker
                .push_fits_pipelined(
                    &paths[1..],
                    &seiza_stacking::PipelineOptions {
                        workers: Some(2),
                        ..Default::default()
                    },
                    |_, result| {
                        admit(result.unwrap());
                        Continue::Yes
                    },
                )
                .unwrap();
            assert_eq!(report.integrated, paths.len() - 1);
        } else {
            for path in &paths[1..] {
                admit(stacker.push_fits(path).unwrap());
            }
        }
        check(
            if matches!(normalization, NormalizationMode::LocalBackground { .. }) {
                "LARGE_LOCAL_LIVE"
            } else {
                "LARGE_LIVE"
            },
            &summary(&stacker.snapshot().unwrap().image),
            live_expected,
        );
        // Exercise both one band and repeated buffer reuse, including a
        // shorter final band. Each full band still reaches the GPU's
        // minimum work size. Changing band boundaries changes no arithmetic.
        if !retain {
            continue;
        }
        for band_memory_bytes in [
            BatchStackOptions::default().band_memory_bytes,
            2 * 173 * LARGE_WIDTH * paths.len() * std::mem::size_of::<f32>(),
        ] {
            let reintegrated = stacker
                .reintegrate(
                    &BatchStackOptions {
                        band_memory_bytes,
                        gpu: options.gpu,
                        ..BatchStackOptions::default()
                    },
                    |_, _, _| {},
                )
                .unwrap();
            check(
                if matches!(normalization, NormalizationMode::LocalBackground { .. }) {
                    "LARGE_LOCAL_REINTEGRATED"
                } else {
                    "LARGE_REINTEGRATED"
                },
                &summary(&reintegrated.snapshot.image),
                reintegrated_expected,
            );
        }
    }
}

/// RGGB lights as large as [`a_stack_large_enough_for_the_gpu_keeps_its_output`]'s,
/// which with a GPU present demosaic there (VNG) as well as resample: a
/// colour stack, on the CPU, which recorded the summary, and where the GPU
/// may, within this file's tolerance of the CPU's.
#[test]
fn a_debayered_stack_large_enough_for_the_gpu_keeps_its_output() {
    const SKY: [f32; 3] = [400.0, 300.0, 200.0];
    const COLOR: [f32; 3] = [1.0, 0.8, 0.6];
    let stars = large_stars();
    let directory = tempfile::tempdir().unwrap();
    let bayer = [("BAYERPAT".to_string(), HeaderValue::String("RGGB".into()))];
    let paths = SHIFTS[..6]
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            let data: Vec<f32> = (0..LARGE_WIDTH * LARGE_HEIGHT)
                .map(|index| {
                    let (x, y) = (index % LARGE_WIDTH, index / LARGE_WIDTH);
                    let channel = [[0, 1], [1, 2]][y & 1][x & 1];
                    let light = large_star_light(&stars, (x as f32, y as f32), (dx, dy));
                    SKY[channel] + COLOR[channel] * light + noise(index, frame, 4.0)
                })
                .collect();
            let image = LinearImage::new(LARGE_WIDTH, LARGE_HEIGHT, 1, data).unwrap();
            let path = directory.path().join(format!("large-bayer-{frame}.fits"));
            write_processed_image_fits_f32(&path, &image, &bayer, &[]).unwrap();
            path
        })
        .collect::<Vec<_>>();
    for (on, gpu) in [("CPU", GpuOptions::cpu()), ("GPU", GpuOptions::default())] {
        eprintln!("on the {on}");
        let options = StackOptions {
            gpu,
            ..StackOptions::default()
        };
        let snapshot = fits_stack(&paths, options);
        check("LARGE_BAYER", &summary(&snapshot.image), LARGE_BAYER);
    }
}

const LARGE_WIDTH: usize = 1280;
const LARGE_HEIGHT: usize = 960;

/// Full-size raw lights carry clipping through GPU resampling as well as
/// the stack's mean. Isolated saturated pixels give the mask actual work.
#[test]
fn a_large_stack_keeps_its_clipped_fraction() {
    let stars = large_stars();
    let frames = SHIFTS[..4]
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            let mut data = (0..LARGE_WIDTH * LARGE_HEIGHT)
                .map(|index| {
                    let point = ((index % LARGE_WIDTH) as f32, (index / LARGE_WIDTH) as f32);
                    100.0 + large_star_light(&stars, point, (dx, dy)) + noise(index, frame, 3.0)
                })
                .collect::<Vec<_>>();
            if frame > 0 {
                for y in 410..416 {
                    for x in 610..616 {
                        data[y * LARGE_WIDTH + x] = 65535.0;
                    }
                }
            }
            seiza_stacking::FitsFrame {
                image: LinearImage::new(LARGE_WIDTH, LARGE_HEIGHT, 1, data).unwrap(),
                headers: vec![
                    ("BITPIX".into(), HeaderValue::Integer(16)),
                    ("BZERO".into(), HeaderValue::Float(32768.0)),
                ],
                exposure_seconds: None,
                bayer: None,
                source: None,
                bounds: None,
            }
        })
        .collect::<Vec<_>>();
    for (gpu, track_clipping, interpolation) in [GpuOptions::cpu(), GpuOptions::default()]
        .into_iter()
        .flat_map(|gpu| {
            [true, false].into_iter().flat_map(move |track| {
                [Interpolation::Bilinear, Interpolation::Lanczos3]
                    .map(move |interpolation| (gpu, track, interpolation))
            })
        })
    {
        let mut stacker = LiveStacker::new(
            frames[0].clone(),
            CalibrationMasters::default(),
            StackOptions {
                gpu,
                track_clipping,
                interpolation,
                normalization: NormalizationMode::None,
                rejection: RejectionMode::None,
                ..StackOptions::default()
            },
        )
        .unwrap();
        assert!(stacker.clipped_fraction().is_none());
        for frame in &frames[1..] {
            admit(stacker.push(frame.clone()).unwrap());
        }
        let expected_image = match interpolation {
            Interpolation::Bilinear => &[
                1.2699083e2,
                4.6523573e2,
                3.2818176e4,
                1.0086228e2,
                9.9957077e1,
                1.0004618e2,
                9.9492661e1,
                9.9923531e1,
                9.9848892e1,
                9.9659103e1,
                1.0156442e2,
                1.0046962e2,
                9.9431641e1,
                9.9746162e1,
                9.9746620e1,
                9.9160759e1,
                1.0093234e2,
                9.9841537e1,
                1.0020320e2,
                1.0068449e2,
                9.8760506e1,
                9.9336075e1,
                9.9516434e1,
                9.9196930e1,
                9.9763565e1,
                1.0013419e2,
                9.9217651e1,
                1.0067999e2,
            ],
            Interpolation::Lanczos3 => &[
                1.2707298e2,
                4.8096598e2,
                3.6708711e4,
                1.0121158e2,
                9.9926559e1,
                9.9822037e1,
                9.9507248e1,
                9.9982895e1,
                9.9804291e1,
                9.9401825e1,
                1.0203310e2,
                1.0050082e2,
                9.9730682e1,
                9.9719238e1,
                9.9795380e1,
                9.9071846e1,
                1.0125465e2,
                9.9584869e1,
                1.0002933e2,
                1.0077098e2,
                9.8552315e1,
                9.9121269e1,
                9.9592751e1,
                9.8864761e1,
                9.9307625e1,
                1.0041388e2,
                9.9067223e1,
                1.0073798e2,
            ],
        };
        check(
            "LARGE_CLIPPED_IMAGE",
            &summary(&stacker.snapshot().unwrap().image),
            expected_image,
        );
        if !track_clipping {
            assert!(stacker.clipped_fraction().is_none());
            continue;
        }
        let clipped = stacker.clipped_fraction().unwrap();
        const LARGE_CLIPPED: &[f64] = &[
            2.1972651e-5,
            2.4751522e-3,
            5.0000000e-1,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        check("LARGE_CLIPPED", &summary(&clipped), LARGE_CLIPPED);
    }
}

/// Two hundred stars over a large frame, from a small integer generator.
fn large_stars() -> Vec<(f32, f32, f32)> {
    let mut state = 0x6a09_e667_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 24) as f32
    };
    (0..200)
        .map(|_| {
            (
                8.0 + next() * (LARGE_WIDTH as f32 - 16.0),
                8.0 + next() * (LARGE_HEIGHT as f32 - 16.0),
                400.0 + next() * 20_000.0,
            )
        })
        .collect()
}

/// The light of [`large_stars`] at `(x, y)` of a frame shifted by
/// `(dx, dy)`.
fn large_star_light(stars: &[(f32, f32, f32)], (x, y): (f32, f32), (dx, dy): (f32, f32)) -> f32 {
    stars
        .iter()
        .filter(|star| (star.0 - x + dx).abs() < 8.0 && (star.1 - y + dy).abs() < 8.0)
        .map(|&(star_x, star_y, flux)| {
            let (sx, sy) = (x - dx - star_x, y - dy - star_y);
            flux * (-(sx * sx + sy * sy) / 4.5).exp()
        })
        .sum()
}

/// Lights binned by 2 after calibration and before registration, and the
/// same lights reintegrated at the sensor's full resolution from the binned
/// stack, each frame's transform refined from its binned one.
#[test]
fn a_binned_stack_and_its_full_resolution_reintegration_keep_their_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = SHIFTS
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            let image = mono_field(dx, dy, 0.96 + 0.01 * frame as f32, frame);
            write_raw(&directory, "light", frame, image.data, "LIGHT")
        })
        .collect::<Vec<_>>();
    let options = StackOptions {
        bin_factor: 2,
        ..StackOptions::default()
    };
    let mut stacker = LiveStacker::open_fits(&paths[0], None, None, None, None, options).unwrap();
    for path in &paths[1..] {
        admit(stacker.push_fits(path).unwrap());
    }
    check(
        "BINNED",
        &summary(&stacker.snapshot().unwrap().image),
        BINNED,
    );
    let full = stacker
        .reintegrate_full_resolution(&BatchStackOptions::default(), true, |_, _, _| {})
        .unwrap();
    assert_eq!(full.refined_frames, paths.len() - 1);
    check(
        "FULL_RESOLUTION",
        &summary(&full.result.snapshot.image),
        FULL_RESOLUTION,
    );
}

/// A binned stack normalized by local background, reintegrated at the
/// sensor's full resolution, refined and carried unrefined: its frames'
/// backgrounds are refitted there, leaving out the samples about the
/// reference's stars, which the binned stack measured; and, on an expanded
/// canvas, a binned mosaic's.
#[test]
fn a_binned_local_background_stack_s_full_resolution_reintegration_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = SHIFTS
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            let image = mono_field(dx, dy, 0.96 + 0.01 * frame as f32, frame);
            write_raw(&directory, "light", frame, image.data, "LIGHT")
        })
        .collect::<Vec<_>>();
    let options = StackOptions {
        bin_factor: 2,
        normalization: NormalizationMode::LocalBackground { tile_size: 32 },
        ..StackOptions::default()
    };
    let mut stacker = LiveStacker::open_fits(&paths[0], None, None, None, None, options).unwrap();
    for path in &paths[1..] {
        admit(stacker.push_fits(path).unwrap());
    }
    let mut fingerprint = Vec::new();
    for refine in [true, false] {
        let full = stacker
            .reintegrate_full_resolution(&BatchStackOptions::default(), refine, |_, _, _| {})
            .unwrap();
        fingerprint.extend(summary(&full.result.snapshot.image));
    }
    check(
        "BINNED_LOCAL_FULL_RESOLUTION",
        &fingerprint,
        BINNED_LOCAL_FULL_RESOLUTION,
    );

    let paths = mosaic_panels(&directory);
    let mut options = StackOptions {
        match_mosaic_backgrounds: true,
        bin_factor: 2,
        normalization: NormalizationMode::LocalBackground { tile_size: 32 },
        ..StackOptions::default()
    };
    options.acceptance.minimum_overlap_fraction = 0.1;
    let mut stacker = LiveStacker::with_expanding_reference(
        &paths,
        CalibrationMasters::default(),
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    for path in &paths {
        admit(stacker.push_fits(path).unwrap());
    }
    let full = stacker
        .reintegrate_full_resolution(&BatchStackOptions::default(), false, |_, _, _| {})
        .unwrap();
    check(
        "BINNED_LOCAL_MOSAIC_FULL_RESOLUTION",
        &summary(&full.result.snapshot.image),
        BINNED_LOCAL_MOSAIC_FULL_RESOLUTION,
    );
}

#[rustfmt::skip]
const BINNED_LOCAL_FULL_RESOLUTION: &[f64] = &[
    1.4414686e2, 2.7306228e2, 3.7519778e3, 9.7452560e1, 9.9788567e1, 1.0116461e2, 1.1805238e2,
    1.0540538e2, 9.8174828e1, 1.0054142e2, 1.0223524e2, 1.0344564e2, 1.0478371e2, 9.8446503e1,
    1.0157418e2, 1.0330759e2, 1.0440192e2, 1.0636374e2, 1.0027158e2, 1.0105493e2, 1.0373672e2,
    1.0633815e2, 1.0752350e2, 1.0110510e2, 1.7197789e2, 1.0487878e2, 1.0689590e2, 1.1109012e2,
    1.4414612e2, 2.7307504e2, 3.7541108e3, 9.7452324e1, 9.9788544e1, 1.0116600e2, 1.1811668e2,
    1.0540114e2, 9.8175041e1, 1.0054106e2, 1.0223478e2, 1.0344755e2, 1.0478500e2, 9.8447296e1,
    1.0157500e2, 1.0330846e2, 1.0440166e2, 1.0636487e2, 1.0027297e2, 1.0105253e2, 1.0373627e2,
    1.0634189e2, 1.0752493e2, 1.0110642e2, 1.7202321e2, 1.0488212e2, 1.0689706e2, 1.1106624e2,
];
#[rustfmt::skip]
const BINNED_LOCAL_MOSAIC_FULL_RESOLUTION: &[f64] = &[2.5409825e2, 5.0677233e2, 5.6863345e3, 9.9947464e1, 1.0387017e2, 1.0389507e2, 1.5607712e2, 2.2313878e2, 1.0179488e2, 2.2968225e2, 1.2192131e3, 1.5038718e2, 1.6092621e2, 1.0239674e2, 1.0393419e2, 1.8955486e2, 2.0446634e2, 1.0743649e2, 1.0226611e2, 1.0151509e2, 1.0283305e2, 1.0672820e2, 1.0840572e2, 2.4999733e2, 1.8669138e2, 1.0629727e2, 1.2557672e3, 1.1041686e2];

/// Raw RGGB lights made into one pixel per 2x2 cell, their colours resampled
/// from their photosites' places, and binned no further.
#[test]
fn a_superpixel_stack_keeps_its_output() {
    let options = StackOptions {
        demosaic: Demosaic::Superpixel,
        bin_factor: 2,
        ..StackOptions::default()
    };
    check(
        "SUPERPIXEL",
        &summary(&bayer_stack(options).image),
        SUPERPIXEL,
    );
}

/// Lights binned by 2, drizzled from their sensor pixels back onto the
/// sensor's grid.
#[test]
fn a_binned_stack_s_drizzle_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = SHIFTS
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            let image = mono_field(dx, dy, 0.96 + 0.01 * frame as f32, frame);
            write_raw(&directory, "light", frame, image.data, "LIGHT")
        })
        .collect::<Vec<_>>();
    let options = StackOptions {
        bin_factor: 2,
        ..StackOptions::default()
    };
    let mut stacker = LiveStacker::open_fits(&paths[0], None, None, None, None, options).unwrap();
    for path in &paths[1..] {
        admit(stacker.push_fits(path).unwrap());
    }
    let drizzle = DrizzleOptions {
        scale: 2,
        ..DrizzleOptions::default()
    };
    let (_, drizzled) = stacker
        .reintegrate_drizzled(&BatchStackOptions::default(), &drizzle, |_, _, _| {})
        .unwrap();
    check(
        "BINNED_DRIZZLED",
        &summary(&drizzled.image),
        BINNED_DRIZZLED,
    );
}

/// A mosaic of lights binned by 2, reintegrated at the sensor's full
/// resolution, each frame refit against the canvas the others build there.
#[test]
fn a_binned_mosaic_s_full_resolution_reintegration_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = mosaic_panels(&directory);
    let mut options = StackOptions {
        match_mosaic_backgrounds: true,
        bin_factor: 2,
        ..StackOptions::default()
    };
    options.acceptance.minimum_overlap_fraction = 0.1;
    let mut stacker = LiveStacker::with_expanding_reference(
        &paths,
        CalibrationMasters::default(),
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    for path in &paths {
        admit(stacker.push_fits(path).unwrap());
    }
    let full = stacker
        .reintegrate_full_resolution(&BatchStackOptions::default(), true, |_, _, _| {})
        .unwrap();
    assert!(full.refined_frames > 0);
    check(
        "MOSAIC_FULL_RESOLUTION",
        &summary(&full.result.snapshot.image),
        MOSAIC_FULL_RESOLUTION,
    );
}

/// The last four lights share a pointing between the first two planning
/// regions. Their small dither should not split them from each other.
#[test]
fn a_shifted_pointing_inside_a_planning_region_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = lens_panels(
        &directory,
        (0.02, 0.004),
        5.0,
        4000,
        1,
        (&[0, 300, 600, 140, 143], 1),
        1.0,
    );
    let mut options = StackOptions {
        match_mosaic_backgrounds: true,
        ..StackOptions::default()
    };
    options.acceptance.minimum_overlap_fraction = 0.05;
    options.acceptance.maximum_scale_deviation = 0.1;
    let mut stacker = LiveStacker::with_expanding_reference(
        &paths,
        CalibrationMasters::default(),
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    for path in paths {
        assert!(matches!(
            stacker.push_fits(path).unwrap(),
            FrameDisposition::Accepted(_)
        ));
    }
    let result = stacker
        .reintegrate(&BatchStackOptions::default(), |_, _, _| {})
        .unwrap();
    check(
        "SHIFTED_POINTING",
        &summary(&result.snapshot.image),
        SHIFTED_POINTING,
    );
}
const SHIFTED_POINTING: &[f64] = &[
    1.1534855e2,
    1.3223626e2,
    4.2051313e3,
    9.9016411e1,
    1.0339668e2,
    1.0042381e2,
    1.1878050e2,
    9.6666664e1,
    1.0125627e2,
    1.0009282e2,
    1.0033264e2,
    1.5869685e2,
    1.0408547e2,
    1.0058334e2,
    1.0071716e2,
    1.0518841e2,
    1.0147689e2,
    1.0106042e2,
    9.9479813e1,
    9.8718552e1,
    1.0163335e2,
    1.0115916e2,
    1.0436790e2,
    1.1232695e2,
    1.0174716e2,
    1.0034748e2,
    1.0120596e2,
    9.8499283e1,
];

/// Two panels sharing 8% of their footprints, as panels planned for 10%
/// overlap land, which join at the expanded canvas's suggested minimum
/// overlap and not at 0.10: a change in how planning measures a panel's
/// overlap, or admits a panel by it, moves this canvas.
#[test]
fn a_mosaic_overlapping_just_above_the_expanded_minimum_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = narrow_mosaic_panels(&directory);
    let mut options = StackOptions::default();
    options.acceptance.minimum_overlap_fraction =
        FrameAcceptanceCriteria::EXPANDED_MINIMUM_OVERLAP_FRACTION;
    let mut stacker = LiveStacker::with_expanding_reference(
        &paths,
        CalibrationMasters::default(),
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    for path in &paths {
        admit(stacker.push_fits(path).unwrap());
    }
    let snapshot = stacker.snapshot().unwrap();
    assert!(snapshot.image.height > 2 * NARROW_MOSAIC_STEP);
    check("NARROW_MOSAIC", &summary(&snapshot.image), NARROW_MOSAIC);
}

/// Two overlapping panels on a canvas that grows to hold them both, with
/// frames related by a similarity and by a quadratic warp.
#[test]
fn a_mosaic_keeps_its_output() {
    for (case, expected, model) in [
        ("MOSAIC", MOSAIC, RegistrationModel::Similarity),
        (
            "MOSAIC_QUADRATIC",
            MOSAIC_QUADRATIC,
            RegistrationModel::Quadratic,
        ),
    ] {
        check(case, &summary(&mosaic_stack(model).image), expected);
    }
}

/// The same mosaic with its frames prepared several at once, as many as a
/// small budget affords: how many fit sets only how the work overlaps, never
/// the canvas it builds.
#[test]
fn a_mosaic_prepared_several_frames_at_once_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = mosaic_panels(&directory);
    let mut options = StackOptions::default();
    options.acceptance.minimum_overlap_fraction = 0.1;
    let mut stacker = LiveStacker::with_expanding_reference(
        &paths,
        CalibrationMasters::default(),
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    let report = stacker
        .push_fits_pipelined(
            &paths,
            &seiza_stacking::PipelineOptions::with_budget(1_200_000),
            |_, result| {
                admit(result.unwrap());
                Continue::Yes
            },
        )
        .unwrap();
    assert_eq!(report.integrated, paths.len());
    check(
        "MOSAIC_QUADRATIC",
        &summary(&stacker.snapshot().unwrap().image),
        MOSAIC_QUADRATIC,
    );
}

/// A calibrated lens changes the canvas geometry even with the default
/// similarity model. Exposures following each panel's first frame must keep
/// that nonlinear projection when refining their dithered star positions.
#[test]
fn a_lens_mosaic_with_sibling_exposures_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = projected_lens_panels(&directory);
    let mut options = StackOptions {
        normalization: NormalizationMode::None,
        ..StackOptions::default()
    };
    options.registration.model = RegistrationModel::Similarity;
    options.acceptance.minimum_overlap_fraction = 0.1;
    // The far panel's tangent-plane projection grows by a little over 4%.
    options.acceptance.maximum_scale_deviation = 0.1;
    let mut stacker = LiveStacker::with_expanding_reference(
        &paths,
        CalibrationMasters::default(),
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    let lens = stacker
        .expanded_lens()
        .expect("the panels constrain the lens");
    assert!(lens.focal_length_pixels.is_some());
    // A saved canvas carries no per-file planned registrations. Its
    // continuation must recover the same geometry from the panel metadata.
    // Contexts require one admitted frame, so save just after the anchor.
    let context_path = directory.path().join("lens-mosaic.seiza-stack");
    let mut planned = Vec::new();
    for (index, path) in paths.iter().enumerate() {
        let FrameDisposition::Accepted(diagnostics) = stacker.push_fits(path).unwrap() else {
            panic!("lens mosaic frame {index} was not accepted");
        };
        let order = diagnostics.mapping.warp().map(|warp| warp.order());
        if index % 2 == 1 {
            assert!(diagnostics.registration_rms_pixels < 0.3, "{diagnostics:?}");
        }
        if index >= 2 {
            assert!(order.is_some_and(|order| order >= 2), "{diagnostics:?}");
        }
        planned.push(diagnostics);
        if index == 0 {
            stacker.save_context(&context_path).unwrap();
        }
    }
    let mut continued = LiveStacker::open_context(&context_path).unwrap();
    let mut snapshot = stacker.snapshot().unwrap();
    let mut maximum_mapping_difference = 0.0_f64;
    for (index, (path, expected)) in paths.iter().zip(&planned).enumerate().skip(1) {
        let FrameDisposition::Accepted(actual) = continued.push_fits(path).unwrap() else {
            panic!("continued lens mosaic frame {index} was not accepted");
        };
        let actual_warp = actual.mapping.warp().expect("the lens needs a warp");
        assert!(actual.registration_rms_pixels < 0.3, "{actual:?}");
        if index >= 2 {
            assert!(actual_warp.order() >= 2, "{actual:?}");
        }
        let expected_warp = expected.mapping.warp().unwrap();
        for y in [50.0, 200.0, 350.0] {
            for x in [50.0, 300.0, 550.0] {
                let (cx, cy) = expected.transform.apply(x, y);
                let (ex, ey) = expected_warp.apply(cx, cy);
                let (ax, ay) = actual_warp.apply(cx, cy);
                maximum_mapping_difference =
                    maximum_mapping_difference.max((ex - ax).hypot(ey - ay));
            }
        }
    }
    let restored = continued.snapshot().unwrap();
    assert_eq!(restored.accepted_frames, snapshot.accepted_frames);
    assert_eq!(
        (restored.image.width, restored.image.height),
        (snapshot.image.width, snapshot.image.height)
    );
    let (mut difference_power, mut signal_power) = (0.0_f64, 0.0_f64);
    let (mut planned_coverage, mut common_coverage) = (0, 0);
    for (&expected, &actual) in snapshot.image.data.iter().zip(&restored.image.data) {
        planned_coverage += usize::from(expected.is_finite());
        if expected.is_finite() && actual.is_finite() {
            common_coverage += 1;
            difference_power += f64::from(expected - actual).powi(2);
            signal_power += (f64::from(expected) - 100.0).powi(2);
        }
    }
    let relative_signal_rms = (difference_power / signal_power).sqrt();
    // Continuation refits later panels' first exposures too, whereas
    // planning places those by the camera poses. Require a tenth-pixel
    // agreement and less than 1% RMS difference in the stars above sky.
    assert!(
        maximum_mapping_difference < 0.1,
        "{maximum_mapping_difference}"
    );
    assert!(relative_signal_rms < 0.01, "{relative_signal_rms}");
    assert!(common_coverage as f64 >= planned_coverage as f64 * 0.995);
    // The projected footprint is not rectangular; include its uncovered
    // pixels as zero so their extent also participates in the fingerprint.
    for sample in &mut snapshot.image.data {
        if !sample.is_finite() {
            *sample = 0.0;
        }
    }
    let mut fingerprint = summary(&snapshot.image);
    fingerprint.extend([
        f64::from(snapshot.accepted_frames),
        snapshot.image.width as f64,
        snapshot.image.height as f64,
    ]);
    check("LENS_MOSAIC_SIBLINGS", &fingerprint, LENS_MOSAIC_SIBLINGS);
}

/// A globally ranked background reference must not leave a dimmer mosaic
/// panel without local samples. Its cloudier final exposure has a different
/// gradient from the twenty better exposures covering that same sky.
#[test]
fn a_mosaic_background_reference_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = uneven_mosaic_panels(&directory);
    let mut options = StackOptions {
        match_mosaic_backgrounds: true,
        normalization: NormalizationMode::LocalBackground { tile_size: 32 },
        rejection: RejectionMode::None,
        ..StackOptions::default()
    };
    options.acceptance.minimum_overlap_fraction = 0.1;
    let mut stacker = LiveStacker::with_expanding_reference(
        &paths,
        CalibrationMasters::default(),
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    stacker
        .retain_frames_for_reintegration(Some(directory.path()))
        .unwrap();
    for (index, path) in paths.iter().enumerate() {
        let FrameDisposition::Accepted(diagnostics) = stacker.push_fits(path).unwrap() else {
            panic!("background mosaic frame {index} was not accepted");
        };
        if index < 21 {
            assert!(diagnostics.normalization_mean_gain < 1.2, "{diagnostics:?}");
        } else {
            assert!(diagnostics.normalization_mean_gain > 1.6, "{diagnostics:?}");
        }
    }
    let options = BatchStackOptions {
        rejection: seiza_stacking::MasterRejectionOptions {
            low_sigma: 100.0,
            high_sigma: 100.0,
        },
        ..BatchStackOptions::default()
    };
    let result = stacker.reintegrate(&options, |_, _, _| {}).unwrap();
    assert_eq!(result.snapshot.accepted_frames, 43);
    check(
        "MOSAIC_BACKGROUND_REFERENCE",
        &summary(&result.snapshot.image),
        MOSAIC_BACKGROUND_REFERENCE,
    );
}

/// Two panels shot on nights whose skies sloped opposite ways across the
/// sensor, six dithered frames each. Normalization gives each frame a gain
/// and a level, which cannot make the panels agree across their overlap; the
/// reintegration fits each panel a plane through it, so the stack does not
/// step where coverage changes.
#[test]
fn a_mosaic_of_differing_night_gradients_reintegrates_level() {
    let directory = tempfile::tempdir().unwrap();
    let originals = mosaic_panels(&directory);
    let (width, height) = MOSAIC_PANEL;
    let step = width * 7 / 10;
    let panels = [0, 2].map(|index| {
        seiza_image_io::read_astronomy(&originals[index])
            .unwrap()
            .image
            .into_physical_f32()
    });
    let reintegrated = |gradients: bool| {
        let paths = (0..12)
            .map(|frame| {
                let panel = frame / 6;
                let data = panels[panel]
                    .iter()
                    .enumerate()
                    .map(|(index, &sample)| {
                        let (x, y) = ((index % width) as f32, (index / width) as f32);
                        let night = match (gradients, panel) {
                            (false, _) => 0.0,
                            (true, 0) => 0.15 * x,
                            (true, _) => 12.0 - 0.15 * x + 0.1 * y,
                        };
                        sample + night + noise(index, 100 + frame, 3.0)
                    })
                    .collect::<Vec<_>>();
                let path = directory
                    .path()
                    .join(format!("night-{gradients}-{frame}.fits"));
                let image = LinearImage::new(width, height, 1, data).unwrap();
                write_processed_image_fits_f32(&path, &image, &[], &[]).unwrap();
                path
            })
            .collect::<Vec<_>>();
        let mut options = StackOptions {
            match_mosaic_backgrounds: true,
            ..StackOptions::default()
        };
        options.acceptance.minimum_overlap_fraction = 0.1;
        let mut stacker = LiveStacker::with_expanding_reference(
            &paths,
            CalibrationMasters::default(),
            options,
            usize::MAX,
            |_, _, _, _| Continue::Yes,
        )
        .unwrap();
        assert!(
            stacker
                .expansion_planning_notes()
                .iter()
                .any(|note| note.contains("background matching is enabled"))
        );
        for path in &paths {
            admit(stacker.push_fits(path).unwrap());
        }
        stacker
            .reintegrate(&BatchStackOptions::default(), |_, _, _| {})
            .unwrap()
            .snapshot
    };
    let level = reintegrated(false);
    let sloped = reintegrated(true);
    let (canvas, rows) = (level.image.width, level.image.height);
    assert_eq!((canvas, rows), (sloped.image.width, sloped.image.height));
    // What the nights' skies left in each column: the median down its rows
    // of the stack less the stack of level skies, whose stars and noise are
    // the same.
    let left = (0..canvas)
        .map(|x| {
            let mut column = (8..rows - 8)
                .map(|y| sloped.image.data[y * canvas + x] - level.image.data[y * canvas + x])
                .filter(|value| value.is_finite())
                .collect::<Vec<_>>();
            column.sort_by(f32::total_cmp);
            column.get(column.len() / 2).copied().unwrap_or(f32::NAN)
        })
        .collect::<Vec<_>>();
    let median = |from: usize| {
        let mut columns = left[from..from + 6].to_vec();
        columns.sort_by(f32::total_cmp);
        (columns[2] + columns[3]) / 2.0
    };
    // The panels' coverage changes where the second starts, `step` along,
    // and where the first ends. Unmatched, the stack steps by 4.1 ADU at the
    // first; matched, by 0.1 and 0.5. Matched by a mean of each cell's
    // differences rather than their median, with a sliver of a panel's edge
    // counted as a cell, it dipped by 10 ADU over the first panel's last
    // columns.
    let first = (0..canvas)
        .position(|x| level.coverage[rows / 2 * canvas + x] > 0)
        .unwrap();
    for x in [first + step, first + width] {
        let stepped = median(x) - median(x - 6);
        assert!(
            stepped.abs() < 0.8,
            "column {x}: the stack steps by {stepped} ADU where coverage changes"
        );
    }
    check(
        "MOSAIC_NIGHT_GRADIENTS",
        &summary(&sloped.image),
        MOSAIC_NIGHT_GRADIENTS,
    );
}

#[rustfmt::skip]
const MOSAIC_NIGHT_GRADIENTS: &[f64] = &[2.5020991e2, 4.5665152e2, 5.8952295e3, 1.0974185e2, 1.1657433e2, 1.2162744e2, 2.8974487e2, 1.2622636e2, 1.1200473e2, 1.7388257e2, 2.0929133e3, 1.4441678e2, 1.2711516e2, 1.1303487e2, 1.2108554e2, 3.4780777e2, 2.7370865e2, 1.2675789e2, 1.1130523e2, 1.2061230e2, 1.2566246e2, 1.2707021e2, 1.4993584e2, 6.3018176e2, 1.3953711e2, 1.4100346e2, 4.0761230e2, 2.2946039e2];

/// Two interleaved mosaic panels whose every exposure has its own sky
/// gradient, as light pollution moves through a night. The live pass must
/// let those gradients average away rather than copy the skies of the
/// canvas's first frames into the stack.
#[test]
fn a_mosaic_with_changing_gradients_keeps_its_live_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = changing_gradient_panels(&directory);
    let mut options = StackOptions {
        normalization: NormalizationMode::LocalBackground { tile_size: 32 },
        rejection: RejectionMode::None,
        ..StackOptions::default()
    };
    options.acceptance.minimum_overlap_fraction = 0.1;
    let mut stacker = LiveStacker::with_expanding_reference(
        &paths,
        CalibrationMasters::default(),
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    for (index, path) in paths.iter().enumerate() {
        assert!(
            matches!(
                stacker.push_fits(path).unwrap(),
                FrameDisposition::Accepted(_)
            ),
            "changing-gradient frame {index} was not accepted"
        );
    }
    check(
        "MOSAIC_CHANGING_GRADIENTS",
        &summary(&stacker.snapshot().unwrap().image),
        MOSAIC_CHANGING_GRADIENTS,
    );
}

/// Four panels in a square through a telephoto lens with mild distortion,
/// its stars as faint as a short exposure's. The distortion takes less than a
/// fifth off the residual the panels' similarities leave, which star
/// centroids keep near 0.3 px: real, and enough to soften a mosaic's corners.
#[test]
fn a_mildly_distorted_lens_mosaic_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = lens_panels(
        &directory,
        (0.003, 0.0),
        40.0,
        8000,
        1,
        (&[0, 300], 2),
        20.0,
    );
    let mut options = StackOptions {
        normalization: NormalizationMode::None,
        ..StackOptions::default()
    };
    options.acceptance.minimum_overlap_fraction = 0.1;
    let mut stacker = LiveStacker::with_expanding_reference(
        &paths,
        CalibrationMasters::default(),
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    let lens = stacker.expanded_lens().is_some();
    for (index, path) in paths.iter().enumerate() {
        assert!(
            matches!(
                stacker.push_fits(path).unwrap(),
                FrameDisposition::Accepted(_)
            ),
            "mild lens mosaic frame {index} was not accepted"
        );
    }
    let mut snapshot = stacker.snapshot().unwrap();
    for sample in &mut snapshot.image.data {
        if !sample.is_finite() {
            *sample = 0.0;
        }
    }
    let mut fingerprint = summary(&snapshot.image);
    fingerprint.extend([
        f64::from(u8::from(lens)),
        f64::from(snapshot.accepted_frames),
        snapshot.image.width as f64,
        snapshot.image.height as f64,
    ]);
    check("MILD_LENS_MOSAIC", &fingerprint, MILD_LENS_MOSAIC);
}

/// Dithered Bayer frames whose bright stars clip at the level their
/// headers declare: the stack's map of where its frames clipped, carried
/// through the demosaic and registration as each frame was.
#[test]
fn a_clipped_bayer_stack_keeps_its_clipped_map() {
    let directory = tempfile::tempdir().unwrap();
    let bayer = [("BAYERPAT".to_string(), HeaderValue::String("RGGB".into()))];
    let saturate = [WriteHeaderCard::new("SATURATE", HeaderValue::Float(3000.0))];
    let paths = SHIFTS[..6]
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            let mut image = bayer_field(dx, dy, frame);
            for value in &mut image.data {
                *value = value.min(3000.0);
            }
            let path = directory.path().join(format!("clipped-{frame}.fits"));
            write_processed_image_fits_f32(&path, &image, &bayer, &saturate).unwrap();
            path
        })
        .collect::<Vec<_>>();
    let mut stacker =
        LiveStacker::open_fits(&paths[0], None, None, None, None, StackOptions::default()).unwrap();
    for path in &paths[1..] {
        admit(stacker.push_fits(path).unwrap());
    }
    let map = stacker.clipped_fraction().expect("the bright stars clip");
    let mut fingerprint = summary(&map);
    fingerprint.extend([
        map.data.iter().map(|&value| f64::from(value)).sum::<f64>(),
        map.data.iter().filter(|&&value| value >= 0.5).count() as f64,
    ]);
    check("CLIPPED_BAYER_MAP", &fingerprint, CLIPPED_BAYER_MAP);
}

/// The same broad nebular emission is present in both images, while the
/// sky gradient differs. Local offsets must compare corresponding samples
/// so the nebula itself does not become a background correction.
#[test]
fn a_shared_nebula_local_background_keeps_its_output() {
    let mut reference = Vec::new();
    let mut source = Vec::new();
    for index in 0..WIDTH * HEIGHT {
        let (x, y) = ((index % WIDTH) as f32, (index / WIDTH) as f32);
        let filament = (-(x - 70.0 - 0.35 * y).powi(2) / 800.0).exp();
        let cloud = (-((x - 135.0).powi(2) / 3000.0 + (y - 50.0).powi(2) / 1900.0)).exp();
        let nebula = 350.0 * filament + 180.0 * cloud + 60.0 * (x * 0.04).sin() * (y * 0.05).sin();
        let signal = 100.0 + nebula + noise(index, 0, 0.4);
        reference.push(signal);
        source.push(0.8 * signal + 40.0 + 0.18 * x - 0.13 * y + 0.0015 * x * y);
    }
    let reference = LinearImage::new(WIDTH, HEIGHT, 1, reference).unwrap();
    let mut source = LinearImage::new(WIDTH, HEIGHT, 1, source).unwrap();
    let map = seiza_stacking::NormalizationMap::estimate(
        &reference,
        &source,
        NormalizationMode::LocalBackground { tile_size: 32 },
    )
    .unwrap();
    map.apply(&mut source).unwrap();
    let mut fingerprint = vec![f64::from(map.mean_gain()), f64::from(map.mean_offset())];
    fingerprint.extend(summary(&source));
    check(
        "SHARED_NEBULA_BACKGROUND",
        &fingerprint,
        SHARED_NEBULA_BACKGROUND,
    );
}

/// Local background normalization through a night whose seeing worsens
/// frame by frame, from Gaussian sigma 1.5 to 2.9 px, with one frame dimmed
/// a fifth by haze and a faint nebula over part of the field: each frame's
/// photometric gain, and the stack. The other local background cases keep
/// one seeing, where any aperture loses the same share of every frame's
/// stars.
#[test]
fn a_local_background_stack_through_changing_seeing_keeps_its_output() {
    let (width, height) = (384_usize, 320_usize);
    let mut state = 0x1b87_3593_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 24) as f32
    };
    let stars = (0..120)
        .map(|_| {
            (
                8.0 + next() * (width as f32 - 16.0),
                8.0 + next() * (height as f32 - 16.0),
                3_000.0 + next() * 60_000.0,
            )
        })
        .collect::<Vec<_>>();
    let field = |frame: usize| {
        let (dx, dy) = SHIFTS[frame];
        let sigma = 1.5 + 0.2 * frame as f32;
        let transparency = if frame == 5 { 0.8 } else { 1.0 };
        let norm = 1.0 / (2.0 * std::f32::consts::PI * sigma * sigma);
        let reach = 6.0 * sigma;
        let data = (0..width * height)
            .map(|index| {
                let (x, y) = ((index % width) as f32, (index / width) as f32);
                let sky = 150.0 + 0.04 * x + 0.02 * y;
                let (nx, ny) = (x - dx - 260.0, y - dy - 110.0);
                let nebula = 60.0 * (-(nx * nx / 5000.0 + ny * ny / 2500.0)).exp();
                let light = stars
                    .iter()
                    .filter(|star| {
                        (star.0 - x + dx).abs() < reach && (star.1 - y + dy).abs() < reach
                    })
                    .map(|&(star_x, star_y, flux)| {
                        let (sx, sy) = (x - dx - star_x, y - dy - star_y);
                        flux * norm * (-(sx * sx + sy * sy) / (2.0 * sigma * sigma)).exp()
                    })
                    .sum::<f32>();
                transparency * (sky + nebula + light) + noise(index, frame, 3.0)
            })
            .collect();
        LinearImage::new(width, height, 1, data).unwrap()
    };
    let options = StackOptions {
        normalization: NormalizationMode::LocalBackground { tile_size: 32 },
        ..StackOptions::default()
    };
    let mut stacker = LiveStacker::from_linear(field(0), options).unwrap();
    let mut fingerprint = Vec::new();
    for frame in 1..SHIFTS.len() {
        match stacker.push_linear(field(frame)).unwrap() {
            FrameDisposition::Accepted(diagnostics) => {
                fingerprint.push(f64::from(diagnostics.normalization_mean_gain));
            }
            rejected => panic!("{rejected:?}"),
        }
    }
    let snapshot = stacker.snapshot().unwrap();
    fingerprint.extend(summary(&snapshot.image));
    check(
        "CHANGING_SEEING_LOCAL_BACKGROUND",
        &fingerprint,
        CHANGING_SEEING_LOCAL_BACKGROUND,
    );
}

#[rustfmt::skip]
const CHANGING_SEEING_LOCAL_BACKGROUND: &[f64] = &[9.9848181e-1, 9.9669850e-1, 9.9633014e-1, 9.9546820e-1, 1.2476363e0, 9.9638361e-1, 1.0036489e0, 1.9885208e2, 2.5219169e2, 3.0467905e3, 3.6567526e2, 2.9526892e2, 1.5920171e2, 1.6243500e2, 1.6504495e2, 1.5242346e2, 1.5586888e2, 1.7823405e2, 8.1140045e2, 1.7101727e2, 3.7726050e2, 1.5776761e2, 6.4243530e2, 6.1298846e2, 1.6983723e2, 1.5521349e2, 1.5883005e2, 1.6280843e2, 1.6544638e2, 1.6922450e2, 1.5682739e2, 1.6113126e2, 1.6400879e2, 1.6558143e3, 1.7125505e2];

fn mosaic_stack(model: RegistrationModel) -> StackSnapshot {
    let directory = tempfile::tempdir().unwrap();
    let paths = mosaic_panels(&directory);
    let mut options = StackOptions::default();
    options.registration.model = model;
    options.acceptance.minimum_overlap_fraction = 0.1;
    let mut stacker = LiveStacker::with_expanding_reference(
        &paths,
        CalibrationMasters::default(),
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    for path in &paths {
        admit(stacker.push_fits(path).unwrap());
    }
    let snapshot = stacker.snapshot().unwrap();
    assert!(snapshot.image.width > MOSAIC_PANEL.0);
    snapshot
}

/// Raw lights on a faint sky, calibrated by a dark master and by a flat
/// master that a bias master calibrated, then resampled with Lanczos-3: the
/// path PSF Guard's banded stacks took before #295.
#[test]
fn calibrated_faint_lights_and_a_bias_calibrated_flat_keep_their_output() {
    calibrated_faint_lights(false, false);
}

#[test]
fn calibrated_faint_lights_and_a_dark_calibrated_flat_keep_their_output() {
    calibrated_faint_lights(true, false);
}

#[test]
fn different_gain_dark_calibrated_flats_keep_the_same_pixel_output() {
    calibrated_faint_lights(true, true);
}

fn calibrated_faint_lights(dark_flat: bool, different_gain: bool) {
    let directory = tempfile::tempdir().unwrap();
    // A fixed pattern the dark carries and subtracts.
    let pattern = |index: usize| 2.0 * (index.wrapping_mul(2_654_435_761) % 7) as f32;
    let raw = |stem: &str, kind: &str, seed: usize, sample: &dyn Fn(usize) -> f32| {
        (0..7)
            .map(|frame| {
                let data = (0..WIDTH * HEIGHT)
                    .map(|index| sample(index) + noise(index, seed + frame, 6.0))
                    .collect();
                write_raw(&directory, stem, frame, data, kind)
            })
            .collect::<Vec<_>>()
    };
    let bias = raw("bias", "BIAS", 100, &|_| 300.0);
    let darks = raw("dark", "DARK", 200, &|index| 325.0 + pattern(index));
    let flats = raw("flat", "FLAT", 300, &|index| {
        300.0 + 20_000.0 * vignetting(index)
    });
    let bias = build_master_from_fits(&bias, MasterFrameKind::Bias, &MasterBuildOptions::default())
        .unwrap();
    let mut flat = build_master_from_fits(
        &flats,
        MasterFrameKind::Flat,
        &MasterBuildOptions {
            bias: (!dark_flat).then(|| bias.image.clone()),
            dark: dark_flat.then_some(seiza_stacking::MasterDark {
                image: bias.image,
                exposure_seconds: Some(60.0),
                bias_subtracted: false,
                bayer: None,
            }),
            ..MasterBuildOptions::default()
        },
    )
    .unwrap();
    check(
        "FLAT_MASTER_BIASED",
        &summary(&flat.image),
        FLAT_MASTER_BIASED,
    );
    let dark = build_master_from_fits(
        &darks,
        MasterFrameKind::Dark,
        &MasterBuildOptions::default(),
    )
    .unwrap();
    let (dark_path, flat_path) = (
        directory.path().join("master-dark.fits"),
        directory.path().join("master-flat.fits"),
    );
    if different_gain {
        flat.reference_headers
            .push(("GAIN".into(), HeaderValue::Integer(0)));
        flat.reference_headers
            .push(("OFFSET".into(), HeaderValue::Integer(10)));
    }
    write_master_fits_f32(&dark_path, &dark).unwrap();
    write_master_fits_f32(&flat_path, &flat).unwrap();
    let lights = (0..SHIFTS.len())
        .map(|frame| {
            let sky = faint_field(frame);
            let data = sky
                .data
                .iter()
                .enumerate()
                .map(|(index, &value)| 325.0 + pattern(index) + vignetting(index) * value)
                .collect();
            let path = write_raw(&directory, "light", frame, data, "LIGHT");
            if different_gain {
                let frame = seiza_stacking::FitsFrame::open(&path).unwrap();
                write_processed_image_fits_f32(
                    &path,
                    &frame.image,
                    &frame.headers,
                    &[
                        WriteHeaderCard::new("GAIN", HeaderValue::Integer(100)),
                        WriteHeaderCard::new("OFFSET", HeaderValue::Integer(50)),
                    ],
                )
                .unwrap();
            }
            path
        })
        .collect::<Vec<_>>();
    let options = StackOptions {
        interpolation: Interpolation::Lanczos3,
        match_tolerances: seiza_calibration::MatchTolerances {
            allow_flat_gain_offset_mismatch: different_gain,
            ..Default::default()
        },
        ..StackOptions::default()
    };
    let mut stacker = LiveStacker::open_fits(
        &lights[0],
        None,
        Some(&dark_path),
        Some(&flat_path),
        None,
        options,
    )
    .unwrap();
    for path in &lights[1..] {
        admit(stacker.push_fits(path).unwrap());
    }
    let snapshot = stacker.snapshot().unwrap();
    check(
        "CALIBRATED_LANCZOS",
        &summary(&snapshot.image),
        CALIBRATED_LANCZOS,
    );
}

#[test]
fn a_bias_master_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = (0..7)
        .map(|frame| {
            let data = (0..WIDTH * HEIGHT)
                .map(|index| 300.0 + 0.001 * (index / WIDTH) as f32 + noise(index, frame, 5.0))
                .collect::<Vec<_>>();
            write_raw(&directory, "bias", frame, data, "BIAS")
        })
        .collect::<Vec<_>>();
    let master = build_master_from_fits(
        &paths,
        MasterFrameKind::Bias,
        &MasterBuildOptions::default(),
    )
    .unwrap();
    check("BIAS_MASTER", &summary(&master.image), BIAS_MASTER);
}

/// Sub-pixel dithers, including one large enough to uncover an edge.
const SHIFTS: [(f32, f32); 8] = [
    (0.0, 0.0),
    (2.3, -1.6),
    (-3.1, 2.7),
    (4.6, 1.2),
    (-1.8, -3.9),
    (0.7, 4.4),
    (-4.2, -0.5),
    (3.4, 3.1),
];

/// The file coordinator's corrected flat (#406): flats measured on either
/// side of a dust change, and the measured change map applied to the master
/// from the far side. Its corrected masters are cached under OUTPUT_VERSION.
#[test]
fn a_file_prepared_corrected_flat_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let library = directory.path().join("library");
    std::fs::create_dir(&library).unwrap();
    let (width, height) = (240, 160);
    let response = |dust: bool, rotated: bool| {
        (0..width * height)
            .map(|i| {
                let (x, y) = ((i % width) as f32, (i / width) as f32);
                let dimple = |cx: f32, cy: f32, depth: f32| {
                    let distance = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
                    1.0 - depth * ((14.0 - distance) / 2.0).clamp(0.0, 1.0)
                };
                let mut v = 1.0
                    - 0.3 * ((x - 120.0).powi(2) + (y - 80.0).powi(2))
                        / (120.0f32.powi(2) + 80.0f32.powi(2));
                if dust {
                    v *= dimple(60.0, 90.0, 0.03);
                }
                if rotated {
                    v *= dimple(170.0, 40.0, 0.04);
                }
                v
            })
            .collect::<Vec<f32>>()
    };
    let write = |path: PathBuf, kind: &str, filter: &str, angle: f64, day: u8, dust: bool| {
        let data = response(dust, angle == 90.0)
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                let noise = ((i * 17 + i / 240 * 13) % 101) as f32 / 100.0 - 0.5;
                match kind {
                    "BIAS" => 500.0 + noise * 2.0,
                    "FLAT" => 500.0 + 20000.0 * v + noise * 3.0,
                    _ => 500.0 + 1000.0 * v + noise * 2.0,
                }
            })
            .collect::<Vec<_>>();
        let cards = [
            ("IMAGETYP", HeaderValue::String(kind.into())),
            ("FILTER", HeaderValue::String(filter.into())),
            ("ROTATANG", HeaderValue::Float(angle)),
            ("INSTRUME", HeaderValue::String("TestCam".into())),
            ("GAIN", HeaderValue::Integer(100)),
            ("OFFSET", HeaderValue::Integer(50)),
            ("XBINNING", HeaderValue::Integer(1)),
            ("YBINNING", HeaderValue::Integer(1)),
            (
                "EXPTIME",
                HeaderValue::Float(if kind == "BIAS" { 0.01 } else { 30.0 }),
            ),
            (
                "DATE-OBS",
                HeaderValue::String(format!("2026-10-{day}T20:00:00Z")),
            ),
            ("OBJECT", HeaderValue::String("M42".into())),
        ]
        .map(|(key, value)| WriteHeaderCard::new(key, value));
        let image = LinearImage::new(width, height, 1, data).unwrap();
        write_processed_image_fits_f32(&path, &image, &[], &cards).unwrap();
        path
    };
    for i in 0..3 {
        write(
            library.join(format!("bias-{i}.fits")),
            "BIAS",
            "Ha",
            0.0,
            20,
            false,
        );
    }
    let sets = [
        ("Ha", 0.0, 20, false),
        ("OIII", 0.0, 20, false),
        ("Ha", 0.0, 26, true),
        ("OIII", 0.0, 26, true),
        ("Ha", 90.0, 26, true),
    ];
    for (set, (filter, angle, day, dust)) in sets.into_iter().enumerate() {
        for i in 0..3 {
            let path = library.join(format!("flat-{set}-{i}.fits"));
            write(path, "FLAT", filter, angle, day, dust);
        }
    }
    let lights = (0..5)
        .map(|i| {
            let path = directory.path().join(format!("sky-{i}.fits"));
            write(path, "LIGHT", "Ha", 90.0, 19, false)
        })
        .collect();
    let mut files = FileCalibration::new(lights, directory.path().join("cache"));
    files.library = Some(library);
    let review = files.analyze(CancelSignal::new(|| false), |_| {}).unwrap();
    assert_eq!(review.flat_work.corrections.len(), 1);
    let prepared = files
        .prepare(&review.review_key, CancelSignal::new(|| false), |_| {})
        .unwrap();
    let flat = FitsFrame::open(prepared.file_sessions[0].flat.as_ref().unwrap()).unwrap();
    check(
        "FILE_CORRECTED_FLAT",
        &summary(&flat.image),
        FILE_CORRECTED_FLAT,
    );
}

/// The file coordinator's flat-only session (#406): the pedestal fitted from
/// its lights, written as a constant bias master, and the flat it calibrates.
#[test]
fn a_file_prepared_pedestal_and_its_flat_keep_their_output() {
    let directory = tempfile::tempdir().unwrap();
    let library = directory.path().join("library");
    std::fs::create_dir(&library).unwrap();
    let (width, height) = (512, 512);
    let response = (0..width * height)
        .map(|i| {
            let x = (i % width) as f32 - 256.0;
            let y = (i / width) as f32 - 256.0;
            1.0 - 0.35 * (x * x + y * y) / (2.0 * 256.0 * 256.0)
        })
        .collect::<Vec<f32>>();
    let write = |path: PathBuf, kind: &str, data: Vec<f32>| {
        let cards = [
            ("IMAGETYP", HeaderValue::String(kind.into())),
            ("INSTRUME", HeaderValue::String("TestCam".into())),
            ("GAIN", HeaderValue::Integer(100)),
            ("OFFSET", HeaderValue::Integer(50)),
            ("XBINNING", HeaderValue::Integer(1)),
            ("YBINNING", HeaderValue::Integer(1)),
            ("EXPTIME", HeaderValue::Float(30.0)),
            (
                "DATE-OBS",
                HeaderValue::String("2026-10-20T20:00:00Z".into()),
            ),
        ]
        .map(|(key, value)| WriteHeaderCard::new(key, value));
        let image = LinearImage::new(width, height, 1, data).unwrap();
        write_processed_image_fits_f32(&path, &image, &[], &cards).unwrap();
        path
    };
    for i in 0..2 {
        let data = response.iter().map(|r| r * 20000.0).collect();
        write(library.join(format!("flat-{i}.fits")), "FLAT", data);
    }
    let lights = (0..2)
        .map(|i| {
            let data = response.iter().map(|r| r * 900.0 + 500.0).collect();
            write(
                directory.path().join(format!("light-{i}.fits")),
                "LIGHT",
                data,
            )
        })
        .collect();
    let mut files = FileCalibration::new(lights, directory.path().join("cache"));
    files.library = Some(library);
    let review = files.analyze(CancelSignal::new(|| false), |_| {}).unwrap();
    let prepared = files
        .prepare(&review.review_key, CancelSignal::new(|| false), |_| {})
        .unwrap();
    let session = &prepared.file_sessions[0];
    let bias = FitsFrame::open(session.bias.as_ref().unwrap()).unwrap();
    let flat = FitsFrame::open(session.flat.as_ref().unwrap()).unwrap();
    let mut values = summary(&bias.image);
    values.extend(summary(&flat.image));
    check("FILE_PEDESTAL_AND_FLAT", &values, FILE_PEDESTAL_AND_FLAT);
}

const FILE_CORRECTED_FLAT: &[f64] = &[
    9.8896090e-1,
    9.9174969e-1,
    1.0994818e0,
    8.6298949e-1,
    9.9167120e-1,
    1.0345374e0,
    9.9164367e-1,
    8.6299002e-1,
    9.1174918e-1,
    1.0403754e0,
    1.0832415e0,
    9.9873310e-1,
    9.1174960e-1,
    9.2797613e-1,
    1.0566025e0,
    1.0994685e0,
    1.0566303e0,
    9.2797667e-1,
    9.1172606e-1,
    1.0403522e0,
    1.0832739e0,
    1.0403801e0,
    9.1172653e-1,
    8.6299890e-1,
    9.9162489e-1,
    1.0345467e0,
    9.9165303e-1,
    8.6299938e-1,
];
const FILE_PEDESTAL_AND_FLAT: &[f64] = &[
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    4.7951474e2,
    9.9409221e-1,
    9.9755448e-1,
    1.1253883e0,
    7.7919948e-1,
    9.0902025e-1,
    9.5229387e-1,
    9.0902025e-1,
    7.7919948e-1,
    9.0902025e-1,
    1.0388410e0,
    1.0821147e0,
    1.0388410e0,
    9.0902025e-1,
    9.5229387e-1,
    1.0821147e0,
    1.1253883e0,
    1.0821147e0,
    9.5229387e-1,
    9.0902025e-1,
    1.0388410e0,
    1.0821147e0,
    1.0388410e0,
    9.0902025e-1,
    7.7919948e-1,
    9.0902025e-1,
    9.5229387e-1,
    9.0902025e-1,
    7.7919948e-1,
];

fn mono_stack(options: StackOptions) -> Vec<f64> {
    mono_stack_read(options, |image| image)
}

fn mono_stack_read(
    options: StackOptions,
    mut read: impl FnMut(LinearImage) -> LinearImage,
) -> Vec<f64> {
    let gain = |frame: usize| 0.96 + 0.01 * frame as f32;
    let mut stacker =
        LiveStacker::from_linear(read(mono_field(0.0, 0.0, gain(0), 0)), options).unwrap();
    for (frame, &(dx, dy)) in SHIFTS.iter().enumerate().skip(1) {
        let mut image = mono_field(dx, dy, gain(frame), frame);
        // A satellite trail in one frame, which rejection removes.
        if frame == 4 {
            for x in 0..WIDTH {
                let y = 20 + x * 3 / 5;
                image.data[y * WIDTH + x] += 3_000.0;
            }
        }
        admit(stacker.push_linear(read(image)).unwrap());
    }
    let snapshot = stacker.snapshot().unwrap();
    let report =
        seiza_stacking::stack_report(&snapshot, Some(&stacker.report_context()), None).unwrap();
    assert_eq!(report.accepted_frames, snapshot.accepted_frames);

    assert_eq!(snapshot.accepted_frames, SHIFTS.len() as u32);
    summary(&snapshot.image)
}

fn admit(disposition: FrameDisposition) {
    assert!(
        matches!(disposition, FrameDisposition::Accepted(_)),
        "{disposition:?}"
    );
}

/// Forty stars at fixed places, drawn from a small integer generator so the
/// field is the same on every platform.
fn stars() -> Vec<(f32, f32, f32)> {
    let mut state = 0x2545_f491_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 24) as f32
    };
    (0..40)
        .map(|_| {
            let x = 8.0 + next() * (WIDTH as f32 - 16.0);
            let y = 8.0 + next() * (HEIGHT as f32 - 16.0);
            (x, y, 400.0 + next() * 4_000.0)
        })
        .collect()
}

/// Uniform noise in `[-amplitude, amplitude)` from a hash of the sample and
/// the frame.
fn noise(index: usize, frame: usize, amplitude: f32) -> f32 {
    let mut hash = (index as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((frame as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    hash ^= hash >> 31;
    hash = hash.wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^= hash >> 29;
    ((hash >> 40) as f32 / (1 << 24) as f32 * 2.0 - 1.0) * amplitude
}

fn star_light(stars: &[(f32, f32, f32)], x: f32, y: f32) -> f32 {
    stars
        .iter()
        .map(|&(star_x, star_y, flux)| {
            let (dx, dy) = (x - star_x, y - star_y);
            flux * (-(dx * dx + dy * dy) / 4.5).exp()
        })
        .sum()
}

fn mono_field(dx: f32, dy: f32, gain: f32, frame: usize) -> LinearImage {
    let stars = stars();
    let data = (0..WIDTH * HEIGHT)
        .map(|index| {
            let (x, y) = ((index % WIDTH) as f32, (index / WIDTH) as f32);
            // A gentle gradient, as light pollution leaves.
            let sky = 100.0 + 0.05 * x + 0.03 * y;
            gain * (sky + star_light(&stars, x - dx, y - dy)) + noise(index, frame, 3.0)
        })
        .collect();
    LinearImage::new(WIDTH, HEIGHT, 1, data).unwrap()
}

fn bayer_field(dx: f32, dy: f32, frame: usize) -> LinearImage {
    const SKY: [f32; 3] = [400.0, 300.0, 200.0];
    const COLOR: [f32; 3] = [1.0, 0.8, 0.6];
    let stars = stars();
    let data = (0..WIDTH * HEIGHT)
        .map(|index| {
            let (x, y) = (index % WIDTH, index / WIDTH);
            // RGGB: red, green / green, blue.
            let channel = [[0, 1], [1, 2]][y & 1][x & 1];
            SKY[channel]
                + COLOR[channel] * star_light(&stars, x as f32 - dx, y as f32 - dy)
                + noise(index, frame, 4.0)
        })
        .collect();
    LinearImage::new(WIDTH, HEIGHT, 1, data).unwrap()
}

fn vignetting(index: usize) -> f32 {
    let x = (index % WIDTH) as f32 / WIDTH as f32 - 0.5;
    let y = (index / WIDTH) as f32 / HEIGHT as f32 - 0.5;
    1.0 - 0.6 * (x * x + y * y)
}

fn write_raw(
    directory: &tempfile::TempDir,
    stem: &str,
    frame: usize,
    data: Vec<f32>,
    role: &str,
) -> PathBuf {
    let path = directory.path().join(format!("{stem}-{frame}.fits"));
    let image = LinearImage::new(WIDTH, HEIGHT, 1, data).unwrap();
    let cards = [
        WriteHeaderCard::new("IMAGETYP", HeaderValue::String(role.into())),
        WriteHeaderCard::new("EXPTIME", HeaderValue::Float(60.0)),
    ];
    write_processed_image_fits_f32(&path, &image, &[], &cards).unwrap();
    path
}

/// Push every light after the first onto a stack opened from it.
fn fits_stack(paths: &[PathBuf], options: StackOptions) -> StackSnapshot {
    let mut stacker = LiveStacker::open_fits(&paths[0], None, None, None, None, options).unwrap();
    for path in &paths[1..] {
        admit(stacker.push_fits(path).unwrap());
    }
    stacker.snapshot().unwrap()
}

fn bayer_stack(options: StackOptions) -> StackSnapshot {
    bayer_stack_with_pattern(HeaderValue::String("RGGB".into()), options)
}

/// The Bayer lights stacked, with their `BAYERPAT` written as `pattern`.
fn bayer_stack_with_pattern(pattern: HeaderValue, options: StackOptions) -> StackSnapshot {
    let directory = tempfile::tempdir().unwrap();
    let bayer = [("BAYERPAT".to_string(), pattern)];
    let paths = SHIFTS[..6]
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            let image = bayer_field(dx, dy, frame);
            let path = directory.path().join(format!("light-{frame}.fits"));
            write_processed_image_fits_f32(&path, &image, &bayer, &[]).unwrap();
            path
        })
        .collect::<Vec<_>>();
    fits_stack(&paths, options)
}

/// Dithered raw lights whose sensor has hot, warm and dead pixels that stay
/// put while the sky moves.
fn defective_lights(directory: &tempfile::TempDir) -> Vec<PathBuf> {
    let mut state = 0x9e37_79b9_u32;
    let mut next = |limit: usize| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as usize % limit
    };
    let defects = (0..60)
        .map(|defect| {
            let index = (8 + next(HEIGHT - 16)) * WIDTH + 8 + next(WIDTH - 16);
            let level = match defect % 3 {
                0 => 3_000.0,
                1 => 400.0,
                _ => -1.0,
            };
            (index, level)
        })
        .collect::<Vec<_>>();
    SHIFTS
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            let mut image = mono_field(dx, dy, 0.96 + 0.01 * frame as f32, frame);
            for &(index, level) in &defects {
                if level < 0.0 {
                    image.data[index] = 0.0;
                } else {
                    image.data[index] += level;
                }
            }
            write_raw(directory, "light", frame, image.data, "LIGHT")
        })
        .collect()
}

/// A faint sky, 30 above zero with noise of sigma 11.5, as calibrated narrowband
/// lights leave it, with each frame rotated a little against the first so
/// the sub-pixel phase sweeps across it.
fn faint_field(frame: usize) -> LinearImage {
    let stars = stars();
    let (dx, dy) = SHIFTS[frame];
    let angle = (frame as f32 - 3.5) * 0.15_f32.to_radians();
    let (sin, cos) = angle.sin_cos();
    let (cx, cy) = ((WIDTH - 1) as f32 / 2.0, (HEIGHT - 1) as f32 / 2.0);
    let data = (0..WIDTH * HEIGHT)
        .map(|index| {
            let (x, y) = ((index % WIDTH) as f32 - cx, (index / WIDTH) as f32 - cy);
            let sky_x = cos * x + sin * y + cx - dx;
            let sky_y = -sin * x + cos * y + cy - dy;
            30.0 + star_light(&stars, sky_x, sky_y) + noise(index, frame, 20.0)
        })
        .collect();
    LinearImage::new(WIDTH, HEIGHT, 1, data).unwrap()
}

const REFRACTED_FRAMES: usize = 4;

/// The large field as refraction leaves it: frame by frame the sky is
/// squeezed along `y` and, half as much, stretched along `x` about the
/// frame's middle, to a pixel at the edge of the last frame.
fn refracted_field(frame: usize) -> LinearImage {
    let stars = large_stars();
    let (dx, dy) = SHIFTS[frame];
    let (stretch_x, squeeze_y) = (1.0 + 0.0004 * frame as f32, 1.0 - 0.0008 * frame as f32);
    let (cx, cy) = (
        (LARGE_WIDTH - 1) as f32 / 2.0,
        (LARGE_HEIGHT - 1) as f32 / 2.0,
    );
    let data = (0..LARGE_WIDTH * LARGE_HEIGHT)
        .map(|index| {
            let (x, y) = (
                (index % LARGE_WIDTH) as f32 - cx,
                (index / LARGE_WIDTH) as f32 - cy,
            );
            let sky = (x / stretch_x + cx - dx, y / squeeze_y + cy - dy);
            100.0 + large_star_light(&stars, sky, (0.0, 0.0)) + noise(index, frame, 3.0)
        })
        .collect();
    LinearImage::new(LARGE_WIDTH, LARGE_HEIGHT, 1, data).unwrap()
}

/// Each mosaic panel's size; the second panel starts 70% of a width along.
const MOSAIC_PANEL: (usize, usize) = (224, 160);

/// Two panels of a crowded field, two dithered frames each.
fn mosaic_panels(directory: &tempfile::TempDir) -> Vec<PathBuf> {
    let (width, height) = MOSAIC_PANEL;
    let step = width * 7 / 10;
    let sky_width = width + step + 8;
    let mut state = 0x5eed_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 24) as f32
    };
    let stars = (0..sky_width * (height + 8) / 160)
        .map(|_| {
            let x = 4.0 + next() * (sky_width - 8) as f32;
            let y = 4.0 + next() * height as f32;
            (x, y, 200.0 + 6_000.0 * next() * next())
        })
        .collect::<Vec<_>>();
    let mut paths = Vec::new();
    for panel in 0..2 {
        for dither in 0..2 {
            let (ox, oy) = ((panel * step + dither * 3) as f32, (dither * 2) as f32);
            let frame = panel * 2 + dither;
            let data = (0..width * height)
                .map(|index| {
                    let (x, y) = ((index % width) as f32 + ox, (index / width) as f32 + oy);
                    100.0 + 0.02 * x + star_light(&stars, x, y) + noise(index, frame, 3.0)
                })
                .collect::<Vec<_>>();
            let path = directory
                .path()
                .join(format!("panel-{panel}-{dither}.fits"));
            let image = LinearImage::new(width, height, 1, data).unwrap();
            write_processed_image_fits_f32(&path, &image, &[], &[]).unwrap();
            paths.push(path);
        }
    }
    paths
}

/// Calibration is applied to the planning anchor and every overlap frame,
/// before star detection and mosaic photometry.
#[test]
fn an_expanded_mosaic_with_bias_and_flat_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = mosaic_panels(&directory);
    let (width, height) = MOSAIC_PANEL;
    let flat = LinearImage::new(
        width,
        height,
        1,
        (0..width * height)
            .map(|i| 0.6 + 0.8 * (i % width) as f32 / width as f32)
            .collect(),
    )
    .unwrap();
    let bias = LinearImage::new(width, height, 1, vec![500.0; width * height]).unwrap();
    let bias_path = directory.path().join("bias.fits");
    let flat_path = directory.path().join("flat.fits");
    write_processed_image_fits_f32(&bias_path, &bias, &[], &[]).unwrap();
    let raw_flat = LinearImage::new(
        width,
        height,
        1,
        flat.data.iter().map(|v| v * 30000.0 + 500.0).collect(),
    )
    .unwrap();
    write_processed_image_fits_f32(&flat_path, &raw_flat, &[], &[]).unwrap();
    for path in &paths {
        let mut raw = seiza_stacking::FitsFrame::open(path).unwrap();
        for (sample, response) in raw.image.data.iter_mut().zip(&flat.data) {
            *sample = *sample * response + 500.0;
        }
        write_processed_image_fits_f32(path, &raw.image, &[], &[]).unwrap();
    }
    let mut options = StackOptions {
        rejection: RejectionMode::None,
        ..StackOptions::default()
    };
    options.acceptance.minimum_overlap_fraction = 0.1;
    let session = seiza_stacking::FileCalibrationSession {
        bias: Some(bias_path),
        flat: Some(flat_path),
        ..Default::default()
    };
    let mut stack = LiveStacker::open_fits_expanding_sessions(
        &paths,
        &[session.clone(), session],
        &[0, 1, 0, 1],
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    for path in &paths {
        admit(stack.push_fits(path).unwrap());
    }
    check(
        "CALIBRATED_EXPANDED_MOSAIC",
        &summary(&stack.snapshot().unwrap().image),
        &[
            2.6138024e2,
            5.3175314e2,
            6.4172471e3,
            1.0080146e2,
            1.0179411e2,
            1.0369617e2,
            2.4770303e2,
            2.4895503e2,
            1.0140240e2,
            2.2532375e2,
            1.4471499e3,
            1.5599408e2,
            2.0393271e2,
            1.0185493e2,
            1.0379770e2,
            1.9117346e2,
            1.5888118e2,
            1.0715594e2,
            1.0253228e2,
            1.0313219e2,
            1.0371475e2,
            1.0609099e2,
            1.0912337e2,
            1.8382315e2,
            1.6620479e2,
            1.0490333e2,
            6.8716138e2,
            1.0712846e2,
        ],
    );
}

#[test]
fn session_planning_matches_calibrated_sky_and_replays_after_resume() {
    use seiza_calibration::{LightRotation, MatchTolerances};
    use seiza_fits::HeaderValue as H;
    use seiza_stacking::{FileCalibrationSession, FitsFrame, PipelineOptions};
    let raw_dir = tempfile::tempdir().unwrap();
    let truth_dir = tempfile::tempdir().unwrap();
    let paths = mosaic_panels(&raw_dir);
    let truth_paths = mosaic_panels(&truth_dir);
    // Integer sensor ADU and binary-exact flat responses make a strict
    // pixel oracle independent of roundoff introduced when synthesizing raw
    // biased frames from floating sky values.
    for path in &truth_paths {
        let mut frame = FitsFrame::open(path).unwrap();
        for sample in &mut frame.image.data {
            *sample = sample.round();
        }
        write_processed_image_fits_f32(path, &frame.image, &[], &[]).unwrap();
    }
    let (width, height) = MOSAIC_PANEL;
    let mut sessions = Vec::new();
    for index in 0..2 {
        let bias_level = if index == 0 { 500.0 } else { 1500.0 };
        let bias = LinearImage::new(width, height, 1, vec![bias_level; width * height]).unwrap();
        let bias_path = raw_dir.path().join(format!("bias-{index}.fits"));
        let flat_path = raw_dir.path().join(format!("flat-{index}.fits"));
        let response = |i: usize| {
            let x = i % width;
            if x < width / 5 {
                if index == 0 { 0.5 } else { 2.0 }
            } else if x > width * 4 / 5 {
                if index == 0 { 2.0 } else { 0.5 }
            } else {
                1.0
            }
        };
        let headers = vec![
            ("GAIN".into(), H::Integer(100 + index * 100)),
            ("ROTATANG".into(), H::Float(index as f64 * 90.0)),
        ];
        write_processed_image_fits_f32(&bias_path, &bias, &headers, &[]).unwrap();
        let flat = LinearImage::new(
            width,
            height,
            1,
            (0..width * height)
                .map(|i| 30000.0 * response(i) + bias_level)
                .collect(),
        )
        .unwrap();
        write_processed_image_fits_f32(&flat_path, &flat, &headers, &[]).unwrap();
        for (i, path) in paths
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 2 == index as usize)
        {
            let mut frame = FitsFrame::open(path).unwrap();
            for (j, value) in frame.image.data.iter_mut().enumerate() {
                *value = value.round() * response(j) + bias_level;
            }
            let mut light_headers = headers.clone();
            if index == 1 {
                light_headers[1].1 = H::Float(40.0);
            }
            write_processed_image_fits_f32(path, &frame.image, &light_headers, &[]).unwrap();
            assert!(i < 4);
        }
        sessions.push(FileCalibrationSession {
            bias: Some(bias_path),
            flat: Some(flat_path),
            tolerances: MatchTolerances {
                light_rotation: if index == 1 {
                    LightRotation::Measured { degrees: 90.0 }
                } else {
                    LightRotation::Recorded
                },
                ..Default::default()
            },
            ..Default::default()
        });
    }
    let mut options = StackOptions {
        rejection: RejectionMode::None,
        ..Default::default()
    };
    options.acceptance.minimum_overlap_fraction = 0.1;
    let mut truth = LiveStacker::with_expanding_reference(
        &truth_paths,
        CalibrationMasters::default(),
        options.clone(),
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    for path in &truth_paths {
        admit(truth.push_fits(path).unwrap());
    }
    let open = || {
        LiveStacker::open_fits_expanding_sessions(
            &paths,
            &sessions,
            &[0, 1, 0, 1],
            options.clone(),
            usize::MAX,
            |_, _, _, _| Continue::Yes,
        )
        .unwrap()
    };
    let mut full = open();
    assert_eq!(full.snapshot().unwrap().accepted_frames, 0);
    assert!(
        full.protected_paths()
            .contains(&seiza_stacking::path_identity(&paths[3]))
    );
    assert!(full.set_calibration(CalibrationMasters::default()).is_err());
    assert!(
        full.set_match_tolerances(MatchTolerances::default())
            .is_err()
    );
    assert!(
        full.push_linear(LinearImage::new(width, height, 1, vec![1.0; width * height]).unwrap())
            .is_err()
    );
    let report = full
        .push_fits_pipelined(&paths, &PipelineOptions::default(), |_, outcome| {
            admit(outcome.unwrap());
            Continue::Yes
        })
        .unwrap();
    assert_eq!(report.integrated, 4);
    let expected = truth.snapshot().unwrap();
    let actual = full.snapshot().unwrap();
    assert_eq!(actual.coverage, expected.coverage);
    for (a, b) in actual
        .image
        .data
        .iter()
        .zip(&expected.image.data)
        .filter(|(a, b)| a.is_finite() && b.is_finite())
    {
        assert!((a - b).abs() < 0.02, "calibrated {a}, sky {b}");
    }
    let mut partial = open();
    for path in &paths[..2] {
        admit(partial.push_fits(path).unwrap());
    }
    assert_eq!(partial.match_tolerances(), sessions[1].tolerances);
    let fingerprint = partial.configuration_fingerprint().to_owned();
    let context = raw_dir.path().join("partial.seizastack");
    partial.save_context(&context).unwrap();
    let mut resumed = LiveStacker::open_context(&context).unwrap();
    assert_eq!(resumed.configuration_fingerprint(), fingerprint);
    admit(resumed.push_fits(&paths[2]).unwrap());
    assert_eq!(resumed.match_tolerances(), sessions[0].tolerances);
    admit(resumed.push_fits(&paths[3]).unwrap());
    let live = resumed.snapshot().unwrap();
    let replay_options = seiza_stacking::BatchStackOptions {
        rejection: seiza_stacking::MasterRejectionOptions {
            low_sigma: 100.0,
            high_sigma: 100.0,
        },
        ..Default::default()
    };
    let replay = resumed.reintegrate(&replay_options, |_, _, _| {}).unwrap();
    assert_eq!(live.accepted_frames, 4);
    assert_eq!(live.coverage, replay.snapshot.coverage);
    // The replay also matches the panels' backgrounds through their overlap.
    // These skies agree already, so what it fits is the overlap's noise: 3
    // ADU a sample, twice that where the flats' response is a half, in two
    // frames a panel. That is a plane and a taper of a fraction of an ADU,
    // under pixels whose own noise is 1 to 4.
    let furthest = live
        .image
        .data
        .iter()
        .zip(&replay.snapshot.image.data)
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(furthest < 1.0, "live and replay differ by {furthest}");
    std::fs::remove_file(sessions[1].flat.as_ref().unwrap()).unwrap();
    assert!(
        resumed
            .reintegrate(&Default::default(), |_, _, _| {})
            .is_err()
    );
    // The context still opens: each session's masters are checked when it
    // is used, so only its lights fail.
    let mut reopened = LiveStacker::open_context(&context).unwrap();
    assert!(reopened.push_fits(&paths[3]).is_err());
    admit(reopened.push_fits(&paths[2]).unwrap());
}

/// A matched panel and a panel with the donor's sky imprint and a retained
/// electronic pedestal. Measure the sky across the latter after file replay.
#[test]
fn detector_sky_on_a_mixed_session_canvas_keeps_its_output() {
    let root = tempfile::tempdir().unwrap();
    let paths = mosaic_panels(&root);
    let (w, h) = MOSAIC_PANEL;
    let response = LinearImage::new(
        w,
        h,
        1,
        (0..w * h)
            .map(|i| {
                let x = (i % w) as f32 / w as f32 - 0.5;
                let y = (i / w) as f32 / h as f32 - 0.5;
                1.0 - 0.7 * x * x - 0.45 * y * y + 0.12 * x
            })
            .collect(),
    )
    .unwrap();
    let flat = root.path().join("response.fits");
    write_processed_image_fits_f32(
        &flat,
        &response,
        &[],
        &[WriteHeaderCard::new("FLATNORM", HeaderValue::Logical(true))],
    )
    .unwrap();
    for path in &paths {
        let mut raw = FitsFrame::open(path).unwrap().image;
        for (v, r) in raw.data.iter_mut().zip(&response.data) {
            *v = *v * *r + 300.0;
        }
        write_processed_image_fits_f32(path, &raw, &[], &[]).unwrap();
    }
    let matched = seiza_stacking::FileCalibrationSession {
        flat: Some(flat.clone()),
        pedestal: Some(300.0),
        ..Default::default()
    };
    let missing = seiza_stacking::FileCalibrationSession {
        flat: Some(flat),
        sky_flat_pedestal_adu: Some(300.0),
        ..Default::default()
    };
    let mut opts = StackOptions {
        normalization: NormalizationMode::None,
        rejection: RejectionMode::None,
        ..Default::default()
    };
    opts.acceptance.minimum_overlap_fraction = 0.1;
    let mut stack = LiveStacker::open_fits_expanding_sessions(
        &paths,
        &[matched, missing],
        &[0, 0, 1, 1],
        opts,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    for path in &paths {
        admit(stack.push_fits(path).unwrap());
    }
    let live = stack.snapshot().unwrap();
    let context = root.path().join("mixed.stack");
    stack.save_context(&context).unwrap();
    let stack = LiveStacker::open_context(&context).unwrap();
    let report = stack.report_context();
    for (index, frame) in report.frames.iter().enumerate() {
        let recipe = &report.calibrations[frame.calibration_index as usize];
        assert_eq!(
            recipe.get("sky_flat_pedestal_adu").and_then(|v| v.as_f64()),
            (index >= 2).then_some(300.0)
        );
    }
    let replay = stack
        .reintegrate(
            &BatchStackOptions {
                rejection: seiza_stacking::MasterRejectionOptions {
                    low_sigma: 100.0,
                    high_sigma: 100.0,
                },
                ..Default::default()
            },
            |_, _, _| {},
        )
        .unwrap()
        .snapshot;
    assert_eq!(live.coverage, replay.coverage);
    let sky = |im: &LinearImage| {
        [0.63, 0.77, 0.91].map(|frac| {
            let x = (frac * im.width as f64) as usize;
            let mut tile: Vec<_> = (65..97)
                .flat_map(|y| {
                    im.data[y * im.width + x..y * im.width + x + 16]
                        .iter()
                        .copied()
                })
                .collect();
            tile.sort_by(f32::total_cmp);
            f64::from(tile[tile.len() / 5])
        })
    };
    let values = sky(&replay.image);
    check(
        "MIXED_DETECTOR_SKY",
        &values,
        &[3.9574951e2, 3.9668146e2, 3.9790118e2],
    );
    for (a, b) in sky(&live.image).into_iter().zip(values) {
        assert!((a - b).abs() < 0.1, "{a} {b}");
    }
}

#[test]
fn fitted_pedestal_sessions_share_a_flat_and_keep_their_replay_recipes() {
    let root = tempfile::tempdir().unwrap();
    let paths = mosaic_panels(&root);
    let (width, height) = MOSAIC_PANEL;
    let flat = root.path().join("normalized-flat.fits");
    let image = LinearImage::new(width, height, 1, vec![1.0; width * height]).unwrap();
    write_processed_image_fits_f32(
        &flat,
        &image,
        &[],
        &[seiza_fits::WriteHeaderCard::new(
            "FLATNORM",
            seiza_fits::HeaderValue::Logical(true),
        )],
    )
    .unwrap();
    for (index, path) in paths.iter().enumerate() {
        let mut frame = seiza_stacking::FitsFrame::open(path).unwrap();
        for value in &mut frame.image.data {
            *value += if index % 2 == 0 { 500.0 } else { 1500.0 };
        }
        write_processed_image_fits_f32(path, &frame.image, &[], &[]).unwrap();
    }
    let sessions = [500.0, 1500.0].map(|pedestal| seiza_stacking::FileCalibrationSession {
        flat: Some(flat.clone()),
        pedestal: Some(pedestal),
        ..Default::default()
    });
    let mut options = StackOptions {
        normalization: NormalizationMode::None,
        rejection: RejectionMode::None,
        ..Default::default()
    };
    options.acceptance.minimum_overlap_fraction = 0.1;
    let mut stack = LiveStacker::open_fits_expanding_sessions(
        &paths,
        &sessions,
        &[0, 1, 0, 1],
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    for path in &paths {
        admit(stack.push_fits(path).unwrap());
    }
    let context = root.path().join("pedestals.stack");
    stack.save_context(&context).unwrap();
    let stack = LiveStacker::open_context(&context).unwrap();
    let live = stack.snapshot().unwrap();
    let replay = stack
        .reintegrate(
            &seiza_stacking::BatchStackOptions {
                rejection: seiza_stacking::MasterRejectionOptions {
                    low_sigma: 100.0,
                    high_sigma: 100.0,
                },
                ..Default::default()
            },
            |_, _, _| {},
        )
        .unwrap();
    assert_eq!(live.coverage, replay.snapshot.coverage);
    let sky = live
        .image
        .data
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::INFINITY, f32::min);
    assert!(sky < 110.0, "calibrated sky {sky}");
    for (a, b) in live
        .image
        .data
        .iter()
        .zip(&replay.snapshot.image.data)
        .filter(|(a, b)| a.is_finite() && b.is_finite())
    {
        assert!((a - b).abs() < 0.02, "live {a}, replay {b}");
    }
}

#[test]
fn declared_unit_xisf_sessions_use_the_same_scale_in_planning_and_replay() {
    let root = tempfile::tempdir().unwrap();
    let originals = mosaic_panels(&root);
    let mut paths = Vec::new();
    for path in originals {
        let mut frame = seiza_stacking::FitsFrame::open(&path).unwrap();
        for value in &mut frame.image.data {
            *value = (*value + 500.0) / 65535.0;
        }
        let path = path.with_extension("xisf");
        seiza_image_io::save_f32(
            &path,
            frame.image.width,
            frame.image.height,
            seiza_fits::F32ImageData::Mono(&frame.image.data),
            &seiza_image_io::SaveOptions {
                xisf_bounds: Some((0.0, 1.0)),
                ..Default::default()
            },
        )
        .unwrap();
        paths.push(path);
    }
    let (width, height) = MOSAIC_PANEL;
    let bias_path = root.path().join("bias.fits");
    write_processed_image_fits_f32(
        &bias_path,
        &LinearImage::new(width, height, 1, vec![500.0; width * height]).unwrap(),
        &[],
        &[],
    )
    .unwrap();
    let session = seiza_stacking::FileCalibrationSession {
        bias: Some(bias_path),
        normalized_full_scale: Some(65535.0),
        ..Default::default()
    };
    let mut options = StackOptions {
        normalization: NormalizationMode::None,
        rejection: RejectionMode::None,
        ..Default::default()
    };
    options.acceptance.minimum_overlap_fraction = 0.1;
    let mut stack = LiveStacker::open_fits_expanding_sessions(
        &paths,
        &[session],
        &[0, 0, 0, 0],
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    for path in &paths {
        admit(stack.push_fits(path).unwrap());
    }
    let live = stack.snapshot().unwrap();
    let mut values = live
        .image
        .data
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect::<Vec<_>>();
    values.sort_by(f32::total_cmp);
    assert!((values[values.len() / 2] - 103.0).abs() < 5.0);
    let replay = stack
        .reintegrate(
            &seiza_stacking::BatchStackOptions {
                rejection: seiza_stacking::MasterRejectionOptions {
                    low_sigma: 100.0,
                    high_sigma: 100.0,
                },
                ..Default::default()
            },
            |_, _, _| {},
        )
        .unwrap();
    assert_eq!(live.coverage, replay.snapshot.coverage);
    for (a, b) in live
        .image
        .data
        .iter()
        .zip(&replay.snapshot.image.data)
        .filter(|(a, b)| a.is_finite() && b.is_finite())
    {
        assert!((a - b).abs() < 0.02, "live {a}, replay {b}");
    }
}

/// Three overlapping camera pointings through an off-centre radial lens,
/// two dithered exposures per pointing. Sky stars are projected from rays,
/// rather than translated on a flat plane, so panel-edge registration has
/// a measurable nonlinear component after the lens rebuilds the canvas.
fn projected_lens_panels(directory: &tempfile::TempDir) -> Vec<PathBuf> {
    lens_panels(
        directory,
        (0.02, 0.004),
        5.0,
        4000,
        1,
        (&[0, 300, 600], 1),
        1.0,
    )
}

/// [`projected_lens_panels`] through a lens whose radial terms, in units of
/// the squared half diagonal, are `(k1, k2)`, with `stars` stars over sky
/// noise of `sigma`, every length `scale` times as long.
fn lens_panels(
    directory: &tempfile::TempDir,
    (k1, k2): (f64, f64),
    sigma: f32,
    stars: usize,
    scale: usize,
    (row_offsets, columns): (&[usize], usize),
    telephoto: f64,
) -> Vec<PathBuf> {
    let size = scale as f64;
    let (width, height) = (600 * scale, 400 * scale);
    let (cx, cy) = (323.5 * size, 181.5 * size);
    let focal = 2400.0 * size * telephoto;
    let radius_squared = (width * width + height * height) as f64 * 0.25;
    let mut state = 7_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f64 / (1 << 24) as f64
    };
    let field = (0..stars)
        .map(|_| {
            (
                (-10.0 + next() * (600 + (columns - 1) * 300 + 20) as f64) * size,
                (-10.0 + next() * (400 + row_offsets.iter().max().unwrap() + 50) as f64) * size,
                200.0 + 5.0 / (0.01 + next()).powf(1.5),
            )
        })
        .collect::<Vec<_>>();
    let mut paths = Vec::new();
    for panel in 0..row_offsets.len() * columns {
        let (row, column) = (panel / columns, panel % columns);
        // A second column turns the camera about the frame's vertical axis.
        let (sin_x, cos_x) = ((column as f64 * 300.0 * size) / focal).atan().sin_cos();
        for dither in 0..2 {
            let frame = panel * 2 + dither;
            let angle = ((row_offsets[row] as f64 * size + dither as f64 * 2.3) / focal).atan();
            let (sin, cos) = angle.sin_cos();
            let mut data = (0..width * height)
                .map(|index| 100.0 + noise(index, frame, sigma))
                .collect::<Vec<_>>();
            for &(sky_x, sky_y, peak) in &field {
                let ray_x = sky_x - cx - dither as f64 * 3.1;
                let ray_y = sky_y - cy;
                let mut depth = sin * ray_y + cos * focal;
                let mut across = ray_x;
                if column > 0 {
                    (across, depth) =
                        (cos_x * ray_x - sin_x * depth, sin_x * ray_x + cos_x * depth);
                }
                let u = focal * across / depth;
                let v = focal * (cos * ray_y - sin * focal) / depth;
                let q = (u * u + v * v) / radius_squared;
                let factor = 1.0 + k1 * q + k2 * q * q;
                let (sx, sy) = (cx + u * factor, cy + v * factor);
                if sx < -5.0 || sy < -5.0 || sx > width as f64 + 5.0 || sy > height as f64 + 5.0 {
                    continue;
                }
                let (x0, y0) = (sx.floor() as isize - 4, sy.floor() as isize - 4);
                for y in y0.max(0)..(y0 + 10).min(height as isize) {
                    for x in x0.max(0)..(x0 + 10).min(width as isize) {
                        let distance = (x as f64 - sx).powi(2) + (y as f64 - sy).powi(2);
                        data[y as usize * width + x as usize] +=
                            (peak * (-distance / 2.9).exp()) as f32;
                    }
                }
            }
            let path = directory.path().join(format!("lens-{panel}-{dither}.fits"));
            let image = LinearImage::new(width, height, 1, data).unwrap();
            let headers = [
                ("FOCALLEN".into(), HeaderValue::Float(12.0 * telephoto)),
                ("XPIXSZ".into(), HeaderValue::Float(5.0 / size)),
            ];
            write_processed_image_fits_f32(&path, &image, &headers, &[]).unwrap();
            paths.push(path);
        }
    }
    paths
}

/// How far below the first [`narrow_mosaic_panels`] panel the second one
/// starts: 92% of a panel's 512 rows.
const NARROW_MOSAIC_STEP: usize = 471;

/// Two 768 by 512 panels of a crowded field, one above the other and
/// sharing 8% of their footprints, two dithered frames each. A narrow
/// overlap holds few stars, so the field is wider than [`mosaic_panels`]'s.
fn narrow_mosaic_panels(directory: &tempfile::TempDir) -> Vec<PathBuf> {
    let (width, height) = (768, 512);
    let (sky_width, sky_height) = (width + 4, height + NARROW_MOSAIC_STEP + 4);
    let mut sky = vec![0.0_f32; sky_width * sky_height];
    let mut state = 0x0be1_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 24) as f32
    };
    for _ in 0..sky_width * sky_height / 160 {
        let (x, y) = (
            4.0 + next() * (sky_width - 8) as f32,
            4.0 + next() * (sky_height - 8) as f32,
        );
        let flux = 200.0 + 6_000.0 * next() * next();
        for py in y as usize - 4..=y as usize + 4 {
            for px in x as usize - 4..=x as usize + 4 {
                let (dx, dy) = (px as f32 - x, py as f32 - y);
                sky[py * sky_width + px] += flux * (-(dx * dx + dy * dy) / 4.5).exp();
            }
        }
    }
    let mut paths = Vec::new();
    for panel in 0..2 {
        for dither in 0..2 {
            let (ox, oy) = (dither * 3, panel * NARROW_MOSAIC_STEP + dither);
            let frame = panel * 2 + dither;
            let data = (0..width * height)
                .map(|index| {
                    let (x, y) = (index % width + ox, index / width + oy);
                    100.0 + 0.02 * y as f32 + sky[y * sky_width + x] + noise(index, frame, 3.0)
                })
                .collect::<Vec<_>>();
            let path = directory
                .path()
                .join(format!("narrow-{panel}-{dither}.fits"));
            let image = LinearImage::new(width, height, 1, data).unwrap();
            write_processed_image_fits_f32(&path, &image, &[], &[]).unwrap();
            paths.push(path);
        }
    }
    paths
}

/// Twelve exposures of each of [`mosaic_panels`]' two panels, interleaved,
/// each with a linear sky gradient of its own direction.
fn changing_gradient_panels(directory: &tempfile::TempDir) -> Vec<PathBuf> {
    let originals = mosaic_panels(directory);
    let panels = [0, 2].map(|index| {
        seiza_image_io::read_astronomy(&originals[index])
            .unwrap()
            .image
            .into_physical_f32()
    });
    let (width, height) = MOSAIC_PANEL;
    (0..24)
        .map(|frame| {
            // Successive golden angles spread the directions evenly.
            let angle = frame as f32 * 2.399_963;
            let (gx, gy) = (30.0 * angle.cos(), 30.0 * angle.sin());
            let data = panels[frame % 2]
                .iter()
                .enumerate()
                .map(|(index, &sample)| {
                    let x = (index % width) as f32 / width as f32 - 0.5;
                    let y = (index / width) as f32 / height as f32 - 0.5;
                    sample + gx * x + gy * y + noise(index, frame, 0.2)
                })
                .collect::<Vec<_>>();
            let path = directory.path().join(format!("gradient-{frame}.fits"));
            let image = LinearImage::new(width, height, 1, data).unwrap();
            write_processed_image_fits_f32(&path, &image, &[], &[]).unwrap();
            path
        })
        .collect()
}

fn uneven_mosaic_panels(directory: &tempfile::TempDir) -> Vec<PathBuf> {
    let originals = mosaic_panels(directory);
    let panels = [0, 2].map(|index| {
        seiza_image_io::read_astronomy(&originals[index])
            .unwrap()
            .image
            .into_physical_f32()
    });
    let (width, height) = MOSAIC_PANEL;
    (0..43)
        .map(|frame| {
            let panel = usize::from(frame >= 21);
            let transparency = if panel == 0 {
                1.0
            } else if frame == 42 {
                1.0 / 3.0
            } else {
                0.5
            };
            let data = panels[panel]
                .iter()
                .enumerate()
                .map(|(index, &sample)| {
                    let x = (index % width) as f32 / width as f32;
                    let y = (index / width) as f32 / height as f32;
                    let gradient = if panel == 0 {
                        0.0
                    } else if frame == 42 {
                        120.0 * x * x + 40.0 * y * y
                    } else {
                        15.0 * x * x + 10.0 * y * y
                    };
                    transparency * (sample + gradient) + noise(index, frame, 0.2)
                })
                .collect::<Vec<_>>();
            let path = directory.path().join(format!("background-{frame}.fits"));
            let image = LinearImage::new(width, height, 1, data).unwrap();
            write_processed_image_fits_f32(&path, &image, &[], &[]).unwrap();
            path
        })
        .collect()
}

/// Each channel's mean, root mean square and maximum over finite samples,
/// then the samples on a 5 by 5 grid of interior points.
fn summary(image: &LinearImage) -> Vec<f64> {
    let channels = image.channels;
    let mut values = Vec::new();
    for channel in 0..channels {
        let (mut sum, mut squares, mut maximum, mut count) = (0.0_f64, 0.0_f64, f64::MIN, 0);
        for &sample in image.data.iter().skip(channel).step_by(channels) {
            if sample.is_finite() {
                let sample = f64::from(sample);
                sum += sample;
                squares += sample * sample;
                maximum = maximum.max(sample);
                count += 1;
            }
        }
        values.extend([sum / count as f64, (squares / count as f64).sqrt(), maximum]);
    }
    for row in 0..5 {
        for column in 0..5 {
            let x = 16 + column * (image.width - 32) / 4;
            let y = 16 + row * (image.height - 32) / 4;
            for channel in 0..channels {
                values.push(f64::from(
                    image.data[(y * image.width + x) * channels + channel],
                ));
            }
        }
    }
    values
}

fn check(case: &str, actual: &[f64], expected: &[f64]) {
    if let Some(change) = changed(case, actual, expected) {
        panic!("{change}");
    }
}

/// [`check`] for several cases of one test, reporting every one that
/// changed rather than the first.
fn check_each<'a>(cases: impl IntoIterator<Item = (&'a str, Vec<f64>, &'a [f64])>) {
    let changes = cases
        .into_iter()
        .filter_map(|(case, actual, expected)| changed(case, &actual, expected))
        .collect::<Vec<_>>();
    assert!(changes.is_empty(), "{}", changes.join("\n"));
}

/// What to tell whoever changed `case`'s output, if it changed.
fn changed(case: &str, actual: &[f64], expected: &[f64]) -> Option<String> {
    let same = actual.len() == expected.len()
        && actual.iter().zip(expected).all(|(actual, expected)| {
            (actual - expected).abs() <= TOLERANCE * expected.abs().max(1.0)
        });
    let recorded = actual
        .iter()
        .map(|value| format!("{value:.7e}"))
        .collect::<Vec<_>>()
        .join(", ");
    (!same).then(|| {
        format!(
            "{case}: the output changed. If that is intended, set OUTPUT_VERSION in \
             seiza-stacking/src/lib.rs to the release that will ship this change, \
             and record the new output:\nconst {case}: &[f64] = &[{recorded}];"
        )
    })
}

/// Persisted superpixel provenance must reproduce registered crops.
#[test]
fn a_superpixel_mapping_crop_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let raw = bayer_field(0.0, 0.0, 0);
    let path = directory.path().join("mapping.fits");
    let headers = [("BAYERPAT".to_string(), HeaderValue::String("RGGB".into()))];
    write_processed_image_fits_f32(&path, &raw, &headers, &[]).unwrap();
    let options = StackOptions {
        demosaic: Demosaic::Superpixel,
        bin_factor: 2,
        normalization: NormalizationMode::None,
        ..StackOptions::default()
    };
    let stacker = LiveStacker::open_fits(&path, None, None, None, None, options).unwrap();
    let mut rgb = Vec::new();
    for y in (0..HEIGHT).step_by(2) {
        for x in (0..WIDTH).step_by(2) {
            let i = y * WIDTH + x;
            rgb.extend([
                raw.data[i],
                (raw.data[i + 1] + raw.data[i + WIDTH]) * 0.5,
                raw.data[i + WIDTH + 1],
            ]);
        }
    }
    let source = LinearImage::new(WIDTH / 2, HEIGHT / 2, 3, rgb).unwrap();
    let mapping: seiza_stacking::RegisteredFrameMapping =
        serde_json::from_str(&serde_json::to_string(&stacker.reference_mapping()).unwrap())
            .unwrap();
    let crop = mapping
        .extract_region(
            &source,
            seiza_stacking::ReferenceRegion {
                x: 8,
                y: 8,
                width: 64,
                height: 48,
            },
        )
        .unwrap();
    check("SUPERPIXEL_MAPPING", &summary(&crop), SUPERPIXEL_MAPPING);
}
const SUPERPIXEL_MAPPING: &[f64] = &[
    4.6129709e2,
    5.3272965e2,
    3.4753945e3,
    3.4899965e2,
    4.1961527e2,
    3.2700420e3,
    2.3674625e2,
    2.8542620e2,
    2.0870115e3,
    3.9798587e2,
    2.9957031e2,
    1.9816434e2,
    3.9873520e2,
    2.9978717e2,
    1.9965741e2,
    4.0193481e2,
    2.9670645e2,
    1.9881876e2,
    4.0075842e2,
    2.9681415e2,
    2.0030560e2,
    3.9871417e2,
    3.0025806e2,
    2.0054459e2,
    4.0067859e2,
    3.0272089e2,
    2.0001205e2,
    4.0058521e2,
    3.0220166e2,
    1.9886996e2,
    7.0804315e2,
    5.7922803e2,
    3.8427917e2,
    3.9960498e2,
    3.0205103e2,
    1.9988741e2,
    4.8768317e2,
    3.3742047e2,
    2.3734398e2,
    3.9926544e2,
    3.0087814e2,
    2.0023781e2,
    3.9913580e2,
    3.0262817e2,
    2.0076703e2,
    4.0098938e2,
    3.0328943e2,
    2.0037813e2,
    4.0247852e2,
    3.0105304e2,
    2.0066864e2,
    4.8872424e2,
    3.6936542e2,
    2.8197803e2,
    4.0155557e2,
    3.0108139e2,
    2.0062837e2,
    4.0217484e2,
    3.0054605e2,
    1.9856046e2,
    4.0086761e2,
    2.9843954e2,
    2.0179404e2,
    4.0032507e2,
    3.0067365e2,
    1.9861986e2,
    4.0054169e2,
    2.9966174e2,
    1.9960168e2,
    4.0074237e2,
    3.0304419e2,
    1.9828320e2,
    3.9814484e2,
    2.9712723e2,
    1.9894531e2,
    3.9910040e2,
    2.9690900e2,
    2.0062030e2,
    3.9986386e2,
    2.9974023e2,
    1.9847993e2,
    4.0010007e2,
    3.0147623e2,
    2.0163464e2,
];

#[path = "common/continuum.rs"]
mod continuum_measurement_fixture;

#[test]
fn continuum_saturated_candidate_sampling_keeps_its_output() {
    check(
        "CONTINUUM_CANDIDATE_SAMPLING",
        &continuum_measurement_fixture::measurement_summary(),
        &[1.0, 0.35, 12.0, 4.0, 16.0],
    );
}

fn emission_fixture() -> seiza_stacking::EmissionBlendLine {
    use seiza_stacking::*;
    let source = |name: &str| ContinuumSource {
        name: name.into(),
        revision: "fixture-v1".into(),
        transfer: ContinuumTransfer::Linear,
        saturation: Some(1000.0),
        clipping_revision: None,
        clipping_origin: ContinuumClippingOrigin::Producer,
    };
    EmissionBlendLine {
        plan: ContinuumPlan {
            psf_matching: None,
            schema_version: 1,
            sources: ContinuumSources {
                width: 1,
                height: 1,
                narrowband: source("ha"),
                references: vec![source("red")],
            },
            coefficients: vec![0.2],
            reference_flux_ratios: vec![1.0],
            origin: ContinuumOrigin::Manual,
            diagnostics: None,
        },
        reference_channels: vec![0],
        amount: 0.25,
        background_offset: 0.0,
    }
}
#[test]
fn emission_blending_keeps_its_output() {
    use seiza_stacking::*;
    let base = LinearImage::new(1, 1, 3, vec![0.2, 0.3, 0.4]).unwrap();
    let residual = LinearImage::new(1, 1, 1, vec![0.04]).unwrap();
    let projected = blend_emission_rgb(
        &base,
        &[&residual],
        &[emission_fixture()],
        &Default::default(),
    )
    .unwrap();
    check(
        "EMISSION_RGB",
        &projected
            .data
            .iter()
            .map(|v| f64::from(*v))
            .collect::<Vec<_>>(),
        &[0.25, 0.3, 0.4],
    );
    let nebula = LinearImage::new(1, 1, 3, vec![0.1, 0.2, 0.3]).unwrap();
    let broadband = LinearImage::new(1, 1, 3, vec![0.5, 0.6, 0.7]).unwrap();
    let mixed = blend_display_structure(&nebula, &broadband, 0.25).unwrap();
    check(
        "EMISSION_STRUCTURE",
        &mixed.data.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
        &[0.2, 0.3, 0.4],
    );
}
#[test]
fn calibrated_emission_addition_keeps_its_output() {
    use seiza_stacking::*;
    let base = LinearImage::new(1, 1, 3, vec![0.2, 0.3, 0.4]).unwrap();
    let delta = LinearImage::new(1, 1, 3, vec![0.1, 0.2, 0.3]).unwrap();
    let result = add_rgb_contribution(&base, &delta, [2.0, 1.0, 0.5]).unwrap();
    check(
        "CALIBRATED_EMISSION",
        &result
            .data
            .iter()
            .map(|v| f64::from(*v))
            .collect::<Vec<_>>(),
        &[0.4, 0.5, 0.55],
    );
}
#[test]
fn continuum_clipping_map_keeps_its_output() {
    use seiza_stacking::*;
    let (n, b, positions, mut sources, options) = continuum_measurement_fixture::saturated_field();
    let masks: Vec<Vec<u8>> = [&n, &b]
        .iter()
        .map(|image| image.data.iter().map(|v| u8::from(*v >= 1000.0)).collect())
        .collect();
    for source in std::iter::once(&mut sources.narrowband).chain(&mut sources.references) {
        source.saturation = None;
        source.clipping_revision = Some("producer-v1".into());
    }
    let outcome = measure_and_fit_continuum_masked(
        &n,
        &[&b],
        &sources,
        &masks
            .iter()
            .map(|mask| Some(mask.as_slice()))
            .collect::<Vec<_>>(),
        &positions,
        &options,
        &Default::default(),
    )
    .unwrap();
    let ContinuumFitOutcome::Fitted { plan } = outcome else {
        panic!("masked fit skipped: {outcome:?}")
    };
    let d = plan.diagnostics.unwrap();
    check(
        "CONTINUUM_CLIPPING",
        &[
            plan.coefficients[0],
            d.used_stars as f64,
            d.validation_stars as f64,
            d.rejected[&ContinuumSkipReason::Saturated] as f64,
        ],
        &[0.35, 12.0, 4.0, 16.0],
    );
}

#[test]
fn continuum_deeper_candidate_search_keeps_its_output() {
    check(
        "CONTINUUM_DEEPER_CANDIDATES",
        &continuum_measurement_fixture::deeper_candidate_summary(),
        &[1.0, 0.35, 12.0, 4.0, 100.0],
    );
}

#[test]
fn continuum_profile_validation_keeps_its_output() {
    check(
        "CONTINUUM_PROFILE",
        &continuum_measurement_fixture::profile_summary(),
        &[0.0, 0.0],
    );
}

#[test]
fn continuum_psf_matching_keeps_its_output() {
    use seiza_stacking::*;
    let (n, b, positions, sources, options) = continuum_measurement_fixture::profile_field();
    let photo = ContinuumPhotometryOptions {
        psf_matching: Some(ContinuumPsfOptions {
            target_fwhm: Some(5.0),
        }),
        ..Default::default()
    };
    let ContinuumFitOutcome::Fitted { plan } =
        measure_and_fit_continuum(&n, &[&b], &sources, &positions, &options, &photo).unwrap()
    else {
        panic!("Matching should pass");
    };
    let residual = subtract_continuum(&n, &[&b], &sources, &plan).unwrap();
    let report = plan.psf_matching.as_ref().unwrap();
    check(
        "CONTINUUM_PSF",
        &[
            plan.coefficients[0],
            report.kernel_sigma[0],
            report.kernel_sigma[1],
            residual.data[30 * n.width + 30] as f64,
            plan.diagnostics
                .as_ref()
                .unwrap()
                .pixel_validation
                .as_ref()
                .unwrap()
                .p90_absolute_fraction,
        ],
        &[
            3.4987700e-1,
            1.5519567e0,
            1.6884675e0,
            4.9436164e0,
            2.3122674e-2,
        ],
    );
}

#[test]
fn green_reduction_and_response_calibration_keep_their_output() {
    use seiza_stacking::*;
    let mut display = LinearImage::new(1, 1, 3, vec![0.2, 0.8, 0.3]).unwrap();
    reduce_green_excess(&mut display, 0.5).unwrap();
    check(
        "GREEN_REDUCTION",
        &display
            .data
            .iter()
            .map(|v| f64::from(*v))
            .collect::<Vec<_>>(),
        &[0.2, 0.55, 0.3],
    );
    let plan = emission_fixture().plan;
    let cal = EmissionFluxCalibration {
        revision: "fixture-v1".into(),
        unit: "flux/pixel".into(),
        lines: vec!["ha".into()],
        sources: vec![plan.sources.clone()],
        narrowband_response: vec![vec![1.0]],
        continuum_coefficients: vec![vec![0.2]],
        residual_zero_levels: vec![0.0],
        reference_response: vec![vec![vec![1.0]]],
        residual_covariance: Some(vec![vec![4.0]]),
    };
    let residual = LinearImage::new(1, 1, 1, vec![4.0]).unwrap();
    let (flux, report) = solve_emission_flux(&[&residual], &[plan], &cal).unwrap();
    check(
        "CALIBRATED_FLUX",
        &[
            f64::from(flux[0].data[0]),
            report.effective_response[0][0],
            report.flux_covariance.unwrap()[0][0],
        ],
        &[5.0, 0.8, 6.25],
    );
}

#[test]
fn experimental_flat_preprocessing_keeps_its_calibrated_output() {
    use seiza_stacking::ExperimentalFlatPreprocessingOptions;
    let directory = tempfile::tempdir().unwrap();
    let mut pixels = vec![1100.0; 16 * 16];
    pixels[7 * 16 + 7] = 1110.5; // qualifies only AFTER subtracting the 100 ADU pedestal
    pixels[10 * 16 + 10] = 11100.0;
    pixels[5 * 16 + 10] = 1105.0; // legitimate subthreshold response must survive
    let paths = (0..2)
        .map(|i| {
            let path = directory.path().join(format!("flat-{i}.fits"));
            write_processed_image_fits_f32(
                &path,
                &LinearImage::new(16, 16, 1, pixels.clone()).unwrap(),
                &[],
                &[],
            )
            .unwrap();
            path
        })
        .collect::<Vec<_>>();
    let base = MasterBuildOptions {
        bias: Some(LinearImage::new(16, 16, 1, vec![100.0; 256]).unwrap()),
        ..Default::default()
    };
    let plain = build_master_from_fits(&paths, MasterFrameKind::Flat, &base).unwrap();
    let options = MasterBuildOptions {
        experimental_flat_preprocessing: Some(ExperimentalFlatPreprocessingOptions::default()),
        ..base
    };
    let master = build_master_from_fits(&paths, MasterFrameKind::Flat, &options).unwrap();
    assert_eq!(plain.experimental_flat_samples_replaced, 0);
    assert_eq!(master.experimental_flat_samples_replaced, 4);
    assert_eq!(master.defect_pixels_replaced, 0);
    assert_eq!(master.image.data[7 * 16 + 7], 1.0);
    assert_eq!(master.image.data[10 * 16 + 10], 1.0);
    assert_eq!(master.image.data[5 * 16 + 10], 1.005);
    assert_eq!(plain.image.data[7 * 16 + 7], 1.0105);
    assert!(build_master_from_fits(&paths, MasterFrameKind::Bias, &options).is_err());
    assert!(build_master_from_fits(&paths, MasterFrameKind::Dark, &options).is_err());
}

/// A minority high state must not inflate its own rejection threshold. The
/// steady hot pixel is real dark signal and must remain in the master.
#[test]
fn varying_dark_pixels_keep_their_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = (0..9)
        .map(|frame| {
            let mut data = vec![100.0; WIDTH * HEIGHT];
            let noise = [-1.0, 0.0, 1.0][frame % 3];
            data[0] = 100.0 + noise + if frame >= 6 { 1_000.0 } else { 0.0 };
            data[1] = 4_000.0 + noise;
            data[2] = 100.0 + noise - if frame >= 6 { 80.0 } else { 0.0 };
            write_raw(&directory, "varying-dark", frame, data, "DARK")
        })
        .collect::<Vec<_>>();
    let master = build_master_from_fits(
        &paths,
        MasterFrameKind::Dark,
        &MasterBuildOptions::default(),
    )
    .unwrap();
    check(
        "VARYING_DARK",
        &[
            f64::from(master.image.data[0]),
            f64::from(master.image.data[1]),
            f64::from(master.image.data[2]),
            master.rejected_samples as f64,
        ],
        &[100.0, 4000.0, 100.0, 6.0],
    );
}

/// Final CPU replay with the local background and noise weighting used by SHO.
#[test]
fn a_weighted_local_background_reintegration_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = SHIFTS
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            let image = mono_field(dx, dy, 0.96 + 0.01 * frame as f32, frame);
            write_raw(&directory, "light", frame, image.data, "LIGHT")
        })
        .collect::<Vec<_>>();
    let mut stacker = LiveStacker::open_fits(
        &paths[0],
        None,
        None,
        None,
        None,
        StackOptions {
            normalization: NormalizationMode::LocalBackground { tile_size: 32 },
            weighting: FrameWeighting::inverse_noise_variance(),
            interpolation: Interpolation::Lanczos3,
            gpu: GpuOptions::cpu(),
            ..StackOptions::default()
        },
    )
    .unwrap();
    stacker.retain_frames_for_reintegration(None).unwrap();
    for path in &paths[1..] {
        admit(stacker.push_fits(path).unwrap());
    }
    let result = stacker
        .finish_reintegration(&BatchStackOptions::default(), |_, _, _| {})
        .unwrap();
    check(
        "REINTEGRATED_WEIGHTED_LOCAL",
        &summary(&result.snapshot.image),
        REINTEGRATED_WEIGHTED_LOCAL,
    );
}

const REINTEGRATED_WEIGHTED_LOCAL: &[f64] = &[
    1.4425810e2,
    2.8070315e2,
    4.0270359e3,
    9.7625908e1,
    1.0006567e2,
    1.0115215e2,
    1.1462225e2,
    1.0547948e2,
    9.8226494e1,
    1.0054294e2,
    1.0237630e2,
    1.0340391e2,
    1.0465302e2,
    9.8285355e1,
    1.0171824e2,
    1.0337960e2,
    1.0451748e2,
    1.0629913e2,
    1.0024150e2,
    1.0076792e2,
    1.0355763e2,
    1.0661588e2,
    1.0766425e2,
    1.0112862e2,
    1.6433710e2,
    1.0510681e2,
    1.0694990e2,
    1.1132300e2,
];

#[test]
fn forced_aperture_samples_keep_their_output() {
    use seiza_stacking::{
        ApertureGeometry, ApertureMaps, AperturePhotometryOptions, aperture_photometry,
    };
    let (width, height) = (96, 80);
    let data = (0..width * height)
        .map(|i| {
            let (x, y) = ((i % width) as f64, (i / width) as f64);
            (100.0 + 0.2 * x - 0.1 * y
                + ((i * 17 % 101) as f64 - 50.0) * 0.1
                + 400.0 * (-((x - 40.3).powi(2) + (y - 30.7).powi(2)) / 6.0).exp())
                as f32
        })
        .collect();
    let image = LinearImage::new(width, height, 1, data).unwrap();
    let mut mask = vec![0; width * height];
    mask[31 * width + 41] = 1;
    let mut clipped = vec![0; width * height];
    clipped[30 * width + 40] = 1;
    let uncertainty = vec![4.0; width * height];
    let mut options = AperturePhotometryOptions::new(ApertureGeometry::new(6.0, 10.0, 16.0));
    options.gain = Some(2.0);
    let mut summary = Vec::new();
    for maps in [
        ApertureMaps::default(),
        ApertureMaps {
            mask: Some(&mask),
            saturation: Some(&clipped),
            uncertainty: Some(&uncertainty),
        },
    ] {
        for r in aperture_photometry(
            &image,
            &[[40.3, 30.7], [2.3, 50.4], [70.2, 40.1], [-40.0, 20.0]],
            &options,
            &maps,
        )
        .unwrap()
        {
            summary.extend([
                r.flux.unwrap_or(-999.0),
                r.flux_error.unwrap_or(-999.0),
                r.background.unwrap_or(-999.0),
                r.aperture_sum.unwrap_or(-999.0),
                r.aperture_area,
                r.annulus_pixels as f64,
                f64::from(r.flags.saturated),
                f64::from(r.flags.missing_coverage),
                f64::from(r.flags.unusable),
            ]);
        }
    }
    check("FORCED_APERTURE", &summary, FORCED_APERTURE);
}
const FORCED_APERTURE: &[f64] = &[
    7.5711537e3,
    7.5300074e1,
    1.0483404e2,
    1.9427658e4,
    1.1309734e2,
    4.8900000e2,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    2.0497235e1,
    4.5895204e1,
    9.5214939e1,
    8.5059408e3,
    8.8885799e1,
    2.7900000e2,
    0.0000000e0,
    1.0000000e0,
    0.0000000e0,
    3.8338201e1,
    4.0837637e1,
    1.0993919e2,
    1.2472187e4,
    1.1309734e2,
    4.8900000e2,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    -9.9900000e2,
    -9.9900000e2,
    -9.9900000e2,
    -9.9900000e2,
    -0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    1.0000000e0,
    1.0000000e0,
    7.2046589e3,
    4.5387091e1,
    1.0483404e2,
    1.8956215e4,
    1.1209734e2,
    4.8900000e2,
    1.0000000e0,
    1.0000000e0,
    0.0000000e0,
    2.0497235e1,
    4.7932552e1,
    9.5214939e1,
    8.5059408e3,
    8.8885799e1,
    2.7900000e2,
    0.0000000e0,
    1.0000000e0,
    0.0000000e0,
    3.8338201e1,
    4.5039040e1,
    1.0993919e2,
    1.2472187e4,
    1.1309734e2,
    4.8900000e2,
    0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    -9.9900000e2,
    -9.9900000e2,
    -9.9900000e2,
    -9.9900000e2,
    -0.0000000e0,
    0.0000000e0,
    0.0000000e0,
    1.0000000e0,
    1.0000000e0,
];

/// A comet stack moves each frame by the comet's motion after registering
/// its stars: here two and a half pixels a minute, on frames a minute apart.
#[test]
fn a_comet_stack_keeps_its_output() {
    check_comet_stack(vec![(
        "DATE-AVG".into(),
        HeaderValue::String("2025-10-12T12:00:00".into()),
    )]);
}

#[test]
fn a_comet_stack_with_conflicting_reference_exposures_keeps_its_output() {
    check_comet_stack(vec![
        (
            "DATE-OBS".into(),
            HeaderValue::String("2025-10-12T11:59:45".into()),
        ),
        ("EXPTIME".into(), HeaderValue::Float(10.0)),
        ("XPOSURE".into(), HeaderValue::Float(30.0)),
    ]);
}

fn check_comet_stack(reference_headers: Vec<(String, HeaderValue)>) {
    let frame = |index: usize, headers| {
        let (dx, dy) = SHIFTS[index];
        let mut image = mono_field(dx, dy, 0.96 + 0.01 * index as f32, index);
        // The coma, moving against the stars.
        let (cx, cy) = (
            80.0 + dx + 2.0 * index as f32,
            70.0 + dy - 1.5 * index as f32,
        );
        for (pixel, value) in image.data.iter_mut().enumerate() {
            let r = ((pixel % WIDTH) as f32 - cx).hypot((pixel / WIDTH) as f32 - cy);
            *value += 500.0 / (1.0 + (r / 4.0).powi(2));
        }
        FitsFrame {
            image,
            headers,
            exposure_seconds: Some(30.0),
            bayer: None,
            source: None,
            bounds: None,
        }
    };
    let reference = frame(0, reference_headers);
    let track = seiza_stacking::CometTrack::from_rate(
        seiza_stacking::CometPosition {
            julian_date: reference.mid_exposure_julian_date().unwrap(),
            x: 80.0,
            y: 70.0,
        },
        120.0,
        -90.0,
    )
    .unwrap();
    let options = StackOptions {
        comet: Some(track),
        ..StackOptions::default()
    };
    let mut stacker = LiveStacker::new(reference, CalibrationMasters::default(), options).unwrap();
    for index in 1..SHIFTS.len() {
        let headers = vec![(
            "DATE-AVG".into(),
            HeaderValue::String(format!("2025-10-12T12:{index:02}:00")),
        )];
        admit(stacker.push(frame(index, headers)).unwrap());
    }
    let image = stacker.snapshot().unwrap().image;
    // The coma is where the reference has it.
    let nucleus = seiza_stacking::locate_nucleus(&image, (80.0, 70.0), 8.0).unwrap();
    assert!(
        (nucleus.0 - 80.0).hypot(nucleus.1 - 70.0) < 0.5,
        "{nucleus:?}"
    );
    check("COMET_STACK", &summary(&image), COMET_STACK);
}

const COMET_STACK: &[f64] = &[
    1.3914070e2,
    1.7693076e2,
    1.2981233e3,
    9.7229500e1,
    1.0034782e2,
    1.0267358e2,
    3.7554956e2,
    1.0616559e2,
    9.9494110e1,
    1.0819963e2,
    1.1309331e2,
    1.0618661e2,
    1.0644661e2,
    1.0029630e2,
    1.1253596e2,
    1.2463103e2,
    1.0743241e2,
    1.0694170e2,
    1.0141106e2,
    1.0666831e2,
    1.0815315e2,
    1.0791080e2,
    1.0826067e2,
    1.0089632e2,
    2.6944339e2,
    1.0612818e2,
    1.0739223e2,
    1.0934538e2,
];

/// A normal two-light stack with a known detector imprint beneath the stars.
/// The median response is one and the median measured pedestal-plus-sky is 400.
#[test]
fn detector_sky_on_an_integrated_reference_keeps_its_output() {
    let root = tempfile::tempdir().unwrap();
    let paths = [(0.0, 0.0), (2.0, 1.0)]
        .into_iter()
        .enumerate()
        .map(|(i, (dx, dy))| {
            let mut light = mono_field(dx, dy, 1.0, i);
            for pixel in &mut light.data {
                *pixel += 300.0;
            }
            for y in (0..HEIGHT).step_by(32) {
                for x in (0..WIDTH).step_by(32) {
                    light.data[y * WIDTH + x] = 400.0;
                }
            }
            for (index, pixel) in light.data.iter_mut().enumerate() {
                let x = (index % WIDTH) as f32;
                *pixel -= 50.0 * (1.0 - (x - 15.5) / 32.0).clamp(0.0, 1.0);
            }
            write_raw(&root, "light", i, light.data, "LIGHT")
        })
        .collect::<Vec<_>>();
    let options = StackOptions {
        normalization: NormalizationMode::None,
        rejection: RejectionMode::None,
        ..Default::default()
    };
    let flat = root.path().join("donor.fits");
    let response = LinearImage::new(
        WIDTH,
        HEIGHT,
        1,
        (0..WIDTH * HEIGHT)
            .map(|i| if i % WIDTH < 32 { 0.5 } else { 1.0 })
            .collect(),
    )
    .unwrap();
    write_processed_image_fits_f32(
        &flat,
        &response,
        &[],
        &[WriteHeaderCard::new("FLATNORM", HeaderValue::Logical(true))],
    )
    .unwrap();
    let session = seiza_stacking::FileCalibrationSession {
        flat: Some(flat),
        sky_flat_pedestal_adu: Some(300.0),
        ..Default::default()
    };
    let mut stack = LiveStacker::open_fits_sessions(&paths, &[session], &[0, 0], options).unwrap();
    assert_eq!(stack.view().accepted_frames, 1);
    admit(stack.push_fits(&paths[1]).unwrap());
    let image = stack.snapshot().unwrap().image;
    let checkpoint = root.path().join("ordinary.stack");
    stack.save_context(&checkpoint).unwrap();
    let stack = LiveStacker::open_context(&checkpoint).unwrap();
    assert_eq!(stack.report_context().frames.len(), 2);
    let replay = stack
        .reintegrate(&BatchStackOptions::default(), |_, _, _| {})
        .unwrap();
    for x in [8, 34, 88] {
        assert!(
            (replay.snapshot.image.data[70 * WIDTH + x] - image.data[70 * WIDTH + x]).abs() < 0.01
        );
    }
    let samples = [8, 34, 88].map(|x| f64::from(image.data[70 * WIDTH + x]));
    check(
        "normal detector sky",
        &samples,
        &[4.0183405e2, 4.0405328e2, 4.0476782e2],
    );
}

/// Multi-resolution fusion: a sharp, noisy master seeing only part of the
/// field and with a saturated star; a middling master on other levels; and
/// a broad, deep master at twice the grid's pixel size, put on the grid by
/// `FusionInput::prepare`. PSFs, shifts and levels are measured, and the
/// fusion is summarised with each input's levels, width, weight and filled
/// share.
#[test]
fn multiresolution_fusion_keeps_its_output() {
    use seiza_stacking::{FusionInput, FusionOptions, FusionPrepareOptions, NoiseSpectrum, fuse};
    const W: usize = 416;
    const H: usize = 352;
    // Stars on a grid wide enough that none crowds another, and a nebula.
    let mut stars = Vec::new();
    for row in 0..7 {
        for column in 0..9 {
            let i = row * 9 + column;
            let x = 30.0 + 44.5 * column as f64 + 0.31 * (i % 3) as f64;
            let y = 30.0 + 48.5 * row as f64 + 0.17 * (i % 5) as f64;
            stars.push((x, y, 2.0e3 * 100.0_f64.powf(((i * 13) % 63) as f64 / 62.0)));
        }
    }
    // The scene through a Gaussian of `fwhm` grid pixels, sampled on
    // pixels `scale` grid pixels wide, `w` by `h` of them.
    let render = |fwhm: f64, scale: f64, w: usize, h: usize| -> Vec<f32> {
        let s2 = (fwhm / 2.354_820_045).powi(2);
        let mut out = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let (gx, gy) = (
                    (x as f64 + 0.5) * scale - 0.5,
                    (y as f64 + 0.5) * scale - 0.5,
                );
                let mut value = 100.0
                    + 60.0
                        * (-((gx - 220.0).powi(2) + (gy - 170.0).powi(2))
                            / (2.0 * (50.0 * 50.0 + s2)))
                            .exp();
                for &(sx, sy, flux) in &stars {
                    let r2 = (gx - sx).powi(2) + (gy - sy).powi(2);
                    if r2 < 900.0 {
                        value += flux * scale * scale / (2.0 * std::f64::consts::PI * s2)
                            * (-r2 / (2.0 * s2)).exp();
                    }
                }
                out[y * w + x] = value as f32;
            }
        }
        out
    };
    let noisy = |mut data: Vec<f32>, w: usize, h: usize, sigma: f64, seed: u64| {
        let noise = NoiseSpectrum::white(&[sigma])
            .unwrap()
            .realize(w, h, seed)
            .unwrap();
        for (v, n) in data.iter_mut().zip(&noise.data) {
            *v += n;
        }
        LinearImage::new(w, h, 1, data).unwrap()
    };

    // Sharp: only the left three quarters, one star saturated.
    let mut sharp = noisy(render(2.6, 1.0, W, H), W, H, 3.0, 1);
    let level = 2500.0_f32;
    let mut clipped = vec![false; W * H];
    for (i, value) in sharp.data.iter_mut().enumerate() {
        if i % W >= 3 * W / 4 {
            *value = f32::NAN;
        } else if *value >= level {
            *value = level;
            clipped[i] = true;
        }
    }
    let mut sharp = FusionInput::new(sharp, NoiseSpectrum::white(&[3.0]).unwrap());
    sharp.clipped = clipped;
    // Middling, on other levels.
    let mut middle = noisy(render(4.2, 1.0, W, H), W, H, 1.5, 2);
    for value in &mut middle.data {
        *value = 0.5 * *value + 10.0;
    }
    let middle = FusionInput::new(middle, NoiseSpectrum::white(&[0.75]).unwrap());
    // Broad and deep, at 2 grid pixels a pixel.
    let (nw, nh) = (W / 2, H / 2);
    let native = noisy(render(6.5, 2.0, nw, nh), nw, nh, 2.0, 3);
    let centre = |w: usize, h: usize| ((w as f64 - 1.0) / 2.0, (h as f64 - 1.0) / 2.0);
    let from =
        seiza::Wcs::from_center_scale_rotation((150.0, 30.0), centre(nw, nh), 2.0, 0.0, false);
    let to = seiza::Wcs::from_center_scale_rotation((150.0, 30.0), centre(W, H), 1.0, 0.0, false);
    let broad = FusionInput::prepare(
        &native,
        &from,
        &to,
        W,
        H,
        &FusionPrepareOptions {
            seed: 7,
            ..FusionPrepareOptions::default()
        },
    )
    .unwrap();
    let inputs = [sharp, middle, broad];

    let summarise = |inputs: &[FusionInput]| {
        let fused = fuse(inputs, &FusionOptions::default()).unwrap();
        let mut actual = summary(&fused.image);
        for input in &fused.report.inputs {
            actual.extend([
                input.gain[0],
                input.offset[0],
                input.fwhm[0],
                input.weight[0],
                input.filled,
            ]);
        }
        actual
    };
    check(
        "MULTIRESOLUTION_FUSION",
        &summarise(&inputs),
        MULTIRESOLUTION_FUSION,
    );

    // The broad master as a mosaic whose panels differ in depth.
    let depth = LinearImage::new(4, 2, 1, vec![1.0, 4.0, 4.0, 9.0, 4.0, 4.0, 16.0, 1.0]).unwrap();
    let [sharp, middle, _] = inputs;
    let mosaic = FusionInput::prepare(
        &native,
        &from,
        &to,
        W,
        H,
        &FusionPrepareOptions {
            seed: 7,
            depth: Some(&depth),
            ..FusionPrepareOptions::default()
        },
    )
    .unwrap();
    check(
        "UNEVEN_DEPTH_FUSION",
        &summarise(&[sharp, middle, mosaic]),
        UNEVEN_DEPTH_FUSION,
    );
}

const UNEVEN_DEPTH_FUSION: &[f64] = &[
    1.3133116e2,
    2.8759521e2,
    1.0401542e4,
    9.8549202e1,
    9.9561478e1,
    1.0062925e2,
    1.0026207e2,
    9.9952187e1,
    9.8569099e1,
    1.0203521e2,
    1.1971525e2,
    1.0474966e2,
    1.0068737e2,
    9.9410538e1,
    1.3900668e2,
    9.0859607e2,
    1.5602258e2,
    1.0051016e2,
    9.8328316e1,
    1.0080091e2,
    1.1253133e2,
    1.0349940e2,
    1.0325686e2,
    1.0121663e2,
    1.0332773e2,
    9.9835007e1,
    1.0177099e2,
    9.9665695e1,
    1.0000000e0,
    0.0000000e0,
    2.6160395e0,
    3.6600294e-1,
    7.7977491e-1,
    1.9992238e0,
    -1.9946997e1,
    4.1770038e0,
    5.7469914e-1,
    0.0000000e0,
    9.9702756e-1,
    2.5520635e-1,
    6.5309666e0,
    5.9297913e-2,
    8.2167832e-2,
];

const MULTIRESOLUTION_FUSION: &[f64] = &[
    1.3294614e2,
    2.9619203e2,
    1.0759766e4,
    9.8666496e1,
    9.9581322e1,
    1.0081674e2,
    1.0026414e2,
    1.0005904e2,
    9.8624481e1,
    1.0200114e2,
    1.1973590e2,
    1.0473753e2,
    1.0058727e2,
    9.9370193e1,
    1.6253207e2,
    9.0737878e2,
    1.5083879e2,
    1.0054292e2,
    9.8343224e1,
    1.0076048e2,
    1.1254949e2,
    1.0346516e2,
    1.0275067e2,
    1.0120866e2,
    1.0329015e2,
    9.9959183e1,
    1.0184168e2,
    9.9915649e1,
    1.0000000e0,
    0.0000000e0,
    2.6160395e0,
    3.5472566e-1,
    7.7977491e-1,
    1.9992238e0,
    -1.9946997e1,
    4.1770038e0,
    5.5699152e-1,
    0.0000000e0,
    9.9702755e-1,
    2.5520658e-1,
    6.5309666e0,
    8.8282816e-2,
    8.2167832e-2,
];

/// Fusion of masters with no field in common to all: a broad one sees
/// everything, a sharp one the left and a middling one, on other levels and
/// off by a fraction of a pixel, the right. PSFs are given, so each input
/// is only registered and levelled, through the broad one where it must be.
#[test]
fn fusion_without_a_common_field_keeps_its_output() {
    use seiza_stacking::{FusionInput, FusionOptions, FusionPsf, NoiseSpectrum, fuse};
    const SIZE: usize = 416;
    let input = |fwhm: f64, shift: (f64, f64), columns: std::ops::Range<usize>, seed: u64| {
        let s2 = (fwhm / 2.354_820_045).powi(2);
        let noise = NoiseSpectrum::white(&[1.0]).unwrap();
        let mut data = noise.realize(SIZE, SIZE, seed).unwrap().data;
        for (i, value) in data.iter_mut().enumerate() {
            if !columns.contains(&(i % SIZE)) {
                *value = f32::NAN;
                continue;
            }
            let (x, y) = ((i % SIZE) as f64 - shift.0, (i / SIZE) as f64 - shift.1);
            let nebula =
                60.0 * (-((x - 220.0).powi(2) + (y - 170.0).powi(2)) / (2.0 * (2500.0 + s2))).exp();
            // Stars on a grid wide enough that none crowds another.
            let column = ((x - 30.0) / 44.5).round().clamp(0.0, 8.0);
            let row = ((y - 30.0) / 48.5).round().clamp(0.0, 7.0);
            let flux =
                2.0e3 * 100.0_f64.powf(((row * 9.0 + column) as usize * 13 % 72) as f64 / 71.0);
            let r2 = (x - 30.0 - 44.5 * column).powi(2) + (y - 30.0 - 48.5 * row).powi(2);
            let star = flux / (2.0 * std::f64::consts::PI * s2) * (-r2 / (2.0 * s2)).exp();
            *value += (100.0 + nebula + star) as f32;
        }
        let image = LinearImage::new(SIZE, SIZE, 1, data).unwrap();
        let mut input = FusionInput::new(image, noise);
        input.psf = Some(FusionPsf::gaussian(fwhm, 1).unwrap());
        input
    };
    let mut middling = input(4.0, (0.6, -0.4), 221..SIZE, 3);
    for value in &mut middling.image.data {
        *value = 0.5 * *value + 10.0;
    }
    middling.noise = NoiseSpectrum::white(&[0.5]).unwrap();
    let inputs = [
        input(6.0, (0.0, 0.0), 0..SIZE, 1),
        input(3.0, (0.0, 0.0), 0..195, 2),
        middling,
    ];

    let fused = fuse(&inputs, &FusionOptions::default()).unwrap();
    let mut actual = summary(&fused.image);
    for input in &fused.report.inputs {
        actual.extend([
            input.gain[0],
            input.offset[0],
            input.shift_x,
            input.shift_y,
            input.weight[0],
            input.filled,
        ]);
    }
    check(
        "FUSION_WITHOUT_A_COMMON_FIELD",
        &actual,
        FUSION_WITHOUT_A_COMMON_FIELD,
    );
}

const FUSION_WITHOUT_A_COMMON_FIELD: &[f64] = &[
    1.2366812e2,
    2.1438210e2,
    8.7172178e3,
    9.9134239e1,
    1.0018118e2,
    1.0118737e2,
    1.0042115e2,
    9.9616714e1,
    1.0063522e2,
    1.0396530e2,
    1.2882726e2,
    1.0727598e2,
    1.0052807e2,
    1.0040778e2,
    1.0439637e2,
    1.4441507e2,
    1.1154872e2,
    1.0063754e2,
    9.9185539e1,
    1.0007676e2,
    1.0109315e2,
    1.0011469e2,
    1.0019434e2,
    1.0135397e2,
    1.0004994e2,
    1.0082273e2,
    9.9581184e1,
    9.9134468e1,
    1.0000000e0,
    0.0000000e0,
    -7.7268884e-2,
    -3.0508961e-3,
    1.3742831e-1,
    0.0000000e0,
    9.9982391e-1,
    3.0957950e-2,
    0.0000000e0,
    0.0000000e0,
    5.4990687e-1,
    9.9038462e-1,
    1.9889315e0,
    -1.9355667e1,
    -7.0651554e-1,
    3.6953261e-1,
    3.1266483e-1,
    9.9038462e-1,
];

#[test]
fn weak_panel_start_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let mut paths = lens_panels(
        &directory,
        (0.02, 0.004),
        5.0,
        4000,
        1,
        (&[0, 300, 600], 1),
        0.58,
    );
    // The last panel still registers, but its first exposure has too
    // few reliable pairs in the overlap to constrain the shared lens.
    let mut frame = FitsFrame::open(&paths[4]).unwrap();
    for (i, value) in frame.image.data.iter_mut().enumerate() {
        *value = 100.0 + (*value - 100.0) * 0.05 + noise(i, 4, 5.0);
    }
    paths[4] = directory.path().join("sparse.fits");
    write_processed_image_fits_f32(&paths[4], &frame.image, &frame.headers, &[]).unwrap();
    let mut options = StackOptions::default();
    options.acceptance.minimum_overlap_fraction = 0.05;
    let plan = |paths: &[PathBuf]| {
        LiveStacker::with_expanding_reference(
            paths,
            CalibrationMasters::default(),
            options.clone(),
            usize::MAX,
            |_, _, _, _| Continue::Yes,
        )
        .unwrap()
    };
    // No other panel can stand in for the missing sibling.
    let original = plan(&paths[..5]);
    assert!(original.expanded_lens().is_none());
    assert!(
        original
            .expansion_planning_notes()
            .iter()
            .any(|note| note.contains("panel start 3") && note.contains("needs 30"))
    );
    let mut stacker = plan(&paths);
    assert!(stacker.expanded_lens().unwrap().overlap_rms_pixels.unwrap() < 0.1);
    assert!(
        stacker
            .expansion_planning_notes()
            .iter()
            .any(|note| note.contains("sparse.fits") && note.contains("lens-2-1.fits"))
    );
    for path in paths {
        assert!(
            matches!(
                stacker.push_fits(&path).unwrap(),
                FrameDisposition::Accepted(_)
            ),
            "lost {}",
            path.display()
        );
    }
    let mut snapshot = stacker.snapshot().unwrap();
    for p in &mut snapshot.image.data {
        if !p.is_finite() {
            *p = 0.0;
        }
    }
    let mut fingerprint = summary(&snapshot.image);
    fingerprint.push(f64::from(snapshot.accepted_frames));
    check("WEAK_PANEL", &fingerprint, WEAK_PANEL);
}

const WEAK_PANEL: &[f64] = &[
    1.0245121e2,
    1.2033390e2,
    4.1541455e3,
    0.0000000e0,
    1.0947534e2,
    1.0802146e2,
    9.9570953e1,
    0.0000000e0,
    0.0000000e0,
    1.0058233e2,
    9.7796631e1,
    1.0116544e2,
    0.0000000e0,
    0.0000000e0,
    2.0001968e2,
    1.0028112e2,
    1.0619945e2,
    0.0000000e0,
    0.0000000e0,
    9.7957932e1,
    1.2825012e2,
    9.9015610e1,
    0.0000000e0,
    1.0042703e2,
    1.0406981e2,
    1.0082256e2,
    9.9333527e1,
    9.9874657e1,
    6.0000000e0,
];

/// At the far panel a cubic misses by 0.022 px, formerly discarding the whole lens fit.
#[test]
fn wide_mosaic_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = lens_panels(
        &directory,
        (0.02, 0.004),
        5.0,
        4000,
        1,
        (&[0, 300, 600], 1),
        0.58,
    );
    let mut options = StackOptions::default();
    options.acceptance.minimum_overlap_fraction = 0.05;
    let mut stacker = LiveStacker::with_expanding_reference(
        &paths,
        CalibrationMasters::default(),
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    let lens = stacker
        .expanded_lens()
        .expect("wide field needs lens correction");
    assert!(lens.overlap_rms_pixels.unwrap() < 0.1);
    let grid = lens.sensor_regions.unwrap();
    assert!(grid.iter().any(Option::is_some));
    assert!(
        grid.iter()
            .flatten()
            .all(|cell| cell.pairs >= 12 && cell.panels > 0)
    );
    let notes = stacker.expansion_planning_notes();
    assert!(
        notes
            .iter()
            .any(|note| note.contains("Worst supported region"))
    );
    assert!(
        notes
            .iter()
            .any(|note| note.contains("background matching is off"))
    );
    let mut highest = 0;
    for path in paths {
        let FrameDisposition::Accepted(d) = stacker.push_fits(&path).unwrap() else {
            panic!("wide mosaic lost {}", path.display());
        };
        highest = highest.max(d.mapping.warp().map_or(0, |w| w.order()));
    }
    let mut snapshot = stacker.snapshot().unwrap();
    for p in &mut snapshot.image.data {
        if !p.is_finite() {
            *p = 0.0;
        }
    }
    let mut fingerprint = summary(&snapshot.image);
    fingerprint.extend([f64::from(highest), f64::from(snapshot.accepted_frames)]);
    check("WIDE_MOSAIC", &fingerprint, WIDE_MOSAIC);
}

const WIDE_MOSAIC: &[f64] = &[
    1.0594134e2,
    1.2828123e2,
    4.1567705e3,
    0.0000000e0,
    1.3045914e2,
    1.0123427e2,
    9.8115463e1,
    0.0000000e0,
    0.0000000e0,
    9.9896774e1,
    9.8376694e1,
    1.0000179e2,
    0.0000000e0,
    0.0000000e0,
    1.2373555e2,
    1.8960596e2,
    1.0054781e2,
    0.0000000e0,
    0.0000000e0,
    1.4644472e2,
    1.1636014e2,
    9.9863159e1,
    0.0000000e0,
    1.0116950e2,
    1.0087463e2,
    9.7866936e1,
    1.1206102e2,
    9.9712502e1,
    4.0000000e0,
    6.0000000e0,
];

/// The last two exposures straddle the first two panels. A registration
/// fitted to one panel must not extrapolate across the other.
#[test]
fn a_frame_spanning_two_lens_panels_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = lens_panels(
        &directory,
        (0.02, 0.004),
        5.0,
        4000,
        1,
        (&[0, 300, 600, 150], 1),
        1.0,
    );
    let mut options = StackOptions::default();
    options.acceptance.minimum_overlap_fraction = 0.05;
    options.acceptance.maximum_scale_deviation = 0.1;
    let mut stacker = LiveStacker::with_expanding_reference(
        &paths,
        CalibrationMasters::default(),
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    assert!(stacker.expanded_lens().is_some());
    let mut fingerprint = vec![];
    for path in paths {
        let FrameDisposition::Accepted(d) = stacker.push_fits(path).unwrap() else {
            panic!("lost a panel");
        };
        fingerprint.extend([d.registration_rms_pixels, d.matched_stars as f64]);
    }
    check("SPANNING", &fingerprint, SPANNING);
}

const SPANNING: &[f64] = &[
    0.0000000e0,
    7.6700000e2,
    4.6996376e-2,
    7.0700000e2,
    5.3681022e-2,
    4.0900000e2,
    4.6969659e-2,
    5.9900000e2,
    5.3288650e-2,
    2.2900000e2,
    5.5067559e-2,
    7.8500000e2,
    4.7693464e-2,
    7.2700000e2,
    4.6857943e-2,
    7.2500000e2,
];

/// The last pointing straddles two panels. Projected bounds are larger
/// than the sensor, enough to change which panel shares the most pixels.
#[test]
fn reopened_panel_matching_keeps_its_output() {
    let directory = tempfile::tempdir().unwrap();
    let paths = lens_panels(
        &directory,
        (0.02, 0.004),
        5.0,
        4000,
        1,
        (&[0, 300, 600, 140], 1),
        1.0,
    );
    let mut options = StackOptions {
        match_mosaic_backgrounds: true,
        ..StackOptions::default()
    };
    options.acceptance.minimum_overlap_fraction = 0.05;
    options.acceptance.maximum_scale_deviation = 0.1;
    let mut stacker = LiveStacker::with_expanding_reference(
        &paths,
        CalibrationMasters::default(),
        options,
        usize::MAX,
        |_, _, _, _| Continue::Yes,
    )
    .unwrap();
    for path in paths {
        assert!(matches!(
            stacker.push_fits(path).unwrap(),
            FrameDisposition::Accepted(_)
        ));
    }
    let context = directory.path().join("matched.seiza-stack");
    stacker.save_context(&context).unwrap();
    let reopened = LiveStacker::open_context(&context).unwrap();
    let integrate = |s: &LiveStacker| {
        s.reintegrate(&BatchStackOptions::default(), |_, _, _| {})
            .unwrap()
            .snapshot
            .image
    };
    let fresh = integrate(&stacker);
    let resumed = integrate(&reopened);
    assert_eq!((fresh.width, fresh.height), (resumed.width, resumed.height));
    assert!(
        fresh
            .data
            .iter()
            .map(|v| v.to_bits())
            .eq(resumed.data.iter().map(|v| v.to_bits()))
    );
    check("REOPENED_MATCHING", &summary(&resumed), REOPENED_MATCHING);
}
const REOPENED_MATCHING: &[f64] = &[
    1.1536265e2,
    1.3228594e2,
    4.2144062e3,
    9.9001183e1,
    1.0338168e2,
    1.0040903e2,
    1.1876595e2,
    9.6652328e1,
    1.0085294e2,
    9.9350090e1,
    1.0025576e2,
    1.5907413e2,
    1.0294905e2,
    1.0038003e2,
    1.0075015e2,
    1.0475294e2,
    1.0122382e2,
    1.0047228e2,
    9.9482635e1,
    9.8714302e1,
    1.0162198e2,
    1.0114068e2,
    1.0434230e2,
    1.1231204e2,
    1.0172519e2,
    1.0031838e2,
    1.0116974e2,
    9.8455948e1,
];
