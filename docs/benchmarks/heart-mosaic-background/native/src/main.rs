mod replay;
use seiza_stacking::{
    FitsFrame, GpuOptions, RegisteredFrameMapping, Registrar, RegistrationOptions,
};
use serde::Deserialize;
use serde_json::json;
use std::{
    error::Error as StdError,
    fs,
    path::{Path, PathBuf},
};

type Run<T> = std::result::Result<T, Box<dyn StdError>>;

#[derive(Deserialize)]
struct Frame {
    path: PathBuf,
    panel: usize,
    weight: Vec<f32>,
    mapping: Option<RegisteredFrameMapping>,
}

#[derive(Deserialize)]
struct Job {
    frames: Vec<Frame>,
    reference: PathBuf,
    bias: Option<PathBuf>,
    dark: Option<PathBuf>,
    pedestal: Option<f32>,
    #[serde(default)]
    mean_blocks: bool,
    flats: Vec<Option<PathBuf>>,
}

fn cpu() -> GpuOptions {
    GpuOptions {
        enabled: false,
        ..Default::default()
    }
}

fn align(job: &Job, output: &Path) -> Run<()> {
    let reference = FitsFrame::open(&job.reference)?;
    let options = RegistrationOptions {
        maximum_drift_fraction: 1.0,
        triangle_stars: 36,
        ..Default::default()
    };
    let registrar = Registrar::new_with_gpu(&reference.image, options, &cpu())?;
    let mut records = Vec::new();
    for frame in &job.frames {
        let source = FitsFrame::open(&frame.path)?;
        let result = match registrar.register(&source.image) {
            Ok(r) => r,
            Err(e) => {
                records.push(json!({"rejected":e.to_string()}));
                continue;
            }
        };
        if result.matched_stars < 15 || result.rms_error_pixels > 1.5 {
            records.push(json!({"rejected":"registration quality","stars":result.matched_stars,"rms":result.rms_error_pixels}));
            continue;
        }
        records.push(json!({"transform": result.transform, "warp": result.warp, "stars":result.matched_stars, "rms":result.rms_error_pixels}));
    }
    fs::write(output, serde_json::to_vec(&records)?)?;
    Ok(())
}

fn main() -> Run<()> {
    let args: Vec<_> = std::env::args_os().collect();
    if !matches!(
        (args.get(1).and_then(|x| x.to_str()), args.len()),
        (Some("align" | "verify-heart-sessions"), 4) | (Some("stack"), 5)
    ) {
        return Err("usage: align JOB OUTPUT, verify-heart-sessions JOB OUTPUT, or stack JOB ARM OUTPUT_DIRECTORY".into());
    }
    let job: Job = serde_json::from_slice(&fs::read(&args[2])?)?;
    match args[1].to_str() {
        Some("align") => align(&job, Path::new(&args[3])),
        Some("verify-heart-sessions") => replay::verify_heart_sessions(&job, Path::new(&args[3])),
        Some("stack") => replay::run(
            &job,
            serde_json::from_slice(&fs::read(&args[3])?)?,
            Path::new(&args[4]),
        ),
        _ => Err("expected align or stack".into()),
    }
}
