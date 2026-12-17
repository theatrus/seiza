//! Driving external image-processing CLIs on stacked images.
//!
//! The first supported tool family is RC-Astro's `rc-astro` multi-tool
//! (BlurXTerminator `bxt`, StarXTerminator `sxt`, NoiseXTerminator `nxt`).
//! The CLI publishes a machine-readable contract: `rc-astro <tool> --json`
//! prints a schema document naming every parameter with its flag, type,
//! range, and default, plus the license state; a processing run under
//! `--json` emits NDJSON events (progress, per-file save status, warnings,
//! errors) on stdout. Parameter names and even flags change between CLI
//! builds (`--stars` vs `--difference`, `--nsr` vs `--nsd`), so everything
//! here resolves flags from the live schema instead of hard-coding them —
//! the same approach RC-Astro's own integration guide asks hosts to take.
//!
//! A tool consumes an image file and writes one or more image files:
//! [`RcAstroCli::run_on_file`] works at that level, and
//! [`RcAstroCli::process_image`] round-trips a [`LinearImage`] through a
//! temporary 32-bit-float FITS. StarXTerminator's optional stars output
//! (the original minus the starless result) comes back as a sidecar image
//! so a caller can stretch starless and stars independently.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use seiza_fits::HeaderValue;

use crate::CancelSignal;
use crate::exchange::Exchange;
use crate::fits::{FitsFrame, write_processed_image_fits_f32};
use crate::image::LinearImage;
use crate::{Error, Result};

/// The subcommands `rc-astro` offers for image processing.
pub const RC_ASTRO_TOOLS: [&str; 3] = ["bxt", "sxt", "nxt"];

/// The exchange bit depth for every run. Linear stacked data loses precision
/// below 32-bit float, and the tools accept it on every platform.
const EXCHANGE_DEPTH: &str = "32F";

/// How long a child may stay completely silent before the run is killed.
/// The tools emit progress events about once a second while working; the
/// legitimate silent phase is a first-run ML model download, which
/// `rc-astro download-models` handles ahead of time.
const SILENCE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);

/// Kills the child on drop, so an early return or unwind never leaves the
/// tool computing in the background. `take` disarms it for the normal wait.
struct ChildGuard(Option<std::process::Child>);

impl ChildGuard {
    fn inner(&mut self) -> &mut std::process::Child {
        self.0.as_mut().expect("child not yet taken")
    }

    fn take(&mut self) -> std::process::Child {
        self.0.take().expect("child not yet taken")
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// A handle on an installed `rc-astro` executable.
#[derive(Debug, Clone)]
pub struct RcAstroCli {
    executable: PathBuf,
    host: String,
}

/// One tool's live contract, read from `rc-astro <tool> --json`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ExternalToolSchema {
    /// Contract version of the document (v3 through v6 are known).
    pub schema_version: u32,
    /// The CLI's own version, e.g. "2.6.6". Part of any cache key: a CLI
    /// upgrade can change the output for identical inputs.
    pub cli_version: String,
    /// The subcommand, e.g. "sxt".
    pub key: String,
    /// Human name, e.g. "RC-Astro StarXTerminator".
    pub name: String,
    /// The neural-network model generation the run will use. Cache-key
    /// material for the same reason as `cli_version`.
    pub ml_version: Option<i64>,
    /// Whether the product reported a valid license. An unlicensed run
    /// would fail with exit code 77; refusing early gives a better message.
    pub licensed: bool,
    /// The license line as the CLI printed it, for display.
    pub license_message: Option<String>,
    /// Every parameter the document describes, GUI-only ones included.
    pub parameters: Vec<ExternalToolParameter>,
}

/// One schema parameter.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ExternalToolParameter {
    /// Stable-ish name used to request a value, e.g. "stars".
    pub name: String,
    /// The CLI flag, absent for GUI-only parameters.
    pub flag: Option<String>,
    /// Display label, e.g. "Generate Star Image".
    pub label: String,
    /// Display description.
    pub description: String,
    /// Type, default, and range.
    pub kind: ExternalParameterKind,
}

/// A parameter's type with its default and range.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ExternalParameterKind {
    /// A float with an inclusive range.
    Float {
        /// Value used when the parameter is not requested.
        default: f64,
        /// Smallest accepted value.
        min: f64,
        /// Largest accepted value.
        max: f64,
    },
    /// An on/off switch. The flag is emitted only when the value is true.
    Bool {
        /// Value used when the parameter is not requested.
        default: bool,
    },
    /// An integer with an inclusive range.
    Int {
        /// Value used when the parameter is not requested.
        default: i64,
        /// Smallest accepted value.
        min: i64,
        /// Largest accepted value.
        max: i64,
    },
}

/// A requested parameter value, matched against the schema by name.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(untagged)]
pub enum ExternalParameterValue {
    /// For [`ExternalParameterKind::Bool`] parameters.
    Bool(bool),
    /// For [`ExternalParameterKind::Int`] parameters.
    Int(i64),
    /// For [`ExternalParameterKind::Float`] parameters.
    Float(f64),
}

/// What to run: a tool, its parameter values, and the compute device.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ExternalToolRequest {
    /// The subcommand, e.g. "sxt". Must match the schema's `key`.
    pub tool: String,
    /// Parameter values by schema name. Anything absent keeps the tool's
    /// default. An unknown or GUI-only name is refused before spawning.
    pub parameters: Vec<(String, ExternalParameterValue)>,
    /// Compute device: "auto", "cpu", "gpu", or "gpuN". None uses the
    /// tool's saved default.
    pub device: Option<String>,
}

/// What a run produced.
#[derive(Debug, Clone)]
pub struct ExternalToolRun {
    /// The requested output file.
    pub primary: PathBuf,
    /// Extra files the tool wrote beside the output — StarXTerminator's
    /// stars image when "stars" was requested.
    pub sidecars: Vec<PathBuf>,
    /// The compute device the tool reported using, e.g. "cpu".
    pub device: Option<String>,
    /// Warning messages from the event stream.
    pub warnings: Vec<String>,
}

/// A [`LinearImage`] round trip through a tool.
#[derive(Debug, Clone)]
pub struct ProcessedStackImage {
    /// The processed image, same dimensions and channel count as the input.
    pub image: LinearImage,
    /// StarXTerminator's stars image when one was produced.
    pub stars: Option<LinearImage>,
    /// The compute device the tool reported using.
    pub device: Option<String>,
    /// Warning messages from the event stream.
    pub warnings: Vec<String>,
}

fn external_error(tool: &str, message: impl Into<String>) -> Error {
    Error::ExternalTool {
        tool: tool.to_string(),
        message: message.into(),
    }
}

impl RcAstroCli {
    /// Use the `rc-astro` found on `PATH`, if any.
    pub fn locate() -> Option<Self> {
        let path = std::env::var_os("PATH")?;
        for directory in std::env::split_paths(&path) {
            for name in ["rc-astro", "rc-astro.exe"] {
                let candidate = directory.join(name);
                if candidate.is_file() {
                    return Some(Self::with_executable(candidate));
                }
            }
        }
        None
    }

    /// Use a specific executable. A relative path is made absolute now:
    /// the child runs with its working directory changed, under which a
    /// relative program path resolves unpredictably.
    pub fn with_executable(executable: impl Into<PathBuf>) -> Self {
        let executable = executable.into();
        let executable = std::path::absolute(&executable).unwrap_or(executable);
        Self {
            executable,
            host: format!("seiza-stacking-{}", env!("CARGO_PKG_VERSION")),
        }
    }

    /// Identify the integrating application to RC-Astro support (their
    /// `--host` option). Include a version, e.g. "psf-guard-0.8.0".
    pub fn with_host(mut self, host: impl Into<String>) -> Self {
        self.host = host.into();
        self
    }

    /// The executable this handle runs.
    pub fn executable(&self) -> &Path {
        &self.executable
    }

    /// Read one tool's live contract: `rc-astro <tool> --json`.
    pub fn tool_schema(&self, tool: &str) -> Result<ExternalToolSchema> {
        let output = tool_command(&self.executable)
            .arg(tool)
            .arg("--json")
            .stdin(Stdio::null())
            .output()
            .map_err(|error| external_error(tool, format!("could not run rc-astro: {error}")))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stderr = stderr.trim();
            return Err(external_error(
                tool,
                format!(
                    "schema request exited with {}{}",
                    output.status,
                    if stderr.is_empty() {
                        String::new()
                    } else {
                        format!(": {stderr}")
                    }
                ),
            ));
        }
        let document: serde_json::Value = serde_json::from_slice(&output.stdout)
            .map_err(|error| external_error(tool, format!("schema is not JSON: {error}")))?;
        parse_schema(tool, &document)
    }

    /// Run a tool on `input`, writing `output` (and possibly sidecars
    /// beside it). Progress arrives as a fraction in `0.0..=1.0`.
    pub fn run_on_file(
        &self,
        schema: &ExternalToolSchema,
        request: &ExternalToolRequest,
        input: &Path,
        output: &Path,
        cancel: Option<&CancelSignal>,
        progress: &mut dyn FnMut(f32),
    ) -> Result<ExternalToolRun> {
        require_license(schema, &request.tool)?;
        // The child runs from the executable's directory (the layout some
        // builds expect for finding models), so both paths must be absolute.
        let input = std::path::absolute(input)
            .map_err(|error| external_error(&request.tool, format!("input path: {error}")))?;
        let output = std::path::absolute(output)
            .map_err(|error| external_error(&request.tool, format!("output path: {error}")))?;
        let arguments = build_arguments(schema, request, &self.host, &[input.as_path()], &output)?;
        let events = self.run_tool(&request.tool, &arguments, cancel, progress)?;
        if !output.is_file() {
            return Err(external_error(
                &request.tool,
                format!("reported success but wrote no {}", output.display()),
            ));
        }

        let sidecars = sidecars_beside(&output, &events.outputs);
        Ok(ExternalToolRun {
            primary: output,
            sidecars,
            device: events.device,
            warnings: events.warnings,
        })
    }

    /// Run a tool on many files in one start of the CLI, which loads its
    /// model once for all of them: far quicker than one
    /// [`Self::run_on_file`] per file when there are many small images.
    ///
    /// Each output goes into `output_directory` (created if missing) under
    /// the CLI's own name, `<input stem>-<tool>.<input extension>`, with its
    /// sidecars beside it. The runs come back in the order of `inputs`.
    /// Progress is over the whole batch. Two inputs with the same file
    /// stem, a name holding a wildcard (`*` or `?`, which the CLI would
    /// expand), and an output that would overwrite an input are refused
    /// before the CLI starts; an input the CLI wrote nothing for fails the
    /// batch.
    pub fn run_on_files(
        &self,
        schema: &ExternalToolSchema,
        request: &ExternalToolRequest,
        inputs: &[&Path],
        output_directory: &Path,
        cancel: Option<&CancelSignal>,
        progress: &mut dyn FnMut(f32),
    ) -> Result<Vec<ExternalToolRun>> {
        require_license(schema, &request.tool)?;
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let refuse = |message: String| Error::ExternalToolRefused {
            tool: request.tool.clone(),
            message,
        };
        let mut absolute_inputs: Vec<PathBuf> = Vec::with_capacity(inputs.len());
        let mut stems: Vec<String> = Vec::with_capacity(inputs.len());
        for input in inputs {
            let input = std::path::absolute(input)
                .map_err(|error| external_error(&request.tool, format!("input path: {error}")))?;
            let name = input
                .file_name()
                .and_then(|name| name.to_str())
                .ok_or_else(|| refuse(format!("{} has no file name", input.display())))?;
            if name.contains(['*', '?']) {
                return Err(refuse(format!(
                    "{name} holds a wildcard, which rc-astro would expand"
                )));
            }
            let stem = input
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or(name);
            // Outputs are named by stem alone, so two inputs sharing one
            // would write the same file. Case is folded for Windows and macOS.
            let folded = stem.to_lowercase();
            if stems.contains(&folded) {
                return Err(refuse(format!(
                    "two inputs are named {stem}, and their outputs would share one name"
                )));
            }
            stems.push(folded);
            absolute_inputs.push(input);
        }
        std::fs::create_dir_all(output_directory).map_err(|error| {
            external_error(
                &request.tool,
                format!("could not create {}: {error}", output_directory.display()),
            )
        })?;
        let output_directory = std::path::absolute(output_directory)
            .map_err(|error| external_error(&request.tool, format!("output directory: {error}")))?;
        let primaries: Vec<PathBuf> = absolute_inputs
            .iter()
            .map(|input| output_directory.join(batch_output_name(input, &request.tool)))
            .collect();
        for primary in &primaries {
            if let Some(input) = absolute_inputs
                .iter()
                .find(|input| crate::paths::paths_refer_to_same_file(input, primary))
            {
                return Err(refuse(format!(
                    "the output {} would overwrite the input {}",
                    primary.display(),
                    input.display()
                )));
            }
        }

        let input_paths: Vec<&Path> = absolute_inputs.iter().map(PathBuf::as_path).collect();
        let arguments =
            build_arguments(schema, request, &self.host, &input_paths, &output_directory)?;
        let events = self.run_tool(&request.tool, &arguments, cancel, progress)?;

        // The CLI reports each input's outputs in turn, its primary first:
        // whatever follows a primary, up to the next one, is its sidecars.
        let mut reported: Vec<Vec<PathBuf>> = vec![Vec::new(); primaries.len()];
        let mut written = vec![false; primaries.len()];
        let mut current: Option<usize> = None;
        for output in &events.outputs {
            let resolved = resolve_reported(output, &output_directory);
            if let Some(index) = primaries
                .iter()
                .position(|primary| crate::paths::paths_refer_to_same_file(primary, &resolved))
            {
                written[index] = true;
                current = Some(index);
            } else if let Some(index) = current {
                reported[index].push(resolved);
            }
        }
        // A build that reports outputs reports every one, so an output it
        // left out is one it did not write, even when an earlier run left a
        // file of that name behind.
        let reports_outputs = !events.outputs.is_empty();
        let mut runs = Vec::with_capacity(primaries.len());
        for (((primary, input), reported), written) in primaries
            .into_iter()
            .zip(&absolute_inputs)
            .zip(reported)
            .zip(written)
        {
            // A file the CLI could not open is only a warning to it, and the
            // run still exits 0: the missing output is the failure.
            if !primary.is_file() || (reports_outputs && !written) {
                let mut message = format!("wrote no {} for {}", primary.display(), input.display());
                if !events.warnings.is_empty() {
                    message = format!("{message}: {}", events.warnings.join("; "));
                }
                return Err(external_error(&request.tool, message));
            }
            let sidecars = sidecars_beside(&primary, &reported);
            runs.push(ExternalToolRun {
                primary,
                sidecars,
                device: events.device.clone(),
                warnings: events.warnings.clone(),
            });
        }
        Ok(runs)
    }

    /// Spawn the tool with `arguments`, follow its event stream until it
    /// exits, and return the events of a successful run. Every failure,
    /// cancellation and silence timeout becomes an error, and the child is
    /// killed on every path that does not see it exit.
    fn run_tool(
        &self,
        tool: &str,
        arguments: &[std::ffi::OsString],
        cancel: Option<&CancelSignal>,
        progress: &mut dyn FnMut(f32),
    ) -> Result<RunEvents> {
        let mut command = tool_command(&self.executable);
        command
            .args(arguments)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(directory) = self.executable.parent()
            && !directory.as_os_str().is_empty()
        {
            command.current_dir(directory);
        }
        let child = command
            .spawn()
            .map_err(|error| external_error(tool, format!("could not spawn: {error}")))?;
        // The guard kills the child on every early return and on unwind (a
        // panicking progress callback included), so a cancelled or failed
        // run never leaves the tool computing in the background.
        let mut child = ChildGuard(Some(child));

        let stdout = child.inner().stdout.take().expect("stdout was piped");
        // Drain stderr on its own thread: a child that fills the pipe while
        // this thread is blocked reading stdout would deadlock both sides.
        // Only a bounded tail is kept, for the error message.
        let stderr = child.inner().stderr.take().expect("stderr was piped");
        let stderr_tail = std::thread::spawn(move || {
            use std::io::Read;
            let mut tail: Vec<u8> = Vec::new();
            let mut buffer = [0u8; 4096];
            let mut reader = stderr;
            while let Ok(read) = reader.read(&mut buffer) {
                if read == 0 {
                    break;
                }
                tail.extend_from_slice(&buffer[..read]);
                if tail.len() > 4096 {
                    let start = tail.len() - 4096;
                    tail.drain(..start);
                }
            }
            String::from_utf8_lossy(&tail).into_owned()
        });
        // Read stdout on its own thread too, so this loop can poll
        // cancellation and notice a silent child instead of blocking in a
        // line read forever. A non-UTF-8 line is passed through lossily
        // rather than abandoning the stream: later events (outputs, error
        // detail) matter more than one garbled line.
        let (line_sender, line_receiver) = std::sync::mpsc::channel::<String>();
        let reader_thread = std::thread::spawn(move || {
            use std::io::BufRead;
            let mut reader = std::io::BufReader::new(stdout);
            let mut buffer = Vec::new();
            loop {
                buffer.clear();
                match reader.read_until(b'\n', &mut buffer) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let line = String::from_utf8_lossy(&buffer).into_owned();
                        if line_sender.send(line).is_err() {
                            break;
                        }
                    }
                }
            }
        });

        let mut events = RunEvents::default();
        let mut last_activity = std::time::Instant::now();
        let outcome: Result<()> = loop {
            match line_receiver.recv_timeout(std::time::Duration::from_millis(500)) {
                Ok(line) => {
                    last_activity = std::time::Instant::now();
                    absorb_event_line(&line, &mut events, progress);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break Ok(()),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            }
            if let Some(cancel) = cancel
                && cancel.is_cancelled()
            {
                break Err(Error::Cancelled);
            }
            if last_activity.elapsed() > SILENCE_TIMEOUT {
                break Err(external_error(
                    tool,
                    format!(
                        "produced no output for {} seconds; killed. A first run \
                         downloads ML models: run 'rc-astro download-models' once",
                        SILENCE_TIMEOUT.as_secs()
                    ),
                ));
            }
        };
        if let Err(error) = outcome {
            // Kill and reap via the guard. The pipe threads are deliberately
            // not joined: a grandchild the kill cannot reach (the tool's own
            // worker) may hold the pipes open, and the threads exit on their
            // own when the last writer does.
            drop(child);
            return Err(error);
        }
        let _ = reader_thread.join();

        let status = child
            .take()
            .wait()
            .map_err(|error| external_error(tool, format!("wait failed: {error}")))?;
        let stderr_tail = stderr_tail.join().unwrap_or_default();
        if let Some(cancel) = cancel
            && cancel.is_cancelled()
        {
            return Err(Error::Cancelled);
        }
        if !status.success() {
            // Exit 77 is the CLI's documented "unlicensed" code.
            let mut message = if status.code() == Some(77) {
                "the product is not licensed on this machine".to_string()
            } else {
                format!("exited with {status}")
            };
            if !events.errors.is_empty() {
                message = format!("{message}: {}", events.errors.join("; "));
            } else if !stderr_tail.trim().is_empty() {
                message = format!("{message}: {}", stderr_tail.trim());
            }
            return Err(external_error(tool, message));
        }
        Ok(events)
    }

    /// Split a stretched image with StarXTerminator into its starless image
    /// and an unscreened stars image, so that screening the stars over the
    /// starless image gives back the original. Fails when StarXTerminator
    /// is not licensed on this machine.
    pub fn split_stars(
        &self,
        image: &LinearImage,
        cancel: Option<&CancelSignal>,
        progress: &mut dyn FnMut(f32),
    ) -> Result<(LinearImage, LinearImage)> {
        let schema = self.tool_schema("sxt")?;
        self.split_stars_with(&schema, image, cancel, progress)
    }

    /// [`Self::split_stars`] with StarXTerminator's schema already read.
    pub fn split_stars_with(
        &self,
        schema: &ExternalToolSchema,
        image: &LinearImage,
        cancel: Option<&CancelSignal>,
        progress: &mut dyn FnMut(f32),
    ) -> Result<(LinearImage, LinearImage)> {
        require_star_split_license(schema)?;
        let clamped = clamp_for_star_split(image)?;
        let processed = self.process_image(
            schema,
            &star_split_request(),
            &clamped,
            &[],
            cancel,
            progress,
        )?;
        star_split_result(processed)
    }

    /// [`Self::split_stars_with`] for many images in one start of the CLI,
    /// which loads StarXTerminator's model once for all of them. The
    /// starless and stars pairs come back in the order of `images`.
    pub fn split_stars_batch(
        &self,
        schema: &ExternalToolSchema,
        images: &[&LinearImage],
        cancel: Option<&CancelSignal>,
        progress: &mut dyn FnMut(f32),
    ) -> Result<Vec<(LinearImage, LinearImage)>> {
        require_star_split_license(schema)?;
        let clamped = images
            .iter()
            .map(|image| clamp_for_star_split(image))
            .collect::<Result<Vec<_>>>()?;
        let clamped: Vec<&LinearImage> = clamped.iter().collect();
        self.process_images(schema, &star_split_request(), &clamped, cancel, progress)?
            .into_iter()
            .map(star_split_result)
            .collect()
    }

    /// Round-trip a [`LinearImage`] through a tool: write it as 32-bit-float
    /// FITS, run, and read the result (and any stars sidecar) back. WCS and
    /// observation metadata from `reference_headers` ride along so the
    /// processed file keeps its provenance.
    ///
    /// The tools clamp float samples to `[0, 1]` (the PixInsight
    /// convention). An image on 0 to 1 keeps its scale: one with no sample
    /// below -1 and at most one in a thousand above 1, which go to the tool
    /// at 1. Any other is offset by its most negative sample, if it has one,
    /// and divided by 65535 or its span, whichever is larger, and mapped
    /// back. A difference sidecar (the stars image) is restored with the
    /// scale alone, plus what a sample above 1 lost, so `starless + stars`
    /// still reconstructs the original. Samples that are
    /// not finite, such as a stack's uncovered edges, go to the tool as
    /// their channel's background and come back unchanged in both images.
    /// So do samples more than 30 robust sigmas below their channel's
    /// median, such as a stack's resampling ringing beside a saturated
    /// star, which take no part in the offset; the stars image is 0 there.
    /// [`crate::EXTERNAL_EXCHANGE_VERSION`] names this map for a host's
    /// cache key.
    pub fn process_image(
        &self,
        schema: &ExternalToolSchema,
        request: &ExternalToolRequest,
        image: &LinearImage,
        reference_headers: &[(String, HeaderValue)],
        cancel: Option<&CancelSignal>,
        progress: &mut dyn FnMut(f32),
    ) -> Result<ProcessedStackImage> {
        let workdir = tempfile::tempdir()
            .map_err(|error| external_error(&request.tool, format!("tempdir: {error}")))?;
        let input = workdir.path().join("input.fits");
        let output = workdir.path().join("processed.fits");
        let exchange = Exchange::of(image).ok_or_else(|| {
            external_error(&request.tool, "the image has no finite samples to process")
        })?;
        let normalized = LinearImage::new(
            image.width,
            image.height,
            image.channels,
            exchange.normalize(image),
        )?;
        write_processed_image_fits_f32(&input, &normalized, reference_headers, &[])?;
        drop(normalized);

        let run = self.run_on_file(schema, request, &input, &output, cancel, progress)?;
        restore_run(request, image, &exchange, run)
    }

    /// [`Self::process_image`] for many images in one start of the CLI,
    /// which loads the tool's model once for all of them: far quicker than
    /// one call per image when there are many small images. Each image is
    /// mapped to 0 to 1 and back on its own, exactly as
    /// [`Self::process_image`] maps it, and the results come back in the
    /// order of `images`. Progress is over the whole batch.
    pub fn process_images(
        &self,
        schema: &ExternalToolSchema,
        request: &ExternalToolRequest,
        images: &[&LinearImage],
        cancel: Option<&CancelSignal>,
        progress: &mut dyn FnMut(f32),
    ) -> Result<Vec<ProcessedStackImage>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let workdir = tempfile::tempdir()
            .map_err(|error| external_error(&request.tool, format!("tempdir: {error}")))?;
        let input_directory = workdir.path().join("in");
        let output_directory = workdir.path().join("out");
        std::fs::create_dir_all(&input_directory)
            .map_err(|error| external_error(&request.tool, format!("tempdir: {error}")))?;
        let mut inputs = Vec::with_capacity(images.len());
        let mut exchanges = Vec::with_capacity(images.len());
        for (index, image) in images.iter().enumerate() {
            let exchange = Exchange::of(image).ok_or_else(|| {
                external_error(
                    &request.tool,
                    format!("image {index} has no finite samples to process"),
                )
            })?;
            let normalized = LinearImage::new(
                image.width,
                image.height,
                image.channels,
                exchange.normalize(image),
            )?;
            let input = input_directory.join(format!("image{index:05}.fits"));
            write_processed_image_fits_f32(&input, &normalized, &[], &[])?;
            inputs.push(input);
            exchanges.push(exchange);
        }
        let input_paths: Vec<&Path> = inputs.iter().map(PathBuf::as_path).collect();
        let runs = self.run_on_files(
            schema,
            request,
            &input_paths,
            &output_directory,
            cancel,
            progress,
        )?;
        runs.into_iter()
            .zip(images)
            .zip(&exchanges)
            .map(|((run, image), exchange)| restore_run(request, image, exchange, run))
            .collect()
    }
}

/// Refuse a run the schema says is not licensed, before starting the CLI.
fn require_license(schema: &ExternalToolSchema, tool: &str) -> Result<()> {
    if schema.licensed {
        return Ok(());
    }
    let detail = schema
        .license_message
        .as_deref()
        .unwrap_or("the schema reports no valid license");
    Err(external_error(tool, format!("not licensed: {detail}")))
}

/// [`require_license`] for StarXTerminator, saying which product it is.
fn require_star_split_license(schema: &ExternalToolSchema) -> Result<()> {
    if schema.licensed {
        return Ok(());
    }
    Err(external_error(
        "sxt",
        format!(
            "StarXTerminator is not licensed on this machine ({})",
            schema
                .license_message
                .as_deref()
                .unwrap_or("no license message")
        ),
    ))
}

/// StarXTerminator with an unscreened stars image beside the starless one.
fn star_split_request() -> ExternalToolRequest {
    ExternalToolRequest {
        tool: "sxt".into(),
        parameters: vec![
            ("stars".into(), ExternalParameterValue::Bool(true)),
            ("unscreen".into(), ExternalParameterValue::Bool(true)),
        ],
        device: None,
    }
}

/// A stretched image clamped to its own 0 to 1. Unscreened stars restore
/// exactly only on that scale, so the image goes to the tool as it is: a
/// sample just outside that range would otherwise move the whole image onto
/// the camera scale.
fn clamp_for_star_split(image: &LinearImage) -> Result<LinearImage> {
    LinearImage::new(
        image.width,
        image.height,
        image.channels,
        image
            .data
            .iter()
            .map(|sample| {
                if sample.is_finite() {
                    sample.clamp(0.0, 1.0)
                } else {
                    *sample
                }
            })
            .collect(),
    )
}

/// The starless and stars images of a StarXTerminator run.
fn star_split_result(processed: ProcessedStackImage) -> Result<(LinearImage, LinearImage)> {
    let stars = processed
        .stars
        .ok_or_else(|| external_error("sxt", "StarXTerminator wrote no stars image"))?;
    Ok((processed.image, stars))
}

/// Read a run's outputs back and map them onto `image`'s scale.
fn restore_run(
    request: &ExternalToolRequest,
    image: &LinearImage,
    exchange: &Exchange,
    run: ExternalToolRun,
) -> Result<ProcessedStackImage> {
    let read_back = |path: &Path| -> Result<LinearImage> {
        let frame = FitsFrame::open(path)?;
        if frame.image.width != image.width
            || frame.image.height != image.height
            || frame.image.channels != image.channels
        {
            return Err(external_error(
                &request.tool,
                format!(
                    "output geometry {}x{}x{} does not match input {}x{}x{}",
                    frame.image.width,
                    frame.image.height,
                    frame.image.channels,
                    image.width,
                    image.height,
                    image.channels
                ),
            ));
        }
        Ok(frame.image)
    };

    let mut processed = read_back(&run.primary)?;
    exchange.restore(&mut processed.data, &image.data);
    let stars = match run.sidecars.first() {
        Some(sidecar) => {
            let mut stars = read_back(sidecar)?;
            exchange.restore_difference(&mut stars.data, &image.data);
            Some(stars)
        }
        None => None,
    };
    // Asking for the stars image and not getting one is a failure, not
    // a quiet omission: the caller will store and serve that file.
    let stars_requested = request.parameters.iter().any(|(name, value)| {
        matches!(value, ExternalParameterValue::Bool(true))
            && (name == "stars" || name == "difference")
    });
    if stars_requested && stars.is_none() {
        return Err(external_error(
            &request.tool,
            "the stars image was requested but the tool wrote none",
        ));
    }
    Ok(ProcessedStackImage {
        image: processed,
        stars,
        device: run.device,
        warnings: run.warnings,
    })
}

/// The name the CLI gives an input's output when `-o` is a directory:
/// `<stem>-<tool>.<extension>`.
fn batch_output_name(input: &Path, tool: &str) -> String {
    let stem = input
        .file_stem()
        .map(|stem| stem.to_string_lossy())
        .unwrap_or_default();
    match input.extension() {
        Some(extension) => format!("{stem}-{tool}.{}", extension.to_string_lossy()),
        None => format!("{stem}-{tool}"),
    }
}

/// An output path the CLI reported. Event paths mirror what was passed for
/// `-o` (absolute), but a build that reports relative names resolves them
/// in `directory`.
fn resolve_reported(reported: &Path, directory: &Path) -> PathBuf {
    if reported.is_absolute() {
        reported.to_path_buf()
    } else {
        directory.join(reported)
    }
}

/// The sidecars of `primary` among the outputs the CLI reported for it.
/// The primary is excluded by file identity, not path spelling: the tool
/// may report the same file under a different form (case, separators, a
/// Windows verbatim prefix).
fn sidecars_beside(primary: &Path, reported: &[PathBuf]) -> Vec<PathBuf> {
    let directory = primary.parent().unwrap_or(Path::new(""));
    let mut sidecars: Vec<PathBuf> = Vec::new();
    for reported in reported {
        let resolved = resolve_reported(reported, directory);
        if !resolved.is_file()
            || crate::paths::paths_refer_to_same_file(&resolved, primary)
            || sidecars
                .iter()
                .any(|seen| crate::paths::paths_refer_to_same_file(seen, &resolved))
        {
            continue;
        }
        sidecars.push(resolved);
    }
    // Fallback for a build that never reports the sidecar in its event
    // stream: the well-known name suffixes beside the output.
    if sidecars.is_empty()
        && let Some(stem) = primary.file_stem().and_then(|stem| stem.to_str())
    {
        let extension = primary
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or("fits");
        for suffix in ["-stars", "-difference"] {
            let candidate = primary.with_file_name(format!("{stem}{suffix}.{extension}"));
            if candidate.is_file() {
                sidecars.push(candidate);
                break;
            }
        }
    }
    sidecars
}

/// Read a schema document into [`ExternalToolSchema`], tolerating the
/// contract's known versions (v3 through v6) and unknown extra fields.
fn parse_schema(tool: &str, document: &serde_json::Value) -> Result<ExternalToolSchema> {
    let schema_version = document
        .get("schemaVersion")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| external_error(tool, "schema document has no schemaVersion"))?
        as u32;
    let key = document
        .get("key")
        .and_then(serde_json::Value::as_str)
        .unwrap_or(tool)
        .to_string();
    // v3 documents carry no license object; the run's exit code 77 remains
    // the backstop, so absence reads as licensed.
    let (licensed, license_message) = match document.get("license") {
        Some(license) => (
            license
                .get("valid")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            license
                .get("message")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string),
        ),
        None => (true, None),
    };
    let mut parameters = Vec::new();
    if let Some(list) = document
        .get("parameters")
        .and_then(serde_json::Value::as_array)
    {
        for entry in list {
            let Some(name) = entry.get("name").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let kind = match entry.get("type").and_then(serde_json::Value::as_str) {
                Some("float") => ExternalParameterKind::Float {
                    default: number(entry, "default").unwrap_or(0.0),
                    min: number(entry, "min").unwrap_or(f64::NEG_INFINITY),
                    max: number(entry, "max").unwrap_or(f64::INFINITY),
                },
                Some("bool") => ExternalParameterKind::Bool {
                    default: entry
                        .get("default")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false),
                },
                Some("int") => ExternalParameterKind::Int {
                    default: integer(entry, "default").unwrap_or(0),
                    min: integer(entry, "min").unwrap_or(i64::MIN),
                    max: integer(entry, "max").unwrap_or(i64::MAX),
                },
                // A future parameter type: skip it rather than refuse the
                // whole tool; the tool's default applies.
                _ => continue,
            };
            parameters.push(ExternalToolParameter {
                name: name.to_string(),
                flag: entry
                    .get("flag")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string),
                label: entry
                    .get("label")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or(name)
                    .to_string(),
                description: entry
                    .get("description")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                kind,
            });
        }
    }
    Ok(ExternalToolSchema {
        schema_version,
        cli_version: document
            .get("cliVersion")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_string(),
        key,
        name: document
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(tool)
            .to_string(),
        ml_version: document
            .get("mlVersion")
            .and_then(serde_json::Value::as_i64),
        licensed,
        license_message,
        parameters,
    })
}

fn number(entry: &serde_json::Value, field: &str) -> Option<f64> {
    entry.get(field).and_then(serde_json::Value::as_f64)
}

fn integer(entry: &serde_json::Value, field: &str) -> Option<i64> {
    entry.get(field).and_then(serde_json::Value::as_i64)
}

/// Build the argv (after the executable) for one run. `output` is a file
/// for one input, or a directory for many. Pure so tests can check it
/// without spawning anything.
fn build_arguments(
    schema: &ExternalToolSchema,
    request: &ExternalToolRequest,
    host: &str,
    inputs: &[&Path],
    output: &Path,
) -> Result<Vec<std::ffi::OsString>> {
    if request.tool != schema.key {
        return Err(external_error(
            &request.tool,
            format!("schema describes {:?}, not this tool", schema.key),
        ));
    }
    let mut arguments: Vec<std::ffi::OsString> = vec![request.tool.clone().into()];
    // --host exists from contract v6; an older CLI rejects it.
    if schema.schema_version >= 6 {
        arguments.push("--host".into());
        arguments.push(host.into());
    }
    arguments.push("-o".into());
    arguments.push(output.into());
    arguments.push("--overwrite".into());
    arguments.push("--depth".into());
    arguments.push(EXCHANGE_DEPTH.into());
    if let Some(device) = &request.device {
        // The compute selector was per-product --engine through contract v3
        // and became the global --device in v4.
        arguments.push(
            if schema.schema_version >= 4 {
                "--device"
            } else {
                "--engine"
            }
            .into(),
        );
        arguments.push(device.into());
    }
    arguments.push("--json".into());
    for (name, value) in &request.parameters {
        let parameter = schema
            .parameters
            .iter()
            .find(|parameter| &parameter.name == name)
            .ok_or_else(|| external_error(&request.tool, format!("unknown parameter {name:?}")))?;
        let Some(flag) = &parameter.flag else {
            return Err(external_error(
                &request.tool,
                format!("parameter {name:?} has no CLI flag"),
            ));
        };
        match (&parameter.kind, value) {
            (ExternalParameterKind::Bool { .. }, ExternalParameterValue::Bool(enabled)) => {
                if *enabled {
                    arguments.push(flag.into());
                } else if let Some(stem) = flag.strip_prefix("--") {
                    // The CLI documents a --no-<flag> negation for every
                    // switch. Emitting it makes `false` a real override of a
                    // true default instead of a silent no-op.
                    arguments.push(format!("--no-{stem}").into());
                } else {
                    return Err(external_error(
                        &request.tool,
                        format!("parameter {name:?} has no negatable flag"),
                    ));
                }
            }
            (ExternalParameterKind::Float { min, max, .. }, ExternalParameterValue::Float(v)) => {
                if !v.is_finite() || v < min || v > max {
                    return Err(external_error(
                        &request.tool,
                        format!("{name} = {v} is outside [{min}, {max}]"),
                    ));
                }
                arguments.push(flag.into());
                arguments.push(format!("{v}").into());
            }
            // JSON writers (and JavaScript above them) render 1.0 as 1, and
            // the untagged deserializer reads that as an integer. A whole
            // number is a fine float.
            (ExternalParameterKind::Float { min, max, .. }, ExternalParameterValue::Int(raw)) => {
                let v = *raw as f64;
                if v < *min || v > *max {
                    return Err(external_error(
                        &request.tool,
                        format!("{name} = {v} is outside [{min}, {max}]"),
                    ));
                }
                arguments.push(flag.into());
                arguments.push(format!("{v}").into());
            }
            (ExternalParameterKind::Int { min, max, .. }, ExternalParameterValue::Int(v)) => {
                if v < min || v > max {
                    return Err(external_error(
                        &request.tool,
                        format!("{name} = {v} is outside [{min}, {max}]"),
                    ));
                }
                arguments.push(flag.into());
                arguments.push(format!("{v}").into());
            }
            // The mirror coercion: schemas hand int bounds back as JSON
            // numbers, so a caller clamping to them sends 2.0 for 2.
            (ExternalParameterKind::Int { min, max, .. }, ExternalParameterValue::Float(real)) => {
                if !real.is_finite() || real.fract() != 0.0 {
                    return Err(external_error(
                        &request.tool,
                        format!("{name} = {real} is not a whole number"),
                    ));
                }
                let v = *real as i64;
                if v < *min || v > *max {
                    return Err(external_error(
                        &request.tool,
                        format!("{name} = {v} is outside [{min}, {max}]"),
                    ));
                }
                arguments.push(flag.into());
                arguments.push(format!("{v}").into());
            }
            (expected, provided) => {
                return Err(external_error(
                    &request.tool,
                    format!("parameter {name:?} expects {expected:?}, got {provided:?}"),
                ));
            }
        }
    }
    arguments.extend(inputs.iter().map(|input| input.as_os_str().to_os_string()));
    Ok(arguments)
}

#[derive(Default)]
struct RunEvents {
    outputs: Vec<PathBuf>,
    device: Option<String>,
    warnings: Vec<String>,
    errors: Vec<String>,
}

/// Absorb one NDJSON event line. Unknown events and non-JSON lines are
/// ignored: the stream is additive across contract versions.
fn absorb_event_line(line: &str, events: &mut RunEvents, progress: &mut dyn FnMut(f32)) {
    let Ok(event) = serde_json::from_str::<serde_json::Value>(line) else {
        return;
    };
    match event.get("event").and_then(serde_json::Value::as_str) {
        Some("progress") => {
            if let Some(done) = event.get("done").and_then(serde_json::Value::as_f64) {
                progress((done as f32 / 100.0).clamp(0.0, 1.0));
            }
        }
        Some("status") => {
            if event.get("phase").and_then(serde_json::Value::as_str) == Some("complete")
                && let Some(output) = event.get("output").and_then(serde_json::Value::as_str)
            {
                events.outputs.push(PathBuf::from(output));
            }
        }
        // v3 reported the device as its own event; v4+ routes it through
        // info with topic "device". Same payload either way.
        Some("device") => {
            if let Some(device) = event.get("device").and_then(serde_json::Value::as_str) {
                events.device = Some(device.to_string());
            }
        }
        Some("info") => {
            if event.get("topic").and_then(serde_json::Value::as_str) == Some("device")
                && let Some(device) = event.get("device").and_then(serde_json::Value::as_str)
            {
                events.device = Some(device.to_string());
            }
        }
        Some("warning") => {
            if let Some(message) = event.get("message").and_then(serde_json::Value::as_str) {
                events.warnings.push(message.to_string());
            }
        }
        Some("error") => {
            if let Some(message) = event.get("message").and_then(serde_json::Value::as_str) {
                events.errors.push(message.to_string());
            }
        }
        _ => {}
    }
}

/// A command for the tool's executable. On Windows it gets no console
/// window: rc-astro is a console program, and an app without a console of
/// its own (a desktop app, a tray, a service) would otherwise open one for
/// every run, which closes the tool when the user closes it.
fn tool_command(executable: &Path) -> Command {
    #[allow(unused_mut)]
    let mut command = Command::new(executable);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Trimmed from a real `rc-astro sxt --json` (CLI 2.6.6, contract v6).
    const SXT_SCHEMA: &str = r#"{
        "schemaVersion": 6,
        "cliVersion": "2.6.6",
        "key": "sxt",
        "name": "RC-Astro StarXTerminator",
        "mlVersion": 11,
        "license": {"status": "permanent", "valid": true, "message": "Permanently licensed"},
        "parameters": [
            {"label": "Tile Overlap", "name": "overlap", "flag": "--overlap",
             "description": "Fractional overlap", "type": "float",
             "precision": 2, "default": 0.2, "max": 0.5, "min": 0.0},
            {"label": "Generate Star Image", "name": "stars", "flag": "--stars",
             "description": "Also write a stars-only image", "type": "bool", "default": false},
            {"label": "Unscreen Stars", "name": "unscreen", "flag": "--unscreen",
             "description": "Unscreen stars", "type": "bool", "default": false},
            {"label": "Color Separation", "name": "csep", "type": "bool", "default": false}
        ]
    }"#;

    /// Real event stream from an `rc-astro sxt --stars` run (2.6.6).
    const SXT_EVENTS: &str = concat!(
        r#"{"event":"info","topic":"version","cliVersion":"2.6.6","schemaVersion":6}"#,
        "\n",
        r#"{"event":"status","phase":"initializing","message":"Initializing"}"#,
        "\n",
        r#"{"event":"info","topic":"device","device":"cpu","id":"cpu","name":"","provider":"CPU","runtime":"onnxruntime 1.23.2"}"#,
        "\n",
        r#"{"event":"progress","done":50.0,"mpPerSec":0.1,"eta":1.0}"#,
        "\n",
        r#"{"event":"progress","done":100.0,"mpPerSec":0.1,"eta":0.0}"#,
        "\n",
        r#"{"event":"status","phase":"saving","message":"Saving","output":"starless.fits"}"#,
        "\n",
        r#"{"event":"status","phase":"complete","message":"Done","output":"starless.fits"}"#,
        "\n",
        r#"{"event":"status","phase":"saving","message":"Saving","output":"starless-stars.fits"}"#,
        "\n",
        r#"{"event":"status","phase":"complete","message":"Done","output":"starless-stars.fits"}"#,
        "\n",
    );

    fn sxt_schema() -> ExternalToolSchema {
        parse_schema("sxt", &serde_json::from_str(SXT_SCHEMA).unwrap()).unwrap()
    }

    #[test]
    fn the_live_schema_parses_with_types_ranges_and_license() {
        let schema = sxt_schema();
        assert_eq!(schema.schema_version, 6);
        assert_eq!(schema.cli_version, "2.6.6");
        assert_eq!(schema.key, "sxt");
        assert_eq!(schema.ml_version, Some(11));
        assert!(schema.licensed);
        assert_eq!(schema.parameters.len(), 4);
        let overlap = &schema.parameters[0];
        assert_eq!(overlap.flag.as_deref(), Some("--overlap"));
        assert!(matches!(
            overlap.kind,
            ExternalParameterKind::Float { min, max, .. } if min == 0.0 && max == 0.5
        ));
        // csep carries no flag in this document: GUI-only.
        assert_eq!(schema.parameters[3].flag, None);
    }

    #[test]
    fn a_v3_document_without_a_license_object_reads_as_licensed() {
        let schema = parse_schema(
            "nxt",
            &serde_json::json!({"schemaVersion": 3, "key": "nxt", "parameters": []}),
        )
        .unwrap();
        assert!(schema.licensed);
        assert_eq!(schema.license_message, None);
    }

    fn request(parameters: Vec<(&str, ExternalParameterValue)>) -> ExternalToolRequest {
        ExternalToolRequest {
            tool: "sxt".into(),
            parameters: parameters
                .into_iter()
                .map(|(name, value)| (name.to_string(), value))
                .collect(),
            device: Some("cpu".into()),
        }
    }

    fn strings(arguments: &[std::ffi::OsString]) -> Vec<String> {
        arguments
            .iter()
            .map(|value| value.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn arguments_resolve_flags_from_the_schema() {
        let arguments = build_arguments(
            &sxt_schema(),
            &request(vec![
                ("stars", ExternalParameterValue::Bool(true)),
                ("overlap", ExternalParameterValue::Float(0.3)),
            ]),
            "psf-guard-test",
            &[Path::new("/work/in.fits")],
            Path::new("/work/out.fits"),
        )
        .unwrap();
        assert_eq!(
            strings(&arguments),
            [
                "sxt",
                "--host",
                "psf-guard-test",
                "-o",
                "/work/out.fits",
                "--overwrite",
                "--depth",
                "32F",
                "--device",
                "cpu",
                "--json",
                "--stars",
                "--overlap",
                "0.3",
                "/work/in.fits",
            ]
        );
    }

    #[test]
    fn a_false_switch_emits_the_negation_and_old_contracts_drop_host() {
        let mut schema = sxt_schema();
        schema.schema_version = 4;
        let arguments = build_arguments(
            &schema,
            &request(vec![("stars", ExternalParameterValue::Bool(false))]),
            "psf-guard-test",
            &[Path::new("/work/in.fits")],
            Path::new("/work/out.fits"),
        )
        .unwrap();
        let rendered = strings(&arguments);
        // The CLI's --no-<flag> negation makes false a real override of a
        // true default, not a silent no-op.
        assert!(!rendered.contains(&"--stars".to_string()));
        assert!(rendered.contains(&"--no-stars".to_string()));
        assert!(!rendered.contains(&"--host".to_string()));
        assert!(rendered.contains(&"--device".to_string()));
    }

    #[test]
    fn int_parameters_accept_whole_floats_and_refuse_fractions() {
        // Schemas hand int bounds back as JSON numbers, so a caller
        // clamping to them sends 2.0 for 2.
        let mut schema = sxt_schema();
        schema.parameters.push(ExternalToolParameter {
            name: "it".into(),
            flag: Some("--it".into()),
            label: "Iterations".into(),
            description: String::new(),
            kind: ExternalParameterKind::Int {
                default: 2,
                min: 1,
                max: 5,
            },
        });
        let arguments = build_arguments(
            &schema,
            &request(vec![("it", ExternalParameterValue::Float(3.0))]),
            "h",
            &[Path::new("/i")],
            Path::new("/o"),
        )
        .unwrap();
        let rendered = strings(&arguments);
        let position = rendered.iter().position(|value| value == "--it").unwrap();
        assert_eq!(rendered[position + 1], "3");

        for value in [
            ExternalParameterValue::Float(2.5),
            ExternalParameterValue::Int(9),
        ] {
            assert!(
                build_arguments(
                    &schema,
                    &request(vec![("it", value)]),
                    "h",
                    &[Path::new("/i")],
                    Path::new("/o"),
                )
                .is_err()
            );
        }
    }

    #[test]
    fn a_v3_contract_uses_engine_instead_of_device() {
        let mut schema = sxt_schema();
        schema.schema_version = 3;
        let arguments = build_arguments(
            &schema,
            &request(vec![]),
            "h",
            &[Path::new("/i")],
            Path::new("/o"),
        )
        .unwrap();
        let rendered = strings(&arguments);
        assert!(rendered.contains(&"--engine".to_string()));
        assert!(!rendered.contains(&"--device".to_string()));
    }

    #[test]
    fn out_of_range_unknown_and_gui_only_parameters_are_refused() {
        let schema = sxt_schema();
        for parameters in [
            vec![("overlap", ExternalParameterValue::Float(0.9))],
            vec![("no-such", ExternalParameterValue::Bool(true))],
            vec![("csep", ExternalParameterValue::Bool(true))],
            vec![("stars", ExternalParameterValue::Float(1.0))],
        ] {
            let result = build_arguments(
                &schema,
                &request(parameters),
                "h",
                &[Path::new("/i")],
                Path::new("/o"),
            );
            assert!(result.is_err());
        }
    }

    #[test]
    fn the_event_stream_yields_outputs_device_and_progress() {
        let mut events = RunEvents::default();
        let mut seen = Vec::new();
        for line in SXT_EVENTS.lines() {
            absorb_event_line(line, &mut events, &mut |fraction| seen.push(fraction));
        }
        assert_eq!(seen, vec![0.5, 1.0]);
        assert_eq!(events.device.as_deref(), Some("cpu"));
        assert_eq!(
            events.outputs,
            vec![
                PathBuf::from("starless.fits"),
                PathBuf::from("starless-stars.fits")
            ]
        );
        assert!(events.errors.is_empty());
    }

    #[test]
    fn an_unlicensed_schema_is_refused_before_spawning() {
        let mut schema = sxt_schema();
        schema.licensed = false;
        let cli = RcAstroCli::with_executable("/nonexistent/rc-astro");
        let error = cli
            .run_on_file(
                &schema,
                &request(vec![]),
                Path::new("/i.fits"),
                Path::new("/o.fits"),
                None,
                &mut |_| {},
            )
            .unwrap_err();
        assert!(error.to_string().contains("not licensed"));
    }

    /// A stand-in for rc-astro: emits the real event stream, copies each
    /// input to its output (the file `-o` names for one input, or the CLI's
    /// own name in the directory it names), and writes a stars sidecar when
    /// asked. Each start appends a line to `runs`; an input that does not
    /// exist is only a warning, as it is to the real CLI.
    #[cfg(unix)]
    fn fake_rc_astro(directory: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = directory.join("rc-astro");
        let script = r#"#!/bin/sh
here="$(dirname "$0")"
echo run >> "$here/runs"
out=""
tool=""
stars=0
list="$here/inputs.list"
: > "$list"
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    --stars) stars=1; shift ;;
    --host|--depth|--device) shift 2 ;;
    sxt|bxt|nxt) tool="$1"; shift ;;
    --*) shift ;;
    *) printf '%s\n' "$1" >> "$list"; shift ;;
  esac
done
echo '{"event":"info","topic":"device","device":"cpu"}'
echo '{"event":"progress","done":100.0}'
while IFS= read -r input; do
  if [ ! -f "$input" ]; then
    echo "{\"event\":\"warning\",\"message\":\"no files matched '$input'\"}"
    continue
  fi
  if [ -d "$out" ]; then
    name="$(basename "$input")"
    target="$out/${name%.*}-$tool.${name##*.}"
  else
    target="$out"
  fi
  cp "$input" "$target"
  cp "$input" "$here/seen-input.fits"
  echo "{\"event\":\"status\",\"phase\":\"complete\",\"output\":\"$target\"}"
  if [ "$stars" = 1 ]; then
    sidecar="${target%.fits}-stars.fits"
    cp "$input" "$sidecar"
    echo "{\"event\":\"status\",\"phase\":\"complete\",\"output\":\"$sidecar\"}"
  fi
done < "$list"
"#;
        std::fs::write(&path, script).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    /// How many times the fake CLI was started.
    #[cfg(unix)]
    fn starts(directory: &Path) -> usize {
        std::fs::read_to_string(directory.join("runs"))
            .map(|runs| runs.lines().count())
            .unwrap_or(0)
    }

    #[cfg(unix)]
    #[test]
    fn many_images_go_through_one_start_and_come_back_in_order_on_their_own_scales() {
        let directory = tempfile::tempdir().unwrap();
        let cli = RcAstroCli::with_executable(fake_rc_astro(directory.path()));
        let stretched = LinearImage::new(2, 1, 1, vec![0.1, 0.9]).unwrap();
        let camera = LinearImage::new(2, 1, 1, vec![512.0, 40_000.0]).unwrap();
        let negative = LinearImage::new(2, 1, 1, vec![-50.0, 100.0]).unwrap();
        let mut fractions = Vec::new();
        let processed = cli
            .process_images(
                &sxt_schema(),
                &request(vec![("stars", ExternalParameterValue::Bool(true))]),
                &[&stretched, &camera, &negative],
                None,
                &mut |fraction| fractions.push(fraction),
            )
            .unwrap();
        assert_eq!(starts(directory.path()), 1);
        assert_eq!(processed.len(), 3);
        for (result, original) in processed.iter().zip([&stretched, &camera, &negative]) {
            for (restored, expected) in result.image.data.iter().zip(&original.data) {
                assert!(
                    (restored - expected).abs() < expected.abs() * 1e-6 + 1e-3,
                    "{restored} != {expected}"
                );
            }
            assert!(result.stars.is_some());
            assert_eq!(result.device.as_deref(), Some("cpu"));
        }
        assert_eq!(fractions, vec![1.0]);
    }

    #[cfg(unix)]
    #[test]
    fn many_stretched_images_split_into_starless_and_stars_pairs() {
        let directory = tempfile::tempdir().unwrap();
        let cli = RcAstroCli::with_executable(fake_rc_astro(directory.path()));
        let first = LinearImage::new(1, 1, 3, vec![0.1, 0.2, 0.3]).unwrap();
        let second = LinearImage::new(1, 1, 3, vec![0.4, 0.5, 1.2]).unwrap();
        let pairs = cli
            .split_stars_batch(&sxt_schema(), &[&first, &second], None, &mut |_| {})
            .unwrap();
        assert_eq!(starts(directory.path()), 1);
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].0.data, first.data);
        assert_eq!(pairs[0].1.data, first.data);
        // Clamped to its own 0 to 1, as one split clamps it.
        assert_eq!(pairs[1].0.data, vec![0.4, 0.5, 1.0]);
    }

    #[cfg(unix)]
    #[test]
    fn files_run_together_with_outputs_named_by_the_cli_and_sidecars_kept_apart() {
        let directory = tempfile::tempdir().unwrap();
        let cli = RcAstroCli::with_executable(fake_rc_astro(directory.path()));
        let inputs = directory.path().join("lights");
        std::fs::create_dir(&inputs).unwrap();
        let image = LinearImage::new(1, 1, 1, vec![0.5]).unwrap();
        let first = inputs.join("m31.fits");
        let second = inputs.join("m31b.fits");
        write_processed_image_fits_f32(&first, &image, &[], &[]).unwrap();
        write_processed_image_fits_f32(&second, &image, &[], &[]).unwrap();
        let output = directory.path().join("processed");
        let runs = cli
            .run_on_files(
                &sxt_schema(),
                &request(vec![("stars", ExternalParameterValue::Bool(true))]),
                &[&first, &second],
                &output,
                None,
                &mut |_| {},
            )
            .unwrap();
        assert_eq!(starts(directory.path()), 1);
        assert_eq!(runs[0].primary, output.join("m31-sxt.fits"));
        assert_eq!(runs[0].sidecars, vec![output.join("m31-sxt-stars.fits")]);
        assert_eq!(runs[1].primary, output.join("m31b-sxt.fits"));
        assert_eq!(runs[1].sidecars, vec![output.join("m31b-sxt-stars.fits")]);
    }

    #[cfg(unix)]
    #[test]
    fn an_input_the_cli_wrote_nothing_for_fails_the_batch() {
        let directory = tempfile::tempdir().unwrap();
        let cli = RcAstroCli::with_executable(fake_rc_astro(directory.path()));
        let image = LinearImage::new(1, 1, 1, vec![0.5]).unwrap();
        let present = directory.path().join("present.fits");
        write_processed_image_fits_f32(&present, &image, &[], &[]).unwrap();
        let missing = directory.path().join("missing.fits");
        // An earlier run's output of the same name is not this run's.
        let output = directory.path().join("out");
        std::fs::create_dir(&output).unwrap();
        write_processed_image_fits_f32(output.join("missing-sxt.fits"), &image, &[], &[]).unwrap();
        let error = cli
            .run_on_files(
                &sxt_schema(),
                &request(vec![]),
                &[&present, &missing],
                &output,
                None,
                &mut |_| {},
            )
            .unwrap_err();
        let message = error.to_string();
        assert!(message.contains("missing.fits"), "{message}");
        assert!(message.contains("no files matched"), "{message}");
    }

    #[test]
    fn a_batch_whose_outputs_would_collide_is_refused_before_the_cli_starts() {
        let cli = RcAstroCli::with_executable("/nonexistent/rc-astro");
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("out");
        let refused = |inputs: &[&Path], output: &Path| {
            cli.run_on_files(
                &sxt_schema(),
                &request(vec![]),
                inputs,
                output,
                None,
                &mut |_| {},
            )
            .unwrap_err()
        };

        let error = refused(
            &[Path::new("/a/m31.fits"), Path::new("/b/M31.xisf")],
            &output,
        );
        assert!(
            matches!(&error, Error::ExternalToolRefused { message, .. } if message.contains("M31")),
            "{error}"
        );

        let error = refused(&[Path::new("/a/m*.fits")], &output);
        assert!(
            matches!(&error, Error::ExternalToolRefused { message, .. } if message.contains("wildcard")),
            "{error}"
        );

        // m31.fits's output, m31-sxt.fits, is the batch's other input.
        let image = LinearImage::new(1, 1, 1, vec![0.5]).unwrap();
        let first = directory.path().join("m31.fits");
        let second = directory.path().join("m31-sxt.fits");
        write_processed_image_fits_f32(&first, &image, &[], &[]).unwrap();
        write_processed_image_fits_f32(&second, &image, &[], &[]).unwrap();
        let error = refused(&[&first, &second], directory.path());
        assert!(
            matches!(&error, Error::ExternalToolRefused { message, .. } if message.contains("overwrite")),
            "{error}"
        );

        assert!(
            cli.run_on_files(
                &sxt_schema(),
                &request(vec![]),
                &[],
                &output,
                None,
                &mut |_| {}
            )
            .unwrap()
            .is_empty()
        );
    }

    /// Against the real CLI: a batch gives each image what a run of its own
    /// gives it, in less time.
    #[test]
    #[ignore = "needs rc-astro on PATH and a NoiseXTerminator license"]
    fn a_real_batch_matches_one_run_per_image() {
        let cli = RcAstroCli::locate().expect("rc-astro on PATH");
        let schema = cli.tool_schema("nxt").unwrap();
        let images: Vec<LinearImage> = (0..4)
            .map(|seed| {
                let (width, height) = (320, 240);
                let mut state = 0x9e37_79b9_u32.wrapping_mul(seed + 1);
                let data = (0..width * height)
                    .map(|index| {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        let (x, y) = ((index % width) as f32, (index / width) as f32);
                        let star = (-((x - 100.0 - seed as f32 * 30.0).powi(2)
                            + (y - 120.0).powi(2))
                            / 6.0)
                            .exp();
                        1_000.0 + 3_000.0 * star + (state % 200) as f32
                    })
                    .collect();
                LinearImage::new(width, height, 1, data).unwrap()
            })
            .collect();
        let request = ExternalToolRequest {
            tool: "nxt".into(),
            parameters: vec![],
            device: None,
        };
        let started = std::time::Instant::now();
        let singles: Vec<ProcessedStackImage> = images
            .iter()
            .map(|image| {
                cli.process_image(&schema, &request, image, &[], None, &mut |_| {})
                    .unwrap()
            })
            .collect();
        let one_each = started.elapsed();
        let started = std::time::Instant::now();
        let references: Vec<&LinearImage> = images.iter().collect();
        let batch = cli
            .process_images(&schema, &request, &references, None, &mut |_| {})
            .unwrap();
        let together = started.elapsed();
        eprintln!("one run each: {one_each:?}; one batch: {together:?}");
        for (single, batched) in singles.iter().zip(&batch) {
            let largest = single
                .image
                .data
                .iter()
                .zip(&batched.image.data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(largest < 1.0, "batched output differs by {largest} ADU");
        }

        // StarXTerminator's stars images, matched to their inputs from the
        // real event stream.
        let sxt = cli.tool_schema("sxt").unwrap();
        let stretched: Vec<LinearImage> = images
            .iter()
            .map(|image| {
                let data = image.data.iter().map(|sample| sample / 5_000.0).collect();
                LinearImage::new(image.width, image.height, 1, data).unwrap()
            })
            .collect();
        let references: Vec<&LinearImage> = stretched.iter().collect();
        let pairs = cli
            .split_stars_batch(&sxt, &references, None, &mut |_| {})
            .unwrap();
        assert_eq!(pairs.len(), stretched.len());
        for (seed, (_, stars)) in pairs.iter().enumerate() {
            // Each stars image holds its own input's star, which moves 30
            // pixels right per seed.
            let x = 100 + seed * 30;
            let at = |column: usize| stars.data[120 * stars.width + column];
            assert!(at(x) > at((x + 60) % stars.width) + 0.05, "image {seed}");
        }
    }

    #[test]
    fn a_batch_passes_every_input_after_the_options_and_a_directory_for_output() {
        let arguments = build_arguments(
            &sxt_schema(),
            &request(vec![]),
            "h",
            &[Path::new("/w/a.fits"), Path::new("/w/b.fits")],
            Path::new("/w/out"),
        )
        .unwrap();
        let rendered = strings(&arguments);
        let output = rendered.iter().position(|value| value == "-o").unwrap();
        assert_eq!(rendered[output + 1], "/w/out");
        assert_eq!(&rendered[rendered.len() - 2..], ["/w/a.fits", "/w/b.fits"]);
    }

    #[cfg(unix)]
    #[test]
    fn a_linear_image_round_trips_with_a_stars_sidecar() {
        let directory = tempfile::tempdir().unwrap();
        let cli = RcAstroCli::with_executable(fake_rc_astro(directory.path()));
        let image = LinearImage::new(3, 2, 1, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap();
        let mut fractions = Vec::new();
        let processed = cli
            .process_image(
                &sxt_schema(),
                &request(vec![("stars", ExternalParameterValue::Bool(true))]),
                &image,
                &[],
                None,
                &mut |fraction| fractions.push(fraction),
            )
            .unwrap();
        assert_eq!(processed.image.data, image.data);
        assert_eq!(processed.stars.unwrap().data, image.data);
        assert_eq!(processed.device.as_deref(), Some("cpu"));
        assert_eq!(fractions, vec![1.0]);
    }

    #[cfg(unix)]
    #[test]
    fn splitting_stars_returns_the_starless_and_stars_images() {
        let directory = tempfile::tempdir().unwrap();
        let cli = RcAstroCli::with_executable(fake_rc_astro(directory.path()));
        let image = LinearImage::new(2, 1, 3, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap();
        let (starless, stars) = cli
            .split_stars_with(&sxt_schema(), &image, None, &mut |_| {})
            .unwrap();
        assert_eq!(starless.data, image.data);
        assert_eq!(stars.data, image.data);
        let unlicensed = ExternalToolSchema {
            licensed: false,
            ..sxt_schema()
        };
        let error = cli
            .split_stars_with(&unlicensed, &image, None, &mut |_| {})
            .unwrap_err();
        assert!(error.to_string().contains("not licensed"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn a_physical_adu_scale_survives_the_round_trip() {
        // The tools clamp float samples to [0, 1]; an ADU-scale stack must
        // come back on its own scale, not flattened to white.
        let directory = tempfile::tempdir().unwrap();
        let cli = RcAstroCli::with_executable(fake_rc_astro(directory.path()));
        let image = LinearImage::new(2, 2, 1, vec![512.0, 65_535.0, 1_024.0, 300.5]).unwrap();
        let processed = cli
            .process_image(
                &sxt_schema(),
                &request(vec![("stars", ExternalParameterValue::Bool(true))]),
                &image,
                &[],
                None,
                &mut |_| {},
            )
            .unwrap();
        for (restored, original) in processed.image.data.iter().zip(&image.data) {
            assert!((restored - original).abs() < original * 1e-6 + 1e-3);
        }
        let stars = processed.stars.unwrap();
        assert!((stars.data[1] - 65_535.0).abs() < 0.1);
    }

    #[cfg(unix)]
    #[test]
    fn a_stacks_uncovered_samples_come_back_uncovered_in_both_images() {
        let directory = tempfile::tempdir().unwrap();
        let cli = RcAstroCli::with_executable(fake_rc_astro(directory.path()));
        // A dim stack with an uncovered corner.
        let image = LinearImage::new(2, 2, 1, vec![f32::NAN, 1_000.0, 1_100.0, 1_200.0]).unwrap();
        let processed = cli
            .process_image(
                &sxt_schema(),
                &request(vec![("stars", ExternalParameterValue::Bool(true))]),
                &image,
                &[],
                None,
                &mut |_| {},
            )
            .unwrap();
        assert!(processed.image.data[0].is_nan());
        let stars = processed.stars.unwrap();
        assert!(stars.data[0].is_nan());
        for (restored, original) in processed.image.data[1..].iter().zip(&image.data[1..]) {
            assert!(
                (restored - original).abs() < 1e-2,
                "{restored} != {original}"
            );
        }
        // The tool saw the dim stack on the 16-bit scale, not stretched to
        // 1, and the uncovered corner as background, not NaN.
        let seen = FitsFrame::open(directory.path().join("seen-input.fits")).unwrap();
        assert!(seen.image.data.iter().all(|sample| sample.is_finite()));
        assert!((seen.image.data[3] - 1_200.0 / 65_535.0).abs() < 1e-6);
        assert!((stars.data[3] - 1_200.0).abs() < 1e-2);
    }

    #[cfg(unix)]
    #[test]
    fn a_stretched_image_splits_on_its_own_scale_even_with_a_sample_outside_it() {
        let directory = tempfile::tempdir().unwrap();
        let cli = RcAstroCli::with_executable(fake_rc_astro(directory.path()));
        let image = LinearImage::new(2, 1, 3, vec![-1e-4, 0.2, 0.3, 0.4, 0.5, 1.0001]).unwrap();
        cli.split_stars_with(&sxt_schema(), &image, None, &mut |_| {})
            .unwrap();
        // Clamped to 0..1 and sent as it is, not mapped onto the camera scale.
        let seen = FitsFrame::open(directory.path().join("seen-input.fits")).unwrap();
        assert_eq!(seen.image.data, vec![0.0, 0.2, 0.3, 0.4, 0.5, 1.0]);
    }

    #[cfg(unix)]
    #[test]
    fn without_the_stars_switch_no_sidecar_comes_back() {
        let directory = tempfile::tempdir().unwrap();
        let cli = RcAstroCli::with_executable(fake_rc_astro(directory.path()));
        let image = LinearImage::new(2, 2, 1, vec![0.1, 0.2, 0.3, 0.4]).unwrap();
        let processed = cli
            .process_image(
                &sxt_schema(),
                &request(vec![]),
                &image,
                &[],
                None,
                &mut |_| {},
            )
            .unwrap();
        assert!(processed.stars.is_none());
    }

    #[test]
    fn a_whole_number_is_accepted_for_a_float_parameter() {
        // JSON writers render 1.0 as 1; the untagged deserializer reads
        // that as an integer, which must still satisfy a float parameter.
        let mut schema = sxt_schema();
        schema.parameters[0].kind = ExternalParameterKind::Float {
            default: 0.2,
            min: 0.0,
            max: 2.0,
        };
        let arguments = build_arguments(
            &schema,
            &request(vec![("overlap", ExternalParameterValue::Int(1))]),
            "h",
            &[Path::new("/i")],
            Path::new("/o"),
        )
        .unwrap();
        let rendered = strings(&arguments);
        let position = rendered
            .iter()
            .position(|value| value == "--overlap")
            .unwrap();
        assert_eq!(rendered[position + 1], "1");
    }

    #[cfg(unix)]
    #[test]
    fn negative_samples_survive_the_round_trip() {
        // A background-subtracted stack holds negatives; the affine map
        // must bring them back instead of leaving them clamped at zero.
        let directory = tempfile::tempdir().unwrap();
        let cli = RcAstroCli::with_executable(fake_rc_astro(directory.path()));
        let image = LinearImage::new(2, 2, 1, vec![-50.0, 100.0, 0.0, 25.0]).unwrap();
        let processed = cli
            .process_image(
                &sxt_schema(),
                &request(vec![]),
                &image,
                &[],
                None,
                &mut |_| {},
            )
            .unwrap();
        for (restored, original) in processed.image.data.iter().zip(&image.data) {
            assert!(
                (restored - original).abs() < 1e-3,
                "expected {original}, got {restored}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_requested_stars_image_that_never_appears_is_an_error() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().unwrap();
        // A tool that ignores --stars entirely.
        let path = directory.path().join("rc-astro");
        std::fs::write(
            &path,
            r#"#!/bin/sh
out=""
input=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    --host|--depth|--device) shift 2 ;;
    --*|sxt|bxt|nxt) shift ;;
    *) input="$1"; shift ;;
  esac
done
cp "$input" "$out"
"#,
        )
        .unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        let cli = RcAstroCli::with_executable(path);
        let image = LinearImage::new(2, 2, 1, vec![0.1, 0.2, 0.3, 0.4]).unwrap();
        let error = cli
            .process_image(
                &sxt_schema(),
                &request(vec![("stars", ExternalParameterValue::Bool(true))]),
                &image,
                &[],
                None,
                &mut |_| {},
            )
            .unwrap_err();
        assert!(error.to_string().contains("stars image was requested"));
    }

    #[cfg(unix)]
    #[test]
    fn a_completely_silent_child_is_still_cancellable() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().unwrap();
        // Emits nothing at all: cancellation must fire from the polling
        // loop, not from a line arriving.
        let path = directory.path().join("rc-astro");
        std::fs::write(&path, "#!/bin/sh\nsleep 30\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        let cli = RcAstroCli::with_executable(path);
        let cancel = CancelSignal::new(|| true);
        let started = std::time::Instant::now();
        let error = cli
            .run_on_file(
                &sxt_schema(),
                &request(vec![]),
                Path::new("/dev/null"),
                &directory.path().join("out.fits"),
                Some(&cancel),
                &mut |_| {},
            )
            .unwrap_err();
        assert!(matches!(error, Error::Cancelled));
        assert!(started.elapsed() < std::time::Duration::from_secs(10));
    }

    #[cfg(unix)]
    #[test]
    fn a_failing_tool_with_a_chatty_stderr_neither_deadlocks_nor_loses_the_reason() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().unwrap();
        // 256 KiB of stderr overflows the pipe buffer: without a drain
        // thread this test hangs on the write while we block on stdout.
        let path = directory.path().join("rc-astro");
        std::fs::write(
            &path,
            "#!/bin/sh\ni=0\nwhile [ $i -lt 4096 ]; do echo 'stderr noise stderr noise stderr noise stderr noise' >&2; i=$((i+1)); done\necho 'model checksum mismatch' >&2\nexit 3\n",
        )
        .unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        let cli = RcAstroCli::with_executable(path);
        let error = cli
            .run_on_file(
                &sxt_schema(),
                &request(vec![]),
                Path::new("/dev/null"),
                &directory.path().join("out.fits"),
                None,
                &mut |_| {},
            )
            .unwrap_err();
        let message = error.to_string();
        assert!(message.contains("model checksum mismatch"), "{message}");
    }

    #[cfg(unix)]
    #[test]
    fn a_cancelled_run_reports_cancelled() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().unwrap();
        // A tool that emits one event then stalls, so cancellation lands
        // while the stream is open.
        let path = directory.path().join("rc-astro");
        std::fs::write(
            &path,
            "#!/bin/sh\necho '{\"event\":\"progress\",\"done\":1.0}'\nsleep 30\n",
        )
        .unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        let cli = RcAstroCli::with_executable(path);
        let cancel = CancelSignal::new({
            let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let flag = cancelled.clone();
            move || {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
                true
            }
        });
        let error = cli
            .run_on_file(
                &sxt_schema(),
                &request(vec![]),
                Path::new("/dev/null"),
                &directory.path().join("out.fits"),
                Some(&cancel),
                &mut |_| {},
            )
            .unwrap_err();
        assert!(matches!(error, Error::Cancelled));
    }

    #[test]
    #[ignore = "needs a licensed rc-astro CLI on PATH"]
    fn a_normalized_stack_with_overshooting_cores_survives_a_real_blurxterminator() {
        // A 0 to 1 stack: its sky at 0.013 and stars whose saturated cores
        // overshoot to 1.023, as a stack's resampling leaves them. Through
        // version 3 of the map it went out divided by 65535 and
        // BlurXTerminator 2.6.11 returned zeros.
        let cli = RcAstroCli::locate().expect("rc-astro on PATH");
        let schema = cli.tool_schema("bxt").unwrap();
        let (width, height) = (256, 256);
        let mut data: Vec<f32> = (0..width * height)
            .map(|i| 0.013 + 0.0005 * crate::exchange::tests_noise(i as u64))
            .collect();
        for (cx, cy) in [(64.0, 64.0), (180.0, 90.0), (120.0, 200.0)] {
            for y in 0..height {
                for x in 0..width {
                    let r2: f32 = (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2);
                    let sample = &mut data[y * width + x];
                    *sample = (*sample + 1.5 * (-r2 / 8.0).exp()).min(1.023);
                }
            }
        }
        let image = LinearImage::new(width, height, 1, data.clone()).unwrap();
        let request = ExternalToolRequest {
            tool: "bxt".into(),
            parameters: vec![],
            device: None,
        };
        let processed = cli
            .process_image(&schema, &request, &image, &[], None, &mut |_| {})
            .unwrap();
        let mut sky: Vec<f32> = processed.image.data.clone();
        let middle = sky.len() / 2;
        let median = *sky.select_nth_unstable_by(middle, f32::total_cmp).1;
        assert!((median - 0.013).abs() < 0.002, "sky came back at {median}");
        let peak = processed.image.data.iter().copied().fold(0.0, f32::max);
        assert!(peak > 0.5, "stars came back at {peak}");
    }
}
