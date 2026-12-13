//! Writing frames out as a video or as numbered images.

use crate::range::{DisplayRange, Primaries, SDR_WHITE_NITS, pq_signal, srgb_light};
use image::{Rgb32FImage, RgbImage};
use rayon::prelude::*;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};

/// Why frames could not be written.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{action} {}: {source}", path.display())]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("ffmpeg could not start: {0}")]
    FfmpegMissing(std::io::Error),
    #[error("ffmpeg failed: {0}")]
    Ffmpeg(String),
    /// The output cannot be written: not a video's name, or no folder.
    #[error("{0}")]
    Output(String),
    #[error("a frame is {got:?}, not the video's {expected:?}")]
    FrameSize {
        got: (u32, u32),
        expected: (u32, u32),
    },
    #[error("frames for H.264 need even sides; got {0}x{1}")]
    OddSize(u32, u32),
    #[error("could not write PNG frame {}: {source}", path.display())]
    Png {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },
    /// A sink of the caller's own refused a frame.
    #[error("the frame sink stopped: {0}")]
    Sink(String),
    #[error("OpenH264 encoding failed: {0}")]
    #[cfg(feature = "openh264")]
    OpenH264(String),
    #[error("MP4 muxing failed: {0}")]
    #[cfg(feature = "openh264")]
    Mp4(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Where rendered frames go.
pub trait FrameSink {
    /// Add the next frame.
    fn push(&mut self, frame: &RgbImage) -> Result<()>;
    /// Finish the output.
    fn finish(self: Box<Self>) -> Result<()>;
}

/// Where frames go as display values in floats
/// ([`crate::Parallax::frame_display`]): 1 is SDR white, and an HDR video's
/// highlights are above it. What an HDR encoder takes.
pub trait DisplaySink {
    /// Add the next frame.
    fn push(&mut self, frame: &Rgb32FImage) -> Result<()>;
    /// Finish the output.
    fn finish(self: Box<Self>) -> Result<()>;
}

/// A [`DisplaySink`] that hands each frame to a function, as [`FrameFn`]
/// does 8-bit frames. An error from the function stops the video.
pub struct DisplayFn<F> {
    frame: F,
}

impl<F: FnMut(&Rgb32FImage) -> std::result::Result<(), String>> DisplayFn<F> {
    pub fn new(frame: F) -> Self {
        Self { frame }
    }
}

impl<F: FnMut(&Rgb32FImage) -> std::result::Result<(), String>> DisplaySink for DisplayFn<F> {
    fn push(&mut self, frame: &Rgb32FImage) -> Result<()> {
        (self.frame)(frame).map_err(Error::Sink)
    }

    fn finish(self: Box<Self>) -> Result<()> {
        Ok(())
    }
}

/// A sink that hands each frame to a function: the way to feed frames to
/// an encoder of the caller's own, such as a platform's video encoder. An
/// error from the function stops the video.
pub struct FrameFn<F> {
    push: F,
}

impl<F: FnMut(&RgbImage) -> std::result::Result<(), String>> FrameFn<F> {
    pub fn new(push: F) -> Self {
        Self { push }
    }
}

impl<F: FnMut(&RgbImage) -> std::result::Result<(), String>> FrameSink for FrameFn<F> {
    fn push(&mut self, frame: &RgbImage) -> Result<()> {
        (self.push)(frame).map_err(Error::Sink)
    }

    fn finish(self: Box<Self>) -> Result<()> {
        Ok(())
    }
}

/// Common frame sizes by name, landscape; add `-portrait` to a name for
/// the same size on end.
pub const FRAME_SIZES: [(&str, (usize, usize)); 5] = [
    ("720p", (1280, 720)),
    ("1080p", (1920, 1080)),
    ("1440p", (2560, 1440)),
    ("4k", (3840, 2160)),
    ("2160p", (3840, 2160)),
];

/// A frame size as [`parse_frame_size_or_shape`] reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameSize {
    /// These sides, width then height.
    Fixed(usize, usize),
    /// The image's shape with this longer side, each side even, as a name
    /// ending `-image` gives: `4k-image` films a 4:3 image at 3840 × 2880,
    /// all of it.
    ImageShaped(usize),
}

impl FrameSize {
    /// The frame's width and height for an image of `width` × `height`.
    pub fn for_image(self, (width, height): (usize, usize)) -> (usize, usize) {
        match self {
            Self::Fixed(width, height) => (width, height),
            Self::ImageShaped(long) => {
                let short = |along: usize, across: usize| {
                    let side = long as f64 * along as f64 / across.max(1) as f64;
                    (((side / 2.0).round() as usize) * 2).clamp(16, long)
                };
                if width >= height {
                    (long, short(height, width))
                } else {
                    (short(width, height), long)
                }
            }
        }
    }
}

/// A frame size as [`parse_frame_size`] reads it, or a name from
/// [`FRAME_SIZES`] with `-image` in place of `-portrait`, such as
/// `4k-image`: that size's longer side, with the image's shape.
pub fn parse_frame_size_or_shape(text: &str) -> std::result::Result<FrameSize, String> {
    let lower = text.trim().to_ascii_lowercase();
    if let Some(name) = lower.strip_suffix("-image") {
        return FRAME_SIZES
            .iter()
            .find(|(known, _)| *known == name)
            .map(|&(_, (width, height))| FrameSize::ImageShaped(width.max(height)))
            .ok_or_else(|| {
                let names: Vec<&str> = FRAME_SIZES.iter().map(|(name, _)| *name).collect();
                format!("{text}: -image follows one of {}", names.join(", "))
            });
    }
    parse_frame_size(text).map(|(width, height)| FrameSize::Fixed(width, height))
}

/// A frame size: a name from [`FRAME_SIZES`] such as `1080p` or `4k`, the
/// same with `-portrait` for its tall form (`1080p-portrait` is 1080 wide
/// and 1920 high), or `WIDTHxHEIGHT`. Sides must be even, as H.264 needs,
/// and at least 16. A name ending `-image` needs the image; see
/// [`parse_frame_size_or_shape`].
pub fn parse_frame_size(text: &str) -> std::result::Result<(usize, usize), String> {
    let lower = text.trim().to_ascii_lowercase();
    if lower.ends_with("-image") {
        return Err(format!(
            "{text} takes the image's shape, so it is known only with the image"
        ));
    }
    let (name, portrait) = match lower.strip_suffix("-portrait") {
        Some(name) => (name, true),
        None => (lower.as_str(), false),
    };
    if let Some(&(_, (width, height))) = FRAME_SIZES.iter().find(|(known, _)| *known == name) {
        return Ok(if portrait {
            (height, width)
        } else {
            (width, height)
        });
    }
    let names: Vec<&str> = FRAME_SIZES.iter().map(|(name, _)| *name).collect();
    let (width, height) = lower.split_once('x').ok_or_else(|| {
        format!(
            "expected WIDTHxHEIGHT or one of {} (with -portrait for tall); got {text}",
            names.join(", ")
        )
    })?;
    let number = |part: &str| {
        part.trim()
            .parse::<usize>()
            .map_err(|error| format!("{part}: {error}"))
    };
    let size = (number(width)?, number(height)?);
    if size.0 < 16 || size.1 < 16 || size.0 % 2 != 0 || size.1 % 2 != 0 {
        return Err(format!("{text}: sides must be even and at least 16"));
    }
    Ok(size)
}

/// Video settings shared by the encoders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoSettings {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// Target bitrate for encoders that take one, bits per second.
    pub bitrate: u32,
}

/// The encoders' 4:2:0 frames have even sides.
fn even_sides(settings: &VideoSettings) -> Result<()> {
    if settings.width.is_multiple_of(2) && settings.height.is_multiple_of(2) {
        Ok(())
    } else {
        Err(Error::OddSize(settings.width, settings.height))
    }
}

fn check_size(got: (u32, u32), settings: &VideoSettings) -> Result<()> {
    let expected = (settings.width, settings.height);
    if got != expected {
        return Err(Error::FrameSize { got, expected });
    }
    Ok(())
}

/// An MP4, MOV or Matroska video through an `ffmpeg` executable, fed raw
/// RGB on its standard input. Dropped before [`FrameSink::finish`] (the
/// video stopped or failed), it stops ffmpeg and removes the unfinished
/// file, which would otherwise play as a shorter, finished-looking video.
pub struct FfmpegSink {
    child: Child,
    stdin: Option<ChildStdin>,
    settings: VideoSettings,
    output: PathBuf,
    finished: bool,
}

/// ffmpeg's muxer for `output`'s extension: MP4 (`.mp4`, `.m4v`), QuickTime
/// (`.mov`) or Matroska (`.mkv`). Named outright, so a slip such as `-o
/// image.tif` cannot overwrite an image with a video frame, and a name
/// without an extension gets a plain answer.
fn container(output: &Path) -> Result<&'static str> {
    let extension = output
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase);
    match extension.as_deref() {
        Some("mp4" | "m4v") => Ok("mp4"),
        Some("mov") => Ok("mov"),
        Some("mkv") => Ok("matroska"),
        _ => Err(Error::Output(format!(
            "{} is not a video file name: end it in .mp4, .m4v, .mov or .mkv",
            output.display()
        ))),
    }
}

/// The video codec ffmpeg writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Codec {
    /// H.264, which every player takes: libx264, else libopenh264.
    #[default]
    H264,
    /// HEVC (H.265) with libx265: about a fifth smaller for the same look,
    /// and slower to encode, tagged so Apple's players open it.
    Hevc,
}

impl Codec {
    /// The codec named `h264` (or `avc`, `x264`) or `hevc` (or `h265`,
    /// `x265`).
    pub fn parse(text: &str) -> std::result::Result<Self, String> {
        match text.trim().to_ascii_lowercase().as_str() {
            "h264" | "h.264" | "avc" | "x264" => Ok(Self::H264),
            "hevc" | "h265" | "h.265" | "x265" => Ok(Self::Hevc),
            other => Err(format!("the codec is h264 or hevc; got {other}")),
        }
    }
}

impl FfmpegSink {
    /// Whether `ffmpeg` (or `executable`) can write `output` in `codec`:
    /// it runs and has the encoder, the name is a video's, and its folder
    /// is there. Worth asking before the slow work a video needs.
    pub fn check(executable: &Path, output: &Path, codec: Codec) -> Result<()> {
        container(output)?;
        let folder = output
            .parent()
            .filter(|folder| !folder.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        if !folder.is_dir() {
            return Err(Error::Output(format!(
                "{} has no folder {} to go in",
                output.display(),
                folder.display()
            )));
        }
        Self::encoder(executable, codec, 0).map(|_| ())
    }

    /// The arguments choosing `codec`'s encoder in the `executable`'s
    /// ffmpeg, at `bitrate` where it takes one.
    fn encoder(executable: &Path, codec: Codec, bitrate: u32) -> Result<Vec<String>> {
        let encoders = Command::new(executable)
            .args(["-hide_banner", "-encoders"])
            .stderr(Stdio::null())
            .output()
            .map_err(Error::FfmpegMissing)?;
        let encoders = String::from_utf8_lossy(&encoders.stdout);
        let has = |name: &str| encoders.split_whitespace().any(|word| word == name);
        let bitrate = bitrate.to_string();
        let codec: Vec<&str> = if codec == Codec::Hevc {
            if !has("libx265") {
                return Err(Error::Ffmpeg(
                    "this ffmpeg has no libx265 HEVC encoder; use H.264".into(),
                ));
            }
            vec![
                "-c:v",
                "libx265",
                "-preset",
                "slow",
                "-crf",
                "18",
                "-tag:v",
                "hvc1",
                "-x265-params",
                "log-level=error:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited",
            ]
        } else if has("libx264") {
            vec!["-c:v", "libx264", "-preset", "slow", "-crf", "16"]
        } else if has("libopenh264") {
            vec![
                "-c:v",
                "libopenh264",
                "-b:v",
                &bitrate,
                "-allow_skip_frames",
                "0",
            ]
        } else {
            return Err(Error::Ffmpeg(
                "this ffmpeg has neither the libx264 nor the libopenh264 H.264 encoder".into(),
            ));
        };
        Ok(codec.into_iter().map(String::from).collect())
    }

    /// Start `ffmpeg` (or the program `executable` names) writing `output`
    /// in `codec`, in the container its extension names (see
    /// [`Self::check`]). H.264 uses libx264 when the build has it, else
    /// Cisco's libopenh264, which builds without the x264 encoder (Fedora's
    /// ffmpeg-free among them) carry; HEVC uses libx265. Colours are
    /// converted and tagged as BT.709, which players assume for HD video.
    pub fn start(
        executable: &Path,
        output: &Path,
        settings: VideoSettings,
        codec: Codec,
    ) -> Result<Self> {
        // Refused before ffmpeg is asked for its encoders, so the answer
        // is the same with no ffmpeg on the computer.
        even_sides(&settings)?;
        let codec = Self::encoder(executable, codec, settings.bitrate)?;
        Self::spawn(
            executable,
            output,
            settings,
            &codec,
            &Signal {
                frames: "rgb24",
                matrix: "bt709",
                primaries: "bt709",
                transfer: "bt709",
                written: "yuv420p",
            },
        )
    }

    /// Start ffmpeg writing `output` with the encoder arguments `codec`,
    /// fed raw frames on its standard input and converting and tagging
    /// them as `signal` says.
    fn spawn(
        executable: &Path,
        output: &Path,
        settings: VideoSettings,
        codec: &[String],
        signal: &Signal,
    ) -> Result<Self> {
        even_sides(&settings)?;
        let format = container(output)?;
        let Signal {
            frames,
            matrix,
            primaries,
            transfer,
            written,
        } = signal;
        // `file:` keeps a name with a colon or a leading dash a file name.
        let mut target = std::ffi::OsString::from("file:");
        target.push(output);
        let mut child = Command::new(executable)
            .args(["-hide_banner", "-loglevel", "error", "-y"])
            .args(["-f", "rawvideo", "-pix_fmt", frames])
            .args(["-s", &format!("{}x{}", settings.width, settings.height)])
            .args(["-r", &settings.fps.to_string(), "-i", "-"])
            .args(codec)
            .args([
                "-vf",
                &format!(
                    "scale=out_color_matrix={matrix}:out_range=tv,setparams=colorspace={matrix}:\
                     color_primaries={primaries}:color_trc={transfer}:range=tv"
                ),
            ])
            .args(["-colorspace", matrix, "-color_primaries", primaries])
            .args(["-color_trc", transfer, "-color_range", "tv"])
            .args(["-pix_fmt", written, "-movflags", "+faststart"])
            .args(["-f", format])
            .arg(target)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(Error::FfmpegMissing)?;
        let stdin = child.stdin.take();
        Ok(Self {
            child,
            stdin,
            settings,
            output: output.to_owned(),
            finished: false,
        })
    }

    /// Hand ffmpeg the bytes of a frame.
    fn write(&mut self, frame: &[u8]) -> Result<()> {
        let Some(stdin) = self.stdin.as_mut() else {
            return Err(Error::Ffmpeg("ffmpeg has already stopped".into()));
        };
        if let Err(error) = stdin.write_all(frame) {
            // ffmpeg quit; its own message says why.
            drop(self.stdin.take());
            let mut message = String::new();
            if let Some(mut stderr) = self.child.stderr.take() {
                let _ = std::io::Read::read_to_string(&mut stderr, &mut message);
            }
            let _ = self.child.wait();
            return Err(Error::Ffmpeg(format!(
                "stopped taking frames ({error}): {}",
                message.trim()
            )));
        }
        Ok(())
    }

    /// Whether `executable` runs as ffmpeg.
    pub fn available(executable: &Path) -> bool {
        Command::new(executable)
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    }
}

impl FrameSink for FfmpegSink {
    fn push(&mut self, frame: &RgbImage) -> Result<()> {
        check_size(frame.dimensions(), &self.settings)?;
        self.write(frame.as_raw())
    }

    fn finish(mut self: Box<Self>) -> Result<()> {
        drop(self.stdin.take());
        let mut message = String::new();
        if let Some(mut stderr) = self.child.stderr.take() {
            let _ = std::io::Read::read_to_string(&mut stderr, &mut message);
        }
        let status = self.child.wait().map_err(|source| Error::Io {
            action: "waiting for",
            path: PathBuf::from("ffmpeg"),
            source,
        })?;
        if status.success() {
            self.finished = true;
            Ok(())
        } else {
            Err(Error::Ffmpeg(message.trim().to_owned()))
        }
    }
}

impl Drop for FfmpegSink {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        // Stopped or failed: no ffmpeg left behind, and no file that looks
        // finished.
        drop(self.stdin.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.output);
    }
}

/// How ffmpeg reads the frames it is fed and writes the video's colours.
struct Signal {
    /// The pixel format of the raw frames.
    frames: &'static str,
    matrix: &'static str,
    primaries: &'static str,
    transfer: &'static str,
    /// The pixel format written.
    written: &'static str,
}

/// An HDR10 video through an `ffmpeg` executable: HEVC with libx265, 10
/// bits a channel, BT.2020 colours on the PQ curve (SMPTE ST 2084), with
/// SDR white at [`SDR_WHITE_NITS`], in an MP4, MOV or Matroska file by its
/// extension. It takes a video's frames as display values
/// ([`crate::Parallax::render_display`]) on the sRGB curve carried on above
/// white. Dropped before [`DisplaySink::finish`], it stops ffmpeg and
/// removes the unfinished file, as [`FfmpegSink`] does.
pub struct FfmpegHdrSink {
    ffmpeg: FfmpegSink,
    signal: Hdr10Signal,
    /// A frame as ffmpeg takes it: 16 bits a channel, little-endian.
    frame: Vec<u8>,
}

impl FfmpegHdrSink {
    /// Whether `ffmpeg` (or `executable`) can write `output` as HDR10: it
    /// runs, its libx265 encodes 10 bits, the name is a video's, and its
    /// folder is there.
    pub fn check(executable: &Path, output: &Path) -> Result<()> {
        FfmpegSink::check(executable, output, Codec::Hevc)?;
        let encoder = Command::new(executable)
            .args(["-hide_banner", "-h", "encoder=libx265"])
            .stderr(Stdio::null())
            .output()
            .map_err(Error::FfmpegMissing)?;
        if String::from_utf8_lossy(&encoder.stdout).contains("yuv420p10le") {
            Ok(())
        } else {
            Err(Error::Ffmpeg(
                "this ffmpeg's libx265 encodes 8 bits only; HDR needs 10".into(),
            ))
        }
    }

    /// Start `ffmpeg` (or the program `executable` names) writing `output`
    /// as HDR10. The frames' red, green and blue are `primaries`'; the
    /// brightest value they hold is `range`'s peak, which the video names
    /// as its brightest light.
    pub fn start(
        executable: &Path,
        output: &Path,
        settings: VideoSettings,
        primaries: Primaries,
        range: DisplayRange,
    ) -> Result<Self> {
        let signal = Hdr10Signal::new(primaries, range);
        let brightest = signal.brightest_nits();
        // A P3 mastering screen with a D65 white, in units of 0.0001
        // candelas a square metre.
        let mastering = (signal.mastering_nits() * 10_000.0) as u32;
        let codec = [
            "-c:v",
            "libx265",
            "-preset",
            "slow",
            "-crf",
            "16",
            "-tag:v",
            "hvc1",
            "-x265-params",
            &format!(
                "log-level=error:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:\
                 range=limited:hdr10=1:repeat-headers=1:\
                 master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)\
                 L({mastering},1):max-cll={brightest},0"
            ),
        ]
        .map(String::from);
        let ffmpeg = FfmpegSink::spawn(
            executable,
            output,
            settings,
            &codec,
            &Signal {
                frames: "rgb48le",
                matrix: "bt2020nc",
                primaries: "bt2020",
                transfer: "smpte2084",
                written: "yuv420p10le",
            },
        )?;
        Ok(Self {
            ffmpeg,
            signal,
            frame: vec![0; settings.width as usize * settings.height as usize * 6],
        })
    }
}

/// A video's frames as an HDR10 signal: BT.2020 red, green and blue on
/// the PQ curve (SMPTE ST 2084), with SDR white at [`SDR_WHITE_NITS`]. It
/// takes frames as display values ([`crate::Parallax::render_display`]) on
/// the sRGB curve carried on above white.
///
/// [`FfmpegHdrSink`] writes this signal. A host that feeds an encoder of
/// its own, such as a platform's video encoder, makes each frame's signal
/// here inside a [`DisplayFn`], and gives the encoder the light levels
/// below.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hdr10Signal {
    to_rec2020: [[f32; 3]; 3],
    brightest: f32,
}

impl Hdr10Signal {
    /// The signal of frames whose red, green and blue are `primaries`'
    /// and whose brightest value is `range`'s peak.
    pub fn new(primaries: Primaries, range: DisplayRange) -> Self {
        Self {
            to_rec2020: primaries.to_rec2020(),
            brightest: (SDR_WHITE_NITS * srgb_light(range.peak()))
                .round()
                .clamp(SDR_WHITE_NITS, 10_000.0),
        }
    }

    /// The brightest light the video holds, in candelas a square metre:
    /// its maximum content light level, for a screen that maps it.
    pub fn brightest_nits(&self) -> f32 {
        self.brightest
    }

    /// The brightest light of the screen the video is said to be mastered
    /// on, in candelas a square metre: as bright as the video, and 1,000
    /// at least.
    pub fn mastering_nits(&self) -> f32 {
        self.brightest.max(1_000.0)
    }

    /// The signal of one display pixel: red, green and blue, each in 16
    /// bits.
    pub fn pixel(&self, display: [f32; 3]) -> [u16; 3] {
        let light = display.map(srgb_light);
        self.to_rec2020.map(|row| {
            let light = row[0] * light[0] + row[1] * light[1] + row[2] * light[2];
            (pq_signal(light * SDR_WHITE_NITS) * 65_535.0 + 0.5) as u16
        })
    }

    /// The signal of `frame` into `signal`: red, green and blue
    /// interleaved, three values a pixel. `signal` must hold as many
    /// values as the frame.
    pub fn frame(&self, frame: &Rgb32FImage, signal: &mut [u16]) {
        assert_eq!(
            signal.len(),
            frame.as_raw().len(),
            "the signal has three values for each pixel of the frame"
        );
        signal
            .par_chunks_exact_mut(3)
            .zip(frame.as_raw().par_chunks_exact(3))
            .for_each(|(out, display)| {
                out.copy_from_slice(&self.pixel([display[0], display[1], display[2]]));
            });
    }
}

impl DisplaySink for FfmpegHdrSink {
    fn push(&mut self, frame: &Rgb32FImage) -> Result<()> {
        check_size(frame.dimensions(), &self.ffmpeg.settings)?;
        let signal = self.signal;
        self.frame
            .par_chunks_exact_mut(6)
            .zip(frame.as_raw().par_chunks_exact(3))
            .for_each(|(out, display)| {
                let pixel = signal.pixel([display[0], display[1], display[2]]);
                for (bytes, value) in out.as_chunks_mut::<2>().0.iter_mut().zip(pixel) {
                    *bytes = value.to_le_bytes();
                }
            });
        self.ffmpeg.write(&self.frame)
    }

    fn finish(self: Box<Self>) -> Result<()> {
        Box::new(self.ffmpeg).finish()
    }
}

/// Numbered PNG files, `frame-00000.png` onward, in a directory.
pub struct PngSequence {
    directory: PathBuf,
    next: usize,
    settings: VideoSettings,
}

impl PngSequence {
    /// Frames into `directory`, made if need be. Frames an earlier, longer
    /// video left there (`frame-NNNNN.png`) are removed first, so a
    /// `frame-%05d.png` pattern reads this video alone.
    pub fn new(directory: &Path, settings: VideoSettings) -> Result<Self> {
        std::fs::create_dir_all(directory).map_err(|source| Error::Io {
            action: "creating",
            path: directory.to_owned(),
            source,
        })?;
        let stale = |name: &str| {
            name.strip_prefix("frame-")
                .and_then(|rest| rest.strip_suffix(".png"))
                .is_some_and(|number| {
                    number.len() == 5 && number.bytes().all(|b| b.is_ascii_digit())
                })
        };
        for entry in std::fs::read_dir(directory).into_iter().flatten().flatten() {
            if entry.file_name().to_str().is_some_and(stale) {
                std::fs::remove_file(entry.path()).map_err(|source| Error::Io {
                    action: "removing",
                    path: entry.path(),
                    source,
                })?;
            }
        }
        Ok(Self {
            directory: directory.to_owned(),
            next: 0,
            settings,
        })
    }
}

impl FrameSink for PngSequence {
    fn push(&mut self, frame: &RgbImage) -> Result<()> {
        check_size(frame.dimensions(), &self.settings)?;
        let path = self.directory.join(format!("frame-{:05}.png", self.next));
        frame
            .save(&path)
            .map_err(|source| Error::Png { path, source })?;
        self.next += 1;
        Ok(())
    }

    fn finish(self: Box<Self>) -> Result<()> {
        Ok(())
    }
}

#[cfg(feature = "openh264")]
pub use self::openh264_sink::OpenH264Sink;

#[cfg(feature = "openh264")]
mod openh264_sink {
    use super::*;
    use openh264::OpenH264API;
    use openh264::encoder::{BitRate, Encoder, EncoderConfig, FrameRate};
    use openh264::formats::{RgbSliceU8, YUVBuffer};

    /// H.264 MP4 encoded in process with Cisco's OpenH264, for hosts without
    /// ffmpeg. Its colours are converted with the BT.601 matrix and left
    /// untagged, so players assuming BT.709 shift them a little; ffmpeg
    /// converts and tags BT.709.
    pub struct OpenH264Sink {
        encoder: Encoder,
        writer: mp4::Mp4Writer<std::io::BufWriter<std::fs::File>>,
        settings: VideoSettings,
        track_added: bool,
        frame: u64,
        output: PathBuf,
    }

    impl OpenH264Sink {
        pub fn start(output: &Path, settings: VideoSettings) -> Result<Self> {
            if !settings.width.is_multiple_of(2) || !settings.height.is_multiple_of(2) {
                return Err(Error::OddSize(settings.width, settings.height));
            }
            // Skipping frames to hold the bitrate would drop them from the
            // video, shortening it.
            let config = EncoderConfig::new()
                .bitrate(BitRate::from_bps(settings.bitrate))
                .max_frame_rate(FrameRate::from_hz(settings.fps as f32))
                .skip_frames(false);
            let encoder = Encoder::with_api_config(OpenH264API::from_source(), config)
                .map_err(|error| Error::OpenH264(error.to_string()))?;
            let file = std::fs::File::create(output).map_err(|source| Error::Io {
                action: "creating",
                path: output.to_owned(),
                source,
            })?;
            let writer = mp4::Mp4Writer::write_start(
                std::io::BufWriter::new(file),
                &mp4::Mp4Config {
                    major_brand: str::parse("isom").expect("valid brand"),
                    minor_version: 512,
                    compatible_brands: ["isom", "iso2", "avc1", "mp41"]
                        .into_iter()
                        .map(|brand| str::parse(brand).expect("valid brand"))
                        .collect(),
                    timescale: settings.fps * 1000,
                },
            )
            .map_err(|error| Error::Mp4(error.to_string()))?;
            Ok(Self {
                encoder,
                writer,
                settings,
                track_added: false,
                frame: 0,
                output: output.to_owned(),
            })
        }
    }

    /// Split an Annex B stream into its NAL units, without start codes.
    fn nal_units(stream: &[u8]) -> Vec<&[u8]> {
        let mut units = Vec::new();
        let mut start = None;
        let mut index = 0;
        while index + 3 <= stream.len() {
            let three = stream[index..index + 3] == [0, 0, 1];
            let four = index + 4 <= stream.len() && stream[index..index + 4] == [0, 0, 0, 1];
            if three || four {
                if let Some(begin) = start {
                    units.push(&stream[begin..index]);
                }
                index += if four { 4 } else { 3 };
                start = Some(index);
            } else {
                index += 1;
            }
        }
        if let Some(begin) = start {
            units.push(&stream[begin..]);
        }
        units
    }

    impl FrameSink for OpenH264Sink {
        fn push(&mut self, frame: &RgbImage) -> Result<()> {
            check_size(frame.dimensions(), &self.settings)?;
            let (width, height) = (self.settings.width as usize, self.settings.height as usize);
            let rgb = RgbSliceU8::new(frame.as_raw(), (width, height));
            let yuv = YUVBuffer::from_rgb_source(rgb);
            let bitstream = self
                .encoder
                .encode(&yuv)
                .map_err(|error| Error::OpenH264(error.to_string()))?;
            let stream = bitstream.to_vec();
            let units = nal_units(&stream);
            let mut sps = None;
            let mut pps = None;
            let mut sample = Vec::new();
            let mut is_sync = false;
            for unit in units {
                let Some(&header) = unit.first() else {
                    continue;
                };
                match header & 0x1f {
                    7 => sps = Some(unit.to_vec()),
                    8 => pps = Some(unit.to_vec()),
                    kind => {
                        if kind == 5 {
                            is_sync = true;
                        }
                        sample.extend_from_slice(&(unit.len() as u32).to_be_bytes());
                        sample.extend_from_slice(unit);
                    }
                }
            }
            if !self.track_added {
                let (Some(sps), Some(pps)) = (sps, pps) else {
                    return Err(Error::OpenH264(
                        "the first frame carried no SPS and PPS".into(),
                    ));
                };
                self.writer
                    .add_track(&mp4::TrackConfig {
                        track_type: mp4::TrackType::Video,
                        timescale: self.settings.fps * 1000,
                        language: "und".into(),
                        media_conf: mp4::MediaConfig::AvcConfig(mp4::AvcConfig {
                            width: self.settings.width as u16,
                            height: self.settings.height as u16,
                            seq_param_set: sps,
                            pic_param_set: pps,
                        }),
                    })
                    .map_err(|error| Error::Mp4(error.to_string()))?;
                self.track_added = true;
            }
            if sample.is_empty() {
                // Time moves on all the same.
                self.frame += 1;
                return Ok(());
            }
            self.writer
                .write_sample(
                    1,
                    &mp4::Mp4Sample {
                        start_time: self.frame * 1000,
                        duration: 1000,
                        rendering_offset: 0,
                        is_sync,
                        bytes: mp4::Bytes::from(sample),
                    },
                )
                .map_err(|error| Error::Mp4(error.to_string()))?;
            self.frame += 1;
            Ok(())
        }

        fn finish(mut self: Box<Self>) -> Result<()> {
            self.writer
                .write_end()
                .map_err(|error| Error::Mp4(format!("{}: {error}", self.output.display())))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn nal_units_split_on_three_and_four_byte_start_codes() {
            let stream = [
                0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 0, 0, 0, 1, 0x65, 4, 5,
            ];
            let units = nal_units(&stream);
            assert_eq!(
                units,
                vec![&[0x67, 1, 2][..], &[0x68, 3][..], &[0x65, 4, 5][..]]
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_sizes_parse_by_name_and_by_sides() {
        assert_eq!(parse_frame_size("1080p"), Ok((1920, 1080)));
        assert_eq!(parse_frame_size("4K"), Ok((3840, 2160)));
        assert_eq!(parse_frame_size("720p-portrait"), Ok((720, 1280)));
        assert_eq!(parse_frame_size("1920x1080"), Ok((1920, 1080)));
        assert_eq!(parse_frame_size("1080X1350"), Ok((1080, 1350)));
        assert!(parse_frame_size("4k-image").is_err());
        // The image's shape, at the named size's longer side.
        let shaped = parse_frame_size_or_shape("4K-image").unwrap();
        assert_eq!(shaped, FrameSize::ImageShaped(3840));
        assert_eq!(shaped.for_image((9213, 6943)), (3840, 2894));
        assert_eq!(shaped.for_image((3000, 4000)), (2880, 3840));
        assert_eq!(shaped.for_image((8000, 10)), (3840, 16));
        assert_eq!(
            parse_frame_size_or_shape("720p-portrait"),
            Ok(FrameSize::Fixed(720, 1280))
        );
        assert!(parse_frame_size_or_shape("8k-image").is_err());
        for bad in ["1921x1080", "8x8", "8k", "1080p-sideways", "big"] {
            assert!(parse_frame_size(bad).is_err(), "{bad}");
        }
    }

    fn small() -> VideoSettings {
        VideoSettings {
            width: 64,
            height: 48,
            fps: 10,
            bitrate: 1_000_000,
        }
    }

    #[test]
    fn a_video_name_must_be_a_videos_in_a_folder_that_is_there() {
        for name in ["frame.tif", "video", "notes.txt"] {
            assert!(container(Path::new(name)).is_err(), "{name}");
        }
        assert_eq!(container(Path::new("a/B.MP4")).unwrap(), "mp4");
        assert_eq!(container(Path::new("b.mkv")).unwrap(), "matroska");
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("no-such-folder").join("out.mp4");
        assert!(FfmpegSink::check(Path::new("ffmpeg"), &missing, Codec::H264).is_err());
    }

    #[test]
    fn an_hdr_pixel_is_pq_light_in_bt2020() {
        let signal = |nits: f32| (pq_signal(nits) * 65_535.0 + 0.5) as u16;
        // SDR white is 203 nits whatever its primaries, and black is black.
        for primaries in [Primaries::Srgb, Primaries::DisplayP3, Primaries::Rec2020] {
            let white = Hdr10Signal::new(primaries, DisplayRange::hdr(2.0)).pixel([1.0; 3]);
            for channel in white {
                assert!(channel.abs_diff(signal(SDR_WHITE_NITS)) <= 8, "{white:?}");
            }
            assert_eq!(
                Hdr10Signal::new(primaries, DisplayRange::hdr(2.0)).pixel([0.0; 3]),
                [0; 3]
            );
        }
        // A highlight above white is brighter: twice the display value on
        // the sRGB curve is about five times the light.
        let bright = Hdr10Signal::new(Primaries::Rec2020, DisplayRange::hdr(2.0)).pixel([2.0; 3]);
        assert!(bright[0].abs_diff(signal(SDR_WHITE_NITS * srgb_light(2.0))) <= 1);
        assert!(bright[0] > signal(1_000.0));
        // sRGB's red sits inside BT.2020: mostly red, some green, a little
        // blue.
        let red = Hdr10Signal::new(Primaries::Srgb, DisplayRange::hdr(2.0)).pixel([1.0, 0.0, 0.0]);
        assert!(red[0] > red[1] && red[1] > red[2] && red[2] > 0, "{red:?}");
        // A colour the frames' primaries cannot make is not below black.
        let green =
            Hdr10Signal::new(Primaries::DisplayP3, DisplayRange::hdr(2.0)).pixel([0.0, 1.0, 0.0]);
        assert!(green[1] > green[0], "{green:?}");
        // A frame's signal is each pixel's, and the light levels are the
        // video's brightest and a mastering screen of 1,000 at least.
        let signal = Hdr10Signal::new(Primaries::Rec2020, DisplayRange::hdr(2.0));
        let frame = Rgb32FImage::from_fn(2, 1, |x, _| image::Rgb([x as f32 * 2.0; 3]));
        let mut values = [1_u16; 6];
        signal.frame(&frame, &mut values);
        assert_eq!(values[..3], [0; 3]);
        assert_eq!(values[3..], signal.pixel([2.0; 3]));
        let brightest = (SDR_WHITE_NITS * srgb_light(2.0)).round();
        assert_eq!(signal.brightest_nits(), brightest);
        assert_eq!(signal.mastering_nits(), brightest);
        let sdr = Hdr10Signal::new(Primaries::Srgb, DisplayRange::SDR);
        assert_eq!(sdr.brightest_nits(), SDR_WHITE_NITS);
        assert_eq!(sdr.mastering_nits(), 1_000.0);
    }

    #[test]
    fn ffmpeg_writes_an_hdr10_video_and_cleans_up_one_it_did_not_finish() {
        let ffmpeg = Path::new("ffmpeg");
        if !FfmpegSink::available(ffmpeg)
            || FfmpegHdrSink::check(ffmpeg, Path::new("probe.mp4")).is_err()
        {
            eprintln!("no ffmpeg with a 10-bit libx265; skipped");
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("hdr.mp4");
        let range = DisplayRange::hdr(2.0);
        let mut sink = Box::new(
            FfmpegHdrSink::start(ffmpeg, &path, small(), Primaries::Rec2020, range).unwrap(),
        );
        // A frame of the wrong size is refused.
        assert!(matches!(
            sink.push(&Rgb32FImage::new(2, 2)),
            Err(Error::FrameSize { .. })
        ));
        let white = Rgb32FImage::from_pixel(64, 48, image::Rgb([1.0; 3]));
        for _ in 0..5 {
            sink.push(&white).unwrap();
        }
        sink.finish().unwrap();
        assert!(std::fs::metadata(&path).unwrap().len() > 0);
        // Ten bits, tagged BT.2020 on the PQ curve, where ffprobe can say.
        if let Ok(probe) = Command::new("ffprobe")
            .args(["-v", "error", "-select_streams", "v", "-show_entries"])
            .arg("stream=pix_fmt,color_space,color_primaries,color_transfer")
            .args(["-of", "csv=p=0"])
            .arg(&path)
            .output()
        {
            let tags = String::from_utf8_lossy(&probe.stdout);
            // ffprobe gives the matrix, then the curve, then the primaries.
            assert_eq!(tags.trim(), "yuv420p10le,bt2020nc,smpte2084,bt2020");
        }
        // Read back, SDR white is PQ's signal for 203 nits.
        let read = Command::new(ffmpeg)
            .args(["-v", "error", "-i"])
            .arg(&path)
            .args([
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb48le",
                "-",
            ])
            .output()
            .unwrap();
        assert_eq!(read.stdout.len(), 64 * 48 * 6);
        let mean = read
            .stdout
            .as_chunks::<2>()
            .0
            .iter()
            .map(|bytes| f64::from(u16::from_le_bytes(*bytes)))
            .sum::<f64>()
            / (64.0 * 48.0 * 3.0)
            / 65_535.0;
        let expected = f64::from(pq_signal(SDR_WHITE_NITS));
        assert!((mean - expected).abs() < 0.01, "{mean} for {expected}");
        // Stopped early: no partial file.
        let stopped = directory.path().join("stopped.mp4");
        let mut sink =
            FfmpegHdrSink::start(ffmpeg, &stopped, small(), Primaries::Srgb, range).unwrap();
        sink.push(&white).unwrap();
        drop(sink);
        assert!(!stopped.exists());
    }

    #[test]
    fn ffmpeg_writes_a_video_and_cleans_up_one_it_did_not_finish() {
        if !FfmpegSink::available(Path::new("ffmpeg"))
            || FfmpegSink::check(Path::new("ffmpeg"), Path::new("probe.mp4"), Codec::H264).is_err()
        {
            eprintln!("no ffmpeg with an H.264 encoder; skipped");
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        // A name ffmpeg would read as a protocol, or an option, without
        // the `file:` prefix.
        let finished = directory.path().join("-M42:Orion.mp4");
        let mut sink = Box::new(
            FfmpegSink::start(Path::new("ffmpeg"), &finished, small(), Codec::H264).unwrap(),
        );
        for _ in 0..5 {
            sink.push(&RgbImage::from_pixel(64, 48, image::Rgb([200, 40, 40])))
                .unwrap();
        }
        sink.finish().unwrap();
        assert!(std::fs::metadata(&finished).unwrap().len() > 0);
        // Tagged BT.709 throughout, in both codecs, where ffprobe can say.
        for codec in [Codec::H264, Codec::Hevc] {
            let path = directory.path().join(format!("{codec:?}.mp4"));
            let Ok(mut sink) = FfmpegSink::start(Path::new("ffmpeg"), &path, small(), codec) else {
                continue;
            };
            sink.push(&RgbImage::from_pixel(64, 48, image::Rgb([40, 200, 40])))
                .unwrap();
            Box::new(sink).finish().unwrap();
            let Ok(probe) = Command::new("ffprobe")
                .args(["-v", "error", "-select_streams", "v", "-show_entries"])
                .arg("stream=color_space,color_primaries,color_transfer")
                .args(["-of", "csv=p=0"])
                .arg(&path)
                .output()
            else {
                continue;
            };
            let tags = String::from_utf8_lossy(&probe.stdout);
            assert_eq!(tags.trim(), "bt709,bt709,bt709", "{codec:?}");
        }
        // Stopped early: no partial file, and ffmpeg waited for.
        let stopped = directory.path().join("stopped.mp4");
        let mut sink =
            FfmpegSink::start(Path::new("ffmpeg"), &stopped, small(), Codec::H264).unwrap();
        sink.push(&RgbImage::new(64, 48)).unwrap();
        let id = sink.child.id();
        drop(sink);
        assert!(!stopped.exists());
        assert!(!Path::new(&format!("/proc/{id}")).exists() || cfg!(not(target_os = "linux")));
    }

    #[test]
    fn png_sequences_number_their_frames_and_check_sizes() {
        let directory = tempfile::tempdir().unwrap();
        let settings = VideoSettings {
            width: 4,
            height: 2,
            fps: 30,
            bitrate: 1_000_000,
        };
        let mut sink: Box<dyn FrameSink> =
            Box::new(PngSequence::new(directory.path(), settings).unwrap());
        sink.push(&RgbImage::new(4, 2)).unwrap();
        sink.push(&RgbImage::new(4, 2)).unwrap();
        assert!(matches!(
            sink.push(&RgbImage::new(2, 2)),
            Err(Error::FrameSize { .. })
        ));
        sink.finish().unwrap();
        assert!(directory.path().join("frame-00001.png").exists());
        // A shorter video into the same folder leaves none of the longer
        // one's frames, and touches nothing else there.
        std::fs::write(directory.path().join("notes.txt"), "keep").unwrap();
        let mut sink: Box<dyn FrameSink> =
            Box::new(PngSequence::new(directory.path(), settings).unwrap());
        sink.push(&RgbImage::new(4, 2)).unwrap();
        sink.finish().unwrap();
        assert!(directory.path().join("frame-00000.png").exists());
        assert!(!directory.path().join("frame-00001.png").exists());
        assert!(directory.path().join("notes.txt").exists());
    }

    #[test]
    fn ffmpeg_refuses_odd_frame_sizes() {
        let settings = VideoSettings {
            width: 3,
            height: 2,
            fps: 30,
            bitrate: 1_000_000,
        };
        assert!(matches!(
            FfmpegSink::start(
                Path::new("ffmpeg"),
                Path::new("out.mp4"),
                settings,
                Codec::Hevc
            ),
            Err(Error::OddSize(3, 2))
        ));
        assert!(matches!(
            FfmpegHdrSink::start(
                Path::new("ffmpeg"),
                Path::new("out.mp4"),
                settings,
                Primaries::Srgb,
                DisplayRange::hdr(2.0)
            ),
            Err(Error::OddSize(3, 2))
        ));
    }

    #[test]
    fn codecs_parse_by_their_common_names() {
        for (text, codec) in [
            ("h264", Codec::H264),
            ("x264", Codec::H264),
            ("HEVC", Codec::Hevc),
            ("h265", Codec::Hevc),
        ] {
            assert_eq!(Codec::parse(text), Ok(codec), "{text}");
        }
        assert!(Codec::parse("vp9").is_err());
    }
}
