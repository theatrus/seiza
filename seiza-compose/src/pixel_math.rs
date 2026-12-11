//! Pixel math: an expression of a picture's inputs, worked out for each
//! pixel. A mask or a layer can be written as one, in a language close to
//! PixInsight's PixelMath, so a person sees how a mask such as Foraxx's
//! blend factor is made and can change it.
//!
//! # The language
//!
//! An expression is numbers, the names of inputs, operators and functions:
//!
//! - A name is an input by PSF Guard's role name, in any case: `Ha`,
//!   `OIII`, `red`, `ha@stars`, `red.2`. Its value at a pixel is the
//!   input's sample there as the host hands it over: a picture hands over
//!   each input as its read stretches it, from 0 to 1.
//! - `+`, `-`, `*`, `/` and `^`, the power, which groups to the right.
//! - `~x` is `1 - x`, PixelMath's inversion. `-x` is the negative.
//! - `<`, `<=`, `>`, `>=`, `==` and `!=` give 1 or 0, as do `&&`, `||` and
//!   `!x`, which take any value other than 0 as true.
//! - Functions: `min`, `max`, `mean` and `sum` of one or more values,
//!   `abs`, `sqrt`, `exp`, `ln`, `log` (base 10), `log2`, `pow(x, y)`,
//!   `iif(condition, then, otherwise)`, `range(x, low, high)`, which holds
//!   `x` between the two, `rescale(x, low, high)`, which maps that range to
//!   0 to 1, and `mtf(m, x)`, the midtones transfer function with its
//!   midtones at `m`.
//! - Functions of a color: `hue(r, g, b)`, the color's place on the color
//!   wheel in degrees (red at 0, green at 120, blue at 240), and
//!   `saturation(r, g, b)`, from 0 for a gray to 1 for a color with none
//!   of one primary. A gray has no hue and gives 0.
//! - Functions that select, each from 0 to 1: `within(x, low, high,
//!   feather)` is 1 where `x` is between `low` and `high` and falls to 0
//!   over `feather` beyond each; `near_hue(h, center, width, feather)`
//!   is 1 where the hue `h` is within half of `width` degrees of
//!   `center`, the short way around the wheel, and falls to 0 over
//!   `feather` degrees.
//! - `name = expression;` before the result gives a value a name that the
//!   lines after it read. The end of the line ends it as the semicolon
//!   does, so an expression can be written on several lines, one named
//!   part to a line, with the result on the last. A line break anywhere
//!   else is a space.
//!
//! As in PixelMath, the operators that take one value bind tightest, then
//! `^`, then `*` and `/`, then `+` and `-`, then the comparisons, then
//! `&&`, then `||`. So `-x^2` is `(-x)^2` and `O^~O` is `O^(1 - O)`.
//!
//! The parsed form is a short program for a stack, the same for every
//! pixel, which the GPU's shader runs as [`Expression::value`] does.

use std::fmt;

/// Why an expression could not be read: what is wrong, and where in the
/// text, counted in characters from 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PixelMathError {
    pub at: usize,
    pub problem: String,
}

impl fmt::Display for PixelMathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "At character {}: {}", self.at, self.problem)
    }
}

impl std::error::Error for PixelMathError {}

/// The most values an expression's program holds at once. A shader has a
/// stack of a fixed size, and no expression a person writes needs more.
pub const MAX_STACK: usize = 32;

/// The longest program an expression may have, in steps.
pub const MAX_STEPS: usize = 256;

/// One step of an expression's program. Each takes its values from the top
/// of the stack and leaves one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    /// A number.
    Number(f32),
    /// The input at this place in [`Expression::inputs`].
    Input(usize),
    /// The named value at this place, set by [`Op::Store`].
    Load(usize),
    /// Takes the top value and keeps it as the named value at this place.
    /// The only step that leaves nothing.
    Store(usize),
    Add,
    Subtract,
    Multiply,
    Divide,
    Power,
    Negate,
    /// `1 - x`.
    Invert,
    Not,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
    Equal,
    NotEqual,
    And,
    Or,
    /// The least of this many values.
    Min(usize),
    /// The greatest of this many values.
    Max(usize),
    /// The sum of this many values.
    Sum(usize),
    /// The mean of this many values.
    Mean(usize),
    Abs,
    Sqrt,
    Exp,
    Ln,
    Log10,
    Log2,
    /// `iif(condition, then, otherwise)`.
    Choose,
    /// `range(x, low, high)`.
    Hold,
    /// `rescale(x, low, high)`.
    Rescale,
    /// `mtf(m, x)`.
    Midtones,
    /// `hue(r, g, b)`.
    Hue,
    /// `saturation(r, g, b)`.
    Saturation,
    /// `within(x, low, high, feather)`.
    Within,
    /// `near_hue(h, center, width, feather)`.
    NearHue,
}

/// An expression, read and ready to work out for each pixel.
#[derive(Clone, Debug, PartialEq)]
pub struct Expression {
    /// The inputs the expression reads, in lower case, in the order it
    /// first names them. [`Self::value`] is handed their samples in this
    /// order.
    inputs: Vec<String>,
    /// The program.
    ops: Vec<Op>,
    /// How many named values the program keeps.
    named: usize,
}

impl Expression {
    /// Reads `source`.
    pub fn parse(source: &str) -> Result<Self, PixelMathError> {
        let tokens = tokens(source)?;
        let mut parser = Parser {
            tokens: &tokens,
            at: 0,
            end: source.chars().count() + 1,
            inputs: Vec::new(),
            names: Vec::new(),
            ops: Vec::new(),
        };
        parser.program()?;
        let expression = Self {
            inputs: parser.inputs,
            ops: parser.ops,
            named: parser.names.len(),
        };
        if expression.ops.len() > MAX_STEPS {
            return Err(PixelMathError {
                at: 1,
                problem: format!(
                    "The expression is too long: {} steps, and {MAX_STEPS} is the most.",
                    expression.ops.len()
                ),
            });
        }
        if expression.depth() > MAX_STACK {
            return Err(PixelMathError {
                at: 1,
                problem: "The expression is nested too deeply. Give part of it a name on a line of its own.".to_string(),
            });
        }
        Ok(expression)
    }

    /// The inputs the expression reads, in lower case: the order of the
    /// samples [`Self::value`] takes.
    pub fn inputs(&self) -> &[String] {
        &self.inputs
    }

    /// The program, for a host that runs it itself.
    pub fn ops(&self) -> &[Op] {
        &self.ops
    }

    /// The most values the program holds at once.
    fn depth(&self) -> usize {
        let (mut held, mut most) = (0_usize, 0_usize);
        for op in &self.ops {
            let (takes, leaves) = op.shape();
            held = held.saturating_sub(takes) + leaves;
            most = most.max(held);
        }
        most + self.named
    }

    /// The expression's value at a pixel where its inputs have `samples`,
    /// in the order of [`Self::inputs`]. A sample left out is 0. `work` is
    /// space the call uses, kept between calls so none is made per pixel.
    pub fn value(&self, samples: &[f32], work: &mut Vec<f32>) -> f32 {
        work.clear();
        work.resize(self.named, 0.0);
        for op in &self.ops {
            match *op {
                Op::Number(number) => work.push(number),
                Op::Input(at) => work.push(samples.get(at).copied().unwrap_or(0.0)),
                Op::Load(at) => work.push(work[at]),
                Op::Store(at) => {
                    let value = work.pop().unwrap_or(0.0);
                    work[at] = value;
                }
                Op::Min(count) | Op::Max(count) | Op::Sum(count) | Op::Mean(count) => {
                    let from = work.len().saturating_sub(count).max(self.named);
                    let values = &work[from..];
                    let value = match op {
                        Op::Min(_) => values.iter().copied().fold(f32::INFINITY, f32::min),
                        Op::Max(_) => values.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                        Op::Sum(_) => values.iter().sum(),
                        _ => values.iter().sum::<f32>() / values.len().max(1) as f32,
                    };
                    work.truncate(from);
                    work.push(value);
                }
                Op::Within | Op::NearHue => {
                    let d = work.pop().unwrap_or(0.0);
                    let c = work.pop().unwrap_or(0.0);
                    let b = work.pop().unwrap_or(0.0);
                    let a = work.pop().unwrap_or(0.0);
                    work.push(match op {
                        Op::Within => within(a, b, c, d),
                        _ => near_hue(a, b, c, d),
                    });
                }
                Op::Choose | Op::Hold | Op::Rescale | Op::Hue | Op::Saturation => {
                    let c = work.pop().unwrap_or(0.0);
                    let b = work.pop().unwrap_or(0.0);
                    let a = work.pop().unwrap_or(0.0);
                    work.push(match op {
                        Op::Hue => hue(a, b, c),
                        Op::Saturation => saturation(a, b, c),
                        Op::Choose => {
                            if a != 0.0 {
                                b
                            } else {
                                c
                            }
                        }
                        Op::Hold => a.max(b).min(c),
                        _ => {
                            if c == b {
                                0.0
                            } else {
                                ((a - b) / (c - b)).clamp(0.0, 1.0)
                            }
                        }
                    });
                }
                Op::Negate
                | Op::Invert
                | Op::Not
                | Op::Abs
                | Op::Sqrt
                | Op::Exp
                | Op::Ln
                | Op::Log10
                | Op::Log2 => {
                    let a = work.pop().unwrap_or(0.0);
                    work.push(match op {
                        Op::Negate => -a,
                        Op::Invert => 1.0 - a,
                        Op::Not => truth(a == 0.0),
                        Op::Abs => a.abs(),
                        Op::Sqrt => a.sqrt(),
                        Op::Exp => a.exp(),
                        Op::Ln => a.ln(),
                        Op::Log10 => a.log10(),
                        _ => a.log2(),
                    });
                }
                _ => {
                    let b = work.pop().unwrap_or(0.0);
                    let a = work.pop().unwrap_or(0.0);
                    work.push(match op {
                        Op::Add => a + b,
                        Op::Subtract => a - b,
                        Op::Multiply => a * b,
                        Op::Divide => a / b,
                        Op::Power => a.powf(b),
                        Op::Less => truth(a < b),
                        Op::LessOrEqual => truth(a <= b),
                        Op::Greater => truth(a > b),
                        Op::GreaterOrEqual => truth(a >= b),
                        Op::Equal => truth(a == b),
                        Op::NotEqual => truth(a != b),
                        Op::And => truth(a != 0.0 && b != 0.0),
                        Op::Or => truth(a != 0.0 || b != 0.0),
                        // `mtf(m, x)`.
                        _ => midtones(a, b),
                    });
                }
            }
        }
        work.pop().unwrap_or(0.0)
    }
}

impl Expression {
    /// How many named values the program keeps at the foot of its stack.
    pub fn named(&self) -> usize {
        self.named
    }
}

impl Op {
    /// The step as the GPU's shader reads it: its number, and the number,
    /// place or count it carries.
    pub fn packed(&self) -> [f32; 2] {
        let plain = |code: u8| [f32::from(code), 0.0];
        match *self {
            Op::Number(number) => [0.0, number],
            Op::Input(at) => [1.0, at as f32],
            Op::Load(at) => [2.0, at as f32],
            Op::Store(at) => [3.0, at as f32],
            Op::Add => plain(4),
            Op::Subtract => plain(5),
            Op::Multiply => plain(6),
            Op::Divide => plain(7),
            Op::Power => plain(8),
            Op::Negate => plain(9),
            Op::Invert => plain(10),
            Op::Not => plain(11),
            Op::Less => plain(12),
            Op::LessOrEqual => plain(13),
            Op::Greater => plain(14),
            Op::GreaterOrEqual => plain(15),
            Op::Equal => plain(16),
            Op::NotEqual => plain(17),
            Op::And => plain(18),
            Op::Or => plain(19),
            Op::Min(count) => [20.0, count as f32],
            Op::Max(count) => [21.0, count as f32],
            Op::Sum(count) => [22.0, count as f32],
            Op::Mean(count) => [23.0, count as f32],
            Op::Abs => plain(24),
            Op::Sqrt => plain(25),
            Op::Exp => plain(26),
            Op::Ln => plain(27),
            Op::Log10 => plain(28),
            Op::Log2 => plain(29),
            Op::Choose => plain(30),
            Op::Hold => plain(31),
            Op::Rescale => plain(32),
            Op::Midtones => plain(33),
            Op::Hue => plain(34),
            Op::Saturation => plain(35),
            Op::Within => plain(36),
            Op::NearHue => plain(37),
        }
    }

    /// How many values the step takes from the stack, and how many it
    /// leaves.
    fn shape(&self) -> (usize, usize) {
        match self {
            Op::Number(_) | Op::Input(_) | Op::Load(_) => (0, 1),
            Op::Store(_) => (1, 0),
            Op::Min(count) | Op::Max(count) | Op::Sum(count) | Op::Mean(count) => (*count, 1),
            Op::Choose | Op::Hold | Op::Rescale | Op::Hue | Op::Saturation => (3, 1),
            Op::Within | Op::NearHue => (4, 1),
            Op::Negate
            | Op::Invert
            | Op::Not
            | Op::Abs
            | Op::Sqrt
            | Op::Exp
            | Op::Ln
            | Op::Log10
            | Op::Log2 => (1, 1),
            _ => (2, 1),
        }
    }
}

fn truth(holds: bool) -> f32 {
    if holds { 1.0 } else { 0.0 }
}

/// The place of the color `r`, `g`, `b` on the color wheel, in degrees from
/// 0 up to 360: red at 0, yellow at 60, green at 120, cyan at 180, blue at
/// 240 and magenta at 300. A gray has no hue and gives 0, as a value that
/// is not a number does.
pub fn hue(r: f32, g: f32, b: f32) -> f32 {
    if r.is_nan() || g.is_nan() || b.is_nan() {
        return 0.0;
    }
    let (most, least) = (r.max(g).max(b), r.min(g).min(b));
    let spread = most - least;
    // Two infinite primaries have no spread that is a number.
    if spread <= 0.0 || spread.is_nan() {
        return 0.0;
    }
    let sixth = if most == r {
        (g - b) / spread
    } else if most == g {
        (b - r) / spread + 2.0
    } else {
        (r - g) / spread + 4.0
    };
    // Reds with more blue than green come out below 0.
    let degrees = 60.0 * sixth;
    if degrees < 0.0 {
        degrees + 360.0
    } else {
        degrees
    }
}

/// How far the color `r`, `g`, `b` is from gray, from 0 to 1: the spread
/// between its greatest and least primaries over the greatest. Black, and
/// a value that is not a number, give 0.
pub fn saturation(r: f32, g: f32, b: f32) -> f32 {
    if r.is_nan() || g.is_nan() || b.is_nan() {
        return 0.0;
    }
    let (most, least) = (r.max(g).max(b), r.min(g).min(b));
    if most <= 0.0 {
        return 0.0;
    }
    let share = (most - least) / most;
    // Also 0 for a share that is not a number.
    if share >= 0.0 { share.min(1.0) } else { 0.0 }
}

/// The softest edge [`within`] and [`near_hue`] keep, so a hard edge is
/// still a ramp and the CPU and GPU agree on it.
const SHARPEST: f32 = 1.0e-6;

/// How much of `x` lies between `low` and `high`, from 0 to 1: 1 between
/// them, falling to 0 over `feather` beyond each, linearly. `low` above
/// `high` selects nothing, and a value that is not a number gives 0.
pub fn within(x: f32, low: f32, high: f32, feather: f32) -> f32 {
    let feather = feather.max(SHARPEST);
    let rise = (1.0 + (x - low) / feather).clamp(0.0, 1.0);
    let fall = (1.0 + (high - x) / feather).clamp(0.0, 1.0);
    let weight = rise * fall;
    if weight >= 0.0 { weight } else { 0.0 }
}

/// How much of the hue `hue` lies within half of `width` degrees of
/// `center`, measured the short way around the color wheel: 1 inside,
/// falling to 0 over `feather` degrees beyond. A value that is not a
/// number gives 0.
pub fn near_hue(hue: f32, center: f32, width: f32, feather: f32) -> f32 {
    // The distance around the wheel, from 0 to 180.
    let turned = hue - center + 180.0;
    let apart = (turned - 360.0 * (turned / 360.0).floor() - 180.0).abs();
    let weight = (1.0 + (0.5 * width - apart) / feather.max(SHARPEST)).clamp(0.0, 1.0);
    if weight >= 0.0 { weight } else { 0.0 }
}

/// The midtones transfer function of `x` with its midtones at `m`: 0 stays
/// 0, 1 stays 1, and `m` goes to a half.
fn midtones(m: f32, x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    (m - 1.0) * x / ((2.0 * m - 1.0) * x - m)
}

/// What one of a pixel math step's names stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelSource {
    /// The picture beneath the step: its red (0), green (1) or blue (2).
    Beneath(usize),
    /// The read at this place in [`PixelMath::reads`].
    Read(usize),
    /// The luminance of the picture beneath the step, with the weights of
    /// the picture's working space: what its Saturation adjustment moves
    /// each channel away from.
    Luminance,
}

/// The names of the picture beneath a pixel math step: its red, green and
/// blue.
pub const BENEATH: [&str; 3] = ["r", "g", "b"];

/// The name of the luminance of the picture beneath a pixel math step.
pub const LUMINANCE: &str = "l";

/// The name of the channel an expression of a pixel math step is the new
/// value of, in the picture beneath: red in the expression of red. One
/// expression written with it serves all three channels. PixelMath's `$T`
/// reads as it.
pub const THIS_CHANNEL: &str = "t";

/// A pixel math step: three expressions, the new red, green and blue of
/// each pixel, of the picture beneath the step (`r`, `g` and `b`, `t` for
/// the channel the expression is of, and `l` for its luminance) and of
/// inputs by name, each as its read stretches it. As a step in a picture's
/// stack it is an adjustment layer; a mask, a clip and an opacity limit it
/// as they limit any step.
#[derive(Clone, Debug, PartialEq)]
pub struct PixelMath {
    /// The inputs the expressions name, each once.
    pub reads: Vec<crate::picture::InputRead>,
    /// The name of each of `reads`, in lower case, as the expressions
    /// write it.
    pub names: Vec<String>,
    /// The expressions of red, green and blue.
    pub channels: [Expression; 3],
    /// For each expression, what each of its inputs stands for, in the
    /// order of [`Expression::inputs`].
    pub sources: [Vec<PixelSource>; 3],
    /// The lowest and the highest value the expressions give over the
    /// whole picture, when the result is to be rescaled where it leaves
    /// the picture's range: see [`Self::rescale`]. A host measures them,
    /// with [`Self::unscaled`] in a picture that ends at the step. `None`
    /// leaves the result as computed.
    pub fit: Option<[f32; 2]>,
    /// The brightest value of the picture the step works on: 1 for an SDR
    /// picture. Not a setting; a picture sets it when it renders the step.
    pub peak: f32,
    /// The weights of red, green and blue in the luminance `l` stands for:
    /// the working space's. Not a setting; a picture sets them when it
    /// renders the step. sRGB's until then.
    pub luma: [f32; 3],
}

impl PixelMath {
    /// The step of `channels`, with `read_of` giving the read of each
    /// input they name other than `r`, `g` and `b`. Refused, naming the
    /// input, when `read_of` has none for it.
    pub fn new(
        channels: [Expression; 3],
        mut read_of: impl FnMut(&str) -> Option<crate::picture::InputRead>,
    ) -> Result<Self, String> {
        let mut reads = Vec::new();
        let mut names: Vec<String> = Vec::new();
        let mut sources: [Vec<PixelSource>; 3] = Default::default();
        for (channel, (expression, sources)) in channels.iter().zip(&mut sources).enumerate() {
            for name in expression.inputs() {
                if name == THIS_CHANNEL {
                    sources.push(PixelSource::Beneath(channel));
                    continue;
                }
                if name == LUMINANCE {
                    sources.push(PixelSource::Luminance);
                    continue;
                }
                if let Some(channel) = BENEATH.iter().position(|beneath| beneath == name) {
                    sources.push(PixelSource::Beneath(channel));
                    continue;
                }
                let place = match names.iter().position(|known| known == name) {
                    Some(place) => place,
                    None => {
                        let read =
                            read_of(name).ok_or_else(|| format!("There is no input `{name}`."))?;
                        reads.push(read);
                        names.push(name.clone());
                        names.len() - 1
                    }
                };
                sources.push(PixelSource::Read(place));
            }
        }
        Ok(Self {
            reads,
            names,
            channels,
            sources,
            fit: None,
            peak: 1.0,
            luma: crate::space::WorkingSpace::Srgb.luma_weights(),
        })
    }

    /// The step with its result left as computed: what a host renders to
    /// measure [`Self::fit`].
    pub fn unscaled(&self) -> Self {
        Self {
            fit: None,
            ..self.clone()
        }
    }

    /// What the result is taken down by and then multiplied by, so that
    /// it lies within 0 to [`Self::peak`]: `(value - offset) * gain`.
    ///
    /// The range from the lower of [`Self::fit`]'s lowest and 0 to the
    /// higher of its highest and the peak goes onto 0 to the peak, in
    /// proportion. So a result within the picture's range is not changed,
    /// one that only goes above the peak is scaled down with black where
    /// it was, and one that goes below 0 is raised to 0 as well. With no
    /// fit, or one that is not numbers, nothing changes.
    pub fn rescale(&self) -> [f32; 2] {
        let peak = if self.peak.is_finite() {
            self.peak.max(1.0)
        } else {
            1.0
        };
        match self.fit {
            Some([low, high]) if low.is_finite() && high.is_finite() => {
                let (low, high) = (low.min(0.0), high.max(peak));
                [low, peak / (high - low)]
            }
            _ => [0.0, 1.0],
        }
    }

    /// The step's red, green and blue at a pixel whose picture beneath is
    /// `beneath` and whose reads give `reads`. A value that is not a number
    /// is 0. `samples` and `work` are space the call uses.
    pub fn apply(
        &self,
        beneath: [f32; 3],
        reads: &[f32],
        samples: &mut Vec<f32>,
        work: &mut Vec<f32>,
    ) -> [f32; 3] {
        let mut out = [0.0_f32; 3];
        for (channel, value) in out.iter_mut().enumerate() {
            samples.clear();
            samples.extend(self.sources[channel].iter().map(|source| match source {
                PixelSource::Beneath(at) => beneath[*at],
                PixelSource::Read(at) => reads.get(*at).copied().unwrap_or(0.0),
                // As `WorkingSpace::luma` works it out.
                PixelSource::Luminance => self.luma[0].mul_add(
                    beneath[0],
                    self.luma[1].mul_add(beneath[1], self.luma[2] * beneath[2]),
                ),
            }));
            let worked = self.channels[channel].value(samples, work);
            *value = if worked.is_nan() { 0.0 } else { worked };
        }
        if self.fit.is_some() {
            let [offset, gain] = self.rescale();
            out = out.map(|value| (value - offset) * gain);
        }
        out
    }

    /// The step over interleaved red, green and blue, with each read's
    /// samples over the same pixels in `planes`. A pixel that is not
    /// covered, or that a read does not cover, stays as it is.
    pub(crate) fn apply_planes(&self, rgb: &[f32], planes: &[Vec<f32>]) -> Vec<f32> {
        let (mut reads, mut samples, mut work) =
            (vec![0.0_f32; planes.len()], Vec::new(), Vec::new());
        let mut out = Vec::with_capacity(rgb.len());
        for (at, pixel) in rgb.as_chunks::<3>().0.iter().enumerate() {
            for (read, plane) in reads.iter_mut().zip(planes) {
                *read = plane[at];
            }
            let covered = pixel.iter().chain(&reads).all(|value| value.is_finite());
            out.extend(if covered {
                self.apply(*pixel, &reads, &mut samples, &mut work)
            } else {
                *pixel
            });
        }
        out
    }
}

/// The expression of Foraxx's blend factor of `inputs`: their product
/// raised to the power of 1 minus itself, which lifts faint signal. With
/// no inputs it is `1`, which a product of nothing raised so is.
pub fn power_of_inverse(inputs: &[&str]) -> String {
    let product = inputs.join(" * ");
    if inputs.is_empty() {
        "1".to_string()
    } else if inputs.len() == 1 {
        format!("{product} ^ ~{product}")
    } else {
        format!("p = {product};\np ^ ~p")
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Number(f32),
    Name(String),
    /// An operator or a mark, as written.
    Mark(&'static str),
}

/// The marks of the language, the longer of two that start alike first.
const MARKS: [&str; 20] = [
    "<=", ">=", "==", "!=", "&&", "||", "+", "-", "*", "/", "^", "~", "!", "<", ">", "(", ")", ",",
    ";", "=",
];

/// `source` as tokens, each with the character it starts at, from 1.
fn tokens(source: &str) -> Result<Vec<(Token, usize, bool)>, PixelMathError> {
    let text: Vec<char> = source.chars().collect();
    let mut tokens = Vec::new();
    let mut at = 0;
    // Whether a line ended since the token before.
    let mut new_line = false;
    while at < text.len() {
        let character = text[at];
        if character.is_whitespace() {
            new_line |= character == '\n' || character == '\r';
            at += 1;
            continue;
        }
        let start = at + 1;
        if character.is_ascii_digit() || character == '.' {
            let from = at;
            while at < text.len() && (text[at].is_ascii_digit() || text[at] == '.') {
                at += 1;
            }
            // An exponent: `1e-3`.
            if at < text.len() && (text[at] == 'e' || text[at] == 'E') {
                let mut end = at + 1;
                if end < text.len() && (text[end] == '+' || text[end] == '-') {
                    end += 1;
                }
                if end < text.len() && text[end].is_ascii_digit() {
                    while end < text.len() && text[end].is_ascii_digit() {
                        end += 1;
                    }
                    at = end;
                }
            }
            let written: String = text[from..at].iter().collect();
            let number = written.parse::<f32>().map_err(|_| PixelMathError {
                at: start,
                problem: format!("`{written}` is not a number."),
            })?;
            tokens.push((Token::Number(number), start, std::mem::take(&mut new_line)));
            continue;
        }
        // PixelMath writes the image an expression is run on as `$T`: the
        // dollar is passed over, and the name is `t`.
        if character == '$' && text.get(at + 1).is_some_and(|next| next.is_alphabetic()) {
            at += 1;
            continue;
        }
        if character.is_alphabetic() || character == '_' {
            let from = at;
            // An input's name may hold a dot or an at sign: `red.2`,
            // `ha@stars`.
            while at < text.len()
                && (text[at].is_alphanumeric() || matches!(text[at], '_' | '.' | '@'))
            {
                at += 1;
            }
            let name: String = text[from..at].iter().collect();
            tokens.push((
                Token::Name(name.to_lowercase()),
                start,
                std::mem::take(&mut new_line),
            ));
            continue;
        }
        let rest: String = text[at..text.len().min(at + 2)].iter().collect();
        let Some(mark) = MARKS.iter().find(|mark| rest.starts_with(**mark)) else {
            return Err(PixelMathError {
                at: start,
                problem: format!("`{character}` is not part of pixel math."),
            });
        };
        tokens.push((Token::Mark(mark), start, std::mem::take(&mut new_line)));
        at += mark.len();
    }
    Ok(tokens)
}

struct Parser<'a> {
    tokens: &'a [(Token, usize, bool)],
    at: usize,
    /// The place just after the text, for a problem at its end.
    end: usize,
    inputs: Vec<String>,
    /// The values given names so far.
    names: Vec<String>,
    ops: Vec<Op>,
}

/// The functions that take a fixed number of values: the name, how many,
/// and the step.
const FUNCTIONS: [(&str, usize, Op); 15] = [
    ("abs", 1, Op::Abs),
    ("sqrt", 1, Op::Sqrt),
    ("exp", 1, Op::Exp),
    ("ln", 1, Op::Ln),
    ("log", 1, Op::Log10),
    ("log2", 1, Op::Log2),
    ("pow", 2, Op::Power),
    ("iif", 3, Op::Choose),
    ("range", 3, Op::Hold),
    ("rescale", 3, Op::Rescale),
    ("mtf", 2, Op::Midtones),
    ("hue", 3, Op::Hue),
    ("saturation", 3, Op::Saturation),
    ("within", 4, Op::Within),
    ("near_hue", 4, Op::NearHue),
];

/// The functions that take one or more values.
const OF_MANY: [&str; 5] = ["min", "max", "sum", "mean", "avg"];

impl Parser<'_> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.at).map(|(token, _, _)| token)
    }

    /// Where the next token starts, or the end of the text.
    fn place(&self) -> usize {
        self.tokens.get(self.at).map_or(self.end, |(_, at, _)| *at)
    }

    fn problem<T>(&self, problem: impl Into<String>) -> Result<T, PixelMathError> {
        Err(PixelMathError {
            at: self.place(),
            problem: problem.into(),
        })
    }

    /// Takes the next token when it is `mark`.
    fn take(&mut self, mark: &str) -> bool {
        let found = matches!(self.peek(), Some(Token::Mark(next)) if *next == mark);
        if found {
            self.at += 1;
        }
        found
    }

    fn expect(&mut self, mark: &str) -> Result<(), PixelMathError> {
        if self.take(mark) {
            Ok(())
        } else {
            self.problem(format!("`{mark}` is expected here."))
        }
    }

    /// Lines that give values names, then the result.
    fn program(&mut self) -> Result<(), PixelMathError> {
        if self.tokens.is_empty() {
            return self.problem("The expression is empty.");
        }
        loop {
            // `name = expression;`
            if let (Some((Token::Name(name), at, _)), Some((Token::Mark("="), _, _))) =
                (self.tokens.get(self.at), self.tokens.get(self.at + 1))
            {
                let (name, at) = (name.clone(), *at);
                if is_function(&name) {
                    return Err(PixelMathError {
                        at,
                        problem: format!(
                            "`{name}` is a function, so a value cannot have that name."
                        ),
                    });
                }
                self.at += 2;
                self.expression()?;
                // A named part ends at a semicolon or at the end of its
                // line.
                let on_a_new_line = self
                    .tokens
                    .get(self.at)
                    .is_some_and(|(_, _, new_line)| *new_line);
                if !self.take(";") && !on_a_new_line {
                    return self.problem(
                        "`;` or a new line is expected here, after the value that is given a name.",
                    );
                }
                let place = match self.names.iter().position(|known| *known == name) {
                    Some(place) => place,
                    None => {
                        self.names.push(name);
                        self.names.len() - 1
                    }
                };
                self.ops.push(Op::Store(place));
                continue;
            }
            self.expression()?;
            // A last semicolon is allowed.
            self.take(";");
            return match self.peek() {
                None => Ok(()),
                Some(_) => self.problem(
                    "The expression ends before this. Join two values with an operator, or give the first a name with `name = ...;`.",
                ),
            };
        }
    }

    fn expression(&mut self) -> Result<(), PixelMathError> {
        self.binary(0)
    }

    /// The operators that take two values, loosest first.
    const LEVELS: [&'static [(&'static str, Op)]; 5] = [
        &[("||", Op::Or)],
        &[("&&", Op::And)],
        &[
            ("<=", Op::LessOrEqual),
            (">=", Op::GreaterOrEqual),
            ("==", Op::Equal),
            ("!=", Op::NotEqual),
            ("<", Op::Less),
            (">", Op::Greater),
        ],
        &[("+", Op::Add), ("-", Op::Subtract)],
        &[("*", Op::Multiply), ("/", Op::Divide)],
    ];

    fn binary(&mut self, level: usize) -> Result<(), PixelMathError> {
        if level == Self::LEVELS.len() {
            return self.power();
        }
        self.binary(level + 1)?;
        'more: loop {
            for (mark, op) in Self::LEVELS[level] {
                if self.take(mark) {
                    self.binary(level + 1)?;
                    self.ops.push(*op);
                    continue 'more;
                }
            }
            return Ok(());
        }
    }

    /// `a ^ b ^ c` is `a ^ (b ^ c)`.
    fn power(&mut self) -> Result<(), PixelMathError> {
        self.unary()?;
        if self.take("^") {
            self.power()?;
            self.ops.push(Op::Power);
        }
        Ok(())
    }

    fn unary(&mut self) -> Result<(), PixelMathError> {
        for (mark, op) in [
            ("-", Some(Op::Negate)),
            ("~", Some(Op::Invert)),
            ("!", Some(Op::Not)),
            ("+", None),
        ] {
            if self.take(mark) {
                self.unary()?;
                self.ops.extend(op);
                return Ok(());
            }
        }
        self.value()
    }

    fn value(&mut self) -> Result<(), PixelMathError> {
        let at = self.place();
        match self.peek().cloned() {
            Some(Token::Number(number)) => {
                self.at += 1;
                self.ops.push(Op::Number(number));
                Ok(())
            }
            Some(Token::Mark("(")) => {
                self.at += 1;
                self.expression()?;
                self.expect(")")
            }
            Some(Token::Name(name)) => {
                self.at += 1;
                if self.take("(") {
                    return self.call(&name, at);
                }
                if is_function(&name) {
                    return Err(PixelMathError {
                        at,
                        problem: format!("`{name}` is a function: write `{name}(...)`."),
                    });
                }
                self.ops
                    .push(match self.names.iter().position(|known| *known == name) {
                        Some(place) => Op::Load(place),
                        None => {
                            let place = match self.inputs.iter().position(|known| *known == name) {
                                Some(place) => place,
                                None => {
                                    self.inputs.push(name);
                                    self.inputs.len() - 1
                                }
                            };
                            Op::Input(place)
                        }
                    });
                Ok(())
            }
            Some(Token::Mark(mark)) => {
                self.problem(format!("A value is expected here, not `{mark}`."))
            }
            None => self.problem("A value is expected at the end."),
        }
    }

    /// A function's values and its closing bracket; the opening one is
    /// read.
    fn call(&mut self, name: &str, at: usize) -> Result<(), PixelMathError> {
        let mut count = 0;
        if !self.take(")") {
            loop {
                self.expression()?;
                count += 1;
                if self.take(")") {
                    break;
                }
                self.expect(",")?;
            }
        }
        let wrong = |problem: String| Err(PixelMathError { at, problem });
        if let Some((_, takes, op)) = FUNCTIONS.iter().find(|(known, _, _)| *known == name) {
            if count != *takes {
                return wrong(format!(
                    "`{name}` takes {takes} {}, and {count} {} given.",
                    if *takes == 1 { "value" } else { "values" },
                    if count == 1 { "is" } else { "are" },
                ));
            }
            self.ops.push(*op);
            return Ok(());
        }
        if OF_MANY.contains(&name) {
            if count == 0 {
                return wrong(format!("`{name}` takes at least one value."));
            }
            self.ops.push(match name {
                "min" => Op::Min(count),
                "max" => Op::Max(count),
                "sum" => Op::Sum(count),
                _ => Op::Mean(count),
            });
            return Ok(());
        }
        let known: Vec<&str> = FUNCTIONS
            .iter()
            .map(|(name, _, _)| *name)
            .chain(OF_MANY)
            .collect();
        wrong(format!(
            "There is no function `{name}`. The functions are {}.",
            known.join(", ")
        ))
    }
}

/// A function of the language, for an editor to offer: its name, how it is
/// written, and what it gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FunctionHelp {
    pub name: &'static str,
    /// The function with its values named: `rescale(x, low, high)`.
    pub form: &'static str,
    /// What it gives, as a sentence.
    pub gives: &'static str,
}

/// Every function of the language, in the order an editor lists them. A
/// test holds this list to the functions the parser reads.
pub const FUNCTION_HELP: [FunctionHelp; 20] = [
    help("min", "min(a, b, ...)", "The least of its values."),
    help("max", "max(a, b, ...)", "The greatest of its values."),
    help("mean", "mean(a, b, ...)", "The mean of its values."),
    help("avg", "avg(a, b, ...)", "The mean of its values, as mean."),
    help("sum", "sum(a, b, ...)", "The sum of its values."),
    help(
        "iif",
        "iif(condition, then, otherwise)",
        "`then` where the condition is not 0, and `otherwise` elsewhere.",
    ),
    help(
        "range",
        "range(x, low, high)",
        "`x` held between `low` and `high`.",
    ),
    help(
        "rescale",
        "rescale(x, low, high)",
        "`x` with `low` to `high` mapped onto 0 to 1, and held there.",
    ),
    help(
        "mtf",
        "mtf(midtones, x)",
        "The midtones transfer function of `x`: 0 and 1 stay, and `midtones` goes to a half.",
    ),
    help(
        "hue",
        "hue(r, g, b)",
        "The color's place on the color wheel in degrees: red at 0, green at 120, blue at 240. A gray gives 0.",
    ),
    help(
        "saturation",
        "saturation(r, g, b)",
        "How far the color is from gray: 0 for a gray, 1 for a color with none of one primary.",
    ),
    help(
        "within",
        "within(x, low, high, feather)",
        "1 where `x` is between `low` and `high`, falling to 0 over `feather` beyond each.",
    ),
    help(
        "near_hue",
        "near_hue(h, center, width, feather)",
        "1 where the hue `h` is within half of `width` degrees of `center`, falling to 0 over `feather` degrees beyond.",
    ),
    help(
        "pow",
        "pow(x, y)",
        "`x` raised to the power `y`, as `x ^ y`.",
    ),
    help("abs", "abs(x)", "`x` without its sign."),
    help("sqrt", "sqrt(x)", "The square root of `x`."),
    help("exp", "exp(x)", "e raised to the power `x`."),
    help("ln", "ln(x)", "The natural logarithm of `x`."),
    help("log", "log(x)", "The logarithm of `x` in base 10."),
    help("log2", "log2(x)", "The logarithm of `x` in base 2."),
];

const fn help(name: &'static str, form: &'static str, gives: &'static str) -> FunctionHelp {
    FunctionHelp { name, form, gives }
}

/// What a stretch of an expression's text is, for an editor to color.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanKind {
    Number,
    /// A name that is not followed by a bracket: an input, the picture
    /// beneath, or a value named earlier. The language cannot tell which
    /// names a host has, so the host decides.
    Name,
    /// A name followed by an opening bracket that is a function.
    Function,
    /// A name followed by an opening bracket that is no function.
    UnknownFunction,
    /// An operator, a bracket, a comma or a semicolon.
    Mark,
    /// Text that is not part of the language.
    Unknown,
}

/// One stretch of an expression's text: where it starts and ends, counted
/// in characters from 0, and what it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub kind: SpanKind,
}

/// `source` as the stretches an editor colors, in order. Text between them
/// is space. This reads any text, wrong or unfinished: what the language
/// has no word for is [`SpanKind::Unknown`].
pub fn spans(source: &str) -> Vec<Span> {
    let text: Vec<char> = source.chars().collect();
    let mut spans = Vec::new();
    let mut at = 0;
    while at < text.len() {
        let character = text[at];
        if character.is_whitespace() {
            at += 1;
            continue;
        }
        let start = at;
        let kind = if character.is_ascii_digit() || character == '.' {
            while at < text.len() && (text[at].is_ascii_digit() || text[at] == '.') {
                at += 1;
            }
            // An exponent, as the parser reads it.
            if at < text.len() && (text[at] == 'e' || text[at] == 'E') {
                let mut end = at + 1;
                if end < text.len() && (text[end] == '+' || text[end] == '-') {
                    end += 1;
                }
                if end < text.len() && text[end].is_ascii_digit() {
                    while end < text.len() && text[end].is_ascii_digit() {
                        end += 1;
                    }
                    at = end;
                }
            }
            SpanKind::Number
        } else if character.is_alphabetic()
            || character == '_'
            || (character == '$' && text.get(at + 1).is_some_and(|next| next.is_alphabetic()))
        {
            at += 1;
            while at < text.len()
                && (text[at].is_alphanumeric() || matches!(text[at], '_' | '.' | '@'))
            {
                at += 1;
            }
            let name: String = text[start..at].iter().collect::<String>().to_lowercase();
            let called = text[at..]
                .iter()
                .find(|next| !next.is_whitespace())
                .is_some_and(|next| *next == '(');
            match (called, is_function(&name)) {
                (true, true) => SpanKind::Function,
                (true, false) => SpanKind::UnknownFunction,
                (false, _) => SpanKind::Name,
            }
        } else {
            let rest: String = text[at..text.len().min(at + 2)].iter().collect();
            match MARKS.iter().find(|mark| rest.starts_with(**mark)) {
                Some(mark) => {
                    at += mark.len();
                    SpanKind::Mark
                }
                None => {
                    at += 1;
                    SpanKind::Unknown
                }
            }
        };
        spans.push(Span {
            start,
            end: at,
            kind,
        });
    }
    spans
}

fn is_function(name: &str) -> bool {
    OF_MANY.contains(&name) || FUNCTIONS.iter().any(|(known, _, _)| *known == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(source: &str, samples: &[f32]) -> f32 {
        Expression::parse(source)
            .unwrap_or_else(|error| panic!("{source}: {error}"))
            .value(samples, &mut Vec::new())
    }

    fn problem(source: &str) -> PixelMathError {
        Expression::parse(source).unwrap_err()
    }

    #[test]
    fn operators_bind_as_pixel_math_s_do() {
        assert_eq!(value("1 + 2 * 3", &[]), 7.0);
        assert_eq!(value("(1 + 2) * 3", &[]), 9.0);
        assert_eq!(value("2 ^ 3 ^ 2", &[]), 512.0);
        // One value's operators bind tighter than the power.
        assert_eq!(value("-2 ^ 2", &[]), 4.0);
        assert_eq!(value("~0.25", &[]), 0.75);
        assert_eq!(value("0.5 ^ ~0.5", &[]), 0.5_f32.powf(0.5));
        assert_eq!(value("8 - 3 - 2", &[]), 3.0);
        assert_eq!(value("8 / 4 / 2", &[]), 1.0);
        assert_eq!(value("1 < 2 && 2 <= 2 && !(3 == 4)", &[]), 1.0);
        assert_eq!(value("1 > 2 || 2 != 2", &[]), 0.0);
        assert_eq!(value("1e-2 * 100 + .5", &[]), 1.5);
    }

    #[test]
    fn functions_take_their_values() {
        assert_eq!(value("min(3, 1, 2)", &[]), 1.0);
        assert_eq!(value("max(3, 1, 2) + mean(1, 2, 3) + sum(1, 2)", &[]), 8.0);
        assert_eq!(value("iif(0.2 > 0.1, 5, 6)", &[]), 5.0);
        assert_eq!(value("range(1.4, 0, 1) + range(-3, 0, 1)", &[]), 1.0);
        assert!((value("rescale(0.3, 0.2, 0.4)", &[]) - 0.5).abs() < 1e-6);
        assert_eq!(value("mtf(0.25, 0.25)", &[]), 0.5);
        assert_eq!(value("mtf(0.25, 0) + mtf(0.25, 1)", &[]), 1.0);
        assert_eq!(value("pow(2, 10) + abs(-1) + sqrt(4)", &[]), 1027.0);
        assert!((value("ln(exp(2)) + log(100) + log2(8)", &[]) - 7.0).abs() < 1e-5);
    }

    #[test]
    fn names_are_inputs_in_any_case_or_values_given_before() {
        let expression = Expression::parse("p = OIII * Ha; p ^ ~p + ha@stars * Red.2").unwrap();
        assert_eq!(expression.inputs(), ["oiii", "ha", "ha@stars", "red.2"]);
        let samples = [0.5, 0.4, 0.1, 2.0];
        let p = 0.2_f32;
        assert_eq!(
            expression.value(&samples, &mut Vec::new()),
            p.powf(1.0 - p) + 0.2
        );
        // A line's end ends a named part, as a semicolon does; a value may
        // also go on over a line's end.
        let lines = Expression::parse("p = OIII * Ha\nq = p +\n  1\n\np ^ ~p + q * 0").unwrap();
        assert_eq!(lines.value(&samples, &mut Vec::new()), p.powf(1.0 - p));
        // A name set again takes the new value, and work space is reused.
        let mut work = Vec::new();
        let again = Expression::parse("a = 1; a = a + x; a * 2").unwrap();
        assert_eq!(again.value(&[3.0], &mut work), 8.0);
        assert_eq!(again.value(&[4.0], &mut work), 10.0);
        // An input with no sample is 0.
        assert_eq!(again.value(&[], &mut work), 2.0);
    }

    /// The mask the Foraxx palettes use today, the product of the inputs
    /// raised to 1 minus itself, written as an expression.
    #[test]
    fn foraxx_s_blend_factor_is_an_expression() {
        let shaped = |product: f32| product.powf(1.0 - product);
        // With no inputs it still reads, as 1.
        let none = Expression::parse(&power_of_inverse(&[])).unwrap();
        assert_eq!(none.value(&[], &mut Vec::new()), 1.0);
        let one = Expression::parse(&power_of_inverse(&["oiii"])).unwrap();
        let two = Expression::parse(&power_of_inverse(&["ha", "oiii"])).unwrap();
        assert_eq!(one.inputs(), ["oiii"]);
        assert_eq!(two.inputs(), ["ha", "oiii"]);
        let mut work = Vec::new();
        for a in 0..=20 {
            for b in 0..=20 {
                let (a, b) = (a as f32 / 20.0, b as f32 / 20.0);
                assert_eq!(one.value(&[a], &mut work), shaped(a));
                assert_eq!(two.value(&[a, b], &mut work), shaped(a * b));
            }
        }
    }

    /// One expression of `t`, or of PixelMath's `$T`, is each channel of
    /// the picture beneath in its own expression.
    #[test]
    fn this_channel_is_the_channel_the_expression_is_of() {
        let one = || Expression::parse("$T * 2 + r").unwrap();
        let step = PixelMath::new([one(), one(), one()], |_| None).unwrap();
        assert!(step.reads.is_empty());
        let (mut samples, mut work) = (Vec::new(), Vec::new());
        assert_eq!(
            step.apply([0.1, 0.2, 0.3], &[], &mut samples, &mut work),
            [0.1 * 2.0 + 0.1, 0.2 * 2.0 + 0.1, 0.3 * 2.0 + 0.1]
        );
        assert_eq!(Expression::parse("t").unwrap().inputs(), ["t"]);
        // `l` is the luminance beneath, with the picture's weights.
        let gray = || Expression::parse("l").unwrap();
        let mut step = PixelMath::new([gray(), gray(), gray()], |_| None).unwrap();
        step.luma = [0.5, 0.25, 0.25];
        assert_eq!(
            step.apply([0.4, 0.8, 0.0], &[], &mut samples, &mut work),
            [0.4; 3]
        );
        assert!(Expression::parse("$ 2").is_err());
    }

    /// A result that leaves the picture's range is rescaled into it in
    /// proportion; one within it is left as computed.
    #[test]
    fn a_result_outside_the_range_is_rescaled_into_it() {
        let double = || Expression::parse("t * 2 - 0.5").unwrap();
        let mut step = PixelMath::new([double(), double(), double()], |_| None).unwrap();
        let (mut samples, mut work) = (Vec::new(), Vec::new());
        let mut worked =
            |step: &PixelMath, pixel: [f32; 3]| step.apply(pixel, &[], &mut samples, &mut work);
        assert_eq!(worked(&step, [0.0, 0.5, 1.0]), [-0.5, 0.5, 1.5]);
        // Measured from -0.5 to 1.5: onto 0 to 1.
        step.fit = Some([-0.5, 1.5]);
        assert_eq!(worked(&step, [0.0, 0.5, 1.0]), [0.0, 0.5, 1.0]);
        // In a picture that reaches 2 the top is in range, so only the
        // part below 0 is brought in: -0.5 to 2 onto 0 to 2.
        step.peak = 2.0;
        assert_eq!(step.rescale(), [-0.5, 0.8]);
        // Only above the peak: scaled, with black where it was.
        step.peak = 1.0;
        step.fit = Some([0.2, 4.0]);
        assert_eq!(step.rescale(), [0.0, 0.25]);
        // Within the range, or not measured: as computed.
        step.fit = Some([0.1, 0.9]);
        assert_eq!(step.rescale(), [0.0, 1.0]);
        step.fit = Some([f32::NAN, 2.0]);
        assert_eq!(step.rescale(), [0.0, 1.0]);
        assert_eq!(step.unscaled().fit, None);
    }

    /// A mask by color: the hue is the color wheel's, a gray has none,
    /// and the two selecting functions give 1 inside their range and fall
    /// to 0 over the feather beyond it. The hue's range wraps at red.
    #[test]
    fn a_color_is_selected_by_its_hue_and_saturation() {
        let value = |source: &str, samples: &[f32]| {
            Expression::parse(source)
                .unwrap_or_else(|error| panic!("{source}: {error}"))
                .value(samples, &mut Vec::new())
        };
        let hue_of = |color: [f32; 3]| value("hue(r, g, b)", &color);
        for (color, degrees) in [
            ([1.0, 0.0, 0.0], 0.0),
            ([1.0, 1.0, 0.0], 60.0),
            ([0.0, 1.0, 0.0], 120.0),
            ([0.0, 1.0, 1.0], 180.0),
            ([0.0, 0.0, 1.0], 240.0),
            ([1.0, 0.0, 1.0], 300.0),
            // A red with more blue than green is just short of a turn.
            ([1.0, 0.0, 0.25], 345.0),
            // A faint color has the hue of the same color at full strength.
            ([0.2, 0.1, 0.1], 0.0),
            ([0.1, 0.1, 0.2], 240.0),
        ] {
            assert!((hue_of(color) - degrees).abs() < 1e-3, "{color:?}");
        }
        // A gray, black, and a color that is not a number have no hue.
        assert_eq!(hue_of([0.5, 0.5, 0.5]), 0.0);
        assert_eq!(hue_of([0.0, 0.0, 0.0]), 0.0);
        assert_eq!(hue_of([f32::NAN, 0.2, 0.1]), 0.0);

        let saturation_of = |color: [f32; 3]| value("saturation(r, g, b)", &color);
        assert_eq!(saturation_of([0.5, 0.5, 0.5]), 0.0);
        assert_eq!(saturation_of([0.0, 0.0, 0.0]), 0.0);
        assert_eq!(saturation_of([0.0, 0.0, 0.7]), 1.0);
        assert!((saturation_of([0.8, 0.4, 0.6]) - 0.5).abs() < 1e-6);
        assert_eq!(saturation_of([f32::NAN, 0.2, 0.1]), 0.0);

        // Inside, on the edge, half way down the feather, and past it.
        let inside = |x: f32| value("within(x, 0.2, 0.6, 0.1)", &[x]);
        assert_eq!(inside(0.4), 1.0);
        assert_eq!(inside(0.2), 1.0);
        assert!((inside(0.15) - 0.5).abs() < 1e-5);
        assert!((inside(0.65) - 0.5).abs() < 1e-5);
        assert_eq!(inside(0.05), 0.0);
        assert_eq!(inside(0.8), 0.0);
        assert_eq!(inside(f32::NAN), 0.0);
        // No feather is a hard edge, and a low above the high is nothing.
        assert_eq!(value("within(x, 0.2, 0.6, 0)", &[0.19]), 0.0);
        assert_eq!(value("within(x, 0.6, 0.2, 0)", &[0.4]), 0.0);

        // Blue, 60 degrees wide, with 20 degrees of feather.
        let blue = |hue: f32| value("near_hue(h, 240, 60, 20)", &[hue]);
        assert_eq!(blue(240.0), 1.0);
        assert_eq!(blue(270.0), 1.0);
        assert!((blue(280.0) - 0.5).abs() < 1e-4);
        assert_eq!(blue(300.0), 0.0);
        assert_eq!(blue(120.0), 0.0);
        // Red's range reaches across 0: 350 and 10 are both 10 from it.
        let red = |hue: f32| value("near_hue(h, 0, 30, 10)", &[hue]);
        assert_eq!(red(350.0), 1.0);
        assert_eq!(red(10.0), 1.0);
        assert!((red(340.0) - 0.5).abs() < 1e-4);
        assert_eq!(red(180.0), 0.0);
        // A width of a whole turn is every hue.
        assert_eq!(value("near_hue(h, 90, 360, 0)", &[271.0]), 1.0);
        assert_eq!(blue(f32::NAN), 0.0);

        // The two together, as a mask by color is written.
        let mask = "near_hue(hue(r, g, b), 240, 60, 20) * within(saturation(r, g, b), 0.3, 1, 0.1)";
        assert_eq!(value(mask, &[0.1, 0.2, 0.9]), 1.0);
        assert_eq!(value(mask, &[0.9, 0.2, 0.1]), 0.0);
        // A blue too near gray is left out.
        assert_eq!(value(mask, &[0.50, 0.50, 0.55]), 0.0);
        assert_eq!(
            Expression::parse("within(x, 0, 1)").unwrap_err().problem,
            "`within` takes 4 values, and 3 are given."
        );
    }

    /// Every function the parser reads has help, and help is of no other.
    #[test]
    fn every_function_has_help() {
        let helped: Vec<&str> = FUNCTION_HELP.iter().map(|help| help.name).collect();
        let read: Vec<&str> = FUNCTIONS
            .iter()
            .map(|(name, _, _)| *name)
            .chain(OF_MANY)
            .collect();
        for name in &read {
            assert!(helped.contains(name), "{name} has no help");
        }
        assert_eq!(helped.len(), read.len());
        // Each form reads as an expression, its values as inputs.
        for help in FUNCTION_HELP {
            let form = help.form.replace(", ...", "");
            assert!(Expression::parse(&form).is_ok(), "{}", help.form);
            assert!(help.form.starts_with(help.name));
        }
    }

    #[test]
    fn text_is_read_in_stretches_for_an_editor_to_color() {
        let kinds = |source: &str| -> Vec<(String, SpanKind)> {
            let text: Vec<char> = source.chars().collect();
            spans(source)
                .into_iter()
                .map(|span| (text[span.start..span.end].iter().collect(), span.kind))
                .collect()
        };
        use SpanKind::*;
        let read = kinds("m = max(Ha, 1e-2) ^ ~$T; blur (m) # ha@stars <= .5");
        let expected = [
            ("m", Name),
            ("=", Mark),
            ("max", Function),
            ("(", Mark),
            ("Ha", Name),
            (",", Mark),
            ("1e-2", Number),
            (")", Mark),
            ("^", Mark),
            ("~", Mark),
            ("$T", Name),
            (";", Mark),
            ("blur", UnknownFunction),
            ("(", Mark),
            ("m", Name),
            (")", Mark),
            ("#", Unknown),
            ("ha@stars", Name),
            ("<=", Mark),
            (".5", Number),
        ];
        assert_eq!(read.len(), expected.len(), "{read:?}");
        for ((text, kind), (wanted, wanted_kind)) in read.iter().zip(expected) {
            assert_eq!((text.as_str(), *kind), (wanted, wanted_kind));
        }
        // A function's name with no bracket is a name, and unfinished text
        // is read as far as it goes.
        assert_eq!(kinds("max + (")[0].1, Name);
        assert!(spans("").is_empty());
    }

    #[test]
    fn a_problem_says_what_is_wrong_and_where() {
        assert_eq!(problem("").at, 1);
        assert!(problem("  ").problem.contains("empty"));
        let missing = problem("(ha + oiii");
        assert_eq!((missing.at, missing.problem.contains("`)`")), (11, true));
        let extra = problem("ha oiii");
        assert_eq!(extra.at, 4);
        assert!(extra.problem.contains("operator"), "{extra}");
        assert_eq!(problem("ha + * 2").at, 6);
        assert!(problem("p = ha q = 2; p").problem.contains("new line"));
        assert_eq!(problem("ha # 2").at, 4);
        assert!(problem("mtf(1)").problem.contains("takes 2 values"));
        assert!(problem("blur(ha)").problem.contains("no function `blur`"));
        assert!(problem("min = 2; min").problem.contains("function"));
        assert!(problem("max + 1").problem.contains("max(...)"));
        assert!(problem("1.2.3").problem.contains("not a number"));
        assert_eq!(
            problem("ha +").to_string(),
            "At character 5: A value is expected at the end."
        );
        // Deep nesting is refused, not run out of room at each pixel.
        let deep = format!("{}1{}", "(1 + ".repeat(40), ")".repeat(40));
        assert!(problem(&deep).problem.contains("nested"));
    }
}
