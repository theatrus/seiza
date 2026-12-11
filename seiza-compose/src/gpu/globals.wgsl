// What every pass of the canvas shares.

// One layer of the Combine stage.
struct Layer {
    // rgb: the layer's color. a: its opacity, 0 when the layer is hidden.
    color: vec4f,
    // x: the row of the stretch table that holds this layer's stretch.
    // y: the layer's place among the healed layers, or -1 when it has no
    // heals of its own. z: the mask layer of the layer it is clipped to, or
    // -1. w: the layer's own curve amount.
    stretch: vec4f,
    // x: the band the layer shows, y: the blend mode. z: a second band
    // blended into the first before the stretch, or -1. w: how much of it.
    select: vec4f,
    // x: 0 for a layer that shows a band; 1 exposure, 2 curves, 3 saturation
    // for an adjustment of the layers beneath; 10 for the start of a group
    // and 11 for its end; 12 for a layer of its color everywhere; 13 and 14
    // for a luminance layer; 15 for a Finish step in the stack, whose entry
    // in the Finish steps is y. y: the adjustment's amount.
    // z: the mask layer that limits the layer, or -1 for everywhere.
    // w: 1 for an adjustment of the band layer before it alone.
    adjust: vec4f,
    // x: the computed mask that limits the layer, or -1 for none. y: the
    // layer's layered maps, or -1.
    more: vec4f,
    // The range mask by brightness: x low, y high, z feather, -1 for none.
    range: vec4f,
    // The bands that must all have a sample for the layer to be drawn, -1
    // for none: a texel below 0 is a band with no sample.
    needs: vec4f,
    // Four more.
    needs_more: vec4f,
}

// A layered stretch, as `seiza_stretch::ResolvedLayered` with its maps and
// HDR tail; `layered_constants` in Rust packs it.
struct LayeredStep {
    // The median anchor curve: black, median, target; then the background
    // median of luminance.
    curve: vec4f,
    // x: luminance noise. y: contrast recovery. z: the curve's slope at the
    // background median. w: 1 when the maps hold a core compression base.
    detail: vec4f,
    // The core compression: x the log of its threshold, y how much it takes
    // out, z the floor under the log, w the knee's width.
    core: vec4f,
    // The HDR tail: x 1 when there is one, y the curve's black, z the input
    // above it where the tail starts, w the log of the light there.
    tail: vec4f,
    // The tail: x the curve's slope at the knee, y its own, z how quickly it
    // turns; w the brightest value the stretch gives.
    turn: vec4f,
    // x: the maps' layer. y: 1 when the maps hold a large-scale layer.
    // zw: the maps' width and height.
    maps: vec4f,
    // The guides, each a layer of the input tiles (-1 for none) and the
    // value a texel of 1 stands for: x, y the luminance a channel follows;
    // z, w its fine blur for star cores.
    guides: vec4f,
    // Star cores: x how far they are compressed, y the end slope of the
    // curve they are pulled toward, w its knee. z: the curve's black, for
    // a channel that follows a luminance.
    cores: vec4f,
    // x: the sky floor, the stretched level that becomes black. y: the
    // stretch-table row of what follows the layered stretch, over 0 to its
    // peak, or -1 for nothing. z: 1 for core compression alone, before any
    // stretch: the sample compressed, and the stretch left to row y; 2 for
    // a plain curve of the luminance, read from the stretch-table row w
    // over 0 to guides.y.
    floor: vec4f,
    // The mean of red, green and blue a channel reads in the sky: x its
    // layer of the input tiles (-1 for none), y the value a texel of 1
    // stands for; z, w the noise sigmas above the background median over
    // which it gives way to the luminance.
    average: vec4f,
}

// One step of the Finish stage.
struct FinishStep {
    // x: 1 curves, 2 saturation, 3 heal, 4 stretch, 5 tone and color, 6 a
    // color mixer, 7 a color grading, 8 a tone curve, 9 a multiscale step,
    // 10 a white balance, 11 an unsharp mask, 12 a roll-off, 13 pixel
    // math, 14 a glow, 15 a color noise reduction, 16 a local histogram
    // equalization.
    // y: amount; for tone and color, exposure; for a tone curve or a white
    // balance, 1 when it changes nothing; for a roll-off, where it starts. z: the mask layer that limits the step, or -1
    // for everywhere. w: the step's opacity.
    kind: vec4f,
    // xy: for a heal, where the replacement comes from, in surface pixels.
    // For pixel math, x: the computed mask slot that holds its reads, or -1.
    // z: for a stretch, the first of its three rows of the stretch table.
    // w: for a stretch, 1 when it maps luminance. For tone and color:
    // contrast, highlights, shadows, whites. For a tone curve, z: its row
    // of the stretch table, w: 1 when it maps luminance. For a multiscale
    // step: where it starts, its detail gain, the share of its change that
    // is a lift into the headroom, and 1 for HDR to SDR or 2 for dark
    // structure. For an unsharp
    // mask, x: its threshold, y: the variance its masking gives half the
    // step. For a glow, x: its black point. For a color noise reduction,
    // x: the brightness it protects above. For a local histogram
    // equalization, x: its contrast limit.
    heal: vec4f,
    // rgb: for a heal, the brightness added to the copied color. For tone
    // and color: blacks, texture, clarity, dehaze. For a tone curve, x: its
    // value at SDR white, y: the slope it continues with above white. For
    // a multiscale step, x: the peak of the picture it works on. For a
    // white balance, rgb: the gains of the light of red, green and blue.
    // For a roll-off, x: the peak it approaches.
    shift: vec4f,
    // For tone and color, x: vibrance, y: saturation. z: for tone and color
    // and for a multiscale step, an unsharp mask or a glow, the step's
    // layer in the local passes' textures counted from 1, or 0 when it
    // reads none,
    // w: the variance of
    // fine detail Texture treats as half noise.
    local: vec4f,
    // For tone and color, x: the brightest value it gives, as a multiple
    // of SDR white: 1 for SDR. y, z, w: the range mask by the luminance of
    // the picture beneath the step: low, high and feather, -1 for none.
    range: vec4f,
    // For tone and color, x: the layer in the local passes' textures of
    // Clarity's window, counted from 1: `local.z` when it is the same; y:
    // how far Texture keeps off stars.
    // For a heal, what it adds beside `shift`, which varies over its
    // stroke. xy: where the surface's axis starts, in picture pixels.
    // zw: the axis's direction.
    matched: vec4f,
    // x: the axis's length. y: how far each side is from the axis. z: the
    // first of the surface's rows of the stretch table, or -1 for none:
    // the left side's red, green and blue, then the right side's.
    matched_rows: vec4f,
    // For a color mixer, as `ResolvedMixer::packed` gives it: for the eight
    // ranges of hue in order, the turn of the hue in radians (the first two
    // vectors), the factor of the chroma (the next two) and the stops of
    // light (the last two). For a color grading, as `ResolvedGrading::packed`
    // gives it: for the shadows, the midtones, the highlights and the whole
    // picture, xy the tint on OKLab's two color axes for a lightness of 1
    // and z the stops of light; then x the width of the ramp between tonal
    // ranges and y where a luminance of one half is placed among them.
    // For pixel math, the first three: each channel's program, x: its first
    // step in `globals.programs`, y: how many steps, z: its named values.
    // The fourth, x: what the result is taken down by, y: what it is then
    // multiplied by.
    color: array<vec4f, 6>,
}

// How much of a layer or step a range mask lets apply at a brightness:
// fully from `low` to `high`, fading over `feather` beyond each. A negative
// feather is no range mask. As `RangeMask::weight` in Rust.
fn range_weight(low: f32, high: f32, feather: f32, value: f32) -> f32 {
    if feather < 0.0 {
        return 1.0;
    }
    let soft = max(feather, 1.0e-6);
    let rise = clamp(1.0 + (value - low) / soft, 0.0, 1.0);
    let fall = clamp(1.0 + (high - value) / soft, 0.0, 1.0);
    return rise * fall;
}

// The weight of layer `index`'s range mask at a brightness.
fn layer_range(index: i32, value: f32) -> f32 {
    let range = globals.layers[index].range;
    return range_weight(range.x, range.y, range.z, value);
}

// A heal of one layer.
struct LayerHeal {
    // x: the layer healed. y: 0 for a heal of the band's samples before the
    // stretch, 1 for a heal of the stretched layer. z: the mask layer that
    // holds the heal's stroke. w: the brightness added to the copy.
    what: vec4f,
    // xy: where the copy comes from, in surface pixels.
    offset: vec4f,
    // What the heal adds beside `what.w`, which varies over its stroke, as
    // a Finish step's: the surface's axis, then its length, its sides'
    // distance and its first row, the left side's, with the right side's
    // after it.
    matched: vec4f,
    matched_rows: vec4f,
}

// A mask computed at each pixel from up to eight bands.
struct ComputedMask {
    // x: the band, or -1 for none. y: a second band blended into it before
    // the stretch, or -1. z: how much of the second. w: the row of the
    // stretch table that holds the band's stretch, plus 256 times one more
    // than the place of the band's layered stretch in `globals.layered`,
    // which the row then stops before.
    reads: array<vec4f, 8>,
    // x: 1 to raise the product to the power of 1 minus itself. y: 1 for
    // 1 minus the result. z: the power the shaped product is raised to.
    // w: how far the mask is grown before it is smoothed, in surface
    // pixels; below 0 it is shrunk by that much, and 0 is neither.
    shape: vec4f,
    // x: the mask layer of strokes that set the mask to 1, or -1. y: the
    // mask layer of strokes that set it to 0, or -1. z: how far the mask is
    // smoothed before the strokes, as the standard deviation of a blur in
    // surface pixels; 0 is not at all. w: how many surface pixels one pixel
    // of the smoothed mask covers, each way: 1, or 2 for a mask smoothed
    // at half the drawn size.
    touch: vec4f,
    // The mask's pixel math, in place of the product and its shape. x: its
    // first step in `globals.programs`. y: how many steps it has, 0 for no
    // pixel math. z: how many named values it keeps.
    program: vec4f,
}

struct Globals {
    // clip = doc * view.xy + view.zw
    view: vec4f,
    // x, y: surface size in pixels. z: strength of the stroke overlay.
    // w: the mask layer that holds the overlay.
    screen: vec4f,
    // x: number of layers. y: the Finish steps a pass applies end before
    // this one. z: number of heals of single layers. w: the first Finish
    // step a pass applies.
    counts: vec4f,
    layers: array<Layer, 24>,
    finish: array<FinishStep, 8>,
    // Per healed layer: x: its band, y: a second band blended into the
    // first, or -1, z: how much of the second. A place not in use has -1.
    healed: array<vec4f, 4>,
    heals: array<LayerHeal, 16>,
    computed: array<ComputedMask, 8>,
    // x: the Finish step whose neighborhoods the local passes are
    // measuring, or -1. y: the half-width of the local window, z: of the detail window,
    // both in surface pixels. w: for an unsharp mask or a glow, the
    // standard deviation of its Gaussian, whose half-width is y, in the
    // pixels the Gaussian is worked out in.
    local: vec4f,
    // How many surface pixels one pixel of a window's means covers, each
    // way, while the local passes measure them: x for the first window, y
    // for the second. 1, or more for means worked out at a part of the
    // drawn size; `local.y` and `local.z` are then in those pixels.
    reduced: vec4f,
    // The part of the targets this draw fills: x, y, width and height. A
    // window reads only pixels inside it.
    area: vec4f,
    // xyz: the weights of the luminance, from the picture's working space;
    // w: the picture's peak, which screen works up to.
    luma: vec4f,
    // The layered stretches the layers read.
    layered: array<LayeredStep, 12>,
    // The layers one layers pass blends, for a stack drawn in stages: x:
    // the first, y: the one it stops before. z: 1 when the pass starts from
    // the staged picture, which a step that reads neighbors made of the
    // layers beneath; 0 when it starts from black.
    stage: vec4f,
    // What one layers pass writes and where its stage starts: x: 0 the
    // picture so far, 1 to 5 what is beneath the group at that depth, 6 the
    // cover of the step that ends the stage. y: how many groups the stage
    // starts inside. z: how many groups past the deepest kept are open
    // there.
    outputs: vec4f,
    // Linear light in the picture's working space to OKLab's cone
    // responses, a row in each xyz, and back, as `grade::Oklab` in Rust.
    to_lms: array<vec4f, 3>,
    from_lms: array<vec4f, 3>,
    // The viewport the passes draw in, in surface pixels: x, y, width and
    // height. `view` maps the picture to clip space within it.
    viewport: vec4f,
    // Per local step, by its layer of the local textures: how many surface
    // pixels one pixel of its means covers, x for its first window and y
    // for its second, as `reduced` was while they were measured.
    local_scales: array<vec4f, 4>,
    // The steps of every pixel math program, one after another. x: the
    // step's number, as `pixel_math::Op::packed` in Rust gives it. y: the
    // number, place or count it carries.
    programs: array<vec4f, 256>,
}

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var linear_sampler: sampler;
// Each layer's stretch, sampled: one row per layer. A row is indexed by the
// square root of the band's sample, so the dark end, where a stretch is
// steepest, gets most of the entries.
@group(0) @binding(2) var stretch_table: texture_2d<f32>;
// The layered stretches' maps, at a quarter of the picture's resolution, a
// layer each: red the core compression's base, green the large-scale layer.
@group(0) @binding(3) var layered_maps: texture_2d_array<f32>;

// An S-shaped contrast curve for a positive amount, and a flattening one for
// a negative amount. 0 leaves x unchanged. The curve shapes the values up to
// SDR white: a positive amount passes a value above 1 as it is, and a
// negative amount draws it toward mid gray along the line of the values
// beneath, as `render::contrast_curve` does.
fn contrast_curve(x: f32, amount: f32) -> f32 {
    let held = max(x, 0.0);
    if amount >= 0.0 {
        if held >= 1.0 {
            return held;
        }
        return mix(held, held * held * (3.0 - 2.0 * held), min(amount, 1.0));
    }
    return mix(held, 0.5, min(-amount, 1.0) * 0.5);
}

// The constants of `seiza_compose::tone`, which says what each one is.
const SHIFT: f32 = 0.14;
const WHITE_REACH: f32 = 0.3;
const BLACK_REACH: f32 = 0.1;
const LOCAL_EDGE: f32 = 0.0025;
const CLARITY_GAIN: f32 = 1.0;
const TEXTURE_GAIN: f32 = 1.5;
const DEHAZE_STRENGTH: f32 = 0.95;
const HAZE: f32 = 0.5;
const SHOULDER_START: f32 = 0.8;

// One row of the stretch table at a value from 0 to 1. A row is indexed by
// the square root of the value, as a layer's row is.
fn table_value(value: f32, row: f32) -> f32 {
    let size = vec2f(textureDimensions(stretch_table));
    let at = vec2f(
        (sqrt(clamp(value, 0.0, 1.0)) * (size.x - 1.0) + 0.5) / size.x,
        (row + 0.5) / size.y,
    );
    return textureSampleLevel(stretch_table, linear_sampler, at, 0.0).r;
}

// The picture's pixels at the center of a surface pixel.
fn doc_of(pixel: vec2i) -> vec2f {
    let place = (vec2f(pixel) + 0.5 - globals.viewport.xy) / globals.viewport.zw;
    let clip = vec2f(place.x * 2.0 - 1.0, 1.0 - place.y * 2.0);
    return (clip - globals.view.zw) / globals.view.xy;
}

// One row of the stretch table at a place from 0 to 1 along it.
fn table_along(place: f32, row: f32) -> f32 {
    let size = vec2f(textureDimensions(stretch_table));
    let at = vec2f(
        (clamp(place, 0.0, 1.0) * (size.x - 1.0) + 0.5) / size.x,
        (row + 0.5) / size.y,
    );
    return textureSampleLevel(stretch_table, linear_sampler, at, 0.0).r;
}

// What a heal adds at a place in the picture beside its shift, for one of
// its `channels` channels: its surface's two sides at the place along the
// axis, mixed by the place across it. As `HealMatch::at` in Rust.
fn matched_at(surface: vec4f, rows: vec4f, doc: vec2f, channel: f32, channels: f32) -> f32 {
    if rows.z < 0.0 {
        return 0.0;
    }
    let offset = doc - surface.xy;
    let along = dot(offset, surface.zw) / max(rows.x, 1.0e-6);
    let across = clamp(
        (offset.y * surface.z - offset.x * surface.w) / (2.0 * max(rows.y, 1.0e-6)) + 0.5,
        0.0,
        1.0,
    );
    let left = table_along(along, rows.z + channel);
    let right = table_along(along, rows.z + channels + channel);
    return mix(left, right, across);
}

// A stretch of the picture. Its three rows map red, green and blue. With
// luminance, the first row maps the Rec. 709 luminance and the pixel is
// scaled by one factor, kept in gamut, as Seiza's luminance-preserving
// strategy applies a curve.
fn stretch_picture(color: vec3f, step: FinishStep) -> vec3f {
    let row = step.heal.z;
    if step.heal.w < 0.5 {
        return vec3f(
            table_value(color.r, row),
            table_value(color.g, row + 1.0),
            table_value(color.b, row + 2.0),
        );
    }
    let luminance = dot(color, globals.luma.xyz);
    let mapped = table_value(luminance, row);
    if luminance <= 1.0e-8 {
        return vec3f(mapped);
    }
    var scale = mapped / luminance;
    let maximum = max(max(color.r, color.g), max(color.b, 0.0));
    if maximum * scale > 1.0 {
        scale = 1.0 / maximum;
    }
    return clamp(color * scale, vec3f(0.0), vec3f(1.0));
}

// Vibrance and saturation, each from -1 to 1. Vibrance changes a muted
// color more than a vivid one. The CPU render's `colorfulness` is the same.
fn colorfulness(color: vec3f, vibrance: f32, saturation: f32) -> vec3f {
    let luminance = dot(color, globals.luma.xyz);
    let high = max(max(color.r, color.g), color.b);
    let low = min(min(color.r, color.g), color.b);
    var vivid = 0.0;
    if high > 1.0e-6 {
        vivid = clamp((high - low) / high, 0.0, 1.0);
    }
    let gain = (1.0 + saturation) * (1.0 + vibrance * (1.0 - vivid));
    return max(vec3f(luminance) + (color - vec3f(luminance)) * gain, vec3f(0.0));
}

// Tone and color with the means over a pixel's windows, as
// `Tone::apply_around` applies it: `local` over the local window,
// `around_clarity` over Clarity's and `detail` over Texture's. `measured` is the luminance
// the means were measured with at this pixel.
fn tone(
    start: vec3f,
    measured: f32,
    local: vec4f,
    around_clarity: vec2f,
    detail: vec2f,
    step: FinishStep,
) -> vec3f {
    let exposure = step.kind.y;
    let contrast = step.heal.x;
    let highlights = step.heal.y;
    let shadows = step.heal.z;
    let whites = step.heal.w;
    let blacks = step.shift.x;
    let texture = step.shift.y;
    let clarity = step.shift.z;
    let dehaze = step.shift.w;
    let mean = local.x;
    let variance = max(local.y - mean * mean, 0.0);
    let edge = variance / (variance + LOCAL_EDGE);
    var base = mean + edge * (measured - mean);
    let guided = (local.w - mean * local.z) / (variance + LOCAL_EDGE);
    let veil = clamp(min(local.z + guided * (measured - mean), local.z), 0.0, 1.0);
    let wide_variance = max(around_clarity.y - around_clarity.x * around_clarity.x, 0.0);
    var wide = around_clarity.x
        + wide_variance / (wide_variance + LOCAL_EDGE) * (measured - around_clarity.x);
    let fine_variance = max(detail.y - detail.x * detail.x, 0.0);
    let detailed = fine_variance / (fine_variance + step.local.w);
    let star = fine_variance / (fine_variance + LOCAL_EDGE);
    var fine = detail.x + step.matched.y * star * (measured - detail.x);

    var color = start;
    var own = dot(color, globals.luma.xyz);
    var scale = 1.0;
    var offset = 0.0;
    if dehaze > 0.0 {
        let lifted = DEHAZE_STRENGTH * dehaze * veil;
        scale = 1.0 / (1.0 - lifted);
        offset = -lifted * scale;
    } else if dehaze < 0.0 {
        let toward = HAZE * -dehaze;
        scale = 1.0 - toward;
        offset = toward * base;
    }
    if dehaze != 0.0 {
        color = max(fma(vec3f(scale), color, vec3f(offset)), vec3f(0.0));
        own = fma(scale, own, offset);
        base = fma(scale, base, offset);
        wide = fma(scale, wide, offset);
        fine = fma(scale, fine, offset);
    }

    let gain = exp2(exposure);
    let white = 1.0 - WHITE_REACH * whites;
    let black = -BLACK_REACH * blacks;
    let pixel = (max(own, 0.0) * gain - black) / (white - black);
    let around = (max(base, 0.0) * gain - black) / (white - black);
    let small = (max(fine, 0.0) * gain - black) / (white - black);
    let toned = clamp(around, 0.0, 1.0);
    let lifted = toned + SHIFT * shadows * 6.75 * toned * (1.0 - toned) * (1.0 - toned);
    let moved = lifted + SHIFT * highlights * 6.75 * lifted * lifted * (1.0 - lifted);
    var value = pixel + (moved - toned);
    let large = (max(wide, 0.0) * gain - black) / (white - black);
    let midtone = clamp(large, 0.0, 1.0);
    value += clarity * CLARITY_GAIN * (pixel - large) * 4.0 * midtone * (1.0 - midtone);
    value += texture * TEXTURE_GAIN * detailed * (pixel - small);
    let peak = step.range.x;
    var mapped = contrast_curve(clamp(value, 0.0, 1.0), contrast);
    // An HDR picture's shoulder above SDR white, as `hdr_shoulder`.
    let room = peak - 1.0;
    if room > 0.0 && value > 1.0 {
        let over = value - 1.0;
        let straight = SHOULDER_START * room;
        if over <= straight {
            mapped += over;
        } else {
            let rest = room - straight;
            mapped += straight + rest * (1.0 - exp(-(over - straight) / rest));
        }
    }

    let luminance = dot(color, globals.luma.xyz);
    var scaled = vec3f(mapped);
    if luminance > 1.0e-8 {
        var factor = mapped / luminance;
        let maximum = max(max(color.r, color.g), max(color.b, 0.0));
        if maximum * factor > peak {
            factor = peak / maximum;
        }
        scaled = clamp(color * factor, vec3f(0.0), vec3f(peak));
    }
    return min(colorfulness(scaled, step.local.x, step.local.y), vec3f(peak));
}

// The constants of `seiza_compose::grade`, which says what each one is.
const HUE_CENTERS = array<f32, 8>(29.23, 52.78, 109.77, 142.50, 194.77, 264.05, 293.77, 328.36);
const NEUTRAL: f32 = 0.06;

// The light of a value on the extended sRGB curve, and the value of light.
fn curve_light(value: f32) -> f32 {
    if value <= 0.04045 {
        return max(value, 0.0) / 12.92;
    }
    return pow((value + 0.055) / 1.055, 2.4);
}

fn curve_value(light: f32) -> f32 {
    if light <= 0.0031308 {
        return 12.92 * max(light, 0.0);
    }
    return 1.055 * pow(light, 1.0 / 2.4) - 0.055;
}

// A pixel's OKLab lightness and two color axes, as `Oklab::lab` in Rust.
fn oklab_of(color: vec3f) -> vec3f {
    let light = vec3f(curve_light(color.r), curve_light(color.g), curve_light(color.b));
    let roots = pow(
        max(
            vec3f(
                dot(globals.to_lms[0].xyz, light),
                dot(globals.to_lms[1].xyz, light),
                dot(globals.to_lms[2].xyz, light),
            ),
            vec3f(0.0),
        ),
        vec3f(1.0 / 3.0),
    );
    return vec3f(
        dot(vec3f(0.21045426, 0.7936178, -0.004072047), roots),
        dot(vec3f(1.9779985, -2.4285922, 0.4505937), roots),
        dot(vec3f(0.025904037, 0.78277177, -0.80867577), roots),
    );
}

// The pixel of an OKLab color, desaturated toward the gray of its luminance
// until no channel is negative, as `Oklab::color` in Rust.
fn oklab_color(lab: vec3f) -> vec3f {
    let roots = vec3f(
        dot(vec3f(1.0, 0.39633778, 0.21580376), lab),
        dot(vec3f(1.0, -0.105561346, -0.06385417), lab),
        dot(vec3f(1.0, -0.08948418, -1.2914855), lab),
    );
    let cones = roots * roots * roots;
    var light = vec3f(
        dot(globals.from_lms[0].xyz, cones),
        dot(globals.from_lms[1].xyz, cones),
        dot(globals.from_lms[2].xyz, cones),
    );
    let least = min(light.r, min(light.g, light.b));
    if least < 0.0 {
        let luminance = dot(light, globals.luma.xyz);
        if luminance <= 0.0 {
            light = vec3f(0.0);
        } else {
            let share = luminance / (luminance - least);
            light = max(vec3f(luminance) + share * (light - vec3f(luminance)), vec3f(0.0));
        }
    }
    return vec3f(curve_value(light.r), curve_value(light.g), curve_value(light.b));
}

// One of a color mixer's three settings at a place between two ranges of
// hue: `at` is 0 for the turns, 8 for the factors and 16 for the stops.
fn mixer_value(step: FinishStep, at: i32, first: i32, second: i32, share: f32) -> f32 {
    let low = step.color[(at + first) / 4][(at + first) % 4];
    let high = step.color[(at + second) / 4][(at + second) % 4];
    return low + (high - low) * share;
}

// A color mixer, as `ResolvedMixer::apply` in Rust.
fn color_mixer(color: vec3f, step: FinishStep) -> vec3f {
    let lab = oklab_of(color);
    let chroma = length(lab.yz);
    // A gray has no hue, and black no color.
    if chroma <= 0.0 || lab.x <= 0.0 {
        return color;
    }
    var hue = degrees(atan2(lab.z, lab.y));
    if hue < 0.0 {
        hue += 360.0;
    }
    // The two ranges the hue lies between. Below the first center, the hue
    // is past the last one.
    if hue < HUE_CENTERS[0] {
        hue += 360.0;
    }
    var first = 7;
    for (var index = 1; index < 8; index++) {
        if hue < HUE_CENTERS[index] {
            first = index - 1;
            break;
        }
    }
    let second = (first + 1) % 8;
    let low = HUE_CENTERS[first];
    var high = HUE_CENTERS[second];
    if second == 0 {
        high += 360.0;
    }
    let share = smoothstep(low, high, hue);
    let shift = mixer_value(step, 0, first, second, share);
    let gain = mixer_value(step, 8, first, second, share);
    let stops = mixer_value(step, 16, first, second, share);
    if shift == 0.0 && gain == 1.0 && stops == 0.0 {
        return color;
    }
    let colored = smoothstep(0.0, NEUTRAL, chroma / lab.x);
    let scale = exp2(stops * colored / 3.0);
    let turned = vec2f(
        lab.y * cos(shift) - lab.z * sin(shift),
        lab.y * sin(shift) + lab.z * cos(shift),
    );
    return oklab_color(vec3f(lab.x * scale, gain * scale * turned));
}

// A color grading, as `ResolvedGrading::apply` in Rust.
fn color_grading(color: vec3f, step: FinishStep) -> vec3f {
    let edge = step.color[4].x;
    let middle = step.color[4].y;
    let tone = clamp(dot(color, globals.luma.xyz), 0.0, 1.0);
    let placed = tone / ((1.0 / middle - 2.0) * (1.0 - tone) + 1.0);
    let shadows = 1.0 - smoothstep(0.0, edge, placed);
    let highlights = smoothstep(1.0 - edge, 1.0, placed);
    let midtones = 1.0 - shadows - highlights;
    let grade = shadows * step.color[0].xyz + midtones * step.color[1].xyz
        + highlights * step.color[2].xyz + step.color[3].xyz;
    if grade.x == 0.0 && grade.y == 0.0 && grade.z == 0.0 {
        return color;
    }
    let lab = oklab_of(color);
    let scale = exp2(grade.z / 3.0);
    return oklab_color(vec3f(lab.x * scale, scale * (lab.yz + lab.x * grade.xy)));
}

// A tone curve at one value, as `ResolvedToneCurve::map` in Rust. Its row
// of the stretch table holds the curve's difference from the identity up to
// SDR white; above white the curve continues along a line.
fn tone_curve_value(x: f32, step: FinishStep) -> f32 {
    let held = max(x, 0.0);
    if held >= 1.0 {
        return step.shift.x + step.shift.y * (held - 1.0);
    }
    return held + table_value(held, step.heal.z);
}

// A tone curve of a pixel's luminance, with its color kept, or of red,
// green and blue alike, as `ResolvedToneCurve::apply` in Rust.
fn tone_curve(color: vec3f, step: FinishStep) -> vec3f {
    if step.heal.w < 0.5 {
        return vec3f(
            tone_curve_value(color.r, step),
            tone_curve_value(color.g, step),
            tone_curve_value(color.b, step),
        );
    }
    let luminance = dot(color, globals.luma.xyz);
    let mapped = tone_curve_value(luminance, step);
    if luminance <= 1.0e-8 {
        return vec3f(mapped);
    }
    return max(color * (mapped / luminance), vec3f(0.0));
}

// The constants of `seiza_compose::multiscale`, which says what each one
// is.
const MULTISCALE_EDGE: f32 = 0.1;
const MULTISCALE_EDGE_FLOOR: f32 = 1.0e-4;
const MULTISCALE_COMPRESSION: f32 = 3.0;

const MULTISCALE_DARK_POWER: f32 = 2.5;
const MULTISCALE_DARK_EDGE: f32 = 0.35;
const MULTISCALE_DARK_RAMP: f32 = 0.1;

// A window's mean, drawn toward `value` where the window's standard
// deviation is large beside `share` of the mean.
fn multiscale_toward(means: vec2f, value: f32, share: f32) -> f32 {
    let variance = max(means.y - means.x * means.x, 0.0);
    let edge = share * means.x;
    return means.x
        + variance / (variance + edge * edge + MULTISCALE_EDGE_FLOOR) * (value - means.x);
}

// What a pixel of dark structure is multiplied by, as
// `ResolvedMultiscale::darkening` in Rust.
fn multiscale_darkening(measured: f32, wide: vec2f, fine: vec2f, step: FinishStep) -> f32 {
    let small = multiscale_toward(fine, measured, MULTISCALE_EDGE);
    let surroundings = max(multiscale_toward(wide, small, MULTISCALE_DARK_EDGE), 0.0);
    let left = clamp(small / max(surroundings, 1.0e-4), 1.0e-3, 1.0);
    let along = clamp((wide.x - step.heal.x) / MULTISCALE_DARK_RAMP, 0.0, 1.0);
    let applies = along * along * (3.0 - 2.0 * along);
    return pow(left, MULTISCALE_DARK_POWER * step.kind.y * applies);
}

// The curve of the base, as `ResolvedMultiscale::curve` in Rust.
fn multiscale_curve(base: f32, step: FinishStep) -> f32 {
    let start = step.heal.x;
    let peak = step.shift.x;
    if base <= start {
        return base;
    }
    if step.heal.w > 0.5 {
        let top = max(peak, 1.0);
        let ratio = (top - start) / (1.0 - start);
        let along = (min(base, top) - start) / (top - start);
        return start + (1.0 - start) * along * ratio / (1.0 + (ratio - 1.0) * along);
    }
    let along = (base - start) / (1.0 - start);
    let down = start + (1.0 - start) * along / (1.0 + MULTISCALE_COMPRESSION * along);
    let within = min(along, 1.0);
    let up = max(start + (1.0 - start) * within + (peak - 1.0) * within * within, base);
    let moved = (1.0 - step.heal.z) * (down - base) + step.heal.z * (up - base);
    return base + step.kind.y * moved;
}

// A multiscale step with the means over a pixel's wide and fine windows,
// as `ResolvedMultiscale::apply_around` applies it. `measured` is the
// luminance the means were measured with at this pixel.
fn multiscale(color: vec3f, measured: f32, wide: vec2f, fine: vec2f, step: FinishStep) -> vec3f {
    if step.heal.w > 1.5 {
        return color * multiscale_darkening(measured, wide, fine, step);
    }
    let start = step.heal.x;
    let to_sdr = step.heal.w > 0.5;
    let peak = step.shift.x;
    var ceiling = peak;
    var top = 1.0;
    if to_sdr {
        ceiling = 1.0;
        top = max(peak, 1.0);
    }
    let brightest = max(max(color.r, color.g), max(color.b, 0.0));
    var limit = max(ceiling, brightest);
    if to_sdr {
        limit = ceiling;
    }
    let small = multiscale_toward(fine, measured, MULTISCALE_EDGE);
    let base = max(multiscale_toward(wide, small, MULTISCALE_EDGE), 0.0);
    let own = dot(color, globals.luma.xyz);
    let mapped = multiscale_curve(base, step);
    let along = clamp((base - start) / (top - start), 0.0, 1.0);
    let gain = step.heal.y * along * (2.0 - along);
    let value = own + (mapped - base) + gain * (own - base);
    var kept = own;
    if to_sdr {
        kept = min(own, start);
    }
    let floor = max(mapped, kept);
    var luminance = max(value, 0.0);
    if value > floor {
        let room = ceiling - floor;
        luminance = floor;
        if room > 0.0 {
            luminance = floor + room * (1.0 - exp(-(value - floor) / room));
        }
    }
    if own <= 1.0e-8 {
        return vec3f(min(luminance, limit));
    }
    var scale = luminance / own;
    if brightest * scale > limit {
        scale = limit / brightest;
    }
    return clamp(color * scale, vec3f(0.0), vec3f(limit));
}

// A white balance, as `white_balance::apply_gains` in Rust: the light of
// each channel times its gain. A negative value is mapped as its positive
// twin and keeps its sign, and nothing is clipped.
fn white_balance(color: vec3f, step: FinishStep) -> vec3f {
    let size = abs(color);
    let light = vec3f(curve_light(size.r), curve_light(size.g), curve_light(size.b))
        * step.shift.rgb;
    return sign(color) * vec3f(curve_value(light.r), curve_value(light.g), curve_value(light.b));
}

// A roll-off of the highlights, as `RollOff::apply` in Rust: the pixel's
// brightest channel above the start follows a curve toward the peak, and
// the other two are scaled with it.
fn roll_off(color: vec3f, step: FinishStep) -> vec3f {
    let start = step.kind.y;
    let brightest = max(color.r, max(color.g, color.b));
    if !(brightest > start) {
        return color;
    }
    let room = step.shift.x - start;
    let rolled = start + room * (1.0 - exp(-(brightest - start) / room));
    return color * (rolled / brightest);
}

// An unsharp mask with a pixel's surroundings, as
// `ResolvedUnsharp::apply_around` in Rust. `measured` is the luminance the
// surroundings were measured with at this pixel, `blurred` its Gaussian
// blur there, and `around` the window's mean, mean square, least and
// greatest luminance.
fn unsharp(color: vec3f, measured: f32, blurred: f32, around: vec4f, step: FinishStep) -> vec3f {
    let detail = measured - blurred;
    let cored = sign(detail) * max(abs(detail) - step.heal.x, 0.0);
    var weight = 1.0;
    if step.heal.y > 0.0 {
        let variance = max(around.y - around.x * around.x, 0.0);
        weight = variance / (variance + step.heal.y);
    }
    let change = step.kind.y * weight * cored;
    if change == 0.0 {
        return color;
    }
    let own = dot(color, globals.luma.xyz);
    let sharpened = min(max(own + change, min(around.z, own)), max(around.w, own));
    if sharpened == own {
        return color;
    }
    if own > 1.0e-8 {
        return color * (max(sharpened, 0.0) / own);
    }
    return color + vec3f(sharpened - own);
}

// The light a pixel gives a glow, as `ResolvedGlow::source` in Rust:
// each channel above the black point, `heal.x`, scaled so white stays
// white, and no more than white.
fn glow_source(color: vec3f, step: FinishStep) -> vec3f {
    let black = step.heal.x;
    return clamp((color - vec3f(black)) / (1.0 - black), vec3f(0.0), vec3f(1.0));
}

// A glow with the blurred light around a pixel, `around`, as
// `ResolvedGlow::apply_around` in Rust: a screen blend up to white, and
// nothing added above it.
fn glow(color: vec3f, around: vec3f, step: FinishStep) -> vec3f {
    return color + step.kind.y * around * (vec3f(1.0) - clamp(color, vec3f(0.0), vec3f(1.0)));
}

// A color noise reduction with the blurred color around a pixel, `around`,
// as `ResolvedColorNoise::apply_around` in Rust.
fn color_noise(color: vec3f, around: vec3f, step: FinishStep) -> vec3f {
    let own = dot(color, globals.luma.xyz);
    let near = dot(around, globals.luma.xyz);
    if own <= 1.0e-5 || near <= 1.0e-5 {
        return color;
    }
    let past = clamp((near - step.heal.x) / 0.15, 0.0, 1.0);
    let apart = (own - near) / (0.6 * (near + 0.02));
    let share = step.kind.y * (1.0 - past * past * (3.0 - 2.0 * past)) * exp(-apart * apart);
    let limit = max(max(color.r, color.g), max(color.b, 1.0));
    let smoothed = min(around * (own / near), vec3f(limit));
    return color + share * (smoothed - color);
}

// The share of a pixel of this luminance in each of four bins of a local
// histogram equalization, the first four or the last, as `bins_of` in Rust.
fn histogram_bins(luminance: f32, second: bool) -> vec4f {
    let along = clamp(luminance, 0.0, 1.0) * 7.0;
    var bins = vec4f(0.0, 1.0, 2.0, 3.0);
    if second {
        bins += vec4f(4.0);
    }
    return max(vec4f(1.0) - abs(vec4f(along) - bins), vec4f(0.0));
}

// How wide a bin of that histogram is: the first and the last are half as
// wide as the others.
fn histogram_width(bin: i32) -> f32 {
    if bin == 0 || bin == 7 {
        return 0.5 / 7.0;
    }
    return 1.0 / 7.0;
}

// The new luminance of a pixel in a window whose histogram is `low` then
// `high`, as `ResolvedEqualization::luminance` in Rust.
fn equalized_luminance(own: f32, low: vec4f, high: vec4f, step: FinishStep) -> f32 {
    if own <= 0.0 || own >= 1.0 {
        return own;
    }
    let width = 1.0 / 7.0;
    let limit = step.heal.x;
    let counts = array<f32, 8>(
        low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w,
    );
    var cut = limit;
    var spread = 0.0;
    for (var pass_of = 0; pass_of < 8; pass_of++) {
        var kept = 0.0;
        for (var bin = 0; bin < 8; bin++) {
            kept += min(counts[bin] / histogram_width(bin), cut) * histogram_width(bin);
        }
        spread = 1.0 - kept;
        cut = max(limit - spread, 0.0);
    }
    var density = array<f32, 8>();
    for (var bin = 0; bin < 8; bin++) {
        density[bin] = min(counts[bin] / histogram_width(bin), cut) + spread;
    }
    var sums = array<f32, 8>();
    var shift = 0.0;
    for (var bin = 0; bin < 8; bin++) {
        if bin > 0 {
            sums[bin] = sums[bin - 1] + 0.5 * width * (density[bin - 1] + density[bin]);
        }
        shift += counts[bin] * (f32(bin) * width - sums[bin]);
    }
    let along = own * 7.0;
    let first = min(i32(along), 6);
    let part = along - f32(first);
    let curved = sums[first]
        + width * (density[first] * part
            + 0.5 * (density[first + 1] - density[first]) * part * part);
    let change = step.kind.y * (curved + shift - own);
    if change < 0.0 {
        return own * exp(change / own);
    }
    let room = 1.0 - own;
    return own + room * (1.0 - exp(-change / room));
}

// A local histogram equalization, as `ResolvedEqualization::apply_around`
// in Rust.
fn equalized(color: vec3f, low: vec4f, high: vec4f, step: FinishStep) -> vec3f {
    let own = dot(color, globals.luma.xyz);
    if own <= 1.0e-6 {
        return color;
    }
    let brightest = max(max(color.r, color.g), color.b);
    let limit = max(brightest, 1.0);
    var scale = equalized_luminance(own, low, high, step) / own;
    if brightest * scale > limit {
        scale = limit / brightest;
    }
    return color * scale;
}

// The local and detail means of a pixel alone.
fn alone(color: vec3f) -> array<vec4f, 2> {
    let luminance = dot(color, globals.luma.xyz);
    let darkest = min(min(color.r, color.g), color.b);
    return array<vec4f, 2>(
        vec4f(luminance, luminance * luminance, darkest, luminance * darkest),
        vec4f(luminance, luminance * luminance, 0.0, 0.0),
    );
}

fn truth(holds: bool) -> f32 {
    if holds {
        return 1.0;
    }
    return 0.0;
}

// The midtones transfer function of `x` with its midtones at `m`.
fn program_midtones(m: f32, x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    return (m - 1.0) * x / ((2.0 * m - 1.0) * x - m);
}

// The place of a color on the color wheel in degrees, as
// `pixel_math::hue` in Rust. A gray has no hue and gives 0.
fn program_hue(r: f32, g: f32, b: f32) -> f32 {
    let most = max(r, max(g, b));
    let least = min(r, min(g, b));
    let spread = most - least;
    if !(spread > 0.0) {
        return 0.0;
    }
    var sixth = 0.0;
    if most == r {
        sixth = (g - b) / spread;
    } else if most == g {
        sixth = (b - r) / spread + 2.0;
    } else {
        sixth = (r - g) / spread + 4.0;
    }
    let degrees = 60.0 * sixth;
    if degrees < 0.0 {
        return degrees + 360.0;
    }
    return degrees;
}

// How far a color is from gray, as `pixel_math::saturation` in Rust.
fn program_saturation(r: f32, g: f32, b: f32) -> f32 {
    let most = max(r, max(g, b));
    let least = min(r, min(g, b));
    if !(most > 0.0) {
        return 0.0;
    }
    let share = (most - least) / most;
    if share >= 0.0 {
        return min(share, 1.0);
    }
    return 0.0;
}

// `within(x, low, high, feather)`, as `pixel_math::within` in Rust.
fn program_within(x: f32, low: f32, high: f32, feather: f32) -> f32 {
    let soft = max(feather, 1.0e-6);
    let rise = clamp(1.0 + (x - low) / soft, 0.0, 1.0);
    let fall = clamp(1.0 + (high - x) / soft, 0.0, 1.0);
    let weight = rise * fall;
    if weight >= 0.0 {
        return weight;
    }
    return 0.0;
}

// `near_hue(hue, center, width, feather)`, as `pixel_math::near_hue` in
// Rust.
fn program_near_hue(hue: f32, center: f32, width: f32, feather: f32) -> f32 {
    let turned = hue - center + 180.0;
    let apart = abs(turned - 360.0 * floor(turned / 360.0) - 180.0);
    let weight = clamp(1.0 + (0.5 * width - apart) / max(feather, 1.0e-6), 0.0, 1.0);
    if weight >= 0.0 {
        return weight;
    }
    return 0.0;
}

// A pixel math program run on a pixel's inputs, as
// `pixel_math::Expression::value` in Rust: `count` steps from `start` in
// `globals.programs`, on a stack whose first `named` places are the
// program's named values.
//
// Each step works out one value and the one place it goes, and the stack is
// written once, at the end of the step, by a switch with a case for each
// place. Direct3D's FXC compiler unrolls a loop that writes an array at a
// computed place and cannot unroll a program's loop; it also copies a
// function into every place that calls it, so one write keeps the shader
// small.
fn run_program(start: i32, count: i32, named: i32, inputs: array<f32, 12>) -> f32 {
    var stack: array<f32, 32>;
    var given = inputs;
    var top = named;
    for (var at = start; at < start + count; at++) {
        let step = globals.programs[at];
        let code = i32(step.x);
        let carried = i32(step.y);
        // What the step writes, where, and the top of the stack after it.
        var value = 0.0;
        var place = top;
        var next = top + 1;
        if code == 0 {
            value = step.y;
        } else if code == 1 {
            if carried < 12 {
                value = given[carried];
            }
        } else if code == 2 {
            value = stack[carried];
        } else if code == 3 {
            value = stack[top - 1];
            place = carried;
            next = top - 1;
        } else if code >= 20 && code <= 23 {
            // The least, the greatest, the sum or the mean of the top
            // `carried` values.
            let first = max(top - carried, named);
            value = stack[first];
            for (var each = first + 1; each < top; each++) {
                if code == 20 {
                    value = min(value, stack[each]);
                } else if code == 21 {
                    value = max(value, stack[each]);
                } else {
                    value += stack[each];
                }
            }
            if code == 23 {
                value /= f32(max(top - first, 1));
            }
            place = first;
            next = first + 1;
        } else if code == 36 || code == 37 {
            let d = stack[top - 1];
            let c = stack[top - 2];
            let b = stack[top - 3];
            let a = stack[top - 4];
            if code == 36 {
                value = program_within(a, b, c, d);
            } else {
                value = program_near_hue(a, b, c, d);
            }
            place = top - 4;
            next = top - 3;
        } else if (code >= 30 && code <= 32) || code == 34 || code == 35 {
            let c = stack[top - 1];
            let b = stack[top - 2];
            let a = stack[top - 3];
            if code == 34 {
                value = program_hue(a, b, c);
            } else if code == 35 {
                value = program_saturation(a, b, c);
            } else if code == 30 {
                if a != 0.0 {
                    value = b;
                } else {
                    value = c;
                }
            } else if code == 31 {
                value = min(max(a, b), c);
            } else if c != b {
                value = clamp((a - b) / (c - b), 0.0, 1.0);
            }
            place = top - 3;
            next = top - 2;
        } else if (code >= 9 && code <= 11) || (code >= 24 && code <= 29) {
            let a = stack[top - 1];
            switch code {
                case 9 { value = -a; }
                case 10 { value = 1.0 - a; }
                case 11 { value = truth(a == 0.0); }
                case 24 { value = abs(a); }
                case 25 { value = sqrt(a); }
                case 26 { value = exp(a); }
                case 27 { value = log(a); }
                case 28 { value = log(a) / log(10.0); }
                default { value = log2(a); }
            }
            place = top - 1;
            next = top;
        } else {
            let b = stack[top - 1];
            let a = stack[top - 2];
            switch code {
                case 4 { value = a + b; }
                case 5 { value = a - b; }
                case 6 { value = a * b; }
                case 7 { value = a / b; }
                case 8 { value = pow(a, b); }
                case 12 { value = truth(a < b); }
                case 13 { value = truth(a <= b); }
                case 14 { value = truth(a > b); }
                case 15 { value = truth(a >= b); }
                case 16 { value = truth(a == b); }
                case 17 { value = truth(a != b); }
                case 18 { value = truth(a != 0.0 && b != 0.0); }
                case 19 { value = truth(a != 0.0 || b != 0.0); }
                default { value = program_midtones(a, b); }
            }
            place = top - 2;
            next = top - 1;
        }
        switch place {
            case 0 { stack[0] = value; }
            case 1 { stack[1] = value; }
            case 2 { stack[2] = value; }
            case 3 { stack[3] = value; }
            case 4 { stack[4] = value; }
            case 5 { stack[5] = value; }
            case 6 { stack[6] = value; }
            case 7 { stack[7] = value; }
            case 8 { stack[8] = value; }
            case 9 { stack[9] = value; }
            case 10 { stack[10] = value; }
            case 11 { stack[11] = value; }
            case 12 { stack[12] = value; }
            case 13 { stack[13] = value; }
            case 14 { stack[14] = value; }
            case 15 { stack[15] = value; }
            case 16 { stack[16] = value; }
            case 17 { stack[17] = value; }
            case 18 { stack[18] = value; }
            case 19 { stack[19] = value; }
            case 20 { stack[20] = value; }
            case 21 { stack[21] = value; }
            case 22 { stack[22] = value; }
            case 23 { stack[23] = value; }
            case 24 { stack[24] = value; }
            case 25 { stack[25] = value; }
            case 26 { stack[26] = value; }
            case 27 { stack[27] = value; }
            case 28 { stack[28] = value; }
            case 29 { stack[29] = value; }
            case 30 { stack[30] = value; }
            case 31 { stack[31] = value; }
            default {}
        }
        top = next;
    }
    if top <= named {
        return 0.0;
    }
    return stack[top - 1];
}

// One channel of a pixel math step: the value of `program` (where it
// starts, its steps and its named values) on `inputs`. A value that is
// not a number is 0.
fn program_number(program: vec4f, inputs: array<f32, 12>) -> f32 {
    let value = run_program(i32(program.x), i32(program.y), i32(program.z), inputs);
    if value != value {
        return 0.0;
    }
    return value;
}

// A pixel math step, as `PixelMath::apply` in Rust: the new red, green and
// blue from the step's three programs, whose inputs are `reads` in places 0
// to 7, the picture beneath in places 8 to 10 and its luminance in place
// 11. A value that is not a number is 0.
fn pixel_math(color: vec3f, step: FinishStep, reads: array<f32, 8>) -> vec3f {
    // The reads, then the picture beneath and its luminance. The inputs
    // and the three results are made whole, with no write at a computed
    // place: see `run_program`.
    let inputs = array<f32, 12>(
        reads[0], reads[1], reads[2], reads[3], reads[4], reads[5], reads[6], reads[7],
        color.r, color.g, color.b, dot(color, globals.luma.xyz),
    );
    // One channel after another, so the program's steps are in the shader
    // once. Each result goes to its channel with no write at a computed
    // place.
    var out = vec3f(0.0);
    for (var channel = 0; channel < 3; channel++) {
        let value = program_number(step.color[channel], inputs);
        out = select(out, vec3f(value), vec3<bool>(channel == 0, channel == 1, channel == 2));
    }
    // The rescale of a result that leaves the picture's range: 0 and 1
    // when there is none.
    return (out - vec3f(step.color[3].x)) * step.color[3].y;
}

// A step of the Finish stage that maps each pixel alone: a stretch, a
// curve, a saturation, a color mixer, a color grading, a tone curve, or a
// Tone step or a multiscale step with each pixel's own means. The Finish pass and a step in the stack of layers
// both apply it.
fn step_alone(color: vec3f, step: FinishStep) -> vec3f {
    // Pixel math here is of the picture beneath alone.
    return step_with(color, step, array<f32, 8>());
}

// A step on a pixel alone, as `step_alone`, where pixel math also has the
// inputs it reads in `reads`.
fn step_with(color: vec3f, step: FinishStep, reads: array<f32, 8>) -> vec3f {
    if step.kind.x > 13.5 {
        // A glow, a color noise reduction or a local histogram
        // equalization of a pixel alone changes nothing.
        return color;
    }
    if step.kind.x > 12.5 {
        return pixel_math(color, step, reads);
    }
    if step.kind.x > 11.5 {
        return roll_off(color, step);
    }
    if step.kind.x > 10.5 {
        // An unsharp mask of a pixel alone changes nothing.
        return color;
    }
    if step.kind.x > 9.5 {
        // A white balance at 0 and 0 leaves the pixel as it is.
        if step.kind.y > 0.5 {
            return color;
        }
        return white_balance(color, step);
    }
    if step.kind.x > 8.5 {
        let luminance = dot(color, globals.luma.xyz);
        let means = vec2f(luminance, luminance * luminance);
        return multiscale(color, luminance, means, means, step);
    }
    if step.kind.x > 7.5 {
        // A tone curve at its defaults leaves the pixel as it is.
        if step.kind.y > 0.5 {
            return color;
        }
        return tone_curve(color, step);
    }
    if step.kind.x > 6.5 {
        return color_grading(color, step);
    }
    if step.kind.x > 5.5 {
        return color_mixer(color, step);
    }
    if step.kind.x > 4.5 {
        let means = alone(color);
        return tone(color, means[0].x, means[0], means[0].xy, means[1].xy, step);
    }
    if step.kind.x > 3.5 {
        return stretch_picture(color, step);
    }
    if step.kind.x < 1.5 {
        return vec3f(
            contrast_curve(color.r, step.kind.y),
            contrast_curve(color.g, step.kind.y),
            contrast_curve(color.b, step.kind.y),
        );
    }
    let luminance = dot(color, globals.luma.xyz);
    return max(mix(vec3f(luminance), color, step.kind.y), vec3f(0.0));
}
