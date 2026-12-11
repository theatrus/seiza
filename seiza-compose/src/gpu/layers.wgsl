// The Combine stage: each layer stretches one band, colors it and blends it
// onto the layers beneath. Also the brush strokes that become masks.

@group(1) @binding(0) var tile: texture_2d_array<f32>;
// The masks, one per layer of the array, in surface pixels.
@group(2) @binding(0) var layer_masks: texture_2d_array<f32>;
// The samples of each layer that has heals of its own, in surface pixels.
@group(2) @binding(1) var healed_layers: texture_2d_array<f32>;
// The computed masks that are smoothed, in surface pixels.
@group(2) @binding(2) var smoothed_masks: texture_2d_array<f32>;
// The picture a step in the stack made of the layers beneath it, which a
// later stage of the layers starts from.
@group(2) @binding(3) var staged: texture_2d<f32>;
// What was beneath each group the step is in, at the step, outermost first,
// which a later stage restores as its groups end.
@group(2) @binding(4) var staged_beneath: texture_2d_array<f32>;

struct TileVertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    // Where the fragment is in the picture, in picture pixels.
    @location(1) doc: vec2f,
}

@vertex
fn tile_vertex(
    @builtin(vertex_index) index: u32,
    @location(0) rect: vec4f,
    @location(1) uv_rect: vec4f,
) -> TileVertex {
    let corner = vec2f(f32(index & 1u), f32((index >> 1u) & 1u));
    let doc = mix(rect.xy, rect.zw, corner);
    var out: TileVertex;
    out.position = vec4f(doc * globals.view.xy + globals.view.zw, 0.0, 1.0);
    out.uv = mix(uv_rect.xy, uv_rect.zw, corner);
    out.doc = doc;
    return out;
}

// ---- The layered stretch, as `seiza_stretch::ResolvedLayered` gives it.

// The value on the extended sRGB curve of linear light.
fn layered_encode(light: f32) -> f32 {
    if light <= 0.0031308 {
        return 12.92 * max(light, 0.0);
    }
    return 1.055 * pow(light, 1.0 / 2.4) - 0.055;
}

// The median anchor curve, and its slope.
fn anchor_rescaled(value: f32, curve: vec4f) -> f32 {
    return clamp((value - curve.x) / (1.0 - curve.x), 0.0, 1.0);
}

fn anchor_curve(value: f32, curve: vec4f) -> f32 {
    let r = anchor_rescaled(value, curve);
    let m = curve.y;
    let t = curve.z;
    let denominator = m * (t + r - 1.0) - t * r;
    if abs(denominator) <= 1.1920929e-7 {
        return r;
    }
    return (m - 1.0) * t * r / denominator;
}

fn anchor_slope(value: f32, curve: vec4f) -> f32 {
    let r = anchor_rescaled(value, curve);
    let m = curve.y;
    let t = curve.z;
    let denominator = m * (t + r - 1.0) - t * r;
    return (m - 1.0) * (t - 1.0) * m * t / (denominator * denominator * (1.0 - curve.x));
}

// The curve, continued into the headroom above its knee when there is a tail.
fn layered_curve(value: f32, step: LayeredStep) -> f32 {
    if step.tail.x > 0.5 {
        let above = value - step.tail.y;
        if above > step.tail.z {
            let u = log(above / step.tail.z);
            let light = step.tail.w + step.turn.y * u
                + (step.turn.x - step.turn.y) * step.turn.z * (1.0 - exp(-u / step.turn.z));
            return clamp(layered_encode(exp(light)), 0.0, step.turn.w);
        }
    }
    return anchor_curve(value, step.curve);
}

// One map of a layered stretch at picture position `doc`, interpolated
// between the centres of the map pixels around it; a NaN texel has no
// weight. NaN where all four are.
fn layered_map(step: LayeredStep, doc: vec2f, channel: i32) -> f32 {
    let size = step.maps.zw;
    let at = clamp(doc / 4.0 - 0.5, vec2f(0.0), size - 1.0);
    let low = vec2i(floor(at));
    let high = min(low + 1, vec2i(size) - 1);
    let t = at - vec2f(low);
    let layer = i32(step.maps.x);
    var sum = 0.0;
    var weight = 0.0;
    let corners = array<vec2i, 4>(low, vec2i(high.x, low.y), vec2i(low.x, high.y), high);
    let weights = array<f32, 4>(
        (1.0 - t.x) * (1.0 - t.y),
        t.x * (1.0 - t.y),
        (1.0 - t.x) * t.y,
        t.x * t.y,
    );
    for (var corner = 0; corner < 4; corner++) {
        let value = textureLoad(layered_maps, corners[corner], layer, 0)[channel];
        if value == value && weights[corner] > 0.0 {
            sum += value * weights[corner];
            weight += weights[corner];
        }
    }
    if weight > 0.0 {
        return sum / weight;
    }
    return bitcast<f32>(0x7fc00000u);
}

// The soft-knee highlight curve star cores are pulled toward.
fn star_core_curve(value: f32, knee: f32, end_slope: f32) -> f32 {
    if value <= knee {
        return value;
    }
    let width = 1.0 - knee;
    let t = min((value - knee) / width, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    return knee + width * ((t3 - 2.0 * t2 + t) + (-2.0 * t3 + 3.0 * t2) + end_slope * (t3 - t2));
}

// A guide input's value at `uv`, from its layer of the input tiles.
fn layered_guide(uv: vec2f, layer: f32, scale: f32) -> f32 {
    return max(textureSampleLevel(tile, linear_sampler, uv, i32(layer), 0.0).r, 0.0) * scale;
}

// Layer `index`'s layered stretch of `value` at picture position `doc` and
// tile position `uv`, or `value` as it is when the layer has none.
fn layered(value: f32, index: i32, doc: vec2f, uv: vec2f) -> f32 {
    let at = i32(globals.layers[index].more.y);
    if at < 0 {
        return value;
    }
    return layered_at(value, at, doc, uv);
}

// The layered stretch at place `at` of `globals.layered`, of `value` at
// picture position `doc` and tile position `uv`: a layer's, or that of an
// input a computed mask or a pixel math step reads.
fn layered_at(value: f32, at: i32, doc: vec2f, uv: vec2f) -> f32 {
    let step = globals.layered[at];
    // The luminance the stretch reads: a guide's, which the channel then
    // follows, or the sample's own.
    var luminance = value;
    if step.guides.x >= 0.0 {
        luminance = layered_guide(uv, step.guides.x, step.guides.y);
    }
    // A star's core stands above the fine blur of the luminance itself.
    let own = luminance;
    // In the sky a channel reads the mean of red, green and blue, so noise
    // there stays neutral, as `ResolvedLayered::channel_guide` gives it.
    if step.average.x >= 0.0 {
        let average = layered_guide(uv, step.average.x, step.average.y);
        if average == average && luminance == luminance {
            let sigmas = (average - step.curve.w) / max(step.detail.x, 1.0e-12);
            let share = smoothstep(0.0, 1.0, clamp((sigmas - step.average.z) / (step.average.w - step.average.z), 0.0, 1.0));
            luminance = average + share * (luminance - average);
        }
    }
    var read = luminance;
    // The core compression: the part above the background scaled by one
    // smooth gain from the base.
    if step.detail.w > 0.5 {
        let base = layered_map(step, doc, 0);
        if base == base {
            let over = (base - step.core.x) / step.core.w;
            var soft = step.core.w * over;
            if over <= 20.0 {
                soft = step.core.w * log(1.0 + exp(over));
            }
            let gain = exp(-step.core.y * soft);
            read = step.curve.w + (luminance - step.curve.w) * gain;
        }
    }
    // Core compression alone (floor.z of 1) leaves the stretch to the row
    // after it. A plain curve of the luminance (2) is read from its row,
    // which covers the luminance up to guides.y. A layered stretch goes on
    // with its own curve.
    var out = read;
    if step.floor.z > 1.5 {
        out = table_value(luminance / step.guides.y, step.floor.w);
    } else if step.floor.z < 0.5 {
    out = layered_curve(read, step);
    // Contrast recovery: the detail around the large-scale layer keeps more
    // of the background's slope.
    if step.maps.y > 0.5 && step.detail.y > 0.0 {
        let large = layered_map(step, doc, 1);
        if large == large {
            let level = min(large, read);
            let gain = min(pow(step.detail.z / anchor_slope(level, step.curve), step.detail.y / 2.0), 4.0);
            let base = layered_curve(large, step);
            out = base + (out - base) * gain;
        }
    }
    // Star cores, against the luminance's fine blur.
    if step.cores.x > 0.0 && step.guides.z >= 0.0 {
        let fine = layered_guide(uv, step.guides.z, step.guides.w);
        let noise = max(step.detail.x, 1.0e-6);
        let mask = smoothstep(0.0, 1.0, clamp((own - fine - 3.0 * noise) / (12.0 * noise), 0.0, 1.0));
        out += step.cores.x * mask * (star_core_curve(out, step.cores.w, step.cores.y) - out);
    }
    // The sky floor goes to black, and the range above it fills to the
    // peak again, as `ResolvedLayered::sky_floor` does.
    if step.floor.x > 0.0 && step.turn.w > step.floor.x {
        out = max(out - step.floor.x, 0.0) * step.turn.w / (step.turn.w - step.floor.x);
    }
    }
    // A channel that follows a luminance: its own value less the black,
    // scaled as the luminance was.
    if step.guides.x >= 0.0 {
        let black = step.cores.z;
        let base = max((luminance - black) / (1.0 - black), 0.0);
        if base > 1.0e-6 {
            // No less than one noise sigma, as `colour_floor` gives it.
            let floor = step.detail.x / (1.0 - black);
            let own = max((value - black) / (1.0 - black), 0.0);
            out = max(1.0 + (own - base) / max(base, floor), 0.0) * out;
        }
    }
    let peak = step.turn.w;
    out = clamp(out, 0.0, peak);
    // A stretch after the layered one, tabulated over 0 to the peak.
    if step.floor.y >= 0.0 && peak > 0.0 {
        let size = vec2f(textureDimensions(stretch_table));
        let at = vec2f(
            (clamp(out / peak, 0.0, 1.0) * (size.x - 1.0) + 0.5) / size.x,
            (step.floor.y + 0.5) / size.y,
        );
        out = textureSampleLevel(stretch_table, linear_sampler, at, 0.0).r;
    }
    return out;
}

// A layer's stretch of a band's sample. The stretch itself is resolved by
// the host and arrives as a table; nothing here knows its form.
fn stretched(sample: f32, row: f32) -> f32 {
    let size = vec2f(textureDimensions(stretch_table));
    let at = vec2f(
        (sqrt(clamp(sample, 0.0, 1.0)) * (size.x - 1.0) + 0.5) / size.x,
        (row + 0.5) / size.y,
    );
    return textureSampleLevel(stretch_table, linear_sampler, at, 0.0).r;
}

// How a layer's color combines with what is beneath it, before opacity.
// The modes are in the order of the document's `BlendMode`.
fn blend(mode: f32, below: vec3f, layer: vec3f) -> vec3f {
    if mode < 0.5 {
        return layer;
    } else if mode < 1.5 {
        // Screen over the range 0 to the picture's peak, as the CPU's
        // `screen`: values above SDR white keep their order.
        let peak = max(globals.luma.w, 1.0);
        let a = clamp(below, vec3f(0.0), vec3f(peak));
        let b = clamp(layer, vec3f(0.0), vec3f(peak));
        return peak - (peak - a) * (peak - b) / peak;
    } else if mode < 2.5 {
        return below + layer;
    } else if mode < 3.5 {
        return below * layer;
    } else if mode < 4.5 {
        return max(below, layer);
    } else if mode < 5.5 {
        return min(below, layer);
    } else if mode < 6.5 {
        // Luminance: the layer's brightness with the color beneath it.
        let weights = globals.luma.xyz;
        return max(below + dot(layer, weights) - dot(below, weights), vec3f(0.0));
    } else if mode < 7.5 {
        return soft_light(below, layer);
    }
    return overlay(below, layer);
}

// Soft light by the W3C compositing formula, as the CPU's `soft_light`: a
// layer of 0.5 changes nothing, and a value at or above SDR white is kept.
//
// This and the two functions after it work on the three channels at once
// and choose with `select`, with no branch and no early return. Direct3D's
// FXC compiler copies a function into every place that calls it; with a
// branching copy for each channel of each call, it compiled a shader that
// drew every picture wrongly.
fn soft_light(below_in: vec3f, layer_in: vec3f) -> vec3f {
    let below = max(below_in, vec3f(0.0));
    let layer = clamp(layer_in, vec3f(0.0), vec3f(1.0));
    let darker = below - (1.0 - 2.0 * layer) * below * (1.0 - below);
    let lifted = select(
        sqrt(below),
        ((16.0 * below - 12.0) * below + 4.0) * below,
        below <= vec3f(0.25),
    );
    let lighter = below + (2.0 * layer - 1.0) * (lifted - below);
    let shaped = select(lighter, darker, layer <= vec3f(0.5));
    return select(shaped, below_in, below_in >= vec3f(1.0));
}

// Overlay, as the CPU's `overlay`: multiply under mid gray and screen above
// it. A value at or above SDR white is kept.
fn overlay(below_in: vec3f, layer_in: vec3f) -> vec3f {
    let below = max(below_in, vec3f(0.0));
    let layer = clamp(layer_in, vec3f(0.0), vec3f(1.0));
    let shaped = select(
        1.0 - 2.0 * (1.0 - below) * (1.0 - layer),
        2.0 * below * layer,
        below <= vec3f(0.5),
    );
    return select(shaped, below_in, below_in >= vec3f(1.0));
}

// A color with the black point raised to `black`, as the CPU's
// `black_point`. A value at or above SDR white is kept.
fn black_point(color: vec3f, black: f32) -> vec3f {
    let raised = max((color - black) / (1.0 - black), vec3f(0.0));
    return select(raised, color, color >= vec3f(1.0));
}

// What an adjustment layer makes of the color beneath it.
fn adjusted(color: vec3f, adjust: vec4f) -> vec3f {
    if adjust.x < 1.5 {
        return color * exp2(adjust.y);
    } else if adjust.x < 2.5 {
        return vec3f(
            contrast_curve(color.r, adjust.y),
            contrast_curve(color.g, adjust.y),
            contrast_curve(color.b, adjust.y),
        );
    }
    if adjust.x < 3.5 {
        let luminance = dot(color, globals.luma.xyz);
        return max(mix(vec3f(luminance), color, adjust.y), vec3f(0.0));
    }
    if adjust.x < 4.5 {
        // Green reduction: green toward the brighter of red and blue.
        let excess = max(color.g - max(color.r, color.b), 0.0);
        return vec3f(color.r, color.g - adjust.y * excess, color.b);
    }
    return black_point(color, adjust.y);
}

// A band's sample in a tile, blended with its second band. A texel below 0
// is a band with no sample, and reads as 0.
fn band_sample(uv: vec2f, band: f32, second: f32, amount: f32) -> f32 {
    var sample = max(textureSampleLevel(tile, linear_sampler, uv, i32(band), 0.0).r, 0.0);
    if second >= 0.0 {
        let other = max(textureSampleLevel(tile, linear_sampler, uv, i32(second), 0.0).r, 0.0);
        sample = mix(sample, other, amount);
    }
    return sample;
}

// Whether `band` has a sample at a place in a tile, as 1 or 0: a texel below
// 0 is a place with no sample. A band of -1 is no band, and counts as
// having one.
//
// This chooses with `select`, with no branch and no early return, and
// `layer_cover` reads a layer's eight bands behind one test. Direct3D's FXC
// compiler copies a function into every place that calls it; with a
// branching copy for each band, it compiled a shader that drew every
// picture wrongly.
fn band_has(uv: vec2f, band: f32) -> f32 {
    let texel = textureSampleLevel(tile, linear_sampler, uv, i32(max(band, 0.0)), 0.0).r;
    return select(select(1.0, 0.0, texel < 0.0), 1.0, band < 0.0);
}

// Whether every one of four bands has a sample at a place in a tile, as 1
// or 0.
fn bands_have(uv: vec2f, bands: vec4f) -> f32 {
    return band_has(uv, bands.x) * band_has(uv, bands.y)
        * band_has(uv, bands.z) * band_has(uv, bands.w);
}

// `list` with `value` at `place`, for a place from 0 to 3; any other place
// leaves the list as it is. A list is filled this way in a loop, with no
// write at a computed place: Direct3D's FXC compiler unrolls a loop that has
// one, and then holds a copy of the loop's work for each time around.
fn placed(list: vec4f, place: i32, value: f32) -> vec4f {
    return select(list, vec4f(value), vec4<bool>(place == 0, place == 1, place == 2, place == 3));
}

// What a computed slot reads at a place in a tile.
struct Reads {
    // The first four reads, an unused read as 0.
    low: vec4f,
    // The last four.
    high: vec4f,
    // The product of the reads in use, 1 with none.
    product: f32,
}

// The eight reads of the computed slot `slot` at a place in a tile: each
// band stretched, by its row and then by its layered stretch when it has
// one. One loop reads them all, so the shader holds the layered stretch
// once for each place that reads a slot. FXC copies a function into every
// place that calls it, and eight copies here made a shader it could not
// compile correctly.
fn computed_reads(slot: i32, uv: vec2f, doc: vec2f) -> Reads {
    var low = vec4f(0.0);
    var high = vec4f(0.0);
    var product = 1.0;
    for (var read = 0; read < 8; read++) {
        let source = globals.computed[slot].reads[read];
        if source.x < 0.0 {
            continue;
        }
        // w holds the row of the band's stretch and, in the 256s, one more
        // than the place of its layered stretch, which the row stops
        // before.
        let code = i32(source.w);
        var value = stretched(band_sample(uv, source.x, source.y, source.z), f32(code % 256));
        let at = code / 256 - 1;
        if at >= 0 {
            value = layered_at(value, at, doc, uv);
        }
        product *= value;
        low = placed(low, read, value);
        high = placed(high, read - 4, value);
    }
    return Reads(low, high, product);
}

// A computed mask as its bands give it at a place in a tile: its pixel
// math, or the product of their stretched samples, shaped; then raised to
// the mask's reach.
fn computed_shape(index: i32, uv: vec2f, doc: vec2f) -> f32 {
    let mask = globals.computed[index];
    let reads = computed_reads(index, uv, doc);
    if mask.program.y > 0.5 {
        // A mask has no picture beneath: those inputs are 0.
        let inputs = array<f32, 12>(
            reads.low.x, reads.low.y, reads.low.z, reads.low.w,
            reads.high.x, reads.high.y, reads.high.z, reads.high.w,
            0.0, 0.0, 0.0, 0.0,
        );
        var value = run_program(i32(mask.program.x), i32(mask.program.y), i32(mask.program.z), inputs);
        // A value that is not a number is 0, as on the CPU.
        if !(value >= 0.0) {
            value = 0.0;
        }
        return pow(min(value, 1.0), mask.shape.z);
    }
    var product = reads.product;
    product = clamp(product, 0.0, 1.0);
    if mask.shape.x > 0.5 {
        product = pow(product, 1.0 - product);
    }
    return pow(product, mask.shape.z);
}

// The centres of the first and the last pixels of the smoothed masks that
// a draw fills, for masks smoothed at one pixel to `scale` drawn pixels.
fn smoothed_low(scale: f32) -> vec2f {
    return ceil(globals.viewport.xy / scale) + 0.5;
}

fn smoothed_high(scale: f32) -> vec2f {
    return floor((globals.viewport.xy + globals.viewport.zw) / scale) - 0.5;
}

// A computed mask as a layer uses it: smoothed when it asks for that, so
// the bands' noise does not become speckle, then touched up by strokes that
// set it to 1 or to 0, then inverted or not.
fn computed_mask(index: i32, uv: vec2f, pixel: vec2i) -> f32 {
    let mask = globals.computed[index];
    var value = 0.0;
    if mask.touch.z > 0.0 || mask.shape.w != 0.0 {
        let scale = mask.touch.w;
        if scale > 1.5 {
            // Smoothed at a part of the drawn size: read between the
            // mask's pixels, and never past those the draw filled.
            let size = vec2f(textureDimensions(smoothed_masks).xy);
            let at = clamp((vec2f(pixel) + 0.5) / scale, smoothed_low(scale), smoothed_high(scale));
            value = textureSampleLevel(smoothed_masks, linear_sampler, at / size, index, 0.0).r;
        } else {
            value = textureLoad(smoothed_masks, pixel, index, 0).r;
        }
    } else {
        value = computed_shape(index, uv, doc_of(pixel));
    }
    if mask.touch.x >= 0.0 {
        value = max(value, textureLoad(layer_masks, pixel, i32(mask.touch.x), 0).r);
    }
    if mask.touch.y >= 0.0 {
        value *= 1.0 - textureLoad(layer_masks, pixel, i32(mask.touch.y), 0).r;
    }
    if mask.shape.y > 0.5 {
        value = 1.0 - value;
    }
    return value;
}

struct EveryMask {
    @location(0) first: vec4f,
    @location(1) second: vec4f,
    @location(2) third: vec4f,
    @location(3) fourth: vec4f,
    @location(4) fifth: vec4f,
    @location(5) sixth: vec4f,
    @location(6) seventh: vec4f,
    @location(7) eighth: vec4f,
}

fn every_mask(values: array<f32, 8>) -> EveryMask {
    var out: EveryMask;
    out.first = vec4f(values[0]);
    out.second = vec4f(values[1]);
    out.third = vec4f(values[2]);
    out.fourth = vec4f(values[3]);
    out.fifth = vec4f(values[4]);
    out.sixth = vec4f(values[5]);
    out.seventh = vec4f(values[6]);
    out.eighth = vec4f(values[7]);
    return out;
}

// The computed masks that are grown or smoothed, one per target, before
// those passes.
@fragment
fn computed_fragment(in: TileVertex) -> EveryMask {
    // Each mask goes to its place with no write at a computed place: see
    // `placed`.
    var low = vec4f(0.0);
    var high = vec4f(0.0);
    for (var index = 0; index < 8; index++) {
        if globals.computed[index].touch.z > 0.0 || globals.computed[index].shape.w != 0.0 {
            let value = computed_shape(index, in.uv, in.doc);
            low = placed(low, index, value);
            high = placed(high, index - 4, value);
        }
    }
    return every_mask(array<f32, 8>(low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w));
}

// One triangle over the whole target.
@vertex
fn whole_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

// One direction of a Gaussian blur of each smoothed mask. A blur reads the
// masks through the tile binding. Thirty-three samples cover three standard
// deviations to each side; a wide blur spaces them further apart. A sample
// past the pixels the draw filled reads the pixel at their edge.
fn blurred(position: vec2f, direction: vec2f) -> EveryMask {
    let size = vec2f(textureDimensions(tile).xy);
    var values = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var index = 0; index < 8; index++) {
        let scale = max(globals.computed[index].touch.w, 1.0);
        // In the masks' own pixels.
        let sigma = globals.computed[index].touch.z / scale;
        let low = smoothed_low(scale);
        let high = smoothed_high(scale);
        if sigma <= 0.0 {
            // A mask that is grown and not smoothed passes through.
            values[index] = textureSampleLevel(tile, linear_sampler, clamp(position, low, high) / size, index, 0.0).r;
            continue;
        }
        let spacing = sigma * 3.0 / 16.0;
        var sum = 0.0;
        var weights = 0.0;
        for (var tap = -16; tap <= 16; tap++) {
            let offset = f32(tap) * spacing;
            let weight = exp(-offset * offset / (2.0 * sigma * sigma));
            let at = clamp(position + direction * offset, low, high) / size;
            sum += weight * textureSampleLevel(tile, linear_sampler, at, index, 0.0).r;
            weights += weight;
        }
        values[index] = sum / weights;
    }
    return every_mask(values);
}

// One pass of growing or shrinking each mask that asks for it, as
// `grow::grown` in Rust: along the line of `step`, a mask that grows takes
// the greatest value within its reach and one that shrinks the least. The
// reach is in the masks' own pixels. A pass reads whole steps and, at each
// end, a value between two steps; past sixteen steps to a side the steps
// are spaced further apart. A sample past the pixels the draw filled reads
// the pixel at their edge. A mask that is not grown passes through.
fn grown(position: vec2f, step: vec2f) -> EveryMask {
    let size = vec2f(textureDimensions(tile).xy);
    var values = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var index = 0; index < 8; index++) {
        let scale = max(globals.computed[index].touch.w, 1.0);
        let radius = globals.computed[index].shape.w / scale;
        let low = smoothed_low(scale);
        let high = smoothed_high(scale);
        var value = textureSampleLevel(tile, linear_sampler, clamp(position, low, high) / size, index, 0.0).r;
        if radius != 0.0 {
            // 1 for a mask that grows, -1 for one that shrinks: the least
            // of two values is the greatest of them with their signs
            // turned.
            let way = sign(radius);
            // `grow::PASS_SHARE`; a diagonal step is the square root of 2
            // pixels long.
            var reach = abs(radius) * 0.9604 / (1.0 + sqrt(2.0));
            if step.x != 0.0 && step.y != 0.0 {
                reach /= sqrt(2.0);
            }
            let spacing = max(1.0, reach / 16.0);
            let steps = reach / spacing;
            let whole = floor(steps);
            let part = steps - whole;
            value *= way;
            for (var tap = 1; tap <= 16; tap++) {
                if f32(tap) <= whole {
                    let offset = step * f32(tap) * spacing;
                    let ahead = clamp(position + offset, low, high) / size;
                    let behind = clamp(position - offset, low, high) / size;
                    value = max(value, way * textureSampleLevel(tile, linear_sampler, ahead, index, 0.0).r);
                    value = max(value, way * textureSampleLevel(tile, linear_sampler, behind, index, 0.0).r);
                }
            }
            if part > 0.0 {
                for (var side = -1; side <= 1; side += 2) {
                    let near = clamp(position + step * f32(side) * whole * spacing, low, high) / size;
                    let far = clamp(position + step * f32(side) * (whole + 1.0) * spacing, low, high) / size;
                    let between = mix(
                        textureSampleLevel(tile, linear_sampler, near, index, 0.0).r,
                        textureSampleLevel(tile, linear_sampler, far, index, 0.0).r,
                        part,
                    );
                    value = max(value, way * between);
                }
            }
            value *= way;
        }
        values[index] = value;
    }
    return every_mask(values);
}

// The four passes, in the order of `grow::PASSES`.
@fragment
fn grow_across_fragment(@builtin(position) position: vec4f) -> EveryMask {
    return grown(position.xy, vec2f(1.0, 0.0));
}

@fragment
fn grow_down_fragment(@builtin(position) position: vec4f) -> EveryMask {
    return grown(position.xy, vec2f(0.0, 1.0));
}

@fragment
fn grow_falling_fragment(@builtin(position) position: vec4f) -> EveryMask {
    return grown(position.xy, vec2f(1.0, 1.0));
}

@fragment
fn grow_rising_fragment(@builtin(position) position: vec4f) -> EveryMask {
    return grown(position.xy, vec2f(1.0, -1.0));
}

@fragment
fn blur_across_fragment(@builtin(position) position: vec4f) -> EveryMask {
    return blurred(position.xy, vec2f(1.0, 0.0));
}

@fragment
fn blur_down_fragment(@builtin(position) position: vec4f) -> EveryMask {
    return blurred(position.xy, vec2f(0.0, 1.0));
}

struct HealedLayers {
    @location(0) first: vec4f,
    @location(1) second: vec4f,
    @location(2) third: vec4f,
    @location(3) fourth: vec4f,
}

// The samples of each layer that has heals of its own, one per target.
@fragment
fn healed_fragment(in: TileVertex) -> HealedLayers {
    var samples = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    for (var place = 0; place < 4; place++) {
        let healed = globals.healed[place];
        if healed.x >= 0.0 {
            samples[place] = band_sample(in.uv, healed.x, healed.y, healed.z);
        }
    }
    var out: HealedLayers;
    out.first = vec4f(samples[0]);
    out.second = vec4f(samples[1]);
    out.third = vec4f(samples[2]);
    out.fourth = vec4f(samples[3]);
    return out;
}

// A healed layer's sample at a surface pixel, with the heals of its band
// applied. A heal copies the sample as it was before any heal.
fn healed_sample(index: i32, place: i32, pixel: vec2i) -> f32 {
    let size = vec2i(globals.screen.xy);
    var sample = textureLoad(healed_layers, pixel, place, 0).r;
    let count = i32(globals.counts.z);
    for (var at = 0; at < count; at++) {
        let heal = globals.heals[at];
        if i32(heal.what.x) != index || heal.what.y > 0.5 {
            continue;
        }
        let source = pixel + vec2i(heal.offset.xy);
        if all(source >= vec2i(0)) && all(source < size) {
            let copy = textureLoad(healed_layers, source, place, 0).r + heal.what.w
                + matched_at(heal.matched, heal.matched_rows, doc_of(pixel), 0.0, 1.0);
            sample = mix(sample, copy, textureLoad(layer_masks, pixel, i32(heal.what.z), 0).r);
        }
    }
    return sample;
}

// A healed layer's stretched value at a surface pixel, with the heals of
// the layer applied. A heal copies the value as it was before those heals.
// A layer's own contrast curve, when it has one; with none, the value as it
// is, as the CPU render leaves it.
fn layer_curve(value: f32, amount: f32) -> f32 {
    if amount == 0.0 {
        return value;
    }
    return contrast_curve(value, amount);
}

// A waiting layer blended over `color`. An added band layer is one fused
// multiply-add per channel, as the CPU render adds it.
fn flush(color: vec3f, own: vec3f, cover: f32, mode: f32, band: bool, tint: vec3f, value: f32) -> vec3f {
    if band && mode > 1.5 && mode < 2.5 && cover > 0.0 {
        if cover >= 1.0 {
            return fma(tint, vec3f(value), color);
        }
        return fma(tint * value, vec3f(cover), color);
    }
    if cover >= 1.0 {
        return blend(mode, color, own);
    }
    if cover <= 0.0 {
        return color;
    }
    return mix(color, blend(mode, color, own), cover);
}

// LRGB: a new luminance for `color`, its chromaticity kept. `replace`
// weighs the input's value against the color's own luminance by `cover`;
// otherwise the target is the input plus R + G + B, or that sum alone.
fn luminance_target(color: vec3f, value: f32, has: bool, replace: bool, cover: f32) -> vec3f {
    let own = dot(color, globals.luma.xyz);
    var wanted = own;
    if replace {
        if has {
            wanted = fma(1.0 - cover, own, cover * value);
        }
    } else if has {
        wanted = value + color.r + color.g + color.b;
    } else {
        wanted = color.r + color.g + color.b;
    }
    var scaled = vec3f(wanted);
    if own > 1.0e-8 {
        scaled = color * (wanted / own);
    }
    if replace || cover >= 1.0 {
        return scaled;
    }
    return mix(color, scaled, cover);
}

fn healed_value(index: i32, pixel: vec2i, doc: vec2f, uv: vec2f) -> f32 {
    let layer = globals.layers[index];
    let place = i32(layer.stretch.y);
    let size = vec2i(globals.screen.xy);
    var value = layer_curve(
        layered(stretched(healed_sample(index, place, pixel), layer.stretch.x), index, doc, uv),
        layer.stretch.w,
    );
    let count = i32(globals.counts.z);
    for (var at = 0; at < count; at++) {
        let heal = globals.heals[at];
        if i32(heal.what.x) != index || heal.what.y < 0.5 {
            continue;
        }
        let source = pixel + vec2i(heal.offset.xy);
        if all(source >= vec2i(0)) && all(source < size) {
            // The maps are smooth, so the copy reads them where it lands.
            let copy = layer_curve(
                layered(stretched(healed_sample(index, place, source), layer.stretch.x), index, doc, uv),
                layer.stretch.w,
            ) + heal.what.w
                + matched_at(heal.matched, heal.matched_rows, doc_of(pixel), 0.0, 1.0);
            value = mix(value, copy, textureLoad(layer_masks, pixel, i32(heal.what.z), 0).r);
        }
    }
    return value;
}

// How much of layer `index` applies at a pixel: its opacity, within its
// mask, the mask of the layer it is clipped to, and its computed mask. None
// of it where a band the layer needs has no sample.
fn layer_cover(index: i32, uv: vec2f, pixel: vec2i) -> f32 {
    let layer = globals.layers[index];
    var cover = layer.color.a;
    // The bands a layer needs fill these places from the first, so a layer
    // whose first place is -1 needs none.
    if layer.needs.x >= 0.0 {
        cover *= bands_have(uv, layer.needs) * bands_have(uv, layer.needs_more);
    }
    if layer.adjust.z >= 0.0 {
        cover *= textureLoad(layer_masks, pixel, i32(layer.adjust.z), 0).r;
    }
    if layer.stretch.z >= 0.0 {
        cover *= textureLoad(layer_masks, pixel, i32(layer.stretch.z), 0).r;
    }
    if layer.more.x >= 0.0 {
        cover *= computed_mask(i32(layer.more.x), uv, pixel);
    }
    return cover;
}

// The layers of one stage blended. `globals.outputs.x` says what the pass
// writes: 0 the picture so far, 1 to 5 what is beneath the group at that
// depth, 6 the cover of the step that ends the stage. Groups nest five
// deep, `MAX_GROUP_DEPTH`.
@fragment
fn tile_fragment(in: TileVertex) -> @location(0) vec4f {
    let pixel = vec2i(in.position.xy);
    let output = i32(globals.outputs.x);
    if output == 6 {
        return vec4f(layer_cover(i32(globals.stage.y), in.uv, pixel), 0.0, 0.0, 1.0);
    }
    // The layers blended so far: from black, or from what a step in the
    // stack made of the layers beneath this stage.
    var color = vec3f(0.0);
    // The picture beneath each group the layers are in, outermost first,
    // kept while the group's members blend on their own.
    var beneath = array<vec3f, 5>(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
    var depth = 0;
    // Groups nested past the deepest kept, whose members blend into the
    // group around them.
    var flattened = 0;
    if globals.stage.z > 0.5 {
        color = textureLoad(staged, pixel, 0).rgb;
        depth = i32(globals.outputs.y);
        flattened = i32(globals.outputs.z);
        // Every level is visited and each is written by its own number,
        // for Direct3D's FXC compiler: see `run_program` in the globals.
        for (var level = 0; level < 5; level++) {
            if level < depth {
                beneath[level] = textureLoad(staged_beneath, pixel, level, 0).rgb;
            }
        }
    }
    // The last band layer or group, which waits to be blended until its own
    // adjustments have been applied to it.
    var waiting = false;
    var own = vec3f(0.0);
    // The waiting layer's tint and value, when it shows a band.
    var own_band = false;
    var own_tint = vec3f(0.0);
    var own_value = 0.0;
    var own_cover = 0.0;
    var own_mode = 0.0;
    let end = min(i32(globals.counts.x), i32(globals.stage.y));
    for (var index = i32(globals.stage.x); index < end; index++) {
        let layer = globals.layers[index];
        let cover = layer_cover(index, in.uv, pixel);
        let kind = layer.adjust.x;
        if kind > 14.5 {
            // A step of the Finish stage here in the stack, on what is
            // beneath it: its entry in the Finish steps is adjust.y.
            if waiting {
                color = flush(color, own, own_cover, own_mode, own_band, own_tint, own_value);
                waiting = false;
            }
            let step = globals.finish[i32(layer.adjust.y)];
            let ranged = cover * layer_range(index, dot(color, globals.luma.xyz));
            // Pixel math that reads inputs takes them from the computed
            // slot that holds its reads.
            var reads = array<f32, 8>();
            if step.kind.x > 12.5 && step.kind.x < 13.5 && step.heal.x >= 0.0 {
                let read = computed_reads(i32(step.heal.x), in.uv, in.doc);
                reads = array<f32, 8>(
                    read.low.x, read.low.y, read.low.z, read.low.w,
                    read.high.x, read.high.y, read.high.z, read.high.w,
                );
            }
            color = mix(color, step_with(color, step, reads), ranged);
            continue;
        }
        if kind > 0.5 && kind < 9.5 && layer.adjust.w > 0.5 {
            // An adjustment of the waiting layer or group alone.
            if waiting {
                let ranged = cover * layer_range(index, dot(own, globals.luma.xyz));
                own = mix(own, adjusted(own, layer.adjust), ranged);
                own_band = false;
            }
            continue;
        }
        if waiting {
            color = flush(color, own, own_cover, own_mode, own_band, own_tint, own_value);
            waiting = false;
        }
        if kind > 12.5 {
            // A luminance layer: 13 replaces, 14 is super-luminance.
            let has = layer.select.x >= 0.0;
            var value = 0.0;
            if has {
                value = stretched(
                    band_sample(in.uv, layer.select.x, layer.select.z, layer.select.w),
                    layer.stretch.x,
                );
            }
            var ranged = cover;
            if has {
                ranged *= layer_range(index, value);
            }
            color = luminance_target(color, value, has, kind < 13.5, ranged);
            continue;
        }
        if kind > 11.5 {
            // A layer of its color everywhere.
            own = layer.color.rgb;
            own_band = false;
            own_cover = cover;
            own_mode = layer.select.y;
            waiting = true;
            continue;
        }
        if kind > 10.5 {
            // The end of a group: its members' blend is one layer now. The
            // end of a flattened group, or of none, does nothing.
            if flattened > 0 {
                flattened -= 1;
            } else if depth > 0 {
                own = color;
                own_band = false;
                own_cover = cover * layer_range(index, dot(color, globals.luma.xyz));
                own_mode = layer.select.y;
                waiting = true;
                depth -= 1;
                color = beneath[depth];
            }
            continue;
        }
        if kind > 9.5 {
            // The start of a group: its members blend from nothing.
            if depth == 5 {
                flattened += 1;
            } else {
                // Each level is written by its own number, for
                // Direct3D's FXC compiler: see `run_program` in the globals.
                switch depth {
                    case 0 { beneath[0] = color; }
                    case 1 { beneath[1] = color; }
                    case 2 { beneath[2] = color; }
                    case 3 { beneath[3] = color; }
                    default { beneath[4] = color; }
                }
                depth += 1;
                color = vec3f(0.0);
            }
            continue;
        }
        if kind > 0.5 {
            let ranged = cover * layer_range(index, dot(color, globals.luma.xyz));
            color = mix(color, adjusted(color, layer.adjust), ranged);
            continue;
        }
        var value = 0.0;
        if layer.stretch.y >= 0.0 {
            value = healed_value(index, pixel, in.doc, in.uv);
        } else {
            let sample = band_sample(in.uv, layer.select.x, layer.select.z, layer.select.w);
            value = layer_curve(layered(stretched(sample, layer.stretch.x), index, in.doc, in.uv), layer.stretch.w);
        }
        own = layer.color.rgb * value;
        own_band = true;
        own_tint = layer.color.rgb;
        own_value = value;
        own_cover = cover * layer_range(index, value);
        own_mode = layer.select.y;
        waiting = true;
    }
    if waiting {
        color = flush(color, own, own_cover, own_mode, own_band, own_tint, own_value);
    }
    if output > 0 {
        return vec4f(beneath[min(output - 1, 4)], 1.0);
    }
    return vec4f(color, 1.0);
}

struct StrokeVertex {
    @builtin(position) position: vec4f,
    @location(0) doc: vec2f,
    @location(1) @interpolate(flat) ends: vec4f,
    @location(2) @interpolate(flat) brush: vec4f,
    @location(3) @interpolate(flat) shape: vec4f,
}

// One part of a painted mask. A brush segment is drawn as a quad around a
// capsule; a gradient (shape.x of 1 or 2) covers the whole area drawn.
@vertex
fn stroke_vertex(
    @builtin(vertex_index) index: u32,
    @location(0) ends: vec4f,
    @location(1) brush: vec4f,
    @location(2) shape: vec4f,
) -> StrokeVertex {
    let corner = vec2f(f32(index & 1u), f32((index >> 1u) & 1u)) * 2.0 - 1.0;
    var out: StrokeVertex;
    out.ends = ends;
    out.brush = brush;
    out.shape = shape;
    if shape.x > 0.5 {
        out.position = vec4f(corner, 0.0, 1.0);
        out.doc = (corner - globals.view.zw) / globals.view.xy;
        return out;
    }
    let delta = ends.zw - ends.xy;
    let length = length(delta);
    var along = vec2f(1.0, 0.0);
    if length > 0.0001 {
        along = delta / length;
    }
    let across = vec2f(-along.y, along.x);
    let radius = brush.x;
    let doc = mix(ends.xy, ends.zw, corner.x * 0.5 + 0.5)
        + along * corner.x * radius
        + across * corner.y * radius;
    out.position = vec4f(doc * globals.view.xy + globals.view.zw, 0.0, 1.0);
    out.doc = doc;
    return out;
}

// A gradient's coverage at the share `along` of the way between its edges:
// in proportion, or with easing 1 the S of a stroke's soft edge. As
// `GradientEasing::ease` in Rust.
fn gradient_ease(along: f32, easing: f32) -> f32 {
    let held = clamp(along, 0.0, 1.0);
    if easing > 0.5 {
        return held * held * (3.0 - 2.0 * held);
    }
    return held;
}

// How much of a pixel a part of a mask covers: a brush segment, a linear
// gradient or a radial one, as `MaskPart::coverage` in Rust.
fn stroke_coverage(in: StrokeVertex) -> f32 {
    if in.shape.x > 1.5 {
        // A radial gradient: ends.xy its center, ends.zw its radii, brush.x
        // its rotation, brush.y where its inner edge is.
        let offset = in.doc - in.ends.xy;
        let first = vec2f(cos(in.brush.x), sin(in.brush.x));
        let place = vec2f(
            dot(offset, first) / max(in.ends.z, 1.0e-3),
            dot(offset, vec2f(-first.y, first.x)) / max(in.ends.w, 1.0e-3),
        );
        let inner = in.brush.y;
        let outside = gradient_ease((length(place) - inner) / max(1.0 - inner, 1.0e-6), in.shape.y);
        if in.shape.z > 0.5 {
            return outside;
        }
        return 1.0 - outside;
    }
    if in.shape.x > 0.5 {
        // A linear gradient from ends.xy to ends.zw.
        let delta = in.ends.zw - in.ends.xy;
        let along = dot(in.doc - in.ends.xy, delta) / max(dot(delta, delta), 1.0e-6);
        return gradient_ease(along, in.shape.y);
    }
    let delta = in.ends.zw - in.ends.xy;
    let along = clamp(
        dot(in.doc - in.ends.xy, delta) / max(dot(delta, delta), 0.0001),
        0.0,
        1.0,
    );
    let distance = distance(in.doc, in.ends.xy + delta * along);
    let radius = in.brush.x;
    return 1.0 - smoothstep(radius * in.brush.y, radius, distance);
}

// A part that moves the mask toward its value by its coverage.
@fragment
fn stroke_fragment(in: StrokeVertex) -> @location(0) vec4f {
    // brush.z is 1 to add to the mask and 0 to subtract from it.
    return vec4f(in.brush.z, 0.0, 0.0, stroke_coverage(in));
}

// A segment that raises the mask to its value: the target keeps the larger.
@fragment
fn stroke_raise_fragment(in: StrokeVertex) -> @location(0) vec4f {
    return vec4f(in.brush.z * stroke_coverage(in), 0.0, 0.0, 1.0);
}

// A segment that lowers the mask to its value: the target keeps the smaller.
@fragment
fn stroke_lower_fragment(in: StrokeVertex) -> @location(0) vec4f {
    return vec4f(1.0 - (1.0 - in.brush.z) * stroke_coverage(in), 0.0, 0.0, 1.0);
}
