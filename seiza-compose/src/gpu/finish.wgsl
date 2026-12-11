// The Finish stage: steps applied to the combined image in order, each
// limited by its own mask, then the stroke overlay. The result stays in the
// picture's working space; a host applies its display transform after it.

@group(1) @binding(0) var combined: texture_2d<f32>;
@group(1) @binding(1) var masks: texture_2d_array<f32>;
// The cover of a step in the stack that reads neighbors, as the layers pass
// works it out: its opacity, its masks, its clip and its computed mask.
@group(1) @binding(2) var step_cover: texture_2d<f32>;

// The local passes. A window pass reads `local_source`. A later step's
// measurements and the Finish pass read what they measured, one layer per
// local Tone step: per pixel, the luminance and darkest channel of the
// picture as the steps before that step leave it, and the means over the
// local and detail windows.
@group(2) @binding(0) var local_source: texture_2d<f32>;
@group(2) @binding(1) var local_measured: texture_2d_array<f32>;
@group(2) @binding(2) var local_means: texture_2d_array<f32>;
@group(2) @binding(3) var detail_means: texture_2d_array<f32>;

@vertex
fn finish_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

// The picture's pixels the draw fills, first and last: a window reads no
// pixel outside them.
fn area_low() -> vec2i {
    return vec2i(globals.area.xy);
}

fn area_high() -> vec2i {
    return vec2i(globals.area.xy) + vec2i(globals.area.zw) - vec2i(1);
}

// Where means worked out at one pixel to `scale` drawn pixels are read
// for a drawn pixel: the two pixels of the means it lies between, each
// way, never past those the draw filled, and how far it is from the first
// to the second.
struct Between {
    a: vec2i,
    b: vec2i,
    part: vec2f,
}

fn between(pixel: vec2i, scale: i32) -> Between {
    let low = area_low() / scale;
    let high = area_high() / scale;
    let at = (vec2f(pixel) + 0.5) / f32(scale) - 0.5;
    let first = vec2i(floor(at));
    return Between(clamp(first, low, high), clamp(first + vec2i(1), low, high), at - vec2f(first));
}

// The means over the first window of the local step of `layer`, at a
// pixel: a Tone step's local window, a multiscale step's wide one. Means
// worked out at a part of the drawn size are read between their pixels.
fn wide_means(pixel: vec2i, layer: i32) -> vec4f {
    let scale = i32(globals.local_scales[layer].x);
    if scale <= 1 {
        return textureLoad(local_means, pixel, layer, 0);
    }
    let at = between(pixel, scale);
    return mix(
        mix(
            textureLoad(local_means, at.a, layer, 0),
            textureLoad(local_means, vec2i(at.b.x, at.a.y), layer, 0),
            at.part.x,
        ),
        mix(
            textureLoad(local_means, vec2i(at.a.x, at.b.y), layer, 0),
            textureLoad(local_means, at.b, layer, 0),
            at.part.x,
        ),
        at.part.y,
    );
}

// The same of the step's second window: a Tone step's detail window, a
// multiscale step's fine one.
fn fine_means(pixel: vec2i, layer: i32) -> vec4f {
    let scale = i32(globals.local_scales[layer].y);
    if scale <= 1 {
        return textureLoad(detail_means, pixel, layer, 0);
    }
    let at = between(pixel, scale);
    return mix(
        mix(
            textureLoad(detail_means, at.a, layer, 0),
            textureLoad(detail_means, vec2i(at.b.x, at.a.y), layer, 0),
            at.part.x,
        ),
        mix(
            textureLoad(detail_means, vec2i(at.a.x, at.b.y), layer, 0),
            textureLoad(detail_means, at.b, layer, 0),
            at.part.x,
        ),
        at.part.y,
    );
}

// How much of a step applies at a pixel.
fn coverage(pixel: vec2i, mask_layer: f32) -> f32 {
    if mask_layer < 0.0 {
        return 1.0;
    }
    return textureLoad(masks, pixel, i32(mask_layer), 0).r;
}

// How much of a step applies at a pixel: its opacity, within its mask. A
// step in the stack that reads neighbors (mask -2) has its whole cover in
// `step_cover`.
fn applies(pixel: vec2i, step: FinishStep) -> f32 {
    if step.kind.z < -1.5 {
        return textureLoad(step_cover, pixel, 0).r;
    }
    return coverage(pixel, step.kind.z) * step.kind.w;
}

// Whether a step maps each pixel alone: everything but a heal.
fn maps_pixels(step: FinishStep) -> bool {
    return step.kind.x < 2.5 || step.kind.x > 3.5;
}

// A step that maps each pixel alone, or a Tone step or a multiscale step
// that reads the windows around `pixel`.
fn adjust(color: vec3f, step: FinishStep, pixel: vec2i) -> vec3f {
    if step.kind.x > 4.5 && step.kind.x < 5.5 {
        if step.local.z > 0.5 {
            let layer = i32(step.local.z) - 1;
            let wide = wide_means(pixel, layer);
            // Clarity's window may be in a layer of its own.
            var clarity = wide.xy;
            let own = i32(step.matched.x) - 1;
            if own != layer {
                clarity = wide_means(pixel, own).xy;
            }
            return tone(
                color,
                textureLoad(local_measured, pixel, layer, 0).x,
                wide,
                clarity,
                fine_means(pixel, layer).xy,
                step,
            );
        }
    }
    if step.kind.x > 10.5 && step.kind.x < 11.5 && step.local.z > 0.5 {
        let layer = i32(step.local.z) - 1;
        return unsharp(
            color,
            textureLoad(local_measured, pixel, layer, 0).x,
            wide_means(pixel, layer).x,
            textureLoad(detail_means, pixel, layer, 0),
            step,
        );
    }
    if step.kind.x > 13.5 && step.local.z > 0.5 {
        let layer = i32(step.local.z) - 1;
        if step.kind.x > 15.5 {
            return equalized(color, wide_means(pixel, layer), wide_means(pixel, layer + 1), step);
        }
        if step.kind.x > 14.5 {
            return color_noise(color, wide_means(pixel, layer).rgb, step);
        }
        return glow(color, wide_means(pixel, layer).rgb, step);
    }
    if step.kind.x > 8.5 && step.kind.x < 9.5 && step.local.z > 0.5 {
        let layer = i32(step.local.z) - 1;
        return multiscale(
            color,
            textureLoad(local_measured, pixel, layer, 0).x,
            wide_means(pixel, layer).xy,
            fine_means(pixel, layer).xy,
            step,
        );
    }
    return step_alone(color, step);
}

// The combined color at a pixel after the steps before `upto`, leaving heals
// out. A heal copies this from its source pixel.
fn before(pixel: vec2i, upto: i32) -> vec3f {
    var color = textureLoad(combined, pixel, 0).rgb;
    for (var index = i32(globals.counts.w); index < upto; index++) {
        let step = globals.finish[index];
        if maps_pixels(step) {
            color = mix(color, adjust(color, step, pixel), applies(pixel, step));
        }
    }
    return color;
}

// The local passes. The first measures, at each pixel, the luminance, its
// square, the darkest channel and their product, of the picture as the
// steps before the local Tone step leave it. For a glow it measures the
// light the pixel gives the glow, for a color noise reduction the pixel's
// color, and for a local histogram equalization its share in four bins.
@fragment
fn local_measure_fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let index = i32(globals.local.x);
    let color = before(vec2i(position.xy), index);
    let step = globals.finish[index];
    if step.kind.x > 15.5 {
        return histogram_bins(dot(color, globals.luma.xyz), globals.local.z > 0.5);
    }
    if step.kind.x > 14.5 {
        return vec4f(clamp(color, vec3f(0.0), vec3f(1.0)), 0.0);
    }
    if step.kind.x > 13.5 {
        return vec4f(glow_source(color, step), 0.0);
    }
    return alone(color)[0];
}

// The measurements at a part of the drawn size, for a window worked out
// there: each pixel the mean of the `scale` by `scale` drawn pixels it
// covers, of those the draw fills.
fn reduced_measurements(pixel: vec2i, scale: i32) -> vec4f {
    let low = area_low();
    let high = area_high();
    let origin = pixel * scale;
    var sum = vec4f(0.0);
    var count = 0.0;
    for (var y = 0; y < scale; y++) {
        for (var x = 0; x < scale; x++) {
            let at = origin + vec2i(x, y);
            if all(at >= low) && all(at <= high) {
                sum += textureLoad(local_source, at, 0);
                count += 1.0;
            }
        }
    }
    return sum / max(count, 1.0);
}

// For the first window, then for the second.
@fragment
fn local_reduce_fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return reduced_measurements(vec2i(position.xy), max(i32(globals.reduced.x), 1));
}

@fragment
fn detail_reduce_fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return reduced_measurements(vec2i(position.xy), max(i32(globals.reduced.y), 1));
}

// The mean of `local_source` over `radius` pixels either side of `pixel`,
// across or down, the window cut at `low` and `high`, the edge of the
// picture drawn.
fn window_mean(pixel: vec2i, across: bool, radius: i32, low: vec2i, high: vec2i) -> vec4f {
    var sum = vec4f(0.0);
    var count = 0.0;
    for (var step = -radius; step <= radius; step++) {
        var at = pixel + vec2i(0, step);
        if across {
            at = pixel + vec2i(step, 0);
        }
        if all(at >= low) && all(at <= high) {
            sum += textureLoad(local_source, at, 0);
            count += 1.0;
        }
    }
    return sum / max(count, 1.0);
}

@fragment
fn local_across_fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    // The window may be worked out at a part of the drawn size, its
    // half-width and the picture's edge in those pixels.
    let scale = max(i32(globals.reduced.x), 1);
    return window_mean(
        vec2i(position.xy),
        true,
        i32(globals.local.y),
        area_low() / scale,
        area_high() / scale,
    );
}

@fragment
fn local_down_fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    // The window may be worked out at a part of the drawn size, its
    // half-width and the picture's edge in those pixels.
    let scale = max(i32(globals.reduced.x), 1);
    return window_mean(
        vec2i(position.xy),
        false,
        i32(globals.local.y),
        area_low() / scale,
        area_high() / scale,
    );
}

@fragment
fn detail_across_fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let scale = max(i32(globals.reduced.y), 1);
    return window_mean(
        vec2i(position.xy),
        true,
        i32(globals.local.z),
        area_low() / scale,
        area_high() / scale,
    );
}

@fragment
fn detail_down_fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let scale = max(i32(globals.reduced.y), 1);
    return window_mean(
        vec2i(position.xy),
        false,
        i32(globals.local.z),
        area_low() / scale,
        area_high() / scale,
    );
}

// An unsharp mask's or a glow's Gaussian of `local_source` around `pixel`,
// across or down: `local.w` its standard deviation and `local.y` its
// half-width, in the pixels it is worked out in, which for a glow may be
// a part of the drawn size. The kernel is cut at the edge of the picture
// drawn, and its weights there made to sum to 1 again.
fn window_gauss(pixel: vec2i, across: bool) -> vec4f {
    let reduced = max(i32(globals.reduced.x), 1);
    let low = area_low() / reduced;
    let high = area_high() / reduced;
    let radius = i32(globals.local.y);
    let sigma = max(globals.local.w, 1.0e-3);
    let scale = -0.5 / (sigma * sigma);
    var sum = vec4f(0.0);
    var total = 0.0;
    for (var step = -radius; step <= radius; step++) {
        var at = pixel + vec2i(0, step);
        if across {
            at = pixel + vec2i(step, 0);
        }
        if all(at >= low) && all(at <= high) {
            let weight = exp(scale * f32(step * step));
            sum += weight * textureLoad(local_source, at, 0);
            total += weight;
        }
    }
    if total <= 0.0 {
        return textureLoad(local_source, pixel, 0);
    }
    return sum / total;
}

@fragment
fn gauss_across_fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return window_gauss(vec2i(position.xy), true);
}

@fragment
fn gauss_down_fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return window_gauss(vec2i(position.xy), false);
}

// An unsharp mask's window around `pixel`, across or down, `local.z`
// pixels either side: the means of the luminance and of its square, then
// the least and the greatest luminance. The pass across reads the
// measurements, whose x is the luminance; the pass down reads what the
// pass across gave.
fn window_range(pixel: vec2i, across: bool) -> vec4f {
    let low = vec2i(globals.area.xy);
    let high = low + vec2i(globals.area.zw) - vec2i(1);
    let radius = i32(globals.local.z);
    var sum = vec2f(0.0);
    var count = 0.0;
    var least = 3.0e38;
    var greatest = -3.0e38;
    for (var step = -radius; step <= radius; step++) {
        var at = pixel + vec2i(0, step);
        if across {
            at = pixel + vec2i(step, 0);
        }
        if all(at >= low) && all(at <= high) {
            let texel = textureLoad(local_source, at, 0);
            sum += texel.xy;
            count += 1.0;
            if across {
                least = min(least, texel.x);
                greatest = max(greatest, texel.x);
            } else {
                least = min(least, texel.z);
                greatest = max(greatest, texel.w);
            }
        }
    }
    if count < 0.5 {
        let texel = textureLoad(local_source, pixel, 0);
        if across {
            return vec4f(texel.xy, texel.x, texel.x);
        }
        return texel;
    }
    return vec4f(sum / count, least, greatest);
}

@fragment
fn range_across_fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return window_range(vec2i(position.xy), true);
}

@fragment
fn range_down_fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return window_range(vec2i(position.xy), false);
}

// The combined color at a pixel after the steps from `counts.w` up to
// `counts.y`.
fn finished(pixel: vec2i) -> vec3f {
    let size = vec2i(globals.screen.xy);
    var color = textureLoad(combined, pixel, 0).rgb;
    let count = i32(globals.counts.y);
    for (var index = i32(globals.counts.w); index < count; index++) {
        let step = globals.finish[index];
        let covered = applies(pixel, step)
            * range_weight(step.range.y, step.range.z, step.range.w, dot(color, globals.luma.xyz));
        if maps_pixels(step) {
            color = mix(color, adjust(color, step, pixel), covered);
        } else {
            // A heal. Its source must be on the surface to be copied.
            let source = pixel + vec2i(step.heal.xy);
            if all(source >= vec2i(0)) && all(source < size) {
                let doc = doc_of(pixel);
                let added = step.shift.rgb + vec3f(
                    matched_at(step.matched, step.matched_rows, doc, 0.0, 3.0),
                    matched_at(step.matched, step.matched_rows, doc, 1.0, 3.0),
                    matched_at(step.matched, step.matched_rows, doc, 2.0, 3.0),
                );
                color = mix(color, before(source, index) + added, covered);
            }
        }
    }
    return color;
}

// A step in the stack that reads neighbors, on the layers beneath it: the
// staged picture the next stage of the layers starts from.
@fragment
fn step_fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return vec4f(finished(vec2i(position.xy)), 1.0);
}

@fragment
fn finish_fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2i(position.xy);
    var color = finished(pixel);
    let overlay = textureLoad(masks, pixel, i32(globals.screen.w), 0).r * globals.screen.z;
    color = mix(color, vec3f(1.0, 0.25, 0.2), overlay * 0.45);
    return vec4f(color, 1.0);
}
