// A picture's color for a display: `seiza_compose::space::WorkingSpace`'s
// `map_to_display_with`, and `proof_on_display` for a soft proof, on the
// GPU. A host's present pass includes this source and
// calls `to_display` with a `DisplayMapping` it fills from
// `seiza_compose::gpu::DisplayMapping`.

struct DisplayMapping {
    // Linear light in the working space to linear light in the display's.
    matrix: mat3x3f,
    // xyz: the display's luminance weights. w: 1 to bring a color inside
    // the display's gamut with the perceptual intent, 0 with the relative.
    weights: vec4f,
    // xyz: the working space's luminance weights.
    working_weights: vec4f,
    // For a soft proof: linear light in the working space to linear light
    // in the proofed file's space, and that space's to the display's.
    to_proof: mat3x3f,
    proof_to_display: mat3x3f,
    // xyz: the file's space's luminance weights. w: 0 without a proof, 1
    // for one with the relative intent, 2 with the perceptual intent.
    proof_weights: vec4f,
}

// `PERCEPTUAL_THRESHOLD` and `PERCEPTUAL_POWER` in space.rs.
const DISPLAY_PERCEPTUAL_THRESHOLD: f32 = 0.8;
const DISPLAY_PERCEPTUAL_POWER: f32 = 1.2;

// The light of a value on the extended sRGB curve.
fn display_decode(value: f32) -> f32 {
    if value <= 0.04045 {
        return max(value, 0.0) / 12.92;
    }
    return pow((value + 0.055) / 1.055, 2.4);
}

// The value on the extended sRGB curve of linear light.
fn display_encode(light: f32) -> f32 {
    if light <= 0.0031308 {
        return 12.92 * max(light, 0.0);
    }
    return 1.055 * pow(light, 1.0 / 2.4) - 0.055;
}

// Linear light with no channel below 0: desaturated toward the gray of its
// luminance just enough. A color with no luminance is black.
fn display_within_gamut(light: vec3f, weights: vec3f) -> vec3f {
    let least = min(light.r, min(light.g, light.b));
    if least >= 0.0 {
        return light;
    }
    let luminance = dot(light, weights);
    if luminance <= 0.0 {
        return vec3f(0.0);
    }
    let share = luminance / (luminance - least);
    return max(vec3f(luminance) + share * (light - vec3f(luminance)), vec3f(0.0));
}

// How far linear light reaches from the gray of its luminance toward the
// edge of a gamut: `gamut_reach` in space.rs.
fn display_gamut_reach(light: vec3f, weights: vec3f) -> f32 {
    let luminance = dot(light, weights);
    if luminance <= 0.0 {
        return 0.0;
    }
    return (luminance - min(light.r, min(light.g, light.b))) / luminance;
}

// Linear light brought inside a gamut with its saturation compressed:
// `bring_inside` in space.rs with the perceptual intent.
fn display_compressed(
    light: vec3f,
    weights: vec3f,
    source: vec3f,
    source_weights: vec3f,
) -> vec3f {
    let threshold = DISPLAY_PERCEPTUAL_THRESHOLD;
    let power = DISPLAY_PERCEPTUAL_POWER;
    let own = display_gamut_reach(light, weights);
    let in_source = display_gamut_reach(source, source_weights);
    if own <= threshold || in_source <= 0.0 {
        return display_within_gamut(light, weights);
    }
    let reach = own / in_source;
    if reach <= 1.0 + 1e-4 {
        return display_within_gamut(light, weights);
    }
    let span = pow((reach - threshold) / (1.0 - threshold), power) - 1.0;
    let scale = (reach - threshold) / pow(span, 1.0 / power);
    let past = (own - threshold) / scale;
    let reduced = threshold + scale * past / pow(1.0 + pow(past, power), 1.0 / power);
    let gray = vec3f(dot(light, weights));
    return display_within_gamut(gray + (reduced / own) * (light - gray), weights);
}

// A color encoded in the working space, encoded for the display.
fn to_display(color: vec3f, mapping: DisplayMapping) -> vec3f {
    let decoded = vec3f(
        display_decode(max(color.r, 0.0)),
        display_decode(max(color.g, 0.0)),
        display_decode(max(color.b, 0.0)),
    );
    var light = mapping.matrix * decoded;
    // The light to bring inside the display's gamut, in the space it comes
    // from, and that space's weights.
    var source = decoded;
    var source_weights = mapping.working_weights.xyz;
    if mapping.proof_weights.w > 0.5 {
        // What the file holds, then what the display shows of it.
        let weights = mapping.proof_weights.xyz;
        var written = mapping.to_proof * decoded;
        if mapping.proof_weights.w > 1.5 {
            written = display_compressed(written, weights, source, source_weights);
        } else {
            written = display_within_gamut(written, weights);
        }
        light = mapping.proof_to_display * written;
        source = written;
        source_weights = weights;
    }
    if mapping.weights.w > 0.5 {
        light = display_compressed(light, mapping.weights.xyz, source, source_weights);
    } else {
        light = display_within_gamut(light, mapping.weights.xyz);
    }
    return vec3f(display_encode(light.r), display_encode(light.g), display_encode(light.b));
}
