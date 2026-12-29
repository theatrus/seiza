// Run in PixInsight with one script argument giving a new results JSON path.
// No user image is loaded or modified. The scene matches compare.py.
#include <pjsr/UndoFlag.jsh>
#include <pjsr/PropertyType.jsh>
#include <pjsr/PropertyAttribute.jsh>

var W = 2048, H = 1536, N = W * H, pad = 512, R = W + 2 * pad;
var results = [];

function imageOf(samples, id, padding, sigma, bin) {
    var cd = -0.0005 * bin;
    var width = W + 2 * padding, height = H + 2 * padding;
    var w = new ImageWindow(width, height, 1, 32, true, false, id);
    var view = w.mainView;
    function prop(name, value, type) {
        var attr = PropertyAttribute_Permanent | PropertyAttribute_Storable;
        view.setPropertyValue(name, value, type, attr);
        if (!view.hasProperty(name)) throw new Error("Cannot set " + name);
    }
    view.beginProcess(UndoFlag_NoSwapFile);
    try {
        view.image.setSamples(samples, new Rect(0, 0, width, height), 0);
        // The frames store mean surface brightness in the same units.
        // The sum over an isolated star drops by bin^2 when binning by
        // the mean. Record that counts-per-flux ratio, the PSF widths
        // and a common tangent point in the synthetic metadata.
        prop("PCL:SPFC:ScaleFactors", new Vector([1 / (bin * bin)]), PropertyType_F64Vector);
        prop("PCL:SPFC:NormalizationFactor", 1, PropertyType_Float64);
        prop("PCL:SPFC:FWHMx", new Vector([sigma * 2.35482]), PropertyType_F64Vector);
        prop("PCL:SPFC:FWHMy", new Vector([sigma * 2.35482]), PropertyType_F64Vector);
        prop("AstrometricSolution:Version", "1.0", PropertyType_String8);
        prop("AstrometricSolution:ProjectionSystem", "Gnomonic", PropertyType_String8);
        prop("AstrometricSolution:ReferenceCelestialCoordinates",
             new Vector([313.1, 43.9]), PropertyType_F64Vector);
        prop("AstrometricSolution:ReferenceImageCoordinates",
             new Vector([width / 2, height / 2]), PropertyType_F64Vector);
        prop("AstrometricSolution:LinearTransformationMatrix",
             new Matrix([cd, 0, 0, cd], 2, 2), PropertyType_F64Matrix);
    } finally {
        view.endProcess();
    }
    w.show();
    w.regenerateAstrometricSolution();
    return w;
}

function star(image, padding, sigma, cx, cy, peak) {
    var radius = Math.ceil(5 * sigma);
    var amplitude = peak * Math.pow(1.4 / sigma, 2);
    var width = W + 2 * padding;
    for (var y = Math.max(-padding, Math.floor(cy) - radius);
         y <= Math.min(H + padding - 1, Math.floor(cy) + radius); ++y)
        for (var x = Math.max(-padding, Math.floor(cx) - radius);
             x <= Math.min(W + padding - 1, Math.floor(cx) + radius); ++x) {
            var d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
            image[(y + padding) * width + x + padding] +=
                amplitude * Math.exp(-d2 / (2 * sigma * sigma));
        }
}

function scene(sigma, field) {
    var state = field == "band" ? 331751 : 12345;
    var stars = field == "band" ? 6000 : 2400;
    function random() {
        state = (1664525 * state + 1013904223) % 4294967296;
        return state / 4294967296;
    }
    var t = new Float32Array(N), r = new Float32Array(R * (H + 2 * pad));
    var g = new Float64Array(N), s = new Float64Array(N);
    for (var y = -pad; y < H + pad; y++) {
        var v = y / (H - 1);
        for (var x = -pad; x < W + pad; x++) {
            var u = x / (W - 1), i = y * W + x, j = (y + pad) * R + x + pad;
            var sky, gradient;
            if (field == "band") {
                var radius = Math.sqrt(Math.pow(u - 0.55, 2) + Math.pow(0.78 * (v - 0.53), 2));
                sky = 0.0042 * Math.exp(-0.5 * Math.pow((radius - 0.26) / 0.025, 2))
                    - 0.0025 * Math.exp(-0.5 * Math.pow(radius / 0.17, 2));
                gradient = 0.017 * Math.exp(-0.5 * Math.pow((v - 0.28 - 0.30 * u) / 0.055, 2))
                         - 0.01 * Math.cos(2 * Math.PI * (0.85 * u + 0.24 * v));
            } else {
                var cloud = Math.exp(-(Math.pow(u - 0.45, 2) / 0.115 + Math.pow(v - 0.56, 2) / 0.06));
                var lane = Math.exp(-(Math.pow(u - 0.68 + 0.14 * Math.sin(7 * v), 2) / 0.008
                                      + Math.pow(v - 0.39, 2) / 0.1));
                sky = 0.006 * cloud - 0.003 * lane;
                gradient = 0.02 * u - 0.012 * v + 0.03 * Math.exp(-((1 - u) * (1 - u) + v * v) / 0.18);
            }
            if (x < 0 || y < 0 || x >= W || y >= H) {
                r[j] = 0.12 + sky;
                continue;
            }
            s[i] = sky;
            g[i] = gradient;
            t[i] = 0.15 + sky + g[i] + (random() - 0.5) * Math.sqrt(12) * 0.002;
            r[j] = 0.12 + sky + (random() - 0.5) * Math.sqrt(12) * 0.002;
        }
    }
    for (var k = 0; k < stars; ++k) {
        var cx = random() * W, cy = random() * H, peak = 0.02 + 0.28 * Math.pow(random(), 3);
        star(t, 0, 1.4, cx, cy, peak);
        star(r, pad, sigma, cx, cy, peak);
    }
    var a = 0, b = 0;
    for (var i = 0; i < N; ++i) {
        a += t[i];
        b += r[(Math.floor(i / W) + pad) * R + i % W + pad];
    }
    results.push({field:field, sigma:sigma, target_sum:a, reference_sum:b});
    return {field:field, target:t, reference:r, sky:s, gradient:g};
}

// Eight times the field width at one eighth the sampling. Only the
// central part is projected back onto the target. Extend the outermost
// binned pixels for interpolation beyond the last sample on each edge.
function wideField(samples) {
    var binned = new Float32Array(N);
    var x0 = (W - W / 8) / 2, y0 = (H - H / 8) / 2;
    var checksum = 0;
    for (var y = 0; y < H / 8; y++)
        for (var x = 0; x < W / 8; x++) {
            var sum = 0;
            for (var j = 0; j < 8; j++)
                for (var i = 0; i < 8; i++)
                    sum += samples[(8 * y + j + pad) * R + 8 * x + i + pad];
            var k = (y0 + y) * W + x0 + x;
            binned[k] = sum / 64;
            checksum += binned[k];
        }
    for (var y = 0; y < H; y++)
        for (var x = 0; x < W; x++) {
            var iy = Math.max(y0, Math.min(H - 1 - y0, y));
            var ix = Math.max(x0, Math.min(W - 1 - x0, x));
            binned[y * W + x] = binned[iy * W + ix];
        }
    results.push({binned_sum:checksum});
    return binned;
}

function measure(scene, ref, sigma, scale, edges, bin) {
    var w = imageOf(scene.target, "SyntheticTarget", 0, 1.4, 1);
    try {
        var m = new MultiscaleGradientCorrection;
        m.useMARSDatabase = false;
        m.enforceFieldLimits = bin > 1;
        m.referenceImageId = ref.mainView.id;
        m.showGradientModel = false;
        m.gradientScale = scale;
        m.autoScaleFactors = false;
        m.scaleFactorRK = 1;
        m.edgeCorrection = edges;
        if (!m.executeOn(w.mainView, false)) throw new Error("MGC failed");
        var out = new Float32Array(N);
        w.mainView.image.getSamples(out, new Rect(0, 0, W, H), 0);
        var sum = 0, sum2 = 0, sky = 0, sky2 = 0, cross = 0;
        var lo = Infinity, hi = -Infinity;
        for (var i = 0; i < N; ++i) {
            var e = scene.target[i] - out[i] - scene.gradient[i], s = scene.sky[i];
            sum += e;
            sum2 += e * e;
            sky += s;
            sky2 += s * s;
            cross += e * s;
            lo = Math.min(lo, e);
            hi = Math.max(hi, e);
        }
        results.push({field:scene.field, sigma:sigma, bin:bin, scale:m.gradientScale / W, edges:edges,
                      rms:Math.sqrt((sum2 - sum * sum / N) / N),
                      max:Math.max(hi - sum / N, sum / N - lo),
                      retained:1 - (cross - sky * sum / N) / (sky2 - sky * sky / N)});
    } finally {
        w.forceClose();
    }
}

function compare(field, sigma, bin) {
    var data = scene(sigma, field);
    var ref = bin == 1 ? imageOf(data.reference, "SyntheticReference", pad, sigma, 1)
                       : imageOf(wideField(data.reference), "WideReference", 0, Math.sqrt(Math.pow(sigma / bin,2) + 1.0/12), bin);
    try {
        for (var scale = 512; scale >= 128; scale /= 2) {
            measure(data, ref, sigma, scale, false, bin);
            measure(data, ref, sigma, scale, true, bin);
        }
    } finally {
        ref.forceClose();
    }
}

if (jsArguments.length != 1 || File.exists(jsArguments[0]))
    throw new Error("Supply a new JSON file for benchmark results");
console.beginLog();
try {
    compare("corner", 1.4, 1);
    compare("corner", 2.8, 1);
    compare("corner", 2.8, 8);
    compare("band", 2.8, 8);
} catch (e) {
    results.push({error:String(e), line:e.lineNumber});
}
results.push({log:console.endLog().toString()});
File.writeTextFile(jsArguments[0], JSON.stringify(results));
