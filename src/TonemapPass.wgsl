struct TonemapUniforms {
    exposure: f32,
    // 0 ACES, 1 Khronos PBR Neutral, 2 AgX
    curve: f32,
    // AgX only: 1 is the base look
    contrast: f32,
    padding3: f32,
}

@group(0) @binding(0) var inputSampler: sampler;
@group(0) @binding(1) var scene_texture: texture_2d<f32>;
@group(0) @binding(2) var<uniform> tonemap_uniforms: TonemapUniforms;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv_coords: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );

    var output: VertexOutput;
    output.position = vec4<f32>(positions[vertex_index], 0.0, 1.0);
    output.uv_coords = positions[vertex_index] * 0.5 + 0.5;
    output.uv_coords.y = 1.0 - output.uv_coords.y;

    return output;
}

// ACES RRT+ODT approximation (Stephen Hill / Narkowicz fit)
// Input: scene-linear HDR RGB. Output: SDR linear RGB in [0, 1].
fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Khronos PBR Neutral: base colours come out as authored, and only what is brighter than
// `start_compression` rolls off toward white.
// Input: scene-linear HDR RGB. Output: SDR linear RGB in [0, 1].
fn neutral_tonemap(color_in: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;

    let darkest = min(color_in.r, min(color_in.g, color_in.b));
    let offset = select(0.04, darkest - 6.25 * darkest * darkest, darkest < 0.08);
    var color = color_in - offset;

    let peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) {
        return color;
    }

    let headroom = 1.0 - start_compression;
    let new_peak = 1.0 - headroom * headroom / (peak + headroom - start_compression);
    color *= new_peak / peak;

    let whitening = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(color, vec3<f32>(new_peak), whitening);
}

// AgX (Troy Sobotka), with Blender's Rec.2020 inset and outset and three.js's fit of its curve:
// 16.5 stops, colours lose saturation as they brighten, the way film and sensors do.
// Input: scene-linear HDR RGB. Output: SDR linear RGB in [0, 1].
const SRGB_TO_REC2020 = mat3x3<f32>(
    vec3<f32>(0.6274, 0.0691, 0.0164),
    vec3<f32>(0.3293, 0.9195, 0.0880),
    vec3<f32>(0.0433, 0.0113, 0.8956),
);
const REC2020_TO_SRGB = mat3x3<f32>(
    vec3<f32>(1.6605, -0.1246, -0.0182),
    vec3<f32>(-0.5876, 1.1329, -0.1006),
    vec3<f32>(-0.0728, -0.0083, 1.1187),
);
const AGX_INSET = mat3x3<f32>(
    vec3<f32>(0.856627153315983, 0.137318972929847, 0.11189821299995),
    vec3<f32>(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
    vec3<f32>(0.0482516061458583, 0.101439036467562, 0.811302368396859),
);
const AGX_OUTSET = mat3x3<f32>(
    vec3<f32>(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
    vec3<f32>(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
    vec3<f32>(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405),
);
const AGX_MIN_EV = -12.47393;
const AGX_MAX_EV = 4.026069;
// Where 18% grey sits in the log encoding: contrast pivots on it
const AGX_MIDDLE_GREY = 0.606;

fn agx_curve(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx_tonemap(color_in: vec3<f32>, contrast: f32) -> vec3<f32> {
    let inset = AGX_INSET * (SRGB_TO_REC2020 * color_in);
    let encoded = (log2(max(inset, vec3<f32>(1e-10))) - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV);
    let graded = clamp(
        (encoded - AGX_MIDDLE_GREY) * contrast + AGX_MIDDLE_GREY,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    let display = pow(max(AGX_OUTSET * agx_curve(graded), vec3<f32>(0.0)), vec3<f32>(2.2));
    return clamp(REC2020_TO_SRGB * display, vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let hdr = textureSample(scene_texture, inputSampler, in.uv_coords).rgb;

    // Apply exposure before tonemapping
    let exposed = hdr * tonemap_uniforms.exposure;

    // HDR linear → SDR linear (no gamma encoding here)
    if (tonemap_uniforms.curve > 1.5) {
        return vec4<f32>(agx_tonemap(exposed, tonemap_uniforms.contrast), 1.0);
    }
    if (tonemap_uniforms.curve > 0.5) {
        return vec4<f32>(neutral_tonemap(exposed), 1.0);
    }
    return vec4<f32>(aces_tonemap(exposed), 1.0);
}
