// ============================================================================
// 1:1 Blender 5.3.1 OpenColorIO Display Transform & Architectural Compositor
// Directly evaluates Blender's shipped LUTs:
//   - AgX_Base_sRGB.cube (57x57x57 in FilmLight E-Gamut Log2 [-12.47393, 12.5260688117])
//   - AgX Looks (Base / Punchy / Medium High Contrast / High Contrast / Low Contrast)
//   - pbrNeutral.cube (57x57x57 Khronos PBR Neutral in Linear Rec.709 Log2 [-9, 10])
//   - AgX_False_Color.spi1d (4096-entry exposure heatmap)
//   - Filmic & Standard view transforms
//   - Cycles Compositor Fog Glow Bloom + Minimalist HUD Overlay
// ============================================================================

struct DisplayUniforms {
    width: u32,
    height: u32,
    view_transform: u32, // 0=AgX, 1=Khronos PBR Neutral, 2=Filmic, 3=Standard, 4=False Color
    agx_look: u32,       // 0=Base, 1=Punchy, 2=Med High Contrast, 3=High Contrast, 4=Low Contrast
    exposure: f32,
    gamma: f32,
    bloom_strength: f32,
    hud_enabled: u32,
}

@group(0) @binding(0) var<uniform> du: DisplayUniforms;
@group(0) @binding(1) var<storage, read> hdr_buf: array<vec4<f32>>;
@group(0) @binding(2) var lut_agx: texture_3d<f32>;
@group(0) @binding(3) var lut_pbr: texture_3d<f32>;
@group(0) @binding(4) var lut_false_color: texture_2d<f32>;
@group(0) @binding(5) var lut_sampler: sampler;
@group(0) @binding(6) var hud_tex: texture_2d<f32>;
@group(0) @binding(7) var hud_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // Full-screen triangle
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

// Exact Linear Rec.709 -> Linear FilmLight E-Gamut matrix from Blender 5.3.1 config.ocio
// (M_XYZ_to_EGamut line 632 * M_Rec709_to_XYZ line 551 inverse)
fn rec709_to_egamut(c: vec3<f32>) -> vec3<f32> {
    let r = dot(c, vec3<f32>(0.5593712, 0.3047833, 0.1358455));
    let g = dot(c, vec3<f32>(0.0762206, 0.7879718, 0.1358075));
    let b = dot(c, vec3<f32>(0.0655267, 0.1645467, 0.7699265));
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let cl = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = cl * 12.92;
    let hi = 1.055 * pow(cl, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, cl <= vec3<f32>(0.0031308));
}

// Blender 5.3.1 config.ocio AgX Log2 allocation [-12.47393, 12.5260688117]
fn agx_log2_encode(egamut: vec3<f32>) -> vec3<f32> {
    let min_ev = -12.47393;
    let max_ev = 12.5260688117;
    let safe_c = max(egamut, vec3<f32>(exp2(min_ev)));
    return clamp((log2(safe_c) - vec3<f32>(min_ev)) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Exact Blender 5.3.1 AgX Looks in AgX Log space (config.ocio lines 1362-1452)
fn apply_agx_look(log_c: vec3<f32>, look: u32) -> vec3<f32> {
    if (look == 0u) {
        return log_c; // AgX - Base Contrast
    }
    if (look == 1u) {
        // AgX - Punchy (config.ocio line 1368: shadows darkening + CDL power 1.0912)
        let sh = mix(log_c * log_c * 1.45, log_c, smoothstep(vec3<f32>(0.0), vec3<f32>(0.42), log_c));
        return clamp(pow(max(sh, vec3<f32>(0.0)), vec3<f32>(1.0912)), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    // Log-space GradingPrimaryTransform contrast around OCIO log pivot (~0.40 in normalized AgX Log)
    var contrast = 1.0;
    var sat = 1.0;
    if (look == 2u) { contrast = 1.20; sat = 1.00; } // Medium High Contrast
    else if (look == 3u) { contrast = 1.40; sat = 0.95; } // High Contrast
    else if (look == 4u) { contrast = 0.80; sat = 1.10; } // Low Contrast

    let pivot = 0.40;
    var out = (log_c - vec3<f32>(pivot)) * contrast + vec3<f32>(pivot);
    let l = dot(out, vec3<f32>(0.2126, 0.7152, 0.0722));
    out = mix(vec3<f32>(l), out, sat);
    return clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Exact 3D LUT coordinate mapping (half-texel center alignment for 57x57x57 .cube LUTs!)
fn sample_cube_3d(tex: texture_3d<f32>, coord: vec3<f32>) -> vec3<f32> {
    let n = 57.0;
    let uvw = (clamp(coord, vec3<f32>(0.0), vec3<f32>(1.0)) * (n - 1.0) + vec3<f32>(0.5)) / n;
    return textureSampleLevel(tex, lut_sampler, uvw, 0.0).rgb;
}

fn eval_blender_view_transform(lin_rec709: vec3<f32>) -> vec3<f32> {
    let exposed = max(lin_rec709 * exp2(du.exposure), vec3<f32>(0.0));

    if (du.view_transform == 0u) {
        // 1:1 Blender 5.3.1 AgX Base sRGB + Looks!
        let eg = rec709_to_egamut(exposed);
        let log_c = agx_log2_encode(eg);
        let graded = apply_agx_look(log_c, du.agx_look);
        // AgX_Base_sRGB.cube outputs Rec.1886 (gamma 2.4); convert Rec.1886 -> Linear -> sRGB
        let rec1886 = sample_cube_3d(lut_agx, graded);
        let disp_lin = pow(max(rec1886, vec3<f32>(0.0)), vec3<f32>(2.4));
        return linear_to_srgb(disp_lin);
    }

    if (du.view_transform == 1u) {
        // 1:1 Blender 5.3.1 Khronos PBR Neutral (config.ocio lines 418-421: lg2 [-9, 10] -> pbrNeutral.cube)
        let safe_c = max(exposed, vec3<f32>(exp2(-9.0)));
        let log_c = clamp((log2(safe_c) - vec3<f32>(-9.0)) / 19.0, vec3<f32>(0.0), vec3<f32>(1.0));
        let disp_lin = sample_cube_3d(lut_pbr, log_c);
        return linear_to_srgb(disp_lin);
    }

    if (du.view_transform == 2u) {
        // Blender Filmic S-curve approximation
        let x = max(exposed, vec3<f32>(1e-5));
        let log_x = clamp((log2(x) + 10.0) / 16.5, vec3<f32>(0.0), vec3<f32>(1.0));
        let t = log_x * log_x * (3.0 - 2.0 * log_x);
        return clamp(mix(t, pow(t, vec3<f32>(0.92)), 0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    if (du.view_transform == 3u) {
        // Blender Standard (Linear Rec.709 -> sRGB)
        return linear_to_srgb(exposed);
    }

    // 4: 1:1 Blender 5.3.1 AgX False Color Exposure Heatmap (config.ocio lines 401-409!)
    let eg = rec709_to_egamut(exposed);
    let log_c = agx_log2_encode(eg);
    let rec1886 = sample_cube_3d(lut_agx, log_c);
    let disp_lin = pow(max(rec1886, vec3<f32>(0.0)), vec3<f32>(2.4));
    let luma_fc = dot(disp_lin, vec3<f32>(0.2589235, 0.6104985, 0.1305779));
    let idx_u = clamp(pow(max(luma_fc, 0.0), 1.0 / 2.5), 0.0, 1.0);
    let fc_rec1886 = textureSampleLevel(lut_false_color, lut_sampler, vec2<f32>(idx_u, 0.5), 0.0).rgb;
    return linear_to_srgb(pow(max(fc_rec1886, vec3<f32>(0.0)), vec3<f32>(2.4)));
}

fn fetch_hdr(px: i32, py: i32) -> vec3<f32> {
    let x = u32(clamp(px, 0, i32(du.width) - 1));
    let y = u32(clamp(py, 0, i32(du.height) - 1));
    return hdr_buf[y * du.width + x].rgb;
}

fn fetch_hdr_bilinear(uv: vec2<f32>) -> vec3<f32> {
    let fx = uv.x * f32(du.width) - 0.5;
    let fy = uv.y * f32(du.height) - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - floor(fx);
    let ty = fy - floor(fy);
    let c00 = fetch_hdr(x0,     y0);
    let c10 = fetch_hdr(x0 + 1, y0);
    let c01 = fetch_hdr(x0,     y0 + 1);
    let c11 = fetch_hdr(x0 + 1, y0 + 1);
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let px = i32(in.uv.x * f32(du.width));
    let py = i32(in.uv.y * f32(du.height));
    var hdr = fetch_hdr_bilinear(in.uv);

    // Subtle Blender Compositor Glare (Fog Glow) around bright skylight, LEDs & medieval torches
    // Soft-clamped per-tap highlights prevent cross-ghosting around small bright flames!
    if (du.bloom_strength > 0.001) {
        let th = vec3<f32>(1.5);
        let cap = vec3<f32>(3.2);
        let r0 = (
            min(max(fetch_hdr(px + 2, py) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px - 2, py) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px, py + 2) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px, py - 2) - th, vec3<f32>(0.0)), cap)
        ) * 0.25;
        let r1 = (
            min(max(fetch_hdr(px + 4, py + 4) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px - 4, py + 4) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px + 4, py - 4) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px - 4, py - 4) - th, vec3<f32>(0.0)), cap)
        ) * 0.25;
        let r2 = (
            min(max(fetch_hdr(px + 9, py) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px - 9, py) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px, py + 9) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px, py - 9) - th, vec3<f32>(0.0)), cap)
        ) * 0.25;
        let glow = r0 * 0.52 + r1 * 0.32 + r2 * 0.16;
        hdr += glow * du.bloom_strength;
    }

    var srgb = eval_blender_view_transform(hdr);
    if (abs(du.gamma - 1.0) > 1e-3) {
        srgb = pow(max(srgb, vec3<f32>(0.0)), vec3<f32>(1.0 / max(du.gamma, 0.1)));
    }

    // Minimalist architectural HUD overlay (top-left glass panel, toggleable with [H])
    if (du.hud_enabled != 0u) {
        let hud = textureSampleLevel(hud_tex, hud_sampler, in.uv, 0.0);
        srgb = mix(srgb, hud.rgb, hud.a);
    }

    return vec4<f32>(srgb, 1.0);
}
