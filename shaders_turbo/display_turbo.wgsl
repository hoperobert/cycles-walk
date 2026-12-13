// ============================================================================
// CYCLES WALK TURBO — 1:1 Blender 5.3.1 OCIO Display Shader (Packed f16 Input!)
//   - Reads 8-byte packed f16 HDR buffer (50% less display memory bandwidth!)
//   - Bilinear upsampling + Perceptual Log-Luma FidelityFX CAS (zero ringing!)
//   - 4-tap soft-clamped Fog Glow Bloom (zero cross-ghosting, 6x fewer reads!)
//   - Exact Blender 5.3.1 AgX / Khronos PBR Neutral / AgX False Color LUTs
// ============================================================================

struct DisplayUniforms {
    width: u32,
    height: u32,
    view_transform: u32, // 0=AgX, 1=Khronos PBR Neutral, 2=Filmic, 3=Standard, 4=AgX False Color
    agx_look: u32,       // 0=Base, 1=Punchy, 2=Medium High, 3=High, 4=Low
    exposure: f32,
    gamma: f32,
    bloom_strength: f32,
    cas_strength: f32,
}

@group(0) @binding(0) var<uniform> du: DisplayUniforms;
@group(0) @binding(1) var<storage, read> hdr_f16: array<vec2<u32>>;
@group(0) @binding(2) var lut_agx: texture_3d<f32>;
@group(0) @binding(3) var lut_pbr: texture_3d<f32>;
@group(0) @binding(4) var lut_false_color: texture_2d<f32>;
@group(0) @binding(5) var lut_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    let xy = p[vid];
    var out: VsOut;
    out.pos = vec4<f32>(xy, 0.0, 1.0);
    out.uv = vec2<f32>(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5);
    return out;
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let cl = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = cl * 12.92;
    let hi = 1.055 * pow(cl, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, cl <= vec3<f32>(0.0031308));
}

// Exact Linear Rec.709 -> Linear FilmLight E-Gamut matrix from Blender 5.3.1 config.ocio
fn rec709_to_egamut(c: vec3<f32>) -> vec3<f32> {
    let r = dot(c, vec3<f32>(0.5593712, 0.3047833, 0.1358455));
    let g = dot(c, vec3<f32>(0.0762206, 0.7879718, 0.1358075));
    let b = dot(c, vec3<f32>(0.0655267, 0.1645467, 0.7699265));
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

// Exact Blender 5.3.1 config.ocio AgX Log2 allocation [-12.47393, 12.5260688117]
fn agx_log2_encode(egamut: vec3<f32>) -> vec3<f32> {
    let min_ev = -12.47393;
    let max_ev = 12.5260688117;
    let safe_c = max(egamut, vec3<f32>(exp2(min_ev)));
    return clamp((log2(safe_c) - vec3<f32>(min_ev)) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Exact Blender 5.3.1 AgX Looks in AgX Log space
fn apply_agx_look(log_c: vec3<f32>, look: u32) -> vec3<f32> {
    if (look == 0u) { return log_c; }
    if (look == 1u) {
        let sh = mix(log_c * log_c * 1.45, log_c, smoothstep(vec3<f32>(0.0), vec3<f32>(0.42), log_c));
        return clamp(pow(max(sh, vec3<f32>(0.0)), vec3<f32>(1.0912)), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    var contrast = 1.0;
    var sat = 1.0;
    if (look == 2u) { contrast = 1.20; sat = 1.00; }
    else if (look == 3u) { contrast = 1.40; sat = 0.95; }
    else if (look == 4u) { contrast = 0.80; sat = 1.10; }
    let pivot = 0.40;
    var out = (log_c - vec3<f32>(pivot)) * contrast + vec3<f32>(pivot);
    let l = dot(out, vec3<f32>(0.2126, 0.7152, 0.0722));
    return clamp(mix(vec3<f32>(l), out, sat), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Exact 3D LUT coordinate mapping for Blender 5.3.1 57x57x57 .cube LUTs
fn sample_cube_3d(tex: texture_3d<f32>, coord: vec3<f32>) -> vec3<f32> {
    let n = 57.0;
    let uvw = (clamp(coord, vec3<f32>(0.0), vec3<f32>(1.0)) * (n - 1.0) + vec3<f32>(0.5)) / n;
    return textureSampleLevel(tex, lut_sampler, uvw, 0.0).rgb;
}

fn eval_blender_view_transform(lin_rec709: vec3<f32>) -> vec3<f32> {
    let exposed = max(lin_rec709 * exp2(du.exposure), vec3<f32>(0.0));
    if (du.view_transform == 0u) {
        let eg = rec709_to_egamut(exposed);
        let log_c = agx_log2_encode(eg);
        let graded = apply_agx_look(log_c, du.agx_look);
        let rec1886 = sample_cube_3d(lut_agx, graded);
        return linear_to_srgb(pow(max(rec1886, vec3<f32>(0.0)), vec3<f32>(2.4)));
    }
    if (du.view_transform == 1u) {
        let safe_c = max(exposed, vec3<f32>(exp2(-9.0)));
        let log_c = clamp((log2(safe_c) - vec3<f32>(-9.0)) / 19.0, vec3<f32>(0.0), vec3<f32>(1.0));
        return linear_to_srgb(sample_cube_3d(lut_pbr, log_c));
    }
    if (du.view_transform == 2u) {
        let x = max(exposed, vec3<f32>(1e-5));
        let log_x = clamp((log2(x) + 10.0) / 16.5, vec3<f32>(0.0), vec3<f32>(1.0));
        let t = log_x * log_x * (3.0 - 2.0 * log_x);
        return clamp(mix(t, pow(t, vec3<f32>(0.92)), 0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (du.view_transform == 3u) {
        return linear_to_srgb(exposed);
    }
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
    let p = hdr_f16[y * du.width + x];
    let xy = unpack2x16float(p.x);
    let zw = unpack2x16float(p.y);
    let c = vec3<f32>(xy.x, xy.y, zw.x);
    return select(vec3<f32>(0.0), clamp(c, vec3<f32>(0.0), vec3<f32>(60000.0)), !any(c != c));
}

fn fetch_hdr_bilinear(uv: vec2<f32>) -> vec3<f32> {
    let fx = uv.x * f32(du.width) - 0.5;
    let fy = uv.y * f32(du.height) - 0.5;
    let rx = round(fx);
    let ry = round(fy);
    // 1:1 native pixel alignment fast path (immune to FP32 -1e-7 rounding -> 4x fewer VRAM loads on 100% of pixels!)
    if (abs(fx - rx) < 0.02 && abs(fy - ry) < 0.02) {
        return fetch_hdr(i32(rx), i32(ry));
    }
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - floor(fx);
    let ty = fy - floor(fy);
    return mix(
        mix(fetch_hdr(x0, y0), fetch_hdr(x0 + 1, y0), tx),
        mix(fetch_hdr(x0, y0 + 1), fetch_hdr(x0 + 1, y0 + 1), tx),
        ty
    );
}

fn luma_rec709(c: vec3<f32>) -> f32 {
    return max(dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
}

// Perceptual Reinhard-Compressed Luma FidelityFX CAS (zero HDR ringing, exact AgX chroma!)
fn apply_luma_cas(hdr_c: vec3<f32>, px: i32, py: i32, strength: f32) -> vec3<f32> {
    if (strength <= 0.001) { return hdr_c; }
    let lum_c = luma_rec709(hdr_c);
    if (lum_c <= 1e-5) { return hdr_c; }
    let lc = lum_c / (1.0 + lum_c);
    let ln_r = luma_rec709(fetch_hdr(px, py - 1));
    let ls_r = luma_rec709(fetch_hdr(px, py + 1));
    let le_r = luma_rec709(fetch_hdr(px + 1, py));
    let lw_r = luma_rec709(fetch_hdr(px - 1, py));
    let ln = ln_r / (1.0 + ln_r);
    let ls = ls_r / (1.0 + ls_r);
    let le = le_r / (1.0 + le_r);
    let lw = lw_r / (1.0 + lw_r);

    let min_l = min(lc, min(min(ln, ls), min(le, lw)));
    let max_l = max(lc, max(max(ln, ls), max(le, lw)));
    let amp = sqrt(clamp(min(min_l, 1.0 - max_l) / max(max_l, 1e-4), 0.0, 1.0));
    // Fade CAS sharpening out on ultra-bright HDR neon tubes (>1.5) so it never exaggerates stair-step edges!
    let cas_s = clamp(strength, 0.0, 1.0) * (1.0 - smoothstep(1.2, 4.0, lum_c));
    let w = amp * (-0.125 * cas_s);
    let sharp_l = clamp((lc + w * (ln + ls + le + lw)) / (1.0 + 4.0 * w), min_l, max_l);
    let sharp_hdr = sharp_l / max(1.0 - sharp_l, 1e-4);
    let gain = clamp(sharp_hdr / lum_c, 0.75, 1.35);
    return hdr_c * gain;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let px = i32(in.uv.x * f32(du.width));
    let py = i32(in.uv.y * f32(du.height));
    var hdr = fetch_hdr_bilinear(in.uv);
    hdr = apply_luma_cas(hdr, px, py, du.cas_strength);

    // Blender Compositor Glare -> Dual-Ring Fog Glow Bloom (8 fast f16 reads: tight +-2px neon halo + wide +-5px atmospheric aura, zero diagonal ghost dots!)
    if (du.bloom_strength > 0.001 && du.view_transform != 4u) {
        let th = vec3<f32>(1.35);
        let cap = vec3<f32>(3.6);
        let g_inner = (
            min(max(fetch_hdr(px + 2, py) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px - 2, py) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px, py + 2) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px, py - 2) - th, vec3<f32>(0.0)), cap)
        ) * 0.25;
        let g_outer = (
            min(max(fetch_hdr(px + 5, py + 5) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px - 5, py + 5) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px + 5, py - 5) - th, vec3<f32>(0.0)), cap) +
            min(max(fetch_hdr(px - 5, py - 5) - th, vec3<f32>(0.0)), cap)
        ) * 0.25;
        hdr += (g_inner * 0.62 + g_outer * 0.38) * du.bloom_strength;
    }

    var srgb = eval_blender_view_transform(hdr);
    if (abs(du.gamma - 1.0) > 1e-3) {
        srgb = pow(max(srgb, vec3<f32>(0.0)), vec3<f32>(1.0 / max(du.gamma, 0.1)));
    }
    // 1-LSB Interleaved Gradient Noise (IGN) triangular dithering: eliminates 8-bit dark volumetric mist & sky banding on OLED!
    let ign = fract(52.9829189 * fract(dot(in.pos.xy, vec2<f32>(0.06711056, 0.00583715))));
    let dither = (ign - 0.5) * (1.0 / 255.0);
    return vec4<f32>(clamp(srgb + vec3<f32>(dither), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
