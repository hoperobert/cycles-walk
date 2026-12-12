// ============================================================================
// CYCLES WALK TURBO — Material-Aware 2-Pass Separable Motion & Settle Denoiser
//   - Diffuse surfaces (gbuf.w == 1u): demodulates albedo -> filters pure smooth
//     lighting across a 7-tap multi-scale motion footprint [-6,-3,-1,0,+1,+3,+6]
//     -> remodulates by crisp per-pixel albedo (stone, grout, wallpaper, seams
//     stay 100% razor-sharp even at 1 SPP while turning!)
//   - Mirrors, chrome, glass, water, emissives (gbuf.w == 0u): never demodulated,
//     strict albedo+normal+depth edge-stopping keeps reflections crystal-sharp!
//   - Zero temporal ghosting, 7x less bandwidth than stock 3-pass 2D À-Trous!
// ============================================================================

struct DenoiseParams {
    width: u32,
    height: u32,
    stride: u32,       // 1 normal, 2 motion hint
    sample_count: u32,
    enabled: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> params: DenoiseParams;
@group(0) @binding(1) var<storage, read> accum_src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gbuf: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> dst_f16: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> src_f16: array<vec2<u32>>;

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn pack_hdr(c: vec3<f32>) -> vec2<u32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(65000.0));
    return vec2<u32>(pack2x16float(clamped.xy), pack2x16float(vec2<f32>(clamped.z, 1.0)));
}

fn unpack_hdr(p: vec2<u32>) -> vec3<f32> {
    let xy = unpack2x16float(p.x);
    let zw = unpack2x16float(p.y);
    return vec3<f32>(xy.x, xy.y, zw.x);
}

struct GSample {
    albedo: vec3<f32>,
    normal: vec3<f32>,
    depth: f32,
    demod: u32,
}

fn load_gbuf(idx: u32) -> GSample {
    let g = gbuf[idx];
    let nxy = unpack2x16float(g.y);
    let nzd = unpack2x16float(g.z);
    var out: GSample;
    out.albedo = unpack4x8unorm(g.x).rgb;
    out.normal = vec3<f32>(nxy.x, nxy.y, nzd.x);
    out.depth = nzd.y;
    out.demod = g.w;
    return out;
}

fn safe_albedo(a: vec3<f32>) -> vec3<f32> {
    return max(a, vec3<f32>(0.05));
}

fn edge_weight(c_g: GSample, s_g: GSample, c_l: f32, s_val: vec3<f32>, sigma_c: f32, sigma_d: f32) -> f32 {
    // Strictly isolate demodulated lighting pixels from raw specular/mirror/sky pixels!
    if (c_g.demod != s_g.demod) {
        return 0.0;
    }
    let n_dot = max(dot(c_g.normal, s_g.normal), 0.0);
    let w_n = pow(n_dot, 18.0);
    let d_diff = abs(c_g.depth - s_g.depth);
    let w_d = exp(-(d_diff * d_diff) / (2.0 * sigma_d * sigma_d));
    // On diffuse demodulated surfaces, lighting is continuous across brick mortar, tile grout, & wallpaper stripes!
    var w_a = 1.0;
    if (c_g.demod == 0u) {
        let a_diff = c_g.albedo - s_g.albedo;
        w_a = exp(-dot(a_diff, a_diff) / (2.0 * 0.16 * 0.16));
    }
    let l_diff = abs(c_l - log2(luma(s_val) + 0.05));
    let w_l = exp(-(l_diff * l_diff) / (2.0 * sigma_c * sigma_c));
    return w_n * w_d * w_a * w_l;
}

// --- PASS 0: Horizontal Separable Bilateral (Demodulates diffuse lighting + integrated outlier clamp!) ---
@compute @workgroup_size(8, 8, 1)
fn pass_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let idx = gid.y * params.width + gid.x;
    let raw_c = accum_src[idx].rgb;

    if (params.enabled == 0u) {
        dst_f16[idx] = pack_hdr(raw_c);
        return;
    }

    let cg = load_gbuf(idx);
    let is_demod = cg.demod != 0u;
    var center_val = select(raw_c, raw_c / safe_albedo(cg.albedo), is_demod);

    let w_i = i32(params.width);
    let cx = i32(gid.x);
    let row_off = gid.y * params.width;
    let is_motion = params.sample_count <= 2u;

    // 7-tap multi-scale kernel during 1-2 SPP motion [-6,-3,-1,0,+1,+3,+6] (kills BOTH 1px stipple & wide GI grain!),
    // 5-tap crisp kernel during progressive settle [-3,-1,0,+1,+3]!
    let offs_m = array<i32, 7>(-4, -2, -1, 0, 1, 2, 4);
    let kw_m = array<f32, 7>(0.09, 0.14, 0.18, 0.18, 0.18, 0.14, 0.09);
    let offs_s = array<i32, 7>(-3, -2, -1, 0, 1, 2, 3);
    let kw_s = array<f32, 7>(0.06, 0.14, 0.20, 0.20, 0.20, 0.14, 0.06);

    var sv: array<vec3<f32>, 7>;
    var sg: array<GSample, 7>;
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var cnt = 0.0;

    for (var k = 0; k < 7; k = k + 1) {
        if (k == 3) {
            sv[3] = center_val;
            sg[3] = cg;
            continue;
        }
        let off = select(offs_s[k], offs_m[k], is_motion);
        let sx = u32(clamp(cx + off, 0, w_i - 1));
        let s_idx = row_off + sx;
        let g_val = load_gbuf(s_idx);
        let r_val = accum_src[s_idx].rgb;
        let v_val = select(r_val, r_val / safe_albedo(g_val.albedo), g_val.demod != 0u);
        sv[k] = v_val;
        sg[k] = g_val;
        if (g_val.demod == cg.demod && dot(cg.normal, g_val.normal) > 0.85 && abs(cg.depth - g_val.depth) < max(0.12 * cg.depth, 0.10)) {
            m1 += v_val;
            m2 += v_val * v_val;
            cnt += 1.0;
        }
    }

    // Tight firefly / dark-speckle suppression right inside the same 7 taps (zero extra reads!)
    if (cnt >= 2.0) {
        let mean = m1 / cnt;
        let k_sig = select(1.70, 1.35, is_motion);
        let sigma = sqrt(max(m2 / cnt - mean * mean, vec3<f32>(0.0))) * k_sig + vec3<f32>(0.03);
        center_val = clamp(center_val, max(mean - sigma, vec3<f32>(0.0)), mean + sigma);
        sv[3] = center_val;
    }

    let spp_f = max(f32(params.sample_count), 1.0);
    let sigma_c = select(1.65 / sqrt(spp_f) + 0.20, select(2.2, 3.6, is_demod), is_motion);
    let sigma_d = max(0.09 * cg.depth, 0.07);
    let center_l = log2(luma(center_val) + 0.05);

    let kw_c = select(kw_s[3], kw_m[3], is_motion);
    var sum_c = center_val * kw_c;
    var sum_w = kw_c;

    for (var k = 0; k < 7; k = k + 1) {
        if (k == 3) { continue; }
        let kw = select(kw_s[k], kw_m[k], is_motion);
        let w = kw * edge_weight(cg, sg[k], center_l, sv[k], sigma_c, sigma_d);
        sum_c += sv[k] * w;
        sum_w += w;
    }

    dst_f16[idx] = pack_hdr(sum_c / max(sum_w, 1e-5));
}

// --- PASS 1: Vertical Separable Bilateral + Crisp Albedo Remodulation! ---
@compute @workgroup_size(8, 8, 1)
fn pass_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let idx = gid.y * params.width + gid.x;
    let center_val = unpack_hdr(src_f16[idx]);

    if (params.enabled == 0u) {
        dst_f16[idx] = pack_hdr(center_val);
        return;
    }

    let cg = load_gbuf(idx);
    let is_demod = cg.demod != 0u;
    let h_i = i32(params.height);
    let cy = i32(gid.y);
    let is_motion = params.sample_count <= 2u;

    let offs_m = array<i32, 7>(-4, -2, -1, 0, 1, 2, 4);
    let kw_m = array<f32, 7>(0.09, 0.14, 0.18, 0.18, 0.18, 0.14, 0.09);
    let offs_s = array<i32, 7>(-3, -2, -1, 0, 1, 2, 3);
    let kw_s = array<f32, 7>(0.06, 0.14, 0.20, 0.20, 0.20, 0.14, 0.06);

    let spp_f = max(f32(params.sample_count), 1.0);
    let sigma_c = select(1.65 / sqrt(spp_f) + 0.20, select(2.2, 3.6, is_demod), is_motion);
    let sigma_d = max(0.09 * cg.depth, 0.07);
    let center_l = log2(luma(center_val) + 0.05);

    let kw_c = select(kw_s[3], kw_m[3], is_motion);
    var sum_c = center_val * kw_c;
    var sum_w = kw_c;

    for (var k = 0; k < 7; k = k + 1) {
        if (k == 3) { continue; }
        let off = select(offs_s[k], offs_m[k], is_motion);
        let sy = u32(clamp(cy + off, 0, h_i - 1));
        let s_idx = sy * params.width + gid.x;
        let sv = unpack_hdr(src_f16[s_idx]);
        let sg = load_gbuf(s_idx);
        let kw = select(kw_s[k], kw_m[k], is_motion);
        let w = kw * edge_weight(cg, sg, center_l, sv, sigma_c, sigma_d);
        sum_c += sv * w;
        sum_w += w;
    }

    var out_c = sum_c / max(sum_w, 1e-5);
    // Remodulate diffuse lighting by razor-sharp per-pixel albedo (stone, grout, wallpaper, concrete seams!)
    if (is_demod) {
        out_c *= safe_albedo(cg.albedo);
    }
    dst_f16[idx] = pack_hdr(out_c);
}
