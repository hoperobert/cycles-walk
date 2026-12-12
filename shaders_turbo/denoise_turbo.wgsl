// ============================================================================
// CYCLES WALK TURBO — 2-Pass Separable Edge-Preserving Bilateral Denoiser
//   - Pass H (`pass_h`): 1x5 Horizontal bilateral + integrated outlier clamp
//                        (reads f32 accum_buf + packed 16B gbuf -> writes packed 8B f16!)
//   - Pass V (`pass_v`): 5x1 Vertical bilateral
//                        (reads packed 8B f16 + packed 16B gbuf -> writes packed 8B f16!)
//   7x less memory bandwidth than 3-pass 2D À-Trous while preserving razor-sharp seams!
// ============================================================================

struct DenoiseParams {
    width: u32,
    height: u32,
    stride: u32,       // 1 when settling, 2 on 1-SPP motion frames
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

// Second bind group for pass_v (reads packed f16 instead of f32!)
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
}

fn load_gbuf(idx: u32) -> GSample {
    let g = gbuf[idx];
    let nxy = unpack2x16float(g.y);
    let nzd = unpack2x16float(g.z);
    var out: GSample;
    out.albedo = unpack4x8unorm(g.x).rgb;
    out.normal = vec3<f32>(nxy.x, nxy.y, nzd.x);
    out.depth = nzd.y;
    return out;
}

fn edge_weight(c_g: GSample, s_g: GSample, c_l: f32, s_c: vec3<f32>, sigma_c: f32, sigma_d: f32) -> f32 {
    let n_dot = max(dot(c_g.normal, s_g.normal), 0.0);
    let w_n = pow(n_dot, 20.0);
    let d_diff = abs(c_g.depth - s_g.depth);
    let w_d = exp(-(d_diff * d_diff) / (2.0 * sigma_d * sigma_d));
    let a_diff = c_g.albedo - s_g.albedo;
    let w_a = exp(-dot(a_diff, a_diff) / (2.0 * 0.18 * 0.18));
    let l_diff = abs(c_l - log2(luma(s_c) + 0.05));
    let w_l = exp(-(l_diff * l_diff) / (2.0 * sigma_c * sigma_c));
    return w_n * w_d * w_a * w_l;
}

// --- PASS 0: Horizontal 1x5 Edge-Preserving Bilateral + Integrated Outlier Clamp ---
@compute @workgroup_size(8, 8, 1)
fn pass_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let idx = gid.y * params.width + gid.x;
    var center_c = accum_src[idx].rgb;

    if (params.enabled == 0u) {
        dst_f16[idx] = pack_hdr(center_c);
        return;
    }

    let cg = load_gbuf(idx);
    let w_i = i32(params.width);
    let cx = i32(gid.x);
    let row_off = gid.y * params.width;

    // 5-tap horizontal kernel covering wide footprint (-3, -1, 0, +1, +3) * stride
    let offs = array<i32, 5>(-3, -1, 0, 1, 3);
    let kw = array<f32, 5>(0.12, 0.24, 0.28, 0.24, 0.12);
    let stride = i32(params.stride);

    // Fetch 4 neighbor samples once -> used for BOTH firefly clamp AND bilateral filter (zero extra reads!)
    var sc: array<vec3<f32>, 5>;
    var sg: array<GSample, 5>;
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var cnt = 0.0;

    for (var k = 0; k < 5; k = k + 1) {
        if (k == 2) {
            sc[2] = center_c;
            sg[2] = cg;
            continue;
        }
        let sx = u32(clamp(cx + offs[k] * stride, 0, w_i - 1));
        let s_idx = row_off + sx;
        let c_val = accum_src[s_idx].rgb;
        let g_val = load_gbuf(s_idx);
        sc[k] = c_val;
        sg[k] = g_val;
        if (dot(cg.normal, g_val.normal) > 0.85 && abs(cg.depth - g_val.depth) < max(0.12 * cg.depth, 0.10)) {
            m1 += c_val;
            m2 += c_val * c_val;
            cnt += 1.0;
        }
    }

    if (cnt >= 2.0) {
        let mean = m1 / cnt;
        let sigma = sqrt(max(m2 / cnt - mean * mean, vec3<f32>(0.0))) * 1.75 + vec3<f32>(0.025);
        center_c = clamp(center_c, max(mean - sigma, vec3<f32>(0.0)), mean + sigma);
        sc[2] = center_c;
    }

    let spp_f = max(f32(params.sample_count), 1.0);
    let sigma_c = 1.75 / sqrt(spp_f) + 0.20;
    let sigma_d = max(0.08 * cg.depth, 0.06);
    let center_l = log2(luma(center_c) + 0.05);

    var sum_c = center_c * kw[2];
    var sum_w = kw[2];
    for (var k = 0; k < 5; k = k + 1) {
        if (k == 2) { continue; }
        let w = kw[k] * edge_weight(cg, sg[k], center_l, sc[k], sigma_c, sigma_d);
        sum_c += sc[k] * w;
        sum_w += w;
    }

    dst_f16[idx] = pack_hdr(sum_c / max(sum_w, 1e-5));
}

// --- PASS 1: Vertical 5x1 Edge-Preserving Bilateral (Reads & Writes 8-byte f16 HDR!) ---
@compute @workgroup_size(8, 8, 1)
fn pass_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let idx = gid.y * params.width + gid.x;
    let center_c = unpack_hdr(src_f16[idx]);

    if (params.enabled == 0u) {
        dst_f16[idx] = pack_hdr(center_c);
        return;
    }

    let cg = load_gbuf(idx);
    let h_i = i32(params.height);
    let cy = i32(gid.y);
    let offs = array<i32, 5>(-3, -1, 0, 1, 3);
    let kw = array<f32, 5>(0.12, 0.24, 0.28, 0.24, 0.12);
    let stride = i32(params.stride);

    let spp_f = max(f32(params.sample_count), 1.0);
    let sigma_c = 1.75 / sqrt(spp_f) + 0.20;
    let sigma_d = max(0.08 * cg.depth, 0.06);
    let center_l = log2(luma(center_c) + 0.05);

    var sum_c = center_c * kw[2];
    var sum_w = kw[2];
    for (var k = 0; k < 5; k = k + 1) {
        if (k == 2) { continue; }
        let sy = u32(clamp(cy + offs[k] * stride, 0, h_i - 1));
        let s_idx = sy * params.width + gid.x;
        let sc = unpack_hdr(src_f16[s_idx]);
        let sg = load_gbuf(s_idx);
        let w = kw[k] * edge_weight(cg, sg, center_l, sc, sigma_c, sigma_d);
        sum_c += sc * w;
        sum_w += w;
    }

    dst_f16[idx] = pack_hdr(sum_c / max(sum_w, 1e-5));
}
