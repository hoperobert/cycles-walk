// ============================================================================
// Edge-Preserving À-Trous Wavelet Denoiser + 3x3 Firefly/Black-Speckle Clamp
// Guided by Cycles RGB_ALBEDO_NORMAL AOVs so concrete panel seams, tie-rod holes,
// and thin black steel railings stay razor-sharp with ZERO salt-and-pepper noise!
// ============================================================================

struct DenoiseParams {
    width: u32,
    height: u32,
    step_size: u32,
    sample_count: u32,
    enabled: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> params: DenoiseParams;
@group(0) @binding(1) var<storage, read> src_rad: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> albedo_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> normal_buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst_rad: array<vec4<f32>>;

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let idx = gid.y * params.width + gid.x;
    var center_c = src_rad[idx].rgb;

    if (params.enabled == 0u) {
        dst_rad[idx] = vec4<f32>(center_c, 1.0);
        return;
    }

    let center_a = albedo_buf[idx].rgb;
    let center_nd = normal_buf[idx];
    let center_n = center_nd.xyz;
    let center_d = center_nd.w;

    let w_i = i32(params.width);
    let h_i = i32(params.height);
    let cx = i32(gid.x);
    let cy = i32(gid.y);

    // Step 1 pre-filter: SVGF-style 3x3 neighborhood outlier suppression
    if (params.step_size == 1u) {
        var m1 = vec3<f32>(0.0);
        var m2 = vec3<f32>(0.0);
        var cnt = 0.0;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let sy = clamp(cy + dy, 0, h_i - 1);
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                if (dx == 0 && dy == 0) { continue; }
                let sx = clamp(cx + dx, 0, w_i - 1);
                let s_idx = u32(sy) * params.width + u32(sx);
                let snd = normal_buf[s_idx];
                if (dot(center_n, snd.xyz) > 0.85 && abs(center_d - snd.w) < max(0.12 * center_d, 0.10)) {
                    let sc = src_rad[s_idx].rgb;
                    m1 += sc;
                    m2 += sc * sc;
                    cnt += 1.0;
                }
            }
        }
        if (cnt >= 3.0) {
            let mean = m1 / cnt;
            let variance = max(m2 / cnt - mean * mean, vec3<f32>(0.0));
            let sigma = sqrt(variance) * 1.65 + vec3<f32>(0.025);
            center_c = clamp(center_c, max(mean - sigma, vec3<f32>(0.0)), mean + sigma);
        }
    }

    let spp_f = max(f32(params.sample_count), 1.0);
    let sigma_c = 1.65 / sqrt(spp_f) + 0.22;
    let sigma_n = 0.12;
    let sigma_a = 0.18;
    let sigma_d = max(0.08 * center_d, 0.06);

    let kw = array<f32, 3>(0.25, 0.5, 0.25);

    var sum_c = vec3<f32>(0.0);
    var sum_w = 0.0;
    let step = i32(params.step_size);
    let center_l = log2(luma(center_c) + 0.05);

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let sy = clamp(cy + dy * step, 0, h_i - 1);
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let sx = clamp(cx + dx * step, 0, w_i - 1);
            let s_idx = u32(sy) * params.width + u32(sx);

            let sc = select(src_rad[s_idx].rgb, center_c, dx == 0 && dy == 0);
            let sa = albedo_buf[s_idx].rgb;
            let snd = normal_buf[s_idx];

            let w_k = kw[dx + 1] * kw[dy + 1];

            let n_dot = max(dot(center_n, snd.xyz), 0.0);
            let w_n = pow(n_dot, 24.0) * exp(-max(1.0 - n_dot, 0.0) / sigma_n);

            let d_diff = abs(center_d - snd.w);
            let w_d = exp(-(d_diff * d_diff) / (2.0 * sigma_d * sigma_d));

            let a_diff = length(center_a - sa);
            let w_a = exp(-(a_diff * a_diff) / (2.0 * sigma_a * sigma_a));

            let l_diff = abs(center_l - log2(luma(sc) + 0.05));
            let w_l = exp(-(l_diff * l_diff) / (2.0 * sigma_c * sigma_c));

            let weight = w_k * w_n * w_d * w_a * w_l;
            sum_c += sc * weight;
            sum_w += weight;
        }
    }

    let denoised = sum_c / max(sum_w, 1e-6);
    let blend = clamp(1.0 - (spp_f - 80.0) / 140.0, 0.0, 1.0);
    dst_rad[idx] = vec4<f32>(mix(center_c, denoised, blend), 1.0);
}
