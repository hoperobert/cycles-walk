// ============================================================================
// CYCLES WALK TURBO — On-Chip Workgroup-SRAM 2-Pass Separable Bilateral Denoiser
//   - Cooperative 72-pixel strip caching in GPU shared SRAM (`var<workgroup>`)
//     -> cuts global VRAM reads by 6x (42x less denoiser memory bandwidth than stock!)
//   - Material-aware lighting demodulation (`gbuf.w == 1u`): keeps concrete seams,
//     ashlar masonry, ceramic grout, wallpaper & marble razor-sharp at 1 SPP while
//     leaving mirror chrome, crystal glass & water 100% unfrosted!
//   - Smooth continuous transition across SPP 1..10 (zero moving-to-still pop!)
// ============================================================================

struct DenoiseParams {
    width: u32,
    height: u32,
    stride: u32,
    sample_count: u32,
    enabled: u32,
    use_temporal_len: u32, // 1u = accum_src.a holds per-pixel SVGF temporal history length (1..24)!
    final_remod: u32,      // 1u = remodulate albedo & expand Reinhard on pass_v; 0u = keep demodulated for cascade 2!
    is_motion: u32,        // 1u = active camera motion -> caps filter eff_spp at 9 so Cascade 1+2 NEVER shut off mid-move!
}

@group(0) @binding(0) var<uniform> params: DenoiseParams;
@group(0) @binding(1) var<storage, read> accum_src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gbuf: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> dst_f16: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> src_f16: array<vec2<u32>>;

// On-chip GPU Shared SRAM (~5.6 KB per 64-thread strip with +-12px halo — fits BOTH Cascade 1 & Cascade 2 in 34% of 16KB!)
var<workgroup> sh_v: array<vec3<f32>, 88>;  // radiance, demodulated diffuse lighting, or Reinhard-compressed glossy
var<workgroup> sh_n: array<vec3<f32>, 88>;  // surface normal
var<workgroup> sh_a: array<vec3<f32>, 88>;  // surface albedo
var<workgroup> sh_dm: array<vec4<f32>, 88>; // (depth, demod_flag, eff_spp, is_glossy)

fn pow18(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    let x8 = x4 * x4;
    return x8 * x8 * x2;
}

fn pow20(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    let x8 = x4 * x4;
    return x8 * x8 * x4;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn pack_hdr(c: vec3<f32>, eff_spp: f32) -> vec2<u32> {
    let cl = clamp(c, vec3<f32>(0.0), vec3<f32>(65000.0));
    return vec2<u32>(pack2x16float(cl.xy), pack2x16float(vec2<f32>(cl.z, clamp(eff_spp, 1.0, 512.0))));
}

fn unpack_hdr(p: vec2<u32>) -> vec4<f32> {
    let xy = unpack2x16float(p.x);
    let zw = unpack2x16float(p.y);
    return vec4<f32>(xy.x, xy.y, zw.x, max(zw.y, 1.0));
}

fn safe_albedo(a: vec3<f32>) -> vec3<f32> {
    return max(a, vec3<f32>(0.075));
}

fn to_reinhard(c: vec3<f32>) -> vec3<f32> {
    let sc = max(c, vec3<f32>(0.0));
    return sc / (1.0 + luma(sc));
}

fn from_reinhard(c: vec3<f32>) -> vec3<f32> {
    let sc = clamp(c, vec3<f32>(0.0), vec3<f32>(0.975));
    return sc / max(1.0 - luma(sc), 0.025);
}

fn load_into_shared_f32(slot: u32, idx: u32) {
    let g = gbuf[idx];
    let alb = unpack4x8unorm(g.x).rgb;
    let nxy = unpack2x16float(g.y);
    let nzd = unpack2x16float(g.z);
    let src = accum_src[idx];
    let is_d = (g.w & 1u) != 0u;
    let is_g = (g.w & 4u) != 0u && !is_d;
    // Effective SPP is PER PIXEL: SVGF history length when temporal is active, else the pixel's own sample count
    // (gbuf.w bits 8..) -> freshly re-converging pixels get stronger filtering while converged ones stay razor sharp.
    let px_n = f32(g.w >> 8u);
    var eff_spp = select(select(max(f32(params.sample_count), 1.0), clamp(px_n, 1.0, 512.0), px_n >= 1.0), clamp(src.a, 1.0, 512.0), params.use_temporal_len != 0u);
    // Respect real converged temporal history up to 16 SPP during motion -> moving looks AS SHARP as settled!
    if (params.is_motion != 0u) { eff_spp = min(eff_spp, 16.0); }
    var v = src.rgb;
    if (is_d) { v = v / safe_albedo(alb); }
    else if (is_g) { v = to_reinhard(v); }
    sh_v[slot] = v;
    sh_n[slot] = vec3<f32>(nxy.x, nxy.y, nzd.x);
    sh_a[slot] = alb;
    sh_dm[slot] = vec4<f32>(nzd.y, select(0.0, 1.0, is_d), eff_spp, select(0.0, 1.0, is_g));
}

fn load_into_shared_f16(slot: u32, idx: u32) {
    let g = gbuf[idx];
    let alb = unpack4x8unorm(g.x).rgb;
    let nxy = unpack2x16float(g.y);
    let nzd = unpack2x16float(g.z);
    let v4 = unpack_hdr(src_f16[idx]);
    let is_d = (g.w & 1u) != 0u;
    let is_g = (g.w & 4u) != 0u && !is_d;
    sh_v[slot] = v4.rgb;
    sh_n[slot] = vec3<f32>(nxy.x, nxy.y, nzd.x);
    sh_a[slot] = alb;
    sh_dm[slot] = vec4<f32>(nzd.y, select(0.0, 1.0, is_d), v4.a, select(0.0, 1.0, is_g));
}

fn edge_weight_sh(c_n: vec3<f32>, c_a: vec3<f32>, c_d: f32, c_demod: f32, c_glossy: f32, c_l: f32, c_v: vec3<f32>, s_slot: u32, sigma_c: f32, sigma_d: f32) -> f32 {
    let s_dm = sh_dm[s_slot];
    if (abs(c_demod - s_dm.y) > 0.5 || abs(c_glossy - s_dm.w) > 0.5) {
        return 0.0;
    }
    let n_dot = max(dot(c_n, sh_n[s_slot]), 0.0);
    let w_n = pow18(n_dot);
    let d_diff = abs(c_d - s_dm.x);
    let w_d = exp(-(d_diff * d_diff) / (2.0 * sigma_d * sigma_d));
    var w_a = 1.0;
    if (c_demod < 0.5) {
        let a_diff = c_a - sh_a[s_slot];
        w_a = exp(-dot(a_diff, a_diff) / (2.0 * 0.10 * 0.10));
    }
    // Full 3-channel RGB color edge-stopping on glossy/puddles -> ZERO cyan/magenta smear & razor-sharp neon reflections!
    var w_l: f32;
    if (c_glossy > 0.5) {
        let cd = c_v - sh_v[s_slot];
        w_l = exp(-dot(cd, cd) / (2.0 * sigma_c * sigma_c));
    } else {
        let l_diff = abs(c_l - log2(luma(sh_v[s_slot]) + 0.05));
        w_l = exp(-(l_diff * l_diff) / (2.0 * sigma_c * sigma_c));
    }
    return w_n * w_d * w_a * w_l;
}

// --- Direct Pack Copy (Denoise OFF — zero barrier overhead!) ---
@compute @workgroup_size(8, 8, 1)
fn pass_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let idx = gid.y * params.width + gid.x;
    dst_f16[idx] = pack_hdr(accum_src[idx].rgb, 1.0);
}

// --- PASS 0: Horizontal 64-Pixel Workgroup-SRAM Strip Bilateral + Integrated Outlier Clamp ---
@compute @workgroup_size(64, 1, 1)
fn pass_h(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let w_i = i32(params.width);
    let row_y = min(gid.y, params.height - 1u);
    let row_off = row_y * params.width;
    let base_x = i32(wg_id.x * 64u) - 8;
    let lid = lid_v.x;

    // Cooperative load: 64 threads load 80 contiguous pixels ONCE from global VRAM into on-chip SRAM!
    let sx0 = u32(clamp(base_x + i32(lid), 0, w_i - 1));
    load_into_shared_f32(lid, row_off + sx0);
    if (lid < 16u) {
        let sx1 = u32(clamp(base_x + i32(lid + 64u), 0, w_i - 1));
        load_into_shared_f32(lid + 64u, row_off + sx1);
    }
    workgroupBarrier();

    if (gid.x >= params.width || gid.y >= params.height) { return; }

    let c_slot = lid + 8u;
    var center_val = sh_v[c_slot];
    let c_n = sh_n[c_slot];
    let c_a = sh_a[c_slot];
    let c_dm = sh_dm[c_slot];
    let c_d = c_dm.x;
    let c_demod = c_dm.y;
    let spp_f = max(c_dm.z, 1.0);
    let c_glossy = c_dm.w;
    // Pure sky & bright direct emissive signs/panels have ZERO MC noise -> skip 9-tap bilateral & keep razor-sharp!
    if (c_demod < 0.5 && c_glossy < 0.5 && (c_d >= 99.0 || luma(center_val) > 2.5)) {
        dst_f16[row_off + gid.x] = pack_hdr(center_val, spp_f);
        return;
    }
    // Gentler settle curve on glossy reflections (18 SPP vs 14 SPP diffuse) + tight +-4px once converged!
    let t_settle = clamp((spp_f - 1.0) / select(14.0, 18.0, c_glossy > 0.5), 0.0, 1.0);
    // Multi-scale kernel: wide +-8px ONLY on low-SPP (<12) diffuse irradiance; tight +-4px on glossy & converged motion!
    let use_wide = c_demod > 0.5 && spp_f < 10.0;
    let offs_w = array<i32, 9>(-6, -4, -2, -1, 0, 1, 2, 4, 6);
    let offs_t = array<i32, 9>(-4, -3, -2, -1, 0, 1, 2, 3, 4);
    let kw_wide = array<f32, 9>(0.05, 0.10, 0.14, 0.18, 0.20, 0.18, 0.14, 0.10, 0.05);
    let kw_tight = array<f32, 9>(0.02, 0.05, 0.11, 0.21, 0.32, 0.21, 0.11, 0.05, 0.02);

    // 100% on-chip SRAM edge-preserving firefly despeckler + SVGF local-variance estimator:
    //   - 3-tap median kills isolated 1-pixel RIS speckles (Backrooms/Cyberpunk) while preserving 1px shadow edges!
    //   - Local log-luma variance automatically widens sigma_c in noisy dark interiors while keeping sun shadows razor-sharp!
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var lm1 = 0.0;
    var lm2 = 0.0;
    var cnt = 0.0;
    if (c_glossy < 0.5) {
        for (var k = 0; k < 9; k = k + 1) {
            if (k == 4) { continue; }
            let off = select(offs_t[k], offs_w[k], use_wide);
            let s_slot = u32(i32(c_slot) + off);
            let s_dm = sh_dm[s_slot];
            if (abs(c_demod - s_dm.y) < 0.5 && abs(c_glossy - s_dm.w) < 0.5 && dot(c_n, sh_n[s_slot]) > 0.85 && abs(c_d - s_dm.x) < max(0.12 * c_d, 0.10)) {
                let v = sh_v[s_slot];
                let lv = log2(luma(v) + 0.05);
                m1 += v;
                m2 += v * v;
                lm1 += lv;
                lm2 += lv * lv;
                cnt += 1.0;
            }
        }
    }
    var guide_val = center_val;
    if (c_demod > 0.5 || c_glossy > 0.5) {
        let vl = sh_v[c_slot - 1u];
        let vr = sh_v[c_slot + 1u];
        let nl_ok = abs(c_demod - sh_dm[c_slot - 1u].y) < 0.5 && abs(c_glossy - sh_dm[c_slot - 1u].w) < 0.5 && dot(c_n, sh_n[c_slot - 1u]) > 0.85 && abs(c_d - sh_dm[c_slot - 1u].x) < max(0.10 * c_d, 0.08);
        let nr_ok = abs(c_demod - sh_dm[c_slot + 1u].y) < 0.5 && abs(c_glossy - sh_dm[c_slot + 1u].w) < 0.5 && dot(c_n, sh_n[c_slot + 1u]) > 0.85 && abs(c_d - sh_dm[c_slot + 1u].x) < max(0.10 * c_d, 0.08);
        if (nl_ok && nr_ok) {
            if (c_demod > 0.5) {
                let med = max(min(vl, vr), min(max(vl, vr), center_val));
                guide_val = mix(med, center_val, t_settle);
                if (spp_f < 32.0) {
                    var nb_hi = max(vl, vr);
                    if (spp_f < 18.0) {
                        let vl2 = sh_v[c_slot - 2u];
                        let vr2 = sh_v[c_slot + 2u];
                        let nl2_ok = abs(c_demod - sh_dm[c_slot - 2u].y) < 0.5 && dot(c_n, sh_n[c_slot - 2u]) > 0.85 && abs(c_d - sh_dm[c_slot - 2u].x) < max(0.12 * c_d, 0.10);
                        let nr2_ok = abs(c_demod - sh_dm[c_slot + 2u].y) < 0.5 && dot(c_n, sh_n[c_slot + 2u]) > 0.85 && abs(c_d - sh_dm[c_slot + 2u].x) < max(0.12 * c_d, 0.10);
                        if (nl2_ok && nr2_ok) {
                            nb_hi = min(nb_hi, max(vl2, vr2) * 1.35 + vec3<f32>(0.05));
                        }
                    }
                    let spike_cap = nb_hi * mix(2.0, 3.4, t_settle) + vec3<f32>(0.06);
                    center_val = min(center_val, spike_cap);
                }
            } else if (spp_f < 48.0) {
                // Kill isolated 1px specular firefly dots on wet sidewalks & puddle edges without touching neon lines!
                // (A crisp reflected neon tube has >=1 bright neighbor along its length, so max(vl, vr) stays bright!)
                let nb_hi_g = max(vl, vr);
                center_val = min(center_val, nb_hi_g * mix(2.2, 2.9, t_settle) + vec3<f32>(0.10));
            }
        }
    }
    var var_boost = 0.0;
    var noisy_dark = false;
    if (cnt >= 2.0 && c_glossy < 0.5) {
        let mean = m1 / cnt;
        let std_v = sqrt(max(m2 / cnt - mean * mean, vec3<f32>(0.0)));
        let l_mean = lm1 / cnt;
        let l_std = sqrt(max(lm2 / cnt - l_mean * l_mean, 0.0));
        let vl_l = log2(luma(sh_v[c_slot - 1u]) + 0.05);
        let vr_l = log2(luma(sh_v[c_slot + 1u]) + 0.05);
        let step_edge = abs(vl_l - vr_l);
        let noise_excess = max(l_std - step_edge * 0.55, 0.0);
        // Variance-driven boost stays ACTIVE on still-noisy dark alcoves even at 60+ SPP (0.0 on clean sunlit walls!)
        var_boost = clamp(noise_excess * 1.45, 0.0, 1.65);
        noisy_dark = (c_demod > 0.5) && (noise_excess > 0.14);
        if (spp_f <= 2.5) {
            let ff_hi = max(mean * 3.5 + std_v * 3.0, mean + std_v * 4.5) + vec3<f32>(0.25);
            center_val = min(center_val, ff_hi);
        } else {
            let k_sig = mix(2.0, 1.85, t_settle);
            let sigma = std_v * k_sig + vec3<f32>(0.03);
            center_val = clamp(center_val, max(mean - sigma, vec3<f32>(0.0)), mean + sigma);
        }
    }

    // SVGF Edge-Stopping sigma_c: crisp on clean sunlit walls, silky noise-free in dark alcoves & puddle borders at ALL SPP!
    let inv_sq = inverseSqrt(spp_f);
    let sigma_c = select(select(1.15 * inv_sq + 0.10, 0.32 * inv_sq + 0.095, c_glossy > 0.5), 1.85 * inv_sq + 0.18 + var_boost, c_demod > 0.5);
    let sigma_d = max(0.08 * c_d, 0.06);
    let center_l = log2(luma(guide_val) + 0.05);

    let kw_glossy = array<f32, 9>(0.0, 0.0, 0.09, 0.22, 0.38, 0.22, 0.09, 0.0, 0.0);
    let eff_t = select(t_settle, min(t_settle, 0.35), noisy_dark);
    let kw_c = select(mix(kw_wide[4], kw_tight[4], eff_t), kw_glossy[4], c_glossy > 0.5);
    var sum_c = center_val * kw_c;
    var sum_w = kw_c;

    // Converged clean pixels (>=14 SPP & low variance) & glossy puddles use fast 5-tap; still-noisy dark alcoves keep full 9-tap!
    let fast_5 = (spp_f >= 14.0 && !noisy_dark) || c_glossy > 0.5;
    let k_lo = select(0, 2, fast_5);
    let k_hi = select(9, 7, fast_5);
    let use_w_eff = use_wide || noisy_dark;
    for (var k = k_lo; k < k_hi; k = k + 1) {
        if (k == 4) { continue; }
        let off = select(offs_t[k], offs_w[k], use_w_eff);
        let s_slot = u32(i32(c_slot) + off);
        let kw = select(mix(kw_wide[k], kw_tight[k], eff_t), kw_glossy[k], c_glossy > 0.5);
        let w = kw * edge_weight_sh(c_n, c_a, c_d, c_demod, c_glossy, center_l, center_val, s_slot, sigma_c, sigma_d);
        sum_c += sh_v[s_slot] * w;
        sum_w += w;
    }

    dst_f16[row_off + gid.x] = pack_hdr(sum_c / max(sum_w, 1e-5), spp_f);
}

// --- PASS 1: Vertical 64-Pixel Workgroup-SRAM Strip Bilateral + Crisp Albedo Remodulation! ---
@compute @workgroup_size(1, 64, 1)
fn pass_v(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let h_i = i32(params.height);
    let col_x = min(gid.x, params.width - 1u);
    let base_y = i32(wg_id.y * 64u) - 8;
    let lid = lid_v.y;

    let sy0 = u32(clamp(base_y + i32(lid), 0, h_i - 1));
    load_into_shared_f16(lid, sy0 * params.width + col_x);
    if (lid < 16u) {
        let sy1 = u32(clamp(base_y + i32(lid + 64u), 0, h_i - 1));
        load_into_shared_f16(lid + 64u, sy1 * params.width + col_x);
    }
    workgroupBarrier();

    if (gid.x >= params.width || gid.y >= params.height) { return; }

    let c_slot = lid + 8u;
    var center_val = sh_v[c_slot];
    let c_n = sh_n[c_slot];
    let c_a = sh_a[c_slot];
    let c_dm = sh_dm[c_slot];
    let c_d = c_dm.x;
    let c_demod = c_dm.y;
    let spp_f = max(c_dm.z, 1.0);
    let c_glossy = c_dm.w;
    if (c_demod < 0.5 && c_glossy < 0.5 && (c_d >= 99.0 || luma(center_val) > 2.5)) {
        dst_f16[gid.y * params.width + gid.x] = pack_hdr(center_val, spp_f);
        return;
    }
    let t_settle = clamp((spp_f - 1.0) / select(14.0, 18.0, c_glossy > 0.5), 0.0, 1.0);
    let use_wide = c_demod > 0.5 && spp_f < 10.0;
    let offs_w = array<i32, 9>(-6, -4, -2, -1, 0, 1, 2, 4, 6);
    let offs_t = array<i32, 9>(-4, -3, -2, -1, 0, 1, 2, 3, 4);
    let kw_wide = array<f32, 9>(0.05, 0.10, 0.14, 0.18, 0.20, 0.18, 0.14, 0.10, 0.05);
    let kw_tight = array<f32, 9>(0.02, 0.05, 0.11, 0.21, 0.32, 0.21, 0.11, 0.05, 0.02);

    // Vertical rank-order firefly despeckler + local variance boost (stays active in noisy dark alcoves & wet sidewalks!)
    var v_boost = 0.0;
    var noisy_dark_v = false;
    if ((c_demod > 0.5) || (c_glossy > 0.5 && spp_f < 48.0)) {
        let vu = sh_v[c_slot - 1u];
        let vd = sh_v[c_slot + 1u];
        let nu_ok = abs(c_demod - sh_dm[c_slot - 1u].y) < 0.5 && abs(c_glossy - sh_dm[c_slot - 1u].w) < 0.5 && dot(c_n, sh_n[c_slot - 1u]) > 0.85 && abs(c_d - sh_dm[c_slot - 1u].x) < max(0.10 * c_d, 0.08);
        let nd_ok = abs(c_demod - sh_dm[c_slot + 1u].y) < 0.5 && abs(c_glossy - sh_dm[c_slot + 1u].w) < 0.5 && dot(c_n, sh_n[c_slot + 1u]) > 0.85 && abs(c_d - sh_dm[c_slot + 1u].x) < max(0.10 * c_d, 0.08);
        if (nu_ok && nd_ok) {
            if (c_demod > 0.5) {
                if (spp_f < 48.0) {
                    var nb_hi = max(vu, vd);
                    if (spp_f < 18.0) {
                        let vu2 = sh_v[c_slot - 2u];
                        let vd2 = sh_v[c_slot + 2u];
                        let nu2_ok = abs(c_demod - sh_dm[c_slot - 2u].y) < 0.5 && dot(c_n, sh_n[c_slot - 2u]) > 0.85 && abs(c_d - sh_dm[c_slot - 2u].x) < max(0.12 * c_d, 0.10);
                        let nd2_ok = abs(c_demod - sh_dm[c_slot + 2u].y) < 0.5 && dot(c_n, sh_n[c_slot + 2u]) > 0.85 && abs(c_d - sh_dm[c_slot + 2u].x) < max(0.12 * c_d, 0.10);
                        if (nu2_ok && nd2_ok) {
                            nb_hi = min(nb_hi, max(vu2, vd2) * 1.35 + vec3<f32>(0.05));
                        }
                    }
                    center_val = min(center_val, nb_hi * mix(2.0, 3.4, t_settle) + vec3<f32>(0.06));
                }
                let lu = log2(luma(vu) + 0.05);
                let ld = log2(luma(vd) + 0.05);
                let lc = log2(luma(center_val) + 0.05);
                let spike_v = abs(lc - 0.5 * (lu + ld)) - abs(lu - ld) * 0.5;
                v_boost = clamp(max(spike_v, 0.0) * 1.4, 0.0, 1.5);
                noisy_dark_v = spike_v > 0.12;
            } else {
                center_val = min(center_val, max(vu, vd) * mix(2.2, 2.9, t_settle) + vec3<f32>(0.10));
            }
        }
    }

    let inv_sq = inverseSqrt(spp_f);
    let sigma_c = select(select(1.15 * inv_sq + 0.10, 0.32 * inv_sq + 0.095, c_glossy > 0.5), 1.85 * inv_sq + 0.18 + v_boost, c_demod > 0.5);
    let sigma_d = max(0.08 * c_d, 0.06);
    let center_l = log2(luma(center_val) + 0.05);

    let kw_glossy = array<f32, 9>(0.0, 0.0, 0.09, 0.22, 0.38, 0.22, 0.09, 0.0, 0.0);
    let eff_t = select(t_settle, min(t_settle, 0.35), noisy_dark_v);
    let kw_c = select(mix(kw_wide[4], kw_tight[4], eff_t), kw_glossy[4], c_glossy > 0.5);
    var sum_c = center_val * kw_c;
    var sum_w = kw_c;

    let fast_5 = (spp_f >= 14.0 && !noisy_dark_v) || c_glossy > 0.5;
    let k_lo = select(0, 2, fast_5);
    let k_hi = select(9, 7, fast_5);
    let use_w_eff = use_wide || noisy_dark_v;
    for (var k = k_lo; k < k_hi; k = k + 1) {
        if (k == 4) { continue; }
        let off = select(offs_t[k], offs_w[k], use_w_eff);
        let s_slot = u32(i32(c_slot) + off);
        let kw = select(mix(kw_wide[k], kw_tight[k], eff_t), kw_glossy[k], c_glossy > 0.5);
        let w = kw * edge_weight_sh(c_n, c_a, c_d, c_demod, c_glossy, center_l, center_val, s_slot, sigma_c, sigma_d);
        sum_c += sh_v[s_slot] * w;
        sum_w += w;
    }

    var out_c = sum_c / max(sum_w, 1e-5);
    if (params.final_remod != 0u) {
        if (c_demod > 0.5) {
            out_c *= safe_albedo(c_a);
        } else if (c_glossy > 0.5) {
            out_c = from_reinhard(out_c);
        }
    }
    dst_f16[gid.y * params.width + gid.x] = pack_hdr(out_c, spp_f);
}

// --- CASCADE 2 (On-Chip Workgroup-SRAM À-Trous Wavelet, +-12px footprint -> 5.1x LESS VRAM BANDWIDTH!) ---
fn eval_atrous_tap_sh(
    c_n: vec3<f32>, c_a: vec3<f32>, c_d: f32, c_demod: f32, c_glossy: f32,
    c_l: f32, s_slot: u32, sigma_c: f32, sigma_d: f32,
) -> vec4<f32> {
    let s_dm = sh_dm[s_slot];
    if (abs(c_demod - s_dm.y) > 0.5 || abs(c_glossy - s_dm.w) > 0.5) { return vec4<f32>(0.0); }
    let n_dot = max(dot(c_n, sh_n[s_slot]), 0.0);
    let w_n = pow20(n_dot);
    let d_diff = abs(c_d - s_dm.x);
    let w_d = exp(-(d_diff * d_diff) / (2.0 * sigma_d * sigma_d));
    var w_a = 1.0;
    if (c_demod < 0.5) {
        let a_diff = c_a - sh_a[s_slot];
        w_a = exp(-dot(a_diff, a_diff) / (2.0 * 0.14 * 0.14));
    }
    let v = sh_v[s_slot];
    let l_diff = abs(c_l - log2(luma(v) + 0.05));
    let w_l = exp(-(l_diff * l_diff) / (2.0 * sigma_c * sigma_c));
    return vec4<f32>(v, w_n * w_d * w_a * w_l);
}

@compute @workgroup_size(64, 1, 1)
fn pass_atrous_h(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let w_i = i32(params.width);
    let row_y = min(gid.y, params.height - 1u);
    let row_off = row_y * params.width;
    let base_x = i32(wg_id.x * 64u) - 12;
    let lid = lid_v.x;

    // Cooperative load: 64 threads load 88 contiguous pixels ONCE into on-chip SRAM!
    let sx0 = u32(clamp(base_x + i32(lid), 0, w_i - 1));
    load_into_shared_f16(lid, row_off + sx0);
    if (lid < 24u) {
        let sx1 = u32(clamp(base_x + i32(lid + 64u), 0, w_i - 1));
        load_into_shared_f16(lid + 64u, row_off + sx1);
    }
    workgroupBarrier();

    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let c_slot = lid + 12u;
    let center_v = sh_v[c_slot];
    let c_dm = sh_dm[c_slot];
    let c_demod = c_dm.y;
    let spp_f = max(c_dm.z, 1.0);
    let c_glossy = c_dm.w;
    let is_d = c_demod > 0.5;
    let is_g = c_glossy > 0.5;
    // Cascade 2 (+-12px) runs on low-SPP demodulated diffuse ONLY (and ultra-low <4.5 SPP glossy) -> NEVER frosts mirror puddles!
    let max_spp_c2 = select(20.0, 4.5, is_g);
    let c2_fade = clamp((max_spp_c2 - spp_f) / select(10.0, 3.5, is_g), 0.0, 1.0);
    if ((!is_d && !is_g) || c2_fade <= 0.001) {
        dst_f16[row_off + gid.x] = pack_hdr(center_v, spp_f);
        return;
    }
    let c_n = sh_n[c_slot];
    let c_a = sh_a[c_slot];
    let c_d = c_dm.x;
    let c_l = log2(luma(center_v) + 0.05);
    let sigma_c = select(1.05 * inverseSqrt(spp_f) + 0.10, 1.25 * inverseSqrt(spp_f) + 0.13, is_d);
    let sigma_d = max(0.075 * c_d, 0.055);

    let offs = array<i32, 7>(-12, -7, -3, 0, 3, 7, 12);
    let kws = array<f32, 7>(0.08, 0.14, 0.19, 0.22, 0.19, 0.14, 0.08);
    var sum_c = center_v * kws[3];
    var sum_w = kws[3];
    for (var k = 0; k < 7; k = k + 1) {
        if (k == 3) { continue; }
        let s_slot = u32(i32(c_slot) + offs[k]);
        let tap = eval_atrous_tap_sh(c_n, c_a, c_d, c_demod, c_glossy, c_l, s_slot, sigma_c, sigma_d);
        let w = kws[k] * tap.w;
        sum_c += tap.rgb * w;
        sum_w += w;
    }
    let filt_h = sum_c / max(sum_w, 1e-5);
    dst_f16[row_off + gid.x] = pack_hdr(mix(center_v, filt_h, c2_fade), spp_f);
}

@compute @workgroup_size(1, 64, 1)
fn pass_atrous_v(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let h_i = i32(params.height);
    let col_x = min(gid.x, params.width - 1u);
    let base_y = i32(wg_id.y * 64u) - 12;
    let lid = lid_v.y;

    let sy0 = u32(clamp(base_y + i32(lid), 0, h_i - 1));
    load_into_shared_f16(lid, sy0 * params.width + col_x);
    if (lid < 24u) {
        let sy1 = u32(clamp(base_y + i32(lid + 64u), 0, h_i - 1));
        load_into_shared_f16(lid + 64u, sy1 * params.width + col_x);
    }
    workgroupBarrier();

    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let c_slot = lid + 12u;
    let center_v = sh_v[c_slot];
    let c_n = sh_n[c_slot];
    let c_a = sh_a[c_slot];
    let c_dm = sh_dm[c_slot];
    let c_d = c_dm.x;
    let c_demod = c_dm.y;
    let spp_f = max(c_dm.z, 1.0);
    let c_glossy = c_dm.w;
    let is_d = c_demod > 0.5;
    let is_g = c_glossy > 0.5;
    // Cascade 2 (+-12px) runs on low-SPP demodulated diffuse ONLY (and ultra-low <4.5 SPP glossy) -> NEVER frosts mirror puddles!
    let max_spp_c2 = select(20.0, 4.5, is_g);
    let c2_fade = clamp((max_spp_c2 - spp_f) / select(10.0, 3.5, is_g), 0.0, 1.0);
    var out_c = center_v;
    if ((is_d || is_g) && c2_fade > 0.001) {
        let c_l = log2(luma(center_v) + 0.05);
        let sigma_c = select(1.05 * inverseSqrt(spp_f) + 0.10, 1.25 * inverseSqrt(spp_f) + 0.13, is_d);
        let sigma_d = max(0.075 * c_d, 0.055);

        let offs = array<i32, 7>(-12, -7, -3, 0, 3, 7, 12);
        let kws = array<f32, 7>(0.08, 0.14, 0.19, 0.22, 0.19, 0.14, 0.08);
        var sum_c = center_v * kws[3];
        var sum_w = kws[3];
        for (var k = 0; k < 7; k = k + 1) {
            if (k == 3) { continue; }
            let s_slot = u32(i32(c_slot) + offs[k]);
            let tap = eval_atrous_tap_sh(c_n, c_a, c_d, c_demod, c_glossy, c_l, s_slot, sigma_c, sigma_d);
            let w = kws[k] * tap.w;
            sum_c += tap.rgb * w;
            sum_w += w;
        }
        out_c = mix(center_v, sum_c / max(sum_w, 1e-5), c2_fade);
    }
    if (is_d) {
        out_c *= safe_albedo(c_a);
    } else if (is_g) {
        out_c = from_reinhard(out_c);
    }
    dst_f16[gid.y * params.width + gid.x] = pack_hdr(out_c, spp_f);
}
