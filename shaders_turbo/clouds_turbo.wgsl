// ============================================================================
// CYCLES WALK TURBO — Quarter-Res 16-Step Volumetric Cloud & Nishita Sky Pass
//   - Renders 16-step Perlin-Worley cumulus/storm clouds at 1/4 pixel count (~4x faster!)
//   - Outputs rgba16float: .rgb = sky + clouds (without sun disk), .a = cloud transmittance
//   - Main path tracer bilinearly upsamples + adds exact native-res sun disk * cloud_trans
//   - Runs ONLY when camera, sun, or weather moves (0.00 ms when standing still!)
// ============================================================================

const PI: f32 = 3.14159265359;
const CLOUD_BOT_KM: f32 = 0.42;
const CLOUD_TOP_KM: f32 = 1.12;

struct Uniforms {
    cam_pos: vec3<f32>,
    frame_index: u32,
    cam_fwd: vec3<f32>,
    sample_count: u32,
    cam_right: vec3<f32>,
    width: u32,
    cam_up: vec3<f32>,
    height: u32,

    sensor_half_w: f32,
    sensor_half_h: f32,
    aperture_radius: f32,
    focus_dist: f32,

    sun_dir: vec3<f32>,
    sun_cos_half_angle: f32,
    sun_color: vec3<f32>,
    sun_strength: f32,

    sky_strength: f32,
    max_bounces: u32,
    samples_per_frame: u32,
    light_mask: u32,

    show_monoliths: u32,
    num_lights: u32,
    num_spheres: u32,
    clamp_indirect: f32,

    adaptive_threshold: f32,
    filter_glossy: f32,
    pad_u0: f32,
    pad_u1: f32,
}

struct WaterUniforms {
    rect: vec4<f32>,
    surf_y: f32,
    enabled: f32,
    res: f32,
    sigma_scale: f32,
    fog_color: vec3<f32>,
    fog_g: f32,
    fog_falloff: f32,
    fog_base_y: f32,
    fog_domain: f32,
    cloud_coverage: f32,
    cloud_density: f32,
    cloud_time: f32,
    rain_intensity: f32,
    wetness: f32,
    lightning_flash: f32,
    wind_x: f32,
    wind_z: f32,
    cloud_darkness: f32,
    pad_w0: vec4<f32>,
    pad_w1: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<uniform> wu: WaterUniforms;
@group(0) @binding(2) var cloud_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<storage, read> prev_gbuf: array<vec4<u32>>;

fn gbuf_has_sky_near(px: i32, py: i32, halo: i32) -> bool {
    let w_i = i32(u.width);
    let h_i = i32(u.height);
    if (w_i <= 0 || h_i <= 0) { return true; }
    let ox = array<i32, 5>(0, -halo, halo, 0, 0);
    let oy = array<i32, 5>(0, 0, 0, -halo, halo);
    for (var k = 0; k < 5; k = k + 1) {
        let sx = u32(clamp(px + ox[k], 0, w_i - 1));
        let sy = u32(clamp(py + oy[k], 0, h_i - 1));
        let dep = unpack2x16float(prev_gbuf[sy * u.width + sx].z).y;
        if (dep >= 95.0) { return true; }
    }
    return false;
}

fn hash3(p: vec3<f32>) -> f32 {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn fast_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let n000 = hash3(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash3(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash3(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash3(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash3(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash3(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash3(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash3(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, s.x);
    let nx10 = mix(n010, n110, s.x);
    let nx01 = mix(n001, n101, s.x);
    let nx11 = mix(n011, n111, s.x);
    return mix(mix(nx00, nx10, s.y), mix(nx01, nx11, s.y), s.z);
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * clamp(cos_theta, -1.0, 1.0), 1e-4);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

fn cloud_sample_hq(p_km: vec3<f32>, detail: bool) -> f32 {
    let h = clamp((p_km.y - CLOUD_BOT_KM) / (CLOUD_TOP_KM - CLOUD_BOT_KM), 0.0, 1.0);
    if (h <= 0.001 || h >= 0.999) { return 0.0; }
    let h_grad = smoothstep(0.0, 0.15, h) * smoothstep(1.0, 0.34, h);
    let wind_off = vec3<f32>(wu.wind_x, 0.0, wu.wind_z) * (wu.cloud_time * 0.014);
    let q = p_km * vec3<f32>(0.50, 0.76, 0.50) + wind_off;
    let n1 = fast_noise3(q);
    let n2 = fast_noise3(q * 2.13 + vec3<f32>(4.7, 1.9, 8.3));
    var shape = n1 * 0.64 + n2 * 0.36;
    let billow = 1.0 - abs(fast_noise3(q * 1.48 + vec3<f32>(11.2, 3.4, 2.7)) * 2.0 - 1.0);
    shape = mix(shape, shape * (0.62 + 0.60 * billow), 0.58);
    let cov = clamp(wu.cloud_coverage, 0.0, 1.0);
    let thresh = mix(0.84, 0.22, cov);
    var d = smoothstep(thresh, min(thresh + 0.20, 0.99), shape * (0.78 + 0.44 * h_grad)) * h_grad;
    if (detail && d > 0.004) {
        let wisp1 = fast_noise3(q * 4.8 + wind_off * 1.4 + vec3<f32>(0.0, h * 1.5, 0.0));
        let wisp2 = fast_noise3(q * 9.6 - wind_off * 1.1 + vec3<f32>(3.2, h * 2.4, 7.1));
        let erode = (1.0 - (wisp1 * 0.68 + wisp2 * 0.32)) * 0.28 * (1.0 - cov * 0.40);
        d = max(d - erode, 0.0);
    }
    return d * wu.cloud_density;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(cloud_out);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }

    let ndc_x = ((f32(gid.x) + 0.5) / f32(dims.x)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(gid.y) + 0.5) / f32(dims.y)) * 2.0;
    let rd = normalize(u.cam_fwd + u.cam_right * (ndc_x * u.sensor_half_w) + u.cam_up * (ndc_y * u.sensor_half_h));

    if ((u.light_mask & 1u) == 0u || u.sky_strength <= 0.001) {
        textureStore(cloud_out, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let elev = max(rd.y, 0.0);
    let sun_y = clamp(u.sun_dir.y, 0.02, 1.0);
    let cos_gamma = dot(rd, u.sun_dir);
    let zenith_clear = mix(vec3<f32>(0.10, 0.20, 0.44), vec3<f32>(0.22, 0.44, 0.88), pow(sun_y, 0.45));
    let horizon_clear = mix(vec3<f32>(0.85, 0.62, 0.42), vec3<f32>(0.76, 0.86, 0.98), pow(sun_y, 0.35));
    let ov = clamp(wu.cloud_coverage * (0.35 + 0.65 * wu.cloud_darkness), 0.0, 1.0);
    let storm_zen = mix(vec3<f32>(0.28, 0.33, 0.40), vec3<f32>(0.11, 0.14, 0.20), wu.cloud_darkness);
    let storm_hor = mix(vec3<f32>(0.48, 0.52, 0.57), vec3<f32>(0.22, 0.26, 0.32), wu.cloud_darkness);
    let zenith = mix(zenith_clear, storm_zen, ov * 0.85);
    let horizon = mix(horizon_clear, storm_hor, ov * 0.82);
    let rayleigh = mix(horizon, zenith, pow(elev, 0.42));
    let g = 0.78;
    let mie_d = max(1.0 + g * g - 2.0 * g * cos_gamma, 1e-4);
    let mie = (1.0 - g * g) / (4.0 * PI * mie_d * sqrt(mie_d));
    var sky = (rayleigh + u.sun_color * (mie * 0.042 * (1.0 - ov * 0.82))) * u.sky_strength;
    if (rd.y < 0.0) {
        sky = mix(horizon * 0.42, vec3<f32>(0.10, 0.11, 0.12), min(-rd.y * 4.0, 1.0)) * u.sky_strength;
    }

    var cloud_trans = 1.0;
    // Screen-space G-buffer sky-mask culling: skips 16-step volumetric cloud march behind solid buildings/ceilings!
    var need_clouds = wu.cloud_coverage > 0.01 && rd.y > 0.012;
    if (need_clouds && wu.pad_w1.x > 0.5) {
        let fpx = i32(((f32(gid.x) + 0.5) / f32(dims.x)) * f32(u.width));
        let fpy = i32(((f32(gid.y) + 0.5) / f32(dims.y)) * f32(u.height));
        let halo = i32(max(wu.pad_w1.y, 2.0));
        need_clouds = gbuf_has_sky_near(fpx, fpy, halo);
    }
    if (need_clouds) {
        let r_e = 6371.0;
        let b_y = max(rd.y, 0.022);
        let t0 = sqrt(r_e * r_e * b_y * b_y + 2.0 * r_e * CLOUD_BOT_KM) - r_e * b_y;
        let t1 = sqrt(r_e * r_e * b_y * b_y + 2.0 * r_e * CLOUD_TOP_KM) - r_e * b_y;
        let t_max_c = min(t1, 15.0);
        if (t0 < t_max_c) {
            // Adaptive 8-step night clouds vs 16-step daylight clouds (2x faster on dark night worlds like Cyberpunk!)
            let steps = select(16u, 8u, u.sky_strength <= 0.20 && wu.lightning_flash <= 0.01);
            let ds = (t_max_c - t0) / f32(steps);
            let phase = mix(hg_phase(cos_gamma, 0.74), hg_phase(cos_gamma, -0.24), 0.26) * 4.0 * PI;
            let warm_sunset = 1.0 - smoothstep(0.08, 0.42, sun_y);
            let top_amb = mix(vec3<f32>(0.68, 0.78, 0.96), vec3<f32>(0.24, 0.28, 0.36), wu.cloud_darkness) * u.sky_strength;
            let bot_amb_clear = mix(vec3<f32>(0.22, 0.28, 0.40), vec3<f32>(0.92, 0.44, 0.22), warm_sunset * 0.82);
            let bot_amb = mix(bot_amb_clear, vec3<f32>(0.09, 0.11, 0.15), wu.cloud_darkness) * u.sky_strength;
            let sun_e = u.sun_color * (u.sun_strength * u.sky_strength * 0.30 * (1.0 - 0.64 * wu.cloud_darkness));

            // Interleaved gradient noise jitter (zero banding even at quarter-res!)
            let ign = fract(52.9829189 * fract(dot(vec2<f32>(gid.xy), vec2<f32>(0.06711056, 0.00583715))));
            var cloud_rad = vec3<f32>(0.0);
            var t_cur = t0 + ds * ign;
            for (var i = 0u; i < steps; i = i + 1u) {
                let p_km = u.cam_pos * 0.001 + rd * t_cur;
                let p_curved = vec3<f32>(p_km.x, p_km.y - (t_cur * t_cur) / (2.0 * r_e), p_km.z);
                let d = cloud_sample_hq(p_curved, true);
                if (d > 0.002) {
                    let h = clamp((p_curved.y - CLOUD_BOT_KM) / (CLOUD_TOP_KM - CLOUD_BOT_KM), 0.0, 1.0);
                    let d_s1 = cloud_sample_hq(p_curved + u.sun_dir * 0.16, false);
                    let d_s2 = cloud_sample_hq(p_curved + u.sun_dir * 0.46, false);
                    let tau_sun = d_s1 * 1.45 + d_s2 * 2.25;
                    let atten_sun = max(exp(-tau_sun), 0.32 * exp(-tau_sun * 0.24));
                    let powder = mix(1.0, 1.0 - 0.56 * exp(-d * ds * 10.5), 0.70);
                    var scatter = sun_e * (atten_sun * powder * phase) + mix(bot_amb, top_amb, clamp(h * 1.25, 0.0, 1.0));
                    if (wu.lightning_flash > 0.005) {
                        let bolt_loc = smoothstep(0.12, 0.65, d) * smoothstep(0.35, 0.95, fast_noise3(p_curved * 0.8 + vec3<f32>(wu.cloud_time * 0.1)));
                        scatter += vec3<f32>(0.70, 0.84, 1.45) * (wu.lightning_flash * (1.2 + 5.5 * bolt_loc));
                    }
                    let sigma_t = d * 5.2;
                    let step_t = exp(-sigma_t * ds);
                    cloud_rad += cloud_trans * scatter * (1.0 - step_t);
                    cloud_trans *= step_t;
                    if (cloud_trans < 0.02) { break; }
                }
                t_cur += ds;
            }
            let aerial = exp(-max(t0 - 2.0, 0.0) * 0.065);
            let horizon_mist = horizon * u.sky_strength;
            let cloud_final = mix(horizon_mist * (1.0 - cloud_trans), cloud_rad, aerial);
            sky = sky * cloud_trans + cloud_final;
        }
    }

    if (wu.lightning_flash > 0.005) {
        sky += vec3<f32>(0.55, 0.70, 1.20) * (wu.lightning_flash * 0.42 * (0.4 + 0.6 * elev));
    }

    textureStore(cloud_out, vec2<i32>(gid.xy), vec4<f32>(clamp(sky, vec3<f32>(0.0), vec3<f32>(60000.0)), cloud_trans));
}
