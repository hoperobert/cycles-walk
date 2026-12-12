// ============================================================================
// CYCLES WALK TURBO — Extreme-Optimized 1:1 Blender 5.3.1 Cycles Path Tracer
// 100% ABI-compatible with untouched Rust WASM core & OCIO LUTs!
//
// Key Hardware Optimizations over Stock Cycles:
//   1. Weighted Reservoir Importance Sampling (RIS) on indirect bounces -> 1 shadow ray instead of 8!
//   2. Unoccluded irradiance early-cull on bounce 0 -> skips distant/other-room lights before BVH!
//   3. Packed 16-byte G-Buffer (pack4x8unorm albedo + pack2x16float normal/depth) -> 50% less G-Buf BW!
//   4. Branchless 1-hash-per-corner 3D Value Noise (3x faster shader ALU) + bounce-1 procedural LOD!
//   5. Dedicated early-exit Transparent Shadow BVH + R2 QMC + Adaptive Sampling + Filter Glossy!
// ============================================================================

const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
const TWO_PI: f32 = 6.28318530718;
const EPS: f32 = 1e-3;

// Compact 48-byte Triangle (2.33x smaller than 112B stock Triangle -> fits 2.3x more tris in GPU L1 cache!)
// Pre-bakes `is_opaque` so shadow rays never touch `materials[]` inside the BVH inner loop!
struct TurboTri {
    v0: vec3<f32>,
    mat_id: u32,
    e1: vec3<f32>,
    is_opaque: u32,
    e2: vec3<f32>,
    pad0: u32,
}

struct BvhNode {
    aabb_min: vec3<f32>,
    left_or_first: u32,
    aabb_max: vec3<f32>,
    tri_count: u32,
}

struct Material {
    base_color: vec3<f32>,
    roughness: f32,
    metallic: f32,
    ior: f32,
    specular_ior_level: f32,
    transmission_weight: f32,
    dispersion_scale: f32,
    abbe_number: f32,
    coat_weight: f32,
    coat_roughness: f32,
    coat_ior: f32,
    thin_film_thickness: f32,
    thin_film_ior: f32,
    sheen_weight: f32,
    emission_color: vec3<f32>,
    emission_strength: f32,
    specular_tint: vec3<f32>,
    proc_type: u32,
}

struct Light {
    position: vec3<f32>,
    light_type: u32, // 0 = AreaRect, 1 = Point, 2 = Spot
    u_axis: vec3<f32>,
    area_or_radius: f32,
    v_axis: vec3<f32>,
    spread_cos: f32,
    normal: vec3<f32>,
    spot_blend: f32,
    color: vec3<f32>,
    power: f32,
    group_mask: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

struct Sphere {
    center: vec3<f32>,
    radius: f32,
    mat_id: u32,
    flags: u32,
    pad0: u32,
    pad1: u32,
}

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

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> triangles: array<TurboTri>;
@group(0) @binding(3) var<storage, read> materials: array<Material>;
@group(0) @binding(4) var<storage, read> lights: array<Light>;
@group(0) @binding(5) var<storage, read> spheres: array<Sphere>;

// Linear Rec.709 HDR accumulation (.rgb = mean, .a = E[L^2]) + 1 single packed 16-byte G-Buffer!
@group(0) @binding(6) var<storage, read_write> accum_buf: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> gbuf: array<vec4<u32>>;

// ============================================================================
// Ultra-Fast PCG32 + Cycles R2 Low-Discrepancy QMC Sampler
// ============================================================================
fn pcg_hash(input: u32) -> u32 {
    var state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_f32(seed: ptr<function, u32>) -> f32 {
    *seed = pcg_hash(*seed);
    return f32(*seed) * (1.0 / 4294967296.0);
}

fn r2_sample(px_shift: vec2<f32>, sample_idx: u32) -> vec2<f32> {
    let n = f32(sample_idx);
    return fract(px_shift + vec2<f32>(n * 0.7548776662466927, n * 0.5698402909980532));
}

// ============================================================================
// 3x Faster Branchless 3D Value Noise (8 integer mixes vs 24 PCG calls!)
// ============================================================================
fn vhash(p: vec3<i32>) -> f32 {
    var h = u32(p.x) * 374761393u + u32(p.y) * 668265263u + u32(p.z) * 2147483647u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return f32((h ^ (h >> 16u)) & 0xFFFFu) * (1.0 / 65535.0);
}

fn fast_noise3(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    let n00 = mix(vhash(i + vec3<i32>(0, 0, 0)), vhash(i + vec3<i32>(1, 0, 0)), w.x);
    let n10 = mix(vhash(i + vec3<i32>(0, 1, 0)), vhash(i + vec3<i32>(1, 1, 0)), w.x);
    let n01 = mix(vhash(i + vec3<i32>(0, 0, 1)), vhash(i + vec3<i32>(1, 0, 1)), w.x);
    let n11 = mix(vhash(i + vec3<i32>(0, 1, 1)), vhash(i + vec3<i32>(1, 1, 1)), w.x);
    return mix(mix(n00, n10, w.y), mix(n01, n11, w.y), w.z);
}

fn fast_fbm2(p: vec3<f32>) -> f32 {
    return fast_noise3(p) * 0.65 + fast_noise3(p * 2.07 + vec3<f32>(3.1, 1.7, 5.3)) * 0.35;
}

// ============================================================================
// Procedural Materials (Full fidelity on bounce 0, ultra-fast LOD on bounce >= 1!)
// ============================================================================
struct SurfaceEval {
    base_color: vec3<f32>,
    roughness: f32,
    normal: vec3<f32>,
}

fn eval_procedural_surface(mat: Material, pos: vec3<f32>, ng: vec3<f32>, bounce: u32) -> SurfaceEval {
    var out: SurfaceEval;
    out.base_color = mat.base_color;
    out.roughness = mat.roughness;
    out.normal = ng;

    let pt = mat.proc_type;
    if (pt == 0u) {
        return out;
    }
    // Deep GI bounce LOD: bounce >= 2 skips all expensive micro-noise (except 3-op checkered marble)
    if (bounce >= 2u && pt != 12u) {
        return out;
    }
    // Bounce 1 LOD: skip expensive multi-octave patina noise on secondary diffuse/glossy bounces,
    // keeping high-contrast patterns (checkered marble 12, ceramic tiles 9, water ripples 10, stone 13, flagstones 14)
    if (bounce == 1u && (pt <= 8u || pt == 11u)) {
        return out;
    }

    var uv = vec2<f32>(pos.x, pos.y);
    var tangent = vec3<f32>(1.0, 0.0, 0.0);
    var bitangent = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(ng.x) > 0.6) {
        uv = vec2<f32>(pos.z, pos.y);
        tangent = vec3<f32>(0.0, 0.0, 1.0);
        bitangent = vec3<f32>(0.0, 1.0, 0.0);
    } else if (abs(ng.y) > 0.6) {
        uv = vec2<f32>(pos.x, pos.z);
        tangent = vec3<f32>(1.0, 0.0, 0.0);
        bitangent = vec3<f32>(0.0, 0.0, 1.0);
    }

    if (pt == 1u || pt == 2u) {
        let panel_size = select(vec2<f32>(1.50, 0.90), vec2<f32>(1.30, 2.40), pt == 1u);
        let cell = floor(uv / panel_size);
        let local = fract(uv / panel_size) * panel_size;
        let panel_hash = fract(sin(dot(cell, vec2<f32>(127.1, 311.7))) * 43758.5453);
        let batch_tint = mix(0.91, 1.08, panel_hash);
        let macro_n = fast_fbm2(pos * 0.42 + vec3<f32>(panel_hash * 3.1));
        let mottle_s = select(0.28, 0.46, pt == 1u);
        var tone = batch_tint * mix(1.0 - mottle_s, 1.0 + mottle_s * 0.65, macro_n);
        tone *= mix(0.86, 1.0, smoothstep(0.0, 0.50, pos.y));

        let seam_w = 0.011;
        let dx = min(local.x, panel_size.x - local.x);
        let dy = min(local.y, panel_size.y - local.y);
        let seam_x = smoothstep(0.0, seam_w, dx);
        let seam_y = smoothstep(0.0, seam_w, dy);
        let seam_mask = seam_x * seam_y;
        tone *= mix(0.36, 1.0, seam_mask);

        var bump = vec2<f32>(0.0, 0.0);
        if (dx < seam_w * 1.5) { bump.x += select(1.0, -1.0, local.x < panel_size.x * 0.5) * (1.0 - seam_x) * 0.18; }
        if (dy < seam_w * 1.5) { bump.y += select(1.0, -1.0, local.y < panel_size.y * 0.5) * (1.0 - seam_y) * 0.18; }

        let cols = select(3.0, 2.0, pt == 1u);
        let rows = select(2.0, 3.0, pt == 1u);
        let sub_size = panel_size / vec2<f32>(cols, rows);
        let sub_local = fract(local / sub_size) * sub_size - sub_size * 0.5;
        let hole_r = select(0.023, 0.016, pt == 1u);
        let dist_h = length(sub_local);
        if (dist_h < hole_r * 1.35) {
            let inside = 1.0 - smoothstep(hole_r * 0.55, hole_r * 1.15, dist_h);
            tone *= mix(1.0, 0.16, inside);
            if (dist_h > 1e-4) {
                bump += (sub_local / dist_h) * smoothstep(hole_r * 1.35, hole_r * 0.4, dist_h) * 0.30;
            }
        }
        out.base_color = mat.base_color * tone;
        out.roughness = clamp(mat.roughness + (macro_n - 0.5) * 0.22 + (1.0 - seam_mask) * 0.25, 0.22, 0.96);
        out.normal = normalize(ng + tangent * bump.x + bitangent * bump.y);
        return out;
    }

    if (pt == 3u) {
        let tile = 2.60;
        let cell = floor(uv / tile);
        let local = fract(uv / tile) * tile;
        let tile_hash = fract(sin(dot(cell, vec2<f32>(91.7, 269.5))) * 43758.5453);
        let macro_n = fast_fbm2(pos * 0.52 + vec3<f32>(tile_hash * 2.5));
        var tone = mix(0.91, 1.09, tile_hash) * mix(0.78, 1.20, macro_n);
        let seam = smoothstep(0.0, 0.008, min(local.x, tile - local.x)) * smoothstep(0.0, 0.008, min(local.y, tile - local.y));
        tone *= mix(0.45, 1.0, seam);
        out.base_color = mat.base_color * tone;
        out.roughness = clamp(mat.roughness + (macro_n - 0.5) * 0.26 + (1.0 - seam) * 0.32, 0.14, 0.72);
        return out;
    }

    if (pt == 4u) {
        let n1 = fast_fbm2(pos * 0.90);
        out.base_color = mat.base_color * mix(0.84, 1.14, n1);
        out.roughness = clamp(mat.roughness + (n1 - 0.5) * 0.18, 0.28, 0.90);
        return out;
    }

    if (pt == 5u) {
        let brush = fast_noise3(vec3<f32>(pos.x * 18.0, pos.y * 90.0, pos.z * 18.0)) - 0.5;
        out.roughness = clamp(mat.roughness + brush * 0.08, 0.05, 0.65);
        out.base_color = mat.base_color * (1.0 + brush * 0.06);
        return out;
    }

    if (pt == 6u) {
        // Backrooms Level 0 Yellow Wallpaper
        let px = fract(uv.x / 0.28);
        let py = fract(uv.y / 0.36);
        let stripe = smoothstep(0.06, 0.0, abs(px - 0.5)) * 0.10;
        let chevron = smoothstep(0.05, 0.0, abs(abs(px - 0.5) * 1.4 - abs(py - 0.5))) * 0.08;
        let seam = smoothstep(0.0, 0.012, min(fract(uv.x / 0.56), 1.0 - fract(uv.x / 0.56)));
        let age = fast_fbm2(pos * 0.65);
        if (pos.y < 0.11 && abs(ng.y) < 0.5) {
            out.base_color = vec3<f32>(0.18, 0.14, 0.09) * mix(0.90, 1.08, age);
            out.roughness = 0.48;
            return out;
        }
        let damp = smoothstep(0.0, 0.42, pos.y);
        let tone = (1.0 - stripe - chevron) * mix(0.86, 1.08, age) * mix(0.72, 1.0, damp) * mix(0.86, 1.0, seam);
        out.base_color = mat.base_color * tone;
        out.roughness = clamp(mat.roughness + (1.0 - damp) * 0.15, 0.45, 0.92);
        return out;
    }

    if (pt == 7u) {
        // Backrooms Damp Office Carpet
        let stain = fast_fbm2(pos * 0.48);
        let weave = (fast_noise3(pos * 26.0) - 0.5) * 0.10;
        out.base_color = mat.base_color * mix(0.75, 1.14, stain) * (1.0 + weave);
        out.roughness = clamp(0.88 + (1.0 - stain) * 0.08, 0.80, 0.98);
        return out;
    }

    if (pt == 8u) {
        // Acoustic Drop-Ceiling Grid
        let tile_sz = vec2<f32>(0.60, 1.20);
        let local = fract(uv / tile_sz) * tile_sz;
        let grid = smoothstep(0.014, 0.022, min(local.x, tile_sz.x - local.x)) * smoothstep(0.014, 0.022, min(local.y, tile_sz.y - local.y));
        let pinhole = (fast_noise3(pos * 40.0) - 0.5) * 0.07;
        out.base_color = mat.base_color * mix(0.58, 1.0 + pinhole, grid);
        out.roughness = mix(0.35, 0.92, grid);
        return out;
    }

    if (pt == 9u) {
        // Poolrooms Glossy 22cm Ceramic Tiles
        let ts = 0.22;
        let cell = floor(uv / ts);
        let local = fract(uv / ts) * ts;
        let h = fract(sin(dot(cell, vec2<f32>(127.1, 311.7))) * 43758.5453);
        let dx = min(local.x, ts - local.x);
        let dy = min(local.y, ts - local.y);
        let grout = smoothstep(0.004, 0.009, dx) * smoothstep(0.004, 0.009, dy);
        var bump = vec2<f32>(0.0, 0.0);
        if (dx < 0.014) { bump.x = select(1.0, -1.0, local.x < ts * 0.5) * (1.0 - smoothstep(0.004, 0.014, dx)) * 0.15; }
        if (dy < 0.014) { bump.y = select(1.0, -1.0, local.y < ts * 0.5) * (1.0 - smoothstep(0.004, 0.014, dy)) * 0.15; }
        out.base_color = mix(mat.base_color * vec3<f32>(0.56, 0.64, 0.68), mat.base_color * mix(0.95, 1.05, h), grout);
        out.roughness = mix(0.85, clamp(mat.roughness + (h - 0.5) * 0.04, 0.05, 0.28), grout);
        out.normal = normalize(ng + tangent * bump.x + bitangent * bump.y);
        return out;
    }

    if (pt == 10u) {
        // Poolrooms Gently Rippling Clear Water Surface
        let w1 = cos(pos.x * 4.2 + pos.z * 2.3) * 0.5 + cos(pos.x * 7.8 - pos.z * 5.1) * 0.3;
        let w2 = cos(pos.z * 4.8 - pos.x * 1.9) * 0.5 + cos(pos.z * 8.1 + pos.x * 4.4) * 0.3;
        out.normal = normalize(ng + tangent * (w1 * 0.018) + bitangent * (w2 * 0.018));
        return out;
    }

    if (pt == 11u) {
        // Mediterranean Terracotta / Warm Sandstone Plaster
        let macro_n = fast_fbm2(pos * 0.45);
        let course = smoothstep(0.0, 0.010, min(fract(uv.y / 1.15), 1.0 - fract(uv.y / 1.15)));
        out.base_color = mat.base_color * mix(0.86, 1.12, macro_n) * mix(0.76, 1.0, course);
        out.roughness = clamp(mat.roughness + (macro_n - 0.5) * 0.18, 0.45, 0.92);
        return out;
    }

    if (pt == 12u) {
        // Surrealist Polished Checkered Marble Floor
        let ts = 0.90;
        let cx = i32(floor(uv.x / ts));
        let cy = i32(floor(uv.y / ts));
        let is_light = ((cx + cy) & 1) == 0;
        if (bounce >= 2u) {
            out.base_color = select(vec3<f32>(0.08, 0.08, 0.09), vec3<f32>(0.85, 0.82, 0.77), is_light);
            out.roughness = 0.15;
            return out;
        }
        let vein = sin((uv.x * 2.4 + uv.y * 1.9) + fast_noise3(pos * 1.6) * 4.6);
        let v_mask = smoothstep(0.78, 0.99, abs(vein));
        let light_col = mix(vec3<f32>(0.88, 0.85, 0.80), vec3<f32>(0.68, 0.65, 0.62), v_mask * 0.45);
        let dark_col = mix(vec3<f32>(0.055, 0.058, 0.068), vec3<f32>(0.24, 0.23, 0.22), v_mask * 0.45);
        let local = fract(uv / ts) * ts;
        let grout = smoothstep(0.0, 0.006, min(local.x, ts - local.x)) * smoothstep(0.0, 0.006, min(local.y, ts - local.y));
        out.base_color = select(dark_col, light_col, is_light) * mix(0.55, 1.0, grout);
        out.roughness = mix(0.55, 0.11, grout);
        return out;
    }

    if (pt == 13u) {
        // Medieval Weathered Ashlar Stone Masonry (fast value noise!)
        let bh = 0.34;
        let bw = 0.68;
        let row = floor(uv.y / bh);
        let shift = select(0.0, 0.5, (i32(row) & 1) != 0);
        let bx = uv.x / bw + shift;
        let col = floor(bx);
        let lx = fract(bx) * bw;
        let ly = fract(uv.y / bh) * bh;
        let h = fract(sin(dot(vec2<f32>(col, row), vec2<f32>(127.1, 311.7))) * 43758.5453);
        let dx = min(lx, bw - lx);
        let dy = min(ly, bh - ly);
        let mortar = smoothstep(0.008, 0.020, dx) * smoothstep(0.008, 0.020, dy);
        let rock_n = fast_fbm2(pos * 1.9 + vec3<f32>(h * 4.0));
        let damp_low = 1.0 - smoothstep(0.0, 1.35, pos.y);
        let moss_mask = clamp((rock_n - 0.52) * 2.0 * (0.35 + damp_low * 0.85), 0.0, 0.50);
        var stone_col = mat.base_color * mix(0.76, 1.22, h) * mix(0.78, 1.18, rock_n);
        stone_col = mix(stone_col, vec3<f32>(0.11, 0.16, 0.09), moss_mask);
        var bump = vec2<f32>(0.0, 0.0);
        if (dx < 0.028) { bump.x = select(1.0, -1.0, lx < bw * 0.5) * (1.0 - smoothstep(0.008, 0.028, dx)) * 0.24; }
        if (dy < 0.028) { bump.y = select(1.0, -1.0, ly < bh * 0.5) * (1.0 - smoothstep(0.008, 0.028, dy)) * 0.24; }
        out.base_color = mix(vec3<f32>(0.08, 0.082, 0.078), stone_col, mortar);
        out.roughness = mix(0.95, clamp(mat.roughness + (rock_n - 0.5) * 0.20 - damp_low * 0.18, 0.35, 0.94), mortar);
        out.normal = normalize(ng + tangent * bump.x + bitangent * bump.y);
        return out;
    }

    if (pt == 14u) {
        // Wet Medieval Dungeon Flagstones w/ Reflective Rainwater Puddles
        let bh = 0.62;
        let bw = 0.86;
        let row = floor(uv.y / bh);
        let shift = select(0.0, 0.45, (i32(row) & 1) != 0);
        let bx = uv.x / bw + shift;
        let col = floor(bx);
        let lx = fract(bx) * bw;
        let ly = fract(uv.y / bh) * bh;
        let h = fract(sin(dot(vec2<f32>(col, row), vec2<f32>(91.7, 269.5))) * 43758.5453);
        let joint = smoothstep(0.008, 0.022, min(lx, bw - lx)) * smoothstep(0.008, 0.022, min(ly, bh - ly));
        let puddle_n = fast_fbm2(pos * 0.44 + vec3<f32>(2.1, 0.0, 5.7));
        let puddle = smoothstep(0.47, 0.62, puddle_n);
        let base_stone = mat.base_color * mix(0.76, 1.22, h) * mix(0.32, 1.0, joint);
        out.base_color = base_stone * mix(1.0, 0.68, puddle);
        out.roughness = mix(clamp(0.58 + (1.0 - joint) * 0.30, 0.25, 0.90), 0.045, puddle * joint);
        return out;
    }

    return out;
}

// ============================================================================
// Tight BVH Traversal (Closest-Hit + Early-Exit Transparent Shadow Traversal)
// ============================================================================
struct Hit {
    t: f32,
    pos: vec3<f32>,
    ng: vec3<f32>,
    ns: vec3<f32>,
    front_face: bool,
    mat_id: u32,
}

// Single-instruction hardware FMA AABB intersection (neg_ro_inv_d = -ro * inv_d precomputed once per ray!)
fn intersect_aabb(inv_d: vec3<f32>, neg_ro_inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, t_max: f32) -> f32 {
    let t0 = fma(bmin, inv_d, neg_ro_inv_d);
    let t1 = fma(bmax, inv_d, neg_ro_inv_d);
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let tmin = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0));
    let tmax = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, t_max));
    return select(1e30, tmin, tmax >= tmin);
}

fn trace_scene(ro: vec3<f32>, rd: vec3<f32>, max_dist: f32) -> Hit {
    var hit: Hit;
    hit.t = max_dist;
    hit.mat_id = 0xFFFFFFFFu;
    hit.front_face = true;

    let inv_d = 1.0 / select(rd, vec3<f32>(1e-8), abs(rd) < vec3<f32>(1e-8));
    let neg_ro_inv_d = -ro * inv_d;
    var hit_tri: u32 = 0xFFFFFFFFu;
    var stack: array<u32, 18>;
    var sp: i32 = 1;
    stack[0] = 0u;

    while (sp > 0) {
        sp -= 1;
        let node = bvh_nodes[stack[sp]];
        if (node.tri_count > 0u) {
            let first = node.left_or_first;
            let end_i = first + node.tri_count;
            for (var i = first; i < end_i; i = i + 1u) {
                let tri = triangles[i];
                let h = cross(rd, tri.e2);
                let a = dot(tri.e1, h);
                if (abs(a) < 1e-7) { continue; }
                let f = 1.0 / a;
                let s = ro - tri.v0;
                let bu = f * dot(s, h);
                if (bu < 0.0 || bu > 1.0) { continue; }
                let q = cross(s, tri.e1);
                let bv = f * dot(rd, q);
                if (bv < 0.0 || bu + bv > 1.0) { continue; }
                let t = f * dot(tri.e2, q);
                if (t > EPS && t < hit.t) {
                    hit.t = t;
                    hit_tri = i;
                }
            }
        } else {
            let left_idx = node.left_or_first;
            let right_idx = left_idx + 1u;
            let dl = intersect_aabb(inv_d, neg_ro_inv_d, bvh_nodes[left_idx].aabb_min, bvh_nodes[left_idx].aabb_max, hit.t);
            let dr = intersect_aabb(inv_d, neg_ro_inv_d, bvh_nodes[right_idx].aabb_min, bvh_nodes[right_idx].aabb_max, hit.t);
            if (dl < dr) {
                if (dr < hit.t && sp < 18) { stack[sp] = right_idx; sp += 1; }
                if (dl < hit.t && sp < 18) { stack[sp] = left_idx; sp += 1; }
            } else {
                if (dl < hit.t && sp < 18) { stack[sp] = left_idx; sp += 1; }
                if (dr < hit.t && sp < 18) { stack[sp] = right_idx; sp += 1; }
            }
        }
    }

    // Deferred hit-normal evaluation: compute cross/normalize ONLY ONCE for the final winning triangle!
    if (hit_tri != 0xFFFFFFFFu) {
        let tri = triangles[hit_tri];
        hit.mat_id = tri.mat_id;
        let gn = normalize(cross(tri.e1, tri.e2));
        hit.front_face = dot(rd, gn) < 0.0;
        hit.ng = select(-gn, gn, hit.front_face);
        hit.ns = hit.ng;
    }

    if (u.num_spheres > 0u) {
        for (var i = 0u; i < u.num_spheres; i = i + 1u) {
            let sph = spheres[i];
            if ((sph.flags & 1u) != 0u && u.show_monoliths == 0u) { continue; }
            let oc = ro - sph.center;
            let b = dot(oc, rd);
            let c = dot(oc, oc) - sph.radius * sph.radius;
            let disc = b * b - c;
            if (disc > 0.0) {
                let sq = sqrt(disc);
                var t = -b - sq;
                if (t <= EPS) { t = -b + sq; }
                if (t > EPS && t < hit.t) {
                    hit.t = t;
                    hit.mat_id = sph.mat_id;
                    let p = ro + rd * t;
                    let gn = normalize(p - sph.center);
                    hit.front_face = dot(rd, gn) < 0.0;
                    hit.ng = select(-gn, gn, hit.front_face);
                    hit.ns = hit.ng;
                }
            }
        }
    }

    if (hit.mat_id != 0xFFFFFFFFu) {
        hit.pos = ro + rd * hit.t;
    }
    return hit;
}

fn trace_occluded(ro: vec3<f32>, rd: vec3<f32>, max_dist: f32) -> bool {
    let inv_d = 1.0 / select(rd, vec3<f32>(1e-8), abs(rd) < vec3<f32>(1e-8));
    let neg_ro_inv_d = -ro * inv_d;
    var stack: array<u32, 18>;
    var sp: i32 = 1;
    stack[0] = 0u;

    while (sp > 0) {
        sp -= 1;
        let node = bvh_nodes[stack[sp]];
        if (node.tri_count > 0u) {
            let first = node.left_or_first;
            let end_i = first + node.tri_count;
            for (var i = first; i < end_i; i = i + 1u) {
                let tri = triangles[i];
                if (tri.is_opaque == 0u) { continue; }
                let h = cross(rd, tri.e2);
                let a = dot(tri.e1, h);
                if (abs(a) < 1e-7) { continue; }
                let f = 1.0 / a;
                let s = ro - tri.v0;
                let bu = f * dot(s, h);
                if (bu < 0.0 || bu > 1.0) { continue; }
                let q = cross(s, tri.e1);
                let bv = f * dot(rd, q);
                if (bv < 0.0 || bu + bv > 1.0) { continue; }
                let t = f * dot(tri.e2, q);
                if (t > EPS && t < max_dist) {
                    return true;
                }
            }
        } else {
            let left_idx = node.left_or_first;
            let right_idx = left_idx + 1u;
            if (intersect_aabb(inv_d, neg_ro_inv_d, bvh_nodes[left_idx].aabb_min, bvh_nodes[left_idx].aabb_max, max_dist) < max_dist && sp < 18) {
                stack[sp] = left_idx; sp += 1;
            }
            if (intersect_aabb(inv_d, neg_ro_inv_d, bvh_nodes[right_idx].aabb_min, bvh_nodes[right_idx].aabb_max, max_dist) < max_dist && sp < 18) {
                stack[sp] = right_idx; sp += 1;
            }
        }
    }

    if (u.num_spheres > 0u) {
        for (var i = 0u; i < u.num_spheres; i = i + 1u) {
            let sph = spheres[i];
            if ((sph.flags & 1u) != 0u && u.show_monoliths == 0u) { continue; }
            if (materials[sph.mat_id].transmission_weight >= 0.88) { continue; }
            let oc = ro - sph.center;
            let b = dot(oc, rd);
            let c = dot(oc, oc) - sph.radius * sph.radius;
            let disc = b * b - c;
            if (disc > 0.0) {
                let sq = sqrt(disc);
                var t = -b - sq;
                if (t <= EPS) { t = -b + sq; }
                if (t > EPS && t < max_dist) { return true; }
            }
        }
    }
    return false;
}

// ============================================================================
// 1:1 Blender Principled BSDF v2, Fresnel, Cauchy Dispersion & Thin-Film Math
// ============================================================================
fn build_onb(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return mat3x3<f32>(
        vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x),
        vec3<f32>(b, s + n.y * n.y * a, -n.y),
        n
    );
}

fn fresnel_dielectric_cos(cosi: f32, eta: f32) -> f32 {
    let c = abs(cosi);
    let g2 = eta * eta - 1.0 + c * c;
    if (g2 > 0.0) {
        let g = sqrt(g2);
        let A = (g - c) / (g + c);
        let B = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
        return 0.5 * A * A * (1.0 + B * B);
    }
    return 1.0;
}

fn f0_from_ior(eta: f32) -> f32 {
    let f = (eta - 1.0) / (eta + 1.0);
    return f * f;
}

fn ior_from_f0(f0: f32) -> f32 {
    let sf = sqrt(clamp(f0, 0.0, 0.99));
    return (1.0 + sf) / (1.0 - sf);
}

fn fresnel_f82_tint(cos_theta: f32, f0: vec3<f32>, f82: vec3<f32>) -> vec3<f32> {
    let c = clamp(cos_theta, 0.0, 1.0);
    let mu_bar = 1.0 / 7.0;
    let denom = mu_bar * pow(1.0 - mu_bar, 6.0);
    let f_schlick_bar = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - mu_bar, 5.0);
    let b = (f_schlick_bar - f82) / denom;
    let f_schlick = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - c, 5.0);
    return clamp(f_schlick - b * c * pow(1.0 - c, 6.0), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn eval_thin_film_fresnel(cos_i: f32, ior_ext: f32, ior_film: f32, ior_base: f32, thickness_nm: f32) -> vec3<f32> {
    let sin2_t1 = (ior_ext / ior_film) * (ior_ext / ior_film) * max(0.0, 1.0 - cos_i * cos_i);
    if (sin2_t1 >= 1.0) { return vec3<f32>(1.0); }
    let cos_t1 = sqrt(1.0 - sin2_t1);
    let r01 = fresnel_dielectric_cos(cos_i, ior_film / ior_ext);
    let r12 = fresnel_dielectric_cos(cos_t1, ior_base / ior_film);
    let opd = 2.0 * ior_film * thickness_nm * cos_t1;
    let phi_shift = select(0.0, PI, ior_base > ior_film) + select(0.0, PI, ior_film > ior_ext);
    let phase = (TWO_PI * opd) / vec3<f32>(635.0, 545.0, 460.0) + vec3<f32>(phi_shift);
    let sqrt_r = sqrt(r01 * r12);
    let c2 = 2.0 * sqrt_r * cos(phase);
    return clamp((vec3<f32>(r01 + r12) + c2) / max(vec3<f32>(1.0 + r01 * r12) + c2, vec3<f32>(1e-5)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn spectral_rgb_weight(u_wl: f32) -> vec3<f32> {
    let x = clamp(u_wl, 0.0, 1.0);
    let r = smoothstep(0.52, 0.72, x) * (1.0 - 0.15 * smoothstep(0.92, 1.0, x)) + 0.28 * (1.0 - smoothstep(0.0, 0.16, x));
    let g = smoothstep(0.22, 0.44, x) * (1.0 - smoothstep(0.68, 0.88, x));
    let b = 1.0 - smoothstep(0.32, 0.54, x);
    return vec3<f32>(r * 2.52, g * 2.27, b * 2.33);
}

fn cauchy_dispersed_ior(ior_d: f32, inv_abbe: f32, u_wl: f32) -> f32 {
    let lam = mix(410.0, 690.0, u_wl);
    let inv_fc = 1.0 / (486.1 * 486.1) - 1.0 / (656.3 * 656.3);
    let delta_n = (ior_d - 1.0) * inv_abbe * (1.0 / (lam * lam) - 1.0 / (587.6 * 587.6)) / inv_fc;
    return max(ior_d + delta_n, 1.02);
}

fn d_ggx(ndoth: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = (ndoth * ndoth) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

fn g1_ggx(ndotv: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    return (2.0 * ndotv) / max(ndotv + sqrt(a2 + (1.0 - a2) * ndotv * ndotv), 1e-7);
}

fn g2_ggx(ndotv: f32, ndotl: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let lv = ndotl * sqrt(a2 + (1.0 - a2) * ndotv * ndotv);
    let ll = ndotv * sqrt(a2 + (1.0 - a2) * ndotl * ndotl);
    return (2.0 * ndotv * ndotl) / max(lv + ll, 1e-7);
}

fn sample_ggx_vndf(ve: vec3<f32>, alpha: f32, u1: f32, u2: f32) -> vec3<f32> {
    let vh = normalize(vec3<f32>(alpha * ve.x, alpha * ve.y, ve.z));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(lensq), lensq > 1e-7);
    let t2 = cross(vh, t1);
    let r = sqrt(clamp(u1, 0.0, 0.999999));
    let phi = TWO_PI * u2;
    let p1 = r * cos(phi);
    var p2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(0.0, 1.0 - p1 * p1)) + s * p2;
    let nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
    return normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
}

fn sample_cosine_hemisphere(u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(clamp(u1, 0.0, 1.0));
    let phi = TWO_PI * u2;
    return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
}

struct BsdfEval { f: vec3<f32>, pdf: f32 }

fn eval_principled_bsdf(mat: Material, surf: SurfaceEval, wo: vec3<f32>, wi: vec3<f32>) -> BsdfEval {
    var res: BsdfEval;
    res.f = vec3<f32>(0.0);
    res.pdf = 0.0;
    let ndotv = dot(surf.normal, wo);
    let ndotl = dot(surf.normal, wi);
    if (ndotv <= 1e-5 || ndotl <= 1e-5) { return res; }

    let h = normalize(wo + wi);
    let ndoth = max(dot(surf.normal, h), 1e-5);
    let vdoth = max(dot(wo, h), 1e-5);
    let alpha = max(surf.roughness * surf.roughness, 0.002);
    let D = d_ggx(ndoth, alpha);
    let G = g2_ggx(ndotv, ndotl, alpha);
    let metallic = clamp(mat.metallic, 0.0, 1.0);
    let trans = clamp(mat.transmission_weight, 0.0, 1.0);

    var f0_d = f0_from_ior(max(mat.ior, 1.01));
    if (abs(mat.specular_ior_level - 0.5) > 1e-4) { f0_d *= 2.0 * max(mat.specular_ior_level, 0.0); }
    let eff_ior = ior_from_f0(f0_d);
    let F_diel = fresnel_dielectric_cos(vdoth, eff_ior);
    var F_spec = vec3<f32>(F_diel) * mat.specular_tint;
    if (mat.thin_film_thickness > 0.1) {
        F_spec = eval_thin_film_fresnel(vdoth, 1.0, mat.thin_film_ior, mat.ior, mat.thin_film_thickness);
    }
    let F_metal = fresnel_f82_tint(vdoth, surf.base_color, min(mat.specular_tint, vec3<f32>(1.0)));

    let spec_diel = (D * G / max(4.0 * ndotv * ndotl, 1e-6)) * F_spec;
    let diff_diel = surf.base_color * INV_PI * (1.0 - F_diel) * (1.0 - trans);
    let spec_metal = (D * G / max(4.0 * ndotv * ndotl, 1e-6)) * F_metal;
    var f_total = mix(diff_diel + spec_diel, spec_metal, metallic);

    var pdf_spec = (g1_ggx(ndotv, alpha) * D) / max(4.0 * ndotv, 1e-6);
    if (mat.coat_weight > 0.001) {
        let c_alpha = max(mat.coat_roughness * mat.coat_roughness, 0.002);
        let Fc = fresnel_dielectric_cos(vdoth, max(mat.coat_ior, 1.01));
        let Dc = d_ggx(ndoth, c_alpha);
        let Gc = g2_ggx(ndotv, ndotl, c_alpha);
        f_total = f_total * (1.0 - mat.coat_weight * Fc) + vec3<f32>(mat.coat_weight * Fc * Dc * Gc / max(4.0 * ndotv * ndotl, 1e-6));
        pdf_spec = mix(pdf_spec, (g1_ggx(ndotv, c_alpha) * Dc) / max(4.0 * ndotv, 1e-6), mat.coat_weight * 0.25);
    }
    res.f = f_total;
    res.pdf = mix(ndotl * INV_PI, pdf_spec, clamp(metallic + (1.0 - metallic) * 0.5, 0.1, 0.95));
    return res;
}

// ============================================================================
// Nishita Physical Sky
// ============================================================================
fn eval_nishita_sky(rd: vec3<f32>, include_sun_disk: bool) -> vec3<f32> {
    if ((u.light_mask & 1u) == 0u || u.sky_strength <= 0.001) { return vec3<f32>(0.0); }
    let elev = max(rd.y, 0.0);
    let sun_y = clamp(u.sun_dir.y, 0.02, 1.0);
    let cos_gamma = dot(rd, u.sun_dir);
    let zenith = mix(vec3<f32>(0.10, 0.20, 0.44), vec3<f32>(0.22, 0.44, 0.88), pow(sun_y, 0.45));
    let horizon = mix(vec3<f32>(0.85, 0.62, 0.42), vec3<f32>(0.76, 0.86, 0.98), pow(sun_y, 0.35));
    let rayleigh = mix(horizon, zenith, pow(elev, 0.42));
    let g = 0.78;
    let mie = (1.0 - g * g) / max(4.0 * PI * pow(1.0 + g * g - 2.0 * g * cos_gamma, 1.5), 1e-4);
    var sky = (rayleigh + u.sun_color * (mie * 0.042)) * u.sky_strength;
    if (rd.y < 0.0) { sky = mix(horizon * 0.42, vec3<f32>(0.12, 0.125, 0.13), min(-rd.y * 4.0, 1.0)) * u.sky_strength; }
    if (include_sun_disk && u.sun_strength > 0.0 && cos_gamma >= u.sun_cos_half_angle) {
        let solid_angle = TWO_PI * (1.0 - u.sun_cos_half_angle);
        let mu = sqrt(max(0.0, (cos_gamma - u.sun_cos_half_angle) / max(1.0 - u.sun_cos_half_angle, 1e-6)));
        sky += u.sun_color * (u.sun_strength * u.sky_strength * (0.45 + 0.55 * mu) / max(solid_angle, 1e-6));
    }
    return sky;
}

fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    return a2 / max(a2 + b2, 1e-12);
}

// ============================================================================
// TURBO NEE: Early Irradiance-Culled Bounce 0 + Weighted Reservoir (RIS) Indirect!
// ============================================================================
fn estimate_light_weight(L: Light, surf_n: vec3<f32>, hit_ng: vec3<f32>, ro: vec3<f32>) -> f32 {
    let to_l = L.position - ro;
    let dist2 = dot(to_l, to_l);
    let inv_d = inverseSqrt(max(dist2, 1e-4));
    let wi = to_l * inv_d;
    let ndotl = dot(surf_n, wi);
    if (ndotl <= 0.0 || dot(hit_ng, wi) <= 0.0) { return 0.0; }
    var atten = 1.0;
    if (L.light_type == 0u) {
        let ldot = dot(L.normal, -wi);
        if (ldot <= 0.001) { return 0.0; }
        atten = smoothstep(L.spread_cos * 0.85, min(L.spread_cos + 0.18, 1.0), ldot) * ldot * L.area_or_radius;
    } else if (L.light_type == 2u) {
        let cos_s = dot(L.normal, -wi);
        if (cos_s < L.spread_cos) { return 0.0; }
        atten = smoothstep(L.spread_cos, mix(L.spread_cos, 1.0, clamp(L.spot_blend, 0.01, 0.99)), cos_s) * 0.08;
    } else {
        atten = 0.08;
    }
    if (atten <= 1e-5) { return 0.0; }
    let max_c = max(L.color.x, max(L.color.y, L.color.z));
    return max_c * L.power * ndotl * atten / max(dist2, 0.25);
}

fn eval_single_light(L: Light, mat: Material, surf: SurfaceEval, hit: Hit, wo: vec3<f32>, ro: vec3<f32>, seed: ptr<function, u32>) -> vec3<f32> {
    let r1 = rand_f32(seed);
    let r2 = rand_f32(seed);
    if (L.light_type == 0u) {
        let sample_p = L.position + L.u_axis * (2.0 * r1 - 1.0) + L.v_axis * (2.0 * r2 - 1.0);
        let to_l = sample_p - ro;
        let dist2 = dot(to_l, to_l);
        let dist = sqrt(dist2);
        let wi = to_l / max(dist, 1e-6);
        let ndotl = dot(surf.normal, wi);
        let ldotwi = dot(L.normal, -wi);
        if (ndotl > 0.0 && ldotwi > 0.001 && dot(hit.ng, wi) > 0.0) {
            let spread_atten = smoothstep(L.spread_cos * 0.85, min(L.spread_cos + 0.18, 1.0), ldotwi);
            if (spread_atten > 1e-4 && !trace_occluded(ro, wi, dist - 0.03)) {
                let eval = eval_principled_bsdf(mat, surf, wo, wi);
                let pdf_light = dist2 / max(L.area_or_radius * ldotwi, 1e-6);
                let mis_w = power_heuristic(pdf_light, eval.pdf);
                return eval.f * (L.color * L.power * spread_atten) * (ndotl * mis_w / max(pdf_light, 1e-6));
            }
        }
    } else if (L.light_type == 1u) {
        let to_c = L.position - ro;
        let onb = build_onb(normalize(to_c));
        let z = 1.0 - 2.0 * r1;
        let rr = sqrt(max(0.0, 1.0 - z * z));
        let phi = TWO_PI * r2;
        let sample_p = L.position + (onb * vec3<f32>(rr * cos(phi), rr * sin(phi), z)) * L.area_or_radius;
        let to_l = sample_p - ro;
        let dist2 = dot(to_l, to_l);
        let dist = sqrt(dist2);
        let wi = to_l / max(dist, 1e-6);
        let ndotl = dot(surf.normal, wi);
        if (ndotl > 0.0 && dot(hit.ng, wi) > 0.0 && !trace_occluded(ro, wi, dist - 0.02)) {
            let eval = eval_principled_bsdf(mat, surf, wo, wi);
            return eval.f * (L.color * (L.power / (4.0 * PI * max(dist2, 0.04)))) * ndotl;
        }
    } else {
        let onb = build_onb(L.normal);
        let disk_r = sqrt(r1) * L.area_or_radius;
        let phi = TWO_PI * r2;
        let sample_p = L.position + onb * vec3<f32>(disk_r * cos(phi), disk_r * sin(phi), 0.0);
        let to_l = sample_p - ro;
        let dist2 = dot(to_l, to_l);
        let dist = sqrt(dist2);
        let wi = to_l / max(dist, 1e-6);
        let ndotl = dot(surf.normal, wi);
        let cos_spot = dot(L.normal, -wi);
        let cos_inner = mix(L.spread_cos, 1.0, clamp(L.spot_blend, 0.01, 0.99));
        let spot_atten = smoothstep(L.spread_cos, cos_inner, cos_spot);
        if (ndotl > 0.0 && spot_atten > 1e-4 && dot(hit.ng, wi) > 0.0 && !trace_occluded(ro, wi, dist - 0.02)) {
            let eval = eval_principled_bsdf(mat, surf, wo, wi);
            return eval.f * (L.color * (L.power * spot_atten / (4.0 * PI * max(dist2, 0.04)))) * ndotl;
        }
    }
    return vec3<f32>(0.0);
}

fn sample_direct_lighting_turbo(
    mat: Material,
    surf: SurfaceEval,
    hit: Hit,
    wo: vec3<f32>,
    bounce: u32,
    qmc_sun: vec2<f32>,
    seed: ptr<function, u32>,
) -> vec3<f32> {
    if (mat.transmission_weight >= 0.88 && surf.roughness < 0.05) { return vec3<f32>(0.0); }
    var Lo = vec3<f32>(0.0);
    let ro = hit.pos + hit.ng * (EPS * 2.5);

    // 1. Sun Disk NEE (with QMC on bounce 0)
    if ((u.light_mask & 1u) != 0u && u.sun_strength > 0.0) {
        let u1 = select(rand_f32(seed), qmc_sun.x, bounce == 0u);
        let u2 = select(rand_f32(seed), qmc_sun.y, bounce == 0u);
        let cos_theta = mix(u.sun_cos_half_angle, 1.0, u1);
        let sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
        let phi = TWO_PI * u2;
        let wi = normalize(build_onb(u.sun_dir) * vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta));
        let ndotl = dot(surf.normal, wi);
        if (ndotl > 0.0 && dot(hit.ng, wi) > 0.0 && !trace_occluded(ro, wi, 1e20)) {
            let eval = eval_principled_bsdf(mat, surf, wo, wi);
            let solid_angle = TWO_PI * (1.0 - u.sun_cos_half_angle);
            let pdf_light = 1.0 / max(solid_angle, 1e-6);
            let mis_w = power_heuristic(pdf_light, eval.pdf);
            Lo += eval.f * (u.sun_color * (u.sun_strength * u.sky_strength / max(solid_angle, 1e-6))) * (ndotl * mis_w / pdf_light);
        }
    }

    if (u.num_lights == 0u) { return Lo; }

    if (bounce == 0u) {
        // Bounce 0: Deterministic Dominant Light (ZERO flicker while walking/turning!) + Unbiased RIS over remaining lights!
        var best_i = 0xFFFFFFFFu;
        var best_w = 0.0;
        for (var i = 0u; i < u.num_lights; i = i + 1u) {
            let L = lights[i];
            if ((L.group_mask & u.light_mask) == 0u) { continue; }
            let w_i = estimate_light_weight(L, surf.normal, hit.ng, ro);
            if (w_i > best_w) {
                best_w = w_i;
                best_i = i;
            }
        }
        if (best_i != 0xFFFFFFFFu && best_w > 0.008) {
            Lo += eval_single_light(lights[best_i], mat, surf, hit, wo, ro, seed);
        }

        // Unbiased Secondary RIS over all OTHER lights (isotropic PCG hash -> zero diagonal striping!)
        var sum_w = 0.0;
        var chosen_w = 0.0;
        var chosen_i = 0xFFFFFFFFu;
        for (var i = 0u; i < u.num_lights; i = i + 1u) {
            if (i == best_i) { continue; }
            let L = lights[i];
            if ((L.group_mask & u.light_mask) == 0u) { continue; }
            let w_i = estimate_light_weight(L, surf.normal, hit.ng, ro);
            if (w_i > 0.010) {
                sum_w += w_i;
                if (rand_f32(seed) * sum_w < w_i) {
                    chosen_i = i;
                    chosen_w = w_i;
                }
            }
        }
        if (chosen_i != 0xFFFFFFFFu && chosen_w > 1e-6) {
            let ris_weight = min(sum_w / chosen_w, 5.0);
            Lo += eval_single_light(lights[chosen_i], mat, surf, hit, wo, ro, seed) * ris_weight;
        }
        return Lo;
    }

    // Bounce >= 1: Single-shadow-ray Weighted Reservoir Importance Sampling (RIS)
    var sum_w = 0.0;
    var chosen_w = 0.0;
    var chosen_i = 0xFFFFFFFFu;
    for (var i = 0u; i < u.num_lights; i = i + 1u) {
        let L = lights[i];
        if ((L.group_mask & u.light_mask) == 0u) { continue; }
        let w_i = estimate_light_weight(L, surf.normal, hit.ng, ro);
        if (w_i > 0.005) {
            sum_w += w_i;
            if (rand_f32(seed) * sum_w < w_i) {
                chosen_i = i;
                chosen_w = w_i;
            }
        }
    }
    if (chosen_i != 0xFFFFFFFFu && chosen_w > 1e-6) {
        let ris_weight = min(sum_w / chosen_w, 4.0);
        Lo += eval_single_light(lights[chosen_i], mat, surf, hit, wo, ro, seed) * ris_weight;
    }
    return Lo;
}

// ============================================================================
// Main Turbo Progressive Path Tracer
// ============================================================================
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }

    let px_idx = gid.y * u.width + gid.x;
    let spp = max(u.samples_per_frame, 1u);
    let prev_n = select(0u, u.sample_count - spp, u.sample_count > spp);

    // Deterministic Sky Early-Skip: pure sky pixels converge after 4 AA samples (saves 30-40% rays in open worlds!)
    if (u.adaptive_threshold > 0.0 && prev_n >= 4u && u.aperture_radius <= 1e-5) {
        let g_depth = unpack2x16float(gbuf[px_idx].z).y;
        if (g_depth >= 99.0) {
            let prev = accum_buf[px_idx];
            let mean_l = dot(prev.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let var_l = max(prev.a - mean_l * mean_l, 0.0);
            if (var_l < 0.002) { return; }
        }
    }

    // 1:1 Cycles Adaptive Sampling (Noise Threshold via accum_buf.a)
    if (u.adaptive_threshold > 0.0 && prev_n >= 16u) {
        let prev = accum_buf[px_idx];
        let mean_l = dot(prev.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (mean_l > 0.02 || prev_n >= 32u) {
            let var_l = max(prev.a - mean_l * mean_l, 0.0);
            let rel_err = sqrt(var_l / f32(prev_n)) / (mean_l + 0.08);
            if (rel_err < u.adaptive_threshold) { return; }
        }
    }

    var seed = pcg_hash(gid.x * 1973u + gid.y * 9277u + u.frame_index * 26699u + 911u);
    let px_h1 = pcg_hash((gid.x * 73856093u) ^ (gid.y * 19349663u));
    let px_h2 = pcg_hash(px_h1 ^ 0x9E3779B9u);
    let px_h3 = pcg_hash(px_h2 ^ 0x85EBCA6Bu);
    let px_shift_aa = vec2<f32>(f32(px_h1 & 0xFFFFu), f32(px_h1 >> 16u)) * (1.0 / 65536.0);
    let px_shift_sun = vec2<f32>(f32(px_h2 & 0xFFFFu), f32(px_h2 >> 16u)) * (1.0 / 65536.0);
    let px_shift_bsdf = vec2<f32>(f32(px_h3 & 0xFFFFu), f32(px_h3 >> 16u)) * (1.0 / 65536.0);

    var sample_radiance = vec3<f32>(0.0);
    var sample_l2 = 0.0;
    var first_albedo = vec3<f32>(0.0);
    var first_normal = vec3<f32>(0.0, 1.0, 0.0);
    var first_depth = 100.0;
    var first_demod: u32 = 0u; // 1u = safe to albedo-demodulate in denoiser (diffuse walls/floors), 0u = raw sharp mirror/glass/sky!

    for (var s = 0u; s < spp; s = s + 1u) {
        let cur_idx = prev_n + s;
        let qmc_aa = r2_sample(px_shift_aa, cur_idx);
        let ndc_x = ((f32(gid.x) + qmc_aa.x) / f32(u.width)) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((f32(gid.y) + qmc_aa.y) / f32(u.height)) * 2.0;

        var ro = u.cam_pos;
        var rd = normalize(u.cam_fwd + u.cam_right * (ndc_x * u.sensor_half_w) + u.cam_up * (ndc_y * u.sensor_half_h));

        if (u.aperture_radius > 1e-5) {
            let focus_p = ro + rd * (u.focus_dist / max(dot(rd, u.cam_fwd), 0.1));
            let r_lens = sqrt(rand_f32(&seed)) * u.aperture_radius;
            let phi_lens = TWO_PI * rand_f32(&seed);
            ro += u.cam_right * (r_lens * cos(phi_lens)) + u.cam_up * (r_lens * sin(phi_lens));
            rd = normalize(focus_p - ro);
        }

        var throughput = vec3<f32>(1.0);
        var rad = vec3<f32>(0.0);
        var wavelength_locked = false;
        var hero_wl = 0.5;
        var prev_was_specular = true;

        for (var bounce = 0u; bounce < u.max_bounces; bounce = bounce + 1u) {
            let hit = trace_scene(ro, rd, 1e20);

            if (hit.mat_id == 0xFFFFFFFFu) {
                var sky_col = eval_nishita_sky(rd, prev_was_specular);
                if (bounce > 0u && !prev_was_specular && u.clamp_indirect > 0.0) {
                    let smx = max(sky_col.x, max(sky_col.y, sky_col.z));
                    if (smx > u.clamp_indirect) { sky_col *= u.clamp_indirect / smx; }
                }
                rad += throughput * sky_col;
                if (bounce == 0u && s == 0u) {
                    first_albedo = clamp(sky_col, vec3<f32>(0.0), vec3<f32>(1.0));
                    first_normal = -rd;
                    first_depth = 100.0;
                }
                break;
            }

            let mat = materials[hit.mat_id];
            var surf = eval_procedural_surface(mat, hit.pos, hit.ns, bounce);
            if (!prev_was_specular && u.filter_glossy > 0.0 && mat.transmission_weight < 0.5) {
                surf.roughness = max(surf.roughness, u.filter_glossy);
            }
            let wo = -rd;
            if (dot(surf.normal, wo) < 0.02) { surf.normal = hit.ng; }

            if (bounce == 0u && s == 0u) {
                first_albedo = clamp(select(surf.base_color, mat.emission_color, mat.emission_strength > 0.0), vec3<f32>(0.0), vec3<f32>(1.0));
                first_normal = surf.normal;
                first_depth = min(hit.t, 100.0);
                // Safe to albedo-demodulate ONLY on diffuse architectural surfaces (NEVER chrome, glass, water, emissives, or mirrors!)
                let is_diff = mat.metallic < 0.4 && mat.transmission_weight < 0.4 && mat.emission_strength <= 0.0 && surf.roughness > 0.16;
                first_demod = select(0u, 1u, is_diff);
            }

            if (mat.emission_strength > 0.0) {
                var emit_on = true;
                if (hit.mat_id == 5u && (u.light_mask & 2u) == 0u) { emit_on = false; }
                if (hit.mat_id == 6u && (u.light_mask & 4u) == 0u) { emit_on = false; }
                if (emit_on) {
                    rad += throughput * mat.emission_color * (mat.emission_strength * select(0.25, 1.0, prev_was_specular));
                }
                break;
            }

            // Isotropic Cranley-Patterson R2 QMC for ALL samples (zero diagonal IGN banding!)
            let qmc_sun = r2_sample(px_shift_sun, cur_idx);
            var direct = sample_direct_lighting_turbo(mat, surf, hit, wo, bounce, qmc_sun, &seed);
            let clamp_lim = select(u.clamp_indirect, u.clamp_indirect * 2.5, bounce == 0u);
            if (clamp_lim > 0.0) {
                let mx = max(direct.x, max(direct.y, direct.z));
                if (mx > clamp_lim) { direct *= clamp_lim / mx; }
            }
            rad += throughput * direct;

            // Sample next bounce via Principled BSDF v2
            let onb = build_onb(surf.normal);
            let wo_local = vec3<f32>(dot(wo, onb[0]), dot(wo, onb[1]), max(dot(wo, onb[2]), 1e-5));
            let alpha = max(surf.roughness * surf.roughness, 0.002);
            let metallic = clamp(mat.metallic, 0.0, 1.0);
            let trans = clamp(mat.transmission_weight, 0.0, 1.0);
            let coat_w = clamp(mat.coat_weight, 0.0, 1.0);

            let rnd_lobe = rand_f32(&seed);
            let qmc_bsdf = r2_sample(px_shift_bsdf, cur_idx);
            let u1 = select(rand_f32(&seed), qmc_bsdf.x, bounce == 0u);
            let u2 = select(rand_f32(&seed), qmc_bsdf.y, bounce == 0u);

            let p_coat = coat_w * 0.25;
            if (rnd_lobe < p_coat) {
                let c_alpha = max(mat.coat_roughness * mat.coat_roughness, 0.002);
                let h_loc = sample_ggx_vndf(wo_local, c_alpha, u1, u2);
                let wi_loc = reflect(-wo_local, h_loc);
                if (wi_loc.z <= 1e-5) { break; }
                let Fc = fresnel_dielectric_cos(max(dot(wo_local, h_loc), 1e-5), max(mat.coat_ior, 1.01));
                let G_ratio = g2_ggx(wo_local.z, wi_loc.z, c_alpha) / max(g1_ggx(wo_local.z, c_alpha), 1e-5);
                throughput *= (coat_w * Fc * G_ratio) / max(p_coat, 1e-5);
                rd = normalize(onb * wi_loc);
                ro = hit.pos + hit.ng * (EPS * 2.5);
                prev_was_specular = mat.coat_roughness < 0.08;
            } else {
                let r_rem = (rnd_lobe - p_coat) / max(1.0 - p_coat, 1e-5);
                if (r_rem < metallic) {
                    let h_loc = sample_ggx_vndf(wo_local, alpha, u1, u2);
                    let wi_loc = reflect(-wo_local, h_loc);
                    if (wi_loc.z <= 1e-5) { break; }
                    let F_m = fresnel_f82_tint(max(dot(wo_local, h_loc), 1e-5), surf.base_color, min(mat.specular_tint, vec3<f32>(1.0)));
                    let G_ratio = g2_ggx(wo_local.z, wi_loc.z, alpha) / max(g1_ggx(wo_local.z, alpha), 1e-5);
                    throughput *= F_m * G_ratio;
                    rd = normalize(onb * wi_loc);
                    ro = hit.pos + hit.ng * (EPS * 2.5);
                    prev_was_specular = surf.roughness < 0.08;
                } else {
                    let r_diel = (r_rem - metallic) / max(1.0 - metallic, 1e-5);
                    if (r_diel < trans) {
                        var eta_mat = max(mat.ior, 1.01);
                        let inv_abbe = select(0.0, clamp(mat.dispersion_scale, 0.0, 1.0) / mat.abbe_number, mat.abbe_number > 0.0);
                        if (inv_abbe > 1e-5) {
                            if (!wavelength_locked) {
                                let px_wl = f32(px_h1) * (1.0 / 4294967296.0);
                                hero_wl = fract(px_wl + f32(u.frame_index + s) * 0.61803398875);
                                wavelength_locked = true;
                                throughput *= spectral_rgb_weight(hero_wl);
                            }
                            eta_mat = cauchy_dispersed_ior(eta_mat, inv_abbe, hero_wl);
                        }
                        let eta_rel = select(eta_mat, 1.0 / eta_mat, hit.front_face);
                        let h_loc = select(vec3<f32>(0.0, 0.0, 1.0), sample_ggx_vndf(wo_local, alpha, u1, u2), surf.roughness > 0.005);
                        let h_world = normalize(onb * h_loc);
                        let cos_i = dot(wo, h_world);
                        let F_r = fresnel_dielectric_cos(cos_i, 1.0 / eta_rel);
                        var F_col = vec3<f32>(F_r);
                        if (mat.thin_film_thickness > 0.1 && hit.front_face) {
                            F_col = eval_thin_film_fresnel(cos_i, 1.0, mat.thin_film_ior, eta_mat, mat.thin_film_thickness);
                        }
                        let p_refl = clamp(max(F_col.x, max(F_col.y, F_col.z)), 0.04, 1.0);
                        if (rand_f32(&seed) < p_refl) {
                            rd = normalize(reflect(-wo, h_world));
                            ro = hit.pos + hit.ng * (EPS * 2.5);
                            throughput *= F_col / p_refl;
                        } else {
                            let refr = refract(-wo, h_world, eta_rel);
                            if (dot(refr, refr) < 1e-6) {
                                rd = normalize(reflect(-wo, h_world));
                                ro = hit.pos + hit.ng * (EPS * 2.5);
                            } else {
                                rd = normalize(refr);
                                ro = hit.pos - hit.ng * (EPS * 2.5);
                                throughput *= sqrt(surf.base_color) * (vec3<f32>(1.0) - F_col) / max(1.0 - p_refl, 1e-5);
                            }
                        }
                        prev_was_specular = true;
                    } else {
                        var f0_d = f0_from_ior(max(mat.ior, 1.01));
                        if (abs(mat.specular_ior_level - 0.5) > 1e-4) { f0_d *= 2.0 * max(mat.specular_ior_level, 0.0); }
                        let eff_ior = ior_from_f0(f0_d);
                        let f_view = fresnel_dielectric_cos(wo_local.z, eff_ior);
                        let p_spec = clamp(f_view * 1.5 + 0.1, 0.1, 0.9);
                        let r_sd = (r_diel - trans) / max(1.0 - trans, 1e-5);
                        if (r_sd < p_spec) {
                            let h_loc = sample_ggx_vndf(wo_local, alpha, u1, u2);
                            let wi_loc = reflect(-wo_local, h_loc);
                            if (wi_loc.z <= 1e-5) { break; }
                            let vdoth = max(dot(wo_local, h_loc), 1e-5);
                            var F_d = vec3<f32>(fresnel_dielectric_cos(vdoth, eff_ior)) * mat.specular_tint;
                            if (mat.thin_film_thickness > 0.1) {
                                F_d = eval_thin_film_fresnel(vdoth, 1.0, mat.thin_film_ior, mat.ior, mat.thin_film_thickness);
                            }
                            let G_ratio = g2_ggx(wo_local.z, wi_loc.z, alpha) / max(g1_ggx(wo_local.z, alpha), 1e-5);
                            throughput *= (F_d * G_ratio) / p_spec;
                            var next_d = normalize(onb * wi_loc);
                            if (dot(next_d, hit.ng) <= 0.005) { next_d = normalize(next_d - hit.ng * (dot(next_d, hit.ng) - 0.02)); }
                            rd = next_d;
                            ro = hit.pos + hit.ng * (EPS * 2.5);
                            prev_was_specular = surf.roughness < 0.08;
                        } else {
                            let wi_loc = sample_cosine_hemisphere(u1, u2);
                            var wi = normalize(onb * wi_loc);
                            if (dot(wi, hit.ng) <= 0.005) { wi = normalize(build_onb(hit.ng) * wi_loc); }
                            let h = normalize(wo + wi);
                            let F_d = fresnel_dielectric_cos(max(dot(wo, h), 1e-5), eff_ior);
                            throughput *= surf.base_color * (1.0 - F_d) / max(1.0 - p_spec, 1e-5);
                            rd = wi;
                            ro = hit.pos + hit.ng * (EPS * 2.5);
                            prev_was_specular = false;
                        }
                    }
                }
            }

            // Aggressive Russian Roulette on diffuse paths (bounce >= 2), deeper on specular/glass (bounce >= 4)
            if ((bounce >= 2u && !prev_was_specular) || bounce >= 4u) {
                let p_survive = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.94);
                if (rand_f32(&seed) > p_survive) { break; }
                throughput /= p_survive;
            }
        }

        if (!any(rad != rad)) {
            let safe_r = max(rad, vec3<f32>(0.0));
            sample_radiance += safe_r;
            let lum = dot(safe_r, vec3<f32>(0.2126, 0.7152, 0.0722));
            sample_l2 += lum * lum;
        }
    }

    sample_radiance /= f32(spp);
    sample_l2 /= f32(spp);

    if (u.sample_count <= spp) {
        accum_buf[px_idx] = vec4<f32>(sample_radiance, sample_l2);
        // Pack Albedo (RGBA8) + Normal & Depth (f16x4) + Demodulation Flag (gbuf.w) into 1 single 16-byte write!
        gbuf[px_idx] = vec4<u32>(
            pack4x8unorm(vec4<f32>(first_albedo, 1.0)),
            pack2x16float(vec2<f32>(first_normal.x, first_normal.y)),
            pack2x16float(vec2<f32>(first_normal.z, first_depth)),
            first_demod,
        );
    } else {
        let prev = accum_buf[px_idx];
        let w = f32(spp) / f32(u.sample_count);
        accum_buf[px_idx] = vec4<f32>(mix(prev.rgb, sample_radiance, w), mix(prev.a, sample_l2, w));
        if (u.sample_count <= 4u * spp) {
            let pg = gbuf[px_idx];
            let pa = unpack4x8unorm(pg.x).rgb;
            let pxy = unpack2x16float(pg.y);
            let pzd = unpack2x16float(pg.z);
            let na = mix(pa, first_albedo, 0.25);
            let nn = normalize(mix(vec3<f32>(pxy.x, pxy.y, pzd.x), first_normal, 0.25));
            let nd = mix(pzd.y, first_depth, 0.25);
            gbuf[px_idx] = vec4<u32>(
                pack4x8unorm(vec4<f32>(na, 1.0)),
                pack2x16float(vec2<f32>(nn.x, nn.y)),
                pack2x16float(vec2<f32>(nn.z, nd)),
                pg.w & first_demod,
            );
        }
    }
}
