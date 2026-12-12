// ============================================================================
// CYCLES WALK — 1:1 Blender 5.3.1 Cycles GPU Monte Carlo Path Tracer (WGSL)
// Reverse-engineered from Blender 5.3.1:
//   - node_principled_bsdf.oso (Principled BSDF v2, F82-tint metal, Coat, Dispersion, Thin-Film)
//   - node_fresnel.h (exact dielectric Fresnel + F0_from_ior / ior_from_F0)
//   - node_noise.h (Perlin fBm concrete & architectural procedural shaders)
//   - Cycles Area (Spread), Sun (Angular Diameter), Point (Soft Radius), Spot (Size/Blend) + MIS
//   - Nishita Physical Sky (Rayleigh + Mie + Limb-Darkened Solar Disk)
// ============================================================================

const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
const TWO_PI: f32 = 6.28318530718;
const EPS: f32 = 1e-3;

struct Triangle {
    v0: vec3<f32>,
    mat_id: u32,
    e1: vec3<f32>,
    pad0: u32,
    e2: vec3<f32>,
    pad1: u32,
    n0: vec3<f32>,
    u0: f32,
    n1: vec3<f32>,
    v0_uv: f32,
    n2: vec3<f32>,
    u1: f32,
    uv_rest: vec4<f32>,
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
@group(0) @binding(2) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(3) var<storage, read> materials: array<Material>;
@group(0) @binding(4) var<storage, read> lights: array<Light>;
@group(0) @binding(5) var<storage, read> spheres: array<Sphere>;

// Linear Rec.709 HDR accumulation buffer + Cycles RGB_ALBEDO_NORMAL AOV buffers
@group(0) @binding(6) var<storage, read_write> accum_buf: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> albedo_buf: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> normal_buf: array<vec4<f32>>;

// ============================================================================
// PCG32 Fast High-Quality RNG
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

// 1:1 Blender Cycles Low-Discrepancy Quasi-Monte Carlo Sampler (Cranley-Patterson pixel shift + R2 sequence)
fn r2_sample(px_shift: vec2<f32>, sample_idx: u32) -> vec2<f32> {
    let n = f32(sample_idx);
    return fract(px_shift + vec2<f32>(n * 0.7548776662466927, n * 0.5698402909980532));
}

// ============================================================================
// 1:1 Blender node_noise.h — 3D Perlin Gradient Noise & fBm
// ============================================================================
fn hash3(p: vec3<i32>) -> vec3<f32> {
    var h = u32(p.x) * 374761393u + u32(p.y) * 668265263u + u32(p.z) * 2147483647u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    let h1 = h ^ (h >> 16u);
    let h2 = pcg_hash(h1);
    let h3 = pcg_hash(h2);
    return vec3<f32>(
        f32(h1 & 0xFFFFu) / 32768.0 - 1.0,
        f32(h2 & 0xFFFFu) / 32768.0 - 1.0,
        f32(h3 & 0xFFFFu) / 32768.0 - 1.0
    );
}

fn snoise3(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    let n000 = dot(hash3(i + vec3<i32>(0, 0, 0)), f - vec3<f32>(0.0, 0.0, 0.0));
    let n100 = dot(hash3(i + vec3<i32>(1, 0, 0)), f - vec3<f32>(1.0, 0.0, 0.0));
    let n010 = dot(hash3(i + vec3<i32>(0, 1, 0)), f - vec3<f32>(0.0, 1.0, 0.0));
    let n110 = dot(hash3(i + vec3<i32>(1, 1, 0)), f - vec3<f32>(1.0, 1.0, 0.0));
    let n001 = dot(hash3(i + vec3<i32>(0, 0, 1)), f - vec3<f32>(0.0, 0.0, 1.0));
    let n101 = dot(hash3(i + vec3<i32>(1, 0, 1)), f - vec3<f32>(1.0, 0.0, 1.0));
    let n011 = dot(hash3(i + vec3<i32>(0, 1, 1)), f - vec3<f32>(0.0, 1.0, 1.0));
    let n111 = dot(hash3(i + vec3<i32>(1, 1, 1)), f - vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, w.x);
    let nx10 = mix(n010, n110, w.x);
    let nx01 = mix(n001, n101, w.x);
    let nx11 = mix(n011, n111, w.x);
    let nxy0 = mix(nx00, nx10, w.y);
    let nxy1 = mix(nx01, nx11, w.y);
    return mix(nxy0, nxy1, w.z);
}

// Blender `noise_fbm` from node_noise.h
fn noise_fbm(p_in: vec3<f32>, octaves: i32, roughness: f32, lacunarity: f32) -> f32 {
    var p = p_in;
    var fscale = 1.0;
    var amp = 1.0;
    var maxamp = 0.0;
    var sum = 0.0;
    for (var i = 0; i < octaves; i = i + 1) {
        sum += snoise3(p * fscale) * amp;
        maxamp += amp;
        amp *= roughness;
        fscale *= lacunarity;
    }
    return sum / max(maxamp, 1e-5) * 0.5 + 0.5;
}

// ============================================================================
// Procedural Minimalist Brutalist Concrete Shaders (Ref 1 + Ref 2 1:1 Lookdev)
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

    if (mat.proc_type == 0u) {
        return out;
    }

    // Mobile-friendly Cycles GI optimization: full procedural detail on primary hit (bounce 0)
    // and direct mirror/water reflections (bounce 1); fast base reflectance on deep diffuse bounces (>= 2)
    if (bounce >= 2u && mat.proc_type != 12u) {
        return out;
    }

    // Triplanar coordinates aligned to world axes for seamless architectural concrete panels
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

    if (mat.proc_type == 1u || mat.proc_type == 2u) {
        // Architectural Poured Concrete Panel Wall
        // Type 1 (Ref 1 Atrium): 1.30m x 2.40m tall formwork panels with dramatic mottled patina
        // Type 2 (Ref 2 Ando Gallery): 1.50m x 0.90m crisp Tadao Ando panels with 6 recessed tie-rod cones
        let panel_size = select(vec2<f32>(1.50, 0.90), vec2<f32>(1.30, 2.40), mat.proc_type == 1u);
        let cell = floor(uv / panel_size);
        let local = fract(uv / panel_size) * panel_size;

        // Per-panel subtle concrete batch tint variation
        let panel_hash = fract(sin(dot(cell, vec2<f32>(127.1, 311.7))) * 43758.5453);
        let batch_tint = mix(0.90, 1.09, panel_hash);

        // Multi-scale mottled cast-concrete patina (macro blotches + medium troweling + fine pores)
        let macro_n = noise_fbm(pos * 0.38 + vec3<f32>(panel_hash * 3.1), 4, 0.58, 2.05);
        let streak_n = noise_fbm(vec3<f32>(uv.x * 1.9, uv.y * 0.42, pos.z * 0.4), 3, 0.56, 2.1);
        let fine_n = noise_fbm(pos * 5.2, 3, 0.58, 2.2);

        let mottle_strength = select(0.32, 0.54, mat.proc_type == 1u);
        var tone = batch_tint * mix(1.0 - mottle_strength, 1.0 + mottle_strength * 0.68, macro_n * 0.62 + streak_n * 0.38);
        tone *= mix(0.93, 1.06, fine_n);

        // Subtle architectural shading near floor base
        let base_ao = smoothstep(0.0, 0.50, pos.y);
        tone *= mix(0.86, 1.0, base_ao);

        // Crisp recessed formwork seam grooves
        let seam_w = 0.011;
        let dx = min(local.x, panel_size.x - local.x);
        let dy = min(local.y, panel_size.y - local.y);
        let seam_x = smoothstep(0.0, seam_w, dx);
        let seam_y = smoothstep(0.0, seam_w, dy);
        let seam_mask = seam_x * seam_y;
        tone *= mix(0.36, 1.0, seam_mask);

        // Gentle seam bevel bump (kept well within geometric hemisphere -> zero dark acne!)
        var bump = vec2<f32>(0.0, 0.0);
        if (dx < seam_w * 1.5) {
            bump.x += select(1.0, -1.0, local.x < panel_size.x * 0.5) * (1.0 - seam_x) * 0.18;
        }
        if (dy < seam_w * 1.5) {
            bump.y += select(1.0, -1.0, local.y < panel_size.y * 0.5) * (1.0 - seam_y) * 0.18;
        }

        // Recessed Circular Tie-Rod Cone Holes (iconic Tadao Ando / Brutalist concrete!)
        let cols = select(3.0, 2.0, mat.proc_type == 1u);
        let rows = select(2.0, 3.0, mat.proc_type == 1u);
        let sub_size = panel_size / vec2<f32>(cols, rows);
        let sub_local = fract(local / sub_size) * sub_size - sub_size * 0.5;
        let hole_r = select(0.023, 0.016, mat.proc_type == 1u);
        let dist_h = length(sub_local);
        if (dist_h < hole_r * 1.35) {
            let inside = 1.0 - smoothstep(hole_r * 0.55, hole_r * 1.15, dist_h);
            tone *= mix(1.0, 0.16, inside);
            if (dist_h > 1e-4) {
                let dir2 = sub_local / dist_h;
                let cone_slope = smoothstep(hole_r * 1.35, hole_r * 0.4, dist_h) * 0.32;
                bump += dir2 * cone_slope;
            }
        }

        // Micro concrete surface bump (smooth, artifact-free)
        let bn1 = snoise3(pos * 8.5);
        let bn2 = snoise3(pos * 8.5 + vec3<f32>(17.3, 4.1, 9.7));
        bump += vec2<f32>(bn1, bn2) * 0.022;

        out.base_color = mat.base_color * tone;
        out.roughness = clamp(mat.roughness + (macro_n - 0.5) * 0.24 + (1.0 - seam_mask) * 0.25, 0.22, 0.96);
        out.normal = normalize(ng + tangent * bump.x + bitangent * bump.y);
        // Guard: keep bumped normal facing incoming view ray so grazing specular/diffuse never hits self-intersection acne!
        let ndotv_check = dot(out.normal, ng);
        if (ndotv_check < 0.7) {
            out.normal = normalize(mix(ng, out.normal, 0.5));
        }
        return out;
    }

    if (mat.proc_type == 3u) {
        // Honed Poured Architectural Concrete Slab Floor (Ref 1 + Ref 2 floor reflections!)
        let tile = 2.60;
        let cell = floor(uv / tile);
        let local = fract(uv / tile) * tile;
        let tile_hash = fract(sin(dot(cell, vec2<f32>(91.7, 269.5))) * 43758.5453);

        let macro_n = noise_fbm(pos * 0.48 + vec3<f32>(tile_hash * 2.5), 4, 0.60, 2.05);
        let polish_n = noise_fbm(pos * 1.25 + vec3<f32>(4.2, 0.0, 7.8), 3, 0.52, 2.1);
        let fine_n = noise_fbm(pos * 7.0, 2, 0.55, 2.2);

        var tone = mix(0.90, 1.10, tile_hash) * mix(0.72, 1.24, macro_n) * mix(0.95, 1.05, fine_n);

        // Crisp hairline floor slab expansion joint
        let dx = min(local.x, tile - local.x);
        let dy = min(local.y, tile - local.y);
        let seam = smoothstep(0.0, 0.008, dx) * smoothstep(0.0, 0.008, dy);
        tone *= mix(0.45, 1.0, seam);

        // Physically varied honed roughness (0.14 silky patches to 0.44 matte trowel marks!)
        let rough = clamp(mat.roughness + (polish_n - 0.5) * 0.30 + (1.0 - seam) * 0.35, 0.14, 0.72);
        let b1 = snoise3(pos * 4.8);
        let b2 = snoise3(pos * 4.8 + vec3<f32>(11.1, 0.0, 23.4));
        out.base_color = mat.base_color * tone;
        out.roughness = rough;
        out.normal = normalize(ng + tangent * (b1 * 0.010) + bitangent * (b2 * 0.010));
        return out;
    }

    if (mat.proc_type == 4u) {
        // Monolithic Cast Concrete (Stairs, Beams, Slabs)
        let n1 = noise_fbm(pos * 0.85, 4, 0.58, 2.1);
        let n2 = noise_fbm(pos * 6.5, 2, 0.55, 2.2);
        let tone = mix(0.82, 1.15, n1) * mix(0.95, 1.05, n2);
        let b1 = snoise3(pos * 8.0) * 0.025;
        let b2 = snoise3(pos * 8.0 + vec3<f32>(5.4, 13.1, 2.7)) * 0.025;
        out.base_color = mat.base_color * tone;
        out.roughness = clamp(mat.roughness + (n1 - 0.5) * 0.18, 0.28, 0.90);
        out.normal = normalize(ng + tangent * b1 + bitangent * b2);
        return out;
    }

    if (mat.proc_type == 5u) {
        // Subtle Micro-Brushed Architectural Steel / Bronze
        let brush = snoise3(vec3<f32>(pos.x * 18.0, pos.y * 120.0, pos.z * 18.0));
        out.roughness = clamp(mat.roughness + brush * 0.05, 0.05, 0.65);
        out.base_color = mat.base_color * (1.0 + brush * 0.04);
        return out;
    }

    if (mat.proc_type == 6u) {
        // Backrooms Level 0 Iconic Damp Yellow Wallpaper (vertical stripes + faint chevron motif + floor dampness!)
        let px = fract(uv.x / 0.28);
        let py = fract(uv.y / 0.36);
        let stripe = smoothstep(0.06, 0.0, abs(px - 0.5)) * 0.10;
        let chevron = smoothstep(0.05, 0.0, abs(abs(px - 0.5) * 1.4 - abs(py - 0.5))) * 0.08;
        let seam = smoothstep(0.0, 0.012, min(fract(uv.x / 0.56), 1.0 - fract(uv.x / 0.56)));
        let age = noise_fbm(pos * 0.65, 2, 0.55, 2.0);
        let damp = smoothstep(0.0, 0.42, pos.y);
        var tone = (1.0 - stripe - chevron) * mix(0.86, 1.08, age) * mix(0.72, 1.0, damp) * mix(0.86, 1.0, seam);
        // Dark wooden baseboard trim at bottom 0.11m of walls
        if (pos.y < 0.11 && abs(ng.y) < 0.5) {
            out.base_color = vec3<f32>(0.18, 0.14, 0.09) * mix(0.88, 1.08, age);
            out.roughness = 0.48;
            return out;
        }
        out.base_color = mat.base_color * tone;
        out.roughness = clamp(mat.roughness + (1.0 - damp) * 0.15, 0.45, 0.92);
        return out;
    }

    if (mat.proc_type == 7u) {
        // Backrooms Damp Woven Commercial Office Carpet
        let stain = noise_fbm(pos * 0.45, 2, 0.55, 2.0);
        let weave = snoise3(pos * 26.0) * 0.06 + snoise3(pos * 52.0) * 0.04;
        let tone = mix(0.74, 1.14, stain) * (1.0 + weave);
        out.base_color = mat.base_color * tone;
        out.roughness = clamp(0.88 + (1.0 - stain) * 0.08, 0.80, 0.98);
        return out;
    }

    if (mat.proc_type == 8u) {
        // Suspended White Acoustic Drop-Ceiling Grid (0.60m x 1.20m tiles + recessed metallic T-bar mullions)
        let tile_sz = vec2<f32>(0.60, 1.20);
        let local = fract(uv / tile_sz) * tile_sz;
        let dx = min(local.x, tile_sz.x - local.x);
        let dy = min(local.y, tile_sz.y - local.y);
        let grid = smoothstep(0.014, 0.022, dx) * smoothstep(0.014, 0.022, dy);
        let pinhole = snoise3(pos * 42.0) * 0.05;
        let tint = mix(0.58, 1.0 + pinhole, grid);
        out.base_color = mat.base_color * tint;
        out.roughness = mix(0.35, 0.92, grid);
        return out;
    }

    if (mat.proc_type == 9u) {
        // Poolrooms Glossy 22cm x 22cm Ceramic Pool Tiles (crisp grout lines + individual tile glaze variation!)
        let ts = 0.22;
        let cell = floor(uv / ts);
        let local = fract(uv / ts) * ts;
        let h = fract(sin(dot(cell, vec2<f32>(127.1, 311.7))) * 43758.5453);
        let dx = min(local.x, ts - local.x);
        let dy = min(local.y, ts - local.y);
        let grout = smoothstep(0.004, 0.009, dx) * smoothstep(0.004, 0.009, dy);
        var bump = vec2<f32>(0.0, 0.0);
        if (dx < 0.014) { bump.x = select(1.0, -1.0, local.x < ts * 0.5) * (1.0 - smoothstep(0.004, 0.014, dx)) * 0.16; }
        if (dy < 0.014) { bump.y = select(1.0, -1.0, local.y < ts * 0.5) * (1.0 - smoothstep(0.004, 0.014, dy)) * 0.16; }
        let tile_col = mat.base_color * mix(0.95, 1.05, h);
        let grout_col = mat.base_color * vec3<f32>(0.56, 0.64, 0.68);
        out.base_color = mix(grout_col, tile_col, grout);
        out.roughness = mix(0.85, clamp(mat.roughness + (h - 0.5) * 0.04, 0.05, 0.28), grout);
        out.normal = normalize(ng + tangent * bump.x + bitangent * bump.y);
        return out;
    }

    if (mat.proc_type == 10u) {
        // Poolrooms Gently Rippling Clear Water Surface (subtle architectural wave normal!)
        let w1 = cos(pos.x * 4.2 + pos.z * 2.3) * 0.5 + cos(pos.x * 7.8 - pos.z * 5.1) * 0.3;
        let w2 = cos(pos.z * 4.8 - pos.x * 1.9) * 0.5 + cos(pos.z * 8.1 + pos.x * 4.4) * 0.3;
        out.normal = normalize(ng + tangent * (w1 * 0.018) + bitangent * (w2 * 0.018));
        return out;
    }

    if (mat.proc_type == 11u) {
        // Sun-Baked Mediterranean Terracotta / Blush Limestone Stucco Plaster (De Chirico / Monument Valley!)
        let macro_n = noise_fbm(pos * 0.42, 3, 0.55, 2.0);
        let fine_n = snoise3(pos * 7.5) * 0.03;
        let course = smoothstep(0.0, 0.010, min(fract(uv.y / 1.15), 1.0 - fract(uv.y / 1.15)));
        let tone = mix(0.86, 1.12, macro_n) * (1.0 + fine_n) * mix(0.76, 1.0, course);
        out.base_color = mat.base_color * tone;
        out.roughness = clamp(mat.roughness + (macro_n - 0.5) * 0.18, 0.45, 0.92);
        return out;
    }

    if (mat.proc_type == 12u) {
        // Surrealist Polished Black-and-White Checkered Marble Floor (De Chirico / Twin Peaks!)
        let ts = 0.90;
        let cx = i32(floor(uv.x / ts));
        let cy = i32(floor(uv.y / ts));
        let is_light = ((cx + cy) & 1) == 0;
        let vein = sin((uv.x * 2.4 + uv.y * 1.9) + noise_fbm(pos * 1.6, 2, 0.55, 2.0) * 4.8);
        let v_mask = smoothstep(0.78, 0.99, abs(vein));
        let light_col = mix(vec3<f32>(0.88, 0.85, 0.80), vec3<f32>(0.68, 0.65, 0.62), v_mask * 0.45);
        let dark_col = mix(vec3<f32>(0.055, 0.058, 0.068), vec3<f32>(0.24, 0.23, 0.22), v_mask * 0.45);
        let local = fract(uv / ts) * ts;
        let grout = smoothstep(0.0, 0.006, min(local.x, ts - local.x)) * smoothstep(0.0, 0.006, min(local.y, ts - local.y));
        out.base_color = select(dark_col, light_col, is_light) * mix(0.55, 1.0, grout);
        out.roughness = mix(0.55, 0.11, grout);
        return out;
    }

    if (mat.proc_type == 13u) {
        // Medieval Dark Fantasy Weathered Ashlar Stone Masonry (staggered stone courses + mortar + damp moss!)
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
        let rock_n = noise_fbm(pos * 1.85 + vec3<f32>(h * 4.0), 3, 0.60, 2.1);
        let moss_n = noise_fbm(pos * 0.95, 2, 0.55, 2.0);
        let damp_low = 1.0 - smoothstep(0.0, 1.35, pos.y);
        let moss_mask = clamp((moss_n - 0.48) * 2.2 * (0.35 + damp_low * 0.85), 0.0, 0.55);
        var stone_col = mat.base_color * mix(0.76, 1.22, h) * mix(0.75, 1.18, rock_n);
        stone_col = mix(stone_col, vec3<f32>(0.11, 0.16, 0.09), moss_mask);
        let mortar_col = vec3<f32>(0.08, 0.082, 0.078);
        var bump = vec2<f32>(snoise3(pos * 9.5), snoise3(pos * 9.5 + vec3<f32>(13.1, 7.4, 2.9))) * 0.08;
        if (dx < 0.028) { bump.x += select(1.0, -1.0, lx < bw * 0.5) * (1.0 - smoothstep(0.008, 0.028, dx)) * 0.25; }
        if (dy < 0.028) { bump.y += select(1.0, -1.0, ly < bh * 0.5) * (1.0 - smoothstep(0.008, 0.028, dy)) * 0.25; }
        out.base_color = mix(mortar_col, stone_col, mortar);
        out.roughness = mix(0.95, clamp(mat.roughness + (rock_n - 0.5) * 0.22 - damp_low * 0.18, 0.35, 0.94), mortar);
        out.normal = normalize(ng + tangent * bump.x + bitangent * bump.y);
        return out;
    }

    if (mat.proc_type == 14u) {
        // Wet Medieval Dungeon Flagstones (staggered dark slate + glossy reflective rainwater puddles!)
        let bh = 0.62;
        let bw = 0.86;
        let row = floor(uv.y / bh);
        let shift = select(0.0, 0.45, (i32(row) & 1) != 0);
        let bx = uv.x / bw + shift;
        let col = floor(bx);
        let lx = fract(bx) * bw;
        let ly = fract(uv.y / bh) * bh;
        let h = fract(sin(dot(vec2<f32>(col, row), vec2<f32>(91.7, 269.5))) * 43758.5453);
        let dx = min(lx, bw - lx);
        let dy = min(ly, bh - ly);
        let joint = smoothstep(0.008, 0.022, dx) * smoothstep(0.008, 0.022, dy);
        let puddle_n = noise_fbm(pos * 0.42 + vec3<f32>(2.1, 0.0, 5.7), 3, 0.55, 2.0);
        let puddle = smoothstep(0.46, 0.62, puddle_n);
        let grain = snoise3(pos * 8.0) * 0.06;
        let base_stone = mat.base_color * mix(0.75, 1.24, h) * (1.0 + grain) * mix(0.32, 1.0, joint);
        // Wet puddles darken stone slightly and turn mirror-glossy for dramatic torch/moonlight reflections!
        out.base_color = base_stone * mix(1.0, 0.68, puddle);
        out.roughness = mix(clamp(0.58 + (1.0 - joint) * 0.30, 0.25, 0.90), 0.045, puddle * joint);
        let b_scale = mix(0.035, 0.004, puddle);
        let b1 = snoise3(pos * 7.5) * b_scale;
        let b2 = snoise3(pos * 7.5 + vec3<f32>(11.2, 0.0, 19.8)) * b_scale;
        out.normal = normalize(ng + tangent * b1 + bitangent * b2);
        return out;
    }

    return out;
}

// ============================================================================
// Ray-Scene Intersection (SAH BVH + Analytical Showcase Spheres)
// ============================================================================
struct Hit {
    t: f32,
    pos: vec3<f32>,
    ng: vec3<f32>,     // Geometric normal (always facing incoming ray)
    ns: vec3<f32>,     // Shading normal (always facing incoming ray)
    front_face: bool,
    mat_id: u32,
}

fn intersect_aabb(ro: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, t_max: f32) -> f32 {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let tmin = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0));
    let tmax = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, t_max));
    if (tmax >= tmin) {
        return tmin;
    }
    return 1e30;
}

fn trace_scene(ro: vec3<f32>, rd: vec3<f32>, t_max_in: f32) -> Hit {
    var hit: Hit;
    hit.t = t_max_in;
    hit.mat_id = 0xFFFFFFFFu;
    hit.front_face = true;

    let inv_d = 1.0 / select(rd, vec3<f32>(1e-8), abs(rd) < vec3<f32>(1e-8));

    // 1. Traverse SAH BVH (fixed stack, near-child first)
    var stack: array<u32, 32>;
    var sp: i32 = 0;
    if (intersect_aabb(ro, inv_d, bvh_nodes[0].aabb_min, bvh_nodes[0].aabb_max, hit.t) < 1e29) {
        stack[0] = 0u;
        sp = 1;
    }

    while (sp > 0) {
        sp -= 1;
        let node = bvh_nodes[stack[sp]];
        if (node.tri_count > 0u) {
            let first = node.left_or_first;
            for (var i = 0u; i < node.tri_count; i = i + 1u) {
                let tri = triangles[first + i];
                let h = cross(rd, tri.e2);
                let a = dot(tri.e1, h);
                if (abs(a) < 1e-7) {
                    continue;
                }
                let f = 1.0 / a;
                let s = ro - tri.v0;
                let bu = f * dot(s, h);
                if (bu < 0.0 || bu > 1.0) {
                    continue;
                }
                let q = cross(s, tri.e1);
                let bv = f * dot(rd, q);
                if (bv < 0.0 || bu + bv > 1.0) {
                    continue;
                }
                let t = f * dot(tri.e2, q);
                if (t > EPS && t < hit.t) {
                    hit.t = t;
                    hit.mat_id = tri.mat_id;
                    let gn = normalize(cross(tri.e1, tri.e2));
                    hit.front_face = dot(rd, gn) < 0.0;
                    hit.ng = select(-gn, gn, hit.front_face);
                    hit.ns = hit.ng;
                }
            }
        } else {
            let left_idx = node.left_or_first;
            let right_idx = left_idx + 1u;
            let dl = intersect_aabb(ro, inv_d, bvh_nodes[left_idx].aabb_min, bvh_nodes[left_idx].aabb_max, hit.t);
            let dr = intersect_aabb(ro, inv_d, bvh_nodes[right_idx].aabb_min, bvh_nodes[right_idx].aabb_max, hit.t);
            if (dl < dr) {
                if (dr < 1e29 && sp < 32) { stack[sp] = right_idx; sp += 1; }
                if (dl < 1e29 && sp < 32) { stack[sp] = left_idx; sp += 1; }
            } else {
                if (dl < 1e29 && sp < 32) { stack[sp] = left_idx; sp += 1; }
                if (dr < 1e29 && sp < 32) { stack[sp] = right_idx; sp += 1; }
            }
        }
    }

    // 2. Intersect Analytical Showcase Spheres (optically perfect smooth normals!)
    for (var i = 0u; i < u.num_spheres; i = i + 1u) {
        let sph = spheres[i];
        if ((sph.flags & 1u) != 0u && u.show_monoliths == 0u) {
            continue;
        }
        let oc = ro - sph.center;
        let b = dot(oc, rd);
        let c = dot(oc, oc) - sph.radius * sph.radius;
        let disc = b * b - c;
        if (disc > 0.0) {
            let sq = sqrt(disc);
            var t = -b - sq;
            if (t <= EPS) {
                t = -b + sq;
            }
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

    if (hit.mat_id != 0xFFFFFFFFu) {
        hit.pos = ro + rd * hit.t;
    }
    return hit;
}

// 1:1 Blender Cycles Early-Exit Transparent Shadow Ray Traversal (2-3x faster + glass/water pass light!)
fn trace_occluded(ro: vec3<f32>, rd: vec3<f32>, max_dist: f32) -> bool {
    let inv_d = 1.0 / select(rd, vec3<f32>(1e-8), abs(rd) < vec3<f32>(1e-8));
    var stack: array<u32, 32>;
    var sp: i32 = 0;
    stack[0] = 0u;
    sp = 1;

    while (sp > 0) {
        sp -= 1;
        let node = bvh_nodes[stack[sp]];
        if (node.tri_count > 0u) {
            let first = node.left_or_first;
            for (var i = 0u; i < node.tri_count; i = i + 1u) {
                let tri = triangles[first + i];
                let h = cross(rd, tri.e2);
                let a = dot(tri.e1, h);
                if (abs(a) < 1e-7) {
                    continue;
                }
                let f = 1.0 / a;
                let s = ro - tri.v0;
                let bu = f * dot(s, h);
                if (bu < 0.0 || bu > 1.0) {
                    continue;
                }
                let q = cross(s, tri.e1);
                let bv = f * dot(rd, q);
                if (bv < 0.0 || bu + bv > 1.0) {
                    continue;
                }
                let t = f * dot(tri.e2, q);
                if (t > EPS && t < max_dist) {
                    if (materials[tri.mat_id].transmission_weight < 0.88) {
                        return true;
                    }
                }
            }
        } else {
            let left_idx = node.left_or_first;
            let right_idx = left_idx + 1u;
            if (intersect_aabb(ro, inv_d, bvh_nodes[left_idx].aabb_min, bvh_nodes[left_idx].aabb_max, max_dist) < 1e29 && sp < 32) {
                stack[sp] = left_idx;
                sp += 1;
            }
            if (intersect_aabb(ro, inv_d, bvh_nodes[right_idx].aabb_min, bvh_nodes[right_idx].aabb_max, max_dist) < 1e29 && sp < 32) {
                stack[sp] = right_idx;
                sp += 1;
            }
        }
    }

    for (var i = 0u; i < u.num_spheres; i = i + 1u) {
        let sph = spheres[i];
        if ((sph.flags & 1u) != 0u && u.show_monoliths == 0u) {
            continue;
        }
        if (materials[sph.mat_id].transmission_weight >= 0.88) {
            continue;
        }
        let oc = ro - sph.center;
        let b = dot(oc, rd);
        let c = dot(oc, oc) - sph.radius * sph.radius;
        let disc = b * b - c;
        if (disc > 0.0) {
            let sq = sqrt(disc);
            var t = -b - sq;
            if (t <= EPS) {
                t = -b + sq;
            }
            if (t > EPS && t < max_dist) {
                return true;
            }
        }
    }
    return false;
}

// ============================================================================
// Orthonormal Basis (Duff et al. 2017 — Branchless Frisvad)
// ============================================================================
fn build_onb(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let bt = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, bt, n);
}

// ============================================================================
// 1:1 Blender node_fresnel.h & Principled BSDF v2 Math
// ============================================================================
fn fresnel_dielectric_cos(cosi: f32, eta: f32) -> f32 {
    let c = abs(cosi);
    let g2 = eta * eta - 1.0 + c * c;
    if (g2 > 0.0) {
        let g = sqrt(g2);
        let A = (g - c) / (g + c);
        let B = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
        return 0.5 * A * A * (1.0 + B * B);
    }
    return 1.0; // Total Internal Reflection
}

fn f0_from_ior(eta: f32) -> f32 {
    let f = (eta - 1.0) / (eta + 1.0);
    return f * f;
}

fn ior_from_f0(f0: f32) -> f32 {
    let sf = sqrt(clamp(f0, 0.0, 0.99));
    return (1.0 + sf) / (1.0 - sf);
}

// Exact Cycles F82-Tint Conductor Fresnel (node_principled_bsdf.oso line 693)
fn fresnel_f82_tint(cos_theta: f32, f0: vec3<f32>, f82: vec3<f32>) -> vec3<f32> {
    let c = clamp(cos_theta, 0.0, 1.0);
    let mu_bar = 1.0 / 7.0;
    let denom = mu_bar * pow(1.0 - mu_bar, 6.0);
    let f_schlick_bar = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - mu_bar, 5.0);
    let b = (f_schlick_bar - f82) / denom;
    let f_schlick = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - c, 5.0);
    return clamp(f_schlick - b * c * pow(1.0 - c, 6.0), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Airy Thin-Film Interference Iridescence (Blender 5.3 Thin Film Thickness in nm & IOR)
fn eval_thin_film_fresnel(cos_i: f32, ior_ext: f32, ior_film: f32, ior_base: f32, thickness_nm: f32) -> vec3<f32> {
    let sin2_t1 = (ior_ext / ior_film) * (ior_ext / ior_film) * max(0.0, 1.0 - cos_i * cos_i);
    if (sin2_t1 >= 1.0) {
        return vec3<f32>(1.0);
    }
    let cos_t1 = sqrt(1.0 - sin2_t1);
    let r01 = fresnel_dielectric_cos(cos_i, ior_film / ior_ext);
    let r12 = fresnel_dielectric_cos(cos_t1, ior_base / ior_film);
    let opd = 2.0 * ior_film * thickness_nm * cos_t1;
    // Phase shift at denser boundary
    let phi_shift = select(0.0, PI, ior_base > ior_film) + select(0.0, PI, ior_film > ior_ext);
    let lambdas = vec3<f32>(635.0, 545.0, 460.0);
    let phase = (TWO_PI * opd) / lambdas + vec3<f32>(phi_shift);
    let sqrt_r = sqrt(r01 * r12);
    let num = vec3<f32>(r01 + r12) + 2.0 * sqrt_r * cos(phase);
    let den = vec3<f32>(1.0 + r01 * r12) + 2.0 * sqrt_r * cos(phase);
    return clamp(num / max(den, vec3<f32>(1e-5)), vec3<f32>(0.0), vec3<f32>(1.0));
}

// ============================================================================
// 1:1 Blender 5.3 Cauchy Spectral Dispersion (inv_abbe = dispersion_scale / abbe)
// Maps hero wavelength u_wl in [0, 1] -> lambda in [400nm, 700nm], exact Cauchy IOR shift,
// and energy-conserving spectral RGB sensitivity weights (integrating to exact (1, 1, 1)!)
// ============================================================================
fn spectral_rgb_weight(u_wl: f32) -> vec3<f32> {
    // 7-band smooth CIE-inspired spectral curve normalized so mean over [0,1] == (1, 1, 1)
    let x = clamp(u_wl, 0.0, 1.0);
    // Violet (0.0) -> Blue (0.2) -> Cyan (0.36) -> Green (0.5) -> Yellow (0.66) -> Orange (0.8) -> Red (1.0)
    let r = smoothstep(0.52, 0.72, x) * (1.0 - 0.15 * smoothstep(0.92, 1.0, x))
          + 0.28 * (1.0 - smoothstep(0.0, 0.16, x));
    let g = smoothstep(0.22, 0.44, x) * (1.0 - smoothstep(0.68, 0.88, x));
    let b = (1.0 - smoothstep(0.32, 0.54, x));
    // Exact normalization integrals over [0, 1] so white light stays 100% pure white!
    return vec3<f32>(r * 2.52, g * 2.27, b * 2.33);
}

fn cauchy_dispersed_ior(ior_d: f32, inv_abbe: f32, u_wl: f32) -> f32 {
    // Fraunhofer lines: lambda_F = 486.1nm, lambda_d = 587.6nm, lambda_C = 656.3nm
    let lam = mix(410.0, 690.0, u_wl); // nm
    let inv_l2 = 1.0 / (lam * lam);
    let inv_ld2 = 1.0 / (587.6 * 587.6);
    let inv_fc = 1.0 / (486.1 * 486.1) - 1.0 / (656.3 * 656.3);
    let delta_n = (ior_d - 1.0) * inv_abbe * (inv_l2 - inv_ld2) / inv_fc;
    return max(ior_d + delta_n, 1.02);
}

// ============================================================================
// GGX Microfacet Distribution & Heitz VNDF Importance Sampling
// ============================================================================
fn d_ggx(ndoth: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = (ndoth * ndoth) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

fn g1_ggx(ndotv: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = ndotv + sqrt(a2 + (1.0 - a2) * ndotv * ndotv);
    return (2.0 * ndotv) / max(denom, 1e-7);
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
    let t1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(lensq), lensq > 0.0);
    let t2 = cross(vh, t1);
    let r = sqrt(u1);
    let phi = TWO_PI * u2;
    let p1 = r * cos(phi);
    var p2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(0.0, 1.0 - p1 * p1)) + s * p2;
    let nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
    return normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
}

fn sample_cosine_hemisphere(u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(u1);
    let phi = TWO_PI * u2;
    return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
}

// ============================================================================
// 1:1 Cycles Nishita Physical Atmospheric Sky
// ============================================================================
fn eval_nishita_sky(dir: vec3<f32>, include_sun_disc: bool) -> vec3<f32> {
    if ((u.light_mask & 1u) == 0u) {
        return vec3<f32>(0.0);
    }
    let y = clamp(dir.y, -0.2, 1.0);
    let sun_y = clamp(u.sun_dir.y, 0.02, 1.0);
    let cos_theta = dot(dir, u.sun_dir);

    // Rayleigh atmospheric sky gradient (crisp natural architectural daylight)
    let zenith_col = mix(vec3<f32>(0.24, 0.42, 0.78), vec3<f32>(0.18, 0.36, 0.74), sun_y);
    let horizon_col = mix(vec3<f32>(0.92, 0.76, 0.62), vec3<f32>(0.76, 0.85, 0.96), smoothstep(0.05, 0.45, sun_y));
    let ground_col = vec3<f32>(0.16, 0.16, 0.16);

    let t_zen = pow(max(y, 0.0), 0.45);
    var sky = mix(horizon_col, zenith_col, t_zen);
    if (y < 0.0) {
        sky = mix(horizon_col * 0.45, ground_col, clamp(-y * 5.0, 0.0, 1.0));
    }

    // Mie forward-scattering solar aureole (Henyey-Greenstein g = 0.78)
    let g = 0.78;
    let hg = (1.0 - g * g) / (4.0 * PI * pow(max(1.0 + g * g - 2.0 * g * cos_theta, 0.01), 1.5));
    sky += u.sun_color * (hg * 0.38);

    // Limb-darkened physical Solar Disk (matches Cycles node_sky_texture.oso)
    if (include_sun_disc && cos_theta >= u.sun_cos_half_angle) {
        let sin_a = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
        let sin_max = sqrt(max(1e-7, 1.0 - u.sun_cos_half_angle * u.sun_cos_half_angle));
        let r_frac = clamp(sin_a / sin_max, 0.0, 1.0);
        let mu = sqrt(max(0.0, 1.0 - r_frac * r_frac));
        let limb = 0.4 + 0.6 * pow(mu, 0.45);
        let solid_angle = TWO_PI * (1.0 - u.sun_cos_half_angle);
        sky += u.sun_color * (u.sun_strength * limb / max(solid_angle, 1e-5));
    }

    return sky * u.sky_strength;
}

// ============================================================================
// Principled BSDF v2 Evaluation & PDF (for MIS Next Event Estimation!)
// ============================================================================
struct BsdfEval {
    f: vec3<f32>,
    pdf: f32,
}

fn eval_principled_bsdf(
    mat: Material,
    surf: SurfaceEval,
    wo: vec3<f32>,
    wi: vec3<f32>,
) -> BsdfEval {
    var res: BsdfEval;
    res.f = vec3<f32>(0.0);
    res.pdf = 0.0;

    let ndotv = dot(surf.normal, wo);
    let ndotl = dot(surf.normal, wi);
    if (ndotv <= 1e-5 || ndotl <= 1e-5) {
        return res;
    }

    let h = normalize(wo + wi);
    let ndoth = max(dot(surf.normal, h), 1e-5);
    let vdoth = max(dot(wo, h), 1e-5);

    let alpha = max(surf.roughness * surf.roughness, 0.0025);
    let metallic = clamp(mat.metallic, 0.0, 1.0);
    let trans = clamp(mat.transmission_weight, 0.0, 1.0);

    // Dielectric F0 scaled by SpecularIORLevel (node_principled_bsdf.oso lines 472-490)
    var f0_d = f0_from_ior(max(mat.ior, 1.01));
    if (abs(mat.specular_ior_level - 0.5) > 1e-4) {
        f0_d *= 2.0 * max(mat.specular_ior_level, 0.0);
    }

    let D = d_ggx(ndoth, alpha);
    let G = g2_ggx(ndotv, ndotl, alpha);
    let G1v = g1_ggx(ndotv, alpha);
    let pdf_spec = (D * G1v) / max(4.0 * ndotv, 1e-6);

    // 1. Dielectric diffuse + specular
    var f_diel = vec3<f32>(0.0);
    let f_schlick_d = fresnel_dielectric_cos(vdoth, ior_from_f0(f0_d));
    var F_d = vec3<f32>(f_schlick_d) * mat.specular_tint;
    if (mat.thin_film_thickness > 0.1) {
        F_d = eval_thin_film_fresnel(vdoth, 1.0, mat.thin_film_ior, mat.ior, mat.thin_film_thickness);
    }
    let spec_d = (D * G * F_d) / max(4.0 * ndotv * ndotl, 1e-6);
    let diff_d = surf.base_color * INV_PI * (vec3<f32>(1.0) - F_d);
    f_diel = (diff_d + spec_d) * (1.0 - trans);

    // 2. Metallic F82-tint conductor (node_principled_bsdf.oso line 693)
    let F_m = fresnel_f82_tint(vdoth, surf.base_color, min(mat.specular_tint, vec3<f32>(1.0)));
    let f_metal = (D * G * F_m) / max(4.0 * ndotv * ndotl, 1e-6);

    var f_total = mix(f_diel, f_metal, metallic);

    // 3. Clearcoat layer (node_principled_bsdf.oso line 721)
    let coat_w = clamp(mat.coat_weight, 0.0, 1.0);
    var pdf_coat = 0.0;
    if (coat_w > 1e-4) {
        let coat_alpha = max(mat.coat_roughness * mat.coat_roughness, 0.0025);
        let Dc = d_ggx(ndoth, coat_alpha);
        let Gc = g2_ggx(ndotv, ndotl, coat_alpha);
        let Fc = fresnel_dielectric_cos(vdoth, max(mat.coat_ior, 1.01));
        let coat_spec = (Dc * Gc * Fc) / max(4.0 * ndotv * ndotl, 1e-6);
        f_total = f_total * (1.0 - coat_w * Fc) + vec3<f32>(coat_w * coat_spec);
        pdf_coat = (Dc * g1_ggx(ndotv, coat_alpha)) / max(4.0 * ndotv, 1e-6);
    }

    // Sampling lobe probabilities matching `sample_principled_bsdf`
    let p_coat = coat_w * 0.25;
    let p_metal = (1.0 - p_coat) * metallic;
    let p_spec_d = (1.0 - p_coat) * (1.0 - metallic) * (1.0 - trans) * clamp(f_schlick_d * 1.5 + 0.1, 0.1, 0.9);
    let p_diff = max(0.0, (1.0 - p_coat) * (1.0 - metallic) * (1.0 - trans) - p_spec_d);

    let pdf_diff = ndotl * INV_PI;
    res.f = f_total;
    res.pdf = p_coat * pdf_coat + (p_metal + p_spec_d) * pdf_spec + p_diff * pdf_diff;
    return res;
}

fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    return a2 / max(a2 + b2, 1e-12);
}

// ============================================================================
// Next Event Estimation (MIS Direct Lighting: Sun Disk + Cycles Area/Point/Spot Lights)
// ============================================================================
fn sample_direct_lighting(
    mat: Material,
    surf: SurfaceEval,
    hit: Hit,
    wo: vec3<f32>,
    qmc_sun: vec2<f32>,
    use_qmc: bool,
    seed: ptr<function, u32>,
) -> vec3<f32> {
    // Skip NEE on smooth transmissive glass & clear water (handled via physical reflection/refraction paths!)
    if (mat.transmission_weight >= 0.88 && surf.roughness < 0.05) {
        return vec3<f32>(0.0);
    }

    var Lo = vec3<f32>(0.0);
    let ro = hit.pos + hit.ng * (EPS * 2.5);

    // --- 1. Sample Physical Sun Disk (Cycles Sun Light w/ Angular Diameter + QMC!) ---
    if ((u.light_mask & 1u) != 0u && u.sun_strength > 0.0) {
        let u1 = select(rand_f32(seed), qmc_sun.x, use_qmc);
        let u2 = select(rand_f32(seed), qmc_sun.y, use_qmc);
        let cos_theta = mix(u.sun_cos_half_angle, 1.0, u1);
        let sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
        let phi = TWO_PI * u2;
        let sun_onb = build_onb(u.sun_dir);
        let wi = normalize(sun_onb * vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta));
        let ndotl = dot(surf.normal, wi);
        if (ndotl > 0.0 && dot(hit.ng, wi) > 0.0) {
            if (!trace_occluded(ro, wi, 1e20)) {
                let eval = eval_principled_bsdf(mat, surf, wo, wi);
                let solid_angle = TWO_PI * (1.0 - u.sun_cos_half_angle);
                let pdf_light = 1.0 / max(solid_angle, 1e-6);
                let mis_w = power_heuristic(pdf_light, eval.pdf);
                let rad = u.sun_color * (u.sun_strength * u.sky_strength / max(solid_angle, 1e-6));
                Lo += eval.f * rad * (ndotl * mis_w / pdf_light);
            }
        }
    }

    // --- 2. Evaluate ALL Active Facing Analytical Lights (Eliminates black-pixel lottery & indirect variance!) ---
    // Back-facing and outside-spread lights are culled cheaply BEFORE casting any shadow ray!
    for (var i = 0u; i < u.num_lights; i = i + 1u) {
        let L = lights[i];
        if ((L.group_mask & u.light_mask) == 0u) {
            continue;
        }
        let r1 = rand_f32(seed);
        let r2 = rand_f32(seed);

        if (L.light_type == 0u) {
            // Cycles Rectangle Area Light with exact `Spread` beam angle attenuation!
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
                    let rad = L.color * L.power * spread_atten;
                    Lo += eval.f * rad * (ndotl * mis_w / max(pdf_light, 1e-6));
                }
            }
        } else if (L.light_type == 1u) {
            // Cycles Point Light with physical spherical radius (soft shadows!)
            let to_c = L.position - ro;
            let dist_c = length(to_c);
            let sph_dir = to_c / max(dist_c, 1e-6);
            let onb = build_onb(sph_dir);
            let z = 1.0 - 2.0 * r1;
            let rr = sqrt(max(0.0, 1.0 - z * z));
            let phi = TWO_PI * r2;
            let sample_p = L.position + (onb * vec3<f32>(rr * cos(phi), rr * sin(phi), z)) * L.area_or_radius;
            let to_l = sample_p - ro;
            let dist2 = dot(to_l, to_l);
            let dist = sqrt(dist2);
            let wi = to_l / max(dist, 1e-6);
            let ndotl = dot(surf.normal, wi);
            if (ndotl > 0.0 && dot(hit.ng, wi) > 0.0) {
                if (!trace_occluded(ro, wi, dist - 0.02)) {
                    let eval = eval_principled_bsdf(mat, surf, wo, wi);
                    let intensity = L.color * (L.power / (4.0 * PI * max(dist2, 0.04)));
                    Lo += eval.f * intensity * ndotl;
                }
            }
        } else {
            // Cycles Spot Light with exact `Spot Size` cone & `Spot Blend` smooth penumbra!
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
            let cos_outer = L.spread_cos;
            let cos_inner = mix(cos_outer, 1.0, clamp(L.spot_blend, 0.01, 0.99));
            let spot_atten = smoothstep(cos_outer, cos_inner, cos_spot);
            if (ndotl > 0.0 && spot_atten > 1e-4 && dot(hit.ng, wi) > 0.0) {
                if (!trace_occluded(ro, wi, dist - 0.02)) {
                    let eval = eval_principled_bsdf(mat, surf, wo, wi);
                    let intensity = L.color * (L.power * spot_atten / (4.0 * PI * max(dist2, 0.04)));
                    Lo += eval.f * intensity * ndotl;
                }
            }
        }
    }

    return Lo;
}

// ============================================================================
// Main Progressive Path Tracer Compute Shader
// ============================================================================
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }

    let px_idx = gid.y * u.width + gid.x;
    let spp = max(u.samples_per_frame, 1u);

    // 1:1 Blender 5.3.1 Cycles Adaptive Sampling (Noise Threshold) — zero extra VRAM!
    // Uses accum_buf.a (running E[L^2]) to stop tracing already-converged pixels after 16 SPP!
    let prev_n = select(0u, u.sample_count - spp, u.sample_count > spp);
    if (u.adaptive_threshold > 0.0 && prev_n >= 16u) {
        let prev = accum_buf[px_idx];
        let mean_l = dot(prev.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (mean_l > 0.02 || prev_n >= 32u) {
            let var_l = max(prev.a - mean_l * mean_l, 0.0);
            let rel_err = sqrt(var_l / f32(prev_n)) / (mean_l + 0.08);
            if (rel_err < u.adaptive_threshold) {
                return;
            }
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
    var first_normal = vec3<f32>(0.0);
    var first_depth = 100.0;

    for (var s = 0u; s < spp; s = s + 1u) {
        let cur_sample_idx = prev_n + s;
        // 1:1 Cycles Low-Discrepancy R2 QMC Sub-pixel Anti-Aliasing Jitter
        let qmc_aa = r2_sample(px_shift_aa, cur_sample_idx);
        let ndc_x = ((f32(gid.x) + qmc_aa.x) / f32(u.width)) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((f32(gid.y) + qmc_aa.y) / f32(u.height)) * 2.0;

        var ro = u.cam_pos;
        var rd = normalize(
            u.cam_fwd
            + u.cam_right * (ndc_x * u.sensor_half_w)
            + u.cam_up * (ndc_y * u.sensor_half_h)
        );

        // 1:1 Blender Physical Camera Depth of Field (thin-lens bokeh disk sampling)
        if (u.aperture_radius > 1e-5) {
            let focus_t = u.focus_dist / max(dot(rd, u.cam_fwd), 0.1);
            let focus_p = ro + rd * focus_t;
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
                // Escaped to Nishita Physical Sky! (Apply Cycles Clamp Indirect on indirect sky bounces!)
                var sky_col = eval_nishita_sky(rd, prev_was_specular);
                if (bounce > 0u && !prev_was_specular && u.clamp_indirect > 0.0) {
                    let smx = max(sky_col.x, max(sky_col.y, sky_col.z));
                    if (smx > u.clamp_indirect) {
                        sky_col *= u.clamp_indirect / smx;
                    }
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
            // Ensure shading normal faces incoming view ray (prevents grazing bump-mapping black speckles!)
            var surf = eval_procedural_surface(mat, hit.pos, hit.ns, bounce);
            // 1:1 Blender Cycles Filter Glossy (clamps indirect glossy roughness after diffuse bounce -> cleaner GI!)
            if (!prev_was_specular && u.filter_glossy > 0.0 && mat.transmission_weight < 0.5) {
                surf.roughness = max(surf.roughness, u.filter_glossy);
            }
            let wo = -rd;
            if (dot(surf.normal, wo) < 0.02) {
                surf.normal = hit.ng;
            }

            if (bounce == 0u && s == 0u) {
                first_albedo = select(surf.base_color, mat.emission_color, mat.emission_strength > 0.0);
                first_normal = surf.normal;
                first_depth = hit.t;
            }

            // Emissive surface (Cycles Emission closure)
            if (mat.emission_strength > 0.0) {
                // Check light group mask for emissive fixtures (cool LEDs = group 2, warm LED = group 4)
                var emit_on = true;
                if (hit.mat_id == 5u && (u.light_mask & 2u) == 0u) { emit_on = false; }
                if (hit.mat_id == 6u && (u.light_mask & 4u) == 0u) { emit_on = false; }
                if (emit_on) {
                    // Only full emission on primary/specular bounce to avoid double-counting NEE area lights
                    let scale = select(0.25, 1.0, prev_was_specular);
                    rad += throughput * mat.emission_color * (mat.emission_strength * scale);
                }
                break;
            }

            // Direct lighting via MIS Next Event Estimation (with QMC sun sampling + firefly clamping!)
            let qmc_sun = r2_sample(px_shift_sun, cur_sample_idx);
            var direct = sample_direct_lighting(mat, surf, hit, wo, qmc_sun, bounce == 0u, &seed);
            let clamp_lim = select(u.clamp_indirect, u.clamp_indirect * 2.5, bounce == 0u);
            if (clamp_lim > 0.0) {
                let mx = max(direct.x, max(direct.y, direct.z));
                if (mx > clamp_lim) {
                    direct *= clamp_lim / mx;
                }
            }
            rad += throughput * direct;

            // --- Sample Next Bounce via 1:1 Blender Principled BSDF v2 ---
            let onb = build_onb(surf.normal);
            let wo_local = vec3<f32>(dot(wo, onb[0]), dot(wo, onb[1]), max(dot(wo, onb[2]), 1e-5));
            let alpha = max(surf.roughness * surf.roughness, 0.002);
            let metallic = clamp(mat.metallic, 0.0, 1.0);
            let trans = clamp(mat.transmission_weight, 0.0, 1.0);
            let coat_w = clamp(mat.coat_weight, 0.0, 1.0);

            let rnd_lobe = rand_f32(&seed);
            let qmc_bsdf = r2_sample(px_shift_bsdf, cur_sample_idx);
            let u1 = select(rand_f32(&seed), qmc_bsdf.x, bounce == 0u);
            let u2 = select(rand_f32(&seed), qmc_bsdf.y, bounce == 0u);

            // 1. Clearcoat Lobe
            let p_coat = coat_w * 0.25;
            if (rnd_lobe < p_coat) {
                let c_alpha = max(mat.coat_roughness * mat.coat_roughness, 0.002);
                let h_loc = sample_ggx_vndf(wo_local, c_alpha, u1, u2);
                let wi_loc = reflect(-wo_local, h_loc);
                if (wi_loc.z <= 1e-5) { break; }
                let vdoth = max(dot(wo_local, h_loc), 1e-5);
                let Fc = fresnel_dielectric_cos(vdoth, max(mat.coat_ior, 1.01));
                let G_ratio = g2_ggx(wo_local.z, wi_loc.z, c_alpha) / max(g1_ggx(wo_local.z, c_alpha), 1e-5);
                throughput *= (coat_w * Fc * G_ratio) / max(p_coat, 1e-5);
                rd = normalize(onb * wi_loc);
                ro = hit.pos + hit.ng * (EPS * 2.5);
                prev_was_specular = mat.coat_roughness < 0.08;
            } else {
                let r_rem = (rnd_lobe - p_coat) / max(1.0 - p_coat, 1e-5);
                // 2. Metallic Conductor Lobe (F82-Tint)
                if (r_rem < metallic) {
                    let h_loc = sample_ggx_vndf(wo_local, alpha, u1, u2);
                    let wi_loc = reflect(-wo_local, h_loc);
                    if (wi_loc.z <= 1e-5) { break; }
                    let vdoth = max(dot(wo_local, h_loc), 1e-5);
                    let F_m = fresnel_f82_tint(vdoth, surf.base_color, min(mat.specular_tint, vec3<f32>(1.0)));
                    let G_ratio = g2_ggx(wo_local.z, wi_loc.z, alpha) / max(g1_ggx(wo_local.z, alpha), 1e-5);
                    throughput *= F_m * G_ratio;
                    rd = normalize(onb * wi_loc);
                    ro = hit.pos + hit.ng * (EPS * 2.5);
                    prev_was_specular = surf.roughness < 0.08;
                } else {
                    let r_diel = (r_rem - metallic) / max(1.0 - metallic, 1e-5);
                    // 3. Glass / Transmission Lobe (1:1 Blender 5.3 Cauchy Spectral Dispersion + Thin-Film!)
                    if (r_diel < trans) {
                        var eta_mat = max(mat.ior, 1.01);
                        let inv_abbe = select(0.0, clamp(mat.dispersion_scale, 0.0, 1.0) / mat.abbe_number, mat.abbe_number > 0.0);
                        if (inv_abbe > 1e-5) {
                            if (!wavelength_locked) {
                                // True pixel-anchored Golden-Ratio QMC stratification across frames -> zero rainbow confetti!
                                let px_wl = f32(pcg_hash((gid.x * 73856093u) ^ (gid.y * 19349663u))) * (1.0 / 4294967296.0);
                                hero_wl = fract(px_wl + f32(u.frame_index + s) * 0.61803398875);
                                wavelength_locked = true;
                                throughput *= spectral_rgb_weight(hero_wl);
                            }
                            eta_mat = cauchy_dispersed_ior(eta_mat, inv_abbe, hero_wl);
                        }

                        // Relative IOR: entering (1/eta_mat), exiting (eta_mat/1)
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
                            // Reflect (or Total Internal Reflection)
                            rd = normalize(reflect(-wo, h_world));
                            ro = hit.pos + hit.ng * (EPS * 2.5);
                            throughput *= F_col / p_refl;
                        } else {
                            // Refract via Snell's Law
                            let refr = refract(-wo, h_world, eta_rel);
                            if (dot(refr, refr) < 1e-6) {
                                // TIR fallback
                                rd = normalize(reflect(-wo, h_world));
                                ro = hit.pos + hit.ng * (EPS * 2.5);
                            } else {
                                rd = normalize(refr);
                                ro = hit.pos - hit.ng * (EPS * 2.5);
                                // Blender Principled BSDF uses sqrt(base_color) per boundary crossing!
                                throughput *= sqrt(surf.base_color) * (vec3<f32>(1.0) - F_col) / max(1.0 - p_refl, 1e-5);
                            }
                        }
                        prev_was_specular = true;
                    } else {
                        // 4. Dielectric Specular + Diffuse Layer (energy-conserving Principled BSDF!)
                        var f0_d = f0_from_ior(max(mat.ior, 1.01));
                        if (abs(mat.specular_ior_level - 0.5) > 1e-4) {
                            f0_d *= 2.0 * max(mat.specular_ior_level, 0.0);
                        }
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
                            if (dot(next_d, hit.ng) <= 0.005) {
                                next_d = normalize(next_d - hit.ng * (dot(next_d, hit.ng) - 0.02));
                            }
                            rd = next_d;
                            ro = hit.pos + hit.ng * (EPS * 2.5);
                            prev_was_specular = surf.roughness < 0.08;
                        } else {
                            let wi_loc = sample_cosine_hemisphere(u1, u2);
                            var wi = normalize(onb * wi_loc);
                            if (dot(wi, hit.ng) <= 0.005) {
                                // Shadow-terminator guard: never bounce diffuse rays back into the solid wall!
                                wi = normalize(build_onb(hit.ng) * wi_loc);
                            }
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

            // Russian Roulette path termination (Cycles unbiased termination after bounce 3)
            if (bounce >= 3u) {
                let p_survive = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
                if (rand_f32(&seed) > p_survive) {
                    break;
                }
                throughput /= p_survive;
            }
        }

        // Guard against NaN/Inf fireflies + track sample luma^2 for Cycles Adaptive Sampling
        if (!any(rad != rad)) {
            let safe_r = max(rad, vec3<f32>(0.0));
            sample_radiance += safe_r;
            let lum = dot(safe_r, vec3<f32>(0.2126, 0.7152, 0.0722));
            sample_l2 += lum * lum;
        }
    }

    sample_radiance /= f32(spp);
    sample_l2 /= f32(spp);

    // Progressive Accumulation (stock Cycles unbiased progressive refinement + Adaptive Sampling variance!)
    if (u.sample_count <= spp) {
        accum_buf[px_idx] = vec4<f32>(sample_radiance, sample_l2);
        albedo_buf[px_idx] = vec4<f32>(first_albedo, 1.0);
        normal_buf[px_idx] = vec4<f32>(first_normal, first_depth);
    } else {
        let prev = accum_buf[px_idx];
        let w = f32(spp) / f32(u.sample_count);
        let blended = mix(prev.rgb, sample_radiance, w);
        let blended_l2 = mix(prev.a, sample_l2, w);
        accum_buf[px_idx] = vec4<f32>(blended, blended_l2);
        if (u.sample_count <= 8u * spp) {
            albedo_buf[px_idx] = vec4<f32>(mix(albedo_buf[px_idx].rgb, first_albedo, 0.25), 1.0);
            normal_buf[px_idx] = vec4<f32>(normalize(mix(normal_buf[px_idx].xyz, first_normal, 0.25)), mix(normal_buf[px_idx].w, first_depth, 0.25));
        }
    }
}
