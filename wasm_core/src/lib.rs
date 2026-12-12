//! Pure-Rust WebAssembly Core for CYCLES WALK (zero external dependencies -> zero host build scripts!)
//!
//! Runs 100% natively compiled Rust in WASM linear memory:
//!   1. Four Walkable Minimalist / Liminal / Impossible-Space Architectural Worlds:
//!        - Level 0: Brutalist Concrete Atrium & Tadao Ando Courtyard (Ref 1 + Ref 2)
//!        - Level 1: The Penrose Concrete Loop (Infinite M.C. Escher Non-Euclidean Stairwell)
//!        - Level 2: The Sunlit Poolrooms (Liminal Concrete Baths + Infinite Arched Reflection Hall)
//!        - Level 3: Impossible Monolith & Mirror Horizon (Floating Cube + Bigger-on-the-Inside Pillar Hall)
//!   2. 12-Bin Surface Area Heuristic (SAH) BVH Accelerator (~5-8ms live level switching!)
//!   3. 1:1 Blender 5.3.1 OpenColorIO LUT Parser (.cube 3D LUT + .spi1d 1D LUT -> RGBA16F)
//!   4. First-Person Walkthrough Physics (wall-slide collision, stairs, wading, seamless non-Euclidean loops & portals)
//!   5. 1:1 Blender Physical Camera, Nishita Sun Photometry & Blackbody Kelvin Color

use std::alloc::{alloc, dealloc, Layout};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

// ============================================================================
// Minimalist 3D Vector Math (zero-dep replacement for glam)
// ============================================================================
#[derive(Copy, Clone, Debug, Default)]
struct Vec3 {
    x: f32,
    y: f32,
    z: f32,
}

impl Vec3 {
    const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    const Y: Self = Self { x: 0.0, y: 1.0, z: 0.0 };

    #[inline]
    const fn new(x: f32, y: f32, z: f32) -> Self { Self { x, y, z } }
    #[inline]
    const fn splat(v: f32) -> Self { Self { x: v, y: v, z: v } }
    #[inline]
    fn from_arr(a: [f32; 3]) -> Self { Self { x: a[0], y: a[1], z: a[2] } }
    #[inline]
    fn to_arr(self) -> [f32; 3] { [self.x, self.y, self.z] }
    #[inline]
    fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    #[inline]
    fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    #[inline]
    fn mul(self, s: f32) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
    #[inline]
    fn dot(self, o: Self) -> f32 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline]
    fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    fn len_sq(self) -> f32 { self.dot(self) }
    #[inline]
    fn len(self) -> f32 { self.len_sq().sqrt() }
    #[inline]
    fn norm(self) -> Self {
        let l = self.len();
        if l > 1e-8 { self.mul(1.0 / l) } else { Self::ZERO }
    }
    #[inline]
    fn min(self, o: Self) -> Self { Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z)) }
    #[inline]
    fn max(self, o: Self) -> Self { Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z)) }
    #[inline]
    fn axis(self, i: usize) -> f32 { match i { 0 => self.x, 1 => self.y, _ => self.z } }
}

// ============================================================================
// GPU-Aligned Data Layouts (exact 1:1 match with shaders/pathtrace.wgsl)
// ============================================================================
#[repr(C)]
#[derive(Copy, Clone)]
struct GpuTriangle {
    v0: [f32; 3], mat_id: u32,
    e1: [f32; 3], pad0: u32,
    e2: [f32; 3], pad1: u32,
    n0: [f32; 3], u0: f32,
    n1: [f32; 3], v0_uv: f32,
    n2: [f32; 3], u1: f32,
    uv_rest: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone)]
struct BvhNode {
    aabb_min: [f32; 3],
    left_or_first: u32,
    aabb_max: [f32; 3],
    tri_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct GpuMaterial {
    base_color: [f32; 3], roughness: f32,
    metallic: f32, ior: f32, specular_ior_level: f32, transmission_weight: f32,
    dispersion_scale: f32, abbe_number: f32, coat_weight: f32, coat_roughness: f32,
    coat_ior: f32, thin_film_thickness: f32, thin_film_ior: f32, sheen_weight: f32,
    emission_color: [f32; 3], emission_strength: f32,
    specular_tint: [f32; 3], proc_type: u32,
}

impl Default for GpuMaterial {
    fn default() -> Self {
        Self {
            base_color: [0.8, 0.8, 0.8],
            roughness: 0.5,
            metallic: 0.0,
            ior: 1.45,
            specular_ior_level: 0.5,
            transmission_weight: 0.0,
            dispersion_scale: 0.0,
            abbe_number: 20.0,
            coat_weight: 0.0,
            coat_roughness: 0.03,
            coat_ior: 1.5,
            thin_film_thickness: 0.0,
            thin_film_ior: 1.33,
            sheen_weight: 0.0,
            emission_color: [1.0, 1.0, 1.0],
            emission_strength: 0.0,
            specular_tint: [1.0, 1.0, 1.0],
            proc_type: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
struct GpuLight {
    position: [f32; 3], light_type: u32,
    u_axis: [f32; 3], area_or_radius: f32,
    v_axis: [f32; 3], spread_cos: f32,
    normal: [f32; 3], spot_blend: f32,
    color: [f32; 3], power: f32,
    group_mask: u32, pad: [u32; 3],
}

#[repr(C)]
#[derive(Copy, Clone)]
struct GpuSphere {
    center: [f32; 3], radius: f32,
    mat_id: u32, flags: u32, pad: [u32; 2],
}

#[repr(C)]
#[derive(Copy, Clone)]
struct PathTraceUniforms {
    cam_pos: [f32; 3], frame_index: u32,
    cam_fwd: [f32; 3], sample_count: u32,
    cam_right: [f32; 3], width: u32,
    cam_up: [f32; 3], height: u32,
    sensor_half_w: f32, sensor_half_h: f32, aperture_radius: f32, focus_dist: f32,
    sun_dir: [f32; 3], sun_cos_half_angle: f32,
    sun_color: [f32; 3], sun_strength: f32,
    sky_strength: f32, max_bounces: u32, samples_per_frame: u32, light_mask: u32,
    show_monoliths: u32, num_lights: u32, num_spheres: u32, clamp_indirect: f32,
    adaptive_threshold: f32, filter_glossy: f32, pad_u0: f32, pad_u1: f32,
}

#[derive(Copy, Clone)]
struct ColliderBox {
    min: Vec3,
    max: Vec3,
}

// ============================================================================
// 12-Bin SAH BVH Builder
// ============================================================================
#[derive(Copy, Clone)]
struct Aabb { min: Vec3, max: Vec3 }

impl Aabb {
    fn empty() -> Self { Self { min: Vec3::splat(f32::INFINITY), max: Vec3::splat(f32::NEG_INFINITY) } }
    fn grow_pt(&mut self, p: Vec3) { self.min = self.min.min(p); self.max = self.max.max(p); }
    fn grow_box(&mut self, o: &Aabb) { self.min = self.min.min(o.min); self.max = self.max.max(o.max); }
    fn area(&self) -> f32 {
        let e = self.max.sub(self.min);
        if e.x < 0.0 || e.y < 0.0 || e.z < 0.0 { return 0.0; }
        2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
    }
}

fn build_bvh(input: &[GpuTriangle]) -> (Vec<BvhNode>, Vec<GpuTriangle>) {
    let n = input.len();
    let mut indices: Vec<usize> = (0..n).collect();
    let mut tri_bounds = Vec::with_capacity(n);
    let mut centroids = Vec::with_capacity(n);

    for t in input {
        let v0 = Vec3::from_arr(t.v0);
        let v1 = v0.add(Vec3::from_arr(t.e1));
        let v2 = v0.add(Vec3::from_arr(t.e2));
        let mut b = Aabb::empty();
        b.grow_pt(v0); b.grow_pt(v1); b.grow_pt(v2);
        b.min = b.min.sub(Vec3::splat(1e-4));
        b.max = b.max.add(Vec3::splat(1e-4));
        tri_bounds.push(b);
        centroids.push(v0.add(v1).add(v2).mul(1.0 / 3.0));
    }

    let mut nodes = Vec::with_capacity(n * 2);
    nodes.push(BvhNode { aabb_min: [0.0; 3], left_or_first: 0, aabb_max: [0.0; 3], tri_count: n as u32 });
    update_bounds(&mut nodes, 0, &indices, &tri_bounds);
    subdivide(&mut nodes, 0, &mut indices, &tri_bounds, &centroids);

    let ordered: Vec<GpuTriangle> = indices.iter().map(|&i| input[i]).collect();
    (nodes, ordered)
}

fn update_bounds(nodes: &mut [BvhNode], idx: usize, indices: &[usize], bounds: &[Aabb]) {
    let first = nodes[idx].left_or_first as usize;
    let count = nodes[idx].tri_count as usize;
    let mut b = Aabb::empty();
    for &ti in &indices[first..first + count] { b.grow_box(&bounds[ti]); }
    nodes[idx].aabb_min = b.min.to_arr();
    nodes[idx].aabb_max = b.max.to_arr();
}

fn subdivide(nodes: &mut Vec<BvhNode>, idx: usize, indices: &mut [usize], bounds: &[Aabb], centroids: &[Vec3]) {
    let first = nodes[idx].left_or_first as usize;
    let count = nodes[idx].tri_count as usize;
    if count <= 2 { return; }

    const BINS: usize = 12;
    let parent_box = Aabb { min: Vec3::from_arr(nodes[idx].aabb_min), max: Vec3::from_arr(nodes[idx].aabb_max) };
    let parent_cost = count as f32 * parent_box.area();

    let mut best_axis = 0usize;
    let mut best_pos = 0.0f32;
    let mut best_cost = f32::INFINITY;

    for axis in 0..3 {
        let mut cmin = f32::INFINITY;
        let mut cmax = f32::NEG_INFINITY;
        for &ti in &indices[first..first + count] {
            let c = centroids[ti].axis(axis);
            if c < cmin { cmin = c; }
            if c > cmax { cmax = c; }
        }
        if (cmax - cmin) < 1e-5 { continue; }

        let mut bin_b = [Aabb::empty(); BINS];
        let mut bin_c = [0u32; BINS];
        let scale = BINS as f32 / (cmax - cmin);
        for &ti in &indices[first..first + count] {
            let bi = (((centroids[ti].axis(axis) - cmin) * scale) as usize).min(BINS - 1);
            bin_c[bi] += 1;
            bin_b[bi].grow_box(&bounds[ti]);
        }

        let mut la = [0.0f32; BINS - 1];
        let mut lc = [0u32; BINS - 1];
        let mut ra = [0.0f32; BINS - 1];
        let mut rc = [0u32; BINS - 1];

        let mut lb = Aabb::empty(); let mut lcnt = 0u32;
        for i in 0..(BINS - 1) {
            lcnt += bin_c[i]; lb.grow_box(&bin_b[i]);
            lc[i] = lcnt; la[i] = lb.area();
        }
        let mut rb = Aabb::empty(); let mut rcnt = 0u32;
        for i in (1..BINS).rev() {
            rcnt += bin_c[i]; rb.grow_box(&bin_b[i]);
            rc[i - 1] = rcnt; ra[i - 1] = rb.area();
        }

        let inv_s = (cmax - cmin) / BINS as f32;
        for i in 0..(BINS - 1) {
            if lc[i] == 0 || rc[i] == 0 { continue; }
            let cost = lc[i] as f32 * la[i] + rc[i] as f32 * ra[i];
            if cost < best_cost {
                best_cost = cost; best_axis = axis; best_pos = cmin + (i as f32 + 1.0) * inv_s;
            }
        }
    }

    if best_cost >= parent_cost { return; }

    let mut i = first;
    let mut j = first + count - 1;
    while i <= j {
        if centroids[indices[i]].axis(best_axis) < best_pos { i += 1; }
        else { indices.swap(i, j); if j == 0 { break; } j -= 1; }
    }
    let left_count = i - first;
    if left_count == 0 || left_count == count { return; }

    let l_idx = nodes.len();
    nodes.push(BvhNode { aabb_min: [0.0; 3], left_or_first: first as u32, aabb_max: [0.0; 3], tri_count: left_count as u32 });
    nodes.push(BvhNode { aabb_min: [0.0; 3], left_or_first: i as u32, aabb_max: [0.0; 3], tri_count: (count - left_count) as u32 });
    nodes[idx].left_or_first = l_idx as u32;
    nodes[idx].tri_count = 0;

    update_bounds(nodes, l_idx, indices, bounds);
    update_bounds(nodes, l_idx + 1, indices, bounds);
    subdivide(nodes, l_idx, indices, bounds, centroids);
    subdivide(nodes, l_idx + 1, indices, bounds, centroids);
}

// ============================================================================
// Blackbody Photometry & Architectural Mesh Builder
// ============================================================================
fn blackbody_rgb(kelvin: f32) -> [f32; 3] {
    let t = kelvin.clamp(1000.0, 12000.0) / 100.0;
    let r = if t <= 66.0 { 1.0 } else { (329.698727446 * (t - 60.0).powf(-0.1332047592) / 255.0).clamp(0.0, 1.0) };
    let g = if t <= 66.0 { ((99.4708025861 * t.ln() - 161.1195681661) / 255.0).clamp(0.0, 1.0) }
            else { (288.1221695283 * (t - 60.0).powf(-0.0755148492) / 255.0).clamp(0.0, 1.0) };
    let b = if t >= 66.0 { 1.0 } else if t <= 19.0 { 0.0 }
            else { ((138.5177312231 * (t - 10.0).ln() - 305.0447927307) / 255.0).clamp(0.0, 1.0) };
    [r.powf(2.2), g.powf(2.2), b.powf(2.2)]
}

struct MeshBuilder {
    tris: Vec<GpuTriangle>,
    colliders: Vec<ColliderBox>,
}

impl MeshBuilder {
    fn new() -> Self { Self { tris: Vec::with_capacity(4096), colliders: Vec::with_capacity(128) } }

    fn push_tri(&mut self, v0: Vec3, v1: Vec3, v2: Vec3, mat_id: u32) {
        let e1 = v1.sub(v0);
        let e2 = v2.sub(v0);
        let n = e1.cross(e2).norm();
        if n.len_sq() < 1e-8 { return; }
        self.tris.push(GpuTriangle {
            v0: v0.to_arr(), mat_id, e1: e1.to_arr(), pad0: 0, e2: e2.to_arr(), pad1: 0,
            n0: n.to_arr(), u0: 0.0, n1: n.to_arr(), v0_uv: 0.0, n2: n.to_arr(), u1: 1.0,
            uv_rest: [0.0, 1.0, 1.0, 0.0],
        });
    }

    fn push_quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, mat_id: u32) {
        self.push_tri(a, b, c, mat_id);
        self.push_tri(a, c, d, mat_id);
    }

    fn add_box(&mut self, min: Vec3, max: Vec3, mat_id: u32, solid: bool) {
        let (x0, y0, z0) = (min.x, min.y, min.z);
        let (x1, y1, z1) = (max.x, max.y, max.z);
        self.push_quad(Vec3::new(x0,y1,z1), Vec3::new(x1,y1,z1), Vec3::new(x1,y1,z0), Vec3::new(x0,y1,z0), mat_id);
        self.push_quad(Vec3::new(x0,y0,z0), Vec3::new(x1,y0,z0), Vec3::new(x1,y0,z1), Vec3::new(x0,y0,z1), mat_id);
        self.push_quad(Vec3::new(x1,y0,z1), Vec3::new(x1,y0,z0), Vec3::new(x1,y1,z0), Vec3::new(x1,y1,z1), mat_id);
        self.push_quad(Vec3::new(x0,y0,z0), Vec3::new(x0,y0,z1), Vec3::new(x0,y1,z1), Vec3::new(x0,y1,z0), mat_id);
        self.push_quad(Vec3::new(x0,y0,z1), Vec3::new(x1,y0,z1), Vec3::new(x1,y1,z1), Vec3::new(x0,y1,z1), mat_id);
        self.push_quad(Vec3::new(x1,y0,z0), Vec3::new(x0,y0,z0), Vec3::new(x0,y1,z0), Vec3::new(x1,y1,z0), mat_id);
        if solid { self.colliders.push(ColliderBox { min, max }); }
    }

    fn add_extruded_poly_y(&mut self, pts: &[(f32, f32)], y0: f32, y1: f32, mat_id: u32) {
        let n = pts.len();
        for i in 1..(n - 1) {
            self.push_tri(Vec3::new(pts[0].0,y1,pts[0].1), Vec3::new(pts[i+1].0,y1,pts[i+1].1), Vec3::new(pts[i].0,y1,pts[i].1), mat_id);
            self.push_tri(Vec3::new(pts[0].0,y0,pts[0].1), Vec3::new(pts[i].0,y0,pts[i].1), Vec3::new(pts[i+1].0,y0,pts[i+1].1), mat_id);
        }
        for i in 0..n {
            let j = (i + 1) % n;
            self.push_quad(
                Vec3::new(pts[i].0,y0,pts[i].1), Vec3::new(pts[j].0,y0,pts[j].1),
                Vec3::new(pts[j].0,y1,pts[j].1), Vec3::new(pts[i].0,y1,pts[i].1), mat_id
            );
        }
    }

    fn add_crystal_prism(&mut self, center: Vec3, radius: f32, height: f32, mat_id: u32) {
        let mut pts = [(0.0f32, 0.0f32); 3];
        for i in 0..3 {
            let ang = (i as f32) * TAU / 3.0 + 0.35;
            pts[i] = (center.x + radius * ang.cos(), center.z + radius * ang.sin());
        }
        self.add_extruded_poly_y(&pts, center.y, center.y + height, mat_id);
    }

    fn add_beam_segment(&mut self, p0: Vec3, p1: Vec3, hw: f32, hh: f32, mat_id: u32) {
        let dir = p1.sub(p0).norm();
        let side = dir.cross(Vec3::Y).norm().mul(hw);
        let up = side.cross(dir).norm().mul(hh);
        let (a0, b0, c0, d0) = (p0.sub(side).sub(up), p0.add(side).sub(up), p0.add(side).add(up), p0.sub(side).add(up));
        let (a1, b1, c1, d1) = (p1.sub(side).sub(up), p1.add(side).sub(up), p1.add(side).add(up), p1.sub(side).add(up));
        self.push_quad(d0, c0, c1, d1, mat_id);
        self.push_quad(a0, a1, b1, b0, mat_id);
        self.push_quad(b0, b1, c1, c0, mat_id);
        self.push_quad(a0, d0, d1, a1, mat_id);
        self.push_quad(a0, b0, c0, d0, mat_id);
        self.push_quad(a1, d1, c1, b1, mat_id);
    }

    /// True semicircular brutalist concrete arch spanning X, extruded along Z (z0..z1)
    #[allow(clippy::too_many_arguments)]
    fn add_round_arch_z(
        &mut self,
        cx: f32,
        y_base: f32,
        spring_y: f32,
        y_top: f32,
        radius: f32,
        wall_left: f32,
        wall_right: f32,
        z0: f32,
        z1: f32,
        mat_id: u32,
        solid_piers: bool,
    ) {
        // Left & right solid piers below spring_y
        if cx - radius > wall_left + 0.02 {
            self.add_box(Vec3::new(wall_left, y_base, z0), Vec3::new(cx - radius, y_top, z1), mat_id, solid_piers);
        }
        if cx + radius < wall_right - 0.02 {
            self.add_box(Vec3::new(cx + radius, y_base, z0), Vec3::new(wall_right, y_top, z1), mat_id, solid_piers);
        }
        // Curved semicircular spandrel & arch soffit (10 crisp segments)
        let segs = 10usize;
        for i in 0..segs {
            let a0 = PI * (1.0 - (i as f32) / (segs as f32));
            let a1 = PI * (1.0 - ((i + 1) as f32) / (segs as f32));
            let x0 = cx + radius * a0.cos();
            let y0 = spring_y + radius * a0.sin();
            let x1 = cx + radius * a1.cos();
            let y1 = spring_y + radius * a1.sin();
            // Front face (-Z)
            self.push_quad(Vec3::new(x1, y1, z0), Vec3::new(x0, y0, z0), Vec3::new(x0, y_top, z0), Vec3::new(x1, y_top, z0), mat_id);
            // Back face (+Z)
            self.push_quad(Vec3::new(x0, y0, z1), Vec3::new(x1, y1, z1), Vec3::new(x1, y_top, z1), Vec3::new(x0, y_top, z1), mat_id);
            // Underside curved arch soffit (faces inward/downward)
            self.push_quad(Vec3::new(x0, y0, z0), Vec3::new(x1, y1, z0), Vec3::new(x1, y1, z1), Vec3::new(x0, y0, z1), mat_id);
            // Top cap
            self.push_quad(Vec3::new(x0, y_top, z1), Vec3::new(x1, y_top, z1), Vec3::new(x1, y_top, z0), Vec3::new(x0, y_top, z0), mat_id);
        }
    }

    /// True semicircular arch spanning Z, extruded along X (x0..x1) â€” for Mediterranean arcades!
    #[allow(clippy::too_many_arguments)]
    fn add_round_arch_x(
        &mut self,
        cz: f32,
        y_base: f32,
        spring_y: f32,
        y_top: f32,
        radius: f32,
        wall_z0: f32,
        wall_z1: f32,
        x0: f32,
        x1: f32,
        mat_id: u32,
        solid_piers: bool,
    ) {
        if cz - radius > wall_z0 + 0.02 {
            self.add_box(Vec3::new(x0, y_base, wall_z0), Vec3::new(x1, y_top, cz - radius), mat_id, solid_piers);
        }
        if cz + radius < wall_z1 - 0.02 {
            self.add_box(Vec3::new(x0, y_base, cz + radius), Vec3::new(x1, y_top, wall_z1), mat_id, solid_piers);
        }
        let segs = 8usize;
        for i in 0..segs {
            let a0 = PI * (1.0 - (i as f32) / (segs as f32));
            let a1 = PI * (1.0 - ((i + 1) as f32) / (segs as f32));
            let z0 = cz + radius * a0.cos();
            let y0 = spring_y + radius * a0.sin();
            let z1 = cz + radius * a1.cos();
            let y1 = spring_y + radius * a1.sin();
            self.push_quad(Vec3::new(x0, y0, z0), Vec3::new(x0, y1, z1), Vec3::new(x0, y_top, z1), Vec3::new(x0, y_top, z0), mat_id);
            self.push_quad(Vec3::new(x1, y1, z1), Vec3::new(x1, y0, z0), Vec3::new(x1, y_top, z0), Vec3::new(x1, y_top, z1), mat_id);
            self.push_quad(Vec3::new(x0, y0, z0), Vec3::new(x1, y0, z0), Vec3::new(x1, y1, z1), Vec3::new(x0, y1, z1), mat_id);
            self.push_quad(Vec3::new(x0, y_top, z0), Vec3::new(x0, y_top, z1), Vec3::new(x1, y_top, z1), Vec3::new(x1, y_top, z0), mat_id);
        }
    }

    /// True Pointed Gothic Lancet Arch spanning X, extruded along Z (z0..z1) â€” Dark Fantasy Abbey!
    #[allow(clippy::too_many_arguments)]
    fn add_pointed_arch_z(
        &mut self,
        cx: f32,
        y_base: f32,
        spring_y: f32,
        y_top: f32,
        half_span: f32,
        apex_rise: f32,
        wall_left: f32,
        wall_right: f32,
        z0: f32,
        z1: f32,
        mat_id: u32,
        solid_piers: bool,
    ) {
        if cx - half_span > wall_left + 0.02 {
            self.add_box(Vec3::new(wall_left, y_base, z0), Vec3::new(cx - half_span, y_top, z1), mat_id, solid_piers);
        }
        if cx + half_span < wall_right - 0.02 {
            self.add_box(Vec3::new(cx + half_span, y_base, z0), Vec3::new(wall_right, y_top, z1), mat_id, solid_piers);
        }
        // Left & right pointed gothic curves meeting sharply at (cx, spring_y + apex_rise)!
        let half_segs = 5usize;
        for side in 0..2 {
            for i in 0..half_segs {
                let t0 = (i as f32) / (half_segs as f32);
                let t1 = ((i + 1) as f32) / (half_segs as f32);
                let curve = |t: f32| -> (f32, f32) {
                    // Pointed ogive curve: smooth start vertical at spring, sharp pointed crest at apex
                    let ang = t * FRAC_PI_2;
                    let dx = half_span * (1.0 - (1.0 - ang.cos()).powf(0.85));
                    let dy = apex_rise * ang.sin().powf(0.92);
                    if side == 0 { (cx - dx, spring_y + dy) } else { (cx + dx, spring_y + dy) }
                };
                let (xa, ya) = if side == 0 { curve(t0) } else { curve(1.0 - t0) };
                let (xb, yb) = if side == 0 { curve(t1) } else { curve(1.0 - t1) };
                self.push_quad(Vec3::new(xb, yb, z0), Vec3::new(xa, ya, z0), Vec3::new(xa, y_top, z0), Vec3::new(xb, y_top, z0), mat_id);
                self.push_quad(Vec3::new(xa, ya, z1), Vec3::new(xb, yb, z1), Vec3::new(xb, y_top, z1), Vec3::new(xa, y_top, z1), mat_id);
                self.push_quad(Vec3::new(xa, ya, z0), Vec3::new(xb, yb, z0), Vec3::new(xb, yb, z1), Vec3::new(xa, ya, z1), mat_id);
                self.push_quad(Vec3::new(xa, y_top, z1), Vec3::new(xb, y_top, z1), Vec3::new(xb, y_top, z0), Vec3::new(xa, y_top, z0), mat_id);
            }
        }
    }

    /// True Pointed Gothic Lancet Arch spanning Z, extruded along X (x0..x1)
    #[allow(clippy::too_many_arguments)]
    fn add_pointed_arch_x(
        &mut self,
        cz: f32,
        y_base: f32,
        spring_y: f32,
        y_top: f32,
        half_span: f32,
        apex_rise: f32,
        wall_z0: f32,
        wall_z1: f32,
        x0: f32,
        x1: f32,
        mat_id: u32,
        solid_piers: bool,
    ) {
        if cz - half_span > wall_z0 + 0.02 {
            self.add_box(Vec3::new(x0, y_base, wall_z0), Vec3::new(x1, y_top, cz - half_span), mat_id, solid_piers);
        }
        if cz + half_span < wall_z1 - 0.02 {
            self.add_box(Vec3::new(x0, y_base, cz + half_span), Vec3::new(x1, y_top, wall_z1), mat_id, solid_piers);
        }
        let half_segs = 5usize;
        for side in 0..2 {
            for i in 0..half_segs {
                let t0 = (i as f32) / (half_segs as f32);
                let t1 = ((i + 1) as f32) / (half_segs as f32);
                let curve = |t: f32| -> (f32, f32) {
                    let ang = t * FRAC_PI_2;
                    let dz = half_span * (1.0 - (1.0 - ang.cos()).powf(0.85));
                    let dy = apex_rise * ang.sin().powf(0.92);
                    if side == 0 { (cz - dz, spring_y + dy) } else { (cz + dz, spring_y + dy) }
                };
                let (za, ya) = if side == 0 { curve(t0) } else { curve(1.0 - t0) };
                let (zb, yb) = if side == 0 { curve(t1) } else { curve(1.0 - t1) };
                self.push_quad(Vec3::new(x0, ya, za), Vec3::new(x0, yb, zb), Vec3::new(x0, y_top, zb), Vec3::new(x0, y_top, za), mat_id);
                self.push_quad(Vec3::new(x1, yb, zb), Vec3::new(x1, ya, za), Vec3::new(x1, y_top, za), Vec3::new(x1, y_top, zb), mat_id);
                self.push_quad(Vec3::new(x0, ya, za), Vec3::new(x1, ya, za), Vec3::new(x1, yb, zb), Vec3::new(x0, yb, zb), mat_id);
                self.push_quad(Vec3::new(x0, y_top, za), Vec3::new(x0, y_top, zb), Vec3::new(x1, y_top, zb), Vec3::new(x1, y_top, za), mat_id);
            }
        }
    }
}

// ============================================================================
// OCIO LUT Parser (.cube 3D LUT + .spi1d 1D LUT -> RGBA16F bytes)
// ============================================================================
#[inline]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff { return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 }; }
    let ne = exp - 127 + 15;
    if ne >= 31 { return sign | 0x7c00; }
    if ne <= 0 {
        if ne < -10 { return sign; }
        let m = (mant | 0x0080_0000) >> (1 - ne);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    sign | ((ne as u16) << 10) | ((mant + 0x1000) >> 13) as u16
}

fn parse_cube_to_f16(text: &str) -> (u32, Vec<u16>) {
    let mut size = 0u32;
    let mut out: Vec<u16> = Vec::new();
    let one = f32_to_f16(1.0);
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') { continue; }
        if let Some(rest) = t.strip_prefix("LUT_3D_SIZE") {
            size = rest.trim().parse().unwrap_or(0);
            out.reserve((size * size * size * 4) as usize);
            continue;
        }
        if t.starts_with("TITLE") || t.starts_with("DOMAIN_") { continue; }
        let mut it = t.split_whitespace();
        if let (Some(rs), Some(gs), Some(bs)) = (it.next(), it.next(), it.next()) {
            if let (Ok(r), Ok(g), Ok(b)) = (rs.parse::<f32>(), gs.parse::<f32>(), bs.parse::<f32>()) {
                out.push(f32_to_f16(r));
                out.push(f32_to_f16(g));
                out.push(f32_to_f16(b));
                out.push(one);
            }
        }
    }
    (size, out)
}

fn parse_spi1d_to_f16(text: &str) -> (u32, Vec<u16>) {
    let mut len = 0u32;
    let mut in_body = false;
    let mut out: Vec<u16> = Vec::new();
    let one = f32_to_f16(1.0);
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("Length") {
            len = rest.trim().parse().unwrap_or(0);
            out.reserve((len * 4) as usize);
            continue;
        }
        if t == "{" { in_body = true; continue; }
        if t == "}" { break; }
        if in_body {
            let mut it = t.split_whitespace();
            if let (Some(rs), Some(gs), Some(bs)) = (it.next(), it.next(), it.next()) {
                if let (Ok(r), Ok(g), Ok(b)) = (rs.parse::<f32>(), gs.parse::<f32>(), bs.parse::<f32>()) {
                    out.push(f32_to_f16(r));
                    out.push(f32_to_f16(g));
                    out.push(f32_to_f16(b));
                    out.push(one);
                }
            }
        }
    }
    (len, out)
}

// ============================================================================
// Shared Architectural & Liminal PBR Material Palette (30 Principled BSDF Mats)
// ============================================================================
fn build_materials() -> Vec<GpuMaterial> {
    let mut mats = vec![GpuMaterial::default(); 30];
    // 0..14: Original Brutalist Concrete Atrium & Optical BSDF Palette
    mats[0] = GpuMaterial { base_color: [0.46, 0.46, 0.45], roughness: 0.72, ior: 1.48, specular_ior_level: 0.38, proc_type: 1, ..Default::default() };
    mats[1] = GpuMaterial { base_color: [0.49, 0.48, 0.46], roughness: 0.56, ior: 1.48, specular_ior_level: 0.42, proc_type: 2, ..Default::default() };
    mats[2] = GpuMaterial { base_color: [0.38, 0.38, 0.375], roughness: 0.25, ior: 1.50, specular_ior_level: 0.54, coat_weight: 0.18, coat_roughness: 0.18, coat_ior: 1.48, proc_type: 3, ..Default::default() };
    mats[3] = GpuMaterial { base_color: [0.42, 0.42, 0.415], roughness: 0.60, ior: 1.48, specular_ior_level: 0.40, proc_type: 4, ..Default::default() };
    mats[4] = GpuMaterial { base_color: [0.045, 0.047, 0.052], roughness: 0.30, metallic: 0.90, specular_tint: [0.65, 0.68, 0.72], proc_type: 5, ..Default::default() };
    mats[5] = GpuMaterial { base_color: [0.95, 0.97, 1.0], roughness: 0.2, emission_color: blackbody_rgb(5600.0), emission_strength: 18.0, ..Default::default() };
    mats[6] = GpuMaterial { base_color: [1.0, 0.92, 0.82], roughness: 0.2, emission_color: blackbody_rgb(3100.0), emission_strength: 15.0, ..Default::default() };
    mats[7] = GpuMaterial { base_color: [0.64, 0.63, 0.61], roughness: 0.72, ior: 1.46, specular_ior_level: 0.35, proc_type: 2, ..Default::default() };
    mats[8] = GpuMaterial { base_color: [0.99, 0.995, 1.0], roughness: 0.008, ior: 1.58, specular_ior_level: 0.55, transmission_weight: 1.0, dispersion_scale: 1.0, abbe_number: 2.6, coat_weight: 0.18, coat_roughness: 0.005, coat_ior: 1.54, ..Default::default() };
    mats[9] = GpuMaterial { base_color: [0.96, 0.98, 1.0], roughness: 0.015, ior: 1.52, transmission_weight: 0.92, thin_film_thickness: 520.0, thin_film_ior: 1.38, ..Default::default() };
    mats[10] = GpuMaterial { base_color: [0.92, 0.93, 0.95], roughness: 0.022, metallic: 1.0, specular_tint: [0.96, 0.97, 1.0], ..Default::default() };
    mats[11] = GpuMaterial { base_color: [0.72, 0.52, 0.32], roughness: 0.20, metallic: 1.0, specular_tint: [0.96, 0.82, 0.64], coat_weight: 0.25, coat_roughness: 0.05, coat_ior: 1.5, proc_type: 5, ..Default::default() };
    mats[12] = GpuMaterial { base_color: [0.84, 0.83, 0.80], roughness: 0.88, specular_ior_level: 0.20, ..Default::default() };
    mats[13] = GpuMaterial { base_color: [0.68, 0.67, 0.64], roughness: 0.52, ior: 1.48, specular_ior_level: 0.38, proc_type: 3, ..Default::default() };
    mats[14] = GpuMaterial { base_color: [0.11, 0.115, 0.122], roughness: 0.78, ior: 1.45, specular_ior_level: 0.25, ..Default::default() };
    // 15..17: Dreamcore Poolrooms Ceramic & Rippling Water Palette
    mats[15] = GpuMaterial { base_color: [0.54, 0.94, 0.98], roughness: 0.008, ior: 1.333, specular_ior_level: 0.56, transmission_weight: 0.95, coat_weight: 0.42, coat_roughness: 0.006, coat_ior: 1.333, proc_type: 10, ..Default::default() };
    mats[16] = GpuMaterial { base_color: [0.88, 0.92, 0.93], roughness: 0.14, ior: 1.52, specular_ior_level: 0.58, coat_weight: 0.68, coat_roughness: 0.045, coat_ior: 1.52, proc_type: 9, ..Default::default() };
    mats[17] = GpuMaterial { base_color: [0.34, 0.82, 0.88], roughness: 0.16, ior: 1.50, specular_ior_level: 0.55, coat_weight: 0.55, coat_roughness: 0.06, coat_ior: 1.50, proc_type: 9, ..Default::default() };
    // 18..21: Backrooms Level 0 (Yellow Wallpaper, Office Carpet, Drop Ceiling, Fluorescent Troffers)
    mats[18] = GpuMaterial { base_color: [0.76, 0.66, 0.34], roughness: 0.68, ior: 1.45, specular_ior_level: 0.30, proc_type: 6, ..Default::default() };
    mats[19] = GpuMaterial { base_color: [0.44, 0.37, 0.22], roughness: 0.92, ior: 1.40, specular_ior_level: 0.15, proc_type: 7, ..Default::default() };
    mats[20] = GpuMaterial { base_color: [0.80, 0.78, 0.72], roughness: 0.88, ior: 1.42, specular_ior_level: 0.22, proc_type: 8, ..Default::default() };
    mats[21] = GpuMaterial { base_color: [0.96, 1.0, 0.88], roughness: 0.18, emission_color: [0.94, 1.0, 0.80], emission_strength: 14.0, ..Default::default() };
    // 22..25: Surreal Palazzo (Mediterranean Terracotta, Warm Sandstone, Checkered Marble, Deep Cobalt)
    mats[22] = GpuMaterial { base_color: [0.75, 0.41, 0.31], roughness: 0.72, ior: 1.46, specular_ior_level: 0.34, proc_type: 11, ..Default::default() };
    mats[23] = GpuMaterial { base_color: [0.85, 0.77, 0.65], roughness: 0.68, ior: 1.46, specular_ior_level: 0.36, proc_type: 11, ..Default::default() };
    mats[24] = GpuMaterial { base_color: [0.95, 0.94, 0.92], roughness: 0.11, ior: 1.54, specular_ior_level: 0.62, coat_weight: 0.58, coat_roughness: 0.04, coat_ior: 1.54, proc_type: 12, ..Default::default() };
    mats[25] = GpuMaterial { base_color: [0.11, 0.21, 0.48], roughness: 0.65, ior: 1.46, specular_ior_level: 0.38, proc_type: 11, ..Default::default() };
    // 26..29: Medieval Dark Fantasy Liminal Palette (Ashlar Stone, Wet Flagstones, Dark Carved Oak, 1900K Torch Fire)
    mats[26] = GpuMaterial { base_color: [0.24, 0.235, 0.22], roughness: 0.78, ior: 1.48, specular_ior_level: 0.36, proc_type: 13, ..Default::default() };
    mats[27] = GpuMaterial { base_color: [0.16, 0.165, 0.175], roughness: 0.45, ior: 1.52, specular_ior_level: 0.55, coat_weight: 0.35, coat_roughness: 0.08, coat_ior: 1.48, proc_type: 14, ..Default::default() };
    mats[28] = GpuMaterial { base_color: [0.10, 0.075, 0.052], roughness: 0.62, ior: 1.46, specular_ior_level: 0.32, proc_type: 5, ..Default::default() };
    mats[29] = GpuMaterial { base_color: [1.0, 0.55, 0.15], roughness: 0.2, emission_color: blackbody_rgb(1950.0), emission_strength: 28.0, ..Default::default() };
    mats
}

// ============================================================================
// LEVEL 0: Brutalist Concrete Atrium & Tadao Ando Courtyard (Original Signature)
// ============================================================================
fn build_level_0() -> (MeshBuilder, Vec<GpuLight>, Vec<GpuSphere>) {
    let mut mb = MeshBuilder::new();
    let mut lights = Vec::new();

    // --- CHAMBER 1: DOUBLE-HEIGHT BRUTALIST CONCRETE ATRIUM (Ref 1) ---
    mb.add_box(Vec3::new(-16.4, -0.35, -7.0), Vec3::new(5.6, 0.0, 7.0), 2, false);
    mb.add_box(Vec3::new(5.2, 0.0, -6.8), Vec3::new(5.65, 10.4, 6.8), 0, true);
    mb.add_box(Vec3::new(-5.6, 0.0, 6.5), Vec3::new(5.65, 10.4, 6.95), 0, true);
    mb.add_box(Vec3::new(-5.6, 0.0, -6.95), Vec3::new(5.65, 7.8, -6.5), 0, true);
    // Left wall with portal into Chamber 2 (Z: -0.8..+2.0, Y: 0..3.25)
    mb.add_box(Vec3::new(-5.6, 0.0, -6.8), Vec3::new(-5.2, 7.8, -0.8), 0, true);
    mb.add_box(Vec3::new(-5.6, 0.0, 2.0), Vec3::new(-5.2, 7.8, 6.8), 0, true);
    mb.add_box(Vec3::new(-5.6, 3.25, -0.8), Vec3::new(-5.2, 7.8, 2.0), 0, true);
    // Foreground concrete framing pier & overhead lintel
    mb.add_box(Vec3::new(-5.2, 0.0, -6.5), Vec3::new(-4.55, 7.4, -5.6), 3, true);
    mb.add_box(Vec3::new(-5.2, 6.35, -6.5), Vec3::new(5.2, 7.45, -5.3), 3, false);
    // Structural columns supporting 2nd-floor balcony
    mb.add_box(Vec3::new(-3.25, 0.0, -1.65), Vec3::new(-2.45, 3.60, -0.75), 0, true);
    mb.add_box(Vec3::new(-3.25, 0.0, 2.55), Vec3::new(-2.45, 3.60, 3.30), 0, true);
    // 2nd Floor Mezzanine Bridge & Left Balcony
    mb.add_box(Vec3::new(-5.2, 3.22, 2.55), Vec3::new(5.2, 3.60, 6.5), 3, false);
    mb.add_box(Vec3::new(-5.2, 3.22, -5.6), Vec3::new(-2.45, 3.60, 2.55), 3, false);
    mb.add_box(Vec3::new(-2.72, 3.60, -5.6), Vec3::new(-2.45, 4.72, -1.1), 0, true);
    // Upper-left architectural mullioned window
    mb.add_box(Vec3::new(-5.25, 4.35, -3.6), Vec3::new(-5.08, 6.75, -1.5), 4, false);
    for i in 0..4 {
        let z = -3.55 + (i as f32) * 0.66;
        mb.add_box(Vec3::new(-5.12, 4.35, z), Vec3::new(-5.02, 6.75, z + 0.045), 4, false);
    }
    for j in 0..3 {
        let y = 4.4 + (j as f32) * 0.78;
        mb.add_box(Vec3::new(-5.12, y, -3.6), Vec3::new(-5.02, y + 0.045, -1.5), 4, false);
    }
    mb.add_box(Vec3::new(-5.19, 4.42, -3.52), Vec3::new(-5.15, 6.68, -1.58), 5, false);

    // 20-step Monolithic Concrete Staircase
    let steps = 20usize;
    let sz0 = -3.40f32;
    let sz1 = 2.60f32;
    let dz = (sz1 - sz0) / steps as f32;
    let dy = 3.60f32 / steps as f32;
    for i in 0..steps {
        let z0 = sz0 + i as f32 * dz;
        let z1 = z0 + dz + 0.02;
        let y1 = (i + 1) as f32 * dy;
        let y0 = ((i as f32 - 2.0).max(0.0)) * dy;
        mb.add_box(Vec3::new(3.20, y0, z0), Vec3::new(5.20, y1, z1), 3, false);
    }
    mb.add_box(Vec3::new(3.20, 0.0, 1.95), Vec3::new(5.20, 3.22, 2.62), 3, false);

    // Sleek Minimalist Black Steel Railings
    let rail_h = 1.02f32;
    mb.add_beam_segment(Vec3::new(3.24, dy + rail_h, sz0 + 0.15), Vec3::new(3.24, 3.60 + rail_h, sz1), 0.022, 0.022, 4);
    mb.add_beam_segment(Vec3::new(3.24, dy + 0.08, sz0 + 0.15), Vec3::new(3.24, 3.68, sz1), 0.016, 0.016, 4);
    for i in 0..34 {
        let t = i as f32 / 33.0;
        let z = sz0 + 0.15 + t * (sz1 - sz0 - 0.15);
        let yb = (dy + t * (3.60 - dy)).max(0.18);
        mb.add_box(Vec3::new(3.228, yb, z - 0.010), Vec3::new(3.252, yb + rail_h, z + 0.010), 4, false);
    }
    mb.add_box(Vec3::new(-2.48, 3.60 + rail_h - 0.03, 2.57), Vec3::new(3.26, 3.60 + rail_h + 0.015, 2.62), 4, false);
    mb.add_box(Vec3::new(-2.48, 3.63, 2.58), Vec3::new(3.26, 3.66, 2.61), 4, false);
    for i in 0..=36 {
        let x = -2.46 + (i as f32 / 36.0) * (3.24 + 2.46);
        mb.add_box(Vec3::new(x - 0.010, 3.60, 2.585), Vec3::new(x + 0.010, 3.60 + rail_h, 2.605), 4, false);
    }
    mb.colliders.push(ColliderBox { min: Vec3::new(-2.50, 3.60, 2.48), max: Vec3::new(3.15, 4.80, 2.68) });

    mb.add_box(Vec3::new(-2.51, 3.60 + rail_h - 0.03, -1.10), Vec3::new(-2.46, 3.60 + rail_h + 0.015, 2.62), 4, false);
    mb.add_box(Vec3::new(-2.50, 3.63, -1.10), Vec3::new(-2.47, 3.66, 2.62), 4, false);
    for i in 0..=24 {
        let z = -1.08 + (i as f32 / 24.0) * (2.58 + 1.08);
        mb.add_box(Vec3::new(-2.495, 3.60, z - 0.010), Vec3::new(-2.475, 3.60 + rail_h, z + 0.010), 4, false);
    }
    mb.colliders.push(ColliderBox { min: Vec3::new(-2.58, 3.60, -5.6), max: Vec3::new(-2.38, 4.80, 2.62) });

    // Ceiling Slab, Coffer Beams, Skylight Light-Well & Recessed LEDs
    mb.add_box(Vec3::new(-5.6, 7.40, -6.8), Vec3::new(2.45, 7.85, 6.8), 0, false);
    mb.add_box(Vec3::new(2.25, 7.40, -5.6), Vec3::new(2.55, 10.3, 6.8), 7, false);
    mb.add_box(Vec3::new(2.45, 7.40, -6.8), Vec3::new(5.65, 10.3, -5.2), 7, false);
    mb.add_box(Vec3::new(2.45, 7.40, 5.8), Vec3::new(5.65, 10.3, 6.8), 7, false);
    for &bz in &[-3.6f32, -1.2, 1.2, 3.6] {
        mb.add_box(Vec3::new(-5.2, 6.72, bz - 0.24), Vec3::new(2.45, 7.40, bz + 0.24), 3, false);
    }
    for &(lx, ly, lz) in &[(-0.2f32, 7.36f32, 0.0f32), (0.3, 7.36, 2.4)] {
        mb.add_box(Vec3::new(lx - 1.05, ly, lz - 0.07), Vec3::new(lx + 1.05, ly + 0.04, lz + 0.07), 5, false);
        lights.push(GpuLight {
            position: [lx, ly - 0.02, lz], light_type: 0,
            u_axis: [1.05, 0.0, 0.0], area_or_radius: 2.10 * 0.14,
            v_axis: [0.0, 0.0, 0.07], spread_cos: (120.0_f32.to_radians() * 0.5).cos(),
            normal: [0.0, -1.0, 0.0], spot_blend: 0.0,
            color: blackbody_rgb(5600.0), power: 26.0, group_mask: 2, pad: [0; 3],
        });
    }
    lights.push(GpuLight {
        position: [3.85, 8.7, 0.2], light_type: 0,
        u_axis: [1.25, 0.0, 0.0], area_or_radius: 2.50 * 9.6,
        v_axis: [0.0, 0.0, 4.8], spread_cos: (155.0_f32.to_radians() * 0.5).cos(),
        normal: [-0.24, -0.97, 0.0], spot_blend: 0.0,
        color: [0.91, 0.95, 1.0], power: 22.0, group_mask: 1, pad: [0; 3],
    });
    lights.push(GpuLight {
        position: [0.0, 2.95, 3.85], light_type: 0,
        u_axis: [2.4, 0.0, 0.0], area_or_radius: 4.8 * 0.55,
        v_axis: [0.0, 0.0, 0.275], spread_cos: (150.0_f32.to_radians() * 0.5).cos(),
        normal: [0.0, -0.45, 0.89], spot_blend: 0.0,
        color: [0.92, 0.94, 0.98], power: 2.2, group_mask: 2, pad: [0; 3],
    });

    // --- CHAMBER 2: TADAO ANDO COURTYARD GALLERY (Ref 2) ---
    mb.add_box(Vec3::new(-16.4, 0.0, 4.2), Vec3::new(-5.2, 6.2, 4.65), 1, true);
    mb.add_box(Vec3::new(-16.4, 0.0, -4.65), Vec3::new(-5.2, 6.2, -4.2), 1, true);
    mb.add_box(Vec3::new(-16.4, 5.8, -4.65), Vec3::new(-5.2, 6.25, 4.65), 14, false);
    mb.add_box(Vec3::new(-16.5, 0.0, -4.65), Vec3::new(-16.0, 5.8, -2.15), 1, true);
    mb.add_box(Vec3::new(-16.5, 0.0, 2.15), Vec3::new(-16.0, 5.8, 4.65), 1, true);
    mb.add_box(Vec3::new(-16.5, 2.95, -2.15), Vec3::new(-16.0, 5.8, 2.15), 1, true);
    mb.add_box(Vec3::new(-16.6, 0.0, -2.25), Vec3::new(-15.75, 0.32, 2.25), 3, true);
    mb.add_box(Vec3::new(-17.4, 2.95, -2.35), Vec3::new(-16.0, 3.35, 2.35), 7, false);
    mb.add_extruded_poly_y(&[(-5.2, -4.2), (-5.2, -0.5), (-11.8, -1.9), (-11.8, -4.2)], 3.35, 5.80, 3);
    mb.add_extruded_poly_y(&[(-5.2, -0.5), (-5.2, -0.32), (-11.8, -1.72), (-11.8, -1.9)], 3.15, 3.55, 1);
    mb.add_box(Vec3::new(-15.95, 0.32, 3.42), Vec3::new(-6.6, 0.44, 4.20), 3, true);
    mb.add_box(Vec3::new(-10.8, 1.94, -2.53), Vec3::new(-6.4, 2.08, -2.37), 4, false);
    mb.add_box(Vec3::new(-10.3, 2.08, -2.46), Vec3::new(-10.27, 3.35, -2.44), 4, false);
    mb.add_box(Vec3::new(-6.9, 2.08, -2.46), Vec3::new(-6.87, 3.35, -2.44), 4, false);
    mb.add_box(Vec3::new(-10.74, 1.91, -2.50), Vec3::new(-6.46, 1.94, -2.40), 6, false);
    lights.push(GpuLight {
        position: [-8.6, 1.89, -2.45], light_type: 0,
        u_axis: [2.14, 0.0, 0.0], area_or_radius: 4.28 * 0.10,
        v_axis: [0.0, 0.0, 0.05], spread_cos: (110.0_f32.to_radians() * 0.5).cos(),
        normal: [0.0, -1.0, 0.0], spot_blend: 0.0,
        color: blackbody_rgb(3100.0), power: 14.0, group_mask: 4, pad: [0; 3],
    });
    mb.add_box(Vec3::new(-9.65, 1.85, -4.22), Vec3::new(-9.35, 3.30, -4.17), 5, false);
    lights.push(GpuLight {
        position: [-9.50, 2.65, -4.08], light_type: 0,
        u_axis: [0.16, 0.0, 0.0], area_or_radius: 0.32 * 1.45,
        v_axis: [0.0, 0.72, 0.0], spread_cos: (145.0_f32.to_radians() * 0.5).cos(),
        normal: [-0.55, 0.15, 0.82], spot_blend: 0.0,
        color: [0.96, 0.97, 1.0], power: 18.0, group_mask: 1, pad: [0; 3],
    });
    mb.add_box(Vec3::new(-21.0, -0.35, -5.2), Vec3::new(-16.0, 0.32, 5.2), 13, false);
    mb.add_box(Vec3::new(-21.0, 0.32, -5.2), Vec3::new(-20.4, 2.45, 5.2), 7, true);
    mb.add_box(Vec3::new(-20.4, 0.32, -5.2), Vec3::new(-16.0, 4.6, -4.6), 7, true);
    mb.add_box(Vec3::new(-20.4, 0.32, 4.6), Vec3::new(-16.0, 4.6, 5.2), 7, true);
    lights.push(GpuLight {
        position: [-15.90, 1.64, 0.0], light_type: 0,
        u_axis: [0.0, 0.0, 2.08], area_or_radius: 4.16 * 2.52,
        v_axis: [0.0, 1.26, 0.0], spread_cos: (155.0_f32.to_radians() * 0.5).cos(),
        normal: [0.98, 0.18, 0.0], spot_blend: 0.0,
        color: [0.96, 0.97, 1.0], power: 24.0, group_mask: 1, pad: [0; 3],
    });
    lights.push(GpuLight {
        position: [-14.2, 4.8, 0.0], light_type: 0,
        u_axis: [0.0, 0.0, 2.2], area_or_radius: 4.4 * 0.6,
        v_axis: [0.3, 0.0, 0.0], spread_cos: (145.0_f32.to_radians() * 0.5).cos(),
        normal: [-0.85, -0.52, 0.0], spot_blend: 0.0,
        color: [0.96, 0.95, 0.93], power: 6.5, group_mask: 1, pad: [0; 3],
    });
    lights.push(GpuLight {
        position: [0.0, 6.5, 4.8], light_type: 2,
        u_axis: [0.0, -0.82, 0.57], area_or_radius: 0.14,
        v_axis: [0.0, 0.0, 0.0], spread_cos: (42.0_f32.to_radians() * 0.5).cos(),
        normal: [0.0, -0.82, 0.57], spot_blend: 0.45,
        color: blackbody_rgb(4200.0), power: 90.0, group_mask: 8, pad: [0; 3],
    });
    lights.push(GpuLight {
        position: [-3.8, 5.2, 4.4], light_type: 1,
        u_axis: [0.0, 0.0, 0.0], area_or_radius: 0.18,
        v_axis: [0.0, 0.0, 0.0], spread_cos: -1.0,
        normal: [0.0, -1.0, 0.0], spot_blend: 0.0,
        color: blackbody_rgb(3400.0), power: 45.0, group_mask: 8, pad: [0; 3],
    });

    mb.add_crystal_prism(Vec3::new(3.25, 3.60, 4.85), 0.36, 1.25, 8);
    let spheres = vec![
        GpuSphere { center: [1.85, 4.02, 4.95], radius: 0.42, mat_id: 8, flags: 0, pad: [0; 2] },
        GpuSphere { center: [0.70, 4.02, 4.95], radius: 0.42, mat_id: 9, flags: 0, pad: [0; 2] },
        GpuSphere { center: [-0.45, 4.02, 4.95], radius: 0.42, mat_id: 10, flags: 0, pad: [0; 2] },
        GpuSphere { center: [-1.60, 4.02, 4.95], radius: 0.42, mat_id: 11, flags: 0, pad: [0; 2] },
        GpuSphere { center: [1.75, 0.52, -0.2], radius: 0.52, mat_id: 8, flags: 1, pad: [0; 2] },
        GpuSphere { center: [0.45, 0.44, 0.4], radius: 0.44, mat_id: 9, flags: 1, pad: [0; 2] },
        GpuSphere { center: [-0.75, 0.44, 0.4], radius: 0.44, mat_id: 10, flags: 1, pad: [0; 2] },
        GpuSphere { center: [-1.85, 0.44, -0.1], radius: 0.44, mat_id: 11, flags: 1, pad: [0; 2] },
        GpuSphere { center: [-10.8, 0.48, 0.0], radius: 0.48, mat_id: 8, flags: 1, pad: [0; 2] },
    ];
    (mb, lights, spheres)
}

// ============================================================================
// LEVEL 1: THE BACKROOMS â€” LEVEL 0 (Endless Non-Euclidean Yellow Office Maze!)
// Zero brutalist concrete, zero spheres â€” damp yellow wallpaper, office carpet,
// acoustic drop-ceiling grid, humming fluorescent troffers & infinite 2D loop!
// ============================================================================
fn build_level_1() -> (MeshBuilder, Vec<GpuLight>, Vec<GpuSphere>) {
    let mut mb = MeshBuilder::new();
    let mut lights = Vec::new();
    let spheres: Vec<GpuSphere> = Vec::new(); // Pure Backrooms liminal space â€” ZERO spheres!

    // Continuous damp office carpet & acoustic drop-ceiling spanning 48m x 48m (3x3 repeating 16m cells!)
    let ceil_h = 3.05f32;
    mb.add_box(Vec3::new(-24.0, -0.25, -24.0), Vec3::new(24.0, 0.0, 24.0), 19, false);
    mb.add_box(Vec3::new(-24.0, ceil_h, -24.0), Vec3::new(24.0, ceil_h + 0.25, 24.0), 20, false);

    // Repeating 16m x 16m asymmetrical Backrooms Level 0 maze tile (3x3 copies -> infinite in ALL directions!)
    for gx in -1..=1 {
        for gz in -1..=1 {
            let ox = (gx as f32) * 16.0;
            let oz = (gz as f32) * 16.0;
            let solid = gx == 0 && gz == 0; // Colliders only needed in active central wrap cell!

            // 1. Classic Backrooms offset freestanding yellow pillars
            mb.add_box(Vec3::new(ox - 5.2, 0.0, oz - 5.2), Vec3::new(ox - 4.45, ceil_h, oz - 4.45), 18, solid);
            mb.add_box(Vec3::new(ox + 4.45, 0.0, oz - 5.2), Vec3::new(ox + 5.2, ceil_h, oz - 4.45), 18, solid);
            mb.add_box(Vec3::new(ox - 5.2, 0.0, oz + 4.45), Vec3::new(ox - 4.45, ceil_h, oz + 5.2), 18, solid);
            mb.add_box(Vec3::new(ox + 4.45, 0.0, oz + 4.45), Vec3::new(ox + 5.2, ceil_h, oz + 5.2), 18, solid);

            // 2. Iconic off-center L-shaped partition wall with open office doorway & overhead lintel
            mb.add_box(Vec3::new(ox - 2.35, 0.0, oz - 2.4), Vec3::new(ox - 1.95, ceil_h, oz + 2.8), 18, solid);
            mb.add_box(Vec3::new(ox - 1.95, 0.0, oz + 2.4), Vec3::new(ox + 0.2, ceil_h, oz + 2.8), 18, solid);
            // Wide doorway lintel bridging to East partition (Z = +2.4..+2.8, opening X = +0.2..+2.6)
            mb.add_box(Vec3::new(ox + 0.2, 2.35, oz + 2.4), Vec3::new(ox + 2.6, ceil_h, oz + 2.8), 18, false);
            mb.add_box(Vec3::new(ox + 2.6, 0.0, oz + 2.4), Vec3::new(ox + 5.6, ceil_h, oz + 2.8), 18, solid);

            // 3. Secondary baffling yellow partition forming long liminal sightline corridors
            mb.add_box(Vec3::new(ox + 1.85, 0.0, oz - 6.4), Vec3::new(ox + 2.25, ceil_h, oz - 1.4), 18, solid);
            mb.add_box(Vec3::new(ox + 2.25, 0.0, oz - 1.8), Vec3::new(ox + 6.4, ceil_h, oz - 1.4), 18, solid);
            // Overhead beam / awkward office soffit framing the main corridor
            mb.add_box(Vec3::new(ox - 6.4, 2.38, oz - 1.8), Vec3::new(ox - 2.35, ceil_h, oz - 1.4), 18, false);
            mb.add_box(Vec3::new(ox - 6.4, 0.0, oz - 1.8), Vec3::new(ox - 6.0, ceil_h, oz + 1.6), 18, solid);

            // 4. Inexplicable half-width alcove wall + strange narrow pillar pair
            mb.add_box(Vec3::new(ox - 0.6, 0.0, oz + 5.6), Vec3::new(ox + 2.4, ceil_h, oz + 6.0), 18, solid);
            mb.add_box(Vec3::new(ox - 6.2, 0.0, oz - 6.6), Vec3::new(ox - 2.4, ceil_h, oz - 6.2), 18, solid);

            // 5. Recessed 2x4 glowing fluorescent ceiling troffer panels (skip one corner for eerie dark alcove!)
            for fx in [-6.0f32, -2.0, 2.0, 6.0] {
                for fz in [-6.0f32, -2.0, 2.0, 6.0] {
                    // Leave one dark dead-bulb corner in every cell for liminal contrast!
                    if (fx + 6.0).abs() < 0.1 && (fz - 6.0).abs() < 0.1 { continue; }
                    if (fx - 6.0).abs() < 0.1 && (fz + 2.0).abs() < 0.1 { continue; }
                    mb.add_box(
                        Vec3::new(ox + fx - 0.30, ceil_h - 0.02, oz + fz - 0.60),
                        Vec3::new(ox + fx + 0.30, ceil_h + 0.01, oz + fz + 0.60),
                        21,
                        false,
                    );
                }
            }
        }
    }

    // 7 Analytical Humming Fluorescent Ceiling Lights covering the active cell & immediate receding corridors!
    // (Using 4300K slightly greenish-warm fluorescent spectrum!)
    let fluor_col = [0.94, 1.0, 0.78];
    for &(lx, lz, pwr) in &[
        (0.0f32, -4.0f32, 16.0f32),
        (0.0, 0.0, 15.0),
        (0.0, 4.4, 15.0),
        (-4.5, -2.0, 14.0),
        (4.5, 0.5, 14.0),
        (0.0, 11.5, 16.0),  // Illuminated receding hall straight ahead!
        (0.0, -11.5, 14.0), // Illuminated receding hall behind!
    ] {
        lights.push(GpuLight {
            position: [lx, ceil_h - 0.05, lz], light_type: 0,
            u_axis: [0.42, 0.0, 0.0], area_or_radius: 0.84 * 1.40,
            v_axis: [0.0, 0.0, 0.70], spread_cos: (145.0_f32.to_radians() * 0.5).cos(),
            normal: [0.0, -1.0, 0.0], spot_blend: 0.0,
            color: fluor_col, power: pwr, group_mask: 2, pad: [0; 3],
        });
    }

    (mb, lights, spheres)
}

// ============================================================================
// LEVEL 2: DREAMCORE POOLROOMS (Glossy White Ceramic Tiles, Rippling Turquoise
// Water, Stairs-to-Nowhere & Infinite Arched Water Tunnel â€” ZERO spheres!)
// ============================================================================
fn build_level_2() -> (MeshBuilder, Vec<GpuLight>, Vec<GpuSphere>) {
    let mut mb = MeshBuilder::new();
    let mut lights = Vec::new();
    let spheres: Vec<GpuSphere> = Vec::new(); // Pure Poolrooms architecture â€” ZERO spheres!

    // --- MAIN CATHEDRAL WHITE-TILE POOL ATRIUM (x: -8..8, z: -8..8) ---
    // Glowing turquoise mosaic pool floor + true single-interface rippling clear Cycles water surface (y = -0.05)
    // (Single top air->water interface eliminates 3cm thin-wafer TIR trapping and boosts FPS 10x!)
    mb.add_box(Vec3::new(-8.4, -0.95, -8.4), Vec3::new(8.4, -0.64, 40.4), 17, false);
    mb.push_quad(
        Vec3::new(-8.0, -0.05, 40.0),
        Vec3::new(8.0, -0.05, 40.0),
        Vec3::new(8.0, -0.05, -8.0),
        Vec3::new(-8.0, -0.05, -8.0),
        15,
    );

    // Outer Glossy White Ceramic Tile Walls (mat 16)
    mb.add_box(Vec3::new(-8.4, -0.7, -8.4), Vec3::new(8.4, 7.2, -8.0), 16, true);   // South wall
    mb.add_box(Vec3::new(-8.4, -0.7, -8.0), Vec3::new(-8.0, 7.2, 8.4), 16, true);   // West wall
    mb.add_box(Vec3::new(8.0, -0.7, -8.0), Vec3::new(8.4, 7.2, 8.4), 16, true);     // East wall
    // North Atrium wall with Grand Semicircular White-Tile Arched Portal into the Infinite Water Tunnel!
    mb.add_round_arch_z(0.0, -0.7, 2.7, 7.2, 2.65, -8.0, 8.0, 7.55, 8.20, 16, true);

    // Vaulted White-Tile Ceiling with Grand 6.6m x 6.6m Open Pastel-Sky Skylight Cutout
    mb.add_box(Vec3::new(-8.4, 6.75, -8.4), Vec3::new(8.4, 7.25, -3.3), 16, false);
    mb.add_box(Vec3::new(-8.4, 6.75, 3.3), Vec3::new(8.4, 7.25, 8.4), 16, false);
    mb.add_box(Vec3::new(-8.4, 6.75, -3.3), Vec3::new(-3.3, 7.25, 3.3), 16, false);
    mb.add_box(Vec3::new(3.3, 6.75, -3.3), Vec3::new(8.4, 7.25, 3.3), 16, false);
    mb.add_box(Vec3::new(-3.5, 7.25, -3.5), Vec3::new(3.5, 9.0, -3.2), 16, false);
    mb.add_box(Vec3::new(-3.5, 7.25, 3.2), Vec3::new(3.5, 9.0, 3.5), 16, false);
    mb.add_box(Vec3::new(-3.5, 7.25, -3.2), Vec3::new(-3.2, 9.0, 3.2), 16, false);
    mb.add_box(Vec3::new(3.2, 7.25, -3.2), Vec3::new(3.5, 9.0, 3.2), 16, false);

    // 4 Glossy White-Tile Arched Colonnade Piers rising straight out of the turquoise pool!
    for &(cx, cz) in &[(-3.6f32, -3.6f32), (3.6, -3.6), (-3.6, 3.6), (3.6, 3.6)] {
        mb.add_box(Vec3::new(cx - 0.50, -0.68, cz - 0.50), Vec3::new(cx + 0.50, 6.80, cz + 0.50), 16, true);
    }
    // Iconic Interior Curved Poolroom Arches connecting the 4 columns over the glowing water!
    mb.add_round_arch_x(0.0, 3.1, 4.1, 6.75, 2.55, -3.1, 3.1, -4.10, -3.10, 16, false);
    mb.add_round_arch_x(0.0, 3.1, 4.1, 6.75, 2.55, -3.1, 3.1, 3.10, 4.10, 16, false);

    // Dry White-Tile South Promenade + Narrow Central Stepping Bridge + Central Plinth
    mb.add_box(Vec3::new(-8.0, -0.64, -8.0), Vec3::new(8.0, 0.04, -6.2), 16, false);
    mb.add_box(Vec3::new(-0.95, -0.64, -6.2), Vec3::new(0.95, 0.04, 8.2), 16, false);
    mb.add_box(Vec3::new(-1.85, -0.64, -1.85), Vec3::new(1.85, 0.06, 1.85), 16, false);
    // Submerged pool steps descending straight into the clear glowing turquoise water
    mb.add_box(Vec3::new(1.8, -0.64, -6.2), Vec3::new(5.4, -0.18, -5.50), 16, false);
    mb.add_box(Vec3::new(1.8, -0.64, -5.50), Vec3::new(5.4, -0.38, -4.80), 16, false);

    // ICONIC POOLROOMS IMPOSSIBLE STAIRCASE-TO-NOWHERE (West wall: climbs straight into the solid tiled ceiling!)
    for i in 0..20 {
        let fi = i as f32;
        let sz0 = -4.2 + fi * 0.34;
        let sy1 = 0.04 + (fi + 1.0) * 0.32;
        mb.add_box(Vec3::new(-7.95, -0.64, sz0), Vec3::new(-6.05, sy1, sz0 + 0.36), 16, false);
    }
    mb.colliders.push(ColliderBox { min: Vec3::new(-8.0, 0.0, -4.2), max: Vec3::new(-6.0, 6.8, 2.8) });

    // ICONIC POOLROOMS MYSTERIOUS SUBMERGED ARCHED ALCOVE (East wall: glowing dark-teal water tunnel recess!)
    mb.add_round_arch_x(0.0, -0.7, 1.9, 4.2, 1.65, -2.4, 2.4, 7.25, 8.0, 16, true);
    mb.add_box(Vec3::new(6.2, -0.64, -1.5), Vec3::new(7.25, -0.22, 1.5), 16, false);
    mb.add_box(Vec3::new(7.85, 0.05, -1.45), Vec3::new(7.98, 2.15, 1.45), 14, false); // Dark uncanny void behind arch!

    // --- INFINITE ARCHED WATER TUNNEL (z: 8.0 .. 40.0, 4 identical 8.0m glossy white-tile bays!) ---
    mb.add_box(Vec3::new(-4.0, -0.7, 8.0), Vec3::new(-3.55, 5.8, 40.4), 16, true);
    mb.add_box(Vec3::new(3.55, -0.7, 8.0), Vec3::new(4.0, 5.8, 40.4), 16, true);
    mb.add_box(Vec3::new(-4.0, -0.7, 40.0), Vec3::new(4.0, 5.8, 40.5), 16, true);
    // Dry narrow white-tiled side walkways flanking the flooded central water channel (x: -2.0..2.0)
    mb.add_box(Vec3::new(-3.55, -0.64, 8.0), Vec3::new(-2.05, 0.04, 40.0), 16, false);
    mb.add_box(Vec3::new(2.05, -0.64, 8.0), Vec3::new(3.55, 0.04, 40.0), 16, false);

    for bay in 0..4 {
        let bz0 = 8.0 + (bay as f32) * 8.0;
        if bay > 0 {
            mb.add_round_arch_z(0.0, -0.7, 2.55, 5.6, 2.35, -3.55, 3.55, bz0 - 0.35, bz0 + 0.35, 16, true);
        }
        // Repeating ceiling skylight slots slashing bright sun shafts onto the white tiles & water!
        mb.add_box(Vec3::new(-3.6, 5.35, bz0), Vec3::new(3.6, 5.85, bz0 + 2.5), 16, false);
        mb.add_box(Vec3::new(-3.6, 5.35, bz0 + 5.5), Vec3::new(3.6, 5.85, bz0 + 8.0), 16, false);
        mb.add_box(Vec3::new(-3.6, 5.35, bz0 + 2.5), Vec3::new(-1.85, 5.85, bz0 + 5.5), 16, false);
        mb.add_box(Vec3::new(1.85, 5.35, bz0 + 2.5), Vec3::new(3.6, 5.85, bz0 + 5.5), 16, false);
        // Subtle recessed warm pool-niche light bar along right walkway
        mb.add_box(Vec3::new(3.51, 0.28, bz0 + 2.8), Vec3::new(3.57, 0.42, bz0 + 5.2), 6, false);
    }

    // Skylight Portals (sunlit Poolrooms bounce!)
    lights.push(GpuLight {
        position: [0.0, 7.6, 0.0], light_type: 0,
        u_axis: [3.2, 0.0, 0.0], area_or_radius: 6.4 * 6.4,
        v_axis: [0.0, 0.0, 3.2], spread_cos: (155.0_f32.to_radians() * 0.5).cos(),
        normal: [0.0, -1.0, 0.0], spot_blend: 0.0,
        color: [0.95, 0.99, 1.0], power: 34.0, group_mask: 1, pad: [0; 3],
    });
    for bay in 0..4 {
        let lz = 12.0 + (bay as f32) * 8.0;
        lights.push(GpuLight {
            position: [0.0, 5.65, lz], light_type: 0,
            u_axis: [1.75, 0.0, 0.0], area_or_radius: 3.5 * 2.8,
            v_axis: [0.0, 0.0, 1.4], spread_cos: (148.0_f32.to_radians() * 0.5).cos(),
            normal: [0.0, -1.0, 0.0], spot_blend: 0.0,
            color: [0.92, 0.98, 1.0], power: 20.0, group_mask: 1, pad: [0; 3],
        });
    }
    // Soft underwater turquoise upward caustic fill from the sunlit atrium pool!
    lights.push(GpuLight {
        position: [0.0, -0.18, 0.0], light_type: 0,
        u_axis: [3.4, 0.0, 0.0], area_or_radius: 6.8 * 6.8,
        v_axis: [0.0, 0.0, 3.4], spread_cos: (150.0_f32.to_radians() * 0.5).cos(),
        normal: [0.0, 1.0, 0.0], spot_blend: 0.0,
        color: [0.35, 0.92, 0.98], power: 7.5, group_mask: 2, pad: [0; 3],
    });

    (mb, lights, spheres)
}

// ============================================================================
// LEVEL 3: SURREAL PALAZZO (De Chirico x Monument Valley x Twin Peaks Dream!)
// Sun-baked Terracotta Arcades, Polished Black-and-White Checkered Marble,
// Upside-Down Escher Stairs & Bigger-on-the-Inside Cobalt Colonnade â€” ZERO spheres!
// ============================================================================
fn build_level_3() -> (MeshBuilder, Vec<GpuLight>, Vec<GpuSphere>) {
    let mut mb = MeshBuilder::new();
    let mut lights = Vec::new();
    let spheres: Vec<GpuSphere> = Vec::new(); // Pure surreal architecture â€” ZERO spheres!

    // --- UPPER WORLD: SUNLIT CHECKERED MARBLE PLAZA & TERRACOTTA ARCADES (x: -15..15, z: -15..15) ---
    mb.add_box(Vec3::new(-15.5, -0.35, -15.5), Vec3::new(15.5, 0.0, 15.5), 24, false); // Polished B&W Checkered Marble!

    // Outer perimeter Mediterranean terracotta courtyard walls (open golden-hour sky above!)
    mb.add_box(Vec3::new(-15.5, 0.0, -15.5), Vec3::new(15.5, 5.2, -15.0), 22, true); // South wall
    mb.add_box(Vec3::new(-15.5, 0.0, 15.0), Vec3::new(15.5, 7.6, 15.5), 22, true);   // North towering facade
    mb.add_box(Vec3::new(-15.5, 0.0, -15.0), Vec3::new(-15.0, 6.2, 15.0), 22, true); // West loggia back wall
    mb.add_box(Vec3::new(15.0, 0.0, -15.0), Vec3::new(15.5, 6.2, 15.0), 22, true);   // East loggia back wall

    // Monumental West & East Terracotta Semicircular Arcades (5 repeating De Chirico arches per side!)
    mb.add_box(Vec3::new(-15.0, 5.8, -15.0), Vec3::new(-9.6, 6.25, 15.0), 23, false); // West loggia roof
    mb.add_box(Vec3::new(9.6, 5.8, -15.0), Vec3::new(15.0, 6.25, 15.0), 23, false);   // East loggia roof
    for i in 0..5 {
        let az = -12.0 + (i as f32) * 6.0;
        mb.add_round_arch_x(az, 0.0, 3.0, 5.9, 2.05, az - 3.0, az + 3.0, -10.3, -9.6, 22, true);
        mb.add_round_arch_x(az, 0.0, 3.0, 5.9, 2.05, az - 3.0, az + 3.0, 9.6, 10.3, 22, true);
    }

    // Walkable Cream-Sandstone Monumental Staircase (East plaza up to North Terracotta Overlook Balcony, y = 3.2m!)
    for i in 0..16 {
        let fi = i as f32;
        let sz0 = 2.0 + fi * 0.42;
        let sy1 = (fi + 1.0) * 0.20;
        mb.add_box(Vec3::new(6.4, 0.0, sz0), Vec3::new(8.8, sy1, sz0 + 0.44), 23, false);
    }
    // Upper North Terracotta Overlook Terrace (y = 3.2m, spanning across the North facade!)
    mb.add_box(Vec3::new(-9.6, 2.85, 8.7), Vec3::new(9.6, 3.20, 15.0), 23, false);
    mb.add_box(Vec3::new(-9.6, 3.20, 8.7), Vec3::new(6.2, 4.15, 9.0), 22, true); // Low terracotta parapet

    // IMPOSSIBLE ESCHER ARCHITECTURE ON THE NORTH & UPPER FACADES:
    // 1. Gravity-defying upside-down staircase jutting from the high North facade!
    for i in 0..8 {
        let fi = i as f32;
        mb.add_box(Vec3::new(-5.8 + fi * 0.55, 5.6 + fi * 0.22, 13.4), Vec3::new(-5.2 + fi * 0.55, 7.6, 15.0), 23, false);
    }
    // 2. Surreal mid-air sky doorway floating on a cantilevered sandstone bridge with nowhere to go!
    mb.add_box(Vec3::new(-9.6, 4.8, 3.0), Vec3::new(-4.8, 5.15, 4.6), 23, false);
    mb.add_round_arch_x(3.8, 5.15, 6.45, 7.8, 0.72, 2.8, 4.8, -5.25, -4.80, 23, false);
    // 3. Deep cobalt surrealist niche arch set high into the North facade
    mb.add_round_arch_z(0.0, 3.2, 5.2, 7.6, 1.55, -2.5, 2.5, 14.3, 15.0, 25, false);

    // THE FREESTANDING IMPOSSIBLE LIMESTONE ARCHED DOORWAY (standing all alone in the middle of the checkered plaza!)
    // Walk around it -> open sunlit plaza! Walk THROUGH it -> Bigger-on-the-Inside Cobalt Colonnade!
    mb.add_round_arch_z(0.0, 0.0, 2.15, 4.15, 1.15, -2.15, 2.15, 2.25, 2.95, 23, true);
    // Subtle warm golden light lining inside the freestanding arch reveal
    mb.add_box(Vec3::new(-1.17, 0.02, 2.54), Vec3::new(-1.11, 2.18, 2.66), 6, false);
    mb.add_box(Vec3::new(1.11, 0.02, 2.54), Vec3::new(1.17, 2.18, 2.66), 6, false);

    // --- LOWER WORLD: "BIGGER ON THE INSIDE" COBALT & CHECKERED MARBLE COLONNADE (y = -28.0 .. -20.4) ---
    let yb = -28.0f32;
    let yt = -20.4f32;
    mb.add_box(Vec3::new(-11.4, yb - 0.35, -13.8), Vec3::new(11.4, yb, 13.8), 24, false); // Polished B&W Checkered Marble!
    mb.add_box(Vec3::new(-11.4, yb, -13.8), Vec3::new(-10.8, yt, 13.8), 25, true);        // Deep Cobalt West wall
    mb.add_box(Vec3::new(10.8, yb, -13.8), Vec3::new(11.4, yt, 13.8), 25, true);          // Deep Cobalt East wall
    mb.add_box(Vec3::new(-11.4, yb, -13.8), Vec3::new(11.4, yt, -13.2), 25, true);        // South wall
    mb.add_box(Vec3::new(-11.4, yb, 13.2), Vec3::new(11.4, yt, 13.8), 25, true);          // North wall
    // Coffered cream-sandstone ceiling with dramatic golden skylight slit down the center nave!
    mb.add_box(Vec3::new(-11.4, yt - 0.35, -13.8), Vec3::new(-0.70, yt + 0.2, 13.8), 23, false);
    mb.add_box(Vec3::new(0.70, yt - 0.35, -13.8), Vec3::new(11.4, yt + 0.2, 13.8), 23, false);
    mb.add_box(Vec3::new(-0.70, yt - 0.05, -12.8), Vec3::new(0.70, yt + 0.06, 12.8), 6, false);

    // Twin Interior Deep-Cobalt & Terracotta Semicircular Arched Colonnades marching down the hall!
    for i in 0..5 {
        let az = -10.0 + (i as f32) * 5.0;
        let mat_a = if i % 2 == 0 { 25 } else { 22 };
        mb.add_round_arch_x(az, yb, yb + 3.6, yt - 0.35, 1.75, az - 2.5, az + 2.5, -4.4, -3.7, mat_a, true);
        mb.add_round_arch_x(az, yb, yb + 3.6, yt - 0.35, 1.75, az - 2.5, az + 2.5, 3.7, 4.4, mat_a, true);
    }
    // Glowing Warm Cream-Gold Return Archways at both ends of the Cobalt Colonnade
    for &pz in &[-13.0f32, 13.0] {
        mb.add_round_arch_z(0.0, yb, yb + 2.1, yb + 4.0, 1.15, -2.2, 2.2, pz - 0.22, pz + 0.22, 23, false);
        mb.add_box(Vec3::new(-1.12, yb + 0.02, pz - 0.05), Vec3::new(1.12, yb + 2.95, pz + 0.05), 6, false);
    }

    // Lights (Golden slit + glowing portals inside the Cobalt Colonnade + subtle arch warmth on plaza)
    lights.push(GpuLight {
        position: [0.0, 1.5, 2.58], light_type: 0,
        u_axis: [1.0, 0.0, 0.0], area_or_radius: 2.0 * 2.4,
        v_axis: [0.0, 1.2, 0.0], spread_cos: (145.0_f32.to_radians() * 0.5).cos(),
        normal: [0.0, 0.0, -1.0], spot_blend: 0.0,
        color: blackbody_rgb(3100.0), power: 12.0, group_mask: 4, pad: [0; 3],
    });
    for &lz in &[-5.5f32, 5.5] {
        lights.push(GpuLight {
            position: [0.0, yt - 0.14, lz], light_type: 0,
            u_axis: [0.68, 0.0, 0.0], area_or_radius: 1.36 * 10.8,
            v_axis: [0.0, 0.0, 5.4], spread_cos: (152.0_f32.to_radians() * 0.5).cos(),
            normal: [0.0, -1.0, 0.0], spot_blend: 0.0,
            color: blackbody_rgb(3600.0), power: 32.0, group_mask: 2, pad: [0; 3],
        });
    }
    lights.push(GpuLight {
        position: [0.0, yb + 1.5, 12.75], light_type: 0,
        u_axis: [1.1, 0.0, 0.0], area_or_radius: 2.2 * 2.8,
        v_axis: [0.0, 1.4, 0.0], spread_cos: (150.0_f32.to_radians() * 0.5).cos(),
        normal: [0.0, 0.0, -1.0], spot_blend: 0.0,
        color: blackbody_rgb(3000.0), power: 22.0, group_mask: 4, pad: [0; 3],
    });
    lights.push(GpuLight {
        position: [0.0, yb + 1.5, -12.75], light_type: 0,
        u_axis: [1.1, 0.0, 0.0], area_or_radius: 2.2 * 2.8,
        v_axis: [0.0, 1.4, 0.0], spread_cos: (150.0_f32.to_radians() * 0.5).cos(),
        normal: [0.0, 0.0, 1.0], spot_blend: 0.0,
        color: blackbody_rgb(3000.0), power: 18.0, group_mask: 4, pad: [0; 3],
    });

    (mb, lights, spheres)
}

// ============================================================================
// LEVEL 4: GOTHIC CRYPT & MOONLIT CLOISTER (Medieval Dark Fantasy Liminal!)
// Weathered ashlar stone, puddle-wet flagstones, pointed Gothic lancet arches,
// iron wall torches & central fire brazier, cold moonbeams & endless crypt loop!
// ============================================================================
fn build_level_4() -> (MeshBuilder, Vec<GpuLight>, Vec<GpuSphere>) {
    let mut mb = MeshBuilder::new();
    let mut lights = Vec::new();
    let spheres: Vec<GpuSphere> = Vec::new(); // Pure medieval dark fantasy â€” ZERO spheres!

    // Helper: forged black iron medieval wall torch sconce + glowing 1950K fire ember core
    let add_wall_torch = |mb: &mut MeshBuilder, x: f32, y: f32, z: f32, dir_x: f32| {
        let bx = x + dir_x * 0.16;
        mb.add_box(Vec3::new(x.min(bx) - 0.03, y - 0.04, z - 0.03), Vec3::new(x.max(bx) + 0.03, y + 0.04, z + 0.03), 4, false); // Bracket
        mb.add_box(Vec3::new(bx - 0.04, y - 0.18, z - 0.04), Vec3::new(bx + 0.04, y + 0.26, z + 0.04), 4, false); // Iron shaft
        mb.add_box(Vec3::new(bx - 0.09, y + 0.20, z - 0.09), Vec3::new(bx + 0.09, y + 0.30, z + 0.09), 4, false); // Sconce cup
        mb.add_box(Vec3::new(bx - 0.06, y + 0.30, z - 0.06), Vec3::new(bx + 0.06, y + 0.50, z + 0.06), 29, false); // Ember flame
    };

    // --- PART 1: RUINED MOONLIT ABBEY CLOISTER COURTYARD (x: -9..9, z: -9..9) ---
    mb.add_box(Vec3::new(-9.6, -0.35, -9.6), Vec3::new(9.6, 0.0, 41.6), 27, false); // Wet puddle-strewn medieval flagstones!

    // Towering weathered medieval stone abbey walls (broken crenellated open sky above!)
    mb.add_box(Vec3::new(-9.6, 0.0, -9.6), Vec3::new(9.6, 7.2, -9.0), 26, true); // South abbey wall
    mb.add_box(Vec3::new(-9.6, 0.0, -9.0), Vec3::new(-9.0, 8.2, 9.6), 26, true); // West cloister wall
    mb.add_box(Vec3::new(9.0, 0.0, -9.0), Vec3::new(9.6, 8.2, 9.6), 26, true);   // East cloister wall
    // North towering Gothic Facade with Monumental Pointed Cathedral Portal into the Endless Crypt!
    mb.add_pointed_arch_z(0.0, 0.0, 2.75, 8.6, 2.35, 2.25, -9.0, 9.0, 8.5, 9.3, 26, true);

    // Pointed Gothic Cloister Arcades framing West & East covered stone ambulatories!
    mb.add_box(Vec3::new(-9.0, 5.4, -9.0), Vec3::new(-4.8, 5.85, 9.0), 26, false); // West cloister stone roof
    mb.add_box(Vec3::new(4.8, 5.4, -9.0), Vec3::new(9.0, 5.85, 9.0), 26, false);   // East cloister stone roof
    for i in 0..3 {
        let az = -6.0 + (i as f32) * 6.0;
        mb.add_pointed_arch_x(az, 0.0, 2.3, 5.5, 1.85, 1.85, az - 3.0, az + 3.0, -5.45, -4.75, 26, true);
        mb.add_pointed_arch_x(az, 0.0, 2.3, 5.5, 1.85, 1.85, az - 3.0, az + 3.0, 4.75, 5.45, 26, true);
    }
    // Broken medieval flying stone ribs arching across the open twilight sky!
    mb.add_box(Vec3::new(-5.2, 6.2, -3.25), Vec3::new(5.2, 6.75, -2.75), 26, false);
    mb.add_box(Vec3::new(-5.2, 6.2, 2.75), Vec3::new(-1.2, 6.75, 3.25), 26, false); // Half-collapsed gothic rib!
    mb.add_box(Vec3::new(1.8, 6.2, 2.75), Vec3::new(5.2, 6.75, 3.25), 26, false);

    // Central Medieval Stone Plinth & Burning Forged-Iron Fire Brazier!
    mb.add_box(Vec3::new(-1.35, 0.0, -1.35), Vec3::new(1.35, 0.24, 1.35), 26, true);
    mb.add_box(Vec3::new(-0.85, 0.24, -0.85), Vec3::new(0.85, 0.62, 0.85), 26, true);
    mb.add_box(Vec3::new(-0.55, 0.62, -0.55), Vec3::new(0.55, 1.02, 0.55), 4, true); // Iron fire basket
    mb.add_box(Vec3::new(-0.36, 0.98, -0.36), Vec3::new(0.36, 1.34, 0.36), 29, false); // Roaring medieval ember fire!
    // Narrow weathered medieval stone staircase ascending the South-West cloister to an eerie lookout landing
    for i in 0..12 {
        let fi = i as f32;
        let sz0 = -8.6 + fi * 0.40;
        let sy1 = (fi + 1.0) * 0.22;
        mb.add_box(Vec3::new(-8.95, 0.0, sz0), Vec3::new(-6.6, sy1, sz0 + 0.42), 26, false);
    }
    mb.add_box(Vec3::new(-8.95, 2.35, -3.8), Vec3::new(-6.2, 2.64, -1.2), 26, false);

    // Cloister Iron Wall Torches flanking the North Gothic Portal
    add_wall_torch(&mut mb, -4.72, 2.25, 0.0, 1.0);
    add_wall_torch(&mut mb, 4.72, 2.25, 0.0, -1.0);
    add_wall_torch(&mut mb, -2.75, 2.45, 8.42, 0.0);
    add_wall_torch(&mut mb, 2.75, 2.45, 8.42, 0.0);

    // --- PART 2: ENDLESS TORCHLIT GOTHIC CRYPT CORRIDOR (z: 9.0 .. 41.0, 4 identical 8m vaulted bays!) ---
    mb.add_box(Vec3::new(-4.3, 0.0, 9.0), Vec3::new(-3.6, 6.4, 41.6), 26, true); // Crypt West stone wall
    mb.add_box(Vec3::new(3.6, 0.0, 9.0), Vec3::new(4.3, 6.4, 41.6), 26, true);   // Crypt East stone wall
    mb.add_box(Vec3::new(-4.3, 0.0, 41.0), Vec3::new(4.3, 6.4, 41.6), 26, true); // Far abyss end wall

    for bay in 0..4 {
        let bz0 = 9.0 + (bay as f32) * 8.0;
        // Pointed Gothic Stone Transverse Arch Vault every 8m!
        if bay > 0 {
            mb.add_pointed_arch_z(0.0, 0.0, 2.45, 6.2, 2.25, 2.15, -3.6, 3.6, bz0 - 0.40, bz0 + 0.40, 26, true);
        }
        // Vaulted stone ceiling with narrow medieval moonlit slit opening in each bay!
        mb.add_box(Vec3::new(-3.8, 5.75, bz0), Vec3::new(3.8, 6.35, bz0 + 3.2), 26, false);
        mb.add_box(Vec3::new(-3.8, 5.75, bz0 + 4.8), Vec3::new(3.8, 6.35, bz0 + 8.0), 26, false);
        mb.add_box(Vec3::new(-3.8, 5.75, bz0 + 3.2), Vec3::new(-0.45, 6.35, bz0 + 4.8), 26, false);
        mb.add_box(Vec3::new(0.45, 5.75, bz0 + 3.2), Vec3::new(3.8, 6.35, bz0 + 4.8), 26, false);
        // Heavy dark-oak & iron gothic buttress piers + flickering iron wall torches along both walls
        mb.add_box(Vec3::new(-3.6, 0.0, bz0 + 3.65), Vec3::new(-3.15, 5.75, bz0 + 4.35), 26, true);
        mb.add_box(Vec3::new(3.15, 0.0, bz0 + 3.65), Vec3::new(3.6, 5.75, bz0 + 4.35), 26, true);
        add_wall_torch(&mut mb, -3.12, 2.15, bz0 + 4.0, 1.0);
        add_wall_torch(&mut mb, 3.12, 2.15, bz0 + 4.0, -1.0);
    }

    // Lights: Warm 1950K Medieval Brazier & Crypt Torches contrasting with Cold 8500K Moonlight Slits!
    // 1. Central Roaring Cloister Fire Brazier (soft spherical point light!)
    lights.push(GpuLight {
        position: [0.0, 1.52, 0.0], light_type: 1,
        u_axis: [0.0, 0.0, 0.0], area_or_radius: 0.24,
        v_axis: [0.0, 0.0, 0.0], spread_cos: -1.0,
        normal: [0.0, 1.0, 0.0], spot_blend: 0.0,
        color: blackbody_rgb(1950.0), power: 190.0, group_mask: 4, pad: [0; 3],
    });
    // 2. Cold Pale-Blue Moonlight pouring into the Ruined Cloister Courtyard
    lights.push(GpuLight {
        position: [0.0, 8.8, 0.0], light_type: 0,
        u_axis: [4.2, 0.0, 0.0], area_or_radius: 8.4 * 8.4,
        v_axis: [0.0, 0.0, 4.2], spread_cos: (160.0_f32.to_radians() * 0.5).cos(),
        normal: [0.18, -0.98, 0.10], spot_blend: 0.0,
        color: [0.46, 0.62, 0.96], power: 10.5, group_mask: 1, pad: [0; 3],
    });
    // 3. Torchlit Crypt Firelight Pools + Cold Moonbeams down the Endless Vaulted Nave
    for bay in 0..3 {
        let tz = 13.0 + (bay as f32) * 8.0;
        lights.push(GpuLight {
            position: [0.0, 2.55, tz], light_type: 1,
            u_axis: [0.0, 0.0, 0.0], area_or_radius: 0.22,
            v_axis: [0.0, 0.0, 0.0], spread_cos: -1.0,
            normal: [0.0, -1.0, 0.0], spot_blend: 0.0,
            color: blackbody_rgb(1950.0), power: 135.0, group_mask: 4, pad: [0; 3],
        });
        lights.push(GpuLight {
            position: [0.0, 5.95, tz], light_type: 0,
            u_axis: [0.42, 0.0, 0.0], area_or_radius: 0.84 * 1.5,
            v_axis: [0.0, 0.0, 0.75], spread_cos: (130.0_f32.to_radians() * 0.5).cos(),
            normal: [0.0, -1.0, 0.0], spot_blend: 0.0,
            color: [0.42, 0.58, 0.98], power: 8.5, group_mask: 1, pad: [0; 3],
        });
    }

    (mb, lights, spheres)
}

// ============================================================================
// Engine State & Per-Level Non-Euclidean Physics
// ============================================================================
struct EngineState {
    current_level: u32,
    bvh_nodes: Vec<BvhNode>,
    triangles: Vec<GpuTriangle>,
    materials: Vec<GpuMaterial>,
    lights: Vec<GpuLight>,
    spheres: Vec<GpuSphere>,
    colliders: Vec<ColliderBox>,

    // Parsed OCIO LUT scratch buffer (persisted across level switches!)
    lut_f16: Vec<u16>,
    lut_dim: u32,

    // Camera & Walkthrough State
    cam_pos: Vec3,
    yaw: f32,
    pitch: f32,
    focal_mm: f32,
    fstop: f32,
    focus_dist: f32,
    fly_mode: bool,
    crouch: bool,
    vel_y: f32,
    grounded: bool,
    portal_cooldown: f32,

    // Cycles Settings & Uniforms
    uniforms: PathTraceUniforms,
    sun_elev_deg: f32,
    sun_azim_deg: f32,
    sun_angle_deg: f32,
}

static mut ENGINE: Option<EngineState> = None;

fn state_mut() -> &'static mut EngineState {
    unsafe { (*std::ptr::addr_of_mut!(ENGINE)).as_mut().expect("engine_init not called") }
}

fn state_ref() -> &'static EngineState {
    unsafe { (*std::ptr::addr_of!(ENGINE)).as_ref().expect("engine_init not called") }
}

fn build_level_geometry(level_id: u32) -> (MeshBuilder, Vec<GpuLight>, Vec<GpuSphere>) {
    match level_id {
        1 => build_level_1(),
        2 => build_level_2(),
        3 => build_level_3(),
        4 => build_level_4(),
        _ => build_level_0(),
    }
}

fn build_scene_state(level_id: u32) -> EngineState {
    let mats = build_materials();
    let (mb, lights, spheres) = build_level_geometry(level_id);
    let (bvh_nodes, triangles) = build_bvh(&mb.tris);
    let num_lights = lights.len() as u32;
    let num_spheres = spheres.len() as u32;

    let mut st = EngineState {
        current_level: level_id,
        bvh_nodes,
        triangles,
        materials: mats,
        lights,
        spheres,
        colliders: mb.colliders,
        lut_f16: Vec::new(),
        lut_dim: 0,
        cam_pos: Vec3::new(0.0, 1.68, -5.75),
        yaw: 0.0,
        pitch: 0.08,
        focal_mm: 24.0,
        fstop: 0.0,
        focus_dist: 4.5,
        fly_mode: false,
        crouch: false,
        vel_y: 0.0,
        grounded: true,
        portal_cooldown: 0.0,
        sun_elev_deg: 58.0,
        sun_azim_deg: 215.0,
        sun_angle_deg: 4.5,
        uniforms: PathTraceUniforms {
            cam_pos: [0.0, 1.68, -5.75], frame_index: 0,
            cam_fwd: [0.0, 0.0, 1.0], sample_count: 0,
            cam_right: [1.0, 0.0, 0.0], width: 1280,
            cam_up: [0.0, 1.0, 0.0], height: 800,
            sensor_half_w: 0.75, sensor_half_h: 0.47, aperture_radius: 0.0, focus_dist: 4.5,
            sun_dir: [0.0, 0.85, 0.52], sun_cos_half_angle: 0.999,
            sun_color: [1.0, 0.98, 0.95], sun_strength: 7.5,
            sky_strength: 1.35, max_bounces: 8, samples_per_frame: 1, light_mask: 0b0111,
            show_monoliths: 0, num_lights, num_spheres, clamp_indirect: 12.0,
            adaptive_threshold: 0.015, filter_glossy: 0.40, pad_u0: 0.0, pad_u1: 0.0,
        },
    };
    apply_bookmark_on(&mut st, 0);
    st
}

fn apply_bookmark_on(st: &mut EngineState, idx: u32) {
    match st.current_level {
        1 => match idx {
            // Backrooms Level 0: Infinite Yellow Fluorescent Maze
            0 => { st.cam_pos = Vec3::new(-0.35, 1.62, -4.15); st.yaw = 0.24; st.pitch = 0.02; st.focal_mm = 22.0; }
            1 => { st.cam_pos = Vec3::new(0.25, 1.62, -0.35); st.yaw = 0.08; st.pitch = 0.0; st.focal_mm = 24.0; }
            2 => { st.cam_pos = Vec3::new(-5.8, 1.62, 5.8); st.yaw = 2.35; st.pitch = 0.03; st.focal_mm = 22.0; }
            _ => { st.cam_pos = Vec3::new(3.6, 0.72, -3.5); st.yaw = -0.78; st.pitch = 0.14; st.focal_mm = 20.0; }
        },
        2 => match idx {
            // Dreamcore Ceramic Poolrooms
            0 => { st.cam_pos = Vec3::new(0.0, 1.68, -7.15); st.yaw = 0.0; st.pitch = 0.04; st.focal_mm = 22.0; }
            1 => { st.cam_pos = Vec3::new(-2.75, 1.68, 9.2); st.yaw = 0.12; st.pitch = 0.01; st.focal_mm = 24.0; }
            2 => { st.cam_pos = Vec3::new(2.2, 1.68, -5.8); st.yaw = -0.82; st.pitch = 0.14; st.focal_mm = 20.0; }
            _ => { st.cam_pos = Vec3::new(3.8, 1.18, -2.5); st.yaw = -0.58; st.pitch = 0.10; st.focal_mm = 22.0; }
        },
        3 => match idx {
            // Surreal Palazzo (De Chirico Terracotta & Checkered Marble)
            0 => { st.cam_pos = Vec3::new(0.0, 1.68, -10.5); st.yaw = 0.0; st.pitch = 0.08; st.focal_mm = 22.0; }
            1 => { st.cam_pos = Vec3::new(0.0, -26.32, -10.8); st.yaw = 0.0; st.pitch = 0.04; st.focal_mm = 22.0; }
            2 => { st.cam_pos = Vec3::new(3.2, 4.88, 11.4); st.yaw = -2.65; st.pitch = -0.18; st.focal_mm = 22.0; }
            _ => { st.cam_pos = Vec3::new(-12.4, 1.68, -11.5); st.yaw = 0.08; st.pitch = 0.02; st.focal_mm = 24.0; }
        },
        4 => match idx {
            // Gothic Crypt & Moonlit Cloister (Medieval Dark Fantasy Liminal)
            0 => { st.cam_pos = Vec3::new(0.0, 1.68, -7.4); st.yaw = 0.0; st.pitch = 0.08; st.focal_mm = 22.0; }
            1 => { st.cam_pos = Vec3::new(0.0, 1.68, 10.2); st.yaw = 0.0; st.pitch = 0.04; st.focal_mm = 22.0; }
            2 => { st.cam_pos = Vec3::new(-7.4, 4.32, -2.5); st.yaw = 0.85; st.pitch = -0.16; st.focal_mm = 22.0; }
            _ => { st.cam_pos = Vec3::new(-7.1, 1.68, -7.2); st.yaw = 0.14; st.pitch = 0.04; st.focal_mm = 24.0; }
        },
        _ => match idx {
            // Level 0: Brutalist Atrium & Courtyard (exact original bookmarks!)
            0 => { st.cam_pos = Vec3::new(0.0, 1.68, -5.75); st.yaw = 0.0; st.pitch = 0.08; st.focal_mm = 24.0; }
            1 => { st.cam_pos = Vec3::new(-6.05, 1.52, -0.05); st.yaw = -FRAC_PI_2; st.pitch = 0.04; st.focal_mm = 24.0; }
            2 => { st.cam_pos = Vec3::new(-1.2, 5.25, 3.65); st.yaw = 2.82; st.pitch = -0.22; st.focal_mm = 28.0; }
            _ => { st.cam_pos = Vec3::new(0.35, 5.28, 2.82); st.yaw = 0.14; st.pitch = -0.34; st.focal_mm = 20.0; }
        },
    }
    st.vel_y = 0.0;
    st.grounded = true;
    st.portal_cooldown = 0.4;
}

fn floor_height_at(level: u32, x: f32, z: f32, cur_foot_y: f32) -> f32 {
    match level {
        1 => 0.0, // Backrooms Level 0 flat endless office carpet!
        2 => {
            // Dreamcore Poolrooms: dry ceramic ledges (0.04..0.06), submerged pool steps, or knee-deep wading (-0.42)!
            if z >= 8.0 {
                if x.abs() >= 2.02 { 0.04 } else { -0.42 }
            } else if z <= -6.15 || x.abs() <= 0.95 || (x.abs() <= 1.88 && z.abs() <= 1.88) {
                0.05
            } else if z >= -6.2 && z <= -5.45 && x >= 1.75 && x <= 5.45 {
                -0.18
            } else if z > -5.45 && z <= -4.75 && x >= 1.75 && x <= 5.45 {
                -0.38
            } else {
                -0.42
            }
        }
        3 => {
            // Surreal Palazzo: Lower Cobalt Colonnade (-28.0) vs Upper Checkered Plaza + Terracotta Overlook Terrace!
            if cur_foot_y < -10.0 {
                return -28.0;
            }
            if x >= -9.6 && x <= 9.6 && z >= 8.65 && z <= 15.0 && cur_foot_y >= 2.2 {
                return 3.20;
            }
            if x >= 6.35 && x <= 8.85 && z >= 1.95 && z <= 8.85 {
                let t = ((z - 2.0) / 6.72).clamp(0.0, 1.0);
                let sy = t * 3.20;
                if (cur_foot_y - sy).abs() < 1.15 || cur_foot_y >= sy - 0.5 {
                    return sy;
                }
            }
            0.0
        }
        4 => {
            // Gothic Cloister & Endless Crypt: Wet flagstones (0.0) + South-West medieval stone stairs to lookout landing!
            if x >= -9.0 && x <= -6.15 && z >= -3.85 && z <= -1.15 && cur_foot_y >= 1.8 {
                return 2.64;
            }
            if x >= -9.0 && x <= -6.55 && z >= -8.65 && z <= -3.75 {
                let t = ((z + 8.60) / 4.80).clamp(0.0, 1.0);
                let sy = t * 2.64;
                if (cur_foot_y - sy).abs() < 1.15 || cur_foot_y >= sy - 0.5 {
                    return sy;
                }
            }
            0.0
        }
        _ => {
            // Level 0: Exact original Brutalist Atrium & Courtyard floor/stairs!
            if x < -16.0 { return 0.32; }
            if x >= 3.12 && x <= 5.25 && z >= -3.55 && z <= 2.65 {
                let t = ((z + 3.40) / 6.00).clamp(0.0, 1.0);
                let sy = t * 3.60;
                if (cur_foot_y - sy).abs() < 1.15 || cur_foot_y >= sy - 0.5 { return sy; }
            }
            if x >= -5.2 && x <= 5.2 && z >= 2.50 && z <= 6.5 && cur_foot_y >= 2.6 { return 3.60; }
            if x >= -5.2 && x <= -2.42 && z >= -5.6 && z <= 2.65 && cur_foot_y >= 2.6 { return 3.60; }
            0.0
        }
    }
}

// ============================================================================
// Exported C-ABI WASM Functions
// ============================================================================
#[no_mangle]
pub extern "C" fn wasm_alloc(size: usize) -> *mut u8 {
    unsafe { alloc(Layout::from_size_align_unchecked(size.max(1), 8)) }
}

#[no_mangle]
pub extern "C" fn wasm_dealloc(ptr: *mut u8, size: usize) {
    unsafe { dealloc(ptr, Layout::from_size_align_unchecked(size.max(1), 8)) }
}

#[no_mangle]
pub extern "C" fn engine_init() {
    unsafe { ENGINE = Some(build_scene_state(0)); }
}

#[no_mangle]
pub extern "C" fn load_level(level_id: u32) {
    let st = state_mut();
    let lvl = level_id.min(4);
    let (mb, lights, spheres) = build_level_geometry(lvl);
    let (bvh_nodes, triangles) = build_bvh(&mb.tris);
    st.current_level = lvl;
    st.bvh_nodes = bvh_nodes;
    st.triangles = triangles;
    st.uniforms.num_lights = lights.len() as u32;
    st.uniforms.num_spheres = spheres.len() as u32;
    st.lights = lights;
    st.spheres = spheres;
    st.colliders = mb.colliders;
    apply_bookmark_on(st, 0);
}

#[no_mangle] pub extern "C" fn current_level() -> u32 { state_ref().current_level }
#[no_mangle] pub extern "C" fn level_count() -> u32 { 5 }

#[no_mangle] pub extern "C" fn bvh_ptr() -> *const u8 { state_ref().bvh_nodes.as_ptr() as *const u8 }
#[no_mangle] pub extern "C" fn bvh_bytes() -> usize { state_ref().bvh_nodes.len() * std::mem::size_of::<BvhNode>() }
#[no_mangle] pub extern "C" fn bvh_count() -> u32 { state_ref().bvh_nodes.len() as u32 }

#[no_mangle] pub extern "C" fn tri_ptr() -> *const u8 { state_ref().triangles.as_ptr() as *const u8 }
#[no_mangle] pub extern "C" fn tri_bytes() -> usize { state_ref().triangles.len() * std::mem::size_of::<GpuTriangle>() }
#[no_mangle] pub extern "C" fn tri_count() -> u32 { state_ref().triangles.len() as u32 }

#[no_mangle] pub extern "C" fn mat_ptr() -> *const u8 { state_ref().materials.as_ptr() as *const u8 }
#[no_mangle] pub extern "C" fn mat_bytes() -> usize { state_ref().materials.len() * std::mem::size_of::<GpuMaterial>() }

#[no_mangle] pub extern "C" fn light_ptr() -> *const u8 { state_ref().lights.as_ptr() as *const u8 }
#[no_mangle] pub extern "C" fn light_bytes() -> usize { state_ref().lights.len() * std::mem::size_of::<GpuLight>() }

#[no_mangle] pub extern "C" fn sphere_ptr() -> *const u8 { state_ref().spheres.as_ptr() as *const u8 }
#[no_mangle] pub extern "C" fn sphere_bytes() -> usize { state_ref().spheres.len() * std::mem::size_of::<GpuSphere>() }

#[no_mangle]
pub extern "C" fn parse_cube_lut(ptr: *const u8, len: usize) -> u32 {
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    let text = std::str::from_utf8(bytes).unwrap_or("");
    let (dim, data) = parse_cube_to_f16(text);
    let st = state_mut();
    st.lut_dim = dim;
    st.lut_f16 = data;
    dim
}

#[no_mangle]
pub extern "C" fn parse_spi1d_lut(ptr: *const u8, len: usize) -> u32 {
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    let text = std::str::from_utf8(bytes).unwrap_or("");
    let (dim, data) = parse_spi1d_to_f16(text);
    let st = state_mut();
    st.lut_dim = dim;
    st.lut_f16 = data;
    dim
}

#[no_mangle] pub extern "C" fn lut_ptr() -> *const u8 { state_ref().lut_f16.as_ptr() as *const u8 }
#[no_mangle] pub extern "C" fn lut_bytes() -> usize { state_ref().lut_f16.len() * 2 }

#[no_mangle]
pub extern "C" fn apply_bookmark(idx: u32) {
    let st = state_mut();
    apply_bookmark_on(st, idx);
}

#[no_mangle]
pub extern "C" fn rotate_camera(dx: f32, dy: f32) {
    let st = state_mut();
    st.yaw += dx;
    st.pitch = (st.pitch - dy).clamp(-1.45, 1.45);
}

#[no_mangle]
pub extern "C" fn set_camera_lens(focal_mm: f32, fstop: f32, focus_dist: f32) {
    let st = state_mut();
    st.focal_mm = focal_mm;
    st.fstop = fstop;
    st.focus_dist = focus_dist;
}

#[no_mangle]
pub extern "C" fn set_player_modes(fly_mode: u32, crouch: u32) {
    let st = state_mut();
    st.fly_mode = fly_mode != 0;
    st.crouch = crouch != 0;
}

#[no_mangle]
pub extern "C" fn set_sun(elev_deg: f32, azim_deg: f32, angle_deg: f32, sun_strength: f32, sky_strength: f32) {
    let st = state_mut();
    st.sun_elev_deg = elev_deg;
    st.sun_azim_deg = azim_deg;
    st.sun_angle_deg = angle_deg;
    st.uniforms.sun_strength = sun_strength;
    st.uniforms.sky_strength = sky_strength;
}

#[no_mangle]
pub extern "C" fn set_cycles_sampling(adaptive_threshold: f32, filter_glossy: f32) {
    let st = state_mut();
    st.uniforms.adaptive_threshold = adaptive_threshold;
    st.uniforms.filter_glossy = filter_glossy;
}

/// Returns:
///   0 = did not move
///   1 = moved normally (reset progressive accumulation)
///   2 = crossed a Non-Euclidean Impossible Portal! (JS can show subtle toast)
#[no_mangle]
pub extern "C" fn step_player(dt: f32, move_fwd: f32, move_right: f32, move_up: f32, sprint: u32, jump: u32) -> u32 {
    let st = state_mut();
    if st.portal_cooldown > 0.0 {
        st.portal_cooldown = (st.portal_cooldown - dt).max(0.0);
    }

    let old = st.cam_pos;
    let speed = if sprint != 0 { 6.0 } else if st.crouch { 1.6 } else { 3.3 };
    let eye_h = if st.crouch { 1.05 } else { 1.68 };

    if st.fly_mode {
        let cp = st.pitch.cos();
        let fwd = Vec3::new(st.yaw.sin() * cp, st.pitch.sin(), st.yaw.cos() * cp).norm();
        let right = Vec3::Y.cross(fwd).norm();
        let delta = fwd.mul(move_fwd).add(right.mul(move_right)).add(Vec3::Y.mul(move_up)).mul(speed * dt);
        st.cam_pos = st.cam_pos.add(delta);
        return u32::from(st.cam_pos.sub(old).len_sq() > 1e-8);
    }

    let flat_fwd = Vec3::new(st.yaw.sin(), 0.0, st.yaw.cos()).norm();
    let flat_right = Vec3::Y.cross(flat_fwd).norm();
    let mut wish = flat_fwd.mul(move_fwd).add(flat_right.mul(move_right));
    let wl = wish.len();
    if wl > 1.0 { wish = wish.mul(1.0 / wl); }
    wish = wish.mul(speed * dt);

    let mut fy = st.cam_pos.y - eye_h;
    let rad = 0.32f32;
    let mut nx = st.cam_pos.x + wish.x;
    let mut nz = st.cam_pos.z + wish.z;

    let collides = |x: f32, z: f32, foot_y: f32, cols: &[ColliderBox]| -> bool {
        let pmin = Vec3::new(x - rad, foot_y + 0.25, z - rad);
        let pmax = Vec3::new(x + rad, foot_y + eye_h + 0.12, z + rad);
        for c in cols {
            if pmin.x < c.max.x && pmax.x > c.min.x
                && pmin.y < c.max.y && pmax.y > c.min.y
                && pmin.z < c.max.z && pmax.z > c.min.z
            {
                return true;
            }
        }
        false
    };

    if collides(nx, st.cam_pos.z, fy, &st.colliders) { nx = st.cam_pos.x; }
    if collides(nx, nz, fy, &st.colliders) { nz = st.cam_pos.z; }

    // Per-level world clamps
    match st.current_level {
        1 => {
            // Backrooms Level 0: seamless 16m x 16m infinite 2D maze wrapping!
            if nx >= 8.0 { nx -= 16.0; } else if nx < -8.0 { nx += 16.0; }
            if nz >= 8.0 { nz -= 16.0; } else if nz < -8.0 { nz += 16.0; }
        }
        2 => {
            nx = nx.clamp(-7.65, 7.65);
            nz = nz.clamp(-7.65, 39.2);
        }
        3 => {
            if fy < -10.0 {
                nx = nx.clamp(-10.4, 10.4);
                nz = nz.clamp(-12.9, 12.9);
            } else {
                nx = nx.clamp(-14.6, 14.6);
                nz = nz.clamp(-14.6, 14.6);
            }
        }
        4 => {
            nx = nx.clamp(-8.65, 8.65);
            nz = nz.clamp(-8.65, 40.2);
        }
        _ => {
            nx = nx.clamp(-19.8, 4.85);
            nz = nz.clamp(-6.15, 6.15);
        }
    }

    let tf = floor_height_at(st.current_level, nx, nz, fy);
    if jump != 0 && st.grounded { st.vel_y = 4.6; st.grounded = false; }
    if !st.grounded || fy > tf + 0.02 {
        st.vel_y -= 13.5 * dt;
        fy += st.vel_y * dt;
        if fy <= tf { fy = tf; st.vel_y = 0.0; st.grounded = true; }
    } else {
        fy += (tf - fy) * (18.0 * dt).min(1.0);
        st.grounded = true;
    }

    // --- NON-EUCLIDEAN IMPOSSIBLE SPACE SEAMLESS LOOPS & PORTALS ---
    let mut portal_event = 0u32;
    match st.current_level {
        2 => {
            // Dreamcore Poolrooms: walking forward past Bay 2 (z >= 26.0) wraps invisibly back 8.0m -> Infinite Tunnel!
            if nz >= 26.0 && wish.z > 0.0 {
                nz -= 8.0;
            }
        }
        3 => {
            // Surreal Palazzo Tardis Archway: walk through the freestanding limestone arch -> Bigger-on-the-Inside Cobalt Hall!
            if st.portal_cooldown <= 0.0 {
                if fy > -5.0 && nx.abs() < 1.15 && nz >= 2.25 && nz <= 2.98 {
                    nx = 0.0;
                    nz = -11.4;
                    fy = -28.0;
                    st.vel_y = 0.0;
                    st.grounded = true;
                    st.portal_cooldown = 0.75;
                    portal_event = 2;
                } else if fy < -10.0 && nx.abs() < 1.25 && (nz >= 12.1 || nz <= -12.3) {
                    nx = 0.0;
                    nz = if nz > 0.0 { 4.2 } else { 0.8 };
                    fy = 0.0;
                    st.vel_y = 0.0;
                    st.grounded = true;
                    st.portal_cooldown = 0.75;
                    portal_event = 2;
                }
            }
        }
        4 => {
            // Gothic Crypt: walking forward past Bay 2 (z >= 27.0) wraps seamlessly back 8.0m -> Endless Torchlit Crypt!
            if nz >= 27.0 && wish.z > 0.0 {
                nz -= 8.0;
            }
        }
        _ => {}
    }

    st.cam_pos = Vec3::new(nx, fy + eye_h, nz);
    if portal_event != 0 {
        return portal_event;
    }
    u32::from(st.cam_pos.sub(old).len_sq() > 1e-8)
}

#[no_mangle]
pub extern "C" fn prepare_uniforms(
    width: u32,
    height: u32,
    frame_index: u32,
    sample_count: u32,
    max_bounces: u32,
    samples_per_frame: u32,
    light_mask: u32,
    show_monoliths: u32,
) -> *const u8 {
    let st = state_mut();
    let cp = st.pitch.cos();
    let fwd = Vec3::new(st.yaw.sin() * cp, st.pitch.sin(), st.yaw.cos() * cp).norm();
    let right = Vec3::Y.cross(fwd).norm();
    let up = fwd.cross(right).norm();

    let aspect = width as f32 / (height.max(1) as f32);
    let half_w = 18.0 / st.focal_mm;
    let half_h = half_w / aspect.max(0.1);
    let ap_r = if st.fstop > 0.05 { (st.focal_mm * 0.001) / (2.0 * st.fstop) } else { 0.0 };

    let el = st.sun_elev_deg.to_radians();
    let az = st.sun_azim_deg.to_radians();
    let sun_dir = Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).norm();
    let sun_k = 3600.0 + el.sin().clamp(0.0, 1.0).powf(0.45) * 2300.0;

    st.uniforms.cam_pos = st.cam_pos.to_arr();
    st.uniforms.frame_index = frame_index;
    st.uniforms.cam_fwd = fwd.to_arr();
    st.uniforms.sample_count = sample_count;
    st.uniforms.cam_right = right.to_arr();
    st.uniforms.width = width;
    st.uniforms.cam_up = up.to_arr();
    st.uniforms.height = height;
    st.uniforms.sensor_half_w = half_w;
    st.uniforms.sensor_half_h = half_h;
    st.uniforms.aperture_radius = ap_r;
    st.uniforms.focus_dist = st.focus_dist;
    st.uniforms.sun_dir = sun_dir.to_arr();
    st.uniforms.sun_cos_half_angle = (st.sun_angle_deg.to_radians() * 0.5).cos();
    st.uniforms.sun_color = blackbody_rgb(sun_k);
    st.uniforms.max_bounces = max_bounces;
    st.uniforms.samples_per_frame = samples_per_frame;
    st.uniforms.light_mask = light_mask;
    st.uniforms.show_monoliths = show_monoliths;

    (&st.uniforms as *const PathTraceUniforms) as *const u8
}

#[no_mangle]
pub extern "C" fn uniforms_bytes() -> usize {
    std::mem::size_of::<PathTraceUniforms>()
}
