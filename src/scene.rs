//! Minimalist Brutalist Concrete Architectural World + 1:1 Blender Cycles Materials & Lights.
//!
//! Combines both architectural references (100% furniture-free):
//!   - Chamber 1 (X: -5.2..+5.2, Z: -6.5..+6.5): Double-height board-formed concrete atrium
//!     with dramatic right-side overhead skylight shaft, walkable 20-step concrete staircase,
//!     black steel vertical-picket railings, 2nd-floor mezzanine bridge, cantilevered left
//!     balcony, and deep concrete ceiling beams with recessed linear LED Area Lights.
//!   - Chamber 2 (X: -16.0..-5.2, Z: -4.2..+4.2): Connected Tadao Ando gridded concrete
//!     courtyard gallery with recessed tie-rod panel walls, diagonal cantilevered upper soffit,
//!     floating minimalist right concrete ledge, suspended warm 3000K linear light bar, and
//!     wide sunlit exterior concrete courtyard light-well.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::bvh::GpuTriangle;

/// Material procedural type IDs matching `shaders/pathtrace.wgsl`
pub const PROC_NONE: u32 = 0;
pub const PROC_CONCRETE_WALL_ATRIUM: u32 = 1; // Board-formed cast concrete w/ vertical seams + tie holes
pub const PROC_CONCRETE_WALL_ANDO: u32 = 2;   // Tadao Ando crisp 1.5x0.85m panel grid + 6 tie-rod holes
pub const PROC_CONCRETE_FLOOR: u32 = 3;       // Large 2.6m architectural poured concrete slabs + subtle sheen
pub const PROC_CONCRETE_STAIRS: u32 = 4;      // Fine monolithic architectural concrete for steps & beams
pub const PROC_BRUSHED_METAL: u32 = 5;        // Subtle micro-brushed architectural steel/bronze

/// 1:1 Blender 5.3.1 Principled BSDF v2 Material Parameters (64-byte aligned for WGSL storage buffer)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuMaterial {
    pub base_color: [f32; 3],
    pub roughness: f32,

    pub metallic: f32,
    pub ior: f32,
    pub specular_ior_level: f32,
    pub transmission_weight: f32,

    pub dispersion_scale: f32,
    pub abbe_number: f32,
    pub coat_weight: f32,
    pub coat_roughness: f32,

    pub coat_ior: f32,
    pub thin_film_thickness: f32, // nm (0 = disabled)
    pub thin_film_ior: f32,
    pub sheen_weight: f32,

    pub emission_color: [f32; 3],
    pub emission_strength: f32,

    pub specular_tint: [f32; 3],
    pub proc_type: u32,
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
            proc_type: PROC_NONE,
        }
    }
}

/// 1:1 Blender Cycles Light Source Types
pub const LIGHT_AREA_RECT: u32 = 0; // Rectangle Area Light with Cycles `spread` beam angle
pub const LIGHT_POINT: u32 = 1;     // Point Light with physical radius (soft sphere shadow)
pub const LIGHT_SPOT: u32 = 2;      // Spot Light with `spot_size` cone & `spot_blend` edge falloff

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuLight {
    pub position: [f32; 3],
    pub light_type: u32,

    pub u_axis: [f32; 3], // Half-extent vector U for AreaRect, or direction for Spot
    pub area_or_radius: f32,

    pub v_axis: [f32; 3], // Half-extent vector V for AreaRect
    pub spread_cos: f32,  // cos(spread/2) for AreaRect, or cos(spot_size/2) for Spot

    pub normal: [f32; 3], // Emission normal for AreaRect / Spot direction
    pub spot_blend: f32,  // Cycles Spot Blend [0..1]

    pub color: [f32; 3],
    pub power: f32, // Radiance / Watts

    pub group_mask: u32, // Bitmask: 1=SkylightPortal, 2=CeilingLEDs, 4=CoveBar, 8=GallerySpots
    pub pad: [u32; 3],
}

/// Analytical showcase sphere for mathematically exact optical demonstration (toggleable with [V])
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuSphere {
    pub center: [f32; 3],
    pub radius: f32,
    pub mat_id: u32,
    pub flags: u32, // bit 0: toggleable via [V]
    pub pad: [u32; 2],
}

/// Axis-aligned solid obstacle box for smooth FPS collision
#[derive(Copy, Clone, Debug)]
pub struct ColliderBox {
    pub min: Vec3,
    pub max: Vec3,
}

pub struct SceneData {
    pub triangles: Vec<GpuTriangle>,
    pub materials: Vec<GpuMaterial>,
    pub lights: Vec<GpuLight>,
    pub spheres: Vec<GpuSphere>,
    pub colliders: Vec<ColliderBox>,
}

// Material IDs
pub const MAT_CONCRETE_ATRIUM: u32 = 0;
pub const MAT_CONCRETE_ANDO: u32 = 1;
pub const MAT_CONCRETE_FLOOR: u32 = 2;
pub const MAT_CONCRETE_STAIRS: u32 = 3;
pub const MAT_DARK_STEEL: u32 = 4;
pub const MAT_LED_COOL: u32 = 5;
pub const MAT_LED_WARM: u32 = 6;
pub const MAT_CONCRETE_EXTERIOR: u32 = 7;
pub const MAT_GLASS_DISPERSIVE: u32 = 8;
pub const MAT_GLASS_THINFILM: u32 = 9;
pub const MAT_CHROME_MIRROR: u32 = 10;
pub const MAT_BRUSHED_BRONZE: u32 = 11;
pub const MAT_MATTE_PLASTER: u32 = 12;
pub const MAT_COURTYARD_FLOOR: u32 = 13;
pub const MAT_DARK_CEILING: u32 = 14;

/// Exact Planckian blackbody approximation (1:1 spirit of Blender's Blackbody node)
pub fn blackbody_rgb(kelvin: f32) -> [f32; 3] {
    let t = (kelvin.clamp(1000.0, 12000.0)) / 100.0;
    let r = if t <= 66.0 {
        1.0
    } else {
        (329.698727446 * (t - 60.0).powf(-0.1332047592) / 255.0).clamp(0.0, 1.0)
    };
    let g = if t <= 66.0 {
        ((99.4708025861 * t.ln() - 161.1195681661) / 255.0).clamp(0.0, 1.0)
    } else {
        (288.1221695283 * (t - 60.0).powf(-0.0755148492) / 255.0).clamp(0.0, 1.0)
    };
    let b = if t >= 66.0 {
        1.0
    } else if t <= 19.0 {
        0.0
    } else {
        ((138.5177312231 * (t - 10.0).ln() - 305.0447927307) / 255.0).clamp(0.0, 1.0)
    };
    // Convert sRGB approximation to linear Rec.709
    [r.powf(2.2), g.powf(2.2), b.powf(2.2)]
}

struct MeshBuilder {
    tris: Vec<GpuTriangle>,
    colliders: Vec<ColliderBox>,
}

impl MeshBuilder {
    fn new() -> Self {
        Self {
            tris: Vec::with_capacity(8192),
            colliders: Vec::with_capacity(256),
        }
    }

    fn push_tri(&mut self, v0: Vec3, v1: Vec3, v2: Vec3, mat_id: u32) {
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let n = e1.cross(e2).normalize_or_zero();
        if n.length_squared() < 1e-8 {
            return;
        }
        self.tris.push(GpuTriangle {
            v0: v0.to_array(),
            mat_id,
            e1: e1.to_array(),
            pad0: 0,
            e2: e2.to_array(),
            pad1: 0,
            n0: n.to_array(),
            u0: 0.0,
            n1: n.to_array(),
            v0_uv: 0.0,
            n2: n.to_array(),
            u1: 1.0,
            uv_rest: [0.0, 1.0, 1.0, 0.0],
        });
    }

    fn push_quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, mat_id: u32) {
        self.push_tri(a, b, c, mat_id);
        self.push_tri(a, c, d, mat_id);
    }

    /// Add an axis-aligned solid box [min, max] with outward normals and optional collision box
    fn add_box(&mut self, min: Vec3, max: Vec3, mat_id: u32, solid_collider: bool) {
        let x0 = min.x;
        let y0 = min.y;
        let z0 = min.z;
        let x1 = max.x;
        let y1 = max.y;
        let z1 = max.z;

        // +Y top
        self.push_quad(
            Vec3::new(x0, y1, z1),
            Vec3::new(x1, y1, z1),
            Vec3::new(x1, y1, z0),
            Vec3::new(x0, y1, z0),
            mat_id,
        );
        // -Y bottom
        self.push_quad(
            Vec3::new(x0, y0, z0),
            Vec3::new(x1, y0, z0),
            Vec3::new(x1, y0, z1),
            Vec3::new(x0, y0, z1),
            mat_id,
        );
        // +X right
        self.push_quad(
            Vec3::new(x1, y0, z1),
            Vec3::new(x1, y0, z0),
            Vec3::new(x1, y1, z0),
            Vec3::new(x1, y1, z1),
            mat_id,
        );
        // -X left
        self.push_quad(
            Vec3::new(x0, y0, z0),
            Vec3::new(x0, y0, z1),
            Vec3::new(x0, y1, z1),
            Vec3::new(x0, y1, z0),
            mat_id,
        );
        // +Z front
        self.push_quad(
            Vec3::new(x0, y0, z1),
            Vec3::new(x1, y0, z1),
            Vec3::new(x1, y1, z1),
            Vec3::new(x0, y1, z1),
            mat_id,
        );
        // -Z back
        self.push_quad(
            Vec3::new(x1, y0, z0),
            Vec3::new(x0, y0, z0),
            Vec3::new(x0, y1, z0),
            Vec3::new(x1, y1, z0),
            mat_id,
        );

        if solid_collider {
            self.colliders.push(ColliderBox { min, max });
        }
    }

    /// Add a 3D prism/wedge extruded along Y (used for Ref 2's diagonal cantilevered concrete soffit)
    fn add_extruded_poly_y(&mut self, pts_xz: &[(f32, f32)], y0: f32, y1: f32, mat_id: u32) {
        let n = pts_xz.len();
        assert!(n >= 3);
        // Top & bottom fans (assuming CCW in XZ looking from +Y, i.e., x right, z down -> adjust winding)
        for i in 1..(n - 1) {
            let p0 = Vec3::new(pts_xz[0].0, y1, pts_xz[0].1);
            let p1 = Vec3::new(pts_xz[i].0, y1, pts_xz[i].1);
            let p2 = Vec3::new(pts_xz[i + 1].0, y1, pts_xz[i + 1].1);
            self.push_tri(p0, p2, p1, mat_id);

            let b0 = Vec3::new(pts_xz[0].0, y0, pts_xz[0].1);
            let b1 = Vec3::new(pts_xz[i].0, y0, pts_xz[i].1);
            let b2 = Vec3::new(pts_xz[i + 1].0, y0, pts_xz[i + 1].1);
            self.push_tri(b0, b1, b2, mat_id);
        }
        // Side quads
        for i in 0..n {
            let j = (i + 1) % n;
            let a0 = Vec3::new(pts_xz[i].0, y0, pts_xz[i].1);
            let b0 = Vec3::new(pts_xz[j].0, y0, pts_xz[j].1);
            let b1 = Vec3::new(pts_xz[j].0, y1, pts_xz[j].1);
            let a1 = Vec3::new(pts_xz[i].0, y1, pts_xz[i].1);
            self.push_quad(a0, b0, b1, a1, mat_id);
        }
    }

    /// Add a crisp triangular optical prism (for dispersive crystal refraction showcase!)
    fn add_crystal_prism(&mut self, center: Vec3, radius: f32, height: f32, mat_id: u32) {
        let mut pts = Vec::with_capacity(3);
        for i in 0..3 {
            let ang = (i as f32) * std::f32::consts::TAU / 3.0 + 0.35;
            pts.push((center.x + radius * ang.cos(), center.z + radius * ang.sin()));
        }
        self.add_extruded_poly_y(&pts, center.y, center.y + height, mat_id);
    }

    /// Add an angled railing handrail segment between two 3D points with square cross-section
    fn add_beam_segment(&mut self, p0: Vec3, p1: Vec3, half_w: f32, half_h: f32, mat_id: u32) {
        let dir = (p1 - p0).normalize_or_zero();
        let up = Vec3::Y;
        let side = dir.cross(up).normalize_or_zero();
        let true_up = side.cross(dir).normalize_or_zero();

        let s = side * half_w;
        let u = true_up * half_h;

        let a0 = p0 - s - u;
        let b0 = p0 + s - u;
        let c0 = p0 + s + u;
        let d0 = p0 - s + u;

        let a1 = p1 - s - u;
        let b1 = p1 + s - u;
        let c1 = p1 + s + u;
        let d1 = p1 - s + u;

        self.push_quad(d0, c0, c1, d1, mat_id); // top
        self.push_quad(a0, a1, b1, b0, mat_id); // bottom
        self.push_quad(b0, b1, c1, c0, mat_id); // right
        self.push_quad(a0, d0, d1, a1, mat_id); // left
        self.push_quad(a0, b0, c0, d0, mat_id); // start cap
        self.push_quad(a1, d1, c1, b1, mat_id); // end cap
    }
}

pub fn build_architectural_scene() -> SceneData {
    let mut materials = vec![GpuMaterial::default(); 15];

    // 0: Board-formed architectural concrete (Atrium walls — Ref 1)
    materials[MAT_CONCRETE_ATRIUM as usize] = GpuMaterial {
        base_color: [0.34, 0.34, 0.33],
        roughness: 0.72,
        ior: 1.48,
        specular_ior_level: 0.38,
        proc_type: PROC_CONCRETE_WALL_ATRIUM,
        ..Default::default()
    };

    // 1: Tadao Ando smooth cast concrete panels w/ recessed tie-rod holes (Gallery walls — Ref 2)
    materials[MAT_CONCRETE_ANDO as usize] = GpuMaterial {
        base_color: [0.38, 0.37, 0.35],
        roughness: 0.58,
        ior: 1.48,
        specular_ior_level: 0.42,
        proc_type: PROC_CONCRETE_WALL_ANDO,
        ..Default::default()
    };

    // 2: Honed architectural concrete slab floor (subtle glossy-matte reflection catching skylight!)
    materials[MAT_CONCRETE_FLOOR as usize] = GpuMaterial {
        base_color: [0.27, 0.27, 0.265],
        roughness: 0.28,
        ior: 1.50,
        specular_ior_level: 0.52,
        coat_weight: 0.14,
        coat_roughness: 0.22,
        coat_ior: 1.48,
        proc_type: PROC_CONCRETE_FLOOR,
        ..Default::default()
    };

    // 3: Monolithic poured concrete (stairs, beams, slabs, cantilevered ledge)
    materials[MAT_CONCRETE_STAIRS as usize] = GpuMaterial {
        base_color: [0.31, 0.31, 0.305],
        roughness: 0.62,
        ior: 1.48,
        specular_ior_level: 0.40,
        proc_type: PROC_CONCRETE_STAIRS,
        ..Default::default()
    };

    // 4: Matte architectural blackened steel (railings, window mullions, linear pendant housing)
    materials[MAT_DARK_STEEL as usize] = GpuMaterial {
        base_color: [0.045, 0.047, 0.052],
        roughness: 0.32,
        metallic: 0.90,
        specular_tint: [0.65, 0.68, 0.72],
        proc_type: PROC_BRUSHED_METAL,
        ..Default::default()
    };

    // 5: Cool architectural linear LED strip (5800K crisp daylight white — Atrium ceiling coffers)
    materials[MAT_LED_COOL as usize] = GpuMaterial {
        base_color: [0.95, 0.97, 1.0],
        roughness: 0.2,
        emission_color: blackbody_rgb(5600.0),
        emission_strength: 18.0,
        ..Default::default()
    };

    // 6: Warm architectural linear pendant diffuser (3100K tungsten-warm — Courtyard Gallery)
    materials[MAT_LED_WARM as usize] = GpuMaterial {
        base_color: [1.0, 0.92, 0.82],
        roughness: 0.2,
        emission_color: blackbody_rgb(3100.0),
        emission_strength: 14.0,
        ..Default::default()
    };

    // 7: Sunlit pale exterior concrete (Courtyard parapet & skylight shaft walls for bright bounce!)
    materials[MAT_CONCRETE_EXTERIOR as usize] = GpuMaterial {
        base_color: [0.56, 0.55, 0.53],
        roughness: 0.74,
        ior: 1.46,
        specular_ior_level: 0.35,
        proc_type: PROC_CONCRETE_WALL_ANDO,
        ..Default::default()
    };

    // 8: 1:1 Blender 5.3 Dispersive Crystal Glass (Cauchy spectral dispersion Abbe = 2.6!)
    materials[MAT_GLASS_DISPERSIVE as usize] = GpuMaterial {
        base_color: [0.99, 0.995, 1.0],
        roughness: 0.008,
        ior: 1.58,
        specular_ior_level: 0.55,
        transmission_weight: 1.0,
        dispersion_scale: 1.0,
        abbe_number: 2.6,
        coat_weight: 0.18,
        coat_roughness: 0.005,
        coat_ior: 1.54,
        ..Default::default()
    };

    // 9: 1:1 Blender 5.3 Thin-Film Dichroic Optical Glass (Airy thin-film interference!)
    materials[MAT_GLASS_THINFILM as usize] = GpuMaterial {
        base_color: [0.96, 0.98, 1.0],
        roughness: 0.015,
        ior: 1.52,
        transmission_weight: 0.92,
        thin_film_thickness: 520.0, // nm
        thin_film_ior: 1.38,
        ..Default::default()
    };

    // 10: Mirror Chrome Conductor (F82-tint Metallic = 1.0)
    materials[MAT_CHROME_MIRROR as usize] = GpuMaterial {
        base_color: [0.92, 0.93, 0.95],
        roughness: 0.025,
        metallic: 1.0,
        specular_tint: [0.96, 0.97, 1.0],
        ..Default::default()
    };

    // 11: Brushed Architectural Bronze (Metallic = 1.0, warm F82 tint + Clearcoat)
    materials[MAT_BRUSHED_BRONZE as usize] = GpuMaterial {
        base_color: [0.68, 0.48, 0.30],
        roughness: 0.22,
        metallic: 1.0,
        specular_tint: [0.95, 0.80, 0.62],
        coat_weight: 0.25,
        coat_roughness: 0.06,
        coat_ior: 1.5,
        proc_type: PROC_BRUSHED_METAL,
        ..Default::default()
    };

    // 12: Pure Matte Architectural Plaster (Oren-Nayar / Lambert diffuse GI bounce test)
    materials[MAT_MATTE_PLASTER as usize] = GpuMaterial {
        base_color: [0.84, 0.83, 0.80],
        roughness: 0.88,
        specular_ior_level: 0.20,
        ..Default::default()
    };

    // 13: Exterior sunlit pale courtyard concrete floor
    materials[MAT_COURTYARD_FLOOR as usize] = GpuMaterial {
        base_color: [0.62, 0.61, 0.58],
        roughness: 0.55,
        ior: 1.48,
        specular_ior_level: 0.38,
        proc_type: PROC_CONCRETE_FLOOR,
        ..Default::default()
    };

    // 14: Deep matte architectural charcoal soffit/ceiling (Ref 2 upper dark ceiling plane)
    materials[MAT_DARK_CEILING as usize] = GpuMaterial {
        base_color: [0.08, 0.085, 0.092],
        roughness: 0.78,
        ior: 1.45,
        specular_ior_level: 0.25,
        ..Default::default()
    };

    let mut mb = MeshBuilder::new();
    let mut lights = Vec::new();

    // =========================================================================
    // CHAMBER 1: DOUBLE-HEIGHT BRUTALIST CONCRETE ATRIUM (Reference Image 1)
    // X: -5.2 .. +5.2   |   Z: -6.5 .. +6.5   |   Y: 0.0 .. 7.4 (skylight to 10.2)
    // =========================================================================

    // Ground Floor Slab (covers Chamber 1 + Chamber 2 seamlessly!)
    mb.add_box(Vec3::new(-16.4, -0.35, -7.0), Vec3::new(5.6, 0.0, 7.0), MAT_CONCRETE_FLOOR, false);

    // Right Wall (X = +5.2..+5.6) — monumental sunlit cast concrete wall
    mb.add_box(Vec3::new(5.2, 0.0, -6.8), Vec3::new(5.65, 10.4, 6.8), MAT_CONCRETE_ATRIUM, true);

    // Rear Wall (Z = +6.5..+6.95) — monolithic double-height concrete backdrop
    mb.add_box(Vec3::new(-5.6, 0.0, 6.5), Vec3::new(5.65, 10.4, 6.95), MAT_CONCRETE_ATRIUM, true);

    // Front Entry Wall behind camera (Z = -6.95..-6.5) so internal GI bounces realistically!
    mb.add_box(Vec3::new(-5.6, 0.0, -6.95), Vec3::new(5.65, 7.8, -6.5), MAT_CONCRETE_ATRIUM, true);

    // Left Wall of Atrium (X = -5.6..-5.2) with monumental open portal into Chamber 2!
    // Portal opening: Z in [-0.8, +2.0], Y in [0.0, 3.25]
    mb.add_box(Vec3::new(-5.6, 0.0, -6.8), Vec3::new(-5.2, 7.8, -0.8), MAT_CONCRETE_ATRIUM, true);
    mb.add_box(Vec3::new(-5.6, 0.0, 2.0), Vec3::new(-5.2, 7.8, 6.8), MAT_CONCRETE_ATRIUM, true);
    mb.add_box(Vec3::new(-5.6, 3.25, -0.8), Vec3::new(-5.2, 7.8, 2.0), MAT_CONCRETE_ATRIUM, true);

    // Left Foreground Framing Pier (matches Ref 1's strong left concrete frame!)
    mb.add_box(Vec3::new(-5.2, 0.0, -6.5), Vec3::new(-4.55, 7.4, -5.6), MAT_CONCRETE_STAIRS, true);
    // Overhead front lintel beam framing top of Ref 1 view
    mb.add_box(Vec3::new(-5.2, 6.35, -6.5), Vec3::new(5.2, 7.45, -5.3), MAT_CONCRETE_STAIRS, false);

    // Left Structural Concrete Column supporting 2nd-floor balcony (matches Ref 1!)
    mb.add_box(Vec3::new(-3.25, 0.0, -1.65), Vec3::new(-2.45, 3.60, -0.75), MAT_CONCRETE_ATRIUM, true);
    // Secondary rear-left pier under mezzanine
    mb.add_box(Vec3::new(-3.25, 0.0, 2.55), Vec3::new(-2.45, 3.60, 3.30), MAT_CONCRETE_ATRIUM, true);

    // --- 2ND FLOOR MEZZANINE BRIDGE & LEFT OVERLOOKING BALCONY (Y = 3.60) ---
    // Rear Mezzanine Bridge slab (Z: 2.55 .. 6.5, X: -5.2 .. +5.2)
    mb.add_box(Vec3::new(-5.2, 3.22, 2.55), Vec3::new(5.2, 3.60, 6.5), MAT_CONCRETE_STAIRS, false);
    // Left Cantilevered Balcony Gallery (X: -5.2 .. -2.45, Z: -5.6 .. 2.55)
    mb.add_box(Vec3::new(-5.2, 3.22, -5.6), Vec3::new(-2.45, 3.60, 2.55), MAT_CONCRETE_STAIRS, false);
    // Left Upper Balcony Solid Concrete Parapet Wall on front half (matches Ref 1's thick concrete drop-beam!)
    mb.add_box(Vec3::new(-2.72, 3.60, -5.6), Vec3::new(-2.45, 4.72, -1.1), MAT_CONCRETE_ATRIUM, true);

    // Upper-left architectural window recess with sleek black steel mullions (Ref 1 upper-left detail!)
    mb.add_box(Vec3::new(-5.25, 4.35, -3.6), Vec3::new(-5.08, 6.75, -1.5), MAT_DARK_STEEL, false);
    for i in 0..4 {
        let z = -3.55 + (i as f32) * 0.66;
        mb.add_box(Vec3::new(-5.12, 4.35, z), Vec3::new(-5.02, 6.75, z + 0.045), MAT_DARK_STEEL, false);
    }
    for j in 0..3 {
        let y = 4.4 + (j as f32) * 0.78;
        mb.add_box(Vec3::new(-5.12, y, -3.6), Vec3::new(-5.02, y + 0.045, -1.5), MAT_DARK_STEEL, false);
    }
    // Soft luminous window skylight backing pane behind the upper-left mullions
    mb.add_box(Vec3::new(-5.19, 4.42, -3.52), Vec3::new(-5.15, 6.68, -1.58), MAT_LED_COOL, false);

    // --- MONOLITHIC CONCRETE STAIRCASE (20 walkable steps along right wall, X: 3.20..5.20) ---
    let stair_steps = 20usize;
    let stair_z_start = -3.40f32;
    let stair_z_end = 2.60f32;
    let stair_dz = (stair_z_end - stair_z_start) / stair_steps as f32; // 0.30m tread
    let stair_dy = 3.60f32 / stair_steps as f32; // 0.18m rise

    for i in 0..stair_steps {
        let z0 = stair_z_start + i as f32 * stair_dz;
        let z1 = z0 + stair_dz + 0.02; // slight overlap so no light leaks!
        let y1 = (i + 1) as f32 * stair_dy;
        // Solid stepped monolith down to slanted soffit underside
        let y0 = ((i as f32 - 2.0).max(0.0)) * stair_dy;
        mb.add_box(Vec3::new(3.20, y0, z0), Vec3::new(5.20, y1, z1), MAT_CONCRETE_STAIRS, false);
    }
    // Crisp dark concrete underside stringer backing for clean shadow under stairs
    mb.add_box(Vec3::new(3.20, 0.0, 1.95), Vec3::new(5.20, 3.22, 2.62), MAT_CONCRETE_STAIRS, false);

    // --- SLEEK MINIMALIST BLACK STEEL RAILINGS (Ref 1 vertical picket balustrades!) ---
    let rail_h = 1.02f32;
    // 1. Staircase sloped handrail + bottom rail + vertical steel balusters
    let st_p0 = Vec3::new(3.24, stair_dy + rail_h, stair_z_start + 0.15);
    let st_p1 = Vec3::new(3.24, 3.60 + rail_h, stair_z_end);
    mb.add_beam_segment(st_p0, st_p1, 0.022, 0.022, MAT_DARK_STEEL);
    mb.add_beam_segment(
        Vec3::new(3.24, stair_dy + 0.08, stair_z_start + 0.15),
        Vec3::new(3.24, 3.68, stair_z_end),
        0.016,
        0.016,
        MAT_DARK_STEEL,
    );
    for i in 0..34 {
        let t = i as f32 / 33.0;
        let z = stair_z_start + 0.15 + t * (stair_z_end - stair_z_start - 0.15);
        let y_base = (stair_dy + t * (3.60 - stair_dy)).max(0.18);
        mb.add_box(
            Vec3::new(3.228, y_base, z - 0.010),
            Vec3::new(3.252, y_base + rail_h, z + 0.010),
            MAT_DARK_STEEL,
            false,
        );
    }

    // 2. Rear Mezzanine Bridge Railing (Z = 2.60, X: -2.48 .. +3.24)
    mb.add_box(Vec3::new(-2.48, 3.60 + rail_h - 0.03, 2.57), Vec3::new(3.26, 3.60 + rail_h + 0.015, 2.62), MAT_DARK_STEEL, false);
    mb.add_box(Vec3::new(-2.48, 3.63, 2.58), Vec3::new(3.26, 3.66, 2.61), MAT_DARK_STEEL, false);
    let bridge_posts = 36;
    for i in 0..=bridge_posts {
        let x = -2.46 + (i as f32 / bridge_posts as f32) * (3.24 - (-2.46));
        mb.add_box(
            Vec3::new(x - 0.010, 3.60, 2.585),
            Vec3::new(x + 0.010, 3.60 + rail_h, 2.605),
            MAT_DARK_STEEL,
            false,
        );
    }
    // Invisible railing collider on 2nd floor so player doesn't accidentally fall off the bridge
    mb.colliders.push(ColliderBox {
        min: Vec3::new(-2.50, 3.60, 2.48),
        max: Vec3::new(3.15, 4.80, 2.68),
    });

    // 3. Left Mezzanine Balcony Railing (X = -2.48, Z: -1.10 .. +2.60)
    mb.add_box(Vec3::new(-2.51, 3.60 + rail_h - 0.03, -1.10), Vec3::new(-2.46, 3.60 + rail_h + 0.015, 2.62), MAT_DARK_STEEL, false);
    mb.add_box(Vec3::new(-2.50, 3.63, -1.10), Vec3::new(-2.47, 3.66, 2.62), MAT_DARK_STEEL, false);
    let side_posts = 24;
    for i in 0..=side_posts {
        let z = -1.08 + (i as f32 / side_posts as f32) * (2.58 - (-1.08));
        mb.add_box(
            Vec3::new(-2.495, 3.60, z - 0.010),
            Vec3::new(-2.475, 3.60 + rail_h, z + 0.010),
            MAT_DARK_STEEL,
            false,
        );
    }
    mb.colliders.push(ColliderBox {
        min: Vec3::new(-2.58, 3.60, -5.6),
        max: Vec3::new(-2.38, 4.80, 2.62),
    });

    // --- ATRIUM CEILING, STRUCTURAL COFFER BEAMS & RIGHT SKYLIGHT LIGHT-WELL SHAFT ---
    // Main ceiling slab covering LEFT & CENTER (X: -5.6 .. +2.45), leaving X: +2.45..+5.20 OPEN TO SKY!
    mb.add_box(Vec3::new(-5.6, 7.40, -6.8), Vec3::new(2.45, 7.85, 6.8), MAT_CONCRETE_ATRIUM, false);
    // Skylight shaft divider wall rising from ceiling edge up to Y = 10.2 (casts crisp architectural light-well!)
    mb.add_box(Vec3::new(2.25, 7.40, -5.6), Vec3::new(2.55, 10.3, 6.8), MAT_CONCRETE_EXTERIOR, false);
    // Skylight front cap closing off behind camera
    mb.add_box(Vec3::new(2.45, 7.40, -6.8), Vec3::new(5.65, 10.3, -5.2), MAT_CONCRETE_EXTERIOR, false);
    // Skylight rear cap
    mb.add_box(Vec3::new(2.45, 7.40, 5.8), Vec3::new(5.65, 10.3, 6.8), MAT_CONCRETE_EXTERIOR, false);

    // 4 Deep Cast-Concrete Structural Ceiling Beams spanning X: -5.2 .. +2.45 (Ref 1 signature ceiling!)
    let beam_zs = [-3.6, -1.2, 1.2, 3.6];
    for &bz in &beam_zs {
        mb.add_box(Vec3::new(-5.2, 6.72, bz - 0.24), Vec3::new(2.45, 7.40, bz + 0.24), MAT_CONCRETE_STAIRS, false);
    }

    // 2 Recessed Architectural Linear LED Strips in the ceiling coffers (Ref 1 ceiling strip lights!)
    // Emissive geometry + matching exact MIS Area Lights right beneath!
    let led_positions = [(-0.2, 7.36, 0.0), (0.3, 7.36, 2.4)];
    for &(lx, ly, lz) in &led_positions {
        mb.add_box(
            Vec3::new(lx - 1.05, ly, lz - 0.07),
            Vec3::new(lx + 1.05, ly + 0.04, lz + 0.07),
            MAT_LED_COOL,
            false,
        );
        lights.push(GpuLight {
            position: [lx, ly - 0.02, lz],
            light_type: LIGHT_AREA_RECT,
            u_axis: [1.05, 0.0, 0.0],
            area_or_radius: 2.10 * 0.14,
            v_axis: [0.0, 0.0, 0.07],
            spread_cos: (120.0_f32.to_radians() * 0.5).cos(), // Cycles Area Spread 120°
            normal: [0.0, -1.0, 0.0],
            spot_blend: 0.0,
            color: blackbody_rgb(5600.0),
            power: 26.0,
            group_mask: 2, // Group 2: Ceiling LEDs
            pad: [0; 3],
        });
    }

    // Sky-Portal Area Light inside the right Skylight Shaft (dramatic daylight waterfall down right concrete wall!)
    // Acts like a Cycles Skylight Portal + soft bounce fill for ultra-fast noise-free convergence!
    lights.push(GpuLight {
        position: [3.85, 8.9, 0.2],
        light_type: LIGHT_AREA_RECT,
        u_axis: [1.25, 0.0, 0.0],
        area_or_radius: 2.50 * 9.6,
        v_axis: [0.0, 0.0, 4.8],
        spread_cos: (105.0_f32.to_radians() * 0.5).cos(),
        normal: [0.0, -1.0, 0.0],
        spot_blend: 0.0,
        color: [0.88, 0.94, 1.0], // Crisp natural overcast/sky daylight
        power: 16.5,
        group_mask: 1, // Group 1: Sky/Sun Portal
        pad: [0; 3],
    });

    // =========================================================================
    // CHAMBER 2: TADAO ANDO COURTYARD LIGHT-WELL GALLERY (Reference Image 2)
    // X: -16.0 .. -5.2   |   Z: -4.2 .. +4.2   |   Y: 0.0 .. 5.8
    // =========================================================================

    // North/Right Wall of Gallery (Z = +4.2..+4.65) — iconic gridded Tadao Ando panel concrete!
    mb.add_box(Vec3::new(-16.4, 0.0, 4.2), Vec3::new(-5.2, 6.2, 4.65), MAT_CONCRETE_ANDO, true);

    // South/Left Wall of Gallery (Z = -4.65..-4.2) — gridded Tadao Ando concrete!
    mb.add_box(Vec3::new(-16.4, 0.0, -4.65), Vec3::new(-5.2, 6.2, -4.2), MAT_CONCRETE_ANDO, true);

    // Gallery Ceiling: deep matte dark architectural soffit at Y = 5.8 (Ref 2 upper dark ceiling!)
    mb.add_box(Vec3::new(-16.4, 5.8, -4.65), Vec3::new(-5.2, 6.25, 4.65), MAT_DARK_CEILING, false);

    // Far West Wall (X = -16.4..-16.0) with WIDE RECESSED COURTYARD APERTURE!
    // Aperture: Z in [-2.15, +2.15], Y in [0.32, 2.95] (matches Ref 2's iconic centered light well!)
    mb.add_box(Vec3::new(-16.5, 0.0, -4.65), Vec3::new(-16.0, 5.8, -2.15), MAT_CONCRETE_ANDO, true);
    mb.add_box(Vec3::new(-16.5, 0.0, 2.15), Vec3::new(-16.0, 5.8, 4.65), MAT_CONCRETE_ANDO, true);
    mb.add_box(Vec3::new(-16.5, 2.95, -2.15), Vec3::new(-16.0, 5.8, 2.15), MAT_CONCRETE_ANDO, true);
    // Low raised monolithic concrete window threshold step (Ref 2 bottom step!)
    mb.add_box(Vec3::new(-16.6, 0.0, -2.25), Vec3::new(-15.75, 0.32, 2.25), MAT_CONCRETE_STAIRS, true);
    // Deep recessed courtyard lintel reveal
    mb.add_box(Vec3::new(-17.4, 2.95, -2.35), Vec3::new(-16.0, 3.35, 2.35), MAT_CONCRETE_EXTERIOR, false);

    // --- DIAGONAL CANTILEVERED CONCRETE OVERHANG / SOFFIT (Ref 2 signature upper-left geometry!) ---
    // Sweeps diagonally across the upper-left gallery ceiling at Y = 3.25 .. 5.80
    mb.add_extruded_poly_y(
        &[
            (-5.2, -4.2),
            (-5.2, -0.5),
            (-11.8, -1.9),
            (-11.8, -4.2),
        ],
        3.35,
        5.80,
        MAT_CONCRETE_STAIRS,
    );
    // Crisp projecting fascia lip along the diagonal soffit edge
    mb.add_extruded_poly_y(
        &[
            (-5.2, -0.5),
            (-5.2, -0.32),
            (-11.8, -1.72),
            (-11.8, -1.9),
        ],
        3.15,
        3.55,
        MAT_CONCRETE_ANDO,
    );

    // --- MINIMALIST FLOATING CONCRETE RIGHT LEDGE (Ref 2 right-side floating bench — NO TV, NO furniture!) ---
    mb.add_box(Vec3::new(-15.95, 0.32, 3.42), Vec3::new(-6.6, 0.44, 4.20), MAT_CONCRETE_STAIRS, true);

    // --- SUSPENDED MINIMALIST BLACK LINEAR PENDANT LIGHT BAR (Ref 2 warm architectural light!) ---
    // Housing bar at Z = -2.45, X: -10.8 .. -6.4, Y = 1.92..2.06
    mb.add_box(Vec3::new(-10.8, 1.94, -2.53), Vec3::new(-6.4, 2.08, -2.37), MAT_DARK_STEEL, false);
    // Thin black suspension rods up to the diagonal concrete soffit
    mb.add_box(Vec3::new(-10.3, 2.08, -2.46), Vec3::new(-10.27, 3.35, -2.44), MAT_DARK_STEEL, false);
    mb.add_box(Vec3::new(-6.9, 2.08, -2.46), Vec3::new(-6.87, 3.35, -2.44), MAT_DARK_STEEL, false);
    // Warm glowing linear LED diffuser strip along bottom of bar
    mb.add_box(Vec3::new(-10.74, 1.91, -2.50), Vec3::new(-6.46, 1.94, -2.40), MAT_LED_WARM, false);
    lights.push(GpuLight {
        position: [-8.6, 1.89, -2.45],
        light_type: LIGHT_AREA_RECT,
        u_axis: [2.14, 0.0, 0.0],
        area_or_radius: 4.28 * 0.10,
        v_axis: [0.0, 0.0, 0.05],
        spread_cos: (110.0_f32.to_radians() * 0.5).cos(),
        normal: [0.0, -1.0, 0.0],
        spot_blend: 0.0,
        color: blackbody_rgb(3100.0), // Warm 3100K tungsten contrast against cool daylight!
        power: 14.0,
        group_mask: 4, // Group 3: Warm Linear Cove Bar
        pad: [0; 3],
    });

    // --- SUNLIT EXTERIOR CONCRETE COURTYARD LIGHT-WELL (X: -20.5 .. -16.0, open to sky!) ---
    mb.add_box(Vec3::new(-21.0, -0.35, -5.2), Vec3::new(-16.0, 0.32, 5.2), MAT_COURTYARD_FLOOR, false);
    // Exterior pale concrete parapet walls surrounding the sunlit courtyard
    mb.add_box(Vec3::new(-21.0, 0.32, -5.2), Vec3::new(-20.4, 2.45, 5.2), MAT_CONCRETE_EXTERIOR, true);
    mb.add_box(Vec3::new(-20.4, 0.32, -5.2), Vec3::new(-16.0, 4.6, -4.6), MAT_CONCRETE_EXTERIOR, true);
    mb.add_box(Vec3::new(-20.4, 0.32, 4.6), Vec3::new(-16.0, 4.6, 5.2), MAT_CONCRETE_EXTERIOR, true);

    // Courtyard Window Sky Portal Area Light (pours silky daylight across Ref 2 gallery floor!)
    lights.push(GpuLight {
        position: [-16.05, 1.64, 0.0],
        light_type: LIGHT_AREA_RECT,
        u_axis: [0.0, 0.0, 2.10],
        area_or_radius: 4.20 * 2.55,
        v_axis: [0.0, 1.275, 0.0],
        spread_cos: (125.0_f32.to_radians() * 0.5).cos(),
        normal: [1.0, 0.0, 0.0], // Shining +X into Chamber 2 gallery!
        spot_blend: 0.0,
        color: [0.94, 0.96, 1.0],
        power: 19.0,
        group_mask: 1, // Group 1: Sky/Sun Portal
        pad: [0; 3],
    });

    // --- CYCLES SPOT LIGHT & POINT LIGHT DEMONSTRATION (Group 4 — Toggleable [4]!) ---
    // Dramatic architectural Spot Light raking down the rear Atrium concrete wall (cycles Spot Size + Spot Blend!)
    lights.push(GpuLight {
        position: [0.0, 6.5, 4.8],
        light_type: LIGHT_SPOT,
        u_axis: [0.0, -0.82, 0.57], // Aimed down-back onto rear concrete wall
        area_or_radius: 0.14,       // Soft emitter radius
        v_axis: [0.0, 0.0, 0.0],
        spread_cos: (42.0_f32.to_radians() * 0.5).cos(), // 42° Spot Cone
        normal: [0.0, -0.82, 0.57],
        spot_blend: 0.45, // Smooth Cycles Spot Blend
        color: blackbody_rgb(4200.0),
        power: 90.0,
        group_mask: 8, // Group 4: Gallery Spots/Points
        pad: [0; 3],
    });

    // Architectural warm Point Light (with physical soft-shadow radius 0.18m) illuminating the 2nd-floor mezzanine alcove
    lights.push(GpuLight {
        position: [-3.8, 5.2, 4.4],
        light_type: LIGHT_POINT,
        u_axis: [0.0, 0.0, 0.0],
        area_or_radius: 0.18,
        v_axis: [0.0, 0.0, 0.0],
        spread_cos: -1.0,
        normal: [0.0, -1.0, 0.0],
        spot_blend: 0.0,
        color: blackbody_rgb(3400.0),
        power: 45.0,
        group_mask: 8, // Group 4: Gallery Spots/Points
        pad: [0; 3],
    });

    // =========================================================================
    // MINIMALIST OPTICAL SHOWCASE SPECIMENS (NO furniture — pure geometric light studies!)
    // Placed on the 2nd-floor mezzanine overlook (always visible when you walk upstairs!)
    // + Toggleable centerpiece trio in the ground-floor sunbeam via [V] key!
    // =========================================================================
    // Permanent sleek crystal triangular prism on the 2nd-floor sunlit mezzanine landing!
    mb.add_crystal_prism(Vec3::new(3.9, 3.60, 4.4), 0.38, 1.35, MAT_GLASS_DISPERSIVE);

    // Analytical mathematically-perfect spheres (flags bit 0 = toggleable via [V]!)
    // By default [V] starts OFF on ground floor so Atrium (Ref 1) & Gallery (Ref 2) are 100% pure empty concrete!
    // Press [V] anytime to toggle the sunlit ground-floor Cycles BSDF showcase spheres!
    let spheres = vec![
        // Permanent 2nd-floor mezzanine optical spheres (flags = 0 -> always present upstairs!)
        GpuSphere { center: [1.8, 4.02, 4.8], radius: 0.42, mat_id: MAT_GLASS_DISPERSIVE, flags: 0, pad: [0; 2] },
        GpuSphere { center: [0.6, 4.02, 4.8], radius: 0.42, mat_id: MAT_GLASS_THINFILM,   flags: 0, pad: [0; 2] },
        GpuSphere { center: [-0.6, 4.02, 4.8], radius: 0.42, mat_id: MAT_CHROME_MIRROR,   flags: 0, pad: [0; 2] },
        GpuSphere { center: [-1.8, 4.02, 4.8], radius: 0.42, mat_id: MAT_BRUSHED_BRONZE,  flags: 0, pad: [0; 2] },

        // Toggleable [V] ground-floor Atrium sunbeam showcase (flags = 1)
        GpuSphere { center: [1.75, 0.52, -0.2], radius: 0.52, mat_id: MAT_GLASS_DISPERSIVE, flags: 1, pad: [0; 2] },
        GpuSphere { center: [0.45, 0.44,  0.4], radius: 0.44, mat_id: MAT_GLASS_THINFILM,   flags: 1, pad: [0; 2] },
        GpuSphere { center: [-0.75, 0.44, 0.4], radius: 0.44, mat_id: MAT_CHROME_MIRROR,    flags: 1, pad: [0; 2] },
        GpuSphere { center: [-1.85, 0.44, -0.1], radius: 0.44, mat_id: MAT_BRUSHED_BRONZE,  flags: 1, pad: [0; 2] },
        GpuSphere { center: [-10.8, 0.48,  0.0], radius: 0.48, mat_id: MAT_GLASS_DISPERSIVE, flags: 1, pad: [0; 2] },
    ];

    SceneData {
        triangles: mb.tris,
        materials,
        lights,
        spheres,
        colliders: mb.colliders,
    }
}
