//! Physical Blender Camera & First-Person Architectural Walkthrough Controller.
//!
//! Features:
//! - Smooth WASD walking + mouse look + Shift sprint + C crouch + F fly-mode toggle
//! - Automatic smooth concrete staircase climbing (right atrium stairs Y: 0.0 -> 3.60)
//! - Floor & wall AABB collision across both Chamber 1 (Atrium), Mezzanine, and Chamber 2 (Gallery)
//! - Exact Blender full-frame 36mm sensor focal length math + physical Depth of Field (F-Stop)
//! - 4 Architectural Camera Bookmarks (1: Atrium Ref-1, 2: Courtyard Gallery Ref-2, 3: Mezzanine, 4: Optical Study)

use glam::Vec3;

use crate::scene::ColliderBox;

#[derive(Clone, Debug)]
pub struct CameraBookmark {
    pub name: &'static str,
    pub position: Vec3,
    pub yaw: f32,   // radians; 0 = +Z, +PI/2 = +X, -PI/2 = -X
    pub pitch: f32, // radians; +up, -down
    pub focal_mm: f32,
}

pub const BOOKMARKS: [CameraBookmark; 4] = [
    // 1: Atrium Hero View (matches Reference Image 1 composition, zero furniture!)
    CameraBookmark {
        name: "Atrium (Ref 1)",
        position: Vec3::new(0.0, 1.68, -5.75),
        yaw: 0.0,
        pitch: 0.08,
        focal_mm: 24.0,
    },
    // 2: Tadao Ando Courtyard Gallery (matches Reference Image 2 composition, zero furniture!)
    CameraBookmark {
        name: "Courtyard Gallery (Ref 2)",
        position: Vec3::new(-6.05, 1.52, -0.05),
        yaw: -std::f32::consts::FRAC_PI_2,
        pitch: 0.04,
        focal_mm: 24.0,
    },
    // 3: Second-Floor Mezzanine Overlook
    CameraBookmark {
        name: "Mezzanine Overlook",
        position: Vec3::new(-1.2, 5.25, 3.65),
        yaw: 2.82,
        pitch: -0.22,
        focal_mm: 28.0,
    },
    // 4: Sunlit Optical Dispersion & BSDF Study (upstairs mezzanine prism & spheres)
    CameraBookmark {
        name: "Optical BSDF Study",
        position: Vec3::new(0.35, 5.28, 2.82),
        yaw: 0.14,
        pitch: -0.34,
        focal_mm: 20.0,
    },
];

pub struct PlayerCamera {
    pub position: Vec3, // Eye position in world space
    pub yaw: f32,
    pub pitch: f32,
    pub focal_mm: f32,      // Blender 36mm full-frame sensor focal length
    pub fstop: f32,         // Physical aperture f-stop (0 = pinhole / off)
    pub focus_dist: f32,    // Focus distance in meters
    pub fly_mode: bool,
    pub crouch: bool,
    pub vertical_vel: f32,
    pub grounded: bool,
}

impl PlayerCamera {
    pub fn from_bookmark(idx: usize) -> Self {
        let bm = &BOOKMARKS[idx.min(BOOKMARKS.len() - 1)];
        Self {
            position: bm.position,
            yaw: bm.yaw,
            pitch: bm.pitch,
            focal_mm: bm.focal_mm,
            fstop: 0.0, // Pinhole sharp by default; user can enable DOF with [B]
            focus_dist: 4.5,
            fly_mode: false,
            crouch: false,
            vertical_vel: 0.0,
            grounded: true,
        }
    }

    pub fn apply_bookmark(&mut self, idx: usize) {
        let bm = &BOOKMARKS[idx.min(BOOKMARKS.len() - 1)];
        self.position = bm.position;
        self.yaw = bm.yaw;
        self.pitch = bm.pitch;
        self.focal_mm = bm.focal_mm;
        self.vertical_vel = 0.0;
        self.grounded = true;
    }

    /// Forward unit vector (yaw=0 -> +Z, yaw=+PI/2 -> +X, yaw=-PI/2 -> -X)
    pub fn forward(&self) -> Vec3 {
        let cp = self.pitch.cos();
        Vec3::new(self.yaw.sin() * cp, self.pitch.sin(), self.yaw.cos() * cp).normalize()
    }

    /// Right unit vector on the horizontal plane
    pub fn right(&self) -> Vec3 {
        // Right of (sin(y), 0, cos(y)) with Y-up is (-cos(y), 0, sin(y))? Wait:
        // cross(forward=(0,0,1), up=(0,1,0)) = (-1, 0, 0)! Let's verify right-handed screen X+:
        // When looking along +Z (yaw=0), right on screen should be +X -> cross(up, forward) = (1, 0, 0)!
        let fwd = self.forward();
        Vec3::Y.cross(fwd).normalize_or_zero()
    }

    /// Camera basis (forward, right, true_up) for ray generation
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let fwd = self.forward();
        let right = Vec3::Y.cross(fwd).normalize_or_zero();
        let up = fwd.cross(right).normalize_or_zero();
        (fwd, right, up)
    }

    /// Compute Blender's exact vertical FOV tangent from 36mm horizontal sensor width
    pub fn sensor_half_extents(&self, aspect: f32) -> (f32, f32) {
        // Blender default Camera Sensor Fit = AUTO (horizontal 36mm when width >= height)
        let half_w = (36.0 * 0.5) / self.focal_mm;
        let half_h = half_w / aspect.max(0.1);
        (half_w, half_h)
    }

    /// Compute walkable floor elevation at (x, z) given current foot height `cur_foot_y`
    fn floor_height_at(x: f32, z: f32, cur_foot_y: f32) -> f32 {
        // Exterior courtyard elevated deck
        if x < -16.0 {
            return 0.32;
        }
        // Right atrium monolithic concrete staircase: X in [3.12, 5.20], Z in [-3.55, 2.65]
        if x >= 3.12 && x <= 5.25 && z >= -3.55 && z <= 2.65 {
            let t = ((z - (-3.40)) / (2.60 - (-3.40))).clamp(0.0, 1.0);
            let stair_y = t * 3.60;
            // Allow climbing onto stairs smoothly if feet are close to stair height
            if (cur_foot_y - stair_y).abs() < 1.15 || cur_foot_y >= stair_y - 0.5 {
                return stair_y;
            }
        }
        // 2nd floor rear mezzanine bridge (Z: 2.50..6.5, X: -5.2..5.2)
        if x >= -5.2 && x <= 5.2 && z >= 2.50 && z <= 6.5 && cur_foot_y >= 2.6 {
            return 3.60;
        }
        // 2nd floor left balcony gallery (X: -5.2..-2.45, Z: -5.6..2.60)
        if x >= -5.2 && x <= -2.42 && z >= -5.6 && z <= 2.65 && cur_foot_y >= 2.6 {
            return 3.60;
        }
        // Ground floor
        0.0
    }

    /// Update player movement, stair climbing, gravity, and wall sliding collision.
    /// Returns `true` if camera moved/rotated (triggers progressive accumulation reset).
    pub fn update(
        &mut self,
        dt: f32,
        move_fwd: f32,
        move_right: f32,
        move_up: f32,
        sprint: bool,
        jump: bool,
        colliders: &[ColliderBox],
    ) -> bool {
        let old_pos = self.position;
        let speed = if sprint { 6.0 } else if self.crouch { 1.6 } else { 3.2 };
        let eye_h = if self.crouch { 1.05 } else { 1.68 };

        if self.fly_mode {
            let (fwd, right, _) = self.basis();
            let delta = (fwd * move_fwd + right * move_right + Vec3::Y * move_up) * speed * dt;
            self.position += delta;
            return (self.position - old_pos).length_squared() > 1e-8;
        }

        // Horizontal movement projected onto XZ plane
        let flat_fwd = Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos()).normalize_or_zero();
        let flat_right = Vec3::Y.cross(flat_fwd).normalize_or_zero();
        let wish_xz = (flat_fwd * move_fwd + flat_right * move_right).clamp_length_max(1.0) * speed * dt;

        let mut foot_y = self.position.y - eye_h;
        let radius = 0.32f32;

        // Try X then Z separately for clean wall sliding
        let mut new_x = self.position.x + wish_xz.x;
        let mut new_z = self.position.z + wish_xz.z;

        let collides = |x: f32, z: f32, fy: f32| -> bool {
            let p_min = Vec3::new(x - radius, fy + 0.25, z - radius);
            let p_max = Vec3::new(x + radius, fy + eye_h + 0.12, z + radius);
            for c in colliders {
                if p_min.x < c.max.x
                    && p_max.x > c.min.x
                    && p_min.y < c.max.y
                    && p_max.y > c.min.y
                    && p_min.z < c.max.z
                    && p_max.z > c.min.z
                {
                    return true;
                }
            }
            false
        };

        if collides(new_x, self.position.z, foot_y) {
            new_x = self.position.x;
        }
        if collides(new_x, new_z, foot_y) {
            new_z = self.position.z;
        }

        // Keep player within overall world bounds
        new_x = new_x.clamp(-19.8, 4.85);
        new_z = new_z.clamp(-6.15, 6.15);

        let target_floor = Self::floor_height_at(new_x, new_z, foot_y);

        if jump && self.grounded {
            self.vertical_vel = 4.6;
            self.grounded = false;
        }

        if !self.grounded || foot_y > target_floor + 0.02 {
            self.vertical_vel -= 13.5 * dt;
            foot_y += self.vertical_vel * dt;
            if foot_y <= target_floor {
                foot_y = target_floor;
                self.vertical_vel = 0.0;
                self.grounded = true;
            }
        } else {
            // Smooth stair climbing interpolation
            foot_y += (target_floor - foot_y) * (18.0 * dt).min(1.0);
            self.grounded = true;
        }

        self.position = Vec3::new(new_x, foot_y + eye_h, new_z);
        (self.position - old_pos).length_squared() > 1e-8
    }
}
