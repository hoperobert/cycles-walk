//! Fast Binned Surface Area Heuristic (SAH) BVH builder for GPU path tracing.
//! Produces cache-friendly 32-byte aligned GPU BVH nodes and pre-ordered triangles.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuTriangle {
    pub v0: [f32; 3],
    pub mat_id: u32,
    pub e1: [f32; 3], // v1 - v0
    pub pad0: u32,
    pub e2: [f32; 3], // v2 - v0
    pub pad1: u32,
    pub n0: [f32; 3],
    pub u0: f32,
    pub n1: [f32; 3],
    pub v0_uv: f32,
    pub n2: [f32; 3],
    pub u1: f32,
    pub uv_rest: [f32; 4], // [v1_uv, u2, v2_uv, smooth_normals_flag]
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct BvhNode {
    pub aabb_min: [f32; 3],
    /// If tri_count > 0: first_tri_idx; else: left_child_idx (right child is left + 1)
    pub left_or_first: u32,
    pub aabb_max: [f32; 3],
    pub tri_count: u32,
}

#[derive(Copy, Clone, Debug)]
struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    fn grow_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    fn grow_aabb(&mut self, other: &Aabb) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    fn surface_area(&self) -> f32 {
        let e = self.max - self.min;
        if e.x < 0.0 || e.y < 0.0 || e.z < 0.0 {
            return 0.0;
        }
        2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
    }
}

pub struct Bvh {
    pub nodes: Vec<BvhNode>,
    pub triangles: Vec<GpuTriangle>,
}

impl Bvh {
    pub fn build(input_tris: Vec<GpuTriangle>) -> Self {
        let n = input_tris.len();
        assert!(n > 0, "BVH requires at least one triangle");

        let mut indices: Vec<usize> = (0..n).collect();
        let mut tri_bounds: Vec<Aabb> = Vec::with_capacity(n);
        let mut centroids: Vec<Vec3> = Vec::with_capacity(n);

        for t in &input_tris {
            let v0 = Vec3::from(t.v0);
            let v1 = v0 + Vec3::from(t.e1);
            let v2 = v0 + Vec3::from(t.e2);
            let mut b = Aabb::empty();
            b.grow_point(v0);
            b.grow_point(v1);
            b.grow_point(v2);
            // Tiny pad to avoid zero-thickness AABB numerical misses on axis-aligned walls
            b.min -= Vec3::splat(1e-4);
            b.max += Vec3::splat(1e-4);
            tri_bounds.push(b);
            centroids.push((v0 + v1 + v2) * (1.0 / 3.0));
        }

        let mut nodes = Vec::with_capacity(n * 2);
        // Root node at index 0
        nodes.push(BvhNode {
            aabb_min: [0.0; 3],
            left_or_first: 0,
            aabb_max: [0.0; 3],
            tri_count: n as u32,
        });

        Self::update_node_bounds(&mut nodes, 0, &indices, &tri_bounds);
        Self::subdivide(&mut nodes, 0, &mut indices, &tri_bounds, &centroids);

        // Reorder triangles into leaf-contiguous layout for coalesced GPU reads
        let triangles: Vec<GpuTriangle> = indices.iter().map(|&i| input_tris[i]).collect();

        Self { nodes, triangles }
    }

    fn update_node_bounds(
        nodes: &mut [BvhNode],
        node_idx: usize,
        indices: &[usize],
        tri_bounds: &[Aabb],
    ) {
        let first = nodes[node_idx].left_or_first as usize;
        let count = nodes[node_idx].tri_count as usize;
        let mut b = Aabb::empty();
        for &tri_i in &indices[first..first + count] {
            b.grow_aabb(&tri_bounds[tri_i]);
        }
        nodes[node_idx].aabb_min = b.min.to_array();
        nodes[node_idx].aabb_max = b.max.to_array();
    }

    fn subdivide(
        nodes: &mut Vec<BvhNode>,
        node_idx: usize,
        indices: &mut [usize],
        tri_bounds: &[Aabb],
        centroids: &[Vec3],
    ) {
        let first = nodes[node_idx].left_or_first as usize;
        let count = nodes[node_idx].tri_count as usize;
        if count <= 2 {
            return;
        }

        const BINS: usize = 12;
        let mut best_axis = 0usize;
        let mut best_pos = 0.0f32;
        let mut best_cost = f32::INFINITY;

        let parent_box = Aabb {
            min: Vec3::from(nodes[node_idx].aabb_min),
            max: Vec3::from(nodes[node_idx].aabb_max),
        };
        let parent_cost = count as f32 * parent_box.surface_area();

        for axis in 0..3 {
            let mut c_min = f32::INFINITY;
            let mut c_max = f32::NEG_INFINITY;
            for &tri_i in &indices[first..first + count] {
                let c = centroids[tri_i][axis];
                if c < c_min {
                    c_min = c;
                }
                if c > c_max {
                    c_max = c;
                }
            }
            if (c_max - c_min) < 1e-5 {
                continue;
            }

            let mut bin_bounds = [Aabb::empty(); BINS];
            let mut bin_counts = [0u32; BINS];
            let scale = BINS as f32 / (c_max - c_min);

            for &tri_i in &indices[first..first + count] {
                let bin_idx = (((centroids[tri_i][axis] - c_min) * scale) as usize).min(BINS - 1);
                bin_counts[bin_idx] += 1;
                bin_bounds[bin_idx].grow_aabb(&tri_bounds[tri_i]);
            }

            let mut left_area = [0.0f32; BINS - 1];
            let mut left_count = [0u32; BINS - 1];
            let mut right_area = [0.0f32; BINS - 1];
            let mut right_count = [0u32; BINS - 1];

            let mut lb = Aabb::empty();
            let mut lc = 0u32;
            for i in 0..(BINS - 1) {
                lc += bin_counts[i];
                lb.grow_aabb(&bin_bounds[i]);
                left_count[i] = lc;
                left_area[i] = lb.surface_area();
            }

            let mut rb = Aabb::empty();
            let mut rc = 0u32;
            for i in (1..BINS).rev() {
                rc += bin_counts[i];
                rb.grow_aabb(&bin_bounds[i]);
                right_count[i - 1] = rc;
                right_area[i - 1] = rb.surface_area();
            }

            let inv_scale = (c_max - c_min) / BINS as f32;
            for i in 0..(BINS - 1) {
                if left_count[i] == 0 || right_count[i] == 0 {
                    continue;
                }
                let cost = left_count[i] as f32 * left_area[i]
                    + right_count[i] as f32 * right_area[i];
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_pos = c_min + (i as f32 + 1.0) * inv_scale;
                }
            }
        }

        if best_cost >= parent_cost {
            return;
        }

        // Partition in-place
        let mut i = first;
        let mut j = first + count - 1;
        while i <= j {
            if centroids[indices[i]][best_axis] < best_pos {
                i += 1;
            } else {
                indices.swap(i, j);
                if j == 0 {
                    break;
                }
                j -= 1;
            }
        }

        let left_count = i - first;
        if left_count == 0 || left_count == count {
            return;
        }

        let left_child_idx = nodes.len();
        nodes.push(BvhNode {
            aabb_min: [0.0; 3],
            left_or_first: first as u32,
            aabb_max: [0.0; 3],
            tri_count: left_count as u32,
        });
        nodes.push(BvhNode {
            aabb_min: [0.0; 3],
            left_or_first: i as u32,
            aabb_max: [0.0; 3],
            tri_count: (count - left_count) as u32,
        });

        nodes[node_idx].left_or_first = left_child_idx as u32;
        nodes[node_idx].tri_count = 0;

        Self::update_node_bounds(nodes, left_child_idx, indices, tri_bounds);
        Self::update_node_bounds(nodes, left_child_idx + 1, indices, tri_bounds);

        Self::subdivide(nodes, left_child_idx, indices, tri_bounds, centroids);
        Self::subdivide(nodes, left_child_idx + 1, indices, tri_bounds, centroids);
    }
}
