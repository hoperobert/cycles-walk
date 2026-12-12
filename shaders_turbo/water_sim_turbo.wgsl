// ============================================================================
// CYCLES WALK TURBO — Real-Time GPU Height-Field Water Solver
//   Real-time stand-in for Blender's Mantaflow liquid surface:
//   - 2nd-order damped wave equation on a 256x256 grid (leap-frog integration)
//   - Reflective (Neumann) boundaries -> ripples bounce off pool walls
//   - Gaussian/cosine impulses from wading player, rain drops & splashes
//   - Outputs height + world-space slope for the path tracer's water normals & caustics
// ============================================================================

struct SimUniforms {
    res: u32,
    impulse_count: u32,
    damping: f32,
    courant2: f32,       // (c*dt/dx)^2, kept <= 0.5 for stability
    cell_x: f32,         // world metres per cell (x)
    cell_z: f32,         // world metres per cell (z)
    pad0: f32,
    pad1: f32,
    impulses: array<vec4<f32>, 16>, // (u_cell, v_cell, radius_cells, strength_m)
}

@group(0) @binding(0) var<uniform> su: SimUniforms;
@group(0) @binding(1) var src: texture_2d<f32>;                        // (h, h_prev, dh/dx, dh/dz)
@group(0) @binding(2) var dst: texture_storage_2d<rgba32float, write>;

fn h_at(x: i32, y: i32) -> f32 {
    let n = i32(su.res) - 1;
    return textureLoad(src, vec2<i32>(clamp(x, 0, n), clamp(y, 0, n)), 0).r;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= su.res || gid.y >= su.res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);

    let c = textureLoad(src, vec2<i32>(x, y), 0);
    let h = c.r;
    let h_prev = c.g;
    let hE = h_at(x + 1, y);
    let hW = h_at(x - 1, y);
    let hS = h_at(x, y + 1);
    let hN = h_at(x, y - 1);

    // Leap-frog wave equation: h' = 2h - h_prev + C^2 * laplacian(h)
    let lap = hE + hW + hS + hN - 4.0 * h;
    var h_new = (2.0 * h - h_prev + su.courant2 * lap);
    // Velocity damping (energy loss to viscosity) keeps the pool settling naturally
    h_new = h + (h_new - h) * su.damping;

    // Impulses: smooth cosine dip (a stepping foot / drop) — volume-conserving rim added around it
    let p = vec2<f32>(f32(x), f32(y));
    for (var i = 0u; i < su.impulse_count; i = i + 1u) {
        let im = su.impulses[i];
        let d = distance(p, im.xy);
        let r = max(im.z, 1.0);
        if (d < r * 1.6) {
            let core = select(0.0, 0.5 + 0.5 * cos(3.14159265 * d / r), d < r);
            let rim = select(0.0, 0.18 * (0.5 - 0.5 * cos(3.14159265 * (d - r) / (0.6 * r)) ), d >= r);
            h_new += im.w * (rim - core);
        }
    }
    h_new = clamp(h_new, -0.08, 0.08);

    // World-space slope from the current height (central differences)
    let gx = (hE - hW) / (2.0 * su.cell_x);
    let gz = (hS - hN) / (2.0 * su.cell_z);
    textureStore(dst, vec2<i32>(x, y), vec4<f32>(h_new, h, gx, gz));
}
